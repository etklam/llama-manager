"""Pure-Python dual-server management, presets, and telemetry for the Workstation.

Owns both local llama-server lifecycles:
- ``ManagedLLMService``: translation / chat GGUF server (default port 8080)
- ``ManagedASRService``: local Qwen3-ASR GGUF + mmproj server (default port 8081)

Zero Qt or Tkinter imports so unit tests can exercise presets, port-conflict
guards, config syncing, and shutdown behavior headlessly.
"""
from __future__ import annotations

import gc
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import psutil

from asr_target import BACKEND_QWEN3_ASR_API, normalize_asr_base_url
from app_paths import executable_name
from config_helpers import set_config_values
from server_backend import (
    BACKEND_INFERZERO,
    BACKEND_LLAMA_CPP,
    InferzeroOptions,
    current_asr_local_backend,
    current_server_backend,
    display_name,
    get_backend_spec,
)
from ui_helpers import CHANNEL_ASR_SERVER, CHANNEL_SERVER, log_bus


CONTEXT_SIZE_OPTIONS = (
    512, 1024, 2048, 4096, 8192, 16384,
    32768, 49152, 65536, 98304, 131072,
)

TRANSLATION_PRESET: Dict[str, Any] = {
    "context_size": 16384,
    "batch_size": 512,
    "parallel": 3,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}

CHAT_PRESET: Dict[str, Any] = {
    "context_size": 32768,
    "batch_size": 512,
    "parallel": 2,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}

LONG_CONTEXT_PRESET: Dict[str, Any] = {
    "context_size": 131072,
    "batch_size": 512,
    "parallel": 1,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "translation": TRANSLATION_PRESET,
    "chat": CHAT_PRESET,
    "long_context": LONG_CONTEXT_PRESET,
}

PRESET_LABELS: Dict[str, str] = {
    "translation": "翻譯模式",
    "chat": "對話模式",
    "long_context": "長上下文模式",
}


def detect_active_preset(config_manager) -> Optional[str]:
    """Return matching preset key if current server config matches one, else None."""
    if config_manager is None:
        return None
    for key, preset in PRESETS.items():
        if all(
            config_manager.get(f"server.{field}", None) == value
            for field, value in preset.items()
            if field in ("context_size", "batch_size", "parallel", "cache_type_k", "cache_type_v")
        ):
            return key
    return None


def suggest_mmproj_for_model(model_path: str | Path) -> str:
    """Best-effort lookup for a sibling ``*mmproj*.gguf`` in the same folder."""
    if not model_path:
        return ""
    path = Path(model_path)
    parent = path.parent
    if not parent.is_dir():
        return ""
    candidates = sorted(
        candidate
        for candidate in parent.glob("*.gguf")
        if "mmproj" in candidate.name.lower() and candidate.is_file()
    )
    if not candidates:
        return ""
    stem_tokens = [tok for tok in path.stem.lower().replace("_", "-").split("-") if len(tok) >= 3]
    for candidate in candidates:
        cname = candidate.name.lower()
        if stem_tokens and any(tok in cname for tok in stem_tokens[:2]):
            return str(candidate)
    return str(candidates[0])


def _connect_host(bind_host: str) -> str:
    host = (bind_host or "127.0.0.1").strip()
    if host in ("", "0.0.0.0", "::", "::1"):
        return "127.0.0.1"
    return host


def _resolve_backend_executable(config, tools, backend: str) -> Path:
    """Resolve the executable for one local backend (configured, bundled, PATH)."""
    spec = get_backend_spec(backend)
    configured = str(config.get(spec.exe_config_key, "") or "").strip()
    if configured:
        return Path(configured).expanduser()
    if tools is not None:
        return tools.resolve(spec.tool_name)
    return Path(executable_name(spec.exe_name))


def _sample_process(server) -> Tuple[Optional[float], Optional[float], int]:
    """Return ``(cpu_percent, rss_gb, num_threads)`` for a running ServerController."""
    proc_obj = getattr(server, "_process", None)
    if not getattr(server, "running", False) or proc_obj is None:
        return None, None, 0
    try:
        proc = psutil.Process(proc_obj.pid)
        cpu = float(proc.cpu_percent(interval=0.05))
        rss_gb = float(proc.memory_info().rss) / (1024 ** 3)
        try:
            threads = int(proc.num_threads())
        except Exception:
            threads = 0
        return cpu, rss_gb, threads
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError, AttributeError):
        return None, None, 0


class ManagedLLMService:
    """Lifecycle wrapper around the primary local LLM ``llama-server``."""

    def __init__(self, server_controller, models_registry, config_manager,
                 tool_manager=None, log_channel: str = CHANNEL_SERVER):
        self.server = server_controller
        self.models = models_registry
        self.config = config_manager
        self.tools = tool_manager
        self.log_channel = log_channel
        self.active_model_name: Optional[str] = None
        self.active_backend: Optional[str] = None

    @property
    def running(self) -> bool:
        return bool(self.server.running)

    @property
    def port(self) -> Optional[int]:
        return self.server.port

    def endpoint_url(self, port: Optional[int] = None) -> str:
        host = _connect_host(self.config.get("server.host", "127.0.0.1"))
        p = port if port is not None else (self.server.port or self.config.get("server.port", 8080))
        return f"http://{host}:{p}/v1"

    def apply_preset(self, preset_key: str) -> Dict[str, Any]:
        """Apply a named server preset and synchronize ``ui.max_workers``."""
        if preset_key not in PRESETS:
            raise KeyError(f"Unknown preset: {preset_key}")
        values = PRESETS[preset_key]
        backend = current_server_backend(self.config)
        label = PRESET_LABELS.get(preset_key, preset_key)
        if backend == BACKEND_INFERZERO:
            # inferzero has no KV-cache or FlashAttention switches; the preset
            # still states context size and slots, and those are what matter.
            slots = max(1, min(8, int(values["parallel"])))
            updates = {
                "server.context_size": values["context_size"],
                "server.parallel": slots,
                "ui.max_workers": slots,
            }
            set_config_values(self.config, updates)
            log_bus.emit(
                "INFO",
                f"已套用{label} (inferzero): ctx={values['context_size']}, "
                f"slots={slots}, 翻譯 workers={slots}",
                self.log_channel,
            )
            return {"context_size": values["context_size"], "parallel": slots}
        updates = {f"server.{k}": v for k, v in values.items()}
        updates["ui.max_workers"] = values["parallel"]
        set_config_values(self.config, updates)
        log_bus.emit(
            "INFO",
            f"已套用{label}: ctx={values['context_size']}, "
            f"slots={values['parallel']}, "
            f"KV={values['cache_type_k']}/{values['cache_type_v']}, "
            f"翻譯 workers={values['parallel']}",
            self.log_channel,
        )
        return dict(values)

    def sync_executable(self) -> Optional[str]:
        """Apply the selected backend and its executable while stopped.

        Returns the backend that was applied, so a caller about to start the
        process uses the same engine its executable was resolved for even if
        the config is edited concurrently.
        """
        if self.server.running:
            return None
        backend = current_server_backend(self.config)
        set_backend = getattr(self.server, "set_backend", None)
        if callable(set_backend):
            set_backend(backend)
        setter = getattr(self.server, "set_executable", None)
        if not callable(setter):
            return backend
        setter(_resolve_backend_executable(self.config, self.tools, backend))
        return backend

    def start_or_switch(self, model_name: str, port: Optional[int] = None,
                        *, other_running_port: Optional[int] = None) -> str:
        """Start ``model_name`` or switch from a running model cleanly."""
        if not model_name:
            raise ValueError("請先選擇一個文字模型。")

        model_path = self.models.get_model_path(model_name)
        if not model_path or not Path(model_path).exists():
            raise FileNotFoundError(f"找不到模型檔案：{model_path or model_name}")

        effective_port = int(port if port is not None else self.config.get("server.port", 8080))
        if other_running_port is not None and effective_port == int(other_running_port):
            raise ValueError(
                f"LLM 連接埠 {effective_port} 已被本地 ASR 伺服器佔用，請改用不同連接埠。"
            )

        backend = current_server_backend(self.config)
        if (self.server.running and self.active_model_name == model_name
                and self.active_backend == backend
                and self.server.port == effective_port):
            return "already_running"

        if self.server.running:
            previous = self.active_model_name or "目前模型"
            log_bus.emit("INFO", f"切換模型：{previous} -> {model_name}", self.log_channel)
            self.stop()
            gc.collect()
            log_bus.emit("SUCCESS", "舊 LLM 伺服器已停止並釋放記憶體", self.log_channel)

        # sync_executable resolves the engine and its binary in one pass;
        # using its return value keeps the argv contract and the executable
        # on the same engine even if the config is edited during shutdown.
        backend = self.sync_executable() or current_server_backend(self.config)
        host = str(self.config.get("server.host", "127.0.0.1") or "127.0.0.1")
        gpu_layers = int(self.config.get("server.gpu_layers", 99))
        context_size = int(self.config.get("server.context_size", 16384))
        batch_size = int(self.config.get("server.batch_size", 512))
        parallel = int(self.config.get("server.parallel", 3))
        flash_attn = bool(self.config.get("server.flash_attn", True))
        cont_batching = bool(self.config.get("server.cont_batching", True))
        cache_type_k = self.config.get("server.cache_type_k", "q8_0")
        cache_type_v = self.config.get("server.cache_type_v", "q8_0")
        dflash_enabled = bool(self.config.get("server.dflash_enabled", False))
        dflash_model_path = str(self.config.get("server.dflash_model_path", "") or "")
        dflash_n_max = int(self.config.get("server.dflash_n_max", 6))
        dflash_gpu_layers = str(self.config.get("server.dflash_gpu_layers", "all") or "all")
        dflash_device = str(self.config.get("server.dflash_device", "Vulkan0") or "Vulkan0")
        mmproj_path = str(self.config.get("server.mmproj_path", "") or "")

        if backend == BACKEND_LLAMA_CPP and dflash_enabled and not flash_attn:
            log_bus.emit("WARNING", "DFlash 需要 flash-attn，已自動啟用 --flash-attn on", self.log_channel)

        log_bus.emit(
            "INFO",
            f"啟動 LLM 伺服器（{display_name(backend)}）：{model_name} (:{effective_port})",
            self.log_channel,
        )

        self.server.start(
            model_path=model_path,
            port=effective_port,
            host=host,
            gpu_layers=gpu_layers,
            context_size=context_size,
            batch_size=batch_size,
            parallel=parallel,
            flash_attn=flash_attn,
            cont_batching=cont_batching,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            dflash_enabled=dflash_enabled,
            dflash_model_path=dflash_model_path,
            dflash_n_max=dflash_n_max,
            dflash_gpu_layers=dflash_gpu_layers,
            dflash_device=dflash_device,
            mmproj_path=mmproj_path,
            backend=backend,
            alias=model_name,
            inferzero_options=(
                InferzeroOptions.from_config(self.config)
                if backend == BACKEND_INFERZERO else None
            ),
        )
        # Persist the port only after the process started: a failed start must
        # not leave the config pointing at a port nothing is listening on.
        try:
            self.config.set("server.port", effective_port)
        except OSError as error:
            log_bus.emit("WARNING", f"無法寫入設定檔：{error}", self.log_channel)
        self.active_model_name = model_name
        self.active_backend = backend
        self.config.set("ui.last_model", model_name)
        log_bus.emit(
            "SUCCESS",
            f"LLM 伺服器已啟動於 http://{_connect_host(host)}:{effective_port}",
            self.log_channel,
        )
        return "started"

    def stop(self) -> bool:
        if not self.server.running:
            self.active_model_name = None
            self.active_backend = None
            return True
        self.server.stop()
        self.active_model_name = None
        self.active_backend = None
        log_bus.emit("SUCCESS", "LLM 伺服器已停止", self.log_channel)
        return True

    def force_stop(self) -> None:
        self.server.force_stop()
        self.active_model_name = None
        self.active_backend = None

    def check_alive(self) -> bool:
        """Detect unexpected process exit and clear stale active state."""
        if self.active_model_name is not None and not self.server.running:
            backend = self.active_backend or current_server_backend(self.config)
            self.active_model_name = None
            self.active_backend = None
            log_bus.emit(
                "ERROR",
                f"{display_name(backend)} (LLM) 已意外結束；已重設伺服器狀態。",
                self.log_channel,
            )
            return False
        return True

    def sample_process(self) -> Tuple[Optional[float], Optional[float], int]:
        return _sample_process(self.server)


class ManagedASRService:
    """Lifecycle wrapper around the dedicated local ASR ``llama-server`` (Qwen3-ASR)."""

    def __init__(self, server_controller, config_manager,
                 tool_manager=None, log_channel: str = CHANNEL_ASR_SERVER):
        self.server = server_controller
        self.config = config_manager
        self.tools = tool_manager
        self.log_channel = log_channel
        self.active_model_name: Optional[str] = None
        self.active_model_path: Optional[str] = None
        self.active_backend: Optional[str] = None

    @property
    def running(self) -> bool:
        return bool(self.server.running)

    @property
    def port(self) -> Optional[int]:
        return self.server.port

    def endpoint_url(self, port: Optional[int] = None) -> str:
        host = _connect_host(self.config.get("asr_server.host", "127.0.0.1"))
        p = port if port is not None else (self.server.port or self.config.get("asr_server.port", 8081))
        return f"http://{host}:{p}/v1"

    def sync_executable(self) -> Optional[str]:
        """Apply the ASR backend and executable while stopped.

        Returns the backend that was applied, for the same reason as the LLM
        service: engine and binary must come from one consistent read.
        """
        if self.server.running:
            return None
        backend = current_asr_local_backend(self.config)
        set_backend = getattr(self.server, "set_backend", None)
        if callable(set_backend):
            set_backend(backend)
        setter = getattr(self.server, "set_executable", None)
        if not callable(setter):
            return backend
        setter(_resolve_backend_executable(self.config, self.tools, backend))
        return backend

    def start(
        self,
        *,
        model_path: Optional[str] = None,
        mmproj_path: Optional[str] = None,
        port: Optional[int] = None,
        host: Optional[str] = None,
        device: Optional[str] = None,
        gpu_layers: Optional[int] = None,
        context_size: Optional[int] = None,
        batch_size: Optional[int] = None,
        flash_attn: Optional[bool] = None,
        model_alias: Optional[str] = None,
        asr_slots: Optional[int] = None,
        other_running_port: Optional[int] = None,
    ) -> str:
        """Start or restart the local ASR llama-server and sync ``whisper.qwen3_asr``."""
        eff_model = str(
            model_path if model_path is not None else self.config.get("asr_server.model_path", "") or ""
        ).strip()
        eff_mmproj = str(
            mmproj_path if mmproj_path is not None else self.config.get("asr_server.mmproj_path", "") or ""
        ).strip()
        eff_port = int(port if port is not None else self.config.get("asr_server.port", 8081))
        eff_host = str(host if host is not None else self.config.get("asr_server.host", "127.0.0.1") or "127.0.0.1").strip()
        eff_device = str(device if device is not None else self.config.get("asr_server.device", "Vulkan0") or "").strip()
        eff_ngl = int(gpu_layers if gpu_layers is not None else self.config.get("asr_server.gpu_layers", 99))
        eff_ctx = int(context_size if context_size is not None else self.config.get("asr_server.context_size", 4096))
        eff_bsz = int(batch_size if batch_size is not None else self.config.get("asr_server.batch_size", 512))
        eff_fa = bool(flash_attn if flash_attn is not None else self.config.get("asr_server.flash_attn", True))
        eff_alias = str(
            model_alias if model_alias is not None else self.config.get("asr_server.model_alias", "qwen3-asr") or "qwen3-asr"
        ).strip() or "qwen3-asr"
        try:
            requested_slots = int(
                asr_slots if asr_slots is not None
                else self.config.get("asr_server.asr_slots", 1)
            )
        except (TypeError, ValueError):
            requested_slots = 1
        eff_slots = max(1, min(4, requested_slots))

        if not eff_model:
            raise ValueError("請先選擇 ASR GGUF 模型檔案。")
        model_file = Path(eff_model).expanduser()
        if not model_file.is_file():
            raise FileNotFoundError(f"找不到 ASR 模型檔案：{model_file}")

        if other_running_port is not None and eff_port == int(other_running_port):
            raise ValueError(
                f"ASR 連接埠 {eff_port} 與本地 LLM 伺服器衝突，請改用不同連接埠（例如 8081）。"
            )

        if self.server.running:
            log_bus.emit("INFO", f"重新啟動 ASR 伺服器 -> {model_file.name}", self.log_channel)
            self.stop()
            gc.collect()

        # sync_executable resolves the ASR engine and binary in one pass.
        backend = self.sync_executable() or current_asr_local_backend(self.config)
        if backend == BACKEND_LLAMA_CPP and eff_mmproj:
            mmproj_file = Path(eff_mmproj).expanduser()
            if not mmproj_file.is_file():
                raise FileNotFoundError(f"找不到 ASR mmproj 檔案：{mmproj_file}")
            eff_mmproj = str(mmproj_file)

        endpoint = normalize_asr_base_url(f"http://{_connect_host(eff_host)}:{eff_port}/v1")

        log_bus.emit(
            "INFO",
            f"啟動 ASR 伺服器（{display_name(backend)}）：{model_file.name} "
            f"(:{eff_port}, device={eff_device or 'default'})",
            self.log_channel,
        )
        if backend == BACKEND_INFERZERO:
            extra = self.config.get("asr_server.inferzero_extra_args", [])
            if not isinstance(extra, (list, tuple)):
                extra = []
            # Speech-only process; the mmproj is found beside the ASR GGUF.
            self.server.start_asr(
                model_path=str(model_file),
                port=eff_port,
                host=eff_host,
                backend=backend,
                asr_slots=eff_slots,
                extra_args=tuple(str(item) for item in extra if str(item).strip()),
            )
        else:
            self.server.start(
                model_path=str(model_file),
                port=eff_port,
                host=eff_host,
                gpu_layers=eff_ngl,
                context_size=eff_ctx,
                batch_size=eff_bsz,
                parallel=1,
                flash_attn=eff_fa,
                cont_batching=True,
                cache_type_k=None,
                cache_type_v=None,
                mmproj_path=eff_mmproj,
                device=eff_device,
            )
        # Persist the endpoint only after the process is up: a failed start
        # must not repoint the Whisper/Pipeline ASR config at a dead server.
        try:
            set_config_values(
                self.config,
                {
                    "asr_server.model_path": str(model_file),
                    "asr_server.mmproj_path": eff_mmproj,
                    "asr_server.port": eff_port,
                    "asr_server.host": eff_host,
                    "asr_server.device": eff_device,
                    "asr_server.gpu_layers": eff_ngl,
                    "asr_server.context_size": eff_ctx,
                    "asr_server.batch_size": eff_bsz,
                    "asr_server.flash_attn": eff_fa,
                    "asr_server.model_alias": eff_alias,
                    "asr_server.asr_slots": eff_slots,
                    "asr_server.mode": "local_server",
                    "whisper.backend": BACKEND_QWEN3_ASR_API,
                    "whisper.qwen3_asr.base_url": endpoint,
                    "whisper.qwen3_asr.model": eff_alias,
                },
            )
        except OSError as error:
            log_bus.emit("WARNING", f"無法寫入設定檔：{error}", self.log_channel)
        self.active_model_name = eff_alias
        self.active_model_path = str(model_file)
        self.active_backend = backend
        log_bus.emit("SUCCESS", f"ASR 伺服器已啟動於 {endpoint}", self.log_channel)
        return "started"

    def stop(self) -> bool:
        if not self.server.running:
            self.active_model_name = None
            self.active_model_path = None
            self.active_backend = None
            return True
        self.server.stop()
        self.active_model_name = None
        self.active_model_path = None
        self.active_backend = None
        log_bus.emit("SUCCESS", "ASR 伺服器已停止", self.log_channel)
        return True

    def force_stop(self) -> None:
        self.server.force_stop()
        self.active_model_name = None
        self.active_model_path = None
        self.active_backend = None

    def check_alive(self) -> bool:
        if self.active_model_name is not None and not self.server.running:
            backend = self.active_backend or current_asr_local_backend(self.config)
            self.active_model_name = None
            self.active_model_path = None
            self.active_backend = None
            log_bus.emit(
                "ERROR",
                f"{display_name(backend)} (ASR) 已意外結束；已重設 ASR 伺服器狀態。",
                self.log_channel,
            )
            return False
        return True

    def sample_process(self) -> Tuple[Optional[float], Optional[float], int]:
        return _sample_process(self.server)


@dataclass(frozen=True)
class SystemTelemetry:
    ram_used_gb: float
    ram_total_gb: float
    cpu_percent: float
    llm_mem_gb: Optional[float]
    asr_mem_gb: Optional[float]
    llm_running: bool
    asr_running: bool


def sample_system_telemetry(
    llm_service: Optional[ManagedLLMService],
    asr_service: Optional[ManagedASRService],
) -> SystemTelemetry:
    """Collect host RAM plus both managed server processes' CPU and RSS memory."""
    ram = psutil.virtual_memory()
    llm_cpu, llm_mem, _ = llm_service.sample_process() if llm_service else (None, None, 0)
    asr_cpu, asr_mem, _ = asr_service.sample_process() if asr_service else (None, None, 0)
    total_cpu = (llm_cpu or 0.0) + (asr_cpu or 0.0)
    return SystemTelemetry(
        ram_used_gb=ram.used / (1024 ** 3),
        ram_total_gb=ram.total / (1024 ** 3),
        cpu_percent=total_cpu,
        llm_mem_gb=llm_mem,
        asr_mem_gb=asr_mem,
        llm_running=bool(llm_service and llm_service.running),
        asr_running=bool(asr_service and asr_service.running),
    )


def release_workstation_memory(
    llm_service: Optional[ManagedLLMService],
    asr_service: Optional[ManagedASRService],
) -> Tuple[float, float, int]:
    """Stop managed LLM and ASR servers, run gc.collect, and trim standby memory on Windows."""
    stopped = 0
    if llm_service is not None and llm_service.running:
        llm_service.stop()
        stopped += 1
    if asr_service is not None and asr_service.running:
        asr_service.stop()
        stopped += 1
    gc.collect()

    if os.name == "nt":
        try:
            subprocess.run(
                ["EmptyStandbyList.exe", "standbylist"],
                capture_output=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            log_bus.emit("SUCCESS", "已清理系統待機列表", CHANNEL_SERVER)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass

    ram = psutil.virtual_memory()
    avail_gb = ram.available / (1024 ** 3)
    total_gb = ram.total / (1024 ** 3)
    if stopped:
        log_bus.emit(
            "SUCCESS",
            f"記憶體釋放完成！已停止 {stopped} 個本地伺服器 · 可用 RAM {avail_gb:.1f}/{total_gb:.1f} GB",
            CHANNEL_SERVER,
        )
    else:
        log_bus.emit(
            "INFO",
            f"沒有正在執行的本地伺服器 · 目前可用 RAM {avail_gb:.1f}/{total_gb:.1f} GB",
            CHANNEL_SERVER,
        )
    return avail_gb, total_gb, stopped
