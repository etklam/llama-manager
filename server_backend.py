"""Local inference backends: llama.cpp's ``llama-server`` and inferzero's ``serverz``.

One capability table drives command construction, UI visibility, slot limits,
probe parsing and readiness timeouts. Keeping it here (no Qt, no service code)
means an inferzero launch can never inherit a llama.cpp-only flag: serverz
exits on unknown options instead of ignoring them.

The default backend is llama.cpp and its generated argv is byte-for-byte the
command this project launched before inferzero support existed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


BACKEND_LLAMA_CPP = "llama_cpp"
BACKEND_INFERZERO = "inferzero"
SERVER_BACKENDS: Tuple[str, ...] = (BACKEND_LLAMA_CPP, BACKEND_INFERZERO)
DEFAULT_BACKEND = BACKEND_LLAMA_CPP

# Tool key (as used by ``ToolManager``) -> executable basename. The UI name
# "inferzero" is a product name; the binary it launches is ``serverz``.
TOOL_EXECUTABLES: Dict[str, str] = {
    "llama-server": "llama-server",
    "inferzero": "serverz",
}

# ``asr_server.backend`` empty string means "follow server.backend".
ASR_BACKEND_FOLLOW = ""

FIT_MODES: Tuple[str, ...] = ("auto", "speed", "context", "weights")
NPU_MODES: Tuple[str, ...] = ("", "on", "off", "force")

# Fields llama-server's /props response is known by. Kept here so the probe and
# tests share one definition; inferzero is recognised by its ``engine`` field.
LLAMA_PROPS_MARKERS = frozenset({
    "total_slots",
    "model_path",
    "default_generation_settings",
    "chat_template",
    "modalities",
})


@dataclass(frozen=True)
class BackendSpec:
    """What one local backend can do and how to talk to it."""

    id: str
    display_name: str
    tool_name: str
    exe_name: str
    exe_config_key: str
    probe_args: Tuple[str, ...]
    max_chat_slots: int
    supports_kv_cache: bool
    supports_flash_attn: bool
    supports_dflash: bool
    supports_device: bool
    supports_cont_batching: bool
    local_ready_timeout: float


BACKEND_SPECS: Dict[str, BackendSpec] = {
    BACKEND_LLAMA_CPP: BackendSpec(
        id=BACKEND_LLAMA_CPP,
        display_name="llama-server",
        tool_name="llama-server",
        exe_name=TOOL_EXECUTABLES["llama-server"],
        exe_config_key="paths.server_exe",
        probe_args=("--version",),
        max_chat_slots=16,
        supports_kv_cache=True,
        supports_flash_attn=True,
        supports_dflash=True,
        supports_device=True,
        supports_cont_batching=True,
        local_ready_timeout=120.0,
    ),
    BACKEND_INFERZERO: BackendSpec(
        id=BACKEND_INFERZERO,
        display_name="inferzero",
        tool_name="inferzero",
        exe_name=TOOL_EXECUTABLES["inferzero"],
        exe_config_key="paths.inferzero_exe",
        # serverz has no --version; an unknown option is fatal, so probe with --help.
        probe_args=("--help",),
        max_chat_slots=8,
        supports_kv_cache=False,
        supports_flash_attn=False,
        supports_dflash=False,
        supports_device=False,
        supports_cont_batching=False,
        # First start may tune/compile kernels and write expert files.
        local_ready_timeout=300.0,
    ),
}


def normalize_backend(value: Any) -> str:
    """Return a known backend id; an unknown or empty value is llama.cpp.

    ``value`` comes from a hand-editable JSON file, so it may be a list or a
    dict; dict membership would raise ``TypeError`` for those. Type-checking
    first keeps a malformed config from crashing the UI at startup.
    """
    if isinstance(value, str) and value in BACKEND_SPECS:
        return value
    return DEFAULT_BACKEND


def get_backend_spec(value: Any) -> BackendSpec:
    return BACKEND_SPECS[normalize_backend(value)]


def display_name(value: Any) -> str:
    return get_backend_spec(value).display_name


def backend_ready_timeout(value: Any) -> float:
    return get_backend_spec(value).local_ready_timeout


def _config_get(config_manager, key: str, default: Any) -> Any:
    if config_manager is None:
        return default
    try:
        return config_manager.get(key, default)
    except Exception:
        return default


def current_server_backend(config_manager) -> str:
    """The backend that starts the local LLM (and, unless overridden, ASR)."""
    return normalize_backend(_config_get(config_manager, "server.backend", DEFAULT_BACKEND))


def set_server_backend(config_manager, backend: str) -> str:
    value = normalize_backend(backend)
    if config_manager is not None:
        config_manager.set("server.backend", value)
    return value


def current_asr_local_backend(config_manager) -> str:
    """The ASR backend: ``asr_server.backend`` when set, else the LLM backend."""
    value = _config_get(config_manager, "asr_server.backend", ASR_BACKEND_FOLLOW)
    if value in ("", None):
        return current_server_backend(config_manager)
    return normalize_backend(value)


def set_asr_local_backend(config_manager, backend: str) -> None:
    value = backend if backend in ("", None) else normalize_backend(backend)
    if config_manager is not None:
        config_manager.set("asr_server.backend", value or "")


@dataclass(frozen=True)
class InferzeroOptions:
    """inferzero-only runtime switches (``server.inferzero`` in config)."""

    gpus: int = 1
    fit: str = "auto"
    budget_gb: float = 0.0
    fast: bool = False
    npu: str = ""
    expert_cache_gb: float = 0.0
    prefix_cache_gb: float = 0.0
    no_prefix_cache: bool = False
    extra_args: Tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config_manager) -> "InferzeroOptions":
        data = _config_get(config_manager, "server.inferzero", {})
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Any) -> "InferzeroOptions":
        if not isinstance(data, dict):
            data = {}
        return cls(
            gpus=_clamp_int(data.get("gpus", 1), 1, 64, 1),
            fit=_choice(data.get("fit", "auto"), FIT_MODES, "auto"),
            budget_gb=_non_negative_float(data.get("budget_gb", 0.0)),
            fast=bool(data.get("fast", False)),
            npu=_choice(data.get("npu", ""), NPU_MODES, ""),
            expert_cache_gb=_non_negative_float(data.get("expert_cache_gb", 0.0)),
            prefix_cache_gb=_non_negative_float(data.get("prefix_cache_gb", 0.0)),
            no_prefix_cache=bool(data.get("no_prefix_cache", False)),
            extra_args=_string_tuple(data.get("extra_args", ())),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "gpus": self.gpus,
            "fit": self.fit,
            "budget_gb": self.budget_gb,
            "fast": self.fast,
            "npu": self.npu,
            "expert_cache_gb": self.expert_cache_gb,
            "prefix_cache_gb": self.prefix_cache_gb,
            "no_prefix_cache": self.no_prefix_cache,
            "extra_args": list(self.extra_args),
        }


@dataclass(frozen=True)
class LLMCommandParams:
    """Everything either backend may need to start the chat server."""

    model_path: str
    port: int
    host: str
    context_size: int
    parallel: int = 1
    gpu_layers: int = 99
    batch_size: int = 512
    flash_attn: bool = True
    cont_batching: bool = True
    cache_type_k: Optional[str] = "q8_0"
    cache_type_v: Optional[str] = "q8_0"
    dflash_enabled: bool = False
    dflash_model_path: str = ""
    dflash_n_max: int = 6
    dflash_gpu_layers: str = "all"
    dflash_device: str = "Vulkan0"
    mmproj_path: str = ""
    device: str = ""
    extra_args: Tuple[str, ...] = ()
    alias: str = ""
    inferzero: InferzeroOptions = field(default_factory=InferzeroOptions)


@dataclass(frozen=True)
class ASRCommandParams:
    """Everything either backend may need to start the speech server."""

    model_path: str
    port: int
    host: str
    mmproj_path: str = ""
    device: str = ""
    gpu_layers: int = 99
    context_size: int = 4096
    batch_size: int = 512
    flash_attn: bool = True
    model_alias: str = "qwen3-asr"
    asr_slots: int = 1
    extra_args: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedProps:
    """The parts of ``/props`` this project consumes, for either backend."""

    backend: str
    model: Optional[str] = None
    slots: Optional[int] = None
    context_size: Optional[int] = None
    model_path: Optional[str] = None
    ready: bool = True


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _non_negative_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number > 0 else 0.0


def _choice(value: Any, choices: Sequence[str], default: str) -> str:
    return value if value in choices else default


def _string_tuple(value: Any) -> Tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item).strip())
    return ()


def _number(value: float) -> str:
    """Format a GiB value without a trailing ``.0`` when it is whole."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _inferzero_kernel_args(executable: Any, extra_args: Iterable[str] = ()) -> List[str]:
    """Point ``serverz`` at the package's ``zero/kernels`` when it ships beside it.

    serverz resolves its kernel sources relative to the current directory
    (``zero/kernels``), which is not the package root when the desktop app
    launches it from elsewhere.  A release unpacked as
    ``<package>/bin/serverz.exe`` keeps them in ``<package>/zero/kernels``, so
    both commands pass that explicitly.  A user-supplied ``--kernels`` wins.
    """
    args = [str(item) for item in extra_args]
    if any(arg == "--kernels" or arg.startswith("--kernels=") for arg in args):
        return []
    executable_path = Path(str(executable))
    if executable_path.parent == Path("."):
        return []
    kernels = executable_path.parent.parent / "zero" / "kernels"
    return ["--kernels", str(kernels)] if kernels.is_dir() else []


def build_llm_command(executable: Any, backend: str, params: LLMCommandParams) -> List[str]:
    """Build the chat-server argv for ``backend``.

    The llama.cpp branch reproduces the historical command exactly; the
    inferzero branch is a strict whitelist and never emits llama.cpp flags.
    """
    backend = normalize_backend(backend)
    exe = str(executable)
    if backend == BACKEND_INFERZERO:
        slots = _clamp_int(params.parallel, 1, 8, 1)
        options = params.inferzero
        cmd = [
            exe,
            "-m", params.model_path,
            "--port", str(params.port),
            "--host", params.host,
            "-c", str(params.context_size),
            "--slots", str(slots),
            "--no-swap",
            "--no-webui",
            "--whisper", "off",
            "--asr", "off",
        ]
        if params.alias:
            cmd += ["--alias", params.alias]
        if params.mmproj_path:
            cmd += ["--mmproj", params.mmproj_path]
        if options.gpus > 1:
            cmd += ["--gpus", str(options.gpus)]
        # --budget and --fit are mutually exclusive; budget wins.
        if options.budget_gb > 0:
            cmd += ["--budget", _number(options.budget_gb)]
        elif options.fit != "auto":
            cmd += ["--fit", options.fit]
        if options.fast:
            cmd += ["--fast"]
        if options.npu:
            cmd += ["--npu", options.npu]
        if options.expert_cache_gb > 0:
            cmd += ["--expert-cache-gb", _number(options.expert_cache_gb)]
        if options.no_prefix_cache:
            cmd += ["--no-prefix-cache"]
        elif options.prefix_cache_gb > 0:
            cmd += ["--prefix-cache-gb", _number(options.prefix_cache_gb)]
        cmd += _inferzero_kernel_args(
            exe, [*options.extra_args, *params.extra_args])
        cmd += list(options.extra_args)
        cmd += list(params.extra_args)
        return cmd

    # llama.cpp: unchanged ordering and values.
    cmd = [
        exe,
        "-m", params.model_path,
        "--port", str(params.port),
        "--host", params.host,
        "-ngl", str(params.gpu_layers),
        "-c", str(params.context_size),
        "-b", str(params.batch_size),
    ]
    if params.parallel and params.parallel > 0:
        cmd += ["--parallel", str(params.parallel)]
    if params.cont_batching:
        cmd += ["--cont-batching"]
    if params.flash_attn or params.dflash_enabled:
        cmd += ["--flash-attn", "on"]
    if params.cache_type_k:
        cmd += ["--cache-type-k", params.cache_type_k]
    if params.cache_type_v:
        cmd += ["--cache-type-v", params.cache_type_v]
    if params.dflash_enabled:
        cmd += [
            "--spec-draft-model", params.dflash_model_path,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(params.dflash_n_max),
            "--spec-draft-ngl", params.dflash_gpu_layers,
        ]
        if params.dflash_device:
            cmd += ["--spec-draft-device", params.dflash_device]
        cmd += ["--jinja"]
    if params.mmproj_path:
        cmd += ["--mmproj", params.mmproj_path]
    if params.device:
        cmd += ["--device", params.device]
    cmd += list(params.extra_args)
    return cmd


def build_asr_command(executable: Any, backend: str, params: ASRCommandParams) -> List[str]:
    """Build the speech-server argv for ``backend``."""
    backend = normalize_backend(backend)
    exe = str(executable)
    if backend == BACKEND_INFERZERO:
        # Speech-only process: -m none with --no-swap would be refused, so never
        # emit --no-swap here. The mmproj is discovered beside the ASR GGUF.
        slots = _clamp_int(params.asr_slots, 1, 4, 1)
        return [
            exe,
            "-m", "none",
            "--port", str(params.port),
            "--host", params.host,
            "--asr", params.model_path,
            "--asr-slots", str(slots),
            "--whisper", "off",
            "--no-webui",
            *_inferzero_kernel_args(exe, params.extra_args),
            *params.extra_args,
        ]

    # llama.cpp: the historical ASR command (no KV flags, no alias).
    cmd = [
        exe,
        "-m", params.model_path,
        "--port", str(params.port),
        "--host", params.host,
        "-ngl", str(params.gpu_layers),
        "-c", str(params.context_size),
        "-b", str(params.batch_size),
        "--parallel", "1",
        "--cont-batching",
    ]
    if params.flash_attn:
        cmd += ["--flash-attn", "on"]
    if params.mmproj_path:
        cmd += ["--mmproj", params.mmproj_path]
    if params.device:
        cmd += ["--device", params.device]
    cmd += list(params.extra_args)
    return cmd


def parse_props(payload: Any) -> Optional[ParsedProps]:
    """Parse a ``/props`` body for either backend; None when unrecognised."""
    if not isinstance(payload, dict):
        return None

    if payload.get("engine") == "inferzero":
        model = payload.get("model")
        model = model if isinstance(model, str) else None
        try:
            context = int(payload.get("n_ctx"))
        except (TypeError, ValueError):
            context = None
        stats = payload.get("stats")
        slots = None
        if isinstance(stats, dict):
            try:
                slots = int(stats.get("slots"))
            except (TypeError, ValueError):
                slots = None
        if slots is not None and slots < 1:
            slots = None
        if context is not None and context < 1:
            context = None
        # An ASR-only process (or one whose model failed to load) answers 200
        # with an empty model and n_ctx 0; that is not ready for translation.
        ready = bool(model) and context is not None
        return ParsedProps(
            backend=BACKEND_INFERZERO,
            model=model,
            slots=slots,
            context_size=context,
            ready=ready,
        )

    if payload.keys() & LLAMA_PROPS_MARKERS:
        slots = payload.get("total_slots")
        if not isinstance(slots, int) or slots < 1:
            slots = None
        context = None
        generation = payload.get("default_generation_settings")
        if isinstance(generation, dict):
            value = generation.get("n_ctx")
            if isinstance(value, int) and value > 0:
                context = value
        model_path = payload.get("model_path")
        if not isinstance(model_path, str):
            model_path = None
        return ParsedProps(
            backend=BACKEND_LLAMA_CPP,
            slots=slots,
            context_size=context,
            model_path=model_path,
            ready=True,
        )

    return None
