"""ServerController - Manages llama.cpp server process lifecycle."""
import subprocess
import socket
import os
import signal
from contextlib import contextmanager
from collections import deque
from functools import wraps
import threading
import time
from pathlib import Path
from typing import Optional, Callable

from server_backend import (
    ASRCommandParams,
    BACKEND_LLAMA_CPP,
    InferzeroOptions,
    LLMCommandParams,
    build_asr_command,
    build_llm_command,
    display_name,
    get_backend_spec,
    normalize_backend,
)


class ServerBusyError(RuntimeError):
    pass


def owned_operation(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._state_lock:
            self._check_owner()
            return method(self, *args, **kwargs)
    return wrapped


class ServerController:
    """Manages the llama.cpp server subprocess lifecycle."""

    def __init__(self, server_exe: Path, log_callback: Callable[[str], None]):
        """Create controller.

        Args:
            server_exe: Path to the platform's llama-server executable
            log_callback: Function to call with each line of server output
        """
        self._state_lock = threading.RLock()
        self._lease_owner = None
        self._lease_name = None
        self.last_command = None
        self.logs = deque(maxlen=4000)
        self._server_exe = server_exe
        self._backend = BACKEND_LLAMA_CPP
        self._log_callback = log_callback
        self._process: Optional[subprocess.Popen] = None
        self._running = False
        self._port: Optional[int] = None
        self._log_thread: Optional[threading.Thread] = None
        self._log_thread_stopped = False  # Flag to track if log thread ended naturally

    def set_executable(self, server_exe: Path) -> None:
        """Use a different server binary for the next start."""
        with self._state_lock:
            if self._running:
                raise RuntimeError("Cannot change the server executable while running")
            self._server_exe = Path(server_exe)

    @property
    def executable(self) -> Path:
        return Path(self._server_exe)

    def set_backend(self, backend: str) -> None:
        """Use a different local engine for the next start."""
        with self._state_lock:
            if self._running:
                raise RuntimeError("Cannot change the server backend while running")
            self._backend = normalize_backend(backend)

    @property
    def backend(self) -> str:
        return self._backend

    @owned_operation
    def start(self, model_path: str, port: int, host: str,
              gpu_layers: int, context_size: int, batch_size: int,
              parallel: int = 1, flash_attn: bool = True,
              cont_batching: bool = True,
              cache_type_k: Optional[str] = "q8_0",
              cache_type_v: Optional[str] = "q8_0",
              dflash_enabled: bool = False,
              dflash_model_path: str = "",
              dflash_n_max: int = 6,
              dflash_gpu_layers: str = "all",
              dflash_device: str = "Vulkan0",
              mmproj_path: str = "", device: str = "",
              extra_args: tuple = (),
              *, backend: Optional[str] = None, alias: str = "",
              inferzero_options: Optional[InferzeroOptions] = None) -> None:
        """Start the server with given params.

        Args:
            model_path: Path to the .gguf model file
            port: Port number for the server
            host: Host address to bind to
            gpu_layers: Number of GPU layers to offload
            context_size: Context window size
            batch_size: Batch size for processing
            parallel: Number of server slots (-np). >1 enables concurrent
                request handling; KV cache is split evenly across slots.
            flash_attn: Enable FlashAttention (--flash-attn on). Saves
                attention VRAM and is required by some builds for quantized KV.
            cont_batching: Enable continuous batching (--cont-batching).
            cache_type_k: KV cache K data type; defaults to "q8_0".
                Pass None to use llama.cpp's native default.
            cache_type_v: KV cache V data type; defaults to "q8_0".
                Pass None to use llama.cpp's native default.
            dflash_enabled: Enable DFlash speculative decoding.
            dflash_model_path: Path to the DFlash draft GGUF model.
            dflash_n_max: Maximum number of drafted tokens.
            dflash_gpu_layers: Draft model GPU layer setting.
            dflash_device: Optional draft model device.
            mmproj_path: Optional multimodal projector GGUF path.

        Raises:
            FileNotFoundError: If model_path doesn't exist
            RuntimeError: If server is already running
        """
        if self._running:
            raise RuntimeError("Server is already running")

        self._validate_executable()

        # Check model file exists
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Resolve the engine first: DFlash is a llama.cpp-only feature, so a
        # stale DFlash setting must not block an inferzero launch.
        effective_backend = normalize_backend(backend or self._backend)
        if (get_backend_spec(effective_backend).supports_dflash
                and dflash_enabled and not Path(dflash_model_path).is_file()):
            raise FileNotFoundError(
                f"DFlash draft model file not found: {dflash_model_path}"
            )
        if mmproj_path and not Path(mmproj_path).is_file():
            raise FileNotFoundError(
                f"Multimodal projector file not found: {mmproj_path}"
            )

        # Build command through the backend table. The llama.cpp branch is the
        # historical argv; inferzero gets a strict whitelist of its own flags.
        params = LLMCommandParams(
            model_path=model_path,
            port=port,
            host=host,
            context_size=context_size,
            parallel=parallel,
            gpu_layers=gpu_layers,
            batch_size=batch_size,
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
            device=device,
            extra_args=tuple(extra_args),
            alias=alias,
            inferzero=inferzero_options or InferzeroOptions(),
        )
        cmd = build_llm_command(self._server_exe, effective_backend, params)
        self.start_command(cmd, port, host=host)

    @owned_operation
    def start_asr(self, model_path: str, port: int, host: str, *,
                  backend: Optional[str] = None, mmproj_path: str = "",
                  device: str = "", gpu_layers: int = 99,
                  context_size: int = 4096, batch_size: int = 512,
                  flash_attn: bool = True, model_alias: str = "qwen3-asr",
                  asr_slots: int = 1, extra_args: tuple = ()) -> None:
        """Start a speech-only server with the selected local backend.

        llama.cpp runs a Qwen3-ASR chat GGUF plus projector; inferzero runs
        ``-m none --asr <gguf>`` and finds the projector beside the GGUF.
        """
        if self._running:
            raise RuntimeError("Server is already running")

        self._validate_executable()

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        effective_backend = normalize_backend(backend or self._backend)
        if (effective_backend == BACKEND_LLAMA_CPP and mmproj_path
                and not Path(mmproj_path).is_file()):
            raise FileNotFoundError(
                f"Multimodal projector file not found: {mmproj_path}")

        params = ASRCommandParams(
            model_path=model_path,
            port=port,
            host=host,
            mmproj_path=mmproj_path,
            device=device,
            gpu_layers=gpu_layers,
            context_size=context_size,
            batch_size=batch_size,
            flash_attn=flash_attn,
            model_alias=model_alias,
            asr_slots=asr_slots,
            extra_args=tuple(extra_args),
        )
        cmd = build_asr_command(self._server_exe, effective_backend, params)
        self.start_command(cmd, port, host=host)

    def _validate_executable(self) -> None:
        """Fail before touching the port when a configured binary is absent.

        A bare name is intentionally allowed so advanced users can keep a
        server on PATH; ``Popen`` then resolves it using the platform rules.
        Configured paths (the normal GUI path) are checked here to turn a
        cryptic process error into an actionable message.
        """
        executable = Path(self._server_exe)
        if executable.parent == Path("."):
            return
        if not executable.is_file():
            raise FileNotFoundError(
                f"{display_name(self._backend)} executable not found: {executable}")

    @contextmanager
    def lease(self, name):
        owner = threading.get_ident()
        with self._state_lock:
            if self._lease_owner is not None:
                raise ServerBusyError(f"Local server busy: {self._lease_name}")
            self._lease_owner, self._lease_name = owner, name
        try:
            yield self
        finally:
            with self._state_lock:
                self._lease_owner = self._lease_name = None

    def _check_owner(self):
        if self._lease_owner is not None and self._lease_owner != threading.get_ident():
            raise ServerBusyError(f"Local server busy: {self._lease_name}")

    @owned_operation
    def start_command(self, cmd, port, isolated=False, host=None):
        if self._process is not None or self._running:
            raise RuntimeError("Server is already running")
        # Never attach to an external listener, even if it speaks our API.
        # Bind the configured interface so a listener on another address is
        # still detected. A wildcard host is probed through loopback.
        probe_host = host or "127.0.0.1"
        if probe_host in ("0.0.0.0", "::"):
            probe_host = "127.0.0.1"
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name != "nt":
                # POSIX needs SO_REUSEADDR to avoid a false EADDRINUSE from
                # TIME_WAIT connections when the same port is restarted. On
                # Windows the option can make bind() succeed over a live
                # listener, which would defeat the check.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((probe_host, port))
        self.logs = deque(maxlen=4000)
        self._isolated_logs = isolated
        self.last_command = (tuple(cmd), port, isolated)
        # Start process
        popen_kwargs = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            encoding='utf-8',
            errors='replace',
            env=({k: v for k, v in os.environ.items()
                  if not k.startswith(('LLAMA_ARG_', 'MTMD_', 'GGML_'))}
                 if isolated else None),
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if os.name != "nt":
            # A server build may launch helper threads/processes.  Starting a
            # new session lets shutdown cover the whole process group without
            # touching unrelated tools on the host.
            popen_kwargs["start_new_session"] = True
        self._process = subprocess.Popen(
            cmd,
            **popen_kwargs,
        )

        self._running = True
        self._port = port
        self._log_thread_stopped = False

        # Start log monitoring thread
        self._log_thread = threading.Thread(
            target=self._monitor_logs,
            args=(self._process, self.logs, isolated),
            daemon=True
        )
        self._log_thread.start()

        # Give the thread a moment to start
        time.sleep(0.01)

    def _stop_process_locked(self) -> None:
        """Terminate the tracked process. Caller holds ``_state_lock``."""
        process = self._process
        if process is None:
            return
        pid = getattr(process, "pid", None)
        grouped = os.name != "nt" and isinstance(pid, int) and pid > 0
        if grouped:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                process.terminate()
        else:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if grouped:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    process.kill()
            else:
                process.kill()
            process.wait(timeout=5)
        if self._process is process:
            self._running = False
            self._port = None
            self._process = None

    @owned_operation
    def stop(self) -> None:
        """Stop only our tracked process; retain ownership on failure."""
        self._stop_process_locked()

    def force_stop(self) -> None:
        """Stop regardless of an active lease.

        Application shutdown cannot wait for a translation worker to release
        its lease; leaving llama-server alive after the window closes is worse
        than interrupting an in-flight request. This is intentionally not an
        ``owned_operation``: it clears the lease first, then stops under the
        same state lock.
        """
        with self._state_lock:
            self._lease_owner = self._lease_name = None
            self._stop_process_locked()

    @property
    def running(self) -> bool:
        """Is the server currently running?"""
        return self._running

    def assert_alive(self):
        with self._state_lock:
            if self._process is None or self._process.poll() is not None:
                raise RuntimeError('Managed server process is no longer alive')

    @property
    def port(self) -> Optional[int]:
        """The port the server is running on, or None."""
        return self._port

    def _monitor_logs(self, process=None, log_lines=None, isolated=None) -> None:
        """Monitor server stdout and call log callback for each line.

        Runs in a background thread.
        """
        process = process or self._process
        log_lines = self.logs if log_lines is None else log_lines
        isolated = getattr(self, '_isolated_logs', False) if isolated is None else isolated
        if not process:
            return

        try:
            for line in iter(process.stdout.readline, ''):
                if not line:
                    break

                line = line.strip()
                if line:
                    log_lines.append(line)
                    if not isolated:
                        self._log_callback(line)

        except Exception as e:
            # Log errors only if server is supposed to be running
            if self._running:
                self._log_callback(f"Error monitoring server logs: {e}")

        # Server process has ended
        # Only mark as stopped if the process actually died (poll returns exit code)
        # In tests with mocks, the process might still be "running"
        with self._state_lock:
            if self._process is process and process.poll() is not None:
                self._running = False
                self._port = None
                self._process = None
