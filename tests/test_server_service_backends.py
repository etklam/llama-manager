"""Backend routing tests for ManagedLLMService / ManagedASRService."""
from pathlib import Path

import pytest

from server_backend import BACKEND_INFERZERO, BACKEND_LLAMA_CPP
from server_service import ManagedASRService, ManagedLLMService


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


class _Models:
    def __init__(self, path: Path):
        self.path = path

    def get_model_path(self, name):
        return str(self.path)


class _Tools:
    def __init__(self, llama: Path, inferzero: Path):
        self.paths = {
            "llama-server": llama,
            "inferzero": inferzero,
        }

    def resolve(self, name):
        return self.paths[name]


class _Server:
    def __init__(self):
        self.running = False
        self.port = None
        self.kwargs = None
        self.asr_kwargs = None
        self.backend = None
        self.executable = None

    def set_backend(self, backend):
        self.backend = backend

    def set_executable(self, path):
        self.executable = Path(path)

    def start(self, **kwargs):
        self.kwargs = kwargs
        self.running = True

    def start_asr(self, **kwargs):
        self.asr_kwargs = kwargs
        self.running = True

    def stop(self):
        self.running = False

    def force_stop(self):
        self.running = False


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "qwen.gguf"
    path.write_bytes(b"gguf")
    return path


def _llm_config(model_file, backend=BACKEND_INFERZERO):
    return _Config({
        "server.backend": backend,
        "server.port": 8080,
        "server.host": "127.0.0.1",
        "server.context_size": 16384,
        "server.batch_size": 512,
        "server.parallel": 3,
        "server.gpu_layers": 99,
        "server.flash_attn": True,
        "server.cont_batching": True,
        "server.cache_type_k": "q8_0",
        "server.cache_type_v": "q8_0",
        "server.dflash_enabled": False,
        "server.inferzero": {"gpus": 1, "fit": "auto"},
        "paths.inferzero_exe": "/tools/inferzero/bin/serverz.exe",
        "paths.server_exe": "/tools/llama/llama-server.exe",
    })


class TestManagedLLMBackend:
    def test_sync_executable_picks_inferzero(self, model_file):
        config = _llm_config(model_file)
        server = _Server()
        service = ManagedLLMService(
            server, _Models(model_file), config,
            _Tools(Path("/tools/llama/llama-server.exe"),
                   Path("/tools/inferzero/bin/serverz.exe")),
        )
        service.sync_executable()
        assert server.backend == BACKEND_INFERZERO
        assert server.executable == Path("/tools/inferzero/bin/serverz.exe")

    def test_start_passes_inferzero_contract(self, model_file):
        config = _llm_config(model_file)
        server = _Server()
        service = ManagedLLMService(
            server, _Models(model_file), config, None)
        service.start_or_switch("qwen")

        assert server.kwargs["backend"] == BACKEND_INFERZERO
        assert server.kwargs["alias"] == "qwen"
        assert server.kwargs["inferzero_options"] is not None
        assert service.active_backend == BACKEND_INFERZERO
        assert config.get("server.port") == 8080

    def test_backend_change_restarts_same_model(self, model_file):
        config = _llm_config(model_file, backend=BACKEND_LLAMA_CPP)
        server = _Server()
        service = ManagedLLMService(
            server, _Models(model_file), config, None)
        service.start_or_switch("qwen")
        assert server.kwargs["backend"] == BACKEND_LLAMA_CPP
        assert service.active_backend == BACKEND_LLAMA_CPP

        config.set("server.backend", BACKEND_INFERZERO)
        service.start_or_switch("qwen")
        assert server.kwargs["backend"] == BACKEND_INFERZERO
        assert service.active_backend == BACKEND_INFERZERO


class TestManagedASRBackend:
    def _config(self, model_file, backend):
        return _Config({
            "server.backend": backend,
            "asr_server.backend": backend,
            "asr_server.model_path": str(model_file),
            "asr_server.mmproj_path": "/models/mmproj.gguf",
            "asr_server.port": 8081,
            "asr_server.host": "127.0.0.1",
            "asr_server.device": "Vulkan0",
            "asr_server.gpu_layers": 99,
            "asr_server.context_size": 4096,
            "asr_server.batch_size": 512,
            "asr_server.flash_attn": True,
            "asr_server.model_alias": "qwen3-asr",
            "asr_server.asr_slots": 2,
            "asr_server.inferzero_extra_args": [],
            "paths.inferzero_exe": "/tools/inferzero/bin/serverz.exe",
            "paths.server_exe": "/tools/llama/llama-server.exe",
        })

    def test_inferzero_asr_is_speech_only(self, model_file):
        config = self._config(model_file, BACKEND_INFERZERO)
        server = _Server()
        service = ManagedASRService(server, config, None)
        service.start()

        assert server.asr_kwargs["backend"] == BACKEND_INFERZERO
        assert server.asr_kwargs["asr_slots"] == 2
        assert server.asr_kwargs["model_path"] == str(model_file)
        assert "mmproj_path" not in server.asr_kwargs
        assert "device" not in server.asr_kwargs
        assert service.active_backend == BACKEND_INFERZERO
        assert config.get("whisper.backend") == "qwen3_asr_api"
        assert config.get("asr_server.asr_slots") == 2

    def test_llama_asr_keeps_existing_kwargs(self, model_file, tmp_path):
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"gguf")
        config = self._config(model_file, BACKEND_LLAMA_CPP)
        config.set("asr_server.mmproj_path", str(mmproj))
        server = _Server()
        service = ManagedASRService(server, config, None)
        service.start()

        assert server.kwargs["mmproj_path"] == str(mmproj)
        assert server.kwargs["device"] == "Vulkan0"
        assert "backend" not in server.kwargs
        assert service.active_backend == BACKEND_LLAMA_CPP
