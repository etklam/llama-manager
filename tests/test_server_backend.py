"""Tests for the local backend table and both argv contracts."""
from pathlib import Path

import pytest

from server_backend import (
    ASR_BACKEND_FOLLOW,
    ASRCommandParams,
    BACKEND_INFERZERO,
    BACKEND_LLAMA_CPP,
    InferzeroOptions,
    LLMCommandParams,
    build_asr_command,
    build_llm_command,
    current_asr_local_backend,
    current_server_backend,
    normalize_backend,
    parse_props,
    set_asr_local_backend,
    set_server_backend,
)


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


LLAMA_ONLY_FLAGS = frozenset({
    "-ngl", "--parallel", "--cont-batching", "--flash-attn",
    "--cache-type-k", "--cache-type-v", "--spec-draft-model",
    "--spec-type", "--spec-draft-n-max", "--spec-draft-ngl",
    "--spec-draft-device", "--jinja", "--device", "-b",
})


def _llm_params(**overrides):
    values = dict(
        model_path="/models/qwen.gguf",
        port=8080,
        host="127.0.0.1",
        context_size=16384,
        parallel=3,
        gpu_layers=99,
        batch_size=512,
        alias="qwen",
    )
    values.update(overrides)
    return LLMCommandParams(**values)


class TestLlamaCommand:
    def test_llm_argv_is_unchanged(self):
        cmd = build_llm_command(
            Path("llama-server.exe"), BACKEND_LLAMA_CPP, _llm_params())
        assert cmd == [
            "llama-server.exe",
            "-m", "/models/qwen.gguf",
            "--port", "8080",
            "--host", "127.0.0.1",
            "-ngl", "99",
            "-c", "16384",
            "-b", "512",
            "--parallel", "3",
            "--cont-batching",
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
        ]

    def test_llm_dflash_flags(self):
        cmd = build_llm_command(
            "llama-server", BACKEND_LLAMA_CPP,
            _llm_params(
                flash_attn=False, dflash_enabled=True,
                dflash_model_path="/models/draft.gguf",
                dflash_device="Vulkan0",
            ),
        )
        assert cmd[cmd.index("--flash-attn") + 1] == "on"
        assert cmd[cmd.index("--spec-draft-model") + 1] == "/models/draft.gguf"
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dflash"
        assert "--jinja" in cmd

    def test_asr_argv_is_unchanged(self):
        cmd = build_asr_command(
            "llama-server.exe", BACKEND_LLAMA_CPP,
            ASRCommandParams(
                model_path="/models/asr.gguf",
                port=8081,
                host="127.0.0.1",
                mmproj_path="/models/mmproj.gguf",
                device="Vulkan0",
            ),
        )
        assert cmd == [
            "llama-server.exe",
            "-m", "/models/asr.gguf",
            "--port", "8081",
            "--host", "127.0.0.1",
            "-ngl", "99",
            "-c", "4096",
            "-b", "512",
            "--parallel", "1",
            "--cont-batching",
            "--flash-attn", "on",
            "--mmproj", "/models/mmproj.gguf",
            "--device", "Vulkan0",
        ]


class TestInferzeroCommand:
    def test_llm_argv_is_a_strict_whitelist(self):
        cmd = build_llm_command(
            "serverz.exe", BACKEND_INFERZERO, _llm_params())
        assert cmd == [
            "serverz.exe",
            "-m", "/models/qwen.gguf",
            "--port", "8080",
            "--host", "127.0.0.1",
            "-c", "16384",
            "--slots", "3",
            "--no-swap",
            "--no-webui",
            "--whisper", "off",
            "--asr", "off",
            "--alias", "qwen",
        ]
        for flag in LLAMA_ONLY_FLAGS:
            assert flag not in cmd

    def test_llm_slots_are_clamped_to_eight(self):
        cmd = build_llm_command(
            "serverz", BACKEND_INFERZERO, _llm_params(parallel=16))
        assert cmd[cmd.index("--slots") + 1] == "8"

    def test_budget_excludes_fit(self):
        options = InferzeroOptions(fit="speed", budget_gb=12)
        cmd = build_llm_command(
            "serverz", BACKEND_INFERZERO,
            _llm_params(inferzero=options))
        assert cmd[cmd.index("--budget") + 1] == "12"
        assert "--fit" not in cmd

    def test_fit_is_used_without_budget(self):
        options = InferzeroOptions(fit="context")
        cmd = build_llm_command(
            "serverz", BACKEND_INFERZERO,
            _llm_params(inferzero=options))
        assert cmd[cmd.index("--fit") + 1] == "context"
        assert "--budget" not in cmd

    def test_other_inferzero_options(self):
        options = InferzeroOptions(
            gpus=2, fast=True, npu="force",
            expert_cache_gb=6, prefix_cache_gb=4,
            extra_args=("--log-verbosity", "warn"),
        )
        cmd = build_llm_command(
            "serverz", BACKEND_INFERZERO,
            _llm_params(inferzero=options))
        assert cmd[cmd.index("--gpus") + 1] == "2"
        assert "--fast" in cmd
        assert cmd[cmd.index("--npu") + 1] == "force"
        assert cmd[cmd.index("--expert-cache-gb") + 1] == "6"
        assert cmd[cmd.index("--prefix-cache-gb") + 1] == "4"
        assert cmd[-2:] == ["--log-verbosity", "warn"]

    def test_asr_argv_never_uses_llama_flags(self):
        cmd = build_asr_command(
            "serverz.exe", BACKEND_INFERZERO,
            ASRCommandParams(
                model_path="/models/Qwen3-ASR.gguf",
                port=8081,
                host="127.0.0.1",
                asr_slots=2,
                mmproj_path="/ignored/mmproj.gguf",
                device="Vulkan0",
            ),
        )
        assert cmd == [
            "serverz.exe",
            "-m", "none",
            "--port", "8081",
            "--host", "127.0.0.1",
            "--asr", "/models/Qwen3-ASR.gguf",
            "--asr-slots", "2",
            "--whisper", "off",
            "--no-webui",
        ]
        for flag in ("--no-swap", "--slots", "-c", "-ngl", "-b",
                     "--mmproj", "--device", "--flash-attn",
                     "--parallel", "--cont-batching"):
            assert flag not in cmd

    def test_asr_slots_are_clamped(self):
        cmd = build_asr_command(
            "serverz", BACKEND_INFERZERO,
            ASRCommandParams(
                model_path="/m.gguf", port=8081, host="127.0.0.1",
                asr_slots=9))
        assert cmd[cmd.index("--asr-slots") + 1] == "4"

    @staticmethod
    def _packaged_exe(tmp_path):
        package = tmp_path / "inferzero"
        (package / "bin").mkdir(parents=True)
        kernels = package / "zero" / "kernels"
        kernels.mkdir(parents=True)
        return package / "bin" / "serverz.exe", kernels

    def test_llm_finds_packaged_kernels_from_any_cwd(self, tmp_path):
        exe, kernels = self._packaged_exe(tmp_path)
        cmd = build_llm_command(exe, BACKEND_INFERZERO, _llm_params())
        assert cmd[cmd.index("--kernels") + 1] == str(kernels)

    def test_asr_finds_packaged_kernels_from_any_cwd(self, tmp_path):
        exe, kernels = self._packaged_exe(tmp_path)
        cmd = build_asr_command(
            exe, BACKEND_INFERZERO,
            ASRCommandParams(
                model_path="/m.gguf", port=8081, host="127.0.0.1"))
        assert cmd[cmd.index("--kernels") + 1] == str(kernels)

    def test_user_kernels_argument_is_not_duplicated(self, tmp_path):
        exe, _ = self._packaged_exe(tmp_path)
        options = InferzeroOptions(extra_args=("--kernels", "D:/my/kernels"))
        cmd = build_llm_command(
            exe, BACKEND_INFERZERO, _llm_params(inferzero=options))
        assert cmd.count("--kernels") == 1
        assert cmd[cmd.index("--kernels") + 1] == "D:/my/kernels"


class TestParseProps:
    def test_inferzero_ready(self):
        parsed = parse_props({
            "engine": "inferzero",
            "model": "qwen3.8-27b",
            "n_ctx": 16384,
            "stats": {"slots": 3},
            "modalities": {"vision": False, "audio": False},
        })
        assert parsed is not None
        assert parsed.backend == BACKEND_INFERZERO
        assert parsed.ready is True
        assert parsed.slots == 3
        assert parsed.context_size == 16384

    def test_inferzero_without_a_chat_model_is_not_ready(self):
        parsed = parse_props({
            "engine": "inferzero", "model": "", "n_ctx": 0,
            "modalities": {"vision": False, "audio": True},
        })
        assert parsed is not None
        assert parsed.ready is False
        assert parsed.slots is None

    def test_llama_payload(self):
        parsed = parse_props({
            "total_slots": 2,
            "model_path": "/models/gemma.gguf",
            "default_generation_settings": {"n_ctx": 4096},
        })
        assert parsed is not None
        assert parsed.backend == BACKEND_LLAMA_CPP
        assert parsed.ready is True
        assert parsed.slots == 2
        assert parsed.context_size == 4096

    def test_unrelated_json_is_rejected(self):
        assert parse_props({"service": "other"}) is None
        assert parse_props({}) is None
        assert parse_props([]) is None


class TestBackendConfig:
    def test_unknown_backend_normalizes_to_llama(self):
        assert normalize_backend("nonsense") == BACKEND_LLAMA_CPP
        assert normalize_backend(None) == BACKEND_LLAMA_CPP

    def test_unhashable_backend_value_does_not_crash(self):
        # config.json is hand-editable; a list must fall back, not raise
        # "unhashable type: 'list'" while the UI is being constructed.
        assert normalize_backend([]) == BACKEND_LLAMA_CPP
        assert normalize_backend({}) == BACKEND_LLAMA_CPP
        cm = _Config({"server.backend": []})
        assert current_server_backend(cm) == BACKEND_LLAMA_CPP
    def test_server_backend_roundtrip(self):
        cm = _Config()
        assert current_server_backend(cm) == BACKEND_LLAMA_CPP
        assert set_server_backend(cm, BACKEND_INFERZERO) == BACKEND_INFERZERO
        assert current_server_backend(cm) == BACKEND_INFERZERO

    def test_asr_backend_follows_llm_by_default(self):
        cm = _Config({"server.backend": BACKEND_INFERZERO})
        assert current_asr_local_backend(cm) == BACKEND_INFERZERO

    def test_asr_backend_override(self):
        cm = _Config({
            "server.backend": BACKEND_INFERZERO,
            "asr_server.backend": BACKEND_LLAMA_CPP,
        })
        assert current_asr_local_backend(cm) == BACKEND_LLAMA_CPP

    def test_asr_follow_is_persisted_as_empty(self):
        cm = _Config()
        set_asr_local_backend(cm, ASR_BACKEND_FOLLOW)
        assert cm.values["asr_server.backend"] == ""
