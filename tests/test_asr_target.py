"""Tests for asr_target: ASR backend config, URL checks, secret hygiene, probing."""
from __future__ import annotations

import json
from unittest.mock import Mock

import httpx
import pytest

from asr_target import (
    ASR_SESSION_KEYS,
    ASR_SESSION_KEY_ID,
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    DEFAULT_API_BASE_URL,
    current_asr_backend,
    is_loopback_url,
    normalize_asr_base_url,
    probe_asr_endpoint,
    resolve_asr_api_config,
    set_asr_backend,
    urls_target_same_endpoint,
    validate_asr_api_config,
)
from config_manager import ConfigManager


@pytest.fixture
def cm(tmp_path):
    manager = ConfigManager(str(tmp_path / "cfg.json"))
    manager.load()
    return manager


@pytest.fixture(autouse=True)
def clean_asr_session_keys():
    ASR_SESSION_KEYS.clear()
    yield
    ASR_SESSION_KEYS.clear()


class TestNormalizeAsrBaseUrl:

    def test_trims_whitespace_and_trailing_slash(self):
        assert normalize_asr_base_url("  http://127.0.0.1:8081/v1/  ") == "http://127.0.0.1:8081/v1"

    def test_strips_pasted_v1_audio_transcriptions(self):
        assert normalize_asr_base_url(
            "http://127.0.0.1:8081/v1/audio/transcriptions"
        ) == "http://127.0.0.1:8081/v1"

    def test_strips_bare_audio_transcriptions_and_adds_v1(self):
        assert normalize_asr_base_url(
            "http://127.0.0.1:8081/audio/transcriptions"
        ) == "http://127.0.0.1:8081/v1"

    def test_strips_chat_completions_and_leaves_bare_host_alone(self):
        assert normalize_asr_base_url(
            "https://api.example.com/chat/completions"
        ) == "https://api.example.com/v1"
        assert normalize_asr_base_url("http://192.168.1.5:8081") == "http://192.168.1.5:8081"

    def test_empty_returns_empty(self):
        assert normalize_asr_base_url("") == ""
        assert normalize_asr_base_url(None) == ""


class TestLoopbackAndCollisionDetection:

    @pytest.mark.parametrize("url,expected", [
        ("http://localhost:8081/v1", True),
        ("http://127.0.0.1:8081/v1", True),
        ("http://[::1]:8081/v1", True),
        ("http://0.0.0.0:8081/v1", True),
        ("http://192.168.1.20:8081/v1", False),
        ("https://api.openai.com/v1", False),
        ("", False),
        ("not a url", False),
    ])
    def test_is_loopback_url(self, url, expected):
        assert is_loopback_url(url) is expected

    def test_same_endpoint_treats_loopback_aliases_as_equal(self):
        assert urls_target_same_endpoint(
            "http://localhost:8080/v1", "http://127.0.0.1:8080/v1"
        )
        assert urls_target_same_endpoint(
            "http://[::1]:8080/v1", "http://0.0.0.0:8080/v1"
        )

    def test_different_ports_or_hosts_are_not_same_endpoint(self):
        assert not urls_target_same_endpoint(
            "http://127.0.0.1:8081/v1", "http://localhost:8080/v1"
        )
        assert not urls_target_same_endpoint(
            "https://api.example.com/v1", "http://127.0.0.1:8080/v1"
        )
        assert not urls_target_same_endpoint("", "http://127.0.0.1:8080/v1")

    def test_default_ports_match_explicit_ports(self):
        assert urls_target_same_endpoint(
            "https://api.example.com/v1", "https://api.example.com:443/v1"
        )
        assert urls_target_same_endpoint(
            "http://192.168.1.20/v1", "http://192.168.1.20:80/v1"
        )


class TestConfigAndSecrets:

    def test_repr_masks_api_key(self):
        cfg = AsrApiConfig(
            base_url="http://127.0.0.1:8081/v1",
            model="qwen3-asr",
            api_key="sk-secret-value",
        )
        assert "sk-secret-value" not in repr(cfg)
        assert "***" in repr(cfg)

    def test_session_key_overrides_env_var(self, cm, monkeypatch):
        cm.set("whisper.qwen3_asr.api_key_env", "MY_ASR_KEY")
        monkeypatch.setenv("MY_ASR_KEY", "sk-from-env")
        assert resolve_asr_api_config(cm).api_key == "sk-from-env"

        ASR_SESSION_KEYS.set(ASR_SESSION_KEY_ID, "sk-from-session")
        assert resolve_asr_api_config(cm).api_key == "sk-from-session"

    def test_local_endpoint_without_key_is_valid(self):
        cfg = AsrApiConfig(base_url=DEFAULT_API_BASE_URL, model="qwen3-asr")
        assert validate_asr_api_config(cfg) is None

    def test_configured_missing_env_key_fails_validation(self):
        cfg = AsrApiConfig(
            base_url="https://api.example.com/v1",
            model="qwen3-asr",
            api_key_env="MISSING_ASR_KEY",
            api_key="",
        )
        err = validate_asr_api_config(cfg)
        assert err is not None and "MISSING_ASR_KEY" in err

    def test_config_validation_rejects_plaintext_api_key_and_invalid_enums(self, cm):
        cm.set("whisper.backend", "bad_backend")
        cm.set("whisper.qwen3_asr.api_key", "sk-plain")
        cm.set("whisper.qwen3_asr.timestamp_mode", "magic")
        cm.set("whisper.qwen3_asr.response_format", "xml")
        cm.set("whisper.qwen3_asr.upload_format", "mp3")
        errors = cm.validate()
        joined = "\n".join(errors)
        assert "whisper.backend" in joined
        assert "must not store API keys" in joined
        assert "timestamp_mode" in joined
        assert "response_format" in joined
        assert "upload_format" in joined

    def test_defensive_defaults_with_mock_or_corrupt_config(self):
        mock_cm = Mock()
        mock_cm.get.return_value = 3  # e.g. Mock default in headless tests
        assert current_asr_backend(mock_cm) == BACKEND_WHISPER_CLI
        cfg = resolve_asr_api_config(mock_cm)
        assert cfg.base_url == DEFAULT_API_BASE_URL
        assert cfg.chunk_seconds == 240

    def test_set_asr_backend_accepts_valid_and_ignores_invalid(self, cm):
        set_asr_backend(cm, BACKEND_QWEN3_ASR_API)
        assert current_asr_backend(cm) == BACKEND_QWEN3_ASR_API
        set_asr_backend(cm, "unknown")
        assert current_asr_backend(cm) == BACKEND_QWEN3_ASR_API


class TestProbeAsrEndpoint:

    def test_probe_models_success_returns_model_ids(self):
        def handler(request):
            assert request.url.path == "/v1/models"
            assert request.headers["Authorization"] == "Bearer sk-test"
            return httpx.Response(
                200,
                json={"data": [{"id": "Qwen/Qwen3-ASR-1.7B"}, {"id": "qwen3-asr"}]},
                request=request,
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            ok, models, msg = probe_asr_endpoint(
                AsrApiConfig(base_url="http://127.0.0.1:8081/v1", api_key="sk-test"),
                http_client=client,
            )
        assert ok is True
        assert models == ["Qwen/Qwen3-ASR-1.7B", "qwen3-asr"]
        assert "2" in msg

    def test_probe_falls_back_to_health_on_404(self):
        def handler(request):
            if request.url.path == "/v1/models":
                return httpx.Response(404, request=request)
            assert request.url.path == "/health"
            return httpx.Response(200, json={"status": "ok"}, request=request)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            ok, models, msg = probe_asr_endpoint(
                AsrApiConfig(base_url="http://127.0.0.1:8081/v1"),
                http_client=client,
            )
        assert ok is True
        assert models == []
        assert "/health" in msg

    def test_probe_reports_503_loading(self):
        def handler(request):
            if request.url.path == "/v1/models":
                return httpx.Response(404, request=request)
            return httpx.Response(503, request=request)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            ok, models, msg = probe_asr_endpoint(
                AsrApiConfig(base_url="http://127.0.0.1:8081/v1"),
                http_client=client,
            )
        assert ok is False
        assert "503" in msg

    def test_malformed_proxy_is_reported_not_raised(self):
        # Building the client raises ValueError for a proxy without a scheme;
        # the UI worker must still receive a result and re-enable its button.
        ok, models, msg = probe_asr_endpoint(
            AsrApiConfig(
                base_url="http://example.invalid/v1",
                model="qwen3-asr",
                proxy="127.0.0.1:7890",
            ),
        )
        assert ok is False
        assert models == []
        assert "代理" in msg

    def test_probe_reports_401_and_connection_errors(self):
        def auth_fail(request):
            return httpx.Response(401, request=request)

        with httpx.Client(transport=httpx.MockTransport(auth_fail)) as client:
            ok, _, msg = probe_asr_endpoint(
                AsrApiConfig(base_url="http://127.0.0.1:8081/v1"),
                http_client=client,
            )
        assert ok is False
        assert "401" in msg

        def conn_fail(request):
            raise httpx.ConnectError("refused", request=request)

        with httpx.Client(transport=httpx.MockTransport(conn_fail)) as client:
            ok, _, msg = probe_asr_endpoint(
                AsrApiConfig(base_url="http://127.0.0.1:8081/v1"),
                http_client=client,
            )
        assert ok is False
        assert "ConnectError" in msg
