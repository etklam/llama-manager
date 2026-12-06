"""Configuration, normalization, secret hygiene, and probing for ASR backends.

Supports two speech-recognition backends behind one contract:

- ``whisper_cli``: existing local ``whisper.cpp`` CLI executable + GGML ``.bin``.
- ``qwen3_asr_api``: OpenAI-compatible ``POST /v1/audio/transcriptions`` endpoint
  (for example ``llama-server`` running ``Qwen3-ASR-*-GGUF`` + ``--mmproj`` on
  Vulkan, ``qwen3-asr.cpp`` server, ``qwen-asr-serve``, or remote compatible APIs).

Credentials never reach ``config.json``: persistent keys live in the
environment variable named by ``api_key_env`` while in-session keys stay in
memory only via :data:`ASR_SESSION_KEYS`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from llm_target import SessionKeyStore

BACKEND_WHISPER_CLI = "whisper_cli"
BACKEND_QWEN3_ASR_API = "qwen3_asr_api"
ASR_BACKENDS = (BACKEND_WHISPER_CLI, BACKEND_QWEN3_ASR_API)

TIMESTAMP_AUTO = "auto"
TIMESTAMP_SERVER = "server"
TIMESTAMP_SILENCE = "silence"
TIMESTAMP_MODES = (TIMESTAMP_AUTO, TIMESTAMP_SERVER, TIMESTAMP_SILENCE)

FORMAT_AUTO = "auto"
FORMAT_SRT = "srt"
FORMAT_VERBOSE_JSON = "verbose_json"
FORMAT_JSON = "json"
RESPONSE_FORMATS = (FORMAT_AUTO, FORMAT_SRT, FORMAT_VERBOSE_JSON, FORMAT_JSON)

UPLOAD_WAV = "wav"
UPLOAD_FLAC = "flac"
UPLOAD_FORMATS = (UPLOAD_WAV, UPLOAD_FLAC)

DEFAULT_API_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_API_MODEL = "qwen3-asr"
DEFAULT_API_TIMEOUT_SECONDS = 300
DEFAULT_API_CHUNK_SECONDS = 240
DEFAULT_SILENCE_NOISE_DB = -35.0
DEFAULT_SILENCE_MIN_DURATION = 0.4
DEFAULT_MAX_SEGMENT_SECONDS = 25.0

ASR_SESSION_KEY_ID = "qwen3_asr_api"
ASR_SESSION_KEYS = SessionKeyStore()
SECRET_FIELDS = frozenset({"api_key", "session_api_key"})

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def default_qwen3_asr_dict() -> Dict[str, Any]:
    """Return a fresh copy of the default ``whisper.qwen3_asr`` config dict."""
    return {
        "base_url": DEFAULT_API_BASE_URL,
        "model": DEFAULT_API_MODEL,
        "api_key_env": "",
        "proxy": "",
        "timeout_seconds": DEFAULT_API_TIMEOUT_SECONDS,
        "timestamp_mode": TIMESTAMP_AUTO,
        "response_format": FORMAT_AUTO,
        "chunk_seconds": DEFAULT_API_CHUNK_SECONDS,
        "silence_noise_db": DEFAULT_SILENCE_NOISE_DB,
        "silence_min_duration": DEFAULT_SILENCE_MIN_DURATION,
        "max_segment_seconds": DEFAULT_MAX_SEGMENT_SECONDS,
        "upload_format": UPLOAD_WAV,
    }


def normalize_asr_base_url(url: str) -> str:
    """Coerce a pasted ASR endpoint into an OpenAI-compatible base URL.

    Strips whitespace, trailing slashes, and pasted
    ``/audio/transcriptions`` or ``/chat/completions`` suffixes (appending
    ``/v1`` if ``/v1`` was omitted before that suffix). A bare host or ``/v1``
    URL is left intact so root-mounted proxies remain supported.
    """
    base = (url or "").strip().rstrip("/")
    lowered = base.lower()
    for suffix in ("/audio/transcriptions", "/chat/completions"):
        if lowered.endswith(suffix):
            base = base[: -len(suffix)]
            if not base.lower().endswith("/v1"):
                base += "/v1"
            break
    return base


def _safe_urlsplit(url: str):
    try:
        return urlsplit((url or "").strip())
    except ValueError:
        return None


def _canonical_host_and_port(url: str) -> Optional[Tuple[str, str, int]]:
    parts = _safe_urlsplit(url)
    if parts is None:
        return None
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    host = parts.hostname.lower()
    canon_host = "__loopback__" if host in _LOOPBACK_HOSTS else host
    return scheme, canon_host, port


def is_loopback_url(url: str) -> bool:
    """Return True when ``url`` targets the local loopback interface."""
    parts = _safe_urlsplit(url)
    if parts is None or not parts.hostname:
        return False
    return parts.hostname.lower() in _LOOPBACK_HOSTS


def urls_target_same_endpoint(url_a: str, url_b: str) -> bool:
    """Return True if two URLs resolve to the same scheme, host, and port."""
    a = _canonical_host_and_port(url_a)
    b = _canonical_host_and_port(url_b)
    if a is None or b is None:
        return False
    return a == b


@dataclass(frozen=True, repr=False)
class AsrApiConfig:
    """Immutable snapshot of OpenAI/Qwen3-ASR API transcription settings."""

    base_url: str = DEFAULT_API_BASE_URL
    model: str = DEFAULT_API_MODEL
    api_key: str = ""
    api_key_env: str = ""
    proxy: Optional[str] = None
    timeout_seconds: int = DEFAULT_API_TIMEOUT_SECONDS
    timestamp_mode: str = TIMESTAMP_AUTO
    response_format: str = FORMAT_AUTO
    chunk_seconds: int = DEFAULT_API_CHUNK_SECONDS
    silence_noise_db: float = DEFAULT_SILENCE_NOISE_DB
    silence_min_duration: float = DEFAULT_SILENCE_MIN_DURATION
    max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS
    upload_format: str = UPLOAD_WAV

    def __repr__(self) -> str:
        return (
            f"AsrApiConfig(base_url={self.base_url!r}, model={self.model!r}, "
            f"api_key={'***' if self.api_key else ''}, "
            f"api_key_env={self.api_key_env!r}, proxy={self.proxy!r}, "
            f"timeout_seconds={self.timeout_seconds}, "
            f"timestamp_mode={self.timestamp_mode!r}, "
            f"response_format={self.response_format!r}, "
            f"chunk_seconds={self.chunk_seconds}, "
            f"upload_format={self.upload_format!r})"
        )


def _cm_get(cm, key: str, default: Any) -> Any:
    return cm.get(key, default) if cm is not None else default


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _clamp_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def current_asr_backend(cm) -> str:
    """Return the active ASR backend identifier, defaulting to ``whisper_cli``."""
    backend = _cm_get(cm, "whisper.backend", BACKEND_WHISPER_CLI)
    return backend if isinstance(backend, str) and backend in ASR_BACKENDS else BACKEND_WHISPER_CLI


def set_asr_backend(cm, backend: str) -> None:
    """Persist ``whisper.backend`` when ``backend`` is a valid ASR backend."""
    if cm is not None and backend in ASR_BACKENDS:
        cm.set("whisper.backend", backend)


def resolve_asr_api_config(cm) -> AsrApiConfig:
    """Build an :class:`AsrApiConfig` from ConfigManager and memory/env secrets."""
    raw = _cm_get(cm, "whisper.qwen3_asr", {})
    cfg = raw if isinstance(raw, dict) else {}

    def _str(key: str, default: str) -> str:
        val = cfg.get(key, default)
        return val.strip() if isinstance(val, str) else default

    base_url = normalize_asr_base_url(_str("base_url", DEFAULT_API_BASE_URL))
    model = _str("model", DEFAULT_API_MODEL)
    api_key_env = _str("api_key_env", "")
    proxy = _str("proxy", "") or None

    timestamp_mode = _str("timestamp_mode", TIMESTAMP_AUTO)
    if timestamp_mode not in TIMESTAMP_MODES:
        timestamp_mode = TIMESTAMP_AUTO

    response_format = _str("response_format", FORMAT_AUTO)
    if response_format not in RESPONSE_FORMATS:
        response_format = FORMAT_AUTO

    upload_format = _str("upload_format", UPLOAD_WAV).lower()
    if upload_format not in UPLOAD_FORMATS:
        upload_format = UPLOAD_WAV

    api_key = ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID)
    if not api_key and api_key_env:
        api_key = os.environ.get(api_key_env, "")

    return AsrApiConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        api_key_env=api_key_env,
        proxy=proxy,
        timeout_seconds=_clamp_int(
            cfg.get("timeout_seconds"), DEFAULT_API_TIMEOUT_SECONDS, 10, 3600
        ),
        timestamp_mode=timestamp_mode,
        response_format=response_format,
        chunk_seconds=_clamp_int(
            cfg.get("chunk_seconds"), DEFAULT_API_CHUNK_SECONDS, 30, 1200
        ),
        silence_noise_db=_clamp_float(
            cfg.get("silence_noise_db"), DEFAULT_SILENCE_NOISE_DB, -60.0, -10.0
        ),
        silence_min_duration=_clamp_float(
            cfg.get("silence_min_duration"), DEFAULT_SILENCE_MIN_DURATION, 0.1, 5.0
        ),
        max_segment_seconds=_clamp_float(
            cfg.get("max_segment_seconds"), DEFAULT_MAX_SEGMENT_SECONDS, 5.0, 120.0
        ),
        upload_format=upload_format,
    )


def validate_asr_api_config(cfg: Optional[AsrApiConfig]) -> Optional[str]:
    """Return a user-facing error message if ``cfg`` is invalid, else None."""
    if cfg is None:
        return "尚未設定 Qwen3-ASR / OpenAI 相容 API 參數。"
    base_url = (cfg.base_url or "").strip()
    parts = _safe_urlsplit(base_url)
    if not base_url or parts is None or parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return "ASR API Base URL 無效，請輸入完整的 http:// 或 https:// 位址。"
    if not (cfg.model or "").strip():
        return "請填寫 ASR API 模型名稱（例如 qwen3-asr 或 Qwen/Qwen3-ASR-1.7B）。"
    if cfg.api_key_env and not cfg.api_key:
        return (
            f"已指定環境變數 {cfg.api_key_env}，但目前未讀取到金鑰；"
            "請設定該環境變數或輸入 Session API Key。"
        )
    return None


def probe_asr_endpoint(
    cfg: AsrApiConfig,
    *,
    http_client: Optional[httpx.Client] = None,
) -> Tuple[bool, List[str], str]:
    """Check endpoint reachability via ``GET /models`` (falling back to ``/health``)."""
    parts = _safe_urlsplit(cfg.base_url)
    if (
        not cfg.base_url
        or parts is None
        or parts.scheme.lower() not in ("http", "https")
        or not parts.hostname
    ):
        return False, [], "Base URL 格式無效，請輸入完整的 http:// 或 https:// 位址"

    if cfg.api_key_env and not cfg.api_key:
        return (
            False,
            [],
            f"環境變數 {cfg.api_key_env} 未設定（亦可改填 Session API Key）",
        )

    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    owned_client: Optional[httpx.Client] = None
    client = http_client
    if client is None:
        loopback = is_loopback_url(cfg.base_url)
        client_kwargs: Dict[str, Any] = {
            "timeout": httpx.Timeout(10.0, connect=5.0),
            "trust_env": not loopback,
        }
        if cfg.proxy and not loopback:
            client_kwargs["proxy"] = cfg.proxy
        try:
            owned_client = httpx.Client(**client_kwargs)
        except (ValueError, TypeError, httpx.InvalidURL) as exc:
            # A malformed proxy (for example "127.0.0.1:7890" without a
            # scheme) fails while building the client, before any request.
            return False, [], f"連線設定無效（請檢查代理設定）：{exc}"
        client = owned_client

    try:
        models_url = f"{cfg.base_url.rstrip('/')}/models"
        resp = client.get(models_url, headers=headers)
        if resp.status_code == 200:
            models: List[str] = []
            try:
                payload = resp.json()
            except ValueError:
                payload = None
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, list):
                models = [
                    str(item["id"])
                    for item in data
                    if isinstance(item, dict) and item.get("id")
                ]
            if models:
                return True, models, f"連線成功，找到 {len(models)} 個模型"
            return True, [], "連線成功（端點未列出模型清單）"

        if resp.status_code in (401, 403):
            return False, [], f"驗證失敗（HTTP {resp.status_code}），請檢查 API Key"

        if resp.status_code == 404:
            health_url = f"{parts.scheme}://{parts.netloc}/health"
            h_resp = client.get(health_url, headers=headers)
            if h_resp.status_code == 200:
                return True, [], "連線成功（/health 正常）"
            if h_resp.status_code == 503:
                return False, [], "伺服器正在載入模型（HTTP 503）"
            return False, [], f"端點未提供 /models 或 /health（HTTP {h_resp.status_code}）"

        return False, [], f"連線回應異常（HTTP {resp.status_code}）"
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return False, [], f"無法連線：{type(exc).__name__}: {exc}"
    finally:
        if owned_client is not None:
            owned_client.close()
