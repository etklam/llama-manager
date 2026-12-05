"""OpenAI / Qwen3-ASR compatible audio transcription adapter and parsers.

Handles:
- Cleaning Qwen3-ASR language prefix tags (``language Japanese<asr_text>...``).
- Parsing ``srt``, ``verbose_json`` (``segments`` or ``words`` / ``timestamps``),
  and plain ``json`` responses into :class:`utils.srt_parser.Cue` lists.
- Parsing FFmpeg ``silencedetect`` output into padded, bounded speech spans for
  endpoints that return text only (e.g. Vulkan ``llama-server`` with
  ``Qwen3-ASR-GGUF`` + ``--mmproj``).
- Sending ``POST /audio/transcriptions`` multipart requests through the single
  transport retry policy in ``translation.transport`` with cancel-aware client
  teardown.
"""
from __future__ import annotations

import json
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import httpx
import openai

from asr_target import (
    AsrApiConfig,
    FORMAT_AUTO,
    FORMAT_JSON,
    FORMAT_SRT,
    FORMAT_VERBOSE_JSON,
    TIMESTAMP_AUTO,
    TIMESTAMP_SERVER,
    is_loopback_url,
)
from translation.transport import (
    FatalProviderError,
    ProviderUnavailableError,
    TransportCancelledError,
    request_with_retry,
)
from utils.srt_parser import Cue, generate_srt_from_list, parse_srt_from_string

_QWEN_PREFIX_RE = re.compile(
    r"^\s*language\s+[A-Za-z][A-Za-z0-9 _-]{0,30}<\|?asr_text\|?>\s*",
    re.IGNORECASE,
)
_QWEN_TAG_RE = re.compile(r"<\|?asr_text\|?>", re.IGNORECASE)
_SILENCE_EVENT_RE = re.compile(
    r"silence_(start|end):\s*([-+]?\d+(?:\.\d+)?)"
)

_TERMINAL_PUNCT = frozenset("。！？.!?…")
_CLOSING_PUNCT = frozenset(",.!?;:)]}、，。！？；：…」』）】")
_OPENING_PUNCT = frozenset("([{\"'「『（【")

_FORMAT_ERROR_MARKERS = (
    "response_format",
    "verbose_json",
    "only 'json'",
    'only "json"',
    "unsupported format",
    "invalid response_format",
)


class TranscriptionCancelledError(Exception):
    """Raised when the transcription cancellation token fires during an API call."""


@dataclass(frozen=True)
class ChunkTranscriptionResult:
    """Result of transcribing one audio chunk against an HTTP endpoint."""

    has_timestamps: bool
    resolved_format: str
    text: str = ""


def clean_qwen_asr_text(text: str) -> str:
    """Strip Qwen3-ASR language markers and normalize line endings."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _QWEN_PREFIX_RE.sub("", cleaned)
    cleaned = _QWEN_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def map_language_for_api(language: str) -> Optional[str]:
    """Map UI language code to OpenAI ``language`` form field (None for auto)."""
    if not isinstance(language, str):
        return None
    code = language.strip().lower()
    if not code or code == "auto":
        return None
    return code


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def _append_word_token(current: str, token: str) -> str:
    if not current:
        return token.lstrip()
    if not token:
        return current
    if current[-1].isspace() or token[0].isspace():
        return current + token
    if token[0] in _CLOSING_PUNCT:
        return current + token
    if current[-1] in _OPENING_PUNCT:
        return current + token
    if _is_cjk_char(current[-1]) or _is_cjk_char(token[0]):
        return current + token
    return f"{current} {token}"


def group_words_into_cues(
    words: List[Dict[str, Any]],
    *,
    max_chars: int = 42,
    max_duration_s: float = 6.0,
    pause_gap_s: float = 0.7,
) -> List[Cue]:
    """Group word/character-level timestamp items into subtitle :class:`Cue`s."""
    parsed: List[Tuple[str, float, float]] = []
    for item in words:
        if not isinstance(item, dict):
            continue
        raw_token = item.get("word")
        if raw_token is None:
            raw_token = item.get("text")
        if not isinstance(raw_token, str):
            continue
        if _QWEN_PREFIX_RE.match(raw_token) or _QWEN_TAG_RE.search(raw_token):
            raw_token = clean_qwen_asr_text(raw_token)
            if not raw_token:
                continue
        start_val = item.get("start", item.get("start_time"))
        end_val = item.get("end", item.get("end_time"))
        try:
            start_s = max(0.0, float(start_val))
            end_s = max(start_s, float(end_val))
        except (TypeError, ValueError):
            continue
        parsed.append((raw_token, start_s, end_s))

    cues: List[Cue] = []
    buf_text = ""
    buf_start: Optional[float] = None
    buf_end = 0.0

    def flush() -> None:
        nonlocal buf_text, buf_start, buf_end
        if buf_start is not None:
            cleaned = clean_qwen_asr_text(buf_text)
            if cleaned:
                start_ms = max(0, int(round(buf_start * 1000)))
                end_ms = max(start_ms + 1, int(round(buf_end * 1000)))
                cues.append(Cue(start_time=start_ms, end_time=end_ms, text=cleaned))
        buf_text = ""
        buf_start = None
        buf_end = 0.0

    for token, w_start, w_end in parsed:
        if buf_start is not None and (w_start - buf_end) >= pause_gap_s:
            flush()

        candidate = _append_word_token(buf_text, token)
        if buf_start is not None and (
            (w_end - buf_start) > max_duration_s
            or len(clean_qwen_asr_text(candidate)) > max_chars
        ):
            flush()
            buf_text = token.lstrip()
            buf_start = w_start
            buf_end = w_end
        else:
            if buf_start is None:
                buf_start = w_start
            buf_text = candidate
            buf_end = max(buf_end, w_end)

        stripped = buf_text.rstrip()
        if stripped and stripped[-1] in _TERMINAL_PUNCT:
            flush()

    flush()
    return cues


def parse_silencedetect_output(
    output: str,
    total_duration: float,
    *,
    max_segment_seconds: float = 25.0,
    min_segment_seconds: float = 0.25,
    pad_seconds: float = 0.12,
) -> List[Tuple[float, float]]:
    """Derive bounded, non-overlapping speech segments from FFmpeg silencedetect log."""
    if total_duration <= 0:
        return []

    raw_silences: List[Tuple[float, float]] = []
    open_start: Optional[float] = None
    for match in _SILENCE_EVENT_RE.finditer(output or ""):
        kind, raw_value = match.group(1), match.group(2)
        value = max(0.0, min(total_duration, float(raw_value)))
        if kind == "start":
            if open_start is None:
                open_start = value
        else:
            start_val = open_start if open_start is not None else 0.0
            open_start = None
            if value > start_val:
                raw_silences.append((start_val, value))

    if open_start is not None and total_duration > open_start:
        raw_silences.append((open_start, total_duration))

    # Merge overlapping/adjacent silence intervals.
    silences: List[Tuple[float, float]] = []
    for s_start, s_end in sorted(raw_silences):
        if silences and s_start <= silences[-1][1]:
            prev_s, prev_e = silences[-1]
            silences[-1] = (prev_s, max(prev_e, s_end))
        else:
            silences.append((s_start, s_end))

    if not silences:
        raw_speech = [(0.0, total_duration)]
    else:
        raw_speech = []
        cursor = 0.0
        for s_start, s_end in silences:
            if s_start > cursor:
                raw_speech.append((cursor, s_start))
            cursor = max(cursor, s_end)
        if total_duration > cursor:
            raw_speech.append((cursor, total_duration))

    if not silences and total_duration < min_segment_seconds:
        speech_spans = [(0.0, total_duration)]
    else:
        speech_spans = [
            (s, e) for s, e in raw_speech if (e - s) >= min_segment_seconds
        ]

    if not speech_spans:
        return []

    padded = [
        [max(0.0, s - pad_seconds), min(total_duration, e + pad_seconds)]
        for s, e in speech_spans
    ]
    for idx in range(len(padded) - 1):
        if padded[idx][1] > padded[idx + 1][0]:
            mid = (padded[idx][1] + padded[idx + 1][0]) / 2.0
            padded[idx][1] = mid
            padded[idx + 1][0] = mid

    max_seg = max(1.0, float(max_segment_seconds))
    segments: List[Tuple[float, float]] = []
    for start_s, end_s in padded:
        span = end_s - start_s
        if span <= 0:
            continue
        if span <= max_seg + 1e-6:
            s_out, e_out = round(start_s, 3), round(end_s, 3)
            if e_out > s_out:
                segments.append((s_out, e_out))
        else:
            count = math.ceil(span / max_seg)
            step = span / count
            for chunk_idx in range(count):
                seg_s = start_s + chunk_idx * step
                seg_e = end_s if chunk_idx == count - 1 else start_s + (chunk_idx + 1) * step
                s_out, e_out = round(seg_s, 3), round(seg_e, 3)
                if e_out > s_out:
                    segments.append((s_out, e_out))

    return segments


def parse_transcription_response(
    response_format: str,
    body_text: str,
    content_type: str,
) -> Tuple[bool, List[Cue], str]:
    """Parse an HTTP transcription response into ``(has_timestamps, cues, plain_text)``."""
    ct = (content_type or "").lower()
    stripped = (body_text or "").lstrip()
    is_json = ("json" in ct) or stripped.startswith("{")

    if is_json:
        try:
            payload = json.loads(body_text)
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            segments = payload.get("segments")
            if isinstance(segments, list) and segments:
                seg_cues: List[Cue] = []
                for seg in segments:
                    if not isinstance(seg, dict):
                        continue
                    try:
                        start_s = max(0.0, float(seg.get("start")))
                        end_s = max(start_s, float(seg.get("end")))
                    except (TypeError, ValueError):
                        continue
                    text = clean_qwen_asr_text(str(seg.get("text") or ""))
                    if text:
                        start_ms = max(0, int(round(start_s * 1000)))
                        end_ms = max(start_ms + 1, int(round(end_s * 1000)))
                        seg_cues.append(Cue(start_time=start_ms, end_time=end_ms, text=text))
                if seg_cues:
                    full_text = clean_qwen_asr_text(str(payload.get("text") or "")) or "\n".join(
                        c.text for c in seg_cues
                    )
                    return True, seg_cues, full_text

            words = payload.get("words")
            if not (isinstance(words, list) and words):
                words = payload.get("timestamps")
            if isinstance(words, list) and words:
                word_cues = group_words_into_cues(words)
                if word_cues:
                    full_text = clean_qwen_asr_text(str(payload.get("text") or "")) or "\n".join(
                        c.text for c in word_cues
                    )
                    return True, word_cues, full_text

            plain = clean_qwen_asr_text(str(payload.get("text") or ""))
            return False, [], plain

    parsed_cues = parse_srt_from_string(body_text or "")
    if parsed_cues:
        cleaned_cues: List[Cue] = []
        for cue in parsed_cues:
            cleaned = clean_qwen_asr_text(cue.text)
            if cleaned:
                cleaned_cues.append(
                    Cue(
                        start_time=cue.start_time,
                        end_time=max(cue.start_time + 1, cue.end_time),
                        text=cleaned,
                        line=cue.line,
                    )
                )
        full_text = "\n".join(c.text for c in cleaned_cues)
        return True, cleaned_cues, full_text

    if not (body_text or "").strip() and response_format == FORMAT_SRT:
        return True, [], ""

    return False, [], clean_qwen_asr_text(body_text or "")


def _extract_error_detail(response: httpx.Response) -> Tuple[str, Any]:
    body: Any = None
    try:
        body = response.json()
    except ValueError:
        body = None

    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:500], body
        if isinstance(err, str) and err:
            return err[:500], body
        if body.get("message"):
            return str(body["message"])[:500], body
    text = (response.text or "").strip()
    if text:
        return text[:500], body
    return f"HTTP {response.status_code}", body


def _response_to_openai_error(response: httpx.Response) -> Exception:
    message, body = _extract_error_detail(response)
    status = response.status_code
    mapping = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        403: openai.PermissionDeniedError,
        404: openai.NotFoundError,
        422: openai.UnprocessableEntityError,
        429: openai.RateLimitError,
    }
    exc_cls = mapping.get(status)
    if exc_cls is not None:
        return exc_cls(message, response=response, body=body)
    if status >= 500:
        return openai.InternalServerError(message, response=response, body=body)
    return openai.APIStatusError(message, response=response, body=body)


def _is_format_rejection(exc: Exception) -> Tuple[bool, bool]:
    """Return ``(is_format_rejection, json_only_hint)`` for a provider error."""
    parts = [str(exc)]
    cause = exc.__cause__
    status = getattr(cause, "status_code", None) if cause is not None else getattr(exc, "status_code", None)
    if cause is not None:
        parts.append(str(cause))
        resp = getattr(cause, "response", None)
        if resp is not None:
            status = getattr(resp, "status_code", status)
            try:
                parts.append(resp.text or "")
            except Exception:
                pass
    combined = " ".join(parts).lower()
    json_only_hint = "only 'json'" in combined or 'only "json"' in combined
    if status in (400, 422):
        return True, json_only_hint
    if status == 500 and any(marker in combined for marker in _FORMAT_ERROR_MARKERS):
        return True, json_only_hint
    return False, False


class OpenAIAudioAdapter:
    """HTTP adapter for ``POST /v1/audio/transcriptions`` compatible endpoints."""

    def __init__(
        self,
        *,
        http_client: Optional[httpx.Client] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        self._injected_http_client = http_client
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn or time.monotonic

    @contextmanager
    def open_session(
        self,
        cfg: AsrApiConfig,
        cancellation: Any,
    ) -> Iterator[httpx.Client]:
        """Yield a reusable client for one file and abort it immediately on cancel."""
        if self._injected_http_client is not None:
            yield self._injected_http_client
            return

        loopback = is_loopback_url(cfg.base_url)
        client_kwargs: Dict[str, Any] = {
            "timeout": httpx.Timeout(float(cfg.timeout_seconds), connect=30.0),
            "trust_env": not loopback,
        }
        if cfg.proxy and not loopback:
            client_kwargs["proxy"] = cfg.proxy

        client = httpx.Client(**client_kwargs)
        unregister: Optional[Callable[[], None]] = None
        on_cancel = getattr(cancellation, "on_cancel", None)
        if callable(on_cancel):
            def _close_client() -> None:
                try:
                    client.close()
                except Exception:
                    pass

            unregister = on_cancel(_close_client)
        try:
            yield client
        finally:
            if unregister is not None:
                try:
                    unregister()
                except Exception:
                    pass
            try:
                client.close()
            except Exception:
                pass

    def _make_sleeper(self, cancellation: Any) -> Callable[[float], None]:
        if self._sleep_fn is not None:
            return self._sleep_fn

        def cancel_aware_sleep(seconds: float) -> None:
            deadline = time.monotonic() + max(0.0, seconds)
            while not cancellation.cancelled:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))

        return cancel_aware_sleep

    def _post_audio(
        self,
        client: httpx.Client,
        audio_path: Path,
        cfg: AsrApiConfig,
        language: str,
        response_format: str,
        cancellation: Any,
        emit: Callable[[Any], None],
    ) -> httpx.Response:
        if cancellation.cancelled:
            raise TranscriptionCancelledError("transcription cancelled")

        url = f"{cfg.base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        form_data: Dict[str, str] = {
            "model": cfg.model,
            "response_format": response_format,
            "temperature": "0.0",
        }
        mapped_lang = map_language_for_api(language)
        if mapped_lang is not None:
            form_data["language"] = mapped_lang

        mime_type = (
            "audio/flac" if audio_path.suffix.lower() == ".flac" else "audio/wav"
        )

        def dispatch() -> httpx.Response:
            if cancellation.cancelled:
                raise TranscriptionCancelledError("transcription cancelled")
            try:
                with open(audio_path, "rb") as audio_file:
                    response = client.post(
                        url,
                        headers=headers,
                        data=form_data,
                        files={"file": (audio_path.name, audio_file, mime_type)},
                    )
            except httpx.TimeoutException as exc:
                raise openai.APITimeoutError(request=exc.request) from exc
            except httpx.TransportError as exc:
                req = getattr(exc, "request", None) or httpx.Request("POST", url)
                raise openai.APIConnectionError(request=req) from exc

            if response.status_code >= 400:
                raise _response_to_openai_error(response)
            return response

        def _on_transport_event(event: Dict[str, Any]) -> None:
            if emit is not None and event.get("result"):
                from whisper_transcription import TranscriptionEvent

                attempt = event.get("attempt", "?")
                result = event.get("result")
                status = event.get("status")
                suffix = f" (status {status})" if status is not None else ""
                emit(
                    TranscriptionEvent(
                        "transcribing",
                        "diagnostic",
                        message=f"ASR API 請求第 {attempt} 次嘗試：{result}{suffix}",
                    )
                )

        try:
            return request_with_retry(
                dispatch,
                cancel_check=lambda: cancellation.cancelled,
                sleeper=self._make_sleeper(cancellation),
                clock=self._clock_fn,
                on_event=_on_transport_event,
            )
        except TransportCancelledError as exc:
            raise TranscriptionCancelledError(str(exc)) from exc
        except Exception:
            if cancellation.cancelled:
                raise TranscriptionCancelledError("transcription cancelled")
            raise

    def transcribe_chunk(
        self,
        audio: Path,
        destination: Path,
        request: Any,
        cancellation: Any,
        emit: Callable[[Any], None],
        *,
        client: httpx.Client,
        preferred_format: Optional[str] = None,
    ) -> ChunkTranscriptionResult:
        """Transcribe one audio chunk and write SRT to ``destination`` if timestamped."""
        cfg: AsrApiConfig = request.asr_api
        if preferred_format is not None:
            candidates = [preferred_format]
        elif cfg.response_format != FORMAT_AUTO:
            candidates = [cfg.response_format]
        else:
            candidates = [FORMAT_VERBOSE_JSON, FORMAT_SRT]

        for idx, fmt in enumerate(candidates):
            try:
                response = self._post_audio(
                    client,
                    audio,
                    cfg,
                    request.language,
                    fmt,
                    cancellation,
                    emit,
                )
            except (FatalProviderError, ProviderUnavailableError) as exc:
                is_fmt_err, json_only_hint = _is_format_rejection(exc)
                if not is_fmt_err:
                    raise
                if cfg.timestamp_mode == TIMESTAMP_AUTO:
                    if json_only_hint:
                        return ChunkTranscriptionResult(
                            has_timestamps=False,
                            resolved_format=FORMAT_JSON,
                        )
                    if idx + 1 < len(candidates):
                        continue
                    return ChunkTranscriptionResult(
                        has_timestamps=False,
                        resolved_format=FORMAT_JSON,
                    )
                if (
                    cfg.timestamp_mode == TIMESTAMP_SERVER
                    and cfg.response_format == FORMAT_AUTO
                    and idx + 1 < len(candidates)
                    and not json_only_hint
                ):
                    continue
                raise

            has_timestamps, cues, plain_text = parse_transcription_response(
                fmt,
                response.text,
                response.headers.get("content-type", ""),
            )
            if has_timestamps:
                srt_text = generate_srt_from_list(cues)
                Path(destination).write_text(srt_text, encoding="utf-8")
                return ChunkTranscriptionResult(
                    has_timestamps=True,
                    resolved_format=fmt,
                    text=plain_text,
                )
            return ChunkTranscriptionResult(
                has_timestamps=False,
                resolved_format=fmt,
                text=plain_text,
            )

        return ChunkTranscriptionResult(has_timestamps=False, resolved_format=FORMAT_JSON)

    def transcribe_plain_text(
        self,
        audio: Path,
        request: Any,
        cancellation: Any,
        emit: Callable[[Any], None],
        *,
        client: httpx.Client,
    ) -> str:
        """Transcribe one speech segment asking explicitly for plain JSON text."""
        cfg: AsrApiConfig = request.asr_api
        response = self._post_audio(
            client,
            audio,
            cfg,
            request.language,
            FORMAT_JSON,
            cancellation,
            emit,
        )
        _, _, plain_text = parse_transcription_response(
            FORMAT_JSON,
            response.text,
            response.headers.get("content-type", ""),
        )
        return plain_text

    def transcribe(
        self,
        audio: Path,
        destination: Path,
        request: Any,
        cancellation: Any,
        emit: Callable[[Any], None],
    ) -> None:
        """Satisfy the single-file ``WhisperAdapter`` protocol."""
        with self.open_session(request.asr_api, cancellation) as client:
            result = self.transcribe_chunk(
                audio, destination, request, cancellation, emit, client=client
            )
            if not result.has_timestamps:
                raise RuntimeError("API endpoint returned plain text without timestamps")
