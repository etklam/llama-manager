"""Tests for qwen3_asr_adapter and WhisperTranscriber API integration."""
from __future__ import annotations

import email.parser
import email.policy
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from asr_target import (
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    FORMAT_AUTO,
    FORMAT_JSON,
    FORMAT_SRT,
    FORMAT_VERBOSE_JSON,
    TIMESTAMP_AUTO,
    TIMESTAMP_SERVER,
    TIMESTAMP_SILENCE,
    UPLOAD_FLAC,
    UPLOAD_WAV,
)
from qwen3_asr_adapter import (
    OpenAIAudioAdapter,
    clean_qwen_asr_text,
    group_words_into_cues,
    parse_silencedetect_output,
)
from translation import transport
from utils.srt_parser import parse_srt_from_file
from whisper_transcription import (
    CancellationToken,
    Cancelled,
    Completed,
    Failed,
    FfmpegMediaAdapter,
    TranscriptionRequest,
    WhisperTranscriber,
)


def _extract_multipart(request: httpx.Request):
    raw = (
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode("utf-8")
        + request.content
    )
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw)
    fields = {}
    files = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if filename is not None:
            files[name] = {
                "filename": filename,
                "content_type": part.get_content_type(),
                "bytes": part.get_payload(decode=True),
            }
        else:
            fields[name] = part.get_content()
    return fields, files


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeApiMediaAdapter:
    def __init__(self, duration=10.0, silence_log=""):
        self.duration = duration
        self.silence_log = silence_log
        self.rendered_chunks = []
        self.encoded_uploads = []
        self.detect_calls = 0

    def prepare_audio(self, source, destination, cancellation, emit):
        return Path(source)

    def duration_seconds(self, source, cancellation, emit):
        return self.duration

    def render_chunk(
        self, source, start_seconds, duration_seconds, destination, cancellation, emit
    ):
        self.rendered_chunks.append((start_seconds, duration_seconds))
        Path(destination).write_bytes(b"RIFFwav")

    def detect_speech_segments(
        self,
        source,
        total_duration,
        *,
        noise_db,
        min_silence_duration,
        max_segment_seconds,
        cancellation,
        emit,
    ):
        self.detect_calls += 1
        return parse_silencedetect_output(
            self.silence_log,
            total_duration,
            max_segment_seconds=max_segment_seconds,
        )

    def encode_upload_audio(
        self, source_wav, destination, upload_format, cancellation, emit
    ):
        if upload_format != UPLOAD_FLAC:
            return source_wav
        self.encoded_uploads.append(Path(destination).name)
        Path(destination).write_bytes(b"fLaCdata")
        return Path(destination)


class TestCleanQwenAsrText:

    def test_strips_language_markers_and_tags(self):
        assert clean_qwen_asr_text("language Japanese<asr_text>こんにちは") == "こんにちは"
        assert clean_qwen_asr_text("language Chinese<|asr_text|> 你好世界 \r\n") == "你好世界"
        assert clean_qwen_asr_text("language None<asr_text>") == ""
        assert clean_qwen_asr_text("普通文字 <asr_text>保留") == "普通文字 保留"


class TestSilenceDetectParser:

    def test_parses_leading_middle_and_trailing_silence(self):
        log = (
            "[silencedetect] silence_start: -0.002\n"
            "[silencedetect] silence_end: 2.0 | silence_duration: 2.002\n"
            "[silencedetect] silence_start: 5.0\n"
            "[silencedetect] silence_end: 7.0 | silence_duration: 2.0\n"
            "[silencedetect] silence_start: 10.0\n"
        )
        segs = parse_silencedetect_output(log, 12.0, max_segment_seconds=25.0)
        assert len(segs) == 2
        assert segs[0] == pytest.approx((1.88, 5.12), abs=0.01)
        assert segs[1] == pytest.approx((6.88, 10.12), abs=0.01)

    def test_drops_short_blips_and_prevents_padding_overlap(self):
        log = (
            "silence_start: 0\n"
            "silence_end: 1.0\n"
            "silence_start: 1.1\n"   # 0.1s blip -> dropped
            "silence_end: 2.0\n"
            "silence_start: 4.0\n"
            "silence_end: 4.1\n"   # very short gap between two real segments
            "silence_start: 6.0\n"
        )
        segs = parse_silencedetect_output(log, 6.0)
        assert len(segs) == 2
        assert segs[0][1] <= segs[1][0]

    def test_subdivides_overlong_speech_and_handles_no_silence(self):
        segs = parse_silencedetect_output("", 60.0, max_segment_seconds=25.0)
        assert len(segs) == 3
        assert segs[0][0] == 0.0
        assert segs[-1][1] == 60.0
        for s, e in segs:
            assert 0.0 < (e - s) <= 25.001

    def test_pure_silence_returns_empty_list(self):
        log = "silence_start: 0.0\nsilence_end: 10.0\n"
        assert parse_silencedetect_output(log, 10.0) == []


class TestGroupWordsIntoCues:

    def test_cjk_words_join_without_spaces_and_split_on_pause_or_punct(self):
        words = [
            {"word": "language Japanese<asr_text>", "start": 0.0, "end": 0.1},
            {"word": "お", "start": 0.2, "end": 0.3},
            {"word": "は", "start": 0.3, "end": 0.4},
            {"word": "よう", "start": 0.4, "end": 0.6},
            {"word": "。", "start": 0.6, "end": 0.7},
            {"word": "元", "start": 2.0, "end": 2.2},
            {"word": "気", "start": 2.2, "end": 2.4},
        ]
        cues = group_words_into_cues(words)
        assert len(cues) == 2
        assert cues[0].text == "おはよう。"
        assert cues[0].start_time == 200
        assert cues[0].end_time == 700
        assert cues[1].text == "元気"

    def test_english_words_preserve_spaces_and_timestamps_keys(self):
        words = [
            {"text": "Hello", "start_time": 0.0, "end_time": 0.4},
            {"text": "world", "start_time": 0.5, "end_time": 0.9},
            {"text": "again", "start_time": 2.2, "end_time": 2.6},
        ]
        cues = group_words_into_cues(words)
        assert [c.text for c in cues] == ["Hello world", "again"]


class TestEndToEndApiTranscription:

    def _run(self, tmp_path, handler, *, api_cfg=None, media=None, language="auto",
             existing_srt=None, clock=None, cancellation=None):
        source = tmp_path / "episode.wav"
        source.write_bytes(b"RIFFwav")
        if existing_srt is not None:
            (tmp_path / "episode.srt").write_text(existing_srt, encoding="utf-8")

        requests = []

        def wrapped(request):
            fields, files = _extract_multipart(request)
            requests.append((request, fields, files))
            return handler(request, fields, files)

        clock = clock or FakeClock()
        cancellation = cancellation or CancellationToken()
        with httpx.Client(transport=httpx.MockTransport(wrapped)) as http_client:
            adapter = OpenAIAudioAdapter(
                http_client=http_client, sleep_fn=clock.sleep, clock_fn=clock
            )
            transcriber = WhisperTranscriber(
                media=media or FakeApiMediaAdapter(duration=12.0),
                api_adapter=adapter,
            )
            outcome = transcriber.transcribe(
                TranscriptionRequest(
                    source=source,
                    language=language,
                    backend=BACKEND_QWEN3_ASR_API,
                    asr_api=api_cfg or AsrApiConfig(
                        base_url="http://127.0.0.1:8081/v1",
                        model="qwen3-asr",
                    ),
                ),
                cancellation=cancellation,
            )
        return outcome, requests, clock

    def test_verbose_json_segments_chunked_and_offset_merged(self, tmp_path):
        def handler(request, fields, files):
            assert "prompt" not in fields
            assert "language" not in fields
            assert fields["response_format"] == FORMAT_VERBOSE_JSON
            idx = len(seen)
            seen.append(idx)
            return httpx.Response(
                200,
                json={
                    "text": f"line {idx}",
                    "segments": [
                        {"start": 1.0, "end": 3.0, "text": f"language Japanese<asr_text>第{idx+1}段"}
                    ],
                },
                request=request,
            )

        seen = []
        media = FakeApiMediaAdapter(duration=400.0)
        cfg = AsrApiConfig(
            base_url="http://127.0.0.1:8081/v1",
            model="Qwen/Qwen3-ASR-1.7B",
            chunk_seconds=240,
        )
        outcome, requests, _ = self._run(tmp_path, handler, api_cfg=cfg, media=media)
        assert isinstance(outcome, Completed)
        assert len(media.rendered_chunks) == 2
        assert len(requests) == 2
        cues = parse_srt_from_file(str(outcome.srt_path))
        assert len(cues) == 2
        assert cues[0].text == "第1段"
        assert cues[0].start_time == 1000
        assert cues[1].text == "第2段"
        assert cues[1].start_time == 241000

    def test_verbose_json_words_builds_cjk_cues(self, tmp_path):
        def handler(request, fields, files):
            assert fields["language"] == "ja"
            return httpx.Response(
                200,
                json={
                    "words": [
                        {"word": "テスト", "start": 0.5, "end": 1.0},
                        {"word": "です", "start": 1.0, "end": 1.4},
                        {"word": "。", "start": 1.4, "end": 1.5},
                    ]
                },
                request=request,
            )

        outcome, _, _ = self._run(tmp_path, handler, language="ja")
        assert isinstance(outcome, Completed)
        cues = parse_srt_from_file(str(outcome.srt_path))
        assert len(cues) == 1
        assert cues[0].text == "テストです。"

    def test_srt_fallback_is_remembered_for_subsequent_chunks(self, tmp_path):
        def handler(request, fields, files):
            fmt = fields["response_format"]
            if fmt == FORMAT_VERBOSE_JSON:
                return httpx.Response(
                    400,
                    json={"error": {"message": "verbose_json unsupported"}},
                    request=request,
                )
            assert fmt == FORMAT_SRT
            return httpx.Response(
                200,
                text="1\n00:00:01,000 --> 00:00:02,000\nchunk srt\n",
                headers={"content-type": "text/plain"},
                request=request,
            )

        media = FakeApiMediaAdapter(duration=300.0)
        cfg = AsrApiConfig(chunk_seconds=200)
        outcome, requests, _ = self._run(tmp_path, handler, api_cfg=cfg, media=media)
        assert isinstance(outcome, Completed)
        # Chunk 0 tried verbose_json -> 400 -> srt -> 200; Chunk 1 went straight to srt.
        assert [fields["response_format"] for _, fields, _ in requests] == [
            FORMAT_VERBOSE_JSON,
            FORMAT_SRT,
            FORMAT_SRT,
        ]
        cues = parse_srt_from_file(str(outcome.srt_path))
        assert [c.start_time for c in cues] == [1000, 201000]

    def test_llama_server_json_only_switches_to_silence_segmentation(self, tmp_path):
        def handler(request, fields, files):
            fmt = fields["response_format"]
            if fmt != FORMAT_JSON:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Only 'json' response_format is supported for transcription"}},
                    request=request,
                )
            idx = sum(1 for _, f, _ in seen_json)
            seen_json.append(fields)
            return httpx.Response(
                200,
                json={"text": f"language Japanese<asr_text>セリフ{idx + 1}"},
                request=request,
            )

        seen_json = []
        media = FakeApiMediaAdapter(
            duration=10.0,
            silence_log="silence_start: 0.0\nsilence_end: 1.0\nsilence_start: 3.0\nsilence_end: 5.0\nsilence_start: 8.0\n",
        )
        outcome, requests, _ = self._run(tmp_path, handler, media=media)
        assert isinstance(outcome, Completed)
        # Should skip SRT after llama-server's "Only 'json'" hint, then send 2 silence segments.
        assert [fields["response_format"] for _, fields, _ in requests] == [
            FORMAT_VERBOSE_JSON,
            FORMAT_JSON,
            FORMAT_JSON,
        ]
        assert media.detect_calls == 1
        cues = parse_srt_from_file(str(outcome.srt_path))
        assert [c.text for c in cues] == ["セリフ1", "セリフ2"]

    def test_text_only_200_falls_back_in_auto_and_fails_in_server_mode(self, tmp_path):
        def text_only_handler(request, fields, files):
            return httpx.Response(200, json={"text": "純文字沒有時間軸"}, request=request)

        media = FakeApiMediaAdapter(duration=6.0, silence_log="")
        outcome_auto, _, _ = self._run(
            tmp_path,
            text_only_handler,
            api_cfg=AsrApiConfig(timestamp_mode=TIMESTAMP_AUTO),
            media=media,
        )
        assert isinstance(outcome_auto, Completed)
        assert media.detect_calls == 1

        outcome_server, _, _ = self._run(
            tmp_path,
            text_only_handler,
            api_cfg=AsrApiConfig(timestamp_mode=TIMESTAMP_SERVER),
            media=FakeApiMediaAdapter(duration=6.0),
        )
        assert isinstance(outcome_server, Failed)
        assert outcome_server.stage == "transcribing"

    def test_explicit_silence_mode_skips_format_probe_and_supports_flac(self, tmp_path):
        def handler(request, fields, files):
            assert fields["response_format"] == FORMAT_JSON
            assert files["file"]["filename"].endswith(".flac")
            assert files["file"]["content_type"] == "audio/flac"
            return httpx.Response(200, json={"text": "分段內容"}, request=request)

        media = FakeApiMediaAdapter(duration=5.0, silence_log="")
        cfg = AsrApiConfig(
            timestamp_mode=TIMESTAMP_SILENCE,
            upload_format=UPLOAD_FLAC,
            api_key="sk-secret",
        )
        outcome, requests, _ = self._run(tmp_path, handler, api_cfg=cfg, media=media)
        assert isinstance(outcome, Completed)
        assert len(requests) == 1
        assert requests[0][0].headers["Authorization"] == "Bearer sk-secret"
        assert len(media.encoded_uploads) == 1

    def test_retries_transient_500_and_fails_immediately_on_401(self, tmp_path):
        attempts = {"n": 0}

        def flaky(request, fields, files):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(500, json={"error": "busy"}, request=request)
            return httpx.Response(
                200,
                json={"segments": [{"start": 0.0, "end": 1.0, "text": "ok"}]},
                request=request,
            )

        clock = FakeClock()
        outcome, requests, _ = self._run(tmp_path, flaky, clock=clock)
        assert isinstance(outcome, Completed)
        assert len(requests) == 2
        assert clock.sleeps == [transport.BACKOFF_BASE_SECONDS]

        def unauth(request, fields, files):
            return httpx.Response(401, json={"error": "bad key"}, request=request)

        outcome_401, requests_401, _ = self._run(tmp_path, unauth)
        assert isinstance(outcome_401, Failed)
        assert len(requests_401) == 1

    def test_cancellation_preserves_existing_srt_and_cleans_workspace(self, tmp_path):
        cancellation = CancellationToken()

        def handler(request, fields, files):
            cancellation.cancel()
            return httpx.Response(
                200,
                json={"segments": [{"start": 0.0, "end": 1.0, "text": "partial"}]},
                request=request,
            )

        outcome, _, _ = self._run(
            tmp_path,
            handler,
            existing_srt="keep existing srt",
            cancellation=cancellation,
        )
        assert isinstance(outcome, Cancelled)
        assert (tmp_path / "episode.srt").read_text(encoding="utf-8") == "keep existing srt"
        assert not list(tmp_path.glob(".whisper-*"))

    def test_loopback_owned_client_sets_trust_env_false_and_cancels_on_token(self):
        adapter = OpenAIAudioAdapter()
        token = CancellationToken()
        cfg = AsrApiConfig(
            base_url="http://127.0.0.1:8081/v1",
            proxy="http://proxy.invalid:8888",
        )
        with adapter.open_session(cfg, token) as client:
            assert client._trust_env is False
            assert not client.is_closed
            token.cancel()
            assert client.is_closed is True


@patch("whisper_transcription._run_process")
def test_ffmpeg_silencedetect_and_flac_encoding_use_configured_paths(mock_run, tmp_path):
    source = tmp_path / "clip.wav"
    source.write_bytes(b"wav")
    flac_dest = tmp_path / "clip.flac"

    def side_effect(cmd, cancellation, emit, stage, emit_diagnostics=True):
        if "-c:a" in cmd and "flac" in cmd:
            flac_dest.write_bytes(b"flac")
            return ""
        return "silence_start: 1.0\nsilence_end: 2.0\n"

    mock_run.side_effect = side_effect
    adapter = FfmpegMediaAdapter(ffmpeg_path="/opt/ffmpeg", ffprobe_path="/opt/ffprobe")
    segs = adapter.detect_speech_segments(
        source,
        5.0,
        noise_db=-35.0,
        min_silence_duration=0.4,
        max_segment_seconds=25.0,
        cancellation=CancellationToken(),
        emit=lambda _: None,
    )
    assert len(segs) == 2
    assert mock_run.call_args_list[0].kwargs["emit_diagnostics"] is False

    out = adapter.encode_upload_audio(
        source, flac_dest, UPLOAD_FLAC, CancellationToken(), lambda _: None
    )
    assert out == flac_dest
    assert adapter.encode_upload_audio(
        source, flac_dest, UPLOAD_WAV, CancellationToken(), lambda _: None
    ) == source
