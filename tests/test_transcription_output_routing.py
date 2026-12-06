"""TXT vs SRT routing: plain transcripts skip cue construction entirely."""
from pathlib import Path

import pytest

from asr_target import BACKEND_QWEN3_ASR_API, AsrApiConfig
from whisper_transcription import (
    BACKEND_WHISPER_CLI,
    CancellationToken,
    Completed,
    TranscriptionRequest,
    WhisperTranscriber,
)


class _FakeMedia:
    def __init__(self, duration=10.0):
        self.duration = duration
        self.rendered = []

    def prepare_audio(self, source, destination, cancellation, emit):
        destination.write_bytes(b"wav")
        return destination

    def duration_seconds(self, source, cancellation, emit):
        return self.duration

    def render_chunk(self, source, start_seconds, duration_seconds,
                     destination, cancellation, emit):
        self.rendered.append((start_seconds, duration_seconds))
        destination.write_bytes(b"wav")


class _EncodingMedia(_FakeMedia):
    def encode_upload_audio(self, source, destination, upload_format,
                            cancellation, emit):
        destination.write_bytes(b"flac")
        return destination


class _Session:
    def __enter__(self):
        return object()

    def __exit__(self, *exc):
        return False


class _FakeApi:
    def __init__(self):
        self.calls = []

    def open_session(self, cfg, cancellation):
        return _Session()

    def transcribe_plain_text(self, audio, request, cancellation, emit,
                              *, client):
        self.calls.append(Path(audio).name)
        return f"text-{len(self.calls)}"


class _FakeWhisper:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, destination, request, cancellation, emit):
        self.calls += 1
        destination.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nHello\n\n"
            "2\n00:00:02,000 --> 00:00:04,000\nWorld\n",
            encoding="utf-8",
        )


def _source(tmp_path, duration_name="clip.mp4"):
    path = tmp_path / duration_name
    path.write_bytes(b"media")
    return path


def _api_config(chunk_seconds=240):
    return AsrApiConfig(chunk_seconds=chunk_seconds)


class TestTxtViaApi:
    def test_single_request_writes_only_txt(self, tmp_path):
        source = _source(tmp_path)
        api = _FakeApi()
        transcriber = WhisperTranscriber(
            media=_FakeMedia(duration=10), api_adapter=api)
        request = TranscriptionRequest(
            source=source,
            backend=BACKEND_QWEN3_ASR_API,
            asr_api=_api_config(),
            output_format="txt",
        )
        outcome = transcriber.transcribe(
            request, cancellation=CancellationToken(), emit=lambda event: None)

        assert isinstance(outcome, Completed)
        assert outcome.srt_path.suffix == ".txt"
        assert outcome.srt_path.read_text(encoding="utf-8").strip() == "text-1"
        assert not outcome.srt_path.with_suffix(".srt").exists()
        assert api.calls == ["prepared.wav"]

    def test_txt_upload_honours_the_configured_format(self, tmp_path):
        # The SRT path already encoded FLAC; the TXT path must not upload a
        # raw WAV while the settings/UI claim FLAC.
        source = _source(tmp_path)
        api = _FakeApi()
        transcriber = WhisperTranscriber(
            media=_EncodingMedia(duration=10), api_adapter=api)
        request = TranscriptionRequest(
            source=source,
            backend=BACKEND_QWEN3_ASR_API,
            asr_api=AsrApiConfig(chunk_seconds=240, upload_format="flac"),
            output_format="txt",
        )
        outcome = transcriber.transcribe(
            request, cancellation=CancellationToken(), emit=lambda event: None)

        assert isinstance(outcome, Completed)
        assert api.calls == ["upload.flac"]

    def test_long_audio_is_chunked_for_text_only(self, tmp_path):
        source = _source(tmp_path)
        api = _FakeApi()
        media = _FakeMedia(duration=100)
        transcriber = WhisperTranscriber(media=media, api_adapter=api)
        request = TranscriptionRequest(
            source=source,
            backend=BACKEND_QWEN3_ASR_API,
            asr_api=_api_config(chunk_seconds=30),
            output_format="txt",
        )
        outcome = transcriber.transcribe(
            request, cancellation=CancellationToken(), emit=lambda event: None)

        assert isinstance(outcome, Completed)
        assert outcome.srt_path.read_text(encoding="utf-8").splitlines() == [
            "text-1", "text-2", "text-3", "text-4",
        ]
        assert len(media.rendered) == 4
        assert not outcome.srt_path.with_suffix(".srt").exists()


class TestTxtViaWhisper:
    def test_whisper_srt_is_reduced_to_text(self, tmp_path):
        source = _source(tmp_path)
        whisper = _FakeWhisper()
        transcriber = WhisperTranscriber(
            media=_FakeMedia(), whisper=whisper)
        request = TranscriptionRequest(
            source=source,
            backend=BACKEND_WHISPER_CLI,
            output_format="txt",
            model_path=Path("model.bin"),
        )
        outcome = transcriber.transcribe(
            request, cancellation=CancellationToken(), emit=lambda event: None)

        assert isinstance(outcome, Completed)
        assert outcome.srt_path.suffix == ".txt"
        assert outcome.srt_path.read_text(encoding="utf-8").splitlines() == [
            "Hello", "World",
        ]
        assert whisper.calls == 1
        assert not outcome.srt_path.with_suffix(".srt").exists()


class TestDefaultStaysSrt:
    def test_default_output_is_srt(self, tmp_path):
        source = _source(tmp_path)
        whisper = _FakeWhisper()
        transcriber = WhisperTranscriber(
            media=_FakeMedia(), whisper=whisper)
        request = TranscriptionRequest(
            source=source,
            backend=BACKEND_WHISPER_CLI,
            model_path=Path("model.bin"),
        )
        outcome = transcriber.transcribe(
            request, cancellation=CancellationToken(), emit=lambda event: None)

        assert isinstance(outcome, Completed)
        assert outcome.srt_path.suffix == ".srt"
        assert "00:00:00,000" in outcome.srt_path.read_text(encoding="utf-8")
