"""Deep synchronous lifecycle for whisper.cpp transcription."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Protocol, Union

from asr_target import (
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    FORMAT_JSON,
    TIMESTAMP_AUTO,
    TIMESTAMP_SERVER,
    TIMESTAMP_SILENCE,
    UPLOAD_FLAC,
    validate_asr_api_config,
)
from constants import VIDEO_EXTENSIONS
from qwen3_asr_adapter import (
    OpenAIAudioAdapter,
    TranscriptionCancelledError,
    clean_qwen_asr_text,
    parse_silencedetect_output,
)
from utils.srt_parser import Cue, generate_srt_from_list, parse_srt_from_file
from whisper_policy import ChunkPlan, chunk_window, decide


@dataclass(frozen=True)
class TranscriptionRequest:
    source: Path
    cli_path: Path = Path("")
    model_path: Path = Path("")
    language: str = "auto"
    threads: int = 8
    output_dir: Optional[Path] = None
    chunk_long_audio: bool = False
    backend: str = BACKEND_WHISPER_CLI
    asr_api: Optional[AsrApiConfig] = None
    # "srt" needs a timeline (whisper.cpp); "txt" is a plain transcript and can
    # use the Qwen3-ASR API without producing subtitle cues.
    output_format: str = "srt"


@dataclass(frozen=True)
class Completed:
    srt_path: Path


@dataclass(frozen=True)
class Cancelled:
    pass


@dataclass(frozen=True)
class Failed:
    stage: str
    message: str


TranscriptionOutcome = Union[Completed, Cancelled, Failed]


@dataclass(frozen=True)
class TranscriptionEvent:
    stage: str
    kind: str
    message: Optional[str] = None
    current: Optional[int] = None
    total: Optional[int] = None


class CancellationToken:
    def __init__(self):
        self._event = threading.Event()
        self._commit_lock = threading.Lock()
        self._callbacks: List[Callable[[], None]] = []

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a callback invoked on cancel; return an unregister callable."""
        already_cancelled = False
        with self._commit_lock:
            if self._event.is_set():
                already_cancelled = True
            else:
                self._callbacks.append(callback)
        if already_cancelled:
            try:
                callback()
            except Exception:
                pass
            return lambda: None

        def unregister() -> None:
            with self._commit_lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return unregister

    def cancel(self) -> None:
        with self._commit_lock:
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                pass

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def _commit(self, action: Callable[[], None]) -> bool:
        """Run the publication commit only if cancellation has not won."""
        with self._commit_lock:
            if self._event.is_set():
                return False
            action()
            return True


class MediaAdapter(Protocol):
    def prepare_audio(self, source: Path, destination: Path,
                      cancellation: CancellationToken, emit: Callable) -> Path: ...

    def duration_seconds(self, source: Path, cancellation: CancellationToken,
                         emit: Callable) -> float: ...

    def render_chunk(self, source: Path, start_seconds: float,
                     duration_seconds: float, destination: Path,
                     cancellation: CancellationToken, emit: Callable) -> None: ...


class WhisperAdapter(Protocol):
    def transcribe(self, audio: Path, destination: Path,
                   request: TranscriptionRequest,
                   cancellation: CancellationToken, emit: Callable) -> None: ...


class _ProcessCancelled(Exception):
    pass


class _StageFailure(Exception):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def _terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return

    if os.name == "nt" and getattr(process, "pid", None):
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
            )
            process.wait(timeout=5)
            return
        except (OSError, subprocess.SubprocessError):
            pass

    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_process(
    command: List[str],
    cancellation: CancellationToken,
    emit: Callable[[TranscriptionEvent], None],
    stage: str,
    *,
    emit_diagnostics: bool = True,
) -> str:
    if cancellation.cancelled:
        raise _ProcessCancelled()

    creationflags = (
        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    )
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        universal_newlines=True,
        creationflags=creationflags,
    )
    lines: List[str] = []

    def read_output() -> None:
        if process.stdout is None:
            return
        try:
            for raw_line in iter(process.stdout.readline, ""):
                line = raw_line.rstrip()
                if line:
                    lines.append(line)
                    if emit_diagnostics:
                        emit(TranscriptionEvent(stage, "diagnostic", message=line))
        except (OSError, ValueError):
            # The main thread may close the pipe during cancellation.
            pass

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()

    try:
        while process.poll() is None:
            if cancellation.cancelled:
                _terminate_process(process)
                reader.join(timeout=1)
                raise _ProcessCancelled()
            time.sleep(0.05)

        reader.join(timeout=1)
        if cancellation.cancelled:
            raise _ProcessCancelled()
        if process.returncode != 0:
            # Prefer an explicit error line; fall back to the last output so a
            # silent failure still reports something actionable.
            detail = next(
                (line for line in lines
                 if line.lower().startswith("error:")),
                None,
            ) or (lines[-1] if lines else
                  f"process exited with code {process.returncode}")
            raise RuntimeError(detail)
        return "\n".join(lines)
    finally:
        # The reader thread is done or about to be; release the pipe instead
        # of waiting for garbage collection.
        try:
            if process.stdout is not None:
                process.stdout.close()
        except (OSError, ValueError):
            pass


def _detect_hwaccel_args(ffmpeg_path: str = "ffmpeg") -> List[str]:
    if platform.system() != "Windows":
        return []
    try:
        result = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
        if "d3d11va" in result.stdout:
            return ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"]
    except Exception:
        pass
    return []


class FfmpegMediaAdapter:
    def __init__(self, ffmpeg_path: str = "ffmpeg", ffprobe_path: str = "ffprobe"):
        self.ffmpeg_path = str(ffmpeg_path)
        self.ffprobe_path = str(ffprobe_path)
        self._hwaccel_args: Optional[List[str]] = None

    def get_hwaccel_args(self) -> List[str]:
        if self._hwaccel_args is None:
            self._hwaccel_args = _detect_hwaccel_args(self.ffmpeg_path)
        return self._hwaccel_args

    def prepare_audio(
        self,
        source: Path,
        destination: Path,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> Path:
        if source.suffix.lower() == ".wav":
            return source

        command = [self.ffmpeg_path, "-y"]
        if source.suffix.lower() in VIDEO_EXTENSIONS:
            command.extend(self.get_hwaccel_args())
        command.extend([
            "-i", str(source),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(destination),
        ])
        _run_process(command, cancellation, emit, "preparing")
        if not destination.exists():
            raise RuntimeError("ffmpeg produced no WAV")
        return destination

    def duration_seconds(
        self,
        source: Path,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> float:
        output = _run_process([
            self.ffprobe_path, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(source),
        ], cancellation, emit, "probing")
        try:
            return float(output.strip().splitlines()[-1])
        except (IndexError, ValueError) as exc:
            raise RuntimeError(f"ffprobe returned invalid duration: {output!r}") from exc

    def render_chunk(
        self,
        source: Path,
        start_seconds: float,
        duration_seconds: float,
        destination: Path,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        _run_process([
            self.ffmpeg_path, "-y",
            "-ss", f"{start_seconds:.3f}",
            "-t", f"{duration_seconds:.3f}",
            "-i", str(source),
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(destination),
        ], cancellation, emit, "chunking")
        if not destination.exists():
            raise RuntimeError("ffmpeg produced no chunk WAV")

    def detect_speech_segments(
        self,
        source: Path,
        total_duration: float,
        *,
        noise_db: float,
        min_silence_duration: float,
        max_segment_seconds: float,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> List[tuple[float, float]]:
        output = _run_process(
            [
                self.ffmpeg_path, "-hide_banner", "-nostats",
                "-i", str(source),
                "-af", (
                    f"silencedetect=noise={noise_db:.1f}dB"
                    f":d={min_silence_duration:.2f}"
                ),
                "-f", "null", "-",
            ],
            cancellation,
            emit,
            "segmenting",
            emit_diagnostics=False,
        )
        return parse_silencedetect_output(
            output,
            total_duration,
            max_segment_seconds=max_segment_seconds,
        )

    def encode_upload_audio(
        self,
        source_wav: Path,
        destination: Path,
        upload_format: str,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> Path:
        if upload_format != UPLOAD_FLAC:
            return source_wav
        _run_process(
            [
                self.ffmpeg_path, "-y",
                "-i", str(source_wav),
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "flac",
                str(destination),
            ],
            cancellation,
            emit,
            "preparing",
            emit_diagnostics=False,
        )
        if not destination.exists():
            raise RuntimeError("ffmpeg produced no FLAC upload file")
        return destination


def _is_ansi_safe(text: str) -> bool:
    """Can this path survive whisper-cli's narrow (ANSI codepage) handling?

    whisper-cli takes its paths as narrow bytes in the active Windows ANSI
    codepage rather than as UTF-16, so any character the codepage cannot encode
    reaches it as a literal "?" and the open fails with a path that looks
    plausible but names nothing. On cp950 (Traditional Chinese) that includes
    common Japanese kanji such as 瀬, so a folder like "七瀬ひな" breaks while
    its neighbours work. Non-Windows platforms pass paths as bytes and need no
    such check.
    """
    if os.name != "nt":
        return True
    try:
        text.encode("mbcs")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


class WhisperCliAdapter:
    def _build_command(
        self,
        audio: Path,
        output_base: Path,
        request: TranscriptionRequest,
    ) -> List[str]:
        command = [
            str(request.cli_path),
            "-m", str(request.model_path),
            "-f", str(audio),
            "--output-srt",
            "--output-file", str(output_base),
            "-t", str(request.threads),
            "--max-len", "0",
            "--entropy-thold", "2.4",
            "--logprob-thold", "-1.0",
            "--no-speech-thold", "0.6",
            "--temperature", "0.0",
            "--no-fallback",
            "--max-context", "0",
        ]
        if request.language and request.language != "auto":
            command.extend(["--language", request.language])
        return command

    def transcribe(
        self,
        audio: Path,
        destination: Path,
        request: TranscriptionRequest,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        output_base = destination.with_suffix("")

        # Media living under a path this machine's ANSI codepage cannot express
        # is transcribed through an ANSI-safe scratch directory: whisper-cli only
        # ever sees representable paths, and we move the SRT back ourselves. The
        # model path is checked too, since it is passed the same way.
        if not all(_is_ansi_safe(str(p)) for p in
                   (audio, output_base, request.model_path)):
            self._transcribe_via_scratch(
                audio, destination, request, cancellation, emit)
            return

        _run_process(
            self._build_command(audio, output_base, request),
            cancellation, emit, "transcribing")
        if not destination.exists():
            raise RuntimeError("whisper-cli produced no SRT")

    def _transcribe_via_scratch(
        self,
        audio: Path,
        destination: Path,
        request: TranscriptionRequest,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        """Run whisper-cli entirely inside an ANSI-safe scratch directory."""
        if not _is_ansi_safe(str(request.model_path)):
            raise RuntimeError(
                "Whisper model path contains characters the system ANSI "
                f"codepage cannot represent: {request.model_path}"
            )

        with tempfile.TemporaryDirectory(prefix="whisper-ansi-") as scratch_name:
            scratch = Path(scratch_name)
            if not _is_ansi_safe(str(scratch)):
                raise RuntimeError(
                    "No ANSI-safe temporary directory available for a source "
                    f"path the ANSI codepage cannot represent: {audio}"
                )

            staged_audio = scratch / "input.wav"
            staged_base = scratch / "result"
            staged_srt = staged_base.with_suffix(".srt")
            shutil.copy2(audio, staged_audio)

            _run_process(
                self._build_command(staged_audio, staged_base, request),
                cancellation, emit, "transcribing")
            if not staged_srt.exists():
                raise RuntimeError("whisper-cli produced no SRT")

            # Back to the caller's (possibly non-representable) destination via
            # Python, which uses the wide Windows API and handles it correctly.
            shutil.copyfile(staged_srt, destination)

        if not destination.exists():
            raise RuntimeError("whisper-cli produced no SRT")


class WhisperTranscriber:
    def __init__(
        self,
        media: Optional[MediaAdapter] = None,
        whisper: Optional[WhisperAdapter] = None,
        api_adapter: Optional[OpenAIAudioAdapter] = None,
    ):
        self._media = media or FfmpegMediaAdapter()
        self._whisper = whisper or WhisperCliAdapter()
        self._api_adapter = api_adapter

    def _get_api_adapter(self) -> OpenAIAudioAdapter:
        if self._api_adapter is None:
            self._api_adapter = OpenAIAudioAdapter()
        return self._api_adapter

    def set_media_tools(self, ffmpeg_path: str | Path,
                        ffprobe_path: str | Path) -> None:
        """Apply new media tool paths to future runs.

        The application shares one transcriber between the Whisper tab and the
        Workbench.  Replacing only the built-in FFmpeg adapter keeps that
        sharing intact while allowing a user to change tools without restarting
        the GUI.  Test/custom adapters are intentionally left untouched.
        """
        if isinstance(self._media, FfmpegMediaAdapter):
            self._media = FfmpegMediaAdapter(
                ffmpeg_path=str(ffmpeg_path), ffprobe_path=str(ffprobe_path))

    def transcribe(
        self,
        request: TranscriptionRequest,
        *,
        cancellation: CancellationToken,
        emit: Optional[Callable[[TranscriptionEvent], None]] = None,
    ) -> TranscriptionOutcome:
        observer = emit or (lambda event: None)

        def safe_emit(event: TranscriptionEvent) -> None:
            try:
                observer(event)
            except Exception:
                pass

        emit = safe_emit
        source = Path(request.source)
        output_dir = Path(request.output_dir) if request.output_dir else source.parent
        output_format = "txt" if getattr(request, "output_format", "srt") == "txt" else "srt"
        final_output = output_dir / f"{source.stem}.{output_format}"
        workspace: Optional[Path] = None

        stage = "preparing"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            workspace = Path(tempfile.mkdtemp(prefix=".whisper-", dir=output_dir))
            if not source.exists():
                return Failed(stage, f"Input file not found: {source}")
            if cancellation.cancelled:
                return Cancelled()
            if request.backend == BACKEND_QWEN3_ASR_API:
                api_error = validate_asr_api_config(request.asr_api)
                if api_error:
                    return Failed(stage, api_error)

            emit(TranscriptionEvent(stage, "started"))
            prepared = self._media.prepare_audio(
                source, workspace / "prepared.wav", cancellation, emit)
            if cancellation.cancelled:
                return Cancelled()
            emit(TranscriptionEvent(stage, "completed"))

            candidate = workspace / f"result.{output_format}"
            if request.backend == BACKEND_QWEN3_ASR_API:
                stage = "probing"
                emit(TranscriptionEvent(stage, "started"))
                duration = self._media.duration_seconds(prepared, cancellation, emit)
                if cancellation.cancelled:
                    return Cancelled()
                emit(TranscriptionEvent(stage, "completed"))
                stage = "transcribing"
                if output_format == "txt":
                    # Plain transcript: no SRT, no silence segmentation.
                    self._transcribe_via_api_text(
                        prepared, duration, workspace, candidate,
                        request, cancellation, emit)
                else:
                    self._transcribe_via_api(
                        prepared, duration, workspace, candidate,
                        request, cancellation, emit)
            else:
                # whisper.cpp always writes an SRT; TXT mode derives text from
                # that committed cue stream and drops the timing.
                srt_candidate = (workspace / "result.srt"
                                 if output_format == "txt" else candidate)
                if request.chunk_long_audio:
                    stage = "probing"
                    emit(TranscriptionEvent(stage, "started"))
                    duration = self._media.duration_seconds(prepared, cancellation, emit)
                    if cancellation.cancelled:
                        return Cancelled()
                    emit(TranscriptionEvent(stage, "completed"))
                    plan = decide(duration)
                    if plan.chunked:
                        stage = "chunking"
                        emit(TranscriptionEvent(stage, "started"))
                        self._transcribe_chunks(
                            prepared, duration, workspace, srt_candidate,
                            request, plan, cancellation, emit)
                        if cancellation.cancelled:
                            return Cancelled()
                        emit(TranscriptionEvent(stage, "completed"))
                    else:
                        self._transcribe_one(
                            prepared, srt_candidate, request, cancellation, emit)
                else:
                    self._transcribe_one(
                        prepared, srt_candidate, request, cancellation, emit)
                if output_format == "txt":
                    self._write_text_from_srt(srt_candidate, candidate, emit)

            if cancellation.cancelled:
                return Cancelled()
            if not candidate.exists():
                missing_msg = (
                    f"ASR API produced no {output_format.upper()}"
                    if request.backend == BACKEND_QWEN3_ASR_API
                    else f"whisper-cli produced no {output_format.upper()}"
                )
                return Failed(stage, missing_msg)

            stage = "committing"
            emit(TranscriptionEvent(stage, "started"))
            committed = cancellation._commit(
                lambda: os.replace(candidate, final_output))
            if not committed:
                return Cancelled()
            emit(TranscriptionEvent(stage, "completed"))
            return Completed(final_output)
        except (_ProcessCancelled, TranscriptionCancelledError):
            return Cancelled()
        except _StageFailure as exc:
            if cancellation.cancelled:
                return Cancelled()
            return Failed(exc.stage, str(exc))
        except Exception as exc:
            if cancellation.cancelled:
                return Cancelled()
            return Failed(stage, str(exc))
        finally:
            if workspace is not None:
                shutil.rmtree(workspace, ignore_errors=True)

    def _transcribe_one(
        self,
        audio: Path,
        candidate: Path,
        request: TranscriptionRequest,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        stage = "transcribing"
        emit(TranscriptionEvent(stage, "started"))
        try:
            self._whisper.transcribe(
                audio, candidate, request, cancellation, emit)
        except _ProcessCancelled:
            raise
        except Exception as exc:
            raise _StageFailure(stage, str(exc)) from exc
        emit(TranscriptionEvent(stage, "completed"))

    def _prepare_upload_file(
        self,
        wav_path: Path,
        upload_path: Path,
        upload_format: str,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> tuple[Path, Optional[Path]]:
        if upload_format != UPLOAD_FLAC or not hasattr(self._media, "encode_upload_audio"):
            return wav_path, None
        try:
            encoded = self._media.encode_upload_audio(
                wav_path, upload_path, upload_format, cancellation, emit
            )
        except (_ProcessCancelled, TranscriptionCancelledError):
            raise
        except Exception as exc:
            raise _StageFailure("preparing", str(exc)) from exc
        cleanup = encoded if encoded != wav_path else None
        return encoded, cleanup

    @staticmethod
    def _write_text_from_srt(
        srt_path: Path,
        destination: Path,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        if not srt_path.exists():
            raise _StageFailure("transcribing", "whisper-cli produced no SRT")
        cues = parse_srt_from_file(str(srt_path))
        text = "\n".join(
            clean_qwen_asr_text(cue.text)
            for cue in cues
            if cue.text.strip()
        )
        destination.write_text(text + ("\n" if text else ""), encoding="utf-8")

    def _transcribe_via_api_text(
        self,
        prepared: Path,
        duration: float,
        workspace: Path,
        candidate: Path,
        request: TranscriptionRequest,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        """Plain-text transcription through the Qwen3-ASR API.

        The endpoint only needs to return text. Long audio is cut into
        ``chunk_seconds`` requests purely to bound memory/request size; no
        silence detection or cue construction runs here.
        """
        api_cfg = request.asr_api
        assert api_cfg is not None
        adapter = self._get_api_adapter()
        plan = decide(duration, chunk_seconds=api_cfg.chunk_seconds)
        texts: List[str] = []
        with adapter.open_session(api_cfg, cancellation) as client:
            if not plan.chunked:
                emit(TranscriptionEvent("transcribing", "started"))
                upload_file, cleanup = self._prepare_upload_file(
                    prepared, workspace / "upload.flac", api_cfg.upload_format,
                    cancellation, emit,
                )
                try:
                    texts.append(adapter.transcribe_plain_text(
                        upload_file, request, cancellation, emit, client=client))
                finally:
                    if cleanup is not None:
                        cleanup.unlink(missing_ok=True)
                emit(TranscriptionEvent("transcribing", "completed"))
            else:
                for index in range(plan.chunk_count):
                    if cancellation.cancelled:
                        return
                    start, chunk_duration = chunk_window(plan, duration, index)
                    audio_path = workspace / f"chunk-{index:03d}.wav"
                    emit(TranscriptionEvent(
                        "chunking", "progress", current=index + 1,
                        total=plan.chunk_count))
                    self._media.render_chunk(
                        prepared, start, chunk_duration, audio_path,
                        cancellation, emit)
                    if cancellation.cancelled:
                        return
                    upload_file, cleanup = self._prepare_upload_file(
                        audio_path, workspace / f"chunk-{index:03d}.flac",
                        api_cfg.upload_format, cancellation, emit,
                    )
                    emit(TranscriptionEvent(
                        "transcribing", "started", current=index + 1,
                        total=plan.chunk_count))
                    try:
                        texts.append(adapter.transcribe_plain_text(
                            upload_file, request, cancellation, emit,
                            client=client))
                    finally:
                        if cleanup is not None:
                            cleanup.unlink(missing_ok=True)
                        audio_path.unlink(missing_ok=True)
                    emit(TranscriptionEvent(
                        "transcribing", "completed", current=index + 1,
                        total=plan.chunk_count))
        combined = "\n".join(text.strip() for text in texts if text and text.strip())
        candidate.write_text(combined + ("\n" if combined else ""), encoding="utf-8")

    def _transcribe_via_api(
        self,
        prepared: Path,
        duration: float,
        workspace: Path,
        candidate: Path,
        request: TranscriptionRequest,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        api_cfg = request.asr_api
        assert api_cfg is not None
        adapter = self._get_api_adapter()
        with adapter.open_session(api_cfg, cancellation) as client:
            use_silence_directly = (
                api_cfg.timestamp_mode == TIMESTAMP_SILENCE
                or (
                    api_cfg.timestamp_mode == TIMESTAMP_AUTO
                    and api_cfg.response_format == FORMAT_JSON
                )
            )
            if use_silence_directly:
                self._transcribe_via_silence_segments(
                    prepared, duration, workspace, candidate,
                    request, api_cfg, adapter, client, cancellation, emit,
                )
                return

            plan = decide(duration, chunk_seconds=api_cfg.chunk_seconds)
            if not plan.chunked:
                stage = "transcribing"
                emit(TranscriptionEvent(stage, "started"))
                upload_file, cleanup = self._prepare_upload_file(
                    prepared, workspace / "upload.flac", api_cfg.upload_format,
                    cancellation, emit,
                )
                try:
                    try:
                        first_result = adapter.transcribe_chunk(
                            upload_file, candidate, request, cancellation, emit,
                            client=client,
                        )
                    except (_ProcessCancelled, TranscriptionCancelledError):
                        raise
                    except Exception as exc:
                        raise _StageFailure(stage, str(exc)) from exc
                finally:
                    if cleanup is not None:
                        cleanup.unlink(missing_ok=True)
                if cancellation.cancelled:
                    return
                if first_result.has_timestamps:
                    emit(TranscriptionEvent(stage, "completed"))
                    return
            else:
                chunk_srts: List[Path] = []
                offsets: List[float] = []
                preferred_fmt: Optional[str] = None
                need_silence_fallback = False

                for index in range(plan.chunk_count):
                    if cancellation.cancelled:
                        return
                    start, chunk_duration = chunk_window(plan, duration, index)
                    audio_path = workspace / f"chunk-{index:03d}.wav"
                    srt_path = workspace / f"chunk-{index:03d}.srt"
                    emit(TranscriptionEvent(
                        "chunking", "progress", current=index + 1,
                        total=plan.chunk_count))
                    try:
                        self._media.render_chunk(
                            prepared, start, chunk_duration, audio_path,
                            cancellation, emit)
                    except (_ProcessCancelled, TranscriptionCancelledError):
                        raise
                    except Exception as exc:
                        raise _StageFailure("chunking", str(exc)) from exc
                    if cancellation.cancelled:
                        return

                    emit(TranscriptionEvent(
                        "transcribing", "started", current=index + 1,
                        total=plan.chunk_count))
                    upload_file, cleanup = self._prepare_upload_file(
                        audio_path, workspace / f"chunk-{index:03d}.flac",
                        api_cfg.upload_format, cancellation, emit,
                    )
                    try:
                        try:
                            res = adapter.transcribe_chunk(
                                upload_file, srt_path, request, cancellation, emit,
                                client=client, preferred_format=preferred_fmt,
                            )
                        except (_ProcessCancelled, TranscriptionCancelledError):
                            raise
                        except Exception as exc:
                            raise _StageFailure("transcribing", str(exc)) from exc
                    finally:
                        if cleanup is not None:
                            cleanup.unlink(missing_ok=True)
                        audio_path.unlink(missing_ok=True)

                    if cancellation.cancelled:
                        return
                    if index == 0 and not res.has_timestamps:
                        need_silence_fallback = True
                        break
                    if not res.has_timestamps or not srt_path.exists():
                        raise _StageFailure(
                            "transcribing",
                            f"chunk {index + 1} 未回傳有效時間軸字幕",
                        )
                    preferred_fmt = res.resolved_format
                    emit(TranscriptionEvent(
                        "transcribing", "completed", current=index + 1,
                        total=plan.chunk_count))
                    chunk_srts.append(srt_path)
                    offsets.append(start)

                if not need_silence_fallback:
                    self._merge_srt_chunks(chunk_srts, offsets, candidate, emit)
                    return

            if api_cfg.timestamp_mode == TIMESTAMP_SERVER:
                raise _StageFailure(
                    "transcribing",
                    "端點未回傳時間軸（SRT / verbose_json）；請確認伺服器已掛載 "
                    "Qwen3-ForcedAligner，或將時間軸模式改為「自動偵測」／「FFmpeg 靜音切段」。",
                )
            emit(TranscriptionEvent(
                "transcribing",
                "diagnostic",
                message="端點未回傳時間軸（僅提供純文字輸出），自動切換為 FFmpeg 靜音切段產生 SRT。",
            ))
            self._transcribe_via_silence_segments(
                prepared, duration, workspace, candidate,
                request, api_cfg, adapter, client, cancellation, emit,
            )

    def _transcribe_via_silence_segments(
        self,
        prepared: Path,
        duration: float,
        workspace: Path,
        candidate: Path,
        request: TranscriptionRequest,
        api_cfg: AsrApiConfig,
        adapter: OpenAIAudioAdapter,
        client,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        stage = "segmenting"
        emit(TranscriptionEvent(stage, "started"))
        if not hasattr(self._media, "detect_speech_segments"):
            raise _StageFailure(stage, "媒體轉接器不支援 FFmpeg 靜音切段。")
        try:
            segments = self._media.detect_speech_segments(
                prepared,
                duration,
                noise_db=api_cfg.silence_noise_db,
                min_silence_duration=api_cfg.silence_min_duration,
                max_segment_seconds=api_cfg.max_segment_seconds,
                cancellation=cancellation,
                emit=emit,
            )
        except (_ProcessCancelled, TranscriptionCancelledError):
            raise
        except Exception as exc:
            raise _StageFailure(stage, str(exc)) from exc
        if cancellation.cancelled:
            return
        emit(TranscriptionEvent(stage, "completed"))
        emit(TranscriptionEvent(
            stage,
            "diagnostic",
            message=f"FFmpeg 靜音切段完成：共 {len(segments)} 個語音片段。",
        ))
        if not segments:
            candidate.write_text("", encoding="utf-8")
            emit(TranscriptionEvent(
                "transcribing",
                "diagnostic",
                message="未偵測到有效語音片段，輸出空字幕檔。",
            ))
            return

        cues: List[Cue] = []
        total = len(segments)
        for index, (start_s, end_s) in enumerate(segments):
            if cancellation.cancelled:
                return
            seg_wav = workspace / f"seg-{index:04d}.wav"
            seg_flac = workspace / f"seg-{index:04d}.flac"
            seg_dur = max(0.05, end_s - start_s)
            try:
                self._media.render_chunk(
                    prepared, start_s, seg_dur, seg_wav, cancellation, emit
                )
            except (_ProcessCancelled, TranscriptionCancelledError):
                raise
            except Exception as exc:
                raise _StageFailure("chunking", str(exc)) from exc
            if cancellation.cancelled:
                return

            emit(TranscriptionEvent(
                "transcribing", "progress", current=index + 1, total=total
            ))
            cleanup = None
            try:
                upload_file, cleanup = self._prepare_upload_file(
                    seg_wav, seg_flac, api_cfg.upload_format, cancellation, emit
                )
                text = adapter.transcribe_plain_text(
                    upload_file, request, cancellation, emit, client=client
                )
            except (_ProcessCancelled, TranscriptionCancelledError):
                raise
            except Exception as exc:
                raise _StageFailure("transcribing", str(exc)) from exc
            finally:
                if cleanup is not None:
                    cleanup.unlink(missing_ok=True)
                seg_wav.unlink(missing_ok=True)

            cleaned = clean_qwen_asr_text(text)
            if cleaned:
                start_ms = max(0, int(round(start_s * 1000)))
                end_ms = max(start_ms + 1, int(round(end_s * 1000)))
                cues.append(Cue(start_time=start_ms, end_time=end_ms, text=cleaned))

        if cancellation.cancelled:
            return
        emit(TranscriptionEvent("merging", "started"))
        try:
            candidate.write_text(generate_srt_from_list(cues), encoding="utf-8")
        except Exception as exc:
            raise _StageFailure("merging", str(exc)) from exc
        emit(TranscriptionEvent("merging", "completed"))

    def _transcribe_chunks(
        self,
        prepared: Path,
        duration: float,
        workspace: Path,
        candidate: Path,
        request: TranscriptionRequest,
        plan: ChunkPlan,
        cancellation: CancellationToken,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        chunk_srts: List[Path] = []
        offsets: List[float] = []

        for index in range(plan.chunk_count):
            if cancellation.cancelled:
                return
            start, chunk_duration = chunk_window(plan, duration, index)
            audio_path = workspace / f"chunk-{index:03d}.wav"
            srt_path = workspace / f"chunk-{index:03d}.srt"
            emit(TranscriptionEvent(
                "chunking", "progress", current=index + 1,
                total=plan.chunk_count))
            try:
                self._media.render_chunk(
                    prepared, start, chunk_duration, audio_path,
                    cancellation, emit)
            except _ProcessCancelled:
                raise
            except Exception as exc:
                raise _StageFailure("chunking", str(exc)) from exc
            if cancellation.cancelled:
                return

            emit(TranscriptionEvent(
                "transcribing", "started", current=index + 1,
                total=plan.chunk_count))
            try:
                self._whisper.transcribe(
                    audio_path, srt_path, request, cancellation, emit)
            except _ProcessCancelled:
                raise
            except Exception as exc:
                raise _StageFailure("transcribing", str(exc)) from exc
            finally:
                audio_path.unlink(missing_ok=True)
            if not srt_path.exists():
                raise _StageFailure(
                    "transcribing", f"chunk {index + 1} produced no SRT")
            emit(TranscriptionEvent(
                "transcribing", "completed", current=index + 1,
                total=plan.chunk_count))
            chunk_srts.append(srt_path)
            offsets.append(start)

        self._merge_srt_chunks(chunk_srts, offsets, candidate, emit)

    @staticmethod
    def _merge_srt_chunks(
        chunk_srts: List[Path],
        offsets: List[float],
        candidate: Path,
        emit: Callable[[TranscriptionEvent], None],
    ) -> None:
        emit(TranscriptionEvent("merging", "started"))
        try:
            merged: List[Cue] = []
            for srt_path, offset in zip(chunk_srts, offsets):
                offset_ms = int(round(offset * 1000))
                for cue in parse_srt_from_file(str(srt_path)):
                    merged.append(Cue(
                        start_time=cue.start_time + offset_ms,
                        end_time=cue.end_time + offset_ms,
                        text=cue.text,
                    ))
            candidate.write_text(generate_srt_from_list(merged), encoding="utf-8")
        except Exception as exc:
            raise _StageFailure("merging", str(exc)) from exc
        emit(TranscriptionEvent("merging", "completed"))
