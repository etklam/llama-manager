"""One transcription run-loop for every consumer.

The Whisper tab and the pipeline runner used to hand-roll the same per-file
Transcription loop: build a request, run it through WhisperTranscriber with an
event handler, and map the Transcription Outcome onto UI state by hand — and
both dropped the committing/completed events, so the moment the Committed SRT
lands was invisible. This module is that loop, once.

It owns the run's stop flag and cancellation token, routes the engine's event
stream onto a TranscriptionPresenter (the whole UI, injected at the seam), and
handles every Transcription Outcome exactly once: Cancelled stops the run,
Failed is logged and skipped, Completed reports the Committed SRT. No Tkinter
here; the presenter marshals to the UI thread itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from audio_download import AudioDownloader, DownloadCancelled
from utils.atomic_io import atomic_write_text
from utils.srt_parser import parse_srt_from_file
from whisper_transcription import (
    CancellationToken,
    Cancelled,
    Failed,
    TranscriptionEvent,
    TranscriptionRequest,
    WhisperTranscriber,
)


class TranscriptionPresenter:
    """Seam between the run loop and its shell.

    The loop calls these from the worker thread; the implementation marshals
    widget updates to the UI thread (after(0, ...)) and owns every widget it
    touches. Defaults are no-ops so a shell implements only what it displays.
    """

    def log(self, level: str, message: str) -> None:
        """A log line: level in {"INFO", "WARNING", "ERROR", "SUCCESS"}."""

    def status(self, message: str) -> None:
        """A one-line current status (stage names, per-file progress)."""

    def progress(self, percent: float) -> None:
        """Batch progress as a 0-100 percentage."""

    def srt_generated(self, filepath: str, srt_path: Path) -> None:
        """A Committed SRT landed for `filepath`."""

    def audio_downloaded(self, path: Path) -> None:
        """A downloaded audio file is available for reuse in the local queue."""

    def finished(self, stopped: bool) -> None:
        """The batch finished; `stopped` is True when it was interrupted."""


@dataclass(frozen=True)
class TranscriptionFileResult:
    """One file's run: the Committed SRT path, or why there is none."""

    srt_path: Optional[Path] = None
    cancelled: bool = False


@dataclass(frozen=True)
class TranscriptionBatchReport:
    """Aggregate of a run_files batch."""

    total: int
    completed: int
    failed: int
    stopped: bool


class TranscriptionRunner:
    """Run-loop for Transcription runs: one file at a time or a whole batch.

    Owns the stop flag and cancellation token of a run. `stop()` cancels the
    active Transcription and makes the loop exit after the current file; a
    Cancelled outcome is the engine's side of the same coin and stops the run
    too. Failures are logged and skipped. A successful run returns the
    Committed SRT path so the caller can sequence its next step (translate,
    update a file list).
    """

    def __init__(
        self,
        transcriber: WhisperTranscriber,
        presenter: TranscriptionPresenter,
    ):
        self._transcriber = transcriber
        self._presenter = presenter
        self._running = False
        self._stop_requested = False
        self._cancellation: Optional[CancellationToken] = None
        self.last_report: Optional[TranscriptionBatchReport] = None

    @property
    def running(self) -> bool:
        """True while run_files is iterating."""
        return self._running

    @property
    def stopped(self) -> bool:
        """True when stop() was requested (or the run was cancelled)."""
        return self._stop_requested

    def stop(self) -> None:
        """Request a stop: cancel the active Transcription, if any.

        The loop exits after the current file completes or is cancelled.
        """
        self._stop_requested = True
        if self._cancellation is not None:
            self._cancellation.cancel()

    def reset(self) -> None:
        """Discard run state after a run that used transcribe_file directly.

        run_files resets itself; callers of transcribe_file (the pipeline
        runner) must reset at the end of their own run, or a cancelled run
        would stop the next one.
        """
        self._running = False
        self._stop_requested = False
        self._cancellation = None

    def transcribe_file(
        self,
        filepath: str,
        build_request: Callable[[str], TranscriptionRequest],
    ) -> TranscriptionFileResult:
        """Run one Transcription and handle its outcome.

        Routes engine events to the presenter and logs the outcome once.
        Returns the Committed SRT path on success (or None). `cancelled` is
        True only when the user stopped the run — the caller should break its
        own loop.
        """
        if self._cancellation is None:
            self._cancellation = CancellationToken()
        if self._stop_requested:
            self._cancellation.cancel()

        name = Path(filepath).name
        try:
            request = build_request(filepath)
        except Exception as exc:
            self._presenter.log("ERROR", f"Failed: {name} - {exc}")
            return TranscriptionFileResult()

        outcome = self._transcriber.transcribe(
            request, cancellation=self._cancellation, emit=self._on_event)

        if isinstance(outcome, Cancelled):
            self._presenter.log("WARNING", f"Transcription cancelled: {name}")
            return TranscriptionFileResult(cancelled=True)
        if isinstance(outcome, Failed):
            self._presenter.log(
                "ERROR", f"Failed: {name} - {outcome.stage}: {outcome.message}")
            return TranscriptionFileResult()
        self._presenter.log("SUCCESS", f"Generated: {outcome.srt_path}")
        return TranscriptionFileResult(srt_path=outcome.srt_path)

    def run_files(
        self,
        files: List[str],
        build_request: Callable[[str], TranscriptionRequest],
    ) -> TranscriptionBatchReport:
        """Run a batch of files, stopping after the current one on stop()."""
        self._running = True
        total = len(files)
        completed = 0
        failed = 0
        try:
            for i, filepath in enumerate(files):
                if self._stop_requested:
                    self._presenter.log("WARNING", "Transcription stopped by user")
                    break
                self._presenter.status(
                    f"Processing: {Path(filepath).name} ({i + 1}/{total})")
                result = self.transcribe_file(filepath, build_request)
                if result.cancelled:
                    self._stop_requested = True
                    break
                if result.srt_path is not None:
                    completed += 1
                    self._presenter.srt_generated(filepath, result.srt_path)
                else:
                    failed += 1
                self._presenter.progress(((i + 1) / total) * 100)
        finally:
            stopped = self._stop_requested
            report = TranscriptionBatchReport(
                total=total, completed=completed, failed=failed, stopped=stopped)
            self.last_report = report
            self.reset()
            self._presenter.finished(stopped=stopped)
        return report

    def run_urls(
        self,
        urls: List[str],
        output_dir: Path,
        build_request: Callable[[str], TranscriptionRequest],
        *,
        downloader: Optional[AudioDownloader] = None,
        skip_existing: bool = False,
        output_format: str = "srt",
    ) -> TranscriptionBatchReport:
        """Download audio, transcribe it and publish a UTF-8 TXT per URL.

        Downloads and Whisper share one cancellation token. Complete audio
        remains available after a failed/stopped transcription; yt-dlp can
        reuse it (or resume its .part file) on the next run.
        """
        downloader = downloader or AudioDownloader()
        self._running = True
        self._cancellation = CancellationToken()
        if self._stop_requested:
            self._cancellation.cancel()
        completed = failed = 0
        try:
            for index, url in enumerate(urls):
                if self._stop_requested:
                    break
                self._presenter.status(f"處理網址 {index + 1}/{len(urls)}")
                try:
                    audio = downloader.download(
                        url, output_dir, cancellation=self._cancellation,
                        emit=self._on_event)
                    self._presenter.log("INFO", f"音訊：{audio}")
                    self._presenter.audio_downloaded(audio)
                    if self._cancellation.cancelled:
                        raise DownloadCancelled()
                    suffix = ".txt" if output_format == "txt" else ".srt"
                    output_path = audio.with_suffix(suffix)
                    if skip_existing and output_path.is_file():
                        self._presenter.log(
                            "INFO", f"Skipped ({suffix.upper()} exists): {audio.name}")
                    else:
                        self._presenter.status(f"轉錄：{audio.name}")
                        result = self.transcribe_file(str(audio), build_request)
                        if result.cancelled:
                            raise DownloadCancelled()
                        if result.srt_path is None:
                            failed += 1
                            continue
                        output_path = result.srt_path
                    self._presenter.srt_generated(str(audio), output_path)
                    if output_format == "txt":
                        # Already a plain transcript; nothing to derive.
                        self._presenter.log("SUCCESS", f"逐字稿：{output_path}")
                    else:
                        text = "\n".join(
                            cue.text for cue in parse_srt_from_file(str(output_path)))
                        txt_path = output_path.with_suffix(".txt")
                        if not self._cancellation._commit(
                            lambda: atomic_write_text(
                                txt_path, text + "\n" if text else "")
                        ):
                            raise DownloadCancelled()
                        self._presenter.log("SUCCESS", f"逐字稿：{txt_path}")
                    completed += 1
                except DownloadCancelled:
                    self._stop_requested = True
                    break
                except Exception as exc:
                    failed += 1
                    self._presenter.log("ERROR", f"網址處理失敗：{url} - {exc}")
                finally:
                    self._presenter.progress((index + 1) / len(urls) * 100)
        finally:
            report = TranscriptionBatchReport(
                total=len(urls), completed=completed, failed=failed,
                stopped=self._stop_requested)
            self.last_report = report
            self.reset()
            self._presenter.finished(stopped=report.stopped)
        return report

    def _on_event(self, event: TranscriptionEvent) -> None:
        """Map the engine's event stream onto the presenter, once.

        diagnostic → log line; started/progress/completed → status. The
        committing stage's completed event is the moment the Committed SRT
        lands, so it gets a status of its own instead of being dropped like
        the old per-consumer handlers did.
        """
        if event.kind == "diagnostic" and event.message:
            self._presenter.log("INFO", event.message)
        elif event.kind == "progress" and event.total:
            self._presenter.status(
                f"{event.stage}: {event.current}/{event.total}")
        elif event.kind == "started":
            self._presenter.status(event.stage.capitalize())
        elif event.kind == "completed":
            if event.stage == "committing":
                self._presenter.status("SRT committed")
            else:
                self._presenter.status(f"{event.stage.capitalize()} complete")
