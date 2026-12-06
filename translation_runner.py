"""Pure-Python batch subtitle/TXT translation runner.

Extracted from the old ``SubtitleTranslationTab`` so translation orchestration,
``RunSnapshot`` freezing, preflight clamping, ``CommitGate`` atomic commits,
and line-granularity progress/ETA tracking have zero GUI dependencies.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from server_backend import backend_ready_timeout
from translation.local_llm_translator import LocalLLMTranslator
from translation.preflight import plan_for_target
from translation.transport import FatalProviderError, ProviderUnavailableError
from utils.atomic_io import CommitGate, atomic_write_text
from utils.srt_parser import (
    generate_srt_from_list,
    output_path_for,
    parse_srt_from_file,
    read_text_auto,
)


READY_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class RunSnapshot:
    """Everything one translation run uses, read on the UI thread up front.

    Freezing settings into an immutable snapshot before workers start ensures
    mid-flight UI edits configure the *next* run only.
    """

    files: tuple
    target_lang: str
    replace_original: bool
    config: dict
    run_id: int


class TranslationPresenter:
    """UI boundary called by :class:`TranslationRunner` (defaults are no-ops)."""

    def log(self, level: str, message: str) -> None:
        return None

    def progress(
        self,
        file_name: str,
        current: int,
        total: int,
        status: str,
        overall_pct: Optional[float],
        detail: str,
    ) -> None:
        return None

    def file_status(
        self,
        filepath: str,
        status: str,
        detail: str = "",
        output_path: Optional[str] = None,
    ) -> None:
        return None

    def aborted(self, run_id: int, message: str) -> None:
        return None

    def done(self, run_id: int, stopped: bool, failed_files: int) -> None:
        return None


def format_eta(seconds: float) -> str:
    """Format seconds as ``mm:ss`` (or ``h:mm:ss`` when over an hour)."""
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _target_port(target) -> Optional[int]:
    """The port named by a local target's ``api_url``, if it has one."""
    try:
        return urlsplit(target.api_url).port
    except (AttributeError, TypeError, ValueError):
        return None


class TranslationRunner:
    """Runs a frozen :class:`RunSnapshot` through preflight and file translation."""

    def __init__(self, presenter: Optional[TranslationPresenter] = None):
        self._presenter = presenter or TranslationPresenter()
        self._stop_requested = False
        self._running = False
        self._translator: Optional[LocalLLMTranslator] = None
        self._current_file_idx = 0
        self._total_files = 1
        self._file_start_time = 0.0
        self.failed_files = 0

    @property
    def running(self) -> bool:
        return self._running

    @property
    def stopped(self) -> bool:
        return self._stop_requested

    def stop(self) -> None:
        self._stop_requested = True

    def start(self, snapshot: RunSnapshot, local_server=None) -> threading.Thread:
        self._stop_requested = False
        self._running = True
        thread = threading.Thread(
            target=self.run,
            args=(snapshot,),
            kwargs={"local_server": local_server},
            daemon=True,
        )
        thread.start()
        return thread

    def run(self, snapshot: RunSnapshot, local_server=None) -> None:
        """Execute preflight and translation for ``snapshot`` in the current thread."""
        self._running = True
        local = snapshot.config["target"].mode == "local"
        try:
            with local_server.lease("subtitle") if local_server and local else nullcontext():
                self._preflight_and_translate(snapshot, local_server)
        except Exception as error:
            self._presenter.log("ERROR", str(error))
            self._presenter.aborted(snapshot.run_id, str(error))
        finally:
            self._running = False

    def _local_plan(self, target, workers: int, local_server):
        """Probe the managed local server, waiting through a cold start.

        llama-server/model loading can outlast the UI's "started" state: the
        process is alive but not listening yet. A single probe would abort the
        run immediately, so a local managed server is polled until it answers
        (or the backend-specific budget runs out / the process exits). Without
        a managed controller, the probe runs once and the result stands.
        """
        if target.mode != "local" or local_server is None:
            return plan_for_target(target, workers)
        if not local_server.running:
            return plan_for_target(target, workers)

        # A running controller cannot be listening on a different port than
        # the one this run targets (the port spin is disabled while running,
        # but an old config may still disagree). Waiting for it would spin
        # until the backend timeout and then report a misleading failure.
        running_port = getattr(local_server, "port", None)
        target_port = _target_port(target)
        if (running_port is not None and target_port is not None
                and running_port != target_port):
            plan = plan_for_target(target, workers)
            if not plan.reachable:
                plan = replace(
                    plan,
                    note=(
                        f"LLM 伺服器正在連接埠 {running_port} 執行，但設定為 "
                        f"{target_port}；請停止後以新連接埠重新啟動。"
                    ),
                )
            return plan

        deadline = time.monotonic() + backend_ready_timeout(
            getattr(target, "backend", None))
        plan = plan_for_target(target, workers)
        while (not plan.reachable and plan.info.retryable
               and not self._stop_requested and local_server.running):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._presenter.log(
                "INFO",
                f"等待 {target.name} 模型載入（剩餘 {remaining:.0f} 秒）…",
            )
            time.sleep(min(READY_POLL_SECONDS, remaining))
            plan = plan_for_target(target, workers)
        return plan

    def _preflight_and_translate(self, snapshot: RunSnapshot,
                                 local_server=None) -> None:
        config = snapshot.config
        plan = self._local_plan(
            config["target"], config["max_workers"], local_server)
        if self._stop_requested:
            # The wait loop ends on Stop before the server answers; that is a
            # user cancellation, not a connection failure. Report it as such
            # so the UI does not show an "LLM not ready" error.
            self._presenter.log("WARNING", "Translation stopped by user")
            self._presenter.done(snapshot.run_id, True, 0)
            return
        if not plan.reachable:
            message = plan.note or "no response"
            self._presenter.log("ERROR", message)
            self._presenter.aborted(snapshot.run_id, message)
            return

        # Apply discovered capacity to a shallow copy so the snapshot itself
        # remains untouched for future re-runs.
        run_config = dict(config)
        run_config["max_workers"] = plan.workers
        run_config["context_size"] = plan.info.context_size
        if plan.note:
            self._presenter.log("WARNING", plan.note)

        translator = LocalLLMTranslator(run_config)
        self._translator = translator
        try:
            self._run_batch(translator, snapshot)
        finally:
            translator.close()
            if self._translator is translator:
                self._translator = None

    def _run_batch(self, translator: LocalLLMTranslator, snapshot: RunSnapshot) -> None:
        self.failed_files = 0
        total = max(1, len(snapshot.files))
        target_lang = snapshot.target_lang
        replace = snapshot.replace_original

        self._total_files = total
        self._file_start_time = time.time()

        for i, filepath in enumerate(snapshot.files):
            if self._stop_requested:
                self._presenter.log("WARNING", "Translation stopped by user")
                break

            self._current_file_idx = i
            self._file_start_time = time.time()
            self._presenter.file_status(filepath, "running", "翻譯中…")

            try:
                out_path = self.translate_file(
                    translator,
                    filepath,
                    target_lang,
                    replace_original=replace,
                )
                if self._stop_requested:
                    self._presenter.file_status(filepath, "pending", "已取消")
                    break
                self._presenter.file_status(
                    filepath, "done", f"已輸出：{out_path.name}", str(out_path)
                )
            except Exception as exc:
                if self._stop_requested:
                    self._presenter.log("WARNING", "Translation stopped by user")
                    self._presenter.file_status(filepath, "pending", "已取消")
                    break
                self.failed_files += 1
                self._presenter.log("ERROR", f"Failed: {Path(filepath).name} - {exc}")
                self._presenter.file_status(filepath, "failed", str(exc))
                if isinstance(exc, (FatalProviderError, ProviderUnavailableError)):
                    self._presenter.log(
                        "ERROR",
                        f"Provider failure; {total - i - 1} remaining file(s) not started.",
                    )
                    break

            pct = ((i + 1) / total) * 100.0
            self._presenter.progress(Path(filepath).name, 1, 1, "completed", pct, "")

        self._presenter.done(snapshot.run_id, self._stop_requested, self.failed_files)

    def translate_file(
        self,
        translator: LocalLLMTranslator,
        input_path: str,
        target_lang: str,
        output_path: Optional[str] = None,
        replace_original: bool = False,
    ) -> Path:
        """Translate a single SRT or TXT file and publish it through ``CommitGate``."""
        filepath = Path(input_path)
        ext = filepath.suffix.lower()

        if output_path is None:
            output_path = output_path_for(input_path, target_lang, replace_original)
        out_path = Path(output_path)

        self._presenter.log("INFO", f"Translating: {filepath.name}")
        self._emit_progress(filepath.name, 0, 1, "starting")

        def log_callback(level, message):
            self._presenter.log(level, message)

        commit_gate = CommitGate(lambda: self._stop_requested)

        if ext == ".srt":
            subtitles = parse_srt_from_file(str(filepath))
            total_lines = len(subtitles)
            if not subtitles:
                raise RuntimeError(
                    "no valid subtitle cues found"
                    if filepath.stat().st_size > 0
                    else "file is empty"
                )
            self._presenter.log(
                "INFO",
                f"Parsed {total_lines} subtitle lines, translating line by line...",
            )

            def file_progress(current, total, status):
                self._emit_progress(filepath.name, current, total, status)

            translated = translator.translate_srt(
                subtitles,
                target_lang,
                progress_callback=file_progress,
                log_callback=log_callback,
                cancel_callback=lambda: self._stop_requested,
            )
            if self._stop_requested:
                return out_path
            srt_content = generate_srt_from_list(translated)
            if not commit_gate.commit(lambda: atomic_write_text(str(out_path), srt_content)):
                self._presenter.log("WARNING", f"Cancelled before commit: {filepath.name}")
                return out_path
        elif ext == ".txt":
            text = read_text_auto(filepath)
            self._presenter.log("INFO", f"Text file, {len(text)} chars")
            if getattr(translator, "context_mode", "none") == "story":
                self._presenter.log("INFO", "全文理解翻譯只適用於 SRT；TXT 使用標準翻譯")
            translated = translator.translate_full_text(
                text,
                target_lang,
                cancel_check=lambda: self._stop_requested,
                log_callback=log_callback,
            )
            if not commit_gate.commit(lambda: atomic_write_text(str(out_path), translated)):
                self._presenter.log("WARNING", f"Cancelled before commit: {filepath.name}")
                return out_path
        else:
            raise RuntimeError(f"unsupported file type: {ext}")

        self._emit_progress(filepath.name, 1, 1, "completed")
        self._presenter.log("SUCCESS", f"Saved: {out_path}")
        return out_path

    def _emit_progress(self, file_name: str, current: int, total: int, status: str) -> None:
        if current < 0:
            self._presenter.progress(file_name, current, max(1, total), status, None, status)
            return

        total = max(1, total)
        is_analysis = bool(
            status and any(marker in status for marker in ("讀取全文", "分析第", "整理背景"))
        )
        file_frac = 0.0 if is_analysis else min(current, total) / total
        overall_pct = ((self._current_file_idx + file_frac) / max(1, self._total_files)) * 100.0

        elapsed = time.time() - (self._file_start_time or time.time())
        detail = f"{status}" if status else ""
        if current > 0 and elapsed > 0 and not is_analysis:
            rate = current / elapsed
            remaining = (total - current) / rate if rate > 0 else 0.0
            detail = f"{rate:.1f} lines/s · ETA {format_eta(remaining)}"

        self._presenter.progress(file_name, current, total, status, overall_pct, detail)
