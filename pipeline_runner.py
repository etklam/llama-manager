"""PipelineRunner - Orchestrates Whisper speech-to-text followed by subtitle translation."""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional

from asr_target import (
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    current_asr_backend,
    resolve_asr_api_config,
    urls_target_same_endpoint,
    validate_asr_api_config,
)
from whisper_transcription import (
    TranscriptionRequest,
    WhisperTranscriber,
)
from transcription_runner import TranscriptionPresenter, TranscriptionRunner
from translation.local_llm_translator import LocalLLMTranslator
from translation.transport import FatalProviderError, ProviderUnavailableError
from server_backend import backend_ready_timeout
from translation.preflight import PreflightPlan, plan_for_target, run_preflight
from utils.atomic_io import CommitGate, atomic_write_text
from utils.srt_parser import (
    parse_srt_from_file, generate_srt_from_list, output_path_for, read_text_auto,
)
from config_manager import ConfigManager

from constants import SUPPORTED_MEDIA
from config_helpers import build_translation_config
from llm_target import LLMTarget, resolve_llm_target
from whisper_policy import chunking_enabled

SERVER_READY_TIMEOUT_SECONDS = 120.0
SERVER_READY_POLL_SECONDS = 1.0


class _PipelinePresenter(TranscriptionPresenter):
    """Routes the run loop's presentation to the pipeline's text channels."""

    def __init__(self, on_log: Callable[[str], None],
                 on_progress: Callable[[str], None]):
        self._on_log = on_log
        self._on_progress = on_progress

    def log(self, level, message):
        # Errors also take over the status line so a failed file is visible
        # at a glance, matching the pipeline's own Error: lines.
        if level == "ERROR":
            self._on_progress(f"Error: {message}")
        self._on_log(message)

    def status(self, message):
        self._on_progress(message)


class PipelineRunner:
    """
    Orchestrates the Whisper -> Translate pipeline.

    This module is pure logic (no tkinter dependency). It processes a list of
    files sequentially:
      - For media files (audio/video): runs Whisper to produce an SRT, then
        translates it.
      - For SRT/TXT files: translates directly.

    The runner calls back to the owner for logging, progress updates, and
    completion notification.
    """

    def __init__(
        self,
        config_manager: ConfigManager,
        get_port: Callable[[], int],
        get_current_model: Callable[[], str],
        resolve_whisper_model_path: Callable[[str, str], str],
        get_whisper_models: Callable[[], List[Dict]],
        on_log: Callable[[str], None],
        on_progress: Callable[[str], None],
        on_done: Callable[[bool], None],
        on_file_completed: Optional[Callable[[str], None]] = None,
        transcriber: Optional[WhisperTranscriber] = None,
    ):
        self._config_manager = config_manager
        self._get_port = get_port
        self._get_current_model = get_current_model
        self._resolve_whisper_model_path = resolve_whisper_model_path
        self._get_whisper_models = get_whisper_models
        self._on_log = on_log
        self._on_progress = on_progress
        self._on_done = on_done
        self._on_file_completed = on_file_completed or (lambda filepath: None)
        self.failed_files = 0
        self.startup_error = None
        self._stop_event = threading.Event()
        self._transcriber = transcriber or WhisperTranscriber()

        # The whisper step goes through the shared transcription run loop,
        # which owns the stop flag and cancellation token for its part of the
        # run; this class keeps its own flag for the pipeline loop itself.
        self._whisper_runner = TranscriptionRunner(
            self._transcriber,
            _PipelinePresenter(self._on_log, self._on_progress),
        )

        self._running = False
        self._stop_requested = False

        # Translator reused across files in a batch. Rebuilding it per file also
        # rebuilt the OpenAI client and its connection pool, so every file paid
        # a fresh TCP + HTTP handshake for work that targets the same local
        # server. Keyed on the config so a settings change still takes effect.
        self._translator: Optional[LocalLLMTranslator] = None
        self._translator_config: Optional[Dict] = None

        # The preflight plan for this run, set once in run() and used to size
        # the worker pool per file. None means "not preflighted yet", which
        # leaves the configured worker count untouched.
        self._preflight_plan: Optional[PreflightPlan] = None
        self._context_mode_snapshot = 'none'
        self._translation_config_snapshot: Optional[Dict] = None
        self._target_snapshot: Optional[LLMTarget] = None
        self._asr_backend_snapshot = BACKEND_WHISPER_CLI
        self._asr_api_snapshot: Optional[AsrApiConfig] = None

    @property
    def running(self) -> bool:
        return self._running

    def stop(self) -> None:
        self._stop_requested = True
        self._stop_event.set()
        self._whisper_runner.stop()

    def _wait_for_server(self, target, requested_workers):
        """Wait for cold-start transport/503 failures without blocking the UI."""
        backend = getattr(target, 'backend', None)
        deadline = time.monotonic() + backend_ready_timeout(backend)
        while not self._stop_requested:
            # A process that exited (e.g. inferzero rejected the GGUF) will
            # never answer; fail now instead of waiting out the whole budget.
            server = getattr(self, 'local_server', None)
            if server is not None and not getattr(server, 'running', True):
                return run_preflight(target.api_url, requested_workers,
                                     backend=backend)
            plan = run_preflight(target.api_url, requested_workers,
                                 backend=backend)
            if plan.reachable or not plan.info.retryable:
                return plan
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return plan
            self._on_progress(
                f"Waiting for {target.name} to be ready "
                f"({remaining:.0f}s remaining)...")
            if self._stop_event.wait(min(SERVER_READY_POLL_SECONDS, remaining)):
                break
        return None

    def _wait_for_ready(self, target, requested_workers):
        """Preflight the backend the target names, waiting only when waiting helps.

        A local server may still be loading a model, so retrying the probe pays
        off; a remote API has no cold start to wait through, so its plan (a
        configuration check) is returned immediately.
        """
        if target.mode != 'local':
            return plan_for_target(target, requested_workers)
        return self._wait_for_server(target, requested_workers)

    def run(
        self,
        files: List[str],
        target_lang: str,
        language: str,
        replace_original: bool,
        whisper_cli_path: Path,
        whisper_model_name: str,
        whisper_model_dir: str,
        context_mode: Optional[str] = None,
        asr_backend: Optional[str] = None,
        asr_api: Optional[AsrApiConfig] = None,
    ) -> None:
        """
        Process files sequentially in the calling thread.

        For each file:
          - .srt / .txt: translate directly.
          - media extensions: run Whisper / Qwen3-ASR, then translate the resulting SRT.

        Calls on_done(stopped: bool) when finished.
        """
        self._running = True
        self.failed_files = 0
        self.startup_error = None
        self._preflight_plan = None
        self._context_mode_snapshot = (
            context_mode if context_mode in ('none', 'story')
            else self._config_manager.get('ui.context_mode', 'none')
        )
        # A stop requested before run() is honored by the run loop: its first
        # transcribe_file creates a fresh token and cancels it immediately.

        lease = None
        try:
            effective_asr_backend = (
                asr_backend
                if asr_backend in (BACKEND_WHISPER_CLI, BACKEND_QWEN3_ASR_API)
                else current_asr_backend(self._config_manager)
            )
            has_media = any(
                Path(filepath).suffix.lower() in SUPPORTED_MEDIA
                for filepath in files
            )
            self._asr_backend_snapshot = effective_asr_backend
            self._asr_api_snapshot = None
            model_path = ""
            if effective_asr_backend == BACKEND_QWEN3_ASR_API:
                if has_media:
                    effective_asr_api = asr_api or resolve_asr_api_config(
                        self._config_manager
                    )
                    api_err = validate_asr_api_config(effective_asr_api)
                    if api_err:
                        self.startup_error = api_err
                        self._on_progress(f"Error: {api_err}")
                        return
                    self._asr_api_snapshot = effective_asr_api
            else:
                model_path = self._resolve_whisper_model_path(
                    whisper_model_dir, whisper_model_name
                )
            # Preflight once per run, before any transcription. The caller
            # checks that the server process is up (local mode), but a process
            # that is still loading a model answers nothing: without this, the
            # failure only surfaces after Whisper has finished, as a retry
            # storm during translation. The resolved target decides which
            # preflight runs — the /props probe and its slot count for a local
            # llama-server, a configuration check for a remote profile.
            target = getattr(self, 'run_target', None) or resolve_llm_target(
                self._config_manager, self._get_port, self._get_current_model
            )
            if (
                effective_asr_backend == BACKEND_QWEN3_ASR_API
                and has_media
                and self._asr_api_snapshot is not None
                and target.mode == 'local'
                and urls_target_same_endpoint(
                    self._asr_api_snapshot.base_url, target.api_url
                )
            ):
                conflict_msg = (
                    "Qwen3-ASR API 與本地翻譯 llama-server 指向同一個本機連接埠 "
                    f"({target.api_url})；請為 ASR 伺服器改用不同連接埠或切換翻譯後端。"
                )
                self.startup_error = conflict_msg
                self._on_progress(f"Error: {conflict_msg}")
                return
            server = getattr(self, 'local_server', None)
            if server is not None and target.mode == 'local':
                candidate = server.lease('pipeline')
                candidate.__enter__()
                lease = candidate
            requested_workers = target.max_workers
            plan = self._wait_for_ready(target, requested_workers)
            if plan is None or self._stop_requested:
                return
            if not plan.reachable:
                message = plan.note or "no response"
                self.startup_error = message
                # PipelineCard publishes progress messages to its log, so sending
                # this failure through both callbacks would duplicate the line.
                self._on_progress(f"Error: {message}")
                return
            self._preflight_plan = plan
            self._target_snapshot = target
            self._translation_config_snapshot = dict(getattr(self, 'run_config', None) or build_translation_config(
                self._config_manager, target
            ))
            self._translation_config_snapshot['max_workers'] = plan.workers
            self._translation_config_snapshot['context_size'] = plan.info.context_size
            self._translation_config_snapshot['context_mode'] = self._context_mode_snapshot
            # The plan formats its note once; log it here once, not per file.
            if plan.note:
                self._on_log(plan.note)

            for i, filepath in enumerate(files):
                if self._stop_requested:
                    break
                try:
                    ext = Path(filepath).suffix.lower()
                    if ext in ('.srt', '.txt'):
                        self._on_progress(
                            f"[{i+1}/{len(files)}] Translating: {Path(filepath).name}"
                        )
                        if self._translate_file(
                            filepath, target_lang, replace_original
                        ):
                            self._on_file_completed(filepath)
                    elif ext in SUPPORTED_MEDIA:
                        prefix = (
                            "Qwen3-ASR"
                            if effective_asr_backend == BACKEND_QWEN3_ASR_API
                            else "Whisper"
                        )
                        self._on_progress(
                            f"[{i+1}/{len(files)}] {prefix}: {Path(filepath).name}"
                        )
                        srt_path = self._run_whisper(
                            filepath, whisper_cli_path, model_path, language
                        )
                        if srt_path is not None and not self._stop_requested:
                            self._on_progress(
                                f"[{i+1}/{len(files)}] Translating: {Path(srt_path).name}"
                            )
                            if self._translate_file(
                                str(srt_path), target_lang, replace_original
                            ):
                                self._on_file_completed(filepath)
                        elif self._stop_requested:
                            break
                        else:
                            self.failed_files += 1
                    else:
                        raise RuntimeError(
                            f"unsupported file type: {ext or '(none)'}")
                except Exception as e:
                    if self._stop_requested:
                        break
                    self.failed_files += 1
                    self._on_progress(f"Error: {Path(filepath).name} - {e}")
                    self._on_log(f"Error: {Path(filepath).name} - {e}")
                    if isinstance(e, (FatalProviderError, ProviderUnavailableError)):
                        self._on_log(
                            'Provider failure; remaining files were not started.')
                        break
        except Exception as error:
            self.startup_error = f"{type(error).__name__}: {error}"
            self._on_progress(f"Error: {self.startup_error}")
        finally:
            if lease is not None:
                lease.__exit__(None, None, None)
            stopped = self._stop_requested
            self._whisper_runner.reset()
            self._running = False
            # Run-owned HTTP client: connections were reused across the
            # run's files and are released deterministically here. The next
            # run builds a fresh translator from its own snapshot.
            if self._translator is not None:
                self._translator.close()
                self._translator = None
                self._translator_config = None
            self._on_done(stopped=stopped)
            self._stop_requested = False
            self._stop_event.clear()

    # ------------------------------------------------------------------
    # Whisper step
    # ------------------------------------------------------------------

    def _run_whisper(
        self,
        filepath: str,
        cli_path: Path,
        model_path: str,
        language: str,
    ) -> Optional[Path]:
        """Run the whisper step for one media file through the shared loop.

        Event routing, outcome handling, and cancellation all live in the
        TranscriptionRunner; this returns the Committed SRT path, or None
        when the file failed or the run was cancelled.
        """
        return self._whisper_runner.transcribe_file(
            filepath,
            lambda f: self._build_whisper_request(
                f, cli_path, model_path, language),
        ).srt_path

    def _build_whisper_request(
        self,
        filepath: str,
        cli_path: Path,
        model_path: str,
        language: str,
    ) -> TranscriptionRequest:
        if self._asr_backend_snapshot == BACKEND_QWEN3_ASR_API:
            return TranscriptionRequest(
                source=Path(filepath),
                language=language,
                backend=BACKEND_QWEN3_ASR_API,
                asr_api=self._asr_api_snapshot,
            )
        threads = self._config_manager.get("whisper.threads", 8)
        chunk_enabled = chunking_enabled(self._config_manager)
        return TranscriptionRequest(
            source=Path(filepath),
            cli_path=Path(cli_path),
            model_path=Path(model_path),
            language=language,
            threads=threads,
            chunk_long_audio=chunk_enabled,
            backend=BACKEND_WHISPER_CLI,
        )

    # ------------------------------------------------------------------
    # Translation step
    # ------------------------------------------------------------------

    def _get_translator(self, config: Dict) -> LocalLLMTranslator:
        """Return a translator for `config`, reusing the previous one if it fits.

        A fresh LocalLLMTranslator per file means a fresh OpenAI client and HTTP
        connection pool per file. Holding one instance avoids that repeated
        setup and lets the SDK reuse warm connections. It does not guarantee
        llama-server slot affinity: slot selection and prompt-cache reuse remain
        server scheduling decisions.

        A run snapshots translation settings after preflight, so all files use
        the same mode, model, capacity, and worker plan. A later run may carry a
        different snapshot; reuse only occurs when every construction value is
        unchanged.
        """
        if self._translator is None or config != self._translator_config:
            self._translator = LocalLLMTranslator(config)
            self._translator_config = dict(config)
        return self._translator

    def _translate_file(
        self,
        srt_path: str,
        target_lang: str,
        replace_original: bool,
    ) -> bool:
        """Translate one subtitle file, routing by format, not through SRT."""
        snapshot = getattr(self, '_translation_config_snapshot', None)
        target = getattr(self, '_target_snapshot', None)
        config = dict(snapshot) if snapshot is not None else build_translation_config(
            self._config_manager,
            target or resolve_llm_target(
                self._config_manager, self._get_port, self._get_current_model
            ),
        )

        if not config.get('model'):
            if target is not None and target.mode != 'local':
                raise RuntimeError(
                    "No model configured - set one in the selected LLM backend")
            raise RuntimeError("No model loaded - select a model on the Server tab")

        # Align workers with the plan's decision. Workers past the server's slot
        # count only queue, so the extra concurrency buys nothing while the log
        # reports it as parallel work.
        if self._preflight_plan is not None:
            config['max_workers'] = self._preflight_plan.workers
            config['context_size'] = self._preflight_plan.info.context_size
        config['context_mode'] = getattr(
            self, '_context_mode_snapshot', config.get('context_mode', 'none')
        )

        source = Path(srt_path)
        out_path = output_path_for(srt_path, target_lang, replace_original)
        # The commit boundary: a Stop landing between the last response and
        # the write suppresses publication instead of racing it.
        commit_gate = CommitGate(lambda: getattr(self, '_stop_requested', False))
        translator = self._get_translator(config)

        if source.suffix.lower() == '.txt':
            # TXT is full-text translation: one request with its own budget
            # and completeness rules. It never routes through SRT parsing,
            # generation, or per-cue recovery.
            if config['context_mode'] == 'story':
                self._on_progress("全文理解翻譯只適用於 SRT；TXT 使用標準翻譯")
            text = read_text_auto(source)
            self._on_progress(f"Translating text file ({len(text)} chars): {source.name}")
            translated = translator.translate_full_text(
                text, target_lang,
                cancel_check=lambda: getattr(self, '_stop_requested', False),
                log_callback=lambda lv, m: self._on_log(f"  [{lv}] {m}"),
            )
            if not commit_gate.commit(
                    lambda: atomic_write_text(out_path, translated)):
                self._on_progress(f"Cancelled before commit: {source.name}")
                return False
            self._on_progress(f"Saved: {Path(out_path).name}")
            return True

        subtitles = parse_srt_from_file(srt_path)
        if not subtitles:
            # An empty file is a skip; a non-empty file with zero valid cues
            # is corrupt input and must fail loudly — an empty "success"
            # would destroy the original under Replace original.
            if source.stat().st_size > 0:
                raise RuntimeError(
                    f"no valid subtitle cues found in {source.name}")
            self._on_progress(f"Empty SRT, skipping: {source.name}")
            return False

        self._on_progress(f"Translating {len(subtitles)} lines: {source.name}")

        translated = translator.translate_srt(
            subtitles, target_lang,
            progress_callback=lambda c, t, s: self._on_progress(
                (f"Translating {source.name}: {c}/{t} {s}"
                 if c >= 0 else f"{source.name}: {s}")
            ),
            log_callback=lambda lv, m: self._on_log(f"  [{lv}] {m}"),
            cancel_callback=lambda: getattr(self, '_stop_requested', False),
        )

        if getattr(self, '_stop_requested', False):
            return False

        srt_content = generate_srt_from_list(translated)
        if not commit_gate.commit(
                lambda: atomic_write_text(out_path, srt_content)):
            self._on_progress(f"Cancelled before commit: {source.name}")
            return False
        self._on_progress(f"Saved: {Path(out_path).name}")
        return True
