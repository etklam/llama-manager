"""Whisper / ASR Transcription Page — local media + URL audio to SRT/TXT."""
from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app_paths import user_data_dir
from asr_target import (
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    current_asr_backend,
    resolve_asr_api_config,
    validate_asr_api_config,
)
from audio_download import parse_urls
from base_registry import BaseModelRegistry
from constants import SUPPORTED_MEDIA, WHISPER_LANGUAGES
from file_listbox import scan_directory
from server_backend import current_asr_local_backend, display_name
from transcription_runner import TranscriptionBatchReport, TranscriptionPresenter, TranscriptionRunner
from ui_helpers import CHANNEL_WHISPER, LogMixin, extract_combo_code, populate_language_combo, run_bus
from ui_qt.widgets import (
    CardFrame,
    FileQueueWidget,
    InlineBanner,
    SegmentedControl,
    StatusLine,
    StickyFooterBar,
    role_label,
)
from whisper_policy import (
    chunking_enabled,
    chunking_label,
    set_chunking_enabled,
    set_skip_existing_enabled,
    skip_existing_enabled,
)
from whisper_transcription import TranscriptionRequest, WhisperTranscriber


class _QtWhisperSignals(QObject):
    log_sig = Signal(str, str)
    status_sig = Signal(str)
    progress_sig = Signal(float)
    srt_sig = Signal(str, str)
    audio_sig = Signal(str)
    finished_sig = Signal(bool)


class _QtWhisperPresenter(TranscriptionPresenter):
    """Marshals background TranscriptionRunner events onto the Qt main thread."""

    def __init__(self, signals: _QtWhisperSignals):
        self._sig = signals

    def log(self, level: str, message: str) -> None:
        self._sig.log_sig.emit(level, message)

    def status(self, message: str) -> None:
        self._sig.status_sig.emit(message)

    def progress(self, percent: float) -> None:
        self._sig.progress_sig.emit(float(percent))

    def srt_generated(self, filepath: str, srt_path: Path) -> None:
        self._sig.srt_sig.emit(filepath, str(srt_path))

    def audio_downloaded(self, path: Path) -> None:
        self._sig.audio_sig.emit(str(path))

    def finished(self, stopped: bool) -> None:
        self._sig.finished_sig.emit(stopped)


class WhisperPage(LogMixin, QWidget):
    """Single-stage speech-to-SRT surface with unified bottom action bar."""

    log_channel = CHANNEL_WHISPER
    navigate_home = Signal()
    navigate_asr_settings = Signal()
    srt_generated = Signal(str)

    def __init__(
        self,
        config_manager,
        get_whisper_models: Callable[[], list],
        scan_whisper_models: Callable[[], list],
        transcriber: Optional[WhisperTranscriber] = None,
        asr_running_cb: Optional[Callable[[], bool]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config_manager
        self._get_whisper_models = get_whisper_models
        self._scan_whisper_models = scan_whisper_models
        self._asr_running_cb = asr_running_cb or (lambda: False)
        self._busy = False
        self._loading = False
        self._last_status = "轉錄中"
        self._last_percent: Optional[float] = None

        self._signals = _QtWhisperSignals(self)
        self._signals.log_sig.connect(self._log)
        self._signals.status_sig.connect(self._on_worker_status)
        self._signals.progress_sig.connect(self._on_worker_progress)
        self._signals.srt_sig.connect(self._on_worker_srt)
        self._signals.audio_sig.connect(self._on_worker_audio)
        self._signals.finished_sig.connect(self._on_worker_finished)

        self._runner = TranscriptionRunner(
            transcriber or WhisperTranscriber(),
            _QtWhisperPresenter(self._signals),
        )

        self._build_ui()
        self._load_settings()
        self.refresh_state()

    @property
    def busy(self) -> bool:
        return self._busy

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        body = QWidget(self)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 20, 24, 14)
        bl.setSpacing(12)

        hdr = QHBoxLayout()
        hdr_text = QVBoxLayout()
        hdr_text.setSpacing(2)
        hdr_text.addWidget(role_label("語音轉錄", "display"))
        hdr_text.addWidget(
            role_label(
                "本機影音或影片網址 → SRT 字幕與逐字稿；完成的字幕會自動加入翻譯佇列。",
                "muted",
            )
        )
        hdr.addLayout(hdr_text, 1)

        self._input_mode_seg = SegmentedControl(
            (("local", "本機影音／資料夾"), ("url", "影片網址 URL (yt-dlp)")),
            initial="local",
            parent=body,
        )
        self._input_mode_seg.value_changed.connect(self._on_input_mode_changed)
        hdr.addWidget(self._input_mode_seg)
        bl.addLayout(hdr)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # Left pane (62%): Stack between Local Queue & URL Text
        self._left_stack = QStackedWidget(body)

        self.queue = FileQueueWidget(
            SUPPORTED_MEDIA,
            filetypes_label="影音檔",
            filetypes_exts=[
                ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac",
                ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".webm", ".ts",
            ],
            allow_directory=True,
            empty_hint="拖放影音檔或整個資料夾（含子目錄）到這裡",
            on_directory_picked=self._add_directory_filtered,
            parent=self._left_stack,
        )
        self._skip_exist_check = QCheckBox("略過已有 SRT 的檔案", self.queue)
        self._skip_exist_check.toggled.connect(self._save_settings)
        self.queue.extra_toolbar_layout.addWidget(self._skip_exist_check)
        self._left_stack.addWidget(self.queue)

        url_card = CardFrame(
            "網址音訊 → 逐字稿（yt-dlp）",
            "每行貼入一個影片網址，僅下載純音訊流；完成後保留音訊、UTF-8 .txt 與 .srt。",
        )
        self._url_edit = QPlainTextEdit(url_card)
        self._url_edit.setProperty("mono", True)
        self._url_edit.setPlaceholderText("https://www.youtube.com/watch?v=...\n每行一個網址（不支援播放清單與直播）")
        url_card.body_layout.addWidget(self._url_edit, 1)

        out_row = QHBoxLayout()
        out_row.addWidget(role_label("輸出資料夾", "muted"))
        self._download_dir_edit = QLineEdit(url_card)
        self._download_dir_edit.setProperty("mono", True)
        self._download_dir_edit.editingFinished.connect(self._save_settings)
        out_row.addWidget(self._download_dir_edit, 1)
        out_browse = QPushButton("瀏覽…", url_card)
        out_browse.setProperty("variant", "ghost")
        out_browse.clicked.connect(self._browse_download_dir)
        out_row.addWidget(out_browse)
        url_card.body_layout.addLayout(out_row)

        url_card.body_layout.addWidget(
            role_label("YouTube 需系統 PATH 已安裝 Deno 或 Node.js；不支援播放清單及直播。", "micro", True)
        )
        self._left_stack.addWidget(url_card)

        cols.addWidget(self._left_stack, 3)

        # Right pane (38%): ASR readiness + options
        right = QVBoxLayout()
        right.setSpacing(12)

        asr_card = CardFrame("ASR 引擎狀態")
        self._asr_status = StatusLine("檢查中", "idle")
        asr_card.body_layout.addWidget(self._asr_status)
        self._asr_detail_lbl = role_label("", "mono_muted", True)
        asr_card.body_layout.addWidget(self._asr_detail_lbl)
        self._asr_banner = InlineBanner("warn", "", "前往主頁")
        self._asr_banner.action_clicked.connect(self.navigate_home.emit)
        self._asr_banner.setVisible(False)
        asr_card.body_layout.addWidget(self._asr_banner)

        links_row = QHBoxLayout()
        home_link = QPushButton("切換引擎（主頁）", asr_card)
        home_link.setProperty("variant", "link")
        home_link.clicked.connect(self.navigate_home.emit)
        links_row.addWidget(home_link)
        cfg_link = QPushButton("進階 ASR 設定 →", asr_card)
        cfg_link.setProperty("variant", "link")
        cfg_link.clicked.connect(self.navigate_asr_settings.emit)
        links_row.addWidget(cfg_link)
        links_row.addStretch(1)
        asr_card.body_layout.addLayout(links_row)
        right.addWidget(asr_card)

        opt_card = CardFrame("轉錄選項")
        ol = opt_card.body_layout

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(role_label("輸出格式", "muted"))
        self._output_seg = SegmentedControl(
            (
                ("srt", "SRT（需時間軸）"),
                ("txt", "TXT（逐字稿）"),
            ),
            initial=str(self._config.get("whisper.output_format", "srt") or "srt")
            if self._config else "srt",
            parent=opt_card,
        )
        self._output_seg.value_changed.connect(self._on_output_format_changed)
        fmt_row.addWidget(self._output_seg, 1)
        ol.addLayout(fmt_row)
        self._output_engine_lbl = role_label("", "micro", True)
        ol.addWidget(self._output_engine_lbl)

        lang_row = QHBoxLayout()
        lang_row.addWidget(role_label("來源語言", "muted"))
        self._lang_combo = QComboBox(opt_card)
        self._lang_combo.currentIndexChanged.connect(self._save_settings)
        lang_row.addWidget(self._lang_combo, 1)
        ol.addLayout(lang_row)

        self._cli_opts_box = QWidget(opt_card)
        cl = QVBoxLayout(self._cli_opts_box)
        cl.setContentsMargins(0, 4, 0, 0)
        cl.setSpacing(6)
        w_row = QHBoxLayout()
        w_row.addWidget(role_label("Whisper 模型", "muted"))
        self._model_combo = QComboBox(self._cli_opts_box)
        self._model_combo.currentIndexChanged.connect(self._save_settings)
        w_row.addWidget(self._model_combo, 1)
        w_scan = QPushButton("重掃", self._cli_opts_box)
        w_scan.setProperty("variant", "ghost")
        w_scan.clicked.connect(self._rescan_models)
        w_row.addWidget(w_scan)
        cl.addLayout(w_row)

        self._chunk_check = QCheckBox(chunking_label(), self._cli_opts_box)
        self._chunk_check.toggled.connect(self._save_settings)
        cl.addWidget(self._chunk_check)
        cl.addWidget(role_label("長音訊（約兩小時以上）分段轉錄可避免 context 崩壞重複。", "micro", True))
        ol.addWidget(self._cli_opts_box)

        self._api_opts_info = role_label("", "micro", True)
        ol.addWidget(self._api_opts_info)
        right.addWidget(opt_card)
        right.addStretch(1)

        cols.addLayout(right, 2)
        bl.addLayout(cols, 1)
        root.addWidget(body, 1)

        self.footer = StickyFooterBar(
            "開始轉錄",
            self._start_active_mode,
            on_stop=self.stop,
            parent=self,
        )
        root.addWidget(self.footer)

    # ------------------------------------------------------------ settings
    def _load_settings(self) -> None:
        cm = self._config
        if not cm:
            return
        self._loading = True
        try:
            saved_lang = cm.get("whisper.language", "auto")
            populate_language_combo(self._lang_combo, WHISPER_LANGUAGES, saved_lang)
            self._chunk_check.setChecked(chunking_enabled(cm))
            self._skip_exist_check.setChecked(skip_existing_enabled(cm))
            fmt = str(cm.get("whisper.output_format", "srt") or "srt")
            self._output_seg.set_value(fmt if fmt in ("srt", "txt") else "srt")
            self._download_dir_edit.setText(
                cm.get("whisper.download_dir", "") or str(user_data_dir() / "downloads")
            )
            self._populate_models()
        finally:
            self._loading = False

    def _save_settings(self) -> None:
        cm = self._config
        if not cm or self._loading:
            return
        cm.set("whisper.last_model", self._model_combo.currentText())
        cm.set("whisper.language", extract_combo_code(self._lang_combo.currentText()))
        cm.set("whisper.download_dir", self._download_dir_edit.text().strip())
        cm.set("whisper.output_format", self._output_seg.value())
        set_chunking_enabled(cm, bool(self._chunk_check.isChecked()))
        set_skip_existing_enabled(cm, bool(self._skip_exist_check.isChecked()))

    def _output_format(self) -> str:
        return self._output_seg.value() if hasattr(self, "_output_seg") else "srt"

    def _uses_api(self) -> bool:
        """TXT may use Qwen3-ASR; SRT always needs whisper.cpp's timings."""
        if self._output_format() != "txt" or self._config is None:
            return False
        return current_asr_backend(self._config) == BACKEND_QWEN3_ASR_API

    def _on_output_format_changed(self, _value: str) -> None:
        if self._loading:
            return
        self._save_settings()
        self.refresh_state()

    def _populate_models(self) -> None:
        models = self._get_whisper_models()
        names = [m.get("name", str(m)) for m in models]
        last = self._config.get("whisper.last_model", "") if self._config else ""
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        self._model_combo.addItems(names)
        if last and last in names:
            self._model_combo.setCurrentText(last)
        elif names:
            self._model_combo.setCurrentIndex(0)
        self._model_combo.blockSignals(False)

    def _rescan_models(self) -> None:
        models = self._scan_whisper_models()
        self._populate_models()
        self._log("INFO", f"已掃描 {len(models)} 個 Whisper 模型")

    def on_surface_shown(self) -> None:
        self._loading = True
        try:
            self._populate_models()
            if self._config:
                self._chunk_check.setChecked(chunking_enabled(self._config))
        finally:
            self._loading = False
        self.refresh_state()

    def refresh_state(self) -> None:
        is_api = self._uses_api()
        self._cli_opts_box.setVisible(not is_api)
        self._api_opts_info.setVisible(is_api)
        if self._output_format() == "srt":
            self._output_engine_lbl.setText(
                "SRT 一律使用 whisper.cpp，以取得準確時間軸。")
        elif is_api:
            self._output_engine_lbl.setText(
                "TXT 使用 Qwen3-ASR API（"
                + display_name(current_asr_local_backend(self._config))
                + "）。")
        else:
            self._output_engine_lbl.setText(
                "TXT 目前使用 whisper.cpp；若要改用 inferzero，請到"
                "「引擎與設定 → ASR」切換為 Qwen3-ASR API。")

        if is_api:
            cfg = resolve_asr_api_config(self._config)
            asr_mode = self._config.get("asr_server.mode", "local_server")
            if asr_mode == "local_server":
                if self._asr_running_cb():
                    self._asr_status.set("ok", f"本地 ASR 已啟動 · {cfg.model}")
                    self._asr_banner.setVisible(False)
                else:
                    self._asr_status.set("warn", "本地 ASR 伺服器尚未啟動")
                    self._asr_banner.set_message("warn", "請先在工作站主頁啟動本地 ASR 伺服器。", "前往主頁")
                    self._asr_banner.setVisible(True)
            else:
                self._asr_status.set("ok", f"外部 ASR API · {cfg.model}")
                self._asr_banner.setVisible(False)
            self._asr_detail_lbl.setText(f"{cfg.base_url} · 時間軸: {cfg.timestamp_mode}")
            self._api_opts_info.setText(
                f"分段上限 {cfg.chunk_seconds}s · 靜音門檻 {cfg.silence_noise_db:g} dB · 上傳 {cfg.upload_format.upper()}"
            )
        else:
            cli_path = self._config.get("whisper.cli_path", "")
            threads = self._config.get("whisper.threads", 8)
            model = self._model_combo.currentText()
            if cli_path and model:
                self._asr_status.set("ok", f"whisper.cpp · {model}")
                self._asr_banner.setVisible(False)
            else:
                self._asr_status.set("warn", "尚未完成 whisper-cli 或模型設定")
                self._asr_banner.set_message("warn", "請設定 whisper-cli 路徑並選擇 GGML 模型。", "設定 ASR")
                self._asr_banner.setVisible(True)
            self._asr_detail_lbl.setText(f"執行緒 {threads} · CLI: {cli_path or '(未設定)'}")

    def _on_input_mode_changed(self, mode: str) -> None:
        self._left_stack.setCurrentIndex(0 if mode == "local" else 1)
        if not self._busy:
            self.footer.primary_btn.setText("開始轉錄" if mode == "local" else "下載音訊並轉錄")

    def _browse_download_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "選擇音訊及逐字稿輸出資料夾", self._download_dir_edit.text()
        )
        if path:
            self._download_dir_edit.setText(path)
            self._save_settings()

    def _add_directory_filtered(self, directory: str) -> None:
        files = scan_directory(directory, SUPPORTED_MEDIA)
        skipped = 0
        if self._skip_exist_check.isChecked():
            suffix = ".txt" if self._output_format() == "txt" else ".srt"
            kept = []
            for f in files:
                if Path(f).with_suffix(suffix).exists():
                    skipped += 1
                else:
                    kept.append(f)
            files = kept
        added = self.queue.add_many(files)
        self._log("INFO", f"從 {directory} 加入 {added} 個影音檔")
        if skipped:
            self._log("INFO", f"已略過 {skipped} 個已有 SRT 的檔案")

    def add_files(self, paths: List[str]) -> int:
        self._input_mode_seg.set_value("local", emit=True)
        return self.queue.add_many(paths)

    # ------------------------------------------------------------ execution
    def _start_active_mode(self) -> None:
        if self._input_mode_seg.value() == "url":
            self._start_url_transcription()
        else:
            self._start_local_transcription()

    def _transcribable_files(self) -> List[str]:
        files = self.queue.files
        if not self._skip_exist_check.isChecked():
            return files
        suffix = ".txt" if self._output_format() == "txt" else ".srt"
        return [f for f in files if not Path(f).with_suffix(suffix).exists()]

    def _start_local_transcription(self) -> None:
        if self._busy or self._runner.running:
            return
        files = self.queue.files
        if not files:
            QMessageBox.warning(self, "沒有檔案", "請先選擇要轉錄的影音檔。")
            return
        if not self._validate_backend_ready():
            return
        run_files = self._transcribable_files()
        if self._skip_exist_check.isChecked() and not run_files:
            QMessageBox.information(self, "全部已有字幕", "所選檔案都已有對應的 SRT，無須重轉。")
            return

        self._save_settings()
        template = self._build_request(run_files[0])
        for fp in run_files:
            self.queue.set_item_status(fp, "pending", "排隊中")
        self._begin_run(f"轉錄 {len(run_files)} 個檔案")

        threading.Thread(
            target=self._runner.run_files,
            args=(run_files, lambda path: replace(template, source=Path(path))),
            daemon=True,
        ).start()

    def _start_url_transcription(self) -> None:
        if self._busy or self._runner.running:
            return
        try:
            urls = parse_urls(self._url_edit.toPlainText())
            if not urls:
                raise ValueError("請先輸入影片網址，每行一個。")
            directory = self._download_dir_edit.text().strip()
            if not directory:
                raise ValueError("請選擇音訊及逐字稿輸出資料夾。")

            if not self._validate_backend_ready():
                return

            self._save_settings()
            template = self._build_request("download.wav")
            if not self._uses_api():
                cli_missing = (
                    template.cli_path.parent != Path(".")
                    and not template.cli_path.is_file()
                )
                if cli_missing or not template.model_path.is_file():
                    raise ValueError("找不到 whisper-cli 或轉錄模型，請檢查設定路徑。")

            output_dir = Path(directory).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "無法開始網址轉錄", str(exc))
            return

        skip_existing = bool(self._skip_exist_check.isChecked())
        self._begin_run(f"下載音訊並轉錄 {len(urls)} 個網址")
        threading.Thread(
            target=self._runner.run_urls,
            args=(urls, output_dir, lambda path: replace(template, source=Path(path))),
            kwargs={
                "skip_existing": skip_existing,
                "output_format": self._output_format(),
            },
            daemon=True,
        ).start()

    def _validate_backend_ready(self) -> bool:
        backend = (
            BACKEND_QWEN3_ASR_API if self._uses_api() else BACKEND_WHISPER_CLI
        )
        if backend == BACKEND_QWEN3_ASR_API:
            cfg = resolve_asr_api_config(self._config)
            err = validate_asr_api_config(cfg)
            if err:
                QMessageBox.warning(self, "ASR API 設定不完整", err)
                return False
            return True
        if not self._config.get("whisper.cli_path", "").strip():
            QMessageBox.warning(self, "尚未設定 whisper-cli", "請先在「引擎與設定」設定 whisper-cli 路徑。")
            return False
        if not self._model_combo.currentText():
            QMessageBox.warning(self, "尚未選擇模型", "請先選擇一個 Whisper 模型。")
            return False
        return True

    def _build_request(self, filepath: str) -> TranscriptionRequest:
        language = extract_combo_code(self._lang_combo.currentText())
        output_format = self._output_format()
        backend = (
            BACKEND_QWEN3_ASR_API if self._uses_api() else BACKEND_WHISPER_CLI
        )
        if backend == BACKEND_QWEN3_ASR_API:
            api_cfg = resolve_asr_api_config(self._config)
            self._log("INFO", f"ASR API: {api_cfg.base_url} (model={api_cfg.model})")
            return TranscriptionRequest(
                source=Path(filepath),
                language=language,
                backend=BACKEND_QWEN3_ASR_API,
                asr_api=api_cfg,
                output_format=output_format,
            )
        cli_path = self._config.get("whisper.cli_path", "").strip()
        model_dir = self._config.get("whisper.model_dir", "").strip()
        model_name = self._model_combo.currentText()
        model_path = BaseModelRegistry.resolve_model_path(
            self._get_whisper_models(), model_dir, model_name
        )
        threads = int(self._config.get("whisper.threads", 8))
        return TranscriptionRequest(
            source=Path(filepath),
            cli_path=Path(cli_path).expanduser(),
            model_path=Path(model_path).expanduser(),
            language=language,
            threads=threads,
            chunk_long_audio=bool(self._chunk_check.isChecked()),
            backend=BACKEND_WHISPER_CLI,
            output_format=output_format,
        )

    def _begin_run(self, title: str) -> None:
        self._busy = True
        self._last_percent = None
        self._last_status = "準備中…"
        self.queue.set_locked(True)
        self._input_mode_seg.setEnabled(False)
        self._url_edit.setReadOnly(True)
        self.footer.primary_btn.setEnabled(False)
        self.footer.stop_btn.setEnabled(True)
        self.footer.status_line.set("busy", "準備中…")
        self.footer.set_progress(0.0, "busy", "")
        run_bus.begin(CHANNEL_WHISPER, title, "準備中…")

    def stop(self) -> None:
        self._runner.stop()
        self._log("WARNING", "正在取消下載／轉錄；目前請求返回後會停止…")

    # ------------------------------------------------------------ callbacks
    def _on_worker_status(self, msg: str) -> None:
        self._last_status = msg
        self.footer.status_line.set("busy", msg)
        run_bus.progress(CHANNEL_WHISPER, msg, self._last_percent)

    def _on_worker_progress(self, percent: float) -> None:
        self._last_percent = percent
        self.footer.set_progress(percent, "busy", f"{percent:.0f}%")
        run_bus.progress(CHANNEL_WHISPER, self._last_status, percent)

    def _on_worker_srt(self, filepath: str, srt_path: str) -> None:
        self.queue.set_item_status(filepath, "done", f"已輸出 {Path(srt_path).name}", srt_path)
        self.srt_generated.emit(srt_path)

    def _on_worker_audio(self, audio_path: str) -> None:
        self.queue.add(audio_path)

    def _on_worker_finished(self, stopped: bool) -> None:
        self._busy = False
        self.queue.set_locked(False)
        self._input_mode_seg.setEnabled(True)
        self._url_edit.setReadOnly(False)
        self.footer.primary_btn.setEnabled(True)
        self.footer.stop_btn.setEnabled(False)
        report: Optional[TranscriptionBatchReport] = self._runner.last_report

        if stopped:
            outcome, message = "warn", "已停止"
            self._log("INFO", "轉錄已停止")
        elif report and report.failed:
            outcome = "error"
            message = f"完成 {report.completed} 個，失敗 {report.failed} 個 — 詳見日誌"
            self._log("ERROR", message)
        else:
            outcome, message = "ok", "全部完成"
            self._log("SUCCESS", "所有檔案轉錄完成！")

        self.footer.set_outcome(outcome, message)
        run_bus.end(CHANNEL_WHISPER, "語音轉錄", outcome, message)
