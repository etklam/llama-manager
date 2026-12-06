"""Subtitle Translation Page — batch SRT/TXT translation via TranslationRunner."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config_helpers import build_translation_config, set_config_values
from constants import SOURCE_LANGUAGES, SUPPORTED_SUBTITLE, TARGET_LANGUAGES
from llm_target import (
    MODE_LOCAL,
    MODE_REMOTE,
    active_profile,
    current_mode,
    list_profiles,
    resolve_llm_target,
    set_active_profile,
    set_mode,
)
from translation_runner import RunSnapshot, TranslationPresenter, TranslationRunner
from ui_helpers import (
    CHANNEL_TRANSLATE,
    LogMixin,
    extract_combo_code,
    populate_language_combo,
    run_bus,
)
from ui_qt.widgets import (
    CardFrame,
    CollapsibleSection,
    FileQueueWidget,
    InlineBanner,
    SegmentedControl,
    StatusLine,
    StickyFooterBar,
    role_label,
)


class _QtTranslationSignals(QObject):
    log_sig = Signal(str, str)
    progress_sig = Signal(str, int, int, str, object, str)
    file_status_sig = Signal(str, str, str, object)
    aborted_sig = Signal(int, str)
    done_sig = Signal(int, bool, int)


class _QtTranslationPresenter(TranslationPresenter):
    def __init__(self, signals: _QtTranslationSignals):
        self._sig = signals

    def log(self, level: str, message: str) -> None:
        self._sig.log_sig.emit(level, message)

    def progress(self, file_name: str, current: int, total: int, status: str,
                 overall_pct: Optional[float], detail: str) -> None:
        self._sig.progress_sig.emit(file_name, current, total, status, overall_pct, detail)

    def file_status(self, filepath: str, status: str, detail: str = "",
                    output_path: Optional[str] = None) -> None:
        self._sig.file_status_sig.emit(filepath, status, detail, output_path)

    def aborted(self, run_id: int, message: str) -> None:
        self._sig.aborted_sig.emit(run_id, message)

    def done(self, run_id: int, stopped: bool, failed_files: int) -> None:
        self._sig.done_sig.emit(run_id, stopped, failed_files)


class SubtitlePage(LogMixin, QWidget):
    """Batch SRT / TXT translation workspace."""

    log_channel = CHANNEL_TRANSLATE
    navigate_home = Signal()
    navigate_llm_settings = Signal()

    def __init__(
        self,
        config_manager,
        get_port_callback: Callable[[], int],
        get_model_callback: Callable[[], str],
        get_server_running: Optional[Callable[[], bool]] = None,
        local_server=None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config_manager
        self._get_port = get_port_callback
        self._get_model = get_model_callback
        self._get_server_running = get_server_running or (lambda: False)
        self.local_server = local_server
        self._run_seq = 0
        self._translating = False
        self._total_files = 1
        self._current_file_idx = 0
        self._loading = False

        self._signals = _QtTranslationSignals(self)
        self._signals.log_sig.connect(self._log)
        self._signals.progress_sig.connect(self._on_worker_progress)
        self._signals.file_status_sig.connect(self._on_worker_file_status)
        self._signals.aborted_sig.connect(self._on_worker_aborted)
        self._signals.done_sig.connect(self._on_worker_done)

        self._runner = TranslationRunner(_QtTranslationPresenter(self._signals))

        self._build_ui()
        self.refresh_state()

    @property
    def translating(self) -> bool:
        return self._translating

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        body = QWidget(self)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 20, 24, 14)
        bl.setSpacing(12)

        hdr = QVBoxLayout()
        hdr.setSpacing(2)
        hdr.addWidget(role_label("字幕翻譯", "display"))
        hdr.addWidget(
            role_label("批次翻譯 .srt 與 .txt；採用原子寫入與 Commit Gate，整檔成功才寫入磁碟。", "muted")
        )
        bl.addLayout(hdr)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # Left (62%): Queue
        self.queue = FileQueueWidget(
            SUPPORTED_SUBTITLE,
            filetypes_label="字幕與文字檔",
            filetypes_exts=[".srt", ".txt"],
            allow_directory=True,
            empty_hint="拖放 .srt 或 .txt 到這裡，或由「語音轉錄」自動帶入",
            parent=body,
        )
        self._replace_check = QCheckBox("覆寫原檔", self.queue)
        self.queue.extra_toolbar_layout.addWidget(self._replace_check)
        self.queue.retry_requested.connect(self._retry_single_file)
        cols.addWidget(self.queue, 3)

        # Right (38%): Backend + Settings + Collapsible Tuning
        right = QVBoxLayout()
        right.setSpacing(12)

        llm_card = CardFrame("翻譯後端")
        self._backend_seg = SegmentedControl(
            ((MODE_LOCAL, "本地伺服器"), (MODE_REMOTE, "遠端 API")),
            initial=current_mode(self._config),
            parent=llm_card,
        )
        self._backend_seg.value_changed.connect(self._on_mode_changed)
        if llm_card.header_trailing is not None:
            llm_card.header_trailing.addWidget(self._backend_seg)

        self._llm_status = StatusLine("檢查中", "idle", mono=True)
        llm_card.body_layout.addWidget(self._llm_status)

        self._profile_row = QWidget(llm_card)
        pl = QHBoxLayout(self._profile_row)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(role_label("遠端設定檔", "muted"))
        self._profile_combo = QComboBox(self._profile_row)
        self._profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        pl.addWidget(self._profile_combo, 1)
        cfg_btn = QPushButton("管理…", self._profile_row)
        cfg_btn.setProperty("variant", "ghost")
        cfg_btn.clicked.connect(self.navigate_llm_settings.emit)
        pl.addWidget(cfg_btn)
        llm_card.body_layout.addWidget(self._profile_row)

        self._llm_banner = InlineBanner("warn", "", "前往主頁啟動")
        self._llm_banner.action_clicked.connect(self.navigate_home.emit)
        self._llm_banner.setVisible(False)
        llm_card.body_layout.addWidget(self._llm_banner)
        right.addWidget(llm_card)

        target_card = CardFrame("翻譯設定")
        tl = target_card.body_layout

        s_row = QHBoxLayout()
        s_row.addWidget(role_label("來源語言", "muted"))
        self._source_combo = QComboBox(target_card)
        populate_language_combo(
            self._source_combo,
            SOURCE_LANGUAGES,
            self._config.get("ui.last_source_lang", "auto") if self._config else "auto",
        )
        self._source_combo.currentIndexChanged.connect(self._on_language_changed)
        s_row.addWidget(self._source_combo, 1)
        tl.addLayout(s_row)

        t_row = QHBoxLayout()
        t_row.addWidget(role_label("目標語言", "muted"))
        self._target_combo = QComboBox(target_card)
        populate_language_combo(
            self._target_combo,
            TARGET_LANGUAGES,
            self._config.get("ui.last_target_lang", "zh-tw") if self._config else "zh-tw",
        )
        self._target_combo.currentIndexChanged.connect(self._on_language_changed)
        t_row.addWidget(self._target_combo, 1)
        tl.addLayout(t_row)

        tl.addWidget(role_label("翻譯模式", "muted"))
        self._context_seg = SegmentedControl(
            (("none", "標準翻譯"), ("story", "全文理解翻譯")),
            initial=self._config.get("ui.context_mode", "none") if self._config else "none",
            parent=target_card,
        )
        tl.addWidget(self._context_seg)
        right.addWidget(target_card)

        # Collapsible Advanced Generation Settings
        cm = self._config
        saved_batch = cm.get("ui.batch_size", 15) if cm else 15
        saved_temp = cm.get("ui.temperature", 0.2) if cm else 0.2
        try:
            saved_tokens = int(cm.get("ui.max_tokens", 16384)) if cm else 16384
        except (TypeError, ValueError):
            saved_tokens = 16384
        saved_workers = cm.get("ui.max_workers", 3) if cm else 3
        saved_fast = cm.get("ui.single_step", True) if cm else True

        self._adv_section = CollapsibleSection("進階生成參數", "", expanded=False, parent=body)
        al = self._adv_section.body_layout

        b_row = QHBoxLayout()
        b_row.addWidget(role_label("批次行數", "muted"))
        self._batch_slider = QSlider(Qt.Horizontal, self._adv_section)
        self._batch_slider.setRange(1, 50)
        self._batch_slider.setValue(int(saved_batch))
        self._batch_lbl = role_label(str(int(saved_batch)), "mono")
        self._batch_slider.valueChanged.connect(lambda v: (self._batch_lbl.setText(str(v)), self._update_adv_summary()))
        b_row.addWidget(self._batch_slider, 1)
        b_row.addWidget(self._batch_lbl)
        al.addLayout(b_row)

        temp_row = QHBoxLayout()
        temp_row.addWidget(role_label("溫度", "muted"))
        self._temp_slider = QSlider(Qt.Horizontal, self._adv_section)
        self._temp_slider.setRange(0, 200)
        self._temp_slider.setValue(int(round(float(saved_temp) * 100)))
        self._temp_lbl = role_label(f"{float(saved_temp):.2f}", "mono")
        self._temp_slider.valueChanged.connect(
            lambda v: (self._temp_lbl.setText(f"{v / 100:.2f}"), self._update_adv_summary())
        )
        temp_row.addWidget(self._temp_slider, 1)
        temp_row.addWidget(self._temp_lbl)
        al.addLayout(temp_row)

        tok_row = QHBoxLayout()
        tok_row.addWidget(role_label("最大輸出 tokens", "muted"))
        self._tokens_combo = QComboBox(self._adv_section)
        for val in (512, 1024, 2048, 4096, 8192, 16384, 32768):
            self._tokens_combo.addItem(str(val), val)
        idx = self._tokens_combo.findData(saved_tokens)
        if idx < 0:
            # Preserve a value outside the preset list; selecting index 0
            # would silently rewrite it to 512 on the next run.
            self._tokens_combo.addItem(str(saved_tokens), saved_tokens)
            idx = self._tokens_combo.count() - 1
        self._tokens_combo.setCurrentIndex(idx)
        tok_row.addWidget(self._tokens_combo, 1)
        al.addLayout(tok_row)

        w_row = QHBoxLayout()
        w_row.addWidget(role_label("本地並發數", "muted"))
        self._workers_slider = QSlider(Qt.Horizontal, self._adv_section)
        self._workers_slider.setRange(1, 8)
        self._workers_slider.setValue(max(1, min(8, int(saved_workers))))
        self._workers_lbl = role_label(str(self._workers_slider.value()), "mono")
        self._workers_slider.valueChanged.connect(
            lambda v: (self._workers_lbl.setText(str(v)), self._update_adv_summary())
        )
        w_row.addWidget(self._workers_slider, 1)
        w_row.addWidget(self._workers_lbl)
        al.addLayout(w_row)
        al.addWidget(role_label("實際並發會被本地伺服器的 slot 數限制；遠端模式使用設定檔並發數。", "micro", True))

        self._fast_check = QCheckBox("快速模式（跳過直譯，只輸出意譯）", self._adv_section)
        self._fast_check.setChecked(bool(saved_fast))
        al.addWidget(self._fast_check)

        right.addWidget(self._adv_section)
        right.addStretch(1)

        cols.addLayout(right, 2)
        bl.addLayout(cols, 1)
        root.addWidget(body, 1)

        self.footer = StickyFooterBar(
            "開始翻譯",
            self._start_translation,
            on_stop=self.stop,
            parent=self,
        )
        self._retry_failed_btn = QPushButton("重試失敗", self.footer)
        self._retry_failed_btn.setVisible(False)
        self._retry_failed_btn.clicked.connect(self._retry_failed)
        self.footer.extra_actions.addWidget(self._retry_failed_btn)
        root.addWidget(self.footer)

        self._update_adv_summary()

    # ------------------------------------------------------------ public API
    def load_file(self, filepath: str) -> bool:
        return self.queue.add(filepath)

    def add_files(self, paths: List[str]) -> int:
        return self.queue.add_many(paths)

    def on_surface_shown(self) -> None:
        self.refresh_state()

    def refresh_state(self) -> None:
        self._loading = True
        try:
            mode = current_mode(self._config)
            self._backend_seg.set_value(mode)

            if self._config:
                saved_ctx = self._config.get("ui.context_mode", "none")
                if saved_ctx in ("none", "story"):
                    self._context_seg.set_value(saved_ctx)
                saved_workers = self._config.get("ui.max_workers", None)
                if isinstance(saved_workers, int) and saved_workers >= 1:
                    self._workers_slider.setValue(max(1, min(8, saved_workers)))

            profiles = list_profiles(self._config)
            self._profile_combo.blockSignals(True)
            self._profile_combo.clear()
            for prof in profiles:
                self._profile_combo.addItem(prof.get("name", prof.get("id", "")), prof.get("id", ""))
            active = active_profile(self._config)
            if active is None and profiles:
                set_active_profile(self._config, profiles[0].get("id", ""))
                active = profiles[0]
            if active is not None:
                idx = self._profile_combo.findData(active.get("id", ""))
                if idx >= 0:
                    self._profile_combo.setCurrentIndex(idx)
            self._profile_combo.blockSignals(False)

            remote = mode == MODE_REMOTE
            self._profile_row.setVisible(remote)
            self._workers_slider.setEnabled(not remote)

            target = resolve_llm_target(self._config, self._get_port, self._get_model)
            if remote:
                model = target.model or "(未設定模型)"
                self._llm_status.set("ok" if target.model else "warn", f"{target.name}: {model}")
                self._llm_banner.setVisible(not bool(target.model))
                if not target.model:
                    self._llm_banner.set_message("warn", "請先設定遠端 API 模型。", "設定")
            else:
                if self._get_server_running():
                    self._llm_status.set(
                        "ok",
                        f"{target.name}  :{self._get_port()}  "
                        f"{target.model or '(未命名模型)'}",
                    )
                    self._llm_banner.setVisible(False)
                else:
                    self._llm_status.set("warn", f"未啟動（選定：{target.model or '無'}）")
                    self._llm_banner.set_message("warn", "本地 LLM 伺服器尚未啟動。", "前往主頁啟動")
                    self._llm_banner.setVisible(True)
            self._update_adv_summary()
        finally:
            self._loading = False

    def _update_adv_summary(self) -> None:
        self._adv_section.set_summary(
            f"{self._batch_slider.value()}行 · T={self._temp_slider.value() / 100:.2f} · {self._workers_slider.value()}槽"
        )

    def _on_mode_changed(self, mode: str) -> None:
        if self._loading:
            return
        set_mode(self._config, mode)
        self.refresh_state()

    def _on_profile_changed(self) -> None:
        if self._loading:
            return
        pid = self._profile_combo.currentData()
        if pid:
            set_active_profile(self._config, pid)
        self.refresh_state()

    def _on_language_changed(self) -> None:
        if self._loading or not self._config:
            return
        src = extract_combo_code(self._source_combo.currentText())
        tgt = extract_combo_code(self._target_combo.currentText())
        if src:
            self._config.set("ui.last_source_lang", src)
        if tgt:
            self._config.set("ui.last_target_lang", tgt)

    # ------------------------------------------------------------ execution
    def _start_translation(self) -> None:
        self._start_with_files(self.queue.files)

    def _retry_failed(self) -> None:
        failed = self.queue.failed_files()
        if failed:
            self._start_with_files(failed)

    def _retry_single_file(self, filepath: str) -> None:
        if not self._translating:
            self._start_with_files([filepath])

    def _start_with_files(self, files: List[str]) -> None:
        if not files:
            QMessageBox.warning(self, "沒有檔案", "請先選擇要翻譯的字幕檔。")
            return
        if self._translating:
            return

        target = resolve_llm_target(self._config, self._get_port, self._get_model)
        config = build_translation_config(self._config, target)
        config["batch_size"] = int(self._batch_slider.value())
        config["temperature"] = round(self._temp_slider.value() / 100.0, 2)
        config["max_tokens"] = int(self._tokens_combo.currentData() or 16384)
        config["single_step"] = bool(self._fast_check.isChecked())
        config["context_mode"] = self._context_seg.value()
        if target.mode == MODE_LOCAL:
            requested_workers = int(self._workers_slider.value())
            config["max_workers"] = requested_workers
        else:
            requested_workers = config["max_workers"]

        self._run_seq += 1
        snapshot = RunSnapshot(
            files=tuple(files),
            target_lang=extract_combo_code(self._target_combo.currentText()),
            replace_original=bool(self._replace_check.isChecked()),
            config=config,
            run_id=self._run_seq,
        )

        self._translating = True
        self._total_files = max(1, len(snapshot.files))
        self._current_file_idx = 0
        for fp in snapshot.files:
            self.queue.set_item_status(fp, "pending", "排隊中")
        self.queue.set_locked(True)
        self.footer.primary_btn.setEnabled(False)
        self.footer.stop_btn.setEnabled(True)
        self._retry_failed_btn.setVisible(False)
        self.footer.status_line.set("busy", "檢查後端與準備翻譯…")
        self.footer.set_progress(0.0, "busy", "")
        run_bus.begin(CHANNEL_TRANSLATE, f"翻譯 {len(snapshot.files)} 個檔案", "準備中…")

        if self._config:
            updates = {
                "ui.batch_size": config["batch_size"],
                "ui.temperature": config["temperature"],
                "ui.max_tokens": config["max_tokens"],
                "ui.single_step": config["single_step"],
                "ui.context_mode": config["context_mode"],
            }
            if target.mode == MODE_LOCAL:
                updates["ui.max_workers"] = requested_workers
            set_config_values(self._config, updates)

        self._runner.start(snapshot, local_server=self.local_server)

    def stop(self) -> None:
        if self._translating:
            self._runner.stop()
            self._log("WARNING", "正在停止目前的翻譯工作…")

    # ------------------------------------------------------------ callbacks
    def _on_worker_progress(
        self,
        file_name: str,
        current: int,
        total: int,
        status: str,
        overall_pct: Optional[float],
        detail: str,
    ) -> None:
        if not self._translating:
            return
        if current < 0:
            self.footer.status_line.set("busy", f"{file_name} · {status}")
            run_bus.progress(CHANNEL_TRANSLATE, file_name, None, status)
            return

        label = f"{file_name} ({current}/{total})"
        self.footer.status_line.set("busy", label)
        self.footer.set_progress(overall_pct, "busy", detail)
        run_bus.progress(
            CHANNEL_TRANSLATE,
            f"翻譯 {file_name} ({self._current_file_idx + 1}/{self._total_files})",
            overall_pct,
            detail,
        )

    def _on_worker_file_status(
        self,
        filepath: str,
        status: str,
        detail: str,
        output_path: Optional[str],
    ) -> None:
        if status == "running":
            try:
                self._current_file_idx = self.queue.files.index(filepath)
            except ValueError:
                pass
        self.queue.set_item_status(filepath, status, detail, output_path)

    def _on_worker_aborted(self, run_id: int, message: str) -> None:
        if run_id != self._run_seq:
            return
        self._translating = False
        self.queue.set_locked(False)
        self.footer.primary_btn.setEnabled(True)
        self.footer.stop_btn.setEnabled(False)
        self.footer.set_outcome("error", f"無法連線或啟動：{message}")
        run_bus.clear(CHANNEL_TRANSLATE)
        QMessageBox.warning(self, "LLM 尚未就緒", message)

    def _on_worker_done(self, run_id: int, stopped: bool, failed_files: int) -> None:
        if run_id != self._run_seq:
            return
        self._translating = False
        self.queue.set_locked(False)
        self.footer.primary_btn.setEnabled(True)
        self.footer.stop_btn.setEnabled(False)

        if stopped:
            outcome, message = "warn", "已停止"
            self._log("INFO", "翻譯已停止")
        elif failed_files:
            outcome = "error"
            message = f"完成，但有 {failed_files} 個檔案失敗"
            self._log(
                "ERROR",
                f"{failed_files} 個檔案失敗；詳見執行日誌。失敗檔案不會寫出任何輸出。",
            )
        else:
            outcome, message = "ok", "全部完成"
            self._log("SUCCESS", "所有檔案翻譯完成！")

        self.footer.set_outcome(outcome, message)
        self._retry_failed_btn.setVisible(bool(self.queue.failed_files()))
        run_bus.end(CHANNEL_TRANSLATE, "字幕翻譯", outcome, message)
