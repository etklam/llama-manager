"""Pipeline Page — unified Transcribe -> Translate workflow."""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from asr_target import (
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    current_asr_backend,
    resolve_asr_api_config,
    urls_target_same_endpoint,
    validate_asr_api_config,
)
from base_registry import BaseModelRegistry
from config_helpers import build_translation_config
from constants import SUPPORTED_MEDIA, SUPPORTED_SUBTITLE, TARGET_LANGUAGES, WHISPER_LANGUAGES
from llm_target import MODE_LOCAL, api_url_for_port, current_mode, resolve_llm_target
from pipeline_runner import PipelineRunner
from ui_helpers import CHANNEL_PIPELINE, LogMixin, extract_combo_code, populate_language_combo, run_bus
from ui_qt.widgets import (
    CardFrame,
    FileQueueWidget,
    InlineBanner,
    SegmentedControl,
    StatusLine,
    StickyFooterBar,
    role_label,
)
from whisper_transcription import WhisperTranscriber

_INDEX_PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\]\s*(.*)")
_LINE_PROGRESS_RE = re.compile(r":\s*(\d+)/(\d+)")


class PipelinePage(LogMixin, QWidget):
    """Unified media/subtitle queue running ASR transcription followed by LLM translation."""

    log_channel = CHANNEL_PIPELINE
    navigate_home = Signal()

    _sig_step = Signal(str)
    _sig_file_done = Signal(str)
    _sig_done = Signal(bool)

    def __init__(
        self,
        config_manager,
        get_server_running: Callable[[], bool],
        get_port: Callable[[], int],
        get_current_model: Callable[[], str],
        get_whisper_models: Callable[[], list],
        local_server=None,
        asr_running_cb: Optional[Callable[[], bool]] = None,
        transcriber: Optional[WhisperTranscriber] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config_manager
        self._get_server_running = get_server_running
        self._get_port = get_port
        self._get_current_model = get_current_model
        self._get_whisper_models = get_whisper_models
        self.local_server = local_server
        self._asr_running_cb = asr_running_cb or (lambda: False)
        self._transcriber = transcriber
        self._pipeline_runner: Optional[PipelineRunner] = None
        self._total_files = 1
        self._current_file_idx = 0

        self._sig_step.connect(self._on_step_ui)
        self._sig_file_done.connect(self._on_file_done_ui)
        self._sig_done.connect(self._on_done_ui)

        self._build_ui()
        self.refresh_state()

    @property
    def running(self) -> bool:
        return bool(self._pipeline_runner and self._pipeline_runner.running)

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
        hdr.addWidget(role_label("管線（轉錄 → 翻譯）", "display"))
        hdr.addWidget(
            role_label(
                "影音檔會先轉錄成 SRT 再自動翻譯；既有的 SRT／TXT 會直接送翻譯。",
                "muted",
            )
        )
        bl.addLayout(hdr)

        cols = QHBoxLayout()
        cols.setSpacing(14)

        # Left: Queue (62%)
        valid = SUPPORTED_SUBTITLE | SUPPORTED_MEDIA
        self.queue = FileQueueWidget(
            valid,
            filetypes_label="字幕與影音",
            filetypes_exts=[".srt", ".txt", *sorted(SUPPORTED_MEDIA)],
            allow_directory=True,
            empty_hint="拖放影音檔、資料夾或 .srt / .txt 到這裡開始管線處理",
            parent=body,
        )
        self._replace_check = QCheckBox("覆寫原檔", self.queue)
        self._replace_check.setChecked(bool(self._config.get("pipeline.replace_original", False)))
        self.queue.extra_toolbar_layout.addWidget(self._replace_check)
        self.queue.retry_requested.connect(self._retry_single_file)
        cols.addWidget(self.queue, 3)

        # Right: Readiness + Settings (38%)
        right = QVBoxLayout()
        right.setSpacing(12)

        ready_card = CardFrame("後端就緒狀態")
        self._asr_status = StatusLine("ASR", "idle")
        self._llm_status = StatusLine("LLM", "idle")
        ready_card.body_layout.addWidget(self._asr_status)
        ready_card.body_layout.addWidget(self._llm_status)
        self._ready_banner = InlineBanner("warn", "", "前往主頁啟動")
        self._ready_banner.action_clicked.connect(self.navigate_home.emit)
        self._ready_banner.setVisible(False)
        ready_card.body_layout.addWidget(self._ready_banner)
        goto_home_btn = QPushButton("前往工作站主頁調整模型 →", ready_card)
        goto_home_btn.setProperty("variant", "link")
        goto_home_btn.clicked.connect(self.navigate_home.emit)
        ready_card.body_layout.addWidget(goto_home_btn, 0, Qt.AlignLeft)
        right.addWidget(ready_card)

        cfg_card = CardFrame("管線參數")
        cgl = cfg_card.body_layout

        self._wmodel_row = QWidget(cfg_card)
        wml = QHBoxLayout(self._wmodel_row)
        wml.setContentsMargins(0, 0, 0, 0)
        wml.addWidget(role_label("轉錄模型", "muted"))
        self._wmodel_combo = QComboBox(self._wmodel_row)
        wml.addWidget(self._wmodel_combo, 1)
        cgl.addWidget(self._wmodel_row)

        src_row = QHBoxLayout()
        src_row.addWidget(role_label("來源語言", "muted"))
        self._source_combo = QComboBox(cfg_card)
        populate_language_combo(
            self._source_combo,
            WHISPER_LANGUAGES,
            self._config.get("pipeline.language", "auto"),
        )
        src_row.addWidget(self._source_combo, 1)
        cgl.addLayout(src_row)

        tgt_row = QHBoxLayout()
        tgt_row.addWidget(role_label("目標語言", "muted"))
        self._target_combo = QComboBox(cfg_card)
        populate_language_combo(
            self._target_combo,
            TARGET_LANGUAGES,
            self._config.get("pipeline.target_lang", "zh-tw"),
        )
        tgt_row.addWidget(self._target_combo, 1)
        cgl.addLayout(tgt_row)

        cgl.addWidget(role_label("翻譯策略", "muted"))
        self._context_seg = SegmentedControl(
            (("none", "標準翻譯"), ("story", "全文理解翻譯")),
            initial=self._config.get("ui.context_mode", "none"),
            parent=cfg_card,
        )
        cgl.addWidget(self._context_seg)
        cgl.addWidget(
            role_label("全文理解翻譯會先讀完整部字幕再翻，較慢但專有名詞與語氣一致。", "micro", True)
        )
        right.addWidget(cfg_card)
        right.addStretch(1)

        cols.addLayout(right, 2)
        bl.addLayout(cols, 1)
        root.addWidget(body, 1)

        self.footer = StickyFooterBar(
            "開始處理",
            self._start_pipeline,
            on_stop=self.stop,
            parent=self,
        )
        self._retry_failed_btn = QPushButton("重試失敗", self.footer)
        self._retry_failed_btn.setVisible(False)
        self._retry_failed_btn.clicked.connect(self._retry_failed)
        self.footer.extra_actions.addWidget(self._retry_failed_btn)
        root.addWidget(self.footer)

    # ------------------------------------------------------------ public API
    def add_files(self, paths: List[str]) -> int:
        return self.queue.add_many(paths)

    def on_surface_shown(self) -> None:
        self.refresh_state()

    def refresh_state(self) -> None:
        models = self._get_whisper_models()
        names = [m.get("name", str(m)) for m in models]
        last = self._config.get("whisper.last_model", "")
        self._wmodel_combo.clear()
        self._wmodel_combo.addItems(names)
        if last and last in names:
            self._wmodel_combo.setCurrentText(last)
        elif names:
            self._wmodel_combo.setCurrentIndex(0)

        saved_ctx = self._config.get("ui.context_mode", "none")
        if saved_ctx in ("none", "story"):
            self._context_seg.set_value(saved_ctx)

        asr_backend = current_asr_backend(self._config)
        self._wmodel_row.setVisible(asr_backend == BACKEND_WHISPER_CLI)
        if asr_backend == BACKEND_QWEN3_ASR_API:
            cfg = resolve_asr_api_config(self._config)
            asr_mode = self._config.get("asr_server.mode", "local_server")
            if asr_mode == "local_server":
                if self._asr_running_cb():
                    self._asr_status.set("ok", f"本地 ASR 已啟動 · {cfg.model}")
                    asr_ok = True
                else:
                    self._asr_status.set("warn", f"本地 ASR 未啟動（{cfg.base_url}）")
                    asr_ok = False
            else:
                self._asr_status.set("ok", f"外部 ASR API · {cfg.model}")
                asr_ok = True
        else:
            wname = self._wmodel_combo.currentText() or "(未選擇模型)"
            self._asr_status.set("ok" if self._wmodel_combo.currentText() else "warn", f"whisper.cpp · {wname}")
            asr_ok = bool(self._wmodel_combo.currentText())

        target = resolve_llm_target(self._config, self._get_port, self._get_current_model)
        if target.mode == MODE_LOCAL:
            if self._get_server_running():
                self._llm_status.set("ok", f"本地 LLM :{self._get_port()} · {target.model}")
                llm_ok = True
            else:
                self._llm_status.set("warn", "本地 LLM 伺服器未啟動")
                llm_ok = False
        else:
            self._llm_status.set("ok", f"遠端 API · {target.name} ({target.model or '未設模型'})")
            llm_ok = bool(target.model)

        if not llm_ok or not asr_ok:
            msg = "請先啟動所需的模型伺服器，再開始管線處理。"
            self._ready_banner.set_message("warn", msg, "前往主頁啟動")
            self._ready_banner.setVisible(True)
        else:
            self._ready_banner.setVisible(False)

    # ------------------------------------------------------------ execution
    def _start_pipeline(self) -> None:
        self._start_with_files(self.queue.files)

    def _retry_failed(self) -> None:
        failed = self.queue.failed_files()
        if failed:
            self._start_with_files(failed)

    def _retry_single_file(self, filepath: str) -> None:
        if not self.running:
            self._start_with_files([filepath])

    def _start_with_files(self, files: List[str]) -> None:
        if self.running:
            return
        if current_mode(self._config) == MODE_LOCAL and not self._get_server_running():
            QMessageBox.warning(self, "本地 LLM 未啟動", "請先在「工作站主頁」啟動本地 LLM 伺服器！")
            return
        if not files:
            QMessageBox.warning(self, "沒有檔案", "請先加入要處理的影音或字幕檔案。")
            return

        asr_backend = current_asr_backend(self._config)
        asr_api = None
        has_media = any(Path(f).suffix.lower() in SUPPORTED_MEDIA for f in files)
        if has_media:
            if asr_backend == BACKEND_QWEN3_ASR_API:
                asr_api = resolve_asr_api_config(self._config)
                api_err = validate_asr_api_config(asr_api)
                if api_err:
                    QMessageBox.warning(self, "ASR API 設定不完整", api_err)
                    return
                if current_mode(self._config) == MODE_LOCAL:
                    local_llm_url = api_url_for_port(
                        self._get_port(), self._config.get("server.host", "localhost")
                    )
                    if urls_target_same_endpoint(asr_api.base_url, local_llm_url):
                        QMessageBox.warning(
                            self,
                            "連接埠衝突",
                            "Qwen3-ASR API 與本地翻譯 llama-server 指向同一個連接埠。\n"
                            "請將 ASR 伺服器改用不同連接埠（例如 8081），或將翻譯後端切換為遠端 API。",
                        )
                        return
            else:
                cli_path = self._config.get("whisper.cli_path", "")
                if not cli_path:
                    QMessageBox.warning(
                        self,
                        "尚未設定 whisper-cli",
                        "佇列中有影音檔，請先在「引擎與設定 → ASR」設定 whisper-cli 路徑。",
                    )
                    return
                if not self._wmodel_combo.currentText():
                    QMessageBox.warning(self, "尚未選擇模型", "請先選擇一個 Whisper 轉錄模型。")
                    return

        self._total_files = max(1, len(files))
        self._current_file_idx = 0
        for fp in files:
            self.queue.set_item_status(fp, "pending", "排隊中")
        self.queue.set_locked(True)
        self.footer.primary_btn.setEnabled(False)
        self.footer.stop_btn.setEnabled(True)
        self._retry_failed_btn.setVisible(False)

        checking = (
            "檢查本地 llama-server…"
            if current_mode(self._config) == MODE_LOCAL
            else "檢查遠端 LLM 連線…"
        )
        self.footer.status_line.set("busy", checking)
        self.footer.set_progress(0.0, "busy", f"0 / {len(files)}")
        run_bus.begin(CHANNEL_PIPELINE, f"管線處理 {len(files)} 個檔案", checking)

        run = {
            "files": list(files),
            "cli_path": Path(self._config.get("whisper.cli_path", "") or ""),
            "model_name": (
                self._wmodel_combo.currentText()
                if asr_backend == BACKEND_WHISPER_CLI
                else ""
            ),
            "model_dir": self._config.get("whisper.model_dir", "") or "",
            "language": extract_combo_code(self._source_combo.currentText()),
            "target_lang": extract_combo_code(self._target_combo.currentText()),
            "replace_original": bool(self._replace_check.isChecked()),
            "context_mode": self._context_seg.value(),
            "asr_backend": asr_backend,
            "asr_api": asr_api,
        }

        self._config.set("pipeline.language", run["language"])
        self._config.set("pipeline.target_lang", run["target_lang"])
        self._config.set("pipeline.replace_original", run["replace_original"])
        self._config.set("ui.context_mode", run["context_mode"])
        if run["model_name"]:
            self._config.set("whisper.last_model", run["model_name"])

        self._pipeline_runner = PipelineRunner(
            config_manager=self._config,
            get_port=self._get_port,
            get_current_model=self._get_current_model,
            resolve_whisper_model_path=self._resolve_whisper_model_path,
            get_whisper_models=self._get_whisper_models,
            on_log=lambda msg: self._log("INFO", msg),
            on_progress=lambda msg: self._sig_step.emit(msg),
            on_done=lambda stopped=False: self._sig_done.emit(stopped),
            on_file_completed=lambda fp: self._sig_file_done.emit(fp),
            transcriber=self._transcriber,
        )
        self._pipeline_runner.local_server = self.local_server
        self._pipeline_runner.run_target = resolve_llm_target(
            self._config, self._get_port, self._get_current_model
        )
        self._pipeline_runner.run_config = build_translation_config(
            self._config, self._pipeline_runner.run_target
        )

        threading.Thread(
            target=self._run_worker,
            args=(run,),
            daemon=True,
        ).start()

    def _run_worker(self, run: dict) -> None:
        assert self._pipeline_runner is not None
        self._pipeline_runner.run(
            files=run["files"],
            target_lang=run["target_lang"],
            language=run["language"],
            replace_original=run["replace_original"],
            whisper_cli_path=run["cli_path"],
            whisper_model_name=run["model_name"],
            whisper_model_dir=run["model_dir"],
            context_mode=run["context_mode"],
            asr_backend=run.get("asr_backend"),
            asr_api=run.get("asr_api"),
        )

    def stop(self) -> None:
        if self._pipeline_runner is not None:
            self._pipeline_runner.stop()
        self._sig_step.emit("正在停止…（等待目前這次請求結束）")

    def _on_step_ui(self, msg: str) -> None:
        is_err = msg.startswith("Error")
        state = "error" if is_err else "busy"
        self.footer.status_line.set(state, msg)
        self._log("ERROR" if is_err else "INFO", msg)

        pct: Optional[float] = None
        m_idx = _INDEX_PROGRESS_RE.match(msg)
        if m_idx:
            cur = max(1, int(m_idx.group(1)))
            tot = max(1, int(m_idx.group(2)))
            self._current_file_idx = cur - 1
            self._total_files = tot
            pct = (self._current_file_idx / tot) * 100.0
            # Highlight current item as running
            files = self.queue.files
            if 0 <= self._current_file_idx < len(files):
                self.queue.set_item_status(files[self._current_file_idx], "running", m_idx.group(3))
        else:
            m_line = _LINE_PROGRESS_RE.search(msg)
            if m_line:
                c = int(m_line.group(1))
                t = max(1, int(m_line.group(2)))
                pct = ((self._current_file_idx + min(c, t) / t) / max(1, self._total_files)) * 100.0

        if pct is not None:
            self.footer.set_progress(pct, state, f"{pct:.0f}%")
        run_bus.progress(CHANNEL_PIPELINE, "語音轉錄 → 翻譯", pct, msg)

    def _on_file_done_ui(self, filepath: str) -> None:
        self.queue.set_item_status(filepath, "done", "轉錄／翻譯完成", filepath)

    def _on_done_ui(self, stopped: bool) -> None:
        self.queue.set_locked(False)
        self.footer.primary_btn.setEnabled(True)
        self.footer.stop_btn.setEnabled(False)

        runner = self._pipeline_runner
        if runner and runner.startup_error:
            outcome, msg = "error", f"無法啟動：{runner.startup_error}"
        elif stopped:
            outcome, msg = "warn", "已停止"
        elif runner and runner.failed_files:
            outcome = "error"
            msg = f"{runner.failed_files} 個檔案失敗 — 詳見日誌"
            for fp in self.queue.files:
                if fp in self.queue._statuses and self.queue._statuses[fp][0] == "running":
                    self.queue.set_item_status(fp, "failed", "失敗")
        else:
            outcome, msg = "ok", "全部完成"

        self.footer.set_outcome(outcome, msg)
        self._retry_failed_btn.setVisible(bool(self.queue.failed_files()))
        run_bus.end(CHANNEL_PIPELINE, "語音轉錄 → 翻譯", outcome, msg)

    def _resolve_whisper_model_path(self, model_dir: str, model_name: str) -> str:
        return BaseModelRegistry.resolve_model_path(
            self._get_whisper_models(), model_dir, model_name
        )
