"""First-run 3-step Setup Wizard built with the PySide6 design system."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from server_backend import (
    BACKEND_INFERZERO,
    BACKEND_LLAMA_CPP,
    current_server_backend,
    set_server_backend,
)
from tool_manager import TOOL_NAMES, ToolManager
from ui_qt.widgets import CardFrame, SegmentedControl, StatusLine, role_label


class SetupWizard(QDialog):
    """Collect directories and tool paths needed for a first subtitle output."""

    _TOOL_LABELS = {
        "llama-server": "llama-server",
        "inferzero": "inferzero (serverz)",
        "whisper-cli": "whisper-cli",
        "ffmpeg": "FFmpeg",
        "ffprobe": "ffprobe",
    }

    def __init__(
        self,
        config_manager,
        tool_manager: ToolManager,
        on_complete: Optional[Callable[[dict], None]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("首次設定精靈")
        self.resize(680, 480)
        self._config = config_manager
        self._tools = tool_manager
        self._on_complete = on_complete
        self._tool_edits: Dict[str, QLineEdit] = {}
        self._tool_statuses: Dict[str, StatusLine] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        hdr = QVBoxLayout()
        hdr.setSpacing(2)
        hdr.addWidget(role_label("準備 Local AI 工作站", "title"))
        hdr.addWidget(
            role_label("設定將保存至使用者資料目錄；所有路徑與偏好日後皆可隨時更改。", "muted")
        )
        root.addLayout(hdr)

        self._step_indicator = role_label("步驟 1 / 3：選擇主要工作用途", "accent")
        root.addWidget(self._step_indicator)

        self.stack = QStackedWidget(self)
        root.addWidget(self.stack, 1)

        # Step 1: Usage selection
        step1 = CardFrame("您最常使用的工作流程")
        self._usage_seg = SegmentedControl(
            (
                ("pipeline", "完整工作站（轉錄＋翻譯）"),
                ("transcribe", "只做轉錄"),
                ("local", "本地字幕翻譯"),
                ("remote", "遠端 API"),
            ),
            initial="pipeline",
            parent=step1,
        )
        step1.body_layout.addWidget(self._usage_seg)
        self._usage_desc = role_label(
            "會檢查並準備 whisper-cli / FFmpeg / ffprobe 與本地 llama-server 路徑。",
            "muted",
            True,
        )
        self._usage_seg.value_changed.connect(self._on_usage_changed)
        step1.body_layout.addWidget(self._usage_desc)

        backend_row = QHBoxLayout()
        backend_row.addWidget(role_label("本機引擎", "muted"))
        self._backend_seg = SegmentedControl(
            (
                (BACKEND_LLAMA_CPP, "llama.cpp Vulkan"),
                (BACKEND_INFERZERO, "inferzero (Intel)"),
            ),
            initial=current_server_backend(self._config),
            parent=step1,
        )
        self._backend_seg.value_changed.connect(
            lambda _v: self._on_usage_changed(self._usage_seg.value()))
        backend_row.addWidget(self._backend_seg, 1)
        step1.body_layout.addLayout(backend_row)
        step1.body_layout.addStretch(1)
        self.stack.addWidget(step1)

        # Step 2: Directories & tools
        step2 = CardFrame("模型目錄與外部工具路徑", "留空可沿用系統 PATH 或預設資料夾。")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        grid.addWidget(role_label("GGUF 文字模型目錄", "muted"), 0, 0)
        self._model_dir_edit = QLineEdit(str(self._config.get("paths.model_dir", "") or ""), step2)
        self._model_dir_edit.setProperty("mono", True)
        grid.addWidget(self._model_dir_edit, 0, 1)
        b1 = QPushButton("瀏覽…", step2)
        b1.setProperty("variant", "ghost")
        b1.clicked.connect(lambda: self._browse_dir(self._model_dir_edit))
        grid.addWidget(b1, 0, 2)

        grid.addWidget(role_label("Whisper 模型目錄", "muted"), 1, 0)
        self._whisper_dir_edit = QLineEdit(str(self._config.get("whisper.model_dir", "") or ""), step2)
        self._whisper_dir_edit.setProperty("mono", True)
        grid.addWidget(self._whisper_dir_edit, 1, 1)
        b2 = QPushButton("瀏覽…", step2)
        b2.setProperty("variant", "ghost")
        b2.clicked.connect(lambda: self._browse_dir(self._whisper_dir_edit))
        grid.addWidget(b2, 1, 2)

        row = 2
        for name in TOOL_NAMES:
            grid.addWidget(role_label(self._TOOL_LABELS[name], "muted"), row, 0)
            ed = QLineEdit(self._tools.configured_path(name), step2)
            ed.setProperty("mono", True)
            grid.addWidget(ed, row, 1)
            br = QPushButton("瀏覽…", step2)
            br.setProperty("variant", "ghost")
            br.clicked.connect(lambda _c=False, n=name: self._browse_tool(n))
            grid.addWidget(br, row, 2)
            st = StatusLine("尚未檢查", "idle")
            grid.addWidget(st, row, 3)
            self._tool_edits[name] = ed
            self._tool_statuses[name] = st
            row += 1

        grid.setColumnStretch(1, 1)
        step2.body_layout.addLayout(grid)
        self._check_status = role_label("按「檢查工具」驗證所選用途所需執行檔。", "muted", True)
        step2.body_layout.addWidget(self._check_status)
        self.stack.addWidget(step2)

        # Step 3: Summary
        step3 = CardFrame("準備完成")
        self._summary_lbl = role_label("", "body", True)
        step3.body_layout.addWidget(self._summary_lbl)
        step3.body_layout.addStretch(1)
        self.stack.addWidget(step3)

        # Footer buttons
        btn_row = QHBoxLayout()
        skip_btn = QPushButton("稍後設定", self)
        skip_btn.setProperty("variant", "ghost")
        skip_btn.clicked.connect(self.reject)
        btn_row.addWidget(skip_btn)
        btn_row.addStretch(1)

        self._check_btn = QPushButton("檢查工具", self)
        self._check_btn.clicked.connect(self._check)
        self._check_btn.setVisible(False)
        btn_row.addWidget(self._check_btn)

        self._back_btn = QPushButton("上一步", self)
        self._back_btn.clicked.connect(self._prev_step)
        self._back_btn.setVisible(False)
        btn_row.addWidget(self._back_btn)

        self._next_btn = QPushButton("下一步", self)
        self._next_btn.setProperty("variant", "primary")
        self._next_btn.clicked.connect(self._next_step)
        btn_row.addWidget(self._next_btn)

        self._finish_btn = QPushButton("完成並套用", self)
        self._finish_btn.setProperty("variant", "primary")
        self._finish_btn.clicked.connect(self._finish)
        self._finish_btn.setVisible(False)
        btn_row.addWidget(self._finish_btn)

        root.addLayout(btn_row)

    def _on_usage_changed(self, usage: str) -> None:
        engine = self._backend_seg.value()
        engine_label = "inferzero" if engine == BACKEND_INFERZERO else "llama-server"
        desc = {
            "pipeline": f"會檢查 whisper-cli / FFmpeg / ffprobe 與本地 {engine_label} 路徑。",
            "transcribe": "僅需要 whisper-cli、FFmpeg 與 ffprobe（或使用 Qwen3-ASR 端點）。",
            "local": f"僅需要本地 {engine_label} 與文字 GGUF 模型目錄。",
            "remote": "無需本機執行檔；完成後可到「引擎與設定 → LLM」建立遠端 API 設定檔。",
        }.get(usage, "")
        self._usage_desc.setText(desc)

    def _browse_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "選擇目錄", edit.text())
        if path:
            edit.setText(path)

    def _browse_tool(self, name: str) -> None:
        filt = "Executable (*.exe);;All (*.*)" if os.name == "nt" else "All (*)"
        path, _ = QFileDialog.getOpenFileName(
            self, f"選擇 {self._TOOL_LABELS[name]}", self._tool_edits[name].text(), filt
        )
        if path:
            self._tool_edits[name].setText(path)

    def _required_tools(self):
        usage = self._usage_seg.value()
        local_engine = (
            "inferzero"
            if self._backend_seg.value() == BACKEND_INFERZERO
            else "llama-server"
        )
        if usage == "pipeline":
            return (local_engine, "whisper-cli", "ffmpeg", "ffprobe")
        if usage == "transcribe":
            return ("whisper-cli", "ffmpeg", "ffprobe")
        if usage == "local":
            return (local_engine,)
        return ()

    def _check(self) -> bool:
        required = set(self._required_tools())
        missing = []
        for name in TOOL_NAMES:
            value = self._tool_edits[name].text().strip()
            status = self._tools.check(name, value or None, probe=True)
            if status.available:
                self._tool_statuses[name].set("ok", "可用")
            elif name in required:
                self._tool_statuses[name].set("error", "缺漏")
                missing.append(status.message)
            else:
                self._tool_statuses[name].set("idle", "非必填")

        if missing:
            self._check_status.setText("需要處理：" + "；".join(missing))
            return False
        self._check_status.setText("所選用途所需工具已就緒！")
        return True

    def _prev_step(self) -> None:
        idx = max(0, self.stack.currentIndex() - 1)
        self._set_step(idx)

    def _next_step(self) -> None:
        cur = self.stack.currentIndex()
        if cur == 1 and not self._check():
            resp = QMessageBox.warning(
                self,
                "工具尚未全部通過檢查",
                self._check_status.text() + "\n\n仍要繼續嗎？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if resp != QMessageBox.Yes:
                return
        self._set_step(min(2, cur + 1))

    def _set_step(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        titles = {
            0: "步驟 1 / 3：選擇主要工作用途",
            1: "步驟 2 / 3：目錄與工具路徑檢查",
            2: "步驟 3 / 3：完成摘要",
        }
        self._step_indicator.setText(titles[idx])
        self._back_btn.setVisible(idx > 0)
        self._check_btn.setVisible(idx == 1)
        self._next_btn.setVisible(idx < 2)
        self._finish_btn.setVisible(idx == 2)
        if idx == 2:
            self._summary_lbl.setText(
                f"• 主要用途：{self._usage_seg.value()}\n"
                f"• 本機引擎：{'inferzero' if self._backend_seg.value() == BACKEND_INFERZERO else 'llama.cpp Vulkan'}\n"
                f"• 文字模型目錄：{self._model_dir_edit.text().strip() or '（預設）'}\n"
                f"• Whisper 模型目錄：{self._whisper_dir_edit.text().strip() or '（預設）'}\n\n"
                "按下「完成並套用」後，即可從「工作站主頁」一鍵啟動 LLM 與 ASR 模型！"
            )

    def _finish(self) -> None:
        model_dir = self._model_dir_edit.text().strip()
        whisper_dir = self._whisper_dir_edit.text().strip()
        if model_dir:
            self._config.set("paths.model_dir", str(Path(model_dir).expanduser()))
        if whisper_dir:
            self._config.set("whisper.model_dir", str(Path(whisper_dir).expanduser()))
        for name, ed in self._tool_edits.items():
            self._tools.set_path(name, ed.text().strip())
        set_server_backend(self._config, self._backend_seg.value())

        values = {
            "usage": self._usage_seg.value(),
            "backend": self._backend_seg.value(),
            "model_dir": model_dir,
            "whisper_model_dir": whisper_dir,
            **{name: ed.text().strip() for name, ed in self._tool_edits.items()},
        }
        if self._on_complete is not None:
            self._on_complete(values)
        self.accept()
