"""Persistent Qt workstation shell: TopHeaderBar, SidebarNav, LogDrawer, MainWindow."""
from __future__ import annotations

import queue
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QColor, QKeySequence, QShortcut, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ui_helpers import (
    CHANNEL_APP,
    CHANNEL_LABELS,
    LOG_DRAIN_MAX,
    LOG_POLL_MS,
    LogBuffer,
    RunState,
    run_bus,
)
from ui_qt.theme import ThemeManager, repolish
from ui_qt.widgets import BusBridge, StatusPill, badge_label, role_label
from ui_tokens import (
    GLYPH,
    LOG_LEVEL_ROLE,
    METRICS,
    SPINNER_FRAMES,
    SPINNER_INTERVAL_MS,
    STATIC_BUSY_GLYPH,
)

_HISTORY_MAX = 4000
_FILTER_ALL = "__all__"


@dataclass(frozen=True)
class LogEntry:
    at: str
    level: str
    message: str
    channel: str


class LogView(QFrame):
    """Filterable, searchable, color-tagged log viewer used in drawer and detached window."""

    def __init__(
        self,
        history: Deque[LogEntry],
        channels: Sequence[str],
        theme_manager: Optional[ThemeManager] = None,
        max_lines: int = 2000,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._history = history
        self._channels = list(channels)
        self._theme = theme_manager
        self._max_lines = max_lines
        self._filter = _FILTER_ALL
        self._errors_only = False
        self._search_text = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Toolbar: channel pills + error filter + search
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(4)

        self._filter_buttons: Dict[str, QPushButton] = {}
        for value, label in [(_FILTER_ALL, "全部")] + [
            (ch, CHANNEL_LABELS.get(ch, ch)) for ch in self._channels
        ]:
            btn = QPushButton(label, self)
            btn.setProperty("variant", "filter")
            btn.setProperty("active", value == _FILTER_ALL)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, v=value: self.set_channel_filter(v))
            toolbar.addWidget(btn)
            self._filter_buttons[value] = btn

        toolbar.addStretch(1)

        self._err_only_btn = QPushButton("僅警告／錯誤", self)
        self._err_only_btn.setProperty("variant", "filter")
        self._err_only_btn.setProperty("active", False)
        self._err_only_btn.setCursor(Qt.PointingHandCursor)
        self._err_only_btn.clicked.connect(self.toggle_errors_only)
        toolbar.addWidget(self._err_only_btn)

        self._search_edit = QLineEdit(self)
        self._search_edit.setPlaceholderText("搜尋日誌…")
        self._search_edit.setFixedWidth(180)
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._on_search_changed)
        toolbar.addWidget(self._search_edit)

        root.addLayout(toolbar)

        self._text = QPlainTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._text.setMaximumBlockCount(self._max_lines)
        self._text.setProperty("mono", True)
        root.addWidget(self._text, 1)

        if self._theme is not None:
            self._theme.theme_changed.connect(lambda _p: self.rerender())
        self.rerender()

    def set_channel_filter(self, channel: str) -> None:
        self._filter = channel
        for val, btn in self._filter_buttons.items():
            btn.setProperty("active", val == channel)
            repolish(btn)
        self.rerender()

    def toggle_errors_only(self) -> None:
        self._errors_only = not self._errors_only
        self._err_only_btn.setProperty("active", self._errors_only)
        repolish(self._err_only_btn)
        self.rerender()

    def set_errors_only(self, enabled: bool) -> None:
        if self._errors_only == enabled:
            return
        self._errors_only = enabled
        self._err_only_btn.setProperty("active", enabled)
        repolish(self._err_only_btn)
        self.rerender()

    def _on_search_changed(self, text: str) -> None:
        self._search_text = text.strip().lower()
        self.rerender()

    def _passes(self, entry: LogEntry) -> bool:
        if self._filter != _FILTER_ALL and entry.channel != self._filter:
            return False
        if self._errors_only and entry.level not in ("WARNING", "ERROR"):
            return False
        if self._search_text:
            ch_label = CHANNEL_LABELS.get(entry.channel, entry.channel).lower()
            hay = f"{entry.at} {entry.level} {ch_label} {entry.message}".lower()
            if self._search_text not in hay:
                return False
        return True

    def rerender(self) -> None:
        self._text.clear()
        matching = [entry for entry in self._history if self._passes(entry)]
        self.append(matching, prefiltered=True)

    def append(self, entries: Sequence[LogEntry], prefiltered: bool = False) -> None:
        if not prefiltered:
            entries = [entry for entry in entries if self._passes(entry)]
        if not entries:
            return

        vbar = self._text.verticalScrollBar()
        follow = vbar.value() >= max(0, vbar.maximum() - 4)

        palette = self._theme.palette if self._theme is not None else None
        cursor = self._text.textCursor()
        cursor.movePosition(QTextCursor.End)

        time_fmt = QTextCharFormat()
        ch_fmt = QTextCharFormat()
        if palette is not None:
            time_fmt.setForeground(QColor(palette.ink_faint))
            ch_fmt.setForeground(QColor(palette.ink_faint))

        show_channel = self._filter == _FILTER_ALL
        cursor.beginEditBlock()
        try:
            for entry in entries:
                if self._text.document().blockCount() > 1 or self._text.toPlainText():
                    cursor.insertText("\n")
                cursor.insertText(f"{entry.at} ", time_fmt)
                if show_channel:
                    ch_name = CHANNEL_LABELS.get(entry.channel, entry.channel)
                    cursor.insertText(f"[{ch_name}] ", ch_fmt)
                msg_fmt = QTextCharFormat()
                if palette is not None:
                    role = LOG_LEVEL_ROLE.get(entry.level, "ink_muted")
                    msg_fmt.setForeground(QColor(getattr(palette, role)))
                cursor.insertText(entry.message, msg_fmt)
        finally:
            cursor.endEditBlock()

        if follow:
            vbar.setValue(vbar.maximum())

    def clear(self) -> None:
        self._text.clear()

    def plain_text(self) -> str:
        return self._text.toPlainText()


class LogDrawer(QFrame):
    """Collapsible, resizable bottom log drawer + detachable window."""

    visibility_changed = Signal(bool)

    def __init__(
        self,
        channels: Sequence[str],
        theme_manager: Optional[ThemeManager] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("drawer", True)
        self._channels = list(channels)
        self._theme = theme_manager
        self._history: Deque[LogEntry] = deque(maxlen=_HISTORY_MAX)
        self._visible = False
        self._pending_errors = 0
        self._detached: Optional[QDialog] = None
        self._detached_view: Optional[LogView] = None
        self._queue = LogBuffer()

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 4, 12, 6)
        root.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)

        self._toggle_btn = QPushButton("▸  執行日誌   Ctrl+L", self)
        self._toggle_btn.setProperty("variant", "ghost")
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.clicked.connect(self.toggle)
        bar.addWidget(self._toggle_btn)

        self._summary_badge = badge_label("", "warn")
        self._summary_badge.setVisible(False)
        bar.addWidget(self._summary_badge)

        bar.addStretch(1)

        copy_btn = QPushButton("複製", self)
        copy_btn.setProperty("variant", "ghost")
        copy_btn.clicked.connect(self.copy_visible)
        bar.addWidget(copy_btn)

        export_btn = QPushButton("匯出…", self)
        export_btn.setProperty("variant", "ghost")
        export_btn.clicked.connect(self.export_logs)
        bar.addWidget(export_btn)

        detach_btn = QPushButton("另開視窗", self)
        detach_btn.setProperty("variant", "ghost")
        detach_btn.clicked.connect(self.detach)
        bar.addWidget(detach_btn)

        clear_btn = QPushButton("清空", self)
        clear_btn.setProperty("variant", "ghost")
        clear_btn.clicked.connect(self.clear)
        bar.addWidget(clear_btn)

        root.addLayout(bar)

        self._view = LogView(self._history, self._channels, theme_manager=self._theme, parent=self)
        self._view.setVisible(False)
        root.addWidget(self._view, 1)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(LOG_POLL_MS)
        self._poll_timer.timeout.connect(self.poll)
        self._poll_timer.start()

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def detached(self) -> Optional[QDialog]:
        return self._detached

    def toggle(self) -> None:
        self.show_drawer(not self._visible)

    def show_drawer(self, visible: bool) -> None:
        if visible == self._visible:
            return
        self._visible = visible
        self._view.setVisible(visible)
        if visible:
            self._toggle_btn.setText("▾  執行日誌   Ctrl+L")
            self._pending_errors = 0
            self._refresh_summary()
            self._view.rerender()
        else:
            self._toggle_btn.setText("▸  執行日誌   Ctrl+L")
        self.visibility_changed.emit(visible)

    def enqueue_log(self, level: str, message: str, channel: str = CHANNEL_APP) -> None:
        self._queue.put((level, message, channel))

    def poll(self) -> None:
        batch: List[LogEntry] = []
        dropped = self._queue.take_dropped()
        stamp = datetime.now().strftime("%H:%M:%S")
        if dropped:
            batch.append(
                LogEntry(stamp, "WARNING", f"日誌緩衝已滿，略過 {dropped} 筆較舊訊息。", CHANNEL_APP)
            )
        while len(batch) < LOG_DRAIN_MAX:
            try:
                level, message, channel = self._queue.get_nowait()
            except queue.Empty:
                break
            batch.append(LogEntry(stamp, level, message, channel))

        if batch:
            self._history.extend(batch)
            self._view.append(batch)
            if self._detached_view is not None:
                self._detached_view.append(batch)
            if not self._visible:
                self._pending_errors += sum(
                    1 for entry in batch if entry.level in ("ERROR", "WARNING")
                )
                self._refresh_summary()

    def clear(self) -> None:
        self._history.clear()
        self._view.clear()
        if self._detached_view is not None:
            self._detached_view.clear()
        self._pending_errors = 0
        self._refresh_summary()

    def copy_visible(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            text = self._view.plain_text()
            if not text and self._history:
                text = "\n".join(
                    f"{e.at} [{CHANNEL_LABELS.get(e.channel, e.channel)}] {e.message}"
                    for e in self._history
                )
            cb.setText(text)

    def export_logs(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "匯出執行日誌", "llama-manager.log", "Log files (*.log *.txt);;All files (*.*)"
        )
        if not path:
            return
        lines = [
            f"{e.at} [{e.level}] [{CHANNEL_LABELS.get(e.channel, e.channel)}] {e.message}"
            for e in self._history
        ]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))

    def detach(self) -> QDialog:
        if self._detached is not None:
            self._detached.show()
            self._detached.raise_()
            self._detached.activateWindow()
            return self._detached
        dlg = QDialog(self)
        dlg.setWindowTitle("執行日誌")
        dlg.resize(900, 480)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(12, 12, 12, 12)
        view = LogView(self._history, self._channels, theme_manager=self._theme, parent=dlg)
        layout.addWidget(view)
        dlg.finished.connect(self._on_detached_closed)
        self._detached = dlg
        self._detached_view = view
        dlg.show()
        return dlg

    def close_detached(self) -> None:
        if self._detached is not None:
            dlg = self._detached
            self._detached = None
            self._detached_view = None
            dlg.close()

    def _on_detached_closed(self) -> None:
        self._detached = None
        self._detached_view = None

    def _refresh_summary(self) -> None:
        if self._visible or not self._pending_errors:
            self._summary_badge.setVisible(False)
            return
        self._summary_badge.setText(f"{GLYPH['warn']} {self._pending_errors} 筆警告／錯誤")
        self._summary_badge.setVisible(True)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._poll_timer.stop()
        super().closeEvent(event)


class TopHeaderBar(QFrame):
    """Persistent top status bar showing both LLM & ASR pills and global job progress."""

    navigate_home = Signal()
    toggle_theme_requested = Signal()
    toggle_log_requested = Signal()

    def __init__(self, reduce_motion: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("topbar", True)
        self.setFixedHeight(METRICS["header_height"])
        self._reduce_motion = reduce_motion
        self._spin_idx = 0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(12)

        # Left: Title + Dual Engine Pills
        title = role_label("llama.cpp Manager", "heading")
        layout.addWidget(title)

        self.llm_pill = StatusPill("LLM 未啟動", "idle", parent=self)
        self.llm_pill.setToolTip("點擊前往「工作站主頁」管理 LLM 模型")
        self.llm_pill.clicked.connect(self.navigate_home.emit)
        layout.addWidget(self.llm_pill)

        self.asr_pill = StatusPill("ASR 未啟動", "idle", parent=self)
        self.asr_pill.setToolTip("點擊前往「工作站主頁」管理 ASR 模型")
        self.asr_pill.clicked.connect(self.navigate_home.emit)
        layout.addWidget(self.asr_pill)

        # Center: Global active run status
        run_box = QWidget(self)
        run_v = QVBoxLayout(run_box)
        run_v.setContentsMargins(8, 0, 8, 0)
        run_v.setSpacing(3)

        run_top = QHBoxLayout()
        run_top.setContentsMargins(0, 0, 0, 0)
        run_top.setSpacing(6)
        self._spinner_lbl = role_label(" ", "accent")
        self._spinner_lbl.setFixedWidth(14)
        run_top.addWidget(self._spinner_lbl)

        self._run_label = role_label("閒置", "muted")
        run_top.addWidget(self._run_label, 1)

        self._run_detail = role_label("", "mono_muted")
        run_top.addWidget(self._run_detail)
        run_v.addLayout(run_top)

        self._progress = QProgressBar(self)
        self._progress.setProperty("thin", True)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setVisible(False)
        run_v.addWidget(self._progress)

        layout.addWidget(run_box, 1)

        # Right: Theme + Log controls
        self._theme_btn = QPushButton("◐ 淺色", self)
        self._theme_btn.setProperty("variant", "ghost")
        self._theme_btn.setCursor(Qt.PointingHandCursor)
        self._theme_btn.clicked.connect(self.toggle_theme_requested.emit)
        layout.addWidget(self._theme_btn)

        self._log_btn = QPushButton("日誌", self)
        self._log_btn.setProperty("variant", "ghost")
        self._log_btn.setCursor(Qt.PointingHandCursor)
        self._log_btn.clicked.connect(self.toggle_log_requested.emit)
        layout.addWidget(self._log_btn)

        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(SPINNER_INTERVAL_MS)
        self._spin_timer.timeout.connect(self._tick_spinner)

    def set_llm_state(
        self,
        running: bool,
        port: Optional[int] = None,
        model: str = "",
        mode: str = "local",
        remote_name: str = "",
    ) -> None:
        if mode == "remote":
            label = remote_name or "遠端 API"
            self.llm_pill.set_status("ok", f"LLM {label}")
        elif running:
            short = (model[:22] + "…") if len(model) > 23 else (model or "已載入")
            self.llm_pill.set_status("ok", f"LLM :{port} {short}")
        else:
            self.llm_pill.set_status("idle", "LLM 未啟動")

    def set_asr_state(
        self,
        mode: str,
        running: bool = False,
        port: Optional[int] = None,
        alias: str = "",
        model_name: str = "",
    ) -> None:
        if mode == "local_server":
            if running:
                short = (alias[:16] + "…") if len(alias) > 17 else (alias or "Qwen3-ASR")
                self.asr_pill.set_status("ok", f"ASR :{port} {short}")
            else:
                self.asr_pill.set_status("idle", "ASR 未啟動")
        elif mode == "external_api":
            short = (alias[:16] + "…") if len(alias) > 17 else (alias or "外部 API")
            self.asr_pill.set_status("ok", f"ASR API · {short}")
        else:
            short = (model_name[:16] + "…") if len(model_name) > 17 else (model_name or "whisper CLI")
            self.asr_pill.set_status("idle", f"ASR CLI · {short}")

    def set_run(self, state: RunState) -> None:
        if state.state == "idle" or not state.label:
            self.clear_run()
            return
        role = {
            "busy": "accent",
            "ok": "ok",
            "warn": "warn",
            "error": "danger",
        }.get(state.state, "muted")
        self._run_label.setText(state.label)
        self._run_label.setProperty("role", role)
        repolish(self._run_label)
        self._run_detail.setText(state.detail or "")

        if state.active:
            self._start_spinner()
        else:
            self._stop_spinner()

        if state.percent is not None and state.active:
            self._progress.setValue(max(0, min(100, int(round(state.percent)))))
            self._progress.setVisible(True)
        else:
            self._progress.setVisible(False)

    def clear_run(self) -> None:
        self._stop_spinner()
        self._run_label.setText("閒置")
        self._run_label.setProperty("role", "muted")
        repolish(self._run_label)
        self._run_detail.setText("")
        self._progress.setVisible(False)

    def set_theme_label(self, dark: bool) -> None:
        self._theme_btn.setText("◐ 淺色" if dark else "◑ 深色")

    def set_reduce_motion(self, reduce_motion: bool) -> None:
        self._reduce_motion = reduce_motion
        if reduce_motion and self._spin_timer.isActive():
            self._spin_timer.stop()
            self._spinner_lbl.setText(STATIC_BUSY_GLYPH)

    def _start_spinner(self) -> None:
        if self._reduce_motion:
            self._spinner_lbl.setText(STATIC_BUSY_GLYPH)
            return
        if not self._spin_timer.isActive():
            self._tick_spinner()
            self._spin_timer.start()

    def _stop_spinner(self) -> None:
        if self._spin_timer.isActive():
            self._spin_timer.stop()
        self._spinner_lbl.setText(" ")

    def _tick_spinner(self) -> None:
        self._spin_idx = (self._spin_idx + 1) % len(SPINNER_FRAMES)
        self._spinner_lbl.setText(SPINNER_FRAMES[self._spin_idx])


class SidebarNav(QFrame):
    """Grouped left navigation rail with live activity indicators and shortcuts."""

    item_selected = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("sidebar", True)
        self.setFixedWidth(METRICS["nav_width"])

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 12, 10, 12)
        self._layout.setSpacing(4)

        self._groups: Dict[str, QVBoxLayout] = {}
        self._items_container = QVBoxLayout()
        self._items_container.setContentsMargins(0, 0, 0, 0)
        self._items_container.setSpacing(3)
        self._layout.addLayout(self._items_container)
        self._layout.addStretch(1)

        # Bottom compact engine readiness mini-footer
        foot = QFrame(self)
        foot.setProperty("inset", True)
        foot_l = QVBoxLayout(foot)
        foot_l.setContentsMargins(10, 8, 10, 8)
        foot_l.setSpacing(4)
        self._foot_llm = role_label("LLM  ○ 未啟動", "mono_micro")
        self._foot_asr = role_label("ASR  ○ 未啟動", "mono_micro")
        foot_l.addWidget(self._foot_llm)
        foot_l.addWidget(self._foot_asr)
        self._layout.addWidget(foot)

        self._buttons: Dict[str, QPushButton] = {}
        self._indicators: Dict[str, QLabel] = {}
        self._order: List[str] = []

    def add_group(self, title: str) -> None:
        lbl = role_label(title, "micro")
        lbl.setContentsMargins(6, 8, 6, 2)
        self._items_container.addWidget(lbl)

    def add_item(self, key: str, label: str, shortcut: str = "", badge: str = "") -> None:
        btn = QPushButton(self)
        btn.setProperty("variant", "nav")
        btn.setCursor(Qt.PointingHandCursor)

        row = QHBoxLayout(btn)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(5)

        indicator = role_label(" ", "accent")
        indicator.setFixedWidth(12)
        row.addWidget(indicator)

        text_lbl = role_label(label, "body")
        row.addWidget(text_lbl, 1)

        if badge:
            row.addWidget(badge_label(badge, "beta"))
        if shortcut:
            row.addWidget(role_label(shortcut, "mono_micro"))

        btn.setMinimumHeight(34)
        btn.clicked.connect(lambda _c=False, k=key: self.item_selected.emit(k))

        self._items_container.addWidget(btn)
        self._buttons[key] = btn
        self._indicators[key] = indicator
        self._order.append(key)

    def select(self, key: str) -> None:
        for k, btn in self._buttons.items():
            btn.setProperty("active", k == key)
            repolish(btn)

    def set_busy(self, key: str, busy: bool, state: str = "busy") -> None:
        ind = self._indicators.get(key)
        if ind is None:
            return
        if not busy:
            ind.setText(" ")
            return
        glyph = GLYPH.get("busy" if state == "busy" else state, GLYPH["busy"])
        role = {"busy": "accent", "ok": "ok", "warn": "warn", "error": "danger"}.get(state, "accent")
        ind.setText(glyph)
        ind.setProperty("role", role)
        repolish(ind)

    def set_engine_footer(self, llm_text: str, asr_text: str) -> None:
        self._foot_llm.setText(llm_text)
        self._foot_asr.setText(asr_text)

    @property
    def keys(self) -> List[str]:
        return list(self._order)


class MainWindow(QMainWindow):
    """Top-level Qt application shell owning header, sidebar, surface stack, and log drawer."""

    def __init__(
        self,
        config_manager,
        theme_manager: ThemeManager,
        channels: Sequence[str] = tuple(CHANNEL_LABELS),
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("llama.cpp Manager")
        self.resize(1320, 880)
        self.setMinimumSize(1100, 720)

        self._config = config_manager
        self._theme = theme_manager
        self._surfaces: Dict[str, QWidget] = {}
        self._channel_owner: Dict[str, str] = {}
        self._current: Optional[str] = None
        self._close_handler: Optional[Callable[[], bool]] = None
        self._last_drawer_height = METRICS["drawer_height"]
        reduce_motion = bool(config_manager.get("ui.reduce_motion", False)) if config_manager else False

        central = QWidget(self)
        central.setProperty("surface", "canvas")
        self.setCentralWidget(central)
        root_v = QVBoxLayout(central)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)

        self.header = TopHeaderBar(reduce_motion=reduce_motion, parent=central)
        self.header.set_theme_label(self._theme.palette.dark)
        self.header.navigate_home.connect(lambda: self.select("home"))
        self.header.toggle_theme_requested.connect(self.toggle_theme)
        self.header.toggle_log_requested.connect(self.toggle_log)
        root_v.addWidget(self.header)

        body_h = QHBoxLayout()
        body_h.setContentsMargins(0, 0, 0, 0)
        body_h.setSpacing(0)

        self.nav = SidebarNav(parent=central)
        self.nav.item_selected.connect(self.select)
        body_h.addWidget(self.nav)

        self.splitter = QSplitter(Qt.Vertical, central)
        self.splitter.setChildrenCollapsible(False)

        self.stack = QStackedWidget(self.splitter)
        self.splitter.addWidget(self.stack)

        self.drawer = LogDrawer(channels, theme_manager=self._theme, parent=self.splitter)
        self.drawer.visibility_changed.connect(self._on_drawer_visibility_changed)
        self.splitter.addWidget(self.drawer)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self._collapse_drawer_split()

        body_h.addWidget(self.splitter, 1)
        root_v.addLayout(body_h, 1)

        # Bridges thread-safe log_bus and run_bus events to Qt signals.
        self._bus_bridge = BusBridge(self)
        self._bus_bridge.log_received.connect(self.drawer.enqueue_log)
        self._bus_bridge.run_state_changed.connect(self._on_run_state)

        self._tray: Optional[QSystemTrayIcon] = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            try:
                self._tray = QSystemTrayIcon(self)
            except Exception:
                self._tray = None

        self._bind_shortcuts()

    def set_close_handler(self, handler: Callable[[], bool]) -> None:
        self._close_handler = handler

    def add_nav_group(self, title: str) -> None:
        self.nav.add_group(title)

    def register(
        self,
        key: str,
        widget: QWidget,
        label: str,
        *,
        channels: Sequence[str] = (),
        badge: str = "",
    ) -> QWidget:
        self._surfaces[key] = widget
        self.stack.addWidget(widget)
        shortcut = f"⌃{len(self._surfaces)}" if len(self._surfaces) <= 9 else ""
        self.nav.add_item(key, label, shortcut=shortcut, badge=badge)
        for ch in channels:
            self._channel_owner[ch] = key
        if self._current is None:
            self.select(key)
        return widget

    def select(self, key_or_widget=None) -> Optional[QWidget]:
        if key_or_widget is None:
            return self._surfaces.get(self._current) if self._current else None
        key = key_or_widget
        if not isinstance(key_or_widget, str):
            key = next(
                (k for k, w in self._surfaces.items() if w is key_or_widget),
                None,
            )
        if key is None or key not in self._surfaces:
            return None
        if key == self._current:
            return self._surfaces[key]

        self._current = key
        surface = self._surfaces[key]
        self.stack.setCurrentWidget(surface)
        self.nav.select(key)
        hook = getattr(surface, "on_surface_shown", None)
        if callable(hook):
            hook()
        return surface

    @property
    def current(self) -> Optional[str]:
        return self._current

    def toggle_theme(self) -> None:
        name = self._theme.toggle()
        self.header.set_theme_label(self._theme.palette.dark)
        if self._config is not None:
            self._config.set("ui.theme", name)

    def toggle_log(self) -> None:
        self.drawer.toggle()

    def _collapse_drawer_split(self) -> None:
        total = max(600, self.height())
        self.splitter.setSizes([max(400, total - 38), 38])

    def _on_drawer_visibility_changed(self, visible: bool) -> None:
        sizes = self.splitter.sizes()
        total = max(600, sum(sizes) if sum(sizes) > 0 else self.height())
        if visible:
            h = max(160, min(self._last_drawer_height, total // 2))
            self.splitter.setSizes([max(300, total - h), h])
        else:
            if len(sizes) >= 2 and sizes[1] > 60:
                self._last_drawer_height = sizes[1]
            self._collapse_drawer_split()

    def _on_run_state(self, state: RunState) -> None:
        active = run_bus.active()
        displayed = active[-1] if active and not state.active else state
        self.header.set_run(displayed)
        owner = self._channel_owner.get(state.channel)
        if owner is not None:
            self.nav.set_busy(owner, state.state != "idle", state.state)

        # Notify when a background run finishes while window isn't focused.
        if (
            not state.active
            and state.state in ("ok", "warn", "error")
            and self._tray is not None
            and self._config is not None
            and self._config.get("ui.notify_on_complete", True)
            and not self.isActiveWindow()
        ):
            icon = (
                QSystemTrayIcon.Critical
                if state.state == "error"
                else (QSystemTrayIcon.Warning if state.state == "warn" else QSystemTrayIcon.Information)
            )
            try:
                self._tray.showMessage(
                    f"llama.cpp Manager — {state.label}",
                    state.detail or "工作已完成",
                    icon,
                    5000,
                )
            except Exception:
                pass

    def _bind_shortcuts(self) -> None:
        log_sc = QShortcut(QKeySequence("Ctrl+L"), self)
        log_sc.activated.connect(self.toggle_log)

        theme_sc = QShortcut(QKeySequence("Ctrl+Shift+T"), self)
        theme_sc.activated.connect(self.toggle_theme)

        for idx in range(1, 10):
            sc = QShortcut(QKeySequence(f"Ctrl+{idx}"), self)
            sc.activated.connect(lambda i=idx - 1: self._select_index(i))

    def _select_index(self, index: int) -> None:
        keys = self.nav.keys
        if 0 <= index < len(keys):
            self.select(keys[index])

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._close_handler is not None:
            if not self._close_handler():
                event.ignore()
                return
        self.drawer.close_detached()
        super().closeEvent(event)
