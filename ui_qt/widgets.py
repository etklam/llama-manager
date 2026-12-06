"""Reusable PySide6 components aligned with the Local AI Workstation design system."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QEvent, Qt, Signal, QObject
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from file_listbox import FileListboxModel, scan_directory
from platform_utils import open_path
from ui_helpers import log_bus, run_bus
from ui_qt.theme import repolish
from ui_tokens import GLYPH


class BusBridge(QObject):
    """Thread-safe bridge from ``log_bus`` and ``run_bus`` into Qt signals."""

    log_received = Signal(str, str, str)
    run_state_changed = Signal(object)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._unsub_log = log_bus.subscribe_all(self._on_log)
        self._unsub_run = run_bus.subscribe(self._on_run)
        self.destroyed.connect(self._cleanup)

    def _on_log(self, level: str, message: str, channel: str) -> None:
        try:
            self.log_received.emit(level, message, channel)
        except RuntimeError:
            pass

    def _on_run(self, state) -> None:
        try:
            self.run_state_changed.emit(state)
        except RuntimeError:
            pass

    def _cleanup(self) -> None:
        for unsub in (self._unsub_log, self._unsub_run):
            if callable(unsub):
                try:
                    unsub()
                except Exception:
                    pass
        self._unsub_log = None
        self._unsub_run = None


def role_label(text: str = "", role: str = "body", word_wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("role", role)
    lbl.setWordWrap(word_wrap)
    return lbl


def badge_label(text: str, badge: str = "accent") -> QLabel:
    lbl = QLabel(text)
    lbl.setProperty("badge", badge)
    return lbl


def make_hairline() -> QFrame:
    line = QFrame()
    line.setProperty("hairline", True)
    line.setFixedHeight(1)
    return line


class CardFrame(QFrame):
    """Titled rounded surface panel with optional subtitle and header trailing controls."""

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        *,
        inset: bool = False,
        padding: int = 14,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("inset" if inset else "card", True)
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(padding, padding, padding, padding)
        self._root_layout.setSpacing(10)

        self.header_widget: Optional[QWidget] = None
        self.header_trailing: Optional[QHBoxLayout] = None
        if title or subtitle:
            hdr = QWidget(self)
            hdr_v = QVBoxLayout(hdr)
            hdr_v.setContentsMargins(0, 0, 0, 0)
            hdr_v.setSpacing(2)

            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(8)
            self._title_label = role_label(title, "heading")
            top_row.addWidget(self._title_label)
            top_row.addStretch(1)
            self.header_trailing = QHBoxLayout()
            self.header_trailing.setContentsMargins(0, 0, 0, 0)
            self.header_trailing.setSpacing(6)
            top_row.addLayout(self.header_trailing)
            hdr_v.addLayout(top_row)

            if subtitle:
                self._subtitle_label = role_label(subtitle, "muted", word_wrap=True)
                hdr_v.addWidget(self._subtitle_label)
            else:
                self._subtitle_label = None

            self._root_layout.addWidget(hdr)
            self.header_widget = hdr

        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        self._root_layout.addLayout(self.body_layout, 1)


class StatusLine(QWidget):
    """Glyph + text status indicator (color is never the only signal)."""

    _STATE_ROLE = {
        "idle": "faint",
        "busy": "accent",
        "ok": "ok",
        "warn": "warn",
        "error": "danger",
    }

    def __init__(self, text: str = "", state: str = "idle", mono: bool = False,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._glyph = QLabel(GLYPH.get(state, GLYPH["idle"]))
        self._glyph.setProperty("role", self._STATE_ROLE.get(state, "faint"))
        self._text = QLabel(text)
        self._text.setProperty("role", "mono" if mono else "body")
        self._text.setWordWrap(True)
        layout.addWidget(self._glyph, 0, Qt.AlignTop)
        layout.addWidget(self._text, 1)
        self._state = state

    def set(self, state: str, text: Optional[str] = None) -> None:
        self._state = state
        self._glyph.setText(GLYPH.get(state, GLYPH["idle"]))
        self._glyph.setProperty("role", self._STATE_ROLE.get(state, "faint"))
        repolish(self._glyph)
        if text is not None:
            self._text.setText(text)

    @property
    def text(self) -> str:
        return self._text.text()


class StatusPill(QPushButton):
    """Clickable header pill showing engine state and endpoint/model."""

    def __init__(self, text: str = "", state: str = "idle", parent: Optional[QWidget] = None):
        super().__init__(text, parent)
        self.setProperty("variant", "pill")
        self.setCursor(Qt.PointingHandCursor)
        self._state = state
        self.set_status(state, text)

    def set_status(self, state: str, text: str) -> None:
        self._state = state
        glyph = GLYPH.get(state, GLYPH["idle"])
        self.setText(f"{glyph} {text}")
        self.setProperty("status", state)
        repolish(self)


class SegmentedControl(QFrame):
    """Mutually exclusive option strip separating stable values from display labels."""

    value_changed = Signal(str)

    def __init__(
        self,
        options: Sequence[Tuple[str, str]],
        initial: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("segcontainer", True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)

        self._buttons: Dict[str, QPushButton] = {}
        self._order: List[str] = []
        for value, label in options:
            btn = QPushButton(label, self)
            btn.setProperty("variant", "segment")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, v=value: self._on_clicked(v))
            layout.addWidget(btn)
            self._buttons[value] = btn
            self._order.append(value)

        self._value = initial if initial in self._buttons else (self._order[0] if self._order else "")
        self._refresh()

    def value(self) -> str:
        return self._value

    def set_value(self, value: str, emit: bool = False) -> None:
        if value not in self._buttons:
            return
        changed = value != self._value
        self._value = value
        self._refresh()
        if emit and changed:
            self.value_changed.emit(value)

    def set_enabled(self, enabled: bool) -> None:
        for btn in self._buttons.values():
            btn.setEnabled(enabled)

    def _on_clicked(self, value: str) -> None:
        if value == self._value:
            return
        self._value = value
        self._refresh()
        self.value_changed.emit(value)

    def _refresh(self) -> None:
        for val, btn in self._buttons.items():
            btn.setProperty("active", val == self._value)
            repolish(btn)


class CollapsibleSection(QFrame):
    """Card section that toggles collapsed/expanded and shows a live summary when closed."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        summary: str = "",
        expanded: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("card", True)
        self._title = title
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(8)
        self._toggle_btn = QPushButton(self)
        self._toggle_btn.setProperty("variant", "ghost")
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.clicked.connect(self.toggle)
        hdr.addWidget(self._toggle_btn)
        hdr.addStretch(1)
        self._summary_lbl = role_label(summary, "mono_micro")
        hdr.addWidget(self._summary_lbl)
        root.addLayout(hdr)

        self._body = QWidget(self)
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(2, 4, 2, 2)
        self.body_layout.setSpacing(8)
        root.addWidget(self._body)

        self._sync()

    @property
    def expanded(self) -> bool:
        return self._expanded

    def set_summary(self, text: str) -> None:
        self._summary_lbl.setText(text)

    def set_expanded(self, expanded: bool) -> None:
        if self._expanded == expanded:
            return
        self._expanded = expanded
        self._sync()
        self.toggled.emit(expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _sync(self) -> None:
        arrow = "▾" if self._expanded else "▸"
        self._toggle_btn.setText(f"{arrow}  {self._title}")
        self._body.setVisible(self._expanded)


class MetricTile(QFrame):
    """Monospace KPI value above micro label."""

    def __init__(self, label: str, value: str = "—", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("inset", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(2)
        self._value = role_label(value, "mono_strong")
        self._label = role_label(label, "micro")
        layout.addWidget(self._value)
        layout.addWidget(self._label)

    def set_value(self, value: str, role: str = "mono_strong") -> None:
        self._value.setText(value)
        if self._value.property("role") != role:
            self._value.setProperty("role", role)
            repolish(self._value)


class InlineBanner(QFrame):
    """Non-blocking inline alert banner with optional action button."""

    action_clicked = Signal()

    def __init__(self, kind: str = "info", text: str = "", action_text: str = "",
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setProperty("banner", True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(8)

        self._text = role_label(text, "body", word_wrap=True)
        layout.addWidget(self._text, 1)

        self._action_btn = QPushButton(action_text, self)
        self._action_btn.setProperty("variant", "link")
        self._action_btn.setCursor(Qt.PointingHandCursor)
        self._action_btn.clicked.connect(self.action_clicked.emit)
        layout.addWidget(self._action_btn)

        self.set_message(kind, text, action_text)

    def set_message(self, kind: str, text: str, action_text: str = "") -> None:
        self.setProperty("kind", kind)
        repolish(self)
        glyph = GLYPH.get({"ok": "ok", "warn": "warn", "error": "error"}.get(kind, "idle"), "●")
        self._text.setText(f"{glyph}  {text}" if text else "")
        if action_text:
            self._action_btn.setText(action_text)
            self._action_btn.setVisible(True)
        else:
            self._action_btn.setVisible(False)


class StickyFooterBar(QFrame):
    """Pinned bottom execution bar shared across task surfaces."""

    def __init__(
        self,
        primary_text: str,
        on_primary: Callable[[], None],
        *,
        stop_text: str = "停止",
        on_stop: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("footer", True)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        root.addWidget(self.progress_bar)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)

        self.status_line = StatusLine("就緒", "idle", parent=self)
        row.addWidget(self.status_line, 1)

        self.detail_label = role_label("", "mono_muted")
        row.addWidget(self.detail_label)

        self.extra_actions = QHBoxLayout()
        self.extra_actions.setContentsMargins(0, 0, 0, 0)
        self.extra_actions.setSpacing(6)
        row.addLayout(self.extra_actions)

        self.primary_btn = QPushButton(primary_text, self)
        self.primary_btn.setProperty("variant", "primary")
        self.primary_btn.setCursor(Qt.PointingHandCursor)
        self.primary_btn.clicked.connect(on_primary)
        row.addWidget(self.primary_btn)

        self.stop_btn = QPushButton(stop_text, self)
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.setEnabled(False)
        if on_stop is not None:
            self.stop_btn.clicked.connect(on_stop)
        row.addWidget(self.stop_btn)

        root.addLayout(row)

    def set_progress(self, percent: Optional[float], status: str = "busy", detail: str = "") -> None:
        if percent is None:
            self.progress_bar.setRange(0, 0)
        else:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, int(round(percent)))))
        self.progress_bar.setProperty("status", status)
        repolish(self.progress_bar)
        self.detail_label.setText(detail)

    def set_outcome(self, outcome: str, message: str, detail: str = "") -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        if outcome == "ok":
            self.progress_bar.setValue(100)
        self.progress_bar.setProperty("status", outcome)
        repolish(self.progress_bar)
        self.status_line.set(outcome, message)
        self.detail_label.setText(detail)

    def reset_idle(self, message: str = "就緒") -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setProperty("status", "busy")
        repolish(self.progress_bar)
        self.status_line.set("idle", message)
        self.detail_label.setText("")


class FileQueueWidget(QFrame):
    """Multi-column file queue with native Qt drag-and-drop, filters, and per-item status."""

    files_changed = Signal()
    retry_requested = Signal(str)

    _STATUS_TEXT = {
        "pending": "○ 等待中",
        "running": "● 處理中",
        "done": "✓ 已完成",
        "failed": "✕ 失敗",
        "skipped": "— 已略過",
    }

    def __init__(
        self,
        valid_extensions: set,
        *,
        filetypes_label: str = "檔案",
        filetypes_exts: Optional[Sequence[str]] = None,
        allow_directory: bool = False,
        empty_hint: str = "拖放檔案到此處，或點擊上方「+ 檔案」加入",
        on_directory_picked: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setProperty("card", True)
        self.setAcceptDrops(True)

        self.model = FileListboxModel(valid_extensions, on_change=self._on_model_changed)
        self._statuses: Dict[str, Tuple[str, str, Optional[str]]] = {}
        self._filter = "all"
        self._locked = False
        self._allow_directory = allow_directory
        self._on_directory_picked = on_directory_picked

        exts = list(filetypes_exts) if filetypes_exts is not None else sorted(valid_extensions)
        patterns = " ".join(f"*{e}" for e in exts)
        self._file_filter = f"{filetypes_label} ({patterns});;所有檔案 (*.*)"

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Top toolbar
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)

        self._add_btn = QPushButton("+ 檔案", self)
        self._add_btn.setCursor(Qt.PointingHandCursor)
        self._add_btn.clicked.connect(self._browse_files)
        toolbar.addWidget(self._add_btn)

        self._dir_btn: Optional[QPushButton] = None
        if allow_directory:
            self._dir_btn = QPushButton("+ 資料夾", self)
            self._dir_btn.setCursor(Qt.PointingHandCursor)
            self._dir_btn.clicked.connect(self._browse_directory)
            toolbar.addWidget(self._dir_btn)

        self._remove_btn = QPushButton("移除選取", self)
        self._remove_btn.setProperty("variant", "ghost")
        self._remove_btn.clicked.connect(self._remove_selected)
        toolbar.addWidget(self._remove_btn)

        self._clear_btn = QPushButton("清空", self)
        self._clear_btn.setProperty("variant", "ghost")
        self._clear_btn.clicked.connect(self.clear)
        toolbar.addWidget(self._clear_btn)

        self.extra_toolbar_layout = QHBoxLayout()
        self.extra_toolbar_layout.setContentsMargins(6, 0, 0, 0)
        self.extra_toolbar_layout.setSpacing(8)
        toolbar.addLayout(self.extra_toolbar_layout)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        # Filter bar
        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(4)
        self._filter_buttons: Dict[str, QPushButton] = {}
        for key, label in (
            ("all", "全部"),
            ("pending", "待處理"),
            ("running", "進行中"),
            ("done", "已完成"),
            ("failed", "失敗"),
        ):
            btn = QPushButton(f"{label} 0", self)
            btn.setProperty("variant", "filter")
            btn.setProperty("active", key == "all")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self._set_filter(k))
            filter_row.addWidget(btn)
            self._filter_buttons[key] = btn
        filter_row.addStretch(1)
        root.addLayout(filter_row)

        # Tree queue
        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["類型", "檔案名稱", "狀態 / 進度", "操作"])
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        self.tree.setAcceptDrops(True)
        self.tree.installEventFilter(self)
        self.tree.viewport().installEventFilter(self)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        root.addWidget(self.tree, 1)

        # Drop zone hint bar
        self._drop_banner = QFrame(self)
        self._drop_banner.setProperty("dropzone", True)
        drop_l = QHBoxLayout(self._drop_banner)
        drop_l.setContentsMargins(10, 8, 10, 8)
        self._empty_label = role_label(empty_hint, "muted")
        self._empty_label.setAlignment(Qt.AlignCenter)
        drop_l.addWidget(self._empty_label)
        root.addWidget(self._drop_banner)

        self._refresh_tree()

    # ------------------------------------------------------------ public API
    @property
    def files(self) -> List[str]:
        return self.model.files

    def add(self, filepath: str) -> bool:
        return self.model.add(filepath)

    def add_many(self, paths: Sequence[str]) -> int:
        return self.model.add_many(paths)

    def add_directory(self, directory: str) -> int:
        return self.model.add_directory(directory)

    def remove(self, filepath: str) -> bool:
        if self._locked:
            return False
        self._statuses.pop(filepath, None)
        return self.model.remove(filepath)

    def clear(self) -> None:
        self._statuses.clear()
        self.model.clear()
        self._refresh_tree()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        for btn in (self._add_btn, self._remove_btn, self._clear_btn):
            btn.setEnabled(not locked)
        if self._dir_btn is not None:
            self._dir_btn.setEnabled(not locked)
        # Per-row buttons are built from the lock state, so they must be
        # rebuilt when it changes (otherwise a locked queue still shows
        # "移除", and an unlocked one hides "重試").
        self._refresh_tree()

    def set_item_status(
        self,
        filepath: str,
        status: str,
        detail: str = "",
        output_path: Optional[str] = None,
    ) -> None:
        if filepath not in self._statuses and filepath not in self.model.files:
            return
        self._statuses[filepath] = (status, detail, output_path)
        self._refresh_tree()

    def reset_statuses(self, status: str = "pending") -> None:
        for fp in self.model.files:
            self._statuses[fp] = (status, "", None)
        self._refresh_tree()

    def failed_files(self) -> List[str]:
        return [fp for fp in self.model.files if self._statuses.get(fp, ("pending", "", None))[0] == "failed"]

    def pending_files(self) -> List[str]:
        return [
            fp for fp in self.model.files
            if self._statuses.get(fp, ("pending", "", None))[0] in ("pending", "failed")
        ]

    # --------------------------------------------------------- drag & drop
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self.tree, self.tree.viewport()):
            if event.type() == QEvent.DragEnter:
                self._handle_drag_enter(event)  # type: ignore[arg-type]
                return True
            if event.type() == QEvent.DragLeave:
                self._set_drag_active(False)
                return True
            if event.type() == QEvent.Drop:
                self._handle_drop(event)  # type: ignore[arg-type]
                return True
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self._handle_drag_enter(event)

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._handle_drop(event)

    def _handle_drag_enter(self, event: QDragEnterEvent) -> None:
        if not self._locked and event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag_active(True)
        else:
            event.ignore()

    def _handle_drop(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        if self._locked or not event.mimeData().hasUrls():
            event.ignore()
            return
        collected: List[str] = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            local = Path(url.toLocalFile())
            if local.is_dir():
                collected.extend(scan_directory(str(local), self.model._valid))
            else:
                collected.append(str(local))
        if collected:
            self.add_many(collected)
        event.acceptProposedAction()

    def _set_drag_active(self, active: bool) -> None:
        self._drop_banner.setProperty("dragactive", active)
        repolish(self._drop_banner)

    # ---------------------------------------------------------- internals
    def _browse_files(self) -> None:
        if self._locked:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "選擇檔案", "", self._file_filter)
        if files:
            self.add_many(files)

    def _browse_directory(self) -> None:
        if self._locked:
            return
        directory = QFileDialog.getExistingDirectory(self, "選擇資料夾（包含子目錄）")
        if not directory:
            return
        if self._on_directory_picked is not None:
            self._on_directory_picked(directory)
        else:
            self.add_directory(directory)

    def _remove_selected(self) -> None:
        if self._locked:
            return
        selected = self.tree.selectedItems()
        for item in selected:
            fp = item.data(0, Qt.UserRole)
            if fp:
                self._statuses.pop(fp, None)
                self.model.remove(fp)

    def _set_filter(self, key: str) -> None:
        self._filter = key
        for k, btn in self._filter_buttons.items():
            btn.setProperty("active", k == key)
            repolish(btn)
        self._refresh_tree()

    def _on_model_changed(self) -> None:
        files_set = set(self.model.files)
        for stale in [k for k in self._statuses if k not in files_set]:
            self._statuses.pop(stale, None)
        for fp in self.model.files:
            self._statuses.setdefault(fp, ("pending", "", None))
        self._refresh_tree()
        self.files_changed.emit()

    def _refresh_tree(self) -> None:
        files = self.model.files
        counts = {"all": len(files), "pending": 0, "running": 0, "done": 0, "failed": 0}
        for fp in files:
            st = self._statuses.get(fp, ("pending", "", None))[0]
            if st in counts:
                counts[st] += 1

        labels = {
            "all": "全部",
            "pending": "待處理",
            "running": "進行中",
            "done": "已完成",
            "failed": "失敗",
        }
        for k, btn in self._filter_buttons.items():
            btn.setText(f"{labels[k]} {counts[k]}")

        self.tree.clear()
        for fp in files:
            status, detail, output_path = self._statuses.get(fp, ("pending", "", None))
            if self._filter != "all" and status != self._filter:
                continue

            p = Path(fp)
            ext = (p.suffix.lstrip(".") or "FILE").upper()
            status_str = self._STATUS_TEXT.get(status, status)
            if detail:
                status_str = f"{status_str} · {detail}"

            item = QTreeWidgetItem([ext, p.name, status_str, ""])
            item.setData(0, Qt.UserRole, fp)
            item.setToolTip(1, fp)
            item.setToolTip(2, detail or status_str)
            self.tree.addTopLevelItem(item)

            # Inline action widget
            action_cell = QWidget()
            action_l = QHBoxLayout(action_cell)
            action_l.setContentsMargins(2, 1, 2, 1)
            action_l.setSpacing(4)
            if status == "done" and output_path:
                open_btn = QPushButton("開資料夾", action_cell)
                open_btn.setProperty("variant", "link")
                open_btn.clicked.connect(
                    lambda _c=False, out=output_path: self._open_output_folder(out)
                )
                action_l.addWidget(open_btn)
            elif status == "failed" and not self._locked:
                retry_btn = QPushButton("重試", action_cell)
                retry_btn.setProperty("variant", "link")
                retry_btn.clicked.connect(lambda _c=False, path=fp: self.retry_requested.emit(path))
                action_l.addWidget(retry_btn)
            elif not self._locked:
                rm_btn = QPushButton("移除", action_cell)
                rm_btn.setProperty("variant", "ghost")
                rm_btn.clicked.connect(lambda _c=False, path=fp: self.remove(path))
                action_l.addWidget(rm_btn)
            self.tree.setItemWidget(item, 3, action_cell)

        self._drop_banner.setVisible(len(files) == 0 or not self._locked)

    @staticmethod
    def _open_output_folder(output_path: str) -> None:
        try:
            target = Path(output_path)
            open_path(target.parent if target.is_file() or not target.is_dir() else target)
        except Exception:
            pass
