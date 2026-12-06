"""Manga OCR / Translation Beta Page — 80% workspace for pages, zoomable preview, and editor."""
from __future__ import annotations

import queue
import re
import threading
from pathlib import Path
from typing import Dict, Optional

from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config_helpers import set_config_values
from manga.images import collect
from manga.runner import MangaRunner, RunSnapshot
from manga.runtime import Profile, inspect_runtime
from manga.store import correct_page, documents, read_json, reorder_document, write_json
from platform_utils import open_path
from ui_helpers import CHANNEL_MANGA, LogMixin, run_bus
from ui_qt.theme import repolish
from ui_qt.widgets import (
    CardFrame,
    SegmentedControl,
    StickyFooterBar,
    badge_label,
    role_label,
)

GROUP_OPTIONS = (("document", "同一文件"), ("page", "每張獨立"))
MODE_OPTIONS = (
    ("ocr", "只做 OCR"),
    ("ocr_translate", "OCR 後翻譯"),
    ("retranslate", "重用 OCR 翻譯"),
)
DIRECTION_OPTIONS = (("rtl", "右→左"), ("ltr", "左→右"), ("vertical", "直書"))

TEXT_FIELDS = (
    ("executable", "llama-server", ""),
    ("ocr_model", "OCR GGUF", ""),
    ("mmproj", "對應 mmproj", ""),
    ("translation_model", "翻譯 GGUF", ""),
    ("output", "輸出目錄", "output"),
)

NUMERIC_FIELDS = (
    ("ocr_context", "OCR context", "8192", True, 512, 1_048_576),
    ("ocr_tokens", "OCR tokens", "2048", True, 16, 1_048_576),
    ("ocr_temperature", "OCR 溫度", "0", False, 0.0, 2.0),
    ("translation_context", "翻譯 context", "8192", True, 512, 1_048_576),
    ("translation_tokens", "翻譯 tokens", "2048", True, 16, 1_048_576),
    ("translation_temperature", "翻譯溫度", "0.2", False, 0.0, 2.0),
)

MAX_PREVIEW_PIXELS = 24_000_000


class _ValidatedNumericField:
    """Self-validating numeric line edit mirroring the old ValidatedSpin contract."""

    def __init__(self, edit: QLineEdit, label: str, minimum: float, maximum: float, integer: bool):
        self.edit = edit
        self.label = label
        self.minimum = minimum
        self.maximum = maximum
        self.integer = integer
        self._error: Optional[str] = None

    def value(self):
        raw = self.edit.text().strip()
        try:
            parsed = int(raw) if self.integer else float(raw)
        except ValueError:
            self._mark(f"{self.label}：「{raw or '空白'}」不是數字")
            return None
        if not self.minimum <= parsed <= self.maximum:
            self._mark(f"{self.label}：{parsed} 超出範圍 {self.minimum:g}–{self.maximum:g}")
            return None
        self._clear()
        return parsed

    def error(self) -> Optional[str]:
        return self._error

    def _mark(self, message: str) -> None:
        self._error = message
        self.edit.setProperty("invalid", True)
        repolish(self.edit)

    def _clear(self) -> None:
        self._error = None
        self.edit.setProperty("invalid", False)
        repolish(self.edit)


class MangaPage(LogMixin, QWidget):
    """Experimental manga OCR + translation surface with collapsible settings drawer."""

    log_channel = CHANNEL_MANGA

    def __init__(self, server, config_manager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.server = server
        self.config = config_manager
        self.files: list[str] = []
        self.events: queue.Queue = queue.Queue()
        self.runner: Optional[MangaRunner] = None
        self.run_id = 0
        self.active = False
        self._closing = False
        self.page_location = None
        self._text_edits: Dict[str, QLineEdit] = {}
        self._numeric: Dict[str, _ValidatedNumericField] = {}
        self._raw_pixmap: Optional[QPixmap] = None
        self._zoom = 1.0
        self._fit_mode = True

        self._build_ui()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(80)
        self._poll_timer.timeout.connect(self.poll)
        self._poll_timer.start()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        body = QWidget(self)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 20, 24, 12)
        bl.setSpacing(10)

        # Header + toolbar
        hdr = QHBoxLayout()
        htext = QVBoxLayout()
        htext.setSpacing(2)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.addWidget(role_label("漫畫翻譯", "display"))
        title_row.addWidget(badge_label("Beta · 實驗功能", "warn"))
        title_row.addStretch(1)
        htext.addLayout(title_row)
        htext.addWidget(
            role_label(
                "不穩定功能，可能失敗或產生不準確結果，請人工核對；使用本地 Vulkan llama-server。",
                "muted",
            )
        )
        hdr.addLayout(htext, 1)

        self._cfg_toggle_btn = QPushButton("⚙ 模型與 Vulkan 設定 ▾", body)
        self._cfg_toggle_btn.setCursor(Qt.PointingHandCursor)
        self._cfg_toggle_btn.clicked.connect(self._toggle_config_drawer)
        hdr.addWidget(self._cfg_toggle_btn)

        load_job_btn = QPushButton("載入工作記錄…", body)
        load_job_btn.clicked.connect(self.load_job)
        hdr.addWidget(load_job_btn)
        bl.addLayout(hdr)

        # Collapsible scrollable settings drawer (collapsed by default so workspace gets 80% space)
        self._config_drawer = QFrame(body)
        self._config_drawer.setProperty("card", True)
        self._config_drawer.setVisible(False)
        cd_l = QVBoxLayout(self._config_drawer)
        cd_l.setContentsMargins(10, 10, 10, 10)
        scroll = QScrollArea(self._config_drawer)
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(270)
        cd_l.addWidget(scroll)

        cfg_inner = QWidget()
        scroll.setWidget(cfg_inner)
        grid = QGridLayout(cfg_inner)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)

        # Left half of drawer: Device & paths
        grid.addWidget(role_label("Vulkan 裝置", "muted"), 0, 0)
        dev_w = QWidget()
        dev_l = QHBoxLayout(dev_w)
        dev_l.setContentsMargins(0, 0, 0, 0)
        dev_l.setSpacing(6)
        self.device_combo = QComboBox(dev_w)
        self.device_combo.setEditable(True)
        self.device_combo.setProperty("mono", True)
        saved_dev = str(self.config.get("manga.device", "") or "")
        if saved_dev:
            self.device_combo.addItem(saved_dev)
            self.device_combo.setCurrentText(saved_dev)
        dev_l.addWidget(self.device_combo, 1)
        enum_btn = QPushButton("枚舉／診斷", dev_w)
        enum_btn.setProperty("variant", "ghost")
        enum_btn.clicked.connect(self.discover)
        dev_l.addWidget(enum_btn)
        grid.addWidget(dev_w, 0, 1)

        row_idx = 1
        for key, label, default in TEXT_FIELDS:
            grid.addWidget(role_label(label, "muted"), row_idx, 0)
            cell = QWidget()
            cl = QHBoxLayout(cell)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            edit = QLineEdit(str(self.config.get("manga." + key, default) or ""), cell)
            edit.setProperty("mono", True)
            cl.addWidget(edit, 1)
            br = QPushButton("瀏覽…", cell)
            br.setProperty("variant", "ghost")
            br.clicked.connect(lambda _c=False, k=key: self.browse(k))
            cl.addWidget(br)
            grid.addWidget(cell, row_idx, 1)
            self._text_edits[key] = edit
            row_idx += 1

        # Right half of drawer: Numeric params + languages + modes
        num_box = QWidget()
        ng = QGridLayout(num_box)
        ng.setContentsMargins(0, 0, 0, 0)
        ng.setHorizontalSpacing(10)
        ng.setVerticalSpacing(6)
        for idx, (key, label, default, integer, low, high) in enumerate(NUMERIC_FIELDS):
            r = idx // 2
            c = (idx % 2) * 2
            ng.addWidget(role_label(label, "muted"), r, c)
            ed = QLineEdit(str(self.config.get("manga." + key, default)), num_box)
            ed.setProperty("mono", True)
            ed.setFixedWidth(90)
            ng.addWidget(ed, r, c + 1)
            self._numeric[key] = _ValidatedNumericField(ed, label, low, high, integer)

        for col_offset, (key, label, default) in enumerate(
            (("source", "來源語言", "ja"), ("locale", "目標語言", "zh-tw"))
        ):
            ng.addWidget(role_label(label, "muted"), 3, col_offset * 2)
            ed = QLineEdit(str(self.config.get("manga." + key, default)), num_box)
            ed.setFixedWidth(90)
            ng.addWidget(ed, 3, col_offset * 2 + 1)
            self._text_edits[key] = ed

        grid.addWidget(num_box, 0, 2, 4, 1)

        modes_box = QWidget()
        ml = QVBoxLayout(modes_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)

        m_row = QHBoxLayout()
        m_row.addWidget(role_label("模式", "muted"))
        self.mode_seg = SegmentedControl(MODE_OPTIONS, initial="ocr_translate", parent=modes_box)
        m_row.addWidget(self.mode_seg, 1)
        ml.addLayout(m_row)

        g_row = QHBoxLayout()
        g_row.addWidget(role_label("分組", "muted"))
        self.group_seg = SegmentedControl(GROUP_OPTIONS, initial="document", parent=modes_box)
        g_row.addWidget(self.group_seg, 1)
        g_row.addWidget(role_label("閱讀", "muted"))
        self.direction_seg = SegmentedControl(DIRECTION_OPTIONS, initial="rtl", parent=modes_box)
        g_row.addWidget(self.direction_seg, 1)
        ml.addLayout(g_row)

        chk_row = QHBoxLayout()
        self.review_check = QCheckBox("先校對再翻譯", modes_box)
        self.two_step_check = QCheckBox("兩步翻譯（直譯後意譯）", modes_box)
        chk_row.addWidget(self.review_check)
        chk_row.addWidget(self.two_step_check)
        chk_row.addStretch(1)
        ml.addLayout(chk_row)
        grid.addWidget(modes_box, 4, 2, 2, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)

        bl.addWidget(self._config_drawer)

        # Main 3-column workspace splitter
        split = QSplitter(Qt.Horizontal, body)

        # Col 1: Page list
        pages_card = CardFrame("頁面清單")
        p_btns = QHBoxLayout()
        p_btns.setSpacing(4)
        for label, fn in (
            ("+ 圖", self.add_files),
            ("+ 夾", self.add_folder),
            ("↑", lambda: self.move(-1)),
            ("↓", lambda: self.move(1)),
            ("移除", self.remove),
        ):
            b = QPushButton(label, pages_card)
            b.setProperty("variant", "ghost")
            b.clicked.connect(fn)
            p_btns.addWidget(b)
        pages_card.body_layout.addLayout(p_btns)

        self.pages_list = QListWidget(pages_card)
        self.pages_list.currentRowChanged.connect(lambda _row: self.select_page())
        pages_card.body_layout.addWidget(self.pages_list, 1)
        split.addWidget(pages_card)

        # Col 2: Zoomable Image Preview
        preview_card = CardFrame("原圖預覽", "預覽縮放不影響 OCR 原始解析度")
        if preview_card.header_trailing is not None:
            for lbl, fn in (
                ("−", lambda: self._adjust_zoom(0.8)),
                ("+", lambda: self._adjust_zoom(1.25)),
                ("適應", self._fit_preview),
            ):
                zb = QPushButton(lbl, preview_card)
                zb.setProperty("variant", "ghost")
                zb.clicked.connect(fn)
                preview_card.header_trailing.addWidget(zb)

        self._preview_scroll = QScrollArea(preview_card)
        self._preview_scroll.setWidgetResizable(True)
        self._preview_lbl = role_label("選擇左側頁面即可預覽", "faint")
        self._preview_lbl.setAlignment(Qt.AlignCenter)
        self._preview_scroll.setWidget(self._preview_lbl)
        preview_card.body_layout.addWidget(self._preview_scroll, 1)
        split.addWidget(preview_card)

        # Col 3: OCR Editor
        editor_card = CardFrame("OCR 校正", "空行分段；重複對白會保留")
        if editor_card.header_trailing is not None:
            raw_btn = QPushButton("Raw OCR", editor_card)
            raw_btn.setProperty("variant", "ghost")
            raw_btn.clicked.connect(self.show_raw)
            editor_card.header_trailing.addWidget(raw_btn)

        self.editor = QPlainTextEdit(editor_card)
        editor_card.body_layout.addWidget(self.editor, 1)

        ed_btns = QHBoxLayout()
        ed_btns.addStretch(1)
        no_txt_btn = QPushButton("無文字", editor_card)
        no_txt_btn.clicked.connect(lambda: self.save_correction(True))
        ed_btns.addWidget(no_txt_btn)
        save_btn = QPushButton("儲存校正", editor_card)
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(lambda: self.save_correction(False))
        ed_btns.addWidget(save_btn)
        editor_card.body_layout.addLayout(ed_btns)
        split.addWidget(editor_card)

        split.setSizes([200, 480, 380])
        bl.addWidget(split, 1)
        root.addWidget(body, 1)

        # Footer Action Bar
        self.footer = StickyFooterBar(
            "執行",
            self.start,
            stop_text="取消",
            on_stop=self.cancel,
            parent=self,
        )
        open_out_btn = QPushButton("開啟輸出", self.footer)
        open_out_btn.clicked.connect(self.open_output)
        self.footer.extra_actions.addWidget(open_out_btn)

        self._resume_button = QPushButton("續跑／重試失敗", self.footer)
        self._resume_button.clicked.connect(self.start)
        self.footer.extra_actions.addWidget(self._resume_button)

        self.footer.status_line.set(
            "idle", "尚未執行；Vulkan 未驗證；GLM-OCR 為候選模型，漫畫品質需人工驗收"
        )
        root.addWidget(self.footer)

    # ------------------------------------------------------------ UI helpers
    def _toggle_config_drawer(self) -> None:
        vis = not self._config_drawer.isVisible()
        self._config_drawer.setVisible(vis)
        self._cfg_toggle_btn.setText("⚙ 模型與 Vulkan 設定 ▴" if vis else "⚙ 模型與 Vulkan 設定 ▾")

    def _set_status(self, message: str, state: Optional[str] = None, level: str = "INFO") -> None:
        eff_state = state if state is not None else ("busy" if self.active else "idle")
        self.footer.status_line.set(eff_state, message)
        self._log(level, message)
        if self.active:
            run_bus.progress(CHANNEL_MANGA, "漫畫 OCR／翻譯", None, message)
        elif eff_state in ("ok", "warn", "error"):
            run_bus.end(CHANNEL_MANGA, "漫畫 OCR／翻譯", eff_state, message)

    def _set_running(self, running: bool) -> None:
        self.active = running
        if running:
            self.footer.set_progress(0.0, "busy", "")
        self.footer.primary_btn.setEnabled(not running)
        self._resume_button.setEnabled(not running)
        self.footer.stop_btn.setEnabled(running)

    def browse(self, key: str) -> None:
        if key == "output":
            val = QFileDialog.getExistingDirectory(self, "選擇輸出目錄", self._text_edits[key].text())
        else:
            val, _ = QFileDialog.getOpenFileName(self, f"選擇 {key}", self._text_edits[key].text())
        if val:
            self._text_edits[key].setText(val)

    def discover(self) -> None:
        executable = self._text_edits["executable"].text().strip()
        self._set_status("讀取 runtime version／help／devices…")
        run_id = self.run_id

        def worker():
            try:
                self.events.put({"run_id": run_id, "stage": "devices", "info": inspect_runtime(executable)})
            except Exception as error:
                self.events.put({"run_id": run_id, "stage": "error", "error": str(error)})

        threading.Thread(target=worker, daemon=True).start()

    def add_files(self) -> None:
        if self.active:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "選擇漫畫圖片", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if files:
            found = collect(files, self._text_edits["output"].text())
            self.files.extend(f for f in found if f not in self.files)
            self.refresh_pages()

    def add_folder(self) -> None:
        if self.active:
            return
        folder = QFileDialog.getExistingDirectory(self, "選擇圖片資料夾")
        if folder:
            found = collect([folder], self._text_edits["output"].text())
            self.files.extend(f for f in found if f not in self.files)
            self.refresh_pages()

    def refresh_pages(self) -> None:
        row = self.pages_list.currentRow()
        self.pages_list.blockSignals(True)
        self.pages_list.clear()
        for index, path in enumerate(self.files):
            item = QListWidgetItem(f"{index + 1}. {Path(path).name}")
            item.setToolTip(path)
            self.pages_list.addItem(item)
        if 0 <= row < len(self.files):
            self.pages_list.setCurrentRow(row)
        self.pages_list.blockSignals(False)

    @property
    def _independent(self) -> bool:
        return self.group_seg.value() == "page"

    def move(self, delta: int) -> None:
        index = self.pages_list.currentRow()
        if self.active or index < 0:
            return
        other = index + delta
        if 0 <= other < len(self.files):
            self.files[index], self.files[other] = self.files[other], self.files[index]
            self.refresh_pages()
            self.pages_list.setCurrentRow(other)
            try:
                output = Path(self._text_edits["output"].text()).resolve()
                for doc, pages in documents(self.files, self._independent):
                    if (output / doc / "manifest.json").exists():
                        reorder_document(output / doc, [p["id"] for p in pages])
                job_path = output / "manga-job.json"
                if job_path.exists():
                    job = read_json(job_path)
                    if sorted(job["files"]) == sorted(self.files):
                        job["files"] = list(self.files)
                        write_json(job_path, job)
            except Exception as error:
                self._set_status("頁序 checkpoint 更新失敗：" + str(error), state="warn", level="WARNING")
            self.select_page()

    def remove(self) -> None:
        if self.active:
            return
        rows = sorted({idx.row() for idx in self.pages_list.selectedIndexes()}, reverse=True)
        for idx in rows:
            if 0 <= idx < len(self.files):
                del self.files[idx]
        self.refresh_pages()

    def select_page(self) -> None:
        index = self.pages_list.currentRow()
        if index < 0 or index >= len(self.files):
            return
        path = self.files[index]
        try:
            with Image.open(path) as original:
                if original.width * original.height > MAX_PREVIEW_PIXELS:
                    raise ValueError("圖片過大，請先拆頁")
                image = ImageOps.exif_transpose(original).convert("RGB")
                raw_bytes = image.tobytes("raw", "RGB")
                qimg = QImage(raw_bytes, image.width, image.height, image.width * 3, QImage.Format_RGB888).copy()
                self._raw_pixmap = QPixmap.fromImage(qimg)
            self._fit_mode = True
            self._render_preview()
        except Exception:
            self._raw_pixmap = None
            self._preview_lbl.setPixmap(QPixmap())
            self._preview_lbl.setText("無法預覽圖片／需拆頁")

        groups = documents(self.files, self._independent)
        flattened = [(doc, page) for doc, pages in groups for page in pages]
        doc, page = flattened[index]
        self.page_location = (Path(self._text_edits["output"].text()).resolve() / doc, page["id"])
        checkpoint = self.page_location[0] / "pages" / (page["id"] + ".json")
        self.editor.clear()
        if checkpoint.exists():
            try:
                value = read_json(checkpoint)
                self.editor.setPlainText("\n\n".join(s["text"] for s in value["segments"]))
                self.footer.status_line.set(
                    "idle" if not self.active else "busy",
                    f"頁面 {value['status']}；revision {value['revision']}；" + "; ".join(value["warnings"]),
                )
            except Exception as error:
                self._set_status(str(error), state="warn", level="WARNING")

    def _adjust_zoom(self, factor: float) -> None:
        self._fit_mode = False
        self._zoom = max(0.2, min(4.0, self._zoom * factor))
        self._render_preview()

    def _fit_preview(self) -> None:
        self._fit_mode = True
        self._render_preview()

    def _render_preview(self) -> None:
        if self._raw_pixmap is None or self._raw_pixmap.isNull():
            return
        if self._fit_mode:
            vp = self._preview_scroll.viewport().size()
            target_w = max(200, vp.width() - 12)
            target_h = max(200, vp.height() - 12)
            scaled = self._raw_pixmap.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            scaled = self._raw_pixmap.scaled(
                max(50, int(self._raw_pixmap.width() * self._zoom)),
                max(50, int(self._raw_pixmap.height() * self._zoom)),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        self._preview_lbl.setText("")
        self._preview_lbl.setPixmap(scaled)

    def show_raw(self) -> None:
        if not self.page_location:
            return
        root, page_id = self.page_location
        try:
            value = read_json(root / "pages" / (page_id + ".json"))
            dlg = QDialog(self)
            dlg.setWindowTitle("Raw OCR（唯讀）")
            dlg.resize(620, 480)
            vl = QVBoxLayout(dlg)
            text = QPlainTextEdit(value["raw"], dlg)
            text.setReadOnly(True)
            vl.addWidget(text)
            dlg.exec()
        except Exception as error:
            QMessageBox.warning(self, "Raw OCR", str(error))

    def save_correction(self, no_text: bool = False) -> None:
        if self.active or not self.page_location:
            return
        try:
            text = "" if no_text else self.editor.toPlainText()
            correct_page(*self.page_location, re.split(r"\n\s*\n", text), no_text)
            self._set_status(
                "校正已儲存；raw OCR 保留；該文件譯文已失效，請選「重用 OCR 翻譯」。",
                state="ok",
                level="SUCCESS",
            )
        except Exception as error:
            self._set_status("校正失敗：" + str(error), state="error", level="ERROR")
            QMessageBox.warning(self, "校正失敗", str(error))

    # ------------------------------------------------------------ run
    def _profiles(self):
        errors = []
        values = {}
        for key, field in self._numeric.items():
            val = field.value()
            if val is None:
                if field.error():
                    errors.append(field.error())
            else:
                values[key] = val
        if errors:
            return None, None, errors

        for prefix, label in (("ocr", "OCR"), ("translation", "翻譯")):
            context = values[f"{prefix}_context"]
            tokens = values[f"{prefix}_tokens"]
            if context < 2048:
                errors.append(f"{label} context 必須至少 2048")
            if tokens < 128:
                errors.append(f"{label} tokens 必須至少 128")
            elif tokens >= context:
                errors.append(f"{label} tokens 必須小於 context")
        if errors:
            return None, None, errors

        ocr = Profile(
            self._text_edits["ocr_model"].text(),
            self._text_edits["mmproj"].text(),
            values["ocr_context"],
            values["ocr_tokens"],
            values["ocr_temperature"],
        )
        translation = Profile(
            self._text_edits["translation_model"].text(),
            "",
            values["translation_context"],
            values["translation_tokens"],
            values["translation_temperature"],
        )
        for label, profile in (("OCR", ocr), ("翻譯", translation)):
            try:
                profile.validate()
            except ValueError as error:
                errors.append(f"{label} 設定無效：{error}")
        if errors:
            return None, None, errors
        return ocr, translation, []

    def start(self) -> None:
        if self.active or self._closing:
            return
        ocr, translation, errors = self._profiles()
        if errors:
            self._set_status("；".join(errors), state="error", level="ERROR")
            QMessageBox.warning(self, "參數有誤", "\n".join(errors))
            return
        try:
            values = {k: ed.text() for k, ed in self._text_edits.items()}
            values["device"] = self.device_combo.currentText()
            for k, field in self._numeric.items():
                values[k] = field.edit.text()

            output = values["output"].strip()
            if not output:
                raise ValueError("請選擇輸出目錄。")
            if not values["executable"].strip():
                raise ValueError("請選擇 llama-server 執行檔。")
            output_path = Path(output).expanduser().resolve()
            output_path.mkdir(parents=True, exist_ok=True)
            values["output"] = str(output_path)

            self.run_id += 1
            snapshot = RunSnapshot(
                tuple(self.files),
                str(output_path),
                values["executable"],
                values["device"],
                ocr,
                translation,
                mode=self.mode_seg.value(),
                source=values["source"],
                locale=values["locale"],
                direction=self.direction_seg.value(),
                independent=self._independent,
                review=self.review_check.isChecked(),
                two_step=self.two_step_check.isChecked(),
                run_id=self.run_id,
            )
            set_config_values(self.config, {"manga." + key: value for key, value in values.items()})
            self.runner = MangaRunner(
                self.server, snapshot, self.events.put,
                shutdown_check=lambda: self._closing)
            self._set_running(True)
            run_bus.begin(CHANNEL_MANGA, "漫畫 OCR／翻譯", "驗證輸入與 checkpoint…")
            self._set_status("驗證輸入與 checkpoint…", state="busy")
            threading.Thread(target=self.runner.run, daemon=True).start()
        except Exception as error:
            self._set_running(False)
            self._set_status("無法開始：" + str(error), state="error", level="ERROR")
            QMessageBox.warning(self, "無法開始", str(error))

    def cancel(self) -> None:
        if self.active and self.runner:
            self.runner.cancel()
            self._set_status(
                "停止中：不再派發新頁，等待目前 HTTP 返回（最多 120 秒），再還原 server",
                state="busy",
                level="WARNING",
            )

    def load_job(self) -> None:
        if self.active:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "載入工作記錄", "", "Manga job (manga-job.json)")
        if not filename:
            return
        try:
            job = read_json(filename)
            if (
                not isinstance(job.get("files"), list)
                or not all(isinstance(p, str) for p in job["files"])
            ):
                raise ValueError("Invalid job image list")
            for key in ("executable", "output", "source", "locale"):
                self._text_edits[key].setText(str(job[key]))
            self.device_combo.setCurrentText(str(job["device"]))
            for prefix in ("ocr", "translation"):
                profile = job[prefix]
                self._text_edits[prefix + "_model"].setText(str(profile["model"]))
                self._numeric[prefix + "_context"].edit.setText(str(profile["context"]))
                self._numeric[prefix + "_tokens"].edit.setText(str(profile["max_tokens"]))
                self._numeric[prefix + "_temperature"].edit.setText(str(profile["temperature"]))
            self._text_edits["mmproj"].setText(str(job["ocr"]["mmproj"]))
            self.files = job["files"]
            self.mode_seg.set_value(job["mode"])
            self.group_seg.set_value("page" if job["independent"] else "document")
            self.direction_seg.set_value(job["direction"])
            self.review_check.setChecked(bool(job["review"]))
            self.two_step_check.setChecked(bool(job["two_step"]))
            self.refresh_pages()
            self._set_status("工作記錄已載入；按「續跑」會重新驗證圖片與 checkpoints", state="ok")
        except Exception as error:
            self._set_status("無法載入工作記錄：" + str(error), state="error", level="ERROR")
            QMessageBox.warning(self, "無法載入", str(error))

    def open_output(self) -> None:
        try:
            value = self._text_edits["output"].text().strip()
            if not value:
                raise ValueError("輸出目錄尚未設定。")
            path = Path(value).expanduser().resolve()
            path.mkdir(parents=True, exist_ok=True)
            open_path(path)
        except (OSError, ValueError, RuntimeError) as error:
            self._set_status("無法開啟輸出目錄：" + str(error), state="error", level="ERROR")

    # ------------------------------------------------------------ event queue
    def poll(self) -> None:
        for _ in range(100):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event["run_id"] != self.run_id:
                continue
            try:
                self._handle_event(event)
            except Exception as error:
                self._log("ERROR", f"無法處理漫畫事件：{error}")
                self._set_status(f"事件處理失敗：{error}", state="error", level="ERROR")

    def _handle_event(self, event: dict) -> None:
        stage = event["stage"]
        if stage == "devices":
            info = event["info"]
            devices = info.get("devices", [])
            current = self.device_combo.currentText()
            self.device_combo.clear()
            self.device_combo.addItems(devices)
            if current in devices:
                self.device_combo.setCurrentText(current)
            elif devices:
                self.device_combo.setCurrentText(devices[0])
            self._set_status(
                info["version"].strip() + " | " + info["device_list"].strip() + " | 未驗證"
            )
        elif stage == "done":
            self._set_running(False)
            report = event["report"]
            verified = report["stages"] and all(x["status"] == "verified" for x in report["stages"])
            counts = report.get("counts", {})
            failures = report["failures"]
            message = (
                f"{report['status']}；OCR 成功 {counts.get('success', 0)}／"
                f"失敗 {counts.get('failed', 0)}／"
                f"待確認 {counts.get('needs_review', 0)}；錯誤 {failures}；Vulkan "
                + ("已驗證（本輪有證據的階段）" if verified else "未驗證")
                + ("；" + report["error"] if "error" in report else "")
                + ("；還原失敗：" + report["restore_error"] if report.get("restore_error") else "")
            )
            if report.get("restore_error"):
                outcome = "error"
            elif report["status"] == "cancelled":
                outcome = "warn"
            elif failures or report.get("error") or report["status"] == "failed":
                outcome = "error"
            elif (
                report["status"] in ("completed", "ocr_finished")
                and not any(counts.get(key, 0) for key in ("failed", "needs_review", "pending"))
            ):
                outcome = "ok"
            else:
                outcome = "warn"

            self.footer.set_outcome(outcome, message)
            self._log({"ok": "SUCCESS", "warn": "WARNING", "error": "ERROR"}[outcome], message)
            run_bus.end(CHANNEL_MANGA, "漫畫 OCR／翻譯", outcome, message)
        elif stage == "loading":
            self._set_status("載入模型：" + event.get("model", ""), state="busy")
        elif stage in ("ocr", "translation"):
            total = max(1, int(event["total"]))
            current = int(event["current"])
            label = "辨識" if stage == "ocr" else "翻譯"
            msg = f"{label} {current}/{total}"
            pct = ((current - 1) / total) * 100.0
            self.footer.status_line.set("busy", msg)
            self.footer.set_progress(pct, "busy", f"{current}/{total}")
            run_bus.progress(CHANNEL_MANGA, f"漫畫{label}", pct, f"{current}/{total}")
        elif stage == "diagnostic":
            self._set_status("Vulkan " + event["diagnostic"]["status"], state="busy")
        else:
            self._set_status(
                stage + ": " + str(event.get("error", event.get("model", ""))),
                state="warn",
                level="WARNING",
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._poll_timer.stop()
        super().closeEvent(event)
