"""Settings & Engines Page — unified home for Tools, LLM/Remote Profiles, ASR, and UI prefs."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from asr_target import (
    ASR_SESSION_KEYS,
    ASR_SESSION_KEY_ID,
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_CHUNK_SECONDS,
    DEFAULT_API_MODEL,
    DEFAULT_API_TIMEOUT_SECONDS,
    DEFAULT_MAX_SEGMENT_SECONDS,
    DEFAULT_SILENCE_MIN_DURATION,
    DEFAULT_SILENCE_NOISE_DB,
    FORMAT_AUTO,
    FORMAT_JSON,
    FORMAT_SRT,
    FORMAT_VERBOSE_JSON,
    TIMESTAMP_AUTO,
    TIMESTAMP_SERVER,
    TIMESTAMP_SILENCE,
    UPLOAD_FLAC,
    UPLOAD_WAV,
    current_asr_backend,
    normalize_asr_base_url,
    probe_asr_endpoint,
    resolve_asr_api_config,
    set_asr_backend,
)
from config_helpers import set_config_values
from server_backend import (
    BACKEND_INFERZERO,
    BACKEND_LLAMA_CPP,
    current_asr_local_backend,
    current_server_backend,
    set_asr_local_backend,
    set_server_backend,
)
from llm_target import (
    SESSION_KEYS,
    delete_profile,
    list_profiles,
    new_profile_id,
    set_active_profile,
    upsert_profile,
)
from server_service import CONTEXT_SIZE_OPTIONS
from tool_manager import TOOL_NAMES, ToolManager
from ui_qt.theme import ThemeManager, repolish
from ui_qt.widgets import (
    CardFrame,
    CollapsibleSection,
    SegmentedControl,
    StatusLine,
    badge_label,
    role_label,
)
from whisper_policy import chunking_enabled, chunking_label, set_chunking_enabled

_TIMESTAMP_MODE_LABELS = (
    (TIMESTAMP_AUTO, "自動偵測（支援時取時間軸，否則靜音切段）"),
    (TIMESTAMP_SERVER, "僅使用端點時間軸（需 ForcedAligner／SRT）"),
    (TIMESTAMP_SILENCE, "強制 FFmpeg 靜音切段（適用 llama-server）"),
)
_RESPONSE_FORMAT_LABELS = (
    (FORMAT_AUTO, "自動（verbose_json → srt）"),
    (FORMAT_VERBOSE_JSON, "verbose_json"),
    (FORMAT_SRT, "srt"),
    (FORMAT_JSON, "json（純文字＋靜音切段）"),
)


class RemoteLLMProfilesWidget(QWidget):
    """Two-pane editor for remote OpenAI-compatible profiles with memory-only Session Keys."""

    profiles_changed = Signal()

    def __init__(self, config_manager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._config = config_manager
        self._profiles = {p.get("id", ""): p for p in list_profiles(config_manager)}
        self._selected_id = ""
        self._session_key_dirty = False
        self._loading_key = False

        self._build_ui()
        self._reload_list(select_first=True)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Left list
        left = CardFrame("遠端 API 設定檔")
        left.setFixedWidth(220)
        self._list = QListWidget(left)
        self._list.currentRowChanged.connect(self._on_select)
        left.body_layout.addWidget(self._list, 1)

        lbtns = QHBoxLayout()
        new_btn = QPushButton("新增", left)
        new_btn.clicked.connect(self._new_profile)
        lbtns.addWidget(new_btn)
        del_btn = QPushButton("刪除", left)
        del_btn.setProperty("variant", "danger")
        del_btn.clicked.connect(self._delete_profile)
        lbtns.addWidget(del_btn)
        left.body_layout.addLayout(lbtns)
        root.addWidget(left)

        # Right form
        right = CardFrame("設定檔內容")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        self._edits: Dict[str, QLineEdit] = {}
        rows = (
            ("name", "名稱", "", False),
            ("base_url", "Base URL", "OpenAI 相容端點，貼上 /chat/completions 也可以。", True),
            ("model", "模型名稱", "例如 provider/model-name。", True),
            ("api_key_env", "API Key 環境變數", "只存變數名稱，金鑰本身不會寫入 config.json。", True),
            ("proxy", "Proxy", "可留空；本機位址會自動略過。", True),
            ("max_workers", "並發數", "預設 3。", True),
        )
        for r, (key, label, hint, mono) in enumerate(rows):
            grid.addWidget(role_label(label, "muted"), r * 2, 0)
            ed = QLineEdit(right)
            if mono:
                ed.setProperty("mono", True)
            if key == "max_workers":
                ed.setText("3")
            grid.addWidget(ed, r * 2, 1)
            self._edits[key] = ed
            if hint:
                grid.addWidget(role_label(hint, "micro", True), r * 2 + 1, 1)

        sk_row = len(rows) * 2
        grid.addWidget(role_label("Session API Key", "muted"), sk_row, 0)
        sk_box = QWidget(right)
        sk_l = QHBoxLayout(sk_box)
        sk_l.setContentsMargins(0, 0, 0, 0)
        sk_l.setSpacing(6)
        self._session_key_edit = QLineEdit(sk_box)
        self._session_key_edit.setEchoMode(QLineEdit.Password)
        self._session_key_edit.textChanged.connect(self._on_session_key_edited)
        sk_l.addWidget(self._session_key_edit, 1)
        self._session_key_status = role_label("", "muted")
        sk_l.addWidget(self._session_key_status)
        clr_btn = QPushButton("清除", sk_box)
        clr_btn.setProperty("variant", "ghost")
        clr_btn.clicked.connect(self._clear_session_key)
        sk_l.addWidget(clr_btn)
        grid.addWidget(sk_box, sk_row, 1)
        grid.addWidget(
            role_label("此欄優先於環境變數；僅保留在記憶體，關閉程式即失效。", "micro", True),
            sk_row + 1,
            1,
        )
        grid.setColumnStretch(1, 1)

        right.body_layout.addLayout(grid)
        right.body_layout.addStretch(1)

        save_row = QHBoxLayout()
        save_row.addStretch(1)
        save_btn = QPushButton("儲存設定檔", right)
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self._save)
        save_row.addWidget(save_btn)
        right.body_layout.addLayout(save_row)
        root.addWidget(right, 1)

    def reload(self) -> None:
        self._profiles = {p.get("id", ""): p for p in list_profiles(self._config)}
        self._reload_list(select_first=not bool(self._selected_id))

    def _reload_list(self, select_first: bool = False) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        ids = list(self._profiles)
        for pid in ids:
            self._list.addItem(self._profiles[pid].get("name", pid))
        self._list.blockSignals(False)
        if select_first and ids:
            self._list.setCurrentRow(0)
            self._load_profile(ids[0])
        elif self._selected_id in ids:
            self._list.setCurrentRow(ids.index(self._selected_id))
        else:
            self._clear_form()

    def _on_select(self, row: int) -> None:
        ids = list(self._profiles)
        if 0 <= row < len(ids):
            self._load_profile(ids[row])

    def _load_profile(self, pid: str) -> None:
        self._selected_id = pid
        profile = self._profiles.get(pid, {})
        for key, ed in self._edits.items():
            ed.setText(str(profile.get(key, "") or ""))
        if not self._edits["max_workers"].text().strip():
            self._edits["max_workers"].setText("3")
        self._loading_key = True
        try:
            self._session_key_edit.setText("")
        finally:
            self._loading_key = False
        self._session_key_dirty = False
        self._session_key_status.setText("已設定 (僅本次執行)" if SESSION_KEYS.is_set(pid) else "")

    def _clear_form(self) -> None:
        self._selected_id = ""
        for ed in self._edits.values():
            ed.setText("")
        self._edits["max_workers"].setText("3")
        self._loading_key = True
        try:
            self._session_key_edit.setText("")
        finally:
            self._loading_key = False
        self._session_key_dirty = False
        self._session_key_status.setText("")

    def _on_session_key_edited(self) -> None:
        if not self._loading_key:
            self._session_key_dirty = True

    def _clear_session_key(self) -> None:
        if self._selected_id:
            SESSION_KEYS.set(self._selected_id, "")
        self._loading_key = True
        try:
            self._session_key_edit.setText("")
        finally:
            self._loading_key = False
        self._session_key_dirty = False
        self._session_key_status.setText("")

    def _new_profile(self) -> None:
        pid = new_profile_id()
        self._profiles[pid] = {"id": pid, "name": f"Profile {len(self._profiles) + 1}"}
        self._selected_id = pid
        self._reload_list()
        self._load_profile(pid)

    def _delete_profile(self) -> None:
        if not self._selected_id:
            return
        name = self._profiles[self._selected_id].get("name", self._selected_id)
        if QMessageBox.question(self, "刪除設定檔", f"確定刪除「{name}」？") != QMessageBox.Yes:
            return
        delete_profile(self._config, self._selected_id)
        del self._profiles[self._selected_id]
        self._selected_id = ""
        self._reload_list(select_first=True)
        self.profiles_changed.emit()

    def _save(self) -> None:
        name = self._edits["name"].text().strip()
        base_url = self._edits["base_url"].text().strip()
        model = self._edits["model"].text().strip()
        if not (name and base_url and model):
            QMessageBox.warning(self, "缺少欄位", "名稱、Base URL 與模型皆為必填。")
            return

        profile = {"id": self._selected_id or new_profile_id()}
        for key, ed in self._edits.items():
            profile[key] = ed.text().strip()
        pid = upsert_profile(self._config, profile)

        if self._session_key_dirty:
            SESSION_KEYS.set(pid, self._session_key_edit.text())
            self._session_key_dirty = False
        self._session_key_status.setText("已設定 (僅本次執行)" if SESSION_KEYS.is_set(pid) else "")

        if not self._config.get("llm.active_profile_id", ""):
            set_active_profile(self._config, pid)

        self._selected_id = pid
        self._profiles[pid] = next(
            (p for p in list_profiles(self._config) if p.get("id") == pid),
            profile,
        )
        self._reload_list()
        self.profiles_changed.emit()


class RemoteLLMDialog(QDialog):
    """Modal wrapper around :class:`RemoteLLMProfilesWidget`."""

    def __init__(self, config_manager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("LLM 遠端 API 設定檔")
        self.resize(780, 520)
        vl = QVBoxLayout(self)
        self.editor = RemoteLLMProfilesWidget(config_manager, self)
        vl.addWidget(self.editor, 1)
        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("關閉", self)
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        vl.addLayout(close_row)


class SettingsPage(QWidget):
    """Unified settings hub: Tools & Dirs, LLM Server & Remote API, ASR Engines, UI Prefs."""

    open_wizard_requested = Signal()
    settings_changed = Signal()
    llm_dir_changed = Signal(str)
    whisper_dir_changed = Signal()
    tools_changed = Signal()
    reduce_motion_changed = Signal(bool)

    _sig_tool_checked = Signal(str, bool, str)
    _sig_asr_probed = Signal(bool, list, str)

    def __init__(
        self,
        config_manager,
        tool_manager: ToolManager,
        theme_manager: ThemeManager,
        model_dir: Path,
        whisper_model_dir: Path,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config_manager
        self._tools = tool_manager
        self._theme = theme_manager
        self._model_dir = Path(model_dir)
        self._whisper_dir = Path(whisper_model_dir)
        self._loading = False
        self._probing_asr = False

        self._sig_tool_checked.connect(self._on_tool_checked)
        self._sig_asr_probed.connect(self._on_asr_probed)

        self._build_ui()
        self.load_from_config()

    def select_tab(self, index: int) -> None:
        if 0 <= index < self.tabs.count():
            self.tabs.setCurrentIndex(index)

    def on_surface_shown(self) -> None:
        self.load_from_config()

    # ------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        ht = QVBoxLayout()
        ht.setSpacing(2)
        ht.addWidget(role_label("引擎與設定", "display"))
        ht.addWidget(role_label("集中管理外部執行檔、模型目錄、LLM／ASR 詳細參數與介面偏好。", "muted"))
        hdr.addLayout(ht, 1)

        wiz_btn = QPushButton("開啟首次設定精靈", self)
        wiz_btn.setProperty("variant", "primary")
        wiz_btn.setCursor(Qt.PointingHandCursor)
        wiz_btn.clicked.connect(self.open_wizard_requested.emit)
        hdr.addWidget(wiz_btn)
        root.addLayout(hdr)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_tools_tab(), "外部工具與目錄")
        self.tabs.addTab(self._build_llm_tab(), "LLM 與遠端 API")
        self.tabs.addTab(self._build_asr_tab(), "ASR 轉錄引擎")
        self.tabs.addTab(self._build_ui_tab(), "介面偏好")
        root.addWidget(self.tabs, 1)

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        sc = QScrollArea(self)
        sc.setWidgetResizable(True)
        sc.setWidget(inner)
        return sc

    # ------------------------------------------------------- Tab 0: Tools & Dirs
    def _build_tools_tab(self) -> QWidget:
        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setContentsMargins(14, 14, 14, 14)
        vl.setSpacing(12)

        # Tool cards grid (2x2)
        tools_card = CardFrame("外部執行檔", "留空可自動偵測 PATH 或預設工具目錄；點擊「檢查」會實際執行該工具的探測命令。")
        tg = QGridLayout()
        tg.setHorizontalSpacing(12)
        tg.setVerticalSpacing(10)

        self._tool_edits: Dict[str, QLineEdit] = {}
        self._tool_badges: Dict[str, tuple] = {}
        labels = {
            "llama-server": "llama-server（llama.cpp LLM / ASR / 漫畫）",
            "inferzero": "inferzero / serverz（Intel GPU LLM / ASR）",
            "whisper-cli": "whisper-cli（本機語音轉錄）",
            "ffmpeg": "FFmpeg（影音轉碼與靜音切段）",
            "ffprobe": "ffprobe（媒體長度探測）",
        }
        for idx, name in enumerate(TOOL_NAMES):
            card = CardFrame(labels[name], inset=True, padding=10)
            badge = badge_label("未檢查", "warn")
            if card.header_trailing is not None:
                card.header_trailing.addWidget(badge)

            ed = QLineEdit(card)
            ed.setProperty("mono", True)
            ed.setPlaceholderText("留空使用自動偵測 / PATH")
            ed.editingFinished.connect(lambda n=name: self._apply_tool_path(n))
            card.body_layout.addWidget(ed)

            row = QHBoxLayout()
            status_lbl = role_label("", "micro", True)
            row.addWidget(status_lbl, 1)
            br = QPushButton("瀏覽…", card)
            br.setProperty("variant", "ghost")
            br.clicked.connect(lambda _c=False, n=name: self._browse_tool(n))
            row.addWidget(br)
            chk = QPushButton("檢查", card)
            chk.clicked.connect(lambda _c=False, n=name: self._check_tool(n))
            row.addWidget(chk)
            card.body_layout.addLayout(row)

            tg.addWidget(card, idx // 2, idx % 2)
            self._tool_edits[name] = ed
            self._tool_badges[name] = (badge, status_lbl)

        tools_card.body_layout.addLayout(tg)
        vl.addWidget(tools_card)

        # Model directories
        dirs_card = CardFrame("模型目錄", "支援放在任意硬碟；修改後會立即重新掃描。")
        dg = QGridLayout()
        dg.setHorizontalSpacing(10)
        dg.setVerticalSpacing(8)

        dg.addWidget(role_label("GGUF 文字模型目錄", "muted"), 0, 0)
        self._llm_dir_edit = QLineEdit(dirs_card)
        self._llm_dir_edit.setProperty("mono", True)
        self._llm_dir_edit.editingFinished.connect(self._apply_llm_dir)
        dg.addWidget(self._llm_dir_edit, 0, 1)
        b1 = QPushButton("瀏覽…", dirs_card)
        b1.setProperty("variant", "ghost")
        b1.clicked.connect(self._browse_llm_dir)
        dg.addWidget(b1, 0, 2)

        dg.addWidget(role_label("Whisper GGML 目錄", "muted"), 1, 0)
        self._whisper_dir_edit = QLineEdit(dirs_card)
        self._whisper_dir_edit.setProperty("mono", True)
        self._whisper_dir_edit.editingFinished.connect(self._apply_whisper_dir)
        dg.addWidget(self._whisper_dir_edit, 1, 1)
        b2 = QPushButton("瀏覽…", dirs_card)
        b2.setProperty("variant", "ghost")
        b2.clicked.connect(self._browse_whisper_dir)
        dg.addWidget(b2, 1, 2)
        dg.setColumnStretch(1, 1)
        dirs_card.body_layout.addLayout(dg)
        vl.addWidget(dirs_card)
        vl.addStretch(1)
        return self._wrap_scroll(inner)

    # ------------------------------------------------------- Tab 1: LLM + Remote
    def _build_llm_tab(self) -> QWidget:
        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setContentsMargins(14, 14, 14, 14)
        vl.setSpacing(12)

        engine_card = CardFrame(
            "本機 LLM 引擎",
            "每台機器擇一；切換後需重新啟動 LLM 伺服器。",
        )
        engine_row = QHBoxLayout()
        self._llm_backend_seg = SegmentedControl(
            (
                (BACKEND_LLAMA_CPP, "llama.cpp Vulkan"),
                (BACKEND_INFERZERO, "inferzero"),
            ),
            initial=current_server_backend(self._config),
            parent=engine_card,
        )
        self._llm_backend_seg.value_changed.connect(self._on_llm_backend_changed)
        engine_row.addWidget(self._llm_backend_seg)
        engine_row.addStretch(1)
        engine_card.body_layout.addLayout(engine_row)
        self._llm_engine_hint = role_label("", "micro", True)
        engine_card.body_layout.addWidget(self._llm_engine_hint)
        vl.addWidget(engine_card)

        local_card = CardFrame(
            "本地 LLM 效能與進階參數",
            "套用變更後將於下次啟動或重啟 LLM 伺服器時生效。",
        )
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(8)

        g.addWidget(role_label("綁定 Host", "muted"), 0, 0)
        self._srv_host_edit = QLineEdit(local_card)
        self._srv_host_edit.setProperty("mono", True)
        g.addWidget(self._srv_host_edit, 0, 1)

        g.addWidget(role_label("GPU 層數 (-ngl)", "muted"), 0, 2)
        self._srv_ngl_spin = QSpinBox(local_card)
        self._srv_ngl_spin.setRange(0, 999)
        g.addWidget(self._srv_ngl_spin, 0, 3)

        g.addWidget(role_label("上下文大小 (-c)", "muted"), 1, 0)
        self._srv_ctx_combo = QComboBox(local_card)
        for v in CONTEXT_SIZE_OPTIONS:
            self._srv_ctx_combo.addItem(str(v), v)
        g.addWidget(self._srv_ctx_combo, 1, 1)

        g.addWidget(role_label("批次大小 (-b)", "muted"), 1, 2)
        self._srv_batch_spin = QSpinBox(local_card)
        self._srv_batch_spin.setRange(32, 8192)
        g.addWidget(self._srv_batch_spin, 1, 3)

        g.addWidget(role_label("並發槽 (-np)", "muted"), 2, 0)
        self._srv_parallel_spin = QSpinBox(local_card)
        self._srv_parallel_spin.setRange(1, 16)
        g.addWidget(self._srv_parallel_spin, 2, 1)

        g.addWidget(role_label("KV 快取 K / V", "muted"), 2, 2)
        kv_box = QWidget(local_card)
        kv_l = QHBoxLayout(kv_box)
        kv_l.setContentsMargins(0, 0, 0, 0)
        kv_l.setSpacing(6)
        self._srv_kv_k = QComboBox(kv_box)
        self._srv_kv_k.addItems(["f16", "q8_0", "q4_0"])
        self._srv_kv_v = QComboBox(kv_box)
        self._srv_kv_v.addItems(["f16", "q8_0", "q4_0"])
        kv_l.addWidget(self._srv_kv_k)
        kv_l.addWidget(self._srv_kv_v)
        g.addWidget(kv_box, 2, 3)

        self._srv_flash_check = QCheckBox("啟用 FlashAttention (--flash-attn)", local_card)
        g.addWidget(self._srv_flash_check, 3, 0, 1, 2)
        self._srv_cont_check = QCheckBox("啟用 Continuous Batching", local_card)
        g.addWidget(self._srv_cont_check, 3, 2, 1, 2)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        local_card.body_layout.addLayout(g)

        self._dflash_sec = CollapsibleSection("DFlash 推測解碼與多模態 Projector", expanded=False, parent=local_card)
        dg = QGridLayout()
        dg.setHorizontalSpacing(10)
        dg.setVerticalSpacing(6)
        self._dflash_enable_check = QCheckBox("啟用 DFlash（會強制開啟 --flash-attn）", self._dflash_sec)
        dg.addWidget(self._dflash_enable_check, 0, 0, 1, 3)

        dg.addWidget(role_label("Draft GGUF", "muted"), 1, 0)
        self._dflash_path_edit = QLineEdit(self._dflash_sec)
        self._dflash_path_edit.setProperty("mono", True)
        dg.addWidget(self._dflash_path_edit, 1, 1)
        df_br = QPushButton("瀏覽…", self._dflash_sec)
        df_br.setProperty("variant", "ghost")
        df_br.clicked.connect(lambda: self._browse_gguf_into(self._dflash_path_edit, "選擇 DFlash Draft 模型"))
        dg.addWidget(df_br, 1, 2)
        self._dflash_btn = df_br

        dg.addWidget(role_label("N max", "muted"), 2, 0)
        self._dflash_nmax_spin = QSpinBox(self._dflash_sec)
        self._dflash_nmax_spin.setRange(1, 15)
        dg.addWidget(self._dflash_nmax_spin, 2, 1)

        dg.addWidget(role_label("mmproj GGUF", "muted"), 3, 0)
        self._srv_mmproj_edit = QLineEdit(self._dflash_sec)
        self._srv_mmproj_edit.setProperty("mono", True)
        dg.addWidget(self._srv_mmproj_edit, 3, 1)
        mm_br = QPushButton("瀏覽…", self._dflash_sec)
        mm_br.setProperty("variant", "ghost")
        mm_br.clicked.connect(lambda: self._browse_gguf_into(self._srv_mmproj_edit, "選擇 mmproj 模型"))
        dg.addWidget(mm_br, 3, 2)
        self._srv_mmproj_btn = mm_br
        dg.setColumnStretch(1, 1)
        self._dflash_sec.body_layout.addLayout(dg)
        local_card.body_layout.addWidget(self._dflash_sec)

        self._inferzero_card = CardFrame(
            "inferzero 進階參數",
            "只對 inferzero 生效；llama.cpp 會忽略這些設定。",
        )
        ig = QGridLayout()
        ig.setHorizontalSpacing(12)
        ig.setVerticalSpacing(8)
        ig.addWidget(role_label("GPU 數量 (--gpus)", "muted"), 0, 0)
        self._inf_gpus_spin = QSpinBox(self._inferzero_card)
        self._inf_gpus_spin.setRange(1, 64)
        ig.addWidget(self._inf_gpus_spin, 0, 1)
        ig.addWidget(role_label("記憶體策略 (--fit)", "muted"), 0, 2)
        self._inf_fit_combo = QComboBox(self._inferzero_card)
        for code in ("auto", "speed", "context", "weights"):
            self._inf_fit_combo.addItem(code, code)
        ig.addWidget(self._inf_fit_combo, 0, 3)

        ig.addWidget(role_label("預算 GiB (--budget)", "muted"), 1, 0)
        self._inf_budget_edit = QLineEdit(self._inferzero_card)
        self._inf_budget_edit.setProperty("mono", True)
        self._inf_budget_edit.setPlaceholderText("0 = 不指定（改用 --fit）")
        ig.addWidget(self._inf_budget_edit, 1, 1)
        ig.addWidget(role_label("NPU (--npu)", "muted"), 1, 2)
        self._inf_npu_combo = QComboBox(self._inferzero_card)
        for label, code in (("跟隨預設", ""), ("on", "on"), ("off", "off"), ("force", "force")):
            self._inf_npu_combo.addItem(label, code)
        ig.addWidget(self._inf_npu_combo, 1, 3)

        ig.addWidget(role_label("Expert cache GiB", "muted"), 2, 0)
        self._inf_expert_edit = QLineEdit(self._inferzero_card)
        self._inf_expert_edit.setProperty("mono", True)
        ig.addWidget(self._inf_expert_edit, 2, 1)
        ig.addWidget(role_label("Prefix cache GiB", "muted"), 2, 2)
        self._inf_prefix_edit = QLineEdit(self._inferzero_card)
        self._inf_prefix_edit.setProperty("mono", True)
        ig.addWidget(self._inf_prefix_edit, 2, 3)

        self._inf_fast_check = QCheckBox("Fast mode (--fast)", self._inferzero_card)
        ig.addWidget(self._inf_fast_check, 3, 0, 1, 2)
        self._inf_no_prefix_check = QCheckBox("停用 prefix cache", self._inferzero_card)
        ig.addWidget(self._inf_no_prefix_check, 3, 2, 1, 2)

        ig.addWidget(role_label("額外參數", "muted"), 4, 0)
        self._inf_extra_edit = QPlainTextEdit(self._inferzero_card)
        self._inf_extra_edit.setProperty("mono", True)
        self._inf_extra_edit.setPlaceholderText("每行一個參數；未知參數會讓 serverz 直接退出")
        self._inf_extra_edit.setFixedHeight(64)
        ig.addWidget(self._inf_extra_edit, 4, 1, 1, 3)
        ig.setColumnStretch(1, 1)
        ig.setColumnStretch(3, 1)
        self._inferzero_card.body_layout.addLayout(ig)
        vl.addWidget(self._inferzero_card)

        # Backend-agnostic: both llama-server and serverz understand
        # chat_template_kwargs.enable_thinking, and Qwen3.5/Gemma 4 otherwise
        # burn hundreds of tokens on reasoning before translating anything.
        self._disable_thinking_check = QCheckBox(
            "翻譯時停用 thinking（推理）— 快很多，但不會先分析文意", local_card)
        self._disable_thinking_check.setToolTip(
            "只影響本機翻譯請求，毋須重啟 LLM 伺服器。\n"
            "Qwen3.5 / Gemma 4 預設會先思考；停用後直接輸出 YAML。")
        local_card.body_layout.addWidget(self._disable_thinking_check)

        srow = QHBoxLayout()
        srow.addStretch(1)
        save_llm_btn = QPushButton("儲存本地伺服器參數", local_card)
        save_llm_btn.setProperty("variant", "primary")
        save_llm_btn.clicked.connect(self._save_llm_params)
        srow.addWidget(save_llm_btn)
        local_card.body_layout.addLayout(srow)
        vl.addWidget(local_card)

        self.remote_profiles_widget = RemoteLLMProfilesWidget(self._config, inner)
        self.remote_profiles_widget.profiles_changed.connect(self.settings_changed.emit)
        vl.addWidget(self.remote_profiles_widget)
        return self._wrap_scroll(inner)

    # ------------------------------------------------------- Tab 2: ASR Settings
    def _build_asr_tab(self) -> QWidget:
        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setContentsMargins(14, 14, 14, 14)
        vl.setSpacing(12)

        be_card = CardFrame("預設轉錄引擎")
        self._asr_backend_seg = SegmentedControl(
            (
                (BACKEND_WHISPER_CLI, "whisper.cpp（本機 CLI）"),
                (BACKEND_QWEN3_ASR_API, "Qwen3-ASR / OpenAI 相容 API"),
            ),
            initial=current_asr_backend(self._config),
            parent=be_card,
        )
        self._asr_backend_seg.value_changed.connect(self._on_asr_backend_changed)
        be_card.body_layout.addWidget(self._asr_backend_seg)
        vl.addWidget(be_card)

        # OpenAI / Qwen3-ASR API card
        api_card = CardFrame(
            "Qwen3-ASR / OpenAI 相容端點設定",
            "適用於本地 ASR 伺服器（8081）、qwen3-asr.cpp、qwen-asr-serve 或遠端相容服務。",
        )
        ag = QGridLayout()
        ag.setHorizontalSpacing(10)
        ag.setVerticalSpacing(8)

        ag.addWidget(role_label("Base URL", "muted"), 0, 0)
        self._asr_base_url_edit = QLineEdit(api_card)
        self._asr_base_url_edit.setProperty("mono", True)
        self._asr_base_url_edit.editingFinished.connect(self._save_asr_settings)
        ag.addWidget(self._asr_base_url_edit, 0, 1)

        ag.addWidget(role_label("模型名稱", "muted"), 1, 0)
        m_box = QWidget(api_card)
        ml = QHBoxLayout(m_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        self._asr_model_combo = QComboBox(m_box)
        self._asr_model_combo.setEditable(True)
        self._asr_model_combo.setProperty("mono", True)
        self._asr_model_combo.currentTextChanged.connect(self._save_asr_settings)
        ml.addWidget(self._asr_model_combo, 1)
        self._asr_probe_btn = QPushButton("測試連線", m_box)
        self._asr_probe_btn.clicked.connect(self._test_asr_connection)
        ml.addWidget(self._asr_probe_btn)
        ag.addWidget(m_box, 1, 1)

        ag.addWidget(role_label("時間軸模式", "muted"), 2, 0)
        self._asr_ts_combo = QComboBox(api_card)
        for code, lbl in _TIMESTAMP_MODE_LABELS:
            self._asr_ts_combo.addItem(lbl, code)
        self._asr_ts_combo.currentIndexChanged.connect(self._save_asr_settings)
        ag.addWidget(self._asr_ts_combo, 2, 1)

        ag.addWidget(role_label("回傳格式", "muted"), 3, 0)
        self._asr_fmt_combo = QComboBox(api_card)
        for code, lbl in _RESPONSE_FORMAT_LABELS:
            self._asr_fmt_combo.addItem(lbl, code)
        self._asr_fmt_combo.currentIndexChanged.connect(self._save_asr_settings)
        ag.addWidget(self._asr_fmt_combo, 3, 1)

        ag.addWidget(role_label("API Key 環境變數", "muted"), 4, 0)
        self._asr_key_env_edit = QLineEdit(api_card)
        self._asr_key_env_edit.setProperty("mono", True)
        self._asr_key_env_edit.editingFinished.connect(self._save_asr_settings)
        ag.addWidget(self._asr_key_env_edit, 4, 1)

        ag.addWidget(role_label("Session Key", "muted"), 5, 0)
        sk_w = QWidget(api_card)
        sk_l = QHBoxLayout(sk_w)
        sk_l.setContentsMargins(0, 0, 0, 0)
        sk_l.setSpacing(6)
        self._asr_sk_edit = QLineEdit(sk_w)
        self._asr_sk_edit.setEchoMode(QLineEdit.Password)
        self._asr_sk_edit.textChanged.connect(self._on_asr_session_key_edited)
        sk_l.addWidget(self._asr_sk_edit, 1)
        self._asr_sk_status = role_label("", "muted")
        sk_l.addWidget(self._asr_sk_status)
        sk_clr = QPushButton("清除", sk_w)
        sk_clr.setProperty("variant", "ghost")
        sk_clr.clicked.connect(self._clear_asr_session_key)
        sk_l.addWidget(sk_clr)
        ag.addWidget(sk_w, 5, 1)
        ag.setColumnStretch(1, 1)
        api_card.body_layout.addLayout(ag)

        self._asr_probe_status = StatusLine("尚未測試", "idle")
        api_card.body_layout.addWidget(self._asr_probe_status)

        self._asr_adv = CollapsibleSection("進階 API 與 FFmpeg 靜音切段參數", expanded=False, parent=api_card)
        adg = QGridLayout()
        adg.setHorizontalSpacing(10)
        adg.setVerticalSpacing(6)
        self._asr_chunk_edit = QLineEdit(self._asr_adv)
        self._asr_timeout_edit = QLineEdit(self._asr_adv)
        self._asr_noise_edit = QLineEdit(self._asr_adv)
        self._asr_sil_dur_edit = QLineEdit(self._asr_adv)
        self._asr_max_seg_edit = QLineEdit(self._asr_adv)
        for ed in (
            self._asr_chunk_edit, self._asr_timeout_edit, self._asr_noise_edit,
            self._asr_sil_dur_edit, self._asr_max_seg_edit,
        ):
            ed.setProperty("mono", True)
            ed.editingFinished.connect(self._save_asr_settings)

        adg.addWidget(role_label("分段上限（秒）", "muted"), 0, 0)
        adg.addWidget(self._asr_chunk_edit, 0, 1)
        adg.addWidget(role_label("每請求逾時（秒）", "muted"), 0, 2)
        adg.addWidget(self._asr_timeout_edit, 0, 3)

        adg.addWidget(role_label("靜音門檻（dB）", "muted"), 1, 0)
        adg.addWidget(self._asr_noise_edit, 1, 1)
        adg.addWidget(role_label("最短靜音（秒）", "muted"), 1, 2)
        adg.addWidget(self._asr_sil_dur_edit, 1, 3)

        adg.addWidget(role_label("單句上限（秒）", "muted"), 2, 0)
        adg.addWidget(self._asr_max_seg_edit, 2, 1)
        adg.addWidget(role_label("上傳音訊格式", "muted"), 2, 2)
        self._asr_upload_combo = QComboBox(self._asr_adv)
        self._asr_upload_combo.addItems([UPLOAD_WAV, UPLOAD_FLAC])
        self._asr_upload_combo.currentIndexChanged.connect(self._save_asr_settings)
        adg.addWidget(self._asr_upload_combo, 2, 3)

        adg.addWidget(role_label("Proxy（非本機）", "muted"), 3, 0)
        self._asr_proxy_edit = QLineEdit(self._asr_adv)
        self._asr_proxy_edit.setProperty("mono", True)
        self._asr_proxy_edit.editingFinished.connect(self._save_asr_settings)
        adg.addWidget(self._asr_proxy_edit, 3, 1, 1, 3)
        adg.setColumnStretch(1, 1)
        adg.setColumnStretch(3, 1)
        self._asr_adv.body_layout.addLayout(adg)
        api_card.body_layout.addWidget(self._asr_adv)
        vl.addWidget(api_card)

        # Local ASR server advanced params
        asr_srv_card = CardFrame("本地 ASR 伺服器進階參數（Qwen3-ASR llama-server）")
        asg = QGridLayout()
        asg.setHorizontalSpacing(10)
        asg.setVerticalSpacing(8)
        asg.addWidget(role_label("Host", "muted"), 0, 0)
        self._asr_srv_host_edit = QLineEdit(asr_srv_card)
        self._asr_srv_host_edit.setProperty("mono", True)
        asg.addWidget(self._asr_srv_host_edit, 0, 1)
        asg.addWidget(role_label("模型別名", "muted"), 0, 2)
        self._asr_srv_alias_edit = QLineEdit(asr_srv_card)
        self._asr_srv_alias_edit.setProperty("mono", True)
        asg.addWidget(self._asr_srv_alias_edit, 0, 3)

        asg.addWidget(role_label("GPU 層數", "muted"), 1, 0)
        self._asr_srv_ngl_spin = QSpinBox(asr_srv_card)
        self._asr_srv_ngl_spin.setRange(0, 999)
        asg.addWidget(self._asr_srv_ngl_spin, 1, 1)
        asg.addWidget(role_label("Context", "muted"), 1, 2)
        self._asr_srv_ctx_spin = QSpinBox(asr_srv_card)
        self._asr_srv_ctx_spin.setRange(512, 65536)
        self._asr_srv_ctx_spin.setSingleStep(512)
        asg.addWidget(self._asr_srv_ctx_spin, 1, 3)

        self._asr_srv_fa_check = QCheckBox("FlashAttention (--flash-attn)", asr_srv_card)
        asg.addWidget(self._asr_srv_fa_check, 2, 0, 1, 2)

        asg.addWidget(role_label("ASR 引擎", "muted"), 3, 0)
        self._asr_srv_backend_seg = SegmentedControl(
            (
                ("", "跟隨 LLM"),
                (BACKEND_LLAMA_CPP, "llama.cpp"),
                (BACKEND_INFERZERO, "inferzero"),
            ),
            initial=str(self._config.get("asr_server.backend", "") or ""),
            parent=asr_srv_card,
        )
        self._asr_srv_backend_seg.value_changed.connect(
            self._on_asr_srv_backend_changed)
        asg.addWidget(self._asr_srv_backend_seg, 3, 1, 1, 3)

        asg.addWidget(role_label("ASR slots (inferzero)", "muted"), 4, 0)
        self._asr_srv_slots_spin = QSpinBox(asr_srv_card)
        self._asr_srv_slots_spin.setRange(1, 4)
        asg.addWidget(self._asr_srv_slots_spin, 4, 1)

        save_asr_srv_btn = QPushButton("儲存本地 ASR 參數", asr_srv_card)
        save_asr_srv_btn.clicked.connect(self._save_asr_settings)
        asg.addWidget(save_asr_srv_btn, 2, 3, Qt.AlignRight)
        asg.setColumnStretch(1, 1)
        asg.setColumnStretch(3, 1)
        asr_srv_card.body_layout.addLayout(asg)
        vl.addWidget(asr_srv_card)

        # whisper.cpp CLI card
        cli_card = CardFrame("whisper.cpp CLI 設定")
        cl = QVBoxLayout()
        t_row = QHBoxLayout()
        t_row.addWidget(role_label("執行緒數", "muted"))
        self._w_threads_slider = QSlider(Qt.Horizontal, cli_card)
        self._w_threads_slider.setRange(1, 16)
        self._w_threads_lbl = role_label("8", "mono")
        self._w_threads_slider.valueChanged.connect(
            lambda v: (self._w_threads_lbl.setText(str(v)), self._save_asr_settings())
        )
        t_row.addWidget(self._w_threads_slider, 1)
        t_row.addWidget(self._w_threads_lbl)
        cl.addLayout(t_row)

        self._w_chunk_check = QCheckBox(chunking_label(), cli_card)
        self._w_chunk_check.toggled.connect(self._save_asr_settings)
        cl.addWidget(self._w_chunk_check)
        cli_card.body_layout.addLayout(cl)
        vl.addWidget(cli_card)
        vl.addStretch(1)
        return self._wrap_scroll(inner)

    # ------------------------------------------------------- Tab 3: UI Prefs
    def _build_ui_tab(self) -> QWidget:
        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setContentsMargins(14, 14, 14, 14)
        vl.setSpacing(12)

        pref_card = CardFrame("外觀與工作站體驗")
        pl = pref_card.body_layout

        theme_row = QHBoxLayout()
        theme_row.addWidget(role_label("介面主題", "muted"))
        self._theme_seg = SegmentedControl(
            (("dark", "深色（預設）"), ("light", "淺色")),
            initial=self._theme.name,
            parent=pref_card,
        )
        self._theme_seg.value_changed.connect(self._on_theme_changed)
        theme_row.addWidget(self._theme_seg)
        theme_row.addStretch(1)
        pl.addLayout(theme_row)

        scale_row = QHBoxLayout()
        scale_row.addWidget(role_label("介面字體縮放", "muted"))
        self._scale_seg = SegmentedControl(
            (("0.9", "90%"), ("1.0", "100%"), ("1.1", "110%"), ("1.2", "120%")),
            initial=f"{self._theme.font_scale:.1f}",
            parent=pref_card,
        )
        self._scale_seg.value_changed.connect(self._on_font_scale_changed)
        scale_row.addWidget(self._scale_seg)
        scale_row.addStretch(1)
        pl.addLayout(scale_row)

        self._reduce_motion_check = QCheckBox("減少動態（以靜態標記取代旋轉動畫）", pref_card)
        self._reduce_motion_check.toggled.connect(self._on_ui_checks_changed)
        pl.addWidget(self._reduce_motion_check)

        self._notify_check = QCheckBox("背景長任務完成時顯示桌面通知", pref_card)
        self._notify_check.toggled.connect(self._on_ui_checks_changed)
        pl.addWidget(self._notify_check)

        vl.addWidget(pref_card)
        vl.addStretch(1)
        return self._wrap_scroll(inner)

    # ------------------------------------------------------- Load & Save
    def load_from_config(self) -> None:
        self._loading = True
        try:
            for name in TOOL_NAMES:
                self._tool_edits[name].setText(self._tools.configured_path(name))
                status = self._tools.check(name, self._tool_edits[name].text().strip() or None)
                self._render_tool_status(name, status.available, status.message)

            self._llm_dir_edit.setText(self._config.get("paths.model_dir", "") or str(self._model_dir))
            self._whisper_dir_edit.setText(self._config.get("whisper.model_dir", "") or str(self._whisper_dir))

            self._srv_host_edit.setText(str(self._config.get("server.host", "127.0.0.1")))
            self._srv_ngl_spin.setValue(int(self._config.get("server.gpu_layers", 99)))
            try:
                ctx_val = int(self._config.get("server.context_size", 16384))
            except (TypeError, ValueError):
                ctx_val = 16384
            idx = self._srv_ctx_combo.findData(ctx_val)
            if idx < 0:
                # A hand-edited or legacy value outside the preset list must
                # survive a load/save round trip instead of silently becoming
                # the combo's first entry (512).
                self._srv_ctx_combo.addItem(str(ctx_val), ctx_val)
                idx = self._srv_ctx_combo.count() - 1
            self._srv_ctx_combo.setCurrentIndex(idx)
            self._srv_batch_spin.setValue(int(self._config.get("server.batch_size", 512)))
            self._srv_parallel_spin.setValue(int(self._config.get("server.parallel", 3)))
            self._srv_kv_k.setCurrentText(str(self._config.get("server.cache_type_k", "q8_0")))
            self._srv_kv_v.setCurrentText(str(self._config.get("server.cache_type_v", "q8_0")))
            self._srv_flash_check.setChecked(bool(self._config.get("server.flash_attn", True)))
            self._srv_cont_check.setChecked(bool(self._config.get("server.cont_batching", True)))
            self._dflash_enable_check.setChecked(bool(self._config.get("server.dflash_enabled", False)))
            self._dflash_path_edit.setText(str(self._config.get("server.dflash_model_path", "") or ""))
            self._dflash_nmax_spin.setValue(int(self._config.get("server.dflash_n_max", 6)))
            self._srv_mmproj_edit.setText(str(self._config.get("server.mmproj_path", "") or ""))
            backend = current_server_backend(self._config)
            self._llm_backend_seg.set_value(backend)
            inf = self._config.get("server.inferzero", {})
            if not isinstance(inf, dict):
                inf = {}
            try:
                gpus = int(inf.get("gpus", 1))
            except (TypeError, ValueError):
                gpus = 1
            self._inf_gpus_spin.setValue(max(1, min(64, gpus)))
            fit_idx = self._inf_fit_combo.findData(inf.get("fit", "auto"))
            if fit_idx >= 0:
                self._inf_fit_combo.setCurrentIndex(fit_idx)
            npu_idx = self._inf_npu_combo.findData(inf.get("npu", "") or "")
            if npu_idx >= 0:
                self._inf_npu_combo.setCurrentIndex(npu_idx)
            self._inf_budget_edit.setText(str(inf.get("budget_gb", 0.0) or 0))
            self._inf_expert_edit.setText(str(inf.get("expert_cache_gb", 0.0) or 0))
            self._inf_prefix_edit.setText(str(inf.get("prefix_cache_gb", 0.0) or 0))
            self._inf_fast_check.setChecked(bool(inf.get("fast", False)))
            self._inf_no_prefix_check.setChecked(bool(inf.get("no_prefix_cache", False)))
            extra = inf.get("extra_args", [])
            if isinstance(extra, (list, tuple)):
                # One argument per line: an argument may itself contain spaces
                # (a Windows path, for example), so whitespace cannot be the
                # separator without corrupting it.
                self._inf_extra_edit.setPlainText(
                    "\n".join(str(item) for item in extra))
            else:
                self._inf_extra_edit.setPlainText("")
            self._disable_thinking_check.setChecked(
                bool(self._config.get("server.disable_thinking", False)))
            self._apply_llm_backend_visibility(backend)
            self.remote_profiles_widget.reload()

            self._asr_backend_seg.set_value(current_asr_backend(self._config))
            api_cfg = resolve_asr_api_config(self._config)
            self._asr_base_url_edit.setText(api_cfg.base_url)
            self._asr_model_combo.setCurrentText(api_cfg.model)
            ts_idx = self._asr_ts_combo.findData(api_cfg.timestamp_mode)
            if ts_idx >= 0:
                self._asr_ts_combo.setCurrentIndex(ts_idx)
            fmt_idx = self._asr_fmt_combo.findData(api_cfg.response_format)
            if fmt_idx >= 0:
                self._asr_fmt_combo.setCurrentIndex(fmt_idx)
            self._asr_key_env_edit.setText(api_cfg.api_key_env)
            self._asr_sk_edit.setText(ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID))
            self._asr_sk_status.setText(
                "已暫存於記憶體" if ASR_SESSION_KEYS.is_set(ASR_SESSION_KEY_ID) else ""
            )
            self._asr_chunk_edit.setText(str(api_cfg.chunk_seconds))
            self._asr_timeout_edit.setText(str(api_cfg.timeout_seconds))
            self._asr_noise_edit.setText(str(api_cfg.silence_noise_db))
            self._asr_sil_dur_edit.setText(str(api_cfg.silence_min_duration))
            self._asr_max_seg_edit.setText(str(api_cfg.max_segment_seconds))
            self._asr_upload_combo.setCurrentText(api_cfg.upload_format)
            self._asr_proxy_edit.setText(api_cfg.proxy or "")

            self._asr_srv_host_edit.setText(str(self._config.get("asr_server.host", "127.0.0.1")))
            self._asr_srv_alias_edit.setText(str(self._config.get("asr_server.model_alias", "qwen3-asr")))
            self._asr_srv_ngl_spin.setValue(int(self._config.get("asr_server.gpu_layers", 99)))
            self._asr_srv_ctx_spin.setValue(int(self._config.get("asr_server.context_size", 4096)))
            self._asr_srv_fa_check.setChecked(bool(self._config.get("asr_server.flash_attn", True)))
            self._asr_srv_backend_seg.set_value(
                str(self._config.get("asr_server.backend", "") or ""))
            try:
                asr_slots = int(self._config.get("asr_server.asr_slots", 1))
            except (TypeError, ValueError):
                asr_slots = 1
            self._asr_srv_slots_spin.setValue(max(1, min(4, asr_slots)))
            self._apply_asr_backend_visibility()

            w_threads = int(self._config.get("whisper.threads", 8))
            self._w_threads_slider.setValue(max(1, min(16, w_threads)))
            self._w_threads_lbl.setText(str(self._w_threads_slider.value()))
            self._w_chunk_check.setChecked(chunking_enabled(self._config))

            self._theme_seg.set_value(self._theme.name)
            self._scale_seg.set_value(f"{self._theme.font_scale:.1f}")
            self._reduce_motion_check.setChecked(bool(self._config.get("ui.reduce_motion", False)))
            self._notify_check.setChecked(bool(self._config.get("ui.notify_on_complete", True)))
        finally:
            self._loading = False

    def _browse_tool(self, name: str) -> None:
        filt = "Executable (*.exe);;All (*.*)" if os.name == "nt" else "All (*)"
        path, _ = QFileDialog.getOpenFileName(self, f"選擇 {name}", self._tool_edits[name].text(), filt)
        if path:
            self._tool_edits[name].setText(path)
            self._apply_tool_path(name)

    def _apply_tool_path(self, name: str) -> None:
        if self._loading:
            return
        val = self._tool_edits[name].text().strip()
        self._tools.set_path(name, val)
        status = self._tools.check(name, val or None)
        self._render_tool_status(name, status.available, status.message)
        self.tools_changed.emit()

    def _check_tool(self, name: str) -> None:
        val = self._tool_edits[name].text().strip()
        self._tools.set_path(name, val)
        badge, lbl = self._tool_badges[name]
        badge.setText("檢查中…")
        lbl.setText("執行探測命令…")

        def work():
            st = self._tools.check(name, val or None, probe=True)
            self._sig_tool_checked.emit(name, st.available, st.message)

        threading.Thread(target=work, daemon=True).start()

    def _on_tool_checked(self, name: str, available: bool, message: str) -> None:
        self._render_tool_status(name, available, message)
        self.tools_changed.emit()

    def _render_tool_status(self, name: str, available: bool, message: str) -> None:
        badge, lbl = self._tool_badges[name]
        badge.setText("可用" if available else "異常")
        badge.setProperty("badge", "ok" if available else "danger")
        repolish(badge)
        lbl.setText(message)

    def _browse_llm_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "選擇 GGUF 模型目錄", self._llm_dir_edit.text())
        if path:
            self._llm_dir_edit.setText(path)
            self._apply_llm_dir()

    def _apply_llm_dir(self) -> None:
        if self._loading:
            return
        val = self._llm_dir_edit.text().strip()
        if val:
            self._config.set("paths.model_dir", str(Path(val).expanduser()))
            self.llm_dir_changed.emit(val)

    def _browse_whisper_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "選擇 Whisper 模型目錄", self._whisper_dir_edit.text())
        if path:
            self._whisper_dir_edit.setText(path)
            self._apply_whisper_dir()

    def _apply_whisper_dir(self) -> None:
        if self._loading:
            return
        val = self._whisper_dir_edit.text().strip()
        if val:
            self._config.set("whisper.model_dir", str(Path(val).expanduser()))
            self.whisper_dir_changed.emit()

    def _browse_gguf_into(self, edit: QLineEdit, title: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, title, edit.text(), "GGUF (*.gguf);;All (*.*)")
        if path:
            edit.setText(path)

    def _on_llm_backend_changed(self, backend: str) -> None:
        if self._loading:
            return
        set_server_backend(self._config, backend)
        self._apply_llm_backend_visibility(backend)
        # The ASR engine may follow the LLM engine; keep its controls in sync
        # even when only the LLM selector was touched.
        self._apply_asr_backend_visibility()
        self.settings_changed.emit()

    def _apply_llm_backend_visibility(self, backend: str) -> None:
        llama = backend != BACKEND_INFERZERO
        for widget in (
            self._srv_ngl_spin, self._srv_batch_spin, self._srv_kv_k,
            self._srv_kv_v, self._srv_flash_check, self._srv_cont_check,
            self._dflash_enable_check, self._dflash_path_edit,
            self._dflash_nmax_spin, self._dflash_btn,
        ):
            widget.setEnabled(llama)
        # The multimodal projector is supported by both engines, so its row
        # stays editable (and visible) even though the DFlash switches around
        # it are llama.cpp-only.
        self._srv_mmproj_edit.setEnabled(True)
        self._srv_mmproj_btn.setEnabled(True)
        self._inferzero_card.setVisible(not llama)
        self._llm_engine_hint.setText(
            "llama.cpp Vulkan：通用 GGUF；KV 快取、FlashAttention 與 DFlash 皆可用。"
            if llama else
            "inferzero：僅 Intel GPU；模型限 Qwen3.5/3.6/3.8、Gemma 4、"
            "DeepSeek-V4.1 Flash 等；KV 快取與 FlashAttention 不適用。"
        )

    def _save_llm_params(self) -> None:
        def _non_negative(value: str) -> float:
            try:
                number = float(value.strip() or 0)
            except ValueError:
                return 0.0
            return number if number > 0 else 0.0

        extra = [
            line.strip()
            for line in self._inf_extra_edit.toPlainText().splitlines()
            if line.strip()
        ]
        set_config_values(
            self._config,
            {
                "server.backend": self._llm_backend_seg.value(),
                "server.inferzero": {
                    "gpus": self._inf_gpus_spin.value(),
                    "fit": self._inf_fit_combo.currentData() or "auto",
                    "budget_gb": _non_negative(self._inf_budget_edit.text()),
                    "fast": bool(self._inf_fast_check.isChecked()),
                    "npu": self._inf_npu_combo.currentData() or "",
                    "expert_cache_gb": _non_negative(self._inf_expert_edit.text()),
                    "prefix_cache_gb": _non_negative(self._inf_prefix_edit.text()),
                    "no_prefix_cache": bool(self._inf_no_prefix_check.isChecked()),
                    "extra_args": extra,
                },
                "server.host": self._srv_host_edit.text().strip() or "127.0.0.1",
                "server.gpu_layers": self._srv_ngl_spin.value(),
                "server.context_size": int(self._srv_ctx_combo.currentData() or 16384),
                "server.batch_size": self._srv_batch_spin.value(),
                "server.parallel": self._srv_parallel_spin.value(),
                "server.cache_type_k": self._srv_kv_k.currentText(),
                "server.cache_type_v": self._srv_kv_v.currentText(),
                "server.flash_attn": bool(self._srv_flash_check.isChecked()),
                "server.cont_batching": bool(self._srv_cont_check.isChecked()),
                "server.dflash_enabled": bool(self._dflash_enable_check.isChecked()),
                "server.dflash_model_path": self._dflash_path_edit.text().strip(),
                "server.dflash_n_max": self._dflash_nmax_spin.value(),
                "server.mmproj_path": self._srv_mmproj_edit.text().strip(),
                "server.disable_thinking": bool(
                    self._disable_thinking_check.isChecked()),
                "ui.max_workers": self._srv_parallel_spin.value(),
            },
        )
        self.settings_changed.emit()
        QMessageBox.information(self, "已儲存", "本地 LLM 伺服器參數已保存。")

    def _on_asr_srv_backend_changed(self, backend: str) -> None:
        if self._loading:
            return
        set_asr_local_backend(self._config, backend)
        self._apply_asr_backend_visibility()
        self.settings_changed.emit()

    def _apply_asr_backend_visibility(self) -> None:
        inferzero = current_asr_local_backend(self._config) == BACKEND_INFERZERO
        for widget in (
            self._asr_srv_ngl_spin, self._asr_srv_ctx_spin,
            self._asr_srv_fa_check,
        ):
            widget.setEnabled(not inferzero)
        self._asr_srv_slots_spin.setEnabled(inferzero)

    def _on_asr_backend_changed(self, backend: str) -> None:
        if self._loading:
            return
        set_asr_backend(self._config, backend)
        if backend == BACKEND_WHISPER_CLI:
            self._config.set("asr_server.mode", "whisper_cli")
        elif self._config.get("asr_server.mode", "local_server") == "whisper_cli":
            self._config.set("asr_server.mode", "local_server")
        self.settings_changed.emit()

    def _on_asr_session_key_edited(self) -> None:
        if self._loading:
            return
        ASR_SESSION_KEYS.set(ASR_SESSION_KEY_ID, self._asr_sk_edit.text())
        self._asr_sk_status.setText(
            "已暫存於記憶體" if ASR_SESSION_KEYS.is_set(ASR_SESSION_KEY_ID) else ""
        )

    def _clear_asr_session_key(self) -> None:
        self._loading = True
        try:
            self._asr_sk_edit.setText("")
        finally:
            self._loading = False
        ASR_SESSION_KEYS.set(ASR_SESSION_KEY_ID, "")
        self._asr_sk_status.setText("")

    def _collect_asr_dict(self) -> dict:
        def _int(ed: QLineEdit, default: int, lo: int, hi: int) -> int:
            try:
                return max(lo, min(hi, int(float(ed.text().strip()))))
            except ValueError:
                return default

        def _flt(ed: QLineEdit, default: float, lo: float, hi: float) -> float:
            try:
                return max(lo, min(hi, float(ed.text().strip())))
            except ValueError:
                return default

        return {
            "base_url": normalize_asr_base_url(self._asr_base_url_edit.text() or DEFAULT_API_BASE_URL),
            "model": self._asr_model_combo.currentText().strip() or DEFAULT_API_MODEL,
            "api_key_env": self._asr_key_env_edit.text().strip(),
            "proxy": self._asr_proxy_edit.text().strip(),
            "timeout_seconds": _int(self._asr_timeout_edit, DEFAULT_API_TIMEOUT_SECONDS, 10, 3600),
            "timestamp_mode": self._asr_ts_combo.currentData() or TIMESTAMP_AUTO,
            "response_format": self._asr_fmt_combo.currentData() or FORMAT_AUTO,
            "chunk_seconds": _int(self._asr_chunk_edit, DEFAULT_API_CHUNK_SECONDS, 30, 1200),
            "silence_noise_db": _flt(self._asr_noise_edit, DEFAULT_SILENCE_NOISE_DB, -60.0, -10.0),
            "silence_min_duration": _flt(self._asr_sil_dur_edit, DEFAULT_SILENCE_MIN_DURATION, 0.1, 5.0),
            "max_segment_seconds": _flt(self._asr_max_seg_edit, DEFAULT_MAX_SEGMENT_SECONDS, 5.0, 120.0),
            "upload_format": self._asr_upload_combo.currentText() or UPLOAD_WAV,
        }

    def _save_asr_settings(self) -> None:
        if self._loading:
            return
        set_config_values(
            self._config,
            {
                "whisper.qwen3_asr": self._collect_asr_dict(),
                "whisper.threads": self._w_threads_slider.value(),
                "asr_server.host": self._asr_srv_host_edit.text().strip() or "127.0.0.1",
                "asr_server.model_alias": self._asr_srv_alias_edit.text().strip() or "qwen3-asr",
                "asr_server.backend": self._asr_srv_backend_seg.value(),
                "asr_server.asr_slots": self._asr_srv_slots_spin.value(),
                "asr_server.gpu_layers": self._asr_srv_ngl_spin.value(),
                "asr_server.context_size": self._asr_srv_ctx_spin.value(),
                "asr_server.flash_attn": bool(self._asr_srv_fa_check.isChecked()),
            },
        )
        set_chunking_enabled(self._config, bool(self._w_chunk_check.isChecked()))
        self.settings_changed.emit()

    def _test_asr_connection(self) -> None:
        if self._probing_asr:
            return
        self._save_asr_settings()
        raw = self._collect_asr_dict()
        api_key = ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID)
        if not api_key and raw["api_key_env"]:
            api_key = os.environ.get(raw["api_key_env"], "")
        cfg = AsrApiConfig(
            base_url=raw["base_url"],
            model=raw["model"],
            api_key=api_key,
            api_key_env=raw["api_key_env"],
            proxy=raw["proxy"] or None,
            timeout_seconds=raw["timeout_seconds"],
            timestamp_mode=raw["timestamp_mode"],
            response_format=raw["response_format"],
            chunk_seconds=raw["chunk_seconds"],
            silence_noise_db=raw["silence_noise_db"],
            silence_min_duration=raw["silence_min_duration"],
            max_segment_seconds=raw["max_segment_seconds"],
            upload_format=raw["upload_format"],
        )
        self._probing_asr = True
        self._asr_probe_btn.setEnabled(False)
        self._asr_probe_status.set("busy", "測試連線中…")

        def work():
            try:
                ok, models, msg = probe_asr_endpoint(cfg)
            except Exception as exc:
                ok, models, msg = False, [], f"測試失敗：{type(exc).__name__}: {exc}"
            self._sig_asr_probed.emit(ok, models, msg)

        threading.Thread(target=work, daemon=True).start()

    def _on_asr_probed(self, ok: bool, models: list, msg: str) -> None:
        self._probing_asr = False
        self._asr_probe_btn.setEnabled(True)
        self._asr_probe_status.set("ok" if ok else "error", msg)
        if ok and models:
            cur = self._asr_model_combo.currentText().strip()
            self._asr_model_combo.blockSignals(True)
            self._asr_model_combo.clear()
            self._asr_model_combo.addItems(models)
            if cur:
                self._asr_model_combo.setCurrentText(cur)
            self._asr_model_combo.blockSignals(False)

    def _on_theme_changed(self, name: str) -> None:
        if self._loading:
            return
        self._theme.switch(name)
        self._config.set("ui.theme", name)
        self.settings_changed.emit()

    def _on_font_scale_changed(self, scale_str: str) -> None:
        if self._loading:
            return
        scale = float(scale_str)
        self._theme.set_font_scale(scale)
        self._config.set("ui.font_scale", scale)

    def _on_ui_checks_changed(self) -> None:
        if self._loading:
            return
        reduce_m = bool(self._reduce_motion_check.isChecked())
        notify = bool(self._notify_check.isChecked())
        set_config_values(
            self._config,
            {"ui.reduce_motion": reduce_m, "ui.notify_on_complete": notify},
        )
        self.reduce_motion_changed.emit(reduce_m)
