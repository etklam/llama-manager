"""Workstation Home Page — dual local LLM + ASR model control & quick launch."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from asr_target import (
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    current_asr_backend,
    probe_asr_endpoint,
    resolve_asr_api_config,
    set_asr_backend,
)
from llm_target import (
    MODE_LOCAL,
    MODE_REMOTE,
    active_profile,
    current_mode,
    list_profiles,
    set_active_profile,
    set_mode,
)
from manga.runtime import inspect_runtime
from server_backend import (
    ASR_BACKEND_FOLLOW,
    BACKEND_INFERZERO,
    BACKEND_LLAMA_CPP,
    current_asr_local_backend,
    current_server_backend,
    display_name,
    set_asr_local_backend,
    set_server_backend,
)
from server_service import (
    ManagedASRService,
    ManagedLLMService,
    PRESETS,
    detect_active_preset,
    release_workstation_memory,
    sample_system_telemetry,
    suggest_mmproj_for_model,
)
from ui_qt.theme import repolish
from ui_qt.widgets import (
    CardFrame,
    InlineBanner,
    MetricTile,
    SegmentedControl,
    StatusLine,
    badge_label,
    role_label,
)


class HomePage(QWidget):
    """Local AI Workstation center: manage both LLM and ASR servers from one screen."""

    navigate_to = Signal(str)
    navigate_settings_tab = Signal(int)
    files_dropped = Signal(list)
    server_state_changed = Signal()

    _sig_llm_done = Signal(bool, str)
    _sig_asr_done = Signal(bool, str)
    _sig_release_done = Signal(float, float, int, str)
    _sig_devices_done = Signal(bool, list, str)
    _sig_asr_probe_done = Signal(bool, list, str)
    _sig_telemetry = Signal(object)

    def __init__(
        self,
        config_manager,
        llm_service: ManagedLLMService,
        asr_service: ManagedASRService,
        get_whisper_models: Callable[[bool], list],
        on_scan_llm_models: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._config = config_manager
        self._llm = llm_service
        self._asr = asr_service
        self._get_whisper_models = get_whisper_models
        self._on_scan_llm_models = on_scan_llm_models
        self._loading = False
        self._llm_busy = False
        self._asr_busy = False
        self._telemetry_in_flight = False

        self._sig_llm_done.connect(self._on_llm_action_finished)
        self._sig_asr_done.connect(self._on_asr_action_finished)
        self._sig_release_done.connect(self._on_release_finished)
        self._sig_devices_done.connect(self._on_devices_discovered)
        self._sig_asr_probe_done.connect(self._on_asr_probe_finished)
        self._sig_telemetry.connect(self._apply_telemetry)

        self._build_ui()
        self.refresh_all()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(2000)
        self._poll_timer.timeout.connect(self._tick_telemetry)
        self._poll_timer.start()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        page = QWidget()
        scroll.setWidget(page)
        root = QVBoxLayout(page)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Heading
        hdr = QVBoxLayout()
        hdr.setSpacing(2)
        hdr.addWidget(role_label("工作站主頁", "display"))
        hdr.addWidget(
            role_label(
                "一站控制本機 LLM 與 ASR 模型伺服器啟停、切換與硬體負載，並快速進入常用工作流。",
                "muted",
            )
        )
        root.addLayout(hdr)

        # Row 1: Telemetry Strip
        telem_card = CardFrame("資源總覽")
        self._release_btn = QPushButton("全部停止並釋放記憶體", telem_card)
        self._release_btn.setCursor(Qt.PointingHandCursor)
        self._release_btn.clicked.connect(self._release_all_memory)
        if telem_card.header_trailing is not None:
            telem_card.header_trailing.addWidget(self._release_btn)

        telem_row = QHBoxLayout()
        telem_row.setSpacing(10)
        self._tile_ram = MetricTile("系統 RAM", "—")
        self._tile_llm_mem = MetricTile("LLM 進程記憶體", "未啟動")
        self._tile_asr_mem = MetricTile("ASR 進程記憶體", "未啟動")
        self._tile_cpu = MetricTile("伺服器 CPU", "0%")
        for tile in (self._tile_ram, self._tile_llm_mem, self._tile_asr_mem, self._tile_cpu):
            telem_row.addWidget(tile, 1)
        telem_card.body_layout.addLayout(telem_row)
        root.addWidget(telem_card)

        # Row 2: Dual Model Control Deck
        deck = QHBoxLayout()
        deck.setSpacing(14)
        deck.addWidget(self._build_llm_card(), 1)
        deck.addWidget(self._build_asr_card(), 1)
        root.addLayout(deck)

        # Row 3: Quick Workflow Cards
        wf_card = CardFrame("快速進入工作流", "拖放影音或字幕檔到下方區域，會自動帶入對應流程。")
        wf_row = QHBoxLayout()
        wf_row.setSpacing(10)

        self._wf_cards: Dict[str, tuple[QPushButton, QLabel]] = {}
        for key, title, desc in (
            ("pipeline", "管線（轉錄 → 翻譯）", "影音自動轉錄並接續翻譯成繁體字幕"),
            ("whisper", "語音轉錄", "本機影音或影片網址轉為 SRT 與 TXT"),
            ("subtitle", "字幕翻譯", "批次翻譯既有 SRT / TXT 字幕檔"),
        ):
            btn = QPushButton(wf_card)
            btn.setProperty("variant", "preset")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(76)
            bl = QVBoxLayout(btn)
            bl.setContentsMargins(10, 8, 10, 8)
            bl.setSpacing(4)
            top = QHBoxLayout()
            top.addWidget(role_label(title, "heading"))
            top.addStretch(1)
            status_badge = badge_label("就緒", "ok")
            top.addWidget(status_badge)
            bl.addLayout(top)
            bl.addWidget(role_label(desc, "muted", word_wrap=True))
            btn.clicked.connect(lambda _c=False, k=key: self.navigate_to.emit(k))
            wf_row.addWidget(btn, 1)
            self._wf_cards[key] = (btn, status_badge)

        wf_card.body_layout.addLayout(wf_row)

        # Quick drop bar
        self._drop_zone = QFrame(wf_card)
        self._drop_zone.setProperty("dropzone", True)
        self._drop_zone.setAcceptDrops(True)
        self._drop_zone.installEventFilter(self)
        dz_l = QHBoxLayout(self._drop_zone)
        dz_l.setContentsMargins(12, 10, 12, 10)
        lbl = role_label("拖放影音檔（.mp4 / .mkv / .wav）或字幕檔（.srt / .txt）至此直接開始", "muted")
        lbl.setAlignment(Qt.AlignCenter)
        dz_l.addWidget(lbl)
        wf_card.body_layout.addWidget(self._drop_zone)
        root.addWidget(wf_card)
        root.addStretch(1)

    def _build_llm_card(self) -> CardFrame:
        card = CardFrame("LLM 翻譯／對話模型")
        self._llm_mode_seg = SegmentedControl(
            ((MODE_LOCAL, "本地伺服器"), (MODE_REMOTE, "遠端 API")),
            initial=current_mode(self._config),
            parent=card,
        )
        self._llm_mode_seg.value_changed.connect(self._on_llm_mode_changed)
        if card.header_trailing is not None:
            card.header_trailing.addWidget(self._llm_mode_seg)

        self._llm_stack = QStackedWidget(card)
        card.body_layout.addWidget(self._llm_stack)

        # Page 0: Local LLM server
        local_w = QWidget()
        ll = QVBoxLayout(local_w)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(10)

        status_row = QHBoxLayout()
        self._llm_status = StatusLine("未啟動", "idle", mono=True)
        status_row.addWidget(self._llm_status, 1)
        self._llm_endpoint_btn = QPushButton("http://127.0.0.1:8080/v1", local_w)
        self._llm_endpoint_btn.setProperty("variant", "pill")
        self._llm_endpoint_btn.setToolTip("點擊複製端點網址")
        self._llm_endpoint_btn.clicked.connect(lambda: self._copy_endpoint(self._llm_endpoint_btn))
        status_row.addWidget(self._llm_endpoint_btn)
        ll.addLayout(status_row)

        engine_row = QHBoxLayout()
        engine_row.setSpacing(6)
        engine_row.addWidget(role_label("本機引擎", "muted"))
        self._llm_backend_seg = SegmentedControl(
            (
                (BACKEND_LLAMA_CPP, "llama.cpp"),
                (BACKEND_INFERZERO, "inferzero"),
            ),
            initial=current_server_backend(self._config),
            parent=local_w,
        )
        self._llm_backend_seg.value_changed.connect(self._on_llm_backend_changed)
        engine_row.addWidget(self._llm_backend_seg, 1)
        ll.addLayout(engine_row)
        self._llm_engine_note = role_label("", "micro", True)
        ll.addWidget(self._llm_engine_note)

        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        model_row.addWidget(role_label("GGUF 模型", "muted"))
        self._llm_model_combo = QComboBox(local_w)
        self._llm_model_combo.currentTextChanged.connect(self._on_llm_model_selected)
        model_row.addWidget(self._llm_model_combo, 1)
        scan_btn = QPushButton("重掃", local_w)
        scan_btn.setProperty("variant", "ghost")
        scan_btn.clicked.connect(self._scan_llm_models)
        model_row.addWidget(scan_btn)
        add_btn = QPushButton("+ GGUF", local_w)
        add_btn.setProperty("variant", "ghost")
        add_btn.clicked.connect(self._add_llm_model)
        model_row.addWidget(add_btn)
        ll.addLayout(model_row)

        info_port_row = QHBoxLayout()
        self._llm_model_info = role_label("", "mono_micro")
        info_port_row.addWidget(self._llm_model_info, 1)
        info_port_row.addWidget(role_label("Port", "muted"))
        self._llm_port_spin = QSpinBox(local_w)
        self._llm_port_spin.setRange(1, 65535)
        self._llm_port_spin.setFixedWidth(84)
        self._llm_port_spin.valueChanged.connect(self._on_ports_edited)
        info_port_row.addWidget(self._llm_port_spin)
        ll.addLayout(info_port_row)

        # Interactive preset cards
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        self._preset_buttons: Dict[str, QPushButton] = {}
        for key, title, spec in (
            ("translation", "翻譯預設", "16K · 3 槽 · q8 KV"),
            ("chat", "對話預設", "32K · 2 槽 · q8 KV"),
            ("long_context", "128K 長上下文", "128K · 1 槽 · q8 KV"),
        ):
            pbtn = QPushButton(local_w)
            pbtn.setProperty("variant", "preset")
            pbtn.setMinimumHeight(56)
            pbtn.setCursor(Qt.PointingHandCursor)
            pl = QVBoxLayout(pbtn)
            pl.setContentsMargins(8, 6, 8, 6)
            pl.setSpacing(2)
            pl.addWidget(role_label(title, "strong"))
            pl.addWidget(role_label(spec, "mono_micro"))
            pbtn.clicked.connect(lambda _c=False, k=key: self._apply_preset(k))
            preset_row.addWidget(pbtn, 1)
            self._preset_buttons[key] = pbtn
        ll.addLayout(preset_row)

        self._llm_banner = InlineBanner("warn", "")
        self._llm_banner.setVisible(False)
        ll.addWidget(self._llm_banner)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        adv_btn = QPushButton("進階參數…", local_w)
        adv_btn.setProperty("variant", "ghost")
        adv_btn.clicked.connect(lambda: self.navigate_settings_tab.emit(1))
        btn_row.addWidget(adv_btn)
        btn_row.addStretch(1)
        self._llm_start_btn = QPushButton("啟動 LLM", local_w)
        self._llm_start_btn.setProperty("variant", "primary")
        self._llm_start_btn.setCursor(Qt.PointingHandCursor)
        self._llm_start_btn.clicked.connect(self._start_or_switch_llm)
        btn_row.addWidget(self._llm_start_btn)
        self._llm_stop_btn = QPushButton("停止", local_w)
        self._llm_stop_btn.setProperty("variant", "danger")
        self._llm_stop_btn.setCursor(Qt.PointingHandCursor)
        self._llm_stop_btn.clicked.connect(self._stop_llm)
        btn_row.addWidget(self._llm_stop_btn)
        ll.addLayout(btn_row)
        ll.addStretch(1)
        self._llm_stack.addWidget(local_w)

        # Page 1: Remote LLM API
        remote_w = QWidget()
        rl = QVBoxLayout(remote_w)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)
        rl.addWidget(role_label("使用已設定的遠端 OpenAI 相容 API 進行翻譯，無需佔用本機顯存。", "muted", True))
        prof_row = QHBoxLayout()
        prof_row.addWidget(role_label("遠端設定檔", "muted"))
        self._remote_profile_combo = QComboBox(remote_w)
        self._remote_profile_combo.currentIndexChanged.connect(self._on_remote_profile_changed)
        prof_row.addWidget(self._remote_profile_combo, 1)
        rl.addLayout(prof_row)
        self._remote_detail_lbl = role_label("", "mono_muted", True)
        rl.addWidget(self._remote_detail_lbl)
        rbtn_row = QHBoxLayout()
        rbtn_row.addStretch(1)
        manage_btn = QPushButton("管理遠端 API 設定檔…", remote_w)
        manage_btn.setProperty("variant", "primary")
        manage_btn.clicked.connect(lambda: self.navigate_settings_tab.emit(1))
        rbtn_row.addWidget(manage_btn)
        rl.addLayout(rbtn_row)
        rl.addStretch(1)
        self._llm_stack.addWidget(remote_w)

        return card

    def _build_asr_card(self) -> CardFrame:
        card = CardFrame("ASR 語音轉錄模型")
        self._asr_mode_seg = SegmentedControl(
            (
                ("local_server", "本地 ASR"),
                ("external_api", "外部 API"),
                ("whisper_cli", "whisper CLI"),
            ),
            initial=self._resolve_asr_ui_mode(),
            parent=card,
        )
        self._asr_mode_seg.value_changed.connect(self._on_asr_mode_changed)
        if card.header_trailing is not None:
            card.header_trailing.addWidget(self._asr_mode_seg)

        self._asr_stack = QStackedWidget(card)
        card.body_layout.addWidget(self._asr_stack)

        # Page 0: Local ASR server (Qwen3-ASR via llama-server)
        asr_local = QWidget()
        al = QVBoxLayout(asr_local)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(8)

        status_row = QHBoxLayout()
        self._asr_status = StatusLine("未啟動", "idle", mono=True)
        status_row.addWidget(self._asr_status, 1)
        self._asr_endpoint_btn = QPushButton("http://127.0.0.1:8081/v1", asr_local)
        self._asr_endpoint_btn.setProperty("variant", "pill")
        self._asr_endpoint_btn.setToolTip("點擊複製 ASR 端點網址")
        self._asr_endpoint_btn.clicked.connect(lambda: self._copy_endpoint(self._asr_endpoint_btn))
        status_row.addWidget(self._asr_endpoint_btn)
        al.addLayout(status_row)

        srv_row = QHBoxLayout()
        srv_row.setSpacing(6)
        srv_row.addWidget(role_label("ASR 引擎", "muted"))
        self._asr_srv_backend_seg = SegmentedControl(
            (
                (ASR_BACKEND_FOLLOW, "跟隨 LLM"),
                (BACKEND_LLAMA_CPP, "llama.cpp"),
                (BACKEND_INFERZERO, "inferzero"),
            ),
            initial=str(self._config.get("asr_server.backend", "") or ""),
            parent=asr_local,
        )
        self._asr_srv_backend_seg.value_changed.connect(
            self._on_asr_srv_backend_changed)
        srv_row.addWidget(self._asr_srv_backend_seg, 1)
        al.addLayout(srv_row)
        self._asr_engine_note = role_label("", "micro", True)
        al.addWidget(self._asr_engine_note)

        m_row = QHBoxLayout()
        m_row.setSpacing(6)
        m_row.addWidget(role_label("ASR GGUF", "muted"))
        self._asr_model_edit = QLineEdit(asr_local)
        self._asr_model_edit.setProperty("mono", True)
        self._asr_model_edit.setPlaceholderText("選擇 Qwen3-ASR-*.gguf…")
        self._asr_model_edit.editingFinished.connect(self._save_asr_fields)
        m_row.addWidget(self._asr_model_edit, 1)
        m_browse = QPushButton("瀏覽…", asr_local)
        m_browse.setProperty("variant", "ghost")
        m_browse.clicked.connect(self._browse_asr_model)
        m_row.addWidget(m_browse)
        al.addLayout(m_row)

        self._asr_mmproj_row = QWidget(asr_local)
        mm_row = QHBoxLayout(self._asr_mmproj_row)
        mm_row.setContentsMargins(0, 0, 0, 0)
        mm_row.setSpacing(6)
        mm_row.addWidget(role_label("mmproj", "muted"))
        self._asr_mmproj_edit = QLineEdit(asr_local)
        self._asr_mmproj_edit.setProperty("mono", True)
        self._asr_mmproj_edit.setPlaceholderText("選擇對應 mmproj-*.gguf…")
        self._asr_mmproj_edit.editingFinished.connect(self._save_asr_fields)
        mm_row.addWidget(self._asr_mmproj_edit, 1)
        mm_browse = QPushButton("瀏覽…", asr_local)
        mm_browse.setProperty("variant", "ghost")
        mm_browse.clicked.connect(self._browse_asr_mmproj)
        mm_row.addWidget(mm_browse)
        al.addWidget(self._asr_mmproj_row)

        dev_port_row = QHBoxLayout()
        dev_port_row.setSpacing(6)
        self._asr_device_box = QWidget(asr_local)
        db = QHBoxLayout(self._asr_device_box)
        db.setContentsMargins(0, 0, 0, 0)
        db.setSpacing(6)
        db.addWidget(role_label("裝置", "muted"))
        self._asr_device_combo = QComboBox(self._asr_device_box)
        self._asr_device_combo.setEditable(True)
        self._asr_device_combo.setProperty("mono", True)
        self._asr_device_combo.addItems(["Vulkan0", "Vulkan1", "CPU"])
        self._asr_device_combo.currentTextChanged.connect(self._save_asr_fields)
        db.addWidget(self._asr_device_combo, 1)
        detect_btn = QPushButton("偵測", self._asr_device_box)
        detect_btn.setProperty("variant", "ghost")
        detect_btn.clicked.connect(self._discover_devices)
        db.addWidget(detect_btn)
        dev_port_row.addWidget(self._asr_device_box, 1)
        dev_port_row.addWidget(role_label("Port", "muted"))
        self._asr_port_spin = QSpinBox(asr_local)
        self._asr_port_spin.setRange(1, 65535)
        self._asr_port_spin.setFixedWidth(84)
        self._asr_port_spin.valueChanged.connect(self._on_ports_edited)
        dev_port_row.addWidget(self._asr_port_spin)
        al.addLayout(dev_port_row)

        slots_row = QHBoxLayout()
        slots_row.setSpacing(6)
        slots_row.addWidget(role_label("ASR slots", "muted"))
        self._asr_slots_spin = QSpinBox(asr_local)
        self._asr_slots_spin.setRange(1, 4)
        self._asr_slots_spin.valueChanged.connect(self._save_asr_fields)
        slots_row.addWidget(self._asr_slots_spin)
        slots_row.addStretch(1)
        al.addLayout(slots_row)

        self._asr_port_banner = InlineBanner("warn", "")
        self._asr_port_banner.setVisible(False)
        al.addWidget(self._asr_port_banner)

        abtn_row = QHBoxLayout()
        abtn_row.setSpacing(8)
        asr_adv = QPushButton("進階設定…", asr_local)
        asr_adv.setProperty("variant", "ghost")
        asr_adv.clicked.connect(lambda: self.navigate_settings_tab.emit(2))
        abtn_row.addWidget(asr_adv)
        abtn_row.addStretch(1)
        self._asr_start_btn = QPushButton("啟動 ASR", asr_local)
        self._asr_start_btn.setProperty("variant", "primary")
        self._asr_start_btn.setCursor(Qt.PointingHandCursor)
        self._asr_start_btn.clicked.connect(self._start_or_restart_asr)
        abtn_row.addWidget(self._asr_start_btn)
        self._asr_stop_btn = QPushButton("停止 ASR", asr_local)
        self._asr_stop_btn.setProperty("variant", "danger")
        self._asr_stop_btn.setCursor(Qt.PointingHandCursor)
        self._asr_stop_btn.clicked.connect(self._stop_asr)
        abtn_row.addWidget(self._asr_stop_btn)
        al.addLayout(abtn_row)
        al.addStretch(1)
        self._asr_stack.addWidget(asr_local)

        # Page 1: External OpenAI / Qwen3-ASR API
        asr_ext = QWidget()
        el = QVBoxLayout(asr_ext)
        el.setContentsMargins(0, 0, 0, 0)
        el.setSpacing(10)
        el.addWidget(role_label("連接外部或已手動啟動的 Qwen3-ASR / OpenAI 相容轉錄端點。", "muted", True))
        self._ext_api_info = role_label("", "mono_muted", True)
        el.addWidget(self._ext_api_info)
        self._ext_probe_status = StatusLine("尚未測試連線", "idle")
        el.addWidget(self._ext_probe_status)
        ebtn = QHBoxLayout()
        self._ext_probe_btn = QPushButton("測試連線", asr_ext)
        self._ext_probe_btn.clicked.connect(self._test_external_asr)
        ebtn.addWidget(self._ext_probe_btn)
        ebtn.addStretch(1)
        edit_api_btn = QPushButton("編輯 ASR API 設定…", asr_ext)
        edit_api_btn.setProperty("variant", "primary")
        edit_api_btn.clicked.connect(lambda: self.navigate_settings_tab.emit(2))
        ebtn.addWidget(edit_api_btn)
        el.addLayout(ebtn)
        el.addStretch(1)
        self._asr_stack.addWidget(asr_ext)

        # Page 2: whisper.cpp CLI
        asr_cli = QWidget()
        cl = QVBoxLayout(asr_cli)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)
        cl.addWidget(badge_label("按需執行（轉錄時才載入，不常駐記憶體）", "accent"))
        w_row = QHBoxLayout()
        w_row.addWidget(role_label("Whisper 模型", "muted"))
        self._whisper_model_combo = QComboBox(asr_cli)
        self._whisper_model_combo.currentTextChanged.connect(self._on_whisper_model_selected)
        w_row.addWidget(self._whisper_model_combo, 1)
        w_scan = QPushButton("重掃", asr_cli)
        w_scan.setProperty("variant", "ghost")
        w_scan.clicked.connect(lambda: self.refresh_whisper_models(do_scan=True))
        w_row.addWidget(w_scan)
        cl.addLayout(w_row)
        self._whisper_cli_info = role_label("", "mono_muted", True)
        cl.addWidget(self._whisper_cli_info)
        cbtn = QHBoxLayout()
        cbtn.addStretch(1)
        cli_cfg_btn = QPushButton("CLI 與分段設定…", asr_cli)
        cli_cfg_btn.clicked.connect(lambda: self.navigate_settings_tab.emit(2))
        cbtn.addWidget(cli_cfg_btn)
        cl.addLayout(cbtn)
        cl.addStretch(1)
        self._asr_stack.addWidget(asr_cli)

        return card

    # ------------------------------------------------------------ refreshers
    def on_surface_shown(self) -> None:
        self.refresh_all()

    def refresh_all(self) -> None:
        self._loading = True
        try:
            self.refresh_llm_models()
            self.refresh_whisper_models(do_scan=False)
            self._sync_llm_ui()
            self._sync_asr_ui()
            self._refresh_workflow_badges()
        finally:
            self._loading = False
        self._tick_telemetry()

    def _resolve_asr_ui_mode(self) -> str:
        backend = current_asr_backend(self._config)
        if backend == BACKEND_WHISPER_CLI:
            return "whisper_cli"
        mode = self._config.get("asr_server.mode", "local_server")
        return mode if mode in ("local_server", "external_api") else "local_server"

    def refresh_llm_models(self) -> None:
        models = self._llm.models.list_models()
        names = [m.get("name", "Unknown") for m in models]
        current = self._llm_model_combo.currentText() or self._config.get("ui.last_model", "")
        self._llm_model_combo.blockSignals(True)
        self._llm_model_combo.clear()
        self._llm_model_combo.addItems(names)
        if current and current in names:
            self._llm_model_combo.setCurrentText(current)
        elif names:
            self._llm_model_combo.setCurrentIndex(0)
        self._llm_model_combo.blockSignals(False)
        self._update_llm_model_info()

    def refresh_whisper_models(self, do_scan: bool = False) -> None:
        models = self._get_whisper_models(do_scan)
        names = [m.get("name", str(m)) for m in models]
        last = self._config.get("whisper.last_model", "")
        self._whisper_model_combo.blockSignals(True)
        self._whisper_model_combo.clear()
        self._whisper_model_combo.addItems(names)
        if last and last in names:
            self._whisper_model_combo.setCurrentText(last)
        elif names:
            self._whisper_model_combo.setCurrentIndex(0)
        self._whisper_model_combo.blockSignals(False)

    def _sync_llm_ui(self) -> None:
        mode = current_mode(self._config)
        self._llm_mode_seg.set_value(mode)
        self._llm_stack.setCurrentIndex(0 if mode == MODE_LOCAL else 1)

        backend = current_server_backend(self._config)
        self._llm_backend_seg.set_value(backend)
        # Switching engines mid-start/mid-stop races the old process's argv
        # contract; the selector comes back when the action finishes.
        self._llm_backend_seg.setEnabled(not self._llm_busy)
        if backend == BACKEND_INFERZERO:
            self._llm_engine_note.setText(
                "inferzero：僅 Intel GPU；支援 Qwen3.5/3.6/3.8、Gemma 4、"
                "DeepSeek-V4.1 Flash 等模型；KV 快取與 FlashAttention 不適用。")
        else:
            self._llm_engine_note.setText(
                "llama.cpp Vulkan：通用 GGUF；支援 KV 快取、FlashAttention 與 DFlash。")

        port = int(self._config.get("server.port", 8080))
        self._llm_port_spin.blockSignals(True)
        self._llm_port_spin.setValue(port)
        self._llm_port_spin.blockSignals(False)
        self._llm_endpoint_btn.setText(self._llm.endpoint_url(port))

        active_preset = detect_active_preset(self._config)
        for key, btn in self._preset_buttons.items():
            btn.setProperty("active", key == active_preset)
            repolish(btn)

        # Remote profile combo
        profiles = list_profiles(self._config)
        self._remote_profile_combo.blockSignals(True)
        self._remote_profile_combo.clear()
        for prof in profiles:
            self._remote_profile_combo.addItem(prof.get("name", prof.get("id", "")), prof.get("id", ""))
        active = active_profile(self._config)
        if active is None and profiles:
            set_active_profile(self._config, profiles[0].get("id", ""))
            active = profiles[0]
        if active is not None:
            idx = self._remote_profile_combo.findData(active.get("id", ""))
            if idx >= 0:
                self._remote_profile_combo.setCurrentIndex(idx)
            self._remote_detail_lbl.setText(
                f"模型：{active.get('model') or '(未設定)'}\n端點：{active.get('base_url') or '(未設定)'}"
            )
        else:
            self._remote_detail_lbl.setText("尚未建立遠端 API 設定檔。")
        self._remote_profile_combo.blockSignals(False)

        running = self._llm.running
        # The process keeps its port until it is restarted; editing the port
        # while it runs would point translation at a socket nothing listens on.
        self._llm_port_spin.setEnabled(not running and not self._llm_busy)
        selected_model = self._llm_model_combo.currentText()
        if running:
            active_backend = self._llm.active_backend or backend
            status_text = (
                f"執行中  :{self._llm.port}  "
                f"{self._llm.active_model_name or ''} · {display_name(active_backend)}"
            )
            backend_differs = active_backend != backend
            if backend_differs:
                self._llm_status.set(
                    "warn",
                    f"{status_text}（切換引擎需重啟）",
                )
            else:
                self._llm_status.set("ok", status_text)
            can_restart = bool(
                selected_model
                and (selected_model != self._llm.active_model_name
                     or backend_differs)
            )
            if backend_differs:
                self._llm_start_btn.setText("套用引擎並重啟")
            elif selected_model and selected_model != self._llm.active_model_name:
                self._llm_start_btn.setText("切換模型")
            else:
                self._llm_start_btn.setText("執行中")
            self._llm_start_btn.setEnabled(not self._llm_busy and can_restart)
            self._llm_stop_btn.setEnabled(not self._llm_busy)
        else:
            self._llm_status.set("idle", "未啟動")
            self._llm_start_btn.setText("啟動 LLM")
            self._llm_start_btn.setEnabled(not self._llm_busy)
            self._llm_stop_btn.setEnabled(False)

        self._refresh_port_conflict_banners()

    def _sync_asr_ui(self) -> None:
        ui_mode = self._resolve_asr_ui_mode()
        self._asr_mode_seg.set_value(ui_mode)
        self._asr_stack.setCurrentIndex(
            {"local_server": 0, "external_api": 1, "whisper_cli": 2}.get(ui_mode, 0)
        )

        selected_backend = str(self._config.get("asr_server.backend", "") or "")
        self._asr_srv_backend_seg.set_value(selected_backend)
        effective_backend = current_asr_local_backend(self._config)
        is_inferzero = effective_backend == BACKEND_INFERZERO
        try:
            slots = int(self._config.get("asr_server.asr_slots", 1))
        except (TypeError, ValueError):
            slots = 1
        self._asr_slots_spin.blockSignals(True)
        self._asr_slots_spin.setValue(max(1, min(4, slots)))
        self._asr_slots_spin.blockSignals(False)
        self._asr_slots_spin.setEnabled(is_inferzero)
        self._asr_mmproj_row.setVisible(not is_inferzero)
        self._asr_device_box.setVisible(not is_inferzero)
        if is_inferzero:
            self._asr_engine_note.setText(
                "inferzero：mmproj 會自動找同目錄檔案；ASR slots 1–4；"
                "不需要 Vulkan 裝置。")
        else:
            self._asr_engine_note.setText(
                "llama.cpp：需要 mmproj，並指定 Vulkan 裝置。")

        self._asr_model_edit.setText(str(self._config.get("asr_server.model_path", "") or ""))
        self._asr_mmproj_edit.setText(str(self._config.get("asr_server.mmproj_path", "") or ""))
        device = str(self._config.get("asr_server.device", "Vulkan0") or "Vulkan0")
        self._asr_device_combo.blockSignals(True)
        self._asr_device_combo.setCurrentText(device)
        self._asr_device_combo.blockSignals(False)

        port = int(self._config.get("asr_server.port", 8081))
        self._asr_port_spin.blockSignals(True)
        self._asr_port_spin.setValue(port)
        self._asr_port_spin.blockSignals(False)
        self._asr_endpoint_btn.setText(self._asr.endpoint_url(port))

        running = self._asr.running
        self._asr_srv_backend_seg.setEnabled(not self._asr_busy)
        self._asr_port_spin.setEnabled(not running and not self._asr_busy)
        if running:
            active_backend = self._asr.active_backend or effective_backend
            self._asr_status.set(
                "ok",
                f"執行中  :{self._asr.port}  "
                f"{self._asr.active_model_name or 'qwen3-asr'} · {display_name(active_backend)}",
            )
            self._asr_start_btn.setText("套用並重啟 ASR")
            self._asr_stop_btn.setEnabled(not self._asr_busy)
        else:
            self._asr_status.set("idle", "未啟動")
            self._asr_start_btn.setText("啟動 ASR")
            self._asr_stop_btn.setEnabled(False)
        self._asr_start_btn.setEnabled(not self._asr_busy)

        cfg = resolve_asr_api_config(self._config)
        self._ext_api_info.setText(
            f"Base URL：{cfg.base_url}\n模型：{cfg.model} · 時間軸：{cfg.timestamp_mode}"
        )
        cli_path = self._config.get("whisper.cli_path", "") or "(PATH / 未設定)"
        self._whisper_cli_info.setText(f"whisper-cli：{cli_path}")

        self._refresh_port_conflict_banners()

    def _refresh_port_conflict_banners(self) -> None:
        llm_port = self._llm_port_spin.value()
        asr_port = self._asr_port_spin.value()
        both_local = (
            current_mode(self._config) == MODE_LOCAL
            and self._resolve_asr_ui_mode() == "local_server"
        )
        conflict = both_local and (llm_port == asr_port)
        if conflict:
            self._asr_port_banner.set_message(
                "warn",
                f"連接埠 {asr_port} 與本地 LLM 伺服器相同；請將 ASR 改為不同埠位（例如 8081）。",
            )
            self._asr_port_banner.setVisible(True)
        else:
            self._asr_port_banner.setVisible(False)

    def _refresh_workflow_badges(self) -> None:
        llm_ready = (
            current_mode(self._config) == MODE_REMOTE
            or self._llm.running
        )
        ui_mode = self._resolve_asr_ui_mode()
        if ui_mode == "local_server":
            asr_ready = self._asr.running
        elif ui_mode == "external_api":
            asr_ready = bool(resolve_asr_api_config(self._config).base_url)
        else:
            asr_ready = bool(self._whisper_model_combo.currentText())

        states = {
            "pipeline": (llm_ready and asr_ready, "就緒" if (llm_ready and asr_ready) else "需就緒模型"),
            "whisper": (asr_ready, "就緒" if asr_ready else "需啟動 ASR"),
            "subtitle": (llm_ready, "就緒" if llm_ready else "需啟動 LLM"),
        }
        for key, (ok, text) in states.items():
            _btn, badge = self._wf_cards[key]
            badge.setText(text)
            badge.setProperty("badge", "ok" if ok else "warn")
            repolish(badge)

    # ------------------------------------------------------------ LLM actions
    def _on_llm_backend_changed(self, backend: str) -> None:
        if self._loading:
            return
        set_server_backend(self._config, backend)
        self._sync_llm_ui()
        # ASR may follow the LLM engine; its controls must not stay on the
        # previous engine's layout after the LLM selector changes.
        self._sync_asr_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()

    def _on_llm_mode_changed(self, mode: str) -> None:
        if self._loading:
            return
        set_mode(self._config, mode)
        self._sync_llm_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()

    def _on_llm_model_selected(self, name: str) -> None:
        if not self._loading and name:
            self._config.set("ui.last_model", name)
        self._update_llm_model_info()
        if not self._loading:
            self._sync_llm_ui()

    def _update_llm_model_info(self) -> None:
        name = self._llm_model_combo.currentText()
        for m in self._llm.models.list_models():
            if m.get("name") == name:
                self._llm_model_info.setText(
                    f"大小: {m.get('size', 'N/A')} · 格式: {m.get('format', 'N/A')}"
                )
                return
        self._llm_model_info.setText("尚未選擇 GGUF 模型" if not name else "")

    def _scan_llm_models(self) -> None:
        if self._on_scan_llm_models is not None:
            self._on_scan_llm_models()
        else:
            self._llm.models.scan()
        self.refresh_llm_models()

    def _add_llm_model(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "選擇 GGUF 模型", str(self._llm.models.scan_dir), "GGUF (*.gguf);;All (*.*)"
        )
        if file_path:
            self._llm.models.add_model(file_path)
            self.refresh_llm_models()
            self._llm_model_combo.setCurrentText(Path(file_path).stem)

    def _apply_preset(self, key: str) -> None:
        self._llm.apply_preset(key)
        self._sync_llm_ui()
        self.server_state_changed.emit()

    def _on_remote_profile_changed(self) -> None:
        if self._loading:
            return
        pid = self._remote_profile_combo.currentData()
        if pid:
            set_active_profile(self._config, pid)
        self._sync_llm_ui()
        self.server_state_changed.emit()

    def _on_ports_edited(self) -> None:
        if self._loading:
            return
        self._config.set("server.port", self._llm_port_spin.value())
        self._config.set("asr_server.port", self._asr_port_spin.value())
        self._llm_endpoint_btn.setText(self._llm.endpoint_url(self._llm_port_spin.value()))
        self._asr_endpoint_btn.setText(self._asr.endpoint_url(self._asr_port_spin.value()))
        self._refresh_port_conflict_banners()

    def _start_or_switch_llm(self) -> None:
        if self._llm_busy:
            return
        model_name = self._llm_model_combo.currentText()
        if not model_name:
            QMessageBox.warning(self, "尚未選擇模型", "請先在左側清單選擇一個 GGUF 模型。")
            return
        port = self._llm_port_spin.value()
        other_port = self._asr.port if self._asr.running else None

        self._llm_busy = True
        self._llm_start_btn.setEnabled(False)
        self._llm_stop_btn.setEnabled(False)
        self._llm_status.set("busy", f"正在啟動 {model_name}…")

        def work():
            try:
                self._llm.start_or_switch(model_name, port, other_running_port=other_port)
                self._sig_llm_done.emit(True, "")
            except Exception as exc:
                self._sig_llm_done.emit(False, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _stop_llm(self) -> None:
        if self._llm_busy:
            return
        self._llm_busy = True
        self._llm_start_btn.setEnabled(False)
        self._llm_stop_btn.setEnabled(False)
        self._llm_status.set("busy", "正在停止 LLM 伺服器…")

        def work():
            try:
                self._llm.stop()
                self._sig_llm_done.emit(True, "")
            except Exception as exc:
                self._sig_llm_done.emit(False, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_llm_action_finished(self, ok: bool, err: str) -> None:
        self._llm_busy = False
        self._sync_llm_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()
        self._tick_telemetry()
        if not ok and err:
            self._llm_status.set("error", err)
            QMessageBox.warning(self, "LLM 伺服器錯誤", err)

    # ------------------------------------------------------------ ASR actions
    def _on_asr_srv_backend_changed(self, backend: str) -> None:
        if self._loading:
            return
        set_asr_local_backend(self._config, backend)
        self._sync_asr_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()

    def _on_asr_mode_changed(self, mode: str) -> None:
        if self._loading:
            return
        self._config.set("asr_server.mode", mode)
        if mode == "whisper_cli":
            set_asr_backend(self._config, BACKEND_WHISPER_CLI)
        else:
            set_asr_backend(self._config, BACKEND_QWEN3_ASR_API)
        self._sync_asr_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()

    def _browse_asr_model(self) -> None:
        start_dir = str(Path(self._asr_model_edit.text()).parent) if self._asr_model_edit.text() else str(self._llm.models.scan_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 ASR GGUF 模型", start_dir, "GGUF (*.gguf);;All (*.*)"
        )
        if path:
            self._asr_model_edit.setText(path)
            if (current_asr_local_backend(self._config) != BACKEND_INFERZERO
                    and not self._asr_mmproj_edit.text().strip()):
                suggested = suggest_mmproj_for_model(path)
                if suggested:
                    self._asr_mmproj_edit.setText(suggested)
            self._save_asr_fields()

    def _browse_asr_mmproj(self) -> None:
        start_dir = (
            str(Path(self._asr_mmproj_edit.text()).parent)
            if self._asr_mmproj_edit.text()
            else (str(Path(self._asr_model_edit.text()).parent) if self._asr_model_edit.text() else str(self._llm.models.scan_dir))
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 ASR mmproj GGUF", start_dir, "GGUF (*.gguf);;All (*.*)"
        )
        if path:
            self._asr_mmproj_edit.setText(path)
            self._save_asr_fields()

    def _save_asr_fields(self) -> None:
        if self._loading:
            return
        set_asr_local_backend(self._config, self._asr_srv_backend_seg.value())
        self._config.set("asr_server.asr_slots", int(self._asr_slots_spin.value()))
        self._config.set("asr_server.model_path", self._asr_model_edit.text().strip())
        self._config.set("asr_server.mmproj_path", self._asr_mmproj_edit.text().strip())
        self._config.set("asr_server.device", self._asr_device_combo.currentText().strip())
        self._config.set("asr_server.port", self._asr_port_spin.value())

    def _discover_devices(self) -> None:
        if current_asr_local_backend(self._config) == BACKEND_INFERZERO:
            self._asr_status.set("idle", "inferzero 不使用 Vulkan 裝置")
            return
        self._asr.sync_executable()
        exe = str(self._asr.server.executable)
        self._asr_status.set("busy", "偵測 Vulkan 裝置中…")

        def work():
            try:
                info = inspect_runtime(exe)
                self._sig_devices_done.emit(True, info.get("devices", []), "")
            except Exception as exc:
                self._sig_devices_done.emit(False, [], str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_devices_discovered(self, ok: bool, devices: list, err: str) -> None:
        if ok and devices:
            current = self._asr_device_combo.currentText()
            self._asr_device_combo.blockSignals(True)
            self._asr_device_combo.clear()
            self._asr_device_combo.addItems(devices)
            if current in devices:
                self._asr_device_combo.setCurrentText(current)
            self._asr_device_combo.blockSignals(False)
            self._asr_status.set("ok", f"偵測到：{', '.join(devices)}")
        else:
            self._asr_status.set("warn", err or "無法枚舉裝置，請確認 llama-server 路徑")

    def _start_or_restart_asr(self) -> None:
        if self._asr_busy:
            return
        self._save_asr_fields()
        model_path = self._asr_model_edit.text().strip()
        mmproj_path = self._asr_mmproj_edit.text().strip()
        device = self._asr_device_combo.currentText().strip()
        port = self._asr_port_spin.value()
        other_port = self._llm.port if self._llm.running else None

        self._asr_busy = True
        self._asr_start_btn.setEnabled(False)
        self._asr_stop_btn.setEnabled(False)
        self._asr_status.set("busy", "正在啟動 ASR 伺服器…")

        def work():
            try:
                self._asr.start(
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                    port=port,
                    device=device,
                    other_running_port=other_port,
                )
                self._sig_asr_done.emit(True, "")
            except Exception as exc:
                self._sig_asr_done.emit(False, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _stop_asr(self) -> None:
        if self._asr_busy:
            return
        self._asr_busy = True
        self._asr_start_btn.setEnabled(False)
        self._asr_stop_btn.setEnabled(False)
        self._asr_status.set("busy", "正在停止 ASR 伺服器…")

        def work():
            try:
                self._asr.stop()
                self._sig_asr_done.emit(True, "")
            except Exception as exc:
                self._sig_asr_done.emit(False, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_asr_action_finished(self, ok: bool, err: str) -> None:
        self._asr_busy = False
        self._sync_asr_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()
        self._tick_telemetry()
        if not ok and err:
            self._asr_status.set("error", err)
            QMessageBox.warning(self, "ASR 伺服器錯誤", err)

    def _test_external_asr(self) -> None:
        cfg = resolve_asr_api_config(self._config)
        self._ext_probe_btn.setEnabled(False)
        self._ext_probe_status.set("busy", "測試連線中…")

        def work():
            try:
                ok, models, msg = probe_asr_endpoint(cfg)
            except Exception as exc:
                ok, models, msg = False, [], f"測試失敗：{type(exc).__name__}: {exc}"
            self._sig_asr_probe_done.emit(ok, models, msg)

        threading.Thread(target=work, daemon=True).start()

    def _on_asr_probe_finished(self, ok: bool, _models: list, msg: str) -> None:
        self._ext_probe_btn.setEnabled(True)
        self._ext_probe_status.set("ok" if ok else "error", msg)

    def _on_whisper_model_selected(self, name: str) -> None:
        if not self._loading and name:
            self._config.set("whisper.last_model", name)
            self._refresh_workflow_badges()
            self.server_state_changed.emit()

    # ------------------------------------------------------- memory & telemetry
    def _release_all_memory(self) -> None:
        self._release_btn.setEnabled(False)
        self._release_btn.setText("釋放中…")

        def work():
            try:
                avail, total, stopped = release_workstation_memory(self._llm, self._asr)
                self._sig_release_done.emit(avail, total, stopped, "")
            except Exception as exc:
                self._sig_release_done.emit(0.0, 0.0, 0, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _on_release_finished(self, _avail: float, _total: float, _stopped: int, err: str) -> None:
        self._release_btn.setEnabled(True)
        self._release_btn.setText("全部停止並釋放記憶體")
        self._sync_llm_ui()
        self._sync_asr_ui()
        self._refresh_workflow_badges()
        self.server_state_changed.emit()
        self._tick_telemetry()
        if err:
            QMessageBox.warning(self, "釋放記憶體失敗", err)

    def _tick_telemetry(self) -> None:
        llm_alive = self._llm.check_alive()
        asr_alive = self._asr.check_alive()
        if not llm_alive or not asr_alive:
            self._sync_llm_ui()
            self._sync_asr_ui()
            self._refresh_workflow_badges()
            self.server_state_changed.emit()

        if self._telemetry_in_flight:
            return
        self._telemetry_in_flight = True

        def work():
            try:
                snap = sample_system_telemetry(self._llm, self._asr)
                try:
                    self._sig_telemetry.emit(snap)
                except RuntimeError:
                    pass
            finally:
                self._telemetry_in_flight = False

        threading.Thread(target=work, daemon=True).start()

    def _apply_telemetry(self, snap) -> None:
        self._tile_ram.set_value(f"{snap.ram_used_gb:.1f} / {snap.ram_total_gb:.0f} GB")
        self._tile_llm_mem.set_value(
            f"{snap.llm_mem_gb:.2f} GB" if snap.llm_mem_gb is not None else ("運行中" if snap.llm_running else "未啟動"),
            "ok" if snap.llm_running else "mono_muted",
        )
        self._tile_asr_mem.set_value(
            f"{snap.asr_mem_gb:.2f} GB" if snap.asr_mem_gb is not None else ("運行中" if snap.asr_running else "未啟動"),
            "ok" if snap.asr_running else "mono_muted",
        )
        self._tile_cpu.set_value(f"{snap.cpu_percent:.0f}%")

    def _copy_endpoint(self, btn: QPushButton) -> None:
        url = btn.text()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(url)
        btn.setText("✓ 已複製")
        QTimer.singleShot(1200, lambda: self._restore_endpoint_label(btn, url))

    @staticmethod
    def _restore_endpoint_label(btn: QPushButton, url: str) -> None:
        try:
            btn.setText(url)
        except RuntimeError:
            pass

    # ------------------------------------------------------------ drag & drop
    def eventFilter(self, watched, event) -> bool:
        if watched is self._drop_zone:
            if event.type() == event.Type.DragEnter:
                if event.mimeData().hasUrls():
                    event.acceptProposedAction()
                    self._drop_zone.setProperty("dragactive", True)
                    repolish(self._drop_zone)
                    return True
            elif event.type() == event.Type.DragLeave:
                self._drop_zone.setProperty("dragactive", False)
                repolish(self._drop_zone)
                return True
            elif event.type() == event.Type.Drop:
                self._drop_zone.setProperty("dragactive", False)
                repolish(self._drop_zone)
                paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
                if paths:
                    self.files_dropped.emit(paths)
                event.acceptProposedAction()
                return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._poll_timer.stop()
        super().closeEvent(event)
