#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llama.cpp Manager — Local AI Workstation desktop shell (PySide6).

Wires the application paths, dual managed ``llama-server`` controllers
(LLM on :8080 + ASR on :8081), registries, transcriber, theme engine,
and the six workstation surfaces registered on :class:`ui_qt.shell.MainWindow`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from app_paths import default_tool_paths, resource_dir, user_data_dir
from asr_target import BACKEND_WHISPER_CLI, current_asr_backend, resolve_asr_api_config
from config_manager import ConfigManager
from constants import SUPPORTED_MEDIA, SUPPORTED_SUBTITLE
from file_listbox import scan_directory
from llm_target import MODE_REMOTE, active_profile, current_mode
from model_registry import ModelRegistry
from server_controller import ServerController
from server_service import ManagedASRService, ManagedLLMService
from tool_manager import ToolManager
from ui_helpers import (
    CHANNEL_APP,
    CHANNEL_ASR_SERVER,
    CHANNEL_MANGA,
    CHANNEL_PIPELINE,
    CHANNEL_SERVER,
    CHANNEL_TRANSLATE,
    CHANNEL_WHISPER,
    LogMixin,
    log_bus,
)
from ui_qt.home_page import HomePage
from ui_qt.manga_page import MangaPage
from ui_qt.pipeline_page import PipelinePage
from ui_qt.settings_page import SettingsPage
from ui_qt.setup_wizard import SetupWizard
from ui_qt.shell import MainWindow
from ui_qt.subtitle_page import SubtitlePage
from ui_qt.theme import ThemeManager
from ui_qt.whisper_page import WhisperPage
from whisper_model_registry import WhisperModelRegistry
from whisper_transcription import FfmpegMediaAdapter, WhisperTranscriber


class LlamaManager(LogMixin):
    """Top-level application coordinator owning services, shell, and lifecycle."""

    log_channel = CHANNEL_APP

    def __init__(self, app: Optional[QApplication] = None):
        self.app = app or QApplication.instance() or QApplication(sys.argv)
        self.resource_dir = resource_dir(__file__)
        self.data_dir = user_data_dir()

        config_path = self.data_dir / "config.json"
        legacy_config = self.resource_dir / "config.json"
        self.first_run = not config_path.exists() and not legacy_config.is_file()

        self.config_manager = ConfigManager(
            str(config_path),
            legacy_paths=[legacy_config],
        )
        self.config_manager.load_recovering()
        self._config_load_error = self.config_manager.last_load_error
        self.tools = ToolManager(self.config_manager, self.data_dir)

        self.theme = ThemeManager(
            self.app,
            name=self.config_manager.get("ui.theme", "dark"),
            font_scale=self.config_manager.get("ui.font_scale", 1.0),
        )

        self._resolve_paths()

        self.server = ServerController(
            self.server_exe,
            lambda line: log_bus.emit("INFO", line, CHANNEL_SERVER),
        )
        self.asr_server = ServerController(
            self.server_exe,
            lambda line: log_bus.emit("INFO", line, CHANNEL_ASR_SERVER),
        )
        self.models = ModelRegistry(self.model_dir, self.config_manager)
        self.whisper_models = WhisperModelRegistry(
            self.whisper_model_dir, self.config_manager
        )

        self.llm_service = ManagedLLMService(
            self.server, self.models, self.config_manager, self.tools
        )
        self.asr_service = ManagedASRService(
            self.asr_server, self.config_manager, self.tools
        )

        ffmpeg = self.tools.resolve("ffmpeg")
        ffprobe = self.tools.resolve("ffprobe")
        self.transcriber = WhisperTranscriber(
            media=FfmpegMediaAdapter(ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
        )

        self._build_ui()
        if self._config_load_error:
            self.log(
                "WARNING",
                f"設定檔無法載入，已備份損壞檔案並改用預設值：{self._config_load_error}",
            )
        self.scan_models()
        self._sync_header_and_nav()

        if self.first_run:
            QTimer.singleShot(250, self._open_setup_wizard)

    # --------------------------------------------------------------- paths
    def _resolve_paths(self) -> None:
        cm = self.config_manager
        defaults = default_tool_paths(self.data_dir)

        def path_setting(key: str, fallback) -> Path:
            value = cm.get(key, "")
            if not value:
                return Path(fallback)
            try:
                return Path(value).expanduser()
            except (TypeError, ValueError):
                return Path(fallback)

        self.base_dir = path_setting("paths.base_dir", defaults["base_dir"])
        self.runtime_dir = path_setting("paths.runtime_dir", defaults["runtime_dir"])
        self.model_dir = path_setting("paths.model_dir", defaults["model_dir"])
        self.whisper_model_dir = path_setting(
            "whisper.model_dir", defaults["whisper_model_dir"]
        )
        self.server_exe = self.tools.resolve("llama-server")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        channels = (
            CHANNEL_APP,
            CHANNEL_SERVER,
            CHANNEL_ASR_SERVER,
            CHANNEL_PIPELINE,
            CHANNEL_WHISPER,
            CHANNEL_TRANSLATE,
            CHANNEL_MANGA,
        )
        self.window = MainWindow(self.config_manager, self.theme, channels=channels)
        self.shell = self.window
        self.window.set_close_handler(self._request_close)

        self.home_page = HomePage(
            self.config_manager,
            self.llm_service,
            self.asr_service,
            get_whisper_models=self.get_whisper_models,
            on_scan_llm_models=self.scan_models,
            parent=self.window,
        )
        self.pipeline_page = PipelinePage(
            self.config_manager,
            get_server_running=lambda: self.llm_service.running,
            get_port=lambda: int(self.config_manager.get("server.port", 8080)),
            get_current_model=self.get_current_model,
            get_whisper_models=self.get_whisper_models,
            local_server=self.server,
            asr_running_cb=lambda: self.asr_service.running,
            transcriber=self.transcriber,
            parent=self.window,
        )
        self.whisper_page = WhisperPage(
            self.config_manager,
            get_whisper_models=self.get_whisper_models,
            scan_whisper_models=lambda: self.get_whisper_models(do_scan=True),
            transcriber=self.transcriber,
            asr_running_cb=lambda: self.asr_service.running,
            parent=self.window,
        )
        self.subtitle_page = SubtitlePage(
            self.config_manager,
            get_port_callback=lambda: int(self.config_manager.get("server.port", 8080)),
            get_model_callback=self.get_current_model,
            get_server_running=lambda: self.llm_service.running,
            local_server=self.server,
            parent=self.window,
        )
        self.manga_page = MangaPage(
            self.server, self.config_manager, parent=self.window
        )
        self.settings_page = SettingsPage(
            self.config_manager,
            self.tools,
            self.theme,
            self.model_dir,
            self.whisper_model_dir,
            parent=self.window,
        )

        # Navigation registration
        self.window.add_nav_group("工作站")
        self.window.register(
            "home",
            self.home_page,
            "主頁（模型）",
            channels=(CHANNEL_SERVER, CHANNEL_ASR_SERVER),
        )

        self.window.add_nav_group("常用工作流")
        self.window.register(
            "pipeline",
            self.pipeline_page,
            "管線（轉錄→翻譯）",
            channels=(CHANNEL_PIPELINE,),
        )
        self.window.register(
            "whisper",
            self.whisper_page,
            "語音轉錄",
            channels=(CHANNEL_WHISPER,),
        )
        self.window.register(
            "subtitle",
            self.subtitle_page,
            "字幕翻譯",
            channels=(CHANNEL_TRANSLATE,),
        )

        self.window.add_nav_group("實驗與設定")
        self.window.register(
            "manga",
            self.manga_page,
            "漫畫翻譯",
            channels=(CHANNEL_MANGA,),
            badge="Beta",
        )
        self.window.register(
            "settings",
            self.settings_page,
            "引擎與設定",
        )

        # Cross-page signals
        self.home_page.navigate_to.connect(self.window.select)
        self.home_page.navigate_settings_tab.connect(self._open_settings_tab)
        self.home_page.files_dropped.connect(self._on_home_files_dropped)
        self.home_page.server_state_changed.connect(self._sync_header_and_nav)

        self.pipeline_page.navigate_home.connect(lambda: self.window.select("home"))
        self.whisper_page.navigate_home.connect(lambda: self.window.select("home"))
        self.whisper_page.navigate_asr_settings.connect(lambda: self._open_settings_tab(2))
        self.whisper_page.srt_generated.connect(self._on_srt_generated)
        self.subtitle_page.navigate_home.connect(lambda: self.window.select("home"))
        self.subtitle_page.navigate_llm_settings.connect(lambda: self._open_settings_tab(1))

        self.settings_page.open_wizard_requested.connect(self._open_setup_wizard)
        self.settings_page.settings_changed.connect(self._on_settings_changed)
        self.settings_page.llm_dir_changed.connect(self._set_model_dir)
        self.settings_page.whisper_dir_changed.connect(lambda: self.get_whisper_models(do_scan=True))
        self.settings_page.tools_changed.connect(self._on_tools_changed)
        self.settings_page.reduce_motion_changed.connect(self.window.header.set_reduce_motion)

        self.window.select("home")

    # ------------------------------------------------------------ navigation & sync
    def _open_settings_tab(self, idx: int) -> None:
        self.window.select("settings")
        self.settings_page.select_tab(idx)

    def _on_home_files_dropped(self, raw_paths: List[str]) -> None:
        expanded: List[str] = []
        valid_all = SUPPORTED_MEDIA | SUPPORTED_SUBTITLE
        for p_str in raw_paths:
            p = Path(p_str)
            if p.is_dir():
                expanded.extend(scan_directory(str(p), valid_all))
            elif p.suffix.lower() in valid_all:
                expanded.append(str(p))

        if not expanded:
            return
        has_media = any(Path(f).suffix.lower() in SUPPORTED_MEDIA for f in expanded)
        if has_media:
            self.pipeline_page.add_files(expanded)
            self.window.select("pipeline")
        else:
            self.subtitle_page.add_files(expanded)
            self.window.select("subtitle")

    def _on_settings_changed(self) -> None:
        self.home_page.refresh_all()
        self._sync_header_and_nav()

    def _sync_header_and_nav(self) -> None:
        # LLM state
        llm_mode = current_mode(self.config_manager)
        if llm_mode == MODE_REMOTE:
            prof = active_profile(self.config_manager)
            rname = prof.get("name", "遠端") if prof else "遠端"
            self.window.header.set_llm_state(
                running=False, mode="remote", remote_name=rname
            )
            foot_llm = f"LLM  ✓ {rname[:12]}"
        elif self.llm_service.running:
            model = self.llm_service.active_model_name or self.get_current_model()
            port = self.llm_service.port
            self.window.header.set_llm_state(
                running=True, port=port, model=model, mode="local"
            )
            foot_llm = f"LLM  ● :{port}"
        else:
            self.window.header.set_llm_state(running=False, mode="local")
            foot_llm = "LLM  ○ 未啟動"

        # ASR state
        backend = current_asr_backend(self.config_manager)
        if backend == BACKEND_WHISPER_CLI:
            wmodel = self.config_manager.get("whisper.last_model", "")
            self.window.header.set_asr_state(
                mode="whisper_cli", running=False, model_name=wmodel
            )
            foot_asr = f"ASR  ○ CLI"
        else:
            asr_mode = self.config_manager.get("asr_server.mode", "local_server")
            cfg = resolve_asr_api_config(self.config_manager)
            if asr_mode == "local_server":
                if self.asr_service.running:
                    self.window.header.set_asr_state(
                        mode="local_server",
                        running=True,
                        port=self.asr_service.port,
                        alias=self.asr_service.active_model_name or cfg.model,
                    )
                    foot_asr = f"ASR  ● :{self.asr_service.port}"
                else:
                    self.window.header.set_asr_state(mode="local_server", running=False)
                    foot_asr = "ASR  ○ 未啟動"
            else:
                self.window.header.set_asr_state(
                    mode="external_api", running=True, alias=cfg.model
                )
                foot_asr = "ASR  ✓ API"

        self.window.nav.set_engine_footer(foot_llm, foot_asr)
        any_running = self.llm_service.running or self.asr_service.running
        self.window.nav.set_busy("home", any_running, "ok" if any_running else "idle")

    # ------------------------------------------------------------ lifecycle
    def _request_close(self) -> bool:
        self.manga_page._closing = True
        for fn in (
            self.subtitle_page.stop,
            self.whisper_page.stop,
            self.pipeline_page.stop,
        ):
            try:
                fn()
            except Exception:
                pass
        if self.manga_page.active:
            try:
                self.manga_page.cancel()
            except Exception:
                pass

        deadline = time.monotonic() + 3.0
        while self._workers_active() and time.monotonic() < deadline:
            try:
                self.app.processEvents()
            except Exception:
                break
            time.sleep(0.05)

        for label, service in (("LLM", self.llm_service), ("ASR", self.asr_service)):
            try:
                service.force_stop()
            except Exception as error:
                self.log("WARNING", f"關閉時無法停止 {label} 伺服器：{error}")

        for timer in (
            self.home_page._poll_timer,
            self.manga_page._poll_timer,
            self.window.drawer._poll_timer,
        ):
            try:
                timer.stop()
            except Exception:
                pass

        try:
            self.window.drawer.close_detached()
        except Exception:
            pass
        return True

    def _workers_active(self) -> bool:
        return bool(
            self.subtitle_page.translating
            or self.whisper_page.busy
            or self.pipeline_page.running
            or self.manga_page.active
        )

    # ------------------------------------------------------------ shared helpers
    def scan_models(self) -> None:
        if not self.model_dir.exists():
            self.log("WARNING", f"模型目錄不存在：{self.model_dir}")
            return
        models_list, added_count, removed_count = self.models.scan()
        if removed_count > 0:
            self.log("INFO", f"移除 {removed_count} 個不存在的模型")
        for m in models_list[-added_count:] if added_count > 0 else []:
            self.log("SUCCESS", f"發現新模型: {m['name']} ({m['size']})")
        self.home_page.refresh_llm_models()
        total = len(models_list)
        if removed_count > 0 or added_count > 0:
            self.log("INFO", f"掃描完成: 共 {total} 個模型 (+{added_count}, -{removed_count})")
        else:
            self.log("INFO", f"掃描完成: 共 {total} 個模型 (無變更)")

    def get_current_model(self) -> str:
        return self.home_page._llm_model_combo.currentText()

    def _set_model_dir(self, path: str) -> None:
        value = str(path).strip()
        if not value:
            return
        self.model_dir = Path(value).expanduser()
        self.models.scan_dir = self.model_dir
        self.config_manager.set("paths.model_dir", str(self.model_dir))
        self.scan_models()

    def _on_tools_changed(self) -> None:
        ffmpeg = self.tools.resolve("ffmpeg")
        ffprobe = self.tools.resolve("ffprobe")
        self.transcriber.set_media_tools(ffmpeg, ffprobe)
        self.llm_service.sync_executable()
        self.asr_service.sync_executable()
        self.log("INFO", f"媒體工具：ffmpeg={ffmpeg}；ffprobe={ffprobe}")

    def get_whisper_models(self, do_scan: bool = False) -> list:
        model_dir = self.config_manager.get("whisper.model_dir", "")
        if model_dir:
            self.whisper_models.scan_dir = Path(model_dir)
        if do_scan:
            self.whisper_models.scan()
            if self.whisper_models.last_scan_error:
                self.log("WARNING", self.whisper_models.last_scan_error)
        return self.whisper_models.list_models()

    def _on_srt_generated(self, srt_path: str) -> None:
        self.subtitle_page.load_file(srt_path)
        self.log("INFO", f"字幕已載入翻譯佇列：{Path(srt_path).name}")

    def _open_setup_wizard(self) -> None:
        wiz = SetupWizard(
            self.config_manager,
            self.tools,
            on_complete=self._apply_setup_wizard,
            parent=self.window,
        )
        wiz.exec()

    def _apply_setup_wizard(self, values: dict) -> None:
        model_dir = values.get("model_dir", "").strip()
        if model_dir:
            self._set_model_dir(model_dir)
        self._on_tools_changed()
        self.get_whisper_models(do_scan=True)
        self.settings_page.load_from_config()
        self.home_page.refresh_all()
        self._sync_header_and_nav()

    def log(self, level: str, message: str) -> None:
        log_bus.emit(level, message)

    def show(self) -> None:
        self.window.show()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    manager = LlamaManager(app)
    manager.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
