"""PySide6 shell tests for LlamaManager, MainWindow, TopHeaderBar, and LogDrawer."""
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

import llama_manager
from asr_target import BACKEND_QWEN3_ASR_API, set_asr_backend
from ui_helpers import (
    CHANNEL_APP,
    CHANNEL_ASR_SERVER,
    CHANNEL_SERVER,
    CHANNEL_TRANSLATE,
    LOG_DRAIN_MAX,
    log_bus,
    run_bus,
)
from ui_qt.shell import LogDrawer


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _boot_manager(qt_app, tmp_path: Path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with patch("llama_manager.user_data_dir", return_value=tmp_path):
        mgr = llama_manager.LlamaManager(qt_app)
    # Stop polling timers immediately unless the test specifically ticks them
    mgr.home_page._poll_timer.stop()
    mgr.manga_page._poll_timer.stop()
    return mgr


def test_desktop_shell_surfaces_theme_and_header_pills(qt_app, tmp_path):
    mgr = _boot_manager(qt_app, tmp_path)
    try:
        assert mgr.window.minimumWidth() >= 1100
        assert mgr.window.minimumHeight() >= 720
        assert mgr.window.nav.keys == ["home", "pipeline", "whisper", "subtitle", "manga", "settings"]

        for key in mgr.window.nav.keys:
            mgr.window.select(key)
            assert mgr.window.current == key

        # Theme toggles between dark and light and persists
        assert mgr.theme.palette.dark is True
        mgr.window.toggle_theme()
        assert mgr.theme.palette.dark is False
        assert mgr.config_manager.get("ui.theme") == "light"
        mgr.window.toggle_theme()
        assert mgr.theme.palette.dark is True

        # Header pills reflect both LLM and ASR server states simultaneously
        assert "CLI" in mgr.window.header.asr_pill.text()
        set_asr_backend(mgr.config_manager, BACKEND_QWEN3_ASR_API)
        mgr.config_manager.set("asr_server.mode", "local_server")
        mgr.server._process = None
        with patch.object(type(mgr.llm_service), "running", True), \
             patch.object(type(mgr.llm_service), "port", 8080), \
             patch.object(type(mgr.asr_service), "running", True), \
             patch.object(type(mgr.asr_service), "port", 8081):
            mgr.llm_service.active_model_name = "qwen3-30b"
            mgr.asr_service.active_model_name = "qwen3-asr"
            mgr._sync_header_and_nav()

        assert ":8080" in mgr.window.header.llm_pill.text()
        assert ":8081" in mgr.window.header.asr_pill.text()
        assert ":8080" in mgr.window.nav._foot_llm.text()
        assert ":8081" in mgr.window.nav._foot_asr.text()
    finally:
        for ch in (CHANNEL_APP, CHANNEL_SERVER, CHANNEL_ASR_SERVER, CHANNEL_TRANSLATE):
            run_bus.clear(ch)
        mgr._request_close()
        mgr.window.close()
        mgr.window.deleteLater()
        qt_app.processEvents()


def test_log_drawer_batching_filtering_and_detach(qt_app):
    drawer = LogDrawer((CHANNEL_APP, CHANNEL_SERVER, CHANNEL_ASR_SERVER, CHANNEL_TRANSLATE))
    drawer._poll_timer.stop()
    try:
        total = LOG_DRAIN_MAX + 15
        for i in range(total):
            drawer.enqueue_log("INFO", f"msg-{i}", CHANNEL_SERVER)

        drawer.poll()
        assert len(drawer._history) == LOG_DRAIN_MAX
        drawer.poll()
        assert len(drawer._history) == total

        drawer.enqueue_log("ERROR", "asr boom", CHANNEL_ASR_SERVER)
        drawer.enqueue_log("WARNING", "translate warn", CHANNEL_TRANSLATE)
        drawer.poll()

        # Summary badge increments while drawer is collapsed, resets on open
        assert not drawer._summary_badge.isHidden()
        drawer.show_drawer(True)
        assert drawer.visible is True
        assert drawer._summary_badge.isHidden()

        # Filter by channel & error/search
        drawer._view.set_channel_filter(CHANNEL_ASR_SERVER)
        assert drawer._view.plain_text().count("asr boom") == 1
        assert "translate warn" not in drawer._view.plain_text()

        drawer._view.set_channel_filter("__all__")
        drawer._view.set_errors_only(True)
        txt = drawer._view.plain_text()
        assert "asr boom" in txt and "translate warn" in txt and "msg-0" not in txt

        drawer._view._search_edit.setText("asr boom")
        assert drawer._view.plain_text().count("asr boom") == 1
        assert "translate warn" not in drawer._view.plain_text()

        # Detach opens dialog cleanly and close_detached cleans up
        dlg = drawer.detach()
        assert drawer.detached is dlg
        assert "asr boom" in drawer._detached_view.plain_text()
        drawer.close_detached()
        assert drawer.detached is None
    finally:
        drawer.close()
        drawer.deleteLater()
        qt_app.processEvents()


def test_request_close_stops_workers_and_both_dual_servers(qt_app, tmp_path):
    mgr = _boot_manager(qt_app, tmp_path)
    try:
        with patch.object(mgr.subtitle_page, "stop") as st_sub, \
             patch.object(mgr.whisper_page, "stop") as st_whi, \
             patch.object(mgr.pipeline_page, "stop") as st_pip, \
             patch.object(mgr.llm_service, "force_stop") as fs_llm, \
             patch.object(mgr.asr_service, "force_stop") as fs_asr:
            closed = mgr._request_close()

        assert closed is True
        st_sub.assert_called_once()
        st_whi.assert_called_once()
        st_pip.assert_called_once()
        fs_llm.assert_called_once()
        fs_asr.assert_called_once()
        assert mgr.manga_page._closing is True
    finally:
        mgr.window.close()
        mgr.window.deleteLater()
        qt_app.processEvents()
