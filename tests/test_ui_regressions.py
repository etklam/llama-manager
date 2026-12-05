"""Regression tests for PySide6 MainWindow run_bus coordination, MangaPage lifecycle, and WCAG contrast."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

from config_manager import ConfigManager
from ui_helpers import CHANNEL_PIPELINE, CHANNEL_TRANSLATE, RunState, run_bus
from ui_qt.manga_page import MangaPage
from ui_qt.shell import MainWindow
from ui_qt.theme import ThemeManager
from ui_tokens import PALETTES, audit_failures


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_config(tmp_path: Path) -> ConfigManager:
    cfg = tmp_path / "config.json"
    cfg.write_text("{}", encoding="utf-8")
    cm = ConfigManager(config_path=cfg)
    cm.load()
    return cm


def test_wcag_contrast_audit_all_palettes_pass():
    assert list(PALETTES) == ["dark", "light"]
    assert audit_failures() == []


def test_main_window_run_state_preserves_other_active_channel(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    tm = ThemeManager(qt_app, "dark")
    win = MainWindow(cm, tm, channels=(CHANNEL_PIPELINE, CHANNEL_TRANSLATE))
    win.drawer._poll_timer.stop()

    try:
        run_bus.begin(CHANNEL_TRANSLATE, "翻譯 ep01.srt", "進度 1/4")
        run_bus.begin(CHANNEL_PIPELINE, "管線 queue", "步驟 1/2")
        run_bus.end(CHANNEL_PIPELINE, "管線 queue", "ok", "完成")

        # TRANSLATE is still active, so header must still display TRANSLATE
        assert win.header._run_label.text() == "翻譯 ep01.srt"

        run_bus.end(CHANNEL_TRANSLATE, "翻譯 ep01.srt", "ok", "全部完成")
        assert win.header._run_label.text() == "翻譯 ep01.srt"

        run_bus.clear(CHANNEL_TRANSLATE)
        run_bus.clear(CHANNEL_PIPELINE)
        win._on_run_state(RunState(CHANNEL_TRANSLATE, "", "idle"))
        assert win.header._run_label.text() == "閒置"
    finally:
        run_bus.clear(CHANNEL_TRANSLATE)
        run_bus.clear(CHANNEL_PIPELINE)
        win.close()
        win.deleteLater()
        qt_app.processEvents()


def test_manga_page_event_lifecycle_and_terminal_outcomes(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    page = MangaPage(MagicMock(), cm)
    page._poll_timer.stop()

    try:
        page.run_id = 7
        page._set_running(True)

        page._handle_event({"run_id": 7, "stage": "loading", "model": "glm-ocr.gguf"})
        assert "glm-ocr.gguf" in page.footer.status_line.text

        page._handle_event({"run_id": 7, "stage": "ocr", "current": 2, "total": 4})
        assert "辨識 2/4" in page.footer.status_line.text
        assert page.footer.progress_bar.value() == 25

        page._handle_event({"run_id": 7, "stage": "diagnostic", "diagnostic": {"status": "ok"}})
        assert "Vulkan ok" in page.footer.status_line.text

        page._handle_event(
            {
                "run_id": 7,
                "stage": "done",
                "report": {
                    "status": "completed",
                    "stages": [{"status": "verified"}],
                    "counts": {"success": 4, "failed": 0, "needs_review": 0, "pending": 0},
                    "failures": 0,
                },
            }
        )
        assert page.active is False
        assert page.footer.progress_bar.property("status") == "ok"
        assert "completed" in page.footer.status_line.text

        # restore_error escalates to error even when counts succeeded
        page._set_running(True)
        page._handle_event(
            {
                "run_id": 7,
                "stage": "done",
                "report": {
                    "status": "completed",
                    "stages": [],
                    "counts": {"success": 1, "failed": 0, "needs_review": 0, "pending": 0},
                    "failures": 0,
                    "restore_error": "port stuck",
                },
            }
        )
        assert page.footer.progress_bar.property("status") == "error"
        assert "還原失敗：port stuck" in page.footer.status_line.text

        # cancelled outcome maps to warn
        page._set_running(True)
        page._handle_event(
            {
                "run_id": 7,
                "stage": "done",
                "report": {
                    "status": "cancelled",
                    "stages": [],
                    "counts": {"success": 0, "failed": 0, "needs_review": 0, "pending": 0},
                    "failures": 0,
                },
            }
        )
        assert page.footer.progress_bar.property("status") == "warn"
    finally:
        run_bus.clear("manga")
        page.close()
        page.deleteLater()
        qt_app.processEvents()
