"""PySide6 UI tests for ui_qt.manga_page.MangaPage."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from config_manager import ConfigManager
from manga.runner import RunSnapshot
from manga.store import write_json
from ui_helpers import CHANNEL_MANGA, run_bus
from ui_qt.manga_page import MangaPage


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


def _make_valid_manga_assets(tmp_path: Path):
    exe = tmp_path / "llama-server"
    ocr = tmp_path / "ocr.gguf"
    mm = tmp_path / "ocr-mmproj.gguf"
    trans = tmp_path / "trans.gguf"
    for f in (exe, ocr, mm, trans):
        f.write_bytes(b"bin")
    p1 = tmp_path / "001.png"
    p2 = tmp_path / "002.png"
    for p in (p1, p2):
        Image.new("RGB", (32, 32), color=(240, 240, 240)).save(p)
    out = tmp_path / "out"
    out.mkdir()
    return {
        "exe": exe,
        "ocr": ocr,
        "mm": mm,
        "trans": trans,
        "p1": p1,
        "p2": p2,
        "out": out,
    }


def _configure_page_inputs(page: MangaPage, assets: dict) -> None:
    page._text_edits["executable"].setText(str(assets["exe"]))
    page._text_edits["ocr_model"].setText(str(assets["ocr"]))
    page._text_edits["mmproj"].setText(str(assets["mm"]))
    page._text_edits["translation_model"].setText(str(assets["trans"]))
    page._text_edits["output"].setText(str(assets["out"]))
    page.device_combo.setCurrentText("Vulkan0")


def test_manga_page_add_reorder_remove_and_preview(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    assets = _make_valid_manga_assets(tmp_path)
    page = MangaPage(MagicMock(), cm)
    page._poll_timer.stop()

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileNames",
        lambda *_a, **_kw: ([str(assets["p1"]), str(assets["p2"])], "Images"),
    )
    try:
        page.add_files()
        assert page.files == [str(assets["p1"]), str(assets["p2"])]
        assert page.pages_list.count() == 2

        page.pages_list.setCurrentRow(0)
        page.move(1)
        assert page.files == [str(assets["p2"]), str(assets["p1"])]
        assert page.pages_list.currentRow() == 1

        page.pages_list.item(1).setSelected(True)
        page.remove()
        assert page.files == [str(assets["p2"])]
        assert page.pages_list.count() == 1
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_manga_page_start_builds_snapshot_and_poll_ignores_stale_run_id(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    assets = _make_valid_manga_assets(tmp_path)
    page = MangaPage(MagicMock(), cm)
    page._poll_timer.stop()
    _configure_page_inputs(page, assets)
    page.files = [str(assets["p1"])]
    page.refresh_pages()
    page.mode_seg.set_value("ocr")
    page.direction_seg.set_value("ltr")
    page.group_seg.set_value("page")
    page.review_check.setChecked(True)
    page.two_step_check.setChecked(True)

    captured_snapshots = []

    class _FakeRunner:
        def __init__(self, server, snapshot, notify, shutdown_check=None):
            captured_snapshots.append(snapshot)
            self.notify = notify
            self.shutdown_check = shutdown_check
            self.cancelled = False

        def cancel(self):
            self.cancelled = True

        def run(self):
            pass

    monkeypatch.setattr("ui_qt.manga_page.MangaRunner", _FakeRunner)
    try:
        with patch("ui_qt.manga_page.threading.Thread") as thread_cls:
            page.start()
            thread_cls.return_value.start.assert_called_once()

        assert page.active is True
        assert page.run_id == 1
        assert len(captured_snapshots) == 1
        snap = captured_snapshots[0]
        assert isinstance(snap, RunSnapshot)
        assert snap.files == (str(assets["p1"]),)
        assert snap.mode == "ocr"
        assert snap.direction == "ltr"
        assert snap.independent is True
        assert snap.review is True
        assert snap.two_step is True
        assert cm.get("manga.device") == "Vulkan0"

        # Save correction blocked while active
        page.page_location = (assets["out"] / "doc", "p1")
        with patch("ui_qt.manga_page.correct_page") as mock_correct:
            page.save_correction()
            mock_correct.assert_not_called()

        # Cancel forwards to runner
        page.cancel()
        assert page.runner.cancelled is True

        # Stale event with run_id != page.run_id is ignored
        page.events.put({"run_id": 0, "stage": "loading", "model": "stale-model"})
        page.poll()
        assert "stale-model" not in page.footer.status_line.text
    finally:
        run_bus.clear(CHANNEL_MANGA)
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_manga_page_discover_load_job_and_numeric_validation(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    assets = _make_valid_manga_assets(tmp_path)
    page = MangaPage(MagicMock(), cm)
    page._poll_timer.stop()
    _configure_page_inputs(page, assets)

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, t, m: warnings.append((t, m)))

    try:
        # Invalid numeric field rejects start() and marks field invalid
        page._numeric["ocr_context"].edit.setText("not-a-number")
        page.start()
        assert not page.active
        assert len(warnings) == 1
        assert page._numeric["ocr_context"].edit.property("invalid") is True

        # Tokens >= context fails validation
        page._numeric["ocr_context"].edit.setText("4096")
        page._numeric["ocr_tokens"].edit.setText("4096")
        page.start()
        assert not page.active
        assert len(warnings) == 2

        # Discover devices populates combo via queue + poll()
        with patch(
            "ui_qt.manga_page.inspect_runtime",
            return_value={"version": "v1", "device_list": "Vulkan1", "devices": ["Vulkan1", "Vulkan0"]},
        ):
            page.events.put(
                {
                    "run_id": page.run_id,
                    "stage": "devices",
                    "info": {"version": "v1", "device_list": "Vulkan1", "devices": ["Vulkan1", "Vulkan0"]},
                }
            )
            page.poll()
        assert [page.device_combo.itemText(i) for i in range(page.device_combo.count())] == ["Vulkan1", "Vulkan0"]

        # load_job restores full state
        job_path = tmp_path / "manga-job.json"
        write_json(
            job_path,
            {
                "files": [str(assets["p1"])],
                "executable": str(assets["exe"]),
                "output": str(assets["out"]),
                "source": "en",
                "locale": "zh-tw",
                "device": "Vulkan1",
                "ocr": {"model": str(assets["ocr"]), "mmproj": str(assets["mm"]), "context": 8192, "max_tokens": 2048, "temperature": 0.1},
                "translation": {"model": str(assets["trans"]), "context": 16384, "max_tokens": 4096, "temperature": 0.3},
                "mode": "retranslate",
                "independent": True,
                "direction": "vertical",
                "review": True,
                "two_step": True,
            },
        )
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_kw: (str(job_path), ""))
        page.load_job()
        assert page.files == [str(assets["p1"])]
        assert page.mode_seg.value() == "retranslate"
        assert page.group_seg.value() == "page"
        assert page.direction_seg.value() == "vertical"
        assert page.review_check.isChecked()
        assert page.two_step_check.isChecked()
        assert page._numeric["translation_context"].edit.text() == "16384"
        assert page._text_edits["source"].text() == "en"
    finally:
        run_bus.clear(CHANNEL_MANGA)
        page.close()
        page.deleteLater()
        qt_app.processEvents()
