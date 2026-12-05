"""PySide6 UI tests for ui_qt.whisper_page.WhisperPage URL & local transcription flows."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from asr_target import BACKEND_WHISPER_CLI, set_asr_backend
from config_manager import ConfigManager
from transcription_runner import TranscriptionBatchReport
from ui_helpers import CHANNEL_WHISPER, run_bus
from ui_qt.whisper_page import WhisperPage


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
    set_asr_backend(cm, BACKEND_WHISPER_CLI)
    return cm


def _make_page(cm: ConfigManager, whisper_cli: Path, model_path: Path) -> WhisperPage:
    cm.set("whisper.cli_path", str(whisper_cli))
    cm.set("whisper.model_dir", str(model_path.parent))
    cm.set("whisper.last_model", model_path.stem)
    return WhisperPage(
        config_manager=cm,
        get_whisper_models=lambda: [{"name": model_path.stem, "path": str(model_path)}],
        scan_whisper_models=lambda: [{"name": model_path.stem, "path": str(model_path)}],
    )


def test_whisper_url_start_snapshots_and_locks_ui(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    cli = tmp_path / "whisper-cli"
    cli.write_bytes(b"cli")
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"bin")
    out_dir = tmp_path / "dl"

    page = _make_page(cm, cli, model)
    page._input_mode_seg.set_value("url", emit=True)
    page._skip_exist_check.setChecked(True)
    page._url_edit.setPlainText("https://youtu.be/abc123\nhttps://youtu.be/xyz789\n")
    page._download_dir_edit.setText(str(out_dir))

    try:
        with patch("ui_qt.whisper_page.threading.Thread") as thread_cls:
            page._start_url_transcription()

        assert page.busy is True
        assert not page.footer.primary_btn.isEnabled()
        assert page.footer.stop_btn.isEnabled()
        assert not page._input_mode_seg.isEnabled()
        assert page._url_edit.isReadOnly()
        assert out_dir.is_dir()

        thread_cls.assert_called_once()
        target_fn = thread_cls.call_args.kwargs["target"]
        args = thread_cls.call_args.kwargs["args"]
        kwargs = thread_cls.call_args.kwargs["kwargs"]
        assert target_fn == page._runner.run_urls
        assert args[0] == ["https://youtu.be/abc123", "https://youtu.be/xyz789"]
        assert args[1] == out_dir.resolve()
        assert kwargs["skip_existing"] is True

        # Calling start again while busy is a no-op
        with patch("ui_qt.whisper_page.threading.Thread") as thread_cls2:
            page._start_url_transcription()
            thread_cls2.assert_not_called()
    finally:
        run_bus.clear(CHANNEL_WHISPER)
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_whisper_url_invalid_input_warns_and_failure_report_marks_error(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    cli = tmp_path / "whisper-cli"
    cli.write_bytes(b"cli")
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"bin")

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, t, m: warnings.append((t, m)))

    page = _make_page(cm, cli, model)
    page._input_mode_seg.set_value("url", emit=True)
    page._url_edit.setPlainText("")
    page._download_dir_edit.setText(str(tmp_path / "dl"))

    try:
        with patch("ui_qt.whisper_page.threading.Thread") as thread_cls:
            page._start_url_transcription()
            thread_cls.assert_not_called()
        assert len(warnings) == 1
        assert not page.busy

        # Failure batch report sets error outcome and unlocks UI
        page._begin_run("網址轉錄")
        page._runner.last_report = TranscriptionBatchReport(
            total=1, completed=0, failed=1, stopped=False
        )
        page._on_worker_finished(False)
        assert page.busy is False
        assert page.footer.progress_bar.property("status") == "error"
        assert "失敗 1 個" in page.footer.status_line.text
        assert page.footer.primary_btn.isEnabled()
        assert not page.footer.stop_btn.isEnabled()
        assert page._input_mode_seg.isEnabled()
        assert not page._url_edit.isReadOnly()
    finally:
        run_bus.clear(CHANNEL_WHISPER)
        page.close()
        page.deleteLater()
        qt_app.processEvents()
