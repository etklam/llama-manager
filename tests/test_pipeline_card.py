"""PySide6 UI tests for ui_qt.pipeline_page.PipelinePage."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from asr_target import BACKEND_QWEN3_ASR_API, BACKEND_WHISPER_CLI, set_asr_backend
from config_manager import ConfigManager
from llm_target import MODE_LOCAL, MODE_REMOTE, set_mode
from ui_helpers import CHANNEL_PIPELINE, log_bus, run_bus
from ui_qt.pipeline_page import PipelinePage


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


def _make_page(cm: ConfigManager, *, server_running: bool = False, asr_running: bool = False,
               whisper_models: list | None = None) -> PipelinePage:
    return PipelinePage(
        config_manager=cm,
        get_server_running=lambda: server_running,
        get_port=lambda: int(cm.get("server.port", 8080)),
        get_current_model=lambda: "qwen3-test",
        get_whisper_models=lambda: whisper_models if whisper_models is not None else [
            {"name": "ggml-base", "path": "/tmp/ggml-base.bin"}
        ],
        asr_running_cb=lambda: asr_running,
    )


def test_pipeline_page_outcomes_and_retry_failed_button(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    page = _make_page(cm, server_running=True, asr_running=True)
    f1 = tmp_path / "ep01.srt"
    f2 = tmp_path / "ep02.srt"
    f1.write_text("1\n00:00:00,000 --> 00:00:01,000\na\n", encoding="utf-8")
    f2.write_text("1\n00:00:00,000 --> 00:00:01,000\nb\n", encoding="utf-8")
    page.add_files([str(f1), str(f2)])

    try:
        runner = MagicMock()
        runner.startup_error = None
        runner.failed_files = 1
        page._pipeline_runner = runner
        page.queue.set_item_status(str(f1), "running", "翻譯中")
        page.queue.set_item_status(str(f2), "done", "完成")

        page._on_done_ui(False)
        assert page.footer.progress_bar.property("status") == "error"
        assert "1 個檔案失敗" in page.footer.status_line.text
        assert page.footer.primary_btn.isEnabled()
        assert not page.footer.stop_btn.isEnabled()
        assert not page._retry_failed_btn.isHidden()
        assert page.queue.failed_files() == [str(f1)]

        runner.startup_error = "無法連線至 LLM"
        page._on_done_ui(False)
        assert page.footer.progress_bar.property("status") == "error"
        assert "無法啟動：無法連線至 LLM" in page.footer.status_line.text

        runner.startup_error = None
        runner.failed_files = 0
        page._on_done_ui(True)
        assert page.footer.progress_bar.property("status") == "warn"
        assert page.footer.status_line.text == "已停止"

        page.queue.set_item_status(str(f1), "done", "完成")
        page._on_done_ui(False)
        assert page.footer.progress_bar.property("status") == "ok"
        assert page.footer.status_line.text == "全部完成"
        assert page._retry_failed_btn.isHidden()
    finally:
        run_bus.clear(CHANNEL_PIPELINE)
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_pipeline_step_updates_progress_and_logs_once_per_step(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    page = _make_page(cm, server_running=True)
    f1 = tmp_path / "a.srt"
    f2 = tmp_path / "b.srt"
    f1.write_text("1\n", encoding="utf-8")
    f2.write_text("2\n", encoding="utf-8")
    page.add_files([str(f1), str(f2)])

    captured = []
    unsub = log_bus.subscribe(lambda lvl, msg: captured.append((lvl, msg)), channels=(CHANNEL_PIPELINE,))
    try:
        page._on_step_ui("[1/2] 翻譯 a.srt")
        assert page.queue._statuses[str(f1)][0] == "running"
        assert page.footer.progress_bar.value() == 0

        page._on_step_ui("翻譯 a.srt: 5/10")
        assert page.footer.progress_bar.value() == 25

        page._on_file_done_ui(str(f1))
        assert page.queue._statuses[str(f1)][0] == "done"

        page._on_step_ui("Error: broken response")
        assert page.footer.status_line._state == "error"
        assert captured == [
            ("INFO", "[1/2] 翻譯 a.srt"),
            ("INFO", "翻譯 a.srt: 5/10"),
            ("ERROR", "Error: broken response"),
        ]
    finally:
        unsub()
        run_bus.clear(CHANNEL_PIPELINE)
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_pipeline_start_gates_and_whisper_model_resolution(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    w_file = tmp_path / "ggml-kotoba.bin"
    w_file.write_bytes(b"bin")
    sub = tmp_path / "ep01.srt"
    sub.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, text: warnings.append((title, text)))

    page_stopped = _make_page(cm, server_running=False, whisper_models=[{"name": "ggml-kotoba", "path": str(w_file)}])
    try:
        assert page_stopped._resolve_whisper_model_path(str(tmp_path), "ggml-kotoba") == str(w_file)

        # Toggle whisper model row visibility by ASR backend
        set_asr_backend(cm, BACKEND_QWEN3_ASR_API)
        page_stopped.refresh_state()
        assert page_stopped._wmodel_row.isHidden()

        set_asr_backend(cm, BACKEND_WHISPER_CLI)
        page_stopped.refresh_state()
        assert not page_stopped._wmodel_row.isHidden()

        # Local mode requires running LLM
        set_mode(cm, MODE_LOCAL)
        page_stopped.add_files([str(sub)])
        page_stopped._start_pipeline()
        assert len(warnings) == 1
        assert warnings[0][0] == "本地 LLM 未啟動"
        assert not page_stopped.running
    finally:
        page_stopped.close()
        page_stopped.deleteLater()
        qt_app.processEvents()

    # Remote mode does not require local LLM running
    set_mode(cm, MODE_REMOTE)
    page_remote = _make_page(cm, server_running=False)
    try:
        page_remote.add_files([str(sub)])
        fake_runner = MagicMock()
        fake_runner.running = False
        with patch("ui_qt.pipeline_page.PipelineRunner", return_value=fake_runner), \
             patch("ui_qt.pipeline_page.threading.Thread") as thread_cls:
            page_remote._start_pipeline()
            thread_cls.assert_called_once()
            thread_cls.return_value.start.assert_called_once()
    finally:
        run_bus.clear(CHANNEL_PIPELINE)
        page_remote.close()
        page_remote.deleteLater()
        qt_app.processEvents()
