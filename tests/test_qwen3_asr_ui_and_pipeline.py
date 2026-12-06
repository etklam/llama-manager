"""UI and Pipeline integration tests for the Qwen3-ASR / OpenAI audio backend."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from asr_target import (
    ASR_SESSION_KEYS,
    ASR_SESSION_KEY_ID,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
)
from config_manager import ConfigManager
from llm_target import set_active_profile, set_mode, upsert_profile
from pipeline_runner import PipelineRunner
from tool_manager import ToolManager
from translation.preflight import PreflightPlan
from translation.server_probe import ServerInfo
from ui_helpers import CHANNEL_PIPELINE, CHANNEL_WHISPER, run_bus
from ui_qt.pipeline_page import PipelinePage
from ui_qt.settings_page import SettingsPage
from ui_qt.theme import ThemeManager
from ui_qt.whisper_page import WhisperPage
from utils.srt_parser import Cue, output_path_for
from whisper_transcription import Completed


@pytest.fixture(autouse=True)
def clean_asr_session_keys():
    ASR_SESSION_KEYS.clear()
    yield
    ASR_SESSION_KEYS.clear()


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_whisper_and_settings_switch_to_qwen3_asr_api_and_snapshot_requests(
    qt_app, tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    config_file.write_text("{}", encoding="utf-8")
    cm = ConfigManager(str(config_file))
    cm.load()
    cm.set("whisper.download_dir", str(tmp_path / "dl"))

    tools = ToolManager(cm, tmp_path)
    tm = ThemeManager(qt_app, "dark")
    settings = SettingsPage(cm, tools, tm, tmp_path, tmp_path)
    tab = WhisperPage(
        cm, lambda: [], lambda: [], transcriber=Mock(), asr_running_cb=lambda: True
    )
    monkeypatch.setattr(QMessageBox, "warning", Mock())
    try:
        assert cm.get("whisper.backend") == BACKEND_WHISPER_CLI
        assert not tab._cli_opts_box.isHidden()
        assert tab._api_opts_info.isHidden()

        # Switch to Qwen3-ASR API without any whisper-cli or .bin model present.
        # TXT output is the mode that may use the API; SRT always stays on
        # whisper.cpp for accurate timing.
        settings._asr_backend_seg.set_value(BACKEND_QWEN3_ASR_API, emit=True)
        tab._output_seg.set_value("txt")
        tab.refresh_state()
        assert cm.get("whisper.backend") == BACKEND_QWEN3_ASR_API
        assert tab._cli_opts_box.isHidden()
        assert not tab._api_opts_info.isHidden()

        settings._asr_base_url_edit.setText("http://127.0.0.1:8081/v1/audio/transcriptions")
        settings._asr_model_combo.setCurrentText("Qwen/Qwen3-ASR-1.7B")
        settings._asr_sk_edit.setText("sk-session-secret")
        settings._save_asr_settings()

        raw = json.loads(config_file.read_text(encoding="utf-8"))
        assert raw["whisper"]["backend"] == BACKEND_QWEN3_ASR_API
        assert raw["whisper"]["qwen3_asr"]["base_url"] == "http://127.0.0.1:8081/v1"
        assert "sk-session-secret" not in json.dumps(raw)
        assert ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID) == "sk-session-secret"

        # Local transcription succeeds with zero whisper-cli / .bin checks.
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"mp4")
        tab.queue.add(str(clip))
        with patch("ui_qt.whisper_page.threading.Thread") as thread_cls:
            tab._start_local_transcription()

        thread_cls.return_value.start.assert_called_once()
        files, build_local_req = thread_cls.call_args.kwargs["args"]
        assert files == [str(clip)]
        local_req = build_local_req(str(clip))
        assert local_req.backend == BACKEND_QWEN3_ASR_API
        assert local_req.asr_api.model == "Qwen/Qwen3-ASR-1.7B"
        assert local_req.asr_api.api_key == "sk-session-secret"

        # URL transcription also snapshots Qwen3-ASR API settings.
        tab._busy = False
        tab._input_mode_seg.set_value("url", emit=True)
        tab._url_edit.setPlainText("https://example.com/audio")
        with patch("ui_qt.whisper_page.threading.Thread") as thread_cls:
            tab._start_url_transcription()

        thread_cls.return_value.start.assert_called_once()
        urls, _out_dir, build_url_req = thread_cls.call_args.kwargs["args"]
        assert urls == ["https://example.com/audio"]
        snap = build_url_req("downloaded.m4a")
        # Mutate UI/config after start -> frozen snapshot stays intact.
        settings._asr_model_combo.setCurrentText("mutated-model")
        settings._save_asr_settings()
        snap_after = build_url_req("downloaded2.m4a")
        assert snap.backend == BACKEND_QWEN3_ASR_API
        assert snap_after.asr_api.model == "Qwen/Qwen3-ASR-1.7B"
        assert snap_after.asr_api.api_key == "sk-session-secret"
    finally:
        run_bus.clear(CHANNEL_WHISPER)
        tab.close()
        tab.deleteLater()
        settings.close()
        settings.deleteLater()
        qt_app.processEvents()


def test_pipeline_qwen3_asr_with_remote_llm_needs_no_llama_server_or_whisper_cli(
    tmp_path,
):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
    cm.set("whisper.qwen3_asr.base_url", "http://127.0.0.1:8081/v1")
    cm.set("whisper.qwen3_asr.model", "qwen3-asr")
    pid = upsert_profile(
        cm,
        {
            "id": "",
            "name": "Remote LAN",
            "base_url": "http://192.168.1.10:8000/v1",
            "model": "remote-translator",
            "api_key_env": "",
            "max_workers": 2,
            "proxy": "",
        },
    )
    set_active_profile(cm, pid)
    set_mode(cm, "remote")

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    srt = media.with_suffix(".srt")
    cue = Cue(line=1, start_time=0, end_time=1000, text="你好")

    transcriber = Mock()

    def fake_transcribe(request, **_kwargs):
        assert request.backend == BACKEND_QWEN3_ASR_API
        assert request.asr_api.base_url == "http://127.0.0.1:8081/v1"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return Completed(srt)

    transcriber.transcribe.side_effect = fake_transcribe
    runner = PipelineRunner(
        cm,
        Mock(side_effect=AssertionError("local port must not be read")),
        Mock(side_effect=AssertionError("local model must not be read")),
        Mock(side_effect=AssertionError("whisper model path must not be resolved")),
        lambda: [],
        Mock(),
        Mock(),
        Mock(),
        transcriber=transcriber,
    )

    with patch("pipeline_runner.run_preflight", side_effect=AssertionError("no local probe")), \
         patch("pipeline_runner.LocalLLMTranslator") as translator_cls:
        translator_cls.return_value.translate_srt.return_value = [cue]
        runner.run([str(media)], "zh-tw", "ja", False, Path(""), "", "")

    assert runner.startup_error is None
    assert runner.failed_files == 0
    assert translator_cls.call_args[0][0]["target"].mode == "remote"
    translated = Path(output_path_for(str(srt), "zh-tw", False))
    assert "你好" in translated.read_text(encoding="utf-8")


def test_pipeline_qwen3_asr_on_8081_with_local_translation_on_8080_succeeds(tmp_path):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
    cm.set("whisper.qwen3_asr.base_url", "http://127.0.0.1:8081/v1")
    cm.set("whisper.qwen3_asr.model", "qwen3-asr")
    cm.set("llm.mode", "local")

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media")
    srt = media.with_suffix(".srt")
    cue = Cue(line=1, start_time=0, end_time=1000, text="Hello")

    transcriber = Mock()

    def fake_transcribe(request, **_kwargs):
        assert request.backend == BACKEND_QWEN3_ASR_API
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        return Completed(srt)

    transcriber.transcribe.side_effect = fake_transcribe
    runner = PipelineRunner(
        cm,
        lambda: 8080,
        lambda: "local-translator",
        Mock(side_effect=AssertionError("whisper model path must not be resolved")),
        lambda: [],
        Mock(),
        Mock(),
        Mock(),
        transcriber=transcriber,
    )

    with patch(
        "pipeline_runner.run_preflight",
        return_value=PreflightPlan(
            reachable=True, workers=2, info=ServerInfo(reachable=True, slots=2)
        ),
    ), patch("pipeline_runner.LocalLLMTranslator") as translator_cls:
        translator_cls.return_value.translate_srt.return_value = [cue]
        runner.run([str(media)], "zh-tw", "ja", False, Path(""), "", "")

    assert runner.startup_error is None
    assert runner.failed_files == 0
    transcriber.transcribe.assert_called_once()
    translator_cls.return_value.translate_srt.assert_called_once()


def test_pipeline_and_page_reject_same_port_conflict_for_local_llm_and_asr(qt_app, tmp_path):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
    cm.set("whisper.qwen3_asr.base_url", "http://127.0.0.1:8080/v1")
    cm.set("whisper.qwen3_asr.model", "qwen3-asr")
    cm.set("llm.mode", "local")

    # PipelinePage gate catches same-port conflict before starting worker.
    page = PipelinePage(
        config_manager=cm,
        get_server_running=lambda: True,
        get_port=lambda: 8080,
        get_current_model=lambda: "local-translator",
        get_whisper_models=lambda: [],
        asr_running_cb=lambda: True,
    )
    try:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"mp4")
        page.add_files([str(clip)])
        with patch.object(QMessageBox, "warning") as warn:
            page._start_pipeline()
        assert warn.call_args[0][1] == "連接埠衝突"
    finally:
        run_bus.clear(CHANNEL_PIPELINE)
        page.close()
        page.deleteLater()
        qt_app.processEvents()

    # PipelineRunner also guards against same-port conflict.
    transcriber = Mock()
    runner = PipelineRunner(
        cm,
        lambda: 8080,
        lambda: "local-translator",
        lambda d, n: n,
        lambda: [],
        Mock(),
        Mock(),
        Mock(),
        transcriber=transcriber,
    )
    with patch("pipeline_runner.run_preflight", side_effect=AssertionError("must fail before probe")):
        runner.run(["clip.mp4"], "zh-tw", "ja", False, Path(""), "", "")

    assert runner.startup_error is not None and "連接埠" in runner.startup_error
    transcriber.transcribe.assert_not_called()


def test_pipeline_page_displays_active_asr_backend_and_hides_bin_row(
    qt_app, tmp_path
):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    page = PipelinePage(
        config_manager=cm,
        get_server_running=lambda: False,
        get_port=lambda: 8080,
        get_current_model=lambda: "",
        get_whisper_models=lambda: [{"name": "tiny", "path": "tiny.bin"}],
        asr_running_cb=lambda: True,
    )
    try:
        page.refresh_state()
        assert "whisper.cpp" in page._asr_status.text
        assert not page._wmodel_row.isHidden()

        cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
        cm.set("whisper.qwen3_asr.model", "Qwen/Qwen3-ASR-0.6B")
        cm.set("asr_server.mode", "local_server")
        page.refresh_state()
        assert "本地 ASR 已啟動" in page._asr_status.text
        assert "Qwen/Qwen3-ASR-0.6B" in page._asr_status.text
        assert page._wmodel_row.isHidden()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()
