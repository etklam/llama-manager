"""UI and Pipeline integration tests for the Qwen3-ASR / OpenAI audio backend."""
from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from tkinterdnd2 import TkinterDnD

import whisper_tab
from asr_target import (
    ASR_SESSION_KEYS,
    ASR_SESSION_KEY_ID,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
)
from config_manager import ConfigManager
from llm_target import set_active_profile, set_mode, upsert_profile
from pipeline_card import PipelineCard
from pipeline_runner import PipelineRunner
from translation.preflight import PreflightPlan
from translation.server_probe import ServerInfo
from ui_theme import apply_theme
from utils.srt_parser import Cue, output_path_for
from whisper_transcription import Completed


@pytest.fixture(autouse=True)
def clean_asr_session_keys():
    ASR_SESSION_KEYS.clear()
    yield
    ASR_SESSION_KEYS.clear()


@pytest.fixture(scope="module")
def tk_root():
    try:
        root = TkinterDnD.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk display/runtime unavailable: {error}")
    root.withdraw()
    apply_theme(root)
    yield root
    root.destroy()


def test_whisper_tab_switches_to_qwen3_asr_api_and_snapshots_requests(
    tk_root, tmp_path, monkeypatch
):
    config_file = tmp_path / "config.json"
    cm = ConfigManager(str(config_file))
    cm.load()
    cm.set("whisper.download_dir", str(tmp_path / "dl"))

    tab = whisper_tab.WhisperTab(
        tk_root, cm, lambda: [], lambda: [], Mock(), transcriber=Mock()
    )
    monkeypatch.setattr(whisper_tab.messagebox, "showwarning", Mock())
    try:
        tk_root.update_idletasks()
        assert tab._backend_var.get() == BACKEND_WHISPER_CLI
        assert tab._cli_frame.winfo_manager() != ""
        assert tab._api_frame.winfo_manager() == ""

        # Switch to Qwen3-ASR API without any whisper-cli or .bin model present.
        tab._backend_radios[BACKEND_QWEN3_ASR_API].invoke()
        tk_root.update_idletasks()
        assert tab._backend_var.get() == BACKEND_QWEN3_ASR_API
        assert tab._cli_frame.winfo_manager() == ""
        assert tab._api_frame.winfo_manager() != ""
        assert tab.winfo_reqwidth() <= 1100

        tab._asr_base_url_var.set("http://127.0.0.1:8081/v1/audio/transcriptions")
        tab._asr_model_var.set("Qwen/Qwen3-ASR-1.7B")
        tab._asr_session_key_var.set("sk-session-secret")
        tab._save_settings()

        raw = json.loads(config_file.read_text(encoding="utf-8"))
        assert raw["whisper"]["backend"] == BACKEND_QWEN3_ASR_API
        assert raw["whisper"]["qwen3_asr"]["base_url"] == "http://127.0.0.1:8081/v1"
        assert "sk-session-secret" not in json.dumps(raw)
        assert ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID) == "sk-session-secret"

        # Local transcription succeeds with zero whisper-cli / .bin checks.
        thread = Mock()
        monkeypatch.setattr(whisper_tab.threading, "Thread", thread)
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"mp4")
        tab._file_listbox_widget.add(str(clip))
        tab._start_transcription()

        thread.return_value.start.assert_called_once()
        files, template = thread.call_args.kwargs["args"]
        assert files == [str(clip)]
        assert template.backend == BACKEND_QWEN3_ASR_API
        assert template.asr_api.model == "Qwen/Qwen3-ASR-1.7B"
        assert template.asr_api.api_key == "sk-session-secret"

        # URL transcription also snapshots Qwen3-ASR API settings.
        thread.reset_mock()
        tab._busy = False
        tab._url_text.insert("1.0", "https://example.com/audio")
        tab._start_url_transcription()

        thread.return_value.start.assert_called_once()
        urls, _out_dir, build_req = thread.call_args.kwargs["args"]
        assert urls == ["https://example.com/audio"]
        snap = build_req("downloaded.m4a")
        # Mutate UI after start -> frozen snapshot stays intact.
        tab._asr_model_var.set("mutated-model")
        snap_after = build_req("downloaded2.m4a")
        assert snap.backend == BACKEND_QWEN3_ASR_API
        assert snap_after.asr_api.model == "Qwen/Qwen3-ASR-1.7B"
        assert snap_after.asr_api.api_key == "sk-session-secret"
    finally:
        tab.destroy()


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


def test_pipeline_and_card_reject_same_port_conflict_for_local_llm_and_asr(tmp_path):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
    cm.set("whisper.qwen3_asr.base_url", "http://127.0.0.1:8080/v1")
    cm.set("whisper.qwen3_asr.model", "qwen3-asr")
    cm.set("llm.mode", "local")

    # PipelineCard gate catches same-port conflict before starting worker.
    card = object.__new__(PipelineCard)
    card._config = cm
    card._pipeline_runner = None
    card._get_server_running = lambda: True
    card._get_port = lambda: 8080
    card._pipe_files = ["clip.mp4"]
    with patch("pipeline_card.messagebox.showwarning") as warn:
        PipelineCard._start_pipeline(card)
    assert warn.call_args[0][0] == "連接埠衝突"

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


def test_pipeline_card_displays_active_asr_backend_and_disables_bin_combo(
    tk_root, tmp_path
):
    cm = ConfigManager(str(tmp_path / "config.json"))
    cm.load()
    card = PipelineCard(
        tk_root,
        config_manager=cm,
        get_server_running=lambda: False,
        get_port=lambda: 8080,
        get_current_model=lambda: "",
        get_whisper_models=lambda: [{"name": "tiny", "path": "tiny.bin"}],
        on_log=Mock(),
    )
    try:
        card.populate_models()
        assert "whisper.cpp" in card._asr_label.cget("text")
        assert str(card._pipe_wmodel_combo.cget("state")) == "readonly"

        cm.set("whisper.backend", BACKEND_QWEN3_ASR_API)
        cm.set("whisper.qwen3_asr.model", "Qwen/Qwen3-ASR-0.6B")
        card.populate_models()
        assert "Qwen3-ASR API" in card._asr_label.cget("text")
        assert "Qwen/Qwen3-ASR-0.6B" in card._asr_label.cget("text")
        assert str(card._pipe_wmodel_combo.cget("state")) == "disabled"
    finally:
        card.destroy()
