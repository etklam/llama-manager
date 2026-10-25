"""The URL form captures Tk settings before starting the worker."""
import copy
import tkinter as tk
from pathlib import Path
from unittest.mock import Mock

import pytest
from tkinterdnd2 import TkinterDnD

import whisper_tab
from config_manager import ConfigManager, DEFAULT_CONFIG
from transcription_runner import TranscriptionBatchReport
from ui_theme import apply_theme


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


@pytest.fixture
def tab(tk_root, tmp_path, monkeypatch):
    config = ConfigManager(str(tmp_path / "config.json"))
    config._config = copy.deepcopy(DEFAULT_CONFIG)
    config._save_to_file = Mock()
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "ggml-tiny.bin"
    cli.touch()
    model.touch()
    config.set("whisper.cli_path", str(cli))
    config.set("whisper.model_dir", str(tmp_path))
    config.set("whisper.download_dir", str(tmp_path / "output"))
    instance = whisper_tab.WhisperTab(
        tk_root, config, lambda: [{"name": "tiny", "path": str(model)}],
        lambda: [], Mock(), transcriber=Mock())
    monkeypatch.setattr(whisper_tab.messagebox, "showwarning", Mock())
    yield instance
    instance.destroy()


def test_url_worker_uses_snapshot_and_disables_both_start_buttons(tab, monkeypatch):
    thread = Mock()
    monkeypatch.setattr(whisper_tab.threading, "Thread", thread)
    tab._url_text.insert("1.0", "https://youtu.be/first\nhttps://youtu.be/first\n")
    tab._start_url_transcription()

    assert tab._busy
    assert str(tab._start_btn.cget("state")) == "disabled"
    assert str(tab._url_start_btn.cget("state")) == "disabled"
    assert str(tab._stop_btn.cget("state")) == "normal"
    thread.return_value.start.assert_called_once()
    urls, output_dir, build_request = thread.call_args.kwargs["args"]
    assert urls == ["https://youtu.be/first"]
    assert output_dir == Path(tab._download_dir_var.get())

    original = build_request("first.m4a")
    tab._cli_var.set("another-cli")
    tab._threads_var.set(16)
    tab._lang_var.set("ja - Japanese")
    after = build_request("second.webm")
    assert after.cli_path == original.cli_path
    assert after.threads == original.threads
    assert after.language == original.language
    assert after.source == Path("second.webm")
    assert tab._config_manager.get("whisper.download_dir") == str(output_dir)


@pytest.mark.parametrize("url", ["", "file:///tmp/video.mp4", "not a URL"])
def test_invalid_url_does_not_start_worker(tab, monkeypatch, url):
    thread = Mock()
    monkeypatch.setattr(whisper_tab.threading, "Thread", thread)
    tab._url_text.insert("1.0", url)
    tab._start_url_transcription()
    thread.assert_not_called()
    whisper_tab.messagebox.showwarning.assert_called_once()
    assert not tab._busy


def test_failed_url_report_is_shown_as_error_and_releases_buttons(tab):
    tab._begin_run("URL transcription")
    tab._on_transcription_done(False, TranscriptionBatchReport(2, 1, 1, False))
    assert not tab._busy
    assert "失敗 1" in tab._progress_label.cget("text")
    assert tab._progress_bar.cget("style") == "Danger.Horizontal.TProgressbar"
    assert str(tab._start_btn.cget("state")) == "normal"
    assert str(tab._url_start_btn.cget("state")) == "normal"


def test_url_start_is_ignored_while_local_transcription_is_active(tab, monkeypatch):
    thread = Mock()
    monkeypatch.setattr(whisper_tab.threading, "Thread", thread)
    tab._begin_run("local transcription")
    tab._url_text.insert("1.0", "https://youtu.be/first")
    tab._start_url_transcription()
    thread.assert_not_called()
