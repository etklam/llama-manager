"""Exercise actual Tk layouts and log timers without starting external models."""
import tkinter as tk
from unittest.mock import patch

import pytest
from tkinterdnd2 import TkinterDnD

from app_shell import LogDrawer
from llama_manager import LlamaManager
from ui_helpers import LOG_DRAIN_MAX, log_bus


@pytest.fixture(scope="module")
def desktop():
    try:
        root = TkinterDnD.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display/runtime unavailable: {exc}")
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    with patch("llama_manager.ConfigManager.load"), \
         patch("llama_manager.ConfigManager.save"), \
         patch.object(LlamaManager, "scan_models"):
        app = LlamaManager(root)
        root.update_idletasks()
        try:
            yield app
        finally:
            app._close_debug_win()
            root.destroy()
    assert not errors


def test_tabs_fit_minimum_window_width(desktop):
    widths = {name: getattr(desktop, name).winfo_reqwidth() for name in
              ("main_tab", "server_tab", "subtitle_tab", "whisper_tab")}
    assert max(widths.values()) <= desktop.root.minsize()[0], widths


def test_workbench_exposes_local_and_remote_peer_backends(desktop):
    cards = desktop.main_tab._backend_cards
    assert set(cards) == {"local", "remote"}
    assert desktop.main_tab.winfo_reqwidth() <= 1100


def test_both_translation_entries_expose_story_context_mode(desktop):
    expected = ('標準翻譯', '全文理解翻譯')
    subtitle_combo = desktop.subtitle_tab._context_mode_combo
    pipeline_combo = desktop.pipeline_card._pipe_context_mode_combo
    assert tuple(subtitle_combo.cget('values')) == expected
    assert tuple(pipeline_combo.cget('values')) == expected
    assert str(subtitle_combo.cget('state')) == 'readonly'
    assert str(pipeline_combo.cget('state')) == 'readonly'


def test_debug_batches_logs_and_keeps_drawer_polling_on_close(desktop):
    drawer = desktop.shell.drawer
    drawer.clear()
    # The after id belongs to the drawer widget; root.after_cancel() deletes
    # the Tcl command but leaves drawer._tclCommands stale, which makes
    # root.destroy() fail later with "can't delete Tcl command".
    drawer.after_cancel(drawer._poll_job)
    while not drawer._queue.empty():
        drawer._queue.get_nowait()
    desktop._open_debug_win()
    desktop._debug_win.withdraw()
    for i in range(1000):
        log_bus.emit("INFO", f"message {i}", "pipeline")
    drawer._poll()
    assert drawer._queue.qsize() == 1000 - LOG_DRAIN_MAX
    text = drawer._detached_view._text
    assert "message 199" in text.get("1.0", tk.END)
    assert text.cget("state") == "disabled"
    timer = drawer._poll_job
    desktop._close_debug_win()
    assert drawer.detached is None
    assert timer in desktop.root.tk.call("after", "info")


def test_destroyed_log_widget_unsubscribes(desktop):
    before = len(log_bus._subscribers)
    drawer = LogDrawer(desktop.root, channels=("app",))
    assert len(log_bus._subscribers) == before + 1
    drawer.destroy()
    assert len(log_bus._subscribers) == before


def test_tab_change_routes_by_identity_not_index(desktop):
    """Tab switching refreshes the right tab regardless of its index."""
    with patch.object(desktop.subtitle_tab, 'refresh_model') as refresh:
        desktop.notebook.select(desktop.subtitle_tab)
        desktop.root.update_idletasks()
        refresh.assert_called()

    # Switching elsewhere must not re-run the subtitle tab's refresh, even
    # if tab indices were rearranged.
    with patch.object(desktop.subtitle_tab, 'refresh_model') as refresh:
        desktop.notebook.select(desktop.main_tab)
        desktop.root.update_idletasks()
        refresh.assert_not_called()


def test_close_cancels_workers_and_stops_the_managed_server():
    """Window close must not leave llama-server or worker children behind."""
    from unittest.mock import Mock
    from llama_manager import LlamaManager

    app = object.__new__(LlamaManager)
    app.root = Mock()
    app.shell = Mock()
    app.server = Mock()
    app.manga_tab = Mock(active=False)
    app.subtitle_tab = Mock(_translating=False)
    app.whisper_tab = Mock(_busy=False)
    app.main_tab = Mock()
    app.main_tab.pipeline_card = Mock(_pipeline_runner=None)

    app._request_close()

    app.subtitle_tab._stop_translation.assert_called_once_with()
    app.whisper_tab._stop_transcription.assert_called_once_with()
    app.server.force_stop.assert_called_once_with()
    app.shell.drawer.close_detached.assert_called_once_with()
    app.root.destroy.assert_called_once_with()
