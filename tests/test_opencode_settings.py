"""Actual dialog save/secret handling, with a display when available."""
import tkinter as tk
from unittest.mock import Mock

import pytest

from config_manager import ConfigManager
from opencode_settings_dialog import OpenCodeSettingsDialog
from ui_theme import apply_theme


def test_dialog_saves_cli_settings(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f'Tk display unavailable: {error}')
    root.withdraw()
    apply_theme(root)
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    changed = Mock()
    dialog = None
    try:
        dialog = OpenCodeSettingsDialog(root, cm, changed)
        dialog._vars['model'].set('provider/model')
        dialog._vars['executable'].set('opencode')
        dialog._save()
        root.update_idletasks()
        assert cm.get('llm.opencode.model') == 'provider/model'
        assert cm.get('llm.opencode.executable') == 'opencode'
        assert cm.get('llm.opencode.timeout_seconds') == 1800
        assert 'server_url' not in cm.get('llm.opencode')
        assert dialog._poll_id is not None
        changed.assert_called_once()
    finally:
        if dialog is not None:
            dialog._close()
        root.destroy()


def test_config_accepts_opencode_mode_and_defaults(tmp_path):
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    cm.set('llm.mode', 'opencode')
    assert not any('llm.mode' in error for error in cm.validate())
    assert cm.get('llm.opencode.timeout_seconds') == 1800
    assert cm.get('llm.opencode.executable') == 'opencode'


def test_subtitle_backend_switch_updates_controls(tmp_path):
    from tkinterdnd2 import TkinterDnD
    from subtitle_tab import SubtitleTranslationTab
    try:
        root = TkinterDnD.Tk()
    except tk.TclError as error:
        pytest.skip(f'Tk display unavailable: {error}')
    root.withdraw()
    apply_theme(root)
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    tab = None
    try:
        tab = SubtitleTranslationTab(root, lambda: 8080, lambda: '', cm)
        assert 'OpenCode' in tab._llm_mode_combo.cget('values')
        tab._llm_mode_var.set('OpenCode')
        tab._on_llm_mode_changed()
        root.update_idletasks()
        assert cm.get('llm.mode') == 'opencode'
        assert tab._workers_scale.instate(('disabled',))
        assert tab._temperature_scale.instate(('disabled',))
        assert 'OpenCode' in tab._generation_note.cget('text')
        tab._llm_mode_var.set('本地 llama-server')
        tab._on_llm_mode_changed()
        assert tab._temperature_scale.instate(('!disabled',))
        assert tab._generation_note.cget('text') == ''
    finally:
        if tab is not None:
            tab.destroy()
        root.destroy()
