"""OpenCode is a peer backend and the media pipeline needs no llama-server."""
from pathlib import Path
import sys
import tkinter as tk
from unittest.mock import Mock, patch

import pytest

from config_manager import ConfigManager
from pipeline_runner import PipelineRunner
from whisper_transcription import Completed
from utils.srt_parser import output_path_for
from tests.translation.test_opencode_session import fake_cli, SOURCE


def test_opencode_start_gate_does_not_require_running_server(tmp_path):
    from pipeline_card import PipelineCard
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    cm.set('llm.mode', 'opencode')
    card = object.__new__(PipelineCard)
    card._config = cm
    card._pipeline_runner = None
    card._pipe_files = []
    card._get_server_running = Mock(side_effect=AssertionError('llama-server must not be required'))
    with patch('pipeline_card.messagebox.showwarning') as warning:
        card._start_pipeline()
    # It reaches the file check, rather than a server-start warning.
    assert warning.call_args[0][0] == '沒有檔案'
    card._get_server_running.assert_not_called()


def test_media_transcription_then_cli_translation_without_local_server(tmp_path, fake_cli):
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    cm.set('llm.mode', 'opencode')
    cm.set('llm.opencode.executable', sys.executable)
    cm.set('llm.opencode.model', 'provider/model')
    media = tmp_path / 'clip.mp4'
    media.write_bytes(b'test media')
    srt = media.with_suffix('.srt')
    transcriber = Mock()
    def transcribe(request, **kwargs):
        assert request.source == media
        srt.write_text(SOURCE, encoding='utf-8')
        return Completed(srt)
    transcriber.transcribe.side_effect = transcribe
    no_local_port = Mock(side_effect=AssertionError('local port must not be read'))
    no_local_model = Mock(side_effect=AssertionError('local model must not be read'))
    completed = Mock()
    runner = PipelineRunner(
        cm, no_local_port, no_local_model, lambda directory, name: 'whisper.bin',
        lambda: [], Mock(), Mock(), Mock(), on_file_completed=completed,
        transcriber=transcriber,
    )
    runner.local_server = Mock(running=False)
    with patch('pipeline_runner.run_preflight', side_effect=AssertionError('no llama probe')), \
         patch('pipeline_runner.LocalLLMTranslator', side_effect=AssertionError('no API translator')):
        runner.run([str(media)], 'zh-tw', 'ja', False, Path('whisper-cli'), 'tiny', 'models')
    assert runner.startup_error is None
    assert runner.failed_files == 0
    transcriber.transcribe.assert_called_once()
    runner.local_server.lease.assert_not_called()
    no_local_port.assert_not_called()
    no_local_model.assert_not_called()
    translated = Path(output_path_for(str(srt), 'zh-tw', False))
    assert '你好' in translated.read_text(encoding='utf-8')
    assert srt.read_text(encoding='utf-8') == SOURCE
    completed.assert_called_once_with(str(media))
    assert len([args for args, _ in fake_cli if args[1] == 'run' and '--session' in args]) == 1


def test_workbench_selects_peer_backend_and_preserves_running_server(tmp_path):
    from ui_theme import apply_theme
    from workbench import WorkbenchSurface
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f'Tk display unavailable: {error}')
    root.withdraw()
    apply_theme(root)
    cm = ConfigManager(str(tmp_path / 'config.json'))
    cm.load()
    cm.set('llm.opencode.model', 'provider/model')
    start, stop = Mock(), Mock()
    running = {'value': False}
    surface = None
    try:
        # DnD registration is unrelated to backend controls and may be absent
        # in a test interpreter; exercise the real Tk layout without that DLL.
        with patch.object(tk.Listbox, 'drop_target_register', create=True), \
             patch.object(tk.Listbox, 'dnd_bind', create=True):
            surface = WorkbenchSurface(
                root, cm, lambda: running['value'], lambda: 8080, lambda: '', lambda: [],
                start, stop, Mock(), Mock(),
            )
        assert set(surface._backend_cards) == {'local', 'opencode', 'remote'}
        surface._backend_choices['opencode'].invoke()
        root.update_idletasks()
        assert cm.get('llm.mode') == 'opencode'
        assert surface._start_button.instate(('disabled',))
        assert surface._stop_button.instate(('disabled',))
        assert 'provider/model' in surface._opencode_model_label.cget('text')
        assert 'OpenCode CLI' in surface.pipeline_card._llm_label.cget('text')
        assert surface.pipeline_card._pipe_context_mode_combo.instate(('disabled',))
        assert surface.winfo_reqwidth() <= 1100, {
            'surface': surface.winfo_reqwidth(),
            'cards': {key: card.winfo_reqwidth() for key, card in surface._backend_cards.items()},
            'pipeline': surface.pipeline_card.winfo_reqwidth(),
            'start': surface._start_button.winfo_reqwidth(),
        }
        start.assert_not_called()
        stop.assert_not_called()
        running['value'] = True
        surface.set_server_state(True, 'some-model', 8080)
        stop.assert_not_called()  # Backend changes never stop unrelated work.
        surface._backend_choices['local'].invoke()
        assert cm.get('llm.mode') == 'local'
        assert surface._start_button.instate(('disabled',))
        assert surface._stop_button.instate(('!disabled',))
    finally:
        if surface is not None:
            surface.destroy()
        root.destroy()
