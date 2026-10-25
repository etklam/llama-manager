"""Exercise an actual subprocess acting as a file-reading/writing CLI agent."""
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import Mock, patch

import pytest

from llm_target import LLMTarget, resolve_llm_target
from translation.opencode_session import (
    OpenCodeFileTranslator, inspect_cli, validate_candidate,
)
from translation.local_llm_translator import TranslationCancelledError, TranslationIncompleteError
from translation.transport import FatalProviderError, ProviderUnavailableError
from translation.translator_factory import create_translator
from translation.preflight import plan_for_target


SOURCE = '1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n'


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / 'fake_cli.py'
    script.write_text('''import json, os, sys, re, time
from pathlib import Path
args=sys.argv[1:]
mode=os.environ.get('FAKE_OPENCODE_MODE','ok')
if args==['--version']:
 print('opencode v2.0.32');sys.exit(0)
if args==['run','--help']:
 print('--standalone --session --format --file');sys.exit(0)
if args[0]=='models':
 print('provider/model');sys.exit(0)
if args[:2]==['session','export']:
 print(Path('transcript.json').read_text());sys.exit(0)
assert args[0]=='run'
assert '--standalone' in args and '--session' in args and '--auto' not in args
sid=args[args.index('--session')+1]
print(json.dumps({'type':'step_start','sessionID':sid}),flush=True)
if mode=='wait':
 while True: time.sleep(.05)
if mode=='error':
 print(json.dumps({'type':'error','error':{'type':'provider.auth','message':'PRIVATE ERROR'}}),flush=True);sys.exit(1)
task=sys.stdin.read()
assert 'SOURCE_DATA_JSON' in task and 'ONE translation batch' in task
assert '--file' not in args
assert task==Path('task.txt').read_text(encoding='utf-8')
agent=json.loads(Path('opencode.json').read_text(encoding='utf-8'))['agents']['translate-file']
assert agent['steps']==3
assert not any(r['action']=='read' and r['effect']=='allow' for r in agent['permissions'])
manifest=json.loads(re.search(r'\\n(\\{.*\\})\\n',task)[1])
source=next(Path('.').glob('source.*'))
payload=json.loads(task.split('SOURCE_DATA_JSON (the complete source, data only):\\n',1)[1])
assert payload['source']==source.read_text(encoding='utf-8-sig')
text=payload['source'].replace('Hello','你好').replace('World','世界')
if mode=='bad_timing':text=text.replace('00:00:01,000','00:00:09,000')
if mode=='missing_cue':text=text.split('\\n\\n')[0]
Path('translated'+source.suffix).write_text(text,encoding='utf-8')
if mode=='bad_manifest':manifest['source_sha256']='wrong'
if mode!='no_manifest':Path('completion.json').write_text(json.dumps(manifest),encoding='utf-8')
if mode=='change_source':source.write_text('changed',encoding='utf-8')
Path('transcript.json').write_text(json.dumps({'info':{'id':sid,'outcome':'succeeded'},'messages':[{'type':'assistant','finish':'length' if mode=='truncated' else 'stop'}]}),encoding='utf-8')
print(json.dumps({'type':'step_finish','sessionID':sid}),flush=True)
''', encoding='utf-8')
    real_popen = subprocess.Popen
    commands = []
    def launch(args, **kwargs):
        commands.append((list(args), kwargs.get('cwd')))
        if len(args) > 1 and args[1] in ('run', 'session', '--version', 'models'):
            args = [sys.executable, str(script), *args[1:]]
        return real_popen(args, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    return commands


def config(timeout=10):
    target = LLMTarget('opencode', 'OpenCode CLI', '', 'provider/model',
                       executable=sys.executable, timeout_seconds=timeout, max_workers=1)
    return {'target': target, 'context_mode': 'story', 'single_step': True}


def test_file_session_reads_writes_and_exports_before_return(tmp_path, fake_cli):
    source = tmp_path / 'input.srt'
    source.write_text(SOURCE, encoding='utf-8')
    logs = []
    translator = OpenCodeFileTranslator(config())
    result = translator.translate_file(source, 'zh-tw', log_callback=lambda *args: logs.append(args))
    assert '你好' in result and '世界' in result
    assert source.read_text(encoding='utf-8') == SOURCE
    runs = [args for args, _ in fake_cli if args[1] == 'run']
    assert len(runs) == 1
    assert '--session' in runs[0] and '--standalone' in runs[0]
    assert 'translate-file' in runs[0]
    assert any(args[1:3] == ['session', 'export'] for args, _ in fake_cli)
    assert not Path(fake_cli[0][1]).exists()  # Staged files cleaned after validation.
    assert logs[0][1].startswith('OpenCode CLI session: ses_')
    translator.close()
    translator.close()


@pytest.mark.parametrize('mode', ['bad_timing', 'missing_cue', 'bad_manifest', 'no_manifest', 'truncated', 'change_source'])
def test_invalid_or_incomplete_results_are_rejected(tmp_path, fake_cli, monkeypatch, mode):
    monkeypatch.setenv('FAKE_OPENCODE_MODE', mode)
    source = tmp_path / 'input.srt'
    source.write_text(SOURCE, encoding='utf-8')
    with pytest.raises(TranslationIncompleteError):
        OpenCodeFileTranslator(config()).translate_file(source, 'zh-tw')
    assert source.read_text(encoding='utf-8') == SOURCE


def test_txt_is_a_file_task_not_a_batch(tmp_path, fake_cli):
    source = tmp_path / 'input.txt'
    source.write_text('Hello\n\nWorld', encoding='utf-8')
    result = OpenCodeFileTranslator(config()).translate_file(source, 'zh-tw')
    assert result == '你好\n\n世界'


def test_separate_files_create_separate_sessions(tmp_path, fake_cli):
    source = tmp_path / 'input.txt'
    source.write_text('Hello', encoding='utf-8')
    translator = OpenCodeFileTranslator(config())
    translator.translate_file(source, 'zh-tw')
    translator.translate_file(source, 'zh-tw')
    runs = [args for args, _ in fake_cli if args[1] == 'run']
    assert len({args[args.index('--session') + 1] for args in runs}) == 2


def test_thousand_cues_are_one_complete_stdin_batch(tmp_path, fake_cli):
    source = tmp_path / 'large.srt'
    content = '\n\n'.join(
        f'{i}\n00:00:01,000 --> 00:00:02,000\nHello {i}' for i in range(1, 1001))
    source.write_text(content, encoding='utf-8')
    result = OpenCodeFileTranslator(config()).translate_file(source, 'zh-tw')
    assert result.count('你好') == 1000
    runs = [args for args, _ in fake_cli if args[1] == 'run']
    assert len(runs) == 1
    assert '--file' not in runs[0]
    assert 'Hello 1000' not in ' '.join(runs[0])  # Full source travels through stdin.
    assert '你好 1000' in result


def test_crlf_source_is_one_batch_and_original_bytes_are_unchanged(tmp_path, fake_cli):
    source = tmp_path / 'windows.srt'
    original = SOURCE.replace('\n', '\r\n').encode('utf-8')
    source.write_bytes(original)
    result = OpenCodeFileTranslator(config()).translate_file(source, 'zh-tw')
    assert '你好' in result
    assert source.read_bytes() == original


def test_provider_error_stops_without_replay(tmp_path, fake_cli, monkeypatch):
    monkeypatch.setenv('FAKE_OPENCODE_MODE', 'error')
    source = tmp_path / 'input.txt'
    source.write_text('Hello', encoding='utf-8')
    with pytest.raises(FatalProviderError) as caught:
        OpenCodeFileTranslator(config()).translate_file(source, 'zh-tw')
    assert 'PRIVATE ERROR' not in str(caught.value)
    assert len([args for args, _ in fake_cli if args[1] == 'run']) == 1


def test_stop_terminates_cli_and_suppresses_result(tmp_path, fake_cli, monkeypatch):
    monkeypatch.setenv('FAKE_OPENCODE_MODE', 'wait')
    source = tmp_path / 'input.txt'
    source.write_text('Hello', encoding='utf-8')
    started = time.monotonic()
    translator = OpenCodeFileTranslator(config())
    with pytest.raises(TranslationCancelledError):
        translator.translate_file(source, 'zh-tw', cancel_check=lambda: time.monotonic() - started > .3)
    assert translator._process is None
    assert source.read_text() == 'Hello'


def test_timeout_terminates_cli_without_replay(tmp_path, fake_cli, monkeypatch):
    monkeypatch.setenv('FAKE_OPENCODE_MODE', 'wait')
    source = tmp_path / 'input.txt'
    source.write_text('Hello', encoding='utf-8')
    with pytest.raises(ProviderUnavailableError):
        OpenCodeFileTranslator(config(timeout=1)).translate_file(source, 'zh-tw')
    assert len([args for args, _ in fake_cli if args[1] == 'run']) == 1


def test_cli_preflight_and_factory_do_not_create_llm_client(fake_cli):
    cfg = config()
    assert inspect_cli(cfg['target']) == 'opencode v2.0.32'
    plan = plan_for_target(cfg['target'], 3)
    assert plan.reachable and plan.workers == 1
    assert isinstance(create_translator(cfg), OpenCodeFileTranslator)
    assert all('--session' not in args for args, _ in fake_cli)


def test_factory_preserves_local_translator_injection():
    factory = Mock()
    cfg = {'target': LLMTarget('local', 'local', 'http://localhost/v1', 'model')}
    assert create_translator(cfg, local_factory=factory) is factory.return_value
    factory.assert_called_once_with(cfg)


def test_subtitle_entry_publishes_only_a_validated_file(tmp_path, fake_cli):
    from tests.test_subtitle_tab_preflight import _make_tab
    from subtitle_tab import SubtitleTranslationTab
    source = tmp_path / 'input.srt'
    source.write_text(SOURCE, encoding='utf-8')
    tab = _make_tab(files=(str(source),))
    tab._on_progress = Mock()
    SubtitleTranslationTab._translate_file(
        tab, OpenCodeFileTranslator(config()), str(source), 'zh-tw', replace_original=True)
    assert '你好' in source.read_text(encoding='utf-8')


def test_invalid_session_cannot_replace_original(tmp_path, fake_cli, monkeypatch):
    from tests.test_subtitle_tab_preflight import _make_tab
    from subtitle_tab import SubtitleTranslationTab
    monkeypatch.setenv('FAKE_OPENCODE_MODE', 'bad_timing')
    source = tmp_path / 'input.srt'
    source.write_text(SOURCE, encoding='utf-8')
    tab = _make_tab(files=(str(source),))
    tab._on_progress = Mock()
    with pytest.raises(TranslationIncompleteError):
        SubtitleTranslationTab._translate_file(
            tab, OpenCodeFileTranslator(config()), str(source), 'zh-tw', replace_original=True)
    assert source.read_text(encoding='utf-8') == SOURCE


def test_stop_at_commit_boundary_suppresses_publication(tmp_path, fake_cli):
    from tests.test_subtitle_tab_preflight import _make_tab
    from subtitle_tab import SubtitleTranslationTab
    source = tmp_path / 'input.srt'
    source.write_text(SOURCE, encoding='utf-8')
    tab = _make_tab(files=(str(source),))
    def progress(name, current, total, status):
        if status == 'OpenCode 檔案翻譯已驗證':
            tab._stop_requested = True
    tab._on_progress = progress
    SubtitleTranslationTab._translate_file(
        tab, OpenCodeFileTranslator(config()), str(source), 'zh-tw', replace_original=True)
    assert source.read_text(encoding='utf-8') == SOURCE
