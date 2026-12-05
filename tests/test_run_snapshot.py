"""Run state freeze: a run keeps the settings it started with."""
from pathlib import Path
from unittest.mock import Mock, patch

from llm_target import LLMTarget
from pipeline_runner import PipelineRunner
from translation.preflight import PreflightPlan
from translation.server_probe import ServerInfo
from translation_runner import RunSnapshot, TranslationRunner


def _config_for(*, workers=3, api_url="http://localhost:8080/v1", target=None):
    if target is not None:
        api_url = target.api_url
        model = target.model
    else:
        model = "test-model"
    return {
        "api_url": api_url,
        "model": model,
        "api_key": target.api_key if target is not None else "",
        "proxy": target.proxy if target is not None else None,
        "target": target if target is not None else LLMTarget(
            mode="local", name="llama-server (local)", api_url=api_url, model=model
        ),
        "max_tokens": 16384,
        "temperature": 0.2,
        "batch_size": 15,
        "max_workers": workers,
        "single_step": True,
    }


class TestTranslationRunnerRunFreeze:
    def test_two_file_run_survives_external_mutations(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        translator = Mock()
        seen = []

        def fake_translate(translator_arg, path, target_lang, replace_original=False):
            seen.append((translator_arg, path, target_lang, replace_original))
            return Path(path)

        runner.translate_file = fake_translate
        snapshot = RunSnapshot(
            files=("/test/a.srt", "/test/b.srt"),
            target_lang="zh-tw",
            replace_original=False,
            config=_config_for(),
            run_id=7,
        )
        runner._run_batch(translator, snapshot)

        assert len(seen) == 2
        for entry in seen:
            assert entry[0] is translator
            assert entry[2] == "zh-tw"
            assert entry[3] is False
        presenter.done.assert_called_once_with(7, False, 0)

    def test_preflight_applies_discovered_capacity_to_the_run_copy_only(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        plan = PreflightPlan(
            reachable=True,
            workers=1,
            note="clamped",
            info=ServerInfo(reachable=True, slots=1, context_size=4096),
        )
        config = _config_for(workers=3)
        snapshot = RunSnapshot(
            files=("/test/a.srt",),
            target_lang="zh-tw",
            replace_original=False,
            config=config,
            run_id=1,
        )

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(snapshot)

        run_config = translator_cls.call_args[0][0]
        assert run_config["max_workers"] == 1
        assert run_config["context_size"] == 4096
        assert config["max_workers"] == 3


class TestSubtitlePageLateCallbacks:
    def test_late_done_and_abort_cannot_mutate_newer_run(self, qt_app):
        from config_manager import ConfigManager
        from ui_qt.subtitle_page import SubtitlePage

        cm = Mock(spec=ConfigManager)
        cm.get.side_effect = lambda k, d=None: d
        page = SubtitlePage(cm, lambda: 8080, lambda: "model")
        try:
            page._run_seq = 2
            page._translating = True
            page.footer.primary_btn.setEnabled(False)

            page._on_worker_done(run_id=1, stopped=False, failed_files=0)
            assert page._translating is True
            assert not page.footer.primary_btn.isEnabled()

            page._on_worker_aborted(run_id=1, message="stale")
            assert page._translating is True

            page._on_worker_done(run_id=2, stopped=False, failed_files=0)
            assert page._translating is False
            assert page.footer.primary_btn.isEnabled()
        finally:
            page.deleteLater()


class TestPipelineSnapshotFreeze:
    def _make_runner(self, tmp_path):
        from config_manager import ConfigManager

        callbacks = {
            name: Mock()
            for name in ("on_log", "on_progress", "on_done", "on_file_completed")
        }
        runner = PipelineRunner(
            config_manager=ConfigManager(str(tmp_path / "config.json")),
            get_port=lambda: 8080,
            get_current_model=lambda: "test-model",
            resolve_whisper_model_path=lambda d, n: n,
            get_whisper_models=lambda: [{"name": "tiny", "path": "/m"}],
            on_log=callbacks["on_log"],
            on_progress=callbacks["on_progress"],
            on_done=callbacks["on_done"],
            on_file_completed=callbacks["on_file_completed"],
        )
        return runner, callbacks

    def _run_two_files(self, tmp_path, mutate):
        runner, callbacks = self._make_runner(tmp_path)
        reachable = PreflightPlan(
            reachable=True, workers=4, info=ServerInfo(reachable=True, slots=4)
        )

        for name in ("a.srt", "b.srt"):
            (tmp_path / name).write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8"
            )
        files = [str(tmp_path / "a.srt"), str(tmp_path / "b.srt")]

        with patch("pipeline_runner.LocalLLMTranslator") as translator_cls, \
             patch("pipeline_runner.run_preflight", return_value=reachable):
            mock_translator = Mock()
            mock_translator.translate_srt.return_value = []
            translator_cls.return_value = mock_translator

            def on_file_completed(filepath):
                if mutate:
                    mutate()

            callbacks["on_file_completed"].side_effect = on_file_completed

            runner.run(
                files=files,
                target_lang="zh-cn",
                language="en",
                replace_original=False,
                whisper_cli_path=Path("whisper-cli.exe"),
                whisper_model_name="tiny",
                whisper_model_dir="/models",
            )
            return translator_cls, mock_translator

    def test_ui_edits_between_files_do_not_re_target_the_run(self, tmp_path):
        runner, _callbacks = self._make_runner(tmp_path)

        def mutate():
            runner._config_manager.set("ui.temperature", 1.9)
            runner._config_manager.set("ui.batch_size", 1)

        translator_cls, mock_translator = self._run_two_files(tmp_path, mutate)

        assert translator_cls.call_count == 1
        built_config = translator_cls.call_args[0][0]
        assert built_config["temperature"] != 1.9
        assert mock_translator.translate_srt.call_count == 2


import pytest

@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
