"""Headless tests for TranslationRunner & SubtitlePage consuming a PreflightPlan."""
import time
from unittest.mock import Mock, patch

import pytest

from llm_target import LLMTarget
from translation.preflight import PreflightPlan
from translation.server_probe import ServerInfo
from translation_runner import RunSnapshot, TranslationRunner


class FakeConfig:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value


def _target_for(api_url="http://localhost:8080/v1", model="test-model"):
    return LLMTarget(mode="local", name="llama-server (local)", api_url=api_url, model=model)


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
        "target": target if target is not None else _target_for(api_url, model),
        "max_tokens": 16384,
        "temperature": 0.2,
        "batch_size": 15,
        "max_workers": workers,
        "single_step": True,
    }


def _plan(*, reachable=True, workers=3, note=None, info=None):
    return PreflightPlan(
        reachable=reachable,
        workers=workers,
        note=note,
        info=info or ServerInfo(reachable=reachable),
    )


def _snapshot_for(config, *, files=("/test/a.srt",)):
    return RunSnapshot(
        files=tuple(files),
        target_lang="zh-tw",
        replace_original=False,
        config=config,
        run_id=1,
    )


def test_failed_file_is_reported_and_not_marked_success():
    presenter = Mock()
    runner = TranslationRunner(presenter=presenter)
    runner.translate_file = Mock(side_effect=RuntimeError("L12: server timeout"))
    runner._run_batch(Mock(), _snapshot_for(_config_for()))
    presenter.done.assert_called_once_with(1, False, 1)
    assert not any(call.args[0] == "SUCCESS" for call in presenter.log.call_args_list)


class TestPreflightBlocksRun:
    def test_unreachable_server_does_not_translate(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        plan = _plan(
            reachable=False,
            workers=3,
            note="llama-server 未回應",
            info=ServerInfo(reachable=False, error="ConnectError: refused"),
        )

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(_snapshot_for(_config_for(workers=3)))

        runner._run_batch.assert_not_called()
        translator_cls.assert_not_called()
        presenter.aborted.assert_called_once_with(1, "llama-server 未回應")

    def test_reachable_server_proceeds(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=3, note=None)

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(_snapshot_for(_config_for(workers=3)))

        runner._run_batch.assert_called_once()
        translator_cls.assert_called_once()

    def test_asks_for_one_plan_with_the_requested_workers(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=3, note=None)
        config = _config_for(workers=3)

        with patch("translation_runner.plan_for_target", return_value=plan) as preflight, \
             patch("translation_runner.LocalLLMTranslator"):
            runner.run(_snapshot_for(config))

        preflight.assert_called_once_with(config["target"], 3)

    def test_unreachable_aborted_shows_the_plan_note(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        note = "llama-server 未回應 (http://localhost:8080/props): down"
        plan = _plan(reachable=False, workers=3, note=note, info=ServerInfo(reachable=False, error="down"))

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator"):
            runner.run(_snapshot_for(_config_for(workers=3)))

        presenter.aborted.assert_called_once_with(1, note)
        assert any(call.args[1] == note for call in presenter.log.call_args_list)


class TestWorkerClamping:
    def test_workers_clamped_to_slots(self):
        runner = TranslationRunner(presenter=Mock())
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=1, note="clamped")

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(_snapshot_for(_config_for(workers=3)))

        assert translator_cls.call_args[0][0]["max_workers"] == 1

    def test_effective_context_size_is_passed_to_translator(self):
        runner = TranslationRunner(presenter=Mock())
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=3, info=ServerInfo(reachable=True, slots=3, context_size=5461))

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(_snapshot_for(_config_for(workers=3)))

        assert translator_cls.call_args[0][0]["context_size"] == 5461

    def test_clamp_is_reported_to_the_user(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=1, note="workers 3 → server 只有 1 slot，已調整為 1")

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator"):
            runner.run(_snapshot_for(_config_for(workers=3)))

        assert any(call.args[0] == "WARNING" for call in presenter.log.call_args_list)

    def test_workers_kept_when_slots_allow(self):
        runner = TranslationRunner(presenter=Mock())
        runner._run_batch = Mock()
        plan = _plan(reachable=True, workers=3, note=None)

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.LocalLLMTranslator") as translator_cls:
            runner.run(_snapshot_for(_config_for(workers=3)))

        assert translator_cls.call_args[0][0]["max_workers"] == 3


class TestColdStartAndPortMismatch:
    def test_stop_during_cold_start_wait_is_not_an_error(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        runner._stop_requested = True
        server = Mock()
        server.running = True
        server.port = 8080
        plan = _plan(
            reachable=False,
            note="llama-server 未回應",
            info=ServerInfo(reachable=False, error="ConnectError", retryable=True),
        )

        with patch("translation_runner.plan_for_target", return_value=plan):
            runner._preflight_and_translate(
                _snapshot_for(_config_for()), server)

        presenter.aborted.assert_not_called()
        presenter.done.assert_called_once_with(1, True, 0)
        runner._run_batch.assert_not_called()

    def test_port_mismatch_fails_fast_with_a_clear_note(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        server = Mock()
        server.running = True
        server.port = 9090
        plan = _plan(
            reachable=False,
            note="connect refused",
            info=ServerInfo(reachable=False, error="ConnectError", retryable=True),
        )

        with patch("translation_runner.plan_for_target", return_value=plan), \
             patch("translation_runner.time.sleep") as sleep:
            runner._preflight_and_translate(
                _snapshot_for(_config_for()), server)

        sleep.assert_not_called()
        presenter.aborted.assert_called_once()
        note = presenter.aborted.call_args.args[1]
        assert "9090" in note
        assert "8080" in note


class TestWorkerSyncFromConfig:
    def test_slider_follows_preset_written_to_config(self):
        from PySide6.QtWidgets import QApplication
        from ui_qt.subtitle_page import SubtitlePage

        _app = QApplication.instance() or QApplication([])
        cfg = FakeConfig({"ui.max_workers": 1})
        page = SubtitlePage(cfg, lambda: 8080, lambda: "m")
        try:
            page.on_surface_shown()
            assert page._workers_slider.value() == 1
            assert page._workers_lbl.text() == "1"
        finally:
            page.deleteLater()

    def test_custom_max_tokens_is_not_silently_reset(self):
        from PySide6.QtWidgets import QApplication
        from ui_qt.subtitle_page import SubtitlePage

        _app = QApplication.instance() or QApplication([])
        cfg = FakeConfig({"ui.max_tokens": 20000})
        page = SubtitlePage(cfg, lambda: 8080, lambda: "m")
        try:
            assert page._tokens_combo.currentData() == 20000
        finally:
            page.deleteLater()


def test_analysis_progress_is_labeled_without_advancing_translation_fraction():
    presenter = Mock()
    runner = TranslationRunner(presenter=presenter)
    runner._current_file_idx = 1
    runner._total_files = 4
    runner._file_start_time = time.time() - 10

    runner._emit_progress("episode.srt", 80, 80, "分析第 4/4 段")

    args = presenter.progress.call_args.args
    assert args[4] == 25.0  # (1 + 0) / 4 * 100
    assert "分析第 4/4 段" in args[5]
    assert "lines/s" not in args[5]


class TestRemotePreflight:
    def test_incomplete_remote_profile_blocks_run_without_probing_props(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        target = LLMTarget(
            mode="remote", name="OpenRouter", api_url="", model="", key_env="OPENROUTER_API_KEY"
        )

        with patch("translation_runner.LocalLLMTranslator") as translator_cls, \
             patch("translation.preflight.probe_server") as probe:
            runner.run(_snapshot_for(_config_for(target=target, workers=3)))

        probe.assert_not_called()
        runner._run_batch.assert_not_called()
        translator_cls.assert_not_called()
        note = presenter.aborted.call_args.args[1]
        assert "OpenRouter" in note
        assert "OPENROUTER_API_KEY" in note

    def test_configured_remote_profile_runs_without_local_server(self):
        presenter = Mock()
        runner = TranslationRunner(presenter=presenter)
        runner._run_batch = Mock()
        target = LLMTarget(
            mode="remote",
            name="OpenRouter",
            api_url="https://openrouter.ai/api/v1",
            model="provider/model",
            api_key="sk-session",
            max_workers=2,
        )

        with patch("translation_runner.LocalLLMTranslator") as translator_cls, \
             patch("translation.preflight.probe_server") as probe:
            runner.run(_snapshot_for(_config_for(target=target, workers=2)))

        probe.assert_not_called()
        runner._run_batch.assert_called_once()
        config = translator_cls.call_args[0][0]
        assert config["api_url"] == "https://openrouter.ai/api/v1"
        assert config["model"] == "provider/model"
        assert config["api_key"] == "sk-session"
        assert config["max_workers"] == 2
