"""Unit and PySide6 UI tests for server_service and ui_qt.home_page."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from asr_target import BACKEND_QWEN3_ASR_API, BACKEND_WHISPER_CLI, current_asr_backend
from config_manager import ConfigManager
from llm_target import MODE_LOCAL, MODE_REMOTE, current_mode
from server_service import (
    CHAT_PRESET,
    CONTEXT_SIZE_OPTIONS,
    LONG_CONTEXT_PRESET,
    ManagedASRService,
    ManagedLLMService,
    TRANSLATION_PRESET,
    detect_active_preset,
    release_workstation_memory,
    suggest_mmproj_for_model,
)
from ui_qt.home_page import HomePage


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


def _make_fake_server():
    srv = MagicMock()
    srv.running = False
    srv.port = None
    srv.executable = Path("llama-server")
    srv._process = None

    def _start(**kwargs):
        srv.running = True
        srv.port = kwargs.get("port")

    def _stop():
        srv.running = False
        srv.port = None

    srv.start.side_effect = _start
    srv.stop.side_effect = _stop
    srv.force_stop.side_effect = _stop
    return srv


def _make_fake_models(model_paths: dict[str, Path]):
    reg = MagicMock()
    reg.scan_dir = next(iter(model_paths.values())).parent if model_paths else Path(".")
    reg.list_models.return_value = [
        {"name": name, "size": "4.0 GB", "format": "GGUF", "path": str(path)}
        for name, path in model_paths.items()
    ]
    reg.get_model_path.side_effect = lambda name: str(model_paths[name]) if name in model_paths else None
    return reg


# ------------------------------------------------------------------ presets & helpers
def test_preset_constants_and_detection(tmp_path):
    assert CONTEXT_SIZE_OPTIONS == (512, 1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072)
    assert TRANSLATION_PRESET["context_size"] == 16384
    assert TRANSLATION_PRESET["parallel"] == 3
    assert CHAT_PRESET["context_size"] == 32768
    assert CHAT_PRESET["parallel"] == 2
    assert LONG_CONTEXT_PRESET["context_size"] == 131072
    assert LONG_CONTEXT_PRESET["parallel"] == 1

    cm = _make_config(tmp_path)
    llm_svc = ManagedLLMService(_make_fake_server(), _make_fake_models({}), cm)

    llm_svc.apply_preset("chat")
    assert detect_active_preset(cm) == "chat"
    assert cm.get("ui.max_workers") == 2

    llm_svc.apply_preset("long_context")
    assert detect_active_preset(cm) == "long_context"
    assert cm.get("ui.max_workers") == 1

    llm_svc.apply_preset("translation")
    assert detect_active_preset(cm) == "translation"
    assert cm.get("ui.max_workers") == 3

    cm.set("server.context_size", 4096)
    assert detect_active_preset(cm) is None


def test_suggest_mmproj_for_model(tmp_path):
    model = tmp_path / "Qwen3-ASR-1.7B-Q8_0.gguf"
    mmproj_other = tmp_path / "other-mmproj.gguf"
    mmproj_qwen = tmp_path / "Qwen3-ASR-mmproj-f16.gguf"
    model.write_bytes(b"gguf")
    mmproj_other.write_bytes(b"mm")
    mmproj_qwen.write_bytes(b"mm")

    assert suggest_mmproj_for_model(model) == str(mmproj_qwen)
    assert suggest_mmproj_for_model("") == ""
    sub = tmp_path / "fallback_dir"
    sub.mkdir()
    fb = sub / "fallback-mmproj.gguf"
    fb.write_bytes(b"fb")
    assert suggest_mmproj_for_model(sub / "missing.gguf") == str(fb)


# ------------------------------------------------------------------ ManagedLLMService
def test_managed_llm_start_switch_stop_and_conflict(tmp_path):
    cm = _make_config(tmp_path)
    m1 = tmp_path / "Model-A.gguf"
    m2 = tmp_path / "Model-B.gguf"
    m1.write_bytes(b"a")
    m2.write_bytes(b"b")

    srv = _make_fake_server()
    svc = ManagedLLMService(srv, _make_fake_models({"Model-A": m1, "Model-B": m2}), cm)

    with pytest.raises(ValueError, match="連接埠 8081"):
        svc.start_or_switch("Model-A", port=8081, other_running_port=8081)

    assert svc.start_or_switch("Model-A", port=8080) == "started"
    assert svc.running is True
    assert svc.active_model_name == "Model-A"
    assert cm.get("ui.last_model") == "Model-A"

    assert svc.start_or_switch("Model-A", port=8080) == "already_running"
    assert srv.start.call_count == 1

    assert svc.start_or_switch("Model-B", port=8080) == "started"
    assert srv.stop.call_count == 1
    assert srv.start.call_count == 2
    assert svc.active_model_name == "Model-B"

    # Simulate unexpected process exit
    srv.running = False
    srv.port = None
    assert svc.check_alive() is False
    assert svc.active_model_name is None

    with pytest.raises(FileNotFoundError):
        svc.start_or_switch("Nonexistent")


# ------------------------------------------------------------------ ManagedASRService
def test_managed_asr_start_syncs_qwen3_config_and_rejects_conflicts(tmp_path):
    cm = _make_config(tmp_path)
    asr_model = tmp_path / "Qwen3-ASR.gguf"
    asr_mmproj = tmp_path / "Qwen3-ASR-mmproj.gguf"
    asr_model.write_bytes(b"asr")
    asr_mmproj.write_bytes(b"mm")

    asr_srv = _make_fake_server()
    asr_svc = ManagedASRService(asr_srv, cm)

    with pytest.raises(ValueError, match="連接埠 8080"):
        asr_svc.start(model_path=str(asr_model), port=8080, other_running_port=8080)

    with pytest.raises(FileNotFoundError, match="找不到 ASR 模型檔案"):
        asr_svc.start(model_path=str(tmp_path / "missing.gguf"), port=8081)

    with pytest.raises(FileNotFoundError, match="找不到 ASR mmproj 檔案"):
        asr_svc.start(
            model_path=str(asr_model),
            mmproj_path=str(tmp_path / "missing-mm.gguf"),
            port=8081,
        )

    assert asr_svc.start(
        model_path=str(asr_model),
        mmproj_path=str(asr_mmproj),
        port=8081,
        device="Vulkan1",
        model_alias="qwen3-asr-local",
    ) == "started"
    assert asr_svc.running is True
    assert asr_svc.port == 8081
    assert cm.get("whisper.backend") == BACKEND_QWEN3_ASR_API
    assert cm.get("whisper.qwen3_asr.base_url") == "http://127.0.0.1:8081/v1"
    assert cm.get("whisper.qwen3_asr.model") == "qwen3-asr-local"
    assert cm.get("asr_server.device") == "Vulkan1"

    kwargs = asr_srv.start.call_args.kwargs
    assert kwargs["parallel"] == 1
    assert kwargs["mmproj_path"] == str(asr_mmproj)
    assert kwargs["device"] == "Vulkan1"

    assert asr_svc.stop() is True
    assert asr_svc.running is False


def test_release_workstation_memory_stops_both_servers(tmp_path):
    cm = _make_config(tmp_path)
    llm_model = tmp_path / "L.gguf"
    asr_model = tmp_path / "A.gguf"
    llm_model.write_bytes(b"l")
    asr_model.write_bytes(b"a")

    llm_svc = ManagedLLMService(_make_fake_server(), _make_fake_models({"L": llm_model}), cm)
    asr_svc = ManagedASRService(_make_fake_server(), cm)
    llm_svc.start_or_switch("L", port=8080)
    asr_svc.start(model_path=str(asr_model), port=8081)

    _avail, total, stopped = release_workstation_memory(llm_svc, asr_svc)
    assert total > 0
    assert stopped == 2
    assert llm_svc.running is False
    assert asr_svc.running is False

    _avail2, _total2, stopped2 = release_workstation_memory(llm_svc, asr_svc)
    assert stopped2 == 0


# ------------------------------------------------------------------ HomePage PySide6 UI
def test_home_page_dual_server_controls_modes_and_port_banner(qt_app, tmp_path, monkeypatch):
    cm = _make_config(tmp_path)
    llm_model = tmp_path / "Qwen-7B.gguf"
    asr_model = tmp_path / "Qwen3-ASR.gguf"
    llm_model.write_bytes(b"l")
    asr_model.write_bytes(b"a")
    cm.set("asr_server.model_path", str(asr_model))

    llm_svc = ManagedLLMService(_make_fake_server(), _make_fake_models({"Qwen-7B": llm_model}), cm)
    asr_svc = ManagedASRService(_make_fake_server(), cm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: QMessageBox.Ok)

    page = HomePage(
        config_manager=cm,
        llm_service=llm_svc,
        asr_service=asr_svc,
        get_whisper_models=lambda _scan: [{"name": "ggml-large-v3", "size": "3 GB"}],
    )
    try:
        page._poll_timer.stop()

        # Modes toggle cleanly
        page._on_llm_mode_changed(MODE_REMOTE)
        assert current_mode(cm) == MODE_REMOTE
        assert page._llm_stack.currentIndex() == 1
        page._on_llm_mode_changed(MODE_LOCAL)
        assert current_mode(cm) == MODE_LOCAL
        assert page._llm_stack.currentIndex() == 0

        page._on_asr_mode_changed("whisper_cli")
        assert current_asr_backend(cm) == BACKEND_WHISPER_CLI
        assert page._asr_stack.currentIndex() == 2
        page._on_asr_mode_changed("local_server")
        assert current_asr_backend(cm) == BACKEND_QWEN3_ASR_API
        assert page._asr_stack.currentIndex() == 0

        # Port conflict banner reacts to equal ports when both are local
        page._asr_port_spin.setValue(8080)
        assert not page._asr_port_banner.isHidden()
        page._asr_port_spin.setValue(8081)
        assert page._asr_port_banner.isHidden()

        # Presets update config and active property
        page._apply_preset("chat")
        assert detect_active_preset(cm) == "chat"
        assert page._preset_buttons["chat"].property("active") is True
        assert page._preset_buttons["translation"].property("active") is False

        # Start LLM + ASR via service and verify UI badges & buttons sync
        llm_svc.start_or_switch("Qwen-7B", port=8080)
        asr_svc.start(model_path=str(asr_model), port=8081)
        page._on_llm_action_finished(True, "")
        page._on_asr_action_finished(True, "")
        assert ":8080" in page._llm_status.text
        assert ":8081" in page._asr_status.text
        assert page._llm_stop_btn.isEnabled()
        assert page._asr_stop_btn.isEnabled()
        # A running process keeps its port; editing it would point clients at
        # a socket that is not listening.
        assert not page._llm_port_spin.isEnabled()
        assert not page._asr_port_spin.isEnabled()
        assert page._wf_cards["pipeline"][1].text() == "就緒"
        assert page._wf_cards["whisper"][1].text() == "就緒"
        assert page._wf_cards["subtitle"][1].text() == "就緒"
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()


def test_home_page_backend_selectors_persist_and_hide_fields(qt_app, tmp_path):
    cm = _make_config(tmp_path)
    llm_model = tmp_path / "Qwen-7B.gguf"
    asr_model = tmp_path / "Qwen3-ASR.gguf"
    llm_model.write_bytes(b"l")
    asr_model.write_bytes(b"a")
    cm.set("asr_server.model_path", str(asr_model))

    llm_svc = ManagedLLMService(
        _make_fake_server(), _make_fake_models({"Qwen-7B": llm_model}), cm)
    asr_svc = ManagedASRService(_make_fake_server(), cm)

    page = HomePage(
        config_manager=cm,
        llm_service=llm_svc,
        asr_service=asr_svc,
        get_whisper_models=lambda _scan: [{"name": "ggml-large-v3", "size": "3 GB"}],
    )
    try:
        page._poll_timer.stop()

        page._on_llm_backend_changed("inferzero")
        assert cm.get("server.backend") == "inferzero"
        assert page._llm_backend_seg.value() == "inferzero"
        assert "inferzero" in page._llm_engine_note.text()

        page._on_asr_srv_backend_changed("inferzero")
        assert cm.get("asr_server.backend") == "inferzero"
        assert page._asr_mmproj_row.isHidden()
        assert page._asr_device_box.isHidden()
        assert page._asr_slots_spin.isEnabled()

        # Empty value means "follow the LLM backend" again.
        page._on_llm_backend_changed("llama_cpp")
        page._on_asr_srv_backend_changed("")
        assert cm.get("asr_server.backend") == ""
        assert not page._asr_mmproj_row.isHidden()
        assert not page._asr_slots_spin.isEnabled()

        # While following, changing the LLM engine must update the ASR
        # controls immediately instead of leaving the previous layout.
        page._on_llm_backend_changed("inferzero")
        assert page._asr_mmproj_row.isHidden()
        assert page._asr_device_box.isHidden()
        assert page._asr_slots_spin.isEnabled()
        page._on_llm_backend_changed("llama_cpp")
        assert not page._asr_mmproj_row.isHidden()
        assert not page._asr_slots_spin.isEnabled()
    finally:
        page.close()
        page.deleteLater()
        qt_app.processEvents()
