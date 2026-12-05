"""Tests for ui_helpers module: populate_language_combo, extract_combo_code, LogBuffer, _RunBus."""
import threading
from unittest.mock import MagicMock

import pytest

from ui_helpers import (
    CHANNEL_APP,
    CHANNEL_ASR_SERVER,
    CHANNEL_LABELS,
    LogBuffer,
    LogMixin,
    _LogBus,
    _RunBus,
    extract_combo_code,
    populate_language_combo,
)


class TestPopulateLanguageCombo:

    def _make_mock_combo(self):
        combo = MagicMock()
        combo._values = []
        combo._current = None

        def set_values(val):
            combo._values = list(val)

        def get_current():
            return combo._current

        def set_current(idx):
            combo._current = idx

        combo.__setitem__ = lambda self, key, val: set_values(val) if key == "values" else None
        combo.__getitem__ = lambda self, key: tuple(combo._values) if key == "values" else None
        combo.current = MagicMock(
            side_effect=lambda idx=None: set_current(idx) if idx is not None else get_current()
        )
        return combo

    def test_empty_languages(self):
        combo = self._make_mock_combo()
        result = populate_language_combo(combo, {})
        assert result["values"] == ()
        combo.current.assert_not_called()

    def test_populates_values_correctly(self):
        combo = self._make_mock_combo()
        languages = {"en": "English", "zh": "Chinese"}
        populate_language_combo(combo, languages)
        values = list(combo["values"])
        assert "en - English" in values
        assert "zh - Chinese" in values

    def test_no_saved_value_selects_first(self):
        combo = self._make_mock_combo()
        languages = {"en": "English", "zh": "Chinese", "ja": "Japanese"}
        populate_language_combo(combo, languages)
        combo.current.assert_called_with(0)

    def test_saved_value_selects_matching_entry(self):
        combo = self._make_mock_combo()
        languages = {"en": "English", "zh": "Chinese", "ja": "Japanese"}
        populate_language_combo(combo, languages, saved_value="zh")
        combo.current.assert_called_with(1)

    def test_saved_value_not_found_selects_first(self):
        combo = self._make_mock_combo()
        languages = {"en": "English", "zh": "Chinese"}
        populate_language_combo(combo, languages, saved_value="xx")
        combo.current.assert_called_with(0)

    def test_saved_value_empty_string_selects_first(self):
        combo = self._make_mock_combo()
        languages = {"en": "English", "zh": "Chinese"}
        populate_language_combo(combo, languages, saved_value="")
        combo.current.assert_called_with(0)

    def test_returns_combo_object(self):
        combo = self._make_mock_combo()
        result = populate_language_combo(combo, {"en": "English"})
        assert result is combo

    def test_single_language(self):
        combo = self._make_mock_combo()
        populate_language_combo(combo, {"en": "English"})
        values = list(combo["values"])
        assert values == ["en - English"]
        combo.current.assert_called_with(0)

    def test_preserves_insertion_order(self):
        combo = self._make_mock_combo()
        languages = {"ja": "Japanese", "en": "English", "zh": "Chinese"}
        populate_language_combo(combo, languages)
        assert list(combo["values"]) == ["ja - Japanese", "en - English", "zh - Chinese"]

    def test_populates_real_qcombobox(self, qt_app):
        from PySide6.QtWidgets import QComboBox

        combo = QComboBox()
        populate_language_combo(combo, {"ja": "Japanese", "en": "English"}, saved_value="en")
        assert combo.count() == 2
        assert combo.currentText() == "en - English"


class TestExtractComboCode:

    def test_standard_format(self):
        assert extract_combo_code("en - English") == "en"

    def test_code_with_dash_in_name(self):
        assert extract_combo_code("zh-cn - Chinese (Simplified)") == "zh-cn"

    def test_no_separator(self):
        assert extract_combo_code("en") == "en"

    def test_empty_string(self):
        assert extract_combo_code("") == ""

    def test_separator_only(self):
        assert extract_combo_code(" - ") == ""

    def test_multiple_separators(self):
        assert extract_combo_code("en - English - US") == "en"


class TestRunBusConcurrency:
    def test_active_snapshot_survives_concurrent_begin_and_clear(self):
        bus = _RunBus()
        errors = []
        stop = threading.Event()

        def writer():
            i = 0
            while not stop.is_set():
                bus.begin(f"c{i % 20}", "x")
                bus.clear(f"c{i % 20}")
                i += 1

        def reader():
            for _ in range(5000):
                try:
                    bus.active()
                except Exception as error:
                    errors.append(error)
                    return

        readers = [threading.Thread(target=reader) for _ in range(2)]
        writers = [threading.Thread(target=writer) for _ in range(2)]
        for thread in readers + writers:
            thread.start()
        for thread in readers:
            thread.join()
        stop.set()
        for thread in writers:
            thread.join()

        assert errors == []


def test_log_buffer_retains_newest_and_reports_overflow_once():
    buffer = LogBuffer(capacity=2)
    for i in range(10000):
        buffer.put(i)
    assert buffer.qsize() == 2
    assert buffer.take_dropped() == 9998
    assert buffer.take_dropped() == 0
    assert [buffer.get_nowait(), buffer.get_nowait()] == [9998, 9999]


def test_log_buffer_rejects_empty_capacity():
    with pytest.raises(ValueError):
        LogBuffer(capacity=0)


def test_channel_labels_include_asr_server():
    assert CHANNEL_ASR_SERVER in CHANNEL_LABELS


def test_log_mixin_emits_on_its_channel(monkeypatch):
    bus = _LogBus()
    import ui_helpers
    monkeypatch.setattr(ui_helpers, "log_bus", bus)
    seen = []
    bus.subscribe_all(lambda lv, msg, ch: seen.append((lv, msg, ch)))

    class Dummy(LogMixin):
        log_channel = CHANNEL_APP

    Dummy()._log("INFO", "hello")
    assert seen == [("INFO", "hello", CHANNEL_APP)]


@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
