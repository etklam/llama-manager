"""Pure-Python UI event buses, log buffer, and shared combo/drop helpers.

Decoupled from any GUI toolkit so worker threads, runners, and tests run
without importing Tkinter or Qt.
"""
from __future__ import annotations

import queue
import re
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# Log widget pump: how often the UI thread drains the log buffer, and the cap
# per tick so one chatty emitter cannot monopolize a redraw.
LOG_POLL_MS = 80
LOG_DRAIN_MAX = 200
LOG_QUEUE_MAX = 4000


class LogBuffer(queue.Queue):
    """Nonblocking, thread-safe recent history with explicit overflow reporting."""

    def __init__(self, capacity: int = LOG_QUEUE_MAX):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        super().__init__()
        self.capacity = capacity
        self._dropped = 0

    def _put(self, item):
        # Queue holds its mutex while calling this hook.
        if len(self.queue) >= self.capacity:
            self.queue.popleft()
            self.unfinished_tasks -= 1
            self._dropped += 1
        self.queue.append(item)

    def take_dropped(self) -> int:
        with self.mutex:
            count, self._dropped = self._dropped, 0
            return count


# Log channels. Every emitter names the subsystem it speaks for so the unified
# log drawer can filter without losing context.
CHANNEL_APP = "app"
CHANNEL_SERVER = "server"
CHANNEL_ASR_SERVER = "asr_server"
CHANNEL_TRANSLATE = "translate"
CHANNEL_WHISPER = "whisper"
CHANNEL_PIPELINE = "pipeline"
CHANNEL_MANGA = "manga"

CHANNEL_LABELS = {
    CHANNEL_APP: "應用",
    CHANNEL_SERVER: "LLM伺服器",
    CHANNEL_ASR_SERVER: "ASR伺服器",
    CHANNEL_TRANSLATE: "翻譯",
    CHANNEL_WHISPER: "轉錄",
    CHANNEL_PIPELINE: "管線",
    CHANNEL_MANGA: "漫畫",
}


class _LogBus:
    """Fan-out log bus with per-channel subscriptions."""

    def __init__(self):
        self._subscribers = []
        self._lock = threading.RLock()

    def subscribe(self, fn, channels: Optional[Sequence[str]] = None):
        """Subscribe to `channels` (all channels when None)."""
        entry = (fn, frozenset(channels) if channels else None, False)
        with self._lock:
            self._subscribers.append(entry)

        def _unsub():
            with self._lock:
                try:
                    self._subscribers.remove(entry)
                except ValueError:
                    pass

        return _unsub

    def subscribe_all(self, fn):
        """Subscribe to every channel with the channel name passed through."""
        entry = (fn, None, True)
        with self._lock:
            self._subscribers.append(entry)

        def _unsub():
            with self._lock:
                try:
                    self._subscribers.remove(entry)
                except ValueError:
                    pass

        return _unsub

    def emit(self, level: str, msg: str, channel: str = CHANNEL_APP) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for fn, channels, wants_channel in subscribers:
            if channels is not None and channel not in channels:
                continue
            if wants_channel:
                fn(level, msg, channel)
            else:
                fn(level, msg)


log_bus = _LogBus()


# ---------------------------------------------------------------------------
# Run status
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunState:
    """What one subsystem is doing right now, for the persistent header."""

    channel: str
    label: str
    state: str = "busy"           # busy | ok | warn | error | idle
    detail: str = ""
    percent: Optional[float] = None

    @property
    def active(self) -> bool:
        return self.state == "busy"


class _RunBus:
    """Thread-safe fan-out for run status, keyed by subsystem channel."""

    def __init__(self):
        self._subscribers = []
        self._states: dict = {}
        self._lock = threading.RLock()

    def subscribe(self, fn: Callable[[RunState], None]):
        with self._lock:
            self._subscribers.append(fn)

        def _unsub():
            with self._lock:
                try:
                    self._subscribers.remove(fn)
                except ValueError:
                    pass

        return _unsub

    def states(self):
        """Current state per channel; the shell reads this when built."""
        with self._lock:
            return dict(self._states)

    def active(self):
        """Every channel currently doing work, in emission order."""
        with self._lock:
            return [state for state in self._states.values() if state.active]

    def begin(self, channel: str, label: str, detail: str = "") -> None:
        self._emit(RunState(channel, label, "busy", detail, None))

    def progress(self, channel: str, label: str, percent: Optional[float] = None,
                 detail: str = "") -> None:
        self._emit(RunState(channel, label, "busy", detail, percent))

    def end(self, channel: str, label: str, state: str = "ok", detail: str = "") -> None:
        self._emit(RunState(channel, label, state, detail, None))

    def clear(self, channel: str) -> None:
        self._emit(RunState(channel, "", "idle", "", None))

    def _emit(self, state: RunState) -> None:
        with self._lock:
            if state.state == "idle":
                self._states.pop(state.channel, None)
            else:
                self._states[state.channel] = state
            subscribers = list(self._subscribers)
        for fn in subscribers:
            fn(state)


run_bus = _RunBus()


def parse_dropped_paths(raw_data: str):
    """Parse braced or whitespace-separated paths from drop payloads."""
    paths = re.findall(r'\{([^}]+)\}', raw_data)
    if not paths:
        paths = raw_data.split()
    return paths


def populate_language_combo(combo, languages, saved_value=None):
    """Populate a QComboBox or dict-like combo mock with ``code - name`` items."""
    codes = list(languages.keys())
    names = [f"{c} - {languages[c]}" for c in codes]

    is_qcombo = False
    try:
        from PySide6.QtWidgets import QComboBox
        is_qcombo = isinstance(combo, QComboBox)
    except ImportError:
        pass

    if is_qcombo:
        combo.clear()
        if names:
            combo.addItems(names)
            target_idx = 0
            if saved_value:
                for i, n in enumerate(names):
                    if n.startswith(saved_value):
                        target_idx = i
                        break
            combo.setCurrentIndex(target_idx)
        return combo

    # Dict-like mock / test double API
    combo["values"] = tuple(names)
    if not names:
        return combo
    if saved_value:
        for i, n in enumerate(names):
            if n.startswith(saved_value):
                combo.current(i)
                break
        else:
            combo.current(0)
    else:
        combo.current(0)
    return combo


def extract_combo_code(var_value: str) -> str:
    """Extract the language code from a ``code - Display`` combo string."""
    return var_value.split(" - ")[0] if " - " in var_value else var_value


class LogMixin:
    """Emit structured log lines onto ``log_bus`` for a subsystem channel."""

    log_channel: str = CHANNEL_APP

    def _log(self, level: str, message: str) -> None:
        log_bus.emit(level, message, self.log_channel)

    def _clear_log(self) -> None:
        """Retained as a harmless hook for callers that notify log clearing."""
        return None
