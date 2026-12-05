"""Pure-Python file-queue model and recursive directory scanner.

Used by the Qt FileQueueWidget and directly tested without a GUI runtime.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set

from ui_helpers import parse_dropped_paths


def scan_directory(directory: str, valid_extensions: Set[str]) -> List[str]:
    """Recursively collect supported files under `directory`, subdirs included.

    os.walk (not Path.rglob) so an unreadable subdirectory is skipped instead
    of aborting the whole scan; sorted for a stable, readable order.
    """
    valid = {e.lower() for e in valid_extensions}
    found = []
    for root, _dirs, names in os.walk(directory, onerror=lambda _e: None):
        for name in names:
            if Path(name).suffix.lower() in valid:
                found.append(str(Path(root) / name))
    return sorted(found)


class FileListboxModel:
    """Pure-Python state for a file list.

    Holds a list of files; enforces: supported-extension filter + dedup.
    Calls on_change (if not None) on real mutations only (add, remove, clear),
    NOT on no-ops (duplicate add, unsupported add, missing remove,
    clear-when-empty).
    """

    def __init__(self, valid_extensions: set, on_change: Optional[Callable[[], None]] = None):
        self._valid = {e.lower() for e in valid_extensions}
        self._files: list = []
        self._on_change = on_change

    @property
    def files(self) -> list:
        return list(self._files)

    def is_supported(self, filepath: str) -> bool:
        return Path(filepath).suffix.lower() in self._valid

    def add(self, filepath: str) -> bool:
        if filepath in self._files or not self.is_supported(filepath):
            return False
        self._files.append(filepath)
        self._notify()
        return True

    def add_many(self, paths: Sequence[str]) -> int:
        """Add several files with one change notification."""
        added = 0
        for filepath in paths:
            if filepath in self._files or not self.is_supported(filepath):
                continue
            self._files.append(filepath)
            added += 1
        if added:
            self._notify()
        return added

    def add_dropped(self, raw_data: str) -> int:
        paths = (p.strip() for p in parse_dropped_paths(raw_data))
        return self.add_many([p for p in paths if p])

    def add_directory(self, directory: str) -> int:
        """Add every supported file under `directory` (recursive)."""
        return self.add_many(scan_directory(directory, self._valid))

    def remove(self, filepath: str) -> bool:
        if filepath not in self._files:
            return False
        self._files.remove(filepath)
        self._notify()
        return True

    def clear(self) -> None:
        if not self._files:
            return
        self._files.clear()
        self._notify()

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change()
