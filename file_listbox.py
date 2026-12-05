"""FileListbox — shared file-list widget used by subtitle_tab, whisper_tab,
and pipeline_card. Owns a FileListboxModel (pure-Python state) + a tk.Listbox
+ Browse/Clear buttons + DnD registration.

Three callers differ only in valid extensions. Subclasses ttk.Frame so it
composes inside any container; caller wraps in a LabelFrame if it wants a title.
"""
import os
import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set

from tkinterdnd2 import DND_FILES

from ui_helpers import parse_dropped_paths
from ui_theme import theme
from ui_tokens import SPACE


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
    """Pure-Python state for a file listbox.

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
        """Add several files with one change notification.

        Calling add() for every file rebuilt the Tk listbox once per file, so
        adding a large folder was quadratic and reset the user's selection for
        each item.
        """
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
        # ponytail: parse_dropped_paths already lives in ui_helpers — reuse it.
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


class FileListbox(ttk.Frame):
    """ttk.Frame holding: button row (Browse/Clear) + listbox (with DnD) + scrollbar.

    Caller wraps in a LabelFrame if a titled section is wanted.
    Exposes `.files` (read-only list), `.listbox`, and `.button_row`
    (the ttk.Frame holding Browse/Clear — caller can pack extra widgets there).
    """

    def __init__(self, parent, valid_extensions: set,
                 filetypes_label: str = "Files",
                 filetypes_exts: Optional[Sequence[str]] = None,
                 browse_text: str = "選擇檔案",
                 clear_text: str = "清空",
                 on_change: Optional[Callable[[], None]] = None,
                 on_clear: Optional[Callable[[], None]] = None,
                 empty_hint: str = "拖放檔案到這裡",
                 height: int = 5):
        super().__init__(parent, style="Surface.TFrame")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.model = FileListboxModel(valid_extensions, on_change=self._on_model_changed)
        self._user_on_change = on_change
        self._user_on_clear = on_clear
        self._empty_hint = empty_hint

        self.button_row = ttk.Frame(self, style="Surface.TFrame")
        self.button_row.grid(row=0, column=0, sticky=tk.W)
        ttk.Button(self.button_row, text=browse_text, style="Ghost.TButton",
                   command=self._browse).pack(side=tk.LEFT, padx=(0, SPACE["tight"]))
        ttk.Button(self.button_row, text=clear_text, style="Ghost.TButton",
                   command=self._request_clear).pack(side=tk.LEFT,
                                                     padx=(0, SPACE["tight"]))

        list_frame = ttk.Frame(self, style="Inset.TFrame")
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(SPACE["tight"], 0))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self._listbox = tk.Listbox(list_frame, height=height,
                                   selectmode=tk.EXTENDED, exportselection=False)
        theme().register_classic(self._listbox, "listbox")
        self._listbox.grid(row=0, column=0, sticky="nsew")

        self._listbox.drop_target_register(DND_FILES)
        self._listbox.dnd_bind('<<Drop>>', self._on_drop)

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL,
                                  command=self._listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._listbox.config(yscrollcommand=scrollbar.set)

        # An empty list that says "drag files here" teaches the affordance;
        # drag-and-drop is otherwise invisible, since nothing in a bare listbox
        # suggests it accepts a drop.
        self._hint = ttk.Label(list_frame, text=empty_hint, style="Faint.TLabel",
                               anchor="center")
        self._render_hint()

        if filetypes_exts is None:
            filetypes_exts = sorted(valid_extensions)
        # ponytail: filedialog wants a single "*.ext1;*.ext2" glob string.
        self._filetypes = [
            (filetypes_label, ";".join(f"*{e}" for e in filetypes_exts)),
            ("All files", "*.*"),
        ]

    @property
    def files(self) -> list:
        return self.model.files

    @property
    def listbox(self) -> tk.Listbox:
        return self._listbox

    def add(self, filepath: str) -> bool:
        return self.model.add(filepath)

    def add_many(self, paths: Sequence[str]) -> int:
        return self.model.add_many(paths)

    def add_directory(self, directory: str) -> int:
        """Add every supported file under `directory` (recursive)."""
        return self.model.add_directory(directory)

    def remove(self, filepath: str) -> bool:
        return self.model.remove(filepath)

    def clear(self) -> None:
        self.model.clear()
        self._listbox.delete(0, tk.END)  # always wipe display (matches old behavior)
        self._render_hint()

    def _request_clear(self) -> None:
        if self._user_on_clear is not None:
            self._user_on_clear()
        else:
            self.clear()

    def _browse(self) -> None:
        files = filedialog.askopenfilenames(filetypes=self._filetypes)
        self.model.add_many(files)

    def _on_drop(self, event) -> None:
        self.model.add_dropped(event.data)

    def _on_model_changed(self) -> None:
        # ponytail: model is single source of truth, rebuild listbox each change.
        old_files = self.model.files
        selected = {
            old_files[index]
            for index in self._listbox.curselection()
            if index < len(old_files)
        }
        scroll = self._listbox.yview()[0]
        self._listbox.delete(0, tk.END)
        for index, filepath in enumerate(self.model.files):
            self._listbox.insert(tk.END, Path(filepath).name)
            if filepath in selected:
                self._listbox.selection_set(index)
        self._listbox.yview_moveto(scroll)
        self._render_hint()
        if self._user_on_change is not None:
            self._user_on_change()

    def _render_hint(self) -> None:
        """Show the drop hint only while the list is empty."""
        if self.model.files:
            self._hint.place_forget()
        else:
            self._hint.place(relx=0.5, rely=0.5, anchor="center")
