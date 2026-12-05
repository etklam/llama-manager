"""
Subtitle Translation Tab - tkinter GUI for batch SRT/TXT translation.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.atomic_io import CommitGate, atomic_write_text
from utils.srt_parser import (
    parse_srt_from_file, generate_srt_from_list, output_path_for, read_text_auto,
)
from translation.local_llm_translator import LocalLLMTranslator
from translation.translator_factory import create_translator
from translation.opencode_session import OpenCodeFileTranslator
from translation.transport import FatalProviderError, ProviderUnavailableError
from translation.preflight import plan_for_target

from constants import SUPPORTED_SUBTITLE, TARGET_LANGUAGES, SOURCE_LANGUAGES
from ui_helpers import (
    CHANNEL_TRANSLATE, LogMixin, populate_language_combo, extract_combo_code,
    run_bus,
)
from ui_kit import (
    ActionBar, Disclosure, FieldGrid, ScrollArea, Section, labelled_scale,
)
from ui_tokens import SPACE
from config_helpers import (
    CONTEXT_MODE_LABELS,
    build_translation_config,
    context_mode_from_label,
    set_config_values,
)
from llm_target import (
    MODE_LOCAL, MODE_REMOTE, MODE_OPENCODE,
    active_profile, current_mode, list_profiles, resolve_llm_target,
    set_active_profile, set_mode,
)
from llm_settings_dialog import LLMSettingsDialog
from file_listbox import FileListbox

LLM_MODE_LABELS = {
    MODE_LOCAL: '本地 llama-server',
    MODE_REMOTE: '遠端 API',
    MODE_OPENCODE: 'OpenCode',
}
LLM_MODE_FROM_LABEL = {label: mode for mode, label in LLM_MODE_LABELS.items()}


@dataclass(frozen=True)
class RunSnapshot:
    """Everything one translation run uses, read on the UI thread up front.

    Tk variables are mutable and thread-unsafe: freezing them into an
    immutable snapshot before the worker starts means the run cannot be
    re-targeted mid-flight by a tab switch, a combobox edit, or a slider
    drag. UI changes during execution configure the *next* run only.
    """

    files: tuple
    target_lang: str
    replace_original: bool
    # Complete translator config: model/endpoint, context mode, requested
    # workers and generation settings. Preflight may only add discovered
    # capacity/effective-worker values to a copy, never re-resolve them.
    config: dict
    run_id: int


class SubtitleTranslationTab(LogMixin, ttk.Frame):
    """GUI tab for batch subtitle translation."""

    log_channel = CHANNEL_TRANSLATE

    def __init__(self, parent, get_port_callback, get_model_callback, config_manager=None):
        super().__init__(parent, style="Canvas.TFrame")
        self._get_port = get_port_callback
        self._get_model = get_model_callback
        self._config_manager = config_manager
        self._translator: Optional[LocalLLMTranslator] = None
        self._file_list: list = []
        self._translating = False
        self._stop_requested = False
        self._failed_files = 0
        # Identifies the current run; late callbacks from an older run
        # compare against it and never mutate a newer run's UI state.
        self._run_seq = 0
        # Progress state read by _on_progress (set per-run in _run_translation).
        self._current_file_idx = 0
        self._total_files = 1
        self._file_start_time = time.time()

        # Built before _create_ui because the target section reads it, and the
        # advanced section (which used to own it) now renders after that.
        saved_context_mode = (
            config_manager.get("ui.context_mode", "none") if config_manager else "none")
        self._context_mode_var = tk.StringVar(
            value=CONTEXT_MODE_LABELS.get(saved_context_mode,
                                          CONTEXT_MODE_LABELS['none']))

        self._init_translator()
        self._create_ui()

    def on_surface_shown(self):
        """Shell hook, replacing the notebook's tab-changed routing."""
        self._sync_context_mode_from_config()
        self.refresh_model()

    def _sync_context_mode_from_config(self):
        if not self._config_manager or not hasattr(self, '_context_mode_var'):
            return
        saved = self._config_manager.get('ui.context_mode', 'none')
        self._context_mode_var.set(
            CONTEXT_MODE_LABELS.get(saved, CONTEXT_MODE_LABELS['none']))

    def _current_target(self):
        """The LLM endpoint this tab's next run uses, from the shared resolver."""
        return resolve_llm_target(
            self._config_manager, self._get_port, self._get_model)

    def _build_translation_config(self) -> dict:
        return build_translation_config(
            self._config_manager, self._current_target())

    def _init_translator(self):
        """Initialize the idle translator with current config.

        Closes the previous idle translator's HTTP client: the run creates
        its own translator, so this instance only configures defaults until
        the next run replaces it.
        """
        config = self._build_translation_config()
        previous, self._translator = self._translator, create_translator(config, local_factory=LocalLLMTranslator)
        if previous is not None:
            previous.close()

    def refresh_model(self):
        """Refresh from current server model and LLM connection settings.

        Entering this tab mid-run must not replace an active run's
        translator: the run keeps the model, endpoint and settings it
        started with, and these refreshes configure the next run only.
        """
        if not self._translating:
            self._init_translator()
        self._update_model_display()
        self._sync_workers_from_config()
        self._refresh_llm_profile_combo()

    def _sync_workers_from_config(self):
        """Pull ui.max_workers back into the slider.

        A Server-tab preset writes the slot count it configured into
        ui.max_workers, but this tab only read that key when it was built, so the
        slider kept showing a stale number until restart. This runs on tab
        switch, which is the point where the user would look at it.
        """
        if not self._config_manager:
            return
        saved = self._config_manager.get("ui.max_workers", None)
        if not isinstance(saved, int) or saved < 1:
            return
        self._workers_var.set(saved)
        self._workers_label.config(text=str(saved))

    def load_file(self, filepath: str):
        """Load a single file into the file list."""
        self._file_listbox_widget.add(filepath)

    # --- UI Creation ---

    def _create_ui(self):
        """Heading, then queue, then backend, then advanced, then run controls.

        Reading order matches run order: what to translate, into what, through
        which model, with which tuning, then go. The log is no longer here —
        it is the shell's drawer, shared by every surface.
        """
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        heading = ttk.Frame(self, style="Canvas.TFrame")
        heading.grid(row=0, column=0, sticky="ew",
                     padx=SPACE["page"], pady=(SPACE["section"], SPACE["loose"]))
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, text="字幕翻譯", style="Display.TLabel").grid(
            row=0, column=0, sticky="w")
        self._opencode_button = ttk.Button(
            heading, text="OpenCode CLI 翻譯…", style="Accent.TButton",
            command=self._open_opencode_settings)
        self._opencode_button.grid(row=0, column=1, rowspan=2, sticky="e",
                                   padx=(SPACE["base"], 0))
        ttk.Label(heading, text="翻譯 SRT 與 TXT；輸出只在整檔成功後才寫入。",
                  style="CanvasMuted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(SPACE["hair"], 0))

        body = ScrollArea(self)
        body.grid(row=1, column=0, sticky="nsew")
        content = body.body
        content.columnconfigure(0, weight=1)

        self._create_file_section(content, row=0)
        self._create_target_section(content, row=1)
        self._create_options_section(content, row=2)
        self._create_control_section(content, row=3)

    def _create_file_section(self, parent, row):
        section = Section(parent, "來源檔案",
                          "拖放或選擇 .srt／.txt；整個資料夾可從「語音轉錄」帶入。")
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["loose"]))

        self._file_listbox_widget = FileListbox(
            section.body, valid_extensions=SUPPORTED_SUBTITLE,
            filetypes_label="字幕檔",
            filetypes_exts=[".srt", ".txt"],
            on_change=self._sync_file_list,
            empty_hint="拖放 .srt 或 .txt 檔到這裡",
            height=6,
        )
        self._file_listbox_widget.grid(row=0, column=0, sticky="ew")
        self._file_listbox = self._file_listbox_widget.listbox

        self._replace_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self._file_listbox_widget.button_row,
                        text="覆寫原檔",
                        variable=self._replace_var).pack(
            side=tk.LEFT, padx=(SPACE["base"], 0))

    def _create_target_section(self, parent, row):
        """Languages and the LLM backend: everything that decides the output."""
        section = Section(parent, "翻譯目標與後端")
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["loose"]))

        grid = FieldGrid(section.body, columns=2, label_width=10)
        grid.grid(row=0, column=0, sticky="ew")

        last_source = self._config_manager.get("ui.last_source_lang", "auto") if self._config_manager else "auto"
        self._source_var = tk.StringVar(value=last_source)
        self._source_combo = ttk.Combobox(
            grid.add("來源語言"), textvariable=self._source_var, state="readonly")
        self._source_combo.pack(fill="x")

        last_target = self._config_manager.get("ui.last_target_lang", "zh-tw") if self._config_manager else "zh-tw"
        self._target_var = tk.StringVar(value=last_target)
        self._target_combo = ttk.Combobox(
            grid.add("目標語言", column=1), textvariable=self._target_var,
            state="readonly")
        self._target_combo.pack(fill="x")

        self._context_mode_combo = ttk.Combobox(
            grid.add("翻譯模式"), textvariable=self._context_mode_var,
            values=list(CONTEXT_MODE_LABELS.values()), state="readonly")
        self._context_mode_combo.pack(fill="x")

        # This is the app-wide backend switch: the Workbench pipeline reads
        # whatever is selected here rather than offering its own.
        mode = current_mode(self._config_manager)
        self._llm_mode_var = tk.StringVar(
            value=LLM_MODE_LABELS.get(mode, LLM_MODE_LABELS[MODE_LOCAL]))
        self._llm_mode_combo = ttk.Combobox(
            grid.add("LLM 連線", column=1), textvariable=self._llm_mode_var,
            values=list(LLM_MODE_LABELS.values()), state="readonly")
        self._llm_mode_combo.pack(fill="x")
        self._llm_mode_combo.bind('<<ComboboxSelected>>',
                                  self._on_llm_mode_changed)

        profile_cell = grid.add("遠端設定檔")
        self._llm_profile_var = tk.StringVar()
        self._llm_profile_combo = ttk.Combobox(
            profile_cell, textvariable=self._llm_profile_var, state="readonly")
        self._llm_profile_combo.pack(side="left", fill="x", expand=True)
        self._llm_profile_combo.bind('<<ComboboxSelected>>',
                                     self._on_llm_profile_changed)
        ttk.Button(profile_cell, text="設定…", style="Ghost.TButton",
                   command=self._open_llm_settings).pack(
            side="left", padx=(SPACE["snug"], 0))

        model_cell = grid.add("使用模型", column=1)
        self._model_label = ttk.Label(model_cell, text="(未知)",
                                      style="MonoMuted.TLabel", anchor="w")
        self._model_label.pack(fill="x")

        self._populate_languages()
        self._update_model_display()
        self._refresh_llm_profile_combo()

    def _create_options_section(self, parent, row):
        """Generation tuning. Collapsed: correct defaults, rarely touched."""
        cm = self._config_manager
        saved_batch = cm.get("ui.batch_size", 15) if cm else 15
        saved_temp = cm.get("ui.temperature", 0.2) if cm else 0.2
        saved_tokens = cm.get("ui.max_tokens", 16384) if cm else 16384
        saved_workers = cm.get("ui.max_workers", 3) if cm else 3
        saved_fast = cm.get("ui.single_step", True) if cm else True

        self._adv_frame = Disclosure(parent, "進階生成設定")
        self._adv_frame.grid(row=row, column=0, sticky="ew",
                             padx=SPACE["page"], pady=(0, SPACE["loose"]))

        grid = FieldGrid(self._adv_frame.body, columns=2, label_width=10)
        grid.grid(row=0, column=0, sticky="ew")

        self._batch_var = tk.IntVar(value=saved_batch)
        holder, self._batch_label = labelled_scale(
            grid.add("批次行數"), self._batch_var, 1, 50)
        holder.pack(anchor="w")
        self._batch_scale = holder.scale

        self._temp_var = tk.DoubleVar(value=saved_temp)
        temp_holder, self._temp_label = labelled_scale(
            grid.add("溫度", column=1), self._temp_var, 0, 2, fmt="{:.2f}")
        temp_holder.pack(anchor="w")
        self._temperature_scale = temp_holder.scale

        self._tokens_var = tk.IntVar(value=saved_tokens)
        self._tokens_combo = ttk.Combobox(
            grid.add("最大輸出 tokens"), textvariable=self._tokens_var,
            values=[512, 1024, 2048, 4096, 8192, 16384, 32768],
            width=10, state="readonly")
        self._tokens_combo.pack(anchor="w")

        self._workers_var = tk.IntVar(value=saved_workers)
        workers_holder, self._workers_label = labelled_scale(
            grid.add("並發數", column=1,
                     hint="實際並發會被伺服器的 slot 數限制。"),
            self._workers_var, 1, 8, length=120)
        workers_holder.pack(anchor="w")
        self._workers_scale = workers_holder.scale

        self._fast_mode_var = tk.BooleanVar(value=saved_fast)
        ttk.Checkbutton(self._adv_frame.body,
                        text="快速模式（跳過直譯，只輸出意譯）",
                        variable=self._fast_mode_var).grid(
            row=1, column=0, sticky="w", pady=(SPACE["snug"], 0))

        self._generation_note = ttk.Label(self._adv_frame.body, text='', wraplength=620,
                                          justify='left', style='Micro.TLabel')
        self._generation_note.grid(row=2, column=0, sticky='w')
        self._refresh_llm_profile_combo()

    def _create_control_section(self, parent, row):
        section = Section(parent, "執行", flush=True)
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["page"]))

        self._progress_var = tk.DoubleVar(value=0)
        self._progress_bar = ttk.Progressbar(
            section.body, variable=self._progress_var, maximum=100,
            style="Accent.Horizontal.TProgressbar")
        self._progress_bar.grid(row=0, column=0, sticky="ew")

        self._progress_label = ttk.Label(section.body, text="就緒",
                                         style="MonoMuted.TLabel", anchor="w")
        self._progress_label.grid(row=1, column=0, sticky="ew",
                                  pady=(SPACE["snug"], SPACE["base"]))

        bar = ActionBar(section.body)
        bar.grid(row=2, column=0, sticky="ew")
        self._start_btn = bar.primary("開始翻譯", self._start_translation)
        self._stop_btn = bar.danger("停止", self._stop_translation)
        self._stop_btn.state(("disabled",))

    # --- LLM connection controls ---

    def _on_llm_mode_changed(self, event=None):
        mode = LLM_MODE_FROM_LABEL.get(self._llm_mode_var.get(), MODE_LOCAL)
        set_mode(self._config_manager, mode)
        self._refresh_llm_profile_combo()
        self._update_model_display()

    def _on_llm_profile_changed(self, event=None):
        name = self._llm_profile_var.get()
        for profile in list_profiles(self._config_manager):
            if profile.get('name') == name:
                set_active_profile(self._config_manager, profile.get('id', ''))
                break
        self._update_model_display()

    def _refresh_llm_profile_combo(self):
        """Show saved profiles; the selector is meaningful only in remote mode."""
        if hasattr(self, '_llm_mode_var'):
            self._llm_mode_var.set(LLM_MODE_LABELS[current_mode(self._config_manager)])
        profiles = list_profiles(self._config_manager)
        names = [p.get('name', '') for p in profiles]
        self._llm_profile_combo['values'] = names
        active = active_profile(self._config_manager)
        if active is not None:
            self._llm_profile_var.set(active.get('name', ''))
        elif profiles:
            # Show and select the first profile together. Selecting it in the
            # combobox without persisting active_profile_id makes the UI claim
            # a backend that resolve_llm_target() never reads.
            set_active_profile(self._config_manager, profiles[0].get('id', ''))
            self._llm_profile_var.set(profiles[0].get('name', ''))
        else:
            self._llm_profile_var.set('')
        opencode = current_mode(self._config_manager) == MODE_OPENCODE
        if hasattr(self, '_generation_note'):
            self._generation_note.config(text=(
                'OpenCode：每檔案一個 CLI session，直接讀檔、翻譯及寫檔；分批、溫度與 token 設定不適用。'
                if opencode else ''))
        if hasattr(self, '_temperature_scale'):
            self._temperature_scale.state(('disabled',) if opencode else ('!disabled',))
        if hasattr(self, '_batch_scale'):
            self._batch_scale.state(('disabled',) if opencode else ('!disabled',))
        if hasattr(self, '_tokens_combo'):
            self._tokens_combo.config(state='disabled' if opencode else 'readonly')
        if hasattr(self, '_context_mode_combo'):
            self._context_mode_combo.config(state='disabled' if opencode else 'readonly')
        remote = current_mode(self._config_manager) == MODE_REMOTE
        state = 'readonly' if remote and names else 'disabled'
        self._llm_profile_combo.config(state=state)
        # Worker count for a remote run comes from the profile, so the local
        # slider would lie about what a run will do; grey it out instead.
        if hasattr(self, '_workers_scale'):
            self._workers_scale.state(('disabled',) if current_mode(self._config_manager) != MODE_LOCAL else ('!disabled',))

    def _open_opencode_settings(self):
        """Visible shortcut to the shared backend selector and CLI settings."""
        self._llm_mode_var.set(LLM_MODE_LABELS[MODE_OPENCODE])
        self._on_llm_mode_changed()
        self._open_llm_settings()

    def _open_llm_settings(self):
        if current_mode(self._config_manager) == MODE_OPENCODE:
            from opencode_settings_dialog import OpenCodeSettingsDialog
            OpenCodeSettingsDialog(self, self._config_manager, self._on_llm_settings_changed)
        else:
            LLMSettingsDialog(
                self, self._config_manager, on_change=self._on_llm_settings_changed)

    def _on_llm_settings_changed(self):
        self._refresh_llm_profile_combo()
        self._update_model_display()

    # --- Language population ---

    def _populate_languages(self):
        last_source = self._source_var.get()
        populate_language_combo(self._source_combo, SOURCE_LANGUAGES, last_source)

        last_target = self._target_var.get()
        populate_language_combo(self._target_combo, TARGET_LANGUAGES, last_target)

        self._source_combo.bind('<<ComboboxSelected>>', self._on_language_changed)
        self._target_combo.bind('<<ComboboxSelected>>', self._on_language_changed)

    def _update_model_display(self):
        if current_mode(self._config_manager) != MODE_LOCAL:
            # In remote mode the translation model is the profile's model,
            # not whichever GGUF the Server tab last loaded.
            target = self._current_target()
            model = target.model or "(no model configured)"
            self._model_label.config(text=f"{target.name}: {model}")
            return
        model = self._get_model()
        if model:
            self._model_label.config(text=model)
        else:
            self._model_label.config(text="(no model loaded)")

    def _on_language_changed(self, event=None):
        """Save language selections when user changes them."""
        if self._config_manager:
            source_code = self._get_source_code()
            target_code = self._get_target_code()
            if source_code:
                self._config_manager.set("ui.last_source_lang", source_code)
            if target_code:
                self._config_manager.set("ui.last_target_lang", target_code)

    def _get_target_code(self):
        return extract_combo_code(self._target_var.get())

    def _get_source_code(self):
        return extract_combo_code(self._source_var.get())

    # --- Actions ---

    def _sync_file_list(self):
        """Mirror the widget's file list so _start_translation reads it."""
        self._file_list = self._file_listbox_widget.files

    def _start_translation(self):
        if not self._file_list:
            messagebox.showwarning("沒有檔案", "請先選擇要翻譯的字幕檔。")
            return

        if self._translating:
            return

        # Read every Tk variable here, on the UI thread, and freeze them into
        # the run's snapshot: the preflight and the workers below run
        # off-thread, and Tk variables are neither safe to touch from there
        # nor a stable source of run settings once the run has started.
        target = self._current_target()
        config = build_translation_config(self._config_manager, target)
        config['batch_size'] = self._batch_var.get()
        config['temperature'] = self._temp_var.get()
        config['max_tokens'] = self._tokens_var.get()
        config['single_step'] = self._fast_mode_var.get()
        context_var = getattr(self, '_context_mode_var', None)
        config['context_mode'] = context_mode_from_label(
            context_var.get() if context_var else config.get('context_mode', 'none')
        )
        if target.mode == MODE_LOCAL:
            requested_workers = int(float(self._workers_var.get()))
            config['max_workers'] = requested_workers
        else:
            # Remote concurrency is the profile's max_workers; the (disabled)
            # slider describes llama-server workers, not the provider's limits.
            requested_workers = config['max_workers']

        self._run_seq += 1
        snapshot = RunSnapshot(
            files=tuple(self._file_list),
            target_lang=self._get_target_code(),
            replace_original=self._replace_var.get(),
            config=config,
            run_id=self._run_seq,
        )

        self._translating = True
        self._stop_requested = False
        self._start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._file_listbox.config(state="disabled")
        self._progress_var.set(0)
        self._progress_bar.configure(style="Accent.Horizontal.TProgressbar")
        run_bus.begin(CHANNEL_TRANSLATE, f"翻譯 {len(snapshot.files)} 個檔案",
                      "準備中…")

        if self._config_manager:
            updates = {
                "ui.batch_size": config['batch_size'],
                "ui.temperature": config['temperature'],
                "ui.max_tokens": config['max_tokens'],
                "ui.single_step": config['single_step'],
                "ui.context_mode": config['context_mode'],
            }
            # Persist what the user asked for, not the value the clamp settles
            # on: the clamp reflects the server that happens to be running now,
            # and saving it would silently ratchet the slider down after one run
            # against a single-slot server. Remote runs use the profile's
            # workers, so the slider is not saved from that path at all.
            if target.mode == MODE_LOCAL:
                updates["ui.max_workers"] = requested_workers
            set_config_values(self._config_manager, updates)

        thread = threading.Thread(
            target=self._preflight_and_translate, args=(snapshot,), daemon=True)
        thread.start()

    def _preflight_and_translate(self, snapshot: RunSnapshot):
        from contextlib import nullcontext
        server = getattr(self, 'local_server', None)
        local = snapshot.config['target'].mode == 'local'
        try:
            with server.lease('subtitle') if server and local else nullcontext():
                self._preflight_and_translate_owned(snapshot)
        except Exception as error:
            self._log('ERROR', str(error))
            self.winfo_toplevel().after(
                0, lambda: self._on_translation_aborted(snapshot.run_id))

    def _preflight_and_translate_owned(self, snapshot: RunSnapshot):
        """Preflight the LLM backend, then run the batch. Runs on the worker thread.

        The probe is here rather than in _start_translation because it is a
        network call: against a server that is down it costs about a second, and
        on the UI thread that reads as the window locking up on the click.
        """
        # Without this check, an unreachable server is discovered one batch at a
        # time: each batch pays the transport policy's bounded attempts with
        # backoff before failing, so a long SRT takes minutes to report what was
        # knowable before the first request. In remote mode the plan is a
        # configuration check that names the profile, never a llama-server
        # probe.
        config = snapshot.config
        plan = plan_for_target(config['target'], config['max_workers'])
        if not plan.reachable:
            message = plan.note or "no response"
            self._log("ERROR", message)
            self.winfo_toplevel().after(0, lambda: (
                messagebox.showerror("LLM not ready", message),
                self._on_translation_aborted(snapshot.run_id),
            ))
            return

        # Align client concurrency with the server's real slot count, as the
        # plan decided, and carry the discovered context capacity — applied to
        # a copy of the snapshot's config, so this run and only this run gets
        # them. Each worker holds one request open and llama-server runs at
        # most total_slots of them at once, so workers beyond that simply
        # queue: throughput equal to one worker, while the log claims
        # parallelism. The plan's note is the user-facing explanation, logged
        # once.
        run_config = dict(config)
        run_config['max_workers'] = plan.workers
        run_config['context_size'] = plan.info.context_size
        if plan.note:
            self._log("WARNING", plan.note)

        # The run owns this translator. Assigning it to self._translator is
        # display/config compatibility only: an active run is never replaced
        # (see refresh_model), and the run itself uses the local reference.
        translator = create_translator(run_config, local_factory=LocalLLMTranslator)
        self._translator = translator
        try:
            self._run_translation(translator, snapshot)
        finally:
            # Run-owned HTTP client, closed deterministically when the run
            # ends; injected shared clients are never closed this way.
            translator.close()

    def _on_translation_aborted(self, run_id: int):
        """Return the controls to idle after a run that never started.

        A stale abort callback (a newer run already started) must not flip a
        live run's buttons back on.
        """
        if run_id != self._run_seq:
            return
        self._translating = False
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._file_listbox.config(state="normal")
        self._progress_label.config(text="就緒")
        run_bus.clear(CHANNEL_TRANSLATE)

    def _stop_translation(self):
        self._stop_requested = True
        self._log("WARNING", "正在停止目前的翻譯工作…")

    def _run_translation(self, translator: LocalLLMTranslator,
                         snapshot: RunSnapshot):
        self._failed_files = 0
        total = len(snapshot.files)
        target_lang = snapshot.target_lang
        replace = snapshot.replace_original

        # File-level context read by _on_progress to compute overall percentage
        # (file index + within-file line fraction) and per-file ETA.
        self._total_files = total
        self._file_start_time = time.time()

        for i, filepath in enumerate(snapshot.files):
            if self._stop_requested:
                self._log("WARNING", "Translation stopped by user")
                break

            self._current_file_idx = i
            self._file_start_time = time.time()

            try:
                self._translate_file(translator, filepath, target_lang,
                                     replace_original=replace)
            except Exception as e:
                if self._stop_requested:
                    self._log("WARNING", "Translation stopped by user")
                    break
                self._failed_files += 1
                self._log("ERROR", f"Failed: {Path(filepath).name} - {e}")
                if isinstance(e, (FatalProviderError, ProviderUnavailableError)):
                    # Retrying the same provider failure for every remaining
                    # file only repeats the same wait/backoff. One clear abort
                    # is more useful than N identical failures.
                    self._log(
                        'ERROR',
                        f'Provider failure; {total - i - 1} remaining file(s) not started.')
                    break

            # Snap the bar to the whole-file boundary once the file finishes;
            # within-file advancement is driven by _on_progress at line level.
            pct = ((i + 1) / total) * 100
            self.winfo_toplevel().after(0, lambda p=pct: self._progress_var.set(p))

        self.winfo_toplevel().after(
            0, lambda: self._on_translation_done(snapshot.run_id))

    def _on_translation_done(self, run_id: int):
        if run_id != self._run_seq:
            # A newer run owns the UI; this callback belongs to a run that
            # already ended and must not flip live controls.
            return
        self._translating = False
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._file_listbox.config(state="normal")
        if self._stop_requested:
            outcome, message = "warn", "已停止"
            self._log("INFO", "翻譯已停止")
        elif self._failed_files:
            outcome = "error"
            message = f"完成，但有 {self._failed_files} 個檔案失敗"
            self._log("ERROR",
                      f"{self._failed_files} 個檔案失敗；詳見上方逐行錯誤。"
                      "失敗的檔案不會寫出任何輸出。")
        else:
            outcome, message = "ok", "全部完成"
            self._log("SUCCESS", "所有檔案翻譯完成！")
        self._progress_label.config(text=message)
        # The bar the operator is already watching reports the outcome, so a
        # finished run does not require reading the log to learn it failed.
        self._progress_bar.configure(
            style={"ok": "Ok.Horizontal.TProgressbar",
                   "warn": "Warn.Horizontal.TProgressbar",
                   "error": "Danger.Horizontal.TProgressbar"}[outcome])
        run_bus.end(CHANNEL_TRANSLATE, "字幕翻譯", outcome, message)

    # --- Helper methods ---

    def _translate_file(self, translator: LocalLLMTranslator,
                        input_path: str, target_lang: str,
                        output_path: Optional[str] = None,
                        replace_original: bool = False):
        """Translate a single SRT or TXT file and commit it atomically."""
        filepath = Path(input_path)
        ext = filepath.suffix.lower()

        if output_path is None:
            output_path = output_path_for(input_path, target_lang, replace_original)

        self._log("INFO", f"Translating: {filepath.name}")
        self._on_progress(filepath.name, 0, 1, "starting")

        def log_callback(level, message):
            self._log(level, message)

        # The commit boundary: a Stop landing between the last response and
        # the write suppresses publication instead of racing it.
        commit_gate = CommitGate(lambda: getattr(self, '_stop_requested', False))

        if isinstance(translator, OpenCodeFileTranslator):
            translated = translator.translate_file(
                filepath, target_lang,
                cancel_check=lambda: getattr(self, '_stop_requested', False),
                progress_callback=lambda c, t, status: self._on_progress(filepath.name, c, t, status),
                log_callback=log_callback,
            )
            if not commit_gate.commit(lambda: atomic_write_text(output_path, translated)):
                self._log('WARNING', f'Cancelled before commit: {filepath.name}')
                return
            self._on_progress(filepath.name, 1, 1, 'completed')
            self._log('SUCCESS', f'Saved: {output_path}')
            return

        if ext == '.srt':
            subtitles = parse_srt_from_file(str(filepath))
            total_lines = len(subtitles)
            if not subtitles:
                # A non-empty file that parses to zero cues is corrupt input;
                # publishing an empty SRT here would report success while
                # destroying the original under Replace original.
                raise RuntimeError(
                    'no valid subtitle cues found'
                    if filepath.stat().st_size > 0
                    else 'file is empty')
            self._log("INFO", f"Parsed {total_lines} subtitle lines, "
                              f"translating line by line...")

            def file_progress(current, total, status):
                self._on_progress(filepath.name, current, total, status)

            translated = translator.translate_srt(
                subtitles, target_lang,
                progress_callback=file_progress,
                log_callback=log_callback,
                cancel_callback=lambda: getattr(self, '_stop_requested', False),
            )
            if getattr(self, '_stop_requested', False):
                return
            srt_content = generate_srt_from_list(translated)
            if not commit_gate.commit(
                    lambda: atomic_write_text(output_path, srt_content)):
                self._log("WARNING", f"Cancelled before commit: {filepath.name}")
                return
        elif ext == '.txt':
            text = read_text_auto(filepath)
            self._log("INFO", f"Text file, {len(text)} chars")
            if translator.context_mode == 'story':
                self._log("INFO", "全文理解翻譯只適用於 SRT；TXT 使用標準翻譯")
            # TXT is one full-text request with its own budget and
            # completeness rules; it never routes through SRT recovery.
            translated = translator.translate_full_text(
                text, target_lang,
                cancel_check=lambda: getattr(self, '_stop_requested', False),
                log_callback=log_callback,
            )
            if not commit_gate.commit(
                    lambda: atomic_write_text(output_path, translated)):
                self._log("WARNING", f"Cancelled before commit: {filepath.name}")
                return
        else:
            raise RuntimeError(f'unsupported file type: {ext}')

        self._on_progress(filepath.name, 1, 1, "completed")
        self._log("SUCCESS", f"Saved: {output_path}")

    def _on_progress(self, file_name, current, total, status):
        """Handle progress updates from the translator.

        Advances the progress bar at line granularity: overall percentage is
        (completed files + current file's line fraction) / total files, so a
        single large SRT no longer freezes the bar. Also derives lines/s and an
        ETA for the current file from the wall-clock elapsed since it started.
        """
        if current < 0:
            label = f"{file_name} · {status}"
            run_bus.progress(CHANNEL_TRANSLATE, file_name, None, status)
            self.winfo_toplevel().after(
                0, lambda t=label: self._progress_label.config(text=t)
            )
            return
        total = max(1, total)
        is_analysis = status and any(
            marker in status for marker in ('讀取全文', '分析第', '整理背景')
        )
        # Analysis coverage is not translated-line progress. Keep the bar at
        # this file's boundary until the first translation batch completes.
        file_frac = 0 if is_analysis else min(current, total) / total

        file_idx = getattr(self, "_current_file_idx", 0)
        total_files = max(1, getattr(self, "_total_files", 1))
        overall_pct = ((file_idx + file_frac) / total_files) * 100

        elapsed = time.time() - getattr(self, "_file_start_time", time.time())
        detail = f"{status}" if status else ""
        if current > 0 and elapsed > 0 and not is_analysis:
            rate = current / elapsed
            remaining = (total - current) / rate if rate > 0 else 0
            eta = self._format_eta(remaining)
            detail = f"{rate:.1f} lines/s · ETA {eta}"

        label = f"{file_name} ({current}/{total})"
        if detail:
            label = f"{label} · {detail}"

        # The same numbers reach the persistent header, so the operator can
        # read progress from any surface instead of only this one.
        run_bus.progress(CHANNEL_TRANSLATE,
                         f"翻譯 {file_name} ({file_idx + 1}/{total_files})",
                         overall_pct, detail)

        self.winfo_toplevel().after(0, lambda p=overall_pct, t=label: (
            self._progress_var.set(p),
            self._progress_label.config(text=t),
        ))

    @staticmethod
    def _format_eta(seconds: float) -> str:
        """Format a seconds count as mm:ss (or h:mm:ss when over an hour)."""
        seconds = max(0, int(seconds))
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"
