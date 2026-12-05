"""
ServerTab - Server management UI for llama.cpp
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import gc
import os
import subprocess
import threading
import time
from pathlib import Path

import psutil

from config_helpers import set_config_values
from ui_helpers import CHANNEL_SERVER, LogMixin
from ui_kit import (
    ActionBar, Disclosure, FieldGrid, Readout, ScrollArea, Section, StatusLine,
    labelled_scale,
)
from ui_tokens import SPACE
from setup_wizard import SetupWizard


CONTEXT_SIZE_OPTIONS = (
    512, 1024, 2048, 4096, 8192, 16384,
    32768, 49152, 65536, 98304, 131072,
)


TRANSLATION_PRESET = {
    "context_size": 16384,
    "batch_size": 512,
    "parallel": 3,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}

# Chat mode serves an external tool over llama-server's OpenAI-compatible
# endpoint, so a conversation accumulates history across turns: more context
# than the per-batch translation path needs, but quantized KV keeps the VRAM
# cost of that history down. Two slots let a second client (or a retry) through
# without the deep-context cost of the long-context preset.
CHAT_PRESET = {
    "context_size": 32768,
    "batch_size": 512,
    "parallel": 2,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}

LONG_CONTEXT_PRESET = {
    "context_size": 131072,
    "batch_size": 512,
    "parallel": 1,
    "flash_attn": True,
    "cont_batching": True,
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
}


class ServerTab(LogMixin, ttk.Frame):
    log_channel = CHANNEL_SERVER

    def __init__(self, parent, server_controller, models_registry,
                 config_manager, base_dir, on_model_selected=None,
                 on_server_state_changed=None, on_model_dir_changed=None,
                 tool_manager=None):
        super().__init__(parent, style="Canvas.TFrame")
        self._server = server_controller
        self._models = models_registry
        self._config = config_manager
        self._base_dir = base_dir
        self._on_model_selected = on_model_selected
        self._on_server_state_changed = on_server_state_changed
        self._on_model_dir_changed = on_model_dir_changed
        self._tool_manager = tool_manager
        self._monitor_thread = None
        self._monitor_running = False
        self._monitor_generation = 0
        self._active_model_name = None

        self._create_ui()

    def _create_ui(self):
        """Grouped by how often the operator touches each control.

        Model and port change every session and stay open at the top.
        Performance parameters are set once per workload and live behind a
        disclosure, next to the presets that write them. DFlash is configured
        once, ever. Previously all fourteen fields sat in one open panel, which
        made the two that matter daily exactly as prominent as the ones that
        matter yearly.
        """
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        heading = ttk.Frame(self, style="Canvas.TFrame")
        heading.grid(row=0, column=0, sticky="ew",
                     padx=SPACE["page"], pady=(SPACE["section"], SPACE["loose"]))
        ttk.Label(heading, text="伺服器設定", style="Display.TLabel").pack(anchor="w")
        ttk.Label(heading,
                  text="啟動本機 llama-server，供字幕翻譯與漫畫翻譯使用。",
                  style="CanvasMuted.TLabel").pack(anchor="w",
                                                   pady=(SPACE["hair"], 0))
        ttk.Button(heading, text="設定精靈", style="Ghost.TButton",
                   command=self._open_setup_wizard).pack(anchor="e")

        body = ScrollArea(self)
        body.grid(row=1, column=0, sticky="nsew")
        content = body.body
        content.columnconfigure(0, weight=1)

        self._create_model_section(content, row=0)
        self._create_run_section(content, row=1)
        self._create_performance_section(content, row=2)
        self._create_dflash_section(content, row=3)

        self.refresh_model_list()

        last_model = self._config.get("ui.last_model", "")
        if last_model and last_model in self.model_combo['values']:
            self.model_var.set(last_model)
            self.on_model_select(None)

        self.model_combo.bind('<<ComboboxSelected>>', self.on_model_select)

    def _wrap(self, parent, row, last=False):
        """One padded host per section, so every section shares a page margin."""
        host = ttk.Frame(parent, style="Canvas.TFrame")
        host.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                  pady=(0, SPACE["page"] if last else SPACE["loose"]))
        host.columnconfigure(0, weight=1)
        return host

    def on_surface_shown(self):
        """Shell hook: a sibling surface may have added a model file."""
        self.refresh_model_list()

    # ---------------------------------------------------------------- model
    def _create_model_section(self, parent, row):
        section = Section(self._wrap(parent, row), "模型",
                          trailing=self._model_actions)
        section.grid(row=0, column=0, sticky="ew")

        grid = FieldGrid(section.body, label_width=10)
        grid.grid(row=0, column=0, sticky="ew")

        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(
            grid.add("選擇模型"), textvariable=self.model_var, state="readonly")
        self.model_combo.pack(fill="x")

        self.model_info_label = ttk.Label(section.body, text="",
                                          style="MonoMuted.TLabel")
        self.model_info_label.grid(row=1, column=0, sticky="w")

        model_dir_cell = grid.add("模型目錄", hint="可放在其他硬碟；重新掃描後套用。")
        self.model_dir_var = tk.StringVar(
            value=self._config.get("paths.model_dir", "") or str(self._base_dir))
        ttk.Entry(model_dir_cell, textvariable=self.model_dir_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(model_dir_cell, text="瀏覽…", style="Ghost.TButton",
                   command=self._browse_model_dir).pack(
            side="left", padx=(SPACE["snug"], 0))

        server_cell = grid.add("llama-server", hint="可留空使用 PATH；啟動前會檢查完整路徑。")
        configured_server = self._config.get("paths.server_exe", "")
        if not configured_server:
            configured_server = str(getattr(self._server, "executable", ""))
        self.server_exe_var = tk.StringVar(value=configured_server)
        ttk.Entry(server_cell, textvariable=self.server_exe_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(server_cell, text="瀏覽…", style="Ghost.TButton",
                   command=self._browse_server_exe).pack(
            side="left", padx=(SPACE["snug"], 0))
        ttk.Button(server_cell, text="檢查", style="Ghost.TButton",
                   command=self._check_server_exe).pack(side="left")
        self.server_exe_status = ttk.Label(section.body, text="",
                                           style="Micro.TLabel")
        self.server_exe_status.grid(row=4, column=0, sticky="w")
        self._refresh_server_exe_status()

    def _model_actions(self, host):
        actions = ttk.Frame(host, style="Surface.TFrame")
        ttk.Button(actions, text="重新掃描", style="Ghost.TButton",
                   command=self._on_scan_models).pack(
            side=tk.LEFT, padx=(0, SPACE["tight"]))
        ttk.Button(actions, text="加入模型…", style="Ghost.TButton",
                   command=self.add_model).pack(side=tk.LEFT)
        return actions

    # ------------------------------------------------------------------ run
    def _create_run_section(self, parent, row):
        section = Section(self._wrap(parent, row), "執行")
        section.grid(row=0, column=0, sticky="ew")

        grid = FieldGrid(section.body, label_width=10)
        grid.grid(row=0, column=0, sticky="ew")
        self.port_var = tk.IntVar(value=self._config.get("server.port", 8080))
        ttk.Entry(grid.add("連接埠"), textvariable=self.port_var, width=10,
                  style="Mono.TEntry").pack(anchor="w")

        self.status_label = StatusLine(section.body, text="未運行", state="idle",
                                       mono=True)
        self.status_label.grid(row=1, column=0, sticky="w",
                               pady=(0, SPACE["base"]))

        bar = ActionBar(section.body)
        bar.grid(row=2, column=0, sticky="ew")
        self.release_button = bar.secondary("釋放記憶體", self.release_memory)
        self.start_button = bar.primary("啟動伺服器", self.start_server)
        self.stop_button = bar.danger("停止", self.stop_server)
        self.stop_button.config(state="disabled")

        # Live resource readouts, one value per cell. The old version packed
        # RAM, GPU, CPU, process memory and thread count into a single
        # pipe-delimited string — unreadable at a glance, and a glance is the
        # only way this line is ever read.
        meters = ttk.Frame(section.body, style="Surface.TFrame")
        meters.grid(row=3, column=0, sticky="ew", pady=(SPACE["loose"], 0))
        self._meters = {}
        for index, (key, label) in enumerate(
                (("ram", "系統 RAM"), ("gpu", "GPU"),
                 ("cpu", "伺服器 CPU"), ("proc", "伺服器記憶體"))):
            readout = Readout(meters, label)
            readout.grid(row=0, column=index, sticky="w",
                         padx=(0, SPACE["section"]))
            self._meters[key] = readout

    # ---------------------------------------------------------- performance
    def _create_performance_section(self, parent, row):
        disclosure = Disclosure(self._wrap(parent, row), "效能參數")
        disclosure.grid(row=0, column=0, sticky="ew")

        presets = ttk.Frame(disclosure.body, style="Surface.TFrame")
        presets.grid(row=0, column=0, sticky="ew", pady=(0, SPACE["snug"]))
        ttk.Label(presets, text="用途預設", style="Field.TLabel").pack(
            side=tk.LEFT, padx=(0, SPACE["base"]))
        for text, command in (("翻譯", self._apply_translation_preset),
                              ("對話", self._apply_chat_preset),
                              ("128K 長上下文", self._apply_long_context_preset)):
            ttk.Button(presets, text=text, command=command).pack(
                side=tk.LEFT, padx=(0, SPACE["snug"]))
        ttk.Label(disclosure.body,
                  text="翻譯 16K/3 slots · 對話 32K/2 slots · 長上下文 128K/1 slot。"
                       "套用預設時也會同步「字幕翻譯」的並發數。",
                  style="Micro.TLabel", wraplength=560, justify="left").grid(
            row=1, column=0, sticky="w", pady=(0, SPACE["roomy"]))

        grid = FieldGrid(disclosure.body, columns=2, label_width=12)
        grid.grid(row=2, column=0, sticky="ew")

        self.gpu_layers_var = tk.IntVar(
            value=self._config.get("server.gpu_layers", 99))
        gpu_holder, self.gpu_layers_label = labelled_scale(
            grid.add("GPU 層數"), self.gpu_layers_var, 0, 99)
        gpu_holder.pack(anchor="w")

        self.context_var = tk.IntVar(
            value=self._config.get("server.context_size", 16384))
        ttk.Combobox(grid.add("上下文大小", column=1),
                     textvariable=self.context_var,
                     values=CONTEXT_SIZE_OPTIONS, width=10,
                     state="readonly").pack(anchor="w")

        self.batch_var = tk.IntVar(
            value=self._config.get("server.batch_size", 512))
        ttk.Entry(grid.add("批次大小"), textvariable=self.batch_var, width=10,
                  style="Mono.TEntry").pack(anchor="w")

        self.parallel_var = tk.IntVar(
            value=self._config.get("server.parallel", 3))
        ttk.Spinbox(grid.add("並發槽 (-np)", column=1,
                             hint="同時可處理的請求數。字幕翻譯的並發數會被它限制。"),
                    from_=1, to=16, textvariable=self.parallel_var,
                    width=8).pack(anchor="w")

        self.cache_type_k_var = tk.StringVar(
            value=self._config.get("server.cache_type_k", "q8_0"))
        ttk.Combobox(grid.add("KV 快取 K"), textvariable=self.cache_type_k_var,
                     values=["f16", "q8_0", "q4_0"], width=8,
                     state="readonly").pack(anchor="w")

        self.cache_type_v_var = tk.StringVar(
            value=self._config.get("server.cache_type_v", "q8_0"))
        ttk.Combobox(grid.add("KV 快取 V", column=1),
                     textvariable=self.cache_type_v_var,
                     values=["f16", "q8_0", "q4_0"], width=8,
                     state="readonly").pack(anchor="w")

        self.flash_attn_var = tk.BooleanVar(
            value=self._config.get("server.flash_attn", True))
        ttk.Checkbutton(disclosure.body, text="FlashAttention",
                        variable=self.flash_attn_var).grid(
            row=3, column=0, sticky="w", pady=(SPACE["snug"], 0))

    # --------------------------------------------------------------- dflash
    def _create_dflash_section(self, parent, row):
        disclosure = Disclosure(self._wrap(parent, row, last=True),
                                "DFlash 推測解碼")
        disclosure.grid(row=0, column=0, sticky="ew")

        self.dflash_enabled_var = tk.BooleanVar(
            value=self._config.get("server.dflash_enabled", False))
        ttk.Checkbutton(disclosure.body, text="啟用 DFlash",
                        variable=self.dflash_enabled_var).grid(
            row=0, column=0, sticky="w")
        ttk.Label(disclosure.body, text="啟用後會強制開啟 --flash-attn。",
                  style="Micro.TLabel").grid(row=1, column=0, sticky="w",
                                             pady=(0, SPACE["roomy"]))

        grid = FieldGrid(disclosure.body, label_width=14)
        grid.grid(row=2, column=0, sticky="ew")

        draft_cell = grid.add("Draft GGUF")
        self.dflash_model_path_var = tk.StringVar(
            value=self._initial_auxiliary_path(
                "server.dflash_model_path", "dflash-kquant.gguf"))
        ttk.Entry(draft_cell, textvariable=self.dflash_model_path_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(draft_cell, text="瀏覽…", style="Ghost.TButton",
                   command=lambda: self._browse_auxiliary_model(
                       self.dflash_model_path_var, "選擇 DFlash draft 模型")).pack(
            side="left", padx=(SPACE["snug"], 0))

        self.dflash_n_max_var = tk.IntVar(
            value=self._config.get("server.dflash_n_max", 6))
        ttk.Spinbox(grid.add("N max"), from_=1, to=15,
                    textvariable=self.dflash_n_max_var, width=6).pack(anchor="w")

        mmproj_cell = grid.add("mmproj GGUF")
        self.mmproj_path_var = tk.StringVar(
            value=self._initial_auxiliary_path(
                "server.mmproj_path", "mmproj-kquant.gguf"))
        ttk.Entry(mmproj_cell, textvariable=self.mmproj_path_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(mmproj_cell, text="瀏覽…", style="Ghost.TButton",
                   command=lambda: self._browse_auxiliary_model(
                       self.mmproj_path_var, "選擇 multimodal projector")).pack(
            side="left", padx=(SPACE["snug"], 0))

    def log(self, level, message):
        self._log(level, message)

    def _initial_auxiliary_path(self, config_key, suggested_filename):
        configured = self._config.get(config_key, "")
        if configured:
            return configured
        suggested = Path(self._base_dir) / suggested_filename
        return str(suggested) if suggested.is_file() else ""

    def _browse_auxiliary_model(self, path_var, title):
        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[("GGUF Files", "*.gguf"), ("All Files", "*.*")],
            initialdir=str(self._base_dir),
        )
        if file_path:
            path_var.set(file_path)

    def _open_setup_wizard(self):
        if self._tool_manager is None:
            messagebox.showwarning("設定精靈", "工具管理器尚未就緒。")
            return
        root = self.winfo_toplevel()
        app = getattr(root, "_app", None)
        wizard = SetupWizard(
            root, self._config, self._tool_manager,
            on_complete=getattr(app, "_apply_setup_wizard", None),
        )
        wizard.grab_set()

    def _browse_model_dir(self):
        path = filedialog.askdirectory(
            title="選擇 GGUF 模型目錄",
            initialdir=self.model_dir_var.get() or str(self._base_dir))
        if path:
            self.model_dir_var.set(path)
            self._apply_model_dir()

    def _apply_model_dir(self):
        value = getattr(self, "model_dir_var", None)
        if value is None:
            return
        path = value.get().strip()
        if not path:
            return
        model_dir = Path(path).expanduser()
        self._config.set("paths.model_dir", str(model_dir))
        self._models.scan_dir = model_dir
        self._base_dir = model_dir
        callback = getattr(self, "_on_model_dir_changed", None)
        if callback:
            callback(model_dir)

    def _browse_server_exe(self):
        filetypes = (
            [("Executable", "*.exe"), ("All files", "*.*")]
            if os.name == "nt"
            else [("Executable", "*"), ("All files", "*.*")]
        )
        path = filedialog.askopenfilename(
            title="選擇 llama-server 執行檔", filetypes=filetypes)
        if path:
            self.server_exe_var.set(path)
            self._apply_server_exe()

    def _apply_server_exe(self):
        value = getattr(self, "server_exe_var", None)
        if value is None:
            return
        path = value.get().strip()
        if not path:
            return
        self._config.set("paths.server_exe", path)
        if self._tool_manager:
            self._tool_manager.set_path("llama-server", path)
        setter = getattr(self._server, "set_executable", None)
        if setter:
            try:
                setter(Path(path).expanduser())
            except RuntimeError as error:
                self.log("WARNING", str(error))
        self._refresh_server_exe_status()

    def _check_server_exe(self):
        self._apply_server_exe()
        path = self.server_exe_var.get().strip()
        self.server_exe_status.config(text="檢查中…")

        def work():
            if self._tool_manager:
                status = self._tool_manager.check(
                    "llama-server", path, probe=True)
                available, message = status.available, status.message
            else:
                candidate = Path(path)
                available = candidate.is_file() or (
                    candidate.parent == Path("."))
                message = "可用" if available else f"檔案不存在：{candidate}"
            try:
                self.winfo_toplevel().after(
                    0, lambda: self._finish_server_exe_check(available, message))
            except tk.TclError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _finish_server_exe_check(self, available, message):
        self.server_exe_status.config(text=message)
        (messagebox.showinfo if available else messagebox.showwarning)(
            "工具檢查", message)

    def _refresh_server_exe_status(self):
        if not hasattr(self, "server_exe_status"):
            return
        if self._tool_manager:
            status = self._tool_manager.check(
                "llama-server", self.server_exe_var.get().strip())
            self.server_exe_status.config(text=status.message)

    # --------------------------------------------------------- Model management
    def refresh_model_list(self):
        model_list = self._models.list_models()
        model_names = [m.get("name", "Unknown") for m in model_list]
        self.model_combo['values'] = model_names

        if model_names and not self.model_var.get():
            self.model_combo.current(0)
            self.on_model_select(None)

    def on_model_select(self, event):
        model_name = self.model_var.get()
        if model_name:
            self._config.set("ui.last_model", model_name)
            if self._on_model_selected:
                self._on_model_selected(model_name)

        for model in self._models.list_models():
            if model.get("name") == model_name:
                info = f"\u5927\u5C0F: {model.get('size', 'N/A')} | \u683C\u5F0F: {model.get('format', 'N/A')}"
                self.model_info_label.config(text=info)
                return
        self.model_info_label.config(text="")

    def add_model(self):
        self._apply_model_dir()
        file_path = filedialog.askopenfilename(
            title="\u9078\u64C7\u6A21\u578B\u6587\u4EF6",
            filetypes=[("GGUF Files", "*.gguf"), ("All Files", "*.*")],
            initialdir=str(self._base_dir))
        if file_path:
            model_info = self._models.add_model(file_path)
            self.refresh_model_list()
            self.log("SUCCESS", f"\u5DF2\u6DFB\u52A0\u6A21\u578B: {model_info['name']}")

    def _on_scan_models(self):
        """Callback for the scan button - delegates to the scan_models method
        on the parent LlamaManager via winfo_toplevel()."""
        # The parent manager's scan_models will call refresh_model_list on this tab
        self._apply_model_dir()
        root = self.winfo_toplevel()
        if hasattr(root, '_app') and hasattr(root._app, 'scan_models'):
            root._app.scan_models()

    # -------------------------------------------------------- Server presets
    def _apply_translation_preset(self):
        self._apply_server_preset("翻譯模式", TRANSLATION_PRESET)

    def _apply_chat_preset(self):
        self._apply_server_preset("對話模式", CHAT_PRESET)

    def _apply_long_context_preset(self):
        self._apply_server_preset("長上下文模式", LONG_CONTEXT_PRESET)

    def _apply_server_preset(self, name, values):
        """Apply a server-use preset to the visible fields and config.

        Values are persisted immediately so other launch paths observe the same
        settings. The user can still fine-tune any field before starting.
        """
        self.context_var.set(values["context_size"])
        self.batch_var.set(values["batch_size"])
        self.parallel_var.set(values["parallel"])
        self.flash_attn_var.set(values["flash_attn"])
        self.cache_type_k_var.set(values["cache_type_k"])
        self.cache_type_v_var.set(values["cache_type_v"])

        updates = {f"server.{key}": value for key, value in values.items()}
        # Bind the translation worker count to the slot count this preset asks
        # for. The two settings live in different tabs and used to drift: the
        # default of 3 workers against a 1-slot server queues two of every three
        # requests, which reads as parallel in the log and is serial in fact.
        # A preset is a statement about how the server will be run, so it is the
        # right place to bring the client's side of that pairing along.
        updates["ui.max_workers"] = values["parallel"]
        set_config_values(self._config, updates)

        self.log(
            "INFO",
            f"已套用{name}: ctx={values['context_size']}, "
            f"slots={values['parallel']}, "
            f"KV={values['cache_type_k']}/{values['cache_type_v']}, "
            f"翻譯 workers={values['parallel']}"
        )

    # -------------------------------------------------------- Server control
    def start_server(self):
        self._apply_model_dir()
        self._apply_server_exe()
        if not self.model_var.get():
            messagebox.showerror("\u932F\u8AA4", "\u8ACB\u5148\u9078\u64C7\u4E00\u500B\u6A21\u578B\uFF01")
            return

        model_name = self.model_var.get()
        if self._server.running and self._active_model_name == model_name:
            messagebox.showwarning("\u8B66\u544A", "\u6B64\u6A21\u578B\u5DF2\u5728\u904B\u884C\u4E2D\uFF01")
            return
        # Numeric vars (spinboxes are editable) raise TclError when cleared or
        # given non-numeric text; catch once here instead of crashing the
        # Tk callback with no feedback.
        try:
            set_config_values(self._config, {
                "server.port": self.port_var.get(),
                "server.gpu_layers": self.gpu_layers_var.get(),
                "server.context_size": self.context_var.get(),
                "server.batch_size": self.batch_var.get(),
                "server.parallel": self.parallel_var.get(),
                "server.flash_attn": self.flash_attn_var.get(),
                "server.cache_type_k": self.cache_type_k_var.get(),
                "server.cache_type_v": self.cache_type_v_var.get(),
                "server.dflash_enabled": self.dflash_enabled_var.get(),
                "server.dflash_model_path": self.dflash_model_path_var.get(),
                "server.dflash_n_max": self.dflash_n_max_var.get(),
                "server.mmproj_path": self.mmproj_path_var.get(),
            })
        except tk.TclError as e:
            messagebox.showerror("錯誤", f"參數輸入無效，請檢查數字欄位：{e}")
            return

        self.log("INFO", f"\u555F\u52D5\u670D\u52A1\u5668: {model_name}")
        if self._do_start_server(model_name, self.port_var.get()):
            self.log("SUCCESS", f"\u670D\u52A1\u5668\u5DF2\u555F\u52D5\u5728 http://localhost:{self.port_var.get()}")
        else:
            self.log("ERROR", "\u555F\u52D5\u5931\u6557")

    def stop_server(self):
        if getattr(self, '_stop_in_progress', False):
            return
        if not self._server.running:
            self._do_stop_server()
            return
        # Process termination waits for the OS; keep it off the UI thread.
        self._stop_in_progress = True
        self.stop_button.config(state="disabled")
        self.status_label.set("busy", "正在停止…")

        def work():
            ok = self._do_stop_server()
            try:
                self.winfo_toplevel().after(
                    0, lambda: self._finish_stop_server(ok))
            except tk.TclError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _finish_stop_server(self, ok):
        self._stop_in_progress = False
        if ok:
            self.log("SUCCESS", "\u670D\u52A1\u5668\u5DF2\u505C\u6B62")
        else:
            self.stop_button.config(state="normal")
            self.status_label.set("warn", "停止失敗")

    def _do_start_server(self, model_name, port):
        model_path = self._models.get_model_path(model_name)
        if not model_path or not Path(model_path).exists():
            messagebox.showerror("Error", f"Model not found: {model_path}")
            return False

        # P2-2: switching model is one action. Validate the new model first,
        # then stop the old server and release Python-side references before
        # launching it. ServerController.stop() waits for process termination,
        # so model VRAM is released before the next process starts loading.
        if self._server.running:
            previous = self._active_model_name or "目前模型"
            self.log("INFO", f"切換模型: {previous} -> {model_name}")
            if not self._do_stop_server():
                self.log("ERROR", "無法停止舊 server，已取消模型切換")
                return False
            gc.collect()
            self.log("SUCCESS", "舊 server 已停止並釋放記憶體")

        gpu = self._config.get("server.gpu_layers", 99)
        ctx = self._config.get("server.context_size", 16384)
        bsz = self._config.get("server.batch_size", 512)
        parallel = self._config.get("server.parallel", 3)
        flash_attn = self._config.get("server.flash_attn", True)
        cont_batching = self._config.get("server.cont_batching", True)
        cache_type_k = self._config.get("server.cache_type_k", "q8_0")
        cache_type_v = self._config.get("server.cache_type_v", "q8_0")
        dflash_enabled = self._config.get("server.dflash_enabled", False)
        dflash_model_path = self._config.get("server.dflash_model_path", "")
        dflash_n_max = self._config.get("server.dflash_n_max", 6)
        dflash_gpu_layers = self._config.get(
            "server.dflash_gpu_layers", "all"
        )
        dflash_device = self._config.get("server.dflash_device", "Vulkan0")
        mmproj_path = self._config.get("server.mmproj_path", "")
        # ServerController forces --flash-attn on for DFlash; surface that so
        # the checkbox being unchecked doesn't read as the server's behavior.
        if dflash_enabled and not flash_attn:
            self.log("WARNING", "DFlash 需要 flash-attn，已自動啟用 --flash-attn on")

        try:
            self._server.start(
                model_path=model_path, port=port,
                host=self._config.get("server.host", "127.0.0.1"),
                gpu_layers=gpu, context_size=ctx, batch_size=bsz,
                parallel=parallel, flash_attn=flash_attn,
                cont_batching=cont_batching,
                cache_type_k=cache_type_k, cache_type_v=cache_type_v,
                dflash_enabled=dflash_enabled,
                dflash_model_path=dflash_model_path,
                dflash_n_max=dflash_n_max,
                dflash_gpu_layers=dflash_gpu_layers,
                dflash_device=dflash_device,
                mmproj_path=mmproj_path,
            )
            # Keep the start button available while running so selecting another
            # model + pressing it performs the automatic switch above.
            self.start_button.config(state="normal", text="切換模型")
            self.stop_button.config(state="normal")
            self.status_label.set("ok", f"執行中  :{port}  {model_name}")
            self.start_resource_monitor()
            self._active_model_name = model_name
            self._config.set("ui.last_model", model_name)
            self.model_var.set(model_name)
            self.port_var.set(port)

            # Notify parent about state change
            if self._on_server_state_changed:
                self._on_server_state_changed(True, model_name, port)

            return True
        except Exception as e:
            messagebox.showerror("Error", f"Start failed:\n{e}")
            return False

    def _reset_server_ui(self):
        """Return controls and header to the stopped state."""
        self._active_model_name = None
        self.start_button.config(state="normal", text="啟動伺服器")
        self.stop_button.config(state="disabled")
        self.status_label.set("idle", "未運行")
        self.stop_resource_monitor()
        if self._on_server_state_changed:
            self._on_server_state_changed(False, None, None)

    def _do_stop_server(self):
        if not self._server.running:
            # The process may have exited on its own; reset the stale UI even
            # though there is nothing left to terminate.
            self._reset_server_ui()
            return True
        try:
            self._server.stop()
        except Exception as e:
            messagebox.showerror("Error", f"Stop failed: {e}")
            return False

        self._reset_server_ui()
        return True

    def _on_server_exited(self):
        """The monitor detected a server process that died without a command."""
        if self._active_model_name is None:
            return
        self.log("ERROR", "llama-server 已意外結束；已重設伺服器狀態。")
        self._reset_server_ui()

    def release_memory(self):
        try:
            self.log("INFO", "\u6B63\u5728\u91CB\u653E\u7CFB\u7D71\u5167\u5B58...")
            gc.collect()

            killed_count = 0
            # Only stop the process owned by this controller.  The previous
            # name-based sweep could terminate another user's llama/Whisper
            # job, especially on shared Linux hosts.
            if self._server.running:
                if self._do_stop_server():
                    killed_count = 1
                    self.log("INFO", "已停止本程式管理的 llama-server")

            # EmptyStandbyList is a Windows-only optional utility.  Running it
            # unconditionally made the memory button noisy on macOS/Linux.
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["EmptyStandbyList.exe", "standbylist"],
                        capture_output=True, timeout=5)
                    self.log("SUCCESS", "\u5DF2\u6E05\u7406\u7CFB\u7D71\u5F85\u6A5F\u5217表")
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    pass

            ram = psutil.virtual_memory()
            ram_available_gb = ram.available / (1024**3)
            ram_total_gb = ram.total / (1024**3)

            if killed_count > 0:
                self.log("SUCCESS", f"\u5167\u5B58\u91CB\u653E\u5B8C\u6210\uFF01\u7D42\u6B62\u4E86 {killed_count} \u500B\u9032\u7A0B")
                self.log("INFO", f"\u53EF\u7528 RAM: {ram_available_gb:.1f}GB / {ram_total_gb:.1f}GB")
            else:
                self.log("INFO", "\u6C92\u6709\u767C\u73FE\u9700\u8981\u6E05\u7406\u7684\u9032\u7A0B")
                self.log("INFO", f"\u7576\u524D\u53EF\u7528 RAM: {ram_available_gb:.1f}GB / {ram_total_gb:.1f}GB")
        except Exception as e:
            self.log("ERROR", f"\u91CB\u653E\u5167\u5B58\u5931\u6557: {str(e)}")
            messagebox.showerror("\u932F\u8AA4", f"\u91CB\u653E\u5167\u5B58\u5931\u6557:\n{str(e)}")

    # -------------------------------------------------------- Server log
    def _on_server_log(self, line: str):
        self.log("INFO", line)

    # -------------------------------------------------------- Resource monitor
    def start_resource_monitor(self):
        # A model switch stops and restarts monitoring immediately. Generation
        # tokens make the previous thread exit even if _monitor_running becomes
        # True again before its sleep finishes.
        self._monitor_generation += 1
        generation = self._monitor_generation
        self._monitor_running = True
        self._monitor_thread = threading.Thread(
            target=self.monitor_resources, args=(generation,), daemon=True
        )
        self._monitor_thread.start()

    def stop_resource_monitor(self):
        self._monitor_running = False
        self._monitor_generation += 1

    def monitor_resources(self, generation=None):
        """Sample host and server-process resources every two seconds.

        Publishes into the four Readout cells rather than one concatenated
        string, so each number keeps a fixed position and a stable width and
        can be read without parsing a sentence.
        """
        if generation is None:
            generation = self._monitor_generation
        while (self._monitor_running
               and generation == self._monitor_generation):
            if self._active_model_name and not self._server.running:
                # The process died outside _do_stop_server(). Let the UI
                # thread reset the header and controls.
                self.winfo_toplevel().after(0, self._on_server_exited)
                return
            try:
                ram = psutil.virtual_memory()
                values = {
                    "ram": f"{ram.used / (1024 ** 3):.1f} / "
                           f"{ram.total / (1024 ** 3):.0f} GB",
                    "gpu": "未使用",
                    "cpu": "—",
                    "proc": "—",
                }

                if self._server.running and self._server._process:
                    try:
                        proc = psutil.Process(self._server._process.pid)
                        cpu_percent = proc.cpu_percent(interval=0.1)
                        proc_mem_mb = proc.memory_info().rss / (1024 ** 2)
                        try:
                            threads = proc.num_threads()
                        except Exception:
                            threads = 0
                        values["gpu"] = "已載入"
                        values["cpu"] = f"{cpu_percent:.0f}%"
                        values["proc"] = (f"{proc_mem_mb:.0f} MB"
                                          + (f" · {threads}t" if threads else ""))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                self.winfo_toplevel().after(
                    0, lambda snapshot=values: self._render_meters(snapshot))
            except Exception as error:
                self.log("WARNING", f"資源監控讀取失敗：{error}")

            time.sleep(2)

    def _render_meters(self, values):
        """Apply one monitor sample to the readouts (Tk thread only)."""
        for key, value in values.items():
            meter = self._meters.get(key)
            if meter is not None:
                meter.set(value)
