"""Choose a translation backend, then run transcription and translation."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from pipeline_card import PipelineCard
from llm_target import (
    MODE_LOCAL, MODE_REMOTE, MODE_OPENCODE, current_mode, set_mode,
    active_profile, list_profiles, set_active_profile, opencode_target,
)
from whisper_transcription import WhisperTranscriber
from ui_kit import Section, StatusLine
from ui_tokens import SPACE


class WorkbenchSurface(ttk.Frame):
    """Peer translation backends plus the transcribe-then-translate pipeline."""

    def __init__(self, parent, config_manager, get_server_running,
                 get_port, get_current_model, get_whisper_models,
                 on_start_server: Callable[[], None],
                 on_stop_server: Callable[[], None],
                 on_goto_server: Callable[[], None],
                 on_log, on_debug_log=None,
                 transcriber: WhisperTranscriber | None = None):
        super().__init__(parent, style="Canvas.TFrame")
        self._config = config_manager
        self._get_server_running = get_server_running
        self._get_port = get_port
        self._get_current_model = get_current_model
        self._on_start_server = on_start_server
        self._on_stop_server = on_stop_server
        self._on_goto_server = on_goto_server

        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        heading = ttk.Frame(self, style="Canvas.TFrame")
        heading.grid(row=0, column=0, sticky="ew",
                     padx=SPACE["page"], pady=(SPACE["section"], SPACE["loose"]))
        ttk.Label(heading, text="工作台", style="Display.TLabel").pack(anchor="w")
        ttk.Label(heading,
                  text="把日文影音轉成繁體中文字幕：轉錄與翻譯一次完成。",
                  style="CanvasMuted.TLabel").pack(anchor="w",
                                                   pady=(SPACE["hair"], 0))

        self._create_backend_cards()
        self._create_pipeline(config_manager, get_whisper_models,
                              on_log, on_debug_log, transcriber)
        self._refresh_backends()

    # ------------------------------------------------------- translation backends
    def _create_backend_cards(self):
        host = ttk.Frame(self, style="Canvas.TFrame")
        host.grid(row=1, column=0, sticky="ew", padx=SPACE["page"],
                  pady=(0, SPACE["loose"]))
        self._backend_var = tk.StringVar(value=current_mode(self._config))
        self._backend_choices = {}
        self._backend_cards = {}
        labels = ((MODE_LOCAL, "模型伺服器", "使用 llama-server"),
                  (MODE_OPENCODE, "OpenCode CLI", "使用 OpenCode 翻譯"),
                  (MODE_REMOTE, "遠端 API", "使用遠端 API"))
        for column, (mode, title, choice) in enumerate(labels):
            host.columnconfigure(column, weight=1, uniform="backend")
            card = Section(host, title)
            card.grid(row=0, column=column, sticky="nsew",
                      padx=(0 if column == 0 else SPACE["base"], 0))
            card.body.columnconfigure(0, weight=1)
            self._backend_cards[mode] = card
            radio = ttk.Radiobutton(card.body, text=choice, value=mode,
                                    variable=self._backend_var,
                                    command=self._on_backend_changed)
            radio.grid(row=0, column=0, sticky="w")
            self._backend_choices[mode] = radio

        local = self._backend_cards[MODE_LOCAL].body
        ttk.Label(local, text="本機模型負責翻譯，需要啟動 llama-server。",
                  wraplength=220, style="Micro.TLabel", justify="left").grid(
            row=1, column=0, sticky="w", pady=SPACE["snug"])
        self._server_status = StatusLine(local, text="未啟動", state="idle")
        self._server_status.grid(row=2, column=0, sticky="w")
        buttons = ttk.Frame(local, style="Surface.TFrame")
        buttons.grid(row=3, column=0, sticky="w", pady=(SPACE["base"], 0))
        self._start_button = ttk.Button(buttons, text="啟動", width=4, style="Accent.TButton",
                                        command=self._on_start_server)
        self._start_button.pack(side="left")
        self._stop_button = ttk.Button(buttons, text="停止", width=4, style="Danger.TButton",
                                       command=self._on_stop_server)
        self._stop_button.pack(side="left", padx=SPACE["snug"])
        ttk.Button(buttons, text="設定…", width=4, command=self._on_goto_server).pack(side="left")

        cli = self._backend_cards[MODE_OPENCODE].body
        ttk.Label(cli, text="Whisper 轉錄 → OpenCode 翻譯；無需啟動 llama-server。",
                  wraplength=220, style="Micro.TLabel", justify="left").grid(
            row=1, column=0, sticky="w", pady=SPACE["snug"])
        self._opencode_model_label = ttk.Label(cli, text="", wraplength=220,
                                               justify="left", style="MonoMuted.TLabel")
        self._opencode_model_label.grid(row=2, column=0, sticky="w")
        self._opencode_button = ttk.Button(cli, text="OpenCode 設定…",
                                           command=self._open_opencode_settings)
        self._opencode_button.grid(row=3, column=0, sticky="w", pady=(SPACE["base"], 0))

        remote = self._backend_cards[MODE_REMOTE].body
        ttk.Label(remote, text="使用已設定的 API 模型翻譯，無需啟動 llama-server。",
                  wraplength=220, style="Micro.TLabel", justify="left").grid(
            row=1, column=0, sticky="w", pady=SPACE["snug"])
        self._remote_profile_var = tk.StringVar()
        self._remote_profile_combo = ttk.Combobox(remote, width=18, state="readonly",
                                                  textvariable=self._remote_profile_var)
        self._remote_profile_combo.grid(row=2, column=0, sticky="ew")
        self._remote_profile_combo.bind('<<ComboboxSelected>>', self._on_remote_profile_changed)
        ttk.Button(remote, text="API 設定…", command=self._open_remote_settings).grid(
            row=3, column=0, sticky="w", pady=(SPACE["base"], 0))

    def _on_backend_changed(self):
        set_mode(self._config, self._backend_var.get())
        self._refresh_backends()

    def _refresh_backends(self):
        self._backend_var.set(current_mode(self._config))
        target = opencode_target(self._config)
        self._opencode_model_label.config(text=target.model or "尚未設定 OpenCode 模型")
        profiles = list_profiles(self._config)
        self._remote_profile_combo['values'] = [p.get('name', '') for p in profiles]
        active = active_profile(self._config)
        if active is None and profiles:
            set_active_profile(self._config, profiles[0].get('id', ''))
            active = profiles[0]
        self._remote_profile_var.set(active.get('name', '') if active else '')
        self._remote_profile_combo.config(state='readonly' if profiles else 'disabled')
        running = self._get_server_running()
        port = self._get_port() if running and current_mode(self._config) == MODE_LOCAL else None
        self.set_server_state(running, port=port)
        if hasattr(self, 'pipeline_card'):
            self.pipeline_card._refresh_llm_label()

    def _open_opencode_settings(self):
        from opencode_settings_dialog import OpenCodeSettingsDialog
        OpenCodeSettingsDialog(self, self._config, self._refresh_backends)

    def _open_remote_settings(self):
        from llm_settings_dialog import LLMSettingsDialog
        LLMSettingsDialog(self, self._config, on_change=self._refresh_backends)

    def _on_remote_profile_changed(self, event=None):
        name = self._remote_profile_var.get()
        for profile in list_profiles(self._config):
            if profile.get('name') == name:
                set_active_profile(self._config, profile['id'])
                break
        self._refresh_backends()

    # ----------------------------------------------------------- pipeline
    def _create_pipeline(self, config_manager, get_whisper_models,
                         on_log, on_debug_log, transcriber):
        section = Section(
            self, "語音轉錄 → 翻譯",
            "影音檔會先轉錄成字幕再翻譯；已有的 SRT／TXT 會直接翻譯。")
        section.grid(row=2, column=0, sticky="nsew", padx=SPACE["page"],
                     pady=(0, SPACE["page"]))

        self.pipeline_card = PipelineCard(
            section.body,
            config_manager=config_manager,
            get_server_running=self._get_server_running,
            get_port=self._get_port,
            get_current_model=self._get_current_model,
            get_whisper_models=get_whisper_models,
            on_log=on_log,
            on_debug_log=on_debug_log,
            transcriber=transcriber,
        )
        self.pipeline_card.grid(row=0, column=0, sticky="nsew")
        section.body.rowconfigure(0, weight=1)

    # -------------------------------------------------------------- state
    def set_server_state(self, running: bool, model_name: str = "",
                         port=None) -> None:
        """Mirror the real server state; the Server surface is the owner."""
        local = current_mode(self._config) == MODE_LOCAL
        if not local:
            self._server_status.set("idle", "本次翻譯不使用此伺服器")
        elif running:
            self._server_status.set("ok", f"執行中  :{port}")
        else:
            self._server_status.set("idle", "未啟動")
        self._start_button.state(("!disabled",) if local and not running else ("disabled",))
        self._stop_button.state(("!disabled",) if local and running else ("disabled",))

    def on_surface_shown(self) -> None:
        """Shell hook: refresh what a sibling surface may have changed."""
        self.pipeline_card.populate_models()
        self._refresh_backends()
