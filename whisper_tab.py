"""Whisper Tab - tkinter GUI for whisper.cpp speech recognition."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import threading
from dataclasses import replace
from pathlib import Path

from app_paths import user_data_dir
from asr_target import (
    ASR_SESSION_KEYS,
    ASR_SESSION_KEY_ID,
    AsrApiConfig,
    BACKEND_QWEN3_ASR_API,
    BACKEND_WHISPER_CLI,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_CHUNK_SECONDS,
    DEFAULT_API_MODEL,
    DEFAULT_API_TIMEOUT_SECONDS,
    DEFAULT_MAX_SEGMENT_SECONDS,
    DEFAULT_SILENCE_MIN_DURATION,
    DEFAULT_SILENCE_NOISE_DB,
    FORMAT_AUTO,
    FORMAT_JSON,
    FORMAT_SRT,
    FORMAT_VERBOSE_JSON,
    TIMESTAMP_AUTO,
    TIMESTAMP_SERVER,
    TIMESTAMP_SILENCE,
    UPLOAD_FLAC,
    UPLOAD_WAV,
    current_asr_backend,
    normalize_asr_base_url,
    probe_asr_endpoint,
    resolve_asr_api_config,
    set_asr_backend,
    validate_asr_api_config,
)
from audio_download import parse_urls
from whisper_transcription import (
    TranscriptionRequest,
    WhisperTranscriber,
)

from transcription_runner import TranscriptionPresenter, TranscriptionRunner

from base_registry import BaseModelRegistry
from constants import SUPPORTED_MEDIA, WHISPER_LANGUAGES
from ui_helpers import (
    CHANNEL_WHISPER, LogMixin, populate_language_combo, extract_combo_code,
    run_bus,
)
from ui_kit import ActionBar, Disclosure, FieldGrid, ScrollArea, Section, labelled_scale
from ui_tokens import SPACE
from ui_theme import theme
from file_listbox import FileListbox, scan_directory
from whisper_policy import (
    chunking_enabled,
    chunking_label,
    existing_srt_for,
    set_chunking_enabled,
    set_skip_existing_enabled,
    skip_existing_enabled,
)


class _WhisperTabPresenter(TranscriptionPresenter):
    """Marshals the run loop's presentation onto this tab's widgets.

    The loop runs on a worker thread; every widget update goes through the
    Tk thread via after(0, ...).
    """

    def __init__(self, tab):
        self._tab = tab

    def log(self, level, message):
        self._tab._log(level, message)

    def status(self, message):
        # Mirrored to the shell header: a transcription is long enough that the
        # operator will be on another surface for most of it.
        self._tab._last_status = message
        run_bus.progress(CHANNEL_WHISPER, message, self._tab._last_percent)
        self._tab._schedule_ui(
            lambda: self._tab._progress_label.config(text=message))

    def progress(self, percent):
        self._tab._last_percent = percent
        run_bus.progress(CHANNEL_WHISPER, self._tab._last_status, percent)
        self._tab._schedule_ui(lambda: self._tab._progress_var.set(percent))

    def srt_generated(self, filepath, srt_path):
        self._tab._schedule_ui(
            lambda: self._tab._on_srt_generated(srt_path))

    def audio_downloaded(self, path):
        self._tab._schedule_ui(
            lambda: self._tab._file_listbox_widget.add(str(path)))

    def finished(self, stopped):
        report = self._tab._runner.last_report
        self._tab._schedule_ui(
            lambda: self._tab._on_transcription_done(stopped, report))


_TIMESTAMP_MODE_LABELS = (
    (TIMESTAMP_AUTO, "自動偵測（支援時取時間軸，否則靜音切段）"),
    (TIMESTAMP_SERVER, "僅使用端點時間軸（需 ForcedAligner／SRT）"),
    (TIMESTAMP_SILENCE, "強制 FFmpeg 靜音切段（適用 llama-server）"),
)
_TIMESTAMP_CODE_TO_LABEL = dict(_TIMESTAMP_MODE_LABELS)
_TIMESTAMP_LABEL_TO_CODE = {label: code for code, label in _TIMESTAMP_MODE_LABELS}

_RESPONSE_FORMAT_LABELS = (
    (FORMAT_AUTO, "自動（verbose_json → srt）"),
    (FORMAT_VERBOSE_JSON, "verbose_json"),
    (FORMAT_SRT, "srt"),
    (FORMAT_JSON, "json（純文字＋靜音切段）"),
)
_RESPONSE_CODE_TO_LABEL = dict(_RESPONSE_FORMAT_LABELS)
_RESPONSE_LABEL_TO_CODE = {label: code for code, label in _RESPONSE_FORMAT_LABELS}


class WhisperTab(LogMixin, ttk.Frame):
    log_channel = CHANNEL_WHISPER

    def __init__(self, parent, config_manager, get_whisper_models,
                 scan_whisper_models, on_srt_generated, transcriber=None,
                 on_tools_changed=None, tool_manager=None):
        super().__init__(parent, style="Canvas.TFrame")
        self._config_manager = config_manager
        self._get_whisper_models = get_whisper_models
        self._scan_whisper_models = scan_whisper_models
        self._on_srt_generated = on_srt_generated
        self._on_tools_changed = on_tools_changed
        self._tool_manager = tool_manager
        self._runner = TranscriptionRunner(
            transcriber or WhisperTranscriber(), _WhisperTabPresenter(self))
        self._file_list: list = []
        self._busy = False
        self._loading_settings = False
        self._probing_asr = False
        # Last values the presenter reported, so status and progress (which
        # arrive on separate callbacks) can be published to the header together.
        self._last_status = "轉錄中"
        self._last_percent = None

        self._create_ui()
        self._load_settings()
        self._populate_models()

    def _schedule_ui(self, fn):
        """Run `fn` on the Tk thread from a worker thread."""
        try:
            self.winfo_toplevel().after(0, fn)
        except tk.TclError:
            pass

    def _create_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        heading = ttk.Frame(self, style="Canvas.TFrame")
        heading.grid(row=0, column=0, sticky="ew",
                     padx=SPACE["page"], pady=(SPACE["section"], SPACE["loose"]))
        ttk.Label(heading, text="語音轉錄", style="Display.TLabel").pack(anchor="w")
        ttk.Label(heading,
                  text="本機影音或網址音訊 → 逐字稿／SRT；完成的字幕會送進翻譯佇列。",
                  style="CanvasMuted.TLabel").pack(anchor="w",
                                                   pady=(SPACE["hair"], 0))

        body = ScrollArea(self)
        body.grid(row=1, column=0, sticky="nsew")
        content = body.body
        content.columnconfigure(0, weight=1)

        self._create_file_section(content, row=0)
        self._create_url_section(content, row=1)
        self._create_settings_section(content, row=2)
        self._create_control_section(content, row=3)

    def _create_file_section(self, parent, row):
        """The queue leads: on this surface the operator's first act is adding files."""
        section = Section(parent, "來源影音",
                          "可整個資料夾加入（含子目錄）。")
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["loose"]))

        self._file_listbox_widget = FileListbox(
            section.body, valid_extensions=SUPPORTED_MEDIA,
            filetypes_label="影音檔",
            filetypes_exts=[".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac",
                            ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".webm", ".ts"],
            on_change=self._sync_file_list,
            empty_hint="拖放影音檔或整個資料夾到這裡",
            height=7,
        )
        self._file_listbox_widget.grid(row=0, column=0, sticky="ew")
        self._file_listbox = self._file_listbox_widget.listbox

        ttk.Button(self._file_listbox_widget.button_row, text="加入資料夾",
                   style="Ghost.TButton",
                   command=self._browse_directory).pack(
            side=tk.LEFT, padx=(0, SPACE["tight"]))

        self._skip_exist_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self._file_listbox_widget.button_row,
                        text="略過已有 SRT 的檔案",
                        variable=self._skip_exist_var,
                        command=self._on_setting_changed).pack(
            side=tk.LEFT, padx=(SPACE["base"], 0))

    def _create_url_section(self, parent, row):
        section = Section(
            parent, "網址 → 逐字稿（yt-dlp）",
            "每行一個影片網址，只下載音訊。完成後保留音訊、TXT 逐字稿及 SRT 字幕。")
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["loose"]))
        self._url_text = tk.Text(section.body, height=3, width=40, wrap="word")
        theme().register_classic(self._url_text, "text")
        self._url_text.grid(row=0, column=0, sticky="ew",
                            pady=(0, SPACE["base"]))

        grid = FieldGrid(section.body, label_width=12)
        grid.grid(row=1, column=0, sticky="ew")
        cell = grid.add("輸出資料夾")
        self._download_dir_var = tk.StringVar(
            value=str(user_data_dir() / "downloads"))
        ttk.Entry(cell, textvariable=self._download_dir_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(cell, text="瀏覽…", style="Ghost.TButton",
                   command=self._browse_download_dir).pack(
            side="left", padx=(SPACE["snug"], 0))
        self._url_start_btn = ttk.Button(
            section.body, text="下載音訊並轉錄", style="Accent.TButton",
            command=self._start_url_transcription)
        self._url_start_btn.grid(row=2, column=0, sticky="w")
        ttk.Label(
            section.body,
            text="共用下方轉錄引擎設定及停止按鈕。YouTube 需安裝 Deno 或 Node.js；不支援播放清單及直播。",
            style="Micro.TLabel", wraplength=540, justify="left").grid(
                row=3, column=0, sticky="w", pady=(SPACE["snug"], 0))

    def _browse_download_dir(self):
        path = filedialog.askdirectory(title="選擇音訊及逐字稿輸出資料夾")
        if path:
            self._download_dir_var.set(path)
            self._save_settings()

    def _create_settings_section(self, parent, row):
        section = Section(parent, "轉錄後端與設定")
        section.grid(row=row, column=0, sticky="ew", padx=SPACE["page"],
                     pady=(0, SPACE["loose"]))

        backend_row = ttk.Frame(section.body, style="Surface.TFrame")
        backend_row.grid(row=0, column=0, sticky="ew", pady=(0, SPACE["snug"]))
        ttk.Label(backend_row, text="轉錄引擎", width=12,
                  style="Field.TLabel", anchor="w").pack(
            side="left", padx=(0, SPACE["base"]))
        self._backend_var = tk.StringVar(value=BACKEND_WHISPER_CLI)
        self._backend_radios = {}
        for value, label in (
            (BACKEND_WHISPER_CLI, "whisper.cpp（本機 CLI）"),
            (BACKEND_QWEN3_ASR_API, "Qwen3-ASR / OpenAI 相容 API"),
        ):
            radio = ttk.Radiobutton(
                backend_row,
                text=label,
                value=value,
                variable=self._backend_var,
                command=self._on_backend_changed,
            )
            radio.pack(side="left", padx=(0, SPACE["loose"]))
            self._backend_radios[value] = radio

        shared_grid = FieldGrid(section.body, label_width=12)
        shared_grid.grid(row=1, column=0, sticky="ew")

        ffmpeg_cell = shared_grid.add(
            "FFmpeg", hint="留空會使用 PATH；影音轉錄與長音訊／靜音分段都會使用此工具。")
        self._ffmpeg_var = tk.StringVar()
        ttk.Entry(ffmpeg_cell, textvariable=self._ffmpeg_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(ffmpeg_cell, text="瀏覽…", style="Ghost.TButton",
                   command=lambda: self._browse_media_tool(
                       "ffmpeg", self._ffmpeg_var)).pack(
            side="left", padx=(SPACE["snug"], 0))
        ttk.Button(ffmpeg_cell, text="檢查", style="Ghost.TButton",
                   command=lambda: self._check_media_tool(
                       "ffmpeg", self._ffmpeg_var)).pack(side="left")

        ffprobe_cell = shared_grid.add("ffprobe")
        self._ffprobe_var = tk.StringVar()
        ttk.Entry(ffprobe_cell, textvariable=self._ffprobe_var,
                  style="Mono.TEntry").pack(side="left", fill="x", expand=True)
        ttk.Button(ffprobe_cell, text="瀏覽…", style="Ghost.TButton",
                   command=lambda: self._browse_media_tool(
                       "ffprobe", self._ffprobe_var)).pack(
            side="left", padx=(SPACE["snug"], 0))
        ttk.Button(ffprobe_cell, text="檢查", style="Ghost.TButton",
                   command=lambda: self._check_media_tool(
                       "ffprobe", self._ffprobe_var)).pack(side="left")

        self._lang_var = tk.StringVar(value="auto")
        self._lang_combo = ttk.Combobox(shared_grid.add("語言"),
                                        textvariable=self._lang_var,
                                        state="readonly")
        self._lang_combo.pack(fill="x")
        self._populate_languages()

        self._media_tools_status = ttk.Label(
            section.body, text="", style="Micro.TLabel")
        self._media_tools_status.grid(row=2, column=0, sticky="w",
                                      pady=(0, SPACE["snug"]))

        # --- whisper.cpp CLI frame ---
        self._cli_frame = ttk.Frame(section.body, style="Surface.TFrame")
        self._cli_frame.columnconfigure(0, weight=1)
        self._cli_frame.grid(row=3, column=0, sticky="ew")

        grid = FieldGrid(self._cli_frame, label_width=12)
        grid.grid(row=0, column=0, sticky="ew")

        cli_cell = grid.add("whisper-cli")
        self._cli_var = tk.StringVar()
        self._cli_entry = ttk.Entry(cli_cell, textvariable=self._cli_var,
                                    style="Mono.TEntry")
        self._cli_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(cli_cell, text="瀏覽…", style="Ghost.TButton",
                   command=self._browse_cli).pack(side="left",
                                                  padx=(SPACE["snug"], 0))

        dir_cell = grid.add("模型目錄")
        self._model_dir_var = tk.StringVar()
        self._model_dir_entry = ttk.Entry(dir_cell,
                                          textvariable=self._model_dir_var,
                                          style="Mono.TEntry")
        self._model_dir_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(dir_cell, text="瀏覽…", style="Ghost.TButton",
                   command=self._browse_model_dir).pack(
            side="left", padx=(SPACE["snug"], 0))
        ttk.Button(dir_cell, text="重新掃描", style="Ghost.TButton",
                   command=self._scan_models).pack(side="left")

        self._model_var = tk.StringVar()
        self._model_combo = ttk.Combobox(grid.add("轉錄模型"),
                                         textvariable=self._model_var,
                                         state="readonly")
        self._model_combo.pack(fill="x")

        self._threads_var = tk.IntVar(value=8)
        threads_holder, self._threads_label = labelled_scale(
            grid.add("執行緒"), self._threads_var, 1, 16, length=140)
        threads_holder.pack(anchor="w")
        self._threads_scale = threads_holder.scale

        self._chunk_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self._cli_frame, text=chunking_label(),
            variable=self._chunk_var,
            command=self._on_setting_changed,
        ).grid(row=1, column=0, sticky="w", pady=(SPACE["snug"], 0))
        ttk.Label(self._cli_frame,
                  text="長音訊（約兩小時以上）分段轉錄可避免 context 崩壞導致整段重複。",
                  style="Micro.TLabel", wraplength=540, justify="left").grid(
            row=2, column=0, sticky="w")

        # --- Qwen3-ASR / OpenAI-compatible API frame ---
        self._api_frame = ttk.Frame(section.body, style="Surface.TFrame")
        self._api_frame.columnconfigure(0, weight=1)
        self._api_frame.grid(row=4, column=0, sticky="ew")

        api_grid = FieldGrid(self._api_frame, label_width=12)
        api_grid.grid(row=0, column=0, sticky="ew")

        url_cell = api_grid.add(
            "Base URL",
            hint="例：http://127.0.0.1:8081/v1（Vulkan llama-server / qwen3-asr.cpp / qwen-asr-serve）；若本地翻譯用 8080 請用不同埠。",
            hint_wraplength=520,
        )
        self._asr_base_url_var = tk.StringVar(value=DEFAULT_API_BASE_URL)
        base_url_entry = ttk.Entry(
            url_cell, textvariable=self._asr_base_url_var, style="Mono.TEntry")
        base_url_entry.pack(fill="x")
        base_url_entry.bind("<FocusOut>", self._on_setting_changed)

        model_cell = api_grid.add("模型名稱")
        self._asr_model_var = tk.StringVar(value=DEFAULT_API_MODEL)
        self._asr_model_combo = ttk.Combobox(
            model_cell, textvariable=self._asr_model_var, state="normal")
        self._asr_model_combo.pack(side="left", fill="x", expand=True)
        self._asr_model_combo.bind("<<ComboboxSelected>>", self._on_setting_changed)
        self._asr_model_combo.bind("<FocusOut>", self._on_setting_changed)
        self._asr_test_btn = ttk.Button(
            model_cell, text="測試連線", style="Ghost.TButton",
            command=self._test_asr_connection)
        self._asr_test_btn.pack(side="left", padx=(SPACE["snug"], 0))

        self._asr_ts_mode_var = tk.StringVar(
            value=_TIMESTAMP_CODE_TO_LABEL[TIMESTAMP_AUTO])
        self._asr_ts_mode_combo = ttk.Combobox(
            api_grid.add(
                "時間軸模式",
                hint="自動偵測會在端點只回純文字（如 llama-server）時改用 FFmpeg 靜音切段產生 SRT。",
                hint_wraplength=520,
            ),
            textvariable=self._asr_ts_mode_var,
            values=[label for _, label in _TIMESTAMP_MODE_LABELS],
            state="readonly",
        )
        self._asr_ts_mode_combo.pack(fill="x")
        self._asr_ts_mode_combo.bind("<<ComboboxSelected>>", self._on_setting_changed)

        self._asr_resp_fmt_var = tk.StringVar(
            value=_RESPONSE_CODE_TO_LABEL[FORMAT_AUTO])
        self._asr_resp_fmt_combo = ttk.Combobox(
            api_grid.add("回傳格式"),
            textvariable=self._asr_resp_fmt_var,
            values=[label for _, label in _RESPONSE_FORMAT_LABELS],
            state="readonly",
        )
        self._asr_resp_fmt_combo.pack(fill="x")
        self._asr_resp_fmt_combo.bind("<<ComboboxSelected>>", self._on_setting_changed)

        env_cell = api_grid.add(
            "API Key 變數",
            hint="本機端點可留空；只存環境變數名稱，金鑰本身不會寫入 config.json。",
            hint_wraplength=520,
        )
        self._asr_key_env_var = tk.StringVar()
        env_entry = ttk.Entry(
            env_cell, textvariable=self._asr_key_env_var, style="Mono.TEntry")
        env_entry.pack(fill="x")
        env_entry.bind("<FocusOut>", self._on_setting_changed)

        key_cell = api_grid.add("Session Key")
        self._asr_session_key_var = tk.StringVar()
        self._asr_session_key_entry = ttk.Entry(
            key_cell, textvariable=self._asr_session_key_var, show="*")
        self._asr_session_key_entry.pack(side="left", fill="x", expand=True)
        self._asr_session_key_var.trace_add("write", self._on_session_key_edited)
        self._asr_session_key_status = ttk.Label(
            key_cell, text="", style="Muted.TLabel")
        self._asr_session_key_status.pack(side="left", padx=(SPACE["snug"], 0))
        ttk.Button(
            key_cell, text="清除", style="Ghost.TButton",
            command=self._clear_asr_session_key).pack(
            side="left", padx=(SPACE["snug"], 0))

        self._asr_api_status_label = ttk.Label(
            self._api_frame, text="", style="Micro.TLabel",
            wraplength=540, justify="left")
        self._asr_api_status_label.grid(
            row=1, column=0, sticky="w", pady=(SPACE["hair"], SPACE["snug"]))

        self._asr_adv_disclosure = Disclosure(
            self._api_frame, "進階 API 與靜音切段設定")
        self._asr_adv_disclosure.grid(row=2, column=0, sticky="ew")
        adv_grid = FieldGrid(self._asr_adv_disclosure.body, label_width=16)
        adv_grid.grid(row=0, column=0, sticky="ew")

        self._asr_chunk_sec_var = tk.StringVar(value=str(DEFAULT_API_CHUNK_SECONDS))
        self._asr_timeout_var = tk.StringVar(value=str(DEFAULT_API_TIMEOUT_SECONDS))
        self._asr_noise_db_var = tk.StringVar(value=str(DEFAULT_SILENCE_NOISE_DB))
        self._asr_silence_dur_var = tk.StringVar(value=str(DEFAULT_SILENCE_MIN_DURATION))
        self._asr_max_seg_var = tk.StringVar(value=str(DEFAULT_MAX_SEGMENT_SECONDS))
        self._asr_upload_fmt_var = tk.StringVar(value=UPLOAD_WAV)
        self._asr_proxy_var = tk.StringVar()

        for label, var in (
            ("分段上限（秒）", self._asr_chunk_sec_var),
            ("每請求逾時（秒）", self._asr_timeout_var),
            ("靜音門檻（dB）", self._asr_noise_db_var),
            ("最短靜音（秒）", self._asr_silence_dur_var),
            ("單句上限（秒）", self._asr_max_seg_var),
        ):
            entry = ttk.Entry(
                adv_grid.add(label), textvariable=var, width=12, style="Mono.TEntry")
            entry.pack(anchor="w")
            entry.bind("<FocusOut>", self._on_setting_changed)

        self._asr_upload_fmt_combo = ttk.Combobox(
            adv_grid.add("上傳音訊格式"),
            textvariable=self._asr_upload_fmt_var,
            values=[UPLOAD_WAV, UPLOAD_FLAC],
            state="readonly",
            width=12,
        )
        self._asr_upload_fmt_combo.pack(anchor="w")
        self._asr_upload_fmt_combo.bind("<<ComboboxSelected>>", self._on_setting_changed)

        proxy_entry = ttk.Entry(
            adv_grid.add("Proxy（非本機）"),
            textvariable=self._asr_proxy_var,
            style="Mono.TEntry",
        )
        proxy_entry.pack(fill="x")
        proxy_entry.bind("<FocusOut>", self._on_setting_changed)

        self._update_backend_visibility()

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
        self._start_btn = bar.primary("開始轉錄", self._start_transcription)
        self._stop_btn = bar.danger("停止", self._stop_transcription)
        self._stop_btn.state(("disabled",))

    def _populate_languages(self):
        saved_lang = self._config_manager.get("whisper.language", "auto") if self._config_manager else "auto"
        populate_language_combo(self._lang_combo, WHISPER_LANGUAGES, saved_lang)
        self._lang_combo.bind('<<ComboboxSelected>>', self._on_setting_changed)

    def _populate_models(self):
        models = self._get_whisper_models()
        names = [m.get('name', str(m)) for m in models]
        self._model_combo['values'] = names

        last_model = self._config_manager.get("whisper.last_model", "") if self._config_manager else ""
        if last_model:
            for i, name in enumerate(names):
                if name == last_model:
                    self._model_combo.current(i)
                    break
        elif names:
            self._model_combo.current(0)

        self._model_combo.bind('<<ComboboxSelected>>', self._on_setting_changed)

    def _on_backend_changed(self):
        self._update_backend_visibility()
        self._save_settings()

    def _update_backend_visibility(self):
        is_api = self._backend_var.get() == BACKEND_QWEN3_ASR_API
        if is_api:
            self._cli_frame.grid_remove()
            self._api_frame.grid()
        else:
            self._api_frame.grid_remove()
            self._cli_frame.grid()

    def _on_session_key_edited(self, *_args):
        if self._loading_settings:
            return
        key = self._asr_session_key_var.get()
        ASR_SESSION_KEYS.set(ASR_SESSION_KEY_ID, key)
        self._refresh_session_key_status()

    def _clear_asr_session_key(self):
        self._loading_settings = True
        try:
            self._asr_session_key_var.set("")
        finally:
            self._loading_settings = False
        ASR_SESSION_KEYS.set(ASR_SESSION_KEY_ID, "")
        self._refresh_session_key_status()

    def _refresh_session_key_status(self):
        if ASR_SESSION_KEYS.is_set(ASR_SESSION_KEY_ID):
            self._asr_session_key_status.config(text="已暫存於記憶體")
        else:
            self._asr_session_key_status.config(text="")

    def _collect_qwen3_asr_dict(self, *, validate_numbers: bool = False) -> dict:
        def _parse_int(var, label, default, minimum, maximum):
            raw = var.get().strip()
            try:
                parsed = int(float(raw))
            except ValueError as exc:
                if validate_numbers:
                    raise ValueError(f"{label} 必須為整數（目前：{raw or '空白'}）。") from exc
                return default
            if validate_numbers and not (minimum <= parsed <= maximum):
                raise ValueError(f"{label} 必須介於 {minimum} 與 {maximum} 之間。")
            return max(minimum, min(maximum, parsed))

        def _parse_float(var, label, default, minimum, maximum):
            raw = var.get().strip()
            try:
                parsed = float(raw)
            except ValueError as exc:
                if validate_numbers:
                    raise ValueError(f"{label} 必須為數值（目前：{raw or '空白'}）。") from exc
                return default
            if validate_numbers and not (minimum <= parsed <= maximum):
                raise ValueError(f"{label} 必須介於 {minimum:g} 與 {maximum:g} 之間。")
            return max(minimum, min(maximum, parsed))

        ts_code = _TIMESTAMP_LABEL_TO_CODE.get(
            self._asr_ts_mode_var.get(), TIMESTAMP_AUTO)
        fmt_code = _RESPONSE_LABEL_TO_CODE.get(
            self._asr_resp_fmt_var.get(), FORMAT_AUTO)
        upload_fmt = self._asr_upload_fmt_var.get().strip().lower()
        if upload_fmt not in (UPLOAD_WAV, UPLOAD_FLAC):
            upload_fmt = UPLOAD_WAV

        return {
            "base_url": normalize_asr_base_url(self._asr_base_url_var.get()),
            "model": self._asr_model_var.get().strip(),
            "api_key_env": self._asr_key_env_var.get().strip(),
            "proxy": self._asr_proxy_var.get().strip(),
            "timeout_seconds": _parse_int(
                self._asr_timeout_var, "每請求逾時", DEFAULT_API_TIMEOUT_SECONDS, 10, 3600),
            "timestamp_mode": ts_code,
            "response_format": fmt_code,
            "chunk_seconds": _parse_int(
                self._asr_chunk_sec_var, "分段上限", DEFAULT_API_CHUNK_SECONDS, 30, 1200),
            "silence_noise_db": _parse_float(
                self._asr_noise_db_var, "靜音門檻", DEFAULT_SILENCE_NOISE_DB, -60.0, -10.0),
            "silence_min_duration": _parse_float(
                self._asr_silence_dur_var, "最短靜音", DEFAULT_SILENCE_MIN_DURATION, 0.1, 5.0),
            "max_segment_seconds": _parse_float(
                self._asr_max_seg_var, "單句上限", DEFAULT_MAX_SEGMENT_SECONDS, 5.0, 120.0),
            "upload_format": upload_fmt,
        }

    def _build_api_config_from_ui(self, *, validate: bool = False) -> AsrApiConfig:
        raw = self._collect_qwen3_asr_dict(validate_numbers=validate)
        api_key = ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID)
        if not api_key and raw["api_key_env"]:
            api_key = os.environ.get(raw["api_key_env"], "")
        cfg = AsrApiConfig(
            base_url=raw["base_url"],
            model=raw["model"],
            api_key=api_key,
            api_key_env=raw["api_key_env"],
            proxy=raw["proxy"] or None,
            timeout_seconds=raw["timeout_seconds"],
            timestamp_mode=raw["timestamp_mode"],
            response_format=raw["response_format"],
            chunk_seconds=raw["chunk_seconds"],
            silence_noise_db=raw["silence_noise_db"],
            silence_min_duration=raw["silence_min_duration"],
            max_segment_seconds=raw["max_segment_seconds"],
            upload_format=raw["upload_format"],
        )
        if validate:
            err = validate_asr_api_config(cfg)
            if err:
                raise ValueError(err)
        return cfg

    def _test_asr_connection(self):
        if self._probing_asr:
            return
        self._save_settings()
        try:
            cfg = self._build_api_config_from_ui(validate=False)
        except ValueError as exc:
            self._asr_api_status_label.config(text=str(exc))
            return
        self._probing_asr = True
        self._asr_test_btn.state(("disabled",))
        self._asr_api_status_label.config(text="測試連線中…")

        def work():
            ok, models, message = probe_asr_endpoint(cfg)
            self._schedule_ui(lambda: self._finish_asr_probe(ok, models, message))

        threading.Thread(target=work, daemon=True).start()

    def _finish_asr_probe(self, ok: bool, models: list, message: str):
        self._probing_asr = False
        self._asr_test_btn.state(("!disabled",))
        self._asr_api_status_label.config(text=message)
        if ok and models:
            self._asr_model_combo["values"] = models
            if not self._asr_model_var.get().strip():
                self._asr_model_var.set(models[0])
                self._save_settings()

    def _load_settings(self):
        cm = self._config_manager
        if not cm:
            return

        self._loading_settings = True
        try:
            self._cli_var.set(cm.get("whisper.cli_path", ""))
            self._ffmpeg_var.set(cm.get("paths.ffmpeg", ""))
            self._ffprobe_var.set(cm.get("paths.ffprobe", ""))
            self._model_dir_var.set(cm.get("whisper.model_dir", ""))
            self._threads_var.set(cm.get("whisper.threads", 8))
            self._threads_label.config(text=str(self._threads_var.get()))
            self._chunk_var.set(chunking_enabled(cm))
            self._skip_exist_var.set(skip_existing_enabled(cm))
            self._download_dir_var.set(
                cm.get("whisper.download_dir", "") or str(user_data_dir() / "downloads"))

            self._backend_var.set(current_asr_backend(cm))
            api_cfg = resolve_asr_api_config(cm)
            self._asr_base_url_var.set(api_cfg.base_url)
            self._asr_model_var.set(api_cfg.model)
            self._asr_key_env_var.set(api_cfg.api_key_env)
            self._asr_proxy_var.set(api_cfg.proxy or "")
            self._asr_ts_mode_var.set(
                _TIMESTAMP_CODE_TO_LABEL.get(
                    api_cfg.timestamp_mode, _TIMESTAMP_CODE_TO_LABEL[TIMESTAMP_AUTO]))
            self._asr_resp_fmt_var.set(
                _RESPONSE_CODE_TO_LABEL.get(
                    api_cfg.response_format, _RESPONSE_CODE_TO_LABEL[FORMAT_AUTO]))
            self._asr_chunk_sec_var.set(str(api_cfg.chunk_seconds))
            self._asr_timeout_var.set(str(api_cfg.timeout_seconds))
            self._asr_noise_db_var.set(str(api_cfg.silence_noise_db))
            self._asr_silence_dur_var.set(str(api_cfg.silence_min_duration))
            self._asr_max_seg_var.set(str(api_cfg.max_segment_seconds))
            self._asr_upload_fmt_var.set(api_cfg.upload_format)
            self._asr_session_key_var.set(ASR_SESSION_KEYS.get(ASR_SESSION_KEY_ID))
            self._refresh_session_key_status()
            self._update_backend_visibility()
        finally:
            self._loading_settings = False

    def _save_settings(self):
        cm = self._config_manager
        if not cm:
            return

        cm.set("whisper.cli_path", self._cli_var.get())
        cm.set("paths.ffmpeg", self._ffmpeg_var.get().strip())
        cm.set("paths.ffprobe", self._ffprobe_var.get().strip())
        cm.set("whisper.model_dir", self._model_dir_var.get())
        cm.set("whisper.last_model", self._model_var.get())
        cm.set("whisper.language", self._get_language_code())
        cm.set("whisper.threads", int(float(self._threads_var.get())))
        cm.set("whisper.download_dir", self._download_dir_var.get().strip())
        set_asr_backend(cm, self._backend_var.get())
        cm.set("whisper.qwen3_asr", self._collect_qwen3_asr_dict(validate_numbers=False))
        set_chunking_enabled(cm, bool(self._chunk_var.get()))
        set_skip_existing_enabled(cm, bool(self._skip_exist_var.get()))
        if self._on_tools_changed:
            self._on_tools_changed()

    def _on_setting_changed(self, event=None):
        self._save_settings()

    def _get_language_code(self):
        return extract_combo_code(self._lang_var.get())

    def _browse_cli(self):
        filetypes = (
            [("Executable", "*.exe"), ("All files", "*.*")]
            if os.name == "nt"
            else [("Executable", "*"), ("All files", "*.*")]
        )
        path = filedialog.askopenfilename(
            title="Select whisper-cli executable",
            filetypes=filetypes)
        if path:
            self._cli_var.set(path)
            self._save_settings()

    def _browse_model_dir(self):
        path = filedialog.askdirectory(title="Select model directory")
        if path:
            self._model_dir_var.set(path)
            self._save_settings()

    def _browse_media_tool(self, name, variable):
        filetypes = (
            [("Executable", "*.exe"), ("All files", "*.*")]
            if os.name == "nt"
            else [("Executable", "*"), ("All files", "*.*")]
        )
        path = filedialog.askopenfilename(
            title=f"選擇 {name}", filetypes=filetypes)
        if path:
            variable.set(path)
            self._save_settings()

    def _check_media_tool(self, name, variable):
        value = variable.get().strip()
        self._media_tools_status.config(text="檢查中…")

        def work():
            if self._tool_manager:
                status = self._tool_manager.check(
                    name, value or None, probe=True)
                available, message = status.available, status.message
            else:
                available = bool(value) and Path(value).is_file()
                message = "可用" if available else f"找不到 {name}：{value or 'PATH'}"
            try:
                self.winfo_toplevel().after(
                    0, lambda: self._finish_media_tool_check(available, message))
            except tk.TclError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _finish_media_tool_check(self, available, message):
        self._media_tools_status.config(text=message)
        (messagebox.showinfo if available else messagebox.showwarning)(
            "工具檢查", message)

    def _scan_models(self):
        self._save_settings()
        models = self._scan_whisper_models()
        names = [m.get('name', str(m)) for m in models]
        self._model_combo['values'] = names
        if names:
            self._model_combo.current(0)
        self._log("INFO", f"Found {len(names)} model(s)")

    def _browse_directory(self):
        directory = filedialog.askdirectory(
            title="Select a directory (subdirectories included)")
        if not directory:
            return
        files = scan_directory(directory, SUPPORTED_MEDIA)
        skipped = 0
        if self._skip_exist_var.get():
            kept = []
            for f in files:
                if existing_srt_for(f).exists():
                    skipped += 1
                else:
                    kept.append(f)
            files = kept
        added = self._file_listbox_widget.add_many(files)
        self._log("INFO", f"Added {added} file(s) from {directory}")
        if skipped:
            self._log("INFO", f"Skipped {skipped} file(s) with existing SRT")

    def _sync_file_list(self):
        """Mirror the widget's file list so _start_transcription reads it."""
        self._file_list = self._file_listbox_widget.files

    def _start_transcription(self):
        if self._busy:
            return
        if not self._file_list:
            messagebox.showwarning("沒有檔案", "請先選擇要轉錄的影音檔。")
            return

        backend = self._backend_var.get()
        if backend == BACKEND_QWEN3_ASR_API:
            try:
                self._build_api_config_from_ui(validate=True)
            except ValueError as exc:
                messagebox.showwarning("API 設定不完整", str(exc))
                return
        else:
            cli_path = self._cli_var.get().strip()
            if not cli_path:
                messagebox.showwarning(
                    "尚未設定 whisper-cli", "請先設定 whisper-cli 執行檔路徑。")
                return

            model = self._model_var.get()
            if not model:
                messagebox.showwarning("尚未選擇模型", "請選擇一個轉錄模型。")
                return

        if self._runner.running:
            return

        if self._skip_exist_var.get() and not self._transcribable_files():
            messagebox.showinfo(
                "全部已有字幕", "所選檔案都已經有對應的 SRT，沒有需要轉錄的項目。")
            return

        self._save_settings()
        files = list(self._transcribable_files())
        request_template = self._build_request(files[0])
        self._begin_run(f"轉錄 {len(files)} 個檔案")

        thread = threading.Thread(
            target=self._run_transcription,
            args=(files, request_template), daemon=True)
        thread.start()

    def _begin_run(self, title):
        self._busy = True
        self._start_btn.config(state="disabled")
        self._url_start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._progress_var.set(0)
        self._progress_bar.configure(style="Accent.Horizontal.TProgressbar")
        self._last_percent = None
        self._last_status = "準備中…"
        run_bus.begin(CHANNEL_WHISPER, title, "準備中…")

    def _start_url_transcription(self):
        if self._busy or self._runner.running:
            return
        try:
            urls = parse_urls(self._url_text.get("1.0", "end"))
            if not urls:
                raise ValueError("請先輸入影片網址，每行一個。")
            directory = self._download_dir_var.get().strip()
            if not directory:
                raise ValueError("請選擇音訊及逐字稿輸出資料夾。")

            backend = self._backend_var.get()
            if backend == BACKEND_QWEN3_ASR_API:
                self._build_api_config_from_ui(validate=True)
            else:
                if not self._cli_var.get().strip() or not self._model_var.get():
                    raise ValueError("請先設定下方的 whisper-cli 路徑及轉錄模型。")

            self._save_settings()
            # Capture all Tk variables on the UI thread. Worker requests only
            # replace the downloaded source, even if settings change mid-run.
            template = self._build_request("download.wav")
            if backend != BACKEND_QWEN3_ASR_API:
                # A bare command name is resolved through PATH by Popen, the same
                # way the local-file path allows it. Only explicit paths need to
                # exist before the worker starts.
                cli_missing = (
                    template.cli_path.parent != Path(".")
                    and not template.cli_path.is_file()
                )
                if cli_missing or not template.model_path.is_file():
                    raise ValueError("找不到 whisper-cli 或轉錄模型，請檢查設定路徑。")
            output_dir = Path(directory).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as exc:
            messagebox.showwarning("無法開始網址轉錄", str(exc))
            return
        skip_existing = bool(self._skip_exist_var.get())
        self._begin_run(f"下載音訊並轉錄 {len(urls)} 個網址")
        threading.Thread(
            target=self._runner.run_urls,
            args=(urls, output_dir, lambda path: replace(template, source=Path(path))),
            kwargs={"skip_existing": skip_existing}, daemon=True,
        ).start()

    def _stop_transcription(self):
        self._runner.stop()
        self._log("WARNING", "正在取消下載／轉錄；網路請求返回後會停止…")

    def _run_transcription(self, files, template):
        self._runner.run_files(
            files, lambda path: replace(template, source=Path(path)))

    def _transcribable_files(self):
        """The file list for a run: without SRT-already-exists files when skipping.

        Re-checked at run time (not just at directory-scan time) so a file
        whose SRT appeared since it was added is still protected.
        """
        if not self._skip_exist_var.get():
            return self._file_list
        return [f for f in self._file_list
                if not existing_srt_for(f).exists()]

    def _build_request(self, filepath):
        """Build one TranscriptionRequest from the tab's current settings."""
        language = self._get_language_code()
        if self._backend_var.get() == BACKEND_QWEN3_ASR_API:
            api_cfg = self._build_api_config_from_ui(validate=False)
            self._log("INFO", f"ASR API: {api_cfg.base_url}")
            self._log(
                "INFO",
                f"Model: {api_cfg.model} (timestamps={api_cfg.timestamp_mode}, format={api_cfg.response_format})",
            )
            self._log("INFO", f"File: {filepath}")
            return TranscriptionRequest(
                source=Path(filepath),
                language=language,
                backend=BACKEND_QWEN3_ASR_API,
                asr_api=api_cfg,
            )

        model_dir = self._model_dir_var.get().strip()
        model_name = self._model_var.get()
        model_path = BaseModelRegistry.resolve_model_path(
            self._get_whisper_models(), model_dir, model_name)
        threads = int(float(self._threads_var.get()))

        self._log("INFO", f"CLI: {self._cli_var.get().strip()}")
        self._log("INFO", f"Model: {model_path}")
        self._log("INFO", f"File: {filepath}")

        return TranscriptionRequest(
            source=Path(filepath),
            cli_path=Path(self._cli_var.get().strip()).expanduser(),
            model_path=Path(model_path).expanduser(),
            language=language,
            threads=threads,
            chunk_long_audio=bool(self._chunk_var.get()),
            backend=BACKEND_WHISPER_CLI,
        )

    def _on_transcription_done(self, stopped: bool, report=None):
        self._busy = False
        self._start_btn.config(state="normal")
        self._url_start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")

        if stopped:
            outcome, message = "warn", "已停止"
            self._log("INFO", "轉錄已停止")
        elif report and report.failed:
            outcome = "error"
            message = f"完成 {report.completed} 個，失敗 {report.failed} 個，請查看執行日誌"
            self._log("ERROR", message)
        else:
            outcome, message = "ok", "全部完成"
            self._log("SUCCESS", "所有檔案轉錄完成！")
        self._progress_label.config(text=message)
        self._progress_bar.configure(
            style={"ok": "Ok.Horizontal.TProgressbar",
                   "warn": "Warn.Horizontal.TProgressbar",
                   "error": "Danger.Horizontal.TProgressbar"}[outcome])
        run_bus.end(CHANNEL_WHISPER, "語音轉錄", outcome, message)

    def on_surface_shown(self) -> None:
        """Shell hook: pick up a model directory the Server surface changed."""
        self._populate_models()
