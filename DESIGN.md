# Design — PySide6 Local AI Workstation

The visual and architectural system for llama.cpp Manager's desktop shell,
built on **PySide6 (`PySide6-Essentials`, Qt 6 Fusion)** and driven by the
OKLCH design tokens in [`ui_tokens.py`](ui_tokens.py) and live QSS stylesheet
engine in [`ui_qt/theme.py`](ui_qt/theme.py).

## Visual Principles

- **Local AI Workstation, not a multi-tab form dump.** Daily media workflows
  (`管線`, `語音轉錄`, `字幕翻譯`, `漫畫翻譯`) stay focused on queues, live
  readiness, and sticky execution bars; model lifecycle (`LLM :8080` and
  `ASR :8081`) lives upfront on **工作站主頁**; infrequent parameters and tool
  paths live in **引擎與設定**.
- **Color & Depth.** Authored in OKLCH (`ui_tokens.oklch_hex`) with subtle
  indigo-tinted neutrals (`hue = 265°`) and a muted `border_subtle` hairline so
  dark mode cards separate cleanly by lightness (`canvas → surface → raised →
  overlay`) without harsh wireframe boxes.
- **WCAG 2.1 AA checked in code.** Both `dark` (default) and `light` palettes
  are verified against 35 contrast pairs via:
  ```bash
  python tools/preview_ui.py --audit
  ```
- **Color is never the only signal.** Every status pill, queue row, and log
  level pairs semantic color with a glyph (`○ ● ✓ ! ✕`) and text.
- **CJK-first typography & tabular numbers.** Resolves real installed Han UI
  fonts (`Microsoft JhengHei UI` / `PingFang TC` / `Noto Sans CJK TC`) and
  monospace data fonts (`Cascadia Mono` / `Consolas` / `SF Mono` / `DejaVu Sans
  Mono`), scaled cleanly by `ui.font_scale` (`0.8–1.5`).

## Shell & Navigation

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ llama.cpp Manager  [● LLM :8080 model] [● ASR :8081 qwen3]  62%  ◐  日誌 │
├──────────────────┬──────────────────────────────────────────────────────┤
│ 工作站           │                                                      │
│ ● 主頁（模型）⌃1 │                                                      │
│ 常用工作流       │                Active Workstation Page               │
│   管線        ⌃2 │                                                      │
│   語音轉錄    ⌃3 │                                                      │
│   字幕翻譯    ⌃4 │                                                      │
│ 實驗與設定       │                                                      │
│   漫畫翻譯 ß  ⌃5 │                                                      │
│   引擎與設定  ⌃6 │                                                      │
│ ──────────────── │                                                      │
│ LLM ● :8080      │                                                      │
│ ASR ● :8081      │                                                      │
├──────────────────┴──────────────────────────────────────────────────────┤
│ ▸ 執行日誌 Ctrl+L   [! 2 警告／錯誤]           複製  匯出…  另開視窗  清空 │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Global Run Status & Engine Pills:** `TopHeaderBar` subscribes to `run_bus`
  and reflects both managed servers (`LLM :8080` and `ASR :8081`) at all times.
- **Unified Log Drawer (`LogDrawer`):** Resizable `QSplitter` panel with
  channel filters (`全部`, `應用`, `LLM伺服器`, `ASR伺服器`, `管線`, `轉錄`,
  `翻譯`, `漫畫`), warning/error-only toggle, live search, copy, `.log` export,
  and detachable second-monitor window.
- **Shortcuts:** `Ctrl+1`–`Ctrl+6` pages · `Ctrl+L` log drawer · `Ctrl+Shift+T`
  theme switch (Qt maps `Ctrl` to `Cmd` on macOS automatically).

## Modules

- [`ui_tokens.py`](ui_tokens.py) — OKLCH palettes, type scale, spacing, radii, contrast audit
- [`ui_qt/theme.py`](ui_qt/theme.py) — `ThemeManager`, QSS generator, font scaling
- [`ui_qt/widgets.py`](ui_qt/widgets.py) — `BusBridge`, `CardFrame`, `StatusPill`, `SegmentedControl`, `CollapsibleSection`, `MetricTile`, `InlineBanner`, `FileQueueWidget` (native Qt drag-and-drop), `StickyFooterBar`
- [`ui_qt/shell.py`](ui_qt/shell.py) — `MainWindow`, `TopHeaderBar`, `SidebarNav`, `LogDrawer`, `LogView`, tray notifications
- [`ui_qt/home_page.py`](ui_qt/home_page.py) — Dual LLM + ASR start/switch/stop, live RAM/CPU telemetry, quick drop & launch
- [`ui_qt/pipeline_page.py`](ui_qt/pipeline_page.py) — Unified `轉錄 → 翻譯` workspace
- [`ui_qt/whisper_page.py`](ui_qt/whisper_page.py) — Local media & `yt-dlp` URL transcription
- [`ui_qt/subtitle_page.py`](ui_qt/subtitle_page.py) — Batch `.srt`/`.txt` translation
- [`ui_qt/manga_page.py`](ui_qt/manga_page.py) — Experimental Manga OCR/translation with collapsible config drawer and zoomable preview
- [`ui_qt/settings_page.py`](ui_qt/settings_page.py) & [`ui_qt/setup_wizard.py`](ui_qt/setup_wizard.py) — Unified tools, LLM/remote profiles, ASR/silence splitting, UI preferences, and 3-step setup wizard
