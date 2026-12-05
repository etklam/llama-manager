#!/usr/bin/env python3
"""Render the PySide6 workstation shell, gallery, screenshots, and WCAG palette audit.

    python tools/preview_ui.py                        # component gallery window
    python tools/preview_ui.py --audit                # WCAG contrast report only
    python tools/preview_ui.py --theme light          # start gallery in light mode
    python tools/preview_ui.py --app                  # launch real LlamaManager
    python tools/preview_ui.py --screenshot <out_dir> # capture PNGs of all surfaces
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def audit() -> int:
    """Print the contrast report for every palette. Non-zero on any failure."""
    from ui_tokens import PALETTES, audit_palette

    failures = 0
    for name, palette in PALETTES.items():
        print(f"\n{name.upper()}  ({'dark' if palette.dark else 'light'})")
        print(f"  {'pair':38s} {'ratio':>7s} {'needs':>7s}")
        for fg, bg, ratio, required, passed in audit_palette(palette):
            flag = "ok " if passed else "FAIL"
            print(f"  {flag} {fg + ' on ' + bg:34s} {ratio:7.2f} {required:7.1f}")
            failures += 0 if passed else 1
    print(f"\n{failures} failing pair(s)")
    return 1 if failures else 0


def build_gallery(theme_name: str) -> int:
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QHBoxLayout,
        QLineEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )

    from ui_helpers import CHANNEL_MANGA, CHANNEL_PIPELINE, CHANNEL_SERVER, CHANNEL_TRANSLATE, CHANNEL_WHISPER, log_bus, run_bus
    from ui_qt.shell import MainWindow
    from ui_qt.theme import ThemeManager
    from ui_qt.widgets import (
        CardFrame,
        CollapsibleSection,
        FileQueueWidget,
        InlineBanner,
        MetricTile,
        SegmentedControl,
        StatusLine,
        StickyFooterBar,
        badge_label,
        role_label,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    tm = ThemeManager(app, theme_name)
    win = MainWindow(None, tm)
    win.setWindowTitle("llama.cpp Manager — PySide6 Gallery")

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    page = QWidget()
    scroll.setWidget(page)
    vl = QVBoxLayout(page)
    vl.setContentsMargins(24, 20, 24, 20)
    vl.setSpacing(12)

    vl.addWidget(role_label("元件樣式庫 (PySide6)", "display"))

    forms = CardFrame("表單與切換控制項")
    row1 = QHBoxLayout()
    e1 = QLineEdit("文字輸入")
    e2 = QLineEdit("C:\\AI\\models\\qwen3.gguf")
    e2.setProperty("mono", True)
    e3 = QLineEdit("無效輸入")
    e3.setProperty("invalid", True)
    cb = QComboBox()
    cb.addItems(["標準翻譯", "全文理解翻譯"])
    row1.addWidget(e1)
    row1.addWidget(e2)
    row1.addWidget(e3)
    row1.addWidget(cb)
    forms.body_layout.addLayout(row1)

    seg = SegmentedControl((("a", "本地伺服器"), ("b", "遠端 API"), ("c", "whisper CLI")), "a")
    forms.body_layout.addWidget(seg)
    forms.body_layout.addWidget(QCheckBox("啟用選項"))
    vl.addWidget(forms)

    states = CardFrame("狀態、指標與通知")
    for st, msg in (("idle", "閒置"), ("busy", "執行中"), ("ok", "完成"), ("warn", "已停止"), ("error", "失敗")):
        states.body_layout.addWidget(StatusLine(msg, st))
    badges = QHBoxLayout()
    for b, t in (("ok", "已驗證"), ("warn", "未驗證"), ("danger", "3 個失敗"), ("accent", "story 模式"), ("beta", "Beta")):
        badges.addWidget(badge_label(t, b))
    badges.addStretch(1)
    states.body_layout.addLayout(badges)

    tiles = QHBoxLayout()
    for lbl, val in (("系統 RAM", "23.1 / 64 GB"), ("LLM 記憶體", "11.2 GB"), ("ASR 記憶體", "2.4 GB"), ("CPU", "38%")):
        tiles.addWidget(MetricTile(lbl, val))
    states.body_layout.addLayout(tiles)
    states.body_layout.addWidget(InlineBanner("warn", "連接埠 8080 衝突，請將 ASR 改為 8081。", "修復"))
    vl.addWidget(states)

    btns = CardFrame("按鈕層級")
    brow = QHBoxLayout()
    for variant, text in (("ghost", "幽靈"), ("secondary", "一般"), ("primary", "主要動作"), ("danger", "停止")):
        b = QPushButton(text)
        if variant != "secondary":
            b.setProperty("variant", variant)
        brow.addWidget(b)
    brow.addStretch(1)
    btns.body_layout.addLayout(brow)
    vl.addWidget(btns)

    vl.addWidget(CollapsibleSection("折疊區塊", "預設摘要文字"))
    vl.addWidget(FileQueueWidget({".srt", ".mp4"}, allow_directory=True))

    wrap = QWidget()
    wl = QVBoxLayout(wrap)
    wl.setContentsMargins(0, 0, 0, 0)
    wl.addWidget(scroll, 1)
    wl.addWidget(StickyFooterBar("開始處理", lambda: None))

    win.add_nav_group("展示")
    win.register("gallery", wrap, "元件樣式", channels=(CHANNEL_TRANSLATE,))
    win.header.set_llm_state(True, 8080, "qwen3-30b-a3b-q5_k_m")
    win.header.set_asr_state("local_server", True, 8081, "qwen3-asr")
    win.drawer.show_drawer(True)
    for level, msg, ch in (
        ("INFO", "llama-server 啟動於 http://127.0.0.1:8080", CHANNEL_SERVER),
        ("SUCCESS", "已寫出 ep01_Traditional Chinese.srt", CHANNEL_TRANSLATE),
        ("WARNING", "並發數已依伺服器 slot 調整為 3", CHANNEL_PIPELINE),
        ("ERROR", "第 842 行逾時，原檔未受損", CHANNEL_TRANSLATE),
        ("INFO", "辨識 12/48", CHANNEL_MANGA),
    ):
        log_bus.emit(level, msg, ch)
    win.drawer.poll()
    run_bus.progress(CHANNEL_TRANSLATE, "翻譯 ep01.srt (3/12)", 62.0, "14.2 lines/s · ETA 02:13")
    win.show()
    return app.exec()


def capture_screenshots(out_dir: Path) -> int:
    """Boot the real Workstation window offscreen with sample data and dump PNGs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication

    import llama_manager
    from config_manager import ConfigManager
    from ui_helpers import CHANNEL_ASR_SERVER, CHANNEL_PIPELINE, CHANNEL_SERVER, CHANNEL_TRANSLATE, log_bus, run_bus

    out_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv)
    # On headless Linux containers without CJK fonts, borrow Windows fonts if mounted for accurate inspection.
    for font_path in (
        "/mnt/c/Windows/Fonts/msjh.ttc",
        "/mnt/c/Windows/Fonts/msjhbd.ttc",
        "/mnt/c/Windows/Fonts/consola.ttf",
    ):
        if Path(font_path).is_file():
            QFontDatabase.addApplicationFont(font_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model_dir = tmp_path / "models"
        whisper_dir = tmp_path / "whisper_models"
        model_dir.mkdir()
        whisper_dir.mkdir()
        (model_dir / "qwen3-30b-a3b-q5_k_m.gguf").write_bytes(b"gguf" * 1024)
        (model_dir / "Qwen3-ASR-1.7B-Q8_0.gguf").write_bytes(b"gguf" * 512)
        (model_dir / "Qwen3-ASR-1.7B-mmproj.gguf").write_bytes(b"gguf" * 256)
        (whisper_dir / "ggml-kotoba-whisper-v2.0.bin").write_bytes(b"bin" * 512)

        cm = ConfigManager(str(tmp_path / "config.json"))
        cm.load()
        cm.set("paths.model_dir", str(model_dir))
        cm.set("whisper.model_dir", str(whisper_dir))
        cm.set("asr_server.model_path", str(model_dir / "Qwen3-ASR-1.7B-Q8_0.gguf"))
        cm.set("asr_server.mmproj_path", str(model_dir / "Qwen3-ASR-1.7B-mmproj.gguf"))
        cm.set("ui.last_model", "qwen3-30b-a3b-q5_k_m")

        with patch("llama_manager.user_data_dir", return_value=tmp_path):
            mgr = llama_manager.LlamaManager(app)

        mgr.models.scan_dir = model_dir
        mgr.models.scan()
        mgr.whisper_models.scan_dir = whisper_dir
        mgr.whisper_models.scan()
        mgr.home_page.refresh_all()

        # Populate sample queue items & logs so screenshots show real states.
        mgr.pipeline_page.add_files([str(tmp_path / "ep01_jp.mkv"), str(tmp_path / "ep02_jp.srt")])
        mgr.pipeline_page.queue.set_item_status(str(tmp_path / "ep01_jp.mkv"), "running", "步驟 2/2 翻譯 62%")
        mgr.pipeline_page.queue.set_item_status(str(tmp_path / "ep02_jp.srt"), "done", "已完成", str(tmp_path / "ep02_jp.srt"))

        mgr.subtitle_page.add_files([str(tmp_path / "drama_01.srt"), str(tmp_path / "notes.txt")])
        mgr.whisper_page.add_files([str(tmp_path / "interview.mp4")])

        mgr.window.header.set_llm_state(True, 8080, "qwen3-30b-a3b-q5_k_m", mode="local")
        mgr.window.header.set_asr_state("local_server", True, 8081, "qwen3-asr")
        run_bus.progress(CHANNEL_TRANSLATE, "翻譯 ep01_jp.srt (1/2)", 62.0, "14.2 lines/s · ETA 02:13")
        log_bus.emit("INFO", "LLM llama-server 已啟動於 http://127.0.0.1:8080", CHANNEL_SERVER)
        log_bus.emit("SUCCESS", "ASR llama-server 已啟動於 http://127.0.0.1:8081/v1", CHANNEL_ASR_SERVER)
        log_bus.emit("WARNING", "端點回報純文字，已自動啟用 FFmpeg 靜音切段", CHANNEL_PIPELINE)
        mgr.window.drawer.poll()

        mgr.window.resize(1320, 880)
        mgr.window.show()
        app.processEvents()

        for key in ("home", "pipeline", "whisper", "subtitle", "manga", "settings"):
            mgr.window.select(key)
            app.processEvents()
            mgr.window.grab().save(str(out_dir / f"{key}_dark.png"))

        # Show dual local LLM + local ASR servers on Home
        mgr.window.select("home")
        mgr.home_page._asr_mode_seg.set_value("local_server", emit=True)
        app.processEvents()
        mgr.window.grab().save(str(out_dir / "home_dual_dark.png"))

        # Expanded log drawer on home
        mgr.window.drawer.show_drawer(True)
        app.processEvents()
        mgr.window.grab().save(str(out_dir / "drawer_dark.png"))
        mgr.window.drawer.show_drawer(False)

        # Light theme home
        mgr.window.toggle_theme()
        app.processEvents()
        mgr.window.grab().save(str(out_dir / "home_light.png"))

        mgr.window.close()
        app.processEvents()
    print(f"Screenshots saved to {out_dir}")
    return 0


def run_real_app() -> int:
    import llama_manager

    return llama_manager.main()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="print the contrast report and exit")
    parser.add_argument("--theme", default="dark", choices=("dark", "light"))
    parser.add_argument("--app", action="store_true", help="launch the real application")
    parser.add_argument("--screenshot", type=Path, default=None, help="render all surfaces to PNGs")
    args = parser.parse_args()

    if args.audit:
        return audit()
    if args.screenshot is not None:
        return capture_screenshots(args.screenshot)
    if args.app:
        return run_real_app()
    return build_gallery(args.theme)


if __name__ == "__main__":
    raise SystemExit(main())
