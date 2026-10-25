"""Download a single URL's audio-only stream with yt-dlp, without Tk."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from whisper_transcription import CancellationToken, TranscriptionEvent


class DownloadCancelled(Exception):
    """The shared transcription cancellation token stopped a download."""


def parse_urls(text: str) -> list[str]:
    """Accept one HTTP(S) URL per line and preserve order without duplicates."""
    urls = []
    for line in text.splitlines():
        url = line.strip()
        if not url:
            continue
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"請輸入完整的 http / https 網址：{url}")
        if url not in urls:
            urls.append(url)
    return urls


class AudioDownloader:
    """Keep the source audio format; FFmpeg conversion belongs to Whisper.

    There is deliberately no combined audio/video fallback in the selector.
    Metadata is checked before downloading so playlists and live streams do
    not unexpectedly turn a transcription into an unbounded download.
    """

    def download(
        self,
        url: str,
        output_dir: Path,
        *,
        cancellation: CancellationToken,
        emit: Optional[Callable[[TranscriptionEvent], None]] = None,
    ) -> Path:
        observer = emit or (lambda event: None)

        def check_cancelled():
            if cancellation.cancelled:
                raise DownloadCancelled()

        check_cancelled()
        parse_urls(url)
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:
            raise RuntimeError(
                '缺少 yt-dlp，請執行 python -m pip install -U "yt-dlp[default]"'
            ) from exc

        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        last_progress = 0.0

        def progress(data):
            nonlocal last_progress
            check_cancelled()
            now = time.monotonic()
            if data.get("status") != "finished" and now - last_progress < 0.25:
                return
            last_progress = now
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            if total:
                observer(TranscriptionEvent(
                    "下載音訊", "progress",
                    current=min(100, int(data.get("downloaded_bytes", 0) * 100 / total)),
                    total=100,
                ))

        class Logger:
            def debug(self, message):
                check_cancelled()

            def warning(self, message):
                check_cancelled()
                observer(TranscriptionEvent("下載音訊", "diagnostic", message))

            def error(self, message):
                check_cancelled()
                observer(TranscriptionEvent("下載音訊", "diagnostic", message))

        options = {
            "format": "bestaudio[vcodec=none]",
            "paths": {"home": str(output_dir)},
            "outtmpl": {"default": "%(title).120B [%(id)s].%(ext)s"},
            "windowsfilenames": True,
            "noplaylist": True,
            "extract_flat": "in_playlist",
            "playlistend": 1,
            "overwrites": False,
            "continuedl": True,
            "fixup": "never",
            "socket_timeout": 10,
            "retries": 2,
            "fragment_retries": 2,
            "extractor_retries": 2,
            "js_runtimes": {"deno": {}, "node": {}},
            "quiet": True,
            "noprogress": True,
            "logger": Logger(),
            "progress_hooks": [progress],
        }
        observer(TranscriptionEvent("下載音訊", "started"))
        try:
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=False)
                check_cancelled()
                if not info or info.get("_type", "video") != "video":
                    raise RuntimeError("請使用單一影片網址；暫不支援播放清單。")
                if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                    raise RuntimeError("請等待直播結束後再下載音訊及轉錄。")
                if info.get("vcodec") != "none":
                    raise RuntimeError("來源沒有可用的純音訊格式。")
                result = downloader.process_ie_result(info, download=True)
                check_cancelled()
                path = Path(downloader.prepare_filename(result))
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError("yt-dlp 未產生完整音訊檔。")
                if not path.is_relative_to(output_dir):
                    raise RuntimeError("音訊輸出路徑不在指定資料夾內。")
        except Exception as exc:
            if cancellation.cancelled:
                raise DownloadCancelled() from exc
            raise
        observer(TranscriptionEvent("下載音訊", "completed"))
        return path
