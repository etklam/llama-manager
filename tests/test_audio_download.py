"""Exercise yt-dlp's real format selection against a local audio server."""
import functools
import threading
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yt_dlp
from yt_dlp.extractor.common import InfoExtractor

from audio_download import AudioDownloader, DownloadCancelled, parse_urls
from whisper_transcription import CancellationToken


@pytest.fixture
def audio_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    with wave.open(str(source / "audio.wav"), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000)
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(source)))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    class AudioFixtureIE(InfoExtractor):
        _VALID_URL = r"https://audio-fixture.invalid/(?P<id>\w+)"

        def _real_extract(self, url):
            item = self._match_id(url)
            if item == "playlist":
                return self.playlist_result([
                    self.url_result("https://audio-fixture.invalid/single", AudioFixtureIE)
                ], "playlist")
            formats = [{
                "format_id": "video", "ext": "mp4",
                "url": base_url + "/video.mp4", "vcodec": "h264",
                "acodec": "aac", "tbr": 9999,
            }]
            if item != "video":
                formats.append({
                    "format_id": "audio", "ext": "wav",
                    "url": base_url + "/audio.wav", "vcodec": "none",
                    "acodec": "pcm_s16le", "abr": 256,
                })
            return {
                "id": "fixture-id", "title": "聲音.標題 / test",
                "formats": formats, "is_live": item == "live",
            }

    real_downloader = yt_dlp.YoutubeDL
    options_seen = []

    def factory(options):
        options_seen.append(options)
        instance = real_downloader(options, auto_init=False)
        instance.add_info_extractor(AudioFixtureIE())
        return instance

    monkeypatch.setattr(yt_dlp, "YoutubeDL", factory)
    try:
        yield source / "audio.wav", requests, options_seen
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def test_parse_urls_validates_and_deduplicates():
    assert parse_urls("\n https://youtu.be/one \nhttps://youtu.be/one\nhttps://example.com/two\n") == [
        "https://youtu.be/one", "https://example.com/two"]


@pytest.mark.parametrize("text", ["not a url", "file:///tmp/audio.wav", "https:///missing-host"])
def test_parse_urls_rejects_invalid_sources(text):
    with pytest.raises(ValueError):
        parse_urls(text)


def test_downloads_only_audio_and_reuses_existing_file(audio_source, tmp_path):
    source, requests, options = audio_source
    destination = tmp_path / "含空格 100% 音訊"
    events = []
    downloader = AudioDownloader()
    result = downloader.download(
        "https://audio-fixture.invalid/single", destination,
        cancellation=CancellationToken(), emit=events.append)

    assert result.parent == destination.resolve()
    assert result.suffix == ".wav"
    assert result.read_bytes() == source.read_bytes()
    assert "fixture-id" in result.name
    assert requests == ["/audio.wav"]
    assert options[0]["format"] == "bestaudio[vcodec=none]"
    assert any(event.kind == "progress" for event in events)
    assert events[-1].kind == "completed"

    again = downloader.download(
        "https://audio-fixture.invalid/single", destination,
        cancellation=CancellationToken())
    assert again == result
    assert requests == ["/audio.wav"]


@pytest.mark.parametrize("item", ["video", "playlist", "live"])
def test_rejects_sources_without_downloading_video(item, audio_source, tmp_path):
    _source, requests, _options = audio_source
    with pytest.raises((RuntimeError, yt_dlp.utils.DownloadError)):
        AudioDownloader().download(
            f"https://audio-fixture.invalid/{item}", tmp_path / "downloads",
            cancellation=CancellationToken())
    assert requests == []


def test_cancelled_before_start_never_creates_downloader(audio_source, tmp_path):
    _source, requests, options = audio_source
    cancellation = CancellationToken()
    cancellation.cancel()
    with pytest.raises(DownloadCancelled):
        AudioDownloader().download(
            "https://audio-fixture.invalid/single", tmp_path / "downloads",
            cancellation=cancellation)
    assert requests == options == []


def test_cancellation_during_download_is_reported(audio_source, tmp_path):
    cancellation = CancellationToken()

    def cancel_on_progress(event):
        if event.kind == "progress":
            cancellation.cancel()

    with pytest.raises(DownloadCancelled):
        AudioDownloader().download(
            "https://audio-fixture.invalid/single", tmp_path / "downloads",
            cancellation=cancellation, emit=cancel_on_progress)
