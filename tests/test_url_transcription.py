"""URL-to-transcript lifecycle, cancellation and failure publication."""
from pathlib import Path
from unittest.mock import Mock

from transcription_runner import TranscriptionBatchReport, TranscriptionRunner
from whisper_transcription import Cancelled, Completed, Failed, TranscriptionRequest


SRT = "1\n00:00:00,000 --> 00:00:01,000\n你好\n世界\n\n2\n00:00:01,000 --> 00:00:02,000\n第二句。\n"


def request(path):
    return TranscriptionRequest(
        source=Path(path), cli_path=Path("whisper-cli"), model_path=Path("model.bin"))


def setup_run(tmp_path):
    audio = tmp_path / "聲音 [id].m4a"
    audio.write_bytes(b"audio")
    downloader = Mock()
    downloader.download.return_value = audio
    transcriber = Mock()

    def transcribe(spec, **_kwargs):
        srt = spec.source.with_suffix(".srt")
        srt.write_text(SRT, encoding="utf-8")
        return Completed(srt)

    transcriber.transcribe.side_effect = transcribe
    presenter = Mock()
    return audio, downloader, transcriber, presenter, TranscriptionRunner(transcriber, presenter)


def test_url_produces_plain_utf8_transcript_and_srt(tmp_path):
    audio, downloader, transcriber, presenter, runner = setup_run(tmp_path)
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)

    assert report == TranscriptionBatchReport(1, 1, 0, False)
    assert audio.with_suffix(".txt").read_text(encoding="utf-8") == "你好\n世界\n第二句。\n"
    assert audio.with_suffix(".srt").read_text(encoding="utf-8") == SRT
    assert audio.read_bytes() == b"audio"
    presenter.audio_downloaded.assert_called_once_with(audio)
    presenter.srt_generated.assert_called_once_with(str(audio), audio.with_suffix(".srt"))
    assert downloader.download.call_args.kwargs["cancellation"] is transcriber.transcribe.call_args.kwargs["cancellation"]
    assert not runner.running
    assert runner.last_report == report
    presenter.finished.assert_called_once_with(stopped=False)


def test_failed_url_does_not_prevent_next_url(tmp_path):
    audio, downloader, _transcriber, presenter, runner = setup_run(tmp_path)
    downloader.download.side_effect = [RuntimeError("unavailable"), audio]
    report = runner.run_urls(
        ["https://example.com/one", "https://example.com/two"], tmp_path, request,
        downloader=downloader)
    assert report == TranscriptionBatchReport(2, 1, 1, False)
    assert audio.with_suffix(".txt").is_file()
    assert "unavailable" in presenter.log.call_args_list[0].args[1]


def test_stop_during_download_does_not_start_whisper_and_next_run_works(tmp_path):
    audio, downloader, transcriber, presenter, runner = setup_run(tmp_path)

    def stop(*_args, **_kwargs):
        runner.stop()
        return audio

    downloader.download.side_effect = stop
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)
    assert report == TranscriptionBatchReport(1, 0, 0, True)
    transcriber.transcribe.assert_not_called()
    assert not audio.with_suffix(".txt").exists()
    presenter.finished.assert_called_once_with(stopped=True)
    assert not runner.running and not runner.stopped

    downloader.download.side_effect = None
    assert runner.run_urls(
        ["https://example.com/one"], tmp_path, request, downloader=downloader).completed == 1


def test_stop_before_run_does_not_download(tmp_path):
    _audio, downloader, transcriber, _presenter, runner = setup_run(tmp_path)
    runner.stop()
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)
    assert report.stopped
    downloader.download.assert_not_called()
    transcriber.transcribe.assert_not_called()


def test_failed_whisper_preserves_audio_and_previous_transcript(tmp_path):
    audio, downloader, transcriber, _presenter, runner = setup_run(tmp_path)
    previous = audio.with_suffix(".txt")
    previous.write_text("舊逐字稿", encoding="utf-8")
    transcriber.transcribe.side_effect = None
    transcriber.transcribe.return_value = Failed("transcribing", "bad model")
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)
    assert (report.completed, report.failed) == (0, 1)
    assert previous.read_text(encoding="utf-8") == "舊逐字稿"
    assert audio.is_file()


def test_whisper_cancellation_does_not_publish_txt(tmp_path):
    audio, downloader, transcriber, _presenter, runner = setup_run(tmp_path)
    transcriber.transcribe.side_effect = None
    transcriber.transcribe.return_value = Cancelled()
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)
    assert report.stopped
    assert not audio.with_suffix(".txt").exists()


def test_skip_existing_srt_still_generates_txt(tmp_path):
    audio, downloader, transcriber, _presenter, runner = setup_run(tmp_path)
    audio.with_suffix(".srt").write_text(SRT, encoding="utf-8")
    report = runner.run_urls(
        ["https://example.com/one"], tmp_path, request,
        downloader=downloader, skip_existing=True)
    assert report.completed == 1
    transcriber.transcribe.assert_not_called()
    assert audio.with_suffix(".txt").read_text(encoding="utf-8") == "你好\n世界\n第二句。\n"


def test_txt_write_failure_is_reported_and_preserves_previous_file(tmp_path, monkeypatch):
    audio, downloader, _transcriber, _presenter, runner = setup_run(tmp_path)
    audio.with_suffix(".txt").write_text("previous", encoding="utf-8")
    monkeypatch.setattr("transcription_runner.atomic_write_text", Mock(side_effect=OSError("disk full")))
    report = runner.run_urls(["https://example.com/one"], tmp_path, request, downloader=downloader)
    assert (report.completed, report.failed) == (0, 1)
    assert audio.with_suffix(".txt").read_text(encoding="utf-8") == "previous"
    assert audio.with_suffix(".srt").is_file()
