"""Tests for local audio validation and hardware-aware faster-whisper transcription."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AppConfig, resolve_whisper_runtime
from app.services.transcription import (
    FasterWhisperTranscriber,
    TranscriptionError,
    validate_audio_upload,
)
from tests.conftest import (
    build_fake_whisper_segments,
    make_mp3_bytes,
    make_silent_wav_bytes,
)


def test_validate_audio_upload_accepts_wav_and_mp3_and_rejects_bad_files() -> None:
    assert validate_audio_upload("track.wav", make_silent_wav_bytes()) == ".wav"
    assert validate_audio_upload("TRACK.MP3", make_mp3_bytes()) == ".mp3"

    with pytest.raises(ValueError, match="Only .mp3 and .wav"):
        validate_audio_upload("video.mp4", b"ftypisom")

    with pytest.raises(ValueError, match="empty"):
        validate_audio_upload("empty.wav", b"")

    with pytest.raises(ValueError, match="Invalid WAV"):
        validate_audio_upload("fake.wav", b"not-a-wav-file-at-all")

    with pytest.raises(ValueError, match="Invalid MP3"):
        validate_audio_upload("fake.mp3", b"plain-text-not-mp3")


def test_resolve_whisper_runtime_hardware_aware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOXET_WHISPER_DEVICE", raising=False)
    monkeypatch.delenv("FOXET_WHISPER_COMPUTE_TYPE", raising=False)
    monkeypatch.delenv("FOXET_WHISPER_CPU_THREADS", raising=False)

    monkeypatch.setattr("app.config.is_cuda_available", lambda: False)
    monkeypatch.setattr("app.config.detect_available_cpu_threads", lambda: 12)
    cpu_cfg = resolve_whisper_runtime(device="auto")
    assert cpu_cfg.device == "cpu"
    assert cpu_cfg.compute_type == "int8"
    assert cpu_cfg.cpu_threads == 12

    monkeypatch.setattr("app.config.is_cuda_available", lambda: True)
    cuda_cfg = resolve_whisper_runtime(device="auto")
    assert cuda_cfg.device == "cuda"
    assert cuda_cfg.compute_type in {"int8_float16", "float16"}
    assert cuda_cfg.cpu_threads == 12


def test_transcriber_passes_hardware_config_and_word_timestamps_true(
    isolated_config: AppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.config.is_cuda_available", lambda: False)
    monkeypatch.setattr("app.config.detect_available_cpu_threads", lambda: 6)

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(make_silent_wav_bytes(duration_sec=2.0))

    recorded_init: dict[str, object] = {}
    recorded_transcribe: dict[str, object] = {}

    class FakeModel:
        def transcribe(self, path: str, **kwargs):
            recorded_transcribe["path"] = path
            recorded_transcribe["kwargs"] = kwargs
            return build_fake_whisper_segments(
                [
                    ("Hello", 0.0, 0.45, 0.99),
                    ("world.", 0.5, 1.1, 0.95),
                ],
                duration=2.0,
                language="en",
            )

    def fake_factory(model_size: str, *, device: str, compute_type: str, cpu_threads: int):
        recorded_init.update(
            {
                "model_size": model_size,
                "device": device,
                "compute_type": compute_type,
                "cpu_threads": cpu_threads,
            }
        )
        return FakeModel()

    transcriber = FasterWhisperTranscriber(isolated_config, model_factory=fake_factory)
    result = transcriber.transcribe(audio_path)

    assert recorded_init == {
        "model_size": "base",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 6,
    }
    assert recorded_transcribe["path"] == str(audio_path)
    assert recorded_transcribe["kwargs"]["word_timestamps"] is True
    assert result.text == "Hello world."
    assert len(result.words) == 2
    assert result.words[0].word == "Hello"
    assert result.words[1].end_sec == 1.1
    assert result.duration_sec == 2.0
    assert result.language == "en"


def test_transcriber_raises_when_no_words_detected(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "silence.wav"
    audio_path.write_bytes(make_silent_wav_bytes())

    class SilentModel:
        def transcribe(self, _path: str, **_kwargs):
            return [], type("Info", (), {"duration": 1.0, "language": "en"})()

    transcriber = FasterWhisperTranscriber(
        isolated_config,
        model_factory=lambda *_, **__: SilentModel(),
    )
    with pytest.raises(TranscriptionError, match="No spoken words"):
        transcriber.transcribe(audio_path)
