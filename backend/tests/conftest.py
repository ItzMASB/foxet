"""Shared pytest fixtures using isolated temporary directories and deterministic mocks."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app


def make_silent_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 8000) -> bytes:
    """Create a minimal valid PCM WAV byte buffer in memory."""
    buf = io.BytesIO()
    num_frames = max(1, int(duration_sec * sample_rate))
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def make_mp3_bytes() -> bytes:
    """Create minimal valid MP3 header + MPEG frame bytes."""
    return b"ID3\x03\x00\x00\x00\x00\x00\x00" + (b"\xff\xfb\x90\x00" + b"\x00" * 64) * 4


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    """Provide an AppConfig pointing exclusively to a per-test tmp_path directory."""
    monkeypatch.setenv("FOXET_DATA_DIR", str(tmp_path))
    config = AppConfig(data_dir=tmp_path)
    config.ensure_directories()
    return config


@pytest.fixture
def api_client(isolated_config: AppConfig) -> TestClient:
    """FastAPI TestClient using localhost/127.0.0.1 host headers."""
    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        yield client


def build_fake_whisper_segments(
    words_spec: list[tuple[str, float, float, float]],
    *,
    duration: float,
    language: str = "en",
) -> tuple[list[Any], Any]:
    """Build faster-whisper-compatible segment and TranscriptionInfo stand-ins."""
    word_objs = [
        SimpleNamespace(word=f" {text}", start=start, end=end, probability=prob)
        for text, start, end, prob in words_spec
    ]
    segment = SimpleNamespace(
        text=" ".join(text for text, _, _, _ in words_spec),
        words=word_objs,
    )
    info = SimpleNamespace(duration=duration, language=language)
    return [segment], info
