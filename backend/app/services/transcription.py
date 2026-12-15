"""Local audio upload validation and faster-whisper word-level transcription."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import ALLOWED_AUDIO_EXTENSIONS, AppConfig, WhisperRuntimeConfig
from app.models.timeline import TimedWord


class TranscriptionError(RuntimeError):
    """Raised when audio validation or local transcription fails."""


class TranscriptResult(BaseModel):
    """Normalized word-level transcription output."""

    model_config = ConfigDict(extra="forbid")

    text: str
    words: list[TimedWord] = Field(default_factory=list)
    duration_sec: float = Field(..., gt=0.0)
    language: Optional[str] = None
    whisper_model: str


def _looks_like_mp3(data: bytes) -> bool:
    if data.startswith(b"ID3"):
        return True
    scan_limit = min(len(data) - 1, 4096)
    for i in range(max(0, scan_limit)):
        b1 = data[i]
        b2 = data[i + 1]
        # MPEG audio frame sync: 11 set bits (0xFF followed by 0xE0 mask),
        # valid MPEG version (!= 01) and valid layer (!= 00).
        if b1 == 0xFF and (b2 & 0xE0) == 0xE0 and (b2 & 0x18) != 0x08 and (b2 & 0x06) != 0x00:
            return True
    return False


def _looks_like_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def validate_audio_upload(filename: Optional[str], data: bytes) -> str:
    """Validate an uploaded MP3 or WAV audio file and return its normalized extension."""
    if not filename or not filename.strip():
        raise ValueError("Uploaded audio filename is required.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext or 'unknown'}'. Only .mp3 and .wav files are supported."
        )

    if not data:
        raise ValueError("Uploaded audio file is empty.")

    if ext == ".wav" and not _looks_like_wav(data):
        raise ValueError("Invalid WAV file header (expected RIFF/WAVE container).")

    if ext == ".mp3" and not _looks_like_mp3(data):
        raise ValueError("Invalid MP3 file header (expected ID3 tag or MPEG audio frame sync).")

    return ext


def _default_whisper_model_factory(
    model_size: str,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )


class FasterWhisperTranscriber:
    """Hardware-aware wrapper around faster-whisper with word_timestamps=True."""

    def __init__(
        self,
        config: AppConfig,
        model_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._config = config
        self._model_factory = model_factory or _default_whisper_model_factory
        self._model: Any = None
        self._runtime: Optional[WhisperRuntimeConfig] = None
        self._lock = threading.Lock()

    @property
    def runtime_config(self) -> WhisperRuntimeConfig:
        if self._runtime is None:
            self._runtime = self._config.resolve_whisper_runtime()
        return self._runtime

    def _get_or_load_model(self) -> Any:
        with self._lock:
            if self._model is None:
                runtime = self._config.resolve_whisper_runtime()
                self._runtime = runtime
                self._model = self._model_factory(
                    self._config.whisper_model,
                    device=runtime.device,
                    compute_type=runtime.compute_type,
                    cpu_threads=runtime.cpu_threads,
                )
            return self._model

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        """Transcribe an MP3/WAV file locally with word-level timestamps."""
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found at {audio_path}.")

        try:
            model = self._get_or_load_model()
            segments_iter, info = model.transcribe(str(audio_path), word_timestamps=True)
            segments = list(segments_iter)
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Local Whisper transcription failed: {exc}") from exc

        words: list[TimedWord] = []
        segment_texts: list[str] = []

        for segment in segments:
            seg_text = (getattr(segment, "text", "") or "").strip()
            if seg_text:
                segment_texts.append(seg_text)

            raw_words = getattr(segment, "words", None) or []
            for raw_word in raw_words:
                token = (getattr(raw_word, "word", "") or "").strip()
                if not token:
                    continue
                start_val = max(0.0, float(getattr(raw_word, "start", 0.0)))
                end_val = max(start_val, float(getattr(raw_word, "end", start_val)))
                prob = getattr(raw_word, "probability", None)
                confidence: Optional[float] = None
                if prob is not None:
                    confidence = round(min(1.0, max(0.0, float(prob))), 4)
                words.append(
                    TimedWord(
                        word=token,
                        start_sec=round(start_val, 3),
                        end_sec=round(end_val, 3),
                        confidence=confidence,
                    )
                )

        if not words:
            raise TranscriptionError(
                "No spoken words with timestamps were detected in the audio track."
            )

        full_text = " ".join(segment_texts).strip()
        if not full_text:
            full_text = " ".join(w.word for w in words)

        info_duration = float(getattr(info, "duration", 0.0) or 0.0)
        duration_sec = round(max(info_duration, words[-1].end_sec, 0.05), 3)
        language = getattr(info, "language", None)

        return TranscriptResult(
            text=full_text,
            words=words,
            duration_sec=duration_sec,
            language=language,
            whisper_model=self._config.whisper_model,
        )
