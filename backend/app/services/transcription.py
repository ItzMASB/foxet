"""Local audio upload validation and faster-whisper word-level transcription."""

from __future__ import annotations

import gc
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.config import ALLOWED_AUDIO_EXTENSIONS, AppConfig, WhisperRuntimeConfig
from app.models.timeline import TimedWord
from app.services.eta import StageEtaTracker

logger = logging.getLogger("foxet.transcription")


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
    warnings: list[str] = Field(default_factory=list)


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


def _default_batched_pipeline_factory(model: Any) -> Any:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    if isinstance(model, WhisperModel):
        return BatchedInferencePipeline(model=model)
    return None


def _default_cuda_cache_clear() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return
    try:
        if cuda.is_available():
            cuda.empty_cache()
    except Exception:
        pass


class FasterWhisperTranscriber:
    """Hardware-aware wrapper around faster-whisper with batched CUDA, fallback chain, and VRAM release."""

    def __init__(
        self,
        config: AppConfig,
        model_factory: Optional[Callable[..., Any]] = None,
        batched_pipeline_factory: Optional[Callable[[Any], Any]] = None,
        cuda_cache_clear_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self._config = config
        self._model_factory = model_factory or _default_whisper_model_factory
        self._batched_pipeline_factory = batched_pipeline_factory or _default_batched_pipeline_factory
        self._cuda_cache_clear_fn = cuda_cache_clear_fn or _default_cuda_cache_clear
        self._model: Any = None
        self._runtime: Optional[WhisperRuntimeConfig] = None
        self._lock = threading.Lock()

    @property
    def runtime_config(self) -> WhisperRuntimeConfig:
        if self._runtime is None:
            self._runtime = self._config.resolve_whisper_runtime()
        return self._runtime

    def release_model(self) -> None:
        """Unload cached Whisper model weights and free GPU VRAM while preserving runtime metadata."""
        with self._lock:
            model = self._model
            self._model = None
        del model
        gc.collect()
        try:
            self._cuda_cache_clear_fn()
        except Exception:
            pass

    def _get_or_load_model(self, runtime: Optional[WhisperRuntimeConfig] = None) -> Any:
        with self._lock:
            target_runtime = runtime or self._runtime or self._config.resolve_whisper_runtime()
            if self._model is None or self._runtime != target_runtime:
                self._runtime = target_runtime
                self._model = self._model_factory(
                    self._config.whisper_model,
                    device=target_runtime.device,
                    compute_type=target_runtime.compute_type,
                    cpu_threads=target_runtime.cpu_threads,
                )
            return self._model

    def _build_attempt_runtimes(self) -> list[WhisperRuntimeConfig]:
        primary = self._config.resolve_whisper_runtime()
        attempts: list[WhisperRuntimeConfig] = [primary]
        if primary.device == "cuda":
            seen: set[tuple[str, str]] = {(primary.device, primary.compute_type)}
            if not (self._config.whisper_compute_type or "").strip():
                for candidate_type in ("int8_float16", "int8", "float16"):
                    key = ("cuda", candidate_type)
                    if key not in seen:
                        seen.add(key)
                        attempts.append(
                            WhisperRuntimeConfig(
                                device="cuda",
                                compute_type=candidate_type,
                                cpu_threads=primary.cpu_threads,
                            )
                        )
            cpu_key = ("cpu", "int8")
            if cpu_key not in seen:
                attempts.append(
                    WhisperRuntimeConfig(
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=primary.cpu_threads,
                    )
                )
        return attempts

    def transcribe(
        self,
        audio_path: Path,
        *,
        progress_callback: Optional[Callable[[int, int, Optional[float], Optional[str]], None]] = None,
    ) -> TranscriptResult:
        """Transcribe an MP3/WAV file locally with word-level timestamps and guaranteed VRAM cleanup."""
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found at {audio_path}.")

        attempt_runtimes = self._build_attempt_runtimes()
        warnings: list[str] = []
        segments: list[Any] = []
        info: Any = None
        last_exc: Optional[Exception] = None

        try:
            for idx, runtime in enumerate(attempt_runtimes):
                batched: Any = None
                try:
                    model = self._get_or_load_model(runtime)
                    if runtime.device == "cuda":
                        batched = self._batched_pipeline_factory(model)
                        if batched is not None:
                            segments_iter, info = batched.transcribe(
                                str(audio_path),
                                batch_size=8,
                                vad_filter=True,
                                word_timestamps=True,
                            )
                        else:
                            segments_iter, info = model.transcribe(
                                str(audio_path),
                                word_timestamps=True,
                            )
                    else:
                        segments_iter, info = model.transcribe(
                            str(audio_path),
                            word_timestamps=True,
                        )
                    info_duration = float(getattr(info, "duration", 0.0) or 0.0)
                    total_sec_units = max(1, int(round(info_duration))) if info_duration > 0 else 0
                    eta_tracker = (
                        StageEtaTracker(total_items=total_sec_units, min_samples=2)
                        if total_sec_units > 0
                        else None
                    )
                    last_reported_sec = 0
                    collected_segments: list[Any] = []
                    for seg in segments_iter:
                        collected_segments.append(seg)
                        if progress_callback is not None and eta_tracker is not None and total_sec_units > 0:
                            seg_end = min(
                                total_sec_units,
                                max(last_reported_sec, int(round(float(getattr(seg, "end", 0.0) or 0.0)))),
                            )
                            if seg_end > last_reported_sec:
                                delta_sec = seg_end - last_reported_sec
                                last_reported_sec = seg_end
                                eta_sec = eta_tracker.record_completion(delta_sec)
                                progress_callback(
                                    eta_tracker.completed_items,
                                    total_sec_units,
                                    eta_sec,
                                    f"Transcribed {seg_end}s / {total_sec_units}s of voiceover...",
                                )
                    segments = collected_segments
                    last_exc = None
                    break
                except TranscriptionError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    batched = None
                    self.release_model()
                    if idx + 1 < len(attempt_runtimes):
                        next_rt = attempt_runtimes[idx + 1]
                        msg = (
                            f"Whisper {runtime.device} ({runtime.compute_type}) failed ({exc}); "
                            f"automatically falling back to {next_rt.device} ({next_rt.compute_type})."
                        )
                        logger.warning(msg)
                        warnings.append(msg)
                        continue
                    raise TranscriptionError(f"Local Whisper transcription failed: {exc}") from exc
                finally:
                    batched = None
        finally:
            self.release_model()

        if last_exc is not None:
            raise TranscriptionError(f"Local Whisper transcription failed: {last_exc}") from last_exc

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
            warnings=list(dict.fromkeys(warnings)),
        )
