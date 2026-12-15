"""Core pipeline and export services for Foxet."""

from app.services.coverr_provider import CoverrQuotaExceededError
from app.services.diagnostics import build_sanitized_diagnostics, scrub_secrets
from app.services.export_engine import ExportConflictError, ExportManager, ExportStateError
from app.services.ffmpeg_probe import (
    EncoderSession,
    benchmark_h264_encoders,
    build_subprocess_kwargs,
    probe_ffmpeg_health,
)
from app.services.licensing import is_commercial_safe_license, normalize_commercial_license
from app.services.llm_router import (
    LLMRouter,
    LLMRouterError,
    LLMRouterSession,
    NoVisionSlotAvailableError,
)
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene, pace_words_into_scenes
from app.services.pipeline import JobManager
from app.services.story import (
    StoryService,
    detect_real_photo_entity,
    extract_local_visual_queries,
)
from app.services.transcription import (
    FasterWhisperTranscriber,
    TranscriptResult,
    TranscriptionError,
    validate_audio_upload,
)
from app.services.visual_judge import VisualJudge, VisualScoringUnavailableError

__all__ = [
    "CoverrQuotaExceededError",
    "EncoderSession",
    "ExportConflictError",
    "ExportManager",
    "ExportStateError",
    "FasterWhisperTranscriber",
    "JobManager",
    "LLMRouter",
    "LLMRouterError",
    "LLMRouterSession",
    "MediaSearchService",
    "NoVisionSlotAvailableError",
    "PacedScene",
    "StoryService",
    "TranscriptResult",
    "TranscriptionError",
    "VisualJudge",
    "VisualScoringUnavailableError",
    "benchmark_h264_encoders",
    "build_sanitized_diagnostics",
    "build_subprocess_kwargs",
    "detect_real_photo_entity",
    "extract_local_visual_queries",
    "is_commercial_safe_license",
    "normalize_commercial_license",
    "pace_words_into_scenes",
    "probe_ffmpeg_health",
    "scrub_secrets",
    "validate_audio_upload",
]
