"""Export job, FFmpeg health probe, and encoder benchmark Pydantic models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ResolutionPreset = Literal["1080p", "720p", "360p"]
ExportState = Literal["queued", "running", "completed", "failed", "cancelled"]


class FFmpegHealthReport(BaseModel):
    """Result of the startup or on-demand FFmpeg health probe."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    version: Optional[str] = None
    safe_single_thread: bool = False
    available_h264_encoders: list[str] = Field(default_factory=list)
    diagnostics: str
    checked_at: datetime


class EncoderBenchmarkEntry(BaseModel):
    """Benchmark timing and score for a single H.264 encoder."""

    model_config = ConfigDict(extra="forbid")

    encoder: str = Field(..., min_length=1)
    is_hardware: bool
    clips_per_sec: float = Field(..., gt=0.0)
    effective_score: float = Field(..., gt=0.0)
    elapsed_sec: float = Field(..., gt=0.0)


class EncoderBenchmarkResult(BaseModel):
    """Ranked encoder list cached for 7 days keyed by FFmpeg version + CPU."""

    model_config = ConfigDict(extra="forbid")

    cache_key: str = Field(..., min_length=1)
    ffmpeg_version: str = Field(..., min_length=1)
    cpu: str = Field(..., min_length=1)
    safe_single_thread: bool = False
    from_cache: bool = False
    benchmarked_at: datetime
    expires_at: datetime
    rankings: list[EncoderBenchmarkEntry] = Field(default_factory=list)
    ranked_encoders: list[str] = Field(default_factory=list)
    nvenc_profile: Optional[Literal["turing_hq", "minimal"]] = None
    encoder_errors: dict[str, str] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    """Request body for POST /api/projects/{project_id}/export."""

    model_config = ConfigDict(extra="forbid")

    resolution_preset: ResolutionPreset = "1080p"
    fps: int = Field(default=30, ge=15, le=60)


class ExportStatus(BaseModel):
    """Real-time clip-by-clip export status persisted per export ID."""

    model_config = ConfigDict(extra="forbid")

    export_id: str = Field(..., min_length=1)
    project_id: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    status: ExportState = "queued"
    resolution_preset: ResolutionPreset = "1080p"
    fps: int = 30
    total_clips: int = Field(..., ge=0)
    completed_clips: int = Field(default=0, ge=0)
    failed_clips: int = Field(default=0, ge=0)
    black_filler_count: int = Field(default=0, ge=0)
    progress_percent: int = Field(default=0, ge=0, le=100)
    eta_sec: Optional[float] = Field(default=None, ge=0.0)
    eta_seconds: Optional[float] = Field(default=None, ge=0.0)
    current_scene_id: Optional[str] = None
    active_encoder: Optional[str] = None
    encoder_rankings: list[str] = Field(default_factory=list)
    encoder_failures: dict[str, int] = Field(default_factory=dict)
    dropped_encoders: list[str] = Field(default_factory=list)
    encoder_fallback_reasons: list[str] = Field(default_factory=list)
    output_dir: str = Field(..., min_length=1)
    artifacts: list[str] = Field(default_factory=list)
    zip_ready: bool = False
    zip_path: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class ExportCreateResponse(BaseModel):
    """Response returned when an async export starts."""

    model_config = ConfigDict(extra="forbid")

    export: ExportStatus


class ExportZipResponse(BaseModel):
    """Response returned when an export ZIP archive is built on explicit request."""

    model_config = ConfigDict(extra="forbid")

    export_id: str = Field(..., min_length=1)
    zip_ready: bool
    zip_path: str = Field(..., min_length=1)
    size_bytes: int = Field(..., ge=0)
