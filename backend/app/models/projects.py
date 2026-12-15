"""Project summary list and sanitized system diagnostics Pydantic models."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.exports import ExportState, FFmpegHealthReport
from app.models.jobs import JobState
from app.models.timeline import VideoFormat, VisualScoringMode


class ProjectSummary(BaseModel):
    """Lightweight summary of a local project for reopening in the Editor."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    created_at: datetime
    updated_at: datetime
    duration_sec: float = Field(..., gt=0.0)
    scene_count: int = Field(..., ge=0)
    real_photo_count: int = Field(default=0, ge=0)
    needs_review_count: int = Field(default=0, ge=0)
    format: VideoFormat
    latest_export_id: Optional[str] = None
    latest_export_status: Optional[ExportState] = None


class ProjectListResponse(BaseModel):
    """Response returned by GET /api/projects."""

    model_config = ConfigDict(extra="forbid")

    projects: list[ProjectSummary] = Field(default_factory=list)


class DiagnosticsJobEntry(BaseModel):
    """Sanitized recent generation job status."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    project_id: str
    status: JobState
    progress_percent: int
    updated_at: datetime
    error: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class DiagnosticsExportEntry(BaseModel):
    """Sanitized recent export job status."""

    model_config = ConfigDict(extra="forbid")

    export_id: str
    project_id: str
    status: ExportState
    completed_clips: int
    total_clips: int
    black_filler_count: int
    active_encoder: Optional[str] = None
    updated_at: datetime
    error: Optional[str] = None


class DiagnosticsSettingsSummary(BaseModel):
    """Boolean-only configuration status without raw or masked API keys."""

    model_config = ConfigDict(extra="forbid")

    coverr_configured: bool
    pixabay_configured: bool
    smithsonian_configured: bool
    europeana_configured: bool
    gemini_configured: bool
    ai_providers_configured: int
    enable_real_photos: bool
    ai_clip_verification: bool
    gemini_model: str
    visual_scoring_mode: VisualScoringMode


class DiagnosticsResponse(BaseModel):
    """Sanitized diagnostics report guaranteed to contain zero API keys."""

    model_config = ConfigDict(extra="forbid")

    foxet_version: str
    schema_version: str
    generated_at: datetime
    os_info: str
    python_version: str
    ffmpeg: FFmpegHealthReport
    ranked_encoders: list[str] = Field(default_factory=list)
    settings_summary: DiagnosticsSettingsSummary
    recent_jobs: list[DiagnosticsJobEntry] = Field(default_factory=list)
    recent_exports: list[DiagnosticsExportEntry] = Field(default_factory=list)
    plain_text: str
