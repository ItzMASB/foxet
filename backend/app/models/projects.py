"""Project summary list and sanitized system diagnostics Pydantic models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.exports import ExportState, FFmpegHealthReport
from app.models.jobs import JobState
from app.models.timeline import (
    MediaClip,
    MediaProvider,
    PreferredMediaType,
    Scene,
    Timeline,
    VideoFormat,
    VisualScoringMode,
)


class ProjectSummary(BaseModel):
    """Lightweight summary of a local project for browsing, disk inspection, and reopening."""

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
    export_count: int = Field(default=0, ge=0)
    disk_size_bytes: int = Field(default=0, ge=0)
    latest_export_zip_ready: bool = False
    latest_zip_export_id: Optional[str] = None


class ProjectListResponse(BaseModel):
    """Response returned by GET /api/projects."""

    model_config = ConfigDict(extra="forbid")

    projects: list[ProjectSummary] = Field(default_factory=list)


class ProjectRenameRequest(BaseModel):
    """Request payload for PATCH /api/projects/{project_id}."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=200)

    @field_validator("name")
    @classmethod
    def _validate_non_empty_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Project name must not be empty or whitespace.")
        return trimmed


class ProjectDeleteResponse(BaseModel):
    """Response returned by DELETE /api/projects/{project_id}."""

    model_config = ConfigDict(extra="forbid")

    deleted: Literal[True] = True
    project_id: str
    freed_bytes: int = Field(..., ge=0)
    deleted_export_count: int = Field(..., ge=0)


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
    dropped_encoders: list[str] = Field(default_factory=list)
    encoder_fallback_reasons: list[str] = Field(default_factory=list)
    updated_at: datetime
    error: Optional[str] = None


class DiagnosticsSettingsSummary(BaseModel):
    """Boolean-only configuration status without raw or masked API keys."""

    model_config = ConfigDict(extra="forbid")

    coverr_configured: bool
    pixabay_configured: bool
    pexels_configured: bool = False
    unsplash_configured: bool = False
    smithsonian_configured: bool
    europeana_configured: bool
    gemini_configured: bool
    ai_providers_configured: int
    enable_real_photos: bool
    ai_clip_verification: bool
    reuse_past_project_media: bool = True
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
    nvenc_profile: Optional[str] = None
    encoder_errors: dict[str, str] = Field(default_factory=dict)
    settings_summary: DiagnosticsSettingsSummary
    recent_jobs: list[DiagnosticsJobEntry] = Field(default_factory=list)
    recent_exports: list[DiagnosticsExportEntry] = Field(default_factory=list)
    plain_text: str


ProviderHealthStatus = Literal["green", "amber", "red", "not_configured"]


class ProviderHealthItem(BaseModel):
    """Sanitized status pill entry for a stock, archive, or AI provider."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    status: ProviderHealthStatus
    configured: bool
    enabled: bool = True
    latency_ms: Optional[int] = Field(default=None, ge=0)
    message: str


class ProvidersHealthResponse(BaseModel):
    """Live/config health status summary across core Foxet providers."""

    model_config = ConfigDict(extra="forbid")

    checked_at: datetime
    live: bool = False
    providers: list[ProviderHealthItem] = Field(default_factory=list)


class SceneCustomSearchRequest(BaseModel):
    """Query payload for POST /api/projects/{project_id}/scenes/{scene_id}/search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=200)

    @field_validator("query")
    @classmethod
    def _validate_non_empty_query(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Search query must not be empty.")
        return trimmed


class SceneCustomSearchResponse(BaseModel):
    """Scored candidate clips returned by custom single-scene search."""

    model_config = ConfigDict(extra="forbid")

    project_id: str
    scene_id: str
    query: str
    candidates: list[MediaClip] = Field(default_factory=list)
    providers_queried: list[MediaProvider] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SceneUploadClipResponse(BaseModel):
    """Response returned after attaching a local user clip to a scene."""

    model_config = ConfigDict(extra="forbid")

    timeline: Timeline
    scene: Scene
    uploaded_clip: MediaClip


class RerollWeakResponse(BaseModel):
    """Response returned after regenerating queries and media only for flagged/weak scenes."""

    model_config = ConfigDict(extra="forbid")

    timeline: Timeline
    rerolled_scene_ids: list[str] = Field(default_factory=list)
    improved_count: int = Field(default=0, ge=0)
    remaining_weak_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class SceneBlueprintScene(BaseModel):
    """Compact blueprint representation of one paced scene."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    scene_index: int = Field(..., ge=0)
    start_sec: float
    end_sec: float
    duration_sec: float
    spoken_line: str
    preferred_media_type: PreferredMediaType = "video"
    primary_query: str = Field(..., min_length=1)
    metaphor_query: Optional[str] = None
    broad_query: Optional[str] = None
    entity_focus: Optional[str] = None
    needs_review: bool = False
    low_confidence: bool = False


class SceneBlueprintExportResponse(BaseModel):
    """Exported scene blueprint JSON with pasteable prompt for Gemini / external refinement."""

    model_config = ConfigDict(extra="forbid")

    project_id: str
    project_name: str
    story_theme: Optional[str] = None
    paste_prompt: str
    scenes: list[SceneBlueprintScene] = Field(default_factory=list)


class SceneBlueprintImportScene(BaseModel):
    """Single scene update entry imported back into a project."""

    model_config = ConfigDict(extra="ignore")

    scene_id: Optional[str] = None
    scene_index: Optional[int] = None
    preferred_media_type: Optional[PreferredMediaType] = None
    primary_query: Optional[str] = None
    visual_query: Optional[str] = None
    metaphor_query: Optional[str] = None
    broad_query: Optional[str] = None
    entity_focus: Optional[str] = None


class SceneBlueprintImportRequest(BaseModel):
    """Import payload from edited Scene Blueprint JSON."""

    model_config = ConfigDict(extra="ignore")

    story_theme: Optional[str] = None
    scenes: list[SceneBlueprintImportScene] = Field(..., min_length=1)
    reroll_after_import: bool = True


class SceneBlueprintImportResponse(BaseModel):
    """Result after importing a Scene Blueprint into timeline.json."""

    model_config = ConfigDict(extra="forbid")

    timeline: Timeline
    updated_scene_ids: list[str] = Field(default_factory=list)
    rerolled_scene_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
