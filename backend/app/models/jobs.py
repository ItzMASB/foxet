"""Background job status and step-by-step progress models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.timeline import GenerationSettings

PipelineStepName = Literal[
    "transcribing",
    "pacing",
    "understanding",
    "searching",
    "assembling",
]
StepState = Literal["pending", "in_progress", "completed", "failed"]
JobState = Literal["queued", "running", "completed", "failed"]

PIPELINE_STEPS_ORDER: tuple[PipelineStepName, ...] = (
    "transcribing",
    "pacing",
    "understanding",
    "searching",
    "assembling",
)


class JobStepProgress(BaseModel):
    """Progress state for a single pipeline step."""

    model_config = ConfigDict(extra="forbid")

    name: PipelineStepName
    label: str
    status: StepState = "pending"
    message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class JobStatus(BaseModel):
    """Persisted and polled per-job progress record."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1)
    project_id: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    status: JobState = "queued"
    current_step: Optional[PipelineStepName] = None
    progress_percent: int = Field(default=0, ge=0, le=100)
    eta_seconds: Optional[float] = Field(default=None, ge=0.0)
    stage_completed: Optional[int] = Field(default=None, ge=0)
    stage_total: Optional[int] = Field(default=None, ge=0)
    message: str = "Queued"
    steps: list[JobStepProgress]
    settings: GenerationSettings
    audio_filename: str
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    timeline_ready: bool = False
    timeline_url: Optional[str] = None


class JobCreateResponse(BaseModel):
    """Response returned when a new generation job is queued."""

    model_config = ConfigDict(extra="forbid")

    job: JobStatus
