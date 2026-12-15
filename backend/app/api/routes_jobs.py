"""Asynchronous generation job submission and polling routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from app.models.jobs import JobCreateResponse, JobStatus
from app.models.timeline import GenerationSettings, HookMode, PaceMode, VideoFormat
from app.services.transcription import validate_audio_upload

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", response_model=JobCreateResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    request: Request,
    audio: UploadFile = File(...),
    format: VideoFormat = Form("16:9"),
    pace: PaceMode = Form("balanced"),
    hook: HookMode = Form("punchy_30s"),
    project_name: Optional[str] = Form(None),
) -> JobCreateResponse:
    """Accept an MP3/WAV upload and queue an asynchronous timeline generation job."""
    audio_bytes = await audio.read()
    filename = audio.filename or "voiceover.wav"
    try:
        audio_ext = validate_audio_upload(filename, audio_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    settings = GenerationSettings(format=format, pace=pace, hook=hook)
    job = request.app.state.job_manager.submit_job(
        audio_filename=filename,
        audio_ext=audio_ext,
        audio_bytes=audio_bytes,
        settings=settings,
        project_name=project_name,
    )
    return JobCreateResponse(job=job)


@router.get("/{job_id}", response_model=JobStatus)
def get_job_status(job_id: str, request: Request) -> JobStatus:
    """Fetch real-time step-by-step progress status for a job ID."""
    job = request.app.state.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return job
