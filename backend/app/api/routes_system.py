"""System diagnostics endpoints including FFmpeg startup probe health."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.models.exports import FFmpegHealthReport

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/ffmpeg", response_model=FFmpegHealthReport)
async def get_ffmpeg_health(
    request: Request,
    recheck: bool = Query(default=False),
) -> FFmpegHealthReport:
    """Return cached FFmpeg startup probe status, or re-run the probe when recheck=true."""
    return await request.app.state.export_manager.get_ffmpeg_health(recheck=recheck)
