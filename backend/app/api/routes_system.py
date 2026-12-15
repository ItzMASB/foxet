"""System diagnostics endpoints including FFmpeg probe health and sanitized diagnostics."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import PlainTextResponse

from app.models.exports import FFmpegHealthReport
from app.models.projects import DiagnosticsResponse
from app.services.diagnostics import build_sanitized_diagnostics

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/ffmpeg", response_model=FFmpegHealthReport)
async def get_ffmpeg_health(
    request: Request,
    recheck: bool = Query(default=False),
) -> FFmpegHealthReport:
    """Return cached FFmpeg startup probe status, or re-run the probe when recheck=true."""
    return await request.app.state.export_manager.get_ffmpeg_health(recheck=recheck)


@router.get("/diagnostics", response_model=DiagnosticsResponse)
async def get_system_diagnostics(
    request: Request,
    format: Literal["json", "text"] = Query(default="json"),
):
    """Return sanitized system diagnostics (JSON or plain text) containing zero API keys."""
    report = await build_sanitized_diagnostics(
        config=request.app.state.config,
        settings_store=request.app.state.settings_store,
        project_store=request.app.state.project_store,
        export_manager=request.app.state.export_manager,
    )
    if format == "text":
        return PlainTextResponse(
            content=report.plain_text,
            media_type="text/plain; charset=utf-8",
        )
    return report
