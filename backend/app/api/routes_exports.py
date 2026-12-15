"""Asynchronous export creation, polling, cancellation, and explicit ZIP build routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request, status

from app.models.exports import (
    ExportCreateResponse,
    ExportRequest,
    ExportStatus,
    ExportZipResponse,
)
from app.services.export_engine import ExportConflictError, ExportStateError

router = APIRouter(tags=["exports"])


@router.post(
    "/api/projects/{project_id}/export",
    response_model=ExportCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_project_export(
    project_id: str,
    request: Request,
    payload: Optional[ExportRequest] = Body(default=None),
) -> ExportCreateResponse:
    """Start an asynchronous export job for a completed project timeline."""
    export_req = payload or ExportRequest()
    try:
        export_status = request.app.state.export_manager.start_export(
            project_id, export_req
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ExportConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return ExportCreateResponse(export=export_status)


@router.get("/api/exports/{export_id}", response_model=ExportStatus)
def get_export_status(export_id: str, request: Request) -> ExportStatus:
    """Fetch real-time clip-by-clip progress and ETA for an export ID."""
    export_status = request.app.state.export_manager.get_export(export_id)
    if export_status is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Export '{export_id}' not found.",
        )
    return export_status


@router.post("/api/exports/{export_id}/cancel", response_model=ExportStatus)
def cancel_export(export_id: str, request: Request) -> ExportStatus:
    """Cancel an active export and terminate any running FFmpeg process."""
    export_status = request.app.state.export_manager.cancel_export(export_id)
    if export_status is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Export '{export_id}' not found.",
        )
    return export_status


@router.post("/api/exports/{export_id}/zip", response_model=ExportZipResponse)
def build_export_zip(export_id: str, request: Request) -> ExportZipResponse:
    """Build a ZIP archive of a completed export folder strictly on explicit request."""
    try:
        return request.app.state.export_manager.build_zip(export_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ExportStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
