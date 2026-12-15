"""Project listing, timeline retrieval/editing, rename, permanent deletion, and schema endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.models.projects import (
    ProjectDeleteResponse,
    ProjectListResponse,
    ProjectRenameRequest,
    ProjectSummary,
)
from app.models.timeline import Timeline, export_timeline_json_schema
from app.storage.project_store import validate_project_id

router = APIRouter(tags=["projects"])


def _require_valid_project_id(project_id: str) -> str:
    try:
        return validate_project_id(project_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/api/projects", response_model=ProjectListResponse)
def list_projects(request: Request) -> ProjectListResponse:
    """Return summaries (including disk_size_bytes and export_count) sorted newest-first."""
    projects = request.app.state.project_store.list_projects()
    return ProjectListResponse(projects=projects)


@router.get("/api/projects/{project_id}/timeline", response_model=Timeline)
def get_project_timeline(project_id: str, request: Request) -> Timeline:
    """Return the assembled timeline.json contract for a completed project."""
    safe_id = _require_valid_project_id(project_id)
    timeline = request.app.state.job_manager.get_timeline(safe_id)
    if timeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{safe_id}' not found.",
        )
    return timeline


@router.put("/api/projects/{project_id}/timeline", response_model=Timeline)
def update_project_timeline(
    project_id: str,
    payload: Timeline,
    request: Request,
) -> Timeline:
    """Validate and atomically save user edits to timeline.json."""
    safe_id = _require_valid_project_id(project_id)
    store = request.app.state.project_store
    existing = store.load_timeline(safe_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{safe_id}' not found.",
        )

    if payload.project.id != safe_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Payload project.id '{payload.project.id}' does not match "
                f"route project_id '{safe_id}'."
            ),
        )

    updated_project = payload.project.model_copy(
        update={
            "created_at": existing.project.created_at,
            "updated_at": datetime.now(timezone.utc),
        }
    )
    updated_timeline = Timeline.model_validate(
        payload.model_copy(update={"project": updated_project}).model_dump(mode="python")
    )
    store.save_timeline(safe_id, updated_timeline)
    return updated_timeline


@router.patch("/api/projects/{project_id}", response_model=ProjectSummary)
def rename_project(
    project_id: str,
    payload: ProjectRenameRequest,
    request: Request,
) -> ProjectSummary:
    """Atomically rename timeline.project.name and updated_at, returning updated ProjectSummary."""
    safe_id = _require_valid_project_id(project_id)
    try:
        updated = request.app.state.project_store.rename_project(safe_id, payload.name)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{safe_id}' not found.",
        )
    return updated


@router.delete("/api/projects/{project_id}", response_model=ProjectDeleteResponse)
def delete_project(project_id: str, request: Request) -> ProjectDeleteResponse:
    """Permanently delete a project, its audio, linked jobs, exports, and ZIP archives from disk."""
    safe_id = _require_valid_project_id(project_id)

    job_manager = request.app.state.job_manager
    export_manager = request.app.state.export_manager
    if job_manager.has_active_job_for_project(safe_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete project '{safe_id}' while a generation job is active.",
        )
    if export_manager.has_active_export_for_project(safe_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete project '{safe_id}' while an export is active.",
        )

    try:
        result = request.app.state.project_store.delete_project(safe_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{safe_id}' not found.",
        )

    freed_bytes, deleted_export_count = result
    job_manager.evict_project(safe_id)
    export_manager.evict_project(safe_id)

    return ProjectDeleteResponse(
        deleted=True,
        project_id=safe_id,
        freed_bytes=freed_bytes,
        deleted_export_count=deleted_export_count,
    )


@router.get("/api/schema/timeline")
def get_timeline_schema() -> dict[str, Any]:
    """Return the canonical Draft 2020-12 JSON Schema for timeline.json."""
    return export_timeline_json_schema()
