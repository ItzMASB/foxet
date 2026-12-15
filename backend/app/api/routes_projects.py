"""Project listing, timeline retrieval/editing, and versioned schema endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.models.projects import ProjectListResponse
from app.models.timeline import Timeline, export_timeline_json_schema

router = APIRouter(tags=["projects"])


@router.get("/api/projects", response_model=ProjectListResponse)
def list_projects(request: Request) -> ProjectListResponse:
    """Return lightweight summaries of local projects sorted newest-first."""
    projects = request.app.state.project_store.list_projects()
    return ProjectListResponse(projects=projects)


@router.get("/api/projects/{project_id}/timeline", response_model=Timeline)
def get_project_timeline(project_id: str, request: Request) -> Timeline:
    """Return the assembled timeline.json contract for a completed project."""
    timeline = request.app.state.job_manager.get_timeline(project_id)
    if timeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{project_id}' not found.",
        )
    return timeline


@router.put("/api/projects/{project_id}/timeline", response_model=Timeline)
def update_project_timeline(
    project_id: str,
    payload: Timeline,
    request: Request,
) -> Timeline:
    """Validate and atomically save user edits to timeline.json."""
    store = request.app.state.project_store
    existing = store.load_timeline(project_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{project_id}' not found.",
        )

    if payload.project.id != project_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Payload project.id '{payload.project.id}' does not match "
                f"route project_id '{project_id}'."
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
    store.save_timeline(project_id, updated_timeline)
    return updated_timeline


@router.get("/api/schema/timeline")
def get_timeline_schema() -> dict[str, Any]:
    """Return the canonical Draft 2020-12 JSON Schema for timeline.json."""
    return export_timeline_json_schema()
