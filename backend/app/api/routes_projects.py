"""Project timeline retrieval and versioned schema endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.models.timeline import Timeline, export_timeline_json_schema

router = APIRouter(tags=["projects"])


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


@router.get("/api/schema/timeline")
def get_timeline_schema() -> dict[str, Any]:
    """Return the canonical Draft 2020-12 JSON Schema for timeline.json."""
    return export_timeline_json_schema()
