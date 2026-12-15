"""Settings API endpoints with strict API key masking."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.models.settings import SettingsResponse, SettingsUpdateRequest

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=SettingsResponse)
def get_settings(request: Request) -> SettingsResponse:
    """Return local settings with all API keys masked."""
    return request.app.state.settings_store.get_public_settings()


@router.put("", response_model=SettingsResponse)
def update_settings(payload: SettingsUpdateRequest, request: Request) -> SettingsResponse:
    """Update local API keys and model overrides and return masked statuses."""
    return request.app.state.settings_store.update(payload)
