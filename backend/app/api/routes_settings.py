"""Settings API endpoints with strict API key masking."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from app.models.settings import (
    SettingsResponse,
    SettingsUpdateRequest,
    TestAIProviderRequest,
    TestAIProviderResponse,
    TestPixabaySlotRequest,
    TestPixabaySlotResponse,
)
from app.services.pixabay_provider import test_pixabay_slot

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("", response_model=SettingsResponse)
def get_settings(request: Request) -> SettingsResponse:
    """Return local settings with all API keys masked."""
    return request.app.state.settings_store.get_public_settings()


@router.put("", response_model=SettingsResponse)
def update_settings(payload: SettingsUpdateRequest, request: Request) -> SettingsResponse:
    """Update local API keys and model overrides and return masked statuses."""
    return request.app.state.settings_store.update(payload)


@router.post("/test-ai/{slot_id}", response_model=TestAIProviderResponse)
async def test_ai_slot(
    slot_id: str,
    request: Request,
    payload: Optional[TestAIProviderRequest] = Body(default=None),
) -> TestAIProviderResponse:
    """Run a fast live connectivity/key check for one AI provider slot without leaking keys."""
    stored = request.app.state.settings_store.load()
    try:
        return await request.app.state.llm_router.test_slot(
            slot_id,
            settings=stored,
            override=payload,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"AI provider slot '{slot_id}' not found.") from exc


@router.post("/test-pixabay/{slot_id}", response_model=TestPixabaySlotResponse)
async def test_pixabay_key_slot(
    slot_id: str,
    request: Request,
    payload: Optional[TestPixabaySlotRequest] = Body(default=None),
) -> TestPixabaySlotResponse:
    """Run a live connectivity/key check for one Pixabay API key slot without leaking keys."""
    stored = request.app.state.settings_store.load()
    try:
        return await test_pixabay_slot(
            slot_id,
            settings=stored,
            api_key_override=payload.api_key if payload else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Pixabay slot '{slot_id}' not found.") from exc
