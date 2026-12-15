"""Settings models and strict API key masking helpers."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.timeline import VisualScoringMode


def mask_api_key(key: Optional[str]) -> Optional[str]:
    """Mask an API key so raw secrets are never returned over HTTP."""
    if key is None:
        return None
    stripped = key.strip()
    if not stripped:
        return None
    if len(stripped) <= 4:
        return "••••"
    if len(stripped) <= 8:
        return f"••••{stripped[-2:]}"
    return f"••••••••{stripped[-4:]}"


class StoredSettings(BaseModel):
    """On-disk settings schema saved inside local app data config.json."""

    model_config = ConfigDict(extra="forbid")

    pexels_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    visual_scoring_mode: Optional[VisualScoringMode] = None


class SettingsUpdateRequest(BaseModel):
    """Partial settings update payload. Omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    pexels_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    visual_scoring_mode: Optional[VisualScoringMode] = None

    @field_validator("visual_scoring_mode", mode="before")
    @classmethod
    def _normalize_blank_mode(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class ApiKeyStatus(BaseModel):
    """Public masked representation of a single API key."""

    model_config = ConfigDict(extra="forbid")

    configured: bool
    masked: Optional[str] = None


class SettingsKeysStatus(BaseModel):
    """Masked API key statuses for all supported providers."""

    model_config = ConfigDict(extra="forbid")

    pexels: ApiKeyStatus
    pixabay: ApiKeyStatus
    gemini: ApiKeyStatus


class SettingsResponse(BaseModel):
    """Safe GET/PUT /api/settings response with all keys masked."""

    model_config = ConfigDict(extra="forbid")

    keys: SettingsKeysStatus
    gemini_model: str
    gemini_model_override: Optional[str] = None
    default_gemini_model: str
    available_gemini_models: list[str] = Field(default_factory=list)
    visual_scoring_mode: VisualScoringMode
    visual_scoring_mode_override: Optional[VisualScoringMode] = None
    default_visual_scoring_mode: VisualScoringMode
