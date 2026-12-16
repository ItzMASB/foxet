"""Settings models for multi-slot AI failover, media API keys, pacing sections, and strict masking."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
)
from app.models.timeline import VisualScoringMode

AIProviderType = Literal["gemini", "openrouter", "groq", "ollama"]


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


def default_model_for_provider(
    provider: AIProviderType,
    *,
    gemini_default: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Return the built-in auto-selected model for a provider when slot.model is blank."""
    if provider == "gemini":
        return gemini_default
    if provider == "openrouter":
        return DEFAULT_OPENROUTER_MODEL
    if provider == "groq":
        return DEFAULT_GROQ_MODEL
    return "(auto-detect installed Ollama model)"


class PacingSections(BaseModel):
    """Minute thresholds controlling progressive pacing relaxation across long videos."""

    model_config = ConfigDict(extra="forbid")

    best_until_min: float = Field(default=2.0, gt=0.0)
    better_until_min: float = Field(default=5.0, gt=0.0)
    good_until_min: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def validate_thresholds_order(self) -> PacingSections:
        if not (self.best_until_min <= self.better_until_min <= self.good_until_min):
            raise ValueError(
                "pacing_sections must satisfy best_until_min <= better_until_min <= good_until_min."
            )
        return self


class StoredAIProviderSlot(BaseModel):
    """Persisted configuration for a single prioritized AI slot."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    provider: AIProviderType
    enabled: bool = True
    priority: int = Field(..., ge=1)
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


def default_ai_provider_slots() -> list[StoredAIProviderSlot]:
    """Return the 7 default prioritized AI provider slots."""
    return [
        StoredAIProviderSlot(
            id="gemini_1",
            name="Google Gemini #1",
            provider="gemini",
            enabled=True,
            priority=1,
        ),
        StoredAIProviderSlot(
            id="gemini_2",
            name="Google Gemini #2",
            provider="gemini",
            enabled=True,
            priority=2,
        ),
        StoredAIProviderSlot(
            id="gemini_3",
            name="Google Gemini #3",
            provider="gemini",
            enabled=True,
            priority=3,
        ),
        StoredAIProviderSlot(
            id="gemini_4",
            name="Google Gemini #4",
            provider="gemini",
            enabled=True,
            priority=4,
        ),
        StoredAIProviderSlot(
            id="openrouter",
            name="OpenRouter",
            provider="openrouter",
            enabled=True,
            priority=5,
        ),
        StoredAIProviderSlot(
            id="groq",
            name="Groq",
            provider="groq",
            enabled=True,
            priority=6,
        ),
        StoredAIProviderSlot(
            id="ollama",
            name="Ollama (Local)",
            provider="ollama",
            enabled=False,
            priority=7,
            base_url=DEFAULT_OLLAMA_BASE_URL,
        ),
    ]


class AIProviderSlotUpdate(BaseModel):
    """Partial update payload for one AI provider slot."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: Optional[str] = None
    enabled: Optional[bool] = None
    priority: Optional[int] = Field(default=None, ge=1)
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


class PublicAIProviderSlot(BaseModel):
    """Safe masked AI provider slot representation exposed by GET/PUT /api/settings."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    provider: AIProviderType
    enabled: bool
    priority: int
    configured: bool
    masked_key: Optional[str] = None
    model: Optional[str] = None
    resolved_model: str
    base_url: Optional[str] = None


class TestAIProviderRequest(BaseModel):
    """Optional unsaved overrides when testing connectivity for a specific AI slot."""

    model_config = ConfigDict(extra="forbid")

    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None


class TestAIProviderResponse(BaseModel):
    """Result returned by POST /api/settings/test-ai/{slot_id} without leaking secrets."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    slot_id: str
    provider: AIProviderType
    model: str
    latency_ms: int = Field(..., ge=0)
    message: str


class StoredPixabayKeySlot(BaseModel):
    """Persisted configuration for one prioritized Pixabay API key slot."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    enabled: bool = True
    priority: int = Field(..., ge=1)
    api_key: Optional[str] = None


def default_pixabay_key_slots() -> list[StoredPixabayKeySlot]:
    """Return the default primary Pixabay API key slot."""
    return [
        StoredPixabayKeySlot(
            id="pixabay_1",
            name="Pixabay #1",
            enabled=True,
            priority=1,
        )
    ]


class PixabayKeySlotUpdate(BaseModel):
    """Create/update/delete payload for one Pixabay API key slot."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: Optional[str] = None
    enabled: Optional[bool] = None
    priority: Optional[int] = Field(default=None, ge=1)
    api_key: Optional[str] = None
    delete: bool = False


class PublicPixabayKeySlot(BaseModel):
    """Safe masked Pixabay API key slot representation exposed by GET/PUT /api/settings."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    enabled: bool
    priority: int
    configured: bool
    masked_key: Optional[str] = None


class TestPixabaySlotRequest(BaseModel):
    """Optional unsaved API key override when testing connectivity for a Pixabay slot."""

    model_config = ConfigDict(extra="forbid")

    api_key: Optional[str] = None


class TestPixabaySlotResponse(BaseModel):
    """Result returned by POST /api/settings/test-pixabay/{slot_id} without leaking secrets."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    slot_id: str
    latency_ms: int = Field(..., ge=0)
    message: str


class StoredSettings(BaseModel):
    """On-disk settings schema saved inside local app data config.json."""

    model_config = ConfigDict(extra="ignore")

    coverr_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None
    pixabay_key_slots: list[StoredPixabayKeySlot] = Field(default_factory=default_pixabay_key_slots)
    pexels_api_key: Optional[str] = None
    unsplash_access_key: Optional[str] = None
    smithsonian_api_key: Optional[str] = None
    europeana_api_key: Optional[str] = None
    ai_providers: list[StoredAIProviderSlot] = Field(default_factory=default_ai_provider_slots)
    enable_real_photos: bool = True
    ai_clip_verification: bool = True
    reuse_past_project_media: bool = True
    visual_scoring_mode: Optional[VisualScoringMode] = None
    pacing_sections: PacingSections = Field(default_factory=PacingSections)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_kwargs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        legacy_key = copied.pop("gemini_api_key", None)
        legacy_model = copied.pop("gemini_model", None)
        if legacy_key is not None or legacy_model is not None:
            raw_slots = copied.get("ai_providers")
            if raw_slots is None:
                slots_list = [s.model_dump() for s in default_ai_provider_slots()]
            else:
                slots_list = [
                    s.model_dump() if isinstance(s, StoredAIProviderSlot) else dict(s)
                    for s in raw_slots
                ]
            for slot in slots_list:
                if slot.get("id") == "gemini_1":
                    if legacy_key is not None and str(legacy_key).strip() and not slot.get("api_key"):
                        slot["api_key"] = str(legacy_key).strip()
                        slot["enabled"] = True
                    if legacy_model is not None and str(legacy_model).strip() and not slot.get("model"):
                        slot["model"] = str(legacy_model).strip()
                    break
            copied["ai_providers"] = slots_list

        raw_pixabay = copied.get("pixabay_api_key")
        legacy_pixabay = str(raw_pixabay).strip() if raw_pixabay is not None else ""
        raw_pixabay_slots = copied.get("pixabay_key_slots")
        if raw_pixabay_slots is None:
            pix_slots_list = [s.model_dump() for s in default_pixabay_key_slots()]
        else:
            pix_slots_list = [
                s.model_dump() if isinstance(s, StoredPixabayKeySlot) else dict(s)
                for s in raw_pixabay_slots
            ]
            if not pix_slots_list:
                pix_slots_list = [s.model_dump() for s in default_pixabay_key_slots()]

        if legacy_pixabay:
            has_any_slot_key = any(str(s.get("api_key") or "").strip() for s in pix_slots_list)
            if not has_any_slot_key:
                target_slot = next(
                    (s for s in pix_slots_list if s.get("id") == "pixabay_1"),
                    pix_slots_list[0],
                )
                target_slot["api_key"] = legacy_pixabay
                target_slot["enabled"] = True
        copied["pixabay_key_slots"] = pix_slots_list
        return copied

    @model_validator(mode="after")
    def _sync_pixabay_primary_key(self) -> StoredSettings:
        if not self.pixabay_key_slots:
            self.pixabay_key_slots = default_pixabay_key_slots()
        primary = self.primary_pixabay_slot()
        if primary and primary.api_key and primary.api_key.strip():
            self.pixabay_api_key = primary.api_key.strip()
        else:
            self.pixabay_api_key = None
        return self

    def sorted_ai_slots(self) -> list[StoredAIProviderSlot]:
        return sorted(self.ai_providers, key=lambda slot: slot.priority)

    def sorted_pixabay_slots(self) -> list[StoredPixabayKeySlot]:
        return sorted(self.pixabay_key_slots, key=lambda slot: (slot.priority, slot.id))

    def active_pixabay_slots(self) -> list[StoredPixabayKeySlot]:
        return [
            slot
            for slot in self.sorted_pixabay_slots()
            if slot.enabled and slot.api_key and slot.api_key.strip()
        ]

    def get_slot(self, slot_id: str) -> Optional[StoredAIProviderSlot]:
        for slot in self.ai_providers:
            if slot.id == slot_id:
                return slot
        return None

    def get_pixabay_slot(self, slot_id: str) -> Optional[StoredPixabayKeySlot]:
        for slot in self.pixabay_key_slots:
            if slot.id == slot_id:
                return slot
        return None

    def primary_pixabay_slot(self) -> Optional[StoredPixabayKeySlot]:
        sorted_slots = self.sorted_pixabay_slots()
        for slot in sorted_slots:
            if slot.enabled and slot.api_key and slot.api_key.strip():
                return slot
        for slot in sorted_slots:
            if slot.api_key and slot.api_key.strip():
                return slot
        return sorted_slots[0] if sorted_slots else None

    def primary_gemini_slot(self) -> Optional[StoredAIProviderSlot]:
        gemini_slots = [s for s in self.sorted_ai_slots() if s.provider == "gemini"]
        for slot in gemini_slots:
            if slot.id == "gemini_1":
                return slot
        return gemini_slots[0] if gemini_slots else None

    def all_secret_values(self) -> list[str]:
        secrets: list[str] = []
        for val in (
            self.coverr_api_key,
            self.pixabay_api_key,
            self.pexels_api_key,
            self.unsplash_access_key,
            self.smithsonian_api_key,
            self.europeana_api_key,
        ):
            if val and val.strip():
                secrets.append(val.strip())
        for slot in self.ai_providers:
            if slot.api_key and slot.api_key.strip():
                secrets.append(slot.api_key.strip())
        for pix_slot in self.pixabay_key_slots:
            if pix_slot.api_key and pix_slot.api_key.strip():
                secrets.append(pix_slot.api_key.strip())
        return secrets


class SettingsUpdateRequest(BaseModel):
    """Partial settings update payload. Omitted fields remain unchanged."""

    model_config = ConfigDict(extra="forbid")

    coverr_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None
    pixabay_key_slots: Optional[list[PixabayKeySlotUpdate]] = None
    pexels_api_key: Optional[str] = None
    unsplash_access_key: Optional[str] = None
    smithsonian_api_key: Optional[str] = None
    europeana_api_key: Optional[str] = None
    ai_providers: Optional[list[AIProviderSlotUpdate]] = None
    enable_real_photos: Optional[bool] = None
    ai_clip_verification: Optional[bool] = None
    reuse_past_project_media: Optional[bool] = None
    visual_scoring_mode: Optional[VisualScoringMode] = None
    pacing_sections: Optional[PacingSections] = None
    # Convenience legacy fields mapped onto gemini_1 slot cleanly.
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None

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
    """Masked API key statuses for media and primary Gemini providers."""

    model_config = ConfigDict(extra="forbid")

    coverr: ApiKeyStatus
    pixabay: ApiKeyStatus
    pexels: ApiKeyStatus = Field(default_factory=lambda: ApiKeyStatus(configured=False, masked=None))
    unsplash: ApiKeyStatus = Field(default_factory=lambda: ApiKeyStatus(configured=False, masked=None))
    smithsonian: ApiKeyStatus
    europeana: ApiKeyStatus
    gemini: ApiKeyStatus


class SettingsResponse(BaseModel):
    """Safe GET/PUT /api/settings response with all keys masked."""

    model_config = ConfigDict(extra="forbid")

    keys: SettingsKeysStatus
    pixabay_key_slots: list[PublicPixabayKeySlot] = Field(default_factory=list)
    ai_providers: list[PublicAIProviderSlot] = Field(default_factory=list)
    enable_real_photos: bool = True
    ai_clip_verification: bool = True
    reuse_past_project_media: bool = True
    pacing_sections: PacingSections = Field(default_factory=PacingSections)
    gemini_model: str
    gemini_model_override: Optional[str] = None
    default_gemini_model: str
    available_gemini_models: list[str] = Field(default_factory=list)
    visual_scoring_mode: VisualScoringMode
    visual_scoring_mode_override: Optional[VisualScoringMode] = None
    default_visual_scoring_mode: VisualScoringMode
