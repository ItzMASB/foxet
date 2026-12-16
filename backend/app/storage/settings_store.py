"""Local config.json persistence with atomic writes, legacy migration, and strict masking."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from app.config import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_OLLAMA_BASE_URL,
    AppConfig,
)
from app.models.settings import (
    ApiKeyStatus,
    PublicAIProviderSlot,
    PublicPixabayKeySlot,
    SettingsKeysStatus,
    SettingsResponse,
    SettingsUpdateRequest,
    StoredAIProviderSlot,
    StoredPixabayKeySlot,
    StoredSettings,
    default_ai_provider_slots,
    default_model_for_provider,
    default_pixabay_key_slots,
    mask_api_key,
)


def _chmod_owner_only(path: Path) -> None:
    """Restrict config file permissions to the current user on POSIX platforms."""
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _normalize_optional_value(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _ensure_all_default_slots(raw_slots: list[StoredAIProviderSlot]) -> list[StoredAIProviderSlot]:
    by_id: dict[str, StoredAIProviderSlot] = {}
    for slot in raw_slots:
        by_id[slot.id] = slot

    merged: list[StoredAIProviderSlot] = []
    for default_slot in default_ai_provider_slots():
        existing = by_id.pop(default_slot.id, None)
        if existing is not None:
            merged.append(existing)
        else:
            merged.append(default_slot)

    # Preserve any additional custom slots if present.
    merged.extend(by_id.values())
    merged.sort(key=lambda s: s.priority)
    return merged


def _ensure_pixabay_slots(raw_slots: list[StoredPixabayKeySlot]) -> list[StoredPixabayKeySlot]:
    by_id: dict[str, StoredPixabayKeySlot] = {}
    for slot in raw_slots:
        by_id[slot.id] = slot
    if not by_id:
        return default_pixabay_key_slots()
    slots = sorted(by_id.values(), key=lambda s: (s.priority, s.id))
    return [
        slot.model_copy(update={"priority": index})
        for index, slot in enumerate(slots, start=1)
    ]


class SettingsStore:
    """Thread-safe local storage for prioritized AI slots, Pixabay key slots, media keys, and preferences."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()

    @property
    def config_file(self) -> Path:
        return self._config.config_file

    def load(self) -> StoredSettings:
        """Load raw stored settings from config.json (migrating legacy keys if present)."""
        with self._lock:
            return self._load_unlocked()

    def _load_unlocked(self) -> StoredSettings:
        if not self.config_file.exists():
            return StoredSettings()

        raw: dict[str, Any] = json.loads(self.config_file.read_text(encoding="utf-8"))
        # Migrate legacy Gemini/Pixabay keys while retaining optional Pexels/Unsplash keys.
        legacy_gemini_key = _normalize_optional_value(raw.pop("gemini_api_key", None))
        legacy_gemini_model = _normalize_optional_value(raw.pop("gemini_model", None))
        legacy_pixabay_key = _normalize_optional_value(raw.get("pixabay_api_key"))

        settings = StoredSettings.model_validate(raw)
        slots = _ensure_all_default_slots(settings.ai_providers)
        pix_slots = _ensure_pixabay_slots(settings.pixabay_key_slots)

        if legacy_gemini_key or legacy_gemini_model:
            for idx, slot in enumerate(slots):
                if slot.id == "gemini_1":
                    updated_key = slot.api_key or legacy_gemini_key
                    updated_model = slot.model or legacy_gemini_model
                    slots[idx] = slot.model_copy(
                        update={
                            "api_key": updated_key,
                            "model": updated_model,
                            "enabled": True if updated_key else slot.enabled,
                        }
                    )
                    break

        if legacy_pixabay_key and not any(s.api_key and s.api_key.strip() for s in pix_slots):
            pix_slots[0] = pix_slots[0].model_copy(
                update={"api_key": legacy_pixabay_key, "enabled": True}
            )

        return settings.model_copy(update={"ai_providers": slots, "pixabay_key_slots": pix_slots})

    def save(self, settings: StoredSettings) -> StoredSettings:
        """Persist settings atomically with owner-only POSIX file permissions."""
        with self._lock:
            return self._save_unlocked(settings)

    def _save_unlocked(self, settings: StoredSettings) -> StoredSettings:
        self._config.data_dir.mkdir(parents=True, exist_ok=True)
        normalized = settings.model_copy(
            update={
                "ai_providers": _ensure_all_default_slots(settings.ai_providers),
                "pixabay_key_slots": _ensure_pixabay_slots(settings.pixabay_key_slots),
            }
        )
        normalized = StoredSettings.model_validate(normalized.model_dump())
        payload = json.dumps(normalized.model_dump(mode="json"), indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix="config.",
            suffix=".tmp",
            dir=str(self._config.data_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            _chmod_owner_only(tmp_path)
            os.replace(tmp_path, self.config_file)
            _chmod_owner_only(self.config_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return normalized

    def update(self, patch: SettingsUpdateRequest) -> SettingsResponse:
        """Apply partial updates from PUT /api/settings and return masked response."""
        with self._lock:
            current = self._load_unlocked()
            updated_data = current.model_dump()

            for field_name in (
                "coverr_api_key",
                "pexels_api_key",
                "unsplash_access_key",
                "smithsonian_api_key",
                "europeana_api_key",
                "visual_scoring_mode",
            ):
                if field_name in patch.model_fields_set:
                    updated_data[field_name] = _normalize_optional_value(
                        getattr(patch, field_name)
                    )

            for bool_field in (
                "enable_real_photos",
                "ai_clip_verification",
                "reuse_past_project_media",
            ):
                if bool_field in patch.model_fields_set:
                    val = getattr(patch, bool_field)
                    if val is not None:
                        updated_data[bool_field] = bool(val)

            if "pacing_sections" in patch.model_fields_set and patch.pacing_sections is not None:
                updated_data["pacing_sections"] = patch.pacing_sections.model_dump()

            pix_slots_by_id = {
                slot.id: slot.model_copy()
                for slot in _ensure_pixabay_slots(current.pixabay_key_slots)
            }
            if "pixabay_key_slots" in patch.model_fields_set and patch.pixabay_key_slots is not None:
                for pix_patch in patch.pixabay_key_slots:
                    existing_pix = pix_slots_by_id.get(pix_patch.id)
                    if pix_patch.delete:
                        pix_slots_by_id.pop(pix_patch.id, None)
                        continue
                    if existing_pix is None:
                        next_priority = (
                            int(pix_patch.priority)
                            if pix_patch.priority is not None
                            else (max((s.priority for s in pix_slots_by_id.values()), default=0) + 1)
                        )
                        clean_name = _normalize_optional_value(pix_patch.name) or f"Pixabay #{next_priority}"
                        pix_slots_by_id[pix_patch.id] = StoredPixabayKeySlot(
                            id=pix_patch.id,
                            name=clean_name,
                            enabled=True if pix_patch.enabled is None else bool(pix_patch.enabled),
                            priority=next_priority,
                            api_key=_normalize_optional_value(pix_patch.api_key),
                        )
                        continue
                    pix_updates: dict[str, Any] = {}
                    if "name" in pix_patch.model_fields_set:
                        clean_name = _normalize_optional_value(pix_patch.name)
                        if clean_name:
                            pix_updates["name"] = clean_name
                    if "enabled" in pix_patch.model_fields_set and pix_patch.enabled is not None:
                        pix_updates["enabled"] = bool(pix_patch.enabled)
                    if "priority" in pix_patch.model_fields_set and pix_patch.priority is not None:
                        pix_updates["priority"] = int(pix_patch.priority)
                    if "api_key" in pix_patch.model_fields_set:
                        pix_updates["api_key"] = _normalize_optional_value(pix_patch.api_key)
                    pix_slots_by_id[pix_patch.id] = existing_pix.model_copy(update=pix_updates)

            # Map legacy top-level pixabay_api_key onto pixabay_1 (or primary slot).
            if "pixabay_api_key" in patch.model_fields_set:
                normalized_pix_key = _normalize_optional_value(patch.pixabay_api_key)
                if not pix_slots_by_id:
                    pix_slots_by_id["pixabay_1"] = StoredPixabayKeySlot(
                        id="pixabay_1",
                        name="Pixabay #1",
                        enabled=True,
                        priority=1,
                        api_key=normalized_pix_key,
                    )
                else:
                    target_id = (
                        "pixabay_1"
                        if "pixabay_1" in pix_slots_by_id
                        else min(
                            pix_slots_by_id.values(),
                            key=lambda s: (s.priority, s.id),
                        ).id
                    )
                    pix_slots_by_id[target_id] = pix_slots_by_id[target_id].model_copy(
                        update={"api_key": normalized_pix_key}
                    )

            ensured_pix = _ensure_pixabay_slots(list(pix_slots_by_id.values()))
            updated_data["pixabay_key_slots"] = [s.model_dump() for s in ensured_pix]
            first_pix_key = next(
                (s.api_key for s in ensured_pix if s.enabled and s.api_key and s.api_key.strip()),
                None,
            ) or next(
                (s.api_key for s in ensured_pix if s.api_key and s.api_key.strip()),
                None,
            )
            updated_data["pixabay_api_key"] = first_pix_key

            slots_by_id = {
                slot.id: slot.model_copy() for slot in _ensure_all_default_slots(current.ai_providers)
            }

            if "ai_providers" in patch.model_fields_set and patch.ai_providers is not None:
                for slot_patch in patch.ai_providers:
                    existing = slots_by_id.get(slot_patch.id)
                    if existing is None:
                        continue
                    slot_updates: dict[str, Any] = {}
                    if "name" in slot_patch.model_fields_set:
                        clean_name = _normalize_optional_value(slot_patch.name)
                        if clean_name:
                            slot_updates["name"] = clean_name
                    if "enabled" in slot_patch.model_fields_set and slot_patch.enabled is not None:
                        slot_updates["enabled"] = bool(slot_patch.enabled)
                    if "priority" in slot_patch.model_fields_set and slot_patch.priority is not None:
                        slot_updates["priority"] = int(slot_patch.priority)
                    if "api_key" in slot_patch.model_fields_set:
                        slot_updates["api_key"] = _normalize_optional_value(slot_patch.api_key)
                    if "model" in slot_patch.model_fields_set:
                        slot_updates["model"] = _normalize_optional_value(slot_patch.model)
                    if "base_url" in slot_patch.model_fields_set:
                        clean_url = _normalize_optional_value(slot_patch.base_url)
                        if existing.provider == "ollama" and clean_url is None:
                            clean_url = DEFAULT_OLLAMA_BASE_URL
                        slot_updates["base_url"] = clean_url
                    slots_by_id[slot_patch.id] = existing.model_copy(update=slot_updates)

            # Map legacy top-level gemini_api_key / gemini_model onto gemini_1.
            g1 = slots_by_id.get("gemini_1")
            if g1 is not None:
                g1_updates: dict[str, Any] = {}
                if "gemini_api_key" in patch.model_fields_set:
                    g1_updates["api_key"] = _normalize_optional_value(patch.gemini_api_key)
                if "gemini_model" in patch.model_fields_set:
                    g1_updates["model"] = _normalize_optional_value(patch.gemini_model)
                if g1_updates:
                    slots_by_id["gemini_1"] = g1.model_copy(update=g1_updates)

            updated_data["ai_providers"] = [
                s.model_dump()
                for s in sorted(slots_by_id.values(), key=lambda item: item.priority)
            ]

            saved = self._save_unlocked(StoredSettings.model_validate(updated_data))
            return self.to_public_response(saved)

    def get_public_settings(self) -> SettingsResponse:
        """Return safe masked settings for GET /api/settings."""
        return self.to_public_response(self.load())

    def to_public_response(self, stored: StoredSettings) -> SettingsResponse:
        """Convert stored settings into a strictly masked public response."""
        coverr_masked = mask_api_key(stored.coverr_api_key)
        pexels_masked = mask_api_key(stored.pexels_api_key)
        unsplash_masked = mask_api_key(stored.unsplash_access_key)
        smithsonian_masked = mask_api_key(stored.smithsonian_api_key)
        europeana_masked = mask_api_key(stored.europeana_api_key)

        sorted_pixabay_slots = _ensure_pixabay_slots(stored.pixabay_key_slots)
        public_pixabay_slots: list[PublicPixabayKeySlot] = []
        primary_pix_key: Optional[str] = None
        first_enabled_pix_key: Optional[str] = None
        for p_slot in sorted_pixabay_slots:
            masked_pix = mask_api_key(p_slot.api_key)
            if p_slot.api_key and p_slot.api_key.strip():
                if primary_pix_key is None:
                    primary_pix_key = p_slot.api_key.strip()
                if p_slot.enabled and first_enabled_pix_key is None:
                    first_enabled_pix_key = p_slot.api_key.strip()
            public_pixabay_slots.append(
                PublicPixabayKeySlot(
                    id=p_slot.id,
                    name=p_slot.name,
                    enabled=p_slot.enabled,
                    priority=p_slot.priority,
                    configured=masked_pix is not None,
                    masked_key=masked_pix,
                )
            )
        pixabay_masked = mask_api_key(first_enabled_pix_key or primary_pix_key or stored.pixabay_api_key)

        sorted_slots = sorted(
            _ensure_all_default_slots(stored.ai_providers),
            key=lambda s: s.priority,
        )
        public_slots: list[PublicAIProviderSlot] = []
        for slot in sorted_slots:
            masked_slot_key = mask_api_key(slot.api_key)
            if slot.provider == "ollama":
                configured = bool((slot.base_url or DEFAULT_OLLAMA_BASE_URL).strip())
            else:
                configured = masked_slot_key is not None
            resolved_model = (
                slot.model
                if slot.model and slot.model.strip()
                else default_model_for_provider(
                    slot.provider,
                    gemini_default=self._config.gemini_model,
                )
            )
            public_slots.append(
                PublicAIProviderSlot(
                    id=slot.id,
                    name=slot.name,
                    provider=slot.provider,
                    enabled=slot.enabled,
                    priority=slot.priority,
                    configured=configured,
                    masked_key=masked_slot_key,
                    model=slot.model,
                    resolved_model=resolved_model,
                    base_url=slot.base_url,
                )
            )

        primary_gemini = stored.primary_gemini_slot()
        gemini_key_to_mask = primary_gemini.api_key if primary_gemini else None
        if not gemini_key_to_mask:
            for slot in sorted_slots:
                if slot.provider == "gemini" and slot.api_key:
                    gemini_key_to_mask = slot.api_key
                    break
        gemini_masked = mask_api_key(gemini_key_to_mask)

        gemini_override = primary_gemini.model if primary_gemini else None
        effective_gemini_model = gemini_override or self._config.gemini_model
        available_models = list(AVAILABLE_GEMINI_MODELS)
        if effective_gemini_model not in available_models:
            available_models.append(effective_gemini_model)

        default_visual_mode = self._config.visual_scoring_mode
        effective_visual_mode = stored.visual_scoring_mode or default_visual_mode

        return SettingsResponse(
            keys=SettingsKeysStatus(
                coverr=ApiKeyStatus(configured=coverr_masked is not None, masked=coverr_masked),
                pixabay=ApiKeyStatus(configured=pixabay_masked is not None, masked=pixabay_masked),
                pexels=ApiKeyStatus(configured=pexels_masked is not None, masked=pexels_masked),
                unsplash=ApiKeyStatus(configured=unsplash_masked is not None, masked=unsplash_masked),
                smithsonian=ApiKeyStatus(
                    configured=smithsonian_masked is not None,
                    masked=smithsonian_masked,
                ),
                europeana=ApiKeyStatus(
                    configured=europeana_masked is not None,
                    masked=europeana_masked,
                ),
                gemini=ApiKeyStatus(configured=gemini_masked is not None, masked=gemini_masked),
            ),
            pixabay_key_slots=public_pixabay_slots,
            ai_providers=public_slots,
            enable_real_photos=stored.enable_real_photos,
            ai_clip_verification=stored.ai_clip_verification,
            reuse_past_project_media=stored.reuse_past_project_media,
            pacing_sections=stored.pacing_sections,
            gemini_model=effective_gemini_model,
            gemini_model_override=gemini_override,
            default_gemini_model=self._config.gemini_model,
            available_gemini_models=available_models,
            visual_scoring_mode=effective_visual_mode,  # type: ignore[arg-type]
            visual_scoring_mode_override=stored.visual_scoring_mode,
            default_visual_scoring_mode=default_visual_mode,  # type: ignore[arg-type]
        )
