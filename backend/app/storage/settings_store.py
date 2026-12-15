"""Local config.json persistence with atomic writes, POSIX 0600 permissions, and strict masking."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

from app.config import AVAILABLE_GEMINI_MODELS, AppConfig
from app.models.settings import (
    ApiKeyStatus,
    SettingsKeysStatus,
    SettingsResponse,
    SettingsUpdateRequest,
    StoredSettings,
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


class SettingsStore:
    """Thread-safe local storage for API keys and model preferences."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()

    @property
    def config_file(self) -> Path:
        return self._config.config_file

    def load(self) -> StoredSettings:
        """Load raw stored settings from config.json (for internal backend service use)."""
        with self._lock:
            return self._load_unlocked()

    def _load_unlocked(self) -> StoredSettings:
        if not self.config_file.exists():
            return StoredSettings()
        raw = json.loads(self.config_file.read_text(encoding="utf-8"))
        return StoredSettings.model_validate(raw)

    def save(self, settings: StoredSettings) -> StoredSettings:
        """Persist settings atomically with owner-only POSIX file permissions."""
        with self._lock:
            return self._save_unlocked(settings)

    def _save_unlocked(self, settings: StoredSettings) -> StoredSettings:
        self._config.data_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(settings.model_dump(mode="json"), indent=2) + "\n"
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
        return settings

    def update(self, patch: SettingsUpdateRequest) -> SettingsResponse:
        """Apply partial updates from PUT /api/settings and return masked response."""
        with self._lock:
            current = self._load_unlocked()
            updated_data = current.model_dump()

            for field_name in (
                "pexels_api_key",
                "pixabay_api_key",
                "gemini_api_key",
                "gemini_model",
                "visual_scoring_mode",
            ):
                if field_name in patch.model_fields_set:
                    updated_data[field_name] = _normalize_optional_value(
                        getattr(patch, field_name)
                    )

            saved = self._save_unlocked(StoredSettings.model_validate(updated_data))
            return self.to_public_response(saved)

    def get_public_settings(self) -> SettingsResponse:
        """Return safe masked settings for GET /api/settings."""
        return self.to_public_response(self.load())

    def to_public_response(self, stored: StoredSettings) -> SettingsResponse:
        """Convert stored settings into a strictly masked public response."""
        pexels_masked = mask_api_key(stored.pexels_api_key)
        pixabay_masked = mask_api_key(stored.pixabay_api_key)
        gemini_masked = mask_api_key(stored.gemini_api_key)

        effective_gemini_model = stored.gemini_model or self._config.gemini_model
        available_models = list(AVAILABLE_GEMINI_MODELS)
        if effective_gemini_model not in available_models:
            available_models.append(effective_gemini_model)

        default_visual_mode = self._config.visual_scoring_mode
        effective_visual_mode = stored.visual_scoring_mode or default_visual_mode

        return SettingsResponse(
            keys=SettingsKeysStatus(
                pexels=ApiKeyStatus(configured=pexels_masked is not None, masked=pexels_masked),
                pixabay=ApiKeyStatus(configured=pixabay_masked is not None, masked=pixabay_masked),
                gemini=ApiKeyStatus(configured=gemini_masked is not None, masked=gemini_masked),
            ),
            gemini_model=effective_gemini_model,
            gemini_model_override=stored.gemini_model,
            default_gemini_model=self._config.gemini_model,
            available_gemini_models=available_models,
            visual_scoring_mode=effective_visual_mode,  # type: ignore[arg-type]
            visual_scoring_mode_override=stored.visual_scoring_mode,
            default_visual_scoring_mode=default_visual_mode,  # type: ignore[arg-type]
        )
