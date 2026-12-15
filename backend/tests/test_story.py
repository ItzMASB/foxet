"""Tests for Gemini story understanding (google-genai SDK) and fail-fast local fallback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.config import AppConfig
from app.models.settings import StoredSettings
from app.models.timeline import GenerationSettings, TimedWord
from app.services.pacing import PacedScene
from app.services.story import StoryQueryBatch, StorySceneQuery, StoryService


def _sample_scenes() -> list[PacedScene]:
    return [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=2.5,
            duration_sec=2.5,
            is_hook=True,
            spoken_line="Morning commuters cross the busy downtown crosswalk.",
            words=[TimedWord(word="Morning", start_sec=0.0, end_sec=0.5)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=2.5,
            end_sec=5.0,
            duration_sec=2.5,
            is_hook=True,
            spoken_line="Baristas pour fresh espresso inside a sunlit cafe.",
            words=[TimedWord(word="Baristas", start_sec=2.5, end_sec=3.1)],
        ),
    ]


@pytest.mark.asyncio
async def test_story_service_uses_google_genai_and_respects_model_override(
    isolated_config: AppConfig,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config):
            calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                parsed=StoryQueryBatch(
                    scenes=[
                        StorySceneQuery(
                            scene_id="scene_001",
                            visual_query="busy downtown morning crosswalk commuters",
                            visual_keywords=["downtown", "commuters", "crosswalk"],
                        ),
                        StorySceneQuery(
                            scene_id="scene_002",
                            visual_query="barista pouring espresso coffee shop",
                            visual_keywords=["barista", "espresso", "cafe"],
                        ),
                    ]
                )
            )

    service = StoryService(
        isolated_config,
        client_factory=lambda _api_key: SimpleNamespace(models=FakeModels()),
    )

    # Default model: gemini-3.5-flash-lite
    res_default = await service.generate_visual_queries(
        "Morning commuters cross the busy downtown crosswalk. Baristas pour fresh espresso inside a sunlit cafe.",
        _sample_scenes(),
        GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        StoredSettings(gemini_api_key="AIzaSyFakeKey123456"),
    )
    assert res_default.story_engine == "gemini"
    assert res_default.gemini_model == "gemini-3.5-flash-lite"
    assert res_default.warnings == []
    assert res_default.plans_by_scene_id["scene_001"].source == "gemini"
    assert calls[0]["model"] == "gemini-3.5-flash-lite"

    # Easy override to gemini-4-hydrogen
    res_override = await service.generate_visual_queries(
        "Morning commuters cross...",
        _sample_scenes(),
        GenerationSettings(),
        StoredSettings(
            gemini_api_key="AIzaSyFakeKey123456",
            gemini_model="gemini-4-hydrogen",
        ),
    )
    assert res_override.story_engine == "gemini"
    assert res_override.gemini_model == "gemini-4-hydrogen"
    assert calls[1]["model"] == "gemini-4-hydrogen"


@pytest.mark.asyncio
async def test_story_service_fails_fast_on_gemini_api_error_without_per_scene_retry(
    isolated_config: AppConfig,
) -> None:
    call_count = 0

    class FailingModels:
        def generate_content(self, **_kwargs):
            nonlocal call_count
            call_count += 1
            raise genai_errors.ClientError(
                401,
                {"error": {"message": "Invalid Gemini API key", "status": "UNAUTHENTICATED"}},
            )

    service = StoryService(
        isolated_config,
        client_factory=lambda _api_key: SimpleNamespace(models=FailingModels()),
    )

    result = await service.generate_visual_queries(
        "Morning commuters cross the busy downtown crosswalk. Baristas pour fresh espresso inside a sunlit cafe.",
        _sample_scenes(),
        GenerationSettings(),
        StoredSettings(gemini_api_key="AIzaSyInvalidKey"),
    )

    # Fail fast: called exactly once across all scenes, never retried per scene.
    assert call_count == 1
    assert result.story_engine == "local_fallback"
    assert len(result.warnings) == 1
    assert "Falling back immediately" in result.warnings[0]
    for scene in _sample_scenes():
        plan = result.plans_by_scene_id[scene.id]
        assert plan.source == "fallback"
        assert len(plan.visual_query) > 0
        assert len(plan.visual_keywords) >= 2


@pytest.mark.asyncio
async def test_story_service_uses_local_fallback_when_key_missing(
    isolated_config: AppConfig,
) -> None:
    def must_not_be_called(_api_key: str):
        raise AssertionError("Gemini client should not be created when API key is missing")

    service = StoryService(isolated_config, client_factory=must_not_be_called)
    result = await service.generate_visual_queries(
        "Ocean waves crash against volcanic cliffs at sunrise.",
        _sample_scenes(),
        GenerationSettings(),
        StoredSettings(),
    )
    assert result.story_engine == "local_fallback"
    assert result.gemini_model is None
    assert "not configured" in result.warnings[0]
    assert all(p.source == "fallback" for p in result.plans_by_scene_id.values())
