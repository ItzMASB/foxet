"""Tests for parallel Coverr + Pixabay stock media search, deduplication, HD/duration filters, and auth failover."""

from __future__ import annotations

import httpx
import pytest

from app.models.settings import StoredSettings
from app.models.timeline import GenerationSettings, TimedWord
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan


def _two_scenes() -> tuple[list[PacedScene], dict[str, SceneVisualPlan]]:
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=2.0,
            duration_sec=2.0,
            is_hook=True,
            spoken_line="Ocean waves crash gently at sunrise.",
            words=[TimedWord(word="Ocean", start_sec=0.0, end_sec=0.5)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=2.0,
            end_sec=4.0,
            duration_sec=2.0,
            is_hook=True,
            spoken_line="Ocean shoreline fog drifting slowly.",
            words=[TimedWord(word="Ocean", start_sec=2.0, end_sec=2.5)],
        ),
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="ocean waves sunrise",
            fallback_query="ocean shoreline nature",
            visual_keywords=["ocean", "waves", "sunrise"],
            source="gemini",
        ),
        "scene_002": SceneVisualPlan(
            scene_id="scene_002",
            visual_query="ocean shoreline fog",
            fallback_query="ocean waves coast",
            visual_keywords=["ocean", "shoreline", "fog"],
            source="gemini",
        ),
    }
    return scenes, plans


def _coverr_payload(ids: list[int], *, title: str = "ocean waves sunrise shoreline fog") -> dict:
    return {
        "hits": [
            {
                "id": f"cv_{vid_id}",
                "title": title,
                "duration": 10,
                "max_width": 1920,
                "max_height": 1080,
                "is_premium": False,
                "is_ai_generated": False,
                "url": f"https://coverr.co/videos/{title.replace(' ', '-')}-{vid_id}",
                "poster": f"https://cdn.coverr.co/{vid_id}.jpg",
                "urls": {
                    "mp4": f"https://cdn.coverr.co/{vid_id}.mp4",
                    "mp4_download": f"https://cdn.coverr.co/{vid_id}_dl.mp4",
                    "mp4_preview": f"https://cdn.coverr.co/{vid_id}_preview.mp4",
                },
            }
            for vid_id in ids
        ]
    }


def _pixabay_payload(ids: list[int], *, tags: str = "ocean shoreline fog waves sunrise") -> dict:
    return {
        "hits": [
            {
                "id": vid_id,
                "duration": 12,
                "tags": tags,
                "user": f"PixabayCreator{vid_id}",
                "user_id": vid_id,
                "pageURL": f"https://pixabay.com/videos/id-{vid_id}/",
                "videos": {
                    "large": {
                        "url": f"https://cdn.pixabay.com/vid_{vid_id}_large.mp4",
                        "width": 1920,
                        "height": 1080,
                        "thumbnail": f"https://i.vimeocdn.com/video/{vid_id}.jpg",
                    },
                    "small": {
                        "url": f"https://cdn.pixabay.com/vid_{vid_id}_small.mp4",
                        "width": 640,
                        "height": 360,
                        "thumbnail": f"https://i.vimeocdn.com/video/{vid_id}_sm.jpg",
                    },
                },
            }
            for vid_id in ids
        ]
    }


@pytest.mark.asyncio
async def test_parallel_search_rate_limit_dedup_and_three_alternates() -> None:
    coverr_attempts: dict[str, int] = {}
    pixabay_attempts = 0
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pixabay_attempts
        if request.url.host == "api.coverr.co":
            q = request.url.params.get("query", "")
            coverr_attempts[q] = coverr_attempts.get(q, 0) + 1
            if coverr_attempts[q] == 1:
                return httpx.Response(503, headers={"Retry-After": "0.1"}, json={"error": "temporary"})
            # Return fewer than 4 Coverr hits so Pixabay also runs to supply >=3 alternates.
            return httpx.Response(200, json=_coverr_payload([101, 102]))

        if request.url.host == "pixabay.com":
            pixabay_attempts += 1
            if pixabay_attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "0.2"}, json={"error": "rate"})
            return httpx.Response(200, json=_pixabay_payload([201, 202, 203]))

        raise AssertionError(f"Unexpected host: {request.url.host}")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(http_client=client, sleep_fn=fake_sleep)
        scenes, plans = _two_scenes()
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
            StoredSettings(coverr_api_key="cv_test_123", pixabay_api_key="pb_test_456"),
        )

    assert "coverr" in result.providers_queried
    assert "pixabay" in result.providers_queried
    assert len(sleep_calls) >= 1

    m1 = result.matches_by_scene_id["scene_001"]
    m2 = result.matches_by_scene_id["scene_002"]
    assert m1.selected_clip is not None
    assert m2.selected_clip is not None
    assert m1.selected_clip.id != m2.selected_clip.id
    assert len(m1.alternates) >= 3
    assert len(m2.alternates) >= 3
    assert m1.selected_clip.id not in {alt.id for alt in m1.alternates}
    assert m2.selected_clip.id not in {alt.id for alt in m2.alternates}


@pytest.mark.asyncio
async def test_no_stock_keys_degrades_gracefully_with_needs_review() -> None:
    service = MediaSearchService()
    scenes, plans = _two_scenes()
    result = await service.search_scenes(
        scenes,
        plans,
        GenerationSettings(),
        StoredSettings(),
    )
    assert result.providers_queried == []
    assert any("No Coverr or Pixabay" in w for w in result.warnings)
    for scene in scenes:
        match = result.matches_by_scene_id[scene.id]
        assert match.selected_clip is None
        assert match.alternates == []
        assert match.needs_review is True
        assert match.review_reason is not None


@pytest.mark.asyncio
async def test_low_match_score_sets_needs_review_true() -> None:
    # Unrelated portrait video returned for 16:9 query -> below relevance floor -> needs_review=True, selected_clip=None.
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Deep sea coral reefs glow softly.",
            words=[TimedWord(word="Deep", start_sec=0.0, end_sec=0.4)],
        )
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="deep coral reef",
            fallback_query="underwater ocean marine",
            visual_keywords=["coral", "reef"],
            source="gemini",
        )
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_pixabay_payload([555], tags="giant panda bamboo forest"),
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(http_client=client)
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(pixabay_api_key="pb_only"),
        )

    match = result.matches_by_scene_id["scene_001"]
    assert match.needs_review is True
    assert match.selected_clip is None
    assert match.review_reason is not None
    assert len(match.alternates) >= 1
    assert match.alternates[0].match_score < 0.45


@pytest.mark.asyncio
async def test_provider_auth_error_fails_fast_and_does_not_repeat_calls() -> None:
    coverr_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal coverr_calls
        if request.url.host == "api.coverr.co":
            coverr_calls += 1
            return httpx.Response(401, json={"error": "Invalid API key"})
        return httpx.Response(200, json=_pixabay_payload([301, 302, 303, 304, 305]))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(
            http_client=client,
            max_concurrency_per_provider=1,
        )
        scenes, plans = _two_scenes()
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(),
            StoredSettings(coverr_api_key="bad_cv", pixabay_api_key="good_pb"),
        )

    # Coverr fails once on 401 and gets disabled for subsequent scenes/queries.
    assert coverr_calls == 1
    assert any("401" in w for w in result.warnings)
    assert result.matches_by_scene_id["scene_001"].selected_clip is not None
    assert result.matches_by_scene_id["scene_001"].selected_clip.provider == "pixabay"
