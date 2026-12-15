"""Tests for parallel Pexels/Pixabay search, rate-limit handling, deduplication, and >=3 alternates."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.models.settings import StoredSettings
from app.models.timeline import GenerationSettings, TimedWord
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan


def _pexels_payload(ids: list[int], slug: str = "city-commuters") -> dict:
    return {
        "videos": [
            {
                "id": vid,
                "duration": 10,
                "url": f"https://www.pexels.com/video/{slug}-{vid}/",
                "image": f"https://images.pexels.com/videos/{vid}/thumb.jpg",
                "user": {"name": f"Creator {vid}", "url": f"https://www.pexels.com/@c{vid}"},
                "video_files": [
                    {
                        "id": vid * 10 + 1,
                        "quality": "hd",
                        "file_type": "video/mp4",
                        "width": 1920,
                        "height": 1080,
                        "link": f"https://videos.pexels.com/{vid}/hd.mp4",
                    },
                    {
                        "id": vid * 10 + 2,
                        "quality": "sd",
                        "file_type": "video/mp4",
                        "width": 640,
                        "height": 360,
                        "link": f"https://videos.pexels.com/{vid}/sd.mp4",
                    },
                ],
            }
            for vid in ids
        ]
    }


def _pixabay_payload(ids: list[int], tags: str = "city, commuters, morning") -> dict:
    return {
        "hits": [
            {
                "id": vid,
                "duration": 12,
                "tags": tags,
                "user": f"PixUser{vid}",
                "user_id": vid + 100,
                "pageURL": f"https://pixabay.com/videos/id-{vid}/",
                "userImageURL": f"https://cdn.pixabay.com/user/{vid}.jpg",
                "videos": {
                    "large": {
                        "url": f"https://cdn.pixabay.com/{vid}_large.mp4",
                        "width": 1920,
                        "height": 1080,
                        "thumbnail": f"https://i.vimeocdn.com/{vid}_lg.jpg",
                    },
                    "small": {
                        "url": f"https://cdn.pixabay.com/{vid}_small.mp4",
                        "width": 640,
                        "height": 360,
                        "thumbnail": f"https://i.vimeocdn.com/{vid}_sm.jpg",
                    },
                },
            }
            for vid in ids
        ]
    }


def _two_scenes() -> tuple[list[PacedScene], dict[str, SceneVisualPlan]]:
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=2.5,
            duration_sec=2.5,
            is_hook=True,
            spoken_line="City commuters walk past skyscrapers.",
            words=[TimedWord(word="City", start_sec=0.0, end_sec=0.4)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=2.5,
            end_sec=5.0,
            duration_sec=2.5,
            is_hook=True,
            spoken_line="Subway trains arrive downtown.",
            words=[TimedWord(word="Subway", start_sec=2.5, end_sec=3.0)],
        ),
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="city commuters walking downtown",
            visual_keywords=["city", "commuters", "walking"],
            source="gemini",
        ),
        "scene_002": SceneVisualPlan(
            scene_id="scene_002",
            visual_query="city commuters subway station",
            visual_keywords=["subway", "station", "downtown"],
            source="gemini",
        ),
    }
    return scenes, plans


@pytest.mark.asyncio
async def test_parallel_search_rate_limit_dedup_and_three_alternates() -> None:
    pexels_attempts = 0
    seen_hosts: set[str] = set()
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pexels_attempts
        seen_hosts.add(request.url.host)

        if request.url.host == "api.pexels.com":
            pexels_attempts += 1
            if pexels_attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1"},
                    json={"error": "Rate limit exceeded"},
                )
            return httpx.Response(200, json=_pexels_payload([101, 102, 103]))

        if request.url.host == "pixabay.com":
            return httpx.Response(200, json=_pixabay_payload([201, 202, 203]))

        raise AssertionError(f"Unexpected host {request.url.host}")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(http_client=client, sleep_fn=fake_sleep)
        scenes, plans = _two_scenes()
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
            StoredSettings(pexels_api_key="px_key", pixabay_api_key="pb_key"),
        )

    assert seen_hosts == {"api.pexels.com", "pixabay.com"}
    assert result.providers_queried == ["pexels", "pixabay"]
    assert 1.0 in sleep_delays  # Honored Retry-After header on 429

    m1 = result.matches_by_scene_id["scene_001"]
    m2 = result.matches_by_scene_id["scene_002"]
    assert m1.selected_clip is not None
    assert m2.selected_clip is not None
    # Cross-scene deduplication: selected clips must differ across scenes.
    assert m1.selected_clip.id != m2.selected_clip.id
    # At least 3 alternate candidates saved per scene and never containing selected_clip.id.
    assert len(m1.alternates) >= 3
    assert len(m2.alternates) >= 3
    assert m1.selected_clip.id not in {c.id for c in m1.alternates}
    assert m2.selected_clip.id not in {c.id for c in m2.alternates}
    assert m1.selected_clip.media_type == "video"
    assert m1.selected_clip.trim_start_sec == 0.0
    assert m1.needs_review is False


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
    assert "Neither Pexels nor Pixabay" in result.warnings[0]
    for scene in scenes:
        match = result.matches_by_scene_id[scene.id]
        assert match.selected_clip is None
        assert match.alternates == []
        assert match.needs_review is True


@pytest.mark.asyncio
async def test_low_match_score_sets_needs_review_true() -> None:
    # Vertical 9:16 target vs very low-res landscape clip + mismatched query -> low match_score
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "videos": [
                    {
                        "id": 901,
                        "duration": 0.5,
                        "url": "https://www.pexels.com/video/unrelated-clip-901/",
                        "user": {"name": "Test"},
                        "video_files": [
                            {
                                "file_type": "video/mp4",
                                "width": 320,
                                "height": 180,
                                "link": "https://videos.pexels.com/901.mp4",
                            }
                        ],
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(http_client=client)
        scene = PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=6.0,
            duration_sec=6.0,
            is_hook=False,
            spoken_line="Complex aerospace engineering simulation.",
            words=[TimedWord(word="Complex", start_sec=0.0, end_sec=0.4)],
        )
        plan = SceneVisualPlan(
            scene_id="scene_001",
            visual_query="aerospace rocket engine blueprint",
            visual_keywords=["aerospace", "rocket", "blueprint"],
            source="fallback",
        )
        result = await service.search_scenes(
            [scene],
            {"scene_001": plan},
            GenerationSettings(format="9:16"),
            StoredSettings(pexels_api_key="px_only"),
        )

    match = result.matches_by_scene_id["scene_001"]
    assert match.selected_clip is not None
    assert match.selected_clip.match_score < 0.45
    assert match.needs_review is True


@pytest.mark.asyncio
async def test_provider_auth_error_fails_fast_and_does_not_repeat_calls() -> None:
    pexels_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pexels_calls
        if request.url.host == "api.pexels.com":
            pexels_calls += 1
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
            StoredSettings(pexels_api_key="bad_px", pixabay_api_key="good_pb"),
        )

    # Pexels fails once on 401 and gets disabled for subsequent scenes/queries.
    assert pexels_calls == 1
    assert any("pexels rejected API key" in w for w in result.warnings)
    assert result.matches_by_scene_id["scene_001"].selected_clip is not None
    assert result.matches_by_scene_id["scene_001"].selected_clip.provider == "pixabay"
