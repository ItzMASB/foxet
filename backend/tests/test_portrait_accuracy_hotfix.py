"""Regression tests for Portrait & Visual Accuracy Hotfix."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import FOXET_USER_AGENT, AppConfig
from app.models.settings import StoredSettings
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    SourceAttribution,
    TimedWord,
)
from app.services.http_client import build_default_headers
from app.services.media_cutter import download_asset
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan, StoryService, extract_local_visual_queries
from app.services.visual_judge import _load_image_bytes, compute_lite_match_score
from app.storage.settings_store import SettingsStore


# 1. Wikimedia-compliant User-Agent + Api-User-Agent & decoupled Wikipedia portraits
@pytest.mark.asyncio
async def test_wikimedia_policy_headers_across_wikipedia_cutter_and_visual_judge(
    tmp_path: Path,
) -> None:
    assert FOXET_USER_AGENT == "Foxet/1.0 (https://github.com/ItzMASB/foxet)"
    assert "https://github.com/ItzMASB/foxet" in FOXET_USER_AGENT

    defaults = build_default_headers()
    assert defaults["User-Agent"] == FOXET_USER_AGENT
    assert defaults["Api-User-Agent"] == FOXET_USER_AGENT

    seen_headers: list[tuple[str, str, str]] = []

    def upload_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            (
                request.url.host,
                request.headers.get("User-Agent", ""),
                request.headers.get("Api-User-Agent", ""),
            )
        )
        return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nFAKEPNG")

    async with httpx.AsyncClient(transport=httpx.MockTransport(upload_handler)) as client:
        # download_asset to upload.wikimedia.org
        downloaded = await download_asset(
            "https://upload.wikimedia.org/wikipedia/commons/b/be/Carl_Sagan.jpg",
            tmp_path / "carl.jpg",
            http_client=client,
        )
        assert downloaded.exists()

        # visual_judge._load_image_bytes to upload.wikimedia.org
        raw_bytes = await _load_image_bytes(
            "https://upload.wikimedia.org/wikipedia/commons/b/be/Carl_Sagan_thumb.jpg",
            client,
        )
        assert raw_bytes == b"\x89PNG\r\n\x1a\nFAKEPNG"

    assert len(seen_headers) == 2
    for _host, ua, api_ua in seen_headers:
        assert ua == FOXET_USER_AGENT
        assert api_ua == FOXET_USER_AGENT


@pytest.mark.asyncio
async def test_wikimedia_tcp_reset_pauses_wikimedia_without_pausing_wikipedia_and_fetches_portraits() -> None:
    wiki_headers: list[tuple[str, str]] = []
    commons_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal commons_calls
        host = request.url.host
        url_str = str(request.url)

        if host == "commons.wikimedia.org":
            commons_calls += 1
            raise httpx.ReadError("[WinError 10054] An existing connection was forcibly closed by the remote host")

        if host == "en.wikipedia.org":
            wiki_headers.append(
                (request.headers.get("User-Agent", ""), request.headers.get("Api-User-Agent", ""))
            )
            if "/api/rest_v1/page/summary/" in url_str:
                entity_slug = url_str.rsplit("/", 1)[-1]
                return httpx.Response(
                    200,
                    json={
                        "type": "standard",
                        "pageid": 5000 + len(wiki_headers),
                        "title": entity_slug.replace("_", " "),
                        "description": "Portrait photo",
                        "originalimage": {
                            "source": f"https://upload.wikimedia.org/wikipedia/commons/a/aa/{entity_slug}.jpg",
                            "width": 900,
                            "height": 1200,
                        },
                        "content_urls": {"desktop": {"page": f"https://en.wikipedia.org/wiki/{entity_slug}"}},
                    },
                )
            # Simulate Action API missing pageimages so REST summary direct lookup runs cleanly
            return httpx.Response(200, json={"query": {"pages": {}}})

        if host in {"api.openverse.org", "images-api.nasa.gov"}:
            return httpx.Response(200, json={"results": [], "collection": {"items": []}})

        raise AssertionError(f"Unexpected host: {host}")

    entities = ["Carl Sagan", "Nikola Tesla", "Thomas Edison", "Voyager 1"]
    scenes = [
        PacedScene(
            id=f"scene_{i:03d}",
            index=i - 1,
            start_sec=float((i - 1) * 3),
            end_sec=float(i * 3),
            duration_sec=3.0,
            is_hook=True,
            spoken_line=f"Archival documentary photo of {entity}.",
            words=[],
        )
        for i, entity in enumerate(entities, start=1)
    ]
    plans = {
        sc.id: SceneVisualPlan(
            scene_id=sc.id,
            visual_query=entity,
            fallback_query="historic documentary",
            visual_keywords=entity.lower().split(),
            source="gemini",
            preferred_media_type="real_photo",
            entity_focus=entity,
        )
        for sc, entity in zip(scenes, entities)
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client, sleep_fn=lambda _d: asyncio.sleep(0))
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(enable_real_photos=True),
            story_theme="history of science",
        )

    # commons.wikimedia.org paused after 2 TCP reset hits, emitting 1 summary warning, while wikipedia NEVER paused
    assert commons_calls == 2
    wikimedia_pause_warnings = [w for w in result.warnings if "wikimedia paused" in w.lower()]
    wikipedia_pause_warnings = [w for w in result.warnings if "wikipedia paused" in w.lower()]
    assert len(wikimedia_pause_warnings) == 1
    assert wikipedia_pause_warnings == []

    # All 4 named entities resolved vertical HD Wikipedia portraits directly and sent compliant UA headers
    assert len(wiki_headers) >= 4
    for ua, api_ua in wiki_headers:
        assert ua == FOXET_USER_AGENT
        assert api_ua == FOXET_USER_AGENT

    for sc in scenes:
        match = result.matches_by_scene_id[sc.id]
        assert match.selected_clip is not None, f"Missing portrait for {sc.id}"
        assert match.selected_clip.provider == "wikipedia"
        assert match.selected_clip.media_type == "image"


# 2. Deduplicate Coverr 401/403 auth failure warnings
@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 401])
async def test_coverr_auth_error_emits_single_warning_across_concurrent_scenes(status_code: int) -> None:
    coverr_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal coverr_calls
        if request.url.host == "api.coverr.co":
            coverr_calls += 1
            return httpx.Response(status_code, json={"error": "Forbidden"})
        if request.url.host == "pixabay.com":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": vid,
                            "duration": 12,
                            "tags": "deep space rocket launch stars",
                            "user": "SpaceCam",
                            "user_id": vid,
                            "pageURL": f"https://pixabay.com/videos/id-{vid}/",
                            "videos": {
                                "large": {"url": f"https://cdn.pixabay.com/{vid}.mp4", "width": 1920, "height": 1080}
                            },
                        }
                        for vid in (8101, 8102, 8103, 8104)
                    ]
                },
            )
        raise AssertionError(f"Unexpected host {request.url.host}")

    scenes = [
        PacedScene(
            id=f"scene_{i:03d}",
            index=i - 1,
            start_sec=float((i - 1) * 3),
            end_sec=float(i * 3),
            duration_sec=3.0,
            is_hook=True,
            spoken_line=f"Rocket launch phase {i} climbing into deep space.",
            words=[],
        )
        for i in range(1, 5)
    ]
    plans = {
        sc.id: SceneVisualPlan(
            scene_id=sc.id,
            visual_query=f"rocket launch space {i}",
            fallback_query="deep space stars",
            visual_keywords=["rocket", "launch", "space"],
            source="gemini",
            preferred_media_type="video",
        )
        for i, sc in enumerate(scenes, start=1)
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client, max_concurrency_per_provider=1)
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(),
            StoredSettings(coverr_api_key="invalid_cv_key", pixabay_api_key="valid_pb_key", enable_real_photos=False),
            story_theme="deep space exploration",
        )

    assert coverr_calls == 1
    coverr_warnings = [w for w in result.warnings if "coverr" in w.lower()]
    assert len(coverr_warnings) == 1
    assert f"HTTP {status_code}" in coverr_warnings[0]
    assert "401" not in coverr_warnings[0] or status_code == 401
    assert "403" not in coverr_warnings[0] or status_code == 403


# 3. Last 3 stock-footage edge cases: electricity homonyms, paint bubbles, and checkout UI
@pytest.mark.asyncio
async def test_story_sanitizes_electricity_homonym_distance_and_screen_queries(tmp_path: Path) -> None:
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Alternating current carried power lines across entire cities.",
            words=[],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=3.0,
            end_sec=6.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Voyager drifted billions of miles away.",
            words=[],
        ),
        PacedScene(
            id="scene_003",
            index=2,
            start_sec=6.0,
            end_sec=9.0,
            duration_sec=3.0,
            is_hook=False,
            spoken_line="Images beamed back to our screens.",
            words=[],
        ),
    ]

    local_plans, _ = extract_local_visual_queries(
        " ".join(s.spoken_line for s in scenes),
        scenes,
    )
    assert "current" not in local_plans["scene_001"].visual_query.lower()

    class _MockGenAIClient:
        class _Models:
            def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
                payload = {
                    "story_theme": "deep space exploration",
                    "scenes": [
                        {
                            "scene_id": "scene_001",
                            "visual_query": "alternating current energy",
                            "fallback_query": "high voltage electricity",
                            "visual_keywords": ["electric", "grid"],
                            "preferred_media_type": "video",
                            "prefers_real_photo": False,
                        },
                        {
                            "scene_id": "scene_002",
                            "visual_query": "desert highway distance",
                            "fallback_query": "deep space stars",
                            "visual_keywords": ["distance", "miles"],
                            "preferred_media_type": "video",
                            "prefers_real_photo": False,
                        },
                        {
                            "scene_id": "scene_003",
                            "visual_query": "laptop computer screen",
                            "fallback_query": "mission control screens",
                            "visual_keywords": ["screens", "data"],
                            "preferred_media_type": "video",
                            "prefers_real_photo": False,
                        },
                    ],
                }
                return type("Resp", (), {"text": json.dumps(payload)})()

        models = _Models()

    cfg = AppConfig(data_dir=tmp_path / "data")
    story = StoryService(cfg, client_factory=lambda _k: _MockGenAIClient())
    stored = SettingsStore(cfg).save(StoredSettings(gemini_api_key="gm_test_key_9999"))
    res = await story.generate_visual_queries(
        " ".join(s.spoken_line for s in scenes),
        scenes,
        GenerationSettings(),
        stored,
    )
    assert res.plans_by_scene_id["scene_001"].visual_query in {
        "electric arc lightning",
        "high voltage electricity",
    }
    assert res.plans_by_scene_id["scene_002"].visual_query == "deep space stars galaxy"
    assert res.plans_by_scene_id["scene_003"].visual_query == "mission control computer monitors"


def test_visual_judge_penalizes_ocean_current_paint_bubbles_and_checkout_ui() -> None:
    def _clip(clip_id: str, title: str) -> MediaClip:
        return MediaClip(
            id=f"pixabay:{clip_id}",
            provider="pixabay",
            provider_id=clip_id,
            media_type="video",
            title=title,
            video_url="https://cdn.pixabay.com/test.mp4",
            preview_url="https://cdn.pixabay.com/test_prev.mp4",
            thumbnail_url=None,
            duration_sec=10.0,
            width=1920,
            height=1080,
            aspect_ratio=1.7778,
            match_score=0.5,
            attribution=SourceAttribution(
                provider="pixabay",
                creator_name="StockUser",
                source_url="https://pixabay.com/videos/id-1/",
                license="Pixabay Content License",
            ),
        )

    # Trap A: Ocean waves on alternating current scene
    elec_plan = SceneVisualPlan(
        scene_id="s1",
        visual_query="high voltage electricity",
        fallback_query="electric grid lines",
        visual_keywords=["electricity", "current"],
        source="gemini",
        preferred_media_type="video",
    )
    ocean_score = compute_lite_match_score(
        _clip("ocean_1", "ocean waves sea current electricity glow"),
        scene_duration=3.0,
        spoken_line="Alternating current surged across the city grid.",
        plan=elec_plan,
        video_format="16:9",
        story_theme="war of the currents",
    )
    assert ocean_score <= 0.25

    # Trap B: Abstract acrylic paint / oil bubbles tagged with "space cosmos"
    planets_plan = SceneVisualPlan(
        scene_id="s2",
        visual_query="giant swirling planets space",
        fallback_query="jupiter saturn cosmos",
        visual_keywords=["planets", "space", "cosmos"],
        source="gemini",
        preferred_media_type="video",
    )
    paint_score = compute_lite_match_score(
        _clip("paint_1", "colorful acrylic paint oil bubbles ink space cosmos planets"),
        scene_duration=3.0,
        spoken_line="Voyager drifted past giant swirling planets in deep space.",
        plan=planets_plan,
        video_format="16:9",
        story_theme="deep space exploration",
    )
    assert paint_score <= 0.25

    # Trap C: PayPal / checkout / credit card security code form on "screens" scene
    screens_plan = SceneVisualPlan(
        scene_id="s3",
        visual_query="mission control computer monitors",
        fallback_query="space telemetry screens",
        visual_keywords=["screens", "monitors", "telemetry"],
        source="gemini",
        preferred_media_type="video",
    )
    checkout_score = compute_lite_match_score(
        _clip("checkout_1", "paypal checkout credit card security code computer monitors"),
        scene_duration=3.0,
        spoken_line="Scientists stared at mission control screens around the world.",
        plan=screens_plan,
        video_format="16:9",
        story_theme="deep space exploration",
    )
    assert checkout_score <= 0.25

    # Control: Checkout clip IS permitted when script explicitly asks for online payment checkout
    payment_plan = SceneVisualPlan(
        scene_id="s4",
        visual_query="online checkout credit card",
        fallback_query="ecommerce payment screen",
        visual_keywords=["checkout", "payment", "credit", "card"],
        source="gemini",
        preferred_media_type="video",
    )
    allowed_checkout = compute_lite_match_score(
        _clip("checkout_ok", "paypal checkout credit card security code"),
        scene_duration=3.0,
        spoken_line="Customers enter a credit card on the online checkout screen.",
        plan=payment_plan,
        video_format="16:9",
        story_theme="ecommerce payment security",
    )
    assert allowed_checkout >= 0.45
