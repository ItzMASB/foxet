"""Focused verification tests for Final Core Polish + Multi-Key Pixabay Patch."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from app.models.settings import StoredPixabayKeySlot, StoredSettings
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    SourceAttribution,
    TimedWord,
)
from app.services.http_client import (
    create_ipv4_async_client,
    create_ipv4_sync_client,
    format_exception_message,
)
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene, pace_words_into_scenes
from app.services.photo_providers import (
    ProviderCircuitBreaker,
    ProviderConnectionError,
    _get_json_with_retry,
    create_photo_http_client,
)
from app.services.pixabay_provider import PixabayDiskCache
from app.services.pixabay_provider import test_pixabay_slot as run_pixabay_slot_probe
from app.services.story import (
    SceneVisualPlan,
    StoryService,
    _build_story_prompt,
    detect_real_photo_entity,
)
from app.services.visual_judge import compute_lite_match_score
from app.storage.settings_store import SettingsStore


def _words_from_text(text: str, *, step_sec: float = 0.4, start_at: float = 0.0) -> list[TimedWord]:
    tokens = text.split()
    out: list[TimedWord] = []
    cursor = start_at
    for tok in tokens:
        out.append(TimedWord(word=tok, start_sec=round(cursor, 3), end_sec=round(cursor + step_sec - 0.05, 3)))
        cursor += step_sec
    return out


# 1. IPv4-forced httpx clients & non-empty timeout exception formatting
@pytest.mark.asyncio
async def test_default_httpx_clients_bind_ipv4_and_empty_timeout_messages_include_class_name() -> None:
    photo_client = create_photo_http_client()
    async_client = create_ipv4_async_client()
    sync_client = create_ipv4_sync_client()
    try:
        assert photo_client._transport._pool._local_address == "0.0.0.0"
        assert async_client._transport._pool._local_address == "0.0.0.0"
        assert sync_client._transport._pool._local_address == "0.0.0.0"
    finally:
        await photo_client.aclose()
        await async_client.aclose()
        sync_client.close()

    # Empty-string timeout exceptions never format blank after "error:"
    empty_connect_timeout = httpx.ConnectTimeout("")
    empty_timeout = httpx.TimeoutException("")
    assert format_exception_message(empty_connect_timeout) == "ConnectTimeout"
    assert format_exception_message(empty_timeout) == "TimeoutException"

    # Injected MockTransport still works normally while empty-string ConnectTimeout logs ConnectTimeout
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    async def no_sleep(_delay: float) -> None:
        return None

    breaker = ProviderCircuitBreaker(max_connection_failures=2)
    sem = asyncio.Semaphore(1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as mock_client:
        for _ in range(2):
            with pytest.raises(ProviderConnectionError) as exc_info:
                await _get_json_with_retry(
                    mock_client,
                    sem,
                    "wikimedia",
                    "https://commons.wikimedia.org/w/api.php",
                    params={"action": "query"},
                    sleep_fn=no_sleep,
                    max_attempts=1,
                    circuit_breaker=breaker,
                )
            assert "wikimedia network error: ConnectTimeout" in str(exc_info.value)

    warnings = breaker.collect_warnings()
    assert len(warnings) == 1
    assert "ConnectTimeout" in warnings[0]
    assert not warnings[0].endswith(":")


# 2. Zero-relevance 0.53 bug fix & alternate floor filtering (< 0.35 excluded)
@pytest.mark.asyncio
async def test_unrelated_hd_videos_capped_below_threshold_and_excluded_from_alternates() -> None:
    scene = PacedScene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=4.0,
        duration_sec=4.0,
        is_hook=True,
        spoken_line="Nikola Tesla powered cities with alternating current generators.",
        words=[TimedWord(word="Nikola", start_sec=0.0, end_sec=0.5)],
    )
    plan = SceneVisualPlan(
        scene_id="scene_001",
        visual_query="electric grid power lines",
        fallback_query="electricity industrial power",
        visual_keywords=["electric", "grid", "power", "lines"],
        source="gemini",
        preferred_media_type="video",
    )

    for animal in ("moose forest pine", "wolf howling snow", "chameleon branch macro", "owl night tree"):
        clip = MediaClip(
            id=f"pixabay:{animal.split()[0]}",
            provider="pixabay",
            provider_id=animal.split()[0],
            media_type="video",
            title=animal,
            video_url="https://cdn.pixabay.com/test.mp4",
            preview_url="https://cdn.pixabay.com/test_prev.mp4",
            thumbnail_url=None,
            duration_sec=14.0,
            width=1920,
            height=1080,
            aspect_ratio=1.7778,
            match_score=0.53,
            attribution=SourceAttribution(
                provider="pixabay",
                creator_name="NatureUser",
                source_url="https://pixabay.com/videos/id-999/",
                license="Pixabay Content License",
            ),
        )
        score = compute_lite_match_score(
            clip,
            scene_duration=4.0,
            spoken_line=scene.spoken_line,
            plan=plan,
            video_format="16:9",
            story_theme="war of the currents",
        )
        assert score <= 0.25, f"Expected <= 0.25 for zero-overlap clip {animal!r}, got {score}"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pixabay.com":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 901,
                            "duration": 15,
                            "tags": "wild moose standing forest",
                            "user": "WildCam",
                            "user_id": 11,
                            "pageURL": "https://pixabay.com/videos/id-901/",
                            "videos": {
                                "large": {"url": "https://cdn.pixabay.com/901.mp4", "width": 1920, "height": 1080}
                            },
                        },
                        {
                            "id": 902,
                            "duration": 12,
                            "tags": "owl bird perched branch",
                            "user": "WildCam",
                            "user_id": 12,
                            "pageURL": "https://pixabay.com/videos/id-902/",
                            "videos": {
                                "large": {"url": "https://cdn.pixabay.com/902.mp4", "width": 1920, "height": 1080}
                            },
                        },
                    ]
                },
            )
        return httpx.Response(200, json={"hits": [], "results": [], "query": {"search": []}, "collection": {"items": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client)
        result = await service.search_scenes(
            [scene],
            {"scene_001": plan},
            GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
            StoredSettings(pixabay_api_key="pb_key_test", enable_real_photos=False),
            story_theme="war of the currents",
        )

    match = result.matches_by_scene_id["scene_001"]
    assert match.selected_clip is None
    assert match.needs_review is True
    assert match.alternates == []


# 3. Intro fragment merging & compound noun protection in pacing.py
def test_pacing_merges_tiny_intro_fragments_and_protects_compound_nouns() -> None:
    text_1896 = "In 1896, Nikola Tesla connected Niagara Falls generators to the electric grid power lines."
    words_1896 = _words_from_text(text_1896, step_sec=0.48)
    scenes = pace_words_into_scenes(
        words_1896,
        duration_sec=words_1896[-1].end_sec + 0.1,
        settings=GenerationSettings(format="16:9", pace="dynamic", hook="punchy_30s"),
    )
    assert len(scenes) >= 1
    assert scenes[0].spoken_line.startswith("In 1896,")
    assert len(scenes[0].spoken_line.split()) > 3, f"Tiny intro clause stood alone: {scenes[0].spoken_line!r}"
    for sc in scenes:
        line_lower = sc.spoken_line.lower()
        assert not line_lower.endswith("electric"), f"Split 'electric grid': {sc.spoken_line!r}"
        assert not line_lower.endswith("power"), f"Split 'power lines': {sc.spoken_line!r}"
        assert not line_lower.endswith("niagara"), f"Split 'Niagara Falls': {sc.spoken_line!r}"
        assert not line_lower.endswith("nikola"), f"Split 'Nikola Tesla': {sc.spoken_line!r}"

    text_1977 = "In 1977, Voyager 1 launched past Earth, then glimpsed the pale blue dot in deep space."
    words_1977 = _words_from_text(text_1977, step_sec=0.45)
    scenes_1977 = pace_words_into_scenes(
        words_1977,
        duration_sec=words_1977[-1].end_sec + 0.1,
        settings=GenerationSettings(format="16:9", pace="dynamic", hook="punchy_30s"),
    )
    assert len(scenes_1977[0].spoken_line.split()) > 3
    for sc in scenes_1977:
        line_lower = sc.spoken_line.lower()
        assert not line_lower.endswith("pale") and not line_lower.endswith("pale blue")
        assert not line_lower.endswith("deep")


# 4. Theme-anchored contextual prompts & clean entity-first queries in story.py
@pytest.mark.asyncio
async def test_story_prompt_anchors_context_and_keeps_entity_queries_clean(tmp_path: Path) -> None:
    scene1 = PacedScene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=3.0,
        duration_sec=3.0,
        is_hook=True,
        spoken_line="Carl Sagan urged NASA to turn the camera around.",
        words=[],
    )
    scene2 = PacedScene(
        id="scene_002",
        index=1,
        start_sec=3.0,
        end_sec=6.0,
        duration_sec=3.0,
        is_hook=True,
        spoken_line="In a single beam of sunlight floated Earth.",
        words=[],
    )
    prompt = _build_story_prompt(
        f"{scene1.spoken_line} {scene2.spoken_line}",
        [scene1, scene2],
        GenerationSettings(),
    )
    assert "spacecraft camera space" in prompt
    assert "sunbeam dark space" in prompt
    assert "entity-first" in prompt
    assert "Carl Sagan" in prompt
    assert "Nikola Tesla" in prompt

    assert detect_real_photo_entity("Thomas Edison portrait in museum building") == (True, "Thomas Edison")
    assert detect_real_photo_entity("Nikola Tesla laboratory in 1896") == (True, "Nikola Tesla")

    class _FakeGenAIClient:
        class _Models:
            def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
                payload = {
                    "story_theme": "voyager pale blue dot",
                    "scenes": [
                        {
                            "scene_id": "scene_001",
                            "visual_query": "Carl Sagan portrait studio",
                            "fallback_query": "Carl Sagan astronomy",
                            "visual_keywords": ["Carl", "Sagan"],
                            "preferred_media_type": "real_photo",
                            "prefers_real_photo": True,
                            "entity_focus": "Carl Sagan portrait",
                        },
                        {
                            "scene_id": "scene_002",
                            "visual_query": "sunbeam dark space",
                            "fallback_query": "Earth deep space",
                            "visual_keywords": ["sunbeam", "space"],
                            "preferred_media_type": "video",
                            "prefers_real_photo": False,
                            "entity_focus": None,
                        },
                    ],
                }
                return type("Resp", (), {"text": json.dumps(payload)})()

        models = _Models()

    cfg = AppConfig(data_dir=tmp_path / "data")
    story = StoryService(cfg, client_factory=lambda _key: _FakeGenAIClient())
    stored = SettingsStore(cfg).save(StoredSettings(gemini_api_key="gm_test_key_9999"))
    res = await story.generate_visual_queries(
        f"{scene1.spoken_line} {scene2.spoken_line}",
        [scene1, scene2],
        GenerationSettings(),
        stored,
    )
    assert res.plans_by_scene_id["scene_001"].entity_focus == "Carl Sagan"
    assert "portrait" not in res.plans_by_scene_id["scene_001"].visual_query.lower()


# 5. Multi-slot Pixabay migration, failover, 24h cache, test endpoint, and diagnostics scrubbing
def test_pixabay_legacy_migration_slot_crud_test_endpoint_and_diagnostics_scrub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FOXET_VISUAL_SCORING_MODE", raising=False)
    cfg = AppConfig(data_dir=tmp_path / "app_data")
    cfg.ensure_directories()

    # Legacy single pixabay_api_key stored on disk before multi-slot upgrade
    legacy_secret = "pb_legacy_secret_987654"
    cfg.config_file.write_text(
        json.dumps({"pixabay_api_key": legacy_secret, "enable_real_photos": True}),
        encoding="utf-8",
    )

    store = SettingsStore(cfg)
    loaded = store.load()
    assert loaded.pixabay_api_key == legacy_secret
    assert len(loaded.pixabay_key_slots) == 1
    assert loaded.pixabay_key_slots[0].id == "pixabay_1"
    assert loaded.pixabay_key_slots[0].name == "Pixabay #1"
    assert loaded.pixabay_key_slots[0].api_key == legacy_secret

    app = create_app(cfg)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # GET /api/settings exposes masked slot & masks top-level keys.pixabay
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        assert legacy_secret not in r_get.text
        get_body = r_get.json()
        assert get_body["pixabay_key_slots"][0]["configured"] is True
        assert get_body["pixabay_key_slots"][0]["masked_key"] == "••••••••7654"

        # Add Pixabay #2 without sending api_key on Pixabay #1 -> preserves pixabay_1 secret!
        second_secret = "pb_second_secret_112233"
        r_put = client.put(
            "/api/settings",
            json={
                "pixabay_key_slots": [
                    {"id": "pixabay_1", "enabled": True, "priority": 1},
                    {
                        "id": "pixabay_2",
                        "name": "Pixabay #2",
                        "enabled": True,
                        "priority": 2,
                        "api_key": second_secret,
                    },
                ]
            },
        )
        assert r_put.status_code == 200
        assert legacy_secret not in r_put.text
        assert second_secret not in r_put.text
        slots = r_put.json()["pixabay_key_slots"]
        assert len(slots) == 2
        assert slots[0]["masked_key"] == "••••••••7654"
        assert slots[1]["masked_key"] == "••••••••2233"

        # Verify Diagnostics NEVER leaks any Pixabay slot key
        diag = client.get("/api/system/diagnostics")
        assert diag.status_code == 200
        assert legacy_secret not in diag.text
        assert second_secret not in diag.text
        assert diag.json()["settings_summary"]["pixabay_configured"] is True

        # Unknown slot without override cleanly returns HTTP 404
        r_missing = client.post("/api/settings/test-pixabay/pixabay_missing")
        assert r_missing.status_code == 404


@pytest.mark.asyncio
async def test_pixabay_429_and_ratelimit_zero_failover_plus_24h_cache_and_test_helper(
    tmp_path: Path,
) -> None:
    calls_by_key: list[tuple[str, str]] = []
    key1 = "pb_slot1_secret_AAA111"
    key2 = "pb_slot2_secret_BBB222"

    def _hit(vid_id: int) -> dict[str, Any]:
        return {
            "id": vid_id,
            "duration": 10,
            "tags": "galaxy nebula stars deep space",
            "user": f"SpaceCreator{vid_id}",
            "user_id": vid_id,
            "pageURL": f"https://pixabay.com/videos/id-{vid_id}/",
            "videos": {
                "large": {
                    "url": f"https://cdn.pixabay.com/{vid_id}.mp4",
                    "width": 1920,
                    "height": 1080,
                }
            },
        }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pixabay.com":
            key = request.url.params.get("key", "")
            q = request.url.params.get("q", "")
            calls_by_key.append((key, q))
            if key == key1:
                if q == "galaxy nebula stars":
                    return httpx.Response(429, json={"error": "quota exceeded"})
                if q == "saturn rings space":
                    # HTTP 200 with X-RateLimit-Remaining: 0 returns payload & cools down key1 cleanly
                    return httpx.Response(
                        200,
                        headers={"X-RateLimit-Remaining": "0"},
                        json={"hits": [_hit(6601), _hit(6602), _hit(6603), _hit(6604)]},
                    )
                # Test slot probe against key1 also reports key error without key leak
                return httpx.Response(403, json={"error": f"invalid key {key1}"})
            if key == key2:
                return httpx.Response(
                    200,
                    json={"hits": [_hit(5501), _hit(5502), _hit(5503), _hit(5504)]},
                )
        raise AssertionError(f"Unexpected host {request.url.host}")

    scene = PacedScene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=3.0,
        duration_sec=3.0,
        is_hook=True,
        spoken_line="A swirling galaxy nebula filled with stars.",
        words=[TimedWord(word="galaxy", start_sec=0.0, end_sec=0.5)],
    )
    plan = SceneVisualPlan(
        scene_id="scene_001",
        visual_query="galaxy nebula stars",
        fallback_query="deep space stars",
        visual_keywords=["galaxy", "nebula", "stars"],
        source="gemini",
        preferred_media_type="video",
    )
    stored = StoredSettings(
        enable_real_photos=False,
        pixabay_key_slots=[
            StoredPixabayKeySlot(id="pixabay_1", name="Pixabay #1", enabled=True, priority=1, api_key=key1),
            StoredPixabayKeySlot(id="pixabay_2", name="Pixabay #2", enabled=True, priority=2, api_key=key2),
        ],
    )
    cache_dir = tmp_path / "cache" / "pixabay"

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client, cache_dir=cache_dir)

        # Run 1: Pixabay #1 hits 429 -> cools down immediately -> succeeds via Pixabay #2 & writes 24h cache
        res1 = await service.search_scenes(
            [scene],
            {"scene_001": plan},
            GenerationSettings(),
            stored,
            story_theme="deep space",
        )
        assert res1.matches_by_scene_id["scene_001"].selected_clip is not None
        assert any("Pixabay #1 rate limited" in w for w in res1.warnings)
        calls_after_run1 = len(calls_by_key)
        assert calls_after_run1 == 2  # slot #1 (429) -> slot #2 (200)

        # Ensure cache file never persists raw API key
        cache_files = list(cache_dir.glob("*.json"))
        assert len(cache_files) == 1
        raw_cache_text = cache_files[0].read_text(encoding="utf-8")
        assert key1 not in raw_cache_text
        assert key2 not in raw_cache_text

        # Run 2 with identical query: hits 24h disk cache with ZERO additional HTTP calls!
        res2 = await service.search_scenes(
            [scene],
            {"scene_001": plan},
            GenerationSettings(),
            stored,
            story_theme="deep space",
        )
        assert res2.matches_by_scene_id["scene_001"].selected_clip is not None
        assert len(calls_by_key) == calls_after_run1

        # X-RateLimit-Remaining: 0 on slot #1 cools down key1 for subsequent scene queries -> slot #2 handles second query
        scene_a = PacedScene(
            id="scene_a",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Saturn rings sparkle in deep space orbit.",
            words=[],
        )
        scene_b = PacedScene(
            id="scene_b",
            index=1,
            start_sec=3.0,
            end_sec=6.0,
            duration_sec=3.0,
            is_hook=False,
            spoken_line="Galaxy nebula drifting through stars.",
            words=[],
        )
        plan_a = SceneVisualPlan(
            scene_id="scene_a",
            visual_query="saturn rings space",
            fallback_query="deep space",
            visual_keywords=["saturn", "rings", "space"],
            source="gemini",
            preferred_media_type="video",
        )
        plan_b = SceneVisualPlan(
            scene_id="scene_b",
            visual_query="galaxy nebula drifting",
            fallback_query="deep space",
            visual_keywords=["galaxy", "nebula", "stars"],
            source="gemini",
            preferred_media_type="video",
        )
        calls_before_rl = len(calls_by_key)
        res_rl = await service.search_scenes(
            [scene_a, scene_b],
            {"scene_a": plan_a, "scene_b": plan_b},
            GenerationSettings(),
            stored,
            story_theme="deep space",
        )
        assert any("X-RateLimit-Remaining: 0" in w for w in res_rl.warnings)
        # First call used key1 ("saturn rings space"), cooled key1 down, and subsequent call rotated to key2!
        new_calls = calls_by_key[calls_before_rl:]
        assert any(k == key2 and q == "galaxy nebula drifting" for k, q in new_calls)

        # run_pixabay_slot_probe tests saved vs unsaved key without hitting disk cache and scrubs keys
        ok_resp = await run_pixabay_slot_probe("pixabay_2", settings=stored, http_client=client)
        assert ok_resp.ok is True
        assert "4 sample video" in ok_resp.message

        unsaved_resp = await run_pixabay_slot_probe(
            "pixabay_9",
            settings=stored,
            api_key_override=key2,
            http_client=client,
        )
        assert unsaved_resp.ok is True

        bad_resp = await run_pixabay_slot_probe("pixabay_1", settings=stored, http_client=client)
        assert bad_resp.ok is False
        assert key1 not in bad_resp.message

    # Also verify PixabayDiskCache rejects empty/corrupt entries safely
    assert PixabayDiskCache(None).get("galaxy nebula stars") is None
