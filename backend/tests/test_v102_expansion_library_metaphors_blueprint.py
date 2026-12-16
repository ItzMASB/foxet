"""v1.0.2 regression suite: multi-source expansion, local B-roll library, micro-fragment merges, 3-tier metaphors, no-blank fallback, clean alternates, reroll-weak, and blueprint export/import."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.main import create_app
from app.models.settings import StoredAIProviderSlot, StoredPixabayKeySlot, StoredSettings
from app.models.timeline import (
    AudioSource,
    GenerationSettings,
    MediaClip,
    ProjectInfo,
    Scene,
    SourceAttribution,
    TimedWord,
    Timeline,
    TimelineMetadata,
)
from app.services.coverr_provider import CoverrAuthError, search_coverr
from app.services.export_artifacts import write_credits_txt
from app.services.llm_router import LLMRouter
from app.services.media_library import MIN_LIBRARY_AI_SCORE, MediaLibraryService
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene, pace_words_into_scenes
from app.services.pexels_provider import search_pexels_photos, search_pexels_videos
from app.services.photo_providers import (
    ProviderCircuitBreaker,
    probe_unsplash_live,
    search_unsplash,
    search_wikimedia,
)
from app.services.pixabay_provider import (
    PixabayDiskCache,
    fetch_pixabay_payload_with_failover,
    normalize_pixabay_photos,
)
from app.services.story import (
    SceneVisualPlan,
    StoryService,
    extract_local_visual_queries,
)
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore


async def _noop_sleep(_delay: float) -> None:
    return None


@pytest.mark.asyncio
async def test_pexels_optional_search_silent_skip_and_diagnostics_health(
    isolated_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    monkeypatch.delenv("UNSPLASH_ACCESS_KEY", raising=False)

    seen_urls: list[str] = []
    seen_auths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_auths.append(request.headers.get("Authorization", ""))
        if request.url.host == "api.pexels.com" and request.url.path == "/videos/search":
            return httpx.Response(
                200,
                json={
                    "videos": [
                        {
                            "id": 9001,
                            "duration": 10,
                            "url": "https://www.pexels.com/video/ocean-waves-sunrise-9001/",
                            "image": "https://images.pexels.com/9001.jpg",
                            "user": {"name": "Ocean Studio", "url": "https://www.pexels.com/@ocean"},
                            "video_files": [
                                {
                                    "file_type": "video/mp4",
                                    "quality": "sd",
                                    "width": 640,
                                    "height": 360,
                                    "link": "https://videos.pexels.com/9001_sd.mp4",
                                },
                                {
                                    "file_type": "video/mp4",
                                    "quality": "hd",
                                    "width": 1920,
                                    "height": 1080,
                                    "link": "https://videos.pexels.com/9001_hd.mp4",
                                },
                            ],
                        },
                        {
                            "id": 9002,
                            "duration": 10,
                            "url": "https://www.pexels.com/video/midjourney-ai-generated-9002/",
                            "video_files": [
                                {
                                    "file_type": "video/mp4",
                                    "quality": "hd",
                                    "width": 1920,
                                    "height": 1080,
                                    "link": "https://videos.pexels.com/9002_hd.mp4",
                                }
                            ],
                        },
                    ]
                },
            )
        if request.url.host == "api.pexels.com" and request.url.path == "/v1/search":
            return httpx.Response(
                200,
                json={
                    "photos": [
                        {
                            "id": 8001,
                            "width": 1920,
                            "height": 1280,
                            "alt": "Roman colosseum stone arches sunset",
                            "url": "https://www.pexels.com/photo/roman-colosseum-8001/",
                            "photographer": "Marcus",
                            "src": {
                                "large2x": "https://images.pexels.com/photos/8001/large2x.jpg",
                                "medium": "https://images.pexels.com/photos/8001/med.jpg",
                            },
                        },
                        {
                            "id": 8002,
                            "width": 800,
                            "height": 600,
                            "alt": "Low resolution street",
                            "url": "https://www.pexels.com/photo/lowres-8002/",
                            "src": {"large2x": "https://images.pexels.com/photos/8002.jpg"},
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sem = asyncio.Semaphore(4)
        # 1) Empty key silently skips without any HTTP call
        assert await search_pexels_videos(client, sem, "", "ocean waves", _noop_sleep) == []
        assert await search_pexels_photos(client, sem, "", "roman colosseum", _noop_sleep) == []
        assert seen_urls == []

        # 2) Valid key sends Authorization header, picks HD MP4, skips AI/sub-HD items
        secret_px = "PX_SECRET_55551111"
        vids = await search_pexels_videos(client, sem, secret_px, "ocean waves", _noop_sleep)
        photos = await search_pexels_photos(client, sem, secret_px, "roman colosseum", _noop_sleep)
        assert len(vids) == 1
        assert vids[0].id == "pexels:9001"
        assert vids[0].video_url == "https://videos.pexels.com/9001_hd.mp4"
        assert vids[0].attribution.license == "Pexels License"
        assert len(photos) == 1
        assert photos[0].id == "pexels:photo_8001"
        assert photos[0].media_type == "image"
        assert all(auth == secret_px for auth in seen_auths)

        # 3) MediaSearchService omits Pexels when unconfigured and queries it when configured
        seen_urls.clear()
        search_svc = MediaSearchService(http_client=client, sleep_fn=_noop_sleep)
        scene = PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Ocean waves crash at sunrise.",
            words=[TimedWord(word="Ocean", start_sec=0.0, end_sec=0.4)],
        )
        plans = {
            "scene_001": SceneVisualPlan(
                scene_id="scene_001",
                visual_query="ocean waves sunrise",
                visual_keywords=["ocean", "waves", "sunrise"],
                source="fallback",
                metaphor_query="shoreline tide morning",
                broad_query="coastal ocean",
                preferred_media_type="video",
            )
        }
        res_without = await search_svc.search_scenes(
            [scene],
            plans,
            GenerationSettings(),
            StoredSettings(enable_real_photos=False),
            story_theme="coastal ocean",
        )
        assert not any("api.pexels.com" in u for u in seen_urls)
        assert "pexels" not in res_without.providers_queried

        res_with = await search_svc.search_scenes(
            [scene],
            plans,
            GenerationSettings(),
            StoredSettings(pexels_api_key=secret_px, enable_real_photos=False),
            story_theme="coastal ocean",
        )
        assert any("api.pexels.com/videos/search" in u for u in seen_urls)
        assert "pexels" in res_with.providers_queried
        assert res_with.matches_by_scene_id["scene_001"].selected_clip is not None
        assert res_with.matches_by_scene_id["scene_001"].selected_clip.id == "pexels:9001"

    # 4) Settings masking + /api/providers/health + /api/system/diagnostics secret scrubbing
    raw_px = "PX_LIVE_KEY_88887777"
    raw_un = "UN_LIVE_KEY_66665555"

    def health_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.pexels.com":
            assert request.headers.get("Authorization") == raw_px
            return httpx.Response(200, json={"videos": [], "photos": []})
        if request.url.host == "api.unsplash.com":
            assert request.headers.get("Authorization") == f"Client-ID {raw_un}"
            return httpx.Response(200, json={"results": []})
        if request.url.host == "en.wikipedia.org":
            return httpx.Response(200, json={"title": "Earth"})
        return httpx.Response(404)

    async_health_client = httpx.AsyncClient(transport=httpx.MockTransport(health_handler))
    app = create_app(
        isolated_config,
        media_search_service=MediaSearchService(http_client=async_health_client, sleep_fn=_noop_sleep),
    )
    try:
        with TestClient(app, base_url="http://127.0.0.1") as client:
            put_resp = client.put(
                "/api/settings",
                json={
                    "pexels_api_key": raw_px,
                    "unsplash_access_key": raw_un,
                    "reuse_past_project_media": False,
                },
            )
            assert put_resp.status_code == 200
            assert raw_px not in put_resp.text
            assert raw_un not in put_resp.text
            body = put_resp.json()
            assert body["keys"]["pexels"]["configured"] is True
            assert body["keys"]["unsplash"]["configured"] is True
            assert body["reuse_past_project_media"] is False

            diag_resp = client.get("/api/system/diagnostics")
            assert diag_resp.status_code == 200
            assert raw_px not in diag_resp.text
            assert raw_un not in diag_resp.text
            summary = diag_resp.json()["settings_summary"]
            assert summary["pexels_configured"] is True
            assert summary["unsplash_configured"] is True
            assert summary["reuse_past_project_media"] is False

            health_resp = client.get("/api/providers/health?live=true")
            assert health_resp.status_code == 200
            by_id = {p["id"]: p for p in health_resp.json()["providers"]}
            assert by_id["pexels"]["status"] == "green"
            assert by_id["unsplash"]["status"] == "green"
            assert raw_px not in health_resp.text
            assert raw_un not in health_resp.text
    finally:
        await async_health_client.aclose()


@pytest.mark.asyncio
async def test_coverr_auth_401_403_and_pixabay_photo_24h_cache(tmp_path: Path) -> None:
    seen_coverr_headers: list[dict[str, str]] = []
    pixabay_photo_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pixabay_photo_calls
        if request.url.host == "api.coverr.co":
            seen_coverr_headers.append(dict(request.headers))
            code = 401 if request.url.params.get("query") == "test401" else 403
            return httpx.Response(code, json={"message": "Forbidden"})
        if request.url.host == "pixabay.com" and request.url.path == "/api/":
            pixabay_photo_calls += 1
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 441,
                            "tags": "ancient roman colosseum architecture",
                            "imageWidth": 1920,
                            "imageHeight": 1280,
                            "largeImageURL": "https://cdn.pixabay.com/colosseum_441.jpg",
                            "webformatURL": "https://cdn.pixabay.com/colosseum_441_web.jpg",
                            "user": "HistPhoto",
                            "user_id": "12",
                            "pageURL": "https://pixabay.com/photos/441/",
                        },
                        {
                            "id": 442,
                            "tags": "ancient colosseum engraving sketch illustration",
                            "imageWidth": 1920,
                            "imageHeight": 1280,
                            "largeImageURL": "https://cdn.pixabay.com/sketch_442.jpg",
                        },
                        {
                            "id": 443,
                            "tags": "ancient marble wall",
                            "imageWidth": 640,
                            "imageHeight": 420,
                            "largeImageURL": "https://cdn.pixabay.com/small_443.jpg",
                        },
                    ]
                },
            )
        return httpx.Response(404)

    cache = PixabayDiskCache(tmp_path / "pix_cache")
    slots = [StoredPixabayKeySlot(id="pixabay_1", name="Pixabay #1", enabled=True, priority=1, api_key="pix_test_key")]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sem = asyncio.Semaphore(4)
        with pytest.raises(CoverrAuthError) as exc_401:
            await search_coverr(client, sem, "cov_secret_abc", "test401", "16:9", _noop_sleep)
        assert exc_401.value.status_code == 401
        assert "cov_secret_abc" not in str(exc_401.value)

        with pytest.raises(CoverrAuthError) as exc_403:
            await search_coverr(client, sem, "cov_secret_abc", "test403", "16:9", _noop_sleep)
        assert exc_403.value.status_code == 403
        assert seen_coverr_headers[0]["x-api-key"] == "cov_secret_abc"
        assert seen_coverr_headers[0]["accept"] == "application/json"

        payload_1 = await fetch_pixabay_payload_with_failover(
            client=client,
            semaphore=sem,
            slots=slots,
            cooled_slot_ids=set(),
            query="ancient roman colosseum",
            sleep_fn=_noop_sleep,
            media_type="photo",
            video_format="16:9",
            disk_cache=cache,
        )
        payload_2 = await fetch_pixabay_payload_with_failover(
            client=client,
            semaphore=sem,
            slots=slots,
            cooled_slot_ids=set(),
            query="ancient roman colosseum",
            sleep_fn=_noop_sleep,
            media_type="photo",
            video_format="16:9",
            disk_cache=cache,
        )
        assert pixabay_photo_calls == 1
        assert payload_1 == payload_2
        photos = normalize_pixabay_photos(payload_2 or {}, target_format="16:9")
        assert [p.id for p in photos] == ["pixabay:photo_441"]
        assert photos[0].media_type == "image"


@pytest.mark.asyncio
async def test_unsplash_wikimedia_ipv4_fallback_openverse_fallback_and_credits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsplash_params: list[dict[str, str]] = []
    unsplash_auths: list[str] = []

    def unsplash_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.unsplash.com":
            unsplash_params.append(dict(request.url.params))
            unsplash_auths.append(request.headers.get("Authorization", ""))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "u_ok_1",
                            "width": 1920,
                            "height": 1080,
                            "alt_description": "Astronaut spacewalk Earth horizon",
                            "urls": {
                                "regular": "https://images.unsplash.com/photo-ok-1",
                                "small": "https://images.unsplash.com/photo-ok-1-sm",
                            },
                            "links": {"html": "https://unsplash.com/photos/u_ok_1"},
                            "user": {"name": "Astro Cam"},
                        },
                        {
                            "id": "u_port_2",
                            "width": 1080,
                            "height": 1920,
                            "alt_description": "Vertical galaxy shot",
                            "urls": {"regular": "https://images.unsplash.com/photo-port-2"},
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(unsplash_handler)) as uclient:
        sem = asyncio.Semaphore(4)
        u_clips = await search_unsplash(
            uclient,
            sem,
            "UNSPLASH_TEST_KEY",
            "astronaut spacewalk",
            _noop_sleep,
            video_format="16:9",
        )
        assert len(u_clips) == 1
        assert u_clips[0].provider == "unsplash"
        assert u_clips[0].attribution.license == "Unsplash License"
        assert unsplash_params[0]["orientation"] == "landscape"
        assert unsplash_auths[0] == "Client-ID UNSPLASH_TEST_KEY"

        probe = await probe_unsplash_live("UNSPLASH_TEST_KEY", http_client=uclient)
        assert probe["status"] == "green"

    # Wikimedia IPv4 fallback test using real AsyncHTTPTransport subclass failing over IPv6 -> create_ipv4_async_client
    class _IPv6FailTransport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("IPv6 route timed out", request=request)

    ipv4_client_used = False

    def _fake_ipv4_factory(**_kwargs: Any) -> httpx.AsyncClient:
        def _v4_handler(_req: httpx.Request) -> httpx.Response:
            nonlocal ipv4_client_used
            ipv4_client_used = True
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "55": {
                                "pageid": 55,
                                "title": "File:Carl Sagan Cosmos.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/Carl_Sagan.jpg",
                                        "thumburl": "https://upload.wikimedia.org/Carl_Sagan_thumb.jpg",
                                        "width": 1600,
                                        "height": 1200,
                                        "mime": "image/jpeg",
                                        "extmetadata": {
                                            "LicenseShortName": {"value": "CC-BY 4.0"},
                                            "Artist": {"value": "NASA"},
                                        },
                                    }
                                ],
                            }
                        }
                    }
                },
            )

        return httpx.AsyncClient(transport=httpx.MockTransport(_v4_handler))

    monkeypatch.setattr("app.services.photo_providers.create_ipv4_async_client", _fake_ipv4_factory)
    async with httpx.AsyncClient(transport=_IPv6FailTransport()) as ipv6_client:
        wm_clips = await search_wikimedia(
            ipv6_client,
            asyncio.Semaphore(2),
            "Carl Sagan",
            _noop_sleep,
            max_attempts=1,
            circuit_breaker=ProviderCircuitBreaker(),
        )
        assert ipv4_client_used is True
        assert len(wm_clips) == 1
        assert wm_clips[0].provider == "wikimedia"

    # Keyless Openverse automatic fallback when Wikimedia/Wikipedia return empty for real_photo scene
    seen_openverse_params: list[dict[str, str]] = []

    def openverse_fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host in ("commons.wikimedia.org", "en.wikipedia.org"):
            return httpx.Response(200, json={"query": {"pages": {}}})
        if request.url.host == "api.openverse.org":
            seen_openverse_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "ov_sagan_1",
                            "title": "Carl Sagan telescope portrait photograph",
                            "url": "https://upload.example.org/sagan_ov.jpg",
                            "thumbnail": "https://upload.example.org/sagan_ov_t.jpg",
                            "width": 1600,
                            "height": 1000,
                            "license": "by",
                            "license_version": "4.0",
                            "creator": "Cosmos Archive",
                            "foreign_landing_url": "https://archive.example.org/sagan",
                            "tags": [{"name": "carl sagan"}, {"name": "telescope"}],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(openverse_fallback_handler)) as ov_client:
        search_svc = MediaSearchService(http_client=ov_client, sleep_fn=_noop_sleep)
        scene = PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            is_hook=True,
            spoken_line="Carl Sagan stood beside the glowing telescope.",
            words=[TimedWord(word="Carl", start_sec=0.0, end_sec=0.4)],
        )
        plans = {
            "scene_001": SceneVisualPlan(
                scene_id="scene_001",
                visual_query="Carl Sagan telescope",
                visual_keywords=["carl", "sagan", "telescope"],
                source="gemini",
                metaphor_query="astronomer observatory night",
                broad_query="astronomy telescope",
                prefers_real_photo=True,
                entity_focus="Carl Sagan",
                preferred_media_type="real_photo",
            )
        }
        ov_res = await search_svc.search_scenes(
            [scene],
            plans,
            GenerationSettings(),
            StoredSettings(enable_real_photos=True),
            story_theme="cosmos astronomy history",
        )
        assert any(p.get("license_type") == "commercial" for p in seen_openverse_params)
        match_clip = ov_res.matches_by_scene_id["scene_001"].selected_clip
        assert match_clip is not None
        assert match_clip.provider == "openverse"

    # CREDITS.txt footer for Pexels + Unsplash
    now = datetime(2026, 12, 16, 1, 0, tzinfo=timezone.utc)
    pexels_clip = MediaClip(
        id="pexels:1",
        provider="pexels",
        provider_id="1",
        media_type="video",
        title="Ocean",
        video_url="https://videos.pexels.com/1.mp4",
        duration_sec=8.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.85,
        attribution=SourceAttribution(
            provider="pexels",
            creator_name="PexelsUser",
            source_url="https://www.pexels.com/video/1/",
            license="Pexels License",
        ),
    )
    credits_timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id="proj_creds",
            name="Credits Demo",
            created_at=now,
            updated_at=now,
            audio=AudioSource(filename="a.wav", path="a.wav", duration_sec=2.0, language="en"),
            full_transcript="Demo.",
        ),
        settings=GenerationSettings(),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=1.0,
                duration_sec=1.0,
                is_hook=True,
                spoken_line="Hello",
                words=[],
                visual_query="ocean",
                visual_query_source="fallback",
                selected_clip=pexels_clip,
                match_score=pexels_clip.match_score,
                source_attribution=pexels_clip.attribution,
            ),
            Scene(
                id="scene_002",
                index=1,
                start_sec=1.0,
                end_sec=2.0,
                duration_sec=1.0,
                is_hook=False,
                spoken_line="World",
                words=[],
                visual_query="stars",
                visual_query_source="fallback",
                selected_clip=u_clips[0],
                match_score=u_clips[0].match_score,
                source_attribution=u_clips[0].attribution,
            ),
        ],
        metadata=TimelineMetadata(job_id="j1", whisper_model="base", story_engine="local_fallback"),
    )
    credits_path = tmp_path / "CREDITS.txt"
    write_credits_txt(credits_timeline, ["clips/001.mp4", "clips/002.mp4"], [], credits_path)
    credits_text = credits_path.read_text(encoding="utf-8")
    assert "Photos and Videos by Pexels (pexels.com)" in credits_text
    assert "Photos by Unsplash (unsplash.com)" in credits_text


@pytest.mark.asyncio
async def test_media_library_indexing_genre_filter_usage_penalty_tier3_and_route(
    isolated_config: AppConfig,
) -> None:
    lib = MediaLibraryService(isolated_config)
    media_dir = isolated_config.projects_dir / "proj_old" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    rocket_path = media_dir / "rocket_ai.mp4"
    rocket_path.write_bytes(b"rocket-bytes")
    low_path = media_dir / "low_score.mp4"
    low_path.write_bytes(b"low-bytes")
    custom_path = media_dir / "custom_space.mp4"
    custom_path.write_bytes(b"custom-bytes")
    finance_path = media_dir / "upload_finance.mp4"
    finance_path.write_bytes(b"finance-bytes")

    # Threshold check: >=0.72 required for ai_verified; custom_selected/user_uploaded exempt
    assert (
        lib.upsert_entry(
            file_path=low_path,
            media_type="video",
            title="Rocket Low",
            query="rocket launch",
            visual_score=MIN_LIBRARY_AI_SCORE - 0.1,
            source_type="ai_verified",
            project_id="proj_old",
        )
        is None
    )

    rocket_entry = lib.upsert_entry(
        file_path=rocket_path,
        media_type="video",
        title="Rocket Launch Flame Night",
        query="rocket launch space",
        tags=["rocket", "space", "launch"],
        story_theme="deep space exploration",
        visual_score=0.73,
        source_type="ai_verified",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        project_id="proj_old",
    )
    custom_entry = lib.upsert_entry(
        file_path=custom_path,
        media_type="video",
        title="Deep Space Rocket Launch Nebula",
        query="rocket launch space",
        tags=["rocket", "space", "nebula"],
        story_theme="deep space exploration",
        visual_score=0.73,
        source_type="custom_selected",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        project_id="proj_old",
    )
    finance_entry = lib.upsert_entry(
        file_path=finance_path,
        media_type="video",
        title="Stock Market Trading Floor Chart",
        query="wall street finance chart",
        tags=["finance", "stocks", "market"],
        story_theme="personal wealth finance",
        visual_score=0.95,
        source_type="user_uploaded",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        project_id="proj_old",
    )
    assert rocket_entry is not None and custom_entry is not None and finance_entry is not None

    # Genre filtering excludes finance clip when searching space/rocket
    results = lib.search(
        query="rocket launch space",
        story_theme="deep space exploration",
        preferred_media_type="video",
        video_format="16:9",
        min_duration_sec=3.0,
    )
    result_ids = [c.provider_id for c in results]
    assert finance_entry.entry_id not in result_ids
    assert custom_entry.entry_id in result_ids
    assert rocket_entry.entry_id in result_ids
    # Custom-selected ranks ahead of plain ai_verified when fresh
    assert result_ids[0] == custom_entry.entry_id

    # Repeating mark_used applies usage & <24h recency penalty so rocket_entry takes first place
    for _ in range(4):
        lib.mark_used([custom_entry.entry_id])
    reranked = lib.search(
        query="rocket launch space",
        story_theme="deep space exploration",
        preferred_media_type="video",
        video_format="16:9",
        min_duration_sec=3.0,
    )
    assert reranked[0].provider_id == rocket_entry.entry_id

    # MediaSearchService Tier-3 fallback honors reuse_past_project_media True vs False
    empty_handler = lambda _req: httpx.Response(200, json={"hits": [], "videos": [], "results": []})
    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_handler)) as empty_client:
        svc = MediaSearchService(http_client=empty_client, sleep_fn=_noop_sleep, media_library=lib)
        scene = PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="A rocket launches into deep space.",
            words=[],
        )
        plans = {
            "scene_001": SceneVisualPlan(
                scene_id="scene_001",
                visual_query="rocket launch space",
                visual_keywords=["rocket", "launch", "space"],
                source="fallback",
                metaphor_query="rocket flames night",
                broad_query="space travel",
                preferred_media_type="video",
            )
        }
        reused = await svc.search_scenes(
            [scene],
            plans,
            GenerationSettings(),
            StoredSettings(enable_real_photos=False, reuse_past_project_media=True),
            story_theme="deep space exploration",
        )
        chosen = reused.matches_by_scene_id["scene_001"].selected_clip
        assert chosen is not None and chosen.provider == "local"
        assert "local" in reused.providers_queried

        disabled = await svc.search_scenes(
            [scene],
            plans,
            GenerationSettings(),
            StoredSettings(enable_real_photos=False, reuse_past_project_media=False),
            story_theme="deep space exploration",
        )
        assert disabled.matches_by_scene_id["scene_001"].selected_clip is None

    # /api/library/media/{entry_id} serves in-data-dir files and rejects escaped paths
    outside_file = isolated_config.data_dir.parent / "outside_escape_test.mp4"
    outside_file.write_bytes(b"outside")
    try:
        escaped_entry = lib.upsert_entry(
            file_path=outside_file,
            media_type="video",
            title="Escaped",
            query="rocket",
            visual_score=0.95,
            source_type="user_uploaded",
        )
        assert escaped_entry is not None
        app = create_app(isolated_config)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            ok_file = client.get(f"/api/library/media/{rocket_entry.entry_id}")
            assert ok_file.status_code == 200
            assert ok_file.content == b"rocket-bytes"

            missing_file = client.get("/api/library/media/lib_does_not_exist")
            assert missing_file.status_code == 404

            blocked_file = client.get(f"/api/library/media/{escaped_entry.entry_id}")
            assert blocked_file.status_code == 400
    finally:
        outside_file.unlink(missing_ok=True)

    # prune_missing cleans deleted files cleanly
    rocket_path.unlink()
    assert lib.prune_missing() >= 1


def test_pacing_merges_micro_fragments_under_2_3s_into_adjacent_scenes() -> None:
    tokens = [
        ("Voyager", 0.0, 0.45),
        ("launched", 0.45, 0.9),
        ("successfully.", 0.9, 1.5),
        ("Across", 1.6, 2.0),
        ("seventeen", 2.0, 2.55),
        ("months,", 2.55, 3.1),  # 1.5s micro-connector (< 2.3s) inside Sentence 2
        ("engineers", 3.15, 3.65),
        ("tracked", 3.65, 4.1),
        ("every", 4.1, 4.5),
        ("faint", 4.5, 4.9),
        ("telemetry", 4.9, 5.4),
        ("signal.", 5.4, 6.0),
    ]
    words = [TimedWord(word=w, start_sec=s, end_sec=e) for w, s, e in tokens]
    scenes = pace_words_into_scenes(
        words,
        duration_sec=6.0,
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
    )
    assert all("across seventeen months," not in sc.spoken_line.lower().strip() or len(sc.words) > 3 for sc in scenes)
    for sc in scenes:
        assert not sc.spoken_line.strip().lower() == "across seventeen months,"
    assert scenes[0].spoken_line.endswith(".")


@pytest.mark.asyncio
async def test_story_domain_agnostic_3tier_queries_prev_next_and_reroll(
    isolated_config: AppConfig,
) -> None:
    # Finance/Business domain (completely non-space script!)
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.5,
            duration_sec=3.5,
            is_hook=True,
            spoken_line="Global markets panicked within hours of the interest rate shock.",
            words=[TimedWord(word="Global", start_sec=0.0, end_sec=0.4)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=3.5,
            end_sec=7.0,
            duration_sec=3.5,
            is_hook=True,
            spoken_line="Quiet savers still built wealth through patient compounding.",
            words=[TimedWord(word="Quiet", start_sec=3.5, end_sec=3.9)],
        ),
    ]
    captured_prompts: list[str] = []

    class FakeModels:
        def generate_content(self, *, contents: str, **_kw: Any) -> Any:
            captured_prompts.append(contents)
            if "Sampled script overview:" in contents:
                return SimpleNamespace(text=json.dumps({"story_theme": "investing market psychology"}))
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "story_theme": "investing market psychology",
                        "scenes": [
                            {
                                "scene_id": "scene_001",
                                "primary_query": "stock market trading board",
                                "metaphor_query": "dominoes falling table closeup",
                                "broad_query": "financial district skyline",
                                "visual_keywords": ["stock", "market", "trading"],
                                "preferred_media_type": "video",
                                "prefers_real_photo": False,
                            },
                            {
                                "scene_id": "scene_002",
                                "primary_query": "person reviewing savings notebook",
                                "metaphor_query": "small plant growing coins",
                                "broad_query": "modern office desk",
                                "visual_keywords": ["savings", "patience", "wealth"],
                                "preferred_media_type": "video",
                                "prefers_real_photo": False,
                            },
                        ],
                    }
                )
            )

    router = LLMRouter(isolated_config, gemini_client_factory=lambda _k: SimpleNamespace(models=FakeModels()))
    service = StoryService(isolated_config, llm_router=router)
    stored = StoredSettings(
        ai_providers=[
            StoredAIProviderSlot(
                id="gemini_1",
                name="Google Gemini #1",
                provider="gemini",
                enabled=True,
                priority=1,
                api_key="gem_3tier_test",
            )
        ]
    )
    res = await service.generate_visual_queries(
        "Global markets panicked within hours of the interest rate shock. Quiet savers still built wealth through patient compounding.",
        scenes,
        GenerationSettings(),
        stored,
    )
    assert res.story_theme == "investing market psychology"
    assert res.plans_by_scene_id["scene_001"].visual_query == "stock market trading board"
    assert res.plans_by_scene_id["scene_001"].metaphor_query == "dominoes falling table closeup"
    assert res.plans_by_scene_id["scene_001"].broad_query == "financial district skyline"

    # Neighboring prev_text / next_text passed in chunk prompt
    chunk_prompts = [p for p in captured_prompts if "prev_text" in p and "next_text" in p]
    assert chunk_prompts
    assert "Quiet savers still built wealth" in chunk_prompts[0]

    # Local reroll swaps literal/metaphor cleanly when LLM slots are unavailable
    local_reroll = await service.reroll_scene_queries(
        [scenes[0]],
        scenes,
        story_theme="investing market psychology",
        settings=GenerationSettings(),
        stored_settings=StoredSettings(),
        existing_queries={"scene_001": extract_local_visual_queries("Global markets panicked within hours.", [scenes[0]])[0]["scene_001"].visual_query},
    )
    assert "scene_001" in local_reroll.plans_by_scene_id
    assert local_reroll.plans_by_scene_id["scene_001"].broad_query


@pytest.mark.asyncio
async def test_no_blank_low_confidence_fallback_and_clean_alternates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        q = (request.url.params.get("q") or request.url.params.get("query") or "").lower()
        if request.url.host == "pixabay.com" and request.url.path == "/api/videos/":
            if "niche" in q:
                # Weak-overlap niche returns zero qualifying hits
                return httpx.Response(200, json={"hits": []})
            # Broad theme returns:
            # 1) A thematic video matching business/office
            # 2) An unrelated nature waterfall clip (must be excluded from alternates!)
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 6001,
                            "tags": "corporate software startup office laptop analytics",
                            "duration": 10,
                            "pageURL": "https://pixabay.com/videos/id-6001/",
                            "user": "TechFilm",
                            "videos": {"large": {"url": "https://cdn.pixabay.com/6001.mp4", "width": 1920, "height": 1080}},
                        },
                        {
                            "id": 6002,
                            "tags": "forest waterfall deer moss nature trees",
                            "duration": 10,
                            "pageURL": "https://pixabay.com/videos/id-6002/",
                            "user": "ForestCam",
                            "videos": {"large": {"url": "https://cdn.pixabay.com/6002.mp4", "width": 1920, "height": 1080}},
                        },
                    ]
                },
            )
        return httpx.Response(200, json={"hits": [], "results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = MediaSearchService(http_client=client, sleep_fn=_noop_sleep)
        scenes = [
            PacedScene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=3.0,
                duration_sec=3.0,
                is_hook=True,
                spoken_line="Software engineers build startup infrastructure.",
                words=[TimedWord(word="Software", start_sec=0.0, end_sec=0.4)],
            ),
            PacedScene(
                id="scene_002",
                index=1,
                start_sec=3.0,
                end_sec=6.0,
                duration_sec=3.0,
                is_hook=True,
                spoken_line="Distributed teams monitor software startup systems.",
                words=[TimedWord(word="Distributed", start_sec=3.0, end_sec=3.4)],
            ),
        ]
        plans = {
            "scene_001": SceneVisualPlan(
                scene_id="scene_001",
                visual_query="corporate software office",
                visual_keywords=["software", "office", "startup"],
                source="fallback",
                metaphor_query="laptop analytics desk",
                broad_query="corporate software office",
                preferred_media_type="video",
            ),
            "scene_002": SceneVisualPlan(
                scene_id="scene_002",
                visual_query="niche software deployment",
                visual_keywords=["software", "startup", "office"],
                source="fallback",
                metaphor_query="niche matrix cluster",
                broad_query="corporate software office",
                preferred_media_type="video",
            ),
        }
        stored = StoredSettings(
            pixabay_key_slots=[
                StoredPixabayKeySlot(id="pixabay_1", name="Pixabay #1", enabled=True, priority=1, api_key="pix_nb")
            ],
            enable_real_photos=False,
        )
        res = await svc.search_scenes(scenes, plans, GenerationSettings(), stored, story_theme="software startup technology")
        match1 = res.matches_by_scene_id["scene_001"]
        match2 = res.matches_by_scene_id["scene_002"]
        assert match1.selected_clip is not None
        assert match1.selected_clip.id == "pixabay:6001"
        assert match1.low_confidence is False
        # Scene 2 finds no unused >=0.45 clip, so it auto-fills thematic fallback with low_confidence=True instead of blank NO MATCH!
        assert match2.selected_clip is not None
        assert match2.selected_clip.id == "pixabay:6001"
        assert match2.low_confidence is True
        # Unrelated forest deer waterfall clip is strictly excluded from Swap Alternates!
        assert all(alt.id != "pixabay:6002" for alt in match1.alternates)
        assert all(alt.id != "pixabay:6002" for alt in match2.alternates)


def test_reroll_weak_and_blueprint_export_import_endpoints(isolated_config: AppConfig) -> None:
    now = datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)
    weak_clip = MediaClip(
        id="pixabay:101",
        provider="pixabay",
        provider_id="101",
        media_type="video",
        title="Weak cloud sky",
        video_url="https://cdn.pixabay.com/101.mp4",
        duration_sec=8.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.38,
        attribution=SourceAttribution(
            provider="pixabay",
            creator_name="U1",
            source_url="https://pixabay.com/videos/id-101/",
            license="Pixabay License",
        ),
    )
    strong_clip = MediaClip(
        id="pixabay:202",
        provider="pixabay",
        provider_id="202",
        media_type="video",
        title="Strong Rocket Launch",
        video_url="https://cdn.pixabay.com/202.mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.92,
        attribution=SourceAttribution(
            provider="pixabay",
            creator_name="U2",
            source_url="https://pixabay.com/videos/id-202/",
            license="Pixabay License",
        ),
    )
    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id="proj_v102_bp",
            name="Blueprint & Reroll Demo",
            created_at=now,
            updated_at=now,
            audio=AudioSource(filename="voice.wav", path="source.wav", duration_sec=6.0, language="en"),
            full_transcript="Markets shifted quickly overnight. Rockets soared above the clouds.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=3.0,
                duration_sec=3.0,
                is_hook=True,
                spoken_line="Markets shifted quickly overnight.",
                words=[],
                visual_query="niche missing ticker",
                metaphor_query="hourglass sand desk",
                broad_query="stock market trading",
                visual_query_source="fallback",
                visual_keywords=["stock", "market", "trading"],
                preferred_media_type="video",
                selected_clip=weak_clip,
                match_score=0.38,
                source_attribution=weak_clip.attribution,
                needs_review=True,
                low_confidence=True,
                review_reason="Auto-filled metaphor fallback",
            ),
            Scene(
                id="scene_002",
                index=1,
                start_sec=3.0,
                end_sec=6.0,
                duration_sec=3.0,
                is_hook=True,
                spoken_line="Rockets soared above the clouds.",
                words=[],
                visual_query="rocket launch sky",
                metaphor_query="rocket flame horizon",
                broad_query="space rocket",
                visual_query_source="gemini",
                visual_keywords=["rocket", "sky"],
                preferred_media_type="video",
                selected_clip=strong_clip,
                match_score=0.92,
                source_attribution=strong_clip.attribution,
                needs_review=False,
                low_confidence=False,
            ),
        ],
        metadata=TimelineMetadata(
            job_id="job_bp_1",
            whisper_model="base",
            story_engine="local_fallback",
            story_theme="stock market volatility",
            visual_scoring_mode="lite",
            providers_queried=["pixabay"],
        ),
    )
    store = ProjectStore(isolated_config)
    store.save_timeline(timeline.project.id, timeline)
    SettingsStore(isolated_config).load()

    def pix_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pixabay.com" and request.url.path == "/api/videos/":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 777,
                            "tags": "markets shifted overnight volatility stock trading candles hourglass",
                            "duration": 10,
                            "pageURL": "https://pixabay.com/videos/id-777/",
                            "user": "MarketCam",
                            "videos": {"large": {"url": "https://cdn.pixabay.com/777.mp4", "width": 1920, "height": 1080}},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"hits": [], "results": []})

    pix_client = httpx.AsyncClient(transport=httpx.MockTransport(pix_handler))
    try:
        from app.models.settings import SettingsUpdateRequest

        SettingsStore(isolated_config).update(SettingsUpdateRequest(pixabay_api_key="pix_bp_key"))
        app = create_app(
            isolated_config,
            media_search_service=MediaSearchService(http_client=pix_client, sleep_fn=_noop_sleep),
        )
        with TestClient(app, base_url="http://127.0.0.1") as client:
            # 1) POST /reroll-weak updates ONLY weak scene_001 and leaves strong scene_002 intact
            reroll_resp = client.post("/api/projects/proj_v102_bp/reroll-weak")
            assert reroll_resp.status_code == 200
            reroll_data = reroll_resp.json()
            assert reroll_data["rerolled_scene_ids"] == ["scene_001"]
            assert reroll_data["improved_count"] == 1
            assert reroll_data["timeline"]["scenes"][1]["selected_clip"]["id"] == "pixabay:202"
            assert reroll_data["timeline"]["scenes"][0]["selected_clip"]["id"] == "pixabay:777"

            # 2) GET /blueprint exports scenes, timestamps, and paste_prompt
            bp_get = client.get("/api/projects/proj_v102_bp/blueprint")
            assert bp_get.status_code == 200
            bp_data = bp_get.json()
            assert bp_data["story_theme"] == "stock market volatility"
            assert len(bp_data["paste_prompt"]) > 20
            assert len(bp_data["scenes"]) == 2
            assert bp_data["scenes"][0]["scene_id"] == "scene_001"
            assert bp_data["scenes"][0]["primary_query"]

            # 3) POST /blueprint with reroll_after_import=False updates queries & theme cleanly
            bp_post_no_reroll = client.post(
                "/api/projects/proj_v102_bp/blueprint",
                json={
                    "story_theme": "macro finance trends",
                    "reroll_after_import": False,
                    "scenes": [
                        {
                            "scene_id": "scene_001",
                            "primary_query": "wall street trading ticker",
                            "metaphor_query": "falling dominoes board",
                            "broad_query": "financial charts",
                        }
                    ],
                },
            )
            assert bp_post_no_reroll.status_code == 200
            no_rr_json = bp_post_no_reroll.json()
            assert no_rr_json["updated_scene_ids"] == ["scene_001"]
            assert no_rr_json["rerolled_scene_ids"] == []
            assert no_rr_json["timeline"]["metadata"]["story_theme"] == "macro finance trends"
            assert no_rr_json["timeline"]["scenes"][0]["visual_query"] == "wall street trading ticker"

            # 4) POST /blueprint with reroll_after_import=True re-searches updated scene clips and persists timeline
            bp_post_reroll = client.post(
                "/api/projects/proj_v102_bp/blueprint",
                json={
                    "story_theme": "stock market trading",
                    "reroll_after_import": True,
                    "scenes": [
                        {
                            "scene_id": "scene_001",
                            "primary_query": "stock market candles",
                            "metaphor_query": "hourglass trading desk",
                        }
                    ],
                },
            )
            assert bp_post_reroll.status_code == 200
            rr_json = bp_post_reroll.json()
            assert rr_json["rerolled_scene_ids"] == ["scene_001"]
            assert rr_json["timeline"]["scenes"][0]["selected_clip"]["id"] == "pixabay:777"
            persisted = store.load_timeline("proj_v102_bp")
            assert persisted is not None
            assert persisted.scenes[0].visual_query == "stock market candles"
    finally:
        asyncio.run(pix_client.aclose())
