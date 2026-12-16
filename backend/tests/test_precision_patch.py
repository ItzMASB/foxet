"""Quality Precision Patch tests: video-first routing, artwork filter, Wikipedia fallback, DNS circuit-breaker, and sentence-boundary pacing."""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import jsonschema
import pytest

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.models.settings import StoredSettings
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
from app.services.llm_router import LLMRouter
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene, pace_words_into_scenes
from app.services.photo_providers import (
    normalize_europeana_results,
    normalize_openverse_results,
    normalize_smithsonian_results,
    normalize_wikimedia_results,
    scene_requests_artwork,
    search_wikipedia,
)
from app.services.story import SceneVisualPlan, StoryQueryBatch, StorySceneQuery, StoryService
from app.services.visual_judge import VisualJudge, compute_lite_match_score
from tests.test_schema import REPO_SCHEMA_PATH


def _words_from_sentence_specs(specs: list[tuple[str, float, float]]) -> list[TimedWord]:
    return [
        TimedWord(word=word, start_sec=start, end_sec=end, confidence=0.95)
        for word, start, end in specs
    ]


@pytest.mark.asyncio
async def test_story_preferred_media_type_and_schema_sync(isolated_config: AppConfig) -> None:
    captured_prompts: list[str] = []

    def fake_gemini_factory(_api_key: str):
        class FakeModels:
            def generate_content(self, *, contents: str, **_kw):
                captured_prompts.append(contents)
                return SimpleNamespace(
                    parsed=StoryQueryBatch(
                        story_theme="voyager pale blue dot",
                        scenes=[
                            # Spoken line mentions "1990" (year regex trigger), yet LLM explicitly selects "video"
                            StorySceneQuery(
                                scene_id="scene_001",
                                visual_query="rocket launching night sky",
                                fallback_query="deep space spacecraft",
                                visual_keywords=["rocket", "launch", "space"],
                                preferred_media_type="video",
                                prefers_real_photo=False,
                            ),
                            StorySceneQuery(
                                scene_id="scene_002",
                                visual_query="Carl Sagan astronomer portrait",
                                fallback_query="pale blue dot",
                                visual_keywords=["carl", "sagan"],
                                preferred_media_type="real_photo",
                                prefers_real_photo=True,
                                entity_focus="Carl Sagan",
                            ),
                        ],
                    )
                )

        return SimpleNamespace(models=FakeModels())

    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="In 1990 rockets carried sensors high above bustling cities.",
            words=[TimedWord(word="In", start_sec=0.0, end_sec=0.3)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=3.0,
            end_sec=6.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Astronomer Carl Sagan persuaded teams to turn the lens home.",
            words=[TimedWord(word="Astronomer", start_sec=3.0, end_sec=3.5)],
        ),
    ]

    story = StoryService(isolated_config, client_factory=fake_gemini_factory)
    result = await story.generate_visual_queries(
        " ".join(s.spoken_line for s in scenes),
        scenes,
        GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        StoredSettings(gemini_api_key="gem_test_key"),
    )

    assert "70-80%" in captured_prompts[0]
    assert "Carl Sagan" in captured_prompts[0]
    assert result.plans_by_scene_id["scene_001"].preferred_media_type == "video"
    assert result.plans_by_scene_id["scene_001"].prefers_real_photo is False
    assert result.plans_by_scene_id["scene_002"].preferred_media_type == "real_photo"
    assert result.plans_by_scene_id["scene_002"].prefers_real_photo is True

    # Verify JSON Schema validates Scene with preferred_media_type synced from both new and legacy payloads.
    now = datetime.now(timezone.utc)
    legacy_synced = Scene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=2.0,
        duration_sec=2.0,
        spoken_line="Apollo mission patch.",
        visual_query="Apollo 11",
        visual_query_source="gemini",
        prefers_real_photo=True,
    )
    assert legacy_synced.preferred_media_type == "real_photo"

    explicit_new = Scene(
        id="scene_002",
        index=1,
        start_sec=2.0,
        end_sec=4.0,
        duration_sec=2.0,
        spoken_line="City traffic glows.",
        visual_query="city night traffic",
        visual_query_source="gemini",
        preferred_media_type="video",
    )
    assert explicit_new.prefers_real_photo is False

    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id="proj_schema_check",
            name="Precision Check",
            created_at=now,
            updated_at=now,
            audio=AudioSource(filename="a.wav", path="source.wav", duration_sec=4.0, language="en"),
            full_transcript="Apollo. City traffic.",
        ),
        settings=GenerationSettings(),
        scenes=[legacy_synced, explicit_new],
        metadata=TimelineMetadata(
            job_id="job_1",
            whisper_model="base",
            story_engine="gemini",
        ),
    )
    schema = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=timeline.model_dump(mode="json"), schema=schema)


@pytest.mark.asyncio
async def test_video_first_routing_and_accuracy_locked_fallback_to_accurate_photo(
    isolated_config: AppConfig,
) -> None:
    # Scene 1 ("video"): good HD video beats everything cleanly without wasting museum requests.
    # Scene 2 ("video"): Coverr & Pixabay return off-theme macro flower tagged "camera sunlight" ->
    # off-theme video MUST be rejected (<0.45), triggering Pass 2 fallback to accurate HD photo!
    # Scene 3 ("video"): both video and photo are off-theme -> needs_review=True, selected_clip=None.
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Bustling cities kept moving below across illuminated streets.",
            words=[TimedWord(word="Bustling", start_sec=0.0, end_sec=0.4)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=3.0,
            end_sec=6.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Earth appeared inside a single beam of sunlight across space.",
            words=[TimedWord(word="Earth", start_sec=3.0, end_sec=3.4)],
        ),
        PacedScene(
            id="scene_003",
            index=2,
            start_sec=6.0,
            end_sec=9.0,
            duration_sec=3.0,
            is_hook=False,
            spoken_line="Unmatched deep underwater hydrothermal trench glow.",
            words=[TimedWord(word="Unmatched", start_sec=6.0, end_sec=6.4)],
        ),
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="bustling city aerial lights",
            fallback_query="night city skyline",
            visual_keywords=["city", "bustling", "lights"],
            source="gemini",
            preferred_media_type="video",
        ),
        "scene_002": SceneVisualPlan(
            scene_id="scene_002",
            visual_query="earth sunlight deep space",
            fallback_query="planet earth cosmos",
            visual_keywords=["earth", "sunlight", "space"],
            source="gemini",
            preferred_media_type="video",
        ),
        "scene_003": SceneVisualPlan(
            scene_id="scene_003",
            visual_query="abyssal trench vents",
            fallback_query="ocean abyss trench",
            visual_keywords=["abyssal", "trench", "vents"],
            source="gemini",
            preferred_media_type="video",
        ),
    }

    museum_hosts_hit: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in {"api.si.edu", "api.europeana.eu"}:
            museum_hosts_hit.append(host)
            return httpx.Response(200, json={})

        if host == "api.coverr.co":
            q = request.url.params.get("query", "")
            if "city" in q:
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": f"city_{i}",
                                "title": "bustling city aerial night lights traffic",
                                "duration": 10.0,
                                "max_width": 1920,
                                "max_height": 1080,
                                "is_premium": False,
                                "is_ai_generated": False,
                                "urls": {"mp4": f"https://cdn.coverr.co/city_{i}.mp4"},
                            }
                            for i in range(1, 5)
                        ]
                    },
                )
            if "earth" in q or "planet" in q:
                # Off-theme flower macro video that must fail relevance.
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": "flower_bad_cv",
                                "title": "macro daisy flower blossom petals camera lens sunlight",
                                "duration": 10.0,
                                "max_width": 1920,
                                "max_height": 1080,
                                "is_premium": False,
                                "is_ai_generated": False,
                                "urls": {"mp4": "https://cdn.coverr.co/flower.mp4"},
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"hits": []})

        if host == "pixabay.com":
            q = request.url.params.get("q", "")
            if "earth" in q or "planet" in q:
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "id": 771,
                                "duration": 10,
                                "tags": "yellow flower petal garden sunlight macro",
                                "user": "GardenCam",
                                "pageURL": "https://pixabay.com/videos/id-771/",
                                "videos": {
                                    "large": {
                                        "url": "https://cdn.pixabay.com/771.mp4",
                                        "width": 1920,
                                        "height": 1080,
                                    }
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 991,
                            "duration": 10,
                            "tags": "sleeping puppy sofa indoors",
                            "user": "PetCam",
                            "pageURL": "https://pixabay.com/videos/id-991/",
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/991.mp4",
                                    "width": 1920,
                                    "height": 1080,
                                }
                            },
                        }
                    ]
                },
            )

        if host == "images-api.nasa.gov":
            q = request.url.params.get("q", "")
            if "earth" in q or "planet" in q:
                return httpx.Response(
                    200,
                    json={
                        "collection": {
                            "items": [
                                {
                                    "data": [
                                        {
                                            "nasa_id": "PIA00452",
                                            "title": "Earth Pale Blue Dot suspended in sunlight deep space",
                                        }
                                    ],
                                    "links": [
                                        {
                                            "href": "https://images-assets.nasa.gov/pale_blue_dot.jpg",
                                            "render": "image",
                                            "width": 1920,
                                            "height": 1080,
                                        }
                                    ],
                                }
                            ]
                        }
                    },
                )
            return httpx.Response(200, json={"collection": {"items": []}})

        if host in {"en.wikipedia.org", "commons.wikimedia.org", "api.openverse.org"}:
            return httpx.Response(200, json={})

        raise AssertionError(f"Unexpected host: {host}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client)
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(
                coverr_api_key="cv_ok",
                pixabay_api_key="pb_ok",
                smithsonian_api_key="si_ok",
                europeana_api_key="eu_ok",
                enable_real_photos=True,
            ),
            story_theme="pale blue dot spaceflight",
        )

    # Non-historical "video" scenes must never call museum archives!
    assert museum_hosts_hit == []

    # Scene 1 selected real moving HD video.
    m1 = result.matches_by_scene_id["scene_001"]
    assert m1.selected_clip is not None
    assert m1.selected_clip.media_type == "video"
    assert m1.selected_clip.provider == "coverr"

    # Scene 2 rejected macro flower video and accurately fell back to NASA photo!
    m2 = result.matches_by_scene_id["scene_002"]
    assert m2.selected_clip is not None
    assert m2.selected_clip.media_type == "image"
    assert m2.selected_clip.id == "nasa:PIA00452"
    assert m2.needs_review is False

    # Scene 3 found nothing above threshold -> needs_review=True, selected_clip=None.
    m3 = result.matches_by_scene_id["scene_003"]
    assert m3.selected_clip is None
    assert m3.needs_review is True


@pytest.mark.asyncio
async def test_artwork_filter_excludes_prints_and_paintings_unless_requested_and_restricts_museums(
    isolated_config: AppConfig,
) -> None:
    rejected_terms = (
        "19th century engraving of Saturn",
        "Copper etching of city sky",
        "Oil painting on canvas portrait",
        "Color lithograph print plate",
        "Japanese woodcut seascape",
        "Watercolor landscape vista",
        "Pinxt master portrait work",
        "Sculp bronze bust figure",
        "Vintage museum print specimen",
        "Pencil drawing and sketch",
        "Cathedral fresco mural view",
        "Marble statue sculpture garden",
        "Illuminated medieval manuscript",
    )

    ov_payload = {
        "results": [
            *[
                {
                    "id": f"art_{i}",
                    "title": term,
                    "url": f"https://cdn.openverse.org/art_{i}.jpg",
                    "license": "cc0",
                    "width": 1600,
                    "height": 900,
                }
                for i, term in enumerate(rejected_terms)
            ],
            {
                "id": "real_photo",
                "title": "Observatory telescope dome at twilight",
                "url": "https://cdn.openverse.org/real.jpg",
                "license": "cc0",
                "width": 1600,
                "height": 900,
            },
        ]
    }
    assert [c.provider_id for c in normalize_openverse_results(ov_payload, allow_artwork=False)] == ["real_photo"]
    assert len(normalize_openverse_results(ov_payload, allow_artwork=True)) == len(rejected_terms) + 1

    wiki_payload = {
        "query": {
            "pages": {
                "11": {
                    "pageid": 11,
                    "title": "File:Carl_Sagan_etching.jpg",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/etching.jpg",
                            "width": 1600,
                            "height": 1200,
                            "mime": "image/jpeg",
                            "extmetadata": {
                                "LicenseShortName": {"value": "Public domain"},
                                "ImageDescription": {"value": "1880 pinxt engraving illustration"},
                            },
                        }
                    ],
                },
                "12": {
                    "pageid": 12,
                    "title": "File:Apollo_bootprint.jpg",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/bootprint.jpg",
                            "width": 1600,
                            "height": 1200,
                            "mime": "image/jpeg",
                            "extmetadata": {
                                "LicenseShortName": {"value": "Public domain"},
                                "ImageDescription": {"value": "Apollo 11 lunar bootprint photograph"},
                            },
                        }
                    ],
                },
            }
        }
    }
    # "bootprint" must remain allowed while "etching / pinxt / illustration" is rejected!
    assert [c.provider_id for c in normalize_wikimedia_results(wiki_payload, allow_artwork=False)] == ["12"]

    si_payload = {
        "response": {
            "rows": [
                {
                    "id": "si_etch",
                    "title": "Botanical plate specimen",
                    "content": {
                        "descriptiveNonRepeating": {
                            "online_media": {
                                "media": [{"type": "Images", "usage": {"access": "CC0"}, "content": "https://ids.si.edu/etch.jpg"}]
                            }
                        },
                        "indexedStructured": {"object_type": ["Etching"]},
                    },
                },
                {
                    "id": "si_photo",
                    "title": "Vintage lunar module hardware photo",
                    "content": {
                        "descriptiveNonRepeating": {
                            "online_media": {
                                "media": [{"type": "Images", "usage": {"access": "CC0"}, "content": "https://ids.si.edu/photo.jpg"}]
                            }
                        },
                        "indexedStructured": {"object_type": ["Photographs"]},
                    },
                },
            ]
        }
    }
    assert [c.provider_id for c in normalize_smithsonian_results(si_payload, allow_artwork=False)] == ["si_photo"]

    eu_payload = {
        "items": [
            {
                "id": "/eu/lit",
                "title": ["Planetary sphere"],
                "dcType": ["Lithograph"],
                "rights": ["http://creativecommons.org/publicdomain/mark/1.0/"],
                "edmIsShownBy": ["https://cdn.europeana.eu/lit.jpg"],
            },
            {
                "id": "/eu/real",
                "title": ["Observatory dome archive photograph"],
                "dcType": ["Photograph"],
                "rights": ["http://creativecommons.org/publicdomain/mark/1.0/"],
                "edmIsShownBy": ["https://cdn.europeana.eu/real.jpg"],
            },
        ]
    }
    assert [c.provider_id for c in normalize_europeana_results(eu_payload, allow_artwork=False)] == ["eu/real"]
    assert scene_requests_artwork("A Renaissance oil painting shows bright stars.") is True
    assert scene_requests_artwork("City traffic moves below Voyager tonight.") is False

    # Museum archives DO run for real_photo scenes, and vision prompt contains artwork + flower rejections.
    seen_hosts: set[str] = set()
    vision_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.add(request.url.host)
        if request.url.host in {"api.si.edu", "api.europeana.eu", "en.wikipedia.org", "commons.wikimedia.org", "api.openverse.org", "images-api.nasa.gov"}:
            if request.url.host == "api.si.edu":
                return httpx.Response(200, json=si_payload)
            return httpx.Response(200, json={})
        if request.url.host == "ids.si.edu":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nfakeimg")
        raise AssertionError(f"Unexpected {request.url}")

    def fake_gemini_factory(_key: str):
        class FakeModels:
            def generate_content(self, *, contents, **_kw):
                for part in contents:
                    if isinstance(part, str):
                        vision_prompts.append(part)
                return SimpleNamespace(
                    text=json.dumps(
                        {"candidates": [{"index": 1, "visual_score": 0.9, "is_relevant": True, "reject_reason": None}]}
                    )
                )

        return SimpleNamespace(models=FakeModels())

    router = LLMRouter(isolated_config, gemini_client_factory=fake_gemini_factory)
    settings_vision = StoredSettings(
        gemini_api_key="gem_ok",
        smithsonian_api_key="si_ok",
        europeana_api_key="eu_ok",
        ai_clip_verification=True,
    )
    scene_real = PacedScene(
        id="scene_real",
        index=0,
        start_sec=0.0,
        end_sec=3.0,
        duration_sec=3.0,
        is_hook=True,
        spoken_line="The vintage lunar module stood inside a museum collection.",
        words=[],
    )
    plan_real = SceneVisualPlan(
        scene_id="scene_real",
        visual_query="vintage lunar module hardware",
        fallback_query="apollo spacecraft",
        visual_keywords=["lunar", "module", "hardware"],
        source="gemini",
        preferred_media_type="real_photo",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        search = MediaSearchService(http_client=client)
        res = await search.search_scenes(
            [scene_real],
            {"scene_real": plan_real},
            GenerationSettings(format="16:9"),
            settings_vision,
            story_theme="space history",
            router_session=router.new_session(settings_vision),
        )

    assert "api.si.edu" in seen_hosts
    assert "api.europeana.eu" in seen_hosts
    assert res.matches_by_scene_id["scene_real"].selected_clip is not None
    joined_prompt = " ".join(vision_prompts).lower()
    assert "paintings" in joined_prompt
    assert "engravings" in joined_prompt
    assert "flower" in joined_prompt
    assert "conference" in joined_prompt


@pytest.mark.asyncio
async def test_wikipedia_rest_portrait_fallback_and_dns_circuit_breaker() -> None:
    seen_ua: list[str] = []

    def wiki_handler(request: httpx.Request) -> httpx.Response:
        seen_ua.append(request.headers.get("user-agent", ""))
        url_str = str(request.url)
        if request.url.host == "en.wikipedia.org" and "/w/api.php" in url_str:
            if request.url.params.get("prop") == "pageimages|info":
                # Empty pageimages triggers REST v1 summary fallback!
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "pages": {
                                "1": {"pageid": 1, "index": 1, "title": "Carl Sagan"},
                                "2": {"pageid": 2, "index": 2, "title": "Fair Use Page"},
                            }
                        }
                    },
                )
        if "/api/rest_v1/page/summary/Carl_Sagan" in url_str:
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "pageid": 777,
                    "title": "Carl Sagan",
                    "description": "American astronomer and planetary scientist",
                    "originalimage": {
                        "source": "https://upload.wikimedia.org/wikipedia/commons/b/be/Carl_Sagan_Planetary_Society.JPG",
                        "width": 1600,
                        "height": 1200,
                    },
                    "thumbnail": {
                        "source": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/Carl_Sagan.jpg",
                        "width": 640,
                        "height": 480,
                    },
                    "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Carl_Sagan"}},
                },
            )
        if "/api/rest_v1/page/summary/Fair_Use_Page" in url_str:
            # Must reject /wikipedia/en/ local fair-use uploads!
            return httpx.Response(
                200,
                json={
                    "type": "standard",
                    "pageid": 888,
                    "title": "Fair Use",
                    "originalimage": {
                        "source": "https://upload.wikimedia.org/wikipedia/en/f/f1/Protected_cover.jpg",
                        "width": 1600,
                        "height": 1200,
                    },
                },
            )
        raise AssertionError(f"Unexpected request: {url_str}")

    import asyncio

    async with httpx.AsyncClient(transport=httpx.MockTransport(wiki_handler)) as wiki_client:
        clips = await search_wikipedia(
            wiki_client,
            asyncio.Semaphore(2),
            "Carl Sagan",
            lambda _d: asyncio.sleep(0),
        )

    assert len(clips) == 1
    assert clips[0].provider == "wikipedia"
    assert clips[0].media_type == "image"
    assert "Carl_Sagan_Planetary_Society.JPG" in (clips[0].image_url or "")
    assert clips[0].attribution.source_url == "https://en.wikipedia.org/wiki/Carl_Sagan"
    assert all("Foxet/0.1.0" in ua for ua in seen_ua)

    # DNS / ConnectError circuit-breaker test across 5 real_photo scenes:
    # Openverse fails with ConnectError("[Errno 11001] getaddrinfo failed"), pauses after 2 calls,
    # emits 1 concise summary warning instead of 5 identical per-scene warnings.
    scenes = [
        PacedScene(
            id=f"scene_{i:03d}",
            index=i - 1,
            start_sec=float((i - 1) * 3),
            end_sec=float(i * 3),
            duration_sec=3.0,
            is_hook=True,
            spoken_line=f"Historical mission portrait {entity}.",
            words=[],
        )
        for i, entity in enumerate(["Apollo 11", "Voyager 1", "Carl Sagan", "Pale Blue Dot", "Hubble"], start=1)
    ]
    plans = {
        sc.id: SceneVisualPlan(
            scene_id=sc.id,
            visual_query=f"{entity} archive",
            fallback_query=f"{entity} mission",
            visual_keywords=[entity.lower()],
            source="gemini",
            preferred_media_type="real_photo",
            entity_focus=entity,
        )
        for sc, entity in zip(scenes, ["Apollo 11", "Voyager 1", "Carl Sagan", "Pale Blue Dot", "Hubble"])
    }

    host_hits: dict[str, int] = {"api.openverse.org": 0, "en.wikipedia.org": 0}

    def dns_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openverse.org":
            host_hits["api.openverse.org"] += 1
            raise httpx.ConnectError("[Errno 11001] getaddrinfo failed") from socket.gaierror(
                11001, "getaddrinfo failed"
            )
        if host == "en.wikipedia.org":
            host_hits["en.wikipedia.org"] += 1
            return httpx.Response(200, json={"query": {"pages": {}}})
        if host in {"commons.wikimedia.org", "images-api.nasa.gov"}:
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(dns_handler)) as dns_client:
        search = MediaSearchService(http_client=dns_client, max_concurrency_per_provider=1)
        res = await search.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(enable_real_photos=True),
        )

    assert host_hits["api.openverse.org"] == 2
    openverse_warnings = [w for w in res.warnings if "openverse" in w.lower()]
    assert len(openverse_warnings) == 1
    assert "paused" in openverse_warnings[0].lower()
    assert "2" in openverse_warnings[0]


def test_strict_sentence_boundary_pacing_prevents_straddling_thoughts() -> None:
    specs = [
        ("Six", 0.00, 0.25),
        ("billion", 0.28, 0.65),
        ("kilometers", 0.68, 1.25),
        ("away,", 1.28, 1.65),
        ("at", 1.72, 1.88),
        ("the", 1.90, 2.02),
        ("edge", 2.04, 2.28),
        ("of", 2.30, 2.42),
        ("deep", 2.44, 2.70),
        ("space.", 2.72, 3.15),
        ("Back", 3.30, 3.60),
        ("on", 3.62, 3.76),
        ("Earth,", 3.78, 4.18),
        ("bustling", 4.24, 4.68),
        ("cities", 4.70, 5.10),
        ("kept", 5.12, 5.40),
        ("moving", 5.42, 5.78),
        ("below.", 5.80, 6.25),
        ("Engineers", 6.45, 7.00),
        ("commanded", 7.04, 7.55),
        ("the", 7.58, 7.70),
        ("probe", 7.72, 8.10),
        ("to", 8.12, 8.24),
        ("turn", 8.26, 8.52),
        ("the", 8.54, 8.66),
        ("camera", 8.68, 9.05),
        ("around.", 9.08, 9.55),
        ("In", 9.70, 9.86),
        ("a", 9.88, 9.98),
        ("single", 10.00, 10.35),
        ("beam", 10.38, 10.68),
        ("of", 10.70, 10.82),
        ("sunlight,", 10.84, 11.40),
        ("Earth", 11.45, 11.80),
        ("appeared", 11.82, 12.25),
        ("as", 12.28, 12.40),
        ("a", 12.42, 12.50),
        ("tiny", 12.52, 12.88),
        ("pixel.", 12.90, 13.45),
    ]
    words = _words_from_sentence_specs(specs)

    for pace in ("dynamic", "balanced", "relaxed"):
        for hook in ("punchy_30s", "normal"):
            scenes = pace_words_into_scenes(
                words,
                13.5,
                GenerationSettings(format="16:9", pace=pace, hook=hook),
            )
            assert scenes[0].start_sec == 0.0
            assert scenes[-1].end_sec == 13.5
            for sc in scenes:
                assert not (
                    "of deep space." in sc.spoken_line and "Back on Earth" in sc.spoken_line
                ), f"Straddled boundary in ({pace}, {hook}): {sc.spoken_line!r}"
                assert not (
                    "camera around." in sc.spoken_line and "In a single beam" in sc.spoken_line
                ), f"Straddled boundary in ({pace}, {hook}): {sc.spoken_line!r}"
                assert not sc.spoken_line.lower().endswith("tiny")

    # Verify visual_judge prompt & compute_lite_match_score sanity on macro flower mismatch.
    flower_clip = MediaClip(
        id="coverr:flw1",
        provider="coverr",
        provider_id="flw1",
        media_type="video",
        title="macro yellow flower blossom camera lens sunlight",
        video_url="https://cdn.coverr.co/flw1.mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.5,
        attribution=SourceAttribution(
            provider="coverr",
            creator_name="Nature",
            source_url="https://coverr.co/videos/flower-1",
            license="Coverr License",
        ),
    )
    space_plan = SceneVisualPlan(
        scene_id="s1",
        visual_query="earth sunlight beam camera",
        fallback_query="pale blue dot space",
        visual_keywords=["earth", "sunlight", "camera"],
        source="gemini",
        preferred_media_type="video",
    )
    flower_score = compute_lite_match_score(
        flower_clip,
        scene_duration=3.0,
        spoken_line="In a single beam of sunlight, turn the camera around.",
        plan=space_plan,
        video_format="16:9",
        story_theme="voyager deep space",
    )
    assert flower_score < 0.45
