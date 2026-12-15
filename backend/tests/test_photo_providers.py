"""Tests for real-photo providers, StoryService entity flagging, and photo search prioritization."""

from __future__ import annotations

import httpx
import pytest

from app.config import AppConfig
from app.models.settings import StoredSettings
from app.models.timeline import GenerationSettings, TimedWord
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.story import StoryService, detect_real_photo_entity


def test_detect_real_photo_entity_flags_public_figures_landmarks_and_events() -> None:
    flagged_1, entity_1 = detect_real_photo_entity(
        "Neil Armstrong stepped onto the lunar surface during Apollo 11."
    )
    assert flagged_1 is True
    assert entity_1 is not None

    flagged_2, entity_2 = detect_real_photo_entity(
        "Visitors gathered beneath the Eiffel Tower in downtown Paris."
    )
    assert flagged_2 is True
    assert "eiffel tower" in entity_2.lower()

    # Generic scenic narration should not trigger real-photo mode.
    flagged_generic, entity_generic = detect_real_photo_entity(
        "Mountain trails await hikers at sunrise."
    )
    assert flagged_generic is False
    assert entity_generic is None


@pytest.mark.asyncio
async def test_story_and_search_prioritize_real_photos_for_entity_scenes(
    isolated_config: AppConfig,
) -> None:
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="In 1969, Apollo 11 carried astronauts toward the Moon.",
            words=[TimedWord(word="Apollo", start_sec=0.0, end_sec=0.5)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=3.0,
            end_sec=6.0,
            duration_sec=3.0,
            is_hook=True,
            spoken_line="Morning commuters rush past office towers.",
            words=[TimedWord(word="Morning", start_sec=3.0, end_sec=3.5)],
        ),
    ]

    story = StoryService(isolated_config)
    story_result = await story.generate_visual_queries(
        " ".join(s.spoken_line for s in scenes),
        scenes,
        GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        StoredSettings(),
    )
    assert story_result.plans_by_scene_id["scene_001"].prefers_real_photo is True
    assert story_result.plans_by_scene_id["scene_002"].prefers_real_photo is False

    seen_hosts: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.add(request.url.host)
        if request.url.host == "en.wikipedia.org":
            if request.url.params.get("prop") == "pageimages|info":
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "pages": {
                                "501": {
                                    "pageid": 501,
                                    "title": "Apollo 11",
                                    "fullurl": "https://en.wikipedia.org/wiki/Apollo_11",
                                    "pageimage": "Apollo_11_bootprint.jpg",
                                }
                            }
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "9901": {
                                "pageid": 9901,
                                "title": "File:Apollo_11_bootprint.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/apollo11.jpg",
                                        "thumburl": "https://upload.wikimedia.org/apollo11_thumb.jpg",
                                        "width": 1920,
                                        "height": 1080,
                                        "mime": "image/jpeg",
                                        "extmetadata": {
                                            "LicenseShortName": {"value": "Public domain"},
                                            "Artist": {"value": "NASA"},
                                        },
                                    }
                                ],
                            }
                        }
                    }
                },
            )

        if request.url.host == "commons.wikimedia.org":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "601": {
                                "pageid": 601,
                                "title": "File:Apollo_11_launch.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://upload.wikimedia.org/launch.jpg",
                                        "width": 1600,
                                        "height": 900,
                                        "mime": "image/jpeg",
                                        "extmetadata": {
                                            "LicenseShortName": {"value": "CC BY 4.0"},
                                            "Artist": {"value": "NASA Archive"},
                                        },
                                    }
                                ],
                            }
                        }
                    }
                },
            )

        if request.url.host == "images-api.nasa.gov":
            return httpx.Response(
                200,
                json={
                    "collection": {
                        "items": [
                            {
                                "data": [
                                    {
                                        "nasa_id": "AS11-40-5874",
                                        "title": "Apollo 11 Buzz Aldrin on Moon",
                                        "center": "JSC",
                                    }
                                ],
                                "links": [
                                    {
                                        "href": "https://images-assets.nasa.gov/as11.jpg",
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

        if request.url.host == "api.openverse.org":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "ov_apollo_1",
                            "title": "Apollo 11 capsule",
                            "url": "https://cdn.openverse.org/apollo11_capsule.jpg",
                            "license": "cc0",
                            "width": 1280,
                            "height": 720,
                            "creator": "Space Museum",
                        }
                    ]
                },
            )

        if request.url.host == "api.coverr.co":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": f"cv_{vid}",
                            "title": "morning commuters office towers street",
                            "duration": 10,
                            "max_width": 1920,
                            "max_height": 1080,
                            "is_premium": False,
                            "is_ai_generated": False,
                            "url": f"https://coverr.co/videos/commuters-office-{vid}",
                            "poster": f"https://cdn.coverr.co/{vid}.jpg",
                            "urls": {
                                "mp4": f"https://cdn.coverr.co/{vid}.mp4",
                                "mp4_download": f"https://cdn.coverr.co/{vid}_dl.mp4",
                            },
                        }
                        for vid in (81, 82, 83, 84)
                    ]
                },
            )

        raise AssertionError(f"Unexpected host {request.url.host}")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        search = MediaSearchService(http_client=client)
        result = await search.search_scenes(
            scenes,
            story_result.plans_by_scene_id,
            GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
            StoredSettings(coverr_api_key="cv_test"),
        )

    assert {"en.wikipedia.org", "commons.wikimedia.org", "images-api.nasa.gov", "api.openverse.org", "api.coverr.co"} <= seen_hosts
    # Scene 001 flagged prefers_real_photo=True gets a real commercial-safe photo.
    m1 = result.matches_by_scene_id["scene_001"]
    assert m1.selected_clip is not None
    assert m1.selected_clip.media_type == "image"
    assert m1.selected_clip.provider in {"wikipedia", "wikimedia", "nasa", "openverse"}
    assert len(m1.alternates) >= 3

    # Scene 002 gets a stock video.
    m2 = result.matches_by_scene_id["scene_002"]
    assert m2.selected_clip is not None
    assert m2.selected_clip.media_type == "video"
    assert m2.selected_clip.provider == "coverr"
