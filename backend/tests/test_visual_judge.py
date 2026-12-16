"""Tests for local visual judging (full vs lite degradation) and hook-first priority assignment."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.models.settings import StoredSettings
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    SourceAttribution,
    TimedWord,
)
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan
from app.services.visual_judge import VisualJudge, VisualScoringUnavailableError


def test_settings_api_persists_visual_scoring_mode(api_client: TestClient) -> None:
    initial = api_client.get("/api/settings").json()
    assert initial["visual_scoring_mode"] == "lite"
    assert initial["default_visual_scoring_mode"] == "lite"
    assert initial["visual_scoring_mode_override"] is None

    updated = api_client.put(
        "/api/settings",
        json={"visual_scoring_mode": "full"},
    )
    assert updated.status_code == 200
    assert updated.json()["visual_scoring_mode"] == "full"
    assert updated.json()["visual_scoring_mode_override"] == "full"

    cleared = api_client.put("/api/settings", json={"visual_scoring_mode": ""})
    assert cleared.status_code == 200
    assert cleared.json()["visual_scoring_mode"] == "lite"
    assert cleared.json()["visual_scoring_mode_override"] is None


@pytest.mark.asyncio
async def test_visual_judge_full_mode_uses_vlm_and_gracefully_degrades_when_missing(
    tmp_path: Path,
) -> None:
    thumb = tmp_path / "thumb.png"
    thumb.write_bytes(b"fake-png-bytes")

    scene = PacedScene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=3.0,
        duration_sec=3.0,
        is_hook=True,
        spoken_line="Golden sunset over ocean waves.",
        words=[TimedWord(word="Golden", start_sec=0.0, end_sec=0.5)],
    )
    plan = SceneVisualPlan(
        scene_id="scene_001",
        visual_query="golden sunset ocean waves",
        visual_keywords=["sunset", "ocean", "waves"],
        source="gemini",
    )
    clip = MediaClip(
        id="pexels:701",
        provider="pexels",
        provider_id="701",
        media_type="video",
        title="sunset ocean waves",
        video_url="https://videos.pexels.com/701.mp4",
        thumbnail_url=thumb.as_uri(),
        duration_sec=8.0,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.5,
        attribution=SourceAttribution(
            provider="pexels",
            creator_name="OceanCam",
            source_url="https://www.pexels.com/video/701/",
            license="Pexels License",
        ),
    )

    class StubScorer:
        def ensure_ready(self) -> None:
            return None

        def score(self, image_bytes: bytes, text: str) -> float:
            assert image_bytes == b"fake-png-bytes"
            assert "golden sunset ocean waves" in text
            return 0.96

    judge_full = VisualJudge(vlm_scorer=StubScorer())
    full_res = await judge_full.score_candidates(
        mode="full",
        scenes=[scene],
        visual_plans={"scene_001": plan},
        pools_by_scene_id={"scene_001": [clip]},
        video_format="16:9",
    )
    assert full_res.effective_mode == "full"
    assert full_res.warnings == []
    assert full_res.pools_by_scene_id["scene_001"][0].visual_score == 0.96

    class MissingWeightsScorer:
        def ensure_ready(self) -> None:
            raise VisualScoringUnavailableError("OpenCLIP weights missing")

        def score(self, _image_bytes: bytes, _text: str) -> float:
            raise AssertionError("score should not be called when unavailable")

    judge_degraded = VisualJudge(vlm_scorer=MissingWeightsScorer())
    lite_res = await judge_degraded.score_candidates(
        mode="full",
        scenes=[scene],
        visual_plans={"scene_001": plan},
        pools_by_scene_id={"scene_001": [clip]},
        video_format="16:9",
    )
    assert lite_res.effective_mode == "lite"
    assert any("degraded gracefully to lite mode" in w for w in lite_res.warnings)
    assert lite_res.pools_by_scene_id["scene_001"][0].visual_score is None


@pytest.mark.asyncio
async def test_priority_assignment_gives_hook_scenes_first_pick_and_no_repeats() -> None:
    # Scene 001 is non-hook (e.g., if placed out of hook window in synthetic test) while Scene 002 is hook.
    # Both share the exact same top candidate IDs; Scene 002 (is_hook=True) must claim the best clip first.
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=35.0,
            end_sec=38.0,
            duration_sec=3.0,
            is_hook=False,
            spoken_line="City skyline overview.",
            words=[TimedWord(word="City", start_sec=35.0, end_sec=35.5)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=0.0,
            end_sec=2.0,
            duration_sec=2.0,
            is_hook=True,
            spoken_line="City skyline hook opening.",
            words=[TimedWord(word="City", start_sec=0.0, end_sec=0.4)],
        ),
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="city skyline",
            visual_keywords=["city", "skyline"],
            source="fallback",
        ),
        "scene_002": SceneVisualPlan(
            scene_id="scene_002",
            visual_query="city skyline",
            visual_keywords=["city", "skyline"],
            source="fallback",
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "id": "9001",
                        "title": "city skyline aerial view",
                        "duration": 10,
                        "max_width": 1920,
                        "max_height": 1080,
                        "is_premium": False,
                        "is_ai_generated": False,
                        "url": "https://coverr.co/videos/city-skyline-9001",
                        "urls": {"mp4": "https://cdn.coverr.co/9001.mp4"},
                    },
                    {
                        "id": "9002",
                        "title": "urban building street skyline",
                        "duration": 10,
                        "max_width": 1280,
                        "max_height": 720,
                        "is_premium": False,
                        "is_ai_generated": False,
                        "url": "https://coverr.co/videos/urban-building-9002",
                        "urls": {"mp4": "https://cdn.coverr.co/9002.mp4"},
                    },
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = MediaSearchService(http_client=client)
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(coverr_api_key="cv_test"),
        )

    hook_clip = result.matches_by_scene_id["scene_002"].selected_clip
    other_clip = result.matches_by_scene_id["scene_001"].selected_clip
    assert hook_clip is not None and other_clip is not None
    # Hook scene claims the highest-scoring 1080p clip first; non-hook gets the next distinct clip.
    assert hook_clip.id == "coverr:9001"
    assert other_clip.id == "coverr:9002"
    assert hook_clip.id != other_clip.id


def test_file_uri_to_path_windows_and_posix() -> None:
    from app.services.http_client import file_uri_to_path

    win_thumb = file_uri_to_path(
        "file:///C:/Users/runneradmin/AppData/Local/Temp/thumb.png"
    )
    assert str(win_thumb).startswith("C:")
    assert not str(win_thumb).startswith("/")
    assert win_thumb.name == "thumb.png"

    win_spaces = file_uri_to_path("file:///C:/My%20Videos/clip%201.mp4")
    assert str(win_spaces).startswith("C:")
    assert not str(win_spaces).startswith("/")
    assert "My Videos" in str(win_spaces)
    assert win_spaces.name == "clip 1.mp4"

    win_localhost = file_uri_to_path("file://localhost/D:/Media/shot.jpg")
    assert str(win_localhost).startswith("D:")
    assert not str(win_localhost).startswith("/")
    assert win_localhost.name == "shot.jpg"

    posix_path = file_uri_to_path("file:///tmp/my%20folder/thumb.png")
    assert str(posix_path) == "/tmp/my folder/thumb.png"

    with pytest.raises(ValueError):
        file_uri_to_path("https://example.com/a.png")
