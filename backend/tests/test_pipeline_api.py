"""End-to-end tests for async job submission, step progress polling, and timeline.json output."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import jsonschema
import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from app.services.media_search import MediaSearchService
from app.services.story import StoryQueryBatch, StorySceneQuery, StoryService
from app.services.transcription import FasterWhisperTranscriber
from tests.conftest import (
    build_fake_whisper_segments,
    make_mp3_bytes,
    make_silent_wav_bytes,
)

REPO_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "timeline.schema.json"


def _poll_until_terminal(client: TestClient, job_id: str, timeout_sec: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last_payload: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        last_payload = resp.json()
        if last_payload["status"] in {"completed", "failed"}:
            return last_payload
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last_payload}")


def test_full_async_pipeline_produces_valid_timeline_json(
    isolated_config: AppConfig,
) -> None:
    def fake_whisper_factory(*_args, **_kwargs):
        return SimpleNamespace(
            transcribe=lambda _path, **_kw: build_fake_whisper_segments(
                [
                    ("Every", 0.0, 0.4, 0.98),
                    ("morning,", 0.45, 0.9, 0.97),
                    ("commuters", 0.95, 1.45, 0.96),
                    ("fill", 1.5, 1.75, 0.99),
                    ("downtown.", 1.8, 2.3, 0.97),
                    ("Neon", 2.5, 2.9, 0.95),
                    ("signs", 2.95, 3.4, 0.94),
                    ("glow", 3.45, 3.9, 0.96),
                    ("above", 3.95, 4.3, 0.98),
                    ("wet", 4.35, 4.65, 0.97),
                    ("streets.", 4.7, 5.2, 0.98),
                ],
                duration=5.4,
                language="en",
            )
        )

    def fake_gemini_factory(_api_key: str):
        return SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kw: SimpleNamespace(
                    parsed=StoryQueryBatch(
                        story_theme="city morning commuters",
                        scenes=[
                            StorySceneQuery(
                                scene_id="scene_001",
                                visual_query="morning commuters busy downtown",
                                fallback_query="city street morning",
                                visual_keywords=["morning", "commuters", "downtown"],
                            ),
                            StorySceneQuery(
                                scene_id="scene_002",
                                visual_query="neon signs wet street",
                                fallback_query="city night street",
                                visual_keywords=["neon", "street", "wet"],
                            ),
                        ],
                    )
                )
            )
        )

    def media_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.coverr.co":
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": f"cv_{idx}",
                            "title": "morning commuters neon wet city street downtown",
                            "duration": 10,
                            "max_width": 1920,
                            "max_height": 1080,
                            "is_premium": False,
                            "is_ai_generated": False,
                            "url": f"https://coverr.co/videos/street-{idx}",
                            "poster": f"https://cdn.coverr.co/{idx}.jpg",
                            "urls": {
                                "mp4": f"https://cdn.coverr.co/{idx}.mp4",
                                "mp4_download": f"https://cdn.coverr.co/{idx}_dl.mp4",
                            },
                        }
                        for idx in (11, 12, 13)
                    ]
                },
            )
        if request.url.host in ("cdn.coverr.co", "i.vimeocdn.com"):
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nfakethumb")
        return httpx.Response(
            200,
            json={
                "hits": [
                    {
                        "id": idx,
                        "duration": 12,
                        "tags": "morning city street neon wet commuters downtown",
                        "user": f"PixUser{idx}",
                        "user_id": idx,
                        "pageURL": f"https://pixabay.com/videos/id-{idx}/",
                        "videos": {
                            "large": {
                                "url": f"https://cdn.pixabay.com/{idx}.mp4",
                                "width": 1920,
                                "height": 1080,
                                "thumbnail": f"https://i.vimeocdn.com/{idx}.jpg",
                            }
                        },
                    }
                    for idx in (21, 22, 23)
                ]
            },
        )

    transport = httpx.MockTransport(media_handler)
    async_client = httpx.AsyncClient(transport=transport)

    app = create_app(
        isolated_config,
        transcriber=FasterWhisperTranscriber(isolated_config, model_factory=fake_whisper_factory),
        story_service=StoryService(isolated_config, client_factory=fake_gemini_factory),
        media_search_service=MediaSearchService(http_client=async_client),
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        settings_resp = client.put(
            "/api/settings",
            json={
                "coverr_api_key": "cv_test_12345",
                "pixabay_api_key": "pb_test_67890",
                "gemini_api_key": "gm_test_abcde",
                "ai_clip_verification": False,
            },
        )
        assert settings_resp.status_code == 200

        create_resp = client.post(
            "/api/jobs",
            data={
                "format": "16:9",
                "pace": "dynamic",
                "hook": "punchy_30s",
                "project_name": "City Morning",
            },
            files={"audio": ("voice.wav", make_silent_wav_bytes(5.4), "audio/wav")},
        )
        assert create_resp.status_code == 202
        created_job = create_resp.json()["job"]
        job_id = created_job["job_id"]
        project_id = created_job["project_id"]

        final_job = _poll_until_terminal(client, job_id)
        assert final_job["status"] == "completed"
        assert final_job["progress_percent"] == 100
        assert final_job["timeline_ready"] is True
        assert all(step["status"] == "completed" for step in final_job["steps"])

        timeline_resp = client.get(f"/api/projects/{project_id}/timeline")
        assert timeline_resp.status_code == 200
        timeline_json = timeline_resp.json()

        schema = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(timeline_json)

        assert timeline_json["project"]["name"] == "City Morning"
        assert timeline_json["metadata"]["story_engine"] == "gemini"
        assert timeline_json["metadata"]["gemini_model"] == "gemini-3.5-flash-lite"
        assert len(timeline_json["scenes"]) >= 2

        selected_ids = [s["selected_clip"]["id"] for s in timeline_json["scenes"]]
        assert len(set(selected_ids)) == len(selected_ids)
        for scene in timeline_json["scenes"]:
            assert len(scene["alternates"]) >= 3
            assert scene["selected_clip"]["media_type"] == "video"
            assert scene["selected_clip"]["trim_start_sec"] == 0.0

        # Verify persisted files live exclusively inside isolated_config.data_dir (tmp_path).
        on_disk = isolated_config.projects_dir / project_id / "timeline.json"
        assert on_disk.exists()
        assert json.loads(on_disk.read_text(encoding="utf-8")) == timeline_json


def test_pipeline_runs_with_zero_api_keys_and_marks_scenes_needs_review(
    isolated_config: AppConfig,
) -> None:
    def fake_whisper_factory(*_args, **_kwargs):
        return SimpleNamespace(
            transcribe=lambda _path, **_kw: build_fake_whisper_segments(
                [
                    ("Mountain", 0.0, 0.5, 0.98),
                    ("trails", 0.55, 1.0, 0.96),
                    ("await", 1.05, 1.45, 0.95),
                    ("hikers.", 1.5, 2.0, 0.99),
                ],
                duration=2.1,
                language="en",
            )
        )

    app = create_app(
        isolated_config,
        transcriber=FasterWhisperTranscriber(isolated_config, model_factory=fake_whisper_factory),
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        create_resp = client.post(
            "/api/jobs",
            data={"format": "9:16", "pace": "balanced", "hook": "normal"},
            files={"audio": ("demo.mp3", make_mp3_bytes(), "audio/mpeg")},
        )
        assert create_resp.status_code == 202
        created_job = create_resp.json()["job"]

        final_job = _poll_until_terminal(client, created_job["job_id"])
        assert final_job["status"] == "completed"
        assert len(final_job["warnings"]) >= 2

        timeline = client.get(f"/api/projects/{created_job['project_id']}/timeline").json()
        schema = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(timeline)

        assert timeline["metadata"]["story_engine"] == "local_fallback"
        assert timeline["metadata"]["providers_queried"] == []
        for scene in timeline["scenes"]:
            assert scene["visual_query_source"] == "fallback"
            assert scene["selected_clip"] is None
            assert scene["match_score"] is None
            assert scene["source_attribution"] is None
            assert scene["needs_review"] is True


def test_invalid_audio_and_missing_job_return_clean_http_errors(
    api_client: TestClient,
) -> None:
    bad_upload = api_client.post(
        "/api/jobs",
        files={"audio": ("bad.txt", b"hello", "text/plain")},
    )
    assert bad_upload.status_code == 400
    assert "Only .mp3 and .wav" in bad_upload.json()["detail"]

    missing_job = api_client.get("/api/jobs/job_does_not_exist")
    assert missing_job.status_code == 404

    missing_timeline = api_client.get("/api/projects/proj_does_not_exist/timeline")
    assert missing_timeline.status_code == 404
