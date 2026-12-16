"""Milestone C backend tests: rotating scrubbed logs, diagnostics ZIP, health checks, custom search, local clip upload/export, and bundled bin discovery."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import __version__ as FOXET_VERSION
from app.config import TIMELINE_SCHEMA_VERSION, AppConfig, resolve_bundled_bin_dir
from app.main import create_app
from app.models.jobs import JobStatus, JobStepProgress
from app.models.settings import SettingsUpdateRequest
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
from app.services.ffmpeg_probe import build_subprocess_kwargs, resolve_ffmpeg_binaries
from app.services.llm_router import LLMRouter
from app.services.logging_setup import configure_rotating_logging, detach_rotating_log_handler
from app.services.media_search import MediaSearchService
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore
from tests.conftest import make_silent_wav_bytes


def _sample_timeline(project_id: str, *, with_clip: bool = False) -> Timeline:
    now = datetime(2026, 12, 16, 1, 0, tzinfo=timezone.utc)
    clip = (
        MediaClip(
            id="pixabay:999",
            provider="pixabay",
            provider_id="999",
            media_type="video",
            title="Space Launch",
            video_url="https://cdn.example.com/999.mp4",
            thumbnail_url="https://cdn.example.com/999.jpg",
            duration_sec=8.0,
            trim_start_sec=0.0,
            width=1920,
            height=1080,
            aspect_ratio=1.7778,
            match_score=0.88,
            attribution=SourceAttribution(
                provider="pixabay",
                creator_name="Tester",
                source_url="https://pixabay.com/videos/id-999/",
                license="Pixabay License",
            ),
        )
        if with_clip
        else None
    )
    scene = Scene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=1.5,
        duration_sec=1.5,
        is_hook=True,
        spoken_line="A rocket climbs through the night sky.",
        words=[
            TimedWord(word="A", start_sec=0.0, end_sec=0.2),
            TimedWord(word="rocket", start_sec=0.2, end_sec=0.6),
            TimedWord(word="climbs", start_sec=0.6, end_sec=1.0),
            TimedWord(word="high", start_sec=1.0, end_sec=1.5),
        ],
        visual_query="rocket night sky",
        visual_query_source="fallback",
        visual_keywords=["rocket", "night", "sky"],
        preferred_media_type="video",
        fallback_query="space stars",
        selected_clip=clip,
        alternates=[],
        match_score=clip.match_score if clip else None,
        source_attribution=clip.attribution if clip else None,
        needs_review=not with_clip,
        review_reason=None if with_clip else "No matching clip found.",
    )
    return Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id=project_id,
            name="Milestone C Project",
            created_at=now,
            updated_at=now,
            audio=AudioSource(
                filename="voice.wav",
                path="source.wav",
                duration_sec=1.5,
                language="en",
            ),
            full_transcript="A rocket climbs through the night sky.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[scene],
        metadata=TimelineMetadata(
            job_id="job_mc_01",
            whisper_model="base",
            story_engine="local_fallback",
            story_theme="space exploration",
            visual_scoring_mode="lite",
            providers_queried=["pixabay"] if with_clip else [],
            warnings=[],
        ),
    )


def _save_project(tmp_path: Path, project_id: str = "proj_mc", *, with_clip: bool = False) -> tuple[AppConfig, ProjectStore, Timeline]:
    config = AppConfig(data_dir=tmp_path / "appdata")
    config.ensure_directories()
    store = ProjectStore(config)
    store.save_audio(project_id, ".wav", make_silent_wav_bytes(1.6))
    tl = _sample_timeline(project_id, with_clip=with_clip)
    store.save_timeline(project_id, tl)
    return config, store, tl


def test_rotating_scrubbed_logging_rotates_and_redacts_all_secrets(tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path / "appdata")
    config.ensure_directories()
    settings_store = SettingsStore(config)
    secret_gem = "AIzaSySecretGeminiKeyValue987654"
    secret_pix = "pix-super-secret-token-value-123"
    secret_cov = "cov-secret-header-value-456"
    settings_store.update(
        SettingsUpdateRequest(
            gemini_api_key=secret_gem,
            pixabay_api_key=secret_pix,
            coverr_api_key=secret_cov,
        )
    )

    handler = configure_rotating_logging(
        config,
        settings_store,
        max_bytes=600,
        backup_count=2,
    )
    try:
        test_logger = logging.getLogger("foxet.test_rotation")
        for idx in range(25):
            test_logger.info(
                "Attempt %d key=%s header Authorization: Bearer secretTokenABC12345 url=https://pixabay.com/api/?key=%s&q=space x-api-key: %s",
                idx,
                secret_gem,
                secret_pix,
                secret_cov,
            )
    finally:
        detach_rotating_log_handler(handler)

    log_files = sorted(config.logs_dir.glob("backend.log*"))
    assert len(log_files) >= 2, "Expected rotating file handler to produce backup log files"
    assert (config.logs_dir / "backend.log.1").is_file()

    combined = "\n".join(p.read_text(encoding="utf-8") for p in log_files)
    assert "[REDACTED]" in combined
    assert secret_gem not in combined
    assert secret_pix not in combined
    assert secret_cov not in combined
    assert "secretTokenABC12345" not in combined


def test_diagnostics_export_zip_contains_scrubbed_logs_and_failed_jobs(tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path / "appdata")
    config.ensure_directories()
    settings_store = SettingsStore(config)
    project_store = ProjectStore(config)

    gem_secret = "AIzaSyDiagZipLeakCheck000111222"
    pix_secret = "pixDiagZipLeakCheck333444555"
    cov_secret = "covDiagZipLeakCheck666777888"
    settings_store.update(
        SettingsUpdateRequest(
            gemini_api_key=gem_secret,
            pixabay_api_key=pix_secret,
            coverr_api_key=cov_secret,
        )
    )

    config.backend_log_file.write_text(
        f"INFO startup ok\nERROR upstream failure key={gem_secret} x-api-key: {cov_secret}\n",
        encoding="utf-8",
    )
    config.desktop_log_file.write_text(
        f"[1700000] [INFO] foxet.desktop: booted pix={pix_secret}\n",
        encoding="utf-8",
    )

    now = datetime.now(timezone.utc)
    failed_job = JobStatus(
        job_id="job_failed_diag",
        project_id="proj_failed_diag",
        project_name="Broken Audio",
        status="failed",
        current_step="searching",
        progress_percent=60,
        message=f"Failed with {gem_secret}",
        steps=[JobStepProgress(name="transcribing", label="Transcribing", status="completed")],
        settings=GenerationSettings(),
        audio_filename="broken.wav",
        created_at=now,
        updated_at=now,
        error=f"Invalid key {pix_secret}",
        warnings=[f"Rejected {cov_secret}"],
    )
    project_store.save_job(failed_job)

    app = create_app(config)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        resp = client.get("/api/diagnostics/export")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/zip")
        disp = resp.headers.get("content-disposition", "")
        assert "foxet-diagnostics-" in disp and ".zip" in disp

        with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
            names = set(zf.namelist())
            assert {"summary.json", "diagnostics.txt", "logs/backend.log", "logs/desktop.log"} <= names

            summary = json.loads(zf.read("summary.json").decode("utf-8"))
            assert summary["foxet_version"] == FOXET_VERSION
            assert len(summary["failed_jobs"]) == 1
            assert summary["failed_jobs"][0]["job_id"] == "job_failed_diag"
            assert summary["provider_health_summary"]["gemini"]["configured"] is True
            assert summary["provider_health_summary"]["pixabay"]["configured"] is True
            assert summary["provider_health_summary"]["coverr"]["configured"] is True

            for member in names:
                content = zf.read(member).decode("utf-8")
                assert gem_secret not in content
                assert pix_secret not in content
                assert cov_secret not in content


def test_health_and_providers_health_live_and_static(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = AppConfig(data_dir=tmp_path / "appdata")
    config.ensure_directories()
    settings_store = SettingsStore(config)
    settings_store.update(
        SettingsUpdateRequest(
            gemini_api_key="gem-health-secret-999",
            pixabay_api_key="pix-health-secret-888",
            coverr_api_key="cov-health-secret-777",
        )
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "pixabay.com" in url:
            return httpx.Response(200, json={"totalHits": 42, "hits": []})
        if "api.coverr.co" in url:
            return httpx.Response(401, json={"error": "invalid api key"})
        if "en.wikipedia.org" in url:
            return httpx.Response(200, json={"title": "Earth"})
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    media_search = MediaSearchService(http_client=mock_http, cache_dir=config.pixabay_cache_dir)
    llm_router = LLMRouter(config)

    async def _fake_test_slot(slot_id: str, **_kwargs: Any):
        from app.models.settings import TestAIProviderResponse

        return TestAIProviderResponse(
            ok=True,
            slot_id=slot_id,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            latency_ms=12,
            message="OK",
        )

    monkeypatch.setattr(llm_router, "test_slot", _fake_test_slot)

    app = create_app(config, media_search_service=media_search, llm_router=llm_router)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        health_data = h.json()
        assert health_data["status"] == "ok"
        assert health_data["version"] == FOXET_VERSION
        assert health_data["schema_version"] == TIMELINE_SCHEMA_VERSION
        assert isinstance(health_data["ffmpeg_available"], bool)

        static_resp = client.get("/api/providers/health")
        assert static_resp.status_code == 200
        static_json = static_resp.json()
        assert static_json["live"] is False
        by_id = {p["id"]: p for p in static_json["providers"]}
        assert set(by_id.keys()) == {
            "gemini",
            "pixabay",
            "coverr",
            "pexels",
            "unsplash",
            "wikipedia",
        }
        assert by_id["wikipedia"]["status"] == "green"
        assert by_id["gemini"]["configured"] is True
        assert by_id["pexels"]["status"] == "not_configured"
        assert by_id["unsplash"]["status"] == "not_configured"

        live_resp = client.get("/api/providers/health?live=true")
        assert live_resp.status_code == 200
        live_json = live_resp.json()
        assert live_json["live"] is True
        live_by_id = {p["id"]: p for p in live_json["providers"]}
        assert live_by_id["gemini"]["status"] == "green"
        assert live_by_id["pixabay"]["status"] == "green"
        assert live_by_id["coverr"]["status"] == "red"
        assert live_by_id["pexels"]["status"] == "not_configured"
        assert live_by_id["unsplash"]["status"] == "not_configured"
        assert live_by_id["wikipedia"]["status"] == "green"

        raw_body = live_resp.text
        assert "gem-health-secret-999" not in raw_body
        assert "pix-health-secret-888" not in raw_body
        assert "cov-health-secret-777" not in raw_body

    asyncio.run(mock_http.aclose())


def test_custom_scene_search_returns_candidates_without_mutating_timeline(tmp_path: Path) -> None:
    config, store, _ = _save_project(tmp_path, "proj_custom_search", with_clip=False)
    SettingsStore(config).update(SettingsUpdateRequest(pixabay_api_key="pix-custom-search-key"))

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "pixabay.com/api/videos/" in url:
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 7711,
                            "tags": "apollo rocket space night launch",
                            "duration": 12,
                            "pageURL": "https://pixabay.com/videos/id-7711/",
                            "user": "SpaceStudio",
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/apollo_7711.mp4",
                                    "width": 1920,
                                    "height": 1080,
                                    "thumbnail": "https://cdn.pixabay.com/apollo_7711.jpg",
                                }
                            },
                        }
                    ]
                },
            )
        if "en.wikipedia.org" in url:
            return httpx.Response(200, json={"query": {"search": []}})
        return httpx.Response(200, json={"results": [], "query": {"search": []}, "collection": {"items": []}})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
    media_search = MediaSearchService(http_client=mock_http, cache_dir=config.pixabay_cache_dir)

    before_timeline_bytes = store.timeline_path("proj_custom_search").read_bytes()
    app = create_app(config, media_search_service=media_search)
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        bad = client.post("/api/projects/proj_custom_search/scenes/scene_001/search", json={"query": "   "})
        assert bad.status_code in (400, 422)

        resp = client.post(
            "/api/projects/proj_custom_search/scenes/scene_001/search",
            json={"query": "Apollo rocket launch"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["project_id"] == "proj_custom_search"
        assert body["scene_id"] == "scene_001"
        assert body["query"] == "Apollo rocket launch"
        assert len(body["candidates"]) >= 1
        assert body["candidates"][0]["id"] == "pixabay:7711"
        assert "pixabay" in body["providers_queried"]

    after_timeline_bytes = store.timeline_path("proj_custom_search").read_bytes()
    assert after_timeline_bytes == before_timeline_bytes
    asyncio.run(mock_http.aclose())


def test_upload_local_clip_image_video_validation_serving_and_export(tmp_path: Path) -> None:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries()
    if not ffmpeg_bin:
        pytest.skip("FFmpeg binary is required for video upload & export verification")

    config, store, _ = _save_project(tmp_path, "proj_upload", with_clip=False)
    app = create_app(config)

    # Generate valid PNG image bytes
    img_buf = io.BytesIO()
    Image.new("RGB", (320, 180), color=(30, 120, 210)).save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    # Generate valid short MP4 clip using FFmpeg
    src_mp4 = tmp_path / "valid_sample.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x180:r=30:d=1.6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
        **build_subprocess_kwargs(),
    )
    assert proc.returncode == 0
    mp4_bytes = src_mp4.read_bytes()

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        # Reject unsupported extension & corrupted images/videos
        bad_ext = client.post(
            "/api/projects/proj_upload/scenes/scene_001/upload-clip",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        bad_png = client.post(
            "/api/projects/proj_upload/scenes/scene_001/upload-clip",
            files={"file": ("broken.png", b"not-a-png", "image/png")},
        )
        assert bad_png.status_code == 400

        bad_mp4 = client.post(
            "/api/projects/proj_upload/scenes/scene_001/upload-clip",
            files={"file": ("broken.mp4", b"not-an-mp4", "video/mp4")},
        )
        assert bad_mp4.status_code == 400

        # Traversal protection on media route
        trav = client.get("/api/projects/proj_upload/media/..%5Ctimeline.json")
        assert trav.status_code in (400, 404)

        # Upload PNG photo
        img_resp = client.post(
            "/api/projects/proj_upload/scenes/scene_001/upload-clip",
            files={"file": ("photo.png", png_bytes, "image/png")},
        )
        assert img_resp.status_code == 200
        img_data = img_resp.json()
        assert img_data["uploaded_clip"]["provider"] == "local"
        assert img_data["uploaded_clip"]["media_type"] == "image"
        assert img_data["uploaded_clip"]["width"] == 320
        assert img_data["uploaded_clip"]["height"] == 180
        assert img_data["scene"]["needs_review"] is False
        served_img = client.get(img_data["uploaded_clip"]["image_url"])
        assert served_img.status_code == 200
        assert served_img.content == png_bytes

        # Upload MP4 video and verify prior PNG moved to alternates
        vid_resp = client.post(
            "/api/projects/proj_upload/scenes/scene_001/upload-clip",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
        )
        assert vid_resp.status_code == 200
        vid_data = vid_resp.json()
        assert vid_data["uploaded_clip"]["provider"] == "local"
        assert vid_data["uploaded_clip"]["media_type"] == "video"
        assert vid_data["uploaded_clip"]["width"] == 320
        assert vid_data["uploaded_clip"]["height"] == 180
        assert vid_data["uploaded_clip"]["duration_sec"] >= 1.4
        assert any(alt["id"] == img_data["uploaded_clip"]["id"] for alt in vid_data["scene"]["alternates"])
        served_vid = client.get(vid_data["uploaded_clip"]["video_url"])
        assert served_vid.status_code == 200
        assert served_vid.content == mp4_bytes

        # Verify persisted timeline satisfies Pydantic & schema invariants
        loaded_tl = store.load_timeline("proj_upload")
        assert loaded_tl is not None
        assert loaded_tl.scenes[0].selected_clip is not None
        assert loaded_tl.scenes[0].selected_clip.provider == "local"
        assert "local" in loaded_tl.metadata.providers_queried

        # Export project containing locally uploaded MP4 clip
        exp_start = client.post("/api/projects/proj_upload/export", json={"resolution_preset": "360p", "fps": 30})
        assert exp_start.status_code == 202
        export_id = exp_start.json()["export"]["export_id"]

        deadline = time.monotonic() + 30.0
        final_exp = None
        while time.monotonic() < deadline:
            polled = client.get(f"/api/exports/{export_id}").json()
            if polled["status"] in {"completed", "failed", "cancelled"}:
                final_exp = polled
                break
            time.sleep(0.2)

        assert final_exp is not None
        assert final_exp["status"] == "completed", final_exp
        assert final_exp["black_filler_count"] == 0
        out_dir = Path(final_exp["output_dir"])
        assert (out_dir / "clips" / "001.mp4").is_file()
        credits_text = (out_dir / "CREDITS.txt").read_text(encoding="utf-8")
        assert "Local upload" in credits_text


def test_resolve_ffmpeg_binaries_prefers_foxet_bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "bundled_bin"
    fake_bin.mkdir(parents=True)
    fake_ffmpeg = fake_bin / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    fake_ffprobe = fake_bin / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
    fake_ffmpeg.write_text("", encoding="utf-8")
    fake_ffprobe.write_text("", encoding="utf-8")

    monkeypatch.setenv("FOXET_BIN_DIR", str(fake_bin))
    resolved_dir = resolve_bundled_bin_dir()
    assert resolved_dir == fake_bin.resolve()

    ffmpeg_path, ffprobe_path = resolve_ffmpeg_binaries()
    assert ffmpeg_path is not None and Path(ffmpeg_path).resolve().parent == fake_bin.resolve()
    assert ffprobe_path is not None and Path(ffprobe_path).resolve().parent == fake_bin.resolve()
