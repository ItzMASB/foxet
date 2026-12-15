"""Phase 3 backend tests: timeline editing, recent projects, sanitized diagnostics, ZIP download, and SPA hosting."""

from __future__ import annotations

import io
import json
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.main import create_app
from app.models.exports import ExportStatus
from app.models.jobs import JobStatus, JobStepProgress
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
from app.storage.project_store import ProjectStore
from tests.conftest import make_silent_wav_bytes


def _clip(provider: str, pid: str, score: float, media_type: str = "video") -> MediaClip:
    is_img = media_type == "image"
    return MediaClip(
        id=f"{provider}:{pid}",
        provider=provider,  # type: ignore[arg-type]
        provider_id=pid,
        media_type=media_type,  # type: ignore[arg-type]
        title=f"Clip {pid}",
        video_url=None if is_img else f"https://cdn.example.com/{pid}.mp4",
        image_url=f"https://cdn.example.com/{pid}.jpg" if is_img else None,
        thumbnail_url=f"https://cdn.example.com/{pid}_thumb.jpg",
        duration_sec=None if is_img else 10.0,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=score,
        attribution=SourceAttribution(
            provider=provider,  # type: ignore[arg-type]
            creator_name=f"Creator {pid}",
            source_url=f"https://example.com/{pid}",
            license="Pexels License" if provider == "pexels" else "CC-BY 4.0",
        ),
    )


def _seed_timeline(
    config: AppConfig,
    project_id: str,
    name: str,
    created_at: datetime,
    *,
    needs_review: bool = True,
) -> Timeline:
    store = ProjectStore(config)
    store.save_audio(project_id, ".wav", make_silent_wav_bytes(2.0))
    c1 = _clip("pexels", "101", 0.72, "video")
    c2 = _clip("pixabay", "202", 0.88, "video")
    c3 = _clip("wikimedia", "303", 0.91, "image")

    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id=project_id,
            name=name,
            created_at=created_at,
            updated_at=created_at,
            audio=AudioSource(filename="voice.wav", path="source.wav", duration_sec=3.0, language="en"),
            full_transcript="First clip spoken line. Second landmark photo.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=1.5,
                duration_sec=1.5,
                is_hook=True,
                spoken_line="First clip spoken line.",
                words=[TimedWord(word="First", start_sec=0.0, end_sec=0.5)],
                visual_query="first clip query",
                visual_query_source="gemini",
                visual_keywords=["first", "clip"],
                selected_clip=c1,
                alternates=[c2],
                match_score=c1.match_score,
                source_attribution=c1.attribution,
                needs_review=needs_review,
            ),
            Scene(
                id="scene_002",
                index=1,
                start_sec=1.5,
                end_sec=3.0,
                duration_sec=1.5,
                is_hook=True,
                spoken_line="Second landmark photo.",
                words=[TimedWord(word="Second", start_sec=1.5, end_sec=2.0)],
                visual_query="landmark photo",
                visual_query_source="fallback",
                visual_keywords=["landmark", "photo"],
                prefers_real_photo=True,
                entity_focus="Apollo",
                selected_clip=c3,
                alternates=[],
                match_score=c3.match_score,
                source_attribution=c3.attribution,
                needs_review=False,
            ),
        ],
        metadata=TimelineMetadata(
            job_id=f"job_{project_id}",
            whisper_model="base",
            story_engine="gemini",
            gemini_model="gemini-3.5-flash-lite",
            visual_scoring_mode="lite",
            providers_queried=["pexels", "pixabay", "wikimedia"],
        ),
    )
    store.save_timeline(project_id, timeline)
    return timeline


def test_put_timeline_swaps_alternate_adjusts_trim_clears_review_and_validates(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    created = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    timeline = _seed_timeline(isolated_config, "proj_edit_1", "Editable Project", created)

    payload = timeline.model_dump(mode="json")
    scene0 = payload["scenes"][0]
    old_selected = scene0["selected_clip"]
    new_selected = scene0["alternates"][0]
    new_selected["trim_start_sec"] = 1.25
    scene0["selected_clip"] = new_selected
    scene0["alternates"] = [old_selected]
    scene0["match_score"] = new_selected["match_score"]
    scene0["source_attribution"] = new_selected["attribution"]
    scene0["needs_review"] = False

    resp = api_client.put("/api/projects/proj_edit_1/timeline", json=payload)
    assert resp.status_code == 200
    saved = resp.json()
    assert saved["scenes"][0]["selected_clip"]["id"] == "pixabay:202"
    assert saved["scenes"][0]["selected_clip"]["trim_start_sec"] == 1.25
    assert saved["scenes"][0]["alternates"][0]["id"] == "pexels:101"
    assert saved["scenes"][0]["needs_review"] is False
    assert saved["project"]["created_at"] == timeline.model_dump(mode="json")["project"]["created_at"]
    assert saved["project"]["updated_at"] != timeline.model_dump(mode="json")["project"]["updated_at"]

    # Reload via GET confirms atomic persistence.
    fetched = api_client.get("/api/projects/proj_edit_1/timeline")
    assert fetched.status_code == 200
    assert fetched.json()["scenes"][0]["selected_clip"]["id"] == "pixabay:202"

    # Reject mismatched project_id (400), unknown project (404), and invariant violations (422).
    bad_id = dict(payload)
    bad_id["project"] = dict(payload["project"], id="other_proj")
    assert api_client.put("/api/projects/proj_edit_1/timeline", json=bad_id).status_code == 400
    assert api_client.put("/api/projects/proj_missing/timeline", json=payload).status_code == 404

    invalid_trim = json.loads(json.dumps(payload))
    invalid_trim["scenes"][0]["selected_clip"]["trim_start_sec"] = 999.0
    assert api_client.put("/api/projects/proj_edit_1/timeline", json=invalid_trim).status_code == 422


def test_list_recent_projects_sorted_newest_first_with_latest_export(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    t_old = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 14, 15, 30, tzinfo=timezone.utc)
    _seed_timeline(isolated_config, "proj_old", "Older Video", t_old, needs_review=True)
    _seed_timeline(isolated_config, "proj_new", "Newer Video", t_new, needs_review=False)

    store = ProjectStore(isolated_config)
    store.save_export_status(
        ExportStatus(
            export_id="exp_old_1",
            project_id="proj_new",
            project_name="Newer Video",
            status="failed",
            total_clips=2,
            output_dir=str(isolated_config.exports_dir / "exp_old_1" / "output"),
            created_at=t_new + timedelta(minutes=1),
            updated_at=t_new + timedelta(minutes=1),
        )
    )
    store.save_export_status(
        ExportStatus(
            export_id="exp_new_2",
            project_id="proj_new",
            project_name="Newer Video",
            status="completed",
            total_clips=2,
            completed_clips=2,
            output_dir=str(isolated_config.exports_dir / "exp_new_2" / "output"),
            created_at=t_new + timedelta(minutes=5),
            updated_at=t_new + timedelta(minutes=5),
        )
    )

    resp = api_client.get("/api/projects")
    assert resp.status_code == 200
    projects = resp.json()["projects"]
    assert [p["id"] for p in projects] == ["proj_new", "proj_old"]
    assert projects[0]["scene_count"] == 2
    assert projects[0]["real_photo_count"] == 1
    assert projects[0]["needs_review_count"] == 0
    assert projects[0]["latest_export_id"] == "exp_new_2"
    assert projects[0]["latest_export_status"] == "completed"
    assert projects[1]["needs_review_count"] == 1
    assert projects[1]["latest_export_status"] is None


def test_diagnostics_never_leaks_saved_api_keys(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    raw_pexels = "PX_SUPER_SECRET_KEY_991122"
    raw_pixabay = "PB_SUPER_SECRET_KEY_334455"
    raw_gemini = "AIzaSy_SUPER_SECRET_GEMINI_778899"

    put_res = api_client.put(
        "/api/settings",
        json={
            "pexels_api_key": raw_pexels,
            "pixabay_api_key": raw_pixabay,
            "gemini_api_key": raw_gemini,
        },
    )
    assert put_res.status_code == 200

    # Plant a job warning/error that accidentally embeds a URL query secret and raw secret.
    now = datetime.now(timezone.utc)
    store = ProjectStore(isolated_config)
    store.save_job(
        JobStatus(
            job_id="job_leak_check",
            project_id="proj_leak",
            project_name="Leak Test",
            status="failed",
            progress_percent=50,
            message="Failed",
            steps=[
                JobStepProgress(
                    name="transcribing",
                    label="Transcribe",
                    status="completed",
                )
            ],
            settings=GenerationSettings(),
            audio_filename="a.wav",
            created_at=now,
            updated_at=now,
            error=f"Authorization: {raw_gemini}",
            warnings=[
                f"GET https://pixabay.com/api/videos/?key={raw_pixabay}&q=city failed; pexels={raw_pexels}"
            ],
        )
    )

    json_resp = api_client.get("/api/system/diagnostics")
    assert json_resp.status_code == 200
    json_body = json_resp.text
    parsed = json_resp.json()
    assert parsed["settings_summary"]["pexels_configured"] is True
    assert parsed["settings_summary"]["pixabay_configured"] is True
    assert parsed["settings_summary"]["gemini_configured"] is True
    assert raw_pexels not in json_body
    assert raw_pixabay not in json_body
    assert raw_gemini not in json_body
    # Also ensure masked tails are not present in diagnostics.
    assert "991122" not in json_body
    assert "334455" not in json_body
    assert "778899" not in json_body

    text_resp = api_client.get("/api/system/diagnostics?format=text")
    assert text_resp.status_code == 200
    assert text_resp.headers["content-type"].startswith("text/plain")
    assert raw_pexels not in text_resp.text
    assert raw_pixabay not in text_resp.text
    assert raw_gemini not in text_resp.text
    assert "[REDACTED]" in text_resp.text


def test_get_export_zip_streams_archive_after_build(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    store = ProjectStore(isolated_config)
    out_dir = store.export_output_dir("exp_zip_1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "001.mp4").write_bytes(b"mp4bytes")
    (out_dir / "CREDITS.txt").write_text("Credits here\n", encoding="utf-8")

    now = datetime.now(timezone.utc)
    store.save_export_status(
        ExportStatus(
            export_id="exp_zip_1",
            project_id="proj_z",
            project_name="Zip Demo",
            status="completed",
            total_clips=1,
            completed_clips=1,
            progress_percent=100,
            output_dir=str(out_dir),
            artifacts=["001.mp4", "CREDITS.txt"],
            created_at=now,
            updated_at=now,
            completed_at=now,
        )
    )

    # GET before POST build returns 404.
    before = api_client.get("/api/exports/exp_zip_1/zip")
    assert before.status_code == 404

    built = api_client.post("/api/exports/exp_zip_1/zip")
    assert built.status_code == 200
    assert built.json()["zip_ready"] is True

    stream = api_client.get("/api/exports/exp_zip_1/zip")
    assert stream.status_code == 200
    assert stream.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(stream.content), "r") as zf:
        assert set(zf.namelist()) == {"001.mp4", "CREDITS.txt"}


def test_single_server_spa_hosting_and_api_404_isolation(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Foxet SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "bundle.js").write_text("console.log('foxet');", encoding="utf-8")

    app = create_app(isolated_config, frontend_dist_dir=dist_dir)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "Foxet SPA" in root.text

        asset = client.get("/assets/bundle.js")
        assert asset.status_code == 200
        assert "foxet" in asset.text

        spa_route = client.get("/editor/proj_123")
        assert spa_route.status_code == 200
        assert "Foxet SPA" in spa_route.text

        # Unknown /api route still returns 404 JSON rather than index.html.
        api_missing = client.get("/api/does/not/exist")
        assert api_missing.status_code == 404
        assert api_missing.json()["detail"] == "Not Found"

        # Path traversal cannot escape dist_dir.
        traversal = client.get("/../../etc/passwd")
        assert traversal.status_code == 200
        assert "Foxet SPA" in traversal.text
