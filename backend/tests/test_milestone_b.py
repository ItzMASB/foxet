"""Milestone B backend tests: disk usage, rename, permanent deletion, RAM eviction, safety guards, pacing validation, and AI slot test overrides."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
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
from app.services.llm_router import LLMRouter
from app.storage.project_store import (
    ProjectStore,
    ensure_within_data_dir,
    safe_remove_path,
    validate_project_id,
)
from tests.conftest import make_silent_wav_bytes


def _sample_clip(pid: str = "202") -> MediaClip:
    return MediaClip(
        id=f"pixabay:{pid}",
        provider="pixabay",
        provider_id=pid,
        media_type="video",
        title=f"Clip {pid}",
        video_url=f"https://cdn.example.com/{pid}.mp4",
        thumbnail_url=f"https://cdn.example.com/{pid}_thumb.jpg",
        duration_sec=10.0,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.9,
        attribution=SourceAttribution(
            provider="pixabay",
            creator_name=f"Creator {pid}",
            source_url=f"https://example.com/{pid}",
            license="Pixabay License",
        ),
    )


def _seed_project(
    config: AppConfig,
    project_id: str,
    name: str,
    created_at: datetime,
    *,
    with_job: bool = True,
) -> tuple[Path, Path | None]:
    store = ProjectStore(config)
    audio_path = store.save_audio(project_id, ".wav", make_silent_wav_bytes(2.0))
    clip = _sample_clip("202")

    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id=project_id,
            name=name,
            created_at=created_at,
            updated_at=created_at,
            audio=AudioSource(filename="voice.wav", path=audio_path.name, duration_sec=2.0, language="en"),
            full_transcript="Rocket engines ignite cleanly on the pad.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=2.0,
                duration_sec=2.0,
                is_hook=True,
                spoken_line="Rocket engines ignite cleanly on the pad.",
                words=[TimedWord(word="Rocket", start_sec=0.0, end_sec=0.4)],
                visual_query="rocket launch pad",
                visual_query_source="gemini",
                visual_keywords=["rocket", "launch"],
                selected_clip=clip,
                alternates=[],
                match_score=0.9,
                source_attribution=clip.attribution,
                needs_review=False,
            )
        ],
        metadata=TimelineMetadata(
            job_id=f"job_{project_id}",
            whisper_model="base",
            story_engine="gemini",
            gemini_model="gemini-3.5-flash-lite",
            visual_scoring_mode="lite",
            providers_queried=["pixabay"],
        ),
    )
    store.save_timeline(project_id, timeline)

    job_path: Path | None = None
    if with_job:
        job_id = f"job_{project_id}"
        store.save_job(
            JobStatus(
                job_id=job_id,
                project_id=project_id,
                project_name=name,
                status="completed",
                progress_percent=100,
                message="Completed",
                steps=[JobStepProgress(name="assembling", label="Assemble", status="completed")],
                settings=timeline.settings,
                audio_filename="voice.wav",
                created_at=created_at,
                updated_at=created_at,
                completed_at=created_at,
                timeline_ready=True,
                timeline_url=f"/api/projects/{project_id}/timeline",
            )
        )
        job_path = store.job_path(job_id)

    return store.project_dir(project_id), job_path


def _seed_export(
    config: AppConfig,
    project_id: str,
    project_name: str,
    export_id: str,
    created_at: datetime,
    *,
    status: str = "completed",
    with_zip: bool = True,
    external_zip_path: Path | None = None,
) -> tuple[Path, Path | None]:
    store = ProjectStore(config)
    exp_dir = store.export_dir(export_id)
    out_dir = store.export_output_dir(export_id)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    clip_file = out_dir / "clips" / "001.mp4"
    clip_file.write_bytes(b"FAKE_MP4_PAYLOAD_" * 400)

    zip_file: Path | None = None
    if with_zip:
        zip_file = exp_dir / f"{export_id}.zip"
        with zipfile.ZipFile(zip_file, "w") as zf:
            zf.writestr("clips/001.mp4", b"ZIP_BYTES_" * 100)
    elif external_zip_path is not None:
        zip_file = external_zip_path

    store.save_export_status(
        ExportStatus(
            export_id=export_id,
            project_id=project_id,
            project_name=project_name,
            status=status,  # type: ignore[arg-type]
            total_clips=1,
            completed_clips=1 if status == "completed" else 0,
            output_dir=str(out_dir),
            zip_ready=bool(zip_file is not None and status == "completed"),
            zip_path=str(zip_file) if zip_file is not None else None,
            created_at=created_at,
            updated_at=created_at,
        )
    )
    return exp_dir, zip_file


def _dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            total += (Path(root) / fname).stat().st_size
    return total


def test_list_projects_reports_deduplicated_disk_size_export_count_and_zip_metadata(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    created = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    proj_dir, job_file = _seed_project(isolated_config, "proj_disk_1", "Disk Test", created)
    exp1_dir, zip1 = _seed_export(
        isolated_config,
        "proj_disk_1",
        "Disk Test",
        "exp_disk_1",
        created + timedelta(minutes=2),
        with_zip=True,
    )
    exp2_dir, _ = _seed_export(
        isolated_config,
        "proj_disk_1",
        "Disk Test",
        "exp_disk_2",
        created + timedelta(minutes=5),
        with_zip=False,
    )

    assert job_file is not None
    assert zip1 is not None and zip1.is_relative_to(exp1_dir)
    expected_bytes = _dir_bytes(proj_dir) + _dir_bytes(job_file) + _dir_bytes(exp1_dir) + _dir_bytes(exp2_dir)

    resp = api_client.get("/api/projects")
    assert resp.status_code == 200
    items = resp.json()["projects"]
    assert len(items) == 1
    summary = items[0]
    assert summary["id"] == "proj_disk_1"
    assert summary["export_count"] == 2
    assert summary["disk_size_bytes"] == expected_bytes
    assert summary["latest_export_id"] == "exp_disk_2"
    assert summary["latest_export_zip_ready"] is True
    assert summary["latest_zip_export_id"] == "exp_disk_1"


def test_patch_project_renames_atomically_and_validates(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    created = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
    _seed_project(isolated_config, "proj_ren_1", "Original Name", created)

    time.sleep(0.01)
    resp = api_client.patch(
        "/api/projects/proj_ren_1",
        json={"name": "  Renamed Rocket Cut  "},
    )
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["name"] == "Renamed Rocket Cut"
    assert updated["updated_at"] != created.isoformat().replace("+00:00", "Z")

    reloaded = api_client.get("/api/projects/proj_ren_1/timeline").json()
    assert reloaded["project"]["name"] == "Renamed Rocket Cut"
    assert reloaded["project"]["created_at"] == created.isoformat().replace("+00:00", "Z")

    assert api_client.patch("/api/projects/proj_ren_1", json={"name": "   "}).status_code == 422
    assert api_client.patch("/api/projects/missing_id", json={"name": "Ok"}).status_code == 404
    assert api_client.patch("/api/projects/bad!id", json={"name": "Ok"}).status_code == 400


def test_delete_project_removes_all_files_preserves_siblings_and_evicts_ram(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    created = datetime(2026, 12, 12, 14, 0, tzinfo=timezone.utc)
    del_dir, del_job = _seed_project(isolated_config, "proj_del", "To Delete", created)
    del_exp_dir, del_zip = _seed_export(
        isolated_config,
        "proj_del",
        "To Delete",
        "exp_del_1",
        created + timedelta(minutes=1),
        with_zip=True,
    )
    # Also place a separate ZIP outside exp_del_dir but still inside data_dir to confirm cleanup.
    extra_zip = isolated_config.exports_dir / "standalone_del.zip"
    extra_zip.write_bytes(b"EXTRA_ZIP_" * 200)
    store = ProjectStore(isolated_config)
    exp2_dir, _ = _seed_export(
        isolated_config,
        "proj_del",
        "To Delete",
        "exp_del_2",
        created + timedelta(minutes=2),
        with_zip=False,
        external_zip_path=extra_zip,
    )

    keep_dir, keep_job = _seed_project(isolated_config, "proj_keep", "Sibling Safe", created)
    keep_exp_dir, _ = _seed_export(
        isolated_config,
        "proj_keep",
        "Sibling Safe",
        "exp_keep_1",
        created + timedelta(minutes=1),
        with_zip=True,
    )

    assert del_job is not None
    expected_freed = (
        _dir_bytes(del_dir)
        + _dir_bytes(del_job)
        + _dir_bytes(del_exp_dir)
        + _dir_bytes(exp2_dir)
        + _dir_bytes(extra_zip)
    )

    # Plant finished RAM tracking entries inside JobManager and ExportManager.
    job_mgr = api_client.app.state.job_manager  # type: ignore[attr-defined]
    exp_mgr = api_client.app.state.export_manager  # type: ignore[attr-defined]
    job_mgr._job_projects["job_proj_del"] = "proj_del"
    job_mgr._job_projects["job_proj_keep"] = "proj_keep"
    exp_mgr._export_projects["exp_del_1"] = "proj_del"
    exp_mgr._export_projects["exp_keep_1"] = "proj_keep"
    exp_mgr._active_by_project["proj_del"] = "exp_del_1"

    resp = api_client.delete("/api/projects/proj_del")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "deleted": True,
        "project_id": "proj_del",
        "freed_bytes": expected_freed,
        "deleted_export_count": 2,
    }

    assert not del_dir.exists()
    assert not del_job.exists()
    assert not del_exp_dir.exists()
    assert not exp2_dir.exists()
    assert not extra_zip.exists()

    # Sibling project remains untouched.
    assert keep_dir.exists()
    assert keep_job is not None and keep_job.exists()
    assert keep_exp_dir.exists()

    # Finished RAM records for deleted project are evicted while sibling stays tracked.
    assert "job_proj_del" not in job_mgr._job_projects
    assert job_mgr._job_projects.get("job_proj_keep") == "proj_keep"
    assert "exp_del_1" not in exp_mgr._export_projects
    assert exp_mgr._export_projects.get("exp_keep_1") == "proj_keep"
    assert "proj_del" not in exp_mgr._active_by_project

    assert api_client.delete("/api/projects/proj_del").status_code == 404


def test_delete_project_returns_409_when_job_or_export_is_active(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    created = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    proj_dir, _ = _seed_project(isolated_config, "proj_busy", "Busy Project", created, with_job=False)
    store = ProjectStore(isolated_config)

    # 1) Active running generation job blocks deletion with 409.
    store.save_job(
        JobStatus(
            job_id="job_busy_active",
            project_id="proj_busy",
            project_name="Busy Project",
            status="running",
            progress_percent=40,
            message="Running",
            steps=[JobStepProgress(name="searching", label="Search", status="in_progress")],
            settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            audio_filename="voice.wav",
            created_at=created,
            updated_at=created,
        )
    )
    resp_job = api_client.delete("/api/projects/proj_busy")
    assert resp_job.status_code == 409
    assert proj_dir.exists()

    # Mark job completed, then create an active queued export -> still blocks with 409.
    store.save_job(
        JobStatus(
            job_id="job_busy_active",
            project_id="proj_busy",
            project_name="Busy Project",
            status="completed",
            progress_percent=100,
            message="Done",
            steps=[JobStepProgress(name="assembling", label="Assemble", status="completed")],
            settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            audio_filename="voice.wav",
            created_at=created,
            updated_at=created,
        )
    )
    exp_dir, _ = _seed_export(
        isolated_config,
        "proj_busy",
        "Busy Project",
        "exp_busy_active",
        created,
        status="queued",
        with_zip=False,
    )
    resp_exp = api_client.delete("/api/projects/proj_busy")
    assert resp_exp.status_code == 409
    assert proj_dir.exists()
    assert exp_dir.exists()


def test_path_safety_guards_and_windows_readonly_removal(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    # validate_project_id & ensure_within_data_dir guards
    for bad in ("", ".", "..", "../escape", "a/b", "a\\b", "bad!id"):
        with pytest.raises(ValueError):
            validate_project_id(bad)

    outside = tmp_path.parent / f"foxet_outside_secret_{os.getpid()}.txt"
    outside.write_text("do not delete", encoding="utf-8")
    try:
        with pytest.raises(ValueError):
            ensure_within_data_dir(outside, isolated_config.data_dir)
        with pytest.raises(ValueError):
            ensure_within_data_dir(
                isolated_config.projects_dir,
                isolated_config.data_dir,
                forbidden_roots=(isolated_config.projects_dir,),
            )

        # Read-only nested directory removal (mirrors Windows read-only attribute clearing)
        ro_dir = isolated_config.projects_dir / "ro_proj"
        nested = ro_dir / "sub"
        nested.mkdir(parents=True, exist_ok=True)
        ro_file = nested / "locked.txt"
        ro_file.write_text("readonly content", encoding="utf-8")
        os.chmod(ro_file, stat.S_IREAD)
        os.chmod(nested, stat.S_IREAD | stat.S_IXUSR)

        try:
            removed_bytes = safe_remove_path(
                ro_dir,
                data_dir=isolated_config.data_dir,
                forbidden_roots=(isolated_config.projects_dir,),
            )
            assert removed_bytes == len("readonly content")
            assert not ro_dir.exists()
        finally:
            if ro_file.exists():
                os.chmod(ro_file, stat.S_IWRITE | stat.S_IREAD)
            if nested.exists():
                os.chmod(nested, stat.S_IRWXU)

        # Tampered zip_path escaping data_dir aborts DELETE before deleting ANY project file.
        created = datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)
        proj_dir, _ = _seed_project(isolated_config, "proj_tamper", "Tamper Safe", created)
        _seed_export(
            isolated_config,
            "proj_tamper",
            "Tamper Safe",
            "exp_tamper",
            created,
            status="completed",
            with_zip=False,
            external_zip_path=outside,
        )

        app = create_app(isolated_config)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            resp = client.delete("/api/projects/proj_tamper")
            assert resp.status_code == 400
        assert outside.exists()
        assert proj_dir.exists()
    finally:
        outside.unlink(missing_ok=True)


def test_put_settings_validates_pacing_sections_order_and_positive(api_client: TestClient) -> None:
    bad_zero = api_client.put(
        "/api/settings",
        json={"pacing_sections": {"best_until_min": 0, "better_until_min": 5, "good_until_min": 10}},
    )
    assert bad_zero.status_code == 422

    bad_order_1 = api_client.put(
        "/api/settings",
        json={"pacing_sections": {"best_until_min": 6, "better_until_min": 5, "good_until_min": 10}},
    )
    assert bad_order_1.status_code == 422

    bad_order_2 = api_client.put(
        "/api/settings",
        json={"pacing_sections": {"best_until_min": 2, "better_until_min": 8, "good_until_min": 7}},
    )
    assert bad_order_2.status_code == 422

    ok_res = api_client.put(
        "/api/settings",
        json={"pacing_sections": {"best_until_min": 1.5, "better_until_min": 4.0, "good_until_min": 8.5}},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["pacing_sections"] == {
        "best_until_min": 1.5,
        "better_until_min": 4.0,
        "good_until_min": 8.5,
    }


def test_test_ai_slot_cleared_model_overrides_saved_model_without_leaking_key(
    isolated_config: AppConfig,
) -> None:
    secret_key = "or_super_secret_test_key_5566"
    seen_models: list[str] = []
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        payload: dict[str, Any] = json.loads(request.content.decode("utf-8"))
        seen_models.append(str(payload.get("model", "")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}]},
        )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Inject mock httpx client into LLMRouter after lifespan startup.
        client.app.state.llm_router = LLMRouter(  # type: ignore[attr-defined]
            isolated_config,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

        # Save an explicit custom model and key on OpenRouter slot.
        put_resp = client.put(
            "/api/settings",
            json={
                "ai_providers": [
                    {
                        "id": "openrouter",
                        "api_key": secret_key,
                        "model": "custom/saved-model",
                    }
                ]
            },
        )
        assert put_resp.status_code == 200

        # 1) Test omitting body -> uses saved key and saved custom model.
        res1 = client.post("/api/settings/test-ai/openrouter")
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["ok"] is True
        assert body1["model"] == "custom/saved-model"
        assert secret_key not in json.dumps(body1)

        # 2) Test explicitly clearing model (model: null) -> falls back to auto-pick default, NOT saved custom model.
        res2 = client.post(
            "/api/settings/test-ai/openrouter",
            json={"model": None},
        )
        assert res2.status_code == 200
        body2 = res2.json()
        assert body2["ok"] is True
        assert body2["model"] == "openrouter/free"
        assert secret_key not in json.dumps(body2)

    assert seen_models == ["custom/saved-model", "openrouter/free"]
    assert all(secret_key in auth for auth in seen_auth)
