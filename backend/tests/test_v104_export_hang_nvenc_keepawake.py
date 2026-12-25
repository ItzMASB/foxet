"""v1.0.4 regression suite: deadlock-free worker shedding, two-tier NVENC fallback, hard per-clip FFmpeg timeouts, diagnostics stderr surfacing, and Windows keep-awake."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from app.models.exports import (
    EncoderBenchmarkResult,
    ExportRequest,
    ExportStatus,
    FFmpegHealthReport,
)
from app.models.timeline import (
    AudioSource,
    GenerationSettings,
    MediaClip,
    ProjectInfo,
    Scene,
    SourceAttribution,
    Timeline,
    TimelineMetadata,
)
from app.services.export_engine import ExportManager
from app.services.ffmpeg_probe import (
    EncoderSession,
    benchmark_h264_encoders,
    encoder_quality_args,
)
from app.services.keep_awake import (
    ES_CONTINUOUS,
    ES_SYSTEM_REQUIRED,
    WindowsKeepAwakeGuard,
    keep_system_awake,
)
from app.services.media_cutter import (
    ClipRenderOutcome,
    FFmpegTimeoutError,
    _build_black_filler_command,
    _build_image_command,
    _build_video_command,
    _run_tracked_subprocess,
    compute_clip_timeout_sec,
    render_scene_clip,
)
from app.storage.project_store import ProjectStore


def _make_clip(
    idx: int,
    *,
    media_type: str = "video",
    video_url: str | None = None,
    image_url: str | None = None,
    thumbnail_url: str | None = None,
) -> MediaClip:
    return MediaClip(
        id=f"coverr:{idx + 1}",
        provider="coverr",
        provider_id=str(idx + 1),
        media_type=media_type,  # type: ignore[arg-type]
        title=f"Scene {idx + 1}",
        video_url=video_url,
        image_url=image_url,
        thumbnail_url=thumbnail_url,
        duration_sec=8.0 if media_type == "video" else None,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.9,
        attribution=SourceAttribution(
            provider="coverr",
            creator_name="Creator",
            source_url=f"https://coverr.co/{idx + 1}",
            license="Coverr License",
        ),
    )


def _make_scene(idx: int, clip: MediaClip) -> Scene:
    return Scene(
        id=f"scene_{idx + 1:03d}",
        index=idx,
        start_sec=round(idx * 2.0, 3),
        end_sec=round((idx + 1) * 2.0, 3),
        duration_sec=2.0,
        is_hook=idx == 0,
        spoken_line=f"Narration line {idx + 1}.",
        visual_query="city skyline night",
        visual_query_source="gemini",
        selected_clip=clip,
        alternates=[],
        match_score=clip.match_score,
        source_attribution=clip.attribution,
        needs_review=False,
    )


def _make_timeline(project_id: str, scene_count: int = 8) -> Timeline:
    now = datetime.now(timezone.utc)
    scenes = [
        _make_scene(i, _make_clip(i, video_url=f"https://cdn.coverr.co/{i + 1}.mp4"))
        for i in range(scene_count)
    ]
    return Timeline(
        schema_version="1.2.0",
        project=ProjectInfo(
            id=project_id,
            name="Long Export " + ("VeryLongName" * 8),
            created_at=now,
            updated_at=now,
            audio=AudioSource(
                filename="narration_" + ("a" * 90) + ".wav",
                path="source.wav",
                duration_sec=round(scene_count * 2.0, 3),
            ),
            full_transcript=" ".join(s.spoken_line for s in scenes),
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
        scenes=scenes,
        metadata=TimelineMetadata(
            job_id="job_v104",
            whisper_model="base",
            story_engine="gemini",
            story_theme="city skyline",
        ),
    )


@pytest.mark.asyncio
async def test_mid_export_nvenc_to_libx264_worker_shedding_completes_all_clips_no_deadlock(
    isolated_config: AppConfig,
) -> None:
    store = ProjectStore(isolated_config)
    project_id = "proj_shed_no_deadlock"
    timeline = _make_timeline(project_id, scene_count=8)
    store.save_timeline(project_id, timeline)
    store.save_audio(project_id, ".wav", b"RIFF\x24\x00\x00\x00WAVE")

    fake_health = FFmpegHealthReport(
        available=True,
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
        version="ffmpeg 7.1",
        safe_single_thread=False,
        available_h264_encoders=["h264_nvenc", "libx264"],
        diagnostics="ok",
        checked_at=datetime.now(timezone.utc),
    )
    fake_bench = EncoderBenchmarkResult(
        cache_key="v4|test",
        ffmpeg_version="ffmpeg 7.1",
        cpu="test:8cores",
        safe_single_thread=False,
        from_cache=False,
        benchmarked_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(days=7),
        rankings=[],
        ranked_encoders=["h264_nvenc", "libx264"],
    )
    manager = ExportManager(
        config=isolated_config,
        project_store=store,
        probe_fn=lambda: fake_health,
        benchmark_fn=lambda _cfg, _h: fake_bench,
    )

    active = 0
    peak_before_drop = 0
    peak_after_drop = 0
    dropped_seen = False

    async def fake_render_clip(
        *,
        scene: Scene,
        output_path: Path,
        encoder_session: EncoderSession,
        **_kw: Any,
    ) -> ClipRenderOutcome:
        nonlocal active, peak_before_drop, peak_after_drop, dropped_seen
        active += 1
        if dropped_seen:
            peak_after_drop = max(peak_after_drop, active)
        else:
            peak_before_drop = max(peak_before_drop, active)

        await asyncio.sleep(0.03)
        chosen = encoder_session.candidates_for_clip()[0]
        if scene.index in (0, 1) and chosen == "h264_nvenc":
            encoder_session.record_failure("h264_nvenc", reason="NVENC session limit reached")
            if "h264_nvenc" in encoder_session.dropped:
                dropped_seen = True
            chosen = encoder_session.candidates_for_clip()[0]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        active -= 1
        return ClipRenderOutcome(
            scene_id=scene.id,
            output_path=output_path,
            used_black_filler=False,
            real_clip_rendered=True,
            encoder_used=chosen,
            warnings=[],
            used_clip=scene.selected_clip,
            downloaded_path=None,
        )

    with patch("app.services.export_engine.render_scene_clip", side_effect=fake_render_clip):
        started = manager.start_export(project_id, ExportRequest(resolution_preset="1080p", fps=30))
        task = manager._tasks[started.export_id]
        await asyncio.wait_for(task, timeout=10.0)

    final_status = manager.get_export(started.export_id)
    assert final_status is not None
    assert final_status.status == "completed"
    assert final_status.completed_clips == 8
    assert final_status.total_clips == 8
    assert final_status.progress_percent == 100
    assert final_status.active_encoder == "libx264"
    assert final_status.dropped_encoders == ["h264_nvenc"]
    assert any("NVENC session limit reached" in r for r in final_status.encoder_fallback_reasons)
    assert peak_before_drop == 2
    assert peak_after_drop == 1

    clip_names = sorted(p.name for p in (Path(final_status.output_dir) / "clips").glob("*.mp4"))
    assert clip_names == [f"{i:03d}.mp4" for i in range(1, 9)]

    # Verify overly long narration audio name was safely shortened to avoid Windows MAX_PATH bloat.
    audio_files = list((Path(final_status.output_dir) / "audio").iterdir())
    assert len(audio_files) == 1
    assert len(audio_files[0].name) <= 64
    assert audio_files[0].suffix == ".wav"


@pytest.mark.asyncio
async def test_two_tier_nvenc_fallback_benchmark_and_per_clip_without_dropping_to_libx264(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    health = FFmpegHealthReport(
        available=True,
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
        version="ffmpeg 7.1",
        safe_single_thread=False,
        available_h264_encoders=["h264_nvenc", "libx264"],
        diagnostics="ok",
        checked_at=datetime.now(timezone.utc),
    )

    bench_cmds: list[list[str]] = []

    def fake_bench_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        bench_cmds.append(list(cmd))
        assert "-nostdin" in cmd
        if "h264_nvenc" in cmd and "-tune" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                returncode=1,
                stdout="",
                stderr="h264_nvenc: B-frames not supported on this GPU config",
            )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    result = benchmark_h264_encoders(
        isolated_config,
        health,
        force=True,
        run_fn=fake_bench_runner,
    )
    assert result.cache_key.startswith("v4|")
    assert result.ranked_encoders[0] == "h264_nvenc"
    assert result.nvenc_profile == "minimal"
    assert "B-frames not supported" in result.encoder_errors["h264_nvenc_turing_hq"]
    assert encoder_quality_args("h264_nvenc", minimal=True) == [
        "-preset",
        "p4",
        "-cq",
        "21",
        "-pix_fmt",
        "yuv420p",
    ]

    # Verify -nostdin on all 3 builders and -hwaccel cuda NEVER present on images or black filler.
    src_video = tmp_path / "src.mp4"
    src_video.write_bytes(b"video_bytes")
    vid_clip = _make_clip(0, media_type="video", video_url=src_video.as_uri())
    vid_cmd = _build_video_command(
        ffmpeg_bin="ffmpeg",
        input_path=src_video,
        output_path=tmp_path / "v.mp4",
        clip=vid_clip,
        scene_duration_sec=2.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
        use_cuda_hwaccel=True,
        minimal_nvenc=True,
    )
    img_cmd = _build_image_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.png",
        output_path=tmp_path / "i.mp4",
        scene_duration_sec=2.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
        minimal_nvenc=False,
    )
    filler_cmd = _build_black_filler_command(
        ffmpeg_bin="ffmpeg",
        output_path=tmp_path / "b.mp4",
        scene_duration_sec=2.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
        minimal_nvenc=False,
    )
    for cmd in (vid_cmd, img_cmd, filler_cmd):
        assert "-nostdin" in cmd
    assert "-hwaccel" in vid_cmd
    assert "-hwaccel" not in img_cmd
    assert "-hwaccel" not in filler_cmd
    assert "-tune" not in vid_cmd and "-spatial-aq" not in vid_cmd

    # Per-clip fallback: video fails hwaccel+turing, fails cpu+turing, succeeds on cpu+minimal NVENC with 0 strikes!
    enc_session = EncoderSession(["h264_nvenc", "libx264"])
    seen_cmds: list[list[str]] = []

    async def fake_subproc(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        seen_cmds.append(list(cmd))
        if "-tune" in cmd:
            return (1, "", "spatial-aq unsupported")
        return (0, "", "")

    async def fake_validate(*_args: Any, **_kw: Any) -> None:
        return None

    with (
        patch("app.services.media_cutter._run_tracked_subprocess", side_effect=fake_subproc),
        patch("app.services.media_cutter.validate_output_clip", side_effect=fake_validate),
    ):
        outcome = await render_scene_clip(
            scene=_make_scene(0, vid_clip),
            output_path=tmp_path / "out.mp4",
            work_dir=tmp_path / "work",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            video_format="16:9",
            resolution_preset="1080p",
            fps=30,
            safe_single_thread=False,
            encoder_session=enc_session,
        )

    assert outcome.real_clip_rendered is True
    assert outcome.encoder_used == "h264_nvenc"
    assert enc_session.uses_nvenc_minimal() is True
    assert enc_session.failures.get("h264_nvenc", 0) == 0
    assert enc_session.dropped == []
    assert len(seen_cmds) == 3
    assert "-hwaccel" in seen_cmds[0] and "-tune" in seen_cmds[0]
    assert "-hwaccel" not in seen_cmds[1] and "-tune" in seen_cmds[1]
    assert "-hwaccel" not in seen_cmds[2] and "-tune" not in seen_cmds[2]
    assert any("spatial-aq unsupported" in r for r in enc_session.snapshot_fallback_reasons())


@pytest.mark.asyncio
async def test_hung_ffmpeg_hits_per_clip_timeout_kills_process_and_recovers(tmp_path: Path) -> None:
    assert compute_clip_timeout_sec(2.0) == 90.0
    assert compute_clip_timeout_sec(15.0) == 120.0
    assert compute_clip_timeout_sec(40.0) == 180.0
    assert compute_clip_timeout_sec(2.0, override_sec=0.4) == 0.4

    # Real hanging child process test: kills cleanly, removes from tracked set, and returns promptly.
    active_procs: set[Any] = set()
    captured_procs: list[Any] = []

    def register(proc: Any) -> None:
        if proc is None:
            active_procs.clear()
        else:
            active_procs.add(proc)
            captured_procs.append(proc)

    t0 = time.monotonic()
    with pytest.raises(FFmpegTimeoutError):
        await _run_tracked_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            low_priority=False,
            register_process=register,
            timeout_sec=0.35,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    assert len(active_procs) == 0
    assert len(captured_procs) == 1
    assert captured_procs[0].returncode is not None

    # render_scene_clip recovers cleanly when -hwaccel cuda hangs and times out (retries software decode).
    src_video = tmp_path / "hang.mp4"
    src_video.write_bytes(b"fake")
    vid_clip = _make_clip(0, media_type="video", video_url=src_video.as_uri())
    enc_session = EncoderSession(["h264_nvenc", "libx264"])
    seen_hwaccel: list[bool] = []

    async def fake_hwaccel_timeout(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        is_hw = "-hwaccel" in cmd
        seen_hwaccel.append(is_hw)
        if is_hw:
            raise FFmpegTimeoutError("FFmpeg timed out after 0.3s", timeout_sec=0.3)
        return (0, "", "")

    async def fake_validate(*_args: Any, **_kw: Any) -> None:
        return None

    with (
        patch("app.services.media_cutter._run_tracked_subprocess", side_effect=fake_hwaccel_timeout),
        patch("app.services.media_cutter.validate_output_clip", side_effect=fake_validate),
    ):
        outcome = await render_scene_clip(
            scene=_make_scene(0, vid_clip),
            output_path=tmp_path / "recovered.mp4",
            work_dir=tmp_path / "work",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            video_format="16:9",
            resolution_preset="1080p",
            fps=30,
            safe_single_thread=False,
            encoder_session=enc_session,
            clip_timeout_sec=0.3,
        )

    assert seen_hwaccel == [True, False]
    assert outcome.real_clip_rendered is True
    assert outcome.encoder_used == "h264_nvenc"
    assert enc_session.failures.get("h264_nvenc", 0) == 0
    assert any("timed out" in w and "-hwaccel cuda" in w for w in outcome.warnings)

    # Corrupted video that keeps timing out on software decode falls back cleanly to black filler.
    broken_session = EncoderSession(["libx264"])

    async def fake_corrupt_timeout(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        if "lavfi" in cmd:
            return (0, "", "")
        raise FFmpegTimeoutError("FFmpeg timed out after 0.3s", timeout_sec=0.3)

    with (
        patch("app.services.media_cutter._run_tracked_subprocess", side_effect=fake_corrupt_timeout),
        patch("app.services.media_cutter.validate_output_clip", side_effect=fake_validate),
    ):
        fallback_outcome = await render_scene_clip(
            scene=_make_scene(1, vid_clip),
            output_path=tmp_path / "filler.mp4",
            work_dir=tmp_path / "work2",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            video_format="16:9",
            resolution_preset="1080p",
            fps=30,
            safe_single_thread=False,
            encoder_session=broken_session,
            clip_timeout_sec=0.3,
        )

    assert fallback_outcome.used_black_filler is True
    assert fallback_outcome.real_clip_rendered is False
    assert any("timeout after 0.3s" in w for w in fallback_outcome.warnings)


def test_diagnostics_surfaces_exact_nvenc_errors_and_windows_keep_awake_lifecycle(
    isolated_config: AppConfig,
) -> None:
    store = ProjectStore(isolated_config)
    now = datetime.now(timezone.utc)
    bench = EncoderBenchmarkResult(
        cache_key="v4|ffmpeg7|cpu|threads1=False|enc=h264_nvenc,libx264",
        ffmpeg_version="ffmpeg 7.1",
        cpu="test:8cores",
        safe_single_thread=False,
        from_cache=False,
        benchmarked_at=now,
        expires_at=now + timedelta(days=7),
        rankings=[],
        ranked_encoders=["libx264"],
        nvenc_profile=None,
        encoder_errors={"h264_nvenc": "Cannot load nvcuda.dll (driver mismatch)"},
    )
    isolated_config.ffmpeg_cache_file.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.ffmpeg_cache_file.write_text(bench.model_dump_json(indent=2), encoding="utf-8")

    store.save_export_status(
        ExportStatus(
            export_id="exp_nvenc_diag",
            project_id="proj_diag",
            project_name="Diag Export",
            status="completed",
            total_clips=10,
            completed_clips=10,
            active_encoder="libx264",
            dropped_encoders=["h264_nvenc"],
            encoder_fallback_reasons=[
                "h264_nvenc dropped after 2 failure(s) (last error: OpenEncodeSessionEx failed); falling back to libx264."
            ],
            output_dir=str(store.export_output_dir("exp_nvenc_diag")),
            created_at=now,
            updated_at=now,
            completed_at=now,
        )
    )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.get("/api/system/diagnostics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["encoder_errors"]["h264_nvenc"] == "Cannot load nvcuda.dll (driver mismatch)"
        assert data["recent_exports"][0]["dropped_encoders"] == ["h264_nvenc"]
        assert "OpenEncodeSessionEx failed" in data["recent_exports"][0]["encoder_fallback_reasons"][0]
        assert "Encoder probe error (h264_nvenc): Cannot load nvcuda.dll (driver mismatch)" in data["plain_text"]
        assert "dropped=[h264_nvenc]" in data["plain_text"]
        assert "encoder_fallback: h264_nvenc dropped after 2 failure(s)" in data["plain_text"]

    # Windows keep-awake guard: ref-counted, resets in finally even on exceptions, no-op on Linux.
    win_calls: list[int] = []
    guard = WindowsKeepAwakeGuard(platform_name="win32", set_state_fn=win_calls.append)
    with pytest.raises(RuntimeError, match="boom"):
        with guard.hold():
            with guard.hold():
                assert win_calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
            assert win_calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED]
            raise RuntimeError("boom")
    assert win_calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]

    linux_calls: list[int] = []
    with keep_system_awake(platform_name="linux", set_state_fn=linux_calls.append):
        pass
    assert linux_calls == []
