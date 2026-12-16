"""Real FFmpeg and FFprobe integration tests (synthetic videos/images, no mocked FFmpeg binary)."""

from __future__ import annotations

import json
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.main import create_app
from app.models.exports import EncoderBenchmarkResult, FFmpegHealthReport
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
from app.services.export_engine import ExportManager
from app.services.ffmpeg_probe import (
    EncoderSession,
    benchmark_h264_encoders,
    build_subprocess_kwargs,
    probe_ffmpeg_health,
    resolve_ffmpeg_binaries,
)
from app.storage.project_store import ProjectStore
from tests.conftest import make_silent_wav_bytes


def _ffprobe_stream_info(clip_path: Path) -> tuple[str, int, int, float]:
    _, ffprobe_bin = resolve_ffmpeg_binaries()
    out = subprocess.check_output(
        [
            ffprobe_bin or "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(clip_path),
        ],
        text=True,
        **build_subprocess_kwargs(),
    )
    parsed = json.loads(out)
    stream = parsed["streams"][0]
    duration = float(parsed["format"]["duration"])
    return (
        stream["codec_name"],
        int(stream["width"]),
        int(stream["height"]),
        duration,
    )


def _generate_synthetic_video(path: Path, *, width: int = 320, height: int = 240, duration: float = 3.0) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries()
    subprocess.run(
        [
            ffmpeg_bin or "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate=24:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        **build_subprocess_kwargs(),
    )
    return path


def _generate_synthetic_image(path: Path, *, width: int = 640, height: int = 480) -> Path:
    ffmpeg_bin, _ = resolve_ffmpeg_binaries()
    subprocess.run(
        [
            ffmpeg_bin or "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"smptebars=size={width}x{height}:duration=1",
            "-frames:v",
            "1",
            str(path),
        ],
        check=True,
        **build_subprocess_kwargs(),
    )
    return path


def _seed_project_with_assets(
    config: AppConfig,
    project_id: str,
    *,
    video_format: str = "16:9",
    video_path: Path,
    image_path: Path,
    broken_clip: bool = False,
) -> Timeline:
    store = ProjectStore(config)
    store.save_audio(project_id, ".wav", make_silent_wav_bytes(duration_sec=2.4))
    now = datetime.now(timezone.utc)

    vid_clip = MediaClip(
        id="pexels:1001",
        provider="pexels",
        provider_id="1001",
        media_type="video",
        title="Synthetic test video",
        video_url="https://invalid.example.invalid/missing.mp4" if broken_clip else video_path.as_uri(),
        duration_sec=4.0,
        trim_start_sec=0.0,
        width=640,
        height=360,
        aspect_ratio=1.7778,
        match_score=0.92,
        attribution=SourceAttribution(
            provider="pexels",
            creator_name="Synth Video Author",
            source_url="https://www.pexels.com/video/1001/",
            license="Pexels License",
        ),
    )

    img_clip = MediaClip(
        id="wikimedia:2002",
        provider="wikimedia",
        provider_id="2002",
        media_type="image",
        title="Synthetic Apollo landmark photo",
        image_url="https://invalid.example.invalid/missing.png" if broken_clip else image_path.as_uri(),
        thumbnail_url=image_path.as_uri(),
        width=640,
        height=480,
        aspect_ratio=1.3333,
        match_score=0.89,
        attribution=SourceAttribution(
            provider="wikimedia",
            creator_name="Synth Photo Author",
            source_url="https://commons.wikimedia.org/wiki/File:2002",
            license="CC-BY 4.0",
        ),
    )

    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id=project_id,
            name="Real FFmpeg Test",
            created_at=now,
            updated_at=now,
            audio=AudioSource(
                filename="narration.wav",
                path="source.wav",
                duration_sec=2.4,
                language="en",
            ),
            full_transcript="First synthetic video clip. Second animated real photo.",
        ),
        settings=GenerationSettings(format=video_format, pace="dynamic", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=1.2,
                duration_sec=1.2,
                is_hook=True,
                spoken_line="First synthetic video clip.",
                words=[
                    TimedWord(word="First", start_sec=0.0, end_sec=0.35),
                    TimedWord(word="synthetic", start_sec=0.38, end_sec=0.75),
                    TimedWord(word="video", start_sec=0.78, end_sec=1.0),
                    TimedWord(word="clip.", start_sec=1.02, end_sec=1.18),
                ],
                visual_query="synthetic test video",
                visual_query_source="fallback",
                visual_keywords=["synthetic", "video"],
                selected_clip=vid_clip,
                alternates=[],
                match_score=vid_clip.match_score,
                source_attribution=vid_clip.attribution,
            ),
            Scene(
                id="scene_002",
                index=1,
                start_sec=1.2,
                end_sec=2.4,
                duration_sec=1.2,
                is_hook=True,
                spoken_line="Second animated real photo.",
                words=[
                    TimedWord(word="Second", start_sec=1.22, end_sec=1.55),
                    TimedWord(word="animated", start_sec=1.58, end_sec=1.95),
                    TimedWord(word="real", start_sec=1.98, end_sec=2.15),
                    TimedWord(word="photo.", start_sec=2.18, end_sec=2.38),
                ],
                visual_query="synthetic landmark photo",
                visual_query_source="fallback",
                visual_keywords=["landmark", "photo"],
                prefers_real_photo=True,
                entity_focus="Apollo",
                selected_clip=img_clip,
                alternates=[],
                match_score=img_clip.match_score,
                source_attribution=img_clip.attribution,
            ),
        ],
        metadata=TimelineMetadata(
            job_id="job_seed_01",
            whisper_model="base",
            story_engine="local_fallback",
            visual_scoring_mode="lite",
            providers_queried=["pexels", "wikimedia"],
        ),
    )
    store.save_timeline(project_id, timeline)
    return timeline


def _poll_export(client: TestClient, export_id: str, timeout_sec: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/exports/{export_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["status"] in {"completed", "failed", "cancelled"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Export {export_id} timed out: {last}")


def test_build_subprocess_kwargs_windows_and_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.ffmpeg_probe.sys.platform", "win32")
    monkeypatch.setattr("app.services.ffmpeg_probe.subprocess.CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr("app.services.ffmpeg_probe.subprocess.BELOW_NORMAL_PRIORITY_CLASS", 0x00004000, raising=False)
    win_normal = build_subprocess_kwargs(low_priority=False)
    win_low = build_subprocess_kwargs(low_priority=True)
    assert win_normal["creationflags"] == 0x08000000
    assert win_low["creationflags"] == (0x08000000 | 0x00004000)

    monkeypatch.setattr("app.services.ffmpeg_probe.sys.platform", "linux")
    posix_normal = build_subprocess_kwargs(low_priority=False)
    posix_low = build_subprocess_kwargs(low_priority=True)
    assert posix_normal == {}
    assert callable(posix_low["preexec_fn"])


def test_real_ffmpeg_probe_single_thread_retry_and_system_endpoint(
    isolated_config: AppConfig,
) -> None:
    # Real probe against installed ffmpeg binary.
    health = probe_ffmpeg_health()
    assert health.available is True
    assert health.safe_single_thread is False
    assert "libx264" in health.available_h264_encoders

    # Verify automatic retry with -threads 1 when multi-threaded probe fails.
    seen_cmds: list[list[str]] = []

    def flaky_runner(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if "-version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="ffmpeg version 6.1.1-test\n", stderr="")
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=" V....D libx264\n", stderr="")
        if "-threads" in cmd and "1" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    retried = probe_ffmpeg_health(
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
        run_fn=flaky_runner,
    )
    assert retried.available is True
    assert retried.safe_single_thread is True
    assert "safe mode" in retried.diagnostics
    assert any("-threads" in cmd for cmd in seen_cmds)

    # Verify GET /api/system/ffmpeg and ?recheck=true endpoint.
    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        r1 = client.get("/api/system/ffmpeg")
        assert r1.status_code == 200
        assert r1.json()["available"] is True
        checked_1 = r1.json()["checked_at"]

        r2 = client.get("/api/system/ffmpeg?recheck=true")
        assert r2.status_code == 200
        assert r2.json()["available"] is True
        assert r2.json()["checked_at"] >= checked_1


def test_real_encoder_benchmark_and_7_day_cache(isolated_config: AppConfig) -> None:
    health = probe_ffmpeg_health()
    assert health.available is True

    first = benchmark_h264_encoders(isolated_config, health)
    assert first.from_cache is False
    assert "libx264" in first.ranked_encoders
    assert isolated_config.ffmpeg_cache_file.exists()

    second = benchmark_h264_encoders(isolated_config, health)
    assert second.from_cache is True
    assert second.cache_key == first.cache_key
    assert second.ranked_encoders == first.ranked_encoders

    # Expire cache past 7 days -> triggers fresh benchmark.
    expired_payload = second.model_copy(
        update={"expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}
    )
    isolated_config.ffmpeg_cache_file.write_text(
        json.dumps(expired_payload.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    refreshed = benchmark_h264_encoders(isolated_config, health)
    assert refreshed.from_cache is False


@pytest.mark.parametrize(
    ("video_format", "expected_w", "expected_h"),
    [
        ("16:9", 640, 360),
        ("9:16", 360, 640),
        ("1:1", 360, 360),
    ],
)
def test_real_ffmpeg_export_end_to_end_clips_srt_fcpxml_credits_and_explicit_zip(
    isolated_config: AppConfig,
    tmp_path: Path,
    video_format: str,
    expected_w: int,
    expected_h: int,
) -> None:
    src_video = _generate_synthetic_video(tmp_path / "src_vid.mp4")
    src_image = _generate_synthetic_image(tmp_path / "src_img.png")
    project_id = f"proj_real_{video_format.replace(':', '')}"
    _seed_project_with_assets(
        isolated_config,
        project_id,
        video_format=video_format,
        video_path=src_video,
        image_path=src_image,
    )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        start_resp = client.post(
            f"/api/projects/{project_id}/export",
            json={"resolution_preset": "360p", "fps": 24},
        )
        assert start_resp.status_code == 202
        export_id = start_resp.json()["export"]["export_id"]

        final_export = _poll_export(client, export_id)
        assert final_export["status"] == "completed"
        assert final_export["progress_percent"] == 100
        assert final_export["completed_clips"] == 2
        assert final_export["black_filler_count"] == 0
        # ZIP must NOT be created automatically during export.
        assert final_export["zip_ready"] is False
        assert final_export["zip_path"] is None

        out_dir = Path(final_export["output_dir"])
        exported_rel_paths = sorted(
            p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()
        )
        assert exported_rel_paths == [
            "CREDITS.txt",
            "audio/narration.wav",
            "captions.srt",
            "clips/001.mp4",
            "clips/002.mp4",
            "timeline.fcpxml",
        ]
        assert not list(out_dir.parent.glob("*.zip"))

        # Verify actual MP4 outputs inside clips/ with real ffprobe.
        for clip_rel in ("clips/001.mp4", "clips/002.mp4"):
            codec, width, height, duration = _ffprobe_stream_info(out_dir / clip_rel)
            assert codec == "h264"
            assert (width, height) == (expected_w, expected_h)
            assert abs(duration - 1.2) <= 0.15

        # Verify SRT captions.
        srt_text = (out_dir / "captions.srt").read_text(encoding="utf-8")
        assert "First synthetic video clip." in srt_text
        assert "Second animated real photo." in srt_text
        assert "-->" in srt_text

        # Verify FCPXML structure references subfolder paths ./clips/... and ./audio/...
        fcpxml_root = ET.fromstring((out_dir / "timeline.fcpxml").read_text(encoding="utf-8"))
        assert fcpxml_root.tag == "fcpxml"
        asset_clips = fcpxml_root.findall(".//spine/asset-clip")
        assert len(asset_clips) == 2
        media_srcs = {
            el.attrib.get("src") for el in fcpxml_root.findall(".//resources/asset/media-rep")
        }
        assert media_srcs == {"./audio/narration.wav", "./clips/001.mp4", "./clips/002.mp4"}

        # Verify CREDITS.txt.
        credits_text = (out_dir / "CREDITS.txt").read_text(encoding="utf-8")
        assert "Synth Video Author" in credits_text
        assert "Pexels License" in credits_text
        assert "Synth Photo Author" in credits_text
        assert "CC-BY 4.0" in credits_text

        # Explicit ZIP build request preserves subfolder structure cleanly.
        zip_resp = client.post(f"/api/exports/{export_id}/zip")
        assert zip_resp.status_code == 200
        zip_data = zip_resp.json()
        assert zip_data["zip_ready"] is True
        zip_path = Path(zip_data["zip_path"])
        assert zip_path.exists()
        with zipfile.ZipFile(zip_path, "r") as zf:
            assert set(zf.namelist()) == {
                "clips/001.mp4",
                "clips/002.mp4",
                "audio/narration.wav",
                "CREDITS.txt",
                "captions.srt",
                "timeline.fcpxml",
            }


def test_encoder_failover_and_two_strike_drop_with_libx264_last_resort(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    session = EncoderSession(["nonexistent_hw_enc", "libx264"])
    assert session.candidates_for_clip() == ["nonexistent_hw_enc", "libx264"]
    assert session.record_failure("nonexistent_hw_enc") is False
    assert session.record_failure("nonexistent_hw_enc") is True
    assert session.candidates_for_clip() == ["libx264"]
    # libx264 is never permanently dropped even after multiple failures.
    assert session.record_failure("libx264") is False
    assert session.record_failure("libx264") is False
    assert session.candidates_for_clip() == ["libx264"]

    # End-to-end export with a bogus first-ranked encoder fails over to libx264 across scenes and drops it after 2 clips.
    src_video = _generate_synthetic_video(tmp_path / "src_vid.mp4")
    src_image = _generate_synthetic_image(tmp_path / "src_img.png")
    _seed_project_with_assets(
        isolated_config,
        "proj_failover",
        video_path=src_video,
        image_path=src_image,
    )

    def bogus_benchmark(_cfg: AppConfig, health: FFmpegHealthReport) -> EncoderBenchmarkResult:
        now = datetime.now(timezone.utc)
        return EncoderBenchmarkResult(
            cache_key="fake",
            ffmpeg_version=health.version or "6.1",
            cpu="test",
            safe_single_thread=False,
            from_cache=False,
            benchmarked_at=now,
            expires_at=now + timedelta(days=7),
            rankings=[],
            ranked_encoders=["bogus_h264_encoder", "libx264"],
        )

    manager = ExportManager(
        config=isolated_config,
        project_store=ProjectStore(isolated_config),
        benchmark_fn=bogus_benchmark,
    )
    app = create_app(isolated_config, export_manager=manager)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        exp_id = client.post(
            "/api/projects/proj_failover/export",
            json={"resolution_preset": "360p", "fps": 24},
        ).json()["export"]["export_id"]
        final_export = _poll_export(client, exp_id)
        assert final_export["status"] == "completed"
        assert final_export["active_encoder"] == "libx264"
        assert final_export["encoder_failures"]["bogus_h264_encoder"] == 2
        assert "bogus_h264_encoder" in final_export["dropped_encoders"]


def test_export_fails_if_all_selected_clips_fail(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    src_video = _generate_synthetic_video(tmp_path / "unused.mp4")
    src_image = _generate_synthetic_image(tmp_path / "unused.png")
    _seed_project_with_assets(
        isolated_config,
        "proj_all_fail",
        video_path=src_video,
        image_path=src_image,
        broken_clip=True,
    )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        exp_id = client.post(
            "/api/projects/proj_all_fail/export",
            json={"resolution_preset": "360p", "fps": 24},
        ).json()["export"]["export_id"]
        final_export = _poll_export(client, exp_id)
        assert final_export["status"] == "failed"
        assert final_export["black_filler_count"] == 2
        assert "All selected media clips failed" in final_export["error"]


def test_concurrent_export_rejected_and_mid_export_cancellation(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    src_video = _generate_synthetic_video(tmp_path / "long_vid.mp4", duration=2.0)
    src_image = _generate_synthetic_image(tmp_path / "long_img.png")
    _seed_project_with_assets(
        isolated_config,
        "proj_cancel",
        video_path=src_video,
        image_path=src_image,
    )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        first = client.post(
            "/api/projects/proj_cancel/export",
            json={"resolution_preset": "1080p", "fps": 30},
        )
        assert first.status_code == 202
        export_id = first.json()["export"]["export_id"]

        # Concurrent export for same project_id must be rejected with 409.
        conflict = client.post(
            "/api/projects/proj_cancel/export",
            json={"resolution_preset": "360p", "fps": 24},
        )
        assert conflict.status_code == 409

        # Cancel mid-export cleanly.
        cancel_resp = client.post(f"/api/exports/{export_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        settled = _poll_export(client, export_id)
        assert settled["status"] == "cancelled"

        # Building a ZIP on a cancelled export must fail cleanly with 409.
        zip_bad = client.post(f"/api/exports/{export_id}/zip")
        assert zip_bad.status_code == 409
