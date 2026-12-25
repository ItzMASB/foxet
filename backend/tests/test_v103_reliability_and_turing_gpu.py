"""v1.0.3 regression suite: stale-job recovery, Openverse 429 cooldown, AI failover fixes, Wikimedia DNS guidance, and 6 GB Turing GPU optimizations."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import DEFAULT_GROQ_MODEL, AppConfig
from app.main import create_app
from app.models.exports import EncoderBenchmarkResult, ExportRequest, ExportStatus, FFmpegHealthReport
from app.models.jobs import JobStatus, JobStepProgress
from app.models.settings import StoredAIProviderSlot, StoredPixabayKeySlot, StoredSettings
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
    encoder_quality_args,
    resolve_export_max_workers,
)
from app.services.llm_router import LLMRouter
from app.services.media_cutter import (
    ClipRenderOutcome,
    ExportCancelledError,
    _build_video_command,
    render_scene_clip,
)
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene
from app.services.photo_providers import ProviderCircuitBreaker, is_dns_lookup_error
from app.services.story import SceneVisualPlan, StorySceneQuery, StoryService
from app.services.transcription import FasterWhisperTranscriber, TranscriptionError
from app.storage.project_store import ProjectStore


def _make_scene(idx: int, spoken_line: str = "Deep space voyage begins") -> Scene:
    start = round(idx * 2.0, 3)
    end = round((idx + 1) * 2.0, 3)
    clip = MediaClip(
        id=f"coverr:{idx + 1}",
        provider="coverr",
        provider_id=str(idx + 1),
        media_type="video",
        title="Space scene",
        video_url=f"https://cdn.coverr.co/{idx + 1}.mp4",
        thumbnail_url=f"https://cdn.coverr.co/{idx + 1}.jpg",
        duration_sec=8.0,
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
    return Scene(
        id=f"scene_{idx + 1:03d}",
        index=idx,
        start_sec=start,
        end_sec=end,
        duration_sec=2.0,
        is_hook=idx == 0,
        spoken_line=spoken_line,
        visual_query="deep space galaxy",
        visual_query_source="gemini",
        selected_clip=clip,
        alternates=[],
        match_score=0.9,
        source_attribution=clip.attribution,
        needs_review=False,
    )


def _make_paced_scene(idx: int, spoken_line: str) -> PacedScene:
    return PacedScene(
        id=f"scene_{idx + 1:03d}",
        index=idx,
        start_sec=round(idx * 3.0, 3),
        end_sec=round((idx + 1) * 3.0, 3),
        duration_sec=3.0,
        is_hook=idx == 0,
        spoken_line=spoken_line,
        words=[],
    )


def _make_timeline(project_id: str, scene_count: int = 4) -> Timeline:
    now = datetime.now(timezone.utc)
    scenes = [_make_scene(i) for i in range(scene_count)]
    return Timeline(
        schema_version="1.2.0",
        project=ProjectInfo(
            id=project_id,
            name="Turing Test Project",
            created_at=now,
            updated_at=now,
            audio=AudioSource(
                filename="voice.wav",
                path="source.wav",
                duration_sec=round(scene_count * 2.0, 3),
            ),
            full_transcript="Deep space voyage begins.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
        scenes=scenes,
        metadata=TimelineMetadata(
            job_id="job_turing",
            whisper_model="base",
            story_engine="gemini",
            story_theme="deep space",
        ),
    )


def test_startup_reconciles_stale_running_and_queued_jobs_and_exports(isolated_config: AppConfig) -> None:
    store = ProjectStore(isolated_config)
    now = datetime.now(timezone.utc)

    def _job(job_id: str, status: str, pct: int, step_state: str) -> JobStatus:
        return JobStatus(
            job_id=job_id,
            project_id=f"proj_{job_id}",
            project_name=f"Project {job_id}",
            status=status,  # type: ignore[arg-type]
            current_step="transcribing" if status == "running" else None,
            progress_percent=pct,
            eta_seconds=120.0 if status == "running" else None,
            message="Working..." if status == "running" else ("Queued" if status == "queued" else "Done"),
            steps=[
                JobStepProgress(
                    name="transcribing",
                    label="Listening to your audio",
                    status=step_state,  # type: ignore[arg-type]
                    started_at=now,
                    completed_at=now if step_state == "completed" else None,
                )
            ],
            settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            audio_filename="voice.wav",
            created_at=now,
            updated_at=now,
            completed_at=now if status == "completed" else None,
        )

    store.save_job(_job("job_stuck_running", "running", 5, "in_progress"))
    store.save_job(_job("job_stuck_queued", "queued", 0, "pending"))
    store.save_job(_job("job_done", "completed", 100, "completed"))

    store.save_export_status(
        ExportStatus(
            export_id="exp_stuck_running",
            project_id="proj_exp",
            project_name="Stuck Export",
            status="running",
            resolution_preset="1080p",
            fps=30,
            total_clips=5,
            completed_clips=1,
            failed_clips=0,
            black_filler_count=0,
            progress_percent=18,
            eta_sec=40.0,
            eta_seconds=40.0,
            output_dir=str(store.export_output_dir("exp_stuck_running")),
            artifacts=[],
            zip_ready=False,
            zip_path=None,
            warnings=[],
            created_at=now,
            updated_at=now,
        )
    )

    app = create_app(isolated_config)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        diag_res = client.get("/api/system/diagnostics")
        assert diag_res.status_code == 200
        diag_jobs = {entry["job_id"]: entry for entry in diag_res.json()["recent_jobs"]}
        assert diag_jobs["job_stuck_running"]["status"] == "failed"
        assert diag_jobs["job_stuck_running"]["error"] == "Interrupted by app restart before completion"
        assert diag_jobs["job_stuck_queued"]["status"] == "failed"
        assert diag_jobs["job_stuck_queued"]["error"] == "Interrupted by app restart before completion"
        assert diag_jobs["job_done"]["status"] == "completed"

    rec_run = store.load_job("job_stuck_running")
    assert rec_run is not None
    assert rec_run.status == "failed"
    assert rec_run.eta_seconds is None
    assert rec_run.error == "Interrupted by app restart before completion"
    assert rec_run.steps[0].status == "failed"
    assert rec_run.steps[0].message == "Interrupted by app restart before completion"
    assert rec_run.completed_at is not None

    rec_queued = store.load_job("job_stuck_queued")
    assert rec_queued is not None and rec_queued.status == "failed"

    rec_done = store.load_job("job_done")
    assert rec_done is not None and rec_done.status == "completed"

    rec_exp = store.load_export_status("exp_stuck_running")
    assert rec_exp is not None
    assert rec_exp.status == "failed"
    assert rec_exp.eta_seconds is None
    assert rec_exp.error == "Interrupted by app restart before completion"


@pytest.mark.asyncio
async def test_openverse_429_cooldown_and_permanent_pause_suppresses_spam() -> None:
    fake_now = [100.0]
    openverse_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openverse.org":
            openverse_calls.append(request.url.params.get("q", ""))
            retry_after = "70" if len(openverse_calls) == 1 else ""
            headers = {"Retry-After": retry_after} if retry_after else {}
            return httpx.Response(429, headers=headers, json={"detail": "throttled"})
        if host == "en.wikipedia.org":
            return httpx.Response(200, json={"query": {"search": []}})
        if host == "commons.wikimedia.org":
            return httpx.Response(200, json={"query": {"pages": {}}})
        raise AssertionError(f"Unexpected host: {host}")

    async def fake_sleep(_delay: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(
            http_client=client,
            sleep_fn=fake_sleep,
            max_attempts=3,
            max_concurrency_per_provider=1,
            clock_fn=lambda: fake_now[0],
        )
        settings = GenerationSettings(format="16:9", pace="balanced", hook="normal")
        stored = StoredSettings(enable_real_photos=True, visual_scoring_mode="lite", ai_clip_verification=False)

        # Burst 1: 4 scenes during active 70s cooldown -> only 1 HTTP call to Openverse!
        scenes_1 = [_make_paced_scene(i, f"Historical event {i}") for i in range(4)]
        plans_1 = {
            sc.id: SceneVisualPlan(
                scene_id=sc.id,
                visual_query=f"archive query {i}",
                visual_keywords=["archive", f"q{i}"],
                source="fallback",
                preferred_media_type="real_photo",
                prefers_real_photo=True,
            )
            for i, sc in enumerate(scenes_1)
        }
        res_1 = await service.search_scenes(
            scenes=scenes_1,
            visual_plans=plans_1,
            settings=settings,
            stored_settings=stored,
        )
        assert len(openverse_calls) == 1
        ov_warnings_1 = [w for w in res_1.warnings if "openverse" in w.lower()]
        assert len(ov_warnings_1) == 1
        assert "70s" in ov_warnings_1[0]

    # Verify cooldown expiry + burst 2 permanent pause via ProviderCircuitBreaker directly & end-to-end
    cb = ProviderCircuitBreaker(max_connection_failures=2, rate_limit_cooldown_sec=65.0, clock_fn=lambda: fake_now[0])
    perm_1, wait_1 = cb.record_rate_limit("openverse", retry_after_sec=70.0)
    assert perm_1 is False and wait_1 == 70.0
    assert cb.is_paused("openverse") is True
    # Concurrent 429 during active cooldown does NOT increment burst count.
    perm_dup, wait_dup = cb.record_rate_limit("openverse", retry_after_sec=70.0)
    assert perm_dup is False and wait_dup > 0.0
    assert cb.is_paused("openverse") is True
    # After 71s cooldown expires, Openverse retries.
    fake_now[0] += 71.0
    assert cb.is_paused("openverse") is False
    # Second 429 burst permanently pauses Openverse for the remainder of the job.
    perm_2, wait_2 = cb.record_rate_limit("openverse")
    assert perm_2 is True and wait_2 == 0.0
    assert cb.is_paused("openverse") is True
    fake_now[0] += 500.0
    assert cb.is_paused("openverse") is True
    warnings = cb.collect_warnings()
    assert len(warnings) == 2
    assert "70s" in warnings[0]
    assert "paused for the rest of this job" in warnings[1]


@pytest.mark.asyncio
async def test_story_scene_query_coerces_string_visual_keywords(isolated_config: AppConfig) -> None:
    assert StorySceneQuery.model_validate({"scene_id": "s1", "visual_keywords": "galaxy, nebula, stars"}).visual_keywords == [
        "galaxy", "nebula", "stars"
    ]
    assert StorySceneQuery.model_validate({"scene_id": "s2", "visual_keywords": "cinematic space"}).visual_keywords == [
        "cinematic space"
    ]
    assert StorySceneQuery.model_validate({"scene_id": "s3", "visual_keywords": "alpha; beta\ngamma|delta"}).visual_keywords == [
        "alpha", "beta", "gamma", "delta"
    ]
    assert StorySceneQuery.model_validate({"scene_id": "s4", "visual_keywords": None}).visual_keywords == []
    assert StorySceneQuery.model_validate({"scene_id": "s5", "visual_keywords": ["one, two", "three"]}).visual_keywords == [
        "one", "two", "three"
    ]

    # End-to-end StoryService with OpenRouter returning string visual_keywords in batch JSON
    def http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.ai":
            payload = {
                "story_theme": "deep space exploration",
                "scenes": [
                    {
                        "scene_id": "scene_001",
                        "primary_query": "spacecraft deep space",
                        "metaphor_query": "stars drifting darkness",
                        "broad_query": "space galaxy",
                        "visual_keywords": "spacecraft, cosmos, stars",
                        "preferred_media_type": "video",
                    }
                ],
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(payload)}}]},
            )
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as client:
        router = LLMRouter(isolated_config, http_client=client)
        service = StoryService(isolated_config, llm_router=router)
        stored = StoredSettings(
            ai_providers=[
                StoredAIProviderSlot(
                    id="openrouter",
                    name="OpenRouter",
                    provider="openrouter",
                    enabled=True,
                    priority=1,
                    api_key="or_test_key",
                ),
            ]
        )
        res = await service.generate_visual_queries(
            "The spacecraft drifted into deep space.",
            [_make_paced_scene(0, "The spacecraft drifted into deep space.")],
            GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            stored,
        )
    assert res.story_engine == "gemini"
    assert res.plans_by_scene_id["scene_001"].visual_keywords == ["spacecraft", "cosmos", "stars"]


@pytest.mark.asyncio
async def test_groq_default_excludes_allam_and_partial_batch_retries_missing_on_next_slot(
    isolated_config: AppConfig,
) -> None:
    assert DEFAULT_GROQ_MODEL == "llama-3.3-70b-versatile"

    def discovery_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openai/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "allam-2-7b"},
                        {"id": "playai-tts"},
                        {"id": "meta-llama/llama-prompt-guard-2-22m"},
                        {"id": "llama-3.3-70b-versatile"},
                    ]
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(discovery_handler)) as client:
        router = LLMRouter(isolated_config, http_client=client)
        slot = StoredAIProviderSlot(id="groq", name="Groq", provider="groq", enabled=True, priority=1, api_key="gq_key")
        discovered = await router._discover_groq_model(slot, exclude_model="openai/gpt-oss-20b")
        assert discovered == "llama-3.3-70b-versatile"
        assert "allam" not in discovered.lower()

    # Partial-batch failover: 6 scenes, Slot 1 (Groq) returns only 2/6 (<50%),
    # so Slot 1 cools down and Slot 2 (Gemini #1) is called with ONLY the 4 missing scenes.
    gemini_prompts: list[str] = []

    def fake_gemini_factory(api_key: str) -> Any:
        assert api_key == "gem_healthy"

        class FakeModels:
            def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
                _ = (model, config)
                gemini_prompts.append(str(contents))
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "story_theme": "ocean exploration",
                            "scenes": [
                                {
                                    "scene_id": sid,
                                    "primary_query": f"coral reef {idx}",
                                    "metaphor_query": "sunlight ocean water",
                                    "broad_query": "ocean underwater",
                                    "visual_keywords": ["ocean", "reef"],
                                    "preferred_media_type": "video",
                                }
                                for idx, sid in enumerate(["scene_003", "scene_004", "scene_005", "scene_006"], start=3)
                            ],
                        }
                    )
                )

        return SimpleNamespace(models=FakeModels())

    def groq_partial_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "story_theme": "ocean exploration",
                                        "scenes": [
                                            {
                                                "scene_id": "scene_001",
                                                "primary_query": "deep ocean submarine",
                                                "metaphor_query": "blue water bubbles",
                                                "broad_query": "ocean underwater",
                                                "visual_keywords": ["ocean", "submarine"],
                                                "preferred_media_type": "video",
                                            },
                                            {
                                                "scene_id": "scene_002",
                                                "primary_query": "whale swimming ocean",
                                                "metaphor_query": "calm blue waves",
                                                "broad_query": "ocean underwater",
                                                "visual_keywords": ["whale", "ocean"],
                                                "preferred_media_type": "video",
                                            },
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    scenes = [_make_paced_scene(i, f"Ocean exploration fact number {i + 1}.") for i in range(6)]
    async with httpx.AsyncClient(transport=httpx.MockTransport(groq_partial_handler)) as client:
        router = LLMRouter(
            isolated_config,
            http_client=client,
            gemini_client_factory=fake_gemini_factory,
        )
        story_svc = StoryService(isolated_config, llm_router=router)
        stored = StoredSettings(
            ai_providers=[
                StoredAIProviderSlot(id="groq", name="Groq", provider="groq", enabled=True, priority=1, api_key="gq_partial"),
                StoredAIProviderSlot(id="gemini_1", name="Gemini #1", provider="gemini", enabled=True, priority=2, api_key="gem_healthy"),
            ]
        )
        res = await story_svc.generate_visual_queries(
            " ".join(s.spoken_line for s in scenes),
            scenes,
            GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            stored,
        )

    assert res.story_engine == "gemini"
    assert len(gemini_prompts) == 1
    assert "scene_001" not in gemini_prompts[0]
    assert "scene_002" not in gemini_prompts[0]
    for missing_id in ("scene_003", "scene_004", "scene_005", "scene_006"):
        assert missing_id in gemini_prompts[0]
    for sc in scenes:
        assert res.plans_by_scene_id[sc.id].source == "gemini"
    assert any("<50%" in w for w in res.warnings)


@pytest.mark.asyncio
async def test_wikimedia_dns_failure_pauses_immediately_with_actionable_tip_and_falls_back() -> None:
    assert is_dns_lookup_error(httpx.ConnectError("[Errno 11001] getaddrinfo failed")) is True
    assert is_dns_lookup_error(ConnectionResetError("[WinError 10054] An existing connection was forcibly closed")) is False

    wiki_calls = 0
    pixabay_photo_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal wiki_calls, pixabay_photo_calls
        host = request.url.host
        if host == "commons.wikimedia.org":
            wiki_calls += 1
            raise httpx.ConnectError("[Errno 11001] getaddrinfo failed", request=request)
        if host == "en.wikipedia.org":
            return httpx.Response(200, json={"query": {"search": []}})
        if host == "api.openverse.org":
            return httpx.Response(200, json={"results": []})
        if host == "pixabay.com" and request.url.path == "/api/videos/":
            return httpx.Response(200, json={"hits": []})
        if host == "pixabay.com" and request.url.path == "/api/":
            pixabay_photo_calls += 1
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 9001 + pixabay_photo_calls,
                            "pageURL": "https://pixabay.com/photos/carl-sagan-astronomy-9001/",
                            "tags": "carl sagan, astronomy, telescope, portrait",
                            "webformatURL": "https://cdn.pixabay.com/photo/9001_640.jpg",
                            "largeImageURL": "https://cdn.pixabay.com/photo/9001_1920.jpg",
                            "imageWidth": 1920,
                            "imageHeight": 1080,
                            "user": "PhotoAuthor",
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected call: {request.url}")

    async def fake_sleep(_delay: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(
            http_client=client,
            sleep_fn=fake_sleep,
            max_attempts=2,
            max_concurrency_per_provider=1,
        )
        scenes = [_make_paced_scene(i, f"Carl Sagan explained astronomy {i}.") for i in range(4)]
        plans = {
            sc.id: SceneVisualPlan(
                scene_id=sc.id,
                visual_query=f"Carl Sagan astronomy {i}",
                visual_keywords=["carl", "sagan", "astronomy"],
                source="gemini",
                preferred_media_type="real_photo",
                prefers_real_photo=True,
                entity_focus="Carl Sagan",
            )
            for i, sc in enumerate(scenes)
        }
        stored = StoredSettings(
            pixabay_key_slots=[StoredPixabayKeySlot(id="pixabay_1", name="Pixabay #1", api_key="px_key", enabled=True, priority=1)],
            enable_real_photos=True,
            visual_scoring_mode="lite",
            ai_clip_verification=False,
        )
        res = await service.search_scenes(
            scenes=scenes,
            visual_plans=plans,
            settings=GenerationSettings(format="16:9", pace="balanced", hook="normal"),
            stored_settings=stored,
        )

    assert wiki_calls == 1
    assert pixabay_photo_calls >= 1
    assert any("1.1.1.1" in w and "8.8.8.8" in w and "DNS resolution failed" in w for w in res.warnings)
    assert res.matches_by_scene_id["scene_001"].selected_clip is not None
    assert res.matches_by_scene_id["scene_001"].selected_clip.provider == "pixabay"


def test_whisper_batched_cuda_fallback_chain_and_vram_cleanup(isolated_config: AppConfig, tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    isolated_config.whisper_device = "cuda"
    isolated_config.whisper_compute_type = ""

    batched_calls: list[dict[str, Any]] = []
    cache_clears = 0

    class FakeModel:
        pass

    class FakeBatched:
        def transcribe(self, path: str, **kwargs: Any) -> Any:
            batched_calls.append({"path": path, **kwargs})
            word = SimpleNamespace(word="Hello", start=0.0, end=0.5, probability=0.95)
            seg = SimpleNamespace(text="Hello", start=0.0, end=0.5, words=[word])
            return iter([seg]), SimpleNamespace(duration=1.0, language="en")

    def on_clear() -> None:
        nonlocal cache_clears
        cache_clears += 1

    transcriber = FasterWhisperTranscriber(
        isolated_config,
        model_factory=lambda _m, **_kw: FakeModel(),
        batched_pipeline_factory=lambda _model: FakeBatched(),
        cuda_cache_clear_fn=on_clear,
    )
    result = transcriber.transcribe(audio_path)
    assert len(result.words) == 1
    assert batched_calls == [
        {
            "path": str(audio_path),
            "batch_size": 8,
            "vad_filter": True,
            "word_timestamps": True,
        }
    ]
    assert transcriber._model is None
    assert transcriber.runtime_config.device == "cuda"
    assert cache_clears >= 1

    # Verify full 4-step fallback chain and VRAM release even on failure
    attempts: list[tuple[str, str]] = []
    fail_clears = 0

    def failing_factory(_m: str, *, device: str, compute_type: str, cpu_threads: int) -> Any:
        _ = cpu_threads
        attempts.append((device, compute_type))
        raise RuntimeError(f"boom {device}:{compute_type}")

    def on_fail_clear() -> None:
        nonlocal fail_clears
        fail_clears += 1

    failing_transcriber = FasterWhisperTranscriber(
        isolated_config,
        model_factory=failing_factory,
        cuda_cache_clear_fn=on_fail_clear,
    )
    with pytest.raises(TranscriptionError):
        failing_transcriber.transcribe(audio_path)

    assert attempts == [
        ("cuda", "int8_float16"),
        ("cuda", "int8"),
        ("cuda", "float16"),
        ("cpu", "int8"),
    ]
    assert failing_transcriber._model is None
    assert fail_clears >= 4


@pytest.mark.asyncio
async def test_turing_nvenc_args_hwaccel_retry_without_strike_and_parallel_export(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    assert encoder_quality_args("h264_nvenc") == [
        "-preset",
        "p4",
        "-tune",
        "hq",
        "-rc",
        "vbr",
        "-cq",
        "21",
        "-b:v",
        "0",
        "-spatial-aq",
        "1",
        "-bf",
        "2",
        "-pix_fmt",
        "yuv420p",
    ]
    assert resolve_export_max_workers("h264_nvenc") == 2
    assert resolve_export_max_workers("h264_nvenc", safe_single_thread=True) == 1
    assert resolve_export_max_workers("libx264") == 1

    scene = _make_scene(0)
    assert scene.selected_clip is not None
    hw_cmd = _build_video_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        clip=scene.selected_clip,
        scene_duration_sec=2.0,
        width=1280,
        height=720,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
        use_cuda_hwaccel=True,
    )
    no_hw_cmd = _build_video_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        clip=scene.selected_clip,
        scene_duration_sec=2.0,
        width=1280,
        height=720,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
        use_cuda_hwaccel=False,
    )
    assert "-hwaccel" in hw_cmd and hw_cmd[hw_cmd.index("-hwaccel") + 1] == "cuda"
    assert hw_cmd.index("-hwaccel") < hw_cmd.index("-i")
    assert "-hwaccel" not in no_hw_cmd

    # render_scene_clip retries without -hwaccel cuda on decode failure without burning an encoder strike
    src_video = tmp_path / "src.mp4"
    src_video.write_bytes(b"fake_video")
    local_scene = scene.model_copy(
        update={
            "selected_clip": scene.selected_clip.model_copy(
                update={"video_url": src_video.as_uri(), "thumbnail_url": None}
            ),
            "alternates": [],
        }
    )
    seen_cmds: list[list[str]] = []

    async def fake_run_subproc(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        seen_cmds.append(list(cmd))
        if "-hwaccel" in cmd:
            return (1, "", "CUDA hwaccel decode error")
        return (0, "", "")

    async def fake_validate(*_args: Any, **_kw: Any) -> None:
        return None

    enc_session = EncoderSession(["h264_nvenc", "libx264"])
    with (
        patch("app.services.media_cutter._run_tracked_subprocess", side_effect=fake_run_subproc),
        patch("app.services.media_cutter.validate_output_clip", side_effect=fake_validate),
    ):
        outcome = await render_scene_clip(
            scene=local_scene,
            output_path=tmp_path / "rendered.mp4",
            work_dir=tmp_path / "work",
            ffmpeg_bin="ffmpeg",
            ffprobe_bin="ffprobe",
            video_format="16:9",
            resolution_preset="720p",
            fps=30,
            safe_single_thread=False,
            encoder_session=enc_session,
        )
    assert outcome.real_clip_rendered is True
    assert outcome.encoder_used == "h264_nvenc"
    assert len(seen_cmds) == 2
    assert "-hwaccel" in seen_cmds[0]
    assert "-hwaccel" not in seen_cmds[1]
    assert enc_session.failures.get("h264_nvenc", 0) == 0

    # Parallel ExportManager test: peak concurrency == 2 on h264_nvenc, deterministic clip ordering
    store = ProjectStore(isolated_config)
    project_id = "proj_parallel"
    timeline = _make_timeline(project_id, scene_count=4)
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
        cache_key="v3|test",
        ffmpeg_version="ffmpeg 7.1",
        cpu="test:8cores",
        safe_single_thread=False,
        from_cache=False,
        benchmarked_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc),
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
    peak = 0

    async def fake_render_clip(*, scene: Scene, output_path: Path, **_kw: Any) -> ClipRenderOutcome:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mp4")
        active -= 1
        return ClipRenderOutcome(
            scene_id=scene.id,
            output_path=output_path,
            used_black_filler=False,
            real_clip_rendered=True,
            encoder_used="h264_nvenc",
            warnings=[],
            used_clip=scene.selected_clip,
            downloaded_path=None,
        )

    with patch("app.services.export_engine.render_scene_clip", side_effect=fake_render_clip):
        started = manager.start_export(project_id, ExportRequest(resolution_preset="720p", fps=30))
        task = manager._tasks[started.export_id]
        await task

    done_status = manager.get_export(started.export_id)
    assert done_status is not None
    assert done_status.status == "completed"
    assert peak == 2
    assert done_status.completed_clips == 4
    clip_paths = sorted(p.name for p in (Path(done_status.output_dir) / "clips").glob("*.mp4"))
    assert clip_paths == ["001.mp4", "002.mp4", "003.mp4", "004.mp4"]

    # Multi-process cancellation terminates all registered active processes
    class FakeProc:
        def __init__(self) -> None:
            self.returncode = None
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

    cancel_export_id = "exp_cancel_multi"
    cancel_status = ExportStatus(
        export_id=cancel_export_id,
        project_id="proj_cancel",
        project_name="Cancel Test",
        status="running",
        resolution_preset="720p",
        fps=30,
        total_clips=2,
        completed_clips=0,
        failed_clips=0,
        black_filler_count=0,
        progress_percent=10,
        eta_sec=None,
        eta_seconds=None,
        output_dir=str(store.export_output_dir(cancel_export_id)),
        artifacts=[],
        zip_ready=False,
        zip_path=None,
        warnings=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    store.save_export_status(cancel_status)
    p1, p2 = FakeProc(), FakeProc()
    manager._cancel_events[cancel_export_id] = asyncio.Event()
    manager._active_procs[cancel_export_id] = {p1, p2}  # type: ignore[assignment]
    res_cancel = manager.cancel_export(cancel_export_id)
    assert res_cancel is not None and res_cancel.status == "cancelled"
    assert p1.terminated is True and p2.terminated is True
    assert manager._cancel_events[cancel_export_id].is_set() is True
    _ = ExportCancelledError
