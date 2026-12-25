"""v1.0.1 regression suite: stage-aware EMA ETA, batched AI vision, chunked story/413, Pixabay reset recovery, and CUDA/NVENC readiness."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image

from app.config import AppConfig
from app.models.settings import (
    StoredAIProviderSlot,
    StoredPixabayKeySlot,
    StoredSettings,
)
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    SourceAttribution,
    TimedWord,
)
from app.services.eta import StageEtaTracker
from app.services.ffmpeg_probe import encoder_quality_args
from app.services.llm_router import GEMINI_503_BACKOFF_SECONDS, LLMRouter
from app.services.media_cutter import _build_image_command, _build_video_command
from app.services.pacing import PacedScene
from app.services.photo_providers import ProviderCircuitBreaker
from app.services.pixabay_provider import fetch_pixabay_payload_with_failover
from app.services.story import (
    StoryService,
    _StoryThemeResponse,
    extract_local_visual_queries,
)
from app.services.transcription import FasterWhisperTranscriber
from app.services.visual_judge import VisualJudge
from tests.conftest import build_fake_whisper_segments, make_silent_wav_bytes


def test_stage_eta_tracker_warmup_monotonic_decrease_pause_exclusion_and_completion() -> None:
    now = [100.0]
    tracker = StageEtaTracker(total_items=8, alpha=0.4, clock=lambda: now[0])

    assert tracker.eta_seconds() is None
    now[0] += 2.0
    assert tracker.record_completion(1) is None  # sample 1 < min_samples(3)
    now[0] += 2.0
    assert tracker.record_completion(1) is None  # sample 2 < min_samples(3)

    # Cooldown sleep must NOT inflate throughput / ETA!
    with tracker.paused():
        now[0] += 60.0

    now[0] += 2.0
    eta3 = tracker.record_completion(1)  # 5 items left * 2s/item = 10s
    assert eta3 is not None
    assert 9.5 <= eta3 <= 10.5

    now[0] += 2.0
    eta4 = tracker.record_completion(1)
    assert eta4 is not None and eta4 < eta3

    now[0] += 2.0
    eta5 = tracker.record_completion(1)
    assert eta5 is not None and eta5 < eta4

    # Remaining 3 items complete -> ETA returns 0.0
    now[0] += 6.0
    final_eta = tracker.record_completion(3)
    assert final_eta == 0.0


@pytest.mark.asyncio
async def test_batched_cloud_vision_full_mode_compresses_thumbnails_and_degrades_cleanly(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    large_png = tmp_path / "large_photo.png"
    Image.new("RGBA", (800, 450), color=(20, 80, 180, 220)).save(large_png, format="PNG")

    scenes: list[PacedScene] = []
    plans: dict[str, Any] = {}
    pools: dict[str, list[MediaClip]] = {}

    from app.services.story import SceneVisualPlan

    for idx in range(6):
        sid = f"scene_{idx+1:03d}"
        scenes.append(
            PacedScene(
                id=sid,
                index=idx,
                start_sec=float(idx * 3),
                end_sec=float((idx + 1) * 3),
                duration_sec=3.0,
                is_hook=(idx == 0),
                spoken_line=f"Spacecraft flying past Jupiter scene {idx + 1}.",
                words=[TimedWord(word="Spacecraft", start_sec=float(idx * 3), end_sec=float(idx * 3 + 0.5))],
            )
        )
        plans[sid] = SceneVisualPlan(
            scene_id=sid,
            visual_query="spacecraft jupiter deep space",
            visual_keywords=["spacecraft", "jupiter", "space"],
            source="gemini",
        )
        pools[sid] = [
            MediaClip(
                id=f"pixabay:{900 + idx}",
                provider="pixabay",
                provider_id=str(900 + idx),
                media_type="video",
                title="spacecraft jupiter cosmos",
                video_url=f"https://cdn.example.com/{900+idx}.mp4",
                thumbnail_url=large_png.as_uri(),
                duration_sec=8.0,
                trim_start_sec=0.0,
                width=1920,
                height=1080,
                aspect_ratio=1.7778,
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="pixabay",
                    creator_name="SpaceCam",
                    source_url=f"https://pixabay.com/{900+idx}",
                    license="Pixabay License",
                ),
            )
        ]

    vision_calls: list[list[tuple[str, tuple[int, int]]]] = []

    class FakeModels:
        def generate_content(self, *, contents: Any, **_kw: Any) -> Any:
            batch_images: list[tuple[str, tuple[int, int]]] = []
            for part in contents:
                inline = getattr(part, "inline_data", None)
                if inline is not None:
                    raw = inline.data
                    with Image.open(io.BytesIO(raw)) as im:
                        batch_images.append((str(inline.mime_type), im.size))
            vision_calls.append(batch_images)
            candidates = [
                {
                    "index": i + 1,
                    "visual_score": 0.92 if (len(vision_calls) == 1 and i > 0) else 0.12,
                    "is_relevant": not (len(vision_calls) == 1 and i == 0),
                    "reject_reason": "Off-theme panda" if (len(vision_calls) == 1 and i == 0) else None,
                }
                for i in range(len(batch_images))
            ]
            return SimpleNamespace(text=json.dumps({"candidates": candidates}))

    router = LLMRouter(
        isolated_config,
        gemini_client_factory=lambda _k: SimpleNamespace(models=FakeModels()),
    )
    settings_full = StoredSettings(
        ai_providers=[
            StoredAIProviderSlot(
                id="gemini_1",
                name="Google Gemini #1",
                provider="gemini",
                enabled=True,
                priority=1,
                api_key="gem_vision_key",
            )
        ],
        visual_scoring_mode="full",
        ai_clip_verification=True,
    )
    session = router.new_session(settings_full)
    judge = VisualJudge(vision_batch_scenes=4)
    progress_events: list[tuple[int, int, float | None]] = []

    res = await judge.score_candidates(
        mode="full",
        scenes=scenes,
        visual_plans=plans,
        pools_by_scene_id=pools,
        video_format="16:9",
        story_theme="outer space exploration",
        router_session=session,
        progress_callback=lambda c, t, eta, _m: progress_events.append((c, t, eta)),
    )

    assert res.effective_mode == "full"
    # 6 scenes with batch size 4 -> 2 batched multimodal calls (not 6!)
    assert len(vision_calls) == 2
    assert len(vision_calls[0]) == 4
    assert len(vision_calls[1]) == 2
    for mime, (w, _h) in [img for call in vision_calls for img in call]:
        assert mime == "image/jpeg"
        assert w <= 320

    # Rejected candidate on scene_001 is capped <= 0.25 while accepted scene_002 passes high
    assert res.pools_by_scene_id["scene_001"][0].match_score <= 0.25
    assert res.pools_by_scene_id["scene_002"][0].match_score >= 0.80
    assert progress_events[-1][:2] == (6, 6)
    assert progress_events[-1][2] == 0.0

    # When no vision slot or local weights exist, full degrades cleanly to lite
    degraded = await judge.score_candidates(
        mode="full",
        scenes=scenes[:2],
        visual_plans={k: plans[k] for k in ("scene_001", "scene_002")},
        pools_by_scene_id={k: pools[k] for k in ("scene_001", "scene_002")},
        video_format="16:9",
        router_session=None,
    )
    assert degraded.effective_mode == "lite"
    assert any("degraded gracefully to lite mode" in w for w in degraded.warnings)


@pytest.mark.asyncio
async def test_chunked_story_understanding_and_413_dynamic_halving(
    isolated_config: AppConfig,
) -> None:
    scenes: list[PacedScene] = [
        PacedScene(
            id=f"scene_{i+1:03d}",
            index=i,
            start_sec=float(i * 3),
            end_sec=float((i + 1) * 3),
            duration_sec=3.0,
            is_hook=(i < 5),
            spoken_line=f"Rockets launching into deep space orbit chapter {i + 1}.",
            words=[TimedWord(word="Rockets", start_sec=float(i * 3), end_sec=float(i * 3 + 0.5))],
        )
        for i in range(60)
    ]

    recorded_batches: list[list[str]] = []
    injected_413_once = False

    class FakeModels:
        def generate_content(self, *, contents: str, **_kw: Any) -> Any:
            nonlocal injected_413_once
            if "Sampled script overview:" in contents:
                return SimpleNamespace(text=json.dumps({"story_theme": "deep space exploration"}))

            marker = "Scenes JSON"
            json_start = contents.find("[", contents.find(marker))
            scene_items = json.loads(contents[json_start:])
            scene_ids = [item["scene_id"] for item in scene_items]
            recorded_batches.append(scene_ids)

            if len(scene_ids) == 28 and not injected_413_once:
                injected_413_once = True
                req = httpx.Request("POST", "https://example.com")
                raise httpx.HTTPStatusError(
                    "413 Payload Too Large",
                    request=req,
                    response=httpx.Response(413, request=req),
                )

            return SimpleNamespace(
                text=json.dumps(
                    {
                        "story_theme": "deep space exploration",
                        "scenes": [
                            {
                                "scene_id": sid,
                                "visual_query": "rocket launching space",
                                "visual_keywords": ["rocket", "space", "orbit"],
                                "fallback_query": "deep space stars",
                                "preferred_media_type": "video",
                                "prefers_real_photo": False,
                            }
                            for sid in scene_ids
                        ],
                    }
                )
            )

    router = LLMRouter(
        isolated_config,
        gemini_client_factory=lambda _k: SimpleNamespace(models=FakeModels()),
    )
    service = StoryService(isolated_config, llm_router=router)
    stored = StoredSettings(
        ai_providers=[
            StoredAIProviderSlot(
                id="gemini_1",
                name="Google Gemini #1",
                provider="gemini",
                enabled=True,
                priority=1,
                api_key="gem_chunk_key",
            )
        ]
    )
    session = router.new_session(stored)
    progress_calls: list[tuple[int, int, float | None]] = []

    res = await service.generate_visual_queries(
        " ".join(s.spoken_line for s in scenes),
        scenes,
        GenerationSettings(),
        stored,
        router_session=session,
        progress_callback=lambda c, t, eta, _m: progress_calls.append((c, t, eta)),
        batch_size=28,
    )

    assert res.story_engine == "gemini"
    assert res.story_theme == "deep space exploration"
    assert len(res.plans_by_scene_id) == 60
    assert all(plan.source == "gemini" for plan in res.plans_by_scene_id.values())
    # Never cooled down slot on 413; dynamically halved 28 -> 14
    assert "gemini_1" not in session.cooled_down_slots
    assert [len(b) for b in recorded_batches] == [28, 14, 14, 14, 14, 4]
    # Warm-up suppresses ETA on first completed batch, then emits numeric decreasing ETA
    assert progress_calls[0][2] is None
    assert progress_calls[-1][:2] == (60, 60)
    assert progress_calls[-1][2] == 0.0


@pytest.mark.asyncio
async def test_llm_router_503_backoff_60s_cooldown_and_think_block_retry(
    isolated_config: AppConfig,
) -> None:
    now = [0.0]
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    # 1. Gemini 503 retries twice with (2s, 5s) backoff before succeeding
    gemini_calls = 0

    class Retry503Models:
        def generate_content(self, **_kw: Any) -> Any:
            nonlocal gemini_calls
            gemini_calls += 1
            if gemini_calls <= 2:
                raise RuntimeError("503 UNAVAILABLE: overloaded")
            return SimpleNamespace(text=json.dumps({"story_theme": "solar energy transition"}))

    # 2. OpenRouter empty first content -> concise retry strips <think> block cleanly
    or_calls = 0

    def openai_handler(request: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        if or_calls == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "<think>still thinking</think>"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '<think>reasoning trace</think>\n{"story_theme": "quantum computing physics"}'
                        }
                    }
                ]
            },
        )

    router = LLMRouter(
        isolated_config,
        gemini_client_factory=lambda _k: SimpleNamespace(models=Retry503Models()),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)),
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        slot_cooldown_sec=60.0,
    )
    stored = StoredSettings(
        ai_providers=[
            StoredAIProviderSlot(
                id="gemini_1",
                name="Google Gemini #1",
                provider="gemini",
                enabled=True,
                priority=1,
                api_key="gem_503_key",
            ),
            StoredAIProviderSlot(
                id="openrouter",
                name="OpenRouter",
                provider="openrouter",
                enabled=True,
                priority=2,
                api_key="or_key",
            ),
        ]
    )
    session = router.new_session(stored)

    res, slot_id, _prov, _mod = await session.generate_json(
        prompt="Determine story theme",
        response_model=_StoryThemeResponse,
    )
    assert slot_id == "gemini_1"
    assert res.story_theme == "solar energy transition"
    assert sleeps == list(GEMINI_503_BACKOFF_SECONDS)
    assert not session.is_slot_cooling_down("gemini_1")

    # Bounded 60s cooldown automatically expires after 60s
    gemini_slot = stored.ai_providers[0]
    session.mark_cooldown(gemini_slot, "HTTP 429 quota")
    assert session.is_slot_cooling_down("gemini_1") is True
    now[0] += 61.0
    assert session.is_slot_cooling_down("gemini_1") is False

    # Verify OpenRouter <think> stripping + retry when Gemini slot temporarily cooled down
    session.mark_cooldown(gemini_slot, "temp skip")
    or_res, or_slot_id, _or_prov, _or_mod = await session.generate_json(
        prompt="Determine story theme",
        response_model=_StoryThemeResponse,
    )
    assert or_slot_id == "openrouter"
    assert or_res.story_theme == "quantum computing physics"
    assert or_calls == 2


def test_local_fallback_filters_numeric_statistical_and_filler_words() -> None:
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            is_hook=True,
            spoken_line=(
                "Around 80 percent of billion dollar unprecedented companies say people really "
                "first saw solar microgrids over ten years and hundred thousand times."
            ),
            words=[],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=4.0,
            end_sec=8.0,
            duration_sec=4.0,
            is_hook=False,
            spoken_line="Modern solar microgrids power rural clinics reliably every single night.",
            words=[],
        ),
    ]
    transcript = " ".join(s.spoken_line for s in scenes)
    plans, theme = extract_local_visual_queries(transcript, scenes)

    banned = {
        "percent",
        "billion",
        "million",
        "thousand",
        "hundred",
        "unprecedented",
        "first",
        "second",
        "third",
        "really",
        "actually",
        "basically",
        "just",
        "people",
        "things",
        "years",
        "times",
        "80",
    }
    theme_words = set(theme.lower().split())
    assert theme_words.isdisjoint(banned)
    assert "solar" in theme_words or "microgrids" in theme_words
    for plan in plans.values():
        assert set(plan.visual_query.lower().split()).isdisjoint(banned)


@pytest.mark.asyncio
async def test_pixabay_rate_limit_window_reset_waits_and_resumes_without_disabling() -> None:
    now = [10.0]
    sleeps: list[float] = []
    wait_events: list[str] = []
    resumed = False
    calls = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        key = request.url.params.get("key")
        if key == "bad_key":
            return httpx.Response(401, json={"error": "invalid"})
        if calls == 2:
            # First live hit on good_key returns 429 with X-RateLimit-Reset=90 (capped to 65.0s)
            return httpx.Response(
                429,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "90"},
                json={"error": "rate limit"},
            )
        return httpx.Response(200, headers={"X-RateLimit-Remaining": "99"}, json={"hits": [{"id": 777}]})

    slots = [
        StoredPixabayKeySlot(id="pixabay_1", name="Pixabay #1", enabled=True, priority=1, api_key="bad_key"),
        StoredPixabayKeySlot(id="pixabay_2", name="Pixabay #2", enabled=True, priority=2, api_key="good_key"),
    ]
    cooled: set[str] = set()
    perm_disabled: set[str] = set()
    reset_at: dict[str, float] = {}
    warnings: list[str] = []

    def _on_wait(msg: str) -> None:
        wait_events.append(msg)

    def _on_resume() -> None:
        nonlocal resumed
        resumed = True

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        payload = await fetch_pixabay_payload_with_failover(
            client=client,
            semaphore=asyncio.Semaphore(2),
            slots=slots,
            cooled_slot_ids=cooled,
            query="solar panel array",
            sleep_fn=fake_sleep,
            max_attempts=3,
            circuit_breaker=ProviderCircuitBreaker(),
            warnings=warnings,
            slot_reset_at=reset_at,
            permanent_disabled_slot_ids=perm_disabled,
            on_rate_limit_wait=_on_wait,
            on_rate_limit_resume=_on_resume,
            clock_fn=lambda: now[0],
            max_reset_wait_sec=65.0,
        )

    assert payload == {"hits": [{"id": 777}]}
    assert "pixabay_1" in perm_disabled
    assert "pixabay_2" not in perm_disabled
    assert sleeps == [65.0]
    assert wait_events == ["Waiting for Pixabay rate limit window to reset..."]
    assert resumed is True


def test_cuda_auto_fallback_to_cpu_and_nvenc_command_ordering(
    isolated_config: AppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio_path = tmp_path / "voice.wav"
    audio_path.write_bytes(make_silent_wav_bytes(duration_sec=2.0))

    monkeypatch.setattr("app.config.is_cuda_available", lambda: True)
    monkeypatch.setattr("app.config.preferred_cuda_compute_type", lambda: "int8_float16")

    seen_attempts: list[tuple[str, str]] = []

    class RuntimeFailOnCudaModel:
        def __init__(self, device: str) -> None:
            self._device = device

        def transcribe(self, _path: str, **_kw: Any):
            if self._device == "cuda":
                raise RuntimeError("cublas64_12.dll not found")
            return build_fake_whisper_segments(
                [("Hello", 0.0, 0.5, 0.99), ("world", 0.6, 1.2, 0.96)],
                duration=2.0,
                language="en",
            )

    def factory(_model: str, *, device: str, compute_type: str, cpu_threads: int) -> Any:
        _ = cpu_threads
        seen_attempts.append((device, compute_type))
        if device == "cuda" and compute_type == "int8_float16":
            raise RuntimeError("int8_float16 init failed")
        return RuntimeFailOnCudaModel(device)

    transcriber = FasterWhisperTranscriber(isolated_config, model_factory=factory)
    result = transcriber.transcribe(audio_path)

    assert seen_attempts == [
        ("cuda", "int8_float16"),
        ("cuda", "int8"),
        ("cuda", "float16"),
        ("cpu", "int8"),
    ]
    assert transcriber.runtime_config.device == "cpu"
    assert transcriber.runtime_config.compute_type == "int8"
    assert len(result.words) == 2
    assert any("cpu (int8)" in w for w in result.warnings)

    # Verify h264_nvenc command puts -c:v h264_nvenc before Turing encoder quality flags
    nvenc_args = encoder_quality_args("h264_nvenc")
    assert nvenc_args == [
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

    clip = MediaClip(
        id="coverr:1",
        provider="coverr",
        provider_id="1",
        media_type="video",
        title="clip",
        video_url="https://cdn.coverr.co/1.mp4",
        thumbnail_url="https://cdn.coverr.co/1.jpg",
        duration_sec=8.0,
        trim_start_sec=0.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.9,
        attribution=SourceAttribution(
            provider="coverr",
            creator_name="Creator",
            source_url="https://coverr.co/1",
            license="Coverr License",
        ),
    )
    vid_cmd = _build_video_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        clip=clip,
        scene_duration_sec=2.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
    )
    img_cmd = _build_image_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.png",
        output_path=tmp_path / "out_img.mp4",
        scene_duration_sec=2.0,
        width=1920,
        height=1080,
        fps=30,
        encoder="h264_nvenc",
        safe_single_thread=False,
    )
    for cmd in (vid_cmd, img_cmd):
        cv_idx = cmd.index("-c:v")
        preset_idx = cmd.index("-preset")
        assert cmd[cv_idx + 1] == "h264_nvenc"
        assert cv_idx < preset_idx
