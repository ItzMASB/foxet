"""Comprehensive Milestone A tests (isolated tmp_path + real FFmpeg/FFprobe + Pillow)."""

from __future__ import annotations

import json
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import av
import httpx
import jsonschema
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.main import create_app
from app.models.settings import (
    PacingSections,
    StoredAIProviderSlot,
    StoredSettings,
)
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
from app.services.coverr_provider import CoverrQuotaExceededError, normalize_coverr_results, search_coverr
from app.services.ffmpeg_probe import (
    EncoderSession,
    build_subprocess_kwargs,
    probe_ffmpeg_health,
    resolve_ffmpeg_binaries,
)
from app.services.llm_router import LLMRouter, VisionImageInput
from app.services.media_cutter import (
    _build_image_command,
    preprocess_image_to_rgb_png,
    render_scene_clip,
)
from app.services.media_search import MediaSearchService
from app.services.pacing import PacedScene, pace_words_into_scenes
from app.services.photo_providers import (
    normalize_europeana_results,
    normalize_nasa_results,
    normalize_openverse_results,
    normalize_smithsonian_results,
    search_nasa,
    search_openverse,
)
from app.services.story import SceneVisualPlan, StoryService, extract_local_visual_queries
from app.services.visual_judge import VisualJudge, compute_lite_match_score
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore
from tests.conftest import make_silent_wav_bytes

REPO_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "timeline.schema.json"


def _ffprobe_info(clip_path: Path) -> tuple[str, str, int, int, float]:
    _, ffprobe_bin = resolve_ffmpeg_binaries()
    out = subprocess.check_output(
        [
            ffprobe_bin or "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height",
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
        stream["pix_fmt"],
        int(stream["width"]),
        int(stream["height"]),
        duration,
    )


def test_av_version_pinned_and_pillow_available() -> None:
    major = int(av.__version__.split(".")[0])
    assert 11 <= major < 19
    assert hasattr(Image, "open")


def test_settings_migration_test_ai_endpoint_and_diagnostics_scrubbing(
    isolated_config: AppConfig,
) -> None:
    # Seed legacy config.json with optional pexels_api_key + gemini_api_key + gemini_model.
    isolated_config.config_file.write_text(
        json.dumps(
            {
                "pexels_api_key": "OPTIONAL_PX_SAVED_1122",
                "gemini_api_key": "LEGACY_GEMINI_KEY_4455",
                "gemini_model": "gemini-4-hydrogen",
                "pixabay_api_key": "PB_SAVED_KEY_9988",
            }
        ),
        encoding="utf-8",
    )
    store = SettingsStore(isolated_config)
    loaded = store.load()
    assert loaded.pexels_api_key == "OPTIONAL_PX_SAVED_1122"
    g1 = loaded.get_slot("gemini_1")
    assert g1 is not None and g1.api_key == "LEGACY_GEMINI_KEY_4455"
    assert g1.model == "gemini-4-hydrogen"
    assert len(loaded.ai_providers) == 7

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"ok": true}'}}]},
            )
        if request.url.host == "openrouter.ai":
            # Simulate network/error string mentioning submitted key — endpoint must scrub key to ***
            raise RuntimeError("Upstream rejected key OR_SECRET_99999 during handshake")
        raise AssertionError(f"Unexpected host {request.url.host}")

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(isolated_config, llm_router=LLMRouter(isolated_config, http_client=async_client))

    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Save 7 slots & archive keys cleanly
        raw_coverr = "CV_SECRET_111111"
        raw_smith = "SI_SECRET_222222"
        raw_euro = "EU_SECRET_333333"
        raw_or = "OR_SECRET_99999"
        raw_groq = "GQ_SECRET_88888"
        raw_g2 = "G2_SECRET_77777"

        upd = client.put(
            "/api/settings",
            json={
                "coverr_api_key": raw_coverr,
                "smithsonian_api_key": raw_smith,
                "europeana_api_key": raw_euro,
                "enable_real_photos": True,
                "ai_clip_verification": True,
                "pacing_sections": {
                    "best_until_min": 1.5,
                    "better_until_min": 4.0,
                    "good_until_min": 8.0,
                },
                "ai_providers": [
                    {"id": "gemini_2", "api_key": raw_g2, "enabled": True, "priority": 2},
                    {"id": "openrouter", "api_key": raw_or, "enabled": True, "priority": 5},
                    {"id": "groq", "api_key": raw_groq, "enabled": True, "priority": 6},
                ],
            },
        )
        assert upd.status_code == 200
        for secret in (
            raw_coverr,
            raw_smith,
            raw_euro,
            raw_or,
            raw_groq,
            raw_g2,
            "OPTIONAL_PX_SAVED_1122",
            "LEGACY_GEMINI_KEY_4455",
        ):
            assert secret not in upd.text

        # Test live connectivity check on groq (ok=True)
        test_ok = client.post("/api/settings/test-ai/groq", json={})
        assert test_ok.status_code == 200
        assert test_ok.json()["ok"] is True
        assert test_ok.json()["model"] == "llama-3.3-70b-versatile"
        assert raw_groq not in test_ok.text

        # Test failing check on openrouter scrubs unsaved submitted secret too!
        test_bad = client.post(
            "/api/settings/test-ai/openrouter",
            json={"api_key": raw_or, "model": "openrouter/free"},
        )
        assert test_bad.status_code == 200
        assert test_bad.json()["ok"] is False
        assert raw_or not in test_bad.text
        assert "***" in test_bad.json()["message"]

        # Unknown slot -> 404
        assert client.post("/api/settings/test-ai/does_not_exist").status_code == 404

        # Diagnostics must NEVER leak any of the 7 AI slot keys or stock/archive keys or wskey= query params
        proj_store = ProjectStore(isolated_config)
        now = datetime.now(timezone.utc)
        from app.models.jobs import JobStatus, JobStepProgress

        proj_store.save_job(
            JobStatus(
                job_id="job_sec_check",
                project_id="proj_sec",
                project_name="Sec",
                status="failed",
                progress_percent=50,
                message="Err",
                steps=[JobStepProgress(name="transcribing", label="T", status="completed")],
                settings=GenerationSettings(),
                audio_filename="a.wav",
                created_at=now,
                updated_at=now,
                error=f"Europeana wskey={raw_euro} & Smithsonian api_key={raw_smith} failed with {raw_groq} and {raw_g2}",
            )
        )
        diag = client.get("/api/system/diagnostics")
        assert diag.status_code == 200
        for secret in (
            raw_coverr,
            raw_smith,
            raw_euro,
            raw_or,
            raw_groq,
            raw_g2,
            "OPTIONAL_PX_SAVED_1122",
            "LEGACY_GEMINI_KEY_4455",
            "PB_SAVED_KEY_9988",
        ):
            assert secret not in diag.text
        diag_data = diag.json()
        assert diag_data["settings_summary"]["pexels_configured"] is True
        assert diag_data["settings_summary"]["smithsonian_configured"] is True
        assert diag_data["settings_summary"]["europeana_configured"] is True
        assert diag_data["settings_summary"]["coverr_configured"] is True
        assert diag_data["settings_summary"]["ai_providers_configured"] >= 4


@pytest.mark.asyncio
async def test_llm_router_failover_groq_discovery_and_vision_skip_without_cooldown(
    isolated_config: AppConfig,
) -> None:
    seen_calls: list[str] = []

    class DummyResponseModel(SimpleNamespace):
        pass

    from pydantic import BaseModel

    class TinyResult(BaseModel):
        answer: str

    def fake_gemini_factory(api_key: str):
        class FakeModels:
            def generate_content(self, **_kw):
                seen_calls.append(f"gemini:{api_key}")
                if api_key == "gem1_429":
                    raise RuntimeError("429 Resource Exhausted quota")
                if api_key == "gem2_401":
                    raise RuntimeError("401 Invalid API key")
                return SimpleNamespace(text='{"answer": "vision_ok"}')

        return SimpleNamespace(models=FakeModels())

    def http_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_calls.append(f"http:{request.method}:{request.url.host}{request.url.path}")
        if request.url.host == "openrouter.ai":
            return httpx.Response(500, json={"error": "upstream outage"})
        if request.url.host == "api.groq.com" and request.url.path == "/openai/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if body["model"] == "llama-3.3-70b-versatile":
                return httpx.Response(404, json={"error": "model_not_found"})
            if body["model"] == "llama-3.1-8b-instant":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": '{"answer": "groq_fallback_ok"}'}}]},
                )
        if request.url.host == "api.groq.com" and request.url.path == "/openai/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "allam-2-7b"},
                        {"id": "whisper-large-v3"},
                        {"id": "llama-3.1-8b-instant"},
                    ]
                },
            )
        if request.url.host == "127.0.0.1" and request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
        if request.url.host == "127.0.0.1" and request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": '{"answer": "ollama_ok"}'}})
        raise AssertionError(f"Unexpected HTTP call: {url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as client:
        router = LLMRouter(
            isolated_config,
            http_client=client,
            gemini_client_factory=fake_gemini_factory,
        )

        # Part A: Full text failover chain (gem1 429 -> gem2 401 -> openrouter 500 -> groq 404 model discovery -> success)
        settings_a = StoredSettings(
            ai_providers=[
                StoredAIProviderSlot(id="gemini_1", name="G1", provider="gemini", enabled=True, priority=1, api_key="gem1_429"),
                StoredAIProviderSlot(id="gemini_2", name="G2", provider="gemini", enabled=True, priority=2, api_key="gem2_401"),
                StoredAIProviderSlot(id="gemini_3", name="G3", provider="gemini", enabled=False, priority=3),
                StoredAIProviderSlot(id="gemini_4", name="G4", provider="gemini", enabled=False, priority=4),
                StoredAIProviderSlot(id="openrouter", name="OR", provider="openrouter", enabled=True, priority=5, api_key="or_k"),
                StoredAIProviderSlot(id="groq", name="Groq", provider="groq", enabled=True, priority=6, api_key="gq_k"),
                StoredAIProviderSlot(id="ollama", name="Ollama", provider="ollama", enabled=True, priority=7),
            ]
        )
        session_a = router.new_session(settings_a)
        parsed, slot_id, provider, used_model = await session_a.generate_json(
            prompt="Say hi",
            response_model=TinyResult,
        )
        assert parsed.answer == "groq_fallback_ok"
        assert slot_id == "groq"
        assert provider == "groq"
        assert used_model == "llama-3.1-8b-instant"
        assert {"gemini_1", "gemini_2", "openrouter"} <= set(session_a.cooled_down_slots.keys())

        # Part B: Capability-aware vision routing skips Groq text-only WITHOUT putting Groq into cooldown!
        seen_calls.clear()
        settings_b = StoredSettings(
            ai_providers=[
                StoredAIProviderSlot(id="groq", name="Groq", provider="groq", enabled=True, priority=1, api_key="gq_k"),
                StoredAIProviderSlot(id="gemini_1", name="G1", provider="gemini", enabled=True, priority=2, api_key="gem_ok"),
                StoredAIProviderSlot(id="gemini_2", name="G2", provider="gemini", enabled=False, priority=3),
                StoredAIProviderSlot(id="gemini_3", name="G3", provider="gemini", enabled=False, priority=4),
                StoredAIProviderSlot(id="gemini_4", name="G4", provider="gemini", enabled=False, priority=5),
                StoredAIProviderSlot(id="openrouter", name="OR", provider="openrouter", enabled=False, priority=6),
                StoredAIProviderSlot(id="ollama", name="Ollama", provider="ollama", enabled=False, priority=7),
            ]
        )
        session_b = router.new_session(settings_b)
        vis_parsed, vis_slot, vis_prov, _ = await session_b.generate_vision_json(
            prompt="Check image",
            images=[VisionImageInput(data=b"fakejpg", mime_type="image/jpeg")],
            response_model=TinyResult,
        )
        assert vis_parsed.answer == "vision_ok"
        assert vis_slot == "gemini_1"
        assert vis_prov == "gemini"
        assert not any("api.groq.com" in c for c in seen_calls)
        assert "groq" not in session_b.cooled_down_slots

        # Verify Groq immediately executes subsequent text query cleanly in the SAME session!
        txt_parsed, txt_slot, _, _ = await session_b.generate_json(
            prompt="Text query",
            response_model=TinyResult,
        )
        assert txt_parsed.answer == "groq_fallback_ok"
        assert txt_slot == "groq"


@pytest.mark.asyncio
async def test_coverr_search_filters_429_pause_and_refresh_credits(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    payload = {
        "hits": [
            {
                "id": "free_ok",
                "title": "Mountain waterfall nature",
                "duration": 9,
                "max_width": 1920,
                "max_height": 1080,
                "is_premium": False,
                "is_ai_generated": False,
                "urls": {"mp4": "https://cdn.coverr.co/old.mp4", "mp4_download": "https://cdn.coverr.co/old_dl.mp4"},
            },
            {
                "id": "prem_skip",
                "title": "Premium footage",
                "duration": 9,
                "max_width": 1920,
                "max_height": 1080,
                "is_premium": True,
                "is_ai_generated": False,
                "urls": {"mp4": "https://cdn.coverr.co/prem.mp4"},
            },
            {
                "id": "ai_skip",
                "title": "AI clip",
                "duration": 9,
                "max_width": 1920,
                "max_height": 1080,
                "is_premium": False,
                "is_ai_generated": True,
                "urls": {"mp4": "https://cdn.coverr.co/ai.mp4"},
            },
        ]
    }
    clips = normalize_coverr_results(payload)
    assert [c.provider_id for c in clips] == ["free_ok"]
    assert clips[0].attribution.license == "Coverr License"

    # Verify 9:16 filter param & 429 CoverrQuotaExceededError
    captured_params: dict[str, str] = {}

    async def noop_sleep(_s: float) -> None:
        return None

    def coverr_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "cv_secret"
        captured_params.update(dict(request.url.params))
        return httpx.Response(429, json={"error": "rate limit"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(coverr_handler)) as client:
        with pytest.raises(CoverrQuotaExceededError):
            await search_coverr(
                client,
                __import__("asyncio").Semaphore(1),
                "cv_secret",
                "mountain river",
                "9:16",
                noop_sleep,
            )
    assert captured_params["urls"] == "true"
    assert "-is_ai_generated:true" in captured_params["filter"]
    assert "is_vertical:true" in captured_params["filter"]

    # End-to-end export refreshes expired Coverr signed download URL via ?urls=true and writes Coverr notice to CREDITS.txt.
    fresh_video = tmp_path / "fresh_coverr.mp4"
    ffmpeg_bin, _ = resolve_ffmpeg_binaries()
    subprocess.run(
        [
            ffmpeg_bin or "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(fresh_video),
        ],
        check=True,
        **build_subprocess_kwargs(),
    )
    video_bytes = fresh_video.read_bytes()

    refresh_urls_seen: list[str] = []

    def export_http_handler(request: httpx.Request) -> httpx.Response:
        refresh_urls_seen.append(str(request.url))
        if request.url.host == "api.coverr.co" and request.url.path == "/videos/cv_77":
            assert request.url.params.get("urls") == "true"
            assert request.headers.get("x-api-key") == "cv_live_key"
            return httpx.Response(
                200,
                json={"id": "cv_77", "urls": {"mp4_download": "https://cdn.coverr.co/refreshed_77.mp4"}},
            )
        if request.url.host == "cdn.coverr.co" and request.url.path == "/refreshed_77.mp4":
            return httpx.Response(200, content=video_bytes)
        raise AssertionError(f"Unexpected export URL {request.url}")

    SettingsStore(isolated_config).save(StoredSettings(coverr_api_key="cv_live_key"))
    store = ProjectStore(isolated_config)
    proj_id = "proj_coverr_refresh"
    store.save_audio(proj_id, ".wav", make_silent_wav_bytes(1.2))
    now = datetime.now(timezone.utc)
    cv_clip = MediaClip(
        id="coverr:cv_77",
        provider="coverr",
        provider_id="cv_77",
        media_type="video",
        title="Fresh waterfall",
        video_url="https://invalid.example.invalid/expired_old.mp4",
        duration_sec=3.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.92,
        attribution=SourceAttribution(
            provider="coverr",
            creator_name="Coverr",
            source_url="https://coverr.co/videos/cv_77",
            license="Coverr License",
        ),
    )
    timeline = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id=proj_id,
            name="Coverr Refresh Demo",
            created_at=now,
            updated_at=now,
            audio=AudioSource(filename="voice.wav", path="source.wav", duration_sec=1.2),
            full_transcript="Waterfall flows.",
        ),
        settings=GenerationSettings(format="16:9", pace="balanced", hook="punchy_30s"),
        scenes=[
            Scene(
                id="scene_001",
                index=0,
                start_sec=0.0,
                end_sec=1.2,
                duration_sec=1.2,
                is_hook=True,
                spoken_line="Waterfall flows.",
                visual_query="mountain waterfall nature",
                fallback_query="nature water",
                visual_query_source="gemini",
                selected_clip=cv_clip,
                alternates=[],
                match_score=0.92,
                source_attribution=cv_clip.attribution,
            )
        ],
        metadata=TimelineMetadata(
            job_id="job_cv",
            whisper_model="base",
            story_theme="mountain nature",
            story_engine="gemini",
            visual_scoring_mode="lite",
            providers_queried=["coverr"],
        ),
    )
    store.save_timeline(proj_id, timeline)

    async with httpx.AsyncClient(transport=httpx.MockTransport(export_http_handler)) as exp_client:
        from app.services.export_engine import ExportManager

        manager = ExportManager(
            config=isolated_config,
            project_store=store,
            settings_store=SettingsStore(isolated_config),
            http_client=exp_client,
        )
        app = create_app(isolated_config, export_manager=manager)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            exp_id = client.post(
                f"/api/projects/{proj_id}/export",
                json={"resolution_preset": "360p", "fps": 24},
            ).json()["export"]["export_id"]
            deadline = time.monotonic() + 20.0
            final = {}
            while time.monotonic() < deadline:
                final = client.get(f"/api/exports/{exp_id}").json()
                if final["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.05)

            assert final["status"] == "completed", final
            out_dir = Path(final["output_dir"])
            assert (out_dir / "clips" / "001.mp4").exists()
            assert (out_dir / "audio" / "voice.wav").exists()
            credits_txt = (out_dir / "CREDITS.txt").read_text(encoding="utf-8")
            assert "Videos by Coverr (coverr.co)" in credits_txt
            assert any("api.coverr.co/videos/cv_77?urls=true" in u for u in refresh_urls_seen)

            zip_res = client.post(f"/api/exports/{exp_id}/zip")
            assert zip_res.status_code == 200
            with zipfile.ZipFile(zip_res.json()["zip_path"], "r") as zf:
                assert set(zf.namelist()) == {
                    "clips/001.mp4",
                    "audio/voice.wav",
                    "CREDITS.txt",
                    "captions.srt",
                    "timeline.fcpxml",
                }


def test_smithsonian_europeana_openverse_nasa_and_pixabay_filters() -> None:
    # Smithsonian CC0 accept + non-CC0 reject
    si_clips = normalize_smithsonian_results(
        {
            "response": {
                "rows": [
                    {
                        "id": "si_cc0",
                        "title": "Wright Flyer historical photograph",
                        "content": {
                            "descriptiveNonRepeating": {
                                "record_link": "https://www.si.edu/object/si_cc0",
                                "online_media": {
                                    "media": [
                                        {
                                            "type": "Images",
                                            "usage": {"access": "CC0"},
                                            "content": "https://ids.si.edu/si_cc0_full.jpg",
                                            "thumbnail": "https://ids.si.edu/si_cc0_thumb.jpg",
                                            "resources": [{"url": "https://ids.si.edu/si_cc0_hi.jpg", "width": 2000, "height": 1300}],
                                        }
                                    ]
                                },
                            }
                        },
                    },
                    {
                        "id": "si_restricted",
                        "title": "Restricted museum work",
                        "content": {
                            "descriptiveNonRepeating": {
                                "online_media": {
                                    "media": [
                                        {
                                            "type": "Images",
                                            "usage": {"access": "Usage conditions apply"},
                                            "content": "https://ids.si.edu/bad.jpg",
                                        }
                                    ]
                                }
                            }
                        },
                    },
                ]
            }
        }
    )
    assert [c.id for c in si_clips] == ["smithsonian:si_cc0"]
    assert si_clips[0].image_url == "https://ids.si.edu/si_cc0_hi.jpg"
    assert si_clips[0].attribution.license == "CC0 1.0"

    # Europeana open accept + NC / InC reject
    eu_clips = normalize_europeana_results(
        {
            "items": [
                {
                    "id": "/eu/1",
                    "title": ["Historic Eiffel Tower construction"],
                    "rights": ["http://creativecommons.org/licenses/by/4.0/"],
                    "edmIsShownBy": ["https://eu.example.org/eiffel.jpg"],
                    "edmPreview": ["https://eu.example.org/eiffel_prev.jpg"],
                    "dcCreator": ["Gustave Archive"],
                    "guid": "https://www.europeana.eu/item/eu/1",
                },
                {
                    "id": "/eu/nc",
                    "title": ["NC item"],
                    "rights": ["http://creativecommons.org/licenses/by-nc/4.0/"],
                    "edmIsShownBy": ["https://eu.example.org/nc.jpg"],
                },
                {
                    "id": "/eu/inc",
                    "title": ["In Copyright"],
                    "rights": ["http://rightsstatements.org/vocab/InC/1.0/"],
                    "edmIsShownBy": ["https://eu.example.org/inc.jpg"],
                },
            ]
        }
    )
    assert [c.id for c in eu_clips] == ["europeana:eu/1"]

    # Openverse junk filter rejects LEGO/toy/cartoon/sculpture
    ov_clips = normalize_openverse_results(
        {
            "results": [
                {
                    "id": "ov_good",
                    "title": "Saturn rings telescope",
                    "url": "https://cdn.example/saturn.jpg",
                    "license": "cc0",
                    "width": 1600,
                    "height": 900,
                },
                {
                    "id": "ov_lego",
                    "title": "LEGO toy spacecraft model",
                    "url": "https://cdn.example/lego.jpg",
                    "license": "cc0",
                    "width": 1600,
                    "height": 900,
                },
                {
                    "id": "ov_draw",
                    "title": "Planet cartoon illustration",
                    "url": "https://cdn.example/draw.jpg",
                    "license": "cc0",
                    "width": 1600,
                    "height": 900,
                },
            ]
        }
    )
    assert [c.id for c in ov_clips] == ["openverse:ov_good"]

    # NASA PR/ceremony filter rejects Stennis/briefing/speaks unless allow_event_photos=True
    nasa_payload = {
        "collection": {
            "items": [
                {
                    "data": [
                        {
                            "nasa_id": "PR_CEREMONY",
                            "title": "Center Director speaks at Stennis award ceremony audience briefing",
                        }
                    ],
                    "links": [{"href": "https://images-assets.nasa.gov/pr.jpg", "render": "image", "width": 1920, "height": 1080}],
                },
                {
                    "data": [
                        {
                            "nasa_id": "SATURN_REAL",
                            "title": "Cassini spacecraft view of Saturn rings",
                        }
                    ],
                    "links": [{"href": "https://images-assets.nasa.gov/saturn.jpg", "render": "image", "width": 1920, "height": 1080}],
                },
            ]
        }
    }
    assert [c.provider_id for c in normalize_nasa_results(nasa_payload)] == ["SATURN_REAL"]
    assert len(normalize_nasa_results(nasa_payload, allow_event_photos=True)) == 2


@pytest.mark.asyncio
async def test_hd_duration_anti_ai_query_cache_and_pixabay_conservation() -> None:
    request_counts = {"coverr": 0, "pixabay": 0, "nasa": 0}
    scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            is_hook=True,
            spoken_line="Tiny spacecraft drift past Saturn rings in space.",
            words=[TimedWord(word="Tiny", start_sec=0.0, end_sec=0.4)],
        ),
        PacedScene(
            id="scene_002",
            index=1,
            start_sec=4.0,
            end_sec=8.0,
            duration_sec=4.0,
            is_hook=True,
            spoken_line="Repeated query should reuse cache cleanly.",
            words=[TimedWord(word="Repeated", start_sec=4.0, end_sec=4.5)],
        ),
    ]
    plans = {
        "scene_001": SceneVisualPlan(
            scene_id="scene_001",
            visual_query="Saturn rings deep space",
            fallback_query="space cosmos galaxy",
            visual_keywords=["saturn", "space", "rings"],
            source="gemini",
        ),
        "scene_002": SceneVisualPlan(
            scene_id="scene_002",
            visual_query="Saturn rings deep space",
            fallback_query="space cosmos galaxy",
            visual_keywords=["saturn", "space", "rings"],
            source="gemini",
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.coverr.co":
            request_counts["coverr"] += 1
            return httpx.Response(
                200,
                json={
                    "hits": [
                        # 4+ valid HD non-AI clips >= 4.0s duration -> Pixabay must be conserved (0 calls)!
                        *[
                            {
                                "id": f"good_{i}",
                                "title": "Saturn rings deep space stars",
                                "duration": 10.0,
                                "max_width": 1920,
                                "max_height": 1080,
                                "is_premium": False,
                                "is_ai_generated": False,
                                "urls": {"mp4": f"https://cdn.coverr.co/good_{i}.mp4"},
                            }
                            for i in range(1, 5)
                        ],
                        # Should be rejected by duration floor (<4.0s) and resolution floor (<1280x720)
                        {
                            "id": "too_short",
                            "title": "Saturn rings deep space",
                            "duration": 2.0,
                            "max_width": 1920,
                            "max_height": 1080,
                            "urls": {"mp4": "https://cdn.coverr.co/short.mp4"},
                        },
                        {
                            "id": "low_res",
                            "title": "Saturn rings deep space",
                            "duration": 10.0,
                            "max_width": 854,
                            "max_height": 480,
                            "urls": {"mp4": "https://cdn.coverr.co/low.mp4"},
                        },
                    ]
                },
            )
        if request.url.host == "pixabay.com":
            request_counts["pixabay"] += 1
            return httpx.Response(200, json={"hits": []})
        if request.url.host == "images-api.nasa.gov":
            request_counts["nasa"] += 1
            return httpx.Response(200, json={"collection": {"items": []}})
        raise AssertionError(f"Unexpected request {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = MediaSearchService(http_client=client)
        result = await service.search_scenes(
            scenes,
            plans,
            GenerationSettings(format="16:9"),
            StoredSettings(coverr_api_key="cv_ok", pixabay_api_key="pb_ok"),
            story_theme="deep space cosmos",
        )
        # Bare "NASA" query returns [] without hitting HTTP!
        bare_nasa = await search_nasa(
            client,
            __import__("asyncio").Semaphore(1),
            "NASA",
            lambda _d: __import__("asyncio").sleep(0),
        )
        assert bare_nasa == []
        assert request_counts["nasa"] == 0

    # Per-job query cache: identical query across scene_001 & scene_002 hit Coverr ONCE!
    assert request_counts["coverr"] == 1
    # Quota conservation: Coverr returned >= 4 qualifying clips, so Pixabay took 0 requests!
    assert request_counts["pixabay"] == 0
    for sid in ("scene_001", "scene_002"):
        chosen = result.matches_by_scene_id[sid].selected_clip
        assert chosen is not None
        assert chosen.provider_id.startswith("good_")


def test_clause_aware_pacing_keeps_tiny_spacecraft_and_giant_planets_intact() -> None:
    words_spec = [
        ("Voyager", 0.0, 0.45),
        ("launched", 0.48, 0.90),
        ("two", 0.92, 1.15),
        ("tiny", 1.20, 1.85),  # Crosses target_sec=1.9 right at "tiny" in punchy_30s!
        ("spacecraft", 1.88, 2.55),
        ("past", 2.58, 2.95),
        ("giant", 3.00, 3.60),  # Right near next cut!
        ("planets.", 3.65, 4.30),
    ]
    words = [TimedWord(word=w, start_sec=s, end_sec=e, confidence=0.95) for w, s, e in words_spec]
    scenes = pace_words_into_scenes(
        words,
        4.4,
        GenerationSettings(format="16:9", pace="dynamic", hook="punchy_30s"),
        pacing_sections=PacingSections(best_until_min=2.0, better_until_min=5.0, good_until_min=10.0),
    )
    for sc in scenes:
        line = sc.spoken_line.lower()
        assert not line.endswith("tiny"), f"Stranded 'tiny' at end of scene: {sc.spoken_line!r}"
        assert not line.endswith("giant"), f"Stranded 'giant' at end of scene: {sc.spoken_line!r}"


@pytest.mark.asyncio
async def test_story_lite_fix_gemini_vision_second_pass_and_empty_needs_review(
    isolated_config: AppConfig,
) -> None:
    # 1. Story queries never leave bare vague words alone ("giant", "back", "home", "tiny").
    vague_scenes = [
        PacedScene(
            id="scene_001",
            index=0,
            start_sec=0.0,
            end_sec=2.5,
            duration_sec=2.5,
            is_hook=True,
            spoken_line="Looking back home across the giant abyss at giant planets.",
            words=[TimedWord(word="Looking", start_sec=0.0, end_sec=0.5)],
        )
    ]
    plans, theme = extract_local_visual_queries(
        "Jupiter and Saturn are giant outer planets observed by Voyager spacecraft.",
        vague_scenes,
    )
    assert len(plans["scene_001"].visual_query.split()) >= 2
    assert plans["scene_001"].visual_query.lower() not in {"giant", "back", "home", "tiny"}
    assert len(plans["scene_001"].fallback_query.split()) >= 2

    # 2. Fixed lite scoring breaks the flat 0.86 tie: Giant Panda vs Saturn Rings!
    plan = SceneVisualPlan(
        scene_id="scene_001",
        visual_query="giant planets rings",
        fallback_query="deep space cosmos",
        visual_keywords=["saturn", "planets", "space"],
        source="gemini",
    )
    panda_clip = MediaClip(
        id="pixabay:1",
        provider="pixabay",
        provider_id="1",
        media_type="video",
        title="giant panda eating bamboo forest",
        video_url="https://cdn.pixabay.com/panda.mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.5,
        attribution=SourceAttribution(
            provider="pixabay",
            creator_name="ZooCam",
            source_url="https://pixabay.com/videos/id-1/",
            license="Pixabay Content License",
        ),
    )
    saturn_clip = MediaClip(
        id="pixabay:2",
        provider="pixabay",
        provider_id="2",
        media_type="video",
        title="saturn giant planets space rings stars",
        video_url="https://cdn.pixabay.com/saturn.mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        aspect_ratio=1.7778,
        match_score=0.5,
        attribution=SourceAttribution(
            provider="pixabay",
            creator_name="SpaceCam",
            source_url="https://pixabay.com/videos/id-2/",
            license="Pixabay Content License",
        ),
    )
    panda_score = compute_lite_match_score(
        panda_clip,
        scene_duration=3.0,
        spoken_line="Voyager passed the giant planets in deep space.",
        plan=plan,
        video_format="16:9",
        story_theme="outer solar system space",
    )
    saturn_score = compute_lite_match_score(
        saturn_clip,
        scene_duration=3.0,
        spoken_line="Voyager passed the giant planets in deep space.",
        plan=plan,
        video_format="16:9",
        story_theme="outer solar system space",
    )
    assert panda_score < 0.45
    assert saturn_score > 0.75

    # 3. Gemini Vision auto-mode + second-pass fallback + empty selected_clip on unresolvable junk
    seen_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "pixabay.com":
            q = request.url.params.get("q", "")
            seen_queries.append(q)
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 901,
                            "duration": 10,
                            "tags": "giant panda eating bamboo zoo",
                            "user": "Zoo",
                            "pageURL": "https://pixabay.com/videos/id-901/",
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/901.mp4",
                                    "width": 1920,
                                    "height": 1080,
                                    "thumbnail": "https://cdn.pixabay.com/901.jpg",
                                }
                            },
                        }
                    ]
                },
            )
        if request.url.host == "cdn.pixabay.com":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nfakepanda")
        if request.url.host in {
            "en.wikipedia.org",
            "commons.wikimedia.org",
            "api.openverse.org",
            "images-api.nasa.gov",
        }:
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected {request.url}")

    def fake_gemini_factory(_api_key: str):
        class FakeModels:
            def generate_content(self, **_kw):
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "candidates": [
                                {
                                    "index": 1,
                                    "visual_score": 0.08,
                                    "is_relevant": False,
                                    "reject_reason": "Off-theme panda bear instead of outer space planets",
                                }
                            ]
                        }
                    )
                )

        return SimpleNamespace(models=FakeModels())

    router = LLMRouter(isolated_config, gemini_client_factory=fake_gemini_factory)
    settings_vision = StoredSettings(
        pixabay_api_key="pb_ok",
        gemini_api_key="gem_vision_ok",
        ai_clip_verification=True,
    )
    session = router.new_session(settings_vision)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        search = MediaSearchService(http_client=client)
        result = await search.search_scenes(
            vague_scenes,
            {"scene_001": plan},
            GenerationSettings(format="16:9"),
            settings_vision,
            story_theme="outer solar system",
            router_session=session,
        )

    assert result.visual_scoring_mode in {"full", "gemini_vision"}
    # Second-pass fallback_query was automatically attempted when first pass stayed below 0.45!
    assert "giant planets rings" in seen_queries
    assert "deep space cosmos" in seen_queries
    m = result.matches_by_scene_id["scene_001"]
    assert m.selected_clip is None
    assert m.needs_review is True
    assert m.review_reason is not None


@pytest.mark.asyncio
async def test_real_ffmpeg_pillow_rgba_webp_cmyk_odd_zoompan_and_wikimedia_ua_retry(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    health = probe_ffmpeg_health()
    assert health.available and health.ffmpeg_path and health.ffprobe_path

    # Verify _build_image_command enforces ~4x lanczos upscale & deterministic zoompan + yuv420p.
    cmd_16_9 = _build_image_command(
        ffmpeg_bin=health.ffmpeg_path,
        input_path=tmp_path / "in.png",
        output_path=tmp_path / "out.mp4",
        scene_duration_sec=1.5,
        width=640,
        height=360,
        fps=24,
        encoder="libx264",
        safe_single_thread=False,
        video_format="16:9",
    )
    vf_arg = cmd_16_9[cmd_16_9.index("-vf") + 1]
    assert "scale=5120:2880:flags=lanczos" in vf_arg
    assert "zoompan=z='min(1.08,1+0.08*on/" in vf_arg
    assert "yuv420p" in cmd_16_9

    # Create tricky Pillow images: RGBA odd dims, WebP odd dims, CMYK JPEG odd dims.
    rgba_path = tmp_path / "odd_alpha.png"
    webp_path = tmp_path / "odd_photo.webp"
    cmyk_path = tmp_path / "odd_cmyk.jpg"

    Image.new("RGBA", (1333, 751), (20, 120, 220, 128)).save(rgba_path, format="PNG")
    Image.new("RGB", (1299, 733), (200, 90, 40)).save(webp_path, format="WEBP")
    Image.new("CMYK", (1401, 805), (10, 40, 80, 0)).save(cmyk_path, format="JPEG")

    for raw_img in (rgba_path, webp_path, cmyk_path):
        prep_png, _ow, _oh = preprocess_image_to_rgb_png(
            raw_img,
            tmp_path / f"{raw_img.stem}_prep.png",
            target_width=640,
            target_height=360,
        )
        with Image.open(prep_png) as out_img:
            assert out_img.mode == "RGB"
            assert out_img.width % 2 == 0 and out_img.height % 2 == 0

    # End-to-end real FFmpeg render of CMYK odd-dim image PLUS Wikimedia UA header verification & 403 -> HD thumb failover!
    full_cmyk_bytes = cmyk_path.read_bytes()
    seen_uas: list[str] = []

    def wikimedia_handler(request: httpx.Request) -> httpx.Response:
        seen_uas.append(request.headers.get("User-Agent", ""))
        if "blocked_full" in str(request.url):
            return httpx.Response(403, text="Forbidden")
        if "hd_thumb" in str(request.url):
            return httpx.Response(200, content=full_cmyk_bytes)
        raise AssertionError(f"Unexpected {request.url}")

    wiki_clip = MediaClip(
        id="wikimedia:999",
        provider="wikimedia",
        provider_id="999",
        media_type="image",
        title="Historic CMYK Archive",
        image_url="https://upload.wikimedia.org/blocked_full.jpg",
        thumbnail_url="https://upload.wikimedia.org/hd_thumb.jpg",
        width=1401,
        height=805,
        aspect_ratio=1.74,
        match_score=0.9,
        attribution=SourceAttribution(
            provider="wikimedia",
            creator_name="Archive",
            source_url="https://commons.wikimedia.org/wiki/File:999",
            license="CC0 1.0",
        ),
    )
    scene = Scene(
        id="scene_001",
        index=0,
        start_sec=0.0,
        end_sec=1.0,
        duration_sec=1.0,
        is_hook=True,
        spoken_line="Archive photo.",
        visual_query="historic archive photo",
        fallback_query="archive museum",
        visual_query_source="fallback",
        selected_clip=wiki_clip,
        alternates=[],
        match_score=0.9,
        source_attribution=wiki_clip.attribution,
    )

    out_clip = tmp_path / "rendered_zoom.mp4"
    async with httpx.AsyncClient(transport=httpx.MockTransport(wikimedia_handler)) as client:
        outcome = await render_scene_clip(
            scene=scene,
            output_path=out_clip,
            work_dir=tmp_path / "work",
            ffmpeg_bin=health.ffmpeg_path,
            ffprobe_bin=health.ffprobe_path,
            video_format="16:9",
            resolution_preset="360p",
            fps=24,
            safe_single_thread=False,
            encoder_session=EncoderSession(["libx264"]),
            http_client=client,
        )

    assert outcome.real_clip_rendered is True
    assert outcome.used_black_filler is False
    assert outcome.used_clip == wiki_clip
    assert any("Foxet/1.0" in ua for ua in seen_uas)

    codec, pix_fmt, w, h, dur = _ffprobe_info(out_clip)
    assert codec == "h264"
    assert pix_fmt == "yuv420p"
    assert (w, h) == (640, 360)
    assert abs(dur - 1.0) <= 0.15

    # Safe empty-clip export: selected_clip=None with a valid alternate renders alternate with clear warning!
    empty_with_alt_scene = Scene(
        id="scene_empty_alt",
        index=0,
        start_sec=0.0,
        end_sec=1.0,
        duration_sec=1.0,
        is_hook=True,
        spoken_line="Alternate test.",
        visual_query="archive alt photo",
        fallback_query="archive museum",
        visual_query_source="fallback",
        selected_clip=None,
        alternates=[
            wiki_clip.model_copy(
                update={
                    "image_url": rgba_path.as_uri(),
                    "thumbnail_url": rgba_path.as_uri(),
                }
            )
        ],
        match_score=None,
        source_attribution=None,
        needs_review=True,
        review_reason="Primary clip filtered out; review alternates.",
    )
    out_alt = tmp_path / "rendered_alt.mp4"
    alt_outcome = await render_scene_clip(
        scene=empty_with_alt_scene,
        output_path=out_alt,
        work_dir=tmp_path / "work_alt",
        ffmpeg_bin=health.ffmpeg_path,
        ffprobe_bin=health.ffprobe_path,
        video_format="16:9",
        resolution_preset="360p",
        fps=24,
        safe_single_thread=False,
        encoder_session=EncoderSession(["libx264"]),
    )
    assert alt_outcome.real_clip_rendered is True
    assert any("selected_clip was empty" in w for w in alt_outcome.warnings)
    # Validate Timeline containing selected_clip=None, needs_review=True, review_reason against JSON Schema 1.2.0
    tl = Timeline(
        schema_version=TIMELINE_SCHEMA_VERSION,
        project=ProjectInfo(
            id="proj_schema_check",
            name="Schema Check",
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            audio=AudioSource(filename="a.wav", path="source.wav", duration_sec=1.0),
            full_transcript="Alternate test.",
        ),
        settings=GenerationSettings(),
        scenes=[empty_with_alt_scene],
        metadata=TimelineMetadata(
            job_id="job_s",
            whisper_model="base",
            story_theme="archive alt",
            story_engine="local_fallback",
            visual_scoring_mode="lite",
        ),
    )
    schema = json.loads(REPO_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(tl.model_dump(mode="json"))
