"""FastAPI application factory, single-server SPA hosting, and strict 127.0.0.1 server runner."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse

from app import __version__ as FOXET_VERSION
from app.api import (
    exports_router,
    jobs_router,
    projects_router,
    settings_router,
    system_router,
)
from app.config import (
    ALLOWED_BIND_HOST,
    ALLOWED_TRUSTED_HOSTS,
    TIMELINE_SCHEMA_VERSION,
    AppConfig,
)
from app.services.export_engine import ExportManager
from app.services.llm_router import LLMRouter
from app.services.media_search import MediaSearchService
from app.services.pipeline import JobManager
from app.services.story import StoryService
from app.services.transcription import FasterWhisperTranscriber
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore

LOCAL_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]


def _resolve_frontend_dist(override: Optional[Path]) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env_dist = os.getenv("FOXET_FRONTEND_DIST", "").strip()
    if env_dist:
        return Path(env_dist).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "frontend" / "dist").resolve()


def create_app(
    config: Optional[AppConfig] = None,
    *,
    transcriber: Optional[FasterWhisperTranscriber] = None,
    story_service: Optional[StoryService] = None,
    media_search_service: Optional[MediaSearchService] = None,
    export_manager: Optional[ExportManager] = None,
    llm_router: Optional[LLMRouter] = None,
    frontend_dist_dir: Optional[Path] = None,
) -> FastAPI:
    """Create the Foxet FastAPI app bound to local-only host rules."""
    resolved_config = config or AppConfig()
    if resolved_config.host != ALLOWED_BIND_HOST:
        raise ValueError(
            f"Refusing to configure FastAPI with non-loopback host {resolved_config.host!r}."
        )

    settings_store = SettingsStore(resolved_config)
    project_store = ProjectStore(resolved_config)
    resolved_router = llm_router or LLMRouter(resolved_config)

    resolved_transcriber = transcriber or FasterWhisperTranscriber(resolved_config)
    resolved_story = story_service or StoryService(resolved_config, llm_router=resolved_router)
    resolved_media = media_search_service or MediaSearchService(
        default_visual_scoring_mode=resolved_config.visual_scoring_mode,  # type: ignore[arg-type]
        cache_dir=resolved_config.pixabay_cache_dir,
    )
    resolved_export_manager = export_manager or ExportManager(
        config=resolved_config,
        project_store=project_store,
        settings_store=settings_store,
    )

    job_router = getattr(resolved_story, "_llm_router", None) or resolved_router

    job_manager = JobManager(
        config=resolved_config,
        settings_store=settings_store,
        project_store=project_store,
        transcriber=resolved_transcriber,
        story_service=resolved_story,
        media_search_service=resolved_media,
        llm_router=job_router,
    )

    @asynccontextmanager
    async def lifespan(_app_instance: FastAPI):
        resolved_config.ensure_directories()
        await resolved_export_manager.get_ffmpeg_health(recheck=False)
        yield
        await resolved_export_manager.shutdown()
        await job_manager.shutdown()

    app = FastAPI(
        title="Foxet API",
        version=FOXET_VERSION,
        description="Local-first voiceover-to-B-roll assembly API",
        lifespan=lifespan,
    )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(ALLOWED_TRUSTED_HOSTS),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=LOCAL_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.config = resolved_config
    app.state.settings_store = settings_store
    app.state.project_store = project_store
    app.state.llm_router = getattr(resolved_story, "_llm_router", resolved_router)
    app.state.job_manager = job_manager
    app.state.export_manager = resolved_export_manager

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": FOXET_VERSION,
            "host": resolved_config.host,
            "schema_version": TIMELINE_SCHEMA_VERSION,
        }

    app.include_router(settings_router)
    app.include_router(jobs_router)
    app.include_router(projects_router)
    app.include_router(exports_router)
    app.include_router(system_router)

    dist_dir = _resolve_frontend_dist(frontend_dist_dir)
    index_html = dist_dir / "index.html"
    if index_html.is_file():

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            clean = full_path.lstrip("/")
            if clean == "api" or clean.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            if clean:
                candidate = (dist_dir / clean).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app


def run_server(config: Optional[AppConfig] = None) -> None:
    """Start uvicorn bound strictly to 127.0.0.1."""
    resolved_config = config or AppConfig()
    if resolved_config.host != ALLOWED_BIND_HOST:
        raise ValueError(
            f"Foxet must bind strictly to {ALLOWED_BIND_HOST!r}, got {resolved_config.host!r}."
        )
    app = create_app(resolved_config)
    uvicorn.run(app, host=ALLOWED_BIND_HOST, port=resolved_config.port)


if __name__ == "__main__":
    run_server()
