"""FastAPI application factory, single-server SPA hosting, CLI runner, and strict 127.0.0.1 binding."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, Sequence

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
    DEFAULT_PORT,
    TIMELINE_SCHEMA_VERSION,
    AppConfig,
)
from app.services.export_engine import ExportManager
from app.services.llm_router import LLMRouter
from app.services.logging_setup import (
    configure_rotating_logging,
    detach_rotating_log_handler,
)
from app.services.media_library import MediaLibraryService
from app.services.media_search import MediaSearchService
from app.services.pipeline import JobManager
from app.services.story import StoryService
from app.services.transcription import FasterWhisperTranscriber
from app.services.visual_judge import VisualJudge
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore

logger = logging.getLogger("foxet.main")

LOCAL_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
]
LOCAL_CORS_ORIGIN_REGEX = r"^https?://(?:127\.0\.0\.1|localhost)(?::\d+)?$"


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
    media_library: Optional[MediaLibraryService] = None,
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
    resolved_library = media_library or MediaLibraryService(resolved_config)
    resolved_router = llm_router or LLMRouter(resolved_config)

    resolved_transcriber = transcriber or FasterWhisperTranscriber(resolved_config)
    resolved_story = story_service or StoryService(resolved_config, llm_router=resolved_router)
    if media_search_service is not None:
        resolved_media = media_search_service
        if getattr(resolved_media, "_media_library", None) is None:
            resolved_media._media_library = resolved_library
    else:
        resolved_media = MediaSearchService(
            visual_judge=VisualJudge(local_vlm_url=resolved_config.local_vlm_url),
            default_visual_scoring_mode=resolved_config.visual_scoring_mode,  # type: ignore[arg-type]
            cache_dir=resolved_config.pixabay_cache_dir,
            media_library=resolved_library,
        )
    resolved_export_manager = export_manager or ExportManager(
        config=resolved_config,
        project_store=project_store,
        settings_store=settings_store,
        media_library=resolved_library,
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
        media_library=resolved_library,
    )

    @asynccontextmanager
    async def lifespan(_app_instance: FastAPI):
        resolved_config.ensure_directories()
        try:
            await asyncio.to_thread(resolved_library.sync_from_projects)
        except Exception as exc:
            logger.debug("Media library startup sync skipped: %s", exc)
        log_handler = configure_rotating_logging(resolved_config, settings_store)
        reconciled_jobs = await asyncio.to_thread(project_store.reconcile_stale_jobs)
        if reconciled_jobs:
            logger.warning(
                "Recovered %d stale job(s) on startup: %s",
                len(reconciled_jobs),
                ", ".join(job.job_id for job in reconciled_jobs),
            )
        reconciled_exports = await asyncio.to_thread(project_store.reconcile_stale_exports)
        if reconciled_exports:
            logger.warning(
                "Recovered %d stale export(s) on startup: %s",
                len(reconciled_exports),
                ", ".join(exp.export_id for exp in reconciled_exports),
            )
        logger.info(
            "Foxet backend v%s starting on %s:%s",
            FOXET_VERSION,
            resolved_config.host,
            resolved_config.port,
        )
        ffmpeg_report = await resolved_export_manager.get_ffmpeg_health(recheck=False)
        logger.info(
            "FFmpeg health check: available=%s safe_single_thread=%s",
            ffmpeg_report.available,
            ffmpeg_report.safe_single_thread,
        )
        try:
            yield
        finally:
            await resolved_export_manager.shutdown()
            await job_manager.shutdown()
            logger.info("Foxet backend shutting down")
            detach_rotating_log_handler(log_handler)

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
        allow_origin_regex=LOCAL_CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.config = resolved_config
    app.state.settings_store = settings_store
    app.state.project_store = project_store
    app.state.media_library = resolved_library
    app.state.llm_router = getattr(resolved_story, "_llm_router", resolved_router)
    app.state.media_search_service = resolved_media
    app.state.job_manager = job_manager
    app.state.export_manager = resolved_export_manager

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        ffmpeg_report = await resolved_export_manager.get_ffmpeg_health(recheck=False)
        return {
            "status": "ok",
            "version": FOXET_VERSION,
            "host": resolved_config.host,
            "port": resolved_config.port,
            "schema_version": TIMELINE_SCHEMA_VERSION,
            "ffmpeg_available": bool(ffmpeg_report.available),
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


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI host/port flags for desktop or standalone runs."""
    parser = argparse.ArgumentParser(description="Run the Foxet FastAPI backend")
    parser.add_argument(
        "--host",
        default=os.getenv("FOXET_HOST", ALLOWED_BIND_HOST),
        help="Loopback bind host (must be 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("FOXET_PORT", str(DEFAULT_PORT))),
        help="Local TCP port to listen on.",
    )
    return parser.parse_args(argv)


def run_server(config: Optional[AppConfig] = None) -> None:
    """Start uvicorn bound strictly to 127.0.0.1."""
    resolved_config = config or AppConfig()
    if resolved_config.host != ALLOWED_BIND_HOST:
        raise ValueError(
            f"Foxet must bind strictly to {ALLOWED_BIND_HOST!r}, got {resolved_config.host!r}."
        )
    app = create_app(resolved_config)
    # PyInstaller --noconsole on Windows sets sys.stdout / sys.stderr to None; disable uvicorn default dictConfig tty checks then.
    log_cfg = None if (sys.stdout is None or sys.stderr is None) else uvicorn.config.LOGGING_CONFIG
    uvicorn.run(
        app,
        host=ALLOWED_BIND_HOST,
        port=resolved_config.port,
        log_config=log_cfg,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = AppConfig(host=str(args.host).strip(), port=int(args.port))
    run_server(config)


if __name__ == "__main__":
    main()
