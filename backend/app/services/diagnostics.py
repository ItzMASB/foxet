"""Sanitized system diagnostics report guaranteed to omit and scrub all API keys."""

from __future__ import annotations

import platform
import re
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote

from app import __version__ as FOXET_VERSION
from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.models.exports import EncoderBenchmarkResult
from app.models.projects import (
    DiagnosticsExportEntry,
    DiagnosticsJobEntry,
    DiagnosticsResponse,
    DiagnosticsSettingsSummary,
)
from app.models.settings import StoredSettings
from app.services.export_engine import ExportManager
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore

_URL_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token)=)[^&\s\"']+",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"((?:Authorization|X-API-Key|x-goog-api-key)\s*:\s*)[^\r\n]+",
    re.IGNORECASE,
)


def scrub_secrets(text: str, stored: StoredSettings) -> str:
    """Remove any stored API keys and generic URL/header secrets from diagnostics text."""
    if not text:
        return text

    cleaned = text
    for raw_secret in (
        stored.pexels_api_key,
        stored.pixabay_api_key,
        stored.gemini_api_key,
    ):
        if raw_secret and raw_secret.strip():
            secret = raw_secret.strip()
            cleaned = cleaned.replace(secret, "[REDACTED]")
            encoded = quote(secret, safe="")
            if encoded != secret:
                cleaned = cleaned.replace(encoded, "[REDACTED]")

    cleaned = _URL_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _scrub_optional(text: Optional[str], stored: StoredSettings) -> Optional[str]:
    if text is None:
        return None
    return scrub_secrets(text, stored)


def _read_cached_ranked_encoders(config: AppConfig, fallback: list[str]) -> list[str]:
    if config.ffmpeg_cache_file.is_file():
        try:
            cached = EncoderBenchmarkResult.model_validate_json(
                config.ffmpeg_cache_file.read_text(encoding="utf-8")
            )
            if cached.ranked_encoders:
                return list(cached.ranked_encoders)
        except Exception:
            pass
    return list(fallback)


async def build_sanitized_diagnostics(
    *,
    config: AppConfig,
    settings_store: SettingsStore,
    project_store: ProjectStore,
    export_manager: ExportManager,
) -> DiagnosticsResponse:
    """Assemble a human- and JSON-friendly diagnostics report with zero API keys."""
    stored = settings_store.load()
    ffmpeg = await export_manager.get_ffmpeg_health(recheck=False)
    ranked_encoders = _read_cached_ranked_encoders(
        config,
        ffmpeg.available_h264_encoders,
    )

    effective_gemini = stored.gemini_model or config.gemini_model
    effective_visual = stored.visual_scoring_mode or config.visual_scoring_mode
    settings_summary = DiagnosticsSettingsSummary(
        pexels_configured=bool(stored.pexels_api_key and stored.pexels_api_key.strip()),
        pixabay_configured=bool(stored.pixabay_api_key and stored.pixabay_api_key.strip()),
        gemini_configured=bool(stored.gemini_api_key and stored.gemini_api_key.strip()),
        gemini_model=effective_gemini,
        visual_scoring_mode=effective_visual,  # type: ignore[arg-type]
    )

    jobs = project_store.list_jobs(limit=5)
    recent_jobs = [
        DiagnosticsJobEntry(
            job_id=job.job_id,
            project_id=job.project_id,
            status=job.status,
            progress_percent=job.progress_percent,
            updated_at=job.updated_at,
            error=_scrub_optional(job.error, stored),
            warnings=[scrub_secrets(w, stored) for w in job.warnings],
        )
        for job in jobs
    ]

    exports = project_store.list_exports(limit=5)
    recent_exports = [
        DiagnosticsExportEntry(
            export_id=exp.export_id,
            project_id=exp.project_id,
            status=exp.status,
            completed_clips=exp.completed_clips,
            total_clips=exp.total_clips,
            black_filler_count=exp.black_filler_count,
            active_encoder=exp.active_encoder,
            updated_at=exp.updated_at,
            error=_scrub_optional(exp.error, stored),
        )
        for exp in exports
    ]

    generated_at = datetime.now(timezone.utc)
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    python_version = platform.python_version()

    lines: list[str] = [
        f"Foxet Diagnostics (v{FOXET_VERSION}, timeline schema v{TIMELINE_SCHEMA_VERSION})",
        f"Generated: {generated_at.isoformat()}",
        f"OS: {os_info}",
        f"Python: {python_version}",
        "",
        "FFmpeg:",
        f"  Available: {ffmpeg.available}",
        f"  Version: {ffmpeg.version or 'unavailable'}",
        f"  Safe single-thread mode: {ffmpeg.safe_single_thread}",
        f"  Ranked H.264 encoders: {', '.join(ranked_encoders) if ranked_encoders else 'none'}",
        f"  Diagnostics: {scrub_secrets(ffmpeg.diagnostics, stored)}",
        "",
        "Settings (keys redacted):",
        f"  Pexels configured: {settings_summary.pexels_configured}",
        f"  Pixabay configured: {settings_summary.pixabay_configured}",
        f"  Gemini configured: {settings_summary.gemini_configured}",
        f"  Gemini model: {settings_summary.gemini_model}",
        f"  Visual scoring mode: {settings_summary.visual_scoring_mode}",
        "",
        f"Recent Jobs ({len(recent_jobs)}):",
    ]
    if not recent_jobs:
        lines.append("  (none)")
    for job in recent_jobs:
        lines.append(
            f"  - {job.job_id} [{job.project_id}] status={job.status} ({job.progress_percent}%)"
            + (f" error={job.error}" if job.error else "")
        )
        for warn in job.warnings:
            lines.append(f"      warning: {warn}")

    lines.append("")
    lines.append(f"Recent Exports ({len(recent_exports)}):")
    if not recent_exports:
        lines.append("  (none)")
    for exp in recent_exports:
        lines.append(
            f"  - {exp.export_id} [{exp.project_id}] status={exp.status} "
            f"clips={exp.completed_clips}/{exp.total_clips} fillers={exp.black_filler_count} "
            f"encoder={exp.active_encoder or 'n/a'}"
            + (f" error={exp.error}" if exp.error else "")
        )

    plain_text = scrub_secrets("\n".join(lines), stored)
    return DiagnosticsResponse(
        foxet_version=FOXET_VERSION,
        schema_version=TIMELINE_SCHEMA_VERSION,
        generated_at=generated_at,
        os_info=os_info,
        python_version=python_version,
        ffmpeg=ffmpeg,
        ranked_encoders=ranked_encoders,
        settings_summary=settings_summary,
        recent_jobs=recent_jobs,
        recent_exports=recent_exports,
        plain_text=plain_text,
    )
