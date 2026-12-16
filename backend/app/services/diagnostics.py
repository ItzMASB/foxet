"""Sanitized system diagnostics report guaranteed to omit and scrub all API keys."""

from __future__ import annotations

import io
import json
import platform
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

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
from app.services.logging_setup import scrub_text_with_secrets
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore


def scrub_secrets(text: str, stored: StoredSettings) -> str:
    """Remove all stored media and AI API keys and URL/header secrets from diagnostics text."""
    return scrub_text_with_secrets(text, stored.all_secret_values())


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

    primary_gemini = stored.primary_gemini_slot()
    effective_gemini = (primary_gemini.model if primary_gemini else None) or config.gemini_model
    effective_visual = stored.visual_scoring_mode or config.visual_scoring_mode
    configured_ai_slots = sum(
        1
        for slot in stored.ai_providers
        if slot.enabled
        and (
            (slot.provider == "ollama" and bool((slot.base_url or "").strip()))
            or bool(slot.api_key and slot.api_key.strip())
        )
    )
    gemini_configured = any(
        slot.provider == "gemini" and bool(slot.api_key and slot.api_key.strip())
        for slot in stored.ai_providers
    )

    pixabay_configured = any(
        bool(slot.api_key and slot.api_key.strip())
        for slot in stored.pixabay_key_slots
    ) or bool(stored.pixabay_api_key and stored.pixabay_api_key.strip())

    settings_summary = DiagnosticsSettingsSummary(
        coverr_configured=bool(stored.coverr_api_key and stored.coverr_api_key.strip()),
        pixabay_configured=pixabay_configured,
        pexels_configured=bool(stored.pexels_api_key and stored.pexels_api_key.strip()),
        unsplash_configured=bool(
            stored.unsplash_access_key and stored.unsplash_access_key.strip()
        ),
        smithsonian_configured=bool(
            stored.smithsonian_api_key and stored.smithsonian_api_key.strip()
        ),
        europeana_configured=bool(stored.europeana_api_key and stored.europeana_api_key.strip()),
        gemini_configured=gemini_configured,
        ai_providers_configured=configured_ai_slots,
        enable_real_photos=stored.enable_real_photos,
        ai_clip_verification=stored.ai_clip_verification,
        reuse_past_project_media=stored.reuse_past_project_media,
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
        f"  Coverr configured: {settings_summary.coverr_configured}",
        f"  Pixabay configured: {settings_summary.pixabay_configured}",
        f"  Pexels configured: {settings_summary.pexels_configured}",
        f"  Unsplash configured: {settings_summary.unsplash_configured}",
        f"  Smithsonian configured: {settings_summary.smithsonian_configured}",
        f"  Europeana configured: {settings_summary.europeana_configured}",
        f"  Gemini configured: {settings_summary.gemini_configured}",
        f"  Active AI slots configured: {settings_summary.ai_providers_configured}",
        f"  Real photos enabled: {settings_summary.enable_real_photos}",
        f"  AI clip verification: {settings_summary.ai_clip_verification}",
        f"  Reuse past project media: {settings_summary.reuse_past_project_media}",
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


def _read_scrubbed_log(path: Path, stored: StoredSettings, *, max_bytes: int = 2 * 1024 * 1024) -> Optional[str]:
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) > max_bytes:
        raw = raw[-max_bytes:]
    text = raw.decode("utf-8", errors="replace")
    return scrub_secrets(text, stored)


async def build_diagnostics_zip_bytes(
    *,
    config: AppConfig,
    settings_store: SettingsStore,
    project_store: ProjectStore,
    export_manager: ExportManager,
) -> tuple[str, bytes]:
    """Build an in-memory ZIP containing scrubbed logs, summary JSON, FFmpeg health, and failed job summaries."""
    stored = settings_store.load()
    report = await build_sanitized_diagnostics(
        config=config,
        settings_store=settings_store,
        project_store=project_store,
        export_manager=export_manager,
    )
    failed_jobs = [job.model_dump(mode="json") for job in report.recent_jobs if job.status == "failed"]
    provider_summary = {
        "gemini": {
            "configured": report.settings_summary.gemini_configured,
            "enabled": any(s.enabled and s.provider == "gemini" for s in stored.ai_providers),
        },
        "pixabay": {
            "configured": report.settings_summary.pixabay_configured,
            "enabled": any(s.enabled and bool((s.api_key or "").strip()) for s in stored.pixabay_key_slots),
        },
        "coverr": {
            "configured": report.settings_summary.coverr_configured,
            "enabled": report.settings_summary.coverr_configured,
        },
        "wikipedia": {"configured": True, "enabled": stored.enable_real_photos},
        "smithsonian": {"configured": report.settings_summary.smithsonian_configured},
        "europeana": {"configured": report.settings_summary.europeana_configured},
    }

    summary_payload: dict[str, Any] = report.model_dump(mode="json")
    summary_payload["provider_health_summary"] = provider_summary
    summary_payload["failed_jobs"] = failed_jobs
    summary_json = scrub_secrets(
        json.dumps(summary_payload, indent=2) + "\n",
        stored,
    )

    stamp = report.generated_at.strftime("%Y%m%d-%H%M%S")
    zip_filename = f"foxet-diagnostics-{stamp}.zip"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", summary_json)
        zf.writestr("diagnostics.txt", scrub_secrets(report.plain_text + "\n", stored))

        # Include backend.log and rotated backups plus desktop.log when present.
        log_candidates: list[Path] = []
        if config.backend_log_file.is_file():
            log_candidates.append(config.backend_log_file)
        if config.logs_dir.is_dir():
            for rotated in sorted(config.logs_dir.glob("backend.log.*")):
                if rotated.is_file():
                    log_candidates.append(rotated)
        for log_path in log_candidates:
            scrubbed_log = _read_scrubbed_log(log_path, stored)
            if scrubbed_log is not None:
                zf.writestr(f"logs/{log_path.name}", scrubbed_log)

        desktop_log = _read_scrubbed_log(config.desktop_log_file, stored)
        if desktop_log is not None:
            zf.writestr("logs/desktop.log", desktop_log)

    return zip_filename, buf.getvalue()
