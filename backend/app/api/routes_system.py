"""System diagnostics, rotating log ZIP export, FFmpeg probe, and live provider health endpoints."""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from typing import Literal, Optional

import httpx
from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import PlainTextResponse

from app.config import FOXET_USER_AGENT
from app.models.exports import FFmpegHealthReport
from app.models.projects import (
    DiagnosticsResponse,
    ProviderHealthItem,
    ProvidersHealthResponse,
)
from app.services.coverr_provider import COVERR_VIDEOS_URL
from app.services.diagnostics import (
    build_diagnostics_zip_bytes,
    build_sanitized_diagnostics,
    scrub_secrets,
)
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.pexels_provider import probe_pexels_live
from app.services.photo_providers import WIKIPEDIA_REST_SUMMARY_URL, probe_unsplash_live
from app.services.pixabay_provider import test_pixabay_slot

router = APIRouter(tags=["system"])


@router.get("/api/system/ffmpeg", response_model=FFmpegHealthReport)
async def get_ffmpeg_health(
    request: Request,
    recheck: bool = Query(default=False),
) -> FFmpegHealthReport:
    """Return cached FFmpeg startup probe status, or re-run the probe when recheck=true."""
    return await request.app.state.export_manager.get_ffmpeg_health(recheck=recheck)


@router.get("/api/system/diagnostics", response_model=DiagnosticsResponse)
async def get_system_diagnostics(
    request: Request,
    format: Literal["json", "text"] = Query(default="json"),
):
    """Return sanitized system diagnostics (JSON or plain text) containing zero API keys."""
    report = await build_sanitized_diagnostics(
        config=request.app.state.config,
        settings_store=request.app.state.settings_store,
        project_store=request.app.state.project_store,
        export_manager=request.app.state.export_manager,
    )
    if format == "text":
        return PlainTextResponse(
            content=report.plain_text,
            media_type="text/plain; charset=utf-8",
        )
    return report


@router.get("/api/diagnostics/export")
async def export_diagnostics_zip(request: Request) -> Response:
    """Download a sanitized foxet-diagnostics-<timestamp>.zip with logs, FFmpeg health, and failed jobs."""
    filename, zip_bytes = await build_diagnostics_zip_bytes(
        config=request.app.state.config,
        settings_store=request.app.state.settings_store,
        project_store=request.app.state.project_store,
        export_manager=request.app.state.export_manager,
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def _probe_coverr_live(api_key: str, *, stored_settings, http_client: Optional[httpx.AsyncClient] = None) -> ProviderHealthItem:
    started = time.perf_counter()
    owns_client = http_client is None
    client = http_client or create_ipv4_async_client(timeout=10.0)
    try:
        resp = await client.get(
            COVERR_VIDEOS_URL,
            params={"query": "nature", "urls": "true", "page_size": 1},
            headers={
                "x-api-key": api_key.strip(),
                "Accept": "application/json",
                "User-Agent": FOXET_USER_AGENT,
                "Api-User-Agent": FOXET_USER_AGENT,
            },
            follow_redirects=True,
        )
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        if resp.status_code == 200:
            return ProviderHealthItem(
                id="coverr",
                name="Coverr",
                status="green",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message="Connected to Coverr API cleanly.",
            )
        if resp.status_code == 429:
            return ProviderHealthItem(
                id="coverr",
                name="Coverr",
                status="amber",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message="Coverr hourly rate limit reached (HTTP 429).",
            )
        if resp.status_code in (401, 403):
            return ProviderHealthItem(
                id="coverr",
                name="Coverr",
                status="red",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message=f"Coverr rejected API key (HTTP {resp.status_code}).",
            )
        return ProviderHealthItem(
            id="coverr",
            name="Coverr",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=f"Coverr returned HTTP {resp.status_code}.",
        )
    except Exception as exc:
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        return ProviderHealthItem(
            id="coverr",
            name="Coverr",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=scrub_secrets(format_exception_message(exc), stored_settings),
        )
    finally:
        if owns_client:
            await client.aclose()


async def _probe_wikipedia_live(*, http_client: Optional[httpx.AsyncClient] = None) -> ProviderHealthItem:
    started = time.perf_counter()
    owns_client = http_client is None
    client = http_client or create_ipv4_async_client(timeout=10.0)
    try:
        resp = await client.get(
            f"{WIKIPEDIA_REST_SUMMARY_URL}/Earth",
            headers={
                "User-Agent": FOXET_USER_AGENT,
                "Api-User-Agent": FOXET_USER_AGENT,
            },
            follow_redirects=True,
        )
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        if resp.status_code == 200:
            return ProviderHealthItem(
                id="wikipedia",
                name="Wikipedia",
                status="green",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message="Wikipedia REST API reachable.",
            )
        return ProviderHealthItem(
            id="wikipedia",
            name="Wikipedia",
            status="amber" if resp.status_code >= 500 or resp.status_code == 429 else "red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=f"Wikipedia returned HTTP {resp.status_code}.",
        )
    except Exception as exc:
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        return ProviderHealthItem(
            id="wikipedia",
            name="Wikipedia",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=format_exception_message(exc),
        )
    finally:
        if owns_client:
            await client.aclose()


@router.get("/api/providers/health", response_model=ProvidersHealthResponse)
async def get_providers_health(
    request: Request,
    live: bool = Query(default=False),
) -> ProvidersHealthResponse:
    """Return provider health pills for Gemini, Pixabay, Pexels, Coverr, Unsplash, and Wikipedia."""
    stored = request.app.state.settings_store.load()
    llm_router = request.app.state.llm_router

    gemini_slots = [s for s in stored.sorted_ai_slots() if s.provider == "gemini"]
    enabled_gemini_with_key = [s for s in gemini_slots if s.enabled and (s.api_key or "").strip()]
    any_gemini_with_key = [s for s in gemini_slots if (s.api_key or "").strip()]

    pix_slots = stored.sorted_pixabay_slots()
    enabled_pix_with_key = stored.active_pixabay_slots()
    any_pix_with_key = [s for s in pix_slots if (s.api_key or "").strip()]

    coverr_key = (stored.coverr_api_key or "").strip()
    pexels_key = (stored.pexels_api_key or os.getenv("PEXELS_API_KEY") or "").strip()
    unsplash_key = (stored.unsplash_access_key or os.getenv("UNSPLASH_ACCESS_KEY") or "").strip()

    if not live:
        providers = [
            ProviderHealthItem(
                id="gemini",
                name="Gemini",
                status="amber" if enabled_gemini_with_key else ("amber" if any_gemini_with_key else "not_configured"),
                configured=bool(any_gemini_with_key),
                enabled=bool(enabled_gemini_with_key),
                message=(
                    f"{len(enabled_gemini_with_key)} active key slot(s) configured"
                    if enabled_gemini_with_key
                    else ("Saved key slots disabled" if any_gemini_with_key else "Not configured")
                ),
            ),
            ProviderHealthItem(
                id="pixabay",
                name="Pixabay",
                status="amber" if any_pix_with_key else "not_configured",
                configured=bool(any_pix_with_key),
                enabled=bool(enabled_pix_with_key),
                message=(
                    f"{len(enabled_pix_with_key)} active key slot(s) configured"
                    if enabled_pix_with_key
                    else ("Saved key slots disabled" if any_pix_with_key else "Not configured")
                ),
            ),
            ProviderHealthItem(
                id="pexels",
                name="Pexels",
                status="amber" if pexels_key else "not_configured",
                configured=bool(pexels_key),
                enabled=bool(pexels_key),
                message="Key saved — click Test All Providers to verify" if pexels_key else "Not configured (optional)",
            ),
            ProviderHealthItem(
                id="coverr",
                name="Coverr",
                status="amber" if coverr_key else "not_configured",
                configured=bool(coverr_key),
                enabled=bool(coverr_key),
                message="Key saved — click Test All Providers to verify" if coverr_key else "Not configured",
            ),
            ProviderHealthItem(
                id="unsplash",
                name="Unsplash",
                status="amber" if unsplash_key else "not_configured",
                configured=bool(unsplash_key),
                enabled=bool(unsplash_key),
                message="Key saved — click Test All Providers to verify" if unsplash_key else "Not configured (optional)",
            ),
            ProviderHealthItem(
                id="wikipedia",
                name="Wikipedia",
                status="green" if stored.enable_real_photos else "amber",
                configured=True,
                enabled=stored.enable_real_photos,
                message="No key required (active)" if stored.enable_real_photos else "Real photos disabled in settings",
            ),
        ]
        return ProvidersHealthResponse(
            checked_at=datetime.now(timezone.utc),
            live=False,
            providers=providers,
        )

    media_search = getattr(request.app.state, "media_search_service", None)
    probe_client = getattr(media_search, "_http_client", None)

    async def _check_gemini() -> ProviderHealthItem:
        if not enabled_gemini_with_key:
            return ProviderHealthItem(
                id="gemini",
                name="Gemini",
                status="amber" if any_gemini_with_key else "not_configured",
                configured=bool(any_gemini_with_key),
                enabled=False,
                message="All Gemini key slots disabled" if any_gemini_with_key else "Not configured",
            )
        results = await asyncio.gather(
            *(llm_router.test_slot(slot.id, settings=stored) for slot in enabled_gemini_with_key),
            return_exceptions=True,
        )
        ok_results = [r for r in results if not isinstance(r, Exception) and r.ok]
        latencies = [r.latency_ms for r in results if not isinstance(r, Exception)]
        avg_ms = int(round(sum(latencies) / len(latencies))) if latencies else None
        if ok_results and len(ok_results) == len(enabled_gemini_with_key):
            return ProviderHealthItem(
                id="gemini",
                name="Gemini",
                status="green",
                configured=True,
                enabled=True,
                latency_ms=avg_ms,
                message=f"{len(ok_results)}/{len(enabled_gemini_with_key)} Gemini slot(s) passed.",
            )
        if ok_results:
            return ProviderHealthItem(
                id="gemini",
                name="Gemini",
                status="amber",
                configured=True,
                enabled=True,
                latency_ms=avg_ms,
                message=f"{len(ok_results)}/{len(enabled_gemini_with_key)} Gemini slot(s) healthy (partial failover ready).",
            )
        first_err = next(
            (scrub_secrets(r.message if not isinstance(r, Exception) else str(r), stored) for r in results),
            "Connectivity check failed.",
        )
        return ProviderHealthItem(
            id="gemini",
            name="Gemini",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=avg_ms,
            message=first_err,
        )

    async def _check_pixabay() -> ProviderHealthItem:
        if not enabled_pix_with_key:
            return ProviderHealthItem(
                id="pixabay",
                name="Pixabay",
                status="amber" if any_pix_with_key else "not_configured",
                configured=bool(any_pix_with_key),
                enabled=False,
                message="All Pixabay key slots disabled" if any_pix_with_key else "Not configured",
            )
        results = await asyncio.gather(
            *(
                test_pixabay_slot(slot.id, settings=stored, http_client=probe_client)
                for slot in enabled_pix_with_key
            ),
            return_exceptions=True,
        )
        ok_results = [r for r in results if not isinstance(r, Exception) and r.ok]
        latencies = [r.latency_ms for r in results if not isinstance(r, Exception)]
        avg_ms = int(round(sum(latencies) / len(latencies))) if latencies else None
        if ok_results and len(ok_results) == len(enabled_pix_with_key):
            return ProviderHealthItem(
                id="pixabay",
                name="Pixabay",
                status="green",
                configured=True,
                enabled=True,
                latency_ms=avg_ms,
                message=f"{len(ok_results)}/{len(enabled_pix_with_key)} Pixabay slot(s) verified.",
            )
        if ok_results:
            return ProviderHealthItem(
                id="pixabay",
                name="Pixabay",
                status="amber",
                configured=True,
                enabled=True,
                latency_ms=avg_ms,
                message=f"{len(ok_results)}/{len(enabled_pix_with_key)} Pixabay slot(s) healthy (failover ready).",
            )
        first_err = next(
            (scrub_secrets(r.message if not isinstance(r, Exception) else str(r), stored) for r in results),
            "Pixabay connectivity failed.",
        )
        return ProviderHealthItem(
            id="pixabay",
            name="Pixabay",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=avg_ms,
            message=first_err,
        )

    async def _check_coverr() -> ProviderHealthItem:
        if not coverr_key:
            return ProviderHealthItem(
                id="coverr",
                name="Coverr",
                status="not_configured",
                configured=False,
                enabled=False,
                message="Not configured",
            )
        return await _probe_coverr_live(
            coverr_key,
            stored_settings=stored,
            http_client=probe_client,
        )

    async def _check_pexels() -> ProviderHealthItem:
        return await probe_pexels_live(
            pexels_key,
            stored_settings=stored,
            http_client=probe_client,
        )

    async def _check_unsplash() -> ProviderHealthItem:
        raw_item = await probe_unsplash_live(
            unsplash_key,
            http_client=probe_client,
        )
        return ProviderHealthItem(**raw_item)

    gemini_item, pixabay_item, coverr_item, wiki_item, pexels_item, unsplash_item = await asyncio.gather(
        _check_gemini(),
        _check_pixabay(),
        _check_coverr(),
        _probe_wikipedia_live(http_client=probe_client),
        _check_pexels(),
        _check_unsplash(),
    )
    return ProvidersHealthResponse(
        checked_at=datetime.now(timezone.utc),
        live=True,
        providers=[
            gemini_item,
            pixabay_item,
            pexels_item,
            coverr_item,
            unsplash_item,
            wiki_item,
        ],
    )
