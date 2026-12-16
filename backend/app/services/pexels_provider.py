"""Pexels optional stock video & photo provider (landscape HD, commercial-safe Pexels License)."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

import httpx

from app.config import FOXET_USER_AGENT
from app.models.projects import ProviderHealthItem
from app.models.settings import StoredSettings
from app.models.timeline import MediaClip, SourceAttribution, VideoFormat
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.photo_providers import (
    ProviderCircuitBreaker,
    ProviderConnectionError,
    ProviderPausedError,
    is_dns_or_connect_error,
    is_non_photo_or_artwork,
)

PEXELS_VIDEOS_URL = "https://api.pexels.com/videos/search"
PEXELS_PHOTOS_URL = "https://api.pexels.com/v1/search"

_AI_SYNTHETIC_RE = re.compile(
    r"\b(ai[-_\s]*generated|midjourney|sora|runway\s*ml|kling|stable\s*diffusion|"
    r"dall[-_\s]*e|cgi|3d\s*render|cartoon|illustration|vector|animation|anime)\b",
    re.IGNORECASE,
)


class PexelsAuthError(RuntimeError):
    """Raised when Pexels rejects the configured API key with HTTP 401/403."""

    def __init__(self, status_code: int, detail: str = "") -> None:
        self.status_code = int(status_code)
        super().__init__(
            f"Pexels API key rejected (HTTP {status_code})" + (f": {detail}" if detail else ".")
        )


def _pexels_orientation(target_format: VideoFormat) -> str:
    if target_format == "9:16":
        return "portrait"
    if target_format == "1:1":
        return "square"
    return "landscape"


def _meets_hd_floor(width: int, height: int, target_format: VideoFormat) -> bool:
    if width <= 0 or height <= 0:
        return False
    if target_format == "9:16":
        return width >= 720 and height >= 1280
    if target_format == "1:1":
        return width >= 720 and height >= 720
    return width >= 1280 and height >= 720


def _title_from_pexels_url(page_url: str, fallback: str) -> str:
    raw_path = urlparse(page_url).path.strip("/")
    if not raw_path:
        return fallback
    segment = raw_path.split("/")[-1]
    cleaned = re.sub(r"-\d+$", "", segment).replace("-", " ").strip()
    return cleaned or fallback


def _select_best_pexels_video_file(
    video_files: list[dict[str, Any]],
    target_format: VideoFormat,
) -> Optional[dict[str, Any]]:
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for vf in video_files:
        if not isinstance(vf, dict):
            continue
        link = str(vf.get("link") or "").strip()
        if not link.startswith("http"):
            continue
        file_type = str(vf.get("file_type") or "").lower()
        if file_type and "mp4" not in file_type:
            continue
        width = int(vf.get("width") or 0)
        height = int(vf.get("height") or 0)
        if not _meets_hd_floor(width, height, target_format):
            continue
        # Prefer standard HD (1080p / 720p) over massive 4K streams so downloads & FFmpeg stay fast.
        quality = str(vf.get("quality") or "").lower()
        ideal_tier = 1 if (height <= 1280 and width <= 2000) or quality == "hd" else 0
        candidates.append((ideal_tier, width * height, vf))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def normalize_pexels_videos(
    payload: dict[str, Any],
    *,
    target_format: VideoFormat = "16:9",
    min_duration_sec: float = 0.0,
) -> list[MediaClip]:
    """Normalize Pexels video search JSON into HD commercial-safe MediaClip items."""
    videos = payload.get("videos") or []
    clips: list[MediaClip] = []

    for item in videos:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        duration = float(item.get("duration") or 0.0)
        if min_duration_sec > 0.0 and duration > 0.0 and duration < min_duration_sec:
            continue

        page_url = str(item.get("url") or f"https://www.pexels.com/video/{pid}/").strip()
        title = _title_from_pexels_url(page_url, f"Pexels video {pid}")
        if _AI_SYNTHETIC_RE.search(f"{title} {page_url}"):
            continue

        best_file = _select_best_pexels_video_file(item.get("video_files") or [], target_format)
        if best_file is None:
            continue

        width = int(best_file.get("width") or item.get("width") or 0)
        height = int(best_file.get("height") or item.get("height") or 0)
        if not _meets_hd_floor(width, height, target_format):
            continue

        video_url = str(best_file.get("link") or "").strip()
        pictures = item.get("video_pictures") or []
        thumb = str(item.get("image") or "").strip()
        if not thumb and pictures and isinstance(pictures[0], dict):
            thumb = str(pictures[0].get("picture") or "").strip()

        user = item.get("user") if isinstance(item.get("user"), dict) else {}
        creator_name = str(user.get("name") or "Pexels Creator").strip() or "Pexels Creator"
        creator_url = str(user.get("url") or "").strip() or None

        clips.append(
            MediaClip(
                id=f"pexels:{pid}",
                provider="pexels",
                provider_id=pid,
                media_type="video",
                title=title,
                video_url=video_url,
                preview_url=video_url,
                thumbnail_url=thumb or video_url,
                duration_sec=duration if duration > 0 else None,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="pexels",
                    creator_name=creator_name[:120],
                    creator_url=creator_url,
                    source_url=page_url,
                    license="Pexels License",
                ),
            )
        )
    return clips


def normalize_pexels_photos(
    payload: dict[str, Any],
    *,
    target_format: VideoFormat = "16:9",
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize Pexels photo search JSON into HD commercial-safe image MediaClip items."""
    photos = payload.get("photos") or []
    clips: list[MediaClip] = []

    for item in photos:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        width = int(item.get("width") or 0)
        height = int(item.get("height") or 0)
        if not _meets_hd_floor(width, height, target_format):
            continue

        page_url = str(item.get("url") or f"https://www.pexels.com/photo/{pid}/").strip()
        alt_text = str(item.get("alt") or "").strip()
        slug_title = _title_from_pexels_url(page_url, "")
        title = alt_text or slug_title or f"Pexels photo {pid}"
        combined_text = f"{alt_text} {slug_title}".strip()
        if _AI_SYNTHETIC_RE.search(combined_text) or is_non_photo_or_artwork(
            combined_text, allow_artwork=allow_artwork
        ):
            continue

        src = item.get("src") if isinstance(item.get("src"), dict) else {}
        image_url = str(
            src.get("large2x") or src.get("original") or src.get("large") or ""
        ).strip()
        if not image_url.startswith("http"):
            continue
        thumb_url = str(src.get("medium") or src.get("large") or image_url).strip() or image_url
        creator_name = str(item.get("photographer") or "Pexels Photographer").strip() or "Pexels Photographer"
        creator_url = str(item.get("photographer_url") or "").strip() or None

        clips.append(
            MediaClip(
                id=f"pexels:photo_{pid}",
                provider="pexels",
                provider_id=f"photo_{pid}",
                media_type="image",
                title=title,
                image_url=image_url,
                preview_url=thumb_url,
                thumbnail_url=thumb_url,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="pexels",
                    creator_name=creator_name[:120],
                    creator_url=creator_url,
                    source_url=page_url,
                    license="Pexels License",
                ),
            )
        )
    return clips


async def _fetch_pexels_json(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    url: str,
    *,
    api_key: str,
    params: dict[str, Any],
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> dict[str, Any]:
    clean_key = (api_key or "").strip()
    if not clean_key:
        return {}
    if circuit_breaker is not None and circuit_breaker.is_paused("pexels"):
        raise ProviderPausedError("pexels")

    headers = {
        "Authorization": clean_key,
        "User-Agent": FOXET_USER_AGENT,
    }
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        response: Optional[httpx.Response] = None
        async with semaphore:
            if circuit_breaker is not None and circuit_breaker.is_paused("pexels"):
                raise ProviderPausedError("pexels")
            try:
                response = await client.get(
                    url,
                    params=params,
                    headers=headers,
                    follow_redirects=True,
                )
            except httpx.HTTPError as exc:
                msg = format_exception_message(exc).replace(clean_key, "***")
                if is_dns_or_connect_error(exc):
                    if circuit_breaker is not None:
                        circuit_breaker.record_connection_failure("pexels", f"pexels network error: {msg}")
                    raise ProviderConnectionError("pexels", f"pexels network error: {msg}") from exc
                if attempt + 1 < attempts:
                    await sleep_fn(0.6 * (2**attempt))
                    continue
                raise

        if response is None:
            continue

        if response.status_code == 200:
            payload = response.json()
            return payload if isinstance(payload, dict) else {}

        if response.status_code in (401, 403):
            snippet = response.text[:140].replace(clean_key, "***")
            raise PexelsAuthError(response.status_code, snippet)

        if response.status_code == 429 or response.status_code >= 500:
            if attempt + 1 < attempts:
                retry_raw = (response.headers.get("Retry-After") or "").strip()
                delay = min(5.0, max(0.4, float(retry_raw))) if retry_raw.isdigit() else 0.8 * (2**attempt)
                await sleep_fn(delay)
                continue
            return {}

        return {}
    return {}


async def search_pexels_videos(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    *,
    target_format: VideoFormat = "16:9",
    per_page: int = 12,
    min_duration_sec: float = 0.0,
    max_attempts: int = 3,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> list[MediaClip]:
    """Query Pexels videos API when PEXELS_API_KEY is configured; skip silently if empty."""
    clean_key = (api_key or "").strip()
    clean_query = (query or "").strip()
    if not clean_key or not clean_query:
        return []
    payload = await _fetch_pexels_json(
        client,
        semaphore,
        PEXELS_VIDEOS_URL,
        api_key=clean_key,
        params={
            "query": clean_query,
            "orientation": _pexels_orientation(target_format),
            "size": "medium",
            "per_page": per_page,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        circuit_breaker=circuit_breaker,
    )
    return normalize_pexels_videos(
        payload,
        target_format=target_format,
        min_duration_sec=min_duration_sec,
    )


async def search_pexels_photos(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    *,
    target_format: VideoFormat = "16:9",
    per_page: int = 12,
    allow_artwork: bool = False,
    max_attempts: int = 3,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> list[MediaClip]:
    """Query Pexels photos API when PEXELS_API_KEY is configured; skip silently if empty."""
    clean_key = (api_key or "").strip()
    clean_query = (query or "").strip()
    if not clean_key or not clean_query:
        return []
    payload = await _fetch_pexels_json(
        client,
        semaphore,
        PEXELS_PHOTOS_URL,
        api_key=clean_key,
        params={
            "query": clean_query,
            "orientation": _pexels_orientation(target_format),
            "size": "large",
            "per_page": per_page,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        circuit_breaker=circuit_breaker,
    )
    return normalize_pexels_photos(
        payload,
        target_format=target_format,
        allow_artwork=allow_artwork,
    )


async def probe_pexels_live(
    api_key: str,
    *,
    stored_settings: Optional[StoredSettings] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> ProviderHealthItem:
    """Verify Pexels Authorization header connectivity against videos & photos endpoints."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return ProviderHealthItem(
            id="pexels",
            name="Pexels",
            status="not_configured",
            configured=False,
            enabled=False,
            message="Not configured",
        )
    started = time.perf_counter()
    owns_client = http_client is None
    client = http_client or create_ipv4_async_client(timeout=10.0)
    try:
        headers = {"Authorization": clean_key, "User-Agent": FOXET_USER_AGENT}
        vid_resp = await client.get(
            PEXELS_VIDEOS_URL,
            params={"query": "nature", "orientation": "landscape", "size": "medium", "per_page": 1},
            headers=headers,
            follow_redirects=True,
        )
        photo_resp = await client.get(
            PEXELS_PHOTOS_URL,
            params={"query": "nature", "orientation": "landscape", "per_page": 1},
            headers=headers,
            follow_redirects=True,
        )
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        if vid_resp.status_code == 200 and photo_resp.status_code == 200:
            return ProviderHealthItem(
                id="pexels",
                name="Pexels",
                status="green",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message="Connected to Pexels Video & Photo APIs cleanly.",
            )
        bad_code = vid_resp.status_code if vid_resp.status_code != 200 else photo_resp.status_code
        if bad_code == 429:
            return ProviderHealthItem(
                id="pexels",
                name="Pexels",
                status="amber",
                configured=True,
                enabled=True,
                latency_ms=latency_ms,
                message="Pexels rate limit reached (HTTP 429).",
            )
        return ProviderHealthItem(
            id="pexels",
            name="Pexels",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=f"Pexels returned HTTP {bad_code}.",
        )
    except Exception as exc:
        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        msg = format_exception_message(exc).replace(clean_key, "***")
        if stored_settings is not None:
            for s in stored_settings.all_secret_values():
                msg = msg.replace(s, "***")
        return ProviderHealthItem(
            id="pexels",
            name="Pexels",
            status="red",
            configured=True,
            enabled=True,
            latency_ms=latency_ms,
            message=msg,
        )
    finally:
        if owns_client:
            await client.aclose()
