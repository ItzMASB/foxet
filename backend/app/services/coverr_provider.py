"""Coverr stock video search provider and fresh export download URL refresher."""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.config import FOXET_USER_AGENT
from app.models.timeline import MediaClip, SourceAttribution, VideoFormat
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.licensing import normalize_commercial_license

COVERR_VIDEOS_URL = "https://api.coverr.co/videos"


class CoverrQuotaExceededError(RuntimeError):
    """Raised when Coverr returns HTTP 429 so the current job stops querying Coverr cleanly."""


class CoverrAuthError(RuntimeError):
    """Raised on the first Coverr HTTP 401/403 response so Coverr is paused for the job."""

    def __init__(self, status_code: int) -> None:
        super().__init__(
            f"Coverr rejected API key (HTTP {status_code}); pausing Coverr for the remainder of this job."
        )
        self.status_code = status_code


class CoverrDisabledError(RuntimeError):
    """Raised when Coverr was already paused earlier in the current job."""


def _coerce_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        parsed = int(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _coerce_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _extract_coverr_urls(item: dict[str, Any]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (video_url, preview_url, thumbnail_url) from a Coverr item payload."""
    urls = item.get("urls")
    video_url: Optional[str] = None
    preview_url: Optional[str] = None
    if isinstance(urls, dict):
        for key in ("mp4_download", "mp4", "mp4_preview"):
            candidate = urls.get(key)
            if isinstance(candidate, str) and candidate.strip():
                video_url = candidate.strip()
                break
        for key in ("mp4_preview", "mp4", "mp4_download"):
            candidate = urls.get(key)
            if isinstance(candidate, str) and candidate.strip():
                preview_url = candidate.strip()
                break

    if not video_url:
        for key in ("mp4_download", "mp4", "video_url"):
            candidate = item.get(key)
            if isinstance(candidate, str) and candidate.strip():
                video_url = candidate.strip()
                break

    if not preview_url:
        preview_url = video_url

    thumb_url: Optional[str] = None
    for key in ("poster", "thumbnail", "thumbnail_url"):
        candidate = item.get(key)
        if isinstance(candidate, str) and candidate.strip():
            thumb_url = candidate.strip()
            break
    if not thumb_url and isinstance(urls, dict):
        for key in ("poster", "thumbnail", "jpg"):
            candidate = urls.get(key)
            if isinstance(candidate, str) and candidate.strip():
                thumb_url = candidate.strip()
                break

    return video_url, preview_url, thumb_url


def normalize_coverr_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Coverr API items into commercial-safe non-AI, non-premium MediaClips."""
    raw_items = payload.get("hits")
    if not isinstance(raw_items, list):
        raw_items = payload.get("videos")
    if not isinstance(raw_items, list):
        raw_items = payload.get("data")
    if not isinstance(raw_items, list):
        return []

    clips: list[MediaClip] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        if bool(item.get("is_premium")):
            continue
        if bool(item.get("is_ai_generated")):
            continue

        verified_license = normalize_commercial_license("Coverr License")
        if verified_license is None:
            continue

        video_id = str(item.get("id") or "").strip()
        if not video_id:
            continue

        video_url, preview_url, thumb_url = _extract_coverr_urls(item)
        if not video_url:
            continue

        width = _coerce_int(item.get("max_width") or item.get("width")) or 1920
        height = _coerce_int(item.get("max_height") or item.get("height")) or 1080
        duration_sec = _coerce_float(item.get("duration") or item.get("duration_sec")) or 8.0

        tags: list[str] = []
        raw_tags = item.get("tags")
        if isinstance(raw_tags, list):
            tags = [str(tag).strip() for tag in raw_tags if str(tag).strip()]
        elif isinstance(raw_tags, str):
            tags = [part.strip() for part in raw_tags.split(",") if part.strip()]

        raw_title = str(item.get("title") or item.get("description") or "").strip()
        lowered_title = raw_title.lower()
        extra_tags = [tag for tag in tags if tag.lower() not in lowered_title]
        if raw_title and extra_tags:
            clip_title = f"{raw_title} — {', '.join(extra_tags[:5])}"
        elif raw_title:
            clip_title = raw_title
        elif tags:
            clip_title = ", ".join(tags[:8])
        else:
            clip_title = f"Coverr video {video_id}"

        slug = str(item.get("slug") or "").strip()
        source_url = str(
            item.get("url")
            or (f"https://coverr.co/videos/{slug}" if slug else f"https://coverr.co/videos/{video_id}")
        )
        creator = str(item.get("creator") or item.get("author") or "Coverr").strip() or "Coverr"

        clips.append(
            MediaClip(
                id=f"coverr:{video_id}",
                provider="coverr",
                provider_id=video_id,
                media_type="video",
                title=clip_title,
                video_url=video_url,
                preview_url=preview_url or video_url,
                thumbnail_url=thumb_url,
                duration_sec=duration_sec,
                trim_start_sec=0.0,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="coverr",
                    creator_name=creator,
                    source_url=source_url,
                    license=verified_license,
                ),
            )
        )
    return clips


async def search_coverr(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    video_format: VideoFormat,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    disabled_providers: Optional[set[str]] = None,
) -> list[MediaClip]:
    """Query Coverr free non-AI videos; raise CoverrQuotaExceededError immediately on 429."""
    if not api_key or not api_key.strip():
        return []

    filter_expr = "-is_ai_generated:true"
    if video_format == "9:16":
        filter_expr = f"{filter_expr},is_vertical:true"

    params = {
        "query": query,
        "urls": "true",
        "filter": filter_expr,
        "page_size": 12,
    }
    headers = {
        "x-api-key": api_key.strip(),
        "Accept": "application/json",
        "User-Agent": FOXET_USER_AGENT,
    }

    last_error: Optional[Exception] = None
    for attempt in range(max(1, max_attempts)):
        async with semaphore:
            if disabled_providers is not None and "coverr" in disabled_providers:
                raise CoverrDisabledError("coverr already disabled for this job.")
            try:
                response = await client.get(
                    COVERR_VIDEOS_URL,
                    params=params,
                    headers=headers,
                    follow_redirects=True,
                )
            except httpx.HTTPError as exc:
                last_error = RuntimeError(f"coverr network error: {format_exception_message(exc)}")
                response = None
            else:
                if response.status_code == 429:
                    if disabled_providers is not None:
                        disabled_providers.add("coverr")
                    raise CoverrQuotaExceededError(
                        "Coverr API hourly quota reached (HTTP 429); pausing Coverr for the remainder of this job."
                    )
                if response.status_code in (401, 403):
                    if disabled_providers is not None:
                        disabled_providers.add("coverr")
                    raise CoverrAuthError(response.status_code)

        if response is not None:
            if response.status_code == 200:
                payload = response.json()
                return normalize_coverr_results(payload if isinstance(payload, dict) else {})
            if response.status_code >= 500:
                last_error = httpx.HTTPStatusError(
                    f"Coverr server error HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
            else:
                return []

        if attempt + 1 < max(1, max_attempts):
            await sleep_fn(0.8 * (2**attempt))

    if last_error is not None:
        raise last_error
    return []


async def fetch_coverr_fresh_download_url(
    video_id: str,
    api_key: str,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Optional[str]:
    """Fetch a fresh signed Coverr download URL at export time via GET /videos/{id}?urls=true."""
    clean_id = (video_id or "").strip()
    clean_key = (api_key or "").strip()
    if not clean_id or not clean_key:
        return None

    url = f"{COVERR_VIDEOS_URL}/{clean_id}"
    headers = {
        "x-api-key": clean_key,
        "Accept": "application/json",
        "User-Agent": FOXET_USER_AGENT,
    }
    params = {"urls": "true"}

    async def _fetch(client: httpx.AsyncClient) -> Optional[str]:
        response = await client.get(
            url,
            params=params,
            headers=headers,
            follow_redirects=True,
        )
        if response.status_code in (401, 403):
            raise CoverrAuthError(response.status_code)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return None
        urls = payload.get("urls")
        if isinstance(urls, dict):
            for key in ("mp4_download", "mp4"):
                candidate = urls.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
        for key in ("mp4_download", "mp4"):
            candidate = payload.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return None

    if http_client is not None:
        return await _fetch(http_client)

    async with create_ipv4_async_client(timeout=20.0) as managed_client:
        return await _fetch(managed_client)
