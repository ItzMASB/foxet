"""Commercial-safe real-photo providers (Openverse, Wikimedia Commons, Wikipedia, NASA)."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.models.timeline import MediaClip, MediaProvider, SourceAttribution, VideoFormat
from app.services.licensing import normalize_commercial_license

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
NASA_IMAGES_API_URL = "https://images-api.nasa.gov/search"

FOXET_HTTP_USER_AGENT = "Foxet/0.2 (local-first B-roll assembler)"
RASTER_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/jpg", "image/png", "image/webp"})
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NASA_RESTRICTED_RE = re.compile(
    r"(non[-_\s]?commercial|all\s+rights\s+reserved|copyrighted|fair[-_\s]?use|restricted)",
    re.IGNORECASE,
)


def _strip_html(text: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", text).split()).strip()


def _parse_retry_after(header_value: Optional[str], attempt: int) -> float:
    if header_value:
        try:
            seconds = float(header_value.strip())
            if seconds >= 0:
                return min(seconds, 10.0)
        except ValueError:
            pass
    return min(4.0, 0.5 * (2**attempt))


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    provider: MediaProvider,
    url: str,
    *,
    params: dict[str, Any],
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> dict[str, Any]:
    last_error: Optional[str] = None
    headers = {"User-Agent": FOXET_HTTP_USER_AGENT}

    for attempt in range(max(1, max_attempts)):
        response: Optional[httpx.Response] = None
        async with semaphore:
            try:
                response = await client.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                last_error = f"{provider} network error: {exc}"

        if response is None:
            if attempt + 1 < max_attempts:
                await sleep_fn(_parse_retry_after(None, attempt))
                continue
            raise RuntimeError(last_error or f"{provider} network error.")

        if response.status_code in (429, 503):
            delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
            last_error = f"{provider} rate-limited/unavailable (HTTP {response.status_code})."
            if attempt + 1 < max_attempts:
                await sleep_fn(delay)
                continue
            raise RuntimeError(last_error)

        if response.status_code >= 400:
            raise RuntimeError(
                f"{provider} search failed (HTTP {response.status_code}): {response.text[:200]}"
            )

        return response.json()

    raise RuntimeError(last_error or f"{provider} search failed.")


def normalize_openverse_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Openverse image results and reject any non-commercial/unknown licenses."""
    clips: list[MediaClip] = []
    for item in payload.get("results") or []:
        provider_id = str(item.get("id") or "").strip()
        image_url = str(item.get("url") or "").strip()
        if not provider_id or not image_url:
            continue

        raw_license = str(item.get("license") or "").strip()
        license_version = str(item.get("license_version") or "").strip()
        combined_license = f"{raw_license} {license_version}".strip()
        normalized_license = normalize_commercial_license(
            combined_license,
            license_url=item.get("license_url"),
        )
        if not normalized_license:
            continue

        width = int(item.get("width") or 1280)
        height = int(item.get("height") or 853)
        if width <= 0 or height <= 0:
            continue

        creator_name = str(item.get("creator") or "Openverse Creator").strip() or "Openverse Creator"
        creator_url = item.get("creator_url")
        source_url = str(
            item.get("foreign_landing_url")
            or item.get("detail_url")
            or f"https://openverse.org/image/{provider_id}"
        )
        thumb = str(item.get("thumbnail") or image_url)
        title = str(item.get("title") or "").strip() or f"Openverse photo {provider_id}"

        clips.append(
            MediaClip(
                id=f"openverse:{provider_id}",
                provider="openverse",
                provider_id=provider_id,
                media_type="image",
                title=title,
                image_url=image_url,
                preview_url=thumb,
                thumbnail_url=thumb,
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="openverse",
                    creator_name=creator_name,
                    creator_url=str(creator_url) if creator_url else None,
                    source_url=source_url,
                    license=normalized_license,
                ),
            )
        )
    return clips


def _extract_wikimedia_clip(
    page: dict[str, Any],
    *,
    provider: MediaProvider,
    provider_id: str,
    title_override: Optional[str] = None,
    source_url_override: Optional[str] = None,
) -> Optional[MediaClip]:
    imageinfo_list = page.get("imageinfo") or []
    if not imageinfo_list:
        return None
    info = imageinfo_list[0]
    mime = str(info.get("mime") or "").lower()
    if mime and mime not in RASTER_MIME_TYPES:
        return None

    image_url = str(info.get("thumburl") or info.get("url") or "").strip()
    if not image_url:
        return None
    width = int(info.get("thumbwidth") or info.get("width") or 0)
    height = int(info.get("thumbheight") or info.get("height") or 0)
    if width <= 0 or height <= 0:
        return None

    meta = info.get("extmetadata") or {}
    non_free_val = str((meta.get("NonFree") or {}).get("value", "")).strip().lower()
    non_free = non_free_val in {"true", "1", "yes"}

    raw_license = " ".join(
        part
        for part in (
            str((meta.get("LicenseShortName") or {}).get("value", "")),
            str((meta.get("License") or {}).get("value", "")),
            str((meta.get("UsageTerms") or {}).get("value", "")),
        )
        if part.strip()
    )
    license_url = str((meta.get("LicenseUrl") or {}).get("value", "")).strip() or None
    normalized_license = normalize_commercial_license(
        raw_license,
        license_url=license_url,
        non_free=non_free,
    )
    if not normalized_license:
        return None

    raw_artist = str((meta.get("Artist") or {}).get("value", "")).strip()
    creator_name = _strip_html(raw_artist) or "Wikimedia Contributor"
    clean_title = (
        title_override
        or str(page.get("title") or "").removeprefix("File:").strip()
        or f"{provider} photo {provider_id}"
    )
    source_url = (
        source_url_override
        or str(info.get("descriptionurl") or "").strip()
        or f"https://commons.wikimedia.org/wiki/File:{provider_id}"
    )
    thumb_url = str(info.get("thumburl") or image_url)

    return MediaClip(
        id=f"{provider}:{provider_id}",
        provider=provider,
        provider_id=provider_id,
        media_type="image",
        title=clean_title,
        image_url=image_url,
        preview_url=thumb_url,
        thumbnail_url=thumb_url,
        width=width,
        height=height,
        aspect_ratio=round(width / height, 4),
        match_score=0.5,
        attribution=SourceAttribution(
            provider=provider,
            creator_name=creator_name[:120],
            creator_url=None,
            source_url=source_url,
            license=normalized_license,
        ),
    )


def normalize_wikimedia_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Wikimedia Commons search results with strict commercial license verification."""
    pages = (payload.get("query") or {}).get("pages") or {}
    if isinstance(pages, list):
        page_iter = pages
    else:
        page_iter = list(pages.values())

    clips: list[MediaClip] = []
    for page in page_iter:
        page_id = str(page.get("pageid") or page.get("title") or "").strip()
        if not page_id:
            continue
        clip = _extract_wikimedia_clip(
            page,
            provider="wikimedia",
            provider_id=page_id,
        )
        if clip is not None:
            clips.append(clip)
    return clips


def normalize_nasa_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize NASA Image and Video Library image results (Public Domain NASA)."""
    items = (payload.get("collection") or {}).get("items") or []
    clips: list[MediaClip] = []

    for item in items:
        data_list = item.get("data") or []
        links = item.get("links") or []
        if not data_list or not links:
            continue
        meta = data_list[0]
        nasa_id = str(meta.get("nasa_id") or "").strip()
        if not nasa_id:
            continue

        # Ensure no third-party copyright/non-commercial notice appears in NASA item metadata.
        combined_notes = " ".join(
            str(meta.get(k) or "")
            for k in ("secondary_creator", "photographer", "description", "title")
        )
        if _NASA_RESTRICTED_RE.search(combined_notes):
            continue

        image_links = [
            lnk
            for lnk in links
            if lnk.get("href") and (lnk.get("render") == "image" or lnk.get("rel") == "preview")
        ]
        if not image_links:
            continue

        image_url = str(image_links[0]["href"]).strip()
        width = int(image_links[0].get("width") or meta.get("width") or 1280)
        height = int(image_links[0].get("height") or meta.get("height") or 853)
        if width <= 0 or height <= 0:
            width, height = 1280, 853

        creator_name = (
            str(meta.get("photographer") or meta.get("secondary_creator") or meta.get("center") or "NASA").strip()
            or "NASA"
        )
        title = str(meta.get("title") or "").strip() or f"NASA photo {nasa_id}"

        clips.append(
            MediaClip(
                id=f"nasa:{nasa_id}",
                provider="nasa",
                provider_id=nasa_id,
                media_type="image",
                title=title,
                image_url=image_url,
                preview_url=image_url,
                thumbnail_url=image_url,
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="nasa",
                    creator_name=creator_name,
                    creator_url="https://images.nasa.gov/",
                    source_url=f"https://images.nasa.gov/details/{nasa_id}",
                    license="Public Domain (NASA)",
                ),
            )
        )
    return clips


async def search_openverse(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "openverse",
        OPENVERSE_API_URL,
        params={
            "q": query,
            "license_type": "commercial",
            "page_size": 10,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    return normalize_openverse_results(payload)


async def search_wikimedia(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "wikimedia",
        WIKIMEDIA_API_URL,
        params={
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": query,
            "gsrlimit": 10,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata|mime",
            "iiurlwidth": 1280,
            "format": "json",
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    return normalize_wikimedia_results(payload)


async def search_wikipedia(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    page_payload = await _get_json_with_retry(
        client,
        semaphore,
        "wikipedia",
        WIKIPEDIA_API_URL,
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 5,
            "prop": "pageimages|info",
            "piprop": "original|thumbnail|name",
            "pithumbsize": 1280,
            "inprop": "url",
            "format": "json",
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    raw_pages = (page_payload.get("query") or {}).get("pages") or {}
    pages_list = raw_pages if isinstance(raw_pages, list) else list(raw_pages.values())

    file_to_page: dict[str, dict[str, Any]] = {}
    for page in pages_list:
        page_image = str(page.get("pageimage") or "").strip()
        if page_image:
            file_to_page[f"File:{page_image}"] = page

    if not file_to_page:
        return []

    info_payload = await _get_json_with_retry(
        client,
        semaphore,
        "wikipedia",
        WIKIPEDIA_API_URL,
        params={
            "action": "query",
            "titles": "|".join(file_to_page.keys()),
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata|mime",
            "iiurlwidth": 1280,
            "format": "json",
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    raw_info_pages = (info_payload.get("query") or {}).get("pages") or {}
    info_list = raw_info_pages if isinstance(raw_info_pages, list) else list(raw_info_pages.values())

    clips: list[MediaClip] = []
    for info_page in info_list:
        file_title = str(info_page.get("title") or "").strip()
        matched_article = file_to_page.get(file_title)
        if matched_article is None:
            # Handle underscore vs space normalization returned by MediaWiki.
            normalized_key = file_title.replace(" ", "_")
            for candidate_key, candidate_page in file_to_page.items():
                if candidate_key.replace(" ", "_") == normalized_key:
                    matched_article = candidate_page
                    break

        page_id = str(
            (matched_article or {}).get("pageid")
            or info_page.get("pageid")
            or file_title
        ).strip()
        article_title = str((matched_article or {}).get("title") or file_title.removeprefix("File:")).strip()
        article_url = str((matched_article or {}).get("fullurl") or "").strip() or None

        clip = _extract_wikimedia_clip(
            info_page,
            provider="wikipedia",
            provider_id=page_id,
            title_override=article_title,
            source_url_override=article_url,
        )
        if clip is not None:
            clips.append(clip)

    return clips


async def search_nasa(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "nasa",
        NASA_IMAGES_API_URL,
        params={
            "q": query,
            "media_type": "image",
            "page_size": 10,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    return normalize_nasa_results(payload)
