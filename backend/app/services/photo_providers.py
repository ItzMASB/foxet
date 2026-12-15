"""Commercial-safe real-photo & archive providers (Openverse, Wikimedia, Wikipedia, NASA, Smithsonian, Europeana)."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.config import FOXET_USER_AGENT
from app.models.timeline import MediaClip, MediaProvider, SourceAttribution, VideoFormat
from app.services.licensing import normalize_commercial_license

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
NASA_IMAGES_API_URL = "https://images-api.nasa.gov/search"
SMITHSONIAN_API_URL = "https://api.si.edu/openaccess/api/v1.0/search"
EUROPEANA_API_URL = "https://api.europeana.eu/record/v2/search.json"

FOXET_HTTP_USER_AGENT = FOXET_USER_AGENT
RASTER_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/jpg", "image/png", "image/webp"})
_RASTER_EXT_RE = re.compile(r"\.(?:jpe?g|png|webp)(?:$|\?)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NASA_RESTRICTED_RE = re.compile(
    r"(non[-_\s]?commercial|all\s+rights\s+reserved|copyrighted|fair[-_\s]?use|restricted)",
    re.IGNORECASE,
)
_JUNK_OR_AI_PHOTO_RE = re.compile(
    r"\b(?:lego|toys?|sculptures?|statues?|memes?|screenshots?|illustrations?|"
    r"drawings?|cartoons?|vectors?|3d[-_\s]?renders?|cgi|ai[-_\s]?generated|"
    r"midjourney|stable[-_\s]?diffusion|dall[-_\s]?e|dalle|clipart|sketch(?:es)?)\b",
    re.IGNORECASE,
)
_NASA_EVENT_PR_RE = re.compile(
    r"\b(?:ceremony|awards?|speaks?|speech|audience|briefings?|ribbon[-_\s]?cutting|"
    r"stennis|town[-_\s]?hall|employees|conferences?|podium|auditorium|panel[-_\s]?discussion|"
    r"reception|signing)\b",
    re.IGNORECASE,
)
_NASA_EVENT_PROMPT_RE = re.compile(
    r"\b(?:speech|speaks?|conference|ceremony|briefing|award|town\s+hall|audience)\b",
    re.IGNORECASE,
)
OPENVERSE_ASPECT_RATIOS: dict[VideoFormat, str] = {
    "16:9": "wide",
    "9:16": "tall",
    "1:1": "square",
}


def _strip_html(text: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", text).split()).strip()


def _redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    sanitized = text
    for secret in secrets:
        clean = secret.strip()
        if clean:
            sanitized = sanitized.replace(clean, "***")
    sanitized = re.sub(r"(wskey|api_key)=[^&\s]+", r"\1=***", sanitized, flags=re.IGNORECASE)
    return sanitized


def _is_junk_or_ai_text(*texts: Any) -> bool:
    combined = " ".join(str(part or "") for part in texts if part)
    return bool(_JUNK_OR_AI_PHOTO_RE.search(combined))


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
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    last_error: Optional[str] = None
    headers = {"User-Agent": FOXET_USER_AGENT}

    for attempt in range(max(1, max_attempts)):
        response: Optional[httpx.Response] = None
        async with semaphore:
            try:
                response = await client.get(
                    url,
                    params=params,
                    headers=headers,
                    follow_redirects=True,
                )
            except httpx.HTTPError as exc:
                last_error = f"{provider} network error: {_redact_secrets(str(exc), secrets)}"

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
            body_preview = _redact_secrets(response.text[:200], secrets)
            raise RuntimeError(
                f"{provider} search failed (HTTP {response.status_code}): {body_preview}"
            )

        return response.json()

    raise RuntimeError(last_error or f"{provider} search failed.")


def normalize_openverse_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Openverse image results and reject non-commercial/unknown/AI/junk images."""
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

        tags_list: list[str] = []
        for raw_tag in item.get("tags") or []:
            if isinstance(raw_tag, dict) and raw_tag.get("name"):
                tags_list.append(str(raw_tag["name"]))
            elif isinstance(raw_tag, str):
                tags_list.append(raw_tag)

        raw_title = str(item.get("title") or "").strip()
        category = str(item.get("category") or "").strip()
        if _is_junk_or_ai_text(raw_title, category, " ".join(tags_list)):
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
        title = raw_title or f"Openverse photo {provider_id}"
        if tags_list:
            extra_tags = [t.strip() for t in tags_list if t.strip() and t.strip().lower() not in title.lower()]
            if extra_tags:
                title = f"{title} — {', '.join(extra_tags[:4])}"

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

    full_url = str(info.get("url") or "").strip()
    thumb_candidate = str(info.get("thumburl") or "").strip()
    image_url = full_url or thumb_candidate
    if not image_url:
        return None

    width = int(info.get("width") or info.get("thumbwidth") or 0)
    height = int(info.get("height") or info.get("thumbheight") or 0)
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
    desc_text = _strip_html(str((meta.get("ImageDescription") or {}).get("value", "")))
    if _is_junk_or_ai_text(clean_title, desc_text):
        return None

    source_url = (
        source_url_override
        or str(info.get("descriptionurl") or "").strip()
        or f"https://commons.wikimedia.org/wiki/File:{provider_id}"
    )
    thumb_url = thumb_candidate or image_url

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
    page_iter = pages if isinstance(pages, list) else list(pages.values())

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


def normalize_nasa_results(
    payload: dict[str, Any],
    *,
    allow_event_photos: bool = False,
) -> list[MediaClip]:
    """Normalize NASA Image and Video Library image results while filtering PR/ceremony/AI clutter."""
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

        keywords_str = " ".join(str(k) for k in (meta.get("keywords") or []) if k)
        combined_notes = " ".join(
            str(meta.get(k) or "")
            for k in ("secondary_creator", "photographer", "description", "title")
        )
        full_text = f"{combined_notes} {keywords_str}"
        if _NASA_RESTRICTED_RE.search(combined_notes):
            continue
        if _is_junk_or_ai_text(full_text):
            continue
        if not allow_event_photos and _NASA_EVENT_PR_RE.search(full_text):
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


def normalize_smithsonian_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Smithsonian Open Access results, accepting only verified CC0 high-res images."""
    rows = (payload.get("response") or {}).get("rows") or []
    clips: list[MediaClip] = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("id") or "").strip()
        if not row_id:
            continue

        content = row.get("content") or {}
        dnr = content.get("descriptiveNonRepeating") or {}
        online_media = dnr.get("online_media") or {}
        media_list = online_media.get("media") or []
        if not isinstance(media_list, list) or not media_list:
            continue

        row_usage = str((dnr.get("metadata_usage") or {}).get("access") or "").strip()
        chosen_image_url: Optional[str] = None
        chosen_thumb_url: Optional[str] = None
        width = 1600
        height = 1067

        for media in media_list:
            if not isinstance(media, dict):
                continue
            media_type = str(media.get("type") or "").strip().lower()
            if media_type and media_type != "images":
                continue

            media_usage = str((media.get("usage") or {}).get("access") or row_usage).strip()
            if media_usage.upper() != "CC0":
                continue

            best_res_url: Optional[str] = None
            best_res_area = 0
            best_w = 0
            best_h = 0
            for res in media.get("resources") or []:
                if not isinstance(res, dict):
                    continue
                res_url = str(res.get("url") or "").strip()
                res_label = str(res.get("label") or "").lower()
                if not res_url.startswith("http"):
                    continue
                if any(bad in res_url.lower() or bad in res_label for bad in ("tiff", ".tif", "svg", ".pdf", "3d")):
                    continue
                rw = int(res.get("width") or 0)
                rh = int(res.get("height") or 0)
                area = rw * rh if rw > 0 and rh > 0 else (1920 * 1080 if "high" in res_label or "screen" in res_label else 1)
                if area >= best_res_area:
                    best_res_area = area
                    best_res_url = res_url
                    best_w = rw
                    best_h = rh

            direct_url = best_res_url or str(media.get("content") or "").strip()
            if not direct_url.startswith("http"):
                continue
            if any(bad in direct_url.lower() for bad in (".svg", ".pdf", ".tif")):
                continue

            chosen_image_url = direct_url
            chosen_thumb_url = str(media.get("thumbnail") or direct_url).strip()
            if best_w > 0 and best_h > 0:
                width, height = best_w, best_h
            break

        if not chosen_image_url:
            continue

        verified_license = normalize_commercial_license("CC0")
        if not verified_license:
            continue

        title = str(row.get("title") or "").strip() or f"Smithsonian object {row_id}"
        if _is_junk_or_ai_text(title):
            continue

        creator_name = "Smithsonian Institution"
        freetext = content.get("freetext") or {}
        names = freetext.get("name") or []
        if isinstance(names, list) and names and isinstance(names[0], dict):
            val = str(names[0].get("content") or "").strip()
            if val:
                creator_name = val

        source_url = str(
            dnr.get("record_link")
            or row.get("url")
            or f"https://www.si.edu/object/{row_id}"
        ).strip()
        if not source_url.startswith("http"):
            source_url = f"https://www.si.edu/object/{row_id}"

        clips.append(
            MediaClip(
                id=f"smithsonian:{row_id}",
                provider="smithsonian",
                provider_id=row_id,
                media_type="image",
                title=title,
                image_url=chosen_image_url,
                preview_url=chosen_thumb_url or chosen_image_url,
                thumbnail_url=chosen_thumb_url or chosen_image_url,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="smithsonian",
                    creator_name=creator_name[:120],
                    creator_url="https://www.si.edu/openaccess",
                    source_url=source_url,
                    license=verified_license,
                ),
            )
        )
    return clips


def normalize_europeana_results(payload: dict[str, Any]) -> list[MediaClip]:
    """Normalize Europeana open-reusable records and verify rights against commercial allow-list."""
    items = payload.get("items") or []
    clips: list[MediaClip] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "").strip()
        if not item_id:
            continue

        rights_list = item.get("rights") or []
        if not isinstance(rights_list, list) or not rights_list:
            continue
        normalized_license: Optional[str] = None
        for right_uri in rights_list:
            candidate_license = normalize_commercial_license(str(right_uri), license_url=str(right_uri))
            if candidate_license:
                normalized_license = candidate_license
            else:
                normalized_license = None
                break
        if not normalized_license:
            continue

        shown_by = [
            str(u).strip()
            for u in (item.get("edmIsShownBy") or [])
            if isinstance(u, str) and str(u).strip().startswith("http")
        ]
        previews = [
            str(u).strip()
            for u in (item.get("edmPreview") or [])
            if isinstance(u, str) and str(u).strip().startswith("http")
        ]
        image_url = shown_by[0] if shown_by else (previews[0] if previews else "")
        if not image_url:
            continue
        if any(bad in image_url.lower() for bad in (".svg", ".pdf", ".tif")):
            continue
        thumb_url = previews[0] if previews else image_url

        raw_titles = item.get("title") or []
        title = str(raw_titles[0]).strip() if raw_titles else f"Europeana archive {item_id}"
        if _is_junk_or_ai_text(title):
            continue

        creators = item.get("dcCreator") or []
        creator_name = (
            str(creators[0]).strip()
            if creators
            else str((item.get("dataProvider") or ["Europeana Contributor"])[0]).strip()
        ) or "Europeana Contributor"

        shown_at = item.get("edmIsShownAt") or []
        source_url = str(
            item.get("guid")
            or (shown_at[0] if shown_at else "")
            or f"https://www.europeana.eu/item{item_id}"
        )

        width = int(item.get("width") or 1280)
        height = int(item.get("height") or 853)
        if width <= 0 or height <= 0:
            width, height = 1280, 853

        safe_id = item_id.lstrip("/")
        clips.append(
            MediaClip(
                id=f"europeana:{safe_id}",
                provider="europeana",
                provider_id=safe_id,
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
                    provider="europeana",
                    creator_name=creator_name[:120],
                    creator_url="https://www.europeana.eu/",
                    source_url=source_url,
                    license=normalized_license,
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
    video_format: VideoFormat = "16:9",
) -> list[MediaClip]:
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "openverse",
        OPENVERSE_API_URL,
        params={
            "q": query,
            "license_type": "commercial",
            "category": "photograph",
            "size": "large",
            "aspect_ratio": OPENVERSE_ASPECT_RATIOS[video_format],
            "page_size": 12,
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
            "iiurlwidth": 1920,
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
            "pithumbsize": 1920,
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
            "iiurlwidth": 1920,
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
    spoken_line: str = "",
) -> list[MediaClip]:
    cleaned = query.strip()
    if not cleaned or cleaned.lower() == "nasa":
        return []

    allow_events = bool(_NASA_EVENT_PROMPT_RE.search(spoken_line or cleaned))
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "nasa",
        NASA_IMAGES_API_URL,
        params={
            "q": cleaned,
            "media_type": "image",
            "page_size": 12,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
    )
    return normalize_nasa_results(payload, allow_event_photos=allow_events)


async def search_smithsonian(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    clean_key = (api_key or "").strip()
    if not clean_key or not query.strip():
        return []
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "smithsonian",
        SMITHSONIAN_API_URL,
        params={
            "q": query.strip(),
            "api_key": clean_key,
            "rows": 12,
            "online_media_type": "Images",
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        secrets=(clean_key,),
    )
    return normalize_smithsonian_results(payload)


async def search_europeana(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
) -> list[MediaClip]:
    clean_key = (api_key or "").strip()
    if not clean_key or not query.strip():
        return []
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "europeana",
        EUROPEANA_API_URL,
        params={
            "wskey": clean_key,
            "query": query.strip(),
            "reusability": "open",
            "media": "true",
            "thumbnail": "true",
            "rows": 12,
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        secrets=(clean_key,),
    )
    return normalize_europeana_results(payload)
