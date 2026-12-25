"""Commercial-safe real-photo & archive providers (Openverse, Wikimedia, Wikipedia, NASA, Smithsonian, Europeana)."""

from __future__ import annotations

import asyncio
import email.utils
import re
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import quote, urlparse

import httpx

from app.config import FOXET_USER_AGENT
from app.models.timeline import MediaClip, MediaProvider, SourceAttribution, VideoFormat
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.licensing import normalize_commercial_license

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_REST_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary"
NASA_IMAGES_API_URL = "https://images-api.nasa.gov/search"
SMITHSONIAN_API_URL = "https://api.si.edu/openaccess/api/v1.0/search"
EUROPEANA_API_URL = "https://api.europeana.eu/record/v2/search.json"

FOXET_HTTP_USER_AGENT = FOXET_USER_AGENT
RASTER_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/jpg", "image/png", "image/webp"})


def create_photo_http_client(timeout: float = 20.0) -> httpx.AsyncClient:
    """Create the default IPv4-bound httpx.AsyncClient used for photo & Wikimedia archive requests."""
    return create_ipv4_async_client(timeout=timeout)
_RASTER_EXT_RE = re.compile(r"\.(?:jpe?g|png|webp)(?:$|\?)", re.IGNORECASE)
_BAD_ASSET_URL_RE = re.compile(r"\.(?:svg|pdf|tiff?|gif)(?:$|\?)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NASA_RESTRICTED_RE = re.compile(
    r"(non[-_\s]?commercial|all\s+rights\s+reserved|copyrighted|fair[-_\s]?use|restricted)",
    re.IGNORECASE,
)
_JUNK_OR_AI_PHOTO_RE = re.compile(
    r"\b(?:lego|toys?|memes?|screenshots?|cartoons?|vectors?|3d[-_\s]?renders?|"
    r"cgi|ai[-_\s]?generated|midjourney|stable[-_\s]?diffusion|dall[-_\s]?e|dalle|clipart)\b",
    re.IGNORECASE,
)
_HISTORICAL_ARTWORK_RE = re.compile(
    r"\b(?:engravings?|engraved|etchings?|etched|paintings?|painted|lithographs?|lithography|"
    r"chromolithographs?|woodcuts?|woodblocks?|watercolou?rs?|oil\s+on\s+(?:canvas|panel|wood)|"
    r"tempera|pinxt|pinxit|sculp|sculpsit|delin|fecit|museum\s+prints?|prints?|drawings?|"
    r"sketch(?:es)?|frescoe?s?|murals?|statues?|sculptures?|manuscripts?|codex|"
    r"illustrations?|mezzotints?|aquatints?|copperplates?)\b",
    re.IGNORECASE,
)
_ARTWORK_INTENT_RE = re.compile(
    r"\b(?:paintings?|artworks?|fine\s+art|art\s+history|artists?|sculptures?|statues?|"
    r"frescoe?s?|murals?|engravings?|etchings?|lithographs?|woodcuts?|watercolou?rs?|"
    r"oil\s+on\s+(?:canvas|panel|wood)|manuscripts?|museum\s+prints?|art\s+prints?|"
    r"drawings?|sketch(?:es)?|illustrations?|art\s+gallery)\b",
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

_DNS_CONNECT_MARKERS: tuple[str, ...] = (
    "getaddrinfo failed",
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "failed to resolve",
    "could not resolve host",
    "connection refused",
    "connecterror",
    "network is unreachable",
    "no route to host",
    "connection reset",
    "10054",
    "forcibly closed",
)


_DNS_LOOKUP_MARKERS: tuple[str, ...] = (
    "getaddrinfo failed",
    "errno 11001",
    "11001",
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "failed to resolve",
    "could not resolve host",
)


class ProviderConnectionError(RuntimeError):
    """Raised when a media/photo provider hits a DNS or network connectivity failure."""

    def __init__(self, provider: MediaProvider, reason: str) -> None:
        super().__init__(reason)
        self.provider = provider
        self.reason = reason


class ProviderPausedError(RuntimeError):
    """Raised immediately when a provider has already been paused by the circuit breaker."""

    def __init__(self, provider: MediaProvider) -> None:
        super().__init__(f"{provider} paused for the remainder of this job due to repeated connection errors.")
        self.provider = provider


class ProviderRateLimitedError(ProviderPausedError):
    """Raised when a provider returns HTTP 429 and enters a cooldown or job-level pause."""

    def __init__(
        self,
        provider: MediaProvider,
        *,
        retry_after_sec: Optional[float] = None,
        permanent: bool = False,
    ) -> None:
        super().__init__(provider)
        self.retry_after_sec = retry_after_sec
        self.permanent = permanent


def is_dns_lookup_error(exc_or_text: BaseException | str) -> bool:
    """Return True strictly for DNS resolution failures (excluding TCP resets like WinError 10054)."""
    if isinstance(exc_or_text, str):
        lowered = exc_or_text.lower()
        return any(marker in lowered for marker in _DNS_LOOKUP_MARKERS)

    seen: set[int] = set()
    curr: Optional[BaseException] = exc_or_text
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if isinstance(curr, socket.gaierror):
            return True
        msg = str(curr).lower()
        if any(marker in msg for marker in _DNS_LOOKUP_MARKERS):
            return True
        curr = curr.__cause__ or curr.__context__
    return False


def is_dns_or_connect_error(exc: BaseException) -> bool:
    """Return True when exc represents a DNS lookup, TCP reset, or socket connection failure."""
    seen: set[int] = set()
    curr: Optional[BaseException] = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if isinstance(
            curr,
            (
                ProviderConnectionError,
                httpx.ConnectError,
                httpx.ConnectTimeout,
                socket.gaierror,
                ConnectionError,
            ),
        ):
            return True
        msg = str(curr).lower()
        if isinstance(curr, (httpx.ReadError, httpx.RemoteProtocolError)):
            if any(marker in msg for marker in _DNS_CONNECT_MARKERS) or isinstance(
                curr.__cause__, ConnectionResetError
            ):
                return True
        if any(marker in msg for marker in _DNS_CONNECT_MARKERS):
            return True
        curr = curr.__cause__ or curr.__context__
    return False


class ProviderCircuitBreaker:
    """Per-job circuit breaker handling DNS/connection pauses and HTTP 429 cooldown windows."""

    def __init__(
        self,
        *,
        max_connection_failures: int = 2,
        rate_limit_cooldown_sec: float = 65.0,
        max_rate_limit_bursts: int = 2,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._max_failures = max(1, max_connection_failures)
        self._rate_limit_cooldown_sec = max(1.0, float(rate_limit_cooldown_sec))
        self._max_rate_limit_bursts = max(1, int(max_rate_limit_bursts))
        self._clock_fn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._failure_counts: dict[MediaProvider, int] = {}
        self._paused: set[MediaProvider] = set()
        self._single_errors: dict[MediaProvider, str] = {}
        self._pause_warnings: dict[MediaProvider, str] = {}
        self._cooldown_until: dict[MediaProvider, float] = {}
        self._rate_limit_bursts: dict[MediaProvider, int] = {}
        self._rate_limit_warnings: dict[MediaProvider, list[str]] = {}

    def is_paused(self, provider: MediaProvider) -> bool:
        with self._lock:
            if provider in self._paused:
                return True
            deadline = self._cooldown_until.get(provider)
            if deadline is not None:
                if float(self._clock_fn()) < deadline:
                    return True
                self._cooldown_until.pop(provider, None)
            return False

    def record_rate_limit(
        self,
        provider: MediaProvider,
        *,
        retry_after_sec: Optional[float] = None,
        default_cooldown_sec: Optional[float] = None,
    ) -> tuple[bool, float]:
        """Record an HTTP 429 burst; cooldown first burst without double-counting concurrent 429s, pause permanently on max bursts."""
        with self._lock:
            if provider in self._paused:
                return (True, 0.0)
            now = float(self._clock_fn())
            active_deadline = self._cooldown_until.get(provider, 0.0)
            if now < active_deadline:
                return (False, max(0.0, active_deadline - now))

            bursts = self._rate_limit_bursts.get(provider, 0) + 1
            self._rate_limit_bursts[provider] = bursts
            cooldown_sec = (
                float(retry_after_sec)
                if (retry_after_sec is not None and retry_after_sec > 0)
                else float(
                    default_cooldown_sec
                    if default_cooldown_sec is not None
                    else self._rate_limit_cooldown_sec
                )
            )
            bucket = self._rate_limit_warnings.setdefault(provider, [])
            if bursts >= self._max_rate_limit_bursts:
                self._paused.add(provider)
                self._cooldown_until.pop(provider, None)
                msg = (
                    f"{provider} paused for the rest of this job after "
                    f"{bursts} HTTP 429 rate-limit bursts."
                )
                if msg not in bucket:
                    bucket.append(msg)
                return (True, 0.0)

            self._cooldown_until[provider] = now + cooldown_sec
            msg = (
                f"{provider} rate-limited (HTTP 429); pausing {provider} for "
                f"{int(round(cooldown_sec))}s before retrying."
            )
            if msg not in bucket:
                bucket.append(msg)
            return (False, cooldown_sec)

    def record_connection_failure(self, provider: MediaProvider, error_text: str) -> bool:
        """Record a DNS/connect error; returns True once threshold pauses the provider."""
        clean_reason = " ".join((error_text or "").split())[:160] or "connection error"
        with self._lock:
            if provider in self._paused:
                return True
            if provider == "wikimedia" and is_dns_lookup_error(error_text):
                self._failure_counts[provider] = self._failure_counts.get(provider, 0) + 1
                self._paused.add(provider)
                self._single_errors.pop(provider, None)
                self._pause_warnings[provider] = (
                    "Wikimedia paused for this job: DNS resolution failed for "
                    "commons.wikimedia.org (try switching DNS to Cloudflare 1.1.1.1 "
                    "or Google 8.8.8.8); falling back to Pixabay/Pexels/Unsplash/Openverse photos."
                )
                return True

            count = self._failure_counts.get(provider, 0) + 1
            self._failure_counts[provider] = count
            if count >= self._max_failures:
                self._paused.add(provider)
                self._single_errors.pop(provider, None)
                self._pause_warnings[provider] = (
                    f"{provider} paused for the rest of this job after {count} "
                    f"DNS/connection failures ({clean_reason})."
                )
                return True
            self._single_errors.setdefault(
                provider,
                f"{provider} search warning (connection failure): {clean_reason}",
            )
            return False

    def collect_warnings(self) -> list[str]:
        """Return concise deduplicated warnings per affected provider."""
        with self._lock:
            warnings = list(self._pause_warnings.values())
            for provider, msg in self._single_errors.items():
                if provider not in self._paused:
                    warnings.append(msg)
            for messages in self._rate_limit_warnings.values():
                warnings.extend(messages)
            return list(dict.fromkeys(warnings))


def scene_requests_artwork(
    spoken_line: str = "",
    story_theme: Optional[str] = None,
    visual_query: str = "",
) -> bool:
    """Return True only when the scene or theme explicitly calls for art, paintings, or museum artwork."""
    combined = " ".join(part for part in (spoken_line, story_theme or "", visual_query) if part)
    return bool(_ARTWORK_INTENT_RE.search(combined))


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


def is_non_photo_or_artwork(*texts: Any, allow_artwork: bool = False) -> bool:
    """Reject AI/CGI/junk clips always, and reject paintings/engravings/prints unless allow_artwork=True."""
    combined = " ".join(str(part or "") for part in texts if part)
    if _JUNK_OR_AI_PHOTO_RE.search(combined):
        return True
    if not allow_artwork and _HISTORICAL_ARTWORK_RE.search(combined):
        return True
    return False


def _is_junk_or_ai_text(*texts: Any, allow_artwork: bool = False) -> bool:
    return is_non_photo_or_artwork(*texts, allow_artwork=allow_artwork)


def _parse_retry_after(header_value: Optional[str], attempt: int) -> float:
    if header_value:
        try:
            seconds = float(header_value.strip())
            if seconds >= 0:
                return min(seconds, 10.0)
        except ValueError:
            pass
    return min(4.0, 0.5 * (2**attempt))


def _parse_retry_after_cooldown(
    header_value: Optional[str],
    *,
    default_sec: float = 65.0,
    max_sec: float = 300.0,
) -> float:
    if header_value:
        raw = header_value.strip()
        if raw:
            try:
                seconds = float(raw)
                if seconds > 0:
                    return min(max_sec, max(1.0, seconds))
            except ValueError:
                try:
                    dt = email.utils.parsedate_to_datetime(raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt - datetime.now(timezone.utc)).total_seconds()
                    if delta > 0:
                        return min(max_sec, max(1.0, delta))
                except (TypeError, ValueError):
                    pass
    return default_sec


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    provider: MediaProvider,
    url: str,
    *,
    params: Optional[dict[str, Any]],
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    secrets: tuple[str, ...] = (),
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
    extra_headers: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    last_error: Optional[str] = None
    headers = {
        "User-Agent": FOXET_USER_AGENT,
        "Api-User-Agent": FOXET_USER_AGENT,
    }
    if extra_headers:
        headers.update(extra_headers)

    async def _do_request(target_client: httpx.AsyncClient) -> httpx.Response:
        return await target_client.get(
            url,
            params=params,
            headers=headers,
            follow_redirects=True,
        )

    for attempt in range(max(1, max_attempts)):
        response: Optional[httpx.Response] = None
        async with semaphore:
            if circuit_breaker is not None and circuit_breaker.is_paused(provider):
                raise ProviderPausedError(provider)
            try:
                response = await _do_request(client)
            except httpx.HTTPError as exc:
                # If a live HTTP transport stalled on IPv6 for Wikimedia/Wikipedia, retry once over IPv4.
                transport = getattr(client, "_transport", None)
                if (
                    provider in ("wikimedia", "wikipedia")
                    and is_dns_or_connect_error(exc)
                    and isinstance(transport, httpx.AsyncHTTPTransport)
                ):
                    try:
                        async with create_ipv4_async_client(timeout=20.0, headers=extra_headers) as ipv4_client:
                            response = await _do_request(ipv4_client)
                    except httpx.HTTPError as ipv4_exc:
                        exc = ipv4_exc
                    else:
                        exc = None  # type: ignore[assignment]

                if response is None and exc is not None:
                    safe_msg = _redact_secrets(format_exception_message(exc), secrets)
                    if is_dns_or_connect_error(exc):
                        if circuit_breaker is not None:
                            circuit_breaker.record_connection_failure(
                                provider,
                                f"{provider} network error: {safe_msg}",
                            )
                        raise ProviderConnectionError(provider, f"{provider} network error: {safe_msg}") from exc
                    last_error = f"{provider} network error: {safe_msg}"

        if response is None:
            if attempt + 1 < max(1, max_attempts):
                await sleep_fn(_parse_retry_after(None, attempt))
                continue
            raise RuntimeError(last_error or f"{provider} network error.")

        if response.status_code == 429 and provider == "openverse" and circuit_breaker is not None:
            retry_after = _parse_retry_after_cooldown(
                response.headers.get("Retry-After"),
                default_sec=65.0,
            )
            permanent, applied = circuit_breaker.record_rate_limit(
                provider,
                retry_after_sec=retry_after,
                default_cooldown_sec=65.0,
            )
            raise ProviderRateLimitedError(
                provider,
                retry_after_sec=applied,
                permanent=permanent,
            )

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


def normalize_openverse_results(
    payload: dict[str, Any],
    *,
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize Openverse image results and reject non-commercial/AI/junk/artwork images."""
    clips: list[MediaClip] = []
    for item in payload.get("results") or []:
        provider_id = str(item.get("id") or "").strip()
        image_url = str(item.get("url") or "").strip()
        if not provider_id or not image_url:
            continue
        if _BAD_ASSET_URL_RE.search(urlparse(image_url).path):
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
        creator_name = str(item.get("creator") or "Openverse Creator").strip() or "Openverse Creator"
        if is_non_photo_or_artwork(
            raw_title,
            category,
            creator_name,
            " ".join(tags_list),
            allow_artwork=allow_artwork,
        ):
            continue

        width = int(item.get("width") or 1280)
        height = int(item.get("height") or 853)
        if width <= 0 or height <= 0:
            continue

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
    allow_artwork: bool = False,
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
    if not image_url or _BAD_ASSET_URL_RE.search(urlparse(image_url).path):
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
    categories_text = _strip_html(str((meta.get("Categories") or {}).get("value", "")))
    object_name = _strip_html(str((meta.get("ObjectName") or {}).get("value", "")))
    if is_non_photo_or_artwork(
        clean_title,
        desc_text,
        creator_name,
        categories_text,
        object_name,
        allow_artwork=allow_artwork,
    ):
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


def normalize_wikimedia_results(
    payload: dict[str, Any],
    *,
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize Wikimedia Commons search results with strict commercial license & artwork verification."""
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
            allow_artwork=allow_artwork,
        )
        if clip is not None:
            clips.append(clip)
    return clips


def normalize_nasa_results(
    payload: dict[str, Any],
    *,
    allow_event_photos: bool = False,
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize NASA Image and Video Library image results while filtering PR/ceremony/AI/artwork clutter."""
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
        if is_non_photo_or_artwork(full_text, allow_artwork=allow_artwork):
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


def _flatten_smithsonian_field(entries: Any) -> str:
    if isinstance(entries, str):
        return entries
    if not isinstance(entries, list):
        return ""
    parts: list[str] = []
    for entry in entries:
        if isinstance(entry, str):
            parts.append(entry)
        elif isinstance(entry, dict):
            val = entry.get("content") or entry.get("label") or ""
            if val:
                parts.append(str(val))
    return " ".join(parts)


def normalize_smithsonian_results(
    payload: dict[str, Any],
    *,
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize Smithsonian Open Access results, accepting only verified CC0 high-res photographs."""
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
        creator_name = "Smithsonian Institution"
        freetext = content.get("freetext") or {}
        names = freetext.get("name") or []
        if isinstance(names, list) and names and isinstance(names[0], dict):
            val = str(names[0].get("content") or "").strip()
            if val:
                creator_name = val

        indexed_structured = content.get("indexedStructured") or {}
        extra_meta_text = " ".join(
            part
            for part in (
                _flatten_smithsonian_field(indexed_structured.get("object_type")),
                _flatten_smithsonian_field(freetext.get("objectType")),
                _flatten_smithsonian_field(freetext.get("physicalDescription")),
                _flatten_smithsonian_field(freetext.get("notes")),
            )
            if part
        )
        if is_non_photo_or_artwork(
            title,
            creator_name,
            extra_meta_text,
            allow_artwork=allow_artwork,
        ):
            continue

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


def normalize_europeana_results(
    payload: dict[str, Any],
    *,
    allow_artwork: bool = False,
) -> list[MediaClip]:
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
        creators = item.get("dcCreator") or []
        creator_name = (
            str(creators[0]).strip()
            if creators
            else str((item.get("dataProvider") or ["Europeana Contributor"])[0]).strip()
        ) or "Europeana Contributor"
        extra_meta = " ".join(
            str(entry)
            for field_name in ("dcDescription", "dcSubject", "dcType")
            for entry in (
                item.get(field_name)
                if isinstance(item.get(field_name), list)
                else ([item.get(field_name)] if item.get(field_name) else [])
            )
        )
        if is_non_photo_or_artwork(
            title,
            creator_name,
            extra_meta,
            allow_artwork=allow_artwork,
        ):
            continue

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
    *,
    strict_aspect: bool = True,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> list[MediaClip]:
    params: dict[str, Any] = {
        "q": query,
        "license_type": "commercial",
        "category": "photograph",
        "size": "large",
        "page_size": 12,
    }
    if strict_aspect:
        params["aspect_ratio"] = OPENVERSE_ASPECT_RATIOS[video_format]
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "openverse",
        OPENVERSE_API_URL,
        params=params,
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        circuit_breaker=circuit_breaker,
    )
    return normalize_openverse_results(payload, allow_artwork=allow_artwork)


async def search_wikimedia(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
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
        circuit_breaker=circuit_breaker,
    )
    return normalize_wikimedia_results(payload, allow_artwork=allow_artwork)


def _is_safe_wikipedia_rest_image(image_url: str, summary: dict[str, Any]) -> bool:
    parsed = urlparse(image_url)
    path_lower = parsed.path.lower()
    if _BAD_ASSET_URL_RE.search(path_lower):
        return False
    # Fair-use / non-free local English Wikipedia images live under /wikipedia/en/ and must never be used.
    if "/wikipedia/en/" in path_lower or "/nonfree/" in path_lower:
        return False
    combined = " ".join(
        str(summary.get(k) or "")
        for k in ("title", "description", "extract")
    )
    if _NASA_RESTRICTED_RE.search(combined):
        return False
    return True


async def search_wikipedia(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> list[MediaClip]:
    """Fetch canonical entity portraits/photos via Wikipedia pageimages API, with direct REST summary fallback."""
    pages_list: list[dict[str, Any]] = []
    try:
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
            circuit_breaker=circuit_breaker,
        )
        raw_pages = (page_payload.get("query") or {}).get("pages") or {}
        pages_list = raw_pages if isinstance(raw_pages, list) else list(raw_pages.values())
        pages_list.sort(key=lambda item: int(item.get("index") or 999))
    except (ProviderConnectionError, ProviderPausedError):
        raise
    except Exception:
        pages_list = []

    file_to_page: dict[str, dict[str, Any]] = {}
    for page in pages_list:
        page_image = str(page.get("pageimage") or "").strip()
        if page_image:
            file_to_page[f"File:{page_image}"] = page

    clips: list[MediaClip] = []
    if file_to_page:
        try:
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
                circuit_breaker=circuit_breaker,
            )
            raw_info_pages = (info_payload.get("query") or {}).get("pages") or {}
            info_list = raw_info_pages if isinstance(raw_info_pages, list) else list(raw_info_pages.values())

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
                    allow_artwork=allow_artwork,
                )
                if clip is not None:
                    clips.append(clip)
        except (ProviderConnectionError, ProviderPausedError):
            raise
        except Exception:
            pass

    if clips:
        return clips

    # Step 2: Wikipedia REST v1 summary fallback for named entities / portraits (e.g. "Carl Sagan", "Voyager 1").
    candidate_titles: list[str] = [
        str(p.get("title") or "").strip()
        for p in pages_list
        if str(p.get("title") or "").strip()
    ][:3]

    if not candidate_titles:
        try:
            search_payload = await _get_json_with_retry(
                client,
                semaphore,
                "wikipedia",
                WIKIPEDIA_API_URL,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 3,
                    "format": "json",
                },
                sleep_fn=sleep_fn,
                max_attempts=max_attempts,
                circuit_breaker=circuit_breaker,
            )
            for item in (search_payload.get("query") or {}).get("search") or []:
                if isinstance(item, dict) and str(item.get("title") or "").strip():
                    candidate_titles.append(str(item["title"]).strip())
        except (ProviderConnectionError, ProviderPausedError):
            raise
        except Exception:
            pass

    if not candidate_titles and query.strip():
        candidate_titles = [query.strip()]

    # Deduplicate candidate titles preserving order.
    unique_titles = list(dict.fromkeys(candidate_titles))[:3]
    for title in unique_titles:
        encoded_title = quote(title.replace(" ", "_"), safe="")
        try:
            summary = await _get_json_with_retry(
                client,
                semaphore,
                "wikipedia",
                f"{WIKIPEDIA_REST_SUMMARY_URL}/{encoded_title}",
                params=None,
                sleep_fn=sleep_fn,
                max_attempts=min(max_attempts, 2),
                circuit_breaker=circuit_breaker,
            )
        except (ProviderConnectionError, ProviderPausedError):
            raise
        except Exception:
            continue

        if str(summary.get("type") or "").lower() == "disambiguation":
            continue

        orig_img = summary.get("originalimage") if isinstance(summary.get("originalimage"), dict) else {}
        thumb_img = summary.get("thumbnail") if isinstance(summary.get("thumbnail"), dict) else {}
        chosen = orig_img if orig_img.get("source") else thumb_img
        image_url = str(chosen.get("source") or "").strip()
        if not image_url or not _is_safe_wikipedia_rest_image(image_url, summary):
            continue

        width = int(chosen.get("width") or 0)
        height = int(chosen.get("height") or 0)
        if width <= 0 or height <= 0:
            continue

        resolved_title = str(summary.get("title") or title).strip() or title
        description = str(summary.get("description") or "").strip()
        if is_non_photo_or_artwork(
            resolved_title,
            description,
            image_url,
            allow_artwork=allow_artwork,
        ):
            continue

        thumb_url = str(thumb_img.get("source") or image_url).strip() or image_url
        page_urls = (summary.get("content_urls") or {}).get("desktop") or {}
        source_url = (
            str(page_urls.get("page") or "").strip()
            or f"https://en.wikipedia.org/wiki/{encoded_title}"
        )
        page_id = str(summary.get("pageid") or encoded_title).strip()
        verified_license = normalize_commercial_license("CC-BY-SA 4.0") or "CC-BY-SA"

        clips.append(
            MediaClip(
                id=f"wikipedia:rest_{page_id}",
                provider="wikipedia",
                provider_id=f"rest_{page_id}",
                media_type="image",
                title=f"{resolved_title} — {description}".strip(" —"),
                image_url=image_url,
                preview_url=thumb_url,
                thumbnail_url=thumb_url,
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="wikipedia",
                    creator_name="Wikimedia Commons contributor",
                    creator_url=None,
                    source_url=source_url,
                    license=verified_license,
                ),
            )
        )

    return clips


async def search_nasa(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    spoken_line: str = "",
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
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
        circuit_breaker=circuit_breaker,
    )
    return normalize_nasa_results(
        payload,
        allow_event_photos=allow_events,
        allow_artwork=allow_artwork,
    )


async def search_smithsonian(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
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
        circuit_breaker=circuit_breaker,
    )
    return normalize_smithsonian_results(payload, allow_artwork=allow_artwork)


async def search_europeana(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    api_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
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
        circuit_breaker=circuit_breaker,
    )
    return normalize_europeana_results(payload, allow_artwork=allow_artwork)


UNSPLASH_API_URL = "https://api.unsplash.com/search/photos"


def _unsplash_orientation(video_format: VideoFormat) -> str:
    if video_format == "9:16":
        return "portrait"
    if video_format == "1:1":
        return "squarish"
    return "landscape"


def _meets_unsplash_hd(width: int, height: int, video_format: VideoFormat) -> bool:
    if width <= 0 or height <= 0:
        return False
    if video_format == "9:16":
        return width >= 720 and height >= 1280
    if video_format == "1:1":
        return width >= 720 and height >= 720
    return width >= 1280 and height >= 720


def normalize_unsplash_results(
    payload: dict[str, Any],
    *,
    video_format: VideoFormat = "16:9",
    allow_artwork: bool = False,
) -> list[MediaClip]:
    """Normalize Unsplash photo search results into commercial-safe HD image MediaClip items."""
    results = payload.get("results") or []
    clips: list[MediaClip] = []

    for item in results:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        width = int(item.get("width") or 0)
        height = int(item.get("height") or 0)
        if not _meets_unsplash_hd(width, height, video_format):
            continue

        urls = item.get("urls") if isinstance(item.get("urls"), dict) else {}
        image_url = str(urls.get("full") or urls.get("regular") or "").strip()
        if not image_url.startswith("http"):
            continue
        thumb_url = str(urls.get("small") or urls.get("regular") or image_url).strip() or image_url

        alt_desc = str(item.get("alt_description") or "").strip()
        desc = str(item.get("description") or "").strip()
        slug = str(item.get("slug") or "").strip().replace("-", " ")
        tags = " ".join(
            str(t.get("title") or "")
            for t in (item.get("tags") or [])
            if isinstance(t, dict) and t.get("title")
        )
        title = alt_desc or desc or slug or f"Unsplash photo {pid}"
        if is_non_photo_or_artwork(alt_desc, desc, tags, slug, allow_artwork=allow_artwork):
            continue

        user = item.get("user") if isinstance(item.get("user"), dict) else {}
        user_links = user.get("links") if isinstance(user.get("links"), dict) else {}
        item_links = item.get("links") if isinstance(item.get("links"), dict) else {}
        creator_name = (
            str(user.get("name") or user.get("username") or "Unsplash Photographer").strip()
            or "Unsplash Photographer"
        )
        creator_url = str(user_links.get("html") or "").strip() or None
        source_url = str(item_links.get("html") or f"https://unsplash.com/photos/{pid}").strip()

        clips.append(
            MediaClip(
                id=f"unsplash:{pid}",
                provider="unsplash",
                provider_id=pid,
                media_type="image",
                title=title[:180],
                image_url=image_url,
                preview_url=thumb_url,
                thumbnail_url=thumb_url,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="unsplash",
                    creator_name=creator_name[:120],
                    creator_url=creator_url,
                    source_url=source_url,
                    license="Unsplash License",
                ),
            )
        )
    return clips


async def search_unsplash(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    access_key: str,
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    max_attempts: int = 3,
    video_format: VideoFormat = "16:9",
    *,
    allow_artwork: bool = False,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
) -> list[MediaClip]:
    """Query Unsplash landscape/target-orientation photos when UNSPLASH_ACCESS_KEY is configured."""
    clean_key = (access_key or "").strip()
    clean_query = (query or "").strip()
    if not clean_key or not clean_query:
        return []
    payload = await _get_json_with_retry(
        client,
        semaphore,
        "unsplash",
        UNSPLASH_API_URL,
        params={
            "query": clean_query,
            "orientation": _unsplash_orientation(video_format),
            "per_page": 12,
            "content_filter": "high",
        },
        sleep_fn=sleep_fn,
        max_attempts=max_attempts,
        secrets=(clean_key,),
        circuit_breaker=circuit_breaker,
        extra_headers={
            "Authorization": f"Client-ID {clean_key}",
            "Accept-Version": "v1",
        },
    )
    return normalize_unsplash_results(
        payload,
        video_format=video_format,
        allow_artwork=allow_artwork,
    )


async def probe_unsplash_live(
    access_key: str,
    *,
    http_client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Run lightweight Unsplash API connectivity probe returning health dict."""
    import time as _time

    clean_key = (access_key or "").strip()
    if not clean_key:
        return {
            "id": "unsplash",
            "name": "Unsplash",
            "status": "not_configured",
            "configured": False,
            "enabled": False,
            "latency_ms": None,
            "message": "Not configured",
        }
    started = _time.perf_counter()
    owns_client = http_client is None
    client = http_client or create_ipv4_async_client(timeout=10.0)
    try:
        resp = await client.get(
            UNSPLASH_API_URL,
            params={"query": "nature", "orientation": "landscape", "per_page": 1},
            headers={
                "Authorization": f"Client-ID {clean_key}",
                "Accept-Version": "v1",
                "User-Agent": FOXET_USER_AGENT,
            },
            follow_redirects=True,
        )
        latency_ms = max(0, int(round((_time.perf_counter() - started) * 1000)))
        if resp.status_code == 200:
            return {
                "id": "unsplash",
                "name": "Unsplash",
                "status": "green",
                "configured": True,
                "enabled": True,
                "latency_ms": latency_ms,
                "message": "Connected to Unsplash API cleanly.",
            }
        if resp.status_code == 429:
            return {
                "id": "unsplash",
                "name": "Unsplash",
                "status": "amber",
                "configured": True,
                "enabled": True,
                "latency_ms": latency_ms,
                "message": "Unsplash rate limit reached (HTTP 429).",
            }
        return {
            "id": "unsplash",
            "name": "Unsplash",
            "status": "red",
            "configured": True,
            "enabled": True,
            "latency_ms": latency_ms,
            "message": f"Unsplash returned HTTP {resp.status_code}.",
        }
    except Exception as exc:
        latency_ms = max(0, int(round((_time.perf_counter() - started) * 1000)))
        return {
            "id": "unsplash",
            "name": "Unsplash",
            "status": "red",
            "configured": True,
            "enabled": True,
            "latency_ms": latency_ms,
            "message": format_exception_message(exc).replace(clean_key, "***"),
        }
    finally:
        if owns_client:
            await client.aclose()
