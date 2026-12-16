"""Pixabay multi-account failover search, 24-hour local response cache, and live slot tester."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.config import FOXET_USER_AGENT, PIXABAY_CACHE_TTL_SECONDS
from app.models.settings import (
    StoredPixabayKeySlot,
    StoredSettings,
    TestPixabaySlotResponse,
)
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.photo_providers import (
    ProviderCircuitBreaker,
    ProviderConnectionError,
    ProviderPausedError,
    is_dns_or_connect_error,
)

PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"


class PixabayDiskCache:
    """Lightweight 24-hour file cache for Pixabay search responses (without persisting keys)."""

    def __init__(
        self,
        cache_dir: Optional[Path],
        *,
        ttl_seconds: int = PIXABAY_CACHE_TTL_SECONDS,
    ) -> None:
        self._cache_dir = cache_dir
        self._ttl_seconds = max(1, int(ttl_seconds))

    @staticmethod
    def normalize_query(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def _entry_path(self, query: str, media_type: str = "video") -> Optional[Path]:
        if self._cache_dir is None:
            return None
        normalized = self.normalize_query(query)
        digest = hashlib.sha256(f"{media_type}:{normalized}".encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.json"

    def get(self, query: str, *, media_type: str = "video") -> Optional[dict[str, Any]]:
        path = self._entry_path(query, media_type=media_type)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        cached_at = float(data.get("cached_at") or 0.0)
        if (time.time() - cached_at) > self._ttl_seconds:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        payload = data.get("payload")
        return payload if isinstance(payload, dict) else None

    def put(self, query: str, payload: dict[str, Any], *, media_type: str = "video") -> None:
        path = self._entry_path(query, media_type=media_type)
        if path is None or self._cache_dir is None:
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "cached_at": time.time(),
            "media_type": media_type,
            "query": self.normalize_query(query),
            "payload": payload,
        }
        serialized = json.dumps(record, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(
            prefix="pixabay.",
            suffix=".tmp",
            dir=str(self._cache_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def _redact_secret(text: str, secret: Optional[str]) -> str:
    if secret and secret.strip():
        return text.replace(secret.strip(), "***")
    return text


def _parse_retry_after(header_value: Optional[str], attempt: int) -> float:
    if header_value:
        try:
            seconds = float(header_value.strip())
            if seconds >= 0:
                return min(seconds, 10.0)
        except ValueError:
            pass
    return min(4.0, 0.5 * (2**attempt))


def _rate_limit_exhausted(response: httpx.Response) -> bool:
    remaining = (response.headers.get("X-RateLimit-Remaining") or "").strip()
    if remaining:
        try:
            return int(float(remaining)) <= 0
        except ValueError:
            return False
    return False


async def test_pixabay_slot(
    slot_id: str,
    *,
    settings: StoredSettings,
    api_key_override: Optional[str] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    timeout_sec: float = 12.0,
) -> TestPixabaySlotResponse:
    """Run a live key check for one Pixabay API key slot without hitting disk cache or leaking the key."""
    slot = settings.get_pixabay_slot(slot_id)
    override_clean = api_key_override.strip() if api_key_override and api_key_override.strip() else None
    if slot is None and override_clean is None:
        raise KeyError(slot_id)

    effective_key = override_clean or (slot.api_key.strip() if slot and slot.api_key else "")
    slot_label = slot.name if slot is not None else slot_id
    if not effective_key:
        return TestPixabaySlotResponse(
            ok=False,
            slot_id=slot_id,
            latency_ms=0,
            message="Pixabay API key is not configured for this slot.",
        )

    started = time.perf_counter()
    owns_client = http_client is None
    client = http_client or create_ipv4_async_client(timeout=timeout_sec)
    try:
        response = await client.get(
            PIXABAY_SEARCH_URL,
            params={
                "key": effective_key,
                "q": "nature",
                "per_page": 3,
                "video_type": "film",
                "safesearch": "true",
            },
            headers={"User-Agent": FOXET_USER_AGENT},
            follow_redirects=True,
        )
        elapsed_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError:
                return TestPixabaySlotResponse(
                    ok=False,
                    slot_id=slot_id,
                    latency_ms=elapsed_ms,
                    message=f"{slot_label}: invalid JSON response from Pixabay.",
                )
            hits = body.get("hits") if isinstance(body, dict) else None
            hit_count = len(hits) if isinstance(hits, list) else 0
            return TestPixabaySlotResponse(
                ok=True,
                slot_id=slot_id,
                latency_ms=elapsed_ms,
                message=f"Connected to {slot_label} ({hit_count} sample video(s) verified).",
            )
        if response.status_code == 429:
            return TestPixabaySlotResponse(
                ok=False,
                slot_id=slot_id,
                latency_ms=elapsed_ms,
                message=f"{slot_label} rate limited / quota exhausted (HTTP 429).",
            )
        if response.status_code in (400, 401, 403):
            return TestPixabaySlotResponse(
                ok=False,
                slot_id=slot_id,
                latency_ms=elapsed_ms,
                message=f"{slot_label} rejected API key (HTTP {response.status_code}).",
            )
        body_snippet = _redact_secret(response.text[:140], effective_key)
        return TestPixabaySlotResponse(
            ok=False,
            slot_id=slot_id,
            latency_ms=elapsed_ms,
            message=f"{slot_label} failed (HTTP {response.status_code}): {body_snippet}",
        )
    except httpx.HTTPError as exc:
        elapsed_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        safe_msg = _redact_secret(format_exception_message(exc), effective_key)
        return TestPixabaySlotResponse(
            ok=False,
            slot_id=slot_id,
            latency_ms=elapsed_ms,
            message=f"{slot_label} connection error: {safe_msg}",
        )
    finally:
        if owns_client:
            await client.aclose()


def _has_reset_header(response: httpx.Response) -> bool:
    return bool((response.headers.get("X-RateLimit-Reset") or "").strip())


def _parse_rate_limit_reset(
    response: httpx.Response,
    *,
    now_epoch: Optional[float] = None,
    max_wait_sec: float = 65.0,
) -> Optional[float]:
    raw_reset = (response.headers.get("X-RateLimit-Reset") or "").strip()
    if raw_reset:
        try:
            val = float(raw_reset)
            if val > 0:
                if val > 1_000_000_000:
                    delta = val - (now_epoch if now_epoch is not None else time.time())
                else:
                    delta = val
                return min(max_wait_sec, max(0.01, delta))
        except ValueError:
            pass

    raw_retry = (response.headers.get("Retry-After") or "").strip()
    if raw_retry:
        try:
            val = float(raw_retry)
            if val >= 0:
                return min(max_wait_sec, max(0.01, val))
        except ValueError:
            pass
    return None


PIXABAY_PHOTO_SEARCH_URL = "https://pixabay.com/api/"


def _pixabay_photo_orientation(video_format: str) -> str:
    if video_format == "9:16":
        return "vertical"
    if video_format == "1:1":
        return "all"
    return "horizontal"


def _meets_pixabay_photo_hd(width: int, height: int, video_format: str) -> bool:
    if width <= 0 or height <= 0:
        return False
    if video_format == "9:16":
        return width >= 720 and height >= 1280
    if video_format == "1:1":
        return width >= 720 and height >= 720
    return width >= 1280 and height >= 720


def normalize_pixabay_photos(
    payload: dict[str, Any],
    *,
    target_format: str = "16:9",
    allow_artwork: bool = False,
) -> list[Any]:
    """Normalize Pixabay photo search JSON into HD commercial-safe image MediaClip items."""
    from app.models.timeline import MediaClip, SourceAttribution
    from app.services.photo_providers import is_non_photo_or_artwork

    clips: list[MediaClip] = []
    for item in payload.get("hits") or []:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        tags = str(item.get("tags") or "").strip()
        if is_non_photo_or_artwork(tags, allow_artwork=allow_artwork):
            continue
        width = int(item.get("imageWidth") or item.get("webformatWidth") or 0)
        height = int(item.get("imageHeight") or item.get("webformatHeight") or 0)
        if not _meets_pixabay_photo_hd(width, height, target_format):
            continue

        image_url = str(
            item.get("largeImageURL") or item.get("fullHDURL") or item.get("imageURL") or ""
        ).strip()
        if not image_url.startswith("http"):
            continue
        thumb_url = str(
            item.get("webformatURL") or item.get("previewURL") or image_url
        ).strip() or image_url
        creator_name = str(item.get("user") or "Pixabay Contributor").strip() or "Pixabay Contributor"
        user_id = str(item.get("user_id") or "").strip()
        creator_url = (
            f"https://pixabay.com/users/{creator_name}-{user_id}/"
            if creator_name and user_id
            else None
        )
        source_url = str(item.get("pageURL") or f"https://pixabay.com/photos/{pid}/").strip()
        clean_title = tags or f"Pixabay photo {pid}"

        clips.append(
            MediaClip(
                id=f"pixabay:photo_{pid}",
                provider="pixabay",
                provider_id=f"photo_{pid}",
                media_type="image",
                title=clean_title,
                image_url=image_url,
                preview_url=thumb_url,
                thumbnail_url=thumb_url,
                width=width,
                height=height,
                aspect_ratio=round(width / max(1, height), 4),
                match_score=0.5,
                attribution=SourceAttribution(
                    provider="pixabay",
                    creator_name=creator_name[:120],
                    creator_url=creator_url,
                    source_url=source_url,
                    license="Pixabay Content License",
                ),
            )
        )
    return clips


async def fetch_pixabay_payload_with_failover(
    *,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    slots: list[StoredPixabayKeySlot],
    cooled_slot_ids: set[str],
    query: str,
    sleep_fn: Callable[[float], Awaitable[None]],
    media_type: str = "video",
    video_format: str = "16:9",
    max_attempts: int = 3,
    disk_cache: Optional[PixabayDiskCache] = None,
    circuit_breaker: Optional[ProviderCircuitBreaker] = None,
    warnings: Optional[list[str]] = None,
    slot_reset_at: Optional[dict[str, float]] = None,
    permanent_disabled_slot_ids: Optional[set[str]] = None,
    wait_lock: Optional[asyncio.Lock] = None,
    on_rate_limit_wait: Optional[Callable[[str], None]] = None,
    on_rate_limit_resume: Optional[Callable[[], None]] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    max_reset_wait_sec: float = 65.0,
    max_rate_limit_waits: int = 2,
) -> Optional[dict[str, Any]]:
    """Fetch Pixabay search JSON (video or photo) using 24h cache, slot failover, and window reset recovery."""
    cache_kind = f"photo:{video_format}" if media_type == "photo" else "video"
    if disk_cache is not None:
        cached = disk_cache.get(query, media_type=cache_kind)
        if cached is not None:
            return cached

    ordered_slots = sorted(slots, key=lambda s: (s.priority, s.id))
    reset_map = slot_reset_at if slot_reset_at is not None else {}
    perm_disabled = permanent_disabled_slot_ids if permanent_disabled_slot_ids is not None else set()
    attempts = max(1, max_attempts)
    waits_done = 0
    last_error: Optional[str] = None
    wait_msg = "Waiting for Pixabay rate limit window to reset..."

    def _prune_expired_resets() -> None:
        now_mono = float(clock_fn())
        expired_ids = [
            sid
            for sid, reset_ts in list(reset_map.items())
            if reset_ts <= now_mono and sid not in perm_disabled
        ]
        for sid in expired_ids:
            reset_map.pop(sid, None)
            cooled_slot_ids.discard(sid)

    def _candidate_slots() -> list[StoredPixabayKeySlot]:
        return [
            slot
            for slot in ordered_slots
            if slot.enabled
            and slot.api_key
            and slot.api_key.strip()
            and slot.id not in perm_disabled
            and slot.id not in cooled_slot_ids
        ]

    while True:
        _prune_expired_resets()
        candidate_slots = _candidate_slots()

        if not candidate_slots:
            retryable_slots = [
                slot
                for slot in ordered_slots
                if slot.enabled
                and slot.api_key
                and slot.api_key.strip()
                and slot.id not in perm_disabled
            ]
            if not retryable_slots or waits_done >= max_rate_limit_waits:
                return None

            async def _wait_for_window() -> bool:
                _prune_expired_resets()
                if _candidate_slots():
                    return True
                now_mono = float(clock_fn())
                default_wait = min(max_reset_wait_sec, 60.0)
                earliest_reset = min(
                    reset_map.get(slot.id, now_mono + default_wait)
                    for slot in retryable_slots
                )
                wait_sec = max(0.01, min(earliest_reset - now_mono, max_reset_wait_sec))
                if warnings is not None and wait_msg not in warnings:
                    warnings.append(wait_msg)
                if on_rate_limit_wait is not None:
                    on_rate_limit_wait(wait_msg)
                try:
                    await sleep_fn(wait_sec)
                finally:
                    if on_rate_limit_resume is not None:
                        on_rate_limit_resume()
                _prune_expired_resets()
                # Support fake clocks in unit tests where mock sleep does not advance time.monotonic().
                if not _candidate_slots():
                    threshold = earliest_reset + 0.05
                    for slot in retryable_slots:
                        if reset_map.get(slot.id, earliest_reset) <= threshold:
                            reset_map.pop(slot.id, None)
                            cooled_slot_ids.discard(slot.id)
                return bool(_candidate_slots())

            if wait_lock is not None:
                async with wait_lock:
                    recovered = await _wait_for_window()
            else:
                recovered = await _wait_for_window()

            waits_done += 1
            if not recovered:
                return None
            continue

        all_rate_limited = True
        for slot in candidate_slots:
            if slot.id in cooled_slot_ids or slot.id in perm_disabled:
                continue
            api_key = (slot.api_key or "").strip()
            if not api_key:
                continue

            has_fallback_slot = any(
                other.id != slot.id
                and other.id not in cooled_slot_ids
                and other.id not in perm_disabled
                for other in candidate_slots
            )

            endpoint_url = PIXABAY_PHOTO_SEARCH_URL if media_type == "photo" else PIXABAY_SEARCH_URL
            query_params: dict[str, Any]
            if media_type == "photo":
                query_params = {
                    "key": api_key,
                    "q": query,
                    "per_page": 12,
                    "image_type": "photo",
                    "orientation": _pixabay_photo_orientation(video_format),
                    "safesearch": "true",
                }
            else:
                query_params = {
                    "key": api_key,
                    "q": query,
                    "per_page": 12,
                    "video_type": "film",
                    "safesearch": "true",
                }

            for attempt in range(attempts):
                response: Optional[httpx.Response] = None
                async with semaphore:
                    if circuit_breaker is not None and circuit_breaker.is_paused("pixabay"):
                        raise ProviderPausedError("pixabay")
                    if slot.id in cooled_slot_ids or slot.id in perm_disabled:
                        break
                    try:
                        response = await client.get(
                            endpoint_url,
                            params=query_params,
                            headers={"User-Agent": FOXET_USER_AGENT},
                            follow_redirects=True,
                        )
                    except httpx.HTTPError as exc:
                        err_text = _redact_secret(format_exception_message(exc), api_key)
                        if is_dns_or_connect_error(exc):
                            if circuit_breaker is not None:
                                circuit_breaker.record_connection_failure(
                                    "pixabay", f"pixabay network error: {err_text}"
                                )
                            raise ProviderConnectionError(
                                "pixabay", f"pixabay network error: {err_text}"
                            ) from exc
                        last_error = f"{slot.name} network error: {err_text}"

                if response is None:
                    all_rate_limited = False
                    if attempt + 1 < attempts:
                        await sleep_fn(_parse_retry_after(None, attempt))
                        continue
                    if warnings is not None and last_error:
                        warnings.append(last_error)
                    break

                if response.status_code == 200:
                    payload = response.json()
                    if isinstance(payload, dict) and disk_cache is not None:
                        disk_cache.put(query, payload, media_type=cache_kind)
                    if _rate_limit_exhausted(response):
                        reset_sec = (
                            _parse_rate_limit_reset(response, max_wait_sec=max_reset_wait_sec)
                            or min(max_reset_wait_sec, 60.0)
                        )
                        cooled_slot_ids.add(slot.id)
                        reset_map[slot.id] = float(clock_fn()) + reset_sec
                        if warnings is not None:
                            note = (
                                f"{slot.name} quota exhausted (X-RateLimit-Remaining: 0); failing over to next slot."
                                if has_fallback_slot
                                else f"{slot.name} quota exhausted (X-RateLimit-Remaining: 0); paused until rate limit resets."
                            )
                            warnings.append(note)
                    return payload if isinstance(payload, dict) else {"hits": []}

                if response.status_code in (400, 401, 403):
                    all_rate_limited = False
                    cooled_slot_ids.add(slot.id)
                    perm_disabled.add(slot.id)
                    if warnings is not None:
                        msg = (
                            f"{slot.name} rejected API key (HTTP {response.status_code}); failing over to next slot."
                            if has_fallback_slot
                            else f"{slot.name} rejected API key (HTTP {response.status_code})."
                        )
                        warnings.append(msg)
                    break

                if response.status_code == 429 or _rate_limit_exhausted(response):
                    reset_sec = _parse_rate_limit_reset(
                        response, max_wait_sec=max_reset_wait_sec
                    )
                    if has_fallback_slot:
                        cooled_slot_ids.add(slot.id)
                        reset_map[slot.id] = float(clock_fn()) + (
                            reset_sec if reset_sec is not None else min(max_reset_wait_sec, 60.0)
                        )
                        if warnings is not None:
                            warnings.append(
                                f"{slot.name} rate limited (HTTP {response.status_code}); failing over to next Pixabay key."
                            )
                        break

                    if attempt + 1 < attempts:
                        if _has_reset_header(response) and reset_sec is not None:
                            if warnings is not None and wait_msg not in warnings:
                                warnings.append(wait_msg)
                            if on_rate_limit_wait is not None:
                                on_rate_limit_wait(wait_msg)
                            try:
                                await sleep_fn(reset_sec)
                            finally:
                                if on_rate_limit_resume is not None:
                                    on_rate_limit_resume()
                            waits_done += 1
                        else:
                            delay = _parse_retry_after(
                                response.headers.get("Retry-After"), attempt
                            )
                            await sleep_fn(delay)
                        continue

                    cooldown = reset_sec if reset_sec is not None else min(max_reset_wait_sec, 60.0)
                    cooled_slot_ids.add(slot.id)
                    reset_map[slot.id] = float(clock_fn()) + cooldown
                    if warnings is not None:
                        warnings.append(
                            f"{slot.name} rate limited (HTTP {response.status_code}); waiting for reset window."
                        )
                    break

                all_rate_limited = False
                if response.status_code == 503 or response.status_code >= 500:
                    last_error = f"{slot.name} unavailable (HTTP {response.status_code})."
                    if attempt + 1 < attempts and not (has_fallback_slot and attempt >= 0):
                        delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
                        await sleep_fn(delay)
                        continue
                    cooled_slot_ids.add(slot.id)
                    perm_disabled.add(slot.id)
                    if warnings is not None:
                        msg = (
                            f"{slot.name} server error (HTTP {response.status_code}); failing over to next Pixabay key."
                            if has_fallback_slot
                            else f"{slot.name} failed (HTTP {response.status_code})."
                        )
                        warnings.append(msg)
                    break

                body_text = _redact_secret(response.text[:160], api_key)
                if warnings is not None:
                    warnings.append(
                        f"{slot.name} search failed (HTTP {response.status_code}): {body_text}"
                    )
                break

        if not all_rate_limited or waits_done >= max_rate_limit_waits:
            return None
        # Continue outer while-True loop only if all usable slots are waiting on reset window.
        if _candidate_slots():
            return None

