"""Video-first stock & archive media search with anti-AI/artwork/HD filters, circuit-breaker, and accuracy-locked fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

import httpx

from app.config import (
    DEFAULT_VISUAL_SCORING_MODE,
    FOXET_USER_AGENT,
    LOW_MATCH_SCORE_THRESHOLD,
    MIN_ALTERNATE_SCORE_THRESHOLD,
    MIN_ALTERNATES_PER_SCENE,
    MIN_HD_RESOLUTION_BY_FORMAT,
)
from app.models.settings import StoredPixabayKeySlot, StoredSettings
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    MediaProvider,
    Scene,
    SourceAttribution,
    VideoFormat,
    VisualScoringMode,
)
from app.services.coverr_provider import (
    CoverrAuthError,
    CoverrDisabledError,
    CoverrQuotaExceededError,
    search_coverr,
)
from app.services.eta import StageEtaTracker
from app.services.http_client import create_ipv4_async_client, format_exception_message
from app.services.licensing import normalize_commercial_license
from app.services.llm_router import LLMRouterSession
from app.services.pacing import PacedScene
from app.services.photo_providers import (
    ProviderCircuitBreaker,
    ProviderConnectionError,
    ProviderPausedError,
    is_dns_or_connect_error,
    is_non_photo_or_artwork,
    scene_requests_artwork,
    search_europeana,
    search_nasa,
    search_openverse,
    search_smithsonian,
    search_wikimedia,
    search_wikipedia,
)
from app.services.pixabay_provider import (
    PixabayDiskCache,
    fetch_pixabay_payload_with_failover,
)
from app.services.story import SceneVisualPlan
from app.services.visual_judge import VisualJudge

TARGET_ASPECT_RATIOS: dict[VideoFormat, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
    "1:1": 1.0,
}

_AI_OR_JUNK_VIDEO_RE = re.compile(
    r"\b(?:ai[-_\s]?generated|midjourney|sora|runway|kling|stable[-_\s]?diffusion|"
    r"cgi|3d[-_\s]?renders?|cartoons?|vectors?|animations?|animated|lego)\b",
    re.IGNORECASE,
)
_HISTORICAL_CULTURAL_RE = re.compile(
    r"\b(?:history|historical|ancient|century|centuries|war|medieval|renaissance|empire|"
    r"museum|archival|archive|heritage|monument|art|artwork|painting|sculpture|"
    r"apollo|1969|1[4-9]\d{2}|voyager|titanic|gettysburg)\b",
    re.IGNORECASE,
)
_SPACE_SCIENCE_RE = re.compile(
    r"\b(?:space|planets?|earth|moon|lunar|mars|saturn|jupiter|neptune|uranus|venus|mercury|"
    r"solar\s+system|voyager|apollo|rocket|spacecraft|orbit|galaxy|galaxies|stars?|cosmos|"
    r"astronomy|nasa|satellite|telescope|nebula|universe|pale\s+blue\s+dot)\b",
    re.IGNORECASE,
)


class ProviderAuthError(RuntimeError):
    """Raised when a stock media provider returns 401/403."""

    def __init__(self, provider: MediaProvider, status_code: int) -> None:
        super().__init__(f"{provider} rejected API key (HTTP {status_code}).")
        self.provider = provider
        self.status_code = status_code


@dataclass(frozen=True)
class SceneMediaMatch:
    """Selected clip and alternate candidates for a single scene."""

    selected_clip: Optional[MediaClip]
    alternates: list[MediaClip]
    needs_review: bool
    review_reason: Optional[str] = None


@dataclass(frozen=True)
class SingleSceneSearchResult:
    """Custom interactive search candidates for one scene."""

    candidates: list[MediaClip]
    providers_queried: list[MediaProvider]
    warnings: list[str]


@dataclass(frozen=True)
class MediaSearchBatchResult:
    """Aggregated stock & photo media results across all scenes."""

    matches_by_scene_id: dict[str, SceneMediaMatch]
    providers_queried: list[MediaProvider]
    visual_scoring_mode: VisualScoringMode
    warnings: list[str]


def _tokenize_text(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(tok) >= 2}


def _canonical_asset_key(clip: MediaClip) -> str:
    if clip.provider == "coverr":
        return f"coverr:{clip.provider_id}"
    url = clip.primary_asset_url()
    if not url:
        return clip.id
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".lower()


def _is_ai_or_junk_clip(clip: MediaClip) -> bool:
    return bool(_AI_OR_JUNK_VIDEO_RE.search(clip.title or ""))


def _clip_meets_quality_floor(
    clip: MediaClip,
    *,
    video_format: VideoFormat,
    scene_duration: float,
    allow_artwork: bool = False,
) -> bool:
    if _is_ai_or_junk_clip(clip):
        return False
    if is_non_photo_or_artwork(clip.title or "", allow_artwork=allow_artwork):
        return False
    min_w, min_h = MIN_HD_RESOLUTION_BY_FORMAT[video_format]
    if clip.provider == "wikipedia" and clip.media_type == "image":
        if min(clip.width, clip.height) < 720 or max(clip.width, clip.height) < 960:
            return False
    elif clip.width < min_w or clip.height < min_h:
        return False
    if clip.media_type == "video" and clip.duration_sec is not None:
        if clip.duration_sec + 0.05 < scene_duration:
            return False
    return True


def _is_historical_or_cultural_context(
    spoken_line: str,
    story_theme: Optional[str],
    plan: SceneVisualPlan,
) -> bool:
    if plan.preferred_media_type == "real_photo":
        return True
    combined = " ".join(
        part for part in (spoken_line, story_theme or "", plan.visual_query, plan.entity_focus or "") if part
    )
    return bool(_HISTORICAL_CULTURAL_RE.search(combined))


def _is_space_or_science_context(
    spoken_line: str,
    story_theme: Optional[str],
    plan: SceneVisualPlan,
) -> bool:
    if plan.preferred_media_type == "real_photo":
        return True
    combined = " ".join(
        part for part in (spoken_line, story_theme or "", plan.visual_query, plan.entity_focus or "") if part
    )
    return bool(_SPACE_SCIENCE_RE.search(combined))


def _compute_initial_score(
    *,
    width: int,
    height: int,
    clip_duration: float,
    scene_duration: float,
    title_or_tags: str,
    query: str,
    keywords: list[str],
    video_format: VideoFormat,
) -> float:
    target_ar = TARGET_ASPECT_RATIOS[video_format]
    clip_ar = width / max(1, height)
    aspect_diff = abs(clip_ar - target_ar) / max(target_ar, 1.0)
    aspect_score = max(0.0, 1.0 - min(aspect_diff, 1.0))

    min_dim = min(width, height)
    resolution_score = min(1.0, max(0.25, min_dim / 1080.0))

    duration_score = 1.0 if clip_duration >= scene_duration else max(0.15, clip_duration / max(scene_duration, 0.1))

    query_tokens = _tokenize_text(" ".join([query, *keywords]))
    clip_tokens = _tokenize_text(title_or_tags)
    if query_tokens and clip_tokens:
        overlap = len(query_tokens & clip_tokens) / len(query_tokens)
        relevance_score = 0.25 + 0.75 * min(1.0, overlap)
    else:
        relevance_score = 0.20

    total = (
        0.10 * aspect_score
        + 0.07 * resolution_score
        + 0.07 * duration_score
        + 0.76 * relevance_score
    )
    return round(min(1.0, max(0.0, total)), 4)


def _normalize_pixabay_videos(
    payload: dict[str, Any],
    *,
    scene_duration: float,
    query: str,
    keywords: list[str],
    video_format: VideoFormat,
) -> list[MediaClip]:
    """Normalize Pixabay film results, rejecting AI/CGI tags and small/tiny streams."""
    clips: list[MediaClip] = []
    license_name = normalize_commercial_license("Pixabay Content License")
    if not license_name:
        return clips

    min_w, min_h = MIN_HD_RESOLUTION_BY_FORMAT[video_format]

    for hit in payload.get("hits") or []:
        provider_id = str(hit.get("id") or "").strip()
        if not provider_id:
            continue

        raw_tags = str(hit.get("tags") or "").strip()
        user_name = str(hit.get("user") or "Pixabay Creator").strip()
        if _AI_OR_JUNK_VIDEO_RE.search(f"{raw_tags} {user_name}"):
            continue

        videos = hit.get("videos") or {}
        # Strictly pick highest HD stream (`large` or HD `medium`; never fall back to `small`/`tiny` below HD).
        hd_variants: list[dict[str, Any]] = []
        preview_variants: list[dict[str, Any]] = []
        for variant_name in ("large", "medium", "small", "tiny"):
            variant = videos.get(variant_name)
            if (
                isinstance(variant, dict)
                and variant.get("url")
                and int(variant.get("width") or 0) > 0
                and int(variant.get("height") or 0) > 0
            ):
                preview_variants.append(variant)
                w = int(variant["width"])
                h = int(variant["height"])
                if variant_name in ("large", "medium") and w >= min_w and h >= min_h:
                    hd_variants.append(variant)

        if not hd_variants:
            continue

        # Pick highest resolution HD variant (large > medium).
        primary = max(hd_variants, key=lambda v: (int(v["width"]) * int(v["height"]), int(v["width"])))
        preview = min(preview_variants or hd_variants, key=lambda v: int(v["width"]))

        width = int(primary["width"])
        height = int(primary["height"])
        duration_sec = round(max(float(hit.get("duration") or 5.0), 0.1), 3)
        user_id = hit.get("user_id")
        creator_url = (
            f"https://pixabay.com/users/{user_name}-{user_id}/"
            if user_id
            else None
        )
        source_url = str(hit.get("pageURL") or f"https://pixabay.com/videos/id-{provider_id}/")
        thumb_url = primary.get("thumbnail") or preview.get("thumbnail") or hit.get("userImageURL")

        score = _compute_initial_score(
            width=width,
            height=height,
            clip_duration=duration_sec,
            scene_duration=scene_duration,
            title_or_tags=raw_tags,
            query=query,
            keywords=keywords,
            video_format=video_format,
        )

        clips.append(
            MediaClip(
                id=f"pixabay:{provider_id}",
                provider="pixabay",
                provider_id=provider_id,
                media_type="video",
                title=raw_tags or f"Pixabay video {provider_id}",
                video_url=str(primary["url"]),
                preview_url=str(preview["url"]),
                thumbnail_url=str(thumb_url) if thumb_url else None,
                duration_sec=duration_sec,
                trim_start_sec=0.0,
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                match_score=score,
                attribution=SourceAttribution(
                    provider="pixabay",
                    creator_name=user_name,
                    creator_url=creator_url,
                    source_url=source_url,
                    license=license_name,
                ),
            )
        )
    return clips


def _parse_retry_after(header_value: Optional[str], attempt: int) -> float:
    if header_value:
        try:
            seconds = float(header_value.strip())
            if seconds >= 0:
                return min(seconds, 10.0)
        except ValueError:
            pass
    return min(4.0, 0.5 * (2**attempt))


class MediaSearchService:
    """Video-first async stock & archive search with caching, artwork rejection, circuit-breaker, and accuracy fallback."""

    def __init__(
        self,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
        visual_judge: Optional[VisualJudge] = None,
        default_visual_scoring_mode: VisualScoringMode = DEFAULT_VISUAL_SCORING_MODE,
        max_attempts: int = 3,
        max_concurrency_per_provider: int = 3,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self._http_client = http_client
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._visual_judge = visual_judge or VisualJudge(http_client=http_client)
        self._default_visual_scoring_mode: VisualScoringMode = default_visual_scoring_mode
        self._max_attempts = max(1, max_attempts)
        self._max_concurrency = max(1, max_concurrency_per_provider)
        self._cache_dir = cache_dir

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        disabled_providers: set[MediaProvider],
        provider: MediaProvider,
        url: str,
        *,
        params: dict[str, Any],
        headers: Optional[dict[str, str]] = None,
        secret_to_redact: str = "",
        circuit_breaker: Optional[ProviderCircuitBreaker] = None,
    ) -> dict[str, Any]:
        last_error: Optional[str] = None
        merged_headers = {
            "User-Agent": FOXET_USER_AGENT,
            "Api-User-Agent": FOXET_USER_AGENT,
        }
        if headers:
            merged_headers.update(headers)

        for attempt in range(self._max_attempts):
            response: Optional[httpx.Response] = None
            async with semaphore:
                if provider in disabled_providers:
                    raise ProviderAuthError(provider, 401)
                if circuit_breaker is not None and circuit_breaker.is_paused(provider):
                    raise ProviderPausedError(provider)
                try:
                    response = await client.get(
                        url,
                        params=params,
                        headers=merged_headers,
                        follow_redirects=True,
                    )
                except httpx.HTTPError as exc:
                    err_text = format_exception_message(exc)
                    if secret_to_redact:
                        err_text = err_text.replace(secret_to_redact, "***")
                    if is_dns_or_connect_error(exc):
                        if circuit_breaker is not None:
                            circuit_breaker.record_connection_failure(provider, f"{provider} network error: {err_text}")
                        raise ProviderConnectionError(provider, f"{provider} network error: {err_text}") from exc
                    last_error = f"{provider} network error: {err_text}"
                else:
                    if response.status_code in (401, 403):
                        disabled_providers.add(provider)
                        raise ProviderAuthError(provider, response.status_code)

            if response is None:
                if attempt + 1 < self._max_attempts:
                    await self._sleep_fn(_parse_retry_after(None, attempt))
                    continue
                raise RuntimeError(last_error or f"{provider} network error.")

            if response.status_code in (429, 503):
                delay = _parse_retry_after(response.headers.get("Retry-After"), attempt)
                last_error = f"{provider} rate-limited/unavailable (HTTP {response.status_code})."
                if attempt + 1 < self._max_attempts:
                    await self._sleep_fn(delay)
                    continue
                raise RuntimeError(last_error)

            if response.status_code >= 400:
                body = response.text[:200]
                if secret_to_redact:
                    body = body.replace(secret_to_redact, "***")
                raise RuntimeError(
                    f"{provider} search failed (HTTP {response.status_code}): {body}"
                )

            return response.json()

        raise RuntimeError(last_error or f"{provider} search failed.")

    async def search_scenes(
        self,
        scenes: list[PacedScene],
        visual_plans: dict[str, SceneVisualPlan],
        settings: GenerationSettings,
        stored_settings: StoredSettings,
        *,
        story_theme: Optional[str] = None,
        router_session: Optional[LLMRouterSession] = None,
        cache_dir: Optional[Path] = None,
        progress_callback: Optional[
            Callable[[str, int, int, Optional[float], Optional[str]], None]
        ] = None,
        _custom_search_mode: bool = False,
        _custom_max_results: int = 8,
    ) -> MediaSearchBatchResult:
        """Query Coverr, Pixabay (multi-slot + 24h cache + window recovery), and real-photo archives."""
        coverr_key = (stored_settings.coverr_api_key or "").strip()
        active_pixabay_slots: list[StoredPixabayKeySlot] = stored_settings.active_pixabay_slots()
        smithsonian_key = (stored_settings.smithsonian_api_key or "").strip()
        europeana_key = (stored_settings.europeana_api_key or "").strip()
        enable_real_photos = bool(stored_settings.enable_real_photos)

        effective_cache_dir = cache_dir if cache_dir is not None else self._cache_dir
        pixabay_disk_cache = (
            PixabayDiskCache(effective_cache_dir)
            if effective_cache_dir is not None
            else None
        )

        scoring_mode: VisualScoringMode
        if _custom_search_mode:
            scoring_mode = "lite"
        elif stored_settings.visual_scoring_mode is not None:
            scoring_mode = stored_settings.visual_scoring_mode
        else:
            scoring_mode = self._default_visual_scoring_mode

        vision_router_session = (
            router_session
            if (
                router_session is not None
                and (stored_settings.ai_clip_verification or scoring_mode == "gemini_vision")
            )
            else None
        )

        any_real_photo_scene = enable_real_photos and (
            _custom_search_mode
            or any(
                visual_plans[scene.id].preferred_media_type == "real_photo" for scene in scenes
            )
        )
        has_any_archive_key = enable_real_photos and bool(smithsonian_key or europeana_key)

        if not coverr_key and not active_pixabay_slots and not any_real_photo_scene and not has_any_archive_key:
            return MediaSearchBatchResult(
                matches_by_scene_id={
                    scene.id: SceneMediaMatch(
                        selected_clip=None,
                        alternates=[],
                        needs_review=True,
                        review_reason="No stock media keys configured; scenes require manual review.",
                    )
                    for scene in scenes
                },
                providers_queried=[],
                visual_scoring_mode=scoring_mode,
                warnings=[
                    "No Coverr or Pixabay API key is configured; scenes marked needs_review=true."
                ],
            )

        warnings: list[str] = []
        if not coverr_key and not active_pixabay_slots and (any_real_photo_scene or has_any_archive_key):
            warnings.append(
                "Neither Coverr nor Pixabay API key is configured; querying real-photo archive providers only."
            )

        disabled_providers: set[MediaProvider] = set()
        auth_warned_providers: set[MediaProvider] = set()
        cooled_pixabay_slot_ids: set[str] = set()
        permanent_disabled_pixabay_slot_ids: set[str] = set()
        pixabay_slot_reset_at: dict[str, float] = {}
        pixabay_wait_lock = asyncio.Lock()
        circuit_breaker = ProviderCircuitBreaker(max_connection_failures=2)
        providers_used: set[MediaProvider] = set()
        all_providers: tuple[MediaProvider, ...] = (
            "coverr",
            "pixabay",
            "openverse",
            "wikimedia",
            "wikipedia",
            "nasa",
            "smithsonian",
            "europeana",
        )
        semaphores: dict[MediaProvider, asyncio.Semaphore] = {
            provider: asyncio.Semaphore(self._max_concurrency)
            for provider in all_providers
        }
        pixabay_payload_cache: dict[str, asyncio.Future[Optional[dict[str, Any]]]] = {}
        # In-flight per-job query cache keyed by (provider, normalized_query, extra_key)
        query_cache: dict[tuple[MediaProvider, str, str], asyncio.Future[list[MediaClip]]] = {}
        gather_tracker = StageEtaTracker(total_items=len(scenes))

        def _on_pixabay_wait(wait_msg: str) -> None:
            gather_tracker.pause()
            if progress_callback is not None:
                progress_callback(
                    "gather",
                    gather_tracker.completed_items,
                    len(scenes),
                    gather_tracker.eta_seconds(),
                    wait_msg,
                )

        def _on_pixabay_resume() -> None:
            gather_tracker.resume()

        async def _cached_call(
            provider: MediaProvider,
            cache_query: str,
            extra_key: str,
            coro_factory: Callable[[], Awaitable[list[MediaClip]]],
        ) -> list[MediaClip]:
            key = (provider, cache_query.strip().lower(), extra_key)
            existing = query_cache.get(key)
            if existing is not None:
                return await existing

            task = asyncio.ensure_future(coro_factory())
            query_cache[key] = task
            return await task

        async def _query_providers_for_query(
            client: httpx.AsyncClient,
            *,
            stock_query: str,
            photo_query: str,
            spoken_line: str,
            keywords: list[str],
            scene_duration: float,
            include_stock: bool,
            include_photos: bool,
            allow_artwork: bool,
            allow_museum_archives: bool,
            include_nasa: bool,
            force_pixabay: bool = False,
        ) -> list[MediaClip]:
            tasks: list[tuple[MediaProvider, Awaitable[list[MediaClip]]]] = []
            art_key = "art" if allow_artwork else "photo"

            if include_photos and enable_real_photos:
                for provider_name, fn in (
                    ("wikipedia", search_wikipedia),
                    ("wikimedia", search_wikimedia),
                    ("openverse", search_openverse),
                ):
                    if circuit_breaker.is_paused(provider_name):  # type: ignore[arg-type]
                        continue
                    providers_used.add(provider_name)  # type: ignore[arg-type]
                    if provider_name == "openverse":
                        tasks.append(
                            (
                                "openverse",
                                _cached_call(
                                    "openverse",
                                    photo_query,
                                    f"{settings.format}:{art_key}",
                                    lambda q=photo_query, art=allow_artwork: search_openverse(
                                        client,
                                        semaphores["openverse"],
                                        q,
                                        self._sleep_fn,
                                        self._max_attempts,
                                        video_format=settings.format,
                                        allow_artwork=art,
                                        circuit_breaker=circuit_breaker,
                                    ),
                                ),
                            )
                        )
                    else:
                        tasks.append(
                            (
                                provider_name,  # type: ignore[arg-type]
                                _cached_call(
                                    provider_name,  # type: ignore[arg-type]
                                    photo_query,
                                    art_key,
                                    lambda q=photo_query, p=provider_name, func=fn, art=allow_artwork: func(
                                        client,
                                        semaphores[p],  # type: ignore[index]
                                        q,
                                        self._sleep_fn,
                                        self._max_attempts,
                                        allow_artwork=art,
                                        circuit_breaker=circuit_breaker,
                                    ),
                                ),
                            )
                        )

                if include_nasa and not circuit_breaker.is_paused("nasa"):
                    providers_used.add("nasa")
                    tasks.append(
                        (
                            "nasa",
                            _cached_call(
                                "nasa",
                                photo_query,
                                art_key,
                                lambda q=photo_query, line=spoken_line, art=allow_artwork: search_nasa(
                                    client,
                                    semaphores["nasa"],
                                    q,
                                    self._sleep_fn,
                                    self._max_attempts,
                                    spoken_line=line,
                                    allow_artwork=art,
                                    circuit_breaker=circuit_breaker,
                                ),
                            ),
                        )
                    )

                if allow_museum_archives and smithsonian_key and "smithsonian" not in disabled_providers and not circuit_breaker.is_paused("smithsonian"):
                    providers_used.add("smithsonian")
                    tasks.append(
                        (
                            "smithsonian",
                            _cached_call(
                                "smithsonian",
                                photo_query,
                                art_key,
                                lambda q=photo_query, art=allow_artwork: search_smithsonian(
                                    client,
                                    semaphores["smithsonian"],
                                    smithsonian_key,
                                    q,
                                    self._sleep_fn,
                                    self._max_attempts,
                                    allow_artwork=art,
                                    circuit_breaker=circuit_breaker,
                                ),
                            ),
                        )
                    )

                if allow_museum_archives and europeana_key and "europeana" not in disabled_providers and not circuit_breaker.is_paused("europeana"):
                    providers_used.add("europeana")
                    tasks.append(
                        (
                            "europeana",
                            _cached_call(
                                "europeana",
                                photo_query,
                                art_key,
                                lambda q=photo_query, art=allow_artwork: search_europeana(
                                    client,
                                    semaphores["europeana"],
                                    europeana_key,
                                    q,
                                    self._sleep_fn,
                                    self._max_attempts,
                                    allow_artwork=art,
                                    circuit_breaker=circuit_breaker,
                                ),
                            ),
                        )
                    )

            collected: list[MediaClip] = []
            if include_stock and coverr_key and "coverr" not in disabled_providers and not circuit_breaker.is_paused("coverr"):
                providers_used.add("coverr")
                tasks.append(
                    (
                        "coverr",
                        _cached_call(
                            "coverr",
                            stock_query,
                            settings.format,
                            lambda q=stock_query: search_coverr(
                                client,
                                semaphores["coverr"],
                                coverr_key,
                                q,
                                settings.format,
                                self._sleep_fn,
                                self._max_attempts,
                                disabled_providers=disabled_providers,
                            ),
                        ),
                    )
                )

            if tasks:
                results = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
                for (provider, _), outcome in zip(tasks, results):
                    if isinstance(outcome, CoverrDisabledError):
                        continue
                    elif isinstance(outcome, (CoverrQuotaExceededError, CoverrAuthError)):
                        disabled_providers.add("coverr")
                        if "coverr" not in auth_warned_providers:
                            auth_warned_providers.add("coverr")
                            warnings.append(str(outcome))
                    elif isinstance(outcome, ProviderAuthError):
                        disabled_providers.add(provider)
                        if provider not in auth_warned_providers:
                            auth_warned_providers.add(provider)
                            warnings.append(str(outcome))
                    elif isinstance(outcome, ProviderPausedError):
                        continue
                    elif isinstance(outcome, ProviderConnectionError):
                        # Already counted inside _get_json_with_retry while holding semaphore.
                        continue
                    elif isinstance(outcome, httpx.HTTPStatusError) and outcome.response.status_code in (401, 403):
                        disabled_providers.add(provider)
                        if provider not in auth_warned_providers:
                            auth_warned_providers.add(provider)
                            warnings.append(
                                f"{provider} rejected API key (HTTP {outcome.response.status_code})."
                            )
                    elif isinstance(outcome, Exception):
                        if is_dns_or_connect_error(outcome):
                            circuit_breaker.record_connection_failure(
                                provider, format_exception_message(outcome)
                            )
                        else:
                            warnings.append(
                                f"{provider} search warning for query '{stock_query}': {format_exception_message(outcome)}"
                            )
                    else:
                        collected.extend(outcome)

            qualifying_videos_so_far = [
                clip
                for clip in collected
                if clip.media_type == "video"
                and _clip_meets_quality_floor(
                    clip,
                    video_format=settings.format,
                    scene_duration=scene_duration,
                    allow_artwork=allow_artwork,
                )
            ]

            # Conserve Pixabay quota: skip Pixabay when Coverr already returned enough qualifying HD videos unless forced.
            has_usable_pixabay_slot = any(
                s.id not in permanent_disabled_pixabay_slot_ids
                for s in active_pixabay_slots
            )
            has_cached_pixabay = (
                PixabayDiskCache.normalize_query(stock_query) in pixabay_payload_cache
                or (
                    pixabay_disk_cache is not None
                    and pixabay_disk_cache.get(stock_query, media_type="video") is not None
                )
            )
            should_query_pixabay = (
                include_stock
                and bool(active_pixabay_slots)
                and (has_usable_pixabay_slot or has_cached_pixabay)
                and "pixabay" not in disabled_providers
                and not circuit_breaker.is_paused("pixabay")
                and (force_pixabay or len(qualifying_videos_so_far) < 1 + MIN_ALTERNATES_PER_SCENE)
            )
            if should_query_pixabay:
                providers_used.add("pixabay")
                try:
                    normalized_q = PixabayDiskCache.normalize_query(stock_query)
                    payload_future = pixabay_payload_cache.get(normalized_q)
                    if payload_future is None:
                        payload_future = asyncio.ensure_future(
                            fetch_pixabay_payload_with_failover(
                                client=client,
                                semaphore=semaphores["pixabay"],
                                slots=active_pixabay_slots,
                                cooled_slot_ids=cooled_pixabay_slot_ids,
                                query=stock_query,
                                sleep_fn=self._sleep_fn,
                                max_attempts=self._max_attempts,
                                disk_cache=pixabay_disk_cache,
                                circuit_breaker=circuit_breaker,
                                warnings=warnings,
                                slot_reset_at=pixabay_slot_reset_at,
                                permanent_disabled_slot_ids=permanent_disabled_pixabay_slot_ids,
                                wait_lock=pixabay_wait_lock,
                                on_rate_limit_wait=_on_pixabay_wait,
                                on_rate_limit_resume=_on_pixabay_resume,
                            )
                        )
                        pixabay_payload_cache[normalized_q] = payload_future
                    pixabay_payload = await payload_future
                    if pixabay_payload:
                        collected.extend(
                            _normalize_pixabay_videos(
                                pixabay_payload,
                                scene_duration=scene_duration,
                                query=stock_query,
                                keywords=keywords,
                                video_format=settings.format,
                            )
                        )
                except ProviderAuthError as exc:
                    disabled_providers.add("pixabay")
                    warnings.append(str(exc))
                except (ProviderPausedError, ProviderConnectionError):
                    pass
                except Exception as exc:
                    if is_dns_or_connect_error(exc):
                        circuit_breaker.record_connection_failure(
                            "pixabay", format_exception_message(exc)
                        )
                    else:
                        warnings.append(
                            f"pixabay search warning for query '{stock_query}': {format_exception_message(exc)}"
                        )

            return [
                clip
                for clip in collected
                if _clip_meets_quality_floor(
                    clip,
                    video_format=settings.format,
                    scene_duration=scene_duration,
                    allow_artwork=allow_artwork,
                )
            ]

        async def _gather_for_scene(
            client: httpx.AsyncClient,
            scene: PacedScene,
        ) -> tuple[str, list[MediaClip]]:
            plan = visual_plans[scene.id]
            photo_query = (plan.entity_focus or plan.visual_query).strip()
            has_stock_keys = bool(coverr_key or active_pixabay_slots)
            is_real_photo_scene = plan.preferred_media_type == "real_photo"
            allow_artwork = scene_requests_artwork(scene.spoken_line, story_theme, plan.visual_query)
            allow_museums = is_real_photo_scene or _is_historical_or_cultural_context(
                scene.spoken_line, story_theme, plan
            )
            include_nasa = is_real_photo_scene or _is_space_or_science_context(
                scene.spoken_line, story_theme, plan
            )

            # Video-first routing: "video" scenes search stock video first; "real_photo" or keyless scenes query photo archives.
            # Interactive custom scene search enables both stock + photo archives (when enabled) and queries Pixabay directly.
            include_stock = has_stock_keys
            include_photos = enable_real_photos and (
                _custom_search_mode or is_real_photo_scene or not has_stock_keys
            )

            clips = await _query_providers_for_query(
                client,
                stock_query=plan.visual_query,
                photo_query=photo_query,
                spoken_line=scene.spoken_line,
                keywords=plan.visual_keywords,
                scene_duration=scene.duration_sec,
                include_stock=include_stock,
                include_photos=include_photos,
                allow_artwork=allow_artwork,
                allow_museum_archives=allow_museums,
                include_nasa=include_nasa or _custom_search_mode,
                force_pixabay=_custom_search_mode,
            )

            unique_by_id: dict[str, MediaClip] = {}
            for clip in clips:
                existing = unique_by_id.get(clip.id)
                if existing is None or clip.match_score > existing.match_score:
                    unique_by_id[clip.id] = clip

            if len(unique_by_id) < 1 + MIN_ALTERNATES_PER_SCENE and plan.visual_keywords:
                broad_query = " ".join(plan.visual_keywords[:2]).strip()
                if broad_query and broad_query.lower() != plan.visual_query.lower():
                    extra_clips = await _query_providers_for_query(
                        client,
                        stock_query=broad_query,
                        photo_query=broad_query,
                        spoken_line=scene.spoken_line,
                        keywords=plan.visual_keywords,
                        scene_duration=scene.duration_sec,
                        include_stock=include_stock,
                        include_photos=include_photos,
                        allow_artwork=allow_artwork,
                        allow_museum_archives=allow_museums,
                        include_nasa=include_nasa,
                    )
                    for clip in extra_clips:
                        existing = unique_by_id.get(clip.id)
                        if existing is None or clip.match_score > existing.match_score:
                            unique_by_id[clip.id] = clip

            completed_clips = list(unique_by_id.values())
            eta_sec = gather_tracker.record_completion(1)
            if progress_callback is not None:
                progress_callback(
                    "gather",
                    gather_tracker.completed_items,
                    len(scenes),
                    eta_sec,
                    f"Searched media for {gather_tracker.completed_items}/{len(scenes)} scenes",
                )
            return scene.id, completed_clips

        async def _execute_searches(client: httpx.AsyncClient) -> dict[str, list[MediaClip]]:
            gathered = await asyncio.gather(
                *(_gather_for_scene(client, scene) for scene in scenes)
            )
            pools = {scene_id: clips for scene_id, clips in gathered}

            judging_result = await self._visual_judge.score_candidates(
                mode=scoring_mode,
                scenes=scenes,
                visual_plans=visual_plans,
                pools_by_scene_id=pools,
                video_format=settings.format,
                story_theme=story_theme,
                router_session=vision_router_session,
                progress_callback=(
                    (
                        lambda c, t, eta, msg: progress_callback(
                            "score", c, t, eta, msg
                        )
                    )
                    if progress_callback is not None
                    else None
                ),
            )
            warnings.extend(judging_result.warnings)
            judged_pools = dict(judging_result.pools_by_scene_id)
            effective_scoring_mode = judging_result.effective_mode

            # Accuracy-locked Pass 2 fallback:
            # - "video" scenes without a passing video (>= 0.45) escalate to Pixabay (if skipped), fallback_query stock, and accurate HD photos.
            # - "real_photo" scenes below threshold escalate to fallback_query.
            has_stock_keys = bool(coverr_key or active_pixabay_slots)
            second_pass_scenes: list[PacedScene] = []
            for scene in scenes:
                pool = judged_pools.get(scene.id, [])
                plan = visual_plans[scene.id]
                fallback_q = (plan.fallback_query or "").strip()
                if plan.preferred_media_type == "video":
                    has_passing_video = any(
                        c.media_type == "video" and c.match_score >= LOW_MATCH_SCORE_THRESHOLD
                        for c in pool
                    )
                    if not has_passing_video and (
                        has_stock_keys
                        or enable_real_photos
                        or (fallback_q and fallback_q.lower() != plan.visual_query.lower())
                    ):
                        second_pass_scenes.append(scene)
                else:
                    top_score = pool[0].match_score if pool else 0.0
                    if (
                        top_score < LOW_MATCH_SCORE_THRESHOLD
                        and fallback_q
                        and fallback_q.lower() != plan.visual_query.lower()
                    ):
                        second_pass_scenes.append(scene)

            if second_pass_scenes:
                async def _fallback_for_scene(scene: PacedScene) -> tuple[str, list[MediaClip]]:
                    plan = visual_plans[scene.id]
                    fb_query = (plan.fallback_query or "").strip()
                    photo_query = (plan.entity_focus or plan.visual_query).strip()
                    allow_artwork = scene_requests_artwork(
                        scene.spoken_line, story_theme, plan.visual_query
                    )
                    allow_museums = _is_historical_or_cultural_context(
                        scene.spoken_line, story_theme, plan
                    )
                    include_nasa = _is_space_or_science_context(
                        scene.spoken_line, story_theme, plan
                    )

                    fb_collected: list[MediaClip] = []
                    if plan.preferred_media_type == "video":
                        # 1) Query forced Pixabay on original query + accurate general HD photos (no museums on non-historical video scenes).
                        if has_stock_keys or enable_real_photos:
                            fb_collected.extend(
                                await _query_providers_for_query(
                                    client,
                                    stock_query=plan.visual_query,
                                    photo_query=photo_query,
                                    spoken_line=scene.spoken_line,
                                    keywords=plan.visual_keywords,
                                    scene_duration=scene.duration_sec,
                                    include_stock=bool(active_pixabay_slots),
                                    include_photos=enable_real_photos,
                                    allow_artwork=allow_artwork,
                                    allow_museum_archives=allow_museums,
                                    include_nasa=include_nasa,
                                    force_pixabay=True,
                                )
                            )
                        # 2) Query broader thematic fallback_query across stock + allowed photo providers.
                        if fb_query and fb_query.lower() != plan.visual_query.lower():
                            fb_collected.extend(
                                await _query_providers_for_query(
                                    client,
                                    stock_query=fb_query,
                                    photo_query=fb_query,
                                    spoken_line=scene.spoken_line,
                                    keywords=plan.visual_keywords,
                                    scene_duration=scene.duration_sec,
                                    include_stock=has_stock_keys,
                                    include_photos=enable_real_photos,
                                    allow_artwork=allow_artwork,
                                    allow_museum_archives=allow_museums,
                                    include_nasa=include_nasa,
                                    force_pixabay=True,
                                )
                            )
                    else:
                        fb_collected.extend(
                            await _query_providers_for_query(
                                client,
                                stock_query=fb_query,
                                photo_query=fb_query,
                                spoken_line=scene.spoken_line,
                                keywords=plan.visual_keywords,
                                scene_duration=scene.duration_sec,
                                include_stock=has_stock_keys,
                                include_photos=enable_real_photos,
                                allow_artwork=allow_artwork,
                                allow_museum_archives=True,
                                include_nasa=True,
                            )
                        )

                    existing_ids = {c.id for c in judged_pools.get(scene.id, [])}
                    fresh_by_id: dict[str, MediaClip] = {}
                    for clip in fb_collected:
                        if clip.id not in existing_ids and clip.id not in fresh_by_id:
                            fresh_by_id[clip.id] = clip
                    return scene.id, list(fresh_by_id.values())

                fb_gathered = await asyncio.gather(
                    *(_fallback_for_scene(scene) for scene in second_pass_scenes)
                )
                fb_new_pools = {sid: clips for sid, clips in fb_gathered if clips}
                if fb_new_pools:
                    fb_judging = await self._visual_judge.score_candidates(
                        mode=effective_scoring_mode,
                        scenes=[s for s in second_pass_scenes if s.id in fb_new_pools],
                        visual_plans=visual_plans,
                        pools_by_scene_id=fb_new_pools,
                        video_format=settings.format,
                        story_theme=story_theme,
                        router_session=vision_router_session,
                        progress_callback=(
                            (
                                lambda c, t, eta, msg: progress_callback(
                                    "score", c, t, eta, msg
                                )
                            )
                            if progress_callback is not None
                            else None
                        ),
                    )
                    warnings.extend(fb_judging.warnings)
                    for sid, new_scored in fb_judging.pools_by_scene_id.items():
                        merged = {c.id: c for c in judged_pools.get(sid, [])}
                        for clip in new_scored:
                            prev = merged.get(clip.id)
                            if prev is None or clip.match_score > prev.match_score:
                                merged[clip.id] = clip
                        judged_pools[sid] = sorted(
                            merged.values(),
                            key=lambda c: (c.match_score, c.id),
                            reverse=True,
                        )

            self._last_effective_scoring_mode = effective_scoring_mode
            return judged_pools

        self._last_effective_scoring_mode: VisualScoringMode = scoring_mode
        if self._http_client is not None:
            judged_pools = await _execute_searches(self._http_client)
        else:
            async with create_ipv4_async_client(timeout=20.0) as managed_client:
                judged_pools = await _execute_searches(managed_client)

        effective_mode = self._last_effective_scoring_mode
        warnings.extend(circuit_breaker.collect_warnings())

        # Priority assignment: hook scenes (is_hook=True) get first pick, then real-photo scenes, then others.
        prioritized_scenes = sorted(
            scenes,
            key=lambda s: (
                not s.is_hook,
                visual_plans[s.id].preferred_media_type != "real_photo",
                s.index,
            ),
        )

        used_selected_ids: set[str] = set()
        used_asset_keys: set[str] = set()
        matches_by_scene_id: dict[str, SceneMediaMatch] = {}

        for scene in prioritized_scenes:
            plan = visual_plans[scene.id]
            pool = judged_pools.get(scene.id, [])

            if plan.preferred_media_type == "real_photo":
                ordered_pool = sorted(
                    pool,
                    key=lambda c: (
                        c.match_score >= LOW_MATCH_SCORE_THRESHOLD,
                        c.media_type == "image",
                        c.match_score,
                        c.id,
                    ),
                    reverse=True,
                )
            else:
                # Video-first, accuracy-locked: verified motion video beats accurate photo,
                # and accurate photo (>= 0.45) beats any weak/unrelated video (< 0.45).
                ordered_pool = sorted(
                    pool,
                    key=lambda c: (
                        c.match_score >= LOW_MATCH_SCORE_THRESHOLD,
                        c.media_type == "video",
                        c.match_score,
                        c.id,
                    ),
                    reverse=True,
                )

            selected_clip: Optional[MediaClip] = None
            below_threshold_only = bool(ordered_pool) and all(
                c.match_score < LOW_MATCH_SCORE_THRESHOLD for c in ordered_pool
            )

            if not below_threshold_only:
                for candidate in ordered_pool:
                    if candidate.match_score < LOW_MATCH_SCORE_THRESHOLD:
                        continue
                    asset_key = _canonical_asset_key(candidate)
                    if (
                        candidate.id not in used_selected_ids
                        and asset_key not in used_asset_keys
                    ):
                        selected_clip = candidate
                        used_selected_ids.add(candidate.id)
                        used_asset_keys.add(asset_key)
                        break

            alt_floor = 0.0 if _custom_search_mode else MIN_ALTERNATE_SCORE_THRESHOLD
            alt_limit = (
                max(1, _custom_max_results - (1 if selected_clip is not None else 0))
                if _custom_search_mode
                else max(MIN_ALTERNATES_PER_SCENE, 5)
            )
            remaining = [
                candidate
                for candidate in ordered_pool
                if (selected_clip is None or candidate.id != selected_clip.id)
                and (
                    candidate.match_score >= alt_floor
                    or (_custom_search_mode and len(ordered_pool) <= _custom_max_results)
                )
            ]
            remaining_sorted = sorted(
                remaining,
                key=lambda c: (
                    c.id not in used_selected_ids
                    and _canonical_asset_key(c) not in used_asset_keys,
                    c.match_score,
                    c.id,
                ),
                reverse=True,
            )
            alternates = remaining_sorted[:alt_limit]

            review_reason: Optional[str] = None
            if selected_clip is None:
                if below_threshold_only:
                    review_reason = (
                        f"All {len(ordered_pool)} candidate(s) scored below visual relevance threshold "
                        f"({LOW_MATCH_SCORE_THRESHOLD:.2f}) even after fallback query '{plan.fallback_query}'."
                    )
                else:
                    review_reason = (
                        f"No unique qualifying HD stock clip found for '{plan.visual_query}'."
                    )
                warnings.append(f"{scene.id}: {review_reason}")
                needs_review = True
            else:
                needs_review = False

            matches_by_scene_id[scene.id] = SceneMediaMatch(
                selected_clip=selected_clip,
                alternates=alternates,
                needs_review=needs_review,
                review_reason=review_reason,
            )

        ordered_providers: list[MediaProvider] = [
            p for p in all_providers if p in providers_used
        ]
        return MediaSearchBatchResult(
            matches_by_scene_id=matches_by_scene_id,
            providers_queried=ordered_providers,
            visual_scoring_mode=effective_mode,
            warnings=list(dict.fromkeys(warnings)),
        )

    async def search_single_scene(
        self,
        *,
        scene: Scene,
        query: str,
        settings: GenerationSettings,
        stored_settings: StoredSettings,
        story_theme: Optional[str] = None,
        max_results: int = 8,
        cache_dir: Optional[Path] = None,
    ) -> SingleSceneSearchResult:
        """Run an interactive multi-provider search for a single scene using a user-entered query."""
        clean_query = " ".join(query.strip().split())
        keywords = [
            tok
            for tok in re.findall(r"[a-zA-Z0-9]+", clean_query.lower())
            if len(tok) >= 2
        ][:6]
        if not keywords and clean_query:
            keywords = [clean_query.lower()]

        paced_scene = PacedScene(
            id=scene.id,
            index=scene.index,
            start_sec=scene.start_sec,
            end_sec=scene.end_sec,
            duration_sec=scene.duration_sec,
            is_hook=scene.is_hook,
            spoken_line=scene.spoken_line,
            words=[],
        )
        preferred = scene.preferred_media_type or "video"
        plan = SceneVisualPlan(
            scene_id=scene.id,
            visual_query=clean_query,
            visual_keywords=keywords,
            source="fallback",
            fallback_query=clean_query,
            preferred_media_type=preferred,
            entity_focus=clean_query if preferred == "real_photo" else None,
        )
        batch = await self.search_scenes(
            [paced_scene],
            {scene.id: plan},
            settings,
            stored_settings,
            story_theme=story_theme,
            cache_dir=cache_dir,
            _custom_search_mode=True,
            _custom_max_results=max(1, max_results),
        )
        match = batch.matches_by_scene_id.get(scene.id)
        candidates: list[MediaClip] = []
        if match is not None:
            if match.selected_clip is not None:
                candidates.append(match.selected_clip)
            candidates.extend(match.alternates)
        return SingleSceneSearchResult(
            candidates=candidates[: max(1, max_results)],
            providers_queried=batch.providers_queried,
            warnings=batch.warnings,
        )
