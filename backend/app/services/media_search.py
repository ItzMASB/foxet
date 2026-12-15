"""Parallel stock media search across Pexels and Pixabay with rate limiting and deduplication."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.config import LOW_MATCH_SCORE_THRESHOLD, MIN_ALTERNATES_PER_SCENE
from app.models.settings import StoredSettings
from app.models.timeline import (
    GenerationSettings,
    MediaClip,
    MediaProvider,
    SourceAttribution,
    VideoFormat,
)
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan

PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"

TARGET_ASPECT_RATIOS: dict[VideoFormat, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
    "1:1": 1.0,
}

PEXELS_ORIENTATIONS: dict[VideoFormat, str] = {
    "16:9": "landscape",
    "9:16": "portrait",
    "1:1": "square",
}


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


@dataclass(frozen=True)
class MediaSearchBatchResult:
    """Aggregated stock media results across all scenes."""

    matches_by_scene_id: dict[str, SceneMediaMatch]
    providers_queried: list[MediaProvider]
    warnings: list[str]


def _tokenize_text(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(tok) >= 2}


def _compute_match_score(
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
    resolution_score = min(1.0, max(0.2, min_dim / 720.0))

    if clip_duration >= scene_duration:
        duration_score = 0.95 if clip_duration > 60.0 else 1.0
    else:
        duration_score = max(0.2, clip_duration / max(scene_duration, 0.1))

    query_tokens = _tokenize_text(" ".join([query, *keywords]))
    clip_tokens = _tokenize_text(title_or_tags)
    if query_tokens and clip_tokens:
        overlap = len(query_tokens & clip_tokens) / len(query_tokens)
        relevance_score = 0.55 + 0.45 * min(1.0, overlap)
    else:
        relevance_score = 0.65

    total = (
        0.35 * aspect_score
        + 0.20 * resolution_score
        + 0.20 * duration_score
        + 0.25 * relevance_score
    )
    return round(min(1.0, max(0.0, total)), 4)


def _normalize_pexels_videos(
    payload: dict[str, Any],
    *,
    scene_duration: float,
    query: str,
    keywords: list[str],
    video_format: VideoFormat,
) -> list[MediaClip]:
    clips: list[MediaClip] = []
    for item in payload.get("videos") or []:
        provider_id = str(item.get("id") or "").strip()
        if not provider_id:
            continue

        video_files = [
            vf
            for vf in (item.get("video_files") or [])
            if vf.get("link") and (vf.get("width") or 0) > 0 and (vf.get("height") or 0) > 0
        ]
        if not video_files:
            continue

        mp4_files = [vf for vf in video_files if "mp4" in str(vf.get("file_type", "")).lower()]
        pool = mp4_files or video_files
        hd_candidates = [vf for vf in pool if int(vf.get("width", 0)) <= 1920]
        primary_file = max(hd_candidates or pool, key=lambda vf: int(vf.get("width", 0)))
        preview_file = min(pool, key=lambda vf: int(vf.get("width", 0)))

        width = int(primary_file["width"])
        height = int(primary_file["height"])
        duration_sec = round(max(float(item.get("duration") or 5.0), 0.1), 3)

        source_url = str(item.get("url") or f"https://www.pexels.com/video/{provider_id}/")
        slug_title = source_url.rstrip("/").split("/")[-1].replace("-", " ")
        user = item.get("user") or {}
        creator_name = str(user.get("name") or "Pexels Creator").strip()
        creator_url = user.get("url")

        score = _compute_match_score(
            width=width,
            height=height,
            clip_duration=duration_sec,
            scene_duration=scene_duration,
            title_or_tags=slug_title,
            query=query,
            keywords=keywords,
            video_format=video_format,
        )

        clips.append(
            MediaClip(
                id=f"pexels:{provider_id}",
                provider="pexels",
                provider_id=provider_id,
                media_type="video",
                title=slug_title or f"Pexels video {provider_id}",
                video_url=str(primary_file["link"]),
                preview_url=str(preview_file["link"]),
                thumbnail_url=item.get("image"),
                duration_sec=duration_sec,
                trim_start_sec=0.0,
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                match_score=score,
                attribution=SourceAttribution(
                    provider="pexels",
                    creator_name=creator_name,
                    creator_url=str(creator_url) if creator_url else None,
                    source_url=source_url,
                    license="Pexels License",
                ),
            )
        )
    return clips


def _normalize_pixabay_videos(
    payload: dict[str, Any],
    *,
    scene_duration: float,
    query: str,
    keywords: list[str],
    video_format: VideoFormat,
) -> list[MediaClip]:
    clips: list[MediaClip] = []
    for hit in payload.get("hits") or []:
        provider_id = str(hit.get("id") or "").strip()
        if not provider_id:
            continue

        videos = hit.get("videos") or {}
        variants: list[dict[str, Any]] = []
        for variant_name in ("large", "medium", "small", "tiny"):
            variant = videos.get(variant_name)
            if (
                isinstance(variant, dict)
                and variant.get("url")
                and int(variant.get("width") or 0) > 0
                and int(variant.get("height") or 0) > 0
            ):
                variants.append(variant)
        if not variants:
            continue

        hd_variants = [v for v in variants if int(v["width"]) <= 1920]
        primary = max(hd_variants or variants, key=lambda v: int(v["width"]))
        preview = min(variants, key=lambda v: int(v["width"]))

        width = int(primary["width"])
        height = int(primary["height"])
        duration_sec = round(max(float(hit.get("duration") or 5.0), 0.1), 3)
        tags = str(hit.get("tags") or "").strip()
        creator_name = str(hit.get("user") or "Pixabay Creator").strip()
        user_id = hit.get("user_id")
        creator_url = (
            f"https://pixabay.com/users/{creator_name}-{user_id}/"
            if user_id
            else None
        )
        source_url = str(hit.get("pageURL") or f"https://pixabay.com/videos/id-{provider_id}/")
        thumb_url = primary.get("thumbnail") or preview.get("thumbnail") or hit.get("userImageURL")

        score = _compute_match_score(
            width=width,
            height=height,
            clip_duration=duration_sec,
            scene_duration=scene_duration,
            title_or_tags=tags,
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
                title=tags or f"Pixabay video {provider_id}",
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
                    creator_name=creator_name,
                    creator_url=creator_url,
                    source_url=source_url,
                    license="Pixabay Content License",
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
    """Async parallel stock media search service with rate limiting and cross-scene deduplication."""

    def __init__(
        self,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
        max_attempts: int = 3,
        max_concurrency_per_provider: int = 3,
    ) -> None:
        self._http_client = http_client
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._max_attempts = max(1, max_attempts)
        self._max_concurrency = max(1, max_concurrency_per_provider)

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
    ) -> dict[str, Any]:
        last_error: Optional[str] = None

        for attempt in range(self._max_attempts):
            response: Optional[httpx.Response] = None
            async with semaphore:
                if provider in disabled_providers:
                    raise ProviderAuthError(provider, 401)
                try:
                    response = await client.get(url, params=params, headers=headers or {})
                except httpx.HTTPError as exc:
                    last_error = f"{provider} network error: {exc}"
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
                raise RuntimeError(
                    f"{provider} search failed (HTTP {response.status_code}): {response.text[:200]}"
                )

            return response.json()

        raise RuntimeError(last_error or f"{provider} search failed.")

    async def _search_pexels(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        disabled_providers: set[MediaProvider],
        api_key: str,
        query: str,
        keywords: list[str],
        scene_duration: float,
        video_format: VideoFormat,
    ) -> list[MediaClip]:
        payload = await self._request_with_retry(
            client,
            semaphore,
            disabled_providers,
            "pexels",
            PEXELS_SEARCH_URL,
            params={
                "query": query,
                "per_page": 10,
                "orientation": PEXELS_ORIENTATIONS[video_format],
            },
            headers={"Authorization": api_key},
        )
        return _normalize_pexels_videos(
            payload,
            scene_duration=scene_duration,
            query=query,
            keywords=keywords,
            video_format=video_format,
        )

    async def _search_pixabay(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        disabled_providers: set[MediaProvider],
        api_key: str,
        query: str,
        keywords: list[str],
        scene_duration: float,
        video_format: VideoFormat,
    ) -> list[MediaClip]:
        payload = await self._request_with_retry(
            client,
            semaphore,
            disabled_providers,
            "pixabay",
            PIXABAY_SEARCH_URL,
            params={
                "key": api_key,
                "q": query,
                "per_page": 10,
                "video_type": "film",
                "safesearch": "true",
            },
        )
        return _normalize_pixabay_videos(
            payload,
            scene_duration=scene_duration,
            query=query,
            keywords=keywords,
            video_format=video_format,
        )

    async def _query_enabled_providers(
        self,
        client: httpx.AsyncClient,
        semaphores: dict[MediaProvider, asyncio.Semaphore],
        disabled_providers: set[MediaProvider],
        pexels_key: str,
        pixabay_key: str,
        query: str,
        keywords: list[str],
        scene_duration: float,
        video_format: VideoFormat,
        warnings: list[str],
    ) -> list[MediaClip]:
        tasks: list[tuple[MediaProvider, Awaitable[list[MediaClip]]]] = []
        if pexels_key and "pexels" not in disabled_providers:
            tasks.append(
                (
                    "pexels",
                    self._search_pexels(
                        client,
                        semaphores["pexels"],
                        disabled_providers,
                        pexels_key,
                        query,
                        keywords,
                        scene_duration,
                        video_format,
                    ),
                )
            )
        if pixabay_key and "pixabay" not in disabled_providers:
            tasks.append(
                (
                    "pixabay",
                    self._search_pixabay(
                        client,
                        semaphores["pixabay"],
                        disabled_providers,
                        pixabay_key,
                        query,
                        keywords,
                        scene_duration,
                        video_format,
                    ),
                )
            )

        if not tasks:
            return []

        results = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
        combined: list[MediaClip] = []
        for (provider, _), outcome in zip(tasks, results):
            if isinstance(outcome, ProviderAuthError):
                disabled_providers.add(provider)
                warnings.append(str(outcome))
            elif isinstance(outcome, Exception):
                warnings.append(f"{provider} search warning for query '{query}': {outcome}")
            else:
                combined.extend(outcome)
        return combined

    async def search_scenes(
        self,
        scenes: list[PacedScene],
        visual_plans: dict[str, SceneVisualPlan],
        settings: GenerationSettings,
        stored_settings: StoredSettings,
    ) -> MediaSearchBatchResult:
        """Query Pexels & Pixabay in parallel, deduplicate across scenes, and save >=3 alternates."""
        pexels_key = (stored_settings.pexels_api_key or "").strip()
        pixabay_key = (stored_settings.pixabay_api_key or "").strip()

        providers_queried: list[MediaProvider] = []
        if pexels_key:
            providers_queried.append("pexels")
        if pixabay_key:
            providers_queried.append("pixabay")

        if not providers_queried:
            return MediaSearchBatchResult(
                matches_by_scene_id={
                    scene.id: SceneMediaMatch(
                        selected_clip=None,
                        alternates=[],
                        needs_review=True,
                    )
                    for scene in scenes
                },
                providers_queried=[],
                warnings=[
                    "Neither Pexels nor Pixabay API key is configured; scenes marked needs_review=true."
                ],
            )

        warnings: list[str] = []
        disabled_providers: set[MediaProvider] = set()
        semaphores: dict[MediaProvider, asyncio.Semaphore] = {
            "pexels": asyncio.Semaphore(self._max_concurrency),
            "pixabay": asyncio.Semaphore(self._max_concurrency),
        }

        async def _gather_for_scene(
            client: httpx.AsyncClient,
            scene: PacedScene,
        ) -> list[MediaClip]:
            plan = visual_plans[scene.id]
            clips = await self._query_enabled_providers(
                client,
                semaphores,
                disabled_providers,
                pexels_key,
                pixabay_key,
                plan.visual_query,
                plan.visual_keywords,
                scene.duration_sec,
                settings.format,
                warnings,
            )

            unique_by_id: dict[str, MediaClip] = {}
            for clip in clips:
                existing = unique_by_id.get(clip.id)
                if existing is None or clip.match_score > existing.match_score:
                    unique_by_id[clip.id] = clip

            # Broaden search using concise keywords if fewer than 1 selected + 3 alternates exist.
            if len(unique_by_id) < 1 + MIN_ALTERNATES_PER_SCENE and plan.visual_keywords:
                broad_query = " ".join(plan.visual_keywords[:2]).strip()
                if broad_query and broad_query.lower() != plan.visual_query.lower():
                    extra_clips = await self._query_enabled_providers(
                        client,
                        semaphores,
                        disabled_providers,
                        pexels_key,
                        pixabay_key,
                        broad_query,
                        plan.visual_keywords,
                        scene.duration_sec,
                        settings.format,
                        warnings,
                    )
                    for clip in extra_clips:
                        existing = unique_by_id.get(clip.id)
                        if existing is None or clip.match_score > existing.match_score:
                            unique_by_id[clip.id] = clip

            return sorted(
                unique_by_id.values(),
                key=lambda c: (c.match_score, c.id),
                reverse=True,
            )

        if self._http_client is not None:
            per_scene_pools = await asyncio.gather(
                *(_gather_for_scene(self._http_client, scene) for scene in scenes)
            )
        else:
            async with httpx.AsyncClient(timeout=20.0) as managed_client:
                per_scene_pools = await asyncio.gather(
                    *(_gather_for_scene(managed_client, scene) for scene in scenes)
                )

        # Deterministic sequential deduplication of selected_clip across scenes.
        used_selected_ids: set[str] = set()
        matches_by_scene_id: dict[str, SceneMediaMatch] = {}

        for scene, pool in zip(scenes, per_scene_pools):
            selected_clip: Optional[MediaClip] = None
            for candidate in pool:
                if candidate.id not in used_selected_ids:
                    selected_clip = candidate
                    used_selected_ids.add(candidate.id)
                    break

            remaining = [
                candidate
                for candidate in pool
                if selected_clip is None or candidate.id != selected_clip.id
            ]
            # Prefer clips not yet selected by earlier scenes as alternates, keeping up to 5.
            remaining_sorted = sorted(
                remaining,
                key=lambda c: (c.id not in used_selected_ids, c.match_score, c.id),
                reverse=True,
            )
            alternates = remaining_sorted[: max(MIN_ALTERNATES_PER_SCENE, 5)]

            if selected_clip is None:
                warnings.append(
                    f"No unique stock clip found for {scene.id}; scene flagged needs_review=true."
                )
                needs_review = True
            else:
                needs_review = selected_clip.match_score < LOW_MATCH_SCORE_THRESHOLD

            matches_by_scene_id[scene.id] = SceneMediaMatch(
                selected_clip=selected_clip,
                alternates=alternates,
                needs_review=needs_review,
            )

        # Deduplicate warnings while preserving order.
        unique_warnings = list(dict.fromkeys(warnings))
        return MediaSearchBatchResult(
            matches_by_scene_id=matches_by_scene_id,
            providers_queried=providers_queried,
            warnings=unique_warnings,
        )
