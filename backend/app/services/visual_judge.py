"""Visual judging ('gemini_vision', 'full' OpenCLIP, and fixed 'lite' semantic/tag scoring)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config import DEFAULT_LOCAL_VLM_URL, FOXET_USER_AGENT
from app.models.timeline import MediaClip, VideoFormat, VisualScoringMode
from app.services.eta import StageEtaTracker
from app.services.http_client import create_ipv4_async_client, file_uri_to_path
from app.services.llm_router import LLMRouterSession, PayloadTooLargeError, VisionImageInput
from app.services.pacing import PacedScene
from app.services.photo_providers import is_non_photo_or_artwork, scene_requests_artwork
from app.services.story import GENERIC_VAGUE_WORDS, STOPWORDS, SceneVisualPlan

TARGET_ASPECT_RATIOS: dict[VideoFormat, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
    "1:1": 1.0,
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_OFF_THEME_MISMATCH_RE = re.compile(
    r"\b(?:panda|dog|puppy|cat|kitten|massage|spa|salon|office\s+meeting|lego|cartoon|meme|"
    r"flowers?|bouquets?|tulips?|dais(?:y|ies)|daffodils?|hibiscus|sunflowers?|blossoms?|petals?)\b",
    re.IGNORECASE,
)
_ELECTRICITY_SCENE_RE = re.compile(
    r"\b(?:electric|electrical|electricity|alternating\s+current|direct\s+current|"
    r"voltages?|circuits?|power\s+grids?|power\s+lines?|transformers?|generators?|"
    r"substations?|wiring|electric\s+arc)\b",
    re.IGNORECASE,
)
_WATER_EXPLICIT_RE = re.compile(
    r"\b(?:water|ocean|sea|waves?|rivers?|hydroelectric|hydro|niagara|waterfalls?|"
    r"streams?|lakes?|tidal)\b",
    re.IGNORECASE,
)
_WATER_CLIP_RE = re.compile(
    r"\b(?:oceans?|seas?|seascape|waves?|surf|surfing|beach(?:es)?|coastlines?|shorelines?|"
    r"underwater|coral|rivers?|streams?|waterfalls?|lakes?|ripples?|tides?|tidal|marines?)\b",
    re.IGNORECASE,
)
_ABSTRACT_PAINT_FLUID_RE = re.compile(
    r"\b(?:paint|paints|painted|acrylic|acrylics|ink|inks|oil\s+bubbles?|soap\s+bubbles?|"
    r"bubbles?|fluid\s+art|liquid\s+art|marbling|glitter|confetti|pigments?|"
    r"paint\s+drops?|colorful\s+drops?|abstract\s+fluid|abstract\s+liquid|"
    r"pouring\s+paint|color\s+splash)\b",
    re.IGNORECASE,
)
_CHECKOUT_UI_CLIP_RE = re.compile(
    r"\b(?:paypal|checkouts?|check\s+out|credit\s+cards?|debit\s+cards?|security\s+code|"
    r"cvv|shopping\s+carts?|add\s+to\s+cart|e-?commerce|online\s+payments?|payment\s+forms?|"
    r"login\s+forms?|login\s+screen|sign\s+in\s+form|password\s+input|billing\s+forms?|"
    r"buy\s+now|order\s+summary)\b",
    re.IGNORECASE,
)
_PAYMENT_CONTEXT_RE = re.compile(
    r"\b(?:paypal|checkout|payment|payments|e-?commerce|online\s+shop|shopping\s+cart|"
    r"credit\s+card|debit\s+card|billing|invoice|purchase|login|sign\s+in|password)\b",
    re.IGNORECASE,
)


class VisualScoringUnavailableError(RuntimeError):
    """Raised when full VLM dependencies or weights are not available locally."""


class VlmScorer(Protocol):
    """Protocol for local vision-language similarity scoring."""

    def ensure_ready(self) -> None:
        """Load model weights or raise VisualScoringUnavailableError if unavailable."""

    def score(self, image_bytes: bytes, text: str) -> float:
        """Return a similarity score in [0.0, 1.0] between an image and text query."""


class OpenClipVlmScorer:
    """Optional local OpenCLIP scorer using the [full] extra when installed."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
    ) -> None:
        self._model_name = model_name
        self._pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"

    def ensure_ready(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VisualScoringUnavailableError(
                "Full visual scoring dependencies (open-clip-torch, torch) are not installed."
            ) from exc

        _ = Image
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self._model_name,
                pretrained=self._pretrained,
                device=device,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self._model_name)
        except Exception as exc:
            raise VisualScoringUnavailableError(
                f"Failed to load local OpenCLIP weights ({self._model_name}): {exc}"
            ) from exc

        self._torch = torch
        self._device = device
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer

    def score(self, image_bytes: bytes, text: str) -> float:
        self.ensure_ready()
        from PIL import Image

        assert self._torch is not None
        assert self._model is not None
        assert self._preprocess is not None
        assert self._tokenizer is not None

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            image_tensor = self._preprocess(rgb).unsqueeze(0).to(self._device)

        text_tokens = self._tokenizer([text]).to(self._device)
        with self._torch.no_grad():
            image_feat = self._model.encode_image(image_tensor)
            text_feat = self._model.encode_text(text_tokens)
            image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            cosine = float((image_feat @ text_feat.T).squeeze().item())

        normalized = (cosine - 0.10) / 0.30
        return round(min(1.0, max(0.0, normalized)), 4)


class _VisionBatchCandidateResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int
    visual_score: float = Field(..., ge=0.0, le=1.0)
    is_relevant: bool = True
    reject_reason: Optional[str] = None


class _VisionBatchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidates: list[_VisionBatchCandidateResult] = Field(default_factory=list)


@dataclass(frozen=True)
class VisualJudgingResult:
    """Scored candidate pools plus resolved effective visual scoring mode and warnings."""

    pools_by_scene_id: dict[str, list[MediaClip]]
    effective_mode: VisualScoringMode
    warnings: list[str]


def _tokens(text: str) -> list[str]:
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in STOPWORDS
    ]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _clip_searchable_text(clip: MediaClip) -> str:
    slug = urlparse(clip.attribution.source_url).path.replace("-", " ").replace("_", " ").replace("/", " ")
    # Ignore numeric IDs or domain boilerplate words from URLs.
    filtered_slug_words = [
        word
        for word in slug.split()
        if word.isalpha()
        and word.lower()
        not in {"video", "videos", "photo", "photos", "image", "details", "wiki", "file", "item"}
    ]
    return f"{clip.title or ''} {' '.join(filtered_slug_words)}".strip()


def compute_lite_match_score(
    clip: MediaClip,
    *,
    scene_duration: float,
    spoken_line: str,
    plan: SceneVisualPlan,
    video_format: VideoFormat,
    story_theme: Optional[str] = None,
) -> float:
    """Compute genuine query + story-theme + metadata relevance score (eliminating flat 0.86 ties)."""
    target_ar = TARGET_ASPECT_RATIOS[video_format]
    clip_ar = clip.width / max(1, clip.height)
    aspect_diff = abs(clip_ar - target_ar) / max(target_ar, 1.0)
    aspect_score = max(0.0, 1.0 - min(aspect_diff, 1.0))

    min_dim = min(clip.width, clip.height)
    resolution_score = min(1.0, max(0.25, min_dim / 1080.0))

    if clip.media_type == "image" or clip.duration_sec is None:
        duration_score = 0.95
    elif clip.duration_sec >= scene_duration:
        duration_score = 0.95 if clip.duration_sec > 60.0 else 1.0
    else:
        duration_score = max(0.15, clip.duration_sec / max(scene_duration, 0.1))

    # Separate strong literal/metaphor query terms, broad spoken/keyword terms, and global story_theme terms.
    primary_query_tokens = _tokens(
        f"{plan.visual_query} {getattr(plan, 'metaphor_query', '') or ''} {plan.entity_focus or ''}"
    )
    context_tokens = _tokens(" ".join([*plan.visual_keywords, spoken_line]))
    theme_tokens = _tokens(story_theme or "")
    searchable_text = _clip_searchable_text(clip)
    clip_tokens = _tokens(searchable_text)

    clip_set = set(clip_tokens)
    query_set = set(primary_query_tokens)
    theme_set = set(theme_tokens)
    context_set = set(context_tokens)

    # Disambiguate vague words like "giant" / "back" — don't give query credit if ONLY a vague modifier matched.
    concrete_query_set = {tok for tok in query_set if tok not in GENERIC_VAGUE_WORDS}
    active_query_set = concrete_query_set or query_set
    concrete_context_set = {tok for tok in context_set if tok not in GENERIC_VAGUE_WORDS} or context_set

    if clip_set and active_query_set:
        concrete_hits = len(active_query_set & clip_set) / len(active_query_set)
        theme_hits = (len(theme_set & clip_set) / len(theme_set)) if theme_set else 0.0
        context_hits = (
            len(concrete_context_set & clip_set) / len(concrete_context_set)
            if concrete_context_set
            else 0.0
        )

        q_bi = _bigrams(primary_query_tokens)
        c_bi = _bigrams(clip_tokens)
        bigram_overlap = (len(q_bi & c_bi) / len(q_bi)) if q_bi else 0.0

        # Topic overlap must come from scene query / spoken context; pure theme or aspect/resolution cannot rescue zero match.
        if concrete_hits == 0.0 and context_hits == 0.0:
            topic_relevance = 0.0
        else:
            topic_relevance = min(
                1.0,
                0.65 * concrete_hits
                + 0.25 * context_hits
                + 0.10 * bigram_overlap
                + 0.15 * theme_hits,
            )
    elif clip_set and concrete_context_set:
        topic_relevance = min(1.0, 0.50 * (len(concrete_context_set & clip_set) / len(concrete_context_set)))
    else:
        topic_relevance = 0.0

    # Reject artwork/engravings/paintings unless scene or story theme explicitly requests art.
    allow_artwork = scene_requests_artwork(spoken_line, story_theme, plan.visual_query)
    if not allow_artwork and is_non_photo_or_artwork(searchable_text, allow_artwork=False):
        topic_relevance = 0.0

    # Extra off-theme penalty if clip carries obvious misleading stock words absent from spoken line & theme.
    clip_text_lower = searchable_text.lower()
    expected_text_lower = f"{plan.visual_query} {getattr(plan, 'metaphor_query', '') or ''} {story_theme or ''} {spoken_line}".lower()
    if _OFF_THEME_MISMATCH_RE.search(clip_text_lower) and not _OFF_THEME_MISMATCH_RE.search(expected_text_lower):
        topic_relevance = 0.0

    # Electricity homonym trap: reject ocean/water clips on electricity/current scenes unless water/hydro is explicitly requested.
    if (
        _ELECTRICITY_SCENE_RE.search(expected_text_lower)
        and not _WATER_EXPLICIT_RE.search(spoken_line.lower())
        and _WATER_CLIP_RE.search(clip_text_lower)
    ):
        topic_relevance = 0.0

    # Abstract paint / fluid / oil bubbles tagged with "space" / "cosmos": reject on non-art/space/documentary scenes.
    if (
        not allow_artwork
        and _ABSTRACT_PAINT_FLUID_RE.search(clip_text_lower)
        and not _ABSTRACT_PAINT_FLUID_RE.search(expected_text_lower)
    ):
        topic_relevance = 0.0

    # Web checkout / PayPal / credit-card / login forms: reject unless the script is about online payments.
    if (
        _CHECKOUT_UI_CLIP_RE.search(clip_text_lower)
        and not _PAYMENT_CONTEXT_RE.search(expected_text_lower)
    ):
        topic_relevance = 0.0

    # Hard semantic/topic gate: zero/low topic relevance is capped <= 0.25 regardless of HD/aspect/duration/video bonuses.
    if topic_relevance < 0.15:
        gated = (
            0.08 * aspect_score
            + 0.05 * resolution_score
            + 0.04 * duration_score
            + 0.50 * topic_relevance
        )
        return round(min(0.25, max(0.0, gated)), 4)

    relevance_score = min(1.0, 0.18 + 0.82 * topic_relevance)
    base = (
        0.10 * aspect_score
        + 0.07 * resolution_score
        + 0.07 * duration_score
        + 0.76 * relevance_score
    )

    # Accuracy-locked media-type preference: only reward preferred media type when topic relevance >= 0.35.
    if plan.preferred_media_type == "real_photo":
        if clip.media_type == "image" and topic_relevance >= 0.35:
            base += 0.06
        elif clip.media_type == "video":
            base -= 0.08
    else:
        if clip.media_type == "video" and topic_relevance >= 0.35:
            base += 0.05

    return round(min(1.0, max(0.0, base)), 4)


def clip_has_theme_or_query_overlap(
    clip: MediaClip,
    *,
    plan: SceneVisualPlan,
    spoken_line: str,
    story_theme: Optional[str] = None,
    require_query_overlap: bool = False,
) -> bool:
    """Verify a clip shares concrete topic or domain overlap and trips zero off-theme/artwork gates."""
    searchable_text = _clip_searchable_text(clip)
    clip_text_lower = searchable_text.lower()
    metaphor_q = getattr(plan, "metaphor_query", "") or ""
    expected_text_lower = f"{plan.visual_query} {metaphor_q} {story_theme or ''} {spoken_line}".lower()

    allow_artwork = scene_requests_artwork(spoken_line, story_theme, plan.visual_query)
    if not allow_artwork and is_non_photo_or_artwork(searchable_text, allow_artwork=False):
        return False
    if _OFF_THEME_MISMATCH_RE.search(clip_text_lower) and not _OFF_THEME_MISMATCH_RE.search(expected_text_lower):
        return False
    if (
        _ELECTRICITY_SCENE_RE.search(expected_text_lower)
        and not _WATER_EXPLICIT_RE.search(spoken_line.lower())
        and _WATER_CLIP_RE.search(clip_text_lower)
    ):
        return False
    if (
        not allow_artwork
        and _ABSTRACT_PAINT_FLUID_RE.search(clip_text_lower)
        and not _ABSTRACT_PAINT_FLUID_RE.search(expected_text_lower)
    ):
        return False
    if (
        _CHECKOUT_UI_CLIP_RE.search(clip_text_lower)
        and not _PAYMENT_CONTEXT_RE.search(expected_text_lower)
    ):
        return False

    clip_tokens = {tok for tok in _tokens(searchable_text) if tok not in GENERIC_VAGUE_WORDS}
    if not clip_tokens:
        return False

    query_tokens = {
        tok
        for tok in _tokens(
            f"{plan.visual_query} {metaphor_q} {plan.entity_focus or ''} {' '.join(plan.visual_keywords)} {spoken_line}"
        )
        if tok not in GENERIC_VAGUE_WORDS
    }
    if require_query_overlap:
        return bool(clip_tokens & query_tokens)

    theme_tokens = {tok for tok in _tokens(story_theme or "") if tok not in GENERIC_VAGUE_WORDS}
    return bool(clip_tokens & (query_tokens | theme_tokens))


def _detect_image_mime(raw_bytes: bytes, url: str) -> str:
    lowered = url.lower()
    if raw_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if raw_bytes.startswith(b"RIFF") and b"WEBP" in raw_bytes[:16]:
        return "image/webp"
    if lowered.endswith(".png"):
        return "image/png"
    if lowered.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


async def _load_image_bytes(
    url: str,
    http_client: Optional[httpx.AsyncClient],
) -> Optional[bytes]:
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme == "file":
        path = file_uri_to_path(url)
        if path.exists():
            return path.read_bytes()
        return None
    if parsed.scheme not in {"http", "https"}:
        return None

    headers = {
        "User-Agent": FOXET_USER_AGENT,
        "Api-User-Agent": FOXET_USER_AGENT,
    }
    try:
        if http_client is not None:
            resp = await http_client.get(url, headers=headers, follow_redirects=True)
            resp.raise_for_status()
            return resp.content
        async with create_ipv4_async_client(timeout=10.0, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
    except Exception:
        return None


def _compress_vision_thumbnail(
    raw_bytes: bytes,
    mime_type: str,
    *,
    max_width: int = 320,
    quality: int = 78,
) -> tuple[bytes, str]:
    """Resize and JPEG-compress thumbnails to <=320px wide before multimodal vision scoring."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                target_h = max(1, round(rgb.height * (max_width / float(rgb.width))))
                resample = (
                    Image.Resampling.LANCZOS
                    if hasattr(Image, "Resampling")
                    else Image.LANCZOS
                )
                rgb = rgb.resize((max_width, target_h), resample)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=quality, optimize=True)
            return out.getvalue(), "image/jpeg"
    except Exception:
        return raw_bytes, mime_type


class HttpLocalVlmScorer:
    """Optional local vision endpoint scorer (OpenAI-compatible /v1/chat/completions or JSON score API)."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        model: Optional[str] = None,
        timeout: float = 20.0,
    ) -> None:
        self._endpoint_url = (endpoint_url or "").strip()
        self._model = model or os.getenv("FOXET_LOCAL_VLM_MODEL", "local-vlm").strip() or "local-vlm"
        self._timeout = timeout

    def ensure_ready(self) -> None:
        parsed = urlparse(self._endpoint_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise VisualScoringUnavailableError(
                f"Invalid local VLM endpoint URL: {self._endpoint_url!r}."
            )

    def score(self, image_bytes: bytes, text: str) -> float:
        self.ensure_ready()
        compressed, mime = _compress_vision_thumbnail(image_bytes, _detect_image_mime(image_bytes, ""))
        data_url = f"data:{mime};base64,{base64.b64encode(compressed).decode('ascii')}"
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Score from 0.0 to 1.0 how well this image matches the scene query. "
                                f"Reply ONLY with JSON {{\"visual_score\": <float>}}. Query: {text}"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        transport = httpx.HTTPTransport(local_address="0.0.0.0")
        with httpx.Client(timeout=self._timeout, transport=transport, follow_redirects=True) as client:
            response = client.post(self._endpoint_url, json=payload)
            response.raise_for_status()
            body = response.json()

        if isinstance(body, dict):
            if "visual_score" in body:
                return round(min(1.0, max(0.0, float(body["visual_score"]))), 4)
            if "score" in body:
                return round(min(1.0, max(0.0, float(body["score"]))), 4)
            choices = body.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
                content = str(msg.get("content", "")).strip()
                if content:
                    try:
                        parsed = json.loads(content)
                        if isinstance(parsed, dict) and ("visual_score" in parsed or "score" in parsed):
                            val = parsed.get("visual_score", parsed.get("score"))
                            return round(min(1.0, max(0.0, float(val))), 4)
                    except Exception:
                        match = re.search(r"(?:1(?:\.0+)?|0?\.\d+)", content)
                        if match:
                            return round(min(1.0, max(0.0, float(match.group(0)))), 4)
        raise VisualScoringUnavailableError(f"Unexpected local VLM response from {self._endpoint_url}.")


class VisualJudge:
    """Scores candidate thumbnails/images via batched Cloud AI Vision, local VLM/OpenCLIP, or 'lite'."""

    def __init__(
        self,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        vlm_scorer: Optional[VlmScorer] = None,
        local_vlm_url: Optional[str] = None,
        vision_batch_scenes: int = 4,
    ) -> None:
        self._http_client = http_client
        self._vlm_scorer = vlm_scorer
        self._local_vlm_url = local_vlm_url
        self._vision_batch_scenes = max(1, int(vision_batch_scenes))

    async def score_candidates(
        self,
        *,
        mode: VisualScoringMode,
        scenes: list[PacedScene],
        visual_plans: dict[str, SceneVisualPlan],
        pools_by_scene_id: dict[str, list[MediaClip]],
        video_format: VideoFormat,
        story_theme: Optional[str] = None,
        router_session: Optional[LLMRouterSession] = None,
        progress_callback: Optional[Callable[[int, int, Optional[float], Optional[str]], None]] = None,
    ) -> VisualJudgingResult:
        """Score candidates via batched Cloud AI Vision ('full'/'gemini_vision') -> local VLM -> OpenCLIP -> 'lite'."""
        warnings: list[str] = []
        effective_mode: VisualScoringMode = mode
        active_scorer: Optional[VlmScorer] = None

        has_cloud_vision = router_session is not None and router_session.has_usable_vision_slots()
        use_cloud_vision = (
            effective_mode in {"full", "gemini_vision"}
            and self._vlm_scorer is None
            and has_cloud_vision
        )

        if effective_mode in {"full", "gemini_vision"} and not use_cloud_vision:
            resolved_local_url = (
                self._local_vlm_url
                or os.getenv("FOXET_LOCAL_VLM_URL", "").strip()
                or DEFAULT_LOCAL_VLM_URL
            )
            if effective_mode == "gemini_vision" and self._vlm_scorer is None and not resolved_local_url:
                warnings.append(
                    "AI multimodal verification unavailable (no vision-capable slot ready); falling back to local scoring."
                )

            scorer: VlmScorer
            if self._vlm_scorer is not None:
                scorer = self._vlm_scorer
            elif resolved_local_url:
                scorer = HttpLocalVlmScorer(resolved_local_url)
            else:
                scorer = OpenClipVlmScorer()

            try:
                await asyncio.to_thread(scorer.ensure_ready)
                active_scorer = scorer
                effective_mode = "full"
            except Exception as exc:
                effective_mode = "lite"
                warnings.append(
                    f"Full visual scoring unavailable ({exc}); degraded gracefully to lite mode."
                )

        if not scenes:
            return VisualJudgingResult(
                pools_by_scene_id={},
                effective_mode=effective_mode,
                warnings=warnings,
            )

        lite_scored_by_scene: dict[str, list[tuple[MediaClip, float]]] = {}
        allow_artwork_by_scene: dict[str, bool] = {}
        for scene in scenes:
            plan = visual_plans[scene.id]
            candidates = pools_by_scene_id.get(scene.id, [])
            allow_artwork_by_scene[scene.id] = scene_requests_artwork(
                scene.spoken_line,
                story_theme,
                plan.visual_query,
            )
            lite_scored = [
                (
                    clip,
                    compute_lite_match_score(
                        clip,
                        scene_duration=scene.duration_sec,
                        spoken_line=scene.spoken_line,
                        plan=plan,
                        video_format=video_format,
                        story_theme=story_theme,
                    ),
                )
                for clip in candidates
            ]
            lite_scored.sort(key=lambda pair: (pair[1], pair[0].id), reverse=True)
            lite_scored_by_scene[scene.id] = lite_scored

        eta_tracker = StageEtaTracker(
            total_items=len(scenes),
            min_samples=2 if len(scenes) > (self._vision_batch_scenes if use_cloud_vision else 3) else 1,
        )
        vision_results_by_scene: dict[str, dict[str, _VisionBatchCandidateResult]] = {
            scene.id: {} for scene in scenes
        }

        prev_on_wait = (
            getattr(router_session, "_wait_start_cb", None)
            if router_session is not None
            else None
        )
        prev_on_resume = (
            getattr(router_session, "_wait_end_cb", None)
            if router_session is not None
            else None
        )

        if use_cloud_vision and router_session is not None:
            def _on_wait(_delay: float, message: str) -> None:
                eta_tracker.pause()
                if progress_callback is not None:
                    progress_callback(
                        eta_tracker.completed_items,
                        len(scenes),
                        eta_tracker.eta_seconds(),
                        message,
                    )

            def _on_resume() -> None:
                eta_tracker.resume()

            router_session.set_wait_callbacks(_on_wait, _on_resume)

        try:
            scored_pools: dict[str, list[MediaClip]] = {}

            if use_cloud_vision and router_session is not None:
                pending_chunks: deque[list[PacedScene]] = deque(
                    scenes[i : i + self._vision_batch_scenes]
                    for i in range(0, len(scenes), self._vision_batch_scenes)
                )

                while pending_chunks:
                    chunk = pending_chunks.popleft()
                    if not router_session.has_usable_vision_slots():
                        effective_mode = "lite"
                        warnings.append(
                            "All AI vision slots failed or cooled down; degraded remaining scenes to lite mode."
                        )
                        remaining = [chunk, *pending_chunks]
                        for rem_chunk in remaining:
                            for sc in rem_chunk:
                                scored_pools[sc.id] = _finalize_scene_scores(
                                    lite_scored_by_scene[sc.id],
                                    {},
                                    effective_mode="lite",
                                    active_scorer=None,
                                    http_client=self._http_client,
                                    scene=sc,
                                    plan=visual_plans[sc.id],
                                    story_theme=story_theme,
                                    warnings=warnings,
                                )
                            eta_sec = eta_tracker.record_completion(len(rem_chunk))
                            if progress_callback is not None:
                                progress_callback(
                                    eta_tracker.completed_items,
                                    len(scenes),
                                    eta_sec,
                                    f"Scored {eta_tracker.completed_items}/{len(scenes)} scenes",
                                )
                        break

                    candidates_per_scene = 5 if len(chunk) == 1 else 3
                    load_tasks: list[tuple[PacedScene, MediaClip, str]] = []
                    for sc in chunk:
                        for clip, _lscore in lite_scored_by_scene[sc.id][:candidates_per_scene]:
                            thumb_url = (
                                clip.thumbnail_url
                                or clip.preview_url
                                or clip.image_url
                                or ""
                            )
                            if thumb_url:
                                load_tasks.append((sc, clip, thumb_url))

                    loaded_bytes_list = await asyncio.gather(
                        *(_load_image_bytes(url, self._http_client) for _sc, _clip, url in load_tasks)
                    )

                    images: list[VisionImageInput] = []
                    index_to_target: dict[int, tuple[str, str]] = {}
                    scene_descriptions: dict[str, list[str]] = {sc.id: [] for sc in chunk}

                    for (sc, clip, thumb_url), raw_bytes in zip(load_tasks, loaded_bytes_list):
                        if not raw_bytes:
                            continue
                        detected_mime = _detect_image_mime(raw_bytes, thumb_url)
                        compressed_bytes, compressed_mime = _compress_vision_thumbnail(
                            raw_bytes,
                            detected_mime,
                            max_width=320,
                            quality=78,
                        )
                        img_idx = len(images) + 1
                        images.append(
                            VisionImageInput(
                                data=compressed_bytes,
                                mime_type=compressed_mime,
                            )
                        )
                        index_to_target[img_idx] = (sc.id, clip.id)
                        scene_descriptions[sc.id].append(
                            f"Candidate {img_idx}: title={clip.title!r}, provider={clip.provider}, media_type={clip.media_type}"
                        )

                    if images:
                        allow_artwork_any = any(allow_artwork_by_scene[sc.id] for sc in chunk)
                        artwork_clause = (
                            ""
                            if allow_artwork_any
                            else (
                                "paintings, vintage engravings, etchings, lithographs, woodcuts, oil/watercolor artworks, "
                                "drawings, sketches, statues, sculptures, or historical museum prints, "
                            )
                        )
                        scene_blocks: list[str] = []
                        for sc in chunk:
                            descs = scene_descriptions[sc.id]
                            if not descs:
                                continue
                            plan = visual_plans[sc.id]
                            scene_blocks.append(
                                f"Scene {sc.id} (preferred={plan.preferred_media_type}, allow_artwork={allow_artwork_by_scene[sc.id]}):\n"
                                f"  Spoken line: {sc.spoken_line}\n"
                                f"  Target visual query: {plan.entity_focus or plan.visual_query}\n"
                                + "\n".join(f"  {d}" for d in descs)
                            )

                        vision_prompt = (
                            f"Evaluate how well each attached candidate thumbnail visually fits its scene.\n"
                            f"Global Story theme: {story_theme or 'general documentary'}\n\n"
                            + "\n\n".join(scene_blocks)
                            + "\n\nHard-reject and mark is_relevant=false (visual_score <= 0.15) if any thumbnail shows: "
                            + artwork_clause
                            + "AI-generated artifacts/CGI illustrations, obvious stock watermarks, blurry footage, "
                            "toys/LEGOs/cartoons, indoor conference rooms/podium speeches/award ceremony crowds when outdoors/space/science/action is needed, "
                            "ocean waves/beaches/water currents on electricity or alternating-current scenes (homonym trap for 'current'), "
                            "abstract paint, acrylic, ink, oil/soap bubbles, glitter, or confetti clips masquerading as space/cosmos planets, "
                            "web checkout, PayPal/credit-card payment forms, security-code inputs, or login screens unless the script explicitly discusses online payments, "
                            "completely off-theme nature/flower closeups (such as macro flowers, petals, or blossoms matched via generic tags like 'camera' or 'sunlight') whenever they clash with story_theme, "
                            "or off-theme literal homographs (e.g. a panda bear for 'giant planets', or a human back for 'back in time').\n"
                            "Return JSON covering EVERY Candidate index above: "
                            "{\"candidates\": [{\"index\": 1, \"visual_score\": 0.0-1.0, \"is_relevant\": true/false, \"reject_reason\": null or string}]}"
                        )
                        try:
                            parsed, _sid, _prov, _mod = await router_session.generate_vision_json(
                                prompt=vision_prompt,
                                images=images,
                                response_model=_VisionBatchResponse,
                                system_instruction=(
                                    "You are a strict B-roll quality editor. Respond only with valid JSON matching _VisionBatchResponse."
                                ),
                            )
                            for res in parsed.candidates:
                                target = index_to_target.get(res.index)
                                if target is not None:
                                    t_scene_id, t_clip_id = target
                                    vision_results_by_scene[t_scene_id][t_clip_id] = res
                        except PayloadTooLargeError:
                            if len(chunk) > 1:
                                mid = max(1, len(chunk) // 2)
                                pending_chunks.appendleft(chunk[mid:])
                                pending_chunks.appendleft(chunk[:mid])
                                continue
                            warnings.append(
                                f"Vision verification fell back to lite scoring for {chunk[0].id} (payload too large)."
                            )
                        except Exception as exc:
                            scene_list_label = chunk[0].id if len(chunk) == 1 else f"{chunk[0].id}..{chunk[-1].id}"
                            warnings.append(
                                f"Vision verification fell back to lite scoring for {scene_list_label} ({exc})."
                            )
                            if not router_session.has_usable_vision_slots():
                                effective_mode = "lite"

                    for sc in chunk:
                        scored_pools[sc.id] = _finalize_scene_scores(
                            lite_scored_by_scene[sc.id],
                            vision_results_by_scene[sc.id],
                            effective_mode=effective_mode,
                            active_scorer=None,
                            http_client=self._http_client,
                            scene=sc,
                            plan=visual_plans[sc.id],
                            story_theme=story_theme,
                            warnings=warnings,
                        )
                    eta_sec = eta_tracker.record_completion(len(chunk))
                    if progress_callback is not None:
                        progress_callback(
                            eta_tracker.completed_items,
                            len(scenes),
                            eta_sec,
                            f"Visually verified {eta_tracker.completed_items}/{len(scenes)} scenes",
                        )
            else:
                for sc in scenes:
                    scored_pools[sc.id] = await _finalize_scene_scores_async(
                        lite_scored_by_scene[sc.id],
                        {},
                        effective_mode=effective_mode,
                        active_scorer=active_scorer,
                        http_client=self._http_client,
                        scene=sc,
                        plan=visual_plans[sc.id],
                        story_theme=story_theme,
                        warnings=warnings,
                    )
                    eta_sec = eta_tracker.record_completion(1)
                    if progress_callback is not None:
                        progress_callback(
                            eta_tracker.completed_items,
                            len(scenes),
                            eta_sec,
                            f"Scored {eta_tracker.completed_items}/{len(scenes)} scenes",
                        )

            if router_session is not None:
                warnings.extend(router_session.warnings)

            return VisualJudgingResult(
                pools_by_scene_id=scored_pools,
                effective_mode=effective_mode,
                warnings=list(dict.fromkeys(warnings)),
            )
        finally:
            if use_cloud_vision and router_session is not None:
                router_session.set_wait_callbacks(prev_on_wait, prev_on_resume)


def _finalize_scene_scores(
    lite_scored: list[tuple[MediaClip, float]],
    vision_results: dict[str, _VisionBatchCandidateResult],
    *,
    effective_mode: VisualScoringMode,
    active_scorer: Optional[VlmScorer],
    http_client: Optional[httpx.AsyncClient],
    scene: PacedScene,
    plan: SceneVisualPlan,
    story_theme: Optional[str],
    warnings: list[str],
) -> list[MediaClip]:
    _ = active_scorer, http_client, scene, plan, story_theme, warnings, effective_mode
    scored_list: list[MediaClip] = []
    for clip, lite_score in lite_scored:
        visual_score: Optional[float] = None
        final_score = lite_score
        if clip.id in vision_results:
            vres = vision_results[clip.id]
            visual_score = round(min(1.0, max(0.0, float(vres.visual_score))), 4)
            if not vres.is_relevant:
                final_score = round(min(0.25, visual_score), 4)
            else:
                final_score = round(
                    min(1.0, max(0.0, 0.72 * visual_score + 0.28 * lite_score)),
                    4,
                )
        scored_list.append(
            clip.model_copy(
                update={
                    "match_score": final_score,
                    "visual_score": visual_score,
                }
            )
        )
    return sorted(scored_list, key=lambda c: (c.match_score, c.id), reverse=True)


async def _finalize_scene_scores_async(
    lite_scored: list[tuple[MediaClip, float]],
    vision_results: dict[str, _VisionBatchCandidateResult],
    *,
    effective_mode: VisualScoringMode,
    active_scorer: Optional[VlmScorer],
    http_client: Optional[httpx.AsyncClient],
    scene: PacedScene,
    plan: SceneVisualPlan,
    story_theme: Optional[str],
    warnings: list[str],
) -> list[MediaClip]:
    if effective_mode != "full" or active_scorer is None:
        return _finalize_scene_scores(
            lite_scored,
            vision_results,
            effective_mode=effective_mode,
            active_scorer=active_scorer,
            http_client=http_client,
            scene=scene,
            plan=plan,
            story_theme=story_theme,
            warnings=warnings,
        )

    scored_list: list[MediaClip] = []
    prompt_text = (
        f"{plan.entity_focus or plan.visual_query}. {story_theme or ''}. {scene.spoken_line}".strip()
    )
    for clip, lite_score in lite_scored:
        visual_score: Optional[float] = None
        final_score = lite_score
        thumb_url = clip.thumbnail_url or clip.preview_url or clip.image_url or ""
        image_bytes = await _load_image_bytes(thumb_url, http_client)
        if image_bytes:
            try:
                raw_vlm = await asyncio.to_thread(
                    active_scorer.score,
                    image_bytes,
                    prompt_text,
                )
                visual_score = round(min(1.0, max(0.0, float(raw_vlm))), 4)
                final_score = round(
                    min(1.0, max(0.0, 0.55 * visual_score + 0.45 * lite_score)),
                    4,
                )
            except Exception as exc:
                warnings.append(
                    f"VLM frame scoring failed for {clip.id}: {exc}; used lite score."
                )
        scored_list.append(
            clip.model_copy(
                update={
                    "match_score": final_score,
                    "visual_score": visual_score,
                }
            )
        )
    return sorted(scored_list, key=lambda c: (c.match_score, c.id), reverse=True)

