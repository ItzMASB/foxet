"""Visual judging ('gemini_vision', 'full' OpenCLIP, and fixed 'lite' semantic/tag scoring)."""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.config import FOXET_USER_AGENT
from app.models.timeline import MediaClip, VideoFormat, VisualScoringMode
from app.services.http_client import create_ipv4_async_client, file_uri_to_path
from app.services.llm_router import LLMRouterSession, VisionImageInput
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

    # Separate strong query terms, broad spoken/keyword terms, and global story_theme terms.
    primary_query_tokens = _tokens(f"{plan.visual_query} {plan.entity_focus or ''}")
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
    expected_text_lower = f"{plan.visual_query} {story_theme or ''} {spoken_line}".lower()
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


class VisualJudge:
    """Scores candidate thumbnails/images via Gemini Vision, local OpenCLIP ('full'), or 'lite'."""

    def __init__(
        self,
        *,
        http_client: Optional[httpx.AsyncClient] = None,
        vlm_scorer: Optional[VlmScorer] = None,
    ) -> None:
        self._http_client = http_client
        self._vlm_scorer = vlm_scorer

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
    ) -> VisualJudgingResult:
        """Score every candidate clip; degrades gracefully across gemini_vision -> full -> lite."""
        warnings: list[str] = []
        effective_mode: VisualScoringMode = mode
        active_scorer: Optional[VlmScorer] = None

        if effective_mode == "gemini_vision":
            if router_session is None or not router_session.has_usable_vision_slots():
                warnings.append(
                    "AI multimodal verification unavailable (no vision-capable slot ready); falling back to local scoring."
                )
                effective_mode = "full" if self._vlm_scorer is not None else "lite"

        if effective_mode == "full":
            scorer = self._vlm_scorer or OpenClipVlmScorer()
            try:
                await asyncio.to_thread(scorer.ensure_ready)
                active_scorer = scorer
            except Exception as exc:
                effective_mode = "lite"
                warnings.append(
                    f"Full visual scoring unavailable ({exc}); degraded gracefully to lite mode."
                )

        scored_pools: dict[str, list[MediaClip]] = {}
        for scene in scenes:
            plan = visual_plans[scene.id]
            candidates = pools_by_scene_id.get(scene.id, [])
            allow_artwork = scene_requests_artwork(
                scene.spoken_line,
                story_theme,
                plan.visual_query,
            )
            lite_scored: list[tuple[MediaClip, float]] = [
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
            # Sort descending by lite score so vision verification inspects top candidates first.
            lite_scored.sort(key=lambda pair: (pair[1], pair[0].id), reverse=True)

            vision_results: dict[str, _VisionBatchCandidateResult] = {}
            if effective_mode == "gemini_vision" and router_session is not None and lite_scored:
                vision_batch = lite_scored[:5]
                images: list[VisionImageInput] = []
                batch_clips: list[MediaClip] = []
                descriptions: list[str] = []

                for idx, (clip, _lscore) in enumerate(vision_batch, start=1):
                    thumb_url = (
                        clip.thumbnail_url
                        or clip.preview_url
                        or clip.image_url
                        or ""
                    )
                    raw_bytes = await _load_image_bytes(thumb_url, self._http_client)
                    if not raw_bytes:
                        continue
                    images.append(
                        VisionImageInput(
                            data=raw_bytes,
                            mime_type=_detect_image_mime(raw_bytes, thumb_url),
                        )
                    )
                    batch_clips.append(clip)
                    descriptions.append(
                        f"Candidate {len(batch_clips)}: title={clip.title!r}, provider={clip.provider}, media_type={clip.media_type}"
                    )

                if images:
                    artwork_clause = (
                        ""
                        if allow_artwork
                        else (
                            "paintings, vintage engravings, etchings, lithographs, woodcuts, oil/watercolor artworks, "
                            "drawings, sketches, statues, sculptures, or historical museum prints, "
                        )
                    )
                    vision_prompt = (
                        "Evaluate how well each attached candidate thumbnail visually fits this video scene.\n"
                        f"Story theme: {story_theme or 'general documentary'}\n"
                        f"Preferred media type: {plan.preferred_media_type}\n"
                        f"Spoken line: {scene.spoken_line}\n"
                        f"Target visual query: {plan.entity_focus or plan.visual_query}\n\n"
                        "Candidates attached in order (1-indexed):\n"
                        + "\n".join(descriptions)
                        + "\n\nHard-reject and mark is_relevant=false (visual_score <= 0.15) if any thumbnail shows: "
                        + artwork_clause
                        + "AI-generated artifacts/CGI illustrations, obvious stock watermarks, blurry footage, "
                        "toys/LEGOs/cartoons, indoor conference rooms/podium speeches/award ceremony crowds when outdoors/space/science/action is needed, "
                        "ocean waves/beaches/water currents on electricity or alternating-current scenes (homonym trap for 'current'), "
                        "abstract paint, acrylic, ink, oil/soap bubbles, glitter, or confetti clips masquerading as space/cosmos planets, "
                        "web checkout, PayPal/credit-card payment forms, security-code inputs, or login screens unless the script explicitly discusses online payments, "
                        "completely off-theme nature/flower closeups (such as macro flowers, petals, or blossoms matched via generic tags like 'camera' or 'sunlight') whenever they clash with story_theme, "
                        "or off-theme literal homographs (e.g. a panda bear for 'giant planets', or a human back for 'back in time').\n"
                        "Return JSON: {\"candidates\": [{\"index\": 1, \"visual_score\": 0.0-1.0, \"is_relevant\": true/false, \"reject_reason\": null or string}]}"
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
                            if 1 <= res.index <= len(batch_clips):
                                vision_results[batch_clips[res.index - 1].id] = res
                    except Exception as exc:
                        warnings.append(
                            f"Vision verification fell back to lite scoring for {scene.id} ({exc})."
                        )
                        if router_session is not None and not router_session.has_usable_vision_slots():
                            effective_mode = "lite"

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
                elif effective_mode == "full" and active_scorer is not None:
                    thumb_url = (
                        clip.thumbnail_url
                        or clip.preview_url
                        or clip.image_url
                        or ""
                    )
                    image_bytes = await _load_image_bytes(thumb_url, self._http_client)
                    if image_bytes:
                        prompt_text = (
                            f"{plan.entity_focus or plan.visual_query}. {story_theme or ''}. {scene.spoken_line}".strip()
                        )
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

            scored_pools[scene.id] = sorted(
                scored_list,
                key=lambda c: (c.match_score, c.id),
                reverse=True,
            )

        if router_session is not None:
            warnings.extend(router_session.warnings)

        return VisualJudgingResult(
            pools_by_scene_id=scored_pools,
            effective_mode=effective_mode,
            warnings=list(dict.fromkeys(warnings)),
        )
