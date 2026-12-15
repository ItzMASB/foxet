"""Local visual judging (full VLM vs lite metadata/semantic scoring) with graceful degradation."""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol
from urllib.parse import unquote, urlparse

import httpx

from app.models.timeline import MediaClip, VideoFormat, VisualScoringMode
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan

TARGET_ASPECT_RATIOS: dict[VideoFormat, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
    "1:1": 1.0,
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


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
                "Full visual scoring dependencies (open-clip-torch, torch, pillow) are not installed."
            ) from exc

        _ = Image  # verified import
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
        from PIL import Image  # type: ignore[import-not-found]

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

        # Map cosine similarity [-1..1] cleanly into [0..1] emphasizing realistic CLIP range [0.15..0.40].
        normalized = (cosine - 0.10) / 0.30
        return round(min(1.0, max(0.0, normalized)), 4)


@dataclass(frozen=True)
class VisualJudgingResult:
    """Scored candidate pools plus resolved effective visual scoring mode and warnings."""

    pools_by_scene_id: dict[str, list[MediaClip]]
    effective_mode: VisualScoringMode
    warnings: list[str]


def _tokens(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def compute_lite_match_score(
    clip: MediaClip,
    *,
    scene_duration: float,
    spoken_line: str,
    plan: SceneVisualPlan,
    video_format: VideoFormat,
) -> float:
    """Compute deterministic metadata + semantic match score in [0.0, 1.0]."""
    target_ar = TARGET_ASPECT_RATIOS[video_format]
    clip_ar = clip.width / max(1, clip.height)
    aspect_diff = abs(clip_ar - target_ar) / max(target_ar, 1.0)
    aspect_score = max(0.0, 1.0 - min(aspect_diff, 1.0))

    min_dim = min(clip.width, clip.height)
    resolution_score = min(1.0, max(0.2, min_dim / 720.0))

    if clip.media_type == "image" or clip.duration_sec is None:
        duration_score = 0.95
    elif clip.duration_sec >= scene_duration:
        duration_score = 0.95 if clip.duration_sec > 60.0 else 1.0
    else:
        duration_score = max(0.2, clip.duration_sec / max(scene_duration, 0.1))

    query_tokens = _tokens(
        " ".join(
            [
                plan.visual_query,
                *plan.visual_keywords,
                plan.entity_focus or "",
                spoken_line,
            ]
        )
    )
    clip_tokens = _tokens(clip.title or "")

    if query_tokens and clip_tokens:
        query_set = set(query_tokens)
        clip_set = set(clip_tokens)
        unigram_overlap = len(query_set & clip_set) / len(query_set)
        q_bi = _bigrams(query_tokens)
        c_bi = _bigrams(clip_tokens)
        bigram_overlap = (len(q_bi & c_bi) / len(q_bi)) if q_bi else 0.0
        relevance_score = 0.50 + 0.50 * min(1.0, 0.75 * unigram_overlap + 0.25 * bigram_overlap)
    else:
        relevance_score = 0.62

    base = (
        0.30 * aspect_score
        + 0.18 * resolution_score
        + 0.18 * duration_score
        + 0.34 * relevance_score
    )

    if plan.prefers_real_photo and clip.media_type == "image":
        base += 0.12
    elif plan.prefers_real_photo and clip.media_type == "video":
        base -= 0.08

    return round(min(1.0, max(0.0, base)), 4)


async def _load_image_bytes(
    url: str,
    http_client: Optional[httpx.AsyncClient],
) -> Optional[bytes]:
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path))
        if path.exists():
            return path.read_bytes()
        return None
    if parsed.scheme not in {"http", "https"}:
        return None

    try:
        if http_client is not None:
            resp = await http_client.get(url)
            resp.raise_for_status()
            return resp.content
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
    except Exception:
        return None


class VisualJudge:
    """Scores candidate thumbnails/images against scene queries in 'full' or 'lite' mode."""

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
    ) -> VisualJudgingResult:
        """Score every candidate clip; degrades gracefully from full to lite if weights unavailable."""
        warnings: list[str] = []
        effective_mode: VisualScoringMode = mode
        active_scorer: Optional[VlmScorer] = None

        if mode == "full":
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
            scored_list: list[MediaClip] = []

            for clip in candidates:
                lite_score = compute_lite_match_score(
                    clip,
                    scene_duration=scene.duration_sec,
                    spoken_line=scene.spoken_line,
                    plan=plan,
                    video_format=video_format,
                )

                visual_score: Optional[float] = None
                final_score = lite_score

                if effective_mode == "full" and active_scorer is not None:
                    thumb_url = (
                        clip.thumbnail_url
                        or clip.preview_url
                        or clip.image_url
                        or ""
                    )
                    image_bytes = await _load_image_bytes(thumb_url, self._http_client)
                    if image_bytes:
                        prompt_text = (
                            f"{plan.entity_focus or plan.visual_query}. {scene.spoken_line}".strip()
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

                scored_pools[scene.id] = scored_list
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

        return VisualJudgingResult(
            pools_by_scene_id=scored_pools,
            effective_mode=effective_mode,
            warnings=list(dict.fromkeys(warnings)),
        )
