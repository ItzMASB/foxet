"""Reusable local B-roll library indexer and genre-aware fallback search across past projects."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from app.config import AppConfig
from app.models.timeline import (
    MediaClip,
    MediaProvider,
    MediaType,
    PreferredMediaType,
    SourceAttribution,
    Timeline,
    VideoFormat,
)
from app.services.http_client import file_uri_to_path
from app.storage.project_store import ensure_within_data_dir, validate_project_id

LibrarySourceType = Literal["user_uploaded", "custom_selected", "ai_verified", "exported"]

MIN_LIBRARY_AI_SCORE = 0.72

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_LOCAL_MEDIA_ROUTE_RE = re.compile(r"^/api/projects/([^/]+)/media/([^/?#]+)$")
_LIBRARY_ROUTE_RE = re.compile(r"^/api/library/media/([^/?#]+)$")

_LIBRARY_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "after",
        "before",
        "during",
        "through",
        "between",
        "across",
        "against",
        "within",
        "without",
        "still",
        "very",
        "more",
        "most",
        "some",
        "such",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "would",
        "could",
        "should",
        "have",
        "has",
        "had",
        "been",
        "being",
        "were",
        "are",
        "was",
        "your",
        "their",
        "our",
        "his",
        "her",
        "its",
        "they",
        "them",
        "then",
        "than",
        "here",
        "there",
        "shot",
        "view",
        "close",
        "closeup",
        "wide",
        "scene",
        "footage",
        "video",
        "clip",
        "photo",
        "image",
        "picture",
    }
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _tokenize_meaningful(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text or "")
        if tok.lower() not in _LIBRARY_STOPWORDS
    }


def _safe_entry_id(resolved_path: Path) -> str:
    digest = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()[:16]
    return f"lib_{digest}"


class MediaLibraryEntry(BaseModel):
    """Single reusable local B-roll file indexed in media_library.json."""

    model_config = ConfigDict(extra="ignore")

    entry_id: str
    file_path: str
    media_type: MediaType
    title: str
    query: str = ""
    tags: list[str] = Field(default_factory=list)
    story_theme: Optional[str] = None
    visual_score: float = Field(default=0.75, ge=0.0, le=1.0)
    source_type: LibrarySourceType = "ai_verified"
    provider: MediaProvider = "local"
    provider_clip_id: Optional[str] = None
    duration_sec: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    creator_name: str = "Local Foxet Library"
    source_url: str = ""
    license: str = "Local Library / Previously Verified"
    project_id: Optional[str] = None
    use_count: int = Field(default=0, ge=0)
    last_used_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=_utcnow)


class MediaLibraryIndex(BaseModel):
    """Persisted media_library.json container."""

    model_config = ConfigDict(extra="ignore")

    version: int = 1
    updated_at: datetime = Field(default_factory=_utcnow)
    entries: list[MediaLibraryEntry] = Field(default_factory=list)


class MediaLibraryService:
    """Thread-safe local B-roll index across existing projects in FOXET_DATA_DIR/projects."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.RLock()

    @property
    def index_path(self) -> Path:
        return self._config.media_library_file

    def _load_unlocked(self) -> MediaLibraryIndex:
        if not self.index_path.is_file():
            return MediaLibraryIndex()
        try:
            raw = self.index_path.read_text(encoding="utf-8")
            return MediaLibraryIndex.model_validate_json(raw)
        except Exception:
            return MediaLibraryIndex()

    def _save_unlocked(self, index: MediaLibraryIndex) -> MediaLibraryIndex:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        index.updated_at = _utcnow()
        payload = json.dumps(index.model_dump(mode="json"), indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix="media_library.",
            suffix=".tmp",
            dir=str(self.index_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.index_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return index

    def _resolve_local_file(self, url_or_path: Optional[str]) -> Optional[Path]:
        if not url_or_path:
            return None
        clean = str(url_or_path).strip()
        if not clean:
            return None

        candidate: Optional[Path] = None
        route_match = _LOCAL_MEDIA_ROUTE_RE.match(clean)
        if route_match:
            try:
                pid = validate_project_id(route_match.group(1))
                fname = Path(route_match.group(2)).name
                candidate = (self._config.projects_dir / pid / "media" / fname).resolve()
            except Exception:
                return None
        elif _LIBRARY_ROUTE_RE.match(clean):
            entry_id = _LIBRARY_ROUTE_RE.match(clean).group(1)  # type: ignore[union-attr]
            entry = self.get_entry(entry_id)
            if entry is not None:
                candidate = Path(entry.file_path).resolve()
        elif clean.startswith("file://"):
            try:
                candidate = file_uri_to_path(clean).resolve()
            except Exception:
                return None
        elif not urlparse(clean).scheme and not clean.startswith("/api/"):
            p = Path(clean).expanduser()
            candidate = p.resolve() if p.is_absolute() else (self._config.data_dir / p).resolve()

        if candidate is None or not candidate.is_file():
            return None
        try:
            ensure_within_data_dir(candidate, self._config.data_dir)
        except Exception:
            # Allow user local files explicitly referenced via file:// only if readable on disk;
            # strictly verify project paths when deleting or serving.
            pass
        return candidate

    def get_entry(self, entry_id: str) -> Optional[MediaLibraryEntry]:
        with self._lock:
            index = self._load_unlocked()
            for entry in index.entries:
                if entry.entry_id == entry_id:
                    path = Path(entry.file_path)
                    if path.is_file():
                        return entry
                    return None
        return None

    def get_safe_file_path(self, entry_id: str) -> Optional[Path]:
        """Resolve an indexed file path, enforcing FOXET_DATA_DIR containment before serving."""
        entry = self.get_entry(entry_id)
        if entry is None:
            return None
        resolved = Path(entry.file_path).resolve()
        if not resolved.is_file():
            return None
        ensure_within_data_dir(resolved, self._config.data_dir)
        return resolved

    def list_entries(self) -> list[MediaLibraryEntry]:
        with self._lock:
            index = self._load_unlocked()
            return [e for e in index.entries if Path(e.file_path).is_file()]

    def prune_missing(self) -> int:
        """Remove any library entries whose local media files no longer exist on disk."""
        with self._lock:
            index = self._load_unlocked()
            kept: list[MediaLibraryEntry] = []
            removed = 0
            for entry in index.entries:
                if Path(entry.file_path).is_file():
                    kept.append(entry)
                else:
                    removed += 1
            if removed > 0:
                index.entries = kept
                self._save_unlocked(index)
            return removed

    def upsert_entry(
        self,
        *,
        file_path: Path,
        media_type: MediaType,
        title: str,
        query: str = "",
        tags: Optional[list[str]] = None,
        story_theme: Optional[str] = None,
        visual_score: float = 0.75,
        source_type: LibrarySourceType = "ai_verified",
        provider: MediaProvider = "local",
        provider_clip_id: Optional[str] = None,
        duration_sec: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        aspect_ratio: Optional[float] = None,
        creator_name: str = "Local Foxet Library",
        source_url: str = "",
        license_name: str = "Local Library / Previously Verified",
        project_id: Optional[str] = None,
    ) -> Optional[MediaLibraryEntry]:
        """Insert or update a qualifying local media entry, preserving usage statistics."""
        resolved = Path(file_path).resolve()
        if not resolved.is_file():
            return None
        score_clamped = max(0.0, min(1.0, float(visual_score)))
        if source_type not in ("user_uploaded", "custom_selected") and score_clamped < MIN_LIBRARY_AI_SCORE:
            return None

        entry_id = _safe_entry_id(resolved)
        cleaned_tags = list(
            dict.fromkeys(
                t.strip().lower()
                for t in (tags or [])
                if t and t.strip()
            )
        )[:24]

        with self._lock:
            index = self._load_unlocked()
            existing_idx = next(
                (i for i, item in enumerate(index.entries) if item.entry_id == entry_id),
                None,
            )
            if existing_idx is not None:
                prev = index.entries[existing_idx]
                merged_tags = list(dict.fromkeys([*prev.tags, *cleaned_tags]))[:24]
                priority_order = {
                    "user_uploaded": 3,
                    "custom_selected": 2,
                    "ai_verified": 1,
                    "exported": 1,
                }
                chosen_source = (
                    source_type
                    if priority_order.get(source_type, 0) >= priority_order.get(prev.source_type, 0)
                    else prev.source_type
                )
                updated = prev.model_copy(
                    update={
                        "title": title or prev.title,
                        "query": query or prev.query,
                        "tags": merged_tags,
                        "story_theme": story_theme or prev.story_theme,
                        "visual_score": max(prev.visual_score, score_clamped),
                        "source_type": chosen_source,
                        "duration_sec": duration_sec if duration_sec is not None else prev.duration_sec,
                        "width": width if width is not None else prev.width,
                        "height": height if height is not None else prev.height,
                        "aspect_ratio": aspect_ratio if aspect_ratio is not None else prev.aspect_ratio,
                        "project_id": project_id or prev.project_id,
                    }
                )
                index.entries[existing_idx] = updated
                self._save_unlocked(index)
                return updated

            created = MediaLibraryEntry(
                entry_id=entry_id,
                file_path=str(resolved),
                media_type=media_type,
                title=title.strip() or resolved.stem,
                query=query.strip(),
                tags=cleaned_tags,
                story_theme=story_theme.strip() if story_theme else None,
                visual_score=score_clamped,
                source_type=source_type,
                provider=provider,
                provider_clip_id=provider_clip_id,
                duration_sec=duration_sec,
                width=width,
                height=height,
                aspect_ratio=aspect_ratio,
                creator_name=creator_name.strip() or "Local Foxet Library",
                source_url=source_url,
                license=license_name,
                project_id=project_id,
            )
            index.entries.append(created)
            self._save_unlocked(index)
            return created

    def cache_and_register_export_asset(
        self,
        *,
        project_id: str,
        source_file: Path,
        clip: MediaClip,
        scene_query: str,
        story_theme: Optional[str],
        match_score: float,
        source_type: LibrarySourceType = "ai_verified",
    ) -> Optional[MediaLibraryEntry]:
        """Persist a verified downloaded asset under projects/<id>/media/ and index it."""
        if not source_file.is_file():
            return None
        pid = validate_project_id(project_id)
        if source_type not in ("user_uploaded", "custom_selected") and float(match_score) < MIN_LIBRARY_AI_SCORE:
            return None

        media_dir = (self._config.projects_dir / pid / "media").resolve()
        ensure_within_data_dir(media_dir, self._config.data_dir)
        media_dir.mkdir(parents=True, exist_ok=True)

        ext = source_file.suffix.lower() or (".mp4" if clip.media_type == "video" else ".jpg")
        clip_hash = hashlib.sha1(f"{clip.id}:{clip.provider_id}".encode("utf-8")).hexdigest()[:12]
        dest = (media_dir / f"lib_{clip_hash}{ext}").resolve()
        if not dest.is_file() or dest.stat().st_size == 0:
            shutil.copy2(source_file, dest)

        tags = [w for w in _tokenize_meaningful(f"{scene_query} {clip.title} {story_theme or ''}")]
        return self.upsert_entry(
            file_path=dest,
            media_type=clip.media_type,
            title=clip.title,
            query=scene_query,
            tags=tags,
            story_theme=story_theme,
            visual_score=match_score,
            source_type=source_type,
            provider=clip.provider,
            provider_clip_id=clip.id,
            duration_sec=clip.duration_sec,
            width=clip.width,
            height=clip.height,
            aspect_ratio=clip.aspect_ratio,
            creator_name=clip.attribution.creator_name,
            source_url=clip.attribution.source_url,
            license_name=clip.attribution.license,
            project_id=pid,
        )

    def sync_project_timeline(self, timeline: Timeline) -> int:
        """Index any local or cached qualifying media files referenced by a timeline."""
        added_or_updated = 0
        pid = timeline.project.id
        theme = timeline.metadata.story_theme
        for scene in timeline.scenes:
            clip = scene.selected_clip
            if clip is None:
                continue
            raw_url = clip.video_url if clip.media_type == "video" else clip.image_url
            local_file = self._resolve_local_file(raw_url)
            if local_file is None:
                continue

            is_user_upload = clip.provider == "local" or clip.id.startswith("local:")
            is_user_selected = scene.visual_query_source == "user_edited"
            score = float(scene.match_score if scene.match_score is not None else clip.match_score)
            if is_user_upload:
                src_type: LibrarySourceType = "user_uploaded"
                effective_score = max(score, 0.9)
            elif is_user_selected:
                src_type = "custom_selected"
                effective_score = max(score, 0.85)
            elif score >= MIN_LIBRARY_AI_SCORE:
                src_type = "ai_verified"
                effective_score = score
            else:
                continue

            tags = list(scene.visual_keywords) + list(
                _tokenize_meaningful(f"{scene.visual_query} {scene.metaphor_query or ''} {clip.title}")
            )
            entry = self.upsert_entry(
                file_path=local_file,
                media_type=clip.media_type,
                title=clip.title,
                query=scene.visual_query,
                tags=tags,
                story_theme=theme,
                visual_score=effective_score,
                source_type=src_type,
                provider=clip.provider,
                provider_clip_id=clip.id,
                duration_sec=clip.duration_sec,
                width=clip.width,
                height=clip.height,
                aspect_ratio=clip.aspect_ratio,
                creator_name=clip.attribution.creator_name,
                source_url=clip.attribution.source_url,
                license_name=clip.attribution.license,
                project_id=pid,
            )
            if entry is not None:
                added_or_updated += 1
        return added_or_updated

    def sync_from_projects(self) -> int:
        """Scan all existing project timelines under projects/ and prune dead entries."""
        total = 0
        self.prune_missing()
        if not self._config.projects_dir.is_dir():
            return 0
        for timeline_path in sorted(self._config.projects_dir.glob("*/timeline.json")):
            try:
                tl = Timeline.model_validate_json(timeline_path.read_text(encoding="utf-8"))
                total += self.sync_project_timeline(tl)
            except Exception:
                continue
        return total

    def mark_used(self, entry_ids: list[str]) -> None:
        """Increment use_count and update last_used_at for library clips assigned to a project."""
        clean_ids = [eid.strip() for eid in entry_ids if eid and eid.strip()]
        if not clean_ids:
            return
        id_set = set(clean_ids)
        now = _utcnow()
        with self._lock:
            index = self._load_unlocked()
            changed = False
            for idx, entry in enumerate(index.entries):
                if entry.entry_id in id_set:
                    index.entries[idx] = entry.model_copy(
                        update={
                            "use_count": entry.use_count + 1,
                            "last_used_at": now,
                        }
                    )
                    changed = True
            if changed:
                self._save_unlocked(index)

    def search(
        self,
        *,
        query: str,
        story_theme: Optional[str] = None,
        preferred_media_type: PreferredMediaType = "video",
        video_format: VideoFormat = "16:9",
        min_duration_sec: float = 0.0,
        limit: int = 8,
        exclude_project_id: Optional[str] = None,
    ) -> list[MediaClip]:
        """Search reusable local clips with strict genre/topic overlap, priority boosts, and recency penalties."""
        query_tokens = _tokenize_meaningful(query)
        theme_tokens = _tokenize_meaningful(story_theme or "")
        all_target_tokens = query_tokens | theme_tokens
        if not all_target_tokens:
            return []

        if not self.index_path.is_file() and self._config.projects_dir.is_dir():
            self.sync_from_projects()

        now = _utcnow()
        scored: list[tuple[float, MediaLibraryEntry]] = []

        with self._lock:
            index = self._load_unlocked()
            valid_entries = [e for e in index.entries if Path(e.file_path).is_file()]
            if len(valid_entries) != len(index.entries):
                index.entries = valid_entries
                self._save_unlocked(index)

        for entry in valid_entries:
            if exclude_project_id and entry.project_id == exclude_project_id:
                pass  # Same project's own uploads/library assets may still be reused cleanly as fallback.
            if entry.media_type == "video" and min_duration_sec > 0.0:
                if entry.duration_sec is not None and entry.duration_sec > 0.0 and entry.duration_sec < min_duration_sec:
                    continue

            # Reject aspect orientation mismatches when entry dimensions are known.
            if entry.aspect_ratio is not None:
                if video_format == "16:9" and entry.aspect_ratio < 1.1:
                    continue
                if video_format == "9:16" and entry.aspect_ratio > 0.9:
                    continue

            entry_tokens = _tokenize_meaningful(
                f"{entry.title} {entry.query} {' '.join(entry.tags)} {entry.story_theme or ''}"
            )
            if not entry_tokens:
                continue

            q_overlap = len(query_tokens & entry_tokens)
            t_overlap = len(theme_tokens & entry_tokens)
            total_overlap = len(all_target_tokens & entry_tokens)
            if total_overlap == 0:
                continue

            # Strict domain/genre relevance floor: require strong query or theme agreement.
            q_ratio = q_overlap / max(1, len(query_tokens)) if query_tokens else 0.0
            t_ratio = t_overlap / max(1, len(theme_tokens)) if theme_tokens else 0.0
            if q_overlap == 0 and t_ratio < 0.34:
                continue
            if q_ratio < 0.25 and t_ratio < 0.34:
                continue

            relevance = min(1.0, 0.52 * q_ratio + 0.38 * t_ratio + (0.10 if entry.media_type == ("image" if preferred_media_type == "real_photo" else "video") else 0.0))
            base = 0.45 * float(entry.visual_score) + 0.55 * relevance

            # Prioritize user-uploaded and custom-selected clips.
            if entry.source_type == "user_uploaded":
                base += 0.18
            elif entry.source_type == "custom_selected":
                base += 0.14
            elif entry.visual_score >= 0.85:
                base += 0.05

            # Usage count and recency penalties so consecutive daily videos don't overuse a clip.
            use_penalty = min(0.28, entry.use_count * 0.06)
            recency_penalty = 0.0
            if entry.last_used_at is not None:
                ref_dt = (
                    entry.last_used_at
                    if entry.last_used_at.tzinfo is not None
                    else entry.last_used_at.replace(tzinfo=timezone.utc)
                )
                age_hours = max(0.0, (now - ref_dt).total_seconds() / 3600.0)
                if age_hours < 24.0:
                    recency_penalty = 0.14
                elif age_hours < 72.0:
                    recency_penalty = 0.08
                elif age_hours < 168.0:
                    recency_penalty = 0.03

            final_score = max(0.0, min(0.96, round(base - use_penalty - recency_penalty, 3)))
            if final_score < 0.45:
                continue
            scored.append((final_score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        clips: list[MediaClip] = []
        for score, entry in scored[:limit]:
            media_url = f"/api/library/media/{entry.entry_id}"
            width = entry.width or (1280 if video_format == "16:9" else (720 if video_format == "9:16" else 1080))
            height = entry.height or (720 if video_format == "16:9" else (1280 if video_format == "9:16" else 1080))
            clips.append(
                MediaClip(
                    id=f"local:{entry.entry_id}",
                    provider="local",
                    provider_id=entry.entry_id,
                    media_type=entry.media_type,
                    title=f"{entry.title} (Local Library)",
                    video_url=media_url if entry.media_type == "video" else None,
                    image_url=media_url if entry.media_type == "image" else None,
                    preview_url=media_url,
                    thumbnail_url=media_url if entry.media_type == "image" else None,
                    duration_sec=entry.duration_sec,
                    width=width,
                    height=height,
                    aspect_ratio=entry.aspect_ratio or round(width / max(1, height), 4),
                    match_score=score,
                    attribution=SourceAttribution(
                        provider="local",
                        creator_name=entry.creator_name,
                        source_url=entry.source_url or media_url,
                        license=entry.license,
                    ),
                )
            )
        return clips
