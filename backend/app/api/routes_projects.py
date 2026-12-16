"""Project listing, timeline retrieval/editing, rename, permanent deletion, and schema endpoints."""

from __future__ import annotations

import json
import mimetypes
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from app.models.projects import (
    ProjectDeleteResponse,
    ProjectListResponse,
    ProjectRenameRequest,
    ProjectSummary,
    RerollWeakResponse,
    SceneBlueprintExportResponse,
    SceneBlueprintImportRequest,
    SceneBlueprintImportResponse,
    SceneBlueprintScene,
    SceneCustomSearchRequest,
    SceneCustomSearchResponse,
    SceneUploadClipResponse,
)
from app.models.timeline import (
    MediaClip,
    SourceAttribution,
    Timeline,
    export_timeline_json_schema,
)
from app.services.ffmpeg_probe import (
    build_subprocess_kwargs,
    resolve_ffmpeg_binaries,
)
from app.services.pacing import PacedScene
from app.services.story import SceneVisualPlan
from app.storage.project_store import ensure_within_data_dir, validate_project_id

router = APIRouter(tags=["projects"])


def _require_valid_project_id(project_id: str) -> str:
    try:
        return validate_project_id(project_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/api/projects", response_model=ProjectListResponse)
def list_projects(request: Request) -> ProjectListResponse:
    """Return summaries (including disk_size_bytes and export_count) sorted newest-first."""
    projects = request.app.state.project_store.list_projects()
    return ProjectListResponse(projects=projects)


@router.get("/api/projects/{project_id}/timeline", response_model=Timeline)
def get_project_timeline(project_id: str, request: Request) -> Timeline:
    """Return the assembled timeline.json contract for a completed project."""
    safe_id = _require_valid_project_id(project_id)
    timeline = request.app.state.job_manager.get_timeline(safe_id)
    if timeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{safe_id}' not found.",
        )
    return timeline


@router.put("/api/projects/{project_id}/timeline", response_model=Timeline)
def update_project_timeline(
    project_id: str,
    payload: Timeline,
    request: Request,
) -> Timeline:
    """Validate and atomically save user edits to timeline.json."""
    safe_id = _require_valid_project_id(project_id)
    store = request.app.state.project_store
    existing = store.load_timeline(safe_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Timeline for project '{safe_id}' not found.",
        )

    if payload.project.id != safe_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Payload project.id '{payload.project.id}' does not match "
                f"route project_id '{safe_id}'."
            ),
        )

    updated_project = payload.project.model_copy(
        update={
            "created_at": existing.project.created_at,
            "updated_at": datetime.now(timezone.utc),
        }
    )
    updated_timeline = Timeline.model_validate(
        payload.model_copy(update={"project": updated_project}).model_dump(mode="python")
    )
    store.save_timeline(safe_id, updated_timeline)
    media_library = getattr(request.app.state, "media_library", None)
    if media_library is not None:
        try:
            media_library.sync_project_timeline(updated_timeline)
        except Exception:
            pass
    return updated_timeline


@router.patch("/api/projects/{project_id}", response_model=ProjectSummary)
def rename_project(
    project_id: str,
    payload: ProjectRenameRequest,
    request: Request,
) -> ProjectSummary:
    """Atomically rename timeline.project.name and updated_at, returning updated ProjectSummary."""
    safe_id = _require_valid_project_id(project_id)
    try:
        updated = request.app.state.project_store.rename_project(safe_id, payload.name)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{safe_id}' not found.",
        )
    return updated


@router.delete("/api/projects/{project_id}", response_model=ProjectDeleteResponse)
def delete_project(project_id: str, request: Request) -> ProjectDeleteResponse:
    """Permanently delete a project, its audio, linked jobs, exports, and ZIP archives from disk."""
    safe_id = _require_valid_project_id(project_id)

    job_manager = request.app.state.job_manager
    export_manager = request.app.state.export_manager
    if job_manager.has_active_job_for_project(safe_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete project '{safe_id}' while a generation job is active.",
        )
    if export_manager.has_active_export_for_project(safe_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete project '{safe_id}' while an export is active.",
        )

    try:
        result = request.app.state.project_store.delete_project(safe_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{safe_id}' not found.",
        )

    freed_bytes, deleted_export_count = result
    job_manager.evict_project(safe_id)
    export_manager.evict_project(safe_id)
    media_library = getattr(request.app.state, "media_library", None)
    if media_library is not None:
        try:
            media_library.prune_missing()
        except Exception:
            pass

    return ProjectDeleteResponse(
        deleted=True,
        project_id=safe_id,
        freed_bytes=freed_bytes,
        deleted_export_count=deleted_export_count,
    )


@router.get("/api/schema/timeline")
def get_timeline_schema() -> dict[str, Any]:
    """Return the canonical Draft 2020-12 JSON Schema for timeline.json."""
    return export_timeline_json_schema()


_LOCAL_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm"})
_LOCAL_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_MAX_UPLOAD_CLIP_BYTES = 250 * 1024 * 1024  # 250 MB safety limit


def _probe_uploaded_video(
    file_path: Path,
    ffprobe_bin: Optional[str],
) -> tuple[int, int, float]:
    if not ffprobe_bin:
        raise HTTPException(
            status_code=400,
            detail="FFprobe is unavailable to validate uploaded video clips.",
        )

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(file_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
        **build_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Uploaded video file failed FFprobe validation: "
                f"{(proc.stderr or proc.stdout or 'unreadable stream').strip()[:200]}"
            ),
        )
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to parse FFprobe output for uploaded video.",
        ) from exc

    video_stream = next(
        (s for s in payload.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )
    if not video_stream:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video does not contain a valid video stream.",
        )

    try:
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video has invalid width or height metadata.",
        ) from exc
    if width <= 0 or height <= 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video stream must report positive width and height.",
        )

    raw_duration = video_stream.get("duration") or payload.get("format", {}).get("duration")
    try:
        duration_sec = float(raw_duration) if raw_duration is not None else 0.0
    except (TypeError, ValueError):
        duration_sec = 0.0
    if duration_sec <= 0.0:
        duration_sec = 1.0
    return width, height, round(duration_sec, 3)


def _probe_uploaded_image(file_path: Path) -> tuple[int, int]:
    try:
        with Image.open(file_path) as probe_img:
            probe_img.verify()
        with Image.open(file_path) as img:
            transposed = ImageOps.exif_transpose(img)
            w, h = transposed.size
            if w <= 0 or h <= 0:
                raise ValueError("Invalid image dimensions")
            return int(w), int(h)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded image file is invalid or corrupted: {exc}",
        ) from exc


@router.get("/api/projects/{project_id}/media/{filename}")
async def get_project_local_media(
    project_id: str,
    filename: str,
    request: Request,
):
    """Serve a user-uploaded local clip stored under projects/<project_id>/media/."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid media filename.")

    store = request.app.state.project_store
    config = request.app.state.config
    try:
        project_dir = store.project_dir(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    media_dir = (project_dir / "media").resolve()
    target = (media_dir / filename).resolve()
    ensure_within_data_dir(target, config.data_dir)
    if not target.is_relative_to(media_dir) or not target.is_file():
        raise HTTPException(status_code=404, detail="Uploaded media file not found.")

    media_type, _ = mimetypes.guess_type(target.name)
    return FileResponse(
        path=target,
        media_type=media_type or "application/octet-stream",
        filename=target.name,
    )


@router.post(
    "/api/projects/{project_id}/scenes/{scene_id}/search",
    response_model=SceneCustomSearchResponse,
)
async def search_project_scene_media(
    project_id: str,
    scene_id: str,
    payload: SceneCustomSearchRequest,
    request: Request,
) -> SceneCustomSearchResponse:
    """Run an on-demand provider search for a single scene using a custom query."""
    clean_query = " ".join((payload.query or "").strip().split())
    if not clean_query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    store = request.app.state.project_store
    settings_store = request.app.state.settings_store
    media_search = request.app.state.media_search_service
    config = request.app.state.config

    try:
        timeline = store.load_timeline(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if timeline is None:
        raise HTTPException(status_code=404, detail="Project timeline not found.")

    target_scene = next((s for s in timeline.scenes if s.id == scene_id), None)
    if target_scene is None:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found.")

    result = await media_search.search_single_scene(
        scene=target_scene,
        query=clean_query,
        settings=timeline.settings,
        stored_settings=settings_store.load(),
        story_theme=timeline.metadata.story_theme,
        cache_dir=config.pixabay_cache_dir,
    )
    return SceneCustomSearchResponse(
        project_id=project_id,
        scene_id=scene_id,
        query=clean_query,
        candidates=result.candidates,
        providers_queried=result.providers_queried,
        warnings=result.warnings,
    )


@router.post(
    "/api/projects/{project_id}/scenes/{scene_id}/upload-clip",
    response_model=SceneUploadClipResponse,
)
async def upload_scene_local_clip(
    project_id: str,
    scene_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> SceneUploadClipResponse:
    """Validate and attach a local video/image upload to a specific timeline scene."""
    store = request.app.state.project_store
    config = request.app.state.config
    try:
        timeline = store.load_timeline(project_id)
        project_dir = store.project_dir(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if timeline is None:
        raise HTTPException(status_code=404, detail="Project timeline not found.")

    target_idx = next((idx for idx, s in enumerate(timeline.scenes) if s.id == scene_id), None)
    if target_idx is None:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found.")
    target_scene = timeline.scenes[target_idx]

    raw_filename = Path(file.filename or "clip").name
    ext = Path(raw_filename).suffix.lower()
    if ext not in _LOCAL_VIDEO_EXTENSIONS and ext not in _LOCAL_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(_LOCAL_VIDEO_EXTENSIONS | _LOCAL_IMAGE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported clip file extension '{ext}'. Allowed: {allowed}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded clip file is empty.")
    if len(content) > _MAX_UPLOAD_CLIP_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded clip exceeds 250 MB limit.")

    media_dir = (project_dir / "media").resolve()
    ensure_within_data_dir(media_dir, config.data_dir)
    media_dir.mkdir(parents=True, exist_ok=True)

    final_name = f"scene_{target_scene.index + 1}_{uuid4().hex[:8]}{ext}"
    tmp_path = (media_dir / f".upload_{uuid4().hex[:8]}{ext}").resolve()
    final_path = (media_dir / final_name).resolve()
    ensure_within_data_dir(final_path, config.data_dir)

    try:
        tmp_path.write_bytes(content)
        if ext in _LOCAL_IMAGE_EXTENSIONS:
            width, height = _probe_uploaded_image(tmp_path)
            media_type = "image"
            duration_sec = None
        else:
            _, ffprobe_bin = resolve_ffmpeg_binaries()
            width, height, duration_sec = _probe_uploaded_video(tmp_path, ffprobe_bin)
            media_type = "video"
        tmp_path.replace(final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    media_url = f"/api/projects/{project_id}/media/{final_name}"
    attribution = SourceAttribution(
        provider="local",
        creator_name="Local upload",
        license="User supplied",
        source_url=media_url,
    )
    uploaded_clip = MediaClip(
        id=f"local:{final_name}",
        provider="local",
        provider_id=final_name,
        media_type=media_type,  # type: ignore[arg-type]
        title=raw_filename,
        thumbnail_url=media_url if media_type == "image" else None,
        preview_url=media_url,
        video_url=media_url if media_type == "video" else None,
        image_url=media_url if media_type == "image" else None,
        duration_sec=duration_sec,
        trim_start_sec=0.0,
        width=width,
        height=height,
        aspect_ratio=round(width / height, 4),
        match_score=1.0,
        attribution=attribution,
    )

    new_alternates = list(target_scene.alternates)
    if (
        target_scene.selected_clip is not None
        and target_scene.selected_clip.id != uploaded_clip.id
        and all(alt.id != target_scene.selected_clip.id for alt in new_alternates)
    ):
        new_alternates.insert(0, target_scene.selected_clip)
    new_alternates = [alt for alt in new_alternates if alt.id != uploaded_clip.id]

    updated_scene = target_scene.model_copy(
        update={
            "selected_clip": uploaded_clip,
            "alternates": new_alternates,
            "match_score": 1.0,
            "source_attribution": attribution,
            "needs_review": False,
            "low_confidence": False,
            "review_reason": None,
        }
    )

    updated_scenes = list(timeline.scenes)
    updated_scenes[target_idx] = updated_scene
    updated_providers = list(timeline.metadata.providers_queried)
    if "local" not in updated_providers:
        updated_providers.append("local")

    updated_timeline = Timeline.model_validate(
        timeline.model_copy(
            update={
                "project": timeline.project.model_copy(
                    update={"updated_at": datetime.now(timezone.utc)}
                ),
                "scenes": updated_scenes,
                "metadata": timeline.metadata.model_copy(
                    update={"providers_queried": updated_providers}
                ),
            }
        ).model_dump(mode="python")
    )
    store.save_timeline(project_id, updated_timeline)
    media_library = getattr(request.app.state, "media_library", None)
    if media_library is not None:
        try:
            media_library.sync_project_timeline(updated_timeline)
        except Exception:
            pass
    return SceneUploadClipResponse(
        timeline=updated_timeline,
        scene=updated_scene,
        uploaded_clip=uploaded_clip,
    )


_LIBRARY_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@router.get("/api/library/media/{entry_id}")
async def get_library_media(entry_id: str, request: Request):
    """Serve a verified reusable media file indexed in the local Foxet media library."""
    if not _LIBRARY_ENTRY_ID_RE.fullmatch(entry_id or ""):
        raise HTTPException(status_code=400, detail="Invalid media library entry ID.")

    media_library = getattr(request.app.state, "media_library", None)
    if media_library is None:
        raise HTTPException(status_code=404, detail="Media library is unavailable.")

    try:
        target = media_library.get_safe_file_path(entry_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="Library media file not found.")

    media_type, _ = mimetypes.guess_type(target.name)
    return FileResponse(
        path=target,
        media_type=media_type or "application/octet-stream",
        filename=target.name,
    )


def _timeline_scene_to_paced(scene: Any) -> PacedScene:
    return PacedScene(
        id=scene.id,
        index=scene.index,
        start_sec=scene.start_sec,
        end_sec=scene.end_sec,
        duration_sec=scene.duration_sec,
        is_hook=scene.is_hook,
        spoken_line=scene.spoken_line,
        words=list(scene.words),
    )


@router.post("/api/projects/{project_id}/reroll-weak", response_model=RerollWeakResponse)
async def reroll_weak_scenes(project_id: str, request: Request) -> RerollWeakResponse:
    """Regenerate metaphor/visual queries and re-search ONLY flagged or low-confidence scenes."""
    safe_id = _require_valid_project_id(project_id)
    if request.app.state.export_manager.has_active_export_for_project(safe_id):
        raise HTTPException(
            status_code=409,
            detail=f"Cannot re-roll scenes for project '{safe_id}' while an export is active.",
        )

    store = request.app.state.project_store
    timeline = store.load_timeline(safe_id)
    if timeline is None:
        raise HTTPException(status_code=404, detail=f"Timeline for project '{safe_id}' not found.")

    weak_scenes = [
        s
        for s in timeline.scenes
        if s.needs_review or s.low_confidence or s.selected_clip is None
    ]
    if not weak_scenes:
        return RerollWeakResponse(
            timeline=timeline,
            rerolled_scene_ids=[],
            improved_count=0,
            remaining_weak_count=0,
            warnings=[],
        )

    weak_ids = {s.id for s in weak_scenes}
    all_paced = [_timeline_scene_to_paced(s) for s in timeline.scenes]
    weak_paced = [p for p in all_paced if p.id in weak_ids]
    stored_settings = request.app.state.settings_store.load()
    story_service = request.app.state.job_manager._story_service
    media_search = request.app.state.media_search_service
    config = request.app.state.config

    reroll_story = await story_service.reroll_scene_queries(
        weak_paced,
        all_paced,
        story_theme=timeline.metadata.story_theme,
        settings=timeline.settings,
        stored_settings=stored_settings,
        existing_queries={s.id: s.visual_query for s in weak_scenes},
    )
    resolved_theme = reroll_story.story_theme or timeline.metadata.story_theme
    exclude_ids = {
        s.selected_clip.id
        for s in timeline.scenes
        if s.id not in weak_ids and s.selected_clip is not None
    }
    search_result = await media_search.search_scenes(
        weak_paced,
        reroll_story.plans_by_scene_id,
        timeline.settings,
        stored_settings,
        story_theme=resolved_theme,
        cache_dir=config.pixabay_cache_dir,
        exclude_clip_ids=exclude_ids,
    )

    updated_scenes = []
    improved_count = 0
    remaining_weak_count = 0
    for scene in timeline.scenes:
        if scene.id not in weak_ids:
            updated_scenes.append(scene)
            continue
        plan = reroll_story.plans_by_scene_id[scene.id]
        match = search_result.matches_by_scene_id[scene.id]
        selected = match.selected_clip
        old_score = float(scene.match_score or 0.0)
        new_score = float(selected.match_score) if selected is not None else 0.0
        became_clean = selected is not None and not match.needs_review and not match.low_confidence
        if became_clean or (selected is not None and new_score > old_score + 0.01):
            improved_count += 1
        if match.needs_review or match.low_confidence or selected is None:
            remaining_weak_count += 1

        updated_scenes.append(
            scene.model_copy(
                update={
                    "visual_query": plan.visual_query,
                    "metaphor_query": getattr(plan, "metaphor_query", None) or None,
                    "broad_query": getattr(plan, "broad_query", None) or plan.fallback_query or None,
                    "fallback_query": plan.fallback_query or getattr(plan, "broad_query", None) or None,
                    "visual_query_source": plan.source,
                    "visual_keywords": plan.visual_keywords,
                    "preferred_media_type": plan.preferred_media_type,
                    "prefers_real_photo": plan.prefers_real_photo,
                    "entity_focus": plan.entity_focus,
                    "selected_clip": selected,
                    "alternates": match.alternates,
                    "match_score": selected.match_score if selected else None,
                    "source_attribution": selected.attribution if selected else None,
                    "needs_review": match.needs_review,
                    "low_confidence": bool(match.low_confidence),
                    "review_reason": match.review_reason,
                }
            )
        )

    all_warnings = list(
        dict.fromkeys([*reroll_story.warnings, *search_result.warnings])
    )
    merged_providers = list(
        dict.fromkeys([*timeline.metadata.providers_queried, *search_result.providers_queried])
    )
    updated_timeline = Timeline.model_validate(
        timeline.model_copy(
            update={
                "project": timeline.project.model_copy(
                    update={"updated_at": datetime.now(timezone.utc)}
                ),
                "scenes": updated_scenes,
                "metadata": timeline.metadata.model_copy(
                    update={
                        "story_theme": resolved_theme,
                        "providers_queried": merged_providers,
                    }
                ),
            }
        ).model_dump(mode="python")
    )
    store.save_timeline(safe_id, updated_timeline)
    media_library = getattr(request.app.state, "media_library", None)
    if media_library is not None:
        try:
            media_library.sync_project_timeline(updated_timeline)
        except Exception:
            pass

    return RerollWeakResponse(
        timeline=updated_timeline,
        rerolled_scene_ids=[s.id for s in weak_scenes],
        improved_count=improved_count,
        remaining_weak_count=remaining_weak_count,
        warnings=all_warnings,
    )


@router.get("/api/projects/{project_id}/blueprint", response_model=SceneBlueprintExportResponse)
def export_scene_blueprint(project_id: str, request: Request) -> SceneBlueprintExportResponse:
    """Export paced scenes with timestamps and a copy-paste prompt for external query refinement."""
    safe_id = _require_valid_project_id(project_id)
    timeline = request.app.state.project_store.load_timeline(safe_id)
    if timeline is None:
        raise HTTPException(status_code=404, detail=f"Timeline for project '{safe_id}' not found.")

    theme_label = timeline.metadata.story_theme or timeline.project.name
    paste_prompt = (
        f"Refine the B-roll search queries below for the video '{timeline.project.name}' "
        f"(overall theme: '{theme_label}', format: {timeline.settings.format}).\n"
        "Preserve every scene_id and scene_index verbatim and return ONLY valid JSON matching:\n"
        "{\n"
        '  "story_theme": "<2-4 word domain theme>",\n'
        '  "reroll_after_import": true,\n'
        '  "scenes": [\n'
        "    {\n"
        '      "scene_id": "scene_001",\n'
        '      "scene_index": 0,\n'
        '      "preferred_media_type": "video" | "real_photo",\n'
        '      "primary_query": "<2-4 word literal subject>",\n'
        '      "metaphor_query": "<2-4 word stock-friendly visual metaphor>",\n'
        '      "broad_query": "<2-3 word high-inventory domain fallback>",\n'
        '      "entity_focus": null | "<canonical named person or landmark>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules: focus especially on scenes where needs_review=true or low_confidence=true; "
        "avoid single-word queries, homonyms like bare 'current', AI art jargon, or copyrighted slogans."
    )
    bp_scenes = [
        SceneBlueprintScene(
            scene_id=scene.id,
            scene_index=scene.index,
            start_sec=scene.start_sec,
            end_sec=scene.end_sec,
            duration_sec=scene.duration_sec,
            spoken_line=scene.spoken_line,
            preferred_media_type=scene.preferred_media_type,
            primary_query=scene.visual_query,
            metaphor_query=scene.metaphor_query,
            broad_query=scene.broad_query or scene.fallback_query,
            entity_focus=scene.entity_focus,
            needs_review=scene.needs_review,
            low_confidence=scene.low_confidence,
        )
        for scene in timeline.scenes
    ]
    return SceneBlueprintExportResponse(
        project_id=safe_id,
        project_name=timeline.project.name,
        story_theme=timeline.metadata.story_theme,
        paste_prompt=paste_prompt,
        scenes=bp_scenes,
    )


@router.post("/api/projects/{project_id}/blueprint", response_model=SceneBlueprintImportResponse)
async def import_scene_blueprint(
    project_id: str,
    payload: SceneBlueprintImportRequest,
    request: Request,
) -> SceneBlueprintImportResponse:
    """Import externally edited Scene Blueprint queries and optionally re-search updated scenes."""
    safe_id = _require_valid_project_id(project_id)
    if request.app.state.export_manager.has_active_export_for_project(safe_id):
        raise HTTPException(
            status_code=409,
            detail=f"Cannot import scene blueprint for project '{safe_id}' while an export is active.",
        )

    store = request.app.state.project_store
    timeline = store.load_timeline(safe_id)
    if timeline is None:
        raise HTTPException(status_code=404, detail=f"Timeline for project '{safe_id}' not found.")

    by_id = {scene.id: idx for idx, scene in enumerate(timeline.scenes)}
    by_index = {scene.index: idx for idx, scene in enumerate(timeline.scenes)}

    updated_scenes = list(timeline.scenes)
    updated_indices: list[int] = []
    seen_indices: set[int] = set()
    warnings: list[str] = []

    for entry in payload.scenes:
        target_idx: Optional[int] = None
        if entry.scene_id and entry.scene_id in by_id:
            target_idx = by_id[entry.scene_id]
        elif entry.scene_index is not None and entry.scene_index in by_index:
            target_idx = by_index[entry.scene_index]

        if target_idx is None:
            warnings.append(
                f"Skipped unmatched blueprint entry (scene_id={entry.scene_id!r}, scene_index={entry.scene_index!r})."
            )
            continue

        cur = updated_scenes[target_idx]
        new_primary = " ".join(
            (entry.primary_query or entry.visual_query or cur.visual_query).strip().split()
        ) or cur.visual_query
        new_metaphor = (
            " ".join(entry.metaphor_query.strip().split())
            if entry.metaphor_query is not None and entry.metaphor_query.strip()
            else cur.metaphor_query
        )
        new_broad = (
            " ".join(entry.broad_query.strip().split())
            if entry.broad_query is not None and entry.broad_query.strip()
            else (cur.broad_query or cur.fallback_query)
        )
        new_pref = entry.preferred_media_type or cur.preferred_media_type
        new_entity = (
            " ".join(entry.entity_focus.strip().split())
            if entry.entity_focus is not None and entry.entity_focus.strip()
            else (cur.entity_focus if new_pref == "real_photo" else None)
        )
        kw = [
            tok
            for tok in re.findall(r"[a-zA-Z0-9]+", f"{new_primary} {new_metaphor or ''}".lower())
            if len(tok) >= 2
        ][:5] or list(cur.visual_keywords)

        updated_scenes[target_idx] = cur.model_copy(
            update={
                "visual_query": new_primary,
                "metaphor_query": new_metaphor,
                "broad_query": new_broad,
                "fallback_query": new_broad,
                "visual_query_source": "user_edited",
                "visual_keywords": kw,
                "preferred_media_type": new_pref,
                "prefers_real_photo": new_pref == "real_photo",
                "entity_focus": new_entity,
            }
        )
        if target_idx not in seen_indices:
            updated_indices.append(target_idx)
            seen_indices.add(target_idx)

    if not updated_indices:
        raise HTTPException(
            status_code=400,
            detail="Blueprint payload matched zero scenes in this project.",
        )

    resolved_theme = (
        " ".join(payload.story_theme.strip().split())
        if payload.story_theme and payload.story_theme.strip()
        else timeline.metadata.story_theme
    )

    rerolled_scene_ids: list[str] = []
    merged_providers = list(timeline.metadata.providers_queried)

    if payload.reroll_after_import:
        stored_settings = request.app.state.settings_store.load()
        media_search = request.app.state.media_search_service
        config = request.app.state.config

        target_paced = [_timeline_scene_to_paced(updated_scenes[i]) for i in updated_indices]
        target_plans = {
            updated_scenes[i].id: SceneVisualPlan(
                scene_id=updated_scenes[i].id,
                visual_query=updated_scenes[i].visual_query,
                visual_keywords=list(updated_scenes[i].visual_keywords),
                source="user_edited",
                metaphor_query=updated_scenes[i].metaphor_query or "",
                broad_query=updated_scenes[i].broad_query or updated_scenes[i].fallback_query or "",
                fallback_query=updated_scenes[i].fallback_query or updated_scenes[i].broad_query or "",
                prefers_real_photo=updated_scenes[i].prefers_real_photo,
                entity_focus=updated_scenes[i].entity_focus,
                preferred_media_type=updated_scenes[i].preferred_media_type,
            )
            for i in updated_indices
        }
        exclude_ids = {
            s.selected_clip.id
            for idx, s in enumerate(updated_scenes)
            if idx not in seen_indices and s.selected_clip is not None
        }
        search_res = await media_search.search_scenes(
            target_paced,
            target_plans,
            timeline.settings,
            stored_settings,
            story_theme=resolved_theme,
            cache_dir=config.pixabay_cache_dir,
            exclude_clip_ids=exclude_ids,
        )
        warnings.extend(search_res.warnings)
        merged_providers = list(
            dict.fromkeys([*merged_providers, *search_res.providers_queried])
        )
        for i in updated_indices:
            sc = updated_scenes[i]
            match = search_res.matches_by_scene_id.get(sc.id)
            if match is None:
                continue
            selected = match.selected_clip
            updated_scenes[i] = sc.model_copy(
                update={
                    "selected_clip": selected,
                    "alternates": match.alternates,
                    "match_score": selected.match_score if selected else None,
                    "source_attribution": selected.attribution if selected else None,
                    "needs_review": match.needs_review,
                    "low_confidence": bool(match.low_confidence),
                    "review_reason": match.review_reason,
                }
            )
            rerolled_scene_ids.append(sc.id)

    updated_timeline = Timeline.model_validate(
        timeline.model_copy(
            update={
                "project": timeline.project.model_copy(
                    update={"updated_at": datetime.now(timezone.utc)}
                ),
                "scenes": updated_scenes,
                "metadata": timeline.metadata.model_copy(
                    update={
                        "story_theme": resolved_theme,
                        "providers_queried": merged_providers,
                    }
                ),
            }
        ).model_dump(mode="python")
    )
    store.save_timeline(safe_id, updated_timeline)
    media_library = getattr(request.app.state, "media_library", None)
    if media_library is not None:
        try:
            media_library.sync_project_timeline(updated_timeline)
        except Exception:
            pass

    return SceneBlueprintImportResponse(
        timeline=updated_timeline,
        updated_scene_ids=[updated_scenes[i].id for i in updated_indices],
        rerolled_scene_ids=rerolled_scene_ids,
        warnings=list(dict.fromkeys(warnings)),
    )

