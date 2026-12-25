"""Asynchronous export orchestrator with Coverr URL refresh, concurrency locking, CapCut subfolder layout, and explicit ZIP build."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from uuid import uuid4

import httpx

logger = logging.getLogger("foxet.export")

from app.config import AppConfig
from app.models.exports import (
    EncoderBenchmarkResult,
    ExportRequest,
    ExportStatus,
    ExportZipResponse,
    FFmpegHealthReport,
)
from app.models.timeline import MediaClip, Scene, Timeline
from app.services.eta import StageEtaTracker
from app.services.export_artifacts import (
    write_captions_srt,
    write_credits_txt,
    write_timeline_fcpxml,
)
from app.services.ffmpeg_probe import (
    EncoderSession,
    benchmark_h264_encoders,
    probe_ffmpeg_health,
    resolve_export_max_workers,
)
from app.services.keep_awake import keep_system_awake
from app.services.media_cutter import (
    ExportCancelledError,
    render_scene_clip,
    target_dimensions,
)
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore


class ExportConflictError(RuntimeError):
    """Raised when starting an export for a project that already has an active export."""


class ExportStateError(RuntimeError):
    """Raised when an operation (e.g. ZIP build) is requested in an invalid export state."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _safe_slug(name: str, *, max_len: int = 48) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    slug = cleaned.strip("_") or "foxet_export"
    return slug[:max_len].strip("_") or "foxet_export"


def _short_audio_filename(raw_name: str, *, max_len: int = 64) -> str:
    base = Path(raw_name).name or "narration.wav"
    if len(base) <= max_len:
        return base
    p = Path(base)
    ext = p.suffix[:12]
    stem_limit = max(8, max_len - len(ext))
    short_stem = p.stem[:stem_limit].rstrip(" ._-") or "narration"
    return f"{short_stem}{ext}"


class ExportManager:
    """Manages async FFmpeg exports, probe/benchmark caching, cancellation, and on-demand ZIPs."""

    def __init__(
        self,
        *,
        config: AppConfig,
        project_store: ProjectStore,
        settings_store: Optional[SettingsStore] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        probe_fn: Optional[Callable[[], FFmpegHealthReport]] = None,
        benchmark_fn: Optional[Callable[[AppConfig, FFmpegHealthReport], EncoderBenchmarkResult]] = None,
        media_library: Optional[object] = None,
        clip_timeout_sec: Optional[float] = None,
    ) -> None:
        self._config = config
        self._project_store = project_store
        self._settings_store = settings_store
        self._http_client = http_client
        self._probe_fn = probe_fn or probe_ffmpeg_health
        self._benchmark_fn = benchmark_fn or benchmark_h264_encoders
        self._media_library = media_library
        self._clip_timeout_sec = clip_timeout_sec
        self._cached_health: Optional[FFmpegHealthReport] = None
        self._active_by_project: dict[str, str] = {}
        self._export_projects: dict[str, str] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_procs: dict[str, set[asyncio.subprocess.Process]] = {}

    async def get_ffmpeg_health(self, *, recheck: bool = False) -> FFmpegHealthReport:
        """Return cached FFmpegHealthReport or run a fresh probe when requested."""
        if self._cached_health is None or recheck:
            self._cached_health = await asyncio.to_thread(self._probe_fn)
        return self._cached_health

    def get_export(self, export_id: str) -> Optional[ExportStatus]:
        return self._project_store.load_export_status(export_id)

    def has_active_export_for_project(self, project_id: str) -> bool:
        """Return True if an export for project_id is currently queued or running."""
        existing_export_id = self._active_by_project.get(project_id)
        if existing_export_id is not None:
            task = self._tasks.get(existing_export_id)
            if task is not None and not task.done():
                return True
        for exp in self._project_store.list_exports(limit=200):
            if exp.project_id == project_id and exp.status in {"queued", "running"}:
                return True
        return False

    def evict_project(self, project_id: str) -> int:
        """Remove finished export records for project_id from in-memory tracking dicts."""
        evicted = 0
        active_id = self._active_by_project.get(project_id)
        if active_id is not None:
            active_task = self._tasks.get(active_id)
            if active_task is None or active_task.done():
                self._active_by_project.pop(project_id, None)

        for exp_id in [eid for eid, pid in list(self._export_projects.items()) if pid == project_id]:
            task = self._tasks.get(exp_id)
            if task is not None and not task.done():
                continue
            self._tasks.pop(exp_id, None)
            self._cancel_events.pop(exp_id, None)
            self._active_procs.pop(exp_id, None)
            self._export_projects.pop(exp_id, None)
            evicted += 1
        return evicted

    def start_export(self, project_id: str, request: ExportRequest) -> ExportStatus:
        """Validate project timeline, guard concurrency per project_id, and start async export."""
        self._config.ensure_directories()

        timeline = self._project_store.load_timeline(project_id)
        if timeline is None:
            raise FileNotFoundError(f"Timeline for project '{project_id}' not found.")

        existing_export_id = self._active_by_project.get(project_id)
        if existing_export_id is not None:
            existing_task = self._tasks.get(existing_export_id)
            if existing_task is not None and not existing_task.done():
                raise ExportConflictError(
                    f"An export ({existing_export_id}) is already running for project '{project_id}'."
                )

        export_id = f"exp_{uuid4().hex[:12]}"
        output_dir = self._project_store.export_output_dir(export_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        now = _utcnow()

        status = ExportStatus(
            export_id=export_id,
            project_id=project_id,
            project_name=timeline.project.name,
            status="queued",
            resolution_preset=request.resolution_preset,
            fps=request.fps,
            total_clips=len(timeline.scenes),
            completed_clips=0,
            failed_clips=0,
            black_filler_count=0,
            progress_percent=0,
            eta_sec=None,
            eta_seconds=None,
            output_dir=str(output_dir),
            artifacts=[],
            zip_ready=False,
            zip_path=None,
            warnings=[],
            created_at=now,
            updated_at=now,
        )
        self._project_store.save_export_status(status)

        cancel_event = asyncio.Event()
        self._cancel_events[export_id] = cancel_event
        self._active_by_project[project_id] = export_id
        self._export_projects[export_id] = project_id

        task = asyncio.create_task(
            self._run_export(export_id=export_id, timeline=timeline),
            name=f"foxet-{export_id}",
        )
        self._tasks[export_id] = task

        def _cleanup(_done_task: asyncio.Task[None]) -> None:
            self._tasks.pop(export_id, None)
            self._cancel_events.pop(export_id, None)
            self._active_procs.pop(export_id, None)
            if self._active_by_project.get(project_id) == export_id:
                self._active_by_project.pop(project_id, None)

        task.add_done_callback(_cleanup)
        return status

    def cancel_export(self, export_id: str) -> Optional[ExportStatus]:
        """Request immediate mid-export cancellation and terminate any active FFmpeg subprocess."""
        status = self._project_store.load_export_status(export_id)
        if status is None:
            return None

        if status.status in {"completed", "failed", "cancelled"}:
            return status

        cancel_event = self._cancel_events.get(export_id)
        if cancel_event is not None:
            cancel_event.set()

        for proc in list(self._active_procs.get(export_id) or ()):
            if proc.returncode is None:
                try:
                    proc.terminate()
                except (ProcessLookupError, OSError):
                    pass

        status.status = "cancelled"
        status.error = "Export cancelled by user."
        status.updated_at = _utcnow()
        status.completed_at = status.updated_at
        self._project_store.save_export_status(status)
        return status

    def build_zip(self, export_id: str) -> ExportZipResponse:
        """Build a ZIP archive preserving clips/, audio/, and root artifacts on explicit request."""
        status = self._project_store.load_export_status(export_id)
        if status is None:
            raise FileNotFoundError(f"Export '{export_id}' not found.")
        if status.status != "completed":
            raise ExportStateError(
                f"Cannot build ZIP while export '{export_id}' has status '{status.status}'."
            )

        output_dir = Path(status.output_dir)
        if not output_dir.exists():
            raise FileNotFoundError(f"Export output directory missing: {output_dir}")

        zip_filename = f"{_safe_slug(status.project_name)}_{export_id}.zip"
        zip_path = self._project_store.export_dir(export_id) / zip_filename

        fd, tmp_name = tempfile.mkstemp(
            prefix=".export_",
            suffix=".zip.tmp",
            dir=str(zip_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for file_path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
                    archive.write(file_path, arcname=file_path.relative_to(output_dir).as_posix())
            os.replace(tmp_path, zip_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        status.zip_ready = True
        status.zip_path = str(zip_path)
        status.updated_at = _utcnow()
        self._project_store.save_export_status(status)

        return ExportZipResponse(
            export_id=export_id,
            zip_ready=True,
            zip_path=str(zip_path),
            size_bytes=zip_path.stat().st_size,
        )

    async def shutdown(self) -> None:
        """Terminate running exports cleanly during application shutdown."""
        for export_id in list(self._tasks.keys()):
            self.cancel_export(export_id)
        pending = list(self._tasks.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _run_export(self, *, export_id: str, timeline: Timeline) -> None:
        status = self._project_store.load_export_status(export_id)
        if status is None:
            return
        logger.info(
            "Starting export %s for project %s (%s @ %sfps, %d scenes)",
            export_id,
            timeline.project.id,
            status.resolution_preset,
            status.fps,
            len(timeline.scenes),
        )

        cancel_event = self._cancel_events.get(export_id)
        output_dir = self._project_store.export_output_dir(export_id)
        clips_dir = output_dir / "clips"
        audio_dir = output_dir / "audio"
        work_dir = self._project_store.export_dir(export_id) / "work"
        output_dir.mkdir(parents=True, exist_ok=True)
        clips_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        self._active_procs[export_id] = set()

        def _make_worker_registrar() -> Callable[[Optional[asyncio.subprocess.Process]], None]:
            current_proc: list[Optional[asyncio.subprocess.Process]] = [None]

            def _register(proc: Optional[asyncio.subprocess.Process]) -> None:
                proc_set = self._active_procs.setdefault(export_id, set())
                prev = current_proc[0]
                if proc is None:
                    if prev is not None:
                        proc_set.discard(prev)
                        current_proc[0] = None
                else:
                    if prev is not None:
                        proc_set.discard(prev)
                    current_proc[0] = proc
                    proc_set.add(proc)

            return _register

        def _mark_failed(message: str) -> None:
            now = _utcnow()
            status.status = "failed"
            status.error = message
            status.updated_at = now
            status.completed_at = now
            self._project_store.save_export_status(status)
            logger.error("Export %s failed: %s", export_id, message)

        def _mark_cancelled() -> None:
            now = _utcnow()
            status.status = "cancelled"
            status.error = "Export cancelled by user."
            status.updated_at = now
            status.completed_at = now
            self._project_store.save_export_status(status)
            logger.info("Export %s cancelled", export_id)

        try:
            with keep_system_awake():
                health = await self.get_ffmpeg_health(recheck=False)
                if not health.available or not health.ffmpeg_path or not health.ffprobe_path:
                    logger.error("Export %s aborted: FFmpeg unavailable (%s)", export_id, health.diagnostics)
                    _mark_failed(f"FFmpeg is unavailable: {health.diagnostics}")
                    return

                benchmark = await asyncio.to_thread(self._benchmark_fn, self._config, health)
                encoder_session = EncoderSession(
                    benchmark.ranked_encoders,
                    nvenc_minimal=(benchmark.nvenc_profile == "minimal"),
                )
                benchmark_fallback_reasons: list[str] = [
                    f"{enc_name} benchmark failed ({err_msg})"
                    for enc_name, err_msg in benchmark.encoder_errors.items()
                ]

                coverr_api_key = (
                    (self._settings_store.load().coverr_api_key or "").strip()
                    if self._settings_store is not None
                    else ""
                )

                status.status = "running"
                status.encoder_rankings = encoder_session.ranked_encoders
                status.active_encoder = encoder_session.candidates_for_clip()[0]
                status.encoder_fallback_reasons = list(benchmark_fallback_reasons)
                if health.safe_single_thread:
                    status.warnings.append(health.diagnostics)
                status.warnings.extend(benchmark_fallback_reasons)
                status.warnings = list(dict.fromkeys(status.warnings))
                status.updated_at = _utcnow()
                self._project_store.save_export_status(status)

                total_scenes = len(timeline.scenes)
                clip_filenames_by_idx: list[Optional[str]] = [None] * total_scenes
                used_clips_by_scene_id: dict[str, Optional[MediaClip]] = {}
                filler_scene_ids: set[str] = set()
                attempted_real_clips = sum(
                    1 for scene in timeline.scenes if scene.selected_clip is not None
                )
                rendered_real_clips = 0
                completed_count = 0
                cancelled_flag = False
                fatal_error: Optional[BaseException] = None
                worker_abort_event = asyncio.Event()
                next_index = 0
                eta_tracker = StageEtaTracker(
                    total_items=total_scenes,
                    alpha=0.3,
                    min_samples=3 if total_scenes >= 6 else 2,
                )
                warnings: list[str] = list(status.warnings)

                primary_encoder = encoder_session.candidates_for_clip()[0]
                max_workers = (
                    min(
                        total_scenes,
                        resolve_export_max_workers(
                            primary_encoder,
                            safe_single_thread=health.safe_single_thread,
                        ),
                    )
                    if total_scenes > 0
                    else 0
                )

                def _claim_next_scene(worker_id: int) -> Optional[tuple[int, Scene]]:
                    nonlocal next_index
                    if (
                        cancelled_flag
                        or worker_abort_event.is_set()
                        or (cancel_event is not None and cancel_event.is_set())
                    ):
                        return None
                    if worker_id > 0 and encoder_session.candidates_for_clip()[0] != "h264_nvenc":
                        # Shed extra worker cleanly BEFORE claiming any scene; worker 0 always drains the rest.
                        return None
                    if next_index >= total_scenes:
                        return None
                    claimed_idx = next_index
                    next_index += 1
                    return claimed_idx, timeline.scenes[claimed_idx]

                def _sync_fallback_reasons() -> list[str]:
                    return list(
                        dict.fromkeys(
                            [
                                *benchmark_fallback_reasons,
                                *encoder_session.snapshot_fallback_reasons(),
                            ]
                        )
                    )

                async def _clip_worker(worker_id: int) -> None:
                    nonlocal completed_count, rendered_real_clips, cancelled_flag, fatal_error
                    worker_register = _make_worker_registrar()

                    while True:
                        claimed = _claim_next_scene(worker_id)
                        if claimed is None:
                            return
                        idx, scene = claimed

                        clip_rel_path = f"clips/{idx + 1:03d}.mp4"
                        clip_out_path = clips_dir / f"{idx + 1:03d}.mp4"
                        status.current_scene_id = scene.id
                        status.active_encoder = encoder_session.candidates_for_clip()[0]
                        status.updated_at = _utcnow()
                        self._project_store.save_export_status(status)

                        try:
                            outcome = await render_scene_clip(
                                scene=scene,
                                output_path=clip_out_path,
                                work_dir=work_dir,
                                ffmpeg_bin=health.ffmpeg_path,  # type: ignore[arg-type]
                                ffprobe_bin=health.ffprobe_path,  # type: ignore[arg-type]
                                video_format=timeline.settings.format,
                                resolution_preset=status.resolution_preset,
                                fps=status.fps,
                                safe_single_thread=health.safe_single_thread,
                                encoder_session=encoder_session,
                                http_client=self._http_client,
                                cancel_event=cancel_event,
                                register_process=worker_register,
                                coverr_api_key=coverr_api_key,
                                projects_dir=self._config.projects_dir,
                                clip_timeout_sec=self._clip_timeout_sec,
                            )
                        except ExportCancelledError:
                            if fatal_error is None:
                                cancelled_flag = True
                            return
                        except Exception as exc:
                            fatal_error = exc
                            worker_abort_event.set()
                            if cancel_event is not None:
                                cancel_event.set()
                            for proc in list(self._active_procs.get(export_id) or ()):
                                if proc.returncode is None:
                                    try:
                                        proc.terminate()
                                    except (ProcessLookupError, OSError):
                                        pass
                            return

                        clip_filenames_by_idx[idx] = clip_rel_path
                        used_clips_by_scene_id[scene.id] = outcome.used_clip
                        if outcome.real_clip_rendered:
                            rendered_real_clips += 1
                            if (
                                self._media_library is not None
                                and outcome.used_clip is not None
                                and outcome.downloaded_path is not None
                            ):
                                src_type = (
                                    "user_uploaded"
                                    if outcome.used_clip.provider == "local"
                                    else (
                                        "custom_selected"
                                        if scene.visual_query_source == "user_edited"
                                        else "ai_verified"
                                    )
                                )
                                clip_score = float(
                                    scene.match_score
                                    if scene.match_score is not None
                                    else outcome.used_clip.match_score
                                )
                                try:
                                    await asyncio.to_thread(
                                        self._media_library.cache_and_register_export_asset,
                                        project_id=timeline.project.id,
                                        source_file=outcome.downloaded_path,
                                        clip=outcome.used_clip,
                                        scene_query=scene.visual_query,
                                        story_theme=timeline.metadata.story_theme,
                                        match_score=clip_score,
                                        source_type=src_type,
                                    )
                                except Exception as lib_exc:
                                    logger.debug("Media library indexing skipped for %s: %s", scene.id, lib_exc)
                        if outcome.used_black_filler:
                            filler_scene_ids.add(scene.id)
                            status.black_filler_count += 1
                            logger.warning(
                                "Export %s scene %s fell back to black filler: %s",
                                export_id,
                                scene.id,
                                "; ".join(outcome.warnings) or "no qualifying clip",
                            )
                            if scene.selected_clip is not None:
                                status.failed_clips += 1

                        warnings.extend(outcome.warnings)
                        completed_count += 1
                        eta_val = eta_tracker.record_completion(items=1)
                        enc_failures, enc_dropped = encoder_session.snapshot_state()
                        fallback_reasons = _sync_fallback_reasons()
                        status.completed_clips = completed_count
                        status.eta_sec = eta_val
                        status.eta_seconds = eta_val
                        status.progress_percent = (
                            int(round((status.completed_clips / max(1, status.total_clips)) * 90))
                            if status.total_clips > 0
                            else 90
                        )
                        status.active_encoder = outcome.encoder_used
                        status.encoder_failures = enc_failures
                        status.dropped_encoders = enc_dropped
                        status.encoder_fallback_reasons = fallback_reasons
                        status.warnings = list(dict.fromkeys([*warnings, *fallback_reasons]))
                        status.updated_at = _utcnow()
                        self._project_store.save_export_status(status)

                if max_workers > 0:
                    worker_tasks = [
                        asyncio.create_task(
                            _clip_worker(worker_id),
                            name=f"foxet-{export_id}-w{worker_id}",
                        )
                        for worker_id in range(max_workers)
                    ]
                    await asyncio.gather(*worker_tasks)

                status.encoder_failures, status.dropped_encoders = encoder_session.snapshot_state()
                status.encoder_fallback_reasons = _sync_fallback_reasons()
                status.warnings = list(dict.fromkeys([*warnings, *status.encoder_fallback_reasons]))

                if fatal_error is not None:
                    raise fatal_error

                if cancelled_flag or (cancel_event is not None and cancel_event.is_set()):
                    _mark_cancelled()
                    return

                clip_filenames = [rel for rel in clip_filenames_by_idx if rel is not None]

                # Never silently succeed if every scene with a selected clip failed and fell back to black filler.
                if attempted_real_clips > 0 and rendered_real_clips == 0:
                    _mark_failed(
                        "All selected media clips failed to download or encode; refusing to mark export as completed."
                    )
                    return

                # Copy original narration audio into audio/ subfolder with bounded filename length.
                source_audio_path = (
                    self._project_store.project_dir(timeline.project.id)
                    / timeline.project.audio.path
                )
                audio_export_name = _short_audio_filename(
                    timeline.project.audio.filename or timeline.project.audio.path
                )
                audio_rel_path = f"audio/{audio_export_name}"
                if source_audio_path.exists():
                    await asyncio.to_thread(
                        shutil.copyfile,
                        source_audio_path,
                        audio_dir / audio_export_name,
                    )
                else:
                    warnings.append(
                        f"Original narration audio missing at {source_audio_path}; omitted from export folder."
                    )

                # Generate captions.srt, timeline.fcpxml, and CREDITS.txt at export root.
                width, height = target_dimensions(
                    timeline.settings.format,
                    status.resolution_preset,
                )
                await asyncio.to_thread(write_captions_srt, timeline, output_dir / "captions.srt")
                await asyncio.to_thread(
                    write_timeline_fcpxml,
                    timeline,
                    clip_filenames,
                    audio_rel_path,
                    output_dir / "timeline.fcpxml",
                    width=width,
                    height=height,
                    fps=status.fps,
                )
                await asyncio.to_thread(
                    write_credits_txt,
                    timeline,
                    clip_filenames,
                    filler_scene_ids,
                    output_dir / "CREDITS.txt",
                    used_clips_by_scene_id=used_clips_by_scene_id,
                )

                artifacts = sorted(
                    path.relative_to(output_dir).as_posix()
                    for path in output_dir.rglob("*")
                    if path.is_file()
                )
                now = _utcnow()
                status.status = "completed"
                status.current_scene_id = None
                status.progress_percent = 100
                status.eta_sec = 0.0
                status.eta_seconds = 0.0
                status.artifacts = artifacts
                status.warnings = list(dict.fromkeys([*warnings, *status.encoder_fallback_reasons]))
                status.updated_at = now
                status.completed_at = now
                self._project_store.save_export_status(status)
                logger.info(
                    "Export %s completed (%d clips, %d black fillers, encoder=%s, failures=%s, fallbacks=%s)",
                    export_id,
                    status.completed_clips,
                    status.black_filler_count,
                    status.active_encoder,
                    status.encoder_failures,
                    status.encoder_fallback_reasons,
                )
        except ExportCancelledError:
            _mark_cancelled()
        except asyncio.CancelledError:
            _mark_cancelled()
            raise
        except Exception as exc:
            _mark_failed(str(exc))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
