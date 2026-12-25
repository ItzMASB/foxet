"""Asynchronous background job orchestration for voiceover-to-B-roll generation."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from app.config import TIMELINE_SCHEMA_VERSION, AppConfig
from app.models.jobs import (
    PIPELINE_STEPS_ORDER,
    JobStatus,
    JobStepProgress,
    PipelineStepName,
)
from app.models.timeline import (
    AudioSource,
    GenerationSettings,
    ProjectInfo,
    Scene,
    Timeline,
    TimelineMetadata,
)
from app.services.keep_awake import keep_system_awake
from app.services.llm_router import LLMRouter
from app.services.media_search import MediaSearchService
from app.services.pacing import pace_words_into_scenes
from app.services.story import StoryService
from app.services.transcription import FasterWhisperTranscriber
from app.storage.project_store import ProjectStore
from app.storage.settings_store import SettingsStore

STEP_LABELS: dict[PipelineStepName, str] = {
    "transcribing": "Transcribe Voiceover (Word-Level)",
    "pacing": "Group Words into Contiguous Scenes",
    "understanding": "Generate Visual Search Queries",
    "searching": "Search Stock & Real-Photo Archives",
    "assembling": "Assemble & Validate timeline.json",
}

STEP_PROGRESS_PCT: dict[PipelineStepName, int] = {
    "transcribing": 5,
    "pacing": 32,
    "understanding": 36,
    "searching": 53,
    "assembling": 92,
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _initial_steps() -> list[JobStepProgress]:
    return [
        JobStepProgress(name=name, label=STEP_LABELS[name], status="pending")
        for name in PIPELINE_STEPS_ORDER
    ]


logger = logging.getLogger("foxet.pipeline")


class JobManager:
    """Coordinates async background generation jobs and persists real-time step progress."""

    def __init__(
        self,
        *,
        config: AppConfig,
        settings_store: SettingsStore,
        project_store: ProjectStore,
        transcriber: FasterWhisperTranscriber,
        story_service: StoryService,
        media_search_service: MediaSearchService,
        llm_router: Optional[LLMRouter] = None,
        media_library: Optional[object] = None,
    ) -> None:
        self._config = config
        self._settings_store = settings_store
        self._project_store = project_store
        self._transcriber = transcriber
        self._story_service = story_service
        self._media_search_service = media_search_service
        self._media_library = media_library
        self._llm_router = llm_router or getattr(story_service, "_llm_router", None) or LLMRouter(config)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._job_projects: dict[str, str] = {}
        self._progress_lock = threading.Lock()
        self._last_progress_save: dict[str, float] = {}

    def submit_job(
        self,
        *,
        audio_filename: str,
        audio_ext: str,
        audio_bytes: bytes,
        settings: GenerationSettings,
        project_name: Optional[str] = None,
    ) -> JobStatus:
        """Persist uploaded audio, initialize job status, and schedule async execution."""
        self._config.ensure_directories()

        job_id = f"job_{uuid4().hex[:12]}"
        project_id = f"proj_{uuid4().hex[:12]}"
        clean_name = (project_name or "").strip() or Path(audio_filename).stem or project_id

        audio_path = self._project_store.save_audio(project_id, audio_ext, audio_bytes)
        now = _utcnow()

        job = JobStatus(
            job_id=job_id,
            project_id=project_id,
            project_name=clean_name,
            status="queued",
            current_step=None,
            progress_percent=0,
            message="Job queued",
            steps=_initial_steps(),
            settings=settings,
            audio_filename=audio_filename,
            created_at=now,
            updated_at=now,
        )
        self._project_store.save_job(job)

        self._job_projects[job_id] = project_id
        task = asyncio.create_task(
            self._run_job(job_id=job_id, audio_path=audio_path, audio_ext=audio_ext),
            name=f"foxet-{job_id}",
        )
        self._tasks[job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job_id, None))
        logger.info("Submitted generation job %s for project %s (%s)", job_id, project_id, audio_filename)
        return job

    def get_job(self, job_id: str) -> Optional[JobStatus]:
        return self._project_store.load_job(job_id)

    def get_timeline(self, project_id: str) -> Optional[Timeline]:
        return self._project_store.load_timeline(project_id)

    def has_active_job_for_project(self, project_id: str) -> bool:
        """Return True if a background generation job for project_id is currently queued or running."""
        for job_id, pid in self._job_projects.items():
            if pid == project_id:
                task = self._tasks.get(job_id)
                if task is not None and not task.done():
                    return True
        for job in self._project_store.list_jobs(limit=200):
            if job.project_id == project_id and job.status in {"queued", "running"}:
                return True
        return False

    def evict_project(self, project_id: str) -> int:
        """Remove finished/non-active job references for project_id from in-memory tracking."""
        evicted = 0
        for job_id in [jid for jid, pid in list(self._job_projects.items()) if pid == project_id]:
            task = self._tasks.get(job_id)
            if task is not None and not task.done():
                continue
            self._tasks.pop(job_id, None)
            self._job_projects.pop(job_id, None)
            evicted += 1
        return evicted

    async def shutdown(self) -> None:
        """Cancel and await active background tasks on FastAPI shutdown."""
        pending = list(self._tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _start_step(self, job: JobStatus, step_name: PipelineStepName, message: str) -> None:
        now = _utcnow()
        with self._progress_lock:
            job.status = "running"
            job.current_step = step_name
            job.progress_percent = max(job.progress_percent, STEP_PROGRESS_PCT[step_name])
            job.eta_seconds = None
            job.stage_completed = None
            job.stage_total = None
            job.message = message
            job.updated_at = now
            for step in job.steps:
                if step.name == step_name:
                    step.status = "in_progress"
                    step.message = message
                    step.started_at = now
                    break
            self._project_store.save_job(job)
            self._last_progress_save[job.job_id] = time.monotonic()
        logger.info("Job %s step '%s' started: %s", job.job_id, step_name, message)

    def _update_stage_progress(
        self,
        job: JobStatus,
        *,
        pct_start: int,
        pct_end: int,
        eta_seconds: Optional[float],
        stage_completed: Optional[int],
        stage_total: Optional[int],
        message: Optional[str] = None,
        force: bool = False,
    ) -> None:
        now = _utcnow()
        now_mono = time.monotonic()
        with self._progress_lock:
            if stage_total is not None and stage_total > 0 and stage_completed is not None:
                ratio = min(1.0, max(0.0, stage_completed / stage_total))
                target_pct = int(round(pct_start + ratio * (pct_end - pct_start)))
                job.progress_percent = max(job.progress_percent, min(pct_end, target_pct))
            job.eta_seconds = eta_seconds
            job.stage_completed = stage_completed
            job.stage_total = stage_total
            if message:
                job.message = message
                for step in job.steps:
                    if step.name == job.current_step and step.status == "in_progress":
                        step.message = message
                        break
            job.updated_at = now

            is_wait_msg = bool(message and ("Waiting" in message or "Retrying" in message))
            is_stage_end = bool(
                stage_total is not None
                and stage_completed is not None
                and stage_completed >= stage_total
            )
            last_saved = self._last_progress_save.get(job.job_id, 0.0)
            if force or is_wait_msg or is_stage_end or (now_mono - last_saved) >= 0.25:
                self._project_store.save_job(job)
                self._last_progress_save[job.job_id] = now_mono

    def _complete_step(
        self,
        job: JobStatus,
        step_name: PipelineStepName,
        message: str,
        *,
        progress_percent: Optional[int] = None,
    ) -> None:
        now = _utcnow()
        with self._progress_lock:
            if progress_percent is not None:
                job.progress_percent = max(job.progress_percent, progress_percent)
            job.eta_seconds = None
            job.stage_completed = None
            job.stage_total = None
            job.updated_at = now
            for step in job.steps:
                if step.name == step_name:
                    step.status = "completed"
                    step.message = message
                    step.completed_at = now
                    break
            self._project_store.save_job(job)
            self._last_progress_save[job.job_id] = time.monotonic()
        logger.info("Job %s step '%s' completed: %s", job.job_id, step_name, message)

    def _fail_job(self, job: JobStatus, error_message: str) -> None:
        now = _utcnow()
        with self._progress_lock:
            job.status = "failed"
            job.error = error_message
            job.eta_seconds = None
            job.stage_completed = None
            job.stage_total = None
            job.message = f"Failed: {error_message}"
            job.updated_at = now
            job.completed_at = now
            for step in job.steps:
                if step.name == job.current_step and step.status == "in_progress":
                    step.status = "failed"
                    step.message = error_message
                    step.completed_at = now
                    break
            self._project_store.save_job(job)
            self._last_progress_save.pop(job.job_id, None)
        logger.error("Job %s failed at step '%s': %s", job.job_id, job.current_step, error_message)

    async def _run_job(self, *, job_id: str, audio_path: Path, audio_ext: str) -> None:
        job = self._project_store.load_job(job_id)
        if job is None:
            return

        warnings: list[str] = []
        with keep_system_awake():
            try:
                stored_settings = self._settings_store.load()
                router_session = self._llm_router.new_session(stored_settings)

                # 1. Transcription
                self._start_step(
                    job,
                    "transcribing",
                    "Transcribing voiceover locally with faster-whisper...",
                )

                def _on_transcribe_progress(
                    completed: int,
                    total: int,
                    eta_seconds: Optional[float],
                    message: Optional[str],
                ) -> None:
                    self._update_stage_progress(
                        job,
                        pct_start=5,
                        pct_end=31,
                        eta_seconds=eta_seconds,
                        stage_completed=completed,
                        stage_total=total,
                        message=message,
                    )

                transcript = await asyncio.to_thread(
                    self._transcriber.transcribe,
                    audio_path,
                    progress_callback=_on_transcribe_progress,
                )
                warnings.extend(transcript.warnings)
                job.warnings = list(dict.fromkeys(warnings))
                self._project_store.save_transcript(
                    job.project_id,
                    transcript.model_dump(mode="json"),
                )
                self._complete_step(
                    job,
                    "transcribing",
                    f"Transcribed {len(transcript.words)} words ({transcript.duration_sec:.2f}s).",
                    progress_percent=31,
                )

                # 2. Scene Pacing
                self._start_step(
                    job,
                    "pacing",
                    f"Grouping words into scenes ({job.settings.pace}, {job.settings.hook})...",
                )
                paced_scenes = pace_words_into_scenes(
                    transcript.words,
                    transcript.duration_sec,
                    job.settings,
                    pacing_sections=stored_settings.pacing_sections,
                )
                self._complete_step(
                    job,
                    "pacing",
                    f"Created {len(paced_scenes)} contiguous scenes.",
                    progress_percent=35,
                )

                # 3. Story Understanding
                self._start_step(
                    job,
                    "understanding",
                    "Generating cohesive visual queries...",
                )

                def _on_story_progress(
                    completed: int,
                    total: int,
                    eta_seconds: Optional[float],
                    message: Optional[str],
                ) -> None:
                    self._update_stage_progress(
                        job,
                        pct_start=36,
                        pct_end=52,
                        eta_seconds=eta_seconds,
                        stage_completed=completed,
                        stage_total=total,
                        message=message,
                    )

                story_result = await self._story_service.generate_visual_queries(
                    transcript.text,
                    paced_scenes,
                    job.settings,
                    stored_settings,
                    router_session=router_session,
                    progress_callback=_on_story_progress,
                )
                warnings.extend(story_result.warnings)
                job.warnings = list(dict.fromkeys(warnings))
                self._complete_step(
                    job,
                    "understanding",
                    f"Generated visual queries via {story_result.story_engine}.",
                    progress_percent=52,
                )

                # 4. Media Search
                self._start_step(
                    job,
                    "searching",
                    "Searching Coverr, Pixabay, Pexels, Unsplash, local library & photo archives...",
                )

                def _on_search_progress(
                    phase: str,
                    completed: int,
                    total: int,
                    eta_seconds: Optional[float],
                    message: Optional[str],
                ) -> None:
                    if phase == "gather":
                        pct_start, pct_end = 53, 72
                    else:
                        pct_start, pct_end = 72, 91
                    self._update_stage_progress(
                        job,
                        pct_start=pct_start,
                        pct_end=pct_end,
                        eta_seconds=eta_seconds,
                        stage_completed=completed,
                        stage_total=total,
                        message=message,
                    )

                media_result = await self._media_search_service.search_scenes(
                    paced_scenes,
                    story_result.plans_by_scene_id,
                    job.settings,
                    stored_settings,
                    story_theme=story_result.story_theme,
                    router_session=router_session,
                    progress_callback=_on_search_progress,
                )
                warnings.extend(media_result.warnings)
                job.warnings = list(dict.fromkeys(warnings))
                self._complete_step(
                    job,
                    "searching",
                    f"Matched B-roll across {len(paced_scenes)} scenes.",
                    progress_percent=91,
                )

                # 5. Assemble & Validate Timeline
                self._start_step(
                    job,
                    "assembling",
                    "Assembling and validating timeline.json...",
                )
                assembled_scenes: list[Scene] = []
                for paced in paced_scenes:
                    plan = story_result.plans_by_scene_id[paced.id]
                    match = media_result.matches_by_scene_id[paced.id]
                    selected = match.selected_clip
                    assembled_scenes.append(
                        Scene(
                            id=paced.id,
                            index=paced.index,
                            start_sec=paced.start_sec,
                            end_sec=paced.end_sec,
                            duration_sec=paced.duration_sec,
                            is_hook=paced.is_hook,
                            spoken_line=paced.spoken_line,
                            words=paced.words,
                            visual_query=plan.visual_query,
                            metaphor_query=getattr(plan, "metaphor_query", None) or None,
                            broad_query=getattr(plan, "broad_query", None) or plan.fallback_query or None,
                            fallback_query=plan.fallback_query or getattr(plan, "broad_query", None) or None,
                            visual_query_source=plan.source,
                            visual_keywords=plan.visual_keywords,
                            preferred_media_type=plan.preferred_media_type,
                            prefers_real_photo=plan.prefers_real_photo,
                            entity_focus=plan.entity_focus,
                            selected_clip=selected,
                            alternates=match.alternates,
                            match_score=selected.match_score if selected else None,
                            source_attribution=selected.attribution if selected else None,
                            needs_review=match.needs_review,
                            low_confidence=bool(getattr(match, "low_confidence", False)),
                            review_reason=match.review_reason,
                        )
                    )

                now = _utcnow()
                timeline = Timeline(
                    schema_version=TIMELINE_SCHEMA_VERSION,
                    project=ProjectInfo(
                        id=job.project_id,
                        name=job.project_name,
                        created_at=job.created_at,
                        updated_at=now,
                        audio=AudioSource(
                            filename=job.audio_filename,
                            path=f"source{audio_ext}",
                            duration_sec=transcript.duration_sec,
                            language=transcript.language,
                        ),
                        full_transcript=transcript.text,
                    ),
                    settings=job.settings,
                    scenes=assembled_scenes,
                    metadata=TimelineMetadata(
                        job_id=job.job_id,
                        whisper_model=transcript.whisper_model,
                        story_theme=story_result.story_theme,
                        story_engine=story_result.story_engine,
                        gemini_model=story_result.gemini_model,
                        visual_scoring_mode=media_result.visual_scoring_mode,
                        providers_queried=media_result.providers_queried,
                        warnings=list(dict.fromkeys(warnings)),
                    ),
                )
                self._project_store.save_timeline(job.project_id, timeline)
                if self._media_library is not None:
                    try:
                        await asyncio.to_thread(self._media_library.sync_project_timeline, timeline)
                    except Exception as lib_exc:
                        logger.debug("Media library timeline sync skipped: %s", lib_exc)
                self._complete_step(
                    job,
                    "assembling",
                    "timeline.json validated and saved.",
                    progress_percent=99,
                )

                with self._progress_lock:
                    job.status = "completed"
                    job.current_step = None
                    job.progress_percent = 100
                    job.eta_seconds = 0.0
                    job.stage_completed = None
                    job.stage_total = None
                    job.message = "Timeline ready"
                    job.warnings = list(dict.fromkeys(warnings))
                    job.timeline_ready = True
                    job.timeline_url = f"/api/projects/{job.project_id}/timeline"
                    job.updated_at = now
                    job.completed_at = now
                    self._project_store.save_job(job)
                    self._last_progress_save.pop(job.job_id, None)
            except asyncio.CancelledError:
                self._fail_job(job, "Job cancelled during shutdown.")
                raise
            except Exception as exc:
                self._fail_job(job, str(exc))
