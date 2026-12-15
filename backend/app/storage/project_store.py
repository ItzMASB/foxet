"""Atomic local persistence for job status, audio uploads, transcripts, and timeline.json."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

from app.config import AppConfig
from app.models.exports import ExportState, ExportStatus
from app.models.jobs import JobStatus
from app.models.projects import ProjectSummary
from app.models.timeline import Timeline


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class ProjectStore:
    """Thread-safe local filesystem store for jobs, projects, and exports."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()

    def job_path(self, job_id: str) -> Path:
        return self._config.jobs_dir / f"{job_id}.json"

    def project_dir(self, project_id: str) -> Path:
        return self._config.projects_dir / project_id

    def timeline_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "timeline.json"

    def transcript_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "transcript.json"

    def export_dir(self, export_id: str) -> Path:
        return self._config.exports_dir / export_id

    def export_output_dir(self, export_id: str) -> Path:
        return self.export_dir(export_id) / "output"

    def export_status_path(self, export_id: str) -> Path:
        return self.export_dir(export_id) / "export_status.json"

    def save_audio(self, project_id: str, extension: str, data: bytes) -> Path:
        """Persist uploaded voiceover audio into projects/<project_id>/source.<ext>."""
        clean_ext = extension if extension.startswith(".") else f".{extension}"
        audio_path = self.project_dir(project_id) / f"source{clean_ext.lower()}"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".source.",
            suffix=".tmp",
            dir=str(audio_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, audio_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return audio_path

    def save_job(self, job: JobStatus) -> JobStatus:
        with self._lock:
            _atomic_write_text(
                self.job_path(job.job_id),
                json.dumps(job.model_dump(mode="json"), indent=2) + "\n",
            )
            return job

    def load_job(self, job_id: str) -> Optional[JobStatus]:
        path = self.job_path(job_id)
        with self._lock:
            if not path.exists():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            return JobStatus.model_validate(raw)

    def save_transcript(self, project_id: str, payload: dict) -> Path:
        path = self.transcript_path(project_id)
        with self._lock:
            _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")
        return path

    def save_timeline(self, project_id: str, timeline: Timeline) -> Path:
        path = self.timeline_path(project_id)
        with self._lock:
            _atomic_write_text(
                path,
                json.dumps(timeline.model_dump(mode="json"), indent=2) + "\n",
            )
        return path

    def load_timeline(self, project_id: str) -> Optional[Timeline]:
        path = self.timeline_path(project_id)
        with self._lock:
            if not path.exists():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            return Timeline.model_validate(raw)

    def save_export_status(self, export_status: ExportStatus) -> ExportStatus:
        path = self.export_status_path(export_status.export_id)
        with self._lock:
            _atomic_write_text(
                path,
                json.dumps(export_status.model_dump(mode="json"), indent=2) + "\n",
            )
            return export_status

    def load_export_status(self, export_id: str) -> Optional[ExportStatus]:
        path = self.export_status_path(export_id)
        with self._lock:
            if not path.exists():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            return ExportStatus.model_validate(raw)

    def list_jobs(self, limit: int = 10) -> list[JobStatus]:
        """List persisted jobs sorted newest updated_at first."""
        with self._lock:
            if not self._config.jobs_dir.exists():
                return []
            jobs: list[JobStatus] = []
            for path in self._config.jobs_dir.glob("*.json"):
                if not path.is_file():
                    continue
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    jobs.append(JobStatus.model_validate(raw))
                except Exception:
                    continue
            jobs.sort(key=lambda j: j.updated_at, reverse=True)
            return jobs[: max(0, limit)]

    def list_exports(self, limit: int = 20) -> list[ExportStatus]:
        """List persisted exports sorted newest created_at first."""
        with self._lock:
            return self._list_exports_unlocked(limit=limit)

    def _list_exports_unlocked(self, limit: Optional[int] = None) -> list[ExportStatus]:
        if not self._config.exports_dir.exists():
            return []
        exports: list[ExportStatus] = []
        for entry in self._config.exports_dir.iterdir():
            if not entry.is_dir():
                continue
            status_path = entry / "export_status.json"
            if not status_path.is_file():
                continue
            try:
                raw = json.loads(status_path.read_text(encoding="utf-8"))
                exports.append(ExportStatus.model_validate(raw))
            except Exception:
                continue
        exports.sort(key=lambda e: e.created_at, reverse=True)
        return exports if limit is None else exports[: max(0, limit)]

    def list_projects(self) -> list[ProjectSummary]:
        """Scan local timelines and export statuses, sorted newest created_at first."""
        with self._lock:
            if not self._config.projects_dir.exists():
                return []

            latest_export_by_project: dict[str, tuple[str, ExportState]] = {}
            for exp in self._list_exports_unlocked(limit=None):
                if exp.project_id not in latest_export_by_project:
                    latest_export_by_project[exp.project_id] = (
                        exp.export_id,
                        exp.status,
                    )

            summaries: list[ProjectSummary] = []
            for proj_dir in self._config.projects_dir.iterdir():
                if not proj_dir.is_dir():
                    continue
                tl_path = proj_dir / "timeline.json"
                if not tl_path.is_file():
                    continue
                try:
                    raw = json.loads(tl_path.read_text(encoding="utf-8"))
                    timeline = Timeline.model_validate(raw)
                except Exception:
                    continue

                latest_exp = latest_export_by_project.get(timeline.project.id)
                real_photo_count = sum(
                    1
                    for scene in timeline.scenes
                    if scene.selected_clip is not None
                    and scene.selected_clip.media_type == "image"
                )
                needs_review_count = sum(
                    1 for scene in timeline.scenes if scene.needs_review
                )
                summaries.append(
                    ProjectSummary(
                        id=timeline.project.id,
                        name=timeline.project.name,
                        created_at=timeline.project.created_at,
                        updated_at=timeline.project.updated_at,
                        duration_sec=timeline.project.audio.duration_sec,
                        scene_count=len(timeline.scenes),
                        real_photo_count=real_photo_count,
                        needs_review_count=needs_review_count,
                        format=timeline.settings.format,
                        latest_export_id=latest_exp[0] if latest_exp else None,
                        latest_export_status=latest_exp[1] if latest_exp else None,
                    )
                )

            summaries.sort(key=lambda item: item.created_at, reverse=True)
            return summaries
