"""Atomic local persistence for job status, audio uploads, transcripts, timelines, disk size, and safe deletion."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from app.config import AppConfig
from app.models.exports import ExportState, ExportStatus
from app.models.jobs import JobStatus
from app.models.projects import ProjectSummary
from app.models.timeline import Timeline

_VALID_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_project_id(project_id: str) -> str:
    """Validate project_id strictly to prevent path traversal or invalid filenames."""
    raw = (project_id or "").strip()
    if (
        not raw
        or raw in {".", ".."}
        or "/" in raw
        or "\\" in raw
        or "\x00" in raw
        or ".." in raw
        or not _VALID_PROJECT_ID_RE.fullmatch(raw)
    ):
        raise ValueError(f"Invalid project_id '{project_id}'.")
    return raw


def ensure_within_data_dir(
    target: Path,
    data_dir: Path,
    *,
    forbidden_roots: tuple[Path, ...] = (),
) -> Path:
    """Verify target stays strictly inside Foxet's configured data_dir and never deletes a root container."""
    root = Path(data_dir).expanduser().resolve()
    resolved = Path(target).expanduser().resolve()

    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(
            f"Refusing path operation outside configured data_dir ({root}): {resolved}"
        )

    for forbidden in forbidden_roots:
        if resolved == Path(forbidden).expanduser().resolve():
            raise ValueError(f"Refusing to delete protected storage root: {resolved}")

    return resolved


def _compute_path_bytes(path: Path) -> int:
    """Calculate total bytes on disk under a file or directory without following symlinks."""
    try:
        if path.is_symlink() or not path.exists():
            return 0
        if path.is_file():
            return int(path.stat().st_size)
    except OSError:
        return 0

    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            file_path = Path(dirpath) / name
            try:
                if not file_path.is_symlink():
                    total += int(file_path.stat().st_size)
            except OSError:
                continue
    return total


def _make_writable(path_str: str) -> None:
    try:
        if os.path.isdir(path_str):
            os.chmod(path_str, stat.S_IRWXU)
        else:
            os.chmod(path_str, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass


def safe_remove_path(
    target: Path,
    *,
    data_dir: Path,
    forbidden_roots: tuple[Path, ...] = (),
    max_retries: int = 5,
    retry_delay_sec: float = 0.08,
) -> int:
    """Windows-safe recursive removal clearing read-only bits and retrying transient file locks."""
    resolved = ensure_within_data_dir(
        target,
        data_dir,
        forbidden_roots=forbidden_roots,
    )
    if not target.exists() and not target.is_symlink():
        return 0

    bytes_before = _compute_path_bytes(resolved)

    if resolved.is_file() or target.is_symlink():
        last_exc: Optional[OSError] = None
        for attempt in range(max(1, max_retries)):
            try:
                _make_writable(str(resolved))
                resolved.unlink(missing_ok=True)
                return bytes_before
            except PermissionError as exc:
                last_exc = exc
            except OSError as exc:
                last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(retry_delay_sec)
        if last_exc is not None:
            raise last_exc
        return bytes_before

    def _onexc(func: Callable[[str], None], path_str: str, _exc: BaseException) -> None:
        _make_writable(path_str)
        func(path_str)

    # Clear read-only attributes upfront across directories and files for Windows reliability.
    for dirpath, dirnames, filenames in os.walk(resolved, topdown=False, followlinks=False):
        for filename in filenames:
            _make_writable(os.path.join(dirpath, filename))
        for dirname in dirnames:
            _make_writable(os.path.join(dirpath, dirname))
    _make_writable(str(resolved))

    last_dir_exc: Optional[OSError] = None
    for attempt in range(max(1, max_retries)):
        try:
            shutil.rmtree(resolved, onexc=_onexc)
            return bytes_before
        except OSError as exc:
            last_dir_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(retry_delay_sec)
    if last_dir_exc is not None:
        raise last_dir_exc
    return bytes_before


def _dedupe_top_level_paths(paths: list[Path]) -> list[Path]:
    """Keep only outermost paths so nested files inside already-selected dirs aren't double-counted."""
    resolved_pairs: list[tuple[Path, Path]] = []
    seen_resolved: set[Path] = set()
    for path in paths:
        res = path.expanduser().resolve()
        if res not in seen_resolved:
            seen_resolved.add(res)
            resolved_pairs.append((path, res))

    resolved_pairs.sort(key=lambda pair: len(pair[1].parts))
    kept: list[tuple[Path, Path]] = []
    for orig, res in resolved_pairs:
        if any(res == existing_res or res.is_relative_to(existing_res) for _, existing_res in kept):
            continue
        kept.append((orig, res))
    return [res for _, res in kept]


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

    def _protected_roots(self) -> tuple[Path, ...]:
        return (
            self._config.projects_dir,
            self._config.exports_dir,
            self._config.jobs_dir,
        )

    def job_path(self, job_id: str) -> Path:
        return self._config.jobs_dir / f"{job_id}.json"

    def project_dir(self, project_id: str) -> Path:
        safe_id = validate_project_id(project_id)
        return self._config.projects_dir / safe_id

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

    def _list_jobs_unlocked(self) -> list[tuple[Path, JobStatus]]:
        if not self._config.jobs_dir.exists():
            return []
        entries: list[tuple[Path, JobStatus]] = []
        for path in self._config.jobs_dir.glob("*.json"):
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                entries.append((path, JobStatus.model_validate(raw)))
            except Exception:
                continue
        entries.sort(key=lambda item: item[1].updated_at, reverse=True)
        return entries

    def list_jobs(self, limit: int = 10) -> list[JobStatus]:
        """List persisted jobs sorted newest updated_at first."""
        with self._lock:
            return [job for _, job in self._list_jobs_unlocked()][: max(0, limit)]

    def _list_export_entries_unlocked(
        self,
        limit: Optional[int] = None,
    ) -> list[tuple[Path, ExportStatus]]:
        if not self._config.exports_dir.exists():
            return []
        exports: list[tuple[Path, ExportStatus]] = []
        for entry in self._config.exports_dir.iterdir():
            if not entry.is_dir():
                continue
            status_path = entry / "export_status.json"
            if not status_path.is_file():
                continue
            try:
                raw = json.loads(status_path.read_text(encoding="utf-8"))
                exports.append((entry, ExportStatus.model_validate(raw)))
            except Exception:
                continue
        exports.sort(key=lambda item: item[1].created_at, reverse=True)
        return exports if limit is None else exports[: max(0, limit)]

    def _list_exports_unlocked(self, limit: Optional[int] = None) -> list[ExportStatus]:
        return [exp for _, exp in self._list_export_entries_unlocked(limit=limit)]

    def list_exports(self, limit: int = 20) -> list[ExportStatus]:
        """List persisted exports sorted newest created_at first."""
        with self._lock:
            return self._list_exports_unlocked(limit=limit)

    def reconcile_stale_jobs(
        self,
        *,
        reason: str = "Interrupted by app restart before completion",
    ) -> list[JobStatus]:
        """Mark persisted queued/running jobs from a prior process as failed on startup."""
        reconciled: list[JobStatus] = []
        with self._lock:
            for path, job in self._list_jobs_unlocked():
                if job.status not in {"queued", "running"}:
                    continue
                now = datetime.now(timezone.utc)
                job.status = "failed"
                job.error = reason
                job.message = reason
                job.eta_seconds = None
                job.updated_at = now
                job.completed_at = now
                for step in job.steps:
                    if step.status == "in_progress":
                        step.status = "failed"
                        step.message = reason
                        step.completed_at = now
                _atomic_write_text(
                    path,
                    json.dumps(job.model_dump(mode="json"), indent=2) + "\n",
                )
                reconciled.append(job)
        return reconciled

    def reconcile_stale_exports(
        self,
        *,
        reason: str = "Interrupted by app restart before completion",
    ) -> list[ExportStatus]:
        """Mark persisted queued/running exports from a prior process as failed on startup."""
        reconciled: list[ExportStatus] = []
        with self._lock:
            for exp_dir, exp in self._list_export_entries_unlocked(limit=None):
                if exp.status not in {"queued", "running"}:
                    continue
                now = datetime.now(timezone.utc)
                exp.status = "failed"
                exp.error = reason
                exp.eta_sec = None
                exp.eta_seconds = None
                exp.updated_at = now
                exp.completed_at = now
                _atomic_write_text(
                    exp_dir / "export_status.json",
                    json.dumps(exp.model_dump(mode="json"), indent=2) + "\n",
                )
                reconciled.append(exp)
        return reconciled

    def _build_project_summary_unlocked(
        self,
        *,
        proj_dir: Path,
        timeline: Timeline,
        job_paths_by_project: dict[str, list[Path]],
        export_entries_by_project: dict[str, list[tuple[Path, ExportStatus]]],
    ) -> ProjectSummary:
        pid = timeline.project.id
        linked_exports = export_entries_by_project.get(pid, [])
        latest_exp_status: Optional[ExportStatus] = (
            linked_exports[0][1] if linked_exports else None
        )

        latest_zip_export_id: Optional[str] = None
        for _exp_dir, exp in linked_exports:
            if exp.zip_ready and exp.zip_path:
                zip_candidate = Path(exp.zip_path)
                try:
                    ensure_within_data_dir(
                        zip_candidate,
                        self._config.data_dir,
                        forbidden_roots=self._protected_roots(),
                    )
                    if zip_candidate.is_file():
                        latest_zip_export_id = exp.export_id
                        break
                except ValueError:
                    continue

        candidate_paths: list[Path] = [proj_dir]
        candidate_paths.extend(job_paths_by_project.get(pid, []))
        for exp_dir, exp in linked_exports:
            candidate_paths.append(exp_dir)
            for extra_raw in (exp.output_dir, exp.zip_path):
                if extra_raw:
                    try:
                        valid_extra = ensure_within_data_dir(
                            Path(extra_raw),
                            self._config.data_dir,
                            forbidden_roots=self._protected_roots(),
                        )
                        candidate_paths.append(valid_extra)
                    except ValueError:
                        continue

        disk_size_bytes = sum(
            _compute_path_bytes(path)
            for path in _dedupe_top_level_paths(candidate_paths)
        )

        real_photo_count = sum(
            1
            for scene in timeline.scenes
            if scene.selected_clip is not None and scene.selected_clip.media_type == "image"
        )
        needs_review_count = sum(1 for scene in timeline.scenes if scene.needs_review)

        return ProjectSummary(
            id=pid,
            name=timeline.project.name,
            created_at=timeline.project.created_at,
            updated_at=timeline.project.updated_at,
            duration_sec=timeline.project.audio.duration_sec,
            scene_count=len(timeline.scenes),
            real_photo_count=real_photo_count,
            needs_review_count=needs_review_count,
            format=timeline.settings.format,
            latest_export_id=latest_exp_status.export_id if latest_exp_status else None,
            latest_export_status=latest_exp_status.status if latest_exp_status else None,
            export_count=len(linked_exports),
            disk_size_bytes=disk_size_bytes,
            latest_export_zip_ready=latest_zip_export_id is not None,
            latest_zip_export_id=latest_zip_export_id,
        )

    def _collect_project_indexes_unlocked(
        self,
    ) -> tuple[dict[str, list[Path]], dict[str, list[tuple[Path, ExportStatus]]]]:
        job_paths_by_project: dict[str, list[Path]] = {}
        for job_file, job in self._list_jobs_unlocked():
            job_paths_by_project.setdefault(job.project_id, []).append(job_file)

        export_entries_by_project: dict[str, list[tuple[Path, ExportStatus]]] = {}
        for exp_dir, exp in self._list_export_entries_unlocked(limit=None):
            export_entries_by_project.setdefault(exp.project_id, []).append((exp_dir, exp))

        return job_paths_by_project, export_entries_by_project

    def list_projects(self) -> list[ProjectSummary]:
        """Scan local timelines, jobs, and exports with disk usage, sorted newest created_at first."""
        with self._lock:
            if not self._config.projects_dir.exists():
                return []

            job_paths_by_project, export_entries_by_project = (
                self._collect_project_indexes_unlocked()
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

                summaries.append(
                    self._build_project_summary_unlocked(
                        proj_dir=proj_dir,
                        timeline=timeline,
                        job_paths_by_project=job_paths_by_project,
                        export_entries_by_project=export_entries_by_project,
                    )
                )

            summaries.sort(key=lambda item: item.created_at, reverse=True)
            return summaries

    def rename_project(self, project_id: str, new_name: str) -> Optional[ProjectSummary]:
        """Atomically rename timeline.project.name and update updated_at, returning updated summary."""
        safe_id = validate_project_id(project_id)
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("Project name must not be empty.")

        with self._lock:
            proj_dir = self._config.projects_dir / safe_id
            tl_path = proj_dir / "timeline.json"
            if not tl_path.is_file():
                return None

            raw = json.loads(tl_path.read_text(encoding="utf-8"))
            timeline = Timeline.model_validate(raw)
            updated_project = timeline.project.model_copy(
                update={
                    "name": cleaned,
                    "updated_at": datetime.now(timezone.utc),
                }
            )
            updated_timeline = timeline.model_copy(update={"project": updated_project})
            _atomic_write_text(
                tl_path,
                json.dumps(updated_timeline.model_dump(mode="json"), indent=2) + "\n",
            )

            job_paths_by_project, export_entries_by_project = (
                self._collect_project_indexes_unlocked()
            )
            return self._build_project_summary_unlocked(
                proj_dir=proj_dir,
                timeline=updated_timeline,
                job_paths_by_project=job_paths_by_project,
                export_entries_by_project=export_entries_by_project,
            )

    def delete_project(self, project_id: str) -> Optional[tuple[int, int]]:
        """Permanently remove project dir, uploaded audio, jobs, exports, and ZIPs inside data_dir."""
        safe_id = validate_project_id(project_id)
        protected = self._protected_roots()

        with self._lock:
            proj_dir = self._config.projects_dir / safe_id
            job_paths_by_project, export_entries_by_project = (
                self._collect_project_indexes_unlocked()
            )
            linked_jobs = job_paths_by_project.get(safe_id, [])
            linked_exports = export_entries_by_project.get(safe_id, [])

            if not proj_dir.exists() and not linked_jobs and not linked_exports:
                return None

            raw_targets: list[Path] = []
            if proj_dir.exists():
                raw_targets.append(proj_dir)
            raw_targets.extend(linked_jobs)
            for exp_dir, exp in linked_exports:
                raw_targets.append(exp_dir)
                if exp.output_dir:
                    raw_targets.append(Path(exp.output_dir))
                if exp.zip_path:
                    raw_targets.append(Path(exp.zip_path))

            # Validate ALL deletion targets strictly inside data_dir before removing any file.
            validated_targets: list[Path] = [
                ensure_within_data_dir(
                    target,
                    self._config.data_dir,
                    forbidden_roots=protected,
                )
                for target in raw_targets
            ]
            top_targets = _dedupe_top_level_paths(validated_targets)

            freed_bytes = 0
            for target in top_targets:
                freed_bytes += safe_remove_path(
                    target,
                    data_dir=self._config.data_dir,
                    forbidden_roots=protected,
                )

            return freed_bytes, len(linked_exports)
