"""FFmpeg startup probe, hardware encoder benchmarking with 7-day cache, and Windows/POSIX subprocess polish."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import (
    BENCHMARK_CACHE_TTL_SECONDS,
    AppConfig,
    detect_available_cpu_threads,
    resolve_bundled_bin_dir,
)
from app.models.exports import (
    EncoderBenchmarkEntry,
    EncoderBenchmarkResult,
    FFmpegHealthReport,
)

CANDIDATE_H264_ENCODERS: tuple[str, ...] = (
    "h264_nvenc",
    "h264_qsv",
    "h264_videotoolbox",
    "libx264",
)
HARDWARE_ENCODERS: frozenset[str] = frozenset(
    {"h264_nvenc", "h264_qsv", "h264_videotoolbox"}
)


def _set_posix_low_priority() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def build_subprocess_kwargs(*, low_priority: bool = False) -> dict[str, Any]:
    """Build cross-platform subprocess flags for quiet Windows execution and low-priority encodes."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if low_priority:
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        return {"creationflags": flags} if flags else {}

    if low_priority:
        return {"preexec_fn": _set_posix_low_priority}
    return {}


def _find_in_bin_dir(bin_dir: Optional[Path], base_name: str) -> Optional[str]:
    if bin_dir is None:
        return None
    names = (f"{base_name}.exe", base_name) if sys.platform == "win32" else (base_name, f"{base_name}.exe")
    for name in names:
        candidate = bin_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def resolve_ffmpeg_binaries(
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Locate ffmpeg and ffprobe executables checking env overrides and bundled bin/ before PATH."""
    bundled_dir = resolve_bundled_bin_dir()
    resolved_ffmpeg = (
        ffmpeg_bin
        or os.getenv("FOXET_FFMPEG_BIN")
        or _find_in_bin_dir(bundled_dir, "ffmpeg")
        or shutil.which("ffmpeg")
    )
    resolved_ffprobe = (
        ffprobe_bin
        or os.getenv("FOXET_FFPROBE_BIN")
        or _find_in_bin_dir(bundled_dir, "ffprobe")
        or shutil.which("ffprobe")
    )
    return resolved_ffmpeg, resolved_ffprobe


def cpu_signature() -> str:
    """Return a stable CPU identifier for benchmark cache keying."""
    arch = (platform.processor() or platform.machine() or "unknown").strip()
    cores = detect_available_cpu_threads()
    return f"{arch}:{cores}cores"


def _parse_h264_encoders(encoders_stdout: str) -> list[str]:
    found: list[str] = []
    for encoder in CANDIDATE_H264_ENCODERS:
        if re.search(rf"\b{re.escape(encoder)}\b", encoders_stdout):
            found.append(encoder)
    return found


def encoder_quality_args(encoder: str) -> list[str]:
    """Return sensible fast encoding options per H.264 encoder."""
    if encoder == "libx264":
        return ["-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p"]
    if encoder == "h264_nvenc":
        return [
            "-preset",
            "p4",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "21",
            "-b:v",
            "0",
            "-spatial-aq",
            "1",
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
        ]
    if encoder == "h264_qsv":
        return ["-preset", "veryfast", "-global_quality", "23", "-pix_fmt", "nv12"]
    if encoder == "h264_videotoolbox":
        return ["-q:v", "65", "-pix_fmt", "yuv420p"]
    return ["-pix_fmt", "yuv420p"]


def resolve_export_max_workers(
    primary_encoder: str,
    *,
    safe_single_thread: bool = False,
) -> int:
    """Use 2 parallel workers on Turing h264_nvenc; stay single-worker on CPU libx264 or safe mode."""
    if safe_single_thread:
        return 1
    return 2 if primary_encoder == "h264_nvenc" else 1


def _default_run_subprocess(
    cmd: list[str],
    *,
    timeout: float,
    low_priority: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        **build_subprocess_kwargs(low_priority=low_priority),
    )


def probe_ffmpeg_health(
    *,
    ffmpeg_bin: Optional[str] = None,
    ffprobe_bin: Optional[str] = None,
    timeout_sec: float = 8.0,
    run_fn: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
) -> FFmpegHealthReport:
    """Run FFmpeg startup probe with automatic -threads 1 safe-mode retry."""
    checked_at = datetime.now(timezone.utc)
    resolved_ffmpeg, resolved_ffprobe = resolve_ffmpeg_binaries(ffmpeg_bin, ffprobe_bin)
    runner = run_fn or _default_run_subprocess

    if not resolved_ffmpeg:
        return FFmpegHealthReport(
            available=False,
            ffmpeg_path=None,
            ffprobe_path=resolved_ffprobe,
            version=None,
            safe_single_thread=False,
            available_h264_encoders=[],
            diagnostics="FFmpeg executable not found on PATH or FOXET_FFMPEG_BIN.",
            checked_at=checked_at,
        )

    if not resolved_ffprobe:
        return FFmpegHealthReport(
            available=False,
            ffmpeg_path=resolved_ffmpeg,
            ffprobe_path=None,
            version=None,
            safe_single_thread=False,
            available_h264_encoders=[],
            diagnostics="ffprobe executable not found on PATH or FOXET_FFPROBE_BIN.",
            checked_at=checked_at,
        )

    try:
        ver_proc = runner([resolved_ffmpeg, "-version"], timeout=timeout_sec, low_priority=False)
        version_line = (
            ver_proc.stdout.splitlines()[0].strip()
            if ver_proc.stdout.strip()
            else "unknown"
        )
    except Exception as exc:
        return FFmpegHealthReport(
            available=False,
            ffmpeg_path=resolved_ffmpeg,
            ffprobe_path=resolved_ffprobe,
            version=None,
            safe_single_thread=False,
            available_h264_encoders=[],
            diagnostics=f"Failed to query FFmpeg version: {exc}",
            checked_at=checked_at,
        )

    encoders: list[str] = []
    try:
        enc_proc = runner(
            [resolved_ffmpeg, "-hide_banner", "-encoders"],
            timeout=timeout_sec,
            low_priority=False,
        )
        if enc_proc.returncode == 0:
            encoders = _parse_h264_encoders(enc_proc.stdout)
    except Exception:
        encoders = []

    probe_encoder = "libx264" if "libx264" in encoders else (encoders[0] if encoders else "libx264")

    with tempfile.TemporaryDirectory(prefix="foxet_probe_") as tmp_dir:
        probe_out = Path(tmp_dir) / "probe.mp4"
        base_cmd = [
            resolved_ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:d=0.5:r=30",
            "-c:v",
            probe_encoder,
            "-pix_fmt",
            "yuv420p",
        ]
        if probe_encoder == "libx264":
            base_cmd.extend(["-preset", "ultrafast"])

        multi_cmd = [*base_cmd, str(probe_out)]
        multi_error = ""
        multi_ok = False
        try:
            proc = runner(multi_cmd, timeout=timeout_sec, low_priority=False)
            if proc.returncode == 0 and (run_fn is not None or (probe_out.exists() and probe_out.stat().st_size > 0)):
                multi_ok = True
            else:
                multi_error = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        except subprocess.TimeoutExpired:
            multi_error = f"multi-threaded probe timed out after {timeout_sec}s"
        except Exception as exc:
            multi_error = str(exc)

        if multi_ok:
            return FFmpegHealthReport(
                available=True,
                ffmpeg_path=resolved_ffmpeg,
                ffprobe_path=resolved_ffprobe,
                version=version_line,
                safe_single_thread=False,
                available_h264_encoders=encoders,
                diagnostics=f"FFmpeg probe succeeded ({probe_encoder}).",
                checked_at=checked_at,
            )

        # Retry single-threaded safe mode (-threads 1).
        probe_out_safe = Path(tmp_dir) / "probe_safe.mp4"
        safe_cmd = [*base_cmd, "-threads", "1", str(probe_out_safe)]
        safe_error = ""
        try:
            safe_proc = runner(safe_cmd, timeout=timeout_sec, low_priority=False)
            if safe_proc.returncode == 0 and (
                run_fn is not None
                or (probe_out_safe.exists() and probe_out_safe.stat().st_size > 0)
            ):
                return FFmpegHealthReport(
                    available=True,
                    ffmpeg_path=resolved_ffmpeg,
                    ffprobe_path=resolved_ffprobe,
                    version=version_line,
                    safe_single_thread=True,
                    available_h264_encoders=encoders,
                    diagnostics=(
                        f"Multi-threaded FFmpeg probe failed ({multi_error}); "
                        "succeeded in single-threaded (-threads 1) safe mode."
                    ),
                    checked_at=checked_at,
                )
            safe_error = (safe_proc.stderr or safe_proc.stdout or f"exit code {safe_proc.returncode}").strip()
        except subprocess.TimeoutExpired:
            safe_error = f"single-threaded probe timed out after {timeout_sec}s"
        except Exception as exc:
            safe_error = str(exc)

        return FFmpegHealthReport(
            available=False,
            ffmpeg_path=resolved_ffmpeg,
            ffprobe_path=resolved_ffprobe,
            version=version_line,
            safe_single_thread=False,
            available_h264_encoders=encoders,
            diagnostics=(
                f"FFmpeg probe failed. Multi-threaded: {multi_error}. "
                f"Single-threaded (-threads 1): {safe_error}."
            ),
            checked_at=checked_at,
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def benchmark_h264_encoders(
    config: AppConfig,
    health: FFmpegHealthReport,
    *,
    force: bool = False,
    timeout_sec: float = 20.0,
) -> EncoderBenchmarkResult:
    """Benchmark available H.264 encoders on a 3s synthetic workload and cache for 7 days."""
    if not health.available or not health.ffmpeg_path:
        raise RuntimeError(f"Cannot benchmark encoders when FFmpeg is unavailable: {health.diagnostics}")

    ffmpeg_version = health.version or "unknown"
    cpu_sig = cpu_signature()
    enc_sig = ",".join(sorted(health.available_h264_encoders))
    cache_key = f"v3|{ffmpeg_version}|{cpu_sig}|threads1={health.safe_single_thread}|enc={enc_sig}"
    now = datetime.now(timezone.utc)

    if not force and config.ffmpeg_cache_file.exists():
        try:
            cached = EncoderBenchmarkResult.model_validate_json(
                config.ffmpeg_cache_file.read_text(encoding="utf-8")
            )
            if cached.cache_key == cache_key and now < cached.expires_at and cached.ranked_encoders:
                return cached.model_copy(update={"from_cache": True})
        except Exception:
            pass

    candidates = [
        enc
        for enc in CANDIDATE_H264_ENCODERS
        if enc in health.available_h264_encoders
    ]
    if not candidates:
        candidates = ["libx264"]

    rankings: list[EncoderBenchmarkEntry] = []
    with tempfile.TemporaryDirectory(prefix="foxet_bench_") as tmp_dir:
        for encoder in candidates:
            out_file = Path(tmp_dir) / f"bench_{encoder}.mp4"
            cmd = [
                health.ffmpeg_path,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1280x720:rate=30:duration=3",
                "-c:v",
                encoder,
                *encoder_quality_args(encoder),
            ]
            if health.safe_single_thread:
                cmd.extend(["-threads", "1"])
            cmd.append(str(out_file))

            t0 = time.perf_counter()
            try:
                proc = _default_run_subprocess(cmd, timeout=timeout_sec, low_priority=False)
            except Exception:
                continue
            elapsed = max(0.001, time.perf_counter() - t0)
            if proc.returncode != 0 or not out_file.exists() or out_file.stat().st_size == 0:
                continue

            is_hw = encoder in HARDWARE_ENCODERS
            clips_per_sec = round(1.0 / elapsed, 4)
            effective_score = round(clips_per_sec * (1.35 if is_hw else 1.0), 4)
            rankings.append(
                EncoderBenchmarkEntry(
                    encoder=encoder,
                    is_hardware=is_hw,
                    clips_per_sec=clips_per_sec,
                    effective_score=effective_score,
                    elapsed_sec=round(elapsed, 4),
                )
            )

    rankings.sort(key=lambda item: (item.effective_score, item.clips_per_sec), reverse=True)
    ranked_encoders = [entry.encoder for entry in rankings]
    if not ranked_encoders:
        ranked_encoders = ["libx264"]
    elif "libx264" not in ranked_encoders and "libx264" in health.available_h264_encoders:
        ranked_encoders.append("libx264")

    expires_at = now + timedelta(seconds=BENCHMARK_CACHE_TTL_SECONDS)
    result = EncoderBenchmarkResult(
        cache_key=cache_key,
        ffmpeg_version=ffmpeg_version,
        cpu=cpu_sig,
        safe_single_thread=health.safe_single_thread,
        from_cache=False,
        benchmarked_at=now,
        expires_at=expires_at,
        rankings=rankings,
        ranked_encoders=ranked_encoders,
    )
    _atomic_write_json(config.ffmpeg_cache_file, result.model_dump(mode="json"))
    return result


class EncoderSession:
    """Thread-safe tracker for per-export encoder failures, dropping failing encoders after 2 strikes and keeping libx264 last."""

    def __init__(self, ranked_encoders: list[str], max_failures_before_drop: int = 2) -> None:
        ordered = list(dict.fromkeys(ranked_encoders))
        if "libx264" not in ordered:
            ordered.append("libx264")
        self._ranked_encoders = ordered
        self._max_failures = max(1, max_failures_before_drop)
        self._lock = threading.Lock()
        self.failures: dict[str, int] = {}
        self.dropped: list[str] = []

    @property
    def ranked_encoders(self) -> list[str]:
        return list(self._ranked_encoders)

    def candidates_for_clip(self) -> list[str]:
        """Return active encoders in priority order, always preserving libx264 as last resort."""
        with self._lock:
            active = [
                enc
                for enc in self._ranked_encoders
                if enc not in self.dropped or enc == "libx264"
            ]
            if "libx264" not in active:
                active.append("libx264")
            return active

    def record_failure(self, encoder: str) -> bool:
        """Record an encoder failure; returns True if the encoder was dropped for the session."""
        with self._lock:
            count = self.failures.get(encoder, 0) + 1
            self.failures[encoder] = count
            if (
                encoder != "libx264"
                and count >= self._max_failures
                and encoder not in self.dropped
            ):
                self.dropped.append(encoder)
                return True
            return False

    def snapshot_state(self) -> tuple[dict[str, int], list[str]]:
        """Return a thread-safe snapshot of (failures, dropped)."""
        with self._lock:
            return dict(self.failures), list(self.dropped)
