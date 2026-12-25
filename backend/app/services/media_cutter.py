"""FFmpeg smart video/image cutting, Pillow RGB preprocessing, smooth Ken Burns zoom, and FFprobe validation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import unquote, urlparse

import httpx
from PIL import Image, ImageOps

from app.config import FOXET_USER_AGENT, MIN_HD_RESOLUTION_BY_FORMAT
from app.models.exports import ResolutionPreset
from app.models.timeline import MediaClip, Scene, VideoFormat
from app.services.coverr_provider import fetch_coverr_fresh_download_url
from app.services.ffmpeg_probe import (
    EncoderSession,
    build_subprocess_kwargs,
    encoder_quality_args,
    summarize_ffmpeg_stderr,
)
from app.services.http_client import create_ipv4_async_client, file_uri_to_path

logger = logging.getLogger("foxet.media_cutter")

DEFAULT_MIN_CLIP_TIMEOUT_SEC = 90.0
DEFAULT_MAX_CLIP_TIMEOUT_SEC = 180.0
DEFAULT_FFPROBE_TIMEOUT_SEC = 30.0
DEFAULT_DOWNLOAD_TIMEOUT_SEC = 90.0
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,7}$")

RESOLUTION_TABLE: dict[VideoFormat, dict[ResolutionPreset, tuple[int, int]]] = {
    "16:9": {
        "1080p": (1920, 1080),
        "720p": (1280, 720),
        "360p": (640, 360),
    },
    "9:16": {
        "1080p": (1080, 1920),
        "720p": (720, 1280),
        "360p": (360, 640),
    },
    "1:1": {
        "1080p": (1080, 1080),
        "720p": (720, 720),
        "360p": (360, 360),
    },
}

KEN_BURNS_UPSCALE_DIMENSIONS: dict[VideoFormat, tuple[int, int]] = {
    "16:9": (5120, 2880),
    "9:16": (2880, 5120),
    "1:1": (3840, 3840),
}


class ExportCancelledError(asyncio.CancelledError):
    """Raised when an active export is cancelled mid-render."""


class FFmpegTimeoutError(TimeoutError):
    """Raised when a single FFmpeg or FFprobe subprocess exceeds its hard timeout."""

    def __init__(self, message: str, *, timeout_sec: float) -> None:
        super().__init__(message)
        self.timeout_sec = timeout_sec


def compute_clip_timeout_sec(
    scene_duration_sec: float,
    *,
    override_sec: Optional[float] = None,
) -> float:
    """Compute a bounded per-clip FFmpeg timeout (90s–180s by default)."""
    if override_sec is not None and override_sec > 0:
        return float(override_sec)
    return min(
        DEFAULT_MAX_CLIP_TIMEOUT_SEC,
        max(DEFAULT_MIN_CLIP_TIMEOUT_SEC, float(scene_duration_sec) * 8.0),
    )


def _sanitize_ext(raw_ext: str, *, default_ext: str) -> str:
    cleaned = (raw_ext or "").strip().lower()
    if _SAFE_EXT_RE.fullmatch(cleaned):
        return cleaned
    return default_ext


@dataclass(frozen=True)
class ClipRenderOutcome:
    """Result of cutting and validating a single scene clip."""

    scene_id: str
    output_path: Path
    used_black_filler: bool
    real_clip_rendered: bool
    encoder_used: str
    warnings: list[str]
    used_clip: Optional[MediaClip] = None
    downloaded_path: Optional[Path] = None


def target_dimensions(video_format: VideoFormat, preset: ResolutionPreset) -> tuple[int, int]:
    """Return even (width, height) pixel dimensions for format + resolution preset."""
    return RESOLUTION_TABLE[video_format][preset]


def choose_trim_start_sec(clip: MediaClip, scene_duration_sec: float) -> float:
    """Choose a clean trim start offset, avoiding opening fade-ins when headroom exists."""
    if clip.media_type != "video" or clip.duration_sec is None:
        return 0.0
    if clip.trim_start_sec > 0.0:
        max_start = max(0.0, clip.duration_sec - scene_duration_sec)
        return round(min(clip.trim_start_sec, max_start), 3)
    headroom = clip.duration_sec - scene_duration_sec
    if headroom > 3.0:
        return round(min(1.5, headroom * 0.25), 3)
    return 0.0


def preprocess_image_to_rgb_png(
    raw_image_path: Path,
    output_png_path: Path,
    *,
    target_width: int,
    target_height: int,
) -> tuple[Path, int, int]:
    """Decode RGBA/WebP/CMYK/odd-dim images via Pillow into an exact-aspect RGB PNG."""
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(raw_image_path) as opened:
        img = ImageOps.exif_transpose(opened)
        orig_w, orig_h = img.size

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (0, 0, 0))
            background.paste(rgba, mask=rgba.split()[-1])
            rgb = background
        else:
            rgb = img.convert("RGB")

        src_w, src_h = rgb.size
        target_ar = target_width / max(1, target_height)
        src_ar = src_w / max(1, src_h)

        if src_ar > target_ar:
            crop_h = src_h
            crop_w = max(2, int(round(crop_h * target_ar)))
        elif src_ar < target_ar:
            crop_w = src_w
            crop_h = max(2, int(round(crop_w / target_ar)))
        else:
            crop_w, crop_h = src_w, src_h

        crop_w = min(src_w, crop_w if crop_w % 2 == 0 else max(2, crop_w - 1))
        crop_h = min(src_h, crop_h if crop_h % 2 == 0 else max(2, crop_h - 1))

        left = max(0, (src_w - crop_w) // 2)
        top = max(0, (src_h - crop_h) // 2)
        cropped = rgb.crop((left, top, left + crop_w, top + crop_h))
        cropped.save(output_png_path, format="PNG")

    return output_png_path, orig_w, orig_h


_LOCAL_MEDIA_PATH_RE = re.compile(
    r"^/api/projects/(?P<project_id>[A-Za-z0-9][A-Za-z0-9._-]{0,127})/media/(?P<filename>[A-Za-z0-9][A-Za-z0-9._-]{0,160})$"
)
_LIBRARY_MEDIA_PATH_RE = re.compile(
    r"^/api/library/media/(?P<entry_id>[A-Za-z0-9][A-Za-z0-9._-]{0,127})$"
)


async def download_asset(
    url: str,
    dest_path: Path,
    *,
    http_client: Optional[httpx.AsyncClient] = None,
    projects_dir: Optional[Path] = None,
) -> Path:
    """Download a winning media asset via http(s) or copy a local file://, project-local, or library clip."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)

    is_local_or_loopback = not parsed.scheme or (
        parsed.scheme in {"http", "https"}
        and (parsed.hostname or "").lower() in {"127.0.0.1", "localhost"}
    )

    local_match = _LOCAL_MEDIA_PATH_RE.fullmatch(parsed.path or "")
    if is_local_or_loopback and local_match and projects_dir is not None:
        proj_id = local_match.group("project_id")
        filename = local_match.group("filename")
        candidate = (projects_dir / proj_id / "media" / filename).resolve()
        proj_media_root = (projects_dir / proj_id / "media").resolve()
        if not candidate.is_relative_to(proj_media_root) or not candidate.is_file():
            raise FileNotFoundError(f"Local uploaded project clip not found: {url}")
        await asyncio.to_thread(shutil.copyfile, candidate, dest_path)
        return dest_path

    lib_match = _LIBRARY_MEDIA_PATH_RE.fullmatch(parsed.path or "")
    if is_local_or_loopback and lib_match and projects_dir is not None:
        import json as _json

        entry_id = lib_match.group("entry_id")
        data_root = projects_dir.parent.resolve()
        lib_file = data_root / "media_library.json"
        if not lib_file.is_file():
            raise FileNotFoundError(f"Local library index missing for {url}")
        index_data = _json.loads(lib_file.read_text(encoding="utf-8"))
        matched_path: Optional[Path] = None
        for item in index_data.get("entries") or []:
            if isinstance(item, dict) and item.get("entry_id") == entry_id:
                raw_fp = str(item.get("file_path") or "").strip()
                if raw_fp:
                    matched_path = Path(raw_fp).resolve()
                break
        if matched_path is None or not matched_path.is_relative_to(data_root) or not matched_path.is_file():
            raise FileNotFoundError(f"Local library media asset not found: {url}")
        await asyncio.to_thread(shutil.copyfile, matched_path, dest_path)
        return dest_path

    if parsed.scheme == "file":
        src_path = file_uri_to_path(url)
        if not src_path.exists():
            raise FileNotFoundError(f"Local media asset not found: {src_path}")
        await asyncio.to_thread(shutil.copyfile, src_path, dest_path)
        return dest_path

    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported asset URL scheme: '{parsed.scheme}' in '{url}'.")

    headers = {
        "User-Agent": FOXET_USER_AGENT,
        "Api-User-Agent": FOXET_USER_AGENT,
    }

    async def _stream_with(client: httpx.AsyncClient) -> None:
        async with client.stream(
            "GET",
            url,
            headers=headers,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()
            with dest_path.open("wb") as handle:
                async for chunk in response.aiter_bytes():
                    handle.write(chunk)

    if http_client is not None:
        await _stream_with(http_client)
    else:
        async with create_ipv4_async_client(timeout=30.0, headers=headers) as managed_client:
            await _stream_with(managed_client)
    return dest_path


async def _run_tracked_subprocess(
    cmd: list[str],
    *,
    low_priority: bool,
    cancel_event: Optional[asyncio.Event] = None,
    register_process: Optional[Callable[[Optional[asyncio.subprocess.Process]], None]] = None,
    timeout_sec: Optional[float] = None,
) -> tuple[int, str, str]:
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("Export cancelled before starting FFmpeg.")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **build_subprocess_kwargs(low_priority=low_priority),
    )
    if register_process is not None:
        register_process(proc)

    comm_task = asyncio.create_task(proc.communicate())

    async def _terminate_and_reap(*, force: bool = False) -> None:
        if proc.returncode is None:
            try:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except (ProcessLookupError, OSError):
                pass
        if not force and proc.returncode is None:
            try:
                await asyncio.wait_for(asyncio.shield(comm_task), timeout=2.0)
                return
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
            except BaseException:
                pass
        try:
            await asyncio.wait_for(comm_task, timeout=5.0)
        except BaseException:
            comm_task.cancel()
            try:
                await comm_task
            except BaseException:
                pass
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except BaseException:
                    pass

    try:
        if cancel_event is None:
            if timeout_sec is not None:
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        comm_task,
                        timeout=timeout_sec,
                    )
                except asyncio.TimeoutError as exc:
                    await _terminate_and_reap(force=True)
                    raise FFmpegTimeoutError(
                        f"FFmpeg timed out after {timeout_sec:.1f}s",
                        timeout_sec=timeout_sec,
                    ) from exc
            else:
                stdout_bytes, stderr_bytes = await comm_task
        else:
            cancel_wait = asyncio.create_task(cancel_event.wait())
            done, _pending = await asyncio.wait(
                {comm_task, cancel_wait},
                timeout=timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                cancel_wait.cancel()
                try:
                    await cancel_wait
                except BaseException:
                    pass
                await _terminate_and_reap(force=True)
                eff = float(timeout_sec or 0.0)
                raise FFmpegTimeoutError(
                    f"FFmpeg timed out after {eff:.1f}s",
                    timeout_sec=eff,
                )
            if cancel_wait in done and cancel_event.is_set():
                await _terminate_and_reap(force=False)
                raise ExportCancelledError("Export cancelled during FFmpeg render.")
            cancel_wait.cancel()
            try:
                await cancel_wait
            except BaseException:
                pass
            stdout_bytes, stderr_bytes = await comm_task

        return (
            int(proc.returncode or 0),
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
        )
    finally:
        if not comm_task.done():
            await _terminate_and_reap(force=True)
        if register_process is not None:
            register_process(None)


async def validate_output_clip(
    ffprobe_bin: str,
    clip_path: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_duration_sec: float,
) -> None:
    """Validate rendered clip integrity, H.264 stream, resolution, and duration via ffprobe."""
    if not clip_path.exists() or clip_path.stat().st_size == 0:
        raise RuntimeError(f"Output clip missing or empty: {clip_path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(clip_path),
    ]
    rc, stdout, stderr = await _run_tracked_subprocess(
        cmd,
        low_priority=False,
        timeout_sec=DEFAULT_FFPROBE_TIMEOUT_SEC,
    )
    if rc != 0:
        raise RuntimeError(f"ffprobe failed for {clip_path.name}: {stderr.strip()}")

    data = json.loads(stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {clip_path.name}.")

    stream = streams[0]
    codec = str(stream.get("codec_name") or "").lower()
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    duration = float((data.get("format") or {}).get("duration") or 0.0)

    if codec != "h264":
        raise RuntimeError(f"Expected h264 stream in {clip_path.name}, got '{codec}'.")
    if width != expected_width or height != expected_height:
        raise RuntimeError(
            f"Clip {clip_path.name} resolution mismatch: expected {expected_width}x{expected_height}, got {width}x{height}."
        )
    if abs(duration - expected_duration_sec) > 0.25:
        raise RuntimeError(
            f"Clip {clip_path.name} duration mismatch: expected {expected_duration_sec:.2f}s, got {duration:.2f}s."
        )


def _build_video_command(
    *,
    ffmpeg_bin: str,
    input_path: Path,
    output_path: Path,
    clip: MediaClip,
    scene_duration_sec: float,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    safe_single_thread: bool,
    use_cuda_hwaccel: bool = False,
    minimal_nvenc: bool = False,
) -> list[str]:
    trim_start = choose_trim_start_sec(clip, scene_duration_sec)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if use_cuda_hwaccel and encoder == "h264_nvenc":
        cmd.extend(["-hwaccel", "cuda"])
    if clip.duration_sec is not None and clip.duration_sec < scene_duration_sec:
        cmd.extend(["-stream_loop", "-1"])
    elif trim_start > 0.0:
        cmd.extend(["-ss", f"{trim_start:.3f}"])

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps},format=yuv420p"
    )
    cmd.extend(
        [
            "-i",
            str(input_path),
            "-t",
            f"{scene_duration_sec:.3f}",
            "-vf",
            vf,
            "-an",
            "-c:v",
            encoder,
            *encoder_quality_args(encoder, minimal=minimal_nvenc),
            "-movflags",
            "+faststart",
        ]
    )
    if safe_single_thread:
        cmd.extend(["-threads", "1"])
    cmd.append(str(output_path))
    return cmd


def _build_image_command(
    *,
    ffmpeg_bin: str,
    input_path: Path,
    output_path: Path,
    scene_duration_sec: float,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    safe_single_thread: bool,
    video_format: VideoFormat = "16:9",
    minimal_nvenc: bool = False,
) -> list[str]:
    total_frames = max(2, int(round(scene_duration_sec * fps)))
    denom = max(total_frames - 1, 1)
    up_w, up_h = KEN_BURNS_UPSCALE_DIMENSIONS[video_format]
    vf = (
        f"scale={up_w}:{up_h}:flags=lanczos,"
        f"setsar=1,"
        f"zoompan=z='min(1.08,1+0.08*on/{denom})':"
        f"x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-r",
        str(fps),
        "-frames:v",
        str(total_frames),
        "-t",
        f"{scene_duration_sec:.3f}",
        "-an",
        "-c:v",
        encoder,
        *encoder_quality_args(encoder, minimal=minimal_nvenc),
        "-movflags",
        "+faststart",
    ]
    if safe_single_thread:
        cmd.extend(["-threads", "1"])
    cmd.append(str(output_path))
    return cmd


def _build_black_filler_command(
    *,
    ffmpeg_bin: str,
    output_path: Path,
    scene_duration_sec: float,
    width: int,
    height: int,
    fps: int,
    encoder: str,
    safe_single_thread: bool,
    minimal_nvenc: bool = False,
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={width}x{height}:d={scene_duration_sec:.3f}:r={fps}",
        "-t",
        f"{scene_duration_sec:.3f}",
        "-c:v",
        encoder,
        *encoder_quality_args(encoder, minimal=minimal_nvenc),
        "-movflags",
        "+faststart",
    ]
    if safe_single_thread:
        cmd.extend(["-threads", "1"])
    cmd.append(str(output_path))
    return cmd


async def render_scene_clip(
    *,
    scene: Scene,
    output_path: Path,
    work_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    video_format: VideoFormat,
    resolution_preset: ResolutionPreset,
    fps: int,
    safe_single_thread: bool,
    encoder_session: EncoderSession,
    http_client: Optional[httpx.AsyncClient] = None,
    cancel_event: Optional[asyncio.Event] = None,
    register_process: Optional[Callable[[Optional[asyncio.subprocess.Process]], None]] = None,
    coverr_api_key: str = "",
    projects_dir: Optional[Path] = None,
    clip_timeout_sec: Optional[float] = None,
) -> ClipRenderOutcome:
    """Download, encode, and verify one scene clip with hard timeout, two-tier NVENC, and clean fallbacks."""
    width, height = target_dimensions(video_format, resolution_preset)
    min_hd_w, min_hd_h = MIN_HD_RESOLUTION_BY_FORMAT[video_format]
    effective_timeout = compute_clip_timeout_sec(
        scene.duration_sec,
        override_sec=clip_timeout_sec,
    )
    warnings: list[str] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[MediaClip] = []
    if scene.selected_clip is not None:
        candidates.append(scene.selected_clip)
    candidates.extend(scene.alternates)

    if not candidates:
        warnings.append(
            f"{scene.id}: no selected or alternate clip available; using black filler fallback."
        )

    for candidate_idx, clip in enumerate(candidates):
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("Export cancelled before rendering scene clip.")

        # Build prioritized URL attempts for this clip:
        # (url, is_image_attempt, check_image_hd_floor, label)
        url_attempts: list[tuple[str, bool, bool, str]] = []
        primary_url = clip.primary_asset_url()

        if clip.provider == "coverr" and coverr_api_key.strip():
            try:
                fresh_url = await fetch_coverr_fresh_download_url(
                    clip.provider_id,
                    coverr_api_key,
                    http_client=http_client,
                )
                if fresh_url:
                    url_attempts.append((fresh_url, False, False, "refreshed Coverr download URL"))
            except Exception as exc:
                warnings.append(
                    f"{scene.id}: failed refreshing Coverr URL for {clip.id} ({exc}); trying stored URL."
                )

        if primary_url:
            url_attempts.append(
                (primary_url, clip.media_type == "image", False, "primary URL")
            )

        if clip.thumbnail_url and clip.thumbnail_url != primary_url:
            url_attempts.append(
                (clip.thumbnail_url, True, True, "HD thumbnail fallback")
            )

        for attempt_idx, (asset_url, as_image, enforce_thumb_hd, attempt_label) in enumerate(url_attempts):
            parsed = urlparse(asset_url)
            raw_ext = (
                file_uri_to_path(asset_url).suffix
                if parsed.scheme == "file"
                else Path(unquote(parsed.path)).suffix
            )
            safe_ext = _sanitize_ext(raw_ext, default_ext=".jpg" if as_image else ".mp4")
            raw_download_path = work_dir / f"s{scene.index + 1:03d}_c{candidate_idx}_{attempt_idx}{safe_ext}"
            prep_png_path = work_dir / f"s{scene.index + 1:03d}_c{candidate_idx}_{attempt_idx}.png"

            try:
                await asyncio.wait_for(
                    download_asset(
                        asset_url,
                        raw_download_path,
                        http_client=http_client,
                        projects_dir=projects_dir,
                    ),
                    timeout=DEFAULT_DOWNLOAD_TIMEOUT_SEC,
                )
                effective_input = raw_download_path
                if as_image:
                    _, img_w, img_h = await asyncio.to_thread(
                        preprocess_image_to_rgb_png,
                        raw_download_path,
                        prep_png_path,
                        target_width=width,
                        target_height=height,
                    )
                    if enforce_thumb_hd and (img_w < min_hd_w or img_h < min_hd_h):
                        raise RuntimeError(
                            f"Fallback thumbnail {img_w}x{img_h} is below HD floor {min_hd_w}x{min_hd_h}."
                        )
                    effective_input = prep_png_path
            except ExportCancelledError:
                raise
            except Exception as exc:
                warnings.append(
                    f"{scene.id}: failed downloading/preparing {clip.id} ({attempt_label}): {exc}"
                )
                continue

            for encoder in encoder_session.candidates_for_clip():
                if encoder == "h264_nvenc":
                    if not as_image:
                        if encoder_session.uses_nvenc_minimal():
                            attempts = [(True, True), (False, True)]
                        else:
                            attempts = [(True, False), (False, False), (False, True)]
                    else:
                        # Still images NEVER use -hwaccel cuda.
                        if encoder_session.uses_nvenc_minimal():
                            attempts = [(False, True)]
                        else:
                            attempts = [(False, False), (False, True)]
                else:
                    attempts = [(False, False)]

                turing_full_err: Optional[str] = None
                for attempt_pos, (use_cuda_hwaccel, minimal_nvenc) in enumerate(attempts):
                    cmd = (
                        _build_image_command(
                            ffmpeg_bin=ffmpeg_bin,
                            input_path=effective_input,
                            output_path=output_path,
                            scene_duration_sec=scene.duration_sec,
                            width=width,
                            height=height,
                            fps=fps,
                            encoder=encoder,
                            safe_single_thread=safe_single_thread,
                            video_format=video_format,
                            minimal_nvenc=minimal_nvenc,
                        )
                        if as_image
                        else _build_video_command(
                            ffmpeg_bin=ffmpeg_bin,
                            input_path=effective_input,
                            output_path=output_path,
                            clip=clip,
                            scene_duration_sec=scene.duration_sec,
                            width=width,
                            height=height,
                            fps=fps,
                            encoder=encoder,
                            safe_single_thread=safe_single_thread,
                            use_cuda_hwaccel=use_cuda_hwaccel,
                            minimal_nvenc=minimal_nvenc,
                        )
                    )
                    try:
                        rc, _stdout, stderr = await _run_tracked_subprocess(
                            cmd,
                            low_priority=True,
                            cancel_event=cancel_event,
                            register_process=register_process,
                            timeout_sec=effective_timeout,
                        )
                        if rc != 0:
                            raise RuntimeError(stderr.strip() or f"FFmpeg exited with code {rc}")
                        await validate_output_clip(
                            ffprobe_bin,
                            output_path,
                            expected_width=width,
                            expected_height=height,
                            expected_duration_sec=scene.duration_sec,
                        )
                        if encoder == "h264_nvenc" and minimal_nvenc and turing_full_err is not None:
                            encoder_session.mark_nvenc_minimal(turing_full_err)
                            warnings.append(
                                f"{scene.id}: h264_nvenc full Turing flags failed ({turing_full_err}); "
                                "switched to minimal compatible NVENC profile."
                            )
                        if scene.selected_clip is None:
                            warnings.append(
                                f"{scene.id}: selected_clip was empty; rendered alternate {clip.id} instead."
                            )
                        return ClipRenderOutcome(
                            scene_id=scene.id,
                            output_path=output_path,
                            used_black_filler=False,
                            real_clip_rendered=True,
                            encoder_used=encoder,
                            warnings=warnings,
                            used_clip=clip,
                            downloaded_path=raw_download_path,
                        )
                    except ExportCancelledError:
                        raise
                    except FFmpegTimeoutError as exc:
                        output_path.unlink(missing_ok=True)
                        logger.error(
                            "FFmpeg timed out after %.1fs on scene %s (index=%d, media=%s, encoder=%s, hwaccel=%s, minimal_nvenc=%s)",
                            effective_timeout,
                            scene.id,
                            scene.index,
                            effective_input,
                            encoder,
                            use_cuda_hwaccel,
                            minimal_nvenc,
                        )
                        if use_cuda_hwaccel:
                            warnings.append(
                                f"{scene.id} (index {scene.index}): FFmpeg timed out after {effective_timeout:.1f}s "
                                f"with -hwaccel cuda on {effective_input.name}; retrying software decode."
                            )
                            continue
                        err_summary = f"timeout after {effective_timeout:.1f}s on {effective_input.name}"
                        warnings.append(
                            f"{scene.id} (index {scene.index}): encoder '{encoder}' {err_summary} ({attempt_label})."
                        )
                        encoder_session.record_failure(encoder, reason=err_summary)
                        break
                    except Exception as exc:
                        output_path.unlink(missing_ok=True)
                        err_summary = summarize_ffmpeg_stderr(str(exc))
                        if use_cuda_hwaccel:
                            # Do not burn an encoder strike when NVDEC (-hwaccel cuda) rejects an input stream.
                            continue
                        if (
                            encoder == "h264_nvenc"
                            and not minimal_nvenc
                            and attempt_pos + 1 < len(attempts)
                        ):
                            turing_full_err = err_summary
                            continue
                        encoder_session.record_failure(encoder, reason=err_summary)
                        warnings.append(
                            f"{scene.id}: encoder '{encoder}' failed for {clip.id} ({attempt_label}): {err_summary}"
                        )
                        break

    # Render black filler fallback only after primary clip, HD thumbnail, and alternates fail.
    last_filler_error: Optional[str] = None
    for encoder in encoder_session.candidates_for_clip():
        filler_profiles = (
            [True]
            if (encoder == "h264_nvenc" and encoder_session.uses_nvenc_minimal())
            else ([False, True] if encoder == "h264_nvenc" else [False])
        )
        turing_filler_err: Optional[str] = None
        for profile_pos, minimal_nvenc in enumerate(filler_profiles):
            filler_cmd = _build_black_filler_command(
                ffmpeg_bin=ffmpeg_bin,
                output_path=output_path,
                scene_duration_sec=scene.duration_sec,
                width=width,
                height=height,
                fps=fps,
                encoder=encoder,
                safe_single_thread=safe_single_thread,
                minimal_nvenc=minimal_nvenc,
            )
            try:
                rc, _stdout, stderr = await _run_tracked_subprocess(
                    filler_cmd,
                    low_priority=True,
                    cancel_event=cancel_event,
                    register_process=register_process,
                    timeout_sec=effective_timeout,
                )
                if rc != 0:
                    raise RuntimeError(stderr.strip() or f"FFmpeg exited with code {rc}")
                await validate_output_clip(
                    ffprobe_bin,
                    output_path,
                    expected_width=width,
                    expected_height=height,
                    expected_duration_sec=scene.duration_sec,
                )
                if encoder == "h264_nvenc" and minimal_nvenc and turing_filler_err is not None:
                    encoder_session.mark_nvenc_minimal(turing_filler_err)
                return ClipRenderOutcome(
                    scene_id=scene.id,
                    output_path=output_path,
                    used_black_filler=True,
                    real_clip_rendered=False,
                    encoder_used=encoder,
                    warnings=warnings,
                    used_clip=None,
                )
            except ExportCancelledError:
                raise
            except Exception as exc:
                output_path.unlink(missing_ok=True)
                err_summary = summarize_ffmpeg_stderr(str(exc))
                if (
                    encoder == "h264_nvenc"
                    and not minimal_nvenc
                    and profile_pos + 1 < len(filler_profiles)
                ):
                    turing_filler_err = err_summary
                    continue
                encoder_session.record_failure(encoder, reason=err_summary)
                last_filler_error = err_summary
                break

    raise RuntimeError(
        f"Failed to render clip or black filler for {scene.id}: {last_filler_error}"
    )
