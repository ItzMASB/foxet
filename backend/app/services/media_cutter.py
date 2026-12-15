"""FFmpeg smart video/image cutting, Ken Burns photo animation, and FFprobe validation."""

from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import unquote, urlparse

import httpx

from app.models.exports import ResolutionPreset
from app.models.timeline import MediaClip, Scene, VideoFormat
from app.services.ffmpeg_probe import (
    EncoderSession,
    build_subprocess_kwargs,
    encoder_quality_args,
)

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


class ExportCancelledError(asyncio.CancelledError):
    """Raised when an active export is cancelled mid-render."""


@dataclass(frozen=True)
class ClipRenderOutcome:
    """Result of cutting and validating a single scene clip."""

    scene_id: str
    output_path: Path
    used_black_filler: bool
    real_clip_rendered: bool
    encoder_used: str
    warnings: list[str]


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


async def download_asset(
    url: str,
    dest_path: Path,
    *,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Path:
    """Download a winning media asset via http(s) or copy a local file:// asset."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)

    if parsed.scheme == "file":
        src_path = Path(unquote(parsed.path))
        if not src_path.exists():
            raise FileNotFoundError(f"Local media asset not found: {src_path}")
        await asyncio.to_thread(shutil.copyfile, src_path, dest_path)
        return dest_path

    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported asset URL scheme: '{parsed.scheme}' in '{url}'.")

    async def _stream_with(client: httpx.AsyncClient) -> None:
        async with client.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            with dest_path.open("wb") as handle:
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    handle.write(chunk)

    if http_client is not None:
        await _stream_with(http_client)
    else:
        async with httpx.AsyncClient(timeout=30.0) as managed_client:
            await _stream_with(managed_client)

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        raise RuntimeError(f"Downloaded media file was empty: {url}")
    return dest_path


async def _run_tracked_subprocess(
    cmd: list[str],
    *,
    low_priority: bool,
    cancel_event: Optional[asyncio.Event] = None,
    register_process: Optional[Callable[[Optional[asyncio.subprocess.Process]], None]] = None,
) -> tuple[int, str, str]:
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("Export cancelled before starting FFmpeg.")

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **build_subprocess_kwargs(low_priority=low_priority),
    )
    if register_process is not None:
        register_process(proc)

    try:
        comm_task = asyncio.create_task(proc.communicate())
        if cancel_event is None:
            stdout_bytes, stderr_bytes = await comm_task
        else:
            cancel_wait = asyncio.create_task(cancel_event.wait())
            done, pending = await asyncio.wait(
                {comm_task, cancel_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_wait in done and cancel_event.is_set():
                if proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()
                comm_task.cancel()
                try:
                    await comm_task
                except BaseException:
                    pass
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
    rc, stdout, stderr = await _run_tracked_subprocess(cmd, low_priority=False)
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
) -> list[str]:
    trim_start = choose_trim_start_sec(clip, scene_duration_sec)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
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
            *encoder_quality_args(encoder),
            "-c:v",
            encoder,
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
) -> list[str]:
    frames = max(2, int(round(scene_duration_sec * fps)))
    # Pre-scale to 2x target aspect ratio, then apply subtle smooth Ken Burns zoom + pan.
    up_w = width * 2
    up_h = height * 2
    vf = (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"setsar=1,"
        f"zoompan=z='min(1.0+0.08*on/{frames},1.08)':"
        f"x='iw/2-(iw/zoom/2)+(on/{frames}-0.5)*iw*0.03':"
        f"y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-frames:v",
        str(frames),
        "-t",
        f"{scene_duration_sec:.3f}",
        "-an",
        *encoder_quality_args(encoder),
        "-c:v",
        encoder,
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
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s={width}x{height}:d={scene_duration_sec:.3f}:r={fps}",
        "-t",
        f"{scene_duration_sec:.3f}",
        *encoder_quality_args(encoder),
        "-c:v",
        encoder,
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
) -> ClipRenderOutcome:
    """Download winning asset (if any), cut/scale/animate with encoder failover, or render black filler."""
    width, height = target_dimensions(video_format, resolution_preset)
    warnings: list[str] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    clip = scene.selected_clip
    if clip is not None:
        asset_url = clip.primary_asset_url()
        ext = Path(urlparse(asset_url).path).suffix.lower()
        if not ext:
            ext = ".jpg" if clip.media_type == "image" else ".mp4"
        raw_input_path = work_dir / f"{scene.id}_raw{ext}"

        download_ok = False
        try:
            await download_asset(asset_url, raw_input_path, http_client=http_client)
            download_ok = True
        except ExportCancelledError:
            raise
        except Exception as exc:
            warnings.append(
                f"Failed to download {clip.id} for {scene.id} ({exc}); falling back to black filler."
            )

        if download_ok:
            for encoder in encoder_session.candidates_for_clip():
                if cancel_event is not None and cancel_event.is_set():
                    raise ExportCancelledError("Export cancelled before encoding.")

                if clip.media_type == "image":
                    cmd = _build_image_command(
                        ffmpeg_bin=ffmpeg_bin,
                        input_path=raw_input_path,
                        output_path=output_path,
                        scene_duration_sec=scene.duration_sec,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=encoder,
                        safe_single_thread=safe_single_thread,
                    )
                else:
                    cmd = _build_video_command(
                        ffmpeg_bin=ffmpeg_bin,
                        input_path=raw_input_path,
                        output_path=output_path,
                        clip=clip,
                        scene_duration_sec=scene.duration_sec,
                        width=width,
                        height=height,
                        fps=fps,
                        encoder=encoder,
                        safe_single_thread=safe_single_thread,
                    )

                try:
                    rc, _stdout, stderr = await _run_tracked_subprocess(
                        cmd,
                        low_priority=True,
                        cancel_event=cancel_event,
                        register_process=register_process,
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
                    return ClipRenderOutcome(
                        scene_id=scene.id,
                        output_path=output_path,
                        used_black_filler=False,
                        real_clip_rendered=True,
                        encoder_used=encoder,
                        warnings=warnings,
                    )
                except ExportCancelledError:
                    raise
                except Exception as exc:
                    dropped = encoder_session.record_failure(encoder)
                    msg = f"Encoder '{encoder}' failed on {scene.id} ({exc})"
                    if dropped:
                        msg += "; dropped for remainder of export session."
                    warnings.append(msg)
                    output_path.unlink(missing_ok=True)

            warnings.append(
                f"All encoders failed for {scene.id}; falling back to black filler."
            )
    else:
        warnings.append(
            f"Scene {scene.id} has no selected clip; rendering black filler."
        )

    # Render black filler fallback.
    last_filler_error: Optional[str] = None
    for encoder in encoder_session.candidates_for_clip():
        filler_cmd = _build_black_filler_command(
            ffmpeg_bin=ffmpeg_bin,
            output_path=output_path,
            scene_duration_sec=scene.duration_sec,
            width=width,
            height=height,
            fps=fps,
            encoder=encoder,
            safe_single_thread=safe_single_thread,
        )
        try:
            rc, _stdout, stderr = await _run_tracked_subprocess(
                filler_cmd,
                low_priority=True,
                cancel_event=cancel_event,
                register_process=register_process,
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
            return ClipRenderOutcome(
                scene_id=scene.id,
                output_path=output_path,
                used_black_filler=True,
                real_clip_rendered=False,
                encoder_used=encoder,
                warnings=warnings,
            )
        except ExportCancelledError:
            raise
        except Exception as exc:
            encoder_session.record_failure(encoder)
            last_filler_error = str(exc)
            output_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to render clip or black filler for {scene.id}: {last_filler_error}"
    )
