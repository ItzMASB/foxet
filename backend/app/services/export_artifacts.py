"""Editor export artifacts: word-synced captions.srt, FCPXML timeline, and CREDITS.txt."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional

from app.models.timeline import MediaClip, Timeline


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_captions_srt(timeline: Timeline, output_path: Path) -> Path:
    """Write word-synced SRT captions covering every scene."""
    cues: list[tuple[float, float, str]] = []

    for scene in timeline.scenes:
        if scene.words:
            chunk: list[str] = []
            chunk_start: float = scene.words[0].start_sec
            chunk_end: float = scene.words[0].end_sec

            for idx, word in enumerate(scene.words):
                token = word.word.strip()
                if not token:
                    continue
                if not chunk:
                    chunk_start = word.start_sec
                chunk.append(token)
                chunk_end = max(chunk_start + 0.1, word.end_sec)

                is_last = idx == len(scene.words) - 1
                span = chunk_end - chunk_start
                if (
                    is_last
                    or len(chunk) >= 6
                    or span >= 3.2
                    or token.endswith((".", "!", "?"))
                ):
                    cues.append((chunk_start, chunk_end, " ".join(chunk)))
                    chunk = []
        elif scene.spoken_line.strip():
            cues.append((scene.start_sec, scene.end_sec, scene.spoken_line.strip()))

    lines: list[str] = []
    for index, (start_sec, end_sec, text) in enumerate(cues, start=1):
        safe_end = max(end_sec, start_sec + 0.08)
        lines.append(
            f"{index}\n"
            f"{_format_srt_timestamp(start_sec)} --> {_format_srt_timestamp(safe_end)}\n"
            f"{text}\n"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _fcpxml_time(seconds: float, fps: int) -> str:
    frames = max(0, int(round(seconds * fps)))
    if frames == 0:
        return "0s"
    frac = Fraction(frames, fps)
    return f"{frac.numerator}/{frac.denominator}s"


def write_timeline_fcpxml(
    timeline: Timeline,
    clip_filenames: list[str],
    audio_filename: str,
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: int,
) -> Path:
    """Write an FCPXML v1.10 timeline importable into DaVinci Resolve and Premiere Pro."""
    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")

    frame_dur = f"1/{fps}s"
    fmt_id = "r1"
    ET.SubElement(
        resources,
        "format",
        id=fmt_id,
        name=f"FFVideoFormat{height}p{fps}",
        frameDuration=frame_dur,
        width=str(width),
        height=str(height),
    )

    audio_asset_id = "r_audio"
    audio_dur = _fcpxml_time(timeline.project.audio.duration_sec, fps)
    audio_display_name = Path(audio_filename).name
    audio_asset = ET.SubElement(
        resources,
        "asset",
        id=audio_asset_id,
        name=audio_display_name,
        start="0s",
        duration=audio_dur,
        hasAudio="1",
        audioSources="1",
        audioChannels="2",
    )
    ET.SubElement(audio_asset, "media-rep", kind="original-media", src=f"./{audio_filename}")

    clip_asset_ids: list[str] = []
    for idx, (scene, clip_name) in enumerate(zip(timeline.scenes, clip_filenames), start=2):
        rid = f"r{idx}"
        clip_asset_ids.append(rid)
        dur_str = _fcpxml_time(scene.duration_sec, fps)
        clip_display_name = Path(clip_name).name
        asset_el = ET.SubElement(
            resources,
            "asset",
            id=rid,
            name=clip_display_name,
            start="0s",
            duration=dur_str,
            hasVideo="1",
            format=fmt_id,
        )
        ET.SubElement(asset_el, "media-rep", kind="original-media", src=f"./{clip_name}")

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name="Foxet Export")
    project = ET.SubElement(event, "project", name=timeline.project.name)
    total_dur = _fcpxml_time(
        sum(scene.duration_sec for scene in timeline.scenes) or timeline.project.audio.duration_sec,
        fps,
    )
    sequence = ET.SubElement(
        project,
        "sequence",
        format=fmt_id,
        duration=total_dur,
        tcStart="0s",
        tcFormat="NDF",
    )
    spine = ET.SubElement(sequence, "spine")

    offset_sec = 0.0
    for idx, (scene, clip_name, rid) in enumerate(
        zip(timeline.scenes, clip_filenames, clip_asset_ids)
    ):
        dur_str = _fcpxml_time(scene.duration_sec, fps)
        clip_display_name = Path(clip_name).name
        clip_el = ET.SubElement(
            spine,
            "asset-clip",
            ref=rid,
            offset=_fcpxml_time(offset_sec, fps),
            name=clip_display_name,
            start="0s",
            duration=dur_str,
            format=fmt_id,
        )
        if idx == 0:
            ET.SubElement(
                clip_el,
                "asset-clip",
                ref=audio_asset_id,
                lane="-1",
                offset="0s",
                name=audio_display_name,
                start="0s",
                duration=audio_dur,
                role="dialogue",
            )
        offset_sec += scene.duration_sec

    tree = ET.ElementTree(fcpxml)
    ET.indent(tree, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def write_credits_txt(
    timeline: Timeline,
    clip_filenames: list[str],
    filler_scene_ids: Iterable[str],
    output_path: Path,
    *,
    used_clips_by_scene_id: Optional[dict[str, Optional[MediaClip]]] = None,
) -> Path:
    """Write CREDITS.txt listing creator, source URL, and license for every used clip."""
    filler_set = set(filler_scene_ids)
    lines: list[str] = [
        f"Foxet Export Credits — {timeline.project.name} ({timeline.project.id})",
        f"Schema Version: {timeline.schema_version}",
        "=" * 72,
        "",
    ]

    coverr_used = False
    pexels_used = False
    unsplash_used = False
    for scene, clip_name in zip(timeline.scenes, clip_filenames):
        header = (
            f"[{clip_name}] {scene.id} "
            f"({scene.start_sec:.2f}s - {scene.end_sec:.2f}s)"
        )
        lines.append(header)
        resolved_clip = (
            used_clips_by_scene_id.get(scene.id, scene.selected_clip)
            if used_clips_by_scene_id is not None
            else scene.selected_clip
        )
        resolved_attr = (
            resolved_clip.attribution
            if resolved_clip is not None
            else scene.source_attribution
        )
        if scene.id in filler_set or resolved_clip is None or resolved_attr is None:
            lines.append("  Media: Black filler fallback (no external clip used)")
        else:
            if resolved_clip.provider == "coverr":
                coverr_used = True
            elif resolved_clip.provider == "pexels":
                pexels_used = True
            elif resolved_clip.provider == "unsplash":
                unsplash_used = True
            lines.append(f"  Media ID: {resolved_clip.id} ({resolved_clip.media_type})")
            lines.append(f"  Creator:  {resolved_attr.creator_name}")
            lines.append(f"  Provider: {resolved_attr.provider}")
            lines.append(f"  License:  {resolved_attr.license}")
            lines.append(f"  Source:   {resolved_attr.source_url}")
        lines.append("")

    footer_notes: list[str] = []
    if coverr_used:
        footer_notes.append("Videos by Coverr (coverr.co)")
    if pexels_used:
        footer_notes.append("Photos and Videos by Pexels (pexels.com)")
    if unsplash_used:
        footer_notes.append("Photos by Unsplash (unsplash.com)")
    if footer_notes:
        lines.extend(["-" * 72, *footer_notes, ""])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
