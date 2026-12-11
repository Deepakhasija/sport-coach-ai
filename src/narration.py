"""Voice narration — generate TTS audio for coaching segments."""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

TTS_VOICE = "en-US-GuyNeural"  # Natural male coaching voice


def generate_narration_clip(
    text: str,
    output_path: str | Path,
    voice: str = TTS_VOICE,
) -> Path:
    """Generate a TTS audio clip from text using edge-tts.

    Args:
        text: Text to narrate.
        output_path: Path to save the MP3 file.
        voice: Edge TTS voice name.

    Returns:
        Path to the generated audio file.
    """
    import edge_tts

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _generate():
        comm = edge_tts.Communicate(text, voice)
        await comm.save(str(output_path))

    asyncio.run(_generate())
    return output_path


def get_audio_duration_ms(audio_path: str | Path) -> int:
    """Get the duration of an audio file in milliseconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    try:
        return int(float(result.stdout.strip()) * 1000)
    except (ValueError, AttributeError):
        return 3000  # default fallback


def build_narration_script(
    analysis_sport: str,
    analysis_technique: str,
    overall_assessment: str,
    feedback_items: list,
) -> List[dict]:
    """Build the narration script — text for each segment of the coaching video.

    Returns:
        List of dicts with keys: segment, text, feedback_index (optional).
    """
    script = []

    # Intro during full playthrough
    intro = (
        f"Let's analyze your {analysis_sport} {analysis_technique}. "
        f"{overall_assessment}"
    )
    script.append({"segment": "intro", "text": intro})

    severity_rank = {"high": 3, "medium": 2, "low": 1}
    sorted_items = sorted(
        enumerate(feedback_items),
        key=lambda x: (-severity_rank.get(x[1].severity, 0), x[1].timestamp_start_ms),
    )

    for card_num, (orig_idx, item) in enumerate(sorted_items, 1):
        total = len(feedback_items)
        body = item.body_part.replace("_", " ")
        severity = item.severity

        # Title card narration
        title_text = f"Point {card_num} of {total}. {severity} priority. {body}."
        script.append({
            "segment": "title",
            "text": title_text,
            "feedback_index": card_num - 1,
        })

        # Freeze frame narration — issue + suggestion
        freeze_text = f"{item.issue}. {item.suggestion}"
        if item.ideal_angle_range:
            freeze_text += (
                f" Target angle: {item.ideal_angle_range[0]:.0f} to "
                f"{item.ideal_angle_range[1]:.0f} degrees."
            )
        script.append({
            "segment": "freeze",
            "text": freeze_text,
            "feedback_index": card_num - 1,
        })

    # Positive points wrap-up
    if any(True for _ in feedback_items):
        positives = analysis_sport  # just a placeholder, we pass positive_points separately
        script.append({"segment": "outro", "text": ""})

    return script


def generate_all_narration(
    analysis,
    output_dir: str | Path,
) -> dict:
    """Generate all narration audio clips for the coaching video.

    Args:
        analysis: AnalysisResult from Gemini.
        output_dir: Directory to save audio clips.

    Returns:
        Dict mapping segment keys to (audio_path, duration_ms) tuples.
    """
    output_dir = Path(output_dir) / "narration"
    output_dir.mkdir(parents=True, exist_ok=True)

    script = build_narration_script(
        analysis.sport,
        analysis.technique,
        analysis.overall_assessment,
        analysis.feedback,
    )

    audio_clips = {}

    for i, entry in enumerate(script):
        if not entry["text"].strip():
            continue

        segment = entry["segment"]
        fb_idx = entry.get("feedback_index", "")
        key = f"{segment}_{fb_idx}" if fb_idx != "" else segment

        clip_path = output_dir / f"{i:02d}_{key}.mp3"
        print(f"    Generating voice: {key} ({len(entry['text'])} chars)")
        generate_narration_clip(entry["text"], clip_path)

        duration_ms = get_audio_duration_ms(clip_path)
        audio_clips[key] = {
            "path": str(clip_path),
            "duration_ms": duration_ms,
            "text": entry["text"],
        }

    return audio_clips


def merge_audio_to_video(
    video_path: str | Path,
    audio_segments: List[Tuple[float, str]],
    output_path: str | Path,
) -> Path:
    """Merge multiple audio clips at specific timestamps into a video.

    Args:
        video_path: Input video file.
        audio_segments: List of (start_time_seconds, audio_file_path) tuples.
        output_path: Output video file.

    Returns:
        Path to the output file.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not audio_segments:
        import shutil
        shutil.copy2(str(video_path), str(output_path))
        return output_path

    # Build ffmpeg complex filter to mix audio clips at specific times
    inputs = ["-i", str(video_path)]
    filter_parts = []

    for i, (start_s, audio_path) in enumerate(audio_segments):
        inputs.extend(["-i", str(audio_path)])
        # Delay each audio clip to its start time, convert to stereo
        delay_ms = int(start_s * 1000)
        filter_parts.append(
            f"[{i + 1}:a]adelay={delay_ms}|{delay_ms},aformat=sample_rates=44100:channel_layouts=stereo[a{i}]"
        )

    # Mix all delayed audio streams together
    mix_inputs = "".join(f"[a{i}]" for i in range(len(audio_segments)))
    filter_parts.append(
        f"{mix_inputs}amix=inputs={len(audio_segments)}:duration=longest:normalize=0[mixed]"
    )

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "0:v:0",
        "-map", "[mixed]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        print(f"    Warning: ffmpeg audio merge failed: {result.stderr[-200:]}")
        # Fallback: just copy video
        import shutil
        shutil.copy2(str(video_path), str(output_path))

    return output_path
