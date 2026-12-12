"""Video I/O utilities — load, validate, extract frames, and save videos."""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
MIN_DURATION_S = 5
MAX_DURATION_S = 60
MIN_RESOLUTION = 240  # minimum height in pixels


@dataclass
class VideoMetadata:
    """Metadata extracted from an input video file."""
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_s: float
    codec: str


def load_video(path: str | Path) -> Tuple[cv2.VideoCapture, VideoMetadata]:
    """Open a video file and return a VideoCapture handle plus metadata.

    Args:
        path: Path to the video file.

    Returns:
        Tuple of (VideoCapture, VideoMetadata).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If OpenCV cannot open the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4))

    duration_s = frame_count / fps if fps > 0 else 0.0

    meta = VideoMetadata(
        path=str(path),
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_s=duration_s,
        codec=codec,
    )
    return cap, meta


def validate_video(meta: VideoMetadata) -> List[str]:
    """Validate video metadata against pipeline requirements.

    Returns:
        List of validation error messages (empty means valid).
    """
    errors: List[str] = []

    if meta.duration_s < MIN_DURATION_S:
        errors.append(
            f"Video too short: {meta.duration_s:.1f}s (min {MIN_DURATION_S}s)"
        )
    if meta.duration_s > MAX_DURATION_S:
        errors.append(
            f"Video too long: {meta.duration_s:.1f}s (max {MAX_DURATION_S}s)"
        )
    if meta.height < MIN_RESOLUTION:
        errors.append(
            f"Resolution too low: {meta.height}p (min {MIN_RESOLUTION}p)"
        )
    if meta.fps <= 0:
        errors.append("Could not determine video FPS")

    return errors


def extract_frames(
    cap: cv2.VideoCapture,
    meta: VideoMetadata,
    sample_fps: float = 10.0,
) -> List[Tuple[int, np.ndarray]]:
    """Extract frames from a video at a consistent sample rate.

    Args:
        cap: OpenCV VideoCapture (will be rewound to start).
        meta: Video metadata from load_video.
        sample_fps: Desired sampling rate in frames per second.

    Returns:
        List of (timestamp_ms, frame_bgr) tuples.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Calculate which source frames to grab
    source_fps = meta.fps
    if sample_fps >= source_fps:
        # Sample every frame
        frame_interval = 1
    else:
        frame_interval = int(round(source_fps / sample_fps))

    frames: List[Tuple[int, np.ndarray]] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp_ms = int((frame_idx / source_fps) * 1000)
            frames.append((timestamp_ms, frame))

        frame_idx += 1

    return frames


def save_video(
    frames: List[Tuple[int, np.ndarray]],
    output_path: str | Path,
    fps: float = 10.0,
) -> Path:
    """Encode a list of frames into an MP4 video file.

    Args:
        frames: List of (timestamp_ms, frame_bgr) tuples.
        output_path: Destination file path.
        fps: Output frame rate.

    Returns:
        Path to the saved video file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not frames:
        raise ValueError("No frames to save")

    h, w = frames[0][1].shape[:2]

    # Try H.264 first (works on macOS), fall back to mp4v (works everywhere)
    for codec in ["avc1", "mp4v"]:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        if writer.isOpened():
            break
        writer.release()

    for _, frame in frames:
        writer.write(frame)

    writer.release()
    return output_path


def compose_side_by_side(
    left_frames: List[Tuple[int, np.ndarray]],
    right_frames: List[Tuple[int, np.ndarray]],
    divider_width: int = 4,
    divider_color: Tuple[int, int, int] = (255, 255, 255),
) -> List[Tuple[int, np.ndarray]]:
    """Compose two frame lists side-by-side with a divider.

    Both lists must have the same number of frames and matching dimensions.

    Args:
        left_frames: Original video frames.
        right_frames: Annotated video frames.
        divider_width: Width of the vertical divider in pixels.
        divider_color: BGR color for the divider.

    Returns:
        List of (timestamp_ms, composed_frame) tuples.
    """
    if len(left_frames) != len(right_frames):
        raise ValueError(
            f"Frame count mismatch: left={len(left_frames)}, right={len(right_frames)}"
        )

    composed: List[Tuple[int, np.ndarray]] = []

    for (ts, left), (_, right) in zip(left_frames, right_frames):
        # Ensure same height
        lh, lw = left.shape[:2]
        rh, rw = right.shape[:2]
        target_h = max(lh, rh)

        if lh != target_h:
            left = cv2.resize(left, (lw, target_h))
        if rh != target_h:
            right = cv2.resize(right, (rw, target_h))

        # Create divider
        divider = np.full((target_h, divider_width, 3), divider_color, dtype=np.uint8)

        # Concatenate horizontally
        combined = np.hstack([left, divider, right])
        composed.append((ts, combined))

    return composed


def add_audio_to_video(
    video_path: str | Path,
    audio_source_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Copy audio from the original video to the output video using ffmpeg.

    Args:
        video_path: Path to the video without audio (or with unwanted audio).
        audio_source_path: Path to the original video to take audio from.
        output_path: Destination for the final video with audio.

    Returns:
        Path to the output file.
    """
    import shutil
    import subprocess

    output_path = Path(output_path)

    # Check if ffmpeg is available
    try:
        subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, check=True,
            stdin=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        # ffmpeg not installed — just copy the video without audio
        shutil.copy2(str(video_path), str(output_path))
        return output_path

    # Use ffmpeg to merge video and audio
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_source_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        # If ffmpeg fails (e.g., no audio track), just copy the video as-is
        shutil.copy2(str(video_path), str(output_path))

    return output_path
