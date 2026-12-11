"""MediaPipe Pose Landmarker integration for body landmark detection."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# MediaPipe pose landmark connections for drawing the skeleton
# (start_index, end_index) pairs
POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# Human-readable landmark names
LANDMARK_NAMES = {
    0: "nose", 1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear", 9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}

# Reverse lookup: name → index
LANDMARK_INDEX = {v: k for k, v in LANDMARK_NAMES.items()}

# Body part → landmark indices mapping (for Gemini feedback)
BODY_PART_LANDMARKS = {
    "left_shoulder": [11],
    "right_shoulder": [12],
    "left_elbow": [11, 13, 15],
    "right_elbow": [12, 14, 16],
    "left_wrist": [15],
    "right_wrist": [16],
    "left_hip": [23],
    "right_hip": [24],
    "left_knee": [23, 25, 27],
    "right_knee": [24, 26, 28],
    "left_ankle": [27],
    "right_ankle": [28],
    "torso": [11, 12, 23, 24],
    "left_arm": [11, 13, 15],
    "right_arm": [12, 14, 16],
    "left_leg": [23, 25, 27],
    "right_leg": [24, 26, 28],
}


@dataclass
class Landmark:
    """A single pose landmark with 3D coordinates."""
    x: float  # Normalized [0, 1] from left edge
    y: float  # Normalized [0, 1] from top edge
    z: float  # Depth relative to hip midpoint
    visibility: float  # Confidence [0, 1]


@dataclass
class PoseFrame:
    """Pose estimation result for a single frame."""
    timestamp_ms: int
    landmarks: Optional[List[Landmark]]  # None if no pose detected
    pose_detected: bool


def _get_model_path() -> str:
    """Get the path to the MediaPipe pose landmarker model.

    Downloads the model if not already cached locally.
    """
    model_dir = Path(__file__).parent.parent / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "pose_landmarker_lite.task"

    if not model_path.exists():
        import urllib.request
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/"
            "pose_landmarker_lite.task"
        )
        print(f"Downloading pose landmarker model to {model_path}...")
        urllib.request.urlretrieve(url, str(model_path))
        print("Model downloaded.")

    return str(model_path)


def init_pose_landmarker() -> PoseLandmarker:
    """Initialize MediaPipe PoseLandmarker with the lite model in VIDEO mode.

    Returns:
        A ready-to-use PoseLandmarker instance.
    """
    model_path = _get_model_path()

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=model_path,
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options)


def estimate_poses(
    landmarker: PoseLandmarker,
    frames: List[Tuple[int, np.ndarray]],
) -> List[PoseFrame]:
    """Run pose estimation on a list of video frames.

    Args:
        landmarker: Initialized PoseLandmarker.
        frames: List of (timestamp_ms, frame_bgr) tuples.

    Returns:
        List of PoseFrame results, one per input frame.
    """
    results: List[PoseFrame] = []

    for timestamp_ms, frame_bgr in frames:
        # MediaPipe expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            landmarks = [
                Landmark(
                    x=lm.x,
                    y=lm.y,
                    z=lm.z,
                    visibility=lm.visibility if lm.visibility else 0.0,
                )
                for lm in result.pose_landmarks[0]
            ]
            results.append(PoseFrame(
                timestamp_ms=timestamp_ms,
                landmarks=landmarks,
                pose_detected=True,
            ))
        else:
            results.append(PoseFrame(
                timestamp_ms=timestamp_ms,
                landmarks=None,
                pose_detected=False,
            ))

    return results


def calculate_joint_angle(
    landmark_a: Landmark,
    landmark_b: Landmark,
    landmark_c: Landmark,
) -> float:
    """Calculate the angle at joint B formed by landmarks A-B-C.

    Args:
        landmark_a: First landmark (e.g., shoulder).
        landmark_b: Middle landmark / joint (e.g., elbow).
        landmark_c: Third landmark (e.g., wrist).

    Returns:
        Angle in degrees [0, 180].
    """
    a = np.array([landmark_a.x, landmark_a.y])
    b = np.array([landmark_b.x, landmark_b.y])
    c = np.array([landmark_c.x, landmark_c.y])

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosine = np.clip(cosine, -1.0, 1.0)
    angle = math.degrees(math.acos(cosine))
    return angle


def draw_skeleton(
    frame: np.ndarray,
    landmarks: List[Landmark],
    line_color: Tuple[int, int, int] = (255, 255, 0),  # Cyan in BGR
    joint_color: Tuple[int, int, int] = (0, 255, 255),  # Yellow in BGR
    line_thickness: int = 2,
    joint_radius: int = 4,
) -> np.ndarray:
    """Draw pose skeleton on a frame.

    Args:
        frame: BGR image to draw on (modified in place and returned).
        landmarks: List of 33 Landmark objects.
        line_color: BGR color for connection lines.
        joint_color: BGR color for joint circles.
        line_thickness: Thickness of connection lines.
        joint_radius: Radius of joint circles.

    Returns:
        The frame with skeleton drawn.
    """
    h, w = frame.shape[:2]

    # Draw connections
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue

        lm_start = landmarks[start_idx]
        lm_end = landmarks[end_idx]

        # Skip low-visibility landmarks
        if lm_start.visibility < 0.5 or lm_end.visibility < 0.5:
            continue

        pt1 = (int(lm_start.x * w), int(lm_start.y * h))
        pt2 = (int(lm_end.x * w), int(lm_end.y * h))
        cv2.line(frame, pt1, pt2, line_color, line_thickness)

    # Draw joints
    for lm in landmarks:
        if lm.visibility < 0.5:
            continue
        pt = (int(lm.x * w), int(lm.y * h))
        cv2.circle(frame, pt, joint_radius, joint_color, -1)

    return frame


def save_pose_data(pose_frames: List[PoseFrame], output_path: str | Path) -> Path:
    """Save pose estimation data as JSON for debugging.

    Args:
        pose_frames: List of PoseFrame results.
        output_path: Destination JSON file.

    Returns:
        Path to the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = []
    for pf in pose_frames:
        entry = {
            "timestamp_ms": pf.timestamp_ms,
            "pose_detected": pf.pose_detected,
        }
        if pf.landmarks:
            entry["landmarks"] = [asdict(lm) for lm in pf.landmarks]
        data.append(entry)

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    return output_path
