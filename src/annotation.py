"""Annotation engine — draw technique feedback overlays on video frames."""

from __future__ import annotations

import textwrap
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .analysis import AnalysisResult, FeedbackItem
from .pose_estimation import (
    BODY_PART_LANDMARKS,
    LANDMARK_NAMES,
    POSE_CONNECTIONS,
    Landmark,
    PoseFrame,
    calculate_joint_angle,
)

# Color scheme (BGR format)
COLOR_HIGH_SEVERITY = (0, 0, 255)       # Red
COLOR_MEDIUM_SEVERITY = (0, 165, 255)   # Orange
COLOR_LOW_SEVERITY = (0, 255, 255)      # Yellow
COLOR_POSITIVE = (0, 255, 0)            # Green
COLOR_NEUTRAL = (255, 255, 0)           # Cyan
COLOR_JOINT_DEFAULT = (0, 200, 200)     # Default joint color
COLOR_TEXT_BG = (40, 40, 40)            # Dark gray background for text
COLOR_WHITE = (255, 255, 255)
COLOR_HEADER_BG = (50, 50, 50)
COLOR_CARD_BG = (30, 30, 30)
COLOR_CARD_BORDER = (80, 80, 80)

SEVERITY_COLORS = {
    "high": COLOR_HIGH_SEVERITY,
    "medium": COLOR_MEDIUM_SEVERITY,
    "low": COLOR_LOW_SEVERITY,
}

SEVERITY_LABELS = {
    "high": "HIGH PRIORITY",
    "medium": "MEDIUM PRIORITY",
    "low": "MINOR",
}


# ─── Focused mode helpers (one feedback at a time) ─────────────────


def assign_feedback_segments(
    feedback: List[FeedbackItem],
    total_duration_ms: int,
) -> List[Tuple[int, int, FeedbackItem]]:
    """Divide the video timeline into segments, one per feedback item.

    Each feedback item gets an equal slice of the video so it can be shown
    in isolation with enough screen time to read.

    Returns:
        List of (segment_start_ms, segment_end_ms, FeedbackItem).
    """
    if not feedback:
        return []

    # Sort by severity (high first), then by original timestamp
    severity_rank = {"high": 3, "medium": 2, "low": 1}
    ordered = sorted(
        feedback,
        key=lambda f: (-severity_rank.get(f.severity, 0), f.timestamp_start_ms),
    )

    segment_duration = total_duration_ms / len(ordered)
    segments = []
    for i, item in enumerate(ordered):
        seg_start = int(i * segment_duration)
        seg_end = int((i + 1) * segment_duration)
        segments.append((seg_start, seg_end, item))
    return segments


def get_focused_feedback(
    segments: List[Tuple[int, int, FeedbackItem]],
    timestamp_ms: int,
) -> Optional[FeedbackItem]:
    """Return the single feedback item that owns the given timestamp."""
    for seg_start, seg_end, item in segments:
        if seg_start <= timestamp_ms < seg_end:
            return item
    # Past the last segment — show the last item
    if segments:
        return segments[-1][2]
    return None


def get_segment_index(
    segments: List[Tuple[int, int, FeedbackItem]],
    timestamp_ms: int,
) -> int:
    """Return the 0-based index of the segment owning this timestamp."""
    for i, (seg_start, seg_end, _) in enumerate(segments):
        if seg_start <= timestamp_ms < seg_end:
            return i
    return len(segments) - 1 if segments else 0


# ─── Drawing primitives ────────────────────────────────────────────


def _draw_text_with_bg(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.5,
    color: Tuple[int, int, int] = COLOR_WHITE,
    bg_color: Tuple[int, int, int] = COLOR_TEXT_BG,
    thickness: int = 1,
    padding: int = 6,
) -> int:
    """Draw text with a background rectangle. Returns the text height used."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position
    h, w = frame.shape[:2]
    x = max(padding, min(x, w - text_w - padding))
    y = max(text_h + padding, min(y, h - padding))

    cv2.rectangle(
        frame,
        (x - padding, y - text_h - padding),
        (x + text_w + padding, y + baseline + padding),
        bg_color,
        -1,
    )
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    return text_h + baseline + 2 * padding


def _wrap_text(text: str, max_chars: int = 50) -> List[str]:
    """Wrap text into lines that fit a given character width."""
    return textwrap.wrap(text, width=max_chars)


# ─── Skeleton drawing ──────────────────────────────────────────────


def _get_landmark_severity_map(
    feedback_item: Optional[FeedbackItem],
) -> Dict[int, str]:
    """Map landmark indices to severity for a single feedback item."""
    if feedback_item is None:
        return {}
    return {idx: feedback_item.severity for idx in feedback_item.landmark_indices}


def _draw_skeleton_with_feedback(
    frame: np.ndarray,
    landmarks: List[Landmark],
    landmark_severity: Dict[int, str],
    line_thickness: int = 2,
    joint_radius: int = 5,
) -> None:
    """Draw the pose skeleton — highlighted landmarks use severity color, rest are neutral."""
    h, w = frame.shape[:2]

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        lm_start = landmarks[start_idx]
        lm_end = landmarks[end_idx]
        if lm_start.visibility < 0.5 or lm_end.visibility < 0.5:
            continue

        sev_start = landmark_severity.get(start_idx)
        sev_end = landmark_severity.get(end_idx)
        if sev_start:
            color = SEVERITY_COLORS.get(sev_start, COLOR_NEUTRAL)
            thick = line_thickness + 1  # thicker for highlighted
        elif sev_end:
            color = SEVERITY_COLORS.get(sev_end, COLOR_NEUTRAL)
            thick = line_thickness + 1
        else:
            color = COLOR_NEUTRAL
            thick = line_thickness

        pt1 = (int(lm_start.x * w), int(lm_start.y * h))
        pt2 = (int(lm_end.x * w), int(lm_end.y * h))
        cv2.line(frame, pt1, pt2, color, thick, cv2.LINE_AA)

    for idx, lm in enumerate(landmarks):
        if lm.visibility < 0.5:
            continue
        sev = landmark_severity.get(idx)
        color = SEVERITY_COLORS.get(sev, COLOR_JOINT_DEFAULT) if sev else COLOR_JOINT_DEFAULT
        radius = joint_radius + 2 if sev else joint_radius
        pt = (int(lm.x * w), int(lm.y * h))
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, radius, COLOR_WHITE, 1, cv2.LINE_AA)


def _draw_angle_indicator(
    frame: np.ndarray,
    landmarks: List[Landmark],
    indices: List[int],
    ideal_range: Optional[List[float]],
    severity: str,
) -> None:
    """Draw angle measurement at a joint if 3 landmark indices are given."""
    if len(indices) != 3:
        return
    h, w = frame.shape[:2]
    idx_a, idx_b, idx_c = indices
    if idx_a >= len(landmarks) or idx_b >= len(landmarks) or idx_c >= len(landmarks):
        return
    lm_a, lm_b, lm_c = landmarks[idx_a], landmarks[idx_b], landmarks[idx_c]
    if lm_a.visibility < 0.5 or lm_b.visibility < 0.5 or lm_c.visibility < 0.5:
        return

    angle = calculate_joint_angle(lm_a, lm_b, lm_c)
    joint_x = int(lm_b.x * w)
    joint_y = int(lm_b.y * h)

    angle_text = f"{angle:.0f}\u00b0"
    if ideal_range:
        angle_text += f" (ideal: {ideal_range[0]:.0f}-{ideal_range[1]:.0f}\u00b0)"

    color = SEVERITY_COLORS.get(severity, COLOR_WHITE)
    _draw_text_with_bg(frame, angle_text, (joint_x + 12, joint_y - 12),
                       font_scale=0.5, color=color, thickness=1)

    # Arc indicator
    arc_radius = 25
    pt_a = np.array([lm_a.x * w, lm_a.y * h])
    pt_b = np.array([joint_x, joint_y])
    pt_c = np.array([lm_c.x * w, lm_c.y * h])
    start_angle = np.degrees(np.arctan2(-(pt_a - pt_b)[1], (pt_a - pt_b)[0]))
    end_angle = np.degrees(np.arctan2(-(pt_c - pt_b)[1], (pt_c - pt_b)[0]))
    cv2.ellipse(frame, (joint_x, joint_y), (arc_radius, arc_radius),
                0, int(-start_angle), int(-end_angle), color, 2, cv2.LINE_AA)


# ─── Explanation card (freeze frame overlay) ───────────────────────


def draw_explanation_card(
    frame: np.ndarray,
    item: FeedbackItem,
    card_number: int,
    total_cards: int,
    analysis: AnalysisResult,
) -> np.ndarray:
    """Draw a large, readable explanation card over the right half of a frame.

    Used during freeze-frame pauses so the viewer has time to read.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    # Card dimensions — right 45% of frame, centered vertically
    card_w = int(w * 0.44)
    card_h = int(h * 0.80)
    card_x = w - card_w - 15
    card_y = (h - card_h) // 2

    # Semi-transparent card background
    overlay = out.copy()
    cv2.rectangle(overlay, (card_x, card_y), (card_x + card_w, card_y + card_h),
                  COLOR_CARD_BG, -1)
    cv2.addWeighted(overlay, 0.88, out, 0.12, 0, out)

    # Border
    cv2.rectangle(out, (card_x, card_y), (card_x + card_w, card_y + card_h),
                  COLOR_CARD_BORDER, 2)

    # Content positioning
    margin = 16
    cx = card_x + margin
    cy = card_y + margin
    max_text_w = card_w - 2 * margin
    max_chars = max(20, max_text_w // 10)  # rough estimate

    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Card number & severity badge ──
    sev_color = SEVERITY_COLORS.get(item.severity, COLOR_WHITE)
    sev_label = SEVERITY_LABELS.get(item.severity, item.severity.upper())
    badge_text = f"[{card_number}/{total_cards}]  {sev_label}"
    cv2.putText(out, badge_text, (cx, cy + 18), font, 0.55, sev_color, 2, cv2.LINE_AA)
    cy += 36

    # ── Body part ──
    body_label = item.body_part.replace("_", " ").title()
    cv2.putText(out, body_label, (cx, cy + 16), font, 0.6, COLOR_WHITE, 2, cv2.LINE_AA)
    cy += 32

    # Thin separator
    cv2.line(out, (cx, cy), (cx + card_w - 2 * margin, cy), COLOR_CARD_BORDER, 1)
    cy += 14

    # ── Issue ──
    cv2.putText(out, "Issue:", (cx, cy + 14), font, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
    cy += 22
    for line in _wrap_text(item.issue, max_chars):
        cv2.putText(out, line, (cx + 4, cy + 14), font, 0.46, sev_color, 1, cv2.LINE_AA)
        cy += 20
    cy += 10

    # ── Suggestion ──
    cv2.putText(out, "How to fix:", (cx, cy + 14), font, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
    cy += 22
    for line in _wrap_text(item.suggestion, max_chars):
        cv2.putText(out, line, (cx + 4, cy + 14), font, 0.46, COLOR_POSITIVE, 1, cv2.LINE_AA)
        cy += 20
    cy += 10

    # ── Angle info ──
    if item.ideal_angle_range and len(item.landmark_indices) == 3:
        angle_text = f"Target angle: {item.ideal_angle_range[0]:.0f}\u00b0 - {item.ideal_angle_range[1]:.0f}\u00b0"
        cv2.putText(out, angle_text, (cx, cy + 14), font, 0.46, COLOR_WHITE, 1, cv2.LINE_AA)
        cy += 24

    return out


# ─── Header and legend ─────────────────────────────────────────────


def _draw_header(
    frame: np.ndarray,
    analysis: AnalysisResult,
    focused_item: Optional[FeedbackItem],
    segment_idx: int,
    total_segments: int,
) -> None:
    """Draw a header bar with sport/technique and current feedback indicator."""
    h, w = frame.shape[:2]
    header_height = 38

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, header_height), COLOR_HEADER_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Sport and technique
    header_text = f"{analysis.sport.upper()} | {analysis.technique.title()}"
    cv2.putText(frame, header_text, (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1, cv2.LINE_AA)

    # Progress indicator
    if total_segments > 0 and focused_item:
        sev_color = SEVERITY_COLORS.get(focused_item.severity, COLOR_WHITE)
        progress = f"Point {segment_idx + 1}/{total_segments}"
        cv2.putText(frame, progress, (w - 160, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, sev_color, 1, cv2.LINE_AA)


def _draw_legend(frame: np.ndarray) -> None:
    """Draw a compact severity legend in the bottom-right corner."""
    h, w = frame.shape[:2]
    legend_items = [
        ("Needs work", COLOR_HIGH_SEVERITY),
        ("Improve", COLOR_MEDIUM_SEVERITY),
        ("Good", COLOR_POSITIVE),
    ]
    start_y = h - 14 - (len(legend_items) * 22)
    start_x = w - 125

    cv2.rectangle(frame, (start_x - 8, start_y - 8), (w - 5, h - 5), COLOR_HEADER_BG, -1)
    for i, (label, color) in enumerate(legend_items):
        y = start_y + i * 22
        cv2.circle(frame, (start_x + 6, y + 6), 5, color, -1)
        cv2.putText(frame, label, (start_x + 18, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_WHITE, 1, cv2.LINE_AA)


# ─── Focused-mode annotation (one item at a time) ─────────────────


def annotate_frame_focused(
    frame: np.ndarray,
    pose_frame: Optional[PoseFrame],
    analysis: AnalysisResult,
    focused_item: Optional[FeedbackItem],
    segment_idx: int,
    total_segments: int,
) -> np.ndarray:
    """Annotate a frame highlighting only ONE feedback item at a time.

    This replaces the old annotate_frame for the improved pipeline.
    """
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    if pose_frame is None or not pose_frame.pose_detected or pose_frame.landmarks is None:
        _draw_text_with_bg(annotated, "No pose detected", (w // 2 - 80, h // 2),
                           font_scale=0.7, color=(150, 150, 150))
        _draw_header(annotated, analysis, None, segment_idx, total_segments)
        return annotated

    landmarks = pose_frame.landmarks
    landmark_severity = _get_landmark_severity_map(focused_item)

    # 1. Skeleton with only the focused item highlighted
    _draw_skeleton_with_feedback(annotated, landmarks, landmark_severity)

    # 2. Angle indicator for the focused item
    if focused_item and len(focused_item.landmark_indices) == 3:
        _draw_angle_indicator(annotated, landmarks, focused_item.landmark_indices,
                              focused_item.ideal_angle_range, focused_item.severity)

    # 3. Single focused label near the body part (larger text)
    if focused_item and focused_item.landmark_indices:
        valid_pts = []
        for idx in focused_item.landmark_indices:
            if idx < len(landmarks) and landmarks[idx].visibility >= 0.5:
                valid_pts.append((int(landmarks[idx].x * w), int(landmarks[idx].y * h)))
        if valid_pts:
            cx = sum(p[0] for p in valid_pts) // len(valid_pts)
            cy = sum(p[1] for p in valid_pts) // len(valid_pts)
            # Short label near the body part
            short_issue = focused_item.issue
            if len(short_issue) > 35:
                short_issue = short_issue[:32] + "..."
            sev_color = SEVERITY_COLORS.get(focused_item.severity, COLOR_WHITE)
            _draw_text_with_bg(annotated, short_issue, (cx + 15, cy - 20),
                               font_scale=0.5, color=sev_color, thickness=1)

    # 4. Header
    _draw_header(annotated, analysis, focused_item, segment_idx, total_segments)

    # 5. Legend
    _draw_legend(annotated)

    return annotated


# ─── Summary bar (bottom of side-by-side) ──────────────────────────


def draw_feedback_summary_bar(
    frame: np.ndarray,
    focused_item: Optional[FeedbackItem],
    segment_idx: int,
    total_segments: int,
    bar_height: int = 55,
) -> np.ndarray:
    """Bottom bar showing the current focused feedback's suggestion."""
    h, w = frame.shape[:2]
    bar = np.full((bar_height, w, 3), COLOR_HEADER_BG, dtype=np.uint8)

    if focused_item:
        color = SEVERITY_COLORS.get(focused_item.severity, COLOR_WHITE)

        # Severity dot
        cv2.circle(bar, (20, bar_height // 2), 8, color, -1)

        # Body part + issue
        body = focused_item.body_part.replace("_", " ").title()
        text = f"{body}: {focused_item.issue}"
        if len(text) > 70:
            text = text[:67] + "..."
        cv2.putText(bar, text, (40, bar_height // 2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1, cv2.LINE_AA)

        # Suggestion
        tip = focused_item.suggestion
        if len(tip) > 70:
            tip = tip[:67] + "..."
        cv2.putText(bar, f"Fix: {tip}", (40, bar_height // 2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_POSITIVE, 1, cv2.LINE_AA)
    else:
        cv2.putText(bar, "Analyzing technique...", (20, bar_height // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)

    return np.vstack([frame, bar])


# ─── Legacy function kept for compatibility ────────────────────────

def annotate_frame(
    frame: np.ndarray,
    pose_frame: Optional[PoseFrame],
    analysis: AnalysisResult,
    timestamp_ms: int,
) -> np.ndarray:
    """Legacy: annotate with ALL feedback at once. Use annotate_frame_focused instead."""
    return annotate_frame_focused(
        frame, pose_frame, analysis,
        focused_item=None, segment_idx=0, total_segments=0,
    )
