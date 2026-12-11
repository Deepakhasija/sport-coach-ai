"""End-to-end pipeline orchestrator — video in, annotated video + report out."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .analysis import (
    AnalysisResult,
    FeedbackItem,
    analyze_technique,
    generate_text_report,
    init_gemini_client,
    save_analysis,
    upload_video,
)
from .annotation import (
    annotate_frame_focused,
    draw_explanation_card,
    draw_feedback_summary_bar,
    SEVERITY_COLORS,
    COLOR_WHITE,
    COLOR_HEADER_BG,
    COLOR_POSITIVE,
    SEVERITY_LABELS,
)
from .narration import generate_all_narration, merge_audio_to_video
from .pose_estimation import (
    PoseFrame,
    estimate_poses,
    init_pose_landmarker,
    save_pose_data,
)
from .video_io import (
    add_audio_to_video,
    compose_side_by_side,
    extract_frames,
    load_video,
    save_video,
    validate_video,
)


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path = "output",
    sport_hint: Optional[str] = None,
    sample_fps: float = 10.0,
    playback_speed: float = 0.4,
    freeze_duration_s: float = 3.0,
    narrate: bool = True,
    save_debug: bool = True,
) -> dict:
    """Run the full analysis pipeline on an input video.

    Args:
        input_path: Path to the input video file.
        output_dir: Directory to save all outputs.
        sport_hint: Optional sport hint ("badminton", "cricket", or None).
        sample_fps: Frame sampling rate for pose estimation.
        playback_speed: Output speed multiplier (0.4 = 40% speed / 2.5x slower).
        freeze_duration_s: Minimum seconds for freeze (extended if narration is longer).
        narrate: Whether to add voice narration.
        save_debug: Whether to save intermediate debug files.

    Returns:
        Dict with paths to output files and the analysis result.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_start = time.time()

    # ─── Step 1: Load and validate video ───────────────────────────
    print("\n[1/7] Loading video...")
    cap, meta = load_video(input_path)
    errors = validate_video(meta)
    if errors:
        raise ValueError(f"Video validation failed:\n  " + "\n  ".join(errors))

    print(f"  Video: {meta.width}x{meta.height} @ {meta.fps:.1f}fps, {meta.duration_s:.1f}s")

    # ─── Step 2: Extract frames ────────────────────────────────────
    print(f"\n[2/7] Extracting frames at {sample_fps} fps...")
    frames = extract_frames(cap, meta, sample_fps=sample_fps)
    cap.release()
    print(f"  Extracted {len(frames)} frames")

    # ─── Step 3: Pose estimation ───────────────────────────────────
    print("\n[3/7] Running pose estimation (MediaPipe)...")
    pose_start = time.time()
    landmarker = init_pose_landmarker()
    pose_frames = estimate_poses(landmarker, frames)
    landmarker.close()

    detected_count = sum(1 for pf in pose_frames if pf.pose_detected)
    pose_time = time.time() - pose_start
    print(f"  Pose detected in {detected_count}/{len(pose_frames)} frames ({pose_time:.1f}s)")

    if save_debug:
        save_pose_data(pose_frames, output_dir / "pose_data.json")

    # ─── Step 4: Gemini analysis ───────────────────────────────────
    print("\n[4/7] Analyzing technique (Gemini API)...")
    gemini_start = time.time()
    client = init_gemini_client()
    video_file = upload_video(client, input_path)
    analysis = analyze_technique(client, video_file, sport_hint=sport_hint)
    gemini_time = time.time() - gemini_start
    print(f"  Sport: {analysis.sport}")
    print(f"  Technique: {analysis.technique}")
    print(f"  Feedback items: {len(analysis.feedback)}")
    print(f"  Analysis time: {gemini_time:.1f}s")

    if save_debug:
        save_analysis(analysis, output_dir / "analysis.json")

    # ─── Step 5: Generate voice narration ──────────────────────────
    audio_clips = {}
    if narrate:
        print("\n[5/7] Generating voice narration...")
        narr_start = time.time()
        audio_clips = generate_all_narration(analysis, output_dir)
        narr_time = time.time() - narr_start
        print(f"  Generated {len(audio_clips)} audio clips ({narr_time:.1f}s)")
    else:
        print("\n[5/7] Skipping narration (--no-voice)")

    # ─── Step 6 & 7: Build coaching video ──────────────────────────
    print("\n[6/7] Building coaching video...")
    output_fps = sample_fps * playback_speed
    print(f"  Playback speed: {playback_speed}x (output {output_fps:.1f} fps)")

    pose_lookup = {pf.timestamp_ms: pf for pf in pose_frames}

    output_paths = _build_coaching_video(
        frames=frames,
        pose_lookup=pose_lookup,
        analysis=analysis,
        audio_clips=audio_clips,
        input_path=input_path,
        output_dir=output_dir,
        output_fps=output_fps,
        freeze_duration_s=freeze_duration_s,
        narrate=narrate,
    )

    total_time = time.time() - total_start
    print(f"\nDone! Total time: {total_time:.1f}s")
    print(f"Output files:")
    for key, path in output_paths.items():
        print(f"  {key}: {path}")

    report = generate_text_report(analysis)
    print(f"\n{report}")

    return {
        "analysis": analysis,
        "output_paths": output_paths,
        "report": report,
    }


# ─── Helpers ───────────────────────────────────────────────────────


def _find_best_frame_index(
    frames: List[Tuple[int, np.ndarray]],
    pose_lookup: dict,
    target_ms: int,
) -> int:
    """Find the frame index closest to target_ms that has a detected pose."""
    best_idx = 0
    best_dist = float("inf")
    for i, (ts, _) in enumerate(frames):
        pf = pose_lookup.get(ts)
        has_pose = pf and pf.pose_detected
        dist = abs(ts - target_ms)
        if has_pose and dist < best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


def _get_action_range(
    frames: List[Tuple[int, np.ndarray]],
    pose_lookup: dict,
    item: FeedbackItem,
    context_ms: int = 500,
) -> Tuple[int, int]:
    """Get the frame index range for a feedback item's action window."""
    start_ms = max(0, item.timestamp_start_ms - context_ms)
    end_ms = item.timestamp_end_ms + context_ms

    start_idx = 0
    end_idx = len(frames) - 1

    for i, (ts, _) in enumerate(frames):
        if ts >= start_ms:
            start_idx = i
            break

    for i in range(len(frames) - 1, -1, -1):
        if frames[i][0] <= end_ms:
            end_idx = i
            break

    if end_idx - start_idx < 5:
        mid = (start_idx + end_idx) // 2
        start_idx = max(0, mid - 10)
        end_idx = min(len(frames) - 1, mid + 10)

    return start_idx, end_idx


def _make_title_card(
    width: int,
    height: int,
    item: FeedbackItem,
    card_number: int,
    total_cards: int,
    analysis: AnalysisResult,
) -> np.ndarray:
    """Create a full-frame title card introducing a feedback point."""
    card = np.full((height, width, 3), (25, 25, 25), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    sev_color = SEVERITY_COLORS.get(item.severity, COLOR_WHITE)
    sev_label = SEVERITY_LABELS.get(item.severity, item.severity.upper())

    cx = width // 2

    label = f"Point {card_number} of {total_cards}"
    (tw, _), _ = cv2.getTextSize(label, font, 0.7, 2)
    cv2.putText(card, label, (cx - tw // 2, height // 2 - 60),
                font, 0.7, (150, 150, 150), 1, cv2.LINE_AA)

    (tw, _), _ = cv2.getTextSize(sev_label, font, 0.8, 2)
    cv2.putText(card, sev_label, (cx - tw // 2, height // 2 - 20),
                font, 0.8, sev_color, 2, cv2.LINE_AA)

    body = item.body_part.replace("_", " ").title()
    (tw, _), _ = cv2.getTextSize(body, font, 1.0, 2)
    cv2.putText(card, body, (cx - tw // 2, height // 2 + 30),
                font, 1.0, COLOR_WHITE, 2, cv2.LINE_AA)

    issue = item.issue
    if len(issue) > 60:
        issue = issue[:57] + "..."
    (tw, _), _ = cv2.getTextSize(issue, font, 0.5, 1)
    cv2.putText(card, issue, (cx - tw // 2, height // 2 + 65),
                font, 0.5, sev_color, 1, cv2.LINE_AA)

    return card


# ─── Coaching video builder ───────────────────────────────────────


def _build_coaching_video(
    frames: List[Tuple[int, np.ndarray]],
    pose_lookup: dict,
    analysis: AnalysisResult,
    audio_clips: dict,
    input_path: Path,
    output_dir: Path,
    output_fps: float,
    freeze_duration_s: float,
    narrate: bool,
) -> dict:
    """Build the coaching video with replay-based feedback + voice narration.

    Video structure:
      1. Full slow-mo playthrough (with intro narration)
      2. Per feedback item:
         a. Title card (with title narration)
         b. Freeze frame + explanation (with freeze narration, extended if audio is longer)
         c. Replay of the action portion (silent)
    """
    from .analysis import generate_text_report

    severity_rank = {"high": 3, "medium": 2, "low": 1}
    sorted_feedback = sorted(
        analysis.feedback,
        key=lambda f: (-severity_rank.get(f.severity, 0), f.timestamp_start_ms),
    )
    total_items = len(sorted_feedback)

    sample_h, sample_w = frames[0][1].shape[:2]
    composed_w = sample_w * 2 + 4
    bar_height = 55

    all_output_frames: List[Tuple[int, np.ndarray]] = []

    # Track audio placement: list of (start_time_s, audio_path)
    audio_timeline: List[Tuple[float, str]] = []

    def _current_time_s() -> float:
        return len(all_output_frames) / output_fps

    # ─── Part 1: Full playthrough with intro narration ─────────────
    print("  Building full playthrough...")

    # Place intro narration at the start
    if narrate and "intro" in audio_clips:
        audio_timeline.append((0.0, audio_clips["intro"]["path"]))

    for ts, frame in frames:
        pf = pose_lookup.get(ts)
        annotated = annotate_frame_focused(
            frame, pf, analysis,
            focused_item=None, segment_idx=-1, total_segments=total_items,
        )
        divider = np.full((sample_h, 4, 3), (255, 255, 255), dtype=np.uint8)
        composed = np.hstack([frame, divider, annotated])
        bar = draw_feedback_summary_bar(composed, None, -1, total_items)
        all_output_frames.append((ts, bar))

    # ─── Part 2: Per-feedback replay segments ──────────────────────
    for fb_idx, item in enumerate(sorted_feedback):
        card_num = fb_idx + 1
        print(f"  Building feedback {card_num}/{total_items}: {item.body_part} ({item.severity})")

        start_idx, end_idx = _get_action_range(frames, pose_lookup, item)
        mid_ms = (item.timestamp_start_ms + item.timestamp_end_ms) // 2
        best_frame_idx = _find_best_frame_index(frames, pose_lookup, mid_ms)

        # (a) Title card — narrated
        title_start_s = _current_time_s()
        title_clip_key = f"title_{fb_idx}"
        title_duration_ms = 1500  # default 1.5s

        if narrate and title_clip_key in audio_clips:
            audio_timeline.append((title_start_s, audio_clips[title_clip_key]["path"]))
            # Extend title to match audio duration if longer
            title_duration_ms = max(title_duration_ms, audio_clips[title_clip_key]["duration_ms"] + 300)

        title_count = max(1, int(output_fps * title_duration_ms / 1000))
        title = _make_title_card(
            composed_w, sample_h + bar_height,
            item, card_num, total_items, analysis,
        )
        for _ in range(title_count):
            all_output_frames.append((0, title))

        # (b) Freeze frame — narrated (extended to fit audio)
        freeze_start_s = _current_time_s()
        freeze_clip_key = f"freeze_{fb_idx}"
        freeze_min_ms = int(freeze_duration_s * 1000)

        if narrate and freeze_clip_key in audio_clips:
            audio_timeline.append((freeze_start_s, audio_clips[freeze_clip_key]["path"]))
            # Extend freeze so the narration has time to finish
            freeze_min_ms = max(freeze_min_ms, audio_clips[freeze_clip_key]["duration_ms"] + 500)

        freeze_count = max(1, int(output_fps * freeze_min_ms / 1000))

        freeze_ts, freeze_frame = frames[best_frame_idx]
        freeze_pf = pose_lookup.get(freeze_ts)

        freeze_annotated = annotate_frame_focused(
            freeze_frame, freeze_pf, analysis,
            focused_item=item, segment_idx=fb_idx, total_segments=total_items,
        )
        freeze_with_card = draw_explanation_card(
            freeze_annotated, item, card_num, total_items, analysis,
        )
        orig_dimmed = (freeze_frame.copy() * 0.5).astype(np.uint8)

        fh = max(orig_dimmed.shape[0], freeze_with_card.shape[0])
        if orig_dimmed.shape[0] != fh:
            orig_dimmed = cv2.resize(orig_dimmed, (orig_dimmed.shape[1], fh))
        if freeze_with_card.shape[0] != fh:
            freeze_with_card = cv2.resize(freeze_with_card, (freeze_with_card.shape[1], fh))

        divider = np.full((fh, 4, 3), (255, 255, 255), dtype=np.uint8)
        freeze_composed = np.hstack([orig_dimmed, divider, freeze_with_card])
        freeze_bar = draw_feedback_summary_bar(
            freeze_composed, item, fb_idx, total_items,
        )
        for _ in range(freeze_count):
            all_output_frames.append((freeze_ts, freeze_bar))

        # (c) Replay the action — silent
        for i in range(start_idx, end_idx + 1):
            ts, frame = frames[i]
            pf = pose_lookup.get(ts)
            annotated = annotate_frame_focused(
                frame, pf, analysis,
                focused_item=item, segment_idx=fb_idx, total_segments=total_items,
            )
            divider = np.full((sample_h, 4, 3), (255, 255, 255), dtype=np.uint8)
            composed = np.hstack([frame, divider, annotated])
            bar = draw_feedback_summary_bar(composed, item, fb_idx, total_items)
            all_output_frames.append((ts, bar))

    total_duration = len(all_output_frames) / output_fps
    print(f"  Total output: {len(all_output_frames)} frames ({total_duration:.1f}s at {output_fps:.1f}fps)")

    # ─── Save silent video ─────────────────────────────────────────
    print("\n[7/7] Encoding final video...")
    silent_video = output_dir / "_temp_silent.mp4"
    save_video(all_output_frames, silent_video, fps=output_fps)

    # ─── Merge narration audio ─────────────────────────────────────
    final_video = output_dir / "output_video.mp4"

    if narrate and audio_timeline:
        print(f"  Merging {len(audio_timeline)} audio clips into video...")
        merge_audio_to_video(silent_video, audio_timeline, final_video)
    else:
        import shutil
        shutil.copy2(str(silent_video), str(final_video))

    # Clean up
    if silent_video.exists() and final_video.exists():
        silent_video.unlink()

    # Save text report
    report = generate_text_report(analysis)
    report_path = output_dir / "output_report.txt"
    report_path.write_text(report, encoding="utf-8")

    return {
        "video": str(final_video),
        "report": str(report_path),
        "analysis_json": str(output_dir / "analysis.json"),
        "pose_data": str(output_dir / "pose_data.json"),
    }
