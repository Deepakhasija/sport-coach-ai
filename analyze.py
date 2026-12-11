#!/usr/bin/env python3
"""SportCoach AI — CLI entry point for the video analysis pipeline.

Usage:
    python analyze.py video.mp4
    python analyze.py video.mp4 --sport badminton
    python analyze.py video.mp4 --sport cricket --output results/
    python analyze.py video.mp4 --speed 0.3 --freeze 4
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="SportCoach AI — Analyze sports technique from video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python analyze.py serve.mp4\n"
            "  python analyze.py smash.mp4 --sport badminton\n"
            "  python analyze.py bowling.mp4 --sport cricket --speed 0.3\n"
            "  python analyze.py serve.mp4 --freeze 5  (5s pause per feedback point)\n"
        ),
    )
    parser.add_argument(
        "video",
        help="Path to the input video file (mp4, mov, avi, webm)",
    )
    parser.add_argument(
        "--sport",
        choices=["badminton", "cricket"],
        default=None,
        help="Sport hint (auto-detected if not provided)",
    )
    parser.add_argument(
        "--output", "-o",
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Frame sampling rate for analysis (default: 10 fps)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.4,
        help="Playback speed: 0.3 = 30%% speed / 3.3x slower (default: 0.4)",
    )
    parser.add_argument(
        "--freeze",
        type=float,
        default=3.0,
        help="Seconds to pause at each feedback explanation card (default: 3.0)",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Skip voice narration (default: narration enabled)",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Skip saving intermediate debug files (pose_data.json, etc.)",
    )

    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 50)
    print("  SPORTCOACH AI — Video Analysis Pipeline")
    print("=" * 50)
    print(f"  Input:  {video_path}")
    print(f"  Sport:  {args.sport or 'auto-detect'}")
    print(f"  Output: {args.output}/")
    print(f"  Speed:  {args.speed}x ({1/args.speed:.1f}x slower)")
    print(f"  Freeze: {args.freeze}s per feedback point")
    print(f"  Voice:  {'on' if not args.no_voice else 'off'}")
    print("=" * 50)

    from src.pipeline import run_pipeline

    try:
        result = run_pipeline(
            input_path=str(video_path),
            output_dir=args.output,
            sport_hint=args.sport,
            sample_fps=args.fps,
            playback_speed=args.speed,
            freeze_duration_s=args.freeze,
            narrate=not args.no_voice,
            save_debug=not args.no_debug,
        )
        print("\nPipeline completed successfully!")
        sys.exit(0)

    except ValueError as e:
        print(f"\nValidation error: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"\nRuntime error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
