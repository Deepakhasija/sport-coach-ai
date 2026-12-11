"""Gemini API integration for sports technique analysis."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Gemini model to use (free tier)
MODEL_NAME = "gemini-3.8-flash"

ANALYSIS_PROMPT = """You are an expert sports coach and biomechanics analyst. Analyze this video of an athlete performing a sports technique.

{sport_context}

Provide your analysis as a JSON object with this exact schema (no markdown, no code fences, just raw JSON):

{{
  "sport": "<detected sport name>",
  "technique": "<specific technique being performed, e.g., 'forehand smash', 'cover drive', 'bowling action'>",
  "overall_assessment": "<2-3 sentence summary of the athlete's technique quality>",
  "feedback": [
    {{
      "body_part": "<body part name from this list: left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle, torso, left_arm, right_arm, left_leg, right_leg>",
      "landmark_indices": [<list of MediaPipe pose landmark indices related to this feedback, e.g., [12, 14, 16] for right arm>],
      "issue": "<what is wrong or could be improved>",
      "suggestion": "<specific actionable advice to fix this>",
      "severity": "<high, medium, or low>",
      "timestamp_start_ms": <approximate start time in milliseconds when this issue is visible>,
      "timestamp_end_ms": <approximate end time in milliseconds>,
      "ideal_angle_range": [<min_degrees>, <max_degrees>] or null
    }}
  ],
  "positive_points": [
    "<things the athlete is doing well, as strings>"
  ]
}}

Important guidelines:
- Identify the sport and specific technique automatically from the video
- Provide at least 3-5 feedback items covering different body parts
- Include both issues AND things done well
- Be specific about body mechanics (joint angles, body alignment, weight transfer, timing)
- Timestamps should correspond to when each issue is most visible in the video
- For landmark_indices, use MediaPipe pose landmark indices:
  11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow,
  15=left_wrist, 16=right_wrist, 23=left_hip, 24=right_hip,
  25=left_knee, 26=right_knee, 27=left_ankle, 28=right_ankle
- For ideal_angle_range, provide the range in degrees for the primary joint angle if applicable
- severity should reflect impact on performance: high = major form issue, medium = noticeable but not critical, low = minor refinement
- Return ONLY valid JSON, no extra text"""


@dataclass
class FeedbackItem:
    """A single piece of technique feedback."""
    body_part: str
    landmark_indices: List[int]
    issue: str
    suggestion: str
    severity: str  # "high", "medium", "low"
    timestamp_start_ms: int
    timestamp_end_ms: int
    ideal_angle_range: Optional[List[float]]


@dataclass
class AnalysisResult:
    """Complete analysis result from Gemini."""
    sport: str
    technique: str
    overall_assessment: str
    feedback: List[FeedbackItem]
    positive_points: List[str]
    raw_response: Dict  # The full JSON for debugging


def init_gemini_client() -> genai.Client:
    """Initialize the Gemini API client.

    Returns:
        Configured genai.Client.

    Raises:
        ValueError: If GEMINI_API_KEY is not set.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    client = genai.Client(api_key=api_key)
    return client


def upload_video(client: genai.Client, video_path: str | Path) -> types.File:
    """Upload a video file to Gemini's File API and wait until processed.

    Args:
        client: Gemini client.
        video_path: Path to the video file.

    Returns:
        A File object ready to use in prompts.
    """
    video_path = Path(video_path)
    print(f"  Uploading video to Gemini ({video_path.name})...")

    video_file = client.files.upload(file=video_path)
    print(f"  Upload complete. Waiting for processing...")

    # Poll until the file is processed
    while video_file.state.name == "PROCESSING":
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)

    if video_file.state.name == "FAILED":
        raise RuntimeError(f"Gemini file processing failed: {video_file.state}")

    print(f"  Video processed. State: {video_file.state.name}")
    return video_file


def analyze_technique(
    client: genai.Client,
    video_file: types.File,
    sport_hint: Optional[str] = None,
    max_retries: int = 4,
) -> AnalysisResult:
    """Send the video to Gemini for technique analysis.

    Args:
        client: Gemini client.
        video_file: Uploaded video file reference.
        sport_hint: Optional hint for the sport (e.g., "badminton", "cricket").
        max_retries: Number of retries for malformed JSON responses.

    Returns:
        Parsed AnalysisResult.
    """
    if sport_hint:
        sport_context = (
            f"The athlete is playing {sport_hint}. "
            f"Focus your analysis on {sport_hint}-specific techniques and biomechanics."
        )
    else:
        sport_context = (
            "Auto-detect which sport is being played from the video. "
            "The sport is likely badminton or cricket."
        )

    prompt = ANALYSIS_PROMPT.format(sport_context=sport_context)

    for attempt in range(max_retries + 1):
        try:
            print(f"  Sending video to Gemini for analysis (attempt {attempt + 1})...")

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[video_file, prompt],
            )

            raw_text = response.text.strip()

            # Clean up response — remove markdown code fences if present
            if raw_text.startswith("```"):
                lines = raw_text.split("\n")
                # Remove first line (```json) and last line (```)
                lines = [l for l in lines if not l.strip().startswith("```")]
                raw_text = "\n".join(lines)

            data = json.loads(raw_text)
            return _parse_analysis(data)

        except json.JSONDecodeError as e:
            if attempt < max_retries:
                print(f"  Malformed JSON response, retrying... ({e})")
                time.sleep(2)
            else:
                raise ValueError(
                    f"Gemini returned invalid JSON after {max_retries + 1} attempts. "
                    f"Last response: {raw_text[:500]}"
                )

        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "rate" in err_str or "503" in str(e) or "unavailable" in err_str:
                wait_time = 15 * (attempt + 1)
                print(f"  Server busy/rate limited, waiting {wait_time}s... ({e})")
                time.sleep(wait_time)
                print(f"  Rate limited, waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

    raise RuntimeError("Analysis failed after all retries")


def _parse_analysis(data: Dict) -> AnalysisResult:
    """Parse the raw JSON response into an AnalysisResult.

    Args:
        data: Parsed JSON dictionary.

    Returns:
        Structured AnalysisResult.
    """
    feedback_items = []
    for item in data.get("feedback", []):
        feedback_items.append(FeedbackItem(
            body_part=item.get("body_part", "unknown"),
            landmark_indices=item.get("landmark_indices", []),
            issue=item.get("issue", ""),
            suggestion=item.get("suggestion", ""),
            severity=item.get("severity", "medium"),
            timestamp_start_ms=item.get("timestamp_start_ms", 0),
            timestamp_end_ms=item.get("timestamp_end_ms", 0),
            ideal_angle_range=item.get("ideal_angle_range"),
        ))

    return AnalysisResult(
        sport=data.get("sport", "unknown"),
        technique=data.get("technique", "unknown"),
        overall_assessment=data.get("overall_assessment", ""),
        feedback=feedback_items,
        positive_points=data.get("positive_points", []),
        raw_response=data,
    )


def save_analysis(result: AnalysisResult, output_path: str | Path) -> Path:
    """Save analysis result as JSON for debugging.

    Args:
        result: The analysis result.
        output_path: Destination JSON file.

    Returns:
        Path to the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(result.raw_response, f, indent=2)

    return output_path


def generate_text_report(result: AnalysisResult) -> str:
    """Generate a human-readable text report from the analysis.

    Args:
        result: The analysis result.

    Returns:
        Formatted text report string.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("SPORTCOACH AI — TECHNIQUE ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Sport: {result.sport.title()}")
    lines.append(f"Technique: {result.technique.title()}")
    lines.append("")
    lines.append("OVERALL ASSESSMENT")
    lines.append("-" * 40)
    lines.append(result.overall_assessment)
    lines.append("")

    # Group feedback by severity
    high = [f for f in result.feedback if f.severity == "high"]
    medium = [f for f in result.feedback if f.severity == "medium"]
    low = [f for f in result.feedback if f.severity == "low"]

    if high:
        lines.append("🔴 HIGH PRIORITY IMPROVEMENTS")
        lines.append("-" * 40)
        for i, item in enumerate(high, 1):
            lines.append(f"  {i}. [{item.body_part}] {item.issue}")
            lines.append(f"     → {item.suggestion}")
            if item.ideal_angle_range:
                lines.append(f"     Ideal angle: {item.ideal_angle_range[0]:.0f}°-{item.ideal_angle_range[1]:.0f}°")
            lines.append("")

    if medium:
        lines.append("🟡 MEDIUM PRIORITY IMPROVEMENTS")
        lines.append("-" * 40)
        for i, item in enumerate(medium, 1):
            lines.append(f"  {i}. [{item.body_part}] {item.issue}")
            lines.append(f"     → {item.suggestion}")
            if item.ideal_angle_range:
                lines.append(f"     Ideal angle: {item.ideal_angle_range[0]:.0f}°-{item.ideal_angle_range[1]:.0f}°")
            lines.append("")

    if low:
        lines.append("🟢 MINOR REFINEMENTS")
        lines.append("-" * 40)
        for i, item in enumerate(low, 1):
            lines.append(f"  {i}. [{item.body_part}] {item.issue}")
            lines.append(f"     → {item.suggestion}")
            lines.append("")

    if result.positive_points:
        lines.append("✅ WHAT YOU'RE DOING WELL")
        lines.append("-" * 40)
        for point in result.positive_points:
            lines.append(f"  • {point}")
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)
