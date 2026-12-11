"""FastAPI web application for SportCoach AI."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.responses import StreamingResponse

load_dotenv()

# ─── App setup ─────────────────────────────────────────────────────

app = FastAPI(title="SportCoach AI")

WEB_DIR = Path(__file__).parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
SESSIONS_DIR = Path(__file__).parent.parent / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory session state (fine for single-server MVP)
sessions: dict = {}


# ─── Pages ─────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# ─── API: Upload & Analyze ─────────────────────────────────────────


@app.post("/api/upload")
async def upload_video(
    video: UploadFile = File(...),
    sport: Optional[str] = Form(None),
):
    """Upload a video and start the analysis pipeline."""
    # Validate file type
    allowed_types = {"video/mp4", "video/quicktime", "video/webm", "video/x-msvideo", "video/avi"}
    if video.content_type and video.content_type not in allowed_types:
        ext = Path(video.filename or "").suffix.lower()
        if ext not in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
            return JSONResponse(
                {"error": "Unsupported video format. Use MP4, MOV, WebM, or AVI."},
                status_code=400,
            )

    session_id = str(uuid.uuid4())[:8]
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded video
    video_path = session_dir / video.filename
    with open(video_path, "wb") as f:
        content = await video.read()
        f.write(content)

    # Initialize session state
    sessions[session_id] = {
        "status": "uploaded",
        "progress": [],
        "video_path": str(video_path),
        "sport": sport if sport != "auto" else None,
        "output_dir": str(session_dir / "output"),
        "error": None,
    }

    # Start pipeline in background
    asyncio.create_task(_run_pipeline_async(session_id))

    return JSONResponse({"session_id": session_id, "status": "processing"})


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    """Get the processing status and progress messages."""
    session = sessions.get(session_id)
    if not session:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    return JSONResponse({
        "status": session["status"],
        "progress": session["progress"],
        "error": session["error"],
    })


@app.get("/api/results/{session_id}")
async def get_results(session_id: str):
    """Get the analysis results once processing is complete."""
    session = sessions.get(session_id)
    if not session:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    if session["status"] != "complete":
        return JSONResponse({"error": "Processing not complete", "status": session["status"]}, status_code=202)

    output_dir = Path(session["output_dir"])
    analysis_path = output_dir / "analysis.json"
    report_path = output_dir / "output_report.txt"

    result = {}
    if analysis_path.exists():
        result["analysis"] = json.loads(analysis_path.read_text())
    if report_path.exists():
        result["report"] = report_path.read_text()

    result["video_url"] = f"/api/video/{session_id}"
    result["status"] = "complete"

    return JSONResponse(result)


@app.get("/api/video/{session_id}")
async def get_video(session_id: str):
    """Stream the output video file."""
    session = sessions.get(session_id)
    if not session:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    video_path = Path(session["output_dir"]) / "output_video.mp4"
    if not video_path.exists():
        return JSONResponse({"error": "Video not ready"}, status_code=404)

    return FileResponse(str(video_path), media_type="video/mp4")


# ─── API: Interactive Chat ─────────────────────────────────────────


@app.post("/api/chat/{session_id}")
async def chat(session_id: str, request: Request):
    """Interactive follow-up chat about the analysis."""
    session = sessions.get(session_id)
    if not session or session["status"] != "complete":
        return JSONResponse({"error": "Analysis not ready"}, status_code=400)

    body = await request.json()
    user_message = body.get("message", "").strip()
    if not user_message:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    # Initialize chat history if needed
    if "chat_history" not in session:
        session["chat_history"] = []

    session["chat_history"].append({"role": "user", "text": user_message})

    # Build context from analysis
    output_dir = Path(session["output_dir"])
    analysis_path = output_dir / "analysis.json"
    analysis_data = {}
    if analysis_path.exists():
        analysis_data = json.loads(analysis_path.read_text())

    reply = await _chat_with_gemini(analysis_data, session["chat_history"])
    session["chat_history"].append({"role": "assistant", "text": reply})

    return JSONResponse({"reply": reply})


# ─── Background pipeline runner ───────────────────────────────────


async def _run_pipeline_async(session_id: str):
    """Run the analysis pipeline in a background thread."""
    session = sessions[session_id]

    def _progress(msg: str):
        session["progress"].append(msg)

    def _run():
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from src.video_io import load_video, validate_video, extract_frames
        from src.pose_estimation import init_pose_landmarker, estimate_poses, save_pose_data
        from src.analysis import (
            init_gemini_client, upload_video as gemini_upload, analyze_technique,
            save_analysis, generate_text_report,
        )
        from src.annotation import annotate_frame_focused, draw_explanation_card, draw_feedback_summary_bar
        from src.narration import generate_all_narration, merge_audio_to_video
        from src.video_io import save_video, compose_side_by_side, add_audio_to_video
        from src.annotation import SEVERITY_COLORS, COLOR_WHITE, SEVERITY_LABELS, COLOR_HEADER_BG, COLOR_POSITIVE
        import cv2
        import numpy as np

        video_path = session["video_path"]
        output_dir = Path(session["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        sport_hint = session["sport"]

        sample_fps = 10.0
        playback_speed = 0.4
        freeze_duration_s = 3.0
        output_fps = sample_fps * playback_speed

        try:
            # Step 1: Load video
            _progress("Loading video...")
            cap, meta = load_video(video_path)
            errors = validate_video(meta)
            if errors:
                raise ValueError("\n".join(errors))
            _progress(f"Video: {meta.width}x{meta.height}, {meta.duration_s:.1f}s")

            # Step 2: Extract frames
            _progress("Extracting frames...")
            frames = extract_frames(cap, meta, sample_fps=sample_fps)
            cap.release()

            # Step 3: Pose estimation
            _progress("Running pose estimation...")
            landmarker = init_pose_landmarker()
            pose_frames = estimate_poses(landmarker, frames)
            landmarker.close()
            detected = sum(1 for pf in pose_frames if pf.pose_detected)
            _progress(f"Pose detected in {detected}/{len(pose_frames)} frames")
            save_pose_data(pose_frames, output_dir / "pose_data.json")

            # Step 4: Gemini analysis
            _progress("Analyzing technique with AI (this takes ~30-60s)...")
            client = init_gemini_client()
            video_file = gemini_upload(client, video_path)
            analysis = analyze_technique(client, video_file, sport_hint=sport_hint)
            _progress(f"Detected: {analysis.sport} — {analysis.technique}")
            _progress(f"Found {len(analysis.feedback)} improvement areas")
            save_analysis(analysis, output_dir / "analysis.json")

            # Step 5: Generate narration
            _progress("Generating voice narration...")
            audio_clips = generate_all_narration(analysis, output_dir)

            # Step 6: Build coaching video (reuse pipeline logic)
            _progress("Building coaching video...")
            pose_lookup = {pf.timestamp_ms: pf for pf in pose_frames}

            severity_rank = {"high": 3, "medium": 2, "low": 1}
            sorted_feedback = sorted(
                analysis.feedback,
                key=lambda f: (-severity_rank.get(f.severity, 0), f.timestamp_start_ms),
            )
            total_items = len(sorted_feedback)
            sample_h, sample_w = frames[0][1].shape[:2]
            bar_height = 55

            all_output_frames = []
            audio_timeline = []

            def current_time_s():
                return len(all_output_frames) / output_fps

            # Helper functions (same as pipeline.py)
            def find_best_frame(target_ms):
                best_idx, best_dist = 0, float("inf")
                for i, (ts, _) in enumerate(frames):
                    pf = pose_lookup.get(ts)
                    if pf and pf.pose_detected and abs(ts - target_ms) < best_dist:
                        best_dist = abs(ts - target_ms)
                        best_idx = i
                return best_idx

            def get_action_range(item, context_ms=500):
                s_ms = max(0, item.timestamp_start_ms - context_ms)
                e_ms = item.timestamp_end_ms + context_ms
                si = next((i for i, (ts, _) in enumerate(frames) if ts >= s_ms), 0)
                ei = next((i for i in range(len(frames)-1, -1, -1) if frames[i][0] <= e_ms), len(frames)-1)
                if ei - si < 5:
                    mid = (si + ei) // 2
                    si, ei = max(0, mid-10), min(len(frames)-1, mid+10)
                return si, ei

            composed_w = sample_w * 2 + 4

            # Part 1: Full playthrough
            if "intro" in audio_clips:
                audio_timeline.append((0.0, audio_clips["intro"]["path"]))

            for ts, frame in frames:
                pf = pose_lookup.get(ts)
                ann = annotate_frame_focused(frame, pf, analysis, None, -1, total_items)
                div = np.full((sample_h, 4, 3), (255,255,255), dtype=np.uint8)
                comp = np.hstack([frame, div, ann])
                bar = draw_feedback_summary_bar(comp, None, -1, total_items)
                all_output_frames.append((ts, bar))

            # Part 2: Per-feedback
            for fb_idx, item in enumerate(sorted_feedback):
                card_num = fb_idx + 1
                si, ei = get_action_range(item)
                mid_ms = (item.timestamp_start_ms + item.timestamp_end_ms) // 2
                bfi = find_best_frame(mid_ms)

                # Title card
                t_start = current_time_s()
                tk = f"title_{fb_idx}"
                t_dur = 1500
                if tk in audio_clips:
                    audio_timeline.append((t_start, audio_clips[tk]["path"]))
                    t_dur = max(t_dur, audio_clips[tk]["duration_ms"] + 300)
                tc = max(1, int(output_fps * t_dur / 1000))

                title = np.full((sample_h + bar_height, composed_w, 3), (25,25,25), dtype=np.uint8)
                font = cv2.FONT_HERSHEY_SIMPLEX
                cx_t = composed_w // 2
                sev_color = SEVERITY_COLORS.get(item.severity, COLOR_WHITE)
                sev_label = SEVERITY_LABELS.get(item.severity, item.severity.upper())
                mid_y = (sample_h + bar_height) // 2

                lbl = f"Point {card_num} of {total_items}"
                (tw,_),_ = cv2.getTextSize(lbl, font, 0.7, 2)
                cv2.putText(title, lbl, (cx_t-tw//2, mid_y-60), font, 0.7, (150,150,150), 1, cv2.LINE_AA)
                (tw,_),_ = cv2.getTextSize(sev_label, font, 0.8, 2)
                cv2.putText(title, sev_label, (cx_t-tw//2, mid_y-20), font, 0.8, sev_color, 2, cv2.LINE_AA)
                body = item.body_part.replace("_"," ").title()
                (tw,_),_ = cv2.getTextSize(body, font, 1.0, 2)
                cv2.putText(title, body, (cx_t-tw//2, mid_y+30), font, 1.0, COLOR_WHITE, 2, cv2.LINE_AA)

                for _ in range(tc):
                    all_output_frames.append((0, title))

                # Freeze frame
                f_start = current_time_s()
                fk = f"freeze_{fb_idx}"
                f_min = int(freeze_duration_s * 1000)
                if fk in audio_clips:
                    audio_timeline.append((f_start, audio_clips[fk]["path"]))
                    f_min = max(f_min, audio_clips[fk]["duration_ms"] + 500)
                fc = max(1, int(output_fps * f_min / 1000))

                fts, ffr = frames[bfi]
                fpf = pose_lookup.get(fts)
                fann = annotate_frame_focused(ffr, fpf, analysis, item, fb_idx, total_items)
                fcard = draw_explanation_card(fann, item, card_num, total_items, analysis)
                odim = (ffr.copy() * 0.5).astype(np.uint8)
                fh = max(odim.shape[0], fcard.shape[0])
                if odim.shape[0] != fh: odim = cv2.resize(odim, (odim.shape[1], fh))
                if fcard.shape[0] != fh: fcard = cv2.resize(fcard, (fcard.shape[1], fh))
                div = np.full((fh, 4, 3), (255,255,255), dtype=np.uint8)
                fcomp = np.hstack([odim, div, fcard])
                fbar = draw_feedback_summary_bar(fcomp, item, fb_idx, total_items)
                for _ in range(fc):
                    all_output_frames.append((fts, fbar))

                # Replay
                for i in range(si, ei+1):
                    ts, fr = frames[i]
                    pf = pose_lookup.get(ts)
                    ann = annotate_frame_focused(fr, pf, analysis, item, fb_idx, total_items)
                    div = np.full((sample_h, 4, 3), (255,255,255), dtype=np.uint8)
                    comp = np.hstack([fr, div, ann])
                    bar = draw_feedback_summary_bar(comp, item, fb_idx, total_items)
                    all_output_frames.append((ts, bar))

            _progress("Encoding video...")
            silent = output_dir / "_temp_silent.mp4"
            save_video(all_output_frames, silent, fps=output_fps)

            final = output_dir / "output_video.mp4"
            if audio_timeline:
                merge_audio_to_video(silent, audio_timeline, final)
            else:
                shutil.copy2(str(silent), str(final))

            if silent.exists() and final.exists():
                silent.unlink()

            # Save report
            report = generate_text_report(analysis)
            (output_dir / "output_report.txt").write_text(report)

            _progress("Analysis complete!")
            session["status"] = "complete"

        except Exception as e:
            session["status"] = "error"
            session["error"] = str(e)
            _progress(f"Error: {e}")

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _run)


async def _chat_with_gemini(analysis_data: dict, chat_history: list) -> str:
    """Send a chat message to Gemini with analysis context."""
    import asyncio

    def _call():
        from src.analysis import init_gemini_client, MODEL_NAME

        client = init_gemini_client()

        # Build conversation context
        system_context = (
            "You are an expert sports coach. The athlete uploaded a video and you analyzed it. "
            "Here is your analysis:\n\n"
            f"Sport: {analysis_data.get('sport', 'unknown')}\n"
            f"Technique: {analysis_data.get('technique', 'unknown')}\n"
            f"Assessment: {analysis_data.get('overall_assessment', '')}\n\n"
            "Feedback items:\n"
        )
        for item in analysis_data.get("feedback", []):
            system_context += (
                f"- [{item.get('severity', '')}] {item.get('body_part', '')}: "
                f"{item.get('issue', '')} → {item.get('suggestion', '')}\n"
            )

        positive = analysis_data.get("positive_points", [])
        if positive:
            system_context += "\nPositive points: " + ", ".join(positive) + "\n"

        system_context += (
            "\nAnswer the athlete's follow-up questions based on this analysis. "
            "Be specific, actionable, and encouraging. "
            "If they ask about drills or exercises, suggest practical ones. "
            "Keep answers concise (2-4 sentences)."
        )

        # Build message history
        contents = [system_context]
        for msg in chat_history:
            contents.append(f"{msg['role'].title()}: {msg['text']}")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents="\n\n".join(contents),
        )
        return response.text.strip()

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _call)


# ─── Cleanup ───────────────────────────────────────────────────────


@app.on_event("startup")
async def startup():
    # Clean old sessions on startup
    if SESSIONS_DIR.exists():
        for d in SESSIONS_DIR.iterdir():
            if d.is_dir():
                try:
                    shutil.rmtree(d)
                except Exception:
                    pass
