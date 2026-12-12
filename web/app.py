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

    result["status"] = "complete"

    # Only include video URL if video was generated
    video_path = output_dir / "output_video.mp4"
    if video_path.exists():
        result["video_url"] = f"/api/video/{session_id}"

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
    """Run the analysis pipeline in a background thread (lightweight for server)."""
    session = sessions[session_id]

    def _progress(msg: str):
        session["progress"].append(msg)

    def _run():
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from src.video_io import load_video, validate_video
        from src.analysis import (
            init_gemini_client, upload_video as gemini_upload, analyze_technique,
            save_analysis, generate_text_report,
        )

        video_path = session["video_path"]
        output_dir = Path(session["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        sport_hint = session["sport"]

        try:
            # Step 1: Load and validate video
            _progress("Loading video...")
            cap, meta = load_video(video_path)
            errors = validate_video(meta)
            cap.release()
            if errors:
                raise ValueError("\n".join(errors))
            _progress(f"Video: {meta.width}x{meta.height}, {meta.duration_s:.1f}s")

            # Step 2: Analyze with Gemini (the core value)
            _progress("Analyzing technique with AI (this takes ~30-60s)...")
            client = init_gemini_client()
            video_file = gemini_upload(client, video_path)
            analysis = analyze_technique(client, video_file, sport_hint=sport_hint)
            _progress(f"Detected: {analysis.sport} — {analysis.technique}")
            _progress(f"Found {len(analysis.feedback)} improvement areas")
            save_analysis(analysis, output_dir / "analysis.json")

            # Step 3: Save report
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
