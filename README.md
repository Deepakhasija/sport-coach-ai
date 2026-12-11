# SportCoach AI

AI-powered sports technique analysis. Upload a video of yourself playing badminton or cricket, and get back a coaching video with annotated replays, voice narration, and interactive chat.

## How it works

1. **Upload** a short video clip (5-60 seconds)
2. **AI analyzes** your technique using pose estimation + Gemini
3. **Get a coaching video** with side-by-side replay, freeze-frame explanations, and voice narration
4. **Chat** with the AI coach for follow-up advice

## Quick Start — Web App

```bash
# Setup
source venv/bin/activate
cp .env.example .env   # Add your Gemini API key

# Run
uvicorn web.app:app --host 0.0.0.0 --port 8000

# Open http://localhost:8000
```

## Quick Start — CLI

```bash
source venv/bin/activate

# Analyze a video
python analyze.py video.mp4 --sport badminton

# With options
python analyze.py video.mp4 --sport cricket --speed 0.3 --freeze 5
python analyze.py video.mp4 --no-voice
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — get a free key at https://aistudio.google.com/apikey
```

Requires `ffmpeg` for audio (`brew install ffmpeg` on macOS).

## Output

- **Coaching video** — side-by-side (original | annotated) with slow-mo replay, freeze-frame explanations, and voice narration
- **Text report** — all feedback organized by severity
- **Interactive chat** — ask the AI coach follow-up questions

## Tech Stack

- **MediaPipe** — pose estimation (local, free)
- **Google Gemini API** — video analysis + chat (free tier)
- **Edge TTS** — voice narration (free)
- **OpenCV** — video processing
- **FastAPI** — web server
- **FFmpeg** — audio-video merging

## Sports Supported

- 🏸 Badminton
- 🏏 Cricket
