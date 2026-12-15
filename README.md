# Foxet — Local-First Voiceover-to-B-Roll Studio

Foxet turns a voiceover track (`.mp3` / `.wav`) into a synced, commercial-safe B-roll timeline (`timeline.json`), interactive clip review studio, and editor-ready export folder (`001.mp4`, `captions.srt`, `timeline.fcpxml`, `CREDITS.txt`, and optional ZIP).

## Architecture Highlights

- **Strict local binding**: FastAPI binds strictly to `127.0.0.1` (`TrustedHostMiddleware(allowed_hosts=["127.0.0.1", "localhost"])`) and serves the compiled React SPA directly on `http://127.0.0.1:8000` when `frontend/dist` exists.
- **Single contract**: Pydantic v2 models in `backend/app/models/timeline.py` are the single source of truth for `schemas/timeline.schema.json` (`v1.1.0`).
- **Commercial-safe media & real photos**: Queries Pexels, Pixabay, Openverse, Wikimedia Commons, Wikipedia, and NASA with strict commercial license filtering (`CC0`, `Public Domain`, `CC-BY`, `CC-BY-SA`, `Pexels`, `Pixabay`) and prioritizes real photos on scenes referencing real people, landmarks, or historical events.
- **Local transcription & visual judging**: Runs `faster-whisper` (`word_timestamps=True`, hardware-aware `auto` device + CPU thread detection), Gemini (`gemini-3.5-flash-lite` default / `gemini-4-hydrogen` override) with fail-fast local keyword fallback, and `lite` or optional OpenCLIP `full` visual scoring.
- **Benchmarked FFmpeg export**: Startup probe with `-threads 1` safe-mode retry, 7-day cached H.264 encoder benchmarking, session failover to `libx264`, Ken Burns photo animation, and on-demand ZIP creation.

---

## Desktop Quick-Start (Single-Server Mode)

### Prerequisites
- **Python 3.12+**, **Node.js 20+**, and **FFmpeg** (`ffmpeg` + `ffprobe` on `PATH`)

### macOS / Linux

```bash
# 1. Install FFmpeg (example: Ubuntu/Debian or macOS Homebrew)
# Ubuntu/Debian: sudo apt-get install -y ffmpeg
# macOS:         brew install ffmpeg

# 2. Build the frontend bundle (served directly by FastAPI)
cd frontend
npm install
npm run build

# 3. Install backend dependencies (add ".[full]" for local OpenCLIP visual scoring)
cd ../backend
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional full visual scoring (torch + open-clip-torch):
# pip install -e ".[dev,full]"

# 4. Launch the app at http://127.0.0.1:8000
python -m app.main
```

### Windows (PowerShell)

```powershell
# 1. Install FFmpeg (e.g. via winget) and restart your terminal
winget install Gyan.FFmpeg

# 2. Build the frontend bundle
cd frontend
npm install
npm run build

# 3. Install backend dependencies (add ".[full]" for local OpenCLIP visual scoring)
cd ..\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# Optional full visual scoring:
# pip install -e ".[dev,full]"

# 4. Launch the app at http://127.0.0.1:8000
python -m app.main
```

Open **http://127.0.0.1:8000** in your browser.

---

## Verification & Development Commands

```bash
# Regenerate schemas/timeline.schema.json
cd backend && .venv/bin/python scripts/export_schema.py

# Backend tests (isolated tmp_path + real FFmpeg/FFprobe integration tests)
cd backend && .venv/bin/pytest -v

# Frontend unit/integration tests, type-check, and production build
cd frontend && npm test && npm run typecheck && npm run build
```

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `FOXET_DATA_DIR` | OS user data dir (`foxet`) | Overrides local storage for `config.json`, `jobs/`, `projects/`, `exports/` |
| `FOXET_PORT` | `8000` | Backend HTTP port (host is strictly `127.0.0.1`) |
| `FOXET_WHISPER_MODEL` | `base` | `faster-whisper` model size/path |
| `FOXET_WHISPER_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `FOXET_WHISPER_CPU_THREADS` | Detected core count | Explicit CPU threads passed to `WhisperModel` |
| `FOXET_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Default Gemini model (`gemini-4-hydrogen` override supported) |
| `FOXET_VISUAL_SCORING_MODE` | `lite` | Default visual scoring mode (`lite` or `full`) |
