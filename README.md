# Foxet — Local-First Voiceover-to-B-Roll Assembly (Phase 1)

Foxet turns a voiceover track (`.mp3` / `.wav`) into a structured, timestamped B-roll timeline (`timeline.json`) validated against a versioned JSON Schema contract (`schemas/timeline.schema.json`).

## Architecture Highlights

- **Strict local binding**: FastAPI binds strictly to `127.0.0.1` and enforces `TrustedHostMiddleware(allowed_hosts=["127.0.0.1", "localhost"])`.
- **Single contract**: Pydantic v2 models in `backend/app/models/timeline.py` are the single source of truth for `schemas/timeline.schema.json`.
- **Async background jobs**: Generation runs asynchronously per `job_id` with step-by-step progress persisted to disk (`transcribing` → `pacing` → `understanding` → `searching` → `assembling`).
- **Local-first transcription**: Uses `faster-whisper` with `word_timestamps=True`, `device="auto"` (CUDA `float16` if available, else CPU `int8`), and explicit `cpu_threads` matching available cores.
- **Story understanding + local fallback**: Uses the official `google-genai` SDK (default `gemini-3.5-flash-lite`, easily overridden to `gemini-4-hydrogen`) and fails fast on missing keys or API errors to local keyword extraction.
- **Parallel media search**: Queries Pexels and Pixabay video APIs in parallel with `429` Retry-After/backoff handling, cross-scene deduplication, and `>= 3` alternate candidates saved per scene.

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `FOXET_DATA_DIR` | OS user data dir (`foxet`) | Overrides local storage location for `config.json`, `jobs/`, and `projects/` |
| `FOXET_PORT` | `8000` | Backend HTTP port (host is strictly `127.0.0.1`) |
| `FOXET_WHISPER_MODEL` | `base` | `faster-whisper` model size/path |
| `FOXET_WHISPER_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `FOXET_WHISPER_COMPUTE_TYPE` | `auto` | `auto` (`float16` on CUDA, `int8` on CPU) or explicit CTranslate2 compute type |
| `FOXET_WHISPER_CPU_THREADS` | Detected core count | Explicit CPU threads passed to `WhisperModel` |
| `FOXET_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Default Gemini model (`gemini-4-hydrogen` supported via env or Settings modal) |

## Quickstart

### Backend

```bash
cd backend
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Export canonical JSON schema
python scripts/export_schema.py

# Run pytest suite (isolated tmp_path, zero external calls)
pytest -v

# Start local API server (strictly 127.0.0.1:8000)
python -m app.main
```

### Frontend

```bash
cd frontend
npm install
npm run typecheck
npm run build
npm run dev
```
