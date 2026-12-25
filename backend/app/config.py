"""Runtime configuration and hardware-aware settings for Foxet."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from platformdirs import user_data_dir

TIMELINE_SCHEMA_VERSION = "1.2.0"
ALLOWED_BIND_HOST = "127.0.0.1"
ALLOWED_TRUSTED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost")
DEFAULT_PORT = 8000
FOXET_USER_AGENT = "Foxet/1.0 (https://github.com/ItzMASB/foxet)"

DEFAULT_WHISPER_MODEL = "base"
DEFAULT_WHISPER_DEVICE = "auto"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
)
DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_VISUAL_SCORING_MODE = "full"
DEFAULT_LOCAL_VLM_URL = os.getenv("FOXET_LOCAL_VLM_URL", "").strip() or None
BENCHMARK_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
DEFAULT_EXPORT_FPS = 30

MIN_HD_RESOLUTION_BY_FORMAT: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (720, 720),
}

LOW_MATCH_SCORE_THRESHOLD = 0.45
MIN_ALTERNATE_SCORE_THRESHOLD = 0.35
MIN_ALTERNATE_MIN_SCORE = MIN_ALTERNATE_SCORE_THRESHOLD
MIN_ALTERNATES_PER_SCENE = 3
PIXABAY_CACHE_TTL_SECONDS = 24 * 60 * 60
ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".wav"})


def detect_available_cpu_threads() -> int:
    """Return the number of CPU cores/threads available to this process."""
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return max(1, len(affinity))
        except OSError:
            pass
    count = os.cpu_count() or 1
    return max(1, int(count))


def is_cuda_available() -> bool:
    """Check whether CTranslate2 detects at least one usable CUDA device."""
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) <= 0:
            return False
        supported_fn = getattr(ctranslate2, "get_supported_compute_types", None)
        if callable(supported_fn):
            supported = supported_fn("cuda")
            return bool(supported)
        return True
    except Exception:
        return False


def preferred_cuda_compute_type() -> str:
    """Select the fastest reliable CUDA compute_type supported (preferring int8_float16 on Pascal/GTX 1060)."""
    try:
        import ctranslate2

        supported_fn = getattr(ctranslate2, "get_supported_compute_types", None)
        if callable(supported_fn):
            supported = {str(item).lower() for item in supported_fn("cuda")}
            if "int8_float16" in supported:
                return "int8_float16"
            if "float16" in supported:
                return "float16"
            if "int8" in supported:
                return "int8"
    except Exception:
        pass
    return "int8_float16"


@dataclass(frozen=True)
class WhisperRuntimeConfig:
    """Resolved hardware-aware runtime parameters for faster-whisper."""

    device: str
    compute_type: str
    cpu_threads: int


def resolve_whisper_runtime(
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
    cpu_threads: Optional[int] = None,
) -> WhisperRuntimeConfig:
    """Resolve Whisper device, compute type, and explicit CPU thread count.

    When device == "auto", selects CUDA (int8_float16/float16) if available, otherwise CPU (int8).
    Always returns a positive explicit cpu_threads count based on available cores.
    """
    raw_device = (device or os.getenv("FOXET_WHISPER_DEVICE") or DEFAULT_WHISPER_DEVICE).strip().lower()
    if raw_device == "auto":
        resolved_device = "cuda" if is_cuda_available() else "cpu"
    elif raw_device in {"cpu", "cuda"}:
        resolved_device = raw_device
    else:
        raise ValueError(f"Unsupported Whisper device '{raw_device}'. Expected 'auto', 'cpu', or 'cuda'.")

    raw_compute = compute_type or os.getenv("FOXET_WHISPER_COMPUTE_TYPE")
    if raw_compute is None or raw_compute.strip().lower() in {"", "auto", "default"}:
        resolved_compute = preferred_cuda_compute_type() if resolved_device == "cuda" else "int8"
    else:
        resolved_compute = raw_compute.strip()

    if cpu_threads is not None:
        resolved_threads = int(cpu_threads)
    else:
        env_threads = os.getenv("FOXET_WHISPER_CPU_THREADS")
        if env_threads is not None and env_threads.strip():
            resolved_threads = int(env_threads.strip())
        else:
            resolved_threads = detect_available_cpu_threads()

    if resolved_threads < 1:
        raise ValueError(f"Whisper cpu_threads must be >= 1, got {resolved_threads}.")

    return WhisperRuntimeConfig(
        device=resolved_device,
        compute_type=resolved_compute,
        cpu_threads=resolved_threads,
    )


def default_data_dir() -> Path:
    """Resolve the local app data directory, respecting FOXET_DATA_DIR."""
    override = os.getenv("FOXET_DATA_DIR")
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve()
    return Path(user_data_dir("foxet", appauthor=False)).resolve()


def _contains_ffmpeg_binaries(path: Path) -> bool:
    for base in ("ffmpeg", "ffprobe"):
        for name in (f"{base}.exe", base) if sys.platform == "win32" else (base, f"{base}.exe"):
            if (path / name).is_file():
                return True
    return False


def resolve_bundled_bin_dir() -> Optional[Path]:
    """Locate bundled FFmpeg/FFprobe binary directory from env var or executable location."""
    env_bin = os.getenv("FOXET_BIN_DIR", "").strip()
    if env_bin:
        try:
            resolved_env = Path(env_bin).expanduser().resolve()
            if resolved_env.is_dir():
                return resolved_env
        except OSError:
            pass

    exe_dir = Path(sys.executable).resolve().parent
    candidates: list[Path] = [
        exe_dir / "bin",
        exe_dir.parent / "bin",
        exe_dir.parent.parent / "bin",
    ]

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(str(meipass)) / "bin")

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_dir() and _contains_ffmpeg_binaries(resolved):
                return resolved
        except OSError:
            continue
    return None


@dataclass
class AppConfig:
    """Application runtime configuration with strict loopback binding."""

    data_dir: Path = field(default_factory=default_data_dir)
    host: str = ALLOWED_BIND_HOST
    port: int = field(default_factory=lambda: int(os.getenv("FOXET_PORT", str(DEFAULT_PORT))))
    whisper_model: str = field(
        default_factory=lambda: os.getenv("FOXET_WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL
    )
    whisper_device: str = field(
        default_factory=lambda: os.getenv("FOXET_WHISPER_DEVICE", DEFAULT_WHISPER_DEVICE).strip() or DEFAULT_WHISPER_DEVICE
    )
    whisper_compute_type: Optional[str] = field(
        default_factory=lambda: os.getenv("FOXET_WHISPER_COMPUTE_TYPE")
    )
    whisper_cpu_threads: Optional[int] = field(
        default_factory=lambda: (
            int(os.environ["FOXET_WHISPER_CPU_THREADS"])
            if os.getenv("FOXET_WHISPER_CPU_THREADS", "").strip()
            else None
        )
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("FOXET_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    )
    visual_scoring_mode: str = field(
        default_factory=lambda: (
            os.getenv("FOXET_VISUAL_SCORING_MODE", DEFAULT_VISUAL_SCORING_MODE).strip().lower()
            or DEFAULT_VISUAL_SCORING_MODE
        )
    )
    local_vlm_url: Optional[str] = field(
        default_factory=lambda: os.getenv("FOXET_LOCAL_VLM_URL", "").strip() or None
    )

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        if self.host != ALLOWED_BIND_HOST:
            raise ValueError(
                f"Foxet backend must bind strictly to {ALLOWED_BIND_HOST!r}; got {self.host!r}."
            )
        if not (1 <= int(self.port) <= 65535):
            raise ValueError(f"Port must be between 1 and 65535, got {self.port}.")
        self.port = int(self.port)
        mode = self.visual_scoring_mode.strip().lower()
        if mode not in {"gemini_vision", "full", "lite"}:
            raise ValueError(
                f"Unsupported visual_scoring_mode '{self.visual_scoring_mode}'. Expected 'gemini_vision', 'full', or 'lite'."
            )
        self.visual_scoring_mode = mode

    @property
    def config_file(self) -> Path:
        return self.data_dir / "config.json"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def ffmpeg_cache_file(self) -> Path:
        return self.data_dir / "ffmpeg_benchmark_cache.json"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def pixabay_cache_dir(self) -> Path:
        return self.cache_dir / "pixabay"

    @property
    def media_library_file(self) -> Path:
        return self.data_dir / "media_library.json"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def backend_log_file(self) -> Path:
        return self.logs_dir / "backend.log"

    @property
    def desktop_log_file(self) -> Path:
        return self.logs_dir / "desktop.log"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.pixabay_cache_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def resolve_whisper_runtime(self) -> WhisperRuntimeConfig:
        return resolve_whisper_runtime(
            device=self.whisper_device,
            compute_type=self.whisper_compute_type,
            cpu_threads=self.whisper_cpu_threads,
        )
