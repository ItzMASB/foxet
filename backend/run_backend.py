"""PyInstaller entrypoint for Foxet's bundled FastAPI backend server."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    backend_dir = Path(__file__).resolve().parent
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
