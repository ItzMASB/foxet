# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for Foxet backend sidecar."""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

BACKEND_DIR = Path(SPECPATH).resolve()
REPO_ROOT = BACKEND_DIR.parent
SCHEMA_FILE = REPO_ROOT / "schemas" / "timeline.schema.json"

datas = []
binaries = []
hiddenimports = [
    "app",
    "app.main",
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "anyio._backends._asyncio",
    "multipart",
    "python_multipart",
    "google.genai",
    "httpx",
    "platformdirs",
    "pydantic_core",
    "PIL",
]

if SCHEMA_FILE.exists():
    datas.append((str(SCHEMA_FILE), "schemas"))

for pkg in (
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "av",
    "certifi",
    "tokenizers",
    "huggingface_hub",
):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas.extend(pkg_datas)
    binaries.extend(pkg_bins)
    hiddenimports.extend(pkg_hidden)

hiddenimports.extend(collect_submodules("app"))
hiddenimports.extend(collect_submodules("google.genai"))
hiddenimports.extend(collect_submodules("uvicorn"))
hiddenimports.extend(collect_submodules("starlette"))
datas.extend(collect_data_files("uvicorn"))
datas.extend(collect_data_files("fastapi"))

a = Analysis(
    [str(BACKEND_DIR / "run_backend.py")],
    pathex=[str(BACKEND_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="foxet-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="foxet-backend",
)
