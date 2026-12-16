# Foxet Desktop Release & Auto-Updater Guide

Foxet packages as a standalone Windows desktop app (`.exe` NSIS installer) using **Tauri v2**, a bundled PyInstaller backend (`foxet-backend.exe`), and bundled `ffmpeg.exe` / `ffprobe.exe` binaries built automatically in GitHub Actions.

User settings, projects, media uploads, exports, and logs live in `%LOCALAPPDATA%\foxet` and are preserved across installations, updates, and uninstalls.

---

## One-Time Signing Key Setup (Required for Signed Auto-Updates)

1. Generate a Tauri v2 updater keypair (locally or in PowerShell):
   ```powershell
   npx --yes @tauri-apps/cli@^2 signer generate -w $HOME\.tauri\foxet.key
   ```
   This prints:
   - Your **public key** (base64 string)
   - Path to your **private key file** (`$HOME\.tauri\foxet.key`)

2. Paste the **public key** into [`src-tauri/tauri.conf.json`](src-tauri/tauri.conf.json):
   ```json
   "plugins": {
     "updater": {
       "endpoints": [
         "https://github.com/ItzMASB/foxet/releases/latest/download/latest.json"
       ],
       "pubkey": "<PASTE_PUBLIC_KEY_HERE>"
     }
   }
   ```

3. Add GitHub Actions Secrets on `ItzMASB/foxet` (`Settings -> Secrets and variables -> Actions`):
   - `TAURI_SIGNING_PRIVATE_KEY`: full contents of `$HOME\.tauri\foxet.key`
   - `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`: password chosen during key generation (leave blank/omit if generated with `--ci` / empty password)

---

## Shipping a New Release

1. Keep the app version synchronized across:
   - `backend/app/__init__.py`
   - `backend/pyproject.toml`
   - `frontend/package.json`
   - `src-tauri/tauri.conf.json`
   - `src-tauri/Cargo.toml`

2. Commit your changes on `main`, tag the version, and push:
   ```bash
   git tag v1.0.1
   git push origin main v1.0.1
   ```

3. GitHub Actions (`.github/workflows/release-windows.yml`) automatically:
   - Runs backend `pytest -v` and frontend `npm test && npm run typecheck && npm run build`
   - Bundles the backend with PyInstaller (`backend/foxet_backend.spec`)
   - Downloads static Windows `ffmpeg.exe` & `ffprobe.exe`
   - Builds and signs the NSIS installer (`Foxet_<version>_x64-setup.exe` + `.sig`)
   - Generates `latest.json` and publishes everything to the GitHub Release
