"""Tests for local Settings API persistence, masking, Windows chmod safety, and host security."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import DEFAULT_GEMINI_MODEL, AppConfig
from app.main import create_app
from app.storage.settings_store import _chmod_owner_only


def test_settings_persistence_masking_and_partial_updates(
    api_client: TestClient,
    isolated_config: AppConfig,
) -> None:
    # Initial GET returns unconfigured masked state and default gemini-3.5-flash-lite.
    initial = api_client.get("/api/settings")
    assert initial.status_code == 200
    body = initial.json()
    assert body["keys"]["coverr"] == {"configured": False, "masked": None}
    assert body["keys"]["pixabay"] == {"configured": False, "masked": None}
    assert body["keys"]["smithsonian"] == {"configured": False, "masked": None}
    assert body["keys"]["europeana"] == {"configured": False, "masked": None}
    assert body["keys"]["gemini"] == {"configured": False, "masked": None}
    assert len(body["ai_providers"]) == 7
    assert body["gemini_model"] == DEFAULT_GEMINI_MODEL
    assert body["default_gemini_model"] == "gemini-3.5-flash-lite"
    assert "gemini-4-hydrogen" in body["available_gemini_models"]

    # PUT saves keys to isolated tmp_path config.json and strictly masks them in response.
    raw_coverr = "cv_secret_key_1234567890"
    raw_pixabay = "pb_secret_key_abcdefghij"
    raw_gemini = "AIzaSySecretGeminiKey9999"

    put_resp = api_client.put(
        "/api/settings",
        json={
            "coverr_api_key": raw_coverr,
            "pixabay_api_key": raw_pixabay,
            "gemini_api_key": raw_gemini,
            "gemini_model": "gemini-4-hydrogen",
        },
    )
    assert put_resp.status_code == 200
    put_text = put_resp.text
    assert raw_coverr not in put_text
    assert raw_pixabay not in put_text
    assert raw_gemini not in put_text

    put_json = put_resp.json()
    assert put_json["keys"]["coverr"] == {"configured": True, "masked": "••••••••7890"}
    assert put_json["keys"]["pixabay"] == {"configured": True, "masked": "••••••••ghij"}
    assert put_json["keys"]["gemini"] == {"configured": True, "masked": "••••••••9999"}
    assert put_json["gemini_model"] == "gemini-4-hydrogen"
    assert put_json["gemini_model_override"] == "gemini-4-hydrogen"

    # GET never leaks raw keys either.
    get_resp = api_client.get("/api/settings")
    assert get_resp.status_code == 200
    assert raw_coverr not in get_resp.text
    assert raw_pixabay not in get_resp.text
    assert raw_gemini not in get_resp.text
    assert get_resp.json()["keys"]["gemini"]["masked"] == "••••••••9999"

    # Config file exists on disk inside tmp_path with raw keys stored locally.
    assert isolated_config.config_file.exists()
    disk_payload = json.loads(isolated_config.config_file.read_text(encoding="utf-8"))
    assert disk_payload["coverr_api_key"] == raw_coverr
    g1_slot = next(s for s in disk_payload["ai_providers"] if s["id"] == "gemini_1")
    assert g1_slot["api_key"] == raw_gemini
    assert g1_slot["model"] == "gemini-4-hydrogen"
    if os.name != "nt":
        assert (isolated_config.config_file.stat().st_mode & 0o777) == 0o600

    # Partial update leaves omitted keys intact and clears explicit empty strings.
    clear_resp = api_client.put(
        "/api/settings",
        json={"pixabay_api_key": "", "gemini_model": ""},
    )
    assert clear_resp.status_code == 200
    clear_json = clear_resp.json()
    assert clear_json["keys"]["coverr"] == {"configured": True, "masked": "••••••••7890"}
    assert clear_json["keys"]["pixabay"] == {"configured": False, "masked": None}
    assert clear_json["keys"]["gemini"] == {"configured": True, "masked": "••••••••9999"}
    assert clear_json["gemini_model"] == "gemini-3.5-flash-lite"
    assert clear_json["gemini_model_override"] is None


def test_chmod_guard_skips_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "config.json"
    target.write_text("{}", encoding="utf-8")

    monkeypatch.setattr("app.storage.settings_store.os.name", "nt")

    def fail_if_called(*_args, **_kwargs) -> None:
        raise AssertionError("os.chmod should not be called on Windows (os.name == 'nt')")

    monkeypatch.setattr("app.storage.settings_store.os.chmod", fail_if_called)
    _chmod_owner_only(target)


def test_trusted_host_middleware_and_strict_loopback_bind(
    isolated_config: AppConfig,
) -> None:
    app = create_app(isolated_config)

    with TestClient(app, base_url="http://127.0.0.1:8000") as loopback_client:
        assert loopback_client.get("/api/health").status_code == 200

    with TestClient(app, base_url="http://localhost:8000") as localhost_client:
        assert localhost_client.get("/api/health").status_code == 200

    with TestClient(app, base_url="http://evil.example.com") as untrusted_client:
        bad = untrusted_client.get("/api/health")
        assert bad.status_code == 400

    with pytest.raises(ValueError, match="127.0.0.1"):
        AppConfig(data_dir=isolated_config.data_dir, host="0.0.0.0")
