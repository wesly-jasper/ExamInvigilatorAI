"""Regression tests for the Phase 4 configuration fixes (docs/FIX_PLAN.md)."""
from pathlib import Path

import app.config.settings as settings_module
from app.config.settings import PROJECT_ROOT, Settings, settings

ROOT = Path(__file__).resolve().parents[1]


def test_env_file_is_read_from_repo_root():
    assert Path(Settings.model_config["env_file"]) == PROJECT_ROOT / ".env"


def test_default_cors_allows_dashboard_origin(monkeypatch):
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    origins = Settings(_env_file=None).cors_origins
    assert "http://localhost:8080" in origins and "http://127.0.0.1:8080" in origins


def test_cors_origins_from_environment(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    assert Settings(_env_file=None).cors_origins == ["https://a.example", "https://b.example"]


def test_unused_settings_removed():
    fields = Settings.model_fields
    assert "CONFIDENCE_THRESHOLD" not in fields and "YOLO_POSE" not in fields
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "CONFIDENCE_THRESHOLD" not in example and "YOLO_POSE" not in example


def test_example_env_keys_are_real_settings():
    keys = [
        line.split("=", 1)[0].lstrip("# ").strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line and line.lstrip("# ").split("=", 1)[0].strip().isupper()
    ]
    assert keys and all(key in Settings.model_fields for key in keys), keys


def test_diagnostic_log_defaults_to_log_dir(monkeypatch):
    monkeypatch.setattr(settings, "DIAGNOSTIC_LOG_PATH", None)
    monkeypatch.setattr(settings, "LOG_DIR", "some_logs")
    assert settings_module.diagnostic_log_path() == PROJECT_ROOT / "some_logs" / "tracking_diagnostic.log"
    monkeypatch.setattr(settings, "DIAGNOSTIC_LOG_PATH", "elsewhere/diag.log")
    assert settings_module.diagnostic_log_path() == PROJECT_ROOT / "elsewhere" / "diag.log"
