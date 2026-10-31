"""Shared pytest setup.

Runs before any test module is imported, so the backend never touches real
data during tests: the database, evidence clips, uploads, processed videos and
logs all go to a temporary directory, and retention cleanup is disabled.
"""
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

_TEST_DATA_DIR = pathlib.Path(tempfile.mkdtemp(prefix="invigilation_tests_"))
os.environ["INVIGILATION_TESTING"] = "1"
os.environ["DATABASE_PATH"] = str(_TEST_DATA_DIR / "invigilation_test.sqlite3")
os.environ["EVIDENCE_DIR"] = str(_TEST_DATA_DIR / "evidence")
os.environ["UPLOAD_DIR"] = str(_TEST_DATA_DIR / "uploads")
os.environ["PROCESSED_VIDEO_DIR"] = str(_TEST_DATA_DIR / "processed")
os.environ["LOG_DIR"] = str(_TEST_DATA_DIR / "logs")

SAMPLE_CLIPS = ROOT / "sample_clips"
MODELS_DIR = ROOT / "models"
