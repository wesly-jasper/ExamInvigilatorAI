"""Shared pytest setup.

Runs before any test module is imported, so the backend never touches the
real database at backend/data/invigilation.sqlite3 during tests.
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

SAMPLE_CLIPS = ROOT / "sample_clips"
MODELS_DIR = ROOT / "models"
