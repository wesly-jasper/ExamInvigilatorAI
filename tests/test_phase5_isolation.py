"""Phase 5: the test suite must never read or write the project's real data."""
from pathlib import Path

from app.api.v1 import live, video
from app.config.settings import PROJECT_ROOT, resolve_project_path, settings
from app.services.violation_service import violation_service


def _outside_repo(path) -> bool:
    return not Path(path).resolve().is_relative_to(PROJECT_ROOT.resolve())


def test_data_paths_point_outside_the_repository():
    for name in ("DATABASE_PATH", "EVIDENCE_DIR", "UPLOAD_DIR", "PROCESSED_VIDEO_DIR", "LOG_DIR"):
        assert _outside_repo(resolve_project_path(getattr(settings, name))), name
    assert _outside_repo(violation_service.database_path)
    assert _outside_repo(violation_service.base_dir)
    assert _outside_repo(video.UPLOAD_DIR)
    assert _outside_repo(live.PROCESSED_DIR)


def test_background_cleanup_disabled_under_tests():
    assert violation_service.schedule_cleanup() is False
    assert violation_service.media_dirs == []
