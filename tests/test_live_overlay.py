import pathlib
import sys


_backend_dir = str(pathlib.Path(__file__).resolve().parents[1] / "backend")
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.api.v1.live_overlay import count_active_violations


def test_active_violation_count_uses_current_student_overlay_data():
    students = [
        {"track_id": 1, "violation_active": True, "active_violations": ["HEAD_TURN_LEFT", "WHISPERING"]},
        {"track_id": 2, "violation_active": True, "active_violations": []},
        {"track_id": 3, "violation_active": False, "active_violations": []},
    ]

    assert count_active_violations(students) == 3


def test_active_violation_count_handles_missing_or_malformed_overlay_fields():
    students = [
        None,
        {"track_id": 1},
        {"track_id": 2, "violation_active": True},
        {"track_id": 3, "violation_active": False, "active_violations": "not-a-list"},
    ]

    assert count_active_violations(students) == 1
