"""Regression tests for the Phase 6 cleanup (docs/FIX_PLAN.md)."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.behavior.orientation import OrientationEstimator, OrientationResult
from app.api.v1.live import StudentTrackState
from app.config.settings import Settings


def _kpts(nose, left_eye, right_eye, left_shoulder, right_shoulder):
    kp = np.zeros((17, 3), np.float32)
    for idx, (x, y) in enumerate([nose, left_eye, right_eye, (0, 0), (0, 0), left_shoulder, right_shoulder]):
        if (x, y) != (0, 0):
            kp[idx] = (x, y, 0.9)
    return kp


# ---------------------------------------------------------------------------
# 6.1 Dead behaviour modules are gone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["face", "eyes", "gaze", "hands", "objects", "features", "scheduler"])
def test_dead_behaviour_modules_removed(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"app.ai.behavior.{module}")


def test_live_state_has_no_placeholder_eye_state():
    assert "eye_state" not in StudentTrackState.model_fields
    assert "face_present" in StudentTrackState.model_fields  # real head-detection flag stays


# ---------------------------------------------------------------------------
# 6.2 Orientation
# ---------------------------------------------------------------------------

def test_orientation_is_opt_in():
    assert Settings(_env_file=None).ORIENTATION_ENABLED is False


def test_profile_view_is_not_down():
    # Sideways: shoulders overlap horizontally (15 px span), nose a normal 8 px below the eyes.
    kp = _kpts(nose=(205, 108), left_eye=(200, 100), right_eye=(210, 100),
               left_shoulder=(200, 160), right_shoulder=(215, 160))
    assert OrientationEstimator().estimate(kp).direction != "DOWN"


def test_frontal_head_down_is_still_down():
    kp = _kpts(nose=(200, 130), left_eye=(190, 100), right_eye=(210, 100),
               left_shoulder=(150, 160), right_shoulder=(250, 160))
    assert OrientationEstimator().estimate(kp).direction == "DOWN"


def test_smoothed_result_scores_match_smoothed_direction():
    estimator = OrientationEstimator(history_size=7)
    raw = iter([
        OrientationResult(direction="RIGHT", confidence=0.8, score=0.5),
        OrientationResult(direction="RIGHT", confidence=0.7, score=0.4),
        OrientationResult(direction="RIGHT", confidence=0.9, score=0.6),
        OrientationResult(direction="LEFT", confidence=0.95, score=-0.9),
    ])
    estimator.estimate = lambda keypoints: next(raw)
    results = [estimator.estimate_with_smoothing(1, None) for _ in range(4)]
    last = results[-1]
    assert last.direction == "RIGHT" and last.is_smoothed
    assert last.score == pytest.approx(0.5)  # mean of the RIGHT votes, not the LEFT frame's -0.9
    assert last.confidence == pytest.approx(0.8)
    assert not last.is_down


def test_unknown_orientation_clears_stale_metadata():
    from app.ai.tracker.manager import TrackingManager

    manager = TrackingManager(reid_device="cpu")
    manager.orientation_enabled = True
    manager._orientation_estimator = SimpleNamespace(estimate_with_smoothing=lambda tid, kp: OrientationResult())
    track = SimpleNamespace(track_id=1, metadata={"orientation": "LEFT", "orientation_confidence": 0.9},
                            last_detection=None, orientation_history=[])
    detection = SimpleNamespace(metadata={"keypoints": np.zeros((17, 3))})
    manager._confirmed_matched = lambda match_result, detections: [(track, detection)]
    manager._update_orientation(object(), [detection], None)
    assert "orientation" not in track.metadata and "orientation_confidence" not in track.metadata


# ---------------------------------------------------------------------------
# 6.3 Unused TemporalHistory removed from the live loop
# ---------------------------------------------------------------------------

def test_live_does_not_build_temporal_history():
    from app.api.v1 import live

    assert not hasattr(live, "TemporalHistory")
