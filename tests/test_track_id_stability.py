"""Track IDs must stay on their student: no chain-shift swaps, no drift while missed."""
import numpy as np

from app.ai.detector.models import BoundingBox, Detection
from app.ai.tracker.cost import GATE_COST
from app.ai.tracker.manager import TrackingManager
from app.ai.tracker.matcher import HungarianMatcher


def test_missing_detection_does_not_shift_neighbouring_tracks():
    # Tracks A, B; only B's person is detected (det 0), plus a new person (det 1)
    # to B's right. A's only option is det 0 (borderline); B fits det 0 well and det 1 borderline.
    # Raw costs push the solver to A->0, B->1 (both "acceptable") to dodge A's gated pair.
    cost = np.array([[0.70, GATE_COST],
                     [0.05, 0.75]], dtype=np.float32)
    result = HungarianMatcher(max_cost=0.85).match([None, None], [None, None], cost)
    assert result.matches == [(1, 0)]
    assert result.unmatched_tracks == [0] and result.unmatched_detections == [1]


def _det(x, frame_id):
    return Detection(bbox=BoundingBox(x1=x, y1=100, x2=x + 100, y2=300), confidence=0.9,
                     class_id=0, class_name="person", frame_id=frame_id)


def test_missed_track_holds_its_last_position():
    manager = TrackingManager(reid_enabled=False)
    manager.pose_enabled = manager.mediapipe_enabled = False
    for f in range(6):  # jittery, slowly drifting person -> non-zero velocity
        manager.update([_det(500 + 4 * f, f)], frame=None)
    track = manager.tracks[0]
    last = track.motion.bbox
    for f in range(6, 20):
        manager.update([], frame=None)
    predicted = track.motion.predicted_bbox
    assert abs(predicted.x1 - last.x1) <= 6 and abs(predicted.y1 - last.y1) <= 6  # one predict step before the first miss


def test_student_hidden_for_a_few_seconds_keeps_its_id():
    manager = TrackingManager(reid_enabled=False)
    manager.pose_enabled = manager.mediapipe_enabled = False
    for f in range(6):
        manager.update([_det(500, f)], frame=None)
    tid = manager.tracks[0].track_id
    for f in range(6, 6 + 45):  # ~4.5 s hidden at stride 3
        manager.update([], frame=None)
    manager.update([_det(502, 60)], frame=None)
    assert [t.track_id for t in manager.tracks] == [tid]


def test_lost_tracks_are_not_drawn():
    from app.api.v1.live import _draw_hud
    empty, frame = (np.zeros((400, 600, 3), dtype=np.uint8) for _ in range(2))
    lost = {"track_id": 1, "bbox": [10, 150, 100, 390], "state": "lost"}
    _draw_hud(empty, [], frame_id=1, fps_val=5.0)
    _draw_hud(frame, [lost], frame_id=1, fps_val=5.0)
    assert np.array_equal(frame, empty)
