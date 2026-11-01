"""
Regression tests for the Phase 1 detection-accuracy fixes (docs/FIX_PLAN.md):
head-pose crop/intrinsics, timer reset across occlusion gaps, hands-off noise,
ear-sign / profile head direction, warnings vs violations, and the uncalibrated
ITEM_EXCHANGE fallback.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.ai.behavior.fusion import StudentBehaviorState
from app.ai.behavior.head_pose_3d import MODEL_POINTS_3D, HeadPose3DEstimator, head_keypoints
from app.ai.behavior.orientation import OrientationEstimator
from app.ai.tracker.head_pose import classify_head_direction
from app.services.rule_engine import ConfirmationGapTracker, EventStatus, RuleEngine, RuleLevel
from app.services.violation_service import ViolationService

FRAME_W, FRAME_H = 1920, 1080


# ---------------------------------------------------------------------------
# 1.1 Head pose: full-frame intrinsics, head crop, LEFT/RIGHT before DOWN
# ---------------------------------------------------------------------------

def _project_face(rvec, tvec=(300.0, -350.0, 2500.0)):
    """Project the PnP face model into a 1080p camera (face high in the frame)."""
    camera = HeadPose3DEstimator._camera_matrix(FRAME_W, FRAME_H)
    points, _ = cv2.projectPoints(
        MODEL_POINTS_3D, np.array(rvec, dtype=np.float64), np.array(tvec, dtype=np.float64), camera, np.zeros(4)
    )
    return points.reshape(-1, 2)


def test_frontal_face_off_centre_has_no_pitch_bias():
    yaw, pitch, roll, _, _ = HeadPose3DEstimator.pose_from_image_points(_project_face([0, 0, 0]), FRAME_W, FRAME_H)
    assert abs(yaw) < 1.0 and abs(pitch) < 1.0 and abs(roll) < 1.0


def test_turn_while_looking_down_is_classified_as_turn():
    # 30 deg turn plus 10 deg down (writing): must stay RIGHT, not DOWN.
    yaw, pitch, *_ = HeadPose3DEstimator.pose_from_image_points(
        _project_face([np.radians(10), np.radians(-30), 0]), FRAME_W, FRAME_H
    )
    assert yaw == pytest.approx(30.0, abs=2.0)
    assert pitch == pytest.approx(10.0, abs=2.0)
    assert HeadPose3DEstimator._classify_direction(yaw, pitch) == "RIGHT"


def test_classify_direction_prefers_turn_over_down():
    assert HeadPose3DEstimator._classify_direction(30.0, 40.0) == "RIGHT"
    assert HeadPose3DEstimator._classify_direction(-30.0, 40.0) == "LEFT"
    assert HeadPose3DEstimator._classify_direction(5.0, 40.0) == "DOWN"
    assert HeadPose3DEstimator._classify_direction(5.0, 5.0) == "CENTER"


def _bare_estimator(padding=0):
    est = HeadPose3DEstimator.__new__(HeadPose3DEstimator)
    est._padding = padding
    return est


def test_crop_face_centres_on_head_keypoints():
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    kpts = np.zeros((17, 3))
    kpts[0] = (500, 200, 0.9)   # nose
    kpts[1] = (520, 190, 0.9)   # left eye
    kpts[2] = (480, 190, 0.9)   # right eye
    roi, (ox, oy) = _bare_estimator()._crop_face(frame, (400, 150, 600, 600), kpts)
    h, w = roi.shape[:2]
    assert w < 200 and h < 450          # much smaller than the person box
    assert ox <= 480 and ox + w >= 520  # contains both eyes
    assert oy <= 190 and oy + h >= 200


def test_crop_face_falls_back_to_top_square():
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    roi, offset = _bare_estimator()._crop_face(frame, (400, 150, 600, 600), None)
    assert offset == (400, 150)
    assert roi.shape[:2] == (200, 200)


def test_head_keypoints_filters_low_confidence():
    kpts = np.zeros((17, 3))
    kpts[0] = (10, 10, 0.9)
    kpts[1] = (12, 9, 0.1)
    assert head_keypoints(kpts).tolist() == [[10.0, 10.0]]
    assert head_keypoints(None) is None


# ---------------------------------------------------------------------------
# 1.2 Occlusion gaps restart rule timers
# ---------------------------------------------------------------------------

def _state(student_id, t, left="INSIDE", right="INSIDE", frame_id=None, bbox=(0, 0, 200, 300)):
    return StudentBehaviorState(
        student_id=student_id,
        frame_id=frame_id if frame_id is not None else int(t * 10),
        timestamp=t,
        track_bbox=bbox,
        head_direction="CENTER",
        left_wrist_status=left,
        right_wrist_status=right,
    )


def test_confirmation_gap_tracker():
    gaps = ConfirmationGapTracker(1.0)
    assert gaps.confirmed(1, 0.0, 0) is None
    gaps.unconfirmed(1, 0.5)
    assert gaps.confirmed(1, 1.2, 12) is None        # away 0.7 s: keep timers
    gaps.unconfirmed(1, 2.0)
    gaps.unconfirmed(1, 3.0)                          # first lost time is kept
    assert gaps.confirmed(1, 4.0, 40) == (1.2, 12)    # away 2 s: reset at last sighting
    gaps.forget(1)
    assert gaps.confirmed(1, 9.0, 90) is None


def test_occlusion_gap_does_not_count_as_hands_off_time():
    engine = RuleEngine(desk_map={})
    gaps = ConfirmationGapTracker(1.0)
    ended = []

    def confirmed_frame(t):
        reset_at = gaps.confirmed(7, t, int(t * 10))
        if reset_at is not None:
            ended.extend(engine.reset_student(7, end_time=reset_at[0], end_frame=reset_at[1]))
        return engine.evaluate(_state(7, t, left="OUTSIDE"), timestamp=t)

    for i in range(26):                   # 2.5 s outside -> YELLOW incident open
        confirmed_frame(round(i * 0.1, 1))
    assert engine.get_student_result(7).hands_off_desk.level == RuleLevel.YELLOW

    for lost_t in (2.6, 3.5, 5.0, 6.0):   # occluded / lost for 4 s
        gaps.unconfirmed(7, lost_t)

    events = confirmed_frame(6.1)
    assert engine.get_student_result(7).hands_off_desk.level == RuleLevel.GREEN
    assert not any(e.status == EventStatus.ACTIVE for e in events)
    assert len(ended) == 1 and ended[0].event_end == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 1.3 Hands-off: grace for wrist dropout, reach region
# ---------------------------------------------------------------------------

def test_short_wrist_dropout_keeps_hands_off_running():
    engine = RuleEngine(desk_map={})
    for t in (0.0, 0.5, 1.0):
        engine.evaluate(_state(1, t, left="OUTSIDE"), timestamp=t)
    engine.evaluate(_state(1, 1.3, left="UNKNOWN", right="UNKNOWN"), timestamp=1.3)
    engine.evaluate(_state(1, 2.0, left="OUTSIDE"), timestamp=2.0)
    result = engine.get_student_result(1).hands_off_desk
    assert result.level == RuleLevel.YELLOW and result.duration == pytest.approx(2.0)


def test_long_wrist_dropout_resets_hands_off():
    engine = RuleEngine(desk_map={})
    for t in (0.0, 0.5, 1.0):
        engine.evaluate(_state(1, t, left="OUTSIDE"), timestamp=t)
    engine.evaluate(_state(1, 2.0, left="UNKNOWN", right="UNKNOWN"), timestamp=2.0)
    assert engine.get_student_result(1).hands_off_desk.level == RuleLevel.GREEN


def _fake_track(frame_id, keypoints, bbox=(100.0, 50.0, 300.0, 400.0)):
    det = SimpleNamespace(
        frame_id=frame_id,
        metadata={"keypoints": keypoints},
        bbox=SimpleNamespace(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3]),
    )
    return SimpleNamespace(last_detection=det)


def test_wrist_region_from_shoulders():
    from app.ai.behavior.schemas import check_wrist_containment
    from app.api.v1.live import _wrist_region, _wrists_from_track

    kpts = np.zeros((17, 3))
    kpts[5] = (240, 150, 0.9)   # left shoulder (image-right)
    kpts[6] = (160, 150, 0.9)   # right shoulder
    kpts[9] = (200, 300, 0.9)   # wrist on the desk in front
    kpts[10] = (420, 260, 0.9)  # wrist reaching far to the side
    track = _fake_track(5, kpts)

    region = _wrist_region(track, 5)
    lw, rw = _wrists_from_track(track, 5)
    assert check_wrist_containment(lw, region) == "INSIDE"
    assert check_wrist_containment(rw, region) == "OUTSIDE"
    raised = (200.0, 10.0, 0.9)  # raised hand is not "off the desk"
    assert check_wrist_containment(raised, region) == "INSIDE"

    # Stale detection (not this frame): no wrists, no region.
    assert _wrists_from_track(track, 6) == (None, None)
    assert _wrist_region(track, 6) is None
    # Shoulders not visible: region unknown.
    kpts[5, 2] = 0.1
    assert _wrist_region(track, 5) is None


# ---------------------------------------------------------------------------
# 1.4 / 1.5 Ear sign and profile head direction
# ---------------------------------------------------------------------------

def test_single_ear_score_sign():
    est = OrientationEstimator()
    # Only the person's left ear visible = nose turned to image-left = LEFT (negative).
    assert est._ear_score((100.0, 100.0), (120.0, 100.0), None) < 0
    assert est._ear_score((100.0, 100.0), None, (80.0, 100.0)) > 0


def test_profile_turn_is_not_unknown():
    left_profile = {
        "nose": (80.0, 100.0, 0.9),
        "left_eye": (100.0, 95.0, 0.9),
        "right_eye": (0.0, 0.0, 0.05),
        "left_ear": (125.0, 100.0, 0.8),
        "right_ear": (0.0, 0.0, 0.05),
    }
    direction, conf = classify_head_direction(left_profile)
    assert direction == "LEFT" and conf > 0.3

    right_profile = {
        "nose": (120.0, 100.0, 0.9),
        "left_eye": (0.0, 0.0, 0.05),
        "right_eye": (100.0, 95.0, 0.9),
        "left_ear": (0.0, 0.0, 0.05),
        "right_ear": (75.0, 100.0, 0.8),
    }
    assert classify_head_direction(right_profile)[0] == "RIGHT"


def test_ear_pair_offset_uses_eye_scale():
    # Eyes not visible; nose 1/8 of the inter-ear distance off-centre = 1/4 inter-eye.
    kpts = {
        "nose": (110.0, 100.0, 0.9),
        "left_eye": (0.0, 0.0, 0.05),
        "right_eye": (0.0, 0.0, 0.05),
        "left_ear": (140.0, 100.0, 0.8),
        "right_ear": (60.0, 100.0, 0.8),
    }
    assert classify_head_direction(kpts, offset_threshold=0.20)[0] == "RIGHT"


# ---------------------------------------------------------------------------
# 1.6 YELLOW-only warnings are not violations
# ---------------------------------------------------------------------------

def test_warnings_are_not_counted_as_violations(tmp_path):
    engine = RuleEngine(desk_map={})
    for t in np.arange(0.0, 2.6, 0.1):       # student 1: YELLOW only
        engine.evaluate(_state(1, float(t), left="OUTSIDE"), timestamp=float(t))
    for t in np.arange(0.0, 3.6, 0.1):       # student 2: reaches RED
        engine.evaluate(_state(2, float(t), left="OUTSIDE"), timestamp=float(t))

    service = ViolationService(base_evidence_dir=tmp_path / "evidence", database_path=tmp_path / "db.sqlite3")
    for ev in engine.get_open_events():
        service.upsert_event(ev, session_id="s1")

    assert service.count_events() == 1
    assert service.count_events(include_warnings=True) == 2
    assert [item["event"].student_id for item in service.list_events()] == [2]
    summary = service.get_summary()
    assert summary["total_violations"] == 1 and summary["total_warnings"] == 1

    # Once ended, a YELLOW-only incident is still a warning, a RED one a violation.
    for ev in engine.finalize_active_events(end_time=4.0):
        service.upsert_event(ev, session_id="s1")
    assert service.count_events() == 1
    assert service.get_summary()["total_warnings"] == 1


# ---------------------------------------------------------------------------
# 1.7 ITEM_EXCHANGE without desk calibration
# ---------------------------------------------------------------------------

def _student(student_id, bbox, left_wrist):
    return {
        "student_id": student_id,
        "bbox": bbox,
        "left_wrist": left_wrist,
        "right_wrist": None,
        "left_wrist_status": "INSIDE",
        "right_wrist_status": "INSIDE",
        "head_direction": "CENTER",
        "yaw": None,
    }


def _run_exchange(other_wrist):
    engine = RuleEngine(desk_map={})
    me = _student(1, (0.0, 0.0, 200.0, 300.0), (190.0, 200.0, 0.9))
    other = _student(2, (210.0, 0.0, 410.0, 300.0), other_wrist)
    for t in np.arange(0.0, 3.1, 0.1):
        engine.evaluate(dict(me), timestamp=float(t), students=[dict(me), dict(other)])
    return engine.get_student_result(1).item_exchange.level


def test_item_exchange_fires_without_desk_map():
    assert _run_exchange((220.0, 205.0, 0.9)) == RuleLevel.RED


def test_item_exchange_ignores_distant_or_unsure_wrists():
    assert _run_exchange((400.0, 205.0, 0.9)) == RuleLevel.GREEN
    assert _run_exchange((220.0, 205.0, 0.1)) == RuleLevel.GREEN
