"""
Unit and Integration Tests for Phase 9.1 Rules:
Real Head-Pose Classification, Head-Turn Temporal Persistence,
Wrist-Region Bounding Box Containment, and Violation Lifecycle.
"""
import pathlib
import sys
import pytest

_backend_dir = str(pathlib.Path(__file__).resolve().parents[1] / "backend")
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.ai.tracker.head_pose import HeadPoseEstimator
from app.ai.behavior.schemas import check_wrist_containment, HeadPoseObservation, BodyPoseObservation, MovementObservation
from app.ai.behavior.fusion import StudentBehaviorState, BehaviorFusion
from app.services.rule_engine import RuleEngine, EventStatus, MalpracticeEvent
from app.config.settings import settings


def create_test_state(student_id: int, frame_id: int, timestamp: float, track_bbox, head_direction="CENTER", left_wrist_status="INSIDE", right_wrist_status="INSIDE"):
    return StudentBehaviorState(
        student_id=student_id,
        frame_id=frame_id,
        timestamp=timestamp,
        track_bbox=track_bbox,
        head_direction=head_direction,
        left_wrist_status=left_wrist_status,
        right_wrist_status=right_wrist_status,
    )


def test_head_pose_classification():
    """Verify yaw threshold direction mapping to CENTER, LEFT, RIGHT, UNKNOWN."""
    assert HeadPoseEstimator.classify_direction(-25.0) == "LEFT"
    assert HeadPoseEstimator.classify_direction(-20.1) == "LEFT"
    assert HeadPoseEstimator.classify_direction(25.0) == "RIGHT"
    assert HeadPoseEstimator.classify_direction(20.1) == "RIGHT"
    assert HeadPoseEstimator.classify_direction(0.0) == "CENTER"
    assert HeadPoseEstimator.classify_direction(-15.0) == "CENTER"
    assert HeadPoseEstimator.classify_direction(15.0) == "CENTER"
    assert HeadPoseEstimator.classify_direction(None) == "UNKNOWN"


def test_wrist_containment_classification():
    """Verify wrist containment inside person bounding box with confidence thresholding."""
    bbox = [100.0, 100.0, 300.0, 400.0]
    
    # 1. Wrist keypoint inside box with high confidence
    inside_kpt = (200.0, 200.0, 0.90)
    assert check_wrist_containment(inside_kpt, bbox) == "INSIDE"
    
    # 2. Wrist keypoint outside box with high confidence
    outside_kpt = (50.0, 200.0, 0.90)
    assert check_wrist_containment(outside_kpt, bbox) == "OUTSIDE"

    # 3. Wrist keypoint outside box but LOW confidence (<0.30) -> MUST be UNKNOWN
    low_conf_outside_kpt = (50.0, 200.0, 0.20)
    assert check_wrist_containment(low_conf_outside_kpt, bbox) == "UNKNOWN"
    
    # 4. None keypoint -> UNKNOWN
    assert check_wrist_containment(None, bbox) == "UNKNOWN"


def test_head_turn_temporal_persistence_and_violation():
    """Verify HEAD_TURN_LEFT triggers (YELLOW candidate) after exactly 3.0s continuous duration."""
    rule_engine = RuleEngine({"head_turn_duration_seconds": 3.0})
    student_id = 1
    bbox = [100.0, 100.0, 300.0, 400.0]
    
    # Frame 1: t=0.0s - Head turned LEFT
    state_0 = create_test_state(
        student_id=student_id, frame_id=1, timestamp=0.0,
        track_bbox=bbox, head_direction="LEFT", left_wrist_status="INSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_0, timestamp=0.0, frame_id=1)
    assert len(events) == 0, "No violation should be returned at t=0.0s (duration = 0s)"

    # Frame 2: t=2.0s - Head still LEFT (duration = 2.0s < 3.0s)
    state_2 = create_test_state(
        student_id=student_id, frame_id=50, timestamp=2.0,
        track_bbox=bbox, head_direction="LEFT", left_wrist_status="INSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_2, timestamp=2.0, frame_id=50)
    assert len(events) == 0, "No violation should be returned at t=2.0s (duration < 3.0s)"

    # Frame 3: t=3.0s - Head still LEFT (duration = 3.0s >= 3.0s -> VIOLATION!)
    state_3 = create_test_state(
        student_id=student_id, frame_id=75, timestamp=3.0,
        track_bbox=bbox, head_direction="LEFT", left_wrist_status="INSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_3, timestamp=3.0, frame_id=75)
    assert len(events) >= 1, "Violation HEAD_TURN_LEFT should trigger at t=3.0s"
    ev = next(e for e in events if e.rule_id == "HEAD_TURN_LEFT")
    assert ev.student_id == student_id
    # YELLOW is a warning candidate; only RED (2x duration) becomes an ACTIVE violation
    assert ev.status == EventStatus.CANDIDATE
    assert ev.severity.value == "medium"

    # Frame 4: t=6.0s - Head still LEFT (duration = 6.0s = 2x threshold -> RED / ACTIVE)
    state_4 = create_test_state(
        student_id=student_id, frame_id=150, timestamp=6.0,
        track_bbox=bbox, head_direction="LEFT", left_wrist_status="INSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_4, timestamp=6.0, frame_id=150)
    ev = next(e for e in events if e.rule_id == "HEAD_TURN_LEFT")
    assert ev.status == EventStatus.ACTIVE
    assert ev.severity.value == "high"

    # Frame 5: t=7.0s - Head returns to CENTER (Interruption -> ENDED status)
    state_5 = create_test_state(
        student_id=student_id, frame_id=175, timestamp=7.0,
        track_bbox=bbox, head_direction="CENTER", left_wrist_status="INSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_5, timestamp=7.0, frame_id=175)
    ended_evs = [e for e in events if e.rule_id == "HEAD_TURN_LEFT" and e.status == EventStatus.ENDED]
    assert len(ended_evs) == 1, "Violation event should transition to ENDED when head returns to CENTER"


def test_head_turn_interruption_resets_timer():
    """Interruption before 3.0s threshold resets candidate timer."""
    rule_engine = RuleEngine()
    student_id = 2
    bbox = [100.0, 100.0, 300.0, 400.0]

    # t=0.0s to t=2.0s (2.0s LEFT)
    rule_engine.evaluate(create_test_state(student_id=student_id, frame_id=1, timestamp=0.0, track_bbox=bbox, head_direction="LEFT"), timestamp=0.0, frame_id=1)
    rule_engine.evaluate(create_test_state(student_id=student_id, frame_id=50, timestamp=2.0, track_bbox=bbox, head_direction="LEFT"), timestamp=2.0, frame_id=50)

    # t=2.5s: Interruption to CENTER
    rule_engine.evaluate(create_test_state(student_id=student_id, frame_id=62, timestamp=2.5, track_bbox=bbox, head_direction="CENTER"), timestamp=2.5, frame_id=62)

    # t=3.0s to t=5.0s (2.0s LEFT after reset)
    rule_engine.evaluate(create_test_state(student_id=student_id, frame_id=75, timestamp=3.0, track_bbox=bbox, head_direction="LEFT"), timestamp=3.0, frame_id=75)
    events = rule_engine.evaluate(create_test_state(student_id=student_id, frame_id=125, timestamp=5.0, track_bbox=bbox, head_direction="LEFT"), timestamp=5.0, frame_id=125)

    assert not any(e.rule_id == "HEAD_TURN_LEFT" and e.status in (EventStatus.CONFIRMED, EventStatus.ACTIVE) for e in events), \
        "Timer should have reset at t=2.5s; 2.0s elapsed since t=3.0s is insufficient for 3.0s violation"


def test_wrist_outside_temporal_persistence_and_violation():
    """Verify WRIST_OUTSIDE_REGION triggers after 2.0s continuous wrist OUTSIDE (bbox fallback, no desk map)."""
    rule_engine = RuleEngine(desk_map={})
    student_id = 3
    bbox = [100.0, 100.0, 300.0, 400.0]

    # Frame 1: t=0.0s - Left wrist OUTSIDE
    state_0 = create_test_state(
        student_id=student_id, frame_id=1, timestamp=0.0,
        track_bbox=bbox, head_direction="CENTER", left_wrist_status="OUTSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_0, timestamp=0.0, frame_id=1)
    assert len(events) == 0, "No violation at t=0.0s"

    # Frame 2: t=1.5s - Left wrist OUTSIDE (1.5s < 2.0s)
    state_1 = create_test_state(
        student_id=student_id, frame_id=37, timestamp=1.5,
        track_bbox=bbox, head_direction="CENTER", left_wrist_status="OUTSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_1, timestamp=1.5, frame_id=37)
    assert len(events) == 0, "No violation at t=1.5s"

    # Frame 3: t=2.0s - Left wrist OUTSIDE (2.0s >= 2.0s -> VIOLATION!)
    state_2 = create_test_state(
        student_id=student_id, frame_id=50, timestamp=2.0,
        track_bbox=bbox, head_direction="CENTER", left_wrist_status="OUTSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_2, timestamp=2.0, frame_id=50)
    assert len(events) >= 1
    ev = next(e for e in events if e.rule_id == "WRIST_OUTSIDE_REGION")
    assert ev.student_id == student_id
    assert ev.severity.value == "medium"


def test_independent_wrist_tracking_and_low_confidence():
    """Verify UNKNOWN wrist status never triggers violation."""
    rule_engine = RuleEngine()
    student_id = 4
    bbox = [100.0, 100.0, 300.0, 400.0]

    # 5 seconds of UNKNOWN wrist status
    for t_step in range(6):
        t = float(t_step)
        state = create_test_state(
            student_id=student_id, frame_id=t_step * 25, timestamp=t,
            track_bbox=bbox, head_direction="CENTER", left_wrist_status="UNKNOWN", right_wrist_status="UNKNOWN"
        )
        events = rule_engine.evaluate(state, timestamp=t, frame_id=t_step * 25)
        assert not any(e.rule_id == "WRIST_OUTSIDE_REGION" for e in events), "UNKNOWN wrist status must never trigger violation"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
