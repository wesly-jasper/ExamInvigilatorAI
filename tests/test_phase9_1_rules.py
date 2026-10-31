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


@pytest.fixture
def absolute_yaw(monkeypatch):
    """These tests drive PEEPING from head_direction labels (no yaw samples), i.e.
    absolute direction classification. Peeping is judged relative to a per-student
    yaw baseline by default (settings.PEEPING_RELATIVE_YAW), so switch that off
    before constructing the engine."""
    monkeypatch.setattr(settings, "PEEPING_RELATIVE_YAW", False)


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


def test_head_turn_temporal_persistence_and_violation(absolute_yaw):
    """PEEPING (head LEFT) lifecycle on ONE event: candidate at YELLOW -> active at RED -> ended."""
    # Legacy key head_turn_duration_seconds aliases the PEEPING YELLOW threshold.
    rule_engine = RuleEngine({"head_turn_duration_seconds": 3.0, "peeping_red": 6.0})
    assert rule_engine.config["peeping_yellow"] == 3.0 and rule_engine.config["peeping_red"] == 6.0
    student_id = 1
    bbox = [100.0, 100.0, 300.0, 400.0]

    def step(fid, t, direction):
        state = create_test_state(
            student_id=student_id, frame_id=fid, timestamp=t,
            track_bbox=bbox, head_direction=direction, left_wrist_status="INSIDE", right_wrist_status="INSIDE"
        )
        return rule_engine.evaluate(state, timestamp=t, frame_id=fid)

    assert step(1, 0.0, "LEFT") == [], "No event at t=0.0s (duration = 0s)"
    assert step(50, 2.0, "LEFT") == [], "No event at t=2.0s (duration < 3.0s YELLOW)"

    # t=3.0s: YELLOW -> candidate (warning), severity medium
    events = step(75, 3.0, "LEFT")
    assert len(events) == 1
    ev = events[0]
    assert ev.rule_id == ev.event_type == "PEEPING"
    assert ev.student_id == student_id
    assert ev.status == EventStatus.CANDIDATE
    assert ev.severity.value == "medium"
    assert ev.evidence["direction"] == "LEFT"
    assert ev.event_start == 0.0 and ev.start_frame == 1
    assert rule_engine.get_active_events() == []

    # In between: nothing new is emitted
    assert step(100, 4.0, "LEFT") == []

    # t=6.0s: RED -> the SAME event upgraded to active, severity high
    events = step(150, 6.0, "LEFT")
    assert len(events) == 1
    assert events[0] is ev
    assert ev.status == EventStatus.ACTIVE
    assert ev.severity.value == "high"
    assert rule_engine.get_active_events() == [ev]

    # t=7.0s: back to CENTER -> same event ended
    events = step(175, 7.0, "CENTER")
    assert len(events) == 1 and events[0] is ev
    assert ev.status == EventStatus.ENDED
    assert ev.event_end == 7.0 and abs(ev.duration - 7.0) < 1e-9
    assert rule_engine.get_active_events() == []
    # Every emitted event uses the canonical rule ids only (no HEAD_TURN_* aliases)
    assert all(e.rule_id in ("HANDS_OFF_DESK", "PEEPING", "ITEM_EXCHANGE") for e in rule_engine.get_history())


def test_head_turn_interruption_resets_timer(absolute_yaw):
    """Interruption before the YELLOW threshold resets the peeping timer."""
    rule_engine = RuleEngine()
    student_id = 2
    bbox = [100.0, 100.0, 300.0, 400.0]
    collected = []

    def step(fid, t, direction):
        collected.extend(rule_engine.evaluate(
            create_test_state(student_id=student_id, frame_id=fid, timestamp=t, track_bbox=bbox, head_direction=direction),
            timestamp=t, frame_id=fid))

    # t=0.0s to t=1.5s LEFT (< 2.0s YELLOW)
    step(1, 0.0, "LEFT")
    step(37, 1.5, "LEFT")
    # t=1.8s: interruption to CENTER
    step(45, 1.8, "CENTER")
    # t=2.0s to t=3.9s LEFT again (1.9s after reset)
    step(50, 2.0, "LEFT")
    step(97, 3.9, "LEFT")
    assert collected == [], "Timer should have reset at t=1.8s; 1.9s since t=2.0s is below YELLOW"
    # Control: without the interruption the same span would have produced a candidate
    step(100, 4.0, "LEFT")
    assert len(collected) == 1 and collected[0].status == EventStatus.CANDIDATE
    assert collected[0].event_start == 2.0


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
    assert len(events) == 1
    ev = events[0]
    assert ev.rule_id == ev.event_type == "HANDS_OFF_DESK"
    assert ev.student_id == student_id
    assert ev.status == EventStatus.CANDIDATE
    assert ev.severity.value == "medium"

    # Frame 4: t=3.0s - RED: same event becomes active; HANDS_OFF_DESK stays medium
    state_3 = create_test_state(
        student_id=student_id, frame_id=75, timestamp=3.0,
        track_bbox=bbox, head_direction="CENTER", left_wrist_status="OUTSIDE", right_wrist_status="INSIDE"
    )
    events = rule_engine.evaluate(state_3, timestamp=3.0, frame_id=75)
    assert len(events) == 1 and events[0] is ev
    assert ev.status == EventStatus.ACTIVE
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
        assert events == [], "UNKNOWN wrist status must never trigger violation"
    assert rule_engine.get_student_result(student_id).hands_off_desk.level.value == "GREEN"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
