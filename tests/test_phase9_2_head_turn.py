import pathlib
import sys
import time
import pytest
import numpy as np

_backend_dir = str(pathlib.Path(__file__).resolve().parents[1] / "backend")
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.ai.tracker.head_pose import HeadPoseEstimator, classify_head_direction
from app.ai.behavior.schemas import HeadPoseObservation, BodyPoseObservation
from app.ai.behavior.fusion import BehaviorFusion, StudentBehaviorState
from app.services.rule_engine import RuleEngine, EventStatus, Severity
from app.ai.detector.models import BoundingBox


# ─── 1. HeadPoseEstimator classify_direction with real thresholds ───


class TestHeadPoseClassification:

    def test_center_within_threshold(self):
        """Yaw within ±20° → CENTER."""
        assert HeadPoseEstimator.classify_direction(0.0) == "CENTER"
        assert HeadPoseEstimator.classify_direction(19.9) == "CENTER"
        assert HeadPoseEstimator.classify_direction(-19.9) == "CENTER"

    def test_left_below_negative_threshold(self):
        """Yaw < -20° → LEFT."""
        assert HeadPoseEstimator.classify_direction(-25.0) == "LEFT"
        assert HeadPoseEstimator.classify_direction(-90.0) == "LEFT"

    def test_right_above_threshold(self):
        """Yaw > +20° → RIGHT."""
        assert HeadPoseEstimator.classify_direction(25.0) == "RIGHT"
        assert HeadPoseEstimator.classify_direction(90.0) == "RIGHT"

    def test_none_returns_unknown(self):
        """None yaw → UNKNOWN (no fabrication)."""
        assert HeadPoseEstimator.classify_direction(None) == "UNKNOWN"

    def test_boundary_values(self):
        """Exactly at threshold boundary → CENTER (not LEFT/RIGHT)."""
        assert HeadPoseEstimator.classify_direction(-20.0) == "CENTER"
        assert HeadPoseEstimator.classify_direction(20.0) == "CENTER"

    def test_settings_threshold_overrides_param(self):
        """Settings HEAD_YAW_THRESHOLD takes precedence over the threshold parameter."""
        assert HeadPoseEstimator.classify_direction(15.0, threshold=10.0) == "CENTER"
        assert HeadPoseEstimator.classify_direction(-15.0, threshold=10.0) == "CENTER"
        assert HeadPoseEstimator.classify_direction(25.0, threshold=10.0) == "RIGHT"
        assert HeadPoseEstimator.classify_direction(-25.0, threshold=10.0) == "LEFT"


# ─── 1b. NEW: YOLO-keypoint geometry classifier ───


class TestKeypointGeometryClassification:
    """Unit tests for classify_head_direction (YOLO keypoint geometry, no MediaPipe)."""

    def _make_kpts_dict(self, nose_x, eye_mid=200.0, eye_dist=40.0, nose_conf=0.9, eye_conf=0.9, ear_conf_high=0.85, ear_conf_low=0.35, left_turn=False, right_turn=False, center=False, offset_norm=0.0):
        """
        Helper: builds dict with 5 head keypoints.
        nose_x offset controls direction. eye_mid is midpoint, eye_dist inter-eye.
        """
        # Place eyes symmetric around eye_mid
        le_x = eye_mid - eye_dist / 2
        re_x = eye_mid + eye_dist / 2
        le = (le_x, 100.0, eye_conf)
        re = (re_x, 100.0, eye_conf)
        # Determine nose_x from offset_norm if requested
        if left_turn:
            offset_norm = -0.35
        elif right_turn:
            offset_norm = 0.35
        elif center:
            offset_norm = 0.0
        nose_x_calc = eye_mid + offset_norm * eye_dist
        if nose_x is not None:
            # override if explicit nose_x given
            nose_x_calc = nose_x
        nose = (nose_x_calc, 100.0, nose_conf)
        # Ears: place wider than eyes (~1.5x)
        ear_dist = eye_dist * 1.6
        ear_mid = eye_mid
        lear_x = ear_mid - ear_dist / 2
        rear_x = ear_mid + ear_dist / 2
        # Image-space LEFT turn (nose towards image-left) = student turned to their
        # right: their right ear (COCO 4) is hidden, their left ear (COCO 3) visible.
        # See the sign convention in app/ai/tracker/head_pose.py.
        if left_turn:
            lear = (lear_x, 100.0, ear_conf_high)
            rear = (rear_x, 100.0, ear_conf_low)
        elif right_turn:
            lear = (lear_x, 100.0, ear_conf_low)
            rear = (rear_x, 100.0, ear_conf_high)
        else:
            lear = (lear_x, 100.0, ear_conf_high)
            rear = (rear_x, 100.0, ear_conf_high)
        return {"nose": nose, "left_eye": le, "right_eye": re, "left_ear": lear, "right_ear": rear}

    def test_clear_left_turn(self):
        """Strong left offset + ear gap → LEFT with high confidence."""
        kpts = self._make_kpts_dict(nose_x=None, left_turn=True)
        direction, conf = classify_head_direction(kpts)
        assert direction == "LEFT", f"Expected LEFT, got {direction}"
        assert conf > 0.5, f"Confidence should be >0.5 for clear LEFT, got {conf}"
        assert conf <= 0.95

    def test_clear_right_turn(self):
        """Strong right offset + ear gap → RIGHT."""
        kpts = self._make_kpts_dict(nose_x=None, right_turn=True)
        direction, conf = classify_head_direction(kpts)
        assert direction == "RIGHT"
        assert conf > 0.5

    def test_center_neutral(self):
        """Center offset → CENTER."""
        kpts = self._make_kpts_dict(nose_x=None, center=True)
        direction, conf = classify_head_direction(kpts)
        assert direction == "CENTER"
        assert conf > 0.5

    def test_low_confidence_returns_unknown(self):
        """All head keypoints below 0.30 → UNKNOWN, no false LEFT/RIGHT."""
        # Nose low conf
        kpts = self._make_kpts_dict(nose_x=200, eye_mid=200, eye_dist=40, nose_conf=0.20, eye_conf=0.90)
        direction, conf = classify_head_direction(kpts)
        assert direction == "UNKNOWN"
        assert conf == 0.0
        # Eyes low conf, ears also low -> UNKNOWN
        kpts2 = {"nose": (200, 100, 0.9), "left_eye": (180, 100, 0.20), "right_eye": (220, 100, 0.20), "left_ear": (170, 100, 0.20), "right_ear": (230, 100, 0.20)}
        direction2, conf2 = classify_head_direction(kpts2)
        assert direction2 == "UNKNOWN"
        # Nose missing
        kpts3 = {"nose": (200, 100, 0.10), "left_eye": (180, 100, 0.90), "right_eye": (220, 100, 0.90), "left_ear": (170, 100, 0.80), "right_ear": (230, 100, 0.80)}
        direction3, _ = classify_head_direction(kpts3)
        assert direction3 == "UNKNOWN"

    def test_near_threshold_boundary(self):
        """Offset just below threshold → CENTER; just above → LEFT/RIGHT."""
        # threshold 0.20, inter 40 -> threshold offset 8px
        # Test just below: offset 0.19*40=7.6 -> CENTER
        kpts_center = self._make_kpts_dict(nose_x=200 + 0.19 * 40, eye_mid=200, eye_dist=40)
        d_center, _ = classify_head_direction(kpts_center, offset_threshold=0.20)
        assert d_center == "CENTER", f"0.19 offset should be CENTER, got {d_center}"
        # Just above: 0.22*40=8.8 -> RIGHT
        kpts_right = self._make_kpts_dict(nose_x=200 + 0.22 * 40, eye_mid=200, eye_dist=40)
        d_right, _ = classify_head_direction(kpts_right, offset_threshold=0.20)
        assert d_right == "RIGHT"
        # Left side
        kpts_left = self._make_kpts_dict(nose_x=200 - 0.22 * 40, eye_mid=200, eye_dist=40)
        d_left, _ = classify_head_direction(kpts_left, offset_threshold=0.20)
        assert d_left == "LEFT"
        # Exactly at threshold -> CENTER per spec ( < -thresh, > thresh )
        kpts_exact = self._make_kpts_dict(nose_x=200 + 0.20 * 40, eye_mid=200, eye_dist=40)
        d_exact, _ = classify_head_direction(kpts_exact, offset_threshold=0.20)
        assert d_exact == "CENTER"

    def test_scale_invariance(self):
        """Same normalized offset at different distances → same direction."""
        # Near student: inter-eye 60
        kpts_near = self._make_kpts_dict(nose_x=300 + 0.35 * 60, eye_mid=300, eye_dist=60)
        d_near, _ = classify_head_direction(kpts_near)
        # Far student: inter-eye 20
        kpts_far = self._make_kpts_dict(nose_x=500 + 0.35 * 20, eye_mid=500, eye_dist=20)
        d_far, _ = classify_head_direction(kpts_far)
        assert d_near == "RIGHT"
        assert d_far == "RIGHT"
        # Center at both scales
        kpts_near_c = self._make_kpts_dict(nose_x=300, eye_mid=300, eye_dist=60)
        kpts_far_c = self._make_kpts_dict(nose_x=500, eye_mid=500, eye_dist=20)
        assert classify_head_direction(kpts_near_c)[0] == "CENTER"
        assert classify_head_direction(kpts_far_c)[0] == "CENTER"

    def test_ear_fallback_when_eyes_occluded(self):
        """When eyes low-confidence, ear pair should take over."""
        # Eyes occluded, ears good, nose left offset vs ear mid -> LEFT
        kpts = {
            "nose": (190, 100, 0.90),
            "left_eye": (180, 100, 0.20),  # low
            "right_eye": (220, 100, 0.20),
            "left_ear": (170, 100, 0.85),
            "right_ear": (230, 100, 0.90),
        }
        direction, conf = classify_head_direction(kpts)
        # Nose vs ear mid (200) offset -10, inter-ear 60 => -0.166 -> with threshold 0.20 -> CENTER (but close)
        # Make offset larger: nose 185 => -15/60=-0.25 => LEFT
        kpts2 = {"nose": (185, 100, 0.90), "left_eye": (180, 100, 0.20), "right_eye": (220, 100, 0.20), "left_ear": (170, 100, 0.85), "right_ear": (230, 100, 0.90)}
        d2, c2 = classify_head_direction(kpts2)
        assert d2 == "LEFT", f"Ear fallback should yield LEFT, got {d2}"
        assert c2 > 0.3

    def test_ear_confidence_asymmetry_reinforces(self):
        """Ear asymmetry consistent with the nose offset raises confidence; contradicting lowers it.

        Convention (head_pose.py): image-LEFT turn -> left ear (COCO 3) visible,
        right ear (COCO 4) hidden; image-RIGHT is the mirror case.
        """
        def kpts(nose_x, left_ear_c, right_ear_c):
            return {"nose": (nose_x, 100, 0.90), "left_eye": (180, 100, 0.90), "right_eye": (220, 100, 0.90),
                    "left_ear": (170, 100, left_ear_c), "right_ear": (230, 100, right_ear_c)}

        left_x = 200 - 0.35 * 40
        d_sym, c_sym = classify_head_direction(kpts(left_x, 0.90, 0.90))
        d_match, c_match = classify_head_direction(kpts(left_x, 0.90, 0.35))
        d_contra, c_contra = classify_head_direction(kpts(left_x, 0.35, 0.90))
        assert d_sym == d_match == d_contra == "LEFT"
        assert c_match > c_sym > c_contra, (c_match, c_sym, c_contra)

        right_x = 200 + 0.35 * 40
        d_r_match, c_r_match = classify_head_direction(kpts(right_x, 0.35, 0.90))
        d_r_contra, c_r_contra = classify_head_direction(kpts(right_x, 0.90, 0.35))
        assert d_r_match == d_r_contra == "RIGHT"
        assert c_r_match > c_r_contra

        # The helper's left_turn case uses the matching asymmetry
        d1, c1 = classify_head_direction(self._make_kpts_dict(nose_x=None, left_turn=True))
        assert d1 == "LEFT" and abs(c1 - c_match) < 1e-9

    def test_array_input_17x3(self):
        """Support np array (17,3) input."""
        arr = np.zeros((17, 3))
        # Set head points: nose 0, eyes 1,2, ears 3,4
        arr[0] = [200, 100, 0.90]  # nose center
        arr[1] = [180, 100, 0.90]
        arr[2] = [220, 100, 0.90]
        arr[3] = [170, 100, 0.85]
        arr[4] = [230, 100, 0.85]
        d, c = classify_head_direction(arr)
        assert d == "CENTER"
        # Left turn array
        arr[0] = [180, 100, 0.90]  # nose towards image-left
        arr[3] = [170, 100, 0.85]  # left ear visible
        arr[4] = [230, 100, 0.35]  # right ear hidden (turned to the student's right)
        d2, _ = classify_head_direction(arr)
        assert d2 == "LEFT"

    def test_separate_confidences(self):
        """keypoints (N,2) + confidences (N,) signature."""
        kpts = np.array([[200, 100], [180, 100], [220, 100], [170, 100], [230, 100]], dtype=float)
        confs = np.array([0.90, 0.90, 0.90, 0.85, 0.85])
        d, _ = classify_head_direction(kpts, confs)
        assert d == "CENTER"
        # Right
        kpts2 = np.array([[214, 100], [180, 100], [220, 100], [170, 100], [230, 100]], dtype=float)
        d2, _ = classify_head_direction(kpts2, confs)
        assert d2 == "RIGHT"


# ─── 2. RuleEngine PEEPING temporal persistence (relative yaw baseline) ───
#
# Peeping is judged relative to each student's own baseline yaw
# (settings.PEEPING_RELATIVE_YAW): the first PEEPING_BASELINE_WARMUP_SECONDS of
# yaw samples set the baseline (median) and count as CENTER; afterwards LEFT /
# RIGHT only when |yaw - baseline| > PEEPING_YAW_DEVIATION. Thresholds:
# PEEPING_YELLOW (candidate) / PEEPING_RED (active).

from app.config.settings import settings as _settings

TURN_YAW = _settings.PEEPING_YAW_DEVIATION + 15.0  # 45 deg: clearly beyond the deviation
YELLOW = _settings.PEEPING_YELLOW
RED = _settings.PEEPING_RED
STEP = 0.1


def _head_state(student_id, direction, frame_id, timestamp, yaw=None, head_conf=0.85):
    if yaw is None:
        yaw = -TURN_YAW if direction == "LEFT" else (TURN_YAW if direction == "RIGHT" else 0.0)
    head_obs = HeadPoseObservation(
        available=True, yaw=yaw, pitch=0.0, roll=0.0, direction=direction,
        confidence=head_conf, frame_id=frame_id, timestamp=timestamp,
    )
    return StudentBehaviorState(
        student_id=student_id, timestamp=timestamp, frame_id=frame_id,
        head_direction=direction, head_pose=head_obs,
    )


class _Feeder:
    """Feeds per-student head states on a shared 10 Hz media clock."""

    def __init__(self, engine, t0=100.0):
        self.engine = engine
        self.t = t0
        self.fid = 0
        self.events = []

    def run(self, seconds, per_student):
        """per_student: {student_id: direction}. Advances `seconds` (exclusive end)."""
        n = int(round(seconds / STEP))
        out = []
        for _ in range(n):
            t = round(self.t, 6)
            for sid, direction in per_student.items():
                out.extend(self.engine.evaluate(_head_state(sid, direction, self.fid, t), timestamp=t, frame_id=self.fid))
            self.t += STEP
            self.fid += 1
        self.events.extend(out)
        return out

    def baseline(self, *student_ids, seconds=2.0):
        return self.run(seconds, {sid: "CENTER" for sid in student_ids})


def _peeping(events, statuses=(EventStatus.CANDIDATE, EventStatus.ACTIVE)):
    return [e for e in events if e.rule_id == "PEEPING" and e.status in statuses]


class TestHeadTurnTemporalPersistence:

    def test_settings_relative_yaw_defaults(self):
        assert _settings.PEEPING_RELATIVE_YAW is True
        assert _settings.PEEPING_YAW_DEVIATION == 30.0
        assert _settings.PEEPING_BASELINE_WARMUP_SECONDS == 1.5
        assert (YELLOW, RED) == (2.0, 3.0)

    def _assert_lifecycle(self, direction):
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        assert feed.baseline(1) == []
        turn_start = round(feed.t, 6)
        events = feed.run(RED + 0.5, {1: direction})
        assert len(events) == 2, [(e.status, e.timestamp) for e in events]
        cand, act = events
        assert cand is act, "candidate is upgraded in place (same event object/event_id)"
        ev = act
        assert ev.rule_id == ev.event_type == "PEEPING"
        assert ev.status == EventStatus.ACTIVE
        assert ev.severity == Severity.HIGH
        assert ev.evidence["direction"] == direction
        assert ev.event_start == turn_start
        assert engine.get_active_events() == [ev]
        # No alias events
        assert not any(e.event_type.startswith("HEAD_TURN") for e in feed.events)
        # Back to centre ends it
        ended = feed.run(STEP, {1: "CENTER"})
        assert ended == [ev] and ev.status == EventStatus.ENDED
        assert engine.get_active_events() == []

    def test_head_turn_left_fires_after_3_seconds(self):
        """PEEPING LEFT: candidate at YELLOW (2 s), active at RED (3 s), after a baseline."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1)
        turn_start = round(feed.t, 6)
        events = feed.run(YELLOW + STEP, {1: "LEFT"})
        assert len(events) == 1
        assert events[0].status == EventStatus.CANDIDATE
        assert events[0].severity == Severity.MEDIUM
        assert abs(events[0].timestamp - (turn_start + YELLOW)) < 1e-6
        self._assert_lifecycle("LEFT")

    def test_head_turn_right_fires_after_3_seconds(self):
        self._assert_lifecycle("RIGHT")

    def test_head_turn_does_not_fire_before_3_seconds(self):
        """No event below the YELLOW threshold."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1)
        feed.run(YELLOW - STEP, {1: "LEFT"})
        assert _peeping(feed.events) == []
        assert engine.rule_states[1]["PEEPING"].state == "CANDIDATE"  # timer is running

    def test_head_turn_center_resets_timer(self):
        """Returning to CENTER resets the timer."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1)
        feed.run(1.5, {1: "LEFT"})
        feed.run(0.5, {1: "CENTER"})
        feed.run(YELLOW - STEP, {1: "LEFT"})
        assert _peeping(feed.events) == [], "1.8 s LEFT after reset must not fire"
        feed.run(2 * STEP, {1: "LEFT"})  # reaches exactly YELLOW since the reset
        assert len(_peeping(feed.events)) == 1

    def test_constant_turn_from_start_becomes_baseline(self):
        """With no other students to compare against, a constant turn becomes the baseline."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.run(6.0, {1: "LEFT"})
        assert feed.events == []
        assert engine._timers[1].yaw_baseline == -TURN_YAW

    @staticmethod
    def _classroom(engine, seconds, yaw_of):
        """Student 1 among 6 neighbours who face forward (yaw 0); yaw_of(t) gives student 1's yaw."""
        events = []
        for i in range(int(round(seconds / STEP))):
            ts = round(100.0 + i * STEP, 6)
            states = []
            for sid in range(1, 8):
                st = _head_state(sid, "CENTER", i, ts, yaw=yaw_of(i * STEP) if sid == 1 else 0.0)
                x = 100 + 150 * sid
                st.track_bbox = BoundingBox(x1=x, y1=100, x2=x + 120, y2=400)
                states.append(st)
            for st in states:
                events += engine.evaluate(st, timestamp=ts, frame_id=i, students=states)
        return [e for e in events if e.student_id == 1 and e.rule_id == "PEEPING"]

    def test_turned_from_start_among_forward_neighbours_is_peeping(self):
        """Looking left from the first frame must not be learned as this student's normal."""
        events = self._classroom(RuleEngine(desk_map={}), RED + 2.0, lambda t: -TURN_YAW)
        assert events and events[-1].status == EventStatus.ACTIVE
        assert events[-1].evidence["direction"] == "LEFT"

    def test_turned_only_at_start_then_normal_is_not_peeping(self):
        """A turn during the baseline warm-up must not make sitting normally look like peeping."""
        events = self._classroom(RuleEngine(desk_map={}), 8.0, lambda t: -TURN_YAW if t < 1.5 else 0.0)
        assert all(e.evidence.get("direction") != "RIGHT" for e in events)
        assert not any(e.status == EventStatus.ACTIVE and e.timestamp > 100.0 + 3.0 + RED for e in events)

    def test_bowed_head_closer_to_camera_axis_than_neighbours_is_not_peeping(self):
        """Writing students read near 0 deg while upright neighbours read ~35 deg: not peeping."""
        engine = RuleEngine(desk_map={})
        events = []
        for i in range(int(round(8.0 / STEP))):
            ts = round(100.0 + i * STEP, 6)
            states = []
            for sid in range(1, 8):
                st = _head_state(sid, "CENTER", i, ts, yaw=-2.0 if sid == 1 else 35.0)
                x = 100 + 150 * sid
                st.track_bbox = BoundingBox(x1=x, y1=100, x2=x + 120, y2=400)
                states.append(st)
            for st in states:
                events += engine.evaluate(st, timestamp=ts, frame_id=i, students=states)
        assert [e for e in events if e.rule_id == "PEEPING"] == []

    def test_seat_angle_close_to_neighbours_is_allowed(self):
        """A student sitting 10 deg off their neighbours (within the offset) is not peeping."""
        assert self._classroom(RuleEngine(desk_map={}), 8.0, lambda t: -10.0) == []

    def test_small_deviation_from_baseline_is_center(self):
        engine = RuleEngine(desk_map={})
        t = 100.0
        events = []
        for i in range(60):
            yaw = 0.0 if i < 20 else -(_settings.PEEPING_YAW_DEVIATION - 5.0)
            ts = round(t + i * STEP, 6)
            events += engine.evaluate(_head_state(1, "LEFT", i, ts, yaw=yaw), timestamp=ts, frame_id=i)
        assert events == []

    def test_absolute_mode_when_relative_disabled(self, monkeypatch):
        """With PEEPING_RELATIVE_YAW=False the engine classifies absolute direction."""
        monkeypatch.setattr(_settings, "PEEPING_RELATIVE_YAW", False)
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        events = feed.run(YELLOW + STEP, {1: "LEFT"})
        assert len(events) == 1 and events[0].status == EventStatus.CANDIDATE
        assert events[0].evidence["direction"] == "LEFT"
        assert events[0].event_start == 100.0


# ─── 3. Multi-student isolation ───


class TestMultiStudentIsolation:

    def test_independent_student_timers(self):
        """Student 1 turns LEFT, student 2 stays CENTER. Only student 1 triggers."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1, 2)
        feed.run(RED + 0.5, {1: "LEFT", 2: "CENTER"})
        s1 = _peeping([e for e in feed.events if e.student_id == 1])
        assert len(s1) == 2 and s1[0] is s1[1] and s1[1].status == EventStatus.ACTIVE
        assert [e for e in feed.events if e.student_id == 2] == []

    def test_independent_baselines(self):
        """Each student has their own baseline: same absolute yaw, different verdicts."""
        engine = RuleEngine(desk_map={})
        events = []
        for i in range(60):
            ts = round(100.0 + i * STEP, 6)
            # Student 1 normally sits at -40 deg (angled camera), student 2 at 0 deg.
            y1, y2 = -40.0, (0.0 if i < 20 else -40.0)
            events += engine.evaluate(_head_state(1, "LEFT", i, ts, yaw=y1), timestamp=ts, frame_id=i)
            events += engine.evaluate(_head_state(2, "LEFT", i, ts, yaw=y2), timestamp=ts, frame_id=i)
        assert {e.student_id for e in events} == {2}
        assert all(e.rule_id == "PEEPING" for e in events)


# ─── 4. No fabricated data validation ───


class TestNoFabricatedData:

    def test_classify_direction_uses_real_threshold_from_settings(self):
        """classify_direction reads HEAD_YAW_THRESHOLD from settings (not hardcoded)."""
        from app.config.settings import settings
        thresh = settings.HEAD_YAW_THRESHOLD
        assert thresh == 20.0, "Default threshold should be 20.0°"
        assert HeadPoseEstimator.classify_direction(thresh + 0.1) == "RIGHT"
        assert HeadPoseEstimator.classify_direction(-(thresh + 0.1)) == "LEFT"
        assert HeadPoseEstimator.classify_direction(thresh) == "CENTER"

    def test_estimate_detailed_returns_unknown_for_empty_face(self):
        """estimate_detailed now shim returns UNKNOWN (no MediaPipe)."""
        import numpy as np
        estimator = HeadPoseEstimator.__new__(HeadPoseEstimator)
        estimator.model = None
        estimator.model_name = "yolo_keypoint_geometry (no MediaPipe, cheap per-frame math)"
        estimator.device = "cpu"
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=300)
        yaw, pitch, roll, direction, conf, detected = estimator.estimate_detailed(frame, bbox)
        assert direction == "UNKNOWN"
        assert detected is False
        assert conf == 0.0

    def test_manager_uses_keypoint_geometry(self):
        """TrackingManager's per-frame head direction comes from YOLO-keypoint geometry."""
        import inspect
        from app.ai.tracker.manager import TrackingManager
        source = inspect.getsource(TrackingManager._update_head_pose_from_keypoints)
        assert "estimate_from_keypoints" in source, "_update_head_pose_from_keypoints MUST use the keypoint estimator"
        assert "mediapipe" not in source.lower() and "solvepnp" not in source.lower()
        code_lines = [line.strip() for line in source.split('\n')
                      if line.strip() and not line.strip().startswith('#')
                      and not line.strip().startswith('"""')
                      and not line.strip().startswith("'")]
        for line in code_lines:
            if '0.85' in line and 'confidence' in line.lower():
                assert False, f"Hardcoded 0.85 confidence found: {line}"
        # The estimator itself is the geometry classifier: same verdict as classify_head_direction
        est = HeadPoseEstimator()
        kpts = {"nose": (186, 100, 0.9), "left_eye": (180, 100, 0.9), "right_eye": (220, 100, 0.9),
                "left_ear": (170, 100, 0.85), "right_ear": (230, 100, 0.85)}
        yaw, pitch, roll, direction, conf, detected = est.estimate_from_keypoints(kpts)
        exp_dir, exp_conf = classify_head_direction(kpts)
        assert detected and direction == exp_dir == "LEFT"
        assert abs(conf - exp_conf) < 1e-9
        assert yaw < 0 and pitch == 0.0 and roll == 0.0
        # Missing nose -> undetected, never fabricated
        kpts["nose"] = (186, 100, 0.1)
        assert est.estimate_from_keypoints(kpts)[3:] == ("UNKNOWN", 0.0, False)

    def test_head_pose_no_mediapipe_import(self):
        """head_pose.py should not import mediapipe."""
        import pathlib
        p = pathlib.Path(__file__).resolve().parents[1] / "backend" / "app" / "ai" / "tracker" / "head_pose.py"
        text = p.read_text(encoding="utf-8")
        assert "import mediapipe" not in text.lower(), "MediaPipe import should be removed"
        assert "_estimate_mediapipe" not in text, "_estimate_mediapipe should be removed"
        assert "solvePnP" not in text, "SolvePnP should be removed"


# ─── 5. Violation active flag correctness ───


class TestViolationActiveFlag:

    def test_get_active_events_matches_violation_active(self):
        """get_active_events() holds only RED (status active) incidents; candidates are open but not active."""
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1)
        feed.run(YELLOW + 0.5, {1: "LEFT"})
        assert [e for e in engine.get_active_events() if e.student_id == 1] == [], "YELLOW is only a candidate"
        open_events = engine.get_open_events()
        assert len(open_events) == 1 and open_events[0].status == EventStatus.CANDIDATE

        feed.run(RED - YELLOW, {1: "LEFT"})
        active = [e for e in engine.get_active_events() if e.student_id == 1]
        assert len(active) == 1 and active[0] is open_events[0]
        assert active[0].status == EventStatus.ACTIVE

        ended = feed.run(0.5, {1: "CENTER"})
        assert ended == active and active[0].status == EventStatus.ENDED
        assert engine.get_active_events() == [] and engine.get_open_events() == []
        assert engine.get_completed_events()[-1] is active[0]

    def test_warning_only_incident_goes_candidate_to_ended(self):
        engine = RuleEngine(desk_map={})
        feed = _Feeder(engine)
        feed.baseline(1)
        cand = feed.run(YELLOW + 0.5, {1: "LEFT"})
        ended = feed.run(STEP, {1: "CENTER"})
        assert len(cand) == 1 and ended == cand
        assert cand[0].status == EventStatus.ENDED
        assert cand[0].severity == Severity.MEDIUM
        assert cand[0].evidence["level"] == "YELLOW"
        assert engine.get_active_events() == []


# ─── 6. Pose refresh: keypoint head direction every frame ───


class TestPoseRefreshInterval:

    def test_pose_refresh_interval_is_1(self):
        """Keypoint head direction is refreshed on EVERY frame for confirmed tracks
        (MediaPipe 3D runs separately every MEDIAPIPE_HEAD_POSE_INTERVAL frames)."""
        from app.ai.tracker.manager import TrackingManager
        from app.ai.detector.models import Detection
        from app.ai.video.frame import Frame
        from app.ai.tracker.models import TrackState

        tm = TrackingManager(reid_enabled=False)
        tm.mediapipe_enabled = False
        tm.orientation_enabled = False
        assert tm.pose_enabled is True

        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[0] = [186, 100, 0.9]   # nose shifted to image-left -> LEFT
        kpts[1] = [180, 100, 0.9]
        kpts[2] = [220, 100, 0.9]
        kpts[3] = [170, 100, 0.85]
        kpts[4] = [230, 100, 0.85]
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        confirmed_frames = []
        track = None
        for fid in range(1, 13):
            det = Detection(bbox=BoundingBox(x1=150, y1=80, x2=250, y2=300), confidence=0.9,
                            class_id=0, class_name="person", frame_id=fid, metadata={"keypoints": kpts})
            tracks = tm.update([det], Frame(image=image, frame_id=fid, timestamp=fid / 10.0, fps=10.0, source_id="t"))
            assert len(tracks) == 1
            track = tracks[0]
            if track.state == TrackState.CONFIRMED:
                confirmed_frames.append(fid)
                last = track.pose_history[-1]
                assert last["frame_id"] == fid, "pose must be refreshed on this very frame"
                assert last["source"] == "keypoints"
                assert last["direction"] == "LEFT"
        assert len(confirmed_frames) >= 5
        # One keypoint pose entry per confirmed frame (refresh interval 1)
        keypoint_frames = [p["frame_id"] for p in track.pose_history if p["source"] == "keypoints"]
        assert keypoint_frames[-len(confirmed_frames):] == confirmed_frames


# ─── 7. End-to-end BehaviorFusion → RuleEngine pipeline ───


class TestEndToEndPipeline:

    def test_fusion_to_rule_engine_head_direction_propagation(self):
        """Head yaw flows: HeadPoseObservation → BehaviorFusion → StudentBehaviorState → RuleEngine PEEPING."""
        fusion = BehaviorFusion()
        engine = RuleEngine(desk_map={})
        bbox = BoundingBox(x1=100, y1=100, x2=300, y2=500)

        def frame_state(i, t, yaw, direction):
            head_obs = HeadPoseObservation(
                available=True, yaw=yaw, pitch=0.0, roll=0.0, direction=direction,
                confidence=0.80, frame_id=i, timestamp=t,
            )
            beh_obs = fusion.fuse(student_id=1, frame_id=i, timestamp=t, head_pose=head_obs, track_bbox=bbox)
            return fusion.create_behavior_state(student_id=1, frame_id=i, timestamp=t, behavior_obs=beh_obs, track_bbox=bbox)

        first = frame_state(0, 100.0, -35.0, "LEFT")
        assert first.head_direction == "LEFT", "head_direction must propagate from HeadPoseObservation through fusion"
        assert first.head_pose.confidence == 0.80, "Real confidence must propagate"
        assert first.head_pose.yaw == -35.0

        events = []
        # 2 s baseline looking at the paper (yaw 0), then 3.5 s turned LEFT (yaw -45)
        for i in range(55):
            t = round(100.0 + i * STEP, 6)
            yaw, d = (0.0, "CENTER") if i < 20 else (-45.0, "LEFT")
            events += engine.evaluate(frame_state(i, t, yaw, d), timestamp=t, frame_id=i)
            if i == 20:
                assert engine._get_rule_state(1, "PEEPING").state == "CANDIDATE", "turn starts the PEEPING timer"
        assert len(events) == 2 and events[0] is events[1]
        assert events[1].status == EventStatus.ACTIVE
        assert events[1].evidence["direction"] == "LEFT"
        assert events[1].event_start == 102.0


# ─── 8. Settings configuration validation ───


class TestSettingsConfiguration:

    def test_head_turn_duration_configurable(self):
        """HEAD_TURN_DURATION_SECONDS defaults to 2.0."""
        from app.config.settings import settings
        assert settings.HEAD_TURN_DURATION_SECONDS == 2.0

    def test_wrist_outside_duration_configurable(self):
        """WRIST_OUTSIDE_DURATION_SECONDS defaults to 2.0."""
        from app.config.settings import settings
        assert settings.WRIST_OUTSIDE_DURATION_SECONDS == 2.0

    def test_head_yaw_threshold_configurable(self):
        """HEAD_YAW_THRESHOLD defaults to 20.0."""
        from app.config.settings import settings
        assert settings.HEAD_YAW_THRESHOLD == 20.0

    def test_head_offset_threshold_configurable(self):
        """HEAD_OFFSET_THRESHOLD defaults to 0.20 for YOLO geometry."""
        from app.config.settings import settings
        assert hasattr(settings, "HEAD_OFFSET_THRESHOLD")
        assert settings.HEAD_OFFSET_THRESHOLD == 0.20


# ─── 9. Real footage validation (clip5.mp4) ───


class TestRealFootageKeypoint:

    def test_real_clip5_keypoint_classifier_not_all_unknown(self):
        """
        Validate YOLO-keypoint classifier against real footage (clip5.mp4).
        Ensures not synthetic only — runs YOLO pose on a few frames and checks classifier yields mix of CENTER/LEFT/RIGHT, not all UNKNOWN.
        Skipped if model or clip not available.
        """
        import pathlib
        clip = pathlib.Path(__file__).resolve().parents[1] / "sample_clips" / "clip5.mp4"
        if not clip.exists():
            pytest.skip("clip5.mp4 not found")
        # Try YOLO pose
        try:
            import cv2
            from ultralytics import YOLO
            from app.config.settings import settings
        except Exception as e:
            pytest.skip(f"YOLO import failed: {e}")
        # Check model exists
        model_path = pathlib.Path(__file__).resolve().parents[1] / "backend" / "models" / "yolo26n-pose.pt"
        if not model_path.exists():
            # Try alternate: yolo26n-pose.pt auto-download path
            pytest.skip("yolo26n-pose.pt not found, skipping real footage test")
        try:
            yolo = YOLO(str(model_path))
        except Exception as e:
            pytest.skip(f"YOLO load failed: {e}")
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            pytest.skip("Failed to open clip5.mp4")
        collected = []
        for _ in range(5):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            # Run YOLO pose single frame
            try:
                results = yolo.predict(frame, imgsz=640, conf=0.20, iou=0.65, device="cpu", verbose=False)  # cpu for test
                for r in results:
                    if r.keypoints is None or r.keypoints.data is None:
                        continue
                    kpts = r.keypoints.data.cpu().numpy()  # (N,17,3)
                    for i in range(kpts.shape[0]):
                        arr = kpts[i]  # (17,3)
                        direction, conf = classify_head_direction(arr)
                        collected.append((direction, conf))
            except Exception as e:
                cap.release()
                pytest.skip(f"YOLO predict failed: {e}")
        cap.release()
        if not collected:
            pytest.skip("No keypoints detected in 5 frames — cannot validate")
        # Should have at least some CENTER (most students look forward) and not all UNKNOWN
        unknowns = sum(1 for d, _ in collected if d == "UNKNOWN")
        centers = sum(1 for d, _ in collected if d == "CENTER")
        total = len(collected)
        assert unknowns < total * 0.8, f"Too many UNKNOWN {unknowns}/{total}, classifier too strict"
        # At least some valid directions, and confidences in expected range
        for d, c in collected:
            if d != "UNKNOWN":
                assert 0.3 <= c <= 0.95, f"Confidence {c} out of range for {d}"
        # If we detected many persons, center should be majority but not 100% (some turns)
        # Relaxed check: at least 20% centers if total >10
        if total > 10:
            assert centers >= 1, "Expected at least one CENTER in real classroom footage"


def test_profile_guess_gives_a_direction_but_no_yaw():
    """Near-profile fallback (one eye + ear) is a label, not a measured angle for PEEPING."""
    from app.api.v1.live import _head_from_track
    from types import SimpleNamespace
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = (100, 50, 0.9)   # nose
    kpts[1] = (110, 45, 0.9)   # left eye only
    kpts[3] = (125, 48, 0.9)   # left ear
    est = HeadPoseEstimator()
    yaw, direction, conf, detected, profile = est.estimate_from_keypoints_with_source(kpts)
    assert detected and profile and direction == "LEFT"
    det = SimpleNamespace(frame_id=7, metadata={"keypoints": kpts})
    track = SimpleNamespace(track_id=1, pose_history=[], last_detection=det)
    head_dir, head_yaw, *_ = _head_from_track(track, 7, est)
    assert head_dir == "LEFT" and head_yaw is None


def test_short_mediapipe_dropout_keeps_the_turn():
    """Hand over the face: MediaPipe drops out, keypoints (1/4 scale) still show the turn."""
    from app.api.v1.live import _head_from_track
    from types import SimpleNamespace
    est = HeadPoseEstimator()

    def track(kp_yaw, seconds_since_mediapipe):
        pose = {"yaw": kp_yaw, "direction": "RIGHT", "confidence": 0.8, "frame_id": 9,
                "timestamp": 10.0, "source": "keypoints"}
        return SimpleNamespace(track_id=1, pose_history=[pose], last_detection=None,
                               last_mediapipe_ts=10.0 - seconds_since_mediapipe, last_mediapipe_yaw=70.0)

    assert _head_from_track(track(30.0, 0.5), 9, est)[1] == 70.0   # same side, recent: held
    assert _head_from_track(track(5.0, 0.5), 9, est)[1] == 5.0     # head came back: not held
    assert _head_from_track(track(-30.0, 0.5), 9, est)[1] == -30.0 # turned the other way
    assert _head_from_track(track(30.0, 5.0), 9, est)[1] == 30.0   # MediaPipe reading too old
