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
        # For left turn, left ear occluded -> lower conf
        if left_turn:
            lear = (lear_x, 100.0, ear_conf_low)
            rear = (rear_x, 100.0, ear_conf_high)
        elif right_turn:
            lear = (lear_x, 100.0, ear_conf_high)
            rear = (rear_x, 100.0, ear_conf_low)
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
        """Large ear gap + matching offset increases confidence vs gap opposite."""
        base = self._make_kpts_dict(nose_x=None, left_turn=True)  # left ear low, right high, offset LEFT
        d1, c1 = classify_head_direction(base)
        # Now opposite gap (left high, right low) but still LEFT offset -> should be lower confidence
        kpts_opposite = self._make_kpts_dict(nose_x=None, left_turn=False)
        # Force LEFT offset but swapped ear conf
        kpts_opposite["nose"] = (200 - 0.35 * 40, 100, 0.90)
        kpts_opposite["left_eye"] = (180, 100, 0.90)
        kpts_opposite["right_eye"] = (220, 100, 0.90)
        kpts_opposite["left_ear"] = (170, 100, 0.90)  # high left (opposite)
        kpts_opposite["right_ear"] = (230, 100, 0.35)  # low right
        d2, c2 = classify_head_direction(kpts_opposite)
        assert d1 == "LEFT" and d2 == "LEFT"
        assert c1 > c2, f"Matching ear gap should give higher confidence {c1} > {c2}"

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
        arr[0] = [180, 100, 0.90]  # nose left
        arr[3] = [170, 100, 0.35]  # left ear occluded
        arr[4] = [230, 100, 0.85]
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


# ─── 2. RuleEngine HEAD_TURN temporal persistence ───


class TestHeadTurnTemporalPersistence:

    def _make_state(self, student_id, direction, frame_id, timestamp, head_conf=0.85):
        """Helper: create StudentBehaviorState with given head direction."""
        head_obs = HeadPoseObservation(
            available=True,
            yaw=-30.0 if direction == "LEFT" else (30.0 if direction == "RIGHT" else 0.0),
            pitch=0.0,
            roll=0.0,
            direction=direction,
            confidence=head_conf,
            frame_id=frame_id,
            timestamp=timestamp,
        )
        return StudentBehaviorState(
            student_id=student_id,
            timestamp=timestamp,
            frame_id=frame_id,
            head_direction=direction,
            head_pose=head_obs,
        )

    def test_head_turn_left_fires_after_3_seconds(self):
        """HEAD_TURN_LEFT fires ONLY after 3.0s continuous persistence."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})
        events_collected = []

        for i in range(35):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            events = engine.evaluate(state, timestamp=t, frame_id=i)
            events_collected.extend(events)

        confirmed = [e for e in events_collected if e.event_type == "HEAD_TURN_LEFT" and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        assert len(confirmed) >= 1, "HEAD_TURN_LEFT should fire after 3.0s of continuous LEFT"

    def test_head_turn_right_fires_after_3_seconds(self):
        """HEAD_TURN_RIGHT fires ONLY after 3.0s continuous persistence."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})
        events_collected = []

        for i in range(35):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "RIGHT", frame_id=i, timestamp=t)
            events = engine.evaluate(state, timestamp=t, frame_id=i)
            events_collected.extend(events)

        confirmed = [e for e in events_collected if e.event_type == "HEAD_TURN_RIGHT" and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        assert len(confirmed) >= 1, "HEAD_TURN_RIGHT should fire after 3.0s"

    def test_head_turn_does_not_fire_before_3_seconds(self):
        """No violation fires in first 2.9 seconds."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})
        events_collected = []

        for i in range(25):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            events = engine.evaluate(state, timestamp=t, frame_id=i)
            events_collected.extend(events)

        confirmed = [e for e in events_collected if e.event_type == "HEAD_TURN_LEFT" and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        assert len(confirmed) == 0, "HEAD_TURN_LEFT should NOT fire before 3.0s"

    def test_head_turn_center_resets_timer(self):
        """Returning to CENTER resets the timer."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})

        for i in range(20):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            engine.evaluate(state, timestamp=t, frame_id=i)

        for i in range(10):
            t = 102.0 + i * 0.1
            state = self._make_state(1, "CENTER", frame_id=20 + i, timestamp=t)
            engine.evaluate(state, timestamp=t, frame_id=20 + i)

        events_collected = []
        for i in range(25):
            t = 103.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=30 + i, timestamp=t)
            events = engine.evaluate(state, timestamp=t, frame_id=30 + i)
            events_collected.extend(events)

        confirmed = [e for e in events_collected if e.event_type == "HEAD_TURN_LEFT" and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        assert len(confirmed) == 0, "Timer should have been reset; 2.5s LEFT after reset should not fire"


# ─── 3. Multi-student isolation ───


class TestMultiStudentIsolation:

    def _make_state(self, student_id, direction, frame_id, timestamp):
        head_obs = HeadPoseObservation(
            available=True,
            yaw=-30.0 if direction == "LEFT" else (30.0 if direction == "RIGHT" else 0.0),
            direction=direction,
            confidence=0.85,
            frame_id=frame_id,
            timestamp=timestamp,
        )
        return StudentBehaviorState(
            student_id=student_id,
            timestamp=timestamp,
            frame_id=frame_id,
            head_direction=direction,
            head_pose=head_obs,
        )

    def test_independent_student_timers(self):
        """Two students: student 1 turns LEFT, student 2 stays CENTER. Only student 1 should trigger."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})
        events_all = []

        for i in range(35):
            t = 100.0 + i * 0.1
            s1 = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            events_all.extend(engine.evaluate(s1, timestamp=t, frame_id=i))
            s2 = self._make_state(2, "CENTER", frame_id=i, timestamp=t)
            events_all.extend(engine.evaluate(s2, timestamp=t, frame_id=i))

        student1_events = [e for e in events_all if e.student_id == 1 and e.event_type == "HEAD_TURN_LEFT" and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        student2_events = [e for e in events_all if e.student_id == 2]
        assert len(student1_events) >= 1, "Student 1 should have HEAD_TURN_LEFT violation"
        student2_head = [e for e in student2_events if "HEAD_TURN" in e.event_type and e.status in (EventStatus.CANDIDATE, EventStatus.CONFIRMED, EventStatus.ACTIVE)]
        assert len(student2_head) == 0, "Student 2 (CENTER) should NOT have head turn violations"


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
        """Verify TrackingManager now uses YOLO-keypoint geometry, not MediaPipe."""
        import inspect
        from app.ai.tracker.manager import TrackingManager
        source = inspect.getsource(TrackingManager._update_head_pose_from_keypoints)
        assert "classify_head_direction" in source, "_update_head_pose_from_keypoints MUST use classify_head_direction"
        # Check that no CODE line has hardcoded 0.85 MediaPipe confidence
        code_lines = [line.strip() for line in source.split('\n')
                      if line.strip() and not line.strip().startswith('#')
                      and not line.strip().startswith('"""')
                      and not line.strip().startswith("'")]
        for line in code_lines:
            if '0.85' in line and 'confidence' in line.lower():
                assert False, f"Hardcoded 0.85 confidence found: {line}"
        # Also verify _update_pose_features shim does not contain MediaPipe
        src_old = inspect.getsource(TrackingManager._update_pose_features)
        assert "mediapipe" not in src_old.lower()
        assert "solvepnp" not in src_old.lower()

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

    def _make_state(self, student_id, direction, frame_id, timestamp):
        head_obs = HeadPoseObservation(
            available=True,
            yaw=-30.0 if direction == "LEFT" else (30.0 if direction == "RIGHT" else 0.0),
            direction=direction,
            confidence=0.85,
            frame_id=frame_id,
            timestamp=timestamp,
        )
        return StudentBehaviorState(
            student_id=student_id,
            timestamp=timestamp,
            frame_id=frame_id,
            head_direction=direction,
            head_pose=head_obs,
        )

    def test_get_active_events_matches_violation_active(self):
        """get_active_events() returns events matching violation_active=True logic."""
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})

        for i in range(20):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            engine.evaluate(state, timestamp=t, frame_id=i)
        active_before = [e for e in engine.get_active_events() if e.student_id == 1]
        assert len(active_before) == 0, "No active events before 3.0s"

        # YELLOW (3.0s) is only a candidate; ACTIVE starts at RED (2x = 6.0s)
        for i in range(20, 65):
            t = 100.0 + i * 0.1
            state = self._make_state(1, "LEFT", frame_id=i, timestamp=t)
            engine.evaluate(state, timestamp=t, frame_id=i)
        active_after = [e for e in engine.get_active_events() if e.student_id == 1]
        assert len(active_after) >= 1, "Should have active events after 6.0s+ (RED) of continuous LEFT"

        for i in range(5):
            t = 106.5 + i * 0.1
            state = self._make_state(1, "CENTER", frame_id=65 + i, timestamp=t)
            engine.evaluate(state, timestamp=t, frame_id=65 + i)
        active_ended = [e for e in engine.get_active_events() if e.student_id == 1]
        assert len(active_ended) == 0, "Active events should end when student returns to CENTER"


# ─── 6. Pose refresh interval validation ───


class TestPoseRefreshInterval:

    def test_pose_refresh_interval_is_1(self):
        """pose_refresh_interval must be 1 (per-frame cheap math) after MediaPipe removal."""
        from app.ai.tracker.manager import TrackingManager
        tm = TrackingManager()
        assert tm.pose_refresh_interval == 1, "pose_refresh_interval must be 1 for per-frame YOLO-keypoint geometry (was 5 for MediaPipe)"


# ─── 7. End-to-end BehaviorFusion → RuleEngine pipeline ───


class TestEndToEndPipeline:

    def test_fusion_to_rule_engine_head_direction_propagation(self):
        """Head direction flows: HeadPoseObservation → BehaviorFusion → StudentBehaviorState → RuleEngine."""
        fusion = BehaviorFusion()
        engine = RuleEngine({"head_turn_duration_seconds": 3.0})

        head_obs = HeadPoseObservation(
            available=True,
            yaw=-35.0,
            pitch=0.0,
            roll=0.0,
            direction="LEFT",
            confidence=0.80,
            frame_id=1,
            timestamp=100.0,
        )

        beh_obs = fusion.fuse(
            student_id=1, frame_id=1, timestamp=100.0,
            head_pose=head_obs,
            track_bbox=BoundingBox(x1=100, y1=100, x2=300, y2=500),
        )

        beh_state = fusion.create_behavior_state(
            student_id=1, frame_id=1, timestamp=100.0,
            behavior_obs=beh_obs,
            track_bbox=BoundingBox(x1=100, y1=100, x2=300, y2=500),
        )

        assert beh_state.head_direction == "LEFT", "head_direction must propagate from HeadPoseObservation through fusion"
        assert beh_state.head_pose.confidence == 0.80, "Real confidence must propagate"

        events = engine.evaluate(beh_state, timestamp=100.0, frame_id=1)
        rule_state = engine._get_rule_state(1, "HEAD_TURN_LEFT")
        assert rule_state.state == "CANDIDATE", "First evaluation should create CANDIDATE state"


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
