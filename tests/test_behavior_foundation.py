"""
Tests for Behavioral Perception Foundation - Phase 5
Covers ROI, schemas, body pose and fusion
"""
import sys
import cv2
import numpy as np
from app.ai.detector.models import BoundingBox
from app.ai.tracker.models import Track, TrackState
from app.ai.tracker.motion import MotionState
from app.ai.tracker.roi import ROIManager, ROI, ROISet
from app.ai.behavior.schemas import (
    BehaviorObservation, HeadPoseObservation, BodyPoseObservation, MovementObservation
)
from app.ai.behavior.body import BodyPoseAnalyzer
from app.ai.behavior.fusion import BehaviorFusion

# Helper to create a mock track
def make_track(x1=100, y1=100, x2=200, y2=300, track_id=1):
    bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    motion = MotionState(bbox=bbox)
    track = Track(track_id=track_id, motion=motion, state=TrackState.CONFIRMED)
    return track

# A. ROI Manager
def test_roi_normal_bbox():
    roi_mgr = ROIManager()
    track = make_track(100, 100, 200, 300)
    roi_set = roi_mgr.get_rois(track, 640, 480)
    assert roi_set.person.valid
    assert roi_set.head.valid
    assert roi_set.upper_body.valid
    assert roi_set.body.valid
    assert roi_set.person.bbox.x1 == 100

def test_roi_touching_boundary():
    roi_mgr = ROIManager()
    track = make_track(0, 0, 100, 100)
    roi_set = roi_mgr.get_rois(track, 640, 480)
    assert roi_set.person.valid
    assert roi_set.person.bbox.x1 == 0

def test_roi_outside_image():
    roi_mgr = ROIManager()
    track = make_track(700, 500, 800, 600)  # outside 640x480
    roi_set = roi_mgr.get_rois(track, 640, 480)
    # Person bbox will be clipped, but may still be valid if partially inside
    # Fully outside should be invalid or clipped
    # For 700,500,800,600 in 640x480, x2 clipped to 640, y2 to 480
    assert roi_set.person.bbox.x2 == 640
    assert roi_set.person.bbox.y2 == 480

def test_roi_negative_coordinates():
    roi_mgr = ROIManager()
    track = make_track(-50, -50, 50, 50)
    roi_set = roi_mgr.get_rois(track, 640, 480)
    assert roi_set.person.bbox.x1 == 0
    assert roi_set.person.bbox.y1 == 0
    assert roi_set.person.valid

def test_roi_invalid_bbox():
    roi_mgr = ROIManager()
    track = make_track(200, 200, 100, 100)  # x2 < x1
    roi_set = roi_mgr.get_rois(track, 640, 480)
    assert not roi_set.person.valid
    assert "invalid" in roi_set.person.reason

def test_roi_tiny_bbox():
    roi_mgr = ROIManager(min_person_height=40, min_person_width=20)
    track = make_track(100, 100, 110, 110)  # 10x10
    roi_set = roi_mgr.get_rois(track, 640, 480)
    assert not roi_set.person.valid
    assert "too small" in roi_set.person.reason

def test_roi_empty_crop():
    roi_mgr = ROIManager()
    track = make_track(100, 100, 200, 300)
    roi_set = roi_mgr.get_rois(track, 640, 480)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    crop, reason = roi_mgr.crop_image(image, roi_set.person)
    assert crop is not None
    assert reason == "valid"
    # Invalid ROI
    invalid_roi = ROI(bbox=BoundingBox(x1=0, y1=0, x2=0, y2=0), valid=False, reason="invalid")
    crop, reason = roi_mgr.crop_image(image, invalid_roi)
    assert crop is None

# B. Observation schemas
def test_observation_valid():
    obs = BehaviorObservation(student_id=1, frame_id=10, timestamp=123.456)
    assert obs.student_id == 1
    assert obs.frame_id == 10
    assert not obs.is_fabricated

def test_observation_unavailable():
    obs = BehaviorObservation(student_id=1, frame_id=10, timestamp=0)
    # All sub-observations should be unavailable by default
    assert not obs.head_pose.available
    assert not obs.body_pose.available
    assert not obs.movement.available

def test_observation_serialization():
    import dataclasses
    obs = BehaviorObservation(student_id=1, frame_id=10, timestamp=0)
    obs.body_pose.available = True
    # Should be serializable via dataclasses.asdict
    d = dataclasses.asdict(obs)
    assert d["student_id"] == 1
    assert d["body_pose"]["available"] is True

# C. Body pose - unavailable
def test_body_unavailable():
    analyzer = BodyPoseAnalyzer()
    roi = ROI(bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300), valid=True, reason="valid")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    obs = analyzer.analyze(frame, roi, frame_id=10, timestamp=0)
    assert not obs.available
    assert obs.keypoints is None
    assert obs.left_shoulder is None

# D. Fusion
def test_fusion_available_unavailable():
    fusion = BehaviorFusion()
    head = HeadPoseObservation(available=True, yaw=10.0, direction="CENTER")
    body = BodyPoseObservation(available=False)
    obs = fusion.fuse(student_id=1, frame_id=10, timestamp=0.1, head_pose=head, body_pose=body)
    assert obs.student_id == 1
    assert obs.head_pose.available
    assert not obs.body_pose.available
    assert not obs.movement.available
    assert not hasattr(obs, "is_cheating")
    assert not obs.is_fabricated

def test_fusion_no_malpractice():
    fusion = BehaviorFusion()
    obs = fusion.fuse(student_id=1, frame_id=10, timestamp=0)
    assert not hasattr(obs, "malpractice")
    assert not hasattr(obs, "is_cheating")
    # Fusion should not decide
    assert obs.is_fabricated == False
