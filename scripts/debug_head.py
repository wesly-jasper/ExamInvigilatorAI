#!/usr/bin/env python3
"""Quick diagnostic: trace exactly why head turn isn't firing in visual pipeline."""
import sys, pathlib, time, cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))

from app.ai.detector.yolo import YOLODetector
from app.ai.detector.manager import DetectionManager
from app.ai.tracker.manager import TrackingManager
from app.ai.behavior.body import BodyPoseAnalyzer
from app.ai.behavior.fusion import BehaviorFusion
from app.services.rule_engine import RuleEngine, EventStatus
from app.ai.tracker.head_pose import HeadPoseEstimator, classify_head_direction
from app.ai.behavior.schemas import check_wrist_containment
from app.ai.video.frame import Frame

video_path = str(pathlib.Path(__file__).resolve().parents[1] / "sample_clips" / "clip5.mp4")
cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 500)  # jump to middle where heads may turn
ok, frame_img = cap.read()
cap.release()
if not ok:
    print("Failed to read frame")
    sys.exit(1)

frame_obj = Frame(image=frame_img, frame_id=500, timestamp=500/25.0, fps=25.0, source_id="diag")

detector = DetectionManager(YOLODetector())
detector.start()
dets = detector.detect(frame_obj)
print(f"Dets count: {len(dets)}")
for i, d in enumerate(dets[:3]):
    kpts = d.metadata.get("keypoints") if isinstance(d.metadata, dict) else None
    print(f"  det{i}: bbox={d.bbox}, conf={d.confidence:.2f}, has_keypoints={kpts is not None}, kpts_shape={kpts.shape if hasattr(kpts,'shape') else 'none'}")

tracker = TrackingManager(reid_enabled=False)
# Force first frame to create tracks
tracks_first = tracker.update(dets, frame=frame_obj)
print(f"First update tracks: {len(tracker.tracks)}, states: {[t.state.name for t in tracker.tracks]}")

# Second frame (simulate continuity with same detections for simplicity)
tracks = tracker.update(dets, frame=frame_obj)
print(f"Second update tracks: {len(tracker.tracks)}, confirmed: {sum(1 for t in tracker.tracks if t.state.name=='CONFIRMED')}")

# Inspect pose_history
for t in tracker.tracks:
    if t.state.name == "CONFIRMED":
        print(f"  CONFIRMED track_id={t.track_id} pose_history_len={len(t.pose_history)} age={t.statistics.age}")
        if t.pose_history:
            last = t.pose_history[-1]
            print(f"    last_pose: direction={last.get('direction','N/A')} conf={last.get('confidence','N/A')}")
        else:
            print(f"    NO pose_history!")

# Inspect match_result details by calling _match manually (or via internal state if accessible)
# The manager's update already called it; we can inspect tracker._prev_tracks_snapshot or just trust.
# Let's directly call _update_head_pose_from_keypoints manually
from app.ai.tracker.manager import TrackingManager
# We already have tracker instance; let's inspect its internal match logic by replicating a minimal version
# But simplest: check what detection matches track 1
if tracker.tracks:
    t = tracker.tracks[0]
    # Try to find detection with best IoU
    from app.ai.tracker.cost import CostCalculator
    calc = CostCalculator()
    best = max(dets, key=lambda d: calc.iou(t.motion.bbox, d.bbox) if hasattr(t.motion.bbox,'width') else 0)
    print(f"  Best match for track {t.track_id}: bbox={best.bbox}, conf={best.confidence}")
    kpts = best.metadata.get("keypoints") if isinstance(best.metadata, dict) else None
    print(f"    keypoints present: {kpts is not None}, shape={kpts.shape if hasattr(kpts,'shape') else 'N/A'}")
    if kpts is not None:
        # Try direct classify
        d, c = classify_head_direction(kpts)
        print(f"    direct classify_head_direction: {d}, conf={c:.2f}")
        # Check eye confs
        print(f"    nose conf: {float(kpts[0][2]) if kpts.shape[0]>=1 else 'N/A'}")
        print(f"    left_eye conf: {float(kpts[1][2]) if len(kpts.shape)>=2 else 'N/A'}")
        print(f"    right_eye conf: {float(kpts[2][2]) if len(kpts.shape)>=3 else 'N/A'}")
        print(f"    left_ear conf: {float(kpts[3][2]) if len(kpts.shape)>=4 else 'N/A'}")
        print(f"    right_ear conf: {float(kpts[4][2]) if len(kpts.shape)>=5 else 'N/A'}")

# Try full rule engine evaluation with synthetic state from keypoints
if tracker.tracks and kpts is not None:
    head_obs = None  # We'll build manually
    # But let's just confirm the manager writes pose_history by forcing a manual call
    # Manually call the function using the same detections
    try:
        # Replicate match logic
        from app.ai.detector.manager import DetectionManager
        from app.ai.video.frame import Frame
        # The tracker instance already has tracks after update; let's manually trigger pose extraction with a fake match_map
        # Actually easiest: inspect tracker after a THIRD update (same dets, same frame) to see if pose accumulates
    except Exception as e:
        print(f"Manual trigger error: {e}")

# Final summary
print(f"\nSummary: dets={len(dets)}, tracks_after_update={len(tracker.tracks)}, confirmed={sum(1 for t in tracker.tracks if t.state.name=='CONFIRMED')}, any_pose_history={any(len(t.pose_history)>0 for t in tracker.tracks)}")

try:
    detector.stop()
except: pass
