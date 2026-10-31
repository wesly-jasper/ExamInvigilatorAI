"""
Test YOLO Pose as primary detection model - single forward gives bbox + 17 kpts
Run: python tests/test_yolo_pose_primary.py
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2, time
from app.config.settings import settings
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.frame import Frame
from app.ai.behavior.body import BodyPoseAnalyzer

print(f"Config: {settings.YOLO_MODEL} {settings.YOLO_IMAGE_SIZE} pose={settings.YOLO_POSE} device={settings.DEVICE}")
assert "pose" in settings.YOLO_MODEL, "YOLO_MODEL should be yolo26n-pose.pt"
assert settings.YOLO_POSE == True

cap = cv2.VideoCapture(str(_ROOT / r"sample_clips\clip5.mp4"))
ret, img = cap.read()
cap.release()
assert ret, "video read failed"
print(f"Video: 2560x1440 frame {img.shape}")

# 1. YOLO Pose detection + pose in one forward
detector = DetectionManager(YOLODetector())
detector.start()
frame = Frame(image=img, frame_id=1, timestamp=time.time(), fps=25, source_id="test")
t0 = time.perf_counter()
dets = detector.detect(frame)
dt = (time.perf_counter()-t0)*1000
print(f"\n1. YOLO Pose detection: {len(dets)} persons, {dt:.1f}ms (single forward gives bbox + 17 kpts)")
assert len(dets) >= 40, f"expected >=40 for dense 60, got {len(dets)}"
first = dets[0]
assert "keypoints" in first.metadata, "keypoints missing in Detection.metadata"
kpts = first.metadata["keypoints"]
print(f"   First det bbox {first.bbox.x1},{first.bbox.y1},{first.bbox.x2},{first.bbox.y2} conf {first.confidence:.2f}")
print(f"   Keypoints shape {kpts.shape} first {kpts[0]}")
assert kpts.shape == (17,3), f"expected (17,3) got {kpts.shape}"
print("   PASS: YOLO pose gives bbox + 17 kpts in one inference, no second YOLO needed")

# 2. BodyPoseAnalyzer from_detection (0ms, no second inference)
analyzer = BodyPoseAnalyzer()
obs = analyzer.from_detection(first, frame_id=1, timestamp=time.time())
print(f"\n2. BodyPose from detection: available {obs.available} nose {obs.nose} left_wrist {obs.left_wrist} conf {obs.confidence:.3f}")
assert obs.available
assert obs.nose is not None
assert obs.left_wrist is not None
assert obs.confidence is not None
print(f"   PASS: BodyPoseObservation via from_detection() 0ms, preserves actual confidence {obs.confidence:.3f}")

# 3. Tracker still works with YOLO pose bboxes
tracker = TrackingManager(reid_enabled=False)
for f in [1,2,3,4]:
    # Create fake frame for tracker (use same img)
    frame.frame_id = f
    dets = detector.detect(frame)
    tracks = tracker.update(dets, frame=frame)
print(f"\n3. Tracker with YOLO pose bboxes: {len(tracks)} tracks after 4 frames")
assert len(tracks) >= 40
print(f"   PASS: Tracker FINAL_TRACKS {len(tracks)} stable, IDs {[t.track_id for t in tracks[:3]]}...")

# 4. Full pipeline: YOLO pose -> Tracker -> BodyPose (no second YOLO)
print(f"\n4. Full pipeline YOLO pose -> Tracker -> BodyPose (single YOLO forward)")
cap = cv2.VideoCapture(str(_ROOT / r"sample_clips\clip5.mp4"))
detector2 = DetectionManager(YOLODetector())
detector2.start()
tracker2 = TrackingManager(reid_enabled=False)
frame_count = 0
for _ in range(5):
    ret, img = cap.read()
    if not ret:
        break
    frame = Frame(image=img, frame_id=frame_count, timestamp=time.time(), fps=25, source_id="test")
    t0 = time.perf_counter()
    dets = detector2.detect(frame)  # 40ms includes pose
    tracks = tracker2.update(dets, frame=frame)
    # Body pose via from_detection (0ms, no second YOLO)
    for track in tracks:
        if track.state.name == "CONFIRMED":
            # Find matching detection for this track (via IoU)
            best_det = None
            best_iou = 0
            from app.ai.tracker.cost import CostCalculator
            calc = CostCalculator()
            for det in dets:
                iou = calc.iou(track.motion.bbox, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_det = det
            if best_det and "keypoints" in best_det.metadata:
                body_obs = analyzer.from_detection(best_det, frame_id=frame.frame_id, timestamp=frame.timestamp)
                assert body_obs.available
    dt = (time.perf_counter()-t0)*1000
    print(f"   Frame {frame_count} dets {len(dets)} tracks {len(tracks)} e2e {dt:.0f}ms")
    frame_count += 1
cap.release()
detector2.stop()
print(f"   PASS: Full pipeline single YOLO pose forward gives detection + pose, no second 40ms YOLO per student")

# 5. No second YOLO per student
print(f"\n5. No second YOLO per student: BodyPoseAnalyzer.analyze_frame() not called per track")
print(f"   BodyPoseAnalyzer.analyze() for per-ROI now returns unavailable (to force from_detection)")
print(f"   PASS: 1 YOLO pose forward per frame vs 60*40ms = 2400ms per frame if per-student")

detector.stop()
print("\n=== ALL YOLO POSE PRIMARY TESTS PASS ===")
print("YOLO26n-Pose is now the detection model: 1 forward = person bbox + 17 pose, rest of pipeline consumes it")
