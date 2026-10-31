"""
Visual check for duplicate-track fix (48/59 etc)
- Shows live window with boxes colored by state
- Prints diagnostic for high-IoU pairs
- Use: python tests/test_visual_duplicate.py  (from backend) or python -m tests.test_visual_duplicate
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2, time
from app.config.settings import settings
from app.core.diagnostic import clear_diagnostic_log
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager

# Enable diagnostic for visual check (frame 1-100) - will log to backend/logs/tracking_diagnostic.log
settings.DIAGNOSTIC_MODE = True
settings.DIAGNOSTIC_START_FRAME = 1
settings.DIAGNOSTIC_END_FRAME = 100
settings.DIAGNOSTIC_LOG_PATH = "backend/logs/tracking_diagnostic.log"
clear_diagnostic_log()

VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
video = VideoManager(OpenCVCapture(VIDEO), source_id="visual_dup")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cpu")  # histogram 0.13ms

video.start()
detector.start()
cv2.namedWindow("Visual Duplicate Check - 1 box per person", cv2.WINDOW_NORMAL)
print("="*70)
print("VISUAL DUPLICATE CHECK")
print("Video: clip5.mp4 dense 60")
print("Diagnostic: backend/logs/tracking_diagnostic.log (frames 1-100)")
print("Check: 1 person = 1 green box + 1 ID, no double boxes. Press Q to exit")
print("="*70)

frame_counter = 0
last_dets = []
try:
    while video.is_running():
        frame = video.read()
        if frame is None:
            time.sleep(0.005)
            if not video.is_running():
                break
            continue
        frame_counter += 1
        # Detect every 2 for smooth (as in tracker_test)
        if frame_counter % 2 == 0 or frame_counter == 1:
            dets = detector.detect(frame)
            tracks = tracker.update(dets, frame=frame)
            last_dets = dets
        else:
            for t in tracker.tracks:
                t.predict()
            dets = last_dets
            tracks = tracker.tracks

        # Draw - color by state, plus pose/ReID hints
        for t in tracks:
            col = (0,255,0) if t.state.name=="CONFIRMED" else (0,255,255) if "TENTATIVE" in t.state.name else (0,0,255)
            b = t.motion.bbox
            cv2.rectangle(frame.image, (b.x1,b.y1),(b.x2,b.y2), col, 2)
            cv2.putText(frame.image, f"ID{t.track_id} {t.state.name[:4]}", (b.x1, b.y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            # Show duplicate warning as text if high IoU with another track (visual check)
            # For visual, draw small red dot if this track was part of a dedup pair (check log would have DEDUP_REMOVE)
            if len(t.feature_history)>0:
                cv2.circle(frame.image, (b.x2-5, b.y1+5), 3, (0,255,255), -1)

        # Panel
        cv2.rectangle(frame.image, (10,10),(380,110),(0,0,0), -1)
        cv2.putText(frame.image, f"Frame {frame.frame_id} Dets {len(dets)} Tracks {len(tracks)}", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)
        cv2.putText(frame.image, f"Rescued {tracker.total_rescued} Dedup {tracker._last_dedup_removed if hasattr(tracker,'_last_dedup_removed') else 0}", (20,55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Check: 1 person = 1 box", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
        cv2.putText(frame.image, f"Q to exit", (20,100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)

        # Also print high IoU pairs to console for visual verification
        if frame_counter % 30 == 0:
            # Check for high IoU pairs among tracks
            from app.ai.tracker.cost import CostCalculator
            calc = CostCalculator()
            dup_pairs = []
            for i in range(len(tracks)):
                for j in range(i+1, len(tracks)):
                    iou = calc.iou(tracks[i].motion.bbox, tracks[j].motion.bbox)
                    if iou > 0.85:
                        dup_pairs.append((tracks[i].track_id, tracks[j].track_id, iou))
            if dup_pairs:
                print(f"Frame {frame.frame_id} WARNING {len(dup_pairs)} duplicate pairs IoU>=0.85: {dup_pairs[:3]}")
            else:
                print(f"Frame {frame.frame_id} OK - no duplicate IoU>=0.85 (tracks {len(tracks)} dets {len(dets)})")

        cv2.imshow("Visual Duplicate Check - 1 box per person", frame.image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    video.stop()
    detector.stop()
    cv2.destroyAllWindows()
    # Disable diagnostic after visual
    settings.DIAGNOSTIC_MODE = False
    print(f"Diagnostic log: {settings.DIAGNOSTIC_LOG_PATH} (frames 1-100)")
    print("Visual check done - verify: no double boxes on same person, 60 persons ~55-60 tracks, not 70+")
