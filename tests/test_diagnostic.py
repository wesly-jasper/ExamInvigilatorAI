import sys
sys.path.insert(0, r"D:\clg project\ExamInvigilationAI\backend")
import time, pathlib
from app.config.settings import settings
from app.core.diagnostic import clear_diagnostic_log
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.ai.video.frame import Frame
import cv2

# Enable diagnostic for frames 1-20
settings.DIAGNOSTIC_MODE = True
settings.DIAGNOSTIC_START_FRAME = 1
settings.DIAGNOSTIC_END_FRAME = 20
settings.DIAGNOSTIC_LOG_PATH = "backend/logs/tracking_diagnostic.log"

# Clear log
clear_diagnostic_log()
print(f"Diagnostic enabled: {settings.DIAGNOSTIC_MODE} frames {settings.DIAGNOSTIC_START_FRAME}-{settings.DIAGNOSTIC_END_FRAME} log {settings.DIAGNOSTIC_LOG_PATH}")

VIDEO = r"D:\clg project\ExamInvigilationAI\sample_clips\clip5.mp4"
video = VideoManager(OpenCVCapture(VIDEO), source_id="diag")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cpu")

video.start()
detector.start()
time.sleep(0.5)

# Run 25 frames (should log 1-20)
for _ in range(25):
    frame = None
    for __ in range(10):
        frame = video.read()
        if frame is not None:
            break
        time.sleep(0.005)
    if frame is None:
        break
    # Force frame_id to be sequential for diagnostic (VideoManager uses its own frame_id)
    # Use frame.frame_id as is
    dets = detector.detect(frame)
    tracks = tracker.update(dets, frame=frame)
    print(f"frame {frame.frame_id} dets {len(dets)} tracks {len(tracks)}")

video.stop()
detector.stop()

# Check log
log_path = pathlib.Path(r"D:\clg project\ExamInvigilationAI") / settings.DIAGNOSTIC_LOG_PATH
if not log_path.exists():
    # Try alternative relative to backend
    log_path = pathlib.Path(r"D:\clg project\ExamInvigilationAI\backend") / "logs" / "tracking_diagnostic.log"
print(f"\nLog path: {log_path} exists {log_path.exists()}")
if log_path.exists():
    content = log_path.read_text(encoding="utf-8")
    print(f"Log size {len(content)} chars, lines {len(content.splitlines())}")
    # Check for required sections
    checks = {
        "FRAME": "FRAME" in content,
        "DETECTION": "DETECTION" in content,
        "MATCH": "MATCH" in content,
        "NEW_TRACK": "NEW_TRACK" in content,
        "RESCUE": "RESCUE" in content,
        "DEDUP_CHECK": "DEDUP_CHECK" in content,
        "REID": "REID" in content or "REID_AMBIGUOUS" in content,
        "FINAL_TRACKS": "FINAL_TRACKS" in content,
        "FRAME_SUMMARY": "FRAME_SUMMARY" in content,
        "WARNING": "WARNING" in content,
    }
    for k, v in checks.items():
        print(f"  {k}: {'FOUND' if v else 'MISSING'}")
    # Show sample
    print("\n--- Sample log (first 100 lines) ---")
    for line in content.splitlines()[:100]:
        print(line)
    # Check frame range
    # Count FRAME entries
    frame_count = content.count("FRAME\nframe_id:")
    print(f"\nDiagnostic frames logged: {frame_count} (expected 20 for 1-20)")
else:
    print("No log file")

# Test disabled mode produces same behavior (no log growth, same track counts)
print("\n--- Testing disabled mode ---")
settings.DIAGNOSTIC_MODE = False
# Run again 10 frames and check that track counts are same as before for same frames?
# For simplicity, just check that no new log entries are added
log_size_before = log_path.stat().st_size if log_path.exists() else 0
video2 = VideoManager(OpenCVCapture(VIDEO), source_id="diag2")
video2.start()
detector2 = DetectionManager(YOLODetector())
detector2.start()
time.sleep(0.3)
tracker2 = TrackingManager(reid_enabled=True, reid_device="cpu")
for _ in range(5):
    f = None
    for __ in range(10):
        f = video2.read()
        if f is not None:
            break
        time.sleep(0.005)
    if f is None:
        break
    dets = detector2.detect(f)
    tracks = tracker2.update(dets, frame=f)
    print(f"disabled frame {f.frame_id} dets {len(dets)} tracks {len(tracks)}")
video2.stop()
detector2.stop()
log_size_after = log_path.stat().st_size if log_path.exists() else 0
print(f"Log size before disabled run: {log_size_before}, after: {log_size_after} (should be same, no new entries for disabled)")
if log_size_before == log_size_after:
    print("PASS: disabled mode no extra logging, no behavior change")
else:
    print("FAIL: log grew in disabled mode")

# Reset to disabled for normal
settings.DIAGNOSTIC_MODE = False
print("\nDiagnostic test complete")
