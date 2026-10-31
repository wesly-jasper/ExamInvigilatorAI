"""
Visual YOLO Pose as primary detector - 1 forward gives bbox + 17 kpts
Shows YOLO pose skeleton + tracking IDs
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2, time
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.ai.behavior.body import BodyPoseAnalyzer

VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
video = VideoManager(OpenCVCapture(VIDEO), source_id="yolo_pose")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cpu")
body_analyzer = BodyPoseAnalyzer()

video.start()
detector.start()
cv2.namedWindow("YOLO26n-Pose as Detector + Tracker", cv2.WINDOW_NORMAL)
print("YOLO26n-Pose as primary: 1 model gives bbox + 17 kpts (no second YOLO)")
print("Green bbox = CONFIRMED, skeleton = nose/shoulder/elbow/wrist, Press Q")

# COCO skeleton connections
SKELETON = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]

try:
    frame_counter=0
    last_dets=[]
    display_fps_ema = 30.0
    last_display = time.perf_counter()
    while video.is_running():
        frame = video.read()
        if frame is None:
            time.sleep(0.005)
            continue
        # FPS display calc
        now = time.perf_counter()
        inst = 1.0 / max(1e-6, now - last_display)
        display_fps_ema = 0.85 * display_fps_ema + 0.15 * inst
        last_display = now
        frame_counter+=1
        if frame_counter % 2 == 0 or frame_counter==1:
            dets = detector.detect(frame)
            tracks = tracker.update(dets, frame=frame)
            last_dets = dets
        else:
            for t in tracker.tracks:
                t.predict()
            dets = last_dets
            tracks = tracker.tracks

        # Draw YOLO pose from detections' keypoints - dots only till wrist + eyes/ears per your ask (high visibility)
        for det in dets:
            kpts = det.metadata.get("keypoints")
            if kpts is not None:
                # Draw keypoints as dots till wrist + eyes/ears (nose, eyes, ears, shoulders, elbows, wrists) - no hips/knees/ankles
                for idx in [0,1,2,3,4,5,6,7,8,9,10]:  # nose, left_eye, right_eye, left_ear, right_ear, shoulders, elbows, wrists
                    if idx < len(kpts):
                        x,y,c = kpts[idx]
                        if c > 0.3:
                            # High visibility: white border 7px + orange inner 5px
                            cv2.circle(frame.image, (int(x),int(y)), 7, (255,255,255), -1)
                            cv2.circle(frame.image, (int(x),int(y)), 5, (0,165,255), -1)

        # Draw tracker IDs
        for t in tracks:
            col = (0,255,0) if t.state.name=="CONFIRMED" else (0,255,255)
            b=t.motion.bbox
            cv2.rectangle(frame.image, (b.x1,b.y1),(b.x2,b.y2), col, 2)
            cv2.putText(frame.image, f"ID{t.track_id}", (b.x1, b.y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            # Also show body pose from track's associated detection if available
            # For demo, just show that track has pose via detection metadata
            # The track's pose is from YOLO pose, not second model

        infer_ms = detector.detector.metrics.inference_time_ms if hasattr(detector.detector, 'metrics') else 0
        cv2.rectangle(frame.image, (10,10),(380,105),(0,0,0), -1)
        cv2.putText(frame.image, f"Video FPS {frame.fps:.1f} | Display {display_fps_ema:.1f} | Infer {infer_ms:.0f}ms", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Dets {len(dets)} Tracks {len(tracks)} YOLO-Pose", (20,55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Orange dots 5px = YOLO pose till wrist", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255),1)
        cv2.putText(frame.image, f"Green box = tracker ID", (20,100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)

        cv2.imshow("YOLO26n-Pose as Detector + Tracker", frame.image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    video.stop()
    detector.stop()
    cv2.destroyAllWindows()
    print("Done")
