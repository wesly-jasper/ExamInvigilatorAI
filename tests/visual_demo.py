import sys
sys.path.insert(0, r"D:\clg project\ExamInvigilationAI\backend")
import cv2, time
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager

VIDEO_IN = r"D:\clg project\ExamInvigilationAI\sample_clips\clip5.mp4"
VIDEO_OUT = r"D:\clg project\ExamInvigilationAI\clips\visual_demo_output.mp4"

video = VideoManager(OpenCVCapture(VIDEO_IN), source_id="visual")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cuda" if __import__("torch").cuda.is_available() else "cpu")

video.start()
detector.start()
# Get video props for writer
cap = cv2.VideoCapture(VIDEO_IN)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))
print(f"Writing demo to {VIDEO_OUT} {w}x{h} {fps}fps")

frame_counter=0
last_dets=[]
for _ in range(90):  # 90 frames ~3 sec
    frame=None
    for __ in range(5):
        frame=video.read()
        if frame is not None:
            break
        time.sleep(0.005)
    if frame is None:
        break
    frame_counter+=1
    should_detect = (frame_counter % 2 == 0) or frame_counter==1
    if should_detect:
        dets = detector.detect(frame)
        tracks = tracker.update(dets, frame=frame)
        last_dets = dets
    else:
        for t in tracker.tracks:
            t.predict()
        dets = last_dets
        tracks = tracker.tracks
    # Draw
    for t in tracks:
        col = (0,255,0) if t.state.name=="CONFIRMED" else (0,255,255) if t.state.name=="TENTATIVE" else (0,0,255)
        b=t.motion.bbox
        cv2.rectangle(frame.image, (b.x1,b.y1),(b.x2,b.y2), col, 2)
        cv2.putText(frame.image, f"ID{t.track_id} {t.state.name[:3]}", (b.x1, b.y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    # Panel
    cv2.rectangle(frame.image, (10,10),(300,90),(0,0,0), -1)
    cv2.putText(frame.image, f"Dets {len(dets)} Tracks {len(tracks)}", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)
    cv2.putText(frame.image, f"FPS {frame.fps:.1f}", (20,55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)
    cv2.putText(frame.image, f"ReID {tracker.total_reid_extractions}", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)
    out.write(frame.image)
    if frame_counter % 30 ==0:
        print(f"frame {frame.frame_id} dets {len(dets)} tracks {len(tracks)}")

out.release()
video.stop()
detector.stop()
print(f"Done {VIDEO_OUT} - open with VLC / import to frontend")
# Also save a sample image
sample_path = r"D:\clg project\ExamInvigilationAI\clips\visual_sample.jpg"
cv2.imwrite(sample_path, frame.image)
print(f"Sample image {sample_path}")
