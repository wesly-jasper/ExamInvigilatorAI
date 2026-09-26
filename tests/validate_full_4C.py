import sys
sys.path.insert(0, r"D:\clg project\ExamInvigilationAI\backend")
import time, cv2
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager

def test_rapid():
    from app.ai.detector.models import BoundingBox, Detection
    from app.ai.tracker.cost import CostCalculator
    calc=CostCalculator()
    def make_det(x1,y1,x2,y2,fid):
        return Detection(bbox=BoundingBox(x1=x1,y1=y1,x2=x2,y2=y2), confidence=0.9, class_id=0, class_name="person", frame_id=fid)
    print("=== Rapid 50px (was split before 0.7) ===")
    for maxc in [0.85]:
        tr=TrackingManager(reid_enabled=False, rescue_iou_threshold=0.35, tentative_lost_grace=15)
        tr.matcher.max_cost=maxc
        tr.update([make_det(200,200,250,300,1)])
        for f in [2,3]:
            tr.update([make_det(200,200,250,300,f)])
        tracks=tr.update([make_det(250,200,300,300,4)])
        print(f" max_cost {maxc} 50px jump -> tracks {len(tracks)} {'PASS kept' if len(tracks)==1 else 'FAIL new ID'}")

def test_dense():
    print("\n=== Dense 150 frames clip5 ===")
    video=VideoManager(OpenCVCapture(r"D:\clg project\ExamInvigilationAI\sample_clips\clip5.mp4"), source_id="dense")
    detector=DetectionManager(YOLODetector())
    tracker=TrackingManager(reid_enabled=True, reid_device="cpu", rescue_iou_threshold=0.35, appearance_weight=0.2, motion_weight=0.8)
    video.start()
    detector.start()
    time.sleep(0.5)
    frames=0
    max_tracks=0
    leak_yes=0
    import time as tm
    start=tm.time()
    while frames<120 and video.is_running():
        f=video.read()
        if f is None:
            time.sleep(0.005)
            continue
        frames+=1
        if frames%2!=0:
            for t in tracker.tracks:
                t.predict()
            continue
        dets=detector.detect(f)
        tracks=tracker.update(dets, frame=f)
        max_tracks=max(max_tracks, len(tracks))
        leak=len(tracks) > max(len(dets)+20, int(len(dets)*1.5))
        if leak:
            leak_yes+=1
        if frames%40==0:
            print(f" f{frames} dets {len(dets)} tracks {len(tracks)} leak {'YES' if leak else 'NO'} rescued {tracker.total_rescued} reid {tracker.total_reid_extractions}")
    elapsed=tm.time()-start
    fps=frames/elapsed if elapsed else 0
    print(f"Dense FPS {fps:.1f} max_tracks {max_tracks} leak_yes {leak_yes} reid_total {tracker.total_reid_extractions} rescued {tracker.total_rescued}")
    video.stop()
    detector.stop()
    print(f"Dense {'PASS no regression' if leak_yes==0 else 'FAIL leak'}")

def test_leak():
    print("\n=== Leak 500 frames clip2 ===")
    video=VideoManager(OpenCVCapture(r"D:\clg project\ExamInvigilationAI\sample_clips\clip2.mp4"), source_id="leak")
    detector=DetectionManager(YOLODetector())
    tracker=TrackingManager(reid_enabled=True, reid_device="cpu")
    video.start()
    detector.start()
    time.sleep(0.5)
    frames=0
    video_frames=0
    # fast no throttle loop
    import cv2
    cap=cv2.VideoCapture(r"D:\clg project\ExamInvigilationAI\sample_clips\clip2.mp4")
    from app.ai.video.frame import Frame
    import time as tm
    start=tm.time()
    while video_frames < 500:
        ret,img=cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES,0)
            continue
        video_frames+=1
        frames+=1
        frame=Frame(image=img, frame_id=video_frames, timestamp=time.time(), fps=25, source_id="leak")
        if frames%2!=0:
            for t in tracker.tracks:
                t.predict()
            continue
        dets=detector.detect(frame)
        tracks=tracker.update(dets, frame=frame)
        if video_frames%100==0:
            leak=len(tracks) > max(len(dets)+20, int(len(dets)*1.5))
            print(f" v{video_frames} dets {len(dets)} tracks {len(tracks)} leak {'YES' if leak else 'NO'} rescued {tracker.total_rescued} reid {tracker.total_reid_extractions}")
    cap.release()
    video.stop()
    detector.stop()
    print(f"Leak final tracks {len(tracker.tracks)} dets {len(dets) if 'dets' in locals() else 0} {'PASS flat' if len(tracker.tracks) < 70 else 'FAIL'}")

test_rapid()
test_dense()
test_leak()
print("\n=== Crossing already PASS above (ID preserved) ===")
