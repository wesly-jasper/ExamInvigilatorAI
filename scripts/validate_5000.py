import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys, time, cv2
sys.path.insert(0, str(_ROOT / r"backend"))
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.tracker.cost import CostCalculator
import inspect

print("=== COST iou ===")
print(inspect.getsource(CostCalculator.iou))
print("=== rescue threshold ===")
tm0=TrackingManager()
print(f"default rescue_iou_threshold={tm0.rescue_iou_threshold}")

VIDEO_PATH = str(_ROOT / r"sample_clips\clip2.mp4")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(rescue_iou_threshold=0.35)

detector.start()
cap=cv2.VideoCapture(VIDEO_PATH)
native_fps=cap.get(cv2.CAP_PROP_FPS)
print(f"native {native_fps}")

from app.ai.video.frame import Frame
frame_id=0
video_frames=0
frame_counter=0
DETECT_EVERY_N=2
last_dets=[]
# For per 100 video frames rescued
# manager tracks window per 100 tracker.update (100 detected frames =200 video)
# We'll report both manager window and our own per 500
target=5200
print("="*70)
print(f"VALIDATION 5000+ rescue 0.35 fast no throttle")
print("="*70)
# Track rescued per 100 video frames ourselves
window_start_rescued=0
try:
    while video_frames < target:
        ret, img = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frame_id+=1
        video_frames+=1
        frame_counter+=1
        frame=Frame(image=img, frame_id=frame_id, timestamp=time.time(), fps=native_fps, source_id="clip2")
        should_detect = (frame_counter%DETECT_EVERY_N==0) or frame_counter==1
        if should_detect:
            dets=detector.detect(frame)
            tracks=tracker.update(dets)
            last_dets=dets
        else:
            for t in tracker.tracks:
                t.predict()
            dets=last_dets
            tracks=tracker.tracks
        if video_frames % 100 == 0:
            # per 100 video frames rescued delta
            # we can compute from tracker.total_rescued - window_start
            pass
        if video_frames % 500 == 0:
            conf=sum(1 for t in tracks if t.state.name=="CONFIRMED")
            tent=sum(1 for t in tracks if t.state.name=="TENTATIVE")
            lost=sum(1 for t in tracks if t.state.name=="LOST")
            avg_hits=sum(t.statistics.hits for t in tracks)/max(1,len(tracks))
            avg_miss=sum(t.statistics.misses for t in tracks)/max(1,len(tracks))
            leak = len(tracks) > max(len(dets)+20, int(len(dets)*1.5))
            dup = len(set(t.track_id for t in tracks)) != len(tracks)
            # rescued per 100 from manager last window + current
            # manager window is per 100 tracker updates (200 video), so per 500 video =2.5 windows
            total=tracker.total_rescued
            window=tracker.window_rescued
            last_window=tracker.last_window_rescued
            # get ious for last window if available
            ious = getattr(tracker, "_rescued_ious_window", [])
            if ious:
                avg_iou=sum(ious)/len(ious)
                iou_str=f"{min(ious):.2f}-{max(ious):.2f} avg {avg_iou:.2f} n={len(ious)}"
            else:
                iou_str="n=0"
            # also compute per 500 delta from tracker.total
            rescued_per_500 = total - window_start_rescued
            # estimate per 100
            rescued_per_100 = rescued_per_500 /5
            print("="*70)
            print(f"Frame              : {frame.frame_id} (video {video_frames})")
            print(f"FPS video          : {native_fps:.1f}")
            print(f"FPS display        : N/A")
            print(f"Infer ms           : {detector.detector.metrics.inference_time_ms:.1f}")
            print()
            print(f"Detections         : {len(dets)}")
            print(f"Tracks             : {len(tracks)}")
            print()
            print(f"Confirmed          : {conf}")
            print(f"Tentative          : {tent}")
            print(f"Lost               : {lost}")
            print()
            print(f"Average Hits       : {avg_hits:.2f}")
            print(f"Average Misses     : {avg_miss:.2f}")
            print()
            print(f"Rescued (window)   : {window} last100 {last_window} total {total} per100~{rescued_per_100:.0f} IoUs {iou_str}")
            print(f"Track Leak         : {'YES' if leak else 'NO'}")
            print(f"Duplicate IDs      : {'YES' if dup else 'NO'}")
            print("="*70)
            window_start_rescued=total
            # clear ious window for next 500
            if hasattr(tracker, "_rescued_ious_window"):
                tracker._rescued_ious_window=[]
            sys.stdout.flush()
finally:
    detector.stop()
    cap.release()
    print(f"FINAL video {video_frames} total_rescued {tracker.total_rescued} tracks {len(tracker.tracks)} dets {len(last_dets) if last_dets else 0}")
    # final distribution
    # we lost window ious due to clear, but total still? We need all
    # For final, we can just say rescued per 100 avg
    print(f"Tracks flat? start 45 -> {len(tracker.tracks)} after {video_frames} (vs 64->77 before fix)")
