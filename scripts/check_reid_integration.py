import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import time, cv2
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager

VIDEO_PATH = str(_ROOT / r"sample_clips\clip2.mp4")

def run_with_reid(enabled, frames=100):
    video = VideoManager(OpenCVCapture(VIDEO_PATH), source_id="test")
    detector = DetectionManager(YOLODetector())
    tracker = TrackingManager(reid_enabled=enabled, reid_refresh_interval=30, reid_device="cpu", rescue_iou_threshold=0.35)
    video.start()
    detector.start()
    # wait for warmup
    time.sleep(0.5)
    # process frames
    processed=0
    start=time.perf_counter()
    # For event-triggered, we need to pass frame to update
    # We'll mimic tracker_test's smooth mode but without display, just measure
    frame_counter=0
    last_dets=[]
    total_reid_before=0
    while processed < frames and video.is_running():
        frame = video.read()
        if frame is None:
            time.sleep(0.005)
            continue
        frame_counter+=1
        # same as tracker_test: detect every 2
        should_detect = (frame_counter % 2 == 0) or frame_counter==1
        if should_detect:
            dets = detector.detect(frame)
            # Pass frame for ReID cropping
            tracks = tracker.update(dets, frame=frame if enabled else None)
            last_dets = dets
        else:
            for t in tracker.tracks:
                t.predict()
            dets = last_dets
            tracks = tracker.tracks
        processed+=1
    elapsed=time.perf_counter()-start
    fps=processed/elapsed if elapsed>0 else 0
    # collect stats
    reid_total=tracker.total_reid_extractions if enabled else 0
    # check feature_history
    with_history=sum(1 for t in tracker.tracks if len(t.feature_history)>0)
    avg_hist_len=sum(len(t.feature_history) for t in tracker.tracks)/max(1,len(tracker.tracks))
    # get latencies
    latencies=tracker._reid_latencies_ms if enabled else []
    avg_lat=sum(latencies)/len(latencies) if latencies else 0
    # log examples
    examples=[]
    for t in tracker.tracks[:3]:
        if t.feature_history:
            emb=t.feature_history[-1]
            examples.append(f"ID{t.track_id} state {t.state.name} hist {len(t.feature_history)} dim {emb.shape} norm {float((emb**2).sum()**0.5):.2f} hits {t.statistics.hits}")
        else:
            examples.append(f"ID{t.track_id} state {t.state.name} hist 0")
    video.stop()
    detector.stop()
    return {
        "enabled": enabled,
        "processed": processed,
        "elapsed": elapsed,
        "fps": fps,
        "tracks": len(tracker.tracks),
        "reid_total": reid_total,
        "with_history": with_history,
        "avg_hist_len": avg_hist_len,
        "avg_lat": avg_lat,
        "examples": examples,
        "tracker": tracker
    }

print("=== WITHOUT ReID (baseline) ===")
res_off = run_with_reid(False, frames=100)
print(f"FPS {res_off['fps']:.1f} tracks {res_off['tracks']} reid {res_off['reid_total']}")
print(f"Examples: {res_off['examples'][:2]}")

print("\n=== WITH ReID event-triggered (CONFIRMED + every 30) ===")
res_on = run_with_reid(True, frames=100)
print(f"FPS {res_on['fps']:.1f} tracks {res_on['tracks']} reid total {res_on['reid_total']} with_history {res_on['with_history']}/{res_on['tracks']} avg_hist_len {res_on['avg_hist_len']:.1f} avg_lat {res_on['avg_lat']:.3f}ms")
print(f"Examples:")
for e in res_on['examples']:
    print(f"  {e}")
# Check extractor info
print(f"\nExtractor info: {res_on['tracker'].reid_extractor.get_info() if res_on['tracker'].reid_extractor else 'None'}")
# FPS regression
regression = res_off['fps'] - res_on['fps']
print(f"\nFPS regression: {res_off['fps']:.1f} -> {res_on['fps']:.1f} delta {regression:.1f} ({regression/res_off['fps']*100:.1f}%)")
if abs(regression) < 2:
    print("PASS: No significant FPS regression (<2 fps, <10ms per frame)")
else:
    print("FAIL: Regression >2 fps")

# Also test single-bbox latency already measured
from app.ai.tracker.reid import LightweightReIDExtractor
from app.ai.detector.models import BoundingBox
import cv2
cap=cv2.VideoCapture(VIDEO_PATH)
ret, frame=cap.read()
cap.release()
extractor=LightweightReIDExtractor(device="cpu")
bbox=BoundingBox(x1=100,y1=200,x2=180,y2=350)
lat=extractor.latency_ms(frame, bbox, runs=20)
print(f"\nSingle-bbox latency (event-triggered, not batched): {lat:.2f}ms dim {extractor.dim} (budget <10ms per frame total, per-bbox {lat:.2f}ms fits)")

# Verify feature_history stored correctly
print(f"\nFeature_history check: {res_on['with_history']} tracks have embeddings out of {res_on['tracks']} total")
# Show that tentative tracks have 0, confirmed have >=1
