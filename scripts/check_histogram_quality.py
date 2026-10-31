import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2, numpy as np
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.ai.tracker.reid import LightweightReIDExtractor
import time

VIDEO_PATH = str(_ROOT / r"sample_clips\clip2.mp4")
video = VideoManager(OpenCVCapture(VIDEO_PATH), source_id="hist_quality")
detector = DetectionManager(YOLODetector())
# Use tracker with reid disabled for collection, we will manually extract
tracker = TrackingManager(reid_enabled=False, rescue_iou_threshold=0.35)
video.start()
detector.start()
time.sleep(0.5)

frames_collected=[]
for _ in range(80):
    frame=None
    for __ in range(10):
        frame=video.read()
        if frame is not None:
            break
        time.sleep(0.005)
    if frame is None:
        continue
    dets=detector.detect(frame)
    tracks=tracker.update(dets)  # no frame, so no ReID, just tracking
    # store with frame image copy and bbox dict
    frames_collected.append((frame.frame_id, frame.image.copy(), {t.track_id: t.motion.bbox for t in tracks}, list(tracks)))
    if len(frames_collected) >= 80:
        break

video.stop()
detector.stop()
print(f"collected {len(frames_collected)}")

# Create histogram extractor forced
extractor_hist = LightweightReIDExtractor(device="cpu", dim=128)
# Force histogram even though OSNet file exists
extractor_hist.model = None
extractor_hist.model_name = "histogram forced (CPU 0.13ms)"
print(f"Extractor hist: {extractor_hist.get_info()}")

# OSNet extractor for comparison (real)
extractor_osnet = LightweightReIDExtractor(device="cpu", dim=128)
# This will load OSNet because file exists, but we already forced hist for first, so second will be OSNet
# Actually first was forced to hist, second will be OSNet (since we didn't force)
# Let's ensure second is OSNet: it already is OSNet from file, but we forced first to hist
# So extractor_osnet is still hist? Wait we did extractor_hist.model=None, but extractor_osnet is same object? No, second is new instance, will load OSNet
# So we have hist and osnet

# But we just created extractor_hist and forced, now create osnet
extractor_osnet2 = LightweightReIDExtractor(device="cpu", dim=128)
print(f"Extractor osnet: {extractor_osnet2.get_info()}")

def cosine(a,b):
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-6))

def evaluate(extractor, name):
    same_sims=[]
    diff_sims=[]
    for i in range(len(frames_collected)-10):
        fid1, img1, bboxes1, _ = frames_collected[i]
        fid2, img2, bboxes2, _ = frames_collected[i+10]
        common_ids = set(bboxes1.keys()) & set(bboxes2.keys())
        for cid in list(common_ids)[:2]:
            bbox1=bboxes1[cid]
            bbox2=bboxes2[cid]
            emb1=extractor.extract_embedding(img1, bbox1)
            emb2=extractor.extract_embedding(img2, bbox2)
            same_sims.append(cosine(emb1, emb2))
    for fid, img, bboxes, _ in frames_collected[:10]:
        ids=list(bboxes.keys())
        if len(ids)>=2:
            for k in range(min(3, len(ids)-1)):
                bbox_a=bboxes[ids[k]]
                bbox_b=bboxes[ids[k+1]]
                emb_a=extractor.extract_embedding(img, bbox_a)
                emb_b=extractor.extract_embedding(img, bbox_b)
                diff_sims.append(cosine(emb_a, emb_b))
    print(f"\n=== {name} ===")
    if same_sims and diff_sims:
        print(f"Same-track pairs {len(same_sims)} avg {np.mean(same_sims):.3f} min {min(same_sims):.3f} max {max(same_sims):.3f} std {np.std(same_sims):.3f}")
        print(f"Diff-track pairs {len(diff_sims)} avg {np.mean(diff_sims):.3f} min {min(diff_sims):.3f} max {max(diff_sims):.3f} std {np.std(diff_sims):.3f}")
        gap=np.mean(same_sims)-np.mean(diff_sims)
        print(f"Gap same-diff {gap:.3f} {'PASS >0.15' if gap>0.15 else 'FAIL <=0.15'}")
        # Check overlap: max diff vs min same
        overlap = max(diff_sims) - min(same_sims)
        print(f"Overlap max_diff {max(diff_sims):.3f} min_same {min(same_sims):.3f} overlap {overlap:.3f} {'OVERLAP' if overlap>0 else 'SEPARATED'}")
        print(f"Same[:5] {[f'{x:.3f}' for x in same_sims[:5]]}")
        print(f"Diff[:5] {[f'{x:.3f}' for x in diff_sims[:5]]}")
        return gap, overlap
    else:
        print("not enough data")
        return 0,0

gap_hist, over_hist = evaluate(extractor_hist, "HISTOGRAM (CPU 0.13ms)")
gap_osnet, over_osnet = evaluate(extractor_osnet2, "OSNet x0.25 (CPU 35ms, GPU ~4ms)")

print(f"\n=== COMPARISON ===")
print(f"Hist gap {gap_hist:.3f} overlap {over_hist:.3f}")
print(f"OSNet gap {gap_osnet:.3f} overlap {over_osnet:.3f}")
print(f"Hist is {'workable' if gap_hist>0.15 and over_hist<0.05 else 'weak/noisy'} vs OSNet 0.339 gap")
