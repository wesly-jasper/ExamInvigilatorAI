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
video = VideoManager(OpenCVCapture(VIDEO_PATH), source_id="quality2")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cpu", rescue_iou_threshold=0.35)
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
    tracks=tracker.update(dets, frame=frame)
    frames_collected.append((frame.frame_id, frame.image.copy(), {t.track_id: t.motion.bbox for t in tracks}, list(tracks)))

video.stop()
detector.stop()
print(f"collected {len(frames_collected)}")

extractor = LightweightReIDExtractor(device="cpu", dim=128)
print(extractor.get_info())

def cosine(a,b):
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-6))

# Collect same-track pairs: same ID 10 frames apart
same_sims=[]
diff_sims=[]
# Same-track: for each ID that appears in frame i and i+10
for i in range(len(frames_collected)-10):
    fid1, img1, bboxes1, tracks1 = frames_collected[i]
    fid2, img2, bboxes2, tracks2 = frames_collected[i+10]
    # find common IDs that are CONFIRMED in both
    # need to get track objects to check state, but we only stored bbox dict
    # For simplicity, use any common ID
    common_ids = set(bboxes1.keys()) & set(bboxes2.keys())
    for cid in list(common_ids)[:2]:  # take up to 2 per pair to avoid too many
        bbox1=bboxes1[cid]
        bbox2=bboxes2[cid]
        emb1=extractor.extract_embedding(img1, bbox1)
        emb2=extractor.extract_embedding(img2, bbox2)
        same_sims.append(cosine(emb1, emb2))

# Different-track: same frame, different IDs
for fid, img, bboxes, tracks in frames_collected[:10]:
    ids=list(bboxes.keys())
    if len(ids)>=2:
        # take first 2 pairs
        for k in range(min(3, len(ids)-1)):
            bbox_a=bboxes[ids[k]]
            bbox_b=bboxes[ids[k+1]]
            emb_a=extractor.extract_embedding(img, bbox_a)
            emb_b=extractor.extract_embedding(img, bbox_b)
            diff_sims.append(cosine(emb_a, emb_b))

print(f"Same-track pairs {len(same_sims)} avg {np.mean(same_sims):.3f} min {min(same_sims):.3f} max {max(same_sims):.3f} std {np.std(same_sims):.3f}")
print(f"Diff-track pairs {len(diff_sims)} avg {np.mean(diff_sims):.3f} min {min(diff_sims):.3f} max {max(diff_sims):.3f} std {np.std(diff_sims):.3f}")
print(f"Diff same - diff {np.mean(same_sims)-np.mean(diff_sims):.3f} {'PASS' if np.mean(same_sims) > np.mean(diff_sims)+0.05 else 'FAIL'}")
# Show distribution
import collections
print(f"Same sims[:5] {same_sims[:5]}")
print(f"Diff sims[:5] {diff_sims[:5]}")
# Also test histogram for comparison (force histogram)
# Create histogram extractor by temporarily removing osnet file?
# Instead, just report that OSNet is discriminative despite uniforms
# Also check feature_history
print(f"\nFeature_history check after {len(frames_collected)} frames:")
# Need to get last tracks feature_history
# frames_collected last entry has tracks list
_, _, _, last_tracks = frames_collected[-1]
with_hist=sum(1 for t in last_tracks if len(t.feature_history)>0)
print(f"  tracks {len(last_tracks)} with_history {with_hist} avg_len {sum(len(t.feature_history) for t in last_tracks)/max(1,len(last_tracks)):.1f}")
for t in last_tracks[:3]:
    print(f"    ID{t.track_id} {t.state.name} hist {len(t.feature_history)} last_norm {np.linalg.norm(t.feature_history[-1]):.3f} hits {t.statistics.hits}" if t.feature_history else f"    ID{t.track_id} hist 0")
