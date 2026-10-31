import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
from app.ai.detector.models import BoundingBox, Detection
from app.ai.tracker.manager import TrackingManager
import numpy as np

def make_det(x1,y1,x2,y2,fid):
    return Detection(bbox=BoundingBox(x1=x1,y1=y1,x2=x2,y2=y2), confidence=0.9, class_id=0, class_name="person", frame_id=fid)

# Replicate Phase 3.5 baseline crossing test that produced ghost ID3
# From stress_baseline_v2.py cross with velocity
tracker = TrackingManager(rescue_iou_threshold=0.35, tentative_lost_grace=15)
# Build cost with direct IoU per spec
# Sequence: 3 frames to confirm, then occlusion, then cross
seq = [
    [make_det(100,200,150,300,1), make_det(320,200,370,300,1)],
    [make_det(120,200,170,300,2), make_det(300,200,350,300,2)],
    [make_det(140,200,190,300,3), make_det(280,200,330,300,3)],
]
for dets in seq:
    tracker.update(dets)

print(f"Before cross: {[(t.track_id, (t.motion.bbox.x1+t.motion.bbox.x2)//2, t.state.name) for t in tracker.tracks]}")
# Need to make them CONFIRMED: need 4 hits, so add one more
tracker.update([make_det(160,200,210,300,4), make_det(260,200,310,300,4)])
print(f"After 4 hits: {[(t.track_id, t.state.name, t.statistics.hits) for t in tracker.tracks]}")

# Occlusion frame single det
tracker.update([make_det(190,200,240,300,5)])
print(f"Occlusion: {[(t.track_id, t.state.name, t.statistics.misses) for t in tracker.tracks]}")

# Now the fragmentation frame: 2 dets after cross at positions 140 and 260 (swapped)
dets_cross = [make_det(140,200,190,300,6), make_det(260,200,310,300,6)]
# Manually build cost matrix and log best vs second delta before Hungarian
import copy
# Need to mimic tracker steps: predict is done inside update, so we need to capture cost before match
# We'll call internal methods to log
tracker._predict_tracks()
cost_matrix = tracker._build_cost_matrix(dets_cross)
print(f"\nCost matrix shape {cost_matrix.shape}")
print("Cost matrix (rows tracks, cols dets):")
for i, track in enumerate(tracker.tracks):
    tb = track.motion.predicted_bbox if track.motion.predicted_bbox else track.motion.bbox
    print(f" Track ID{track.track_id} {track.state.name} pred {tb} -> costs {cost_matrix[i]}")

# Log ambiguous detection per new method
ambiguous = tracker._find_ambiguous_detections(cost_matrix, dets_cross, ambiguity_band=0.1, ambiguity_iou=0.3)
print(f"\nAmbiguous detections with band 0.1 and iou 0.3: {ambiguous}")

# Also log per detection best vs second delta and IoU count
for j in range(len(dets_cross)):
    col = cost_matrix[:, j]
    sorted_idx = np.argsort(col)
    best = float(col[sorted_idx[0]])
    second = float(col[sorted_idx[1]]) if len(col)>1 else 999
    delta = second - best
    # Count direct IoU >0.3
    det_box = dets_cross[j].bbox
    ious = []
    for track in tracker.tracks:
        tb = track.motion.predicted_bbox if track.motion.predicted_bbox else track.motion.bbox
        iou = tracker.cost_calculator.iou(tb, det_box)
        ious.append(iou)
    count_iou = sum(1 for v in ious if v > 0.3)
    print(f" Det {j} bbox {det_box}: sorted costs {sorted(col)[:3]} best {best:.3f} second {second:.3f} delta {delta:.3f} {'AMBIGUOUS band' if delta<0.1 else ''} | IoUs {['%.2f'%v for v in ious]} count>0.3 {count_iou} {'AMBIGUOUS iou' if count_iou>=2 else ''}")

# Now Actually update to see fragmentation
# Need to reset and run full update to see ghost
# We already predicted, so need to not double predict. Let's just call update with the dets (it will predict again, but okay for demo)
# For clean, create fresh tracker and run full sequence via update
print("\n--- Full update with rescue/dedup to see ghost ---")
tracker2 = TrackingManager(rescue_iou_threshold=0.35, tentative_lost_grace=15)
for dets in seq:
    tracker2.update(dets)
tracker2.update([make_det(160,200,210,300,4), make_det(260,200,310,300,4)])
tracker2.update([make_det(190,200,240,300,5)])
tracks = tracker2.update(dets_cross)
print(f"After cross update: tracks {len(tracks)} {[(t.track_id, (t.motion.bbox.x1+t.motion.bbox.x2)//2, t.state.name) for t in tracks]}")
if len(tracks)==3:
    print("Ghost ID3 created (fragmentation) as in baseline")
else:
    print(f"Ghost? {len(tracks)} tracks")

# Also test with different band values to see what would trigger
for band in [0.03, 0.05, 0.1, 0.15, 0.2]:
    amb = tracker._find_ambiguous_detections(cost_matrix, dets_cross, ambiguity_band=band, ambiguity_iou=0.3)
    print(f" band {band:.2f} -> ambiguous {amb}")

print("\nWeights approved 0.8/0.2 configurable, not hardcoded")
