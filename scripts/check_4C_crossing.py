import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
from app.ai.detector.models import BoundingBox, Detection
from app.ai.tracker.manager import TrackingManager
import numpy as np

def make_det(x1,y1,x2,y2,fid):
    return Detection(bbox=BoundingBox(x1=x1,y1=y1,x2=x2,y2=y2), confidence=0.9, class_id=0, class_name="person", frame_id=fid)

# Simulate crossing with appearance: two persons with different colors (histogram will differ)
# Person A red-ish, Person B blue-ish - we'll use different bbox sizes to simulate different appearance?
# Actually histogram will differentiate by color, but our synthetic test uses same frame image for both, so crops will be similar?
# Instead, we will test crossing logic with real frame crops if possible, but for synthetic we can test that blending preserves ID
# For this test, we will use manager with blending and check that after cross, IDs are preserved (not swapped)

# Create a dummy frame with two colored regions to make embeddings different
import cv2, numpy as np
# Create synthetic frame 640x480 with red left, blue right
frame_img = np.zeros((480,640,3), dtype=np.uint8)
# Person A at left: red
cv2.rectangle(frame_img, (100,200),(150,300),(0,0,255), -1)
# Person B at right: blue
cv2.rectangle(frame_img, (300,200),(350,300),(255,0,0), -1)
from app.ai.video.frame import Frame
frame = Frame(image=frame_img, frame_id=1, timestamp=0, fps=30, source_id="test")

tracker = TrackingManager(reid_enabled=True, reid_device="cpu", appearance_weight=0.2, motion_weight=0.8, rescue_iou_threshold=0.35)
# Need to init tracks as CONFIRMED with embeddings
# Update 4 times to make them CONFIRMED and get embeddings
for f in [1,2,3,4]:
    dets = [make_det(100+(f-1)*20,200,150+(f-1)*20,300,f), make_det(320-(f-1)*20,200,370-(f-1)*20,300,f)]
    # Update frame each time - need to update frame image to have moving colors?
    # For simplicity, use same frame but bbox moves
    frame.frame_id=f
    # Move red/blue in frame for realism - recreate frame each time
    img = np.zeros((480,640,3), dtype=np.uint8)
    # A moves right (red)
    cv2.rectangle(img, (100+(f-1)*20,200),(150+(f-1)*20,300),(0,0,255), -1)
    # B moves left (blue)
    cv2.rectangle(img, (320-(f-1)*20,200),(370-(f-1)*20,300),(255,0,0), -1)
    frame.image = img
    tracker.update(dets, frame=frame)

print(f"Before cross: {[(t.track_id, t.state.name, (t.motion.bbox.x1+t.motion.bbox.x2)//2) for t in tracker.tracks]}")
for t in tracker.tracks:
    print(f" ID{t.track_id} hist {len(t.feature_history)}")

# Occlusion: only one det at 190
img_occ = np.zeros((480,640,3), dtype=np.uint8)
cv2.rectangle(img_occ, (190,200),(240,300),(0,255,0), -1) # green merged
frame.image = img_occ
frame.frame_id=5
tracks = tracker.update([make_det(190,200,240,300,5)], frame=frame)
print(f"Occlusion: {[(t.track_id, t.state.name, t.statistics.misses) for t in tracks]}")

# Cross: swapped positions - A now at 260 (red), B at 140 (blue) - colors should help disambiguate
img_cross = np.zeros((480,640,3), dtype=np.uint8)
cv2.rectangle(img_cross, (260,200),(310,300),(0,0,255), -1) # A red now right
cv2.rectangle(img_cross, (140,200),(190,300),(255,0,0), -1) # B blue now left
frame.image = img_cross
frame.frame_id=6
dets_cross = [make_det(140,200,190,300,6), make_det(260,200,310,300,6)]
# Before update, check ambiguous
tracker._predict_tracks()
import copy
cost = tracker._build_cost_matrix(dets_cross)
amb = tracker._find_ambiguous_detections(cost, dets_cross, ambiguity_band=0.1, ambiguity_iou=0.3)
print(f"Cost matrix before blending:\n{cost}")
print(f"Ambiguous {amb}")
# Now blend
cost_blended = tracker._blend_appearance_cost(cost.copy(), dets_cross, frame, amb)
print(f"Cost after blending (0.8 motion +0.2 appearance):\n{cost_blended}")
# Now do full update
tracks = tracker.update(dets_cross, frame=frame)
print(f"After cross: {[(t.track_id, (t.motion.bbox.x1+t.motion.bbox.x2)//2, t.state.name, len(t.feature_history)) for t in tracks]}")
# Check ID preservation: left position 140 should be ID2 (blue, originally right), right 260 should be ID1 (red)
# Original: ID1 left red, ID2 right blue. After cross, left blue should be ID2, right red should be ID1
left_track = [t for t in tracks if (t.motion.bbox.x1+t.motion.bbox.x2)//2 < 200]
right_track = [t for t in tracks if (t.motion.bbox.x1+t.motion.bbox.x2)//2 > 200]
left_id = left_track[0].track_id if left_track else None
right_id = right_track[0].track_id if right_track else None
print(f"Left pos ID {left_id} (expected 2 blue), Right pos ID {right_id} (expected 1 red)")
if left_id==2 and right_id==1:
    print("PASS: IDs preserved through cross (appearance tie-breaker worked)")
elif left_id==1 and right_id==2:
    print("FAIL: IDs swapped (motion-only would swap, appearance didn't help)")
else:
    print(f"AMBIGUOUS: IDs {left_id},{right_id}")
