import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import time, cv2, numpy as np, statistics
from app.ai.detector.models import BoundingBox

VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
cap = cv2.VideoCapture(VIDEO)
ret, frame = cap.read()
cap.release()
print(f"frame {frame.shape}")

# Create realistic face crops from a person bbox (simulate upper 40%)
bbox = BoundingBox(x1=800, y1=400, x2=950, y2=700)  # person
# For testing, use upper 40% as face
face_h = int((bbox.y2 - bbox.y1) * 0.4)
face_bbox = BoundingBox(x1=bbox.x1, y1=bbox.y1, x2=bbox.x2, y2=bbox.y1+face_h)

import torch
print(f"torch {torch.__version__} cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")

candidates = []

# Candidate A: MediaPipe Face Mesh
try:
    import mediapipe as mp
    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
    candidates.append(("MediaPipe FaceMesh 468", mp_face))
    print("MediaPipe available")
except Exception as e:
    print(f"MediaPipe not available {e}")

# Candidate B: 6DRepNet-MobileNet stub (our head_pose.py)
try:
    from app.ai.tracker.head_pose import HeadPoseEstimator as HPE1
    hpe = HPE1(device="cuda" if torch.cuda.is_available() else "cpu")
    candidates.append(("6DRepNet-MobileNet stub 64x64", hpe))
    print(f"6DRepNet stub {hpe.get_info()}")
except Exception as e:
    print(f"6DRepNet stub fail {e}")

# Candidate C: HopeNet-lite style (ResNet18 backbone stub) - simulate via same but different input
try:
    from app.ai.tracker.headpose import HeadPoseEstimator as HPE2
    hpe2 = HPE2(device="cuda" if torch.cuda.is_available() else "cpu", input_size=(128,64))
    candidates.append(("HeadPose stub 128x64", hpe2))
    print(f"HeadPose stub {hpe2.get_info()}")
except Exception as e:
    print(f"HeadPose stub fail {e}")

# Benchmark latency per candidate
for name, model in candidates:
    print(f"\n=== {name} ===")
    # Warmup
    for _ in range(3):
        try:
            if "MediaPipe" in name:
                # MediaPipe expects RGB 128x128 face crop
                h,w = frame.shape[:2]
                x1,y1,x2,y2 = int(face_bbox.x1), int(face_bbox.y1), int(face_bbox.x2), int(face_bbox.y2)
                crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
                if crop.size==0:
                    continue
                crop = cv2.resize(crop, (128,128))
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                results = model.process(crop_rgb)
            else:
                # HeadPoseEstimator
                model.estimate(frame, face_bbox)
        except Exception as e:
            print(f"warmup fail {e}")
    times=[]
    for _ in range(20):
        t0=time.perf_counter()
        if "MediaPipe" in name:
            h,w = frame.shape[:2]
            x1,y1,x2,y2 = int(face_bbox.x1), int(face_bbox.y1), int(face_bbox.x2), int(face_bbox.y2)
            crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
            crop = cv2.resize(crop, (128,128))
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            results = model.process(crop_rgb)
            # Simulate SolvePnP for yaw/pitch/roll would be extra ~2ms
        else:
            yaw,pitch,roll = model.estimate(frame, face_bbox) if hasattr(model, "estimate") else model.extract_pose(frame, face_bbox).values()
            # For headpose stub, extract_pose returns dict
            if isinstance(model, type(hpe2)):
                res = model.extract_pose(frame, face_bbox)
                yaw=pitch=roll=0
        times.append((time.perf_counter()-t0)*1000)
    print(f"latency per bbox: mean {statistics.mean(times):.1f}ms median {statistics.median(times):.1f} p95 {sorted(times)[int(0.95*len(times))]:.1f} min {min(times):.1f} max {max(times):.1f}")
    # Budget check: 14ms at 15fps, 48ms at 10fps
    per_frame_2 = statistics.mean(times)*2
    per_frame_60 = statistics.mean(times)*60
    print(f"  2 per frame (event-triggered): {per_frame_2:.1f}ms {'PASS <14ms' if per_frame_2<14 else 'FAIL >14ms'} (60 per frame: {per_frame_60:.1f}ms)")

# Angle accuracy sanity (synthetic)
print("\n=== Angle accuracy sanity (synthetic crops) ===")
# Create synthetic face-like crops: we can't know true yaw, but we can check that model produces plausible range -90..90 and confidence
# For real validation, we would manually label 3 scenarios: forward (yaw ~0), neighbor (~±35), down (~30 pitch)
# Here we just check that estimator returns within range and not NaN
for name, model in candidates:
    if "MediaPipe" in name:
        continue
    for scenario, yaw_exp in [("forward",0), ("neighbor left", -40), ("down", 30)]:
        # Use same bbox but different synthetic image (we can't simulate head turn without real face, so just check range)
        y,p,r = model.estimate(frame, face_bbox) if hasattr(model, "estimate") else (0,0,0)
        # For headpose stub, extract_pose
        if hasattr(model, "extract_pose"):
            res = model.extract_pose(frame, face_bbox)
            y=res["yaw"]; p=res["pitch"]; r=res["roll"]
        print(f"{name} {scenario} -> yaw {y:.1f} pitch {p:.1f} roll {r:.1f} {'in range' if -90<=y<=90 else 'out'}")
