import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys, time, pathlib
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2
from app.ai.video.capture import OpenCVCapture
from ultralytics import YOLO

VIDEO_PATH = str(_ROOT / r"sample_clips\clip2.mp4")
cap = cv2.VideoCapture(VIDEO_PATH)
ret, img = cap.read()
cap.release()
if not ret:
    print("no frame")
    sys.exit(1)
print(f"frame shape {img.shape}")

configs = [
    ("models/yolo26n.pt", 640, 0.15),
    ("models/yolo26n.pt", 640, 0.25),
    ("models/yolo26n.pt", 960, 0.15),
    ("models/yolo26n.pt", 1280, 0.15),
    ("models/yolo26m.pt", 640, 0.15),
    ("models/yolo26m.pt", 960, 0.15),
    ("models/yolo26m.pt", 1280, 0.15),
    ("models/yolo26l.pt", 640, 0.15),
    ("models/yolo26l.pt", 960, 0.15),
    ("models/yolo26l.pt", 1280, 0.15),
]

for model_path, imgsz, conf in configs:
    full_path = pathlib.Path(str(_ROOT / r"backend")) / model_path
    if not full_path.exists():
        print(f"skip {model_path} not found")
        continue
    m = YOLO(str(full_path))
    # warmup
    _ = m.predict(img, imgsz=imgsz, conf=conf, iou=0.45, device="cpu", half=False, verbose=False)
    times=[]
    dets_last=0
    for _ in range(5):
        t0=time.perf_counter()
        res = m.predict(img, imgsz=imgsz, conf=conf, iou=0.45, device="cpu", half=False, verbose=False)
        dt=(time.perf_counter()-t0)*1000
        times.append(dt)
        # count person class 0
        cnt=0
        for r in res:
            for b in r.boxes:
                if int(b.cls.item())==0:
                    cnt+=1
        dets_last=cnt
    avg=sum(times[1:])/max(1,len(times)-1)
    print(f"{model_path:20} imgsz {imgsz:4} conf {conf:.2f} -> dets {dets_last:2} avg {avg:.0f}ms (range {min(times):.0f}-{max(times):.0f})")
