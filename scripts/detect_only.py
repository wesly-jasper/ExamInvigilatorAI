import argparse
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo26n-pose.pt"
DEFAULT_VIDEO = ROOT / "sample_clips" / "clip5.mp4"

parser = argparse.ArgumentParser(description="YOLO26n-Pose person detection demo")
parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="YOLO pose weights (default: models/yolo26n-pose.pt)")
parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Input video (default: sample_clips/clip5.mp4)")
parser.add_argument("--device", default=None, help="Inference device, e.g. 0 or cpu (default: CUDA if available, else CPU)")
args = parser.parse_args()

MODEL_PATH = args.model.resolve()
VIDEO_PATH = args.video.resolve()
DEVICE = args.device or (0 if torch.cuda.is_available() else "cpu")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

# Load the pose model
model = YOLO(str(MODEL_PATH))
print("YOLO26n-Pose loaded successfully.")
print("Press Q to quit | Press S to save a screenshot.")

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

WINDOW = "YOLO26n-Pose | Person Detection"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 650)

frame_number = 0

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Video finished.")
            break

        frame_number += 1

        # Run only YOLO pose inference.
        result = model.predict(
            frame,
            imgsz=1568,
            conf=0.20,
            device=DEVICE,
            verbose=False,
        )[0]

        # Draw boxes and pose skeletons.
        annotated = result.plot()

        count = len(result.boxes) if result.boxes is not None else 0

        cv2.putText(
            annotated,
            f"YOLO26n-Pose | Persons detected: {count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Fit the display to the screen without changing saved image quality.
        h, w = annotated.shape[:2]
        scale = min(1100 / w, 650 / h, 1.0)
        preview = cv2.resize(
            annotated,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

        cv2.imshow(WINDOW, preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        if key == ord("s"):
            screenshot = ROOT / f"yolo_pose_frame_{frame_number:05d}.png"
            cv2.imwrite(str(screenshot), annotated)
            print(f"Screenshot saved: {screenshot}")

finally:
    cap.release()
    cv2.destroyAllWindows()
