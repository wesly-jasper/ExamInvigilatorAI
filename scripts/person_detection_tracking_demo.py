import argparse
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo26n-pose.pt"
DEFAULT_VIDEO = ROOT / "sample_clips" / "clip5.mp4"

parser = argparse.ArgumentParser(description="YOLO26n-Pose detection + ByteTrack demo")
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

# Load YOLO pose model
model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

WINDOW = "YOLO26n-Pose | Detection + ByteTrack"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 650)

frame_number = 0
print("YOLO26n-Pose detection + ByteTrack started.")
print("Press Q to quit | Press S to save a screenshot.")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Video finished.")
            break

        frame_number += 1

        # Detect people and track them across consecutive frames.
        result = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=1568,
            conf=0.20,
            device=DEVICE,
            verbose=False,
        )[0]

        # Draw bounding boxes, track IDs, and pose skeletons.
        annotated = result.plot()

        detection_count = (
            len(result.boxes) if result.boxes is not None else 0
        )

        track_ids = []
        if result.boxes is not None and result.boxes.id is not None:
            track_ids = [
                int(track_id)
                for track_id in result.boxes.id.int().cpu().tolist()
            ]

        cv2.putText(
            annotated,
            f"YOLO26n-Pose + ByteTrack | Detections: {detection_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            annotated,
            f"Visible track IDs: {len(track_ids)}",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Resize only the preview; keep the screenshot full resolution.
        h, w = annotated.shape[:2]
        scale = min(1100 / w, 650 / h, 1.0)

        preview = cv2.resize(
            annotated,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

        cv2.imshow(WINDOW, preview)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        if key == ord("s"):
            screenshot_path = (
                ROOT / f"detection_tracking_frame_{frame_number:05d}.png"
            )
            cv2.imwrite(str(screenshot_path), annotated)
            print(f"Screenshot saved: {screenshot_path}")
            print(f"Track IDs in this frame: {track_ids}")

finally:
    cap.release()
    cv2.destroyAllWindows()
