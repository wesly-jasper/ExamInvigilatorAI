import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# --------------------------------------------------
# Project paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "yolo26n-pose.pt"
DEFAULT_VIDEO = ROOT / "sample_clips" / "clip5.mp4"

parser = argparse.ArgumentParser(description="YOLO26n-Pose + ByteTrack heuristic pose-indicator demo")
parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="YOLO pose weights (default: models/yolo26n-pose.pt)")
parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Input video (default: sample_clips/clip5.mp4)")
parser.add_argument("--device", default=None, help="Inference device, e.g. 0 or cpu (default: CUDA if available, else CPU)")
args = parser.parse_args()

MODEL_PATH = args.model.resolve()
VIDEO_PATH = args.video.resolve()
DEVICE = args.device or (0 if torch.cuda.is_available() else "cpu")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

# --------------------------------------------------
# Configuration
# --------------------------------------------------
CONFIDENCE = 0.20
IMAGE_SIZE = 1568
KEYPOINT_CONFIDENCE = 0.35

# COCO keypoint indices:
# 0=nose, 5=left shoulder, 6=right shoulder
# 11=left hip, 12=right hip

# These are heuristic demonstration thresholds, not validated
# malpractice thresholds. Camera angle and pose affect results.
HEAD_TURN_RATIO = 0.22
HEAD_LOWER_RATIO = 0.40

# --------------------------------------------------
# Load model and video
# --------------------------------------------------
print("Loading YOLO26n-Pose...")
model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

WINDOW = "ExamInvigilatorAI | Detection + Tracking + Indicators"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 650)

frame_number = 0

print("Model loaded.")
print("Press S to save a screenshot.")
print("Press Q or ESC to quit.")


def valid_point(point):
    """Check that a keypoint is visible and confident enough."""
    return (
        len(point) >= 3
        and float(point[2]) >= KEYPOINT_CONFIDENCE
        and np.isfinite(point[:2]).all()
    )


def analyze_pose(keypoints):
    """
    Return heuristic visual indicators for one person's pose.

    This is not gaze estimation or a validated malpractice detector.
    """
    if keypoints is None or len(keypoints) < 13:
        return []

    nose = keypoints[0]
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_hip = keypoints[11]
    right_hip = keypoints[12]

    if not all(
        valid_point(p)
        for p in (nose, left_shoulder, right_shoulder)
    ):
        return []

    shoulder_mid_x = (
        float(left_shoulder[0]) + float(right_shoulder[0])
    ) / 2

    shoulder_mid_y = (
        float(left_shoulder[1]) + float(right_shoulder[1])
    ) / 2

    shoulder_width = float(
        np.linalg.norm(left_shoulder[:2] - right_shoulder[:2])
    )

    if shoulder_width < 8:
        return []

    nose_x, nose_y = float(nose[0]), float(nose[1])
    indicators = []

    # Nose displacement relative to shoulder midpoint.
    # This can suggest a turned head but is not reliable gaze detection.
    horizontal_ratio = abs(nose_x - shoulder_mid_x) / shoulder_width

    if horizontal_ratio > HEAD_TURN_RATIO:
        direction = (
            "left" if nose_x < shoulder_mid_x else "right"
        )
        indicators.append(f"Possible head turn: {direction}")

    # A lowered head may bring the nose closer to shoulder height.
    # Only use this heuristic if both hips are visible, to estimate
    # the person's torso scale and avoid a fixed pixel threshold.
    if (
        valid_point(left_hip)
        and valid_point(right_hip)
    ):
        hip_mid_y = (
            float(left_hip[1]) + float(right_hip[1])
        ) / 2

        torso_height = abs(hip_mid_y - shoulder_mid_y)

        if torso_height >= 10:
            nose_to_shoulders = shoulder_mid_y - nose_y
            vertical_ratio = nose_to_shoulders / torso_height

            if 0 < vertical_ratio < HEAD_LOWER_RATIO:
                indicators.append("Possible head lowered")

    return indicators


try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Video finished.")
            break

        frame_number += 1

        # Detection + tracking only. No production pipeline is invoked.
        result = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False,
        )[0]

        # Draw pose skeletons only; boxes are drawn below, colour-coded by status.
        annotated = result.plot(
            labels=False,
            boxes=False,
            kpt_radius=3,
            kpt_line=True,
        )
        boxes = result.boxes
        keypoints_data = (
            result.keypoints.data.cpu().numpy()
            if result.keypoints is not None
            else None
        )

        detections = len(boxes) if boxes is not None else 0
        flagged_count = 0

        if boxes is not None:
            for i, box in enumerate(boxes):
                class_id = int(box.cls[0].item())

                # COCO class 0 is person.
                if class_id != 0:
                    continue

                track_id = (
                    int(box.id[0].item())
                    if box.id is not None
                    else None
                )

                if keypoints_data is None or i >= len(keypoints_data):
                    indicators = []
                else:
                    indicators = analyze_pose(keypoints_data[i])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].cpu().tolist()
                )

                if indicators:
                    flagged_count += 1
                    color = (0, 0, 255)
                    status = " | ".join(indicators)
                else:
                    color = (0, 200, 0)
                    status = "No heuristic flag"

                # Label each person with its track ID and status.
                
                # Draw a compact tracking ID and person confidence.
                label_id = (
                    f"ID {track_id} | {float(box.conf[0].item()):.2f}"
                    if track_id is not None
                    else f"Person | {float(box.conf[0].item()):.2f}"
                )

                cv2.rectangle(
                    annotated, (x1, y1), (x2, y2), color, 2
                )

                cv2.putText(
                    annotated,
                    label_id,
                    (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA,
                )


                # Show indicator text above the bounding box when possible.
                
                # Make suspicious-activity indicators easier to read.
                if indicators:
                    for index, indicator in enumerate(indicators):
                        text = indicator.upper()
                        text_y = max(45, y1 - 30 - index * 26)

                        # Background makes text readable over a busy classroom.
                        (text_width, text_height), baseline = cv2.getTextSize(
                            text,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            2,
                        )

                        text_x = max(5, min(x1, annotated.shape[1] - text_width - 10))
                        text_y = max(text_height + 5, text_y)

                        cv2.rectangle(
                            annotated,
                            (text_x - 3, text_y - text_height - 4),
                            (text_x + text_width + 3, text_y + baseline),
                            (0, 0, 150),
                            -1,
                        )

                        cv2.putText(
                            annotated,
                            text,
                            (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

        cv2.putText(
            annotated,
            f"YOLO Pose + ByteTrack | Detections: {detections}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            annotated,
            f"People with heuristic flags: {flagged_count}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        # Fit preview to screen; saved screenshots remain full resolution.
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
            screenshot = ROOT / (
                f"suspicion_demo_frame_{frame_number:05d}.png"
            )
            cv2.imwrite(str(screenshot), annotated)
            print(f"Screenshot saved: {screenshot}")

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Detection, tracking and pose-indicator demo finished.")
