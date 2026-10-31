"""
Face perception - Phase 5 Foundation
Uses existing MediaPipe Face Landmarker infrastructure where safe.
Returns structured FaceObservation, never fabricates model confidence.
"""
import logging
from pathlib import Path

import cv2
import numpy as np

from app.ai.behavior.schemas import FaceObservation
from app.ai.detector.models import BoundingBox
from app.ai.tracker.roi import ROI

logger = logging.getLogger(__name__)

_APP_DIR = Path(__file__).resolve().parents[2]      # backend/app
_BACKEND_DIR = _APP_DIR.parent                        # backend
_PROJECT_ROOT = _BACKEND_DIR.parent
_MODEL_NAME = "face_landmarker.task"
# First entry is also the download target (historical location of the model).
_MODEL_CANDIDATES = [
    _APP_DIR / "models" / _MODEL_NAME,
    _BACKEND_DIR / "models" / _MODEL_NAME,
    _PROJECT_ROOT / "models" / _MODEL_NAME,
]
_FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MAX_INPUT_SIDE = 256


class FaceAnalyzer:
    """
    Face detection/landmark observation per student.

    Uses MediaPipe Face Landmarker (478 = 468 mesh + 10 iris landmarks) if available.
    Distinguishes model confidence vs geometric quality.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = None
        self.model_name = "uninitialized"
        self._load_model()

    def _load_model(self):
        """Load the MediaPipe Face Landmarker task model (auto-downloaded if missing)."""
        try:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except Exception as e:
            logger.warning("FaceAnalyzer: mediapipe unavailable (%s); face analysis disabled", e)
            self.model = None
            self.model_name = f"unavailable: {e}"
            return

        model_path = next((p for p in _MODEL_CANDIDATES if p.exists()), None)
        if model_path is None:
            model_path = _MODEL_CANDIDATES[0]
            logger.warning(
                "FaceAnalyzer: %s not found; downloading Face Landmarker model from %s (runtime download)",
                model_path, _FACE_LANDMARKER_URL,
            )
            try:
                import urllib.request
                model_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(_FACE_LANDMARKER_URL, str(model_path))
                logger.info("FaceAnalyzer: downloaded Face Landmarker model to %s", model_path)
            except Exception as e:
                logger.error("FaceAnalyzer: model download failed (%s); face analysis disabled", e)
                self.model = None
                self.model_name = f"unavailable: download failed: {e}"
                return

        try:
            base_options = python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options, running_mode=vision.RunningMode.IMAGE, num_faces=1
            )
            self.model = vision.FaceLandmarker.create_from_options(options)
            self.model_name = "mediapipe_face_landmarker_478"
        except Exception as e:
            logger.error("FaceAnalyzer: failed to create Face Landmarker from %s (%s)", model_path, e)
            self.model = None
            self.model_name = f"unavailable: {e}"

    @staticmethod
    def _pad_to_square(crop: np.ndarray) -> tuple[np.ndarray, int, int, int]:
        """Pad crop (black) to a square so landmarks are not distorted. Returns (img, side, pad_x, pad_y)."""
        h, w = crop.shape[:2]
        side = max(h, w)
        pad_x = (side - w) // 2
        pad_y = (side - h) // 2
        square = cv2.copyMakeBorder(
            crop, pad_y, side - h - pad_y, pad_x, side - w - pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        return square, side, pad_x, pad_y

    def analyze(
        self,
        image: np.ndarray,
        roi: ROI,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> FaceObservation:
        """
        Analyze face in ROI.

        Args:
            image: full frame image (BGR)
            roi: ROI object from ROIManager (should be head ROI)
            frame_id, timestamp: for observation

        Returns:
            FaceObservation with explicit availability
        """
        obs = FaceObservation(frame_id=frame_id, timestamp=timestamp)

        if not roi.valid:
            obs.detected = False
            obs.quality = 0.0
            return obs

        # Use ROI bbox directly (already clipped)
        bbox = roi.bbox
        h, w = image.shape[:2]
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)

        # Validate crop size
        crop_w = x2 - x1
        crop_h = y2 - y1
        if crop_w < 20 or crop_h < 20:
            obs.detected = False
            obs.bbox = bbox
            obs.quality = 0.1  # geometric quality: too small
            return obs

        if self.model is None:
            # No model - cannot detect face, but ROI exists
            obs.detected = False
            obs.bbox = bbox
            obs.landmarks_available = False
            obs.confidence = None  # No model confidence
            obs.quality = 0.3  # heuristic: ROI valid but no detection
            return obs

        # Run MediaPipe
        try:
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                obs.detected = False
                obs.bbox = bbox
                return obs

            # Pad to square (preserves aspect ratio -> undistorted landmarks); downscale only if large.
            square, side, pad_x, pad_y = self._pad_to_square(crop)
            if side > _MAX_INPUT_SIDE:
                square = cv2.resize(square, (_MAX_INPUT_SIDE, _MAX_INPUT_SIDE), interpolation=cv2.INTER_AREA)
            crop_rgb = np.ascontiguousarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB))

            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
            result = self.model.detect(mp_image)

            if not result.face_landmarks or len(result.face_landmarks) == 0:
                obs.detected = False
                obs.bbox = bbox
                obs.landmarks_available = False
                obs.confidence = None
                obs.quality = 0.2  # no face found
                return obs

            # Face detected
            obs.detected = True
            obs.bbox = bbox
            obs.landmarks_available = True
            # Landmarks are normalized to the padded square; map back to crop-normalized (x, y).
            landmarks = result.face_landmarks[0]
            obs.landmarks = [
                ((lm.x * side - pad_x) / crop_w, (lm.y * side - pad_y) / crop_h) for lm in landmarks
            ]
            obs.landmark_count = len(landmarks)
            # MediaPipe Face Landmarker does NOT expose a single confidence for face
            # So we keep confidence as None and use quality as geometric
            obs.confidence = None
            # Geometric quality: based on face size and detection
            # Larger face = higher quality
            face_area = crop_w * crop_h
            # Normalize to 0-1 based on 40x40 min and 200x200 good
            quality = min(1.0, max(0.1, (face_area - 1600) / (40000 - 1600)))
            obs.quality = float(quality)
            # Face Landmarker returns 478 (468 mesh + 10 iris); 468 is also a full mesh.
            if obs.landmark_count not in (468, 478):
                obs.quality = min(obs.quality, 0.5)

            return obs

        except Exception as e:
            logger.warning("FaceAnalyzer: landmark detection failed for frame %s: %s", frame_id, e)
            obs.detected = False
            obs.bbox = bbox
            obs.quality = 0.0
            return obs

    def get_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "available": self.model is not None,
        }
