"""
Eyes/Iris perception - Phase 5 Foundation
Uses MediaPipe face landmarks if available to extract eye/iris geometry.
Does NOT claim gaze direction - that is separate (gaze.py).
"""
import logging
from typing import Optional, List

import numpy as np

from app.ai.behavior.schemas import EyesObservation
from app.ai.detector.models import BoundingBox
from app.ai.tracker.roi import ROI

logger = logging.getLogger(__name__)


class EyesAnalyzer:
    """
    Extracts eye/iris landmarks and eye openness (EAR) where reliable.
    Requires face landmarks from FaceAnalyzer/MediaPipe.

    MediaPipe Face Landmarker (478 = 468 mesh + 10 iris):
    - EAR points (image-left eye): 33, 160, 158, 133, 153, 144
    - EAR points (image-right eye): 362, 385, 387, 263, 373, 380
    - Iris: 468-477
    """

    # MediaPipe eye landmark indices (from documentation)
    LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    # EAR landmarks in p1..p6 order (corner, upper, upper, corner, lower, lower)
    LEFT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]
    # Iris indices when refine_landmarks=True: left iris 468-472, right iris 473-477
    LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
    RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]

    def __init__(self):
        self.model_name = "mediapipe_eyes (via Face Landmarker 468+10 iris)"
        # No separate model - uses face landmarks

    @staticmethod
    def _ear(points: List[tuple[float, float]]) -> Optional[float]:
        """
        Standard Eye Aspect Ratio on 6 points ordered p1..p6:
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        p1/p4 = eye corners, p2/p3 = upper lid, p6/p5 = lower lid (p2 above p6, p3 above p5).
        Returns EAR normalized to 0-1 (raw EAR clipped to [0, 0.5] then /0.5):
        open eyes ~0.5-0.7, closed < ~0.3.
        """
        if points is None or len(points) != 6:
            return None
        p1, p2, p3, p4, p5, p6 = (np.asarray(p, dtype=np.float64) for p in points)
        horiz = np.linalg.norm(p1 - p4)
        if horiz <= 1e-9:
            return None
        ear = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz)
        return float(np.clip(ear, 0.0, 0.5) / 0.5)

    def _eye_openness_from_face(self, landmarks, indices, aspect_w: float, aspect_h: float) -> Optional[float]:
        """EAR from full face landmarks; normalized coords are rescaled by the crop aspect ratio."""
        try:
            pts = [(landmarks[i][0] * aspect_w, landmarks[i][1] * aspect_h) for i in indices]
        except (IndexError, TypeError):
            return None
        return self._ear(pts)

    def analyze(
        self,
        image: np.ndarray,
        face_observation,
        roi: ROI,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> EyesObservation:
        """
        Analyze eyes from face landmarks.

        Args:
            image: full frame
            face_observation: FaceObservation from FaceAnalyzer (must have landmarks)
            roi: ROI for face
            frame_id, timestamp: for observation

        Returns:
            EyesObservation with explicit availability
        """
        obs = EyesObservation(frame_id=frame_id, timestamp=timestamp)

        if face_observation is None or not face_observation.landmarks_available:
            obs.available = False
            obs.confidence = None
            obs.quality = 0.0
            return obs

        if face_observation.landmarks is None or len(face_observation.landmarks) < 468:
            obs.available = False
            obs.quality = 0.1
            return obs

        try:
            landmarks = face_observation.landmarks

            # Extract left eye landmarks
            left_eye_pts = []
            for idx in self.LEFT_EYE_INDICES:
                if idx < len(landmarks):
                    left_eye_pts.append(landmarks[idx])

            # Extract right eye
            right_eye_pts = []
            for idx in self.RIGHT_EYE_INDICES:
                if idx < len(landmarks):
                    right_eye_pts.append(landmarks[idx])

            # Iris: check if we have 478 landmarks (468 + 10 iris)
            iris_available = len(landmarks) >= 478
            left_iris = []
            right_iris = []
            if iris_available:
                for idx in self.LEFT_IRIS_INDICES:
                    if idx < len(landmarks):
                        left_iris.append(landmarks[idx])
                for idx in self.RIGHT_IRIS_INDICES:
                    if idx < len(landmarks):
                        right_iris.append(landmarks[idx])

            # Only mark available if we have reasonable eye points
            if len(left_eye_pts) >= 6 and len(right_eye_pts) >= 6:
                obs.available = True
                obs.left_eye_landmarks = left_eye_pts
                obs.right_eye_landmarks = right_eye_pts
                obs.iris_landmarks = (left_iris + right_iris) if iris_available else None
                # Landmarks are normalized per-axis to the face crop; undo the aspect
                # ratio so EAR (a vertical/horizontal ratio) is not distorted.
                fb = getattr(face_observation, "bbox", None)
                aspect_w = float(fb.width) if fb is not None and fb.width > 0 else 1.0
                aspect_h = float(fb.height) if fb is not None and fb.height > 0 else 1.0
                obs.left_eye_openness = self._eye_openness_from_face(
                    landmarks, self.LEFT_EYE_EAR_INDICES, aspect_w, aspect_h
                )
                obs.right_eye_openness = self._eye_openness_from_face(
                    landmarks, self.RIGHT_EYE_EAR_INDICES, aspect_w, aspect_h
                )
                obs.eye_openness_available = obs.left_eye_openness is not None
                # Blink detection requires temporal history - not available in single frame
                obs.blink_detected = None
                obs.confidence = face_observation.confidence  # inherit if available, else None
                obs.quality = face_observation.quality  # geometric quality from face
            else:
                obs.available = False
                obs.quality = 0.2

            return obs

        except Exception as e:
            logger.warning("EyesAnalyzer failed for frame %s: %s", frame_id, e)
            obs.available = False
            obs.quality = 0.0
            return obs

    def get_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "available": True,  # Always available as analyzer, but per-frame available flag indicates result
        }
