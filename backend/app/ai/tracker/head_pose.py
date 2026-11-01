"""
Head direction from YOLO-pose keypoints (pure geometry, no extra model).

Scale-invariant nose-offset geometry on the 17 COCO keypoints produced by the
YOLO pose detector. Used every frame as the cheap head-direction signal; the
MediaPipe 3D estimator (app.ai.behavior.head_pose_3d) refines it periodically.

COCO indices: nose=0, left_eye=1, right_eye=2, left_ear=3, right_ear=4.
"left"/"right" in COCO names are the *person's* left/right.

Sign convention (camera faces the students):
  * The person's left side appears on the IMAGE-RIGHT, so for a frontal face
    left_eye.x > right_eye.x.
  * normalized = (nose.x - eye_mid.x) / inter_eye_distance, in image coordinates.
  * "LEFT"  = nose displaced towards IMAGE-LEFT  (normalized < -threshold)
    "RIGHT" = nose displaced towards IMAGE-RIGHT (normalized > +threshold)
    i.e. directions are expressed in image space, not the student's own frame.
"""
import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from app.config.settings import settings

logger = logging.getLogger(__name__)

HEAD_OFFSET_THRESHOLD = 0.20  # normalized nose offset (inter-eye/ear) to trigger LEFT/RIGHT
CONF_THRESHOLD = 0.30  # matches wrist containment
YAW_PROXY_SCALE = 60.0  # degrees per 1.0 normalized offset (for display only)

_HEAD_POINT_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")

Point = Optional[Tuple[float, float, float]]
KeypointsLike = Union[Dict[str, Tuple[float, float, float]], np.ndarray, List]


def _settings_offset_threshold() -> float:
    return float(getattr(settings, "HEAD_OFFSET_THRESHOLD", HEAD_OFFSET_THRESHOLD))


def _get_point(keypoints_dict: Dict[str, Tuple[float, float, float]], name: str) -> Point:
    v = keypoints_dict.get(name)
    if v is None:
        return None
    try:
        if len(v) >= 3:
            return (float(v[0]), float(v[1]), float(v[2]))
        if len(v) == 2:
            return (float(v[0]), float(v[1]), 1.0)
    except (TypeError, ValueError):
        return None
    return None


def _extract_from_dict(keypoints) -> Dict[str, Point]:
    """Extract the 5 head points from dict[str -> (x,y,c)]."""
    return {k: _get_point(keypoints, k) for k in _HEAD_POINT_NAMES}


def _extract_from_array(arr, confidences: Optional[np.ndarray] = None) -> Dict[str, Point]:
    """
    arr can be (17,3)/(5,3) with (x,y,conf), or (17,2)/(5,2) with optional
    separate confidences (N,). Missing confidences are assumed 1.0.
    """
    out: Dict[str, Point] = {k: None for k in _HEAD_POINT_NAMES}
    try:
        a = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return out
    if a.ndim != 2 or a.shape[1] < 2 or not (a.shape[0] == 5 or a.shape[0] >= 17):
        return out
    if confidences is not None:
        c = np.asarray(confidences, dtype=np.float64).flatten()
        if c.shape[0] != a.shape[0]:
            return out
    elif a.shape[1] >= 3:
        c = a[:, 2]
    else:
        c = np.ones(a.shape[0])
    for i, name in enumerate(_HEAD_POINT_NAMES):
        out[name] = (float(a[i, 0]), float(a[i, 1]), float(c[i]))
    return out


def _extract_points(keypoints: KeypointsLike, confidences: Optional[np.ndarray]) -> Optional[Dict[str, Point]]:
    if isinstance(keypoints, dict):
        return _extract_from_dict(keypoints)
    if isinstance(keypoints, (list, tuple, np.ndarray)):
        return _extract_from_array(keypoints, confidences)
    return None


PROFILE_OFFSET = 0.5  # normalized offset reported for a near-profile turn (beyond the threshold)
PROFILE_CONF_SCALE = 0.8


def _classify_profile(nose, left_eye, right_eye, left_ear, right_ear, offset_threshold, is_valid):
    """
    Near-profile fallback when no eye or ear PAIR is visible: the nose plus one
    side's eye and ear, with the other eye hidden. Nose towards IMAGE-LEFT exposes
    the person's left eye/ear (COCO 1/3), so that side visible = LEFT, and the nose
    must lie on the image-left of that eye (mirror for RIGHT).
    """
    left_side = is_valid(left_eye) and is_valid(left_ear) and not is_valid(right_eye)
    right_side = is_valid(right_eye) and is_valid(right_ear) and not is_valid(left_eye)
    if left_side and float(nose[0]) < float(left_eye[0]):
        direction, sign, eye, ear = "LEFT", -1.0, left_eye, left_ear
    elif right_side and float(nose[0]) > float(right_eye[0]):
        direction, sign, eye, ear = "RIGHT", 1.0, right_eye, right_ear
    else:
        return "UNKNOWN", 0.0, 0.0
    confidence = min(float(nose[2]), float(eye[2]), float(ear[2])) * PROFILE_CONF_SCALE
    return direction, float(min(0.95, confidence)), sign * (offset_threshold + PROFILE_OFFSET)


def _classify(
    keypoints: KeypointsLike,
    confidences: Optional[np.ndarray],
    offset_threshold: float,
    conf_threshold: float,
) -> Tuple[str, float, float, bool]:
    """Core classifier. Returns (direction, confidence, normalized_offset, profile_guess).

    profile_guess is True when no eye or ear pair was visible and the direction came
    from _classify_profile: its offset is a fixed value, not a measured head angle.
    """
    points = _extract_points(keypoints, confidences)
    if points is None:
        return "UNKNOWN", 0.0, 0.0, False

    def is_valid(pt):
        return pt is not None and pt[2] is not None and float(pt[2]) >= conf_threshold

    nose = points["nose"]
    left_eye, right_eye = points["left_eye"], points["right_eye"]
    left_ear, right_ear = points["left_ear"], points["right_ear"]

    if not is_valid(nose):
        return "UNKNOWN", 0.0, 0.0, False

    pairs = []
    if is_valid(left_eye) and is_valid(right_eye):
        pairs.append((left_eye, right_eye))
    if is_valid(left_ear) and is_valid(right_ear):
        pairs.append((left_ear, right_ear))

    inter_dist = mid_x = base_conf = None
    pair_scale = 1.0
    for a, b in pairs:  # eyes preferred, ears as fallback (incl. degenerate eye distance)
        d = math.hypot(a[0] - b[0], a[1] - b[1])
        if d >= 1e-6:
            inter_dist = d
            mid_x = (a[0] + b[0]) / 2.0
            base_conf = min(float(nose[2]), float(a[2]), float(b[2]))
            # Ears are ~2x further apart than eyes; rescale to the inter-eye scale.
            pair_scale = 2.0 if a is left_ear else 1.0
            break
    if inter_dist is None:
        return _classify_profile(nose, left_eye, right_eye, left_ear, right_ear, offset_threshold, is_valid) + (True,)

    ear_gap = 0.0
    if left_ear is not None and right_ear is not None:
        ear_gap = abs(float(left_ear[2]) - float(right_ear[2]))

    normalized = pair_scale * (float(nose[0]) - float(mid_x)) / float(inter_dist)
    if normalized < -offset_threshold:
        direction = "LEFT"
    elif normalized > offset_threshold:
        direction = "RIGHT"
    else:
        direction = "CENTER"

    abs_norm = abs(normalized)
    if direction == "CENTER":
        # 1.0 at zero offset, 0.70 at the threshold (floored at 0.60)
        strength = max(0.60, min(1.0, 1.0 - (abs_norm / offset_threshold) * 0.30))
        confidence = float(base_conf) * strength
        if ear_gap < 0.15:  # symmetric ear visibility reinforces CENTER
            confidence *= 1.05
    else:
        # margin 0 -> 0.65, margin 0.20 -> 1.0
        margin = abs_norm - offset_threshold
        strength = 0.65 + min(0.35, max(0.0, margin) * 1.75)
        confidence = float(base_conf) * strength
        # Ear-visibility asymmetry. Camera faces the student:
        #  - "LEFT" (nose towards image-left) = student turned to THEIR right; their
        #    left ear (COCO 3, on the image-right side) rotates towards the camera and
        #    their right ear (COCO 4) is hidden behind the head -> left_c > right_c.
        #  - "RIGHT" is the mirror case -> right_c > left_c.
        if ear_gap > 0.25 and left_ear is not None and right_ear is not None:
            left_c = float(left_ear[2])
            right_c = float(right_ear[2])
            if direction == "LEFT" and (left_c - right_c) > 0.20:
                confidence += 0.08
            elif direction == "RIGHT" and (right_c - left_c) > 0.20:
                confidence += 0.08
            else:
                # Asymmetry contradicts the nose offset -> slight penalty
                confidence = max(0.30, confidence - 0.05)
    confidence = float(max(0.0, min(0.95, confidence)))
    # Low confidence is returned as-is (RuleEngine filters by min_confidence);
    # UNKNOWN is reserved for missing keypoints.
    return direction, confidence, float(normalized), False


def classify_head_direction(
    keypoints: KeypointsLike,
    confidences: Optional[np.ndarray] = None,
    offset_threshold: Optional[float] = None,
    conf_threshold: float = CONF_THRESHOLD,
) -> Tuple[str, float]:
    """
    Pure YOLO-keypoint head direction classifier.

    Args:
        keypoints: dict {"nose": (x,y,c), ...}, (17,3)/(5,3) array, or (N,2) with `confidences`.
        confidences: optional (N,) when keypoints is (N,2).
        offset_threshold: normalized offset for LEFT/RIGHT; default settings.HEAD_OFFSET_THRESHOLD.
        conf_threshold: min keypoint confidence to be considered valid.

    Returns:
        (direction: CENTER|LEFT|RIGHT|UNKNOWN, confidence 0.0-0.95). See module
        docstring for the image-space sign convention.
    """
    if offset_threshold is None:
        offset_threshold = _settings_offset_threshold()
    direction, confidence, _, _ = _classify(keypoints, confidences, offset_threshold, conf_threshold)
    return direction, confidence


def estimate_yaw_proxy(normalized_offset: float) -> float:
    """Map normalized offset to a yaw proxy in degrees for display (not used by RuleEngine)."""
    return float(np.clip(normalized_offset * YAW_PROXY_SCALE, -60.0, 60.0))


class HeadPoseEstimator:
    """
    Lightweight YOLO-keypoint head direction estimator (no model loading).

    API:
      - classify_direction(yaw): yaw (degrees) -> direction (legacy helper)
      - classify_head_direction(keypoints, confidences): geometry classifier
      - estimate_from_keypoints(keypoints): (yaw_proxy, 0, 0, direction, confidence, detected)
      - estimate_detailed / estimate: image-based shims kept for old callers; always UNKNOWN
    """

    def __init__(self, device: str = "cpu", input_size: Tuple[int, int] = (128, 128)):
        self.device = device
        self.input_h, self.input_w = input_size
        self.model = None
        self.model_name = "yolo_keypoint_geometry"

    @staticmethod
    def classify_direction(yaw: Optional[float], threshold: float = 20.0) -> str:
        """Yaw (degrees, + = image-right) -> direction. settings.HEAD_YAW_THRESHOLD takes precedence."""
        if yaw is None:
            return "UNKNOWN"
        thresh = getattr(settings, "HEAD_YAW_THRESHOLD", threshold)
        if yaw < -thresh:
            return "LEFT"
        if yaw > thresh:
            return "RIGHT"
        return "CENTER"

    @staticmethod
    def classify_head_direction(
        keypoints: KeypointsLike,
        confidences: Optional[np.ndarray] = None,
        offset_threshold: Optional[float] = None,
        conf_threshold: float = CONF_THRESHOLD,
    ) -> Tuple[str, float]:
        """Wrapper for the module-level function."""
        return classify_head_direction(keypoints, confidences, offset_threshold, conf_threshold)

    def estimate_from_keypoints(
        self,
        keypoints: KeypointsLike,
        confidences: Optional[np.ndarray] = None,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> Tuple[float, float, float, str, float, bool]:
        """
        Estimate from YOLO keypoints (no image needed), single classification pass.

        Returns (yaw_proxy, pitch, roll, direction, confidence, detected);
        pitch/roll are always 0 (not observable from these keypoints).
        """
        yaw, direction, confidence, detected, _ = self.estimate_from_keypoints_with_source(keypoints, confidences)
        return (yaw, 0.0, 0.0, direction, confidence, detected)

    def estimate_from_keypoints_with_source(
        self,
        keypoints: KeypointsLike,
        confidences: Optional[np.ndarray] = None,
    ) -> Tuple[float, str, float, bool, bool]:
        """
        (yaw_proxy, direction, confidence, detected, profile_guess). profile_guess marks
        a near-profile fallback whose yaw is a fixed value: from a high camera it mostly
        fires on bowed heads and people seen from behind, so it is no head-angle measurement.
        """
        direction, confidence, normalized, profile = _classify(
            keypoints, confidences, _settings_offset_threshold(), CONF_THRESHOLD
        )
        if direction == "UNKNOWN" or confidence < CONF_THRESHOLD:
            return (0.0, "UNKNOWN", 0.0, False, False)
        return (estimate_yaw_proxy(normalized), direction, float(confidence), True, profile)

    def estimate_detailed(self, frame=None, person_bbox=None) -> Tuple[float, float, float, str, float, bool]:
        """Deprecated image-based shim; use estimate_from_keypoints. Always UNKNOWN."""
        return (0.0, 0.0, 0.0, "UNKNOWN", 0.0, False)

    def estimate(self, frame=None, person_bbox=None) -> Tuple[float, float, float]:
        """Deprecated image-based shim; always (0, 0, 0)."""
        yaw, pitch, roll, _, _, _ = self.estimate_detailed(frame, person_bbox)
        return (yaw, pitch, roll)

    def latency_ms(self, *args, **kwargs) -> float:
        return 0.02

    def get_info(self):
        return {
            "model_name": self.model_name,
            "method": "yolo_keypoint_geometry",
            "offset_threshold": _settings_offset_threshold(),
            "conf_threshold": CONF_THRESHOLD,
        }
