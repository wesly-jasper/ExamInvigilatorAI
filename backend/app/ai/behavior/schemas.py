"""
Typed behavioral observation schemas - Phase 5 Foundation
Follows existing project pattern: dataclasses (like tracker/models.py), not arbitrary dicts.
Each sub-observation explicitly represents availability; unknown/unavailable is None, not fake.
Distinguishes model confidence vs geometric/quality score.
"""
from dataclasses import dataclass, field
from typing import Optional

from app.ai.detector.models import BoundingBox


@dataclass(slots=True)
class HeadPoseObservation:
    """Head pose per student - yaw/pitch/roll, NOT gaze."""

    available: bool = False
    yaw: Optional[float] = None  # -90 to 90, left-right
    pitch: Optional[float] = None  # -90 to 90, up-down
    roll: Optional[float] = None  # -90 to 90
    direction: Optional[str] = "UNKNOWN"  # CENTER, LEFT, RIGHT, UNKNOWN
    confidence: Optional[float] = None  # model confidence if available, else None
    quality: Optional[float] = None  # geometric quality
    frame_id: int = 0
    timestamp: float = 0.0
    # For debugging
    head_bbox: Optional[BoundingBox] = None


def check_wrist_containment(
    wrist_kpt: Optional[tuple[float, float, float]],
    person_bbox: Optional[BoundingBox],
    conf_threshold: float = 0.30,
) -> str:
    """
    Determine if wrist is INSIDE, OUTSIDE, or UNKNOWN relative to person bounding box.
    Returns UNKNOWN if wrist is missing or confidence is below threshold.
    """
    if wrist_kpt is None or person_bbox is None:
        return "UNKNOWN"
    x, y, conf = wrist_kpt
    if conf is None or conf < conf_threshold:
        return "UNKNOWN"
    if hasattr(person_bbox, "x1"):
        x1, y1, x2, y2 = float(person_bbox.x1), float(person_bbox.y1), float(person_bbox.x2), float(person_bbox.y2)
    elif isinstance(person_bbox, (list, tuple)) and len(person_bbox) == 4:
        x1, y1, x2, y2 = float(person_bbox[0]), float(person_bbox[1]), float(person_bbox[2]), float(person_bbox[3])
    else:
        return "UNKNOWN"
    if x1 <= x <= x2 and y1 <= y <= y2:
        return "INSIDE"
    return "OUTSIDE"


@dataclass(slots=True)
class BodyPoseObservation:
    """Body pose per student - 17 COCO or 33 BlazePose keypoints."""

    available: bool = False
    # Keypoints: dict name -> (x, y, confidence) in image coordinates
    keypoints: Optional[dict[str, tuple[float, float, float]]] = None
    # Specific joints for exam behavior (COCO 17)
    nose: Optional[tuple[float, float, float]] = None
    left_eye: Optional[tuple[float, float, float]] = None
    right_eye: Optional[tuple[float, float, float]] = None
    left_ear: Optional[tuple[float, float, float]] = None
    right_ear: Optional[tuple[float, float, float]] = None
    left_shoulder: Optional[tuple[float, float, float]] = None
    right_shoulder: Optional[tuple[float, float, float]] = None
    left_elbow: Optional[tuple[float, float, float]] = None
    right_elbow: Optional[tuple[float, float, float]] = None
    left_wrist: Optional[tuple[float, float, float]] = None
    right_wrist: Optional[tuple[float, float, float]] = None
    left_hip: Optional[tuple[float, float, float]] = None
    right_hip: Optional[tuple[float, float, float]] = None
    left_knee: Optional[tuple[float, float, float]] = None
    right_knee: Optional[tuple[float, float, float]] = None
    left_ankle: Optional[tuple[float, float, float]] = None
    right_ankle: Optional[tuple[float, float, float]] = None
    frame_id: int = 0
    timestamp: float = 0.0
    confidence: Optional[float] = None
    quality: Optional[float] = None


@dataclass(slots=True)
class MovementObservation:
    """Movement per student - derived from tracker, not new model."""

    available: bool = False
    head_movement: Optional[float] = None
    shoulder_movement: Optional[float] = None
    wrist_movement: Optional[float] = None
    body_movement: Optional[float] = None  # center displacement
    velocity_x: Optional[float] = None
    velocity_y: Optional[float] = None
    direction: Optional[float] = None  # atan2
    stationary_duration: Optional[float] = None
    repeated_movement: Optional[bool] = None
    frame_id: int = 0
    timestamp: float = 0.0


@dataclass(slots=True)
class BehaviorObservation:
    """Per-student aggregated observation - data aggregation only, NOT malpractice decision."""

    student_id: int  # track_id
    frame_id: int
    timestamp: float

    head_pose: HeadPoseObservation = field(default_factory=HeadPoseObservation)
    body_pose: BodyPoseObservation = field(default_factory=BodyPoseObservation)
    movement: MovementObservation = field(default_factory=MovementObservation)

    # Overall
    confidence: Optional[float] = None
    # Evidence that this observation is not a fabrication
    is_fabricated: bool = False
