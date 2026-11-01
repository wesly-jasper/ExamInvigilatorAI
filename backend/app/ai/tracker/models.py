from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from app.ai.tracker.motion import MotionState


class TrackState(Enum):
    """
    Current lifecycle state of a track.
    """

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    REMOVED = "removed"
    TENTATIVE_LOST = "tentative_lost"


@dataclass(slots=True)
class TrackStatistics:
    """
    Statistics maintained for every track.
    """

    age: int = 0

    hits: int = 0

    misses: int = 0

    total_visible_frames: int = 0


@dataclass(slots=True)
class Track:
    """
    Represents one tracked student.
    """

    track_id: int

    motion: MotionState

    confidence: float = 0.0

    state: TrackState = TrackState.TENTATIVE

    statistics: TrackStatistics = field(
        default_factory=TrackStatistics
    )

    created_at: datetime = field(
        default_factory=datetime.now
    )

    last_seen: datetime = field(
        default_factory=datetime.now
    )

    feature_history: list[Any] = field(
        default_factory=list
    )

    # Head pose history (newest last, capped by TrackingManager). Each entry is a dict:
    # {yaw, pitch, roll, direction, confidence, frame_id, timestamp, source, ...}
    # source is "keypoints" (YOLO keypoint geometry) or "mediapipe_3d" / "mediapipe_3d_cached".
    pose_history: list[dict[str, Any]] = field(default_factory=list)
    last_pose_update_age: int = 0
    # Media timestamp of the last MediaPipe head pose (fresh or cached) for this track.
    last_mediapipe_ts: float | None = None
    last_mediapipe_yaw: float | None = None

    # Most recent matched Detection (bbox + metadata["keypoints"]); set on every update.
    last_detection: Any = None

    # Body orientation estimation (weighted keypoint fusion)
    orientation_history: list[Any] = field(default_factory=list)

    metadata: dict[str, Any] = field(
        default_factory=dict
    )