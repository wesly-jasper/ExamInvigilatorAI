from datetime import datetime

from app.ai.detector.models import Detection
from app.ai.tracker.models import Track, TrackState
from app.ai.tracker.motion import MotionState
from app.ai.tracker.kalman import KalmanMotionModel


class StudentTrack(Track):
    """
    Represents one tracked student.

    Age accounting: ``statistics.age`` is incremented exactly once per frame,
    in :meth:`predict` (called for every track every frame by TrackingManager).
    ``update`` / ``miss`` only touch hits/misses.
    """

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        min_hits: int = 3,
        lost_threshold: int = 5,
        tentative_max_misses: int = 3,
        tentative_lost_grace: int = 15,
    ):

        motion = MotionState(
            bbox=detection.bbox,
        )

        kalman = KalmanMotionModel()
        kalman.initialize(detection.bbox)

        motion.motion_model = kalman

        super().__init__(
            track_id=track_id,
            motion=motion,
            confidence=detection.confidence,
            state=TrackState.TENTATIVE,
        )

        # Configurable thresholds passed from TrackingManager
        self.min_hits = min_hits
        self.lost_threshold = lost_threshold
        self.tentative_max_misses = tentative_max_misses
        self.tentative_lost_grace = tentative_lost_grace
        self.last_detection = detection

    def _sync_velocity(self) -> None:
        """Copy the Kalman velocity estimate onto MotionState (pixels/frame)."""
        try:
            state = self.motion.motion_model.filter.x.flatten()
            self.motion.velocity_x = float(state[4])
            self.motion.velocity_y = float(state[5])
            self.motion.velocity_w = float(state[6])
            self.motion.velocity_h = float(state[7])
        except (AttributeError, IndexError, TypeError):
            pass

    def update(self, detection: Detection):

        self.motion.previous_bbox = self.motion.bbox
        self.motion.bbox = detection.bbox
        self.motion.motion_model.update(detection.bbox)
        self._sync_velocity()
        self.motion.last_update = datetime.now()

        self.confidence = detection.confidence
        self.last_detection = detection
        self.statistics.hits += 1
        self.statistics.total_visible_frames += 1
        self.statistics.misses = 0

        self.last_seen = datetime.now()

        # State transitions on successful match
        if self.state == TrackState.TENTATIVE and self.statistics.hits >= self.min_hits:
            self.state = TrackState.CONFIRMED
        elif self.state in (TrackState.LOST, TrackState.TENTATIVE_LOST):
            self.state = TrackState.CONFIRMED

    def predict(self):

        self.motion.predicted_bbox = self.motion.motion_model.predict()
        self._sync_velocity()
        self.statistics.age += 1

    def miss(self):

        self.statistics.misses += 1
        # Hold the box where the person was last seen: coasting on a (jittery) velocity
        # drifts it off a seated student, who then comes back under a new ID.
        try:
            self.motion.motion_model.filter.x[4:8] = 0.0
        except (AttributeError, TypeError):
            pass

        # CONFIRMED -> LOST after lost_threshold consecutive misses (distinct from max_misses)
        if self.state == TrackState.CONFIRMED and self.statistics.misses >= self.lost_threshold:
            self.state = TrackState.LOST
        # TENTATIVE -> REMOVED (pure noise, hits==0) or TENTATIVE_LOST (>=1 hit gets a grace window)
        elif self.state == TrackState.TENTATIVE and self.statistics.misses >= self.tentative_max_misses:
            if self.statistics.hits == 0:
                self.state = TrackState.REMOVED
            else:
                self.state = TrackState.TENTATIVE_LOST
        elif self.state == TrackState.TENTATIVE_LOST and self.statistics.misses >= self.tentative_max_misses + self.tentative_lost_grace:
            self.state = TrackState.REMOVED
