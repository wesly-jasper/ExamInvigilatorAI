"""
Multi-object tracking manager (Kalman + Hungarian) for students.

Per frame:
  1. predict all tracks (Kalman)
  2. motion cost matrix (IoU + scale-normalised centre distance, hard-gated)
  3. appearance blending for ambiguous detections only (ReID tie-breaker)
  4. Hungarian assignment
  5. update matched / mark missed tracks
  6. ReID refresh (CONFIRMED transition + periodic), head direction from YOLO
     keypoints (every frame), MediaPipe 3D head pose (every N frames per track),
     body orientation (keypoint fusion)
  7. orphan rescue, new-track creation with duplicate suppression,
     track-track dedup, removal of dead tracks

Verbose tracing is only produced for frames covered by DIAGNOSTIC_MODE
(app.core.diagnostic.is_diagnostic_frame).
"""
import logging
import queue
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np

from app.ai.detector.models import Detection
from app.ai.tracker.cost import GATE_COST, CostCalculator, boxes_to_array, iou_matrix
from app.ai.tracker.matcher import HungarianMatcher
from app.ai.tracker.models import TrackState
from app.ai.tracker.track import StudentTrack
from app.ai.video.frame import Frame
from app.config.settings import resolve_reid_device, settings
from app.core.diagnostic import diagnostic_log, is_diagnostic_frame

logger = logging.getLogger(__name__)

POSE_HISTORY_SIZE = 10
FEATURE_HISTORY_SIZE = 10
LATENCY_WINDOW = 100
APPEARANCE_NEUTRAL_COST = 0.5  # used for tracks without ReID features so a column stays on one scale

# Duplicate-suppression thresholds
NEW_TRACK_DUP_IOU = 0.40           # new detection vs a track with appearance history
NEW_TRACK_DUP_IOU_NO_HISTORY = 0.55  # new detection vs a track without history (conservative)
FIRST_FRAME_DUP_IOU = 0.55
TRACK_DEDUP_IOU = 0.85
TRACK_DEDUP_STRONG_IOU = 0.90
TRACK_DEDUP_APPEARANCE_MAX = 0.35

_STATE_STRENGTH = {"CONFIRMED": 3, "LOST": 2, "TENTATIVE_LOST": 1, "TENTATIVE": 0}


def _bbox_str(b) -> str:
    return f"{b.x1},{b.y1},{b.x2},{b.y2}"


def _diag(frame_id: int, title: str, **fields: Any) -> None:
    """Write one diagnostic block ("TITLE\\nkey: value..."). Callers gate on is_diagnostic_frame."""
    diagnostic_log(frame_id, "\n".join([title] + [f"{k}: {v}" for k, v in fields.items()]))


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return 1.0 - float(np.dot(a, b)) / denom


def _cosine_distance_matrix(det_embs: list[np.ndarray], track_embs: list[Optional[np.ndarray]]) -> np.ndarray:
    """
    _cosine_distance for every (detection, track) pair in one matrix product;
    NaN where the track has no embedding or a different embedding size.
    """
    out = np.full((len(det_embs), len(track_embs)), np.nan)
    if not det_embs:
        return out
    dim = det_embs[0].shape
    cols = [i for i, e in enumerate(track_embs) if e is not None and e.shape == dim]
    rows = [r for r, e in enumerate(det_embs) if e.shape == dim]
    if not cols or not rows:
        return out
    D = np.stack([det_embs[r] for r in rows])
    T = np.stack([track_embs[i] for i in cols])
    dots = (D @ T.T).astype(np.float64)
    denom = (np.linalg.norm(D, axis=1)[:, None] * np.linalg.norm(T, axis=1)[None, :]).astype(np.float64) + 1e-6
    out[np.ix_(rows, cols)] = 1.0 - dots / denom
    return out


def _frame_meta(frame: Optional[Frame]) -> tuple[int, float]:
    if frame is None:
        return 0, 0.0
    return int(getattr(frame, "frame_id", 0) or 0), float(getattr(frame, "timestamp", 0.0) or 0.0)


def _det_keypoints(detection: Optional[Detection]):
    if detection is None or not isinstance(detection.metadata, dict):
        return None
    return detection.metadata.get("keypoints")


class TrackingManager:
    """High-level multi-object tracker. ``update(detections, frame)`` returns the live tracks."""

    def __init__(
        self,
        max_misses: int = 150,
        min_hits: int = 3,
        lost_threshold: int = 5,
        tentative_max_misses: int = 3,
        rescue_iou_threshold: float = 0.35,
        tentative_lost_grace: int = 15,
        reid_enabled: bool = True,
        reid_refresh_interval: int = 30,
        reid_device: Optional[str] = None,
        reid_dim: int = 128,
        appearance_weight: float = 0.2,
        motion_weight: float = 0.8,
        ambiguity_band: float = 0.1,
        ambiguity_iou: float = 0.3,
    ):
        self.tracks: list[StudentTrack] = []
        self.next_track_id = 1
        self.cost_calculator = CostCalculator()
        self.matcher = HungarianMatcher()

        # Lifecycle:
        #   lost_threshold        CONFIRMED -> LOST after N consecutive misses
        #   max_misses            LOST -> REMOVED (150 analysed frames, ~15 s at stride 3: a student hidden
        #                         for a while comes back under the same ID)
        #   tentative_max_misses  TENTATIVE -> REMOVED (0 hits) / TENTATIVE_LOST (>=1 hit)
        #   tentative_lost_grace  extra frames before TENTATIVE_LOST -> REMOVED
        #   rescue_iou_threshold  unmatched det overlapping a matched track is a duplicate
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.lost_threshold = lost_threshold
        self.tentative_max_misses = tentative_max_misses
        self.rescue_iou_threshold = rescue_iou_threshold
        self.tentative_lost_grace = tentative_lost_grace
        # Appearance is a tie-breaker for ambiguous detections only
        self.appearance_weight = appearance_weight
        self.motion_weight = motion_weight
        self.ambiguity_band = ambiguity_band
        self.ambiguity_iou = ambiguity_iou

        # ReID (event-triggered)
        self.reid_enabled = reid_enabled
        self.reid_refresh_interval = reid_refresh_interval
        self.reid_device = reid_device if reid_device is not None else resolve_reid_device()
        self.reid_dim = reid_dim
        self._reid_extractor = None
        self._reid_extractor_info = None

        # Keypoint head direction (pure geometry, every frame)
        self.pose_enabled = True
        self._pose_estimator = None
        self._pose_estimator_info = None

        # MediaPipe 3D head pose (~3ms/face) every N frames per track, cached in between
        self.mediapipe_enabled = bool(getattr(settings, "MEDIAPIPE_HEAD_POSE_ENABLED", True))
        self.mediapipe_min_detection = float(getattr(settings, "MEDIAPIPE_MIN_DETECTION_CONFIDENCE", 0.5))
        self.mediapipe_min_tracking = float(getattr(settings, "MEDIAPIPE_MIN_TRACKING_CONFIDENCE", 0.5))
        self.mediapipe_padding = int(getattr(settings, "MEDIAPIPE_FACE_CROP_PADDING", 20))
        self.mediapipe_interval = max(1, int(getattr(settings, "MEDIAPIPE_HEAD_POSE_INTERVAL", 5)))
        # Cap face-mesh runs per frame (~10 ms each); the most overdue tracks go first.
        self.mediapipe_max_per_frame = max(1, int(getattr(settings, "MEDIAPIPE_MAX_FACES_PER_FRAME", 8)))
        self.mediapipe_workers = max(1, int(getattr(settings, "MEDIAPIPE_WORKERS", 8)))
        # Face Mesh is not thread-safe: each worker borrows its own instance from this queue.
        self._mp_instances: Optional[queue.SimpleQueue] = None
        self._mp_pool: Optional[ThreadPoolExecutor] = None
        # Body orientation (weighted keypoint fusion)
        self.orientation_enabled = bool(getattr(settings, "ORIENTATION_ENABLED", False))
        self.orientation_history_size = int(getattr(settings, "ORIENTATION_HISTORY_SIZE", 7))
        self.orientation_lr_threshold = float(getattr(settings, "ORIENTATION_LEFT_RIGHT_THRESHOLD", 0.28))
        self.orientation_down_threshold = float(getattr(settings, "ORIENTATION_DOWN_THRESHOLD", 0.22))
        self.orientation_body_weight = float(getattr(settings, "ORIENTATION_BODY_WEIGHT", 0.35))
        self.orientation_eye_weight = float(getattr(settings, "ORIENTATION_EYE_WEIGHT", 0.40))
        self.orientation_ear_weight = float(getattr(settings, "ORIENTATION_EAR_WEIGHT", 0.25))

        self._head_pose_3d_estimator = None
        self._head_pose_3d_info = None
        self._head_pose_3d_failed = False
        self._orientation_estimator = None
        self._orientation_info = None
        self._orientation_failed = False
        # track_id -> (frame_index of last MediaPipe run, pose dict or None if no face found)
        self._mp3d_cache: dict[int, tuple[int, Optional[dict]]] = {}
        self._frame_index = 0

        # Stats (per 100-frame window + totals)
        self.total_rescued = 0
        self.window_rescued = 0
        self.last_window_rescued = 0
        self._window_frames = 0
        self._rescued_ious_window: list[float] = []
        self._last_dedup_removed = 0
        self._dedup_removed_window = 0
        self.total_reid_extractions = 0
        self.window_reid_extractions = 0
        self.last_window_reid_extractions = 0
        self.total_pose_extractions = 0
        self.window_pose_extractions = 0
        self.last_window_pose_extractions = 0
        self.total_mediapipe_extractions = 0
        # MediaPipe runs (attempts) vs runs that found a face (extractions).
        self.total_mediapipe_attempts = 0
        self.window_mediapipe_attempts = 0
        self.window_mediapipe_extractions = 0
        self.last_window_mediapipe_extractions = 0
        self.total_orientation_extractions = 0
        self.window_orientation_extractions = 0
        self.last_window_orientation_extractions = 0
        self._reid_latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._pose_latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._mediapipe_latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._orientation_latencies_ms: deque[float] = deque(maxlen=LATENCY_WINDOW)
        # Diagnostic ID-switch detection
        self._prev_tracks_snapshot: dict = {}  # track_id -> (bbox, state, hits)

    # ------------------------------------------------------------------
    # Lazy sub-estimators
    # ------------------------------------------------------------------

    @property
    def reid_extractor(self):
        """Lazy-load the ReID extractor (histogram on CPU, OSNet on CUDA when weights exist)."""
        if not self.reid_enabled:
            return None
        if self._reid_extractor is None:
            from app.ai.tracker.reid import LightweightReIDExtractor

            self._reid_extractor = LightweightReIDExtractor(device=self.reid_device, dim=self.reid_dim)
            self._reid_extractor_info = self._reid_extractor.get_info()
        return self._reid_extractor

    @property
    def pose_estimator(self):
        """YOLO-keypoint head direction geometry (no model)."""
        if not self.pose_enabled:
            return None
        if self._pose_estimator is None:
            from app.ai.tracker.head_pose import HeadPoseEstimator

            self._pose_estimator = HeadPoseEstimator()
            self._pose_estimator_info = self._pose_estimator.get_info()
        return self._pose_estimator

    @property
    def head_pose_3d_estimator(self):
        """Lazy-load MediaPipe Face Mesh + solvePnP. A failed init is cached (not retried every frame)."""
        if not self.mediapipe_enabled or self._head_pose_3d_failed:
            return None
        if self._head_pose_3d_estimator is None:
            try:
                from app.ai.behavior.head_pose_3d import HeadPose3DEstimator

                est = HeadPose3DEstimator(
                    min_detection_confidence=self.mediapipe_min_detection,
                    min_tracking_confidence=self.mediapipe_min_tracking,
                    padding=self.mediapipe_padding,
                )
                self._head_pose_3d_info = est.get_info()
            except Exception as e:
                logger.warning("MediaPipe 3D head pose unavailable (%s); using keypoint geometry only", e)
                self._head_pose_3d_info = {"available": False, "error": str(e)}
                self._head_pose_3d_failed = True
                return None
            if not getattr(est, "available", False):
                self._head_pose_3d_failed = True
                return None
            self._head_pose_3d_estimator = est
        return self._head_pose_3d_estimator

    def warm_up(self) -> None:
        """
        Load ReID (and capture its CUDA graphs) and MediaPipe now instead of on the
        first frames, where they would stall the pipeline while detection already
        runs on another thread.
        """
        _ = self.reid_extractor
        estimator = self.head_pose_3d_estimator
        if estimator is not None and self.mediapipe_workers > 1:
            self._ensure_mp_pool(estimator)

    def close(self) -> None:
        """Stop the MediaPipe worker threads and release their Face Mesh instances."""
        if self._mp_pool is not None:
            self._mp_pool.shutdown(wait=True)
            self._mp_pool = None
        while self._mp_instances is not None and not self._mp_instances.empty():
            est = self._mp_instances.get()
            if est is not self._head_pose_3d_estimator:
                est.close()
        self._mp_instances = None

    def _new_head_pose_3d_estimator(self):
        from app.ai.behavior.head_pose_3d import HeadPose3DEstimator

        return HeadPose3DEstimator(
            min_detection_confidence=self.mediapipe_min_detection,
            min_tracking_confidence=self.mediapipe_min_tracking,
            padding=self.mediapipe_padding,
        )

    def _ensure_mp_pool(self, estimator) -> None:
        if self._mp_pool is not None:
            return
        self._mp_instances = queue.SimpleQueue()
        self._mp_instances.put(estimator)
        try:
            for _ in range(self.mediapipe_workers - 1):
                self._mp_instances.put(self._new_head_pose_3d_estimator())
        except Exception as e:
            logger.warning("Extra MediaPipe instances unavailable (%s); fewer workers", e)
        self._mp_pool = ThreadPoolExecutor(self.mediapipe_workers, thread_name_prefix="mediapipe")

    def _estimate_heads_3d(self, estimator, jobs: list[tuple]) -> list[tuple[Any, float]]:
        """
        (result or None, latency_ms) per (image, bbox, keypoints) job, in job order.
        Jobs run on up to `mediapipe_workers` threads, each with its own Face Mesh
        (MediaPipe releases the GIL); a failed job gives None.
        """
        def run(est, job):
            t0 = time.perf_counter()
            try:
                result = est.estimate(*job)
            except Exception as e:
                logger.warning("MediaPipe head pose failed: %s", e)
                result = None
            return result, (time.perf_counter() - t0) * 1000.0

        if self.mediapipe_workers <= 1 or len(jobs) <= 1:
            return [run(estimator, job) for job in jobs]
        self._ensure_mp_pool(estimator)

        def borrowed(job):
            est = self._mp_instances.get()
            try:
                return run(est, job)
            finally:
                self._mp_instances.put(est)

        return list(self._mp_pool.map(borrowed, jobs))

    @property
    def orientation_estimator(self):
        """Lazy-load the weighted-fusion body orientation estimator. A failed init is cached."""
        if not self.orientation_enabled or self._orientation_failed:
            return None
        if self._orientation_estimator is None:
            try:
                from app.ai.behavior.orientation import OrientationEstimator

                self._orientation_estimator = OrientationEstimator(
                    body_weight=self.orientation_body_weight,
                    eye_weight=self.orientation_eye_weight,
                    ear_weight=self.orientation_ear_weight,
                    left_right_threshold=self.orientation_lr_threshold,
                    down_threshold=self.orientation_down_threshold,
                    history_size=self.orientation_history_size,
                )
                self._orientation_info = self._orientation_estimator.get_info()
            except Exception as e:
                logger.warning("Orientation estimator unavailable: %s", e)
                self._orientation_info = {"available": False, "error": str(e)}
                self._orientation_failed = True
                return None
        return self._orientation_estimator

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def update(
        self,
        detections: list[Detection],
        frame: Optional[Frame] = None,
    ):
        """
        Run one tracking step.

        Args:
            detections: detections for this frame
            frame: optional Frame (needed for ReID crops and MediaPipe head pose)

        Returns:
            List of live tracks.
        """
        fid = frame.frame_id if frame is not None else -1
        diag = is_diagnostic_frame(fid)
        self._frame_index += 1

        if diag:
            h, w = frame.image.shape[:2] if frame is not None and frame.image is not None else (0, 0)
            _diag(fid, "FRAME", frame_id=fid, timestamp=frame.timestamp if frame else 0,
                  image_width=w, image_height=h, raw_detection_count=len(detections),
                  final_detection_count=len(detections), active_track_count=len(self.tracks))

        if len(self.tracks) == 0:
            self._create_tracks(detections)
            if diag:
                self._log_diagnostic_final_and_warnings(frame, detections, fid, is_first_frame=True)
            self._tick_window()
            return self.tracks

        self._predict_tracks()
        cost_matrix = self._build_cost_matrix(detections)

        if diag and cost_matrix.size > 0:
            lines = [f"MATCH_COST_MATRIX frame_id: {fid} shape: {cost_matrix.shape[0]}x{cost_matrix.shape[1]}"]
            for i in range(min(5, cost_matrix.shape[0])):
                row = ", ".join(f"{c:.3f}" for c in cost_matrix[i, :5])
                lines.append(f"  track {self.tracks[i].track_id} costs: [{row}]")
            diagnostic_log(fid, "\n".join(lines))

        # Appearance blending for ambiguous detections only (tie-breaker)
        if frame is not None and self.reid_enabled and self.reid_extractor is not None:
            ambiguous = self._find_ambiguous_detections(
                cost_matrix, detections, ambiguity_band=self.ambiguity_band, ambiguity_iou=self.ambiguity_iou
            )
            if ambiguous:
                if diag:
                    for j in ambiguous:
                        _diag(fid, "REID_AMBIGUOUS", frame_id=fid, detection_index=j,
                              bbox=_bbox_str(detections[j].bbox),
                              reason=f"cost band {self.ambiguity_band} or IoU {self.ambiguity_iou} contested")
                cost_matrix = self._blend_appearance_cost(cost_matrix, detections, frame, ambiguous)

        match_result = self._match(detections, cost_matrix)
        if diag:
            self._log_matches(fid, match_result, detections, cost_matrix)

        prev_states = {t.track_id: t.state for t in self.tracks}
        prev_misses = {t.track_id: t.statistics.misses for t in self.tracks}

        self._update_tracks(match_result, detections)
        self._mark_missed_tracks(match_result)
        if diag:
            self._log_state_transitions(fid, match_result, prev_states, prev_misses)

        if frame is not None and self.reid_enabled:
            self._update_reid_features(prev_states, frame)

        if self.pose_enabled:
            self._update_head_pose_from_keypoints(match_result, detections, frame)

        if self.mediapipe_enabled and frame is not None and frame.image is not None:
            try:
                self._update_head_pose_3d(match_result, detections, frame)
            except Exception as e:
                logger.warning("MediaPipe head pose update failed on frame %s: %s", fid, e)

        if self.orientation_enabled:
            try:
                self._update_orientation(match_result, detections, frame)
            except Exception as e:
                logger.warning("Orientation update failed on frame %s: %s", fid, e)

        match_result = self._rescue_orphans(match_result, detections)
        self._create_new_tracks(match_result, detections)

        self._last_dedup_removed = 0
        if len(self.tracks) >= 2:
            self._last_dedup_removed = self._deduplicate_tracks(fid)
            self._dedup_removed_window += self._last_dedup_removed

        self._remove_lost_tracks()

        if diag:
            self._log_track_stability(frame, detections, match_result, cost_matrix, fid)
            self._log_diagnostic_final_and_warnings(frame, detections, fid, is_first_frame=False)

        self._tick_window()
        return self.tracks

    def _tick_window(self) -> None:
        """Roll the per-100-frame statistics window."""
        self._window_frames += 1
        if self._window_frames < 100:
            return
        self.last_window_rescued, self.window_rescued = self.window_rescued, 0
        self.last_window_reid_extractions, self.window_reid_extractions = self.window_reid_extractions, 0
        self.last_window_pose_extractions, self.window_pose_extractions = self.window_pose_extractions, 0
        if self.window_mediapipe_attempts:
            logger.info(
                "MediaPipe head pose: face found in %d/%d runs (%.0f%%) over the last 100 frames",
                self.window_mediapipe_extractions, self.window_mediapipe_attempts,
                100.0 * self.window_mediapipe_extractions / self.window_mediapipe_attempts,
            )
        self.window_mediapipe_attempts = 0
        self.last_window_mediapipe_extractions, self.window_mediapipe_extractions = self.window_mediapipe_extractions, 0
        self.last_window_orientation_extractions, self.window_orientation_extractions = self.window_orientation_extractions, 0
        self._window_frames = 0

    # ------------------------------------------------------------------
    # Track creation / prediction / matching
    # ------------------------------------------------------------------

    def _new_track(self, detection: Detection, detection_index: int) -> StudentTrack:
        track = StudentTrack(
            self.next_track_id,
            detection,
            min_hits=self.min_hits,
            lost_threshold=self.lost_threshold,
            tentative_max_misses=self.tentative_max_misses,
            tentative_lost_grace=self.tentative_lost_grace,
        )
        self.next_track_id += 1
        self.tracks.append(track)
        fid = detection.frame_id
        if is_diagnostic_frame(fid):
            _diag(fid, "NEW_TRACK", frame_id=fid, track_id=track.track_id, detection_index=detection_index,
                  bbox=_bbox_str(detection.bbox), confidence=f"{detection.confidence:.3f}",
                  initial_state=track.state.name)
        return track

    def _create_tracks(self, detections: list[Detection]) -> None:
        """
        Create tracks when there are none (first frame). Intra-frame dedup only
        suppresses IoU > 0.55 duplicates (no appearance history yet); nearby distinct
        people (IoU 0.05-0.15) are kept.
        """
        accepted: list = []
        for idx, detection in enumerate(detections):
            dup = next(((k, iou) for k, eb in enumerate(accepted)
                        if (iou := self.cost_calculator.iou(eb, detection.bbox)) > FIRST_FRAME_DUP_IOU), None)
            if dup is not None:
                fid = detection.frame_id
                if is_diagnostic_frame(fid):
                    _diag(fid, "INITIAL_DEDUP_REMOVE", frame_id=fid,
                          candidate_detection=f"{idx} bbox {_bbox_str(detection.bbox)}",
                          kept_detection=f"{dup[0]} bbox {_bbox_str(accepted[dup[0]])}",
                          iou=f"{dup[1]:.3f}", reason=f"IoU > {FIRST_FRAME_DUP_IOU} vs accepted detection")
                continue
            track = self._new_track(detection, idx)
            accepted.append(track.motion.bbox)

    def _predict_tracks(self) -> None:
        for track in self.tracks:
            track.predict()

    def _build_cost_matrix(self, detections: list[Detection]):
        return self.cost_calculator.build_cost_matrix(self.tracks, detections)

    def _match(self, detections: list[Detection], cost_matrix):
        return self.matcher.match(self.tracks, detections, cost_matrix)

    def _update_tracks(self, match_result, detections: list[Detection]) -> None:
        for track_index, detection_index in match_result.matches:
            self.tracks[track_index].update(detections[detection_index])

    def _mark_missed_tracks(self, match_result) -> None:
        for track_index in match_result.unmatched_tracks:
            self.tracks[track_index].miss()

    @staticmethod
    def _match_map(match_result) -> dict[int, int]:
        """track index -> detection index for this frame's matches."""
        return {int(t): int(d) for t, d in match_result.matches}

    def _confirmed_matched(self, match_result, detections: list[Detection]):
        """Yield (track, detection) for CONFIRMED tracks matched this frame."""
        for t_idx, d_idx in self._match_map(match_result).items():
            if 0 <= d_idx < len(detections) and t_idx < len(self.tracks):
                track = self.tracks[t_idx]
                if track.state == TrackState.CONFIRMED:
                    yield track, detections[d_idx]

    @staticmethod
    def _append_pose(track: StudentTrack, pose: dict) -> None:
        """Append pose, or replace the entry already written for the same frame."""
        if track.pose_history and track.pose_history[-1].get("frame_id") == pose["frame_id"]:
            track.pose_history[-1] = pose
        else:
            track.pose_history.append(pose)
            if len(track.pose_history) > POSE_HISTORY_SIZE:
                del track.pose_history[0]

    # ------------------------------------------------------------------
    # Per-track signals
    # ------------------------------------------------------------------

    def _update_reid_features(self, prev_states: dict[int, TrackState], frame: Frame):
        """
        Event-triggered ReID: on transition to CONFIRMED and every reid_refresh_interval
        frames of track age while CONFIRMED. Appends embeddings to track.feature_history.
        """
        extractor = self.reid_extractor
        if extractor is None or frame is None or frame.image is None:
            return
        due = []
        for track in self.tracks:
            # Unmatched tracks only have a predicted box, which may not contain the person.
            if track.state != TrackState.CONFIRMED or track.statistics.misses > 0:
                continue
            prev = prev_states.get(track.track_id)
            is_transition = prev is not None and prev != TrackState.CONFIRMED
            is_periodic = track.statistics.age % self.reid_refresh_interval == 0 and track.statistics.hits > 0
            if is_transition or is_periodic:
                due.append(track)
        if not due:
            return
        t0 = time.perf_counter()
        try:
            embs = extractor.extract_embeddings(frame.image, [t.motion.bbox for t in due])
        except Exception as e:
            logger.warning("ReID extraction failed for %d tracks: %s", len(due), e)
            return
        self._reid_latencies_ms.append((time.perf_counter() - t0) * 1000 / len(due))
        for track, emb in zip(due, embs):
            if emb is None or not np.any(emb):
                continue  # empty/invalid crop: a zero vector would poison appearance matching
            track.feature_history.append(emb)
            if len(track.feature_history) > FEATURE_HISTORY_SIZE:
                del track.feature_history[0]
            self.total_reid_extractions += 1
            self.window_reid_extractions += 1

    def _update_head_pose_from_keypoints(self, match_result, detections: list[Detection], frame: Optional[Frame]):
        """
        Head direction (CENTER/LEFT/RIGHT) from the matched detection's YOLO keypoints,
        every frame for every matched CONFIRMED track (~0.02ms each).
        Appends {yaw (proxy), pitch=0, roll=0, direction, confidence, frame_id, timestamp,
        source="keypoints"} to track.pose_history.
        """
        estimator = self.pose_estimator
        if estimator is None or match_result is None or detections is None:
            return
        frame_id, ts = _frame_meta(frame)
        for track, detection in self._confirmed_matched(match_result, detections):
            kpts = _det_keypoints(detection)
            pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "direction": "UNKNOWN", "confidence": 0.0,
                    "frame_id": frame_id, "timestamp": ts, "source": "keypoints"}
            if kpts is not None:
                t0 = time.perf_counter()
                try:
                    yaw, direction, confidence, detected, profile = estimator.estimate_from_keypoints_with_source(kpts)
                except Exception as e:
                    logger.warning("Keypoint head pose failed for track %s: %s", track.track_id, e)
                    continue
                self._pose_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if detected:
                    pose.update(yaw=float(yaw), direction=direction, confidence=float(confidence), profile=profile)
                    track.last_pose_update_age = track.statistics.age
                    self.total_pose_extractions += 1
                    self.window_pose_extractions += 1
            self._append_pose(track, pose)

    def _update_head_pose_3d(self, match_result, detections: list[Detection], frame: Optional[Frame]):
        """
        MediaPipe Face Mesh + solvePnP (~3ms/face) for matched CONFIRMED tracks, run at most
        every `mediapipe_interval` frames per track. On in-between frames the last successful
        3D result is reused (source "mediapipe_3d_cached"). Overrides this frame's keypoint
        entry; if MediaPipe finds no face the keypoint entry is kept.
        """
        estimator = self.head_pose_3d_estimator
        if estimator is None or frame is None or frame.image is None or match_result is None:
            return
        frame_id, ts = _frame_meta(frame)
        candidates = []
        for track, det in self._confirmed_matched(match_result, detections):
            last_run, cached = self._mp3d_cache.get(track.track_id, (None, None))
            due = last_run is None or (self._frame_index - last_run) >= self.mediapipe_interval
            candidates.append((track, det, last_run, cached, due))
        due_runs = sorted((c for c in candidates if c[4]), key=lambda c: -1 if c[2] is None else c[2])
        selected = {id(c[0]) for c in due_runs[: self.mediapipe_max_per_frame]}
        to_run = [c for c in candidates if id(c[0]) in selected]
        outputs = self._estimate_heads_3d(estimator, [
            (frame.image, (int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)), _det_keypoints(det))
            for _, det, *_ in to_run
        ])
        results_by_track = {id(c[0]): out for c, out in zip(to_run, outputs)}
        for track, det, last_run, cached, due in candidates:
            if id(track) not in selected:
                if cached is not None:
                    pose = dict(cached, frame_id=frame_id, timestamp=ts, source="mediapipe_3d_cached")
                    self._append_pose(track, pose)
                    track.last_mediapipe_ts, track.last_mediapipe_yaw = ts, float(cached["yaw"])
                continue

            result, latency_ms = results_by_track[id(track)]
            self._mediapipe_latencies_ms.append(latency_ms)
            self.total_mediapipe_attempts += 1
            self.window_mediapipe_attempts += 1
            if result is None:
                self._mp3d_cache[track.track_id] = (self._frame_index, None)
                continue
            pose = {
                "yaw": float(result.yaw),
                "pitch": float(result.pitch),
                "roll": float(result.roll),
                "direction": result.direction,
                "confidence": float(result.confidence),
                "frame_id": frame_id,
                "timestamp": ts,
                "nose": result.nose,
                "rotation_vector": result.rotation_vector,
                "translation_vector": result.translation_vector,
                "source": "mediapipe_3d",
            }
            self._mp3d_cache[track.track_id] = (self._frame_index, pose)
            self._append_pose(track, pose)
            track.last_mediapipe_ts, track.last_mediapipe_yaw = ts, float(result.yaw)
            track.last_pose_update_age = track.statistics.age
            self.total_mediapipe_extractions += 1
            self.window_mediapipe_extractions += 1

    def _update_orientation(self, match_result, detections: list[Detection], frame: Optional[Frame]):
        """
        Body orientation (FORWARD/LEFT/RIGHT/DOWN) from YOLO keypoints with per-track
        majority-vote smoothing. Appends to track.orientation_history and mirrors the
        latest direction/confidence into track.metadata.
        """
        estimator = self.orientation_estimator
        if estimator is None or match_result is None or detections is None:
            return
        frame_id, ts = _frame_meta(frame)
        for track, det in self._confirmed_matched(match_result, detections):
            kpts = _det_keypoints(det)
            if kpts is None:
                kpts = _det_keypoints(track.last_detection)
            if kpts is None:
                continue
            t0 = time.perf_counter()
            try:
                result = estimator.estimate_with_smoothing(track.track_id, kpts)
            except Exception as e:
                logger.warning("Orientation failed for track %s: %s", track.track_id, e)
                continue
            self._orientation_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if result is None or result.direction == "UNKNOWN":
                # Do not keep reporting a direction from an older frame.
                track.metadata.pop("orientation", None)
                track.metadata.pop("orientation_confidence", None)
                continue
            track.orientation_history.append({
                "direction": result.direction,
                "confidence": float(result.confidence),
                "score": float(result.score),
                "body_score": float(result.body_score),
                "eye_score": float(result.eye_score),
                "ear_score": float(result.ear_score),
                "is_down": bool(result.is_down),
                "frame_id": frame_id,
                "timestamp": ts,
            })
            if len(track.orientation_history) > POSE_HISTORY_SIZE:
                del track.orientation_history[0]
            track.metadata["orientation"] = result.direction
            track.metadata["orientation_confidence"] = result.confidence
            self.total_orientation_extractions += 1
            self.window_orientation_extractions += 1

    # ------------------------------------------------------------------
    # Appearance tie-breaking
    # ------------------------------------------------------------------

    def _find_ambiguous_detections(
        self,
        cost_matrix,
        detections: list[Detection],
        ambiguity_band: float = 0.1,
        ambiguity_iou: float = 0.3,
    ) -> set[int]:
        """
        Detections worth an appearance comparison:
          - band trigger: second-best motion cost within `ambiguity_band` of the best, or
          - IoU trigger: >= 2 tracks overlap the detection with IoU > `ambiguity_iou`.
        Gated (impossible) pairs never count.
        """
        n_t, n_d = cost_matrix.shape if cost_matrix.size else (len(self.tracks), len(detections))
        if cost_matrix.size == 0 or n_t < 2 or n_d == 0:
            return set()
        valid = cost_matrix < GATE_COST
        sorted_costs = np.sort(np.where(valid, cost_matrix, np.inf), axis=0)
        with np.errstate(invalid="ignore"):  # inf - inf for fully gated columns; masked by isfinite
            band = np.isfinite(sorted_costs[1]) & ((sorted_costs[1] - sorted_costs[0]) < ambiguity_band)
        ious = iou_matrix(CostCalculator.track_boxes(self.tracks), boxes_to_array([d.bbox for d in detections]))
        crowded = (ious > ambiguity_iou).sum(axis=0) >= 2
        return {int(j) for j in np.flatnonzero(band | crowded)}

    def _blend_appearance_cost(self, cost_matrix, detections: list[Detection], frame: Frame, ambiguous: set[int]):
        """
        For each ambiguous detection j, blend every non-gated cell of column j:
            blended = motion_weight * motion + appearance_weight * appearance
        appearance = clip(1 - cosine(det_emb, track.feature_history[-1]), 0, 1), or
        APPEARANCE_NEUTRAL_COST (0.5) for tracks without features, so the whole column
        stays on one scale. All ambiguous detections are embedded in one batch.
        """
        extractor = self.reid_extractor
        if extractor is None or frame is None or frame.image is None or not ambiguous:
            return cost_matrix
        has_feat = np.array([bool(t.feature_history) for t in self.tracks])
        track_embs = [t.feature_history[-1] if t.feature_history else None for t in self.tracks]
        columns = sorted(ambiguous)
        try:
            det_embs = extractor.extract_embeddings(frame.image, [detections[j].bbox for j in columns])
        except Exception as e:
            logger.warning("ReID extraction failed for %d detections: %s", len(columns), e)
            return cost_matrix
        distances = _cosine_distance_matrix(det_embs, track_embs)
        for row, (j, det_emb) in enumerate(zip(columns, det_embs)):
            self.total_reid_extractions += 1
            self.window_reid_extractions += 1

            appearance = np.full(len(self.tracks), APPEARANCE_NEUTRAL_COST, dtype=np.float32)
            for i in np.flatnonzero(has_feat):
                if not np.isnan(distances[row, i]):
                    appearance[i] = min(1.0, max(0.0, distances[row, i]))
            col = cost_matrix[:, j]
            valid = col < GATE_COST
            blended = self.motion_weight * col + self.appearance_weight * appearance
            fid = detections[j].frame_id
            if is_diagnostic_frame(fid):
                for i in np.flatnonzero(valid):
                    _diag(fid, "REID", frame_id=fid, track_id=self.tracks[i].track_id,
                          candidate_detection=f"{j} bbox {_bbox_str(detections[j].bbox)}",
                          appearance_distance=f"{appearance[i]:.3f}" + ("" if has_feat[i] else " (neutral, no history)"),
                          blended_cost=f"{blended[i]:.3f} (motion {col[i]:.3f}*{self.motion_weight} + "
                                       f"appearance {appearance[i]:.3f}*{self.appearance_weight})")
            cost_matrix[valid, j] = blended[valid]
        return cost_matrix

    # ------------------------------------------------------------------
    # Duplicate handling
    # ------------------------------------------------------------------

    def _rescue_orphans(self, match_result, detections: list[Detection]):
        """
        Drop unmatched detections that overlap a *matched* track's post-update box with
        IoU > rescue_iou_threshold (duplicate YOLO boxes of an already tracked person),
        so they don't spawn ghost TENTATIVE tracks.
        """
        if not match_result.unmatched_detections or not match_result.matches:
            return match_result
        matched_tracks = [self.tracks[t_idx] for t_idx, _ in match_result.matches]
        unmatched = list(match_result.unmatched_detections)
        ious = iou_matrix(
            boxes_to_array([detections[d].bbox for d in unmatched]),
            boxes_to_array([t.motion.bbox for t in matched_tracks]),
        )
        best_k = ious.argmax(axis=1)
        best_iou = ious[np.arange(len(unmatched)), best_k]

        fid = detections[0].frame_id if detections else -1
        diag = is_diagnostic_frame(fid)
        remaining, rescued_ious = [], []
        for n, det_idx in enumerate(unmatched):
            rescued = best_iou[n] > self.rescue_iou_threshold
            if diag:
                _diag(fid, "RESCUE", frame_id=fid, track_id=matched_tracks[best_k[n]].track_id,
                      detection_index=det_idx, IoU=f"{best_iou[n]:.3f}",
                      rescue_threshold=self.rescue_iou_threshold,
                      decision="accepted (duplicate suppressed)" if rescued else "rejected")
            if rescued:
                rescued_ious.append(float(best_iou[n]))
            else:
                remaining.append(det_idx)

        if rescued_ious:
            self.total_rescued += len(rescued_ious)
            self.window_rescued += len(rescued_ious)
            self._rescued_ious_window.extend(rescued_ious)
            match_result.unmatched_detections = remaining
        return match_result

    def _create_new_tracks(self, match_result, detections: list[Detection]) -> None:
        """
        Create tracks for unmatched detections, suppressing duplicates of live tracks
        (REMOVED tracks are ignored):
          - vs a track with appearance history: IoU > 0.40 -> duplicate
          - vs a track without history:         IoU > 0.55 -> duplicate (conservative)
          - vs a track created earlier this frame: IoU > 0.40 -> duplicate
        Distinct nearby people typically have IoU 0.05-0.15 and are kept.
        """
        unmatched = list(match_result.unmatched_detections)
        if not unmatched:
            return
        live = [t for t in self.tracks if t.state != TrackState.REMOVED]
        thresholds = np.array(
            [NEW_TRACK_DUP_IOU if t.feature_history else NEW_TRACK_DUP_IOU_NO_HISTORY for t in live],
            dtype=np.float32,
        )
        ious = iou_matrix(
            boxes_to_array([detections[d].bbox for d in unmatched]),
            CostCalculator.track_boxes(live),
        )
        fid = detections[0].frame_id if detections else -1
        diag = is_diagnostic_frame(fid)
        created_boxes: list = []
        for n, det_idx in enumerate(unmatched):
            detection = detections[det_idx]
            hits = np.flatnonzero(ious[n] > thresholds) if len(live) else np.array([], dtype=int)
            dup_desc = None
            if hits.size:
                k = int(hits[np.argmax(ious[n, hits])])
                dup_desc = (f"track {live[k].track_id}", float(ious[n, k]))
            else:
                for cb in created_boxes:
                    iou = self.cost_calculator.iou(cb, detection.bbox)
                    if iou > NEW_TRACK_DUP_IOU:
                        dup_desc = ("track created this frame", iou)
                        break
            if dup_desc is not None:
                if diag:
                    _diag(fid, "DEDUP_REMOVE", frame_id=fid,
                          removed_track=f"new_det_{det_idx} (not created) bbox {_bbox_str(detection.bbox)}",
                          kept_track=dup_desc[0], iou=f"{dup_desc[1]:.3f}",
                          reason="detection already covered by an existing track")
                continue
            track = self._new_track(detection, det_idx)
            created_boxes.append(track.motion.bbox)

    def _deduplicate_tracks(self, frame_id_for_log: int) -> int:
        """
        Track-track dedup among live tracks (bbox IoU >= 0.85). Keeps the stronger track
        (CONFIRMED > LOST > TENTATIVE_LOST > TENTATIVE, then older id, more hits, more
        features) and marks the other REMOVED.
        For 0.85 <= IoU < 0.90 be conservative: skip if both have appearance and it
        differs (> 0.35), or (no shared appearance) both are CONFIRMED with similar hits
        and far-apart ids (likely two people briefly overlapping).
        Returns the number of tracks marked REMOVED.
        """
        live = [t for t in self.tracks if t.state != TrackState.REMOVED]
        if len(live) < 2:
            return 0
        boxes = boxes_to_array([t.motion.bbox for t in live])
        ious = iou_matrix(boxes, boxes)
        pairs = np.argwhere(np.triu(ious, k=1) >= TRACK_DEDUP_IOU)
        if pairs.size == 0:
            return 0

        def strength(t):
            return (_STATE_STRENGTH.get(t.state.name, 0), -t.track_id, t.statistics.hits, len(t.feature_history))

        diag = is_diagnostic_frame(frame_id_for_log)
        removed: set[int] = set()
        for i, j in pairs:
            t1, t2 = live[i], live[j]
            if t1.track_id in removed or t2.track_id in removed:
                continue
            iou = float(ious[i, j])
            app_dist = None
            if t1.feature_history and t2.feature_history and \
                    t1.feature_history[-1].shape == t2.feature_history[-1].shape:
                app_dist = _cosine_distance(t1.feature_history[-1], t2.feature_history[-1])
            if iou < TRACK_DEDUP_STRONG_IOU:
                if app_dist is not None:
                    if app_dist > TRACK_DEDUP_APPEARANCE_MAX:
                        continue
                elif (t1.state == TrackState.CONFIRMED and t2.state == TrackState.CONFIRMED
                      and abs(t1.statistics.hits - t2.statistics.hits) < 3
                      and abs(t1.track_id - t2.track_id) > 10):
                    continue
            keep, remove = (t1, t2) if strength(t1) >= strength(t2) else (t2, t1)
            removed.add(remove.track_id)
            remove.state = TrackState.REMOVED
            if diag:
                _diag(frame_id_for_log, "DEDUP_REMOVE", frame_id=frame_id_for_log,
                      removed_track=f"{remove.track_id} bbox {_bbox_str(remove.motion.bbox)} "
                                    f"state {remove.state.name} hits {remove.statistics.hits}",
                      kept_track=f"{keep.track_id} bbox {_bbox_str(keep.motion.bbox)} "
                                 f"state {keep.state.name} hits {keep.statistics.hits}",
                      iou=f"{iou:.3f}",
                      appearance_distance="N/A" if app_dist is None else f"{app_dist:.3f}",
                      reason=f"track-track duplicate IoU >= {TRACK_DEDUP_IOU}")
        return len(removed)

    def _remove_lost_tracks(self) -> None:
        """Mark expired LOST / TENTATIVE_LOST tracks REMOVED and drop all REMOVED tracks."""
        for track in self.tracks:
            if track.state == TrackState.LOST and track.statistics.misses >= self.max_misses:
                track.state = TrackState.REMOVED
            elif (track.state == TrackState.TENTATIVE_LOST
                  and track.statistics.misses >= self.tentative_max_misses + self.tentative_lost_grace):
                track.state = TrackState.REMOVED

        kept, dropped = [], []
        for track in self.tracks:
            if track.state != TrackState.REMOVED and track.statistics.misses < self.max_misses:
                kept.append(track)
            else:
                dropped.append(track.track_id)
        self.tracks = kept
        for tid in dropped:
            self._mp3d_cache.pop(tid, None)
            if self._orientation_estimator is not None:
                self._orientation_estimator.clear_track(tid)

    # ------------------------------------------------------------------
    # Diagnostics (only called for diagnostic frames)
    # ------------------------------------------------------------------

    def _log_matches(self, fid: int, match_result, detections: list[Detection], cost_matrix) -> None:
        for t_idx, d_idx in match_result.matches:
            track, det = self.tracks[t_idx], detections[d_idx]
            tb = track.motion.predicted_bbox or track.motion.bbox
            _diag(fid, "MATCH", frame_id=fid, detection_index=d_idx, detection_bbox=_bbox_str(det.bbox),
                  track_id=track.track_id, previous_track_bbox=_bbox_str(tb),
                  IoU=f"{self.cost_calculator.iou(tb, det.bbox):.3f}",
                  combined_cost=f"{cost_matrix[t_idx, d_idx]:.3f}", decision="accepted")
        for d_idx in match_result.unmatched_detections:
            det = detections[d_idx]
            best = float(cost_matrix[:, d_idx].min()) if cost_matrix.size and len(self.tracks) else None
            _diag(fid, "MATCH", frame_id=fid, detection_index=d_idx, detection_bbox=_bbox_str(det.bbox),
                  track_id=-1, best_cost="N/A" if best is None else f"{best:.3f}", decision="rejected",
                  reason=f"no track within max_cost {self.matcher.max_cost} (or gated / taken by better det)")
        for t_idx in match_result.unmatched_tracks:
            track = self.tracks[t_idx]
            tb = track.motion.predicted_bbox or track.motion.bbox
            _diag(fid, "MATCH", frame_id=fid, detection_index=-1, track_id=track.track_id,
                  previous_track_bbox=_bbox_str(tb), decision="rejected",
                  reason="track unmatched - no detection within max_cost")

    def _log_state_transitions(self, fid: int, match_result, prev_states, prev_misses) -> None:
        reasons = {t: f"matched detection {d}" for t, d in match_result.matches}
        reasons.update({t: "missed" for t in match_result.unmatched_tracks})
        for t_idx, why in reasons.items():
            track = self.tracks[t_idx]
            old = prev_states.get(track.track_id, track.state)
            if old != track.state:
                _diag(fid, "TRACK_STATE", frame_id=fid, track_id=track.track_id, old_state=old.name,
                      new_state=track.state.name,
                      reason=f"{why}, hits {track.statistics.hits}, misses "
                             f"{prev_misses.get(track.track_id, 0)}->{track.statistics.misses}")

    def _log_track_stability(self, frame, detections, match_result, cost_matrix, frame_id_for_log):
        """Per-track TRACK_FRAME lines and suspected ID switches (new track near a recent track)."""
        if not is_diagnostic_frame(frame_id_for_log):
            return
        try:
            matched = {}
            for t_idx, d_idx in match_result.matches:
                if t_idx < len(self.tracks):
                    matched[self.tracks[t_idx].track_id] = (d_idx, float(cost_matrix[t_idx, d_idx]))
            for track in self.tracks:
                m = matched.get(track.track_id)
                _diag(frame_id_for_log, "TRACK_FRAME", frame=frame_id_for_log, track_id=track.track_id,
                      state=track.state.name, bbox=_bbox_str(track.motion.bbox),
                      detection_id=m[0] if m else -1, match_cost=f"{m[1]:.3f}" if m else "N/A",
                      age=track.statistics.age, hits=track.statistics.hits, misses=track.statistics.misses)

            for new_t in (t for t in self.tracks if t.track_id not in self._prev_tracks_snapshot):
                for prev_id, (prev_bbox, prev_state, _) in self._prev_tracks_snapshot.items():
                    if prev_state.name not in ("LOST", "TENTATIVE_LOST", "CONFIRMED"):
                        continue
                    old = next((t for t in self.tracks if t.track_id == prev_id), None)
                    pb = (old.motion.predicted_bbox or old.motion.bbox) if old is not None else prev_bbox
                    iou = self.cost_calculator.iou(pb, new_t.motion.bbox)
                    dist = self.cost_calculator.center_distance(pb, new_t.motion.bbox)
                    if iou > 0.3 or dist < 50:
                        _diag(frame_id_for_log, "TRACK_ID_SWITCH_SUSPECTED", frame=frame_id_for_log,
                              lost_track=f"{prev_id} state {prev_state.name} bbox {_bbox_str(pb)}",
                              new_track=f"{new_t.track_id} bbox {_bbox_str(new_t.motion.bbox)}",
                              IoU=f"{iou:.3f}", center_displacement=f"{dist:.1f}")
            self._prev_tracks_snapshot = {t.track_id: (t.motion.bbox, t.state, t.statistics.hits) for t in self.tracks}
        except Exception as e:
            diagnostic_log(frame_id_for_log, f"TRACK_FRAME logging error: {e}")

    def _log_diagnostic_final_and_warnings(self, frame, detections, frame_id_for_log, is_first_frame=False):
        """FINAL_TRACKS, FRAME_SUMMARY and POSSIBLE_DUPLICATE_TRACKS warnings."""
        if not is_diagnostic_frame(frame_id_for_log):
            return
        try:
            for track in self.tracks:
                _diag(frame_id_for_log, "FINAL_TRACKS", frame_id=frame_id_for_log, track_id=track.track_id,
                      state=track.state.name, bbox=_bbox_str(track.motion.bbox),
                      confidence=f"{track.confidence:.3f}", age=track.statistics.age,
                      hits=track.statistics.hits, misses=track.statistics.misses)
            _diag(frame_id_for_log, "FRAME_SUMMARY", frame_id=frame_id_for_log, detections=len(detections),
                  active_tracks=len(self.tracks),
                  lost_tracks=sum(1 for t in self.tracks if t.state == TrackState.LOST),
                  rescued_tracks=self.window_rescued, dedup_removed=self._last_dedup_removed)
            boxes = boxes_to_array([t.motion.bbox for t in self.tracks])
            ious = iou_matrix(boxes, boxes)
            for i, j in np.argwhere(np.triu(ious, k=1) > 0.6):
                a, b = self.tracks[i], self.tracks[j]
                _diag(frame_id_for_log, "WARNING POSSIBLE_DUPLICATE_TRACKS", frame_id=frame_id_for_log,
                      track_a=f"{a.track_id} bbox {_bbox_str(a.motion.bbox)}",
                      track_b=f"{b.track_id} bbox {_bbox_str(b.motion.bbox)}", IoU=f"{ious[i, j]:.3f}")
        except Exception as e:
            diagnostic_log(frame_id_for_log, f"FINAL_TRACKS logging error: {e}")
