"""
Head Pose 3D Estimation — MediaPipe Face Mesh + solvePnP

Ported from exam_invigiliator_2/ai/head_pose.py into root project architecture.

Provides true 3D head pose estimation (yaw, pitch, roll) using:
1. MediaPipe Face Mesh (468 landmarks + 10 iris with refine_landmarks) for face detection
2. cv2.solvePnP with 6 reference points for 3D pose estimation
3. Euler angle extraction from rotation matrix

This replaces the approximate YOLO-keypoint geometry approach
(backend/app/ai/tracker/head_pose.py) with accurate 3D angles.

The keypoint geometry module is kept as a fast fallback when
MediaPipe fails to detect a face (occlusion, extreme angles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

import logging

from app.config.settings import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class HeadPose3DResult:
    """Result from MediaPipe + solvePnP head pose estimation."""

    yaw: float = 0.0       # degrees, left-right (-90..90)
    pitch: float = 0.0     # degrees, up-down (-90..90)
    roll: float = 0.0      # degrees, tilt (-90..90)
    nose: Optional[Tuple[int, int]] = None  # nose point in original frame coords
    rotation_vector: Optional[np.ndarray] = None
    translation_vector: Optional[np.ndarray] = None
    direction: str = "UNKNOWN"  # CENTER, LEFT, RIGHT, DOWN, UNKNOWN
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# MediaPipe Landmark Indices for solvePnP (6 points)
# ---------------------------------------------------------------------------

LANDMARK_IDS = {
    "nose": 1,
    "chin": 199,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}


# ---------------------------------------------------------------------------
# Generic 3D Facial Model Points (millimetres), CAMERA convention
# ---------------------------------------------------------------------------
# Axes match OpenCV's camera frame: +x = image right, +y = image DOWN,
# +z = away from the camera. A face looking straight at the camera therefore
# has rotation R = I (yaw = pitch = roll = 0). The nose tip is the origin and
# is the point closest to the camera, so eyes/mouth/chin have z > 0.
# (The classic y-up/z-towards-viewer model used previously made a frontal
# face come out as a 180 deg rotation about x, i.e. pitch ~ +/-180.)
# x-ordering follows the image: landmark 33 (the subject's right eye outer
# corner) appears on the image-left, so it gets x < 0.

MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip            (landmark 1)
        (0.0, 63.6, 12.5),        # Chin                (landmark 199)
        (-43.3, -32.7, 26.0),     # Eye outer corner, image-left  (landmark 33)
        (43.3, -32.7, 26.0),      # Eye outer corner, image-right (landmark 263)
        (-28.9, 28.9, 24.1),      # Mouth corner, image-left      (landmark 61)
        (28.9, 28.9, 24.1),       # Mouth corner, image-right     (landmark 291)
    ],
    dtype=np.float64,
)


def euler_from_rotation_matrix(rotation_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Decompose R = Rz(roll) @ Ry(theta_y) @ Rx(theta_x) (camera frame, y down)
    and return (yaw, pitch, roll) in degrees with the project conventions:

      yaw   > 0 : nose turned towards IMAGE-RIGHT (same sign as the keypoint
                  yaw proxy, so yaw < -HEAD_YAW_THRESHOLD == "LEFT").
                  A positive rotation about +y swings the nose (-z) towards
                  image-left, hence yaw = -theta_y.
      pitch > 0 : looking DOWN (positive rotation about +x moves the nose
                  direction towards +y = image-down).
      roll      : in-plane tilt, positive = clockwise in the image.
    """
    r = rotation_matrix
    sy = float(np.hypot(r[0, 0], r[1, 0]))
    if sy > 1e-6:
        theta_x = np.arctan2(r[2, 1], r[2, 2])
        theta_y = np.arctan2(-r[2, 0], sy)
        theta_z = np.arctan2(r[1, 0], r[0, 0])
    else:
        theta_x = np.arctan2(-r[1, 2], r[1, 1])
        theta_y = np.arctan2(-r[2, 0], sy)
        theta_z = 0.0
    return (
        float(-np.degrees(theta_y)),
        float(np.degrees(theta_x)),
        float(np.degrees(theta_z)),
    )


# COCO-17 indices: nose, left eye, right eye, left ear, right ear
_HEAD_KPT_IDS = (0, 1, 2, 3, 4)
_HEAD_KPT_MIN_CONF = 0.3


def head_keypoints(keypoints: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """(N, 2) array of the visible nose/eye/ear points, or None."""
    if keypoints is None:
        return None
    kpts = np.asarray(keypoints, dtype=np.float64)
    if kpts.ndim != 2 or kpts.shape[0] < 5 or kpts.shape[1] < 2:
        return None
    head = kpts[list(_HEAD_KPT_IDS)]
    if head.shape[1] >= 3:
        head = head[head[:, 2] >= _HEAD_KPT_MIN_CONF]
    head = head[:, :2]
    head = head[np.all(np.isfinite(head), axis=1) & np.any(head > 0, axis=1)]
    return head if len(head) else None


class HeadPose3DEstimator:
    """
    MediaPipe Face Mesh + solvePnP based head pose estimator.

    Provides true 3D yaw/pitch/roll in degrees.
    Each detection's bounding box is cropped to a face ROI,
    MediaPipe extracts 478 landmarks, and solvePnP derives
    rotation angles from 6 reference points.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        padding: int = 20,
    ) -> None:
        """
        Initialize MediaPipe Face Mesh.

        Parameters
        ----------
        min_detection_confidence
            MediaPipe face detection confidence threshold.
        min_tracking_confidence
            MediaPipe face tracking confidence threshold.
        padding
            Pixels to pad around the person bbox for face ROI crop.
        """
        try:
            import mediapipe as mp
            self._mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = self._mp_face_mesh.FaceMesh(
                static_image_mode=True,  # each call is a different person's crop; tracking mode would carry landmarks across people
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._available = True
            logger.info("HeadPose3DEstimator: MediaPipe Face Mesh initialized")
        except Exception as e:  # ImportError, or legacy mp.solutions API missing
            logger.warning("HeadPose3DEstimator init failed: %s", e)
            self._face_mesh = None
            self._available = False
            logger.warning(
                "HeadPose3DEstimator: mediapipe not installed, "
                "3D head pose will be unavailable"
            )

        self._padding = padding

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._available

    def estimate(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        keypoints: Optional[np.ndarray] = None,
    ) -> Optional[HeadPose3DResult]:
        """
        Estimate head pose for a single tracked person.

        Parameters
        ----------
        frame
            Full original frame (BGR).
        bbox
            Person bounding box as (x1, y1, x2, y2).
        keypoints
            Optional COCO-17 keypoints (x, y, conf) used to centre the head crop.

        Returns
        -------
        HeadPose3DResult or None if estimation fails.
        """
        if not self._available or self._face_mesh is None:
            return None

        # Crop the head region (not the whole person box)
        roi, offset = self._crop_face(frame, bbox, keypoints)
        if roi.size == 0:
            return None

        # MediaPipe requires RGB
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        roi_h, roi_w = roi.shape[:2]

        # 2D image points in full-frame coordinates
        image_points = self._extract_image_points(face_landmarks, roi_w, roi_h)
        image_points[:, 0] += offset[0]
        image_points[:, 1] += offset[1]

        frame_h, frame_w = frame.shape[:2]
        pose = self.pose_from_image_points(image_points, frame_w, frame_h)
        if pose is None:
            return None
        yaw, pitch, roll, rotation_vector, translation_vector = pose

        # Nose point in original frame coordinates
        nose = (int(image_points[0][0]), int(image_points[0][1]))

        # Derive direction from yaw
        direction = self._classify_direction(yaw, pitch)

        # Confidence based on how well landmarks were detected
        # MediaPipe doesn't expose a single confidence, so we use
        # a heuristic: inverse of angular extremity
        confidence = self._compute_confidence(yaw, pitch, roll)

        return HeadPose3DResult(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            nose=nose,
            rotation_vector=rotation_vector,
            translation_vector=translation_vector,
            direction=direction,
            confidence=confidence,
        )

    @classmethod
    def pose_from_image_points(
        cls,
        image_points: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> Optional[Tuple[float, float, float, np.ndarray, np.ndarray]]:
        """
        (yaw, pitch, roll, rvec, tvec) from the 6 PnP points given in FULL-FRAME
        pixel coordinates. The intrinsics are built from the full frame so the
        principal point is the real image centre; a crop-centred principal
        point made a face near the top of a person crop read as ~20 deg "down".
        """
        camera_matrix = cls._camera_matrix(frame_width, frame_height)
        success, rotation_vector, translation_vector = cls.solve_pose(
            image_points, camera_matrix, cls._dist_coeffs()
        )
        if not success:
            return None
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        yaw, pitch, roll = cls._rotation_matrix_to_euler(rotation_matrix)
        return yaw, pitch, roll, rotation_vector, translation_vector

    @staticmethod
    def solve_pose(
        image_points: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> Tuple[bool, np.ndarray, np.ndarray]:
        """
        solvePnP seeded with a frontal pose in front of the camera. The seed
        avoids the mirrored (face-behind-camera) solution the unseeded DLT
        initialisation can return for 6 points.
        """
        focal = float(camera_matrix[0, 0])
        rvec0 = np.zeros((3, 1), dtype=np.float64)
        # Rough distance: inter-eye model width (86.6mm) vs observed pixel width.
        eye_px = float(np.linalg.norm(image_points[3] - image_points[2])) or 1.0
        z0 = focal * 86.6 / eye_px
        cx, cy = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
        nose = image_points[0]
        tvec0 = np.array([[(nose[0] - cx) * z0 / focal], [(nose[1] - cy) * z0 / focal], [z0]], dtype=np.float64)
        return cv2.solvePnP(
            MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            rvec0,
            tvec0,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

    def estimate_for_tracks(
        self,
        frame: np.ndarray,
        tracks: list,
        match_result,
        detections: list,
    ) -> dict[int, HeadPose3DResult]:
        """
        Estimate head pose for all CONFIRMED tracks with matched detections.

        Parameters
        ----------
        frame
            Full original frame (BGR, from Frame.image).
        tracks
            List of StudentTrack objects.
        match_result
            Match result from Hungarian matching (has .matches).
        detections
            List of Detection objects.

        Returns
        -------
        Dict mapping track_id -> HeadPose3DResult for successful estimates.
        """
        if not self._available or frame is None:
            return {}

        from app.ai.tracker.models import TrackState

        results: dict[int, HeadPose3DResult] = {}

        # Build track_idx -> det_idx map
        match_map: dict[int, int] = {}
        try:
            for t_idx, d_idx in match_result.matches:
                match_map[int(t_idx)] = int(d_idx)
        except Exception:
            return results

        for t_idx, track in enumerate(tracks):
            if track.state != TrackState.CONFIRMED:
                continue

            d_idx = match_map.get(t_idx)
            if d_idx is None or d_idx < 0 or d_idx >= len(detections):
                continue

            det = detections[d_idx]
            bbox = (det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2)

            result = self.estimate(frame, bbox)
            if result is not None:
                results[track.track_id] = result

        return results

    def visualize(
        self,
        frame: np.ndarray,
        track_poses: dict[int, HeadPose3DResult],
        tracks: list,
    ) -> np.ndarray:
        """
        Draw 3D head pose axes and labels on the frame.

        Parameters
        ----------
        frame
            Frame to annotate.
        track_poses
            Dict mapping track_id -> HeadPose3DResult.
        tracks
            List of StudentTrack objects (for bbox positions).

        Returns
        -------
        Annotated frame.
        """
        from app.ai.tracker.models import TrackState

        for track in tracks:
            if track.state != TrackState.CONFIRMED:
                continue

            pose = track_poses.get(track.track_id)
            if pose is None:
                continue

            bbox = track.motion.bbox
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2

            # Draw 3D axes from nose point
            if (
                pose.nose is not None
                and pose.rotation_vector is not None
                and pose.translation_vector is not None
            ):
                roi, offset = self._crop_face(frame, (x1, y1, x2, y2))
                if roi.size > 0:
                    roi_h, roi_w = roi.shape[:2]
                    camera_matrix = self._camera_matrix(roi_w, roi_h)
                    dist_coeffs = self._dist_coeffs()

                    axis = np.float32(
                        [[50, 0, 0], [0, 50, 0], [0, 0, 50]]
                    )
                    axis_points, _ = cv2.projectPoints(
                        axis,
                        pose.rotation_vector,
                        pose.translation_vector,
                        camera_matrix,
                        dist_coeffs,
                    )
                    axis_points = axis_points.reshape(-1, 2)
                    origin = np.array(pose.nose)

                    x_end = (
                        int(axis_points[0][0] + offset[0]),
                        int(axis_points[0][1] + offset[1]),
                    )
                    y_end = (
                        int(axis_points[1][0] + offset[0]),
                        int(axis_points[1][1] + offset[1]),
                    )
                    z_end = (
                        int(axis_points[2][0] + offset[0]),
                        int(axis_points[2][1] + offset[1]),
                    )

                    # Draw nose point
                    cv2.circle(frame, tuple(origin), 4, (0, 255, 255), -1)
                    # X axis (red)
                    cv2.line(frame, tuple(origin), x_end, (0, 0, 255), 2)
                    # Y axis (green)
                    cv2.line(frame, tuple(origin), y_end, (0, 255, 0), 2)
                    # Z axis (blue)
                    cv2.line(frame, tuple(origin), z_end, (255, 0, 0), 2)

            # Draw yaw/pitch/roll text
            cv2.putText(
                frame,
                f"Yaw: {pose.yaw:.1f}",
                (x1, max(25, y1 - 50)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Pitch: {pose.pitch:.1f}",
                (x1, max(40, y1 - 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Roll: {pose.roll:.1f}",
                (x1, max(55, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )

        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._face_mesh is not None:
            try:
                self._face_mesh.close()
            except Exception as e:
                logger.debug("FaceMesh close failed: %s", e)
            self._face_mesh = None
            self._available = False
            logger.info("HeadPose3DEstimator: MediaPipe resources released")

    def get_info(self) -> dict:
        return {
            "model_name": "mediapipe_face_mesh_solvepnp",
            "method": "MediaPipe Face Mesh 478 landmarks + cv2.solvePnP",
            "available": self._available,
            "landmarks": 478,
            "pnp_points": 6,
        }

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _crop_face(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        keypoints: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Crop a square head ROI with padding.

        Centred on the visible nose/eye/ear keypoints when there are at least
        two; otherwise the top square of the person box (seated students are
        upper-body boxes, so the head sits within the top bbox-width).

        Returns (roi_image, (offset_x, offset_y)).
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox)
        box_w = max(1, x2 - x1)
        pad = self._padding

        head = head_keypoints(keypoints)
        if head is not None and len(head) >= 2:
            cx, cy = head.mean(axis=0)
            spread = float(max(np.ptp(head[:, 0]), np.ptp(head[:, 1]), 1.0))
            side = max(2.5 * spread, 0.3 * box_w, 32.0)
            cy += 0.15 * side  # face landmarks sit below the eye/ear line
            cx1, cy1 = cx - side / 2, cy - side / 2
            cx2, cy2 = cx + side / 2, cy + side / 2
        else:
            cx1, cy1, cx2, cy2 = x1, y1, x2, y1 + min(box_w, max(1, y2 - y1))

        rx1 = max(0, int(cx1) - pad)
        ry1 = max(0, int(cy1) - pad)
        rx2 = min(w, int(cx2) + pad)
        ry2 = min(h, int(cy2) + pad)

        roi = frame[ry1:ry2, rx1:rx2]
        return roi, (rx1, ry1)

    @staticmethod
    def _camera_matrix(width: int, height: int) -> np.ndarray:
        """Approximate intrinsic camera matrix."""
        focal_length = width
        center = (width / 2, height / 2)
        return np.array(
            [
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _dist_coeffs() -> np.ndarray:
        """Assume zero lens distortion."""
        return np.zeros((4, 1), dtype=np.float64)

    @staticmethod
    def _extract_image_points(
        landmarks,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Convert MediaPipe landmarks to image coordinates for 6 PnP points."""
        image_points = []
        for idx in LANDMARK_IDS.values():
            lm = landmarks.landmark[idx]
            image_points.append((lm.x * width, lm.y * height))
        return np.asarray(image_points, dtype=np.float64)

    @staticmethod
    def _rotation_matrix_to_euler(
        rotation_matrix: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Returns (yaw, pitch, roll) in degrees; see euler_from_rotation_matrix."""
        return euler_from_rotation_matrix(rotation_matrix)

    @staticmethod
    def _classify_direction(yaw: float, pitch: float) -> str:
        """
        Classify head direction from yaw/pitch angles.

        Uses HEAD_YAW_THRESHOLD for LEFT/RIGHT and HEAD_PITCH_DOWN_THRESHOLD
        for DOWN. A sideways turn wins over looking down, so a student writing
        (head down) who turns towards a neighbour is still LEFT/RIGHT.
        """
        yaw_threshold = float(settings.HEAD_YAW_THRESHOLD)
        pitch_down = float(settings.HEAD_PITCH_DOWN_THRESHOLD)

        if yaw < -yaw_threshold:
            return "LEFT"
        if yaw > yaw_threshold:
            return "RIGHT"
        # pitch > 0 = down, see euler_from_rotation_matrix
        if pitch > pitch_down:
            return "DOWN"
        return "CENTER"

    @staticmethod
    def _compute_confidence(yaw: float, pitch: float, roll: float) -> float:
        """
        Heuristic confidence based on angle magnitude.

        Extreme angles (>60°) get lower confidence since
        solvePnP degrades at profile views.
        """
        max_angle = max(abs(yaw), abs(pitch), abs(roll))
        if max_angle > 80:
            return 0.3
        elif max_angle > 60:
            return 0.5
        elif max_angle > 40:
            return 0.7
        else:
            return 0.9
