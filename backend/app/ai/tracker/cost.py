import numpy as np

from app.ai.detector.models import BoundingBox, Detection
from app.ai.tracker.models import Track


# Cost assigned to gated (impossible) track/detection pairs. Finite so that
# scipy's linear_sum_assignment stays well-defined, but far above any
# matcher.max_cost so the pair can never be accepted (even after appearance
# blending, which callers must skip for gated cells).
GATE_COST = 1e3


def boxes_to_array(boxes: list[BoundingBox]) -> np.ndarray:
    """Convert a list of BoundingBox to an (N, 4) float array [x1, y1, x2, y2]."""
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array([(b.x1, b.y1, b.x2, b.y2) for b in boxes], dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) xyxy arrays -> (N,M)."""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float32)


class CostCalculator:
    """
    Computes the association cost matrix between tracks and detections.

    cost = iou_weight * (1 - IoU) + distance_weight * min(1, d / (2 * diag))

    where d is the centre distance and diag the diagonal of the track's
    (predicted) box. Normalising by the box size makes the gate scale-aware:
    with the default weights and HungarianMatcher.max_cost=0.85 a
    non-overlapping pair is only matchable when d <= 1 diagonal.

    Hard gate: pairs with IoU == 0 AND d > gate_diag_factor * diag get
    GATE_COST so they can never be matched (not even after appearance
    blending).
    """

    def __init__(
        self,
        iou_weight: float = 0.7,
        distance_weight: float = 0.3,
        gate_diag_factor: float = 1.0,
    ):
        self.iou_weight = iou_weight
        self.distance_weight = distance_weight
        self.gate_diag_factor = gate_diag_factor

    @staticmethod
    def track_boxes(tracks: list[Track]) -> np.ndarray:
        """(N,4) array of each track's predicted box (falls back to last observed box)."""
        return boxes_to_array([
            t.motion.predicted_bbox if t.motion.predicted_bbox is not None else t.motion.bbox
            for t in tracks
        ])

    def build_cost_matrix(
        self,
        tracks: list[Track],
        detections: list[Detection],
    ) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        tb = self.track_boxes(tracks)
        db = boxes_to_array([d.bbox for d in detections])

        iou = iou_matrix(tb, db)

        tc = np.stack([(tb[:, 0] + tb[:, 2]) / 2, (tb[:, 1] + tb[:, 3]) / 2], axis=1)
        dc = np.stack([(db[:, 0] + db[:, 2]) / 2, (db[:, 1] + db[:, 3]) / 2], axis=1)
        dist = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=2)

        diag = np.hypot(tb[:, 2] - tb[:, 0], tb[:, 3] - tb[:, 1])
        diag = np.maximum(diag, 1.0)[:, None]

        distance_cost = np.minimum(1.0, dist / (2.0 * diag))
        cost = self.iou_weight * (1.0 - iou) + self.distance_weight * distance_cost

        gated = (iou <= 0.0) & (dist > self.gate_diag_factor * diag)
        cost[gated] = GATE_COST
        return cost.astype(np.float32)

    @staticmethod
    def center_distance(
        box1: BoundingBox,
        box2: BoundingBox,
    ) -> float:
        """Euclidean centre distance in pixels."""
        c1x = (box1.x1 + box1.x2) / 2
        c1y = (box1.y1 + box1.y2) / 2
        c2x = (box2.x1 + box2.x2) / 2
        c2y = (box2.y1 + box2.y2) / 2
        return float(np.hypot(c1x - c2x, c1y - c2y))

    @staticmethod
    def iou(
        box1: BoundingBox,
        box2: BoundingBox,
    ) -> float:

        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)

        inter = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = box1.width * box1.height
        area2 = box2.width * box2.height

        union = area1 + area2 - inter

        if union <= 0:
            return 0.0

        return inter / union
