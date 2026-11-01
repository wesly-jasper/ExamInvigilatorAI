import logging
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from app.ai.detector.base import Detector
from app.ai.detector.metrics import DetectorMetrics
from app.ai.detector.models import BoundingBox, Detection
from app.ai.video.frame import Frame
from app.config.settings import resolve_device, resolve_half, resolve_image_size, settings
from app.core.diagnostic import diagnostic_log, is_diagnostic_frame

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parents[3]  # backend/app/ai/detector/yolo.py -> backend/
_PROJECT_ROOT = _BACKEND_DIR.parent


def resolve_model_path(configured: str) -> Path:
    """
    Resolve settings.YOLO_MODEL independent of the CWD.

    Order: absolute path as-is; <backend>/<path>; <project>/<path>;
    <project>/models/<name>; <backend>/models/<name>. Falls back to
    <project>/<path> (ultralytics will then try to download it by name).
    Always absolute so ultralytics doesn't resolve "yolo26n-pose" to a different hub model.
    """
    p = Path(configured)
    if p.is_absolute():
        return p
    candidates = [
        _BACKEND_DIR / p,
        _PROJECT_ROOT / p,
        _PROJECT_ROOT / "models" / p.name,
        _BACKEND_DIR / "models" / p.name,
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    logger.warning("YOLO model %s not found in %s", configured, [str(c) for c in candidates])
    return (_PROJECT_ROOT / p).resolve()


# Same-person duplicates: the NMS-free pose model sometimes returns a full-body box
# and a desk-cut upper-body box for one student. They share the head and shoulders;
# two real neighbours overlapping (front/back rows) do not.
SAME_PERSON_CONTAINMENT = 0.8   # intersection / smaller box area
SAME_PERSON_KPT_DIST = 0.15     # mean head+shoulder keypoint distance / smaller box width
_HEAD_SHOULDER_KPTS = slice(0, 7)  # COCO: nose, eyes, ears, shoulders
_KPT_MIN_CONF = 0.5


def suppress_same_person(detections: list[Detection]) -> list[Detection]:
    """Drop the weaker of two detections of one person, keeping the best keypoint of each joint."""
    if len(detections) < 2:
        return detections
    b = np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections], dtype=np.float32)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iw = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    containment = iw * ih / np.maximum(np.minimum(area[:, None], area[None, :]), 1.0)
    candidates = np.argwhere(np.triu(containment, k=1) >= SAME_PERSON_CONTAINMENT)
    if candidates.size == 0:
        return detections

    removed: set[int] = set()
    # Strongest pairs first, so a chain of duplicates collapses onto one box.
    order = sorted(candidates.tolist(),
                   key=lambda p: -max(detections[p[0]].confidence, detections[p[1]].confidence))
    for i, j in order:
        if i in removed or j in removed:
            continue
        ki, kj = detections[i].metadata.get("keypoints"), detections[j].metadata.get("keypoints")
        if ki is None or kj is None:
            continue
        hi, hj = np.asarray(ki)[_HEAD_SHOULDER_KPTS], np.asarray(kj)[_HEAD_SHOULDER_KPTS]
        shared = (hi[:, 2] > _KPT_MIN_CONF) & (hj[:, 2] > _KPT_MIN_CONF)
        if shared.sum() < 2:
            continue
        width = max(1.0, float(min(b[i, 2] - b[i, 0], b[j, 2] - b[j, 0])))
        dist = float(np.hypot(hi[shared, 0] - hj[shared, 0], hi[shared, 1] - hj[shared, 1]).mean()) / width
        if dist >= SAME_PERSON_KPT_DIST:
            continue
        keep, drop = (i, j) if detections[i].confidence >= detections[j].confidence else (j, i)
        kk = np.asarray(detections[keep].metadata["keypoints"])
        kd = np.asarray(detections[drop].metadata["keypoints"])
        detections[keep].metadata["keypoints"] = np.where((kd[:, 2] > kk[:, 2])[:, None], kd, kk)
        removed.add(drop)
    if not removed:
        return detections
    return [d for k, d in enumerate(detections) if k not in removed]


class YOLODetector(Detector):
    """
    Ultralytics YOLO person detector (default model: yolo26n-pose, 17 COCO keypoints).
    Each person Detection carries metadata["keypoints"] = (17, 3) [x, y, conf] when
    the model is a pose model.
    """

    PERSON_CLASS = 0

    def __init__(self):
        self.model = None
        self.metrics = DetectorMetrics()
        self.device = "cpu"
        self.half = False
        self.imgsz = settings.YOLO_IMAGE_SIZE

    def load_model(self) -> None:
        model_path = resolve_model_path(settings.YOLO_MODEL)
        self.device = resolve_device()
        self.half = resolve_half()
        self.imgsz = resolve_image_size()
        if self.imgsz != settings.YOLO_IMAGE_SIZE:
            logger.warning(
                "Running YOLO on CPU: inference size lowered from %s to %s (YOLO_IMAGE_SIZE_CPU)",
                settings.YOLO_IMAGE_SIZE, self.imgsz,
            )
        logger.info("Loading YOLO model %s on %s (half=%s, imgsz=%s)", model_path, self.device, self.half, self.imgsz)
        self.model = YOLO(str(model_path))
        self._warm_up()

    def _warm_up(self) -> None:
        """One dummy inference so the first live frame doesn't pay for CUDA/kernel setup."""
        try:
            t0 = time.perf_counter()
            self._predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8))
            logger.info("YOLO warm-up took %.0f ms", (time.perf_counter() - t0) * 1000.0)
        except Exception as exc:  # warm-up is an optimisation only
            logger.warning("YOLO warm-up failed: %s", exc)

    def _predict(self, source, **extra):
        return self.model.predict(
            source,
            imgsz=self.imgsz,
            conf=settings.YOLO_CONFIDENCE,
            iou=settings.YOLO_IOU,
            device=self.device,
            half=self.half,
            verbose=settings.YOLO_VERBOSE,
            **extra,
        )

    def _parse_result(self, result, frame: Frame) -> tuple[list[Detection], int]:
        """
        Convert one ultralytics Result to person Detections.
        Tensors are moved to numpy once per result (no per-box .item() GPU syncs).
        Returns (detections, raw_box_count).
        """
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return [], 0
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)

        kpts_all = None
        pose = getattr(result, "keypoints", None)
        if pose is not None and getattr(pose, "data", None) is not None and len(pose.data) > 0:
            kpts_all = pose.data.cpu().numpy()  # (N, 17, 3), aligned with boxes by index

        names = result.names
        detections: list[Detection] = []
        for i in np.flatnonzero(cls == self.PERSON_CLASS):
            x1, y1, x2, y2 = (int(v) for v in xyxy[i])
            metadata = {}
            if kpts_all is not None and i < len(kpts_all):
                metadata["keypoints"] = kpts_all[i]
            detections.append(Detection(
                frame_id=frame.frame_id,
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                confidence=float(conf[i]),
                class_id=self.PERSON_CLASS,
                class_name=names[self.PERSON_CLASS],
                metadata=metadata,
            ))
        return suppress_same_person(detections), len(xyxy)

    def _update_metrics(self, n_frames: int, elapsed_ms: float, last_detection_count: int) -> None:
        per_frame_ms = elapsed_ms / max(1, n_frames)
        fps = 1000.0 / per_frame_ms if per_frame_ms > 0 else 0.0
        prev_total = self.metrics.total_frames
        self.metrics.total_frames += n_frames
        total = self.metrics.total_frames
        self.metrics.detections = last_detection_count
        self.metrics.inference_time_ms = per_frame_ms
        self.metrics.processing_fps = fps
        self.metrics.average_inference_ms = (self.metrics.average_inference_ms * prev_total + elapsed_ms) / total
        self.metrics.average_fps = (self.metrics.average_fps * prev_total + fps * n_frames) / total

    def detect(self, frame: Frame) -> list[Detection]:
        if self.model is None:
            raise RuntimeError("YOLO model not loaded.")
        start = time.perf_counter()
        results = self._predict(frame.image)
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections: list[Detection] = []
        raw_count = 0
        for result in results:
            dets, raw = self._parse_result(result, frame)
            detections.extend(dets)
            raw_count += raw

        if is_diagnostic_frame(frame.frame_id):
            self._log_diagnostics(frame, detections, raw_count)
        self._update_metrics(1, elapsed_ms, len(detections))
        return detections

    def detect_batch(self, frames: list[Frame]) -> list[list[Detection]]:
        """Infer several frames together, returning detections in input order."""
        if not frames:
            return []
        if self.model is None:
            raise RuntimeError("YOLO model not loaded.")
        start = time.perf_counter()
        results = self._predict([frame.image for frame in frames], batch=len(frames))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        batches: list[list[Detection]] = []
        for frame_index, frame in enumerate(frames):
            if frame_index >= len(results):
                batches.append([])
                continue
            dets, raw = self._parse_result(results[frame_index], frame)
            if is_diagnostic_frame(frame.frame_id):
                self._log_diagnostics(frame, dets, raw)
            batches.append(dets)

        self._update_metrics(len(frames), elapsed_ms, len(batches[-1]) if batches else 0)
        return batches

    def _log_diagnostics(self, frame: Frame, detections: list[Detection], raw_count: int) -> None:
        """Verbose per-detection diagnostics (only when DIAGNOSTIC_MODE covers this frame)."""
        try:
            from app.ai.tracker.cost import boxes_to_array, iou_matrix

            fid = frame.frame_id
            h, w = frame.image.shape[:2]
            lines = [
                "FRAME",
                f"frame_id: {fid}",
                f"timestamp: {frame.timestamp}",
                f"image_width: {w}",
                f"image_height: {h}",
                f"raw_detection_count: {raw_count}",
                f"final_detection_count: {len(detections)}",
            ]
            if raw_count != len(detections):
                lines.append(f"filtered_by_class: {raw_count - len(detections)} (non-person)")
            diagnostic_log(fid, "\n".join(lines))
            for idx, det in enumerate(detections):
                bb = det.bbox
                diagnostic_log(fid, "\n".join([
                    "DETECTION",
                    f"frame_id: {fid}",
                    f"detection_index: {idx}",
                    f"bbox: {bb.x1},{bb.y1},{bb.x2},{bb.y2}",
                    f"width: {bb.width}",
                    f"height: {bb.height}",
                    f"confidence: {det.confidence:.3f}",
                    f"class: {det.class_id} ({det.class_name})",
                ]))
                # Possible merged person: unusually wide box
                if bb.width > 200 and bb.width > 1.4 * bb.height:
                    diagnostic_log(fid, f"WARNING POSSIBLE_MERGED_PERSON frame_id: {fid} detection_index: {idx} "
                                        f"bbox: {bb.x1},{bb.y1},{bb.x2},{bb.y2}")
            boxes = boxes_to_array([d.bbox for d in detections])
            ious = iou_matrix(boxes, boxes)
            for i, j in zip(*np.nonzero(np.triu(ious, k=1) > 0.7)):
                a, b = detections[i], detections[j]
                diagnostic_log(fid, f"WARNING POSSIBLE_DUPLICATE_DETECTION frame_id: {fid} detection_a: {i} "
                                    f"conf {a.confidence:.3f} detection_b: {j} conf {b.confidence:.3f} "
                                    f"IoU: {ious[i, j]:.3f}")
        except Exception as e:
            logger.debug("Detector diagnostic logging failed: %s", e)

    def get_metrics(self) -> DetectorMetrics:
        return self.metrics

    def unload_model(self) -> None:
        self.model = None
