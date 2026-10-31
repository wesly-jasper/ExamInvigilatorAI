"""ReID embeddings are extracted in one batch per frame, not one model call per crop."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.detector.models import BoundingBox
from app.ai.tracker.manager import TrackingManager
from app.ai.tracker.reid import LightweightReIDExtractor
from app.ai.tracker.models import TrackState


def _frame():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)


def test_batch_matches_single_crop_histogram():
    extractor = LightweightReIDExtractor(device="cpu")
    frame = _frame()
    boxes = [BoundingBox(x1=10, y1=10, x2=60, y2=120), BoundingBox(x1=100, y1=40, x2=180, y2=200)]
    batch = extractor.extract_embeddings(frame, boxes)
    for box, emb in zip(boxes, batch):
        np.testing.assert_allclose(emb, extractor.extract_embedding(frame, box))


def test_empty_crop_gives_zero_vector_in_its_slot():
    extractor = LightweightReIDExtractor(device="cpu")
    boxes = [BoundingBox(x1=10, y1=10, x2=60, y2=120), BoundingBox(x1=400, y1=400, x2=500, y2=500)]
    good, empty = extractor.extract_embeddings(_frame(), boxes)
    assert np.any(good) and not np.any(empty)
    assert extractor.extract_embeddings(_frame(), []) == []


def test_osnet_batch_matches_single_crop():
    extractor = LightweightReIDExtractor(device="cuda")
    if extractor.model is None:
        pytest.skip("OSNet weights / CUDA not available")
    frame = _frame()
    boxes = [BoundingBox(x1=10, y1=10, x2=60, y2=120), BoundingBox(x1=100, y1=40, x2=180, y2=200)]
    batch = extractor.extract_embeddings(frame, boxes)
    for box, emb in zip(boxes, batch):
        # GPU kernels differ slightly by batch size; the embeddings must still agree.
        assert float(np.dot(emb, extractor.extract_embedding(frame, box))) > 0.999


def test_tracker_makes_one_extractor_call_per_step():
    manager = TrackingManager(reid_device="cpu")
    calls = []

    def extract(image, bboxes):
        calls.append(list(bboxes))
        return [np.ones(8, np.float32) for _ in bboxes]

    manager._reid_extractor = SimpleNamespace(extract_embeddings=extract)
    tracks = [
        SimpleNamespace(track_id=i, state=TrackState.CONFIRMED, feature_history=[], motion=SimpleNamespace(bbox=i),
                        statistics=SimpleNamespace(age=30, hits=10, misses=0))
        for i in range(5)
    ]
    manager.tracks = tracks
    frame = SimpleNamespace(image=np.zeros((8, 8, 3), np.uint8))
    manager._update_reid_features({}, frame)
    assert calls == [[0, 1, 2, 3, 4]]
    assert all(len(t.feature_history) == 1 for t in tracks)

    calls.clear()
    detections = [SimpleNamespace(bbox=f"d{j}", frame_id=1) for j in range(4)]
    cost = np.full((5, 4), 0.4, np.float32)
    manager._blend_appearance_cost(cost, detections, frame, {0, 2, 3})
    assert calls == [["d0", "d2", "d3"]]
