"""Pipeline speed-ups must not change results: rules cache, parallel MediaPipe, detection prefetch, ReID graphs."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app.ai.detector.models import BoundingBox
from app.ai.tracker.manager import TrackingManager
from app.api.v1.live import _prefetched_detections, _read_batch
from app.services.rule_engine import RuleEngine


# ---------------------------------------------------------------------------
# Rules: the frame's student list is converted once, not once per student
# ---------------------------------------------------------------------------

def _state(sid, x, wrist):
    return {"student_id": sid, "bbox": (x, 100, x + 100, 300), "left_wrist": wrist, "right_wrist": None}


def test_student_list_converted_once_per_frame(monkeypatch):
    engine = RuleEngine(desk_map={})
    calls = []
    original = engine._student_dict
    monkeypatch.setattr(engine, "_student_dict", lambda s, *a, **k: calls.append(s) or original(s, *a, **k))
    students = [_state(i, i * 150, (i * 150 + 50, 250, 0.9)) for i in range(5)]
    for s in students:
        engine.evaluate(s, timestamp=1.0, frame_id=1, students=students, frame_width=1280, frame_height=720)
    assert len(calls) == 5 + 5  # one per evaluated student + one per list member

    # A new frame (new list) is converted again.
    nxt = [_state(i, i * 150, None) for i in range(5)]
    engine.evaluate(nxt[0], timestamp=1.1, frame_id=2, students=nxt, frame_width=1280, frame_height=720)
    assert len(calls) == 10 + 1 + 5


def test_cached_conversion_gives_same_item_exchange_events():
    def run(cache: bool):
        engine = RuleEngine(desk_map={})
        events = []
        for f in range(40):
            ts = f * 0.12
            # Students 0 and 1 hold their wrists together; 2 is alone.
            students = [
                _state(0, 0, (95, 250, 0.9)),
                _state(1, 100, (100, 252, 0.9)),
                _state(2, 400, (450, 250, 0.9)),
            ]
            for s in students:
                if not cache:
                    engine._students_cache = None
                events += [(e.student_id, e.rule_id, e.status.value)
                           for e in engine.evaluate(s, timestamp=ts, frame_id=f, students=students,
                                                    frame_width=1280, frame_height=720)]
        return events

    cached = run(True)
    assert cached == run(False)
    assert any(rule == "ITEM_EXCHANGE" for _, rule, _ in cached)


# ---------------------------------------------------------------------------
# MediaPipe: parallel workers return the same results, in order
# ---------------------------------------------------------------------------

class _FakeFaceMesh:
    def __init__(self):
        self.busy = threading.Lock()
        self.closed = False

    def estimate(self, image, bbox, keypoints):
        assert self.busy.acquire(blocking=False), "one Face Mesh used by two threads at once"
        try:
            time.sleep(0.01)
            return None if bbox[0] % 3 == 0 else SimpleNamespace(yaw=float(bbox[0]))
        finally:
            self.busy.release()

    def close(self):
        self.closed = True


def test_parallel_head_pose_matches_sequential():
    manager = TrackingManager(reid_device="cpu")
    extras = []
    manager._new_head_pose_3d_estimator = lambda: extras.append(_FakeFaceMesh()) or extras[-1]
    primary = _FakeFaceMesh()
    jobs = [(None, (i, 0, i + 10, 10), None) for i in range(12)]

    manager.mediapipe_workers = 1
    sequential = [r for r, _ in manager._estimate_heads_3d(primary, jobs)]
    manager.mediapipe_workers = 4
    parallel = [r for r, _ in manager._estimate_heads_3d(primary, jobs)]

    assert [getattr(r, "yaw", None) for r in parallel] == [getattr(r, "yaw", None) for r in sequential]
    assert len(extras) == 3
    manager._head_pose_3d_estimator = primary
    manager.close()
    assert all(e.closed for e in extras) and not primary.closed
    assert manager._mp_pool is None


# ---------------------------------------------------------------------------
# Detection prefetch: same frames, same detections, same order
# ---------------------------------------------------------------------------

class _FakeVideo:
    def __init__(self, n):
        self.frames = [SimpleNamespace(frame_id=i) for i in range(n)]

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def is_running(self):
        return bool(self.frames)


class _FakeDetector:
    def __init__(self):
        self.threads = set()

    def detect_batch(self, frames):
        self.threads.add(threading.current_thread().name)
        return [[f"det{f.frame_id}"] for f in frames]


def test_prefetched_detections_keep_order_and_results():
    video, detector = _FakeVideo(7), _FakeDetector()
    out = list(_prefetched_detections(lambda: _read_batch(video.read, video), detector))
    assert [(f.frame_id, d) for f, d, _ in out] == [(i, [f"det{i}"]) for i in range(7)]
    assert all(name.startswith("detect") for name in detector.threads)


def test_prefetched_detections_stop_early():
    video, detector = _FakeVideo(50), _FakeDetector()
    gen = _prefetched_detections(lambda: _read_batch(video.read, video), detector)
    first = [next(gen) for _ in range(3)]
    gen.close()  # must not hang
    assert [f.frame_id for f, _, _ in first] == [0, 1, 2]


# ---------------------------------------------------------------------------
# ReID: CUDA graphs give the same embeddings as the eager forward
# ---------------------------------------------------------------------------

def test_reid_cuda_graphs_match_eager():
    from app.ai.tracker.reid import LightweightReIDExtractor

    extractor = LightweightReIDExtractor(device="cuda")
    if not extractor._graphs:
        pytest.skip("OSNet weights / CUDA not available")
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for n in (1, 9, 33):  # different buckets, with padding
        boxes = [BoundingBox(x1=int(x), y1=100, x2=int(x) + 80, y2=400) for x in np.linspace(0, 1150, n)]
        graphed = extractor.extract_embeddings(frame, boxes)
        graphs, extractor._graphs = extractor._graphs, {}
        eager = extractor.extract_embeddings(frame, boxes)
        extractor._graphs = graphs
        assert min(float(a @ b) for a, b in zip(graphed, eager)) > 0.9999
