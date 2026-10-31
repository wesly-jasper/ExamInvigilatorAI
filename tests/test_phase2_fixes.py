"""
Regression tests for the Phase 2 demo-reliability fixes (docs/FIX_PLAN.md):
background JPEG encoding in the evidence buffer, CPU inference size, ReID device
selection, lazy body-pose model loading and graceful live-session shutdown.
"""
import threading
import time

import numpy as np

import app.config.settings as settings_module
from app.ai.video import rolling_buffer
from app.ai.video.frame import Frame
from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.config.settings import settings


def _frame(i, value=None):
    rng = np.random.default_rng(i)
    image = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8) if value is None else np.full((120, 160, 3), value, np.uint8)
    return Frame(image=image, frame_id=i, timestamp=i / 25.0, fps=25.0, source_id="test")


# ---------------------------------------------------------------------------
# 2.5 Evidence buffer encodes in the background
# ---------------------------------------------------------------------------

def test_buffered_frames_readable_immediately_and_encoded_later():
    buffer = RollingOriginalBuffer(retention_seconds=10, jpeg_quality=90)
    frames = [_frame(i, value=10 * i) for i in range(10)]
    for f in frames:
        buffer.add(f)
    # Readable right away (raw or JPEG), with the original content.
    stored = buffer.get_all()
    assert [s.frame_id for s in stored] == list(range(10))
    assert abs(int(stored[3].image.mean()) - 30) <= 2
    assert buffer.flush_encoding(5.0)
    assert all(s.encoded for s in buffer.get_all())
    assert abs(int(buffer.get_all()[3].image.mean()) - 30) <= 2


def test_buffer_copies_incoming_frame():
    buffer = RollingOriginalBuffer(retention_seconds=10)
    frame = _frame(0, value=50)
    buffer.add(frame)
    frame.image[:] = 200  # caller reuses its array
    assert abs(int(buffer.get_all()[0].image.mean()) - 50) <= 2


def test_encoder_backlog_encodes_synchronously(monkeypatch):
    monkeypatch.setattr(rolling_buffer, "MAX_PENDING_ENCODES", 0)
    buffer = RollingOriginalBuffer(retention_seconds=10)
    buffer.add(_frame(1))
    assert buffer.get_all()[0].encoded  # no queue room: encoded inside add()


def test_metadata_update_reaches_unencoded_frame():
    buffer = RollingOriginalBuffer(retention_seconds=10)
    buffer.add(_frame(7))
    assert buffer.update_frame_metadata(7, {"student_boxes": {"1": [0, 0, 5, 5]}})
    buffer.flush_encoding(5.0)
    assert buffer.get_all()[0].metadata["student_boxes"] == {"1": [0, 0, 5, 5]}


# ---------------------------------------------------------------------------
# 2.2 / 2.4 Device-dependent settings
# ---------------------------------------------------------------------------

def test_cpu_uses_smaller_inference_size(monkeypatch):
    monkeypatch.setattr(settings, "YOLO_IMAGE_SIZE", 1536)
    monkeypatch.setattr(settings, "YOLO_IMAGE_SIZE_CPU", 640)
    monkeypatch.setattr(settings_module, "resolve_device", lambda: "cpu")
    assert settings_module.resolve_image_size() == 640
    monkeypatch.setattr(settings_module, "resolve_device", lambda: "cuda")
    assert settings_module.resolve_image_size() == 1536


def test_reid_device_follows_setting(monkeypatch):
    monkeypatch.setattr(settings_module, "resolve_device", lambda: "cuda")
    monkeypatch.setattr(settings, "REID_DEVICE", "auto")
    assert settings_module.resolve_reid_device() == "cuda"
    monkeypatch.setattr(settings, "REID_DEVICE", "cpu")
    assert settings_module.resolve_reid_device() == "cpu"


def test_tracking_manager_uses_reid_setting(monkeypatch):
    from app.ai.tracker import manager as manager_module

    monkeypatch.setattr(manager_module, "resolve_reid_device", lambda: "cpu")
    assert manager_module.TrackingManager().reid_device == "cpu"
    assert manager_module.TrackingManager(reid_device="cuda").reid_device == "cuda"


# ---------------------------------------------------------------------------
# 2.9 BodyPoseAnalyzer does not load a second YOLO model up front
# ---------------------------------------------------------------------------

def test_body_pose_analyzer_loads_lazily(monkeypatch):
    from app.ai.behavior import body

    loads = []
    monkeypatch.setattr(body.BodyPoseAnalyzer, "_load_model", lambda self: loads.append(1))
    analyzer = body.BodyPoseAnalyzer(device="cpu")
    assert loads == [] and analyzer.model is None
    assert analyzer.analyze_frame(np.zeros((32, 32, 3), np.uint8)) == []
    analyzer.analyze_frame(np.zeros((32, 32, 3), np.uint8))
    assert loads == [1]  # attempted once, on first use


# ---------------------------------------------------------------------------
# 2.7 Graceful shutdown of live sessions
# ---------------------------------------------------------------------------

def test_shutdown_stops_and_joins_live_sessions(monkeypatch):
    from app.api.v1 import live

    sessions = {}
    monkeypatch.setattr(live, "live_sessions", sessions)
    finished = []

    def worker(sid):
        while sessions[sid]["running"]:
            time.sleep(0.01)
        finished.append(sid)

    for sid in ("a", "b"):
        sessions[sid] = {"running": True, "state": "running"}
        t = threading.Thread(target=worker, args=(sid,), daemon=True)
        sessions[sid]["thread"] = t
        t.start()
    sessions["done"] = {"running": False, "state": "completed", "thread": None}

    assert live.shutdown_live_sessions(timeout=5.0) == 2
    assert sorted(finished) == ["a", "b"]
    assert sessions["a"]["state"] == "stopping" and sessions["done"]["state"] == "completed"
