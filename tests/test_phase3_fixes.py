"""
Regression tests for the Phase 3 backend correctness fixes (docs/FIX_PLAN.md):
upload limit, session-ID collisions, worker setup failures, pruned sessions,
ffmpeg cleanup, partial previews, sample IDs, retention, middleware/handlers,
tracker robustness and video engine restarts.
"""
import asyncio
import os
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.ai.detector.models import BoundingBox
from app.ai.tracker.kalman import KalmanMotionModel
from app.ai.tracker.models import TrackState
from app.ai.video.engine import VideoEngine, _source_kind
from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.api.v1 import clips, live, video
from app.config.settings import settings
from app.core.handlers import register_exception_handlers
from app.core.validation import is_safe_id, to_safe_id
from app.main import app
from app.middleware.setup import setup_middlewares
from app.services import evidence_manager
from app.services.rule_engine import EventStatus, MalpracticeEvent, Severity
from app.services.runtime import FrameHub, SessionSlots, session_slots
from app.services.violation_service import ViolationService

client = TestClient(app)


@pytest.fixture
def sample_dir(tmp_path, monkeypatch):
    """Isolated sample/upload directories."""
    samples = tmp_path / "samples"
    uploads = tmp_path / "uploads"
    samples.mkdir()
    uploads.mkdir()
    monkeypatch.setattr(video, "SAMPLE_DIR", samples)
    monkeypatch.setattr(video, "UPLOAD_DIR", uploads)
    return samples


# ---------------------------------------------------------------------------
# 3.1 Upload limit
# ---------------------------------------------------------------------------

def test_oversized_upload_rejected_from_content_length(sample_dir, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)  # limit = multipart overhead only
    body = b"\0" * (2 * 1024 * 1024)
    response = client.post(
        "/api/v1/video/upload",
        files={"file": ("big.mp4", body, "video/mp4")},
    )
    assert response.status_code == 413
    assert "upload limit" in response.json()["detail"]
    assert not any(video.UPLOAD_DIR.iterdir())  # rejected before the route wrote anything


def test_health_reports_upload_limit():
    data = client.get("/api/v1/health").json()["data"]
    assert data["max_upload_mb"] == int(settings.MAX_UPLOAD_MB)


# ---------------------------------------------------------------------------
# 3.2 Session-ID collisions
# ---------------------------------------------------------------------------

def test_session_slots_are_not_reentrant(monkeypatch):
    monkeypatch.setattr(settings, "MAX_CONCURRENT_SESSIONS", 4)
    slots = SessionSlots()
    assert slots.try_acquire("a")
    assert not slots.try_acquire("a")
    assert slots.is_held("a")
    slots.release("a")
    assert not slots.is_held("a")


def test_clip_process_rejects_id_of_running_session(sample_dir):
    (sample_dir / "clipdup.mp4").write_bytes(b"not really a video")
    session_id = f"dup_{uuid.uuid4().hex[:6]}"
    assert session_slots.try_acquire(session_id)
    try:
        response = client.post("/api/v1/clips/process", json={"clip_name": "clipdup", "session_id": session_id})
        assert response.status_code == 409
        assert session_slots.is_held(session_id)  # the running session keeps its slot
    finally:
        session_slots.release(session_id)


def test_clip_process_rejects_id_of_live_session(sample_dir, monkeypatch):
    (sample_dir / "clipdup.mp4").write_bytes(b"not really a video")
    monkeypatch.setattr(live, "live_sessions", {"taken_live": {"state": "completed"}})
    response = client.post("/api/v1/clips/process", json={"clip_name": "clipdup", "session_id": "taken_live"})
    assert response.status_code == 409


# ---------------------------------------------------------------------------
# 3.3 Worker setup failure frees the slot
# ---------------------------------------------------------------------------

def test_live_worker_setup_failure_releases_slot(monkeypatch):
    session_id = f"setupfail_{uuid.uuid4().hex[:6]}"
    sessions = {session_id: {"hub": FrameHub(), "running": True, "completed": False, "state": "starting"}}
    monkeypatch.setattr(live, "live_sessions", sessions)

    def broken_buffer(*args, **kwargs):
        raise RuntimeError("no memory")

    monkeypatch.setattr(live, "RollingOriginalBuffer", broken_buffer)
    assert session_slots.try_acquire(session_id)
    live._live_worker(Path("missing.mp4"), session_id, None, "missing")
    assert not session_slots.is_held(session_id)
    sess = sessions[session_id]
    assert sess["state"] == "error" and sess["completed"] and not sess["running"]
    assert sess["finished_at"] is not None and sess["hub"].closed


# ---------------------------------------------------------------------------
# 3.4 Processed video after the session is pruned
# ---------------------------------------------------------------------------

def test_processed_video_served_from_disk_after_prune(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(live, "live_sessions", {})
    (tmp_path / "pruned_1.mp4").write_bytes(b"\0\0\0\x18ftypmp42")
    assert client.get("/api/v1/live/pruned_1/processed-video").status_code == 200
    assert client.get("/api/v1/live/never_existed/processed-video").status_code == 404


def test_status_prunes_finished_sessions(monkeypatch):
    sessions = {"old": {"completed": True, "finished_at": time.monotonic() - 10_000, "state": "completed"}}
    monkeypatch.setattr(live, "live_sessions", sessions)
    assert client.get("/api/v1/live/old/status").status_code == 404
    assert sessions == {}


# ---------------------------------------------------------------------------
# 3.5 ffmpeg is killed on failure
# ---------------------------------------------------------------------------

def test_ffmpeg_killed_on_timeout(tmp_path, monkeypatch):
    killed = []

    class FakeProc:
        def __init__(self, *args, **kwargs):
            self.stdin = SimpleNamespace(write=lambda data: None)
            self.returncode = None

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("ffmpeg", timeout)

        def poll(self):
            return self.returncode

        def kill(self):
            killed.append(True)
            self.returncode = -9

        def wait(self):
            return self.returncode

    def fake_opencv(path, frames_iter, fps, size):
        Path(path).write_bytes(b"x")
        return "mp4v", 0

    monkeypatch.setattr(evidence_manager, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(evidence_manager.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(evidence_manager, "_write_with_opencv", fake_opencv)
    output = tmp_path / "clip.mp4"
    codec, _ = evidence_manager.encode_evidence_video(output, lambda: iter([np.zeros((4, 4, 3), np.uint8)]), 25.0, (4, 4))
    assert killed == [True]
    assert codec == "mp4v" and output.is_file()
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]  # temp file cleaned up


# ---------------------------------------------------------------------------
# 3.6 Clip preview is not served while being written
# ---------------------------------------------------------------------------

def test_partial_preview_returns_425(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "_evidence_root", lambda: tmp_path)
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / clips.PARTIAL_PREVIEW_NAME).write_bytes(b"partial")
    assert client.get("/api/v1/clips/preview/s1").status_code == 425
    (tmp_path / "s1" / "preview_annotated.mp4").write_bytes(b"done")
    assert client.get("/api/v1/clips/preview/s1").status_code == 200
    assert client.get("/api/v1/clips/preview/s2").status_code == 404


# ---------------------------------------------------------------------------
# 3.7 Sample IDs
# ---------------------------------------------------------------------------

def test_sample_with_space_gets_startable_id(sample_dir):
    (sample_dir / "exam room 1.mp4").write_bytes(b"\0\0\0\x18ftypmp42")
    listed = client.get("/api/v1/video/samples").json()
    assert [s["id"] for s in listed] == ["exam_room_1"]
    assert listed[0]["name"] == "exam room 1.mp4"
    assert video.resolve_video_path("exam_room_1") == (sample_dir / "exam room 1.mp4").resolve()
    assert client.get("/api/v1/video/samples/exam_room_1").status_code == 200


def test_sample_thumbnail_is_a_jpeg(sample_dir):
    import cv2

    path = sample_dir / "hall.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for _ in range(15):
        writer.write(np.full((720, 1280, 3), 128, np.uint8))
    writer.release()
    response = client.get("/api/v1/video/samples/hall/thumbnail")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == 640
    assert client.get("/api/v1/video/samples/missing/thumbnail").status_code == 404


def test_undecided_review_is_not_an_error():
    response = client.get("/api/v1/violations/never-reviewed/review")
    assert response.status_code == 200
    assert response.json()["review_status"] is None
    assert client.get("/api/v1/violations/CON/review").status_code == 400


def test_windows_reserved_names_rejected():
    for name in ("CON", "nul", "Aux", "COM1", "lpt9"):
        assert not is_safe_id(name)
    assert is_safe_id("console") and is_safe_id("COM10")
    assert to_safe_id("nul") == "v_nul"
    assert to_safe_id("a.b c") == "a_b_c"
    assert client.get("/api/v1/video/samples/CON").status_code == 400


# ---------------------------------------------------------------------------
# 3.9 Retention
# ---------------------------------------------------------------------------

def _event():
    return MalpracticeEvent(
        event_id=str(uuid.uuid4()), rule_id="PEEPING", student_id=1, event_type="PEEPING",
        severity=Severity.HIGH, timestamp=100.0, frame_number=10, confidence=0.9,
        status=EventStatus.ENDED, event_start=99.0, event_end=100.0,
    )


def test_retention_prunes_violations_and_media(tmp_path):
    media = tmp_path / "processed"
    media.mkdir()
    service = ViolationService(
        base_evidence_dir=tmp_path / "evidence", database_path=tmp_path / "db.sqlite3", media_dirs=[media],
    )
    old_event, new_event = _event(), _event()
    service.upsert_event(old_event, session_id="s_old")
    service.upsert_event(new_event, session_id="s_new")
    now = time.time()
    with service._connect() as connection:
        connection.execute("UPDATE violations SET registered_at = ? WHERE event_id = ?", (now - 30 * 86400, old_event.event_id))
    old_video, new_video = media / "old.mp4", media / "new.mp4"
    old_video.write_bytes(b"x")
    new_video.write_bytes(b"x")
    os.utime(old_video, (now - 30 * 86400, now - 30 * 86400))

    result = service.cleanup_old_evidence(retention_days=14, now=now)

    assert result["violations"] == 1 and result["media_files"] == 1
    assert service.get_event(old_event.event_id) is None
    assert service.get_event(new_event.event_id) is not None
    assert not old_video.exists() and new_video.exists()
    reloaded = ViolationService(base_evidence_dir=tmp_path / "evidence", database_path=tmp_path / "db.sqlite3", media_dirs=[])
    assert reloaded.get_event(old_event.event_id) is None


def test_retention_never_touches_real_media_dirs_in_tests(tmp_path):
    service = ViolationService(base_evidence_dir=tmp_path / "e", database_path=tmp_path / "db.sqlite3")
    assert service.media_dirs == []


# ---------------------------------------------------------------------------
# 3.10 / 3.11 Middleware and error handling
# ---------------------------------------------------------------------------

def test_request_without_client_is_logged():
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": "/api/v1/health", "raw_path": b"/api/v1/health", "root_path": "",
        "query_string": b"", "headers": [], "client": None, "server": ("test", 80),
    }
    asyncio.run(app(scope, receive, send))
    assert messages[0]["status"] == 200


def test_unhandled_error_has_cors_headers_and_detail():
    test_app = FastAPI()
    register_exception_handlers(test_app)
    setup_middlewares(test_app)

    @test_app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    origin = settings.cors_origins[0]
    response = TestClient(test_app, raise_server_exceptions=False).get("/boom", headers={"Origin": origin})
    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == origin
    assert response.json()["detail"] == "Internal Server Error"


# ---------------------------------------------------------------------------
# 3.12 Tracker robustness
# ---------------------------------------------------------------------------

def test_kalman_prediction_keeps_positive_size():
    model = KalmanMotionModel()
    model.initialize(BoundingBox(x1=100, y1=100, x2=110, y2=110))
    model.filter.x[6, 0] = -50.0  # strongly shrinking width/height velocity
    model.filter.x[7, 0] = -50.0
    for _ in range(5):
        box = model.predict()
        assert box.x2 - box.x1 >= 0 and box.y2 - box.y1 >= 0
        assert model.filter.x[2, 0] >= 1.0 and model.filter.x[3, 0] >= 1.0


def test_reid_skips_unmatched_tracks_and_zero_vectors():
    from app.ai.tracker.manager import TrackingManager

    manager = TrackingManager(reid_device="cpu")
    calls = []

    def extract(image, bboxes):
        calls.extend(bboxes)
        return [np.zeros(8, np.float32) for _ in bboxes]

    manager._reid_extractor = SimpleNamespace(extract_embeddings=extract)

    def track(track_id, misses):
        return SimpleNamespace(
            track_id=track_id, state=TrackState.CONFIRMED, feature_history=[], motion=SimpleNamespace(bbox=track_id),
            statistics=SimpleNamespace(age=30, hits=10, misses=misses),
        )

    matched, unmatched = track(1, 0), track(2, 1)
    manager.tracks = [matched, unmatched]
    frame = SimpleNamespace(image=np.zeros((8, 8, 3), np.uint8))
    manager._update_reid_features({}, frame)
    assert calls == [1]  # the unmatched track was not cropped
    assert matched.feature_history == []  # zero vector discarded


# ---------------------------------------------------------------------------
# 3.13 Video engine
# ---------------------------------------------------------------------------

def test_source_kind():
    assert _source_kind(0) == "live"
    assert _source_kind("rtsp://cam/1") == "live"
    assert _source_kind("1") == "live"
    assert _source_kind(r"C:\clips\exam.mp4") == "file"
    assert _source_kind(None) is None


def test_engine_start_is_idempotent_and_reopens_buffer():
    import threading

    opened = []
    release = threading.Event()

    class Source:
        source = "exam.mp4"
        capture = None

        def open(self):
            opened.append(True)
            return True

        def read(self):
            release.wait(2)
            return False, None

        def release(self):
            pass

    buffer = RollingOriginalBuffer(retention_seconds=5)
    buffer.mark_complete()  # left closed by a previous run
    engine = VideoEngine(Source(), source_id="t", evidence_buffer=buffer)
    assert engine.start()
    assert engine.is_video_file  # decided from the path, not the frame count
    assert not buffer._closed
    assert engine.start()  # second call while running: no new thread or open
    assert len(opened) == 1
    release.set()
    engine.thread.join(timeout=2)
    assert not engine.running and buffer._closed  # end of file marks the buffer complete


def test_buffer_clear_and_reopen_accept_waiters_again():
    buffer = RollingOriginalBuffer(retention_seconds=5)
    buffer.mark_complete()
    assert buffer.wait_until(10.0, timeout=0.5) is False
    buffer.clear()
    started = time.monotonic()
    assert buffer.wait_until(10.0, timeout=0.2) is False
    assert time.monotonic() - started >= 0.15  # waited: no longer marked complete
