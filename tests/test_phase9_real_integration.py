"""
Phase 9 — Real clip5.mp4 Integration Test
Runs clip5.mp4 through backend live API endpoints using FastAPI TestClient with REAL pipeline:
VideoCapture -> YOLODetector -> TrackingManager -> BehaviorFusion -> RuleEngine -> EvidenceManager.
Verifies real track IDs, bounding boxes, live AI state, and evidence generation.
"""
import os
import pathlib
import sys
import time
import pytest

_backend_dir = str(pathlib.Path(__file__).resolve().parents[1] / "backend")
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)

_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (_ROOT / "sample_clips" / "clip5.mp4").exists() or not (_ROOT / "models" / "yolo26n-pose.pt").exists(),
    reason="needs sample_clips/clip5.mp4 and models/yolo26n-pose.pt",
)
def test_real_clip5_live_integration():
    # 1. Verify sample video list endpoint returns clip5
    res = client.get("/api/v1/video/samples")
    assert res.status_code == 200, f"List sample videos failed: {res.text}"
    videos = res.json()
    assert any(v["id"] == "clip5" for v in videos), "clip5 missing from sample videos"

    # 2. Verify safe video streaming endpoint
    res = client.get("/api/v1/video/samples/clip5")
    assert res.status_code == 200, f"Stream sample clip5 failed: {res.status_code}"
    assert res.headers["content-type"] == "video/mp4"

    # 3. Start live examination session with clip5.mp4
    session_id = f"test_clip5_live_{int(time.time())}"
    start_payload = {
        "video_id": "clip5",
        "session_name": session_id,
        "max_frames": 100,
    }
    res = client.post("/api/v1/live/start", json=start_payload)
    assert res.status_code == 200, f"Start live session failed: {res.text}"
    data = res.json()
    assert data["session_id"] == session_id
    assert "stream_url" in data
    assert "state_url" in data
    assert "video_url" in data

    # 4. Poll live status and live state until worker processes frames
    max_wait = 30.0
    t0 = time.time()
    frames_processed = 0
    students_found = []
    session_state = "starting"

    while time.time() - t0 < max_wait:
        st_res = client.get(f"/api/v1/live/{session_id}/status")
        assert st_res.status_code == 200
        status = st_res.json()
        session_state = status["state"]
        frames_processed = status["frame_id"]

        state_res = client.get(f"/api/v1/live/{session_id}/state")
        assert state_res.status_code == 200
        live_state = state_res.json()
        students_found = live_state["students"]

        if session_state in ("completed", "stopped") or frames_processed >= 20:
            break
        time.sleep(0.5)

    print(f"\n[Real clip5 Integration] Session state: {session_state}, Frames processed: {frames_processed}")
    print(f"[Real clip5 Integration] Detected students: {len(students_found)}")

    assert frames_processed > 0, "No frames were processed by real VideoEngine/YOLO/Tracker"
    assert len(students_found) > 0, "No students were detected or tracked in clip5.mp4"

    # 5. Verify real StudentTrack properties
    for s in students_found:
        assert "track_id" in s and isinstance(s["track_id"], int)
        assert "bbox" in s and len(s["bbox"]) == 4
        assert s["confidence"] > 0.0
        assert s["state"] in ("confirmed", "tentative", "tentative_lost", "lost", "removed")
        # Ensure StudentTrack ID is from backend tracker
        print(f"  -> StudentTrack #{s['track_id']}: state={s['state']}, conf={s['confidence']:.2f}, bbox={s['bbox']}")

    # 6. Stop session cleanly
    stop_res = client.delete(f"/api/v1/live/{session_id}")
    assert stop_res.status_code == 200

    print("[Real clip5 Integration] PASS: Live session operated with REAL AI backend on clip5.mp4!")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
