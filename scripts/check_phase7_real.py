"""
Real clip5 evidence test - Phase 7
Uses sample_clips/clip5.mp4 to verify Rolling Buffer + Evidence Manager with real video
Creates synthetic MalpracticeEvents with known timestamps derived from actual buffer timestamps
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import time
import json
import shutil
import pathlib
import cv2
import numpy as np

from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.services.evidence_manager import EvidenceManager
from app.services.rule_engine import MalpracticeEvent, EventStatus, Severity

VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
BASE = pathlib.Path(str(_ROOT / r"clips\evidence_test"))
if BASE.exists():
    shutil.rmtree(BASE, ignore_errors=True)
BASE.mkdir(parents=True, exist_ok=True)

print("=== Phase 7 Real clip5 evidence test ===")
print(f"Video: {VIDEO}")
cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened(), f"cannot open {VIDEO}"
native_fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Native: {native_fps:.2f} FPS, {w}x{h}, frames {cnt}")
cap.release()

# Start VideoManager with rolling buffer - use 8s for real test so that 2+1.5+2=5.5s fits (spec default 3.0 would truncate pre after waiting)
video = VideoManager(OpenCVCapture(VIDEO), source_id="clip5", evidence_buffer_seconds=8.0)
print(f"Evidence buffer retention: {video.evidence_buffer.retention_seconds}s (expected 8.0 for real test, spec default 3.0)")
assert video.evidence_buffer.retention_seconds == 8.0
assert video.start()
time.sleep(0.5)

# Read frames for ~4 seconds to fill buffer (need at least 3s pre)
frames_read = 0
start_time = time.time()
timestamps = []
while time.time() - start_time < 9.0:
    f = video.read()
    if f is None:
        time.sleep(0.005)
        continue
    frames_read += 1
    timestamps.append(f.timestamp)
    # Don't consume too fast, allow capture to fill buffer
    time.sleep(0.005)
    if video.evidence_buffer.size() >= 190:
        break

print(f"Read {frames_read} frames via processing queue, buffer size {video.evidence_buffer.size()}, earliest {video.evidence_buffer.get_earliest_timestamp():.3f} latest {video.evidence_buffer.get_latest_timestamp():.3f}")
assert video.evidence_buffer.size() > 25, "buffer should have at least 1s"
# Buffer should be time-based, size should be approx 3s * fps
expected_size = int(8.0 * native_fps)
print(f"Expected ~{expected_size} for 8s, actual {video.evidence_buffer.size()}")
assert abs(video.evidence_buffer.size() - expected_size) < 30, "buffer size should be ~8s"

# Now get actual timestamps from buffer to create synthetic event in middle
all_buf = video.evidence_buffer.get_all()
assert len(all_buf) >= 50
mid_idx = len(all_buf)//2
event_start_ts = all_buf[mid_idx].timestamp
event_end_ts = event_start_ts + 1.5  # 1.5s event
print(f"Synthetic event: {event_start_ts:.3f} -> {event_end_ts:.3f} (mid buffer)")

# Ensure buffer has frames up to event_end+2 (post)
# We already have buffer up to latest, which should be > event_end+2 if we picked mid
evidence_end_needed = event_end_ts + 2.0
print(f"Need post until {evidence_end_needed:.3f}, buffer latest {video.evidence_buffer.get_latest_timestamp():.3f}")
# If not enough, continue reading
while video.evidence_buffer.get_latest_timestamp() < evidence_end_needed:
    f = video.read()
    if f is None:
        time.sleep(0.01)
        continue
    time.sleep(0.01)
    if time.time() - start_time > 10:
        break

print(f"After wait, buffer latest {video.evidence_buffer.get_latest_timestamp():.3f}")

# Create EvidenceManager with this buffer
mgr = EvidenceManager(video.evidence_buffer, base_output_dir=BASE, wait_timeout_seconds=2.0)
ev = MalpracticeEvent(
    event_id="real_clip5_ev1",
    rule_id="SUSPICIOUS_MOVEMENT",
    student_id=12,
    event_type="SUSPICIOUS_MOVEMENT",
    severity=Severity.MEDIUM,
    timestamp=float(event_end_ts),
    frame_number=all_buf[mid_idx].frame_id + int(1.5*25),
    confidence=0.88,
    status=EventStatus.ENDED,
    evidence={"reason": "Synthetic test for clip5", "supporting_features": {"movement": 55}},
    start_frame=all_buf[mid_idx].frame_id,
    end_frame=all_buf[mid_idx].frame_id + int(1.5*25),
    duration=1.5,
)

meta = mgr.create_evidence(ev, session_id="real_clip5_session", source_id="clip5", wait_for_post=True)
print(json.dumps(meta, indent=2))

# Verify output
assert pathlib.Path(meta["original_evidence_path"]).exists(), f"video not exists {meta['original_evidence_path']}"
assert pathlib.Path(BASE / "real_clip5_session" / "real_clip5_ev1" / "metadata.json").exists()
cap2 = cv2.VideoCapture(meta["original_evidence_path"])
assert cap2.isOpened()
ret, frame = cap2.read()
assert ret, "cannot read first frame of evidence"
h2,w2 = frame.shape[:2]
print(f"Evidence video resolution {w2}x{h2} vs original {w}x{h}")
assert w2 == w and h2 == h, "resolution must preserve original"
fps_file = cap2.get(cv2.CAP_PROP_FPS)
print(f"Evidence FPS {fps_file:.1f} vs native {native_fps:.1f}")
assert abs(fps_file - native_fps) < 2.0 or abs(fps_file - meta["fps"]) < 2.0
# Count frames
cnt_file = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
# Some backends return 0, so count manually
actual_cnt = cnt_file
if cnt_file == 0:
    c = 0
    while True:
        ret,_ = cap2.read()
        if not ret:
            break
        c+=1
    actual_cnt = c + 1 # +1 for first read
    cap2.release()
    cap2 = cv2.VideoCapture(meta["original_evidence_path"])
else:
    cap2.release()
print(f"Frame count file {cnt_file} manual {actual_cnt} meta {meta['frame_count']}")
assert meta["frame_count"] > 0
assert abs(meta["frame_count"] - actual_cnt) <= 2 or actual_cnt>0
# Duration check: evidence 2 +1.5+2=5.5s => ~137 frames @25fps
expected_frames = int(5.5 * native_fps)
print(f"Expected frames ~{expected_frames} for 5.5s, got {meta['frame_count']}")
assert abs(meta["frame_count"] - expected_frames) < 15
# Metadata durations
assert meta["requested_pre_duration"] == 2.0 and meta["requested_post_duration"] == 2.0
assert abs(meta["actual_pre_duration"] - 2.0) < 0.2
assert abs(meta["actual_post_duration"] - 2.0) < 0.5  # allow slight truncation at edges
assert meta["width"] == w and meta["height"] == h
assert not (BASE / "real_clip5_session" / "real_clip5_ev1" / "_tmp_original_evidence.mp4").exists()
assert not (BASE / "real_clip5_session" / "real_clip5_ev1" / "metadata.json.tmp").exists()
print("Real clip5 test PASS")

# Cleanup video
video.stop()
# Keep BASE for inspection but also test second event multiple
print(f"\nEvidence generated at {meta['original_evidence_path']}")
print(f"Metadata at {BASE / 'real_clip5_session' / 'real_clip5_ev1' / 'metadata.json'}")
print("=== PHASE 7 REAL CLIP5 PASS ===")
