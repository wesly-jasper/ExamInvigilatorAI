"""Out-of-process evidence encoding must match the in-process clip and metadata."""
import uuid

import cv2
import numpy as np
import pytest

from app.ai.video.frame import Frame
from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.services import evidence_manager
from app.services.evidence_manager import EvidenceManager
from app.services.rule_engine import EventStatus, MalpracticeEvent, Severity

VOLATILE_KEYS = {"created_at"}


@pytest.fixture(scope="module", autouse=True)
def _encode_pool():
    evidence_manager.warm_encode_pool()
    yield
    evidence_manager.shutdown_encode_pool(timeout=30.0)


def _filled_buffer() -> RollingOriginalBuffer:
    buf = RollingOriginalBuffer(retention_seconds=30.0)
    rng = np.random.default_rng(0)
    for fid in range(100):
        img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        x = 40 + fid
        meta = {"student_boxes": {"1": [x, 60, x + 80, 180]}}
        buf.add(Frame(image=img, frame_id=fid, timestamp=fid / 25.0, fps=25.0, source_id="cam0", metadata=meta))
    assert buf.flush_encoding(timeout=10.0)
    return buf


def _event() -> MalpracticeEvent:
    return MalpracticeEvent(
        event_id=str(uuid.uuid4()), rule_id="HEAD_TURN", student_id=1, event_type="HEAD_TURN",
        severity=Severity.MEDIUM, timestamp=2.5, frame_number=62, confidence=0.9,
        status=EventStatus.ENDED, evidence={"reason": "test"}, start_frame=37, end_frame=62, duration=1.0,
    )


def _read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames


def _create(buf, event, base_dir, in_subprocess):
    mgr = EvidenceManager(buf, base_output_dir=base_dir, pre_seconds=1.0, post_seconds=1.0,
                          wait_timeout_seconds=1.0, encode_in_subprocess=in_subprocess)
    return mgr.create_evidence(event, session_id="sess_sub", wait_for_post=True,
                               crop_student_id=1, crop_padding_ratio=0.25)


def test_subprocess_encode_matches_in_process(tmp_path):
    buf = _filled_buffer()
    event = _event()
    local = _create(buf, event, tmp_path / "local", in_subprocess=False)
    remote = _create(buf, event, tmp_path / "remote", in_subprocess=True)

    assert remote["video_write_error"] is None
    assert remote["evidence_crop"]["status"] == "cropped"
    assert {k: v for k, v in local.items() if k not in VOLATILE_KEYS} == \
        {k: v for k, v in remote.items() if k not in VOLATILE_KEYS}

    local_frames = _read_frames(tmp_path / "local" / local["original_evidence_path"])
    remote_frames = _read_frames(tmp_path / "remote" / remote["original_evidence_path"])
    assert len(remote_frames) == remote["encoded_frame_count"] > 0
    assert len(local_frames) == len(remote_frames)
    for a, b in zip(local_frames, remote_frames):
        assert a.shape == b.shape == (remote["height"], remote["width"], 3)
        assert np.array_equal(a, b)


def test_raw_frames_are_sent_before_jpeg_encoding(tmp_path):
    buf = RollingOriginalBuffer(retention_seconds=30.0)
    for fid in range(40):
        img = np.full((120, 160, 3), fid * 5, dtype=np.uint8)
        buf.add(Frame(image=img, frame_id=fid, timestamp=fid / 25.0, fps=25.0, source_id="cam0"))
    frames = buf.get_range(0.0, 10.0)
    kinds = {f.payload()[0] for f in frames}
    assert kinds <= {"raw", "jpeg"}
    codec, count = evidence_manager._encode_out_of_process(
        tmp_path / "clip.mp4", frames, None, 25.0, 160, 120,
    )
    assert count == 40 and (tmp_path / "clip.mp4").stat().st_size > 0


def _overlapping_jobs(buf, tmp_path, tag):
    frames = buf.get_range(0.0, 100.0)
    payload = [(float(f.timestamp), *f.payload()) for f in frames]
    jobs = []
    for n, (lo, hi, student_x) in enumerate([(0, 60, 40), (20, 90, 70), (35, 100, 100)]):
        indices = list(range(lo, hi))
        window = (student_x, 40, student_x + 120, 200)
        crops = None if n == 0 else [window] * len(indices)
        width, height = (320, 240) if crops is None else (120, 160)
        jobs.append((str(tmp_path / f"{tag}{n}.mp4"), indices, crops, 25.0, width, height))
    return payload, jobs


def test_shared_decode_batch_matches_single_clip_encodes(tmp_path):
    buf = _filled_buffer()
    payload, jobs = _overlapping_jobs(buf, tmp_path, "batch")
    batched = evidence_manager._encode_batch_job(payload, jobs)
    assert all(status == "ok" for status, _ in batched)
    for job, (_, (codec, count)) in zip(jobs, batched):
        output, indices, crops, fps, width, height = job
        single_out = str(tmp_path / ("single_" + output.rsplit("batch", 1)[1]))
        single = evidence_manager._encode_clip_job(single_out, [payload[i] for i in indices], crops, fps, width, height)
        assert (codec, count) == single
        a, b = _read_frames(output), _read_frames(single_out)
        assert len(a) == len(b) == count
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_concurrent_clips_through_worker_match_in_process(tmp_path):
    import threading

    buf = _filled_buffer()
    events = [_event() for _ in range(4)]
    remote = [None] * len(events)

    def run(i):
        remote[i] = _create(buf, events[i], tmp_path / "remote", in_subprocess=True)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(events))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    for event, meta in zip(events, remote):
        assert meta is not None and meta["video_write_error"] is None
        local = _create(buf, event, tmp_path / "local", in_subprocess=False)
        a = _read_frames(tmp_path / "local" / local["original_evidence_path"])
        b = _read_frames(tmp_path / "remote" / meta["original_evidence_path"])
        assert len(a) == len(b) == meta["encoded_frame_count"]
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_falls_back_in_process_after_pool_shutdown(tmp_path):
    buf = _filled_buffer()
    evidence_manager.shutdown_encode_pool(timeout=30.0)
    try:
        meta = _create(buf, _event(), tmp_path, in_subprocess=True)
        assert meta["video_write_error"] is None
        assert meta["encoded_frame_count"] > 0
    finally:
        evidence_manager.warm_encode_pool()
