"""
Live Exam API - real-time AI state from the real pipeline (no synthetic events).

Pipeline per frame:
  VideoManager(OpenCVCapture) -> shared YOLO detector -> TrackingManager
  -> BehaviorFusion -> RuleEngine.evaluate
  -> ViolationService.upsert_event + EvidenceManager (background thread)

The frontend receives lightweight JSON (boxes/IDs/events) plus an annotated
MJPEG stream; any number of viewers read the latest JPEG without consuming it.
"""
import asyncio
import math
import os
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.ai.behavior.fusion import BehaviorFusion
from app.ai.behavior.schemas import BodyPoseObservation, HeadPoseObservation, MovementObservation
from app.ai.detector.manager import DetectionManager
from app.ai.tracker.head_pose import HeadPoseEstimator, classify_head_direction
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.api.v1.live_overlay import count_active_violations
from app.api.v1.video import resolve_video_path
from app.config.settings import PROJECT_ROOT, resolve_project_path, settings
from app.core.logger import app_logger
from app.core.validation import is_within, require_safe_id
from app.services.evidence_manager import EvidenceManager, find_ffmpeg
from app.services.rule_engine import ConfirmationGapTracker, EventStatus, RuleEngine, get_event_interval
from app.services.runtime import (
    FrameHub,
    clamp_max_frames,
    get_shared_detector,
    mjpeg_stream,
    prune_finished_sessions,
    session_slots,
)
from app.services.violation_service import violation_service

router = APIRouter(prefix="/live", tags=["Live Exam"])

SAMPLE_DIR = PROJECT_ROOT / "sample_clips"
PROCESSED_DIR = resolve_project_path(settings.PROCESSED_VIDEO_DIR)
LIVE_FEED_LIMIT = 100

live_sessions: dict[str, dict] = {}
live_lock = threading.Lock()
# Evidence-finisher threads still running (joined on shutdown).
_evidence_finishers: list[threading.Thread] = []


def _get_live_session(session_id: str):
    with live_lock:
        return live_sessions.get(session_id)


def _require_session(session_id: str) -> dict:
    require_safe_id(session_id, "session_id")
    sess = _get_live_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


class LiveSessionStartRequest(BaseModel):
    video_id: str
    session_name: Optional[str] = None
    max_frames: Optional[int] = None


class LiveSessionStartResponse(BaseModel):
    session_id: str
    stream_url: str
    state_url: str
    video_url: str
    processed_video_url: str
    total_frames: Optional[int] = None
    message: str


class StudentTrackState(BaseModel):
    track_id: int
    bbox: list[float]
    confidence: float
    state: str
    hits: int
    misses: int
    age: int
    pose: Optional[dict] = None
    reid_embedding: bool = False
    velocity: Optional[dict] = None
    face_present: bool = False
    body_movement: Optional[float] = None
    movement_state: str = "unknown"
    head_direction: str = "UNKNOWN"
    head_yaw: Optional[float] = None
    head_pitch: Optional[float] = None
    head_roll: Optional[float] = None
    head_confidence: Optional[float] = None
    head_duration: float = 0.0
    left_wrist_status: str = "UNKNOWN"
    left_wrist_pos: Optional[list[float]] = None
    right_wrist_status: str = "UNKNOWN"
    right_wrist_pos: Optional[list[float]] = None
    desk_id: Optional[int] = None
    desk_rule_status: str = "UNKNOWN"
    desk_wrist_duration: float = 0.0
    violation_active: bool = False
    active_violations: list[str] = []
    warning_violations: list[str] = []


class ViolationEvent(BaseModel):
    event_id: str
    student_id: int
    rule_id: str
    event_type: str
    severity: str
    status: str
    confidence: float
    start_time: float
    end_time: Optional[float] = None
    timestamp: float
    reason: str
    supporting_features: dict = {}


class LiveSessionStatus(BaseModel):
    session_id: str
    video_id: str
    state: str
    frame_id: int
    timestamp: float
    fps: float
    processing_fps: float
    students: list[StudentTrackState] = []
    violations: list[ViolationEvent] = []
    video_width: int = 0
    video_height: int = 0
    processing_latency_ms: float = 0.0
    end_to_end_fps: float = 0.0
    frames_processed: int = 0
    total_frames: Optional[int] = None


class LiveAIState(BaseModel):
    frame_id: int
    timestamp: float
    fps: float
    processing_fps: float
    students: list[StudentTrackState] = []
    violations: list[ViolationEvent] = []
    video_width: int = 0
    video_height: int = 0
    processing_latency_ms: float = 0.0


def _event_to_violation(ev) -> dict:
    evidence = ev.evidence if isinstance(getattr(ev, "evidence", None), dict) else {}
    start_time, end_time = get_event_interval(ev)
    supporting = dict(evidence.get("supporting_features") or {})
    for key in ("level", "direction"):
        if key in evidence:
            supporting.setdefault(key, evidence[key])
    return {
        "event_id": str(ev.event_id),
        "student_id": int(ev.student_id),
        "rule_id": str(ev.rule_id),
        "event_type": str(ev.event_type),
        "severity": getattr(ev.severity, "value", str(ev.severity)),
        "status": getattr(ev.status, "value", str(ev.status)),
        "confidence": float(getattr(ev, "confidence", 0.0) or 0.0),
        "start_time": float(start_time),
        "end_time": float(end_time) if ev.status == EventStatus.ENDED else None,
        "timestamp": float(ev.timestamp),
        "reason": str(evidence.get("reason") or f"{ev.rule_id} for StudentTrack #{ev.student_id}"),
        "supporting_features": supporting,
    }


def _trigger_evidence_async(buffer: RollingOriginalBuffer, event, session_id: str, source_id: str, student_snapshot: Optional[dict] = None):
    event_id = str(getattr(event, "event_id", ""))

    def _run():
        try:
            # Evidence is produced after the event ended; its buffer pin keeps
            # pre-event/activity frames while the post-window arrives.
            EvidenceManager(buffer, wait_timeout_seconds=settings.EVIDENCE_WAIT_TIMEOUT_SECONDS).create_evidence(
                event,
                session_id=session_id,
                source_id=source_id,
                wait_for_post=True,
                student_snapshot=student_snapshot,
                crop_student_id=int(getattr(event, "student_id")),
                crop_padding_ratio=0.25,
            )
        except Exception as e:
            app_logger.warning(f"Live evidence failed for {event_id}: {e}")
        finally:
            if event_id:
                buffer.release_event(event_id)

    t = threading.Thread(target=_run, name=f"evidence-{event_id[:8]}", daemon=True)
    t.start()
    return t


def _finish_evidence_in_background(threads: list[threading.Thread], buffer: RollingOriginalBuffer, session_id: str) -> None:
    """Let evidence writers finish without blocking session shutdown, then free the buffer."""
    def _run():
        for t in threads:
            t.join(timeout=settings.EVIDENCE_WAIT_TIMEOUT_SECONDS + 30.0)
        buffer.clear()
        app_logger.info(f"Evidence writers finished for session {session_id}")

    finisher = threading.Thread(target=_run, name=f"evidence-finisher-{session_id[:16]}", daemon=True)
    with live_lock:
        _evidence_finishers[:] = [t for t in _evidence_finishers if t.is_alive()]
        _evidence_finishers.append(finisher)
    finisher.start()


def _finalize_processed_video(session_id: str, path: Path) -> None:
    """Transcode the annotated mp4v recording to H.264 and mark it ready."""
    try:
        if _session_value(session_id, "processed_video_codec") == "mp4v":
            if _transcode_to_h264(path):
                _set_session(session_id, processed_video_codec="h264(ffmpeg)")
            else:
                app_logger.warning(
                    f"Processed video for {session_id} stays mp4v (no ffmpeg or transcode failed); "
                    "browsers may not play it, download it instead"
                )
        _set_session(session_id, processed_video_ready=path.exists() and path.stat().st_size > 0)
    except Exception as e:
        app_logger.warning(f"Could not finalize annotated video for {session_id}: {e}")


def shutdown_live_sessions(timeout: float = 20.0) -> int:
    """
    Stop every running live session and wait (up to `timeout` seconds in total)
    for workers and evidence writers, so recordings get finalized and open
    incidents get their evidence written. Returns how many sessions were stopped.
    """
    with live_lock:
        running = [s for s in live_sessions.values() if s.get("running")]
        for sess in running:
            sess["running"] = False
            sess["state"] = "stopping"
        workers = [s.get("thread") for s in live_sessions.values()]
    deadline = time.monotonic() + timeout
    for t in [w for w in workers if isinstance(w, threading.Thread)]:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    with live_lock:
        finishers = list(_evidence_finishers)
    for t in finishers:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    pending = [t.name for t in workers + finishers if isinstance(t, threading.Thread) and t.is_alive()]
    if pending:
        app_logger.warning(f"Shutdown timed out waiting for: {', '.join(pending)}")
    return len(running)


def _session_value(session_id: str, key: str):
    with live_lock:
        return (live_sessions.get(session_id) or {}).get(key)


def _set_session(session_id: str, **values) -> None:
    with live_lock:
        cur = live_sessions.get(session_id)
        if cur is not None:
            cur.update(values)


def _head_from_track(t, frame_id: int, head_estimator: HeadPoseEstimator):
    """Return (direction, yaw, pitch, roll, confidence, detected, pose_dict) for a track."""
    head_dir, yaw, pitch, roll, conf, detected, pose_dict = "UNKNOWN", None, None, None, None, False, None
    history = getattr(t, "pose_history", None)
    mp_ts, mp_yaw = getattr(t, "last_mediapipe_ts", None), getattr(t, "last_mediapipe_yaw", None)
    now_ts = history[-1].get("timestamp") if history and isinstance(history[-1], dict) else None
    mediapipe_recent = (mp_ts is not None and mp_yaw is not None and now_ts is not None
                        and float(now_ts) - float(mp_ts) <= settings.HEAD_POSE_SOURCE_HOLD_SECONDS)

    def _keypoint_yaw(kp_yaw: float) -> float:
        # Keypoint yaw is ~1/4 of MediaPipe's scale: right after a MediaPipe reading, a
        # keypoint frame turned the same way keeps MediaPipe's value (a short face dropout).
        if (mediapipe_recent and abs(kp_yaw) >= settings.HEAD_POSE_HOLD_MIN_KEYPOINT_YAW
                and (kp_yaw > 0) == (mp_yaw > 0)):
            return float(mp_yaw)
        return float(kp_yaw)
    if history:
        lp = history[-1]
        lp = lp if isinstance(lp, dict) else {
            "yaw": float(getattr(lp, "yaw", 0.0)),
            "pitch": float(getattr(lp, "pitch", 0.0)),
            "roll": float(getattr(lp, "roll", 0.0)),
            "confidence": float(getattr(lp, "confidence", 0.0)),
            "direction": getattr(lp, "direction", "UNKNOWN"),
            "frame_id": getattr(lp, "frame_id", -1),
        }
        yaw = float(lp.get("yaw", 0.0))
        pitch = float(lp.get("pitch", 0.0))
        roll = float(lp.get("roll", 0.0))
        conf = float(lp.get("confidence", 0.0))
        stored_dir = lp.get("direction", "UNKNOWN")
        if lp.get("profile"):
            yaw = None  # near-profile guess: a direction label, not a measured angle
        elif lp.get("source") == "keypoints":
            yaw = _keypoint_yaw(yaw)
        if int(lp.get("frame_id", -1)) == int(frame_id) and stored_dir and stored_dir != "UNKNOWN":
            head_dir, detected = stored_dir, True
            pose_dict = {"yaw": yaw, "pitch": 0.0, "roll": 0.0, "confidence": conf, "direction": head_dir}
    if not detected:
        det = getattr(t, "last_detection", None)
        kpts = None
        if det is not None and det.frame_id == frame_id and getattr(det, "metadata", None):
            kpts = det.metadata.get("keypoints")
        if kpts is not None:
            d, c = classify_head_direction(kpts)
            if d != "UNKNOWN":
                head_dir, conf, detected = d, float(c), True
                try:
                    kp_yaw, _, _, _, profile = head_estimator.estimate_from_keypoints_with_source(kpts)
                    yaw = None if profile else _keypoint_yaw(kp_yaw)
                except Exception as exc:
                    app_logger.debug(f"Keypoint yaw estimate failed for track {t.track_id}: {exc}")
                    yaw = 0.0
                pitch = roll = 0.0
                pose_dict = {"yaw": yaw, "pitch": 0.0, "roll": 0.0, "confidence": conf, "direction": head_dir}
    return head_dir, yaw, pitch, roll, conf, detected, pose_dict


def _current_keypoints(t, frame_id: int):
    """(detection, keypoints) when the track was matched in THIS frame, else (None, None)."""
    det = getattr(t, "last_detection", None)
    if det is None or det.frame_id != frame_id or not getattr(det, "metadata", None):
        return None, None
    return det, det.metadata.get("keypoints")


def _wrists_from_track(t, frame_id: int):
    _, kpts = _current_keypoints(t, frame_id)
    if kpts is None or len(kpts) < 11:
        return None, None
    lw = (float(kpts[9][0]), float(kpts[9][1]), float(kpts[9][2]))
    rw = (float(kpts[10][0]), float(kpts[10][1]), float(kpts[10][2]))
    return lw, rw


def _wrist_region(t, frame_id: int):
    """
    Box a seated student's wrists normally stay in: the shoulder span widened by
    WRIST_REACH_MARGIN shoulder-widths on each side, open upwards (raised hands are
    fine) and down to just below the person box. The raw pose bbox always contains
    the wrists and the Kalman bbox only lags, so neither can say "reaching out".
    None (wrist status UNKNOWN) when the shoulders are not visible.
    """
    det, kpts = _current_keypoints(t, frame_id)
    if kpts is None or len(kpts) < 7:
        return None
    ls, rs = kpts[5], kpts[6]
    if min(float(ls[2]), float(rs[2])) < settings.WRIST_CONFIDENCE_THRESHOLD:
        return None
    left_x, right_x = sorted((float(ls[0]), float(rs[0])))
    box_w = float(det.bbox.x2 - det.bbox.x1)
    # Side-on students have a tiny projected shoulder span; keep a sane minimum.
    shoulder_w = max(right_x - left_x, 0.5 * box_w, 1.0)
    margin = settings.WRIST_REACH_MARGIN * shoulder_w
    return (left_x - margin, 0.0, right_x + margin, float(det.bbox.y2) + shoulder_w)


def _draw_hud(disp, students: list[dict], frame_id: int, fps_val: float, scale: float = 1.0):
    """Draw the overlay. ``scale`` maps source-frame coordinates onto ``disp``."""
    h_img, w_img = disp.shape[:2]
    for info in students:
        # A LOST track is only the student's last known box, kept so the ID can resume;
        # drawing it puts a second box next to whoever is there now.
        if info.get("state") in ("lost", "tentative_lost"):
            continue
        bx1, by1, bx2, by2 = (int(v * scale) for v in info.get("bbox", [0, 0, 0, 0]))
        has_violation = bool(info.get("violation_active"))
        warnings = info.get("warning_violations") or []
        if has_violation:
            box_color, thickness = (0, 0, 255), 3          # RED: active violation
        elif warnings:
            box_color, thickness = (0, 140, 255), 2        # ORANGE: warning (candidate)
        elif info.get("state") == "confirmed":
            box_color, thickness = (0, 255, 0), 2          # GREEN: confirmed track
        else:
            box_color, thickness = (0, 255, 255), 1        # YELLOW: tentative/lost
        cv2.rectangle(disp, (bx1, by1), (bx2, by2), box_color, thickness)
        cv2.rectangle(disp, (bx1, max(0, by1 - 25)), (bx1 + 110, by1), box_color, -1)
        text_color = (255, 255, 255) if has_violation else (0, 0, 0)
        cv2.putText(disp, f"Student #{info.get('track_id', '?')}", (bx1 + 5, max(12, by1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
        head_dir = info.get("head_direction")
        head_yaw = info.get("head_yaw")
        # Head angle only for flagged students: 50 labels clutter the view.
        if head_dir and head_dir != "UNKNOWN" and (has_violation or warnings):
            yaw_str = f" ({head_yaw:+.1f}deg)" if head_yaw is not None else ""
            dir_color = (255, 100, 0) if head_dir == "LEFT" else (0, 100, 255) if head_dir == "RIGHT" else (0, 220, 0)
            cv2.putText(disp, f"HEAD: {head_dir}{yaw_str}", (bx1, max(30, by1 - 32)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, dir_color, 2, cv2.LINE_AA)
        for pos, color in ((info.get("left_wrist_pos"), (255, 0, 255)), (info.get("right_wrist_pos"), (0, 255, 255))):
            if pos and len(pos) >= 2:
                center = (int(pos[0] * scale), int(pos[1] * scale))
                cv2.circle(disp, center, 6, (255, 255, 255), -1)
                cv2.circle(disp, center, 4, color, -1)
        banners = [(f"MALPRACTICE: {r.replace('_', ' ')}", (0, 0, 200)) for r in info.get("active_violations") or []]
        banners += [(f"WARNING: {r.replace('_', ' ')}", (0, 110, 220)) for r in warnings]
        for idx, (text, bg) in enumerate(banners):
            banner_y = min(h_img - 10, by2 + 20 + idx * 22)
            t_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(disp, (bx1, banner_y - 15), (bx1 + t_size[0] + 10, banner_y + 5), bg, -1)
            cv2.putText(disp, text, (bx1 + 5, banner_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    hud_h = 55
    # Darken only the HUD strip instead of blending the whole frame.
    strip = disp[:hud_h]
    disp[:hud_h] = cv2.addWeighted(np.full_like(strip, 20), 0.75, strip, 0.25, 0)
    cv2.line(disp, (0, hud_h), (w_img, hud_h), (0, 255, 255), 1)
    all_active_cnt = count_active_violations(students)
    # Hershey fonts are ASCII-only.
    cv2.putText(disp, "ExamInvigilationAI - LIVE AI STREAM", (15, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(disp, f"Frame: {frame_id} | FPS: {fps_val:.1f}", (15, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    conf_count = sum(1 for s in students if s.get("state") == "confirmed")
    cv2.putText(disp, f"Students Tracked: {conf_count}", (440, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(
        disp,
        f"Rules: Peep {settings.PEEPING_YELLOW:g}/{settings.PEEPING_RED:g}s | Hands {settings.HANDS_OFF_YELLOW:g}/{settings.HANDS_OFF_RED:g}s",
        (440, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
    )
    viol_bg_col = (0, 0, 180) if all_active_cnt > 0 else (0, 120, 0)
    cv2.rectangle(disp, (w_img - 280, 8), (w_img - 15, 48), viol_bg_col, -1)
    cv2.rectangle(disp, (w_img - 280, 8), (w_img - 15, 48), (255, 255, 255), 1)
    cv2.putText(disp, f"ACTIVE VIOLATIONS: {all_active_cnt}", (w_img - 270, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    return disp


def _open_annotated_writer(path: Path, fps_val: float, size: tuple):
    writer_fps = fps_val if 1.0 <= fps_val <= 120.0 else 25.0
    path.parent.mkdir(parents=True, exist_ok=True)
    # With ffmpeg available, write mp4v and transcode to H.264 at the end
    # (OpenCV's own H.264 encoder needs an OpenH264 DLL that is usually missing).
    codecs = ("mp4v",) if find_ffmpeg() else ("avc1", "mp4v")
    for codec in codecs:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), writer_fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError("Could not initialize an MP4 encoder (tried H.264 and MPEG-4)")


def _transcode_to_h264(path: Path) -> bool:
    """Re-encode an OpenCV mp4v file to browser-playable H.264 in place."""
    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path or not path.exists():
        return False
    tmp = path.with_name("_h264_" + path.name)
    try:
        result = subprocess.run(
            [ffmpeg_path, "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
            capture_output=True, text=True, timeout=600, check=False,
        )
        if result.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, path)
            return True
        app_logger.warning(f"Processed video transcode failed: {result.stderr.strip()[:300]}")
    except (OSError, subprocess.SubprocessError) as exc:
        app_logger.warning(f"Processed video transcode failed: {exc}")
    finally:
        tmp.unlink(missing_ok=True)
    return False


def _detect_frames(detector: DetectionManager, frames: list) -> list[list]:
    """Batched detection; on failure fall back to per-frame so no frame is dropped."""
    try:
        detections = detector.detect_batch(frames)
        if len(detections) == len(frames):
            return detections
        app_logger.warning(f"detect_batch returned {len(detections)} results for {len(frames)} frames; retrying per frame")
    except Exception as e:
        app_logger.warning(f"Batch detect failed ({e}); falling back to per-frame detection")
    results = []
    for frame in frames:
        try:
            results.append(detector.detect(frame))
        except Exception as e:
            app_logger.warning(f"Detect failed for frame {frame.frame_id}: {e}; continuing with no detections")
            results.append([])
    return results


def _read_batch(read_frame, video: VideoManager, size: int = 2) -> list:
    """Up to ``size`` frames from ``read_frame``; waits for the decoder, [] once the video is done."""
    frames: list = []
    while len(frames) < size:
        frame = read_frame()
        if frame is not None:
            frames.append(frame)
        elif not video.is_running():
            # Capture ended: drain frames queued before it stopped.
            frame = read_frame()
            if frame is None:
                break
            frames.append(frame)
        elif frames:
            time.sleep(0.002)
        else:
            time.sleep(0.005)
    return frames


def _prefetched_detections(next_batch, detector: DetectionManager):
    """
    Yield (frame, detections, inference_ms per frame) in order. The next batch is read
    and detected on a worker thread while the caller tracks and evaluates the current
    one, so GPU detection overlaps the CPU-side work. Results are the same as
    detecting inline; closing the generator waits for the batch in flight.
    """
    def detect(batch):
        t0 = time.perf_counter()
        detections = _detect_frames(detector, batch)
        return detections, (time.perf_counter() - t0) * 1000.0 / max(1, len(batch))

    def read_and_detect():
        batch = next_batch()
        return (batch, *detect(batch)) if batch else None

    pool = ThreadPoolExecutor(1, thread_name_prefix="detect")
    try:
        pending = pool.submit(read_and_detect)
        while True:
            ready = pending.result()
            if ready is None:
                return
            pending = pool.submit(read_and_detect)
            batch, detections, inference_ms = ready
            for frame, dets in zip(batch, detections):
                yield frame, dets, inference_ms
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class _FrameRenderer:
    """
    Draws the overlay, writes the replay video and publishes the stream JPEG on its own
    thread, in frame order, so the analysis thread does not wait for drawing and
    encoding. At most ``max_pending`` frames queue up (then submit() waits).
    """

    def __init__(self, path: Path, hub, on_codec, max_pending: int = 4):
        self._path = path
        self._hub = hub
        self._on_codec = on_codec
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="render")
        self._slots = threading.BoundedSemaphore(max_pending)
        self._writer = None
        self._size = (0, 0)

    def submit(self, image, students: list[dict], frame_id: int, fps_val: float, writer_fps: float) -> None:
        self._slots.acquire()
        future = self._pool.submit(self._render, image, students, frame_id, fps_val, writer_fps)
        future.add_done_callback(lambda _: self._slots.release())

    def _render(self, image, students, frame_id, fps_val, writer_fps) -> None:
        try:
            # Overlay, stream and replay video are rendered at ANNOTATED_MAX_WIDTH:
            # full-resolution drawing/encoding cost more than detection itself.
            src_h, src_w = image.shape[:2]
            scale = min(1.0, float(settings.ANNOTATED_MAX_WIDTH) / float(src_w))
            if scale < 1.0:
                base = cv2.resize(image, (int(src_w * scale), int(src_h * scale)), interpolation=cv2.INTER_AREA)
            else:
                base = image.copy()
            disp = _draw_hud(base, students, frame_id, fps_val, scale)
            if self._writer is None:
                h_img, w_img = disp.shape[:2]
                self._size = (w_img - (w_img % 2), h_img - (h_img % 2))
                self._writer, codec = _open_annotated_writer(self._path, writer_fps, self._size)
                self._on_codec(codec)
            encoded = disp
            if (encoded.shape[1], encoded.shape[0]) != self._size:
                encoded = cv2.resize(encoded, self._size)
            self._writer.write(encoded)
            ok, jpeg = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                self._hub.publish(jpeg.tobytes())
        except Exception as e:
            app_logger.warning(f"Live frame render failed: {e}")

    def close(self) -> bool:
        """Render everything queued, close the video; True if a video was written."""
        self._pool.shutdown(wait=True)
        if self._writer is None:
            return False
        try:
            self._writer.release()
        except Exception as e:
            app_logger.warning(f"Could not close annotated video {self._path}: {e}")
        return True


def _live_worker(clip_path: Path, session_id: str, max_frames: Optional[int], video_id: str):
    sess = _get_live_session(session_id)
    if not sess:
        session_slots.release(session_id)
        return
    hub: FrameHub = sess["hub"]
    try:
        evidence_buffer = RollingOriginalBuffer(retention_seconds=settings.EVIDENCE_BUFFER_SECONDS)
        video = VideoManager(
            OpenCVCapture(str(clip_path)), source_id=video_id,
            evidence_buffer=evidence_buffer, preserve_all_frames=True, queue_size=2,
        )
        detector = DetectionManager(get_shared_detector())
        tracker = TrackingManager()
        rule_engine = RuleEngine()
        fusion = BehaviorFusion()
        head_estimator = HeadPoseEstimator()
    except Exception as e:
        # Setup failed before the main try/finally: still free the slot and end the session.
        app_logger.exception(f"Live session setup failed for {session_id}: {e}")
        hub.close()
        session_slots.release(session_id)
        _set_session(
            session_id, state="error", error=f"Session setup failed: {e}",
            running=False, completed=True, finished_at=time.monotonic(),
        )
        return

    prev_centers: dict[int, tuple[float, float, float]] = {}
    known_track_ids: set[int] = set()
    confirmation_gaps = ConfirmationGapTracker(settings.RULE_GAP_RESET_SECONDS)
    pinned_event_ids: set[str] = set()
    event_snapshots: dict[str, dict] = {}
    evidence_threads: list[threading.Thread] = []
    feed: dict[str, dict] = {}
    frames_ok = 0
    last_ts: Optional[float] = None
    last_frame_id: Optional[int] = None
    annotated_path = Path(sess["processed_video_path"])
    renderer = _FrameRenderer(annotated_path, hub, lambda codec: _set_session(session_id, processed_video_codec=codec))
    started = False

    def handle_events(events, student_ctx: Optional[dict] = None) -> None:
        """Persist created/upgraded/ended events; pin at RED; evidence on end."""
        for ev in events:
            event_key = str(ev.event_id)
            try:
                violation_service.upsert_event(ev, session_id=session_id)
            except Exception as exc:
                app_logger.warning(f"Could not persist event {event_key}: {exc}")
            feed[event_key] = _event_to_violation(ev)
            if ev.status == EventStatus.ACTIVE and event_key not in pinned_event_ids:
                if student_ctx is not None:
                    event_snapshots[event_key] = dict(student_ctx, active_violations=[str(e.rule_id) for e in events])
                try:
                    event_start, _ = get_event_interval(ev)
                    evidence_buffer.pin_event(event_key, float(event_start) - float(settings.EVIDENCE_PRE_SECONDS))
                    pinned_event_ids.add(event_key)
                except Exception as exc:
                    app_logger.warning(f"Could not pin pre-event frames for {event_key}: {exc}")
            elif ev.status == EventStatus.ENDED and event_key in pinned_event_ids:
                # Only incidents that reached RED get an evidence clip.
                pinned_event_ids.discard(event_key)
                evidence_threads.append(_trigger_evidence_async(
                    evidence_buffer, ev, session_id, video_id, event_snapshots.pop(event_key, None)
                ))
        if len(feed) > LIVE_FEED_LIMIT:
            for key in list(feed)[: len(feed) - LIVE_FEED_LIMIT]:
                feed.pop(key, None)

    try:
        if not video.start():
            _set_session(session_id, state="error", error="Failed to open video", running=False)
            return
        try:
            detector.start()
        except Exception as e:
            _set_session(session_id, state="error", error=f"Detector start failed: {e}", running=False)
            return
        tracker.warm_up()
        with live_lock:
            cur = live_sessions.get(session_id)
            if not cur or not cur.get("running", False):
                return
            cur["state"] = "running"
        started = True

        throughput_window_start = time.perf_counter()
        throughput_window_frames = 0
        # Analyse every Nth frame: rules run on media time, so ~8 analysed fps is
        # enough, and the live view keeps pace with the video on a laptop GPU.
        stride = max(1, int(settings.LIVE_FRAME_STRIDE))

        def read_analysed():
            while True:
                frame = video.read()
                if frame is None or int(frame.frame_id) % stride == 0:
                    return frame

        for f, dets, inference_ms in _prefetched_detections(lambda: _read_batch(read_analysed, video), detector):
            with live_lock:
                cur = live_sessions.get(session_id)
                if not cur or not cur.get("running", True):
                    break

            try:
                tracks = tracker.update(dets, frame=f)
            except Exception as e:
                app_logger.warning(f"Live track failed frame {f.frame_id}: {e}")
                continue
            frame_ts = float(f.timestamp)
            frame_id = int(f.frame_id)
            last_ts, last_frame_id = frame_ts, frame_id

            # Tracks dropped by the tracker: end their incidents and forget state.
            current_ids = {int(t.track_id) for t in tracker.tracks}
            for removed_id in known_track_ids - current_ids:
                handle_events(rule_engine.remove_student(removed_id, end_time=frame_ts, end_frame=frame_id))
                prev_centers.pop(removed_id, None)
                confirmation_gaps.forget(removed_id)
            known_track_ids = current_ids

            student_boxes = {}
            for track in tracks:
                box = getattr(getattr(track, "motion", None), "bbox", None)
                if box is not None:
                    student_boxes[str(int(track.track_id))] = [float(box.x1), float(box.y1), float(box.x2), float(box.y2)]
            evidence_buffer.update_frame_metadata(frame_id, {"student_boxes": student_boxes})

            frames_ok += 1
            fps_val = float(getattr(f, "fps", 25.0) or 25.0)
            frame_w = int(f.image.shape[1]) if f.image is not None else None
            frame_h = int(f.image.shape[0]) if f.image is not None else None

            # Phase 1: behavior states for all live tracks (ITEM_EXCHANGE needs all).
            collected = []
            frame_beh_states = []
            for t in tracks:
                if t.state.name == "REMOVED":
                    continue
                try:
                    bb = t.motion.bbox
                    head = _head_from_track(t, frame_id, head_estimator)
                    lw_kpt, rw_kpt = _wrists_from_track(t, frame_id)
                    head_dir, head_yaw, head_pitch, head_roll, head_conf, head_detected, _ = head
                    vx, vy = float(t.motion.velocity_x), float(t.motion.velocity_y)
                    beh_obs = fusion.fuse(
                        student_id=int(t.track_id), frame_id=frame_id, timestamp=frame_ts,
                        head_pose=HeadPoseObservation(
                            available=head_detected, yaw=head_yaw, pitch=head_pitch, roll=head_roll,
                            direction=head_dir, confidence=head_conf, frame_id=frame_id, timestamp=frame_ts,
                        ),
                        body_pose=BodyPoseObservation(
                            available=(lw_kpt is not None or rw_kpt is not None),
                            left_wrist=lw_kpt, right_wrist=rw_kpt, frame_id=frame_id, timestamp=frame_ts,
                        ),
                        movement=MovementObservation(
                            available=False, body_movement=None, velocity_x=vx, velocity_y=vy,
                            frame_id=frame_id, timestamp=frame_ts,
                        ),
                        track_bbox=bb,
                        confidence=float(getattr(t, "confidence", 0.0) or 0.0),
                    )
                    beh_state = fusion.create_behavior_state(
                        student_id=int(t.track_id), frame_id=frame_id, timestamp=frame_ts,
                        behavior_obs=beh_obs, movement_features={}, track_bbox=bb,
                        wrist_region=_wrist_region(t, frame_id),
                    )
                except Exception as e:
                    app_logger.warning(f"Behavior fusion failed for track {getattr(t, 'track_id', '?')}: {e}")
                    continue
                frame_beh_states.append(beh_state)
                collected.append((t, bb, head, lw_kpt, rw_kpt, vx, vy, beh_state))

            # Phase 2: rules per confirmed student with full frame context.
            students: list[dict] = []
            for t, bb, head, lw_kpt, rw_kpt, vx, vy, beh_state in collected:
                try:
                    track_id = int(t.track_id)
                    head_dir, head_yaw, head_pitch, head_roll, head_conf, head_detected, pose_dict = head
                    x1, y1, x2, y2 = float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    state_name = t.state.name.lower()
                    body_movement = None
                    prev = prev_centers.get(track_id)
                    if prev is not None and frame_ts - prev[2] > 0:
                        body_movement = math.hypot(cx - prev[0], cy - prev[1]) / (frame_ts - prev[2])
                    prev_centers[track_id] = (cx, cy, frame_ts)
                    movement_state = "unknown"
                    if body_movement is not None:
                        movement_state = "moving" if body_movement > 50 else "stationary" if body_movement < 5 else "normal"
                        beh_state.body_movement = body_movement
                        beh_state.movement_state = movement_state

                    if state_name != "confirmed":
                        confirmation_gaps.unconfirmed(track_id, frame_ts)
                    else:
                        reset_at = confirmation_gaps.confirmed(track_id, frame_ts, frame_id)
                        if reset_at is not None:
                            # Back after an occlusion: the gap must not count as rule time.
                            handle_events(rule_engine.reset_student(track_id, end_time=reset_at[0], end_frame=reset_at[1]))
                        try:
                            events = rule_engine.evaluate(
                                beh_state, timestamp=frame_ts, frame_id=frame_id,
                                students=frame_beh_states, frame_width=frame_w, frame_height=frame_h,
                            )
                        except Exception as e:
                            app_logger.warning(f"RuleEngine failed track {track_id}: {e}")
                            events = []
                        if events:
                            handle_events(events, {
                                "student_id": track_id,
                                "state": state_name,
                                "head_direction": head_dir or "UNKNOWN",
                                "head_yaw": head_yaw,
                                "movement_state": movement_state,
                                "left_wrist_status": beh_state.left_wrist_status or "UNKNOWN",
                                "right_wrist_status": beh_state.right_wrist_status or "UNKNOWN",
                            })

                    active_rules, warning_rules = [], []
                    for open_ev in rule_engine.get_open_events():
                        if open_ev.student_id == track_id:
                            (active_rules if open_ev.status == EventStatus.ACTIVE else warning_rules).append(str(open_ev.rule_id))
                    result = rule_engine.get_student_result(track_id)
                    head_dur = float(result.peeping.duration) if result is not None else 0.0
                    wrist_dur = float(result.hands_off_desk.duration) if result is not None else 0.0
                    students.append({
                        "track_id": track_id,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(getattr(t, "confidence", 0.0) or 0.0),
                        "state": state_name,
                        "hits": int(getattr(t.statistics, "hits", 0)),
                        "misses": int(getattr(t.statistics, "misses", 0)),
                        "age": int(getattr(t.statistics, "age", 0)),
                        "pose": pose_dict,
                        "reid_embedding": bool(getattr(t, "feature_history", None)),
                        "velocity": {"x": vx, "y": vy},
                        "face_present": head_detected,
                        "body_movement": body_movement,
                        "movement_state": movement_state,
                        "head_direction": head_dir,
                        "head_yaw": head_yaw,
                        "head_pitch": head_pitch,
                        "head_roll": head_roll,
                        "head_confidence": head_conf,
                        "head_duration": head_dur,
                        "left_wrist_status": beh_state.left_wrist_status,
                        "left_wrist_pos": list(lw_kpt) if lw_kpt else None,
                        "right_wrist_status": beh_state.right_wrist_status,
                        "right_wrist_pos": list(rw_kpt) if rw_kpt else None,
                        "desk_id": rule_engine.get_student_desk_id(track_id),
                        "desk_rule_status": rule_engine.get_student_desk_status(track_id),
                        "desk_wrist_duration": wrist_dur,
                        "violation_active": bool(active_rules),
                        "active_violations": active_rules,
                        "warning_violations": warning_rules,
                    })
                except Exception as e:
                    app_logger.warning(f"Live per-track failed {getattr(t, 'track_id', '?')}: {e}")

            with live_lock:
                cur = live_sessions.get(session_id)
                if cur is not None:
                    cur["students"] = students
                    cur["violations"] = list(reversed(list(feed.values())))
                    cur["frame_id"] = frame_id
                    cur["frames_processed"] = frame_id + 1
                    cur["timestamp"] = frame_ts
                    cur["fps"] = fps_val
                    cur["processing_fps"] = 1000.0 / max(1.0, inference_ms)
                    cur["processing_latency_ms"] = float(inference_ms)
                    if frame_w is not None:
                        cur["video_width"], cur["video_height"] = frame_w, frame_h

            if f.image is not None:
                renderer.submit(f.image, students, frame_id, fps_val, fps_val / stride)

            if max_frames is not None and frame_id + 1 >= max_frames:
                break
            throughput_window_frames += 1
            throughput_elapsed = time.perf_counter() - throughput_window_start
            if throughput_elapsed >= 5.0:
                throughput_fps = throughput_window_frames / throughput_elapsed
                _set_session(session_id, end_to_end_fps=round(throughput_fps, 3))
                app_logger.info(
                    f"Live throughput | session={session_id} | fps={throughput_fps:.3f} | "
                    f"frames={throughput_window_frames} | window={throughput_elapsed:.2f}s"
                )
                throughput_window_start = time.perf_counter()
                throughput_window_frames = 0
    except Exception as e:
        app_logger.exception(f"Live worker error: {e}")
        _set_session(session_id, state="error", error=str(e), running=False)
    finally:
        has_video = renderer.close()
        if last_ts is not None:
            try:
                # Close every open incident at the last processed frame.
                handle_events(rule_engine.finalize_active_events(last_ts, last_frame_id))
                _set_session(session_id, violations=list(reversed(list(feed.values()))))
            except Exception as exc:
                app_logger.warning(f"Could not finalize events at session end: {exc}")
        try:
            video.stop()  # also marks the evidence buffer complete
        except Exception as exc:
            app_logger.warning(f"Video stop failed for {session_id}: {exc}")
        try:
            detector.stop()
        except Exception as exc:
            app_logger.warning(f"Detector stop failed for {session_id}: {exc}")
        tracker.close()
        evidence_buffer.mark_complete()
        _finish_evidence_in_background(evidence_threads, evidence_buffer, session_id)
        hub.close()
        # Analysis is over: free the slot now, not after the (slow) transcode.
        session_slots.release(session_id)
        with live_lock:
            cur = live_sessions.get(session_id)
            final_state = None
            if cur is not None:
                final_state = cur.get("state")
                if final_state != "error":
                    stopped = final_state == "stopping" or not cur.get("running", True) or not started
                    final_state = "stopped" if stopped else "completed"
                if has_video:
                    # Clients keep polling until "completed", so the player waits for H.264.
                    cur["state"] = "finalizing" if final_state == "completed" else final_state
                cur["running"] = False
        if has_video:
            _finalize_processed_video(session_id, annotated_path)
        with live_lock:
            cur = live_sessions.get(session_id)
            if cur is not None:
                cur["state"] = final_state
                cur["completed"] = True
                cur["finished_at"] = time.monotonic()


def _probe_total_frames(clip_path: Path) -> Optional[int]:
    capture = cv2.VideoCapture(str(clip_path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if capture.isOpened() else 0
    finally:
        capture.release()
    return total if total > 0 else None


@router.post("/start", response_model=LiveSessionStartResponse, summary="Start live exam session")
async def start_live_exam(req: LiveSessionStartRequest):
    prune_finished_sessions(live_sessions, live_lock)
    video_id = require_safe_id((req.video_id or "").strip(), "video_id")
    clip_path = resolve_video_path(video_id)
    if clip_path is None:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_id}")
    session_id = req.session_name or f"live_{video_id[:40]}_{uuid.uuid4().hex[:6]}"
    require_safe_id(session_id, "session_name")
    try:
        max_frames = clamp_max_frames(req.max_frames)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="max_frames must be a positive integer")
    # OpenCV probing blocks; keep it off the event loop.
    total_frames = await asyncio.to_thread(_probe_total_frames, clip_path)
    with live_lock:
        if session_id in live_sessions or session_slots.is_held(session_id):
            raise HTTPException(status_code=409, detail="Session already exists")
        if not session_slots.try_acquire(session_id):
            raise HTTPException(status_code=429, detail=f"Too many concurrent sessions (max {settings.MAX_CONCURRENT_SESSIONS})")
        live_sessions[session_id] = {
            "hub": FrameHub(),
            "running": True,
            "completed": False,
            "state": "starting",
            "frames_processed": 0,
            "total_frames": total_frames,
            "violations": [],
            "clip_name": video_id,
            "video_id": video_id,
            "error": None,
            "students": [],
            "frame_id": 0,
            "timestamp": 0.0,
            "fps": 0.0,
            "processing_fps": 0.0,
            "video_width": 0,
            "video_height": 0,
            "processing_latency_ms": 0.0,
            "processed_video_path": str(PROCESSED_DIR / f"{session_id}.mp4"),
            "processed_video_ready": False,
            "finished_at": None,
        }
    violation_service.schedule_cleanup()
    t = threading.Thread(target=_live_worker, args=(clip_path, session_id, max_frames, video_id), daemon=True, name=f"live-{session_id[:24]}")
    with live_lock:
        live_sessions[session_id]["thread"] = t
    t.start()
    return LiveSessionStartResponse(
        session_id=session_id,
        stream_url=f"/api/v1/live/{session_id}/stream",
        state_url=f"/api/v1/live/{session_id}/state",
        video_url=f"/api/v1/video/samples/{video_id}",
        processed_video_url=f"/api/v1/live/{session_id}/processed-video",
        total_frames=total_frames,
        message=f"Live exam started for {video_id} session {session_id}",
    )


@router.get("/{session_id}/processed-video", summary="Get the fully annotated analysis video")
async def get_processed_video(session_id: str):
    require_safe_id(session_id, "session_id")
    sess = _get_live_session(session_id)
    if sess is None:
        # Finished sessions are pruned from memory; their video stays on disk.
        path = PROCESSED_DIR / f"{session_id}.mp4"
        if is_within(path, PROCESSED_DIR) and path.is_file():
            return FileResponse(path.resolve(), media_type="video/mp4", filename=f"exam-analysis-{session_id}.mp4")
        raise HTTPException(status_code=404, detail="Session not found")
    if not sess.get("processed_video_ready"):
        if sess.get("state") == "error":
            raise HTTPException(status_code=409, detail=sess.get("error") or "Annotated video could not be created")
        raise HTTPException(status_code=425, detail="Annotated video is not ready yet")
    path = Path(sess["processed_video_path"])
    if not is_within(path, PROCESSED_DIR) or not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated video is unavailable")
    return FileResponse(path.resolve(), media_type="video/mp4", filename=f"exam-analysis-{session_id}.mp4")


@router.get("/{session_id}/stream", summary="Live MJPEG stream (annotated, real boxes)")
async def live_stream(session_id: str):
    sess = _require_session(session_id)
    gen = mjpeg_stream(sess["hub"], lambda: _get_live_session(session_id) is not None)
    return StreamingResponse(gen, media_type="multipart/x-mixed-replace; boundary=frame")


def _snapshot(session_id: str) -> dict:
    with live_lock:
        sess = live_sessions.get(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        return {k: v for k, v in sess.items() if k not in ("hub", "thread")}


@router.get("/{session_id}/state", response_model=LiveAIState, summary="Get current lightweight AI state")
async def get_live_state(session_id: str):
    require_safe_id(session_id, "session_id")
    sess = _snapshot(session_id)
    return LiveAIState(
        frame_id=int(sess.get("frame_id", 0)),
        timestamp=float(sess.get("timestamp", 0.0)),
        fps=float(sess.get("fps", 0.0)),
        processing_fps=float(sess.get("processing_fps", 0.0)),
        students=[StudentTrackState(**s) for s in sess.get("students", [])],
        violations=[ViolationEvent(**v) for v in sess.get("violations", [])],
        video_width=int(sess.get("video_width", 0)),
        video_height=int(sess.get("video_height", 0)),
        processing_latency_ms=float(sess.get("processing_latency_ms", 0.0)),
    )


@router.get("/{session_id}/status", response_model=LiveSessionStatus, summary="Get live session status")
async def live_status(session_id: str):
    require_safe_id(session_id, "session_id")
    prune_finished_sessions(live_sessions, live_lock)
    sess = _snapshot(session_id)
    return LiveSessionStatus(
        session_id=session_id,
        video_id=str(sess.get("video_id", "")),
        state=str(sess.get("state", "running" if sess.get("running") else "stopped")),
        frame_id=int(sess.get("frame_id", 0)),
        timestamp=float(sess.get("timestamp", 0.0)),
        fps=float(sess.get("fps", 0.0)),
        end_to_end_fps=float(sess.get("end_to_end_fps", 0.0)),
        processing_fps=float(sess.get("processing_fps", 0.0)),
        students=[StudentTrackState(**s) for s in sess.get("students", [])],
        violations=[ViolationEvent(**v) for v in sess.get("violations", [])],
        video_width=int(sess.get("video_width", 0)),
        video_height=int(sess.get("video_height", 0)),
        processing_latency_ms=float(sess.get("processing_latency_ms", 0.0)),
        frames_processed=int(sess.get("frames_processed", 0)),
        total_frames=sess.get("total_frames"),
    )


@router.delete("/{session_id}", summary="Stop live exam session")
async def stop_live(session_id: str):
    require_safe_id(session_id, "session_id")
    with live_lock:
        sess = live_sessions.get(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        state = str(sess.get("state", ""))
        if state not in ("completed", "error", "stopped"):
            sess["running"] = False
            sess["state"] = "stopping"
            state = "stopping"
    return {"message": f"Session {session_id} {state}", "state": state}
