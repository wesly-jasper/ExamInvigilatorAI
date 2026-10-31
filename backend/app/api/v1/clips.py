"""
Clips API - run the detector/tracker over a stored clip without the full
live pipeline (annotated preview + optional synthetic demo violation), and
browse evidence saved on disk.
"""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.ai.detector.manager import DetectionManager
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.api.v1.video import resolve_video_path
from app.config.settings import PROJECT_ROOT, settings
from app.core.logger import app_logger
from app.core.validation import is_safe_id, is_within, require_safe_id, to_safe_id
from app.services.evidence_manager import EvidenceManager
from app.services.rule_engine import EventStatus, MalpracticeEvent, Severity
from app.services.runtime import (
    FrameHub,
    get_shared_detector,
    mjpeg_stream,
    prune_finished_sessions,
    session_slots,
)
from app.services.violation_service import violation_service

router = APIRouter(prefix="/clips", tags=["Clips"])

SAMPLE_DIR = PROJECT_ROOT / "sample_clips"
MAX_CLIP_FRAMES = 500
# The preview is written here and renamed into place once complete.
PARTIAL_PREVIEW_NAME = "preview_annotated.partial.mp4"

# session_id -> {hub, running, completed, frames_processed, violations_created, ...}
live_sessions: dict[str, dict] = {}
live_lock = threading.Lock()


def _get_live_session(session_id: str):
    with live_lock:
        return live_sessions.get(session_id)


def _evidence_root() -> Path:
    return Path(violation_service.base_dir).resolve()


def _resolve_clip(clip_name: str) -> Path:
    clip_name = (clip_name or "").strip()
    stem = clip_name[:-4] if clip_name.lower().endswith(".mp4") else clip_name
    # Listed names may contain spaces; they resolve through the same sanitized ID as /video/samples.
    clip_path = resolve_video_path(stem if is_safe_id(stem) else require_safe_id(to_safe_id(stem), "clip_name"))
    if clip_path is None:
        raise HTTPException(status_code=404, detail=f"Clip not found: {clip_name}")
    return clip_path


def _session_id_in_use(session_id: str) -> bool:
    """True if a clip or live-exam session already uses this ID (running or kept in memory)."""
    from app.api.v1 import live as live_api

    with live_lock:
        if session_id in live_sessions:
            return True
    with live_api.live_lock:
        if session_id in live_api.live_sessions:
            return True
    return session_slots.is_held(session_id)


def _new_session_id(requested: Optional[str], prefix: str, stem: str) -> str:
    if requested:
        return require_safe_id(requested, "session_id")
    return f"{prefix}_{stem[:40]}_{uuid.uuid4().hex[:6]}"


class ClipInfo(BaseModel):
    name: str
    path: str
    size_mb: float | None = None
    exists: bool


class ProcessRequest(BaseModel):
    clip_name: str
    session_id: Optional[str] = None
    max_frames: int = 80
    create_synthetic_violation: bool = False


class ProcessResponse(BaseModel):
    clip_name: str
    session_id: str
    frames_processed: int
    detections_avg: float | None = None
    tracks_avg: float | None = None
    buffer_size: int
    violations_created: list[str]
    preview_url: str | None = None
    message: str


class LiveStartRequest(BaseModel):
    clip_name: str
    session_id: Optional[str] = None
    max_frames: int = 200
    create_synthetic_violation: bool = False


class LiveStartResponse(BaseModel):
    session_id: str
    clip_name: str
    stream_url: str
    preview_url: str
    status_url: str
    message: str


@router.get("", response_model=list[ClipInfo], summary="List available clips")
def list_clips():
    if not SAMPLE_DIR.is_dir():
        return []
    clips = []
    for p in sorted(SAMPLE_DIR.glob("*.mp4")):
        try:
            size_mb = round(p.stat().st_size / (1024 * 1024), 2)
        except OSError as exc:
            app_logger.warning(f"Could not stat clip {p.name}: {exc}")
            size_mb = None
        clips.append(ClipInfo(name=p.name, path=f"sample_clips/{p.name}", size_mb=size_mb, exists=True))
    return clips


@router.get("/preview/{session_id}", summary="Get annotated preview video")
def get_preview(session_id: str):
    require_safe_id(session_id, "session_id")
    base = _evidence_root()
    target = base / session_id / "preview_annotated.mp4"
    if not is_within(target, base):
        raise HTTPException(status_code=404, detail="Preview not found")
    if not target.is_file():
        if (base / session_id / PARTIAL_PREVIEW_NAME).is_file():
            raise HTTPException(status_code=425, detail="Preview is still being written")
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path=str(target.resolve()), media_type="video/mp4", filename="preview_annotated.mp4")


# ----------------------------------------------------------------------
# Shared clip pipeline
# ----------------------------------------------------------------------
def _draw_annotations(image, tracks, dets, malpractice: bool):
    annotated = image.copy()
    for t in tracks:
        try:
            state = t.state.name if hasattr(t.state, "name") else str(t.state).upper()
            color = (0, 255, 0) if state == "CONFIRMED" else (0, 255, 255) if state == "TENTATIVE" else (0, 0, 255)
            box = t.motion.bbox
            p1, p2 = (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2))
            cv2.rectangle(annotated, p1, p2, color, 2)
            cv2.putText(annotated, f"ID:{t.track_id}", (p1[0], max(0, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        except Exception as exc:
            app_logger.debug(f"Track draw failed: {exc}")
    for det in dets:
        metadata = getattr(det, "metadata", None)
        kpts = metadata.get("keypoints") if isinstance(metadata, dict) else None
        if kpts is None:
            continue
        for idx in range(min(11, len(kpts))):
            x, y, c = kpts[idx][:3]
            if c > 0.3:
                cv2.circle(annotated, (int(x), int(y)), 4, (255, 255, 255), -1)
                cv2.circle(annotated, (int(x), int(y)), 2, (0, 165, 255), -1)
    if malpractice:
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
        cv2.putText(annotated, "MALPRACTICE DETECTED", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return annotated


def _run_clip_pipeline(
    clip_path: Path,
    clip_name: str,
    session_id: str,
    max_frames: int,
    should_continue: Callable[[], bool],
    on_frame: Optional[Callable[[object, int], None]] = None,
    create_synthetic: bool = False,
    is_malpractice: Callable[[], bool] = lambda: False,
) -> dict:
    """Detect + track up to max_frames, write the annotated preview, optionally a synthetic event."""
    video = VideoManager(OpenCVCapture(str(clip_path)), source_id=clip_name)
    detector = DetectionManager(get_shared_detector())
    tracker = TrackingManager()
    preview_dir = _evidence_root() / session_id
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_path = preview_dir / "preview_annotated.mp4"
    partial_path = preview_dir / PARTIAL_PREVIEW_NAME
    result = {"frames": 0, "dets": 0, "tracks": 0, "violations": [], "buffer_size": 0,
              "preview_path": preview_path, "error": None}
    if not video.start():
        result["error"] = "Failed to open video"
        return result
    writer = None
    size = None
    try:
        detector.start()
        idle_deadline = time.monotonic() + 10.0
        while result["frames"] < max_frames and should_continue():
            f = video.read()
            if f is None:
                if not video.is_running():
                    # Drain anything queued after the capture thread ended.
                    f = video.read()
                    if f is None:
                        break
                elif time.monotonic() > idle_deadline:
                    break
                else:
                    time.sleep(0.005)
                    continue
            idle_deadline = time.monotonic() + 10.0
            dets = detector.detect(f)
            tracks = tracker.update(dets, frame=f)
            result["frames"] += 1
            result["dets"] += len(dets)
            result["tracks"] += len(tracks)
            try:
                if writer is None:
                    h, w = f.image.shape[:2]
                    size = (w - (w % 2), h - (h % 2))
                    fps = float(getattr(f, "fps", 25.0) or 25.0)
                    fps = fps if 1 <= fps <= 120 else 25.0
                    for codec in ("avc1", "mp4v"):
                        writer = cv2.VideoWriter(str(partial_path), cv2.VideoWriter_fourcc(*codec), fps, size)
                        if writer.isOpened():
                            break
                        writer.release()
                        writer = None
                annotated = _draw_annotations(f.image, tracks, dets, is_malpractice())
                if annotated.shape[1] != size[0] or annotated.shape[0] != size[1]:
                    annotated = cv2.resize(annotated, size)
                if writer is not None:
                    writer.write(annotated)
                if on_frame is not None:
                    on_frame(annotated, result["frames"])
            except Exception as exc:
                app_logger.warning(f"Preview frame draw failed: {exc}")
        result["buffer_size"] = video.evidence_buffer.size()
        if create_synthetic and result["frames"] > 0:
            result["violations"] = _create_synthetic_violations(video, tracker, clip_name, session_id)
    finally:
        if writer is not None:
            writer.release()
            try:
                os.replace(partial_path, preview_path)
            except OSError as exc:
                app_logger.warning(f"Could not publish preview for {session_id}: {exc}")
        video.stop()
        detector.stop()
    return result


def _create_synthetic_violations(video, tracker, clip_name: str, session_id: str) -> list[str]:
    """Demo-only: one synthetic ended event built from real buffered frames."""
    created: list[str] = []
    all_buf = video.evidence_buffer.get_all()
    if len(all_buf) < 20:
        app_logger.warning(f"Buffer too small for synthetic violation: {len(all_buf)}")
        return created
    mid = len(all_buf) // 2
    ev_start = float(all_buf[mid].timestamp)
    student_id = 1
    confirmed = [t for t in tracker.tracks if t.state.name == "CONFIRMED"]
    if confirmed:
        student_id = int(confirmed[0].track_id)
    elif tracker.tracks:
        student_id = int(tracker.tracks[0].track_id)
    ev = MalpracticeEvent(
        event_id=str(uuid.uuid4()),
        rule_id="SUSPICIOUS_MOVEMENT",
        student_id=student_id,
        event_type="SUSPICIOUS_MOVEMENT",
        severity=Severity.MEDIUM,
        timestamp=ev_start + 1.0,
        frame_number=int(all_buf[mid].frame_id + 25),
        confidence=0.89,
        status=EventStatus.ENDED,
        evidence={"reason": f"Clip test {clip_name} synthetic", "synthetic": True},
        start_frame=int(all_buf[mid].frame_id),
        end_frame=int(all_buf[mid].frame_id + 25),
        duration=1.0,
        event_start=ev_start,
        event_end=ev_start + 1.0,
    )
    violation_service.upsert_event(ev, session_id=session_id)
    created.append(ev.event_id)
    try:
        EvidenceManager(video.evidence_buffer, wait_timeout_seconds=1.0).create_evidence(
            ev, session_id=session_id, source_id=clip_name, wait_for_post=False
        )
    except Exception as exc:
        app_logger.exception(f"Synthetic evidence failed for {clip_name}: {exc}")
    return created


# ----------------------------------------------------------------------
# Live clip streaming
# ----------------------------------------------------------------------
def _clip_live_worker(clip_path: Path, session_id: str, max_frames: int, clip_name: str, synthetic: bool):
    sess = _get_live_session(session_id)
    if not sess:
        session_slots.release(session_id)
        return
    hub: FrameHub = sess["hub"]

    def on_frame(annotated, count):
        with live_lock:
            sess["frames_processed"] = count
        disp = annotated
        if disp.shape[1] > 960:
            scale = 960 / disp.shape[1]
            disp = cv2.resize(disp, (960, int(disp.shape[0] * scale)))
        ok, jpeg = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            hub.publish(jpeg.tobytes())

    try:
        result = _run_clip_pipeline(
            clip_path, clip_name, session_id, max_frames,
            should_continue=lambda: bool(sess.get("running", False)),
            on_frame=on_frame,
            create_synthetic=synthetic,
            is_malpractice=lambda: bool(sess.get("violations_created")),
        )
        with live_lock:
            sess["violations_created"].extend(result["violations"])
            sess["error"] = result["error"]
            if result["preview_path"].is_file():
                sess["preview_path"] = str(result["preview_path"])
    except Exception as exc:
        app_logger.exception(f"Clip live worker failed: {exc}")
        with live_lock:
            sess["error"] = str(exc)
    finally:
        hub.close()
        session_slots.release(session_id)
        with live_lock:
            sess["running"] = False
            sess["completed"] = True
            sess["finished_at"] = time.monotonic()


@router.post("/live/start", response_model=LiveStartResponse, summary="Start live streaming clip")
def start_live(req: LiveStartRequest):
    prune_finished_sessions(live_sessions, live_lock)
    clip_path = _resolve_clip(req.clip_name)
    session_id = _new_session_id(req.session_id, "live", clip_path.stem)
    max_frames = max(1, min(int(req.max_frames), MAX_CLIP_FRAMES))
    with live_lock:
        if session_id in live_sessions or session_slots.is_held(session_id):
            raise HTTPException(status_code=409, detail="Session already exists")
        if not session_slots.try_acquire(session_id):
            raise HTTPException(status_code=429, detail=f"Too many concurrent sessions (max {settings.MAX_CONCURRENT_SESSIONS})")
        live_sessions[session_id] = {
            "hub": FrameHub(),
            "running": True,
            "completed": False,
            "frames_processed": 0,
            "violations_created": [],
            "clip_name": clip_path.name,
            "preview_path": None,
            "error": None,
            "finished_at": None,
        }
    violation_service.schedule_cleanup()
    t = threading.Thread(
        target=_clip_live_worker,
        args=(clip_path, session_id, max_frames, clip_path.name, req.create_synthetic_violation),
        daemon=True,
    )
    t.start()
    return LiveStartResponse(
        session_id=session_id,
        clip_name=clip_path.name,
        stream_url=f"/api/v1/clips/live/{session_id}/stream",
        preview_url=f"/api/v1/clips/preview/{session_id}",
        status_url=f"/api/v1/clips/live/{session_id}/status",
        message=f"Live streaming {clip_path.name} session {session_id}",
    )


@router.get("/live/{session_id}/stream", summary="Live MJPEG stream")
async def live_stream(session_id: str):
    require_safe_id(session_id, "session_id")
    sess = _get_live_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    gen = mjpeg_stream(sess["hub"], lambda: _get_live_session(session_id) is not None)
    return StreamingResponse(gen, media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/live/{session_id}/status", summary="Live status")
def live_status(session_id: str):
    require_safe_id(session_id, "session_id")
    prune_finished_sessions(live_sessions, live_lock)
    sess = _get_live_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    with live_lock:
        return {
            "session_id": session_id,
            "clip_name": sess.get("clip_name"),
            "running": sess.get("running", False),
            "completed": sess.get("completed", False),
            "frames_processed": sess.get("frames_processed", 0),
            "violations_created": list(sess.get("violations_created", [])),
            "preview_url": f"/api/v1/clips/preview/{session_id}" if sess.get("preview_path") else None,
            "error": sess.get("error"),
        }


@router.delete("/live/{session_id}", summary="Stop live session")
def stop_live(session_id: str):
    require_safe_id(session_id, "session_id")
    with live_lock:
        sess = live_sessions.get(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found")
        sess["running"] = False
    return {"message": f"Session {session_id} stopping"}


@router.post("/process", response_model=ProcessResponse, summary="Process clip and generate evidence")
def process_clip(req: ProcessRequest):
    # Plain `def`: FastAPI runs this blocking YOLO work in its threadpool.
    clip_path = _resolve_clip(req.clip_name)
    session_id = _new_session_id(req.session_id, "clip", clip_path.stem)
    max_frames = max(1, min(int(req.max_frames), MAX_CLIP_FRAMES))
    if _session_id_in_use(session_id):
        raise HTTPException(status_code=409, detail="Session already exists")
    if not session_slots.try_acquire(session_id):
        raise HTTPException(status_code=429, detail=f"Too many concurrent sessions (max {settings.MAX_CONCURRENT_SESSIONS})")
    try:
        result = _run_clip_pipeline(
            clip_path, clip_path.name, session_id, max_frames,
            should_continue=lambda: True,
            create_synthetic=req.create_synthetic_violation,
        )
    finally:
        session_slots.release(session_id)
    if result["error"]:
        raise HTTPException(status_code=500, detail=result["error"])
    frames_ok = result["frames"]
    if frames_ok == 0:
        raise HTTPException(status_code=500, detail="No frames processed (video read failed)")
    preview = result["preview_path"]
    preview_url = f"/api/v1/clips/preview/{session_id}" if preview.is_file() and preview.stat().st_size > 0 else None
    return ProcessResponse(
        clip_name=clip_path.name,
        session_id=session_id,
        frames_processed=frames_ok,
        detections_avg=round(result["dets"] / frames_ok, 1),
        tracks_avg=round(result["tracks"] / frames_ok, 1),
        buffer_size=result["buffer_size"],
        violations_created=result["violations"],
        preview_url=preview_url,
        message=f"Processed {frames_ok} frames from {clip_path.name}, created {len(result['violations'])} violation(s) in session {session_id}",
    )


# ----------------------------------------------------------------------
# Evidence history (cached by directory mtime)
# ----------------------------------------------------------------------
_history_cache: dict[str, tuple[float, dict]] = {}
_history_lock = threading.Lock()
_PATH_KEYS = ("original_evidence_path", "annotated_evidence_path")


def _sanitize_metadata(metadata: Optional[dict], base: Path) -> Optional[dict]:
    """Never return absolute server paths (legacy metadata stored them)."""
    if not isinstance(metadata, dict):
        return None
    clean = dict(metadata)
    for key in _PATH_KEYS:
        value = clean.get(key)
        if isinstance(value, str) and Path(value).is_absolute():
            p = Path(value)
            try:
                clean[key] = p.resolve().relative_to(base).as_posix()
            except (ValueError, OSError):
                clean[key] = p.name
    return clean


def _history_item(session_dir: Path, event_dir: Path, base: Path) -> Optional[dict]:
    video_path = event_dir / "original_evidence.mp4"
    metadata_path = event_dir / "metadata.json"
    video_exists = video_path.is_file()
    metadata_exists = metadata_path.is_file()
    if not video_exists and not metadata_exists:
        return None
    metadata = None
    if metadata_exists:
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            metadata = _sanitize_metadata(loaded, base)
        except (OSError, ValueError) as exc:
            app_logger.warning(f"Unreadable evidence metadata {session_dir.name}/{event_dir.name}: {exc}")
    try:
        modified_at = max(p.stat().st_mtime for p in (video_path, metadata_path) if p.is_file())
        created_at = datetime.fromtimestamp(modified_at, tz=timezone.utc).isoformat()
    except (OSError, ValueError):
        modified_at, created_at = 0.0, None
    return {
        "event_id": event_dir.name,
        "session_id": session_dir.name,
        "video_exists": video_exists,
        "metadata_exists": metadata_exists,
        "video_url": f"/api/v1/clips/history/{session_dir.name}/{event_dir.name}/video" if video_exists else None,
        "metadata": metadata,
        "created_at": created_at,
        "_sort_time": modified_at,
    }


@router.get("/history")
def list_historical_evidence(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """List evidence clips saved on disk, including older unregistered events."""
    base = _evidence_root()
    if not base.is_dir():
        return {"items": [], "total": 0, "limit": limit, "offset": offset}
    try:
        session_dirs = [p for p in base.iterdir() if p.is_dir() and is_safe_id(p.name)]
    except OSError:
        raise HTTPException(status_code=500, detail="Unable to scan evidence storage")

    items = []
    seen: set[str] = set()
    with _history_lock:
        for session_dir in session_dirs:
            try:
                event_dirs = [p for p in session_dir.iterdir() if p.is_dir() and is_safe_id(p.name)]
            except OSError:
                continue
            for event_dir in event_dirs:
                key = str(event_dir)
                seen.add(key)
                try:
                    mtime = event_dir.stat().st_mtime
                except OSError:
                    continue
                cached = _history_cache.get(key)
                if cached is not None and cached[0] == mtime:
                    item = cached[1]
                else:
                    item = _history_item(session_dir, event_dir, base)
                    _history_cache[key] = (mtime, item)
                if item is not None:
                    items.append(item)
        for stale in set(_history_cache) - seen:
            _history_cache.pop(stale, None)

    items.sort(key=lambda item: (item["_sort_time"], item["event_id"]), reverse=True)
    page = [{k: v for k, v in item.items() if k != "_sort_time"} for item in items[offset: offset + limit]]
    return {"items": page, "total": len(items), "limit": limit, "offset": offset}


@router.get("/history/{session_id}/{event_id}/video")
def get_historical_evidence_video(session_id: str, event_id: str):
    """Serve a saved evidence video without requiring a database event."""
    require_safe_id(session_id, "session_id")
    require_safe_id(event_id, "event_id")
    base = _evidence_root()
    video_path = base / session_id / event_id / "original_evidence.mp4"
    if not is_within(video_path, base):
        raise HTTPException(status_code=400, detail="Invalid evidence path")
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Evidence video not found")
    return FileResponse(
        path=video_path.resolve(),
        media_type="video/mp4",
        filename="evidence.mp4",
        content_disposition_type="inline",
        headers={"Cache-Control": "no-cache"},
    )
