"""
Evidence Manager - converts a MalpracticeEvent into original_evidence.mp4 +
metadata.json using frames from the RollingOriginalBuffer.

Video encoding: if ffmpeg is available (on PATH, or the binary bundled with the
``imageio-ffmpeg`` package) raw frames are piped into it and encoded as H.264 (yuv420p,
faststart) so browsers can play it. Otherwise OpenCV writes the mp4 directly,
trying ``avc1`` first and falling back to ``mp4v``.
"""
import json
import multiprocessing
import os
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
from loguru import logger

from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.config.settings import resolve_project_path, settings
from app.core.validation import is_safe_id
from app.services.rule_engine import MalpracticeEvent, get_event_interval

# Backward-compatible name used across the codebase.
_get_event_interval = get_event_interval

# One lock shared by every EvidenceManager instance (each evidence thread
# builds its own manager, so a per-instance lock would protect nothing).
_EVIDENCE_LOCK = threading.RLock()
# Cap concurrent clip encodes so evidence jobs do not starve live analysis.
_ENCODE_SLOT = threading.Semaphore(2)
EVIDENCE_DECODE_WORKERS = 3


def _frame_shape(frame) -> tuple:
    shape = getattr(frame, "shape", None)
    return tuple(shape) if shape is not None else tuple(frame.image.shape)


def _build_student_crop_windows(frames, student_id: int, padding_ratio: float):
    """Fixed-size, padded crop window centered on the student's box per frame."""
    boxes = []
    for frame in frames:
        student_boxes = (getattr(frame, "metadata", None) or {}).get("student_boxes", {})
        box = student_boxes.get(str(student_id), student_boxes.get(student_id)) if isinstance(student_boxes, dict) else None
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                x1, y1, x2, y2 = (float(value) for value in box)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
                    continue
            except (TypeError, ValueError):
                pass
        boxes.append(None)

    available = [box for box in boxes if box is not None]
    if not available or not frames:
        return None

    padding_ratio = min(max(float(padding_ratio), 0.0), 1.0)
    first_h, first_w = _frame_shape(frames[0])[:2]
    crop_w = min(first_w, max(2, int(round(max(b[2] - b[0] for b in available) * (1 + 2 * padding_ratio)))))
    crop_h = min(first_h, max(2, int(round(max(b[3] - b[1] for b in available) * (1 + 2 * padding_ratio)))))
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2

    known = [idx for idx, b in enumerate(boxes) if b is not None]
    windows = []
    for index, frame in enumerate(frames):
        h, w = _frame_shape(frame)[:2]
        box = boxes[index]
        if box is None:
            box = boxes[min(known, key=lambda idx: abs(idx - index))]
        x1, y1, x2, y2 = box
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        frame_crop_w = min(crop_w, w - (w % 2))
        frame_crop_h = min(crop_h, h - (h % 2))
        left = max(0, min(w - frame_crop_w, int(round(center_x - frame_crop_w / 2))))
        top = max(0, min(h - frame_crop_h, int(round(center_y - frame_crop_h / 2))))
        windows.append((left, top, left + frame_crop_w, top + frame_crop_h))
    return windows


def _output_plan(timestamps: list, fps: float) -> list:
    """Source index for each output frame of a constant-fps timeline (nearest frame)."""
    count = max(1, int(round((timestamps[-1] - timestamps[0]) * fps)) + 1)
    plan = []
    source_index = 0
    for output_index in range(count):
        target = timestamps[0] + output_index / fps
        while source_index + 1 < len(timestamps) and abs(timestamps[source_index + 1] - target) < abs(timestamps[source_index] - target):
            source_index += 1
        plan.append(source_index)
    return plan


def _prepare_output_frame(img: np.ndarray, window, width: int, height: int) -> np.ndarray:
    if window is not None:
        x1, y1, x2, y2 = window
        img = img[y1:y2, x1:x2]
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height))
    return np.ascontiguousarray(img)


def _iter_output_frames(frames, crop_windows, fps: float, width: int, height: int) -> Iterator[np.ndarray]:
    """Resample source frames onto a constant-fps timeline (nearest frame)."""
    plan = _output_plan([float(fr.timestamp) for fr in frames], fps)

    def prepare(index: int) -> np.ndarray:
        window = crop_windows[index] if crop_windows is not None else None
        return _prepare_output_frame(frames[index].image, window, width, height)

    # Full-resolution JPEG decoding dominates clip cost; OpenCV releases the GIL,
    # so decode unique source frames in parallel, in bounded chunks.
    unique = list(dict.fromkeys(plan))
    position = {index: i for i, index in enumerate(unique)}
    chunk = 32
    with ThreadPoolExecutor(max_workers=EVIDENCE_DECODE_WORKERS) as pool:
        prepared: dict[int, np.ndarray] = {}
        next_chunk = 0
        for index in plan:
            if index not in prepared:
                prepared.clear()
                start = position[index]
                next_chunk = start + chunk
                batch = unique[start:next_chunk]
                prepared.update(zip(batch, pool.map(prepare, batch)))
            yield prepared[index]


def _validate_video(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        return bool(cap.isOpened()) and bool(cap.read()[0])
    finally:
        cap.release()


def _write_with_opencv(path: Path, frames_iter, fps: float, size: tuple) -> tuple[str, int]:
    last_error = None
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if not writer.isOpened():
            writer.release()
            last_error = f"OpenCV could not open a {codec} writer"
            continue
        count = 0
        try:
            for img in frames_iter():
                writer.write(img)
                count += 1
        finally:
            writer.release()
        if _validate_video(path):
            return codec, count
        last_error = f"{codec} output failed validation"
        path.unlink(missing_ok=True)
    raise RuntimeError(last_error or "No usable OpenCV mp4 codec")


def find_ffmpeg() -> str | None:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# Background encodes must not starve live analysis of CPU.
FFMPEG_ENCODE_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-threads", "2"]
FFMPEG_CREATIONFLAGS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def _tmp_video_path(output: Path) -> Path:
    return output.with_name(f"_tmp_{uuid.uuid4().hex[:8]}_{output.name}")


def _start_ffmpeg(ffmpeg_path: str, tmp_mp4: Path, fps: float, size: tuple) -> subprocess.Popen:
    width, height = size
    command = [
        ffmpeg_path, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", *FFMPEG_ENCODE_ARGS, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
    ]
    return subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        creationflags=FFMPEG_CREATIONFLAGS,
    )


def encode_evidence_video(output: Path, frames_iter, fps: float, size: tuple) -> tuple[str, int]:
    """
    Write frames to ``output`` (mp4). ``frames_iter`` is a zero-arg callable
    returning a fresh iterator. Returns (codec_description, frame_count).
    """
    tmp_mp4 = _tmp_video_path(output)
    ffmpeg_path = find_ffmpeg()
    try:
        if ffmpeg_path:
            # Pipe raw BGR frames straight into ffmpeg (no intermediate file).
            try:
                proc = _start_ffmpeg(ffmpeg_path, tmp_mp4, fps, size)
                try:
                    count = 0
                    try:
                        for img in frames_iter():
                            proc.stdin.write(img.tobytes())
                            count += 1
                    except BrokenPipeError:
                        pass
                    _, stderr = proc.communicate(timeout=300)
                finally:
                    # Never leave ffmpeg running (timeout, frame iterator error, ...).
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                if proc.returncode == 0 and _validate_video(tmp_mp4):
                    os.replace(tmp_mp4, output)
                    return "h264(ffmpeg)", count
                logger.warning(f"ffmpeg encode failed, falling back to OpenCV: {stderr.decode(errors='replace').strip()[:300]}")
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning(f"ffmpeg path failed, falling back to OpenCV: {exc}")
        codec, count = _write_with_opencv(tmp_mp4, frames_iter, fps, size)
        os.replace(tmp_mp4, output)
        return codec, count
    finally:
        tmp_mp4.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Out-of-process clip encoding (live sessions)
# ----------------------------------------------------------------------
# A busy live session ends many incidents whose evidence windows overlap; their
# decode + x264 load on every core roughly halved live analysis throughput (the
# GIL was not the bottleneck). Live clips are therefore encoded in one worker
# process at below-normal priority, fenced onto a few CPUs, and clips queued
# together share a single decode of each source frame. The parent still selects
# frames, writes metadata.json and the DB.
_ENCODE_POOL_WORKERS = 1
_SUBPROCESS_DECODE_WORKERS = int(settings.EVIDENCE_ENCODE_DECODE_THREADS)
_ENCODE_CPU_COUNT = int(settings.EVIDENCE_ENCODE_CPUS)
MAX_CLIPS_PER_BATCH = 8
_BATCH_DECODE_CHUNK = 16
_ENCODE_POOL: Optional[ProcessPoolExecutor] = None
_ENCODE_POOL_LOCK = threading.RLock()
_BATCH_COND = threading.Condition(_ENCODE_POOL_LOCK)
_PENDING_CLIPS: list = []
_BATCHES_IN_FLIGHT = 0
_DISPATCHER: Optional[threading.Thread] = None
# Set by shutdown so a straggling evidence thread cannot respawn workers during
# interpreter exit; warm_encode_pool (a new live session) clears it.
_ENCODE_POOL_CLOSED = False


class _EncodePoolUnavailable(Exception):
    """The worker pool could not run the job (shut down or crashed)."""


class _PayloadFrame:
    """Minimal frame for _iter_output_frames inside an encode worker."""

    __slots__ = ("timestamp", "_kind", "_data")

    def __init__(self, timestamp: float, kind: str, data):
        self.timestamp = timestamp
        self._kind = kind
        self._data = data

    @property
    def image(self) -> np.ndarray:
        if self._kind == "raw":
            return self._data
        return cv2.imdecode(np.frombuffer(self._data, dtype=np.uint8), cv2.IMREAD_COLOR)


def _encode_worker_init(decode_workers: int = EVIDENCE_DECODE_WORKERS, cpu_count: int = 0) -> None:
    """Run the encode worker below normal priority, fenced onto ``cpu_count`` CPUs."""
    global EVIDENCE_DECODE_WORKERS
    EVIDENCE_DECODE_WORKERS = max(1, int(decode_workers))
    try:
        if os.name == "nt":
            _kernel32().SetPriorityClass(_CURRENT_PROCESS, 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass
    _pin_to_last_cpus(cpu_count)


# Pseudo-handle for the calling process; ctypes must pass it as a pointer-sized HANDLE.
_CURRENT_PROCESS = -1


def _kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    return kernel32


def _pin_to_last_cpus(count: int) -> None:
    """
    Confine this process (and the ffmpeg encoders it starts, which inherit the
    mask) to the last ``count`` logical CPUs. Priority alone does not protect
    analysis: encoders on sibling hyper-threads and lower all-core boost clocks
    still slow it down, so encoding is fenced onto a few cores instead.
    """
    total = os.cpu_count() or 1
    if count <= 0 or count >= total:
        return
    cpus = list(range(total - count, total))
    try:
        if os.name == "nt":
            if not _kernel32().SetProcessAffinityMask(_CURRENT_PROCESS, sum(1 << cpu for cpu in cpus)):
                raise OSError("SetProcessAffinityMask failed")
        else:
            os.sched_setaffinity(0, cpus)
    except Exception as exc:
        logger.warning(f"Could not set evidence encoder CPU affinity: {exc}")


def _encode_worker_ping() -> bool:
    return True


def _encode_clip_job(output: str, payload: list, crop_windows, fps: float, width: int, height: int) -> tuple[str, int]:
    """Encode one clip: same frame pipeline and encoder as in-process."""
    frames = [_PayloadFrame(ts, kind, data) for ts, kind, data in payload]
    return encode_evidence_video(
        Path(output),
        lambda: _iter_output_frames(frames, crop_windows, fps, width, height),
        fps,
        (width, height),
    )


def _encode_clips_shared_decode(frames: list, jobs: list, ffmpeg_path: str) -> list:
    """
    Feed several ffmpeg encodes from one decode per source frame. Output frames
    and ffmpeg arguments match encode_evidence_video exactly; a clip whose stream
    fails gets None and is redone on its own (with the OpenCV fallback).
    """
    streams = []
    results: list = [None] * len(jobs)
    try:
        for output, indices, crop_windows, fps, width, height in jobs:
            plan = _output_plan([frames[i][0] for i in indices], fps)
            steps = [(indices[p], crop_windows[p] if crop_windows is not None else None) for p in plan]
            out_path = Path(output)
            stream = {"output": out_path, "tmp": _tmp_video_path(out_path), "steps": steps, "pos": 0,
                      "count": 0, "size": (width, height), "proc": None, "failed": False}
            streams.append(stream)
            try:
                stream["proc"] = _start_ffmpeg(ffmpeg_path, stream["tmp"], fps, (width, height))
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning(f"ffmpeg path failed for batched clip: {exc}")
        live = [s for s in streams if s["proc"] is not None]
        needed = sorted({index for s in live for index, _ in s["steps"]})
        with ThreadPoolExecutor(max_workers=EVIDENCE_DECODE_WORKERS) as pool:
            for start in range(0, len(needed), _BATCH_DECODE_CHUNK):
                batch = needed[start:start + _BATCH_DECODE_CHUNK]
                decoded = pool.map(lambda index: _PayloadFrame(*frames[index]).image, batch)
                for index, img in zip(batch, decoded):
                    for s in live:
                        steps = s["steps"]
                        # Each plan is non-decreasing in source order, like `needed`.
                        while s["pos"] < len(steps) and steps[s["pos"]][0] == index:
                            if not s["failed"]:
                                out = _prepare_output_frame(img, steps[s["pos"]][1], *s["size"])
                                try:
                                    s["proc"].stdin.write(out.tobytes())
                                    s["count"] += 1
                                except (BrokenPipeError, OSError):
                                    s["failed"] = True
                            s["pos"] += 1
        for i, s in enumerate(streams):
            proc = s["proc"]
            if proc is None:
                continue
            _, stderr = proc.communicate(timeout=300)
            complete = not s["failed"] and s["pos"] == len(s["steps"])
            if proc.returncode == 0 and complete and _validate_video(s["tmp"]):
                os.replace(s["tmp"], s["output"])
                results[i] = ("ok", ("h264(ffmpeg)", s["count"]))
            else:
                logger.warning(
                    f"Batched ffmpeg encode failed, redoing clip alone: {stderr.decode(errors='replace').strip()[:300]}"
                )
    finally:
        for s in streams:
            proc = s["proc"]
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            s["tmp"].unlink(missing_ok=True)
    return results


def _encode_batch_job(frames: list, jobs: list) -> list:
    """
    Worker-process entry point. ``frames``: [(timestamp, kind, data)] in time
    order; ``jobs``: [(output, frame_indices, crop_windows, fps, width, height)].
    Returns ("ok", (codec, count)) or ("error", exception) per job.
    """
    results: list = [None] * len(jobs)
    ffmpeg_path = find_ffmpeg()
    if len(jobs) > 1 and ffmpeg_path:
        try:
            results = _encode_clips_shared_decode(frames, jobs, ffmpeg_path)
        except Exception as exc:
            logger.warning(f"Shared-decode clip batch failed, encoding clips one by one: {exc}")
            results = [None] * len(jobs)
    for i, (output, indices, crop_windows, fps, width, height) in enumerate(jobs):
        if results[i] is not None:
            continue
        try:
            payload = [frames[index] for index in indices]
            results[i] = ("ok", _encode_clip_job(output, payload, crop_windows, fps, width, height))
        except Exception as exc:
            results[i] = ("error", exc)
    return results


def _get_encode_pool() -> ProcessPoolExecutor:
    global _ENCODE_POOL
    with _ENCODE_POOL_LOCK:
        if _ENCODE_POOL_CLOSED:
            raise RuntimeError("evidence encode pool is shut down")
        if _ENCODE_POOL is None or getattr(_ENCODE_POOL, "_broken", False):
            _ENCODE_POOL = ProcessPoolExecutor(
                max_workers=_ENCODE_POOL_WORKERS,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_encode_worker_init,
                initargs=(_SUBPROCESS_DECODE_WORKERS, _ENCODE_CPU_COUNT),
            )
        return _ENCODE_POOL


def warm_encode_pool() -> None:
    """Start encode workers ahead of the first clip (non-blocking)."""
    global _ENCODE_POOL_CLOSED
    with _ENCODE_POOL_LOCK:
        _ENCODE_POOL_CLOSED = False
    try:
        pool = _get_encode_pool()
        for _ in range(_ENCODE_POOL_WORKERS):
            pool.submit(_encode_worker_ping)
    except Exception as exc:
        logger.warning(f"Could not start evidence encode workers: {exc}")


def shutdown_encode_pool(timeout: float = 10.0) -> None:
    """Wait up to ``timeout`` for running encodes, then terminate the workers."""
    global _ENCODE_POOL, _ENCODE_POOL_CLOSED
    with _BATCH_COND:
        pool, _ENCODE_POOL = _ENCODE_POOL, None
        _ENCODE_POOL_CLOSED = True
        _BATCH_COND.notify_all()  # the dispatcher fails queued clips and exits
    if pool is None:
        return
    processes = list((getattr(pool, "_processes", None) or {}).values())
    closer = threading.Thread(
        target=lambda: pool.shutdown(wait=True, cancel_futures=True), name="evidence-pool-shutdown", daemon=True,
    )
    closer.start()
    closer.join(timeout=max(0.0, timeout))
    if closer.is_alive():
        logger.warning("Evidence encode workers did not finish in time; terminating them")
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        closer.join(timeout=5.0)


def _build_batch(clips: list) -> tuple[list, list]:
    """Union the clips' source frames (each sent once) and index the jobs into it."""
    unique = {}
    for clip in clips:
        for frame in clip["frames"]:
            unique.setdefault(id(frame), frame)
    ordered = sorted(unique.values(), key=lambda f: (float(f.timestamp), f.frame_id, id(f)))
    position = {id(f): i for i, f in enumerate(ordered)}
    frames = [(float(f.timestamp), *f.payload()) for f in ordered]
    jobs = [
        (str(c["output"]), [position[id(f)] for f in c["frames"]], c["crop_windows"], c["fps"], c["width"], c["height"])
        for c in clips
    ]
    return frames, jobs


def _finish_batch(clips: list, future) -> None:
    global _BATCHES_IN_FLIGHT
    try:
        results = future.result()
    except BaseException as exc:  # worker crashed / pool shut down / cancelled
        results = [("error", _EncodePoolUnavailable(repr(exc)))] * len(clips)
    for clip, (status, value) in zip(clips, results):
        if status == "ok":
            clip["future"].set_result(value)
        else:
            clip["future"].set_exception(value)
    with _BATCH_COND:
        _BATCHES_IN_FLIGHT -= 1
        _BATCH_COND.notify_all()


def _dispatch_loop() -> None:
    """Send queued clips to the worker in batches, one batch per free worker."""
    global _BATCHES_IN_FLIGHT, _DISPATCHER
    while True:
        with _BATCH_COND:
            while not _ENCODE_POOL_CLOSED and (not _PENDING_CLIPS or _BATCHES_IN_FLIGHT >= _ENCODE_POOL_WORKERS):
                _BATCH_COND.wait()
            closed = _ENCODE_POOL_CLOSED
            if closed:
                clips = _PENDING_CLIPS[:]
                _PENDING_CLIPS.clear()
                _DISPATCHER = None
            else:
                clips = _PENDING_CLIPS[:MAX_CLIPS_PER_BATCH]
                del _PENDING_CLIPS[:MAX_CLIPS_PER_BATCH]
                _BATCHES_IN_FLIGHT += 1
        if closed:
            for clip in clips:
                clip["future"].set_exception(_EncodePoolUnavailable("evidence encode pool is shut down"))
            return
        try:
            frames, jobs = _build_batch(clips)
            future = _get_encode_pool().submit(_encode_batch_job, frames, jobs)
            del frames
        except BaseException as exc:
            future = Future()
            future.set_exception(exc)
        future.add_done_callback(lambda done, batch=clips: _finish_batch(batch, done))


def _encode_out_of_process(output: Path, frames, crop_windows, fps: float, width: int, height: int) -> tuple[str, int]:
    """Queue one clip for the encode worker and wait for (codec, frame_count)."""
    global _DISPATCHER
    clip = {
        "output": output, "frames": list(frames), "crop_windows": crop_windows,
        "fps": fps, "width": width, "height": height, "future": Future(),
    }
    with _BATCH_COND:
        if _ENCODE_POOL_CLOSED:
            raise _EncodePoolUnavailable("evidence encode pool is shut down")
        _PENDING_CLIPS.append(clip)
        if _DISPATCHER is None:
            _DISPATCHER = threading.Thread(target=_dispatch_loop, name="evidence-dispatcher", daemon=True)
            _DISPATCHER.start()
        _BATCH_COND.notify_all()
    return clip["future"].result()


class EvidenceManager:
    """
    Thread-safe evidence writer; supports multiple students/events at once.
    Does NOT modify RuleEngine thresholds or create rules.
    """

    def __init__(
        self,
        rolling_buffer: RollingOriginalBuffer,
        base_output_dir: str | Path | None = None,
        pre_seconds: float | None = None,
        post_seconds: float | None = None,
        wait_timeout_seconds: float = 10.0,
        wait_poll_interval: float = 0.05,
        encode_in_subprocess: bool = False,
    ):
        self.buffer = rolling_buffer
        self.encode_in_subprocess = bool(encode_in_subprocess)
        self.base_dir = resolve_project_path(base_output_dir if base_output_dir is not None else settings.EVIDENCE_DIR)
        self.pre_seconds = float(pre_seconds) if pre_seconds is not None else float(settings.EVIDENCE_PRE_SECONDS)
        self.post_seconds = float(post_seconds) if post_seconds is not None else float(settings.EVIDENCE_POST_SECONDS)
        self.wait_timeout = float(wait_timeout_seconds)
        self.poll_interval = float(wait_poll_interval)
        self._lock = _EVIDENCE_LOCK

    def _evidence_interval(self, event: MalpracticeEvent):
        event_start, event_end = get_event_interval(event)
        return event_start, event_end, event_start - self.pre_seconds, event_end + self.post_seconds

    def create_evidence(
        self,
        event: MalpracticeEvent,
        session_id: str = "default_session",
        source_id: Optional[str] = None,
        wait_for_post: bool = True,
        student_snapshot: Optional[dict] = None,
        crop_student_id: Optional[int] = None,
        crop_padding_ratio: float = 0.25,
    ) -> dict:
        """
        Create evidence for one event; returns the metadata (also written to
        metadata.json). ``wait_for_post`` waits (up to the timeout) for frames
        through evidence_end.
        """
        event_start, event_end, evidence_start, evidence_end = self._evidence_interval(event)
        event_id = str(getattr(event, "event_id", "") or uuid.uuid4())
        if not is_safe_id(event_id) or not is_safe_id(str(session_id)):
            raise ValueError("Unsafe event_id/session_id for evidence path")

        # Snapshot pre-event frames before waiting for post-event footage.
        pre_event_frames = self.buffer.get_range(evidence_start, event_end)
        post_window_complete = False
        if wait_for_post:
            post_window_complete = bool(self.buffer.wait_until(evidence_end, timeout=self.wait_timeout))
            post_event_frames = self.buffer.get_range(event_end, evidence_end)
            by_id = {f.frame_id: f for f in pre_event_frames}
            by_id.update({f.frame_id: f for f in post_event_frames})
            frames = list(by_id.values())
        else:
            latest = self.buffer.get_latest_timestamp()
            post_window_complete = latest is not None and latest >= evidence_end
            frames = self.buffer.get_range(evidence_start, evidence_end)
        frames = sorted(
            (f for f in frames if evidence_start <= float(f.timestamp) <= evidence_end),
            key=lambda f: (float(f.timestamp), f.frame_id),
        )

        actual_pre = actual_post = actual_duration = 0.0
        fps = 25.0
        width = height = 0
        frame_start = frame_end = None
        if frames:
            earliest_ts, latest_ts = float(frames[0].timestamp), float(frames[-1].timestamp)
            fps_values = sorted(float(f.fps) for f in frames if f.fps and float(f.fps) > 1)
            if fps_values:
                fps = fps_values[len(fps_values) // 2]
            height, width = (int(v) for v in _frame_shape(frames[0])[:2])
            actual_pre = min(self.pre_seconds, max(0.0, min(event_start, latest_ts) - max(evidence_start, earliest_ts)))
            actual_post = min(self.post_seconds, max(0.0, min(evidence_end, latest_ts) - max(event_end, earliest_ts)))
            actual_duration = max(0.0, latest_ts - earliest_ts)
            frame_start, frame_end = frames[0].frame_id, frames[-1].frame_id

        out_dir = self.base_dir / str(session_id) / event_id
        out_dir.mkdir(parents=True, exist_ok=True)
        final_video = out_dir / "original_evidence.mp4"
        final_meta = out_dir / "metadata.json"

        with self._lock:
            if final_video.exists() and final_meta.exists():
                try:
                    with open(final_meta, "r", encoding="utf-8") as f:
                        return json.load(f)
                except (OSError, ValueError) as exc:
                    logger.warning(f"Existing evidence metadata unreadable for {event_id}, rewriting: {exc}")

        crop_windows = None
        crop_status = None
        if crop_student_id is not None and frames:
            crop_windows = _build_student_crop_windows(frames, int(crop_student_id), crop_padding_ratio)
            crop_status = "cropped" if crop_windows else "unavailable"
            if crop_windows is None:
                logger.info(f"No tracked boxes for Student #{crop_student_id}; using uncropped evidence frames")

        fps_write = fps if 1 < fps < 240 else 25.0
        video_write_success = False
        video_write_error = None
        encoded_frame_count = 0
        codec_used = None
        try:
            if not frames:
                raise RuntimeError("No evidence frames available to encode")
            if crop_windows:
                width = crop_windows[0][2] - crop_windows[0][0]
                height = crop_windows[0][3] - crop_windows[0][1]
            w_even, h_even = width - (width % 2), height - (height % 2)
            if w_even <= 0 or h_even <= 0:
                raise RuntimeError(f"Invalid evidence dimensions: {width}x{height}")
            encoded = None
            if self.encode_in_subprocess:
                # Not under _ENCODE_SLOT: queued clips are batched by the worker.
                try:
                    encoded = _encode_out_of_process(final_video, frames, crop_windows, fps_write, w_even, h_even)
                except _EncodePoolUnavailable as exc:
                    logger.warning(f"Evidence encode workers unavailable, encoding {event_id} in-process: {exc}")
            if encoded is None:
                with _ENCODE_SLOT:
                    encoded = encode_evidence_video(
                        final_video,
                        lambda: _iter_output_frames(frames, crop_windows, fps_write, w_even, h_even),
                        fps_write,
                        (w_even, h_even),
                    )
            codec_used, encoded_frame_count = encoded
            width, height = w_even, h_even
            video_write_success = True
        except Exception as exc:
            video_write_error = repr(exc)
            logger.warning(f"Evidence video failed for {event_id}: {exc}")

        reason = getattr(event, "reason", None)
        evidence = getattr(event, "evidence", None)
        if reason is None and isinstance(evidence, dict):
            reason = evidence.get("reason")
        status = getattr(event, "status", None)
        status = status.value if hasattr(status, "value") else (str(status) if status is not None else None)
        evt_start_frame = getattr(event, "start_frame", None)
        evt_end_frame = getattr(event, "end_frame", None)

        metadata = {
            "event_id": event_id,
            "student_id": getattr(event, "student_id", None),
            "rule_id": getattr(event, "rule_id", None),
            "event_type": getattr(event, "event_type", None),
            "status": status,
            "level": evidence.get("level") if isinstance(evidence, dict) else None,
            "direction": evidence.get("direction") if isinstance(evidence, dict) else None,
            "event_start": event_start,
            "event_end": event_end,
            "evidence_start": evidence_start,
            "evidence_end": evidence_end,
            "requested_pre_duration": self.pre_seconds,
            "actual_pre_duration": round(float(actual_pre), 3),
            "requested_post_duration": self.post_seconds,
            "actual_post_duration": round(float(actual_post), 3),
            "duration": round(float(actual_duration), 3) if frames else 0.0,
            "event_duration": round(float(event_end - event_start), 3),
            "confidence": getattr(event, "confidence", None),
            "reason": reason,
            "supporting_features": evidence,
            "source_id": source_id,
            "session_id": session_id,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "event_start_frame": evt_start_frame if evt_start_frame is not None else frame_start,
            "event_end_frame": evt_end_frame if evt_end_frame is not None else frame_end,
            "fps": round(float(fps), 2) if fps else None,
            "width": width or None,
            "height": height or None,
            "frame_count": encoded_frame_count if video_write_success else 0,
            "source_frame_count": len(frames),
            "encoded_frame_count": encoded_frame_count if video_write_success else 0,
            "encoded_fps": round(float(fps_write), 2) if video_write_success else None,
            "encoded_duration": round((encoded_frame_count - 1) / fps_write, 3) if video_write_success and encoded_frame_count else 0.0,
            "video_codec": codec_used,
            "frame_ids": [int(f.frame_id) for f in frames],
            "post_window_complete": bool(post_window_complete),
            "evidence_complete": bool(
                video_write_success
                and actual_pre + 1e-3 >= self.pre_seconds
                and actual_post + 1e-3 >= self.post_seconds
                and post_window_complete
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
            # Relative to the evidence root; never an absolute server path.
            "original_evidence_path": f"{session_id}/{event_id}/original_evidence.mp4" if video_write_success else None,
            "annotated_evidence_path": None,
            "evidence_pre_seconds": self.pre_seconds,
            "evidence_post_seconds": self.post_seconds,
            "evidence_crop": {
                "student_id": int(crop_student_id),
                "padding_ratio": float(crop_padding_ratio),
                "mode": "tracked_student_bbox",
                "status": crop_status or "unavailable",
            } if crop_student_id is not None else None,
            "video_write_error": video_write_error,
        }
        if student_snapshot is not None:
            metadata["student_snapshot"] = student_snapshot

        tmp_meta = out_dir / "metadata.json.tmp"
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
            tmp_meta.replace(final_meta)
        except Exception:
            tmp_meta.unlink(missing_ok=True)
            if video_write_success:
                final_video.unlink(missing_ok=True)
            raise

        from app.services.violation_service import violation_service

        violation_service.store_evidence(event_id, str(session_id), metadata, final_video if video_write_success else None)
        return metadata

    def get_info(self) -> dict:
        return {
            "pre_seconds": self.pre_seconds,
            "post_seconds": self.post_seconds,
            "wait_timeout": self.wait_timeout,
            "base_dir": str(self.base_dir),
        }
