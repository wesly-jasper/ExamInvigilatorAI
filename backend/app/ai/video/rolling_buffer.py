"""
Rolling Original Frame Buffer.

Thread-safe, time-based rolling buffer of ORIGINAL (unannotated) frames used to
cut evidence clips. To bound memory, frames are stored JPEG-encoded and decoded
lazily when a consumer reads ``frame.image``. Encoding (~10-20 ms per HD frame)
runs on a background thread so the capture thread only pays for a copy; frames
are readable (raw) immediately. Frames pinned for an event survive rolling
eviction, but each pin keeps at most ``max_pin_seconds`` of footage.
"""
import queue
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from loguru import logger

from app.ai.video.frame import Frame

# Encoder backlog above which add() encodes synchronously (bounds raw-frame memory).
MAX_PENDING_ENCODES = 30
# The encoder thread exits after this long without work; add() restarts it.
ENCODER_IDLE_SECONDS = 5.0


class BufferedFrame:
    """
    Frame-compatible record holding a raw copy until encode() replaces it with a
    JPEG; ``image`` returns the raw copy or decodes the JPEG on access.
    """

    __slots__ = ("_jpeg", "_raw", "_quality", "frame_id", "timestamp", "fps", "source_id", "metadata", "shape")

    def __init__(self, image: np.ndarray, frame_id: int, timestamp: float, fps: float,
                 source_id: str, metadata: Optional[dict], jpeg_quality: int, encode_now: bool = True):
        self.frame_id = frame_id
        self.timestamp = float(timestamp)
        self.fps = float(fps)
        self.source_id = source_id
        self.metadata: Dict[str, Any] = dict(metadata) if metadata else {}
        self.shape = tuple(image.shape)
        self._quality = int(jpeg_quality)
        self._jpeg: Optional[bytes] = None
        # Independent copy: the incoming frame is never mutated or retained.
        self._raw: Optional[np.ndarray] = image.copy()
        if encode_now:
            self.encode()

    def encode(self) -> None:
        """Replace the raw copy with a JPEG (idempotent, safe while readers run)."""
        raw = self._raw
        if raw is None or self._jpeg is not None:
            return
        ok, buf = cv2.imencode(".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            # Publish the JPEG before dropping the raw copy so readers always find one.
            self._jpeg = buf.tobytes()
            self._raw = None

    @property
    def encoded(self) -> bool:
        return self._jpeg is not None

    @property
    def image(self) -> np.ndarray:
        raw = self._raw
        if raw is not None:
            return raw
        return cv2.imdecode(np.frombuffer(self._jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

    def payload(self) -> tuple:
        """Picklable image data: ("jpeg", bytes) once encoded, else ("raw", array)."""
        jpeg = self._jpeg
        if jpeg is None:
            raw = self._raw
            if raw is not None:
                return "raw", raw
            jpeg = self._jpeg  # encoded between the two reads
        return "jpeg", jpeg

    @property
    def nbytes(self) -> int:
        jpeg = self._jpeg
        if jpeg is not None:
            return len(jpeg)
        raw = self._raw
        return int(raw.nbytes) if raw is not None else 0

    def to_frame(self) -> Frame:
        return Frame(image=self.image, frame_id=self.frame_id, timestamp=self.timestamp,
                     fps=self.fps, source_id=self.source_id, metadata=dict(self.metadata))


class RollingOriginalBuffer:
    """
    Thread-safe rolling buffer for original evidence frames.

    - Time-based eviction (retention_seconds)
    - Frames stored JPEG-encoded (independent copy; incoming frame never mutated)
    - Pinned events keep frames from their start, capped to max_pin_seconds
    """

    def __init__(
        self,
        retention_seconds: float = 3.0,
        jpeg_quality: int | None = None,
        max_pin_seconds: float | None = None,
    ):
        from app.config.settings import settings

        self.retention_seconds = float(retention_seconds)
        self.jpeg_quality = int(jpeg_quality if jpeg_quality is not None else settings.EVIDENCE_JPEG_QUALITY)
        if max_pin_seconds is None:
            max_pin_seconds = (
                float(settings.EVIDENCE_PRE_SECONDS)
                + float(settings.MAX_EVENT_EVIDENCE_SECONDS)
                + float(settings.EVIDENCE_POST_SECONDS)
            )
        self.max_pin_seconds = float(max_pin_seconds)
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._frames: deque[BufferedFrame] = deque()
        # event_id -> {frame_id: frame} in time order; survives rolling eviction.
        self._pinned_events: Dict[str, Dict[int, BufferedFrame]] = {}
        self._pin_start_times: Dict[str, float] = {}
        self._closed = False
        self._total_added = 0
        self._encode_queue: "queue.Queue[BufferedFrame]" = queue.Queue()
        self._encoder: Optional[threading.Thread] = None

    def _encoder_loop(self) -> None:
        while True:
            try:
                frame = self._encode_queue.get(timeout=ENCODER_IDLE_SECONDS)
            except queue.Empty:
                with self._lock:
                    if self._encode_queue.empty():
                        self._encoder = None
                        return
                continue
            try:
                frame.encode()
            except Exception as exc:  # keep the raw copy; never kill the encoder
                logger.warning(f"Evidence frame encode failed for frame {frame.frame_id}: {exc}")

    def _schedule_encode(self, stored: BufferedFrame) -> None:
        if self._encode_queue.qsize() >= MAX_PENDING_ENCODES:
            stored.encode()  # encoder is behind: apply backpressure on the caller
            return
        self._encode_queue.put(stored)
        with self._lock:
            if self._encoder is None:
                self._encoder = threading.Thread(target=self._encoder_loop, name="evidence-encoder", daemon=True)
                self._encoder.start()

    def flush_encoding(self, timeout: float = 5.0) -> bool:
        """Wait until every queued frame is encoded (tests/diagnostics)."""
        deadline = time.monotonic() + timeout
        while True:
            if all(f.encoded for f in self.get_all()):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def add(self, frame: Frame) -> None:
        """Add an original frame (thread-safe); JPEG encoding happens in the background."""
        if frame is None or frame.image is None:
            return
        stored = BufferedFrame(
            frame.image, frame.frame_id, frame.timestamp, frame.fps, frame.source_id,
            frame.metadata, self.jpeg_quality, encode_now=False,
        )
        self._schedule_encode(stored)
        with self._lock:
            self._frames.append(stored)
            self._total_added += 1
            newest_ts = stored.timestamp
            pin_floor = newest_ts - self.max_pin_seconds
            for event_id, start_time in self._pin_start_times.items():
                pinned = self._pinned_events[event_id]
                if stored.timestamp >= start_time:
                    pinned[stored.frame_id] = stored
                # Cap each pin to the maximum evidence window; drop oldest.
                while pinned:
                    oldest_id = next(iter(pinned))
                    if pinned[oldest_id].timestamp < pin_floor:
                        del pinned[oldest_id]
                    else:
                        break
            while len(self._frames) > 1 and (newest_ts - self._frames[0].timestamp) > self.retention_seconds:
                self._frames.popleft()
            self._condition.notify_all()

    # Alias for callers using list-like naming.
    append = add

    def get_range(self, start_time: float, end_time: float) -> List[BufferedFrame]:
        """Frames with timestamp in [start_time, end_time], sorted by time."""
        with self._lock:
            merged = {f.frame_id: f for f in self._frames}
            for event_frames in self._pinned_events.values():
                merged.update(event_frames)
            result = [f for f in merged.values() if start_time <= f.timestamp <= end_time]
        return sorted(result, key=lambda f: (f.timestamp, f.frame_id))

    def pin_event(self, event_id: str, start_time: float) -> int:
        """Preserve existing and future frames from start_time until release_event()."""
        key = str(event_id)
        if not key:
            raise ValueError("event_id must not be empty")
        start_time = float(start_time)
        with self._lock:
            previous = self._pin_start_times.get(key)
            earliest = min(previous, start_time) if previous is not None else start_time
            self._pin_start_times[key] = earliest
            frames = self._pinned_events.setdefault(key, {})
            existing = [f for f in self._frames if f.timestamp >= earliest and f.frame_id not in frames]
            if existing:
                # Rebuild to keep time order.
                combined = sorted(list(frames.values()) + existing, key=lambda f: (f.timestamp, f.frame_id))
                self._pinned_events[key] = {f.frame_id: f for f in combined}
            return len(self._pinned_events[key])

    def release_event(self, event_id: str) -> int:
        """Release retained frames for a completed evidence event."""
        key = str(event_id)
        with self._lock:
            frames = self._pinned_events.pop(key, {})
            self._pin_start_times.pop(key, None)
            return len(frames)

    def release_all(self) -> None:
        with self._lock:
            self._pinned_events.clear()
            self._pin_start_times.clear()

    def update_frame_metadata(self, frame_id: int, values: dict) -> bool:
        """Attach analysis results to an already buffered source frame."""
        with self._lock:
            # Newest frames are at the right; search from the end.
            for frame in reversed(self._frames):
                if frame.frame_id == frame_id:
                    frame.metadata.update(values)
                    return True
            for event_frames in self._pinned_events.values():
                frame = event_frames.get(frame_id)
                if frame is not None:
                    frame.metadata.update(values)
                    return True
            return False

    def get_all(self) -> List[BufferedFrame]:
        with self._lock:
            return list(self._frames)

    def get_latest_timestamp(self) -> Optional[float]:
        with self._lock:
            return self._frames[-1].timestamp if self._frames else None

    def wait_until(self, timestamp: float, timeout: Optional[float] = None) -> bool:
        """Wait for a target media timestamp, or return when capture is complete."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while True:
                latest = self._frames[-1].timestamp if self._frames else None
                if latest is not None and latest >= timestamp:
                    return True
                if self._closed:
                    return False
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)

    def reopen(self) -> None:
        """Accept frames again after mark_complete (the buffer is reused for a new capture)."""
        with self._condition:
            self._closed = False

    def mark_complete(self) -> None:
        """Wake evidence writers when no more source frames will arrive."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def get_earliest_timestamp(self) -> Optional[float]:
        with self._lock:
            return self._frames[0].timestamp if self._frames else None

    def size(self) -> int:
        with self._lock:
            return len(self._frames)

    def clear(self) -> None:
        with self._lock:
            self._closed = False
            self._frames.clear()
            self._pinned_events.clear()
            self._pin_start_times.clear()

    def total_added(self) -> int:
        with self._lock:
            return self._total_added

    def contains(self, frame_id: int) -> bool:
        with self._lock:
            return any(f.frame_id == frame_id for f in self._frames)

    def memory_bytes(self) -> int:
        with self._lock:
            seen = {id(f): f for f in self._frames}
            for frames in self._pinned_events.values():
                seen.update({id(f): f for f in frames.values()})
        return sum(f.nbytes for f in seen.values())

    def get_info(self) -> dict:
        with self._lock:
            info = {
                "retention_seconds": self.retention_seconds,
                "size": len(self._frames),
                "total_added": self._total_added,
                "earliest": self._frames[0].timestamp if self._frames else None,
                "latest": self._frames[-1].timestamp if self._frames else None,
                "pinned_events": len(self._pinned_events),
            }
        try:
            info["memory_bytes"] = self.memory_bytes()
        except Exception as exc:
            logger.debug(f"memory_bytes failed: {exc}")
        return info
