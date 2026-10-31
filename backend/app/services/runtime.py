"""
Shared runtime resources for live/clip sessions:

* one lazily-loaded YOLO detector shared by every session (serialized by a lock)
* a global concurrent-session limit (settings.MAX_CONCURRENT_SESSIONS)
* a "latest JPEG + sequence number" hub so any number of MJPEG viewers can
  watch a session without consuming each other's frames
* pruning of finished sessions after settings.SESSION_TTL_SECONDS
"""
import asyncio
import threading
import time
from typing import AsyncIterator, Callable, Optional

from loguru import logger

from app.config.settings import settings


class SharedDetector:
    """Detector facade: loads the model once, serializes inference across sessions."""

    def __init__(self, factory: Callable[[], object]):
        self._factory = factory
        self._detector = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def load_model(self) -> None:
        with self._load_lock:
            if self._detector is None:
                detector = self._factory()
                detector.load_model()
                self._detector = detector

    def unload_model(self) -> None:
        # Shared across sessions: a session stopping must not unload it.
        return None

    def detect(self, frame):
        self.load_model()
        with self._infer_lock:
            return self._detector.detect(frame)

    def detect_batch(self, frames):
        self.load_model()
        batch = getattr(self._detector, "detect_batch", None)
        with self._infer_lock:
            if callable(batch):
                return batch(frames)
            return [self._detector.detect(f) for f in frames]

    def get_metrics(self):
        self.load_model()
        return self._detector.get_metrics()


_shared_detector: Optional[SharedDetector] = None
_shared_detector_lock = threading.Lock()


def get_shared_detector() -> SharedDetector:
    global _shared_detector
    with _shared_detector_lock:
        if _shared_detector is None:
            from app.ai.detector.yolo import YOLODetector

            _shared_detector = SharedDetector(YOLODetector)
        return _shared_detector


class SessionSlots:
    """Global cap on concurrently running analysis sessions."""

    def __init__(self):
        self._lock = threading.Lock()
        self._holders: set[str] = set()

    def try_acquire(self, holder: str) -> bool:
        """Take a slot for ``holder``; False if the cap is reached or the ID is already held."""
        with self._lock:
            # Not re-entrant: a second job with the same ID would release the first one's slot.
            if holder in self._holders:
                return False
            if len(self._holders) >= max(1, int(settings.MAX_CONCURRENT_SESSIONS)):
                return False
            self._holders.add(holder)
            return True

    def is_held(self, holder: str) -> bool:
        with self._lock:
            return holder in self._holders

    def release(self, holder: str) -> None:
        with self._lock:
            self._holders.discard(holder)

    def in_use(self) -> int:
        with self._lock:
            return len(self._holders)


session_slots = SessionSlots()


class FrameHub:
    """Latest encoded frame + sequence number; readers never consume frames."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self.closed = False

    def publish(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._seq += 1

    def latest(self) -> tuple[int, Optional[bytes]]:
        with self._lock:
            return self._seq, self._jpeg

    def close(self) -> None:
        self.closed = True


async def mjpeg_stream(hub: FrameHub, is_alive: Callable[[], bool], poll_seconds: float = 0.02) -> AsyncIterator[bytes]:
    """Async MJPEG generator: yields each new frame once per viewer, never blocks the loop."""
    last_seq = 0
    while True:
        seq, jpeg = hub.latest()
        if jpeg is not None and seq != last_seq:
            last_seq = seq
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            continue
        if hub.closed or not is_alive():
            break
        await asyncio.sleep(poll_seconds)


def prune_finished_sessions(sessions: dict, lock: threading.Lock, ttl: float | None = None) -> int:
    """Drop sessions whose worker finished more than ``ttl`` seconds ago."""
    ttl = float(settings.SESSION_TTL_SECONDS if ttl is None else ttl)
    now = time.monotonic()
    removed = 0
    with lock:
        for sid in list(sessions):
            sess = sessions[sid]
            finished_at = sess.get("finished_at")
            if sess.get("completed") and finished_at is not None and now - finished_at > ttl:
                del sessions[sid]
                removed += 1
    if removed:
        logger.info(f"Pruned {removed} finished session(s)")
    return removed


def clamp_max_frames(value) -> Optional[int]:
    if value is None:
        return None
    return max(1, min(int(value), int(settings.MAX_SESSION_FRAMES)))
