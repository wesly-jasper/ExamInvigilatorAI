import queue
import threading
import time
from typing import Optional

from loguru import logger

from app.ai.video.base import VideoSource
from app.ai.video.frame import Frame

_STREAM_SCHEMES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def _source_kind(source) -> Optional[str]:
    """"file", "live" or None (unknown) from the capture source itself."""
    if isinstance(source, int):
        return "live"  # camera index
    if isinstance(source, str):
        if source.lower().startswith(_STREAM_SCHEMES):
            return "live"
        if source.isdigit():
            return "live"
        return "file"
    return None


class VideoEngine:
    """
    Production-grade video engine.

    Responsibilities:
    - Run a background capture thread.
    - Maintain a frame queue for downstream processing.
    - Convert raw OpenCV frames into Frame objects.
    - Calculate FPS.
    - Feed original frames into the rolling evidence buffer.
    - Use media-timeline timestamps for prerecorded video files.
    - Use wall-clock timestamps for live camera sources.
    """

    def __init__(
        self,
        source: VideoSource,
        source_id: str = "camera_0",
        queue_size: int = 30,
        evidence_buffer=None,
        preserve_all_frames: bool = False,
        max_read_retries: int = 5,
        retry_delay_seconds: float = 0.5,
    ):
        self.source = source
        self.source_id = source_id

        # Preserve the existing queue behavior.
        self.frame_queue = queue.Queue(maxsize=queue_size)

        self.running = False
        self.thread = None
        self.frame_id = 0

        self.previous_time = time.perf_counter()
        self._fps_ema = 30.0

        # Original frames are buffered before entering the processing queue.
        self.evidence_buffer = evidence_buffer
        self.preserve_all_frames = preserve_all_frames

        # Video timing configuration.
        self.native_fps = 30.0
        self.is_video_file = False
        self.timestamp_origin = None

        # Live sources: reconnect attempts after a failed read.
        self.max_read_retries = int(max_read_retries)
        self.retry_delay_seconds = float(retry_delay_seconds)
        self._source_lock = threading.Lock()

    def start(self) -> bool:
        """Open the source and start the capture thread."""

        if self.running and self.thread is not None and self.thread.is_alive():
            logger.warning(f"VideoEngine {self.source_id} already started; ignoring start()")
            return True

        if not self.source.open():
            return False

        if self.evidence_buffer is not None:
            self.evidence_buffer.reopen()

        # Reset per-run state.
        self.frame_id = 0
        self.previous_time = time.perf_counter()
        self._fps_ema = 30.0

        self.native_fps = 30.0
        self.is_video_file = False

        cap = getattr(self.source, "capture", None)

        # Read source properties after opening the source.
        if cap is not None:
            try:
                native_fps = float(cap.get(5))  # cv2.CAP_PROP_FPS

                if 1.0 < native_fps < 240.0:
                    self.native_fps = native_fps

                frame_count = float(cap.get(7))  # cv2.CAP_PROP_FRAME_COUNT

                # Fallback for unknown source types: a positive frame count
                # suggests a finite video file.
                self.is_video_file = (
                    frame_count > 0
                    and 1.0 < self.native_fps < 240.0
                )
            except (TypeError, ValueError, AttributeError):
                self.is_video_file = False
            except Exception:
                self.is_video_file = False

        # The source itself (path vs camera index/stream URL) is more reliable
        # than CAP_PROP_FRAME_COUNT, which some backends report for streams.
        source_kind = _source_kind(getattr(self.source, "source", None))
        if source_kind is not None:
            self.is_video_file = source_kind == "file"

        # Use an epoch-like origin so timestamps remain compatible with
        # existing event/evidence code that expects Unix timestamps.
        self.timestamp_origin = time.time()

        self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name=f"VideoEngine-{self.source_id}",
        )
        self.thread.start()

        return True

    def _capture_loop(self):
        """Capture frames, timestamp them, buffer originals, and queue them."""

        while self.running:
            loop_start = time.perf_counter()

            with self._source_lock:
                success, image = self.source.read()

            if not success:
                if self.is_video_file or not self._reconnect():
                    self.running = False
                    # End of stream: wake evidence writers waiting for frames.
                    if self.evidence_buffer is not None:
                        try:
                            self.evidence_buffer.mark_complete()
                        except Exception as exc:
                            logger.warning(f"Evidence buffer completion failed: {exc}")
                    break
                continue

            self.frame_id += 1

            current_time = time.perf_counter()
            elapsed_since_previous = max(
                1e-6,
                current_time - self.previous_time,
            )

            if self.is_video_file:
                # Use the source video's timeline. Queue blocking must not
                # artificially increase event durations.
                frame_timestamp = (
                    self.timestamp_origin
                    + (self.frame_id - 1) / self.native_fps
                )
                instant_fps = self.native_fps
            else:
                # Live camera timestamps represent actual wall-clock time.
                frame_timestamp = time.time()
                instant_fps = 1.0 / elapsed_since_previous

            self._fps_ema = (
                0.9 * self._fps_ema
                + 0.1 * instant_fps
            )
            fps = self._fps_ema

            self.previous_time = current_time

            frame = Frame(
                image=image,
                frame_id=self.frame_id,
                timestamp=frame_timestamp,
                fps=self.native_fps if self.is_video_file else fps,
                source_id=self.source_id,
            )

            # Store the original frame before the processing queue.
            # This preserves evidence frames even if the processing queue
            # drops frames or inference is slower than capture.
            if self.evidence_buffer is not None:
                try:
                    self.evidence_buffer.add(frame)
                except Exception as exc:
                    # Buffer failures must not crash video capture.
                    logger.warning(f"Evidence buffer add failed for frame {self.frame_id}: {exc}")

            if self.preserve_all_frames:
                # Preserve every frame for prerecorded-video analysis.
                # Stop-aware retries prevent indefinite waiting during stop.
                while self.running:
                    try:
                        self.frame_queue.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            else:
                # For live streams, prefer recent frames over stale frames.
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass

            # Pace finite video playback to its native FPS.
            # Do not sleep an additional time after slow queue processing.
            if self.is_video_file:
                elapsed = time.perf_counter() - loop_start
                target_delay = 1.0 / self.native_fps
                sleep_needed = target_delay - elapsed

                if sleep_needed > 0:
                    time.sleep(sleep_needed)

    def _reconnect(self) -> bool:
        """Retry a failed live source a few times before giving up."""
        for attempt in range(1, self.max_read_retries + 1):
            if not self.running:
                return False
            time.sleep(self.retry_delay_seconds)
            with self._source_lock:
                if not self.running:
                    return False
                try:
                    if self.source.is_opened():
                        ok, image = self.source.read()
                        if ok and image is not None:
                            # Drop this probe frame; the loop reads the next one.
                            return True
                    self.source.release()
                    if self.source.open():
                        logger.info(f"Video source {self.source_id} reconnected (attempt {attempt})")
                        return True
                except Exception as exc:
                    logger.warning(f"Reconnect attempt {attempt} for {self.source_id} failed: {exc}")
        logger.warning(f"Video source {self.source_id} lost after {self.max_read_retries} retries")
        return False

    def read(self) -> Optional[Frame]:
        """Return the next queued frame, or None when the queue is empty."""

        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def read_latest(self) -> Optional[Frame]:
        """Drain the queue and return its newest available frame."""

        latest = None

        while True:
            try:
                latest = self.frame_queue.get_nowait()
            except queue.Empty:
                break

        return latest

    @property
    def qsize(self) -> int:
        """Number of frames currently waiting in the processing queue."""

        return self.frame_queue.qsize()

    def stop(self):
        """Stop capture, release the source and close the evidence buffer."""

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=5.0)
            if self.thread.is_alive():
                logger.warning(f"Capture thread {self.source_id} did not stop within 5s; releasing source anyway")
            else:
                self.thread = None

        # Always release, even if the capture thread is stuck in read();
        # the lock prevents releasing mid-read when the thread is healthy.
        acquired = self._source_lock.acquire(timeout=2.0)
        try:
            self.source.release()
        except Exception as exc:
            logger.warning(f"Releasing video source {self.source_id} failed: {exc}")
        finally:
            if acquired:
                self._source_lock.release()

        if self.evidence_buffer is not None:
            try:
                self.evidence_buffer.mark_complete()
            except Exception as exc:
                logger.warning(f"Evidence buffer completion failed: {exc}")
