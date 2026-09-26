import queue
import threading
import time
from typing import Optional

from app.ai.video.base import VideoSource
from app.ai.video.frame import Frame


class VideoEngine:
    """
    Production-grade video engine.

    Responsibilities:
    - Run background capture thread
    - Maintain latest frame queue
    - Convert raw OpenCV frames into Frame objects
    - Calculate FPS
    - Phase 7: also feed RollingOriginalBuffer at ingestion (original frames before queue)
    """

    def __init__(
        self,
        source: VideoSource,
        source_id: str = "camera_0",
        queue_size: int = 30,
        evidence_buffer=None,
        preserve_all_frames: bool = False,
    ):
        self.source = source
        self.source_id = source_id

        # Larger queue prevents capture thread blocking when detector is slow
        # For smooth playback we keep buffer; display at capture FPS while detector lags
        self.frame_queue = queue.Queue(maxsize=queue_size)

        self.running = False

        self.thread = None

        self.frame_id = 0

        self.previous_time = time.perf_counter()
        # Smoothed FPS (EMA) for stable display
        self._fps_ema = 30.0

        # Phase 7: rolling original evidence buffer (stores ORIGINAL frames at ingestion)
        # Separate from processing queue; retains 3.0s by default
        self.evidence_buffer = evidence_buffer
        self.preserve_all_frames = preserve_all_frames

    def start(self) -> bool:

        if not self.source.open():
            return False

        # Try to get native video FPS for correct throttling (file only)
        self.native_fps = 30.0
        try:
            cap = getattr(self.source, "capture", None)
            if cap is not None:
                native = cap.get(5)  # CAP_PROP_FPS
                if native and 1 < native < 240:
                    self.native_fps = float(native)
        except Exception:
            pass

        self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
        )

        self.thread.start()

        return True

    def _capture_loop(self):

        while self.running:

            loop_start = time.perf_counter()

            success, image = self.source.read()

            if not success:
                self.running = False
                break

            self.frame_id += 1

            current_time = time.perf_counter()
            # For file sources, use native FPS; for live camera, use measured instant
            # Instant FPS is 1 / time since last *successful* read
            instant_fps = self.native_fps
            # Only override for live camera (if native not set): measure actual decode speed
            # For file, we throttle to native to avoid 90fps decode burst
            if instant_fps < 1:
                instant_fps = 1.0 / max(1e-6, (current_time - self.previous_time))
            # EMA smoothing
            self._fps_ema = 0.9 * self._fps_ema + 0.1 * instant_fps
            fps = self._fps_ema

            self.previous_time = current_time

            frame = Frame(
                image=image,
                frame_id=self.frame_id,
                timestamp=time.time(),
                fps=fps,
                source_id=self.source_id,
            )

            # Phase 7: store ORIGINAL frame in rolling evidence buffer BEFORE processing queue
            # This ensures 2-3s pre-event available even if queue drops frames
            if self.evidence_buffer is not None:
                try:
                    self.evidence_buffer.add(frame)
                except Exception:
                    pass

            if self.preserve_all_frames:
                # File analysis back-pressures decoding instead of dropping frames
                # when inference is slower than the source video.
                while self.running:
                    try:
                        self.frame_queue.put(frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            else:
                # For live sources, prefer the freshest frame over queue latency.
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass

            # Throttle file playback to native FPS (~33ms for 30fps) to get correct FPS display and smooth video
            # Without this, file decodes at 90+ fps burst (your "FPS 90" bug)
            elapsed = time.perf_counter() - loop_start
            target_delay = 1.0 / max(1, self.native_fps)
            sleep_needed = target_delay - elapsed
            if sleep_needed > 0:
                time.sleep(sleep_needed)

    def read(self) -> Frame | None:

        try:
            return self.frame_queue.get_nowait()

        except queue.Empty:
            return None

    def read_latest(self) -> Frame | None:
        """Drain queue and return latest frame - for smooth display when detector lags."""
        latest = None
        while True:
            try:
                latest = self.frame_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    @property
    def qsize(self) -> int:
        return self.frame_queue.qsize()

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join()

        self.source.release()
