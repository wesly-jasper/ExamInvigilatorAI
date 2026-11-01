import logging
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config/settings.py -> parents[3] is the project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a configured path against the project root (never the CWD)."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings(BaseSettings):
    APP_NAME: str = "ExamInvigilatorAI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    DATABASE_PATH: str = "backend/data/invigilation.sqlite3"
    LOG_DIR: str = "logs"

    YOLO_MODEL: str = "models/yolo26n-pose.pt"
    # "cuda" falls back to "cpu" when CUDA is unavailable; use resolve_device().
    DEVICE: str = "cuda"
    YOLO_IMAGE_SIZE: int = 1536
    # Inference size used instead when running on CPU (1536 on CPU is ~1 fps).
    YOLO_IMAGE_SIZE_CPU: int = 640
    YOLO_CONFIDENCE: float = 0.20
    YOLO_IOU: float = 0.65
    # Only honoured on CUDA; use resolve_half().
    YOLO_HALF: bool = True
    YOLO_VERBOSE: bool = False

    DIAGNOSTIC_MODE: bool = False
    DIAGNOSTIC_START_FRAME: int = 1
    DIAGNOSTIC_END_FRAME: int = 500
    # Defaults to <LOG_DIR>/tracking_diagnostic.log; see diagnostic_log_path().
    DIAGNOSTIC_LOG_PATH: str | None = None

    # Evidence
    EVIDENCE_DIR: str = "clips/evidence"
    EVIDENCE_PRE_SECONDS: float = 5.0
    EVIDENCE_POST_SECONDS: float = 5.0
    # Rolling buffer retention (frames are stored JPEG-encoded).
    EVIDENCE_BUFFER_SECONDS: float = 20.0
    EVIDENCE_JPEG_QUALITY: int = 80
    # Upper bound of event activity kept pinned for a single evidence clip.
    MAX_EVENT_EVIDENCE_SECONDS: float = 30.0
    EVIDENCE_RETENTION_DAYS: int = 14
    EVIDENCE_WAIT_TIMEOUT_SECONDS: float = 120.0

    # Sessions / uploads
    MAX_CONCURRENT_SESSIONS: int = 2
    MAX_SESSION_FRAMES: int = 100_000
    SESSION_TTL_SECONDS: float = 600.0
    MAX_UPLOAD_MB: int = 2048
    UPLOAD_DIR: str = "uploads"
    # Full annotated videos of live sessions.
    PROCESSED_VIDEO_DIR: str = "clips/processed"

    # Rule engine thresholds (single source of truth; seconds).
    HANDS_OFF_YELLOW: float = 2.0
    HANDS_OFF_RED: float = 3.0
    PEEPING_YELLOW: float = 2.0
    PEEPING_RED: float = 3.0
    ITEM_EXCHANGE_YELLOW: float = 1.5
    ITEM_EXCHANGE_RED: float = 2.0
    # Without desk calibration: exchange = a wrist within this fraction of the
    # (mean) person-box width of a neighbour's wrist. 0 disables the fallback.
    ITEM_EXCHANGE_WRIST_DISTANCE: float = 0.25

    HEAD_YAW_THRESHOLD: float = 20.0
    # 3D head pose: pitch in degrees (positive = down) above which the head is DOWN.
    HEAD_PITCH_DOWN_THRESHOLD: float = 25.0
    # Peeping is judged against each student's own normal head yaw, not the
    # camera axis: with an angled classroom camera, students facing the board
    # already show 25-45 deg of yaw. Set PEEPING_RELATIVE_YAW=false for the old
    # absolute HEAD_YAW_THRESHOLD behaviour.
    PEEPING_RELATIVE_YAW: bool = True
    PEEPING_YAW_DEVIATION: float = 30.0
    PEEPING_BASELINE_WARMUP_SECONDS: float = 1.5
    # A learned baseline further than this from the nearest students' head yaw is
    # replaced by theirs, so a student already turned when first seen is still flagged.
    PEEPING_BASELINE_MAX_OFFSET: float = 15.0
    PEEPING_NEIGHBOURS: int = 6
    HEAD_OFFSET_THRESHOLD: float = 0.20
    # Legacy alias of PEEPING_YELLOW (kept in sync when not set explicitly).
    HEAD_TURN_DURATION_SECONDS: float | None = None
    HEAD_TURN_UNKNOWN_GRACE_SECONDS: float = 0.5
    # MediaPipe and the keypoint estimate are on different scales (a ~70 deg MediaPipe
    # turn reads ~25 deg from keypoints). When MediaPipe loses the face (a hand over it)
    # within this many seconds of its last reading and the keypoints still show the head
    # turned the same way (>= HEAD_POSE_HOLD_MIN_KEYPOINT_YAW), the MediaPipe yaw is held,
    # so a short dropout does not end and restart a PEEPING turn.
    HEAD_POSE_SOURCE_HOLD_SECONDS: float = 2.0
    HEAD_POSE_HOLD_MIN_KEYPOINT_YAW: float = 22.0

    # Legacy alias of HANDS_OFF_YELLOW (kept in sync when not set explicitly).
    WRIST_OUTSIDE_DURATION_SECONDS: float | None = None
    WRIST_CONFIDENCE_THRESHOLD: float = 0.30
    # Bbox-mode hands-off: a wrist counts as OUTSIDE when it is more than this many
    # shoulder-widths beyond the shoulder span (reaching sideways).
    WRIST_REACH_MARGIN: float = 0.75
    # Keep a running hands-off incident alive across this much wrist dropout (UNKNOWN).
    HANDS_OFF_UNKNOWN_GRACE_SECONDS: float = 0.5
    # A track that was not CONFIRMED (lost/occluded) for longer than this restarts its
    # rule timers when re-confirmed; open incidents end at the last confirmed frame.
    RULE_GAP_RESET_SECONDS: float = 1.0

    # Desk calibration is opt-in: only loaded when this is set.
    DESK_CALIBRATION_FILE: str | None = None
    DESK_CALIBRATION_WIDTH: int = 640
    DESK_CALIBRATION_HEIGHT: int = 480
    # YELLOW/RED thresholds used when a calibrated desk polygon is applied.
    WRIST_OUTSIDE_WARNING_SECONDS: float = 5.0
    WRIST_OUTSIDE_CONFIRM_SECONDS: float = 10.0

    MEDIAPIPE_HEAD_POSE_ENABLED: bool = True
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE: float = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE: float = 0.5
    MEDIAPIPE_FACE_CROP_PADDING: int = 20
    MEDIAPIPE_HEAD_POSE_INTERVAL: int = 5
    MEDIAPIPE_MAX_FACES_PER_FRAME: int = 8
    # Face Mesh instances run in parallel on CPU threads (identical results; 8 is ~3.7x faster than 1).
    MEDIAPIPE_WORKERS: int = 8
    # ReID device: "auto" follows DEVICE (OSNet on CUDA when torchreid + weights are
    # available, else colour histogram); "cpu" forces the colour histogram.
    REID_DEVICE: str = "auto"
    # OSNet weights; unset = osnet_x0_25_msmt17.pt in backend/models/ or models/.
    REID_WEIGHTS: str | None = None
    # Width of the annotated live stream / replay video (source frames are downscaled).
    ANNOTATED_MAX_WIDTH: int = 1280
    # Live analysis runs on every Nth source frame (evidence clips keep all frames).
    LIVE_FRAME_STRIDE: int = 3

    # Body orientation (FORWARD/LEFT/RIGHT/DOWN) is diagnostic only: no rule reads it,
    # so it is off by default to save per-frame work.
    ORIENTATION_ENABLED: bool = False
    ORIENTATION_HISTORY_SIZE: int = 7
    ORIENTATION_LEFT_RIGHT_THRESHOLD: float = 0.28
    ORIENTATION_DOWN_THRESHOLD: float = 0.22
    ORIENTATION_BODY_WEIGHT: float = 0.35
    ORIENTATION_EYE_WEIGHT: float = 0.40
    ORIENTATION_EAR_WEIGHT: float = 0.25

    # Comma-separated list of allowed CORS origins (the dashboard runs on 8080).
    CORS_ORIGINS: str = (
        "http://localhost:8080,http://127.0.0.1:8080,"
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
    )

    model_config = SettingsConfigDict(
        # Absolute path: the project-root .env is read regardless of the CWD.
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @model_validator(mode="after")
    def _sync_legacy_aliases(self) -> "Settings":
        # Legacy names alias the YELLOW thresholds. An explicitly configured
        # legacy value wins so old .env files keep working.
        if self.HEAD_TURN_DURATION_SECONDS is None:
            self.HEAD_TURN_DURATION_SECONDS = self.PEEPING_YELLOW
        else:
            self.PEEPING_YELLOW = float(self.HEAD_TURN_DURATION_SECONDS)
        if self.WRIST_OUTSIDE_DURATION_SECONDS is None:
            self.WRIST_OUTSIDE_DURATION_SECONDS = self.HANDS_OFF_YELLOW
        else:
            self.HANDS_OFF_YELLOW = float(self.WRIST_OUTSIDE_DURATION_SECONDS)
        return self


settings = Settings()


@lru_cache(maxsize=1)
def resolve_device() -> str:
    """Return settings.DEVICE, falling back to "cpu" when CUDA is unavailable."""
    device = str(settings.DEVICE or "cpu").strip()
    if device.lower().startswith("cuda") or device.isdigit():
        try:
            import torch

            if not torch.cuda.is_available():
                logging.getLogger(__name__).warning(
                    "DEVICE=%s requested but CUDA is unavailable; falling back to CPU", device
                )
                return "cpu"
        except Exception:  # torch missing/broken -> CPU is the only safe choice
            return "cpu"
    return device


def diagnostic_log_path() -> Path:
    """Tracking diagnostic log file: DIAGNOSTIC_LOG_PATH, else inside LOG_DIR."""
    if settings.DIAGNOSTIC_LOG_PATH:
        return resolve_project_path(settings.DIAGNOSTIC_LOG_PATH)
    return resolve_project_path(settings.LOG_DIR) / "tracking_diagnostic.log"


def resolve_half() -> bool:
    """FP16 inference is only valid on CUDA devices."""
    device = resolve_device()
    return bool(settings.YOLO_HALF) and device != "cpu" and device != "mps"


def resolve_reid_device() -> str:
    """Device for the ReID extractor (see REID_DEVICE)."""
    configured = str(settings.REID_DEVICE or "auto").strip().lower()
    return resolve_device() if configured == "auto" else configured


def resolve_image_size() -> int:
    """YOLO inference size for the resolved device (smaller on CPU)."""
    if resolve_device() == "cpu":
        return min(int(settings.YOLO_IMAGE_SIZE), int(settings.YOLO_IMAGE_SIZE_CPU))
    return int(settings.YOLO_IMAGE_SIZE)
