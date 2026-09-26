from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "ExamInvigilatorAI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    DATABASE_PATH: str = "backend/data/invigilation.sqlite3"

    YOLO_MODEL: str = "models/yolo26n-pose.pt"
    DEVICE: str = "cuda"
    CONFIDENCE_THRESHOLD: float = 0.20
    YOLO_IMAGE_SIZE: int = 1536
    YOLO_CONFIDENCE: float = 0.20
    YOLO_IOU: float = 0.65
    YOLO_HALF: bool = True
    YOLO_VERBOSE: bool = False
    YOLO_POSE: bool = True

    # Diagnostic mode (temporary, for duplicate/merged-person diagnosis)
    DIAGNOSTIC_MODE: bool = False
    DIAGNOSTIC_START_FRAME: int = 1
    DIAGNOSTIC_END_FRAME: int = 500
    DIAGNOSTIC_LOG_PATH: str = "backend/logs/tracking_diagnostic.log"

    # Phase 7 Evidence Capture
    EVIDENCE_PRE_SECONDS: float = 2.0
    EVIDENCE_POST_SECONDS: float = 2.0
    # Hold pre-roll + the longest current rule interval (4s) so the live
    # evidence writer can retain the requested pre-event frames while it waits
    # for the post-event window.
    EVIDENCE_BUFFER_SECONDS: float = 6.0

    # Phase 9.1 Rules Configuration
    HEAD_YAW_THRESHOLD: float = 20.0  # degrees (legacy yaw, kept for classify_direction compat)
    HEAD_OFFSET_THRESHOLD: float = 0.20  # normalized nose offset (inter-eye/ear) for YOLO-keypoint geometry LEFT/RIGHT
    HEAD_TURN_DURATION_SECONDS: float = 2.0  # seconds continuous persistence
    HEAD_TURN_UNKNOWN_GRACE_SECONDS: float = 0.5
    WRIST_OUTSIDE_DURATION_SECONDS: float = 2.0  # seconds continuous persistence
    WRIST_CONFIDENCE_THRESHOLD: float = 0.30

    # MediaPipe 3D Head Pose (solvePnP) — true yaw/pitch/roll, ~3ms per face
    MEDIAPIPE_HEAD_POSE_ENABLED: bool = True
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE: float = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE: float = 0.5
    MEDIAPIPE_FACE_CROP_PADDING: int = 20  # pixels padding around face ROI

    # Body Orientation Estimator (weighted keypoint fusion)
    ORIENTATION_ENABLED: bool = True
    ORIENTATION_HISTORY_SIZE: int = 7  # temporal smoothing window (majority vote)
    ORIENTATION_LEFT_RIGHT_THRESHOLD: float = 0.28  # weighted score threshold for LEFT/RIGHT
    ORIENTATION_DOWN_THRESHOLD: float = 0.22  # nose-below-eyes ratio for DOWN detection
    ORIENTATION_BODY_WEIGHT: float = 0.35  # weight for body (nose vs shoulder center) signal
    ORIENTATION_EYE_WEIGHT: float = 0.40  # weight for eye asymmetry signal
    ORIENTATION_EAR_WEIGHT: float = 0.25  # weight for ear asymmetry signal

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
