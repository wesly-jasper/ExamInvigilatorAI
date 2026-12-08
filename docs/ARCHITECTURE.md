# System Architecture — ExamInvigilatorAI

This document describes the system architecture, component responsibilities, AI/ML pipeline, data flows, and deployment model of **ExamInvigilatorAI** based strictly on the repository implementation.

---

## 1. High-Level System Architecture

ExamInvigilatorAI is a two-tier web application:

- **Frontend (`frontend/`)**: A React 19 + TypeScript + Vite + TanStack Start dashboard that provides video upload/sample selection, live MJPEG stream playback, real-time student tracking and incident feed polling, evidence video inspection, and officer review (`CONFIRMED` / `REJECTED`).
- **Backend (`backend/`)**: A FastAPI service running an in-process computer-vision pipeline (YOLO pose detection, Kalman + Hungarian multi-object tracking, optional OSNet/histogram ReID, MediaPipe Face Mesh 3D head pose, behavior fusion, and a deterministic timer-based rule engine) backed by SQLite and local filesystem storage for uploads, processed videos, and evidence clips.

```mermaid
flowchart TB
    subgraph Client["Browser (React + TanStack Start)"]
        UI["ExamInvigilationPage / DemoWorkspace"]
        Hooks["useLiveSession / useEvidenceLibrary / useBackendStatus"]
        APIClient["frontend/src/lib/api.ts"]
        UI --> Hooks --> APIClient
    end

    subgraph DevProxy["Vite Dev / Preview Proxy (Dev Only)"]
        Proxy["/api -> http://127.0.0.1:8000"]
    end

    subgraph Backend["FastAPI Backend (backend/app/main.py)"]
        Middleware["UploadLimitMiddleware -> CORSMiddleware -> LoggingMiddleware"]
        Router["API Router (/api/v1)"]
        LiveAPI["live.py / clips.py / video.py / violations.py / health.py"]
        Runtime["runtime.py (SharedDetector, SessionSlots, FrameHub)"]
        Services["RuleEngine / ViolationService / EvidenceManager"]
        Middleware --> Router --> LiveAPI
        LiveAPI --> Runtime
        LiveAPI --> Services
    end

    subgraph AI["AI / CV Pipeline (backend/app/ai/)"]
        VideoEng["VideoManager / OpenCVCapture / RollingOriginalBuffer"]
        YOLO["YOLODetector (yolo26n-pose.pt)"]
        Tracker["TrackingManager (Kalman + Hungarian + ReID + HeadPose)"]
        Behavior["BehaviorFusion + HeadPose3D (MediaPipe) + Orientation"]
        VideoEng --> YOLO --> Tracker --> Behavior
    end

    subgraph Storage["Local Persistence"]
        SQLite[("SQLite (backend/data/invigilation.sqlite3)")]
        Uploads["uploads/ & sample_clips/"]
        Clips["clips/evidence/ & clips/processed/"]
        Logs["logs/app.log"]
    end

    APIClient -->|"HTTP / MJPEG (Dev)"| Proxy --> Middleware
    APIClient -->|"HTTP / MJPEG (Prod via VITE_API_URL)"| Middleware
    Runtime --> VideoEng
    Services --> SQLite
    Services --> Clips
    LiveAPI --> Uploads
```

---

## 2. Backend Architecture (`backend/app/`)

### 2.1 Application Entry & Middleware Stack
- **`backend/app/main.py`**: Creates the `FastAPI` instance with `lifespan`, registers global exception handlers (`app_exception_handler`, `global_exception_handler`), sets up middlewares, and mounts `api_router` under `/api/v1`.
- **Middleware order** (`backend/app/middleware/setup.py`):
  1. `UploadLimitMiddleware` (innermost): Inspects `Content-Length` on `POST .../video/upload` and rejects payloads exceeding `MAX_UPLOAD_MB` + 1 MB multipart overhead with `413 Payload Too Large` before multipart parsing.
  2. `CORSMiddleware`: Allows `settings.cors_origins` with credentials, all methods, and all headers.
  3. `LoggingMiddleware` (outermost): Logs incoming requests and responses via Loguru.
- **Lifespan (`backend/app/core/lifespan.py`)**:
  - **Startup**: Unless `INVIGILATION_TESTING=1`, runs `violation_service.cleanup_old_evidence()` in a worker thread to prune evidence, violations, processed videos, and uploads older than `EVIDENCE_RETENTION_DAYS` (14 days by default).
  - **Shutdown**: Calls `shutdown_live_sessions(timeout=20.0)` to stop running live sessions, finalize open incidents, transcode annotated videos, and join background evidence-writer threads.

### 2.2 Runtime & Concurrency (`backend/app/services/runtime.py`)
- **`SharedDetector`**: Lazily loads a single `YOLODetector` instance protected by `_load_lock` and serializes `detect()` / `detect_batch()` calls across concurrent sessions via `_infer_lock`.
- **`SessionSlots`**: Enforces `MAX_CONCURRENT_SESSIONS` (default `2`) across both `/api/v1/live` and `/api/v1/clips` analysis jobs.
- **`FrameHub` + `mjpeg_stream`**: Publishes the latest JPEG-encoded annotated frame with a monotonic sequence number so multiple MJPEG viewers can stream `/api/v1/live/{session_id}/stream` without consuming frames from each other.
- **`prune_finished_sessions`**: Evicts completed in-memory session dictionaries after `SESSION_TTL_SECONDS` (default `600.0` s).

---

## 3. AI / ML Pipeline & Data Flow

### 3.1 Per-Frame Live Analysis Pipeline (`backend/app/api/v1/live.py`)

```mermaid
flowchart LR
    Src["MP4 / Camera Source"] --> Cap["OpenCVCapture + VideoManager"]
    Cap -->|"Every frame"| Buf["RollingOriginalBuffer (JPEG, 20s)"]
    Cap -->|"Every Nth frame (LIVE_FRAME_STRIDE=3)"| Det["SharedDetector (YOLODetector: yolo26n-pose.pt)"]
    Det -->|"Suppress same-person duplicates"| Trk["TrackingManager (Kalman + Hungarian + ReID)"]
    Trk -->|"CONFIRMED / TENTATIVE / LOST"| Head["HeadPoseEstimator (keypoints) + MediaPipe Face Mesh (3D solvePnP)"]
    Trk --> Beh["BehaviorFusion (wrist containment, movement, orientation)"]
    Head --> Beh
    Beh --> Rules["RuleEngine.evaluate() (HANDS_OFF_DESK, PEEPING, ITEM_EXCHANGE)"]
    Rules -->|"YELLOW / RED / ENDED"| VS["ViolationService.upsert_event() -> SQLite"]
    Rules -->|"On RED -> ENDED"| EM["EvidenceManager (async thread) -> H.264 MP4 + metadata.json"]
    Trk --> Render["Annotated Frame -> FrameHub (MJPEG) + Processed MP4"]
```

### 3.2 AI/ML Modules (`backend/app/ai/`)
1. **Video Capture & Buffering (`backend/app/ai/video/`)**:
   - `OpenCVCapture` & `VideoEngine`/`VideoManager`: Runs a background capture thread feeding a bounded `frame_queue`. Assigns media-timeline timestamps for prerecorded files and wall-clock timestamps for live camera/stream sources.
   - `RollingOriginalBuffer`: Keeps `EVIDENCE_BUFFER_SECONDS` (20 s) of JPEG-encoded original frames in memory. Events pin frame windows while waiting for `EVIDENCE_POST_SECONDS` (5 s) after an incident ends.
2. **Detection (`backend/app/ai/detector/yolo.py`)**:
   - `YOLODetector` loads `models/yolo26n-pose.pt` (17 COCO keypoints).
   - `suppress_same_person()` removes duplicate upper-body/full-body detections for the same student using box containment (`>= 0.8`) and head/shoulder keypoint proximity (`< 0.20`).
3. **Multi-Object Tracking (`backend/app/ai/tracker/`)**:
   - `Kalman` (`kalman.py`) + `CostCalculator` (`cost.py`) + `HungarianMatcher` (`matcher.py`): Combines IoU and scale-normalized center distance with hard gating.
   - `LightweightReIDExtractor` (`reid.py`): Uses OSNet (`osnet_x0_25_msmt17.pt`) on CUDA when available, or a 32-bin-per-channel color histogram fallback on CPU, as an appearance tie-breaker for ambiguous matches and orphan rescue.
   - `HeadPoseEstimator` (`head_pose.py`): Fast per-frame nose-offset geometry from COCO head keypoints.
4. **Behavior Analysis (`backend/app/ai/behavior/`)**:
   - `head_pose_3d.py`: MediaPipe Face Mesh (`backend/app/models/face_landmarker.task` / Face Mesh with 468 landmarks + `cv2.solvePnP`) running periodically (`MEDIAPIPE_HEAD_POSE_INTERVAL=5`) in parallel CPU worker threads (`MEDIAPIPE_WORKERS=8`) for accurate 3D yaw/pitch/roll.
   - `orientation.py`: Weighted keypoint fusion (body 0.35, eye 0.40, ear 0.25) with temporal majority vote. Diagnostic only (`ORIENTATION_ENABLED=false` by default).
   - `fusion.py`: Aggregates head pose, body pose, movement, and wrist containment (`INSIDE`, `OUTSIDE`, `UNKNOWN`) into `StudentBehaviorState`.

### 3.3 Rule Engine & Incident Lifecycle (`backend/app/services/rule_engine.py`)
All rule timing uses **media/frame timestamps**, never wall-clock time.

| Rule ID | Condition (without calibration) | Condition (with `DESK_CALIBRATION_FILE`) | Default YELLOW | Default RED | RED Severity |
|---|---|---|---|---|---|
| `HANDS_OFF_DESK` | Wrist `OUTSIDE` reach margin (`0.75` × shoulder width) | Wrist outside student's assigned desk polygon | `1.0s` (`1.0s` calibrated) | `3.0s` (`3.0s` calibrated) | `medium` |
| `PEEPING` | Head yaw deviates `>= 30°` from student's learned baseline | Same | `1.0s` | `3.0s` | `high` |
| `ITEM_EXCHANGE` | Wrist within `0.25` × mean box width of neighbour's wrist | Wrist inside a neighbouring student's desk polygon | `1.0s` | `3.0s` | `high` |

```mermaid
stateDiagram-v2
    [*] --> GREEN: Condition normal
    GREEN --> candidate: Held >= YELLOW threshold (Severity: MEDIUM)
    candidate --> GREEN: Condition clears (Event ENDED, not counted as violation)
    candidate --> active: Held >= RED threshold (Same event_id upgraded)
    active --> ended: Condition clears / track lost > RULE_GAP_RESET_SECONDS / session ends
    ended --> [*]: EvidenceManager writes H.264 MP4 + metadata.json
```

---

## 4. Frontend Architecture (`frontend/src/`)

The frontend is built with **Vite 8**, **React 19**, **TypeScript**, **Tailwind CSS v4**, and **TanStack Start / TanStack Router** (configured with Nitro's `cloudflare-module` preset for production builds).

- **Routes (`frontend/src/routes/`)**:
  - `__root.tsx`: Root HTML shell, metadata, Manrope font, 404 and error boundaries.
  - `index.tsx`: Renders `ExamInvigilationPage` (`StorySections` + `DemoWorkspace` + `SiteChrome`).
- **Core Workspace (`frontend/src/components/exam/DemoWorkspace.tsx`)**:
  - Manages three phases via `useLiveSession`: `upload` (`MediaPicker`) → `processing` (`ProcessingView` with MJPEG `LiveStreamPanel`, `LiveEventsPanel`, `PipelineStatusPanel`) → `results` (`ResultsView`, `EvidenceReviewPanel`, `ViolationReport`).
  - `EvidenceLibrary` (`useEvidenceLibrary.ts`): Merges live session events, persisted SQLite violations, and on-disk historical evidence clips.
- **API Client (`frontend/src/lib/api.ts`)**:
  - Uses `VITE_API_URL` in production builds and relative `/api/...` paths in development (proxied by Vite to `http://127.0.0.1:8000`).
  - Uploads MP4s via `XMLHttpRequest` for byte-level upload progress, polls `/api/v1/live/{session_id}/status` with transient-error backoff, and submits officer reviews (`CONFIRMED` / `REJECTED`).

---

## 5. Authentication & Security Model

- **No Authentication / Authorization**: There is currently **no login, JWT, session cookie, or RBAC** on any backend endpoint or frontend route. Anyone with network access to the backend can start sessions, upload videos, view evidence, and submit reviews.
- **Path & ID Validation (`backend/app/core/validation.py`)**: All `session_id`, `event_id`, and `video_id` parameters are validated against `^[A-Za-z0-9_-]{1,64}$` (excluding Windows reserved device names) and verified with `is_within()` to prevent path traversal.
- **Upload Safety**: `UploadLimitMiddleware` enforces `MAX_UPLOAD_MB` via `Content-Length`, and `/api/v1/video/upload` verifies `.mp4` extension, ISO-BMFF `ftyp` header bytes, and streaming byte count.
