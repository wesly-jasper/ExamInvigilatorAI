# ExamInvigilatorAI — Master README.md

This master README consolidates the complete contents of the project's four documentation files into one document. The source documentation is preserved in full and kept in this order:

1. Project overview, features, technology stack, repository layout, setup, configuration, user guide, testing, security, and troubleshooting
2. System architecture and AI/ML pipeline
3. REST and MJPEG API reference
4. Database schema and filesystem storage

The source sections are reproduced below; no source section has been intentionally omitted.

---

# README — Project Overview, Setup & User Guide

# ExamInvigilatorAI

AI-assisted exam invigilation platform: a **FastAPI** backend analyzes classroom exam video using **YOLO pose detection**, **Kalman + Hungarian multi-object tracking**, **ReID**, **MediaPipe 3D head pose**, and a **deterministic timer-based rule engine**, recording H.264 evidence clips for flagged behavior. A **React + TypeScript + TanStack Start** dashboard displays live annotated MJPEG streams, real-time student telemetry, persisted violations, and an officer review workflow.

> [!IMPORTANT]
> Flags raised by ExamInvigilatorAI are **suspicions for a human invigilator to review**, not proof of malpractice. Accuracy depends on camera angle, lighting, occlusion, and video resolution.

---

## Documentation Index

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — System architecture, component responsibilities, AI/ML pipeline, rule lifecycle, and Mermaid diagrams.
- **[docs/API.md](docs/API.md)** — Complete REST & MJPEG API reference, request/response schemas, and error codes.
- **[docs/DATABASE.md](docs/DATABASE.md)** — SQLite schema, ER diagram, foreign-key cascades, and filesystem storage layout.

---

## Features & Implementation Status

| Feature | Status | Details |
|---|---|---|
| Live Exam Video Analysis (`/api/v1/live/*`) | **Implemented** | Full per-frame CV pipeline, MJPEG stream, lightweight state polling, and full annotated H.264 replay video. |
| Pose Detection & Same-Person Dedup | **Implemented** | `YOLODetector` (`yolo26n-pose.pt`, 17 COCO keypoints) with `suppress_same_person()` duplicate filtering. |
| Multi-Object Tracking & ReID | **Implemented** | Kalman filter + Hungarian assignment (`TrackingManager`) with OSNet (`cuda`) / 32-bin color histogram (`cpu`) ReID tie-breaker. |
| 3D Head Pose & Keypoint Fallback | **Implemented** | MediaPipe Face Mesh (468 landmarks + `cv2.solvePnP`) in parallel CPU workers with per-frame COCO keypoint geometry fallback. |
| Timer-Based Rule Engine | **Implemented** | `HANDS_OFF_DESK`, `PEEPING` (relative to per-student yaw baseline), and `ITEM_EXCHANGE`, with `candidate` (YELLOW) → `active` (RED) → `ended` lifecycle. |
| Optional Desk Calibration | **Implemented** | Polygon-based desk mapping via `DESK_CALIBRATION_FILE` (scaled from `DESK_CALIBRATION_WIDTH` × `DESK_CALIBRATION_HEIGHT`). |
| Evidence Clip Recording & Retention | **Implemented** | `RollingOriginalBuffer` + `EvidenceManager` encodes cropped H.264 MP4 clips + `metadata.json` and prunes data older than `EVIDENCE_RETENTION_DAYS`. |
| Video Upload & Sample Selection | **Implemented** | Streaming MP4 upload (`POST /api/v1/video/upload`) with `ftyp` header check and `MAX_UPLOAD_MB` enforcement. |
| Officer Review & Evidence Library | **Implemented** | Persisted `CONFIRMED` / `REJECTED` decisions with reviewer name & notes (`violation_reviews` table) + unified live/persisted/historical UI. |
| Clip-Only Testing Endpoints (`/api/v1/clips/*`) | **Implemented** | Lightweight detector+tracker preview and on-disk history browser. |
| Body Orientation (`OrientationEstimator`) | **Partial / Diagnostic** | Implemented in `backend/app/ai/behavior/orientation.py`, but `ORIENTATION_ENABLED=false` by default and not used by any rule. |
| `TemporalHistory` Service | **Partial / Unused in Live** | Implemented and unit-tested in `backend/app/services/temporal_history.py`, but not wired into `live.py`. |
| Live Camera / RTSP in Web UI | **Partial (Backend Only)** | `VideoEngine` supports camera indices and RTSP/HTTP streams, but the web UI only starts sessions from `sample_clips/` or uploaded `.mp4` files. |
| Authentication & Authorization | **Not Implemented** | All endpoints and UI routes are unauthenticated. |
| Phone / Prohibited Object Detection | **Not Implemented** | No object-detection rule exists; only pose, head-pose, wrist-reach, and wrist-proximity rules are implemented. |

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, Loguru | Async REST/MJPEG server, settings management, structured logging |
| **Computer Vision & ML** | Ultralytics (`yolo26n-pose.pt`), PyTorch, OpenCV (`opencv-contrib-python`), MediaPipe (`0.10.21`), FilterPy, SciPy, NumPy (`<2`) | Pose estimation, Kalman/Hungarian tracking, 3D head pose (`solvePnP`), appearance ReID |
| **Media Encoding** | `imageio-ffmpeg` (or system `ffmpeg`) | H.264 (`yuv420p`, `faststart`) transcoding for browser-playable evidence and replay clips |
| **Database** | SQLite (`sqlite3`, WAL mode) | Persistence for `violations`, `evidence`, and `violation_reviews` |
| **Frontend** | React 19, TypeScript 5.8, Vite 8, TanStack Start / Router, Nitro (`cloudflare-module`), Tailwind CSS v4, Radix UI, Lucide Icons, GSAP, Lenis | Interactive dashboard, live MJPEG viewer, evidence library, and review UI |
| **Testing & CI** | `pytest`, `httpx`, ESLint, Prettier, TypeScript (`tsc`), GitHub Actions | Backend unit/API tests, frontend typecheck/lint/build CI |

---

## Repository Layout

```text
ExamInvigilatorAI/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint
│   │   ├── api/v1/                  # health, live, clips, video, violations, live_overlay
│   │   ├── ai/
│   │   │   ├── video/               # OpenCVCapture, VideoEngine, RollingOriginalBuffer
│   │   │   ├── detector/            # YOLODetector + same-person suppression
│   │   │   ├── tracker/             # Kalman + Hungarian tracker, ReID, keypoint head pose
│   │   │   └── behavior/            # MediaPipe 3D head pose, orientation, BehaviorFusion
│   │   ├── services/                # RuleEngine, ViolationService, EvidenceManager, runtime
│   │   ├── config/settings.py       # Pydantic settings (reads root .env)
│   │   ├── core/                    # Lifespan, exception handlers, validation, logging
│   │   ├── middleware/              # UploadLimitMiddleware, CORS, LoggingMiddleware
│   │   └── models/                  # face_landmarker.task (tracked)
│   ├── requirements.txt             # Backend runtime dependencies
│   └── requirements-dev.txt         # Runtime + pytest, httpx
├── frontend/                        # React + TypeScript + Vite + TanStack Start
│   ├── src/
│   │   ├── components/exam/         # DemoWorkspace, ExamInvigilationPage, demo/*
│   │   ├── hooks/                   # use-backend-status.ts, use-exam-samples.ts
│   │   ├── lib/api.ts               # Backend API client
│   │   ├── routes/                  # __root.tsx, index.tsx
│   │   └── types/exam.ts
│   ├── package.json
│   └── vite.config.ts
├── calibration/desks.example.json   # Example desk polygon calibration
├── docs/                            # ARCHITECTURE.md, API.md, DATABASE.md
├── scripts/                         # Standalone OpenCV demos, benchmarks, checks
├── tests/                           # Pytest suite
├── .env.example                     # Backend environment template
└── requirements.txt                 # Delegates to backend/requirements.txt
```

Runtime directories (`backend/data/`, `clips/`, `uploads/`, `logs/`) are created automatically and git-ignored.

---

## Setup & Execution Guide

### Prerequisites
- **Python 3.11** (CI uses 3.11; Python 3.10+ compatible)
- **Node.js 22+** and **npm**
- **Optional**: NVIDIA GPU with CUDA for accelerated YOLO & OSNet ReID inference
- **Optional**: System `ffmpeg` on `PATH` (otherwise `imageio-ffmpeg` provides a bundled binary)

### 1. Python Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU-only machines: install the CPU PyTorch wheel first to avoid multi-GB CUDA downloads
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
```

**Linux / macOS (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU-only machines:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
```

> [!NOTE]
> For NVIDIA GPUs, install the CUDA PyTorch wheel matching your driver (e.g., `--index-url https://download.pytorch.org/whl/cu121`) instead of the CPU index. NumPy is pinned `<2` for `mediapipe==0.10.21` and OpenCV 4.x compatibility.

### 2. Model Weights & Sample Videos

Download `yolo26n-pose.pt` into `models/` (git-ignored):

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
python -c "from ultralytics import YOLO; YOLO('yolo26n-pose.pt')"
Move-Item yolo26n-pose.pt models\
```

**Linux / macOS (bash):**
```bash
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolo26n-pose.pt')"
mv yolo26n-pose.pt models/
```

Place `.mp4` exam videos in `sample_clips/` at the repository root (or upload them later via the web UI).

### 3. Environment Configuration

Copy the root `.env.example` to `.env` (the backend always reads `<repo>/.env` regardless of working directory):

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```
```bash
# Linux / macOS
cp .env.example .env
```

### 4. Start Backend & Frontend

**Terminal 1 — Backend (from `backend/`):**
```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```
*(Or from repo root: `uvicorn app.main:app --app-dir backend --reload --port 8000`)*
Verify at `http://127.0.0.1:8000/api/v1/health` and Swagger UI at `http://127.0.0.1:8000/docs`.

**Terminal 2 — Frontend (from `frontend/`):**
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:8080**. In development, Vite proxies `/api` to `http://127.0.0.1:8000`.

### 5. Standalone OpenCV Demo Scripts (No Web Server Required)
```bash
python scripts/detect_only.py
python scripts/person_detection_tracking_demo.py
python scripts/suspicious_track.py --video sample_clips/clip5.mp4 --device cpu
python scripts/visualize_invigilation.py --video sample_clips/clip5.mp4 --max-frames 300
```

---

## Configuration & Environment Variables

All backend settings are defined in [`backend/app/config/settings.py`](backend/app/config/settings.py) and can be overridden in `<repo>/.env` or process environment variables.

### Backend Variables (`.env`)

| Variable | Purpose | Required | Default / Example |
|---|---|---|---|
| `APP_NAME` | FastAPI application title | No | `ExamInvigilatorAI` |
| `APP_VERSION` | Application version | No | `1.0.0` |
| `DEBUG` | Enable debug logging | No | `false` |
| `YOLO_MODEL` | Path to YOLO pose weights | No | `models/yolo26n-pose.pt` |
| `DEVICE` | Inference device (`cuda`, `cuda:0`, `cpu`; auto-falls back to `cpu`) | No | `cuda` |
| `YOLO_IMAGE_SIZE` | YOLO inference size on GPU | No | `1536` |
| `YOLO_IMAGE_SIZE_CPU` | Max YOLO inference size on CPU | No | `640` |
| `YOLO_CONFIDENCE` / `YOLO_IOU` | Detection confidence & NMS IoU thresholds | No | `0.20` / `0.65` |
| `YOLO_HALF` | FP16 inference (CUDA only) | No | `true` |
| `REID_DEVICE` / `REID_WEIGHTS` | ReID device (`auto`/`cpu`/`cuda`) and optional OSNet weights path | No | `auto` / `None` |
| `DATABASE_PATH` | SQLite database path | No | `backend/data/invigilation.sqlite3` |
| `EVIDENCE_DIR` | Directory for evidence clips & metadata | No | `clips/evidence` |
| `UPLOAD_DIR` / `MAX_UPLOAD_MB` | Upload directory and max MP4 size in MB | No | `uploads` / `2048` |
| `PROCESSED_VIDEO_DIR` | Directory for full annotated replay videos | No | `clips/processed` |
| `EVIDENCE_PRE_SECONDS` / `EVIDENCE_POST_SECONDS` | Pre/post-event buffer seconds in evidence clips | No | `5.0` / `5.0` |
| `EVIDENCE_RETENTION_DAYS` | Auto-prune evidence, DB rows, uploads, and processed videos (`0` = keep) | No | `14` |
| `MAX_CONCURRENT_SESSIONS` | Max parallel analysis sessions | No | `2` |
| `LIVE_FRAME_STRIDE` | Analyze every Nth frame in live sessions | No | `3` |
| `HANDS_OFF_YELLOW` / `HANDS_OFF_RED` | Hands-off-desk warning / violation seconds | No | `1.0` / `3.0` |
| `PEEPING_YELLOW` / `PEEPING_RED` | Peeping warning / violation seconds | No | `1.0` / `3.0` |
| `ITEM_EXCHANGE_YELLOW` / `ITEM_EXCHANGE_RED` | Item-exchange warning / violation seconds | No | `1.0` / `3.0` |
| `PEEPING_RELATIVE_YAW` / `PEEPING_YAW_DEVIATION` | Compare yaw against per-student baseline & deviation threshold (deg) | No | `true` / `30.0` |
| `DESK_CALIBRATION_FILE` | Optional JSON polygon file (see `calibration/desks.example.json`) | No | `None` |
| `MEDIAPIPE_HEAD_POSE_ENABLED` | Enable MediaPipe 3D head pose estimation | No | `true` |
| `ORIENTATION_ENABLED` | Enable diagnostic body orientation estimation | No | `false` |
| `LOG_DIR` | Log output directory | No | `logs` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | No | `http://localhost:8080,http://127.0.0.1:8080,...` |

### Frontend Variables (`frontend/.env`)

| Variable | Purpose | Required | Default / Example |
|---|---|---|---|
| `VITE_API_URL` | Backend base URL (no trailing slash). Leave empty in dev (Vite proxies `/api`). **Required** in production builds. | Prod only | `https://api.example.com` |

---

## User Guide

1. **Launch & Verify**: Start backend (`:8000`) and frontend (`:8080`). The top status bar in the **Analysis console** displays `Backend connected` when `/api/v1/health` succeeds.
2. **Select or Upload Video**: In the upload phase (`MediaPicker`), choose an existing `.mp4` from `sample_clips/` / previous uploads, or drag-and-drop a new `.mp4` (up to `MAX_UPLOAD_MB`). Click **Start Analysis**.
3. **Monitor Live Processing**: During `processing`, view the live annotated MJPEG stream, per-student tracking telemetry (head direction, wrist status, active/warning rules), frame progress, and live incident feed.
4. **Inspect Results & Review Evidence**: Once complete (and after H.264 finalization), review the full annotated replay video, inspect cropped evidence clips for each RED violation, and submit **Confirm** (`CONFIRMED`) or **Reject** (`REJECTED`) officer review decisions with notes.
5. **Browse Evidence Library**: Use the Evidence Library below the workspace to filter and inspect persisted SQLite violations and on-disk historical evidence clips.

---

## Testing, Linting & Production Build

### Backend Tests
```powershell
# Windows (PowerShell)
$env:INVIGILATION_TESTING='1'; $env:DEVICE='cpu'; python -m pytest -q
```
```bash
# Linux / macOS
INVIGILATION_TESTING=1 DEVICE=cpu python -m pytest -q
```
*Note: `tests/conftest.py` isolates the DB, evidence, uploads, and logs to a temporary directory. Tests requiring `models/yolo26n-pose.pt` or `sample_clips/` skip automatically if absent.*

### Frontend Typecheck, Lint & Production Build
```bash
cd frontend
npx tsc --noEmit
npm run lint
VITE_API_URL=https://api.example.com npm run build
```
Production builds use Nitro (`cloudflare-module` preset by default in `frontend/vite.config.ts`). Ensure `CORS_ORIGINS` on the backend includes your deployed frontend origin.

---

## Security & Quality Audit Summary

- **No Authentication**: All API endpoints are open without authentication or RBAC; deploy only on trusted networks or behind an authenticating reverse proxy.
- **Path Traversal & ID Validation**: `require_safe_id()` and `is_within()` strictly validate `session_id`, `event_id`, and `video_id` before filesystem access.
- **Upload Validation**: `UploadLimitMiddleware` checks `Content-Length` early (`413`), and `/api/v1/video/upload` verifies `.mp4` extension, `ftyp` magic bytes, and streaming byte count.
- **Exception Handling**: Global exception handler returns sanitized `"Internal Server Error"` without leaking stack traces to clients while preserving CORS headers.

---

## Troubleshooting

- **`Backend offline` in UI**: Ensure `uvicorn app.main:app --reload --port 8000` is running and `http://127.0.0.1:8000/api/v1/health` returns `healthy`.
- **`429 Too many concurrent sessions`**: `MAX_CONCURRENT_SESSIONS` (default `2`) is reached; stop an active session or wait for completion.
- **`425` when fetching processed video**: The backend is still transcoding `mp4v` → H.264 via `ffmpeg`; wait a few seconds and retry.
- **NumPy / MediaPipe import errors**: Ensure `numpy>=1.26,<2` and `mediapipe==0.10.21` are installed in the same virtual environment.
- **Slow CPU inference**: Set `DEVICE=cpu` and keep `YOLO_IMAGE_SIZE_CPU=640` and `LIVE_FRAME_STRIDE=3` (or higher).


---

# System Architecture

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


---

# API Reference

# API Reference — ExamInvigilatorAI

All endpoints are served under the `/api/v1` prefix by the FastAPI backend (`backend/app/main.py`).

- **Base URL (local development)**: `http://127.0.0.1:8000/api/v1`
- **Interactive OpenAPI / Swagger UI**: `http://127.0.0.1:8000/docs`
- **Authentication**: None. All endpoints are unauthenticated (run on a trusted network only).

---

## Common Error Format

Unhandled errors and `AppException` responses return:

```json
{
  "success": false,
  "detail": "Error description",
  "message": "Error description",
  "error": null
}
```

Standard FastAPI `HTTPException` responses return `{"detail": "..."}`. Validation errors (`422`) return FastAPI's standard validation detail array.

---

## 1. Health

### `GET /api/v1/health`
Returns backend health status, service version, and configured upload limit.

- **Response (`200 OK`)**:
```json
{
  "success": true,
  "message": "Health check successful",
  "data": {
    "status": "healthy",
    "service": "ExamInvigilatorAI Backend",
    "version": "1.0.0",
    "max_upload_mb": 2048
  }
}
```

---

## 2. Video Samples & Uploads

### `GET /api/v1/video/samples`
Lists `.mp4` videos in `sample_clips/` and `settings.UPLOAD_DIR` (`uploads/`).

- **Response (`200 OK`)**:
```json
[
  {
    "id": "clip5",
    "name": "clip5.mp4",
    "path": "sample_clips/clip5.mp4",
    "size_mb": 14.25,
    "exists": true
  }
]
```

### `GET /api/v1/video/samples/{video_id}`
Streams the specified sample or uploaded MP4 file (`video/mp4`).
- **Errors**: `400` invalid `video_id`, `404` video not found.

### `POST /api/v1/video/upload`
Streams a multipart `.mp4` upload (`file` field) to `settings.UPLOAD_DIR`. Validates `.mp4` extension, ISO-BMFF `ftyp` header, non-empty body, and `settings.MAX_UPLOAD_MB` (also checked early by `UploadLimitMiddleware` via `Content-Length`).

- **Request**: `multipart/form-data` with `file`.
- **Response (`200 OK`)**:
```json
{
  "id": "upload_9f1c2e...",
  "name": "exam_room_1.mp4",
  "path": "uploads/upload_9f1c2e....mp4",
  "size_mb": 42.1,
  "exists": true
}
```
- **Errors**: `400` empty upload, `413` exceeds `MAX_UPLOAD_MB`, `415` not `.mp4` or missing `ftyp` header.

---

## 3. Live Exam Analysis

### `POST /api/v1/live/start`
Starts an asynchronous full-pipeline live analysis session on a sample or uploaded video.

- **Request Body**:
```json
{
  "video_id": "clip5",
  "session_name": "optional_custom_id",
  "max_frames": null
}
```
- **Response (`200 OK`)**:
```json
{
  "session_id": "live_clip5_a1b2c3",
  "stream_url": "/api/v1/live/live_clip5_a1b2c3/stream",
  "state_url": "/api/v1/live/live_clip5_a1b2c3/state",
  "video_url": "/api/v1/video/samples/clip5",
  "processed_video_url": "/api/v1/live/live_clip5_a1b2c3/processed-video",
  "total_frames": 1800,
  "message": "Live exam started for clip5 session live_clip5_a1b2c3"
}
```
- **Errors**: `400` invalid ID, `404` video not found, `409` session ID already exists, `422` invalid `max_frames`, `429` `MAX_CONCURRENT_SESSIONS` reached.

### `GET /api/v1/live/{session_id}/stream`
Streams annotated frames as `multipart/x-mixed-replace; boundary=frame` (MJPEG).
- **Errors**: `400` invalid `session_id`, `404` session not found.

### `GET /api/v1/live/{session_id}/status`
Returns full session status, frame progress, throughput metrics, active student tracks, and the live incident feed (up to 100 latest events, including YELLOW warnings).
- **Session `state` values**: `starting`, `running`, `stopping`, `stopped`, `finalizing`, `completed`, `error`.
- **Errors**: `400` invalid `session_id`, `404` session not found.

### `GET /api/v1/live/{session_id}/state`
Returns lightweight current AI state (`frame_id`, `timestamp`, `fps`, `processing_fps`, `students`, `violations`, `video_width`, `video_height`, `processing_latency_ms`).

### `GET /api/v1/live/{session_id}/processed-video`
Downloads/streams the full annotated H.264 MP4 generated for the session (`clips/processed/{session_id}.mp4`).
- **Errors**: `404` session/video not found, `409` video creation failed, `425` video is still being finalized/transcoded.

### `DELETE /api/v1/live/{session_id}`
Requests a running live session to stop.
- **Response (`200 OK`)**: `{"message": "Session <id> stopping", "state": "stopping"}`

---

## 4. Session Aliases (`/api/v1/sessions`)

Convenience aliases forwarding to the `/api/v1/live` handlers and violation listing:

| Method | Endpoint | Forwards To |
|---|---|---|
| `POST` | `/api/v1/sessions` | `POST /api/v1/live/start` |
| `POST` | `/api/v1/sessions/start` | `POST /api/v1/live/start` |
| `POST` | `/api/v1/sessions/{session_id}/start?video_id=clip5` | `POST /api/v1/live/start` |
| `POST` | `/api/v1/sessions/{session_id}/stop` | `DELETE /api/v1/live/{session_id}` |
| `DELETE` | `/api/v1/sessions/{session_id}` | `DELETE /api/v1/live/{session_id}` |
| `GET` | `/api/v1/sessions/{session_id}/status` | `GET /api/v1/live/{session_id}/status` |
| `GET` | `/api/v1/sessions/{session_id}/state` | `GET /api/v1/live/{session_id}/state` |
| `GET` | `/api/v1/sessions/{session_id}/violations` | Filtered `GET /api/v1/violations` |

---

## 5. Violations & Officer Review

### `GET /api/v1/violations`
Lists persisted incidents from SQLite. By default only incidents that reached `RED` are returned (`include_warnings=true` includes `YELLOW`-only warnings).

- **Query Parameters**:
  - `student_id` (`int`), `rule_id` (`str`), `event_type` (`str`), `status` (`str`), `severity` (`str`), `session_id` (`str`)
  - `start_time` (`float`), `end_time` (`float`) — overlap filter
  - `limit` (`int`, default `50`, `0..1000`), `offset` (`int`, default `0`, `>=0`)
  - `include_warnings` (`bool`, default `false`)
- **Response (`200 OK`)**: `ViolationListResponse` (`total`, `limit`, `offset`, `violations[]`).

### `GET /api/v1/violations/summary`
Returns aggregate counts (`total_violations`, `violations_by_rule`, `violations_by_severity`, `violations_by_student`, `violations_by_status`, `violations_by_session`, `total_warnings`).

### `GET /api/v1/violations/{event_id}`
Returns a single `ViolationResponse` by `event_id`. (`404` if not found).

### `GET /api/v1/violations/{event_id}/review`
Returns the persisted officer review decision for `event_id`. (`404` if not reviewed).

### `POST /api/v1/violations/{event_id}/review`
Persists or updates an officer review decision.

- **Request Body**:
```json
{
  "action": "CONFIRMED",
  "reviewer": "invigilator_1",
  "notes": "Student looked at neighbor's desk for 4 seconds."
}
```
  - `action` must be `"CONFIRMED"` or `"REJECTED"`.
- **Response (`200 OK`)**:
```json
{
  "status": "saved",
  "violation_id": "...",
  "review_status": "CONFIRMED",
  "review": {
    "event_id": "...",
    "reviewer": "invigilator_1",
    "action": "CONFIRMED",
    "notes": "...",
    "reviewed_at": 1730000000.0
  }
}
```

### `GET /api/v1/violations/{event_id}/evidence`
Returns evidence availability flags (`available`, `video_exists`, `metadata_exists`), relative `video_path`, `video_url`, and `metadata_url`.

### `GET /api/v1/violations/{event_id}/metadata`
Returns the event's `metadata.json` (sanitized so no absolute server paths are exposed).

### `GET /api/v1/violations/{event_id}/evidence/video`
Streams `original_evidence.mp4` (`video/mp4`) from disk (or legacy SQLite `BLOB` if present).

---

## 6. Clips & Historical Evidence (`/api/v1/clips`)

Lightweight clip-testing endpoints (detector + tracker only, no rule engine) and on-disk evidence history:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/clips` | List `.mp4` files in `sample_clips/` |
| `POST` | `/api/v1/clips/process` | Synchronous clip detection/tracking (`max_frames` capped at 500, optional synthetic event) |
| `POST` | `/api/v1/clips/live/start` | Start live MJPEG clip-only stream (max 500 frames) |
| `GET` | `/api/v1/clips/live/{session_id}/stream` | MJPEG stream for clip-only session |
| `GET` | `/api/v1/clips/live/{session_id}/status` | Status for clip-only session |
| `DELETE` | `/api/v1/clips/live/{session_id}` | Stop clip-only session |
| `GET` | `/api/v1/clips/preview/{session_id}` | Download `preview_annotated.mp4` (`425` while writing) |
| `GET` | `/api/v1/clips/history` | Paginated list (`limit` `1..500`, `offset`) of evidence directories under `EVIDENCE_DIR` |
| `GET` | `/api/v1/clips/history/{session_id}/{event_id}/video` | Stream `original_evidence.mp4` directly from disk without requiring a DB row |


---

# Database Schema & Storage

# Database Schema & Storage — ExamInvigilatorAI

ExamInvigilatorAI uses **SQLite** (via Python's standard `sqlite3` module in `backend/app/services/violation_service.py`) for structured persistence, paired with local filesystem directories for video and JSON artifacts.

- **Database file**: `settings.DATABASE_PATH` (default: `backend/data/invigilation.sqlite3`, resolved relative to the repository root).
- **Journal mode**: `WAL` (`PRAGMA journal_mode=WAL`).
- **Foreign keys**: Enforced per connection (`PRAGMA foreign_keys=ON`).
- **Migrations**: Managed inline in `ViolationService._initialize_database()` using `CREATE TABLE IF NOT EXISTS` and `PRAGMA table_info(evidence)` checks (no Alembic/external migration tool).

---

## Entity-Relationship Diagram

```mermaid
erDiagram
    violations ||--o| evidence : "has (ON DELETE CASCADE)"
    violations ||--o| violation_reviews : "reviewed by (ON DELETE CASCADE)"

    violations {
        TEXT event_id PK "UUID / safe ID"
        TEXT session_id "NOT NULL"
        TEXT event_json "NOT NULL (serialized MalpracticeEvent)"
        REAL registered_at "NOT NULL (epoch seconds)"
    }

    evidence {
        TEXT event_id PK,FK "REFERENCES violations(event_id) ON DELETE CASCADE"
        TEXT session_id "NOT NULL"
        TEXT metadata_json "NOT NULL (sanitized metadata)"
        BLOB video "Nullable (legacy inline MP4 bytes)"
        TEXT video_path "Nullable (relative path under EVIDENCE_DIR)"
        REAL created_at "NOT NULL (epoch seconds)"
    }

    violation_reviews {
        TEXT event_id PK,FK "REFERENCES violations(event_id) ON DELETE CASCADE"
        TEXT reviewer "NOT NULL"
        TEXT action "NOT NULL CHECK(action IN ('CONFIRMED','REJECTED'))"
        TEXT notes "NOT NULL DEFAULT ''"
        REAL reviewed_at "NOT NULL (epoch seconds)"
    }
```

---

## Tables

### 1. `violations`
Stores one row per `MalpracticeEvent` incident. Incidents are upserted as they transition from `candidate` (YELLOW) → `active` (RED) → `ended`.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY` | Unique event identifier (validated safe ID, e.g., UUID4 string) |
| `session_id` | `TEXT` | `NOT NULL` | Live or clip session identifier |
| `event_json` | `TEXT` | `NOT NULL` | JSON-serialized `MalpracticeEvent` dataclass (`student_id`, `rule_id`, `event_type`, `severity`, `status`, `timestamp`, `frame_number`, `start_frame`, `end_frame`, `duration`, `event_start`, `event_end`, `confidence`, `evidence`, `student_b_id`) |
| `registered_at` | `REAL` | `NOT NULL` | Unix epoch seconds when the row was first registered |

**Startup reconciliation**: On backend startup (`close_stale_events=True`), any persisted event not in `ended` status is closed in place (`status = "ended"`) so crashed/restarted runs never leave phantom open incidents.

---

### 2. `evidence`
Links an incident to its recorded evidence clip and metadata.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY`, `REFERENCES violations(event_id) ON DELETE CASCADE` | Associated violation ID |
| `session_id` | `TEXT` | `NOT NULL` | Session ID |
| `metadata_json` | `TEXT` | `NOT NULL` | JSON string of event & student snapshot metadata |
| `video` | `BLOB` | `NULL` | Legacy column for inline MP4 bytes (new rows leave this `NULL`) |
| `video_path` | `TEXT` | `NULL` | Path to `original_evidence.mp4` relative to `EVIDENCE_DIR` (added via inline `ALTER TABLE` if missing) |
| `created_at` | `REAL` | `NOT NULL` | Unix epoch seconds (older DBs may have `TEXT`; queries `CAST(created_at AS REAL)`) |

---

### 3. `violation_reviews`
Stores human invigilator review decisions for violations.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY`, `REFERENCES violations(event_id) ON DELETE CASCADE` | Reviewed violation ID |
| `reviewer` | `TEXT` | `NOT NULL` | Reviewer identifier (defaults to `"unspecified"`) |
| `action` | `TEXT` | `NOT NULL`, `CHECK(action IN ('CONFIRMED', 'REJECTED'))` | Review decision |
| `notes` | `TEXT` | `NOT NULL DEFAULT ''` | Optional reviewer notes (API max 2000 chars) |
| `reviewed_at` | `REAL` | `NOT NULL` | Unix epoch seconds of the latest review |

---

## Filesystem Storage Layout

| Path (configurable via `.env`) | Contents | Retention |
|---|---|---|
| `clips/evidence/<session_id>/<event_id>/original_evidence.mp4` | H.264 MP4 evidence clip (pre + event + post window, cropped to student) | Pruned after `EVIDENCE_RETENTION_DAYS` (default `14`, `0` disables) |
| `clips/evidence/<session_id>/<event_id>/metadata.json` | Event & student snapshot metadata | Pruned with event directory |
| `clips/processed/<session_id>.mp4` | Full annotated H.264 replay video for a live session | Pruned after `EVIDENCE_RETENTION_DAYS` |
| `uploads/upload_<uuid>.mp4` | User-uploaded exam videos | Pruned after `EVIDENCE_RETENTION_DAYS` |
| `sample_clips/*.mp4` | Bundled/local sample exam videos (never pruned) | Manual |

