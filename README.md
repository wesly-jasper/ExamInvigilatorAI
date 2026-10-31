# ExamInvigilationAI

AI-assisted exam invigilation: a FastAPI backend analyses classroom video
(YOLO pose detection, multi-object tracking, head-pose / hand geometry, a
timer-based rule engine) and records evidence clips for flagged behaviour; a
React dashboard shows live sessions, violations and evidence for human review.

> Flags are **suspicions for a human invigilator to review**, not proof of
> malpractice. Accuracy depends on camera angle, lighting and resolution.

---

## Repository layout

```text
ExamInvigilationAI/
├── backend/
│   ├── app/
│   │   ├── main.py              FastAPI app (routes under /api/v1)
│   │   ├── api/v1/              health, live, clips, video, violations, live_overlay
│   │   ├── ai/
│   │   │   ├── video/           capture, frame, rolling buffer, engine
│   │   │   ├── detector/        YOLO pose detector
│   │   │   ├── tracker/         Kalman + Hungarian tracker, ReID, head pose
│   │   │   └── behavior/        body/face/hands/orientation analysers + fusion
│   │   ├── services/            rule_engine, violation_service, evidence_manager, temporal_history
│   │   ├── config/settings.py   all settings (overridable via .env)
│   │   ├── core/ middleware/ schemas/
│   │   └── models/face_landmarker.task   MediaPipe face model (tracked)
│   ├── requirements.txt         runtime dependencies
│   └── requirements-dev.txt     runtime + pytest/httpx
├── frontend/                    React + TypeScript + Vite (TanStack Start)
│   └── src/
│       ├── components/exam/     DemoWorkspace, ExamInvigilationPage, SiteChrome, ...
│       ├── hooks/               use-backend-status.ts, use-exam-samples.ts
│       ├── lib/api.ts           backend API client
│       ├── routes/              file-based routes
│       └── types/exam.ts
├── calibration/desks.example.json   example desk polygon map
├── models/                      YOLO weights (not tracked; see below)
├── sample_clips/                input videos (not tracked)
├── clips/                       generated evidence / demo output (not tracked)
├── scripts/                     demo / visualisation scripts, benchmarks and manual checks
├── tests/                       pytest suite
├── .env.example
└── requirements.txt             -> backend/requirements.txt
```

Runtime data (`backend/data/` SQLite DB, `logs/`, `clips/`, `uploads/`) is
created automatically and git-ignored.

---

## Setup

Requirements: Python 3.11, Node.js 22, optionally an NVIDIA GPU and `ffmpeg`.

### 1. Python environment

PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU-only machines: install the small CPU build of PyTorch first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
```

bash (Linux/macOS/Git Bash):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Git Bash on Windows: source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU only
pip install -r backend/requirements-dev.txt
```

**PyTorch:** `ultralytics` pulls in PyTorch. Without the CPU-index step pip
may download the multi-GB CUDA build. For a GPU, install the wheel matching
your CUDA version instead (e.g. `--index-url https://download.pytorch.org/whl/cu121`).

**OpenCV:** only `opencv-contrib-python` is listed (needed by MediaPipe).
NumPy is pinned `<2` because `mediapipe==0.10.21` and the OpenCV 4.x wheels
are built against NumPy 1.x.

**ffmpeg:** evidence clips are re-encoded to H.264 so they play in every
browser. The `imageio-ffmpeg` requirement ships an ffmpeg binary, so no
system install is needed; an `ffmpeg` on `PATH` is used first if present.

### 2. Model weights

Place the pose model at `models/yolo26n-pose.pt` (git-ignored). The easiest
way is to let Ultralytics download it by name:

```bash
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolo26n-pose.pt')"   # downloads to the CWD
mv yolo26n-pose.pt models/         # PowerShell: Move-Item yolo26n-pose.pt models\
```

The MediaPipe face model `backend/app/models/face_landmarker.task` is tracked
in the repository (and is re-downloaded automatically if missing).

### 3. Sample clips

Put input videos (`.mp4`) in `sample_clips/` at the repository root (e.g.
`sample_clips/clip5.mp4`). They are listed by the dashboard; videos can also
be uploaded from the UI (stored in `uploads/`).

### 4. Configuration file

```bash
cp .env.example .env     # PowerShell: Copy-Item .env.example .env
```

The backend always reads `.env` from the **repository root**, whether it is
started from `backend/` or from the root. Real environment variables override
values in `.env`. Relative paths in settings are resolved against the
repository root. Model weights go in `models/` (`YOLO_MODEL` defaults to
`models/yolo26n-pose.pt`).

---

## Running

### Backend (terminal 1)

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

or from the repository root: `uvicorn app.main:app --app-dir backend --reload --port 8000`.
API docs: <http://127.0.0.1:8000/docs>; health check: `GET /api/v1/health`.

### Frontend (terminal 2)

```powershell
cd frontend
npm install        # or: npm ci
npm run dev
```

Open <http://localhost:8080>. In development Vite proxies `/api` to
`http://127.0.0.1:8000`. For production builds (`npm run build`) set
`VITE_API_URL` to the backend origin, e.g.
`VITE_API_URL=https://invigilation.example.edu npm run build`, and add the
frontend origin to `CORS_ORIGINS` in `.env`.

### Tests

From the repository root:

```bash
pytest
```

Tests that need model weights or sample videos are skipped when those files
are absent (CI sets `INVIGILATION_TESTING=1`). `tests/conftest.py` points the
database, evidence, uploads, processed videos and logs at a temporary
directory and disables retention cleanup, so running the suite never touches
your real data.

### Demo scripts

Standalone OpenCV demos (no backend needed), defaulting to
`models/yolo26n-pose.pt` and `sample_clips/clip5.mp4`:

```bash
python scripts/detect_only.py                    # pose detection only
python scripts/person_detection_tracking_demo.py # detection + ByteTrack
python scripts/suspicious_track.py --video path/to/clip.mp4 --device cpu
python scripts/visualize_invigilation.py --video sample_clips/clip5.mp4 --max-frames 300
```

`--model`, `--video` and `--device` (default: CUDA if available, else CPU)
override the defaults. Press `S` for a screenshot, `Q`/`Esc` to quit.

---

## Configuration

All settings live in `backend/app/config/settings.py` and can be overridden in
`.env`. The most relevant:

| Setting | Default | Meaning |
|---|---|---|
| `YOLO_MODEL` | `models/yolo26n-pose.pt` | Pose weights path |
| `DEVICE` | `cuda` | `cuda`, `cuda:N` or `cpu`; falls back to CPU if CUDA is unavailable |
| `YOLO_IMAGE_SIZE` | `1536` | Inference resolution (higher = small/far students detected better, slower) |
| `YOLO_IMAGE_SIZE_CPU` | `640` | Upper limit on the inference resolution when running on CPU |
| `YOLO_CONFIDENCE` / `YOLO_IOU` | `0.20` / `0.65` | Detection confidence and NMS IoU |
| `YOLO_HALF` | `true` | FP16 inference (CUDA only) |
| `REID_DEVICE` | `auto` | Appearance ReID device; `auto` follows the detector, `cpu` forces the colour-histogram fallback |
| `DATABASE_PATH` | `backend/data/invigilation.sqlite3` | SQLite store for violations and evidence |
| `EVIDENCE_DIR` | `clips/evidence` | Evidence clip output directory |
| `EVIDENCE_PRE_SECONDS` / `EVIDENCE_POST_SECONDS` | `5` / `5` | Video kept before/after an event |
| `UPLOAD_DIR` / `MAX_UPLOAD_MB` | `uploads` / `2048` | Uploaded videos and their size limit (also enforced by the web app, which reads it from `/api/v1/health`) |
| `EVIDENCE_RETENTION_DAYS` | `14` | Evidence, violations, processed videos (`clips/processed`) and uploads older than this are deleted at startup and periodically; `0` keeps everything |
| `MAX_CONCURRENT_SESSIONS` | `2` | Parallel live analysis sessions |
| `LIVE_FRAME_STRIDE` | `3` | Analyse every Nth frame in live sessions (evidence clips keep every frame); use `1` on a fast GPU |
| `PEEPING_RELATIVE_YAW` / `PEEPING_YAW_DEVIATION` | `true` / `30` | Peeping = head turned this many degrees away from the student's own baseline |
| `HANDS_OFF_YELLOW` / `HANDS_OFF_RED` | `2.0` / `3.0` | Hands-off-desk warning / violation seconds |
| `PEEPING_YELLOW` / `PEEPING_RED` | `2.0` / `3.0` | Peeping warning / violation seconds |
| `ITEM_EXCHANGE_YELLOW` / `ITEM_EXCHANGE_RED` | `1.5` / `2.0` | Item-exchange warning / violation seconds |
| `ITEM_EXCHANGE_WRIST_DISTANCE` | `0.25` | Without desk calibration: wrists closer than this x person-box width count as an exchange (`0` disables) |
| `WRIST_REACH_MARGIN` | `0.75` | Without desk calibration: a wrist this many shoulder-widths beyond the shoulders is "off the desk" |
| `WRIST_OUTSIDE_WARNING_SECONDS` / `WRIST_OUTSIDE_CONFIRM_SECONDS` | `5` / `10` | Hands-off warning / violation seconds **when desk calibration is used** |
| `RULE_GAP_RESET_SECONDS` | `1.0` | A student lost/occluded longer than this restarts their rule timers |
| `ORIENTATION_ENABLED` | `false` | Per-frame body orientation (FORWARD/LEFT/RIGHT/DOWN); diagnostic only, no rule uses it |
| `DESK_CALIBRATION_FILE` | unset | Optional desk polygon map (see below) |
| `DEBUG` | `false` | Debug logging |
| `LOG_DIR` | `logs` | Application log (`app.log`) and, with `DIAGNOSTIC_MODE`, `tracking_diagnostic.log` |
| `CORS_ORIGINS` | `http://localhost:8080`, `http://127.0.0.1:8080`, plus Vite/CRA dev ports | Comma-separated browser origins allowed to call the API |

---

## Violation rules

| Rule | Trigger | Warning | Violation |
|---|---|---|---|
| `HANDS_OFF_DESK` | A wrist reaching sideways beyond the student's shoulders (or, with desk calibration, off their desk polygon) | 2 s (desk: 5 s) | 3 s (desk: 10 s) |
| `PEEPING` | Head turned towards a neighbour | 2 s | 3 s |
| `ITEM_EXCHANGE` | A wrist close to a neighbouring student's wrist (or, with desk calibration, inside a neighbour's desk polygon) | 1.5 s | 2 s |

Each event follows a **warning → violation → ended** lifecycle: a condition
held for the warning time raises a warning (YELLOW); if it persists to the
violation time it becomes a violation (RED) and an evidence clip is recorded;
when the condition clears the event is marked ended. There is **no phone /
object-detection rule**.

Only incidents that reached RED are listed and counted as violations by
`/api/v1/violations` and the summary; YELLOW-only warnings are still stored and
shown in the live feed (`include_warnings=true` lists them too). A student who is
lost or occluded for more than `RULE_GAP_RESET_SECONDS` starts their timers again
when seen, so time spent hidden never counts towards a violation.

---

## Desk calibration (optional)

By default no desk map is loaded: hands-off uses the reach region around each
student's shoulders and item exchange uses wrist-to-wrist distance. For a fixed
camera you can supply desk polygons instead:

1. Copy `calibration/desks.example.json` to e.g. `calibration/desks.json` and
   edit the polygons. Format: a list of
   `{"desk_id": <int>, "points": [[x, y], ...]}` in pixel coordinates of a
   `DESK_CALIBRATION_WIDTH` x `DESK_CALIBRATION_HEIGHT` (default 640x480)
   reference frame; they are scaled to the video resolution at runtime.
2. Set `DESK_CALIBRATION_FILE=calibration/desks.json` in `.env`.

The example file contains four placeholder 200x150 boxes and does not match
any real classroom.

---

## Known limitations

- **No authentication or authorisation**: anyone who can reach the API can view
  evidence and start sessions. Run it on a trusted network only.
- Head direction is estimated from pose keypoints / face landmarks, not true
  gaze tracking.
- Performance and accuracy depend heavily on GPU, `YOLO_IMAGE_SIZE`, camera
  placement and occlusion; crowded or low-resolution footage produces missed
  and false detections.
- Student video is sensitive personal data; store and share evidence
  accordingly.
