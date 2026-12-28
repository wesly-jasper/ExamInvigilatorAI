# ExamInvigilatorAI: System Report

Technical report on the AI-assisted examination invigilation system: what it does, how it works, the models and methods it uses, the technologies it is built on, and its current limits.

Every figure in this report was taken from the project's code and configuration, or measured on the development machine, as of 2 November 2026 (branch `feat/invigilator-console`).

---

## Contents

1. [Purpose](#1-purpose)
2. [What the system detects](#2-what-the-system-detects)
3. [How the system is organised](#3-how-the-system-is-organised)
4. [The processing pipeline, step by step](#4-the-processing-pipeline-step-by-step)
5. [AI models used](#5-ai-models-used)
6. [Methods in detail](#6-methods-in-detail)
7. [Warning and violation decisions (rule engine)](#7-warning-and-violation-decisions-rule-engine)
8. [Evidence clips](#8-evidence-clips)
9. [Data storage](#9-data-storage)
10. [Backend services and API](#10-backend-services-and-api)
11. [The invigilator dashboard (frontend)](#11-the-invigilator-dashboard-frontend)
12. [Technology stack](#12-technology-stack)
13. [Hardware and measured performance](#13-hardware-and-measured-performance)
14. [Configuration](#14-configuration)
15. [Quality assurance](#15-quality-assurance)
16. [Safety, privacy and data handling](#16-safety-privacy-and-data-handling)
17. [Limitations and boundaries](#17-limitations-and-boundaries)
18. [Glossary](#18-glossary)

---

## 1. Purpose

ExamInvigilatorAI watches recorded video of an examination hall and flags students whose behaviour matches common forms of malpractice. It does not decide that a student cheated. It finds moments worth a human look, saves a short video clip of each serious one, and gives the invigilator a desk to confirm or reject each incident and print a signed report.

The design rests on three principles:

- **Human decision.** The system raises incidents. An invigilator confirms or rejects every one, and only the invigilator's decision is final.
- **Explainable rules.** Every alert comes from a fixed, readable rule with a time threshold ("head turned away from normal for 3 seconds"). There is no black-box "cheating score".
- **Evidence first.** Every violation keeps a video clip of the student, from 5 seconds before the behaviour began to 5 seconds after it ended.

---

## 2. What the system detects

Three behaviours are checked for every student in view, independently and at the same time.

| Behaviour | What it means in the hall | How it is measured |
|---|---|---|
| **Peeping** | The student turns their head towards a neighbour. | Head turned more than 30° away from that student's own normal head direction. |
| **Hands off desk** | A hand reaches sideways, away from the student's own desk area. | A wrist goes outside a reach zone built around the student's shoulders. |
| **Item exchange** | Two students' hands come together, as when passing a note or object. | A wrist of one student comes close to a wrist of another student. |

Each behaviour has two levels, decided purely by how long it continues without a break:

| Level | Colour | Held for | What happens |
|---|---|---|---|
| Warning | Orange | 1 second | An incident is opened and shown live. It is saved, but no clip is kept. |
| Violation | Red | 3 seconds | The same incident is raised to a violation. A video clip is saved when it ends. |

The 1 s and 3 s timings are the same for all three behaviours. They are settings, not fixed in the code, so an exam authority can change them.

Severity recorded for a violation: peeping **high**, item exchange **high**, hands off desk **medium**. A warning is always recorded as medium.

---

## 3. How the system is organised

The system has two parts that talk over HTTP:

```
 ┌─────────────────────────────┐        HTTP / JSON         ┌──────────────────────────────────┐
 │  Invigilator dashboard      │  ───────────────────────►  │  Backend (Python, FastAPI)       │
 │  (browser, React)           │  ◄───────────────────────  │                                  │
 │                             │   live video (MJPEG)       │  Video reader                    │
 │  Monitor  · Incidents       │   status every 0.7 s       │  YOLO26n-pose  (people + pose)   │
 │  Records  · printed report  │   evidence clips (MP4)     │  Tracker (Kalman + Hungarian)    │
 └─────────────────────────────┘                            │  OSNet ReID   (appearance)       │
                                                            │  MediaPipe Face Mesh (head pose) │
                                                            │  Rule engine  (warning/violation)│
                                                            │  Evidence writer (H.264 clips)   │
                                                            │  SQLite database + clip folders  │
                                                            └──────────────────────────────────┘
```

- The **backend** does all the analysis. It runs on a computer with an NVIDIA GPU and falls back to the CPU if there is none.
- The **dashboard** is a web page used by the invigilator. It shows the live annotated video, who is flagged, a timeline of incidents, and the review desk.

Source layout:

| Folder | Contents |
|---|---|
| `backend/app/ai/detector` | Person and pose detection (YOLO) |
| `backend/app/ai/tracker` | Multi-person tracking, re-identification, head direction from keypoints |
| `backend/app/ai/behavior` | 3D head pose (MediaPipe), combining signals per student |
| `backend/app/ai/video` | Video reading, rolling frame buffer for evidence |
| `backend/app/services` | Rule engine, evidence writer, database service |
| `backend/app/api/v1` | Web API: live sessions, videos, violations, clips |
| `frontend/src` | Invigilator dashboard |
| `models/`, `backend/models/` | Trained model weights |
| `tests/` | Automated tests |

---

## 4. The processing pipeline, step by step

When the invigilator starts monitoring a recording, the backend opens a **live session** and runs the following for every analysed frame.

1. **Read the frame.** The video is read with OpenCV. Every frame goes into a rolling evidence buffer, but analysis runs on every 3rd frame (`LIVE_FRAME_STRIDE = 3`). At 25 fps that is about 8 analysed frames per second of video, which is enough because all rules work on video time, in seconds, not on frame counts.
2. **Find people and their body points.** YOLO26n-pose finds every person and 17 body keypoints for each (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). Frames are read and detected in a background thread, two at a time, so the GPU is never idle.
3. **Remove duplicate boxes.** When the model returns two boxes for one student (a full-body box and a desk-cut upper-body box), the weaker one is dropped and the best keypoints of both are kept.
4. **Track each student.** Each student is followed from frame to frame and keeps the same number ("Student 17") for the whole session. This uses a Kalman filter to predict where each student will be, and the Hungarian algorithm to match predictions to detections. Appearance features (OSNet) settle close calls.
5. **Measure the head.** Head direction comes from the keypoints on every frame. A precise 3D head angle comes from MediaPipe Face Mesh every 5 analysed frames per student.
6. **Measure the hands.** Each wrist is classed as inside or outside the student's reach zone.
7. **Apply the rules.** The rule engine updates three timers per student and opens, raises or ends incidents.
8. **Record.** Every incident change is saved to the database. When a violation ends, a background thread cuts its evidence clip.
9. **Draw and stream.** The frame is annotated with boxes, numbers, head direction, wrist points and warning or violation banners. It is streamed to the dashboard and written into a replay video.

At the end of the session every open incident is closed at the last frame, the remaining evidence clips are written, and the replay video is converted to H.264 so any browser can play it.

---

## 5. AI models used

The system uses three trained neural networks. Everything else is classical, deterministic computation.

### 5.1 YOLO26n-pose: person detection and body keypoints

| Property | Value |
|---|---|
| Purpose | Find every person in the frame and 17 body keypoints for each |
| Family | Ultralytics YOLO26, "nano" pose variant |
| File | `models/yolo26n-pose.pt` (7.6 MB) |
| Size | 3.68 million parameters |
| Classes | 1 (person) |
| Keypoints | 17, in the COCO standard order, each with x, y and a confidence |
| Input size | 1536 px on GPU (640 px if it falls back to CPU) |
| Detection confidence threshold | 0.20 |
| Overlap (IoU) setting | 0.75 (set in `.env`; code default 0.65) |
| Precision | Full precision (FP16 is turned off in `.env`) |
| Runs | On the GPU, every analysed frame, two frames per batch |

Why this model: one network gives both the person box and the body points needed by all three rules, so no second pose model is needed. The nano size keeps it fast enough for a laptop GPU. The large 1536 px input lets it see small students at the back of the hall.

The project also holds `yolo26n.pt`, `yolo26m.pt` and `yolo26l.pt` (plain detectors, without keypoints). They were used for benchmarking and are not used by the live system.

### 5.2 OSNet x0.25: person re-identification (appearance)

| Property | Value |
|---|---|
| Purpose | Describe what a student looks like, so two nearby students are not confused |
| Model | OSNet x0.25 (Omni-Scale Network), trained on the MSMT17 person re-identification dataset |
| File | `backend/models/osnet_x0_25_msmt17.pt` (3.0 MB) |
| Library | torchreid |
| Input | Person crop resized to 128 × 64 px |
| Output | A 512-number appearance signature |
| Runs | On the GPU, only when needed (see 6.3) |
| Fallback | A colour histogram (32 bins per colour channel) when there is no GPU or no weights. Random, untrained weights are never used. |

### 5.3 MediaPipe Face Mesh: 3D head pose

| Property | Value |
|---|---|
| Purpose | Measure the exact head turn (yaw), tilt (pitch) and roll in degrees |
| Model | Google MediaPipe Face Mesh 0.10.21, with refined landmarks |
| Output | 478 facial landmarks (468 face points and 10 iris points) |
| Runs | On the CPU, 8 parallel workers, one face per call, at most 8 faces per frame, each student every 5 analysed frames |
| Face crop | A square around the nose, eye and ear keypoints from YOLO, plus 20 px padding |

Six of the 478 landmarks (nose tip, chin, both outer eye corners, both mouth corners) are matched to a standard 3D face model. OpenCV's `solvePnP` then calculates the head's rotation (section 6.4).

### 5.4 Deterministic methods (not machine learning)

| Method | Used for |
|---|---|
| Kalman filter (constant velocity, 8 state values) | Predicting each student's position in the next frame |
| Hungarian algorithm (`scipy linear_sum_assignment`) | Matching predicted students to new detections at lowest total cost |
| Perspective-n-Point (`cv2.solvePnP`) | Turning six face landmarks into head angles |
| Keypoint geometry | Fast head direction from where the nose sits between the eyes and ears |
| Timer rules with thresholds | Deciding warnings and violations |

---

## 6. Methods in detail

### 6.1 Duplicate removal

The YOLO26 pose model does not use the classic "non-maximum suppression" step, so it sometimes returns two boxes for one seated student. Two boxes are treated as the same person when:

- at least 80% of the smaller box lies inside the larger one; and
- their head and shoulder keypoints (nose, eyes, ears, shoulders) are, on average, closer than 20% of the smaller box's width, with at least two of those keypoints confidently seen in both boxes.

Real neighbours in front and back rows can overlap, but their heads are in different places, so they are kept apart. When a duplicate is found, the lower-confidence box is dropped, and for each body point the more confident of the two readings is kept.

### 6.2 Tracking (keeping each student's number)

Each student is a **track** with a number that stays the same for the session. Every analysed frame:

1. **Predict.** A Kalman filter predicts each track's box from its position, size and velocity.
2. **Cost.** For every track and detection pair, cost = 0.7 × (1 − overlap) + 0.3 × centre distance, where distance is measured relative to the box size. Pairs that do not overlap and are further apart than one box diagonal are ruled out completely ("gating").
3. **Appearance tie-break.** When a detection is ambiguous, appearance is blended in at 20% weight (80% motion). A detection is ambiguous when its two best matches cost within 0.1 of each other, or when two or more tracks overlap it by more than 30%.
4. **Assign.** The Hungarian algorithm finds the best overall pairing. Any pair costing more than 0.85 is left unmatched rather than forced, which prevents a chain of students from swapping numbers.
5. **Update.** Matched tracks take the new box. Unmatched tracks count a miss.
6. **Rescue and dedup.** An unmatched detection that overlaps an already matched student by more than 35% is treated as a duplicate box, not a new student. Two tracks overlapping by 85–90% with similar appearance are merged.

Track life cycle:

| State | Rule |
|---|---|
| Tentative | A new track, not yet trusted. No rules run on it. |
| Confirmed | Matched in 3 frames. Rules run only on confirmed students. |
| Lost | 5 analysed frames in a row without a match. |
| Removed | 150 analysed frames without a match (about 15 s of video). A student hidden for a short time comes back under the same number. |

**Occlusion handling.** If a confirmed student is lost for more than 1 second (`RULE_GAP_RESET_SECONDS`), their rule timers restart when they reappear. Any open incident ends at the last moment they were seen, so time spent hidden never counts towards a violation.

### 6.3 Re-identification (ReID)

To save GPU time, appearance signatures are only taken:

- when a track first becomes confirmed;
- every 30 frames of a track's life while it is confirmed;
- for detections that are ambiguous in the current frame.

Each track keeps its last 10 signatures. Two signatures are compared with cosine distance. On the GPU, crops are processed in batches of up to 64 using pre-recorded CUDA graphs, on a high-priority GPU stream, so ReID does not wait behind YOLO.

### 6.4 Head pose

Two methods work together.

**A. Keypoint geometry (every frame, every student, about 0.02 ms).** From YOLO's nose, eye and ear points, the system measures how far the nose is displaced from the midpoint between the eyes (or ears), divided by the eye (or ear) distance. This makes it independent of how far away the student sits. An offset beyond 0.20 means the head is turned left or right. When only one eye or ear is visible (a near-profile view), a direction is still given but no angle, because the angle cannot be measured.

**B. 3D head pose with MediaPipe (every 5 analysed frames per student).**

1. Crop the face around YOLO's head keypoints.
2. Find 478 facial landmarks with MediaPipe Face Mesh.
3. Take six landmarks and match them to a standard 3D face model, measured in millimetres.
4. Solve the camera-to-head rotation with `solvePnP`. It starts from a frontal pose at a distance estimated from the eye spacing, which avoids a known mirrored false solution.
5. Convert the rotation to yaw, pitch and roll in degrees.

Between MediaPipe runs, the last 3D result is reused for that student. If MediaPipe cannot see the face, the keypoint reading is used.

**Holding through short face dropouts.** The two methods use different scales: a 70° MediaPipe turn reads about 25° from keypoints. When a hand briefly covers the face, MediaPipe loses it. If MediaPipe had a reading within the last 2 seconds and the keypoints still show the head turned the same way by at least 22°, the MediaPipe angle is held. A short dropout therefore does not end a peeping incident and start a new one.

### 6.5 Peeping: judged against each student's normal posture

With an angled classroom camera, students looking straight at their papers already show 25–45° of head turn relative to the camera. A fixed angle limit would flag half the hall. So the system judges each student against their own normal head direction:

1. **Learn a baseline.** For each student's first 1.5 seconds (and at least 3 readings), the median head yaw becomes their baseline.
2. **Check against neighbours.** The system also tracks the median head yaw of the 6 nearest students (it needs at least 3 with known yaw). This is where heads normally point at that seat. If a student's baseline differs from it by more than 15° and is turned further from the camera than the neighbours, the student was probably already looking sideways when first seen. The baseline is then replaced by the neighbours' value, so the turn is not learned as "normal".
3. **Detect a turn.** A head more than 30° away from the baseline is turned left or right. The peeping timer runs while this continues.
4. **Follow posture slowly.** While the student sits normally, the baseline moves 2% per frame towards the current reading. A student who slowly shifts posture is not flagged, but a deliberate turn is.
5. **Short gaps.** If the head reading is briefly unknown (up to 0.5 s), a running incident continues instead of restarting.

The recorded incident includes the direction, left or right.

### 6.6 Hands off desk

Without a desk map, each student gets a **reach zone** built from their shoulders:

- Sideways, it spans the shoulder width plus 0.75 shoulder-widths on each side.
- Vertically, it is open upwards (raising a hand is allowed) and extends down to one shoulder-width below the person box.
- Side-on students show a narrow shoulder span, so the width used is at least half the person box width.

Each wrist is **inside** or **outside** this zone. It is **unknown** when the wrist confidence is below 0.30 or the shoulders cannot be seen. If either wrist is outside, the hands-off timer runs. Short wrist dropouts of up to 0.5 s do not break a running incident.

**Optional desk calibration.** If desk outlines are supplied (a JSON file of desk polygons), each student is assigned a desk, and a wrist outside the student's own desk polygon counts instead. This is turned off by default. The current setup uses the reach zone.

### 6.7 Item exchange

Without a desk map: a wrist of one student within 0.25 × (the average width of the two students' boxes) of a wrist of another student counts as hands meeting. Only wrists with confidence of at least 0.30 are used.

With desk calibration: a student's wrist inside another student's desk polygon counts.

While this continues, the exchange timer runs for that student.

---

## 7. Warning and violation decisions (rule engine)

The rule engine (`backend/app/services/rule_engine.py`) is fully deterministic: the same video always gives the same incidents. It only uses video time, never the computer's clock, so a slow computer does not change the results.

For each confirmed student and each of the three rules, it keeps a timer.

| Time the behaviour has continued | Level |
|---|---|
| under 1 s | Green (nothing) |
| 1 s or more | Yellow, shown as an orange **warning** |
| 3 s or more | Red, a **violation** |

**One incident per episode.** Each continuous episode is one incident with one ID:

1. When it reaches 1 s, an incident is **created** with status `candidate` (warning).
2. If the same episode reaches 3 s, the same incident is **raised** to `active` (violation). It is not duplicated.
3. When the behaviour stops, the incident is **ended** with its start, end and duration, and a plain reason such as "PEEPING ended after 4.2 s (max level RED)".

Incidents also end when the student's track is removed, after an occlusion longer than 1 s, or when the session ends.

Each incident stores: the student's tracking number, the rule, its level and severity, the start and end time, start and end frame, duration, confidence, direction (for peeping), and a snapshot of the student's state at the moment it became a violation (head direction and angle, movement, each wrist's status).

---

## 8. Evidence clips

Only incidents that reach **violation** level get a clip. Warnings are recorded without video.

How a clip is made:

1. **Rolling buffer.** The last 20 seconds of original, unannotated frames are kept in memory as JPEG images (quality 80). Encoding happens in a background thread so it never slows analysis.
2. **Pin.** The moment an incident becomes a violation, the buffer pins the frames from 5 seconds before the behaviour began, so they are not discarded. At most 30 seconds of activity is pinned per incident.
3. **Cut.** When the incident ends, a background thread waits for 5 seconds of footage after the end, then builds the clip from the pinned frames.
4. **Crop to the student.** The clip is cropped to the flagged student's tracked box with 25% padding, on a window of fixed size, so the clip shows that student rather than the whole hall.
5. **Encode.** Frames are encoded as H.264 MP4 (yuv420p, "faststart", so it plays in any browser) by FFmpeg, using the FFmpeg binary bundled with the `imageio-ffmpeg` package. At most 2 clips are encoded at a time, so evidence writing does not starve live analysis. If FFmpeg is missing, OpenCV writes the MP4 instead.
6. **Metadata.** A JSON record is saved next to the clip. It includes the event, the frame range, frame IDs, the crop used, the codec, whether the post-event window was complete, and the student snapshot.

Clips are stored under `clips/evidence/<session>/<incident>/original_evidence.mp4`. After a long session is stopped, the backend may need several minutes to finish encoding the queued clips. The dashboard keeps checking for up to 15 minutes and shows each clip as soon as it is ready.

**Replay video.** Separately, the whole session is written as an annotated video, 1280 px wide, at the analysed frame rate. At the end it is converted to H.264 so it can be replayed in the dashboard.

---

## 9. Data storage

**Database.** SQLite, in a single file: `backend/data/invigilation.sqlite3`.

| Table | Contents |
|---|---|
| `violations` | Every incident (warnings and violations): ID, session, full event record (JSON), time registered |
| `evidence` | Clip metadata and file path per violation, creation time |
| `violation_reviews` | The invigilator's decision per incident: `CONFIRMED` or `REJECTED`, reviewer, notes, time |

Deleting an incident also deletes its evidence and review records (cascade).

**Files.**

| Folder | Contents |
|---|---|
| `sample_clips/` | Recordings available to monitor |
| `uploads/` | Recordings uploaded from the dashboard |
| `clips/evidence/` | Evidence clips and their metadata |
| `clips/processed/` | Annotated replay videos |
| `logs/app.log` | Backend log |

**Retention.** Evidence older than 14 days (`EVIDENCE_RETENTION_DAYS`) is deleted automatically when the backend starts.

---

## 10. Backend services and API

The backend is a FastAPI application served by Uvicorn on port 8000. All routes are under `/api/v1`.

| Area | Main routes | Purpose |
|---|---|---|
| Health | `GET /health` | Backend status, version, upload limit |
| Videos | `GET /video/samples`, `GET /video/samples/{id}`, `GET /video/samples/{id}/thumbnail`, `POST /video/upload` | List, stream, preview and upload recordings |
| Live sessions | `POST /live/start`, `GET /live/{id}/status`, `GET /live/{id}/stream`, `GET /live/{id}/processed-video`, `DELETE /live/{id}` | Start, follow, watch, replay and stop monitoring |
| Violations | `GET /violations`, `GET /violations/{id}`, `GET /violations/{id}/evidence/video`, `GET/POST /violations/{id}/review`, `GET /violations/summary` | Incidents, clips and decisions |
| Sessions | `GET /sessions/{id}/violations` | All incidents of one session |
| Clip history | `GET /clips/history`, `GET /clips/history/{session}/{event}/video` | Evidence saved on disk from past sessions |

How a session runs:

- Each session runs in its own background thread. One YOLO model is loaded once and shared by all sessions.
- At most **2 sessions** run at the same time. A third request is refused with "too many sessions" (HTTP 429).
- A session processes at most 100,000 frames.
- The live annotated video is published as JPEG frames (quality 85). Any number of viewers read the latest frame as an MJPEG stream without slowing the analysis.
- Finished sessions are kept in memory for 10 minutes, then cleared. Their data stays in the database.
- The violations list returns violations by default. Warnings are stored too, and are listed when `include_warnings=true` is passed.

---

## 11. The invigilator dashboard (frontend)

A single-page web application with three screens, reached from an icon rail on the left (a bottom bar on phones). Its design follows the "taste-skill" rules for working screens: a dark interface, colour used only for status, sentence-case labels, legible sizes, honest empty and loading states, and no decorative animation.

Status colours match the boxes drawn on the video:

| Colour | Meaning |
|---|---|
| Orange | Warning |
| Red | Violation |
| Green | Clear |
| Blue | Selection |

### Monitor: "Who is being flagged right now?"

- **Before starting.** Shows a still frame of the chosen recording (taken by the backend, because browsers cannot play some camera formats), the list of recordings, an upload area (MP4, up to 2 GB), and a table of the three behaviours with their 1 s and 3 s timings. Monitoring starts with one click.
- **While monitoring.**
  - The live annotated stream, which can be enlarged, with the share of the video checked.
  - A "Flagged now" list, violations first.
  - A grid of every student in view, coloured by their current level.
  - A timeline of the last 90 seconds: one row per student, warnings as outlined marks and violations as filled marks.
- **When finished.**
  - The replay video, with counts of violations, students flagged, most incidents by one student, and video length.
  - The incident list. Clicking an incident plays the video from just before it.
  - The full session timeline. Clicking a mark jumps the video to it.

### Incidents: "Which incident needs my decision next?"

- A queue of incidents, filterable to all, violations or warnings, beside the selected incident.
- The evidence clip plays automatically, in a loop. Below it are **Confirm malpractice** and **Reject**. A decision is saved to the database, and the queue moves on to the next undecided incident.
- The incident's facts: what was seen, time, frame, confidence, head direction, movement and hand status.
- **Report.** A printable incident report: student, behaviour, level reached, time, frame, confidence, what was seen, exam session, incident reference, the invigilator's decision, and lines for the invigilator's name, signature and date.
- **Clip.** A download of the evidence clip.

### Records

Past sessions with their date, number of incidents and violations. Opening a session gives the same review desk.

### Communication with the backend

During a session, the dashboard asks for the session status every 0.7 seconds, and shows the live video through a single MJPEG connection. It does not receive the video as frames through JavaScript.

---

## 12. Technology stack

### Backend and AI

| Technology | Version | Role |
|---|---|---|
| Python | 3.11.9 | Language |
| PyTorch (CUDA 12.1 build) | 2.5.1 | Runs YOLO and OSNet on the GPU |
| torchvision | 0.20.1 | Image transforms for OSNet |
| Ultralytics | 8.4.145 | YOLO26 model runtime |
| torchreid | (installed) | OSNet model definition |
| MediaPipe | 0.10.21 | Face Mesh |
| OpenCV (contrib) | 4.11.0 | Video reading and writing, drawing, `solvePnP`, JPEG encoding |
| NumPy | 1.26.4 | Numerical arrays |
| SciPy | 1.17.1 | Hungarian algorithm |
| FilterPy | 1.4.5 | Kalman filter |
| FFmpeg (via imageio-ffmpeg) | 7.1 | H.264 encoding of clips and replays |
| FastAPI | 0.141.1 | Web API |
| Uvicorn | 0.52.4 | Web server |
| Pydantic / pydantic-settings | 2.13.5 | Data validation and settings |
| Loguru | – | Logging |
| SQLite | (built into Python) | Database |
| pytest | 8+ | Automated tests |

### Frontend

| Technology | Version | Role |
|---|---|---|
| React | 19.3.1 | User interface |
| TypeScript | 5.9.3 | Typed JavaScript, strict mode |
| Vite | 7.3.7 | Development server and production build |
| lucide-react | 0.575.0 | Icons |
| Plain CSS | – | Styling, with design tokens and no CSS framework |
| Public Sans | – | Typeface |
| ESLint | 9 | Code checks |

### Tooling

- Git and GitHub, with pull requests into `main`.
- GitHub Actions CI on every pull request. Frontend: install, type check, lint, build (Node 22). Backend: install with CPU PyTorch, compile, run all tests (Python 3.11).

---

## 13. Hardware and measured performance

**Development and demo machine:**
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, CUDA 12.1.
- YOLO and OSNet run on the GPU. MediaPipe runs on the CPU (8 threads).

**Test recordings:** classroom CCTV at 2560 × 1440, 25 fps, about 45–56 students in view. The samples are HEVC video in an AVI container. Browsers cannot play this format, so the dashboard shows stills taken by the backend.

**Measured throughput.** These are analysed frames per second, from 1,130 five-second measurement windows in the backend log for 1–2 November 2026:

| | Analysed frames per second | Video seconds processed per second (stride 3, 25 fps) |
|---|---|---|
| Median | 1.8 | about 0.21 |
| Lower 10% | 0.5 | about 0.06 |
| Upper 10% | 3.2 | about 0.38 |

On this laptop, with 1440p video and about 50 students, analysis runs **slower than real time**: a 15-second clip took about 3 minutes. Speed depends mostly on the number of students, because MediaPipe runs per face, and on the GPU. A desktop GPU, a smaller inference size or fewer faces per frame would raise it. Throughput was lower while two sessions shared the GPU.

**Evidence writing.** For a 50-minute stopped session, the last of 57 queued clips was written about 10 minutes after the stop.

---

## 14. Configuration

All settings are in `backend/app/config/settings.py` and can be overridden in a `.env` file at the project root, without changing code.

| Setting | Value | Meaning |
|---|---|---|
| `PEEPING_YELLOW` / `PEEPING_RED` | 1.0 / 3.0 s | Peeping warning and violation timings |
| `HANDS_OFF_YELLOW` / `HANDS_OFF_RED` | 1.0 / 3.0 s | Hands-off timings |
| `ITEM_EXCHANGE_YELLOW` / `ITEM_EXCHANGE_RED` | 1.0 / 3.0 s | Item-exchange timings |
| `PEEPING_YAW_DEVIATION` | 30° | Turn away from a student's normal direction that counts as peeping |
| `PEEPING_BASELINE_WARMUP_SECONDS` | 1.5 s | Time used to learn a student's normal direction |
| `PEEPING_BASELINE_MAX_OFFSET` | 15° | Allowed difference from neighbours before the baseline is corrected |
| `PEEPING_NEIGHBOURS` | 6 | Neighbours used for that check |
| `HEAD_POSE_SOURCE_HOLD_SECONDS` | 2.0 s | How long a MediaPipe angle is held through a face dropout |
| `WRIST_REACH_MARGIN` | 0.75 | Reach zone width beyond the shoulders, in shoulder-widths |
| `WRIST_CONFIDENCE_THRESHOLD` | 0.30 | Minimum wrist keypoint confidence |
| `ITEM_EXCHANGE_WRIST_DISTANCE` | 0.25 | Wrist distance for an exchange, as a share of box width |
| `HANDS_OFF_UNKNOWN_GRACE_SECONDS` / `HEAD_TURN_UNKNOWN_GRACE_SECONDS` | 0.5 s | Dropout tolerated inside a running incident |
| `RULE_GAP_RESET_SECONDS` | 1.0 s | Occlusion after which timers restart |
| `YOLO_MODEL` | `models/yolo26n-pose.pt` | Detection model |
| `YOLO_IMAGE_SIZE` | 1536 | Inference size on GPU |
| `YOLO_CONFIDENCE` / `YOLO_IOU` | 0.20 / 0.75 | Detection thresholds |
| `LIVE_FRAME_STRIDE` | 3 | Analyse every 3rd frame |
| `MEDIAPIPE_HEAD_POSE_INTERVAL` | 5 | MediaPipe every 5 analysed frames per student |
| `MEDIAPIPE_MAX_FACES_PER_FRAME` / `MEDIAPIPE_WORKERS` | 8 / 8 | MediaPipe workload limits |
| `EVIDENCE_PRE_SECONDS` / `EVIDENCE_POST_SECONDS` | 5 / 5 s | Clip margin before and after |
| `EVIDENCE_BUFFER_SECONDS` | 20 s | Rolling buffer length |
| `EVIDENCE_RETENTION_DAYS` | 14 | Automatic evidence deletion |
| `MAX_CONCURRENT_SESSIONS` | 2 | Sessions at once |
| `MAX_UPLOAD_MB` | 2048 | Upload size limit |
| `DESK_CALIBRATION_FILE` | not set | Optional desk polygons |
| `DEVICE` | `cuda` | GPU, with automatic CPU fallback |

---

## 15. Quality assurance

**Automated tests.** There are 227 tests in 19 files. All pass, and the full run takes about 1–2 minutes. They cover:

| Area | Examples |
|---|---|
| Rule engine | Warning at 1 s, violation at 3 s, one incident per episode, gap handling, grace periods |
| Peeping | 45 tests on head turns: baselines, neighbour correction, face dropouts, left and right |
| Tracking | ID stability, duplicate suppression, same-person dedup, ReID batching |
| Evidence | Clip timing, cropping, H.264 output, retention cleanup |
| API | Uploads and limits, safe IDs, session limits, review storage, thumbnails |
| Real-video integration | A full live run on a sample clip, when the models and clips are present |
| Performance | Pipeline speed-ups give identical results to the slower reference code |

**Test isolation.** Tests write to a temporary database and temporary folders. They never touch the real database or evidence. Clearing data is refused unless test mode is on.

**Continuous integration.** Every pull request is checked automatically on GitHub: frontend type check, lint and build; backend compile and full test suite.

**Frontend design checks.** The taste-skill lint and browser inspection were run at desktop, tablet and phone widths on the production build, with no failures.

---

## 16. Safety, privacy and data handling

- **No identities.** Students are known only by a tracking number for the session ("Student 17"). No face recognition and no names are used. MediaPipe measures head angles; it does not identify anyone.
- **Local processing.** All video analysis runs on the local machine. No video or data is sent to any outside service.
- **Limited evidence.** Clips are kept only for violations, cropped to the student concerned, and deleted after 14 days.
- **Human in the loop.** Every incident needs an invigilator's confirm or reject decision. The printed report carries the invigilator's signature.
- **Input safety.**
  - Every ID in a web request must be plain letters, digits, `_` or `-`, up to 64 characters. Windows device names are refused, and file paths are checked to stay inside their folders.
  - Uploads must be MP4 files, checked by their file header, not just their name. Oversized uploads are refused before they are received.
- **Network access.** The backend only accepts browser requests from the dashboard's own addresses (CORS list).

---

## 17. Limitations and boundaries

These are the current boundaries of the system, stated plainly.

1. **Recorded video only.** Sessions run on stored recordings, either samples or uploads. A live camera stream (RTSP) is not connected yet, although the video reader is built on OpenCV, which can open such streams.
2. **Slower than real time on a laptop.** See section 13. Real-time use on a full hall needs a stronger GPU or lighter settings.
3. **Three behaviours only.** The system does not detect phones, notes, or other objects (the model only detects people), talking or whispering (there is no audio), or students leaving their seat.
4. **Camera angle matters.** Head and hand measurements are 2D estimates from one camera. Students hidden behind others, or seen from behind, give fewer readings. The rules then wait rather than guess, so some behaviour may be missed.
5. **Thresholds are judgement calls.** The 1 s and 3 s timings, the 30° turn and the reach zone are reasonable defaults, tuned on the sample recordings. They have not been validated on a labelled dataset of real malpractice, so no accuracy, precision or recall figures are claimed.
6. **Tracking numbers are per session.** The same student may get a different number in another session or after a long absence. The tracking number is not a roll number. Linking it to a seat or name is done by the invigilator.
7. **Warnings have no clips.** Only violations keep video, by design.
8. **No login.** The demo has no user accounts or access control. It is meant to run on a trusted local machine.
9. **Desk calibration is optional and off.** Desk outlines would make the hand rules more exact, but they need setting up per hall.

---

## 18. Glossary

| Term | Meaning |
|---|---|
| **Analysed frame** | A frame the AI actually examines (every 3rd frame) |
| **Baseline (head)** | A student's own normal head direction, learned in their first 1.5 s |
| **Bounding box** | The rectangle drawn around a detected person |
| **CUDA** | NVIDIA's system for running computations on the graphics card |
| **Evidence clip** | The short video saved for a violation, cropped to the student |
| **Hungarian algorithm** | A method that finds the best one-to-one matching between two lists |
| **Incident** | One continuous episode of a behaviour by one student |
| **IoU (overlap)** | Area shared by two boxes divided by their combined area |
| **Kalman filter** | A method that predicts an object's next position from its past motion |
| **Keypoints** | Body points found by the pose model (nose, eyes, wrists and so on) |
| **MJPEG** | A video stream sent as a sequence of JPEG pictures |
| **ReID (re-identification)** | Recognising the same person again by appearance, used here only to keep track numbers stable |
| **solvePnP** | A computer-vision method that finds an object's 3D orientation from known points in a picture |
| **Track** | The system's record of one student across frames, with a fixed number |
| **Warning / violation** | Orange (held 1 s) and red (held 3 s) incident levels |
| **Yaw / pitch / roll** | Head turn left and right / nod up and down / tilt sideways, in degrees |
