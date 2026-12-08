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
