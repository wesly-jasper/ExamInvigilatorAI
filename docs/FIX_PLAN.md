# ExamInvigilationAI — Fix Plan

Source: MVP audit of the working tree (2026-10-31). Goal: a reliable end-to-end
demo for officials first; cleanup and hardening after. Each phase is a separate
commit (or small PR) so it can be verified and reverted on its own.

Legend — **Effort**: S (< 30 min), M (1–3 h), L (half day+).
**Verify** says how to prove the fix works.

---

## Phase 0 — Make the repo committable and CI green (do first)

Nothing else matters if a fresh clone / CI cannot import the code.

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 0.1 | Commit the untracked files the code depends on: `backend/app/core/validation.py`, `backend/app/services/runtime.py`, `backend/requirements-dev.txt`, `tests/conftest.py`, `pytest.ini`, `.env.example`, `frontend/.env.example`, `frontend/src/components/exam/demo/*`, `frontend/public/favicon.svg` | git | S |
| 0.2 | Stage the pending deletions in the same commit: `backend/app/ai/tracker/pose.py`, removed `frontend/src/components/ui/*`, `frontend/bun.lock`, `frontend/bunfig.toml`, `frontend/src/assets/video.mp4`, `lib/lovable-error-reporting.ts`, `hooks/use-mobile.tsx`, `types/assets.d.ts` | git | S |
| 0.3 | Keep `backend/app/models/face_landmarker.task` tracked (it is the path `face.py` loads first) | git | S |
| 0.4 | Delete the stray `%LOCALAPPDATA%/` folder (497 MB venv created by an unexpanded env var) | repo root | S |
| 0.5 | Add to `.gitignore`: `3.2.py`, `data.py`, `*.zip`, `evaluation_results/`, `.claude/`, `%LOCALAPPDATA%/` — or move the useful ones into `scripts/` | `.gitignore` | S |

**Verify:** fresh `git clone` into a temp dir → `pip install -r backend/requirements-dev.txt` → `python -m compileall backend/app` → `pytest --collect-only -q` (146 tests) → `cd frontend && npm ci && npx tsc --noEmit && npm run lint && npm run build`. Push and confirm both CI jobs pass.

---

## Phase 1 — Detection accuracy (wrong results in front of officials)

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 1.1 | **Head-pose crop.** `_crop_face` crops the whole person box, so the face sits high in the crop and the off-centre principal point is read as pitch → turns get classified DOWN. Crop a head-only ROI (from nose/eye/ear keypoints, or top ~30 % of the bbox, square, padded), and/or build the camera matrix from full-frame intrinsics with the crop offset applied to the principal point. Also check LEFT/RIGHT before DOWN when \|yaw\| exceeds the turn threshold, and add `HEAD_PITCH_DOWN_THRESHOLD` to settings. | `ai/behavior/head_pose_3d.py:490-524, :563`, `config/settings.py` | M |
| 1.2 | **Reset rule timers when a track is not evaluated.** `rule_engine.evaluate` runs only for CONFIRMED tracks and `reset_student()` is never called, so hands-off/peeping start times survive occlusion and jump straight to RED. Track `last_evaluated` per student; if `now - last_evaluated > grace` (e.g. 1 s) reset the timers at the start of `evaluate`. Call `reset_student()` when the tracker removes a track (closes open events with a correct end time). | `services/rule_engine.py:505, 744-750, 797-814, 865`; `api/v1/live.py:625` and clips.py equivalent | M |
| 1.3 | **Hands-off noise.** (a) Add an UNKNOWN grace period for wrist status, same pattern as peeping (`_unknown_grace`). (b) In `_wrists_from_track` only use `last_detection` if it is from the current frame (same check as `_head_from_track`). (c) In bbox mode compare wrists against the raw detection bbox, not the Kalman bbox. | `services/rule_engine.py:729-750`, `api/v1/live.py:285-292`, `ai/behavior/schemas.py:100` | M |
| 1.4 | **Single-ear sign.** Swap the fallback: only left ear visible → −0.5 (LEFT), only right ear → +0.5, matching `tracker/head_pose.py:157-161`. Add a unit test. | `ai/behavior/orientation.py:492-498` | S |
| 1.5 | **Keypoint head-pose robustness.** Allow nose + one eye + same-side ear for strong turns instead of returning UNKNOWN; use a separate (≈2×) threshold for the ear-distance fallback. | `ai/tracker/head_pose.py:113-131` | M |
| 1.6 | **Do not count YELLOW candidates as violations.** Persist CANDIDATE events with a status flag but exclude them from `/violations` totals/summary (or only persist on RED). Make the UI label them "warning". | `api/v1/live.py:450`, `services/violation_service.py:302-324`, `api/v1/violations.py` | M |
| 1.7 | **ITEM_EXCHANGE without calibration.** Either implement a bbox-neighbour fallback (wrists of adjacent tracks within N px) or state clearly in README/UI that it needs `DESK_CALIBRATION_FILE` and ship a calibrated desk file for the demo clip. | `services/rule_engine.py:822`, README | M |
| 1.8 | Document that desk mode uses `WRIST_OUTSIDE_WARNING/CONFIRM` (5/10 s), or align them with the README's 2/3 s. | README / settings | S |

**Verify:** add unit tests in `tests/test_phase9_*`: (1.1) synthetic face at top of crop with yaw 30° → LEFT/RIGHT, not DOWN; (1.2) wrist OUTSIDE 1 s, track missing 4 s, OUTSIDE again → no RED; (1.4) single-ear direction; (1.6) candidate not in summary count. Then run the demo clip and compare event list before/after.

---

## Phase 2 — Demo reliability and performance

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 2.1 | Pass `half=self.half` to `model.predict`. Remove the dead duplicates `resolve_device`/`resolve_half` in settings (or make yolo.py use them). | `ai/detector/yolo.py:82-91`, `config/settings.py:144-162` | S |
| 2.2 | CPU fallback: when device resolves to CPU, log a WARNING and drop `imgsz` to a `YOLO_IMAGE_SIZE_CPU` (e.g. 640). Run one warm-up inference in `load_model`. | `ai/detector/yolo.py:76-80` | S |
| 2.3 | MediaPipe cost: use `static_image_mode=False` per track or lower the per-frame cap / raise the interval; log the face-hit rate so silent fallback to keypoints is visible. | `ai/behavior/head_pose_3d.py:151-211`, `ai/tracker/manager.py:140-142` | M |
| 2.4 | ReID: pass `reid_device=settings.DEVICE` (and add `REID_WEIGHTS` setting) so OSNet is used on GPU. | `api/v1/live.py:424`, `api/v1/clips.py:184`, settings | S |
| 2.5 | Rolling buffer: encode JPEGs lazily or on a worker thread, lower quality (~75), or store at reduced resolution. | `ai/video/rolling_buffer.py:36`, `ai/video/engine.py:176-178` | M |
| 2.6 | Frontend status polling: retry transient errors (network/5xx) with backoff, up to ~5 times, before calling `onError`. On Retry, `await` the stop of the old session before starting a new one. | `frontend/src/lib/api.ts:516`, `frontend/src/components/exam/demo/useLiveSession.ts:115` | M |
| 2.7 | Graceful shutdown: in lifespan shutdown, signal all live sessions to stop and join their threads with a timeout so MP4s are finalised and open evidence is written. | `core/lifespan.py`, `api/v1/live.py:836` | M |
| 2.8 | End-of-session transcode: release the session slot and mark "finalising" before running ffmpeg; run it in a background thread; only mark the video ready if transcode succeeded (else report "not browser-playable"). | `api/v1/live.py:747` | M |
| 2.9 | Remove `BodyPoseAnalyzer`'s second YOLO load (lazy-load only when needed). | `ai/behavior/body.py:26,42-96` | S |

**Verify:** run the demo clip on GPU and on CPU (`DEVICE=cpu`), record FPS before/after; kill the backend in DevTools network (offline 3 s) mid-run → UI recovers; `--reload` save during a session → processed MP4 plays.

---

## Phase 3 — Backend correctness and robustness

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 3.1 | Upload limit: align frontend `MAX_UPLOAD_BYTES` and message with backend `MAX_UPLOAD_MB` (expose it via `/health` or a config endpoint). Reject early on `Content-Length` in a middleware/dependency before multipart spooling. | `frontend/.../demo/format.ts:14`, `useLiveSession.ts:71`, `api/v1/video.py:245-267` | M |
| 3.2 | Session slots: `try_acquire` must fail if the ID is already held by another job type; reject a `/clips/process` `session_id` that collides with a live session. | `services/runtime.py:79-82`, `api/v1/clips.py:432` | S |
| 3.3 | Wrap worker setup (buffer, VideoManager, tracker, RuleEngine, fusion) inside the try/finally that releases the slot. | `api/v1/live.py:418-428` | S |
| 3.4 | Prune finished sessions on a timer (or on every status call), and keep serving processed video from disk after the in-memory session is pruned. | `api/v1/live.py:794` | S |
| 3.5 | ffmpeg: kill the process on any exception/timeout (`try/finally: proc.kill()`), use a unique temp file name for the OpenCV fallback. | `services/evidence_manager.py:194-212` | S |
| 3.6 | Clip preview: write to a temp file and rename on completion; serve 425 until ready. | `api/v1/clips.py:129-136` | S |
| 3.7 | Sample IDs: sanitize filenames when listing (or map ID → file via a lookup) so names with spaces are startable; reject Windows reserved names (`CON`, `NUL`, `AUX`, `PRN`, `COM1-9`, `LPT1-9`) in `SAFE_ID_RE` validation. | `api/v1/video.py:218`, `core/validation.py:8` | S |
| 3.8 | Make `/sessions/{id}/violations` a sync `def` (or `to_thread`) and pass `search_all_sessions=False`. | `api/router.py:54-68` | S |
| 3.9 | Retention: also clean `clips/processed/`, `uploads/` and old `violations` rows/in-memory `_events`. | `services/violation_service.py:484-534` | M |
| 3.10 | Logging middleware: `request.client.host if request.client else "-"`. | `middleware/logging.py:18` | S |
| 3.11 | Error handling: include CORS headers on the 500 handler (or move CORS outermost); unify error body shape (`detail` vs `message`). | `core/handlers.py:26` | S |
| 3.12 | Kalman: clamp predicted width/height to ≥ 1; skip periodic ReID for tracks unmatched this frame; don't store zero-vector features. | `ai/tracker/kalman.py:87-105`, `ai/tracker/manager.py:483-492`, `ai/tracker/reid.py:441-445` | S |
| 3.13 | Video engine: guard `start()` against double calls; reset `_closed` on buffer reuse; prefer source-type (file path vs URL) over `CAP_PROP_FRAME_COUNT` to decide file vs live. | `ai/video/engine.py:63-113`, `ai/video/rolling_buffer.py:201` | S |

**Verify:** new API tests with `TestClient`: oversize `Content-Length` → 413 immediately; duplicate session ID → 409; sample with a space starts; `CON` rejected; request with no client → 200.

---

## Phase 4 — Configuration and documentation

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 4.1 | README + `.env.example`: `.env` is always read from the repo root; CORS is a normal settings field. | `README.md:121-124, 207`, `.env.example` | S |
| 4.2 | Add `http://localhost:8080,http://127.0.0.1:8080` to default `CORS_ORIGINS`. | `config/settings.py:113` | S |
| 4.3 | Remove unused settings `CONFIDENCE_THRESHOLD`, `YOLO_POSE` (settings + `.env.example`). | settings, `.env.example` | S |
| 4.4 | Single log directory: point `DIAGNOSTIC_LOG_PATH` under `LOG_DIR`. | settings | S |
| 4.5 | Pick one model location (`models/`) and make the root `.env` match the README. | `.env`, README | S |
| 4.6 | Frontend: fix fallback upload error messages (415 = invalid MP4). | `frontend/src/lib/api.ts:363-368` | S |

---

## Phase 5 — Tests and repo hygiene

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 5.1 | conftest: also redirect `EVIDENCE_DIR`, processed-clip dir and `UPLOAD_DIR` to `tmp_path`; disable `cleanup_old_evidence` under `INVIGILATION_TESTING`. | `tests/conftest.py` | S |
| 5.2 | `test_phase8`: move `violation_service.clear()` and the `base_dir` swap out of module import into a fixture that restores state. | `tests/test_phase8.py:55-56, 449` | S |
| 5.3 | Move `backend/app/test/*` (module-level scripts with hard-coded `D:\` paths) to `scripts/` and rename so pytest never collects them. | `backend/app/test/` | S |
| 5.4 | Move root demo scripts (`benchmark_keypoint_geometry.py`, `debug_head.py`, `detect_only.py`, `person_detection_tracking_demo.py`, `suspicious_track.py`, `visualize_invigilation.py`) into `scripts/`; update README paths. | repo root | S |
| 5.5 | Add unit tests for every Phase 1 fix (see Phase 1 Verify). | `tests/` | M |

---

## Phase 6 — Optional cleanup (after the demo)

| # | Fix | Where | Effort |
|---|-----|-------|--------|
| 6.1 | Remove or wire up dead behaviour modules: `face.py`, `eyes.py`, `gaze.py`, `hands.py`, `objects.py`, `features.py`, `scheduler.py`, `tracker/roi.py`, unused `estimate_for_tracks`/`visualize` helpers. If removed, drop the always-"unknown" eye/gaze/face fields from the UI. | `ai/behavior/*`, `ai/tracker/roi.py` | M |
| 6.2 | Orientation: either feed it into fusion/rules or stop computing it every frame; clear stale `metadata["orientation"]`; return the smoothed score with the smoothed direction. Fix DOWN's dependency on shoulder width. | `ai/tracker/manager.py:351-355, 588-629`, `ai/behavior/orientation.py:156, 244-248, 515-540` | M |
| 6.3 | Remove the never-read `TemporalHistory` from `live.py`, or use it. | `api/v1/live.py:428, 620` | S |
| 6.4 | Frontend polish: show an error toast when review fails; keep `EvidenceLibrary` mounted across result states; pause health polling when the tab is hidden and avoid overlapping calls. | `EvidenceReviewPanel.tsx:46`, `DemoWorkspace.tsx:51-80`, `use-backend-status.ts` | S |
| 6.5 | Purge the 5 MB `fig_4_2_head_pose_behavior.png` from history only if repo size matters (rewrites history — coordinate first). | git | S |

---

## Suggested order and estimate

1. **Phase 0** — ~1 h. Unblocks everything.
2. **Phase 1.1, 1.2, 1.3, 1.6** + **2.1, 2.2, 2.6** — ~1–1.5 days. This is the demo-critical set.
3. Rest of **Phase 1–2** — ~1 day.
4. **Phase 3–5** — ~1–1.5 days.
5. **Phase 6** — as time allows.
