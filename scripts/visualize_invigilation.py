"""
ExamInvigilationAI - pipeline visualizer.

Runs a video through the same pipeline as the live session (backend/app/api/v1/live.py)
and shows / saves the annotated result, with a large current-FPS readout:

  shared YOLO pose detector (device / half / image size from settings, warmed up)
  -> batched detection on every LIVE_FRAME_STRIDE-th frame, prefetched on a worker thread
  -> TrackingManager (Kalman + Hungarian + ReID)
  -> head pose from keypoints, wrists + shoulder-based reach region
  -> BehaviorFusion -> RuleEngine (HANDS_OFF_DESK, PEEPING, ITEM_EXCHANGE; YELLOW/RED timers)
     with the confirmation-gap reset and end-of-video finalisation
  -> the live overlay (_draw_hud) + FPS panel

The per-track helpers and the overlay are imported from live.py, so this script cannot
drift from what the app does. Nothing is written to the violations DB and no evidence
clips are made.

Usage:
  python scripts/visualize_invigilation.py
  python scripts/visualize_invigilation.py --video sample_clips/clip5.mp4 --max-frames 300
  python scripts/visualize_invigilation.py --headless --output clips/visual_invigilation_demo.mp4
  python scripts/visualize_invigilation.py --stride 1 --skeleton

Keys (window mode): Q quit, P pause/resume, S snapshot.
"""
import argparse
import math
import pathlib
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

# Ensure backend modules can be imported
_proj_root = pathlib.Path(__file__).resolve().parents[1]
_backend_dir = _proj_root / "backend"
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from app.ai.behavior.fusion import BehaviorFusion
from app.ai.behavior.schemas import BodyPoseObservation, HeadPoseObservation, MovementObservation
from app.ai.detector.manager import DetectionManager
from app.ai.tracker.head_pose import HeadPoseEstimator
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.api.v1.live import (
    _current_keypoints,
    _draw_hud,
    _head_from_track,
    _prefetched_detections,
    _read_batch,
    _wrist_region,
    _wrists_from_track,
)
from app.config.settings import resolve_device, resolve_half, resolve_image_size, settings
from app.services.rule_engine import ConfirmationGapTracker, EventStatus, RuleEngine
from app.services.runtime import get_shared_detector

# COCO-17 keypoint index pairs for the optional skeleton overlay.
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]
FPS_EMA_ALPHA = 0.2


def _draw_skeleton(disp, kpts, scale: float, conf_thresh: float) -> None:
    if kpts is None or len(kpts) < 17:
        return
    pts = [(int(k[0] * scale), int(k[1] * scale), float(k[2])) for k in kpts]
    for a, b in COCO_SKELETON:
        if pts[a][2] >= conf_thresh and pts[b][2] >= conf_thresh:
            cv2.line(disp, pts[a][:2], pts[b][:2], (190, 190, 190), 1, cv2.LINE_AA)
    for x, y, c in pts:
        if c >= conf_thresh:
            cv2.circle(disp, (x, y), 2, (255, 200, 0), -1)


def _draw_fps_panel(disp, current_fps: float, avg_fps: float, video_fps: float, stride: int, infer_ms: float) -> None:
    """Large current-FPS readout, top-left just below the HUD strip."""
    w_img = disp.shape[1]
    s = max(0.6, w_img / 1280.0)
    big_scale, big_thick = 2.4 * s, max(3, int(round(5 * s)))
    small_scale, small_thick = 0.6 * s, max(1, int(round(2 * s)))
    big = f"{current_fps:5.1f} FPS"
    small = f"avg {avg_fps:.1f} | infer {infer_ms:.0f} ms | video {video_fps:.0f} fps / stride {stride}"
    (bw, bh), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_DUPLEX, big_scale, big_thick)
    (sw, sh), _ = cv2.getTextSize(small, cv2.FONT_HERSHEY_SIMPLEX, small_scale, small_thick)
    pad = int(12 * s)
    x0, y0 = int(10 * s), 65
    x1, y1 = x0 + max(bw, sw) + 2 * pad, y0 + bh + sh + 3 * pad
    # Green when the pipeline keeps up with the analysed frame rate, amber/red when it falls behind.
    target = video_fps / max(1, stride)
    color = (0, 230, 0) if current_fps >= 0.9 * target else (0, 190, 255) if current_fps >= 0.5 * target else (0, 0, 255)
    roi = disp[y0:y1, x0:x1]
    if roi.size:
        disp[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.12, roi * 0 + 10, 0.88, 0)
    cv2.rectangle(disp, (x0, y0), (x1, y1), color, max(2, int(3 * s)))
    cv2.putText(disp, big, (x0 + pad, y0 + pad + bh), cv2.FONT_HERSHEY_DUPLEX, big_scale, color, big_thick, cv2.LINE_AA)
    cv2.putText(disp, small, (x0 + pad, y1 - pad), cv2.FONT_HERSHEY_SIMPLEX, small_scale, (230, 230, 230), small_thick, cv2.LINE_AA)


def _log_events(events, label_ts: float) -> None:
    for ev in events:
        status = ev.status.value if hasattr(ev.status, "value") else str(ev.status)
        print(f"  [{label_ts:7.2f}s] student #{ev.student_id} {ev.rule_id} -> {status} ({ev.duration:.1f}s)")


def run_visualization(video_path: str, max_frames: int | None, headless: bool, output_path: str | None,
                      stride: int, skeleton: bool) -> None:
    clip_file = pathlib.Path(video_path)
    if not clip_file.exists():
        print(f"ERROR: video file {video_path} does not exist")
        return

    print("=" * 72)
    print("  ExamInvigilationAI - pipeline visualizer (same pipeline as the live session)")
    print(f"  Video: {clip_file}")
    print(f"  Model: {settings.YOLO_MODEL} | device {resolve_device()} | half {resolve_half()} | imgsz {resolve_image_size()}")
    print(f"  Stride: every {stride} frame(s) | conf {settings.YOLO_CONFIDENCE} iou {settings.YOLO_IOU}")
    print(f"  Rules: hands-off {settings.HANDS_OFF_YELLOW:g}/{settings.HANDS_OFF_RED:g}s | "
          f"peeping {settings.PEEPING_YELLOW:g}/{settings.PEEPING_RED:g}s | "
          f"item exchange {settings.ITEM_EXCHANGE_YELLOW:g}/{settings.ITEM_EXCHANGE_RED:g}s")
    print("=" * 72)

    video = VideoManager(OpenCVCapture(str(clip_file)), source_id="visualizer", preserve_all_frames=True, queue_size=2)
    detector = DetectionManager(get_shared_detector())
    tracker = TrackingManager()
    rule_engine = RuleEngine()
    fusion = BehaviorFusion()
    head_estimator = HeadPoseEstimator()
    confirmation_gaps = ConfirmationGapTracker(settings.RULE_GAP_RESET_SECONDS)

    print("Loading detector, ReID and MediaPipe (includes warm-up)...")
    detector.start()
    tracker.warm_up()
    if not video.start():
        print("ERROR: could not open video")
        detector.stop()
        return

    window = "ExamInvigilationAI - pipeline visualizer"
    if not headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    # Drawing and video writing run on their own thread, in order (as in live.py).
    render_pool = ThreadPoolExecutor(1, thread_name_prefix="render")
    rendered: deque = deque()
    output = {"writer": None}
    last_disp = None

    def render(image, students, keypoints, frame_id, current_fps, avg_fps, video_fps, infer_ms):
        frame_h, frame_w = image.shape[:2]
        scale = min(1.0, float(settings.ANNOTATED_MAX_WIDTH) / float(frame_w))
        if scale < 1.0:
            disp = cv2.resize(image, (int(frame_w * scale), int(frame_h * scale)), interpolation=cv2.INTER_AREA)
        else:
            disp = image.copy()
        for kpts in keypoints:
            _draw_skeleton(disp, kpts, scale, settings.WRIST_CONFIDENCE_THRESHOLD)
        disp = _draw_hud(disp, students, frame_id, current_fps, scale)
        _draw_fps_panel(disp, current_fps, avg_fps, video_fps, stride, infer_ms)
        if output_path:
            if output["writer"] is None:
                out = pathlib.Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                output["writer"] = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   max(1.0, video_fps / stride), (disp.shape[1], disp.shape[0]))
            output["writer"].write(disp)
        return disp
    prev_centers: dict[int, tuple[float, float, float]] = {}
    known_track_ids: set[int] = set()
    analysed = 0
    last_ts = last_frame_id = None
    current_fps = 0.0
    infer_ms = 0.0
    run_start = time.perf_counter()
    last_frame_done = run_start
    paused = False

    def read_analysed():
        while True:
            frame = video.read()
            if frame is None or int(frame.frame_id) % stride == 0:
                return frame

    try:
        # Detection of the next frames overlaps tracking/rules of the current one (as in live.py).
        for f, dets, infer_ms in _prefetched_detections(lambda: _read_batch(read_analysed, video), detector):

            tracks = tracker.update(dets, frame=f)
            frame_ts = float(f.timestamp)
            frame_id = int(f.frame_id)
            last_ts, last_frame_id = frame_ts, frame_id
            video_fps = float(getattr(f, "fps", 25.0) or 25.0)
            frame_h, frame_w = f.image.shape[:2]

            current_ids = {int(t.track_id) for t in tracker.tracks}
            for removed_id in known_track_ids - current_ids:
                _log_events(rule_engine.remove_student(removed_id, end_time=frame_ts, end_frame=frame_id), frame_ts)
                prev_centers.pop(removed_id, None)
                confirmation_gaps.forget(removed_id)
            known_track_ids = current_ids

            # Phase 1: behaviour states for all live tracks (ITEM_EXCHANGE needs all of them).
            collected = []
            frame_beh_states = []
            for t in tracks:
                if t.state.name == "REMOVED":
                    continue
                bb = t.motion.bbox
                head = _head_from_track(t, frame_id, head_estimator)
                lw_kpt, rw_kpt = _wrists_from_track(t, frame_id)
                head_dir, head_yaw, head_pitch, head_roll, head_conf, head_detected, _ = head
                vx, vy = float(t.motion.velocity_x), float(t.motion.velocity_y)
                beh_obs = fusion.fuse(
                    student_id=int(t.track_id), frame_id=frame_id, timestamp=frame_ts,
                    head_pose=HeadPoseObservation(
                        available=head_detected, yaw=head_yaw, pitch=head_pitch, roll=head_roll,
                        direction=head_dir, confidence=head_conf, frame_id=frame_id, timestamp=frame_ts,
                    ),
                    body_pose=BodyPoseObservation(
                        available=(lw_kpt is not None or rw_kpt is not None),
                        left_wrist=lw_kpt, right_wrist=rw_kpt, frame_id=frame_id, timestamp=frame_ts,
                    ),
                    movement=MovementObservation(
                        available=False, body_movement=None, velocity_x=vx, velocity_y=vy,
                        frame_id=frame_id, timestamp=frame_ts,
                    ),
                    track_bbox=bb,
                    confidence=float(getattr(t, "confidence", 0.0) or 0.0),
                )
                beh_state = fusion.create_behavior_state(
                    student_id=int(t.track_id), frame_id=frame_id, timestamp=frame_ts,
                    behavior_obs=beh_obs, movement_features={}, track_bbox=bb,
                    wrist_region=_wrist_region(t, frame_id),
                )
                frame_beh_states.append(beh_state)
                collected.append((t, bb, head, lw_kpt, rw_kpt, beh_state))

            # Phase 2: rules per confirmed student with full frame context.
            students: list[dict] = []
            for t, bb, head, lw_kpt, rw_kpt, beh_state in collected:
                track_id = int(t.track_id)
                head_dir, head_yaw = head[0], head[1]
                x1, y1, x2, y2 = float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                prev = prev_centers.get(track_id)
                if prev is not None and frame_ts - prev[2] > 0:
                    body_movement = math.hypot(cx - prev[0], cy - prev[1]) / (frame_ts - prev[2])
                    beh_state.body_movement = body_movement
                    beh_state.movement_state = "moving" if body_movement > 50 else "stationary" if body_movement < 5 else "normal"
                prev_centers[track_id] = (cx, cy, frame_ts)

                state_name = t.state.name.lower()
                if state_name != "confirmed":
                    confirmation_gaps.unconfirmed(track_id, frame_ts)
                else:
                    reset_at = confirmation_gaps.confirmed(track_id, frame_ts, frame_id)
                    if reset_at is not None:
                        _log_events(rule_engine.reset_student(track_id, end_time=reset_at[0], end_frame=reset_at[1]), frame_ts)
                    _log_events(rule_engine.evaluate(
                        beh_state, timestamp=frame_ts, frame_id=frame_id,
                        students=frame_beh_states, frame_width=frame_w, frame_height=frame_h,
                    ), frame_ts)

                active_rules, warning_rules = [], []
                for open_ev in rule_engine.get_open_events():
                    if open_ev.student_id == track_id:
                        (active_rules if open_ev.status == EventStatus.ACTIVE else warning_rules).append(str(open_ev.rule_id))
                students.append({
                    "track_id": track_id,
                    "bbox": [x1, y1, x2, y2],
                    "state": state_name,
                    "head_direction": head_dir,
                    "head_yaw": head_yaw,
                    "left_wrist_pos": list(lw_kpt) if lw_kpt else None,
                    "right_wrist_pos": list(rw_kpt) if rw_kpt else None,
                    "violation_active": bool(active_rules),
                    "active_violations": active_rules,
                    "warning_violations": warning_rules,
                })

            # Current FPS: analysed frames per second (detection and drawing run alongside on their own threads),
            # smoothed so the number is readable.
            now = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now - last_frame_done)
            last_frame_done = now
            current_fps = inst_fps if analysed == 0 else (1 - FPS_EMA_ALPHA) * current_fps + FPS_EMA_ALPHA * inst_fps
            analysed += 1
            avg_fps = analysed / max(1e-6, now - run_start)

            keypoints = [_current_keypoints(t, frame_id)[1] for t, *_ in collected] if skeleton else []
            rendered.append(render_pool.submit(render, f.image, students, keypoints, frame_id,
                                               current_fps, avg_fps, video_fps, infer_ms))
            # Collect finished frames; wait for the oldest only if 4 are queued.
            while rendered and (rendered[0].done() or len(rendered) > 4):
                last_disp = rendered.popleft().result()
                if not headless:
                    cv2.imshow(window, last_disp)

            if not headless:
                key = cv2.waitKey(1) & 0xFF
                while True:
                    if key in (ord("q"), ord("Q")):
                        raise KeyboardInterrupt
                    if key in (ord("s"), ord("S")) and last_disp is not None:
                        snap = _proj_root / "clips" / f"snapshot_frame_{frame_id}.jpg"
                        snap.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(snap), last_disp)
                        print(f"Saved snapshot {snap}")
                    if key in (ord("p"), ord("P")):
                        paused = not paused
                    if not paused:
                        break
                    key = cv2.waitKey(100) & 0xFF
                last_frame_done = time.perf_counter()  # time spent paused is not pipeline time

            if analysed % 25 == 0:
                confirmed = sum(1 for s in students if s["state"] == "confirmed")
                print(f"  frame {frame_id} | {current_fps:.1f} FPS (avg {avg_fps:.1f}) | infer {infer_ms:.0f} ms | "
                      f"dets {len(dets)} confirmed {confirmed} | open events {len(rule_engine.get_open_events())}")
            if max_frames is not None and frame_id + 1 >= max_frames:
                break
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        if last_ts is not None:
            _log_events(rule_engine.finalize_active_events(last_ts, last_frame_id), last_ts)
        video.stop()
        detector.stop()
        tracker.close()
        render_pool.shutdown(wait=True)
        for future in rendered:
            future.result()  # surface render errors
        if output["writer"] is not None:
            output["writer"].release()
        if not headless:
            cv2.destroyAllWindows()

    elapsed = max(1e-6, time.perf_counter() - run_start)
    completed = rule_engine.get_completed_events()
    print("=" * 72)
    print(f"  Analysed frames: {analysed} in {elapsed:.1f}s -> average {analysed / elapsed:.1f} FPS (stride {stride})")
    if output_path and output["writer"] is not None:
        print(f"  Annotated video: {output_path}")
    print(f"  Events: {len(completed)} total")
    for ev in completed[:20]:
        print(f"    - student #{ev.student_id} {ev.rule_id} {ev.duration:.1f}s severity {ev.severity.value}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a video through the live invigilation pipeline and show the result")
    parser.add_argument("--video", default=str(_proj_root / "sample_clips" / "clip5.mp4"), help="input video")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this source frame (default: whole video)")
    parser.add_argument("--headless", action="store_true", help="no window; just write --output")
    parser.add_argument("--output", default=str(_proj_root / "clips" / "visual_invigilation_demo.mp4"),
                        help="annotated MP4 to write ('' to skip)")
    parser.add_argument("--stride", type=int, default=int(settings.LIVE_FRAME_STRIDE),
                        help="analyse every Nth frame (default: LIVE_FRAME_STRIDE, as in the live session)")
    parser.add_argument("--skeleton", action="store_true", help="draw pose keypoints")
    args = parser.parse_args()
    run_visualization(args.video, args.max_frames, args.headless, args.output or None, max(1, args.stride), args.skeleton)


if __name__ == "__main__":
    main()
