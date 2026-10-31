"""
Visual check for Phase 6: Temporal + Behavior + Rule Engine
Shows live window with pose, movement, and rule events
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import cv2, time
from app.config.settings import settings
from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.ai.behavior.schemas import BehaviorObservation
from app.ai.behavior.face import FaceAnalyzer
from app.ai.behavior.eyes import EyesAnalyzer
from app.ai.behavior.body import BodyPoseAnalyzer
from app.ai.behavior.fusion import BehaviorFusion
from app.services.temporal_history import TemporalHistory
from app.services.rule_engine import RuleEngine

VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
video = VideoManager(OpenCVCapture(VIDEO), source_id="phase6")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cpu")

# Phase 6 components
from app.ai.tracker.roi import ROIManager
roi_mgr = ROIManager()
face_analyzer = FaceAnalyzer()
eyes_analyzer = EyesAnalyzer()
body_analyzer = BodyPoseAnalyzer(device="cuda" if __import__("torch").cuda.is_available() else "cpu")
fusion = BehaviorFusion()
temporal = TemporalHistory(max_size=10, max_duration_seconds=10)
rule_engine = RuleEngine(config={
    "movement_threshold": 30.0,  # lower for demo to trigger more
    "interaction_distance": 120.0,
    "interaction_duration": 1.0,
    "candidate_duration": 0.3,
    "confirmation_duration": 0.5,
})

video.start()
detector.start()
cv2.namedWindow("Phase 6 - Behavior + Rule Engine", cv2.WINDOW_NORMAL)
print("="*70)
print("VISUAL PHASE 6 - Behavior + Rule Engine")
print("Green=CONFIRMED, Yellow=TENTATIVE, Red=LOST")
print("Panel shows Pose/ReID counts + recent Rule Engine events")
print("Press Q to exit")
print("="*70)

frame_counter = 0
last_dets = []
try:
    while video.is_running():
        frame = video.read()
        if frame is None:
            time.sleep(0.005)
            if not video.is_running():
                break
            continue
        frame_counter += 1
        # Detect every 2 for smooth - YOLO pose is full-frame, not per-student
        # Body pose via YOLO26n-Pose should be run once per frame (full-frame) then associated
        yolo_pose_observations = []  # will hold full-frame pose results for this frame
        if frame_counter % 2 == 0 or frame_counter == 1:
            dets = detector.detect(frame)
            # --- YOLO26n-Pose full-frame inference (the actual YOLO pose) ---
            # This is YOLO pose, not per-ROI crop - 40ms full-frame, shared GPU
            try:
                yolo_pose_observations = body_analyzer.analyze_frame(frame.image, frame_id=frame.frame_id, timestamp=frame.timestamp)
            except Exception:
                yolo_pose_observations = []
            tracks = tracker.update(dets, frame=frame)
            last_dets = dets
            # Phase 6: for each CONFIRMED track, run behavior pipeline and associate YOLO pose
            # Associate YOLO pose detections to StudentTrack via IoU (yolo_pose adapter)
            from app.ai.behavior.yolo_pose import YoloPoseAdapter
            pose_adapter = YoloPoseAdapter()
            # For YOLO pose, we need the raw YOLO pose result, not just observations
            # For this visual demo, we already have yolo_pose_observations from analyze_frame
            # Create a mock association: for each track, find best pose observation via IoU
            for track in tracks:
                if track.state.name != "CONFIRMED":
                    continue
                # ROI for face/eyes
                roi_set = roi_mgr.get_rois(track, frame.image.shape[1], frame.image.shape[0])
                # Face
                face_obs = face_analyzer.analyze(frame.image, roi_set.head, frame_id=frame.frame_id, timestamp=frame.timestamp)
                # Eyes (needs face)
                eyes_obs = eyes_analyzer.analyze(frame.image, face_obs, roi_set.head, frame_id=frame.frame_id, timestamp=frame.timestamp)
                # Body: find matching YOLO pose observation for this track via IoU
                body_obs = None
                best_iou = 0
                best_pose = None
                for pose_obs in yolo_pose_observations:
                    # YOLO pose observation has keypoints, but we need its bbox - reconstruct from keypoints or use pose's bbox
                    # For simplicity, use track's bbox vs pose's keypoints bbox (approx)
                    # YOLO pose person bbox is same as detection bbox, so we can approximate via track bbox vs pose keypoint bbox
                    # Here we just pick the closest pose by center distance
                    if pose_obs.keypoints:
                        # Estimate pose bbox from keypoints min/max
                        xs = [v[0] for v in pose_obs.keypoints.values() if v[2] > 0.3]
                        ys = [v[1] for v in pose_obs.keypoints.values() if v[2] > 0.3]
                        if xs and ys:
                            pose_bbox_center_x = sum(xs)/len(xs)
                            pose_bbox_center_y = sum(ys)/len(ys)
                            track_center_x = (track.motion.bbox.x1 + track.motion.bbox.x2)/2
                            track_center_y = (track.motion.bbox.y1 + track.motion.bbox.y2)/2
                            dist = ((pose_bbox_center_x - track_center_x)**2 + (pose_bbox_center_y - track_center_y)**2)**0.5
                            if dist < 100:  # close enough
                                best_pose = pose_obs
                                break
                if best_pose:
                    body_obs = best_pose
                else:
                    # Fallback: no matching pose, will be unavailable
                    from app.ai.behavior.schemas import BodyPoseObservation
                    body_obs = BodyPoseObservation(available=False, frame_id=frame.frame_id, timestamp=frame.timestamp)
                # For demo, use per-ROI body if no YOLO pose match
                if body_obs is None or not body_obs.available:
                    body_obs = body_analyzer.analyze(frame.image, roi_set.body, frame_id=frame.frame_id, timestamp=frame.timestamp)
                # Movement: derived from track motion
                from app.ai.behavior.features import person_velocity
                prev_obs = temporal.latest(track.track_id, "movement")
                temporal.append(track.track_id, "face", face_obs, timestamp=frame.timestamp)
                temporal.append(track.track_id, "eyes", eyes_obs, timestamp=frame.timestamp)
                if body_obs and body_obs.available:
                    temporal.append(track.track_id, "body", body_obs, timestamp=frame.timestamp)
                # Fusion
                behavior_obs = fusion.fuse(
                    student_id=track.track_id, frame_id=frame.frame_id, timestamp=frame.timestamp,
                    face=face_obs, eyes=eyes_obs, body_pose=body_obs
                )
                # Create behavior state
                behavior_state = fusion.create_behavior_state(
                    student_id=track.track_id, frame_id=frame.frame_id, timestamp=frame.timestamp,
                    behavior_obs=behavior_obs
                )
                # Rule engine
                events = rule_engine.evaluate(behavior_state, timestamp=frame.timestamp, frame_id=frame.frame_id)
                for ev in events:
                    print(f"Rule Event: {ev.event_type} student {ev.student_id} {ev.status} {ev.reason[:60]}")
                # Visual cue: if body pose available, print
                if body_obs and body_obs.available:
                    print(f"YOLO Pose: ID{track.track_id} shoulders {body_obs.left_shoulder} {body_obs.right_shoulder} wrists {body_obs.left_wrist} {body_obs.right_wrist} conf {body_obs.confidence:.2f}")
        else:
            for t in tracker.tracks:
                t.predict()
            dets = last_dets
            tracks = tracker.tracks

        # Draw
        for t in tracks:
            col = (0,255,0) if t.state.name=="CONFIRMED" else (0,255,255) if "TENTATIVE" in t.state.name else (0,0,255)
            b = t.motion.bbox
            cv2.rectangle(frame.image, (b.x1,b.y1),(b.x2,b.y2), col, 2)
            cv2.putText(frame.image, f"ID{t.track_id}", (b.x1, b.y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            # Show recent behavior if available
            recent_face = temporal.latest(t.track_id, "face")
            if recent_face and recent_face.detected:
                cv2.circle(frame.image, (b.x1+10, b.y1+10), 3, (255,0,0), -1)
            # Draw YOLO pose keypoints if available - dots only till wrist + eyes/ears per your ask (high visibility)
            recent_body = temporal.latest(t.track_id, "body")
            if recent_body and recent_body.available and recent_body.keypoints:
                # Draw keypoints as dots till wrist + eyes/ears (no hips/knees/ankles) - white border for visibility on 2560x1440
                for name in ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]:
                    kp = recent_body.keypoints.get(name) if recent_body.keypoints else None
                    if kp and kp[2] > 0.3:  # confidence >0.3
                        x, y = int(kp[0]), int(kp[1])
                        cv2.circle(frame.image, (x, y), 7, (255,255,255), -1)  # white border 7px
                        cv2.circle(frame.image, (x, y), 5, (0,165,255), -1)  # orange inner 5px

        # Panel
        cv2.rectangle(frame.image, (10,10),(400,130),(0,0,0), -1)
        cv2.putText(frame.image, f"Frame {frame.frame_id} Dets {len(dets)} Tracks {len(tracks)}", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Temporal {len(temporal.get_all_students())} students", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Rules active {len(rule_engine.get_active_events())} completed {len(rule_engine.get_completed_events())}", (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Pose {sum(1 for t in tracks if t.pose_history)} ReID {sum(1 for t in tracks if t.feature_history)}", (20,90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1)
        cv2.putText(frame.image, f"Q to exit", (20,110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)

        # Show recent events
        for i, ev in enumerate(rule_engine.get_active_events()[:2]):
            cv2.putText(frame.image, f"{ev.event_type} ID{ev.student_id}", (b.x1, b.y2+15+i*15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

        cv2.imshow("Phase 6 - Behavior + Rule Engine", frame.image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    video.stop()
    detector.stop()
    cv2.destroyAllWindows()
    print(f"Done - temporal students {len(temporal.get_all_students())} active events {len(rule_engine.get_active_events())} completed {len(rule_engine.get_completed_events())}")
