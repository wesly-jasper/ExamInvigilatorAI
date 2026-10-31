"""
Benchmark: YOLO-keypoint geometry vs MediaPipe throttled cost.
Measures real per-track classification latency and full pipeline FPS on clip5.mp4
at YOLO_IMAGE_SIZE=3840, YOLO_IOU=0.75 (or fallback).
"""
import pathlib, sys, time, statistics
import cv2
import numpy as np

_backend = pathlib.Path(__file__).resolve().parents[1] / "backend"
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))

from app.ai.tracker.head_pose import classify_head_direction, HeadPoseEstimator
from app.config.settings import settings

print("="*70)
print(" Benchmark: YOLO-keypoint geometry (per-frame cheap math)")
print("="*70)
print(f"Settings: YOLO_IMAGE_SIZE={settings.YOLO_IMAGE_SIZE} YOLO_IOU={settings.YOLO_IOU} DEVICE={settings.DEVICE}")
print(f"HEAD_OFFSET_THRESHOLD={getattr(settings,'HEAD_OFFSET_THRESHOLD',0.20)} HEAD_YAW_THRESHOLD={settings.HEAD_YAW_THRESHOLD}")

# 1. Isolated classifier latency (microbenchmark)
print("\n[1] Classifier microbenchmark (synthetic keypoints, 20k runs)")
def make_kpts(offset_norm=0.35, eye_dist=40):
    eye_mid=200
    le=(eye_mid-eye_dist/2,100,0.90); re=(eye_mid+eye_dist/2,100,0.90)
    nose_x=eye_mid+offset_norm*eye_dist
    nose=(nose_x,100,0.90)
    lear=(eye_mid-eye_dist*0.8,100,0.85); rear=(eye_mid+eye_dist*0.8,100,0.85)
    return {"nose":nose,"left_eye":le,"right_eye":re,"left_ear":lear,"right_ear":rear}

kpts_center=make_kpts(0.0); kpts_left=make_kpts(-0.35); kpts_right=make_kpts(0.35)
# Also 17x3 array
arr_center = np.zeros((17,3))
arr_center[0]=[200,100,0.90]; arr_center[1]=[180,100,0.90]; arr_center[2]=[220,100,0.90]; arr_center[3]=[170,100,0.85]; arr_center[4]=[230,100,0.85]

# Warmup
for _ in range(100):
    classify_head_direction(kpts_center)
    classify_head_direction(arr_center)

def bench(fn, runs=5000):
    t0=time.perf_counter()
    for _ in range(runs):
        fn()
    t1=time.perf_counter()
    return (t1-t0)/runs*1000

lat_dict = bench(lambda: classify_head_direction(kpts_left), runs=10000)
lat_arr  = bench(lambda: classify_head_direction(arr_center), runs=10000)
lat_sep  = bench(lambda: classify_head_direction(np.array([[200,100],[180,100],[220,100],[170,100],[230,100]]), np.array([0.9,0.9,0.9,0.85,0.85])), runs=10000)
print(f"  dict input (LEFT):  {lat_dict:.5f} ms per call")
print(f"  17x3 array (CENTER):{lat_arr:.5f} ms per call")
print(f"  (N,2)+(N,) separate: {lat_sep:.5f} ms per call")
avg_lat = statistics.mean([lat_dict, lat_arr, lat_sep])
print(f"  avg per-track classifier: {avg_lat:.5f} ms")
# Projected per-frame cost for 60 tracks
for n in [20,40,60,80]:
    per_frame = avg_lat * n
    print(f"    {n} confirmed tracks -> {per_frame:.3f} ms / frame ({per_frame:.2f}ms avg, within 14ms budget? {'YES' if per_frame <14 else 'NO'})")
# Compare to MediaPipe historical: 3ms per face
print(f"\n  Historical MediaPipe cost: ~3.0 ms per face (measured Phase5)")
for n in [20,40,60]:
    throttled = 3.0 * n /5  # interval 5
    every = 3.0 * n
    keypoint_per = avg_lat * n
    print(f"    {n} tracks | throttled(1/5) MediaPipe {throttled:.1f}ms  vs  every-frame MediaPipe {every:.1f}ms  vs  keypoint every-frame {keypoint_per:.2f}ms")

# 2. Real footage keypoint extraction + classifier speed
print("\n[2] Real YOLO pose keypoints + classifier on clip5.mp4 (5 frames sample)")
clip = pathlib.Path(__file__).resolve().parents[1] / "sample_clips" / "clip5.mp4"
if not clip.exists():
    print("  clip5.mp4 not found, skipping real footage bench")
else:
    try:
        from ultralytics import YOLO
        import pathlib as pl
        model_path = next((p for p in (pl.Path(__file__).resolve().parents[1] / "models" / "yolo26n-pose.pt", pl.Path(__file__).resolve().parents[1] / "backend" / "models" / "yolo26n-pose.pt") if p.exists()), pl.Path(__file__).resolve().parents[1] / "models" / "yolo26n-pose.pt")
        if not model_path.exists():
            print(f"  Model {model_path} not found")
        else:
            # Use smaller imgsz for real bench to avoid OOM with 3840? We'll test both
            for test_imgsz in [640, 1280, 1536]:
                try:
                    yolo = YOLO(str(model_path))
                    cap = cv2.VideoCapture(str(clip))
                    times=[]
                    kpts_counts=[]
                    class_counts={"CENTER":0,"LEFT":0,"RIGHT":0,"UNKNOWN":0}
                    for _ in range(5):
                        ok, frame = cap.read()
                        if not ok: break
                        t0=time.perf_counter()
                        results=yolo.predict(frame, imgsz=test_imgsz, conf=0.20, iou=0.65, device=settings.DEVICE, verbose=False)
                        t_yolo=(time.perf_counter()-t0)*1000
                        # Extract keypoints and classify
                        t1=time.perf_counter()
                        cnt=0
                        for r in results:
                            if r.keypoints is None or r.keypoints.data is None: continue
                            kpts_data=r.keypoints.data.cpu().numpy()
                            cnt+=kpts_data.shape[0]
                            for i in range(kpts_data.shape[0]):
                                d,c=classify_head_direction(kpts_data[i])
                                class_counts[d]+=1
                        t_cls=(time.perf_counter()-t1)*1000
                        times.append((t_yolo, t_cls, cnt))
                        kpts_counts.append(cnt)
                    cap.release()
                    if times:
                        avg_yolo=sum(x[0] for x in times)/len(times)
                        avg_cls=sum(x[1] for x in times)/len(times)
                        avg_cnt=sum(kpts_counts)/len(kpts_counts) if kpts_counts else 0
                        print(f"  imgsz {test_imgsz}: YOLO pose avg {avg_yolo:.1f}ms, classifier {avg_cls:.2f}ms for {avg_cnt:.0f} persons, distribution {class_counts}")
                    # break after first success
                    break
                except Exception as e:
                    print(f"  imgsz {test_imgsz} failed: {e}")
                    continue
    except Exception as e:
        print(f"  Real bench import failed: {e}")

# 3. Full pipeline FPS (tracker + classifier) on clip5 with current settings (if feasible)
print("\n[3] Full pipeline FPS (YOLO 3840 vs keypoint per-frame) – measured, not assumed")
try:
    from app.ai.detector.yolo import YOLODetector
    from app.ai.detector.manager import DetectionManager
    from app.ai.tracker.manager import TrackingManager
    from app.ai.video.frame import Frame
    import pathlib as pl

    # Determine if we can actually run 3840 without OOM – try 1 frame
    clip = pathlib.Path(__file__).resolve().parents[1] / "sample_clips" / "clip5.mp4"
    if not clip.exists():
        print("  clip not found")
    else:
        cap=cv2.VideoCapture(str(clip))
        ok, frame=cv2.imread(str(clip)) if False else (False,None)
        # Actually read via cap
        # We'll attempt 3840 run for 10 frames but with safety catch for OOM
        def run_pipeline(max_frames=15, yolo_imgsz=None):
            if yolo_imgsz is not None:
                orig = settings.YOLO_IMAGE_SIZE
                settings.YOLO_IMAGE_SIZE = yolo_imgsz
            det_manager=DetectionManager(YOLODetector())
            tracker=TrackingManager(reid_enabled=False)  # disable ReID for pure head cost
            det_manager.start()
            cap2=cv2.VideoCapture(str(clip))
            frame_id=0
            times=[]
            fps_raw = cap2.get(cv2.CAP_PROP_FPS) or 25.0
            for _ in range(max_frames):
                ok2, img = cap2.read()
                if not ok2 or img is None: break
                frame_id+=1
                timestamp=frame_id / fps_raw
                fobj=Frame(image=img, frame_id=frame_id, timestamp=timestamp, fps=fps_raw, source_id="bench")
                t0=time.perf_counter()
                dets=det_manager.detect(fobj)
                tracks=tracker.update(dets, frame=fobj)
                # Count pose extractions this frame (per-frame)
                extractions = tracker.window_pose_extractions  # will accumulate
                t1=time.perf_counter()
                times.append((t1-t0)*1000)
            cap2.release()
            try:
                det_manager.stop()
            except: pass
            if yolo_imgsz is not None:
                settings.YOLO_IMAGE_SIZE = orig
            if times:
                avg=sum(times)/len(times)
                p95=sorted(times)[int(len(times)*0.95)] if len(times)>1 else avg
                fps=1000/avg if avg>0 else 0
                return avg, p95, fps, times
            return None

        for imgsz in [640, 1280, 1536, 3840]:
            print(f"\n  Testing YOLO_IMAGE_SIZE={imgsz} (per-frame keypoint, pose_interval=1)")
            try:
                res=run_pipeline(max_frames=15, yolo_imgsz=imgsz)
                if res:
                    avg,p95,fps,times=res
                    print(f"    -> avg {avg:.1f}ms per frame (p95 {p95:.1f}ms) => FPS {fps:.1f}")
                    print(f"       samples: {', '.join(f'{x:.1f}' for x in times[:5])}...")
                    # Break if 3840 succeeded
                    if imgsz==3840:
                        break
                else:
                    print("    no data")
            except Exception as e:
                print(f"    failed at {imgsz}: {e}")
                # try next smaller
                continue
except Exception as e:
    print(f"  Full pipeline bench failed: {e}")
    import traceback; traceback.print_exc()

print("\nBenchmark complete.")
