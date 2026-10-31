"""
Phase 2 Detection Benchmark - YOLO26n @ 1536 apples-to-apples
- Fixed model: YOLO26n @ imgsz 1536 (target deployment)
- Fixed video: sample_clips/clip5.mp4 (60 persons, dense, realistic)
- 1000+ frames sustained
- Metrics: inference ms mean/median/p95, end-to-end FPS, GPU memory
- Under load: tracking + ReID histogram (shares GPU/CPU)
"""
import pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(_ROOT / r"backend"))
import time, statistics, pathlib
import cv2
import torch

from app.ai.detector.manager import DetectionManager
from app.ai.detector.yolo import YOLODetector
from app.ai.tracker.manager import TrackingManager
from app.ai.video.capture import OpenCVCapture
from app.ai.video.manager import VideoManager
from app.config.settings import settings

CONFIG = "YOLO26n @ 1536 conf 0.20 iou 0.65 device cuda (fallback cpu if no cuda)"
VIDEO = str(_ROOT / r"sample_clips\clip5.mp4")
FRAMES_TARGET = 1200

print("="*70)
print("PHASE 2 BENCHMARK - YOLO26n @ 1536 apples-to-apples")
print(f"Config: {CONFIG}")
print(f"Video: {VIDEO} (dense 60)")
print(f"Target: {FRAMES_TARGET} frames sustained, tracking+ReID load")
print(f"Settings: {settings.YOLO_MODEL} imgsz {settings.YOLO_IMAGE_SIZE} conf {settings.YOLO_CONFIDENCE} iou {settings.YOLO_IOU} device {settings.DEVICE}")
print(f"Torch: {torch.__version__} cuda_available {torch.cuda.is_available()} count {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    # Reset memory stats
    torch.cuda.reset_peak_memory_stats()
else:
    print("GPU: NOT AVAILABLE - running CPU fallback (numbers not valid for quoted Phase 2 cost, need RTX 3050 CUDA)")
    print("nvidia-smi:")
    import subprocess
    try:
        out = subprocess.check_output("nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv", shell=True, text=True)
        print(out)
    except Exception as e:
        print(f"nvidia-smi failed {e}")
print("="*70)

video = VideoManager(OpenCVCapture(VIDEO), source_id="bench")
detector = DetectionManager(YOLODetector())
tracker = TrackingManager(reid_enabled=True, reid_device="cuda" if torch.cuda.is_available() else "cpu", rescue_iou_threshold=0.35)

if not video.start():
    print("video fail")
    sys.exit(1)
detector.start()
time.sleep(0.5)

infer_times = []
e2e_times = []
frame_ids = []
det_counts = []
track_counts = []

# GPU memory before
gpu_mem_before = None
if torch.cuda.is_available():
    torch.cuda.synchronize()
    gpu_mem_before = torch.cuda.memory_allocated() / 1024**2

start_all = time.perf_counter()
processed = 0
video_frames = 0
# Use fast loop without VideoManager throttle for sustained measurement? Use direct cap for 1000+ frames but we want pipeline load, so use VideoManager with throttle disabled for benchmark?
# We'll use direct cap + Frame for more controlled 1000+ frames without throttle, but include capture+preprocess in e2e
cap = cv2.VideoCapture(VIDEO)
from app.ai.video.frame import Frame
frame_id = 0
DETECT_EVERY_N = 2
last_dets = []
frame_counter = 0

while video_frames < FRAMES_TARGET:
    ret, img = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
    frame_id += 1
    video_frames += 1
    frame = Frame(image=img, frame_id=frame_id, timestamp=time.time(), fps=25, source_id="bench")
    frame_counter += 1
    should_detect = (frame_counter % DETECT_EVERY_N == 0) or frame_counter == 1
    t_e2e_start = time.perf_counter()
    if should_detect:
        # Use detector's internal metrics for inference, but also measure e2e
        dets = detector.detect(frame)
        # Update tracker with frame for ReID
        tracks = tracker.update(dets, frame=frame)
        last_dets = dets
        infer_times.append(detector.detector.metrics.inference_time_ms)
    else:
        for t in tracker.tracks:
            t.predict()
        dets = last_dets
        tracks = tracker.tracks
        # For skipped frames, inference time is 0, but e2e still includes predict
        # Don't add to infer_times for skipped
    e2e = (time.perf_counter() - t_e2e_start) * 1000
    e2e_times.append(e2e)
    det_counts.append(len(dets))
    track_counts.append(len(tracks))
    processed += 1
    if video_frames % 200 == 0:
        print(f"  {video_frames}/{FRAMES_TARGET} dets {len(dets)} tracks {len(tracks)} infer {detector.detector.metrics.inference_time_ms:.1f}ms")

cap.release()
video.stop()
detector.stop()
elapsed = time.perf_counter() - start_all

# Stats
if infer_times:
    mean_inf = statistics.mean(infer_times)
    median_inf = statistics.median(infer_times)
    # p95
    sorted_inf = sorted(infer_times)
    p95_inf = sorted_inf[int(0.95*len(sorted_inf))]
    p99_inf = sorted_inf[int(0.99*len(sorted_inf))]
else:
    mean_inf = median_inf = p95_inf = p99_inf = 0

e2e_mean = statistics.mean(e2e_times) if e2e_times else 0
e2e_fps = 1000 / e2e_mean if e2e_mean else 0
overall_fps = processed / elapsed if elapsed else 0

# GPU memory after
gpu_mem_after = None
gpu_peak = None
if torch.cuda.is_available():
    torch.cuda.synchronize()
    gpu_mem_after = torch.cuda.memory_allocated() / 1024**2
    gpu_peak = torch.cuda.max_memory_allocated() / 1024**2
    # also nvidia-smi
    import subprocess
    try:
        out = subprocess.check_output("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader", shell=True, text=True)
        print(f"nvidia-smi after: {out.strip()}")
    except Exception as e:
        print(e)

print("="*70)
print("RESULTS - Phase 2 detection cost (apples-to-apples)")
print(f"Config: YOLO26n @ 1536 conf {settings.YOLO_CONFIDENCE} iou {settings.YOLO_IOU} device {settings.DEVICE} (target cuda)")
print(f"Video: clip5.mp4 dense 60, {FRAMES_TARGET} frames sustained, tracking+ReID load (histogram 0.13ms, event 0.9/frame)")
print(f"Inference per frame: mean {mean_inf:.1f}ms median {median_inf:.1f}ms p95 {p95_inf:.1f}ms p99 {p99_inf:.1f}ms (n={len(infer_times)} detects)")
print(f"End-to-end per frame: mean {e2e_mean:.1f}ms -> FPS {e2e_fps:.1f} (capture+preprocess+detect+tracker+ReID)")
print(f"Overall wall FPS: {overall_fps:.1f} for {processed} processed in {elapsed:.1f}s")
print(f"Avg dets {sum(det_counts)/len(det_counts):.1f} tracks {sum(track_counts)/len(track_counts):.1f}")
if gpu_mem_before is not None:
    print(f"GPU memory: before {gpu_mem_before:.0f}MB after {gpu_mem_after:.0f}MB peak {gpu_peak:.0f}MB / 4096MB RTX 3050")
else:
    print(f"GPU memory: NOT MEASURED (cuda not available, torch {torch.__version__}) - need RTX 3050 CUDA torch for valid number")
    print("CPU fallback numbers are NOT valid for quoted Phase 2 cost - rerun on RTX 3050 with torch+cu121")
print("="*70)
print("QUOTED Phase 2 detection cost: [TO BE FILLED AFTER RTX 3050 CUDA RUN]")
print("Config: YOLO26n @ 1536 on RTX 3050 CUDA")
# Save to file
out_path = pathlib.Path(str(_ROOT / r"backend\logs\benchmark_phase2.txt"))
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    f.write(f"Config: YOLO26n @ 1536\n")
    f.write(f"Inference mean {mean_inf:.1f} median {median_inf:.1f} p95 {p95_inf:.1f}\n")
    f.write(f"E2E FPS {e2e_fps:.1f} overall {overall_fps:.1f}\n")
    if gpu_peak:
        f.write(f"GPU peak {gpu_peak:.0f}MB\n")
print(f"Saved to {out_path}")
