import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T

from app.ai.detector.models import BoundingBox

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[3]   # backend/
_PROJECT_ROOT = _BACKEND_ROOT.parent
_DEFAULT_OSNET_FILE = "osnet_x0_25_msmt17.pt"
REID_MAX_BATCH = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# CUDA-graph batch sizes: a batch runs in the smallest bucket that fits, padded.
REID_GRAPH_BUCKETS = (8, 16, 32, REID_MAX_BATCH)


_no_stream = contextlib.nullcontext


class LightweightReIDExtractor:
    """
    Event-triggered lightweight appearance embedding extractor.
    Shares GPU with YOLO (device configurable), <10ms per single-bbox call.
    OSNet x0_25 (msmt17 weights, settings.REID_WEIGHTS) on CUDA when real weights load;
    32-bin-per-channel colour histogram otherwise (CPU default).
    """

    def __init__(
        self,
        device: str = "cpu",
        dim: int = 128,
        input_size: tuple[int, int] = (128, 64),
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dim = dim
        self.input_h, self.input_w = input_size
        self.model: Optional[nn.Module] = None
        self.model_name = "uninitialized"
        # bucket size -> (static input, graph, static output); empty = eager forward.
        self._graphs: dict[int, tuple[torch.Tensor, "torch.cuda.CUDAGraph", torch.Tensor]] = {}
        self._graph_lock = threading.Lock()
        # High-priority stream: ReID runs on the tracking thread while YOLO keeps the GPU
        # busy from the detection thread; this lets its small kernels go first.
        self._stream = torch.cuda.Stream(device=self.device, priority=-1) if self.device.type == "cuda" else None
        self._mean = self._std = None
        self._load_model()

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ])
        self._warmup()

    def _resolve_weights_path(self) -> Optional[Path]:
        """
        Resolve OSNet weights: settings.REID_WEIGHTS (absolute, or relative to the
        project root, then to backend/), else the default file name in
        backend/models/ or <project>/models/.
        """
        configured = None
        try:
            from app.config.settings import settings
            configured = getattr(settings, "REID_WEIGHTS", None)
        except Exception as e:  # settings import should never fail, but don't crash ReID
            logger.warning("ReID: could not read settings (%s)", e)
        candidates: list[Path] = []
        if configured:
            p = Path(configured)
            if p.is_absolute():
                candidates.append(p)
            else:
                candidates += [_PROJECT_ROOT / p, _BACKEND_ROOT / p]
        candidates += [
            _BACKEND_ROOT / "models" / _DEFAULT_OSNET_FILE,
            _PROJECT_ROOT / "models" / _DEFAULT_OSNET_FILE,
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    @staticmethod
    def _import_osnet_x0_25():
        """
        Import torchreid's osnet_x0_25 builder. Importing the torchreid package
        pulls in tensorboard (which breaks with some protobuf versions), so fall
        back to loading the standalone osnet.py module file directly.
        """
        try:
            from torchreid.reid.models.osnet import osnet_x0_25
            return osnet_x0_25
        except Exception as e:
            logger.info("ReID: torchreid package import failed (%s); loading osnet.py directly", e)
        import importlib.util
        spec = importlib.util.find_spec("torchreid")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("torchreid not installed")
        osnet_file = Path(list(spec.submodule_search_locations)[0]) / "reid" / "models" / "osnet.py"
        mod_spec = importlib.util.spec_from_file_location("_standalone_osnet", osnet_file)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module.osnet_x0_25

    def _load_model(self):
        """
        CPU -> colour histogram (0.13ms vs ~29ms OSNet on CPU).
        CUDA -> OSNet x0_25 only if real weights load; otherwise histogram.
        Random-weight networks are never used (they give meaningless embeddings).
        """
        self.model = None
        self.model_name = "histogram"
        if str(self.device) == "cpu":
            logger.info("ReID: CPU mode, using %dd colour histogram", self.dim)
            return

        weights = self._resolve_weights_path()
        if weights is None:
            logger.warning("ReID: no OSNet weights found (set REID_WEIGHTS); using colour histogram")
            return
        try:
            osnet_x0_25 = self._import_osnet_x0_25()
            model = osnet_x0_25(num_classes=1041, pretrained=False)
            ckpt = torch.load(str(weights), map_location="cpu")
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            filtered = {k.replace("module.", ""): v for k, v in state.items() if "classifier" not in k}
            result = model.load_state_dict(filtered, strict=False)
            missing = [k for k in result.missing_keys if "classifier" not in k]
            if missing:
                raise RuntimeError(f"{len(missing)} backbone weights missing from checkpoint")
            model.eval().to(self.device)
            self.model = model
            self.model_name = "osnet_x0_25 (torchreid, msmt17)"
            # Use OSNet's native embedding size; no random projection layer.
            with torch.no_grad():
                out = model(torch.zeros(1, 3, self.input_h, self.input_w, device=self.device))
                if isinstance(out, (tuple, list)):
                    out = out[0]
            self.dim = int(out.shape[1])
            logger.info("ReID: loaded OSNet x0_25 from %s on %s (%dd)", weights, self.device, self.dim)
        except Exception as e:
            logger.warning("ReID: OSNet load failed (%s); using colour histogram", e)
            self.model = None
            self.model_name = "histogram"

    def _warmup(self):
        if self.model is None:
            return
        try:
            dummy = np.random.randint(0, 255, (self.input_h, self.input_w, 3), dtype=np.uint8)
            for _ in range(3):
                self.extract_embedding(dummy, BoundingBox(x1=0, y1=0, x2=self.input_w, y2=self.input_h), _measure=False)
        except Exception as e:
            logger.warning("ReID warmup failed: %s", e)
        self._capture_graphs()

    @torch.no_grad()
    def _capture_graphs(self) -> None:
        """
        Record OSNet as CUDA graphs. Its ~200 small kernels are launch-bound (~40 ms
        per call on a laptop GPU whatever the batch size); replaying a graph is one
        launch (~10 ms). Eval-mode rows are independent, so padding does not change
        any embedding. Any failure keeps the eager forward.
        """
        if self.model is None or self.device.type != "cuda":
            return
        graphs = {}
        try:
            for size in REID_GRAPH_BUCKETS:
                static_in = torch.zeros(size, 3, self.input_h, self.input_w, device=self.device)
                side = torch.cuda.Stream(device=self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self.model(static_in)
                torch.cuda.current_stream(self.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                # thread_local: YOLO may be running on the GPU from another thread.
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    out = self.model(static_in)
                    static_out = out[0] if isinstance(out, (tuple, list)) else out
                graphs[size] = (static_in, graph, static_out)
        except Exception as e:
            logger.warning("ReID: CUDA graph capture failed (%s); using eager forward", e)
            return
        self._graphs = graphs
        logger.info("ReID: CUDA graphs captured for batch sizes %s", list(graphs))

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        n = int(batch.shape[0])
        size = next((s for s in REID_GRAPH_BUCKETS if s >= n), None) if self._graphs else None
        if size is None:
            feat = self.model(batch)
            return feat[0] if isinstance(feat, (tuple, list)) else feat
        static_in, graph, static_out = self._graphs[size]
        with self._graph_lock:
            static_in[:n].copy_(batch)
            graph.replay()
            return static_out[:n].clone()

    def _to_batch(self, crops: list[np.ndarray]) -> torch.Tensor:
        """
        Resized BGR crops -> normalised RGB batch on the model device. Same maths as
        ToTensor + Normalize, done once on the whole batch (on the GPU when there is one)
        instead of per crop on the CPU.
        """
        resized = np.stack([
            cv2.resize(crop, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR) for crop in crops
        ])
        if self._mean is None:
            self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
            self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        x = torch.from_numpy(resized).to(self.device).permute(0, 3, 1, 2).flip(1)  # NHWC BGR -> NCHW RGB
        return (x.float().div_(255.0) - self._mean) / self._std

    def extract_embedding(self, frame: np.ndarray, bbox: BoundingBox, _measure: bool = True) -> np.ndarray:
        return self.extract_embeddings(frame, [bbox])[0]

    @torch.no_grad()
    def extract_embeddings(self, frame: np.ndarray, bboxes: list[BoundingBox]) -> list[np.ndarray]:
        """
        One embedding per bbox (a zero vector for an empty crop). OSNet runs all crops
        in a single forward pass: its cost is mostly per call, not per crop.
        """
        h, w = frame.shape[:2]
        embs = [np.zeros(self.dim, dtype=np.float32) for _ in bboxes]
        crops: list[tuple[int, np.ndarray]] = []
        for idx, bbox in enumerate(bboxes):
            x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
            x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
            if x2 > x1 and y2 > y1:
                crops.append((idx, frame[y1:y2, x1:x2]))
        if not crops:
            return embs
        if self.model is not None:
            with torch.cuda.stream(self._stream) if self._stream is not None else _no_stream():
                for start in range(0, len(crops), REID_MAX_BATCH):
                    chunk = crops[start:start + REID_MAX_BATCH]
                    feat = self._forward(self._to_batch([crop for _, crop in chunk]))
                    feat = torch.nn.functional.normalize(feat, p=2, dim=1).cpu().numpy().astype(np.float32)
                    for (idx, _), row in zip(chunk, feat):
                        embs[idx] = row
            return embs
        for idx, crop in crops:
            hist = []
            for c in range(3):
                ch = cv2.calcHist([crop], [c], None, [32], [0, 256])
                ch = cv2.normalize(ch, ch).flatten()
                hist.append(ch)
            hist = np.concatenate(hist)
            if len(hist) < self.dim:
                hist = np.pad(hist, (0, self.dim - len(hist)))
            else:
                hist = hist[:self.dim]
            norm = np.linalg.norm(hist) + 1e-6
            embs[idx] = (hist / norm).astype(np.float32)
        return embs

    def latency_ms(self, frame: np.ndarray, bbox: BoundingBox, runs: int = 10) -> float:
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = self.extract_embedding(frame, bbox)
            times.append((time.perf_counter() - t0) * 1000)
        return sum(times) / len(times)

    def get_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "device": str(self.device),
            "dim": self.dim,
            "input_size": (self.input_h, self.input_w),
        }
