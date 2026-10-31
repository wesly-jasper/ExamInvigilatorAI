"""
Object perception - REMOVED (stub kept for import compatibility only).

The PHONE / prohibited-object rule has been removed product-wide. This analyzer
never had a model and always reports ``available=False``. It is kept only
because external code (tests/test_behavior_foundation.py) still imports
``ObjectsAnalyzer``; do not build features on it.
"""
import numpy as np

from app.ai.behavior.schemas import ObjectsObservation
from app.ai.tracker.roi import ROI


class ObjectsAnalyzer:
    """Stub: always returns an unavailable ObjectsObservation."""

    def __init__(self):
        self.model_name = "removed"
        self.model = None

    def analyze(
        self,
        image: np.ndarray,
        roi: ROI,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> ObjectsObservation:
        return ObjectsObservation(frame_id=frame_id, timestamp=timestamp, available=False)

    def get_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "available": False,
            "reason": "Object/phone detection removed from the product; stub kept for import compatibility",
        }
