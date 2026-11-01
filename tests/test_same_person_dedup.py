"""One student must get one detection: the pose model's nested full/upper-body boxes are merged."""
import numpy as np

from app.ai.detector.models import BoundingBox, Detection
from app.ai.detector.yolo import suppress_same_person


def _det(box, conf, head_xy):
    kpts = np.zeros((17, 3), dtype=np.float32)
    for k in range(7):  # nose, eyes, ears, shoulders around the head point
        kpts[k] = (head_xy[0] + 5 * k, head_xy[1] + 3 * k, 0.9)
    return Detection(bbox=BoundingBox(*box), confidence=conf, class_id=0, class_name="person",
                     frame_id=1, metadata={"keypoints": kpts})


def test_nested_boxes_of_one_student_are_merged():
    full = _det((270, 430, 462, 859), 0.6, (360, 470))
    upper = _det((271, 433, 442, 639), 0.8, (362, 471))
    upper.metadata["keypoints"][9] = (300, 600, 0.2)
    full.metadata["keypoints"][9] = (305, 610, 0.9)  # wrist only the full box sees well
    out = suppress_same_person([full, upper])
    assert out == [upper]
    assert out[0].metadata["keypoints"][9][2] == np.float32(0.9)


def test_overlapping_neighbours_are_kept():
    # Back-row student mostly hidden behind a front-row one: boxes nest, heads differ.
    front = _det((300, 400, 520, 900), 0.8, (410, 450))
    back = _det((330, 380, 480, 700), 0.6, (405, 395))
    back.metadata["keypoints"][:7, 1] -= 60
    assert suppress_same_person([front, back]) == [front, back]


def test_without_keypoints_nothing_is_dropped():
    a = _det((0, 0, 100, 200), 0.9, (50, 20)); b = _det((0, 0, 100, 150), 0.8, (50, 20))
    a.metadata = {}
    assert suppress_same_person([a, b]) == [a, b]
