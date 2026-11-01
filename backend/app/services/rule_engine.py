"""
Rule Engine - deterministic timer-based GREEN/YELLOW/RED rules.

Rules (rule_id): HANDS_OFF_DESK, PEEPING, ITEM_EXCHANGE.

Event lifecycle (one MalpracticeEvent per incident):
  * rule reaches YELLOW -> event created, status ``candidate``, severity MEDIUM
  * same incident reaches RED -> the SAME event object is upgraded in place to
    status ``active`` with the rule severity
  * condition stops -> event ended (status ``ended``, event_end/duration set)

``evaluate()`` returns only events created, upgraded or ended during that call.
All times are media/frame timestamps supplied by the caller; the engine never
reads a wall/monotonic clock while a frame timestamp is available.
"""
import json
import math
import statistics
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from app.config.settings import resolve_project_path, settings


class EventStatus(str, Enum):
    CANDIDATE = "candidate"
    # Not emitted any more; kept so legacy persisted rows still deserialize.
    CONFIRMED = "confirmed"
    ACTIVE = "active"
    ENDED = "ended"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(slots=True)
class MalpracticeEvent:
    event_id: str
    rule_id: str
    student_id: int
    event_type: str
    severity: Severity
    timestamp: float
    frame_number: int
    confidence: float
    status: EventStatus
    bounding_box: Any = None
    evidence: dict = field(default_factory=dict)
    start_frame: int = 0
    end_frame: int = 0
    duration: float = 0.0
    student_b_id: Optional[int] = None
    # Actual behavior interval, independent of alert confirmation time.
    event_start: Optional[float] = None
    event_end: Optional[float] = None


class RuleLevel(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class AlertType(str, Enum):
    HANDS_OFF_DESK = "HANDS_OFF_DESK"
    PEEPING = "PEEPING"
    ITEM_EXCHANGE = "ITEM_EXCHANGE"


RULE_IDS: Tuple[str, ...] = tuple(a.value for a in AlertType)

# Severity once an incident reaches RED. YELLOW (candidate) is always MEDIUM.
RED_SEVERITY: Dict[str, Severity] = {
    AlertType.HANDS_OFF_DESK.value: Severity.MEDIUM,
    AlertType.PEEPING.value: Severity.HIGH,
    AlertType.ITEM_EXCHANGE.value: Severity.HIGH,
}

HISTORY_MAXLEN = 1000
COMPLETED_MAXLEN = 500


@dataclass(slots=True)
class RuleResult:
    active: bool = False
    duration: float = 0.0
    level: RuleLevel = RuleLevel.GREEN
    confidence: float = 0.0

    def reset(self) -> None:
        self.active = False
        self.duration = 0.0
        self.level = RuleLevel.GREEN
        self.confidence = 0.0


@dataclass(slots=True)
class StudentRuleTimers:
    hands_off_start: float | None = None
    hands_off_start_frame: int | None = None
    hands_off_last_seen: float | None = None
    # "desk" (calibrated polygon) or "bbox" (person-bbox wrist status).
    hands_mode: str | None = None
    peeping_start: float | None = None
    peeping_start_frame: int | None = None
    peeping_last_seen: float | None = None
    peeping_direction: str | None = None
    # Per-student normal head yaw (degrees); survives reset() on purpose.
    yaw_baseline: float | None = None
    yaw_warmup_start: float | None = None
    yaw_warmup_samples: list = field(default_factory=list)
    # Smoothed head yaw of the nearest students (where heads normally point at this seat).
    yaw_reference: float | None = None
    exchange_start: float | None = None
    exchange_start_frame: int | None = None
    last_timestamp: float | None = None
    last_frame: int | None = None

    def reset(self) -> None:
        self.hands_off_start = None
        self.hands_off_start_frame = None
        self.hands_off_last_seen = None
        self.hands_mode = None
        self.peeping_start = None
        self.peeping_start_frame = None
        self.peeping_last_seen = None
        self.peeping_direction = None
        self.exchange_start = None
        self.exchange_start_frame = None


@dataclass(slots=True)
class StudentRuleResults:
    hands_off_desk: RuleResult = field(default_factory=RuleResult)
    peeping: RuleResult = field(default_factory=RuleResult)
    item_exchange: RuleResult = field(default_factory=RuleResult)


@dataclass(slots=True)
class RuleState:
    """Lightweight per-rule view for HUD/debug consumers."""
    state: str = "NORMAL"  # NORMAL | CANDIDATE | ACTIVE
    candidate_start: Optional[float] = None
    active_event_id: Optional[str] = None


StudentData = dict[str, Any]
Wrist = Optional[Tuple[float, float, float]]


def _first_float(obj, names: Tuple[str, ...]) -> Optional[float]:
    for name in names:
        value = getattr(obj, name, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def get_event_interval(event) -> Tuple[float, float]:
    """Return (event_start, event_end) for a MalpracticeEvent-like object."""
    start = _first_float(event, ("event_start", "start_time", "start_timestamp"))
    end = _first_float(event, ("event_end", "end_time", "end_timestamp"))
    timestamp = _first_float(event, ("timestamp",))
    if start is None:
        duration = _first_float(event, ("duration",)) or 0.0
        start = (timestamp - duration) if timestamp is not None else (end if end is not None else 0.0)
    if end is None:
        end = timestamp if timestamp is not None else start
    if start > end:
        start, end = end, start
    return float(start), float(end)


def determine_level(duration: float, yellow_threshold: float, red_threshold: float) -> RuleLevel:
    if duration >= red_threshold:
        return RuleLevel.RED
    if duration >= yellow_threshold:
        return RuleLevel.YELLOW
    return RuleLevel.GREEN


def load_desk_map(path: str | Path) -> dict[int, list[tuple[int, int]]]:
    """Load a desk calibration file (list of {desk_id, points} or {id: points})."""
    p = resolve_project_path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    desk_map: dict[int, list[tuple[int, int]]] = {}
    if isinstance(data, list):
        for desk in data:
            did = desk.get("desk_id")
            pts = desk.get("points") or desk.get("polygon")
            if did is not None and pts:
                desk_map[int(did)] = [tuple(map(int, pt[:2])) for pt in pts]
    elif isinstance(data, dict):
        for k, v in data.items():
            try:
                desk_map[int(k)] = [tuple(map(int, pt[:2])) for pt in v]
            except (TypeError, ValueError):
                logger.warning(f"Skipping malformed desk entry {k!r} in {p}")
    return desk_map


def _default_desk_map() -> dict[int, list[tuple[int, int]]]:
    if not settings.DESK_CALIBRATION_FILE:
        return {}
    try:
        return load_desk_map(settings.DESK_CALIBRATION_FILE)
    except Exception as exc:
        logger.warning(f"Could not load desk calibration {settings.DESK_CALIBRATION_FILE!r}: {exc}")
        return {}


def _bbox_coords(bbox) -> Optional[Tuple[float, float, float, float]]:
    if bbox is None:
        return None
    try:
        if hasattr(bbox, "x1"):
            return float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2)
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = map(float, bbox)
            return x1, y1, x2, y2
    except (TypeError, ValueError):
        return None
    return None


def _wrist_tuple(value) -> Wrist:
    if value is None:
        return None
    try:
        if len(value) >= 3:
            return float(value[0]), float(value[1]), float(value[2])
        if len(value) == 2:
            # No confidence supplied: treat as fully confident.
            return float(value[0]), float(value[1]), 1.0
    except (TypeError, ValueError):
        return None
    return None


def _bbox_width(bbox) -> Optional[float]:
    """Width of a BoundingBox-like object or (x1, y1, x2, y2); None if unknown."""
    if bbox is None:
        return None
    try:
        if hasattr(bbox, "x1"):
            width = float(bbox.x2) - float(bbox.x1)
        else:
            width = float(bbox[2]) - float(bbox[0])
    except (TypeError, ValueError, IndexError):
        return None
    return width if width > 0 else None


class _FrameStudents(list):
    """Student list for one evaluate() call, carrying the frame's wrist arrays for ITEM_EXCHANGE."""
    exchange: Optional["_ExchangeIndex"] = None


@dataclass
class _YawIndex:
    """Box centres and head yaw of a frame's students, for the neighbour yaw reference."""
    centres: np.ndarray       # (N, 2)
    yaw: np.ndarray           # (N,) NaN when unknown
    owner_id: np.ndarray      # (N,)


@dataclass
class _ExchangeIndex:
    """Every valid wrist of a frame's students, for vectorised _wrists_meet checks."""
    points: np.ndarray        # (M, 2) wrist x, y
    owner_id: np.ndarray      # (M,) student_id of each wrist
    owner_width: np.ndarray   # (M,) owner's box width, NaN if unknown


class ConfirmationGapTracker:
    """
    Remembers when each track stopped being CONFIRMED (lost, occluded, tentative).
    RuleEngine only sees confirmed tracks, so without this a timer started before
    an occlusion would resume afterwards and count the whole gap as rule time
    (e.g. hands-off jumping straight to RED with a backdated start).
    """

    def __init__(self, reset_after_seconds: float) -> None:
        self.reset_after = float(reset_after_seconds)
        self._last_confirmed: dict[int, Tuple[float, int]] = {}
        self._unconfirmed_since: dict[int, float] = {}

    def confirmed(self, track_id: int, timestamp: float, frame_id: int) -> Optional[Tuple[float, int]]:
        """
        Mark the track confirmed this frame. Returns (timestamp, frame_id) of its
        last confirmed frame when it was away longer than reset_after, i.e. the
        caller should reset its rules (ending incidents there); otherwise None.
        """
        since = self._unconfirmed_since.pop(track_id, None)
        last = self._last_confirmed.get(track_id)
        self._last_confirmed[track_id] = (float(timestamp), int(frame_id))
        if since is not None and last is not None and float(timestamp) - since > self.reset_after:
            return last
        return None

    def unconfirmed(self, track_id: int, timestamp: float) -> None:
        self._unconfirmed_since.setdefault(track_id, float(timestamp))

    def forget(self, track_id: int) -> None:
        self._last_confirmed.pop(track_id, None)
        self._unconfirmed_since.pop(track_id, None)


class RuleEngine:
    """
    Per-student timers + GREEN/YELLOW/RED levels with MalpracticeEvent emission.

    Desk calibration is optional: pass ``desk_map`` or set
    ``settings.DESK_CALIBRATION_FILE``. Without a desk polygon for a student the
    HANDS_OFF rule uses the bbox-based wrist status from fusion.
    """

    def __init__(self, desk_map: dict[int, list[tuple[int, int]]] | None = None, config: dict | None = None):
        # Backward compat: RuleEngine({...config...}) positional.
        if desk_map is not None and config is None and isinstance(desk_map, dict):
            cfg_keys = {
                "head_turn_duration_seconds", "wrist_outside_duration_seconds",
                "hands_off_yellow", "hands_off_red", "peeping_yellow", "peeping_red",
                "exchange_yellow", "exchange_red", "movement_threshold", "candidate_duration",
            }
            if any(isinstance(k, str) and k in cfg_keys for k in desk_map):
                config = desk_map  # type: ignore[assignment]
                desk_map = None
        if desk_map is None:
            desk_map = _default_desk_map()
        self._desk_map: dict[int, list[tuple[int, int]]] = {int(k): list(v) for k, v in (desk_map or {}).items()}
        self._runtime_frame_width: int | None = None
        self._runtime_frame_height: int | None = None
        self._student_desk_ids: dict[int, int | None] = {}
        self._students_cache: tuple | None = None

        # Settings are read once here, never in the per-frame path.
        cfg = dict(config or {})
        s = settings
        self._yellow_hands = float(s.HANDS_OFF_YELLOW)
        self._red_hands = float(s.HANDS_OFF_RED)
        self._yellow_peep = float(s.PEEPING_YELLOW)
        self._red_peep = float(s.PEEPING_RED)
        self._yellow_ex = float(s.ITEM_EXCHANGE_YELLOW)
        self._red_ex = float(s.ITEM_EXCHANGE_RED)
        self._desk_yellow = float(s.WRIST_OUTSIDE_WARNING_SECONDS)
        self._desk_red = float(s.WRIST_OUTSIDE_CONFIRM_SECONDS)
        self._yaw_threshold = float(s.HEAD_YAW_THRESHOLD)
        self._relative_yaw = bool(s.PEEPING_RELATIVE_YAW)
        self._yaw_deviation = float(s.PEEPING_YAW_DEVIATION)
        self._baseline_warmup = float(s.PEEPING_BASELINE_WARMUP_SECONDS)
        self._baseline_max_offset = float(s.PEEPING_BASELINE_MAX_OFFSET)
        self._yaw_neighbours = int(s.PEEPING_NEIGHBOURS)
        self._unknown_grace = float(s.HEAD_TURN_UNKNOWN_GRACE_SECONDS)
        self._hands_unknown_grace = float(s.HANDS_OFF_UNKNOWN_GRACE_SECONDS)
        self._wrist_conf = float(s.WRIST_CONFIDENCE_THRESHOLD)
        self._exchange_wrist_distance = float(s.ITEM_EXCHANGE_WRIST_DISTANCE)
        self._calib_w = float(s.DESK_CALIBRATION_WIDTH or 640)
        self._calib_h = float(s.DESK_CALIBRATION_HEIGHT or 480)

        # Config dict keys override settings. Legacy keys alias the YELLOW values.
        if "wrist_outside_duration_seconds" in cfg:
            self._yellow_hands = float(cfg["wrist_outside_duration_seconds"])
        if "head_turn_duration_seconds" in cfg:
            self._yellow_peep = float(cfg["head_turn_duration_seconds"])
        self._yellow_hands = float(cfg.get("hands_off_yellow", self._yellow_hands))
        self._red_hands = float(cfg.get("hands_off_red", self._red_hands))
        self._yellow_peep = float(cfg.get("peeping_yellow", self._yellow_peep))
        self._red_peep = float(cfg.get("peeping_red", self._red_peep))
        self._yellow_ex = float(cfg.get("exchange_yellow", cfg.get("item_exchange_yellow", self._yellow_ex)))
        self._red_ex = float(cfg.get("exchange_red", cfg.get("item_exchange_red", self._red_ex)))
        self._desk_yellow = float(cfg.get("desk_wrist_warning", self._desk_yellow))
        self._desk_red = float(cfg.get("desk_wrist_confirm", self._desk_red))
        # RED can never precede YELLOW.
        self._red_hands = max(self._red_hands, self._yellow_hands)
        self._red_peep = max(self._red_peep, self._yellow_peep)
        self._red_ex = max(self._red_ex, self._yellow_ex)
        self._desk_red = max(self._desk_red, self._desk_yellow)

        self.config = {**cfg, **self._thresholds(), "desk_map": self._desk_map}

        self._timers: dict[int, StudentRuleTimers] = {}
        self._results: dict[int, StudentRuleResults] = {}
        self._previous_levels: dict[int, dict[str, RuleLevel]] = {}
        self.rule_states: Dict[int, Dict[str, RuleState]] = {}
        # Open incidents (candidate or active) keyed by (student_id, rule_id).
        self._open_events: Dict[Tuple[int, str], MalpracticeEvent] = {}
        # Events currently at RED (status active), keyed by event_id.
        self.active_events: Dict[str, MalpracticeEvent] = {}
        self.completed_events: Deque[MalpracticeEvent] = deque(maxlen=COMPLETED_MAXLEN)
        # Every created/upgraded/ended transition (bounded).
        self._history: Deque[MalpracticeEvent] = deque(maxlen=HISTORY_MAXLEN)

    # -------------------------------------------------------------
    def _thresholds(self) -> dict:
        return {
            "hands_off_yellow": self._yellow_hands,
            "hands_off_red": self._red_hands,
            "peeping_yellow": self._yellow_peep,
            "peeping_red": self._red_peep,
            "exchange_yellow": self._yellow_ex,
            "exchange_red": self._red_ex,
            "desk_wrist_warning": self._desk_yellow,
            "desk_wrist_confirm": self._desk_red,
        }

    def _ensure_student(self, student_id: int) -> None:
        if student_id not in self._timers:
            self._timers[student_id] = StudentRuleTimers()
        if student_id not in self._results:
            self._results[student_id] = StudentRuleResults()
        if student_id not in self._previous_levels:
            self._previous_levels[student_id] = {rid: RuleLevel.GREEN for rid in RULE_IDS}
        if student_id not in self.rule_states:
            self.rule_states[student_id] = {rid: RuleState() for rid in RULE_IDS}

    def _get_rule_state(self, student_id: int, rule_id: str) -> RuleState:
        self._ensure_student(student_id)
        return self.rule_states[student_id].setdefault(rule_id, RuleState())

    def _sync_rule_states(self, student_id: int) -> None:
        timers = self._timers[student_id]
        starts = {
            "HANDS_OFF_DESK": timers.hands_off_start,
            "PEEPING": timers.peeping_start,
            "ITEM_EXCHANGE": timers.exchange_start,
        }
        for rule_id, start in starts.items():
            rs = self._get_rule_state(student_id, rule_id)
            ev = self._open_events.get((student_id, rule_id))
            rs.candidate_start = start
            rs.active_event_id = ev.event_id if ev is not None else None
            if ev is not None and ev.status == EventStatus.ACTIVE:
                rs.state = "ACTIVE"
            elif start is not None:
                rs.state = "CANDIDATE"
            else:
                rs.state = "NORMAL"

    # -------------------------------------------------------------
    # Core update (per student dict)
    # -------------------------------------------------------------
    def update(
        self,
        student: StudentData,
        students: list[StudentData],
        timestamp: float,
        frame_id: int | None = None,
    ) -> Tuple[StudentRuleResults, List[MalpracticeEvent]]:
        """Advance timers for one student; return (results, changed_events)."""
        student_id = int(student["student_id"])
        now = float(timestamp)
        self._ensure_student(student_id)
        timers = self._timers[student_id]
        results = self._results[student_id]
        previous_starts = (timers.hands_off_start, timers.peeping_start, timers.exchange_start)

        self._evaluate_hands_off_desk(student, timers, results, now)
        self._evaluate_peeping(student, timers, results, now)
        self._evaluate_item_exchange(student, students, timers, results, now)

        if frame_id is not None:
            fid = int(frame_id)
            if timers.hands_off_start is None:
                timers.hands_off_start_frame = None
            elif previous_starts[0] is None or timers.hands_off_start_frame is None:
                timers.hands_off_start_frame = fid
            if timers.peeping_start is None:
                timers.peeping_start_frame = None
            elif previous_starts[1] is None or timers.peeping_start_frame is None:
                timers.peeping_start_frame = fid
            if timers.exchange_start is None:
                timers.exchange_start_frame = None
            elif previous_starts[2] is None or timers.exchange_start_frame is None:
                timers.exchange_start_frame = fid
        timers.last_timestamp = now
        timers.last_frame = int(frame_id) if frame_id is not None else timers.last_frame

        changed = self._emit_events_for_student(student_id, results, now=now, frame_id=frame_id)
        self._sync_rule_states(student_id)
        return results, changed

    # -------------------------------------------------------------
    # Desk geometry
    # -------------------------------------------------------------
    def _scaled_desk_polygon(self, desk_id: int | None):
        if desk_id is None:
            return None
        poly = self._desk_map.get(int(desk_id))
        if poly is None:
            return None
        rw = float(self._runtime_frame_width or self._calib_w)
        rh = float(self._runtime_frame_height or self._calib_h)
        sx = rw / self._calib_w if self._calib_w > 0 else 1.0
        sy = rh / self._calib_h if self._calib_h > 0 else 1.0
        return [(float(x) * sx, float(y) * sy) for x, y in poly]

    def _assign_desk_from_bbox(self, bbox) -> int | None:
        if not self._desk_map:
            return None
        coords = _bbox_coords(bbox)
        if coords is None:
            return None
        x1, y1, x2, y2 = coords
        p = ((x1 + x2) / 2.0, y2)
        for did in self._desk_map:
            if self._point_in_polygon(p, self._scaled_desk_polygon(did)):
                return int(did)
        return None

    def get_student_desk_id(self, student_id: int) -> int | None:
        return self._student_desk_ids.get(int(student_id))

    def get_student_desk_status(self, student_id: int) -> str:
        student_id = int(student_id)
        if self._student_desk_ids.get(student_id) is None:
            return "UNKNOWN"
        result = self._results.get(student_id)
        if result is None:
            return "UNKNOWN"
        return result.hands_off_desk.level.value

    # -------------------------------------------------------------
    # StudentBehaviorState -> dict
    # -------------------------------------------------------------
    def _student_dict(self, behavior_state, with_desk: bool = True) -> StudentData:
        if isinstance(behavior_state, dict):
            data = dict(behavior_state)
            data["left_wrist"] = _wrist_tuple(data.get("left_wrist"))
            data["right_wrist"] = _wrist_tuple(data.get("right_wrist"))
            if "desk_id" not in data and with_desk:
                data["desk_id"] = self._assign_desk_from_bbox(data.get("bbox") or data.get("track_bbox"))
            return data
        student_id = int(getattr(behavior_state, "student_id", 0))
        bbox = getattr(behavior_state, "track_bbox", None)

        head_direction = getattr(behavior_state, "head_direction", None)
        yaw = None
        hp = getattr(behavior_state, "head_pose", None)
        if hp is not None and getattr(hp, "available", False):
            pose_direction = getattr(hp, "direction", None)
            if head_direction not in ("LEFT", "RIGHT", "CENTER") and pose_direction in ("LEFT", "RIGHT", "CENTER"):
                head_direction = pose_direction
            raw_yaw = getattr(hp, "yaw", None)
            yaw = float(raw_yaw) if raw_yaw is not None else None

        left_wrist = right_wrist = None
        bp = getattr(behavior_state, "body_pose", None)
        if bp is not None and getattr(bp, "available", False):
            left_wrist = _wrist_tuple(getattr(bp, "left_wrist", None))
            right_wrist = _wrist_tuple(getattr(bp, "right_wrist", None))

        desk_id = None
        if with_desk:
            desk_id = self._assign_desk_from_bbox(bbox)
            if desk_id is None:
                desk_id = getattr(behavior_state, "desk_id", None)
        return {
            "student_id": student_id,
            "bbox": bbox,
            "left_wrist": left_wrist,
            "right_wrist": right_wrist,
            "left_wrist_status": getattr(behavior_state, "left_wrist_status", "UNKNOWN") or "UNKNOWN",
            "right_wrist_status": getattr(behavior_state, "right_wrist_status", "UNKNOWN") or "UNKNOWN",
            "head_direction": head_direction or "UNKNOWN",
            "yaw": yaw,
            "desk_id": desk_id,
        }

    def _frame_student_dicts(self, students: list, frame_id, timestamp) -> list[StudentData]:
        """
        ``students`` converted with _student_dict. The live loop passes the same list
        for every student of a frame, so it is converted once per frame, not once per
        student (50 students -> 2500 conversions). The dicts are only read.
        """
        key = (id(students), len(students), frame_id, float(timestamp),
               self._runtime_frame_width, self._runtime_frame_height)
        cached = self._students_cache
        if cached is not None and cached[0] == key and cached[1] is students:
            return cached[2]
        converted = []
        for other in students:
            try:
                converted.append(self._student_dict(other))
            except Exception as exc:
                logger.debug(f"Skipping malformed student state: {exc}")
        self._students_cache = (key, students, converted, self._exchange_index(converted), self._yaw_index(converted))
        return converted

    @staticmethod
    def _yaw_index(students: list[StudentData]) -> _YawIndex:
        centres, yaws, owners = [], [], []
        for other in students:
            box = _bbox_coords(other.get("bbox"))
            if box is None:
                continue
            yaw = other.get("yaw")
            centres.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            yaws.append(float(yaw) if yaw is not None else np.nan)
            owners.append(int(other.get("student_id", -1)))
        return _YawIndex(
            centres=np.asarray(centres, dtype=np.float64).reshape(-1, 2),
            yaw=np.asarray(yaws, dtype=np.float64),
            owner_id=np.asarray(owners, dtype=np.int64),
        )

    def _neighbour_yaw(self, student: StudentData, index: _YawIndex) -> float | None:
        """Median head yaw of the nearest students with a known yaw (None if fewer than 3)."""
        box = _bbox_coords(student.get("bbox"))
        if box is None or not len(index.yaw):
            return None
        ok = (index.owner_id != int(student.get("student_id", -1))) & ~np.isnan(index.yaw)
        if ok.sum() < 3:
            return None
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        dist = np.hypot(index.centres[ok, 0] - cx, index.centres[ok, 1] - cy)
        nearest = np.argsort(dist)[: self._yaw_neighbours]
        return float(np.median(index.yaw[ok][nearest]))

    def _valid_wrists(self, student: StudentData) -> list:
        return [w for w in (student.get("left_wrist"), student.get("right_wrist")) if w and w[2] >= self._wrist_conf]

    def _exchange_index(self, students: list[StudentData]) -> _ExchangeIndex:
        points, owners, widths = [], [], []
        for other in students:
            width = _bbox_width(other.get("bbox"))
            for w in self._valid_wrists(other):
                points.append((w[0], w[1]))
                owners.append(int(other.get("student_id", -1)))
                widths.append(width if width else np.nan)
        return _ExchangeIndex(
            points=np.asarray(points, dtype=np.float64).reshape(-1, 2),
            owner_id=np.asarray(owners, dtype=np.int64),
            owner_width=np.asarray(widths, dtype=np.float64),
        )

    def _any_wrists_meet(self, student: StudentData, index: _ExchangeIndex) -> bool:
        """Same test as any(_wrists_meet(student, other)) over the indexed students, in one pass."""
        mine = self._valid_wrists(student)
        if not mine or not len(index.points):
            return False
        keep = index.owner_id != int(student.get("student_id"))
        my_width = _bbox_width(student.get("bbox"))
        other_width = index.owner_width
        if my_width:
            mean_width = np.where(np.isnan(other_width), my_width, (my_width + other_width) / 2)
        else:
            mean_width = other_width  # NaN (no width on either side) never meets
        limit = self._exchange_wrist_distance * mean_width
        for a in mine:
            dist = np.hypot(a[0] - index.points[:, 0], a[1] - index.points[:, 1])
            if np.any(keep & (dist <= limit)):
                return True
        return False

    def evaluate(
        self,
        behavior_state,  # StudentBehaviorState or student dict
        timestamp: float | None = None,
        frame_id: int | None = None,
        students: list | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> List[MalpracticeEvent]:
        """
        Evaluate one student. Returns only the events created, upgraded
        (candidate -> active) or ended during this call.
        """
        if timestamp is None:
            timestamp = getattr(behavior_state, "timestamp", None)
            if timestamp is None and isinstance(behavior_state, dict):
                timestamp = behavior_state.get("timestamp")
        if timestamp is None:
            raise ValueError("evaluate() needs a frame timestamp")
        if frame_id is None:
            frame_id = getattr(behavior_state, "frame_id", None)
            if frame_id is None and isinstance(behavior_state, dict):
                frame_id = behavior_state.get("frame_id")
        if frame_width is not None:
            self._runtime_frame_width = int(frame_width)
        if frame_height is not None:
            self._runtime_frame_height = int(frame_height)

        student = self._student_dict(behavior_state)
        student_id = int(student["student_id"])
        self._student_desk_ids[student_id] = student.get("desk_id")

        students_list: list[StudentData] = _FrameStudents([student])
        if students is not None and (self._desk_map or self._exchange_wrist_distance > 0):
            # Other students only matter for ITEM_EXCHANGE.
            students_list += [d for d in self._frame_student_dicts(students, frame_id, timestamp)
                              if int(d.get("student_id", -1)) != student_id]
            students_list.exchange = self._students_cache[3]
            if self._relative_yaw:
                student["neighbour_yaw"] = self._neighbour_yaw(student, self._students_cache[4])

        _, changed = self.update(student, students_list, timestamp=float(timestamp), frame_id=frame_id)
        return changed

    # -------------------------------------------------------------
    # Event lifecycle
    # -------------------------------------------------------------
    def _timer_start(self, student_id: int, rule_id: str) -> Tuple[Optional[float], Optional[int]]:
        t = self._timers[student_id]
        if rule_id == "HANDS_OFF_DESK":
            return t.hands_off_start, t.hands_off_start_frame
        if rule_id == "PEEPING":
            return t.peeping_start, t.peeping_start_frame
        return t.exchange_start, t.exchange_start_frame

    def _event_evidence(self, ev: MalpracticeEvent, rule: RuleResult, level: str, direction: Optional[str], note: str) -> None:
        evidence = ev.evidence if isinstance(ev.evidence, dict) else {}
        evidence["reason"] = note
        evidence["level"] = level
        if ev.rule_id == "PEEPING":
            evidence["direction"] = direction
        supporting = evidence.get("supporting_features")
        if not isinstance(supporting, dict):
            supporting = {}
        supporting.update({"duration": round(float(rule.duration), 3), "level": level, "confidence": float(rule.confidence)})
        if ev.rule_id == "PEEPING":
            supporting["direction"] = direction
        evidence["supporting_features"] = supporting
        ev.evidence = evidence

    def _emit_events_for_student(
        self,
        student_id: int,
        results: StudentRuleResults,
        now: float,
        frame_id: int | None = None,
    ) -> List[MalpracticeEvent]:
        changed: List[MalpracticeEvent] = []
        fid = int(frame_id) if frame_id is not None else None
        direction = self._timers[student_id].peeping_direction
        checks = (
            ("HANDS_OFF_DESK", results.hands_off_desk),
            ("PEEPING", results.peeping),
            ("ITEM_EXCHANGE", results.item_exchange),
        )
        for rule_id, rule in checks:
            self._previous_levels[student_id][rule_id] = rule.level
            key = (student_id, rule_id)
            ev = self._open_events.get(key)
            rule_dir = direction if rule_id == "PEEPING" else None

            if rule.level == RuleLevel.GREEN:
                if ev is not None:
                    changed.append(self._end_event(ev, now, fid))
                continue

            if ev is None:
                start, start_frame = self._timer_start(student_id, rule_id)
                is_red = rule.level == RuleLevel.RED
                ev = MalpracticeEvent(
                    event_id=str(uuid.uuid4()),
                    rule_id=rule_id,
                    student_id=student_id,
                    event_type=rule_id,
                    severity=RED_SEVERITY[rule_id] if is_red else Severity.MEDIUM,
                    timestamp=now,
                    frame_number=fid if fid is not None else 0,
                    confidence=float(rule.confidence),
                    status=EventStatus.ACTIVE if is_red else EventStatus.CANDIDATE,
                    start_frame=start_frame if start_frame is not None else (fid if fid is not None else 0),
                    end_frame=fid if fid is not None else 0,
                    duration=float(rule.duration),
                    event_start=float(start) if start is not None else now - float(rule.duration),
                    event_end=now,
                )
                self._event_evidence(ev, rule, rule.level.value, rule_dir, f"{rule_id} {rule.level.value} for {rule.duration:.1f}s")
                self._open_events[key] = ev
                if is_red:
                    self.active_events[ev.event_id] = ev
                self._history.append(ev)
                changed.append(ev)
                continue

            # Ongoing incident: refresh running fields in place.
            ev.duration = float(rule.duration)
            ev.event_end = now
            ev.confidence = max(float(ev.confidence), float(rule.confidence))
            if fid is not None:
                ev.end_frame = fid
            if rule.level == RuleLevel.RED and ev.status == EventStatus.CANDIDATE:
                ev.status = EventStatus.ACTIVE
                ev.severity = RED_SEVERITY[rule_id]
                ev.timestamp = now
                if fid is not None:
                    ev.frame_number = fid
                self._event_evidence(ev, rule, RuleLevel.RED.value, rule_dir, f"{rule_id} RED for {rule.duration:.1f}s")
                self.active_events[ev.event_id] = ev
                self._history.append(ev)
                changed.append(ev)
            elif rule_id == "PEEPING" and rule_dir is not None and isinstance(ev.evidence, dict):
                ev.evidence["direction"] = rule_dir
        return changed

    def _end_event(self, ev: MalpracticeEvent, end_time: float, end_frame: int | None) -> MalpracticeEvent:
        self._open_events.pop((ev.student_id, ev.rule_id), None)
        self.active_events.pop(ev.event_id, None)
        start = float(ev.event_start) if ev.event_start is not None else float(ev.timestamp) - max(0.0, float(ev.duration or 0.0))
        final_end = max(float(end_time), start)
        level = "RED" if ev.status == EventStatus.ACTIVE else "YELLOW"
        ev.event_start = start
        ev.event_end = final_end
        ev.status = EventStatus.ENDED
        ev.timestamp = final_end
        ev.duration = max(0.0, final_end - start)
        if end_frame is not None:
            ev.end_frame = int(end_frame)
            ev.frame_number = int(end_frame)
        evidence = ev.evidence if isinstance(ev.evidence, dict) else {}
        evidence["reason"] = f"{ev.rule_id} ended after {ev.duration:.1f}s (max level {level})"
        evidence["level"] = level
        supporting = evidence.get("supporting_features")
        if isinstance(supporting, dict):
            supporting["duration"] = round(ev.duration, 3)
            supporting["level"] = level
        ev.evidence = evidence
        self.completed_events.append(ev)
        self._history.append(ev)
        return ev

    def _end_student_events(self, student_id: int, end_time: float | None, end_frame: int | None) -> List[MalpracticeEvent]:
        ended = []
        for (sid, _rule), ev in list(self._open_events.items()):
            if sid != student_id:
                continue
            t = end_time if end_time is not None else (ev.event_end if ev.event_end is not None else ev.timestamp)
            f = end_frame if end_frame is not None else ev.end_frame
            ended.append(self._end_event(ev, float(t), f))
        return ended

    def finalize_active_events(
        self,
        end_time: float | None = None,
        end_frame: int | None = None,
    ) -> List[MalpracticeEvent]:
        """End every open (candidate or active) event, e.g. when a session stops."""
        ended = []
        for student_id in {sid for sid, _ in self._open_events}:
            ended.extend(self._end_student_events(student_id, end_time, end_frame))
        return ended

    # -------------------------------------------------------------
    # Rule evaluations
    # -------------------------------------------------------------
    @staticmethod
    def _apply_level(result: RuleResult, elapsed: float, yellow: float, red: float) -> None:
        elapsed = max(0.0, float(elapsed))
        result.duration = elapsed
        result.level = determine_level(elapsed, yellow, red)
        result.active = result.level != RuleLevel.GREEN
        result.confidence = 1.0 if result.level == RuleLevel.RED else min(1.0, elapsed / max(red, 1e-6))

    def _wrist_inside(self, wrist: Wrist, polygon) -> Optional[bool]:
        """True/False inside the polygon; None when the wrist is unknown/low confidence."""
        if wrist is None:
            return None
        x, y, conf = wrist
        if conf < self._wrist_conf:
            return None
        return self._point_in_polygon((x, y), polygon)

    def _evaluate_hands_off_desk(self, student: StudentData, timers: StudentRuleTimers, results: StudentRuleResults, now: float) -> None:
        polygon = self._scaled_desk_polygon(student.get("desk_id")) if self._desk_map else None
        if polygon is not None:
            mode = "desk"
            inside = (
                self._wrist_inside(student.get("left_wrist"), polygon),
                self._wrist_inside(student.get("right_wrist"), polygon),
            )
            # True = a wrist is off the desk, False = seen on the desk, None = unknown.
            if any(v is False for v in inside):
                outside = True
            elif any(v is True for v in inside):
                outside = False
            else:
                outside = None
            yellow, red = self._desk_yellow, self._desk_red
        else:
            # No desk for this student: wrist status (reach region) from fusion.
            mode = "bbox"
            statuses = (student.get("left_wrist_status"), student.get("right_wrist_status"))
            if "OUTSIDE" in statuses:
                outside = True
            elif "INSIDE" in statuses:
                outside = False
            else:
                outside = None
            yellow, red = self._yellow_hands, self._red_hands

        if timers.hands_mode != mode:
            # Thresholds differ per mode; never carry a timer across modes.
            timers.hands_mode = mode
            timers.hands_off_start = None
            timers.hands_off_start_frame = None
            results.hands_off_desk.reset()

        if outside is None:
            # Wrist dropout: keep a running incident alive for a short grace gap.
            if (
                timers.hands_off_start is None
                or timers.hands_off_last_seen is None
                or now - timers.hands_off_last_seen > self._hands_unknown_grace
            ):
                outside = False
        if outside is False:
            results.hands_off_desk.reset()
            timers.hands_off_start = None
            timers.hands_off_last_seen = None
            return
        if outside:
            if timers.hands_off_start is None:
                timers.hands_off_start = now
            timers.hands_off_last_seen = now
        self._apply_level(results.hands_off_desk, now - timers.hands_off_start, yellow, red)

    def _relative_peeping_direction(self, yaw: float | None, timers: StudentRuleTimers, now: float,
                                    neighbour_yaw: float | None = None) -> str | None:
        """LEFT/RIGHT when the head is turned PEEPING_YAW_DEVIATION away from this
        student's own baseline yaw, CENTER otherwise, None while unknown/warming up.
        A baseline more than PEEPING_BASELINE_MAX_OFFSET away from the nearest students'
        yaw is replaced by theirs, so a student who is already turned when first seen
        cannot learn it as normal."""
        if neighbour_yaw is not None:
            ref = timers.yaw_reference
            timers.yaw_reference = neighbour_yaw if ref is None else ref + 0.1 * (neighbour_yaw - ref)
        if yaw is None:
            return None
        yaw = float(yaw)
        if timers.yaw_baseline is None:
            if timers.yaw_warmup_start is None:
                timers.yaw_warmup_start = now
            timers.yaw_warmup_samples.append(yaw)
            if now - timers.yaw_warmup_start < self._baseline_warmup or len(timers.yaw_warmup_samples) < 3:
                return "CENTER"
            timers.yaw_baseline = float(statistics.median(timers.yaw_warmup_samples))
            timers.yaw_warmup_samples.clear()
        ref = timers.yaw_reference
        if (ref is not None and abs(timers.yaw_baseline - ref) > self._baseline_max_offset
                and abs(timers.yaw_baseline) > abs(ref)):
            # Turned further from the camera axis than everyone around: the student was
            # looking sideways while the baseline was learned. (A bowed head reads closer
            # to 0 than upright neighbours and keeps its own baseline.)
            timers.yaw_baseline = ref
        deviation = yaw - timers.yaw_baseline
        if abs(deviation) > self._yaw_deviation:
            # Negative yaw = LEFT (matches head_pose conventions).
            return "LEFT" if deviation < 0 else "RIGHT"
        # Slowly follow posture drift while the student is sitting normally.
        timers.yaw_baseline += 0.02 * deviation
        return "CENTER"

    def _evaluate_peeping(self, student: StudentData, timers: StudentRuleTimers, results: StudentRuleResults, now: float) -> None:
        if self._relative_yaw:
            yaw = student.get("yaw")
            if yaw is None and isinstance(student.get("head_pose"), dict):
                yaw = student["head_pose"].get("yaw")
            direction = self._relative_peeping_direction(yaw, timers, now, student.get("neighbour_yaw"))
        else:
            direction = student.get("head_direction")
        if not self._relative_yaw and direction not in ("LEFT", "RIGHT", "CENTER"):
            direction = None
            yaw = student.get("yaw")
            if yaw is None and isinstance(student.get("head_pose"), dict):
                yaw = student["head_pose"].get("yaw")
                hp_dir = student["head_pose"].get("direction")
                if hp_dir in ("LEFT", "RIGHT", "CENTER"):
                    direction = hp_dir
            if direction is None and yaw is not None and abs(float(yaw)) > self._yaw_threshold:
                # Negative yaw = LEFT (matches head_pose conventions).
                direction = "LEFT" if float(yaw) < 0 else "RIGHT"

        if direction == "CENTER":
            results.peeping.reset()
            timers.peeping_start = None
            timers.peeping_last_seen = None
            timers.peeping_direction = None
            return
        if direction in ("LEFT", "RIGHT"):
            if timers.peeping_start is None:
                timers.peeping_start = now
            timers.peeping_last_seen = now
            timers.peeping_direction = direction
        else:
            # Unknown pose: keep a running incident alive for a short grace gap.
            if (
                timers.peeping_start is None
                or timers.peeping_last_seen is None
                or now - timers.peeping_last_seen > self._unknown_grace
            ):
                results.peeping.reset()
                timers.peeping_start = None
                timers.peeping_last_seen = None
                timers.peeping_direction = None
                return
        self._apply_level(results.peeping, now - timers.peeping_start, self._yellow_peep, self._red_peep)

    def _evaluate_item_exchange(self, student: StudentData, students: list[StudentData], timers: StudentRuleTimers, results: StudentRuleResults, now: float) -> None:
        current_desk = student.get("desk_id")
        exchange_detected = False
        if self._desk_map and current_desk is not None:
            for other in students:
                if other.get("student_id") == student.get("student_id"):
                    continue
                other_desk = other.get("desk_id")
                if other_desk is None or other_desk == current_desk:
                    continue
                polygon = self._scaled_desk_polygon(other_desk)
                if polygon is None:
                    continue
                if self._wrist_inside(student.get("left_wrist"), polygon) or self._wrist_inside(student.get("right_wrist"), polygon):
                    exchange_detected = True
                    break
        elif not self._desk_map and self._exchange_wrist_distance > 0:
            index = getattr(students, "exchange", None)
            if index is not None:
                exchange_detected = self._any_wrists_meet(student, index)
            else:
                exchange_detected = any(self._wrists_meet(student, other) for other in students)
        if not exchange_detected:
            results.item_exchange.reset()
            timers.exchange_start = None
            return
        if timers.exchange_start is None:
            timers.exchange_start = now
        self._apply_level(results.item_exchange, now - timers.exchange_start, self._yellow_ex, self._red_ex)

    def _wrists_meet(self, student: StudentData, other: StudentData) -> bool:
        """
        Uncalibrated ITEM_EXCHANGE: a wrist of `student` within
        ITEM_EXCHANGE_WRIST_DISTANCE x mean person-box width of a wrist of `other`.
        """
        if other.get("student_id") == student.get("student_id"):
            return False
        widths = [w for w in (_bbox_width(student.get("bbox")), _bbox_width(other.get("bbox"))) if w]
        if not widths:
            return False
        limit = self._exchange_wrist_distance * (sum(widths) / len(widths))
        mine = [w for w in (student.get("left_wrist"), student.get("right_wrist")) if w and w[2] >= self._wrist_conf]
        theirs = [w for w in (other.get("left_wrist"), other.get("right_wrist")) if w and w[2] >= self._wrist_conf]
        return any(math.hypot(a[0] - b[0], a[1] - b[1]) <= limit for a in mine for b in theirs)

    # -------------------------------------------------------------
    # Geometry helpers
    # -------------------------------------------------------------
    @staticmethod
    def _point_in_polygon(point, polygon) -> bool:
        if point is None or polygon is None or len(polygon) < 3:
            return False
        x, y = float(point[0]), float(point[1])
        inside = False
        n = len(polygon)
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-9) + xi:
                inside = not inside
            j = i
        return inside

    # -------------------------------------------------------------
    # Student lifecycle + accessors
    # -------------------------------------------------------------
    def reset_student(self, student_id: int, end_time: float | None = None, end_frame: int | None = None) -> List[MalpracticeEvent]:
        """Reset timers/levels for a student; ends (and returns) its open events."""
        student_id = int(student_id)
        ended = self._end_student_events(student_id, end_time, end_frame)
        if student_id in self._timers:
            self._timers[student_id].reset()
        if student_id in self._results:
            self._results[student_id] = StudentRuleResults()
        if student_id in self._previous_levels:
            self._previous_levels[student_id] = {rid: RuleLevel.GREEN for rid in RULE_IDS}
        self.rule_states.pop(student_id, None)
        return ended

    def remove_student(self, student_id: int, end_time: float | None = None, end_frame: int | None = None) -> List[MalpracticeEvent]:
        """Forget a student entirely (track removed); ends and returns its open events."""
        student_id = int(student_id)
        ended = self._end_student_events(student_id, end_time, end_frame)
        self._timers.pop(student_id, None)
        self._results.pop(student_id, None)
        self._previous_levels.pop(student_id, None)
        self.rule_states.pop(student_id, None)
        self._student_desk_ids.pop(student_id, None)
        return ended

    def clear(self) -> None:
        self._timers.clear()
        self._results.clear()
        self._open_events.clear()
        self.active_events.clear()
        self.completed_events.clear()
        self._previous_levels.clear()
        self.rule_states.clear()
        self._student_desk_ids.clear()
        self._runtime_frame_width = None
        self._runtime_frame_height = None
        self._students_cache = None
        self._history.clear()

    def get_results(self) -> dict[int, StudentRuleResults]:
        return self._results

    def get_student_result(self, student_id: int) -> StudentRuleResults | None:
        return self._results.get(student_id)

    def student_count(self) -> int:
        return len(self._results)

    def get_active_events(self) -> List[MalpracticeEvent]:
        """Open incidents at RED (status active)."""
        return list(self.active_events.values())

    def get_open_events(self) -> List[MalpracticeEvent]:
        """All open incidents (candidate or active)."""
        return list(self._open_events.values())

    def get_completed_events(self) -> List[MalpracticeEvent]:
        return list(self.completed_events)

    def get_history(self) -> List[MalpracticeEvent]:
        return list(self._history)

    def is_rule_enabled(self, rule_id: str) -> bool:
        return rule_id in RULE_IDS

    def get_info(self) -> dict:
        t = self._thresholds()
        return {
            "rules": [
                f"HANDS_OFF_DESK ({t['hands_off_yellow']:g}/{t['hands_off_red']:g}s bbox, "
                f"{t['desk_wrist_warning']:g}/{t['desk_wrist_confirm']:g}s desk)",
                f"PEEPING ({t['peeping_yellow']:g}/{t['peeping_red']:g}s, yaw>{self._yaw_threshold:g})",
                f"ITEM_EXCHANGE ({t['exchange_yellow']:g}/{t['exchange_red']:g}s, desk map or wrist proximity)",
            ],
            "desk_map_size": len(self._desk_map),
            "config": self.config,
            "thresholds": t,
            "active_events": len(self.active_events),
            "open_events": len(self._open_events),
            "tracked_students": len(self._results),
        }
