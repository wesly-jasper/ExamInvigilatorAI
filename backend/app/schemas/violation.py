"""
Violation API schemas - Phase 8
Pydantic models for violation/event API.
"""
from typing import Optional, Any, Dict, List
from pydantic import BaseModel, ConfigDict, Field


class ViolationResponse(BaseModel):
    event_id: str
    student_id: Optional[int] = None
    rule_id: Optional[str] = None
    event_type: Optional[str] = None
    status: Optional[str] = None
    severity: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: Optional[float] = None
    confidence: Optional[float] = None
    reason: Optional[str] = None
    supporting_features: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None
    frame_start: Optional[int] = None
    frame_end: Optional[int] = None
    evidence_available: bool = False
    evidence_video_url: Optional[str] = None
    evidence_metadata_url: Optional[str] = None
    timestamp: Optional[float] = None

    model_config = ConfigDict(extra="ignore")


class ViolationListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    violations: List[ViolationResponse]


class EvidenceResponse(BaseModel):
    event_id: str
    session_id: Optional[str] = None
    available: bool
    video_exists: bool
    metadata_exists: bool
    video_url: Optional[str] = None
    metadata_url: Optional[str] = None
    # Path relative to the evidence root (never an absolute server path).
    video_path: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None  # optional embedded


class ViolationSummaryResponse(BaseModel):
    total_violations: int
    violations_by_rule: Dict[str, int] = Field(default_factory=dict)
    violations_by_severity: Dict[str, int] = Field(default_factory=dict)
    violations_by_student: Dict[str, int] = Field(default_factory=dict)
    violations_by_status: Dict[str, int] = Field(default_factory=dict)
    violations_by_session: Dict[str, int] = Field(default_factory=dict)
    # Incidents that only reached YELLOW (not counted as violations).
    total_warnings: int = 0


def _enum_str(value) -> Optional[str]:
    if value is None:
        return None
    return value.value if hasattr(value, "value") else str(value)


def malpractice_to_violation(event, session_id: Optional[str], evidence_info: Optional[dict] = None) -> ViolationResponse:
    """Convert MalpracticeEvent to ViolationResponse."""
    from app.services.rule_engine import get_event_interval

    start_time, end_time = get_event_interval(event)
    duration = getattr(event, "duration", None)
    if duration is not None:
        duration = float(duration)
    elif start_time is not None and end_time is not None:
        duration = end_time - start_time

    evidence = getattr(event, "evidence", None)
    reason = getattr(event, "reason", None)
    if reason is None and isinstance(evidence, dict):
        reason = evidence.get("reason")
    supporting = evidence if evidence is not None else getattr(event, "supporting_features", None)

    evidence_available = False
    video_url = None
    meta_url = None
    if evidence_info:
        evidence_available = bool(evidence_info.get("available", False))
        if evidence_info.get("video_exists"):
            video_url = f"/api/v1/violations/{event.event_id}/evidence/video"
        if evidence_info.get("metadata_exists"):
            meta_url = f"/api/v1/violations/{event.event_id}/metadata"

    timestamp = getattr(event, "timestamp", None)
    return ViolationResponse(
        event_id=str(getattr(event, "event_id")),
        student_id=getattr(event, "student_id", None),
        rule_id=getattr(event, "rule_id", None),
        event_type=getattr(event, "event_type", None),
        status=_enum_str(getattr(event, "status", None)),
        severity=_enum_str(getattr(event, "severity", None)),
        start_time=start_time,
        end_time=end_time,
        duration=duration,
        confidence=getattr(event, "confidence", None),
        reason=reason,
        supporting_features=supporting if isinstance(supporting, dict) else None,
        session_id=session_id,
        frame_start=getattr(event, "start_frame", None),
        frame_end=getattr(event, "end_frame", None),
        evidence_available=evidence_available,
        evidence_video_url=video_url,
        evidence_metadata_url=meta_url,
        timestamp=float(timestamp) if timestamp is not None else None,
    )
