"""
Violations API - Phase 8
Exposes MalpracticeEvent + evidence via REST.
"""
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from app.services.violation_service import violation_service
from app.schemas.violation import (
    ViolationResponse,
    ViolationListResponse,
    EvidenceResponse,
    ViolationSummaryResponse,
    malpractice_to_violation,
)
from app.core.logger import app_logger
from app.core.validation import is_within, require_safe_id

router = APIRouter(prefix="/violations", tags=["Violations"])


class ReviewRequest(BaseModel):
    action: Literal["CONFIRMED", "REJECTED"]
    reviewer: str = Field(default="unspecified", max_length=120)
    notes: str = Field(default="", max_length=2000)


@router.get("", response_model=ViolationListResponse, summary="List violations")
def list_violations(
    student_id: Optional[int] = Query(None, description="Filter by student_id"),
    rule_id: Optional[str] = Query(None, description="Filter by rule_id"),
    event_type: Optional[str] = Query(None, description="Filter by event_type"),
    status: Optional[str] = Query(None, description="Filter by status"),
    severity: Optional[str] = Query(None, description="Filter by severity"),
    session_id: Optional[str] = Query(None, description="Filter by session_id"),
    start_time: Optional[float] = Query(None, description="Filter events overlapping start_time"),
    end_time: Optional[float] = Query(None, description="Filter events overlapping end_time"),
    limit: int = Query(50, ge=0, le=1000, description="Pagination limit"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    include_warnings: bool = Query(False, description="Also list YELLOW-only warnings"),
):
    if session_id is not None:
        require_safe_id(session_id, "session_id")
    try:
        items = violation_service.list_events(
            student_id=student_id,
            rule_id=rule_id,
            event_type=event_type,
            status=status,
            severity=severity,
            session_id=session_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
            include_warnings=include_warnings,
        )
        total = violation_service.count_events(
            student_id=student_id,
            rule_id=rule_id,
            event_type=event_type,
            status=status,
            severity=severity,
            session_id=session_id,
            start_time=start_time,
            end_time=end_time,
            include_warnings=include_warnings,
        )
        violations = []
        for item in items:
            ev = item["event"]
            sid = item["session_id"]
            info = violation_service.get_evidence_info(str(ev.event_id), search_all_sessions=False)
            violations.append(malpractice_to_violation(ev, sid, info))
        return ViolationListResponse(total=total, limit=limit, offset=offset, violations=violations)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        app_logger.exception(e)
        raise HTTPException(status_code=500, detail="Internal Server Error")


@router.get("/summary", response_model=ViolationSummaryResponse, summary="Violation summary")
def violation_summary():
    try:
        s = violation_service.get_summary()
        return ViolationSummaryResponse(**s)
    except Exception as e:
        app_logger.exception(e)
        raise HTTPException(status_code=500, detail="Internal Server Error")


def _require_event(event_id: str) -> dict:
    require_safe_id(event_id, "event_id")
    item = violation_service.get_event(event_id)
    if not item:
        raise HTTPException(status_code=404, detail="Event not found")
    return item


@router.get("/{event_id}", response_model=ViolationResponse, summary="Get violation by ID")
def get_violation(event_id: str):
    item = _require_event(event_id)
    info = violation_service.get_evidence_info(event_id)
    return malpractice_to_violation(item["event"], item["session_id"], info)


@router.get("/{event_id}/review", summary="Get persisted review decision")
def get_violation_review(event_id: str):
    """The invigilator's decision, or review_status null when none has been made yet.

    No decision is the normal state of a new incident, so it is not reported as 404.
    """
    require_safe_id(event_id, "event_id")
    review = violation_service.get_review(event_id)
    if not review:
        return {"status": "none", "violation_id": event_id, "review_status": None, "review": None}
    return {"status": "saved", "violation_id": event_id, "review_status": review["action"], "review": review}


@router.post("/{event_id}/review", summary="Persist a review decision")
def submit_violation_review(event_id: str, body: ReviewRequest):
    require_safe_id(event_id, "event_id")
    review = violation_service.save_review(event_id, body.action, body.reviewer.strip() or "unspecified", body.notes)
    if not review:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "saved", "violation_id": event_id, "review_status": body.action, "review": review}


@router.get("/{event_id}/evidence", response_model=EvidenceResponse, summary="Get evidence info")
def get_evidence(event_id: str):
    _require_event(event_id)
    info = violation_service.get_evidence_info(event_id)
    if not info:
        raise HTTPException(status_code=404, detail="Evidence not found")
    relative_video = None
    if info["video_path"] is not None:
        try:
            relative_video = info["video_path"].relative_to(violation_service.base_dir.resolve()).as_posix()
        except ValueError:
            relative_video = None
    return EvidenceResponse(
        event_id=event_id,
        session_id=info["session_id"],
        available=info["available"],
        video_exists=info["video_exists"],
        metadata_exists=info["metadata_exists"],
        video_url=f"/api/v1/violations/{event_id}/evidence/video" if info["video_exists"] else None,
        metadata_url=f"/api/v1/violations/{event_id}/metadata" if info["metadata_exists"] else None,
        video_path=relative_video,
    )


@router.get("/{event_id}/metadata", summary="Get metadata.json")
def get_metadata(event_id: str):
    _require_event(event_id)
    metadata = violation_service.get_metadata(event_id)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Metadata not found")
    return JSONResponse(content=metadata)


@router.get("/{event_id}/evidence/video", summary="Stream evidence video")
def get_evidence_video(event_id: str):
    _require_event(event_id)
    info = violation_service.get_evidence_info(event_id)
    if not info or not info["video_exists"]:
        raise HTTPException(status_code=404, detail="Evidence video not found")
    video_path = info["video_path"]
    if video_path is not None:
        if not is_within(video_path, violation_service.base_dir) or not video_path.is_file():
            raise HTTPException(status_code=404, detail="Evidence video not found")
        return FileResponse(
            path=str(video_path),
            media_type="video/mp4",
            filename="original_evidence.mp4",
            content_disposition_type="inline",
            headers={"Cache-Control": "no-cache"},
        )
    # Legacy rows stored the video bytes in SQLite.
    legacy = violation_service.get_legacy_video(event_id)
    if legacy is None:
        raise HTTPException(status_code=404, detail="Evidence video not found")
    return Response(
        content=legacy,
        media_type="video/mp4",
        headers={"Content-Disposition": 'inline; filename="original_evidence.mp4"', "Cache-Control": "no-cache"},
    )
