"""
Phase 8 Tests - Violation & Event API
24 required + integration + session + security
"""
import sys
import json
import time
import shutil
import tempfile
import pathlib
import uuid
import numpy as np
import cv2

from fastapi.testclient import TestClient
from app.main import app
from app.services.violation_service import violation_service
from app.services.rule_engine import MalpracticeEvent, EventStatus, Severity
from app.services.evidence_manager import EvidenceManager
from app.ai.video.rolling_buffer import RollingOriginalBuffer
from app.ai.video.frame import Frame

client = TestClient(app)

def make_event(event_id=None, student_id=1, rule_id="SUSPICIOUS_MOVEMENT", event_type="SUSPICIOUS_MOVEMENT", status=EventStatus.ENDED, severity=Severity.MEDIUM, start=100.0, end=101.0, confidence=0.9, session="sess1"):
    if event_id is None:
        event_id = str(uuid.uuid4())
    return MalpracticeEvent(
        event_id=event_id,
        rule_id=rule_id,
        student_id=student_id,
        event_type=event_type,
        severity=severity,
        timestamp=float(end),
        frame_number=int(end*25),
        confidence=float(confidence),
        status=status,
        evidence={"reason": f"reason {event_id}", "supporting_features": {"movement": 60}},
        start_frame=int(start*25),
        end_frame=int(end*25),
        duration=float(end-start),
    ), event_id

def make_frame(fid, ts, w=320, h=240):
    img = np.full((h,w,3), fid%255, dtype=np.uint8)
    return Frame(image=img, frame_id=fid, timestamp=float(ts), fps=25.0, source_id="cam0")

# Setup temp evidence base for all tests
TMP_BASE = pathlib.Path(tempfile.gettempdir()) / "phase8_test_evidence"
if TMP_BASE.exists():
    shutil.rmtree(TMP_BASE, ignore_errors=True)
TMP_BASE.mkdir(parents=True, exist_ok=True)
# Patch global service to use TMP_BASE
orig_base = violation_service.base_dir
violation_service.base_dir = TMP_BASE
violation_service.clear()

passed=0
failed=0
def run(fn):
    global passed, failed
    try:
        fn()
        print(f"PASS {fn.__name__}")
        passed+=1
    except AssertionError as e:
        print(f"FAIL {fn.__name__}: {e}")
        import traceback; traceback.print_exc()
        failed+=1
    except Exception as e:
        print(f"ERROR {fn.__name__}: {e}")
        import traceback; traceback.print_exc()
        failed+=1

# 1. Event registration
def test_1_registration():
    violation_service.clear()
    ev,_ = make_event(event_id="reg1", student_id=1)
    ok = violation_service.register_event(ev, session_id="sess1")
    assert ok is True
    assert violation_service.get_event("reg1") is not None

# 2. Duplicate registration
def test_2_duplicate():
    violation_service.clear()
    ev,_ = make_event(event_id="dup1")
    assert violation_service.register_event(ev, session_id="s1") is True
    assert violation_service.register_event(ev, session_id="s1") is False
    # Count should be 1
    assert violation_service.count_events() == 1

# 3. Get event by ID
def test_3_get_by_id():
    violation_service.clear()
    ev,_ = make_event(event_id="get1", student_id=5, rule_id="UNAUTHORIZED_PERSON")
    violation_service.register_event(ev, session_id="sess1")
    r = client.get("/api/v1/violations/get1")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["event_id"] == "get1"
    assert j["student_id"] == 5
    assert j["rule_id"] == "UNAUTHORIZED_PERSON"

# 4. Unknown event 404
def test_4_unknown_404():
    violation_service.clear()
    r = client.get("/api/v1/violations/unknown123")
    assert r.status_code == 404

# 5. List events
def test_5_list():
    violation_service.clear()
    for i in range(3):
        ev,_ = make_event(event_id=f"list{i}", student_id=i)
        violation_service.register_event(ev, session_id="sess1")
    r = client.get("/api/v1/violations?limit=10&offset=0")
    assert r.status_code == 200
    j = r.json()
    assert j["total"] == 3
    assert len(j["violations"]) == 3

# 6. Pagination
def test_6_pagination():
    violation_service.clear()
    for i in range(5):
        ev,_ = make_event(event_id=f"pag{i}", start=100+i, end=101+i)
        violation_service.register_event(ev, session_id="s1")
    r = client.get("/api/v1/violations?limit=2&offset=0")
    assert r.status_code == 200
    j = r.json()
    assert len(j["violations"]) == 2
    assert j["total"] == 5
    r2 = client.get("/api/v1/violations?limit=2&offset=2")
    assert len(r2.json()["violations"]) == 2
    # Ensure different pages
    assert r.json()["violations"][0]["event_id"] != r2.json()["violations"][0]["event_id"]
    r3 = client.get("/api/v1/violations?limit=2&offset=4")
    assert len(r3.json()["violations"]) == 1

# 7. Filter by student
def test_7_filter_student():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="s1", student_id=1)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="s2", student_id=2)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="s3", student_id=1)[0], session_id="s1")
    r = client.get("/api/v1/violations?student_id=1&limit=10")
    assert r.status_code == 200
    j = r.json()
    assert j["total"] == 2
    for v in j["violations"]:
        assert v["student_id"] == 1

# 8. Filter by rule
def test_8_filter_rule():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="r1", rule_id="SUSPICIOUS_MOVEMENT")[0], session_id="s1")
    violation_service.register_event(make_event(event_id="r2", rule_id="UNAUTHORIZED_PERSON")[0], session_id="s1")
    r = client.get("/api/v1/violations?rule_id=SUSPICIOUS_MOVEMENT&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["rule_id"] == "SUSPICIOUS_MOVEMENT"

# 9. Filter by event_type
def test_9_filter_event_type():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="et1", event_type="SUSPICIOUS_MOVEMENT")[0], session_id="s1")
    violation_service.register_event(make_event(event_id="et2", event_type="UNAUTHORIZED_PERSON")[0], session_id="s1")
    r = client.get("/api/v1/violations?event_type=UNAUTHORIZED_PERSON&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["event_type"] == "UNAUTHORIZED_PERSON"

# 10. Filter by status
def test_10_filter_status():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="st1", status=EventStatus.ENDED)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="st2", status=EventStatus.CONFIRMED)[0], session_id="s1")
    r = client.get("/api/v1/violations?status=ended&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["status"] == "ended"
    r2 = client.get("/api/v1/violations?status=confirmed&limit=10")
    assert r2.json()["total"] == 1

# 11. Filter by severity
def test_11_filter_severity():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="sev1", severity=Severity.HIGH)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="sev2", severity=Severity.MEDIUM)[0], session_id="s1")
    r = client.get("/api/v1/violations?severity=high&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["severity"] == "high"

# 12. Time filtering
def test_12_time_filter():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="t1", start=100, end=101)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="t2", start=200, end=201)[0], session_id="s1")
    violation_service.register_event(make_event(event_id="t3", start=300, end=301)[0], session_id="s1")
    # Filter start_time 150 => should get t2,t3 (events overlapping after 150)
    r = client.get("/api/v1/violations?start_time=150&limit=10")
    assert r.json()["total"] == 2
    # Filter end_time 150 => t1 only
    r = client.get("/api/v1/violations?end_time=150&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["event_id"] == "t1"
    # Range 150-250 => t2 only
    r = client.get("/api/v1/violations?start_time=150&end_time=250&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["event_id"] == "t2"

# 13. Evidence available
def test_13_evidence_available():
    violation_service.clear()
    # Create evidence via EvidenceManager with tmp base
    buf = RollingOriginalBuffer(retention_seconds=5.0)
    for i in range(50):
        buf.add(make_frame(i, 100+i*0.04))
    ev,_ = make_event(event_id="ev_avail", start=101, end=102)
    violation_service.register_event(ev, session_id="sess_avail")
    mgr = EvidenceManager(buf, base_output_dir=TMP_BASE, wait_timeout_seconds=0.5)
    meta = mgr.create_evidence(ev, session_id="sess_avail", wait_for_post=False)
    # original_evidence_path is relative to the evidence root, never absolute
    rel = meta["original_evidence_path"]
    assert rel == "sess_avail/ev_avail/original_evidence.mp4"
    assert (TMP_BASE / rel).exists()
    r = client.get("/api/v1/violations/ev_avail/evidence")
    assert r.status_code == 200
    j = r.json()
    assert j["available"] is True
    assert j["video_exists"] is True
    assert j["metadata_exists"] is True
    assert j["video_url"] is not None

# 14. Evidence unavailable
def test_14_evidence_unavailable():
    violation_service.clear()
    ev,_ = make_event(event_id="ev_no", start=100, end=101)
    violation_service.register_event(ev, session_id="sess_no")
    r = client.get("/api/v1/violations/ev_no/evidence")
    assert r.status_code == 200
    j = r.json()
    assert j["available"] is False
    assert j["video_exists"] is False

# 15. Metadata retrieval
def test_15_metadata():
    violation_service.clear()
    buf = RollingOriginalBuffer(retention_seconds=5.0)
    for i in range(50):
        buf.add(make_frame(i, 100+i*0.04))
    ev,_ = make_event(event_id="meta1", start=101, end=102)
    violation_service.register_event(ev, session_id="sess_meta")
    mgr = EvidenceManager(buf, base_output_dir=TMP_BASE, wait_timeout_seconds=0.5)
    meta = mgr.create_evidence(ev, session_id="sess_meta", wait_for_post=False)
    r = client.get("/api/v1/violations/meta1/metadata")
    assert r.status_code == 200
    j = r.json()
    assert j["event_id"] == "meta1"
    assert "evidence_start" in j
    # Unknown event metadata 404
    # Already test evidence unavailable case
    violation_service.clear()
    # Register event without evidence
    ev2,_ = make_event(event_id="meta_no", start=100, end=101)
    violation_service.register_event(ev2, session_id="s1")
    r = client.get("/api/v1/violations/meta_no/metadata")
    assert r.status_code == 404

# 16. Evidence video endpoint
def test_16_video():
    violation_service.clear()
    buf = RollingOriginalBuffer(retention_seconds=5.0)
    for i in range(50):
        buf.add(make_frame(i, 100+i*0.04))
    ev,_ = make_event(event_id="vid1", start=101, end=102)
    violation_service.register_event(ev, session_id="sess_vid")
    mgr = EvidenceManager(buf, base_output_dir=TMP_BASE, wait_timeout_seconds=0.5)
    mgr.create_evidence(ev, session_id="sess_vid", wait_for_post=False)
    r = client.get("/api/v1/violations/vid1/evidence/video")
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"
    assert len(r.content) > 1000

# 17. Missing evidence video 404
def test_17_missing_video_404():
    violation_service.clear()
    ev,_ = make_event(event_id="vid_no", start=100, end=101)
    violation_service.register_event(ev, session_id="s1")
    r = client.get("/api/v1/violations/vid_no/evidence/video")
    assert r.status_code == 404

# 18. Path traversal rejected
def test_18_traversal():
    violation_service.clear()
    # Try to register event with traversal should fail
    try:
        ev,_ = make_event(event_id="../../etc/passwd")
        violation_service.register_event(ev, session_id="s1")
        assert False, "should have rejected"
    except ValueError:
        pass
    # API should reject traversal in URL
    r = client.get("/api/v1/violations/..%2F..%2Fetc%2Fpasswd")
    assert r.status_code in (400,404)
    r = client.get("/api/v1/violations/..%2F..%2Fetc%2Fpasswd/evidence")
    assert r.status_code in (400,404)
    r = client.get("/api/v1/violations/..%2F..%2Fetc%2Fpasswd/evidence/video")
    assert r.status_code in (400,404)
    # Session traversal
    r = client.get("/api/v1/sessions/..%2F..%2Fetc/violations")
    assert r.status_code in (400,404)

# 19. Unknown event cannot access arbitrary files
def test_19_unknown_no_arbitrary():
    violation_service.clear()
    # No events registered
    r = client.get("/api/v1/violations/nonexistent/evidence/video")
    assert r.status_code == 404
    # Try to inject path via event_id that looks like path
    r = client.get("/api/v1/violations/unknown%2F..%2F..%2Fclips%2Fevidence/evidence/video")
    assert r.status_code in (400,404)

# 20. Summary endpoint
def test_20_summary():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="sum1", student_id=1, rule_id="SUSPICIOUS_MOVEMENT", severity=Severity.HIGH)[0], session_id="sess1")
    violation_service.register_event(make_event(event_id="sum2", student_id=1, rule_id="SUSPICIOUS_MOVEMENT", severity=Severity.MEDIUM)[0], session_id="sess1")
    violation_service.register_event(make_event(event_id="sum3", student_id=2, rule_id="UNAUTHORIZED_PERSON", severity=Severity.HIGH)[0], session_id="sess2")
    r = client.get("/api/v1/violations/summary")
    assert r.status_code == 200
    j = r.json()
    assert j["total_violations"] == 3
    assert j["violations_by_rule"]["SUSPICIOUS_MOVEMENT"] == 2
    assert j["violations_by_student"]["1"] == 2
    assert j["violations_by_severity"]["high"] == 2
    assert j["violations_by_session"]["sess1"] == 2

# 21. Multiple students
def test_21_multiple_students():
    violation_service.clear()
    for sid in [12,18,12]:
        eid = f"stu{sid}_{uuid.uuid4().hex[:4]}"
        violation_service.register_event(make_event(event_id=eid, student_id=sid)[0], session_id="s1")
    r = client.get("/api/v1/violations?limit=10")
    assert r.json()["total"] == 3
    r = client.get("/api/v1/violations?student_id=12&limit=10")
    assert r.json()["total"] == 2

# 22. Multiple events
def test_22_multiple_events():
    violation_service.clear()
    for i in range(4):
        violation_service.register_event(make_event(event_id=f"me{i}", start=100+i*10, end=101+i*10)[0], session_id="s1")
    r = client.get("/api/v1/violations?limit=10")
    assert r.json()["total"] == 4
    # Each has separate evidence path
    for i in range(4):
        r = client.get(f"/api/v1/violations/me{i}")
        assert r.status_code == 200

# 23. JSON serialization
def test_23_serialization():
    violation_service.clear()
    ev,_ = make_event(event_id="ser1", severity=Severity.CRITICAL, status=EventStatus.CONFIRMED, start=100, end=102)
    violation_service.register_event(ev, session_id="s1")
    r = client.get("/api/v1/violations/ser1")
    assert r.status_code == 200
    j = r.json()
    assert j["severity"] == "critical"
    assert j["status"] == "confirmed"
    # Ensure JSON dumps works
    json.dumps(j)
    # List should also serialize
    r = client.get("/api/v1/violations?limit=10")
    json.dumps(r.json())

# 24. API response schema validation
def test_24_schema():
    violation_service.clear()
    ev,_ = make_event(event_id="sch1", student_id=99, rule_id="SUSPICIOUS_MOVEMENT")
    violation_service.register_event(ev, session_id="sess_schema")
    r = client.get("/api/v1/violations/sch1")
    j = r.json()
    # Check required fields
    for field in ["event_id","student_id","rule_id","event_type","status","severity","start_time","end_time","confidence","session_id"]:
        assert field in j, f"missing {field}"
    # Evidence URLs should be present (null if not available)
    assert "evidence_available" in j
    assert "evidence_video_url" in j
    # List response schema
    r = client.get("/api/v1/violations?limit=1&offset=0")
    lj = r.json()
    assert "total" in lj and "limit" in lj and "offset" in lj and "violations" in lj
    # Summary schema
    r = client.get("/api/v1/violations/summary")
    sj = r.json()
    for f in ["total_violations","violations_by_rule","violations_by_severity","violations_by_student","violations_by_status"]:
        assert f in sj

# Integration test
def test_integration_full():
    violation_service.clear()
    tmp = TMP_BASE
    buf = RollingOriginalBuffer(retention_seconds=5.0)
    for i in range(80):
        buf.add(make_frame(i, 100+i*0.04))
    ev,_ = make_event(event_id="integ1", student_id=7, start=101, end=102.5)
    # Register
    violation_service.register_event(ev, session_id="integ_sess")
    mgr = EvidenceManager(buf, base_output_dir=tmp, wait_timeout_seconds=0.5)
    meta = mgr.create_evidence(ev, session_id="integ_sess", wait_for_post=False)
    # API flow
    r = client.get("/api/v1/violations/integ1")
    assert r.status_code == 200
    assert r.json()["event_id"] == "integ1"
    r = client.get("/api/v1/violations/integ1/evidence")
    assert r.status_code == 200
    assert r.json()["available"] is True
    r = client.get("/api/v1/violations/integ1/metadata")
    assert r.status_code == 200
    assert r.json()["event_id"] == "integ1"
    r = client.get("/api/v1/violations/integ1/evidence/video")
    assert r.status_code == 200
    assert r.headers["content-type"] == "video/mp4"
    # Session endpoint
    r = client.get("/api/v1/sessions/integ_sess/violations?limit=10")
    assert r.status_code == 200
    assert r.json()["total"] == 1
    # Verify metadata contains phase7 fields
    meta_json = client.get("/api/v1/violations/integ1/metadata").json()
    for f in ["evidence_start","evidence_end","requested_pre_duration","actual_pre_duration","fps","width","height"]:
        assert f in meta_json

# Session support via query and path
def test_session_query():
    violation_service.clear()
    violation_service.register_event(make_event(event_id="sessq1", start=100, end=101)[0], session_id="sessA")
    violation_service.register_event(make_event(event_id="sessq2", start=100, end=101)[0], session_id="sessB")
    r = client.get("/api/v1/violations?session_id=sessA&limit=10")
    assert r.json()["total"] == 1
    assert r.json()["violations"][0]["session_id"] == "sessA"
    r = client.get("/api/v1/sessions/sessB/violations?limit=10")
    assert r.json()["total"] == 1

if __name__ == "__main__":
    tests = [v for k,v in globals().items() if k.startswith("test_")]
    for t in tests:
        run(t)
    print(f"\n{passed}/{len(tests)} PASS, {failed} FAIL")
    # Restore original base
    violation_service.base_dir = orig_base
    violation_service.clear()
    if failed:
        import sys; sys.exit(1)
