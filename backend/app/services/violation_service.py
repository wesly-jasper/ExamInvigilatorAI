"""
Violation Service - thread-safe MalpracticeEvent repository backed by SQLite.

* Events are upserted so candidate -> active -> ended transitions update the
  persisted row (one row per incident).
* Evidence is stored as FILES; SQLite keeps only metadata + the mp4 path.
  Legacy rows that still hold a video BLOB remain readable.
* Evidence older than settings.EVIDENCE_RETENTION_DAYS is cleaned up.
"""
import json
import os
import shutil
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from app.config.settings import resolve_project_path, settings
from app.core.validation import is_safe_id
from app.services.rule_engine import EventStatus, MalpracticeEvent, Severity, get_event_interval

TESTING_ENV = "INVIGILATION_TESTING"
_EVIDENCE_INDEX_TTL = 10.0
_CLEANUP_MIN_INTERVAL = 600.0


def _enum_value(value) -> Optional[str]:
    if value is None:
        return None
    return value.value if hasattr(value, "value") else str(value)


def reached_red(event) -> bool:
    """
    True once an incident escalated to RED, i.e. it is a violation. Incidents that
    only ever reached YELLOW are warnings: stored (the live feed shows them) but not
    counted or listed as violations by default.
    """
    status = _enum_value(getattr(event, "status", None))
    if status in ("active", "confirmed"):
        return True
    if status == "ended":
        evidence = getattr(event, "evidence", None)
        level = evidence.get("level") if isinstance(evidence, dict) else None
        # Rows saved before levels were recorded count as violations.
        return level is None or level == "RED"
    return False


class ViolationService:
    """
    Event registry keyed by event_id. Evidence lives under
    ``<base_dir>/<session_id>/<event_id>/``.
    """

    def __init__(
        self,
        base_evidence_dir: str | Path | None = None,
        database_path: str | Path | None = None,
        close_stale_events: bool = True,
        media_dirs: Optional[List[str | Path]] = None,
    ):
        self._lock = threading.RLock()
        # event_id -> {"event": MalpracticeEvent, "session_id": str, "registered_at": float}
        self._events: Dict[str, dict] = {}
        self.base_dir = Path(base_evidence_dir) if base_evidence_dir is not None else resolve_project_path(settings.EVIDENCE_DIR)
        self.database_path = resolve_project_path(database_path if database_path is not None else settings.DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._evidence_index: Dict[str, Path] = {}
        self._evidence_index_time = 0.0
        self._last_cleanup = 0.0
        self._cleanup_lock = threading.Lock()
        # Directories of generated/uploaded videos that retention also prunes.
        # Tests never touch any unless they pass their own.
        if media_dirs is None:
            media_dirs = [] if os.environ.get(TESTING_ENV) == "1" else [
                resolve_project_path(settings.PROCESSED_VIDEO_DIR), resolve_project_path(settings.UPLOAD_DIR),
            ]
        self.media_dirs = [Path(p) for p in media_dirs]
        self._initialize_database()
        self._load_persisted_events(close_stale_events)

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------
    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS violations (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    event_json TEXT NOT NULL,
                    registered_at REAL NOT NULL
                )
            """)
            # created_at is epoch seconds (REAL). Older databases declared it
            # TEXT; queries CAST it so both layouts compare numerically.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS evidence (
                    event_id TEXT PRIMARY KEY REFERENCES violations(event_id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    video BLOB,
                    video_path TEXT,
                    created_at REAL NOT NULL
                )
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(evidence)")}
            if "video_path" not in columns:
                connection.execute("ALTER TABLE evidence ADD COLUMN video_path TEXT")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS violation_reviews (
                    event_id TEXT PRIMARY KEY REFERENCES violations(event_id) ON DELETE CASCADE,
                    reviewer TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('CONFIRMED', 'REJECTED')),
                    notes TEXT NOT NULL DEFAULT '',
                    reviewed_at REAL NOT NULL
                )
            """)

    @staticmethod
    def _event_json(event) -> str:
        values = {f.name: getattr(event, f.name) for f in fields(event)}
        for key, value in values.items():
            if hasattr(value, "value"):
                values[key] = value.value
        return json.dumps(values, default=str)

    def _load_persisted_events(self, close_stale: bool) -> None:
        with self._connect() as connection:
            rows = connection.execute("SELECT event_id, session_id, event_json, registered_at FROM violations").fetchall()
        stale: List[str] = []
        for row in rows:
            try:
                values = json.loads(row["event_json"])
                values["status"] = EventStatus(values["status"])
                values["severity"] = Severity(values["severity"])
                event = MalpracticeEvent(**values)
            except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                logger.warning(f"Skipping unreadable violation row {row['event_id']}: {exc}")
                continue
            if close_stale and event.status != EventStatus.ENDED:
                # The process that owned this incident is gone; never resurrect it as open.
                _, end = get_event_interval(event)
                start, _ = get_event_interval(event)
                event.status = EventStatus.ENDED
                event.event_start = start
                event.event_end = end
                event.duration = max(0.0, end - start)
                stale.append(row["event_id"])
            self._events[row["event_id"]] = {
                "event": event,
                "session_id": row["session_id"],
                "registered_at": float(row["registered_at"]),
            }
        if stale:
            with self._connect() as connection:
                connection.executemany(
                    "UPDATE violations SET event_json = ? WHERE event_id = ?",
                    [(self._event_json(self._events[eid]["event"]), eid) for eid in stale],
                )
            logger.info(f"Closed {len(stale)} stale open event(s) from a previous run")

    # ------------------------------------------------------------------
    # Reviews
    # ------------------------------------------------------------------
    def save_review(self, event_id: str, action: str, reviewer: str, notes: str) -> Optional[dict]:
        if not self.get_event(event_id):
            return None
        reviewed_at = time.time()
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO violation_reviews (event_id, reviewer, action, notes, reviewed_at)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(event_id) DO UPDATE SET
                   reviewer=excluded.reviewer, action=excluded.action, notes=excluded.notes,
                   reviewed_at=excluded.reviewed_at""",
                (event_id, reviewer, action, notes, reviewed_at),
            )
        return {"event_id": event_id, "reviewer": reviewer, "action": action, "notes": notes, "reviewed_at": reviewed_at}

    def get_review(self, event_id: str) -> Optional[dict]:
        if not is_safe_id(event_id):
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT event_id, reviewer, action, notes, reviewed_at FROM violation_reviews WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def upsert_event(self, event: MalpracticeEvent, session_id: str = "default_session") -> bool:
        """Insert or update an event's persisted state. Returns True if newly created."""
        if event is None or not getattr(event, "event_id", None):
            raise ValueError("event must have event_id")
        eid = str(event.event_id)
        if not is_safe_id(eid):
            raise ValueError("invalid event_id")
        session = str(session_id)
        if not is_safe_id(session):
            raise ValueError("invalid session_id")
        with self._lock:
            existing = self._events.get(eid)
            created = existing is None
            registered_at = existing["registered_at"] if existing else time.time()
            self._events[eid] = {"event": event, "session_id": session, "registered_at": registered_at}
            with self._connect() as connection:
                connection.execute(
                    """INSERT INTO violations (event_id, session_id, event_json, registered_at)
                       VALUES (?, ?, ?, ?) ON CONFLICT(event_id) DO UPDATE SET
                       session_id = excluded.session_id, event_json = excluded.event_json""",
                    (eid, session, self._event_json(event), registered_at),
                )
            return created

    # Backward-compatible name; now an upsert.
    register_event = upsert_event

    def get_event(self, event_id: str) -> Optional[dict]:
        """Return dict with event, session_id or None."""
        if not is_safe_id(event_id):
            return None
        with self._lock:
            return self._events.get(str(event_id))

    def get_event_obj(self, event_id: str) -> Optional[MalpracticeEvent]:
        d = self.get_event(event_id)
        return d["event"] if d else None

    def get_session_id(self, event_id: str) -> Optional[str]:
        d = self.get_event(event_id)
        return d["session_id"] if d else None

    def clear(self) -> None:
        """Delete all events/evidence rows. Test-only: requires INVIGILATION_TESTING=1."""
        if os.environ.get(TESTING_ENV) != "1":
            raise RuntimeError(f"ViolationService.clear() is only allowed with {TESTING_ENV}=1")
        with self._lock:
            self._events.clear()
            with self._connect() as connection:
                connection.execute("DELETE FROM evidence")
                connection.execute("DELETE FROM violation_reviews")
                connection.execute("DELETE FROM violations")

    @staticmethod
    def _matches(item: dict, filters: dict) -> bool:
        ev = item["event"]
        if filters.get("student_id") is not None and getattr(ev, "student_id", None) != filters["student_id"]:
            return False
        if filters.get("rule_id") is not None and getattr(ev, "rule_id", None) != filters["rule_id"]:
            return False
        if filters.get("event_type") is not None and getattr(ev, "event_type", None) != filters["event_type"]:
            return False
        if filters.get("status") is not None and _enum_value(getattr(ev, "status", None)) != filters["status"]:
            return False
        if filters.get("severity") is not None and _enum_value(getattr(ev, "severity", None)) != filters["severity"]:
            return False
        if filters.get("session_id") is not None and item["session_id"] != filters["session_id"]:
            return False
        if not filters.get("include_warnings") and not reached_red(ev):
            return False
        st, et = filters.get("start_time"), filters.get("end_time")
        if st is not None or et is not None:
            es, ee = get_event_interval(ev)
            if st is not None and ee < float(st):
                return False
            if et is not None and es > float(et):
                return False
        return True

    def _filtered(self, filters: dict) -> List[dict]:
        with self._lock:
            items = list(self._events.values())
        return [item for item in items if self._matches(item, filters)]

    def list_events(
        self,
        student_id: Optional[int] = None,
        rule_id: Optional[str] = None,
        event_type: Optional[str] = None,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        session_id: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        limit: int = 50,
        offset: int = 0,
        include_warnings: bool = False,
    ) -> List[dict]:
        """Filter (ANDed) and paginate, newest event_start first. YELLOW-only
        warnings are left out unless include_warnings."""
        if limit < 0 or limit > 1000:
            raise ValueError("limit must be 0..1000")
        if offset < 0:
            raise ValueError("offset must be >=0")
        filtered = self._filtered(dict(
            student_id=student_id, rule_id=rule_id, event_type=event_type, status=status,
            severity=severity, session_id=session_id, start_time=start_time, end_time=end_time,
            include_warnings=include_warnings,
        ))
        filtered.sort(key=lambda item: get_event_interval(item["event"])[0], reverse=True)
        return filtered[offset: offset + limit]

    def count_events(self, **filters) -> int:
        filters.pop("limit", None)
        filters.pop("offset", None)
        return len(self._filtered(filters))

    def get_summary(self) -> dict:
        """Counts of violations (incidents that reached RED) plus the warning total."""
        with self._lock:
            all_items = list(self._events.values())
        items = [item for item in all_items if reached_red(item["event"])]
        by_rule: Dict[str, int] = defaultdict(int)
        by_severity: Dict[str, int] = defaultdict(int)
        by_student: Dict[str, int] = defaultdict(int)
        by_status: Dict[str, int] = defaultdict(int)
        by_session: Dict[str, int] = defaultdict(int)
        for item in items:
            ev = item["event"]
            by_rule[getattr(ev, "rule_id", "unknown")] += 1
            by_severity[_enum_value(getattr(ev, "severity", None)) or "unknown"] += 1
            by_student[str(getattr(ev, "student_id", "unknown"))] += 1
            by_status[_enum_value(getattr(ev, "status", None)) or "unknown"] += 1
            by_session[item["session_id"]] += 1
        return {
            "total_violations": len(items),
            "violations_by_rule": dict(by_rule),
            "violations_by_severity": dict(by_severity),
            "violations_by_student": dict(by_student),
            "violations_by_status": dict(by_status),
            "violations_by_session": dict(by_session),
            "total_warnings": len(all_items) - len(items),
        }

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------
    def _relative_video_path(self, video_path: Path) -> str:
        path = Path(video_path).resolve()
        base = self.base_dir.resolve()
        return path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)

    def _absolute_video_path(self, stored: Optional[str]) -> Optional[Path]:
        if not stored:
            return None
        path = Path(stored)
        if not path.is_absolute():
            path = self.base_dir / path
        try:
            resolved = path.resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(self.base_dir.resolve()) or not resolved.is_file():
            return None
        return resolved

    def store_evidence(self, event_id: str, session_id: str, metadata: dict, video_path=None) -> bool:
        """Persist evidence metadata and the mp4 PATH (never the bytes)."""
        rel_path = None
        if video_path:
            path = Path(video_path)
            if path.is_file():
                rel_path = self._relative_video_path(path)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO evidence (event_id, session_id, metadata_json, video, video_path, created_at)
                    VALUES (?, ?, ?, NULL, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        metadata_json = excluded.metadata_json,
                        video_path = COALESCE(excluded.video_path, evidence.video_path),
                        created_at = excluded.created_at
                    """,
                    (event_id, session_id, json.dumps(metadata, default=str), rel_path, time.time()),
                )
        except sqlite3.IntegrityError as exc:
            # Evidence for an event that was never registered (FK enforced).
            logger.warning(f"Evidence for unregistered event {event_id} not stored in DB: {exc}")
            return False
        return True

    def get_stored_evidence(self, event_id: str) -> Optional[dict]:
        """Evidence row without loading any BLOB."""
        if not is_safe_id(event_id):
            return None
        with self._connect() as connection:
            row = connection.execute(
                """SELECT session_id, metadata_json, video_path, (video IS NOT NULL) AS has_blob
                   FROM evidence WHERE event_id = ?""",
                (event_id,),
            ).fetchone()
        if not row:
            return None
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, json.JSONDecodeError):
            metadata = None
        return {
            "session_id": row["session_id"],
            "metadata": metadata,
            "video_path": self._absolute_video_path(row["video_path"]),
            "has_legacy_video": bool(row["has_blob"]),
        }

    def get_legacy_video(self, event_id: str) -> Optional[bytes]:
        """Video bytes from a legacy BLOB row (pre file-only storage)."""
        if not is_safe_id(event_id):
            return None
        with self._connect() as connection:
            row = connection.execute("SELECT video FROM evidence WHERE event_id = ?", (event_id,)).fetchone()
        return bytes(row["video"]) if row and row["video"] is not None else None

    def _find_evidence_dir(self, event_id: str) -> Optional[Path]:
        """Locate evidence saved under another session dir (cached index)."""
        now = time.monotonic()
        with self._lock:
            if now - self._evidence_index_time > _EVIDENCE_INDEX_TTL:
                index: Dict[str, Path] = {}
                try:
                    if self.base_dir.is_dir():
                        for session_dir in self.base_dir.iterdir():
                            if session_dir.is_dir():
                                for event_dir in session_dir.iterdir():
                                    if event_dir.is_dir():
                                        index[event_dir.name] = event_dir
                except OSError as exc:
                    logger.warning(f"Could not index evidence dir {self.base_dir}: {exc}")
                self._evidence_index = index
                self._evidence_index_time = now
            return self._evidence_index.get(event_id)

    def get_evidence_info(self, event_id: str, search_all_sessions: bool = True) -> Optional[dict]:
        """Video/metadata availability; paths are absolute and inside base_dir.

        search_all_sessions scans every session directory when the clip is not at its
        expected path; list endpoints pass False to avoid one disk scan per event.
        """
        item = self.get_event(event_id)
        if not item:
            return None
        session_id = item["session_id"]
        base = self.base_dir.resolve()

        def safe_file(path: Path) -> Optional[Path]:
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                return None
            return resolved if resolved.is_relative_to(base) and resolved.is_file() else None

        stored = self.get_stored_evidence(event_id)
        resolved_video = stored["video_path"] if stored else None
        event_dir = base / session_id / event_id
        if resolved_video is None:
            resolved_video = safe_file(event_dir / "original_evidence.mp4")
        resolved_meta = safe_file(event_dir / "metadata.json")
        if search_all_sessions and resolved_video is None and resolved_meta is None and stored is None:
            other = self._find_evidence_dir(event_id)
            if other is not None:
                resolved_video = safe_file(other / "original_evidence.mp4")
                resolved_meta = safe_file(other / "metadata.json")
        video_exists = resolved_video is not None or bool(stored and stored["has_legacy_video"])
        metadata_exists = resolved_meta is not None or bool(stored and stored.get("metadata") is not None)
        return {
            "event_id": event_id,
            "session_id": session_id,
            "available": video_exists or metadata_exists,
            "video_exists": video_exists,
            "metadata_exists": metadata_exists,
            "video_path": resolved_video,
            "metadata_path": resolved_meta,
        }

    def get_metadata(self, event_id: str) -> Optional[dict]:
        stored = self.get_stored_evidence(event_id)
        if stored and stored["metadata"] is not None:
            return stored["metadata"]
        info = self.get_evidence_info(event_id)
        if not info or info["metadata_path"] is None:
            return None
        try:
            with open(info["metadata_path"], "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not read metadata for {event_id}: {exc}")
            return None

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------
    def cleanup_old_evidence(self, retention_days: float | None = None, now: float | None = None) -> dict:
        """Delete evidence, violations, processed videos and uploads older than the retention window."""
        days = float(settings.EVIDENCE_RETENTION_DAYS if retention_days is None else retention_days)
        if days <= 0:
            return {"rows": 0, "dirs": 0, "violations": 0, "media_files": 0}
        cutoff = (time.time() if now is None else float(now)) - days * 86400.0
        base = self.base_dir.resolve()
        removed_dirs = 0

        def remove_dir(path: Path) -> None:
            nonlocal removed_dirs
            try:
                resolved = path.resolve()
                if resolved != base and resolved.is_relative_to(base) and resolved.is_dir():
                    shutil.rmtree(resolved)
                    removed_dirs += 1
            except OSError as exc:
                logger.warning(f"Could not delete old evidence {path}: {exc}")

        with self._cleanup_lock:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT event_id, session_id FROM evidence WHERE CAST(created_at AS REAL) < ?",
                    (cutoff,),
                ).fetchall()
                for row in rows:
                    if is_safe_id(row["session_id"]) and is_safe_id(row["event_id"]):
                        remove_dir(base / row["session_id"] / row["event_id"])
                connection.execute("DELETE FROM evidence WHERE CAST(created_at AS REAL) < ?", (cutoff,))
                old_violations = [
                    r["event_id"] for r in connection.execute(
                        "SELECT event_id FROM violations WHERE registered_at < ?", (cutoff,)
                    ).fetchall()
                ]
                # Evidence rows and reviews of these violations go with them (ON DELETE CASCADE).
                connection.execute("DELETE FROM violations WHERE registered_at < ?", (cutoff,))
            with self._lock:
                for event_id in old_violations:
                    self._events.pop(event_id, None)
            # Unregistered/orphan evidence directories, by modification time.
            try:
                session_dirs = [p for p in base.iterdir() if p.is_dir()] if base.is_dir() else []
            except OSError:
                session_dirs = []
            for session_dir in session_dirs:
                try:
                    for child in list(session_dir.iterdir()):
                        if child.stat().st_mtime < cutoff:
                            if child.is_dir():
                                remove_dir(child)
                            else:
                                child.unlink(missing_ok=True)
                    if not any(session_dir.iterdir()):
                        session_dir.rmdir()
                except OSError as exc:
                    logger.warning(f"Evidence cleanup skipped {session_dir}: {exc}")
            removed_media = self._cleanup_media_files(cutoff)
            self._last_cleanup = time.monotonic()
            self._evidence_index_time = 0.0
        if rows or removed_dirs or old_violations or removed_media:
            logger.info(
                f"Retention: removed {len(rows)} evidence row(s), {removed_dirs} dir(s), "
                f"{len(old_violations)} violation(s), {removed_media} video file(s) older than {days:g} days"
            )
        return {"rows": len(rows), "dirs": removed_dirs, "violations": len(old_violations), "media_files": removed_media}

    def _cleanup_media_files(self, cutoff: float) -> int:
        """Delete .mp4 files directly inside the media dirs last modified before ``cutoff``."""
        removed = 0
        for directory in self.media_dirs:
            if not directory.is_dir():
                continue
            for path in directory.glob("*.mp4"):
                try:
                    if path.is_file() and path.stat().st_mtime < cutoff:
                        path.unlink()
                        removed += 1
                except OSError as exc:
                    logger.warning(f"Could not delete old video {path}: {exc}")
        return removed

    def schedule_cleanup(self) -> bool:
        """Run cleanup in the background at most every 10 minutes (never under tests)."""
        if os.environ.get(TESTING_ENV) == "1":
            return False
        if time.monotonic() - self._last_cleanup < _CLEANUP_MIN_INTERVAL and self._last_cleanup:
            return False
        self._last_cleanup = time.monotonic()

        def _run():
            try:
                self.cleanup_old_evidence()
            except Exception as exc:
                logger.warning(f"Evidence cleanup failed: {exc}")

        threading.Thread(target=_run, name="evidence-cleanup", daemon=True).start()
        return True

    def get_info(self) -> dict:
        with self._lock:
            return {"total_events": len(self._events), "base_dir": str(self.base_dir)}


# Global singleton for app
violation_service = ViolationService()
