# Database Schema & Storage — ExamInvigilatorAI

ExamInvigilatorAI uses **SQLite** (via Python's standard `sqlite3` module in `backend/app/services/violation_service.py`) for structured persistence, paired with local filesystem directories for video and JSON artifacts.

- **Database file**: `settings.DATABASE_PATH` (default: `backend/data/invigilation.sqlite3`, resolved relative to the repository root).
- **Journal mode**: `WAL` (`PRAGMA journal_mode=WAL`).
- **Foreign keys**: Enforced per connection (`PRAGMA foreign_keys=ON`).
- **Migrations**: Managed inline in `ViolationService._initialize_database()` using `CREATE TABLE IF NOT EXISTS` and `PRAGMA table_info(evidence)` checks (no Alembic/external migration tool).

---

## Entity-Relationship Diagram

```mermaid
erDiagram
    violations ||--o| evidence : "has (ON DELETE CASCADE)"
    violations ||--o| violation_reviews : "reviewed by (ON DELETE CASCADE)"

    violations {
        TEXT event_id PK "UUID / safe ID"
        TEXT session_id "NOT NULL"
        TEXT event_json "NOT NULL (serialized MalpracticeEvent)"
        REAL registered_at "NOT NULL (epoch seconds)"
    }

    evidence {
        TEXT event_id PK,FK "REFERENCES violations(event_id) ON DELETE CASCADE"
        TEXT session_id "NOT NULL"
        TEXT metadata_json "NOT NULL (sanitized metadata)"
        BLOB video "Nullable (legacy inline MP4 bytes)"
        TEXT video_path "Nullable (relative path under EVIDENCE_DIR)"
        REAL created_at "NOT NULL (epoch seconds)"
    }

    violation_reviews {
        TEXT event_id PK,FK "REFERENCES violations(event_id) ON DELETE CASCADE"
        TEXT reviewer "NOT NULL"
        TEXT action "NOT NULL CHECK(action IN ('CONFIRMED','REJECTED'))"
        TEXT notes "NOT NULL DEFAULT ''"
        REAL reviewed_at "NOT NULL (epoch seconds)"
    }
```

---

## Tables

### 1. `violations`
Stores one row per `MalpracticeEvent` incident. Incidents are upserted as they transition from `candidate` (YELLOW) → `active` (RED) → `ended`.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY` | Unique event identifier (validated safe ID, e.g., UUID4 string) |
| `session_id` | `TEXT` | `NOT NULL` | Live or clip session identifier |
| `event_json` | `TEXT` | `NOT NULL` | JSON-serialized `MalpracticeEvent` dataclass (`student_id`, `rule_id`, `event_type`, `severity`, `status`, `timestamp`, `frame_number`, `start_frame`, `end_frame`, `duration`, `event_start`, `event_end`, `confidence`, `evidence`, `student_b_id`) |
| `registered_at` | `REAL` | `NOT NULL` | Unix epoch seconds when the row was first registered |

**Startup reconciliation**: On backend startup (`close_stale_events=True`), any persisted event not in `ended` status is closed in place (`status = "ended"`) so crashed/restarted runs never leave phantom open incidents.

---

### 2. `evidence`
Links an incident to its recorded evidence clip and metadata.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY`, `REFERENCES violations(event_id) ON DELETE CASCADE` | Associated violation ID |
| `session_id` | `TEXT` | `NOT NULL` | Session ID |
| `metadata_json` | `TEXT` | `NOT NULL` | JSON string of event & student snapshot metadata |
| `video` | `BLOB` | `NULL` | Legacy column for inline MP4 bytes (new rows leave this `NULL`) |
| `video_path` | `TEXT` | `NULL` | Path to `original_evidence.mp4` relative to `EVIDENCE_DIR` (added via inline `ALTER TABLE` if missing) |
| `created_at` | `REAL` | `NOT NULL` | Unix epoch seconds (older DBs may have `TEXT`; queries `CAST(created_at AS REAL)`) |

---

### 3. `violation_reviews`
Stores human invigilator review decisions for violations.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | `TEXT` | `PRIMARY KEY`, `REFERENCES violations(event_id) ON DELETE CASCADE` | Reviewed violation ID |
| `reviewer` | `TEXT` | `NOT NULL` | Reviewer identifier (defaults to `"unspecified"`) |
| `action` | `TEXT` | `NOT NULL`, `CHECK(action IN ('CONFIRMED', 'REJECTED'))` | Review decision |
| `notes` | `TEXT` | `NOT NULL DEFAULT ''` | Optional reviewer notes (API max 2000 chars) |
| `reviewed_at` | `REAL` | `NOT NULL` | Unix epoch seconds of the latest review |

---

## Filesystem Storage Layout

| Path (configurable via `.env`) | Contents | Retention |
|---|---|---|
| `clips/evidence/<session_id>/<event_id>/original_evidence.mp4` | H.264 MP4 evidence clip (pre + event + post window, cropped to student) | Pruned after `EVIDENCE_RETENTION_DAYS` (default `14`, `0` disables) |
| `clips/evidence/<session_id>/<event_id>/metadata.json` | Event & student snapshot metadata | Pruned with event directory |
| `clips/processed/<session_id>.mp4` | Full annotated H.264 replay video for a live session | Pruned after `EVIDENCE_RETENTION_DAYS` |
| `uploads/upload_<uuid>.mp4` | User-uploaded exam videos | Pruned after `EVIDENCE_RETENTION_DAYS` |
| `sample_clips/*.mp4` | Bundled/local sample exam videos (never pruned) | Manual |
