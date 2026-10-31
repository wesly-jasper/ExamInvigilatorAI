# Backend

FastAPI service for ExamInvigilationAI. Setup, configuration, run commands and
the rule summary are documented in the [root README](../README.md).

Quick start (after installing `backend/requirements-dev.txt` from the repo root):

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

Violation records and evidence metadata are stored in SQLite at
`DATABASE_PATH` (default `backend/data/invigilation.sqlite3`, relative to the
repository root); evidence clips are written under `EVIDENCE_DIR`
(default `clips/evidence/`).
