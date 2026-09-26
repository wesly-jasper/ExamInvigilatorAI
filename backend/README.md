# Backend

The FastAPI backend stores violation records and evidence in SQLite. By default,
the database is created at `backend/data/invigilation.sqlite3`; set
`DATABASE_PATH` to choose another path. The `violations` table stores event data,
and the `evidence` table stores JSON metadata plus the original MP4 as a BLOB.

Evidence is still written under `clips/evidence/` for compatibility with existing
tools. The API reads evidence from SQLite, so event history and evidence remain
available after the backend restarts.

Run from the project root after installing the root `requirements.txt`:

```powershell
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
