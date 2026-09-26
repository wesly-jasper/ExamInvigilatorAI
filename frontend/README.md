# Exam Invigilation AI — Frontend

The frontend is a cinematic, responsive interface for the ExamInvigilationAI backend. It presents exam-session video analysis, student tracking, exam-rule events, stored evidence, and officer review.

## Run locally

From this directory, install the Node dependencies and start the Vite development server:

```powershell
npm install
npm run dev
```

The Vite development and preview servers proxy `/api` to `http://127.0.0.1:8000` by default. Start the backend from the project root with:

```powershell
uvicorn backend.app.main:app --reload --port 8000
```

Set `VITE_API_URL` if the frontend should call a different API origin directly. Configure the backend's `CORS_ORIGINS` to include that frontend origin when not using the development proxy.

Verify the backend is reachable at `http://127.0.0.1:8000/api/v1/health` (it should return `data.status: "healthy"`). Restart the Vite server after changing proxy configuration.

## Connected workflow

- Sample videos load from `GET /api/v1/video/samples`.
- MP4 uploads (up to 5 GiB) are streamed to `sample_clips/`, with upload progress shown in the console. Live sessions process the full video and report frame progress when the video frame count is available.
- Analysis uses `/api/v1/live/start`, the live status and annotated stream routes, and the session's persisted violation list.
- Evidence video and metadata are loaded from the violation evidence endpoints.
- Confirm/reject review decisions are stored in the backend SQLite database.
- Homepage counts are read from `GET /api/v1/violations/summary`.

The backend currently has no login or authorization flow. The UI does not fabricate analysis results; unavailable counts, samples, or evidence are shown as unavailable.
