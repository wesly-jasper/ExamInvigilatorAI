"""
Video API - sample exam videos and uploads.

Samples live in <project>/sample_clips; uploads are stored separately in
settings.UPLOAD_DIR but are listed alongside the samples for selection.
"""
import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.config.settings import PROJECT_ROOT, resolve_project_path, settings
from app.core.logger import app_logger
from app.core.validation import is_within, require_safe_id, to_safe_id

router = APIRouter(prefix="/video", tags=["Video"])

SAMPLE_DIR = PROJECT_ROOT / "sample_clips"
UPLOAD_DIR = resolve_project_path(settings.UPLOAD_DIR)
UPLOAD_CHUNK_BYTES = 1024 * 1024


class SampleVideo(BaseModel):
    id: str
    name: str
    path: str
    size_mb: float | None = None
    exists: bool


def _video_dirs() -> list[Path]:
    return [SAMPLE_DIR, UPLOAD_DIR]


def resolve_video_path(video_id: str) -> Optional[Path]:
    """Map a validated video id to an mp4 inside the sample/upload dirs."""
    require_safe_id(video_id, "video_id")
    for base in _video_dirs():
        candidate = base / f"{video_id}.mp4"
        if candidate.is_file() and is_within(candidate, base):
            return candidate.resolve()
    # Files whose names are not safe IDs (spaces, dots...) are listed under a sanitized ID.
    for base in _video_dirs():
        if not base.is_dir():
            continue
        for candidate in sorted(base.glob("*.mp4")):
            if to_safe_id(candidate.stem) == video_id and candidate.is_file() and is_within(candidate, base):
                return candidate.resolve()
    return None


def _relative_display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _sample_entry(path: Path, display_name: Optional[str] = None) -> SampleVideo:
    try:
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    except OSError as exc:
        app_logger.warning(f"Could not stat {path}: {exc}")
        size_mb = None
    return SampleVideo(id=to_safe_id(path.stem), name=display_name or path.name, path=_relative_display_path(path), size_mb=size_mb, exists=True)


@router.get("/samples", response_model=list[SampleVideo], summary="List available sample and uploaded videos")
def list_samples():
    clips = []
    for base in _video_dirs():
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.mp4")):
            clips.append(_sample_entry(p))
    return clips


@router.get("/samples/{video_id}", summary="Stream sample video")
def stream_sample(video_id: str):
    clip_path = resolve_video_path(video_id)
    if clip_path is None:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_id}")
    return FileResponse(path=str(clip_path), media_type="video/mp4", filename=clip_path.name)


THUMBNAIL_WIDTH = 640
THUMBNAIL_AT_SECONDS = 1.0
_thumbnails: dict[tuple[str, float], bytes] = {}


def _grab_thumbnail(path: Path) -> Optional[bytes]:
    """One JPEG frame a second into the video, so the dashboard can show any codec the browser cannot play."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        if fps > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(fps * THUMBNAIL_AT_SECONDS))
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if not ok or frame is None:
            return None
    finally:
        capture.release()
    height, width = frame.shape[:2]
    if width > THUMBNAIL_WIDTH:
        frame = cv2.resize(frame, (THUMBNAIL_WIDTH, round(height * THUMBNAIL_WIDTH / width)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else None


@router.get("/samples/{video_id}/thumbnail", summary="One still frame of a sample or uploaded video")
def sample_thumbnail(video_id: str):
    clip_path = resolve_video_path(video_id)
    if clip_path is None:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_id}")
    key = (str(clip_path), clip_path.stat().st_mtime)
    data = _thumbnails.get(key)
    if data is None:
        data = _grab_thumbnail(clip_path)
        if data is None:
            raise HTTPException(status_code=422, detail="Could not read a frame from this video")
        _thumbnails[key] = data
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


def _looks_like_mp4(header: bytes) -> bool:
    # ISO-BMFF: 4-byte box size then "ftyp".
    return len(header) >= 8 and header[4:8] == b"ftyp"


@router.post("/upload", response_model=SampleVideo, summary="Upload an MP4 for live exam analysis")
async def upload_video(file: UploadFile = File(...)):
    """Stream an MP4 to disk in chunks with a running size limit."""
    filename = file.filename or ""
    if Path(filename).suffix.lower() != ".mp4":
        raise HTTPException(status_code=415, detail="Only MP4 video uploads are supported")
    max_bytes = int(settings.MAX_UPLOAD_MB) * 1024 * 1024
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    video_id = f"upload_{uuid.uuid4().hex}"
    clip_path = UPLOAD_DIR / f"{video_id}.mp4"
    total = 0
    try:
        with clip_path.open("wb") as target:
            first = True
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                if first:
                    first = False
                    if not _looks_like_mp4(chunk[:12]):
                        raise HTTPException(status_code=415, detail="File is not a valid MP4 (missing ftyp header)")
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail=f"Video exceeds the {settings.MAX_UPLOAD_MB} MB upload limit")
                await asyncio.to_thread(target.write, chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Empty upload")
    except BaseException:
        clip_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    entry = _sample_entry(clip_path, display_name=Path(filename).name)
    return entry
