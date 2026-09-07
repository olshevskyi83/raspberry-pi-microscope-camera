from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Cookie, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .camera import CameraBusyError, CameraManager, LowDiskSpaceError, RESOLUTIONS
from .config import settings

ROOT = Path(__file__).parent
START_TIME = time.monotonic()
camera = CameraManager(
    settings.photo_dir, settings.video_dir, settings.mock_camera,
    (settings.preview_width, settings.preview_height), settings.min_video_free_bytes,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(camera.open)
    yield
    await asyncio.to_thread(camera.close)


app = FastAPI(title="Microscope Camera", docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class Controls(BaseModel):
    auto_exposure: bool
    exposure_time: int = Field(ge=100, le=200_000)
    analogue_gain: float = Field(ge=1.0, le=16.0)
    auto_white_balance: bool
    red_gain: float = Field(ge=0.5, le=3.0)
    blue_gain: float = Field(ge=0.5, le=3.0)
    brightness: float = Field(ge=-1.0, le=1.0)
    contrast: float = Field(ge=0.0, le=4.0)
    zoom: float = Field(ge=1.0, le=4.0)
    pan_x: float = Field(ge=-1.0, le=1.0)
    pan_y: float = Field(ge=-1.0, le=1.0)
    resolution: str
    frame_rate: int = Field(ge=1, le=30)


class RecordingSettings(BaseModel):
    resolution: str
    frame_rate: int


def csrf_ok(request: Request, token: str | None) -> None:
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Origin check failed")
    if not token or request.headers.get("x-csrf-token") != token:
        raise HTTPException(403, "CSRF check failed")


@app.get("/", response_class=HTMLResponse)
def index(response: Response):
    response.set_cookie("microscope_csrf", secrets.token_urlsafe(32), httponly=False, samesite="strict")
    return (ROOT / "static" / "index.html").read_text()


@app.get("/api/status")
def status():
    return {
        "connected": camera.connected, "previewing": camera.previewing,
        "recording": camera.recording_status(), "error": camera.error,
        "controls": camera.controls,
    }


@app.post("/api/preview/start")
async def preview_start(request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    try:
        await asyncio.to_thread(camera.start_preview)
        return {"previewing": True}
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/preview/stop")
async def preview_stop(request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    try:
        await asyncio.to_thread(camera.stop_preview)
        return {"previewing": False}
    except CameraBusyError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/stream.mjpg")
def stream():
    if not camera.previewing:
        raise HTTPException(409, "Preview is stopped")

    def frames():
        last = None
        while camera.previewing:
            with camera.output.condition:
                camera.output.condition.wait_for(lambda: camera.output.frame is not None and camera.output.frame is not last, timeout=2)
                frame = camera.output.frame
            if frame is not None and frame is not last:
                last = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.put("/api/controls")
async def controls(values: Controls, request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    if values.resolution not in RESOLUTIONS:
        raise HTTPException(422, "Unsupported resolution")
    try:
        return await asyncio.to_thread(camera.update_controls, values.model_dump())
    except CameraBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/capture", status_code=201)
async def capture(request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    try:
        filename = await asyncio.to_thread(camera.capture)
        return {"filename": filename}
    except CameraBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"Capture failed: {exc}") from exc


def safe_photo(name: str) -> Path:
    if Path(name).name != name or not name.endswith(".jpg"):
        raise HTTPException(404)
    path = settings.photo_dir / name
    if not path.is_file():
        raise HTTPException(404)
    return path


@app.get("/api/photos")
def photos():
    items = []
    for path in sorted(settings.photo_dir.glob("*.jpg"), reverse=True):
        stat = path.stat()
        items.append({"name": path.name, "timestamp": stat.st_mtime, "size": stat.st_size})
    return items


@app.get("/api/photos/{name}")
def photo(name: str, download: bool = False):
    return FileResponse(safe_photo(name), filename=name if download else None, media_type="image/jpeg")


@app.get("/api/thumbnails/{name}")
def thumbnail(name: str):
    safe_photo(name)
    thumb = settings.photo_dir / ".thumbs" / name
    return FileResponse(thumb if thumb.is_file() else settings.photo_dir / name, media_type="image/jpeg")


@app.delete("/api/photos/{name}")
def delete_photo(name: str, request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    path = safe_photo(name)
    path.unlink()
    (settings.photo_dir / ".thumbs" / name).unlink(missing_ok=True)
    return Response(status_code=204)


@app.get("/api/recording/status")
def recording_status():
    return camera.recording_status()


@app.post("/api/recording/start", status_code=201)
async def recording_start(values: RecordingSettings, request: Request,
                          microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    try:
        return await asyncio.to_thread(camera.start_recording, values.resolution, values.frame_rate)
    except CameraBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except LowDiskSpaceError as exc:
        raise HTTPException(507, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"Recording failed: {exc}") from exc


@app.post("/api/recording/stop")
async def recording_stop(request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    try:
        return await asyncio.to_thread(camera.stop_recording)
    except CameraBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


def safe_video(name: str) -> Path:
    if Path(name).name != name or not name.endswith(".mp4"):
        raise HTTPException(404)
    path = settings.video_dir / name
    if not path.is_file():
        raise HTTPException(404)
    return path


@app.get("/api/videos")
def videos():
    items = []
    for path in sorted(settings.video_dir.glob("*.mp4"), reverse=True):
        if camera.recording and camera.recording_name == path.name:
            continue
        stat = path.stat()
        metadata = {}
        try:
            import json
            metadata = json.loads((settings.video_dir / f"{path.name}.json").read_text())
        except (OSError, ValueError):
            pass
        items.append({
            "name": path.name, "timestamp": stat.st_mtime, "size": stat.st_size,
            "duration": metadata.get("duration"),
            "resolution": metadata.get("resolution"), "frame_rate": metadata.get("frame_rate"),
            "active": camera.recording and camera.recording_name == path.name,
        })
    return items


@app.get("/api/videos/{name}")
def video(name: str, download: bool = False):
    if camera.recording and camera.recording_name == name:
        raise HTTPException(409, "Recording is still being finalized")
    return FileResponse(safe_video(name), filename=name if download else None, media_type="video/mp4")


@app.delete("/api/videos/{name}")
def delete_video(name: str, request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    if camera.recording and camera.recording_name == name:
        raise HTTPException(409, "Cannot delete the active recording")
    path = safe_video(name)
    path.unlink()
    (settings.video_dir / f"{name}.json").unlink(missing_ok=True)
    return Response(status_code=204)


@app.get("/api/system")
def system_info():
    temperature = None
    try:
        temperature = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        pass
    disk = shutil.disk_usage(settings.video_dir)
    try:
        uptime = float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError):
        uptime = time.monotonic() - START_TIME
    return {"camera_connected": camera.connected, "temperature_c": temperature, "uptime_seconds": int(uptime), "disk_free": disk.free, "disk_total": disk.total}


@app.post("/api/system/shutdown", status_code=202)
async def shutdown(request: Request, microscope_csrf: str | None = Cookie(None)):
    csrf_ok(request, microscope_csrf)
    if not settings.allow_shutdown:
        raise HTTPException(403, "Shutdown is disabled by configuration")
    await asyncio.to_thread(camera.close)
    # Fixed executable and arguments only; user input can never reach a shell.
    subprocess.Popen(["/usr/bin/sudo", "/usr/bin/systemctl", "poweroff"], close_fds=True)
    return {"message": "Shutdown requested"}
