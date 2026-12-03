"""Fujitsu-side image processing API for MicroscopePi."""

from __future__ import annotations

import io
import asyncio
import os
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageFilter, ImageOps

APP_NAME = "MicroscopePi Processing API"
VERSION = "0.5.0"
PORT = int(os.getenv("PORT", "3013"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", "/tmp/microscope-pi/images"))
ORIGINALS_DIR = IMAGE_DIR / "originals"
RESULTS_DIR = IMAGE_DIR / "results"
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
SUPPORTED_OPERATIONS = {"autocontrast", "sharpen", "chromatic_aberration", "purple_fringe_removal"}
PROCESSING_QUEUE = asyncio.Semaphore(1)

app = FastAPI(title=APP_NAME, version=VERSION, description="Process images received from a Raspberry Pi microscope")


def _image_path(directory: Path, image_id: str, suffix: str) -> Path:
    if not image_id or Path(image_id).name != image_id:
        raise HTTPException(status_code=400, detail="Invalid image id")
    return directory / f"{image_id}{suffix}"


@app.get("/", tags=["system"])
def root() -> dict:
    return {"name": APP_NAME, "version": VERSION, "docs": "/docs", "port": PORT}


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "service": "microscope-pi-processing", "port": PORT}


def _estimate_channel_shift(channel: np.ndarray, green: np.ndarray) -> tuple[tuple[int, int] | None, float]:
    """Estimate an integer channel translation using edge-gradient correlation.

    The small preview keeps the search bounded for 12MP photographs. A low score
    or an ambiguous peak is deliberately treated as unreliable.
    """
    scale = max(1, int(max(channel.shape) / 512))
    channel = channel[::scale, ::scale].astype(np.float32)
    green = green[::scale, ::scale].astype(np.float32)
    channel -= channel.mean()
    green -= green.mean()
    channel = np.hypot(np.gradient(channel, axis=1), np.gradient(channel, axis=0))
    green = np.hypot(np.gradient(green, axis=1), np.gradient(green, axis=0))
    threshold = max(float(np.percentile(green, 65)), 1.0)
    usable = green >= threshold
    scores: list[tuple[float, int, int]] = []
    limit = 8
    for dy in range(-limit, limit + 1):
        for dx in range(-limit, limit + 1):
            y0, y1 = max(0, dy), min(channel.shape[0], channel.shape[0] + dy)
            x0, x1 = max(0, dx), min(channel.shape[1], channel.shape[1] + dx)
            other = channel[y0:y1, x0:x1]
            reference = green[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            mask = usable[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            if mask.sum() < 32:
                continue
            a, b = other[mask], reference[mask]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            scores.append((float(np.dot(a, b) / denom) if denom else -1.0, dx, dy))
    if not scores:
        return None, 0.0
    scores.sort(reverse=True)
    best, second = scores[0], scores[1] if len(scores) > 1 else (-1.0, 0, 0)
    reliability = max(0.0, min(1.0, (best[0] - second[0]) * 12.0))
    if best[0] < 0.55 or reliability < 0.12:
        return None, reliability
    return (best[1] * scale, best[2] * scale), reliability


def _shift_channel(channel: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate a channel with edge replication, preserving RGB information."""
    result = np.empty_like(channel)
    result[:] = np.roll(channel, (int(round(dy)), int(round(dx))), axis=(0, 1))
    if dy > 0:
        result[: int(dy), :] = channel[0:1, :]
    elif dy < 0:
        result[int(dy):, :] = channel[-1:, :]
    if dx > 0:
        result[:, : int(dx)] = result[:, int(dx):int(dx) + 1]
    elif dx < 0:
        result[:, int(dx):] = result[:, int(dx) - 1:int(dx)]
    return result


def _correct_chromatic_aberration(
    image: Image.Image, strength: float, protect_center: bool
) -> tuple[Image.Image, dict]:
    """Geometrically align red/blue to green; never desaturate chromatic pixels."""
    rgb = np.asarray(image, dtype=np.uint8)
    green = rgb[:, :, 1]
    corrected = rgb.copy()
    channel_metadata: dict[str, dict] = {}
    for index, name in ((0, "red"), (2, "blue")):
        shift, reliability = _estimate_channel_shift(rgb[:, :, index], green)
        if shift is None:
            channel_metadata[name] = {"applied": False, "reliability": round(reliability, 3)}
            continue
        dx, dy = shift
        shifted = _shift_channel(rgb[:, :, index], dx * strength, dy * strength)
        if protect_center:
            height, width = green.shape
            yy, xx = np.ogrid[:height, :width]
            radius = np.sqrt(((xx - width / 2) / width) ** 2 + ((yy - height / 2) / height) ** 2)
            blend = np.clip((radius - 0.16) / 0.10, 0, 1)[..., None]
            corrected[:, :, index] = (
                rgb[:, :, index][:, :, None] * (1 - blend) + shifted[:, :, None] * blend
            )[:, :, 0].astype(np.uint8)
        else:
            corrected[:, :, index] = shifted
        channel_metadata[name] = {
            "applied": True,
            "estimated_shift": {"x": dx, "y": dy},
            "applied_shift": {"x": round(dx * strength, 2), "y": round(dy * strength, 2)},
            "reliability": round(reliability, 3),
        }
    return Image.fromarray(corrected), {
        "strength": strength,
        "protect_center": protect_center,
        "channels": channel_metadata,
    }


def _remove_purple_fringe(image: Image.Image, strength: float) -> tuple[Image.Image, dict]:
    """Reduce magenta chroma only within a narrow band around strong edges."""
    rgb = np.asarray(image, dtype=np.uint8)
    work = rgb.astype(np.float32)
    red, green, blue = work[:, :, 0], work[:, :, 1], work[:, :, 2]

    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    grad_x = np.zeros_like(luminance)
    grad_y = np.zeros_like(luminance)
    grad_x[:, 1:-1] = np.abs(luminance[:, 2:] - luminance[:, :-2]) * 0.5
    grad_y[1:-1, :] = np.abs(luminance[2:, :] - luminance[:-2, :]) * 0.5
    gradient = np.hypot(grad_x, grad_y)
    edge_threshold = max(10.0, float(np.percentile(gradient, 82)))
    edge_mask = Image.fromarray((gradient >= edge_threshold).astype(np.uint8) * 255)
    near_edge = np.asarray(edge_mask.filter(ImageFilter.MaxFilter(9)), dtype=np.float32) / 255.0

    magenta_excess = (red + blue) * 0.5 - green
    balanced_excess = np.minimum(red, blue) - green
    color_weight = np.clip((magenta_excess - 6.0) / 24.0, 0.0, 1.0)
    color_weight *= np.clip((balanced_excess - 3.0) / 18.0, 0.0, 1.0)
    alpha = strength * color_weight * near_edge

    # Suppress the magenta opponent component while approximately preserving
    # channel sum, local brightness, and the edge's geometry.
    correction = alpha * np.maximum(magenta_excess, 0.0)
    result = work.copy()
    result[:, :, 0] -= correction / 3.0
    result[:, :, 1] += correction * 2.0 / 3.0
    result[:, :, 2] -= correction / 3.0
    result = np.clip(np.rint(result), 0, 255).astype(np.uint8)

    changed = np.any(result != rgb, axis=2)
    changed_pixels = int(changed.sum())
    total_pixels = int(changed.size)
    return Image.fromarray(result), {
        "applied": changed_pixels > 0,
        "changed_pixels": changed_pixels,
        "changed_fraction": round(changed_pixels / total_pixels, 6),
        "edge_threshold": round(edge_threshold, 2),
        "strength": strength,
    }


def _apply_operation(
    image: Image.Image, operation: str, strength: float = 0.65, protect_center: bool = True
) -> tuple[Image.Image, dict]:
    if operation == "autocontrast":
        return ImageOps.autocontrast(image), {}
    if operation == "sharpen":
        return image.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3)), {}
    if operation == "chromatic_aberration":
        return _correct_chromatic_aberration(image, strength, protect_center)
    if operation == "purple_fringe_removal":
        return _remove_purple_fringe(image, strength)
    raise ValueError(f"Unsupported operation: {operation}")


def _process_payload(payload: bytes, image_format: str, operation: str, image_id: str, strength: float, protect_center: bool) -> tuple[Path, Path, int, int, dict]:
    """Run CPU-bound Pillow work and persist both artifacts."""
    with Image.open(io.BytesIO(payload)) as source:
        image = source.convert("RGB")
        width, height = image.size
        processed, metadata = _apply_operation(image, operation, strength, protect_center)
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    original_suffix = ".jpg" if image_format == "JPEG" else ".png"
    original_path = _image_path(ORIGINALS_DIR, image_id, original_suffix)
    result_path = _image_path(RESULTS_DIR, image_id, ".jpg")
    original_path.write_bytes(payload)
    processed.save(result_path, format="JPEG", quality=92, optimize=True)
    return original_path, result_path, width, height, metadata


@app.post("/api/v1/images/process", status_code=201, tags=["images"])
async def process_image(
    file: Annotated[UploadFile, File(description="JPEG or PNG image")],
    operation: Annotated[str, Form(description="autocontrast, sharpen, chromatic_aberration or purple_fringe_removal")] = "autocontrast",
    strength: Annotated[float | None, Form(description="correction strength from 0 to 1")] = None,
    protect_center: Annotated[bool, Form(description="leave the central area uncorrected")] = True,
) -> dict:
    """Validate, queue and process a JPEG or PNG on the CPU."""
    if operation not in SUPPORTED_OPERATIONS:
        raise HTTPException(status_code=422, detail="operation must be one of: autocontrast, sharpen, chromatic_aberration, purple_fringe_removal")
    applied_strength = strength if strength is not None else (0.35 if operation == "purple_fringe_removal" else 0.65)
    if not 0 <= applied_strength <= 1:
        raise HTTPException(status_code=422, detail="strength must be between 0 and 1")
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG uploads are supported")
    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES} byte limit")
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            image_format = source.format
            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="File content is not a valid JPEG or PNG")
            source.verify()
        with Image.open(io.BytesIO(payload)) as source:
            image = source.convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=415, detail="File content is not a valid JPEG or PNG") from exc

    image_id = uuid.uuid4().hex
    async with PROCESSING_QUEUE:
        original_path, result_path, width, height, metadata = await asyncio.to_thread(
            _process_payload, payload, image_format, operation, image_id, applied_strength, protect_center
        )
    return {
        "id": image_id,
        "original": {"filename": original_path.name, "bytes": len(payload)},
        "result": {"filename": result_path.name, "url": f"/api/v1/images/{image_id}/result"},
        "format": image_format,
        "width": image.width,
        "height": image.height,
        "operation": operation,
        "parameters": {"strength": applied_strength, "protect_center": protect_center},
        "metadata": metadata,
    }


@app.get("/api/v1/images/{image_id}/result", tags=["images"])
def get_result(image_id: str) -> FileResponse:
    path = _image_path(RESULTS_DIR, image_id, ".jpg")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Processed image not found")
    return FileResponse(path, media_type="image/jpeg", filename=path.name)
