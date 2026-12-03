import io
import asyncio
import threading
import time

import httpx
import numpy as np
from PIL import Image

import app.main as main
from app.main import app



def request(method, url, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(run())


async def request_async(method, url, **kwargs):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, url, **kwargs)


def image_bytes(image_format="JPEG"):
    buffer = io.BytesIO()
    Image.new("RGB", (12, 8), (40, 80, 120)).save(buffer, format=image_format)
    return buffer.getvalue()


def test_health():
    response = request("GET", "/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_process_jpeg_and_download_result():
    response = request("POST", "/api/v1/images/process", files={"file": ("sample.jpg", image_bytes(), "image/jpeg")})
    assert response.status_code == 201
    result = request("GET", response.json()["result"]["url"])
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/jpeg"
    assert response.json()["operation"] == "autocontrast"


def test_process_sharpen_reports_requested_operation():
    response = request("POST", "/api/v1/images/process", files={"file": ("sample.jpg", image_bytes(), "image/jpeg")}, data={"operation": "sharpen"})
    assert response.status_code == 201
    assert response.json()["operation"] == "sharpen"


def test_chromatic_aberration_reports_parameters_and_preserves_original(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ORIGINALS_DIR", tmp_path / "originals")
    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path / "results")
    source = Image.new("RGB", (256, 192), (20, 30, 40))
    # Contrasting colored edges give the estimator real geometry to inspect.
    for x in range(32, 224):
        for y in range(48, 144):
            source.putpixel((x, y), (220, 220, 220))
    payload = io.BytesIO()
    source.save(payload, format="JPEG", quality=95)
    original_bytes = payload.getvalue()
    response = request(
        "POST",
        "/api/v1/images/process",
        files={"file": ("aberration.jpg", original_bytes, "image/jpeg")},
        data={"operation": "chromatic_aberration", "strength": "0.7", "protect_center": "true"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["operation"] == "chromatic_aberration"
    assert body["parameters"] == {"strength": 0.7, "protect_center": True}
    original_path = tmp_path / "originals" / body["original"]["filename"]
    result_path = tmp_path / "results" / body["result"]["filename"]
    assert original_path.read_bytes() == original_bytes
    assert result_path.is_file()
    assert Image.open(result_path).size == (256, 192)


def test_chromatic_aberration_accepts_4056x3040_jpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ORIGINALS_DIR", tmp_path / "originals")
    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path / "results")
    image = Image.new("RGB", (4056, 3040), (80, 90, 100))
    payload = io.BytesIO()
    image.save(payload, format="JPEG", quality=90)
    response = request(
        "POST",
        "/api/v1/images/process",
        files={"file": ("large.jpg", payload.getvalue(), "image/jpeg")},
        data={"operation": "chromatic_aberration", "strength": "0.5", "protect_center": "false"},
    )
    assert response.status_code == 201
    assert response.json()["width"] == 4056
    assert response.json()["height"] == 3040


def test_purple_fringe_is_reduced_only_near_contrast_edge():
    image = Image.new("RGB", (128, 96), (220, 220, 220))
    pixels = image.load()
    for y in range(96):
        for x in range(64, 128):
            pixels[x, y] = (35, 35, 35)
        for x in range(61, 65):
            pixels[x, y] = (180, 55, 190)

    processed, metadata = main._apply_operation(image, "purple_fringe_removal", 0.5)
    original_pixel = image.getpixel((63, 48))
    processed_pixel = processed.getpixel((63, 48))
    original_excess = (original_pixel[0] + original_pixel[2]) / 2 - original_pixel[1]
    processed_excess = (processed_pixel[0] + processed_pixel[2]) / 2 - processed_pixel[1]
    assert metadata["applied"] is True
    assert 0 < metadata["changed_fraction"] < 0.1
    assert processed_excess < original_excess


def test_purple_area_away_from_edge_remains_substantially_unchanged():
    image = Image.new("RGB", (160, 96), (145, 55, 165))
    pixels = image.load()
    for y in range(96):
        for x in range(120, 160):
            pixels[x, y] = (245, 245, 245) if y < 48 else (15, 15, 15)

    processed, metadata = main._apply_operation(image, "purple_fringe_removal", 1.0)
    original_region = np.asarray(image)[20:70, 20:90].astype(np.int16)
    processed_region = np.asarray(processed)[20:70, 20:90].astype(np.int16)
    assert np.abs(processed_region - original_region).mean() < 0.1
    assert 0 < metadata["changed_fraction"] < 0.05


def test_purple_fringe_processing_preserves_original_and_reports_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ORIGINALS_DIR", tmp_path / "originals")
    monkeypatch.setattr(main, "RESULTS_DIR", tmp_path / "results")
    image = Image.new("RGB", (96, 64), (225, 225, 225))
    pixels = image.load()
    for y in range(64):
        for x in range(48, 96):
            pixels[x, y] = (30, 30, 30)
        for x in range(45, 49):
            pixels[x, y] = (185, 50, 195)
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    original_bytes = payload.getvalue()

    original_path, result_path, width, height, metadata = main._process_payload(
        original_bytes, "PNG", "purple_fringe_removal", "purple-test", 0.35, True
    )

    assert original_path.read_bytes() == original_bytes
    assert result_path.is_file()
    assert (width, height) == (96, 64)
    assert metadata["applied"] is True
    assert 0 < metadata["changed_fraction"] < 0.15


def test_rejects_wrong_mime_type():
    response = request("POST", "/api/v1/images/process", files={"file": ("sample.txt", b"not an image", "text/plain")})
    assert response.status_code == 415


def test_rejects_invalid_image_content():
    response = request("POST", "/api/v1/images/process", files={"file": ("sample.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 415


def test_rejects_file_over_size_limit(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    response = request("POST", "/api/v1/images/process", files={"file": ("sample.jpg", b"01234567890", "image/jpeg")})
    assert response.status_code == 413


def test_two_concurrent_requests_are_processed_serially(monkeypatch):
    active = 0
    maximum_active = 0
    state_lock = threading.Lock()
    original_apply = main._apply_operation

    def tracked_apply(image, operation, strength=0.65, protect_center=True):
        nonlocal active, maximum_active
        with state_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.08)
        try:
            return original_apply(image, operation, strength, protect_center)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(main, "_apply_operation", tracked_apply)

    async def run_two():
        files = {"file": ("sample.jpg", image_bytes(), "image/jpeg")}
        return await asyncio.gather(
            request_async("POST", "/api/v1/images/process", files=files, data={"operation": "sharpen"}),
            request_async("POST", "/api/v1/images/process", files=files, data={"operation": "autocontrast"}),
        )

    responses = asyncio.run(run_two())
    assert [response.status_code for response in responses] == [201, 201]
    assert maximum_active == 1
