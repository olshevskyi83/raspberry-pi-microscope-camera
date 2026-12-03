# MicroscopePi Processing API

Fujitsu-side service for MicroscopePi. The Raspberry Pi remains responsible
for the camera, LED, preview and MJPEG stream. This service receives a ready
JPEG or PNG, stores the original unchanged, applies CPU image processing, and
stores a separate resulting JPEG.

## Run

```bash
cd server
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 3013
```

Or with Docker Compose:

```bash
cd server
docker compose up -d --build
```

The API listens on port `3013`; interactive docs are at
`http://localhost:3013/docs`. Uploads are limited to 20 MiB by default. Change
the limit with `MAX_UPLOAD_BYTES`. Processing is CPU-only and uses a server-side
queue with exactly one active task. Uvicorn is configured with exactly one
worker; do not increase `--workers`, or an in-process queue cannot coordinate
across worker processes.

## Process an image

```bash
curl -X POST http://localhost:3013/api/v1/images/process \
  -F "file=@/path/to/microscope-photo.jpg" \
  -F "operation=autocontrast"
```

`operation` is an optional multipart form field. Supported values are
`autocontrast`, `sharpen`, `chromatic_aberration`, and
`purple_fringe_removal`; omitting it keeps the
backward-compatible `autocontrast` behavior. The response includes the
operation and applied parameters.

For geometric red/blue-to-green alignment on microscope photos:

```bash
curl -X POST http://localhost:3013/api/v1/images/process \
  -F "file=@/path/to/microscope-photo.jpg" \
  -F "operation=chromatic_aberration" \
  -F "strength=0.65" \
  -F "protect_center=true"
```

`strength` is between `0` and `1` (default `0.65`). `protect_center=true`
leaves the central area unchanged and is useful when aberration is primarily
visible near the frame edges. If a channel's shift is ambiguous, that channel
is left unchanged and the response metadata reports `applied: false`.
Purple/blue pixels are not desaturated.

For conservative removal of purple/magenta halos next to high-contrast edges:

```bash
curl -X POST http://localhost:3013/api/v1/images/process \
  -F "file=@/path/to/microscope-photo.jpg" \
  -F "operation=purple_fringe_removal" \
  -F "strength=0.35"
```

The default strength for this operation is `0.35`. It requires both a
purple/magenta color signature and proximity to a high-contrast edge, so broad
purple areas away from edges are left unchanged. Response metadata reports
whether any correction was applied and the approximate fraction of changed
pixels.

For moderate CPU sharpening:

```bash
curl -X POST http://localhost:3013/api/v1/images/process \
  -F "file=@/path/to/microscope-photo.jpg" \
  -F "operation=sharpen"
```

Download the processed result using the returned URL:

```bash
curl -f http://localhost:3013/api/v1/images/<id>/result -o processed.jpg
```

## Endpoints

- `GET /health` — liveness check
- `POST /api/v1/images/process` — multipart upload of JPEG/PNG
- `GET /api/v1/images/{id}/result` — download the processed JPEG
