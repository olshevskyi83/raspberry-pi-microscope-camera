# Microscope Camera

A lightweight, headless web controller for a Raspberry Pi 4B and Raspberry Pi HQ Camera (Sony IMX477). One in-process `CameraManager` exclusively owns Picamera2, keeps only the newest preview frame in memory, and safely reconfigures the camera for full-resolution captures and video recordings.

## Features

- Low-overhead MJPEG live preview with start/stop
- 4056 × 3040 JPEG still capture and small gallery thumbnails
- Exposure, gain, white balance, brightness, contrast, preview resolution, and frame-rate controls
- Downloadable/deletable photo gallery
- Hardware H.264 recording at 1080p or 720p and 15/25/30 FPS
- Low-resolution live MJPEG preview during recording
- Safely finalized MP4 files with playback, duration, download, and deletion
- Server-owned REC state, elapsed timer, duplicate-start protection, and low-disk guard
- Camera, CPU temperature, uptime, and disk information
- CSRF/origin-protected, fixed-command safe shutdown
- Single-worker systemd service and Raspberry Pi OS installer

The camera manager is intentionally separate from the HTTP layer. Future objective profiles (10×, 40×, 100×) and µm/pixel calibration can be added as metadata/configuration without changing camera ownership.

## Verify the camera first

On the Pi:

```bash
rpicam-hello --list-cameras
rpicam-still --output /tmp/camera-test.jpg --timeout 2000
file /tmp/camera-test.jpg
```

Stop other camera programs before starting this application. Nothing else should independently open the IMX477 while the service is running.

## Deploy over SSH

From a Mac in this project directory:

```bash
rsync -av --exclude .git ./ pi@microscopepi.local:~/microscope-camera/
ssh pi@microscopepi.local
cd ~/microscope-camera
chmod +x install.sh
sudo ./install.sh
```

Open <http://microscopepi.local:8080>. If `.local` discovery is unavailable, use `hostname -I` on the Pi and open its LAN IP on port 8080.

The installer creates an unprivileged `microscope-camera` system user, installs to `/opt/microscope-camera`, stores photos in `/var/lib/microscope-camera/photos` and videos in `/var/lib/microscope-camera/videos`, and grants only the exact `systemctl poweroff` command through sudo. (`NoNewPrivileges` is therefore intentionally not set on the service.) The API never accepts a command or command argument. Do not expose port 8080 directly to the internet; it is designed for a trusted LAN.

Recordings use Picamera2's H.264 encoder with a `YUV420` main stream and `PyavOutput` for clean MP4 finalization. A separate 640 × 360 MJPEG lores stream keeps the browser preview running without retaining a frame queue. No `rpicam-vid` process is launched. At least 256 MiB free space is required by default; change `MICROSCOPE_MIN_VIDEO_FREE_BYTES` in `/etc/default/microscope-camera` if needed.

## Service commands

```bash
sudo systemctl status microscope-camera
sudo journalctl -u microscope-camera -f
curl http://localhost:8080/api/status
sudo systemctl restart microscope-camera
```

To verify that only this service has the camera device open:

```bash
sudo fuser -v /dev/video0 /dev/media0 2>/dev/null
```

After updating the copied project, rerun `sudo ./install.sh`. Captured photos are preserved.

## Development without a camera

On macOS/Linux, use mock mode:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
MICROSCOPE_MOCK_CAMERA=1 uvicorn microscope_camera.main:app --host 127.0.0.1 --port 8080
```

Shutdown defaults to disabled outside the installed service. Photos go to `./data/photos` and videos to `./data/videos`. Mock recordings exercise state and storage behavior but are intentionally not playable video. API docs are deliberately disabled to keep the appliance surface small.

Run the mock integration suite with:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Maintenance notes

- Run exactly one Uvicorn worker; multiple workers would violate exclusive camera ownership.
- Preview buffer count is 2 and slow browsers receive the latest JPEG rather than a backlog.
- Recording uses four camera buffers, hardware H.264 at 8 Mbit/s, and only one active MP4 output.
- Recording continues if the initiating browser disconnects. Reopening the panel restores REC state from the server.
- SIGTERM from systemd runs FastAPI's shutdown hook, stops both encoders, finalizes the MP4, and then closes Picamera2. The 30-second service stop timeout leaves time for finalization.
- Full-resolution still capture and camera configuration changes are rejected while recording.
- “Full” resolution in the UI still uses the lightweight preview size; captures always use the IMX477 full sensor resolution.
- The gallery does not load full-resolution images for its grid.
- Uninstall with `sudo systemctl disable --now microscope-camera`, remove the unit and `/opt/microscope-camera`; keep or archive `/var/lib/microscope-camera` separately.

## Fujitsu image processing

The tested CPU processing API lives in [`server/`](server/). It runs on port 3013 and accepts microscope stills from the Pi. See [`server/README.md`](server/README.md) for deployment and API examples. Publish further server changes after its tests and `/health` pass.
