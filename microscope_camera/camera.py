from __future__ import annotations

import io
import logging
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

log = logging.getLogger("uvicorn.error")

RESOLUTIONS = {
    "preview": (1024, 768),
    "1080p": (1920, 1080),
    "full": (4056, 3040),
}
VIDEO_RESOLUTIONS = {"1080p": (1920, 1080), "720p": (1280, 720)}
VIDEO_FRAME_RATES = {15, 25, 30}
PREVIEW_MJPEG_BITRATE = 20_000_000
RECORDING_H264_BITRATE = 8_000_000
RECORDING_PREVIEW_SIZE = (1024, 768)


class CameraBusyError(RuntimeError):
    pass


class LowDiskSpaceError(RuntimeError):
    pass


class FrameBuffer(io.BufferedIOBase):
    """Latest-frame buffer: slow clients never build an unbounded queue."""

    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.condition = threading.Condition()

    def write(self, data: bytes) -> int:
        with self.condition:
            self.frame = bytes(data)
            self.condition.notify_all()
        return len(data)


class CameraManager:
    """The only owner of Picamera2 and all camera reconfiguration."""

    def __init__(self, photo_dir: Path, video_dir: Path, mock: bool = False,
                 preview_size=(1024, 768), min_free_bytes: int = 256 * 1024 * 1024) -> None:
        self.photo_dir = photo_dir
        self.video_dir = video_dir
        self.photo_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.min_free_bytes = min_free_bytes
        self.mock = mock
        self.preview_size = preview_size
        self.output = FrameBuffer()
        self.lock = threading.RLock()
        self.camera: Any = None
        self.encoder: Any = None
        self.connected = False
        self.previewing = False
        self.recording = False
        self.recording_started: float | None = None
        self.recording_name: str | None = None
        self.recording_settings: dict[str, Any] | None = None
        self._preview_before_recording = False
        self._video_encoder: Any = None
        self._video_output: Any = None
        self.error: str | None = None
        self._scaler_crop_bounds: tuple[int, int, int, int] | None = None
        self.controls = {
            "auto_exposure": True, "exposure_time": 10000, "analogue_gain": 1.0,
            "auto_white_balance": True, "red_gain": 1.0, "blue_gain": 1.0,
            "brightness": 0.0, "contrast": 1.0,
            "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
            "resolution": "preview", "frame_rate": 15,
        }
        self._mock_stop = threading.Event()
        self._mock_thread: threading.Thread | None = None

    def open(self) -> None:
        with self.lock:
            if self.camera is not None or self.connected:
                return
            if self.mock:
                self.connected = True
                return
            try:
                from picamera2 import Picamera2
                self.camera = Picamera2()
                self.connected = True
                self.error = None
            except Exception as exc:
                self.error = f"Camera unavailable: {exc}"
                log.exception("Could not initialize camera")

    @staticmethod
    def _rectangle_tuple(value: Any) -> tuple[int, int, int, int] | None:
        if value is None:
            return None
        try:
            return tuple(int(getattr(value, name)) for name in ("x", "y", "width", "height"))
        except (AttributeError, TypeError, ValueError):
            try:
                values = tuple(int(item) for item in value)
                return values if len(values) == 4 else None
            except (TypeError, ValueError):
                return None

    def _refresh_scaler_crop_bounds(self) -> None:
        properties = getattr(self.camera, "camera_properties", {}) or {}
        bounds = self._rectangle_tuple(properties.get("ScalerCropMaximum"))
        if bounds is None or bounds[2] <= 0 or bounds[3] <= 0:
            self._scaler_crop_bounds = None
            log.warning(
                "ScalerCropMaximum is unavailable after camera configuration; "
                "physical digital zoom is disabled"
            )
            return
        self._scaler_crop_bounds = bounds
        log.info("ScalerCropMaximum=%s", bounds)

    def _scaler_crop(self) -> tuple[int, int, int, int] | None:
        if self._scaler_crop_bounds is None:
            return None
        base_x, base_y, base_width, base_height = self._scaler_crop_bounds
        zoom = float(self.controls["zoom"])
        if zoom <= 1.0:
            return self._scaler_crop_bounds

        width = max(2, int(base_width / zoom) // 2 * 2)
        height = max(2, int(base_height / zoom) // 2 * 2)
        travel_x = base_width - width
        travel_y = base_height - height
        pan_x = max(-1.0, min(1.0, float(self.controls["pan_x"])))
        pan_y = max(-1.0, min(1.0, float(self.controls["pan_y"])))
        x = base_x + round((travel_x / 2) * (pan_x + 1))
        y = base_y + round((travel_y / 2) * (pan_y + 1))
        x = max(base_x, min(base_x + travel_x, x))
        y = max(base_y, min(base_y + travel_y, y))
        return (x, y, width, height)

    def _preview_config(self):
        size = RESOLUTIONS[self.controls["resolution"]]
        # Keep the stream bounded on the 1 GB Pi; full is reserved for stills.
        if size[0] > 1920:
            size = self.preview_size
        return self.camera.create_video_configuration(
            main={"size": size, "format": "YUV420"},
            controls={"FrameRate": float(self.controls["frame_rate"])},
            buffer_count=2,
        )

    def _recording_config(self, size: tuple[int, int], frame_rate: int):
        lores = self._recording_preview_size(size)
        return self.camera.create_video_configuration(
            main={"size": size, "format": "YUV420"},
            lores={"size": lores, "format": "YUV420"},
            controls={"FrameRate": float(frame_rate)},
            buffer_count=4,
        ), lores

    def start_preview(self) -> None:
        with self.lock:
            self.open()
            if not self.connected:
                raise RuntimeError(self.error or "Camera not connected")
            if self.previewing:
                return
            if self.mock:
                self._mock_stop.clear()
                self._mock_thread = threading.Thread(target=self._mock_frames, daemon=True)
                self._mock_thread.start()
            else:
                from picamera2.encoders import MJPEGEncoder
                from picamera2.outputs import FileOutput

                preview_config = self._preview_config()
                self.encoder = MJPEGEncoder(bitrate=PREVIEW_MJPEG_BITRATE)
                self.camera.configure(preview_config)
                self._refresh_scaler_crop_bounds()
                applied_controls = self._camera_controls()
                self.camera.set_controls(applied_controls)
                effective_config = self.camera.camera_configuration()
                log.info(
                    "Starting preview: main_size=%s format=YUV420 mjpeg_bitrate=%d "
                    "sensor_crop=%s scaler_crop=%s zoom=%.1f configuration=%s controls=%s",
                    effective_config.get("main", {}).get("size"), PREVIEW_MJPEG_BITRATE,
                    self._scaler_crop_bounds, applied_controls.get("ScalerCrop"),
                    self.controls["zoom"], effective_config, applied_controls,
                )
                self.camera.start_recording(self.encoder, FileOutput(self.output))
            self.previewing = True

    def stop_preview(self) -> None:
        with self.lock:
            if self.recording:
                raise CameraBusyError("Preview cannot be stopped while recording")
            self._stop_preview_unlocked()

    def _stop_preview_unlocked(self) -> None:
        if not self.previewing:
            return
        if self.mock:
            self._mock_stop.set()
            if self._mock_thread and self._mock_thread is not threading.current_thread():
                self._mock_thread.join(timeout=1)
            self._mock_thread = None
        else:
            self.camera.stop_recording()
        self.previewing = False
        with self.output.condition:
            self.output.frame = None
            self.output.condition.notify_all()

    def close(self) -> None:
        with self.lock:
            if self.recording:
                try:
                    self._stop_recording_unlocked(restore_preview=False)
                except Exception:
                    log.exception("Could not finalize active recording during shutdown")
            self._stop_preview_unlocked()
            if self.camera is not None:
                self.camera.close()
                self.camera = None
            self.connected = False

    def _camera_controls(self, frame_rate: float | None = None) -> dict[str, Any]:
        c = self.controls
        result: dict[str, Any] = {
            "AeEnable": c["auto_exposure"], "AwbEnable": c["auto_white_balance"],
            "Brightness": c["brightness"], "Contrast": c["contrast"],
            "FrameRate": frame_rate if frame_rate is not None else float(c["frame_rate"]),
        }
        if not c["auto_exposure"]:
            result.update(ExposureTime=c["exposure_time"], AnalogueGain=c["analogue_gain"])
        if not c["auto_white_balance"]:
            result["ColourGains"] = (c["red_gain"], c["blue_gain"])
        crop = self._scaler_crop()
        if crop is not None:
            result["ScalerCrop"] = crop
        return result

    def _apply_controls(self) -> None:
        if self.camera is not None:
            frame_rate = None
            if self.recording and self.recording_settings:
                frame_rate = float(self.recording_settings["frame_rate"])
            self.camera.set_controls(self._camera_controls(frame_rate))

    def update_controls(self, values: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            stream_change = (
                values.get("resolution", self.controls["resolution"])
                != self.controls["resolution"]
                or values.get("frame_rate", self.controls["frame_rate"])
                != self.controls["frame_rate"]
            )
            if self.recording and stream_change:
                raise CameraBusyError("Resolution and frame rate cannot change while recording")
            restart = self.previewing and stream_change
            if restart:
                self.stop_preview()
            self.controls.update(values)
            if self.controls["zoom"] <= 1.0:
                self.controls.update(pan_x=0.0, pan_y=0.0)
            if self.connected and not self.mock and not restart:
                self._apply_controls()
                if {"zoom", "pan_x", "pan_y"} & values.keys():
                    log.info(
                        "Digital zoom updated: zoom=%.1f scaler_crop=%s",
                        self.controls["zoom"], self._scaler_crop(),
                    )
            if restart:
                self.start_preview()
            return dict(self.controls)

    def capture(self) -> str:
        with self.lock:
            if self.recording:
                raise CameraBusyError("Still capture is unavailable while recording")
            self.open()
            if not self.connected:
                raise RuntimeError(self.error or "Camera not connected")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"microscope_{stamp}.jpg"
            path = self.photo_dir / filename
            was_previewing = self.previewing
            if was_previewing:
                self.stop_preview()
            try:
                if self.mock:
                    image = self._mock_image((4056, 3040), "FULL RESOLUTION CAPTURE")
                    image.save(path, "JPEG", quality=95)
                else:
                    still = self.camera.create_still_configuration(
                        main={"size": RESOLUTIONS["full"], "format": "RGB888"},
                        buffer_count=1,
                    )
                    self.camera.configure(still)
                    self._refresh_scaler_crop_bounds()
                    self._apply_controls()
                    self.camera.start()
                    time.sleep(0.25)
                    self.camera.capture_file(str(path))
                    self.camera.stop()
                self._thumbnail(path)
                return filename
            finally:
                if was_previewing:
                    self.start_preview()

    def recording_status(self) -> dict[str, Any]:
        with self.lock:
            elapsed = (time.monotonic() - self.recording_started) if self.recording_started else 0.0
            return {
                "recording": self.recording,
                "elapsed_seconds": round(elapsed, 1),
                "filename": self.recording_name,
                "settings": self.recording_settings,
            }

    def start_recording(self, resolution: str, frame_rate: int) -> dict[str, Any]:
        with self.lock:
            if self.recording:
                raise CameraBusyError("A recording is already active")
            if resolution not in VIDEO_RESOLUTIONS or frame_rate not in VIDEO_FRAME_RATES:
                raise ValueError("Unsupported recording settings")
            self.open()
            if not self.connected:
                raise RuntimeError(self.error or "Camera not connected")
            if shutil.disk_usage(self.video_dir).free < self.min_free_bytes:
                raise LowDiskSpaceError("Not enough free disk space to start recording")

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            self.recording_name = f"microscope_video_{stamp}.mp4"
            path = self.video_dir / self.recording_name
            self.recording_settings = {"resolution": resolution, "frame_rate": frame_rate}
            self._preview_before_recording = self.previewing
            if self.previewing:
                self._stop_preview_unlocked()

            try:
                if self.mock:
                    path.write_bytes(b"mock microscope mp4\n")
                    self._mock_stop.clear()
                    self._mock_thread = threading.Thread(target=self._mock_frames, daemon=True)
                    self._mock_thread.start()
                else:
                    from picamera2.encoders import H264Encoder, MJPEGEncoder
                    from picamera2.outputs import FileOutput, PyavOutput

                    size = VIDEO_RESOLUTIONS[resolution]
                    config, lores = self._recording_config(size, frame_rate)
                    self.camera.configure(config)
                    self._refresh_scaler_crop_bounds()
                    applied_controls = self._camera_controls(float(frame_rate))
                    self.camera.set_controls(applied_controls)
                    self.encoder = MJPEGEncoder(bitrate=PREVIEW_MJPEG_BITRATE)
                    self._video_encoder = H264Encoder(bitrate=RECORDING_H264_BITRATE, repeat=True)
                    self.encoder.name = "lores"
                    self._video_encoder.name = "main"
                    self._video_output = PyavOutput(str(path))
                    effective_config = self.camera.camera_configuration()
                    log.info(
                        "Starting recording: main_size=%s lores_size=%s "
                        "main_format=YUV420 lores_format=YUV420 h264_bitrate=%d "
                        "mjpeg_bitrate=%d fps=%d scaler_crop=%s zoom=%.1f configuration=%s",
                        size, lores, RECORDING_H264_BITRATE, PREVIEW_MJPEG_BITRATE,
                        frame_rate, applied_controls.get("ScalerCrop"),
                        self.controls["zoom"], effective_config,
                    )
                    self.camera.start()
                    self.camera.start_encoder(self.encoder, FileOutput(self.output))
                    self.camera.start_encoder(self._video_encoder, self._video_output)
                self.recording_started = time.monotonic()
                self.recording = True
                self.previewing = True
                self.error = None
                return self.recording_status()
            except Exception as exc:
                if self.mock:
                    self._mock_stop.set()
                    if self._mock_thread and self._mock_thread is not threading.current_thread():
                        self._mock_thread.join(timeout=1)
                    self._mock_thread = None
                else:
                    for active_encoder in (self._video_encoder, self.encoder):
                        if active_encoder is not None:
                            try:
                                self.camera.stop_encoder(active_encoder)
                            except Exception:
                                pass
                    try:
                        self.camera.stop()
                    except Exception:
                        pass
                path.unlink(missing_ok=True)
                self.recording_name = None
                self.recording_settings = None
                self._video_encoder = None
                self._video_output = None
                self.error = f"Recording failed: {exc}"
                if self._preview_before_recording:
                    self.start_preview()
                self._preview_before_recording = False
                raise

    @staticmethod
    def _recording_preview_size(main_size: tuple[int, int]) -> tuple[int, int]:
        target_width, target_height = RECORDING_PREVIEW_SIZE
        if target_width <= main_size[0] and target_height <= main_size[1]:
            return RECORDING_PREVIEW_SIZE
        height = min(target_height, main_size[1])
        width = min(target_width, height * 4 // 3)
        return (width // 2 * 2, height // 2 * 2)

    def stop_recording(self) -> dict[str, Any]:
        with self.lock:
            if not self.recording:
                raise CameraBusyError("No recording is active")
            return self._stop_recording_unlocked()

    def _stop_recording_unlocked(self, restore_preview: bool = True) -> dict[str, Any]:
        name = self.recording_name
        settings = dict(self.recording_settings or {})
        elapsed = max(0.0, time.monotonic() - (self.recording_started or time.monotonic()))
        stop_error: Exception | None = None
        try:
            if self.mock:
                self._mock_stop.set()
                if self._mock_thread and self._mock_thread is not threading.current_thread():
                    self._mock_thread.join(timeout=1)
                self._mock_thread = None
                if name:
                    with (self.video_dir / name).open("ab") as output:
                        output.write(f"duration={elapsed:.3f}\n".encode())
            else:
                # Stop encoders before the camera so PyavOutput receives EOF and
                # atomically writes the MP4 trailer/index.
                if self._video_encoder is not None:
                    self.camera.stop_encoder(self._video_encoder)
                if self.encoder is not None:
                    self.camera.stop_encoder(self.encoder)
                self.camera.stop()
        except Exception as exc:
            stop_error = exc
            self.error = f"Could not finalize recording: {exc}"
            log.exception("Could not finalize recording")
        finally:
            self.recording = False
            self.previewing = False
            self.recording_started = None
            self._video_encoder = None
            self._video_output = None
            self.recording_name = None
            self.recording_settings = None
            with self.output.condition:
                self.output.frame = None
                self.output.condition.notify_all()

        if name:
            metadata = {"duration": round(elapsed, 3), **settings}
            (self.video_dir / f"{name}.json").write_text(json.dumps(metadata))
        if restore_preview and self._preview_before_recording:
            try:
                self.start_preview()
            except Exception as exc:
                self.error = f"Recording stopped, but preview restore failed: {exc}"
                log.exception("Could not restore preview after recording")
        self._preview_before_recording = False
        if stop_error:
            raise RuntimeError(self.error) from stop_error
        return {"recording": False, "filename": name, "duration": round(elapsed, 1)}

    def _thumbnail(self, path: Path) -> None:
        thumb_dir = self.photo_dir / ".thumbs"
        thumb_dir.mkdir(exist_ok=True)
        with Image.open(path) as image:
            image.thumbnail((480, 360))
            image.save(thumb_dir / path.name, "JPEG", quality=78, optimize=True)

    def _mock_image(self, size, label: str) -> Image.Image:
        image = Image.new("RGB", size, "#18201d")
        draw = ImageDraw.Draw(image)
        cx, cy = size[0] // 2, size[1] // 2
        radius = int(min(size) * .4)
        draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), fill="#d4d0af", outline="#7ca78e", width=max(4, size[0]//300))
        draw.text((40, 40), f"MICROSCOPE CAMERA — {label}\n{datetime.now():%Y-%m-%d %H:%M:%S}", fill="white")
        return image

    def _mock_frames(self) -> None:
        while not self._mock_stop.is_set():
            image = self._mock_image(self.preview_size, "PREVIEW")
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=75)
            self.output.write(buf.getvalue())
            self._mock_stop.wait(1 / self.controls["frame_rate"])
