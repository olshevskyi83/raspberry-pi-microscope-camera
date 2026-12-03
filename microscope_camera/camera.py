from __future__ import annotations

import io
import logging
import json
import math
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance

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
DEFAULT_CONTROLS = {
    "auto_exposure": True, "exposure_time": 10000, "analogue_gain": 1.0,
    "auto_white_balance": True, "red_gain": 1.0, "blue_gain": 1.0,
    "brightness": 0.0, "contrast": 1.0,
    "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
    "resolution": "preview", "frame_rate": 15,
}


class CameraBusyError(RuntimeError):
    pass


class LowDiskSpaceError(RuntimeError):
    pass


class WhiteBalanceError(RuntimeError):
    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


class StaleControlUpdateError(ValueError):
    """A browser control request arrived after a newer request from that client."""


class FrameBuffer(io.BufferedIOBase):
    """Latest-frame buffer: slow clients never build an unbounded queue."""

    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.sequence = 0
        self.updated_at = 0.0
        self.condition = threading.Condition()

    def write(self, data: bytes) -> int:
        with self.condition:
            self.frame = bytes(data)
            self.sequence += 1
            self.updated_at = time.monotonic()
            self.condition.notify_all()
        return len(data)


class CameraManager:
    """The only owner of Picamera2 and all camera reconfiguration."""

    def __init__(self, photo_dir: Path, video_dir: Path, mock: bool = False,
                 preview_size=(1024, 768), min_free_bytes: int = 256 * 1024 * 1024,
                 settings_path: Path | None = None) -> None:
        self.photo_dir = photo_dir
        self.video_dir = video_dir
        self.settings_path = settings_path or photo_dir.parent / "camera-settings.json"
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
        self.controls = dict(DEFAULT_CONTROLS)
        self.white_balance_mode = "auto"
        self.mock_colour_gains = (1.42, 1.18)
        self.mock_exposure_metadata = {"ExposureTime": 12500, "AnalogueGain": 1.5}
        self.mock_control_history: list[dict[str, Any]] = []
        self._client_control_revisions: dict[str, int] = {}
        self._control_request_id: str | None = None
        self._control_write_state = "not applied"
        self._control_write_started = 0.0
        self._control_expected: dict[str, Any] = {}
        self._control_trace_remaining = 0
        self._last_control_trace_timestamp: Any = None
        self._load_settings()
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

    def start_preview(self, request_id: str | None = None) -> None:
        with self.lock:
            self.open()
            if not self.connected:
                raise RuntimeError(self.error or "Camera not connected")
            if self.previewing:
                return
            if self.mock:
                self.mock_control_history.append(self._camera_controls())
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
                self._set_camera_controls(applied_controls)
                self._record_control_write(
                    request_id or f"preview-start-{time.time_ns()}",
                    applied_controls, self._expected_active_controls(),
                )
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

    def control_state(self) -> dict[str, Any]:
        # Status polling reads Picamera2 metadata and the requested settings as
        # one snapshot. Never let it observe the middle of a control transaction.
        with self.lock:
            return self._control_state_unlocked()

    def _control_state_unlocked(self) -> dict[str, Any]:
        red_range, blue_range = self._colour_gain_ranges()
        state = {
            **self.controls,
            "white_balance_mode": self.white_balance_mode,
            "white_balance_applied_mode": self._applied_white_balance_mode(),
            "red_gain_range": red_range,
            "blue_gain_range": blue_range,
            "exposure_time_range": self._exposure_time_range(),
            "analogue_gain_range": self._control_range("AnalogueGain", (1, 16, 1))[:2],
            "brightness_range": self._control_range("Brightness", (-1, 1, 0))[:2],
            "contrast_range": self._control_range("Contrast", (0, 32, 1))[:2],
            "camera_active": self.connected and (self.previewing or self.recording),
            "control_request_id": self._control_request_id,
            "control_write_state": self._control_write_state,
            "control_expected_metadata": list(self._control_expected),
        }
        metadata = self._current_metadata()
        exposure = self._valid_exposure(metadata.get("ExposureTime")) if metadata else None
        gain = self._valid_analogue_gain(metadata.get("AnalogueGain")) if metadata else None
        state["actual_exposure_time"] = exposure
        state["actual_analogue_gain"] = gain
        state["actual_frame_duration"] = self._valid_exposure(metadata.get("FrameDuration")) if metadata else None
        state["metadata_timestamp"] = metadata.get("SensorTimestamp") if metadata else None
        colour_gains = metadata.get("ColourGains") if metadata else None
        if isinstance(colour_gains, (tuple, list)) and len(colour_gains) == 2:
            actual_red = self._valid_gain(colour_gains[0])
            actual_blue = self._valid_gain(colour_gains[1])
            if actual_red is not None and actual_blue is not None:
                state["actual_red_gain"] = actual_red
                state["actual_blue_gain"] = actual_blue
                self._observe_control_metadata(metadata)
                return state
        state["actual_red_gain"] = None
        state["actual_blue_gain"] = None
        self._observe_control_metadata(metadata)
        return state

    def _observe_control_metadata(self, metadata: dict[str, Any] | None) -> None:
        """Correlate a submitted control write with its first matching frame."""
        if not metadata:
            return
        actual = {
            "ExposureTime": self._valid_exposure(metadata.get("ExposureTime")),
            "AnalogueGain": self._valid_analogue_gain(metadata.get("AnalogueGain")),
            "ColourGains": None,
        }
        raw_gains = metadata.get("ColourGains")
        if isinstance(raw_gains, (list, tuple)) and len(raw_gains) == 2:
            actual["ColourGains"] = tuple(self._valid_gain(value) for value in raw_gains)
        timestamp = metadata.get("SensorTimestamp")
        if (self._control_trace_remaining and timestamp is not None
                and timestamp != self._last_control_trace_timestamp):
            self._last_control_trace_timestamp = timestamp
            self._control_trace_remaining -= 1
            log.info(
                "camera_control_metadata request_id=%s write_state=%s metadata_timestamp=%s metadata=%s",
                self._control_request_id, self._control_write_state, timestamp, actual,
            )
        if self._control_write_state not in {"pending", "unverified"}:
            return
        matches = True
        for name, requested in self._control_expected.items():
            measured = actual.get(name)
            if name == "ColourGains":
                matches = (isinstance(measured, (list, tuple)) and len(measured) == 2
                           and all(value is not None for value in measured)
                           and all(abs(float(a) - float(b)) <= 0.02 for a, b in zip(measured, requested)))
            elif name == "ExposureTime":
                matches = measured is not None and abs(measured - requested) <= max(100, requested * 0.01)
            elif name == "AnalogueGain":
                matches = measured is not None and abs(measured - requested) <= 0.02
            if not matches:
                break
        if matches and self._control_expected:
            self._control_write_state = "verified"
            log.info(
                "camera_control_verified request_id=%s requested=%s metadata=%s",
                self._control_request_id, self._control_expected, actual,
            )
        elif time.monotonic() - self._control_write_started > 2.0:
            self._control_write_state = "unverified"
            log.error(
                "camera_control_unverified request_id=%s requested=%s metadata=%s",
                self._control_request_id, self._control_expected, actual,
            )

    def _applied_white_balance_mode(self) -> str | None:
        """Return a mode only when the camera exposes an authoritative readback.

        Picamera2's ``controls`` object is the persistent request-control set,
        not an acknowledgement from the sensor. Capture metadata reports gains
        but does not report whether AWB is enabled, so a real camera's applied
        mode must remain unknown instead of echoing the requested mode.
        """
        if not self.connected:
            return None
        if self.mock:
            return self.white_balance_mode
        return None

    def _colour_gain_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        fallback = ((0.01, 32.0), (0.01, 32.0))
        camera_controls = getattr(self.camera, "camera_controls", {}) or {}
        control_range = camera_controls.get("ColourGains")
        if not isinstance(control_range, (tuple, list)) or len(control_range) < 2:
            return fallback
        minimum, maximum = control_range[0], control_range[1]
        if isinstance(minimum, (tuple, list)) and isinstance(maximum, (tuple, list)):
            if len(minimum) == 2 and len(maximum) == 2:
                try:
                    return (
                        (max(0.01, float(minimum[0])), float(maximum[0])),
                        (max(0.01, float(minimum[1])), float(maximum[1])),
                    )
                except (TypeError, ValueError, OverflowError):
                    return fallback
        try:
            low, high = max(0.01, float(minimum)), float(maximum)
            return ((low, high), (low, high))
        except (TypeError, ValueError, OverflowError):
            return fallback

    def _control_range(self, name: str, fallback: tuple[float, float, float]):
        controls = getattr(self.camera, "camera_controls", {}) or {}
        value = controls.get(name)
        if isinstance(value, (tuple, list)) and len(value) >= 3:
            try:
                minimum, maximum, default = (float(item) for item in value[:3])
                if all(math.isfinite(item) for item in (minimum, maximum, default)) and minimum <= maximum:
                    return minimum, maximum, default
            except (TypeError, ValueError):
                pass
        return fallback

    def _exposure_time_range(self, frame_rate: float | None = None) -> tuple[int, int]:
        """Return the camera's ExposureTime range capped by its frame duration."""
        sensor_min, sensor_max, _ = self._control_range(
            "ExposureTime", (100, 200000, 10000),
        )
        fps = float(frame_rate if frame_rate is not None else self.controls["frame_rate"])
        if not math.isfinite(fps) or fps <= 0:
            fps = 15.0
        frame_duration_max = math.floor(1_000_000 / fps)
        maximum = max(1, min(int(sensor_max), frame_duration_max))
        minimum = min(maximum, max(1, int(sensor_min)))
        return minimum, maximum

    def _current_metadata(self) -> dict[str, Any] | None:
        if not self.previewing:
            return None
        with self.output.condition:
            sequence = self.output.sequence
            updated_at = self.output.updated_at
        max_age = max(2.0, 3.0 / max(1, int(self.controls["frame_rate"])))
        if sequence < 1 or time.monotonic() - updated_at > max_age:
            return None
        if self.mock:
            metadata = dict(self.mock_exposure_metadata)
            if self.controls["auto_white_balance"]:
                metadata["ColourGains"] = self.mock_colour_gains
            else:
                metadata["ColourGains"] = (self.controls["red_gain"], self.controls["blue_gain"])
            if not self.controls["auto_exposure"]:
                metadata.update(
                    ExposureTime=self.controls["exposure_time"],
                    AnalogueGain=self.controls["analogue_gain"],
                )
            return metadata
        if self.camera is None:
            return None
        try:
            metadata = self.camera.capture_metadata()
            return metadata if isinstance(metadata, dict) else None
        except Exception:
            log.debug("Could not read current camera metadata", exc_info=True)
            return None

    @staticmethod
    def _valid_exposure(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number) or number <= 0 or int(number) != number:
            return None
        return int(number)

    @staticmethod
    def _valid_analogue_gain(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number) or number < 1 or number > 32:
            return None
        return number

    def _white_balance_snapshot(self) -> tuple[str, bool, float, float]:
        return (
            self.white_balance_mode,
            self.controls["auto_white_balance"],
            self.controls["red_gain"],
            self.controls["blue_gain"],
        )

    def _restore_white_balance_snapshot(self, snapshot: tuple[str, bool, float, float]) -> None:
        mode, auto, red, blue = snapshot
        self.white_balance_mode = mode
        self.controls.update(auto_white_balance=auto, red_gain=red, blue_gain=blue)
        if self.camera is not None and self.previewing and not self.mock:
            try:
                self._apply_controls()
            except Exception:
                log.exception("Could not restore white balance controls after a failed update")

    @staticmethod
    def _valid_gain(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            gain = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(gain) or gain <= 0 or gain > 32:
            return None
        return gain

    def _load_settings(self) -> None:
        try:
            data = json.loads(self.settings_path.read_text())
            if not isinstance(data, dict) or data.get("version") not in {1, 2, 3}:
                return
            mode = data.get("white_balance_mode")
            red = self._valid_gain(data.get("red_gain"))
            blue = self._valid_gain(data.get("blue_gain"))
            if mode not in {"auto", "manual", "locked"} or red is None or blue is None:
                return
            self.white_balance_mode = mode
            self.controls.update(
                auto_white_balance=(mode == "auto"), red_gain=red, blue_gain=blue,
            )
            if data.get("version") in {2, 3}:
                exposure = self._valid_exposure(data.get("exposure_time"))
                gain = self._valid_analogue_gain(data.get("analogue_gain"))
                if exposure is not None and gain is not None:
                    self.controls.update(exposure_time=exposure, analogue_gain=gain)
                if data.get("version") == 3:
                    auto_exposure = data.get("auto_exposure")
                    if isinstance(auto_exposure, bool):
                        self.controls["auto_exposure"] = auto_exposure
                else:
                    # Migrate the former lock/manual mode to the actual toggle state.
                    mode = data.get("exposure_mode", "auto")
                    if mode in {"auto", "manual", "locked"}:
                        self.controls["auto_exposure"] = mode == "auto"
            minimum, maximum = self._exposure_time_range()
            self.controls["exposure_time"] = min(
                maximum, max(minimum, self.controls["exposure_time"]),
            )
        except (OSError, ValueError, TypeError):
            # A missing or damaged file must never prevent camera startup.
            return

    def _save_settings(self) -> None:
        payload = {
            "version": 3,
            "white_balance_mode": self.white_balance_mode,
            "red_gain": self.controls["red_gain"],
            "blue_gain": self.controls["blue_gain"],
            "auto_exposure": self.controls["auto_exposure"],
            "exposure_time": self.controls["exposure_time"],
            "analogue_gain": self.controls["analogue_gain"],
        }
        temporary = self.settings_path.with_name(self.settings_path.name + ".tmp")
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
            os.replace(temporary, self.settings_path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise WhiteBalanceError(f"Could not save camera settings: {exc}", 503) from exc

    def _read_colour_gains(self) -> tuple[float, float]:
        if not self.previewing:
            raise WhiteBalanceError("Start live preview before locking white balance.", 409)
        if self.mock:
            metadata = {"ColourGains": self.mock_colour_gains}
        else:
            if self.camera is None:
                raise WhiteBalanceError("The camera is unavailable; white balance was not changed.")
            try:
                metadata = self.camera.capture_metadata()
            except Exception as exc:
                raise WhiteBalanceError(
                    f"Could not read camera white balance metadata: {exc}. White balance remains automatic."
                ) from exc
        raw = metadata.get("ColourGains") if isinstance(metadata, dict) else None
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise WhiteBalanceError(
                "Camera metadata does not contain valid ColourGains; white balance remains automatic."
            )
        red, blue = (self._valid_gain(value) for value in raw)
        if red is None or blue is None:
            raise WhiteBalanceError(
                "Camera metadata contains invalid ColourGains; white balance remains automatic."
            )
        red_range, blue_range = self._colour_gain_ranges()
        if not red_range[0] <= red <= red_range[1] or not blue_range[0] <= blue <= blue_range[1]:
            raise WhiteBalanceError(
                "Camera metadata ColourGains are outside the supported control range; white balance remains automatic."
            )
        return red, blue

    def lock_white_balance(self, request_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if not self.controls["auto_white_balance"]:
                raise WhiteBalanceError("Automatic white balance is already off.", 409)
            red, blue = self._read_colour_gains()
            snapshot = self._white_balance_snapshot()
            try:
                controls = {"AwbEnable": False, "ColourGains": (red, blue)}
                if self.mock:
                    self.mock_control_history.append(controls)
                elif self.camera is not None:
                    # Picamera2 applies both controls together on the same request.
                    self._set_camera_controls(controls)
                else:
                    raise WhiteBalanceError("The camera is unavailable; white balance was not changed.")
                self.controls.update(auto_white_balance=False, red_gain=red, blue_gain=blue)
                self.white_balance_mode = "locked"
                self._save_settings()
                self._record_control_write(
                    request_id or f"wb-lock-{time.time_ns()}",
                    {"AwbEnable": False, "ColourGains": (red, blue)},
                    {"ColourGains": (red, blue)},
                )
            except Exception:
                self._restore_white_balance_snapshot(snapshot)
                self._control_request_id = request_id
                self._control_write_state = "failed"
                self._control_expected = {}
                raise
            return self.control_state()

    def unlock_white_balance(self, request_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            snapshot = self._white_balance_snapshot()
            try:
                if self.mock:
                    self.mock_control_history.append({"AwbEnable": True})
                elif self.camera is not None:
                    self._set_camera_controls({"AwbEnable": True})
                else:
                    raise WhiteBalanceError("The camera is unavailable; white balance was not changed.")
                self.controls["auto_white_balance"] = True
                self.white_balance_mode = "auto"
                self._save_settings()
                self._record_control_write(
                    request_id or f"wb-unlock-{time.time_ns()}", {"AwbEnable": True}, {},
                )
            except Exception:
                self._restore_white_balance_snapshot(snapshot)
                self._control_request_id = request_id
                self._control_write_state = "failed"
                self._control_expected = {}
                raise
            return self.control_state()

    def _record_control_write(self, request_id: str, applied: dict[str, Any],
                              expected: dict[str, Any]) -> None:
        self._control_request_id = request_id
        self._control_write_state = "pending" if expected else "submitted_unverified"
        self._control_write_started = time.monotonic()
        self._control_expected = dict(expected)
        self._control_trace_remaining = 4
        self._last_control_trace_timestamp = None
        log.info(
            "camera_control_submitted request_id=%s applied=%s expected_metadata=%s",
            request_id, applied, expected,
        )

    def _apply_controls(self, request_id: str | None = None,
                        expected_metadata: dict[str, Any] | None = None) -> None:
        if self.camera is not None:
            frame_rate = None
            if self.recording and self.recording_settings:
                frame_rate = float(self.recording_settings["frame_rate"])
            controls = self._camera_controls(frame_rate)
            trace_id = request_id or f"internal-{time.time_ns()}"
            try:
                self._set_camera_controls(controls)
            except Exception:
                self._control_request_id = trace_id
                self._control_write_state = "failed"
                log.exception(
                    "camera_control_write_failed request_id=%s applied=%s", trace_id, controls,
                )
                raise
            expected = self._expected_active_controls() if expected_metadata is None else expected_metadata
            self._record_control_write(trace_id, controls, expected)

    def _set_camera_controls(self, controls: dict[str, Any]) -> None:
        """Apply controls and clear remembered manual overrides in automatic modes.

        Picamera2's Controls.set_controls() accumulates keys in its internal control
        set. Omitting ColourGains, ExposureTime, or AnalogueGain from a later call
        therefore does not remove previously set manual overrides from requests.
        Update its control snapshot under the same lock used when requests are built,
        and discard the relevant keys when AWB or AE is enabled.
        """
        if self.camera is None:
            return
        if controls.get("AwbEnable") is True or controls.get("AeEnable") is True:
            camera_controls = getattr(self.camera, "controls", None)
            control_names = getattr(camera_controls, "_controls", None)
            if camera_controls is not None and isinstance(control_names, set):
                # Picamera2 has no public API for unsetting a control. Its context
                # manager synchronizes this edit with request construction.
                with camera_controls:
                    for name, value in controls.items():
                        setattr(camera_controls, name, value)
                    if controls.get("AwbEnable") is True:
                        control_names.discard("ColourGains")
                        camera_controls.__dict__.pop("ColourGains", None)
                    if controls.get("AeEnable") is True:
                        for name in ("ExposureTime", "AnalogueGain"):
                            control_names.discard(name)
                            camera_controls.__dict__.pop(name, None)
                return
        self.camera.set_controls(controls)

    def update_controls(self, values: dict[str, Any], *, client_id: str | None = None,
                        revision: int | None = None, request_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            if not self.connected and not self.mock:
                raise RuntimeError("The camera is unavailable; these settings were not applied.")
            if client_id and revision is not None:
                latest = self._client_control_revisions.get(client_id, -1)
                if revision <= latest:
                    log.warning(
                        "camera_control_stale request_id=%s client_id=%s revision=%d latest=%d",
                        request_id, client_id, revision, latest,
                    )
                    raise StaleControlUpdateError("This control update is stale; the newer settings were kept.")
            # While a mode stays automatic, sliders display live metadata. Never let
            # those display-only readings replace the last saved manual settings.
            applied_values = dict(values)
            if (applied_values.get("auto_exposure", self.controls["auto_exposure"])
                    and self.controls["auto_exposure"]):
                applied_values.pop("exposure_time", None)
                applied_values.pop("analogue_gain", None)
            if (applied_values.get("auto_white_balance", self.controls["auto_white_balance"])
                    and self.controls["auto_white_balance"]):
                applied_values.pop("red_gain", None)
                applied_values.pop("blue_gain", None)
            target_frame_rate = applied_values.get("frame_rate", self.controls["frame_rate"])
            frame_rate_changed = target_frame_rate != self.controls["frame_rate"]
            target_auto_exposure = applied_values.get("auto_exposure", self.controls["auto_exposure"])
            if not target_auto_exposure and frame_rate_changed and "exposure_time" not in applied_values:
                applied_values["exposure_time"] = self.controls["exposure_time"]
            if not target_auto_exposure and "exposure_time" in applied_values:
                exposure_minimum, exposure_maximum = self._exposure_time_range(target_frame_rate)
                requested_exposure = float(applied_values["exposure_time"])
                # If only the frame rate made the previous manual value invalid,
                # clamp the stored value to the new effective limit. Explicit slider
                # requests outside the range are rejected below with a clear error.
                if (requested_exposure > exposure_maximum
                        and requested_exposure == self.controls["exposure_time"]):
                    applied_values["exposure_time"] = exposure_maximum
            old_controls = dict(self.controls)
            old_wb = self._white_balance_snapshot()
            wb_values_changed = any(
                key in applied_values and applied_values[key] != self.controls[key]
                for key in ("auto_white_balance", "red_gain", "blue_gain")
            )
            exposure_values_changed = any(
                key in applied_values and applied_values[key] != self.controls[key]
                for key in ("exposure_time", "analogue_gain")
            )
            exposure_settings_changed = (
                ("auto_exposure" in applied_values and applied_values["auto_exposure"] != self.controls["auto_exposure"])
                or exposure_values_changed
            )
            stream_change = (
                applied_values.get("resolution", self.controls["resolution"])
                != self.controls["resolution"]
                or applied_values.get("frame_rate", self.controls["frame_rate"])
                != self.controls["frame_rate"]
            )
            if self.recording and stream_change:
                raise CameraBusyError("Resolution and frame rate cannot change while recording")
            if not applied_values.get("auto_exposure", self.controls["auto_exposure"]):
                if "exposure_time" in applied_values:
                    minimum, maximum = self._exposure_time_range(target_frame_rate)
                    if not minimum <= float(applied_values["exposure_time"]) <= maximum:
                        raise ValueError(
                            f"Exposure time must be between {minimum} and {maximum} µs at {float(target_frame_rate):g} FPS."
                        )
                if "analogue_gain" in applied_values:
                    minimum, maximum, _ = self._control_range("AnalogueGain", (1, 16, 1))
                    if not minimum <= float(applied_values["analogue_gain"]) <= maximum:
                        raise ValueError(
                            f"Analogue gain must be between {minimum:g} and {maximum:g} for this camera."
                        )
            if not applied_values.get("auto_white_balance", self.controls["auto_white_balance"]):
                red_range, blue_range = self._colour_gain_ranges()
                for key, limits in (("red_gain", red_range), ("blue_gain", blue_range)):
                    if key in applied_values and not limits[0] <= float(applied_values[key]) <= limits[1]:
                        raise ValueError(
                            f"{key.replace('_', ' ').capitalize()} must be between {limits[0]:g} and {limits[1]:g} for this camera."
                        )
            for key, name, fallback in (
                ("brightness", "Brightness", (-1, 1, 0)),
                ("contrast", "Contrast", (0, 32, 1)),
            ):
                if key in applied_values:
                    minimum, maximum, _ = self._control_range(name, fallback)
                    if not minimum <= float(applied_values[key]) <= maximum:
                        raise ValueError(
                            f"{key.capitalize()} must be between {minimum:g} and {maximum:g} for this camera."
                        )
            restart = self.previewing and stream_change
            if restart:
                self.stop_preview()
            self.controls.update(applied_values)
            if self.controls["auto_white_balance"]:
                self.white_balance_mode = "auto"
            elif (applied_values.get("auto_white_balance") is True
                  or old_wb[1] != self.controls["auto_white_balance"]
                  or ((applied_values.get("red_gain") != old_wb[2] or applied_values.get("blue_gain") != old_wb[3])
                      and wb_values_changed)):
                self.white_balance_mode = "manual"
            if self.controls["zoom"] <= 1.0:
                self.controls.update(pan_x=0.0, pan_y=0.0)
            trace_id = request_id or f"control-{time.time_ns()}"
            expected_metadata: dict[str, Any] = {}
            exposure_request_changed = (
                ("auto_exposure" in applied_values and applied_values["auto_exposure"] != old_controls["auto_exposure"])
                or any(key in applied_values and applied_values[key] != old_controls[key]
                       for key in ("exposure_time", "analogue_gain"))
            )
            white_balance_request_changed = (
                ("auto_white_balance" in applied_values and applied_values["auto_white_balance"] != old_controls["auto_white_balance"])
                or any(key in applied_values and applied_values[key] != old_controls[key]
                       for key in ("red_gain", "blue_gain"))
            )
            if exposure_request_changed and not self.controls["auto_exposure"]:
                expected_metadata.update(
                    ExposureTime=self.controls["exposure_time"],
                    AnalogueGain=self.controls["analogue_gain"],
                )
            if white_balance_request_changed and not self.controls["auto_white_balance"]:
                expected_metadata["ColourGains"] = (self.controls["red_gain"], self.controls["blue_gain"])
            if self.connected and not restart:
                try:
                    if self.mock:
                        self.mock_control_history.append(self._camera_controls())
                        self._record_control_write(
                            trace_id, self._camera_controls(), expected_metadata,
                        )
                    else:
                        self._apply_controls(trace_id, expected_metadata)
                except Exception:
                    self.controls = old_controls
                    self.white_balance_mode = old_wb[0]
                    try:
                        if self.mock:
                            self.mock_control_history.append(self._camera_controls())
                        else:
                            self._apply_controls(f"rollback-{trace_id}")
                    except Exception:
                        log.exception("Could not restore camera controls after failed request_id=%s", trace_id)
                    self._control_request_id = trace_id
                    self._control_write_state = "failed"
                    self._control_expected = {}
                    log.error("camera_control_transaction_failed request_id=%s", trace_id)
                    raise
                if {"zoom", "pan_x", "pan_y"} & applied_values.keys():
                    log.info(
                        "Digital zoom updated: zoom=%.1f scaler_crop=%s",
                        self.controls["zoom"], self._scaler_crop(),
                    )
            if restart:
                try:
                    self.start_preview()
                    self._record_control_write(
                        trace_id, self._camera_controls(), self._expected_active_controls(),
                    )
                except Exception:
                    self.controls = old_controls
                    self.white_balance_mode = old_wb[0]
                    try:
                        if not self.previewing:
                            self.start_preview()
                    except Exception:
                        log.exception("Could not restore preview after failed request_id=%s", trace_id)
                    self._control_request_id = trace_id
                    self._control_write_state = "failed"
                    self._control_expected = {}
                    log.error("camera_control_transaction_failed request_id=%s", trace_id)
                    raise
            if wb_values_changed or exposure_settings_changed:
                try:
                    self._save_settings()
                except WhiteBalanceError:
                    self.controls = old_controls
                    self._restore_white_balance_snapshot(old_wb)
                    self._control_request_id = trace_id
                    self._control_write_state = "failed"
                    self._control_expected = {}
                    raise
            if client_id and revision is not None:
                self._client_control_revisions[client_id] = revision
            log.info(
                "camera_control_request_complete request_id=%s revision=%s requested=%s write_state=%s",
                trace_id, revision, applied_values, self._control_write_state,
            )
            return self.control_state()

    def reset_controls(self) -> dict[str, Any]:
        with self.lock:
            if self.recording:
                raise CameraBusyError("Stop recording before resetting camera controls")
            state = self.update_controls(dict(DEFAULT_CONTROLS))
            # Persist the automatic modes and manual fallback values, even if they
            # already matched and update_controls had no settings to save.
            self._save_settings()
            self.white_balance_mode = "auto"
            return state

    def _expected_active_controls(self) -> dict[str, Any]:
        expected: dict[str, Any] = {}
        if not self.controls["auto_exposure"]:
            expected.update(ExposureTime=self.controls["exposure_time"], AnalogueGain=self.controls["analogue_gain"])
        if not self.controls["auto_white_balance"]:
            expected["ColourGains"] = (self.controls["red_gain"], self.controls["blue_gain"])
        return expected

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
                    image = self._mock_adjust_image(image)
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
                    # A still capture switches sensor modes. Reconfiguring the same
                    # Picamera2 object back to video can leave ISP controls (notably
                    # Brightness and Contrast) ineffective even though writes succeed.
                    # Reopen the camera before restoring preview; a service restart
                    # restores these controls for the same reason.
                    if not self.mock:
                        self.camera.close()
                        self.camera = None
                        self.encoder = None
                        self.connected = False
                        self._scaler_crop_bounds = None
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
                    self._set_camera_controls(applied_controls)
                    self._record_control_write(
                        f"recording-start-{time.time_ns()}",
                        applied_controls, self._expected_active_controls(),
                    )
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

    def _mock_adjust_image(self, image: Image.Image) -> Image.Image:
        exposure = (self.mock_exposure_metadata["ExposureTime"] if self.controls["auto_exposure"]
                    else self.controls["exposure_time"])
        gain = (self.mock_exposure_metadata["AnalogueGain"] if self.controls["auto_exposure"]
                else self.controls["analogue_gain"])
        factor = max(0.05, min(4.0, exposure * gain / 18750.0))
        image = ImageEnhance.Brightness(image).enhance(factor)
        red_gain, blue_gain = (
            self.mock_colour_gains if self.controls["auto_white_balance"]
            else (self.controls["red_gain"], self.controls["blue_gain"])
        )
        red_factor = max(0.05, min(8.0, red_gain / self.mock_colour_gains[0]))
        blue_factor = max(0.05, min(8.0, blue_gain / self.mock_colour_gains[1]))
        red, green, blue = image.split()
        red = red.point(lambda value: min(255, int(value * red_factor)))
        blue = blue.point(lambda value: min(255, int(value * blue_factor)))
        return Image.merge("RGB", (red, green, blue))

    def _mock_frames(self) -> None:
        while not self._mock_stop.is_set():
            image = self._mock_adjust_image(self._mock_image(self.preview_size, "PREVIEW"))
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=75)
            self.output.write(buf.getvalue())
            self._mock_stop.wait(1 / self.controls["frame_rate"])
