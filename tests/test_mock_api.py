import importlib
import json
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from microscope_camera.camera import (
    CameraManager,
    PREVIEW_MJPEG_BITRATE,
    RECORDING_H264_BITRATE,
)


def load_app(monkeypatch, tmp_path):
    monkeypatch.setenv("MICROSCOPE_MOCK_CAMERA", "1")
    monkeypatch.setenv("MICROSCOPE_PHOTO_DIR", str(tmp_path / "photos"))
    monkeypatch.setenv("MICROSCOPE_VIDEO_DIR", str(tmp_path / "videos"))
    import microscope_camera.config
    import microscope_camera.main
    importlib.reload(microscope_camera.config)
    return importlib.reload(microscope_camera.main)


def session(client):
    assert client.get("/").status_code == 200
    return {"X-CSRF-Token": client.cookies["microscope_csrf"]}


def test_existing_features_and_recording_lifecycle(monkeypatch, tmp_path):
    module = load_app(monkeypatch, tmp_path)
    with TestClient(module.app) as client:
        headers = session(client)
        assert client.get("/api/status").json()["connected"] is True
        assert client.get("/api/system").status_code == 200
        assert client.post("/api/system/shutdown", headers=headers).status_code == 403
        assert client.post("/api/preview/start").status_code == 403
        assert client.post("/api/preview/start", headers=headers).status_code == 200

        started = client.post(
            "/api/recording/start", headers=headers,
            json={"resolution": "1080p", "frame_rate": 25},
        )
        assert started.status_code == 201
        name = started.json()["filename"]
        assert client.post(
            "/api/recording/start", headers=headers,
            json={"resolution": "720p", "frame_rate": 15},
        ).status_code == 409
        assert client.post("/api/capture", headers=headers).status_code == 409
        assert client.post("/api/preview/stop", headers=headers).status_code == 409
        updated = client.put("/api/controls", headers=headers, json={
            "auto_exposure": True, "exposure_time": 10000, "analogue_gain": 1,
            "auto_white_balance": True, "red_gain": 1, "blue_gain": 1,
            "brightness": 0, "contrast": 1,
            "zoom": 2, "pan_x": 0.2, "pan_y": -0.2,
            "resolution": "preview", "frame_rate": 15,
        })
        assert updated.status_code == 200
        assert module.camera.recording is True
        status_controls = client.get("/api/status").json()["controls"]
        assert status_controls["zoom"] == 2
        assert status_controls["pan_x"] == 0.2
        assert status_controls["pan_y"] == -0.2

        time.sleep(0.12)
        state = client.get("/api/recording/status").json()
        assert state["recording"] is True and state["elapsed_seconds"] > 0
        assert client.get("/api/videos").json() == []  # unfinished files stay hidden

        stopped = client.post("/api/recording/stop", headers=headers)
        assert stopped.status_code == 200
        assert stopped.json()["filename"] == name
        assert client.get("/api/recording/status").json()["recording"] is False
        videos = client.get("/api/videos").json()
        assert len(videos) == 1 and videos[0]["duration"] > 0
        assert client.get(f"/api/videos/{name}?download=true").status_code == 200
        assert client.delete(f"/api/videos/{name}", headers=headers).status_code == 204
        assert client.get("/api/videos").json() == []

        # Preserve and recheck the original still-image flow.
        captured = client.post("/api/capture", headers=headers)
        assert captured.status_code == 201
        photo = captured.json()["filename"]
        assert client.get(f"/api/thumbnails/{photo}").status_code == 200
        assert client.delete(f"/api/photos/{photo}", headers=headers).status_code == 204


def test_low_disk_rejection(monkeypatch, tmp_path):
    module = load_app(monkeypatch, tmp_path)
    with TestClient(module.app) as client:
        headers = session(client)
        module.camera.min_free_bytes = 2**63
        response = client.post(
            "/api/recording/start", headers=headers,
            json={"resolution": "720p", "frame_rate": 15},
        )
        assert response.status_code == 507
        assert module.camera.recording is False


def test_lifespan_finalizes_active_recording(monkeypatch, tmp_path):
    module = load_app(monkeypatch, tmp_path)
    with TestClient(module.app) as client:
        headers = session(client)
        response = client.post(
            "/api/recording/start", headers=headers,
            json={"resolution": "720p", "frame_rate": 30},
        )
        assert response.status_code == 201
        name = response.json()["filename"]
        time.sleep(0.05)
        # Leaving TestClient runs the FastAPI lifespan shutdown hook.
    assert module.camera.recording is False
    assert (tmp_path / "videos" / name).is_file()
    metadata = json.loads((tmp_path / "videos" / f"{name}.json").read_text())
    assert metadata["duration"] > 0


def test_manual_white_balance_controls(tmp_path):
    camera = CameraManager(tmp_path / "photos", tmp_path / "videos", mock=True)
    assert camera._camera_controls()["AwbEnable"] is True
    assert "ColourGains" not in camera._camera_controls()

    camera.controls.update(
        auto_white_balance=False, red_gain=1.24, blue_gain=0.86,
    )
    controls = camera._camera_controls()
    assert controls["AwbEnable"] is False
    assert controls["ColourGains"] == (1.24, 0.86)


def test_live_controls_do_not_restart_preview_but_stream_changes_do(tmp_path):
    class FakeCamera:
        def __init__(self):
            self.applied = []

        def set_controls(self, controls):
            self.applied.append(controls)

    class TrackingCameraManager(CameraManager):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.preview_stops = 0
            self.preview_starts = 0

        def stop_preview(self):
            self.preview_stops += 1
            self.previewing = False

        def start_preview(self):
            self.preview_starts += 1
            self.previewing = True

    manager = TrackingCameraManager(tmp_path / "photos", tmp_path / "videos")
    manager.camera = FakeCamera()
    manager.connected = True
    manager.previewing = True
    manager._scaler_crop_bounds = (0, 0, 4056, 3040)

    values = dict(manager.controls)
    values.update(
        auto_white_balance=False, red_gain=1.24, blue_gain=0.86,
        brightness=0.15, contrast=1.2, zoom=2.0, pan_x=0.25, pan_y=-0.25,
    )
    manager.update_controls(values)
    assert manager.previewing is True
    assert manager.preview_stops == 0
    assert manager.preview_starts == 0
    assert manager.camera.applied[-1]["ColourGains"] == (1.24, 0.86)
    assert manager.camera.applied[-1]["Brightness"] == 0.15
    assert manager.camera.applied[-1]["Contrast"] == 1.2
    assert manager.camera.applied[-1]["ScalerCrop"] is not None

    manager.update_controls({"resolution": "1080p"})
    assert manager.preview_stops == 1
    assert manager.preview_starts == 1

    manager.update_controls({"frame_rate": 30})
    assert manager.preview_stops == 2
    assert manager.preview_starts == 2


@pytest.mark.parametrize(("field", "value"), [
    ("red_gain", 0.49),
    ("red_gain", 3.01),
    ("blue_gain", 0.49),
    ("blue_gain", 3.01),
    ("zoom", 0.9),
    ("zoom", 4.1),
    ("pan_x", -1.1),
    ("pan_x", 1.1),
    ("pan_y", -1.1),
    ("pan_y", 1.1),
])
def test_control_range_validation(monkeypatch, tmp_path, field, value):
    module = load_app(monkeypatch, tmp_path)
    with TestClient(module.app) as client:
        headers = session(client)
        values = {
            "auto_exposure": True, "exposure_time": 10000, "analogue_gain": 1,
            "auto_white_balance": False, "red_gain": 1, "blue_gain": 1,
            "brightness": 0, "contrast": 1,
            "zoom": 1, "pan_x": 0, "pan_y": 0,
            "resolution": "preview", "frame_rate": 15,
        }
        values[field] = value
        assert client.put("/api/controls", headers=headers, json=values).status_code == 422


def test_preview_and_recording_preview_quality(tmp_path):
    class FakeCamera:
        def create_video_configuration(self, **configuration):
            return configuration

    manager = CameraManager(tmp_path / "photos", tmp_path / "videos")
    manager.camera = FakeCamera()
    preview = manager._preview_config()
    assert preview["main"] == {"size": (1024, 768), "format": "YUV420"}
    assert preview["buffer_count"] == 2
    assert PREVIEW_MJPEG_BITRATE == 20_000_000

    recording, lores = manager._recording_config((1920, 1080), 25)
    assert recording["main"] == {"size": (1920, 1080), "format": "YUV420"}
    assert recording["lores"] == {"size": (1024, 768), "format": "YUV420"}
    assert recording["buffer_count"] == 4
    assert lores == (1024, 768)

    recording_720p, lores_720p = manager._recording_config((1280, 720), 30)
    assert recording_720p["main"]["size"] == (1280, 720)
    assert recording_720p["lores"]["size"] == (960, 720)
    assert lores_720p == (960, 720)
    assert RECORDING_H264_BITRATE == 8_000_000


def test_scaler_crop_zoom_pan_and_center(tmp_path):
    manager = CameraManager(tmp_path / "photos", tmp_path / "videos", mock=True)
    manager._scaler_crop_bounds = (8, 12, 4056, 3040)
    assert manager._scaler_crop() == (8, 12, 4056, 3040)

    manager.controls.update(zoom=2.0, pan_x=0.0, pan_y=0.0)
    assert manager._scaler_crop() == (1022, 772, 2028, 1520)

    manager.controls.update(zoom=4.0, pan_x=1.0, pan_y=-1.0)
    x, y, width, height = manager._scaler_crop()
    base_x, base_y, base_width, base_height = manager._scaler_crop_bounds
    assert x >= base_x and y >= base_y
    assert x + width <= base_x + base_width
    assert y + height <= base_y + base_height

    manager.update_controls({"zoom": 1.0, "pan_x": 0.8, "pan_y": -0.8})
    assert manager.controls["pan_x"] == manager.controls["pan_y"] == 0.0
    assert manager._scaler_crop() == manager._scaler_crop_bounds


def test_zoom_updates_do_not_interrupt_recording(tmp_path):
    class FakeCamera:
        def __init__(self):
            self.applied = []

        def set_controls(self, controls):
            self.applied.append(controls)

    manager = CameraManager(tmp_path / "photos", tmp_path / "videos")
    manager.camera = FakeCamera()
    manager.connected = True
    manager.previewing = True
    manager.recording = True
    manager.recording_settings = {"resolution": "1080p", "frame_rate": 25}
    manager._scaler_crop_bounds = (0, 0, 4056, 3040)

    manager.update_controls({"zoom": 2.0, "pan_x": 0.2, "pan_y": -0.2})
    assert manager.recording is True
    assert manager.previewing is True
    assert manager.camera.applied[-1]["FrameRate"] == 25.0
    assert manager.camera.applied[-1]["ScalerCrop"] == manager._scaler_crop()


def test_open_does_not_read_scaler_crop_before_configuration(monkeypatch, tmp_path):
    class FakePicamera2:
        @property
        def camera_properties(self):
            raise AssertionError("camera properties read before configure")

    module = types.ModuleType("picamera2")
    module.Picamera2 = FakePicamera2
    monkeypatch.setitem(sys.modules, "picamera2", module)

    manager = CameraManager(tmp_path / "photos", tmp_path / "videos")
    manager.open()
    assert manager.connected is True
    assert manager._scaler_crop_bounds is None


def install_fake_picamera_modules(monkeypatch):
    class FakeEncoder:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.name = None

    class FakeOutput:
        def __init__(self, destination):
            self.destination = destination

    encoders = types.ModuleType("picamera2.encoders")
    encoders.MJPEGEncoder = FakeEncoder
    encoders.H264Encoder = FakeEncoder
    outputs = types.ModuleType("picamera2.outputs")
    outputs.FileOutput = FakeOutput
    outputs.PyavOutput = FakeOutput
    monkeypatch.setitem(sys.modules, "picamera2.encoders", encoders)
    monkeypatch.setitem(sys.modules, "picamera2.outputs", outputs)


class ConfiguringFakeCamera:
    def __init__(self):
        self.events = []
        self._properties = {"ScalerCropMaximum": (0, 0, 0, 0)}
        self.configuration = None
        self.applied = []

    @property
    def camera_properties(self):
        self.events.append("properties")
        return self._properties

    def create_video_configuration(self, **configuration):
        return configuration

    def create_still_configuration(self, **configuration):
        return configuration

    def configure(self, configuration):
        self.events.append("configure")
        self.configuration = configuration
        width, height = configuration["main"]["size"]
        self._properties = {"ScalerCropMaximum": (4, 6, width * 2, height * 2)}

    def set_controls(self, controls):
        self.events.append("set_controls")
        self.applied.append(controls)

    def camera_configuration(self):
        return self.configuration

    def start_recording(self, encoder, output):
        self.events.append("start_recording")

    def stop_recording(self):
        self.events.append("stop_recording")

    def start(self):
        self.events.append("start")

    def start_encoder(self, encoder, output):
        self.events.append("start_encoder")

    def capture_file(self, path):
        self.events.append("capture_file")

    def stop(self):
        self.events.append("stop")


def test_preview_refreshes_crop_after_configure_before_controls(monkeypatch, tmp_path):
    install_fake_picamera_modules(monkeypatch)
    manager = CameraManager(tmp_path / "photos", tmp_path / "videos")
    manager.camera = ConfiguringFakeCamera()
    manager.connected = True
    manager.controls["zoom"] = 2.0

    manager.start_preview()

    assert manager.camera.events[:3] == ["configure", "properties", "set_controls"]
    assert manager._scaler_crop_bounds == (4, 6, 2048, 1536)
    assert manager.camera.applied[-1]["ScalerCrop"] == (516, 390, 1024, 768)


def test_recording_and_still_refresh_crop_for_each_configuration(monkeypatch, tmp_path):
    install_fake_picamera_modules(monkeypatch)

    recording = CameraManager(tmp_path / "photos", tmp_path / "videos")
    recording.camera = ConfiguringFakeCamera()
    recording.connected = True
    recording.controls["zoom"] = 2.0
    recording.start_preview()
    assert recording._scaler_crop_bounds == (4, 6, 2048, 1536)
    recording.camera.events.clear()
    recording.start_recording("1080p", 25)
    assert recording._scaler_crop_bounds == (4, 6, 3840, 2160)
    assert recording.camera.events.index("configure") < recording.camera.events.index("properties")
    assert recording.camera.events.index("properties") < recording.camera.events.index("set_controls")

    still = CameraManager(tmp_path / "still-photos", tmp_path / "still-videos")
    still.camera = ConfiguringFakeCamera()
    still.connected = True
    still.controls["zoom"] = 2.0
    still._thumbnail = lambda path: None
    still.capture()
    assert still._scaler_crop_bounds == (4, 6, 8112, 6080)
    assert still.camera.events[:3] == ["configure", "properties", "set_controls"]
