from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    photo_dir: Path = Path(os.getenv("MICROSCOPE_PHOTO_DIR", "./data/photos"))
    video_dir: Path = Path(os.getenv("MICROSCOPE_VIDEO_DIR", "./data/videos"))
    mock_camera: bool = os.getenv("MICROSCOPE_MOCK_CAMERA", "").lower() in {"1", "true", "yes"}
    allow_shutdown: bool = os.getenv("MICROSCOPE_ALLOW_SHUTDOWN", "0").lower() in {"1", "true", "yes"}
    preview_width: int = int(os.getenv("MICROSCOPE_PREVIEW_WIDTH", "1024"))
    preview_height: int = int(os.getenv("MICROSCOPE_PREVIEW_HEIGHT", "768"))
    min_video_free_bytes: int = int(os.getenv("MICROSCOPE_MIN_VIDEO_FREE_BYTES", str(256 * 1024 * 1024)))
    fujitsu_process_url: str = os.getenv(
        "MICROSCOPE_FUJITSU_PROCESS_URL",
        "http://192.168.178.61:3013/api/v1/images/process",
    )


settings = Settings()
