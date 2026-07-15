"""
Utilities package.

- ffmpeg_utils: thin wrappers around the FFmpeg CLI for frame extraction
  and video encoding.
- temporal_fix: temporal smoothing (vs_temporalfix + 3-tap average fallback).
- device_manager: enumerate / pick CUDA, MPS, DirectML, CPU devices.
- config: project-local JSON settings (device preference, ...).
"""

from utils.config import (
    CONFIG_PATH,
    get_device_preference,
    get_or_create_config_path,
    load_config,
    save_config,
    set_device_preference,
)
from utils.device_manager import (
    DeviceInfo,
    enumerate_devices,
    get_default_device,
    pick_device,
)
from utils.ffmpeg_utils import (
    encode_video,
    extract_audio,
    extract_frames,
    get_video_info,
)
from utils.temporal_fix import apply_temporal_smooth

__all__ = [
    # ffmpeg_utils
    "extract_frames",
    "extract_audio",
    "encode_video",
    "get_video_info",
    # temporal_fix
    "apply_temporal_smooth",
    # device_manager
    "DeviceInfo",
    "enumerate_devices",
    "pick_device",
    "get_default_device",
    # config
    "CONFIG_PATH",
    "load_config",
    "save_config",
    "get_device_preference",
    "set_device_preference",
    "get_or_create_config_path",
]
