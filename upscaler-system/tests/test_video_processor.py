"""Smoke tests for core.video_processor.VideoProcessor."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from core.video_processor import VideoProcessor


@pytest.fixture
def mock_upscaler():
    m = MagicMock()
    m.upscale.return_value = Image.new("RGB", (64, 64), (100, 100, 100))
    return m


@pytest.fixture
def mock_enhancer():
    m = MagicMock()
    m.apply_all.return_value = Image.new("RGB", (64, 64), (100, 100, 100))
    return m


@pytest.fixture
def processor(mock_upscaler, mock_enhancer):
    return VideoProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer, temporal_strength=0)


def test_init(processor):
    assert processor.temporal_strength == 0


def test_process_video_no_frames_raises(processor, tmp_path):
    """Empty frame extraction should raise RuntimeError."""
    src = tmp_path / "input.mp4"
    out = tmp_path / "output.mp4"
    src.write_text("fake")

    with patch("core.video_processor.get_video_info", return_value={"fps": 30}):
        with patch("core.video_processor.extract_frames", return_value=0):
            with pytest.raises(RuntimeError, match="No frames extracted"):
                processor.process_video(str(src), str(out))


def test_process_video_glow_passed_to_enhancer(processor, tmp_path):
    """When quality_params includes glow=True, apply_all must receive it."""
    src = tmp_path / "input.mp4"
    out = tmp_path / "output.mp4"
    src.write_text("fake")

    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    img = Image.new("RGB", (32, 32), (100, 100, 100))
    img.save(frame_dir / "frame_00000000.png")

    with patch("core.video_processor.get_video_info", return_value={"fps": 30}):
        with patch("core.video_processor.extract_frames", return_value=1):
            with patch("core.video_processor.extract_audio", return_value=False):
                with patch("core.video_processor.encode_video"):
                    with patch("core.video_processor.extract_frames") as mock_extract:
                        mock_extract.return_value = 1
                        with patch.object(
                            Path, "glob", return_value=[frame_dir / "frame_00000000.png"]
                        ):
                            processor.process_video(
                                str(src),
                                str(out),
                                quality_params={
                                    "glow": True,
                                    "brightness": 1.0,
                                    "contrast": 1.0,
                                    "sharpness": 1.0,
                                    "saturation": 1.0,
                                },
                            )
                            _, kwargs = processor.enhancer.apply_all.call_args
                            assert kwargs.get("glow") is True


def test_temporal_strength_configurable(mock_upscaler, mock_enhancer):
    p = VideoProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer, temporal_strength=3)
    assert p.temporal_strength == 3
