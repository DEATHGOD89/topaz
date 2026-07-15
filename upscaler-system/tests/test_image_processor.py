"""Smoke tests for core.image_processor.ImageProcessor."""

from unittest.mock import MagicMock

import pytest
from PIL import Image

from core.image_processor import ImageProcessor


@pytest.fixture
def sample_image():
    return Image.new("RGB", (64, 64), (100, 100, 100))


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


def test_process_returns_image(sample_image, mock_upscaler, mock_enhancer):
    proc = ImageProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer)
    result = proc.process(sample_image)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)
    mock_upscaler.upscale.assert_called_once()
    mock_enhancer.apply_all.assert_called_once()


def test_process_with_face_enhance(sample_image, mock_upscaler, mock_enhancer):
    proc = ImageProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer)
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(proc, "_enhance_faces", MagicMock(return_value=sample_image))
        result = proc.process(sample_image, face_enhance=True)
        assert isinstance(result, Image.Image)


def test_process_face_enhance_skipped_when_false(sample_image, mock_upscaler, mock_enhancer):
    proc = ImageProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer)
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(proc, "_enhance_faces", MagicMock())
        proc.process(sample_image, face_enhance=False)
        proc._enhance_faces.assert_not_called()


def test_process_glow_passed_to_enhancer(sample_image, mock_upscaler, mock_enhancer):
    proc = ImageProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer)
    proc.process(sample_image, glow=True)
    _, kwargs = mock_enhancer.apply_all.call_args
    assert kwargs.get("glow") is True


def test_progress_callback_invoked(sample_image, mock_upscaler, mock_enhancer):
    cb = MagicMock()
    proc = ImageProcessor(upscaler=mock_upscaler, enhancer=mock_enhancer)
    proc.process(sample_image, progress_callback=cb)
    cb.assert_called()
