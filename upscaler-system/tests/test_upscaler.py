"""Smoke tests for core.upscaler.AIUpscaler.

These tests do NOT require AI model weights or GPU.  They verify the
interface contract and registry logic using mocked internals.
"""

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from core.upscaler import AIUpscaler


def test_model_registry_contains_expected_keys():
    assert "general" in AIUpscaler.MODEL_REGISTRY
    assert "anime" in AIUpscaler.MODEL_REGISTRY
    for _, cfg in AIUpscaler.MODEL_REGISTRY.items():
        assert "path" in cfg
        assert "scale" in cfg
        assert "num_block" in cfg


def test_from_name_unknown_raises():
    with pytest.raises(ValueError, match="Unknown model name"):
        AIUpscaler.from_name("nonexistent")


def test_from_name_general_sets_defaults():
    up = AIUpscaler.from_name("general", device="cpu")
    assert up.model_name == "general"
    assert up.scale == AIUpscaler.MODEL_REGISTRY["general"]["scale"]


@pytest.fixture
def sample_np_image():
    return np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)


@pytest.fixture
def sample_pil_image():
    return Image.new("RGB", (64, 64), (100, 100, 100))


def test_upscale_accepts_pil_image(sample_pil_image):
    with patch(
        "core.upscaler.pick_device", return_value=("cpu", "CPU (slow, always works)", False)
    ):
        with (
            patch("basicsr.archs.rrdbnet_arch.RRDBNet"),
            patch("realesrgan.RealESRGANer") as mock_rer,
        ):
            instance = mock_rer.return_value
            instance.enhance.return_value = (np.zeros((64, 64, 3), dtype=np.uint8), None)
            up = AIUpscaler(device="cpu")
            result = up.upscale(sample_pil_image)
            assert isinstance(result, Image.Image)


def test_upscale_accepts_numpy_array(sample_np_image):
    with patch(
        "core.upscaler.pick_device", return_value=("cpu", "CPU (slow, always works)", False)
    ):
        with (
            patch("basicsr.archs.rrdbnet_arch.RRDBNet"),
            patch("realesrgan.RealESRGANer") as mock_rer,
        ):
            instance = mock_rer.return_value
            instance.enhance.return_value = (np.zeros((64, 64, 3), dtype=np.uint8), None)
            up = AIUpscaler(device="cpu")
            result = up.upscale(sample_np_image)
            assert isinstance(result, Image.Image)


def test_denoise_called_when_strength_positive():
    with patch(
        "core.upscaler.pick_device", return_value=("cpu", "CPU (slow, always works)", False)
    ):
        with (
            patch("basicsr.archs.rrdbnet_arch.RRDBNet"),
            patch("realesrgan.RealESRGANer") as mock_rer,
        ):
            instance = mock_rer.return_value
            instance.enhance.return_value = (np.zeros((64, 64, 3), dtype=np.uint8), None)
            up = AIUpscaler(device="cpu")
            with patch.object(
                up, "_apply_denoise", return_value=np.zeros((64, 64, 3), dtype=np.uint8)
            ) as mock_dn:
                up.upscale(Image.new("RGB", (64, 64), (100, 100, 100)), denoise_strength=0.5)
                mock_dn.assert_called_once()


def test_denoise_skipped_when_strength_zero():
    with patch(
        "core.upscaler.pick_device", return_value=("cpu", "CPU (slow, always works)", False)
    ):
        with (
            patch("basicsr.archs.rrdbnet_arch.RRDBNet"),
            patch("realesrgan.RealESRGANer") as mock_rer,
        ):
            instance = mock_rer.return_value
            instance.enhance.return_value = (np.zeros((64, 64, 3), dtype=np.uint8), None)
            up = AIUpscaler(device="cpu")
            with patch.object(up, "_apply_denoise") as mock_dn:
                up.upscale(Image.new("RGB", (64, 64), (100, 100, 100)), denoise_strength=0.0)
                mock_dn.assert_not_called()
