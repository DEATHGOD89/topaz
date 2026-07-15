"""Smoke tests for core.postprocess.ImageEnhancer.

These tests do NOT need basicsr / Real-ESRGAN installed - ImageEnhancer
only depends on PIL + numpy + OpenCV.
"""

import numpy as np
import pytest
from PIL import Image

from core.postprocess import ImageEnhancer


@pytest.fixture
def sample_image():
    """128x128 grey image."""
    return Image.new("RGB", (128, 128), (128, 128, 128))


@pytest.fixture
def enhancer():
    """ImageEnhancer is an instance method, so we need an instance."""
    return ImageEnhancer()


def test_apply_all_returns_image(sample_image, enhancer):
    out = enhancer.apply_all(sample_image)
    assert isinstance(out, Image.Image)
    assert out.size == (128, 128)


def test_apply_all_identity_preserves_shape(sample_image, enhancer):
    out = enhancer.apply_all(
        sample_image,
        brightness=1.0,
        contrast=1.0,
        sharpness=1.0,
        saturation=1.0,
        glow=False,
    )
    assert out.size == (128, 128)


def test_apply_all_extreme_brightness_is_clamped(sample_image, enhancer):
    """Even with extreme values, PIL clamps internally - must not raise."""
    out = enhancer.apply_all(
        sample_image,
        brightness=2.0,
        contrast=2.0,
        sharpness=3.0,
        saturation=0.0,
    )
    assert isinstance(out, Image.Image)


def test_adjust_brightness_above_one_lightens(sample_image):
    arr_in = np.array(sample_image)
    out = ImageEnhancer.adjust_brightness(sample_image, 2.0)
    arr_out = np.array(out)
    # Brightened image should have a higher mean pixel value.
    assert arr_out.mean() > arr_in.mean()


def test_adjust_contrast_above_one_increases_spread(sample_image):
    """Increase contrast on a grey image - result should still be valid RGB."""
    out = ImageEnhancer.adjust_contrast(sample_image, 1.5)
    arr_out = np.array(out)
    assert arr_out.shape == (128, 128, 3)
    # Grey image - all channels should remain roughly equal after contrast.
    assert abs(int(arr_out[..., 0].mean()) - int(arr_out[..., 1].mean())) < 5


def test_enhance_glow_adds_warm_tint(sample_image):
    """Glow pass should add a warm tint (R > B)."""
    out = ImageEnhancer.enhance_glow(sample_image)
    arr = np.array(out)
    assert arr[..., 0].mean() > arr[..., 2].mean(), "Glow effect should produce a warm tint"


def test_apply_all_with_glow_returns_image(sample_image, enhancer):
    out = enhancer.apply_all(sample_image, glow=True)
    assert isinstance(out, Image.Image)
    assert out.size == (128, 128)


def test_apply_all_preserves_image_size(sample_image, enhancer):
    for kwargs in [
        {"brightness": 1.5},
        {"contrast": 0.5},
        {"sharpness": 2.0},
        {"saturation": 0.0},
        {"glow": True},
        {"brightness": 0.5, "contrast": 1.5, "sharpness": 1.5, "saturation": 0.5, "glow": True},
    ]:
        out = enhancer.apply_all(sample_image, **kwargs)
        assert out.size == (128, 128), f"size changed with {kwargs}"


def test_apply_all_chaining_order_does_not_crash(sample_image, enhancer):
    """All knobs together at extreme values - must still produce an image."""
    out = enhancer.apply_all(
        sample_image,
        brightness=0.5,
        contrast=1.8,
        sharpness=2.5,
        saturation=1.5,
        glow=True,
    )
    assert isinstance(out, Image.Image)
    assert out.size == (128, 128)
