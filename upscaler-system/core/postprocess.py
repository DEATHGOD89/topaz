"""
core/postprocess.py

Post-processing utilities that produce the "Topaz glow" look after the AI
upscale is done.  Brightness / contrast / sharpness / saturation controls and
a final unsharp-mask warmth pass live here.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageEnhance


class ImageEnhancer:
    """Professional-grade image enhancement - the 'Topaz glow' effect."""

    # ------------------------------------------------------------------ #
    # Single-axis adjustments
    # ------------------------------------------------------------------ #
    @staticmethod
    def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
        return ImageEnhance.Brightness(image).enhance(factor)

    @staticmethod
    def adjust_contrast(image: Image.Image, factor: float) -> Image.Image:
        return ImageEnhance.Contrast(image).enhance(factor)

    @staticmethod
    def adjust_sharpness(image: Image.Image, factor: float) -> Image.Image:
        return ImageEnhance.Sharpness(image).enhance(factor)

    @staticmethod
    def adjust_saturation(image: Image.Image, factor: float) -> Image.Image:
        return ImageEnhance.Color(image).enhance(factor)

    # ------------------------------------------------------------------ #
    # Composite passes
    # ------------------------------------------------------------------ #
    def apply_all(
        self,
        image: Image.Image,
        brightness: float = 1.0,
        contrast: float = 1.0,
        sharpness: float = 1.0,
        saturation: float = 1.0,
        glow: bool = False,
    ) -> Image.Image:
        """Apply a bundle of adjustments in a stable order.

        Order matters: brightness -> contrast -> saturation -> sharpness -> glow.
        """
        out = image
        if brightness != 1.0:
            out = self.adjust_brightness(out, brightness)
        if contrast != 1.0:
            out = self.adjust_contrast(out, contrast)
        if saturation != 1.0:
            out = self.adjust_saturation(out, saturation)
        if sharpness != 1.0:
            out = self.adjust_sharpness(out, sharpness)
        if glow:
            out = self.enhance_glow(out)
        return out

    @staticmethod
    def enhance_glow(image: Image.Image) -> Image.Image:
        """Add the 'premium glow' effect seen in Topaz results.

        Combines an unsharp mask (high-pass sharpening) with a subtle warm
        tint to mimic the cinematic look users expect.
        """
        img = np.array(image)

        blurred = cv2.GaussianBlur(img, (0, 0), 3)
        sharp = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)

        warm_tint = np.full_like(sharp, [15, 5, 0], dtype=np.uint8)
        warm = cv2.addWeighted(sharp, 0.9, warm_tint, 0.1, 0)

        return Image.fromarray(np.clip(warm, 0, 255).astype(np.uint8))
