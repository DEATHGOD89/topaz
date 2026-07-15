"""
core/image_processor.py

Image-only pipeline that combines the AI upscaler with the post-processing
enhancer.  This is the simpler cousin of VideoProcessor: no frame extraction
or temporal smoothing needed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from core.postprocess import ImageEnhancer
from core.upscaler import AIUpscaler


class ImageProcessor:
    """High-level image enhancement pipeline."""

    def __init__(
        self,
        upscaler: AIUpscaler | None = None,
        enhancer: ImageEnhancer | None = None,
    ):
        self.upscaler = upscaler or AIUpscaler()
        self.enhancer = enhancer or ImageEnhancer()
        self._gfpgan_restorer = None

    def process(
        self,
        image: Image.Image,
        outscale: float | None = None,
        brightness: float = 1.0,
        contrast: float = 1.0,
        sharpness: float = 1.0,
        saturation: float = 1.0,
        denoise_strength: float = 0.5,
        face_enhance: bool = False,
        glow: bool = False,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> Image.Image:
        """Run the full image pipeline.

        Args:
            image: Input PIL image.
            outscale: Override the model's output scale (e.g. 2 for 2x).
            face_enhance: Whether to run face restoration (placeholder hook
                - wired up by adding GFPGAN in the upscaler layer).
            glow: Apply the final "Topaz" warmth pass.
            progress_callback: Optional fn(progress, desc) forwarded to upscaler.
        """
        # Step 1: AI upscale.
        result = self.upscaler.upscale(
            image,
            denoise_strength=denoise_strength,
            outscale=outscale,
            progress_callback=progress_callback,
        )

        # Step 2: Optional face enhancement (GFPGAN hook).
        if face_enhance:
            if progress_callback:
                progress_callback(0.92, "Enhancing faces...")
            result = self._enhance_faces(result)

        # Step 3: Post-processing (brightness / contrast / ...).
        if progress_callback:
            progress_callback(0.95, "Post-processing...")
        result = self.enhancer.apply_all(
            result,
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            saturation=saturation,
            glow=glow,
        )
        return result

    # ------------------------------------------------------------------ #
    # Face restoration hook
    # ------------------------------------------------------------------ #
    def _enhance_faces(self, image: Image.Image) -> Image.Image:
        """Face restoration hook.  GFPGAN is the canonical choice.

        We lazy-import so the app keeps running on machines without it.
        The GFPGANer instance is cached after the first successful load.
        On any failure (missing package, missing weights, runtime error in
        GFPGAN itself) we log a warning and return the input unchanged so
        the rest of the pipeline keeps producing output.
        """

        if self._gfpgan_restorer is not None:
            return self._gfpgan_restorer(image)

        try:
            from gfpgan import GFPGANer  # type: ignore
        except ImportError:
            logging.getLogger(__name__).info(
                "GFPGAN not installed - skipping face restoration. Install with: pip install gfpgan"
            )
            return image

        import cv2
        import numpy as np

        weights_path = Path("models/GFPGANv1.4.pth")
        if not weights_path.exists():
            logging.getLogger(__name__).info(
                "GFPGAN weights not found at %s - skipping face restoration.",
                weights_path,
            )
            return image

        try:
            restorer = GFPGANer(
                model_path=str(weights_path),
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            logging.getLogger(__name__).warning(
                "GFPGAN initialization failed (%s: %s) - skipping face restoration.",
                type(exc).__name__,
                exc,
            )
            return image

        def _restore(img: Image.Image) -> Image.Image:
            try:
                bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                _, _, output = restorer.enhance(
                    bgr, has_aligned=False, only_center_face=False, paste_back=True
                )
                return Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            except (RuntimeError, ValueError, OSError) as exc:
                logging.getLogger(__name__).warning(
                    "GFPGAN inference failed (%s: %s) - returning unrestored image.",
                    type(exc).__name__,
                    exc,
                )
                return img

        self._gfpgan_restorer = _restore
        return _restore(image)
