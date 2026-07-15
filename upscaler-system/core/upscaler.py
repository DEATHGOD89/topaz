"""
core/upscaler.py

Real-ESRGAN wrapper that powers the "pixel generation" and detail recovery.
This is the heart of the system - chosen for matching/ exceeding Topaz quality
while remaining fully open-source.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

# basicsr is imported lazily inside AIUpscaler.__init__ so users who only
# need the post-processing pipeline or the device manager can `import
# core.postprocess` without dragging in the heavy Real-ESRGAN dependency.
from utils.device_manager import pick_device, suggest_tile_size

log = logging.getLogger(__name__)


class AIUpscaler:
    """Production-ready Real-ESRGAN wrapper with GPU acceleration."""

    # Default model registry.  Keys are short aliases used by the UI.
    MODEL_REGISTRY = {
        "general": {
            "path": "models/RealESRGAN_x4plus.pth",
            "scale": 4,
            "num_block": 23,
        },
        "anime": {
            "path": "models/RealESRGAN_x4plus_anime_6B.pth",
            "scale": 4,
            "num_block": 6,
        },
    }

    def __init__(
        self,
        scale: int = 4,
        model_path: str = "models/RealESRGAN_x4plus.pth",
        device: str = "cuda",
        tile_size: int | None = None,
        tile_pad: int = 10,
        pre_pad: int = 0,
        model_name: str = "general",
        half_precision: bool = True,
        num_block: int | None = None,
    ):
        """Initialize the AI upscaler.

        Args:
            scale: Upscale factor (typically 4 for x4plus models).
            model_path: Path to the .pth weights file.
            device: torch device string.  One of:
                * 'cuda' / 'cuda:N' - any visible NVIDIA GPU.
                * 'mps'              - Apple Silicon (macOS).
                * 'privateuseone:N'  - DirectML adapter (Intel UHD, AMD iGPU).
                * 'cpu'              - always-available fallback.
                * None / ""          - pick the highest-priority available.
            tile_size: None to auto-pick based on device; 0 for full image;
                >0 for tiled processing (useful for limited VRAM).
            tile_pad: Padding (pixels) added around each tile.
            pre_pad: Padding (pixels) prepended before processing.
            model_name: Short alias for the model (used for logging only).
            half_precision: Use FP16 on GPU for speed / VRAM savings.
            num_block: Number of RRDB blocks (overrides registry lookup).
        """
        self.device, self.device_name, supports_half = pick_device(device)
        self.scale = scale
        self.tile_size = tile_size if tile_size is not None else suggest_tile_size(self.device)
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.model_name = model_name
        self.half_precision = bool(half_precision) and supports_half

        log.info(
            "Using device: %s (%s), half=%s, tile=%s",
            self.device_name,
            self.device,
            self.half_precision,
            self.tile_size,
        )

        # Build the RRDB architecture used by Real-ESRGAN.
        # Look up num_block from registry (or explicit param), fall back to heuristic.
        if num_block is None:
            for _cfg in self.MODEL_REGISTRY.values():
                if _cfg["path"] == model_path:
                    num_block = _cfg.get("num_block")
                    break
        if num_block is None:
            num_block = 6 if "anime" in model_path.lower() else 23

        # Lazy imports - keeps `import core.upscaler` cheap and lets users
        # without basicsr/realesrgan still use the rest of the package.
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except ImportError as exc:
            raise RuntimeError(
                "Real-ESRGAN dependencies not installed.  Run: pip install basicsr realesrgan"
            ) from exc

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=num_block,
            num_grow_ch=32,
            scale=scale,
        )

        self.upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            model=model,
            tile=self.tile_size,
            tile_pad=tile_pad,
            pre_pad=pre_pad,
            half=self.half_precision,
            device=self.device,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def upscale(
        self,
        image: Image.Image | np.ndarray,
        denoise_strength: float = 0.5,
        outscale: float | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> Image.Image:
        """Upscale a single image.

        Args:
            image: A PIL.Image or numpy.ndarray (RGB, uint8).
            denoise_strength: 0.0 - 1.0; passed through to the post denoise.
            outscale: Optional override for output scale (e.g. 2 for 2x).
            progress_callback: Optional fn(progress: float, desc: str).

        Returns:
            PIL.Image upscaled with optional denoising applied.
        """
        # Normalize input to numpy RGB uint8.
        if isinstance(image, Image.Image):
            img_np = np.array(image.convert("RGB"))
        else:
            img_np = image
            if img_np.ndim == 2:  # grayscale
                img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
            if img_np.shape[2] == 4:  # RGBA
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)

        # Run Real-ESRGAN – use progress-enhanced path when callback provided.
        target_scale = outscale if outscale is not None else self.scale
        if progress_callback is not None:
            progress_callback(0.0, "Preparing image...")
            output = self._enhance_with_progress(img_np, target_scale, progress_callback)
        else:
            output, _ = self.upsampler.enhance(img_np, outscale=target_scale)

        # Optional post denoise.
        if denoise_strength > 0:
            if progress_callback:
                progress_callback(0.9, "Denoising...")
            output = self._apply_denoise(output, denoise_strength)

        if progress_callback:
            progress_callback(1.0, "Done")
        return Image.fromarray(output)

    # ------------------------------------------------------------------ #
    # Progress-enhanced inference
    # ------------------------------------------------------------------ #
    def _enhance_with_progress(
        self,
        img_np: np.ndarray,
        outscale: float,
        progress_callback: Callable[[float, str], None],
    ) -> np.ndarray:
        """Replicate RealESRGANer.enhance() with tile-level progress reporting."""
        import torch

        up = self.upsampler
        h_in, w_in = img_np.shape[0:2]

        # Normalise (mirrors what enhance() does internally).
        img = img_np.astype(np.float32)
        max_range = 65535 if np.max(img) > 256 else 255
        img = img / max_range
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # enhance() works in BGR

        # ---- pre_process ----
        up.pre_process(img)

        # ---- tile_process OR process ----
        if up.tile_size > 0:
            batch, ch, h_ten, w_ten = up.img.shape
            up.output = up.img.new_zeros((batch, ch, h_ten * up.scale, w_ten * up.scale))

            tiles_x = max(1, math.ceil(w_ten / up.tile_size))
            tiles_y = max(1, math.ceil(h_ten / up.tile_size))
            total = tiles_x * tiles_y
            done = 0

            for y in range(tiles_y):
                for x in range(tiles_x):
                    xs = x * up.tile_size
                    ys = y * up.tile_size
                    xe = min(xs + up.tile_size, w_ten)
                    ye = min(ys + up.tile_size, h_ten)

                    xsp = max(xs - up.tile_pad, 0)
                    ysp = max(ys - up.tile_pad, 0)
                    xep = min(xe + up.tile_pad, w_ten)
                    yep = min(ye + up.tile_pad, h_ten)

                    tw = xe - xs
                    th = ye - ys

                    tile_in = up.img[:, :, ysp:yep, xsp:xep]
                    with torch.no_grad():
                        tile_out = up.model(tile_in)

                    oxs = xs * up.scale
                    oys = ys * up.scale
                    oxe = xe * up.scale
                    oye = ye * up.scale

                    oxst = (xs - xsp) * up.scale
                    oyst = (ys - ysp) * up.scale
                    oxet = oxst + tw * up.scale
                    oyet = oyst + th * up.scale

                    up.output[:, :, oys:oye, oxs:oxe] = tile_out[:, :, oyst:oyet, oxst:oxet]

                    done += 1
                    pct = 0.1 + 0.75 * (done / total)
                    progress_callback(pct, f"Tile {done}/{total}")
        else:
            up.process()
            progress_callback(0.85, "Finalising...")

        # ---- post_process ----
        out = up.post_process()
        out = out.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        out = np.transpose(out[[2, 1, 0], :, :], (1, 2, 0))
        out = (out * 255.0).round().astype(np.uint8)

        if outscale is not None and outscale != float(up.scale):
            out = cv2.resize(
                out,
                (int(w_in * outscale), int(h_in * outscale)),
                interpolation=cv2.INTER_LANCZOS4,
            )
        return out

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_denoise(image: np.ndarray, strength: float) -> np.ndarray:
        """Non-local means denoising - gentle and edge-preserving."""
        h = max(1.0, strength * 10.0)
        return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)

    @classmethod
    def from_name(cls, name: str, **kwargs) -> AIUpscaler:
        """Build an upscaler from a short alias, e.g. 'general' or 'anime'."""
        cfg = cls.MODEL_REGISTRY.get(name)
        if cfg is None:
            raise ValueError(f"Unknown model name '{name}'. Available: {list(cls.MODEL_REGISTRY)}")
        kwargs.setdefault("scale", cfg["scale"])
        kwargs.setdefault("model_path", cfg["path"])
        kwargs.setdefault("model_name", name)
        kwargs.setdefault("num_block", cfg.get("num_block"))
        return cls(**kwargs)
