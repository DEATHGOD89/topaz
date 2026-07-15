"""
utils/temporal_fix.py

Temporal smoothing for flicker-free video output.

Two backends are supported:

1. vs_temporalfix (VapourSynth) - the gold standard for temporal coherence.
   Requires a working VapourSynth install with vs_temporalfix + a TensorRT /
   CUDA backend.  Used on machines with NVIDIA RTX GPUs.

2. Pure-numpy 3-tap weighted average fallback - portable, no extra deps.
   Applies 0.15*prev + 0.7*current + 0.15*next per pixel.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image


def apply_temporal_smooth(
    input_dir,
    output_dir,
    strength: int = 2,
    backend: str = "auto",
) -> None:
    """Apply temporal smoothing to a folder of PNG frames.

    Args:
        input_dir:  Folder containing frame_*.png files.
        output_dir: Folder to write smoothed frames to.
        strength:   1-3 (higher = more smoothing).
        backend:    "auto", "vapoursynth", or "numpy".
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if backend in ("auto", "vapoursynth"):
        try:
            _apply_temporal_smooth_vapoursynth(input_dir, output_dir, strength)
            return
        except ImportError:
            # VapourSynth or vs_temporalfix isn't installed; this is the
            # expected case on non-RTX machines - silently fall back.
            if backend == "vapoursynth":
                raise
            logging.getLogger(__name__).info(
                "VapourSynth backend unavailable - falling back to numpy 3-tap average."
            )
        except (RuntimeError, OSError) as exc:
            # VapourSynth is installed but failed at runtime (bad model,
            # corrupt frames, etc.).  Loud warning so the user knows
            # they're getting the lower-quality fallback.
            if backend == "vapoursynth":
                raise
            logging.getLogger(__name__).warning(
                "VapourSynth backend failed (%s: %s) - falling back to numpy 3-tap average.",
                type(exc).__name__,
                exc,
            )

    _simple_temporal_average(input_dir, output_dir, strength)


# ---------------------------------------------------------------------- #
# VapourSynth backend
# ---------------------------------------------------------------------- #
def _apply_temporal_smooth_vapoursynth(input_dir: Path, output_dir: Path, strength: int) -> None:
    """Run vs_temporalfix.  Requires VapourSynth + vs_temporalfix + vs-mlrt."""
    import vapoursynth as vs  # type: ignore
    import vs_temporalfix  # type: ignore

    core = vs.core
    pattern = str(input_dir / "frame_%08d.png")

    clip = core.imwri.Read(pattern)
    clip = vs_temporalfix.model(
        clip,
        strength=strength,
        tiles=1,
        backend="tensorrt",
        num_streams=2,  # tune for high-end GPUs
    )

    out_pattern = str(output_dir / "frame_%08d.png")
    core.imwri.Write(clip, out_pattern)


# ---------------------------------------------------------------------- #
# NumPy fallback - 3-tap weighted average
# ---------------------------------------------------------------------- #
def _simple_temporal_average(input_dir: Path, output_dir: Path, strength: int) -> None:
    """Weighted 0.15/0.7/0.15 average across adjacent frames.

    `strength` scales the side weights.  Strength=0 reproduces the current
    frame exactly (no neighbours used).
    """
    frame_files = sorted(input_dir.glob("frame_*.png"))
    if not frame_files:
        return

    side = 0.15 * max(0.0, min(1.0, strength / 3.0))
    center = max(0.0, 1.0 - 2.0 * side)

    # First frame - no previous frame available.
    Image.open(frame_files[0]).save(output_dir / frame_files[0].name)

    # Middle frames.
    for i in range(1, len(frame_files) - 1):
        prev_img = np.array(Image.open(frame_files[i - 1]).convert("RGB"))
        curr_img = np.array(Image.open(frame_files[i]).convert("RGB"))
        next_img = np.array(Image.open(frame_files[i + 1]).convert("RGB"))

        smoothed = (side * prev_img + center * curr_img + side * next_img).astype(np.uint8)
        Image.fromarray(smoothed).save(output_dir / frame_files[i].name)

    # Last frame - no next frame available.
    Image.open(frame_files[-1]).save(output_dir / frame_files[-1].name)
