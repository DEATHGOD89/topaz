"""
core/video_processor.py

Full video upscaling pipeline with temporal smoothing.

Pipeline:
    1. Extract frames from the source video via FFmpeg.
    2. Upscale every frame with the Real-ESRGAN model.
    3. Apply 3-tap temporal smoothing to kill flicker.
    4. Re-encode frames to a video and merge the original audio.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from core.postprocess import ImageEnhancer
from core.upscaler import AIUpscaler
from utils.ffmpeg_utils import (
    encode_video,
    extract_audio,
    extract_frames,
    get_video_info,
)
from utils.temporal_fix import apply_temporal_smooth


class VideoProcessor:
    """Full video upscaling pipeline with temporal smoothing."""

    def __init__(
        self,
        upscaler: AIUpscaler | None = None,
        enhancer: ImageEnhancer | None = None,
        temporal_strength: int = 2,
    ):
        self.upscaler = upscaler or AIUpscaler()
        self.enhancer = enhancer or ImageEnhancer()
        self.temporal_strength = temporal_strength

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def process_video(
        self,
        input_path: str,
        output_path: str,
        scale: float = 2,
        fps: int | None = None,
        quality_params: dict | None = None,
        progress_callback=None,
    ) -> str:
        """Run the full video pipeline.

        Args:
            input_path: Path to the source video.
            output_path: Where to write the upscaled video.
            scale: 1-4x upscale factor.
            fps: Target FPS, or None to keep the source FPS.
            quality_params: dict with brightness/contrast/sharpness/saturation.
            progress_callback: Optional callable(stage, pct) for UI updates.
        """
        quality_params = quality_params or {}
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if progress_callback:
            progress_callback("Reading video", 0.0)

        info = get_video_info(str(input_path))
        target_fps = fps or info["fps"]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            frames_dir = temp_dir / "frames"
            upscaled_dir = temp_dir / "upscaled"
            smoothed_dir = temp_dir / "smoothed"
            frames_dir.mkdir()
            upscaled_dir.mkdir()
            smoothed_dir.mkdir()

            # Step 1: extract frames ------------------------------------
            if progress_callback:
                progress_callback("Extracting frames", 5.0)
            extract_frames(str(input_path), str(frames_dir), fps=target_fps)

            # Step 2: upscale every frame -------------------------------
            frame_files = sorted(frames_dir.glob("*.png"))
            if not frame_files:
                raise RuntimeError("No frames extracted.  Check your FFmpeg install.")

            denoise = quality_params.get("denoise", 0.3)

            for idx, frame_path in enumerate(tqdm(frame_files, desc="Upscaling frames")):
                img = Image.open(frame_path)
                upscaled = self.upscaler.upscale(img, denoise_strength=denoise, outscale=scale)
                if quality_params:
                    upscaled = self.enhancer.apply_all(
                        upscaled,
                        brightness=quality_params.get("brightness", 1.0),
                        contrast=quality_params.get("contrast", 1.0),
                        sharpness=quality_params.get("sharpness", 1.0),
                        saturation=quality_params.get("saturation", 1.0),
                        glow=quality_params.get("glow", False),
                    )
                upscaled.save(upscaled_dir / frame_path.name)

                if progress_callback:
                    pct = 5.0 + (idx + 1) / len(frame_files) * 70.0
                    progress_callback("Upscaling frames", pct)

            # Step 3: temporal smoothing ---------------------------------
            final_frames = upscaled_dir
            if self.temporal_strength > 0:
                if progress_callback:
                    progress_callback("Temporal smoothing", 80.0)
                apply_temporal_smooth(upscaled_dir, smoothed_dir, self.temporal_strength)
                final_frames = smoothed_dir

            # Step 4: re-encode + audio ---------------------------------
            if progress_callback:
                progress_callback("Encoding video", 90.0)

            audio_path = temp_dir / "audio.aac"
            audio_present = extract_audio(str(input_path), str(audio_path))

            encode_video(
                str(final_frames),
                str(output_path),
                fps=target_fps,
                audio_path=str(audio_path) if audio_present else None,
            )

            if progress_callback:
                progress_callback("Done", 100.0)

        return str(output_path)
