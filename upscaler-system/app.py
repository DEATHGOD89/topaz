"""
app.py - Main Gradio UI entry point.

This module ties the rest of the package together:

    Image / Video upload
        -> core.image_processor / core.video_processor
            -> core.upscaler (Real-ESRGAN, GPU accelerated)
            -> core.postprocess (the "Topaz glow" pass)
            -> utils.temporal_fix (anti-flicker for video)

Run:

    python app.py

Then open http://localhost:7860 in your browser.
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
import threading
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from core.image_processor import ImageProcessor
from core.upscaler import AIUpscaler
from core.video_processor import VideoProcessor
from utils.config import (
    get_device_preference,
    set_device_preference,
)
from utils.device_manager import enumerate_devices, get_setup_guide

torch.set_num_threads(min(8, os.cpu_count() or 4))

log = logging.getLogger(__name__)

_MAX_IMAGE_DIMENSION = 10000
_MAX_VIDEO_SIZE_MB = 2048


def _validate_image(image: Image.Image) -> None:
    if image is None:
        return
    if max(image.size) > _MAX_IMAGE_DIMENSION:
        raise gr.Error(
            f"Image dimensions {image.size} exceed maximum "
            f"({_MAX_IMAGE_DIMENSION}x{_MAX_IMAGE_DIMENSION})."
        )


def _validate_file_size(path: str) -> None:
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    if size_mb > _MAX_VIDEO_SIZE_MB:
        raise gr.Error(f"File size ({size_mb:.0f} MB) exceeds maximum ({_MAX_VIDEO_SIZE_MB} MB).")


# ---------------------------------------------------------------------- #
# Lazy-loaded, thread-safe singletons - heavy models are built on first
# use, not on import, so the UI loads quickly and stays responsive.
# A lock guarantees that two concurrent Gradio requests never race to
# build the same 60+ MB model twice.
# ---------------------------------------------------------------------- #
_image_processor: ImageProcessor | None = None
_video_processor: VideoProcessor | None = None
_singleton_lock = threading.Lock()


def _build_image_processor() -> ImageProcessor:
    upscaler = AIUpscaler.from_name("general", device=get_device_preference() or "cpu")
    return ImageProcessor(upscaler=upscaler)


def _build_video_processor() -> VideoProcessor:
    upscaler = AIUpscaler.from_name("general", device=get_device_preference() or "cpu")
    return VideoProcessor(upscaler=upscaler, temporal_strength=2)


def get_image_processor() -> ImageProcessor:
    global _image_processor
    if _image_processor is None:
        with _singleton_lock:
            if _image_processor is None:  # double-check after acquiring
                log.info("Building image processor (first call)...")
                _image_processor = _build_image_processor()
                log.info("Image processor ready.")
    return _image_processor


def get_video_processor() -> VideoProcessor:
    global _video_processor
    if _video_processor is None:
        with _singleton_lock:
            if _video_processor is None:
                log.info("Building video processor (first call)...")
                _video_processor = _build_video_processor()
                log.info("Video processor ready.")
    return _video_processor


def reset_processors() -> None:
    """Drop the cached Image/Video processors so the next call rebuilds
    them on the newly selected device.  Thread-safe.  Called from the
    Settings tab when the user changes device.  No restart needed."""
    global _image_processor, _video_processor
    with _singleton_lock:
        _image_processor = None
        _video_processor = None


def apply_device_change(choice: str) -> str:
    """Persist the user's device choice and clear the cached processors.

    Returns a short status string for the UI.
    """
    try:
        set_device_preference(choice)
    except ValueError as exc:
        return f"⚠️ Invalid device: {exc}"
    reset_processors()
    return (
        f"✅ Switched to **{choice}**. "
        "The next image or video run will rebuild the model on this device."
    )


# ---------------------------------------------------------------------- #
# Image pipeline
# ---------------------------------------------------------------------- #
def process_image(
    image: Image.Image | None,
    upscale_factor: float,
    brightness: float,
    contrast: float,
    sharpness: float,
    saturation: float,
    denoise: float,
    face_enhance: bool,
    glow: bool,
    progress: gr.Progress | None = None,
) -> tuple[Image.Image | None, tuple[Image.Image | None, Image.Image | None]]:
    """Upscale + post-process a single image.  Returns (result, (result, original))."""
    if image is None:
        return None, (None, None)

    _validate_image(image)
    processor = get_image_processor()
    _progress = progress or gr.Progress()

    def _cb(pct: float, desc: str) -> None:
        _progress(pct, desc=desc)

    result = processor.process(
        image,
        outscale=upscale_factor,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        saturation=saturation,
        denoise_strength=denoise,
        face_enhance=face_enhance,
        glow=glow,
        progress_callback=_cb,
    )
    return result, (result, image)


# ---------------------------------------------------------------------- #
# Video pipeline
# ---------------------------------------------------------------------- #
def process_video(
    file_obj,
    scale: float,
    brightness: float,
    contrast: float,
    sharpness: float,
    saturation: float,
    denoise: float,
    glow: bool,
    temporal_strength: int,
    progress: gr.Progress | None = None,
):
    """Upscale a video with the full pipeline + temporal smoothing."""
    if file_obj is None:
        raise gr.Error("Please upload a video first.")

    _validate_file_size(file_obj.name)

    processor = get_video_processor()
    processor.temporal_strength = int(temporal_strength)

    quality_params = {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "saturation": saturation,
        "denoise": denoise,
        "glow": glow,
    }

    fd, output_path_str = tempfile.mkstemp(suffix=".mp4")
    output_path = Path(output_path_str)
    os.close(fd)

    if progress is None:
        progress = gr.Progress()

    def _progress(stage: str, pct: float) -> None:
        progress((pct / 100.0), desc=stage)

    try:
        processor.process_video(
            file_obj.name,
            str(output_path),
            scale=scale,
            quality_params=quality_params,
            progress_callback=_progress,
        )
        return str(output_path)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------- #
# UI
# ---------------------------------------------------------------------- #
def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks UI."""
    with gr.Blocks(title="AI Super Upscaler") as demo:
        gr.Markdown(
            """
            # 🚀 AI Super Upscaler
            ### Professional-grade upscaling with live preview - Free & Open Source
            """
        )

        with gr.Tabs():
            # ---------------------------- Image tab ----------------- #
            with gr.TabItem("📸 Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_image = gr.Image(
                            type="pil",
                            label="Upload Image",
                            height=400,
                            elem_id="image-input",
                            sources=["upload"],
                        )

                        upscale_factor = gr.Slider(
                            minimum=1,
                            maximum=8,
                            value=4,
                            step=0.5,
                            label=("Upscale Factor (2x = 1080p->4K, 4x = 1080p->8K)"),
                        )

                        with gr.Row():
                            brightness = gr.Slider(
                                0.5,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Brightness",
                            )
                            contrast = gr.Slider(
                                0.5,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Contrast",
                            )
                            sharpness = gr.Slider(
                                0.0,
                                3.0,
                                value=1.0,
                                step=0.1,
                                label="Sharpness",
                            )
                            saturation = gr.Slider(
                                0.0,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Saturation",
                            )

                        with gr.Row():
                            denoise_strength = gr.Slider(
                                0,
                                1,
                                value=0.5,
                                step=0.05,
                                label="Denoise Strength",
                            )
                            face_enhance = gr.Checkbox(
                                label="Face Enhancement (GFPGAN)",
                                value=False,
                            )
                            glow = gr.Checkbox(
                                label='Apply "Topaz" Glow',
                                value=False,
                            )

                        upscale_btn = gr.Button(
                            "⭐ Upscale Image",
                            variant="primary",
                            size="lg",
                            elem_classes="primary-btn",
                        )

                    with gr.Column(scale=1):
                        output_image = gr.Image(
                            label="Preview - Live Result",
                            height=400,
                            elem_id="image-output",
                        )
                        comparison = gr.ImageSlider(
                            label="Comparison (drag to reveal)",
                            height=300,
                            elem_classes="Comparison-slider",
                        )

                inputs = [
                    input_image,
                    upscale_factor,
                    brightness,
                    contrast,
                    sharpness,
                    saturation,
                    denoise_strength,
                    face_enhance,
                    glow,
                ]
                upscale_btn.click(
                    fn=process_image,
                    inputs=inputs,
                    outputs=[output_image, comparison],
                )

                # Live preview - re-run on slider change for instant feedback.
                for slider in (
                    brightness,
                    contrast,
                    sharpness,
                    saturation,
                    denoise_strength,
                ):
                    slider.release(
                        fn=process_image,
                        inputs=inputs,
                        outputs=[output_image, comparison],
                    )

            # ---------------------------- Video tab ----------------- #
            with gr.TabItem("🎬 Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_video = gr.File(
                            label="Upload Video (MP4, MOV, AVI, MKV)",
                            file_types=[".mp4", ".mov", ".avi", ".mkv"],
                        )

                        with gr.Row():
                            video_scale = gr.Slider(
                                1,
                                4,
                                value=2,
                                step=0.5,
                                label="Upscale Factor",
                            )
                            temporal_strength = gr.Slider(
                                0,
                                3,
                                value=2,
                                step=1,
                                label=("Temporal Smoothing (0=off, 3=aggressive)"),
                            )

                        with gr.Row():
                            v_brightness = gr.Slider(
                                0.5,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Brightness",
                            )
                            v_contrast = gr.Slider(
                                0.5,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Contrast",
                            )
                            v_sharpness = gr.Slider(
                                0.0,
                                3.0,
                                value=1.0,
                                step=0.1,
                                label="Sharpness",
                            )
                            v_saturation = gr.Slider(
                                0.0,
                                2.0,
                                value=1.0,
                                step=0.05,
                                label="Saturation",
                            )

                        v_denoise = gr.Slider(
                            0,
                            1,
                            value=0.3,
                            step=0.05,
                            label="Denoise",
                        )

                        v_glow = gr.Checkbox(
                            label='Apply "Topaz" Glow',
                            value=False,
                        )

                        process_video_btn = gr.Button(
                            "🚀 Upscale Video",
                            variant="primary",
                            size="lg",
                            elem_classes="primary-btn",
                        )

                    with gr.Column(scale=1):
                        output_video = gr.Video(
                            label="Upscaled Video",
                        )

            process_video_btn.click(
                fn=process_video,
                inputs=[
                    input_video,
                    video_scale,
                    v_brightness,
                    v_contrast,
                    v_sharpness,
                    v_saturation,
                    v_denoise,
                    v_glow,
                    temporal_strength,
                ],
                outputs=[output_video],
            )

            # ---------------------------- Settings tab ----------------- #
            with gr.TabItem("⚙️ Settings"):
                gr.Markdown("### Compute Device")
                gr.Markdown(
                    "Pick the device used for AI upscaling. The first run "
                    "after switching takes a few seconds while the model is "
                    "reloaded on the new device."
                )

                _device_choices = [d.id for d in enumerate_devices()] or ["cpu"]
                _initial_device = get_device_preference() or _device_choices[0]
                if _initial_device not in _device_choices:
                    _initial_device = _device_choices[0]

                device_radio = gr.Radio(
                    choices=_device_choices,
                    value=_initial_device,
                    label="Device",
                    info=(
                        "CUDA is fastest. DirectML lets Intel UHD / AMD "
                        "iGPUs run the model. CPU is the safest fallback."
                    ),
                )
                device_status = gr.Markdown("")
                device_apply = gr.Button("Apply", variant="primary", elem_classes="primary-btn")
                device_apply.click(
                    fn=apply_device_change,
                    inputs=[device_radio],
                    outputs=[device_status],
                )

                gr.Markdown("#### Detected devices")
                _device_lines = (
                    "\n".join(
                        f"- **{d.id}** — {d.label} {'(FP16 ✓)' if d.half_precision else ''}"
                        for d in enumerate_devices()
                    )
                    or "- (no devices detected; CPU fallback only)"
                )
                gr.Markdown(_device_lines)

                gr.Markdown("---")
                gr.Markdown("### Device Setup Guide")
                gr.Markdown(get_setup_guide())

    return demo


# ---------------------------------------------------------------------- #
# CLI parsing and entry point
# ---------------------------------------------------------------------- #
def _parse_args() -> argparse.Namespace:
    """Parse command-line flags.

    Security default: bind to 127.0.0.1 (loopback only).  Use --host 0.0.0.0
    to expose on the LAN; when doing so, set GRADIO_AUTH=user:pass to require
    basic auth.
    """
    p = argparse.ArgumentParser(
        prog="upscaler-system",
        description="AI Super Upscaler - Gradio UI",
    )
    p.add_argument(
        "--host",
        default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        help="Bind address (default: 127.0.0.1; override with --host 0.0.0.0)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        help="Bind port (default: 7860)",
    )
    p.add_argument(
        "--share",
        action="store_true",
        default=os.environ.get("GRADIO_SHARE", "").lower() in ("1", "true", "yes"),
        help="Create a public Gradio share link (requires internet)",
    )
    p.add_argument(
        "--auth",
        default=os.environ.get("GRADIO_AUTH"),
        help='Basic auth as "user:pass".  Required when binding to 0.0.0.0.',
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Enable Gradio debug mode",
    )
    return p.parse_args()


def _validate_safety(args: argparse.Namespace) -> None:
    """Warn / require auth when exposing the server externally."""
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        if not args.auth:
            log.warning(
                "Binding to %s without --auth.  Anyone on the network can "
                "drive the GPU and run upscales.  Set --auth user:pass or "
                "GRADIO_AUTH=user:pass.",
                args.host,
            )


def main() -> None:
    """CLI entry point: parse args, validate safety, launch the UI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()
    _validate_safety(args)

    auth = tuple(args.auth.split(":", 1)) if args.auth else None

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        auth=auth,
        debug=args.debug,
        theme=gr.themes.Soft(),
        css="static/style.css",
    )


if __name__ == "__main__":
    main()
