"""
Core package for the AI Super Upscaler.

Contains:
- upscaler: Real-ESRGAN wrapper for AI upscaling
- image_processor: Image enhancement pipeline
- video_processor: Video pipeline with temporal smoothing
- postprocess: Brightness, contrast, sharpness controls
"""

from core.image_processor import ImageProcessor
from core.postprocess import ImageEnhancer
from core.upscaler import AIUpscaler
from core.video_processor import VideoProcessor

__all__ = [
    "AIUpscaler",
    "ImageProcessor",
    "VideoProcessor",
    "ImageEnhancer",
]
