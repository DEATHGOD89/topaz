"""
utils/ffmpeg_utils.py

Thin wrappers around the FFmpeg CLI for the video pipeline.

We use subprocess directly (rather than ffmpeg-python) for minimal
dependencies and easier debugging.

Notes:
  * Every `subprocess.run` carries an explicit `timeout=` so a hung FFmpeg
    can never hang the Gradio worker forever.
  * Modern FFmpeg (>= 5.0, 2022) removed `-vsync`; we use `-fps_mode`
    instead, with a compatibility fallback to `-vsync` on older binaries.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


# Subprocess timeout for every FFmpeg call (seconds).  10 minutes is a
# reasonable upper bound for a single encode/decode of a short clip.
SUBPROCESS_TIMEOUT_SECONDS = 600

# Cache for fps_mode flag auto-detection.
_FPS_MODE_CACHE = None


# ---------------------------------------------------------------------- #
# Probe
# ---------------------------------------------------------------------- #
def _have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _have_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def _fps_mode_flag(cfr: bool = False) -> list[str]:
    """Return the modern '-fps_mode' flag if the installed FFmpeg supports
    it, otherwise fall back to the deprecated '-vsync'.  Auto-detected once
    per process.

    Args:
        cfr: if True, request constant-frame-rate mode ('cfr'); otherwise
            'passthrough' (preserve source timestamps).  When the caller
            supplies `-r N`, ffmpeg treats `-fps_mode passthrough` as
            contradictory; we therefore pick 'cfr' in that case.
    """
    global _FPS_MODE_CACHE
    if _FPS_MODE_CACHE is None:
        try:
            r = subprocess.run(
                ["ffmpeg", "-h"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            out = (r.stdout or "") + (r.stderr or "")
            if "-fps_mode" in out:
                _FPS_MODE_CACHE = "fps_mode"
            elif "-vsync" in out:
                _FPS_MODE_CACHE = "vsync"
            else:
                _FPS_MODE_CACHE = "fps_mode"
        except Exception:
            _FPS_MODE_CACHE = "fps_mode"
    supports = _FPS_MODE_CACHE

    if supports == "fps_mode":
        return ["-fps_mode", "cfr" if cfr else "passthrough"]
    return ["-vsync", "1" if cfr else "0"]


def get_video_info(video_path: str) -> dict:
    """Return basic video metadata: fps, width, height, duration, has_audio."""
    if not _have_ffprobe():
        raise RuntimeError("ffprobe not found.  Install FFmpeg and ensure it is on PATH.")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        video_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out after {exc.timeout}s") from exc
    data = json.loads(result.stdout)

    stream = data.get("streams", [{}])[0]
    fmt = data.get("format", {})

    # r_frame_rate is given as "30/1" - reduce to a float.
    num, den = map(int, stream.get("r_frame_rate", "30/1").split("/"))
    fps = num / den if den else 30.0

    return {
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": fps,
        "duration": float(fmt.get("duration", 0.0) or 0.0),
    }


# ---------------------------------------------------------------------- #
# Frame extraction
# ---------------------------------------------------------------------- #
def extract_frames(
    video_path: str,
    output_dir: str,
    fps: int | None = None,
    quality: int = 1,
) -> int:
    """Extract every frame from a video as PNGs.

    Returns the number of frames written.
    """
    if not _have_ffmpeg():
        raise RuntimeError("ffmpeg not found on PATH.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i",
        video_path,
        *_fps_mode_flag(cfr=fps is not None),
        "-q:v",
        str(quality),
        "-start_number",
        "0",
    ]
    if fps:
        cmd.extend(["-r", str(fps)])
    cmd.append(str(output_dir / "frame_%08d.png"))

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg frame-extraction timed out after {exc.timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode(errors="replace")[-500:]
        raise RuntimeError(
            f"ffmpeg frame-extraction failed (code {exc.returncode}): {err}"
        ) from exc

    return len(list(output_dir.glob("frame_*.png")))


# ---------------------------------------------------------------------- #
# Audio extraction
# ---------------------------------------------------------------------- #
def extract_audio(video_path: str, output_path: str) -> bool:
    """Copy the audio stream out of a video without re-encoding.

    Returns True if an audio stream was found and copied.
    """
    if not _have_ffmpeg():
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "copy",
        output_path,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg audio extraction timed out; treating as no audio")
        return False
    except Exception as exc:
        log.warning("ffmpeg audio extraction failed: %s", exc)
        return False

    return result.returncode == 0 and Path(output_path).exists()


# ---------------------------------------------------------------------- #
# Video encoding
# ---------------------------------------------------------------------- #
def encode_video(
    frames_dir: str,
    output_path: str,
    fps: float = 30.0,
    audio_path: str | None = None,
    crf: int = 18,
    preset: str = "slow",
) -> None:
    """Re-encode a frames folder back to a video, optionally muxing audio."""
    if not _have_ffmpeg():
        raise RuntimeError("ffmpeg not found on PATH.")

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(Path(frames_dir) / "frame_%08d.png"),
    ]
    if audio_path and Path(audio_path).exists():
        cmd.extend(["-i", audio_path])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )

    if audio_path and Path(audio_path).exists():
        cmd.extend(["-c:a", "aac"])

    cmd.extend(["-movflags", "+faststart", output_path])

    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg encode timed out after {exc.timeout}s") from exc
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode(errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg encode failed (code {exc.returncode}): {err}") from exc
