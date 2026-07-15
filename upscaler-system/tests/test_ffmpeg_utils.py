"""Smoke tests for utils.ffmpeg_utils.

These tests are skipped automatically when FFmpeg is not on PATH.
Mark with `@pytest.mark.ffmpeg` so they can be excluded with `-m "not ffmpeg"`.
"""

import subprocess

import pytest

from utils.ffmpeg_utils import (
    _have_ffmpeg,
    _have_ffprobe,
    encode_video,
    extract_audio,
    extract_frames,
    get_video_info,
)

pytestmark = pytest.mark.skipif(
    not _have_ffmpeg() or not _have_ffprobe(),
    reason="ffmpeg/ffprobe not on PATH",
)


@pytest.fixture
def sample_video(tmp_path):
    """Generate a 1-second 64x64 test video with audio, return its path."""
    video = tmp_path / "src.mp4"
    r = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=64x64:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        capture_output=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-500:]
    return video


def test_get_video_info(sample_video):
    info = get_video_info(str(sample_video))
    assert info["width"] == 64
    assert info["height"] == 64
    assert abs(info["fps"] - 10.0) < 0.01
    assert 0.5 < info["duration"] < 1.5


def test_extract_frames_modern_fps_mode(sample_video, tmp_path):
    """Regression test for the -vsync bug: extract_frames must work on
    modern FFmpeg (>= 5.0) where -vsync was removed."""
    out_dir = tmp_path / "frames"
    n = extract_frames(str(sample_video), str(out_dir), fps=10)
    assert n > 0, "no frames extracted (regression on -vsync fix)"
    files = list(out_dir.glob("frame_*.png"))
    assert len(files) == n
    # Each frame should be a valid PNG
    assert all(f.stat().st_size > 0 for f in files)


def test_extract_frames_creates_output_dir(sample_video, tmp_path):
    out_dir = tmp_path / "deep" / "nested" / "frames"
    extract_frames(str(sample_video), str(out_dir), fps=10)
    assert out_dir.exists()


def test_encode_video_roundtrip(sample_video, tmp_path):
    """Encode frames back to a video, verify it can be probed."""
    frames_dir = tmp_path / "frames"
    extract_frames(str(sample_video), str(frames_dir), fps=10)

    out_mp4 = tmp_path / "out.mp4"
    encode_video(str(frames_dir), str(out_mp4), fps=10.0)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0

    info = get_video_info(str(out_mp4))
    assert info["width"] == 64
    assert info["height"] == 64


def test_extract_audio_copies_stream(sample_video, tmp_path):
    out = tmp_path / "audio.aac"
    ok = extract_audio(str(sample_video), str(out))
    assert ok, "audio extraction failed"
    assert out.exists()
    assert out.stat().st_size > 0


def test_subprocess_timeout_protection(monkeypatch, sample_video, tmp_path):
    """Sanity check: passing an impossibly small timeout must raise
    RuntimeError (wrapping TimeoutExpired), not hang forever."""
    import utils.ffmpeg_utils as fu

    monkeypatch.setattr(fu, "SUBPROCESS_TIMEOUT_SECONDS", 0.001)
    out_dir = tmp_path / "frames"
    with pytest.raises(RuntimeError, match="timed out"):
        extract_frames(str(sample_video), str(out_dir), fps=10)
