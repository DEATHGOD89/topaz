"""Smoke tests for utils.temporal_fix."""

from pathlib import Path

import numpy as np
from PIL import Image

from utils.temporal_fix import apply_temporal_smooth


def _make_frames(directory: Path, count: int, base_value: int = 0) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        arr = np.full((32, 32, 3), (base_value + i * 50) % 256, dtype=np.uint8)
        path = directory / f"frame_{i:08d}.png"
        Image.fromarray(arr).save(path)
        paths.append(path)
    return paths


def test_apply_temporal_smooth_creates_output_dir(tmp_path):
    indir = tmp_path / "in"
    outdir = tmp_path / "out"  # does not exist yet
    _make_frames(indir, 3)

    apply_temporal_smooth(indir, outdir, strength=2, backend="numpy")
    assert outdir.exists()
    assert len(list(outdir.glob("frame_*.png"))) == 3


def test_apply_temporal_smooth_strength_zero_is_identity(tmp_path):
    """At strength=0 the central weight is 1.0 and the sides are 0,
    so the smoothed frame must equal the original."""
    indir = tmp_path / "in"
    outdir = tmp_path / "out"
    _make_frames(indir, 3, base_value=100)  # frames at 100, 150, 200

    apply_temporal_smooth(indir, outdir, strength=0, backend="numpy")

    # Middle frame is index 1 -> value 150.  Identity must preserve it.
    middle = np.array(Image.open(outdir / "frame_00000001.png").convert("RGB"))
    assert middle[0, 0, 0] == 150


def test_apply_temporal_smooth_blends_neighbors(tmp_path):
    """At strength=2 the weights are 0.15/0.7/0.15; check the middle pixel
    of the middle frame matches the expected weighted average."""
    indir = tmp_path / "in"
    outdir = tmp_path / "out"
    _make_frames(indir, 5, base_value=0)  # values 0, 50, 100, 150, 200

    apply_temporal_smooth(indir, outdir, strength=2, backend="numpy")

    middle = np.array(Image.open(outdir / "frame_00000002.png").convert("RGB"))
    # weights 0.15*prev + 0.7*curr + 0.15*next = 0.15*50 + 0.7*100 + 0.15*150
    expected = int(round(0.15 * 50 + 0.7 * 100 + 0.15 * 150))
    assert middle[0, 0, 0] == expected, (middle[0, 0, 0], expected)


def test_apply_temporal_smooth_first_and_last_unchanged(tmp_path):
    """First and last frames have no neighbours on one side; the public API
    must pass them through unchanged."""
    indir = tmp_path / "in"
    outdir = tmp_path / "out"
    _make_frames(indir, 5, base_value=0)  # 0, 50, 100, 150, 200

    apply_temporal_smooth(indir, outdir, strength=2, backend="numpy")

    first = np.array(Image.open(outdir / "frame_00000000.png").convert("RGB"))
    last = np.array(Image.open(outdir / "frame_00000004.png").convert("RGB"))
    assert first[0, 0, 0] == 0
    assert last[0, 0, 0] == 200


def test_apply_temporal_smooth_auto_falls_back_when_no_vapoursynth(tmp_path):
    """backend='auto' on a machine without VapourSynth must NOT raise -
    it silently falls back to numpy."""
    indir = tmp_path / "in"
    outdir = tmp_path / "out"
    _make_frames(indir, 3)

    # Should not raise.
    apply_temporal_smooth(indir, outdir, strength=1, backend="auto")
    assert len(list(outdir.glob("frame_*.png"))) == 3


def test_apply_temporal_smooth_no_frames_returns_empty(tmp_path):
    """Empty input dir must not crash."""
    indir = tmp_path / "in"
    outdir = tmp_path / "out"
    indir.mkdir()

    apply_temporal_smooth(indir, outdir, strength=2, backend="numpy")
    assert outdir.exists()
    assert list(outdir.glob("frame_*.png")) == []
