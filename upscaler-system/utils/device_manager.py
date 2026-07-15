"""
utils/device_manager.py

Detect every compute device the AI upscaler can run on and pick the best
one given the user's preference.

Detection order (highest priority first):
    1. NVIDIA CUDA   - torch.cuda
    2. Apple MPS     - torch.backends.mps (macOS Apple Silicon)
    3. DirectML      - torch_directml (Windows Intel UHD / AMD iGPU,
                       OPTIONAL pip install; lazy imported)
    4. CPU           - always available

All backends are detected without crashing if a dependency is missing -
the function simply returns fewer options.  This way an NVIDIA box never
tries to import `torch_directml` at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------- #
# Public types
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeviceInfo:
    """One compute device that the AI upscaler can use."""

    id: str  # canonical torch device string, e.g. "cuda:0", "mps", "dml", "cpu"
    label: str  # human-readable label for the UI
    half_precision: bool  # True if FP16 is safe + beneficial on this device
    backend: str  # "cuda" | "mps" | "directml" | "cpu"


# ---------------------------------------------------------------------- #
# Per-backend enumerators
# ---------------------------------------------------------------------- #
def _enumerate_cuda() -> list[DeviceInfo]:
    """List every visible NVIDIA GPU."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []

    out: list[DeviceInfo] = []
    count = torch.cuda.device_count()
    for i in range(count):
        try:
            name = torch.cuda.get_device_name(i)
        except Exception:
            name = f"NVIDIA GPU {i}"
        out.append(
            DeviceInfo(
                id=f"cuda:{i}",
                label=f"{name} (CUDA)",
                half_precision=True,
                backend="cuda",
            )
        )
    return out


def _enumerate_mps() -> list[DeviceInfo]:
    """Apple Silicon MPS - PyTorch built-in since 2.0."""
    try:
        import torch
    except ImportError:
        return []
    try:
        if not torch.backends.mps.is_available():
            return []
    except Exception:
        return []
    # Deliberately half_precision=False - MPS FP16 in RRDB blocks
    # produces faint banding on dark areas; keep it conservative.
    return [
        DeviceInfo(
            id="mps",
            label="Apple Silicon GPU (MPS)",
            half_precision=False,
            backend="mps",
        )
    ]


def _enumerate_directml() -> list[DeviceInfo]:
    """DirectML adapters - requires the optional `torch-directml` package."""
    try:
        import torch_directml  # type: ignore
    except Exception:
        return []

    out: list[DeviceInfo] = []
    try:
        count = torch_directml.device_count()
    except Exception:
        return out
    for i in range(count):
        try:
            dev = torch_directml.device(i)
            device_id = str(dev)  # "privateuseone:0"
            name = getattr(torch_directml, "device_name", lambda _: None)(i)
            if not name:
                name = str(dev).strip() or f"DirectML adapter {i}"
        except Exception:
            device_id = f"privateuseone:{i}"
            name = f"DirectML adapter {i}"
        out.append(
            DeviceInfo(
                id=device_id,
                label=f"{name} (DirectML)",
                half_precision=False,  # FP16 in RRDB unreliable on DirectML
                backend="directml",
            )
        )
    return out


def _enumerate_cpu() -> list[DeviceInfo]:
    """Always-available CPU fallback."""
    return [
        DeviceInfo(
            id="cpu",
            label="CPU (slow, always works)",
            half_precision=False,
            backend="cpu",
        )
    ]


# ---------------------------------------------------------------------- #
# Public API
# ---------------------------------------------------------------------- #
def enumerate_devices() -> list[DeviceInfo]:
    """Return every usable device, in priority order (best first).

    CUDA first, then MPS, then DirectML, then CPU.  Within CUDA the lower
    indices come first (cuda:0 before cuda:1) because most users put
    their strongest card at index 0.
    """
    devices: list[DeviceInfo] = []
    devices.extend(_enumerate_cuda())
    devices.extend(_enumerate_mps())
    devices.extend(_enumerate_directml())
    if not devices or all(d.id != "cpu" for d in devices):
        devices.extend(_enumerate_cpu())
    return devices


def get_default_device() -> str:
    """Return the id of the highest-priority available device."""
    devs = enumerate_devices()
    return devs[0].id if devs else "cpu"


def pick_device(preference: str | None = None) -> tuple[str, str, bool]:
    """Resolve a device preference to `(device_string, label, supports_half)`.

    Args:
        preference: One of:
            * None / "" - pick the highest-priority available device.
            * A device id from `enumerate_devices()` (e.g. "cuda:0", "privateuseone:0").
            * "cpu" - force CPU.
            * "cuda" - first CUDA device, or fall back if no CUDA available.

    Returns:
        Tuple `(device_string, display_label, half_precision_supported)`.
        `device_string` is a plain `str` (matches the existing
        `AIUpscaler.device` type), not a `torch.device`.
    """
    devices = enumerate_devices()

    # Resolve the preference.
    pref = (preference or "").strip().lower()

    if not pref:
        chosen = devices[0] if devices else _enumerate_cpu()[0]
    elif pref == "cpu":
        chosen = next((d for d in devices if d.id == "cpu"), _enumerate_cpu()[0])
    elif pref == "cuda":
        chosen = next((d for d in devices if d.backend == "cuda"), None) or (
            devices[0] if devices else _enumerate_cpu()[0]
        )
    else:
        # Exact id match (e.g. "cuda:1", "dml:0", "mps").
        match = next((d for d in devices if d.id == pref), None)
        if match is None:
            log.warning(
                "Requested device '%s' not found; falling back to '%s'.",
                pref,
                devices[0].id if devices else "cpu",
            )
            chosen = devices[0] if devices else _enumerate_cpu()[0]
        else:
            chosen = match

    return chosen.id, chosen.label, chosen.half_precision


def get_setup_guide() -> str:
    """Return a markdown string with device setup guidance for the Settings UI."""
    import torch

    lines = []
    lines.append(f"**PyTorch version:** {torch.__version__}")
    lines.append(f"**CUDA available:** {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"**CUDA devices:** {torch.cuda.device_count()}")

    try:
        import torch_directml  # type: ignore

        lines.append(f"**DirectML:** installed ({torch_directml.device_count()} adapter(s))")
    except ImportError:
        lines.append(
            "**DirectML:** not installed - [install guide](https://github.com/microsoft/DirectML)"
        )

    lines.append(
        "\n**Need a GPU?** If you have an Intel UHD / AMD integrated GPU on Windows,\n"
        "install Python 3.11, then run:\n\n"
        "```\npip install torch-directml\n```\n\n"
        "The upscaler will automatically detect and use it."
    )
    return "\n".join(lines)


def suggest_tile_size(device_id: str) -> int:
    """Return a sensible default tile size for the given device.

    CPU benefits from full-image processing (no tiling overhead).
    DirectML uses moderate tiling for iGPU memory limits.
    CUDA handles full image.

    Args:
        device_id: Device string (cuda:N, privateuseone:N, cpu).
    """
    if device_id.startswith("privateuseone"):
        return 512
    return 0  # full image for CUDA and CPU
