"""
utils/config.py

Project-local settings persistence for the AI Super Upscaler.

Stores user preferences (currently: device selection) in a JSON file at the
repository root.  The file is gitignored so each user / checkout keeps its
own preferences and the file never gets committed accidentally.

Design rules:
    * `load_config()` MUST NOT raise on a missing / malformed / unreadable
      file.  Worst case it returns `{}` and the app falls back to defaults.
    * `save_config()` writes atomically (tmp file + `os.replace`) so a crash
      or concurrent reader can never observe a half-written config.
    * `set_device_preference()` validates against the live device list so
      a stale or invalid choice can never be persisted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------- #
# Paths
# ---------------------------------------------------------------------- #
# <repo_root>/config.json  -- one level up from utils/.
CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "config.json"
DEFAULT_CONFIG: dict[str, Any] = {"version": 1, "device": None}


# ---------------------------------------------------------------------- #
# Low-level read / write
# ---------------------------------------------------------------------- #
def load_config() -> dict:
    """Return the on-disk config, or `{}` on any error.

    Never raises.  A corrupt / missing / unreadable config file is treated
    as "use defaults" so the app can always boot.
    """
    if not CONFIG_PATH.exists():
        return {}
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def save_config(cfg: dict) -> None:
    """Write `cfg` to CONFIG_PATH atomically.

    Writes to a sibling tmp file first and then `os.replace`s it onto
    CONFIG_PATH.  `os.replace` is atomic on both Windows and POSIX, so a
    reader can never observe a half-written file.
    """
    tmp_path = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_path, CONFIG_PATH)


def get_or_create_config_path() -> Path:
    """Return CONFIG_PATH, creating an empty default file if missing."""
    if not CONFIG_PATH.exists():
        save_config(dict(DEFAULT_CONFIG))
    return CONFIG_PATH


# ---------------------------------------------------------------------- #
# Typed accessors
# ---------------------------------------------------------------------- #
def get_device_preference() -> str | None:
    """Return the persisted device ID (e.g. "cuda:0", "dml:0", "cpu") or None."""
    return load_config().get("device")


def set_device_preference(device: str) -> None:
    """Persist the user's device choice.

    Validates against the currently enumerated devices plus the "cpu"
    fallback.  Raises `ValueError` for unknown IDs so the UI handler in
    app.py can surface a clean error message.
    """
    # Local import to avoid a hard dependency from utils on utils.device_manager.
    from utils.device_manager import enumerate_devices

    valid_ids = {d.id for d in enumerate_devices()} | {"cpu"}
    if device not in valid_ids:
        raise ValueError(f"Unknown device '{device}'. Available: {sorted(valid_ids)}")

    cfg = load_config()
    cfg["version"] = cfg.get("version", DEFAULT_CONFIG["version"])
    cfg["device"] = device
    save_config(cfg)
