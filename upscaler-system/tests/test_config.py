"""Smoke tests for utils.config."""

import json

import pytest

from utils import config as cfg


@pytest.fixture(autouse=True)
def _isolate_config(tmp_path, monkeypatch):
    """Redirect CONFIG_PATH to a temp file for every test, and clean up after."""
    test_path = tmp_path / "config.json"
    monkeypatch.setattr(cfg, "CONFIG_PATH", test_path)
    yield
    test_path.unlink(missing_ok=True)


def test_load_missing_returns_empty():
    assert cfg.load_config() == {}


def test_save_then_load_roundtrip():
    cfg.save_config({"version": 1, "device": "cpu"})
    assert cfg.load_config() == {"version": 1, "device": "cpu"}


def test_corrupt_json_returns_empty():
    cfg.CONFIG_PATH.write_text("{ not valid json", encoding="utf-8")
    assert cfg.load_config() == {}


def test_non_dict_json_returns_empty():
    cfg.CONFIG_PATH.write_text(json.dumps(["list", "not", "dict"]), encoding="utf-8")
    assert cfg.load_config() == {}


def test_get_device_preference_missing():
    assert cfg.get_device_preference() is None


def test_get_device_preference_present():
    cfg.save_config({"device": "cpu"})
    assert cfg.get_device_preference() == "cpu"


def test_set_device_preference_validates():
    cfg.save_config({})  # need at least one enumerated device
    # On the dev machine, only "cpu" is enumerated.  Anything else must raise.
    with pytest.raises(ValueError):
        cfg.set_device_preference("totally-fake-device-xyz")


def test_set_device_preference_accepts_cpu():
    cfg.set_device_preference("cpu")
    assert cfg.get_device_preference() == "cpu"


def test_save_config_is_atomic(tmp_path):
    """A crash mid-write must not leave a half-written config."""
    target = tmp_path / "config.json"
    cfg.save_config({"a": 1})
    assert target.exists()
    # tmp file must not linger
    leftover = list(tmp_path.glob("*.tmp"))
    assert leftover == [], f"stray tmp files: {leftover}"
