"""Smoke tests for utils.device_manager."""

from utils.device_manager import (
    DeviceInfo,
    enumerate_devices,
    get_default_device,
    pick_device,
)


def test_enumerate_devices_always_includes_cpu():
    devs = enumerate_devices()
    assert isinstance(devs, list)
    assert len(devs) >= 1
    assert any(d.id == "cpu" for d in devs), "CPU must always be enumerated"
    assert all(isinstance(d, DeviceInfo) for d in devs)


def test_get_default_device_is_first():
    devs = enumerate_devices()
    assert get_default_device() == devs[0].id


def test_pick_device_none_returns_first():
    devs = enumerate_devices()
    chosen = pick_device(None)
    assert chosen[0] == devs[0].id


def test_pick_device_empty_string_returns_first():
    devs = enumerate_devices()
    chosen = pick_device("")
    assert chosen[0] == devs[0].id


def test_pick_device_cpu_returns_cpu():
    device_str, label, supports_half = pick_device("cpu")
    assert device_str == "cpu"
    assert isinstance(label, str)
    assert supports_half is False


def test_pick_device_unknown_falls_back_gracefully():
    # Should NOT raise - returns whatever's available.
    device_str, label, _ = pick_device("this-device-does-not-exist")
    assert isinstance(device_str, str)
    assert isinstance(label, str)


def test_pick_device_returns_correct_types():
    res = pick_device(None)
    assert isinstance(res, tuple) and len(res) == 3
    assert isinstance(res[0], str)
    assert isinstance(res[1], str)
    assert isinstance(res[2], bool)


def test_enumerate_devices_priority_order():
    """CUDA must come before MPS, MPS before DirectML, DirectML before CPU."""
    devs = enumerate_devices()
    backends = [d.backend for d in devs]
    # If multiple backends are present, ordering must follow the priority list.
    priority = {"cuda": 0, "mps": 1, "directml": 2, "cpu": 3}
    if len(set(backends)) > 1:
        indices = [priority[b] for b in backends]
        assert indices == sorted(indices), f"backends out of order: {backends}"


def test_cpu_is_never_first_unless_only_option():
    """If any GPU backend exists, CPU must come last (lowest priority)."""
    devs = enumerate_devices()
    gpu_backends = {"cuda", "mps", "directml"}
    has_gpu = any(d.backend in gpu_backends for d in devs)
    if has_gpu:
        assert (
            devs[-1].backend == "cpu"
        ), f"CPU must be last when GPUs are present; got {[d.backend for d in devs]}"
