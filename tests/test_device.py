import torch

from acom2d_repro import device


def test_device_fallback_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device.pick() == ("cpu", False)
