import sys
import types
from unittest.mock import MagicMock

import pytest

from scripts import torch_compat


def _make_fake_torch():
    fake_torch = types.ModuleType("torch")
    fake_serialization = types.ModuleType("torch.serialization")
    registered = []

    def add_safe_globals(items):
        registered.extend(items)

    fake_serialization.add_safe_globals = add_safe_globals
    fake_torch.serialization = fake_serialization

    calls = []

    def fake_load(f, map_location=None, weights_only=True, **kwargs):
        calls.append({"f": f, "map_location": map_location, "weights_only": weights_only, **kwargs})
        return {"loaded": f, "weights_only": weights_only}

    fake_torch.load = fake_load
    return fake_torch, calls, registered


def test_patch_torch_load_defaults_weights_only_false(monkeypatch):
    fake_torch, calls, _ = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(torch_compat, "_PATCHED", False)
    monkeypatch.setattr(torch_compat, "_ORIGINAL_TORCH_LOAD", None)

    assert torch_compat.patch_torch_load() is True
    # Idempotent second call
    assert torch_compat.patch_torch_load() is True

    res_default = fake_torch.load("model.pth", map_location="cpu")
    assert res_default["weights_only"] is False

    res_explicit = fake_torch.load("safe.pth", weights_only=True)
    assert res_explicit["weights_only"] is True
    assert len(calls) == 2


def test_safe_torch_load_uses_weights_only_false(monkeypatch):
    fake_torch, calls, _ = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(torch_compat, "_PATCHED", False)
    monkeypatch.setattr(torch_compat, "_ORIGINAL_TORCH_LOAD", None)

    res = torch_compat.safe_torch_load("resemble.pt", map_location="cpu")
    assert res == {"loaded": "resemble.pt", "weights_only": False}
    assert calls[0]["weights_only"] is False


def test_patch_torch_load_without_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(torch_compat, "_PATCHED", False)

    orig_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    assert torch_compat.patch_torch_load() is False
