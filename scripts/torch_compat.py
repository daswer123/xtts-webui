"""PyTorch 2.6+ compatibility helpers for loading legacy XTTS / RVC / Resemble checkpoints.

PyTorch 2.6 changed ``torch.load(..., weights_only=...)`` default from ``False`` to ``True``,
which breaks loading Coqui XTTS-v2, Resemble Enhance, WhisperX, and Silero checkpoints.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

_PATCHED = False
_ORIGINAL_TORCH_LOAD = None


def register_xtts_safe_globals() -> None:
    """Register XTTS config dataclasses with torch.serialization.add_safe_globals if available."""
    try:
        import torch
    except ImportError:
        return

    add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        return

    safe_classes = []
    candidates = [
        ("TTS.tts.configs.xtts_config", "XttsConfig"),
        ("TTS.tts.models.xtts", "XttsAudioConfig"),
        ("TTS.tts.models.xtts", "XttsArgs"),
        ("TTS.config.shared_configs", "BaseDatasetConfig"),
    ]
    for module_name, attr_name in candidates:
        try:
            mod = __import__(module_name, fromlist=[attr_name])
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                safe_classes.append(cls)
        except Exception:
            continue

    if safe_classes:
        try:
            add_safe_globals(safe_classes)
        except Exception as exc:
            logger.debug("Could not register XTTS safe globals: %s", exc)


def _supports_weights_only(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
        return "weights_only" in sig.parameters
    except (TypeError, ValueError):
        return False


def patch_torch_load() -> bool:
    """Idempotently patch ``torch.load`` so ``weights_only`` defaults to ``False`` on PyTorch 2.6+.

    Explicit ``weights_only=...`` passed by callers is always respected.
    Returns ``True`` if patched (or already patched), ``False`` if ``torch`` is unavailable.
    """
    global _PATCHED, _ORIGINAL_TORCH_LOAD

    if _PATCHED:
        return True

    try:
        import torch
    except ImportError:
        return False

    register_xtts_safe_globals()

    orig_load = torch.load
    if getattr(orig_load, "_xtts_webui_patched", False):
        _PATCHED = True
        return True

    _ORIGINAL_TORCH_LOAD = orig_load
    supports_wo = _supports_weights_only(orig_load)

    @functools.wraps(orig_load)
    def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
        if supports_wo and "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    _compat_torch_load._xtts_webui_patched = True  # type: ignore[attr-defined]
    torch.load = _compat_torch_load
    _PATCHED = True
    return True


def safe_torch_load(*args: Any, **kwargs: Any) -> Any:
    """Load a checkpoint with ``weights_only=False`` by default when supported by PyTorch."""
    import torch

    patch_torch_load()
    if _supports_weights_only(torch.load) and "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return torch.load(*args, **kwargs)
