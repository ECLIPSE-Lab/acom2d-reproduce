"""Pick a compute device."""
from __future__ import annotations


def pick(prefer: str = "cuda") -> tuple[str, bool]:
    """Return (device, is_gpu). Fall back to the CPU if no GPU exists."""
    if prefer == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda", True
        except ImportError:
            pass
    return "cpu", False
