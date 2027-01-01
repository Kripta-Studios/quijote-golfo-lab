"""Use the same exclusive lock for Phase 0 and Quijote-X CUDA work."""

from contextlib import AbstractContextManager
from pathlib import Path

from quijote_x.gpu_lock import gpu_lock as acquire

from .corpus import OUTPUT


def gpu_lock(path: Path = OUTPUT.parent / "gpu.lock") -> AbstractContextManager[None]:
    return acquire(path)
