"""Coordinate with other local sessions via the shared exclusive lockfile."""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from .corpus import OUTPUT


@contextmanager
def gpu_lock() -> Iterator[None]:
    path = OUTPUT.parent / "gpu.lock"
    while True:
        try:
            lock = path.open("x", encoding="ascii")
        except FileExistsError:
            time.sleep(2)
        else:
            break
    try:
        with lock:
            lock.write(str(os.getpid()))
            lock.flush()
            yield
    finally:
        path.unlink()
