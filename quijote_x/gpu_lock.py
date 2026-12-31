"""Coordinate local CUDA runs with the other CervantesLab worktrees."""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def gpu_lock(path: Path) -> Iterator[None]:
    while True:
        try:
            file = path.open("x", encoding="ascii")
            break
        except FileExistsError:
            time.sleep(0.25)
    try:
        with file:
            file.write(str(os.getpid()))
        yield
    finally:
        path.unlink()
