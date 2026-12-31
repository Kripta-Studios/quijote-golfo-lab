"""Coordinate local CUDA runs with the other CervantesLab worktrees."""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def find_lab_root(start: Path | None = None) -> Path:
    origin = Path(__file__) if start is None else start
    for parent in origin.resolve().parents:
        if (parent / "parametro-golfo").is_dir():
            return parent
    return origin.resolve().parents[1]


@contextmanager
def gpu_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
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
