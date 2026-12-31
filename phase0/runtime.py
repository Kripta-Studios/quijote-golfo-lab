"""Serialize local CUDA jobs with the shared atomic lock."""

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts"


@contextmanager
def gpu_lock(path: Path = ARTIFACTS / "gpu.lock") -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    delay = 0.25
    while True:
        try:
            stream = path.open("x")
            break
        except FileExistsError:
            time.sleep(delay)
            delay = min(5.0, delay * 1.5)
    try:
        with stream:
            stream.write(f"{os.getpid()}\n")
        yield
    finally:
        path.unlink()


if __name__ == "__main__":
    with gpu_lock():
        sys.exit(subprocess.call([sys.executable, *sys.argv[1:]]))
