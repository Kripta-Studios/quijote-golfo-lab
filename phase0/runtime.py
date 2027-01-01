"""Serialize local CUDA jobs with the shared atomic lock."""

import subprocess
import sys

from .corpus import LAB as ROOT
from .gpu_lock import gpu_lock

ARTIFACTS = ROOT / "artifacts"


if __name__ == "__main__":
    with gpu_lock():
        sys.exit(subprocess.call([sys.executable, *sys.argv[1:]]))
