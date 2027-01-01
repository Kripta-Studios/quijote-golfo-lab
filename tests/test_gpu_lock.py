import os
import subprocess
import sys
from pathlib import Path

from quijote_x.gpu_lock import gpu_lock


def test_reclaim_crashed_owner(tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    owner = subprocess.Popen([sys.executable, "-c", "pass"])
    owner.wait(timeout=10)
    lock.write_text(str(owner.pid), encoding="ascii")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; from quijote_x.gpu_lock import gpu_lock\n"
                "with gpu_lock(Path(sys.argv[1])): pass"
            ),
            str(lock),
        ],
        check=True,
        timeout=45,
    )
    assert not lock.exists()


def test_live_owner(tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    with gpu_lock(lock):
        assert int(lock.read_text()) == os.getpid()
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from pathlib import Path; from quijote_x.gpu_lock import gpu_lock\n"
                    "p = Path(sys.argv[1]); print('ready', flush=True)\n"
                    "with gpu_lock(p): pass"
                ),
                str(lock),
            ],
            stdout=subprocess.PIPE,
        )
        assert child.stdout and child.stdout.readline().strip() == b"ready"
        import pytest

        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=0.6)
    assert child.wait(timeout=10) == 0
