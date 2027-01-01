import os
import subprocess
import sys
from pathlib import Path

import pytest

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
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=0.6)
    assert child.wait(timeout=10) == 0


def test_transient_denial_during_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "gpu.lock"
    read = Path.read_text
    unlink = Path.unlink
    blocked = {"read", "unlink"}

    def sometimes_busy(path: Path, encoding: str | None = None) -> str:
        if path == lock and "read" in blocked:
            blocked.remove("read")
            raise PermissionError("lock pending deletion")
        return read(path, encoding=encoding)

    def held_open(path: Path, missing_ok: bool = False) -> None:
        if path == lock and "unlink" in blocked:
            blocked.remove("unlink")
            raise PermissionError("reader still closing")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "read_text", sometimes_busy)
    monkeypatch.setattr(Path, "unlink", held_open)
    with gpu_lock(lock):
        assert read(lock) == str(os.getpid())
    assert not blocked and not lock.exists()


def test_permanent_denial_never_grants_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "gpu.lock"
    lock.write_text("123")

    def denied(path: Path, encoding: str | None = None) -> str:
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "read_text", denied)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises(PermissionError), gpu_lock(lock):
        pytest.fail("unreadable lock must not grant access")
    assert lock.read_bytes() == b"123"
