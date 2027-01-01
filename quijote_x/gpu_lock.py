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


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER
        try:
            return kernel.WaitForSingleObject(wintypes.HANDLE(handle), 0) != 0
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def _guard(path: Path) -> Iterator[None]:
    # The OS releases this short-lived mutex even if a reaper crashes.
    with path.with_suffix(path.suffix + ".guard").open("a+b") as guard:
        if os.name == "nt":
            import msvcrt

            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(guard, fcntl.LOCK_EX)
        yield


@contextmanager
def gpu_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pid = str(os.getpid())
    while True:
        with _guard(path):
            try:
                owner = path.read_text(encoding="ascii").strip()
            except FileNotFoundError:
                owner = ""
            # Legacy writers briefly publish an empty file. Never steal it.
            if owner.isdecimal() and 0 < int(owner) < 2**31 and not _alive(int(owner)):
                path.unlink(missing_ok=True)
            if not path.exists():
                pending = path.with_suffix(path.suffix + ".pending")
                pending.write_text(pid, encoding="ascii")
                try:
                    os.link(pending, path)  # publish complete PID, no overwrite
                    break
                except FileExistsError:
                    pass
                finally:
                    pending.unlink()
        time.sleep(0.25)
    try:
        yield
    finally:
        with _guard(path):
            if path.read_text(encoding="ascii") == pid:
                path.unlink()
