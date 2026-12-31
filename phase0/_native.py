"""Compile native CPU kernels once per source revision and machine."""

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

_EMBEDDED: dict[str, bytes] = {}


@cache
def library(name: str) -> ctypes.CDLL | None:
    root = Path(__file__).parent / "native"
    try:
        compiler = shutil.which("g++")
        if not compiler:
            raise FileNotFoundError("Building indexes requires GCC with OpenMP")
        try:
            return _compile(name, compiler, root / "__pycache__")
        except OSError:
            return _compile(
                name, compiler, Path(tempfile.gettempdir()) / "phase0_native"
            )
    except (OSError, subprocess.CalledProcessError):
        if name in {"fm_query", "morph"}:
            return None
        raise


def _compile(name: str, compiler: str, directory: Path) -> ctypes.CDLL:
    root = Path(__file__).parent / "native"
    source = root / f"{name}.cpp"
    win = os.name == "nt"
    flags = ["-O3", "-march=native", "-fopenmp", "-fPIC", "-DLIBSAIS_OPENMP"]
    key = hashlib.sha256(str((platform.processor(), compiler, flags)).encode())
    code = _EMBEDDED.get(name) or source.read_bytes()
    key.update(code)
    sais = root / "libsais/libsais16.c"
    if name == "fm":
        key.update(sais.read_bytes())
        key.update(sais.with_suffix(".h").read_bytes())
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / (f"{name}-{key.hexdigest()[:16]}" + (".dll" if win else ".so"))
    if not target.exists():
        with TemporaryDirectory(dir=directory) as tmp:
            out = Path(tmp) / target.name
            if name in _EMBEDDED:
                source = Path(tmp) / source.name
                source.write_bytes(code)
            link = [compiler, *flags, "-std=c++17", "-shared", source, "-o", out]
            if name == "fm":
                obj = Path(tmp) / "sais.o"
                subprocess.run(["gcc", *flags, "-c", sais, "-o", obj], check=True)
                link.append(obj)
            subprocess.run(link, check=True)
            try:
                out.replace(target)
            except PermissionError:
                if not target.exists():
                    raise
    if win:
        with os.add_dll_directory(str(Path(compiler).parent)):
            return ctypes.CDLL(str(target))
    return ctypes.CDLL(str(target))
