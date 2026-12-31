"""Stage the runtime beside a wrapper for verificar.py's Python-only code filter."""

import shutil
from pathlib import Path


def export_runtime(destination: str | Path) -> None:
    """Copy importable runtime modules and embed readable C++ query sources.

    Call from the checkpoint exporter. The wrapper can import .fm_index,
    .bpe_product_dfa and .morph_trie. Building new indexes still needs the repo.
    """
    src = Path(__file__).parent
    target = Path(destination)
    if src.resolve() == target.resolve():
        raise ValueError("Choose a separate checkpoint directory")
    target.mkdir(parents=True, exist_ok=True)
    for name in (
        "_buffers",
        "_cuda",
        "_fm_fallback",
        "bpe_product_dfa",
        "corpus",
        "fm_index",
        "morph_trie",
    ):
        shutil.copyfile(src / f"{name}.py", target / f"{name}.py")
    loader = (src / "_native.py").read_text(encoding="utf-8")
    for name in ("fm_query", "morph"):
        cpp = (src / f"native/{name}.cpp").read_text(encoding="utf-8")
        loader += f'\n_EMBEDDED["{name}"] = {cpp.encode("utf-8")!r}\n'
    (target / "_native.py").write_text(loader, encoding="utf-8")
