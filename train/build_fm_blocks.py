"""Build the 20 ordered CPU prefix blocks used by the local and cloud ladders."""

import argparse
from pathlib import Path

from phase0.fm_index import WaveletFMIndex
from quijote_x.gpu_lock import find_lab_root
from train.rows import WIDTH, ParquetRows, shard_paths


def build(root: Path, count: int) -> None:
    rows = ParquetRows(
        shard_paths(root / "datos/data", count == 2_000_000), limit=count
    )
    directory = root / f"artifacts/phase0/blocks_raw_{count}"
    directory.mkdir(parents=True, exist_ok=True)
    span = count // 20
    for i in range(20):
        target = directory / f"block_{i:02d}.safetensors"
        temp = target.with_suffix(".tmp.safetensors")
        if not target.exists():
            index = WaveletFMIndex.build_from_tokens(
                rows.read(i * span, span, WIDTH - 1)
            )
            index.save_pretrained(temp)
            del index
            temp.replace(target)
        if int(WaveletFMIndex.from_pretrained(target).cumulative[-1]) != span * (
            WIDTH + 1
        ):
            raise ValueError(f"Incorrect row count in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=find_lab_root())
    parser.add_argument(
        "--rows", type=int, choices=(100000, 500000, 2000000), default=100000
    )
    args = parser.parse_args()
    build(args.root, args.rows)
