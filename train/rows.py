"""Absolute row cursors over the ordered Minigolfo or Golfo training shards."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from torch import Tensor


WIDTH = 1001
ROWS_PER_SHARD = 500_000


def shard_paths(directory: Path, golfo: bool = False) -> tuple[Path, ...]:
    return tuple(
        directory / f"train-{i:05d}-of-00004.parquet" for i in range(4 if golfo else 1)
    )


def ordered_shards(path: Path | Sequence[Path]) -> tuple[Path, ...]:
    paths = (path,) if isinstance(path, Path) else tuple(path)
    paths = tuple(p.resolve() for p in paths)
    if (
        not paths
        or paths != shard_paths(paths[0].parent, golfo=len(paths) == 4)
        or "bpb_heldout" in paths[0].as_posix().casefold()
    ):
        raise ValueError("Expected train shard 00000 or all four train shards in order")
    return paths


class ParquetRows:
    """Cache one row group and wrap only after the whole training prefix."""

    def __init__(self, path: Path | Sequence[Path], *, limit: int | None = None):
        self.groups: list[tuple[pq.ParquetFile, int]] = []
        sizes = []
        for shard in ordered_shards(path):
            file = pq.ParquetFile(shard)
            for i in range(file.num_row_groups):
                self.groups.append((file, i))
                sizes.append(file.metadata.row_group(i).num_rows)
        self.ends = np.cumsum(sizes, dtype=np.int64)
        self.nrows = sum(sizes) if limit is None else limit
        if not 1 <= self.nrows <= sum(sizes):
            raise ValueError("Training row limit outside available data")
        self.group = -1

    def __len__(self) -> int:
        return self.nrows

    def read(self, start: int, size: int, length: int) -> np.ndarray:
        if start < 0 or size < 0 or not 1 <= length < WIDTH:
            raise ValueError("Invalid training cursor, batch size or context length")
        result = np.empty((size, length + 1), dtype=np.int64)
        written = 0
        while written < size:
            row = (start + written) % len(self)
            index = int(self.ends.searchsorted(row, side="right"))
            if self.group != index:
                file, local = self.groups[index]
                data = (
                    file.read_row_group(local, columns=["tokens"])
                    .column(0)
                    .combine_chunks()
                )
                if data.null_count or not np.all(
                    pc.list_value_length(data).to_numpy() == WIDTH
                ):
                    raise ValueError(f"Expected exactly {WIDTH} token IDs per row")
                tokens = data.flatten()
                if tokens.null_count:
                    raise ValueError("Missing token ID")
                self.tokens = tokens.to_numpy().reshape(-1, WIDTH)
                self.group = index
            end = int(self.ends[index])
            n = min(size - written, min(end, len(self)) - row)
            i = row + len(self.tokens) - end
            result[written : written + n] = self.tokens[i : i + n, : length + 1]
            written += n
        return result

    def unigrams(self, vocab: int) -> Tensor:
        import torch

        counts = np.zeros(vocab, np.int64)
        for row in range(0, len(self), 2048):
            tokens = self.read(row, min(2048, len(self) - row), WIDTH - 1)
            counts += np.bincount(tokens.ravel(), minlength=vocab)
        return torch.from_numpy(counts).float()
