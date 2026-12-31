"""Frozen ByteLevel vocabulary and prefix-limited Minigolfo training rows."""

import json
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def _find_lab_root(start: Path) -> Path:
    for parent in start.resolve().parents:
        if (parent / "parametro-golfo").is_dir():
            return parent
    return start.resolve().parents[1]


LAB = _find_lab_root(Path(__file__))
TOKENIZER = LAB / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
TRAIN = LAB / "datos/data/train-00000-of-00004.parquet"
OUTPUT = LAB / "artifacts/phase0"
VOCAB_SIZE = 16384
ROW_WIDTH = 1001
Rows = NDArray[np.uint16]


def token_bytes(path: str | Path = TOKENIZER) -> list[bytes]:
    """Invert the ByteLevel printable alphabet without lossy UTF-8 decoding."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    vocab = config["model"]["vocab"]
    if (len(vocab), vocab["<bos>"], vocab["<eos>"]) != (VOCAB_SIZE, 0, 1):
        raise ValueError("Expected the frozen spanislm-16k vocabulary")
    alphabet = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(i): i for i in alphabet}
    for i in range(256):
        if i not in alphabet:
            decoder[chr(256 + len(decoder) - len(alphabet))] = i
    result = [b""] * VOCAB_SIZE
    for token, idx in vocab.items():
        if idx >= 2:
            result[idx] = bytes(map(decoder.__getitem__, token))
    if not all(result[2:]):
        raise ValueError("Invalid token IDs")
    return result


def batches(path: str | Path = TRAIN, n_rows: int | None = None) -> Iterator[Rows]:
    """Stream only the requested prefix, in Parquet order."""
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as file:
        total = file.metadata.num_rows
        remaining = total if n_rows is None else n_rows
        if not 0 <= remaining <= total:
            raise ValueError("Prefix outside shard")
        if remaining == 0:
            return
        groups = (
            file.iter_batches(batch_size=2048, columns=["tokens"], row_groups=[i])
            for i in range(file.num_row_groups)
        )
        for batch in chain.from_iterable(groups):
            col = batch.column(0).slice(0, remaining)
            if col.null_count or not np.all(
                col.value_lengths().to_numpy() == ROW_WIDTH
            ):
                raise ValueError("Expected 1001 tokens per row")
            values = col.flatten().to_numpy()
            if values.dtype != np.uint16 or values.max() >= VOCAB_SIZE:
                raise ValueError("Expected uint16 token IDs in vocabulary")
            yield values.reshape(-1, ROW_WIDTH)
            remaining -= len(col)
            if remaining == 0:
                return
        raise EOFError("Incomplete training prefix")


def read_rows(path: str | Path = TRAIN, n_rows: int | None = None) -> Rows:
    from pyarrow.parquet import ParquetFile

    if n_rows is None:
        with ParquetFile(path) as file:
            n_rows = file.metadata.num_rows
    source = batches(path, n_rows)
    first = next(source, None)
    if first is None:
        return np.empty((0, ROW_WIDTH), dtype=np.uint16)
    rows = np.empty((n_rows, ROW_WIDTH), dtype=np.uint16)
    rows[: len(first)] = first
    offset = len(first)
    for batch in source:
        rows[offset : offset + len(batch)] = batch
        offset += len(batch)
    return rows
