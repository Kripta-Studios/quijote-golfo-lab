"""Rebuild both tables from shard zero. Fit once and calibrate within each prefix."""

from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from train import dist_align

from .corpus import OUTPUT, TOKENIZER, TRAIN, VOCAB_SIZE, batches


def histogram(
    rows: np.ndarray, ends: np.ndarray, labels: np.ndarray, vocab: int
) -> np.ndarray:
    """Map exclusive row-relative segment ends to token strata, including EOS."""
    width = rows.shape[1]
    lengths = np.diff(ends.astype(np.int32), prepend=0)
    lengths[1:][ends[:-1] == width] += width
    keys = np.repeat(labels.astype(np.int32) * vocab, lengths)
    keys += rows.ravel()
    return np.bincount(keys, minlength=8 * vocab).reshape(8, vocab)


def log_odds(counts: np.ndarray, eps: float = 1e-8) -> Tensor:
    total = counts.sum(0)
    global_p = total / total.sum()
    local = counts / counts.sum(1, keepdims=True).clip(min=1)
    odds = np.log((local + eps) / (global_p + eps)).clip(-2, 2)
    return torch.from_numpy(np.vstack([np.zeros_like(global_p), odds])).float()


def build() -> None:
    start = perf_counter()
    segments = dist_align.build(TRAIN, TOKENIZER)
    offsets = np.r_[0, segments.counts].cumsum()
    for size, path in (
        (375000, OUTPUT / "cal375k/domain_tilts_375k.safetensors"),
        (500000, OUTPUT / "domain_tilts_500k.safetensors"),
    ):
        n = offsets[size]
        lengths = dist_align._lengths(offsets[: size + 1], segments.ends[:n])
        wiki = dist_align._calibrate(segments.wiki[:n], lengths)
        web = (wiki < 0.5) & (segments.gaz[:n] < 0.5)
        labels = 2 * segments.lang[:n] + web
        counts = np.zeros((8, VOCAB_SIZE), dtype=np.int64)
        cursor = 0
        for rows in batches(TRAIN, size):
            sl = slice(offsets[cursor], offsets[cursor + len(rows)])
            counts += histogram(rows, segments.ends[sl], labels[sl], VOCAB_SIZE)
            cursor += len(rows)
        if cursor != size or counts.sum() != size * 1001:
            raise ValueError("Incomplete prefix")
        table = log_odds(counts)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"tilts": table},
            path,
            metadata={
                "rows": str(size),
                "shard": TRAIN.name,
                "counts": str(counts.sum(1).tolist()),
            },
        )
        print(path, counts.sum(1), table.std(), perf_counter() - start, flush=True)


if __name__ == "__main__":
    build()
