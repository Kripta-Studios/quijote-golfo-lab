"""Build the Mini or Golfo train-only spectral Chorus initialization on CPU."""

from argparse import ArgumentParser
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray
from safetensors.torch import save_file
from scipy.linalg import qr, svd
from scipy.sparse import csr_matrix, vstack
from torch import Tensor

from .chorus_engram import hash_ngrams, tokenizer_tables
from .config import QuijoteXConfig

SHARD = "train-00000-of-00004.parquet"
PRESETS = {
    "proxy100k": QuijoteXConfig.proxy_p100k,
    "mini": QuijoteXConfig.mini_final,
    "golfo": QuijoteXConfig.golfo_final,
}
VOCAB_SIZE = 16384
BUCKET_BITS = 5
BUCKETS = 1 << BUCKET_BITS
Rows = NDArray[np.uint16]
Keys = NDArray[np.uint64]


def train_rows(shard: Path, limit: int | None = None) -> Iterator[Rows]:
    if shard.resolve().name != SHARD:
        raise ValueError(f"Expected train shard {SHARD}")
    parquet = pq.ParquetFile(shard)
    for batch in parquet.iter_batches(columns=["tokens"], batch_size=5000):
        rows = batch.column(0)
        if not np.all(rows.value_lengths().to_numpy() == 1001):
            raise ValueError("Expected 1,001 token IDs per row")
        tokens = rows.flatten().to_numpy().reshape(len(rows), 1001)
        if tokens.dtype != np.uint16 or tokens.max() >= VOCAB_SIZE:
            raise ValueError("Expected 14-bit token IDs stored as uint16")
        if limit is None:
            yield tokens
        else:
            yield tokens[:limit]
            limit -= len(rows)
            if limit <= 0:
                return
    if limit:
        raise ValueError("Incomplete training prefix")


def ngrams(rows: Rows) -> Iterator[tuple[Keys, Rows]]:
    """Pack a leading 1 and n 14-bit IDs. EOS starts a new context."""
    key = rows[:, :-1].astype(np.uint64) + VOCAB_SIZE
    valid = np.ones_like(key, dtype=bool)
    for n in (2, 3, 4):
        token = rows[:, n - 1 : -1]
        key = (key[:, :-1] << 14) | token
        valid = valid[:, :-1] & (token != 1)
        yield key[valid], rows[:, n:][valid]


def partition(shard: Path, folder: Path, limit: int | None = None) -> None:
    """Keep all occurrences of each context together for exact external counting."""
    for batch, rows in enumerate(train_rows(shard, limit)):
        for keys, targets in ngrams(rows):
            bucket = (
                (keys * np.uint64(0x9E3779B97F4A7C15)) >> (64 - BUCKET_BITS)
            ).astype(np.uint8)
            order = np.argsort(bucket, kind="stable")
            boundaries = np.cumsum(np.bincount(bucket, minlength=BUCKETS))[:-1]
            for i, index in enumerate(np.split(order, boundaries)):
                with (folder / f"{i}.keys").open("ab") as f:
                    keys[index].tofile(f)
                with (folder / f"{i}.targets").open("ab") as f:
                    targets[index].tofile(f)
        if batch % 10 == 9:
            print(f"Partitioned {(batch + 1) * len(rows):,} rows", flush=True)


def _top(counts: NDArray[np.integer], limit: int) -> NDArray[np.intp]:
    if len(counts) <= limit:
        return np.arange(len(counts))
    cutoff = np.partition(counts, -limit)[-limit]
    above = np.flatnonzero(counts > cutoff)
    return np.concatenate(
        [above, np.flatnonzero(counts == cutoff)[: limit - len(above)]]
    )


def top_contexts(folder: Path, limit: int) -> Keys:
    """Return (context, count, partition, first target) sorted by partition."""
    best = np.empty((0, 4), dtype=np.uint64)
    for i in range(BUCKETS):
        keys = np.fromfile(folder / f"{i}.keys", dtype=np.uint64)
        targets = np.fromfile(folder / f"{i}.targets", dtype=np.uint16)
        if not len(keys):
            continue
        order = np.argsort(keys)
        targets[order].tofile(folder / f"{i}.ordered")
        del targets
        keys = keys[order]
        del order
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
        counts = np.diff(starts)
        selected = _top(counts, limit)
        candidates = np.empty((len(selected), 4), dtype=np.uint64)
        candidates[:, 0] = keys[starts[selected]]
        candidates[:, 1] = counts[selected]
        candidates[:, 2] = i
        candidates[:, 3] = starts[selected]
        del keys, starts, counts
        best = np.vstack([best, candidates])
        best = best[np.argsort(best[:, 0])]
        best = best[_top(best[:, 1], limit)]
        if i % 4 == 3:
            print(f"Counted {i + 1}/{BUCKETS} partitions", flush=True)
    return best[np.argsort(best[:, 2], kind="stable")]


def _cooccurrences(contexts: Keys, targets: Rows) -> csr_matrix:
    counts = contexts[:, 1].astype(np.int64)
    starts = contexts[:, 3].astype(np.int64)
    positions = np.repeat(starts - (counts.cumsum() - counts), counts)
    positions += np.arange(len(positions))
    rows = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    columns = targets[positions]
    return csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)),
        shape=(len(counts), VOCAB_SIZE),
    )


def count_matrix(folder: Path, contexts: Keys) -> csr_matrix:
    blocks = []
    for i in np.unique(contexts[:, 2]):
        targets = np.fromfile(folder / f"{i}.ordered", dtype=np.uint16)
        blocks.append(_cooccurrences(contexts[contexts[:, 2] == i], targets))
    return vstack(blocks, format="csr")


def positive_pmi(counts: csr_matrix) -> csr_matrix:
    """Replace observed counts in place with max(log(p(x,y)/(p(x)p(y))), 0)."""
    row = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    column = np.asarray(counts.sum(axis=0, dtype=np.float64)).ravel()
    total = row.sum()
    for lo in range(0, len(row), 4096):
        hi = min(lo + 4096, len(row))
        segment = slice(counts.indptr[lo], counts.indptr[hi])
        values = counts.data[segment]
        norm = np.repeat(row[lo:hi], np.diff(counts.indptr[lo : hi + 1]))
        norm *= column[counts.indices[segment]]
        values[:] = np.maximum(np.log(values * total / norm), 0)
    counts.eliminate_zeros()
    return counts


def spectral_rows(matrix: csr_matrix, rank: int, seed: int) -> Tensor:
    """Halko range finder with 16 extra columns and two power iterations."""
    width = min(rank + 16, *matrix.shape)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((matrix.shape[1], width), dtype=np.float32)
    basis = qr(matrix @ omega, mode="economic", overwrite_a=True)[0]
    for _ in range(2):
        right = qr(matrix.T @ basis, mode="economic", overwrite_a=True)[0]
        basis = qr(matrix @ right, mode="economic", overwrite_a=True)[0]
    left, singular, _ = svd((matrix.T @ basis).T, full_matrices=False)
    return torch.from_numpy(basis @ (left[:, :rank] * np.sqrt(singular[:rank])))


def bucket_table(
    keys: Keys,
    embeddings: Tensor,
    slots: int,
    generator: torch.Generator,
    canonical_ids: Tensor | None = None,
) -> Tensor:
    """Average collisions and use Gaussian initialization for unobserved buckets."""
    table = torch.zeros(slots, embeddings.shape[1])
    counts = torch.zeros(slots)
    packed = torch.from_numpy(keys.astype(np.int64))
    for n in range(2, 5 if canonical_ids is None else 4):
        selected = (packed >> (14 * n)) == 1
        shifts = torch.arange(n - 1, -1, -1) * 14
        tokens = (packed[selected, None] >> shifts) & (VOCAB_SIZE - 1)
        if canonical_ids is not None:
            tokens = canonical_ids[tokens]
        grams = embeddings[selected]
        for indices in hash_ngrams(tokens, slots).unbind(-1):
            table.index_add_(0, indices, grams)
            counts.index_add_(0, indices, torch.ones_like(indices, dtype=table.dtype))
    seen = counts > 0
    table.div_(counts[:, None].clamp_min(1))
    std = table[seen].std()
    table.mul_(0.02 / std)
    table[~seen] = torch.randn(
        int((~seen).sum()), table.size(1), generator=generator
    ).mul_(0.02)
    table.mul_(0.02 / table.std())
    print(f"Initialized {int(seen.sum()):,}/{slots:,} occupied buckets", flush=True)
    return table


def save_initialization(
    keys: Keys,
    matrix: csr_matrix,
    tokenizer: Path,
    output: Path,
    seed: int = 101,
    *,
    preset: str = "mini",
) -> None:
    config = PRESETS[preset]()
    generator = torch.Generator().manual_seed(seed)
    embeddings = spectral_rows(matrix, config.d_ch // 2, seed)
    canonical_ids = tokenizer_tables(tokenizer)[0]
    exact = bucket_table(keys, embeddings, config.exact_slots, generator)
    canonical = bucket_table(
        keys,
        embeddings[:, : config.d_ch // 4],
        config.canonical_slots,
        generator,
        canonical_ids,
    )
    save_file(
        {"exact.weight": exact, "canonical.weight": canonical},
        output,
        metadata={
            "source": SHARD,
            "preset": preset,
            "contexts": str(len(keys)),
            "seed": str(seed),
        },
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--preset", choices=PRESETS, default="mini")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(
        f"artifacts/quijote_x/ppmi_svd_{args.preset}.safetensors"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        partition(args.shard, folder, 100_000 if args.preset == "proxy100k" else None)
        contexts = top_contexts(folder, 500_000)
        matrix = positive_pmi(count_matrix(folder, contexts))
    print(f"PPMI {matrix.shape}, {matrix.nnz:,} positive entries", flush=True)
    save_initialization(
        contexts[:, 0], matrix, args.tokenizer, output, preset=args.preset
    )


if __name__ == "__main__":
    main()
