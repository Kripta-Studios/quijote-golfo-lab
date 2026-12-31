"""Build, reload, and independently verify one prefix and one view per process."""

import argparse
import ctypes as ct
import json
import statistics
from time import perf_counter

import numpy as np
import psutil
import torch

from ._native import library
from .corpus import OUTPUT, VOCAB_SIZE, read_rows
from .fm_index import CanonicalFMIndex, HybridFMIndex, WaveletFMIndex


def build(view: str, n_rows: int) -> None:
    cls = CanonicalFMIndex if view == "canonical" else WaveletFMIndex
    path = OUTPUT / f"fm_{view}_{n_rows}.safetensors"
    proc = psutil.Process()
    start = perf_counter()
    rows = read_rows(n_rows=n_rows)
    loaded = perf_counter()
    print("read", rows.shape, loaded - start, flush=True)
    index = cls.build_from_tokens(rows)
    built = perf_counter()
    peak = proc.memory_info().peak_wset
    assert peak <= 12_000_000_000
    print("built", built - loaded, peak, flush=True)
    index.save_pretrained(path)
    saved = perf_counter()
    restored = cls.from_pretrained(path)
    assert all(
        torch.equal(value, restored.state_dict()[key])
        for key, value in index.state_dict().items()
    )
    assert index.cumulative[-1] == rows.size + n_rows
    stats = {
        "view": view,
        "n_rows": n_rows,
        "symbols": rows.size + n_rows,
        "read_s": loaded - start,
        "build_s": built - loaded,
        "peak_build_bytes": peak,
        "save_s": saved - built,
        "load_compare_s": perf_counter() - saved,
        "bytes": path.stat().st_size,
        "roundtrip": True,
        "peak_bytes": proc.memory_info().peak_wset,
    }
    print(stats, flush=True)
    path.with_suffix(".json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


def scan(
    index: WaveletFMIndex, rows: np.ndarray, questions: np.ndarray, lengths: np.ndarray
) -> np.ndarray:
    expected = np.zeros((len(questions), VOCAB_SIZE), dtype=np.int32)
    query_ids = index.mapping.numpy()[questions].astype(np.uint16)
    oracle = library("fm_oracle").scan
    p, i = ct.c_void_p, ct.c_int
    oracle.argtypes = [p, i, i, p, p, i, p, i, p]
    oracle.restype = None
    oracle(
        rows.ctypes.data,
        *rows.shape,
        index.mapping.data_ptr(),
        query_ids.ctypes.data,
        len(query_ids),
        lengths.ctypes.data,
        questions.shape[1],
        expected.ctypes.data,
    )
    return expected


def hybrid(view: str, n_rows: int) -> None:
    """Build training-only blocks and compare signed queries with direct row scans."""
    cls = CanonicalFMIndex if view == "canonical" else WaveletFMIndex
    full = cls.from_pretrained(OUTPUT / f"fm_{view}_{n_rows}.safetensors")
    root = OUTPUT / f"blocks_{view}_{n_rows}"
    root.mkdir(exist_ok=True)
    rows = read_rows(n_rows=n_rows)
    shards = []
    reference = []
    candidates = rows[:, :3]
    questions = candidates[(candidates > 1).all(axis=1)][:20].copy()
    lengths = np.array([1 + i % 3 for i in range(len(questions))], dtype=np.int32)
    if len(questions) < 20:
        raise ValueError("Need 20 rows with an uninterrupted initial context")
    start = perf_counter()
    for i, block in enumerate(np.split(rows, 20)):
        file = root / f"block_{i:02}.safetensors"
        index = cls.build_from_tokens(block)
        index.save_pretrained(file)
        shards.append(cls.from_pretrained(file))
        reference.append(scan(full, block, questions, lengths))
        print(i, perf_counter() - start, flush=True)
    bank = HybridFMIndex(full, shards)
    prefix = np.zeros_like(reference[0])
    total = np.sum(reference, axis=0)
    for i, excluded in enumerate(reference):
        for epoch, expected in [(1, prefix), (2, total - excluded)]:
            query = bank.for_block(i, epoch=epoch)
            for q, n, counts in zip(questions, lengths, expected, strict=True):
                actual = query.counts(q[:n], top_k=64)
                keys = np.argsort(-counts, kind="stable")[:64]
                assert actual == {int(t): int(counts[t]) for t in keys if counts[t]}
        prefix += excluded
    stats = {
        "rows": n_rows,
        "queries": 2 * 20 * len(questions),
        "mismatches": 0,
        "elapsed_s": perf_counter() - start,
        "peak_bytes": psutil.Process().memory_info().peak_wset,
        "bytes": sum(p.stat().st_size for p in root.glob("block_*.safetensors")),
    }
    print(stats, flush=True)
    (root / "verification.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


def verify(view: str, n_rows: int) -> None:
    path = OUTPUT / f"fm_{view}_{n_rows}.safetensors"
    cls = CanonicalFMIndex if view == "canonical" else WaveletFMIndex
    index = cls.from_pretrained(path)
    rows = read_rows(n_rows=n_rows)
    rng = np.random.default_rng(20261231)
    questions = np.zeros((1000, 12), dtype=np.uint16)
    lengths = rng.integers(1, 13, size=len(questions), dtype=np.int32)
    for q, length in zip(questions, lengths, strict=True):
        while True:
            row = rows[rng.integers(n_rows)]
            start = rng.integers(len(row) - length)
            if row[start : start + length].min() > 1:
                q[:length] = row[start : start + length]
                break
    start = perf_counter()
    expected = scan(index, rows, questions, lengths)
    brute_s = perf_counter() - start
    print("scan", brute_s, flush=True)
    for j, length in enumerate(lengths):
        context = questions[j, :length]
        result = index.counts(context)
        reference = {int(t): int(expected[j, t]) for t in np.flatnonzero(expected[j])}
        assert reference and result == reference, (
            j,
            context,
            len(result),
            len(reference),
        )
        top = dict(sorted(reference.items(), key=lambda x: (-x[1], x[0]))[:64])
        assert index.counts(context, top_k=64) == top
    print("1000 queries and top-k passed", flush=True)
    ids = torch.from_numpy(rows[:8, :1000].astype(np.int64))
    del rows
    base = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    samples: dict[str, list[float]] = {"24": [], "full": []}
    err = 0.0
    for run in range(6):
        for label, order in [("24", 24), ("full", None)]:
            start = perf_counter()
            out = index.query_batch(ids, base, max_order=order)
            elapsed = perf_counter() - start
            err = max(err, float((out.sum(-1) - 1).abs().max()))
            assert err < 1e-6 and out.max() > 0.1
            del out
            print(label, run, elapsed, err, flush=True)
            if run:
                samples[label].append(elapsed * 1e6 / ids.numel())
    stats = {
        "queries": len(questions),
        "exact_mismatches": 0,
        "top64_mismatches": 0,
        "oracle_s": brute_s,
        "matches": int(expected.sum()),
        "seed": 20261231,
        "shape": list(ids.shape),
        "dense_us_per_token": samples,
        "median_us": {
            key: statistics.median(values) for key, values in samples.items()
        },
        "peak_bytes": psutil.Process().memory_info().peak_wset,
        "max_sum_error": err,
    }
    assert stats["peak_bytes"] <= 12_000_000_000
    print(stats, flush=True)
    path.with_suffix(".verification.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=["raw", "canonical"])
    parser.add_argument("--rows", type=int, default=500_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    run = hybrid if args.hybrid else verify if args.verify else build
    run(args.view, args.rows)
