"""Paired validation on fixed 1,000-target rows. Never fit a head on validation."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.dist_align import LANGS, _fit, _predict
from train.rows import ParquetRows, shard_paths
from train.run_ladder import VAL_ROWS, VAL_START
from train.train_quijote import byte_lengths

WEIGHTS = dict(zip(LANGS, (0.4, 0.2, 0.2, 0.2), strict=True))
DOMAINS = ("web", "wiki", "gazette")
Doc = dict[str, Any]


def labels(shard: Path, tokenizer: Path) -> list[tuple[str, str]]:
    """Use training heads and the longest segment's labels for each packed row."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    from train.rows import ordered_shards

    tok = Tokenizer.from_file(str(tokenizer))
    pieces = [tok.decode([i]).lower() for i in range(tok.get_vocab_size())]
    with pq.ParquetFile(ordered_shards(shard)[0]) as pf:
        heads = _fit(next(pf.iter_batches(12000, use_threads=False)), pieces)
        start = 0
        for i in range(pf.num_row_groups):
            end = start + pf.metadata.row_group(i).num_rows
            if end > VAL_START:
                break
            start = end
        batches = pf.iter_batches(
            VAL_ROWS, row_groups=list(range(i, pf.num_row_groups)), use_threads=False
        )
        import pyarrow as pa

        needed = VAL_START - start + VAL_ROWS
        parts = []
        while needed > 0:
            part = next(batches)
            parts.append(part)
            needed -= len(part)
        batch = (
            pa.Table.from_batches(parts)
            .slice(VAL_START - start, VAL_ROWS)
            .combine_chunks()
            .to_batches()[0]
        )
        pred = _predict(batch, pieces, heads)
    result = []
    offset = 0
    for count in pred.counts:
        stop = offset + int(count)
        j = offset + int(np.diff(pred.ends[offset:stop], prepend=1).argmax())
        domain = (
            "gazette" if pred.gaz[j] > 0.5 else "wiki" if pred.wiki[j] > 0.5 else "web"
        )
        result.append((LANGS[pred.lang[j]], domain))
        offset = stop
    if len(result) != VAL_ROWS:
        raise ValueError("Incomplete validation metadata")
    return result


def summarize(docs: list[Doc]) -> Doc:
    def ratio(rows: list[Doc]) -> float:
        return sum(d["bits"] for d in rows) / sum(d["bytes"] for d in rows)

    languages = {k: ratio([d for d in docs if d["lang"] == k]) for k in LANGS}
    domains = {
        k: ratio(rows) if (rows := [d for d in docs if d["domain"] == k]) else None
        for k in DOMAINS
    }
    return {
        "weighted": sum(WEIGHTS[k] * v for k, v in languages.items()),
        "unweighted": ratio(docs),
        "mean_document": float(np.mean([d["bpb"] for d in docs])),
        "languages": languages,
        "domains": domains,
        "bytes": sum(d["bytes"] for d in docs),
        "documents": docs,
    }


def paired(candidate: list[Doc], reference: list[Doc], reps: int = 5000) -> Doc:
    """Candidate minus reference, resampling aligned rows within each language."""
    if len({d["row"] for d in candidate}) != len(candidate) or any(
        a[k] != b[k]
        for a, b in zip(candidate, reference, strict=True)
        for k in ("row", "bytes", "lang", "domain")
    ):
        raise ValueError("Mismatched paired rows")
    diff = np.array(
        [a["bits"] - b["bits"] for a, b in zip(candidate, reference, strict=True)]
    )
    sizes = np.array([d["bytes"] for d in candidate])
    langs = np.array([d["lang"] for d in candidate])
    rng = np.random.default_rng(101)
    samples = np.zeros(reps)
    delta = 0.0
    influence = np.zeros(len(candidate))
    for key, weight in WEIGHTS.items():
        ids = np.flatnonzero(langs == key)
        if len(ids) < 2:
            raise ValueError("Too few rows for language bootstrap")
        total = sizes[ids].sum()
        change = diff[ids].sum() / total
        delta += weight * change
        influence[ids] = (
            weight * (diff[ids] - change * sizes[ids]) / (total - sizes[ids])
        )
        for start in range(0, reps, 128):
            sample = rng.choice(ids, (min(128, reps - start), len(ids)))
            samples[start : start + 128] += (
                weight * diff[sample].sum(1) / sizes[sample].sum(1)
            )
    remove = np.argsort(-abs(influence), kind="stable")[:5]
    keep = np.ones(len(diff), dtype=bool)
    keep[remove] = False
    trimmed = sum(
        w * diff[mask].sum() / sizes[mask].sum()
        for k, w in WEIGHTS.items()
        if (mask := keep & (langs == k)).any()
    )
    return {
        "delta": float(delta),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "p_gt_zero": float(np.mean(samples > 0)),
        "exclude_top_5": float(trimmed),
        "excluded": [candidate[i]["row"] for i in remove],
        "reps": reps,
    }


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    rows: ParquetRows,
    sizes: torch.Tensor,
    tags: list[tuple[str, str]],
    microbatch: int = 4,
) -> Doc:
    if len(tags) != VAL_ROWS or len(rows) < VAL_START + VAL_ROWS or microbatch < 1:
        raise ValueError("Invalid validation range")
    model.eval()
    device = next(model.parameters()).device
    docs = []
    for i in range(0, VAL_ROWS, microbatch):
        n = min(microbatch, VAL_ROWS - i)
        ids = torch.as_tensor(rows.read(VAL_START + i, n, 1000))
        counts = sizes[ids[:, 1:]].sum(1).tolist()
        ids = ids.to(device)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model(ids[:, :-1], use_cache=False).logits
            loss = F.cross_entropy(
                logits.flatten(0, 1).float(), ids[:, 1:].flatten(), reduction="none"
            )
            bits = (loss.reshape(n, -1).double().sum(1) / math.log(2)).tolist()
            del logits
        for j, (b, size) in enumerate(zip(bits, counts, strict=True)):
            lang, domain = tags[i + j]
            docs.append(
                {
                    "row": VAL_START + i + j,
                    "lang": lang,
                    "domain": domain,
                    "bytes": size,
                    "bits": b,
                    "bpb": b / size,
                }
            )
    return summarize(docs)


def score_checkpoint(
    root: Path, checkpoint: Path, microbatch: int, fraction: float
) -> None:
    from transformers import AutoModelForCausalLM

    shards = shard_paths(root / "datos/data")
    tokenizer = root / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    tags = labels(shards[0], tokenizer)
    with gpu_lock(root / "artifacts/gpu.lock"):
        torch.cuda.set_per_process_memory_fraction(fraction)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True, dtype="auto"
        ).cuda()
        report = evaluate(
            model, ParquetRows(shards), byte_lengths(tokenizer), tags, microbatch
        )
        del model
        torch.cuda.empty_cache()
    path = checkpoint / "val_rows.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False))
    temp.replace(path)
    print(json.dumps({k: v for k, v in report.items() if k != "documents"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--vram-fraction", type=float, default=0.84)
    args = parser.parse_args()
    score_checkpoint(
        find_lab_root(), args.checkpoint, args.microbatch, args.vram_fraction
    )


if __name__ == "__main__":
    main()
