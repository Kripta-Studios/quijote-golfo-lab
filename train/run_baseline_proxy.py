"""Train the tied 12-layer GPT-NeoX anchor on the ordered shard prefix."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.eval_val_rows import score_checkpoint
from train.rows import ParquetRows, shard_paths
from train.telemetry import write_metrics
from train.train_quijote import export

PARAMETERS = 97_638_912
BUDGET = 9_840_000_000_000_000
PRICE = 6 * PARAMETERS * 1000
ROWS = BUDGET // PRICE
BATCH = 128


def baseline() -> GPTNeoXForCausalLM:
    cfg = GPTNeoXConfig(
        vocab_size=16384,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        max_position_embeddings=1000,
        use_parallel_residual=False,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rotary_pct=1.0,
        attention_bias=True,
        layer_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
    )
    model = GPTNeoXForCausalLM(cfg)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected baseline parameter count")
    for name, p in model.named_parameters():
        if name.endswith(("attention.dense.weight", "dense_4h_to_h.weight")):
            torch.nn.init.normal_(p, std=0.02 / math.sqrt(24))
    return model


def rate(step: int, steps: int) -> float:
    warm = max(1, int(0.02 * steps))
    progress = (step - warm) / max(1, steps - warm - 1)
    return 6e-4 * (
        (step + 1) / warm if step < warm else 0.55 + 0.45 * math.cos(math.pi * progress)
    )


def train(root: Path, out: Path, rows: int, microbatch: int, seed: int) -> None:
    stream = ParquetRows(shard_paths(root / "datos/data"), limit=rows)
    torch.manual_seed(seed)
    model = baseline().cuda().train()
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if (p.ndim >= 2) == decay],
                "weight_decay": 0.1 if decay else 0.0,
            }
            for decay in (True, False)
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    out.mkdir(exist_ok=True, parents=True)
    if (out / "metrics.jsonl").exists():
        raise FileExistsError(out)
    torch.cuda.reset_peak_memory_stats()
    for step, start in enumerate(range(0, rows, BATCH)):
        t0 = perf_counter()
        n = min(BATCH, rows - start)
        for group in opt.param_groups:
            group["lr"] = rate(step, math.ceil(rows / BATCH))
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device="cuda")
        for data in torch.as_tensor(stream.read(start, n, 1000), device="cuda").split(
            microbatch
        ):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(data[:, :-1], use_cache=False).logits
                part = (
                    F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten())
                    * len(data)
                    / n
                )
            part.backward()
            loss += part.detach()
            del logits, part
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        record = {
            "step": step + 1,
            "rows": start + n,
            "tokens": (start + n) * 1000,
            "flops": (start + n) * PRICE,
            "loss": float(loss),
            "tokens_per_s": n * 1000 / (perf_counter() - t0),
            "batch": n,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "skips": 0,
            "nonfinite": 0,
            "semilla": seed,
        }
        write_metrics(out / "metrics.jsonl", record)
    export(
        model,
        out / "ck_100",
        root / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json",
    )
    (out / "ck_100/training.json").write_text(json.dumps(record))
    (out / "resumen.json").write_text(json.dumps(record))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--vram-fraction", type=float, default=0.84)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rows <= ROWS or not 1 <= args.microbatch <= 8:
        parser.error("Invalid microbatch or prefix exceeds the 6ND budget")
    if args.dry_run:
        with torch.device("meta"):
            model = baseline()
        print(
            json.dumps(
                {
                    "rows": args.rows,
                    "flops": args.rows * PRICE,
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
            )
        )
        return
    root = find_lab_root()
    with gpu_lock(root / "artifacts/gpu.lock"):
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
        train(root, args.out, args.rows, args.microbatch, args.seed)
        torch.cuda.empty_cache()
    score_checkpoint(root, args.out / "ck_100", 4, args.vram_fraction)


if __name__ == "__main__":
    main()
