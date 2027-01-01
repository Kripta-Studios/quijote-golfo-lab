"""Bounded Session 8 verification. Run only after CPU qualification."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from quijote_x import QuijoteXForCausalLM
from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.eval_val_rows import Doc, evaluate, paired
from train.local_smoke import create
from train.rows import ParquetRows
from train.run_ladder import VAL_ROWS, VAL_START, Inputs, Rung, recipe
from train.train_quijote import byte_lengths


@torch.inference_mode()
def isolation(model: QuijoteXForCausalLM, tokens: Tensor) -> Doc:
    """Change one input region at a time, keeping the observed row shape fixed."""
    ids = tokens[:2].clone()
    boundary = ids.size(1) // 3
    split = boundary * 2
    ids[:, boundary] = model.config.eos_token_id
    reset = boundary + int(model.config.segmented_attn)
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
        ref = model(ids).logits[0].float()
        result = {
            "finite": bool(ref.isfinite().all()),
            "max_log_partition": float(ref.logsumexp(-1).abs().max()),
        }
        for name, change, observe in (
            ("batch_diff", (1, slice(None)), slice(None)),
            ("future_diff", (0, slice(split, None)), slice(None, split)),
            ("eos_reset", (0, slice(None, boundary)), slice(reset, None)),
        ):
            other = ids.clone()
            other[change] = 8
            candidate = model(other).logits[0].float()
            result[name] = float((candidate[observe] - ref[observe]).abs().max())
    return result


def compare(candidate: Doc, baseline: Doc) -> Doc:
    bootstrap = paired(candidate["documents"], baseline["documents"], reps=5000)
    return {
        "weighted": candidate["weighted"],
        "languages": candidate["languages"],
        "gain_mBPB": 1000 * (baseline["weighted"] - candidate["weighted"]),
        "language_gain_mBPB": {
            lang: 1000 * (baseline["languages"][lang] - value)
            for lang, value in candidate["languages"].items()
        },
        "paired_candidate_minus_reference": bootstrap,
    }


def save(path: Path, report: Doc) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def score(root: Path, out: Path) -> None:
    ck = root / "artifacts/train/p30m_arm2_m1_v3/ck_100"
    baseline = json.loads((ck / "val_rows.json").read_text(encoding="utf-8"))
    docs = baseline["documents"]
    if [d["row"] for d in docs] != list(
        range(VAL_START, VAL_START + VAL_ROWS)
    ) or round(baseline["weighted"], 6) != 1.447622:
        raise ValueError("Unexpected M1 v3 reference")
    tags = [(d["lang"], d["domain"]) for d in docs]
    inputs = Inputs.resolve(recipe(Rung.P30M_M1), root)
    rows = ParquetRows(inputs.shards)
    sizes = byte_lengths(inputs.tokenizer)
    # Load the legacy weights into this worktree's implementation.
    model, info = QuijoteXForCausalLM.from_pretrained(
        ck, local_files_only=True, dtype="auto", output_loading_info=True
    )
    if any(info.values()):
        raise RuntimeError(info)
    model.cuda().eval()
    tokens = torch.as_tensor(rows.read(VAL_START, 2, 192)[:, :-1], device="cuda")
    for mode in ("inner3", "inner6"):
        model.set_inner_routes(mode)
        checks = isolation(model, tokens)
        print(mode, checks, flush=True)
        started = perf_counter()
        report = evaluate(model, rows, sizes, tags, microbatch=4)
        seconds = perf_counter() - started
        save(out / f"{mode}_rows.json", report)
        summary = {**compare(report, baseline), "checks": checks, "seconds": seconds}
        save(out / f"{mode}.json", summary)
        print(mode, summary, flush=True)


def smoke(root: Path, out: Path) -> Doc:
    torch.manual_seed(101)
    torch.cuda.reset_peak_memory_stats()
    trainer = create(root, out / "smoke", Rung.P30M_V2_SOTA)
    torch.cuda.synchronize()
    start = perf_counter()
    summary = trainer.run(stop_after=5, save_on_stop=False)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    audit = json.loads(
        (trainer.output / "flop_audits.jsonl").read_text(encoding="utf-8")
    )
    cfg = trainer.config
    summary.update(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seconds=seconds,
        tokens_per_s=summary["tokens"] / seconds,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        cpu_offload=trainer.schedule.cpu_offload,
        microbatch=cfg.microbatch,
        batch_size=cfg.batch_size,
        soap_freq=cfg.soap_freq,
        vram_fraction=cfg.vram_fraction,
        audit=audit,
    )
    save(out / "smoke.json", summary)
    print(summary, flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    # The 18-layer control has no growth step. Verify the sibling 12 -> 20
    # insertion directly, without running any additional training steps.
    growing = create(root, out / "growth", Rung.P30M_V2_SOTA_UPLOOP)
    growing._grow(verify=True)
    summary.update(
        growth_diff=growing.growth_diff, growth_layers=len(growing.net.model.layers)
    )
    summary["passed"] = (
        summary["step"] == 5
        and summary["tokens_per_s"] >= 3800
        and summary["peak_reserved"] < 10_200_000_000
        and summary["skips"] == summary["nonfinite"] == 0
        and summary["growth_diff"] == 0
        and summary["growth_layers"] == 20
        and audit["fcm"] == audit["analytical"]
        and summary["cpu_offload"]
    )
    save(out / "smoke.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("eval", "smoke"))
    args = parser.parse_args()
    root = find_lab_root()
    args.out.mkdir(parents=True, exist_ok=False)
    print("Waiting for the shared GPU lock", flush=True)
    with gpu_lock(root / "artifacts/gpu.lock"):
        print("GPU lock acquired", flush=True)
        torch.cuda.set_per_process_memory_fraction(0.84)
        if args.only != "smoke":
            score(root, args.out)
            gc.collect()
            torch.cuda.empty_cache()
        if args.only != "eval":
            print(smoke(root, args.out), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
