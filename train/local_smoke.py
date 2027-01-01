"""Run gate G0 under the shared lab lock. Keep all measurements in bytes."""

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from quijote_x import QuijoteXConfig
from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.dist_align import Alignment
from train.reference import load_dfa
from train.rows import ParquetRows
from train.run_ladder import Inputs, Rung, recipe
from train.telemetry import step_optimizer
from train.train_quijote import Trainer, byte_lengths, initialize_model


def gate(result: dict) -> bool:
    return (
        result["tokens_per_s"] >= 3800
        and result["peak_reserved"] < 10_500_000_000
        and result["skips"] == result["nonfinite"] == 0
        and result["growth_diff"] == 0.0
        and result["rel_step_bytes"] < 100_000_000
        and result["cpu_offload"]
    )


def create(root: Path, path: Path, rung: Rung) -> Trainer:
    spec = recipe(rung)
    inputs = Inputs.resolve(spec, root)
    cfg, count = spec.training(8, 101)
    cfg = replace(
        cfg,
        soap_freq=20,
        vram_fraction=0.84,
        log_every=5,
        cpu_offload=True if spec.v2 else cfg.cpu_offload,
    )
    sizes = byte_lengths(inputs.tokenizer)
    initial, final = spec.models()
    model = initialize_model(initial, inputs.tokenizer, count, inputs.ppmi_path)
    rows = ParquetRows(inputs.shards, limit=spec.train_rows)
    dfa = load_dfa(inputs.phase0 / "bpe_product_dfa.safetensors") if spec.bpe else None
    return Trainer(
        model.cuda(),
        rows,
        Alignment.neutral(len(rows)),
        torch.ones_like(sizes),
        sizes,
        cfg,
        path,
        config_final=final,
        canonical=dfa.cuda().get_valid_mask if dfa is not None else None,
    )


def measure(root: Path, out: Path) -> dict:
    torch.cuda.set_per_process_memory_fraction(0.84)
    torch.manual_seed(101)
    torch.cuda.reset_peak_memory_stats()
    trainer = create(root, out / "m1", Rung.P30M_M1)
    torch.cuda.synchronize()
    start = perf_counter()
    summary = trainer.run(stop_after=5, save_on_stop=False)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    trainer.net.zero_grad(set_to_none=True)
    trainer.schedule.update(trainer.net.model, 0.80)
    state = trainer.schedule
    cpu = bool(state.ema and state.snapshots) and all(
        t.device.type == "cpu" and t.dtype == torch.float32
        for bank in (state.ema, state.snapshots)
        for t in bank.values()
    )
    result = dict(
        summary,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        seconds=elapsed,
        tokens_per_s=summary["tokens"] / elapsed,
        cpu_offload=cpu,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    # Isolate telemetry on the actual G2 tensors from Muon's own workspaces.
    # A zero-LR SGD step exercises precisely the same snapshot and norm code.
    params = trainer.net.model.get_optimizer_param_groups()["G2"]
    for p in params:
        p.grad = torch.zeros_like(p)
    opt = torch.optim.SGD(params, lr=0, foreach=False)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    relative = step_optimizer(opt, None, True)
    if relative != 0.0:
        raise RuntimeError("Zero-update control failed")
    result["rel_step_bytes"] = torch.cuda.max_memory_allocated() - base
    result["expert_elements"] = sum(p.numel() for p in params)
    del opt, params, p, trainer, state
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    growing = create(root, out / "growth", Rung.P30M_M4)
    growing._grow(verify=True)
    if (
        len(growing.net.model.layers)
        != QuijoteXConfig.proxy_final_20l().num_hidden_layers
    ):
        raise RuntimeError("Unexpected growth depth")
    result["growth_diff"] = growing.growth_diff
    result["growth_reserved"] = torch.cuda.max_memory_reserved()
    result["peak_reserved"] = max(result["peak_reserved"], result["growth_reserved"])
    result["passed"] = gate(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    root = find_lab_root()
    with gpu_lock(root / "artifacts/gpu.lock"):
        metrics = measure(root, out)
        torch.cuda.empty_cache()
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "gate.json").write_text(report)
    print(report)
    if not metrics["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
