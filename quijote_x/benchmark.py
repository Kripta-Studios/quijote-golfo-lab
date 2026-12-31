"""Reproduce the local Mini BF16 benchmark and the packed-document checks."""

import gc
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import QuijoteXConfig
from .gpu_lock import gpu_lock
from .modeling_quijote_x import QuijoteXForCausalLM
from .ppmi_svd_init import SHARD, train_rows
from .tri_sparse import UnifiedUltraMemV2
from .uploop import uploop_expand


@torch.no_grad()
def causality(model: QuijoteXForCausalLM, tokens: Tensor) -> dict[str, float]:
    model.eval()
    ids = tokens[:2, :192].clone()
    ids[:, 72] = 1
    ref = model(ids).logits

    def changed(row: int, start: int, stop: int) -> Tensor:
        altered = ids.clone()
        altered[row, start:stop] = 42
        return (model(altered).logits[0] - ref[0]).abs()

    return {
        "future_diff": changed(0, 141, 192)[:141].max().item(),
        "batch_diff": changed(1, 0, 192).max().item(),
        "eos_reset_diff": changed(0, 0, 72)[72:].max().item(),
        "state_leak_diff": (model(ids).logits - ref).abs().max().item(),
    }


def measure(
    module: nn.Module, loss_fn: Callable[[], Tensor], probe: nn.Parameter, tokens: int
) -> dict:
    module.train()
    samples = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for iteration in range(6):
        module.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = loss_fn()
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if iteration:
            samples.append(tokens / elapsed)
        if (
            not loss.isfinite()
            or probe.grad is None
            or not probe.grad.isfinite().all()
            or not probe.grad.any()
        ):
            raise FloatingPointError("Invalid loss or gradient")
    module.zero_grad(set_to_none=True)
    return {
        "tokens": tokens,
        "samples_tok_s": samples,
        "median_tok_s": statistics.median(samples),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "loss": loss.item(),
    }


def measure_memory(cfg: QuijoteXConfig) -> dict:
    memory = UnifiedUltraMemV2(cfg)
    query = torch.randn(8000, cfg.l_lat, requires_grad=True)
    return measure(
        memory, lambda: memory(query).float().square().mean(), memory.values, 8000
    )


def measure_batch(model: QuijoteXForCausalLM, batch: Tensor) -> dict:
    def loss_fn() -> Tensor:
        logits = model(batch[:, :-1]).logits
        return F.cross_entropy(logits.flatten(0, 1).float(), batch[:, 1:].reshape(-1))

    return measure(
        model, loss_fn, model.layers[2].sparse.moe.router.weight, len(batch) * 1000
    )


def main() -> None:
    from .gpu_lock import find_lab_root

    lab = find_lab_root(Path(__file__))
    tokenizer = lab / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    tokens = torch.from_numpy(
        next(train_rows(lab / "datos/data" / SHARD))[:8].copy()
    ).long()
    dest = Path("artifacts/quijote_x/benchmark.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock(lab / "artifacts/gpu.lock"):
        torch.manual_seed(101)
        torch.set_default_dtype(torch.bfloat16)
        tokens = tokens.cuda()
        report = {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "free_start_bytes": torch.cuda.mem_get_info()[0],
            "seed": 101,
            "method": "BF16 params, train shard rows 0:mb, T=1000, shifted CE, layer checkpoint, grouped_mm, one warmup, no optimizer",
        }

        def record(key: str, result: dict) -> None:
            report[key] = result
            print(key, result, flush=True)
            dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        cfg = QuijoteXConfig.mini_phase_a()
        with torch.device("cuda"):
            record("ultramem", measure_memory(cfg))
            model = QuijoteXForCausalLM(cfg)
        model.chorus.load_tokenizer(tokenizer)
        model.gradient_checkpointing_enable()
        for phase in ("mini_phase_a", "mini_final"):
            if phase == "mini_final":
                with torch.no_grad():
                    model.eval()
                    before = model(tokens[:1, :192]).logits
                    model, added = uploop_expand(model, QuijoteXConfig.mini_final())
                    diff = (model(tokens[:1, :192]).logits - before).abs().max().item()
                    record(
                        "growth", {"max_abs_diff": diff, "inserted_tensors": len(added)}
                    )
            record(phase + "_pr149", causality(model, tokens))
            for batch in (4, 8):
                try:
                    result = measure_batch(model, tokens[:batch])
                except torch.cuda.OutOfMemoryError as exc:
                    result = {"oom": str(exc)}
                record(f"{phase}_mb{batch}", result)
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    if report["growth"]["max_abs_diff"] >= 1e-5 or any(
        any(report[phase + "_pr149"].values())
        or any("oom" in report[f"{phase}_mb{batch}"] for batch in (4, 8))
        for phase in ("mini_phase_a", "mini_final")
    ):
        raise SystemExit(f"Mini verification failed. See {dest}")


if __name__ == "__main__":
    main()
