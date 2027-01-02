"""PR 149 input perturbations plus independent reset, finiteness and memory checks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, PreTrainedModel


def perturbations(vocab: int, length: int) -> tuple[Tensor, Tensor, Tensor]:
    # cervanteslabs/parametro-golfo PR 149, verificar.py at b04f0e868b8c.
    rng = torch.Generator().manual_seed(0)
    cut = length // 2
    base = torch.randint(2, vocab, (2, length), generator=rng)
    base[:, 0] = 1
    future = base.clone()
    future[0, cut:] = torch.randint(2, vocab, (length - cut,), generator=rng)
    neighbor = base.clone()
    neighbor[1, 1:] = torch.randint(2, vocab, (length - 1,), generator=rng)
    return base, future, neighbor


@torch.inference_mode()
def verify(
    model: PreTrainedModel, length: int = 1000, measure_memory: bool = True
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    vocab = model.config.vocab_size
    base, future, neighbor = perturbations(vocab, length)
    cut = length // 2
    errors = []
    raw = model.config.model_type == "quijote_x"
    # Segmented Quijote-X assigns EOS to the closing document. The
    # Phase 0 wrapper instead starts its new window at EOS itself.
    reset_start = cut + int(raw and model.config.segmented_attn)

    def predict(x: Tensor) -> Tensor:
        y = model(x.to(device)).logits
        if raw:
            if not torch.isfinite(y).all():
                raise AssertionError("Expected finite logits")
            return y[0].float().clone()
        if not torch.isfinite(y).all() or y.dtype != torch.float32:
            raise AssertionError("Expected finite FP32 logits")
        errors.append(y.logsumexp(-1).abs().amax().item())
        return y[0].clone()

    a = predict(base)
    future_diff = (a[:cut] - predict(future)[:cut]).abs().max().item()
    leak = (a - predict(base)).abs().max().item()
    batch = (a - predict(neighbor)).abs().max().item()
    neighbor[1, cut] = 1
    batch_eos = (a - predict(neighbor)).abs().max().item()
    before = base.clone()
    before[0, cut] = 1
    changed = before.clone()
    changed[0, :cut] = neighbor[1, :cut]
    reset = (
        (predict(before)[reset_start:] - predict(changed)[reset_start:])
        .abs()
        .max()
        .item()
    )
    predict(torch.zeros_like(base))
    utf = base.clone()
    utf[:, :2] = torch.tensor([2962, 8319]) % vocab
    predict(utf)
    result = {
        "future_diff": future_diff,
        "batch_diff": max(batch, batch_eos),
        "batch_eos_diff": batch_eos,
        "eos_reset": reset,
        "state_leak": leak,
        "state_leak_diff": leak,
        "eos_reset_diff": reset,
        "logsumexp_err": max(errors, default=None),
        "finite": True,
    }
    passed = (
        future_diff == batch == batch_eos == 0.0
        and reset == leak == 0.0
        and max(errors, default=0.0) < 1e-5
    )
    del a
    if measure_memory:
        if device.type != "cuda":
            raise ValueError("CUDA required for memory parity")
        rng = torch.Generator().manual_seed(149)
        unique = torch.stack(
            [torch.randperm(vocab - 2, generator=rng)[:length] + 2 for _ in range(16)]
        )
        timings = []
        for key, x in (("zeros", torch.zeros_like(unique)), ("unique", unique)):
            x = x.to(device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            y = model(x).logits
            torch.cuda.synchronize(device)
            timings.append(perf_counter() - start)
            result[f"peak_{key}_bytes"] = torch.cuda.max_memory_allocated(device)
            if not all(torch.isfinite(row).all() for row in y):
                raise AssertionError("Nonfinite dummy probe")
            del y
        result["seconds_b16"] = timings
        result["ratio"] = result["peak_unique_bytes"] / result["peak_zeros_bytes"]
        result["vram_ratio"] = result["ratio"]
        passed &= result["ratio"] <= 1.05
    result["passed"] = passed
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--length", type=int, default=1000)
    args = parser.parse_args()
    if args.cpu:
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint, trust_remote_code=True, local_files_only=True
        )
        metrics = verify(model, args.length, measure_memory=False)
    else:
        from .runtime import gpu_lock

        with gpu_lock():
            model = AutoModelForCausalLM.from_pretrained(
                args.checkpoint, trust_remote_code=True, local_files_only=True
            )
            metrics = verify(model.cuda(), args.length)
    print(metrics)
    args.output.write_text(json.dumps(metrics, indent=2))
    if not metrics["passed"]:
        raise SystemExit(1)
