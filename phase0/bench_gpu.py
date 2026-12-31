"""Benchmark the full DFA on Minigolfo contexts and seeded FP32 logits."""

import json
import statistics
from collections.abc import Callable

import torch
from torch import Tensor

from ._cuda import _kernel
from .bpe_product_dfa import BPEProductDFA
from .corpus import OUTPUT, TOKENIZER, VOCAB_SIZE, batches
from .gpu_lock import gpu_lock


def _time(fn: Callable[[], Tensor], repeats: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def _diff(a: Tensor, b: Tensor) -> float:
    """Equal banned entries are both negative infinity."""
    return torch.where(a == b, 0.0, (a - b).abs()).max().item()


@torch.inference_mode()
def benchmark() -> dict:
    torch.manual_seed(101)
    cpu = BPEProductDFA.from_tokenizer_json(TOKENIZER)
    dfa = BPEProductDFA()
    dfa.load_state_dict(cpu.state_dict())
    dfa.cuda()
    ids = torch.tensor(next(batches(n_rows=8))[:, :-1], dtype=torch.long)
    x = ids.cuda()
    logits = torch.randn((*x.shape, VOCAB_SIZE), device="cuda")
    assert _kernel(logits.device) is not None

    def apply() -> Tensor:
        return dfa.apply_mask(logits, x)

    result = apply()

    mismatches = 0
    for i, row in enumerate(ids):
        expected = cpu.get_valid_mask(row[None])[0].cuda()
        mismatches += (result[i].isfinite() != expected).sum().item()
        reference = logits[i].masked_fill(~expected, -torch.inf).log_softmax(-1)
        torch.testing.assert_close(result[i], reference, atol=3e-6, rtol=0)

    assert mismatches == 0
    edge = torch.tensor([[2962, 8, 69, 7637, 1, 349], [8319, 258, 69, 8, 4532, 1]])
    actual = dfa.apply_mask(logits[:2, :6].contiguous(), edge.cuda())
    assert torch.equal(actual.isfinite(), cpu.get_valid_mask(edge).cuda())
    error = result.logsumexp(-1).abs().max().item()
    precise = max(row.double().logsumexp(-1).abs().max().item() for row in result)
    assert max(error, precise) < 1e-6
    batch = _diff(result[:1], dfa.apply_mask(logits[:1], x[:1]))
    assert torch.equal(result[:1, :500], dfa.apply_mask(logits[:1, :500], x[:1, :500]))
    changed = x.clone()
    changed[:, 500] = 1
    reset = dfa.apply_mask(logits, changed)
    future = _diff(reset[:, :500], result[:, :500])
    eos = _diff(reset[0:1, 500:], dfa.apply_mask(logits[:1, 500:], changed[:1, 500:]))
    leak = _diff(result, apply())
    assert batch == future == eos == leak == 0.0
    del reset, reference, expected, result, actual

    for _ in range(10):
        apply()
        logits.clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings: dict[str, list[float]] = {"copy": [], "apply_mask": []}
    repeats = 10
    for _ in range(9):
        timings["copy"].append(_time(logits.clone, repeats))
        timings["apply_mask"].append(_time(apply, repeats))
    props = torch.cuda.get_device_properties(0)
    bandwidth = 2 * props.memory_clock_rate * 1000 * props.memory_bus_width / 8
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "shape": list(logits.shape),
        "dtype": str(logits.dtype),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "logits_input_output_bytes": 2 * logits.nbytes,
        "memory_clock_khz": props.memory_clock_rate,
        "memory_bus_bits": props.memory_bus_width,
        "peak_bandwidth_gbps": bandwidth / 1e9,
        "fp32_io_lower_bound_ms": 2000 * logits.nbytes / bandwidth,
        "repeats_per_sample": repeats,
        "samples_ms": timings,
        "median_ms": {name: statistics.median(v) for name, v in timings.items()},
        "mask_mismatches": mismatches,
        "logsumexp_err_fp32": error,
        "logsumexp_err_fp64": precise,
        "batch_diff": batch,
        "future_diff": future,
        "eos_reset_diff": eos,
        "state_leak_diff": leak,
    }


if __name__ == "__main__":
    with gpu_lock():
        report = benchmark()
    metrics = json.dumps(report, indent=2, allow_nan=False)
    (OUTPUT / "bpe_dfa_gpu.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)
