"""Alternate the shipped Session 2 readout with projected RLS, synchronized wall clock."""

import json
import statistics
import subprocess
from collections.abc import Callable
from time import perf_counter
from unittest.mock import patch

import torch

from . import chunked_rls
from .causal_unigram import CausalUnigram
from .chunked_rls import ChunkedRLS
from .dev_mirror import OUT
from .gpu_lock import gpu_lock


def profile_feedback(run: Callable[[], torch.Tensor]) -> dict:
    """Time the serial softmax separately, outside the reported samples."""
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    intervals = []
    original = chunked_rls._feedback

    def timed(*args: torch.Tensor) -> torch.Tensor:
        left, right = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        left.record()
        grad = original(*args)
        right.record()
        intervals.append((left, right))
        return grad

    with patch.object(chunked_rls, "_feedback", timed):
        start.record()
        run()
        end.record()
        end.synchronize()
    return {
        "total_ms": start.elapsed_time(end),
        "feedback_calls": len(intervals),
        "feedback_ms": sum(a.elapsed_time(b) for a, b in intervals),
    }


@torch.inference_mode()
def benchmark() -> dict:
    reference = subprocess.check_output(
        ["git", "show", "685955d:phase0/chunked_rls.py"], text=True, encoding="utf-8"
    )
    scope = {}
    exec(compile(reference, "session2.py", "exec"), scope)  # noqa: S102 - pinned local reference
    torch.manual_seed(149)
    ids = torch.randint(2, 16384, (4, 1000), device="cuda")
    h = torch.randn(4, 1000, 768, device="cuda")
    logits = torch.randn(4, 1000, 16384, device="cuda")
    probs = logits.softmax(-1)
    scratch = logits.clone()
    w = torch.eye(768, device="cuda")
    mu = torch.zeros(768, device="cuda")
    methods = {
        "session2": (scope["ChunkedRLS"]().cuda(), [h, scratch, w]),
        "rank64": (ChunkedRLS(rank=64, beta_m=0.0).cuda(), [h, scratch, w[:128], mu]),
        "unigram": (CausalUnigram(rho_uni=0.995, d_uni=0.25).cuda(), [scratch]),
    }
    result = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    for label, x in (("zeros", torch.zeros_like(ids)), ("random", ids)):
        results = {key: {"ms": []} for key in methods}
        for i in range(7):
            for name, (module, args) in methods.items():
                original = probs if name == "unigram" else logits
                scratch.copy_(original)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                start = perf_counter()
                output = module(x, *args, inplace=True)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000
                extra = torch.cuda.max_memory_allocated() - initial
                if not torch.isfinite(output).all() or torch.equal(output, original):
                    raise AssertionError(name)
                if i >= 2:
                    results[name]["ms"].append(elapsed)
                    results[name]["extra_bytes"] = extra
        for record in results.values():
            record["median_ms"] = statistics.median(record["ms"])
        result[label] = results
    module, args = methods["rank64"]
    scratch.copy_(logits)
    result["profile"] = profile_feedback(lambda: module(ids, *args, inplace=True))
    return result


if __name__ == "__main__":
    with gpu_lock():
        report = benchmark()
    print(report)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "rls_benchmark.json").write_text(json.dumps(report, indent=2))
