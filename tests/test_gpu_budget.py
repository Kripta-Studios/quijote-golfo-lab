"""Opt-in real vocabulary budgets. Run under python -m phase0.runtime -m pytest."""

import os
from statistics import median
from time import perf_counter

import pytest
import torch

from phase0.causal_dawg import CausalDAWG
from phase0.chunked_rls import ChunkedRLS
from phase0.neural_cache import NeuralCache

pytestmark = pytest.mark.skipif(
    os.environ.get("PHASE0_TEST_CUDA") != "1", reason="Requires the GPU lock"
)


@torch.inference_mode()
def test_inplace_workspace_and_latency():
    torch.manual_seed(149)
    ids = torch.randint(2, 16384, (4, 1000), device="cuda")
    hidden = torch.randn(4, 1000, 768, device="cuda")
    logits = torch.randn(4, 1000, 16384, device="cuda")
    mu = torch.zeros(768, device="cuda")
    wh = torch.eye(768, device="cuda")
    for model, args, limit in [
        (CausalDAWG(), [logits.softmax(-1)], 90_000_000),
        (NeuralCache(), [hidden, logits.softmax(-1), mu, wh], 50_000_000),
        (ChunkedRLS(), [hidden, logits, wh], 300_000_000),
    ]:
        model.cuda()
        scratch = next(t for t in args if t.shape == logits.shape)
        initial = scratch.clone()
        model(ids, *args, inplace=True)
        for label, x in (("zeros", torch.zeros_like(ids)), ("random", ids)):
            elapsed = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            for _ in range(5):
                scratch.copy_(initial)
                torch.cuda.synchronize()
                start = perf_counter()
                result = model(x, *args, inplace=True)
                torch.cuda.synchronize()
                elapsed.append((perf_counter() - start) * 1000)
                del result
            extra = torch.cuda.max_memory_allocated() - allocated
            print(
                type(model).__name__,
                label,
                extra,
                min(elapsed),
                median(elapsed),
                max(elapsed),
            )
            assert extra < limit
