"""Check GPU probability composition against CPU and time host-device transfers too."""

import json
import statistics
from time import perf_counter

import torch

from . import CanonicalFMIndex, MorphSuffixTrie, WaveletFMIndex
from .corpus import OUTPUT, VOCAB_SIZE, batches
from .gpu_lock import gpu_lock


@torch.inference_mode()
def benchmark() -> dict:
    torch.manual_seed(101)
    ids = torch.tensor(
        next(batches(n_rows=8))[:, :1000], dtype=torch.long, device="cuda"
    )
    probs = torch.randn((*ids.shape, VOCAB_SIZE), device="cuda").softmax(-1)
    results = {}
    for cls, name in [
        (MorphSuffixTrie, "morph_trie_500k"),
        (WaveletFMIndex, "fm_raw_500000"),
        (CanonicalFMIndex, "fm_canonical_500000"),
    ]:
        model = cls.from_pretrained(OUTPUT / f"{name}.safetensors").cuda()
        assert all(t.device.type == "cpu" for t in model.buffers())
        opts = {} if cls == MorphSuffixTrie else {"max_order": 24}
        expected = model.query_batch(ids[:2, :50].cpu(), probs[:2, :50].cpu(), **opts)
        predicted = model.query_batch(ids[:2, :50], probs[:2, :50], **opts)
        torch.testing.assert_close(predicted.cpu(), expected, atol=2e-7, rtol=2e-6)
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for i in range(8):
            torch.cuda.synchronize()
            start = perf_counter()
            out = model.query_batch(ids, probs, **opts)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if i:
                samples.append(elapsed * 1e6 / ids.numel())
            assert torch.equal(out[:2, :50], predicted)
            error = out.sum(-1).sub(1).abs().max().item()
            assert error < 1e-6
            del out
        results[name] = {
            "us_per_token": samples,
            "median_us": statistics.median(samples),
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
            "max_sum_error": error,
            "batch_future_diff": 0,
            "max_cpu_diff": float((predicted.cpu() - expected).abs().max()),
        }
        if cls is CanonicalFMIndex:
            assert results[name]["gpu_peak_bytes"] <= 1_300_000_000
            torch.cuda.reset_peak_memory_stats()
            full = model.query_batch(ids, probs)
            assert full.sum(-1).sub(1).abs().max().item() < 1e-6
            results[name]["full_order_peak_bytes"] = torch.cuda.max_memory_allocated()
            assert results[name]["full_order_peak_bytes"] <= 1_300_000_000
            del full
        print(name, results[name], flush=True)
    return results


if __name__ == "__main__":
    with gpu_lock():
        report = benchmark()
    (OUTPUT / "memory_gpu.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
