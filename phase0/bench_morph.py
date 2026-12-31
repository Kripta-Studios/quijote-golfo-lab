"""Build the Minigolfo trie and verify the saved CPU buffers on real token sequences."""

import json
import statistics
import time
from collections.abc import Callable

import psutil
import torch
from tokenizers import Tokenizer

from .corpus import OUTPUT, TOKENIZER, VOCAB_SIZE, read_rows, token_bytes
from .morph_trie import MorphSuffixTrie


def _hits(trie: MorphSuffixTrie) -> dict[str, dict]:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    vocab = token_bytes()
    words = {
        "etatik": "etxeetatik",
        "arekin": "taldearekin",
        "engatik": "lanengatik",
        "koentzat": "bertakoentzat",
        "aciones": "administraciones",
        "acións": "organizacións",
        "acions": "declaracions",
    }
    results = {}
    for ending, word in words.items():
        ids = tokenizer.encode(" " + word).ids
        key = b"".join(vocab[i] for i in ids[:-1])[-12:]
        tokens, mass, _ = trie.query_sparse(torch.tensor([ids[:-1]]))
        found = mass[0, -1, tokens[0, -1] == ids[-1]].sum().item()
        assert found > 0 and word.endswith(ending), word
        results[ending] = {
            "word": word,
            "key": key.decode(),
            "target": vocab[ids[-1]].decode(),
            "id": ids[-1],
            "count": trie.continuations(key)[ids[-1]],
            "additive_mass": found,
        }
    return results


def _benchmark(call: Callable[[], object], numel: int) -> dict:
    call()
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        result = call()
        samples.append((time.perf_counter_ns() - start) / (1000 * numel))
        del result
    return {"median": statistics.median(samples), "samples": samples}


def main() -> None:
    process = psutil.Process()
    path = OUTPUT / "morph_trie_500k.safetensors"
    start = time.perf_counter()
    rows = read_rows(n_rows=500_000)
    ids = torch.from_numpy(rows[-8:, :1000].copy()).long()
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    trie = MorphSuffixTrie.build_from_tokens(rows)
    build_s = time.perf_counter() - start
    peak = process.memory_info().peak_wset
    del rows
    start = time.perf_counter()
    trie.save_pretrained(path)
    save_s = time.perf_counter() - start
    loaded = MorphSuffixTrie.from_pretrained(path)
    for name, value in trie.state_dict().items():
        assert torch.equal(value, getattr(loaded, name)), name
    print(build_s, peak, path.stat().st_size, trie.totals.numel(), flush=True)
    report = {
        "rows": 500_000,
        "min_count": 5,
        "top_k": 8,
        "nodes": trie.totals.numel(),
        "choices": trie.tokens.numel(),
        "retained_boundaries": int(trie.totals[: int(trie.child_offsets[0])].sum()),
        "bytes": path.stat().st_size,
        "read_s": read_s,
        "build_s": build_s,
        "save_s": save_s,
        "build_peak_rss_bytes": peak,
        "roundtrip_equal": True,
        "examples": _hits(loaded),
        "batch_shape": list(ids.shape),
        "sparse_us_per_token": _benchmark(
            lambda: loaded.query_sparse(ids), ids.numel()
        ),
    }
    base = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    report["dense_us_per_token"] = _benchmark(
        lambda: loaded.query_batch(ids, base), ids.numel()
    )
    output = loaded.query_batch(ids, base)
    report["max_sum_error"] = float((output.sum(-1) - 1).abs().max())
    report["hits"] = int((loaded.query_sparse(ids)[2] < 1).sum())
    report["peak_rss_bytes"] = process.memory_info().peak_wset
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    (OUTPUT / "morph_verification.json").write_text(result + "\n", encoding="utf-8")
    assert report["hits"] and report["max_sum_error"] < 1e-6
    assert report["bytes"] <= 150_000_000 and report["peak_rss_bytes"] <= 12_000_000_000
    assert report["sparse_us_per_token"]["median"] < 1


if __name__ == "__main__":
    main()
