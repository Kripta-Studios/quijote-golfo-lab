"""Run the frozen DFA against the BPE oracle, Unicode edge cases and shard 0."""

import hashlib
import json
from itertools import product
from time import perf_counter

import numpy as np
import psutil
import tokenizers
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import Tensor

from .bpe_product_dfa import _WHITE, BPEProductDFA, Kind, V, _illegal, _merges
from .corpus import OUTPUT, TOKENIZER, batches


def check_merges(tokenizer: Tokenizer) -> dict[str, int]:
    """Bypass the regex so the oracle sees a single ByteLevel pre-token."""
    merges = _merges(TOKENIZER)
    banned = _illegal(merges)
    vocab = sorted(tokenizer.get_vocab(), key=tokenizer.token_to_id)
    rng = np.random.default_rng(42)
    pairs = [*merges, *rng.integers(2, V, (100_000, 2)).tolist()]
    mismatches = 0
    for a, b in pairs:
        encoded = tokenizer.model.tokenize(vocab[a] + vocab[b])
        legal = [t.id for t in encoded] == [a, b]
        mismatches += int(legal == banned[a, b])
    return {
        "merge_pairs": len(merges),
        "additional_bpe_pairs": len(pairs) - len(merges),
        "merge_mismatches": mismatches,
        "illegal_intra_chunk_pairs": int(banned.sum()),
    }


def _rates(module: BPEProductDFA) -> tuple[dict, Tensor]:
    cls = module.classes.numpy()
    pairs = module.pair_valid_bits.numpy()
    utf8 = torch.cat((module.utf8_valid_bits, module.rolling_bits)).numpy()
    counts = np.empty((len(utf8), V), dtype=np.int64)
    popcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        axis=1, dtype=np.uint8
    )
    for i, mask in enumerate(utf8):
        for start in range(0, V, 1024):
            block = slice(start, start + 1024)
            valid_bytes = (pairs[block] & mask).view(np.uint8)
            counts[i, block] = V - popcount[valid_bytes].sum(axis=1)
    rates = {}
    for a, b in product(
        (Kind.L, Kind.N, Kind.P, Kind.SP_1, Kind.WS_MULTI),
        (Kind.L, Kind.N, Kind.P, Kind.CONTR),
    ):
        if a not in (b, Kind.SP_1, Kind.WS_MULTI):
            continue
        chunk = np.unpackbits(pairs[cls == a].view(np.uint8), axis=1, bitorder="little")
        valid = chunk[:, cls == b]
        rates[f"{a.name}->{b.name}"] = {
            "bans": int(valid.size - valid.sum()),
            "pairs": valid.size,
            "rate": float(1 - valid.mean()),
        }
    return {
        "pair_bans": rates,
        "utf8_bans_per_state": counts[:8, 0].tolist(),
        "class_counts": {k.name: int((cls == k).sum()) for k in Kind},
    }, torch.from_numpy(counts)


def _check(module: BPEProductDFA, ids: Tensor, counts: Tensor) -> tuple[int, int]:
    pairs, state, utf8 = module._context(ids[:, :-1])
    target = ids[:, 1:]
    word = target >> 6
    bits = module.pair_valid_bits[pairs, word] & utf8[state, word]
    ok = bits >> (target & 63) & 1
    errors = ok.numel() - int(ok.sum())
    if errors:
        b, t = (ok == 0).nonzero()[0].tolist()
        print(f"False ban in {ids[b, max(0, t - 4) : t + 2].tolist()}", flush=True)
    return errors, int(counts[state, pairs].sum())


def _synthetic(tokenizer: Tokenizer) -> Tensor:
    words = [
        "'dels 'més 'reial 'veu 'lloc 'sobre 'tots L'Hospitalet",
        "Gipuzkoako haurrarekin mendietatik etxekoentzat zugatik",
        "A Coruña, corazóns, mañá, lingüística, 1.º 2.ª ¡España!",
        "×ÀÐоГ\u2009\ufeff€𝄞🧑🏽‍🤝‍🧑🏼 中文 e\u0301 日本語",
        "".join(
            chr(i)
            for i in [
                *range(128),
                0x80,
                0x7FF,
                0x800,
                0xD7FF,
                0xE000,
                0xFFFF,
                0x10000,
                0x10FFFF,
            ]
        ),
    ]
    spaces = sorted(_WHITE)
    tails = ("a", "9", "!", "'s", "\x1c", "€", "à", "💡", "中文")
    words.extend(a + b + c for a, b, c in product(spaces, spaces, tails))
    words.extend((" " * n + "\n") * 2 + tail for n in range(1, 150) for tail in tails)
    ids = [1]
    for encoded in tokenizer.encode_batch(words, add_special_tokens=False):
        ids.extend(encoded.ids)
        ids.append(1)
    return torch.tensor(ids, dtype=torch.long)


@torch.inference_mode()
def verify() -> dict:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    report = check_merges(tokenizer)
    start = perf_counter()
    module = BPEProductDFA.from_tokenizer_json(TOKENIZER)
    build = perf_counter() - start
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT / "bpe_product_dfa.safetensors"
    save_file(module.state_dict(), checkpoint)
    restored = BPEProductDFA()
    restored.load_state_dict(load_file(checkpoint))
    assert all(
        torch.equal(restored.state_dict()[k], v) for k, v in module.state_dict().items()
    )
    module = restored
    rates, counts = _rates(module)
    ids = _synthetic(tokenizer)
    synthetic, _ = _check(module, ids[None], counts)
    rolling, _ = _check(module, ids.unfold(0, 5, 1), counts)
    print(f"Oracle {report}, torture {synthetic}, rolling {rolling}", flush=True)
    train = pairs = rows = bans = 0
    start = perf_counter()
    for data in batches():
        batch = torch.from_numpy(data.astype(np.int64))
        errors, blocked = _check(module, batch, counts)
        train += errors
        pairs += len(data) * (data.shape[1] - 1)
        rows += len(data)
        bans += blocked
    elapsed = perf_counter() - start
    return {
        **report,
        **rates,
        "tokenizer_sha256": hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
        "tokenizers_version": tokenizers.__version__,
        "build_seconds": build,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "peak_working_set_bytes": getattr(
            psutil.Process().memory_info(), "peak_wset", None
        ),
        "threads": torch.get_num_threads(),
        "train_rows": rows,
        "train_pairs": pairs,
        "train_seconds_including_parquet": elapsed,
        "train_pairs_per_second": pairs / elapsed,
        "train_vocab_bans": bans,
        "train_vocab_ban_rate": bans / (V * pairs),
        "train_false_bans": train,
        "synthetic_pairs": len(ids) - 1,
        "synthetic_false_bans": synthetic,
        "rolling_pairs": (len(ids) - 4) * 4,
        "rolling_false_bans": rolling,
        "false_bans": train + synthetic + rolling,
    }


if __name__ == "__main__":
    torch.set_num_threads(32)
    result = verify()
    payload = json.dumps(result, indent=2, allow_nan=False)
    print(payload)
    (OUTPUT / "bpe_dfa_verification.json").write_text(payload + "\n", encoding="utf-8")
    assert result["train_rows"] == 500_000 and result["train_pairs"] == 500_000_000
    assert result["false_bans"] == result["merge_mismatches"] == 0
