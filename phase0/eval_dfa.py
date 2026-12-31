"""Pair ck_100 and DFA scores on the same frozen logits and lm-eval windows."""

import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from lm_eval.api.metrics import bits_per_byte
from lm_eval.utils import get_rolling_token_windows
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, PreTrainedModel

from .bpe_product_dfa import BPEProductDFA
from .corpus import LAB, OUTPUT, TOKENIZER
from .gpu_lock import gpu_lock

CHECKPOINT = LAB / "artifacts/models/baseline/ck_100"
OFFICIAL = LAB / "parametro-golfo"
DATA = OFFICIAL / "evals/bpb_heldout/data"
WEIGHTS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
WINDOW = 1000
BATCH_SIZE = 8
Window = tuple[int, list[int], list[int]]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _score_batch(
    model: PreTrainedModel, dfa: BPEProductDFA, batch: Sequence[Window]
) -> list[list[float]]:
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for _, x, _ in batch], batch_first=True
    ).to(model.device)
    logits = model(input_ids=ids, use_cache=False).logits
    target = torch.zeros_like(ids, device="cpu")
    for i, (_, x, y) in enumerate(batch):
        target[i, len(x) - len(y) : len(x)] = torch.tensor(y)
    indices = target.to(ids.device).unsqueeze(-1)
    raw = logits.log_softmax(dim=-1).gather(-1, indices)
    masked = dfa.apply_mask(logits, ids).log_softmax(dim=-1).gather(-1, indices)
    # The last window reuses context. Only its final len(y) positions count.
    return (
        torch.stack(
            [
                score[i, len(x) - len(y) : len(x)].sum()
                for i, (_, x, y) in enumerate(batch)
                for score in (raw, masked)
            ]
        )
        .view(-1, 2)
        .tolist()
    )


def _score_language(
    model: PreTrainedModel, dfa: BPEProductDFA, tokenizer: Tokenizer, entry: dict
) -> dict:
    content = (DATA / entry["file"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["file_sha256"]:
        raise ValueError(f"Exam hash mismatch for {entry['file']}")
    docs = [json.loads(line)["text"] for line in content.splitlines()]
    sizes = [len(text.encode("utf-8")) for text in docs]
    if len(docs) != entry["n_docs"] or sum(sizes) != entry["bytes"]:
        raise ValueError("Exam document or byte count mismatch")
    windows = [
        (i, inputs, targets)
        for i, encoded in enumerate(tokenizer.encode_batch(docs))
        for inputs, targets in get_rolling_token_windows(
            encoded.ids, prefix_token=1, max_seq_len=WINDOW, context_len=1
        )
    ]
    raw = [0.0] * len(docs)
    masked = [0.0] * len(docs)
    for offset in range(0, len(windows), BATCH_SIZE):
        batch = windows[offset : offset + BATCH_SIZE]
        scores = _score_batch(model, dfa, batch)
        for (i, _, _), (before, after) in zip(batch, scores, strict=True):
            if not math.isfinite(before) or not math.isfinite(after):
                raise ValueError(
                    f"Nonfinite log likelihood in {entry['file']}, document {i}"
                )
            raw[i] += before
            masked[i] += after
    base = bits_per_byte(list(zip(raw, sizes, strict=True)))
    product = bits_per_byte(list(zip(masked, sizes, strict=True)))
    return {
        "documents": len(docs),
        "bytes": sum(sizes),
        "tokens": sum(len(target) for _, _, target in windows),
        "windows": len(windows),
        "baseline_bpb": base,
        "dfa_bpb": product,
        "gain_bpb": base - product,
    }


@torch.inference_mode()
def evaluate() -> dict:
    proof = _read(OUTPUT / "bpe_dfa_verification.json")
    if (
        proof["train_pairs"] != 500_000_000
        or not proof["synthetic_pairs"]
        or proof["false_bans"]
        or proof["merge_mismatches"]
    ):
        raise ValueError("DFA verification failed")
    manifest = _read(DATA / "manifest.json")
    reference = _read(OFFICIAL / "leaderboard/referencia/baseline/bpb/ck_100.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    model = (
        AutoModelForCausalLM.from_pretrained(
            CHECKPOINT, local_files_only=True, dtype="auto"
        )
        .eval()
        .cuda()
    )
    if model.config.max_position_embeddings != WINDOW or model.dtype != torch.float32:
        raise ValueError("Expected the frozen 1000-token FP32 baseline")
    dfa = BPEProductDFA.from_tokenizer_json(TOKENIZER).eval().cuda()
    start = time.perf_counter()
    languages = {}
    for lang in WEIGHTS:
        scores = _score_language(model, dfa, tokenizer, manifest["languages"][lang])
        official = reference["results"][f"spanislm_bpb_{lang}"]["bits_per_byte,none"]
        scores["reference_error"] = abs(official - scores["baseline_bpb"])
        if scores["reference_error"] > 0.001:
            raise ValueError(f"Baseline outside official tolerance for {lang}")
        languages[lang] = scores
        print(lang, scores, flush=True)
    return {
        "task": "spanislm_bpb_heldout",
        "version": manifest["version"],
        "checkpoint": "rubenfb23/parametro-golfo-baseline/ck_100",
        "gpu": torch.cuda.get_device_name(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.perf_counter() - start,
        "batch_size": BATCH_SIZE,
        "prefix_token_id": 1,
        "max_length": WINDOW,
        "languages": languages,
        "weighted": {
            key: sum(weight * languages[lang][key] for lang, weight in WEIGHTS.items())
            for key in ("baseline_bpb", "dfa_bpb", "gain_bpb")
        },
    }


if __name__ == "__main__":
    with gpu_lock():
        report = evaluate()
    (OUTPUT / "baseline_dfa_bpb.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(report["weighted"])
