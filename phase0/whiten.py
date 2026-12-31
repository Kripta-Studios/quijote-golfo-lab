"""Fit whitening from training prefixes with no access to the mirror or exam."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoModelForCausalLM, PreTrainedModel

from .dev_mirror import OUT, SHARD
from .neural_cache import estimate_whitening_matrix
from .picaro import pack_experts
from .runtime import ARTIFACTS, gpu_lock


def training_states(
    model: PreTrainedModel, rows: int, length: int, batch_size: int
) -> Iterator[Tensor]:
    if not (0 < rows <= 250_000 and 0 < length <= 1000):
        raise ValueError("Require training prefixes within the first 250,000 rows")
    done = 0
    for batch in pq.ParquetFile(SHARD).iter_batches(batch_size, columns=["tokens"]):
        x = batch.column(0).flatten().to_numpy().reshape(len(batch), 1001)
        ids = torch.tensor(
            x[: rows - done, :length], device=model.device, dtype=torch.long
        )
        if model.config.model_type == "picaro_v6_phrase":
            yield model.distributions(ids, aux=False, use_grouped_mm=False)[0]
        else:
            yield model.base_model(input_ids=ids, use_cache=False).last_hidden_state
        done += len(ids)
        if done % (100 * batch_size) == 0:
            print(done, flush=True)
        if done == rows:
            return
    raise ValueError("Training shard ended early")


@torch.inference_mode()
def fit(anchor: str, checkpoint: str, rows: int, length: int, batch: int) -> Path:
    directory = ARTIFACTS / "models" / anchor / checkpoint
    model = AutoModelForCausalLM.from_pretrained(
        directory, trust_remote_code=True, local_files_only=True
    ).eval()
    if anchor == "picaro-v6":
        # Neither the n-gram nor phrase tables participate in the neural readout.
        for key in list(model._buffers):
            if key.startswith(("br_", "ng_")):
                delattr(model, key)
    model.cuda()
    if anchor == "picaro-v6":
        ids = torch.arange(2, 130, device=model.device)[None]
        reference = model.distributions(ids, aux=False, use_grouped_mm=False)[0]
        pack_experts(model)
        packed = model.distributions(ids, aux=False, use_grouped_mm=False)[0]
        print(
            "Pícaro hidden max abs diff",
            (packed - reference).abs().max().item(),
            flush=True,
        )
        torch.testing.assert_close(packed, reference, rtol=1e-4, atol=1e-4)
    mu, wh = estimate_whitening_matrix(training_states(model, rows, length, batch))
    if not torch.isfinite(wh).all():
        raise ValueError("Non-finite whitening matrix")
    dest = OUT / anchor / f"{checkpoint}.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"mu": mu.contiguous(), "W_wh": wh.contiguous()},
        dest,
        metadata={"rows": str(rows), "length": str(length), "checkpoint": checkpoint},
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    parser.add_argument("checkpoint", choices=["ck_050", "ck_100"])
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    with gpu_lock():
        print(fit(**vars(parser.parse_args())))
