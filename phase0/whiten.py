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
from .picaro import pack_experts
from .runtime import ARTIFACTS, gpu_lock
from .wrapper import backbone_outputs


def training_states(
    model: PreTrainedModel, rows: int, length: int, batch_size: int
) -> Iterator[Tensor]:
    if not (0 < rows <= 250_000 and length == 512):
        raise ValueError(
            "Require training prefixes of length 512 within the first 250,000 rows"
        )
    done = 0
    for batch in pq.ParquetFile(SHARD).iter_batches(batch_size, columns=["tokens"]):
        x = batch.column(0).flatten().to_numpy().reshape(len(batch), 1001)
        ids = torch.tensor(
            x[: rows - done, :length], device=model.device, dtype=torch.long
        )
        if model.config.model_type == "picaro_v6_phrase":
            yield model.distributions(ids, aux=False, use_grouped_mm=False)[0]
        else:
            yield backbone_outputs(model, ids)[1]
        done += len(ids)
        if done % (100 * batch_size) == 0:
            print(done, flush=True)
        if done == rows:
            return
    raise ValueError("Training shard ended early")


def effective_head(model: PreTrainedModel) -> Tensor:
    if model.config.model_type == "picaro_v6_phrase":
        return (
            model.head.weight.float()
            + model.morph_to_head(model._compose_morph_matrix()).float()
        )
    return model.get_output_embeddings().weight.float()


@torch.inference_mode()
def fit_projection(states: Iterator[Tensor], head: Tensor) -> dict[str, Tensor]:
    """Stream centered moments in FP64, then align whitened axes with readout energy."""
    d = head.size(1)
    total = head.new_zeros(d, dtype=torch.float64)
    gram = head.new_zeros((d, d), dtype=torch.float64)
    n = 0
    for batch in states:
        x = batch.flatten(0, -2).float()
        if n == 0:
            shift = x.mean(0)
        x = x - shift
        total.add_(x.sum(0, dtype=torch.float64))
        gram.add_(x.T @ x)
        n += len(x)
    if not n:
        raise ValueError("Empty training prefix")
    mean = total / n
    cov = gram / n - torch.outer(mean, mean)
    cov.diagonal().add_(cov.trace() * (0.01 / d))
    eig, axes = torch.linalg.eigh(cov)
    if eig.min() <= 0:
        raise ValueError("Degenerate training covariance")
    wh = (axes * eig.rsqrt()) @ axes.T
    root = (axes * eig.sqrt()) @ axes.T
    readout = head.double() @ root
    _, vec = torch.linalg.eigh(readout.T @ readout)
    rls = vec[:, -128:].flip(1).T @ wh
    return {
        "mu": (shift + mean).float(),
        "W_wh": wh.float().contiguous(),
        "W_rls": rls.float().contiguous(),
    }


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
    tensors = fit_projection(
        training_states(model, rows, length, batch), effective_head(model)
    )
    if not all(torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Non-finite whitening matrix")
    dest = OUT / anchor / f"{checkpoint}.safetensors"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        dest,
        metadata={"rows": str(rows), "length": str(length), "checkpoint": checkpoint},
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    parser.add_argument("checkpoint", choices=["ck_050", "ck_100"])
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    with gpu_lock():
        print(fit(**vars(parser.parse_args())))
