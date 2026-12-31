"""Check the full Golfo transition on a 12 GB GPU with layerwise CPU offload."""

import json
from pathlib import Path

import torch
from torch import nn

from .config import QuijoteXConfig
from .gpu_lock import gpu_lock
from .modeling_quijote_x import QuijoteXForCausalLM
from .ppmi_svd_init import SHARD, train_rows
from .uploop import uploop_expand


def _stage_on_gpu(module: nn.Module, inputs: tuple) -> None:
    module.cuda()


def _release(module: nn.Module, inputs: tuple, output: object) -> None:
    module.cpu()


@torch.no_grad()
def main() -> None:
    from .gpu_lock import find_lab_root

    lab = find_lab_root(Path(__file__))
    tokenizer = lab / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    tokens = torch.from_numpy(
        next(train_rows(lab / "datos/data" / SHARD))[:1, :192].copy()
    ).long()
    dest = Path("artifacts/quijote_x/golfo_growth.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock(lab / "artifacts/gpu.lock"):
        torch.manual_seed(101)
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            model = QuijoteXForCausalLM(QuijoteXConfig.golfo_phase_a()).eval()
        model.chorus.load_tokenizer(tokenizer)
        for module in [model.chorus, *model.layers[2:8]]:
            module.cpu()
            module.register_forward_pre_hook(_stage_on_gpu)
            module.register_forward_hook(_release)
        tokens = tokens.cuda()
        model.readout.eta.uniform_()
        model.readout.lambda_back.fill_(0.1)
        for layer in model.layers:
            if layer.unet_gamma is not None:
                layer.unet_gamma.fill_(0.1)
        torch.cuda.empty_cache()
        before = model(tokens).logits
        model, names = uploop_expand(model, QuijoteXConfig.golfo_final())
        torch.cuda.empty_cache()
        after = model(tokens).logits
        diff = (after - before).abs().max().item()
        result = {
            "max_abs_diff": diff,
            "inserted_tensors": len(names),
            "parameters": sum(p.numel() for p in model.parameters()),
            "gpu": torch.cuda.get_device_name(),
            "cpu_offload": True,
            "dtype": "bfloat16",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "tokens": tokens.numel(),
        }
        print(result)
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        assert diff < 1e-5


if __name__ == "__main__":
    main()
