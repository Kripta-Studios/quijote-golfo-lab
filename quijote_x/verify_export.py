"""Round-trip Mini with train-only PPMI through the local leaderboard packaging checks."""

import gc
import importlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from .config import QuijoteXConfig
from .modeling_quijote_x import QuijoteXForCausalLM, export_hf_checkpoint
from .ppmi_svd_init import SHARD, train_rows


@torch.no_grad()
def main() -> None:
    from .gpu_lock import find_lab_root

    lab = find_lab_root(Path(__file__))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(lab / "parametro-golfo/leaderboard"))
    verifier = importlib.import_module("verificar")
    folder = Path("artifacts/quijote_x")
    torch.manual_seed(101)
    tokens = torch.from_numpy(
        next(train_rows(lab / "datos/data" / SHARD))[:1, :32].copy()
    ).long()
    torch.set_default_dtype(torch.bfloat16)
    model = QuijoteXForCausalLM(QuijoteXConfig.mini_final()).eval()
    state = load_file(folder / "ppmi_svd_mini.safetensors")
    for name in ("exact", "canonical"):
        getattr(model.chorus, name).weight.copy_(state[name + ".weight"])
    del state
    reference = model(tokens).logits
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        export_hf_checkpoint(model, path, max_shard_size="2GB")
        del model
        gc.collect()
        torch.set_default_dtype(torch.float32)
        for file in path.iterdir():
            if (
                file.name != "config.json"
                and file.suffix != ".py"
                and ".safetensors" not in file.name
            ):
                file.unlink()
        assert verifier.preparar_modelo(path, codigo_revisado=True)
        elements = verifier.contar_parametros(path)
        loaded = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, local_files_only=True, dtype="auto"
        )
        diff = (reference - loaded(tokens).logits).abs().max().item()
        result = {
            "serialized_elements": elements,
            "max_abs_diff": diff,
            "parameters": sum(p.numel() for p in loaded.parameters()),
            "dtype": str(loaded.dtype),
            "shards": len(list(path.glob("*.safetensors"))),
            "canonical_classes": loaded.chorus.canonical_ids.unique().numel(),
            "auto_map": loaded.config.auto_map,
        }
        print(result)
        assert diff == 0 and result["canonical_classes"] == 12503
        (folder / "export.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        del loaded
        gc.collect()


if __name__ == "__main__":
    main()
