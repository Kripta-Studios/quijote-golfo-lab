"""Offline subprocess entry point. GPU runs require the parent's lab lock."""

import argparse
import importlib.util
import json
import runpy
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def inspect(
    checkpoint: Path,
    leaderboard: Path,
    *,
    cpu: bool = False,
    length: int = 1000,
    reference: Path | None = None,
    prepare: bool = False,
) -> dict:
    if importlib.util.find_spec("phase0") is not None:
        raise RuntimeError("Run under python -I without a phase0 installation")
    sys.path.insert(0, str(leaderboard))
    verifier = runpy.run_path(str(leaderboard / "verificar.py"))
    sys.path.pop(0)
    if prepare:
        verifier["preparar_modelo"](checkpoint, codigo_revisado=True)
    count = verifier["contar_parametros"](checkpoint)
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
        device_map={"": "cpu" if cpu else "cuda:0"},
        output_loading_info=True,
        dtype="auto",
    )
    if any(info.values()):
        raise RuntimeError(f"Incomplete load: {info}")
    if hasattr(model, "index_store") and any(
        t.device.type != "cpu" for t in model.index_store.buffers()
    ):
        raise RuntimeError("Index left CPU")
    if reference is not None:
        probe = torch.load(reference, map_location="cpu", weights_only=True)
        actual = model(probe["ids"].to(model.device)).logits.cpu()
        torch.testing.assert_close(actual, probe["logits"], rtol=0, atol=1e-5)
    verify = runpy.run_path(str(Path(__file__).with_name("verify_pr149.py")))["verify"]
    return {
        "contar_parametros": count,
        "loading": info,
        **verify(model, length, not cpu),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("leaderboard", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Install the official tokenizer in a temporary checkpoint copy",
    )
    parser.add_argument("--length", type=int, default=1000)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    result = inspect(
        args.checkpoint,
        args.leaderboard,
        cpu=args.cpu,
        length=args.length,
        reference=args.reference,
        prepare=args.prepare,
    )
    print(result, flush=True)
    args.output.write_text(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
