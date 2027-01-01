"""Offline subprocess entry point. Its parent holds the lab GPU lock."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path

from transformers import AutoModelForCausalLM


def inspect(checkpoint: Path, leaderboard: Path) -> dict:
    if importlib.util.find_spec("phase0") is not None:
        raise RuntimeError("Run under python -I without a phase0 installation")
    sys.path.insert(0, str(leaderboard))
    verifier = runpy.run_path(str(leaderboard / "verificar.py"))
    sys.path.pop(0)
    count = verifier["contar_parametros"](checkpoint)
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
        device_map={"": "cuda:0"},
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Incomplete load: {info}")
    if any(t.device.type != "cpu" for t in model.index_store.buffers()):
        raise RuntimeError("Index left CPU")
    verify = runpy.run_path(str(Path(__file__).with_name("verify_pr149.py")))["verify"]
    return {"contar_parametros": count, "loading": info, **verify(model)}


if __name__ == "__main__":
    result = inspect(Path(sys.argv[1]), Path(sys.argv[2]))
    print(result, flush=True)
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
