"""Run the official positional diagnostic with Phase0 registered locally."""

import argparse
import runpy
import sys

from transformers import AutoConfig, AutoModelForCausalLM

from .benchmark import REPO, TOOLS
from .dev_mirror import OUT
from .runtime import ARTIFACTS, gpu_lock
from .wrapper import Phase0CausalLMWrapper, Phase0Config


def positions(anchor: str, stage: int) -> None:
    out = OUT / anchor
    model = out / f"{anchor}_stage{stage}"
    if stage == 0 and anchor == "baseline":
        model = ARTIFACTS / "models" / anchor / "ck_100"
    script = TOOLS / "bpb_por_posicion.py"
    AutoConfig.register("phase0", Phase0Config)
    AutoModelForCausalLM.register(Phase0Config, Phase0CausalLMWrapper)
    sys.argv = [
        str(script),
        "--modelo",
        str(model),
        "--repo",
        str(REPO),
        "--salida",
        str(out / f"position{stage}.json"),
        "--batch-size",
        "4",
        "--device",
        "cuda",
    ]
    with gpu_lock():
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    parser.add_argument("stage", type=int)
    positions(**vars(parser.parse_args()))
