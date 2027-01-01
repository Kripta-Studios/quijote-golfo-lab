"""Export the frozen model and run the unmodified official harness and diagnostics."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from .dev_mirror import OUT
from .runtime import ARTIFACTS, ROOT, gpu_lock
from .wrapper import Phase0CausalLMWrapper

REPO = ROOT / "parametro-golfo"
TOOLS = REPO / "evals/bpb_heldout/tools"


def export(anchor: str, stage: int) -> Path:
    source = ARTIFACTS / "models" / anchor / "ck_100"
    out = OUT / anchor
    dest = out / f"{anchor}_stage{stage}"
    frozen = json.loads((out / "frozen.json").read_text())
    if anchor == "picaro-v6" and stage:
        shared = out / f"{anchor}_stage0"
        if not (shared / "config.json").exists():
            export(anchor, 0)
        dest.mkdir(exist_ok=True)
        for path in shared.iterdir():
            if path.name != "config.json" and path.is_file():
                target = dest / path.name
                if not target.exists():
                    target.hardlink_to(path)
                elif not target.samefile(path):
                    raise ValueError(f"Stale stage file {target}")
        cfg = json.loads((shared / "config.json").read_text())
        cfg.update(params=frozen[str(stage)], stage=stage)
        (dest / "config.json").write_text(json.dumps(cfg, indent=2))
        return dest
    model = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=True, local_files_only=True
    ).eval()
    wrapper = Phase0CausalLMWrapper.wrap(model, stage, frozen[str(stage)]).eval()
    for key, value in load_file(out / "ck_100.safetensors").items():
        getattr(wrapper, key).copy_(value)
    wrapper.save_pretrained(dest)
    for path in source.glob("*.py"):
        shutil.copyfile(path, dest / path.name)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(source / name, dest / name)
    if anchor == "baseline":
        loaded = AutoModelForCausalLM.from_pretrained(
            dest, trust_remote_code=True, local_files_only=True
        )
        restored = loaded.state_dict()
        for key, value in wrapper.state_dict().items():
            if not torch.equal(value, restored[key]):
                raise ValueError(f"Export changed {key}")
    return dest


def evaluate_checkpoint(model: Path, out: Path, stage: int, batch: int) -> None:
    name = f"s{stage}" if stage else "raw"
    dest = out / name
    if list(dest.rglob("results_*.json")):
        raise FileExistsError(dest)
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model},prefix_token_id=1,trust_remote_code=True",
        "--tasks",
        "spanislm_bpb_heldout",
        "--include_path",
        str(TOOLS.parent / "tasks"),
        "--batch_size",
        str(batch),
        "--output_path",
        str(dest),
        "--log_samples",
    ]
    print(cmd, flush=True)
    with gpu_lock():
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        duration = time.perf_counter() - start
    (out / f"{name}_seconds.json").write_text(json.dumps(duration))
    subprocess.run([sys.executable, TOOLS / "bpb_ponderado.py", dest], check=True)


def diagnostics(anchor: str, stage: int, reference: str = "raw") -> None:
    out = OUT / anchor
    name = f"s{stage}"
    for script, first, second, extra in [
        ("diagnostico_bpb", "--run", "--comparar", ["--excluir-top", "5"]),
        ("bootstrap_pareado", "--run-a", "--run-b", ["--replicates", "5000"]),
    ]:
        subprocess.run(
            [
                sys.executable,
                TOOLS / f"{script}.py",
                first,
                out / reference,
                second,
                out / name,
                "--repo",
                REPO,
                "--json",
                out / f"{name}_{reference}_{script}.json",
                *extra,
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    parser.add_argument("stages", nargs="+", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    for stage in args.stages:
        if args.diagnostics:
            diagnostics(args.anchor, stage)
            if stage > 5:
                diagnostics(args.anchor, stage, f"s{stage - 1}")
        else:
            directory = OUT / args.anchor
            result = directory / (f"s{stage}" if stage else "raw")
            if list(result.rglob("results_*.json")):
                raise FileExistsError(result)
            model = (
                export(args.anchor, stage)
                if stage or args.anchor == "picaro-v6"
                else ARTIFACTS / "models" / args.anchor / "ck_100"
            )
            evaluate_checkpoint(model, directory, stage, args.batch)
