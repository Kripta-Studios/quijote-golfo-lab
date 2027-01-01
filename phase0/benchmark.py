"""Export the frozen model and run the unmodified official harness and diagnostics."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from .calibrate import STAGES, load_dfa, load_indexes
from .dev_mirror import OUT
from .runtime import ARTIFACTS, ROOT, gpu_lock
from .wrapper import Phase0CausalLMWrapper

REPO = ROOT / "parametro-golfo"
TOOLS = REPO / "evals/bpb_heldout/tools"


def export(anchor: str, stage: int) -> Path:
    source = ARTIFACTS / "models" / anchor / "ck_100"
    out = OUT / anchor
    dest = out / f"{anchor}_stage{stage}"
    frozen = json.loads((out / "frozen_v2.json").read_text())[str(stage)]
    specs = frozen.get("index_experts", [])
    prior = frozen["params"].get("mixer", {}).get("prior", [])
    model = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=True, local_files_only=True
    ).eval()
    wrapper = Phase0CausalLMWrapper.wrap(
        model,
        stage,
        **frozen,
        dfa=load_dfa() if stage else None,
        index_store=load_indexes(specs, prior, final=True),
        whiten_tensors=load_file(out / "ck_100.safetensors"),
    )
    return wrapper.export_checkpoint(dest, source, source)


def gate(model: Path, output: Path) -> None:
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        isolated = Path(tmp) / "ck_100"
        isolated.mkdir()
        for pattern in ("config.json", "*.safetensors*", "*.py"):
            for path in model.glob(pattern):
                (isolated / path.name).hardlink_to(path)
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_MODULES_CACHE": str(Path(tmp) / "hf"),
        }
        with gpu_lock():
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-X",
                    "faulthandler",
                    Path(__file__).with_name("isolated.py"),
                    isolated,
                    REPO / "leaderboard",
                    output,
                ],
                env=env,
                cwd=tmp,
                check=True,
            )
    if not json.loads(output.read_text())["passed"]:
        raise RuntimeError("PR 149 failed")


def evaluate_checkpoint(model: Path, out: Path, stage: int, batch: int) -> None:
    name = f"s{stage}" if stage else "raw"
    dest = out / name
    if list(dest.rglob("results_*.json")):
        raise FileExistsError(dest)
    gate(model, out / f"verify_{stage}.json")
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


def run(
    anchor: str,
    stages: list[int],
    batch: int,
    diagnostics_only: bool = False,
    *,
    prepared: bool = False,
) -> None:
    out = OUT / anchor
    for stage in stages:
        name = f"s{stage}" if stage else "raw"
        model = out / f"{anchor}_stage{stage}"
        if not diagnostics_only:
            if not list((out / name).rglob("results_*.json")):
                if not prepared:
                    # Release the exporter's mapped checkpoint and native allocations
                    # before starting the independent verifier process.
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "phase0.benchmark",
                            anchor,
                            str(stage),
                            "--export-only",
                        ],
                        check=True,
                    )
                cfg = json.loads((model / "config.json").read_text())
                frozen = json.loads((out / "frozen_v2.json").read_text())[str(stage)]
                if (
                    cfg["stage"] != stage
                    or cfg["params"] != frozen["params"]
                    or cfg["use_dfa"] != bool(stage)
                    or cfg["index_experts"] != frozen.get("index_experts", [])
                ):
                    raise ValueError(f"Stale {model.name} export")
                evaluate_checkpoint(model, out, stage, batch)
            if (
                not (out / f"verify_{stage}.json").exists()
                or not json.loads((out / f"verify_{stage}.json").read_text())["passed"]
            ):
                raise RuntimeError("Missing or invalid verification result")
            position = out / f"position{stage}.json"
            if not position.exists():
                subprocess.run(
                    [sys.executable, "-m", "phase0.position", anchor, str(stage)],
                    check=True,
                )
        if stage:
            diagnostics(anchor, stage)
            prev = STAGES[STAGES.index(stage) - 1]
            if prev:
                diagnostics(anchor, stage, f"s{prev}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", choices=["baseline", "picaro-v6"])
    parser.add_argument("stages", nargs="*", type=int, default=list(STAGES))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--diagnostics", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-only", action="store_true")
    mode.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    if args.export_only:
        for stage in args.stages:
            print(export(args.anchor, stage), flush=True)
    else:
        run(
            args.anchor,
            args.stages,
            args.batch,
            args.diagnostics,
            prepared=args.prepared,
        )
