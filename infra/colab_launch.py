"""Train a fixed-depth v2 rung on Colab and evaluate its exported weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp

from infra.eval_all import CUTS
from train.run_ladder import FULL_V2_AUDITS, Inputs, Rung, recipe

SOURCE = Path(__file__).resolve().parents[1]
DATA_REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"


@dataclass(frozen=True)
class Hardware:
    microbatch: int
    cpu_offload: bool
    grad_ckpt: bool


def profile(vram_gb: float) -> Hardware:
    if vram_gb >= 80:
        return Hardware(16, False, False)
    if vram_gb >= 38:
        return Hardware(8, False, False)
    if vram_gb >= 22:
        return Hardware(4, True, True)
    raise ValueError("Select an L4, A100 or G4 runtime with at least 22 GB")


def detect_vram() -> float:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime or use --dry-run --vram-gb 40")
    device = torch.cuda.get_device_properties(0)
    print(device.name, flush=True)
    return device.total_memory / 1e9


def estimate(tokens: int, tokens_per_second: float, cu_per_hour: float | None) -> dict:
    """Training only. Rates are measurements or explicit scenario inputs."""
    if (
        tokens < 0
        or not 0 < tokens_per_second < math.inf
        or (cu_per_hour is not None and not 0 <= cu_per_hour < math.inf)
    ):
        raise ValueError("Invalid token count, throughput or Colab rate")
    seconds = tokens / tokens_per_second
    return {
        "tokens": tokens,
        "tokens_per_second": tokens_per_second,
        "hours": seconds / 3600,
        "compute_units": None if cu_per_hour is None else seconds * cu_per_hour / 3600,
    }


def train_command(
    rung: Rung, root: Path, out: Path, hw: Hardware, save_every_seconds: int = 1800
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "train.run_ladder",
        "--rung",
        rung.value,
        "--root",
        str(root),
        "--out",
        str(out),
        "--microbatch",
        str(hw.microbatch),
        "--soap-freq",
        "20",
        "--compile-attn",
        "--save-every-seconds",
        str(save_every_seconds),
        "--cpu-offload" if hw.cpu_offload else "--no-cpu-offload",
    ]
    if not hw.grad_ckpt:
        cmd.append("--no-grad-ckpt")
    if (out / "resume.pt").is_file():
        cmd.append("--resume")
    return cmd


def ppmi_command(inputs: Inputs, track: str, dest: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "quijote_x.ppmi_svd_init",
        str(inputs.shards[0]),
        str(inputs.tokenizer),
        "--preset",
        track,
        "--output",
        str(dest),
    ]


def prepare(rung: Rung, root: Path, drive: Path, resume: bool) -> None:
    spec = recipe(rung)
    inputs = Inputs.resolve(spec, root)
    if not inputs.tokenizer.is_file():
        raise FileNotFoundError(inputs.tokenizer)
    for shard in inputs.shards:
        if not shard.is_file():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "rubenfb23/parametro-golfo-train",
                f"data/{shard.name}",
                repo_type="dataset",
                revision=DATA_REVISION,
                local_dir=root / "datos",
            )
    dest = inputs.ppmi_path
    if resume or dest is None or dest.is_file():
        return
    cache = drive / "quijote_x" / dest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    if cache.is_file():
        shutil.copyfile(cache, temp)
    else:
        subprocess.run(
            ppmi_command(inputs, spec.track, temp),
            cwd=SOURCE,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        pending = cache.with_suffix(".pending")
        shutil.copyfile(temp, pending)
        pending.replace(cache)
    temp.replace(dest)


def eval_command(
    repo: Path, run: Path, results: Path, *, final_only: bool
) -> list[str]:
    script = repo / "evals/bpb_heldout/tools/evaluar_ejecucion.py"
    cmd = [
        sys.executable,
        str(script),
        str(run),
        "--salida",
        str(results),
        "--batch-size",
        "1",
        "--model-args-extra",
        "trust_remote_code=True,dtype=auto",
        "--log-samples",
    ]
    return cmd + (["--cortes", "ck_100"] if final_only else [])


def verify_command(repo: Path, checkpoint: Path, report: Path) -> list[str]:
    return [
        sys.executable,
        "-I",
        str(SOURCE / "phase0/isolated.py"),
        str(checkpoint),
        str(repo / "leaderboard"),
        str(report),
        "--prepare",
    ]


def verify_export(repo: Path, checkpoint: Path, report: Path) -> None:
    """Stage only leaderboard files. Drive does not support hard links."""
    with TemporaryDirectory() as folder:
        stage = Path(folder) / checkpoint.name
        stage.mkdir()
        for pattern in ("config.json", "*.safetensors*", "*.py"):
            for path in checkpoint.glob(pattern):
                shutil.copyfile(path, stage / path.name)
        subprocess.run(
            verify_command(repo, stage, report),
            check=True,
            cwd=folder,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_MODULES_CACHE": str(Path(folder) / "hf"),
            },
        )
    if not json.loads(report.read_text(encoding="utf-8"))["passed"]:
        raise RuntimeError(f"PR 149 failed for {checkpoint}")


def inner6(source: Path, dest: Path) -> None:
    """Only change the inference config in the local copy."""
    shutil.copytree(source, dest)
    config = dest / "config.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data["inner_routes"] = "inner6"
    config.write_text(json.dumps(data, indent=2), encoding="utf-8")


def phase0_v3(source: Path, dest: Path) -> None:
    """Add the parameter-free GBMC expert to Inner6, with isolated document rows."""
    from phase0.wrapper import Phase0CausalLMWrapper
    from quijote_x import QuijoteXForCausalLM

    model, info = QuijoteXForCausalLM.from_pretrained(
        source, local_files_only=True, dtype="auto", output_loading_info=True
    )
    if any(info.values()):
        raise RuntimeError(info)
    wrapper = Phase0CausalLMWrapper.wrap(
        model,
        stage=1,
        use_gbmc=True,
        eval_row_isolated=True,
        params={"mixer": {"prior": [0.99, 0.01]}},
    )
    wrapper.export_checkpoint(dest, tokenizer_source_dir=source)


def evaluate(root: Path, out: Path, phase0: bool) -> dict:
    from quijote_x.gpu_lock import gpu_lock

    repo = root / "parametro-golfo"
    scores = {}

    def score(mode: str, run: Path):
        result = out / "eval" / mode
        result.mkdir(parents=True, exist_ok=True)
        for cut in CUTS if mode == "raw" else ("ck_100",):
            report = result / f"pr149_{cut}.json"
            verify_export(repo, run / cut, report)
        subprocess.run(
            eval_command(repo, run, result, final_only=mode != "raw"),
            check=True,
            cwd=repo,
        )
        final = json.loads((result / "evolucion_bpb.json").read_text(encoding="utf-8"))[
            "final"
        ]
        verified = json.loads(
            (result / "pr149_ck_100.json").read_text(encoding="utf-8")
        )
        scores[mode] = {
            "bpb": final["ponderado"],
            "serialized_elements": verified["contar_parametros"],
            "pr149": verified["passed"],
        }

    with gpu_lock(root / "artifacts/gpu.lock"):
        score("raw", out)
        variants = out / "variants"
        for mode, build, source in (
            ("inner6", inner6, out / "ck_100"),
            ("phase0_v3", phase0_v3, variants / "inner6/ck_100"),
        ):
            if mode == "phase0_v3" and not phase0:
                continue
            run = variants / mode
            run.mkdir(exist_ok=True, parents=True)
            checkpoint = run / "ck_100"
            if not checkpoint.is_dir():
                with TemporaryDirectory(dir=run) as folder:
                    temp = Path(folder) / "ck_100"
                    build(source, temp)
                    temp.replace(checkpoint)
            score(mode, run)
    return scores


def progress(path: Path, total: int, rate: float | None) -> None:
    try:
        if not path.is_file():
            return
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            lines = stream.readlines()
        if len(lines) < 3:
            return
        # The first/last record may be partial during a concurrent append.
        records = [json.loads(line) for line in lines[1:] if line.endswith(b"\n")]
        if not records:
            return
        speed = median(row["tokens_per_s"] for row in records)
        remaining = total - records[-1]["rows"] * 1000
    except (OSError, ValueError, KeyError):
        return
    print("Remaining training estimate", estimate(remaining, speed, rate), flush=True)


def preserve_first_attempt(out: Path) -> None:
    """Preserve interrupted logs when the first timed save never finished."""
    if (out / "resume.pt").is_file() or not out.is_dir():
        return
    if any(out.glob("ck_*")):
        raise FileNotFoundError(f"Checkpoints present but missing {out / 'resume.pt'}")
    logs = [
        out / name
        for name in ("speed.jsonl", "metrics.jsonl", "flop_audits.jsonl", "resume.tmp")
        if (out / name).is_file()
    ]
    if logs:
        archive = Path(mkdtemp(prefix="interrupted-", dir=out))
        for path in logs:
            path.rename(archive / path.name)
        print("No completed resume state. Saved partial files in", archive, flush=True)


def launch(cmd: list[str], out: Path, tokens: int, rate: float | None) -> None:
    with subprocess.Popen(cmd, cwd=SOURCE) as worker:
        while True:
            try:
                status = worker.wait(timeout=60)
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
                return
            except subprocess.TimeoutExpired:
                progress(out / "speed.jsonl", tokens, rate)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rung", type=Rung, choices=tuple(FULL_V2_AUDITS), required=True
    )
    parser.add_argument("--root", type=Path, default=Path("/content/CervantesLab"))
    parser.add_argument(
        "--drive", type=Path, default=Path("/content/drive/MyDrive/CervantesLab")
    )
    parser.add_argument("--save-every-seconds", type=int, default=1800)
    parser.add_argument("--vram-gb", type=float, help="Simulate hardware for --dry-run")
    parser.add_argument("--tokens-per-second", type=float)
    parser.add_argument("--cu-per-hour", type=float, help="Current rate from Colab")
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Offload, checkpoint and use microbatch one",
    )
    parser.add_argument("--phase0-v3", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args(argv)
    if args.save_every_seconds <= 0 or (args.vram_gb is not None and not args.dry_run):
        parser.error("Use a positive interval and simulate VRAM only with --dry-run")
    if args.cu_per_hour is not None and not 0 <= args.cu_per_hour < math.inf:
        parser.error("Invalid CU rate")
    vram = args.vram_gb
    if vram is None:
        vram = 40 if args.dry_run else detect_vram()
    hw = profile(vram)
    if args.low_memory:
        hw = Hardware(1, True, True)
    rung = args.rung
    root, drive = args.root.resolve(), args.drive.resolve()
    out = drive / "train" / rung.value
    cmd = train_command(rung, root, out, hw, args.save_every_seconds)
    import numpy as np

    from train.planning import training_plan

    cfg, count = recipe(rung).training(hw.microbatch, 101)
    last = training_plan(cfg, np.ones(1))[-1]
    tokens = (last.start + last.size) * cfg.length
    print(
        json.dumps(
            dict(
                rung=rung.value,
                vram_gb=vram,
                **asdict(hw),
                parameters=count,
                tokens=tokens,
                flops=last.end,
                output=str(out),
            ),
            indent=2,
        )
    )
    if args.tokens_per_second is not None:
        print(
            "Full training estimate",
            estimate(tokens, args.tokens_per_second, args.cu_per_hour),
        )
    if rung == Rung.GOLFO_V2_SOTA and not hw.cpu_offload:
        print(
            "Golfo cooldown needs 48.8 GiB for EMA and snapshots alone. Use --low-memory with High-RAM."
        )
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        inputs = Inputs.resolve(recipe(rung), root)
        if (
            "--resume" not in cmd
            and inputs.ppmi_path
            and not inputs.ppmi_path.is_file()
        ):
            print(
                shlex.join(ppmi_command(inputs, recipe(rung).track, inputs.ppmi_path))
            )
        if not args.train_only:
            repo = root / "parametro-golfo"
            for mode in (
                ("raw", "inner6", "phase0_v3") if args.phase0_v3 else ("raw", "inner6")
            ):
                run = out if mode == "raw" else out / "variants" / mode
                result = out / "eval" / mode
                print(
                    shlex.join(
                        eval_command(repo, run, result, final_only=mode != "raw")
                    )
                )
        return
    if not drive.is_dir():
        if drive.parent.is_dir():
            drive.mkdir(parents=True, exist_ok=True)
        else:
            parser.error("Mount Drive before launching")
    summary = out / "resumen.json"
    if not summary.is_file():
        prepare(rung, root, drive, "--resume" in cmd)
        preserve_first_attempt(out)
        launch(cmd, out, tokens, args.cu_per_hour)
    training = json.loads(summary.read_text(encoding="utf-8"))
    if (
        training["parcial"]
        or training["tokens"] != tokens
        or training["flops"] != last.end
    ):
        raise ValueError("Incomplete or incompatible run")
    scores = {} if args.train_only else evaluate(root, out, args.phase0_v3)
    print(
        "Submission summary",
        json.dumps(
            {
                "rung": rung.value,
                "path": str(out),
                "training": training,
                "evaluation": scores,
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
