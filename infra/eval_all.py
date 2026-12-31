"""Evaluate a completed run once all model and data choices are final.

The baseline is a directory of five previous lm-eval outputs with samples.
Submission metadata is a JSON object of envio.json fields, including activos
under parametros, flops, como_se_cuentan_los_flops and filas_repetidas.
The official verifier measures totales. No files are published.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return data


def _results(root: Path) -> Path:
    found = list(root.rglob("results_*.json"))
    if len(found) != 1:
        raise ValueError(
            f"Expected one lm-eval result under {root}, found {len(found)}"
        )
    return found[0].parent


def _metadata(path: Path) -> dict[str, Any]:
    data = _read(path)
    if data.get("como_se_cuentan_los_flops") in (None, "", "6ND"):
        raise ValueError(
            "Provide the staged FLOP formula. 6ND excludes auxiliary work."
        )
    if "flops" not in data or "filas_repetidas" not in data:
        raise ValueError("Missing flops or filas_repetidas")
    params = data.get("parametros")
    if not isinstance(params, dict) or "activos" not in params:
        raise ValueError("Missing parametros.activos")
    return data


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "run", "baseline", "output", "metadata", "pr149"):
        parser.add_argument(
            "--" + arg, required=True, type=lambda s: Path(s).absolute()
        )
    parser.add_argument("--name", required=True)
    year, week, _ = date.today().isocalendar()
    parser.add_argument("--week", default=f"{year}-S{week:02d}")
    parser.add_argument(
        "--pr149-arg",
        action="append",
        help="Override checkpoint and output positional arguments using {checkpoint} and {output}",
    )
    parser.add_argument(
        "--codigo-revisado",
        action="store_true",
        help="Allow execution of reviewed custom model code",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", args.name) or not re.fullmatch(
        r"\d{4}-S\d{2}", args.week
    ):
        parser.error(
            "Expected a lowercase submission name and an ISO week like 2026-S53"
        )
    verify_args = args.pr149_arg or ["{checkpoint}", "{output}"]
    if not any("{checkpoint}" in a for a in verify_args):
        parser.error("PR149 command requires {checkpoint}")

    repo, run, out = args.repo, args.run, args.output
    tools = repo / "evals" / "bpb_heldout" / "tools"
    board = repo / "leaderboard"
    destination = out / "envios" / args.week / args.name

    def execute(*parts: str | Path, count: bool = False, cwd: Path = repo) -> str:
        cmd = [sys.executable, *map(str, parts)]
        if args.dry_run:
            print(shlex.join(cmd))
            return ""
        result = subprocess.run(
            cmd,
            check=True,
            cwd=board if count else cwd,
            text=True,
            stdout=subprocess.PIPE if count else None,
        )
        return result.stdout or ""

    baselines = {cut: args.baseline / cut for cut in CUTS}
    if not args.dry_run:
        metadata = _metadata(args.metadata)
        if destination.exists():
            raise FileExistsError(destination)
        if out.resolve() == args.baseline.resolve():
            raise ValueError("Baseline and candidate outputs must be distinct")
        for cut in CUTS:
            if not (run / cut).is_dir():
                raise FileNotFoundError(run / cut)
            baselines[cut] = _results(baselines[cut])

    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    package = args.pr149.parent
    verifier = [args.pr149]
    cwd = repo
    if package.name == "phase0":
        # A package-relative import provides the shared GPU lock.
        verifier = ["-m", "phase0." + args.pr149.stem]
        cwd = package.parent
    for cut in CUTS:
        report = out / f"pr149_{cut}.json"
        execute(
            *verifier,
            *(
                a.replace("{checkpoint}", str(run / cut)).replace(
                    "{output}", str(report)
                )
                for a in verify_args
            ),
            cwd=cwd,
        )
    extra = (
        ["--model-args-extra", "trust_remote_code=True"] if args.codigo_revisado else []
    )
    execute(
        tools / "evaluar_ejecucion.py", run, "--salida", out, "--log-samples", *extra
    )
    for cut in CUTS:
        baseline = baselines[cut]
        candidate = out / cut if args.dry_run else _results(out / cut)
        execute(
            tools / "diagnostico_bpb.py",
            "--repo",
            repo,
            "--run",
            baseline,
            "--comparar",
            candidate,
            "--excluir-top",
            "5",
            "--json",
            out / f"diagnostico_{cut}.json",
        )
        # A minus B is positive when the candidate lowers BPB.
        execute(
            tools / "bootstrap_pareado.py",
            "--repo",
            repo,
            "--run-a",
            baseline,
            "--run-b",
            candidate,
            "--replicates",
            "5000",
            "--json",
            out / f"bootstrap_{cut}.json",
        )

    measured = execute(
        "-c",
        "import sys; from pathlib import Path; from verificar import contar_parametros; "
        "print(contar_parametros(Path(sys.argv[1])))",
        run / "ck_100",
        count=True,
    )
    stage = (
        nullcontext(destination.parent) if args.dry_run else TemporaryDirectory(dir=out)
    )
    with stage as temp:
        folder = Path(temp) / args.name
        execute(
            board / "preparar_envio.py",
            "--run",
            run,
            "--eval",
            out,
            "--nombre",
            args.name,
            "--semana",
            args.week,
            "--salida",
            folder,
        )
        if not args.dry_run:
            path = folder / "envio.json"
            submission = _read(path) | metadata
            submission.update(nombre=args.name, semana=args.week)
            submission["parametros"]["totales"] = int(measured)
            payload = json.dumps(
                submission, indent=2, ensure_ascii=False, allow_nan=False
            )
            if "RELLENAR" in payload:
                raise ValueError(
                    "Incomplete submission metadata, RELLENAR fields remain"
                )
            path.write_text(payload + "\n", encoding="utf-8")
        execute(board / "generar.py", "--comprobar", folder)
        if not args.dry_run:
            destination.parent.mkdir(exist_ok=True, parents=True)
            folder.rename(destination)
            print(destination)


if __name__ == "__main__":
    main()
