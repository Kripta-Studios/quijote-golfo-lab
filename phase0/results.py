"""Summarize complete official runs and their paired diagnostics."""

import argparse
import json
from pathlib import Path

from .dev_mirror import LANGS, OUT


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def weighted(scores: list[float]) -> float:
    return (scores[0] + sum(scores)) / 5


def tables(anchor: str) -> str:
    root = OUT / anchor
    rows = [
        "|Stage|ES|CA|GL|EU|Weighted|Wiki|Gazette|Seconds|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    deltas = [
        "|Step|BPB gain|95% paired interval|P(gain > 0)|Winner changed without top 5|",
        "|---|---:|---:|---:|---|",
    ]
    for stage, prev in [(0, 0), (5, 0), (6, 5), (7, 6), (8, 7)]:
        name = f"s{stage}" if stage else "raw"
        reference = f"s{prev}" if prev else "raw"
        (run_path,) = (root / name).rglob("results_*.json")
        run = read(run_path)
        if (
            sum(v["effective"] for v in run["n-samples"].values()) != 600
            or run["max_length"] != 1000
        ):
            raise ValueError(f"Unexpected sample count or window in {name}")
        scores = [
            run["results"][f"spanislm_bpb_{lang}"]["bits_per_byte,none"]
            for lang in LANGS
        ]
        pair = f"{name}_{reference}" if stage else "s5_raw"
        stats = read(root / f"{pair}_bootstrap_pareado.json")
        source = "b" if stage else "a"
        if abs(weighted(scores) - stats["punto"]["ponderado"][source]) > 1e-8:
            raise ValueError(f"Diagnostic mismatch in {name}")
        domains = [
            weighted([stats["punto"][f"{lang}/{domain}"][source] for lang in LANGS])
            for domain in ("persus_v1", "boletines_v0")
        ]
        seconds = float(run["total_evaluation_time_seconds"])
        numbers = "|".join(f"{n:.8f}" for n in [*scores, weighted(scores), *domains])
        rows.append(f"|S0.{stage}|{numbers}|{seconds:.2f}|")
        if stage:
            diag = read(root / f"{pair}_diagnostico_bpb.json")
            if diag["validacion"]["errores"]:
                raise ValueError(f"Diagnostic errors in {name}")
            changed = diag["comparacion"]["ponderado"]["cambia_ganador"]
            s = stats["ponderado"]
            lo, hi = s["ic95"]
            deltas.append(
                f"|S0.{prev} to S0.{stage}|{s['punto']:.8f}|[{lo:.8f}, {hi:.8f}]|{s['p_delta_positivo']:.4f}|{changed}|"
            )
    return "\n".join([*rows, "", *deltas])


def deciles(anchor: str, stage: int) -> list[float]:
    stats = read(OUT / anchor / f"position{stage}.json")
    if stats["docs_procesados"] != 600:
        raise ValueError("Incomplete positional run")
    groups = stats["por_posicion_ventana"]
    return [
        weighted([groups[f"{lang}/pos{i}-{i + 99}"]["bpb"] for lang in LANGS])
        for i in range(0, 1000, 100)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", help="Run folder relative to PHASE0_RUN_DIR")
    args = parser.parse_args()
    print(tables(args.anchor))
