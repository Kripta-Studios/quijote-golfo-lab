"""Write an offline RunPod transfer list and launchers. No SDK or credentials."""

import json
import subprocess
import sys
from pathlib import Path

from quijote_x.gpu_lock import find_lab_root

ENV = """# Tier A estimate $45-$59. H200 SXM Minigolfo seeds 101, 202, 303.
# Tier B estimate $125-$161 including B200 Golfo, seed 101, 1.2e18.
# Set remote volume destination for rsync, e.g. user@host:/workspace/CervantesLab
export VOLUME_DEST=
export LAB_ROOT=/workspace/CervantesLab
# Set HF_TOKEN via the pod secret store. RUNPOD_POD_ID comes from the pod.
# Optional HF_REPO overrides quijote-x-<rung>. Use a writable namespace.
# Run from the uploaded checkout. Each launch uploads and terminates one pod.
# bash ../../artifacts/runpod/launch_m3.sh --microbatch 8 --seed 101
"""

SYNC = """#!/usr/bin/env bash
set -euo pipefail
: "${VOLUME_DEST:?set volume destination}"
cd "$(dirname "$0")/../.."
manifest=artifacts/runpod/volume-${1:-mini}.txt
while IFS= read -r item; do
  [[ -e "$item" ]] || { echo "Missing $item" >&2; exit 1; }
done < "$manifest"
rsync -aRr --files-from="$manifest" ./ "$VOLUME_DEST/"
"""


def generate(root: Path, checkout: Path) -> None:
    out = root / "artifacts/runpod"
    out.mkdir(exist_ok=True, parents=True)
    for rung in ("m3", "m4", "golfo"):
        data = subprocess.check_output(
            [sys.executable, "-m", "infra.runpod_launch", "--plan-pod", "--rung", rung]
        )
        (out / f"launch_{rung}.sh").write_bytes(data.replace(b"\r\n", b"\n"))
    (out / "env.example").write_bytes(ENV.encode())
    (out / "sync_network_volume.sh").write_bytes(SYNC.encode())
    for track, rows, shards, name in (
        ("mini", 500000, 1, "minigolfo_500k"),
        ("golfo", 2000000, 4, "golfo_2m"),
    ):
        files = [f"datos/data/train-{i:05d}-of-00004.parquet" for i in range(shards)]
        files += [
            "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json",
            "artifacts/phase0/bpe_product_dfa.safetensors",
            f"artifacts/quijote_x/ppmi_svd_{track}.safetensors",
            f"artifacts/train/{name}_distalign.npz",
        ]
        files += [
            f"artifacts/phase0/blocks_raw_{rows}/block_{i:02d}.safetensors"
            for i in range(20)
        ]
        files += [
            "artifacts/runpod/" + f
            for f in ("launch_m3.sh", "launch_m4.sh", "launch_golfo.sh", "env.example")
        ]
        code = subprocess.check_output(
            [
                "git",
                "ls-files",
                "infra",
                "train",
                "quijote_x",
                "phase0",
                "pyproject.toml",
                "artifacts/quijote_x/flops_audit_report.json",
            ],
            cwd=checkout,
            text=True,
        )
        files += [
            (checkout.relative_to(root) / f).as_posix() for f in code.splitlines()
        ]
        (out / f"volume-{track}.txt").write_bytes(("\n".join(files) + "\n").encode())
        missing = [f for f in files if not (root / f).is_file()]
        (out / f"missing-{track}.json").write_text(json.dumps(missing, indent=2))


if __name__ == "__main__":
    generate(find_lab_root(), Path(__file__).resolve().parents[1])
