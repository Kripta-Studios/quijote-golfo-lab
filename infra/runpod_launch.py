"""Query stock or print a Bash script. No pod provisioning API is used."""

import argparse
import asyncio
import json
import os
import shlex
import sys
import tomllib
from pathlib import Path
from typing import Any

GPUS = {"NVIDIA H200": "H200 SXM", "NVIDIA B200": "B200"}
QUERY = """
query Stock {
  gpuTypes { id securePrice }
  dataCenters { id listed storageSupport gpuAvailability { gpuTypeId stockStatus } }
}
"""


def api_key(env_file: Path | None = None) -> str | None:
    """An explicit file selects an account. Never source it or export its values."""
    if env_file is not None:
        with env_file.open(encoding="utf-8-sig") as f:
            for line in f:
                name, _, value = line.strip().removeprefix("export ").partition("=")
                if name.strip() != "RUNPOD_API_KEY":
                    continue
                fields = shlex.split(value, comments=True)
                if len(fields) == 1 and fields[0].strip():
                    return fields[0].strip()
                break
        raise ValueError("Missing or invalid RUNPOD_API_KEY in --env-file")
    if key := os.environ.get("RUNPOD_API_KEY", "").strip():
        return key
    path = Path.home() / ".runpod/config.toml"
    if not path.exists():
        return None
    with path.open("rb") as f:
        config = tomllib.load(f)
    for section in (config, config.get("default", {})):
        if not isinstance(section, dict):
            raise TypeError("Invalid RunPod configuration")
        for field in ("apikey", "api_key"):
            key = section.get(field, "")
            if not isinstance(key, str):
                raise TypeError("Invalid RunPod configuration")
            if key.strip():
                return key.strip()
    return None


def catalog(data: dict[str, Any]) -> dict[str, Any]:
    high = []
    for dc in data["dataCenters"]:
        if dc["listed"] and dc["storageSupport"]:
            available = {
                g["gpuTypeId"]
                for g in dc["gpuAvailability"] or []
                if g["stockStatus"] == "High"
            }
            if GPUS.keys() <= available:
                high.append(dc["id"])
    rates = {g["id"]: g["securePrice"] for g in data["gpuTypes"]}
    return {
        "high_stock": sorted(high),
        "secure_usd_per_hour": {name: rates[k] for k, name in GPUS.items()},
        "balance_usd": (data.get("myself") or {}).get("clientBalance"),
    }


async def stock(env_file: Path | None = None) -> dict[str, Any]:
    from runpod.api.graphql import run_graphql_query_async

    key = api_key(env_file) if env_file is not None else api_key()
    query = (
        QUERY.replace("query Stock {", "query Stock { myself { clientBalance }")
        if key
        else QUERY
    )
    response = await run_graphql_query_async(
        query, api_key=key, anonymous=not key, timeout=30
    )
    result = catalog(response["data"])
    if key and key in json.dumps(result, ensure_ascii=False):
        raise ValueError("Invalid response from RunPod")
    return result


def plan(track: str = "mini", *, rung: str | None = None) -> str:
    target = shlex.quote(rung or track)
    hours = 6 if target == "golfo" else 3
    if rung:
        train = (
            'train.run_ladder --root "${LAB_ROOT:-/workspace/CervantesLab}" "$@" '
            f'--rung {target} --out "$out"'
        )
    else:
        train = f'train.train_quijote "$@" --track {target} --output "$out"'
    return f"""#!/usr/bin/env bash
set -euo pipefail
out=
HF_REPO=${{HF_REPO:-quijote-x-{target}}}
cleanup() {{
  local status=$?
  trap - EXIT
  trap '' INT TERM
  set +e
  if [[ -d "$out" && -n "${{HF_REPO:-}}" ]]; then
    timeout -k 30s 20m hf upload "$HF_REPO" "$out" . --exclude '*.pt' '*.tmp' || status=1
  fi
  if [[ -n "${{RUNPOD_POD_ID:-}}" ]]; then
    for delay in 1 5 15; do
      timeout -k 5s 45s runpodctl remove pod "$RUNPOD_POD_ID" && exit "$status"
      sleep "$delay"
    done
    echo 'Pod removal failed' >&2
    exit 1
  fi
  exit "$status"
}}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
: "${{RUNPOD_POD_ID:?}}" "${{HF_REPO:?}}" "${{HF_TOKEN:?}}"
run_id=${{RUN_ID:-$RUNPOD_POD_ID}}
[[ "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
out=/workspace/checkpoints/{target}/$run_id
for cmd in runpodctl hf timeout; do command -v "$cmd"; done
mkdir -p "$out"
timeout -k 60s {hours}h python -m {train}
"""


def main(argv: list[str] | None = None) -> None:
    from train.run_ladder import RUNGS

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Run the generated script from the checkout on the pod. Set LAB_ROOT "
            "to the directory containing datos and artifacts. Pass ladder options "
            "such as --max-steps 20 to the script."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-stock", action="store_true")
    mode.add_argument("--plan-pod", action="store_true")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--track", choices=["mini", "golfo"], default="mini")
    target.add_argument("--rung", choices=RUNGS, help="Plan a train.run_ladder run")
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Read RUNPOD_API_KEY from this file for --check-stock only. Overrides environment and TOML.",
    )
    args = parser.parse_args(argv)
    if args.plan_pod:
        print(plan(args.track, rung=args.rung), end="")
        return
    try:
        result = asyncio.run(stock(args.env_file))
    except Exception as exc:  # noqa: BLE001 - SDK errors may include credentials.
        raise SystemExit(f"RunPod query failed ({type(exc).__name__})") from None
    print(json.dumps(result, indent=2))
    if result["balance_usd"] is None:
        raise SystemExit(
            "Public catalog only. RunPod balance unavailable. Configure --env-file, RUNPOD_API_KEY or ~/.runpod/config.toml."
        )


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.stdout.reconfigure(newline="\n")
    main()
