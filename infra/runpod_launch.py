"""Query stock or print a Bash script. No pod provisioning API is used."""

import argparse
import asyncio
import json
import os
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


def api_key() -> str | None:
    if key := os.environ.get("RUNPOD_API_KEY", "").strip():
        return key
    path = Path.home() / ".runpod/config.toml"
    if not path.exists():
        return None
    with path.open("rb") as f:
        config = tomllib.load(f)
    profile = config.get("default", {})
    return (
        config.get("apikey") or config.get("api_key") or profile.get("api_key", "")
    ).strip() or None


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


async def stock() -> dict[str, Any]:
    from runpod.api.graphql import run_graphql_query_async

    key = api_key()
    query = (
        QUERY.replace("query Stock {", "query Stock { myself { clientBalance }")
        if key
        else QUERY
    )
    response = await run_graphql_query_async(
        query, api_key=key, anonymous=not key, timeout=30
    )
    return catalog(response["data"])


def plan(track: str) -> str:
    hours = 3 if track == "mini" else 6
    return f"""#!/usr/bin/env bash
set -euo pipefail
out=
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
out=/workspace/checkpoints/{track}/$run_id
for cmd in runpodctl hf timeout; do command -v "$cmd"; done
mkdir -p "$out"
timeout -k 60s {hours}h python -m train.train_quijote "$@" --track {track} --output "$out"
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-stock", action="store_true")
    mode.add_argument("--plan-pod", action="store_true")
    parser.add_argument("--track", choices=["mini", "golfo"], default="mini")
    args = parser.parse_args(argv)
    if args.plan_pod:
        print(plan(args.track), end="")
        return
    from aiohttp import ClientError
    from runpod.error import RunPodError

    try:
        result = asyncio.run(stock())
    except (OSError, ValueError, TypeError, KeyError, RunPodError, ClientError) as exc:
        raise SystemExit(f"RunPod query failed ({type(exc).__name__})") from None
    print(json.dumps(result, indent=2))
    if result["balance_usd"] is None:
        raise SystemExit(
            "Public catalog only. RunPod balance unavailable. Configure RUNPOD_API_KEY or ~/.runpod/config.toml."
        )


if __name__ == "__main__":
    main()
