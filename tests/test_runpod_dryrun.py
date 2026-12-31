import os
import subprocess

import pytest

from infra import runpod_launch as rp

BASH = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "/bin/bash"


def test_catalog_intersection():
    high = [
        {"gpuTypeId": k, "stockStatus": "High"} for k in ("NVIDIA H200", "NVIDIA B200")
    ]
    center = {
        "id": "one",
        "listed": True,
        "storageSupport": True,
        "gpuAvailability": high,
    }
    data = {
        "dataCenters": [
            center,
            dict(center, id="two", storageSupport=False),
            dict(center, id="three", gpuAvailability=high[:1]),
            dict(center, id="four", listed=False),
        ],
        "gpuTypes": [{"id": k["gpuTypeId"], "securePrice": 5} for k in high],
        "myself": {"clientBalance": 0},
    }
    assert rp.catalog(data)["high_stock"] == ["one"]
    assert rp.catalog(data)["balance_usd"] == 0


@pytest.mark.parametrize("track,hours", [("mini", 3), ("golfo", 6)])
def test_plan_is_offline(monkeypatch, track, hours, capsys):
    monkeypatch.setattr(rp, "api_key", lambda: pytest.fail("read credentials"))
    rp.main(["--plan-pod", "--track", track])
    plan = capsys.readouterr().out
    assert f"{hours}h python -m train.train_quijote" in plan
    assert "trap cleanup EXIT" in plan
    assert "hf upload" in plan and 'runpodctl remove pod "$RUNPOD_POD_ID"' in plan


def test_redacted_api_error(monkeypatch, capsys):
    def fail():
        raise ValueError("private")

    monkeypatch.setattr(rp, "api_key", fail)
    with pytest.raises(SystemExit) as exc:
        rp.main(["--check-stock"])
    assert "private" not in str(exc.value) + str(capsys.readouterr())


@pytest.mark.parametrize("authorized", [False, True])
def test_query_is_read_only(authorized, monkeypatch):
    import asyncio

    from runpod.api import graphql

    marker = "test-credential" if authorized else None
    monkeypatch.setattr(rp, "api_key", lambda: marker)

    async def query(text, *, api_key, anonymous, timeout):
        assert api_key == marker and anonymous is not authorized
        assert text.lstrip().startswith("query ") and "mutation" not in text
        assert ("clientBalance" in text) == authorized
        return {
            "data": {
                "gpuTypes": [{"id": k, "securePrice": 7.5} for k in rp.GPUS],
                "dataCenters": [],
                "myself": {"clientBalance": 10} if authorized else None,
            }
        }

    monkeypatch.setattr(graphql, "run_graphql_query_async", query)
    data = asyncio.run(rp.stock())
    assert data["balance_usd"] == (10 if authorized else None)


def test_missing_pod_id_preserves_original_error(tmp_path):
    script = "unset RUNPOD_POD_ID\n" + rp.plan("mini")
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-c", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert result.stderr.count("RUNPOD_POD_ID") == 1
    assert "Pod removal failed" not in result.stderr


@pytest.mark.parametrize(
    ("training", "upload", "expected"), [(0, 0, 0), (124, 0, 124), (0, 1, 1)]
)
def test_exit_trap_terminates_even_if_upload_fails(
    tmp_path, training, upload, expected
):
    # All external effects go through a shell function, including timeout.
    stubs = f"""
export RUNPOD_POD_ID=fake HF_TOKEN=test HF_REPO=test
function runpodctl() {{ return 97; }}
function hf() {{ return 97; }}
function timeout() {{
    shift 3
    echo "$*" >> trace
    case "$1" in
      python) return {training} ;;
      hf) return {upload} ;;
      runpodctl) return 0 ;;
      *) return 98 ;;
    esac
}}
"""
    script = rp.plan("mini").replace("/workspace/checkpoints", "./checkpoints")
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-c", stubs + script],
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == expected
    lines = (tmp_path / "trace").read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("python -m train.train_quijote ")
    assert lines[1].startswith("hf upload ")
    assert lines[2] == "runpodctl remove pod fake"
