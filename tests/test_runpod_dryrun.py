import os
import subprocess
import sys

import pytest

from infra import runpod_launch as rp
from train.run_ladder import RUNGS

BASH = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "/bin/bash"


@pytest.fixture(autouse=True)
def isolate_sdk(monkeypatch):
    # The SDK looks up credentials at import time.
    monkeypatch.setenv("RUNPOD_API_KEY", "synthetic-only")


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


@pytest.mark.parametrize("rung", RUNGS)
def test_ladder_timeout_upload_and_removal(tmp_path, monkeypatch, capsys, rung):
    monkeypatch.setattr(rp, "api_key", lambda *a: pytest.fail("read credentials"))
    rp.main(["--plan-pod", "--rung", rung, "--env-file", str(tmp_path / "missing")])
    script = capsys.readouterr().out
    assert "synthetic-only" not in script
    stubs = """
export RUNPOD_POD_ID=fake HF_TOKEN=test HF_REPO=test LAB_ROOT=/data RUN_ID=session5
function runpodctl() { return 97; }
function hf() { return 97; }
function timeout() {
    echo "$*" >> trace
    if [[ $4 = python ]]; then return 124; fi
}
"""
    result = subprocess.run(
        [
            BASH,
            "--noprofile",
            "--norc",
            "-c",
            stubs + script.replace("/workspace/checkpoints", "./checkpoints"),
            "plan",
            "--max-steps",
            "2",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 124, result.stderr
    train, upload, remove = (tmp_path / "trace").read_text().splitlines()
    out = f"./checkpoints/{rung}/session5"
    hours = 6 if rung == "golfo" else 3
    assert f"{hours}h python -m train.run_ladder " in train
    assert f"--rung {rung} --out {out}" in train
    assert "--max-steps 2" in train and "--root /data" in train
    assert f"hf upload test {out} " in upload
    assert remove.endswith("runpodctl remove pod fake")


def test_redirected_script_has_unix_line_endings():
    script = subprocess.check_output(
        [sys.executable, "-m", "infra.runpod_launch", "--plan-pod", "--rung", "m4"]
    )
    assert script.startswith(b"#!/usr/bin/env bash\n")
    assert b"\r" not in script


@pytest.mark.parametrize("reply", ["ok", "echo", "error"])
def test_env_file_is_read_only_and_sdk_failures_are_redacted(
    tmp_path, monkeypatch, capsys, reply
):
    from runpod.api import graphql

    marker = "synthetic-only"
    path = tmp_path / ".env"
    contents = f'UNRELATED=xyz\nexport RUNPOD_API_KEY = "{marker}" # test\n'
    path.write_text(contents, encoding="utf-8-sig")
    monkeypatch.setenv("RUNPOD_API_KEY", "ambient")
    seen = []

    async def query(text, *, api_key, anonymous, timeout):
        seen.append((api_key, anonymous))
        if reply == "error":
            raise RuntimeError(f"server echoed {api_key}")
        return {
            "data": {
                "gpuTypes": [{"id": k, "securePrice": 7.5} for k in rp.GPUS],
                "dataCenters": [],
                "myself": {"clientBalance": 10 if reply == "ok" else api_key},
            }
        }

    monkeypatch.setattr(graphql, "run_graphql_query_async", query)
    args = ["--check-stock", "--env-file", str(path)]
    if reply == "ok":
        rp.main(args)
    else:
        with pytest.raises(SystemExit, match="RunPod query failed") as exc:
            rp.main(args)
        assert marker not in str(exc.value)
    assert seen == [(marker, False)]
    assert marker not in str(capsys.readouterr())
    assert os.environ["RUNPOD_API_KEY"] == "ambient"
    assert path.read_text(encoding="utf-8-sig") == contents
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "line", ["OTHER=xyz", "RUNPOD_API_KEY=", 'RUNPOD_API_KEY="xyz']
)
def test_bad_env_file_never_falls_back_to_another_account(tmp_path, monkeypatch, line):
    monkeypatch.setenv("RUNPOD_API_KEY", "ambient")
    path = tmp_path / ".env"
    path.write_text(line)
    with pytest.raises(ValueError) as exc:
        rp.api_key(path)
    assert "xyz" not in str(exc.value)


@pytest.mark.parametrize("content", ['apikey = "test"', '[default]\napi_key = "test"'])
def test_environment_then_toml(tmp_path, monkeypatch, content):
    monkeypatch.setattr(rp.Path, "home", lambda: tmp_path)
    path = tmp_path / ".runpod/config.toml"
    path.parent.mkdir()
    path.write_text(content)
    monkeypatch.setenv("RUNPOD_API_KEY", " ambient ")
    assert rp.api_key() == "ambient"
    monkeypatch.delenv("RUNPOD_API_KEY")
    assert rp.api_key() == "test"
