import json
import shlex
import subprocess
from pathlib import Path

import pytest

from infra.eval_all import CUTS, main


def _args(root: Path) -> list[str]:
    return [
        "--repo",
        str(root / "repo"),
        "--run",
        str(root / "run d'abril"),
        "--baseline",
        str(root / "base"),
        "--pr149",
        str(root / "verify_pr149.py"),
        "--metadata",
        str(root / "metadata.json"),
        "--name",
        "quijote-x",
        "--week",
        "2026-S53",
        "--output",
        str(root / "results"),
    ]


def test_dry_run_does_not_open_inputs_or_launch_tools(tmp_path, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("launched a subprocess")

    monkeypatch.setattr(subprocess, "run", forbidden)
    main([*_args(tmp_path), "--dry-run", "--codigo-revisado"])
    plan = capsys.readouterr().out
    for script in ("verify_pr149", "diagnostico_bpb", "bootstrap_pareado"):
        assert plan.count(script + ".py") == 5
    assert plan.count("evaluar_ejecucion.py") == 1
    assert "--log-samples" in plan and "trust_remote_code=True" in plan
    assert "--excluir-top 5" in plan and "--replicates 5000" in plan
    last = shlex.split(plan.splitlines()[-1])
    assert Path(last[1]).name == "generar.py" and last[2] == "--comprobar"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("valid", [True, False])
def test_complete_five_cuts_and_fill_verified_count(tmp_path, monkeypatch, valid):
    metadata = {
        "autores": ["quijote"],
        "parametros": {"activos": 101},
        "filas_repetidas": 3,
        "flops": 27_000,
        "como_se_cuentan_los_flops": "FlopCounterMode by stage",
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    out = tmp_path / "results"
    run = tmp_path / "run d'abril"
    for cut in CUTS:
        (run / cut).mkdir(parents=True)
        root = tmp_path / "base" / cut / "model-a"
        root.mkdir(parents=True)
        (root / "results_01.json").touch()
    seen = []

    def fake_run(cmd, *, cwd, check, **kwargs):
        assert check and cwd in (tmp_path / "repo", tmp_path / "repo" / "leaderboard")
        name = Path(cmd[1]).name
        seen.append(name)
        if name == "evaluar_ejecucion.py":
            assert str(run) in cmd
            for cut in CUTS:
                root = out / cut / "model-b"
                root.mkdir(parents=True)
                (root / "results_01.json").touch()
        if name == "verify_pr149.py":
            assert cmd[2] == "--model" and Path(cmd[3]).parent == run
        if name == "bootstrap_pareado.py":
            assert Path(cmd[cmd.index("--run-a") + 1]).name == "model-a"
            assert Path(cmd[cmd.index("--run-b") + 1]).name == "model-b"
        if name == "preparar_envio.py":
            folder = Path(cmd[cmd.index("--salida") + 1])
            folder.mkdir(parents=True)
            (folder / "envio.json").write_text(
                json.dumps({"nombre": "quijote-x", "autores": ["RELLENAR"]})
            )
        if name == "generar.py":
            doc = json.loads((Path(cmd[-1]) / "envio.json").read_text())
            assert doc["parametros"] == {"activos": 101, "totales": 123}
            assert doc["autores"] == ["quijote"]
            if not valid:
                raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="123\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = [*_args(tmp_path), "--pr149-arg=--model", "--pr149-arg={checkpoint}"]
    if valid:
        main(args)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            main(args)
    assert seen.count("verify_pr149.py") == seen.count("bootstrap_pareado.py") == 5
    assert seen[-1] == "generar.py"
    assert (out / "envios" / "2026-S53" / "quijote-x" / "envio.json").is_file() == valid


def test_no_6nd_or_unsafe_submission_paths(tmp_path):
    (tmp_path / "metadata.json").write_text('{"como_se_cuentan_los_flops":"6ND"}')
    with pytest.raises(ValueError, match="6ND"):
        main(_args(tmp_path))
    with pytest.raises(SystemExit):
        main([*_args(tmp_path), "--name", "../escape", "--dry-run"])


def test_phase0_module_and_report_per_cut(tmp_path, capsys):
    args = _args(tmp_path)
    args[args.index("--pr149") + 1] = str(tmp_path / "phase0" / "verify_pr149.py")
    main([*args, "--dry-run", "--codigo-revisado"])
    lines = capsys.readouterr().out.splitlines()
    for cut, line in zip(CUTS, lines[:5], strict=True):
        cmd = shlex.split(line)
        assert cmd[1:3] == ["-m", "phase0.verify_pr149"]
        assert Path(cmd[3]).name == cut
        assert Path(cmd[4]).name == f"pr149_{cut}.json"
