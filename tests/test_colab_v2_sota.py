"""CPU qualification of the fixed-depth v2 ladder and Colab entry points."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from phase0.verify_pr149 import verify
from quijote_x import QuijoteXConfig, QuijoteXForCausalLM
from quijote_x.flops_audit import audit_phase
from train.dist_align import Alignment
from train.flops import Profile
from train.planning import Config, Costs
from train.run_ladder import FULL_V2_AUDITS, Rung, main, recipe
from train.train_quijote import Trainer

MINI = Rung.MINI_V2_SOTA
GOLFO = Rung.GOLFO_V2_SOTA
REPEAT = Rung.P50M_V2_SOTA_EP2
CUTS = ["ck_010", "ck_025", "ck_050", "ck_075", "ck_100"]


@pytest.mark.parametrize(
    "rung,unique,rows,steps,cap",
    [
        (MINI, 500_000, 905_064, 19832, 3 * 10**17),
        (GOLFO, 2_000_000, 2_139_168, 34604, 12 * 10**17),
        (REPEAT, 27_300, 50_000, 1046, 164 * 10**14),
    ],
)
def test_plans(tmp_path, capsys, rung, unique, rows, steps, cap):
    microbatch = 8 if rung == REPEAT else 16
    main(
        [
            "--dry-run",
            "--rung",
            rung,
            "--root",
            str(tmp_path),
            "--out",
            str(tmp_path / "unused"),
            "--microbatch",
            str(microbatch),
            "--save-every-seconds",
            "900",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    cfg = plan["training"]
    assert cfg["budget"] == cap
    assert cfg["save_every_seconds"] == 900
    assert cfg["ep2_mem_dropout"] == 0.18 and cfg["ep2_dropout"]
    assert cfg["wd_lr_squared"] and cfg["max_emb_row_norm"] == 3 and cfg["fast_ema"]
    assert (
        cfg["bias_freeze_u"] == 0.92
        and cfg["engram_wd_zero"]
        and cfg["chorus_lr_mult"] == 3
    )
    assert not cfg["anti_mem"] and cfg["microbatch"] == microbatch
    assert plan["train_rows"] == unique and plan["planned_rows"] == rows
    assert plan["epochs"] == rows / unique and plan["planned_steps"] == steps
    assert plan["filas_repetidas"] == rows - unique
    assert plan["planned_flops"] <= plan["flop_limit"] <= cap
    assert list(plan["checkpoints"]) == CUTS
    for name, cut in plan["checkpoints"].items():
        assert cut["flops"] * 100 == plan["planned_flops"] * int(name[-3:])
    assert plan["ppmi"] and not any(
        plan[k] for k in ("bpe", "htss", "cpl", "distalign", "fm", "uploop")
    )
    assert [Path(f).name for f in plan["shards"]] == [
        f"train-{i:05d}-of-00004.parquet" for i in range(4 if rung == GOLFO else 1)
    ]
    preset = "golfo" if rung == GOLFO else "proxy100k" if rung == REPEAT else "mini"
    assert Path(plan["ppmi_path"]).name == f"ppmi_svd_{preset}.safetensors"
    c, final = recipe(rung).models()
    assert c.num_hidden_layers == (24 if rung == GOLFO else 18) and final is None
    assert c.use_attn_sink and c.segmented_attn and c.hash_route_layers == 1
    assert c.use_chorus and c.use_ultramem and c.engram_v2
    assert c.clb_mode == "mhc_lite" and c.moe_affinity == "sqrt_softplus"
    assert c.partial_rotary_factor == 0.5 and c.rope_theta_swa == 4000


@pytest.mark.parametrize("rung", [MINI, GOLFO, REPEAT])
def test_full_width_cpu_parity(rung):
    spec = recipe(rung)
    c, _ = spec.models()
    with torch.device("meta"):
        profile = Profile.from_model(QuijoteXForCausalLM(c), 1000)
    with torch.device("cpu"):
        audit = audit_phase(c, length=1000, seed=101)
    analytical = profile.fixed + profile.pair * audit.real_pairs
    print(
        rung,
        audit.parameters,
        audit.target_six_nd_per_token,
        audit.all_real_fcm_per_token,
        analytical,
        audit.fcm_flops,
    )
    assert analytical == audit.fcm_flops
    assert profile.fixed + profile.pair * profile.max_pairs == round(
        audit.all_real_fcm_per_token * 1000
    )
    cfg, count = spec.training(1, 101)
    assert count == audit.parameters
    assert 0 <= 6 * cfg.active_params - audit.target_six_nd_per_token < 6
    if rung != REPEAT:
        assert FULL_V2_AUDITS[rung] == (
            count,
            audit.target_six_nd_per_token,
            audit.all_real_fcm_per_token,
        )
        assert 0 <= cfg.costs.base - audit.all_real_fcm_per_token * 1000 < 120
    else:
        assert cfg.costs.base == round(audit.target_fcm_per_token * 1000)


def scaled(rung):
    config, _ = recipe(rung).models()
    small = QuijoteXConfig.tiny_smoke()
    for key in (
        "hidden_size",
        "l_lat",
        "num_attention_heads",
        "vocab_size",
        "m_exp",
        "d_dense",
        "d_shared",
        "moe_top_k",
        "mem_slots",
        "mem_top_m",
        "d_val",
        "d_ch",
        "exact_slots",
        "canonical_slots",
        "morph_slots",
        "ple_dim",
        "bilinear_rank",
        "sliding_window",
        "use_grouped_mm",
    ):
        setattr(config, key, getattr(small, key))
    config.expert_counts = [8 if n else 0 for n in config.expert_counts]
    return config


@pytest.mark.parametrize("rung", [MINI, GOLFO])
def test_causality(rung):
    torch.random.default_generator.manual_seed(101)
    model = QuijoteXForCausalLM(scaled(rung)).eval()
    result = verify(model, length=64, measure_memory=False)
    print(rung, result)
    assert result["passed"]
    assert result["future_diff"] == result["batch_diff"] == result["eos_reset"] == 0


def test_timed_save_resume_and_exports(tmp_path, monkeypatch):
    from tests.test_trainer_smoke import TinyTriSparse
    from train import train_quijote

    class Rows:
        def __len__(self):
            return 500

        elapsed = 0
        interrupt = False

        def read(self, start, size, length):
            if self.interrupt and self.elapsed == 900:
                raise InterruptedError
            self.elapsed = 900
            return np.full((size, length + 1), 4, dtype=np.int64)

    config = Config(
        400_000_000,
        Costs(900000, 0, 0, 300000),
        10000,
        length=8,
        microbatch=32,
        htss=False,
        cpl=False,
        anti_mem=False,
        rung=MINI.value,
    )
    assert config.save_every_seconds == 1800
    with pytest.raises(ValueError):
        replace(config, save_every_seconds=0)

    def trainer(cfg):
        return Trainer(
            TinyTriSparse(96, 8),
            Rows(),
            Alignment.neutral(500),
            torch.ones(96),
            torch.ones(96),
            cfg,
            tmp_path,
        )

    first = trainer(replace(config, save_every_seconds=900))
    # Interrupt the next step so that only the time trigger can persist step one.
    first.stream.interrupt = True
    assert first.steps[0].cut is None
    with monkeypatch.context() as patch:
        patch.setattr(train_quijote, "perf_counter", lambda: first.stream.elapsed)
        with pytest.raises(InterruptedError):
            first.run()
    with pytest.raises(ValueError, match="Incompatible"):
        trainer(replace(config, seed=202)).resume()
    resumed = trainer(replace(config, microbatch=16, grad_ckpt=False, cpu_offload=True))
    resumed.resume()
    assert resumed.index == 1
    summary = resumed.run()
    assert sorted(p.name for p in tmp_path.glob("ck_*")) == CUTS
    assert (tmp_path / "pre_soup/model.safetensors").exists()
    (tmp_path / "resumen.json").unlink()
    final = trainer(config)
    final.resume()
    assert final.run() == summary


@pytest.mark.parametrize(
    "gb,mb,offload,ckpt",
    [
        (96, 16, False, False),
        (80, 16, False, False),
        (79.9, 8, False, False),
        (40, 8, False, False),
        (38, 8, False, False),
        (24, 4, True, True),
        (22, 4, True, True),
    ],
)
def test_tiers_and_resume(tmp_path, gb, mb, offload, ckpt):
    from infra.colab_launch import Hardware, profile, train_command

    hw = profile(gb)
    assert hw == Hardware(mb, offload, ckpt)
    out = tmp_path / "Drive runs"
    out.mkdir()
    cmd = train_command(GOLFO, tmp_path, out, hw, 1200)
    assert "--resume" not in cmd
    assert cmd[cmd.index("--microbatch") + 1] == str(mb)
    assert cmd[cmd.index("--save-every-seconds") + 1] == "1200"
    assert cmd[cmd.index("--out") + 1] == str(out)
    assert ("--cpu-offload" in cmd) == offload
    assert ("--no-cpu-offload" in cmd) != offload
    assert ("--no-grad-ckpt" in cmd) != ckpt
    (out / "resume.tmp").touch()
    assert "--resume" not in train_command(GOLFO, tmp_path, out, hw)
    (out / "resume.pt").touch()
    assert "--resume" in train_command(GOLFO, tmp_path, out, hw)


def test_estimates_and_cpu_dry_run(tmp_path, capsys):
    from infra import colab_launch as colab

    with pytest.raises(ValueError):
        colab.profile(21.99)
    with pytest.raises(ValueError):
        colab.estimate(1000, 0, 2)
    assert colab.estimate(36_000_000, 10000, 7.5)["compute_units"] == 7.5
    assert colab.estimate(36_000_000, 10000, None)["hours"] == 1
    colab.main(
        [
            "--dry-run",
            "--rung",
            MINI,
            "--vram-gb",
            "96",
            "--drive",
            str(tmp_path),
            "--tokens-per-second",
            "10000",
            "--cu-per-hour",
            "5",
        ]
    )
    message = capsys.readouterr().out
    assert "905064000" in message and "--microbatch 16" in message
    assert "--no-grad-ckpt" in message and "--no-cpu-offload" in message
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rung,preset", [(MINI, "mini"), (GOLFO, "golfo")])
def test_ppmi_cache_and_resume(tmp_path, monkeypatch, rung, preset):
    from infra import colab_launch as colab

    root, drive = tmp_path / "local", tmp_path / "Drive"
    inputs = colab.Inputs.resolve(recipe(rung), root)
    for path in (*inputs.shards, inputs.tokenizer):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def build(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1" and kwargs["check"]
        assert cmd[2:6] == [
            "quijote_x.ppmi_svd_init",
            str(inputs.shards[0]),
            str(inputs.tokenizer),
            "--preset",
        ]
        assert cmd[6] == preset
        Path(cmd[-1]).write_bytes(b"fitted")

    monkeypatch.setattr(colab.subprocess, "run", build)
    colab.prepare(rung, root, drive, True)
    assert not inputs.ppmi_path.exists()
    colab.prepare(rung, root, drive, False)
    assert inputs.ppmi_path.read_bytes() == b"fitted"
    inputs.ppmi_path.unlink()
    monkeypatch.setattr(
        colab.subprocess, "run", lambda *a, **kw: pytest.fail("PPMI rebuilt")
    )
    colab.prepare(rung, root, drive, False)
    assert inputs.ppmi_path.read_bytes() == b"fitted"


def test_evaluation_commands_and_inner6_copy(tmp_path):
    from infra.colab_launch import eval_command, inner6, verify_command

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "config.json").write_text('{"inner_routes":null}')
    (raw / "model.safetensors").write_bytes(b"weights")
    copy = tmp_path / "inner6"
    inner6(raw, copy)
    assert json.loads((raw / "config.json").read_text())["inner_routes"] is None
    assert json.loads((copy / "config.json").read_text())["inner_routes"] == "inner6"
    assert (copy / "model.safetensors").read_bytes() == b"weights"
    cmd = eval_command(tmp_path, raw, tmp_path / "eval", final_only=False)
    assert cmd[1].endswith("evaluar_ejecucion.py") and "--cortes" not in cmd
    assert "--log-samples" in cmd and "trust_remote_code=True,dtype=auto" in cmd
    assert eval_command(tmp_path, copy, tmp_path / "eval", final_only=True)[-2:] == [
        "--cortes",
        "ck_100",
    ]
    verify_cmd = verify_command(tmp_path, raw, tmp_path / "report.json")
    assert verify_cmd[1] == "-I" and Path(verify_cmd[2]).is_file()
    assert verify_cmd[3:5] == [str(raw), str(tmp_path / "leaderboard")]


@pytest.mark.parametrize("name,rung", [("minigolfo", MINI), ("golfo", GOLFO)])
def test_notebooks(name, rung):
    base = Path(__file__).resolve().parents[1]
    path = base / "notebooks" / f"colab_{name}_v2_sota.ipynb"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["nbformat"] == 4 and doc["metadata"]["accelerator"] == "GPU"
    cells = doc["cells"]
    assert cells[0]["cell_type"] == "markdown"
    assert len({c["id"] for c in cells}) == len(cells)
    code = []
    for c in cells:
        assert c["source"] and isinstance(c["metadata"], dict)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            source = "".join(c["source"])
            compile(source, str(path), "exec")
            code.append(source)
    assert len(code) == 4 and rung.value in code[0] and 'HF_REPO = ""' in code[0]
    assert "drive.mount" in code[1]
    assert "infra.colab_launch" in code[2] and "--phase0-v3" in code[2]
    assert "--save-every-seconds" in code[2]
    assert "if HF_REPO:" in code[3] and "allow_patterns" in code[3]


def test_drive_recovery(tmp_path):
    from infra.colab_launch import preserve_first_attempt

    log = tmp_path / "metrics.jsonl"
    log.write_text("partial")
    (tmp_path / "resume.tmp").touch()
    preserve_first_attempt(tmp_path)
    preserve_first_attempt(tmp_path)
    assert not log.exists()
    assert [p.read_text() for p in tmp_path.glob("interrupted-*/metrics.jsonl")] == [
        "partial"
    ]
    (tmp_path / "ck_010").mkdir()
    with pytest.raises(FileNotFoundError):
        preserve_first_attempt(tmp_path)
    (tmp_path / "resume.pt").touch()
    log.write_text("recoverable")
    preserve_first_attempt(tmp_path)
    assert log.read_text() == "recoverable"


def test_verification_stages_only_publishable_files(tmp_path, monkeypatch):
    from infra import colab_launch as colab

    checkpoint = tmp_path / "ck_100"
    checkpoint.mkdir()
    report = tmp_path / "verification.json"
    files = {
        "config.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "model.py",
    }
    for name in files | {"resume.pt", "tokenizer.json", "training.json"}:
        (checkpoint / name).touch()

    def reject(cmd, *, cwd, env, check):
        staged = Path(cmd[3])
        assert staged != checkpoint and staged.parent == Path(cwd)
        assert {file.name for file in staged.iterdir()} == files
        assert env["HF_HUB_OFFLINE"] == "1" and check
        assert "--prepare" in cmd
        report.write_text('{"passed":false}')

    monkeypatch.setattr(colab.subprocess, "run", reject)
    with pytest.raises(RuntimeError, match="PR 149"):
        colab.verify_export(tmp_path, checkpoint, report)
    assert (checkpoint / "resume.pt").exists()
