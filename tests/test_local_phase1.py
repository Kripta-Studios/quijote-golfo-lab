import numpy as np
import pytest
import torch

from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.eval_val_rows import LANGS, paired, summarize
from train.hybrid_optim import WSDSCooldownSoupAndEMA
from train.local_smoke import gate
from train.planning import training_plan
from train.run_baseline_proxy import BUDGET, PARAMETERS, PRICE, ROWS, baseline
from train.run_ladder import Rung, recipe
from train.telemetry import step_optimizer


def test_baseline() -> None:
    with torch.device("meta"):
        model = baseline()
    assert model.embed_out.weight is model.gpt_neox.embed_in.weight
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS == 97638912
    assert ROWS * PRICE <= BUDGET < (ROWS + 1) * PRICE
    assert model.config.rotary_pct == 1 and not model.config.use_parallel_residual


def test_local_recipes() -> None:
    for i in range(5):
        spec = recipe(Rung(f"p30m_m{i}"))
        assert spec.ppmi == (i > 0)
        assert not spec.bpe
        assert spec.htss == spec.cpl == (i >= 2)
        assert spec.distalign == spec.fm == (i == 3)
        cfg, _ = spec.training(4, 101)
        steps = training_plan(cfg, np.ones(1))
        assert 0.999 * BUDGET < steps[-1].end <= BUDGET
        assert steps[0].size == 48
        if i == 4:
            assert spec.models()[0].num_hidden_layers == 12
            assert spec.models()[1].num_hidden_layers == 20
            assert recipe(spec.rung, parent="m3").fm
    for parent in ("m0", "m1", "m2", "m3"):
        spec = recipe(Rung.P50M_WIN_EP2, parent=parent, growth=parent == "m3")
        cfg, _ = spec.training(4, 101)
        assert not spec.bpe
        assert cfg.anti_mem and cfg.ep2_dropout and spec.train_rows == 27300
        assert sum(s.size for s in training_plan(cfg, np.ones(1))) == 50000


def test_full_m1_ports_and_all_ple_embeddings_are_isolated() -> None:
    from quijote_x import QuijoteXForCausalLM
    from train.hybrid_optim import build_optimizers

    with torch.device("meta"):
        model = QuijoteXForCausalLM(recipe(Rung.P30M_M1).models()[0])
        opts = build_optimizers(model, total_steps=626)
    ports = opts["G3c_port_a"].param_groups[0]
    assert len(ports["params"]) == 36
    assert all(name.endswith("_port.a") for name in ports["param_names"])
    assert set(opts["G3a"].param_groups[0]["param_names"]) == {
        "emb.weight",
        *(f"layers.{i}.ple.weight" for i in range(1, 18)),
    }


def test_paired() -> None:
    docs = [
        {
            "row": i,
            "bytes": i + 1,
            "lang": LANGS[i % 4],
            "domain": "wiki",
            "bits": 2 * (i + 1),
            "bpb": 2.0,
        }
        for i in range(80)
    ]
    new = [dict(d, bits=d["bytes"], bpb=1.0) for d in docs]
    result = paired(new, docs)
    assert result["delta"] == result["exclude_top_5"] == -1
    assert result["p_gt_zero"] == 0 and result["ci95"] == pytest.approx(
        [-1, -1], abs=1e-14
    )
    assert summarize(new)["weighted"] == 1.0
    with pytest.raises(ValueError):
        paired(new[::-1], docs)


def test_relative_update() -> None:
    parameters = [torch.nn.Parameter(torch.tensor([v, 2 * v])) for v in (1.0, 3.0, 5.0)]
    for p in parameters:
        p.grad = 2 * p.detach()
    value = step_optimizer(torch.optim.SGD(parameters, lr=0.125), None, True)
    assert value == pytest.approx(0.25)


def test_gate_is_strict() -> None:
    data = {
        "tokens_per_s": 3800,
        "peak_reserved": 10499999999,
        "skips": 0,
        "nonfinite": 0,
        "growth_diff": 0.0,
        "rel_step_bytes": 99999999,
        "cpu_offload": True,
    }
    assert gate(data)
    for k, v in {
        "tokens_per_s": 3799,
        "peak_reserved": 10500000000,
        "skips": 1,
        "nonfinite": 1,
        "growth_diff": 0.0001,
        "rel_step_bytes": 100000000,
        "cpu_offload": False,
    }.items():
        assert not gate(dict(data, **{k: v}))


def compare_soup(device: str) -> None:
    model = torch.nn.Linear(32, 64, device=device)
    cpu = WSDSCooldownSoupAndEMA(cpu_offload=True)
    native = WSDSCooldownSoupAndEMA(cpu_offload=False)
    for u in (0.8, 0.85, 0.9, 0.95, 1.0):
        torch.nn.init.normal_(model.weight)
        for schedule in (cpu, native):
            schedule.update(model, u)
        for a, b in ((cpu.ema, native.ema), (cpu.snapshots, native.snapshots)):
            for name in a:
                assert a[name].device.type == "cpu" and torch.equal(
                    a[name], b[name].cpu()
                )
    import copy

    other = copy.deepcopy(model)
    cpu.apply_soup(model)
    native.apply_soup(other)
    assert torch.equal(model.weight, other.weight)


def test_offload() -> None:
    compare_soup("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_offload_and_telemetry() -> None:
    with gpu_lock(find_lab_root() / "artifacts/gpu.lock"):
        torch.cuda.set_per_process_memory_fraction(0.84)
        compare_soup("cuda")
        from train.hybrid_optim import NorMuonPolarExpress3D

        p = torch.nn.Parameter(torch.randn(4, 16, 32, device="cuda"))
        q = torch.nn.Parameter(p.detach().clone())
        offload = NorMuonPolarExpress3D([p], cpu_momentum=True)
        resident = NorMuonPolarExpress3D([q])
        for _ in range(3):
            p.grad = q.grad = torch.randn_like(p)
            offload.step()
            resident.step()
            assert offload.state[p]["m"].device.type == "cpu"
            assert torch.equal(p, q)
        p = torch.nn.Parameter(torch.ones(26_000_000, device="cuda"))
        opt = torch.optim.SGD([p], lr=0.001)
        p.grad = torch.ones_like(p)
        for _ in range(99):
            step_optimizer(opt, None, False)
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        assert step_optimizer(opt, None, True) > 0
        assert torch.cuda.max_memory_allocated() - base < 100_000_000


def test_selection_uses_passed_pillars() -> None:
    from train.local_campaign import decisions

    scores = [
        {"weighted": x, "domains": {"wiki": x, "gazette": x}, "languages": {"eu": x}}
        for x in (2.0, 1.95, 1.94, 1.93, 1.91, 1.90)
    ]
    row = {
        "router_norm_H": 0.8,
        "dead_experts_cnt": 0,
        "grad_cos_aux_ntp": 0.0,
        "snis_ess_eu": 0.5,
        "skips": 0,
        "growth_diff": 0.0,
    }
    metrics = [[row.copy()] for _ in scores]
    result = decisions(scores, metrics, 0.02)
    assert result["parent"] == "m3" and result["winner"] == "m4"
    assert decisions(scores, metrics, 0.04)["winner"] == "m3"
    metrics[3][0]["grad_cos_aux_ntp"] = -0.06
    failed = decisions(scores, metrics, 0.02)
    assert failed["winner"] == "m1" and failed["drop_cpl"]
    assert not result["drop_cpl"]
    assert decisions(scores[:3], metrics[:3], None)["check_m0"] is False
    close = [*scores[:2], dict(scores[2], weighted=1.948)]
    assert decisions(close, metrics[:3], None)["check_m0"]
    metrics[1][0]["dead_experts_cnt"] = 1
    assert decisions(scores, metrics, 0.02)["winner"] is None


def test_official_verifier_keeps_checkpoint_read_only(tmp_path, monkeypatch) -> None:
    import json
    import sys
    from types import SimpleNamespace

    from train.local_campaign import ARMS, official

    base = tmp_path / "artifacts/train"
    final = base / ARMS[-1]
    checkpoint = final / "ck_100"
    for cut in ("ck_050", "ck_075", "ck_100", "pre_soup"):
        (final / cut).mkdir(parents=True)
        (final / cut / "val_rows.json").write_text("{}")
    (base / "session7.json").write_text('{"winner":"m1"}')
    (checkpoint / "tokenizer.json").write_text("{}")
    config = checkpoint / "tokenizer_config.json"
    config.write_text('{ "bos_token": "<bos>" }')
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    project = tmp_path / "parametro-golfo"
    project.mkdir()
    calls = []

    def prepare(path, codigo_revisado):
        assert codigo_revisado and path != checkpoint
        assert (path / "model.safetensors").read_bytes() == b"fixture"
        (path / "tokenizer_config.json").write_text('{"bos_token":"<bos>"}')
        return True

    def score(path, output, con_codigo, lote):
        assert (project / path).resolve() == checkpoint
        assert output.is_dir() and con_codigo and lote == "1"
        assert (base.parent / "gpu.lock").is_file()
        calls.append(path)
        return {"es": 1.1}

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(
        sys.modules,
        "verificar",
        SimpleNamespace(
            preparar_modelo=prepare,
            contar_parametros=lambda path: 100,
            evaluar=score,
            PROYECTO=project,
        ),
    )
    official(tmp_path)
    official(tmp_path)
    assert len(calls) == 1
    assert config.read_text() == '{ "bos_token": "<bos>" }'
    assert json.loads((final / "official.json").read_text())["elements"] == 100


@pytest.mark.parametrize(
    "final, expected_epoch, expected_soup",
    [(1.4, True, False), (1.3, True, True), (1.6, False, False)],
)
def test_repeat_gate_and_offline_plan(
    final: float, expected_epoch: bool, expected_soup: bool
) -> None:
    from train.local_campaign import repeat_checks, winner_script

    checks = repeat_checks({"ck_075": 1.5, "pre_soup": 1.4, "ck_100": final})
    assert checks == {"epoch_improved": expected_epoch, "soup_improved": expected_soup}
    result = {"winner": "m1", "parent": "m2", "drop_cpl": True, "evidence": checks}
    script = winner_script(result)
    assert "--rung m1" in script and "--winning-parent m1" in script
    assert ("--no-final-soup" in script) == (not expected_soup)
    assert "--no-cpl" not in script
