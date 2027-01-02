import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from quijote_x import QuijoteXConfig, QuijoteXForCausalLM
from quijote_x.flops_audit import audit_phase
from train.run_ladder import RUNGS, Rung, main, recipe, validate_proxy
from train.train_quijote import training_plan


def test_m0_flops_exclude_chorus_and_memory():
    config = QuijoteXConfig.tiny_smoke(use_chorus=False, use_ultramem=False)
    audit = audit_phase(config, length=17)
    assert "chorus_lookup" not in audit.ops
    assert not any(name.startswith("injector") for name in audit.ops)
    model = QuijoteXForCausalLM(config)
    assert sum(p.numel() for p in model.parameters()) == audit.parameters
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(torch.randint(2, config.vocab_size, (1, 17))).logits.sum().backward()
    pairs = sum(
        (layer.sparse.moe.selected_indices < experts).sum().item()
        for layer, experts in zip(model.layers, config.expert_counts, strict=True)
        if experts
    )
    pair_cost = 6 * 3 * config.l_lat * config.m_exp
    assert (
        audit.fcm_flops + pair_cost * (pairs - audit.real_pairs)
        == counter.get_total_flops()
    )


@pytest.mark.parametrize("rung", RUNGS)
def test_dry_run_needs_no_data_or_gpu(tmp_path, capsys, rung):
    out = tmp_path / "out"
    main(
        [
            "--rung",
            rung,
            "--root",
            str(tmp_path),
            "--out",
            str(out),
            "--max-steps",
            "2",
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["rung"] == rung
    assert plan["max_steps"] == 2
    assert plan["ppmi"] is bool(plan["ppmi_path"])
    assert (plan["initial_params"] < plan["final_params"]) == plan["uploop"]
    if rung == "golfo":
        assert plan["final_params"] == 6_334_523_518
    assert plan["checkpoints"]["ck_100"]["flops"] <= plan["flop_limit"]
    if plan["uploop"]:
        assert plan["growth_row"] * 4 == plan["planned_rows"]
        assert (
            plan["checkpoints"]["ck_010"]["rows"]
            < plan["growth_row"]
            < plan["checkpoints"]["ck_025"]["rows"]
        )
    assert len(plan["shards"]) == (4 if rung.startswith("golfo") else 1)
    assert plan["train_rows"] == (
        2_000_000
        if rung.startswith("golfo")
        else 100_000
        if rung.startswith(("p100k", "p30m"))
        else 27300
        if rung.startswith("p50m_")
        else 500_000
    )
    assert not out.exists()
    spec = recipe(Rung(rung))
    cfg, _ = spec.training(1, 101)
    steps = training_plan(cfg, np.ones(1))
    assert steps[-1].end <= cfg.limit
    assert [s.cut for s in steps if s.cut] == [10, 25, 50, 75, 100]
    if rung.startswith("p100k"):
        assert sum(step.size for step in steps) == 183000


def test_proxy_ablations_have_one_difference():
    full = recipe(Rung.P100K_FULL)
    assert full.total_rows == 183000 and full.train_rows == 100000
    assert full.bpe and full.htss and full.cpl and full.ep2_dropout
    assert not full.distalign and not full.fm and not full.ppmi
    base = recipe(Rung.P100K_BASE)
    assert not any([base.bpe, base.htss, base.cpl, base.ep2_dropout])
    for name in ("bpe", "htss", "cpl", "ep2drop"):
        variant = recipe(Rung("p100k_no_" + name))
        assert {k for k in vars(full) if getattr(full, k) != getattr(variant, k)} == {
            "rung",
            "ep2_dropout" if name == "ep2drop" else name,
        }
    start, final = full.models()
    assert start.mem_slots == 65536 and start.exact_slots == 2**19
    assert start.use_grouped_mm
    assert final is None


def test_mini_and_golfo_models_and_pricing():
    for rung in (Rung.M0, Rung.M1, Rung.M2, Rung.M3, Rung.M4, Rung.GOLFO):
        spec = recipe(rung)
        initial, final = spec.models()
        assert initial.use_grouped_mm
        assert final is None or final.use_grouped_mm
        cfg, count = spec.training(1, 101)
        with torch.device("meta"):
            assert (
                sum(p.numel() for p in QuijoteXForCausalLM(initial).parameters())
                == count
            )
        growth = rung in (Rung.M4, Rung.GOLFO)
        assert cfg.uploop_enabled == growth
        assert cfg.ep2_dropout
        assert (
            initial.num_hidden_layers,
            final.num_hidden_layers if final else None,
        ) == ((16, 24) if rung == Rung.GOLFO else (12, 20) if growth else (18, None))
        assert (
            (rung != Rung.M0)
            == initial.use_chorus
            == initial.use_ultramem
            == spec.ppmi
            == spec.bpe
        )
        assert spec.fm == cfg.htss == cfg.cpl == (rung not in {Rung.M0, Rung.M1})
        assert (
            spec.distalign == cfg.anti_mem == (rung in {Rung.M3, Rung.M4, Rung.GOLFO})
        )
        assert bool(cfg.costs.mtp) == cfg.htss and bool(cfg.costs.cpl) == cfg.cpl


def test_frozen_validation_rows_and_metrics():
    class Reader:
        def __init__(self):
            self.seen = []

        def read(self, start, size, length):
            self.seen.extend(range(start, start + size))
            return torch.full((size, length + 1), 2)

    class Uniform(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(logits=self.weight.expand(*x.shape, 4))

    model = Uniform()
    rows = Reader()
    stats = validate_proxy(
        model, rows, torch.tensor([0, 0, 2, 1]), microbatch=23, length=5
    )
    assert rows.seen == list(range(490000, 492000))
    assert stats["val_bpb"] == pytest.approx(1.0)
    assert stats["val_nll"] == pytest.approx(math.log(4))
    assert stats["val_rows"] == 2000 and model.training


@pytest.mark.parametrize("args", [["--max-steps", "0"], ["--microbatch", "9"]])
def test_bad_flags_rejected_before_data_access(args):
    with pytest.raises(SystemExit) as exc:
        main(["--rung", "m4", "--out", "unused", "--dry-run", *args])
    assert exc.value.code == 2
