import json
from pathlib import Path

import numpy as np
import pytest
import torch

from quijote_x.config import QuijoteXConfig
from quijote_x.modeling_quijote_x import QuijoteXForCausalLM
from train.dist_align import Alignment
from train.train_quijote import Config, Costs, Trainer, config_from_audit, training_plan


@pytest.mark.parametrize(
    "track,cap", [("mini", 2989 * 10**14), ("golfo", 1194 * 10**15)]
)
def test_production_ledger(track, cap):
    report = json.loads(Path("artifacts/quijote_x/flops_audit_report.json").read_text())
    cfg = config_from_audit(report, track, 1, 101, uploop_enabled=True)
    steps = training_plan(cfg, np.ones(500000))
    total = steps[-1].end
    assert total <= cap and total > 0.99 * cap
    rows = sum(s.size for s in steps)
    cuts = {s.cut: s for s in steps if s.cut}
    assert list(cuts) == [10, 25, 50, 75, 100]
    assert all(s.end * 100 == p * total for p, s in cuts.items())
    assert cuts[10].start + cuts[10].size < rows // 4 < cuts[25].start
    assert sum(s.kd for s in steps) * cfg.costs.teacher <= total // 200
    assert rows % 4 == 0
    used = row = 0
    for s in steps:
        assert s.start == row
        cost = cfg.phase_a_costs if row < rows // 4 else cfg.costs
        row += s.size
        assert not s.start < rows // 4 < row
        assert (
            s.end - used
            >= s.size * (cost.base + (s.u < 0.7) * cost.mtp + (s.u < 0.75) * cost.cpl)
            + s.kd * cost.teacher
        )
        used = s.end


class Stream:
    def __init__(self):
        self.data = np.random.default_rng(42).integers(2, 96, (11, 9))

    def __len__(self):
        return len(self.data)

    def read(self, start, size, length):
        return self.data[np.arange(start, start + size) % len(self), : length + 1]


def create(output, rows=20):
    torch.manual_seed(101)
    torch.set_num_threads(2)
    stream = Stream()
    cfg = Config(
        100_000_000 * rows,
        Costs(40_000_000, 1_000_000, 500_000, 10_000_000),
        200000,
        length=8,
        microbatch=1,
        log_every=7,
        total_rows=rows,
        batch_size=1,
        uploop_enabled=True,
        phase_a_costs=Costs(28_000_000, 1_000_000, 500_000, 8_000_000),
    )
    return Trainer(
        QuijoteXForCausalLM(QuijoteXConfig.tiny_smoke(phase_a=True)),
        stream,
        Alignment.neutral(len(stream)),
        torch.ones(96),
        torch.ones(96),
        cfg,
        output,
        config_final=QuijoteXConfig.tiny_smoke(),
    )


def test_growth_and_resume_both_phases(tmp_path):
    trainer = create(tmp_path / "full")
    trainer.run(4)
    assert len(trainer.net.model.layers) == 12
    original = {
        p: state for opt in trainer.opts.values() for p, state in opt.state.items()
    }
    assert original
    trainer.run(5)
    assert len(trainer.net.model.layers) == 20
    assert trainer.growth_diff == 0
    assert trainer.index == 5
    current = {
        p: state for opt in trainer.opts.values() for p, state in opt.state.items()
    }
    assert current.keys() == original.keys()
    assert all(current[p] is state for p, state in original.items())
    assert {
        g.get("inserted", False)
        for opt in trainer.opts.values()
        for g in opt.param_groups
    } == {True, False}
    summary = trainer.run()
    assert summary["skips"] == 0
    assert summary["filas_repetidas"] == 9
    assert summary["phase_a_flops"] + summary["phase_b_flops"] == summary["flops"]
    for pct in (10, 25, 50, 75, 100):
        config = json.loads(
            (trainer.output / f"ck_{pct:03d}" / "config.json").read_text()
        )
        assert len(config["expert_counts"]) == (12 if pct == 10 else 20)
    split = tmp_path / "split"
    create(split).run(4)
    before = create(split)
    before.resume()
    assert len(before.net.model.layers) == 12
    before.run(7)
    after = create(split)
    after.resume()
    assert len(after.net.model.layers) == 20
    assert after.run() == summary
    assert after.history == trainer.history
    assert after.log.read_bytes() == trainer.log.read_bytes()
    for name, p in trainer.net.state_dict().items():
        assert torch.equal(p, after.net.state_dict()[name]), name


def test_only_new_groups_warm_up_for_two_percent_of_tokens(tmp_path):
    trainer = create(tmp_path, rows=200)
    old = set(trainer.net.parameters())
    trainer._grow(verify=True)
    for row, scale in [(50, 0.25), (53, 1.0), (54, 1.0)]:
        trainer._batch(trainer.steps[row], False)
        for opt in trainer.opts.values():
            for group in opt.param_groups:
                for p in group["params"]:
                    assert group["lr"] == pytest.approx(
                        group["base_lr"] * (1 if p in old else scale)
                    )


@pytest.mark.parametrize("rows", [0, 19, 21, 300])
def test_bad_row_budget_rejected(rows):
    cfg = Config(
        20000,
        Costs(100, 0, 0, 30),
        1,
        phase_a_costs=Costs(60, 0, 0, 20),
        total_rows=rows,
        uploop_enabled=True,
    )
    with pytest.raises(ValueError):
        training_plan(cfg, np.ones(1))
