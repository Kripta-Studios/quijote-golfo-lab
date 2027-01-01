"""Regression cases for the finite-loss freeze at M1 step 384."""

import pytest
import torch

from train import train_quijote as trainer
from train.hybrid_optim import FullTwoSidedSOAP, SafeDenseAdEMAMix
from train.telemetry import grad_norm


def test_sustained_finite_jump_recovers_and_nonfinite_never_steps() -> None:
    g = trainer.SpikeGuard()
    for _ in range(50):
        assert g.accept(5.0, True)
    accepted = [g.accept(7.0, True) for _ in range(2)]
    g = trainer.SpikeGuard(**vars(g))
    accepted.append(g.accept(7.0, True))
    assert g.emergency
    accepted.extend(g.accept(7.0, True) for _ in range(9))
    assert accepted[:3] == [False, False, True]
    assert all(accepted[2:])
    assert 5 < g.mean < 7 and g.variance > 0
    for _ in range(5):
        assert not g.accept(float("inf"), True)
        assert not g.accept(7.0, False)
    assert not g.emergency
    assert g.accept(100.0, True) and g.emergency
    assert g.finite_skips == 2


@pytest.mark.parametrize("emergency", [True, False])
def test_clip_every_optimizer_and_restore_rates(emergency: bool) -> None:
    opts = {}
    for name in ("router", "soap", "ademamix", "muon", "rowadam", "aux"):
        p = torch.nn.Parameter(torch.zeros(3, 2))
        if name == "rowadam":
            p.grad = torch.sparse_coo_tensor(
                [[0, 0]], [[1.0, 2.0], [2.0, 2.0]], p.shape, check_invariants=True
            )
        else:
            p.grad = torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
        opts[name] = torch.optim.SGD([p], lr=0.1)
    norms = {name: grad_norm(opt) for name, opt in opts.items()}
    with trainer.clipped_step(opts, norms, emergency):
        for name, opt in opts.items():
            assert float(grad_norm(opt)) == pytest.approx(
                0.25 if emergency else 0.5 if name == "router" else 1.0, abs=1e-5
            )
            assert float(norms[name]) == 5.0
            opt.step()
    for name, opt in opts.items():
        group = opt.param_groups[0]
        assert group["lr"] == 0.1
        if emergency:
            assert float(group["params"][0].detach().norm()) == pytest.approx(
                0.00625, abs=1e-6
            )


def test_singular_soap_and_refresh_updates_are_bounded() -> None:
    p = torch.nn.Parameter(torch.zeros(16, 32))
    opt = FullTwoSidedSOAP([p], freq=2, weight_decay=0)
    for i in range(25):
        before = p.detach().clone()
        p.grad = torch.ones_like(p) * (1 if i % 2 else 1e-7)
        if i == 4:
            opt.state[p]["v"].zero_()
            opt.state[p]["m"].fill_(100.0)
        opt.step()
        assert 1 <= float(opt.soap_cond) < 250000
        assert (p - before).square().mean().sqrt() <= 0.001501


def test_stale_slow_momentum_cannot_run_away() -> None:
    p = torch.nn.Parameter(torch.zeros(4))
    opt = SafeDenseAdEMAMix([("emb.weight", p)], total_steps=500, lr=0.003, alpha=3.0)
    for i in range(350):
        p.grad = torch.ones_like(p) if i < 5 else torch.zeros_like(p)
        before = p.detach().clone()
        opt.step()
        assert (p - before).abs().max() <= 0.012001
