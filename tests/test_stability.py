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
    for name in (
        "router",
        "soap",
        "G3a",
        "G3b_decay",
        "G3b_nodecay",
        "G3c_port_a",
        "muon",
        "rowadam",
        "aux",
    ):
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
                0.25 if emergency else {"router": 0.5, "soap": 5.0}.get(name, 1.0),
                abs=1e-5,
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


def test_clipping_is_independent_across_inserted_and_original_groups() -> None:
    old, new = (torch.nn.Parameter(torch.zeros(1)) for _ in range(2))
    old.grad, new.grad = torch.tensor([0.75]), torch.tensor([1e6])
    opt = torch.optim.AdamW([{"params": [old]}, {"params": [new]}])
    with trainer.clipped_step({"G3b_decay": opt}, {"G3b_decay": grad_norm(opt)}, False):
        assert old.grad.item() == pytest.approx(0.75)
        assert new.grad.item() == pytest.approx(1.0)


def test_port_gain_cannot_starve_dense_adamw_or_leave_slow_drift() -> None:
    from quijote_x import QuijoteXConfig, QuijoteXForCausalLM
    from train.hybrid_optim import build_optimizers

    model = QuijoteXForCausalLM(QuijoteXConfig.tiny_smoke())
    layer = model.layers[0]
    cases = {
        "G3a": (model.emb.weight, 0.003, 0.01),
        "G3b_decay": (layer.ffn.knots, 0.002, 0.01),
        "G3b_nodecay": (layer.attn_port.norm.weight, 0.002, 0.0),
        "G3c_port_a": (layer.attn_port.a, 0.002, 0.0),
    }
    opts = build_optimizers(model, total_steps=626)
    for name, (p, lr, wd) in cases.items():
        opt = opts[name]
        assert isinstance(opt, torch.optim.AdamW)
        group = opt.param_groups[0]
        assert p in set(group["params"])
        assert (
            group["lr"],
            group["wd1"],
            group["wd2"],
            group["betas"],
            group["eps"],
        ) == (lr, wd, wd, (0.9, 0.95), 1e-8)
        p.grad = torch.zeros_like(p)
        p.grad.view(-1)[0] = 1e6 if name == "G3c_port_a" else 0.75
    selected = {k: opts[k] for k in cases}
    with trainer.clipped_step(
        selected, {k: grad_norm(v) for k, v in selected.items()}, False
    ):
        for key, (p, _, _) in cases.items():
            assert p.grad.norm().item() == pytest.approx(
                1 if key == "G3c_port_a" else 0.75
            )
            selected[key].step()
            p.grad.zero_()
    for key, (p, lr, wd) in cases.items():
        opt = selected[key]
        for _ in range(150):
            opt.step()
        before = p.detach().clone()
        opt.step()
        torch.testing.assert_close(p, before * (1 - lr * wd), rtol=0, atol=1e-7)
