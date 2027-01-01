"""CPU contract tests for the opt-in v2 architecture and training recipe."""

from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from quijote_x.blocks import HybridAttention
from quijote_x.config import QuijoteXConfig as Config
from quijote_x.modeling_quijote_x import QuijoteXForCausalLM as Model


@pytest.mark.parametrize("layer", [0, 3])
def test_virtual_sink_and_partial_rope(layer: int) -> None:
    torch.manual_seed(7)
    cfg = Config.tiny_smoke(
        use_attn_sink=True, partial_rotary_factor=0.5, rope_theta_swa=4000.0
    )
    attn = HybridAttention(cfg, layer)
    assert attn.theta == (4000 if layer == 0 else 10000)
    with torch.no_grad():
        attn.attn_sink.copy_(torch.tensor([-2.0, 0.0, 1.0, 3.0]))
    docs = torch.arange(79).repeat(2, 1) // 33
    q, k, v = [torch.randn(2, h, 79, 8, requires_grad=True) for h in (4, 2, 2)]
    qr, kr = attn._rope(q, k, docs)
    for x, r in ((q, qr), (k, kr)):
        assert torch.equal(x[..., 4:], r[..., 4:])
        assert not torch.equal(x[..., :4], r[..., :4])
    valid = torch.ones_like(docs, dtype=torch.bool)
    valid[0, :3] = False
    result = attn.attend(qr, kr, v, docs, valid)
    t = torch.arange(79)
    delta = t[:, None] - t
    mask = (docs[:, :, None] == docs[:, None, :]) & (delta >= 0) & valid[:, None]
    if layer == 0:
        mask &= delta < 8
    scores = (qr @ kr.repeat_interleave(2, 1).mT) / 8**0.5
    sink = attn.attn_sink.view(1, 4, 1, 1).expand(2, 4, 79, 1)
    probs = torch.cat(
        (scores.masked_fill(~mask[:, None], -torch.inf), sink), -1
    ).softmax(-1)
    expected = probs @ F.pad(v.repeat_interleave(2, 1), (0, 0, 0, 1))
    assert (result - expected).abs().max() < 1e-6
    result.square().sum().backward()
    for x in (q, k, v, attn.attn_sink):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


@torch.no_grad()
def assert_isolated(model: Model, ids: Tensor, reset: int) -> None:
    ref = model(ids).logits
    assert ref.isfinite().all()
    for changed, observed in (
        ((0, slice(17, None)), (0, slice(None, 17))),
        ((1, slice(None)), (0, slice(None))),
        ((0, slice(None, 10)), (0, slice(reset, None))),
    ):
        other = ids.clone()
        other[changed] = 9
        assert torch.equal(model(other).logits[observed], ref[observed])


def test_segmented_closing_eos_and_sink() -> None:
    model = Model(Config.tiny_smoke(segmented_attn=True, use_attn_sink=True)).eval()
    ids = torch.randint(2, 96, (2, 24))
    ids[:, 10] = 1
    assert_isolated(model, ids, 11)
    assert not torch.equal(model(ids).logits[0, 10], model(ids).logits[1, 10])
    assert model.layers[0].attention.attn_sink in set(
        model.get_optimizer_param_groups()["G3b_nodecay"]
    )


def test_mhc_gates_growth_and_adamw() -> None:
    from quijote_x.uploop import uploop_expand
    from train.hybrid_optim import build_optimizers

    torch.manual_seed(12)
    opts = {
        "clb_mode": "mhc_lite",
        "use_attn_sink": True,
        "partial_rotary_factor": 0.5,
        "rope_theta_swa": 4000.0,
    }
    model = Model(Config.tiny_smoke(phase_a=True, **opts)).eval()
    port = model.layers[0].attn_port
    h = torch.randn(2, 7, 2, 32)
    pre, post, p = port.mhc(h)
    assert (pre == 0.5).all() and (post == 1).all()
    torch.testing.assert_close(p, torch.full_like(p, 0.982014))
    with torch.no_grad():
        port.mhc.weight.normal_()
        model.readout.eta.uniform_()
    pre, post, p = port.mhc(h)
    assert (pre >= 0).all() and (post >= 0).all()
    mat = torch.stack((torch.cat((p, 1 - p), -1), torch.cat((1 - p, p), -1)), -2)
    assert (mat.sum(-2) == 1).all() and (mat.sum(-1) == 1).all()
    torch.testing.assert_close(port.write(h, torch.zeros_like(h[:, :, 0])), mat @ h)
    ids = torch.randint(2, 96, (2, 17))
    before = model(ids).logits.detach()
    model, added = uploop_expand(model, Config.tiny_smoke(**opts))
    assert torch.equal(before, model(ids).logits)
    optim = build_optimizers(model, 10)
    adam = optim["G3b_nodecay"]
    assert isinstance(adam, torch.optim.AdamW)
    params = {
        p for g in adam.param_groups for p in g["params"] if g["weight_decay"] == 0
    }
    assert {
        p
        for name, p in model.named_parameters()
        if ".mhc." in name or name.endswith("attn_sink")
    } <= params
    model.train()
    model(ids, labels=ids).loss.backward()
    assert port.mhc.weight.grad.abs().sum() > 0
    assert any(
        p.grad.abs() > 0
        for name, p in model.named_parameters()
        if name in added and name.endswith(".growth")
    )


def test_hash_routes_affinity_and_freeze() -> None:
    from train.train_quijote import _balance

    cfg = Config.tiny_smoke(
        hash_route_layers=1, moe_affinity="sqrt_softplus", moe_top_k=2
    )
    model = Model(cfg)
    moe = model.layers[0].sparse.moe
    assert moe.router is None
    ids = torch.tensor([[2, 3, 7, 3], [8, 2, 7, 7]])
    model(ids)
    assert torch.equal(moe.selected_indices, moe.tid2eid[ids.flatten()])
    assert torch.equal(moe.tid2eid, Model(cfg).layers[0].sparse.moe.tid2eid)
    assert (moe.tid2eid[:, 0] != moe.tid2eid[:, 1]).all()
    assert moe.tid2eid.max() < moe.num_experts
    learned = model.layers[2].sparse.moe
    x = torch.zeros(2, cfg.l_lat)
    x[:, 0] = 1
    with torch.no_grad():
        learned.router.weight[:, 0].zero_()
        learned.router.weight[1, 0] = 4
        learned.bias_bal[3] = 10
    idx, weights = learned.route(x)
    assert idx.tolist() == [[3, 1], [3, 1]]
    raw = F.softplus(torch.tensor([0.0, 4.0])).sqrt()
    torch.testing.assert_close(weights, (raw / raw.sum()).expand_as(weights))
    selected = {learned: [idx]}
    before = learned.bias_bal.clone()
    _balance(torch.ones(2), 0.90, selected, 0.92)
    assert not torch.equal(before, learned.bias_bal)
    before = learned.bias_bal.clone()
    _balance(torch.ones(2), 0.92, selected, 0.92)
    assert torch.equal(before, learned.bias_bal)


def test_engram_gate_and_shortconv() -> None:
    from quijote_x.chorus_engram import FactorEngramInjector

    cfg = Config.tiny_smoke(engram_v2=True)
    injector = FactorEngramInjector(cfg)
    x = torch.randn(2, 9, 32)
    c = torch.randn_like(x)
    docs = torch.arange(9).repeat(2, 1) // 5
    with torch.no_grad():
        injector.key.weight.copy_(torch.eye(32))
        injector.value.weight.copy_(torch.eye(32))
    g = (F.rms_norm(x, (32,), eps=1e-6) * F.rms_norm(c, (32,), eps=1e-6)).sum(
        -1, True
    ) / 32**0.5
    gated = c * (g.sign() * g.abs().clamp_min(1e-6).sqrt()).sigmoid()
    torch.testing.assert_close(injector(x, c, docs), gated)
    assert injector.conv.weight.shape == (32, 1, 4)
    with torch.no_grad():
        injector.conv.weight.normal_()
    ref = injector(x, c, docs)
    assert not torch.equal(ref, gated)
    c[:, :5].normal_()
    c[:, 8:].normal_()
    assert torch.equal(ref[:, 5:8], injector(x, c, docs)[:, 5:8])


@pytest.mark.parametrize("mode", ["inner3", "inner6"])
@torch.no_grad()
def test_inner_mixture_and_pr149(mode: str) -> None:
    torch.manual_seed(101)
    model = Model(Config.tiny_smoke()).eval()
    ids = torch.randint(2, 96, (2, 24))
    ids[:, 10] = 1
    baseline = model(ids).logits
    model.set_inner_routes(mode)
    result = model(ids, return_routes=True)
    routes = result.route_logits
    weights = torch.tensor([5, 1, 1] if mode == "inner3" else [5, 1, 1, 1, 1, 1])
    expected = (routes.softmax(-1) * weights[:, None, None, None]).sum(
        0
    ) / weights.sum()
    torch.testing.assert_close(result.logits.exp(), expected, atol=1e-7, rtol=1e-5)
    assert result.logits.logsumexp(-1).abs().max() < 1e-5
    torch.testing.assert_close(routes[0], baseline, atol=1e-5, rtol=1e-5)
    assert not torch.equal(routes[0], routes[1])
    assert_isolated(model, ids, 10)
    model.set_inner_routes(None)
    assert torch.equal(model(ids).logits, baseline)
    with pytest.raises(ValueError):
        model.set_inner_routes("inner4")


def test_mhc_identity_survives_ten_adamw_steps() -> None:
    from quijote_x.blocks import MHCLite

    port = MHCLite(32, eps=1e-6)
    optim = torch.optim.AdamW(port.parameters(), lr=0.002, weight_decay=0)
    h = torch.ones(2, 8, 2, 32)
    for _ in range(10):
        optim.zero_grad(set_to_none=True)
        # Deliberately push away from identity on every update.
        port(h)[2].mean().backward()
        optim.step()
    assert port(h)[2].min() > 0.90
    assert port.bias.abs().max() < 10


def test_unselected_extreme_logit_has_finite_router_gradient() -> None:
    from quijote_x.tri_sparse import ReverseTaperedLatentMoE

    cfg = Config.tiny_smoke(moe_affinity="sqrt_softplus", moe_top_k=2)
    moe = ReverseTaperedLatentMoE(cfg, 4)
    x = torch.zeros(1, cfg.l_lat)
    x[0, 0] = 1
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[:3, 0] = torch.tensor([2.0, 1.0, -200.0])
    ids, weights = moe.route(x)
    assert ids.tolist() == [[0, 1]]
    weights[0, 0].backward()
    grad = moe.router.weight.grad
    assert grad.isfinite().all() and grad[2].count_nonzero() == 0
    assert grad[0, 0] > 0


@pytest.mark.parametrize("hashed", [4, 5])
@torch.no_grad()
def test_growth_at_hash_boundary(hashed: int) -> None:
    from quijote_x.uploop import uploop_expand

    initial = Config.tiny_smoke(phase_a=True, hash_route_layers=hashed)
    final = Config.tiny_smoke(hash_route_layers=hashed)
    model = Model(initial).eval()
    ids = torch.arange(2, 18).reshape(2, 8)
    before = model(ids).logits
    grown, _ = uploop_expand(model, final)
    assert torch.equal(before, grown(ids).logits)
    target = Model(final)
    assert set(grown.state_dict()) == set(target.state_dict())
    if hashed == 5:
        assert torch.equal(
            grown.layers[4].sparse.moe.tid2eid, target.layers[4].sparse.moe.tid2eid
        )


def test_inner3_only_dispatches_k_choices() -> None:
    from quijote_x.inner_routes import select_routes

    logits = torch.tensor([[3.0, 2.0, 1.0]]).repeat(3, 1)
    ids, weights = select_routes(
        logits, logits.sigmoid(), torch.zeros(3), 2, "inner3", 2
    )
    assert ids.tolist() == [[0, 1], [0, 2], [0, 1]]
    assert (weights > 0).all()
    with pytest.raises(ValueError):
        select_routes(logits, logits.sigmoid(), torch.zeros(3), 3, "inner3", 2)


def test_six_route_choices() -> None:
    from quijote_x.inner_routes import select_routes

    logits = torch.tensor(
        [[5.0, 4.0, 3.0, 2.0, 1.0], [5.0, 4.0, 3.8, 2.0, 1.0]]
    ).repeat(6, 1)
    ids, weights = select_routes(
        logits, logits.sigmoid(), torch.zeros(5), 2, "inner6", 4
    )
    active = [row[w > 0].tolist() for row, w in zip(ids, weights, strict=True)]
    assert (
        active
        == [[0, 1]] * 2
        + [[0, 2]] * 2
        + [[0, 1], [0, 2]]
        + [[0, 1, 2]] * 2
        + [[0, 1, 2, 3]] * 2
        + [[0]] * 2
    )
    torch.testing.assert_close(weights.sum(-1), torch.ones(12))


def test_optimizer_controls_and_zero_counts() -> None:
    from train.hybrid_optim import WSDSCooldownSoupAndEMA, build_optimizers
    from train.telemetry import num_zeros

    model = Model(Config.tiny_smoke(engram_v2=True))
    opts = build_optimizers(
        model,
        20,
        wd_lr_squared=True,
        chorus_lr_mult=3.0,
        engram_wd_zero=True,
        max_emb_row_norm=3.0,
    )
    sched = WSDSCooldownSoupAndEMA()
    sched.prepare(model, opts, 0.95, 2)
    for name in ("soap", "muon"):
        g = opts[name].param_groups[0]
        assert g["weight_decay"] == pytest.approx(g["wd2"] * sched.lr_scale(0.95))
    for group in opts["rowadam"].param_groups:
        if group["chorus"]:
            assert group["weight_decay"] == 0
            assert group["base_lr"] == pytest.approx(0.0045)
        elif "values" in group["param_names"][0]:
            assert group["weight_decay"] == 0.08 and group["base_lr"] == 0.004
    with torch.no_grad():
        model.emb.weight[0].fill_(4.0)
        model.emb.weight[1].fill_(0.1)
    model.emb.weight.grad = torch.zeros_like(model.emb.weight)
    opts["G3a"].step()
    assert model.emb.weight.norm(dim=1).max() <= 3.000001
    assert model.emb.weight[1].norm() < 1
    for p in (model.layers[2].sparse.moe.experts.W_up, model.chorus.exact.weight):
        p.grad = torch.zeros_like(p)
        p.grad[::2] = 1
    assert num_zeros(model) == {"experts": 0.5, "memory": 0.5}


def test_fast_ema_resume() -> None:
    from train.hybrid_optim import WSDSCooldownSoupAndEMA

    m = torch.nn.Linear(1, 1, bias=False)
    m.weight.data.zero_()
    sched = WSDSCooldownSoupAndEMA(fast_ema=True)
    for u in (0.0, 0.5, 0.7999):
        sched.update(m, u)
    assert sched.step == 0
    sched.update(m, 0.8)
    assert sched.step == 1
    resumed = WSDSCooldownSoupAndEMA(fast_ema=True)
    resumed.load_state_dict(sched.state_dict())
    m.weight.data.fill_(1)
    resumed.update(m, 0.85)
    assert resumed.ema["weight"].item() == pytest.approx(10 / 11)


def test_epoch_floor_blanking_and_confidence() -> None:
    from train.losses import AntiMemV2AndJha2026Controller, CanonicalNTPLoss
    from train.train_quijote import _regularize

    model = Model(Config.tiny_smoke())
    x = torch.tensor([[2, 3, 1], [3, 4, 1]])
    baseline = model.emb(x)
    anti = AntiMemV2AndJha2026Controller(
        0.999, torch.tensor([1, 2]), torch.ones_like(x).float()
    )
    with _regularize(
        model, anti, dropout=False, noise=False, mem_floor=0.18, lexical_blanking=1.0
    ):
        mem = model.layers[2].sparse.memory
        for rate in (mem.ultramem_slot_dropout, model.chorus.dropout):
            keep = torch.full((2, 3, 1), 0.17) >= rate
            assert keep[0].all() and not keep[1].any()
        blank = model.emb(x)
        assert torch.equal(blank[0], baseline[0])
        assert blank[1, :2].count_nonzero() == 0
        assert torch.equal(blank[1, 2], baseline[1, 2])
    assert model.chorus.dropout == mem.ultramem_slot_dropout == 0
    logits = torch.randn(2, 3, 6, requires_grad=True)
    result = CanonicalNTPLoss(conf_reweight=True)(logits, x, x, 0.6)
    p = logits.softmax(-1).gather(-1, x.unsqueeze(-1)).squeeze(-1)
    w = 0.35 + (1 - p) ** 0.25
    torch.testing.assert_close(result.weights, w / w.mean(-1, True))
    assert not result.weights.requires_grad


@pytest.mark.parametrize("depth", [12, 18, 20])
def test_full_width_rung_flops(depth: int) -> None:
    from quijote_x.flops_audit import audit_phase
    from train.flops import Profile
    from train.run_ladder import Rung, recipe

    spec = recipe(Rung("p30m_v2_sota" if depth == 18 else "p30m_v2_sota_uploop"))
    config = spec.models()[int(depth == 20)]
    assert config.num_hidden_layers == depth
    assert config.use_attn_sink and config.engram_v2 and config.segmented_attn
    assert config.hash_route_layers == 1 and config.clb_mode == "mhc_lite"
    with torch.device("meta"):
        profile = Profile.from_model(Model(config), 1000)
    result = audit_phase(config, length=1000, seed=101)
    analytical = profile.fixed + profile.pair * result.real_pairs
    print(f"{depth}L {result.real_pairs=} {analytical=} fcm={result.fcm_flops}")
    assert analytical == result.fcm_flops
    assert result.pairs_by_layer[0] == 8000


def test_v2_budget_and_cli() -> None:
    import argparse

    from train.run_ladder import Rung, recipe
    from train.train_quijote import runtime_config, runtime_options

    for suffix in ("", "_m2", "_uploop"):
        spec = recipe(Rung("p30m_v2_sota" + suffix))
        assert not spec.bpe and spec.ppmi
        assert spec.htss == (suffix == "_m2")
        assert spec.uploop == (suffix == "_uploop")
        cfg, _ = spec.training(8, 101)
        assert cfg.limit == 9_840_000_000_000_000 and cfg.batch_size == 48
        assert cfg.wd_lr_squared and cfg.max_emb_row_norm == 3 and cfg.fast_ema
        assert (
            cfg.engram_wd_zero and cfg.chorus_lr_mult == 3 and cfg.bias_freeze_u == 0.92
        )
        parser = argparse.ArgumentParser()
        runtime_options(parser)
        custom = runtime_config(
            cfg,
            parser.parse_args(
                [
                    "--no-fast-ema",
                    "--ep2-mem-dropout",
                    "0.18",
                    "--conf-reweight",
                    "--lexical-blanking",
                ]
            ),
        )
        assert (
            not custom.fast_ema
            and custom.ep2_mem_dropout == 0.18
            and custom.conf_reweight
            and custom.lexical_blanking == 0.1
        )


def test_v2_export_growth_and_inference(tmp_path: Path) -> None:
    from transformers import AutoModelForCausalLM

    from quijote_x.uploop import uploop_expand
    from train.verify_session8 import isolation

    flags = {
        "clb_mode": "mhc_lite",
        "hash_route_layers": 1,
        "moe_affinity": "sqrt_softplus",
        "use_attn_sink": True,
        "partial_rotary_factor": 0.5,
        "rope_theta_swa": 4000.0,
        "segmented_attn": True,
        "engram_v2": True,
    }
    model = Model(Config.tiny_smoke(phase_a=True, **flags))
    model.gradient_checkpointing_enable()
    ids = torch.randint(2, 96, (2, 24))
    ids[:, 9] = 1
    model(ids, labels=ids).loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        before = model(ids).logits
        model, _ = uploop_expand(model, Config.tiny_smoke(**flags))
        assert torch.equal(before, model(ids).logits)
        model.set_inner_routes("inner6")
        model.save_pretrained(tmp_path)
        restored = AutoModelForCausalLM.from_pretrained(
            tmp_path, trust_remote_code=True, local_files_only=True
        )
        torch.testing.assert_close(
            restored.state_dict(), model.state_dict(), rtol=0, atol=0
        )
        # Repacked FP32 bilinear projections can change the last bit across loads.
        torch.testing.assert_close(
            restored(ids).logits, model(ids).logits, rtol=0, atol=2e-6
        )
        checks = isolation(restored, ids)
        assert checks["finite"] and checks["max_log_partition"] < 1e-5
        assert checks["batch_diff"] == checks["future_diff"] == checks["eos_reset"] == 0


def test_paired_sign_and_language_units() -> None:
    from train.eval_val_rows import LANGS, summarize
    from train.verify_session8 import compare

    docs = [
        {
            "lang": key,
            "row": i,
            "bits": 2000,
            "bytes": 1000,
            "bpb": 2.0,
            "domain": "web",
        }
        for i, key in enumerate(LANGS * 3)
    ]
    result = compare(
        summarize([{**d, "bits": 1999, "bpb": 1.999} for d in docs]), summarize(docs)
    )
    assert result["gain_mBPB"] == pytest.approx(1)
    assert all(v == pytest.approx(1) for v in result["language_gain_mBPB"].values())
    assert result["paired_candidate_minus_reference"]["ci95"] == pytest.approx(
        [-0.001, -0.001]
    )
