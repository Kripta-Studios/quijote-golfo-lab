"""CPU contract tests for the opt-in v2 architecture and training recipe."""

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
