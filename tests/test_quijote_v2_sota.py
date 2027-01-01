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
