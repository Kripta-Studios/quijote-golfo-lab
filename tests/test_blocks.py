from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from quijote_x.blocks import (
    CausalDepthwiseConv,
    CleanCLBSublayer,
    HybridAttention,
    ReadoutSkip,
    SplineKAN7SwiGLU,
)


def attention(layer: int) -> HybridAttention:
    config = SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        global_layers=[1],
        rope_theta=10000,
        rms_norm_eps=1e-6,
    )
    return HybridAttention(config, layer)


def test_cayley_rotation_and_split_ports() -> None:
    h = torch.randn(2, 5, 2, 16, dtype=torch.float64)
    y = torch.randn_like(h[:, :, 0])
    for stream in (0, 1):
        block = CleanCLBSublayer(16, stream).double()
        written = block.write(h, y)
        torch.testing.assert_close(written[:, :, stream], h[:, :, stream] + y)
        torch.testing.assert_close(written[:, :, 1 - stream], h[:, :, 1 - stream])
        with torch.no_grad():
            block.beta.zero_()
            block.a.fill_(0.42)
        rotated = block.write(h, y)
        torch.testing.assert_close(rotated.norm(dim=2), h.norm(dim=2))


def test_spline_knots_derivatives_and_linear_extrapolation() -> None:
    ffn = SplineKAN7SwiGLU(2, 2).double()
    u = torch.arange(-4.0, 5.0, dtype=torch.float64).repeat(2, 1).T.requires_grad_()
    torch.testing.assert_close(ffn.spline(u), torch.zeros_like(u))
    with torch.no_grad():
        ffn.knots.normal_()
        ffn.slopes.normal_()
    y = ffn.spline(u)
    gradient = torch.autograd.grad(y.sum(), u)[0]
    torch.testing.assert_close(y[1:-1], ffn.knots)
    torch.testing.assert_close(gradient[1:-1], ffn.slopes)
    torch.testing.assert_close(y[0], ffn.knots[0] - ffn.slopes[0])
    torch.testing.assert_close(y[-1], ffn.knots[-1] + ffn.slopes[-1])
    torch.testing.assert_close(gradient[0], ffn.slopes[0])
    torch.testing.assert_close(gradient[-1], ffn.slopes[-1])
    torch.testing.assert_close(ffn.spline(u + 1e-8), ffn.spline(u - 1e-8))


def test_depthwise_convolution_matches_per_document_conv1d() -> None:
    conv = CausalDepthwiseConv(4, 8)
    x = torch.randn(1, 13, 4)
    docs = torch.tensor([[0] * 5 + [1] * 2 + [2] * 6])
    expected = torch.cat(
        [
            F.conv1d(F.pad(part.transpose(1, 2), (7, 0)), conv.weight, groups=4)
            for part in x.split([5, 2, 6], dim=1)
        ],
        dim=-1,
    ).transpose(1, 2)
    torch.testing.assert_close(conv(x, docs), expected)


@pytest.mark.parametrize("layer", [0, 1])
def test_attention_matches_dense_mask_and_gradients(layer: int) -> None:
    attn = attention(layer)
    docs = torch.arange(137).repeat(2, 1)
    docs[0] //= 29
    docs[1].zero_()
    valid = torch.ones_like(docs, dtype=torch.bool)
    valid[0, :3] = False
    q, k, v = [torch.randn(2, h, 137, 8, requires_grad=True) for h in (4, 2, 2)]
    t = torch.arange(137)
    delta = t[:, None] - t
    mask = (docs[:, :, None] == docs[:, None, :]) & (delta >= 0) & valid[:, None]
    if attn.window:
        mask &= delta < attn.window
    ref = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask[:, None], enable_gqa=True
    )
    actual = attn.attend(q, k, v, docs, valid)
    torch.testing.assert_close(actual, ref)
    upstream = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, (q, k, v), upstream)
    reference = torch.autograd.grad(ref, (q, k, v), upstream)
    for grad, target in zip(gradients, reference):
        torch.testing.assert_close(grad, target, atol=1e-5, rtol=1e-5)


def test_attention_resets_at_eos_and_reuses_first_values() -> None:
    x = torch.randn(2, 36, 32)
    docs = torch.zeros(x.shape[:2], dtype=torch.long)
    docs[:, 14:] = 1
    local, global_ = attention(0), attention(1)

    def run(x: torch.Tensor) -> torch.Tensor:
        y, v0 = local(x, docs)
        z, saved = global_(y, docs, v0)
        torch.testing.assert_close(saved, v0, atol=0, rtol=0)
        return z

    expected = run(x)
    x[:, :14].normal_()
    x[:, 28:].normal_()
    torch.testing.assert_close(run(x)[:, 14:28], expected[:, 14:28], atol=0, rtol=0)


def test_readout_skip_and_backout() -> None:
    readout = ReadoutSkip(16)
    a, b, c, d = torch.randn(4, 3, 5, 16)
    with torch.no_grad():
        readout.eta.copy_(torch.tensor([0.3, 0.4]))
        readout.lambda_back.fill_(0.2)
    expected = readout.norm(
        a + 0.3 * readout.norm_3q(b) + 0.4 * readout.norm_half(c) - 0.2 * d
    )
    torch.testing.assert_close(readout(a, b, c, d), expected)
