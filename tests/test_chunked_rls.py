import os

import pytest
import torch
from torch import Tensor

from phase0.chunked_rls import ChunkedRLS


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _primal(
    ids: Tensor,
    h: Tensor,
    logits: Tensor,
    whitening: Tensor,
    *,
    eta_w: float,
    eta_b: float,
    gamma_w: float,
    beta_m: float,
    rho_rls: float,
    lambda_rls: float,
    warmup: int,
) -> Tensor:
    """Direct token-by-token reference with explicit V x d weights."""
    out = logits.clone()
    p0 = whitening.T @ whitening / lambda_rls
    for row in range(len(ids)):
        weight = torch.zeros(logits.size(-1), h.size(-1))
        momentum = torch.zeros_like(weight)
        bias = torch.zeros(logits.size(-1))
        for t, x in enumerate(h[row]):
            if t == 0 or ids[row, t] == 1:
                weight.zero_()
                momentum.zero_()
                bias.zero_()
                p = p0
                start = t
            delta = weight @ x + bias
            out[row, t] += min(1.0, (t - start) / warmup) * 6 * (delta / 6).tanh()
            if t + 1 == len(h[row]):
                break
            q = p @ x
            gain = q / (rho_rls + q @ x)
            p = (p - torch.outer(gain, q)) / rho_rls
            if (t + 1) % 32 == 0:
                p = (p + p.T) * 0.5
            residual = -out[row, t].softmax(0)
            residual[ids[row, t + 1]] += 1
            momentum = beta_m * momentum + eta_w * torch.outer(residual, gain)
            weight = gamma_w * weight + momentum
            bias = gamma_w * bias + eta_b * residual
    return out


def _sample():
    gen = torch.Generator().manual_seed(4107)
    ids = torch.randint(2, 19, (5, 101), generator=gen)
    ids[1, [0, 7, 32, 63, 64, 65]] = 1
    ids[2, [9, 17, 33, 75, 96]] = 1
    ids[3] = 1
    ids[4] = 0
    h = torch.randn(5, 101, 12, generator=gen)
    z = torch.randn(5, 101, 19, generator=gen)
    a = torch.randn(12, 12, generator=gen)
    return ids, h, z, torch.eye(12) + a @ a.T / 20


@pytest.mark.parametrize(
    "momentum,device",
    [
        (0.0, "cpu"),
        (0.77, "cpu"),
        (0.98, "cpu"),
        pytest.param(
            0.77,
            "cuda",
            marks=pytest.mark.skipif(
                os.getenv("PHASE0_TEST_CUDA") != "1", reason="Requires the GPU lock"
            ),
        ),
    ],
)
def test_chunking_matches_direct_fast_weights(momentum: float, device: str):
    args = _sample()
    options = {
        "gamma_w": 0.98,
        "beta_m": momentum,
        "eta_w": 0.6,
        "eta_b": 0.03,
        "rho_rls": 0.995,
        "lambda_rls": 12.0,
        "warmup": 48,
    }
    expected = _primal(*args, **options).to(device)
    inputs = tuple(x.to(device) for x in args)
    step = ChunkedRLS(chunk_size=1, **options).to(device)(*inputs)
    model = ChunkedRLS(chunk_size=32, **options).to(device)
    chunk = model(*inputs)
    assert torch.equal(chunk, model(*inputs))
    assert (step - expected).abs().max() < 1e-5
    assert (chunk - expected).abs().max() < 1e-5
    assert (chunk - step).abs().max() < 1e-5


@pytest.mark.parametrize("rank", [None, 8, 0])
def test_future_reset_and_scratch_ownership(rank: int | None):
    ids, h, z, whitening = _sample()
    model = ChunkedRLS(rank=rank)
    saved = z.clone()
    expected = model(ids, h.requires_grad_(), z, whitening)
    assert not expected.requires_grad
    assert torch.equal(z, saved)
    ids[2, :33] = 4
    h = h.detach()
    h[2, :33] += 33
    ids[0, 41:] = 1
    h[0, 41:] *= 10
    actual = model(ids, h, z, whitening, inplace=True)
    assert actual is z
    assert torch.equal(actual[0, :41], expected[0, :41])
    assert torch.equal(actual[2, 33:], expected[2, 33:])
    assert torch.equal(actual[3], saved[3])
    assert torch.isfinite(actual).all()
    assert not torch.equal(actual[4], saved[4])


def test_bias_only_soft_clamp_and_fp32():
    ids, h, z, whitening = _sample()
    model = ChunkedRLS(eta_b=1e5, rank=0)
    out = model(ids, h.half(), z.half(), whitening)
    assert out.dtype == torch.float32
    assert torch.allclose(out[4, 1, 0] - z.half().float()[4, 1, 0], torch.tensor(6.0))
    assert (out - z.half().float()).abs().max() <= 6.000001


def test_unstable_precision_is_not_silently_returned():
    gen = torch.Generator().manual_seed(101)
    h = torch.randn(1, 1, 16, generator=gen).expand(1, 1000, 16)
    x = torch.zeros(1, 1000, dtype=torch.long)
    z = torch.zeros(1, 1000, 16)
    with pytest.raises(torch.linalg.LinAlgError):
        ChunkedRLS(rho_rls=0.75)(x, h, z, torch.eye(16))
    assert torch.isfinite(ChunkedRLS()(x, h, z, torch.eye(16))).all()


@pytest.mark.parametrize("rank", [0, 8])
def test_centered_projection_and_bias_decay(rank):
    ids, h, z, wh = _sample()
    mu = h.mean((0, 1))
    params = {"rank": rank, "gamma_w": 0.87, "gamma_b": 0.99, "beta_m": 0.0}
    chunk = ChunkedRLS(**params)(ids, h, z, wh, mu)
    ref = ChunkedRLS(**params, chunk_size=1)(ids, h - mu, z, wh[:rank])
    torch.testing.assert_close(chunk, ref, rtol=0, atol=1e-5)
    assert not torch.equal(
        chunk, ChunkedRLS(**dict(params, gamma_b=0.8))(ids, h, z, wh, mu)
    )
    if rank:
        assert not torch.equal(chunk, ChunkedRLS(**params)(ids, h, z, wh))
    else:
        assert torch.equal(
            chunk, ChunkedRLS(**dict(params, gamma_w=1.0))(ids, h, z, wh, mu)
        )


@pytest.mark.skipif(
    os.getenv("PHASE0_TEST_CUDA") != "1", reason="Run under phase0.runtime"
)
@pytest.mark.parametrize("rank,beta", [(0, 0.0), (32, 0.5), (64, 0.0)])
def test_cuda_projected_reference(rank, beta):
    torch.manual_seed(149)
    ids = torch.randint(2, 257, (4, 101), device="cuda")
    ids[1, [1, 31, 32, 89]] = 1
    h = torch.randn(4, 101, 96, device="cuda")
    z = torch.randn(4, 101, 257, device="cuda")
    w = torch.eye(96, device="cuda")
    mu = torch.randn(96, device="cuda") * 0.1
    params = {
        "rank": rank,
        "beta_m": beta,
        "eta_w": 1.4,
        "gamma_w": 0.985,
        "gamma_b": 0.997,
        "lambda_rls": 8.0,
    }
    rls = ChunkedRLS(**params).cuda()
    pred = rls(ids, h, z, w, mu)
    ref = ChunkedRLS(chunk_size=1, **params).cuda()(ids, h, z, w, mu)
    torch.testing.assert_close(pred, ref, rtol=0, atol=1e-5)
    ids[0, 41:] = 1
    h[0, 41:] = 3.0
    actual = rls(ids, h, z, w, mu)
    assert torch.equal(actual[0, :41], pred[0, :41])
    assert torch.equal(actual[1:], pred[1:])
