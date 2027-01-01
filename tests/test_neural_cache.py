import torch
import torch.nn.functional as F

from phase0.neural_cache import NeuralCache, estimate_whitening_matrix


def test_whitening_stream_matches_centered_ledoit_wolf():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(7, 11, 6, generator=generator) * torch.arange(6) + 100
    mu, wh = estimate_whitening_matrix(iter([x[:1], x[1:4], x[4:]]))
    centered = (x.double() - x.double().mean((0, 1))).flatten(0, 1)
    sample = centered.T @ centered / len(centered)
    target = torch.eye(6, dtype=torch.double) * sample.diag().mean()
    outer = centered[:, :, None] * centered[:, None, :]
    ratio = (outer - sample).square().sum() / (
        len(centered) ** 2 * (sample - target).square().sum()
    )
    shrunk = sample.lerp(target, ratio.clamp(max=1)) + 0.01 * target
    assert mu.dtype == wh.dtype == torch.float32
    torch.testing.assert_close(mu, x.mean((0, 1)))
    torch.testing.assert_close(wh, wh.T)
    torch.testing.assert_close(
        wh.double() @ shrunk @ wh.double(), torch.eye(6).double(), atol=1e-5, rtol=0
    )


def test_cache_reference():
    ids = torch.tensor([[2, 3, 4, 3, 2, 1, 1, 5, 5, 4]]).repeat(5, 1)
    hidden = torch.randn(*ids.shape, 4).requires_grad_()
    base = torch.randn(*ids.shape, 8).softmax(-1)
    mu = torch.rand(4)
    wh = torch.diag(torch.arange(4).float())
    cache = NeuralCache(theta_c=3.0, lambda_rec=0.1, kappa_c=2.0)
    got = cache(ids, hidden, base, mu, wh)
    assert not got.requires_grad
    for b in range(len(ids)):
        h = F.normalize((hidden[b] - mu) @ wh, dim=-1)
        start = 0
        for t, token in enumerate(ids[b]):
            if token == 1:
                start = t
            n = t - start
            if not n:
                assert torch.equal(got[b, t], base[b, t])
                continue
            attention = 3 * h[start:t] @ h[t] - 0.1 * torch.arange(n, 0, -1).log1p()
            want = 2 * base[b, t]
            for i, prob in enumerate(attention.softmax(0)):
                want[ids[b, start + i + 1]] += n * prob
            torch.testing.assert_close(got[b, t], want / (n + 2))
    assert torch.equal(got, cache(ids, hidden, base.clone(), mu, wh, inplace=True))


def test_cache_causality_and_duplicates():
    ids = torch.zeros((2, 100), dtype=torch.long)
    ids[:, 40] = 1
    hidden = torch.randn(2, 100, 8)
    base = torch.ones(2, 100, 64) / 64
    cache = NeuralCache()
    args = base, torch.zeros(8), torch.eye(8)
    got = cache(ids, hidden, *args)
    ids[0, :40] = torch.arange(40)
    hidden[0, :40] *= 3
    ids[1, 41:] = torch.arange(59)
    hidden[1, 41:] *= 3
    changed = cache(ids, hidden, *args)
    assert torch.equal(got[0, 40:], changed[0, 40:])
    assert torch.equal(got[1, :41], changed[1, :41])


def test_autocast_preserves_fp32():
    ids = torch.arange(20).view(1, -1)
    hidden = torch.randn(1, 20, 6).bfloat16()
    base = torch.full((1, 20, 32), 1 / 32, dtype=torch.bfloat16)
    cache = NeuralCache()
    mu, wh = estimate_whitening_matrix([hidden])
    expected = cache(ids, hidden, base, mu, wh)
    with torch.autocast("cpu"):
        mu, wh = estimate_whitening_matrix([hidden])
        got = cache(ids, hidden, base, mu, wh)
    assert got.dtype == mu.dtype == wh.dtype == torch.float32
    assert torch.equal(got, expected)
