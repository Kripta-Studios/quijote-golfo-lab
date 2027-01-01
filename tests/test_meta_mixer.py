import os

import pytest
import torch

from phase0.meta_mixer import SoftBayesMetaMixer


def test_temperature_matches_scalar_newton_with_forgetting_and_resets():
    ids = torch.tensor([[2, 0, 3, 0, 1, 1, 2, 3, 3]])
    z = torch.randn(1, ids.size(1), 4, generator=torch.Generator().manual_seed(7))
    mixer = SoftBayesMetaMixer(beta0=1.1, h0=0.1, gamma_beta=0.6, lambda_beta=0.4)
    result = mixer.temperature(ids, z.requires_grad_())
    assert result.dtype == torch.float32 and not result.requires_grad
    expected = []
    beta, h = 1.1, 0.0
    for t, logits in enumerate(z.detach().double()[0]):
        if ids[0, t] == 1:
            beta, h = 1.1, 0.0
        p = (logits * beta).softmax(-1)
        expected.append(p)
        if t < ids.size(1) - 1:
            mean = p.dot(logits)
            h = 0.6 * h + p.dot((logits - mean).square()).item()
            grad = (mean - logits[ids[0, t + 1]]).item() + 0.4 * (beta - 1.1)
            beta = max(0.5, min(2.0, beta - grad / (h + 0.1)))
    torch.testing.assert_close(
        result[0], torch.stack(expected).float(), atol=2e-7, rtol=1e-6
    )


@pytest.mark.parametrize("token,bound", [(0, 2.0), (2, 0.5)])
def test_temperature_limits_and_masked_logits(token, bound):
    logits = torch.tensor([[[0.0, -torch.inf, -0.1], [1.0, -torch.inf, 0.0]]])
    p = SoftBayesMetaMixer(h0=0.001).temperature(torch.tensor([[1, token]]), logits)
    torch.testing.assert_close(p[0, 1], (bound * logits[0, 1]).softmax(-1))


def test_soft_bayes_matches_fixed_share_and_simplex():
    ids = torch.tensor([[0, 2, 2, 1, 0]])
    prior = torch.tensor([0.6, 0.3, 0.1])
    obs = torch.tensor([[[0.8, 0.1, 0.1], [0.2, 0.9, 0.5], [0, 0, 0], [1, 1, 1]]])
    weights = SoftBayesMetaMixer(
        prior=prior.tolist(), eta_sb=0.2, alpha_fs=0.15
    ).weights(ids, obs)
    w = prior
    for t, wt in enumerate(weights[0]):
        if ids[0, t] == 1:
            w = prior
        torch.testing.assert_close(wt, w)
        if t < obs.size(1) and ids[0, t + 1] != 1:
            posterior = w * obs[0, t] / w.dot(obs[0, t])
            w = 0.85 * (0.8 * w + 0.2 * posterior) + 0.15 * prior
    torch.testing.assert_close(
        weights.sum(-1), torch.ones_like(ids, dtype=torch.float32)
    )


@pytest.mark.parametrize("count", [1, 3, 5, 7, 8])
def test_mixer_matches_weighted_probabilities_and_causal_target_alignment(count):
    ids = torch.tensor([[3, 2, 1, 0, 4], [2, 3, 2, 0, 4]])
    probs = torch.rand(count, 2, 5, 6, generator=torch.Generator().manual_seed(count))
    probs /= probs.sum(-1, keepdim=True)
    probs.requires_grad_()
    mixer = SoftBayesMetaMixer(eta_sb=0.37)
    logits = mixer(ids, probs[0], list(probs[1:]))
    assert logits.dtype == torch.float32 and not logits.requires_grad
    targets = ids[:, 1:, None].expand(-1, -1, count)
    obs = (
        probs.permute(1, 2, 0, 3)[:, :-1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    )
    w = mixer.weights(ids, obs)
    expected = torch.einsum("btm,mbtv->btv", w, probs)
    torch.testing.assert_close(logits.exp(), expected)
    torch.testing.assert_close(w[0, 2], torch.full((count,), 1 / count))
    edited = ids.clone()
    edited[:, 3:] = 5
    alternate = mixer(edited, probs[0], list(probs[1:]))
    assert torch.equal(logits[:, :3], alternate[:, :3])


def test_fp32_log_normalization_with_mask_and_impossible_observations():
    ids = torch.zeros(2, 5, dtype=torch.long)
    probs = torch.rand(2, 5, 16384, generator=torch.Generator().manual_seed(18))
    probs[:, :, 0] = 0
    probs /= probs.sum(-1, keepdim=True)
    mixer = SoftBayesMetaMixer(eta_sb=1, alpha_fs=0)
    logp = mixer(ids, probs.bfloat16(), [probs])
    assert torch.isfinite(logp).all() and logp.dtype == torch.float32
    assert logp.logsumexp(-1).abs().max() < 1e-6


def test_static_prior_and_single_position():
    ids = torch.tensor([[1]])
    mixer = SoftBayesMetaMixer(eta_sb=0, prior=[3, 1])
    p = torch.tensor([[[0.4, 0.6]]])
    torch.testing.assert_close(mixer(ids, p, [1 - p]).exp(), 0.75 * p + 0.25 * (1 - p))
    with pytest.raises(ValueError):
        mixer(ids, p, [])


@pytest.mark.parametrize("args", [{"prior": [-1, 2]}, {"eta_sb": 1.01}, {"h0": 0}])
def test_invalid_config(args):
    with pytest.raises(ValueError):
        SoftBayesMetaMixer(**args)


@pytest.mark.skipif(
    os.getenv("PHASE0_TEST_CUDA") != "1", reason="Run CUDA tests under phase0.runtime"
)
def test_cuda_matches_cpu_on_masked_windows():
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 257, (3, 73), generator=gen)
    ids[:, 31] = 1
    z = torch.randn(3, 73, 259, generator=gen)[:, :, :257]
    z[..., 0] = -torch.inf
    expert = torch.rand(3, 73, 257, generator=gen)
    expert /= expert.sum(-1, keepdim=True)
    mixer = SoftBayesMetaMixer(prior=[0.6, 0.4])
    expected = mixer(ids, mixer.temperature(ids, z), [expert])
    mixer.cuda()
    ids, z, expert = ids.cuda(), z.cuda(), expert.cuda()
    got = mixer(ids, mixer.temperature(ids, z), [expert])
    torch.testing.assert_close(got.cpu(), expected, atol=3e-6, rtol=2e-6)
    assert got.logsumexp(-1).abs().max() < 1e-6
    z[0, :31] = 0
    z[1, 49:] = 0
    edited = mixer(ids, mixer.temperature(ids, z), [expert])
    assert torch.equal(got[0, 31:], edited[0, 31:])
    assert torch.equal(got[1, :49], edited[1, :49])
