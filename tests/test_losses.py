import math

import pytest
import torch
from torch.nn import functional as F

from train.losses import (
    AntiMemV2AndJha2026Controller,
    CanonicalNTPLoss,
    CPLInfoNCEWeakSIGRegLoss,
    HTSSSoftMTPLoss,
    cpl_weight,
    mtp_weight,
    weak_sigreg,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_ntp_gradient(dtype: torch.dtype) -> None:
    torch.manual_seed(101)
    x = torch.randint(2, 95, (3, 191))
    logits = torch.randn(3, 191, 96, dtype=dtype, requires_grad=True)
    mask = torch.rand_like(logits) > 0.4
    mask.scatter_(-1, x.unsqueeze(-1), True)
    mask[..., :2] = True
    scores = logits.masked_fill(~mask, -torch.inf)
    z = torch.logsumexp(scores.float(), -1)
    nll = z - scores.gather(-1, x.unsqueeze(-1)).squeeze(-1).float()
    weights = torch.rand_like(z)
    expected = (nll * weights).mean() + 1e-4 * z.square().mean()
    actual = CanonicalNTPLoss()(logits, x, x, 0.25, weights, allowed=mask)
    torch.testing.assert_close(actual.total, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.total, logits)[0],
        torch.autograd.grad(expected, logits)[0],
        rtol=0,
        atol=0,
    )


def test_legal_ntp_eos_reset_and_unweighted_z() -> None:
    logits = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]], requires_grad=True
    )
    x, y = torch.tensor([[2, 1]]), torch.tensor([[1, 3]])
    allowed = torch.tensor([[[True, False, True, False], [False] * 4]])
    start = torch.tensor([True, True, False, True])
    out = CanonicalNTPLoss(start)(
        logits, x, y, 1.0, torch.tensor([[2.0, 1.0]]), allowed=allowed
    )
    expected = torch.tensor([[[1.0, 2.0, 3.0, -math.inf], [1.0, 2.0, -math.inf, 4.0]]])
    nll = F.cross_entropy(expected.transpose(1, 2), y, reduction="none")
    z = torch.logsumexp(expected, -1).square().mean()
    torch.testing.assert_close(out.logits, expected)
    torch.testing.assert_close(out.nll, nll)
    torch.testing.assert_close(out.z_loss, z)
    torch.testing.assert_close(out.total, (2 * nll[0, 0] + nll[0, 1]) / 2 + 2e-5 * z)
    out.total.backward()
    assert logits.grad[0, 0, 3] == logits.grad[0, 1, 2] == 0
    assert not allowed[0, 0, 1]


def test_bad_canonical_mask_refuses_non_eos_false_ban() -> None:
    x = torch.tensor([[2]])
    with pytest.raises(ValueError, match="target"):
        CanonicalNTPLoss()(
            torch.zeros(1, 1, 3),
            x,
            x,
            0.5,
            allowed=torch.zeros(1, 1, 3, dtype=torch.bool),
        )


def test_snis_rho_is_detached_and_fades() -> None:
    x = torch.tensor([[1, 2]])
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    ref = torch.tensor([[0.0, 2.0]], requires_grad=True)
    snis = torch.tensor([[1.0, 2.0]])
    for u, k in [(0.5, 0.35), (0.9, 0.175), (0.95, 0.0)]:
        out = CanonicalNTPLoss()(logits, x, x, u, snis, ref)
        assert not out.weights.requires_grad
        torch.testing.assert_close(
            out.weights, snis * (1 + k * torch.tensor([[1.0, -1.0]]).tanh())
        )
        out.total.backward()
        assert ref.grad is None


@pytest.mark.parametrize("vocab", [6, 900])
def test_mtp_respects_q_t_plus_1_and_eos(vocab: int) -> None:
    # The last vocabulary item is banned at t and legal at t+1.
    x = torch.tensor([[2, 3, vocab - 1, 1, 3]])
    y = torch.tensor([[3, vocab - 1, 1, 3, 2]])
    logits = torch.zeros(1, 5, vocab, requires_grad=True)
    allowed = torch.zeros_like(logits, dtype=torch.bool)
    allowed.scatter_(-1, y.unsqueeze(-1), True)
    out = CanonicalNTPLoss()(logits, x, y, 0.25, allowed=allowed)
    hidden = torch.randn(1, 5, 5, requires_grad=True)
    emb = torch.zeros(vocab, 5, requires_grad=True)
    loss = HTSSSoftMTPLoss(5, torch.ones(vocab))(hidden, out.logits, emb, x, y, 0.25)
    # 3 choices at t=0, 2 at t=1 (EOS target). y[2] and x[3] exclude t=2,3.
    torch.testing.assert_close(
        loss, torch.tensor(0.25 * (math.log(3) + math.log(2)) / 2)
    )
    loss.backward()
    assert torch.isfinite(emb.grad).all()
    assert logits.grad is None


@pytest.mark.parametrize("u,gamma", [(0.04, 0.0), (0.125, 0.25), (0.20, 0.50)])
def test_soft_mtp_top32_blend_and_straight_through(u: float, gamma: float) -> None:
    mtp = HTSSSoftMTPLoss(1, torch.ones(36), rank=1)
    with torch.no_grad():
        mtp.down.weight.copy_(torch.tensor([[0.0, 1.0]]))
        mtp.up.weight.fill_(1)
    x = torch.tensor([[2, 3]])
    y = torch.tensor([[3, 4]])
    emb = torch.linspace(0, 1, 36).reshape(-1, 1).requires_grad_()
    logits = torch.arange(36.0).expand(1, 2, -1).requires_grad_()
    actual = mtp(torch.zeros(1, 2, 1), logits, emb, x, y, u)
    soft = torch.arange(4.0, 36.0).softmax(0) @ emb[4:, 0]
    predicted = F.silu(emb[3, 0] + gamma * (soft - emb[3, 0]).detach())
    expected = 0.25 * F.cross_entropy(predicted * emb[:, 0], y[0, 1])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, emb)[0], torch.autograd.grad(expected, emb)[0]
    )


def test_mtp_mandatory_positive_and_tail_correction() -> None:
    torch.manual_seed(101)
    probs = torch.arange(900, 0, -1).float()
    mtp = HTSSSoftMTPLoss(3, probs, rank=7)
    x = torch.tensor([[2, 3], [3, 2]])
    y = torch.tensor([[3, 899], [2, 12]])
    emb = torch.zeros(900, 3, requires_grad=True)
    h = torch.randn(2, 2, 3)
    logits = torch.zeros(2, 2, 900)
    rng = torch.get_rng_state()
    loss = mtp(h, logits, emb, x, y, 0.04)
    torch.set_rng_state(rng)
    q = probs[256:].pow(0.75)
    q /= q.sum()
    drawn = torch.multinomial(q, 256, replacement=True)
    sampled = drawn[:-1][drawn[:-1] != 899 - 256]
    estimates = torch.stack(
        [257 + (1 / q[sampled]).sum() / 255, 256 + (1 / q[drawn]).mean()]
    )
    torch.testing.assert_close(loss, 0.25 * estimates.log().mean())
    loss.backward()
    assert emb.grad[899].norm() > 0


def test_aux_schedules_and_hard_off() -> None:
    for fn, peak, end in [(mtp_weight, 0.25, 0.7), (cpl_weight, 0.05, 0.75)]:
        assert fn(0) == fn(end) == fn(1) == 0
        assert fn(0.05) == fn(0.50) == peak
        assert fn(end - 0.1) == pytest.approx(peak / 2)
    h = torch.empty(0)
    mtp = HTSSSoftMTPLoss(3, torch.ones(900))
    cpl = CPLInfoNCEWeakSIGRegLoss(3)
    state = torch.get_rng_state()
    assert mtp(h, h, h, h, h, 0.71).item() == cpl(h, h, 0, 0.76).item() == 0
    assert torch.equal(torch.get_rng_state(), state)


def test_cpl_negatives_phase_ema_and_boundaries() -> None:
    torch.manual_seed(101)
    cpl = CPLInfoNCEWeakSIGRegLoss(4, rank=4)
    x = torch.tensor([[2, 3, 4, 2, 3, 4, 2, 3, 4, 1, 4, 2]])
    h = torch.randn(1, 12, 4, requires_grad=True)
    # Same-document negatives must all disappear, leaving SIGReg alone.
    rng = torch.get_rng_state()
    loss = cpl(h, x, 1, 0.20)
    torch.set_rng_state(rng)
    torch.testing.assert_close(
        loss, 0.005 * weak_sigreg(cpl.projector(h[:, [1, 5]]).squeeze(0))
    )
    loss.backward()
    assert h.grad.norm(dim=-1).nonzero()[:, 1].tolist() == [1, 5]
    assert cpl.target.weight.grad is None
    before = cpl.target.weight.clone()
    with torch.no_grad():
        cpl.projector.weight.add_(1)
    cpl.update_ema(0.2)
    torch.testing.assert_close(cpl.target.weight, before + 0.004)
    cpl.update_ema(0.9)
    torch.testing.assert_close(cpl.target.weight, before + 0.004)


def test_cpl_distinct_rows_and_weighted_horizon() -> None:
    torch.manual_seed(103)
    cpl = CPLInfoNCEWeakSIGRegLoss(4, rank=4)
    h = torch.randn(2, 6, 4)
    x = torch.full((2, 6), 2)
    rng = torch.get_rng_state()
    actual = cpl(h, x, 0, 0.2)
    torch.set_rng_state(rng)
    z = cpl.projector(h[:, 0])
    future = cpl.target(h[:, 3] + 0.8 * h[:, 4] + 0.64 * h[:, 5])
    sims = F.normalize(z) @ F.normalize(future).T
    expected = F.cross_entropy(sims / 0.07, torch.arange(2))
    torch.testing.assert_close(actual, 0.05 * (expected + 0.1 * weak_sigreg(z)))


def test_cpl_future_after_eos_cannot_change_target() -> None:
    torch.manual_seed(101)
    x = torch.tensor([[3, 4, 5, 6, 1, 2, 3], [3, 4, 5, 6, 7, 8, 9]])
    h = torch.randn(2, 7, 8)
    cpl = CPLInfoNCEWeakSIGRegLoss(8)
    rng = torch.get_rng_state()
    original = cpl(h, x, 0, 0.2)
    h[0, 4:] *= -100
    torch.set_rng_state(rng)
    torch.testing.assert_close(cpl(h, x, 0, 0.2), original)


def test_sigreg_distinguishes_gaussian_and_collapsed_latents() -> None:
    torch.manual_seed(101)
    z = torch.randn(1024, 16)
    assert weak_sigreg(z) < 0.1 * weak_sigreg(torch.zeros_like(z))


def test_aux_empty_windows_and_autocast_gradients() -> None:
    torch.manual_seed(4)
    cpl = CPLInfoNCEWeakSIGRegLoss(8)
    mtp = HTSSSoftMTPLoss(8, torch.ones(600))
    h = torch.randn(3, 15, 8, requires_grad=True)
    x = torch.ones(3, 15, dtype=torch.long)
    emb = torch.randn(600, 8, requires_grad=True)
    assert cpl(h, x, 0, 0.5).item() == 0
    assert mtp(h, h @ emb.T, emb, x, x, 0.5).item() == 0
    x.random_(2, 600)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        aux = cpl(h, x, 0, 0.5) + mtp(h, h @ emb.T, emb, x, x, 0.5)
    aux.backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(emb.grad).all()


@pytest.mark.parametrize(
    "u,epoch,scale", [(0.5, 1, 0), (0.95, 2, 1), (0.975, 2, 0.5), (1.0, 3, 0)]
)
def test_anti_mem_schedule_and_noise(u: float, epoch: int, scale: float) -> None:
    anti = AntiMemV2AndJha2026Controller(u, epoch, torch.tensor([[2.0, 2.1, 1.0]]))
    p = torch.tensor([[0.98, 0.98, 0.91]])
    assert anti.confidence_damping(p).item() == pytest.approx(
        0.35 * scale * 0.06**2 * 2.25 / 3
    )
    emb = torch.ones(1, 3, 16)
    experts = anti.expert_output_dropout(emb.unsqueeze(-2).expand(-1, -1, 2, -1))
    assert experts.ne(0).any(-2).all()
    slots = anti.ultramem_slot_dropout(emb / 16)
    torch.testing.assert_close(slots.sum(-1), torch.ones(1, 3))
    assert torch.equal(emb, anti.neftune(emb)) == (scale == 0)
    with pytest.raises(TypeError):
        anti.neftune(emb.long())


def test_per_row_epoch_guard() -> None:
    torch.manual_seed(101)
    snis = torch.ones(2, 128)
    anti = AntiMemV2AndJha2026Controller(0.7, torch.tensor([1, 2]), snis)
    emb = torch.randn(2, 128, 4)
    for method in (anti.neftune, anti.chorus_lookup_dropout, anti.router_noise):
        altered = method(emb)
        torch.testing.assert_close(altered[0], emb[0])
        assert not torch.equal(altered[1], emb[1])
    weights = emb.softmax(-1)
    assert torch.equal(anti.ultramem_slot_dropout(weights)[0], weights[0])
