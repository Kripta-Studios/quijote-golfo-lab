import copy
import math

import pytest
import torch
from torch import nn

from train.hybrid_optim import (
    FullTwoSidedSOAP,
    NorMuonPolarExpress3D,
    RowAdamINT8Sparse,
    SafeDenseAdEMAMix,
    WSDSCooldownSoupAndEMA,
    active_rows,
    build_optimizers,
)


class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.lm_head.weight = self.emb.weight
        self.router = nn.Linear(4, 3)
        self.experts = nn.Parameter(torch.randn(3, 4, 2))
        self.ultramem = nn.Module()
        self.ultramem.values = nn.Embedding(8, 4, dtype=torch.bfloat16, sparse=True)
        self.ultramem.query = nn.Linear(4, 4)
        self.chorus = nn.Embedding(8, 4, dtype=torch.bfloat16, sparse=True)
        self.query_bn = nn.BatchNorm1d(4)
        self.frozen = nn.Parameter(torch.zeros(3), requires_grad=False)


def test_partition_ties_and_freeze():
    model = Fixture()
    model.chorus.weight.detach().fill_(0.02)
    opts = build_optimizers(model, total_steps=100)
    assignments = [
        (p, name)
        for name, opt in opts.items()
        for group in opt.param_groups
        for p in group["params"]
    ]
    assert len(assignments) == len({p for p in model.parameters() if p.requires_grad})
    by_param = dict(assignments)
    assert by_param[model.ultramem.query.weight] == "soap"
    assert by_param[model.emb.weight] == "G3a"
    assert by_param[model.query_bn.bias] == "G3b_nodecay"
    assert by_param[model.router.bias] == by_param[model.router.weight] == "router"
    assert by_param[model.experts] == "muon"
    assert (
        by_param[model.chorus.weight]
        == by_param[model.ultramem.values.weight]
        == "rowadam"
    )
    assert model.frozen not in by_param
    schedule = WSDSCooldownSoupAndEMA()
    for u in (0.0, 0.015, 0.03):
        schedule.prepare(model, opts, u, 2)
        before = model.chorus.weight.detach().clone()
        model.chorus(torch.tensor([0])).sum().backward()
        opts["rowadam"].step()
        assert torch.equal(before, model.chorus.weight) == (u <= 0.015)
        model.zero_grad()


def test_aliased_router_cannot_hide_behind_embedding_name():
    model = Fixture()
    model.router.weight = model.emb.weight
    with pytest.raises(AssertionError, match="router"):
        build_optimizers(model, total_steps=100)


def test_group_contract_owns_auxiliary_roles_and_rejects_fused_qkv():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.coefficients = nn.Parameter(torch.ones(8, 2))
            self.W_q = nn.Linear(8, 8, bias=False)

        def get_optimizer_param_groups(self):
            return {"G3b": [self.coefficients], "G1": [self.W_q.weight]}

    model = Model()
    opts = build_optimizers(model, total_steps=100)
    assert opts["G3b_decay"].param_groups[0]["params"][0] is model.coefficients
    assert opts["soap"].param_groups[0]["params"][0] is model.W_q.weight
    model.qkv = model.W_q
    with pytest.raises(AssertionError, match="qkv"):
        build_optimizers(model, total_steps=100)


def test_ademamix_ramp_and_resume_names():
    p = nn.Parameter(torch.tensor([0.0]))
    opt = SafeDenseAdEMAMix([("norm.weight", p)], total_steps=100, lr=0.1)
    p.grad = torch.ones_like(p)
    opt.step()
    torch.testing.assert_close(p, torch.tensor([-0.1]))
    for _ in range(15):
        opt.step()
    assert p.item() < -1.6
    checkpoint = copy.deepcopy(opt.state_dict())
    checkpoint["param_groups"][0]["param_names"] = ["router.weight"]
    with pytest.raises(AssertionError, match="router"):
        opt.load_state_dict(checkpoint)


@pytest.mark.parametrize(
    "name", ["engram", "Chorus", "hash", "ultramem", "router", "moe_bias"]
)
def test_rejects_forbidden_ademamix(name):
    with pytest.raises(AssertionError):
        SafeDenseAdEMAMix(
            [(f"layers.2.{name}.weight", nn.Parameter(torch.ones(4)))], total_steps=10
        )


def test_soap_diagonal_reference_and_reset():
    left = nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, -1.0]]))
    right = nn.Parameter(left.clone().detach())
    opt = FullTwoSidedSOAP([left, right], lr=0.1, weight_decay=0.2)
    left.grad = torch.diag(torch.tensor([2.0, 1.0]))
    right.grad = torch.ones_like(right)
    opt.step()
    torch.testing.assert_close(left, torch.diag(torch.tensor([0.88, -1.1])))
    assert opt.soap_cond > 1e5
    assert opt.state[right]["Q0"] is None or opt.state[right]["Q1"] is None
    assert opt.state[left]["Q0"] is not None and opt.state[left]["Q1"] is not None
    opt.reset_state_for_params([right])
    assert left in opt.state and right not in opt.state
    for _ in range(12):
        left.grad = torch.randn_like(left)
        opt.step()
    assert torch.isfinite(left).all()


def test_soap_wide_matrix_avoids_large_factor():
    p = nn.Parameter(torch.randn(2049, 3, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    opt = FullTwoSidedSOAP([p])
    opt.step()
    assert "L" not in opt.state[p] and opt.state[p]["R"].dtype == torch.float32


@pytest.mark.parametrize("shape", [(3, 8, 16), (3, 16, 8)])
def test_muon_guards_and_descent(shape):
    torch.manual_seed(101)
    param = nn.Parameter(torch.randn(shape))
    grad = torch.randn_like(param)
    grad[0] = 0
    grad[1] *= 1e-10
    param.grad = grad
    initial = param.detach().clone()
    opt = NorMuonPolarExpress3D([param], weight_decay=0.1)
    opt.step()
    assert torch.equal(initial[:2], param[:2])
    assert ((initial - param) * grad >= 0).all() and (initial != param).any()
    assert opt.pe_ortho_err < 0.2


def test_row_sparse_duplicates_and_resume():
    torch.manual_seed(101)
    table = nn.Embedding(1024, 8, sparse=True, dtype=torch.bfloat16)
    opt = RowAdamINT8Sparse(table.parameters(), weight_decay=0.5)
    before = table.weight.detach().clone()
    ids = torch.tensor([2, 2, 4, 5])
    table(ids).sum().backward()
    opt.step()
    untouched = torch.ones(1024, dtype=torch.bool)
    untouched[ids] = False
    assert torch.equal(before[untouched], table.weight[untouched])
    state = opt.state[table.weight]
    assert state["m"].dtype == torch.int8
    assert state["scale"].dtype == torch.bfloat16
    assert state["v"].dtype == torch.float32 and state["v"].numel() == len(table.weight)
    torch.testing.assert_close(state["v"][2], 4 * state["v"][4])
    restored = copy.deepcopy(table)
    copied = RowAdamINT8Sparse(restored.parameters())
    copied.load_state_dict(copy.deepcopy(opt.state_dict()))
    restored.weight.grad = table.weight.grad
    torch.manual_seed(102)
    opt.step()
    torch.manual_seed(102)
    copied.step()
    assert torch.equal(restored.weight, table.weight)
    for name, value in state.items():
        torch.testing.assert_close(
            copied.state[restored.weight][name], value, atol=0, rtol=0
        )


def test_row_adam_retains_tiny_momentum():
    p = nn.Parameter(torch.zeros(1, 4, dtype=torch.bfloat16))
    opt = RowAdamINT8Sparse([p])
    p.grad = torch.full_like(p, 1e-7)
    opt.step()
    state = opt.state[p]
    first = state["scale"][0].item()
    assert first > 0
    before = p.detach().clone()
    p.grad.zero_()
    opt.step(touched={p: torch.tensor([0])})
    assert state["scale"][0].item() == pytest.approx(0.9 * first, rel=0.005, abs=0)
    assert (state["m"][0] > 0).all() and (p < before).all()


def test_row_adam_resume_fp16_scales():
    p = nn.Parameter(torch.zeros(1, 4, dtype=torch.bfloat16))
    opt = RowAdamINT8Sparse([p])
    p.grad = torch.ones_like(p)
    opt.step()
    saved = opt.state_dict()
    saved["state"][0]["scale"] = torch.tensor([[0.125]], dtype=torch.float16)
    restored = RowAdamINT8Sparse([p])
    restored.load_state_dict(saved)
    scale = restored.state[p]["scale"]
    assert scale.dtype == torch.bfloat16 and scale.item() == 0.125
    restored.step()


def test_row_adam_vs_fp32_adamw():
    """Equal absolute gradients imply identical scalar and coordinate variances."""
    torch.manual_seed(101)
    p = nn.Parameter(torch.zeros(128, 64, dtype=torch.bfloat16))
    ref = nn.Parameter(p.detach().float())
    opt = RowAdamINT8Sparse([p], lr=0.004, weight_decay=0.08)
    adam = torch.optim.AdamW([ref], lr=0.004, betas=(0.9, 0.95), weight_decay=0.08)
    for _ in range(100):
        p.grad = torch.randn_like(ref).sign().bfloat16()
        ref.grad = p.grad.float()
        opt.step()
        adam.step()
    relative_error = (p.float() - ref).norm() / ref.norm()
    cosine = torch.cosine_similarity(p.float().flatten(), ref.flatten(), dim=0)
    print(
        f"100 steps relative L2={relative_error.item():.7f} cosine={cosine.item():.7f}"
    )
    assert relative_error < 0.04 and cosine > 0.999


def test_row_rounding_preserves_sub_ulp_updates_in_expectation():
    torch.manual_seed(101)
    p = nn.Parameter(torch.ones(1024, 64, dtype=torch.bfloat16))
    p.grad = -torch.ones_like(p)
    opt = RowAdamINT8Sparse([p], lr=1 / 512)
    opt.step()
    # One quarter of the distance from 1 to the next BF16 value above 1.
    assert set(p.unique().tolist()) == {1, 1 + 1 / 128}
    assert (p > 1).float().mean().item() == pytest.approx(0.25, abs=0.01)
    storage = p.nbytes + sum(t.nbytes for t in opt.state[p].values())
    assert storage / p.numel() <= 3.25


def test_row_adam_vs_fp32_general_gradients():
    """Measure the difference caused by sharing the second moment within each row."""
    torch.manual_seed(101)
    p = nn.Parameter(torch.zeros(128, 64, dtype=torch.bfloat16))
    ref = nn.Parameter(p.detach().float())
    row_ref = ref.detach().clone()
    opt = RowAdamINT8Sparse([p], lr=0.004, weight_decay=0.08)
    adam = torch.optim.AdamW([ref], lr=0.004, betas=(0.9, 0.95), weight_decay=0.08)
    m, v = torch.zeros_like(row_ref), torch.zeros(128, 1)
    for t in range(1, 101):
        p.grad = torch.randn_like(ref).bfloat16()
        ref.grad = p.grad.float()
        opt.step()
        adam.step()
        m = 0.9 * m + 0.1 * ref.grad
        v = 0.95 * v + 0.05 * ref.grad.square().mean(dim=1, keepdim=True)
        row_ref = row_ref * (1 - 0.004 * 0.08) - 0.004 * (m / (1 - 0.9**t)) / (
            (v / (1 - 0.95**t)).sqrt() + 1e-8
        )
    for name, target, limit in (("AdamW", ref, 0.2), ("RowAdam", row_ref, 0.04)):
        relative = (p.float() - target).norm() / target.norm()
        cosine = torch.cosine_similarity(p.float().flatten(), target.flatten(), dim=0)
        print(
            f"Gaussian vs {name}: relative L2={relative.item():.7f} cosine={cosine.item():.7f}"
        )
        assert relative < limit


def test_active_cancellation_and_rank_three_keys():
    model = nn.Module()
    model.memory = nn.Module()
    mem = model.memory
    mem.keys_1 = nn.Parameter(torch.ones(2, 8, 2))
    mem.values = nn.Parameter(torch.ones(8, 4))
    mem.touched_indices = torch.tensor([[2, 2, 4]])
    opts = build_optimizers(model, 100)
    WSDSCooldownSoupAndEMA().prepare(model, opts, 0.6, 2)
    mem.keys_1.grad = torch.zeros_like(mem.keys_1)
    mem.keys_1.grad[1, 3] = 1.0
    mem.values.grad = torch.zeros_like(mem.values)
    opts["rowadam"].step(touched=active_rows(model))
    expected = torch.ones_like(mem.values)
    expected[[2, 4]] *= 1 - 0.08 * 0.004
    torch.testing.assert_close(mem.values, expected)
    assert (mem.keys_1 != 1).sum() == 2 and (mem.keys_1[1, 3] < 1).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_distill_chunks(dtype: torch.dtype) -> None:
    s = torch.randn(3, 227, 96, dtype=dtype)
    s[..., 4] = -torch.inf
    s.requires_grad_()
    t = torch.randn_like(s, requires_grad=True)
    mask = s.isneginf()
    ref = torch.nn.functional.kl_div(
        (s.float() / 1.5).log_softmax(-1).masked_fill(mask, 0),
        (t.detach().float() / 1.5).masked_fill(mask, -torch.inf).softmax(-1),
        reduction="none",
    ).sum(-1).mean() * ((0.97 - 0.85) * 1.5**2)
    actual = WSDSCooldownSoupAndEMA.distill(s, t, 0.85)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, s)[0],
        torch.autograd.grad(ref, s)[0],
        rtol=0,
        atol=0,
    )


def test_distill_masked_logits():
    student = torch.tensor([[1.0, -torch.inf, 2.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, -torch.inf, 1.0]])
    kd = WSDSCooldownSoupAndEMA.distill(student, teacher, 0.83)
    assert torch.isfinite(kd) and kd > 0
    kd.backward()
    assert torch.isfinite(student.grad).all() and student.grad[0, 1] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_teacher_only_enables_untiled_expert_dispatch(fail):
    class Experts(nn.Sequential):
        def _tiled(self):
            pytest.fail("teacher used padded dispatch")

        def forward(self, x):
            if not self.training:
                self._tiled()
            return super().forward(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True
            self.experts = Experts(nn.BatchNorm1d(4), nn.Dropout())

        def forward(self, x):
            assert not self.training and not self.gradient_checkpointing
            assert all(not m.training for m in self.experts)
            y = self.experts(x)
            if fail:
                raise RuntimeError("forward failed")
            return y

    model = Model()
    model.experts[1].eval()
    modes = [m.training for m in model.modules()]
    schedule = WSDSCooldownSoupAndEMA()
    schedule.update(model, 0.8)
    x = torch.ones(1, 4)
    if fail:
        with pytest.raises(RuntimeError, match="forward failed"):
            schedule.teacher(model, x)
    else:
        torch.testing.assert_close(schedule.teacher(model, x), x)
    assert model.gradient_checkpointing
    assert [m.training for m in model.modules()] == modes


def test_cooldown_teacher_stats_and_soup():
    model = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 2))
    schedule = WSDSCooldownSoupAndEMA()
    assert [schedule.batch_size(u) for u in (0.1, 0.101, 0.8, 0.801)] == [
        24,
        48,
        48,
        64,
    ]
    assert [
        WSDSCooldownSoupAndEMA(True).batch_size(u) for u in (0.1, 0.101, 0.801)
    ] == [32, 64, 96]
    assert schedule.lr_scale(0) == pytest.approx(math.sqrt(0.5))
    assert schedule.lr_scale(0.105) == pytest.approx(1)
    assert schedule.lr_scale(0.85) == pytest.approx(0.505)
    assert schedule.lr_scale(1) == pytest.approx(0.01)
    for i, u in enumerate((0.8, 0.9, 0.95, 1.0), 1):
        model[1].weight.detach().fill_(i)
        model[0].running_mean.fill_(i)
        schedule.update(model, u)
        if i == 2:
            restored = WSDSCooldownSoupAndEMA()
            restored.load_state_dict(copy.deepcopy(schedule.state_dict()))
            schedule = restored
    schedule.prepare(model, {}, 0.98, 2)
    assert model.training and not model[0].training
    logits = schedule.teacher(model, torch.ones(2, 4))
    assert model.training and not model[0].training and not logits.requires_grad
    assert schedule.distill(logits + torch.tensor([1.0, 2.0]), logits, 0.85) > 0
    assert schedule.distill(logits + 1, logits, 0.97) == 0
    schedule.apply_soup(model)
    expected_ema = ((1 * 0.995 + 0.005 * 2) * 0.995 + 0.005 * 3) * 0.995 + 0.005 * 4
    value = 0.05 * 1 + 0.1 * 2 + 0.15 * 3 + 0.45 * 4 + 0.25 * expected_ema
    torch.testing.assert_close(model[0].running_mean, torch.full((4,), value))
    torch.testing.assert_close(model[1].weight, torch.full((2, 4), value))
    assert model[0].num_batches_tracked.item() == 0
