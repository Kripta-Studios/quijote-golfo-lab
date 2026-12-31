import torch
from torch.utils.flop_counter import FlopCounterMode

from quijote_x.config import QuijoteXConfig
from quijote_x.tri_sparse import (
    ReverseTaperedLatentMoE,
    TriSparseBlock,
    UnifiedUltraMemV2,
    _BagWeightGradient,
)


def test_chunked_bag_gradients_match_native_with_collisions():
    torch.manual_seed(7)
    indices = torch.randint(0, 100, (537, 8))
    values = torch.randn(100, 32, requires_grad=True)
    weights = torch.randn(537, 8, requires_grad=True)
    grad = torch.randn(537, 32)

    def bag(w):
        return torch.nn.functional.embedding_bag(
            indices, values, mode="sum", per_sample_weights=w
        )

    ref = torch.autograd.grad(bag(weights), (values, weights), grad)
    result = _BagWeightGradient.apply(bag(weights.detach()), weights, values, indices)
    torch.testing.assert_close(
        torch.autograd.grad(result, (values, weights), grad), ref
    )


def test_cheap_routes_skip_all_expert_matmuls():
    config = QuijoteXConfig.tiny_smoke()
    config.moe_top_k = 3
    config.use_grouped_mm = False
    moe = ReverseTaperedLatentMoE(config, 4)
    x = torch.randn(7, config.l_lat)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.constant[0].fill_(2)
        moe.bias_bal[[4, 12, 16]] = 2
    with FlopCounterMode(display=False) as counter:
        output = moe(x)
    torch.testing.assert_close(output, (x + 2) / 3)
    assert counter.get_total_flops() == 2 * len(x) * 20 * config.l_lat


def test_weighted_bias_uses_distinct_real_and_cheap_targets():
    config = QuijoteXConfig.tiny_smoke()
    config.moe_top_k = 1
    moe = ReverseTaperedLatentMoE(config, 4)
    moe.selected_indices = torch.tensor([[0], [1], [4], [5]])
    moe.update_aux_loss_free_bias(torch.tensor([0.8, 0.18, 0.015, 0.005]), 0.01)
    assert moe.bias_bal[0] < 0 < moe.bias_bal[1]
    assert moe.bias_bal[4] < 0 < moe.bias_bal[5]
    previous = moe.bias_bal.clone()
    moe.update_aux_loss_free_bias(torch.zeros(4), 0.01)
    torch.testing.assert_close(moe.bias_bal, previous + 0.01)


def test_bias_retains_precision_when_casting_parameters():
    moe = ReverseTaperedLatentMoE(QuijoteXConfig.tiny_smoke(), 4)
    moe.bias_bal.fill_(0.001)
    reference = moe.bias_bal.clone()
    moe.bfloat16()
    assert moe.bias_bal.dtype == torch.float32
    assert torch.equal(moe.bias_bal, reference)


def test_dropout_keeps_real_route_when_other_routes_are_zero():
    config = QuijoteXConfig.tiny_smoke(moe_top_k=2, expert_output_dropout=0.5)
    moe = ReverseTaperedLatentMoE(config, 4)
    moe.bias_bal[[0, 4]] = 2
    y = moe(torch.randn(40, config.l_lat))
    assert (y.abs().sum(dim=-1) > 0).all()


def test_slot_dropout_keeps_one_live_slot_and_its_gradient():
    config = QuijoteXConfig.tiny_smoke()
    config.ultramem_slot_dropout = 1.0
    mem = UnifiedUltraMemV2(config)
    x = torch.randn(5, config.l_lat)
    mem(x).sum().backward()
    touched = mem.touched_indices.unique()
    assert 0 < touched.numel() <= len(x)
    torch.testing.assert_close(
        mem.values.grad.abs().sum(1).nonzero().flatten(), touched
    )


def test_tri_sparse_eval_isolation_and_gradients():
    torch.manual_seed(0)
    config = QuijoteXConfig.tiny_smoke()
    block = TriSparseBlock(config, 8).eval()
    x = torch.randn(4, 17, config.hidden_size)
    altered = x.clone()
    altered[0, 8:] = torch.randn_like(altered[0, 8:])
    altered[1:] = torch.randn_like(altered[1:])
    result = block(x)
    assert torch.equal(result[0, :8], block(altered)[0, :8])
    torch.testing.assert_close(result[0], block(x[:1])[0], atol=1e-6, rtol=1e-6)
    block.train()
    block(x).square().mean().backward()
    for param in (
        block.moe.router.weight,
        block.moe.experts.W_gate,
        block.ultramem.core,
        block.ultramem.keys_1,
    ):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
