import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from quijote_x.config import QuijoteXConfig
from quijote_x.flops_audit import audit_phase, integrate
from quijote_x.modeling_quijote_x import QuijoteXForCausalLM


@pytest.mark.parametrize("phase_a", [True, False])
def test_streamed_counter_matches_end_to_end_minus_variable_expert_work(phase_a):
    from train.flops import Profile, audit

    config = QuijoteXConfig.tiny_smoke(phase_a=phase_a)
    length = 17
    phase = audit_phase(config, length)
    model = QuijoteXForCausalLM(config).train()
    tokens = torch.randint(2, config.vocab_size, (1, length))
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(tokens).logits.sum().backward()
    pairs = sum(
        (layer.sparse.moe.selected_indices < experts).sum().item()
        for layer, experts in zip(model.layers, config.expert_counts, strict=True)
        if experts
    )
    profile = Profile.from_model(model, length)
    assert profile.count(model, 1) == counter.get_total_flops()
    check = audit(model, tokens, profile)
    assert check["fcm"] == check["analytical"]
    one_pair = 6 * 3 * config.l_lat * config.m_exp
    assert phase.parameters == sum(p.numel() for p in model.parameters())
    assert sum(phase.parameter_groups.values()) == phase.parameters
    assert phase.fcm_flops - phase.real_pairs * one_pair == (
        counter.get_total_flops() - pairs * one_pair
    )
    max_pairs = config.moe_top_k * phase.sparse_layers * length
    assert phase.all_real_fcm_per_token == pytest.approx(
        (counter.get_total_flops() + (max_pairs - pairs) * one_pair) / length
    )
    assert phase.target_six_nd_per_token == pytest.approx(
        6
        * (
            phase.dense_active
            + 0.85 * config.moe_top_k * phase.sparse_layers * one_pair / 6
        )
    )


def test_budget_uses_token_shares_and_includes_auxiliary_cost():
    result = integrate(100, 200, tokens=1000, limit=176399)
    assert result["total"] == 176400
    assert not result["within_limit"]
    assert result["max_tokens"] == 999
    assert integrate(100, 200, tokens=1000, limit=176400)["within_limit"]


def test_budget_does_not_round_a_one_flop_overrun_to_a_pass():
    total = 300_000_000 * 1_000_000_000 * 1008 // 1000
    assert not integrate(300_000_000, 300_000_000, 1_000_000_000, total - 1)[
        "within_limit"
    ]
