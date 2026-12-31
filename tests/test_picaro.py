import pytest
import torch
from torch import nn

from phase0.picaro import route_moe


@pytest.mark.parametrize("concentrated", [True, False])
def test_tiled_routes_match_direct_expert_selection(concentrated):
    torch.manual_seed(7)
    model = nn.Module()
    model.moe_topk = 3
    model.moe_experts = 13
    model.router = nn.Linear(8, 13, bias=False)
    model.router_bias = torch.arange(13) * 100 if concentrated else torch.zeros(13)
    model.w_up = torch.randn(13, 5, 8)
    model.w_down = torch.randn(13, 8, 5)
    model._apply_moe_act = torch.relu
    x = torch.randn(3, 131, 8)
    scores = model.router(x)
    keys = (scores + model.router_bias).topk(3, -1).indices
    gates = scores.gather(-1, keys).sigmoid()
    gates /= gates.sum(-1, keepdim=True)
    mid = torch.einsum("btd,btkhd->btkh", x, model.w_up[keys]).relu()
    ref = torch.einsum("btkh,btkdh->btkd", mid, model.w_down[keys])
    expected = (ref * gates[..., None]).sum(2)
    result, _, loads = route_moe(model, x, None, False)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-6)
    assert loads.sum() == keys.numel()
    x[:, 64:] = 0
    torch.testing.assert_close(
        route_moe(model, x, None, False)[0][:, :64], result[:, :64], rtol=0, atol=0
    )
