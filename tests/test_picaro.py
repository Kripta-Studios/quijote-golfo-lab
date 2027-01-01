import os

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


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if os.getenv("PHASE0_TEST_CUDA") == "1" else [])
)
def test_copy_mass_is_ordered_for_duplicates(device):
    from phase0.picaro import OrderedCopyMass

    gen = torch.Generator().manual_seed(19)
    keys = torch.randint(0, 7, (2, 256), generator=gen).to(device)
    index = keys[:, None, :].expand(-1, 32, -1)
    values = torch.rand(index.shape, generator=gen).to(device)
    base = torch.rand(2, 32, 8, generator=gen).to(device)
    ref = base.double().scatter_add_(-1, index, values.double()).float()
    with OrderedCopyMass():
        x = base.clone().scatter_add_(-1, index, values)
        y = base.clone().scatter_add_(-1, index, values)
        assert torch.equal(x, y)
        torch.testing.assert_close(x, ref, rtol=1e-6, atol=1e-6)
        phrase = base[0, 0].clone().scatter_add_(0, keys[0], values[0, 0])
        torch.testing.assert_close(phrase, ref[0, 0], rtol=1e-6, atol=1e-6)
