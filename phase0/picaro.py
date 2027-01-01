"""Bound Pícaro v6 inference workspace without editing the downloaded checkpoint."""

from types import MethodType

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class OrderedCopyMass(TorchFunctionMode):
    """Reduce duplicate Pícaro pointer and phrase contributions in a fixed order."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is Tensor.scatter_add_ and args[0].is_floating_point():
            dest, dim, index, values = args
            if dest.ndim == 3 and dim == -1 and index.stride(1) == 0:
                # The pointer projects one common list of source IDs for every t.
                keys = index[:, 0]
                same = keys[:, :, None] == keys[:, None, :]
                mass = values @ same.to(values.dtype)
                return dest.scatter_(dim, index, dest.gather(dim, index) + mass)
            if dest.ndim == 1 and dim == 0 and index.numel():
                sorted_ids, order = index.sort(stable=True)
                keys, counts = sorted_ids.unique_consecutive(return_counts=True)
                mass = torch.segment_reduce(values[order], "sum", lengths=counts)
                return dest.index_copy_(0, keys, dest[keys] + mass)
        return func(*args, **(kwargs or {}))


def route_moe(
    self: nn.Module, z: Tensor, tok_bal_w: Tensor | None, use_grouped_mm: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack selected tokens into fixed 64-row GEMMs instead of copying a matrix per token."""
    x = z.flatten(0, 1).float()
    k = self.moe_topk
    scores = F.linear(x, self.router.weight.float())
    indices = (scores + self.router_bias.float()).topk(k, dim=-1).indices
    gates = scores.gather(-1, indices).sigmoid()
    gates = gates / gates.sum(-1, keepdim=True).clamp_min(1e-6)
    flat = indices.flatten()
    loads = flat.new_zeros(self.moe_experts)
    loads.scatter_add_(0, flat, torch.ones_like(flat))
    size = 64
    tiles = (loads + size - 1) // size
    offsets = tiles.cumsum(0) - tiles
    starts = loads.cumsum(0) - loads
    count = flat.numel() // size + self.moe_experts
    order = flat.argsort(stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(0, order, torch.arange(order.numel(), device=x.device))
    slots = (size * offsets - starts)[flat] + ranks
    inputs = x.new_zeros(count * size, x.size(1))
    inputs.index_copy_(
        0, slots, x.index_select(0, torch.arange(flat.numel(), device=x.device) // k)
    )
    experts = torch.searchsorted(
        tiles.cumsum(0), torch.arange(count, device=x.device), right=True
    ).clamp_max_(self.moe_experts - 1)
    up = torch.bmm(
        inputs.view(count, size, -1), self.w_up.index_select(0, experts).float().mT
    )
    y = torch.bmm(
        self._apply_moe_act(up), self.w_down.index_select(0, experts).float().mT
    )
    routed = y.flatten(0, 1).index_select(0, slots).view(len(x), k, -1)
    out = (routed * gates[..., None]).sum(1).to(z.dtype)
    balance = (
        scores.softmax(-1).mean(0) * (self.moe_experts * loads.float() / flat.numel())
    ).sum()
    return out.view_as(z), balance, loads.float()


def pack_experts(model: nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_route_moe"):
            module._route_moe = MethodType(route_moe, module)
