"""Causal suffix counts within each document, backed off to a neural distribution."""

import torch
from torch import Tensor, nn


def document_mask(ids: Tensor) -> Tensor:
    docs = (ids == 1).cumsum(1)
    return (docs[:, :, None] == docs[:, None, :]).tril_(-1)


def suffix_lengths(ids: Tensor, mask: Tensor | None = None) -> Tensor:
    """Length of the common suffix ending at (t,i), or zero outside the document."""
    if mask is None:
        mask = document_mask(ids)
    lengths = ((ids[:, :, None] == ids[:, None, :]) & mask).short()
    for step in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        if step >= ids.size(1):
            break
        right = lengths[:, step:, step:]
        left = lengths[:, :-step, :-step]
        right.add_(left * (right == step))
    return lengths


class CausalDAWG(nn.Module):
    def __init__(self, discount: float = 0.75, theta: float = 10.0, min_order: int = 1):
        super().__init__()
        if not (0 <= discount <= 1 and theta > 0):
            raise ValueError("Expected discount in [0,1] and theta > 0")
        self.discount = discount
        self.theta = theta
        if min_order < 1:
            raise ValueError("Expected positive suffix length")
        self.orders = tuple(o for o in (1, 2, 3, 4, 6, 10, 16, 24) if o >= min_order)

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    def forward(
        self, ids: Tensor, base_probs: Tensor, *, inplace: bool = False
    ) -> Tensor:
        """Return [B,T,V] probabilities. Only overwrite FP32 input when requested."""
        out = (
            base_probs.float()
            if inplace
            else torch.empty_like(base_probs, dtype=torch.float)
        )
        for start in range(0, len(ids), 2):
            rows = slice(start, start + 2)
            self._predict(ids[rows].long(), base_probs[rows], out[rows])
        return out

    def _predict(self, ids: Tensor, base: Tensor, out: Tensor) -> None:
        batch, size, vocab = base.shape
        mask = document_mask(ids)
        lengths = suffix_lengths(ids, mask)

        # A token's first position is its only active slot. The final key is masked.
        keys = ids.roll(-1, dims=1)
        first = ids.new_full((batch, vocab), size)
        positions = torch.arange(size, device=ids.device).expand_as(ids)
        first.scatter_reduce_(1, keys, positions, "amin")
        local = first.gather(1, keys)[:, None, :].expand_as(lengths)

        scale = out.new_ones((batch, size, 1))
        mass = out.new_zeros(lengths.shape)
        counts = torch.empty_like(mass)
        for order in self.orders:
            active = lengths >= order
            counts.zero_().scatter_add_(2, local, active.float())
            total = counts.sum(-1, keepdim=True).add_(self.theta)
            types = (counts > 0).sum(-1, keepdim=True, dtype=torch.float)
            backoff = types.mul_(self.discount).add_(self.theta).div_(total)
            scale.mul_(backoff)
            mass.mul_(backoff).addcdiv_(counts.sub_(self.discount).clamp_min_(0), total)

        torch.mul(base, scale, out=out)
        out.scatter_add_(2, keys[:, None, :].expand_as(mass), mass)
