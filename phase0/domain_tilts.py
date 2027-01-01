"""Bayesian averaging of normalized neural readers over temperature and domain."""

import torch
from torch import Tensor, nn


class DomainTilts(nn.Module):
    def __init__(
        self,
        vocab: int,
        scales: tuple[float, ...] = (0.98, 1.0, 1.02),
        power: float = 0.4,
    ) -> None:
        super().__init__()
        if not scales or min(scales) <= 0 or not 0 < power <= 1:
            raise ValueError("Invalid temperature scales or posterior power")
        self.scales = scales
        self.power = power
        self.register_buffer("tilts", torch.zeros(9, vocab))

    def forward(self, ids: Tensor, base: Tensor) -> Tensor:
        """Row t predicts x[t+1]. The newest evidence is x[t] scored at t-1."""
        ratio = self.tilts.float().exp()
        base = base.float()
        target = ids[:, 1:, None]
        evidence = []
        normalizers = []
        for beta in self.scales:
            p = base.pow(beta)
            z = (p @ ratio.T).clamp_min(1e-30)
            normalizers.append(z)
            likelihood = p[:, :-1].gather(-1, target) * ratio.T[ids[:, 1:]]
            evidence.append((likelihood / z[:, :-1]).clamp_min(1e-30).log())
        increments = torch.cat(evidence, -1)
        state = base.new_zeros(len(ids), 9 * len(self.scales))
        history = [state]
        for t, delta in enumerate(increments.unbind(1), 1):
            state = (state + delta).masked_fill(ids[:, t, None] == 1, 0)
            history.append(state)
        weights = (self.power * torch.stack(history, 1)).softmax(-1)
        out = torch.zeros_like(base)
        for beta, z, w in zip(
            self.scales, normalizers, weights.split(9, -1), strict=True
        ):
            out.addcmul_(base.pow(beta), (w / z) @ ratio)
        return out / out.sum(-1, keepdim=True)
