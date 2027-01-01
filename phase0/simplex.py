"""Calibrate mixtures from target likelihoods and per-expert DFA normalizers."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .grids import SOFT, Params
from .meta_mixer import SoftBayesMetaMixer

TINY = torch.finfo(torch.float32).tiny


@dataclass
class Evidence:
    ids: Tensor
    observed: Tensor
    legal: Tensor
    weights: Tensor

    def likelihood(self, params: Params) -> Tensor:
        mixer = SoftBayesMetaMixer(**params)
        w = mixer.weights(self.ids, self.observed)
        total = (w * self.legal).sum(-1)
        p = (w * self.observed).sum(-1)
        return torch.where(total > 0, p / total.clamp_min(TINY), self.observed[..., 0])

    def loss(self, params: Params) -> float:
        return float(
            (-self.likelihood(params).clamp_min(TINY).log2() * self.weights).sum()
        )

    def em(self) -> Tensor:
        """Weighted static likelihood before the final DFA renormalization."""
        x = self.observed.double()
        w = self.weights.double()
        w = w / w.sum()
        pi = x.new_full((x.size(-1),), 1 / x.size(-1))
        for _ in range(200):
            joint = x * pi
            resp = joint / joint.sum(-1, keepdim=True).clamp_min(TINY)
            pi = (w.unsqueeze(-1) * resp).sum((0, 1))
            pi = pi / pi.sum()
        return pi

    def optimize(self) -> tuple[Params, dict]:
        pi = self.em().tolist()
        scores = [self.loss({**p, "prior": pi}) for p in SOFT]
        best = min(range(len(scores)), key=scores.__getitem__)
        opts = SOFT[best]
        loss = scores[best]
        trace = {"em": pi, "grid": scores, "elimination": []}
        for step in (0.5, 0.2, 0.08):
            for i in range(len(pi)):
                for multiplier in (1 - step, 1 + step):
                    trial = pi.copy()
                    trial[i] = max(trial[i], 1e-5) * multiplier
                    trial = [v / sum(trial) for v in trial]
                    value = self.loss({**opts, "prior": trial})
                    if value < loss:
                        pi, loss = trial, value
        while True:
            candidates = []
            for i, p in enumerate(pi):
                if not p or p >= 1:
                    continue
                trial = pi.copy()
                trial[i] = 0.0
                trial = [v / sum(trial) for v in trial]
                candidates.append((self.loss({**opts, "prior": trial}), i, trial))
            if not candidates or min(candidates)[0] - loss >= 0.00005:
                break
            loss, i, pi = min(candidates)
            trace["elimination"].append([i, loss])
        return {**opts, "prior": pi}, trace


def solo_blends(
    base: Tensor, targets: Tensor, legal: Tensor, weights: Tensor
) -> tuple[Tensor, Tensor]:
    """Bounded 1-D search, one independent blend for each parameter setting."""

    def loss(w: Tensor) -> Tensor:
        p = (base + w * (targets - base)) / (1 + w * (legal - 1))
        return (-p.clamp_min(TINY).log2() * weights).sum(dim=(-2, -1))

    low = targets.new_zeros((len(targets), 1, 1))
    high = low + 0.8
    for _ in range(28):
        a, b = (2 * low + high) / 3, (low + 2 * high) / 3
        left = (loss(a) < loss(b))[:, None, None]
        low, high = torch.where(left, low, a), torch.where(left, b, high)
    trials = torch.stack([low * 0, (low + high) / 2, high * 0 + 0.8])
    values = torch.stack([loss(w) for w in trials])
    val, idx = values.min(0)
    return val, trials.squeeze(-1).squeeze(-1).gather(0, idx[None])[0]
