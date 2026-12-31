"""Training-only whitening and document-local continuous neural cache."""

from collections.abc import Iterable
from itertools import chain

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .causal_dawg import document_mask


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
@torch.autocast("cuda", enabled=False)
def estimate_whitening_matrix(batches: Iterable[Tensor]) -> tuple[Tensor, Tensor]:
    """Stream training states [...,d] once. Return the mean and symmetric inverse root."""
    stream = iter(batches)
    first = next(stream, None)
    if first is None or first.numel() == 0:
        raise ValueError("Expected nonempty training states")
    d = first.size(-1)
    shift = first.reshape(-1, d).float().mean(0)
    total = shift.new_zeros(d)
    gram = shift.new_zeros(d, d)
    cubic = shift.new_zeros(d)
    fourth = shift.new_zeros(())
    n = 0
    for batch in chain((first,), stream):
        x = batch.reshape(-1, d).float() - shift
        norm2 = x.square().sum(-1)
        n += len(x)
        total.add_(x.sum(0))
        gram.addmm_(x.T, x)
        cubic.addmv_(x.T, norm2)
        fourth.add_(norm2.dot(norm2))

    # Recover E[||x - E[x]||^4] without retaining rows or taking a second pass.
    mean = total / n
    gram.div_(n)
    m2 = mean.dot(mean)
    fourth = (
        fourth / n
        - 4 * mean.dot(cubic / n)
        + 4 * mean.dot(gram @ mean)
        + 2 * gram.trace() * m2
        - 3 * m2.square()
    )
    cov = gram - torch.outer(mean, mean)
    target = cov.trace() / d
    centered = cov.clone()
    centered.diagonal().sub_(target)
    tiny = torch.finfo(torch.float32).tiny
    shrinkage = (fourth - cov.square().sum()) / (n * centered.square().sum()).clamp_min(
        tiny
    )
    cov.sub_(centered * shrinkage.clamp(0, 1))
    cov.diagonal().add_(target * 0.01)
    values, vectors = torch.linalg.eigh(cov)
    wh = (vectors * values.clamp_min(tiny).rsqrt()) @ vectors.T
    return shift + mean, wh


class NeuralCache(nn.Module):
    def __init__(
        self, theta_c: float = 12.0, lambda_rec: float = 0.5, kappa_c: float = 64.0
    ):
        super().__init__()
        if kappa_c <= 0:
            raise ValueError("Expected kappa_c > 0")
        self.theta_c = theta_c
        self.lambda_rec = lambda_rec
        self.kappa_c = kappa_c

    @torch.no_grad()
    @torch.autocast("cpu", enabled=False)
    @torch.autocast("cuda", enabled=False)
    def forward(
        self,
        ids: Tensor,
        hidden: Tensor,
        base_probs: Tensor,
        mu: Tensor,
        W_wh: Tensor,
        *,
        inplace: bool = False,
    ) -> Tensor:
        """Return [B,T,V] probabilities, using the base alone at each reset."""
        out = (
            base_probs.float()
            if inplace
            else torch.empty_like(base_probs, dtype=torch.float)
        )
        pos = torch.arange(ids.size(1), device=ids.device, dtype=torch.float)
        age = (pos[:, None] - pos).clamp_min_(0).log1p_().mul_(-self.lambda_rec)
        for start in range(0, len(ids), 2):
            rows = slice(start, start + 2)
            h = F.normalize((hidden[rows].float() - mu.float()) @ W_wh.float(), dim=-1)
            self._predict(ids[rows].long(), h, age, base_probs[rows], out[rows])
        return out

    def _predict(
        self, ids: Tensor, h: Tensor, age: Tensor, base: Tensor, out: Tensor
    ) -> None:
        mask = document_mask(ids)
        n = mask.sum(-1, keepdim=True, dtype=torch.float)
        gate = n / (n + self.kappa_c)
        scores = torch.baddbmm(age, h, h.transpose(1, 2), alpha=self.theta_c)
        scores.masked_fill_(~mask, torch.finfo(torch.float).min)
        attention = scores.softmax(-1).mul_(gate)
        del scores

        # Equal keys receive identical sums, avoiding unordered FP32 atomic adds.
        keys = ids.roll(-1, dims=1)
        matches = keys[:, :, None] == keys[:, None, :]
        mass = torch.bmm(attention, matches.float())
        index = keys[:, None, :].expand_as(mass)
        torch.mul(base, 1 - gate, out=out)
        out.scatter_(2, index, mass.add_(out.gather(2, index)))
