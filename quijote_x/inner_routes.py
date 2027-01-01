"""Deterministic route-major inference. All routes share a single batched readout."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def route_count(mode: str | None) -> int:
    if mode is None:
        return 1
    if mode == "inner3":
        return 3
    if mode == "inner6":
        return 6
    raise ValueError("Expected inner3, inner6 or None")


def select_routes(
    logits: Tensor, scores: Tensor, bias: Tensor, k: int, mode: str, null: int
) -> tuple[Tensor, Tensor]:
    """Rank by adjusted affinity, measure the margin in raw router logits.

    Pad shorter routes with zero-weight nulls so one expert call serves all routes.
    """
    n = route_count(mode)
    width = k + (2 if n == 6 else 0)
    if k < 2 or max(k + 1, width) > scores.size(-1):
        raise ValueError("Inner routing requires K >= 2 and enough spare experts")
    ranked = (scores + bias).unflatten(0, (n, -1))
    choices = []
    weights = []
    for route, row in enumerate(ranked):
        size = (k, k, k, k + 1, k + 2, k - 1)[route]
        if route in (1, 2):
            top = row.topk(k + 1).indices
            last = top[:, k:]
            if route == 2:
                pair = top[:, k - 1 :]
                a, b = logits.unflatten(0, (n, -1))[route].gather(1, pair).split(1, 1)
                last = torch.where(a - b < 0.5, last, pair[:, :1])
            ids = torch.cat((top[:, : k - 1], last), 1)
        else:
            ids = row.topk(size).indices
        raw = scores.unflatten(0, (n, -1))[route].gather(1, ids)
        weights.append(F.pad(F.normalize(raw, p=1, dim=1), (0, width - size)))
        choices.append(F.pad(ids, (0, width - size), value=null))
    return torch.cat(choices), torch.cat(weights)


def mix_log_probs(routes: Tensor) -> Tensor:
    """Inner3 uses the normalized first three weights of Inner6."""
    count = len(routes)
    total = routes[0].float().log_softmax(-1) + math.log(5 / (count + 4))
    for logits in routes[1:]:
        term = logits.float().log_softmax(-1) - math.log(count + 4)
        total = torch.logaddexp(total, term)
    return total
