"""Candidate-local competitive reranking with an untouched vocabulary tail."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class Candidates:
    ids: Tensor
    scores: Tensor
    features: Tensor

    def __getitem__(self, rows: slice | list[int]) -> "Candidates":
        return Candidates(self.ids[rows], self.scores[rows], self.features[rows])


def repetition(ids: Tensor, selected: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Find each candidate's latest occurrence through the current input."""
    t = ids.size(1)
    pos = torch.arange(t, device=ids.device).expand_as(ids)
    start = pos.masked_fill(ids != 1, 0).cummax(1).values
    keys = (ids * (t + 1) + pos).sort(1).values
    queries = selected * (t + 1) + pos[..., None]
    index = torch.searchsorted(keys, queries.flatten(1), right=True) - 1
    last = keys.gather(1, index.clamp_min(0)).view_as(selected) - selected * (t + 1)
    seen = (last >= start[..., None]) & (last <= pos[..., None])
    distance = pos[..., None] - last
    return (
        seen.float(),
        torch.exp(-distance.clamp_min(0).float() / 32) * seen,
        (pos - start).float().log1p(),
    )


def candidates(
    ids: Tensor,
    log_mix: Tensor,
    sources: dict[str, Tensor],
    k: int = 48,
    gate: Tensor | None = None,
    alignment: Tensor | None = None,
) -> Candidates:
    """Encode nine log scores losslessly via five levels and four differences."""
    k = min(k, log_mix.size(-1))
    # Stable descending sort retains ascending token ID for ties at the cutoff.
    top = torch.cat(
        [
            part.argsort(dim=-1, descending=True, stable=True)[..., :k].contiguous()
            for part in log_mix.split(64, 1)
        ],
        1,
    )
    scores = log_mix.gather(-1, top)
    p = sources["neural"]

    def level(name: str) -> Tensor:
        return sources.get(name, p).gather(-1, top).clamp_min(1e-30).log()

    neural = level("neural")
    channels = [neural, level("long"), level("dt"), level("dawg"), level("domain")]
    channels.extend(
        level(name) - neural for name in ("short", "canon", "morph", "gbmc")
    )
    seen, recency, position = repetition(ids, top)
    entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
    peaks = p.topk(2).values
    zero = torch.zeros_like(position)
    context = (
        entropy,
        peaks[..., 0] - peaks[..., 1],
        position,
        zero if gate is None else gate,
        zero if alignment is None else alignment,
    )
    channels.extend(value[..., None].expand_as(scores) for value in context)
    rank = torch.arange(k, device=ids.device, dtype=torch.float32) / k
    channels.extend((seen, recency, scores, rank.expand_as(scores)))
    return Candidates(top, scores, torch.stack(channels, -1))


class Competition(nn.Module):
    """Four heads, each restricted to the candidate axis of a single position."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.project = nn.Linear(64, 64)
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)
        )

    def forward(self, x: Tensor) -> Tensor:
        n, k, _ = x.shape
        q, kvec, v = (
            self.qkv(self.norm(x)).view(n, k, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
        )
        attn = ((q @ kvec.mT) * 0.25).softmax(-1)
        x = x + self.project((attn @ v).transpose(1, 2).reshape_as(x))
        return x + self.ff(x)


class Reranker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(18, 64), Competition(), Competition(), nn.LayerNorm(64)
        )
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: Tensor) -> Tensor:
        flat = features.flatten(0, 1)
        delta = torch.cat([self.output(self.encoder(x)) for x in flat.split(128)])
        return delta.view(features.shape[:-1])


class EGCLRV2(nn.Module):
    def __init__(self, k: int = 48, folds: int = 1) -> None:
        super().__init__()
        if k < 1 or folds not in (1, 4):
            raise ValueError("Expected positive K and one model or four folds")
        self.k = k
        self.models = nn.ModuleList(Reranker() for _ in range(folds))

    def forward(self, log_mix: Tensor, data: Candidates) -> Tensor:
        delta = torch.stack([model(data.features) for model in self.models]).mean(0)
        modified = data.scores + delta
        shift = modified.logsumexp(-1, keepdim=True) - data.scores.logsumexp(
            -1, keepdim=True
        )
        return log_mix.scatter(-1, data.ids, modified - shift)
