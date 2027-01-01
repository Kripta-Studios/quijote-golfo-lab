"""Document-local Smith-Waterman copy with bounded suffix paths."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .causal_dawg import document_mask


class Matches(NamedTuple):
    max_align_score: Tensor
    match_count: Tensor
    recency: Tensor


class GBMC(nn.Module):
    def __init__(
        self, vocab: int, band: int = 12, window: int = 1000, gap: float = 1.5
    ) -> None:
        super().__init__()
        if not 1 <= band <= window <= 1000 or gap <= 0:
            raise ValueError("Invalid alignment band, window or gap")
        self.band, self.window, self.gap = band, window, gap
        self.register_buffer("canon_id", torch.arange(vocab))
        self.register_buffer("stem4_id", torch.arange(vocab))

    def build_tables(self, tokenizer: Path) -> None:
        from .corpus import token_bytes
        from .fm_index import canonical_map

        stems: dict[str, int] = {}
        mapping = list(range(len(self.stem4_id)))
        for i, raw in enumerate(token_bytes(tokenizer)):
            word = raw.decode("utf8", "surrogateescape").lower().lstrip()
            if len(word) >= 4 and word[:4].isalpha():
                mapping[i] = stems.setdefault(word[:4], i)
        self.canon_id.copy_(torch.from_numpy(canonical_map(tokenizer)))
        self.stem4_id.copy_(torch.tensor(mapping))

    @torch.no_grad()
    def query_sparse(self, ids: Tensor) -> tuple[Tensor, Tensor, Matches]:
        """Return continuation IDs, first-slot mass and diagnostics. Empty rows abstain."""
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device)
        lag = pos[:, None] - pos
        valid = document_mask(ids) & (lag <= self.window)

        def equal(x: Tensor) -> Tensor:
            return x[:, :, None] == x[:, None, :]

        reward = torch.where(
            equal(ids),
            3.0,
            torch.where(
                equal(self.canon_id[ids]),
                2.0,
                torch.where(equal(self.stem4_id[ids]), 1.0, -2.0),
            ),
        )
        # Every endpoint starts its own local band. W edit steps bound both
        # suffix span and diagonal displacement. Only matched ends can vote.
        hit = (reward > 0) & valid
        score = reward.clamp_min(0).masked_fill_(~valid, 0)
        end = score.clone()
        gap = torch.empty_like(score[:, 1:, 1:])
        for step in range(1, min(self.band, t)):
            active = end[:, 1:, 1:]
            torch.add(reward[:, 1:, 1:], score[:, :-1, :-1], out=active)
            if step + 1 == min(self.band, t):
                break
            torch.maximum(score[:, :-1, 1:], score[:, 1:, :-1], out=gap)
            torch.maximum(active, gap.sub_(self.gap), out=active)
            active.clamp_min_(0).mul_(valid[:, 1:, 1:])
            score, end = end, score
        end.masked_fill_(~hit, 0)
        decay = (-lag.clamp_min(0).float() / 256).exp()
        stats = Matches(end.amax(-1), hit.sum(-1), (hit * decay).amax(-1))

        # Canonical first slots keep duplicate continuations together. Use
        # fixed-point weights so all FP32 sums of <=1000 votes are exact.
        keys = ids.roll(-1, 1)
        first = ids.new_full((b, len(self.canon_id)), t)
        first.scatter_reduce_(1, keys, pos.expand_as(ids), "amin")
        slots = first.gather(1, keys)[:, None, :].expand_as(end)
        votes = (
            end.square() * decay * (16000 / (3 * self.band) ** 2)
        ).round().clamp_min_(1) * hit
        mass = torch.zeros_like(end).scatter_add_(2, slots, votes)
        mass /= mass.sum(-1, keepdim=True).clamp_min_(1)
        return keys, mass, stats

    @torch.no_grad()
    def forward(self, ids: Tensor, base: Tensor) -> tuple[Tensor, Matches]:
        keys, mass, stats = self.query_sparse(ids)
        out = torch.where(stats.match_count[..., None] > 0, 0.0, base.float())
        out.scatter_add_(2, keys[:, None, :].expand_as(mass), mass)
        return out, stats
