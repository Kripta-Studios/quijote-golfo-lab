"""Sequential post-training on frozen readouts from the first training shard."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from train.rows import ParquetRows

from .corpus import TRAIN
from .dt_clda import DTCLDA
from .eg_clr import EGCLRV2, Candidates, Reranker
from .wrapper import Phase0CausalLMWrapper


class TrainSlice:
    """Consecutive shard-zero rows, without epoch wrap or arbitrary input paths."""

    def __init__(self, start: int, rows: int = 4000, length: int = 1000) -> None:
        if start < 0 or rows < 1 or start + rows > 500_000:
            raise ValueError("Slice outside training shard zero")
        self.tokens = torch.from_numpy(ParquetRows(TRAIN).read(start, rows, length))

    def documents(self, row: int, device: torch.device) -> Iterator[Tensor]:
        ids = self.tokens[row : row + 1, :-1]
        cuts = [0, *(ids[0, 1:].eq(1).nonzero().flatten() + 1).tolist(), ids.size(1)]
        for left, right in pairwise(cuts):
            yield ids[:, left:right].to(device)

    @torch.no_grad()
    def fit_center(self, wrapper: Phase0CausalLMWrapper) -> None:
        """Estimate mu from a training prefix when no v2 whitening fit is supplied."""
        if wrapper.dt_clda is None:
            raise ValueError("Enable DT-CLDA before fitting its center")
        total = torch.zeros_like(wrapper.dt_clda.mu, dtype=torch.float64)
        for _, hidden, _, _ in self.delta_batches(wrapper):
            total.add_(hidden.sum((0, 1), dtype=torch.float64))
        wrapper.dt_clda.mu.copy_(total / self.tokens[:, :-1].numel())

    def delta_batches(
        self, wrapper: Phase0CausalLMWrapper
    ) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
        """One optimizer step per row. Reset the frozen backbone at each EOS."""
        for row, tokens in enumerate(self.tokens):
            ids = tokens[None].to(wrapper.device)
            parts = [
                wrapper.delta_inputs(doc)[:2]
                for doc in self.documents(row, wrapper.device)
            ]
            h, z = zip(*parts, strict=True)
            yield ids[:, :-1], torch.cat(h, 1), torch.cat(z, 1), ids[:, 1:]

    def candidate_batches(
        self, wrapper: Phase0CausalLMWrapper
    ) -> Callable[[list[int]], tuple[Candidates, Tensor]]:
        """Cache each frozen feature row once on the host for all four folds."""
        if wrapper.eg_clr is None:
            raise ValueError("Enable EG-CLR before feature extraction")
        cache: dict[int, Candidates] = {}

        def features(row: int) -> Candidates:
            if row not in cache:
                parts = []
                for doc in self.documents(row, wrapper.device):
                    _, _, data = wrapper.readout(doc)
                    assert data is not None
                    parts.append(data)
                cache[row] = Candidates(
                    *(
                        torch.cat([getattr(d, key) for d in parts], 1).cpu()
                        for key in ("ids", "scores", "features")
                    )
                )
            return cache[row]

        def batch(rows: list[int]) -> tuple[Candidates, Tensor]:
            parts = [features(row) for row in rows]
            data = Candidates(
                *(
                    torch.cat([getattr(d, key) for d in parts]).to(wrapper.device)
                    for key in ("ids", "scores", "features")
                )
            )
            return data, self.tokens[rows, 1:].to(wrapper.device)

        return batch


@dataclass
class Audit:
    steps: int = 0
    flops: int = 0
    tokens: int = 0

    def record(self, counter: FlopCounterMode, tokens: int, budget: int) -> None:
        self.flops += counter.get_total_flops()
        self.tokens += tokens
        self.steps += 1
        if self.flops > budget:
            raise RuntimeError("Training FLOP budget exceeded")


def train_dt_clda(
    model: DTCLDA,
    batches: Iterable[tuple[Tensor, Tensor, Tensor, Tensor]],
    *,
    lr: float = 1e-3,
    budget: int = 110_000_000_000_000,
) -> Audit:
    """Consume sequential (input IDs, frozen hidden states, logits, next IDs)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    audit = Audit()
    for ids, h, z, target in batches:
        optimizer.zero_grad(set_to_none=True)
        with FlopCounterMode(display=False) as counter:
            logits, _ = model(ids, h.detach(), z.detach())
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
            loss.backward()
        audit.record(counter, target.numel(), budget)
        optimizer.step()
    return audit


@dataclass
class FoldAudit(Audit):
    splits: list[tuple[list[int], range]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)


def conditional_loss(
    model: Reranker, data: Candidates, target: Tensor
) -> tuple[Tensor, Tensor]:
    scores = data.scores.detach() + model(data.features.detach())
    hit = data.ids == target[..., None]
    return -(scores.log_softmax(-1) * hit).sum(), hit.sum()


def train_eg_clr(
    model: EGCLRV2,
    batch: Callable[[list[int]], tuple[Candidates, Tensor]],
    *,
    rows: int = 4000,
    batch_size: int = 2,
    lr: float = 3e-4,
    budget: int = 1_200_000_000_000_000,
) -> FoldAudit:
    """One epoch per independent fold. Score conditional NLL only on its excluded block."""
    if len(model.models) != 4 or rows < 4 or batch_size < 1:
        raise ValueError("Four fresh rerankers and at least four rows required")
    audit = FoldAudit()
    for i, net in enumerate(model.models):
        lo, hi = i * rows // 4, (i + 1) * rows // 4
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
        trained = [*range(lo), *range(hi, rows)]
        for left in range(0, len(trained), batch_size):
            data, y = batch(trained[left : left + batch_size])
            optimizer.zero_grad(set_to_none=True)
            with FlopCounterMode(display=False) as counter:
                loss, n = conditional_loss(net, data, y)
                (loss / n.clamp_min(1)).backward()
            audit.record(counter, y.numel(), budget)
            optimizer.step()
        total = hits = 0.0
        with torch.no_grad():
            for left in range(lo, hi, batch_size):
                loss, n = conditional_loss(
                    net, *batch(list(range(left, min(left + batch_size, hi))))
                )
                total += loss.item()
                hits += n.item()
        if not hits:
            raise ValueError("Validation fold contains no top-K targets")
        audit.splits.append((trained, range(lo, hi)))
        audit.losses.append(total / hits)
    return audit
