"""Training-only high-register RHO reference for the Phase 0 FM index."""

from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from train.dist_align import Alignment


class Rows(Protocol):
    def read(self, start: int, size: int, length: int) -> np.ndarray: ...


class Query(Protocol):
    def query_batch(
        self, input_ids: Tensor, base_probs: Tensor, *, max_order: int
    ) -> Tensor: ...


class Index(Protocol):
    def for_block(self, block: int, *, epoch: int) -> Query: ...


def high_register(
    rows: Rows, alignment: Alignment, start: int, stop: int
) -> np.ndarray:
    """Pack selected documents in order, inserting EOS at truncated row ends."""
    parts = []
    for lo in range(start, stop, 1024):
        hi = min(stop, lo + 1024)
        tokens = rows.read(lo, hi - lo, 1000)
        first, last = alignment.offsets[[lo, hi]]
        ends = alignment.ends[first:last].astype(np.int32)
        lengths = np.diff(ends, prepend=0)
        heads = alignment.offsets[lo:hi] - first
        lengths[heads] = ends[heads]
        selected = (alignment.p_wiki[first:last] > 0.5) | (
            alignment.p_gaz[first:last] > 0.5
        )
        keep = np.repeat(selected, lengths).reshape(tokens.shape)
        extra = keep[:, -1] & (tokens[:, -1] != 1)
        packed = np.column_stack((tokens, np.ones(len(tokens), dtype=np.int64)))
        parts.append(packed[np.column_stack((keep, extra))].astype(np.uint16))
    return np.concatenate(parts)


class PrefixReference:
    def __init__(self, index: Index, nrows: int, vocab: int = 16384):
        if not nrows or nrows % 20:
            raise ValueError("Expected 20 equal blocks")
        self.index = index
        self.span = nrows // 20
        self.vocab = vocab

    @classmethod
    def build(cls, rows: Rows, alignment: Alignment) -> "PrefixReference":
        from phase0.fm_index import HybridFMIndex, WaveletFMIndex

        span = len(alignment) // 20
        blocks = [
            high_register(rows, alignment, i * span, (i + 1) * span) for i in range(20)
        ]

        def build(tokens: np.ndarray):
            return WaveletFMIndex.build_from_tokens(
                tokens.reshape(1, -1) if tokens.size else np.empty((0, 1), np.uint16)
            )

        shards = [build(tokens) for tokens in blocks]
        index = HybridFMIndex(build(np.concatenate(blocks)), shards)
        return cls(index, len(alignment))

    @torch.no_grad()
    def __call__(self, start: int, x: Tensor, y: Tensor) -> Tensor:
        # A uniform backoff also keeps the first block independent of future rows.
        result = []
        prior = torch.full((self.vocab,), 1 / self.vocab, device=x.device)
        i = 0
        while i < len(x):
            group, offset = divmod(start + i, self.span)
            epoch, block = divmod(group, 20)
            sl = slice(i, i + self.span - offset)
            query = self.index.for_block(block, epoch=epoch + 1)
            base = prior.expand(*x[sl].shape, -1)
            probabilities = query.query_batch(x[sl], base, max_order=8)
            result.append(
                -probabilities.gather(-1, y[sl].unsqueeze(-1)).squeeze(-1).log()
            )
            i += len(x[sl])
        return torch.cat(result)
