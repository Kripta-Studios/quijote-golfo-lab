"""Causal FM views for neural co-training and high-register RHO weighting."""

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor

from phase0.bpe_product_dfa import BPEProductDFA
from phase0.fm_index import HybridFMIndex, WaveletFMIndex
from train.dist_align import Alignment
from train.rows import WIDTH


def load_dfa(path: Path) -> BPEProductDFA:
    dfa = BPEProductDFA()
    dfa.load_state_dict(load_file(path))
    return dfa


class Rows(Protocol):
    def __len__(self) -> int: ...

    def read(self, start: int, size: int, length: int) -> np.ndarray: ...


class Query(Protocol):
    def query_batch(
        self, input_ids: Tensor, base_probs: Tensor, *, max_order: int
    ) -> Tensor: ...


class Index(Protocol):
    def for_block(self, block: int, *, epoch: int) -> Query: ...


def _span(nrows: int) -> int:
    if nrows <= 0 or nrows % 20:
        raise ValueError("Expected 20 equal blocks")
    return nrows // 20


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
        self.index = index
        self.span = _span(nrows)
        self.vocab = vocab

    @classmethod
    def raw(cls, rows: Rows, phase0_dir: Path) -> "PrefixReference":
        nrows = len(rows)
        span = _span(nrows)
        directory = phase0_dir / f"blocks_raw_{nrows}"
        path = phase0_dir / f"fm_raw_{nrows}.safetensors"
        full = WaveletFMIndex.from_pretrained(path) if path.exists() else None
        if full is not None and int(full.cumulative[-1]) != nrows * (WIDTH + 1):
            raise ValueError("Raw FM index does not match the training prefix")
        shards = []
        for i in range(20):
            path = directory / f"block_{i:02d}.safetensors"
            if path.exists():
                shard = WaveletFMIndex.from_pretrained(path)
                if int(shard.cumulative[-1]) != span * (WIDTH + 1):
                    raise ValueError("Raw FM block does not match the training prefix")
            else:
                shard = WaveletFMIndex.build_from_tokens(
                    rows.read(i * span, span, WIDTH - 1)
                )
            shards.append(shard)
        return cls(HybridFMIndex(full, shards), nrows)

    @classmethod
    def build(cls, rows: Rows, alignment: Alignment) -> "PrefixReference":
        span = _span(len(alignment))
        shards = []
        for i in range(20):
            tokens = high_register(rows, alignment, i * span, (i + 1) * span)
            data = tokens.reshape(1, -1) if tokens.size else np.empty((0, 1), np.uint16)
            shards.append(WaveletFMIndex.build_from_tokens(data))
        return cls(HybridFMIndex(None, shards), len(alignment))

    def _blocks(self, start: int, size: int) -> Iterator[tuple[slice, Query]]:
        i = 0
        while i < size:
            group, offset = divmod(start + i, self.span)
            epoch, block = divmod(group, 20)
            end = min(size, i + self.span - offset)
            yield slice(i, end), self.index.for_block(block, epoch=epoch + 1)
            i = end

    def mix(self, start: int, x: Tensor, y: Tensor, logits: Tensor) -> Tensor:
        """Use neural probabilities for FM backoff and reapply the DFA after mixing."""
        result = []
        for sl, query in self._blocks(start, len(x)):
            base = logits[sl].float().softmax(-1)
            probs = query.query_batch(x[sl], base, max_order=8)
            probs = probs.masked_fill(logits[sl].isneginf(), 0)
            target = probs.gather(-1, y[sl].unsqueeze(-1)).squeeze(-1)
            result.append(probs.sum(-1).log() - target.clamp_min(1e-38).log())
        return torch.cat(result)

    @torch.no_grad()
    def __call__(self, start: int, x: Tensor, y: Tensor) -> Tensor:
        # A uniform backoff also keeps the first block independent of future rows.
        result = []
        prior = torch.full((self.vocab,), 1 / self.vocab, device=x.device)
        for sl, query in self._blocks(start, len(x)):
            base = prior.expand(*x[sl].shape, -1)
            probabilities = query.query_batch(x[sl], base, max_order=8)
            result.append(
                -probabilities.gather(-1, y[sl].unsqueeze(-1)).squeeze(-1).log()
            )
        return torch.cat(result)
