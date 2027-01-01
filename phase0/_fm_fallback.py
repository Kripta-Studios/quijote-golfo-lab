"""Compiler-free query path over the same packed 14-level wavelet matrices."""

from __future__ import annotations

from heapq import heappush, heapreplace
from typing import TYPE_CHECKING

import numpy as np
import torch

from .corpus import VOCAB_SIZE

if TYPE_CHECKING:
    from .fm_index import WaveletFMIndex

Range = tuple[int, int]
Intervals = tuple[Range, ...]


class _View:
    def __init__(self, index: WaveletFMIndex, sign: int):
        self.sign = sign
        self.bits = index.bits.numpy().view(np.uint64)
        self.ranks = index.ranks.numpy()
        self.start = index.cumulative.numpy()
        self.offset = index.offset.numpy()
        self.zeros = int(self.start[-1]) - self.ranks[:, -1]

    def _ones(self, depth: int, pos: int) -> int:
        block = pos // 512
        word, bit = divmod(pos, 64)
        bits = self.bits[depth]
        count = int(self.ranks[depth, block])
        for i in range(block * 8, word):
            count += int(bits[i]).bit_count()
        if bit:
            count += (int(bits[word]) & ((1 << bit) - 1)).bit_count()
        return count

    def split(self, depth: int, interval: Range) -> tuple[Range, Range]:
        l, r = interval
        if l == r:
            return (0, 0), (0, 0)
        a, b = self._ones(depth, l), self._ones(depth, r)
        z = int(self.zeros[depth])
        return (l - a, r - b), (z + a, z + b)

    def extend(self, interval: Range, token: int) -> Range:
        for depth in range(14):
            interval = self.split(depth, interval)[(token >> (13 - depth)) & 1]
            if interval[0] == interval[1]:
                return (0, 0)
        shift = int(self.offset[token])
        return interval[0] + shift, interval[1] + shift


class Search:
    def __init__(self, sources: list[tuple[WaveletFMIndex, int]], k: int):
        self.views = [_View(index, sign) for index, sign in sources]
        self.k = k

    def _size(self, ranges: Intervals) -> int:
        return sum(
            view.sign * (right - left)
            for view, (left, right) in zip(self.views, ranges, strict=True)
        )

    def _first(self, token: int) -> Intervals:
        return tuple(
            (int(view.start[token]), int(view.start[token + 1])) for view in self.views
        )

    def _extend(self, ranges: Intervals, token: int) -> Intervals:
        return tuple(
            v.extend(pair, token) for v, pair in zip(self.views, ranges, strict=True)
        )

    def _frequencies(self, ranges: Intervals) -> tuple[int, dict[int, int]]:
        total = self._size(ranges)
        heap: list[tuple[int, int]] = []
        stack = [(0, 0, ranges)]
        while stack:
            depth, prefix, intervals = stack.pop()
            size = self._size(intervals)
            if not size or (
                prefix and len(heap) == self.k and (size, -prefix) <= heap[0]
            ):
                continue
            if depth == 14:
                if not prefix:
                    total -= size
                elif len(heap) < self.k:
                    heappush(heap, (size, -prefix))
                else:
                    heapreplace(heap, (size, -prefix))
                continue
            children = [
                v.split(depth, pair)
                for v, pair in zip(self.views, intervals, strict=True)
            ]
            left, right = zip(*children, strict=True)
            stack.append((depth + 1, prefix | (8192 >> depth), right))
            stack.append((depth + 1, prefix, left))
        return total, {-key: freq for freq, key in heap}

    def counts(self, ids: np.ndarray) -> dict[int, int]:
        if not self.views:
            return {}
        ranges = None
        for token in ids.tolist():
            if token < 2:
                ranges = None
            elif ranges is None:
                ranges = self._first(token)
            else:
                ranges = self._extend(ranges, token)
        return {} if ranges is None else self._frequencies(ranges)[1]

    def predict(
        self,
        ids: np.ndarray,
        order: int,
        discount: float,
        theta: float,
        min_order: int = 1,
    ) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor]:
        offsets = [0]
        columns = []
        values = []
        scales = []
        for row in ids.tolist():
            contexts: list[Intervals] = []
            for token in row:
                current = []
                if token >= 2:
                    current.append(self._first(token))
                    for prev in contexts[: order - 1]:
                        interval = self._extend(prev, token)
                        if not self._size(interval):
                            break
                        current.append(interval)
                contexts = current
                scale = 1.0
                mass: dict[int, float] = {}
                previous = None
                for ranges in reversed(contexts[min_order - 1 :]):
                    if previous != ranges:
                        total, hits = self._frequencies(ranges)
                        previous = ranges
                    if not total:
                        continue
                    denominator = total + theta
                    for i, freq in hits.items():
                        mass[i] = (
                            mass.get(i, 0.0) + scale * (freq - discount) / denominator
                        )
                    scale *= (
                        1 - (sum(hits.values()) - discount * len(hits)) / denominator
                    )
                columns.extend(len(scales) * VOCAB_SIZE + i for i in mass)
                values.extend(mass.values())
                offsets.append(len(columns))
                scales.append(scale)
        return (
            torch.tensor(scales, device="cpu", dtype=torch.float32),
            np.array(offsets, dtype=np.int32),
            torch.tensor(columns, device="cpu", dtype=torch.int32),
            torch.tensor(values, device="cpu", dtype=torch.float32),
        )
