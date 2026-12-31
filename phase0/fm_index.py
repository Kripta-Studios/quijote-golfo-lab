"""Reversed FM indexes. Contexts are passed in ordinary reading order."""

import ctypes as ct
import os
import unicodedata as ud
from functools import cache
from pathlib import Path
from typing import Self

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from ._buffers import CPUIndex
from ._native import library
from .corpus import TOKENIZER, VOCAB_SIZE, token_bytes

LEVELS = 14
P = ct.c_void_p
I = ct.c_int


def canonical_map(path: str | Path = TOKENIZER) -> NDArray[np.int32]:
    """Preserve partial byte identities and remove exactly one leading space."""
    classes: dict[str, int] = {}
    mapping = np.arange(VOCAB_SIZE, dtype=np.int32)
    for i, raw in enumerate(token_bytes(path)[2:], start=2):
        text = ud.normalize("NFC", raw.decode("utf8", "surrogateescape"))
        key = "".join(c for c in ud.normalize("NFD", text) if ud.category(c) != "Mn")
        key = key.lower().removeprefix(" ")
        mapping[i] = classes.setdefault(key, len(classes) + 2)
    if len(classes) + 2 != 12503:
        raise ValueError("Unexpected canonical vocabulary")
    return mapping


def _tokens(values: ArrayLike | Tensor) -> np.ndarray:
    x = (
        values.detach().cpu().numpy()
        if isinstance(values, Tensor)
        else np.asarray(values)
    )
    if x.size and (x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= VOCAB_SIZE):
        raise ValueError("Expected integer token IDs in [0,16384)")
    return np.ascontiguousarray(x, dtype=np.uint16)


class _Matrix(ct.Structure):
    _fields_ = [
        ("bits", P),
        ("ranks", P),
        ("cumulative", P),
        ("offset", P),
        ("n", I),
        ("sign", I),
    ]


@cache
def _queries() -> ct.CDLL:
    lib = library("fm_query")
    lib.counts.argtypes = [P, I, I, P, I, P]
    lib.predict.argtypes = [P, I, I, P, I, I, I, ct.c_double, ct.c_double, P]
    lib.predict.restype = I
    return lib


class _Query:
    def _sources(self) -> list[tuple["WaveletFMIndex", int]]:
        raise NotImplementedError

    def _prepare(
        self, ids: ArrayLike | Tensor, top_k: int | None
    ) -> tuple[ct.Array, int, np.ndarray]:
        k = VOCAB_SIZE if top_k is None else top_k
        if not 1 <= k <= VOCAB_SIZE:
            raise ValueError("Invalid top_k")
        sources = self._sources()
        matrices = (_Matrix * len(sources))()
        for i, (idx, sign) in enumerate(sources):
            matrices[i] = _Matrix(
                idx.bits.data_ptr(),
                idx.ranks.data_ptr(),
                idx.cumulative.data_ptr(),
                idx.offset.data_ptr(),
                int(idx.cumulative[-1]),
                sign,
            )
        tokens = _tokens(ids)
        if sources and sources[0][0].canonical:
            tokens = sources[0][0].mapping.numpy()[tokens].astype(np.uint16)
        return matrices, k, tokens

    def counts(
        self, context: ArrayLike | Tensor, *, top_k: int | None = None
    ) -> dict[int, int]:
        """Exact next-symbol counts, including EOS. Canonical keys are class IDs."""
        matrices, k, ids = self._prepare(context, top_k)
        if ids.ndim != 1:
            raise ValueError("Expected a single context")
        freq = np.zeros(VOCAB_SIZE, dtype=np.int32)
        _queries().counts(
            matrices, len(matrices), k, ids.ctypes.data, len(ids), freq.ctypes.data
        )
        return {int(i): int(freq[i]) for i in np.flatnonzero(freq)}

    def query_batch(
        self,
        input_ids: Tensor,
        base_probs: Tensor,
        *,
        max_order: int | None = None,
        top_k: int | None = 64,
        discount: float = 0.5,
        theta: float = 1.0,
    ) -> Tensor:
        """Back off at each suffix. Dropped top-k tail mass goes to the lower order.

        Set top_k=None for full support. The default order uses the whole window.
        For PPM-D use discount=0.5 and theta=0. EOS and BOS clear the history.
        """
        if input_ids.ndim != 2 or base_probs.shape != (*input_ids.shape, VOCAB_SIZE):
            raise ValueError("Expected [B,T] IDs and [B,T,16384] probabilities")
        if (
            not 0 <= discount < 1
            or not 0 <= theta < float("inf")
            or (max_order is not None and max_order < 1)
        ):
            raise ValueError("Invalid smoothing or context length")
        if not input_ids.numel() or not self._sources():
            return base_probs.float()
        matrices, k, ids = self._prepare(input_ids, top_k)
        order = min(ids.shape[1], max_order or ids.shape[1])
        scale = torch.ones((*ids.shape, 1), device="cpu", dtype=torch.float32)
        device = base_probs.device
        p = base_probs.float()
        idx = self._sources()[0][0]
        direct = device.type == "cpu" and not p.requires_grad
        output = (P * 6)()
        if direct:
            p = p.contiguous()
            mass = torch.empty_like(p)
            output[2] = p.data_ptr()
            if idx.canonical:
                alphabet = idx.mapping.numpy()
                members = np.argsort(alphabet, kind="stable").astype(np.int32)
                offsets = np.cumsum(np.r_[0, np.bincount(alphabet)], dtype=np.int32)
                output[3], output[4] = offsets.ctypes.data, members.ctypes.data
        else:
            if base_probs.numel() >= 2**31:
                raise ValueError("Split the query batch to fit int32 sparse positions")
            capacity = ids.size * min(VOCAB_SIZE, k * order)
            columns = torch.empty(capacity, device="cpu", dtype=torch.int32)
            mass = torch.empty(capacity, device="cpu", dtype=torch.float32)
            output[5] = columns.data_ptr()
        output[0], output[1] = scale.data_ptr(), mass.data_ptr()
        written = _queries().predict(
            matrices,
            len(matrices),
            k,
            ids.ctypes.data,
            *ids.shape,
            order,
            discount,
            theta,
            output,
        )
        if direct:
            return mass
        positions = columns[:written].to(device=device, dtype=torch.long)
        values = mass[:written].to(device)
        result = p * scale.to(device)
        if idx.canonical:
            mapping = idx.mapping.to(device=device, dtype=torch.long)
            # Fixed member order avoids atomic summation drift between GPU batches.
            members = idx.mapping.argsort(stable=True).to(device)
            sizes = torch.bincount(idx.mapping.long()).to(device)
            totals = torch.segment_reduce(
                p.index_select(-1, members),
                "sum",
                axis=2,
                lengths=sizes.expand(*ids.shape, -1),
                unsafe=True,
            )
            total = totals.index_select(-1, mapping)
            conditional = torch.where(
                total > 0,
                p / torch.where(total > 0, total, 1.0),
                1.0 / sizes[mapping],
            )
            additive = torch.zeros(p.shape, device=device, dtype=p.dtype)
            additive.view(-1).scatter_(0, positions, values)
            return torch.addcmul(
                result, additive.index_select(-1, mapping), conditional
            )
        flat = result.contiguous().view(-1)
        flat.scatter_add_(0, positions, values)
        return flat.view_as(p)


class WaveletFMIndex(_Query, CPUIndex):
    """Integer buffers hold the wavelet matrix, rank directory and alphabet offsets."""

    canonical = False

    def __init__(
        self,
        *,
        bits: Tensor,
        ranks: Tensor,
        cumulative: Tensor,
        offset: Tensor,
        mapping: Tensor,
    ):
        super().__init__(
            bits=bits,
            ranks=ranks,
            cumulative=cumulative,
            offset=offset,
            mapping=mapping,
        )
        if (
            self.cumulative.shape != (VOCAB_SIZE + 1,)
            or self.cumulative.dtype != torch.int32
        ):
            raise ValueError("Invalid FM alphabet offsets")
        n = int(self.cumulative[-1])
        schema = (
            (self.bits, torch.int64, (LEVELS, (n + 63) // 64)),
            (self.ranks, torch.int32, (LEVELS, (n + 511) // 512 + 1)),
            (self.offset, torch.int32, (VOCAB_SIZE,)),
            (self.mapping, torch.int32, (VOCAB_SIZE,)),
        )
        if any(t.dtype != dtype or t.shape != shape for t, dtype, shape in schema):
            raise ValueError("Invalid FM checkpoint tensor shape or dtype")
        expected_classes = 12503 if self.canonical else VOCAB_SIZE
        if not np.array_equal(
            np.unique(self.mapping.numpy()), np.arange(expected_classes)
        ):
            raise ValueError("FM checkpoint has the wrong alphabet for this view")
        if (
            self.cumulative[0] != 0
            or (np.diff(self.cumulative.numpy().astype(np.int64)) < 0).any()
        ):
            raise ValueError("Invalid FM cumulative counts")

    def _sources(self) -> list[tuple[Self, int]]:
        return [(self, 1)]

    @classmethod
    def build_from_tokens(
        cls,
        rows: ArrayLike | Tensor,
        *,
        n_rows: int | None = None,
        tokenizer_path: str | Path = TOKENIZER,
        threads: int = 32,
    ) -> Self:
        if n_rows is not None and not 0 <= n_rows <= len(rows):
            raise ValueError("Invalid training prefix")
        data = _tokens(rows[:n_rows])
        if data.shape == (0,):
            data = data.reshape(0, 1)
        if data.ndim != 2:
            raise ValueError("Expected a rectangular array of training rows")
        nr, width = data.shape
        n = nr * (width + 1)
        if not width or n >= 2**31 or not 1 <= threads <= 32:
            raise ValueError(
                "Expected nonempty rows, int32 index size and 1..32 threads"
            )
        mapping = (
            canonical_map(tokenizer_path)
            if cls.canonical
            else np.arange(VOCAB_SIZE, dtype=np.int32)
        )
        bits = np.empty((LEVELS, (n + 63) // 64), dtype=np.int64)
        ranks = np.zeros((LEVELS, (n + 511) // 512 + 1), dtype=np.int32)
        cumulative = np.zeros(VOCAB_SIZE + 1, dtype=np.int32)
        if n:
            build = library("fm").build
            build.argtypes = [P, I, I, P, P, P, P, I]
            rc = build(
                data.ctypes.data,
                nr,
                width,
                mapping.ctypes.data,
                bits.ctypes.data,
                ranks.ctypes.data,
                cumulative.ctypes.data,
                min(threads, os.cpu_count() or 1, 1 + n // 65536),
            )
            if rc:
                raise RuntimeError(f"libsais16 build failed ({rc})")
        # Wavelet matrix leaves follow bit-reversed alphabet order.
        order = np.arange(VOCAB_SIZE).reshape((2,) * LEVELS).T.ravel()
        freq = np.diff(cumulative)
        leaf = np.empty_like(freq)
        leaf[order] = freq[order].cumsum() - freq[order]
        return cls(
            bits=torch.from_numpy(bits),
            ranks=torch.from_numpy(ranks),
            cumulative=torch.from_numpy(cumulative),
            offset=torch.from_numpy(cumulative[:-1] - leaf),
            mapping=torch.from_numpy(mapping),
        )


class CanonicalFMIndex(WaveletFMIndex):
    """Aggregate equivalent spellings and split class mass by neural probability."""

    canonical = True


class BlockQuery(_Query):
    """Signed FM intervals are combined before top-k pruning or smoothing."""

    def __init__(self, sources: list[tuple[WaveletFMIndex, int]]):
        if len(sources) > 20 or any(sign not in (-1, 1) for _, sign in sources):
            raise ValueError("Expected at most 20 signed views")
        self._views = sources.copy()

    def _sources(self) -> list[tuple[WaveletFMIndex, int]]:
        return self._views


class HybridFMIndex(torch.nn.Module):
    """Training-only bank. Export a separate prefix index at each checkpoint."""

    def __init__(self, full: WaveletFMIndex, shards: list[WaveletFMIndex]):
        super().__init__()
        if len(shards) != 20 or any(type(i) is not type(full) for i in shards):
            raise ValueError("Expected 20 blocks of the same view")
        self.full = full
        self.shards = torch.nn.ModuleList(shards)

    @classmethod
    def build_from_tokens(
        cls,
        rows: ArrayLike | Tensor,
        *,
        canonical: bool = False,
        tokenizer_path: str | Path = TOKENIZER,
    ) -> Self:
        if not len(rows) or len(rows) % 20:
            raise ValueError("Expected 20 equal nonempty blocks")
        builder = CanonicalFMIndex if canonical else WaveletFMIndex
        step = len(rows) // 20
        full = builder.build_from_tokens(rows, tokenizer_path=tokenizer_path)
        shards = [
            builder.build_from_tokens(rows[i : i + step], tokenizer_path=tokenizer_path)
            for i in range(0, len(rows), step)
        ]
        return cls(full, shards)

    def for_block(self, block: int, *, epoch: int) -> BlockQuery:
        if not 0 <= block < 20 or epoch < 1:
            raise ValueError("Expected a zero-based block and one-based epoch")
        if epoch == 1:
            return BlockQuery([(self.shards[i], 1) for i in range(block)])
        return BlockQuery([(self.full, 1), (self.shards[block], -1)])
