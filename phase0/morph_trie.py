"""Causal word-prefix and suffix counts over the last 2 to 12 UTF-8 bytes."""

import ctypes as ct
from functools import cache
from pathlib import Path
from typing import Self

import numpy as np
import regex
import torch
from torch import Tensor

from ._buffers import CPUIndex
from ._native import library
from .corpus import TOKENIZER, VOCAB_SIZE, Rows, token_bytes

_K = 8
_WIDTH = 12
_ALPHABET = {"raw_bytes": torch.uint8, "offsets": torch.int32, "letters": torch.uint8}
_TABLES = {
    "roots": torch.int32,
    "child_offsets": torch.int32,
    "choice_offsets": torch.int32,
    "totals": torch.int32,
    "labels": torch.uint8,
    "types": torch.uint16,
    "tokens": torch.uint16,
    "counts": torch.int32,
}


def _lengths(n: int, m: int) -> tuple[int, ...]:
    return (65536, n + 1, n + 1, n, n, n, m, m)


@cache
def _native() -> ct.CDLL:
    lib = library("morph")
    p, i = ct.c_void_p, ct.c_int
    lib.morph_build.argtypes = [p, i, i, p, i, p]
    lib.morph_build.restype = p
    lib.morph_pack.argtypes = [p, p]
    lib.morph_pack.restype = None
    lib.morph_free.argtypes = [p]
    lib.morph_free.restype = None
    lib.morph_find.argtypes = [p, ct.c_char_p]
    lib.morph_find.restype = i
    lib.morph_query.argtypes = [p, i, i, p, p, p, p, p]
    lib.morph_query.restype = None
    return lib


def _pointers(*tensors: Tensor) -> ct.Array:
    return (ct.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))


def _alphabet(path: Path | str) -> dict[str, Tensor]:
    vocab = token_bytes(path)
    offsets = np.cumsum([0, *map(len, vocab)], dtype=np.int32)
    letters = np.zeros(0x110000, dtype=np.uint8)
    for run in regex.finditer(r"\p{L}+", "".join(map(chr, range(len(letters))))):
        letters[run.start() : run.end()] = 1
    return {
        "raw_bytes": torch.frombuffer(bytearray(b"".join(vocab)), dtype=torch.uint8),
        "offsets": torch.from_numpy(offsets),
        "letters": torch.from_numpy(np.packbits(letters, bitorder="little")),
    }


def _ids(values: Tensor | np.ndarray) -> Rows:
    a = (
        values.detach().cpu().numpy()
        if isinstance(values, Tensor)
        else np.asarray(values)
    )
    if a.ndim != 2 or a.dtype.kind not in "iu" or a.size > np.iinfo(np.int32).max:
        raise ValueError(
            "Expected a two-dimensional array of token IDs within int32 indexing"
        )
    if a.size and (a.max() >= VOCAB_SIZE or a.min() < 0):
        raise ValueError("Token outside the frozen vocabulary")
    return np.ascontiguousarray(a, dtype=np.uint16)


class MorphSuffixTrie(CPUIndex):
    """A breadth-first CSR trie. Each row, BOS, and EOS starts a new context."""

    def __init__(self, **buffers: Tensor):
        super().__init__(**buffers)
        schema = _ALPHABET | _TABLES
        if buffers.keys() != schema.keys():
            raise ValueError("Missing or unexpected morphology buffers")
        n, m = self.totals.numel(), self.tokens.numel()
        size = self.raw_bytes.numel()
        lengths = (size, VOCAB_SIZE + 1, 0x110000 // 8, *_lengths(n, m))
        for (name, dtype), length in zip(schema.items(), lengths, strict=True):
            tensor = getattr(self, name)
            if tensor.dtype != dtype or tensor.shape != (length,):
                raise ValueError(f"Invalid dtype or shape for {name}")
        for offsets, end in (
            (self.offsets, size),
            (self.child_offsets, n),
            (self.choice_offsets, m),
        ):
            a = offsets.numpy()
            if a[0] < 0 or a[-1] != end or (a[:-1] > a[1:]).any():
                raise ValueError("Invalid CSR offsets")
        if (self.roots.numpy() >= n).any() or (
            np.diff(self.choice_offsets.numpy()) > _K
        ).any():
            raise ValueError("Invalid root or continuation count")
        if (self.tokens.numpy() >= VOCAB_SIZE).any():
            raise ValueError("Invalid continuation token")

    @classmethod
    def build_from_tokens(
        cls,
        rows: Tensor | np.ndarray,
        tokenizer_path: Path | str = TOKENIZER,
        *,
        n_rows: int | None = None,
        min_count: int = 5,
    ) -> Self:
        """Index only boundaries inside a letter run in rows[:n_rows]."""
        if n_rows is not None and not 0 <= n_rows <= len(rows):
            raise ValueError("Prefix outside the supplied rows")
        if not 1 <= min_count <= np.iinfo(np.int32).max:
            raise ValueError("Expected a positive int32 threshold")
        ids = _ids(rows[:n_rows])
        abc = _alphabet(tokenizer_path)
        sizes = (ct.c_int * 2)()
        lib = _native()
        tree = lib.morph_build(
            ids.ctypes.data, *ids.shape, _pointers(*abc.values()), min_count, sizes
        )
        try:
            n, m = sizes
            lengths = _lengths(n, m)
            arrays = {
                name: torch.empty(size, dtype=dtype, device="cpu")
                for (name, dtype), size in zip(_TABLES.items(), lengths, strict=True)
            }
            lib.morph_pack(tree, _pointers(*arrays.values()))
        finally:
            lib.morph_free(tree)
        return cls(**abc, **arrays)

    def _tables(self) -> ct.Array:
        return _pointers(*(getattr(self, name) for name in _TABLES))

    def continuations(self, key: bytes) -> dict[int, int]:
        """Read exact counts for one byte key in forward order, with no backoff."""
        if not 2 <= len(key) <= _WIDTH or b"\0" in key:
            return {}
        n = _native().morph_find(self._tables(), key[::-1].ljust(_WIDTH, b"\0"))
        if n < 0:
            return {}
        i, j = self.choice_offsets[n : n + 2].tolist()
        return dict(
            zip(self.tokens[i:j].tolist(), self.counts[i:j].tolist(), strict=True)
        )

    def query_sparse(self, input_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return CPU token IDs, additive masses [B,T,8] and neural scales [B,T,1].

        For the longest retained suffix with N observations and U distinct types,
        Witten-Bell assigns c/(N+U) to each stored choice. The neural distribution
        receives U/(N+U) and the mass of all omitted choices. A miss returns scale 1.
        """
        ids = _ids(input_ids)
        shape = (*ids.shape, _K)
        tokens = torch.zeros(shape, dtype=torch.int32, device="cpu")
        mass = torch.zeros(shape, dtype=torch.float32, device="cpu")
        scale = torch.ones((*ids.shape, 1), dtype=torch.float32, device="cpu")
        abc = _pointers(*(getattr(self, name) for name in _ALPHABET))
        _native().morph_query(
            ids.ctypes.data,
            *ids.shape,
            abc,
            self._tables(),
            tokens.data_ptr(),
            mass.data_ptr(),
            scale.data_ptr(),
        )
        return tokens, mass, scale

    def query_batch(self, input_ids: Tensor, base_probs: Tensor) -> Tensor:
        """Return next-token probabilities [B,T,V] in FP32 on the neural device."""
        if base_probs.shape != (*input_ids.shape, VOCAB_SIZE):
            raise ValueError("Expected aligned probabilities [B,T,16384]")
        tokens, mass, scale = self.query_sparse(input_ids)
        device = base_probs.device
        output = base_probs.float() * scale.to(device)
        return output.scatter_add_(-1, tokens.to(device, torch.long), mass.to(device))
