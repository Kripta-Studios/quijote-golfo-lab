"""Causal word-prefix and suffix counts over the last 2 to 12 UTF-8 bytes."""

import ctypes as ct
import itertools
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor

from ._buffers import CPUIndex, host_ptr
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


def _native() -> ct.CDLL | None:
    lib = library("morph")
    if lib is None:
        return None
    p, i = ct.c_void_p, ct.c_int
    lib.morph_build.argtypes = [p, i, i, p, i, p]
    lib.morph_build.restype = p
    lib.morph_pack.argtypes = [p, p]
    lib.morph_pack.restype = None
    lib.morph_free.argtypes = [p]
    lib.morph_free.restype = None
    lib.morph_find.argtypes = [p, ct.c_char_p]
    lib.morph_find.restype = i
    lib.morph_query.argtypes = [p, i, i, p, p, p, p, p, p, ct.c_float]
    lib.morph_query.restype = None
    return lib


def _pointers(*tensors: Tensor) -> ct.Array:
    return (ct.c_void_p * len(tensors))(*(host_ptr(x) for x in tensors))


def _alphabet(path: Path | str) -> dict[str, Tensor]:
    import regex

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

    schema = _ALPHABET | _TABLES

    def _validate(self) -> None:
        n, m = self.totals.numel(), self.tokens.numel()
        size = self.raw_bytes.numel()
        lengths = (size, VOCAB_SIZE + 1, 0x110000 // 8, *_lengths(n, m))
        for (name, dtype), length in zip(self.schema.items(), lengths, strict=True):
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
        raw = self.raw_bytes.numpy().tobytes()
        offsets = self.offsets.tolist()
        self._vocab = [raw[i:j] for i, j in itertools.pairwise(offsets)]
        self._letters = np.unpackbits(self.letters.numpy(), bitorder="little")
        self.continuation_mask = torch.tensor(
            [self._starts_letter(s) for s in self._vocab],
            device="cpu",
            dtype=torch.bool,
        )
        self._tails = torch.tensor(
            [bool(s) and 128 <= s[0] < 192 for s in self._vocab],
            device="cpu",
            dtype=torch.bool,
        )
        self._masks = torch.stack((self.continuation_mask, self._tails))
        self._columns = [mask.nonzero().flatten() for mask in self._masks]

    def _starts_letter(self, raw: bytes) -> bool:
        if not raw or 128 <= raw[0] < 194 or raw[0] >= 245:
            return False
        lead = raw[0]
        if lead < 128:
            return bool(self._letters[lead])
        width = 2 + (lead >= 224) + (lead >= 240)
        cp = lead & (127 >> width)
        for b in raw[1:width]:
            cp = (cp << 6) | (b & 63)
        # A BPE token can stop inside a letter. Keep prefixes with a letter completion.
        shift = 6 * max(0, width - len(raw))
        low = max(cp << shift, (0, 0, 128, 2048, 65536)[width])
        return bool(self._letters[low : (cp + 1) << shift].any())

    def _find(self, key: bytes, exact: bool = False) -> int:
        if len(key) < 2:
            return -1
        node = int(self.roots[key[0] * 256 + key[1]])
        if node < 0:
            return -1
        for b in key[2:]:
            start, end = self.child_offsets[node : node + 2].tolist()
            labels = self.labels[start:end].numpy()
            pos = int(labels.searchsorted(b))
            if pos == len(labels) or labels[pos] != b:
                return -1 if exact else node
            node = start + pos
        return node

    def _python_query(
        self,
        ids: Rows,
        tokens: Tensor,
        mass: Tensor,
        scale: Tensor,
        pending: Tensor,
        theta: float,
    ) -> None:
        for row, sequence in enumerate(ids):
            key = b""
            cp = remaining = 0
            for t, token in enumerate(sequence):
                if token < 2:
                    key = b""
                    cp = remaining = 0
                    continue
                for b in self._vocab[token]:
                    if b < 128:
                        cp, remaining = b, 0
                    elif remaining and 128 <= b < 192:
                        cp = (cp << 6) | (b & 63)
                        remaining -= 1
                    elif 194 <= b < 245:
                        remaining = 1 + (b >= 224) + (b >= 240)
                        cp = b & (63 >> remaining)
                    else:
                        cp = remaining = 0
                    if remaining or (cp < len(self._letters) and self._letters[cp]):
                        key = bytes([b]) + key[: _WIDTH - 1]
                    else:
                        key = b" " if b == 32 else b""
                pending[row, t] = remaining
                node = self._find(key)
                if node < 0:
                    continue
                start, end = self.choice_offsets[node : node + 2].tolist()
                counts = self.counts[start:end]
                total, types = int(self.totals[node]), int(self.types[node])
                denom = float(np.float32(total) + np.float32(types) + np.float32(theta))
                tokens[row, t, : end - start] = self.tokens[start:end]
                mass[row, t, : end - start] = counts.float() / denom
                scale[row, t] = (total - int(counts.sum()) + types + theta) / denom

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
        if lib is None:
            raise RuntimeError("Building a morphology trie requires g++ with OpenMP")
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
        self._ensure_host()
        lib = _native()
        n = (
            lib.morph_find(self._tables(), key[::-1].ljust(_WIDTH, b"\0"))
            if lib is not None
            else self._find(key[::-1], exact=True)
        )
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
        return self._query(input_ids)[:3]

    def _query(
        self, input_ids: Tensor, theta: float = 0.0
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        self._ensure_host()
        ids = _ids(input_ids)
        shape = (*ids.shape, _K)
        tokens = torch.zeros(shape, dtype=torch.int32, device="cpu")
        mass = torch.zeros(shape, dtype=torch.float32, device="cpu")
        scale = torch.ones((*ids.shape, 1), dtype=torch.float32, device="cpu")
        pending = torch.zeros(ids.shape, dtype=torch.uint8, device="cpu")
        lib = _native()
        if lib is None:
            self._python_query(ids, tokens, mass, scale, pending, theta)
            return tokens, mass, scale, pending
        abc = _pointers(*(getattr(self, name) for name in _ALPHABET))
        lib.morph_query(
            ids.ctypes.data,
            *ids.shape,
            abc,
            self._tables(),
            host_ptr(tokens),
            host_ptr(mass),
            host_ptr(scale),
            host_ptr(pending),
            theta,
        )
        return tokens, mass, scale, pending

    def query_batch(
        self, input_ids: Tensor, base_probs: Tensor, *, theta_morph: float = 0.0
    ) -> Tensor:
        """Return next-token probabilities [B,T,V] in FP32 on the neural device."""
        if not 0 <= theta_morph <= np.finfo(np.float32).max:
            raise ValueError("Invalid morphology smoothing")
        if base_probs.shape != (*input_ids.shape, VOCAB_SIZE):
            raise ValueError("Expected aligned probabilities [B,T,16384]")
        tokens, mass, scale, pending = self._query(input_ids, theta_morph)
        device = base_probs.device
        p = base_probs.float().reshape(-1, VOCAB_SIZE)
        tokens = tokens.view(-1, _K)
        mass = mass.view(-1, _K)
        scale = scale.view(-1, 1)
        opened = pending.flatten() != 0
        # Short byte suffixes can match both complete and unfinished codepoints.
        allowed = self._masks[opened.int()[:, None], tokens]
        scale = scale + mass.masked_fill(allowed, 0).sum(-1, keepdim=True)
        mass = mass.masked_fill(~allowed, 0)
        if p.is_cuda and not p.requires_grad:
            from ._cuda import apply_morph

            fused = apply_morph(p, self._masks, opened, tokens, mass, scale)
            if fused is not None:
                return fused.view_as(base_probs)
        output = p.clone()
        for is_open, columns in enumerate(self._columns):
            rows = ((opened == is_open) & (scale[:, 0] < 1)).nonzero().flatten()
            if not rows.numel():
                continue
            col = columns.to(device)
            r = rows.to(device)
            inside = p[r[:, None], col]
            weight = inside.sum(-1, keepdim=True)
            output[r[:, None], col] = inside * scale[rows].to(device)
            choices = tokens[rows].to(device, dtype=torch.long)
            output[r[:, None], choices] += weight * mass[rows].to(device)
        return output.view_as(base_probs)
