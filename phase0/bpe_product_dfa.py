"""Causal intersection of ByteLevel pre-token, BPE and RFC 3629 constraints."""

import json
from enum import IntEnum, auto
from pathlib import Path
from typing import Self
from unicodedata import category

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn.functional import pad

from .corpus import VOCAB_SIZE as V
from .corpus import token_bytes


class Kind(IntEnum):
    SPECIAL = 0
    L = auto()
    N = auto()
    P = auto()
    SP_L = auto()
    SP_N = auto()
    SP_P = auto()
    SP_1 = auto()
    WS_1 = auto()
    WS_MULTI = auto()
    CONTR = auto()
    PARTIAL = auto()


# Unicode PropList White_Space excludes U+001C through U+001F.
_WHITE = frozenset(
    map(
        chr,
        [
            *range(9, 14),
            32,
            0x85,
            0xA0,
            0x1680,
            *range(0x2000, 0x200B),
            0x2028,
            0x2029,
            0x202F,
            0x205F,
            0x3000,
        ],
    )
)
_APOSTROPHE = 8


def _classify(raw: bytes) -> Kind:
    if not raw:
        return Kind.SPECIAL
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return Kind.PARTIAL
    if text == " ":
        return Kind.SP_1
    if all(c in _WHITE for c in text):
        return Kind.WS_1 if len(text) == 1 else Kind.WS_MULTI
    if text in ("'s", "'t"):
        return Kind.CONTR
    prefix = "SP_" if text.startswith(" ") else ""
    kind = category(text.removeprefix(" ")[0])[0]
    return Kind[prefix + (kind if kind in "LN" else "P")]


def _merges(path: str | Path) -> list[tuple[int, int]]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    model = cfg["model"]
    if (
        cfg["pre_tokenizer"]
        != {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        }
        or cfg["normalizer"] is not None
        or cfg["post_processor"] is not None
        or [token["id"] for token in cfg["added_tokens"] if token["special"]] != [0, 1]
        or model["type"] != "BPE"
        or model["dropout"]
        or model["ignore_merges"]
        or len(model["merges"]) != V - 258
    ):
        raise ValueError("Expected frozen spanislm ByteLevel BPE")
    vocab = model["vocab"]
    result = []
    for i, (a, b) in enumerate(model["merges"], 258):
        if vocab[a + b] != i or max(vocab[a], vocab[b]) >= i:
            raise ValueError("Token IDs must follow merge rank")
        result.append((vocab[a], vocab[b]))
    return result


class _Spines:
    """Preorder intervals of tokens sharing a left or right spine node."""

    def __init__(self, merges: list[tuple[int, int]], side: int):
        children: list[list[int]] = [[] for _ in range(V)]
        for idx, pair in enumerate(merges, 258):
            children[pair[side]].append(idx)
        order: list[int] = []
        self.start = [0] * V

        def visit(token: int) -> None:
            self.start[token] = len(order)
            order.append(token)
            for child in reversed(children[token]):
                visit(child)

        for root in range(258):
            visit(root)
        self.order = np.array(order, dtype=np.int32)
        self.stop = [start + 1 for start in self.start]

    def __getitem__(self, token: int) -> NDArray[np.int32]:
        return self.order[self.start[token] : self.stop[token]]


def _illegal(merges: list[tuple[int, int]]) -> NDArray[np.bool_]:
    """Descending ranks give O(1) updates per merge plus the emitted bans."""
    right, left = _Spines(merges, 1), _Spines(merges, 0)
    banned = np.zeros((V, V), dtype=np.bool_)
    for i in range(V - 1, 257, -1):
        a, b = merges[i - 258]
        # Include absorption at equal rank on the left spine only. The first
        # occurrence wins ties when adjacent merges share the middle symbol.
        left.stop[a] = left.stop[i]
        banned[np.ix_(right[a], left[b])] = True
        right.stop[b] = right.stop[i]
    return banned


def _pack(valid: NDArray[np.bool_]) -> Tensor:
    return torch.from_numpy(
        np.packbits(valid, axis=1, bitorder="little").view(np.int64)
    )


def _pair_bits(classes: NDArray[np.uint8], merges: list[tuple[int, int]]) -> Tensor:
    banned = _illegal(merges)
    allowed_chunk = np.zeros((len(Kind), V), dtype=np.bool_)
    for kind, prefixed in (
        (Kind.L, Kind.SP_L),
        (Kind.N, Kind.SP_N),
        (Kind.P, Kind.SP_P),
    ):
        allowed_chunk[[kind, prefixed]] = classes == kind
        allowed_chunk[Kind.SP_1] |= classes == kind
    nonspace = allowed_chunk[Kind.SP_1] | (classes == Kind.CONTR)
    for i, kind in enumerate(classes):
        if kind == Kind.WS_MULTI:
            banned[i] = nonspace
        else:
            banned[i] &= allowed_chunk[kind]
    np.logical_not(banned, out=banned)
    return _pack(banned)


def _utf8(raw: list[bytes]) -> tuple[Tensor, Tensor, Tensor]:
    """States 1..3 count remaining bytes, 4..7 restrict the first continuation."""
    step = np.full((8, 256), -1, dtype=np.int8)
    step[0, :128] = 0
    step[0, 0xC2:0xE0] = 1
    step[0, 0xE0:0xF0] = 2
    step[0, 0xF0:0xF5] = 3
    step[0, [0xE0, 0xED, 0xF0, 0xF4]] = [4, 5, 6, 7]
    step[1:4, 0x80:0xC0] = np.arange(3)[:, None]
    step[4, 0xA0:0xC0] = step[5, 0x80:0xA0] = 1
    step[6, 0x90:0xC0] = step[7, 0x80:0x90] = 2
    transition = np.zeros((10, V), dtype=np.uint8)
    valid = np.ones((8, V), dtype=np.bool_)
    for i, token in enumerate(raw[2:], 2):
        for state in range(8):
            end = state
            for b in token:
                end = int(step[end, b])
                if end < 0:
                    break
            valid[state, i] = end >= 0
            if end >= 0:
                transition[state, i] = end
        # A rolling window can start with one or two continuation bytes.
        # Rows 8 and 9 represent {0,1} and {0,1,2} respectively.
        if 0x80 <= token[0] < 0xC0:
            transition[0, i] = 10 - len(token)
            transition[9, i] = 8 if len(token) == 1 else 0
        else:
            transition[1:, i] = transition[0, i]
    rolling = np.logical_or.accumulate(valid[:3], axis=0)[1:]
    return _pack(valid), _pack(rolling), torch.from_numpy(transition.ravel())


class BPEProductDFA(nn.Module):
    """Build once with from_tokenizer_json or load an integer state dict."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "pair_valid_bits", torch.empty((V, V // 64), dtype=torch.long)
        )
        self.register_buffer(
            "utf8_valid_bits", torch.empty((8, V // 64), dtype=torch.long)
        )
        self.register_buffer(
            "rolling_bits", torch.empty((2, V // 64), dtype=torch.long)
        )
        self.register_buffer("classes", torch.empty(V, dtype=torch.uint8))
        self.register_buffer("transition", torch.empty(10 * V, dtype=torch.uint8))
        self.register_buffer("pair_rows", torch.empty(2 * V, dtype=torch.int16))
        shifts = torch.arange(8, dtype=torch.uint8)
        self.register_buffer(
            "unpack",
            (torch.arange(256)[:, None] >> shifts & 1).bool(),
        )

    @classmethod
    def from_tokenizer_json(cls, path: str | Path) -> Self:
        raw = token_bytes(path)
        if raw[_APOSTROPHE] != b"'":
            raise ValueError("Expected the frozen ByteLevel alphabet")
        merges = _merges(path)
        classes = np.array([_classify(b) for b in raw], dtype=np.uint8)
        module = cls()
        module.classes = torch.from_numpy(classes)
        module.pair_valid_bits = _pair_bits(classes, merges)
        module.utf8_valid_bits, module.rolling_bits, module.transition = _utf8(raw)
        rows = torch.arange(V, dtype=torch.int16).repeat(2, 1)
        rows[:, classes == Kind.CONTR] = 0
        rows[1, [raw.index(word) for word in (b"re", b"ve", b"m", b"ll", b"d")]] = 0
        module.pair_rows = rows.flatten()
        return module

    def _validate_ids(self, input_ids: Tensor) -> None:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer [batch, time] input_ids")
        if input_ids.device != self.transition.device:
            raise ValueError("Move the DFA to the device of input_ids")

    def _context(self, input_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self._validate_ids(input_ids)
        ids = input_ids.long()
        previous = pad(ids, (1, 0), value=_APOSTROPHE)[:, :-1]
        pairs = self.pair_rows.view(2, V)[(previous == _APOSTROPHE).long(), ids].long()
        # A four-byte code point spans at most four tokens. A continuation
        # completed by a PARTIAL token uses its unrestricted pair row.
        window = pad(ids, (3, 0))
        state = torch.zeros_like(ids)
        for t in range(4):
            state = self.transition.view(10, V)[
                state, window[:, t : t + ids.size(1)]
            ].long()
        return pairs, state, torch.cat((self.utf8_valid_bits, self.rolling_bits))

    def get_valid_mask(self, input_ids: Tensor) -> Tensor:
        """Return boolean [B,T,V] allowed next-token sets after each input."""
        pairs, state, utf8 = self._context(input_ids)
        packed = self.pair_valid_bits[pairs] & utf8[state]
        return self.unpack[packed.view(torch.uint8).long()].flatten(2)

    def apply_mask(self, logits: Tensor, input_ids: Tensor) -> Tensor:
        """Return FP32 log probabilities. Never edit the caller's logits."""
        if logits.shape != (*input_ids.shape, V) or logits.device != input_ids.device:
            raise ValueError("Expected logits [batch, time, 16384] on input_ids.device")
        if (
            logits.is_cuda
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and logits.storage_offset() % 4 == 0
            and not logits.requires_grad
            and hasattr(torch.cuda, "_compile_kernel")
        ):
            from ._cuda import apply_mask

            self._validate_ids(input_ids)
            fused = apply_mask(
                logits,
                input_ids,
                self.pair_rows,
                self.transition,
                self.rolling_bits,
                self.pair_valid_bits,
                self.utf8_valid_bits,
            )
            if fused is not None:
                return fused
        valid = self.get_valid_mask(input_ids)
        return logits.float().masked_fill(~valid, -torch.inf).log_softmax(-1)
