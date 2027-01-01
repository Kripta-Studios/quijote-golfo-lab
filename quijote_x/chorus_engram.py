"""Causal byte and token lookups shared by all Chorus injection depths."""

import json
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blocks import CausalDepthwiseConv

if TYPE_CHECKING:
    from .config import QuijoteXConfig


def canonical_form(piece: bytes) -> str:
    text = unicodedata.normalize("NFC", piece.decode("utf-8", "surrogateescape"))
    letters = (
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    return "".join(letters).lower().removeprefix(" ")


def tokenizer_tables(path: str | Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["decoder"]["type"] != "ByteLevel":
        raise ValueError("Chorus requires a ByteLevel tokenizer")
    vocab = data["model"]["vocab"]
    specials = {t["id"] for t in data["added_tokens"] if t["special"]}
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    decoder = {chr(i): i for i in visible}
    for i, byte in enumerate(sorted(set(range(256)) - visible)):
        decoder[chr(256 + i)] = byte

    classes: dict[str, int] = {}
    canonical, pieces, lengths, resets = [], [], [], []
    for token, idx in sorted(vocab.items(), key=lambda item: item[1]):
        raw = bytes(decoder[c] for c in token)
        key = canonical_form(raw)
        canonical.append(classes.setdefault(key, len(classes)))
        tail = b"" if idx in specials else raw.rsplit(b" ", 1)[-1]
        resets.append(idx in specials or b" " in raw)
        lengths.append(len(tail))
        # A long token can supply either end of the word. Its middle is never read.
        pieces.append(list(tail[:6].ljust(6, b"\0") + tail[-12:].rjust(12, b"\0")))
    return (
        torch.tensor(canonical, dtype=torch.long),
        torch.tensor(pieces, dtype=torch.uint8),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(resets, dtype=torch.bool),
    )


def hash_ngrams(grams: Tensor, slots: int) -> Tensor:
    """Map oldest-first [..., n] IDs to two buckets shared with offline PPMI."""
    seeds = (
        (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F),
        (0x165667B1, 0xD3A2646D, 0xFD7046C5, 0xB55A4F09),
    )
    ids = grams.long() + 1
    hashes = []
    for row in seeds:
        value = ids[..., 0] * row[0]
        for i in range(1, ids.size(-1)):
            value = value ^ (ids[..., i] * row[i])
        hashes.append((value ^ (value >> 16)) % slots)
    return torch.stack(hashes, dim=-1)


def _ngram_buckets(
    ids: Tensor, docs: Tensor, max_n: int, slots: int
) -> tuple[Tensor, Tensor]:
    windows = F.pad(ids, (max_n - 1, 0), value=-1).unfold(1, max_n, 1)
    buckets, masks = [], []
    for n in range(2, max_n + 1):
        grams = windows[..., -n:]
        buckets.append(hash_ngrams(grams, slots))
        masks.append(
            (docs[..., -n] == docs[..., -1]).unsqueeze(-1).expand_as(buckets[-1])
        )
    return torch.cat(buckets, -1), torch.cat(masks, -1)


class ChorusBank(nn.Module):
    def __init__(self, config: "QuijoteXConfig"):
        super().__init__()
        self.eos_id = config.eos_token_id
        self.dropout = config.chorus_lookup_dropout
        self.exact = nn.Embedding(config.exact_slots, config.d_ch // 2)
        self.canonical = nn.Embedding(config.canonical_slots, config.d_ch // 4)
        self.morph = nn.Embedding(config.morph_slots, config.d_ch // 4)
        for table in (self.exact, self.canonical, self.morph):
            nn.init.normal_(table.weight, std=0.02)

        # Smoke vocabularies use one byte per ID until the tokenizer is installed.
        ids = torch.arange(config.vocab_size)
        pieces = torch.zeros(config.vocab_size, 18, dtype=torch.uint8)
        pieces[:, 0] = pieces[:, -1] = ids.to(torch.uint8)
        self.register_buffer("canonical_ids", ids)
        self.register_buffer("pieces", pieces)
        self.register_buffer("lengths", ((ids > 1) & (ids != 32)).long())
        self.register_buffer("resets", (ids <= 1) | (ids == 32))
        self.register_buffer(
            "offsets", torch.cat([torch.arange(6), torch.arange(-12, 0)])
        )
        powers = [pow(257, i, 2**31 - 1) for i in range(12)]
        self.register_buffer("powers", torch.tensor(powers))
        self._active: dict[nn.Embedding, tuple[Tensor, Tensor]] = {}
        # Fresh local models use the official vocabulary. HF restores these buffers
        # from safetensors, so its verifier needs no extra vocabulary file.
        vocab = Path(__file__).with_name("spanislm_vocab.json")
        if config.vocab_size == 16384 and not ids.is_meta and vocab.is_file():
            self.load_tokenizer(vocab)

    def load_tokenizer(self, path: str | Path) -> None:
        tables = tokenizer_tables(path)
        if tables[0].shape != self.canonical_ids.shape:
            raise ValueError("Chorus tokenizer vocabulary size differs from config")
        for target, source in zip(
            (self.canonical_ids, self.pieces, self.lengths, self.resets),
            tables,
            strict=True,
        ):
            target.copy_(source)

    def _word_bytes(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        """Gather six leading and twelve trailing bytes without unpacking the sequence."""
        lengths = self.lengths[ids]
        ends = lengths.cumsum(1)
        starts = (ends - lengths).masked_fill(~self.resets[ids], 0).cummax(1).values
        pos = (
            torch.where(self.offsets < 0, ends[..., None], starts[..., None])
            + self.offsets
        )
        valid = (pos >= starts[..., None]) & (pos < ends[..., None])
        pos = pos.masked_fill(~valid, 0)
        owner = torch.searchsorted(ends, pos.flatten(1), right=True).clamp_max(
            ids.size(1) - 1
        )
        token = ids.gather(1, owner).view_as(pos)
        rel = pos - ends.gather(1, owner).view_as(pos)
        column = torch.where(self.offsets < 0, rel + 18, rel + self.lengths[token])
        data = self.pieces[token, column.masked_fill(~valid, 0)]
        return data.masked_fill(~valid, 0), ends - starts

    def _morph_buckets(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        data, lengths = self._word_bytes(ids)
        suffix = ((data[..., 6:].flip(-1).long() + 1) * self.powers).cumsum(-1)
        prefix = ((data[..., :6].long() + 1) * self.powers[:6]).cumsum(-1)
        hashes = torch.cat((suffix[..., [2, 4, 6, 9]], prefix[..., [3, 5]]), -1)
        valid = torch.stack([lengths >= n for n in (3, 5, 7, 10, 4, 6)], -1)
        return (hashes ^ (hashes >> 16)) % self.morph.num_embeddings, valid

    def _lookup(self, table: nn.Embedding, ids: Tensor, valid: Tensor) -> Tensor:
        if self.training and self.dropout:
            valid = valid & (torch.rand(ids.shape, device=ids.device) >= self.dropout)
        if self.training:
            self._active[table] = (ids, valid)
        weights = valid / valid.sum(-1, keepdim=True).clamp_min(1)
        result = F.embedding_bag(
            ids.flatten(0, 1),
            table.weight,
            mode="sum",
            per_sample_weights=weights.flatten(0, 1).to(table.weight.dtype),
        )
        return result.view(*ids.shape[:2], -1)

    def touched_indices(self) -> dict[str, Tensor]:
        touched = {}
        for name, table in self.named_children():
            if table in self._active:
                ids, valid = self._active[table]
                touched[name] = ids[valid].unique()
        return touched

    def forward(self, input_ids: Tensor) -> Tensor:
        reset = (input_ids == self.eos_id) | (input_ids == 0)
        docs = F.pad(reset.cumsum(1), (3, 0), value=-1).unfold(1, 4, 1)
        return torch.cat(
            (
                self._lookup(
                    self.exact,
                    *_ngram_buckets(input_ids, docs, 4, self.exact.num_embeddings),
                ),
                self._lookup(
                    self.canonical,
                    *_ngram_buckets(
                        self.canonical_ids[input_ids],
                        docs,
                        3,
                        self.canonical.num_embeddings,
                    ),
                ),
                self._lookup(self.morph, *self._morph_buckets(input_ids)),
            ),
            -1,
        )


class FactorEngramInjector(nn.Module):
    def __init__(self, config: "QuijoteXConfig"):
        super().__init__()
        d, c = config.hidden_size, config.d_ch
        self.engram_v2 = config.engram_v2
        if self.engram_v2:
            self.eps = config.rms_norm_eps
            self.key = nn.Linear(c, d, bias=False)
            self.value = nn.Linear(c, d, bias=False)
            self.conv = CausalDepthwiseConv(d, 4)
            nn.init.zeros_(self.conv.weight)
            return
        self.conv = CausalDepthwiseConv(c, 4)
        self.hidden = nn.Linear(d, 64, bias=False)
        self.context = nn.Linear(c, 64, bias=False)
        self.gate = nn.Linear(64, d, bias=False)
        self.value = nn.Linear(c, d, bias=False)

    def forward(self, x: Tensor, chorus: Tensor, doc_ids: Tensor) -> Tensor:
        if self.engram_v2:
            d = x.size(-1)
            h = F.rms_norm(x.float(), (d,), eps=self.eps)
            key = F.rms_norm(self.key(chorus).float(), (d,), eps=self.eps)
            dot = (h * key).sum(-1, True) / d**0.5
            gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
            value = self.value(chorus)
            gated = gate.to(value.dtype) * value
            return gated + F.silu(self.conv(gated, doc_ids))
        gate = self.gate(self.hidden(x) * self.context(chorus)).sigmoid()
        return gate * self.value(chorus + self.conv(chorus, doc_ids))


class BilinearEngramToLogits(nn.Module):
    def __init__(self, config: "QuijoteXConfig"):
        super().__init__()
        rank = config.bilinear_rank
        self.U_h = nn.Linear(config.hidden_size, rank, bias=False)
        self.U_e = nn.Linear(config.d_ch, rank, bias=False)
        self.W_vocab = nn.Linear(rank, config.vocab_size, bias=False)

    def forward(self, h_out: Tensor, chorus: Tensor) -> Tensor:
        return self.W_vocab(self.U_h(h_out) * self.U_e(chorus))
