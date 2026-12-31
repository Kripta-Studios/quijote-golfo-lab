from pathlib import Path

import pytest
import torch

from quijote_x.chorus_engram import (
    BilinearEngramToLogits,
    ChorusBank,
    FactorEngramInjector,
    canonical_form,
    hash_ngrams,
    tokenizer_tables,
)
from quijote_x.config import QuijoteXConfig


def test_canonical_keeps_ordinals_and_partial_utf8_distinct():
    assert canonical_form(b" \xc3\x81RBOL") == "arbol"
    assert canonical_form(b"  A") == " a"
    assert canonical_form("1.º".encode()) != canonical_form(b"1.o")
    assert canonical_form(b"\xc3") != canonical_form(b"\xc4")


def test_official_canonical_class_count():
    from quijote_x.gpu_lock import find_lab_root

    path = (
        find_lab_root(Path(__file__))
        / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    )
    if not path.exists():
        pytest.skip("official tokenizer is not installed")
    canonical, pieces, lengths, resets = tokenizer_tables(path)
    assert canonical.unique().numel() == 12503
    bank = ChorusBank(QuijoteXConfig.tiny_smoke(vocab_size=16384))
    for name, expected in zip(
        ("canonical_ids", "pieces", "lengths", "resets"),
        (canonical, pieces, lengths, resets),
        strict=True,
    ):
        assert torch.equal(getattr(bank, name), expected)


def test_hashes_distinguish_order_and_length():
    pairs = hash_ngrams(torch.tensor([[2, 7], [7, 2]]), 2**21)
    assert pairs.unique().numel() == 4
    triple = hash_ngrams(torch.tensor([0, 2, 7]), 2**21)
    assert (triple != pairs[0]).all()


def test_eos_starts_the_next_context_as_in_offline_ppmi():
    c = QuijoteXConfig.tiny_smoke()
    bank = ChorusBank(c)
    buckets = hash_ngrams(torch.tensor([1, 5]), c.exact_slots)
    expected = bank.exact(buckets).mean(0)
    actual = bank(torch.tensor([[3, 4, 1, 5]]))[0, -1, : c.d_ch // 2]
    assert torch.equal(actual, expected)


def test_packed_lookup_and_injection_are_causal():
    c = QuijoteXConfig.tiny_smoke()
    bank = ChorusBank(c).eval()
    inject = FactorEngramInjector(c).eval()
    x = torch.randn(1, 10, c.hidden_size)
    ids = torch.tensor([[2, 3, 4, 5, 1, 6, 7, 8, 9, 10]])

    def run(tokens):
        return inject(x, bank(tokens), (tokens == 1).cumsum(1))

    expected = run(ids)
    before = ids.clone()
    before[:, :4] = 12
    assert torch.equal(expected[:, 4:], run(before)[:, 4:])
    after = ids.clone()
    after[:, 7:] = 13
    assert torch.equal(expected[:, :7], run(after)[:, :7])
    assert torch.count_nonzero(bank(ids)[:, 4]) == 0


def test_morph_reads_cross_token_utf8_and_resets_at_spaces_and_eos():
    bank = ChorusBank(QuijoteXConfig.tiny_smoke(vocab_size=256))
    data = b"\x01" + "euskaldunentzako Álava".encode() + b"\x01a"
    pieces, lengths = bank._word_bytes(torch.tensor([list(data)]))
    for i in range(len(data)):
        word = data[: i + 1].rsplit(b" ", 1)[-1].rsplit(b"\x01", 1)[-1]
        assert lengths[0, i].item() == len(word)
        assert bytes(pieces[0, i].tolist()) == word[:6].ljust(6, b"\0") + word[
            -12:
        ].rjust(12, b"\0")


def test_lookup_gradients_reach_exactly_the_touched_buckets():
    c = QuijoteXConfig.tiny_smoke()
    bank = ChorusBank(c)
    head = BilinearEngramToLogits(c)
    ids = torch.arange(20).reshape(2, 10)
    x = torch.randn(*ids.shape, c.hidden_size)
    logits = head(x, bank(ids))
    assert logits.shape == (2, 10, c.vocab_size)
    logits.sum().backward()
    touched = bank.touched_indices()
    assert set(touched) == {"exact", "canonical", "morph"}
    for name, table in bank.named_children():
        rows = table.weight.grad.abs().sum(-1).nonzero().flatten()
        assert len(rows) and torch.equal(rows, touched[name])
