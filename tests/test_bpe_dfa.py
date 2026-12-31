import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from phase0.bpe_product_dfa import BPEProductDFA, V
from phase0.corpus import TOKENIZER, token_bytes
from phase0.verify_dfa import _rates, check_merges


@pytest.fixture(scope="module")
def dfa() -> BPEProductDFA:
    return BPEProductDFA.from_tokenizer_json(TOKENIZER)


def test_bpe_oracle():
    result = check_merges(Tokenizer.from_file(str(TOKENIZER)))
    assert result["merge_pairs"] == V - 258
    assert result["merge_mismatches"] == 0


def test_report_counts_the_bits_allowed_by_the_mask(dfa):
    rates, counts = _rates(dfa)
    assert rates["utf8_bans_per_state"][0] == 13 + 66
    ids = torch.tensor([[1, 200, 200, 258, 69, 8, 69, 349]])
    pairs, state, _ = dfa._context(ids)
    assert torch.equal(counts[state, pairs], (~dfa.get_valid_mask(ids)).sum(-1))


def test_whitespace_and_apostrophes(dfa):
    tok = Tokenizer.from_file(str(TOKENIZER))
    for text in [
        "a\n\nx\n \nÀngel",
        " 's 't 'dels 'més 'reial 'veu 'lloc 'sobre 'tots",
        "\n\n\u2009Hola,\xa0mundo\x1c\x1d\x1e\x1f",
    ]:
        ids = torch.tensor([tok.encode(text).ids])
        assert dfa.get_valid_mask(ids[:, :-1]).gather(2, ids[:, 1:, None]).all()
    mask = dfa.get_valid_mask(torch.tensor([[258, 200, 222, 8, 69, 1, 69, 70]]))[0]
    assert not mask[0, [66, 20, 218, 219, 220, 221, 4532]].any()
    assert mask[0, [349, 200, 222, 258]].all()
    assert mask[1, 200] and not mask[2, 66]
    assert mask[4, 7637] and not mask[6, 7637] and not mask[7, 77]
    assert dfa.get_valid_mask(torch.tensor([[69]]))[0, 0, 7637]


def test_utf8_and_rolling_union(dfa):
    vocab = token_bytes(TOKENIZER)
    byte = [vocab.index(bytes([i])) for i in range(256)]
    for prefix, lo, hi in [
        ([0xC2], 0x80, 0xBF),
        ([0xE2], 0x80, 0xBF),
        ([0xF1], 0x80, 0xBF),
        ([0xE0], 0xA0, 0xBF),
        ([0xED], 0x80, 0x9F),
        ([0xF0], 0x90, 0xBF),
        ([0xF4], 0x80, 0x8F),
        ([0xF4, 0x8F, 0x80], 0x80, 0xBF),
    ]:
        mask = dfa.get_valid_mask(torch.tensor([[byte[x] for x in prefix]]))[0, -1]
        assert mask[:2].all()
        assert mask[byte].nonzero().flatten().tolist() == list(range(lo, hi + 1))
    for first in [2962, 8319]:
        mask = dfa.get_valid_mask(torch.tensor([[first, byte[0xAC], 1]]))[0]
        assert mask[0, 66] and mask[0, byte[0xAC]] and not mask[0, 2962]
        assert not mask[1, byte[0xAC]] and mask[1, 66]
    mask = dfa.get_valid_mask(torch.tensor([[byte[0x80], byte[0x80], byte[0x80]]]))[0]
    assert mask[:, 2962].tolist() == [True, False, False]
    assert mask[:, byte[0xAC]].tolist() == [True, True, False]
    assert not mask[:, [byte[0xC0], byte[0xC1], *byte[0xF5:]]].any()


def test_rolling_contraction_flags(dfa):
    for token in [285, 703, 78, 3179, 69]:
        mask = dfa.get_valid_mask(torch.tensor([[token, 8, token, 1, token]]))[0]
        assert torch.equal(mask[0], mask[2])
        assert torch.equal(mask[2], mask[3])
        assert not torch.equal(mask[2], mask[4])


def test_checkpoint_and_causality(dfa, tmp_path):
    assert dfa.pair_valid_bits.shape == (V, 256)
    assert dfa.utf8_valid_bits.shape == (8, 256)
    assert dfa.pair_valid_bits.dtype == dfa.utf8_valid_bits.dtype == torch.int64
    path = tmp_path / "dfa.safetensors"
    save_file(dfa.state_dict(), path)
    restored = BPEProductDFA()
    restored.load_state_dict(load_file(path))
    ids = torch.tensor([[8, 69, 7637, 1, 349, 230], [8319, 222, 66, 1, 349, 230]])
    logits = torch.randn(*ids.shape, V, generator=torch.Generator().manual_seed(7))
    out = dfa.apply_mask(logits, ids)
    assert torch.equal(out, restored.apply_mask(logits, ids))
    assert torch.equal(out.isfinite(), dfa.get_valid_mask(ids))
    assert torch.equal(out[:1, :3], dfa.apply_mask(logits[:1, :3], ids[:1, :3]))
    assert torch.equal(out[1:], dfa.apply_mask(logits[1:], ids[1:]))
    assert torch.equal(out[:, 3:], dfa.apply_mask(logits[:, 3:], ids[:, 3:]))
    assert out.logsumexp(-1).abs().max().item() < 1e-6
