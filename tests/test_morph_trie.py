from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from phase0.corpus import TOKENIZER, VOCAB_SIZE, token_bytes
from phase0.morph_trie import MorphSuffixTrie


@pytest.fixture(scope="module")
def alphabet() -> dict[bytes, int]:
    return {raw: i for i, raw in enumerate(token_bytes())}


def byte_row(text: str, alphabet: dict[bytes, int]) -> list[int]:
    return [alphabet[bytes([b])] for b in text.encode()]


def test_counts_match_byte_suffix_reference(alphabet: dict[bytes, int]) -> None:
    words = ["disposiciones", "dispositivos", "etxearekin", "Galícia", "ξιον"]
    text = " " + " ".join(words * 3)
    ids = torch.tensor([byte_row(text, alphabet)])
    trie = MorphSuffixTrie.build_from_tokens(ids, min_count=2)
    expected: dict[bytes, Counter[int]] = defaultdict(Counter)
    for word in words * 3:
        raw = (" " + word).encode()
        for i in range(2, len(raw)):
            for n in range(2, min(12, i) + 1):
                expected[raw[i - n : i]][alphabet[raw[i : i + 1]]] += 1
    assert trie.totals.numel() == len(expected)
    for key, counts in expected.items():
        assert trie.continuations(key) == counts
    assert trie.continuations(b"disposiciones") == {}
    assert trie.continuations(b" ") == {}
    assert trie.continuations(b"\x20d")


def test_top_eight_backoff_and_prefix(alphabet: dict[bytes, int]) -> None:
    rows = np.array([byte_row(" ab" + letter, alphabet) for letter in "abcdefghijk"])
    trie = MorphSuffixTrie.build_from_tokens(rows, n_rows=10, min_count=5)
    top = sorted(rows[:10, -1])[:8]
    assert list(trie.continuations(b" ab")) == top
    ids = torch.tensor(rows[:1, :-1])
    base = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    probs = trie.query_batch(ids, base)
    expected = base[0, -1].clone()
    mask = trie.continuation_mask
    expected[mask] *= 0.6
    expected[top] += base[0, -1, mask].sum() / 20
    torch.testing.assert_close(probs[0, -1], expected)
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(ids, dtype=torch.float))
    empty = MorphSuffixTrie.build_from_tokens(rows, n_rows=0)
    assert torch.equal(empty.query_batch(ids, base), base)
    assert MorphSuffixTrie.build_from_tokens(rows, n_rows=4).totals.numel() == 0


@pytest.mark.parametrize("word,ending", [(" lanen", "gatik"), (" bertako", "entzat")])
def test_preserve_word_endings(word, ending):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    prefix = tokenizer.encode(word).ids
    sequence = tokenizer.encode(word + ending).ids
    assert sequence[:-1] == prefix
    trie = MorphSuffixTrie.build_from_tokens(np.array([sequence] * 30))
    ids = torch.tensor([prefix])
    p = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    out = trie.query_batch(ids, p)
    for text in (" artean", ",", ".", "  ", "2"):
        i = tokenizer.encode(text).ids[0]
        assert out[0, -1, i] == p[0, -1, i]
    assert out[0, -1, sequence[-1]] > p[0, -1, sequence[-1]]
    torch.testing.assert_close(out.sum(-1), torch.ones_like(ids, dtype=torch.float))
    assert torch.equal(
        out[..., ~trie.continuation_mask], p[..., ~trie.continuation_mask]
    )


def test_round_trip_causality_and_reset(
    alphabet: dict[bytes, int], tmp_path: Path
) -> None:
    abc = byte_row("abcdef", alphabet)
    corpus = np.array([abc * 3, abc * 3], dtype=np.uint16)
    trie = MorphSuffixTrie.build_from_tokens(corpus, min_count=1)
    trie.save_pretrained(tmp_path)
    loaded = MorphSuffixTrie.from_pretrained(tmp_path).to("cuda")
    for name, value in trie.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name])
    ids = torch.tensor([abc + [1] + abc, abc + [0] + abc])
    base = torch.rand(*ids.shape, VOCAB_SIZE).softmax(-1)
    probs = loaded.query_batch(ids, base)
    assert torch.equal(probs[0, :6], trie.query_batch(ids[:1, :6], base[:1, :6])[0])
    assert torch.equal(probs[:, 7:], trie.query_batch(ids[:, 7:], base[:, 7:]))
    assert torch.equal(probs[:, 6:8], base[:, 6:8])
    assert not torch.equal(probs[:, 1], base[:, 1])


def test_boundaries_and_validation(alphabet: dict[bytes, int]) -> None:
    rows = np.array([byte_row("ab.ß", alphabet)] * 5)
    trie = MorphSuffixTrie.build_from_tokens(rows)
    assert trie.continuations(b"ab") == {}
    with pytest.raises(ValueError):
        MorphSuffixTrie.build_from_tokens(rows, n_rows=6)
    with pytest.raises(ValueError):
        MorphSuffixTrie.build_from_tokens(np.array([[0, -1]]))
    with pytest.raises(ValueError):
        trie.query_sparse(torch.tensor([[VOCAB_SIZE]]))
    state = trie.state_dict()
    state["roots"] = state["roots"][:-1]
    with pytest.raises(ValueError):
        MorphSuffixTrie(**state)


def test_real_bpe_stream_matches_character_boundaries() -> None:
    text = " Gipuzkoako lagunarekin 'dels ξιον𐐒𐐒🧑‍🍳你好! açòΣβ\n\tcançons"
    ids = Tokenizer.from_file(str(TOKENIZER)).encode(text).ids
    trie = MorphSuffixTrie.build_from_tokens(np.array([ids]), min_count=1)
    vocab = token_bytes()
    raw = text.encode()
    labels = b"".join(
        (b"L" if c.isalpha() else b" " if c == " " else b".") * len(c.encode())
        for c in text
    )
    expected: dict[bytes, Counter[int]] = defaultdict(Counter)
    i = 0
    for token, target in pairwise(ids):
        i += len(vocab[token])
        if labels[i - 1 : i + 1] != b"LL":
            continue
        for n in range(2, min(12, i) + 1):
            key = labels[i - n : i]
            if b"." in key or b" " in key[1:]:
                break
            expected[raw[i - n : i]][target] += 1
    assert len(trie.totals) == len(expected)
    for key, counts in expected.items():
        assert trie.continuations(key) == counts


def test_morph_smoothing(alphabet, monkeypatch):
    ids = torch.tensor([byte_row(" abcd", alphabet)] * 6)
    idx = MorphSuffixTrie.build_from_tokens(ids)
    p = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    old = idx.query_batch(ids, p)
    assert torch.equal(old, idx.query_batch(ids, p, theta_morph=0))
    new = idx.query_batch(ids, p, theta_morph=16)
    assert 0 < (new - p).abs().max() < (old - p).abs().max()
    monkeypatch.setattr("phase0.morph_trie._native", lambda: None)
    torch.testing.assert_close(new, idx.query_batch(ids, p, theta_morph=16))
