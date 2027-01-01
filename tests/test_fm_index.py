from collections import Counter

import numpy as np
import pytest
import torch

from phase0.corpus import VOCAB_SIZE, token_bytes
from phase0.fm_index import (
    CanonicalFMIndex,
    HybridFMIndex,
    WaveletFMIndex,
    canonical_map,
)


def brute(rows, context):
    return Counter(
        int(row[i])
        for row in rows
        for i in range(len(context), len(row))
        if list(row[i - len(context) : i]) == list(context) and row[i] > 0
    )


@pytest.mark.parametrize("width", [1, 9, 511, 512, 520])
def test_substrings(width, tmp_path):
    rows = np.random.default_rng(width).integers(1, 12, size=(6, width))
    rows[0, -1] = 16383
    index = WaveletFMIndex.build_from_tokens(rows)
    index.save_pretrained(tmp_path)
    other = WaveletFMIndex.from_pretrained(tmp_path)
    assert all(x.device.type == "cpu" for x in other.to("cuda").buffers())
    for context in [[2], [3, 5], [2, 2, 2], [16383], [11], [8, 2]]:
        expected = brute(rows, context)
        assert index.counts(context) == expected
        assert other.counts(context) == expected
        assert other.counts(context, top_k=2) == dict(
            sorted(expected.items(), key=lambda p: (-p[1], p[0]))[:2]
        )


def test_class_map():
    mapping = canonical_map()
    vocab = {raw: i for i, raw in enumerate(token_bytes())}
    assert mapping.max() == 12502
    assert mapping[vocab[b" A"]] == mapping[vocab["á".encode()]]
    assert mapping[vocab["º".encode()]] != mapping[vocab[b"o"]]


def test_strict_prefix():
    rows = [[2, 3, 4, 1, 3], [2, 3, 6, 3, 7]]
    idx = WaveletFMIndex.build_from_tokens(rows, n_rows=1)
    assert idx.counts([2, 3]) == {4: 1}
    assert idx.counts([3]) == {4: 1}
    assert idx.counts([2, 1, 3]) == {4: 1}
    assert not idx.counts([1])
    assert idx.counts([4]) == {1: 1}


@pytest.mark.parametrize("cls", [WaveletFMIndex, CanonicalFMIndex])
def test_query(cls):
    rows = [[2, 3, 4, 1, 3], [2, 3, 6, 3, 7]]
    idx = cls.build_from_tokens(rows)
    ids = torch.tensor([[2, 3, 4, 1, 3], [2, 3, 6, 3, 7]])
    base = torch.full((2, 5, VOCAB_SIZE), 1 / VOCAB_SIZE)
    out = idx.query_batch(ids, base)
    assert torch.equal(out[:1, :2], idx.query_batch(ids[:1, :2], base[:1, :2]))
    assert torch.equal(out[0, 3], base[0, 3])
    assert torch.equal(out[:1, 4:], idx.query_batch(ids[:1, 4:], base[:1, 4:]))
    torch.testing.assert_close(out.sum(-1), torch.ones_like(ids, dtype=torch.float32))
    assert out[0, 1, 4] > out[0, 1, 7] > out[0, 1, 8]


@pytest.mark.parametrize("top_k,order,theta", [(None, 6, 1), (3, 2, 0), (1, 5, 0.25)])
def test_smoothing_matches_each_suffix(top_k, order, theta):
    rows = np.random.default_rng(16).integers(1, 8, (10, 18))
    idx = WaveletFMIndex.build_from_tokens(rows)
    ids = torch.tensor(rows[:2])
    base = torch.rand(
        (*ids.shape, VOCAB_SIZE), generator=torch.Generator().manual_seed(7)
    )
    base /= base.sum(-1, keepdim=True)
    actual = idx.query_batch(ids, base, max_order=order, top_k=top_k, theta=theta)
    for row, prior, output in zip(ids.tolist(), base, actual, strict=True):
        context = []
        for token, p, result in zip(row, prior, output, strict=True):
            context = context + [token] if token > 1 else []
            expected = p.double()
            for n in range(1, min(order, len(context)) + 1):
                counts = brute(rows, context[-n:])
                if not counts:
                    continue
                keys = sorted(counts, key=lambda t: (-counts[t], t))[:top_k]
                add = torch.zeros_like(expected)
                for t in keys:
                    add[t] = (counts[t] - 0.5) / (sum(counts.values()) + theta)
                expected = add + (1 - add.sum()) * expected
            torch.testing.assert_close(result, expected.float(), atol=2e-7, rtol=1e-6)


def test_epoch_selection_subtracts_before_pruning():
    rows = [[3, 4, 50 + i, 3, 4, 5 + i % 3] for i in range(20)]
    bank = HybridFMIndex.build_from_tokens(rows)
    ids = torch.tensor([[3, 4, 51, 3, 4, 6]])
    base = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    for block in (0, 1, 7, 19):
        for epoch in (1, 2):
            subset = rows[:block] if epoch == 1 else rows[:block] + rows[block + 1 :]
            provider = bank.for_block(block, epoch=epoch)
            assert provider.counts([3, 4]) == brute(subset, [3, 4])
            assert 50 + block not in provider.counts([3, 4])
            expected = WaveletFMIndex.build_from_tokens(
                np.asarray(subset).reshape(-1, 6)
            )
            for k in (1, 64, None):
                assert torch.equal(
                    provider.query_batch(ids, base, top_k=k),
                    expected.query_batch(ids, base, top_k=k),
                )


def test_disaggregate_with_neural_odds_and_empty_class():
    vocab = {raw: i for i, raw in enumerate(token_bytes())}
    a, b = vocab[b"A"], vocab[b" a"]
    idx = CanonicalFMIndex.build_from_tokens([[2, a], [2, b]])
    ids = torch.tensor([[2, 2]])
    base = torch.zeros(1, 2, VOCAB_SIZE)
    base[0, 0, a], base[0, 0, b], base[0, 1, 3] = 0.25, 0.75, 1.0
    output = idx.query_batch(ids, base)
    assert output[0, 0, b] == 3 * output[0, 0, a]
    assert output[0, 1, b] == output[0, 1, a] > 0
    torch.testing.assert_close(output.sum(-1), torch.ones_like(ids, dtype=torch.float))
    torch.testing.assert_close(output, idx.query_batch(ids, base.requires_grad_()))


def test_no_cross_chunk_or_batch_leak():
    ids = torch.randint(2, 20, (2, 143), generator=torch.Generator().manual_seed(3))
    idx = WaveletFMIndex.build_from_tokens(ids)
    base = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    out = idx.query_batch(ids, base)
    assert torch.equal(out[:1, :129], idx.query_batch(ids[:1, :129], base[:1, :129]))
    changed = ids.clone()
    changed[:, 129:] = 1
    assert torch.equal(out[:, :129], idx.query_batch(changed, base)[:, :129])
    assert torch.equal(out, idx.query_batch(ids, base))


@pytest.mark.parametrize("cls", [WaveletFMIndex, CanonicalFMIndex])
def test_sparse_composition_matches_cpu_and_preserves_gradients(cls):
    rows = torch.randint(1, 64, (5, 80), generator=torch.Generator().manual_seed(5))
    idx = cls.build_from_tokens(rows)
    base = torch.rand(1, 80, VOCAB_SIZE).softmax(-1)
    for k in (1, 64, None):
        cpu = idx.query_batch(rows[:1], base, theta=0, discount=0, top_k=k)
        p = base.detach().requires_grad_()
        mixed = idx.query_batch(rows[:1], p, theta=0, discount=0, top_k=k)
        torch.testing.assert_close(mixed, cpu, atol=2e-7, rtol=1e-6)
        mixed.sum().backward()
        assert p.grad.isfinite().all()


def test_rejects_malformed_checkpoint_and_prefix():
    with pytest.raises(ValueError):
        WaveletFMIndex.build_from_tokens([[2, 3]], n_rows=2)
    with pytest.raises(ValueError):
        WaveletFMIndex.build_from_tokens([[2, 16384]])
    state = WaveletFMIndex.build_from_tokens([[2, 3]]).state_dict()
    with pytest.raises(ValueError):
        CanonicalFMIndex(**state)
    state["ranks"] = state["ranks"].short()
    with pytest.raises(ValueError):
        WaveletFMIndex(**state)
    assert not WaveletFMIndex.build_from_tokens([[2, 3]], n_rows=0).counts([2])


@pytest.mark.parametrize("cls", [WaveletFMIndex, CanonicalFMIndex])
@pytest.mark.parametrize("minimum", [1, 3, 5, 8])
def test_min_order_parity(cls, minimum, monkeypatch):
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3]])
    idx = cls.build_from_tokens(ids)
    p = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    expected = idx.query_batch(ids, p, min_order=minimum)
    if minimum == 1:
        assert torch.equal(expected, idx.query_batch(ids, p))
    assert torch.equal(expected[:, : minimum - 1], p[:, : minimum - 1])
    assert not torch.equal(expected[:, 7], p[:, 7])
    monkeypatch.setattr("phase0.fm_index._queries", lambda: None)
    actual = idx.query_batch(ids, p, min_order=minimum)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
