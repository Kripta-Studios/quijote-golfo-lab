from collections import Counter

import pyarrow.parquet as pq
import pytest
import torch

from phase0.causal_dawg import CausalDAWG, suffix_lengths
from phase0.dev_mirror import SHARD


def trie(ids: list[int], base: torch.Tensor, d: float, theta: float) -> torch.Tensor:
    history = []
    root = {}
    result = base.clone()
    for t, token in enumerate(ids):
        if token == 1:
            history = []
            root = {}
        elif history:
            node = root
            for key in [None, *reversed(history[-24:])]:
                counters, node = node.setdefault(key, (Counter(), {}))
                counters[token] += 1
        history.append(token)
        node = root
        for m, key in enumerate([None, *reversed(history[-24:])]):
            if key not in node:
                break
            counts, node = node[key]
            if m in (1, 2, 3, 4, 6, 10, 16, 24):
                denom = sum(counts.values()) + theta
                result[t] *= (theta + d * len(counts)) / denom
                for word, count in counts.items():
                    result[t, word] += (count - d) / denom
    return result


def test_full_ladder():
    ids = torch.zeros(1, 1000, dtype=torch.long)
    got = suffix_lengths(ids)
    index = torch.arange(1000)
    expected = torch.where(index[:, None] > index, index + 1, 0)
    torch.testing.assert_close(got[0].long(), expected)


@pytest.mark.parametrize(
    "sentence",
    [
        "O galego de Galicia, o galego de Galicia.",
        "Euskaraz hitz egin nahi dut. Euskaraz hitz egin.",
        "La llengua d'Andorra i la llengua d'Andorra.",
        "En un lugar de la Mancha, de cuyo nombre no quiero acordarme.",
    ],
)
def test_iberian_trie(sentence):
    row = list(sentence.encode()) * 2 + [1, 1] + [4, 3, 4, 3] * 16
    ids = torch.tensor([row, row[::-1]])
    base = torch.randn(*ids.shape, 256).softmax(-1).requires_grad_()
    got = CausalDAWG(discount=0.45, theta=1.5)(ids, base)
    assert not got.requires_grad
    for i, tokens in enumerate(ids.tolist()):
        want = trie(tokens, base[i].detach(), 0.45, 1.5)
        torch.testing.assert_close(got[i], want, atol=2e-7, rtol=2e-6)
    assert torch.equal(got[ids == 1], base[ids == 1])


@pytest.mark.skipif(not SHARD.is_file(), reason="Minigolfo training shard unavailable")
def test_real_iberian_trie():
    rows = pq.ParquetFile(SHARD).read_row_group(0)
    for language in ("es", "ca", "gl", "eu"):
        i = next(
            idx
            for idx, lang in enumerate(rows["lang"])
            if lang.as_py() == language and rows["source"][idx].as_py() == "wiki"
        )
        tokens = rows["tokens"][i].as_py()[:256]
        base = torch.full((1, len(tokens), 16384), 1 / 16384)
        got = CausalDAWG()(torch.tensor([tokens]), base)
        want = trie(tokens, base[0], 0.75, 10.0)
        torch.testing.assert_close(got[0], want, atol=2e-7, rtol=2e-6)


def test_dawg_batch_reset_and_future():
    ids = torch.randint(0, 10, (5, 50))
    ids[:, 24] = 1
    base = torch.rand(5, 50, 10).softmax(-1)
    dawg = CausalDAWG()
    got = dawg(ids, base)
    changed = ids.clone()
    changed[0, :24] = 0
    changed[1, 24:] = 0
    changed[2] = 0
    altered = dawg(changed, base)
    assert torch.equal(got[0, 24:], altered[0, 24:])
    assert torch.equal(got[1, :24], altered[1, :24])
    assert torch.equal(got[3:], altered[3:])
    torch.testing.assert_close(got.sum(-1), torch.ones_like(ids, dtype=torch.float))
    assert torch.equal(got, dawg(ids, base.clone(), inplace=True))
