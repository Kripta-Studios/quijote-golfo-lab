import numpy as np
import pytest
from scipy.sparse import csr_matrix

from quijote_x.ppmi_svd_init import ngrams, positive_pmi, train_rows


def test_pack_has_no_cross_document_or_row_grams():
    rows = np.array([[2, 1, 4, 5, 6], [7, 8, 9, 10, 11]], dtype=np.uint16)
    pairs = [
        (int(g), int(t))
        for keys, targets in ngrams(rows)
        for g, t in zip(keys, targets, strict=True)
    ]

    def pack(*tokens: int) -> int:
        result = 1
        for token in tokens:
            result = (result << 14) | token
        return result

    assert pairs == [
        (pack(1, 4), 5),
        (pack(4, 5), 6),
        (pack(7, 8), 9),
        (pack(8, 9), 10),
        (pack(9, 10), 11),
        (pack(1, 4, 5), 6),
        (pack(7, 8, 9), 10),
        (pack(8, 9, 10), 11),
        (pack(7, 8, 9, 10), 11),
    ]


def test_reject_other_shards_before_opening(tmp_path):
    with pytest.raises(ValueError, match="train"):
        next(train_rows(tmp_path / "train-00001-of-00004.parquet"))


@pytest.mark.parametrize(("preset", "rank"), [("mini", 128), ("golfo", 192)])
def test_preset_output_path_and_table_widths(tmp_path, monkeypatch, preset, rank):
    import sys
    from functools import partial
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import load_file

    from quijote_x import ppmi_svd_init as init

    tokenizer = Path(init.__file__).with_name("spanislm_vocab.json")
    monkeypatch.chdir(tmp_path)
    tokens = np.random.default_rng(42).integers(2, 60, 1001, dtype=np.uint16)
    pq.write_table(pa.table({"tokens": pa.array([tokens])}), init.SHARD)
    small = partial(init.PRESETS[preset], exact_slots=512, canonical_slots=256)
    monkeypatch.setitem(init.PRESETS, preset, small)
    args = ["ppmi_svd_init", init.SHARD, str(tokenizer)]
    if preset == "golfo":
        args.extend(["--preset", preset])
    monkeypatch.setattr(sys, "argv", args)
    init.main()
    state = load_file(f"artifacts/quijote_x/ppmi_svd_{preset}.safetensors")
    assert state["exact.weight"].shape == (512, rank)
    assert state["canonical.weight"].shape == (256, rank // 2)


def test_pmi_matches_hand_calculation():
    counts = csr_matrix([[3, 1, 0], [1, 3, 0]], dtype=np.float32)
    result = positive_pmi(counts)
    np.testing.assert_allclose(
        result.toarray(), [[np.log(1.5), 0, 0], [0, np.log(1.5), 0]], atol=1e-6
    )
    assert result.nnz == 2


def test_external_top_matches_naive_counts(tmp_path):
    import collections

    import pyarrow as pa
    import pyarrow.parquet as pq

    from quijote_x.ppmi_svd_init import SHARD, count_matrix, partition, top_contexts

    rng = np.random.default_rng(42)
    rows = rng.integers(1, 21, size=(3, 1001), dtype=np.uint16)
    shard = tmp_path / SHARD
    pq.write_table(pa.table({"tokens": pa.array(list(rows))}), shard)
    partition(shard, tmp_path)
    contexts = top_contexts(tmp_path, 200)
    distribution = count_matrix(tmp_path, contexts)
    table = collections.defaultdict(collections.Counter)
    for keys, values in ngrams(rows):
        for key, value in zip(keys, values, strict=True):
            table[int(key)][int(value)] += 1
    expected = sorted(table, key=lambda x: (-table[x].total(), x))[:200]
    assert set(contexts[:, 0]) == set(expected)
    for row, key in enumerate(contexts[:, 0]):
        got = distribution[row]
        assert dict(zip(got.indices, got.data, strict=True)) == table[int(key)]


def test_spectral_rows_and_buckets():
    import torch

    from quijote_x.chorus_engram import hash_ngrams
    from quijote_x.ppmi_svd_init import bucket_table, spectral_rows

    matrix = csr_matrix(np.diag(np.array([1.0, 4.0, 9.0], dtype=np.float32)))
    vectors = spectral_rows(matrix, 2, seed=2)
    torch.testing.assert_close(
        vectors @ vectors.T, torch.diag(torch.tensor([0.0, 4.0, 9.0]))
    )
    grams = torch.tensor([[2, 3], [4, 5], [6, 7]])
    keys = ((1 << 28) | grams[:, 0] << 14 | grams[:, 1]).numpy().astype(np.uint64)
    generator = torch.Generator().manual_seed(7)
    weights = bucket_table(keys, vectors, 256, generator)
    torch.testing.assert_close(weights.std(), torch.tensor(0.02))
    ids = hash_ngrams(grams, 256)
    torch.testing.assert_close(weights[ids[:, 0]], weights[ids[:, 1]])
    classes = torch.arange(8)
    classes[6:] = classes[4:6]
    canonical = bucket_table(keys, vectors, 256, generator, classes)
    torch.testing.assert_close(canonical.std(), torch.tensor(0.02))
    expected = vectors[1:].mean(0)
    observed = canonical[ids[1, 0]]
    torch.testing.assert_close(observed / observed.norm(), expected / expected.norm())
