from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from train import dist_align
from train.dist_align import LANGS, WIDTH, Alignment
from train.rows import ParquetRows


def _paths(directory: Path) -> list[Path]:
    return [directory / f"train-{i:05d}-of-00004.parquet" for i in range(4)]


@pytest.fixture
def shards(tmp_path):
    paths = _paths(tmp_path)
    for i, path in enumerate(paths):
        pq.write_table(
            pa.table({"tokens": [[v] * WIDTH for v in range(3 * i, 3 * i + 3)]}),
            path,
            row_group_size=2,
        )
    return paths


def test_absolute_cursor_across_groups_shards_and_epochs(shards):
    stream = ParquetRows(shards)
    assert len(stream) == 12
    expected = np.arange(2, 31) % len(stream)
    np.testing.assert_array_equal(
        stream.read(2, 29, 2), np.repeat(expected[:, None], 3, 1)
    )
    np.testing.assert_array_equal(stream.read(23, 3, 1)[:, 0], [11, 0, 1])
    np.testing.assert_array_equal(stream.unigrams(12).numpy(), np.full(12, WIDTH))


def test_limit_excludes_validation_rows_from_epoch_and_unigrams(shards):
    stream = ParquetRows(shards[0], limit=1)
    assert len(stream) == 1
    np.testing.assert_array_equal(stream.read(0, 4, 4), np.zeros((4, 5)))
    np.testing.assert_array_equal(stream.unigrams(3).numpy(), [WIDTH, 0, 0])
    for bad in (0, -1, 4):
        with pytest.raises(ValueError):
            ParquetRows(shards[0], limit=bad)


def test_reject_shuffled_incomplete_duplicate_or_heldout_before_read(tmp_path):
    paths = _paths(tmp_path)
    for invalid in (
        paths[::-1],
        paths[:3],
        paths[:2] * 2,
        [paths[1]],
        _paths(tmp_path / "bpb_heldout"),
    ):
        with pytest.raises(ValueError, match="train shard"):
            ParquetRows(invalid)
        with pytest.raises(ValueError, match="train shard"):
            dist_align.build(invalid, tmp_path / "tokenizer.json")


def test_unit_weights_and_prefix_preserve_segment_boundaries(tmp_path):
    meta = Alignment.from_segments(
        [0, 2, 3, 4],
        [2, WIDTH, WIDTH, WIDTH],
        [1, 2, 3, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    )
    subset = meta.prefix(2).unweighted()
    assert subset.has_labels
    neutral = Alignment.neutral(3).prefix(2)
    path = tmp_path / "neutral.npz"
    neutral.save(path)
    assert not Alignment.load(path).has_labels
    np.savez(path, **{k: v for k, v in vars(meta).items() if k != "has_labels"})
    assert Alignment.load(path).has_labels
    assert len(subset) == 2
    assert subset.ends.tolist() == [2, WIDTH, WIDTH]
    with pytest.raises(ValueError):
        meta.prefix(4)
    with pytest.raises(IndexError):
        subset.batch(np.array([2]), 1, 0)
    for golfo in (False, True):
        for u in (0.1, 0.3, 0.8):
            rows = np.array([0, 1])
            lang, wiki, gaz, weights = subset.batch(rows, 2, u, golfo)
            assert lang.tolist() == [[1, 2], [3, 3]]
            assert wiki.tolist() == [[0, 1], [0, 0]]
            assert gaz.tolist() == [[0, 0], [1, 1]]
            assert np.all(weights == 1)
            assert np.all(neutral.batch(rows, 1000, u, golfo)[3] == 1)
    assert not np.all(meta.weights == 1)


def test_golfo_scores_each_shard_with_shared_heads_in_order(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    pieces = [
        "bos",
        "eos",
        " los",
        " dels",
        " unha",
        " eta",
        " real decreto ",
        " wiki ",
        " web ",
    ]
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(WordLevel({p: i for i, p in enumerate(pieces)})).save(str(tokenizer))
    n = 200
    monkeypatch.setattr(dist_align, "ROWS_PER_SHARD", n)
    paths = _paths(tmp_path)
    expected = []
    for i, path in enumerate(paths):
        lang = (np.arange(n) + i) % 4
        expected.extend(lang)
        wiki = np.arange(n) % 5 == 0
        tokens = np.full((n, WIDTH), 8, np.uint16)
        tokens[:, :500] = lang[:, None] + 2
        tokens[wiki, 500:] = 7
        tokens[1, 500:] = 6
        pq.write_table(
            pa.table(
                {
                    "tokens": tokens.tolist(),
                    "lang": np.array(LANGS)[lang],
                    "source": np.where(wiki, "wiki", "web"),
                }
            ),
            path,
            row_group_size=17,
        )
    segments = dist_align.build(paths, tokenizer)
    np.testing.assert_array_equal(segments.declared, expected)
    np.testing.assert_array_equal(segments.lang, expected)
    assert segments.counts.tolist() == [1] * (4 * n)
    assert np.isfinite(segments.wiki).all()
