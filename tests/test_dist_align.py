import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from train.dist_align import (
    GAZETTE,
    WIDTH,
    Alignment,
    _calibrate,
    _features,
    _lengths,
    _split,
    build,
)


def test_repeated_tokens_do_not_corrupt_segment_edges():
    rows = np.zeros((2, WIDTH), np.uint16)
    rows[0, [0, 3, 4]] = 1
    rows[1, -1] = 1
    batch = pa.record_batch({"tokens": rows.tolist()})
    pointers, edges, counts, _, _ = _features(batch, ["abc", ""])
    np.testing.assert_array_equal(pointers, [0, 4, 5])
    np.testing.assert_array_equal(edges, [0, 1, 4, 5, WIDTH, 2 * WIDTH])
    np.testing.assert_array_equal(counts.sum(1).A1, np.diff(edges))


def test_eos_labels_wrap_and_phase_selection(tmp_path):
    data = np.array([[0, 1, 2, 1, 3], [1, 4, 3, 2, 1]])
    pointers, edges = _split(data)
    ends = (edges[1:] - 1) % data.shape[1] + 1
    labels = [0, 1, 2, 1, 3]
    meta = Alignment.from_segments(pointers, ends, labels, [1, 0, 1, 1, 0], np.zeros(5))
    np.testing.assert_array_equal(_lengths(pointers, ends), [1, 2, 1, 0, 4])
    path = tmp_path / "align.npz"
    meta.save(path)
    saved = Alignment.load(path)
    assert len(saved) == 2
    for i, u in enumerate((0.1, 0.4, 0.92)):
        lang, wiki, gaz, weights = saved.batch(np.array([1, 0, 1]), 4, u, golfo=True)
        assert (
            lang.dtype == np.uint8
            and wiki.dtype == gaz.dtype == weights.dtype == np.float32
        )
        np.testing.assert_array_equal(lang, [[3] * 4, [0, 1, 1, 2], [3] * 4])
        np.testing.assert_array_equal(wiki[1], [1, 0, 0, 1])
        np.testing.assert_array_equal(gaz, np.zeros_like(gaz))
        assert 0.64999 < weights.mean() < 1.50001
        expected = saved.row_weights[1, i, [1, 0, 1]]
        np.testing.assert_allclose(
            weights.mean(1) / weights.mean(), expected / expected.mean(), atol=0.002
        )
    with pytest.raises(IndexError):
        saved.batch(np.array([-1]), 4, 0)
    with pytest.raises(ValueError):
        saved.batch(np.array([0]), 5, 0)


@pytest.mark.parametrize(
    "needle",
    [
        "artículo",
        "article",
        "artigo",
        "artikulua",
        "disposición",
        "disposició",
        "xedapen",
        "real decreto",
        "dekretua",
        "resolución",
        "resolució",
        "ebazpena",
        "boe",
        "dogc",
        "dog",
        "bopv",
        "ehaa",
        "ley 1/2001",
        "llei 13/2020",
        "lei 5/2023",
        "legea 3/2004",
    ],
)
def test_gazette_markers(needle):
    assert (
        pc.count_substring_regex(pa.array([" " + needle + "."]), GAZETTE)[0].as_py()
        == 1
    )


def test_pu_prior_after_clipping():
    lengths = np.array([3, 23, 24])
    p = _calibrate(np.array([1.3, 0.1, 0.04]), lengths)
    assert np.average(p, weights=lengths) == pytest.approx(0.2)
    assert p[0] == 1 and p[0] > p[1] > p[2] > 0


def test_reject_other_shards_before_opening_them(tmp_path):
    with pytest.raises(ValueError, match="train shard"):
        build(tmp_path / "test.parquet", tmp_path / "tokenizer.json")


def test_snis_controls_variance_and_homogeneous_batches():
    lang = np.repeat([0, 1, 2, 3], [70, 10, 10, 10])
    wiki = np.tile([0, 0, 0, 0, 1], 20)
    gaz = np.zeros(100)
    gaz[-1] = 1
    meta = Alignment.from_segments(np.arange(101), np.full(100, WIDTH), lang, wiki, gaz)
    for i, u in enumerate((0, 0.4, 0.9)):
        w = meta.weights[0, i].astype(float)
        assert w.mean() == pytest.approx(1, abs=0.001)
        assert w.mean() ** 2 / np.mean(w * w) >= (0.85, 0.6, 0.42)[i]
        for idx in np.argmin(w), np.argmax(w):
            batch = meta.batch(np.full(24, idx), 1000, u)[3]
            assert 0.65 <= batch.mean(dtype=float) <= 1.5


def test_three_heads_on_packed_rows():
    from train.dist_align import LANGS, _fit, _predict

    pieces = [
        "",
        "",
        " los",
        " dels",
        " unha",
        " eta",
        " real decreto ",
        " wiki ",
        " web ",
    ]
    lang = np.arange(200) % 4
    src = np.arange(200) % 5 == 0
    tokens = np.full((200, WIDTH), 8, np.uint16)
    tokens[:, :500] = lang[:, None] + 2
    tokens[src, 500:] = 7
    tokens[1, 500:] = 6
    batch = pa.record_batch(
        {
            "tokens": tokens.tolist(),
            "lang": np.array(LANGS)[lang],
            "source": np.where(src, "wiki", "web"),
        }
    )
    first = _predict(batch, pieces, _fit(batch, pieces))
    second = _predict(batch, pieces, _fit(batch, pieces))
    np.testing.assert_array_equal(first.raw, lang)
    assert first.wiki[src].min() > first.wiki[~src].max()
    assert first.gaz.argmax() == 1
    for p, q in zip(first, second, strict=True):
        np.testing.assert_array_equal(p, q)


def test_corrupt_alignment_rejected_before_training(tmp_path):
    a = Alignment.from_segments([0, 2], [9, 1001], [0, 2], [1, 0], [0, 1])
    path = tmp_path / "metadata.npz"
    a.p_wiki[0] = np.nan
    a.save(path)
    with pytest.raises(ValueError, match="probabilit"):
        Alignment.load(path)
    a.p_wiki[0] = 1
    a.ends[1] = 5
    a.save(path)
    with pytest.raises(ValueError, match="boundar"):
        Alignment.load(path)
