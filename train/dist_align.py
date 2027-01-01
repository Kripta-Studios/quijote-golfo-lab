"""Segment scoring over one or four ordered training shards."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from train.rows import ROWS_PER_SHARD, WIDTH, ordered_shards

if TYPE_CHECKING:
    from pyarrow import RecordBatch
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import SGDClassifier


class _Heads(NamedTuple):
    language: np.ndarray
    tfidf: TfidfTransformer
    wiki: SGDClassifier
    propensity: float
    gaz: SGDClassifier


class _Segments(NamedTuple):
    counts: np.ndarray
    ends: np.ndarray
    lang: np.ndarray
    wiki: np.ndarray
    gaz: np.ndarray
    declared: np.ndarray
    raw: np.ndarray


LANGS = ("es", "ca", "gl", "eu")
SEED = 101
GAZETTE = (
    r"\b(?:artículo|article|artigo|artikulua|disposición|disposicións|"
    r"xedapen\w*|real decreto|reial decret|real decreto lei|dekretua|resolución|"
    r"ebazpena|boe|dogc|dog|bopv|ehaa|(?:ley|llei|lei|legea)\s*\d+/\d{4})\b"
    # RE2's word boundaries only consider ASCII word characters.
    r"|\b(?:disposició|resolució)(?:[^\p{L}]|$)"
)
IBERIAN = (
    r"\b(?:boe|dogc|dog|bopv|ehaa|real decreto|reial decret|xunta de galicia|"
    r"generalitat|artikulua|xedapen|boletín oficial del estado|comunidad autónoma)\b"
)
MARKERS = (
    "los las del es por para con como más su pero sus donde fue cuando desde hay también esta sin ya han según",
    "els les amb dels per és com més seva aquest però aquesta també seu als són hi pel des fins això anys molt",
    "os as dos das do da unha máis súa seu ao na tamén foi polo pola nos nas son este hai entre están outros anos nun",
    "eta da ez ere bat dira izan du duen edo nahi zen den hau egin zuen dela ditu bere dute baina dago",
)


def _split(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row pointers and flat token boundaries. EOS closes its segment."""
    last = tokens == 1
    last[:, -1] = True
    offsets = np.r_[0, last.sum(1)].cumsum(dtype=np.int32)
    edges = np.r_[0, np.flatnonzero(last) + 1].astype(np.int32)
    return offsets, edges


def _features(
    batch: RecordBatch, pieces: list[str]
) -> tuple[np.ndarray, np.ndarray, csr_matrix, np.ndarray, np.ndarray]:
    import pyarrow as pa
    import pyarrow.compute as pc
    from scipy.sparse import csr_matrix

    column = batch.column("tokens")
    if not pc.all(pc.equal(pc.list_value_length(column), WIDTH)).as_py():
        raise ValueError(f"expected {WIDTH} token rows")
    tokens = column.flatten().to_numpy().reshape(-1, WIDTH)
    offsets, edges = _split(tokens)
    ids = tokens.ravel()
    text = pc.binary_join(
        pa.ListArray.from_arrays(edges, pc.take(pa.array(pieces), ids)), ""
    )
    gaz = pc.count_substring_regex(text, GAZETTE).to_numpy()
    local = pc.match_substring_regex(text, IBERIAN).to_numpy(zero_copy_only=False)
    # CSR deduplication compacts indptr in place, so give it its own array.
    counts = csr_matrix(
        (np.ones(ids.size, np.float32), ids, edges.copy()),
        shape=(len(gaz), len(pieces)),
    )
    counts.sum_duplicates()
    return offsets, edges, counts, gaz, local


def _language_head(counts: csr_matrix, pieces: list[str]) -> np.ndarray:
    """Learn a linear character model. Fold its intra-piece n-grams into the BPE table."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import normalize

    lexicon = [set(words.split()) for words in MARKERS]
    markers = np.array(
        [[p.startswith(" ") and p.strip() in s for s in lexicon] for p in pieces],
        np.float32,
    )
    votes = counts @ (markers / markers.sum(1, keepdims=True).clip(min=1))
    top = np.sort(votes, axis=1)
    certain = (top[:, -1] >= 5) & (top[:, -1] > 1.8 * top[:, -2])
    labels = votes.argmax(1)
    grams = CountVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    basis = grams.fit_transform(pieces)
    x = normalize(counts @ basis, copy=False)
    head = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        fit_intercept=False,
        random_state=SEED,
        max_iter=25,
        tol=1e-3,
        n_jobs=4,
    )
    head.fit(x[certain], labels[certain])
    for _ in range(2):
        probs = head.predict_proba(x)
        use = certain | (probs.max(1) > 0.8)
        labels[~certain] = probs[~certain].argmax(1)
        head.fit(x[use], labels[use])
    return basis @ head.coef_.T


def _fit(batch: RecordBatch, pieces: list[str]) -> _Heads:
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import SGDClassifier

    offsets, edges, counts, hits, local = _features(batch, pieces)
    language = _language_head(counts, pieces)
    tfidf = TfidfTransformer(sublinear_tf=True)
    x = tfidf.fit_transform(counts)
    positives = np.repeat(np.array(batch.column("source")) == "wiki", np.diff(offsets))
    train = np.random.default_rng(SEED).random(len(hits)) < 0.8
    wiki = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=SEED)
    wiki.fit(x[train], positives[train])
    c = wiki.predict_proba(x[~train & positives])[:, 1].mean()
    score = hits / np.sqrt(np.diff(edges) + 80) * (1 + local)
    top = np.argsort(-score, kind="stable")[: round(0.015 * len(score))]
    gaz = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=SEED)
    targets = np.zeros(len(hits), bool)
    targets[top] = True
    gaz.fit(x, targets)
    return _Heads(language, tfidf, wiki, c, gaz)


def _predict(batch: RecordBatch, pieces: list[str], heads: _Heads) -> _Segments:
    offsets, edges, counts, hits, local = _features(batch, pieces)
    language, tfidf, wiki, c, gaz = heads
    scores = counts @ language
    raw = scores.argmax(1)
    x = tfidf.transform(counts, copy=False)
    p_wiki = wiki.predict_proba(x)[:, 1] / c
    p_gaz = 1 - (1 - gaz.predict_proba(x)[:, 1]) * np.exp(-0.2 * hits)
    p_gaz *= np.where(local, 1.0, 0.8)
    ends = (edges[1:] - 1) % WIDTH + 1
    labels = np.repeat(np.array(batch.column("lang")), np.diff(offsets))
    expected = np.array(LANGS)[None, :] == labels[:, None]
    # The train shard identifies the source language. Only override it on
    # strong segment evidence. Short fragments need more context to switch.
    lang = (scores + expected * 2 * (np.diff(edges)[:, None] + 30)).argmax(1)
    return _Segments(
        np.diff(offsets).astype(np.uint16),
        ends.astype(np.uint16),
        lang.astype(np.uint8),
        p_wiki,
        p_gaz.astype(np.float16),
        expected.argmax(1).astype(np.uint8),
        raw.astype(np.uint8),
    )


def build(
    shard: Path | Sequence[Path], tokenizer: Path, *, proxy: bool = False
) -> _Segments:
    paths = ordered_shards(shard)
    if proxy and len(paths) != 1:
        raise ValueError("Expected first shard only")
    if "bpb_heldout" in tokenizer.resolve().as_posix().casefold():
        raise ValueError("Expected a training tokenizer")
    from pyarrow.parquet import ParquetFile
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    pieces = [tok.decode([i]).lower() for i in range(tok.get_vocab_size())]
    predictions = []
    for index, path in enumerate(paths):
        with ParquetFile(path) as pf:
            if pf.metadata.num_rows != ROWS_PER_SHARD:
                raise ValueError(f"Expected {ROWS_PER_SHARD:,} rows per train shard")
            if index == 0:
                heads = _fit(next(pf.iter_batches(12_000, use_threads=False)), pieces)
                print(f"Elkan-Noto c={heads.propensity:.6f}", flush=True)
            for i, batch in enumerate(pf.iter_batches(5000, use_threads=False)):
                predictions.append(_predict(batch, pieces, heads))
                if proxy and i == 19:
                    break
                if i % 10 == 9:
                    print(
                        f"Shard {index + 1}/{len(paths)}: {i + 1}% scored", flush=True
                    )
    return _Segments(*(np.concatenate(a) for a in zip(*predictions, strict=True)))


# epsilon_web, tau_lang, tau_domain, Mini bounds, Golfo bounds, minimum ESS/N
PHASES = (
    (0.50, 0.50, 0.35, (0.50, 2.00), (0.50, 2.00), 0.85),
    (0.25, 0.85, 0.65, (0.30, 3.50), (0.28, 4.00), 0.60),
    (0.10, 1.00, 0.85, (0.15, 5.00), (0.12, 6.00), 0.42),
)


def _lengths(offsets: np.ndarray, ends: np.ndarray) -> np.ndarray:
    lengths = np.diff(ends.astype(np.int32), prepend=0)
    lengths[offsets[:-1]] = ends[offsets[:-1]].astype(np.int32) - 1
    return lengths


def _calibrate(p: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Rescale Elkan-Noto scores to the train token prior, including saturation."""
    from scipy.optimize import brentq

    def residual(scale: float) -> float:
        return np.average(np.minimum(p * scale, 1), weights=lengths) - 0.2

    scale = brentq(residual, 0, 100)
    return np.minimum(p * scale, 1)


def _snis(
    lang: np.ndarray, wiki: np.ndarray, gaz: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ratio = np.array([0.40 / 0.70, 2, 2, 2])[lang]
    density = 0.8239 * wiki.astype(float) / 0.20
    gaz_rate = np.average(gaz, weights=lengths)
    if gaz_rate > 0:
        density += 0.1761 * gaz.astype(float) / gaz_rate
    result = np.empty((2, 3, len(lang)), np.float16)
    stats = np.empty((2, 3, 3), np.float64)
    for i, (web, a, b, mini, golfo, floor) in enumerate(PHASES):
        raw = ratio**a * (web + (1 - web) * density) ** b
        for track, bounds in enumerate((mini, golfo)):
            w = raw.clip(*bounds)
            mean = np.average(w, weights=lengths)
            # Shrink toward the global mean only if the clipped ratio would
            # exceed the phase variance budget. ESS/N = 1 / (1 + CV²).
            delta = w / mean - 1
            cv2 = np.average(delta**2, weights=lengths)
            scale = min(1.0, np.sqrt((1 / (floor + 0.001) - 1) / max(cv2, 1e-12)))
            result[track, i] = 1 + scale * delta
            stats[track, i] = mean, 1 / (1 + cv2), scale
    return result, stats


@dataclass(frozen=True)
class Alignment:
    """Packed segment arrays. Ends are exclusive, relative to each 1,001 token row."""

    offsets: NDArray[np.int32]
    ends: NDArray[np.uint16]
    lang: NDArray[np.uint8]
    p_wiki: NDArray[np.float16]
    p_gaz: NDArray[np.float16]
    weights: NDArray[np.float16]
    row_weights: NDArray[np.float16]
    # Per track and phase: clipped mean, ESS/N before variance control, shrink.
    stats: NDArray[np.float64]
    has_labels: bool = True

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def prefix(self, nrows: int) -> Alignment:
        """Restrict the packed segment arrays and recompute SNIS on the prefix."""
        if not 1 <= nrows <= len(self):
            raise ValueError("Alignment prefix outside available rows")
        if not self.has_labels:
            return Alignment.neutral(nrows)
        n = self.offsets[nrows]
        return Alignment.from_segments(
            self.offsets[: nrows + 1],
            self.ends[:n],
            self.lang[:n],
            self.p_wiki[:n],
            self.p_gaz[:n],
        )

    def unweighted(self) -> Alignment:
        """Keep language and domain labels for telemetry while disabling SNIS."""
        return replace(
            self,
            weights=np.ones_like(self.weights),
            row_weights=np.ones_like(self.row_weights),
            stats=np.ones_like(self.stats),
        )

    @classmethod
    def neutral(cls, nrows: int) -> Alignment:
        """No classifier or SNIS. Domain tags are placeholders."""
        if nrows < 1:
            raise ValueError("Expected at least one training row")
        return cls(
            np.arange(nrows + 1, dtype=np.int32),
            np.full(nrows, WIDTH, dtype=np.uint16),
            np.zeros(nrows, dtype=np.uint8),
            np.zeros(nrows, dtype=np.float16),
            np.zeros(nrows, dtype=np.float16),
            np.ones((2, 3, nrows), dtype=np.float16),
            np.ones((2, 3, nrows), dtype=np.float16),
            np.ones((2, 3, 3), dtype=np.float64),
            has_labels=False,
        )

    @classmethod
    def from_segments(
        cls,
        offsets: ArrayLike,
        ends: ArrayLike,
        lang: ArrayLike,
        p_wiki: ArrayLike,
        p_gaz: ArrayLike,
    ) -> Alignment:
        offsets = np.asarray(offsets, np.int32)
        ends = np.asarray(ends, np.uint16)
        lang = np.asarray(lang, np.uint8)
        wiki = np.asarray(p_wiki, np.float16)
        gaz = np.asarray(p_gaz, np.float16)
        lengths = _lengths(offsets, ends)
        weights, stats = _snis(lang, wiki, gaz, lengths)
        sums = np.add.reduceat(weights * lengths, offsets[:-1], axis=2)
        row_weights = sums / (ends[offsets[1:] - 1] - 1)
        return cls(
            offsets,
            ends,
            lang,
            wiki,
            gaz,
            weights,
            row_weights.astype(np.float16),
            stats,
        )

    @classmethod
    def load(cls, path: Path) -> Alignment:
        with np.load(path, allow_pickle=False) as arrays:
            fields = dict(arrays)
            fields["has_labels"] = bool(fields.get("has_labels", True))
            meta = cls(**fields)
        segments = len(meta.ends)
        if (
            len(meta) < 1
            or meta.offsets[0] != 0
            or meta.offsets[-1] != segments
            or np.any(np.diff(meta.offsets) <= 0)
            or not meta.ends.all()
            or np.any(_lengths(meta.offsets, meta.ends) < 0)
            or np.any(meta.ends[meta.offsets[1:] - 1] != meta.ends[-1])
        ):
            raise ValueError("Invalid segment boundaries")
        if (
            meta.lang.shape != (segments,)
            or np.any(meta.lang >= len(LANGS))
            or any(
                p.shape != (segments,) or not ((p >= 0) & (p <= 1)).all()
                for p in (meta.p_wiki, meta.p_gaz)
            )
        ):
            raise ValueError("Invalid language or domain probabilities")
        for w, n in ((meta.weights, segments), (meta.row_weights, len(meta))):
            if w.shape != (2, 3, n) or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("Invalid SNIS weights")
        return meta

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **vars(self))

    def batch(
        self, rows: np.ndarray, length: int, u: float, golfo: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Map target columns 1..length to segments without expanding all rows."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.min() < 0 or rows.max() >= len(self):
            raise IndexError("invalid row indices")
        if length < 1 or (self.ends[self.offsets[rows + 1] - 1] <= length).any():
            raise ValueError("invalid context length")
        cols = np.arange(1, length + 1)
        idx = np.stack(
            [
                lo + np.searchsorted(self.ends[lo:hi], cols, side="right")
                for lo, hi in zip(
                    self.offsets[rows], self.offsets[rows + 1], strict=True
                )
            ]
        )
        phase = 0 if u < 0.25 else 1 if u < 0.80 else 2
        w = self.weights[int(golfo), phase, idx].astype(np.float32)
        # Leave one float32 rounding step inside the guard after rescaling.
        eps = np.finfo(np.float32).eps
        mean = w.mean(dtype=np.float64)
        w *= np.clip(mean, 0.65 + eps, 1.50 - eps) / mean
        return (
            self.lang[idx],
            self.p_wiki[idx].astype(np.float32),
            self.p_gaz[idx].astype(np.float32),
            w,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proxy100k", action="store_true")
    args = parser.parse_args()
    nums, ends, lang, wiki, gaz, expected, raw = build(
        args.shard, args.tokenizer, proxy=args.proxy100k
    )
    offsets = np.r_[0, nums].cumsum(dtype=np.int32)
    lengths = _lengths(offsets, ends)
    for name, ids in (("char", raw), ("prior+char", lang)):
        print(
            name,
            np.bincount(ids, weights=lengths) / lengths.sum(),
            "agreement",
            np.average(ids == expected, weights=lengths),
        )
    alignment = Alignment.from_segments(
        offsets, ends, lang, _calibrate(wiki, lengths), gaz
    )
    print("segments", len(ends), "targets", lengths.sum())
    print(
        "wiki",
        np.average(alignment.p_wiki, weights=lengths),
        "gaz",
        np.average(alignment.p_gaz, weights=lengths),
    )
    track = int(len(args.shard) == 4)
    for i, phase in enumerate(alignment.weights[track]):
        w = phase.astype(float)
        mean, before, scale = alignment.stats[track, i]
        norm = np.average(w, weights=lengths)
        ess = norm**2 / np.average(w**2, weights=lengths)
        print(
            f"P{i + 1} global={mean:.8f} raw_ess={before:.8f} shrink={scale:.8f} normalized={norm:.8f} ESS={ess:.8f}"
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    alignment.save(args.output)
    saved = Alignment.load(args.output)
    if not all(
        np.array_equal(v, getattr(saved, k)) for k, v in vars(alignment).items()
    ):
        raise RuntimeError("Alignment round trip failed")


if __name__ == "__main__":
    main()
