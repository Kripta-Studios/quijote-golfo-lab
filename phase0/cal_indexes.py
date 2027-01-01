"""Build the three disjoint calibration indexes from the first training shard."""

from pathlib import Path

from .corpus import OUTPUT, read_rows
from .fm_index import CanonicalFMIndex, WaveletFMIndex
from .morph_trie import MorphSuffixTrie

LIMIT = 375_000
CAL = OUTPUT / "cal375k"
TYPES = {
    "wavelet_fm": WaveletFMIndex,
    "canonical_fm": CanonicalFMIndex,
    "morph_trie": MorphSuffixTrie,
}


def paths(*, final: bool) -> dict[str, Path]:
    root, rows = (OUTPUT, 500_000) if final else (CAL, LIMIT)
    return {
        "wavelet_fm": root / f"fm_raw_{rows}.safetensors",
        "canonical_fm": root / f"fm_canonical_{rows}.safetensors",
        "morph_trie": root / f"morph_trie_{rows // 1000}k.safetensors",
    }


def build() -> None:
    rows = read_rows(n_rows=LIMIT)
    CAL.mkdir(exist_ok=True, parents=True)
    for name, path in paths(final=False).items():
        print(name, rows.shape, flush=True)
        index = TYPES[name].build_from_tokens(rows)
        temp = path.with_suffix(".building.safetensors")
        index.save_pretrained(temp)
        del index
        loaded = TYPES[name].from_pretrained(temp)
        if (
            isinstance(loaded, WaveletFMIndex)
            and loaded.cumulative[-1] != rows.size + LIMIT
        ):
            raise ValueError("Wrong number of indexed symbols")
        del loaded
        temp.replace(path)
        print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    build()
