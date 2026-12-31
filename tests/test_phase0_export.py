import importlib

import torch

from phase0 import CanonicalFMIndex, MorphSuffixTrie, WaveletFMIndex
from phase0.export import export_runtime


def test_verifier_files_only(tmp_path, monkeypatch):
    folder = tmp_path / "ck_100"
    export_runtime(folder)
    assert all(f.suffix == ".py" for f in folder.iterdir())
    monkeypatch.syspath_prepend(str(tmp_path))
    fm = importlib.import_module("ck_100.fm_index")
    morph = importlib.import_module("ck_100.morph_trie")
    ids = torch.tensor([[66, 67, 68, 69, 1]] * 5)
    base = torch.rand(*ids.shape, 16384).softmax(-1)
    for cls, exported in [
        (WaveletFMIndex, fm.WaveletFMIndex),
        (CanonicalFMIndex, fm.CanonicalFMIndex),
        (MorphSuffixTrie, morph.MorphSuffixTrie),
    ]:
        index = cls.build_from_tokens(ids)
        path = folder / f"{cls.__name__}.safetensors"
        index.save_pretrained(path)
        loaded = exported.from_pretrained(path)
        assert torch.equal(index.query_batch(ids, base), loaded.query_batch(ids, base))
        assert not list(loaded.parameters())
