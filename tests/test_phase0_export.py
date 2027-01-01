import importlib
import os
from contextlib import nullcontext

import pytest
import torch
from safetensors.torch import load_file, save_file

from phase0 import BPEProductDFA, CanonicalFMIndex, MorphSuffixTrie, WaveletFMIndex
from phase0.corpus import TOKENIZER
from phase0.export import export_runtime
from phase0.gpu_lock import gpu_lock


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
        runtime = importlib.import_module("ck_100._native")
        runtime.library.cache_clear()
        with monkeypatch.context() as disabled:
            disabled.setattr(runtime.shutil, "which", lambda _: None)
            fallback = loaded.query_batch(ids, base)
            torch.testing.assert_close(
                index.query_batch(ids, base), fallback, rtol=0, atol=1e-7
            )
        runtime.library.cache_clear()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_composite_meta_roundtrip(tmp_path, device):
    if device == "cuda" and os.getenv("CUDA_VISIBLE_DEVICES") == "-1":
        pytest.skip("CPU only")
    with gpu_lock() if device == "cuda" else nullcontext():
        ids = torch.tensor([[66, 67, 68, 69, 1]] * 5)
        classes = (WaveletFMIndex, CanonicalFMIndex, MorphSuffixTrie)
        original = torch.nn.ModuleList(
            [
                BPEProductDFA.from_tokenizer_json(TOKENIZER),
                *(cls.build_from_tokens(ids) for cls in classes),
            ]
        )
        path = tmp_path / "model.safetensors"
        save_file(original.state_dict(), path)
        with torch.device("meta"):
            loaded = torch.nn.ModuleList([BPEProductDFA(), *(cls() for cls in classes)])
        loaded.load_state_dict(load_file(path, device=device), assign=True)
        loaded.to(device)
        original.to(device)
        ids = ids.to(device)
        logits = torch.randn(*ids.shape, 16384, device=device)
        assert torch.equal(
            original[0].apply_mask(logits, ids), loaded[0].apply_mask(logits, ids)
        )
        p = logits.softmax(-1)
        for old, new in zip(original[1:], loaded[1:], strict=True):
            assert all(
                t.device.type == "cpu" and t.is_contiguous() for t in new.buffers()
            )
            assert torch.equal(old.query_batch(ids, p), new.query_batch(ids, p))
        if device == "cuda":
            # Simulate a loader placing one index tensor on the parent's device.
            loaded[1].bits = loaded[1].bits.cuda()
            loaded[3].counts = loaded[3].counts.cuda()
            for expert in (loaded[1], loaded[3]):
                gpu = expert.query_batch(ids, p)
                assert all(t.device.type == "cpu" for t in expert.buffers())
                cpu = expert.query_batch(ids.cpu(), p.cpu())
                torch.testing.assert_close(gpu.cpu(), cpu, rtol=0, atol=5e-7)
            assert torch.equal(
                gpu[..., ~loaded[3].continuation_mask],
                p[..., ~loaded[3].continuation_mask],
            )
