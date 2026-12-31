import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from phase0 import (
    CanonicalFMIndex,
    HybridFMIndex,
    MorphSuffixTrie,
    WaveletFMIndex,
    _cuda,
    _native,
)
from phase0.corpus import VOCAB_SIZE, token_bytes


@pytest.fixture
def disable_compiler(monkeypatch):
    def disable():
        _native.library.cache_clear()
        monkeypatch.setattr(_native.shutil, "which", lambda _: None)
        assert _native.library("fm_query") is None
        assert _native.library("morph") is None

    yield disable
    _native.library.cache_clear()


@pytest.mark.parametrize("cls", [WaveletFMIndex, CanonicalFMIndex])
def test_fm_no_compiler(cls, disable_compiler):
    rows = np.random.default_rng(42).integers(2, 180, (25, 77))
    rows[:, 0] = 9
    rows[:6, :5] = [9, 15, 66, 2, 1]
    ids = torch.tensor(
        [[9, 15, 66, 2, 1, 9, 0, 9, 15], [9, 9, 66, 2, 14, 9, 15, 66, 2]]
    )
    p = torch.randn(*ids.shape, VOCAB_SIZE).softmax(-1)
    model = cls.build_from_tokens(rows)
    assert _native.library("fm_query") is not None
    contexts = [[9], [9, 15], [15, 66], [2, 1, 9], [7, 0, 9, 15, 66], [2, 1], [16383]]
    options = [
        {"top_k": k, "theta": 0.25, "discount": 0.35, "max_order": 4}
        for k in (1, 5, 64, None)
    ]
    expected = [model.query_batch(ids, p, **opt) for opt in options]
    counts = [model.counts(c, top_k=k) for c in contexts for k in (None, 3)]
    disable_compiler()
    assert [model.counts(c, top_k=k) for c in contexts for k in (None, 3)] == counts
    for opt, target in zip(options, expected, strict=True):
        result = model.query_batch(ids, p, **opt)
        torch.testing.assert_close(result, target, rtol=0, atol=1e-7)


def test_signed_fallback(disable_compiler):
    bank = HybridFMIndex.build_from_tokens(
        [[2, 3, 4 + i, 2, 3, 4 + i % 4] for i in range(20)]
    )
    ids = torch.tensor([[2, 3, 4, 2, 3, 6, 1]])
    p = torch.full((*ids.shape, VOCAB_SIZE), 1 / VOCAB_SIZE)
    queries = [bank.for_block(i, epoch=e) for i in (0, 7, 19) for e in (1, 2)]
    expected = [(q.counts([2, 3]), q.query_batch(ids, p, top_k=3)) for q in queries]
    disable_compiler()
    for q, (counts, out) in zip(queries, expected, strict=True):
        assert q.counts([2, 3]) == counts
        torch.testing.assert_close(
            q.query_batch(ids, p, top_k=3), out, rtol=0, atol=1e-7
        )


def test_morph_no_compiler(disable_compiler):
    alphabet = {b: i for i, b in enumerate(token_bytes())}

    def encode(s):
        return [alphabet[bytes([b])] for b in s.encode()]

    ids = torch.tensor(
        [encode(" αβ𐐒é galícia! ") + [t] + encode(" lanengatik") for t in (0, 1)]
    )
    trie = MorphSuffixTrie.build_from_tokens(ids, min_count=1)
    p = torch.randn(*ids.shape, VOCAB_SIZE).softmax(-1)
    assert _native.library("morph") is not None
    keys = [" α".encode(), b" lan", b" lanen", b"longer lanen", b"qq"]
    answers = [trie.continuations(key) for key in keys]
    sparse = trie.query_sparse(ids)
    expected = trie.query_batch(ids, p)
    assert expected[0, 1, ids[0, 2]] > p[0, 1, ids[0, 2]]
    assert expected[0, 1, alphabet[b"a"]] == p[0, 1, alphabet[b"a"]]
    disable_compiler()
    assert answers == [trie.continuations(key) for key in keys]
    for a, b in zip(sparse, trie.query_sparse(ids), strict=True):
        assert torch.equal(a, b)
    assert torch.equal(expected, trie.query_batch(ids, p))


@pytest.mark.parametrize(
    "error", [OSError(), FileNotFoundError(), subprocess.CalledProcessError(1, "g++")]
)
def test_compile_errors(monkeypatch, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(_native, "_compile", fail)
    for name in ("fm_query", "morph"):
        assert _native.library.__wrapped__(name) is None
    with pytest.raises(type(error)):
        _native.library.__wrapped__("fm")


def test_read_only_cache(monkeypatch, tmp_path):
    real = Path.mkdir

    def mkdir(self, *args, **kwargs):
        if self.name == "__pycache__" and self.parent.name == "native":
            raise PermissionError
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(_native.tempfile, "gettempdir", lambda: str(tmp_path))
    lib = _native.library.__wrapped__("fm_query")
    assert Path(lib._name).parent == tmp_path / "phase0_native"


def test_revalidate_on_load_and_normalize_strides():
    first = CanonicalFMIndex.build_from_tokens([[2, 3, 4]])
    second = CanonicalFMIndex.build_from_tokens([[2, 4, 3] * 250])
    original = first._inverse_map()
    assert first._inverse_map() is original
    state = second.state_dict()
    state["bits"] = state["bits"].T.contiguous().T
    assert not state["bits"].is_contiguous()
    first.load_state_dict(state, assign=True)
    assert first.bits.is_contiguous()
    assert first._inverse_map() is not original
    first.bits = state["bits"]
    assert first.counts([2]) == second.counts([2])
    assert first.bits.is_contiguous()
    state["ranks"] = state["ranks"][:2]
    with pytest.raises(ValueError):
        first.load_state_dict(state)


@pytest.mark.parametrize("failure", [ImportError, RuntimeError, OSError])
def test_missing_nvrtc_falls_back(monkeypatch, failure):
    def fail(*args):
        raise failure

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", fail, raising=False)
    assert _cuda._kernel.__wrapped__(torch.device("cuda")) is None


def test_noncontiguous_mask_skips_cuda_kernel(monkeypatch):
    x = torch.ones((3, 4))
    monkeypatch.setattr(
        _cuda, "_kernel", lambda device: pytest.fail("Unexpected CUDA kernel")
    )
    assert _cuda.apply_mask(x, x, x, x, x, x.T, x) is None


def test_morph_reload_rejects_bad_schema():
    trie = MorphSuffixTrie.build_from_tokens(torch.tensor([[66, 67, 68]] * 5))
    state = trie.state_dict()
    skeleton = MorphSuffixTrie()
    skeleton.load_state_dict(state)
    assert skeleton.continuations(b"ab") == {68: 5}
    state["choice_offsets"] = state["choice_offsets"][:-1]
    with pytest.raises(ValueError):
        skeleton.load_state_dict(state, assign=True)
