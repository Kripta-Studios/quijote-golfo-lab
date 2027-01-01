import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from phase0.wrapper import Phase0CausalLMWrapper


@pytest.fixture
def model():
    torch.manual_seed(101)
    config = GPTNeoXConfig(
        vocab_size=32,
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        rotary_pct=1.0,
        max_position_embeddings=1000,
    )
    return Phase0CausalLMWrapper.wrap(GPTNeoXForCausalLM(config)).eval()


def test_resets_and_future(model):
    a = torch.tensor([[1, 2, 3, 4, 1, 6, 6, 5]])
    b = torch.tensor([[1, 9, 7, 9, 1, 6, 6, 5]])
    x = model(a).logits
    assert torch.equal(x[:, 4:], model(b).logits[:, 4:])
    a[:, 6:] = 1
    assert torch.equal(x[:, :6], model(a).logits[:, :6])
    assert not x.requires_grad
    assert x.logsumexp(-1).abs().max() < 1e-6
    with pytest.raises(ValueError):
        model(torch.zeros((1, 1001), dtype=torch.long))


def test_hf_roundtrip(model, tmp_path):
    ids = torch.tensor([[1, 2, 3, 2, 3]])
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    assert restored.config.max_position_embeddings == 1000
    assert torch.equal(model(ids).logits, restored(ids).logits)


def test_integrity_suite(model):
    from phase0.verify_pr149 import verify

    assert verify(model, length=16, measure_memory=False)["passed"]


def test_plugin_and_padding(model):
    class Index(torch.nn.Module):
        def query_batch(self, ids, p):
            return p

    class DFA(torch.nn.Module):
        def apply_mask(self, logits, ids):
            z = logits.clone()
            z[..., 8] = -torch.inf
            return z.log_softmax(-1)

    x = torch.tensor([[1, 2, 3, 4, 0, 0]])
    expected = model(x).logits
    model.experts.append(Index())
    model.dfa = DFA()
    result = model(x, attention_mask=x.ne(0)).logits
    assert result.shape == expected.shape
    assert (result[..., 8] < -80).all()
    assert torch.isfinite(result).all()


def test_alias_hidden_dimension(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_embd=16, n_layer=1, n_head=2, vocab_size=32, n_positions=1000)
    model = Phase0CausalLMWrapper.wrap(GPT2LMHeadModel(config)).eval()
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["hf", "quijote"])
def test_isolated_unified_roundtrip(kind, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from phase0 import (
        BPEProductDFA,
        CanonicalFMIndex,
        MorphSuffixTrie,
        WaveletFMIndex,
        verify_pr149,
    )
    from phase0.corpus import TOKENIZER
    from phase0.whiten import effective_head, fit_projection
    from phase0.wrapper import backbone_outputs
    from quijote_x import QuijoteXConfig, QuijoteXForCausalLM

    torch.manual_seed(149)
    if kind == "hf":
        model = GPTNeoXForCausalLM(
            GPTNeoXConfig(
                vocab_size=16384,
                hidden_size=16,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=32,
                rotary_pct=1.0,
            )
        )
    else:
        model = QuijoteXForCausalLM(
            QuijoteXConfig.tiny_smoke(vocab_size=16384, use_chorus=False)
        )
    model.eval()
    ids = torch.tensor([[1, 66, 67, 68, 66, 67, 68, 69, 66, 67]] * 2)
    _, h = backbone_outputs(model, ids)
    whit = fit_projection(iter([h]), effective_head(model))
    dfa = BPEProductDFA.from_tokenizer_json(TOKENIZER)
    store = {
        "short": WaveletFMIndex.build_from_tokens(ids),
        "canon": CanonicalFMIndex.build_from_tokens(ids),
        "morph": MorphSuffixTrie.build_from_tokens(ids, min_count=1),
    }
    specs = [
        {"name": "short", "type": "wavelet_fm", "kwargs": {"max_order": 7}},
        {
            "name": "long",
            "type": "wavelet_fm",
            "share_from": "short",
            "kwargs": {"min_order": 3},
        },
        {"name": "canon", "type": "canonical_fm"},
        {"name": "morph", "type": "morph_trie"},
    ]
    wrapper = Phase0CausalLMWrapper.wrap(
        model,
        params={"mixer": {"prior": [1] * 8}},
        dfa=dfa,
        index_store=store,
        index_experts=specs,
        whiten_tensors=whit,
    )
    assert len(wrapper.index_store) == 3
    expected = wrapper(ids).logits
    assert torch.isfinite(expected).all()
    assert expected.logsumexp(-1).abs().max() < 1e-5
    assert (expected.exp()[~dfa.get_valid_mask(ids)] == 0).all()
    folder = wrapper.export_checkpoint(tmp_path / "ck_100")
    assert all(
        f.name == "config.json" or f.match("*.safetensors*") or f.match("*.py")
        for f in folder.iterdir()
    )
    assert "_EMBEDDED[" in (folder / "_native.py").read_text(encoding="utf-8")
    code = """
import sys,runpy,torch,importlib.util
from transformers import AutoModelForCausalLM
assert importlib.util.find_spec("phase0") is None
model,info=AutoModelForCausalLM.from_pretrained("ck_100",device_map={"":"cpu"},trust_remote_code=True,local_files_only=True,output_loading_info=True)
assert not any(info.values()),info
assert len(model.index_store)==3
ids=torch.tensor([[1,66,67,68,66,67,68,69,66,67]]*2)
torch.save(model(ids).logits,"actual.pt")
verify=runpy.run_path(sys.argv[1])["verify"]
report=verify(model,16,False)
assert report["passed"],report
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(Path(verify_pr149.__file__).resolve())],
        cwd=tmp_path,
        check=True,
        env={
            **os.environ,
            "HF_MODULES_CACHE": str(tmp_path / "hf_cache"),
            "HF_HUB_OFFLINE": "1",
        },
    )
    torch.testing.assert_close(
        expected,
        torch.load(tmp_path / "actual.pt", weights_only=True),
        rtol=0,
        atol=1e-5 if kind == "quijote" else 0,
    )


def test_whitened_readout_directions():
    from phase0.whiten import fit_projection

    x = torch.randn(32, 8)
    head = torch.randn(40, 8)
    fitted = fit_projection(iter(x.chunk(2)), head)
    cov = torch.cov(x.T, correction=0)
    cov.diagonal().add_(0.01 * cov.trace() / 8)
    torch.testing.assert_close(fitted["mu"], x.mean(0))
    w = fitted["W_rls"]
    torch.testing.assert_close(w @ cov @ w.T, torch.eye(8))
    energy = (head @ cov @ w.T).square().sum(0)
    assert (energy[:-1] >= energy[1:]).all()


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_standard_readout_capture(kind):
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

    from phase0.whiten import effective_head
    from phase0.wrapper import backbone_outputs

    if kind == "gpt2":
        model = GPT2LMHeadModel(
            GPT2Config(n_embd=16, n_layer=1, n_head=2, vocab_size=32)
        )
    else:
        model = LlamaForCausalLM(
            LlamaConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                vocab_size=32,
            )
        )
    ids = torch.tensor([[1, 2, 3, 4]])
    z, h = backbone_outputs(model.eval(), ids)
    torch.testing.assert_close(z, h @ effective_head(model).T)


def test_illegal_only_expert_falls_back_to_neural(model):
    class EmptySupport(torch.nn.Module):
        def query_batch(self, ids, p):
            q = torch.zeros_like(p)
            q[..., 11] = 1
            return q

    class DFA(torch.nn.Module):
        def get_valid_mask(self, ids):
            return (torch.arange(32) != 11).expand(*ids.shape, 32)

        def apply_mask(self, z, ids):
            return z.masked_fill(~self.get_valid_mask(ids), -torch.inf)

    from phase0 import SoftBayesMetaMixer

    ids = torch.tensor([[1, 2, 3, 4]])
    model.dfa = DFA()
    model.active_docs = []
    expected = model(ids).logits
    model.experts.append(EmptySupport())
    model.mixer = SoftBayesMetaMixer(prior=[0.0, 1.0], eta_sb=0.0)
    actual = model(ids).logits
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual).all() and (actual[..., 11].exp() == 0).all()


def test_prepared_run_rejects_stale_config(tmp_path, monkeypatch):
    import json

    from phase0 import benchmark

    out = tmp_path / "baseline"
    dest = out / "baseline_stage1"
    dest.mkdir(parents=True)
    (out / "frozen_v2.json").write_text(json.dumps({"1": {"params": {}}}))
    (dest / "config.json").write_text(json.dumps({"stage": 0}))
    monkeypatch.setattr(benchmark, "OUT", tmp_path)
    with pytest.raises(ValueError, match="Stale"):
        benchmark.run("baseline", [1], 4, prepared=True)


def test_failed_gate_prevents_official_run(tmp_path, monkeypatch):
    from phase0 import benchmark

    def reject(model, output):
        raise RuntimeError("Strict gate failed")

    monkeypatch.setattr(benchmark, "gate", reject)
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("Unexpected evaluation"),
    )
    with pytest.raises(RuntimeError, match="Strict gate failed"):
        benchmark.evaluate_checkpoint(tmp_path, tmp_path, 0, 8)


def test_gate_stages_isolated_files_only_after_lock_wait(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path

    from phase0 import benchmark

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    output = tmp_path / "verification.json"

    @contextmanager
    def wait_for_gpu():
        # A long wait must leave no temporary links exposed to cleanup.
        assert list(tmp_path.iterdir()) == [model]
        yield

    def verify(args, *, env, cwd, check):
        assert (Path(cwd) / "ck_100" / "config.json").samefile(model / "config.json")
        output.write_text('{"passed": true}')

    monkeypatch.setattr(benchmark, "gpu_lock", wait_for_gpu)
    monkeypatch.setattr(benchmark.subprocess, "run", verify)
    benchmark.gate(model, output)
    assert set(tmp_path.iterdir()) == {model, output}
