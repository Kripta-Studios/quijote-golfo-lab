import numpy as np
import torch

from phase0.build_tilts import histogram, log_odds


def test_segment_counts_and_odds():
    rows = np.array([[2, 1, 3, 4], [4, 3, 1, 2]])
    ends = np.array([2, 4, 3, 4])
    labels = np.array([0, 1, 2, 7])
    counts = histogram(rows, ends, labels, 5)
    assert counts.sum(1).tolist() == [2, 2, 3, 0, 0, 0, 0, 1]
    assert counts[7, 2] == counts[0, 1] == counts[2, 1] == 1
    table = log_odds(counts)
    assert table.shape == (9, 5)
    assert table[0].eq(0).all() and table.abs().max() <= 2
    assert table[1, 2] > 0 and table[1, 4] < 0


def test_domain_posterior():
    from phase0.domain_tilts import DomainTilts

    model = DomainTilts(8, scales=(1.0,))
    model.tilts[1, 2] = 2
    ids = torch.tensor([[1, 2, 2, 1, 3, 2], [1, 3, 4, 1, 3, 2]])
    base = torch.full((*ids.shape, 8), 1 / 8)
    q = model(ids, base)
    assert q[0, 1, 2] > q[0, 0, 2] > q[1, 1, 2]
    assert torch.equal(q[0, 3:], q[1, 3:])
    torch.testing.assert_close(q.sum(-1), torch.ones_like(ids, dtype=torch.float))
    assert_causal(lambda x: model(x, base), ids)


def assert_causal(predict, ids):
    a = predict(ids)
    altered = ids.clone()
    altered[:, ids.size(1) // 2 :] = 5
    assert torch.equal(
        a[:, : ids.size(1) // 2], predict(altered)[:, : ids.size(1) // 2]
    )
    altered = ids.clone()
    altered[1] = 4
    assert torch.equal(a[0], predict(altered)[0])
    altered[1, 2] = 1
    assert torch.equal(a[0], predict(altered)[0])
    assert torch.equal(a, predict(ids))


def test_gapped_copy():
    from phase0.gbmc import GBMC

    model = GBMC(16)
    model.canon_id[7] = 2
    model.stem4_id[8] = 3
    ids = torch.tensor([[1, 2, 3, 4, 7, 9, 8, 1, 8], [1, 2, 3, 4, 7, 9, 8, 1, 8]])
    base = torch.full((*ids.shape, 16), 1 / 16)
    q, info = model(ids, base)
    assert torch.equal(q[:, :4], base[:, :4])
    assert q[0, 4, 3] == q[0, 6, 4] == 1
    assert info.max_align_score[0, 6] > 1
    assert info.match_count[0, 6] == 1
    assert torch.equal(q[:, 7:], base[:, 7:])
    assert_causal(lambda x: model(x, base)[0], ids)
    assert not list(model.parameters())


def test_delta():
    from phase0.dt_clda import DTCLDA
    from phase0.train_v3 import train_dt_clda

    torch.manual_seed(9)
    ids = torch.randint(2, 32, (2, 132))
    ids[:, 39] = 1
    h = torch.randn(2, 132, 16)
    z = torch.randn(2, 132, 32)
    model = DTCLDA(16, 32)
    assert 0 < model.fast < model.slow < 1
    gate = model.gate(torch.arange(6.0), torch.ones(6))
    assert (gate[1:] > gate[:-1]).all()
    y = model(ids, h, z)[0]
    assert_causal(lambda x: model(x, h, z)[0], ids)
    model.chunk_size = 1
    torch.testing.assert_close(y, model(ids, h, z)[0], rtol=0, atol=1e-5)
    model.chunk_size = 64
    changed = h.clone()
    changed[:, :39] += 5
    assert torch.equal(y[:, 39:], model(ids, changed, z)[0][:, 39:])
    audit = train_dt_clda(model, [(ids[:, :-1], h[:, :-1], z[:, :-1], ids[:, 1:])] * 2)
    assert (
        audit.steps == 2 and audit.flops > 0 and not torch.equal(y, model(ids, h, z)[0])
    )


def test_rerank_and_folds():
    from phase0.eg_clr import EGCLRV2, candidates
    from phase0.train_v3 import train_eg_clr

    torch.manual_seed(9)
    ids = torch.randint(2, 64, (8, 6))
    ids[:, 3] = 1
    z = torch.randn(8, 6, 64)
    z[:, 0] = 0
    lp = z.log_softmax(-1)
    model = EGCLRV2(folds=4)
    data = candidates(ids, lp, {"neural": lp.exp()}, 48)
    assert data.features.shape == (*ids.shape, 48, 18)
    assert torch.equal(data.ids[0, 0], torch.arange(48))
    assert torch.equal(model(lp, data), lp)

    def batch(rows):
        return data[rows], data.ids[rows, :, 0]

    audit = train_eg_clr(model, batch, rows=8, batch_size=3)
    assert audit.steps == 8 and audit.flops > 0 and len(audit.losses) == 4
    for fold, (train, valid) in enumerate(audit.splits):
        assert not set(train).intersection(valid)
        assert list(valid) == [2 * fold, 2 * fold + 1]
    result = model(lp, data)
    assert not torch.equal(result, lp)
    assert result.logsumexp(-1).abs().max() < 1e-6
    assert (
        result.gather(-1, data.ids).logsumexp(-1) - data.scores.logsumexp(-1)
    ).abs().max() < 1e-6
    tail = torch.ones_like(lp, dtype=torch.bool).scatter_(-1, data.ids, False)
    assert torch.equal(result[tail], lp[tail])
    assert_causal(lambda x: model(lp, candidates(x, lp, {"neural": lp.exp()}, 48)), ids)


def test_v3_isolated(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from phase0 import (
        BPEProductDFA,
        CanonicalFMIndex,
        MorphSuffixTrie,
        Phase0CausalLMWrapper,
        WaveletFMIndex,
        isolated,
    )
    from phase0.corpus import LAB, TOKENIZER
    from quijote_x import QuijoteXConfig, QuijoteXForCausalLM

    torch.manual_seed(149)
    model = QuijoteXForCausalLM(
        QuijoteXConfig.tiny_smoke(vocab_size=16384, use_chorus=False)
    )
    ids = torch.tensor([[1, 66, 67, 68, 66, 67, 68, 69, 66, 67]] * 2)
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
    tilts = torch.randn(9, 16384).clamp(-2, 2)
    tilts[0].zero_()
    wrapped = Phase0CausalLMWrapper.wrap(
        model,
        dfa=dfa,
        index_store=store,
        index_experts=specs,
        use_gbmc=True,
        use_dt_clda=True,
        use_domain_tilts=True,
        domain_table=tilts,
        use_eg_clr=True,
        eval_row_isolated=True,
    )
    with torch.no_grad():
        wrapped.eg_clr.models[0].output.weight.normal_(std=0.01)
    expected = wrapped(ids).logits
    assert (
        torch.isfinite(expected).all()
        and (expected.exp()[~dfa.get_valid_mask(ids)] == 0).all()
    )
    folder = wrapped.export_checkpoint(tmp_path / "ck_100")
    assert all(
        f.name == "config.json" or f.match("*.safetensors*") or f.match("*.py")
        for f in folder.iterdir()
    )
    output = tmp_path / "metrics.json"
    reference = tmp_path / "reference.pt"
    torch.save({"ids": ids, "logits": expected}, reference)
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(isolated.__file__).resolve()),
            str(folder),
            str(LAB / "parametro-golfo/leaderboard"),
            str(output),
            "--cpu",
            "--reference",
            str(reference),
        ],
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_MODULES_CACHE": str(tmp_path / "hf"),
        },
        cwd=tmp_path,
        check=True,
    )
    report = json.loads(output.read_text())
    assert report["passed"] and not any(report["loading"].values())
    assert model.emb.weight is model.lm_head.weight
    unique = {id(x): x for x in wrapped.state_dict(keep_vars=True).values()}
    assert report["contar_parametros"] == sum(x.numel() for x in unique.values())


def test_training_slice_and_budget():
    import pytest
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    from phase0 import Phase0CausalLMWrapper
    from phase0.train_v3 import TrainSlice, train_dt_clda

    with pytest.raises(ValueError):
        TrainSlice(499999, 2)
    torch.manual_seed(101)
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
    wrapper = Phase0CausalLMWrapper.wrap(
        model, stage=0, use_dt_clda=True, use_eg_clr=True, eval_row_isolated=True
    )
    source = TrainSlice(0, rows=2, length=16)
    source.fit_center(wrapper)
    assert wrapper.dt_clda.mu.abs().sum() > 0
    audit = train_dt_clda(wrapper.dt_clda, source.delta_batches(wrapper))
    assert audit.steps == 2 and audit.tokens == 32
    assert all(t.grad is None for t in model.parameters())
    with pytest.raises(RuntimeError, match="budget"):
        train_dt_clda(wrapper.dt_clda, source.delta_batches(wrapper), budget=1)
    cache = source.candidate_batches(wrapper)
    data, target = cache([1, 0])
    assert torch.equal(target, source.tokens[[1, 0], 1:])
    assert data.features.isfinite().all() and not data.features.requires_grad
    assert torch.equal(data.features[0], cache([1])[0].features[0])
    x = source.tokens[:, :-1]
    assert torch.equal(wrapper(x).logits[0], wrapper(x[:1]).logits[0])


def test_tokenizer_equivalence():
    from phase0 import GBMC
    from phase0.corpus import TOKENIZER, token_bytes

    model = GBMC(16384)
    model.build_tables(TOKENIZER)
    pieces = {raw: i for i, raw in enumerate(token_bytes())}
    assert model.canon_id[pieces[b" el"]] == model.canon_id[pieces[b"El"]]
    assert model.stem4_id[pieces[b" para"]] == model.stem4_id[pieces[b" parada"]]
    assert model.stem4_id[pieces[b" el"]] != model.stem4_id[pieces[b"el"]]


def test_copy_abstention_preserves_other_readers():
    from phase0 import SoftBayesMetaMixer

    ids = torch.tensor([[1, 0]])
    base = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    expert = base.flip(-1)
    mixer = SoftBayesMetaMixer(prior=[1, 3, 4], eta_sb=0)
    q = mixer.mix(ids, base, [expert, base], abstain=(2, ids.eq(1)))
    assert torch.equal(q, torch.tensor([[[0.25, 0.75], [0.625, 0.375]]]))
