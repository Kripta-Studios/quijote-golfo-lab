from collections import Counter

from phase0.dev_mirror import GAZETTE, quotas


def test_strata():
    combined = Counter()
    for n in (700, 300):
        counts = quotas(n)
        assert sum(counts.values()) == n
        assert (
            sum(v for (_, source), v in counts.items() if source == "wiki")
            == n * 82 // 100
        )
        combined.update(counts)
    for lang, size in zip(("es", "gl", "ca", "eu"), (400, 200, 200, 200)):
        assert combined[lang, "gazette"] == size * 18 // 100
    for s in ["Ley 13/2019", "DOGC", "Artigo 4", "Ebazpena"]:
        assert GAZETTE.search(s)


def test_gpu_lock_releases_even_on_failure(tmp_path):
    import pytest

    from phase0.runtime import gpu_lock

    lock = tmp_path / "gpu.lock"
    with pytest.raises(RuntimeError), gpu_lock(lock):
        assert lock.exists()
        raise RuntimeError("interrupted")
    assert not lock.exists()
    with gpu_lock(lock):
        assert lock.exists()


def test_real_mirror_has_disjoint_rows_and_domain_totals(tmp_path):
    import json

    import pytest

    from phase0.dev_mirror import SHARD, build_mirror

    if not SHARD.is_file():
        pytest.skip("Training shard unavailable")
    path = tmp_path / "mirror.json"
    build_mirror(path)
    mirror = json.loads(path.read_text())
    seen = set()
    for split, n in [("tune", 700), ("check", 300)]:
        docs = mirror[split]
        assert Counter((d["lang"], d["domain"]) for d in docs) == quotas(n)
        for doc in docs:
            assert 385000 <= doc["row"] < 500000
            assert doc["row"] not in seen
            seen.add(doc["row"])
            assert 96 <= doc["length"] <= 1000


def test_calibration_matches_full_distribution():
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    from phase0.simplex import Evidence
    from phase0.wrapper import Phase0CausalLMWrapper, backbone_outputs

    class DFA(torch.nn.Module):
        def get_valid_mask(self, ids):
            return (torch.arange(16) != 15).expand(*ids.shape, 16)

        def apply_mask(self, z, ids):
            return z.masked_fill(~self.get_valid_mask(ids), -torch.inf).log_softmax(-1)

    cfg = GPTNeoXConfig(
        vocab_size=16,
        hidden_size=8,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=16,
    )
    model = GPTNeoXForCausalLM(cfg).eval()
    x = torch.tensor([[1, 15, 5, 4, 5, 2, 7, 3, 2], [3, 4, 4, 8, 7, 5, 6, 9, 3]])
    ids = x[:, :-1]
    mixer = {"prior": [0.7, 0.0, 0.2, 0.1], "eta_sb": 0.10}
    wrapper = Phase0CausalLMWrapper.wrap(
        model, params={"mixer": mixer, "unigram": {}}, dfa=DFA()
    )
    z, h = backbone_outputs(model, ids)
    z = wrapper.rls(ids, h, wrapper.dfa.apply_mask(z, ids), wrapper.W_rls, wrapper.mu)
    p = wrapper.mixer.temperature(ids, z)
    q = torch.stack(
        [
            p,
            wrapper.dawg(ids, p),
            wrapper.unigram(ids, p),
            wrapper.cache(ids, h, p, wrapper.mu, wrapper.W_wh),
        ],
        -1,
    )
    mask = wrapper.dfa.get_valid_mask(ids)
    obs = q.gather(2, x[:, 1:, None, None].expand(-1, -1, 1, 4)).squeeze(2)
    legal = (q * mask[..., None]).sum(2)
    evidence = Evidence(ids, obs, legal, torch.ones_like(ids))
    expected = evidence.likelihood(mixer)
    expected[0, 0] = 0
    assert (legal < 0.9999).any()
    assert wrapper.active_docs == ["unigram", "cache"]
    actual = wrapper(ids).logits.exp().gather(-1, x[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-7)


def test_weighted_simplex_and_blend():
    import torch

    from phase0.grids import BIAS, NEWTON, SOFT, SOLO, WEIGHTS
    from phase0.simplex import Evidence, solo_blends

    assert [len(g) for g in (BIAS, WEIGHTS, NEWTON, SOFT)] == [15, 192, 81, 35]
    assert [len(g) for g in SOLO.values()] == [27, 27, 36, 4, 27, 24, 64]
    obs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    weights = torch.tensor([[0.7, 0.3]])
    ev = Evidence(
        torch.ones(1, 2, dtype=torch.long), obs, torch.ones_like(obs), weights
    )
    torch.testing.assert_close(ev.em(), weights[0].double())
    scores, blend = solo_blends(
        obs[..., 0], obs[None, ..., 1], torch.ones(1, 1, 2), weights.double()
    )
    assert abs(float(blend[0]) - 0.3) < 0.001
    assert abs(float(scores[0]) - 0.88129) < 1e-5
    cfg, _ = ev.optimize()
    assert abs(cfg["prior"][0] - 0.7) < 0.001
    assert abs(sum(cfg["prior"]) - 1) < 1e-7


def test_training_only_mirror_shapes():
    import pytest

    from phase0.cal_indexes import LIMIT
    from phase0.dev_mirror import OUT, SHARD
    from phase0.mirror_scores import Mirror

    if not SHARD.exists() or not (OUT / "mirror.json").exists():
        pytest.skip("No real mirror")
    import json

    manifest = json.loads((OUT / "mirror.json").read_text())
    assert min(d["row"] for docs in manifest.values() for d in docs) >= LIMIT
    for screen, count in [(True, 200), (False, 700)]:
        docs = Mirror.load("tune", screen, "cpu")
        assert docs.ids.shape == (count, 1000)
        assert docs.valid[:, 999].any()
        assert docs.weights()[~docs.valid].sum() == 0
        if not screen:
            assert docs.valid.sum() == sum(d["length"] for d in manifest["tune"])
