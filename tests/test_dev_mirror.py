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

    from phase0.calibrate import observe, scores
    from phase0.dev_mirror import candidates
    from phase0.wrapper import Phase0CausalLMWrapper, backbone_outputs

    cfg = GPTNeoXConfig(
        vocab_size=16,
        hidden_size=8,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=16,
    )
    model = GPTNeoXForCausalLM(cfg).eval()
    x = torch.tensor([[1, 4, 5, 4, 5, 2, 7, 3, 2], [3, 4, 4, 8, 7, 5, 6, 9, 3]])
    params = candidates()[0]
    ids = x[:, :-1]
    z, h = backbone_outputs(model, ids)
    for stage, evidence in observe(
        x, z, h, {"mu": torch.zeros(8), "W_wh": torch.eye(8)}, params, False
    ):
        proposal = {
            **params,
            "mixer": dict(
                params["mixer"], prior=[0.9, 0.1] if stage == 5 else [0.9, 0.08, 0.02]
            ),
        }
        p = scores(x, evidence, stage, {**params, str(stage): proposal}, False)
        output = Phase0CausalLMWrapper.wrap(model, stage, proposal)(ids)
        torch.testing.assert_close(
            p,
            output.logits.softmax(-1).gather(-1, x[:, 1:, None]),
            rtol=1e-5,
            atol=2e-7,
        )
