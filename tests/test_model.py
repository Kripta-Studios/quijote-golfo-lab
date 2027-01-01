import json
import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from quijote_x.config import QuijoteXConfig as Config
from quijote_x.gpu_lock import gpu_lock
from quijote_x.modeling_quijote_x import QuijoteXForCausalLM as Model
from quijote_x.modeling_quijote_x import export_hf_checkpoint
from quijote_x.uploop import uploop_expand


@pytest.fixture
def model():
    torch.manual_seed(101)
    return Model(Config.tiny_smoke()).eval()


@torch.no_grad()
@pytest.mark.parametrize("kind", ["mini", "golfo"])
def test_growth_preserves_trained_readout_and_parameter_identity(kind):
    torch.manual_seed(102)
    sizes = {
        "vocab_size": 96,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "d_dense": 64,
        "d_shared": 16,
        "m_exp": 8,
        "mem_slots": 64,
        "mem_top_m": 4,
        "d_val": 8,
        "d_ch": 32,
        "exact_slots": 128,
        "canonical_slots": 64,
        "morph_slots": 32,
        "bilinear_rank": 8,
        "sliding_window": 8,
        "use_grouped_mm": False,
    }
    final = getattr(Config, kind + "_final")(**sizes)
    initial = getattr(Config, kind + "_phase_a")(**sizes)
    model = Model(initial).eval()
    model.readout.eta.uniform_()
    model.readout.lambda_back.fill_(0.24)
    for layer in model.layers:
        if layer.unet_gamma is not None:
            layer.unet_gamma.fill_(0.15)
        layer.attn_port.a.fill_(0.14)
    ids = torch.randint(2, 96, (2, 27))
    ids[0, 12] = 1
    before = model(ids).logits
    original = set(model.parameters())
    expanded, added = uploop_expand(model, final)
    assert original <= set(expanded.parameters())
    assert added == [k for k, p in expanded.named_parameters() if p not in original]
    assert (expanded(ids).logits - before).abs().max() < 1e-5
    assert set(expanded.state_dict()) == set(Model(final).state_dict())


@torch.no_grad()
def test_pr149(model):
    a = torch.randint(2, 96, (2, 25))
    a[:, 11] = 1
    ref = model(a).logits
    for changed, observed in [
        ((0, slice(15, None)), (0, slice(None, 15))),
        ((1, slice(None)), (0, slice(None))),
        ((0, slice(None, 11)), (0, slice(11, None))),
    ]:
        b = a.clone()
        b[changed] = 8
        torch.testing.assert_close(
            model(b).logits[observed], ref[observed], rtol=0, atol=0
        )
    assert torch.equal(model(a).logits, ref)


@pytest.mark.parametrize(
    "change", [{"d_shared": 32}, {"moe_top_k": 2}, {"mem_top_m": 2}]
)
def test_growth_rejects_changes_to_existing_layers(change):
    source = Model(Config.tiny_smoke(phase_a=True))
    with pytest.raises(ValueError):
        uploop_expand(source, Config.tiny_smoke(**change))
    assert len(source.layers) == 12


def test_backward_checkpoint_and_groups(model):
    model.train()
    model.gradient_checkpointing_enable()
    ids = torch.randint(2, 96, (2, 12))
    out = model(ids, labels=ids, output_hidden_states=True)
    assert out.h_out.shape == out.hidden_cpl.shape == (2, 12, 32)
    out.loss.backward()
    assert model.layers[2].sparse.ultramem.bn_1.num_batches_tracked.item() == 1
    assert model.emb.weight.grad.isfinite().all()
    groups = model.get_optimizer_param_groups()
    assert set(groups) == {
        "G1",
        "G2",
        "G3a",
        "G3b_decay",
        "G3b_nodecay",
        "G3c_port_a",
        "G4a",
        "G4b",
        "G4c",
    }
    params = [p for group in groups.values() for p in group]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert set(groups["G3a"]) == {
        model.lm_head.weight,
        *(layer.ple.weight for layer in model.layers[1:]),
    }
    embeddings = {
        m.weight for m in model.modules() if isinstance(m, torch.nn.Embedding)
    }
    for tag in ("G3b_decay", "G3b_nodecay", "G3c_port_a"):
        assert embeddings.isdisjoint(groups[tag])
    assert set(groups["G3c_port_a"]) == {
        p for name, p in model.named_parameters() if name.endswith("_port.a")
    }
    block = model.layers[2].sparse
    expected = {
        "G1": (
            model.layers[0].attention.W_q.weight,
            block.ultramem.query.weight,
            model.injectors["0"].value.weight,
            model.bilinear.W_vocab.weight,
        ),
        "G2": tuple(block.moe.experts.parameters()),
        "G3b_nodecay": (
            block.ultramem.bn_1.weight,
            block.ultramem.bn_1.bias,
            model.layers[0].attn_port.beta,
            model.layers[0].attn_port.norm.weight,
        ),
        "G3b_decay": (
            model.layers[0].attention.canon.weight,
            model.injectors["0"].conv.weight,
            block.ultramem.eta_mem,
            block.moe.constant,
            model.layers[0].ffn.knots,
        ),
        "G4a": (block.moe.router.weight,),
        "G4b": (block.ultramem.keys_1, block.ultramem.keys_2, block.ultramem.values),
        "G4c": tuple(model.chorus.parameters()),
    }
    for tag, members in expected.items():
        assert set(members) <= set(groups[tag])


@torch.no_grad()
def test_configured_rms_norm_epsilon():
    config = Config.tiny_smoke(rms_norm_eps=1e-4)
    model = Model(config)
    for module in model.modules():
        if isinstance(module, torch.nn.RMSNorm):
            assert module.eps == config.rms_norm_eps


@pytest.mark.parametrize("sparse_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(
    not torch.cuda.is_available() or os.getenv("CUDA_VISIBLE_DEVICES") == "-1",
    reason="requires CUDA",
)
def test_grouped_expert_amp(sparse_dtype):
    from quijote_x.gpu_lock import find_lab_root

    with gpu_lock(find_lab_root(Path(__file__)) / "artifacts/gpu.lock"):
        torch.manual_seed(101)
        config = Config.tiny_smoke(phase_a=True, use_grouped_mm=True, m_exp=16)
        model = Model(config).cuda().train()
        groups = model.get_optimizer_param_groups()
        for param in groups["G4b"] + groups["G4c"]:
            param.data = param.data.to(sparse_dtype)
        ids = torch.randint(2, config.vocab_size, (2, 32), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(ids, labels=ids).loss
        loss.backward()
        assert loss.isfinite()
        for weight in model.layers[2].sparse.moe.experts.parameters():
            assert weight.dtype == weight.grad.dtype == torch.float32
            assert weight.grad.isfinite().all() and weight.grad.any()
        for table in (
            model.chorus.exact.weight,
            model.layers[2].sparse.ultramem.values,
        ):
            assert table.grad.dtype == sparse_dtype
            assert table.grad.isfinite().all() and table.grad.any()


@torch.no_grad()
def test_m0_can_disable_memory_and_chorus():
    model = Model(Config.tiny_smoke(use_ultramem=False, use_chorus=False)).eval()
    ids = torch.arange(24).reshape(2, 12)
    out = model(ids, return_hidden=True)
    assert out.h_out.shape == out.hidden_cpl.shape == (2, 12, 32)
    assert torch.equal(out.logits, model.lm_head(out.h_out))
    groups = model.get_optimizer_param_groups()
    assert not groups["G4b"] and not groups["G4c"]


def test_selective_checkpoint_preserves_gradients_and_query_stats(model):
    model.train()
    ids = torch.randint(2, 96, (2, 15))
    model(ids, labels=ids).loss.backward()
    gradients = {
        k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    model.checkpoint_layers = frozenset({0, 3, 10, 14})
    model.gradient_checkpointing_enable()
    model(ids, labels=ids).loss.backward()
    assert model.layers[3].sparse.ultramem.bn_1.num_batches_tracked.item() == 2
    for k, p in model.named_parameters():
        if k in gradients:
            torch.testing.assert_close(p.grad, gradients[k])


@torch.no_grad()
def test_export(model, tmp_path, monkeypatch):
    x = torch.randint(2, 96, (2, 10))
    ref = model(x).logits
    export_hf_checkpoint(model, tmp_path)
    assert "--" not in json.dumps(
        json.loads((tmp_path / "config.json").read_text())["auto_map"]
    )
    from quijote_x.gpu_lock import find_lab_root

    leaderboard = find_lab_root(Path(__file__)) / "parametro-golfo/leaderboard"
    if (leaderboard / "verificar.py").exists():
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        monkeypatch.syspath_prepend(str(leaderboard))
        import verificar

        assert verificar.preparar_modelo(tmp_path, codigo_revisado=True)
        assert (
            verificar.contar_parametros(tmp_path)
            == sum(t.numel() for t in model.state_dict().values())
            - model.emb.weight.numel()
        )
    loaded_local = Model.from_pretrained(tmp_path)
    loaded_auto = AutoModelForCausalLM.from_pretrained(
        tmp_path, trust_remote_code=True, local_files_only=True
    )
    for loaded in (loaded_local, loaded_auto):
        assert loaded.emb.weight is loaded.lm_head.weight
        torch.testing.assert_close(
            loaded.state_dict(), model.state_dict(), atol=0, rtol=0
        )
    local_logits = loaded_local(x).logits
    torch.testing.assert_close(local_logits, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(local_logits, loaded_auto(x).logits, atol=0, rtol=0)
