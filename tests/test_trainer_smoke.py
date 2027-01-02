"""Run as a module for the locked, full-vocabulary CUDA smoke test."""

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from train.dist_align import Alignment
from train.telemetry import Dashboard
from train.train_quijote import (
    Config,
    Costs,
    ParquetRows,
    SpikeGuard,
    Trainer,
    byte_lengths,
    export,
    gpu_lock,
    plan_steps,
)


def test_hf_export_round_trip(tmp_path):
    from safetensors.torch import load_file
    from transformers import GPT2Config, GPT2LMHeadModel

    class TinyLM(GPT2LMHeadModel):
        def __init__(self, config):
            super().__init__(config)
            self.transformer.register_buffer(
                "bias_bal", torch.tensor([0.123456], dtype=torch.float32)
            )
            self.register_buffer("indices", torch.arange(3))
            self.register_buffer("enabled", torch.tensor(True))

    config = GPT2Config(vocab_size=16, n_layer=1, n_head=1, n_embd=8, n_positions=8)
    model = TinyLM(config)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    original_config = config.to_dict()
    tokenizer = tmp_path / "source.json"
    tokenizer.write_bytes(b'{"version":"1.0"}')
    path = tmp_path / "ck_010"
    export(model, path, tokenizer)
    assert model.config is config and config.to_dict() == original_config
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert (path / "tokenizer.json").read_bytes() == tokenizer.read_bytes()
    assert json.loads((path / "tokenizer_config.json").read_text()) == {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    assert json.loads((path / "config.json").read_text())["dtype"] == "bfloat16"
    saved = load_file(path / "model.safetensors")
    assert saved.keys() == before.keys() - {"lm_head.weight"}  # tied embedding
    for name, value in saved.items():
        expected = before[name]
        if expected.is_floating_point() and name != "transformer.bias_bal":
            expected = expected.bfloat16()
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    loaded = TinyLM.from_pretrained(path, dtype="auto")
    assert all(p.dtype == torch.bfloat16 for p in loaded.parameters())
    torch.testing.assert_close(
        loaded.transformer.bias_bal, before["transformer.bias_bal"]
    )
    assert loaded.lm_head.weight is loaded.transformer.wte.weight


def test_export_restores_config_on_failure(tmp_path):
    class BrokenModel(nn.Linear):
        def save_pretrained(self, path, **kwargs):
            assert self.config.dtype == torch.bfloat16
            assert self.weight.dtype == torch.float32
            raise OSError("save failed")

    model = BrokenModel(4, 2)
    model.config = config = SimpleNamespace(dtype=torch.float32)
    with pytest.raises(OSError, match="save failed"):
        export(model, tmp_path)
    assert model.config is config and config.dtype == torch.float32


def test_cuts_and_teacher():
    scores = np.random.default_rng(42).random(25000)
    costs = Costs(3000, 0, 0, 1000)
    steps = plan_steps(3000 * 20000, costs, scores, False)
    assert [s.end for s in steps if s.cut] == [
        6000000,
        15000000,
        30000000,
        45000000,
        60000000,
    ]
    assert all(a.start + a.size == b.start for a, b in itertools.pairwise(steps))
    eligible = [s for s in steps if 0.82 <= s.u < 0.97]
    chosen = [s for s in steps if s.kd]
    assert len(chosen) == round(len(eligible) / 10)

    def score(s):
        return scores[s.start : s.start + s.size].mean()

    assert min(map(score, chosen)) >= max(score(s) for s in eligible if not s.kd)


def test_rows_wrap(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "train-00000-of-00004.parquet"
    pq.write_table(
        pa.table(
            {
                "tokens": pa.array(
                    [[i] * 1001 for i in range(5)], type=pa.list_(pa.uint16(), 1001)
                )
            }
        ),
        path,
        row_group_size=2,
    )
    stream = ParquetRows(path)
    assert stream.read(4, 8, 2).tolist() == [[i] * 3 for i in (4, 0, 1, 2, 3, 4, 0, 1)]


def test_guard():
    g = SpikeGuard()
    for _ in range(30):
        assert g.accept(1.0, True)
    assert not g.accept(9.0, True)
    assert not g.accept(1.0, False)
    assert not g.accept(float("nan"), True)
    assert g.accept(1.0, True)


def test_paired_bpb():
    d = Dashboard()
    eu = torch.full((2, 2), 3)
    wiki = torch.ones(2, 2)
    d.observe(
        0,
        2,
        eu,
        wiki,
        wiki * 0,
        wiki,
        wiki * 2 * torch.log(torch.tensor(2.0)),
        wiki * 2,
    )
    d.observe(
        3, 2, eu[:1], wiki[:1], wiki[:1] * 0, wiki[:1], wiki[:1] * 0, wiki[:1] * 2
    )
    m = d.metrics()
    assert m["mem_gap_eu_wiki"] == pytest.approx(1)
    assert m["bpb"]["EU/wiki"] == pytest.approx(2 / 3)
    assert m["snis_ess_ratio"] == 1


class Memory(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.values = nn.Parameter(torch.randn(256, d, dtype=torch.bfloat16) * 0.04)
        self.touched_indices = None

    def forward(self, ids, weights):
        self.touched_indices = ids[weights > 0]
        return (
            F.embedding(ids, self.values, sparse=True).float() * weights.unsqueeze(-1)
        ).sum(-2)


class TinyTriSparse(nn.Module):
    """Single causal block with a tied head, MoE, product keys and bigram lookup."""

    def __init__(self, vocab: int, d: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.10)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.router = nn.Linear(d, 5, bias=False)
        self.num_experts = 4
        self.register_buffer("bias_bal", torch.zeros(5))
        self.experts = nn.Module()
        self.experts.W_up = nn.Parameter(torch.randn(4, d, d) / d**0.5)
        self.experts.W_down = nn.Parameter(torch.randn(4, d, d) / d**0.5)
        self.query_bn = nn.BatchNorm1d(d)
        self.query = nn.Linear(d, 32, bias=False)
        self.ultramem = Memory(d)
        self.chorus = nn.Embedding(1024, d, sparse=True, dtype=torch.bfloat16)
        nn.init.normal_(self.chorus.weight, std=0.04)
        self.norm = nn.LayerNorm(d)
        self.final = nn.LayerNorm(d)

    def get_input_embeddings(self):
        return self.emb

    @torch.no_grad()
    def update_aux_loss_free_bias(self, weights, gamma):
        load = torch.zeros_like(self.bias_bal)
        load.scatter_add_(
            0, self.selected_indices.flatten(), weights.flatten().repeat_interleave(2)
        )
        target = load.new_tensor([0.2125] * 4 + [0.15])
        self.bias_bal.add_((target - load / load.sum()).sign(), alpha=gamma)

    def forward(self, x, return_hidden=False, anti=None):
        h = self.emb(x)
        bigram = self.chorus((x + 31 * F.pad(x[:, :-1], (1, 0))) % 1024).float()
        if anti:
            h = anti.neftune(h)
            bigram = anti.chorus_lookup_dropout(bigram)
        h = self.norm(h + bigram)
        q, k, v = [m(h).unsqueeze(1) for m in (self.q, self.k, self.v)]
        mid = h + self.o(
            F.scaled_dot_product_attention(q, k, v, is_causal=True).squeeze(1)
        )
        logits = self.router(mid).float()
        if anti:
            logits = anti.router_noise(logits)
        val, idx = (logits + self.bias_bal).topk(2, -1)
        self.selected_indices = idx.reshape(-1, 2)
        flat = mid.flatten(0, 1)
        selected = self.selected_indices
        real = selected < 4
        rows, cols = real.nonzero(as_tuple=True)
        e = selected[rows, cols]
        z = F.silu(torch.bmm(flat[rows, None, :], self.experts.W_up[e]))
        expert = torch.bmm(z, self.experts.W_down[e]).squeeze(1).float()
        output = flat.new_zeros(len(flat), 2, flat.size(-1))
        output[rows, cols] = expert
        output = output.view(*x.shape, 2, -1)
        if anti:
            output = anti.expert_output_dropout(output)
        moe = (output * val.softmax(-1).unsqueeze(-1)).sum(-2)
        left, right = self.query(self.query_bn(flat)).float().chunk(2, -1)
        scores = (left.unsqueeze(-1) + right.unsqueeze(-2)).reshape(*x.shape, -1)
        values, ids = scores.topk(4, -1)
        weights = values.softmax(-1)
        if anti:
            weights = anti.ultramem_slot_dropout(weights)
        out = self.final(mid + moe + self.ultramem(ids, weights))
        return SimpleNamespace(
            logits=F.linear(out, self.emb.weight), h_out=out, hidden_cpl=mid
        )


def test_train_wrap_resume(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    torch.set_num_threads(2)
    shard = tmp_path / "train-00000-of-00004.parquet"
    rows = 61
    ids = np.random.default_rng(42).integers(1, 96, size=(rows, 1001))
    pq.write_table(pa.table({"tokens": ids.tolist()}), shard)
    data = ParquetRows(shard)
    tokenizer = tmp_path / "source.json"
    tokenizer.write_bytes(b'{"version":"1.0"}')
    metadata = Alignment.from_segments(
        np.arange(rows + 1),
        np.full(rows, 1001),
        np.arange(rows) % 4,
        np.ones(rows),
        np.zeros(rows),
    )
    cfg = Config(
        1_240_000_000,
        Costs(900000, 60000, 30000, 300000),
        10000,
        length=8,
        microbatch=32,
        log_every=4,
    )

    def create(name):
        torch.manual_seed(101)
        return Trainer(
            TinyTriSparse(96, 8),
            data,
            metadata,
            torch.ones(96),
            torch.ones(96),
            cfg,
            tmp_path / name,
            tokenizer=tokenizer,
        )

    failed = create("nan-gradient")
    before = {k: v.clone() for k, v in failed.net.state_dict().items()}
    failed.net.model.o.weight.register_hook(
        lambda grad: torch.full_like(grad, float("nan"))
    )
    summary = failed.run(1)
    assert summary["skips"] == summary["nonfinite"] == 1
    assert summary["tokens"] == 24 * 8 and summary["flops_ext_audit_cum"] > 0
    assert all(torch.equal(before[k], v) for k, v in failed.net.state_dict().items())
    assert all(not opt.state for opt in failed.opts.values())

    full = create("full")
    result = full.run()
    assert result["filas_repetidas"] == result["tokens"] // 8 - rows
    assert result["nonfinite"] == 0
    assert set(full.opts) == {
        "soap",
        "muon",
        "G3a",
        "G3b_nodecay",
        "G3b_decay",
        "router",
        "rowadam",
    }
    assert len(list((tmp_path / "full").glob("ck_*/model.safetensors"))) == 5
    assert len(list((tmp_path / "full").glob("ck_*/tokenizer.json"))) == 5
    without_soup = create("without_soup")
    without_soup.config = replace(cfg, final_soup=False)
    assert without_soup.run()["tokens"] == result["tokens"]
    assert full.history == without_soup.history
    assert any(
        not torch.equal(p, q)
        for p, q in zip(
            full.net.parameters(), without_soup.net.parameters(), strict=True
        )
    )
    without_soup.schedule.apply_soup(without_soup.net.model)
    for p, q in zip(full.net.parameters(), without_soup.net.parameters(), strict=True):
        assert torch.equal(p, q)
    split = create("split")
    split.run(6)
    with split.log.open("a") as log:
        log.write("interrupted write")
    again = create("split")
    again.resume()
    assert again.run() == result
    assert full.history == again.history
    assert full.log.read_bytes() == again.log.read_bytes()
    for p, q in zip(full.net.parameters(), again.net.parameters(), strict=True):
        assert torch.equal(p, q)
    assert any(
        json.loads(line)["paired_rows"] for line in again.log.read_text().splitlines()
    )


def cuda_smoke(root: Path, output: Path):
    data = ParquetRows(root / "datos/data/train-00000-of-00004.parquet")
    meta = Alignment.load(root / "artifacts/train/minigolfo_500k_distalign.npz")
    sizes = byte_lengths(
        root / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    )
    unigram = data.unigrams(len(sizes))
    # The smallest spend with whole rows at every cut is 122,760 units.
    # Eighteen such multiples yield 500 steps under Mini CBS.
    unit = 46_000_000
    span = math.lcm(20 * 99, 20 * 93, 4 * 90)
    cfg = Config(
        math.ceil(18 * span * unit * 10000 / 9965),
        Costs(90 * unit, 6 * unit, 3 * unit, 30 * unit),
        len(sizes) * 32 + 4 * 32**2 + 4 * 32**2 + 32 * (32 + 5),
        length=1000,
        microbatch=8,
    )
    with gpu_lock(root / "artifacts/gpu.lock"):
        torch.manual_seed(101)
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)

        def create():
            return Trainer(
                TinyTriSparse(len(sizes)).cuda(),
                data,
                meta,
                unigram,
                sizes,
                cfg,
                output,
            )

        trainer = create()
        print(
            len(trainer.steps),
            [(s.cut, s.end) for s in trainer.steps if s.cut],
            flush=True,
        )
        assert len(trainer.steps) == 500
        assert {24, 48, 64} <= {s.size for s in trainer.steps}
        trainer.run(250)
        resumed = create()
        resumed.resume()
        assert resumed.index == 250
        assert all(
            torch.equal(p, q)
            for p, q in zip(
                trainer.net.parameters(), resumed.net.parameters(), strict=True
            )
        )
        del trainer
        result = resumed.run()
        torch.cuda.synchronize()
        result.update(
            first50=np.mean(resumed.history[:50]),
            last50=np.mean(resumed.history[-50:]),
            gpu=torch.cuda.get_device_name(),
            peak_bytes=torch.cuda.max_memory_allocated(),
            optimizers=list(resumed.opts),
            kd_steps=sum(bool(s.kd) for s in resumed.steps),
            skipped_steps=resumed.skipped_steps,
            kd_rows=sum(s.kd for s in resumed.steps),
            eligible_steps=sum(0.82 <= s.u < 0.97 for s in resumed.steps),
            min_loss=min(resumed.history),
            max_loss=max(resumed.history),
        )
        assert result["kd_flops"] <= result["kd_reserve"]
        assert result["flops_ext_audit_cum"] <= cfg.limit
        assert result["nonfinite"] == 0 and result["last50"] < result["first50"]
        print(json.dumps(result, indent=2), flush=True)
        (output / "smoke.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys

    cuda_smoke(Path("../..").resolve(), Path(sys.argv[1]))


def test_budget_alignment_and_teacher_cap():
    from train.train_quijote import config_from_audit

    for track in ("mini", "golfo"):
        audit = {
            "context": 1000,
            track: {
                "phase_b": {
                    "all_real_fcm_per_token": 412345678,
                    "target_six_nd_per_token": 300000000,
                }
            },
        }
        cfg = config_from_audit(audit, track, 8, 101)
        scores = np.random.default_rng(42).random(500000)
        steps = plan_steps(cfg.limit, cfg.costs, scores, cfg.golfo)
        end = steps[-1].end
        assert end <= cfg.budget * 0.9965
        assert [s.end * 100 // end for s in steps if s.cut] == [10, 25, 50, 75, 100]
        assert all(s.end * 100 == s.cut * end for s in steps if s.cut)
        assert sum(s.kd for s in steps) * cfg.costs.teacher <= end // 200
        assert all(0 <= s.kd <= s.size for s in steps)
        assert sum(s.kd > 0 for s in steps) == round(
            sum(0.82 <= s.u < 0.97 for s in steps) / 10
        )


def test_session3_rates():
    from train.losses import AntiMemV2AndJha2026Controller
    from train.train_quijote import _regularize

    model = nn.Module()
    model.layers = nn.ModuleList()
    model.chorus = nn.Module()
    model.chorus.dropout = 0.0
    model.router_noise = 0.0
    model.expert_output_dropout = 0.0
    model.emb = nn.Embedding(8, 4)
    model.get_input_embeddings = lambda: model.emb
    anti = AntiMemV2AndJha2026Controller(
        0.90, torch.tensor([1, 2]), torch.tensor([[1.0, 3.0], [1.0, 3.0]])
    )
    with _regularize(model, anti):
        assert torch.equal(
            (torch.full((4, 1), 0.26) >= model.expert_output_dropout).flatten(),
            torch.tensor([True, True, True, False]),
        )
        assert (torch.full((2, 2, 4), 0.21) >= model.chorus.dropout).sum() == 12
        torch.testing.assert_close(
            (model.router_noise * torch.ones(4, 1)).flatten(),
            torch.tensor([0.0, 0.0, 0.15, 0.1875]),
        )
    assert (
        model.chorus.dropout == model.expert_output_dropout == model.router_noise == 0.0
    )


def test_rho_document_selection_and_epoch_wrap():
    from train.reference import PrefixReference, high_register

    class Stream:
        def read(self, start, size, length):
            values = np.full((2, 1001), 3)
            values[0, :3] = [5, 6, 1]
            values[1, 2] = 1
            return values[start : start + size]

    metadata = Alignment.from_segments(
        [0, 2, 4], [3, 1001, 3, 1001], [0, 2, 3, 1], [1, 0, 0, 0], [0, 0, 0, 1]
    )
    selected = high_register(Stream(), metadata, 0, 2)
    assert selected.tolist() == [5, 6, 1] + [3] * 998 + [1]
    queries = []

    class MockIndex:
        def for_block(self, block, *, epoch):
            queries.append((block, epoch))
            return self

        def query_batch(self, x, base, *, max_order):
            assert max_order == 8
            return base

    ref = PrefixReference(MockIndex(), 40, 8)
    x = torch.ones((5, 7), dtype=torch.long)
    result = ref(37, x, x)
    assert torch.allclose(result, torch.full_like(result, math.log(8)))
    assert queries == [(18, 1), (19, 1), (0, 2)]
