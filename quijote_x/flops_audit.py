"""Audit one training forward and backward at a time, without recomputation.

The counter sees the actual layers at full width and length. At each layer
boundary a local sum supplies the upstream gradient. Detaching there frees the
layer and its gradients before allocating the next one. The CPU test uses
meta for the gather-only Chorus bank. See test_flops_audit for
an end-to-end comparison that accounts for variable expert traffic.
"""

import json
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict, dataclass
from decimal import Decimal
from math import floor
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .blocks import MHCLite, ReadoutSkip
from .chorus_engram import BilinearEngramToLogits, ChorusBank, FactorEngramInjector
from .config import QuijoteXConfig
from .gpu_lock import find_lab_root, gpu_lock
from .modeling_quijote_x import QuijoteXForCausalLM, QuijoteXLayer
from .tri_sparse import UnifiedUltraMemV2


@dataclass
class PhaseAudit:
    parameters: int
    serialized_elements: int
    parameter_groups: dict[str, int]
    dense_active: int
    sparse_layers: int
    real_pairs: int
    measured_real_k: float
    target_real_k: float
    measured_six_nd_per_token: float
    target_six_nd_per_token: float
    fcm_flops: int
    measured_fcm_per_token: float
    target_fcm_per_token: float
    all_real_fcm_per_token: float
    pairs_by_layer: list[int]
    ops: dict[str, dict[str, int]]


def _active_matrices(model: QuijoteXForCausalLM) -> int:
    """One use of each dense projection and product key per token."""
    active = 0
    for module in model.modules():
        if isinstance(module, (nn.Linear, MHCLite)):
            active += module.weight.numel()
        elif isinstance(module, UnifiedUltraMemV2):
            active += (
                module.keys_1.numel() + module.keys_2.numel() + module.core.numel()
            )
    return active


@torch.random.fork_rng(devices=[])
def audit_phase(
    config: QuijoteXConfig, length: int = 1000, seed: int = 101
) -> PhaseAudit:
    config = copy(config)
    config.use_grouped_mm = False
    torch.random.default_generator.manual_seed(seed)
    with torch.device("meta"):
        model = QuijoteXForCausalLM(config)
    d = config.hidden_size
    dense = _active_matrices(model)
    ops: dict[str, dict[str, int]] = {}
    pairs: list[int] = []

    def record(name: str, counter: FlopCounterMode) -> None:
        ops[name] = {
            str(k): v for k, v in counter.get_flop_counts().get("Global", {}).items()
        }

    ids = torch.randint(2, config.vocab_size, (1, length))
    docs = torch.zeros_like(ids)
    counter = FlopCounterMode(display=False)
    with sdpa_kernel(SDPBackend.MATH):
        if not config.use_chorus:
            chorus = None
        elif ids.is_cuda:
            bank = ChorusBank(config)
            bank.load_tokenizer(
                find_lab_root(Path(__file__))
                / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
            )
            with counter:
                context = bank(ids)
                context.sum().backward()
            chorus = context.detach().requires_grad_()
            del context, bank
            torch.cuda.empty_cache()
        else:
            with counter:
                model.chorus(ids.to("meta")).sum().backward()
            chorus = torch.randn(1, length, config.d_ch, requires_grad=True)
        if chorus is not None:
            record("chorus_lookup", counter)
        emb = nn.Embedding(config.vocab_size, d)
        h = emb(ids).detach().unsqueeze(2).repeat(1, 1, 2, 1)
        v0 = None
        for i, experts in enumerate(config.expert_counts):
            if chorus is not None and i in config.injection_layers:
                injector = FactorEngramInjector(config)
                with counter:
                    delta = injector(h.requires_grad_().mean(2), chorus, docs)
                    delta.sum().backward()
                record(f"injector_{i}", counter)
                h = h.detach() + delta.detach().unsqueeze(2)
            layer = QuijoteXLayer(config, i)
            with counter:
                y, v = layer(h.requires_grad_(), docs, v0, ids)
                y.sum().backward()
            record(f"layer_{i}", counter)
            pairs.append(
                int((layer.sparse.moe.selected_indices < experts).sum())
                if experts
                else 0
            )
            h, v0 = y.detach(), v.detach().requires_grad_()
            del layer, y, v

        state = h.mean(2).requires_grad_()
        readout = ReadoutSkip(d, eps=config.rms_norm_eps)
        bilinear = BilinearEngramToLogits(config) if chorus is not None else None
        with counter:
            output = readout(state, state, state, state)
            logits = nn.functional.linear(output, emb.weight)
            if bilinear is not None:
                logits = logits + bilinear(output, chorus)
            logits.sum().backward()
        record("readout_and_heads", counter)

    sparse_layers = sum(bool(n) for n in config.expert_counts)
    measured_k = sum(pairs) / (length * sparse_layers)
    hashed = sum(idx < config.hash_route_layers for idx in config.layer_map)
    real_pct = 85 + 15 * hashed / sparse_layers
    target_k = config.moe_top_k * real_pct / 100
    expert_weights = 3 * config.l_lat * config.m_exp
    observed_expert_flops = 6 * expert_weights * sum(pairs)
    max_expert_flops = 6 * expert_weights * config.moe_top_k * sparse_layers
    total = sum(sum(counts.values()) for counts in ops.values())
    fixed = total - observed_expert_flops
    return PhaseAudit(
        parameters=sum(p.numel() for p in model.parameters()),
        serialized_elements=sum(t.numel() for t in model.state_dict().values())
        - model.lm_head.weight.numel(),
        parameter_groups={
            group: sum(p.numel() for p in params)
            for group, params in model.get_optimizer_param_groups().items()
        },
        dense_active=dense,
        sparse_layers=sparse_layers,
        real_pairs=sum(pairs),
        measured_real_k=measured_k,
        target_real_k=target_k,
        measured_six_nd_per_token=(6 * dense * length + observed_expert_flops) / length,
        target_six_nd_per_token=(600 * dense + max_expert_flops * real_pct) / 100,
        fcm_flops=total,
        measured_fcm_per_token=total / length,
        target_fcm_per_token=(fixed * 100 + max_expert_flops * real_pct * length)
        / (100 * length),
        all_real_fcm_per_token=(fixed + max_expert_flops * length) / length,
        pairs_by_layer=pairs,
        ops=ops,
    )


def integrate(phase_a: float, phase_b: float, tokens: int, limit: int) -> dict:
    per_token = (Decimal(str(phase_a)) + 3 * Decimal(str(phase_b))) / 4
    adjusted = per_token * Decimal("1.008")
    return {
        "per_token": float(per_token),
        "base_total": round(tokens * per_token),
        "auxiliary_per_token": float(adjusted - per_token),
        "adjusted_per_token": float(adjusted),
        "total": round(tokens * adjusted),
        "within_limit": tokens * adjusted <= limit,
        "max_tokens": floor(limit / adjusted),
    }


def run_audit(cuda: bool) -> None:
    output = Path("artifacts/quijote_x") / (
        "flops_audit_report.json" if cuda else "flops_cpu.json"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "context": 1000,
        "batch": 1,
        "seed": 101,
        "backend": "SDPBackend.MATH",
        "use_grouped_mm": False,
        "method": (
            "FP32 module-wise forward + backward, synthetic inputs, train mode. "
            f"Full-shape Chorus lookup on {'CUDA' if cuda else 'meta'}. No checkpoint recompute. "
            "6ND counts dense projections, product keys/core and dispatched expert matrices. "
            "Measured routing comes from random initialization. Target projects only the "
            "expert GEMM term to 85% real routes. All-real assumes zero cheap routes. "
            "Auxiliary 0.8% is a budget estimate, shown separately from base totals."
        ),
        "phase_a_token_fraction": 0.25,
    }
    for family, tokens, limit, reference in (
        ("mini", 915_000_000, 298_900_000_000_000_000, 1_778_453_520),
        ("golfo", 2_310_000_000, 1_194_000_000_000_000_000, 6_334_889_800),
    ):
        phases = []
        for suffix in ("phase_a", "final"):
            preset = f"{family}_{suffix}"
            print(f"Counting {preset}", flush=True)
            if cuda:
                torch.cuda.manual_seed(101)
                torch.cuda.empty_cache()
            phases.append(audit_phase(getattr(QuijoteXConfig, preset)()))
        a, b = phases
        integrated = {}
        for name in (
            "measured_six_nd",
            "target_six_nd",
            "measured_fcm",
            "target_fcm",
            "all_real_fcm",
        ):
            metric = f"{name}_per_token"
            integrated[name] = integrate(
                getattr(a, metric), getattr(b, metric), tokens, limit
            )
        report[family] = {
            "tokens": tokens,
            "limit": limit,
            "final_parameter_delta_vs_docs": b.parameters - reference,
            "phase_a": asdict(a),
            "phase_b": asdict(b),
            "integrated": integrated,
        }
        print(json.dumps(integrated, indent=2), flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not all(
        report[f]["integrated"]["measured_fcm"]["within_limit"]
        for f in ("mini", "golfo")
    ):
        raise SystemExit("Observed route counts exceed the training budget")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    cuda = parser.parse_args().cuda
    torch.set_num_threads(4)
    from .gpu_lock import find_lab_root

    lock = find_lab_root(Path(__file__)) / "artifacts/gpu.lock"
    with (
        gpu_lock(lock) if cuda else nullcontext(),
        torch.device("cuda" if cuda else "cpu"),
    ):
        run_audit(cuda)


if __name__ == "__main__":
    main()
