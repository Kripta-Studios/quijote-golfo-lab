"""Logical GEMM FLOPs, excluding checkpoint replay as in the original audit."""

from dataclasses import dataclass
from math import ceil

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from quijote_x.blocks import HybridAttention, MHCLite
from quijote_x.tri_sparse import ReverseTaperedLatentMoE, UnifiedUltraMemV2


@dataclass(frozen=True)
class Profile:
    fixed: int
    pair: int
    max_pairs: int
    active: int

    @classmethod
    def from_model(cls, model: nn.Module, length: int) -> "Profile":
        cfg = model.config
        dense = extra = attention = routes = hashed = 0
        for layer in model.modules():
            if isinstance(layer, (nn.Linear, MHCLite)):
                dense += layer.weight.numel()
            elif isinstance(layer, UnifiedUltraMemV2):
                k = min(layer.side, layer.top_m)
                dense += layer.keys_1.numel() + layer.keys_2.numel() + 4
                # Shortlisted [k,2] @ core @ [2,k] replaces one core.
                extra += 4 * (k - 1) + 2 * k**2
            elif isinstance(layer, ReverseTaperedLatentMoE):
                routes += layer.top_k
                if layer.router is None:
                    hashed += layer.top_k
            elif isinstance(layer, HybridAttention):
                if layer.window is None or length <= layer.window:
                    chunk = layer.global_chunk
                    area = sum(
                        min(chunk, length - i) * min(length, i + chunk)
                        for i in range(0, length, chunk)
                    )
                else:
                    chunk = layer.local_chunk
                    area = ceil(length / chunk) * chunk * (chunk + layer.window)
                attention += 2 * area * cfg.hidden_size
        pair = 3 * cfg.l_lat * cfg.m_exp
        return cls(
            6 * ((dense + extra) * length + attention),
            6 * pair,
            routes * length,
            ceil(dense + (0.85 * (routes - hashed) + hashed) * pair),
        )

    def count(self, model: nn.Module, batch: int) -> int:
        counts = [
            (m.selected_indices < m.num_experts).sum()
            for m in model.modules()
            if isinstance(m, ReverseTaperedLatentMoE)
        ]
        return batch * self.fixed + self.pair * int(torch.stack(counts).sum())


@torch.no_grad()
def audit(model: nn.Module, tokens: torch.Tensor, profile: Profile) -> dict[str, int]:
    """One row, ungrouped because PyTorch 2.11 has no grouped_mm counter.

    Each training matrix product has two adjoints. Count the forward and
    multiply by three to avoid retaining an extra graph on small GPUs.
    """
    routers = {
        m: m.use_grouped_mm
        for m in model.modules()
        if isinstance(m, ReverseTaperedLatentMoE)
    }
    stats = [
        (b, b.clone())
        for m in model.modules()
        if isinstance(m, nn.BatchNorm1d)
        for b in m.buffers()
    ]
    checkpoint = model.gradient_checkpointing
    try:
        model.gradient_checkpointing = False
        for m in routers:
            m.use_grouped_mm = False
        with (
            torch.random.fork_rng(devices=[tokens.device] if tokens.is_cuda else []),
            sdpa_kernel(SDPBackend.MATH),
            torch.autocast(
                tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda
            ),
            FlopCounterMode(display=False) as counter,
        ):
            model(tokens[:1])
        actual = counter.get_total_flops() * 3
        expected = profile.count(model, 1)
        if abs(actual - expected) > actual * 0.01:
            raise RuntimeError(f"FLOP audit failed {actual=} {expected=}")
        return {"fcm": actual, "analytical": expected}
    finally:
        model.gradient_checkpointing = checkpoint
        for m, flag in routers.items():
            m.use_grouped_mm = flag
        for buffer, old in stats:
            buffer.copy_(old)
