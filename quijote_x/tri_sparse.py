"""Shared latent routing, sparse experts and rank-two product-key memory."""

from collections.abc import Callable
from math import isqrt, sqrt
from typing import Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blocks import RMSNorm
from .config import QuijoteXConfig
from .inner_routes import select_routes


def _drop_weights(
    weights: Tensor, probability: float, real: Tensor | None = None
) -> Tensor:
    keep = torch.rand_like(weights) >= probability
    if real is None:
        keep[:, :1] |= ~keep.any(1, keepdim=True)
    else:
        first = real.int().argmax(1, keepdim=True)
        missing = ~(keep & real).any(1, keepdim=True)
        keep.scatter_(1, first, keep.gather(1, first) | missing)
    return F.normalize(weights * keep, p=1, dim=1)


class Experts(nn.Module):
    def __init__(self, count: int, width: int, hidden: int) -> None:
        super().__init__()
        self.W_gate = nn.Parameter(torch.empty(count, hidden, width))
        self.W_up = nn.Parameter(torch.empty(count, hidden, width))
        self.W_down = nn.Parameter(torch.empty(count, width, hidden))
        for weight in self.parameters():
            nn.init.normal_(weight, std=weight.size(-1) ** -0.5)

    def _tiled(
        self, x: Tensor, counts: Tensor, experts: Tensor, *, tile: int = 64
    ) -> Tensor:
        # A fixed GEMM row count keeps eval reductions independent of other tokens' routes.
        blocks = (counts + tile - 1) // tile
        ids = torch.arange(len(counts), device=x.device).repeat_interleave(blocks)
        padding = blocks * tile - counts
        offsets = padding.cumsum(0) - padding
        pos = torch.arange(len(x), device=x.device) + offsets[experts]
        rows = x.new_zeros(len(ids) * tile, x.size(1)).index_copy_(0, pos, x)
        rows = rows.view(len(ids), tile, -1)
        w_gate = self.W_gate.to(x.dtype)
        w_up = self.W_up.to(x.dtype)
        w_down = self.W_down.to(x.dtype)
        gate = torch.bmm(w_gate.index_select(0, ids), rows.mT)
        up = torch.bmm(w_up.index_select(0, ids), rows.mT)
        y = torch.bmm(w_down.index_select(0, ids), F.silu(gate) * up).mT
        return y.flatten(0, 1).index_select(0, pos)

    def forward(
        self, x: Tensor, counts: Tensor, experts: Tensor, grouped: bool
    ) -> Tensor:
        if not self.training:
            return self._tiled(x, counts, experts, tile=64)
        if grouped and x.is_cuda and x.dtype == torch.bfloat16:
            # PyTorch's F.grouped_mm hits fast CUTLASS kernels on Hopper/Blackwell (sm_90+),
            # whereas Ampere/Ada (sm_80/89) is ~8x faster using batched cuBLAS GEMMs (_tiled).
            if (
                hasattr(F, "grouped_mm")
                and torch.cuda.get_device_capability(x.device)[0] >= 9
            ):
                offsets = counts.cumsum(0, dtype=torch.int32)
                gate = F.grouped_mm(x, self.W_gate.to(x.dtype).mT, offs=offsets)
                up = F.grouped_mm(x, self.W_up.to(x.dtype).mT, offs=offsets)
                return F.grouped_mm(
                    F.silu(gate) * up, self.W_down.to(x.dtype).mT, offs=offsets
                )
            return self._tiled(x, counts, experts, tile=128)
        parts = x.split(counts.tolist())
        outputs = []
        for rows, gate, up, down in zip(
            parts, self.W_gate.unbind(), self.W_up.unbind(), self.W_down.unbind()
        ):
            if rows.numel():
                activated = F.silu(F.linear(rows, gate)) * F.linear(rows, up)
                outputs.append(F.linear(activated, down))
        return torch.cat(outputs, dim=0)


class ReverseTaperedLatentMoE(nn.Module):
    def __init__(
        self,
        config: QuijoteXConfig,
        num_experts: int,
        *,
        layer_idx: int = 0,
        experts: Experts | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = config.moe_top_k
        self.use_grouped_mm = config.use_grouped_mm
        self.router_noise = config.router_noise
        self.expert_output_dropout = config.expert_output_dropout
        self.affinity = config.moe_affinity
        self.selected_indices: Tensor | None = None
        self.router = None
        if config.layer_map[layer_idx] < config.hash_route_layers:
            # One independent permutation per vocabulary row, isolated from model RNG.
            device = torch.empty(0).device
            rng = torch.Generator(device="cpu").manual_seed(
                101 + config.layer_map[layer_idx]
            )
            table = (
                torch.rand(config.vocab_size, num_experts, device="cpu", generator=rng)
                .topk(self.top_k, dim=1)
                .indices
            )
            self.register_buffer("tid2eid", table.to(device))
            self.experts = (
                experts
                if experts is not None
                else Experts(num_experts, config.l_lat, config.m_exp)
            )
            return
        self.router = nn.Linear(config.l_lat, num_experts + 16, bias=False)
        self.register_buffer(
            "bias_bal", torch.zeros(num_experts + 16, dtype=torch.float32)
        )
        self.experts = (
            experts
            if experts is not None
            else Experts(num_experts, config.l_lat, config.m_exp)
        )
        self.copy_scale = nn.Parameter(torch.ones(4, config.l_lat))
        self.constant = nn.Parameter(torch.empty(4, config.l_lat))
        nn.init.normal_(self.constant, std=0.02)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        if self.router is None:
            return super()._apply(fn, recurse)
        before = self.bias_bal
        super()._apply(fn, recurse)
        if self.bias_bal.dtype != torch.float32:
            self.bias_bal = before.to(self.bias_bal.device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def update_aux_loss_free_bias(self, snis_weights: Tensor, gamma_bal: float) -> None:
        if self.router is None:
            return
        selected = self.selected_indices
        if selected is None:
            raise RuntimeError("Run the router before updating the balancing bias")
        weights = snis_weights.to(selected.device, dtype=torch.float32).reshape(-1, 1)
        if weights.size(0) != len(selected):
            weights = weights.repeat_interleave(len(selected) // len(weights), dim=0)
        load = self.bias_bal.new_zeros(self.bias_bal.shape, dtype=torch.float32)
        load.scatter_add_(0, selected.flatten(), weights.expand_as(selected).flatten())
        load /= load.sum().clamp_min(1e-12)
        target = torch.full_like(load, 0.15 / 16)
        target[: self.num_experts] = 0.85 / self.num_experts
        self.bias_bal.add_((target - load).sign(), alpha=gamma_bal)

    def route(
        self,
        x: Tensor,
        input_ids: Tensor | None = None,
        inner_routes: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        if self.router is None:
            if input_ids is None:
                raise ValueError("Token IDs required for hash routing")
            indices = self.tid2eid[input_ids.flatten()]
            return indices, torch.full_like(
                indices, 1 / self.top_k, dtype=torch.float32
            )
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.router.weight.float())
            if self.training and self.router_noise:
                scale = logits.detach().std(dim=-1, keepdim=True)
                logits = logits + self.router_noise * scale * torch.randn_like(logits)
            scores = (
                logits.sigmoid()
                if self.affinity == "sigmoid"
                else F.softplus(logits).clamp_min(1e-12).sqrt()
            )
            if inner_routes is not None:
                return select_routes(
                    logits,
                    scores,
                    self.bias_bal,
                    self.top_k,
                    inner_routes,
                    self.num_experts,
                )
            indices = (scores + self.bias_bal).topk(self.top_k, dim=-1).indices
            return indices, F.normalize(scores.gather(1, indices), p=1, dim=1)

    def forward(
        self,
        x: Tensor,
        input_ids: Tensor | None = None,
        inner_routes: str | None = None,
    ) -> Tensor:
        indices, weights = self.route(x, input_ids, inner_routes)
        self.selected_indices = indices
        if self.training and self.expert_output_dropout:
            weights = _drop_weights(
                weights, self.expert_output_dropout, indices < self.num_experts
            )
        width = indices.size(1)
        flat = indices.flatten()
        weights = weights.reshape(-1, 1)
        output = x.new_zeros(
            (len(x) if self.training else flat.numel(), x.size(1)), dtype=torch.float32
        )

        def accumulate(pairs: Tensor, values: Tensor) -> None:
            rows = pairs // width if self.training else pairs
            output.index_add_(0, rows, values.float() * weights[pairs])

        real = (
            torch.arange(flat.numel(), device=x.device)
            if self.router is None
            else (flat < self.num_experts).nonzero().flatten()
        )
        if real.numel():
            experts, order = flat[real].int().sort(stable=True)
            real = real[order]
            counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int32)
            counts.scatter_add_(0, experts.long(), torch.ones_like(experts))
            rows = x.index_select(0, real // width)
            accumulate(real, self.experts(rows, counts, experts, self.use_grouped_mm))

        if self.router is not None:
            copy = flat - self.num_experts - 8
            copies = ((copy >= 0) & (copy < 4)).nonzero().flatten()
            accumulate(copies, x[copies // width] * self.copy_scale[copy[copies]])
            constants = (copy >= 4).nonzero().flatten()
            accumulate(constants, self.constant[copy[constants] - 4])
        if not self.training:
            output = output.view(len(x), width, -1).sum(dim=1)
        return output.to(x.dtype)


class _BagWeightGradient(torch.autograd.Function):
    """CUDA has BF16 embedding_bag value gradients but lacks per-sample gradients."""

    @staticmethod
    def forward(
        ctx, bag: Tensor, weights: Tensor, values: Tensor, indices: Tensor
    ) -> Tensor:
        ctx.save_for_backward(values, indices)
        return bag

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None, None]:
        values, indices = ctx.saved_tensors
        dw = grad.new_empty(indices.shape)
        for start in range(0, len(indices), 4096):
            part = slice(start, start + 4096)
            rows = values.index_select(0, indices[part].flatten())
            dots = (
                rows.view(*indices[part].shape, -1).float() * grad[part, None].float()
            )
            dw[part] = dots.sum(-1)
        return grad, dw, None, None


def _weighted_bag(indices: Tensor, values: Tensor, weights: Tensor) -> Tensor:
    fallback = (
        values.is_cuda and values.dtype == torch.bfloat16 and weights.requires_grad
    )
    bag = F.embedding_bag(
        indices,
        values,
        mode="sum",
        per_sample_weights=weights.detach() if fallback else weights,
    )
    if fallback:
        return _BagWeightGradient.apply(bag, weights, values, indices)
    return bag


class UnifiedUltraMemV2(nn.Module):
    def __init__(self, config: QuijoteXConfig) -> None:
        super().__init__()
        self.side = isqrt(config.mem_slots)
        self.top_m = config.mem_top_m
        self.ultramem_slot_dropout = config.ultramem_slot_dropout
        self.query = nn.Linear(config.l_lat, 2 * config.d_k, bias=False)
        self.bn_1 = nn.BatchNorm1d(config.d_k)
        self.bn_2 = nn.BatchNorm1d(config.d_k)
        self.keys_1 = nn.Parameter(torch.empty(2, self.side, config.d_k // 2))
        self.keys_2 = nn.Parameter(torch.empty_like(self.keys_1))
        self.core = nn.Parameter(torch.eye(2))
        self.values = nn.Parameter(torch.empty(config.mem_slots, config.d_val))
        nn.init.normal_(self.keys_1, std=config.d_k**-0.5)
        nn.init.normal_(self.keys_2, std=config.d_k**-0.5)
        nn.init.normal_(self.values, std=0.02 * sqrt(self.top_m))
        self.out_proj = (
            nn.Linear(config.d_val, config.l_lat, bias=False)
            if config.d_val != config.l_lat
            else nn.Identity()
        )
        self.norm = RMSNorm(config.l_lat, eps=config.rms_norm_eps)
        self.eta_mem = nn.Parameter(torch.tensor(0.1))
        self.touched_indices: Tensor | None = None

    def _candidates(
        self, q: Tensor, keys: Tensor, direction: Tensor
    ) -> tuple[Tensor, Tensor]:
        factors = torch.bmm(q.unflatten(-1, (2, -1)).transpose(0, 1), keys.mT)
        scores = factors[0] * direction[0] + factors[1] * direction[1]
        ids = scores.topk(min(self.side, self.top_m), dim=-1).indices
        return factors.gather(2, ids.expand(2, -1, -1)).transpose(0, 1), ids

    def forward(self, x: Tensor) -> Tensor:
        q1, q2 = self.query(x).chunk(2, dim=-1)
        # Discrete shortlist from the leading singular pair. Rerank with the full core.
        u, _, vh = torch.linalg.svd(self.core.detach().float())
        left, rows = self._candidates(self.bn_1(q1), self.keys_1, u[:, 0])
        right, cols = self._candidates(self.bn_2(q2), self.keys_2, vh[0])
        grid = torch.bmm(left.mT @ self.core, right)
        scores, pos = grid.flatten(1).topk(self.top_m, dim=1)
        width = rows.size(1)
        indices = rows.gather(1, pos // width) * self.side + cols.gather(1, pos % width)
        weights = scores.float().softmax(dim=1)
        if self.training and self.ultramem_slot_dropout:
            weights = _drop_weights(weights, self.ultramem_slot_dropout)
            self.touched_indices = indices[weights > 0]
        else:
            self.touched_indices = indices
        y = _weighted_bag(indices, self.values, weights.to(self.values.dtype))
        return self.eta_mem * self.norm(self.out_proj(y))


class TriSparseBlock(nn.Module):
    def __init__(
        self, config: QuijoteXConfig, num_experts: int, *, layer_idx: int = 0
    ) -> None:
        super().__init__()
        self.W_lat_down = nn.Linear(config.hidden_size, config.l_lat, bias=False)
        self.W_lat_up = nn.Linear(config.l_lat, config.hidden_size, bias=False)
        self.moe = ReverseTaperedLatentMoE(config, num_experts, layer_idx=layer_idx)
        self.memory = UnifiedUltraMemV2(config) if config.use_ultramem else None

    @property
    def ultramem(self) -> UnifiedUltraMemV2 | None:
        return self.memory

    def forward(
        self,
        x: Tensor,
        input_ids: Tensor | None = None,
        inner_routes: str | None = None,
    ) -> Tensor:
        latent = self.W_lat_down(x.flatten(0, 1))
        y = self.moe(latent, input_ids, inner_routes)
        if self.ultramem is not None:
            y = y + self.ultramem(latent)
        return self.W_lat_up(y).view_as(x)
