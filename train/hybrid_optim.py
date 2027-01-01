"""Quijote-X update rules for dense matrices, experts and sparse tables."""

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.utils.checkpoint import checkpoint

from quijote_x.modeling_quijote_x import dense_group

Group = dict[str, Any]
Params = Iterable[Tensor] | Iterable[Group]
FORBIDDEN = re.compile("engram|chorus|hash|ultramem|router|moe_bias", re.IGNORECASE)


class _MixedOptimizer(Optimizer):
    """Keep state dtypes independent of parameter dtype across checkpoint loads."""

    cpu_momentum: bool = False

    def load_state_dict(self, state_dict: dict) -> None:
        # The default loader casts *every* buffer (including INT8) to weight dtype.
        for saved, current in zip(
            state_dict["param_groups"], self.param_groups, strict=True
        ):
            assert saved.get("param_names") == current.get("param_names"), (
                f"Checkpoint optimizer names differ: {saved.get('param_names')}"
            )
        super().load_state_dict({**state_dict, "state": {}})
        for saved, current in zip(
            state_dict["param_groups"], self.param_groups, strict=True
        ):
            for idx, p in zip(saved["params"], current["params"], strict=True):
                if idx in state_dict["state"]:
                    self.state[p] = {
                        k: v.to("cpu" if self.cpu_momentum and k == "m" else p.device)
                        if isinstance(v, Tensor)
                        else v
                        for k, v in state_dict["state"][idx].items()
                    }

    def reset_state_for_params(self, new_params: Iterable[Tensor]) -> None:
        for p in new_params:
            self.state.pop(p, None)


def _cautious_update(p: Tensor, update: Tensor, group: Group) -> None:
    decay = torch.where(p * update > 0, p, 0)
    p.add_(update.add_(decay, alpha=group["weight_decay"]), alpha=-group["lr"])


def _rotate_variance(
    v: Tensor, old: Tensor | None, new: Tensor | None, axis: int
) -> None:
    """Transport a diagonal second moment between orthogonal bases."""
    if old is new:
        return
    change = old if new is None else new.T if old is None else new.T @ old
    rows = v if axis == 0 else v.T
    rows.copy_(change.square() @ rows)


class FullTwoSidedSOAP(_MixedOptimizer):
    def __init__(
        self,
        params: Params,
        lr: float = 0.0015,
        weight_decay: float = 0.1,
        freq: int = 10,
        wd_lr_squared: bool = False,
    ):
        self.wd_lr_squared = wd_lr_squared
        if freq < 1:
            raise ValueError("SOAP frequency must be positive")
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "freq": freq})
        self.soap_cond = torch.tensor(0.0)

    @staticmethod
    def _refresh(s: Group) -> None:
        bases = {}
        conds = {}
        for axis, key in enumerate(("L", "R")):
            if key not in s:
                continue
            # For a PSD covariance, trace bounds its largest eigenvalue.
            # A 5 ppm trace ridge caps the ideal condition at 200001 even
            # for rank-one factors. Keep the EMA free of accumulated ridge.
            factor = s[key].clone()
            ridge = (factor.trace() * 5e-6).clamp_min(1e-20)
            factor.diagonal().add_(ridge)
            eig, q = torch.linalg.eigh(factor)
            conds[axis] = eig[-1] / eig[0].clamp_min(1e-30)
            bases[axis] = q
        s["cond"] = torch.stack(list(conds.values())).max()
        if len(bases) == 2 and s["cond"] > 1e5:
            del bases[0 if conds[0] > conds[1] else 1]
        for axis in (0, 1):
            key = f"Q{axis}"
            _rotate_variance(s["v"], s.get(key), bases.get(axis), axis)
            s[key] = bases.get(axis)

    @torch.no_grad()
    def step(self) -> None:
        conds = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                s = self.state[p]
                if not s:
                    m, n = g.shape
                    s.update(t=0, m=torch.zeros_like(g), v=torch.zeros_like(g))
                    if m <= 2048 or m <= n:
                        s["L"] = g.new_zeros(m, m)
                    if n <= 2048 or n < m:
                        s["R"] = g.new_zeros(n, n)
                s["t"] += 1
                t = s["t"]
                if "L" in s:
                    s["L"].addmm_(g, g.T, beta=0.95, alpha=0.05)
                if "R" in s:
                    s["R"].addmm_(g.T, g, beta=0.95, alpha=0.05)
                if (t - 1) % group["freq"] == 0:
                    self._refresh(s)
                conds.append(s["cond"])
                left, right = s["Q0"], s["Q1"]
                m = s["m"].lerp_(g, 0.1)
                if left is not None:
                    m, g = left.T @ m, left.T @ g
                if right is not None:
                    m, g = m @ right, g @ right
                v = s["v"].lerp_(g.square(), 0.05)
                update = (m / (1 - 0.9**t)) / (
                    (v / (1 - 0.95**t)).clamp_min_(1e-16).sqrt_() + 1e-8
                )
                if right is not None:
                    update = update @ right.T
                if left is not None:
                    update = left @ update
                # Bound the entire delta, including cautious decay, in the
                # original coordinates after transporting the variance.
                update.add_(
                    torch.where(p * update > 0, p, 0), alpha=group["weight_decay"]
                )
                rms = update.norm() / math.sqrt(update.numel())
                p.add_(update.div_(rms.clamp_min(1.0)), alpha=-group["lr"])
        if conds:
            self.soap_cond = torch.stack(conds).max()


# Five Polar Express polynomials (modded-nanogpt, cushion=2, safety=.02)
# followed by a Newton-Schulz refinement near singular value 1.
_POLAR = (
    (8.156554525, -22.483292926, 15.878769915),
    (4.042929935, -2.808917466, 0.500017845),
    (3.891667802, -2.772484153, 0.506064818),
    (3.285753658, -2.368129493, 0.464490242),
    (2.346541326, -1.709782838, 0.423235512),
)


def _polar_express(x: Tensor) -> tuple[Tensor, Tensor]:
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.mT
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = (x / (1.02 * norm.clamp_min(1e-7))).bfloat16()
    for a, b, c in _POLAR:
        gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    x = torch.baddbmm(x, x @ x.mT, x, beta=1.5, alpha=-0.5)
    residual = (x @ x.mT).float() - torch.eye(x.size(1), device=x.device)
    error = residual.norm(dim=(-2, -1), keepdim=True) / math.sqrt(x.size(1))
    return (x.mT if transposed else x).float(), error


class NorMuonPolarExpress3D(_MixedOptimizer):
    """Each [expert, out, in] slice owns its normalization and cautious mask."""

    def __init__(
        self,
        params: Params,
        lr: float = 0.018,
        weight_decay: float = 0.05,
        *,
        cpu_momentum: bool = False,
        wd_lr_squared: bool = False,
    ):
        self.wd_lr_squared = wd_lr_squared
        self.cpu_momentum = cpu_momentum
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        self.pe_ortho_err = torch.tensor(0.0)

    @torch.no_grad()
    def step(self) -> None:
        errors = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                s = self.state[p]
                if not s:
                    experts, out, _ = g.shape
                    s.update(
                        m=torch.zeros_like(
                            g, device="cpu" if self.cpu_momentum else g.device
                        ),
                        v=g.new_zeros(experts, out, 1),
                    )
                momentum = s["m"].to(g.device).lerp_(g, 0.05)
                if self.cpu_momentum:
                    s["m"].copy_(momentum)
                live = momentum.norm(dim=(-2, -1), keepdim=True) >= 1e-7
                polar, error = _polar_express(torch.lerp(g, momentum, 0.95))
                errors.append(torch.where(live, error, 0).amax())
                variance = polar.square().mean(dim=-1, keepdim=True)
                v = s["v"]
                v.copy_(torch.where(live, v.lerp(variance, 0.05), v))
                update = polar * v.clamp_min(1e-12).rsqrt()
                dims = (-2, -1)
                update.mul_(
                    polar.norm(dim=dims, keepdim=True)
                    / update.norm(dim=dims, keepdim=True).clamp_min(1e-7)
                )
                mask = ((polar * g > 0) & live).float()
                update.mul_(mask / mask.mean(dim=dims, keepdim=True).clamp_min(1e-3))
                _cautious_update(p, update, group)
        if errors:
            self.pe_ortho_err = torch.stack(errors).max()


class SafeDenseAdEMAMix(_MixedOptimizer):
    def __init__(
        self,
        params: Iterable[tuple[str, Tensor]] | Iterable[Group],
        total_steps: int,
        lr: float = 0.002,
        weight_decay: float = 0.0,
        alpha: float = 5.0,
        beta3: float = 0.999,
    ):
        super().__init__(
            params,
            {
                "lr": lr,
                "weight_decay": weight_decay,
                "alpha": alpha,
                "beta3": beta3,
                "ramp": max(1, 0.15 * total_steps),
            },
        )

    def add_param_group(self, param_group: Group) -> None:
        params = list(param_group["params"])
        if params and isinstance(params[0], tuple):
            names, params = zip(*params, strict=True)
            param_group["param_names"] = list(names)
        param_group["params"] = list(params)
        names = param_group.get("param_names", [])
        assert len(names) == len(params), "AdEMAMix requires named parameters"
        for name in names:
            assert not FORBIDDEN.search(name), f"Forbidden AdEMAMix parameter {name}"
        super().add_param_group(param_group)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert not p.grad.is_sparse, "AdEMAMix requires dense gradients"
                g = p.grad.float()
                s = self.state[p]
                if not s:
                    s.update(
                        t=0,
                        m=torch.zeros_like(g),
                        v=torch.zeros_like(g),
                        slow=torch.zeros_like(g),
                    )
                s["t"] += 1
                t = s["t"]
                f = min((t - 1) / group["ramp"], 1.0)
                # Interpolate momentum half-lives (proportional to -1/log(beta)).
                beta3 = math.exp(
                    1 / ((1 - f) / math.log(0.9) + f / math.log(group["beta3"]))
                )
                m = s["m"].lerp_(g, 0.1)
                slow = s["slow"].lerp_(g, 1 - beta3)
                v = s["v"].lerp_(g.square(), 0.05)
                # A stale slow moment can outlive the fast second moment
                # by hundreds of steps, especially on rare embedding rows.
                denom = (v / (1 - 0.95**t)).sqrt_().add_(1e-8)
                bounded = slow.clamp(min=-denom, max=denom)
                numerator = m / (1 - 0.9**t) + group["alpha"] * f * bounded
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.addcdiv_(numerator, denom, value=-group["lr"])


def _sr_bf16(x: Tensor) -> Tensor:
    """Uniform noise in the discarded 16 mantissa bits, then truncate."""
    if x.is_cuda:
        bits = torch.randint(65536, x.shape, device=x.device, dtype=torch.int32)
    else:
        seed = int(torch.empty((), dtype=torch.int64).random_())
        rng = np.random.Generator(np.random.Philox(seed))
        bits = torch.from_numpy(rng.integers(65536, size=x.shape, dtype=np.int32))
    return (
        ((x.contiguous().view(torch.int32) + bits) & -65536)
        .view(torch.float32)
        .bfloat16()
    )


class RowAdamINT8Sparse(_MixedOptimizer):
    """One local Adam clock and variance per row. Only touched rows advance."""

    def __init__(
        self,
        params: Params,
        lr: float = 0.004,
        weight_decay: float = 0.0,
        chorus: bool = False,
        *,
        engram_wd_zero: bool = False,
        chorus_lr_mult: float = 1.0,
    ):
        super().__init__(
            params, {"lr": lr, "weight_decay": weight_decay, "chorus": chorus, "u": 0.0}
        )
        for group in self.param_groups:
            if group["chorus"]:
                group["lr"] *= chorus_lr_mult
                if "base_lr" in group:
                    group["base_lr"] *= chorus_lr_mult
                if engram_wd_zero:
                    group.update(weight_decay=0.0, wd1=0.0, wd2=0.0)

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        for state in self.state.values():
            if "scale" in state:
                state["scale"] = state["scale"].bfloat16()

    @torch.no_grad()
    def step(
        self, u: float | None = None, *, touched: dict[Tensor, Tensor] | None = None
    ) -> None:
        for group in self.param_groups:
            progress = group["u"] if u is None else u
            if group["chorus"] and progress <= 0.015:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                table = p.view(-1, p.shape[-1])
                if p.grad.is_sparse:
                    grad = p.grad.coalesce()
                    (rows,) = grad.indices()
                    g = grad.values().float()
                else:
                    grad = p.grad.reshape_as(table)
                    if touched is not None and p in touched:
                        rows = touched[p].flatten().long().unique()
                    else:
                        rows = grad.any(dim=1).nonzero().flatten()
                    g = grad.index_select(0, rows).float()
                if not rows.numel():
                    continue
                s = self.state[p]
                if not s:
                    shape = (len(table), 1)
                    s.update(
                        m=torch.zeros_like(table, dtype=torch.int8),
                        scale=p.new_zeros(shape, dtype=torch.bfloat16),
                        v=p.new_zeros(shape, dtype=torch.float32),
                        t=p.new_zeros(shape, dtype=torch.int32),
                    )
                t = s["t"].index_select(0, rows) + 1
                m = s["m"].index_select(0, rows).float() * (
                    s["scale"].index_select(0, rows).float() / 127
                )
                m.lerp_(g, 0.1)
                scale = m.abs().amax(dim=1, keepdim=True)
                quantized = (m / scale.clamp_min(1e-30) * 127).round().to(torch.int8)
                v = (
                    s["v"]
                    .index_select(0, rows)
                    .lerp_(g.square().mean(dim=1, keepdim=True), 0.05)
                )
                values = (
                    table.index_select(0, rows)
                    .float()
                    .mul_(1 - group["lr"] * group["weight_decay"])
                )
                values.addcdiv_(
                    m / (1 - 0.9**t),
                    (v / (1 - 0.95**t)).sqrt() + 1e-8,
                    value=-group["lr"],
                )
                if p.dtype == torch.bfloat16:
                    values = _sr_bf16(values)
                table.index_copy_(0, rows, values.to(p.dtype))
                s["m"].index_copy_(0, rows, quantized)
                s["scale"].index_copy_(0, rows, scale.bfloat16())
                s["v"].index_copy_(0, rows, v)
                s["t"].index_copy_(0, rows, t)


def active_rows(model: nn.Module) -> dict[Tensor, Tensor]:
    """Capture UltraMem and Chorus lookups, including rows with cancelling gradients."""
    touched = {}
    for module in model.modules():
        ids = getattr(module, "touched_indices", None)
        if callable(ids):
            for name, rows in ids().items():
                touched[getattr(module, name).weight] = rows.flatten()
        elif isinstance(ids, Tensor):
            touched[module.values] = ids.flatten()
    return touched


def _role(name: str, p: Tensor, sparse: bool) -> str:
    name = name.lower()
    leaf = name.removesuffix(".weight").split(".")[-1]
    if "router" in name or "moe_bias" in name:
        return "router"
    if leaf in ("keys_1", "keys_2"):
        return "keys"
    if leaf == "values" and ("ultramem" in name or "memory" in name):
        return "values"
    if sparse or (
        p.ndim == 2
        and leaf in ("exact", "canonical", "morph", "chorus", "bank", "table", "hash")
    ):
        return "chorus"
    if p.ndim == 3 and "experts" in name:
        return "muon"
    if p.ndim == 2 and leaf in (
        "emb",
        "ple",
        "embed_tokens",
        "wte",
        "lm_head",
        "embedding",
    ):
        return "G3a"
    if p.ndim == 2 and leaf not in (
        "knots",
        "slopes",
        "copy_scale",
        "constant",
        "core",
    ):
        return "soap"
    return "aux" if FORBIDDEN.search(name) else "dense"


def build_optimizers(
    model: nn.Module,
    total_steps: int,
    golfo: bool = False,
    *,
    inserted: set[Tensor] | None = None,
    soap_freq: int = 10,
    cpu_momentum: bool = False,
    wd_lr_squared: bool = False,
    max_emb_row_norm: float | None = None,
    engram_wd_zero: bool = False,
    chorus_lr_mult: float = 1.0,
) -> dict[str, Optimizer]:
    """Partition by identity, including tied embeddings and train-only projectors."""
    # Each tuple is (optimizer, Mini LR, Golfo LR, first WD, repeated WD).
    recipe = {
        "soap": ("soap", 0.0015, 0.0012, 0.10, 0.15),
        "muon": ("muon", 0.018, 0.015, 0.05, 0.12),
        "G3a": ("G3a", 0.003, 0.003, 0.01, 0.01),
        "G3b_decay": ("G3b_decay", 0.002, 0.002, 0.01, 0.01),
        "G3b_nodecay": ("G3b_nodecay", 0.002, 0.002, 0.0, 0.0),
        "G3c_port_a": ("G3c_port_a", 0.002, 0.002, 0.0, 0.0),
        "aux": ("aux", 0.002, 0.0015, 0.0, 0.0),
        "router": ("router", 0.001, 0.0008, 0.01, 0.05),
        "keys": ("rowadam", 0.002, 0.0015, 0.0, 0.0),
        "values": ("rowadam", 0.004, 0.003, 0.0, 0.08),
        "chorus": ("rowadam", 0.0015, 0.0015, 0.005, 0.04),
    }
    sparse = {
        m.weight
        for m in model.modules()
        if isinstance(m, (nn.Embedding, nn.EmbeddingBag)) and m.sparse
    }
    declared = {}
    tags = {
        "G1": "soap",
        "G2": "muon",
        **{role: role for role in recipe if role.startswith("G3")},
        "G3b": "dense",
        "G4a": "router",
        "G4b": "values",
        "G4c": "chorus",
    }
    for module in model.modules():
        get_groups = getattr(module, "get_optimizer_param_groups", None)
        if get_groups is not None:
            for tag, parameters in get_groups().items():
                for p in parameters:
                    assert p not in declared, "Duplicate optimizer assignment"
                    declared[p] = tags[tag]
    roles: dict[tuple[str, bool], list[tuple[str, Tensor]]] = defaultdict(list)
    trainable = {p for p in model.parameters() if p.requires_grad}
    for name, p in model.named_parameters():
        if p.requires_grad:
            role = declared[p] if p in declared else _role(name, p, p in sparse)
            if role == "dense":
                role = dense_group(name)
            if role == "values" and name.endswith(("keys_1", "keys_2")):
                role = "keys"
            roles[role, inserted is not None and p in inserted].append((name, p))
    dense = {
        p
        for (role, _), items in roles.items()
        if role.startswith("G3")
        for _, p in items
    }
    matrices = {
        p for (role, _), items in roles.items() if role == "soap" for _, p in items
    }
    for name, p in model.named_parameters(remove_duplicate=False):
        if p in matrices:
            assert p.ndim == 2 and not re.search(
                "qkv|gate_up|gateup|up_gate", name.lower()
            ), f"Split dense matrix required: {name}"
        if p in dense:
            assert p not in sparse and not FORBIDDEN.search(name), (
                f"Forbidden dense alias {name}"
            )
    groups: dict[str, list[Group]] = defaultdict(list)
    for (role, is_new), items in roles.items():
        key, mini_lr, golfo_lr, wd, wd2 = recipe[role]
        lr = golfo_lr if golfo else mini_lr
        names, params = zip(*items, strict=True)
        group = {
            "params": list(params),
            "param_names": list(names),
            "base_lr": lr,
            "inserted": is_new,
            "lr": lr,
            "weight_decay": wd,
            "wd1": wd,
            "wd2": wd2,
        }
        if role == "chorus":
            group["chorus"] = True
        groups[key].append(group)
    opts: dict[str, Optimizer] = {}
    if "soap" in groups:
        opts["soap"] = FullTwoSidedSOAP(
            groups["soap"], freq=soap_freq, wd_lr_squared=wd_lr_squared
        )
    if "muon" in groups:
        opts["muon"] = NorMuonPolarExpress3D(
            groups["muon"], cpu_momentum=cpu_momentum, wd_lr_squared=wd_lr_squared
        )
    for key in ("router", "aux", "G3a", "G3b_decay", "G3b_nodecay", "G3c_port_a"):
        if key in groups:
            opts[key] = torch.optim.AdamW(
                groups[key],
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=groups[key][0]["params"][0].is_cuda,
            )
    if "rowadam" in groups:
        opts["rowadam"] = RowAdamINT8Sparse(
            groups["rowadam"],
            engram_wd_zero=engram_wd_zero,
            chorus_lr_mult=chorus_lr_mult,
        )
    if max_emb_row_norm is not None:
        emb = next(
            m.get_input_embeddings().weight
            for m in model.modules()
            if hasattr(m, "get_input_embeddings")
        )

        @torch.no_grad()
        def guard_embedding(opt: Optimizer, args: tuple, kwargs: dict) -> None:
            emb.renorm_(2, 0, max_emb_row_norm)

        opts["G3a"].register_step_post_hook(guard_embedding)
    assigned = [
        p for opt in opts.values() for g in opt.param_groups for p in g["params"]
    ]
    assert len(assigned) == len(set(assigned)) and set(assigned) == trainable, (
        "Incomplete or overlapping optimizer partition"
    )
    return opts


def _floating_state(model: nn.Module) -> dict[str, Tensor]:
    # named_parameters deduplicates the LM head tied to the input embedding.
    return {
        **dict(model.named_parameters()),
        **{
            name: value
            for name, value in model.named_buffers()
            if value.is_floating_point()
        },
    }


def _teacher_kl(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    student = (student_logits.float() / 1.5).log_softmax(-1)
    banned = student.isneginf()
    teacher = (teacher_logits.float() / 1.5).masked_fill(banned, -torch.inf).softmax(-1)
    return F.kl_div(student.masked_fill(banned, 0.0), teacher, reduction="none").sum(-1)


class WSDSCooldownSoupAndEMA:
    """Update after each step. Fold the three snapshots into one running sum."""

    def __init__(
        self, golfo: bool = False, *, cpu_offload: bool = True, fast_ema: bool = False
    ):
        self.fast_ema = fast_ema
        self.step = 0
        self.cpu_offload = cpu_offload
        self.batches = (32, 64, 96) if golfo else (24, 48, 64)
        self.ema: dict[str, Tensor] = {}
        self.snapshots: dict[str, Tensor] = {}
        self.progress = 0.0

    def batch_size(self, u: float) -> int:
        return self.batches[int(u > 0.1) + int(u > 0.8)]

    def lr_scale(self, u: float) -> float:
        low = math.sqrt(self.batches[0] / self.batches[1])
        if u < 0.105:
            return low + (1 - low) * max(0.0, (u - 0.1) / 0.005)
        return max(0.01, 1 - 0.99 * math.sqrt(max(0.0, (u - 0.8) / 0.2)))

    def prepare(
        self,
        model: nn.Module,
        opts: dict[str, Optimizer],
        u: float,
        epoch: int,
        *,
        growth_scale: float = 1.0,
    ) -> None:
        scale = self.lr_scale(u)
        for opt in opts.values():
            for group in opt.param_groups:
                group["u"] = u
                group["weight_decay"] = group["wd1" if epoch == 1 else "wd2"]
                group["lr"] = group["base_lr"] * scale
                if group.get("inserted"):
                    group["lr"] *= growth_scale
                if getattr(opt, "wd_lr_squared", False):
                    group["weight_decay"] *= scale * (
                        growth_scale if group.get("inserted") else 1.0
                    )
                if group.get("chorus"):
                    group["lr"] *= min(1.0, max(0.0, (u - 0.015) / 0.015))
        if u >= 0.98:
            for module in model.modules():
                if isinstance(module, nn.BatchNorm1d):
                    module.eval()

    @torch.no_grad()
    def update(self, model: nn.Module, u: float) -> None:
        self.step += 1
        if u < 0.8:
            return
        rate = max(10 / (self.step + 9), 0.002) if self.fast_ema else 0.005
        state = _floating_state(model)
        weight = sum(
            w
            for at, w in ((0.8, 0.05), (0.9, 0.1), (0.95, 0.15))
            if self.progress < at <= u
        )
        for name, value in state.items():
            current = value.cpu().float() if self.cpu_offload else value.float()
            if name not in self.ema:
                self.ema[name] = current.clone()
                self.snapshots[name] = current * weight
            else:
                self.ema[name].add_((current - self.ema[name]) * rate)
                if weight:
                    self.snapshots[name].add_(current * weight)
        self.progress = u

    @torch.no_grad()
    def teacher(self, model: nn.Module, *args: Any, **kwargs: Any) -> Any:
        modes = {module: module.training for module in model.modules()}
        checkpointing = getattr(model, "gradient_checkpointing", None)
        state = _floating_state(model)
        originals: dict[str, Tensor] = {}
        try:
            if checkpointing is not None:
                model.gradient_checkpointing = False
            model.eval()
            for module in modes:
                if hasattr(module, "_tiled"):
                    # Avoid 64-row padding without enabling dropout or BN in children.
                    module.training = True
            if self.cpu_offload:
                # Swap in place between graphs. A second model would defeat offload.
                for name, value in state.items():
                    originals[name] = value.to("cpu", copy=True)
                    value.copy_(self.ema[name].to(dtype=value.dtype))
                return model(*args, **kwargs)
            weights = {k: self.ema[k].to(v) for k, v in state.items()}
            return torch.func.functional_call(model, weights, args, kwargs)
        finally:
            for name, original in originals.items():
                state[name].copy_(original)
            if checkpointing is not None:
                model.gradient_checkpointing = checkpointing
            for module, training in modes.items():
                module.training = training

    @staticmethod
    def distill(student_logits: Tensor, teacher_logits: Tensor, u: float) -> Tensor:
        if u < 0.82 or u >= 0.97:
            return student_logits.new_zeros(())
        # Keep only BF16 logits across backward, including for masked targets.
        x = student_logits.reshape(-1, student_logits.size(-1))
        y = teacher_logits.detach().reshape_as(x)
        if len(x) <= 256:
            kl = _teacher_kl(x, y)
        else:
            kl = torch.cat(
                [
                    checkpoint(
                        _teacher_kl, s, t, use_reentrant=False, preserve_rng_state=False
                    )
                    for s, t in zip(x.split(256), y.split(256), strict=True)
                ]
            )
        return (0.97 - u) * 1.5**2 * kl.mean()

    @torch.no_grad()
    def apply_soup(self, model: nn.Module) -> None:
        assert self.progress >= 0.95, "Missing cooldown snapshots"
        for name, value in _floating_state(model).items():
            current = value.cpu().float() if self.cpu_offload else value.float()
            mixed = current * 0.45 + self.ema[name] * 0.25 + self.snapshots[name]
            value.copy_(mixed.to(dtype=value.dtype))

    def state_dict(self) -> dict:
        return {
            "ema": self.ema,
            "snapshots": self.snapshots,
            "progress": self.progress,
            "step": self.step,
        }

    def load_state_dict(self, state: dict) -> None:
        self.step = state.get("step", 0)
        self.ema, self.snapshots, self.progress = (
            state["ema"],
            state["snapshots"],
            state["progress"],
        )
