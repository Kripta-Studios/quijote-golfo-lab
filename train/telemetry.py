"""Streaming train-only statistics. A missing population has no BPB."""

import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


def write_metrics(path: Path, record: dict) -> None:
    line = json.dumps(record, allow_nan=False, sort_keys=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


@torch.no_grad()
def num_zeros(model: nn.Module) -> dict[str, float]:
    """Element-weighted fractions including untouched rows, without densifying COO."""
    nonzero: dict[str, list[Tensor]] = {}
    totals: dict[str, int] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if ".experts." in name:
            key = "experts"
        elif name.startswith("chorus.") or name.endswith(
            ("memory.values", "memory.keys_1", "memory.keys_2")
        ):
            key = "memory"
        else:
            continue
        grad = p.grad.coalesce().values() if p.grad.is_sparse else p.grad
        nonzero.setdefault(key, []).append(grad.count_nonzero())
        totals[key] = totals.get(key, 0) + p.numel()
    return {
        k: 1 - int(torch.stack(parts).sum()) / totals[k] for k, parts in nonzero.items()
    }


def gradient_cosine(primary: Tensor, auxiliary: Tensor, tap: Tensor) -> float | None:
    if not auxiliary.requires_grad:
        return None
    a, b = (
        torch.autograd.grad(loss, tap, retain_graph=True)[0].float().flatten()
        for loss in (primary, auxiliary)
    )
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def gradients(optimizer: Optimizer) -> list[nn.Parameter]:
    return [
        p for g in optimizer.param_groups for p in g["params"] if p.grad is not None
    ]


def grad_norm(opt: Optimizer) -> Tensor:
    params = gradients(opt)
    if not params:
        return opt.param_groups[0]["params"][0].new_zeros(())
    return parameter_grad_norm(params)


def parameter_grad_norm(params: list[nn.Parameter]) -> Tensor:
    return torch.stack(
        [
            torch.linalg.vector_norm(
                p.grad.coalesce().values() if p.grad.is_sparse else p.grad,
                dtype=torch.float32,
            )
            for p in params
        ]
    ).norm()


@torch.no_grad()
def step_optimizer(
    opt: Optimizer, touched: dict[Tensor, Tensor] | None, measure: bool
) -> float | None:
    # Only retain copies of updated rows on sparse tables.
    views = []
    if measure:
        for p in gradients(opt):
            if touched is None:
                rows = None
            elif p in touched:
                rows = touched[p].unique()
            elif p.grad.is_sparse:
                rows = p.grad.coalesce().indices()[0]
            else:
                rows = None
            before = p if rows is None else p[rows]
            views.append((p, rows, before.to("cpu", copy=True)))
            del before
    if touched is None:
        opt.step()
    else:
        opt.step(touched=touched)
    if not views:
        return None
    delta = torch.stack(
        [
            ((p if r is None else p[r]).cpu().float() - v.float()).norm()
            for p, r, v in views
        ]
    )
    base = torch.stack([v.float().norm() for _, _, v in views])
    return float(delta.norm() / base.norm().clamp_min(1e-12))


class Dashboard:
    def __init__(self):
        self.first: dict[int, float] = {}
        self.last_seen: dict[str, Tensor] = {}
        self.reset()

    def reset(self) -> None:
        self.groups = torch.zeros(12, 2, dtype=torch.float64)
        self.ess = torch.zeros(2, 3, dtype=torch.float64)
        self.gaps: list[float] = []
        self.loads: dict[str, Tensor] = {}
        self.zeros = self.selections = 0
        self.step = 0

    @torch.no_grad()
    def observe(
        self,
        start: int,
        nrows: int,
        lang: Tensor,
        wiki: Tensor,
        gaz: Tensor,
        snis: Tensor,
        nll: Tensor,
        nbytes: Tensor,
    ) -> None:
        domain = torch.where(gaz > 0.5, 2, (wiki > 0.5).long())
        groups = lang.long() * 3 + domain
        values = torch.stack((nll / math.log(2), nbytes.float()), -1)
        totals = values.new_zeros(12, 2).index_add_(
            0, groups.flatten(), values.flatten(0, 1)
        )
        self.groups += totals.cpu()
        eu = lang == 3
        stats = torch.stack(
            [
                torch.stack((w.new_tensor(w.numel()), w.sum(), w.square().sum()))
                for w in (snis, snis[eu])
            ]
        )
        self.ess += stats.cpu()
        paired = (values * (groups == 10).unsqueeze(-1)).sum(1)
        for i, (bits, size) in enumerate(paired.tolist(), start):
            if not size:
                continue
            if i < nrows:
                self.first[i] = bits / size
            elif i < 2 * nrows and i - nrows in self.first:
                self.gaps.append(self.first[i - nrows] - bits / size)

    @torch.no_grad()
    def routing(self, model: nn.Module, step: int) -> None:
        self.step = step
        for name, module in model.named_modules():
            ids = getattr(module, "selected_indices", None)
            if ids is not None and hasattr(module, "num_experts"):
                n = module.num_experts
                count = torch.bincount(ids.flatten(), minlength=n + 16)
                self.loads[name] = self.loads.get(name, 0) + count[:n]
                self.zeros += int(count[n : n + 8].sum())
                self.selections += ids.numel()
            touched = getattr(module, "touched_indices", None)
            if isinstance(touched, Tensor):
                if name not in self.last_seen:
                    self.last_seen[name] = torch.full(
                        (len(module.values),),
                        -1000,
                        dtype=torch.int32,
                        device=touched.device,
                    )
                self.last_seen[name][touched.flatten()] = step

    def metrics(self) -> dict:
        labels = [
            f"{l}/{d}"
            for l in ("ES", "CA", "GL", "EU")
            for d in ("web", "wiki", "gazette")
        ]
        bpb = {
            k: b / n if n else None
            for k, (b, n) in zip(labels, self.groups.tolist(), strict=True)
        }
        ess = [s * s / (n * q) if q else None for n, s, q in self.ess.tolist()]
        entropy = []
        dead = 0
        for counts in self.loads.values():
            p = counts / counts.sum().clamp_min(1)
            entropy.append(
                float(torch.special.entr(p).sum()) / math.log(max(2, len(p)))
            )
            dead += int((counts == 0).sum())
        slots = sum(t.numel() for t in self.last_seen.values())
        used = sum(int((t > self.step - 1000).sum()) for t in self.last_seen.values())
        return {
            "bpb": bpb,
            "mem_gap_eu_wiki": sum(self.gaps) / len(self.gaps) if self.gaps else None,
            "paired_rows": len(self.gaps),
            "snis_ess_ratio": ess[0],
            "snis_ess_eu": ess[1],
            "router_norm_H": sum(entropy) / len(entropy) if entropy else None,
            "dead_experts_cnt": dead,
            "moe_pp_zero_frac": self.zeros / self.selections
            if self.selections
            else None,
            "um_slot_util_1k": used / slots if slots else None,
        }
