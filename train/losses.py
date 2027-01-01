"""Quijote training losses. Token t consumes x[t] and predicts y[t] = x[t+1]."""

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from train.reference import PrefixReference

EOS = 1


def _ramp(u: float, start: float, stop: float) -> float:
    return min(1.0, max(0.0, (u - start) / (stop - start)))


def _weight(u: float, warmup: float, peak: float, decay: float, stop: float) -> float:
    if u >= stop:
        return 0.0
    return (
        peak * _ramp(u, 0, warmup) * (1 + math.cos(math.pi * _ramp(u, decay, stop))) / 2
    )


def mtp_weight(u: float) -> float:
    return _weight(u, 0.03, 0.25, 0.50, 0.70)


def cpl_weight(u: float) -> float:
    return _weight(u, 0.05, 0.05, 0.55, 0.75)


class AntiMemV2AndJha2026Controller:
    """One controller per batch. Epoch is one-based, or [B] across a wrap."""

    def __init__(
        self, u: float, epoch: int | Tensor, snis: Tensor, golfo: bool = False
    ):
        self.active = u < 1 and (isinstance(epoch, Tensor) or epoch >= 2)
        self.golfo = golfo
        scale = (1 - _ramp(u, 0.95, 1)) * (1 + 0.25 * (snis > 2))
        if isinstance(epoch, Tensor):
            scale = scale * (epoch[:, None] >= 2)
        self.scale = scale if self.active else torch.zeros_like(scale)

    def confidence_damping(self, p_y: Tensor) -> Tensor:
        return (0.20 if self.golfo else 0.35) * (
            self.scale * F.relu(p_y - 0.92).square()
        ).mean()

    def neftune(self, embeddings: Tensor) -> Tensor:
        if not embeddings.is_floating_point():
            raise TypeError("NEFTune requires continuous input embeddings")
        if not self.active:
            return embeddings
        alpha = (3.0 if self.golfo else 5.0) * self.scale
        bound = alpha / math.sqrt(embeddings.size(-2) * embeddings.size(-1))
        return embeddings + torch.empty_like(embeddings).uniform_(-1, 1) * bound[
            ..., None
        ].to(embeddings.dtype)

    def expert_output_dropout(self, outputs: Tensor) -> Tensor:
        """Drop whole [B,T,K,D] experts, retaining at least one per token."""
        if not self.active:
            return outputs
        p = (0.15 if self.golfo else 0.25) * self.scale[..., None]
        draws = torch.rand(outputs.shape[:-1], device=outputs.device)
        keep = draws >= torch.minimum(p, draws.amax(-1, keepdim=True))
        k = outputs.size(-2)
        # If every draw fails, its maximum is uniformly distributed over K.
        return outputs * (keep / (1 - p + p.pow(k) / k))[..., None].to(outputs.dtype)

    def ultramem_slot_dropout(self, weights: Tensor) -> Tensor:
        if not self.active:
            return weights
        p = (0.18 if self.golfo else 0.30) * self.scale[..., None]
        kept = weights * (torch.rand(weights.shape, device=weights.device) >= p)
        total = kept.sum(-1, keepdim=True)
        normalize = (p > 0) & (total > 0)
        return torch.where(
            normalize, kept / torch.where(normalize, total, 1.0), weights
        )

    def chorus_lookup_dropout(self, embeddings: Tensor) -> Tensor:
        if not self.active:
            return embeddings
        p = (0.12 if self.golfo else 0.20) * self.scale
        keep = torch.rand_like(p) >= p
        return embeddings * (keep / (1 - p))[..., None].to(embeddings.dtype)

    def router_noise(self, scores: Tensor) -> Tensor:
        if not self.active:
            return scores
        sigma = (0.10 if self.golfo else 0.15) * self.scale[..., None]
        sigma = sigma * scores.detach().float().std(-1, correction=0, keepdim=True)
        return scores + torch.randn_like(scores) * sigma.to(scores.dtype)


@dataclass(frozen=True)
class NTPResult:
    total: Tensor
    logits: Tensor
    nll: Tensor
    z_loss: Tensor
    weights: Tensor


class _LogPartition(torch.autograd.Function):
    """Bound FP32 workspaces to 256 token positions even at full vocabulary."""

    @staticmethod
    def forward(ctx: Any, logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        flat = logits.flatten(0, 1)
        lse = torch.cat(
            [torch.logsumexp(t.float(), -1) for t in flat.split(256)]
        ).view_as(targets)
        ctx.save_for_backward(logits, targets, lse)
        return lse, logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1).float()

    @staticmethod
    def backward(ctx: Any, d_lse: Tensor, d_gold: Tensor) -> tuple[Tensor, None]:
        logits, targets, lse = ctx.saved_tensors
        grad = torch.empty_like(logits, memory_format=torch.contiguous_format)
        for x, z, d, out in zip(
            logits.flatten(0, 1).split(256),
            lse.reshape(-1, 1).split(256),
            d_lse.reshape(-1, 1).split(256),
            grad.flatten(0, 1).split(256),
            strict=True,
        ):
            out.copy_((x.float() - z).exp_().mul_(d))
        ids = targets.unsqueeze(-1)
        gold = grad.gather(-1, ids) + d_gold.to(grad.dtype).unsqueeze(-1)
        grad.scatter_(-1, ids, gold)
        return grad, None


class CanonicalNTPLoss(nn.Module):
    """Use a causal DFA's [B,T,V] legal set after x, with [V] at document reset."""

    def __init__(
        self, start_allowed: Tensor | None = None, *, conf_reweight: bool = False
    ):
        super().__init__()
        self.conf_reweight = conf_reweight
        self.register_buffer("start_allowed", start_allowed)

    def forward(
        self,
        logits: Tensor,
        x: Tensor,
        y: Tensor,
        u: float,
        snis: Tensor | None = None,
        reference: Tensor | None = None,
        allowed: Tensor | None = None,
        anti: AntiMemV2AndJha2026Controller | None = None,
        *,
        fm: PrefixReference | None = None,
        start: int = 0,
    ) -> NTPResult:
        if allowed is not None:
            initial = self.start_allowed if self.start_allowed is not None else True
            legal = torch.where((x == EOS).unsqueeze(-1), initial, allowed)
            legal[..., :2] = True  # Both special tokens bypass BPE and UTF-8.
            if not legal.gather(-1, y.unsqueeze(-1)).all():
                raise ValueError("Canonical mask rejected a training target")
            logits = logits.masked_fill(~legal, -torch.inf)

        lse, gold = _LogPartition.apply(logits, y)
        nll = lse - gold
        z_loss = lse.square().mean()
        weights = torch.ones_like(nll) if snis is None else snis
        if reference is not None and u < 0.95:
            excess = nll.detach() - reference.detach()
            std, mean = torch.std_mean(excess, correction=0)
            z = (excess - mean) / std.clamp_min(1e-8)
            weights = weights * (1 + 0.35 * (1 - _ramp(u, 0.85, 0.95)) * z.tanh())
        objective = nll
        if fm is not None:
            mix = fm.mix(start, x, y, logits)
            drop = torch.rand(nll.shape, device=nll.device) < 0.30
            objective = torch.where(drop, nll, 0.5 * (nll + mix))
        if self.conf_reweight:
            joint = mix if fm is not None else nll
            confidence = 0.35 + (1 - (-joint.detach()).exp()).clamp_min(0).pow(0.25)
            weights = weights * (confidence / confidence.mean(-1, keepdim=True))
        total = (objective * weights).mean() + (
            1e-4 - 8e-5 * _ramp(u, 0.95, 1)
        ) * z_loss
        if anti is not None and anti.active:
            total = total + anti.confidence_damping((-nll).exp())
        return NTPResult(total, logits, nll, z_loss, weights)


class HTSSSoftMTPLoss(nn.Module):
    """Two-token prediction using the tied embedding and a shared sampled tail."""

    def __init__(self, dim: int, unigram: Tensor, rank: int = 128):
        super().__init__()
        if (
            unigram.ndim != 1
            or unigram.numel() < 2
            or not torch.isfinite(unigram).all()
            or (unigram < 0).any()
        ):
            raise ValueError("Expected finite nonnegative unigram counts [V]")
        self.down = nn.Linear(2 * dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        order = unigram.argsort(descending=True, stable=True)
        self.register_buffer("order", order)
        self.register_buffer("position", order.argsort())
        # Keep support on unseen vocabulary items.
        q = unigram[order[256:]].float().clamp_min(1e-12).pow(0.75)
        self.register_buffer("tail_prob", q / q.sum())

    @staticmethod
    def _blend(logits: Tensor, y: Tensor, emb: Tensor, u: float) -> Tensor:
        gold = F.embedding(y, emb)
        gamma = 0.50 * _ramp(u, 0.05, 0.20)
        if not gamma:
            return gold
        # Straight-through on the gold embedding, with no path to primary logits.
        with torch.no_grad():
            k = min(32, logits.size(-1))
            top, ids = logits.topk(k, dim=-1)
            prob = top.float().softmax(-1).to(emb.dtype)
            soft = F.embedding_bag(
                ids.reshape(-1, k),
                emb,
                mode="sum",
                per_sample_weights=prob.reshape(-1, k),
            )
            delta = soft.view_as(gold) - gold
        return gold + gamma * delta

    def _scores(
        self, h: Tensor, emb: Tensor, future: Tensor, target: Tensor
    ) -> tuple[Tensor, Tensor]:
        """future is the canonical q[t+1] tensor. Gather only the sampled bans."""
        position = self.position[target]
        if emb.size(0) <= 512:
            return F.linear(h, emb).float().masked_fill(
                future.isneginf(), -torch.inf
            ), target

        draws = torch.multinomial(self.tail_prob, 256, replacement=True)
        candidates = torch.cat((self.order[:256], self.order[256 + draws]))
        scores = F.linear(h, emb[candidates]).float()
        banned = future.index_select(-1, candidates).isneginf()
        exact, sampled = scores.masked_fill(banned, -torch.inf).split(256, dim=-1)
        # On tail targets reserve the last slot for the exact positive. Estimate
        # the remaining tail with 255 draws and exclude all accidental hits.
        forced = position >= 256
        draws_used = 256 - forced.long()
        sampled = sampled - (draws_used[..., None] * self.tail_prob[draws]).log()
        sampled = sampled.masked_fill(target[..., None] == candidates[256:], -torch.inf)
        positive = (h.float() * F.embedding(target, emb).float()).sum(-1)
        last = torch.where(forced, positive, sampled[..., -1])
        return torch.cat(
            (exact, sampled[..., :-1], last[..., None]), dim=-1
        ), torch.where(forced, 511, position)

    def forward(
        self,
        h: Tensor,
        logits: Tensor,
        embedding_weight: Tensor,
        x: Tensor,
        y: Tensor,
        u: float,
    ) -> Tensor:
        weight = mtp_weight(u)
        if not weight or x.size(1) < 2:
            return h.new_zeros(())
        valid = (x[:, :-1] != EOS) & (y[:, :-1] != EOS)
        next_emb = self._blend(logits[:, :-1], y[:, :-1], embedding_weight, u)
        joined = torch.cat((h[:, :-1], next_emb), dim=-1)
        hidden = self.up(F.silu(self.down(joined)))
        scores, labels = self._scores(hidden, embedding_weight, logits[:, 1:], y[:, 1:])
        nll = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), reduction="none")
        return (
            weight
            * nll.masked_fill(~valid.flatten(), 0).sum()
            / valid.sum().clamp_min(1)
        )


def weak_sigreg(z: Tensor) -> Tensor:
    """Epps-Pulley distance over 32 directions, trapezoid on |t| in [0,3]."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        directions = F.normalize(torch.randn(z.size(-1), 32, device=z.device), dim=0)
        t = torch.linspace(0, 3, 5, device=z.device)
        normal = (-t.square() / 2).exp()
        a = (z.float() @ directions).unsqueeze(-1) * t
        dist = (a.cos().mean(0) - normal).square() + a.sin().mean(0).square()
        return math.sqrt(2 / math.pi) * torch.trapezoid(dist * normal, t, dim=-1).mean()


def _nce_sum(queries: Tensor, keys: Tensor, rows: Tensor, docs: Tensor) -> Tensor:
    scores = (queries @ keys.T).float() / 0.07
    ignore = docs[rows, None] == docs[None, :]
    ignore.scatter_(1, rows[:, None], False)
    return F.cross_entropy(
        scores.masked_fill(ignore, -torch.inf), rows, reduction="sum"
    )


class CPLInfoNCEWeakSIGRegLoss(nn.Module):
    """Project the middle-layer tap and predict its in-document future span."""

    def __init__(self, dim: int, rank: int = 128):
        super().__init__()
        self.projector = nn.Linear(dim, rank, bias=False)
        self.target = deepcopy(self.projector).requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, u: float) -> None:
        if cpl_weight(u):
            self.target.weight.lerp_(self.projector.weight, 0.004)

    def forward(
        self, h: Tensor, x: Tensor, step: int, u: float, doc_id: Tensor | None = None
    ) -> Tensor:
        self.anchors = 0
        weight = cpl_weight(u)
        phase = step % 4
        if not weight or x.size(1) <= phase + 3:
            return h.new_zeros(())
        if doc_id is None:
            rows = torch.arange(x.size(0), device=x.device)
            doc_id = (x == EOS).cumsum(-1) + rows[:, None] * (x.size(1) + 1)
        anchors = torch.arange(phase, x.size(1) - 3, 4, device=x.device)
        docs = doc_id[:, anchors]
        with torch.no_grad():
            offset = torch.arange(6, device=x.device)
            future = anchors[:, None] + 3 + offset
            loc = future.clamp_max(x.size(1) - 1)
            same = (
                (doc_id[:, loc] == docs[..., None])
                & (future < x.size(1))
                & (x[:, loc] != EOS)
            )
            valid = same.any(-1) & (x[:, anchors] != EOS)
            if not valid.any():
                return h.new_zeros(())
            mix = F.normalize(same * (0.8**offset), p=1, dim=-1)
            span = (mix.unsqueeze(-1) * h[:, loc]).sum(-2)
            keys = F.normalize(self.target(span[valid].to(h.dtype)).float())
        z = self.projector(h[:, anchors][valid]).float()
        queries = F.normalize(z)
        ids = docs[valid]
        self.anchors = len(ids)
        rows = torch.arange(len(ids), device=x.device)
        if len(ids) <= 1024:
            loss = _nce_sum(queries, keys, rows, ids)
        else:
            # Bound saved activations when 16k anchors share one negative pool.
            loss = sum(
                checkpoint(
                    _nce_sum,
                    queries[r],
                    keys,
                    r,
                    ids,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for r in rows.split(1024)
            )
        return weight * (loss / len(ids) + 0.1 * weak_sigreg(z))
