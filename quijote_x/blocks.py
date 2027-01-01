"""Two-stream residual blocks and document-local causal attention."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DEFAULT_RMS_NORM_EPS, QuijoteXConfig


class RMSNorm(nn.RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


Gates = tuple[Tensor, Tensor, Tensor]


class MHCLite(nn.Module):
    """One projection for the two reads, two writes and one identity probability."""

    def __init__(self, d: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(5, 2 * d))
        self.alpha = nn.Parameter(torch.full((3,), 0.01))
        # The bias is inside the alpha scaling. The initial effective logit is +4.
        self.bias = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 0.0, 400.0]))
        self.growth = nn.Parameter(torch.ones(()))

    def forward(self, h: Tensor) -> Gates:
        z = F.rms_norm(h.flatten(-2), (self.weight.size(1),), eps=self.eps)
        logits = F.linear(z, self.weight).float() + self.bias
        pre, post, res = logits.split((2, 2, 1), -1)
        return (
            (self.alpha[0] * pre).sigmoid(),
            2 * (self.alpha[1] * post).sigmoid(),
            (self.alpha[2] * res).sigmoid(),
        )

    def write(self, h: Tensor, y: Tensor, gates: Gates) -> Tensor:
        _, post, p = gates
        # A newly inserted port starts at exact identity even for unequal streams.
        # Use the right derivative at zero so the first backward can open it.
        magnitude = torch.where(self.growth < 0, -self.growth, self.growth)
        gain = torch.where(magnitude >= 1, 1.0, magnitude)
        swap = ((1 - p) * gain).to(h.dtype)
        a, b = h.unbind(-2)
        mixed = torch.stack(((1 - swap) * a + swap * b, (1 - swap) * b + swap * a), -2)
        return mixed + (post * gain).to(h.dtype).unsqueeze(-1) * y.unsqueeze(-2)


class CleanCLBSublayer(nn.Module):
    def __init__(
        self,
        d: int,
        stream: int,
        *,
        eps: float = DEFAULT_RMS_NORM_EPS,
        mode: str = "legacy",
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d, eps=eps)
        self.mhc = MHCLite(d, eps) if mode == "mhc_lite" else None
        if self.mhc is not None:
            return
        self.read_logits = nn.Parameter(torch.zeros(2))
        self.a = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.tensor([1.0 - stream, float(stream)]))

    def prepare(self, h: Tensor) -> tuple[Tensor, Gates | None]:
        gates = self.mhc(h) if self.mhc is not None else None
        return self.read(h, gates), gates

    def read(self, h: Tensor, gates: Gates | None = None) -> Tensor:
        if self.mhc is not None:
            pre, _, _ = self.mhc(h) if gates is None else gates
            return self.norm((pre.to(h.dtype).unsqueeze(-1) * h).sum(-2))
        w0, w1 = self.read_logits.softmax(0).unbind()
        h0, h1 = h.unbind(-2)
        return self.norm(w0 * h0 + w1 * h1)

    def write(self, h: Tensor, y: Tensor, gates: Gates | None = None) -> Tensor:
        if self.mhc is not None:
            return self.mhc.write(h, y, self.mhc(h) if gates is None else gates)
        h0, h1 = h.unbind(-2)
        a = self.a.float() if h.dtype in (torch.float16, torch.bfloat16) else self.a
        square = a.square()
        c = (1 - square) / (1 + square)
        s = 2 * a / (1 + square)
        return torch.stack(
            (c * h0 - s * h1 + self.beta[0] * y, s * h0 + c * h1 + self.beta[1] * y),
            dim=-2,
        )


class CausalDepthwiseConv(nn.Module):
    def __init__(self, d: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d, 1, kernel_size))
        nn.init.uniform_(self.weight, -(kernel_size**-0.5), kernel_size**-0.5)

    def forward(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        weights = self.weight[:, 0]
        result = weights[:, -1] * x
        for lag in range(1, min(x.size(1), weights.size(1))):
            same = doc_ids[:, lag:] == doc_ids[:, :-lag]
            source = x[:, :-lag] * same.unsqueeze(-1)
            result = torch.addcmul(
                result, F.pad(source, (0, 0, lag, 0)), weights[:, -lag - 1]
            )
        return result


class HybridAttention(nn.Module):
    global_chunk = 64
    local_chunk = 16

    def __init__(self, config: QuijoteXConfig, layer_idx: int) -> None:
        super().__init__()
        d = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = d // self.n_heads
        self.rot_dim = (
            int(self.head_dim * getattr(config, "partial_rotary_factor", 1.0)) // 2 * 2
        )
        self.attn_sink = (
            nn.Parameter(torch.zeros(self.n_heads))
            if getattr(config, "use_attn_sink", False)
            else None
        )
        self.theta = config.rope_theta
        if (
            layer_idx not in config.global_layers
            and getattr(config, "rope_theta_swa", None) is not None
        ):
            self.theta = config.rope_theta_swa
        self.window = (
            None if layer_idx in config.global_layers else config.sliding_window
        )
        self.canon = CausalDepthwiseConv(d, 8)
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.W_v = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.lambda_v = nn.Parameter(torch.tensor(0.5)) if layer_idx else None

    def _rope(self, q: Tensor, k: Tensor, doc_ids: Tensor) -> tuple[Tensor, Tensor]:
        if not self.rot_dim:
            return q, k
        t = torch.arange(q.size(2), device=q.device)
        start = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=True)
        pos = t - (start * t).cummax(dim=1).values
        omega = self.theta ** (
            -torch.arange(0, self.rot_dim, 2, device=q.device, dtype=torch.float32)
            / self.rot_dim
        )
        angles = pos[:, None, :, None].float() * omega
        cos, sin = angles.cos(), angles.sin()

        def rotate(x: Tensor) -> Tensor:
            left, right = x[..., : self.rot_dim].float().chunk(2, dim=-1)
            return torch.cat(
                (
                    left * cos - right * sin,
                    right * cos + left * sin,
                    x[..., self.rot_dim :],
                ),
                -1,
            ).to(x.dtype)

        return rotate(q), rotate(k)

    def _attention(self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor) -> Tensor:
        """Queries are interleaved by GQA group within each time step."""
        if self.attn_sink is None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        group = self.n_heads // self.n_kv
        scores = (q @ k.mT).float().mul_(self.head_dim**-0.5)
        scores.masked_fill_(~attn_mask, -torch.inf)
        sink = self.attn_sink.float().view(1, self.n_kv, 1, group, 1)
        scores = scores.unflatten(2, (-1, group))
        probs = torch.cat((scores, sink.expand_as(scores[..., :1])), -1).softmax(-1)
        # Discard the zero-value column before the second GEMM.
        return probs[..., :-1].flatten(2, 3).to(v.dtype) @ v

    def attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        doc_ids: Tensor,
        attention_mask: Tensor | None,
    ) -> Tensor:
        """Group queries in the time dimension to reuse each KV head without copying it."""
        b, kv, t, d = k.shape
        group = q.size(1) // kv
        query = q.reshape(b, kv, group, t, d).transpose(2, 3)
        if self.window is None or t <= self.window:
            steps = torch.arange(t, device=q.device)
            chunks = []
            for start in range(0, t, self.global_chunk):
                stop = min(t, start + self.global_chunk)
                mask = doc_ids[:, start:stop, None] == doc_ids[:, None, :stop]
                mask &= steps[start:stop, None] >= steps[:stop]
                if attention_mask is not None:
                    mask &= attention_mask[:, None, :stop].bool()
                chunks.append(
                    self._attention(
                        query[:, :, start:stop].flatten(2, 3),
                        k[:, :, :stop],
                        v[:, :, :stop],
                        attn_mask=mask[:, None].repeat_interleave(group, dim=2),
                    )
                )
            out = torch.cat(chunks, dim=2).reshape(b, kv, t, group, d)
        else:
            out = self._local(query, k, v, doc_ids, attention_mask)
        return out.transpose(2, 3).reshape_as(q)

    def _local(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        doc_ids: Tensor,
        attention_mask: Tensor | None,
    ) -> Tensor:
        b, kv, t, group, d = q.shape
        size = self.local_chunk
        pad = -t % size
        count = (t + pad) // size
        span = self.window + size
        query = F.pad(q, (0, 0, 0, 0, 0, pad)).reshape(b, kv, count, size * group, d)
        query = query.transpose(1, 2).flatten(0, 1)

        def windows(x: Tensor) -> Tensor:
            padded = F.pad(x, (0, 0, self.window, pad))
            blocks = padded.unfold(2, span, size).permute(0, 2, 1, 4, 3)
            return blocks.flatten(0, 1)

        docs = F.pad(doc_ids, (self.window, pad), value=-1)
        query_docs = docs[:, self.window :].reshape(b, count, size, 1)
        key_docs = docs.unfold(1, span, size).unsqueeze(2)
        offsets = torch.arange(span, device=q.device)
        delta = offsets[self.window :, None] - offsets
        mask = (query_docs == key_docs) & (delta >= 0) & (delta < self.window)
        if attention_mask is not None:
            valid = F.pad(attention_mask.bool(), (self.window, pad))
            mask &= valid.unfold(1, span, size).unsqueeze(2)
        mask = mask.flatten(0, 1)[:, None].repeat_interleave(group, dim=2)
        out = self._attention(query, windows(k), windows(v), attn_mask=mask)
        return (
            out.reshape(b, count, kv, size * group, d)
            .transpose(1, 2)
            .reshape(b, kv, t + pad, group, d)[:, :, :t]
        )

    def forward(
        self,
        x: Tensor,
        doc_ids: Tensor,
        v0: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, t, _ = x.shape
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).bool()
        x = x + self.canon(x, doc_ids)
        q = self.W_q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = self._rope(self.q_norm(q), self.k_norm(k), doc_ids)
        if v0 is None:
            v0 = v
        else:
            v = (1 - self.lambda_v) * v + self.lambda_v * v0
        a = self.attend(q, k, v, doc_ids, attention_mask)
        direction = F.normalize(v.float(), dim=-1).unsqueeze(2)
        grouped = a.float().view(b, self.n_kv, -1, t, self.head_dim)
        projected = (
            grouped - (grouped * direction).sum(-1, keepdim=True) * direction
        ).reshape_as(a)
        return self.W_o(projected.to(a.dtype).transpose(1, 2).reshape(b, t, -1)), v0


class SplineKAN7SwiGLU(nn.Module):
    def __init__(self, d: int, width: int) -> None:
        super().__init__()
        self.W_gate = nn.Linear(d, width, bias=False)
        self.W_up = nn.Linear(d, width, bias=False)
        self.W_down = nn.Linear(width, d, bias=False)
        self.knots = nn.Parameter(torch.zeros(7, width))
        self.slopes = nn.Parameter(torch.zeros(7, width))

    def spline(self, x: Tensor) -> Tensor:
        u = x.flatten(0, -2)
        bounded = u.clamp(-3, 3)
        i = bounded.floor().long().clamp_max_(2) + 3
        t = bounded - (i - 3).to(u.dtype)
        y0, y1 = self.knots.gather(0, i), self.knots[1:].gather(0, i)
        m0, m1 = self.slopes.gather(0, i), self.slopes[1:].gather(0, i)
        delta = y1 - y0
        inner = y0 + t * (
            m0 + t * (3 * delta - 2 * m0 - m1 + t * (m0 + m1 - 2 * delta))
        )
        return (inner + (u - bounded) * torch.where(u < 0, m0, m1)).view_as(x)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.W_gate(x)
        return self.W_down((F.silu(gate) + self.spline(gate)) * self.W_up(x))


class ReadoutSkip(nn.Module):
    def __init__(self, d: int, *, eps: float = DEFAULT_RMS_NORM_EPS) -> None:
        super().__init__()
        self.norm_3q = RMSNorm(d, eps=eps)
        self.norm_half = RMSNorm(d, eps=eps)
        self.norm = RMSNorm(d, eps=eps)
        self.eta = nn.Parameter(torch.zeros(2))
        self.lambda_back = nn.Parameter(torch.zeros(()))

    def forward(
        self, last: Tensor, three_quarter: Tensor, half: Tensor, back: Tensor
    ) -> Tensor:
        h = (
            last
            + self.eta[0] * self.norm_3q(three_quarter)
            + self.eta[1] * self.norm_half(half)
        )
        return self.norm(h - self.lambda_back * back)
