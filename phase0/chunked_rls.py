"""Causal fast readout. The only persistent values are scalar decay schedules."""

from collections.abc import Callable
from functools import cache

import torch
from torch import Tensor, nn

_CUDA = r"""
template<bool MAX>
__device__ float reduce_warp(float x) {
    for (int d = 16; d > 0; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = MAX ? fmaxf(x, y) : (x + y);
    }
    return x;
}

template<bool MAX>
__device__ float reduce_block(float x) {
    __shared__ float partial[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    x = reduce_warp<MAX>(x);
    if (!lane) partial[warp] = x;
    __syncthreads();
    x = reduce_warp<MAX>(partial[lane]);
    __syncthreads();
    return x;
}

// Each block owns one batch element, including the feedback loop.
__global__ void __launch_bounds__(1024) feedback(
    float* z, const long long* ids, const float* inter, const float* coeff,
    const float* warm, float* grad, int start, int n, int T, int V
) {
    const int row = blockIdx.x * T + start;
    const int base = blockIdx.x * n * V;
    for (int j = 0; j < n; ++j) {
        const int t = row + j;
        const int offset = base + j * V;
        float maximum = -3.402823466e38f, val[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int v = threadIdx.x + 1024 * k;
            if (v < V) val[k] = inter[offset + v];
        }
        for (int i = 0; i < j; ++i) {
            const float a = coeff[(blockIdx.x * n + j) * n + i];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int v = threadIdx.x + 1024 * k;
                if (v < V) val[k] += a * grad[base + i * V + v];
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int v = threadIdx.x + 1024 * k;
            if (v >= V) continue;
            val[k] = z[t * V + v] + warm[t] * (6.f * tanhf(val[k] / 6.f));
            z[t * V + v] = val[k];
            maximum = fmaxf(maximum, val[k]);
        }
        if (start + j + 1 == T) break;
        maximum = reduce_block<true>(maximum);
        float sum = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (threadIdx.x + 1024 * k >= V) continue;
            val[k] = expf(val[k] - maximum);
            sum += val[k];
        }
        sum = reduce_block<false>(sum);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int v = threadIdx.x + 1024 * k;
            if (v < V) grad[offset + v] = float(v == ids[t + 1]) - val[k] / sum;
        }
        __syncthreads();
    }
}
"""


@cache
def _feedback_kernel(device: torch.device) -> Callable | None:
    if device.type != "cuda" or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    with torch.cuda.device(device):
        try:
            return torch.cuda._compile_kernel(_CUDA, "feedback")
        except OSError:
            return None


def _feedback(
    z: Tensor,
    ids: Tensor,
    inter: Tensor,
    coeff: Tensor,
    warm: Tensor,
    start: int,
) -> Tensor:
    b, length, vocab = z.shape
    n = inter.size(1)
    grad = torch.empty_like(inter)
    kernel = _feedback_kernel(z.device)
    if kernel is not None and z.is_contiguous() and vocab <= 16384:
        kernel(
            grid=(b, 1, 1),
            block=(1024, 1, 1),
            args=[z, ids, inter, coeff, warm, grad, start, n, length, vocab],
        )
        return grad
    ones = z.new_ones(b, 1)
    for i in range(n):
        t = start + i
        delta = inter[:, i]
        if i:
            delta.unsqueeze(1).baddbmm_(coeff[:, i : i + 1, :i], grad[:, :i])
        delta.div_(6).tanh_().mul_(6)
        z[:, t].addcmul_(warm[:, t], delta)
        if t + 1 == length:
            break
        g = grad[:, i]
        torch.softmax(z[:, t], -1, out=g)
        g.neg_().scatter_add_(1, ids[:, t + 1 : t + 2], ones)
    return grad


def _gains(
    h: Tensor,
    prior: Tensor,
    precision: Tensor,
    carry: Tensor,
    same_doc: Tensor,
    rho: float,
) -> tuple[Tensor, Tensor]:
    """Block RLS via a lower triangular solve, with one diagonal block per document.

    Scaling the precision by rho**age turns each step into a rank-one
    downdate. The Cholesky innovations are q / sqrt(denominator), so
    dividing by the diagonal again gives the online Kalman gains.
    """
    u = torch.where(carry, h @ precision, h @ prior)
    gram = (u @ h.mT).masked_fill_(~same_doc, 0)
    age = same_doc.tril().sum(-1, dtype=torch.float32)
    decay = rho**age
    gram.diagonal(dim1=-2, dim2=-1).add_(decay)
    factor = torch.linalg.cholesky(gram)
    y = torch.linalg.solve_triangular(factor, u, upper=False)
    # One refinement pass limits FP32 error when momentum accumulates.
    y += torch.linalg.solve_triangular(factor, u - factor @ y, upper=False)
    gains = y / factor.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    tail = y * same_doc[:, -1, :, None]
    end = torch.where(carry[:, -1:], precision, prior)
    end.baddbmm_(tail.mT, tail, alpha=-1)
    end.add_(end.mT.contiguous()).mul_(0.5).div_(decay[:, -1:, None])
    return gains, end


class ChunkedRLS(nn.Module):
    """Add the gated fast-weight and bias deltas to pre-masked logits.

    rank=None uses the full inverse covariance. rank=8 restricts updates
    to eight whitened coordinates. rank=0 adapts only the bias.
    """

    def __init__(
        self,
        *,
        eta_w: float = 0.2,
        eta_b: float = 0.02,
        gamma_w: float = 0.99,
        beta_m: float = 0.8,
        lambda_rls: float = 128.0,
        rho_rls: float = 1.0,
        warmup: int = 48,
        rank: int | None = None,
        chunk_size: int = 32,
    ):
        super().__init__()
        if not (0 < rho_rls <= 1 and lambda_rls > 0 and warmup > 0):
            raise ValueError("Require 0 < rho_rls <= 1, positive ridge and warmup")
        if not (0 < gamma_w <= 1 and 0 <= beta_m <= 1):
            raise ValueError("Invalid weight or momentum decay")
        if not 1 <= chunk_size <= 32 or (rank is not None and rank < 0):
            raise ValueError("Require chunk_size in [1,32] and non-negative rank")
        self.eta_w = eta_w
        self.eta_b = eta_b
        self.beta_m = beta_m
        self.lambda_rls = lambda_rls
        self.rho_rls = rho_rls
        self.warmup = warmup
        self.rank = rank
        self.chunk_size = chunk_size
        omega = [0.0]
        for i in range(chunk_size):
            omega.append(gamma_w * omega[-1] + beta_m**i)
        steps = torch.arange(chunk_size + 1, dtype=torch.float32)
        powers = torch.stack((gamma_w**steps, beta_m**steps, steps.new_tensor(omega)))
        self.register_buffer("_powers", powers, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        ids: Tensor,
        hidden: Tensor,
        logits: Tensor,
        W_wh: Tensor,
        *,
        inplace: bool = False,
    ) -> Tensor:
        """Return FP32 [batch, time, vocabulary]. Only inplace=True reuses logits."""
        if (
            ids.ndim != 2
            or hidden.ndim != 3
            or logits.ndim != 3
            or ids.shape != hidden.shape[:2]
            or ids.shape != logits.shape[:2]
            or not ids.device == hidden.device == logits.device == W_wh.device
        ):
            raise ValueError("Expected aligned [B,T] inputs on the same device")
        if inplace and logits.dtype != torch.float32:
            raise ValueError("inplace=True requires FP32 logits")
        out = logits if inplace else logits.to(torch.float32, copy=True)
        d = hidden.size(-1) if self.rank is None else self.rank
        if d > hidden.size(-1):
            raise ValueError("rank exceeds the hidden dimension")
        # Reserve 200 MiB for the two V x d readouts. Neither depends on
        # the number of unique tokens observed by the dummy batch.
        batch = min(4, (200 << 20) // max(1, 8 * out.size(-1) * d))
        if not batch:
            raise ValueError("Readout exceeds memory budget. Use rank=8 or rank=0.")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            whitening = W_wh.float()
            if self.rank is None:
                prior = whitening.T @ whitening / self.lambda_rls
            else:
                prior = (
                    torch.eye(d, device=hidden.device, dtype=torch.float32)
                    / self.lambda_rls
                )
            for start in range(0, len(ids), batch):
                rows = slice(start, start + batch)
                h = hidden[rows].float()
                if self.rank is not None:
                    h = h @ whitening[:d].T
                self._adapt(ids[rows].long().contiguous(), h, out[rows], prior)
        return out

    def _adapt(self, ids: Tensor, h: Tensor, z: Tensor, prior: Tensor) -> None:
        b, length, d = h.shape
        vocab = z.size(-1)
        weight = h.new_zeros(b, vocab, d)
        momentum = torch.zeros_like(weight)
        bias = h.new_zeros(b, 1, vocab)
        precision = prior
        pos = torch.arange(length, device=h.device)
        reset = ids == 1
        doc = reset.cumsum(-1)
        age = pos - (reset * pos).cummax(-1).values
        warm = (age.float() / self.warmup).clamp_max_(1).unsqueeze(-1)
        gamma, beta, omega = self._powers.to(h).unbind()

        for start in range(0, length, self.chunk_size):
            block = h[:, start : start + self.chunk_size]
            n = block.size(1)
            end = start + n
            segment = doc[:, start:end]
            same = segment[:, :, None] == segment[:, None, :]
            carry = (reset[:, start:end].cumsum(1) == 0).unsqueeze(-1)
            j = pos[:n]
            lag = j[:, None] - j[None, :]
            coeff = self.eta_b * gamma[(lag - 1).clamp_min(0)]
            inter = bias * gamma[:n, None]
            if d:
                gain, precision = _gains(
                    block, prior, precision, carry, same, self.rho_rls
                )
                coeff = coeff + (block @ gain.mT) * (
                    self.eta_w * omega[lag.clamp_min(0)]
                )
                inter.addcmul_(block @ weight.mT, gamma[:n, None])
                inter.addcmul_(block @ momentum.mT, self.beta_m * omega[:n, None])
            inter.mul_(carry)
            coeff = coeff * same
            # Only the residual feedback is sequential. Read each target
            # after producing its prediction, including at a block boundary.
            grad = _feedback(z, ids, inter, coeff, warm, start)
            if end == length:
                return

            tail = same[:, -1, :, None]
            decay = carry[:, -1:] * gamma[n]
            bias.mul_(decay).baddbmm_(
                (tail * gamma[n - j - 1, None]).mT, grad, alpha=self.eta_b
            )
            if d:
                gain.mul_(tail)
                weight.mul_(decay).addcmul_(
                    momentum, carry[:, -1:] * (self.beta_m * omega[n])
                )
                weight.baddbmm_(grad.mT, gain * omega[n - j, None], alpha=self.eta_w)
                momentum.mul_(carry[:, -1:] * beta[n]).baddbmm_(
                    grad.mT, gain * beta[n - j - 1, None], alpha=self.eta_w
                )
