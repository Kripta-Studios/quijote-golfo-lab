"""Causal temperature and expert weights. Row t predicts input_ids[t + 1]."""

import math
from collections.abc import Callable, Sequence
from functools import cache

import torch
from torch import Tensor, nn

from .domain_tilts import DomainTilts

# A block owns one document stream. Only the scalar temperatures are serial.
# The large softmax and expert mixture still use PyTorch across all rows.
_CUDA = r"""
__device__ float sum_warp(float x) {
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void newton(
    const float* logits, const float* maxima, const float* observed,
    const bool* reset, float* temperatures, int T, int V,
    double prior, double damping, double forget, double penalty
) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ float partial[3][32];
    float beta = float(prior), h = 0;
    for (int t = 0; t < T; ++t) {
        const int row = blockIdx.x * T + t;
        if (reset[row]) { beta = float(prior); h = 0; }
        if (tid == 0) temperatures[row] = beta;
        if (t + 1 == T) break;
        float a = 0, b = 0, c = 0;
        for (int i = tid; i < V; i += blockDim.x) {
            const float z = fmaxf(logits[row * V + i] - maxima[row], -1e4f);
            const float p = expf(beta * z);
            a += p;
            b += p * z;
            c += p * z * z;
        }
        a = sum_warp(a);
        b = sum_warp(b);
        c = sum_warp(c);
        if (lane == 0) {
            partial[0][warp] = a;
            partial[1][warp] = b;
            partial[2][warp] = c;
        }
        __syncthreads();
        a = sum_warp(lane < blockDim.x / 32 ? partial[0][lane] : 0);
        b = sum_warp(lane < blockDim.x / 32 ? partial[1][lane] : 0);
        c = sum_warp(lane < blockDim.x / 32 ? partial[2][lane] : 0);
        __syncthreads();
        const float mean = b / a;
        const float target = fmaxf(observed[blockIdx.x * (T-1) + t] - maxima[row], -1e4f);
        const float grad = mean - target + float(penalty) * (beta - float(prior));
        h = float(forget) * h + fmaxf(0, c / a - mean * mean);
        beta = fminf(2, fmaxf(0.5f, beta - grad / (h + float(damping))));
    }
}

__global__ void soft_bayes(
    const float* observed, const float* prior, const bool* reset,
    float* weights, int T, int M, double rate, double share
) {
    const int m = threadIdx.x;
    const float pi = m < M ? prior[m] : 0;
    float w = pi;
    for (int t = 0; t < T; ++t) {
        const int row = blockIdx.x * T + t;
        if (reset[row]) w = pi;
        if (m < M) weights[row * M + m] = w;
        if (t + 1 == T) break;
        const int idx = (blockIdx.x * (T-1) + t) * M + m;
        const float joint = m < M ? observed[idx] * w : 0;
        const float posterior = joint / (sum_warp(joint) + 1e-12f);
        w += float(rate) * (posterior - w);
        w += float(share) * (pi - w);
        const float mass = sum_warp(w);
        w = mass > 0 ? w / mass : pi;
    }
}
"""


@cache
def _kernel(device: torch.device, name: str) -> Callable | None:
    if device.type != "cuda" or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    with torch.cuda.device(device):
        try:
            return torch.cuda._compile_kernel(_CUDA, name)
        except (
            OSError,
            RuntimeError,
            ImportError,
        ):  # CUDA runtime without NVRTC or toolkit headers.
            return None


class SoftBayesMetaMixer(nn.Module):
    def __init__(
        self,
        *,
        beta0: float = 1.0,
        h0: float = 64.0,
        gamma_beta: float = 0.995,
        lambda_beta: float = 1.0,
        eta_sb: float = 0.05,
        alpha_fs: float = 0.005,
        prior: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.domain: DomainTilts | None = None
        if not (0.5 <= beta0 <= 2 and 0 < h0 < math.inf and 0 < lambda_beta < math.inf):
            raise ValueError("Invalid inverse temperature, damping or regularization")
        if not all(0 <= x <= 1 for x in (gamma_beta, eta_sb, alpha_fs)):
            raise ValueError("Forgetting, learning rate and share must be in [0, 1]")
        self.beta0 = float(beta0)
        self.h0 = float(h0)
        self.gamma_beta = float(gamma_beta)
        self.lambda_beta = float(lambda_beta)
        self.eta_sb = float(eta_sb)
        self.alpha_fs = float(alpha_fs)
        weights = None
        if prior is not None:
            total = sum(prior)
            if not 0 < total < math.inf or any(p < 0 for p in prior):
                raise ValueError("Expert weights must be nonnegative with positive sum")
            weights = torch.tensor([p / total for p in prior], dtype=torch.float32)
        self.register_buffer("prior", weights)

    @torch.no_grad()
    def temperature(self, ids: Tensor, logits: Tensor) -> Tensor:
        """Return FP32 neural probabilities after the online Newton update."""
        batch, steps, vocab = logits.shape
        if ids.shape != (batch, steps) or ids.device != logits.device:
            raise ValueError("Expected aligned token IDs and logits on one device")
        reset = ids.eq(1).contiguous()
        target = logits[:, :-1].gather(-1, ids[:, 1:, None]).float()
        kernel = _kernel(logits.device, "newton")
        if kernel is not None:
            z = logits.float().contiguous()
            betas = z.new_empty((batch, steps, 1))
            kernel(
                grid=(batch, 1, 1),
                block=(512, 1, 1),
                args=[
                    z,
                    z.amax(-1),
                    target,
                    reset,
                    betas,
                    steps,
                    vocab,
                    self.beta0,
                    self.h0,
                    self.gamma_beta,
                    self.lambda_beta,
                ],
            )
            probs = z * betas
            return torch.softmax(probs, dim=-1, out=probs)

        probs = torch.empty_like(logits, dtype=torch.float32)
        beta = probs.new_full((batch, 1), self.beta0)
        h = torch.zeros_like(beta)
        for t in range(steps):
            z = logits[:, t].float()
            peak = z.amax(-1, keepdim=True)
            z = (z - peak).clamp_min_(-1e4)
            p = (z * beta).softmax(-1)
            probs[:, t] = p
            if t + 1 == steps:
                break
            mean = (z * p).sum(-1, keepdim=True)
            variance = ((z - mean).square_() * p).sum(-1, keepdim=True)
            y = (target[:, t] - peak).clamp_min_(-1e4)
            grad = mean - y + self.lambda_beta * (beta - self.beta0)
            h = self.gamma_beta * h + variance
            beta = (beta - grad / (h + self.h0)).clamp_(0.5, 2)
            restart = reset[:, t + 1 : t + 2]
            beta.masked_fill_(restart, self.beta0)
            h.masked_fill_(restart, 0)
        return probs

    @torch.no_grad()
    def weights(self, ids: Tensor, observed: Tensor) -> Tensor:
        """Predictive weights [B,T,M] given P_m(ids[t+1]) for t < T-1."""
        batch, steps = ids.shape
        count = observed.size(-1)
        observed = observed[:, : steps - 1].float().contiguous()
        if observed.shape != (batch, steps - 1, count) or ids.device != observed.device:
            raise ValueError("Expected observations [B,T-1,M] on the IDs' device")
        if self.prior is None:
            prior = observed.new_full((count,), 1 / count)
        elif self.prior.shape == (count,):
            prior = self.prior.to(device=observed.device, dtype=torch.float32)
        else:
            raise ValueError("Expected one prior weight per expert, neural first")
        shape = (batch, steps, count)
        if count == 1 or self.eta_sb == 0:
            return prior.expand(shape)
        history = prior.new_empty(shape)
        reset = ids.eq(1).contiguous()
        kernel = _kernel(ids.device, "soft_bayes")
        if kernel is not None and count <= 32:
            kernel(
                grid=(batch, 1, 1),
                block=(32, 1, 1),
                args=[
                    observed,
                    prior,
                    reset,
                    history,
                    steps,
                    count,
                    self.eta_sb,
                    self.alpha_fs,
                ],
            )
            return history
        history[:, 0] = prior
        for t in range(steps - 1):
            w = history[:, t]
            joint = w * observed[:, t]
            posterior = joint / (joint.sum(-1, keepdim=True) + 1e-12)
            updated = w.lerp(posterior, self.eta_sb).lerp_(prior, self.alpha_fs)
            mass = updated.sum(-1, keepdim=True)
            restart = reset[:, t + 1 : t + 2] | (mass == 0)
            history[:, t + 1] = torch.where(
                restart, prior, updated / mass.clamp_min_(1e-30)
            )
        return history

    @torch.no_grad()
    def mix(
        self,
        ids: Tensor,
        neural_probs: Tensor,
        experts: Sequence[Tensor] = (),
        *,
        abstain: tuple[int, Tensor] | None = None,
    ) -> Tensor:
        """Mix FP32 probabilities without materializing a [B,T,V,M] tensor."""
        components = (neural_probs, *experts)
        targets = ids[:, 1:, None]
        observed = torch.cat(
            [p[:, :-1].gather(-1, targets) for p in components], dim=-1
        )
        weights = self.weights(ids, observed)
        if abstain is not None:
            # On a copy miss preserve the relative weights of all other readers.
            index, miss = abstain
            active = weights.clone()
            active[..., index] = 0
            mass = active.sum(-1, keepdim=True)
            active[..., 0].masked_fill_(mass.squeeze(-1) == 0, 1)
            weights = torch.where(
                miss[..., None], active / active.sum(-1, keepdim=True), weights
            )
        result = weights[..., :1] * neural_probs
        for i, expert in enumerate(experts, start=1):
            result.addcmul_(expert, weights[..., i : i + 1])
        return result

    @torch.no_grad()
    def forward(
        self, ids: Tensor, neural_probs: Tensor, experts: Sequence[Tensor] = ()
    ) -> Tensor:
        if self.domain is not None:
            neural_probs = self.domain(ids, neural_probs)
        return finite_log_probs(self.mix(ids, neural_probs, experts))


def finite_log_probs(result: Tensor) -> Tensor:
    result.clamp_min_(torch.finfo(torch.float32).tiny).log_()
    for block in result.split(64, dim=1):
        block.sub_(block.logsumexp(-1, keepdim=True))
    return result
