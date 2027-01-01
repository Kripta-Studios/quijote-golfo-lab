"""Document-local recency counts with one writer per observed type."""

from collections.abc import Callable
from functools import cache

import torch
from torch import Tensor, nn

from .causal_dawg import document_mask

_SOURCE = r"""
// Each position links to the next occurrence inside the document.
__global__ void links(const long long* ids, int* next, int* start, int T) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int row = blockIdx.y * T;
    int left = t;
    while (left && ids[row + left] != 1) --left;
    start[row+t] = left;
    int i = t+1;
    while (i<T && ids[row+i] != 1 && ids[row+i] != ids[row+t]) ++i;
    next[row+t] = i;
}

__global__ void unigram(const long long* ids, const int* next, const int* start,
                         const float* decay, const float* base, float* out,
                         int T, int V, double alpha, double discount) {
    int t = blockIdx.x, row = blockIdx.y * T, i = threadIdx.x;
    int begin = start[row+t]+1, token = 0;
    __shared__ int first[1024];
    __shared__ float total[1024], retained[1024];
    first[i] = 1;
    __syncthreads();
    if (i>=begin && i<=t && next[row+i]<=t) first[next[row+i]] = 0;
    __syncthreads();
    bool owner = i>=begin && i<=t && first[i];
    float c = 0;
    if (owner) {
        token = ids[row+i];
        for (int j=i; j<=t; j=next[row+j]) c += decay[t-j];
    }
    float mass = fmaxf(c-float(discount),0.f);
    total[i] = c;
    retained[i] = mass;
    __syncthreads();
    for (int k=512; k>0; k>>=1) {
        if (i<k) {
            total[i] += total[i+k];
            retained[i] += retained[i+k];
        }
        __syncthreads();
    }
    float denom = float(alpha)+total[0], scale = (denom-retained[0])/denom;
    int offset = (row+t)*V;
    for (int v=i; v<V; v+=1024) out[offset+v] = base[offset+v]*scale;
    __syncthreads();
    if (owner) out[offset+token] += mass/denom;
}
"""


@cache
def _kernels(device: torch.device) -> tuple[Callable, Callable] | None:
    if device.type == "cuda" and hasattr(torch.cuda, "_compile_kernel"):
        try:
            with torch.cuda.device(device):
                compile_kernel = torch.cuda._compile_kernel
                return compile_kernel(_SOURCE, "links"), compile_kernel(
                    _SOURCE, "unigram"
                )
        except (OSError, RuntimeError, ImportError):
            return None
    return None


class CausalUnigram(nn.Module):
    def __init__(self, alpha_0: float = 64.0, rho_uni: float = 1.0, d_uni: float = 0.0):
        super().__init__()
        if not (0 < alpha_0 < float("inf") and 0 < rho_uni <= 1 and 0 <= d_uni <= 1):
            raise ValueError("Invalid unigram prior, recency or discount")
        self.alpha_0 = float(alpha_0)
        self.rho_uni = float(rho_uni)
        self.d_uni = float(d_uni)

    @torch.no_grad()
    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(
        self, ids: Tensor, base_probs: Tensor, *, inplace: bool = False
    ) -> Tensor:
        b, t, v = base_probs.shape
        ids = ids.long().contiguous()
        p = base_probs.float()
        pos = torch.arange(t, device=p.device)
        decay = self.rho_uni ** pos.float()
        kernels = _kernels(p.device)
        if kernels and t <= 1024 and p.is_contiguous():
            links, predict = kernels
            next_id = torch.empty_like(ids, dtype=torch.int32)
            start = torch.empty_like(next_id)
            result = p if inplace else torch.empty_like(p)
            links(
                grid=((t + 255) // 256, b, 1),
                block=(256, 1, 1),
                args=[ids, next_id, start, t],
            )
            predict(
                grid=(t, b, 1),
                block=(1024, 1, 1),
                args=[
                    ids,
                    next_id,
                    start,
                    decay,
                    p,
                    result,
                    t,
                    v,
                    self.alpha_0,
                    self.d_uni,
                ],
            )
            return result
        keys = ids.roll(-1, 1)
        weights = decay[(pos[:, None] - pos - 1).clamp_min(0)] * document_mask(ids)
        matches = keys[:, :, None] == keys[:, None, :]
        counts = weights @ matches.float()
        first = ids.new_full((b, v), t)
        first.scatter_reduce_(1, keys, pos.expand_as(keys), "amin")
        owner = first.gather(1, keys) == pos
        denom = self.alpha_0 + weights.sum(-1, keepdim=True)
        # Fractional counts below d can only surrender their remaining mass.
        mass = (counts - self.d_uni).clamp_min_(0) * owner[:, None, :]
        scale = (denom - mass.sum(-1, keepdim=True)) / denom
        out = p if inplace else torch.empty_like(p)
        torch.mul(p, scale, out=out)
        return out.scatter_add_(2, keys[:, None, :].expand_as(mass), mass / denom)
