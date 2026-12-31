"""Inference-only FP32 mask and log-softmax. NVRTC needs no sidecar binary."""

from collections.abc import Callable
from functools import cache

import torch
from torch import Tensor

_SOURCE = r"""
template<bool MAX>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int lane = threadIdx.x & 31;
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = MAX ? fmaxf(x, y) : (x + y);
    }
    if (lane == 0) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = partial[lane % (THREADS / 32)];
    __syncthreads();
    for (int d = THREADS / 64; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = MAX ? fmaxf(x, y) : (x + y);
    }
    return x;
}

extern "C" __global__ void dfa(
    const float4 *input, const long long *ids, int width, const short *rows,
    const unsigned char *transition, const unsigned *rolling,
    const unsigned *pairs, const unsigned *utf8, float4 *output
) {
    constexpr int n = 4096 / THREADS;
    const int row = blockIdx.x;
    const size_t first = size_t(row) * 4096 + threadIdx.x;
    const int t = row % width;
    int state = 0;
    #pragma unroll
    for (int k = 3; k >= 0; --k) {
        long long id = k > t ? 0 : ids[row-k];
        if ((unsigned long long)id >= 16384) asm("trap;");
        state = transition[state * 16384 + id];
        if (state > 9) asm("trap;");
    }
    int after_apostrophe = !t || ids[row-1] == 8;
    unsigned pair = rows[after_apostrophe * 16384 + ids[row]];
    if (pair >= 16384) asm("trap;");
    pairs += 512 * pair;
    utf8 = state >= 8 ? rolling + 512 * (state - 8) : utf8 + 512 * state;
    const float blocked = __int_as_float(0xff800000);
    float4 values[n];
    float high = blocked;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        int j = (threadIdx.x + i * THREADS) / 8;
        unsigned mask = (pairs[j] & utf8[j]) >> ((threadIdx.x % 8) * 4);
        float4 v = input[first + i * THREADS];
        if (!(mask & 1)) v.x = blocked;
        if (!(mask & 2)) v.y = blocked;
        if (!(mask & 4)) v.z = blocked;
        if (!(mask & 8)) v.w = blocked;
        values[i] = v;
        high = fmaxf(high, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    high = reduce<true>(high);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        float4 v = values[i];
        v.x -= high; v.y -= high; v.z -= high; v.w -= high;
        values[i] = v;
        sum += (__expf(v.x) + __expf(v.y)) + (__expf(v.z) + __expf(v.w));
    }
    const float log_sum = logf(reduce<false>(sum));
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        float4 v = values[i];
        v.x -= log_sum; v.y -= log_sum; v.z -= log_sum; v.w -= log_sum;
        output[first + i * THREADS] = v;
    }
}
"""

_THREADS = 256


@cache
def _kernel(device: torch.device) -> Callable[..., None] | None:
    try:
        with torch.cuda.device(device):
            return torch.cuda._compile_kernel(
                f"#define THREADS {_THREADS}\n" + _SOURCE, "dfa"
            )
    except (OSError, RuntimeError, ImportError):
        # PyTorch wheels can run without the CUDA toolkit needed by NVRTC.
        return None


def apply_mask(
    logits: Tensor,
    input_ids: Tensor,
    pair_rows: Tensor,
    transition: Tensor,
    rolling_bits: Tensor,
    pair_valid_bits: Tensor,
    utf8_valid_bits: Tensor,
) -> Tensor | None:
    """Run one block per contiguous [16,384] row on the caller's CUDA stream."""
    if any(
        not x.is_contiguous() or x.device != logits.device
        for x in (
            logits,
            input_ids,
            pair_rows,
            transition,
            rolling_bits,
            pair_valid_bits,
            utf8_valid_bits,
        )
    ):
        return None
    kernel = _kernel(logits.device)
    if kernel is None:
        return None
    out = torch.empty_like(logits)
    if logits.numel():
        with torch.cuda.device(logits.device):
            kernel(
                grid=(input_ids.numel(), 1, 1),
                block=(_THREADS, 1, 1),
                args=[
                    logits,
                    input_ids.long().contiguous(),
                    input_ids.size(1),
                    pair_rows,
                    transition,
                    rolling_bits,
                    pair_valid_bits,
                    utf8_valid_bits,
                    out,
                ],
            )
    return out
