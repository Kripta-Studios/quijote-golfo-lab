"""Two contractive delta memories over successive centered hidden states."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DTCLDA(nn.Module):
    def __init__(
        self,
        hidden: int,
        vocab: int,
        rank: int = 64,
        fast: float = 0.70,
        slow: float = 0.985,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if not 0 < fast < slow < 1 or rank < 1 or chunk_size < 1:
            raise ValueError("Invalid memory decay, rank or chunk length")
        self.fast, self.slow, self.chunk_size = fast, slow, chunk_size
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, vocab, bias=False)
        self.register_buffer("mu", torch.zeros(hidden))

    @staticmethod
    def gate(surprise: Tensor, entropy: Tensor) -> Tensor:
        return torch.sigmoid(2 * (surprise / entropy.clamp_min(1) - 1))

    def memory(self, ids: Tensor, q: Tensor, beta: Tensor, decay: float) -> Tensor:
        """Write (q[t-1],q[t]) on observing t, then query for t+1."""
        b, t, r = q.shape
        keys = F.pad(q[:, :-1], (0, 0, 1, 0))
        state = q.new_zeros(b, r, r)
        result = []
        for start in range(0, t, self.chunk_size):
            sl = slice(start, start + self.chunk_size)
            k, v, w = keys[:, sl], q[:, sl], beta[:, sl, None]
            reset = ids[:, sl].eq(1)
            if self.chunk_size == 1:
                state = state.masked_fill(reset[..., None], 0) * decay
                state = state + k.mT @ (w * (v - k @ state))
                result.append(v @ state)
                continue
            doc = reset.cumsum(1)
            pos = torch.arange(k.size(1), device=q.device)
            age = pos[:, None] - pos
            same = doc[:, :, None] == doc[:, None, :]
            kernel = (decay ** age.clamp_min(0).float()) * same.tril()
            carry = ((decay ** (pos + 1).float()) * (doc == 0))[..., None]
            # Solve all write residuals together. Each innovation subtracts
            # the decayed predictions from the carry and strictly earlier writes.
            lower = (w * (k @ k.mT) * kernel).tril(-1)
            rhs = w * (v - carry * (k @ state))
            delta = torch.linalg.solve_triangular(
                lower, rhs, upper=False, unitriangular=True
            )
            result.append(carry * (v @ state) + ((v @ k.mT) * kernel) @ delta)
            state = carry[:, -1:] * state + k.mT @ (kernel[:, -1, :, None] * delta)
        return torch.cat(result, 1)

    def forward(
        self, ids: Tensor, hidden: Tensor, logits: Tensor
    ) -> tuple[Tensor, Tensor]:
        logp = logits.float()[:, :-1].log_softmax(-1).clamp_min(-100)
        surprise = -logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        entropy = -(logp.exp() * logp).sum(-1)
        beta = F.pad(self.gate(surprise, entropy), (1, 0)).masked_fill(ids == 1, 0)
        q = F.normalize(self.down(hidden.float() - self.mu), dim=-1)
        fast = self.memory(ids, q, beta, self.fast)
        slow = self.memory(ids, q, beta, self.slow)
        delta = self.up((fast + slow) * (0.5 * beta[..., None]))
        return logits.float() + delta, beta
