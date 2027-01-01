import os

import pytest
import torch

from phase0.causal_unigram import CausalUnigram


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if os.getenv("PHASE0_TEST_CUDA") == "1" else [])
)
def test_discounted_counts(device):
    ids = torch.tensor(
        [[1, 2, 2, 3, 4, 1, 3, 2, 4, 2], [4, 2, 3, 1, 4, 4, 4, 3, 2, 2]], device=device
    )
    p = torch.full((*ids.shape, 5), 0.2, device=device)
    expert = CausalUnigram(alpha_0=2, rho_uni=0.5, d_uni=0.25)
    actual = expert(ids, p)
    assert torch.equal(actual, expert(ids, p.clone(), inplace=True))
    for row, tokens in enumerate(ids.tolist()):
        counts = torch.zeros(5, device=device)
        for t, x in enumerate(tokens):
            if x == 1:
                counts.zero_()
            elif t:
                counts.mul_(0.5)
                counts[x] += 1
            added = (counts - 0.25).clamp_min(0) / (2 + counts.sum())
            torch.testing.assert_close(
                actual[row, t], p[row, t] * (1 - added.sum()) + added
            )
    ids[0, 4:] = 1
    assert torch.equal(expert(ids, p)[0, :4], actual[0, :4])
    assert torch.equal(expert(ids[1:], p[1:]), actual[1:])
