from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from phase0.bpe_product_dfa import BPEProductDFA
from phase0.corpus import TOKENIZER, VOCAB_SIZE
from phase0.fm_index import HybridFMIndex
from train.losses import CanonicalNTPLoss, HTSSSoftMTPLoss
from train.reference import PrefixReference, load_dfa


class Rows:
    def __init__(self):
        self.tokens = np.array([[2, i + 3, 1, 2, 4] for i in range(20)])

    def __len__(self):
        return len(self.tokens)

    def read(self, start, size, length):
        return self.tokens[start : start + size, : length + 1]


def test_co_training_prefix_and_oof_across_wrap(tmp_path: Path):
    rows = Rows()
    # Other tracks' artifacts must never supply the proxy reference.
    (tmp_path / "fm_raw_500000.safetensors").touch()
    fm = PrefixReference.raw(rows, tmp_path)
    assert isinstance(fm.index, HybridFMIndex)
    assert fm.index.for_block(0, epoch=1).counts([2]) == {}
    assert fm.index.for_block(1, epoch=1).counts([2]) == {3: 1, 4: 1}
    full = HybridFMIndex.build_from_tokens(rows.tokens)
    for block in (0, 7, 19):
        oof = fm.index.for_block(block, epoch=2).counts([2])
        assert oof == full.for_block(block, epoch=2).counts([2])

    x = torch.full((3, 1), 2)
    y = torch.full_like(x, 3)
    logits = torch.zeros(3, 1, 16384, requires_grad=True)
    # Row 19 and row 21 can see the only occurrence of (2,3). Row 20 cannot.
    mix = fm.mix(19, x, y, logits)
    assert mix[0] < mix[1] and mix[2] < mix[1]
    torch.testing.assert_close(
        mix, PrefixReference(full, len(rows)).mix(19, x, y, logits)
    )
    mix.mean().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0

    # A same-name index containing the wrong number of symbols cannot be used.
    full.full.save_pretrained(tmp_path / "fm_raw_20.safetensors")
    with pytest.raises(ValueError, match="training prefix"):
        PrefixReference.raw(rows, tmp_path)


def test_real_dfa_mtp_uses_state_after_utf8_continuation(tmp_path: Path):
    path = tmp_path / "bpe_product_dfa.safetensors"
    save_file(BPEProductDFA.from_tokenizer_json(TOKENIZER).state_dict(), path)
    dfa = load_dfa(path)
    # U+0090 followed by A. The A is illegal until the continuation byte.
    x = torch.tensor([[1, 128, 240, 34]])
    y = torch.tensor([[128, 240, 34, 1]])
    allowed = dfa.get_valid_mask(x)
    assert not allowed[0, 1, 34] and allowed[0, 2, 34]
    weights = torch.randn(VOCAB_SIZE, 4, requires_grad=True)
    hidden = torch.randn(1, 4, 4, requires_grad=True)
    ntp = CanonicalNTPLoss(allowed[0, 0])(
        hidden @ weights.T, x, y, 0.25, allowed=allowed
    )
    mtp = HTSSSoftMTPLoss(4, torch.ones(VOCAB_SIZE))(
        hidden, ntp.logits, weights, x, y, 0.25
    )
    assert torch.isfinite(mtp) and mtp > 0
    (ntp.total + mtp).backward()
    assert torch.isfinite(weights.grad).all() and torch.isfinite(hidden.grad).all()


def test_mix_is_canonical_and_dropout_uses_only_neural_loss():
    class Bank:
        def for_block(self, block, *, epoch):
            return self

        def query_batch(self, input_ids, base_probs, *, max_order):
            # Half the FM continuation mass goes to a banned token.
            return 0.5 * base_probs + torch.tensor([0.0, 0.0, 0.25, 0.25])

    fm = PrefixReference(Bank(), 20, 4)
    x = torch.full((1, 20), 2)
    logits = torch.zeros(1, 20, 4, requires_grad=True)
    legal = torch.ones_like(logits, dtype=torch.bool)
    legal[..., 3] = False
    torch.manual_seed(101)
    drop = torch.rand(x.shape) < 0.30
    assert drop.any() and not drop.all()
    torch.manual_seed(101)
    out = CanonicalNTPLoss()(logits, x, x, 0.25, allowed=legal, fm=fm, start=1)
    net = torch.tensor(3.0).log()
    mix = -torch.tensor((0.5 / 3 + 0.25) / 0.75).log()
    expected = torch.where(drop, net, 0.5 * net + 0.5 * mix)
    torch.testing.assert_close(out.total, expected.mean() + 1e-4 * out.z_loss)
    torch.testing.assert_close(out.nll, net.expand_as(out.nll))
    out.total.backward()
    assert torch.all(logits.grad[..., 3] == 0)
    assert logits.grad[..., 2][drop].max() < logits.grad[..., 2][~drop].min()
