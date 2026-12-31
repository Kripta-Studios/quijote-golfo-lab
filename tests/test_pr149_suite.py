import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from phase0.wrapper import Phase0CausalLMWrapper


@pytest.fixture
def model():
    torch.manual_seed(101)
    config = GPTNeoXConfig(
        vocab_size=32,
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        rotary_pct=1.0,
        max_position_embeddings=1000,
    )
    return Phase0CausalLMWrapper.wrap(GPTNeoXForCausalLM(config)).eval()


def test_resets_and_future(model):
    a = torch.tensor([[1, 2, 3, 4, 1, 6, 6, 5]])
    b = torch.tensor([[1, 9, 7, 9, 1, 6, 6, 5]])
    x = model(a).logits
    assert torch.equal(x[:, 4:], model(b).logits[:, 4:])
    a[:, 6:] = 1
    assert torch.equal(x[:, :6], model(a).logits[:, :6])
    assert not x.requires_grad
    assert x.logsumexp(-1).abs().max() < 1e-6
    with pytest.raises(ValueError):
        model(torch.zeros((1, 1001), dtype=torch.long))


def test_hf_roundtrip(model, tmp_path):
    ids = torch.tensor([[1, 2, 3, 2, 3]])
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    assert restored.config.max_position_embeddings == 1000
    assert torch.equal(model(ids).logits, restored(ids).logits)


def test_integrity_suite(model):
    from phase0.verify_pr149 import verify

    assert verify(model, length=16, measure_memory=False)["passed"]


def test_plugin_and_padding(model):
    class Index(torch.nn.Module):
        def query_batch(self, ids, p):
            return p

    class DFA(torch.nn.Module):
        def apply_mask(self, logits, ids):
            z = logits.clone()
            z[..., 8] = -torch.inf
            return z.log_softmax(-1)

    x = torch.tensor([[1, 2, 3, 4, 0, 0]])
    expected = model(x).logits
    model.experts.append(Index())
    model.dfa = DFA()
    result = model(x, attention_mask=x.ne(0)).logits
    assert result.shape == expected.shape
    assert (result[..., 8] < -80).all()
    assert torch.isfinite(result).all()


def test_alias_hidden_dimension(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_embd=16, n_layer=1, n_head=2, vocab_size=32, n_positions=1000)
    model = Phase0CausalLMWrapper.wrap(GPT2LMHeadModel(config)).eval()
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True)
    ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
