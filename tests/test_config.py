import pytest

from quijote_x.config import QuijoteXConfig as Config


@pytest.mark.parametrize("kind", ["mini", "golfo"])
def test_growth_layout(kind):
    a = getattr(Config, kind + "_phase_a")()
    b = getattr(Config, kind + "_final")()
    assert a.num_hidden_layers + 8 == b.num_hidden_layers
    assert len(b.global_layers) == 6
    assert [b.expert_counts[i] for i in a.layer_map] == a.expert_counts
    assert [a.layer_map[i] for i in a.global_layers] == b.global_layers[:2] + (
        [11, 19] if kind == "mini" else [15, 23]
    )
    assert [a.layer_map[i] for i in a.injection_layers] == b.injection_layers
    assert b.num_attention_heads * 64 == b.hidden_size == 2 * b.l_lat
    assert b.mem_slots == (512 if kind == "mini" else 768) ** 2
    assert b.max_position_embeddings == 1000
    assert b.vocab_size == 16384
    assert len(b.skip_sources) == 6
    assert Config.from_dict(a.to_dict()).to_dict() == a.to_dict()


def test_presets():
    assert Config.mini_uniform_18l().num_hidden_layers == 18
    assert Config.proxy_p100k().mem_slots == 65536
    assert Config.proxy_p100k().exact_slots == 524288
    with pytest.raises(ValueError):
        Config(mem_slots=31)
