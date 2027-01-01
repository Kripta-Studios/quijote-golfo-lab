"""Layer schedules use zero-based indices. A readout depth counts completed layers."""

from bisect import bisect_left
from math import isqrt
from typing import Self

from transformers import PretrainedConfig

DEFAULT_RMS_NORM_EPS = 1e-6


class QuijoteXConfig(PretrainedConfig):
    model_type = "quijote_x"

    def __init__(
        self,
        *,
        vocab_size: int = 16384,
        hidden_size: int = 512,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        max_position_embeddings: int = 1000,
        sliding_window: int = 128,
        global_layers: tuple[int, ...] = (3, 6, 11, 15, 17, 19),
        expert_counts: tuple[int, ...] = (0, 0) + (128,) * 6 + (256,) * 6 + (384,) * 6,
        injection_layers: tuple[int, ...] = (0, 5, 14),
        layer_map: tuple[int, ...] = (),
        d_dense: int = 1280,
        d_shared: int = 192,
        m_exp: int = 128,
        moe_top_k: int = 8,
        mem_slots: int = 512**2,
        d_val: int = 192,
        mem_top_m: int = 64,
        d_k: int = 32,
        d_ch: int = 256,
        exact_slots: int = 2**21,
        canonical_slots: int = 2**20,
        morph_slots: int = 2**19,
        bilinear_rank: int = 32,
        ple_dim: int = 32,
        rope_theta: float = 10000.0,
        rope_theta_swa: float | None = None,
        partial_rotary_factor: float = 1.0,
        use_attn_sink: bool = False,
        segmented_attn: bool = False,
        clb_mode: str = "legacy",
        moe_affinity: str = "sigmoid",
        hash_route_layers: int = 0,
        engram_v2: bool = False,
        inner_routes: str | None = None,
        rms_norm_eps: float = DEFAULT_RMS_NORM_EPS,
        use_grouped_mm: bool = True,
        use_ultramem: bool = True,
        use_chorus: bool = True,
        router_noise: float = 0.0,
        expert_output_dropout: float = 0.0,
        ultramem_slot_dropout: float = 0.0,
        chorus_lookup_dropout: float = 0.0,
        eos_token_id: int = 1,
        bos_token_id: int = 0,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.l_lat = hidden_size // 2
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.sliding_window = sliding_window
        if moe_affinity not in ("sigmoid", "sqrt_softplus"):
            raise ValueError("Invalid MoE affinity")
        if not 0 <= hash_route_layers <= len(expert_counts):
            raise ValueError("Invalid number of hash layers")
        self.moe_affinity = moe_affinity
        self.hash_route_layers = hash_route_layers
        self.engram_v2 = engram_v2
        if inner_routes not in (None, "inner3", "inner6"):
            raise ValueError("Invalid inner routes")
        self.inner_routes = inner_routes
        self.expert_counts = list(expert_counts)
        # Dense prefix layers adopt the width of the first real expert stage.
        first = next((n for n in expert_counts if n), 0)
        for i in range(hash_route_layers):
            count = expert_counts[i] or first
            if not 1 <= moe_top_k <= count:
                raise ValueError("Hash routing requires K distinct real experts")
            self.expert_counts[i] = count
        self.num_hidden_layers = len(expert_counts)
        self.global_layers = list(global_layers)
        self.injection_layers = list(injection_layers)
        self.layer_map = list(layer_map) or list(range(self.num_hidden_layers))
        self.d_dense = d_dense
        self.d_shared = d_shared
        self.m_exp = m_exp
        self.moe_top_k = moe_top_k
        self.mem_slots = mem_slots
        self.d_val = d_val
        self.mem_top_m = mem_top_m
        self.d_k = d_k
        self.d_ch = d_ch
        self.exact_slots = exact_slots
        self.canonical_slots = canonical_slots
        self.morph_slots = morph_slots
        self.bilinear_rank = bilinear_rank
        self.ple_dim = ple_dim
        if not 0 <= partial_rotary_factor <= 1 or (
            rope_theta_swa is not None and not rope_theta_swa > 0
        ):
            raise ValueError("Invalid rotary fraction or sliding-window base")
        self.rope_theta_swa = rope_theta_swa
        self.partial_rotary_factor = partial_rotary_factor
        self.use_attn_sink = use_attn_sink
        self.segmented_attn = segmented_attn
        if clb_mode not in ("legacy", "mhc_lite"):
            raise ValueError("Invalid CLB mode")
        self.clb_mode = clb_mode
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.use_grouped_mm = use_grouped_mm
        self.use_ultramem = use_ultramem
        self.use_chorus = use_chorus
        self.router_noise = router_noise
        self.expert_output_dropout = expert_output_dropout
        self.ultramem_slot_dropout = ultramem_slot_dropout
        self.chorus_lookup_dropout = chorus_lookup_dropout
        if (
            hidden_size % (2 * num_attention_heads)
            or num_attention_heads % num_key_value_heads
        ):
            raise ValueError("GQA requires even head width and complete KV groups")
        if isqrt(mem_slots) ** 2 != mem_slots or not 1 <= mem_top_m <= isqrt(mem_slots):
            raise ValueError(
                "Product keys require a square table with at least TopM keys per side"
            )
        if (
            len(self.layer_map) != self.num_hidden_layers
            or sorted(set(self.layer_map)) != self.layer_map
            or not set(self.global_layers + self.injection_layers)
            <= set(range(self.num_hidden_layers))
        ):
            raise ValueError("Invalid layer schedule")
        if any(
            not 0 <= p <= 1
            for p in (
                expert_output_dropout,
                ultramem_slot_dropout,
                chorus_lookup_dropout,
            )
        ):
            raise ValueError("Dropout probabilities must lie in [0,1]")

    @property
    def readout_depths(self) -> tuple[int, int, int]:
        n = self.layer_map[-1] + 1
        return (
            bisect_left(self.layer_map, 3 * n // 4),
            bisect_left(self.layer_map, n // 2),
            bisect_left(self.layer_map, 3 * n // 5),
        )

    @property
    def skip_sources(self) -> dict[int, int]:
        n = self.layer_map[-1] + 1
        return {
            i: bisect_left(self.layer_map, n - j) - 1
            for i, j in enumerate(self.layer_map)
            if 1 <= n - 1 - j <= min(6, (n - 1) // 2)
        }

    @classmethod
    def mini_final(cls, **overrides) -> Self:
        return cls(**overrides)

    @classmethod
    def golfo_final(cls, **overrides) -> Self:
        return cls(
            **(
                {
                    "hidden_size": 640,
                    "num_attention_heads": 10,
                    "global_layers": (3, 7, 11, 15, 19, 23),
                    "expert_counts": (0, 0) + (192,) * 7 + (384,) * 7 + (512,) * 8,
                    "injection_layers": (0, 7, 16),
                    "d_dense": 1536,
                    "mem_slots": 768**2,
                    "d_val": 320,
                    "d_ch": 384,
                    "exact_slots": 2**22,
                    "canonical_slots": 2**21,
                    "morph_slots": 2**20,
                    "bilinear_rank": 48,
                }
                | overrides
            )
        )

    def _retain(self, indices: tuple[int, ...]) -> Self:
        self.layer_map = list(indices)
        self.num_hidden_layers = len(indices)
        self.expert_counts = [self.expert_counts[i] for i in indices]
        self.global_layers = [
            j for j, i in enumerate(indices) if i in self.global_layers
        ]
        self.injection_layers = [indices.index(i) for i in self.injection_layers]
        return self

    @classmethod
    def mini_phase_a(cls, **overrides) -> Self:
        return cls.mini_final(**overrides)._retain(
            (0, 1, 2, 3, 5, 6, 8, 10, 11, 14, 16, 19)
        )

    @classmethod
    def golfo_phase_a(cls, **overrides) -> Self:
        return cls.golfo_final(**overrides)._retain(
            (0, 1, 2, 3, 4, 5, 6, 7, 9, 13, 14, 15, 16, 20, 22, 23)
        )

    @classmethod
    def mini_uniform_18l(cls, **overrides) -> Self:
        return cls(
            **(
                {
                    "expert_counts": (0, 0) + (128,) * 5 + (256,) * 6 + (384,) * 5,
                    "global_layers": (3, 6, 9, 12, 15, 17),
                    "injection_layers": (0, 5, 13),
                }
                | overrides
            )
        )

    @classmethod
    def proxy_p100k(cls, **overrides) -> Self:
        return cls.mini_uniform_18l(
            **(
                {
                    "mem_slots": 256**2,
                    "exact_slots": 2**19,
                    "canonical_slots": 2**18,
                    "morph_slots": 2**17,
                }
                | overrides
            )
        )

    @classmethod
    def proxy_final_20l(cls, **overrides) -> Self:
        return cls.mini_final(
            **(
                {
                    "mem_slots": 256**2,
                    "exact_slots": 2**19,
                    "canonical_slots": 2**18,
                    "morph_slots": 2**17,
                }
                | overrides
            )
        )

    @classmethod
    def proxy_phase_a_12l(cls, **overrides) -> Self:
        return cls.proxy_final_20l(**overrides)._retain(
            tuple(cls.mini_phase_a().layer_map)
        )

    @classmethod
    def tiny_smoke(cls, phase_a: bool = False, **overrides) -> Self:
        preset = cls.mini_phase_a if phase_a else cls.mini_final
        return preset(
            **(
                {
                    "vocab_size": 96,
                    "hidden_size": 32,
                    "num_attention_heads": 4,
                    "expert_counts": (0, 0) + (4,) * 6 + (6,) * 6 + (8,) * 6,
                    "d_dense": 64,
                    "d_shared": 16,
                    "m_exp": 8,
                    "moe_top_k": 4,
                    "mem_slots": 64,
                    "mem_top_m": 4,
                    "d_val": 8,
                    "d_ch": 32,
                    "exact_slots": 128,
                    "canonical_slots": 64,
                    "morph_slots": 32,
                    "bilinear_rank": 8,
                    "ple_dim": 8,
                    "sliding_window": 8,
                    "use_grouped_mm": False,
                }
                | overrides
            )
        )
