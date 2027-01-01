"""Preserve original parameter objects when inserting identity layers."""

from copy import deepcopy
from inspect import signature

import torch
from torch import nn

from .config import QuijoteXConfig
from .modeling_quijote_x import QuijoteXForCausalLM
from .tri_sparse import ReverseTaperedLatentMoE


@torch.no_grad()
def uploop_expand(
    model_phase_a: QuijoteXForCausalLM, config_final: QuijoteXConfig
) -> tuple[QuijoteXForCausalLM, list[str]]:
    """Grow in place. The returned names are in the new model's namespace."""
    model = model_phase_a
    src, dst = model.config, config_final
    retained = dict(zip(src.layer_map, model.layers, strict=True))
    schedule = {
        "expert_counts",
        "global_layers",
        "injection_layers",
        "layer_map",
        "kwargs",
    }
    unchanged = signature(QuijoteXConfig).parameters.keys() - schedule
    if (
        src.num_hidden_layers + 8 != dst.num_hidden_layers
        or dst.layer_map != list(range(dst.num_hidden_layers))
        or src.layer_map[-1] + 1 != dst.num_hidden_layers
        or [dst.expert_counts[i] for i in retained] != src.expert_counts
        or [j for j, i in enumerate(retained) if i in dst.global_layers]
        != src.global_layers
        or [src.layer_map[i] for i in src.injection_layers] != dst.injection_layers
        or any(getattr(src, k) != getattr(dst, k) for k in unchanged)
    ):
        raise ValueError("Phase A cannot be embedded into this final schedule")
    original = set(model.parameters())
    layers = nn.ModuleList()
    for i, count in enumerate(dst.expert_counts):
        if i in retained:
            layers.append(retained[i])
            continue
        if not count or count != dst.expert_counts[i - 1]:
            raise ValueError("A new layer needs a predecessor in its expert stage")
        clone = deepcopy(layers[-1])
        clone.attention.window = None if i in dst.global_layers else dst.sliding_window
        clone.attention.theta = (
            dst.rope_theta
            if i in dst.global_layers
            else dst.rope_theta_swa or dst.rope_theta
        )
        for port in (clone.attn_port, clone.ffn_port):
            if port.mhc is not None:
                port.mhc.growth.zero_()
            else:
                port.a.zero_()
                port.beta.zero_()
        clone.unet_gamma = (
            nn.Parameter(clone.attn_port.norm.weight.new_zeros(()))
            if i in dst.skip_sources
            else None
        )
        moe = clone.sparse.moe
        moe.selected_indices = None
        if moe.router is not None:
            moe.router.weight.add_(torch.randn_like(moe.router.weight), alpha=1e-3)
        else:
            # Keep the copied experts but derive routing from the destination
            # layer's seed and position relative to the hash prefix.
            clone.sparse.moe = (
                ReverseTaperedLatentMoE(dst, count, layer_idx=i, experts=moe.experts)
                .to(moe.experts.W_gate)
                .train(moe.training)
            )
        memory = clone.sparse.ultramem
        if memory is not None:
            memory.touched_indices = None
            memory.eta_mem.zero_()
            for key in (memory.keys_1, memory.keys_2):
                key.add_(torch.randn_like(key), alpha=1e-3)
        layers.append(clone)
    model.injectors = nn.ModuleDict(
        {str(src.layer_map[int(k)]): v for k, v in model.injectors.items()}
    )
    model.layers = layers
    model.config = dst
    return model, [name for name, p in model.named_parameters() if p not in original]
