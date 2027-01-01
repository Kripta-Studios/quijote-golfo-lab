"""Two-stream Quijote-X causal LM with a single shared Chorus read."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .blocks import CleanCLBSublayer, HybridAttention, ReadoutSkip, SplineKAN7SwiGLU
from .chorus_engram import BilinearEngramToLogits, ChorusBank, FactorEngramInjector
from .config import QuijoteXConfig
from .inner_routes import mix_log_probs, route_count
from .tri_sparse import TriSparseBlock


def dense_group(name: str) -> str:
    """Assign dense parameters outside the matrix and embedding optimizers."""
    _, _, leaf = name.rpartition(".")
    parent = name.split(".")[-2] if "." in name else ""
    if parent == "mhc":
        return "G3b_nodecay"
    if leaf == "a":
        return "G3c_port_a"
    if leaf in ("bias", "beta", "attn_sink") or (
        leaf == "weight" and ("norm" in parent or "bn" in parent)
    ):
        return "G3b_nodecay"
    return "G3b_decay"


@dataclass
class QuijoteXOutput(CausalLMOutput):
    hidden_cpl: Tensor | None = None
    h_out: Tensor | None = None
    cpl_stream: Tensor | None = None
    route_logits: Tensor | None = None


class _Replay(ExitStack):
    """Gradient probes and backward may each replay the same layer."""

    def __init__(self, layer: "QuijoteXLayer") -> None:
        super().__init__()
        self.layer = layer

    def __enter__(self) -> Self:
        self.enter_context(self.layer._recompute())
        return self


class QuijoteXLayer(nn.Module):
    def __init__(self, config: QuijoteXConfig, layer_idx: int):
        super().__init__()
        d = config.hidden_size
        experts = config.expert_counts[layer_idx]
        self.attn_port = CleanCLBSublayer(
            d, 0, eps=config.rms_norm_eps, mode=config.clb_mode
        )
        self.ffn_port = CleanCLBSublayer(
            d, 1, eps=config.rms_norm_eps, mode=config.clb_mode
        )
        self.attention = HybridAttention(config, layer_idx)
        self.ple = (
            nn.Embedding(config.vocab_size, config.ple_dim) if layer_idx else None
        )
        self.ple_proj = nn.Linear(config.ple_dim, d, bias=False) if layer_idx else None
        self.ffn = SplineKAN7SwiGLU(d, config.d_shared if experts else config.d_dense)
        self.sparse = (
            TriSparseBlock(config, experts, layer_idx=layer_idx) if experts else None
        )
        self.unet_gamma = (
            nn.Parameter(torch.zeros(())) if layer_idx in config.skip_sources else None
        )

    def forward(
        self,
        h: Tensor,
        doc_ids: Tensor,
        v0: Tensor | None,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        inner_routes: str | None = None,
    ) -> tuple[Tensor, Tensor]:
        x, gates = self.attn_port.prepare(h)
        if self.ple_proj is not None:
            x = x + self.ple_proj(self.ple(input_ids))
        y, v0 = self.attention(x, doc_ids, v0, attention_mask)
        h = self.attn_port.write(h, y, gates)
        x, gates = self.ffn_port.prepare(h)
        y = self.ffn(x)
        if self.sparse is not None:
            y = y + self.sparse(x, input_ids, inner_routes)
        return self.ffn_port.write(h, y, gates), v0

    @contextmanager
    def _recompute(self) -> Iterator[None]:
        # BatchNorm must record the training batch exactly once, even on recomputation.
        stats = [
            (b, b.clone())
            for m in self.modules()
            if isinstance(m, nn.BatchNorm1d)
            for b in m.buffers()
        ]
        try:
            yield
        finally:
            for current, original in stats:
                current.copy_(original)

    def checkpoint_context(self):
        return nullcontext(), _Replay(self)


class QuijoteXForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = QuijoteXConfig
    supports_gradient_checkpointing = True
    _tied_weights_keys = ("lm_head.weight",)

    def __init__(
        self, config: QuijoteXConfig, tokenizer_path: str | Path | None = None
    ):
        super().__init__(config)
        d = config.hidden_size
        self.emb = nn.Embedding(config.vocab_size, d)
        self.chorus = ChorusBank(config) if config.use_chorus else None
        self.injectors = nn.ModuleDict()
        self.bilinear = None
        if self.chorus is not None:
            if tokenizer_path is not None:
                self.chorus.load_tokenizer(tokenizer_path)
            self.injectors.update(
                {str(i): FactorEngramInjector(config) for i in config.injection_layers}
            )
            self.bilinear = BilinearEngramToLogits(config)
        self.layers = nn.ModuleList(
            QuijoteXLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.readout = ReadoutSkip(d, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.checkpoint_layers: frozenset[int] | None = None
        self.post_init()

    def set_inner_routes(self, mode: str | None) -> None:
        route_count(mode)
        self.config.inner_routes = mode

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.emb = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    def get_optimizer_param_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = {
            k: []
            for k in (
                "G1",
                "G2",
                "G3a",
                "G3b_decay",
                "G3b_nodecay",
                "G3c_port_a",
                "G4a",
                "G4b",
                "G4c",
            )
        }
        dense = {m.weight for m in self.modules() if isinstance(m, nn.Linear)}
        for name, p in self.named_parameters():
            if name in {"emb.weight", "lm_head.weight"} or name.endswith(".ple.weight"):
                tag = "G3a"
            elif name.startswith("chorus."):
                tag = "G4c"
            elif name.endswith(("memory.keys_1", "memory.keys_2", "memory.values")):
                tag = "G4b"
            elif name.endswith("moe.router.weight"):
                tag = "G4a"
            elif ".experts." in name:
                tag = "G2"
            elif p in dense:
                tag = "G1"
            else:
                assert not any(
                    word in name
                    for word in (
                        "engram",
                        "chorus",
                        "hash",
                        "ultramem",
                        "router",
                        "moe_bias",
                        "memory.keys",
                        "memory.values",
                        "ple.weight",
                        "experts.",
                    )
                ), name
                tag = dense_group(name)
            groups[tag].append(p)
        assigned = [p for group in groups.values() for p in group]
        assert len(assigned) == len(set(assigned)) and set(assigned) == set(
            self.parameters()
        )
        return groups

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        output_hidden_states: bool = False,
        return_dict: bool | None = None,
        return_hidden: bool = False,
        return_routes: bool = False,
        **kwargs,
    ) -> QuijoteXOutput | tuple:
        if (
            input_ids.ndim != 2
            or not 1 <= input_ids.size(1) <= self.config.max_position_embeddings
        ):
            raise ValueError(
                "Expected [batch, time] token IDs within the configured context"
            )
        if attention_mask is not None:
            input_ids = input_ids.masked_fill(
                ~attention_mask.bool(), self.config.eos_token_id
            )
        docs = (input_ids == self.config.eos_token_id).cumsum(1)
        if self.config.segmented_attn:
            docs = F.pad(docs[:, :-1], (1, 0))
        mode = None if self.training else self.config.inner_routes
        count = route_count(mode)
        batch = len(input_ids)
        if count > 1:
            input_ids = input_ids.repeat(count, 1)
            docs = docs.repeat(count, 1)
            if attention_mask is not None:
                attention_mask = attention_mask.repeat(count, 1)
        emb = self.emb(input_ids)
        h = emb.unsqueeze(2).expand(-1, -1, 2, -1)
        chorus = self.chorus(input_ids) if self.chorus is not None else None
        skips = self.config.skip_sources
        sources = {}
        taps = {}
        depths = self.config.readout_depths
        cpl_idx = 2 * len(self.layers) // 3
        states = [emb[:batch]] if output_hidden_states else None
        v0 = None
        for i, layer in enumerate(self.layers):
            if i in skips:
                h = h + layer.unet_gamma * sources.pop(i)
            if str(i) in self.injectors:
                delta = self.injectors[str(i)](h.mean(2), chorus, docs)
                h = h + delta.unsqueeze(2)
            args = h, docs, v0, input_ids, attention_mask, mode
            if (
                self.gradient_checkpointing
                and self.training
                and (self.checkpoint_layers is None or i in self.checkpoint_layers)
            ):
                h, v0 = checkpoint(
                    layer,
                    *args,
                    use_reentrant=False,
                    context_fn=layer.checkpoint_context,
                )
            else:
                h, v0 = layer(*args)
            for target, source in skips.items():
                if i == source:
                    sources[target] = h
            if states is not None:
                states.append(h[:batch].mean(2))
            if i == cpl_idx:
                cpl_stream = h
            if i + 1 in depths or i == cpl_idx:
                taps[i + 1] = h.mean(2)
        h_out = self.readout(h.mean(2), *(taps[depth] for depth in depths))
        logits = self.lm_head(h_out)
        if self.bilinear is not None:
            logits = logits + self.bilinear(h_out, chorus)
        routes = logits.unflatten(0, (count, batch)) if count > 1 else None
        if routes is not None:
            logits = mix_log_probs(routes)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].reshape(-1)
            )
        hidden = return_hidden or output_hidden_states
        output = QuijoteXOutput(
            loss=loss,
            logits=logits,
            hidden_states=tuple(states) if states is not None else None,
            hidden_cpl=taps[cpl_idx + 1][:batch] if hidden else None,
            h_out=h_out[:batch] if hidden else None,
            cpl_stream=(cpl_stream[:batch] if mode else cpl_stream)
            if return_hidden
            else None,
            route_logits=routes if return_routes else None,
        )
        if return_dict is False or (
            return_dict is None and not self.config.use_return_dict
        ):
            return output.to_tuple()
        return output


QuijoteXConfig.register_for_auto_class()
QuijoteXForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def export_hf_checkpoint(
    model: QuijoteXForCausalLM, directory: str | Path, max_shard_size: str = "4GB"
) -> None:
    """Save local Python dependencies, config and tied weights in verifier formats."""
    model.save_pretrained(
        directory, safe_serialization=True, max_shard_size=max_shard_size
    )
