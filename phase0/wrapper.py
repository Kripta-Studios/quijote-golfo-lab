"""One causal readout per window, with document boundaries enforced at the backbone."""

from contextlib import nullcontext
from typing import Any

import torch
from torch import Tensor, nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_outputs import CausalLMOutput

from .causal_dawg import CausalDAWG
from .chunked_rls import ChunkedRLS
from .meta_mixer import SoftBayesMetaMixer
from .neural_cache import NeuralCache
from .picaro import OrderedCopyMass, pack_experts


class Phase0Config(PretrainedConfig):
    model_type = "phase0"
    has_no_defaults_at_init = True

    def __init__(
        self,
        backbone: dict | None = None,
        stage: int = 8,
        params: dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if stage not in (0, 5, 6, 7, 8):
            raise ValueError("Expected stage 0, 5, 6, 7 or 8")
        self.backbone = backbone or {}
        self.stage = stage
        self.params = params or {}
        self.max_position_embeddings = 1000
        self.vocab_size = self.backbone.get("vocab_size")
        self.hidden_size = kwargs.get("hidden_size", self.backbone.get("hidden_size"))
        self.eos_token_id = 1
        self.bos_token_id = 0
        self.tie_word_embeddings = False


def backbone_outputs(model: PreTrainedModel, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Capture the exact head input. Pícaro shares x_final with its pointer projection."""
    picaro = model.config.model_type == "picaro_v6_phrase"
    head = model.pointer if picaro else model.get_output_embeddings()
    captured = []
    hook = (
        head.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        if head is not None
        else None
    )
    try:
        with OrderedCopyMass() if picaro else nullcontext():
            output = model(
                input_ids=ids, use_cache=False, output_hidden_states=head is None
            )
    finally:
        if hook is not None:
            hook.remove()
    hidden = captured[0] if captured else output.hidden_states[-1]
    return output.logits.float(), hidden.float()


class Phase0CausalLMWrapper(PreTrainedModel):
    config_class = Phase0Config
    base_model_prefix = "backbone"

    @classmethod
    def wrap(cls, model: PreTrainedModel, stage: int = 8, params: dict | None = None):
        data = model.config.to_dict()
        data.pop("_name_or_path", None)
        cfg = Phase0Config(data, stage, params, hidden_size=model.config.hidden_size)
        wrapper = cls(cfg, model)
        wrapper.mu = wrapper.mu.to(model.device)
        wrapper.W_wh = wrapper.W_wh.to(model.device)
        return wrapper

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        config = kwargs.get("config")
        if config and config.backbone["model_type"] == "picaro_v6_phrase":
            # HFLM requests a single-device load. Pícaro looks up br_index via NumPy.
            device_map = kwargs.get("device_map")
            if isinstance(device_map, dict) and list(device_map) == [""]:
                kwargs.pop("device_map")
                return super().from_pretrained(*args, **kwargs).to(device_map[""])
        return super().from_pretrained(*args, **kwargs)

    def _apply(self, fn, recurse: bool = True):
        if self.config.backbone["model_type"] != "picaro_v6_phrase":
            return super()._apply(fn, recurse)
        index = self.backbone._buffers.pop("br_index")
        try:
            return super()._apply(fn, recurse)
        finally:
            self.backbone.register_buffer("br_index", index)

    def __init__(self, config: Phase0Config, model: PreTrainedModel | None = None):
        super().__init__(config)
        if model is None:
            data = config.backbone.copy()
            kind = data.pop("model_type")
            if "auto_map" in data:
                load = get_class_from_dynamic_module
                cfg = load(data["auto_map"]["AutoConfig"], config.name_or_path)
                causal = load(
                    data["auto_map"]["AutoModelForCausalLM"], config.name_or_path
                )
                model = causal(cfg(**data))
            else:
                model = AutoModelForCausalLM.from_config(
                    AutoConfig.for_model(kind, **data)
                )
        self.backbone = model.eval()
        if model.config.model_type == "picaro_v6_phrase":
            pack_experts(model)
        params = config.params
        self.dawg = CausalDAWG(**params.get("dawg", {}))
        self.cache = NeuralCache(**params.get("cache", {}))
        self.rls = ChunkedRLS(**params.get("rls", {}))
        mixer = params.get("mixer", {}).copy()
        if config.stage < 8:
            mixer.update(eta_sb=0.0, alpha_fs=0.0)
        self.mixer = SoftBayesMetaMixer(**mixer)
        if model.config.model_type == "picaro_v6_phrase":
            # Share the immutable checkpoint across stages. Priors live in config.
            self.mixer._non_persistent_buffers_set.add("prior")
        self.register_buffer("mu", torch.zeros(config.hidden_size))
        self.register_buffer("W_wh", torch.eye(config.hidden_size))
        self.experts = nn.ModuleList()
        self.dfa: nn.Module | None = None

    def _window(self, ids: Tensor) -> Tensor:
        z, hidden = backbone_outputs(self.backbone, ids)
        if self.config.stage == 0:
            return z
        if self.dfa is not None:
            z = self.dfa.apply_mask(z, ids)
        if self.config.stage >= 7:
            z = self.rls(ids, hidden, z, self.W_wh, inplace=True)
        p = self.mixer.temperature(ids, z) if self.config.stage == 8 else z.softmax(-1)
        experts = [expert.query_batch(ids, p) for expert in self.experts]
        experts.append(self.dawg(ids, p))
        if self.config.stage >= 6:
            experts.append(self.cache(ids, hidden, p, self.mu, self.W_wh))
        if self.dfa is not None:
            experts = [self.dfa.apply_mask(q.log(), ids).exp() for q in experts]
        return self.mixer(ids, p, experts)

    @torch.no_grad()
    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, **kwargs: Any
    ) -> CausalLMOutput:
        b, t = input_ids.shape
        if not 1 <= t <= 1000:
            raise ValueError("Expected 1..1000 input tokens")
        ids = input_ids.long()
        if attention_mask is not None:
            ids = ids.masked_fill(attention_mask == 0, 0)
            start_mask = (attention_mask[:, 1:] != 0) & (attention_mask[:, :-1] == 0)
            ids[:, :-1].masked_fill_(start_mask, 1)
        out = torch.empty(
            (b, t, self.config.vocab_size), device=ids.device, dtype=torch.float32
        )
        # Keep GEMM shapes fixed when a future token changes to EOS.
        for start in range(0, b, 2):
            block = ids[start : start + 2]
            cuts = (block[:, 1:] == 1).nonzero().tolist()
            result = out[start : start + 2]
            if not cuts:
                result.copy_(self._window(block))
                continue
            bounds = [[0] for _ in block]
            for row, i in cuts:
                bounds[row].append(i + 1)
            for row, points in enumerate(bounds):
                for left, right in zip(points, points[1:] + [t]):
                    padded = torch.zeros_like(block)
                    padded[row, : right - left] = block[row, left:right]
                    result[row, left:right] = self._window(padded)[row, : right - left]
        return CausalLMOutput(logits=out)


Phase0Config.register_for_auto_class()
Phase0CausalLMWrapper.register_for_auto_class("AutoModelForCausalLM")
