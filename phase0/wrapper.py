"""One causal readout per window, with document boundaries enforced at the backbone."""

import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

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
from .causal_unigram import CausalUnigram
from .chunked_rls import ChunkedRLS
from .domain_tilts import DomainTilts
from .dt_clda import DTCLDA
from .eg_clr import EGCLRV2, Candidates, candidates
from .gbmc import GBMC
from .meta_mixer import SoftBayesMetaMixer, finite_log_probs
from .neural_cache import NeuralCache
from .picaro import OrderedCopyMass, pack_experts

# Transformers copies only direct imports into a local dynamic module cache.
if TYPE_CHECKING:
    from ._buffers import CPUIndex  # noqa: F401
    from ._cuda import apply_mask  # noqa: F401
    from ._fm_fallback import Search  # noqa: F401
    from ._native import library  # noqa: F401
    from .corpus import VOCAB_SIZE  # noqa: F401


def index_types() -> dict[str, type[nn.Module]]:
    from .fm_index import CanonicalFMIndex, WaveletFMIndex
    from .morph_trie import MorphSuffixTrie

    return {
        "wavelet_fm": WaveletFMIndex,
        "canonical_fm": CanonicalFMIndex,
        "morph_trie": MorphSuffixTrie,
    }


class Phase0Config(PretrainedConfig):
    model_type = "phase0"
    has_no_defaults_at_init = True

    def __init__(
        self,
        backbone: dict | None = None,
        stage: int = 8,
        params: dict | None = None,
        use_dfa: bool = False,
        index_experts: list[dict[str, Any]] | None = None,
        use_gbmc: bool = False,
        use_dt_clda: bool = False,
        use_domain_tilts: bool = False,
        use_eg_clr: bool = False,
        eval_row_isolated: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if stage not in range(9):
            raise ValueError("Expected stage in 0..8")
        self.use_dfa = use_dfa
        self.use_gbmc = use_gbmc
        self.use_dt_clda = use_dt_clda
        self.use_domain_tilts = use_domain_tilts
        self.use_eg_clr = use_eg_clr
        self.eval_row_isolated = eval_row_isolated
        self.index_experts = index_experts or []
        owners = {}
        for spec in self.index_experts:
            name = spec["name"]
            source = spec.get("share_from")
            if (
                name in owners
                or spec["type"] not in index_types()
                or (source and owners.get(source) != spec["type"])
            ):
                raise ValueError("Invalid index name, type or shared owner")
            owners[name] = spec["type"]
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
    def wrap(
        cls,
        model: PreTrainedModel,
        stage: int = 8,
        params: dict | None = None,
        *,
        dfa: nn.Module | None = None,
        index_store: dict[str, nn.Module] | nn.ModuleDict | None = None,
        index_experts: list[dict[str, Any]] | None = None,
        whiten_tensors: dict[str, Tensor] | None = None,
        use_gbmc: bool = False,
        use_dt_clda: bool = False,
        use_domain_tilts: bool = False,
        domain_table: Tensor | None = None,
        use_eg_clr: bool = False,
        eval_row_isolated: bool = False,
    ) -> Self:
        data = model.config.to_dict()
        data.pop("_name_or_path", None)
        if data["model_type"] == "quijote_x":
            data["auto_map"] = {
                "AutoConfig": "config.QuijoteXConfig",
                "AutoModelForCausalLM": "modeling_quijote_x.QuijoteXForCausalLM",
            }
        if index_store and index_experts is None:
            kinds = {kind: name for name, kind in index_types().items()}
            index_experts = [
                {"name": k, "type": kinds[type(v)], "kwargs": {}}
                for k, v in index_store.items()
            ]
        cfg = Phase0Config(
            data,
            stage,
            params,
            use_dfa=dfa is not None,
            index_experts=index_experts,
            use_gbmc=use_gbmc,
            use_dt_clda=use_dt_clda,
            use_domain_tilts=use_domain_tilts,
            use_eg_clr=use_eg_clr,
            eval_row_isolated=eval_row_isolated,
            hidden_size=model.config.hidden_size,
        )
        wrapper = cls(cfg, model)
        if use_gbmc:
            from .corpus import TOKENIZER

            wrapper.gbmc.build_tables(TOKENIZER)
        if use_domain_tilts:
            if (
                domain_table is None
                or domain_table.shape != (9, cfg.vocab_size)
                or not domain_table.isfinite().all()
                or domain_table[0].any()
                or domain_table.abs().max() > 2
            ):
                raise ValueError("Supply the appropriate train-prefix [9,V] tilt table")
            wrapper.mixer.domain.tilts.copy_(domain_table)
        if dfa is not None:
            wrapper.dfa = dfa
        for key in wrapper.index_store:
            if not index_store or not isinstance(
                index_store[key], type(wrapper.index_store[key])
            ):
                raise ValueError(f"Missing or incompatible physical index {key}")
            wrapper.index_store[key] = index_store[key]
        if whiten_tensors is not None:
            for name in ("mu", "W_wh", "W_rls"):
                getattr(wrapper, name).copy_(whiten_tensors[name])
            if use_dt_clda:
                wrapper.dt_clda.mu.copy_(wrapper.mu)
        return wrapper.to(model.device).eval()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args: Any, **kwargs: Any):
        config = kwargs.get("config")
        if config is None:
            load = {
                k: kwargs[k]
                for k in (
                    "local_files_only",
                    "revision",
                    "cache_dir",
                    "subfolder",
                    "token",
                )
                if k in kwargs
            }
            config = Phase0Config.from_pretrained(pretrained_model_name_or_path, **load)
            kwargs["config"] = config
        device = None
        if (
            config.index_experts
            or config.backbone.get("model_type") == "picaro_v6_phrase"
        ):
            device = kwargs.pop("device_map", None)
            if isinstance(device, dict):
                if set(device) != {""}:
                    raise ValueError("Host indexes require a single execution device")
                device = device[""]
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
        result = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        if device is not None:
            (result[0] if isinstance(result, tuple) else result).to(device)
        return result

    def export_checkpoint(
        self,
        dest: str | Path,
        backbone_source_dir: str | Path | None = None,
        tokenizer_source_dir: str | Path | None = None,
    ) -> Path:
        from .export import export_readout, export_runtime

        dest = Path(dest)
        super().save_pretrained(dest)
        runtime = Path(__file__).parent
        export_readout(dest)
        if (
            self.config.backbone["model_type"] == "quijote_x"
            and backbone_source_dir is None
        ):
            backbone_source_dir = runtime.parent / "quijote_x"
        if backbone_source_dir:
            for path in Path(backbone_source_dir).glob("*.py"):
                if path.name != "__init__.py":
                    shutil.copyfile(path, dest / path.name)
        if tokenizer_source_dir:
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ):
                path = Path(tokenizer_source_dir) / name
                if path.exists():
                    shutil.copyfile(path, dest / name)
        if self.config.use_dfa or self.config.index_experts or self.config.use_gbmc:
            export_runtime(dest)
        return dest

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
        self.use_rls = params.get("use_rls", config.stage in (2, 3, 4, 7, 8))
        self.use_newton = params.get("use_newton", config.stage in (3, 4, 8))
        self.rls = ChunkedRLS(**params.get("rls", {}))
        self.dawg = CausalDAWG(**params.get("dawg", {}))
        self.unigram = CausalUnigram(**params.get("unigram", {}))
        self.cache = NeuralCache(**params.get("cache", {}))
        self.dfa = None
        if config.use_dfa:
            from .bpe_product_dfa import BPEProductDFA

            self.dfa = BPEProductDFA()
        self.index_store = nn.ModuleDict()
        self.experts = nn.ModuleList()
        self.active_indexes = []
        docs = [] if config.stage < 5 else ["dawg"]
        if config.stage >= 6:
            if not config.use_domain_tilts and (
                config.index_experts or "unigram" in params
            ):
                docs.append("unigram")
            docs.append("cache")
        docs = list(params.get("doc_experts", docs))
        if config.use_gbmc and "gbmc" not in docs:
            docs.append("gbmc")
        mixer = params.get("mixer", {}).copy()
        if config.stage < 8:
            mixer.update(eta_sb=0.0, alpha_fs=0.0)
        n = 1 + len(config.index_experts) + len(docs)
        prior = mixer.get("prior", [1.0] * n)
        if len(prior) != n or n > 32 or any(w < 0 for w in prior):
            raise ValueError("Expected one nonnegative weight per expert, neural first")
        raw_count = 0
        for i, spec in enumerate(config.index_experts, 1):
            if spec["type"] == "wavelet_fm":
                channel = "short" if raw_count == 0 else "long"
                raw_count += 1
            else:
                channel = "canon" if spec["type"] == "canonical_fm" else "morph"
            if prior[i] == 0:
                continue
            key = spec.get("share_from") or spec["name"]
            if key not in self.index_store:
                self.index_store[key] = index_types()[spec["type"]]()
            self.active_indexes.append((key, spec.get("kwargs", {}), channel))
        self.active_docs = [
            name
            for name, w in zip(
                docs, prior[1 + len(config.index_experts) :], strict=True
            )
            if w
        ]
        if "prior" in mixer:
            mixer["prior"] = [prior[0], *(w for w in prior[1:] if w)]
        self.mixer = SoftBayesMetaMixer(**mixer)
        self.mixer._non_persistent_buffers_set.add("prior")
        d = config.hidden_size
        v = config.vocab_size
        self.gbmc = GBMC(v, **params.get("gbmc", {})) if config.use_gbmc else None
        self.dt_clda = (
            DTCLDA(d, v, **params.get("dt_clda", {})) if config.use_dt_clda else None
        )
        self.eg_clr = EGCLRV2(**params.get("eg_clr", {})) if config.use_eg_clr else None
        if config.use_domain_tilts:
            self.mixer.domain = DomainTilts(v, **params.get("domain_tilts", {}))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("W_wh", torch.eye(d))
        self.register_buffer("W_rls", torch.eye(min(128, d), d))

    @torch.no_grad()
    def delta_inputs(self, ids: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        """Use identical pre-adaptation scores for training and inference."""
        z, hidden = backbone_outputs(self.backbone, ids)
        if self.dfa is not None:
            z = self.dfa.apply_mask(z, ids)
        neural = z.softmax(-1) if self.eg_clr is not None else None
        if self.use_rls:
            z = self.rls(ids, hidden, z, self.W_rls, self.mu, inplace=True)
        return hidden, z, neural

    @torch.no_grad()
    def readout(self, ids: Tensor) -> tuple[Tensor, Tensor, Candidates | None]:
        """Frozen mixture and optional training features for one document."""
        hidden, z, neural = self.delta_inputs(ids)
        sources = {"neural": neural} if neural is not None else {}
        gate = alignment = None
        abstain = None
        if self.dt_clda is not None:
            z, gate = self.dt_clda(ids, hidden, z)
            if self.eg_clr is not None:
                sources["dt"] = z.softmax(-1)
        p = self.mixer.temperature(ids, z) if self.use_newton else z.softmax(-1)
        del z
        if self.mixer.domain is not None:
            p = self.mixer.domain(ids, p)
            sources["domain"] = p
        experts = []
        for k, kw, channel in self.active_indexes:
            q = self.index_store[k].query_batch(ids, p, **kw)
            experts.append(q)
            sources[channel] = q
        experts.extend(expert.query_batch(ids, p) for expert in self.experts)
        for name in self.active_docs:
            if name == "cache":
                experts.append(self.cache(ids, hidden, p, self.mu, self.W_wh))
            elif name in ("dawg", "unigram"):
                experts.append(getattr(self, name)(ids, p))
            elif name == "gbmc" and self.gbmc is not None:
                q, stats = self.gbmc(ids, p)
                experts.append(q)
                alignment = stats.max_align_score
                abstain = (len(experts), stats.match_count == 0)
            else:
                raise ValueError(f"Unknown document expert {name}")
            sources[name] = experts[-1]
        result = self.mixer.mix(ids, p, experts, abstain=abstain) if experts else p
        if self.eg_clr is None:
            return result, p, None
        log_mix = finite_log_probs(result.clone())
        return (
            log_mix,
            p,
            candidates(ids, log_mix, sources, self.eg_clr.k, gate, alignment),
        )

    def _window(self, ids: Tensor) -> Tensor:
        result, p, data = self.readout(ids)
        if data is not None:
            result = self.eg_clr(result, data)
            if self.dfa is None:
                return result
            result = result.exp()
        valid = None
        if self.dfa is not None:
            valid = (
                self.dfa.get_valid_mask(ids)
                if hasattr(self.dfa, "get_valid_mask")
                else p > 0
            )
            result.mul_(valid)
            if result is not p:
                for q, base in zip(result.split(64, 1), p.split(64, 1), strict=True):
                    torch.where(q.sum(-1, keepdim=True) > 0, q, base, out=q)
        finite_log_probs(result)
        if valid is not None:
            # exp(log(tiny)) is positive. Underflow illegal entries exactly in FP32.
            result.masked_fill_(~valid, -1e4)
        return result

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
        # Quijote-X packs a data-dependent number of sparse expert tiles.
        # An unrelated row must not change its GEMM launches at EOS boundaries.
        isolate = self.config.eval_row_isolated and not self.training
        width = 1 if isolate or self.config.backbone["model_type"] == "quijote_x" else 2
        for start in range(0, b, width):
            block = ids[start : start + width]
            cuts = (block[:, 1:] == 1).nonzero().tolist()
            result = out[start : start + width]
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
