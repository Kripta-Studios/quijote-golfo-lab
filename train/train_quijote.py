"""Sequential Quijote training. Run with python -m train.train_quijote."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from quijote_x.config import QuijoteXConfig
from quijote_x.gpu_lock import find_lab_root, gpu_lock
from quijote_x.uploop import uploop_expand
from train.dist_align import Alignment
from train.flops import Profile, audit
from train.hybrid_optim import WSDSCooldownSoupAndEMA, active_rows, build_optimizers
from train.losses import (
    AntiMemV2AndJha2026Controller,
    CanonicalNTPLoss,
    CPLInfoNCEWeakSIGRegLoss,
    HTSSSoftMTPLoss,
)
from train.planning import (
    Config,
    Costs,
    Step,
    config_from_audit,
    plan_steps,
    training_plan,
)
from train.reference import PrefixReference, load_dfa
from train.rows import ParquetRows
from train.telemetry import (
    Dashboard,
    grad_norm,
    gradient_cosine,
    num_zeros,
    parameter_grad_norm,
    step_optimizer,
    write_metrics,
)

__all__ = [
    "Config",
    "Costs",
    "ParquetRows",
    "SpikeGuard",
    "Step",
    "Trainer",
    "byte_lengths",
    "config_from_audit",
    "export",
    "gpu_lock",
    "initialize_model",
    "plan_steps",
    "training_plan",
]


def byte_lengths(tokenizer: Path) -> Tensor:
    # ByteLevel BPE represents exactly one byte per vocabulary codepoint.
    with tokenizer.open(encoding="utf-8") as f:
        data = json.load(f)
    if data["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected ByteLevel BPE")
    vocab = data["model"]["vocab"]
    sizes = torch.zeros(len(vocab), dtype=torch.long)
    for token, i in vocab.items():
        if i > 1:
            sizes[i] = len(token)
    return sizes


@dataclass
class SpikeGuard:
    mean: float = 0.0
    variance: float = 0.0
    count: int = 0
    consecutive: int = 0
    finite_skips: int = 0
    emergency: bool = False

    def accept(self, loss: float, finite: bool) -> bool:
        self.emergency = False
        if not finite or not math.isfinite(loss):
            self.consecutive = 0
            return False
        delta = loss - self.mean
        if self.count >= 20 and delta > 4 * math.sqrt(self.variance):
            # After two rejected batches in this run, use emergency
            # updates even for isolated finite spikes. Never spend the
            # finite-skip allowance on a nonfinite step.
            if self.consecutive < 2 and self.finite_skips < 2:
                self.finite_skips += 1
                self.consecutive += 1
                return False
            self.emergency = True
        self.consecutive = 0
        # After a persistent level shift, 8% gives the next equal observation
        # a standardized residual of at most sqrt(.92/.08), below four.
        rate = 0.08 if self.emergency else max(0.02, 1 / (self.count + 1))
        self.variance = (1 - rate) * (self.variance + rate * delta**2)
        self.mean += rate * delta
        self.count += 1
        return True


@contextmanager
def clipped_step(
    opts: dict[str, torch.optim.Optimizer], norms: dict[str, Tensor], emergency: bool
) -> Iterator[None]:
    rates = (
        [(group, group["lr"]) for opt in opts.values() for group in opt.param_groups]
        if emergency
        else []
    )
    try:
        for group, rate in rates:
            group["lr"] = rate * 0.25
        for name, opt in opts.items():
            limit = 0.25 if emergency else {"router": 0.5, "soap": 5.0}.get(name, 1.0)
            for group in opt.param_groups:
                params = [p for p in group["params"] if p.grad is not None]
                if not params:
                    continue
                if any(p.grad.is_sparse for p in params):
                    # Native clipping lacks COO support. Coalesce before measuring.
                    norm = (
                        norms[name]
                        if len(opt.param_groups) == 1
                        else parameter_grad_norm(params)
                    )
                    scale = (limit / (norm + 1e-6)).clamp(max=1.0)
                    for p in params:
                        p.grad.mul_(scale)
                else:
                    torch.nn.utils.clip_grad_norm_(
                        params, limit, error_if_nonfinite=True
                    )
        yield
    finally:
        for group, rate in rates:
            group["lr"] = rate


class Objectives(nn.Module):
    def __init__(self, model: nn.Module, unigram: Tensor, cfg: Config):
        super().__init__()
        self.model = model
        dim = model.get_input_embeddings().embedding_dim
        self.ntp = CanonicalNTPLoss(conf_reweight=cfg.conf_reweight)
        self.mtp = (
            HTSSSoftMTPLoss(dim, unigram, 160 if cfg.golfo else 128)
            if cfg.htss
            else None
        )
        self.cpl = CPLInfoNCEWeakSIGRegLoss(dim) if cfg.cpl else None


def _export_state(model: nn.Module) -> dict[str, Tensor]:
    # Convert tied parameters once so safetensors can recognize shared storage.
    converted: dict[Tensor, Tensor] = {}
    state = {}
    for name, value in model.state_dict(keep_vars=True).items():
        if value not in converted:
            dtype = value.dtype
            if value.is_floating_point():
                balance = name.rsplit(".", 1)[-1] == "bias_bal"
                dtype = torch.float32 if balance else torch.bfloat16
            converted[value] = value.detach().to(device="cpu", dtype=dtype)
        state[name] = converted[value]
    return state


def export(model: nn.Module, path: Path, tokenizer: Path | None = None) -> None:
    if hasattr(model, "save_pretrained"):
        export_sd = _export_state(model)
        original = model.config
        try:
            model.config = deepcopy(original)
            model.config.dtype = torch.bfloat16
            model.save_pretrained(
                path,
                state_dict=export_sd,
                safe_serialization=True,
                max_shard_size="4GB",
            )
            # Transformers 4.57 infers dtype from live parameters even with state_dict.
            if model.config.dtype != torch.bfloat16:
                model.config.dtype = torch.bfloat16
                model.config.to_json_file(path / "config.json")
        finally:
            model.config = original
    else:
        from safetensors.torch import save_model

        path.mkdir(exist_ok=True)
        save_model(model, str(path / "model.safetensors"))
    if tokenizer is not None:
        shutil.copyfile(tokenizer, path / "tokenizer.json")
        tokenizer_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "clean_up_tokenization_spaces": False,
        }
        (path / "tokenizer_config.json").write_text(
            json.dumps(tokenizer_config, indent=2), encoding="utf-8"
        )


def _balance(
    snis: Tensor,
    u: float,
    selected: dict[nn.Module, list[Tensor]],
    bias_freeze_u: float = 0.95,
) -> None:
    gamma = 0.001 * min(1, max(0, (bias_freeze_u - u) / 0.15))
    for module, parts in selected.items():
        module.selected_indices = torch.cat(parts)
        module.update_aux_loss_free_bias(snis, gamma)


@dataclass(frozen=True)
class _TokenRate:
    """Adapt [B,T] rates to Session 3's scalar truth test and two arithmetic uses."""

    rate: Tensor

    def __le__(self, draws: Tensor) -> Tensor:
        # Chorus retains B,T while the expert and memory kernels flatten them.
        return draws >= self.rate.reshape(*draws.shape[:-1], 1)

    def __mul__(self, std: Tensor) -> Tensor:
        return self.rate.reshape_as(std) * std


@contextmanager
def _regularize(
    model: nn.Module,
    anti: AntiMemV2AndJha2026Controller,
    *,
    dropout: bool = True,
    noise: bool = True,
    mem_floor: float = 0.0,
    lexical_blanking: float = 0.0,
) -> Iterator[None]:
    """Session 3 exposes scalar dropout settings on router, memory and Chorus."""
    if not anti.active or not hasattr(model, "layers"):
        yield
        return
    scale = anti.scale
    rates = {
        "router_noise": 0.10 if anti.golfo else 0.15,
        "expert_output_dropout": 0.15 if anti.golfo else 0.25,
        "ultramem_slot_dropout": 0.18 if anti.golfo else 0.30,
    }
    rates = {k: _TokenRate(v * scale) for k, v in rates.items() if dropout}
    floor = (scale > 0) * mem_floor
    if mem_floor:
        rates["ultramem_slot_dropout"] = _TokenRate(
            torch.maximum(
                floor,
                (0.18 if anti.golfo else 0.30) * scale
                if dropout
                else torch.zeros_like(scale),
            )
        )
    old = []

    def perturb(m: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> Tensor:
        result = anti.neftune(output) if noise else output
        if lexical_blanking:
            mask = (
                (torch.rand_like(scale) < lexical_blanking)
                & (scale > 0)
                & (args[0] > 1)
            )
            result = result.masked_fill(mask.unsqueeze(-1), 0)
        return result

    hook = model.get_input_embeddings().register_forward_hook(perturb)
    try:
        for m in model.modules():
            for attr, rate in rates.items():
                if hasattr(m, attr):
                    old.append((m, attr, getattr(m, attr)))
                    setattr(m, attr, rate)
            if (
                (dropout or mem_floor)
                and m is getattr(model, "chorus", None)
                and hasattr(m, "dropout")
            ):
                old.append((m, "dropout", m.dropout))
                m.dropout = _TokenRate(
                    torch.maximum(floor, (0.12 if anti.golfo else 0.20) * scale)
                    if dropout
                    else floor
                )
        yield
    finally:
        hook.remove()
        for module, attr, old_value in old:
            setattr(module, attr, old_value)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        stream: ParquetRows,
        alignment: Alignment,
        unigram: Tensor,
        sizes: Tensor,
        config: Config,
        output: Path,
        *,
        tokenizer: Path | None = None,
        canonical: Callable[[Tensor], Tensor] | None = None,
        reference: Callable[[int, Tensor, Tensor], Tensor] | None = None,
        fm: PrefixReference | None = None,
        config_final: QuijoteXConfig | None = None,
        validate: Callable[[nn.Module], dict] | None = None,
    ):
        if (
            len(stream) != len(alignment)
            or not 1 <= config.length <= 1000
            or config.microbatch < 1
            or config.log_every < 1
        ):
            raise ValueError("Check shard/metadata length, context and microbatch")
        self.device = next(model.parameters()).device
        self.config = config
        self.stream = stream
        self.alignment = alignment
        self.output = output
        self.tokenizer = tokenizer
        output.mkdir(parents=True, exist_ok=True)
        self.sizes = sizes.to(self.device)
        self.canonical = canonical
        self.reference = reference
        self.fm = fm
        self.validate = validate
        self.steps = training_plan(config, alignment.row_weights[int(config.golfo), 2])
        self.rows = self.steps[-1].start + self.steps[-1].size
        self.grow_at = self.rows // 4 if config.uploop_enabled else 0
        self.growth_diff: float | None = None
        self.config_final = config_final
        if config.uploop_enabled:
            if self.config_final is None:
                preset = (
                    QuijoteXConfig.golfo_final
                    if config.golfo
                    else QuijoteXConfig.mini_final
                )
                self.config_final = preset(use_grouped_mm=model.config.use_grouped_mm)
            if len(model.layers) + 8 != self.config_final.num_hidden_layers:
                raise ValueError("UpLoop requires a Phase A model")
        self.net = Objectives(model, unigram, config).to(self.device).train()
        if canonical:
            self.net.ntp.start_allowed = canonical(
                torch.ones(1, 1, dtype=torch.long, device=self.device)
            )[0, 0]
        offload = config.cpu_offload
        if offload is None:
            offload = (
                self.device.type == "cpu"
                or torch.cuda.get_device_properties(self.device).total_memory
                < 24 * 1024**3
            )
        ema_offload = offload or (
            self.device.type == "cuda"
            and torch.cuda.get_device_properties(self.device).total_memory
            < 60 * 1024**3
        )
        self.schedule = WSDSCooldownSoupAndEMA(
            config.golfo, cpu_offload=ema_offload, fast_ema=config.fast_ema
        )
        self._cpu_momentum = offload
        self.opts = self._optimizers()
        self.profile = None
        if isinstance(getattr(model, "config", None), QuijoteXConfig):
            if config.grad_ckpt:
                model.gradient_checkpointing_enable()
            else:
                model.gradient_checkpointing_disable()
            self.profile = Profile.from_model(model, config.length)
            if config.compile_attn and self.device.type == "cuda":
                for layer in model.layers:
                    layer.attention.attend = torch.compile(layer.attention.attend)
        self.dashboard = Dashboard()
        self.guard = SpikeGuard()
        self.index = self.measured = self.phase_a_measured = self.kd_flops = (
            self.skips
        ) = 0
        self.skipped_steps: list[int] = []
        self.history: list[float | None] = []
        self.nonfinite = 0

    def _optimizers(
        self, inserted: set[Tensor] | None = None
    ) -> dict[str, torch.optim.Optimizer]:
        return build_optimizers(
            self.net,
            len(self.steps),
            self.config.golfo,
            inserted=inserted,
            cpu_momentum=self._cpu_momentum,
            soap_freq=self.config.soap_freq,
            wd_lr_squared=self.config.wd_lr_squared,
            max_emb_row_norm=self.config.max_emb_row_norm,
            engram_wd_zero=self.config.engram_wd_zero,
            chorus_lr_mult=self.config.chorus_lr_mult,
        )

    @torch.no_grad()
    def _grow(self, *, verify: bool) -> None:
        lm = self.net.model
        old_modules = dict(lm.named_modules())
        self.net.zero_grad(set_to_none=True)
        if verify:
            probe = torch.as_tensor(
                self.stream.read(self.grow_at - 1, 1, min(16, self.config.length))[
                    :, :-1
                ],
                device=self.device,
            )
            lm.eval()
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=probe.is_cuda
            ):
                before = lm(probe).logits
        lm, names = uploop_expand(lm, self.config_final)
        if verify:
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=probe.is_cuda
            ):
                after = lm(probe).logits
            self.growth_diff = float((before.float() - after.float()).abs().max())
            if self.growth_diff != 0:
                raise RuntimeError(f"UpLoop changed logits by {self.growth_diff}")
            lm.train()
        # Insertions rename retained layers. Objects, including optimizer keys,
        # keep their identities. Rebuild only the partition and its names.
        params = dict(lm.named_parameters())
        fresh = {params[name] for name in names}
        opts = self._optimizers(fresh)
        for key, opt in self.opts.items():
            opts[key].state.update(opt.state)
        self.opts = opts
        self.profile = Profile.from_model(lm, self.config.length)
        current = {module: name for name, module in lm.named_modules()}
        for table in (self.dashboard.loads, self.dashboard.last_seen):
            remapped = {current[old_modules[name]]: v for name, v in table.items()}
            table.clear()
            table.update(remapped)

    def save(self) -> None:
        temp = self.output / "resume.tmp"
        torch.save(
            {
                "config": asdict(self.config),
                "growth_diff": self.growth_diff,
                "net": self.net.state_dict(),
                "opts": {k: v.state_dict() for k, v in self.opts.items()},
                "schedule": self.schedule.state_dict(),
                "dashboard": vars(self.dashboard),
                "guard": asdict(self.guard),
                "index": self.index,
                "measured": self.measured,
                "phase_a_measured": self.phase_a_measured,
                "kd_flops": self.kd_flops,
                "history": self.history,
                "skipped_steps": self.skipped_steps,
                "skips": self.skips,
                "nonfinite": self.nonfinite,
                "rng": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.device)
                if self.device.type == "cuda"
                else None,
                "log_bytes": self.log.stat().st_size if self.log.exists() else 0,
                "speed_bytes": (self.output / "speed.jsonl").stat().st_size
                if (self.output / "speed.jsonl").exists()
                else 0,
            },
            temp,
        )
        temp.replace(self.output / "resume.pt")

    @property
    def log(self) -> Path:
        return self.output / "metrics.jsonl"

    def resume(self) -> None:
        state = torch.load(
            self.output / "resume.pt", map_location="cpu", weights_only=True
        )
        # Save cadence and memory placement can change between Colab sessions.
        saved_cfg = dict(state["config"])
        saved_cfg.setdefault("final_soup", True)
        saved_cfg.setdefault("compile_attn", False)
        saved = Config(**saved_cfg)
        cfg = self.config
        if cfg.rung in ("mini_v2_sota", "golfo_v2_sota"):
            saved = replace(
                saved,
                cpu_offload=cfg.cpu_offload,
                grad_ckpt=cfg.grad_ckpt,
                microbatch=cfg.microbatch,
                compile_attn=cfg.compile_attn,
                soap_freq=cfg.soap_freq,
            )
        if asdict(replace(saved, save_every_seconds=cfg.save_every_seconds)) != asdict(
            cfg
        ):
            raise ValueError("Incompatible training configuration")
        self.growth_diff = state["growth_diff"]
        if self.growth_diff is not None:
            self._grow(verify=False)
        self.net.load_state_dict(state["net"])
        for name, opt in self.opts.items():
            opt.load_state_dict(state["opts"][name])
        schedule = state["schedule"]
        for key in ("ema", "snapshots"):
            if not self.schedule.cpu_offload:
                schedule[key] = {k: t.to(self.device) for k, t in schedule[key].items()}
        self.schedule.load_state_dict(schedule)
        self.dashboard.__dict__.update(state["dashboard"])
        for key in ("last_seen", "loads"):
            table = getattr(self.dashboard, key)
            for k, t in table.items():
                table[k] = t.to(self.device)
        self.guard = SpikeGuard(**state["guard"])
        self.phase_a_measured = state["phase_a_measured"]
        self.skipped_steps = state["skipped_steps"]
        for key in ("index", "measured", "kd_flops", "history", "skips", "nonfinite"):
            setattr(self, key, state[key])
        torch.set_rng_state(state["rng"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], self.device)
        speed = self.output / "speed.jsonl"
        if speed.exists():
            with speed.open("r+b") as f:
                f.truncate(state["speed_bytes"])
        if self.log.exists():
            with self.log.open("r+b") as f:
                f.truncate(state["log_bytes"])

    def _batch(self, step: Step, log: bool) -> dict:
        cfg = self.config
        lm = self.net.model
        u = step.u
        rows = np.arange(step.start, step.start + step.size)
        epochs = rows // len(self.stream) + 1
        data = self.stream.read(step.start, step.size, cfg.length)
        tokens = torch.as_tensor(data, device=self.device)
        meta = self.alignment.batch(rows % len(self.stream), cfg.length, u, cfg.golfo)
        lang, wiki, gaz, snis = [torch.as_tensor(a, device=self.device) for a in meta]
        growth_scale = (
            min(1.0, (step.start + step.size - self.grow_at) / (0.02 * self.rows))
            if self.growth_diff is not None
            else 1.0
        )
        self.schedule.prepare(
            lm, self.opts, u, int(epochs[0]), growth_scale=growth_scale
        )
        self.net.zero_grad(set_to_none=True)
        selected = defaultdict(list)
        touched = defaultdict(list)
        losses = torch.zeros(4, device=self.device)
        bn_stats = [
            (b, b.clone())
            for m in lm.modules()
            if isinstance(m, nn.BatchNorm1d)
            for b in m.buffers()
        ]
        cosine = None
        if self.profile and (
            step.start in (0, self.grow_at)
            or (cfg.flop_audit_every and self.index % cfg.flop_audit_every == 0)
        ):
            result = audit(lm, tokens[:1, :-1], self.profile)
            write_metrics(
                self.output / "flop_audits.jsonl", dict(step=self.index + 1, **result)
            )
        for i in range(0, step.size, cfg.microbatch):
            sl = slice(i, i + cfg.microbatch)
            x, y = tokens[sl, :-1], tokens[sl, 1:]
            n = len(x)
            ep = epochs[sl]
            epoch = (
                int(ep[0])
                if ep[0] == ep[-1]
                else torch.as_tensor(ep, device=self.device)
            )
            anti = AntiMemV2AndJha2026Controller(u, epoch, snis[sl], cfg.golfo)
            teacher = None
            num_teacher = min(n, step.kd - i)
            if num_teacher > 0:
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
                ):
                    teacher = self.schedule.teacher(lm, x[:num_teacher]).logits
                teacher_cost = (
                    self.profile.count(lm, num_teacher) // 3
                    if self.profile
                    else cfg.costs.teacher * num_teacher
                )
                self.kd_flops += teacher_cost
                self.measured += teacher_cost
            allowed = self.canonical(x) if self.canonical else None
            ref = (
                self.reference(step.start + i, x, y)
                if self.reference and u < 0.95
                else None
            )
            with _regularize(
                lm,
                anti,
                dropout=cfg.ep2_dropout,
                noise=cfg.anti_mem,
                mem_floor=cfg.ep2_mem_dropout,
                lexical_blanking=cfg.lexical_blanking,
            ):
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
                ):
                    out = lm(
                        x, return_hidden=True, anti=anti if cfg.ep2_dropout else None
                    )
                    ntp = self.net.ntp(
                        out.logits,
                        x,
                        y,
                        u,
                        snis[sl],
                        ref,
                        allowed,
                        anti if cfg.anti_mem else None,
                        fm=self.fm,
                        start=step.start + i,
                    )
                    mtp = (
                        self.net.mtp(
                            out.h_out,
                            ntp.logits,
                            lm.get_input_embeddings().weight,
                            x,
                            y,
                            u,
                        )
                        if self.net.mtp is not None
                        else out.logits.new_zeros(())
                    )
                    cpl = (
                        self.net.cpl(out.hidden_cpl, x, self.index, u)
                        if self.net.cpl is not None
                        else out.logits.new_zeros(())
                    )
                    kd = (
                        self.schedule.distill(ntp.logits[:num_teacher], teacher, u)
                        * (num_teacher / n)
                        if teacher is not None
                        else x.new_zeros(())
                    )
                    total = (ntp.total + mtp + cpl + kd) * (n / step.size)
                if log and not i:
                    probe = getattr(out, "cpl_stream", out.hidden_cpl)
                    cosine = gradient_cosine(ntp.total, mtp + cpl, probe)
                total.backward()
            for param, ids in active_rows(lm).items():
                touched[param].append(ids)
            for module in lm.modules():
                if (
                    hasattr(module, "update_aux_loss_free_bias")
                    and getattr(module, "router", True) is not None
                ):
                    selected[module].append(module.selected_indices)
            self.dashboard.routing(lm, self.index + 1)
            if self.alignment.has_labels and torch.isfinite(ntp.nll).all():
                self.dashboard.observe(
                    step.start + i,
                    len(self.stream),
                    lang[sl],
                    wiki[sl],
                    gaz[sl],
                    snis[sl],
                    ntp.nll,
                    self.sizes[y],
                )
            losses += torch.stack([ntp.total, mtp, cpl, kd]).detach() * (n / step.size)
            if self.profile:
                self.measured += self.profile.count(lm, n)
                dim = lm.config.hidden_size
                if self.net.mtp is not None and mtp.requires_grad:
                    rank = self.net.mtp.down.out_features
                    self.measured += (
                        6
                        * n
                        * (cfg.length - 1)
                        * dim
                        * (3 * rank + min(512, lm.config.vocab_size))
                    )
                if self.net.cpl is not None:
                    anchors = self.net.cpl.anchors
                    rank = self.net.cpl.projector.out_features
                    self.measured += anchors * rank * (8 * dim + 4 * anchors + 4 * 32)
            else:
                self.measured += cfg.costs.base * n
            del ntp, out, teacher, total, mtp, cpl, kd
        if self.measured > cfg.limit:
            raise RuntimeError(
                "Observed FLOPs exceed budget. Increase the per-row charge."
            )
        loss = float(losses.sum())
        norms = {name: grad_norm(opt) for name, opt in self.opts.items()}
        finite = math.isfinite(loss) and bool(
            torch.stack(list(norms.values())).isfinite().all()
        )
        ok = self.guard.accept(loss, finite)
        relative = {}
        if ok:
            with clipped_step(self.opts, norms, self.guard.emergency):
                for name, opt in self.opts.items():
                    ids = (
                        {k: torch.cat(v) for k, v in touched.items()}
                        if name == "rowadam"
                        else None
                    )
                    relative[name] = step_optimizer(opt, ids, log)
            if self.net.cpl is not None:
                self.net.cpl.update_ema(u)
            _balance(snis, u, selected, cfg.bias_freeze_u)
        else:
            self.skips += 1
            self.skipped_steps.append(self.index + 1)
            self.nonfinite += int(not finite)
            for buffer, value in bn_stats:
                buffer.copy_(value)
        self.history.append(loss if finite else None)
        if not log:
            return {}
        return {
            "loss": self.history[-1],
            "components": losses.tolist() if finite else None,
            "grad_cos_aux_ntp": cosine if finite else None,
            "num_zeros": num_zeros(lm) if cfg.log_num_zeros else None,
            "grad_norm": {k: float(v) if finite else None for k, v in norms.items()},
            "param_abs_max": {
                name: float(
                    torch.stack(
                        [
                            torch.linalg.vector_norm(p.detach(), ord=float("inf"))
                            for group in opt.param_groups
                            for p in group["params"]
                        ]
                    ).max()
                )
                for name, opt in self.opts.items()
                if name.startswith("G3")
            },
            "rel_step": relative,
            "soap_cond": float(self.opts["soap"].soap_cond)
            if "soap" in self.opts
            else None,
            "pe_ortho_err": float(self.opts["muon"].pe_ortho_err)
            if "muon" in self.opts
            else None,
        }

    def run(self, stop_after: int | None = None, *, save_on_stop: bool = True) -> dict:
        cfg = self.config
        if not self.index and (
            self.log.exists() or (self.output / "resume.pt").exists()
        ):
            raise FileExistsError("Use a new run directory or resume")
        if stop_after is not None and stop_after <= self.index:
            raise ValueError("stop_after must advance training")
        phase_a_end = next(
            (s.end for s in self.steps if s.start + s.size == self.grow_at), 0
        )
        last_save = perf_counter()
        for step in self.steps[self.index : stop_after]:
            start_time = perf_counter()
            previous = self.steps[self.index - 1].end if self.index else 0
            if self.measured + step.end - previous > cfg.limit:
                raise RuntimeError("Next batch exceeds the remaining FLOP budget")
            log = (self.index + 1) % cfg.log_every == 0 or step.cut == 100
            validating = self.validate is not None and (
                step.cut is not None or self.index + 1 == stop_after
            )
            log = bool(log or validating)
            metrics = self._batch(step, log)
            self.index += 1
            rows = step.start + step.size
            if rows <= self.grow_at:
                self.phase_a_measured = self.measured
            if rows == self.grow_at:
                self._grow(verify=True)
            progress = step.end / self.steps[-1].end
            self.schedule.update(self.net.model, progress)
            if step.cut == 100:
                if cfg.final_soup and cfg.rung in (
                    "p50m_win_ep2",
                    "p50m_v2_sota_ep2",
                    "mini_v2_sota",
                    "golfo_v2_sota",
                ):
                    export(self.net.model, self.output / "pre_soup", self.tokenizer)
                if cfg.final_soup:
                    self.schedule.apply_soup(self.net.model)
                if cfg.rung.startswith(("p30m_", "p50m_")) or "v2_sota" in cfg.rung:
                    # Only the terminal checkpoint has consumed both FP32 banks.
                    # Retain model, optimizer and counters for post-run forensics.
                    self.schedule.ema.clear()
                    self.schedule.snapshots.clear()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                write_metrics(
                    self.output / "speed.jsonl",
                    {
                        "step": self.index,
                        "loss": self.history[-1],
                        "emergency": self.guard.emergency,
                        "measured_flops": self.measured,
                        "soap_cond": float(self.opts["soap"].soap_cond)
                        if "soap" in self.opts
                        else None,
                        "consecutive": self.guard.consecutive,
                        "lr_multiplier": 0.25 if self.guard.emergency else 1.0,
                        "rows": rows,
                        "batch": step.size,
                        "tokens_per_s": step.size
                        * cfg.length
                        / (perf_counter() - start_time),
                        "peak_reserved": torch.cuda.max_memory_reserved(),
                        "peak_allocated": torch.cuda.max_memory_allocated(),
                        "skips": self.skips,
                        "nonfinite": self.nonfinite,
                    },
                )
            if validating:
                metrics.update(self.validate(self.net.model))
            a_rows = min(rows, self.grow_at)
            active = (
                a_rows * (cfg.phase_a_active_params or cfg.active_params)
                + (rows - a_rows) * cfg.active_params
            )
            summary = {
                "phase_a_flops": min(step.end, phase_a_end),
                "phase_b_flops": max(0, step.end - phase_a_end),
                "growth_diff": self.growth_diff,
                "step": self.index,
                "tokens": rows * cfg.length,
                "filas_repetidas": max(0, rows - len(self.stream)),
                "semilla": cfg.seed,
                "flops": step.end,
                "flops_ext_audit_cum": self.measured,
                "phase_a_measured": self.phase_a_measured,
                "phase_b_measured": self.measured - self.phase_a_measured,
                "six_nd": 6 * active * cfg.length,
                "kd_flops": self.kd_flops,
                "kd_reserve": self.steps[-1].end // 200,
                "skips": self.skips,
                "nonfinite": self.nonfinite,
            }
            if log:
                write_metrics(
                    self.log,
                    dict(
                        **summary,
                        **metrics,
                        **self.dashboard.metrics(),
                        u=progress,
                        batch=step.size,
                        batch_sizes=sorted(
                            {
                                s.size
                                for s in self.steps[
                                    max(0, self.index - cfg.log_every) : self.index
                                ]
                            }
                        ),
                        skipped_steps=self.skipped_steps,
                        lr_scale=self.schedule.lr_scale(step.u)
                        * (0.25 if self.guard.emergency else 1.0),
                    ),
                )
                self.dashboard.reset()
            if step.cut and (
                not cfg.rung.startswith(("p30m_", "p50m_"))
                or cfg.rung == "p50m_v2_sota_ep2"
                or step.cut >= (50 if cfg.rung == "p50m_win_ep2" else 100)
            ):
                path = self.output / f"ck_{step.cut:03d}"
                export(self.net.model, path, self.tokenizer)
                (path / "training.json").write_text(json.dumps(summary, indent=2))
                self.save()
                last_save = perf_counter()
            elif save_on_stop and (
                self.index == stop_after
                or perf_counter() - last_save >= cfg.save_every_seconds
            ):
                self.save()
                last_save = perf_counter()
        if self.index == len(self.steps):
            summary = json.loads((self.output / "ck_100/training.json").read_text())
            summary["parcial"] = (
                cfg.rung.startswith("p30m_")
                or cfg.total_rows is not None
                or cfg.length != 1000
                or not hasattr(self.net.model, "save_pretrained")
            )
            temp = self.output / "resumen.tmp"
            temp.write_text(json.dumps(summary, indent=2))
            temp.replace(self.output / "resumen.json")
        return summary


def initialize_model(
    config: QuijoteXConfig, tokenizer: Path, expected_params: int, ppmi: Path | None
) -> nn.Module:
    """Load spectral rows before converting the sparse tables to BF16."""
    from safetensors.torch import load_file

    from quijote_x.modeling_quijote_x import QuijoteXForCausalLM

    model = QuijoteXForCausalLM(config, tokenizer_path=tokenizer)
    if sum(p.numel() for p in model.parameters()) != expected_params:
        raise ValueError("Model and audit parameter counts differ")
    if ppmi:
        weights = load_file(ppmi)
        for bank in ("exact", "canonical"):
            getattr(model.chorus, bank).load_state_dict(
                {"weight": weights[bank + ".weight"]}
            )
    groups = model.get_optimizer_param_groups()
    with torch.no_grad():
        for p in groups["G4b"] + groups["G4c"]:
            p.data = p.data.bfloat16()
    model.gradient_checkpointing_enable()
    return model


def runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--save-every-seconds", type=int, default=1800)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--soap-freq", type=int, default=10)
    parser.add_argument("--flop-audit-every", type=int, default=0)
    parser.add_argument("--vram-fraction", type=float)
    parser.add_argument("--ep2-mem-dropout", type=float)
    parser.add_argument("--lexical-blanking", type=float, nargs="?", const=0.1)
    for name in (
        "cpu-offload",
        "anti-mem",
        "ep2-dropout",
        "final-soup",
        "fast-ema",
        "conf-reweight",
        "compile-attn",
    ):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)


def runtime_config(cfg: Config, args: argparse.Namespace) -> Config:
    if (
        args.soap_freq < 1
        or args.flop_audit_every < 0
        or (args.vram_fraction is not None and not 0 < args.vram_fraction <= 1)
    ):
        raise ValueError("Invalid SOAP frequency, audit interval or VRAM fraction")
    return replace(
        cfg,
        save_every_seconds=args.save_every_seconds,
        grad_ckpt=not args.no_grad_ckpt,
        soap_freq=args.soap_freq,
        flop_audit_every=args.flop_audit_every,
        vram_fraction=args.vram_fraction,
        cpu_offload=args.cpu_offload,
        final_soup=cfg.final_soup if args.final_soup is None else args.final_soup,
        anti_mem=cfg.anti_mem if args.anti_mem is None else args.anti_mem,
        ep2_dropout=cfg.ep2_dropout if args.ep2_dropout is None else args.ep2_dropout,
        fast_ema=cfg.fast_ema if args.fast_ema is None else args.fast_ema,
        conf_reweight=cfg.conf_reweight
        if args.conf_reweight is None
        else args.conf_reweight,
        ep2_mem_dropout=cfg.ep2_mem_dropout
        if args.ep2_mem_dropout is None
        else args.ep2_mem_dropout,
        lexical_blanking=cfg.lexical_blanking
        if args.lexical_blanking is None
        else args.lexical_blanking,
        compile_attn=cfg.compile_attn
        if args.compile_attn is None
        else args.compile_attn,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", nargs="+", required=True, type=Path)
    parser.add_argument("--uploop", action="store_true")
    parser.add_argument(
        "--fm",
        action="store_true",
        help="Train against strict prefix and out-of-fold FM mixtures",
    )
    parser.add_argument(
        "--phase0", type=Path, default=find_lab_root() / "artifacts/phase0"
    )
    parser.add_argument("--max-steps", type=int)
    for name in ("tokenizer", "alignment", "audit", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--track", choices=("mini", "golfo"), default="mini")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--ppmi", type=Path, help="Session 3 Chorus initialization")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="Enable a validated Phase 0 BPEProductDFA",
    )
    parser.add_argument(
        "--rho",
        action="store_true",
        help="Build a high-register prefix/OOF FM reference",
    )
    parser.add_argument(
        "--gpu-lock",
        type=Path,
        default=None,
    )
    runtime_options(parser)
    args = parser.parse_args(argv)
    if args.gpu_lock is None:
        args.gpu_lock = find_lab_root() / "artifacts/gpu.lock"

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    cfg = config_from_audit(audit, args.track, args.microbatch, args.seed, args.uploop)
    cfg = runtime_config(cfg, args)
    rows = ParquetRows(args.shard)
    if len(rows) != (2_000_000 if cfg.golfo else 500_000):
        parser.error("Expected one 500k Mini shard or all four 500k Golfo shards")
    alignment = Alignment.load(args.alignment)
    sizes = byte_lengths(args.tokenizer)
    counts = rows.unigrams(len(sizes))
    reference = PrefixReference.build(rows, alignment) if args.rho else None
    fm = PrefixReference.raw(rows, args.phase0) if args.fm else None
    dfa = (
        load_dfa(args.phase0 / "bpe_product_dfa.safetensors")
        if args.canonical
        else None
    )
    if cfg.golfo:
        preset = (
            QuijoteXConfig.golfo_phase_a if args.uploop else QuijoteXConfig.golfo_final
        )
    else:
        preset = (
            QuijoteXConfig.mini_phase_a if args.uploop else QuijoteXConfig.mini_final
        )
    phase = "phase_a" if args.uploop else "phase_b"
    with gpu_lock(args.gpu_lock):
        if cfg.vram_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.vram_fraction)
        torch.manual_seed(cfg.seed)
        model = initialize_model(
            preset(),
            args.tokenizer,
            audit[args.track][phase]["parameters"],
            None if args.resume else args.ppmi,
        )
        trainer = Trainer(
            model.cuda(),
            rows,
            alignment,
            counts,
            sizes,
            cfg,
            args.output,
            tokenizer=args.tokenizer,
            canonical=dfa.cuda().get_valid_mask if dfa is not None else None,
            fm=fm,
            reference=reference,
        )
        if args.resume:
            trainer.resume()
        print(json.dumps(trainer.run(args.max_steps), indent=2))


if __name__ == "__main__":
    main()
