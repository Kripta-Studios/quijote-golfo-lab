"""Sequential Quijote training. Run with python -m train.train_quijote."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from train.dist_align import Alignment
from train.hybrid_optim import WSDSCooldownSoupAndEMA, active_rows, build_optimizers
from train.losses import (
    AntiMemV2AndJha2026Controller,
    CanonicalNTPLoss,
    CPLInfoNCEWeakSIGRegLoss,
    HTSSSoftMTPLoss,
)
from train.reference import PrefixReference
from train.telemetry import (
    Dashboard,
    grad_norm,
    gradient_cosine,
    gradients,
    step_optimizer,
    write_metrics,
)


@contextmanager
def gpu_lock(path: Path) -> Iterator[None]:
    while True:
        try:
            file = path.open("x")
            break
        except FileExistsError:
            time.sleep(2)
    try:
        with file:
            file.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


class ParquetRows:
    """One cached row group. Absolute offsets are also the resume cursor."""

    def __init__(self, path: Path):
        if (
            path.resolve().name != "train-00000-of-00004.parquet"
            or "bpb_heldout" in path.resolve().parts
        ):
            raise ValueError("Expected the first train shard")
        self.file = pq.ParquetFile(path)
        self.ends = np.cumsum(
            [
                self.file.metadata.row_group(i).num_rows
                for i in range(self.file.num_row_groups)
            ]
        )
        self.group = -1

    def __len__(self) -> int:
        return int(self.ends[-1])

    def read(self, start: int, size: int, length: int) -> np.ndarray:
        pieces = []
        while size:
            row = start % len(self)
            index = int(self.ends.searchsorted(row, side="right"))
            if self.group != index:
                data = (
                    self.file.read_row_group(index, columns=["tokens"])
                    .column(0)
                    .combine_chunks()
                )
                if not np.all(pc.list_value_length(data).to_numpy() == 1001):
                    raise ValueError("Expected exactly 1001 token IDs per row")
                self.tokens = data.flatten().to_numpy().reshape(-1, 1001)
                self.group = index
            n = min(size, int(self.ends[index]) - row)
            i = row + len(self.tokens) - int(self.ends[index])
            pieces.append(self.tokens[i : i + n, : length + 1])
            size -= n
            start += n
        return np.concatenate(pieces).astype(np.int64)

    def unigrams(self, vocab: int) -> Tensor:
        counts = np.zeros(vocab, np.int64)
        for batch in self.file.iter_batches(2048, columns=["tokens"]):
            ids = batch.column(0).flatten().to_numpy()
            counts += np.bincount(ids, minlength=vocab)
        return torch.from_numpy(counts).float()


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


@dataclass(frozen=True)
class Costs:
    """Conservative training FLOPs per row, profiled for one model and context."""

    base: int
    mtp: int
    cpl: int
    teacher: int


@dataclass(frozen=True)
class Step:
    start: int
    size: int
    u: float
    end: int
    kd: int  # number of rows with a teacher forward
    cut: int | None


def _teachers(
    row: int, batch: int, scores: np.ndarray, remaining: int, reserve: int, costs: Costs
) -> tuple[int, dict[int, int]]:
    # Reserve no more than 0.50% of total FLOPs. A teacher forward may
    # cover a prefix of one batch to keep the student on whole rows.
    quantum = costs.base // math.gcd(costs.base, costs.teacher)
    quota = reserve // costs.teacher // quantum * quantum
    while quota:
        count = (remaining - quota * costs.teacher) // costs.base
        if count < 1:
            raise ValueError("No rows in distillation interval")
        weights = scores[(row + np.arange(count)) % len(scores)].astype(float)
        starts = np.arange(0, count, batch)
        sizes = np.diff(np.r_[starts, count])
        means = np.add.reduceat(weights, starts) / sizes
        chosen = np.argsort(-means, kind="stable")[: round(len(starts) / 10)]
        capacity = int(sizes[chosen].sum())
        if quota > capacity:
            quota = capacity // quantum * quantum
            continue
        teachers = {}
        for i, j in enumerate(chosen):
            n = min(int(sizes[j]), quota - (len(chosen) - i - 1))
            if n <= 0:
                raise ValueError("Teacher charge incompatible with 10% of steps")
            teachers[row + int(starts[j])] = n
            quota -= n
        return count, teachers
    return remaining // costs.base, {}


def plan_steps(limit: int, costs: Costs, scores: np.ndarray, golfo: bool) -> list[Step]:
    """Plan whole rows and charge the teacher only to selected batches."""
    schedule = WSDSCooldownSoupAndEMA(golfo)
    if (
        min(costs.base, costs.teacher) <= 0
        or min(costs.mtp, costs.cpl) < 0
        or not len(scores)
    ):
        raise ValueError("Invalid FLOP profile or missing SNIS scores")
    # Each 5% interval through 70% contains an integer number of joint rows.
    # From 70 to 75 only CPL remains. The final quarter includes the teacher.
    unit = math.lcm(
        20 * (costs.base + costs.mtp + costs.cpl),
        20 * (costs.base + costs.cpl),
        4 * costs.base,
    )
    limit = limit // unit * unit
    if not limit:
        raise ValueError("Row costs cannot hit all checkpoint fractions within budget")
    steps = []
    row = used = 0
    teachers: dict[int, int] = {}
    previous = 0
    for pct in (10, 25, 50, 70, 75, 80, 82, 97, 100):
        target = limit * pct // 100
        cost = (
            costs.base
            + (costs.mtp if pct <= 70 else 0)
            + (costs.cpl if pct <= 75 else 0)
        )
        batch = schedule.batch_size((previous + 0.01) / 100)
        count = (target - used) // cost
        if pct == 97:
            count, teachers = _teachers(
                row, batch, scores, target - used, limit // 200, costs
            )
        if count <= 0:
            raise ValueError("Budget too small for the requested schedule")
        while count:
            n = min(batch, count)
            kd = teachers.get(row, 0)
            charge = n * cost + kd * costs.teacher
            u = max(previous / 100, (used + cost / 2) / limit)
            used += charge
            count -= n
            cut = pct if not count and pct in (10, 25, 50, 75, 100) else None
            steps.append(Step(row, n, u, used, kd, cut))
            row += n
        previous = pct
    assert all(step.end * 100 == limit * step.cut for step in steps if step.cut)
    return steps


@dataclass
class SpikeGuard:
    mean: float = 0.0
    variance: float = 0.0
    count: int = 0

    def accept(self, loss: float, finite: bool) -> bool:
        if not finite or not math.isfinite(loss):
            return False
        delta = loss - self.mean
        if self.count >= 20 and delta > 4 * math.sqrt(self.variance):
            return False
        rate = max(0.02, 1 / (self.count + 1))
        self.variance = (1 - rate) * (self.variance + rate * delta**2)
        self.mean += rate * delta
        self.count += 1
        return True


@dataclass(frozen=True)
class Config:
    budget: int
    costs: Costs
    active_params: int
    length: int = 1000
    microbatch: int = 8
    golfo: bool = False
    log_every: int = 100
    seed: int = 101

    @property
    def limit(self) -> int:
        return self.budget * 9965 // 10000


class Objectives(nn.Module):
    def __init__(self, model: nn.Module, unigram: Tensor, golfo: bool):
        super().__init__()
        self.model = model
        dim = model.get_input_embeddings().embedding_dim
        self.ntp = CanonicalNTPLoss()
        self.mtp = HTSSSoftMTPLoss(dim, unigram, 160 if golfo else 128)
        self.cpl = CPLInfoNCEWeakSIGRegLoss(dim)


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


def _balance(snis: Tensor, u: float, selected: dict[nn.Module, list[Tensor]]) -> None:
    gamma = 0.001 * min(1, max(0, (0.95 - u) / 0.15))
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
    model: nn.Module, anti: AntiMemV2AndJha2026Controller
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
    rates = {k: _TokenRate(v * scale) for k, v in rates.items()}
    old = []
    hook = model.get_input_embeddings().register_forward_hook(
        lambda m, a, y: anti.neftune(y)
    )
    try:
        for m in model.modules():
            for attr, rate in rates.items():
                if hasattr(m, attr):
                    old.append((m, attr, getattr(m, attr)))
                    setattr(m, attr, rate)
            if m is getattr(model, "chorus", None) and hasattr(m, "dropout"):
                old.append((m, "dropout", m.dropout))
                m.dropout = _TokenRate((0.12 if anti.golfo else 0.20) * scale)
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
        self.steps = plan_steps(
            config.limit,
            config.costs,
            alignment.row_weights[int(config.golfo), 2],
            config.golfo,
        )
        self.net = Objectives(model, unigram, config.golfo).to(self.device).train()
        if canonical:
            self.net.ntp.start_allowed = canonical(
                torch.ones(1, 1, dtype=torch.long, device=self.device)
            )[0, 0]
        self.opts = build_optimizers(self.net, len(self.steps), config.golfo)
        self.schedule = WSDSCooldownSoupAndEMA(config.golfo)
        self.dashboard = Dashboard()
        self.guard = SpikeGuard()
        self.index = self.measured = self.kd_flops = self.skips = 0
        self.skipped_steps: list[int] = []
        self.history: list[float | None] = []
        self.nonfinite = 0

    def save(self) -> None:
        temp = self.output / "resume.tmp"
        torch.save(
            {
                "config": asdict(self.config),
                "net": self.net.state_dict(),
                "opts": {k: v.state_dict() for k, v in self.opts.items()},
                "schedule": self.schedule.state_dict(),
                "dashboard": vars(self.dashboard),
                "guard": asdict(self.guard),
                "index": self.index,
                "measured": self.measured,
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
        if state["config"] != asdict(self.config):
            raise ValueError("Incompatible training configuration")
        self.net.load_state_dict(state["net"])
        for name, opt in self.opts.items():
            opt.load_state_dict(state["opts"][name])
        schedule = state["schedule"]
        for key in ("ema", "snapshots"):
            schedule[key] = {k: t.to(self.device) for k, t in schedule[key].items()}
        self.schedule.load_state_dict(schedule)
        self.dashboard.__dict__.update(state["dashboard"])
        for key in ("last_seen", "loads"):
            table = getattr(self.dashboard, key)
            for k, t in table.items():
                table[k] = t.to(self.device)
        self.guard = SpikeGuard(**state["guard"])
        self.skipped_steps = state["skipped_steps"]
        for key in ("index", "measured", "kd_flops", "history", "skips", "nonfinite"):
            setattr(self, key, state[key])
        torch.set_rng_state(state["rng"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], self.device)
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
        self.schedule.prepare(lm, self.opts, u, int(epochs[0]))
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
        counter = FlopCounterMode(display=False)
        with counter:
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
                    before = counter.get_total_flops()
                    with torch.autocast(
                        self.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
                    ):
                        teacher = self.schedule.teacher(lm, x[:num_teacher]).logits
                    self.kd_flops += counter.get_total_flops() - before
                allowed = self.canonical(x) if self.canonical else None
                ref = (
                    self.reference(step.start + i, x, y)
                    if self.reference and u < 0.95
                    else None
                )
                with _regularize(lm, anti):
                    with torch.autocast(
                        self.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
                    ):
                        out = lm(x, return_hidden=True, anti=anti)
                        ntp = self.net.ntp(
                            out.logits, x, y, u, snis[sl], ref, allowed, anti
                        )
                        mtp = self.net.mtp(
                            out.h_out,
                            ntp.logits,
                            lm.get_input_embeddings().weight,
                            x,
                            y,
                            u,
                        )
                        cpl = self.net.cpl(out.hidden_cpl, x, self.index, u)
                        kd = (
                            self.schedule.distill(ntp.logits[:num_teacher], teacher, u)
                            * (num_teacher / n)
                            if teacher is not None
                            else x.new_zeros(())
                        )
                        total = (ntp.total + mtp + cpl + kd) * (n / step.size)
                    if log and not i:
                        probe = out.hidden_cpl
                        if hasattr(lm, "layers"):
                            layer = lm.layers[2 * len(lm.layers) // 3]
                            probe = next(
                                p
                                for p in layer.parameters()
                                if p.ndim == 2 and p.requires_grad
                            )
                        cosine = gradient_cosine(ntp.total, mtp + cpl, probe)
                    total.backward()
                for param, ids in active_rows(lm).items():
                    touched[param].append(ids)
                for module in lm.modules():
                    if hasattr(module, "update_aux_loss_free_bias"):
                        selected[module].append(module.selected_indices)
                self.dashboard.routing(lm, self.index + 1)
                if torch.isfinite(ntp.nll).all():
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
                losses += torch.stack([ntp.total, mtp, cpl, kd]).detach() * (
                    n / step.size
                )
                del ntp, out, teacher, total, mtp, cpl, kd
        self.measured += int(counter.get_total_flops())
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
            if "router" in self.opts:
                torch.nn.utils.clip_grad_norm_(gradients(self.opts["router"]), 0.5)
            for name, opt in self.opts.items():
                ids = (
                    {k: torch.cat(v) for k, v in touched.items()}
                    if name == "rowadam"
                    else None
                )
                relative[name] = step_optimizer(opt, ids, log)
            self.net.cpl.update_ema(u)
            _balance(snis, u, selected)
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
            "grad_norm": {k: float(v) if finite else None for k, v in norms.items()},
            "rel_step": relative,
            "soap_cond": float(self.opts["soap"].soap_cond)
            if "soap" in self.opts
            else None,
            "pe_ortho_err": float(self.opts["muon"].pe_ortho_err)
            if "muon" in self.opts
            else None,
        }

    def run(self, stop_after: int | None = None) -> dict:
        cfg = self.config
        if not self.index and (
            self.log.exists() or (self.output / "resume.pt").exists()
        ):
            raise FileExistsError("Use a new run directory or resume")
        if stop_after is not None and stop_after <= self.index:
            raise ValueError("stop_after must advance training")
        for step in self.steps[self.index : stop_after]:
            previous = self.steps[self.index - 1].end if self.index else 0
            if self.measured + step.end - previous > cfg.limit:
                raise RuntimeError("Next batch exceeds the remaining FLOP budget")
            log = (self.index + 1) % cfg.log_every == 0 or step.cut == 100
            metrics = self._batch(step, log)
            self.index += 1
            rows = step.start + step.size
            progress = step.end / self.steps[-1].end
            self.schedule.update(self.net.model, progress)
            summary = {
                "step": self.index,
                "tokens": rows * cfg.length,
                "filas_repetidas": max(0, rows - len(self.stream)),
                "semilla": cfg.seed,
                "flops": step.end,
                "flops_ext_audit_cum": self.measured,
                "six_nd": 6 * cfg.active_params * rows * cfg.length,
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
                        lr_scale=self.schedule.lr_scale(step.u),
                    ),
                )
                self.dashboard.reset()
            if step.cut:
                if step.cut == 100:
                    self.schedule.apply_soup(self.net.model)
                path = self.output / f"ck_{step.cut:03d}"
                export(self.net.model, path, self.tokenizer)
                (path / "training.json").write_text(json.dumps(summary, indent=2))
                self.save()
            elif self.index == stop_after:
                self.save()
        if self.index == len(self.steps):
            summary = json.loads((self.output / "ck_100/training.json").read_text())
            summary["parcial"] = cfg.length != 1000 or not hasattr(
                self.net.model, "save_pretrained"
            )
            (self.output / "resumen.json").write_text(json.dumps(summary, indent=2))
        return summary


def config_from_audit(report: dict, track: str, microbatch: int, seed: int) -> Config:
    """Budget at the final depth with every dispatch going to a real expert."""
    phase = report[track]["phase_b"]
    if report["context"] != 1000 or not 1 <= microbatch <= 8:
        raise ValueError("Expected the 1000-token audit and microbatch size 1..8")
    # Price in 120 equal units so 1/3 forward passes and all five cuts
    # are exactly representable. MTP gets 2 units and CPL gets 1.
    unit = math.ceil(phase["all_real_fcm_per_token"] * 1000 / 120)
    golfo = track == "golfo"
    budget = 1_200_000_000_000_000_000 if golfo else 300_000_000_000_000_000
    return Config(
        budget,
        Costs(120 * unit, 2 * unit, unit, 40 * unit),
        math.ceil(phase["target_six_nd_per_token"] / 6),
        microbatch=microbatch,
        golfo=golfo,
        seed=seed,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shard", "tokenizer", "alignment", "audit", "output"):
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
    args = parser.parse_args(argv)
    from safetensors.torch import load_file

    from quijote_x.config import QuijoteXConfig
    from quijote_x.gpu_lock import find_lab_root
    from quijote_x.modeling_quijote_x import QuijoteXForCausalLM

    if args.gpu_lock is None:
        args.gpu_lock = (
            find_lab_root(Path(__file__)) / "artifacts/gpu.lock"
            if os.name == "nt"
            else Path("/tmp/quijote-gpu.lock")
        )

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    cfg = config_from_audit(audit, args.track, args.microbatch, args.seed)
    rows = ParquetRows(args.shard)
    if len(rows) != 500000:
        parser.error("Expected the original 500,000-row shard")
    alignment = Alignment.load(args.alignment)
    sizes = byte_lengths(args.tokenizer)
    counts = rows.unigrams(len(sizes))
    reference = PrefixReference.build(rows, alignment) if args.rho else None
    with gpu_lock(args.gpu_lock):
        torch.manual_seed(cfg.seed)
        preset = QuijoteXConfig.golfo_final if cfg.golfo else QuijoteXConfig.mini_final
        model = QuijoteXForCausalLM(
            preset(use_grouped_mm=False), tokenizer_path=args.tokenizer
        )
        if (
            sum(p.numel() for p in model.parameters())
            != audit[args.track]["phase_b"]["parameters"]
        ):
            raise ValueError("Model and audit parameter counts differ")
        if args.ppmi and not args.resume:
            weights = load_file(args.ppmi)
            for name in ("exact", "canonical"):
                getattr(model.chorus, name).load_state_dict(
                    {"weight": weights[name + ".weight"]}
                )
        # Keep dense master weights in FP32 and only store row tables in BF16.
        groups = model.get_optimizer_param_groups()
        with torch.no_grad():
            for p in groups["G4b"] + groups["G4c"]:
                p.data = p.data.bfloat16()
        canonical = None
        if args.canonical:
            from phase0.bpe_product_dfa import BPEProductDFA

            canonical = (
                BPEProductDFA.from_tokenizer_json(args.tokenizer).cuda().get_valid_mask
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
            canonical=canonical,
            reference=reference,
        )
        if args.resume:
            trainer.resume()
        print(json.dumps(trainer.run(), indent=2))


if __name__ == "__main__":
    main()
