"""Whole-row schedules with separate token and cumulative FLOP boundaries."""

import math
from dataclasses import dataclass

import numpy as np

from train.hybrid_optim import WSDSCooldownSoupAndEMA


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
    uploop_enabled: bool = False
    phase_a_costs: Costs | None = None
    phase_a_active_params: int | None = None
    total_rows: int | None = None
    batch_size: int | None = None
    htss: bool = True
    cpl: bool = True
    anti_mem: bool = True
    ep2_dropout: bool = True
    rung: str = ""
    grad_ckpt: bool = True
    soap_freq: int = 10
    vram_fraction: float | None = None
    cpu_offload: bool | None = None
    flop_audit_every: int = 0
    bias_freeze_u: float = 0.95
    engram_wd_zero: bool = False
    chorus_lr_mult: float = 1.0
    wd_lr_squared: bool = False
    max_emb_row_norm: float | None = None
    fast_ema: bool = False
    ep2_mem_dropout: float = 0.0
    lexical_blanking: float = 0.0
    conf_reweight: bool = False
    log_num_zeros: bool = False
    save_every_seconds: int = 1800
    final_soup: bool = True
    compile_attn: bool = False

    def __post_init__(self) -> None:
        if self.save_every_seconds <= 0:
            raise ValueError("Expected a positive checkpoint interval")
        if not all(
            0 <= p <= 1
            for p in (self.bias_freeze_u, self.ep2_mem_dropout, self.lexical_blanking)
        ):
            raise ValueError("Invalid training fraction")
        if not self.chorus_lr_mult > 0 or (
            self.max_emb_row_norm is not None and not self.max_emb_row_norm > 0
        ):
            raise ValueError(
                "Expected positive Chorus LR multiplier and embedding norm bound"
            )

    @property
    def limit(self) -> int:
        if self.rung.startswith(("p30m_", "p50m_")):
            return self.budget
        cap = 1_194_000_000_000_000_000 if self.golfo else 298_900_000_000_000_000
        return min(cap, self.budget * 9965 // 10000)


def _teacher_rows(
    start: int, stop: int, batch: int, scores: np.ndarray, quota: int
) -> dict[int, int]:
    """Allocate at most the reserved forwards to the top 10% of SNIS batches."""
    starts = np.arange(start, stop, batch)
    teachers = {}
    if len(starts):
        sizes = np.minimum(stop - starts, batch)
        values = scores[np.arange(start, stop) % len(scores)].astype(float)
        means = np.add.reduceat(values, starts - start) / sizes
        best = np.argsort(-means, kind="stable")[: round(len(starts) / 10)]
        for i, j in enumerate(best):
            n = min(int(sizes[j]), max(1, quota - len(best) + i + 1))
            if not quota:
                break
            teachers[int(starts[j])] = n
            quota -= n
    return teachers


def training_plan(cfg: Config, scores: np.ndarray) -> list[Step]:
    if cfg.uploop_enabled and cfg.phase_a_costs is None:
        raise ValueError("UpLoop needs a separate Phase A FLOP profile")
    return plan_steps(
        cfg.limit,
        cfg.costs,
        scores,
        cfg.golfo,
        phase_a_costs=cfg.phase_a_costs if cfg.uploop_enabled else None,
        total_rows=cfg.total_rows,
        batch_size=cfg.batch_size,
    )


def plan_steps(
    limit: int,
    costs: Costs,
    scores: np.ndarray,
    golfo: bool,
    *,
    phase_a_costs: Costs | None = None,
    total_rows: int | None = None,
    batch_size: int | None = None,
) -> list[Step]:
    """Solve for whole rows at each depth, then price the five intervals.

    Before rounding, 70% of spend pays joint rows, 5% pays CPL-only
    rows and 24.5% pays plain rows. The remaining 0.5% funds the teacher.
    """
    b = costs
    a = phase_a_costs or b
    if (
        min(a.base, b.base, b.teacher) <= 0
        or min(a.mtp, a.cpl, b.mtp, b.cpl) < 0
        or not len(scores)
    ):
        raise ValueError("Missing or invalid phase prices")
    if batch_size is not None and batch_size < 1:
        raise ValueError("Expected a positive batch size")
    joint_a = a.base + a.mtp + a.cpl
    joint_b = b.base + b.mtp + b.cpl
    cpl = b.base + b.cpl
    ratio = joint_a / joint_b
    price = (0.75 + ratio / 4) / (0.70 / joint_b + 0.05 / cpl + 0.245 / b.base)
    rows = total_rows if total_rows is not None else int(limit / price) // 4 * 4
    if phase_a_costs is not None and rows % 4:
        raise ValueError("Growth requires a multiple of four whole rows")
    schedule = WSDSCooldownSoupAndEMA(golfo)
    while rows >= 20:
        grow = rows // 4 if phase_a_costs is not None else 0
        estimate = rows * price
        offset = grow * (1 - ratio)
        at10 = round(0.10 * estimate / (joint_a if grow else joint_b))
        if grow and not at10 < grow < round(0.25 * estimate / joint_b + offset):
            raise ValueError("Growth must fall between the 10% and 25% cuts")
        # Each span has one student price and ends at a schedule change.
        spans = [(at10, joint_a if grow else joint_b, 10)]
        if grow:
            spans.append((grow, joint_a, 0))
        for pct in (25, 50, 70):
            spans.append((round(pct / 100 * estimate / joint_b + offset), joint_b, pct))
        spans.append((round(spans[-1][0] + 0.05 * estimate / cpl), cpl, 75))
        for pct in (80, 82, 97, 100):
            share = (100 - pct) / 100 - (0.005 if pct < 97 else 0)
            spans.append((rows - round(share * estimate / b.base), b.base, pct))
        batch = batch_size or schedule.batch_size(0.82)
        start, stop = spans[-3][0], spans[-2][0]
        teachers = _teacher_rows(
            start, stop, batch, scores, int(estimate / 200 / b.teacher)
        )
        # Round each checkpoint interval up to the same per-percent price.
        # This covers whole-row rounding without inventing fractional examples.
        unit = 0
        prev = row = subtotal = 0
        for stop, cost, pct in spans:
            subtotal += (stop - row) * cost
            row = stop
            if pct == 97:
                subtotal += sum(teachers.values()) * b.teacher
            if pct in (10, 25, 50, 75, 100):
                width = pct - prev
                unit = max(unit, (subtotal + width - 1) // width)
                prev, subtotal = pct, 0
        unit = max(unit, 2 * sum(teachers.values()) * b.teacher)
        if unit * 100 <= limit:
            break
        if total_rows is not None:
            raise ValueError("Requested rows exceed FLOP budget")
        rows -= max(4, 4 * math.ceil((unit * 100 - limit) / price / 4))
    else:
        raise ValueError("Budget too small for checkpoint schedule")
    steps = []
    row = used = prev = 0
    for stop, cost, pct in spans:
        batch = batch_size or schedule.batch_size((prev + 0.01) / 100)
        while row < stop:
            n = min(batch, stop - row)
            kd = teachers.get(row, 0)
            cut = pct if row + n == stop and pct in (10, 25, 50, 75, 100) else None
            u = max(prev / 100, (used + cost / 2) / (unit * 100))
            if pct:
                u = min(u, math.nextafter(pct / 100, 0))
            used = unit * cut if cut else used + n * cost + kd * b.teacher
            steps.append(Step(row, n, u, used, kd, cut))
            row += n
        if pct:
            prev = pct
    return steps


def config_from_audit(
    report: dict, track: str, microbatch: int, seed: int, uploop_enabled: bool = False
) -> Config:
    """Price all-real expert dispatch separately for each active depth."""
    phase = report[track]["phase_b"]
    if report["context"] != 1000 or not 1 <= microbatch <= 16:
        raise ValueError("Expected the 1000-token audit and microbatch size 1..16")
    # Price the teacher at one third of a training row. MTP gets 2 units and CPL gets 1.
    unit = math.ceil(phase["all_real_fcm_per_token"] * 1000 / 120)
    golfo = track == "golfo"
    budget = 1_200_000_000_000_000_000 if golfo else 300_000_000_000_000_000
    a = report[track]["phase_a"] if uploop_enabled else None
    a_unit = math.ceil(a["all_real_fcm_per_token"] * 1000 / 120) if a else 0
    return Config(
        budget,
        Costs(120 * unit, 2 * unit, unit, 40 * unit),
        math.ceil(phase["target_six_nd_per_token"] / 6),
        microbatch=microbatch,
        golfo=golfo,
        seed=seed,
        uploop_enabled=uploop_enabled,
        phase_a_costs=Costs(120 * a_unit, 2 * a_unit, a_unit, 40 * a_unit)
        if a
        else None,
        phase_a_active_params=math.ceil(a["target_six_nd_per_token"] / 6)
        if a
        else None,
    )
