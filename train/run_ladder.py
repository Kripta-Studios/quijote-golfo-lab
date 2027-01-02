"""Run one Quijote-X ablation with ordered training rows and a fixed FLOP budget."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, nn

    from quijote_x import QuijoteXConfig
    from train.planning import Config
    from train.rows import ParquetRows


class Rung(StrEnum):
    MINI_V2_SOTA = "mini_v2_sota"
    GOLFO_V2_SOTA = "golfo_v2_sota"
    P50M_V2_SOTA_EP2 = "p50m_v2_sota_ep2"
    P30M_V2_SOTA = "p30m_v2_sota"
    P30M_V2_SOTA_M2 = "p30m_v2_sota_m2"
    P30M_V2_SOTA_UPLOOP = "p30m_v2_sota_uploop"
    P30M_M0 = "p30m_m0"
    P30M_M1 = "p30m_m1"
    P30M_M2 = "p30m_m2"
    P30M_M3 = "p30m_m3"
    P30M_M4 = "p30m_m4"
    P50M_WIN_EP2 = "p50m_win_ep2"
    P100K_BASE = "p100k_base"
    P100K_FULL = "p100k_full"
    P100K_NO_HTSS = "p100k_no_htss"
    P100K_NO_CPL = "p100k_no_cpl"
    P100K_NO_BPE = "p100k_no_bpe"
    P100K_NO_EP2DROP = "p100k_no_ep2drop"
    M0 = "m0"
    M1 = "m1"
    M2 = "m2"
    M3 = "m3"
    M4 = "m4"
    GOLFO = "golfo"


# audit_phase(config, length=1000, seed=101), CPU math SDPA.
# (parameters, target_six_nd_per_token, all_real_fcm_per_token)
FULL_V2_AUDITS = {
    Rung.MINI_V2_SOTA: (1_685_295_939, 286_119_115.2, 328_600_743.936),
    Rung.GOLFO_V2_SOTA: (6_545_469_043, 490_181_160.0, 555_368_878.08),
}


RUNGS = tuple(r.value for r in Rung)
VAL_START = 490_000
VAL_ROWS = 2_000


@dataclass(frozen=True)
class Recipe:
    rung: Rung
    train_rows: int
    total_rows: int | None
    bpe: bool
    htss: bool
    cpl: bool
    ep2_dropout: bool
    ppmi: bool
    fm: bool
    distalign: bool
    uploop: bool
    raw_rho: bool = False

    @property
    def local(self) -> bool:
        return self.rung.startswith(("p30m_", "p50m_"))

    @property
    def v2(self) -> bool:
        return "v2_sota" in self.rung

    @property
    def track(self) -> str:
        return "golfo" if self.rung in (Rung.GOLFO, Rung.GOLFO_V2_SOTA) else "mini"

    def models(self) -> tuple[QuijoteXConfig, QuijoteXConfig | None]:
        from quijote_x import QuijoteXConfig as Q

        features = (
            {
                "use_attn_sink": True,
                "partial_rotary_factor": 0.5,
                "rope_theta_swa": 4000.0,
                "clb_mode": "mhc_lite",
                "moe_affinity": "sqrt_softplus",
                "hash_route_layers": 1,
                "engram_v2": True,
                "segmented_attn": True,
            }
            if self.v2
            else {}
        )
        if self.rung in FULL_V2_AUDITS:
            preset = Q.golfo_final if self.track == "golfo" else Q.mini_uniform_18l
            return preset(**features), None
        if self.local:
            if self.uploop:
                return Q.proxy_phase_a_12l(**features), Q.proxy_final_20l(**features)
            return Q.proxy_p100k(
                use_chorus=self.ppmi, use_ultramem=self.ppmi, **features
            ), None
        if self.rung == Rung.GOLFO:
            return Q.golfo_phase_a(), Q.golfo_final()
        if self.uploop:
            return Q.mini_phase_a(), Q.mini_final()
        if self.total_rows:
            return Q.proxy_p100k(), None
        return Q.mini_uniform_18l(use_ultramem=self.ppmi, use_chorus=self.ppmi), None

    def training(self, microbatch: int, seed: int) -> tuple[Config, int]:
        from train.planning import config_from_audit

        upgrades = (
            {
                "bias_freeze_u": 0.92,
                "engram_wd_zero": True,
                "chorus_lr_mult": 3.0,
                "max_emb_row_norm": 3.0,
                "wd_lr_squared": True,
                "fast_ema": True,
                "log_num_zeros": True,
                "ep2_mem_dropout": 0.18 if self.ep2_dropout else 0.0,
            }
            if self.v2
            else {}
        )
        if self.local:
            import torch

            from quijote_x import QuijoteXForCausalLM
            from train.flops import Profile
            from train.planning import Config, Costs

            final_run = self.rung.startswith("p50m_")

            def price(config: QuijoteXConfig) -> tuple[int, Costs, int]:
                with torch.device("meta"):
                    model = QuijoteXForCausalLM(config)
                p = Profile.from_model(model, 1000)
                # The fixed-token repeat run projects 85% real routes. The
                # live counter enforces its hard cap independently.
                pairs = p.max_pairs
                if final_run:
                    hashed = config.hash_route_layers * config.moe_top_k * 1000
                    pairs = hashed + (pairs - hashed) * 85 // 100
                base = p.fixed + p.pair * pairs
                costs = Costs(
                    base,
                    base // 60 if self.htss else 0,
                    base // 120 if self.cpl else 0,
                    base // 3,
                )
                return sum(v.numel() for v in model.parameters()), costs, p.active

            initial, final = self.models()
            count, a, active_a = price(initial)
            _, b, active_b = price(final) if final else (count, a, active_a)
            return Config(
                budget=16_400_000_000_000_000 if final_run else 9_840_000_000_000_000,
                costs=b,
                active_params=active_b,
                microbatch=microbatch,
                seed=seed,
                uploop_enabled=self.uploop,
                phase_a_costs=a if final else None,
                phase_a_active_params=active_a if final else None,
                total_rows=self.total_rows,
                batch_size=48,
                htss=self.htss,
                cpl=self.cpl,
                anti_mem=self.rung == Rung.P50M_WIN_EP2,
                ep2_dropout=self.ep2_dropout,
                **upgrades,
                rung=self.rung.value,
            ), count
        if self.uploop:
            path = (
                Path(__file__).resolve().parents[1]
                / "artifacts/quijote_x/flops_audit_report.json"
            )
            report = json.loads(path.read_text(encoding="utf-8"))
            count = report[self.track]["phase_a"]["parameters"]
        else:
            # Reproduce on CPU with quijote_x.flops_audit.audit_phase(
            #     recipe(rung).models()[0], length=1000, seed=101).
            # The audit forces math SDPA and ungrouped experts. CUDA training
            # uses grouped dispatch. Price every route as a real expert.
            # Fields: parameters, target_six_nd_per_token, all_real_fcm_per_token.
            if self.rung in FULL_V2_AUDITS:
                count, six_nd, price = FULL_V2_AUDITS[self.rung]
            elif self.total_rows:
                count, six_nd, price = 742_305_822, 285_701_299.2, 328_132_263.936
            elif self.rung == Rung.M0:
                count, six_nd, price = 446_196_686, 270_709_555.2, 312_329_895.936
            else:
                count, six_nd, price = 1_623_371_806, 287_274_163.2, 329_705_127.936
            report = {
                "context": 1000,
                self.track: {
                    "phase_b": {
                        "parameters": count,
                        "target_six_nd_per_token": six_nd,
                        "all_real_fcm_per_token": price,
                    }
                },
            }
        cfg = config_from_audit(
            report, self.track, microbatch, seed, uploop_enabled=self.uploop
        )
        costs = replace(
            cfg.costs,
            mtp=cfg.costs.mtp if self.htss else 0,
            cpl=cfg.costs.cpl if self.cpl else 0,
        )
        return replace(
            cfg,
            rung=self.rung.value,
            total_rows=self.total_rows,
            costs=costs,
            htss=self.htss,
            cpl=self.cpl,
            anti_mem=self.distalign,
            ep2_dropout=self.ep2_dropout,
            **upgrades,
        ), count


def recipe(rung: Rung, *, parent: str | None = None, growth: bool = False) -> Recipe:
    """Proxy interventions never load tables or statistics fitted on the validation rows."""
    if "v2_sota" in rung:
        repeat = rung == Rung.P50M_V2_SOTA_EP2
        rows = {
            Rung.MINI_V2_SOTA: 500_000,
            Rung.GOLFO_V2_SOTA: 2_000_000,
            Rung.P50M_V2_SOTA_EP2: 27_300,
        }
        return Recipe(
            rung,
            rows.get(rung, 100_000),
            50_000 if repeat else None,
            bpe=False,
            htss=rung == Rung.P30M_V2_SOTA_M2,
            cpl=False,
            ep2_dropout=rung in rows,
            ppmi=True,
            fm=False,
            distalign=False,
            uploop=rung == Rung.P30M_V2_SOTA_UPLOOP,
        )
    if rung.startswith(("p30m_", "p50m_")):
        repeat = rung == Rung.P50M_WIN_EP2
        up = rung == Rung.P30M_M4 or (repeat and growth)
        base = (parent or "m2") if repeat or up else rung.value[-2:]
        if base not in ("m0", "m1", "m2", "m3") or (up and base not in ("m2", "m3")):
            raise ValueError("Invalid parent recipe")
        return Recipe(
            rung,
            27300 if repeat else 100000,
            50000 if repeat else None,
            bpe=False,
            htss=base in ("m2", "m3"),
            cpl=base in ("m2", "m3"),
            ep2_dropout=repeat,
            ppmi=base != "m0",
            fm=base == "m3",
            distalign=base == "m3",
            uploop=up,
            raw_rho=base == "m3",
        )
    proxy = rung.value.startswith("p100k_")
    base = rung == Rung.P100K_BASE
    joint = rung in (Rung.M2, Rung.M3, Rung.M4, Rung.GOLFO)
    return Recipe(
        rung=rung,
        train_rows=100_000 if proxy else 2_000_000 if rung == Rung.GOLFO else 500_000,
        total_rows=183_000 if proxy else None,
        bpe=rung not in (Rung.P100K_BASE, Rung.P100K_NO_BPE, Rung.M0),
        htss=(not base and rung != Rung.P100K_NO_HTSS) if proxy else joint,
        cpl=(not base and rung != Rung.P100K_NO_CPL) if proxy else joint,
        ep2_dropout=not base and rung != Rung.P100K_NO_EP2DROP,
        ppmi=not proxy and rung != Rung.M0,
        fm=joint,
        distalign=rung in (Rung.M3, Rung.M4, Rung.GOLFO),
        uploop=rung in (Rung.M4, Rung.GOLFO),
    )


def validate_proxy(
    model: nn.Module,
    rows: ParquetRows,
    sizes: Tensor,
    *,
    microbatch: int,
    length: int = 1000,
    count: int = VAL_ROWS,
) -> dict[str, float | int]:
    """Score the same raw LM distribution for every ablation, without side inputs."""
    import torch

    device = next(model.parameters()).device
    sizes = sizes.to(device)
    modes = {module: module.training for module in model.modules()}
    nll = torch.zeros((), dtype=torch.float64, device=device)
    nbytes = torch.zeros((), dtype=torch.long, device=device)
    try:
        model.eval()
        with (
            torch.no_grad(),
            torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ),
        ):
            for i in range(0, count, microbatch):
                data = rows.read(VAL_START + i, min(count - i, microbatch), length)
                ids = torch.as_tensor(data, device=device)
                y = ids[:, 1:]
                logits = model(ids[:, :-1]).logits
                nll += torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1).float(), y.flatten(), reduction="sum"
                )
                nbytes += sizes[y].sum()
                del logits
    finally:
        for module, training in modes.items():
            module.training = training
    return {
        "val_start": VAL_START,
        "val_rows": count,
        "val_nll": float(nll) / (count * length),
        "val_bpb": float(nll) / (math.log(2) * int(nbytes)),
    }


@dataclass(frozen=True)
class Inputs:
    shards: tuple[Path, ...]
    tokenizer: Path
    phase0: Path
    ppmi_path: Path | None
    alignment: Path | None

    @classmethod
    def resolve(cls, spec: Recipe, root: Path) -> Inputs:
        from train.rows import shard_paths

        artifacts = root / "artifacts"
        ppmi = None
        if spec.ppmi:
            relative = (
                Path("artifacts/quijote_x") / f"ppmi_svd_{spec.track}.safetensors"
            )
            if spec.local:
                relative = Path("artifacts/quijote_x/ppmi_svd_proxy100k.safetensors")
            ppmi = root / relative
            for folder in (
                Path(__file__).resolve().parents[1],
                root / "worktrees/wt-quijote-x-arch",
            ):
                if (
                    not spec.local
                    and not ppmi.is_file()
                    and (folder / relative).is_file()
                ):
                    ppmi = folder / relative
        golfo = spec.track == "golfo"
        name = "golfo_2m_distalign.npz" if golfo else "minigolfo_500k_distalign.npz"
        if spec.local:
            name = "proxy_100k_distalign.npz"
        return cls(
            shard_paths(root / "datos/data", golfo),
            root / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json",
            artifacts / "phase0",
            ppmi,
            artifacts / "train" / name if spec.distalign else None,
        )


def run(
    spec: Recipe,
    inputs: Inputs,
    cfg: Config,
    expected_params: int,
    output: Path,
    max_steps: int | None,
    resume: bool,
) -> dict:
    import torch

    from quijote_x.gpu_lock import gpu_lock
    from train.dist_align import Alignment
    from train.reference import PrefixReference, load_dfa
    from train.rows import ParquetRows
    from train.train_quijote import Trainer, byte_lengths, initialize_model

    source = ParquetRows(inputs.shards)
    if len(source) != len(inputs.shards) * 500_000:
        raise ValueError("Expected 500,000 rows per train shard")
    rows = (
        ParquetRows(inputs.shards, limit=spec.train_rows)
        if spec.total_rows or spec.local
        else source
    )
    alignment = (
        Alignment.load(inputs.alignment)
        if inputs.alignment
        else Alignment.neutral(len(rows))
    )
    if spec.local and inputs.alignment:
        if len(alignment) != 100000:
            raise ValueError("Expected 100k proxy fit")
        alignment = alignment.prefix(len(rows))
    if len(alignment) != len(rows):
        raise ValueError("Alignment and training row counts differ")
    dfa = load_dfa(inputs.phase0 / "bpe_product_dfa.safetensors") if spec.bpe else None
    sizes = byte_lengths(inputs.tokenizer)
    counts = rows.unigrams(len(sizes)) if cfg.htss else torch.ones_like(sizes)
    fm = PrefixReference.raw(rows, inputs.phase0) if spec.fm else None
    reference = (
        fm
        if spec.raw_rho
        else PrefixReference.build(rows, alignment)
        if spec.distalign
        else None
    )
    initial, final = spec.models()
    torch.random.default_generator.manual_seed(cfg.seed)
    model = initialize_model(
        initial, inputs.tokenizer, expected_params, None if resume else inputs.ppmi_path
    )

    with gpu_lock(inputs.phase0.parent / "gpu.lock"):
        if cfg.vram_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.vram_fraction)
        torch.cuda.manual_seed(cfg.seed)
        trainer = Trainer(
            model.cuda(),
            rows,
            alignment,
            counts,
            sizes,
            cfg,
            output,
            tokenizer=inputs.tokenizer,
            config_final=final,
            canonical=dfa.cuda().get_valid_mask if dfa is not None else None,
            fm=None if spec.raw_rho else fm,
            reference=reference,
        )
        if spec.total_rows and not spec.local:
            from functools import partial

            count = (
                cfg.microbatch
                if max_steps and max_steps < len(trainer.steps)
                else VAL_ROWS
            )
            trainer.validate = partial(
                validate_proxy,
                rows=source,
                sizes=sizes,
                microbatch=cfg.microbatch,
                count=count,
            )
        if resume:
            trainer.resume()
        return trainer.run(stop_after=max_steps)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", required=True, type=Rung, choices=tuple(Rung))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        help="CervantesLab directory with datos, artifacts and parametro-golfo",
    )
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--microbatch", type=int, choices=range(1, 17), default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Absolute stop step. Partial proxy runs score one validation microbatch.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved plan without loading data, weights, or CUDA",
    )
    from train.train_quijote import runtime_config, runtime_options

    runtime_options(parser)
    parser.add_argument("--parent", choices=("m0", "m1", "m2", "m3"))
    parser.add_argument("--cpl", action=argparse.BooleanOptionalAction)
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--winning-parent", choices=("m0", "m1", "m2", "m3"))
    args = parser.parse_args(argv)
    if args.microbatch > 8 and args.rung not in FULL_V2_AUDITS:
        parser.error("Microbatches above 8 require a full v2 SOTA rung")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    from quijote_x.gpu_lock import find_lab_root

    spec = recipe(args.rung, parent=args.parent, growth=args.growth)
    if args.cpl is not None:
        if args.cpl and not spec.cpl and spec.rung != Rung.P30M_V2_SOTA_M2:
            parser.error("Optional CPL requires the v2 M2 rung")
        spec = replace(spec, cpl=args.cpl)
    if args.winning_parent:
        if (
            spec.rung not in (Rung.M0, Rung.M1, Rung.M2, Rung.M3, Rung.M4)
            or (spec.rung != Rung.M4 and args.winning_parent != spec.rung.value)
            or (spec.rung == Rung.M4 and args.winning_parent not in ("m2", "m3"))
        ):
            parser.error("Winner and parent do not match")
        spec = replace(
            spec,
            bpe=False,
            distalign=args.winning_parent == "m3",
            fm=args.winning_parent == "m3",
            raw_rho=args.winning_parent == "m3",
        )
    inputs = Inputs.resolve(spec, args.root or find_lab_root())
    cfg, count = spec.training(args.microbatch, args.seed)
    cfg = runtime_config(cfg, args)
    if args.dry_run:
        import numpy as np
        import torch

        from quijote_x import QuijoteXForCausalLM
        from train.planning import training_plan

        initial, final = spec.models()
        with torch.device("meta"):
            model = QuijoteXForCausalLM(initial)
            if sum(p.numel() for p in model.parameters()) != count:
                raise ValueError("Initial model differs from its FLOP audit")
            if final is not None:
                model = QuijoteXForCausalLM(final)
            final_params = sum(p.numel() for p in model.parameters())
        steps = training_plan(cfg, np.ones(1))
        planned_rows = steps[-1].start + steps[-1].size
        cuts = {
            f"ck_{s.cut:03d}": {"step": i, "rows": s.start + s.size, "flops": s.end}
            for i, s in enumerate(steps, 1)
            if s.cut
        }

        result = {
            **asdict(spec),
            **asdict(inputs),
            "out": args.out,
            "max_steps": args.max_steps,
            "training": asdict(cfg),
            "planned_rows": planned_rows,
            "planned_steps": len(steps),
            "planned_flops": steps[-1].end,
            "epochs": planned_rows / spec.train_rows,
            "filas_repetidas": max(0, planned_rows - spec.train_rows),
            "growth_row": planned_rows // 4 if spec.uploop else None,
            "checkpoints": cuts,
            "flop_limit": cfg.limit,
            "initial_params": count,
            "final_params": final_params,
            "layers": initial.num_hidden_layers,
            "final_layers": (final or initial).num_hidden_layers,
            "ultramem_slots": initial.mem_slots if initial.use_ultramem else 0,
            "chorus_slots": initial.exact_slots
            + initial.canonical_slots
            + initial.morph_slots
            if initial.use_chorus
            else 0,
            "validation_rows": [VAL_START, VAL_START + VAL_ROWS - 1]
            if spec.total_rows or spec.local
            else None,
        }
    else:
        result = run(spec, inputs, cfg, count, args.out, args.max_steps, args.resume)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
