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

    @property
    def track(self) -> str:
        return "golfo" if self.rung == Rung.GOLFO else "mini"

    def models(self) -> tuple[QuijoteXConfig, QuijoteXConfig | None]:
        from quijote_x import QuijoteXConfig as Q

        if self.rung == Rung.GOLFO:
            return Q.golfo_phase_a(), Q.golfo_final()
        if self.uploop:
            return Q.mini_phase_a(), Q.mini_final()
        if self.total_rows:
            return Q.proxy_p100k(), None
        return Q.mini_uniform_18l(use_ultramem=self.ppmi, use_chorus=self.ppmi), None

    def training(self, microbatch: int, seed: int) -> tuple[Config, int]:
        from train.planning import config_from_audit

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
            if self.total_rows:
                count, six_nd, price = 742_305_822, 285_701_299.2, 328_132_263.936
            elif self.rung == Rung.M0:
                count, six_nd, price = 446_196_686, 270_709_555.2, 312_329_895.936
            else:
                count, six_nd, price = 1_623_371_806, 287_274_163.2, 329_705_127.936
            report = {
                "context": 1000,
                "mini": {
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
        ), count


def recipe(rung: Rung) -> Recipe:
    """Proxy interventions never load tables or statistics fitted on the validation rows."""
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
            ppmi = root / relative
            for folder in (
                Path(__file__).resolve().parents[1],
                root / "worktrees/wt-quijote-x-arch",
            ):
                if not ppmi.is_file() and (folder / relative).is_file():
                    ppmi = folder / relative
        golfo = spec.rung == Rung.GOLFO
        name = "golfo_2m_distalign.npz" if golfo else "minigolfo_500k_distalign.npz"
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
        ParquetRows(inputs.shards, limit=spec.train_rows) if spec.total_rows else source
    )
    alignment = (
        Alignment.load(inputs.alignment)
        if inputs.alignment
        else Alignment.neutral(len(rows))
    )
    if len(alignment) != len(rows):
        raise ValueError("Alignment and training row counts differ")
    dfa = load_dfa(inputs.phase0 / "bpe_product_dfa.safetensors") if spec.bpe else None
    sizes = byte_lengths(inputs.tokenizer)
    counts = rows.unigrams(len(sizes)) if cfg.htss else torch.ones_like(sizes)
    fm = PrefixReference.raw(rows, inputs.phase0) if spec.fm else None
    reference = PrefixReference.build(rows, alignment) if spec.distalign else None
    initial, final = spec.models()
    torch.random.default_generator.manual_seed(cfg.seed)
    model = initialize_model(
        initial, inputs.tokenizer, expected_params, None if resume else inputs.ppmi_path
    )

    with gpu_lock(inputs.phase0.parent / "gpu.lock"):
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
            fm=fm,
            reference=reference,
        )
        if spec.total_rows:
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
    parser.add_argument("--microbatch", type=int, choices=range(1, 9), default=1)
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
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    from quijote_x.gpu_lock import find_lab_root

    spec = recipe(args.rung)
    inputs = Inputs.resolve(spec, args.root or find_lab_root())
    cfg, count = spec.training(args.microbatch, args.seed)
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
            if spec.total_rows
            else None,
        }
    else:
        result = run(spec, inputs, cfg, count, args.out, args.max_steps, args.resume)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
