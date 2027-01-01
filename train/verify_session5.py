"""Reproduce one Session 5 CUDA proof. Use a fresh --out directory per case."""

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from quijote_x.config import QuijoteXConfig
from quijote_x.gpu_lock import find_lab_root, gpu_lock
from quijote_x.modeling_quijote_x import QuijoteXForCausalLM
from train.dist_align import Alignment
from train.reference import PrefixReference, load_dfa
from train.train_quijote import Config, Costs, ParquetRows, Trainer, byte_lengths


def _evaluate(output: Path, rows: ParquetRows, device: str) -> dict:
    """Run the actual HF backend offline on two unseen train rows."""
    tokenizer = Tokenizer.from_file(str(output / "ck_100/tokenizer.json"))
    task = "quijote_train_smoke"
    with TemporaryDirectory(dir=output) as temp:
        directory = Path(temp)
        data = directory / "train.jsonl"
        with data.open("w", encoding="utf-8") as file:
            for ids in rows.read(490_000, 2, 1000):
                file.write(json.dumps({"text": tokenizer.decode(ids.tolist())}) + "\n")
        spec = {
            "task": task,
            "dataset_path": "json",
            "dataset_kwargs": {"data_files": {"test": data.resolve().as_posix()}},
            "test_split": "test",
            "output_type": "loglikelihood_rolling",
            "doc_to_text": "",
            "doc_to_target": "{{text}}",
            "metric_list": [{"metric": "bits_per_byte"}],
        }
        (directory / "task.yaml").write_text(json.dumps(spec), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lm_eval",
                "run",
                "--model",
                "hf",
                "--model_args",
                "pretrained=./ck_100,trust_remote_code=True,dtype=auto",
                "--include_path",
                directory.name,
                "--tasks",
                task,
                "--limit",
                "2",
                "--batch_size",
                "1",
                "--device",
                device,
                "--output_path",
                f"{directory.name}/results",
            ],
            cwd=output,
            env=dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                PYTHONUTF8="1",
                HF_MODULES_CACHE=str(directory.resolve() / "modules"),
            ),
            check=True,
        )
        (report,) = directory.rglob("results_*.json")
        raw = report.read_text(encoding="utf-8")
    result = json.loads(raw)
    samples = result["n-samples"][task]["effective"]
    bpb = result["results"][task]["bits_per_byte,none"]
    if samples != 2 or not math.isfinite(bpb):
        raise ValueError("lm_eval did not score both examples")
    (output / "lm_eval.json").write_text(raw, encoding="utf-8")
    return {"samples": samples, "bits_per_byte": bpb}


def _config(case: str, length: int) -> Config:
    # Conservative smoke charges. 6ND uses the target routing counts from
    # flops_audit at each preset, including the 16k vocabulary in tiny_smoke.
    if case == "tiny":
        return Config(
            budget=2_000_000_000 * length,
            costs=Costs(
                7_500_000 * length,
                300_000 * length,
                100_000 * length,
                2_500_000 * length,
            ),
            active_params=861_909,
            length=length,
            microbatch=1,
            batch_size=1,
            total_rows=200,
            log_every=25,
            uploop_enabled=True,
            phase_a_costs=Costs(
                6_000_000 * length,
                300_000 * length,
                100_000 * length,
                2_000_000 * length,
            ),
            phase_a_active_params=788_168,
        )
    return Config(
        budget=500_000_000_000 * length,
        costs=Costs(
            420_000_000 * length,
            7_000_000 * length,
            3_500_000 * length,
            140_000_000 * length,
        ),
        active_params=47_616_884 if case == "proxy_p100k" else 35_455_016,
        length=length,
        microbatch=1,
        batch_size=1,
        total_rows=1000,
    )


def _run(args: argparse.Namespace, lab: Path, rows: ParquetRows) -> dict:
    tiny = args.case == "tiny"
    cfg = _config(args.case, args.length)
    tokenizer = lab / "parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
    if tiny:
        # Twenty five-row blocks exercise real prefix and OOF traffic. The
        # step-100 reload starts epoch two at the first row of the same stream.
        rows = ParquetRows(lab / "datos/data/train-00000-of-00004.parquet", limit=100)
    sizes = byte_lengths(tokenizer)
    counts = rows.unigrams(len(sizes))
    alignment = Alignment.load(lab / "artifacts/train/minigolfo_500k_distalign.npz")
    if tiny:
        alignment = alignment.prefix(len(rows))
    phase0 = lab / "artifacts/phase0"
    dfa = load_dfa(phase0 / "bpe_product_dfa.safetensors")
    fm = PrefixReference.raw(rows, phase0) if tiny else None
    reference = PrefixReference.build(rows, alignment) if tiny else None
    report = {
        "train_rows": len(rows),
        "case": args.case,
        "torch": str(torch.__version__),
        "length": args.length,
        "seed": cfg.seed,
        "batch": 1,
    }
    if fm:
        # Block zero backs off to neural probabilities. Exercise nonempty
        # prefix and OOF views separately, without changing training order.
        ids = torch.from_numpy(rows.read(fm.span, 1, 16))
        uniform = torch.zeros(1, 16, len(sizes))
        for offset, view in [(fm.span, "prefix"), (len(rows) + fm.span, "oof")]:
            loss = fm.mix(offset, ids[:, :-1], ids[:, 1:], uniform)
            assert torch.isfinite(loss).all() and loss.std() > 0
            report[f"fm_{view}_nll"] = float(loss.mean())

    def create() -> Trainer:
        if tiny:
            initial, final = (
                QuijoteXConfig.tiny_smoke(
                    phase_a=a, vocab_size=len(sizes), use_grouped_mm=True
                )
                for a in (True, False)
            )
        else:
            initial = (
                QuijoteXConfig.proxy_p100k()
                if args.case == "proxy_p100k"
                else QuijoteXConfig.mini_phase_a()
            )
            final = None
        model = QuijoteXForCausalLM(initial, tokenizer_path=tokenizer)
        groups = model.get_optimizer_param_groups()
        for tag in ("G4b", "G4c", "G2") if args.bf16_experts else ("G4b", "G4c"):
            for p in groups[tag]:
                p.data = p.data.bfloat16()
        return Trainer(
            model.cuda(),
            rows,
            alignment,
            counts,
            sizes,
            cfg,
            args.out,
            tokenizer=tokenizer,
            canonical=dfa.cuda().get_valid_mask,
            fm=fm,
            reference=reference,
            config_final=final,
        )

    print(f"{args.case} ready for shared GPU", flush=True)
    with gpu_lock(lab / "artifacts/gpu.lock"):
        torch.manual_seed(cfg.seed)
        report.update(
            gpu=torch.cuda.get_device_name(),
            free_start_bytes=torch.cuda.mem_get_info()[0],
            bf16_experts=args.bf16_experts,
        )
        trainer = create()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if tiny:
            trainer.run(50, save_on_stop=False)
            assert len(trainer.net.model.layers) == 20 and trainer.growth_diff == 0
            report.update(growth_step=trainer.index, max_abs_diff=trainer.growth_diff)
            trainer.run(100)
            restored = create()
            restored.resume()
            assert restored.index == 100 and restored.history == trainer.history
            current = restored.net.state_dict()
            for name, value in trainer.net.state_dict().items():
                assert torch.equal(current[name], value), name
            trainer = restored
            del restored, current, value
            report["resume_step"] = trainer.index
            summary = trainer.run()
            assert summary["filas_repetidas"] == 100 and summary["parcial"]
            assert summary["kd_flops"] <= summary["kd_reserve"]
        else:
            summary = trainer.run(20, save_on_stop=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        report.update(
            summary,
            seconds=elapsed,
            tokens_per_second=summary["tokens"] / elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            losses=trainer.history,
            optimizers=[type(opt).__name__ for opt in trainer.opts.values()],
        )
        assert trainer.index == (200 if tiny else 20) and not trainer.nonfinite
        updated = {
            p
            for opt in trainer.opts.values()
            for p, state in opt.state.items()
            if state
        }
        groups = trainer.net.model.get_optimizer_param_groups()
        report["updated_tensors"] = {
            name: sum(p in updated for p in params) for name, params in groups.items()
        }
        assert len(groups) == 7 and all(report["updated_tensors"].values())
        log = trainer.log
        del updated, groups, trainer
        dfa.cpu()
        gc.collect()
        torch.cuda.empty_cache()
    if tiny:
        lines = [json.loads(line) for line in log.read_text().splitlines()]
        assert any(
            line["components"][1] > 0 and line["components"][2] > 0 for line in lines
        )
        state = load_file(args.out / "ck_100/model.safetensors")
        assert state["emb.weight"].dtype == torch.bfloat16
        assert all(torch.isfinite(t).all() for t in state.values())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("tiny", "proxy_p100k", "mini_phase_a", "eval"), required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=1000)
    parser.add_argument("--bf16-experts", action="store_true")
    args = parser.parse_args()
    lab = find_lab_root()
    rows = ParquetRows(lab / "datos/data/train-00000-of-00004.parquet")
    path = args.out / "proof.json"
    if args.case != "eval":
        result = _run(args, lab, rows)
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(json.dumps(result, indent=2), flush=True)
    if args.case in ("tiny", "eval"):
        with gpu_lock(lab / "artifacts/gpu.lock"):
            print(_evaluate(args.out, rows, "cuda"))


if __name__ == "__main__":
    main()
