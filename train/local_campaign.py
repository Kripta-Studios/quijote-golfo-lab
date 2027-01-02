"""Persist the paired scoreboard, decisions and one final reporting-only evaluation."""

import argparse
import json
import os
import shutil
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from quijote_x.gpu_lock import find_lab_root, gpu_lock
from train.eval_val_rows import WEIGHTS, paired
from train.local_smoke import gate

ARMS = (
    "p30m_arm0_baseline",
    "p30m_arm1_m0",
    "p30m_arm2_m1_v3",
    "p30m_arm3_m2",
    "p30m_arm4_m3",
    "p30m_arm5_m4",
    "p50m_win_ep2",
)
NAMES = ("Dense", "M0", "M1 v3", "M2", "M3", "M4", "Winner Ep2")
Record = dict[str, Any]


def read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8"))


def logs(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def decisions(
    scores: list[Record], metrics: list[list[Record]], growth_spike: float | None
) -> Record:
    check_m0 = drop_cpl = False
    checks = {}
    evidence = {}
    parent = "m2"
    winner = None
    if len(scores) > 1:
        last = metrics[1][-1]
        evidence.update(entropy=last["router_norm_H"], dead=last["dead_experts_cnt"])
        checks["G1"] = (
            scores[1]["weighted"] - scores[0]["weighted"] <= -0.015
            and last["dead_experts_cnt"] == 0
            and last["router_norm_H"] >= 0.75
        )
    if len(scores) > 2:
        delta = scores[2]["weighted"] - scores[1]["weighted"]
        checks["G2"] = delta <= -0.006
        check_m0 = -0.006 < delta < 0
    if len(scores) > 3:
        cosines = [
            r["grad_cos_aux_ntp"]
            for r in metrics[3]
            if r["grad_cos_aux_ntp"] is not None
        ]
        evidence["mean_grad_cos"] = statistics.mean(cosines) if cosines else None
        checks["G3"] = (
            bool(cosines)
            and evidence["mean_grad_cos"] >= -0.05
            and scores[3]["weighted"] - scores[2]["weighted"] <= -0.003
        )
        drop_cpl = bool(
            (cosines and evidence["mean_grad_cos"] < -0.05)
            or scores[3]["weighted"] > scores[2]["weighted"]
        )
    if len(scores) > 4:
        changes = [
            scores[4][group][key] - scores[3][group][key]
            for group, key in (
                ("domains", "wiki"),
                ("domains", "gazette"),
                ("languages", "eu"),
            )
        ]
        ess = [r["snis_ess_eu"] for r in metrics[4] if r["snis_ess_eu"] is not None]
        evidence.update(
            wiki_gazette_eu=changes,
            min_eu_ess=min(ess, default=None),
            skips=metrics[4][-1]["skips"],
        )
        checks["G4"] = (
            max(changes) <= -0.010
            and min(ess, default=0) >= 0.15
            and not metrics[4][-1]["skips"]
        )
        if checks["G4"] and scores[4]["weighted"] < scores[3]["weighted"]:
            parent = "m3"
    if len(scores) > 5:
        diff = metrics[5][-1]["growth_diff"]
        evidence.update(growth_diff=diff, loss_spike=growth_spike)
        checks["G5"] = (
            scores[5]["weighted"] - scores[4 if parent == "m3" else 3]["weighted"]
            <= -0.0025
            and diff == 0
            and growth_spike is not None
            and growth_spike <= 0.03
        )
        if checks["G1"]:
            winner = "m0"
            if checks["G2"]:
                winner = "m1"
                if checks["G3"]:
                    winner = "m4" if checks["G5"] else parent
    return {
        "check_m0": check_m0,
        "drop_cpl": drop_cpl,
        "gates": checks,
        "evidence": evidence,
        "parent": parent,
        "winner": winner,
    }


def repeat_checks(cuts: dict[str, float]) -> dict[str, bool]:
    return {
        "epoch_improved": cuts["ck_100"] < cuts["ck_075"],
        "soup_improved": cuts["ck_100"] < cuts["pre_soup"],
    }


def winner_script(results: Record) -> str:
    """Lock the offline recipe using only the local validation decisions."""
    from infra.runpod_launch import plan

    winner = results["winner"]
    parent = results["parent"] if winner == "m4" else winner
    flags = ["--winning-parent", parent, "--anti-mem", "--ep2-dropout"]
    if results["drop_cpl"] and parent == "m3":
        flags.append("--no-cpl")
    if results["evidence"].get("soup_improved") is False:
        flags.append("--no-final-soup")
    command = '--out "$out"'
    script = plan(rung=winner)
    if script.count(command) != 1:
        raise ValueError("Unexpected launch command")
    return script.replace(command, command + " " + " ".join(flags))


def official(root: Path) -> None:
    base = root / "artifacts/train"
    final = base / ARMS[-1]
    result = final / "official.json"
    if result.exists():
        return
    if not read(base / "session7.json")["winner"]:
        raise ValueError("No locked winner")
    for folder in ("ck_050", "ck_075", "ck_100", "pre_soup"):
        read(final / folder / "val_rows.json")
    sys.path.insert(0, str(root / "parametro-golfo/leaderboard"))
    with gpu_lock(root / "artifacts/gpu.lock"):
        import verificar

        checkpoint = final / "ck_100"
        # preparar_modelo replaces tokenizer files. Check its output in isolation
        # and evaluate the unchanged export only if the two tokenizers agree.
        with TemporaryDirectory(dir=final) as scratch:
            prepared = shutil.copytree(checkpoint, Path(scratch) / "ck_100")
            custom = verificar.preparar_modelo(prepared, codigo_revisado=True)
            for name in ("tokenizer.json", "tokenizer_config.json"):
                if read(checkpoint / name) != read(prepared / name):
                    raise ValueError(f"Official tokenizer differs in {name}")
        count = verificar.contar_parametros(checkpoint)
        if not custom or count <= 0:
            raise RuntimeError("Unexpected verifier result")
        output = final / "lm_eval"
        output.mkdir(exist_ok=False)
        # evaluar launches lm_eval from PROYECTO. A short relative path keeps
        # the generated result filename within the Windows path limit.
        model_path = Path(os.path.relpath(checkpoint, verificar.PROYECTO))
        score = verificar.evaluar(model_path, output, con_codigo=True, lote="1")
        result.write_text(
            json.dumps({"elements": count, "official": score}, ensure_ascii=False),
            encoding="utf-8",
        )


def report(root: Path, smoke: Path) -> None:
    base = root / "artifacts/train"
    g0 = read(smoke / "gate.json")
    if not gate(g0):
        raise ValueError("G0 failed")
    old = read(base / "s5-proxy_p100k/proof.json")
    lines = [
        "# Session 7 · Local Phase 1",
        "",
        f"{g0['device']} · PyTorch {g0['torch']} · seed 101 · eager BF16 autocast. Decimal GB.",
        "",
        "| Run | tok/s | allocated GB | reserved GB |",
        "|---|---:|---:|---:|",
        f"| S5 proxy, B=1 | {old['tokens_per_second']:.3f} | {old['peak_allocated_bytes'] / 1e9:.6f} | {old['peak_reserved_bytes'] / 1e9:.6f} |",
        f"| G0 M1, B=48, mb=8 | {g0['tokens_per_s']:.3f} | {g0['peak_allocated'] / 1e9:.6f} | {g0['peak_reserved'] / 1e9:.6f} |",
        "",
        (
            f"G0 passed. The observed ratio is {g0['tokens_per_s'] / old['tokens_per_second']:.3f}× across different batch sizes. "
            f"Skips {g0['skips']}, nonfinite {g0['nonfinite']}, growth difference {g0['growth_diff']}, "
            f"G2 telemetry control {g0['rel_step_bytes']} bytes. CPU EMA and snapshots at u=0.80."
        ),
        "",
        (
            "The first two attempts ran out of CUDA memory on 500 MiB and 250 MiB allocations. "
            "G0 passed after chunking the FP32 log partition, casting the UltraMem norm and offloading FP32 Muon momentum between updates. "
            "The locked CUDA regression checked exact Muon and soup parity and less than 100 MB of extra allocation on a step-100 SGD control. "
            "The separate G2 control used a zero-LR step on all expert weights. The five-step timing includes the first SOAP refresh and one log step."
        ),
        "",
        "CPU preflight used the full-width 1000-token proxies. The streamed forward and backward counter and analytical totals agreed at both depths.",
        "",
        "| Depth | Real expert pairs | FCM | Analytical |",
        "|---|---:|---:|---:|",
        *[
            f"| {depth} | {r['real_pairs']} | {r['measured']} | {r['analytical']} |"
            for depth, r in read(base / "s7-flops.json").items()
        ],
        "",
        "## M1 stability intervention",
        "",
        (
            "The original run skipped steps 384–421 consecutively. Its last saved state was step 337, "
            "loss 5.979159, one skip. The logs remain in p30m_arm2_m1. The run is excluded from selection. "
            "M1 v2 and v3 both restart at row zero with seed 101. The original M0 predates the optimizer fixes, "
            "so G2 measures the combined effect of the optimizer and architecture changes."
        ),
        "",
        (
            "Ten of 222 SOAP matrices saturated the old condition estimate at 1e12. "
            "The tied embedding had RMS 7.028 and its normalized AdEMAMix slow component had RMS 26.48 "
            "and maximum magnitude 1352.63. CPU FP32 probes on training rows 15999 and 18303 gave "
            "LM-head logit RMS 352.30 and 355.97 versus 0.111 and 0.135 for the bilinear branch. "
            "Chorus RMS was 0.019–0.023, layer 2 UltraMem output RMS was 1.89–1.90. "
            "RowAdam rates were 0.0015 for Chorus, 0.002 for keys and 0.004 for values. "
            "The checkpoint cannot isolate the effect of the later step 382 refresh."
        ),
        "",
        (
            "In M1 v2 all groups clipped at 1.0 except the router at 0.5. SOAP uses a trace ridge, "
            "a variance floor and a per-matrix RMS bound. AdEMAMix bounds slow momentum by recent RMS. "
            "After two finite skips, further spikes use a 0.25 norm limit and quarter learning rate. "
            "Nonfinite batches always skip. Step logs retain the recovery flag and pre-clip norms are logged at metric intervals."
        ),
        "",
        (
            "M1 v2 scored 1.8648969 weighted BPB. Against M0 its delta was +105.5925 mBPB, "
            "95% CI [97.7538, 112.2998], P(Δ>0) 1.0000, excluding five +111.4774. "
            "It skipped steps 441 and 442, recovered on 443 and ended with 87 unused experts. "
            "The v2 checkpoint and scores remain in p30m_arm2_m1_v2."
        ),
        "",
        (
            "M1 v3 trains on unmasked logits. AdamW separates embeddings, decayed dense weights, "
            "normalization and bias parameters, and CLB gains. Each group clips independently at 1.0, "
            "except SOAP at 5.0 and router at 0.5. The emergency limit remains 0.25."
        ),
        "",
        "## Fixed validation",
        "",
        (
            "Rows 490000–491999, 1000 targets each. ByteLevel payload bytes exclude BOS and EOS. "
            "The longest segment labels each row. Language weights are ES 40%, CA/GL/EU 20% each. "
            "The proxy statistics use only rows 0–99999. The final stream wraps after 27300 rows."
        ),
        "",
        "| Arm | Tokens | Charged FLOPs | Routed FLOPs | tok/s | Peak GB | Weighted BPB | Pooled BPB | Skips |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scores, metrics, comparisons = [], [], {}
    spike = None
    m1_evidence: Record = {}
    for i, arm in enumerate(ARMS):
        folder = base / arm
        val = folder / "ck_100/val_rows.json"
        if not val.exists():
            break
        score = read(val)
        summary = read(folder / "resumen.json")
        log = logs(folder / "metrics.jsonl")
        timing = logs(folder / "speed.jsonl") if i else log
        if i == 5:
            j = next(
                j for j, r in enumerate(timing) if r["rows"] * 4000 == summary["tokens"]
            )
            spike = timing[j + 1]["loss"] - timing[j]["loss"]
        speed = summary["tokens"] / sum(
            r["batch"] * 1000 / r["tokens_per_s"] for r in timing
        )
        routed = summary.get("flops_ext_audit_cum", "—")
        if i == 2:
            by_step = {r["step"]: r for r in timing}
            check = by_step[100]["peak_allocated"] - by_step[99]["peak_allocated"]
            m1_evidence = {
                "m1_step200": {
                    key: r[key]
                    for r in log
                    if r["step"] == 200
                    for key in (
                        "loss",
                        "skips",
                        "dead_experts_cnt",
                        "router_norm_H",
                        "param_abs_max",
                    )
                },
                "m1_step100_peak_increase_bytes": check,
                "m1_emergency_steps": [r["step"] for r in timing if r.get("emergency")],
                "m1_skipped_steps": log[-1]["skipped_steps"],
                "m1_nonfinite": summary["nonfinite"],
                "m1_max_soap_cond": max(r["soap_cond"] for r in timing),
                "m1_final_dead_experts": log[-1]["dead_experts_cnt"],
                "m1_final_router_entropy": log[-1]["router_norm_H"],
                "m1_worse_rows": sum(
                    a["bits"] > b["bits"]
                    for a, b in zip(
                        score["documents"], scores[1]["documents"], strict=True
                    )
                ),
            }
        lines.append(
            f"| {NAMES[i]} | {summary['tokens']} | {summary['flops']} | {routed} | {speed:.2f} | {max(r['peak_reserved'] for r in timing) / 1e9:.4f} | {score['weighted']:.7f} | {score['unweighted']:.7f} | {summary['skips']} |"
        )
        for j, other in enumerate(scores):
            comparisons[f"{NAMES[i]} vs {NAMES[j]}"] = paired(
                score["documents"], other["documents"]
            )
        scores.append(score)
        metrics.append(log)
    results = decisions(scores, metrics, spike)
    control = base / "p30m_arm1_m0_v2/ck_100/val_rows.json"
    if results["check_m0"] and control.exists():
        anchor = read(control)
        pair = paired(scores[2]["documents"], anchor["documents"])
        comparisons["M1 v3 vs M0 v2"] = pair
        results["gates"]["G2"] = pair["delta"] <= -0.006
        results["check_m0"] = False
        results["evidence"]["m0_v2_weighted"] = anchor["weighted"]
        if len(scores) > 5:
            results["winner"] = decisions(
                [scores[0], anchor, *scores[2:]], metrics, spike
            )["winner"]
        lines.extend(
            [
                "",
                f"The original G2 comparison was within 6 mBPB. G2 now uses the AdamW M0 v2 control ({anchor['weighted']:.7f} weighted BPB).",
            ]
        )
    results["evidence"].update(m1_evidence)
    if len(scores) == len(ARMS):
        final = base / ARMS[-1]
        cut_scores = {
            key: read(final / key / "val_rows.json")
            for key in ("ck_050", "ck_075", "pre_soup", "ck_100")
        }
        cuts = {key: s["weighted"] for key, s in cut_scores.items()}
        for key in ("ck_075", "pre_soup"):
            comparisons[f"ck_100 vs {key}"] = paired(
                cut_scores["ck_100"]["documents"], cut_scores[key]["documents"]
            )
        checks = repeat_checks(cuts)
        results["evidence"].update(cuts=cuts, **checks)
        results["gates"]["G7"] = all(checks.values())
    lines += [
        "",
        (
            "Logical FLOPs exclude checkpoint replay. The dense charge is 6ND. "
            "The 9.84e15 and 1.64e16 budgets are ceilings. Whole-row charges and actual routed costs differ. "
            "The proxy plan reserves all-real routes and auxiliary costs. The 50M plan projects 85% real routes. "
            "The 50M run uses more compute than the six selection arms. The intervals measure paired row uncertainty for seed 101."
        ),
        "",
        "## Paired comparisons",
        "",
        "Candidate minus reference, in mBPB. 5000 stratified paired resamples, seed 101. Trim removes the five largest absolute leave-one-out influences.",
        "",
        "| Pair | Δ | 95% CI | P(Δ>0) | Excluir top 5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, p in comparisons.items():
        low, high = p["ci95"]
        lines.append(
            f"| {name} | {1000 * p['delta']:.4f} | [{1000 * low:.4f}, {1000 * high:.4f}] | {p['p_gt_zero']:.4f} | {1000 * p['exclude_top_5']:.4f} |"
        )
    lines += [
        "",
        "## Validation breakdown",
        "",
        "| Arm | Bytes | ES | CA | GL | EU | Web | Wiki | Gazette |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, score in enumerate(scores):
        fields = [*score["languages"].values(), *score["domains"].values()]
        lines.append(
            f"| {NAMES[i]} | {score['bytes']} | "
            + " | ".join("—" if x is None else f"{x:.6f}" for x in fields)
            + " |"
        )
    if scores:
        lines.append(
            f"\nGazette has {sum(d['domain'] == 'gazette' for d in scores[0]['documents'])} packed rows. Treat this subset as exploratory."
        )
    lines.extend(["", "## Decisions", ""])
    if len(scores) == 3 and not results["gates"]["G2"]:
        lines += [
            (
                f"**G2 below threshold.** Compared with original M0, M1 v3 was worse on {m1_evidence['m1_worse_rows']} of 2000 paired rows. "
                "The required improvement was 6 mBPB. No later arm, official evaluation or winner launch has run."
            ),
            "",
            (
                "The 9.84e15 limit is a ceiling. Whole-row charges and actual routed FLOPs differ, as shown above. "
                "The original M0 comparison does not isolate the effect of UltraMem and Chorus."
            ),
            "",
        ]
    if results["drop_cpl"]:
        lines += [
            "M3 omits CPL and its weak regularizer because the joint auxiliary arm regressed or its gradient cosine fell below −0.05. G3 alone cannot isolate CPL from HTSS.",
            "",
        ]
    if len(scores) >= 5:
        wiki, gazette, eu = results["evidence"]["wiki_gazette_eu"]
        changes = f"M3 versus M2 changed Wiki by {wiki * 1000:+.2f}, Gazette by {gazette * 1000:+.2f} and EU by {eu * 1000:+.2f} mBPB."
        if results["drop_cpl"]:
            changes += (
                " This comparison also changes the auxiliary loss because M3 drops CPL."
            )
        lines += [changes, ""]
    if len(scores) >= 6:
        parent = results["parent"].upper()
        delta = comparisons[f"M4 vs {parent}"]["delta"]
        lines += [
            (
                f"M4 inherited {parent}. Growth produced a maximum logit difference of {results['evidence']['growth_diff']:.6g}. "
                f"The adjacent loss change was {spike:+.5f} nats. The validation delta against {parent} was {1000 * delta:+.4f} mBPB."
            ),
            "",
        ]
    if len(scores) == len(ARMS):
        lines += [
            "### Epoch two and final averaging",
            "",
            "| Export | Weighted BPB |",
            "|---|---:|",
            *[f"| {k} | {v:.7f} |" for k, v in cuts.items()],
            "",
            (
                f"The change from ck_075 to ck_100 was {1000 * (cuts['ck_100'] - cuts['ck_075']):+.4f} mBPB. "
                f"Final averaging alone changed BPB by {1000 * (cuts['ck_100'] - cuts['pre_soup']):+.4f} mBPB. "
                "This run tests the epoch-two trajectory. It cannot isolate AntiMem or dropout without a matched control."
            ),
            "",
        ]
        if (final / "official.json").exists():
            results["verification"] = read(final / "official.json")
            verification = results["verification"]
            official_scores = verification["official"]
            aggregate = sum(w * official_scores[k] for k, w in WEIGHTS.items())
            lines += [
                "### Official evaluation",
                "",
                (
                    "The only spanislm_bpb_heldout run used p50m_win_ep2/ck_100 after selection. "
                    "The official tokenizer matched the exported tokenizer. "
                    f"verificar.preparar_modelo passed and verificar.contar_parametros counted {verification['elements']:,} stored elements. "
                    "The weighted column applies the same language weights as the validation table."
                ),
                "",
                "| ES | CA | GL | EU | Weighted BPB |",
                "|---:|---:|---:|---:|---:|",
                "| "
                + " | ".join(
                    f"{official_scores[k]:.7f}" for k in ("es", "ca", "gl", "eu")
                )
                + f" | {aggregate:.7f} |",
                "",
                "### Go and kill decisions",
                "",
            ]
    for key, label in zip(
        ("G1", "G2", "G3", "G4", "G5", "G7"),
        (
            "M0",
            "UltraMem + Chorus",
            "HTSS + CPL",
            "DistAlign + FM-RHO",
            "UpLoop",
            "AntiMem + soup validation",
        ),
        strict=True,
    ):
        ok = results["gates"].get(key)
        lines.append(
            f"- {key} {label} · "
            + ("pending" if ok is None else "GO" if ok else "KILL")
        )
    lines += [
        "",
        "G3 uses mean logged auxiliary cosine. G4 requires all three deltas and minimum logged EU ESS. G5 compares adjacent losses across growth and BPB against the selected parent.",
        "",
        "<details><summary>Gate measurements and verification</summary>",
        "",
        "~~~json",
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False),
        "~~~",
        "",
        "</details>",
    ]
    if results["winner"]:
        winner = results["winner"]
        script = winner_script(results)
        package = root / "artifacts/runpod"
        (package / "launch_winner.sh").write_bytes(script.encode())
        manifest = package / "volume-mini.txt"
        entries = manifest.read_text().splitlines()
        if "artifacts/runpod/launch_winner.sh" not in entries:
            entries.append("artifacts/runpod/launch_winner.sh")
            manifest.write_bytes(("\n".join(entries) + "\n").encode())
        lines += [
            "",
            f"Selected {winner} for the repeat run. The offline Minigolfo launch plan is in artifacts/runpod/launch_winner.sh.",
        ]
        if results["evidence"].get("soup_improved") is False:
            lines += [
                "",
                "The offline plan sets --no-final-soup to retain the final model before averaging. It preserves the EMA teacher and epoch-two settings. No pod was rented.",
            ]
    results["pairs"] = comparisons
    (base / "session7.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    Path("SESSION7_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--official", action="store_true")
    args = parser.parse_args()
    lab = find_lab_root()
    if args.official:
        official(lab)
    report(lab, args.smoke)
