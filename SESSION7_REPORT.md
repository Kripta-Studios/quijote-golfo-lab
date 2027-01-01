# Session 7 · Local Phase 1

NVIDIA GeForce RTX 5070 Ti Laptop GPU · PyTorch 2.11.0+cu128 · seed 101 · eager BF16 autocast. Decimal GB.

| Run | tok/s | allocated GB | reserved GB |
|---|---:|---:|---:|
| S5 proxy, B=1 | 443.829 | 8.501714 | 10.166993 |
| G0 M1, B=48, mb=8 | 4084.151 | 9.053758 | 9.808380 |

G0 passed. The observed ratio is 9.202× across different batch sizes. Skips 0, nonfinite 0, growth difference 0.0, G2 telemetry control 0 bytes. CPU EMA and snapshots at u=0.80.

The first two attempts ran out of CUDA memory on 500 MiB and 250 MiB allocations. G0 passed after chunking the FP32 log partition, casting the UltraMem norm and offloading FP32 Muon momentum between updates. The locked CUDA regression checked exact Muon and soup parity and less than 100 MB of extra allocation on a step-100 SGD control. The separate G2 control used a zero-LR step on all expert weights. The five-step timing includes the first SOAP refresh and one log step.

CPU preflight used the full-width 1000-token proxies. The streamed forward and backward counter and analytical totals agreed at both depths.

| Depth | Real expert pairs | FCM | Analytical |
|---|---:|---:|---:|
| 12 | 74107 | 236052897792 | 236052897792 |
| 20 | 134064 | 350158184448 | 350158184448 |

## M1 stability intervention

The original run skipped steps 384–421 consecutively. Its last saved state was step 337, loss 5.979159, one skip. It remains in p30m_arm2_m1 and is excluded from selection. M1 restarts at row zero with seed 101 in p30m_arm2_m1_v2. M0 predates the optimizer fixes, so G2 measures the combined effect of the optimizer and architecture changes.

Ten of 222 SOAP matrices saturated the old condition estimate at 1e12. The tied embedding had RMS 7.028 and its normalized AdEMAMix slow component had RMS 26.48 and maximum magnitude 1352.63. CPU FP32 probes on training rows 15999 and 18303 gave LM-head logit RMS 352.30 and 355.97 versus 0.111 and 0.135 for the bilinear branch. Chorus RMS was 0.019–0.023, layer 2 UltraMem output RMS was 1.89–1.90. RowAdam rates were 0.0015 for Chorus, 0.002 for keys and 0.004 for values. The checkpoint cannot isolate the effect of the later step 382 refresh.

From M1 v2 onward all groups clip at 1.0 except the router at 0.5. SOAP uses a trace ridge, a variance floor and a per-matrix RMS bound. AdEMAMix bounds slow momentum by recent RMS. After two finite skips, further spikes use a 0.25 norm limit and quarter learning rate. Nonfinite batches always skip. Step logs retain the recovery flag and pre-clip norms are logged at metric intervals.

## Fixed validation

Rows 490000–491999, 1000 targets each. ByteLevel payload bytes exclude BOS and EOS. The longest segment labels each row. Language weights are ES 40%, CA/GL/EU 20% each. The proxy statistics use only rows 0–99999. The final stream wraps after 27300 rows.

| Arm | Tokens | Charged FLOPs | Routed FLOPs | tok/s | Peak GB | Weighted BPB | Pooled BPB | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 16796000 | 9839658995712000 | — | 35128.42 | 7.1177 | 2.5697114 | 2.3920117 | 0 |
| M0 | 31344000 | 9839641041567800 | 9526999683104768 | 5125.49 | 9.8860 | 1.7593044 | 1.6782989 | 3 |
| M1 | 29832000 | 9838717801857100 | 9457328469835776 | 4314.79 | 10.1754 | 1.8648969 | 1.7674929 | 2 |

Logical FLOPs exclude checkpoint replay. The dense charge is 6ND. The proxy plan reserves all-real routes and auxiliary costs. The 50M plan projects 85% real routes.

## Paired comparisons

Candidate minus reference, in mBPB. 5000 stratified paired resamples, seed 101. Trim removes the five largest absolute leave-one-out influences.

| Pair | Δ | 95% CI | P(Δ>0) | Excluir top 5 |
|---|---:|---:|---:|---:|
| M0 vs Dense | -810.4070 | [-821.3470, -799.8234] | 0.0000 | -814.8754 |
| M1 vs Dense | -704.8145 | [-712.6117, -697.3860] | 0.0000 | -701.9299 |
| M1 vs M0 | 105.5925 | [97.7538, 112.2998] | 1.0000 | 111.4774 |

## Validation breakdown

| Arm | Bytes | ES | CA | GL | EU | Web | Wiki | Gazette |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 7988284 | 2.250930 | 2.877947 | 2.645880 | 2.822869 | 2.377825 | 2.453358 | 2.399888 |
| M0 | 7988284 | 1.613722 | 1.856676 | 1.800968 | 1.911433 | 1.679000 | 1.677166 | 1.631290 |
| M1 | 7988284 | 1.689882 | 1.983000 | 1.912245 | 2.049475 | 1.766053 | 1.774155 | 1.757634 |

Gazette has 15 packed rows. Treat this subset as exploratory.

## Decisions

**Paused at G2.** M1 v2 was worse on 1986 of 2000 paired rows. The required improvement was 6 mBPB. No later arm, official evaluation or winner launch has run.

M1 v2 crossed the original failure window with no skips. Steps 441 and 442 skipped finite spikes. Step 443 used the emergency update and step 444 restored the scheduled rate. The final reporting window had 87 unused experts, so router utilization still warrants investigation.

The 9.84e15 limit is a ceiling. Whole-row charges and actual routed FLOPs differ, as shown above. The original M0 comparison does not isolate the effect of UltraMem, Chorus and DFA.

- G1 M0 · GO
- G2 UltraMem + Chorus + DFA · KILL
- G3 HTSS + CPL · pending
- G4 DistAlign + FM-RHO · pending
- G5 UpLoop · pending
- G7 AntiMem + soup validation · pending

G3 uses mean logged auxiliary cosine. G4 requires all three deltas and minimum logged EU ESS. G5 compares adjacent losses across growth and BPB against the selected parent.

~~~json
{
  "gates": {
    "G1": true,
    "G2": false
  },
  "evidence": {
    "entropy": 0.9827783223943263,
    "dead": 0,
    "m1_step100_peak_increase_bytes": 0,
    "m1_emergency_steps": [
      443
    ],
    "m1_skipped_steps": [
      441,
      442
    ],
    "m1_nonfinite": 0,
    "m1_max_soap_cond": 202278.5625,
    "m1_final_dead_experts": 87,
    "m1_final_router_entropy": 0.8892534341260584,
    "m1_worse_rows": 1986
  },
  "parent": "m2",
  "winner": null
}
~~~
