# Session 7 · Local Phase 1

NVIDIA GeForce RTX 5070 Ti Laptop GPU · PyTorch 2.11.0+cu128 · seed 101 · eager BF16 autocast. Decimal GB.

| Run | tok/s | allocated GB | reserved GB |
|---|---:|---:|---:|
| S5 proxy, B=1 | 443.829 | 8.501714 | 10.166993 |
| G0 M1, B=48, mb=8 | 4122.515 | 8.943596 | 9.714008 |

G0 passed. The observed ratio is 9.289× across different batch sizes. Skips 0, nonfinite 0, growth difference 0.0, G2 telemetry control 0 bytes. CPU EMA and snapshots at u=0.80.

The first two attempts ran out of CUDA memory on 500 MiB and 250 MiB allocations. G0 passed after chunking the FP32 log partition, casting the UltraMem norm and offloading FP32 Muon momentum between updates. The locked CUDA regression checked exact Muon and soup parity and less than 100 MB of extra allocation on a step-100 SGD control. The separate G2 control used a zero-LR step on all expert weights. The five-step timing includes the first SOAP refresh and one log step.

CPU preflight used the full-width 1000-token proxies. The streamed forward and backward counter and analytical totals agreed at both depths.

| Depth | Real expert pairs | FCM | Analytical |
|---|---:|---:|---:|
| 12 | 74107 | 236052897792 | 236052897792 |
| 20 | 134064 | 350158184448 | 350158184448 |

## Fixed validation

Rows 490000–491999, 1000 targets each. ByteLevel payload bytes exclude BOS and EOS. The longest segment labels each row. Language weights are ES 40%, CA/GL/EU 20% each. The proxy statistics use only rows 0–99999. The final stream wraps after 27300 rows.

| Arm | Tokens | Charged FLOPs | Routed FLOPs | tok/s | Peak GB | Weighted BPB | Pooled BPB | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 16796000 | 9839658995712000 | — | 35128.42 | 7.1177 | 2.5697114 | 2.3920117 | 0 |
| M0 | 31344000 | 9839641041567800 | 9526999683104768 | 5125.49 | 9.8860 | 1.7593044 | 1.6782989 | 3 |

Logical FLOPs exclude checkpoint replay. The dense charge is 6ND. The proxy plan reserves all-real routes and auxiliary costs. The 50M plan projects 85% real routes.

## Paired comparisons

Candidate minus reference, in mBPB. 5000 stratified paired resamples, seed 101. Trim removes the five largest absolute leave-one-out influences.

| Pair | Δ | 95% CI | P(Δ>0) | Excluir top 5 |
|---|---:|---:|---:|---:|
| M0 vs Dense | -810.4070 | [-821.3470, -799.8234] | 0.0000 | -814.8754 |

## Validation breakdown

| Arm | Bytes | ES | CA | GL | EU | Web | Wiki | Gazette |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 7988284 | 2.250930 | 2.877947 | 2.645880 | 2.822869 | 2.377825 | 2.453358 | 2.399888 |
| M0 | 7988284 | 1.613722 | 1.856676 | 1.800968 | 1.911433 | 1.679000 | 1.677166 | 1.631290 |

Gazette has 15 packed rows. Treat this subset as exploratory.

## Decisions

- G1 M0 · GO
- G2 UltraMem + Chorus + DFA · pending
- G3 HTSS + CPL · pending
- G4 DistAlign + FM-RHO · pending
- G5 UpLoop · pending
- G7 AntiMem + soup validation · pending

G3 uses mean logged auxiliary cosine. G4 requires all three deltas and minimum logged EU ESS. G5 compares adjacent losses across growth and BPB against the selected parent.

~~~json
{
  "gates": {
    "G1": true
  },
  "evidence": {
    "entropy": 0.9827783223943263,
    "dead": 0
  },
  "parent": "m2",
  "winner": null
}
~~~
