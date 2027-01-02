# Session 7 · Local Phase 1

NVIDIA GeForce RTX 5070 Ti Laptop GPU · PyTorch 2.11.0+cu128 · seed 101 · eager BF16 autocast. Decimal GB.

| Run | tok/s | allocated GB | reserved GB |
|---|---:|---:|---:|
| S5 proxy, B=1 | 443.829 | 8.501714 | 10.166993 |
| G0 M1, B=48, mb=8 | 4041.595 | 8.562948 | 9.162457 |

G0 passed. The observed ratio is 9.106× across different batch sizes. Skips 0, nonfinite 0, growth difference 0.0, G2 telemetry control 0 bytes. CPU EMA and snapshots at u=0.80.

The first two attempts ran out of CUDA memory on 500 MiB and 250 MiB allocations. G0 passed after chunking the FP32 log partition, casting the UltraMem norm and offloading FP32 Muon momentum between updates. The locked CUDA regression checked exact Muon and soup parity and less than 100 MB of extra allocation on a step-100 SGD control. The separate G2 control used a zero-LR step on all expert weights. The five-step timing includes the first SOAP refresh and one log step.

CPU preflight used the full-width 1000-token proxies. The streamed forward and backward counter and analytical totals agreed at both depths.

| Depth | Real expert pairs | FCM | Analytical |
|---|---:|---:|---:|
| 12 | 74107 | 236052897792 | 236052897792 |
| 20 | 134064 | 350158184448 | 350158184448 |

## M1 stability intervention

The original run skipped steps 384–421 consecutively. Its last saved state was step 337, loss 5.979159, one skip. The logs remain in p30m_arm2_m1. The run is excluded from selection. M1 v2 and v3 both restart at row zero with seed 101. The original M0 predates the optimizer fixes, so G2 measures the combined effect of the optimizer and architecture changes.

Ten of 222 SOAP matrices saturated the old condition estimate at 1e12. The tied embedding had RMS 7.028 and its normalized AdEMAMix slow component had RMS 26.48 and maximum magnitude 1352.63. CPU FP32 probes on training rows 15999 and 18303 gave LM-head logit RMS 352.30 and 355.97 versus 0.111 and 0.135 for the bilinear branch. Chorus RMS was 0.019–0.023, layer 2 UltraMem output RMS was 1.89–1.90. RowAdam rates were 0.0015 for Chorus, 0.002 for keys and 0.004 for values. The checkpoint cannot isolate the effect of the later step 382 refresh.

In M1 v2 all groups clipped at 1.0 except the router at 0.5. SOAP uses a trace ridge, a variance floor and a per-matrix RMS bound. AdEMAMix bounds slow momentum by recent RMS. After two finite skips, further spikes use a 0.25 norm limit and quarter learning rate. Nonfinite batches always skip. Step logs retain the recovery flag and pre-clip norms are logged at metric intervals.

M1 v2 scored 1.8648969 weighted BPB. Against M0 its delta was +105.5925 mBPB, 95% CI [97.7538, 112.2998], P(Δ>0) 1.0000, excluding five +111.4774. It skipped steps 441 and 442, recovered on 443 and ended with 87 unused experts. The v2 checkpoint and scores remain in p30m_arm2_m1_v2.

M1 v3 trains on unmasked logits. AdamW separates embeddings, decayed dense weights, normalization and bias parameters, and CLB gains. Each group clips independently at 1.0, except SOAP at 5.0 and router at 0.5. The emergency limit remains 0.25.

## Fixed validation

Rows 490000–491999, 1000 targets each. ByteLevel payload bytes exclude BOS and EOS. The longest segment labels each row. Language weights are ES 40%, CA/GL/EU 20% each. The proxy statistics use only rows 0–99999. The final stream wraps after 27300 rows.

| Arm | Tokens | Charged FLOPs | Routed FLOPs | tok/s | Peak GB | Weighted BPB | Pooled BPB | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 16796000 | 9839658995712000 | — | 35128.42 | 7.1177 | 2.5697114 | 2.3920117 | 0 |
| M0 | 31344000 | 9839641041567800 | 9526999683104768 | 5125.49 | 9.8860 | 1.7593044 | 1.6782989 | 3 |
| M1 v3 | 29832000 | 9838717801857100 | 9466820137254912 | 4196.49 | 9.5966 | 1.4476221 | 1.3767668 | 0 |
| M2 | 29308000 | 9839592821190000 | 9370766304120320 | 2616.71 | 9.0807 | 1.4725902 | 1.4013077 | 0 |
| M3 | 29488000 | 9839009474962900 | 9350786785738752 | 2492.60 | 9.3114 | 1.5109804 | 1.4485091 | 0 |
| M4 | 29420000 | 9839505656178300 | 9335970650098688 | 2723.62 | 9.9111 | 1.4815924 | 1.4091110 | 0 |
| Winner Ep2 | 50000000 | 15920640093061200 | 15869045099593728 | 2496.73 | 9.1310 | 1.3865492 | 1.3203994 | 0 |

Logical FLOPs exclude checkpoint replay. The dense charge is 6ND. The 9.84e15 and 1.64e16 budgets are ceilings. Whole-row charges and actual routed costs differ. The proxy plan reserves all-real routes and auxiliary costs. The 50M plan projects 85% real routes. The 50M run uses more compute than the six selection arms. The intervals measure paired row uncertainty for seed 101.

## Paired comparisons

Candidate minus reference, in mBPB. 5000 stratified paired resamples, seed 101. Trim removes the five largest absolute leave-one-out influences.

| Pair | Δ | 95% CI | P(Δ>0) | Excluir top 5 |
|---|---:|---:|---:|---:|
| M0 vs Dense | -810.4070 | [-821.3470, -799.8234] | 0.0000 | -814.8754 |
| M1 v3 vs Dense | -1122.0894 | [-1133.6553, -1110.7446] | 0.0000 | -1121.7183 |
| M1 v3 vs M0 | -311.6823 | [-320.3981, -304.3243] | 0.0000 | -305.1008 |
| M2 vs Dense | -1097.1212 | [-1108.3492, -1086.3344] | 0.0000 | -1096.7775 |
| M2 vs M0 | -286.7142 | [-294.9605, -279.7608] | 0.0000 | -280.1937 |
| M2 vs M1 v3 | 24.9681 | [23.6272, 26.4190] | 1.0000 | 24.1282 |
| M3 vs Dense | -1058.7311 | [-1070.5030, -1047.3555] | 0.0000 | -1057.9862 |
| M3 vs M0 | -248.3240 | [-256.8229, -240.8887] | 0.0000 | -241.7664 |
| M3 vs M1 v3 | 63.3583 | [61.6259, 65.0695] | 1.0000 | 63.8583 |
| M3 vs M2 | 38.3902 | [36.8619, 39.8611] | 1.0000 | 39.0548 |
| M4 vs Dense | -1088.1191 | [-1099.2700, -1077.4064] | 0.0000 | -1087.7347 |
| M4 vs M0 | -277.7121 | [-285.8384, -270.8514] | 0.0000 | -271.1990 |
| M4 vs M1 v3 | 33.9703 | [32.2589, 35.7405] | 1.0000 | 32.9113 |
| M4 vs M2 | 9.0022 | [8.3003, 9.7043] | 1.0000 | 8.8380 |
| M4 vs M3 | -29.3880 | [-31.0751, -27.6697] | 0.0000 | -30.1599 |
| Winner Ep2 vs Dense | -1183.1622 | [-1195.3145, -1171.4015] | 0.0000 | -1182.9775 |
| Winner Ep2 vs M0 | -372.7552 | [-381.5922, -364.9796] | 0.0000 | -366.1879 |
| Winner Ep2 vs M1 v3 | -61.0729 | [-62.2574, -59.9301] | 0.0000 | -60.9365 |
| Winner Ep2 vs M2 | -86.0410 | [-87.8857, -84.2783] | 0.0000 | -85.4676 |
| Winner Ep2 vs M3 | -124.4312 | [-126.3410, -122.5152] | 0.0000 | -125.0866 |
| Winner Ep2 vs M4 | -95.0431 | [-97.1841, -92.9860] | 0.0000 | -94.3184 |
| ck_100 vs ck_075 | -76.3327 | [-77.3867, -75.3101] | 0.0000 | -76.4366 |
| ck_100 vs pre_soup | 0.2301 | [0.0690, 0.4000] | 0.9966 | 0.1982 |

## Validation breakdown

| Arm | Bytes | ES | CA | GL | EU | Web | Wiki | Gazette |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 7988284 | 2.250930 | 2.877947 | 2.645880 | 2.822869 | 2.377825 | 2.453358 | 2.399888 |
| M0 | 7988284 | 1.613722 | 1.856676 | 1.800968 | 1.911433 | 1.679000 | 1.677166 | 1.631290 |
| M1 v3 | 7988284 | 1.320037 | 1.523172 | 1.500392 | 1.574471 | 1.402329 | 1.268804 | 1.299316 |
| M2 | 7988284 | 1.344283 | 1.546619 | 1.521337 | 1.606430 | 1.424557 | 1.302665 | 1.341880 |
| M3 | 7988284 | 1.398569 | 1.577429 | 1.551320 | 1.629014 | 1.481090 | 1.309740 | 1.378400 |
| M4 | 7988284 | 1.351152 | 1.559866 | 1.530157 | 1.615635 | 1.431837 | 1.312469 | 1.356471 |
| Winner Ep2 | 7988284 | 1.267390 | 1.452475 | 1.438102 | 1.507388 | 1.347135 | 1.207235 | 1.245466 |

Gazette has 15 packed rows. Treat this subset as exploratory.

## Decisions

M3 omits CPL and its weak regularizer because the joint auxiliary arm regressed or its gradient cosine fell below −0.05. G3 alone cannot isolate CPL from HTSS.

M3 versus M2 changed Wiki by +7.08, Gazette by +36.52 and EU by +22.58 mBPB. This comparison also changes the auxiliary loss because M3 drops CPL.

M4 inherited M2. Growth produced a maximum logit difference of 0. The adjacent loss change was -0.09551 nats. The validation delta against M2 was +9.0022 mBPB.

### Epoch two and final averaging

| Export | Weighted BPB |
|---|---:|
| ck_050 | 1.5171133 |
| ck_075 | 1.4628819 |
| pre_soup | 1.3863191 |
| ck_100 | 1.3865492 |

The change from ck_075 to ck_100 was -76.3327 mBPB. Final averaging alone changed BPB by +0.2301 mBPB. This run tests the epoch-two trajectory. It cannot isolate AntiMem or dropout without a matched control.

### Official evaluation

The only spanislm_bpb_heldout run used p50m_win_ep2/ck_100 after selection. The official tokenizer matched the exported tokenizer. verificar.preparar_modelo passed and verificar.contar_parametros counted 742,656,348 stored elements. The weighted column applies the same language weights as the validation table.

| ES | CA | GL | EU | Weighted BPB |
|---:|---:|---:|---:|---:|
| 1.2064959 | 1.3692044 | 1.4327879 | 1.5743381 | 1.3578644 |

### Go and kill decisions

- G1 M0 · GO
- G2 UltraMem + Chorus · GO
- G3 HTSS + CPL · KILL
- G4 DistAlign + FM-RHO · KILL
- G5 UpLoop · KILL
- G7 AntiMem + soup validation · KILL

G3 uses mean logged auxiliary cosine. G4 requires all three deltas and minimum logged EU ESS. G5 compares adjacent losses across growth and BPB against the selected parent.

<details><summary>Gate measurements and verification</summary>

~~~json
{
  "check_m0": false,
  "drop_cpl": true,
  "gates": {
    "G1": true,
    "G2": true,
    "G3": false,
    "G4": false,
    "G5": false,
    "G7": false
  },
  "evidence": {
    "entropy": 0.9827783223943263,
    "dead": 0,
    "mean_grad_cos": 0.04123866790905595,
    "wiki_gazette_eu": [
      0.007075800957169198,
      0.036519842286660165,
      0.02258487185011293
    ],
    "min_eu_ess": 0.48528968508138814,
    "skips": 0,
    "growth_diff": 0.0,
    "loss_spike": -0.09550905227661133,
    "m1_step200": {
      "loss": 4.738015174865723,
      "skips": 0,
      "dead_experts_cnt": 0,
      "router_norm_H": 0.9845958361101682,
      "param_abs_max": {
        "G3a": 0.3297531008720398,
        "G3b_decay": 1.078224778175354,
        "G3b_nodecay": 1.2670913934707642,
        "G3c_port_a": 0.14975334703922272
      }
    },
    "m1_step100_peak_increase_bytes": 1962496,
    "m1_emergency_steps": [],
    "m1_skipped_steps": [],
    "m1_nonfinite": 0,
    "m1_max_soap_cond": 196761.453125,
    "m1_final_dead_experts": 0,
    "m1_final_router_entropy": 0.9973706737363182,
    "m1_worse_rows": 0,
    "cuts": {
      "ck_050": 1.5171133235774117,
      "ck_075": 1.4628819401665147,
      "pre_soup": 1.386319125212554,
      "ck_100": 1.3865492289153631
    },
    "epoch_improved": true,
    "soup_improved": false
  },
  "parent": "m2",
  "winner": "m1",
  "verification": {
    "elements": 742656348,
    "official": {
      "es": 1.2064958628016895,
      "ca": 1.3692044281509328,
      "gl": 1.4327879343903092,
      "eu": 1.5743380981220836
    }
  }
}
~~~

</details>

Selected m1 for the repeat run. The offline Minigolfo launch plan is in artifacts/runpod/launch_winner.sh.

The offline plan sets --no-final-soup to retain the final model before averaging. It preserves the EMA teacher and epoch-two settings. No pod was rented.
