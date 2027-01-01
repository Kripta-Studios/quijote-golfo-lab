# Session 8 · Quijote-X v2 verification

1 January 2027 · `feat/quijote-v2-sota-upgrades` · tested revision `1e7322a` · seed 101

**Inner6 delivered the largest validation gain, 1.449313 mBPB over M1 v3.** Inner3 gained 0.915597 mBPB in less than half the scoring time. Both improved all four languages without training or adding parameters.

**Hold the full v2 training run for Council review.** The five-step CUDA smoke failed the throughput gate at 3,304.85 tok/s against 3,800 required. All other smoke gates passed. Peak reserved memory was only 9,938,432 bytes below the limit. The verifier stopped after five updates and a separate growth probe, then released the shared GPU lock.

## M1 v3 inference

The verifier loaded `artifacts/train/p30m_arm2_m1_v3/ck_100` into the worktree model. It used the checkpoint's saved validation results as the paired reference and left them unchanged. All three sets contain the same 2,000 rows, 490,000 through 491,999 inclusive, with 1,000 targets per row and 7,988,284 target bytes. Evaluation used BF16 autocast and microbatches of four.

The primary BPB is the weighted mean of each language's total bits divided by its total bytes. ES receives 40% and CA, GL and EU each receive 20%. A positive gain means lower BPB, computed as 1,000 times reference BPB minus candidate BPB, using unrounded values.

| Population | Rows | M1 v3 BPB | Inner3 BPB | Inner3 gain in mBPB | Inner6 BPB | Inner6 gain in mBPB |
|---|---:|---:|---:|---:|---:|---:|
| **Weighted** | **2,000** | **1.447622081372** | **1.446706483955** | **0.915597417** | **1.446172768481** | **1.449312891** |
| ES | 1,405 | 1.320037482707 | 1.319326913816 | 0.710568891 | 1.318934836228 | 1.102646479 |
| CA | 200 | 1.523171986979 | 1.522002358255 | 1.169628723 | 1.521319363596 | 1.852623383 |
| GL | 197 | 1.500392108534 | 1.499342272943 | 1.049835591 | 1.498661375401 | 1.730733133 |
| EU | 198 | 1.574471345932 | 1.573533960945 | 0.937384987 | 1.573013430952 | 1.457914980 |

### Paired uncertainty

Each of 5,000 bootstrap replicates resampled aligned rows within language, using seed 101. The intervals are the 2.5th and 97.5th percentiles in mBPB. The stored JSON uses candidate minus reference in BPB. The tables reverse that sign to show gains. Recomputing from row-level files reproduced the saved summaries and paired intervals.

| Population | Inner3 gain 95% interval | Inner6 gain 95% interval |
|---|---:|---:|
| Weighted | 0.889236 to 0.943153 | 1.408845 to 1.489886 |
| ES | 0.687028 to 0.733623 | 1.068475 to 1.137451 |
| CA | 1.086210 to 1.254540 | 1.718660 to 1.982535 |
| GL | 0.987256 to 1.111931 | 1.639774 to 1.822006 |
| EU | 0.872396 to 1.002216 | 1.353641 to 1.565107 |

Inner3 improved 1,941 rows and Inner6 improved 1,952. Neither comparison had ties or a bootstrap replicate with higher weighted BPB than M1 v3. Removing the five most influential rows per comparison left gains of 0.909822 and 1.444957 mBPB, respectively. These intervals describe variation across the fixed validation population for one checkpoint.

Inner6 beat Inner3 on 1,815 rows, with a direct paired gain of **0.533715 mBPB** and a 95% interval of 0.512205 to 0.555435. Its scoring time was 2.10 times Inner3's. The implementation batches routes through one readout and mixes their per-route softmax probabilities in log space. Inner3 uses the first three Inner6 routes with normalized weights 5/7, 1/7 and 1/7. Inner6 uses 0.50 for standard top-K and 0.10 for each of the five perturbations.

### CUDA isolation checks

The verifier perturbed the neighboring row, future tokens and pre-EOS tokens separately in a two-row, 192-token probe. Both modes passed the PR #149 checks. Scoring times exclude checkpoint loading and the isolation probe.

| Mode | Finite | Batch diff | Future diff | EOS reset diff | Max absolute log partition | Scoring seconds |
|---|---|---:|---:|---:|---:|---:|
| Inner3 | Yes | 0.0 | 0.0 | 0.0 | 3.4272671e-7 | 217.038376 |
| Inner6 | Yes | 0.0 | 0.0 | 0.0 | 3.8743019e-7 | 456.010422 |

## Five-step CUDA smoke

The 18-layer `p30m_v2_sota` ran on an NVIDIA GeForce RTX 5070 Ti Laptop GPU with PyTorch 2.11.0+cu128. Batch size was 48, microbatch size 8, sequence length 1,000, SOAP frequency 20, VRAM fraction 0.84 and CPU offload enabled. The five updates consumed 240 rows and 240,000 tokens in 72.6204375 seconds.

| Gate | Measured | Required | Result |
|---|---:|---:|---|
| Whole-run tokens per second | 3,304.854780 | ≥ 3,800 | **Fail** |
| Peak reserved bytes | 10,190,061,568 | < 10,200,000,000 | Pass |
| Peak allocated bytes | 9,243,452,416 | < 10,200,000,000 | Pass |
| Step 1 analytical / FCM FLOPs | 321,974,464,512 / 321,974,464,512 | Exact match | Pass |
| Skips / nonfinite steps | 0 / 0 | 0 / 0 | Pass |
| Growth max absolute logit difference | 0.0 | 0.0 | Pass |

The 18-layer rung has fixed depth. The verifier measured growth separately by expanding `p30m_v2_sota_uploop` from 12 to 20 layers on CUDA without another training step.

| Step | Loss | Tokens/s | Peak reserved bytes | Cumulative measured FLOPs |
|---:|---:|---:|---:|---:|
| 1 | 9.838281 | 2,086.69 | 8,950,644,736 | 15,430,519,554,048 |
| 2 | 9.493666 | 3,818.25 | 9,653,190,656 | 30,857,314,959,360 |
| 3 | 8.829750 | 4,023.35 | 9,653,190,656 | 46,175,911,870,464 |
| 4 | 8.241507 | 4,110.07 | 9,653,190,656 | 61,565,838,557,184 |
| 5 | 7.960302 | 3,685.57 | 10,190,061,568 | 76,942,705,950,720 |

Throughput fell 13.03% short. The first step took 23.00 seconds and included the audit and optimizer initialization. Steps 2–5 together reached 3,902.12 tok/s, calculated from their logged durations. The gate includes all five steps. The run did not isolate the cost of each feature.

The schedule charged 78,463,098,224,640 FLOPs. The live route counter measured 76,942,705,950,720 and the 6ND estimate was 68,267,508,480,000. Teacher FLOPs and repeated rows were both zero. At step 5 the zero-gradient fractions were 0.238953 for experts and 0.224470 for memory. Router normalized entropy was 0.818460, dead expert count was zero, and the maximum absolute G3b no-decay parameter was 4.0.

## CPU qualification and compatibility

The full suite with `CUDA_VISIBLE_DEVICES=-1` passed **308 tests** with four CUDA-only skips and one existing PyTorch sparse invariant warning. Both `ruff check .` and `ruff format --check .` passed. The lab virtual environment supplied Python 3.11.15. M0, M1 v3 and M2 each loaded without missing, unexpected or mismatched keys and produced zero maximum CPU logit difference against their original checkpoint code on the compatibility probe.

The final CPU audit used full-width, 1,000-token rows, math attention and streamed forward and backward counts. Each hash-routed first layer dispatched 8,000 real pairs. The analytical model uses observed real-expert traffic, so counts can differ across probes.

| Layers | Real token-expert pairs | Analytical FLOPs | FlopCounterMode FLOPs | Difference |
|---:|---:|---:|---:|---:|
| 12 | 82,083 | 234,467,414,016 | 234,467,414,016 | 0 |
| 18 | 127,169 | 321,720,840,192 | 321,720,840,192 | 0 |
| 20 | 141,966 | 349,020,573,696 | 349,020,573,696 | 0 |

The CUDA step 1 audit counts one ungrouped training forward and multiplies by three for the two adjoints. As in the existing ledger, these are logical GEMM FLOPs excluding checkpoint replay. The environment reported no Triton counter support. The reference audit paths use PyTorch operations.

The six Council regression cases failed before the fixes and passed on `1e7322a`. Moving the mHC bias outside alpha kept the minimum identity probability at 0.981030 after ten adversarial AdamW updates, up from 0.0304, with maximum absolute bias 3.979972. Clamping softplus before the square root gave a finite zero gradient for the unselected −200 logit. Tests also cover cooldown-relative EMA resume, hash prefixes of four and five layers during growth, and exactly K dispatch columns for Inner3. A tiny CPU trainer completed 20 steps across expansion, resume and an epoch boundary with zero growth drift, skips and nonfinite steps.

## Scope and evidence

All three v2 rungs use the same 9,840,000,000,000,000 FLOP cap. Whole-row rounding leaves the plans slightly below the cap. The v2 hash prefix uses 128 real experts at layer 0, replacing the dense prefix layer. The base rung has 766,464,835 parameters. V2 freezes balancing at 0.92 and preserves 0.95 for legacy recipes. HTSS is enabled on the M2 variant with CPL opt-in. Epoch-two memory dropout, lexical blanking and confidence weighting remain opt-in.

| Planned rung | Rows | Steps | Planned FLOPs |
|---|---:|---:|---:|
| `p30m_v2_sota` | 29,940 | 628 | 9,838,400,705,167,400 |
| `p30m_v2_sota_m2` | 29,596 | 621 | 9,838,836,611,254,400 |
| `p30m_v2_sota_uploop` | 30,056 | 631 | 9,838,935,723,868,200 |

The detached `train.verify_session8` worker wrote `inner3.json`, `inner6.json`, both row-level JSON files, `smoke.json` and the `smoke/` audit, speed and metric logs under `CervantesLab/artifacts/train/session8-v2-audited/`. The paired reference is `CervantesLab/artifacts/train/p30m_arm2_m1_v3/ck_100/val_rows.json`. These local results and all model weights remain outside the commits. Only the M1 v3 inference modes received full validation. The v2 smoke establishes no trained v2 BPB result.
