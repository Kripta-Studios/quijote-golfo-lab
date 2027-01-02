# Session 10 · Quijote-X v2 on Colab

**Use fixed depth for the scale-up.** Raw v2 reduced weighted BPB by 10.535 mBPB against M1 v3. Inner6 reduced it by another 1.313 mBPB at inference. These results cover the local 9.84 × 10¹⁵ FLOP campaign. Full Mini and Golfo training, Colab throughput, GPU memory peaks and official BPB remain unmeasured.

## Local comparison

I read the shared lab’s `artifacts/train/p30m_arm*/ck_100/val_rows.json` files and `p30m_arm_v2_sota/ck_100/val_rows_inner6.json`. The table uses the saved weighted scores. I reran `train.eval_val_rows.paired` with seed 101 and 5,000 within-language resamples of the same 2,000 rows (490000–491999, 7,988,284 bytes). All three v2 comparisons reproduced `artifacts/train/p30m_arm_v2_sota/ck_100/v2_sota_summary.json` exactly.

| Arm | Weighted BPB | Reference | Δ mBPB | 95% paired interval, mBPB |
|---|---:|---|---:|---:|
| 0 · Dense GPT 97.6M | 2.5697114388450246 | M1 v3 | +1122.089 | [1110.745, 1133.655] |
| 1 · M0 18L | 1.759304429074393 | M1 v3 | +311.682 | [304.324, 320.398] |
| 2 · M1 v3 | 1.4476220813718106 | — | — | — |
| 3 · M2 | 1.47259022112465 | M1 v3 | +24.968 | [23.627, 26.419] |
| 4 · M3 | 1.5109803815866618 | M1 v3 | +63.358 | [61.626, 65.069] |
| 5 · M4 UpLoop 12→20L | 1.4815923764546968 | M2 | +9.002 | [8.300, 9.704] |
| S8 · v2 raw | 1.4370867419970539 | M1 v3 | −10.535 | [−11.268, −9.817] |
| S8 · v2 Inner6 | **1.4357741736329828** | M1 v3 | **−11.848** | [−12.572, −11.137] |

Inner6 beat M1 v3 in ES, CA, GL and EU and in web, wiki and gazette. For both v2 comparisons against M1 v3, 0 of 5,000 resampled deltas exceeded zero. The intervals measure row variation at fixed checkpoints. M4’s `training.json` reports `growth_diff=0.0`, yet M4 lost to M2. The full runs train on the proxy validation rows, so use the official held-out evaluator for full-scale scores.

## CPU audit

With `CUDA_VISIBLE_DEVICES=-1`, PyTorch 2.11.0, seed 101, batch one and 1,000 tokens, `quijote_x.flops_audit.audit_phase` counted full-width FP32 forward and backward operations layer by layer. It used math SDPA, ungrouped experts and a meta Chorus gather. Checkpoint replay is excluded. The independent analytical count is `Profile.fixed + Profile.pair × real_pairs`.

| Rung | Parameters | Target 6ND/token | All-real FCM/token | Real pairs | Analytical FLOPs | FlopCounterMode FLOPs | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mini_v2_sota` · 18L | 1,685,295,939 | 286,119,115.2 | 328,600,743.936 | 126,925 | 323,248,091,136 | 323,248,091,136 | 0 |
| `golfo_v2_sota` · 24L | 6,545,469,043 | 490,181,160.0 | 555,368,878.080 | 175,420 | 549,043,015,680 | 549,043,015,680 | 0 |
| `p50m_v2_sota_ep2` · 18L | 766,464,835 | 284,447,947.2 | 326,929,575.936 | 127,169 | 321,720,840,192 | 321,720,840,192 | 0 |

For Mini and Golfo, `phase0.verify_pr149.verify` returned **future_diff = batch_diff = eos_reset = state_leak = 0.0** at the original depth, hidden width 32, two rows and both 64 and 1,000 tokens. Segmented attention closes the old document at EOS, so its independent reset check begins on the next token. I also reloaded small BF16 raw, Inner6 and Phase 0 v3 exports with the official vocabulary under `python -I`. All passed the 16-token CPU probes and the official evaluator accepted all three dry runs. GPU memory parity remains a Colab check.

## Ordered schedules

All three use NTP with UltraMemV2, Chorus/PPMI and the S8 model and optimizer settings. BPE masking, HTSS, CPL, DistAlign, FM and growth are off. Epoch-two dropout uses a 0.18 memory floor. The S8 cooldown retains its EMA teacher reserve and weight soup. Each run also exports `pre_soup` separately from the five official cuts.

| Rung | Unique rows | Scheduled rows | Repeats | Epochs | Steps | Planned FLOPs | Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mini, shard 0 | 500,000 | 905,064 | 405,064 | 1.810128 | 19,832 | 298,899,618,049,268,800 | 3.0 × 10¹⁷ |
| Golfo, shards 0–3 | 2,000,000 | 2,139,168 | 139,168 | 1.069584 | 34,604 | 1,193,998,658,361,753,600 | 1.2 × 10¹⁸ |
| P50M, shard 0 prefix | 27,300 | 50,000 | 22,700 | 1.831502 | 1,046 | 15,860,201,012,101,200 | 1.64 × 10¹⁶ |

Each cell gives the step and cumulative row count. The cut percentage applies exactly to planned FLOPs.

| Cut | Mini | Golfo | P50M |
|---|---:|---:|---:|
| `ck_010` | 3,791 / 90,961 | 6,719 / 214,992 | 105 / 5,025 |
| `ck_025` | 6,634 / 227,403 | 11,758 / 537,479 | 263 / 12,563 |
| `ck_050` | 11,372 / 454,806 | 20,157 / 1,074,959 | 525 / 25,126 |
| `ck_075` | 16,111 / 682,209 | 28,556 / 1,612,438 | 788 / 37,689 |
| `ck_100` | 19,832 / 905,064 | 34,604 / 2,139,168 | 1,046 / 50,000 |

Full runs price all routes as real and round each row up to a multiple of 120 FLOPs. P50M projects 100% real L0 hash routes and 85% elsewhere. Its live cap can stop a run early if routing is unusually expensive. Reproduce the plans with `python -m train.run_ladder --rung mini_v2_sota --out unused --dry-run` and substitute either other rung name.

## Colab runbook

1. Put the reviewed source archive `session10.zip` in `MyDrive/CervantesLab/`. Rebuild it with `git archive --format=zip -o session10.zip HEAD infra train quijote_x phase0 pyproject.toml`. Open [Mini](notebooks/colab_minigolfo_v2_sota.ipynb) or [Golfo](notebooks/colab_golfo_v2_sota.ipynb), select High-RAM and a GPU, set the displayed CU/hour rate, then **Run all**. The notebooks pin the official repository at `4b3a9f6`. The launcher downloads training shards at `afaac33` and builds the track-specific PPMI table on CPU from shard 0 when missing.
2. Keep one writer per Drive run. The launcher writes directly to `MyDrive/CervantesLab/train/<rung>/`. The default CLI interval is 1,800 seconds. Both notebooks request 900 seconds, adjustable to 1,200. The trainer checks elapsed time after steps and replaces `resume.pt` only after a temporary save completes. Allow space and time for two resume files during replacement. A disconnect can lose work since the last completed Drive sync.
3. Rerun the same notebook after reconnecting. The launcher detects `resume.pt` and skips PPMI initialization. Changing microbatch or GPU can alter the numerical trajectory. After training, the launcher checks the final token and FLOP totals and runs isolated verification before official scoring.
4. The verifier stages only model code, config and safetensors, calls `verificar.py` for official tokenizer installation and element counting, then runs the lab’s PR #149 probes offline. `evaluar_ejecucion.py` runs `lm_eval` on all five raw cuts and final Inner6. The optional Phase 0 v3 variant adds row isolation and GBMC with a fixed 1% prior to Inner6. Learned adapters remain off. Results are under `eval/`. Setting `HF_REPO` opts into uploading the five raw cuts to a new private repository with the Colab secret `HF_TOKEN`. No submission is sent automatically.

| Reported VRAM | Typical runtime | Microbatch | CPU offload | Gradient checkpointing |
|---|---|---:|---|---|
| ≥80 GB | G4 or A100 80 GB | 16 | Off | Off |
| 38 to <80 GB | A100 40 GB | 8 | Off | On |
| 22 to <38 GB | L4 | 4 | On | On |

These are starting settings. The two FP32 cooldown buffers alone need 12.6 GiB for Mini and 48.8 GiB for Golfo. **The Golfo notebook defaults to `--low-memory`** with CPU offload, gradient checkpointing and microbatch one. Budget additional host RAM for optimizer state, loading and the teacher. Avoid L4 for Golfo. Five BF16 checkpoints, pre-soup and the two evaluation copies alone take about 25.1 GiB for Mini or 97.5 GiB for Golfo, before resume files and caches.

Training hours equal remaining tokens divided by tokens/s and 3,600. Multiply by the current CU/hour for projected usage. At a hypothetical 10,000 tokens/s and 5 CU/hour, Mini takes 25.14 h / 125.70 CU and Golfo 59.42 h / 297.11 CU. These scenarios exclude setup, Drive writes and evaluation. The launcher updates estimates from recent step speeds and leaves CU unspecified without a supplied rate.

```sh
CUDA_VISIBLE_DEVICES=-1 python -m infra.colab_launch --dry-run --rung golfo_v2_sota --vram-gb 96 --tokens-per-second 10000 --cu-per-hour 5 --phase0-v3
CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -s tests/test_colab_v2_sota.py
```

## Verification record

On branch `feat/colab-v2-sota-rungs` from `8f979cc`, `ruff check .` and `ruff format --check .` passed. With `CUDA_VISIBLE_DEVICES=-1`, `PHASE0_TEST_CUDA=0` and four OpenMP and MKL threads, `python -m pytest -q -rs` finished with **418 passed, 10 GPU-only skips and one existing PyTorch sparse-invariant warning**. All three scaled models also produced finite gradients with checkpointing and a mixed epoch-one / epoch-two batch. Both notebooks passed `nbformat.validate`, and their launch commands ran in dry-run mode from a fresh extraction of the source archive. No GPU training, Drive transfer, HF upload or official scoring ran in this session.
