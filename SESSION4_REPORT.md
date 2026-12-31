# Session 4 training and distribution alignment

Build and verify a sequential training engine for Quijote-X on the Minigolfo training shard. This branch contains the training code and a test Transformer. The full model and optional Phase 0 implementations live on the parallel branches.

## Train-only alignment

Seed 101. The classifier fit its heads on the first 12,000 train rows and scored all 500,000. Splitting at EOS produced 1,126,783 segments and 500,000,000 prediction targets. The first token in each row is context. EOS belongs to the segment it closes. No exam samples were read.

I reloaded the saved arrays, checked language and source probabilities, recomputed all three target-weighted ESS ratios and inspected the segments below. The packed file is `../../artifacts/train/minigolfo_500k_distalign.npz` (19,421,981 bytes). SHA-256 is `0efb0200483116375df5057ca9be6702e013dd4fcfa32890518a9bf23a3dd1dd`. A second complete scoring run reproduced all arrays exactly.

| Token share | ES | CA | GL | EU | Agreement with train labels |
|---|---:|---:|---:|---:|---:|
| Lexical markers and two L2 self-training rounds | 71.398794% | 9.577438% | 9.572967% | 9.450800% | 97.911256% |
| With the shard's language prior | 70.232087% | 9.949219% | 9.929245% | 9.889449% | 99.766178% |

The character model uses 3 to 5 character sequences within BPE pieces. The text-only predictions missed the tolerance. The stored labels use the train row language as a prior and let strong segment evidence override it. The resulting marginals meet the requested tolerance. Agreement with a label used this way cannot establish independent accuracy.

The PU head used the train source field for positive labels. A disjoint 20% propensity split gave Elkan-Noto c = 0.864236. The clipped and calibrated Wiki mean was 0.19999988. Of web targets, 0.52881% scored above 0.5 for Wiki. The gazette mean was 0.03045905 after TF-IDF expansion on the top 1.5% of lexical scores.

| Phase | Clipped global mean | Raw ESS/N | Multiplier on normalized deviations | Stored mean | Stored ESS/N |
|---|---:|---:|---:|---:|---:|
| 1 | 0.90454519 | 0.86192374 | 1 | 0.99999897 | 0.86192599 |
| 2 | 0.84890511 | 0.53862332 | 0.88036743 | 1.00000372 | 0.60092734 |
| 3 | 0.85575633 | 0.34072516 | 0.84307669 | 0.99995486 | 0.42103576 |

All statistics weight each segment by its target count. The raw phase 2 and 3 weights fell below the ESS floors. After global normalization the builder scales deviations from one to enforce the lower bound with 0.001 headroom for FP16. This choice reduces the effect of strong weights. The batch guard rescales the whole batch only outside the allowed mean range. Extreme homogeneous batches gave means of 0.65000008 and 1.49999988.

I inspected these highest-scoring segments with more than 200 targets. Both indices start at zero. Each selected Wiki example scored 1.0 and each gazette example came from the web source.

| Language | Wiki row / segment | Subject | Gazette row / segment | Subject and score |
|---|---|---|---|---|
| ES | 5 / 1 | Forsythia | 307608 / 1 | Orden SND/261/2020, 0.99951 |
| CA | 55 / 0 | Disbauxa a l'autopista | 475403 / 1 | Conselleria d'Educació, 0.99902 |
| GL | 46 / 0 | Xoán Fórneas | 107362 / 0 | Contract oversight, 0.99951 |
| EU | 61 / 0 | Cercopithecus neglectus | 299227 / 0 | Road planning, 1.0 |

## Optimizer and model checks

The CPU comparison used seed 101, zero-initialized 128 × 64 weights, 100 updates, LR 0.004, decay 0.08 and betas 0.9 and 0.95. Each reference saw the same gradients. The relative L2 denominator is the reference norm.

| BF16 RowAdam with INT8 first moment | Relative L2 | Cosine |
|---|---:|---:|
| Equal absolute gradients vs FP32 AdamW | 0.0201854 | 0.9997972 |
| Gaussian gradients vs FP32 AdamW | 0.1637911 | 0.9867591 |
| Gaussian gradients vs FP32 row variance | 0.0204818 | 0.9997914 |

The shared row variance explains most of the difference from coordinate AdamW. Storage for the weight and persistent row state is 3 + 10/d bytes per parameter at width d. This includes the per-row clock and excludes gradients and temporary tensors.

A CPU integration check loaded the sibling Session 3 `QuijoteXConfig.tiny_smoke()` and ran two Trainer steps with 13 synthetic rows, 12 tokens per row and batch 24. It counted 35 repeated rows across 576 targets, with no skips or non-finite values. The optimizer partition agreed with all seven model groups. The standalone autograd check exercises a mock with the same output fields and tied embeddings.

With the sibling Phase 0 code, the DFA accepted 4,000 of 4,000 sampled train targets. The optional high-register reference built 20 shards and a full index with 96,587,568 indexed symbols. Two-row CPU probes at offsets 0, 24,999, 499,999 and 525,000 returned finite losses. Block zero backed off to uniform, with mean NLL 9.70406. Epoch one reads only earlier blocks. Later epochs subtract the current block. The reference uses order eight. The DFA remains opt-in pending the separate full-corpus rejection check.

### Council audit follow-up

The table above uses BF16 row scales. A gradient of 1e-7 retained momentum on a second touched step with zero gradient. Resume converts older FP16 scales to BF16. Previously lost momentum cannot be recovered.

On CPU, Session 3's tiny Quijote-X (`0db630d`, seed 101, 16,384-token vocabulary) used 20,319,744 counted FLOPs for a 12-token EMA teacher pass versus 24,859,392 with padded dispatch. The maximum absolute logit difference was 1.79e-7. The exported 982-tensor checkpoint reloaded with `dtype="auto"` and produced finite logits. Parameters loaded in BF16, `bias_bal` stayed FP32 and AutoTokenizer loaded the official tokenizer. The tests also check that the live training weights and config survive export and that RunPod cleanup preserves the original error when the pod ID is missing.

## CUDA verification before the council fixes

The full-context run used the tiny Tri-Sparse Transformer, all 16,384 vocabulary entries, the official 1,000-token context, seed 101, and real alignment metadata. The RTX 5070 Ti Laptop GPU completed 500 steps and 22,828,000 targets with **zero skips and zero non-finite updates**. Mean total loss fell from **10.89818** over the first 50 steps to **6.11886** over the last 50. These means include the scheduled auxiliary losses. Weighted NTP with its regularizers was 7.45368 at step 100 and 6.73691 at step 500. Peak PyTorch allocation was 4,451,901,952 bytes. The smoke used eight-row microbatches and CBS batches of 24, 48 and 64, shortened at phase and checkpoint boundaries. The trainer acquired and released the shared GPU lock.

All four specialized optimizers and router AdamW had nonzero relative updates at each of the five telemetry snapshots. The teacher used the six highest mean SNIS scores out of 56 eligible batches, with 366 teacher rows. The minimum selected score was 1.17305 and the maximum unselected score was 1.16164. Five calls covered 64 rows and one covered 46. Teacher forwards consumed 437,488,221,184 counted FLOPs against a 508,226,400,000 reserve. The 6ND estimate was 73,094,890,752,000 FLOPs.

| Cut | Step | Target tokens | Declared cumulative FLOPs | PyTorch counted FLOPs |
|---|---:|---:|---:|---:|
| ck_010 | 93 | 2,232,000 | 10,164,528,000,000 | 9,394,472,906,496 |
| ck_025 | 163 | 5,580,000 | 25,411,320,000,000 | 23,504,324,630,784 |
| ck_050 | 280 | 11,160,000 | 50,822,640,000,000 | 47,016,710,145,536 |
| ck_075 | 398 | 16,812,000 | 76,233,960,000,000 | 70,628,096,642,816 |
| ck_100 | 500 | 22,828,000 | 101,645,280,000,000 | 93,023,788,153,600 |

I reopened all 21 tensors in each export and checked finiteness. All final tensors matched the trainer's post-soup state exactly. The five JSONL records are at `../../artifacts/train/s4-full-context/metrics.jsonl`. That directory also contains `smoke.json`, the checkpoints and local `resume.pt`. The mock run is marked partial to prevent submission.

**Diagnostics to watch.** SOAP reported condition estimates between 5.80 million and 66.49 million at logging steps and used the one-sided fallback. No real experts went dead. The mock's zero-route share fell below the 3% diagnostic floor after step 100 and ended at 0.068%. The mock has four real experts and a single zero route. The full model still needs its own routing check. The real rows did not wrap, so the paired EU-Wiki gap is null on CUDA. The repeated-row CPU tests exercise that metric. The GPU run used SNIS without the optional DFA or FM reference.

A preliminary run used 24-token prefixes and the entire 16,384-token vocabulary. The RTX 5070 Ti Laptop GPU processed 547,728 targets over 500 steps, with a reload at step 250. Mean total loss fell from 11.23204 over the first 50 steps to 7.44292 over the last 50. One finite spike was skipped. No gradients or losses were non-finite.

The smoke code keeps the checkpoints and metrics outside Git. The student forward uses BF16 through PyTorch's automatic mixed precision path on CUDA. The test restores a fresh Trainer from the step 250 file, compares each restored parameter, and runs to completion. The CPU test also compares the final weights and telemetry bytes against uninterrupted training. A separate injected NaN gradient left the model, BatchNorm buffers and optimizer state unchanged while advancing row and FLOP counts.

### FLOP accounting

The trainer schedules each cut on an integer row budget. It rounds the run down to the largest compatible multiple below 99.65% of the requested ceiling. The cumulative charge equals student rows times base cost, plus rows with live MTP and CPL times their respective costs and actual teacher rows times forward cost. Teacher rows use at most 0.50% of the planned spend. The smoke profile charges 4.14 GFLOPs per student row, 0.276 for MTP, 0.138 for CPL and 1.38 per teacher row. The CLI instead reads Session 3's final-depth all-real-experts audit, divides the row cost into 120 units, and reserves two for MTP, one for CPL and 40 for each teacher pass, in addition to the 120-unit base.

The percentages are exact on the declared ledger. Actual matrix operations vary with expert traffic, usable anchors and the auxiliary gradient probe. `flops_ext_audit_cum` comes from PyTorch FlopCounterMode over student forward and backward, teacher forwards and gradient probes. It excludes optimizer arithmetic and unsupported operations. The 6ND field is a separate comparison. Before each step the trainer checks the actual subtotal plus that step's planned charge against the ceiling. It checks observed costs again before applying the update. A new model requires a conservative profile. Underpricing a batch can exhaust the allowance during computation.

## Infrastructure

The public RunPod GraphQL catalog returned $5.29/hr for H200 SXM and $8.99/hr for B200. No listed datacenter with network volume support reported High stock of both. The check used storage support because [RunPod limits pod network volumes to Secure Cloud](https://docs.runpod.io/storage/network-volumes). The latest check was at 23:56 Madrid time on 31 December 2026. The environment had no RUNPOD_API_KEY and the local TOML apikey was empty. The CLI returned a nonzero status after printing the public result. Account access and balance remain unverified.

No pod was provisioned and no files were uploaded. Bash tests replaced all external actions and observed upload followed by removal on success, timeout and failed upload. The generated plan sets a three-hour Mini or six-hour Golfo training timeout, a bounded upload and three removal attempts. It requires a working runpodctl, hf, timeout, a scoped HF_TOKEN and HF_REPO. The trap cannot guarantee deletion after a host failure or loss of API access.

The evaluation runner covers all five checkpoints. Its dry run and simulated subprocess tests passed. Once the classifier and training settings were fixed, I checked argument names against the official tool source. I did not run held-out evaluation or submit results. The sibling PR149 module expects Phase 0 normalized FP32 predictions. A raw LM checkpoint requires the matching verification adapter.

## Engineering checks

The original implementation commit is `d0aed07`. Git verified its SSH signature. After the council fixes all 98 CPU and offline checks passed. Ruff passed lint and formatting. The configured cross-vendor review model was unavailable.

| Applied pstack principle | Concrete decision |
|---|---|
| Prove It Works | Reopen the NPZ, run the actual GPU training loop and inspect checkpoint tensors. |
| Boundary Discipline | Validate metadata at load and redact network errors at the CLI. |
| Fix Root Causes | A regression fixture reproduced the missing Arrow offsets on fixed-size lists. Read lengths through Arrow compute for both list types. |
| Subtract Before You Add | Accumulate the three weighted snapshots in one tensor per parameter. |
| Type System Discipline | Represent FLOP prices, steps and training configuration with frozen dataclasses. |

## Reproduction

Run these commands from the worktree with the shared environment. The local interpreter reports Python 3.11.15 and PyTorch 2.11.0+cu128. Use a fresh smoke directory for each run.

```powershell
$py = "../../.venv/Scripts/python.exe"
$train = "../../artifacts/train"
$shard = "../../datos/data/train-00000-of-00004.parquet"
$tokenizer = "../../parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json"
& $py -m train.dist_align --shard $shard --tokenizer $tokenizer --output "$train/minigolfo_500k_distalign.npz"
& $py -m pytest -q
& $py -m pytest -q -s tests/test_hybrid_optim.py -k row_adam_vs_fp32
& $py -m ruff check
& $py -m tests.test_trainer_smoke "$train/s4-replay"
& $py -m infra.runpod_launch --check-stock
& $py -m infra.runpod_launch --plan-pod --track mini
```

For the full model, integrate Session 3 and supply its FLOP audit. The CLI trains the final topology at fixed depth and reads the first 500,000-row shard for either preset. A four-shard Golfo run and automatic UpLoop growth are outside this run. The optimizer exposes a state reset for new parameters. The optional `--ppmi` flag loads the spectral tables. Both `--canonical` and `--rho` require the corresponding Phase 0 code.

```bash
python -m train.train_quijote --track mini --shard "$SHARD" --tokenizer "$TOKENIZER" \
  --alignment "$ALIGNMENT" --audit "$AUDIT" --output "$RUN"
python -m infra.eval_all --repo "$OFFICIAL_REPO" --run "$RUN" --output "$EVAL" \
  --baseline "$BASELINE_EVAL" --metadata "$METADATA_JSON" --name quijote-x \
  --pr149 "$LAB/phase0/verify_pr149.py" --codigo-revisado --dry-run
```

Use `--resume` with the original training arguments and run directory. The private resume file includes optimizer, RNG, telemetry and cooldown state. The public model exports use safetensors. No training metadata archive or resume state is needed to load the exported model.
