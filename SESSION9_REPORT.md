# Session 9 · Phase 0 v3 CPU audit

Work started at `11a364d` on `feat/phase0-v3-sota`. All Python commands used the lab virtual environment (Python 3.11.15, PyTorch 2.11.0) with `CUDA_VISIBLE_DEVICES=-1`, `PHASE0_TEST_CUDA=0`, and four OpenMP and MKL threads. No lab GPU lock was acquired. No held-out exam data was read. The trained Quijote-X and iberia-marea checkpoints remain uncalibrated. No BPB gain is claimed.

## Readout

Each output at input position t predicts the next token. EOS starts a fresh window and clears the document readers. All five v3 switches default to false. With `eval_row_isolated=True`, evaluation sends one row through the backbone at a time. Quijote-X retains its v2 single-row path.

* **GBMC** scores earlier endpoints up to 1,000 tokens away. Local Smith-Waterman paths are bounded to 12 edit steps, which also bounds diagonal displacement. Rewards are 3 for exact, 2 for S1 canonical and 1 for a shared lowercase four-letter stem. Mismatches cost 2 and gaps cost 1.5. Only matched endpoints vote. Squared alignment scores decay with lag over 256 tokens. Fixed-point votes sum exactly in FP32 before normalization in the first occurrence slot. On a miss the standalone distribution equals the base, and the mixer excludes the copy weight. The tokenizer yielded 12,503 canonical and 9,018 stem classes.
* **DT-CLDA** normalizes centered hidden states after a rank-64 projection. On observing the current token it writes the previous key and current latent value. The gate uses the previous prediction's surprise relative to entropy. Decays of 0.70 and 0.985 multiply nonexpansive rank-one corrections. A triangular solve computes intra-chunk innovations, carrying the two memories between 64-token chunks. The output maps directly to vocabulary logits. Supply the v2 whitening mean or call `TrainSlice.fit_center` before training.
* **SoftBayes** averages 27 normalized readers across nine tilt vectors and inverse temperatures 0.98, 1.00 and 1.02. The posterior uses power 0.4 and completed next-token observations only. The domain reader replaces the default document unigram when enabled.
* **EG-CLR V2** selects 48 candidates by decreasing score and ascending token ID. Its 18 channels store five log probabilities (neural, long FM, DT, DAWG and domain), four log ratios against neural (short FM, canonical FM, morph and GBMC), entropy, top-two probability margin, log position, gate, alignment score, seen flag, recency, mixture log probability and normalized rank. Each ratio plus neural log probability encodes the corresponding expert score. Disabled sources fall back to neural. Two width-64 blocks with four heads compete only within a position. The zero output head starts at identity. The ensemble averages deltas before restoring top-K log mass. The tail stays unchanged before the optional final DFA mask and normalization.

## Stored elements

| Module | Learned | Persistent lookup or center |
|---|---:|---:|
| GBMC | 0 | 32,768 |
| DT-CLDA, hidden 32 | 1,050,624 | 32 |
| DT-CLDA, hidden 768 | 1,097,728 | 768 |
| DomainTilts | 0 | 147,456 |
| EG-CLR, single | 68,353 | 0 |
| EG-CLR, four folds | 273,412 | 0 |

DT-CLDA has 64 × (hidden width + 16,384) weights. The two DT rows and two EG rows are alternative configurations. The complete isolated tiny Quijote-X export with a single reranker, DFA and synthetic test indexes contained **9,387,623** elements according to `verificar.py::contar_parametros`. The tied embedding and head count once. Real FM and morph tables will change the checkpoint count.

## Train-only artifacts

Run `python -m phase0.build_tilts` using the lab interpreter. The fixed source is `datos/data/train-00000-of-00004.parquet`. The existing `train.dist_align` heads fit on its first 12,000 rows. The builder calibrates wiki propensity separately within each prefix, using only corresponding classifier outputs. A segment is wiki/gazette if either probability reaches 0.5. Histograms include all 1,001 token columns. Log odds use epsilon 1e-8, bounds ±2 and a neutral first row.

| Stratum in tensor order | 375k tokens | 500k tokens |
|---|---:|---:|
| ES wiki/gazette | 50,928,937 | 67,924,069 |
| ES web | 212,715,941 | 283,587,869 |
| CA wiki/gazette | 6,838,930 | 9,116,084 |
| CA web | 30,518,026 | 40,679,710 |
| GL wiki/gazette | 7,592,052 | 10,146,533 |
| GL web | 29,661,075 | 39,549,233 |
| EU wiki/gazette | 6,971,123 | 9,310,981 |
| EU web | 30,148,916 | 40,185,521 |
| Total | 375,375,000 | 500,500,000 |

Both files were reopened and checked for finite FP32 values, shape [9, 16384], zero neutral row and bounds. Paths are relative to the lab root. Neither file is tracked.

| Artifact | Mean | Std. dev. | Entries at −2 / +2 |
|---|---:|---:|---:|
| `artifacts/phase0/cal375k/domain_tilts_375k.safetensors` | −0.65351 | 1.15567 | 47,449 / 3,613 |
| `artifacts/phase0/domain_tilts_500k.safetensors` | −0.65299 | 1.15528 | 47,411 / 3,606 |

**Timing limits.** The cold classifier and histogram build reached 375k at 49.32 s and finished both at 55.07 s, exceeding 15 s. Reusing the globally calibrated 500k wiki cache would compromise prefix isolation. After buffer reuse, GBMC took 75.25 ms for sparse output and 113.27 ms including dense fallback on the first four training rows × 1,000 tokens (CPU medians of seven warmed runs). The 5 ms target remains unmet on CPU. GPU latency and peak allocation ratios are unmeasured.

## Training and FLOP accounting

The CPU smoke used a fresh tiny Quijote-X, GBMC, the real 375k table and four rerankers. Shard-zero rows [0, 2) supplied the center and two DT updates. Rows [2, 10) supplied cached candidate features, with each successive two-row block excluded from one fold. Each fold took two updates of three rows and evaluated only its excluded block. The loss is conditional next-token NLL on top-K hits. A tail target has no trainable mass adjustment.

| FlopCounterMode scope | Measured FLOPs | Projection for 4,000 × 1,000 tokens |
|---|---:|---:|
| DT forward/backward, tiny, 2 rows | 13,210,157,056 | 0.026420 PF |
| DT forward/backward, width 768 shape probe, 1 row | 6,793,494,528 | 0.027174 PF |
| EG forward/backward, four folds, 24 row visits | 543,670,272,000 | 0.271835 PF |
| EG excluded-block forward, 1 row | 7,587,840,000 | 0.030351 PF |
| Frozen EG feature extraction, tiny, 8 rows | 42,903,536,640 | 0.021452 PF |

At width 768 the two training projections total **0.299009 PF**. With EG validation the subtotal is **0.329360 PF**, leaving about **1.461 PF** of the supplied 1.79 PF margin before checkpoint-specific extraction, centering and other charges. The counter measures supported operations. Training audits cover model forward and backward, excluding optimizer, validation and frozen feature preparation. The helpers reject an over-budget step before optimizer mutation (0.11 PF DT, 1.2 PF EG). These projections do not certify the end-to-end budget on either trained backbone. The FP32 host candidate cache requires about 16.1 GB for 4,000 full rows including scores and int64 IDs.

For calibration, load the appropriate file's `tilts` tensor into `Phase0CausalLMWrapper.wrap(..., use_domain_tilts=True, domain_table=table)`. Enable the other readers explicitly and set `params["eg_clr"] = {"folds": 4}` for cross-validation. Use `train_dt_clda(wrapper.dt_clda, dt_slice.delta_batches(wrapper))`, freeze the readout, then `train_eg_clr(wrapper.eg_clr, eg_slice.candidate_batches(wrapper), rows=4000)` with a separate consecutive training slice and fold-independent frozen inputs. Use prefix-appropriate or block-excluded indexes. Audit frozen backbone work for each checkpoint before scheduling full training.

## Verification

The isolated test exports a nonzero reranker, DFA, shared short/long wavelet index, canonical FM, morph trie, GBMC, DT-CLDA and domain reader. A fresh `python -I` process with an offline Transformers cache and no importable `phase0` loads only the verifier allowlist. It compares a reference prediction, checks host indexes and runs the 1,000-token perturbation suite. No official evaluation task runs.

* Missing, unexpected, mismatched and error lists were empty. The verifier count matched the deduplicated state.
* Future, neighbor, neighbor EOS, EOS reset and state leak differences were all 0.0. Output was finite FP32. Maximum absolute log-sum-exp error was 9.5367431640625e-7.
* DT chunk-64 versus sequential maximum difference was 2.384185791015625e-7. The trained reranker tests enforce top-K and full normalization below 1e-6 and bitwise tail equality.
* The two existing CUDA tests that previously acquired the lab lock before checking availability now skip first when CUDA is explicitly hidden.
* Final checks passed with `python -m ruff check .`, `python -m ruff format --check .` and `python -m pytest -q`. Pytest reported **321 passed, 9 skipped** in 131.35 s on CPU.
