# Session 6 · Phase 0 v2

## Results

**Baseline reached 1.132464922 BPB**, improving by 36.298042 mBPB over raw. That exceeds the target gain of 22–35 mBPB. Static S1 contributed 12.031520 mBPB after RLS and Newton. The document experts and adaptive mixing together added 19.723228 mBPB.

**Pícaro v6 reached 0.938286950 BPB**, 0.086950 mBPB above the supplied Minigolfo reference of 0.9382. It did not beat that score. The signed gain versus raw was +0.980350 mBPB. Static S1 improved the frozen mirror check by 1.515447 mBPB but cost 0.308097 mBPB on the official set. RLS was disabled and morphology and all document experts received zero prior. Adaptive mixing on the neural and FM predictions alone gained 1.125590 mBPB over s4 and left s8 ahead of s3 by 0.817494 mBPB.

Both final systems improved over raw in all four languages and all ten position bins. All 5,000 paired bootstrap replicates favored each final system over its raw model. The Pícaro interval concerns the raw comparison only. The leaderboard reference has no paired observations in this analysis.

## Evaluation protocol

All runs used the lab virtual environment, PyTorch 2.11.0+cu128 and an RTX 5070 Ti Laptop GPU. CUDA jobs acquired the shared `CervantesLab/artifacts/gpu.lock`. No backbone optimizer steps or additional backbone training were used. Index construction, covariance fitting, hyperparameter search and online prediction still cost compute.

Only `datos/data/train-00000-of-00004.parquet` supplied training tokens. The three calibration indexes were built from rows 0 through 374,999 in `artifacts/phase0/cal375k`. The earliest selected mirror row was 385,007. This verifies disjoint row IDs. Repeated text across different rows remains possible. All official runs use frozen settings. The existing 500,000-row tables enter only at final export for active experts.

The mirror used 700 tune documents (533,684 targets) and 300 other check documents (237,317 targets), up to 1,000 tokens each. Document starts at a packed row boundary skip leading partial UTF-8 bytes. Six tune fragments had one such byte. The first prediction uses EOS, and the last token is scored. Only the intervening 999 transitions update weights in a full window. Padding contributes neither bits nor bytes. BPB weights ES, CA, GL and EU by 0.4, 0.2, 0.2 and 0.2. The 200-document screen used language and source quotas.

At each checkpoint, whitening used length 512 on 30,000 baseline rows and 12,000 Pícaro rows. The fit adds a 1% mean-eigenvalue ridge and retains 128 leading axes aligned with the effective readout. Pícaro uses its head plus the projected composed morphology matrix. Its packed versus direct hidden-state probes differed by at most 1.91e-6 at ck_050 and 3.81e-6 at ck_100.

### Implementation and signed history

| Commit | Scope | Files |
|---|---|---|
| `89760ee` | B1, B3, B5. Minimum suffix length, no order zero, morphology smoothing and disjoint builds | `phase0/{cal_indexes,fm_index,_fm_fallback,morph_trie,causal_dawg}.py`, `phase0/native/{fm_query,morph}.cpp`, `tests/test_{causal_dawg,fm_index,morph_trie}.py` |
| `ff657b3` | A1–A8, B2–B4. Shared root and lock, normalized finite output, CPU-owned indexes, portable exports, fallback handling, head capture, projections, recency counts and mixer | `phase0/{runtime,gpu_lock,wrapper,whiten,chunked_rls,causal_unigram,meta_mixer,bench_rls,verify_pr149,__init__}.py`, `tests/test_{chunked_rls,meta_mixer,pr149_suite,unigram}.py` |
| `91c870e` | B2. Register-resident CUDA gains and synchronized readout benchmark | `phase0/{chunked_rls,bench_rls}.py`, `tests/test_{chunked_rls,pr149_suite}.py` |
| `28e7f63` | B6. Full-document coverage, staged search, scalar evidence, early-position constraint and frozen check | `phase0/{calibrate,dev_mirror,grids,mirror_scores,simplex}.py`, `tests/test_dev_mirror.py` |
| `fed5ebc` | A8 and official harness. Offline allowlist, verifier count, strict gate and paired diagnostics | `phase0/{benchmark,isolated,verify_quijote,position,results}.py` |
| `d3acb1b` | Quijote-X batch independence across EOS cuts | `phase0/wrapper.py` |
| `11a364d` | Separate export from offline verification and reject stale exports before evaluation | `phase0/benchmark.py`, `tests/test_pr149_suite.py` |
| `896677a` | Create the isolated directory after acquiring the GPU lock | `phase0/benchmark.py`, `tests/test_pr149_suite.py` |

The wrapper registers the DFA and physical CPU indexes before loading tensors. RawFM Short and Long share a single raw index. Explicit CUDA device maps for indexed models and Pícaro load on CPU first, then transfer the neural layers. The wrapper and whitening code capture the input to the readout head. The public exports include the document experts, which run outside autocast. In the CUDA paths, the RLS and mixer kernels fall back on compilation errors and Newton clips the negative logit offset at −10,000. Zero-prior experts are skipped.

### Numerical choices

- The final mixture is masked once and falls back to the supported neural distribution on empty rows. The log of FP32 `tiny` still exponentiates to positive mass. After the floor and 64-position normalization, illegal entries receive finite −10,000 so their FP32 exponentials are exactly zero.
- For fractional unigram counts a type can surrender at most its remaining count. The neural backoff receives the sum of `min(count, discount)` plus the concentration, divided by total count plus concentration. This matches the requested expression whenever every positive count exceeds the discount.
- The ridge scale is folded into the centered projection, equivalent to starting precision at identity divided by the ridge. Zero momentum skips its matrix and both related products. The scalar projection test and token-by-token parity checks use absolute tolerance 1e-5.
- Soft-Bayes consumes each expert's unmasked observation. Final DFA normalization also needs the legal mass of each expert. The search therefore keeps two scalar arrays, target likelihoods and legal masses, instead of caching vocabulary distributions. The weighted static likelihood gets 200 EM iterations. This is a finite-iteration estimate. The final ratio of weighted target mass to weighted legal mass generally has no convex global guarantee. The grid, refinements and elimination score that ratio. A heldout result never selects a setting.

### Latency and memory

`python -m phase0.bench_rls` alternated the Session 2 implementation at `685955d`, rank 64 with zero momentum, and the unigram on seeded 4 × 1,000 × 16,384 FP32 tensors, hidden size 768. Two warmups preceded five synchronized in-place measurements per condition. Inputs were restored outside the interval. Each output had to change and stay finite. Extra bytes measure peak allocated GPU memory above live inputs.

| Module | Zeros median ms [range] | Random median ms [range] | Extra bytes |
|---|---:|---:|---:|
| Session 2 RLS | 273.81 [265.36, 275.53] | 264.01 [263.03, 269.40] | 228,610,048 |
| Projected RLS | 31.42 [29.59, 35.61] | 31.06 [30.67, 32.48] | 49,507,840 |
| CausalUnigram | 2.56 [2.48, 2.68] | 1.30 [1.28, 1.39] | 45,056 |

Session 2 previously reported 268.15 ms on zeros. The paired rerun shows an 8.50× random-input speedup. In a separate profile the 32 sequential feedback calls consumed 22.12 of 31.12 ms. Those calls alone exceed the 15 ms target. The requested 25–40× improvement and sub-millisecond unigram latency were missed. The unigram met its 4 MB scratch target. The frozen baseline chose nonzero momentum, so the zero-momentum microbenchmark does not represent its end-to-end latency.

### Verification

The initial suffix tests reproduced 14 failures before the fix. All 55 focused index, portability and DAWG tests then passed. The repository suite was split to avoid nested GPU locks. The final CPU run passed 313 tests in 197.39 seconds with nine GPU cases deselected and two additional CUDA variants disabled. Eleven CUDA tests passed separately, including the opt-in Phase 0 tests with `PHASE0_TEST_CUDA=1` and the self-locking Quijote-X and export probes. The grouped expert smoke test issued a PyTorch mixed-dtype RMSNorm warning. Ruff checked the entire worktree for lint and formatting errors.

The isolated loader used `python -I`, a fresh offline HF module cache and only `config.json`, `*.safetensors*` and `*.py`. It confirmed that `phase0` was unavailable, loaded through `AutoModelForCausalLM.from_pretrained` with `trust_remote_code=True`, rejected missing, unexpected or mismatched tensors and checked that every physical index buffer stayed on CPU. The verifier's `contar_parametros` counts all serialized tensor elements, including integer buffers. Direct relative imports expose transitive dependencies to the HF loader.

After a long GPU wait, Windows rejected the temporary verifier working directory for Pícaro s8 with error 267. This happened before the verifier process started. A regression test confirmed that the earlier implementation exposed temporary links throughout the wait. The retry created those links only after acquiring the lock and used the same prepared checkpoint.

The tiny HF and Quijote-X reload tests included all eight experts. The Quijote-X CPU reload showed 9.54e-7 logit drift with identical weights, so reload agreement allows 1e-5 for that model. All causality comparisons remain exact. The full CUDA proxy used a real tiny Quijote-X with Chorus, four 512-token training rows for whitening and 128 rows for its three physical indexes. The first EOS-neighbor probe differed by 3.81e-6. Isolating Quijote-X rows fixed it. The isolated rerun counted 8,723,542 elements and had zero future, batch, EOS-neighbor, reset and state differences, finite output, maximum logsumexp error 4.77e-7 and 1,696,653,824 bytes for both memory probes (ratio 1.0).

## Calibration at ck_050

The search used 15 bias settings, 192 weight settings, local bias refinement, 81 Newton settings and 209 solo expert settings. The early-position guard applied to Newton. The 35 Soft-Bayes candidates were followed by three coordinate rounds and removal of experts costing less than 0.05 mBPB to drop. The frozen file was written before the single check pass. Stage 4 uses the retained neural and index priors renormalized with no online mixing. Stage 8 activates the retained document experts and online mixture.

### baseline

|Split and stage|ES|CA|GL|EU|Weighted|Positions 0–99|
|---|---:|---:|---:|---:|---:|---:|
|tune Raw|0.892194851|1.254504209|1.108988452|1.208487530|1.071273979|1.232309254|
|tune + DFA|0.890901822|1.252077711|1.107130405|1.204800842|1.069162520|1.229778925|
|tune + selected RLS / Newton|0.886733369|1.246957216|1.102405001|1.196940432|1.063953877|1.229594932|
|tune + static S1|0.847179917|1.202582168|1.055796916|1.133833940|1.017314572|1.145642882|
|tune Full v2|0.831578684|1.183131952|1.039603844|1.116004100|1.000379453|1.139001432|
|check Raw|0.812395501|1.059122677|1.115862503|0.827454048|0.925446046|1.262042432|
|check + DFA|0.811341353|1.056870495|1.113816871|0.825342878|0.923742590|1.259367686|
|check + selected RLS / Newton|0.807479435|1.051283769|1.108628959|0.820156386|0.919005597|1.258678047|
|check + static S1|0.775260391|1.001223872|1.054956346|0.771564305|0.875653061|1.171723753|
|check Full v2|0.763032616|0.987053931|1.037349131|0.759217576|0.861937174|1.165699439|

RLS used `rank=64` `eta_b=0.2` `gamma_b=1.0` `eta_w=0.7` `lambda_rls=64.0` `gamma_w=0.995` `beta_m=0.5` `warmup=16`. Newton used `beta0=1.0` `h0=256.0` `gamma_beta=1.0` `lambda_beta=2.0`. Soft-Bayes used `eta_sb=0.1` and `alpha_fs=0.005`.

|Expert|Solo setting|Screen blend|Screen BPB|Frozen prior|
|---|---:|---:|---:|---:|
|Neural|Selected readout|—|—|0.504619958|
|raw_fm_short|min_order=2, max_order=7, discount=0.75, theta=1.0|0.205952|0.889995521|0.216772357|
|raw_fm_long|min_order=5, max_order=1000, discount=0.7, theta=1.0|0.401114|0.907131397|0.115304727|
|canon|min_order=2, max_order=1000, discount=0.75, theta=1.0|0.189962|0.893372866|0.039947401|
|morph|theta_morph=0.0|0.121868|0.924264513|0.017103559|
|dawg|min_order=1, discount=0.65, theta=1.0|0.101913|0.924649725|0.044991118|
|unigram|alpha_0=64.0, rho_uni=0.995, d_uni=0.0|0.003784|0.927950471|0.000000000|
|cache|theta_c=16.0, lambda_rec=0.0, kappa_c=256.0|0.052595|0.924368980|0.061260881|

### picaro-v6

|Split and stage|ES|CA|GL|EU|Weighted|Positions 0–99|
|---|---:|---:|---:|---:|---:|---:|
|tune Raw|0.696247616|0.970472128|0.846624545|0.927735338|0.827465449|0.972551341|
|tune + DFA|0.696219187|0.970406082|0.846589359|0.927688182|0.827424400|0.972465153|
|tune + selected RLS / Newton|0.695776287|0.969731568|0.846164628|0.926848380|0.826859430|0.971372994|
|tune + static S1|0.694291925|0.968820194|0.844764171|0.925334720|0.825500587|0.967911717|
|tune Full v2|0.693327875|0.967942996|0.843889955|0.924493132|0.824596367|0.967357929|
|check Raw|0.638888525|0.805508071|0.853227664|0.629550306|0.713212618|0.999995651|
|check + DFA|0.638862430|0.805451102|0.853189143|0.629519547|0.713176931|0.999905902|
|check + selected RLS / Newton|0.638406706|0.805010550|0.852780213|0.629022750|0.712725385|0.998863575|
|check + static S1|0.637048813|0.803130890|0.851413548|0.627407629|0.711209938|0.995157538|
|check Full v2|0.636266547|0.802333908|0.850586023|0.626783748|0.710447355|0.994560405|

RLS was disabled by the full tune comparison. Newton used `beta0=0.98` `h0=256.0` `gamma_beta=1.0` `lambda_beta=8.0`. Soft-Bayes used `eta_sb=0.3` and `alpha_fs=0.04`.

|Expert|Solo setting|Screen blend|Screen BPB|Frozen prior|
|---|---:|---:|---:|---:|
|Neural|Selected readout|—|—|0.961059322|
|raw_fm_short|min_order=1, max_order=7, discount=0.4, theta=1.0|0.012102|0.719926637|0.015430636|
|raw_fm_long|min_order=5, max_order=1000, discount=0.3, theta=0.25|0.018029|0.720540676|0.014211653|
|canon|min_order=2, max_order=1000, discount=0.4, theta=1.0|0.011806|0.720098271|0.009298389|
|morph|theta_morph=0.0|0.003597|0.720922205|0.000000000|
|dawg|min_order=3, discount=0.45, theta=12.0|0.005288|0.720973352|0.000000000|
|unigram|alpha_0=16.0, rho_uni=0.98, d_uni=0.0|0.000000|0.720976720|0.000000000|
|cache|theta_c=32.0, lambda_rec=0.4, kappa_c=256.0|0.000265|0.720973046|0.000000000|

## Official evaluation at ck_100

The official `spanislm_bpb_heldout` runs each scored 600 samples (159 ES, 117 CA, 138 GL, 186 EU) with a 1,000-token window. Lower BPB is better. The tables give language-weighted scores for the full set and each source. Seconds come from `lm_eval` and exclude the lock wait, offline verification and diagnostics. Pícaro used batch 4 for the adapted runs after memory pressure at batch 8. Separate export and verifier processes limited host memory use. Identical Pícaro shards used hard links to save disk space.

|Stage|Components|
|---|---|
|raw|Unadapted readout|
|s1|Add DFA support|
|s3|Add selected RLS and Newton on baseline, Newton alone on Pícaro|
|s4|Add frozen static S1 blend|
|s8|Full selected system with Soft-Bayes|

Each paired gain subtracts the second score from the first. Positive values favor the second stage. The intervals and probability estimates use 5,000 paired bootstrap replicates. A value of 1.0000 means all replicates improved. The last column reports the diagnostic after excluding the top five. All diagnostic validations returned zero errors. The positional rows are weighted BPB from the separate positional run at batch 4.

Each checkpoint passed isolated PR #149 verification before scoring. Every load reported zero missing, unexpected or mismatched tensors and no loading errors. All outputs were finite FP32. Every `future_diff`, `batch_diff`, `batch_eos_diff`, `state_leak` and `eos_reset` was exactly 0.0. All normalization errors were below 1e-5. Baseline s8 exceeded the tighter 5e-7 goal. The GPU peaks and probe times below come from the verifier's 16 × 1,000 zero and unique inputs. The VRAM ratio divides the unique peak by the zero peak. The harness did not record a separate end-to-end CUDA peak.

### baseline

#### Official BPB

|Stage|ES|CA|GL|EU|Weighted|Wiki|Gazette|Batch|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|raw|1.049109098|1.173502167|1.229706781|1.342387677|1.168762964|1.217798265|0.946064007|8|125.305|
|s1|1.048228264|1.172221989|1.228069175|1.340067505|1.167363039|1.216286194|0.945145739|8|79.519|
|s3|1.046677528|1.169455368|1.224069937|1.334217990|1.164219670|1.213430372|0.940115525|8|105.038|
|s4|1.039862278|1.166466133|1.214898225|1.299851835|1.152188150|1.202258433|0.925645838|8|181.324|
|s8|1.021709888|1.144557356|1.189713844|1.284633635|1.132464922|1.183458785|0.899827887|8|187.122|

#### Paired comparisons

|Comparison|Gain (mBPB)|Paired 95% interval (mBPB)|P(gain > 0)|Winner changed excluding top 5|
|---|---:|---:|---:|---:|
|raw → s1|+1.399925|[1.338952, 1.463353]|1.0000|No|
|s1 → s3|+3.143369|[2.705329, 3.585219]|1.0000|No|
|raw → s3|+4.543294|[4.090600, 5.014375]|1.0000|No|
|s3 → s4|+12.031520|[10.009407, 13.894343]|1.0000|No|
|raw → s4|+16.574814|[14.695318, 18.346372]|1.0000|No|
|s4 → s8|+19.723228|[18.333696, 21.103614]|1.0000|No|
|raw → s8|+36.298042|[33.919256, 38.645758]|1.0000|No|

#### BPB by position

|Position|raw|s1|s3|s4|s8|
|---|---:|---:|---:|---:|---:|
|0–99|1.282000401|1.280240796|1.280444710|1.243239958|1.233977403|
|100–199|1.175247073|1.173851066|1.173133983|1.156981791|1.143398789|
|200–299|1.156230278|1.154840356|1.152776302|1.139846031|1.123290513|
|300–399|1.151558279|1.150251459|1.147691875|1.139520408|1.120787026|
|400–499|1.151039092|1.149705914|1.146405031|1.139079536|1.118881719|
|500–599|1.154169450|1.152843897|1.149326373|1.139686139|1.119465355|
|600–699|1.145995788|1.144624386|1.140185289|1.134173331|1.110394866|
|700–799|1.146357888|1.145045672|1.139510886|1.134191656|1.108542950|
|800–899|1.137823646|1.136501287|1.130475639|1.126683414|1.098968236|
|900–999|1.157159876|1.155756023|1.149358657|1.145149443|1.115132868|

#### Isolated verification and peak CUDA allocation

|Stage|Tensor elements|Max logsumexp error|Zeros bytes|Unique bytes|Ratio|Zeros s|Unique s|
|---|---:|---:|---:|---:|---:|---:|---:|
|raw|98,327,808|4.76837158e-07|1,721,970,176|1,721,970,176|1.0|0.5131|0.5050|
|s1|102,739,712|2.38418579e-07|1,755,792,896|1,755,792,896|1.0|0.5231|0.5236|
|s3|102,739,712|4.76837158e-07|1,755,811,328|1,755,811,328|1.0|0.8610|0.9038|
|s4|368,336,995|4.76837158e-07|2,284,316,160|2,284,316,160|1.0|0.9822|1.2833|
|s8|368,336,995|7.15255737e-07|2,548,629,504|2,548,629,504|1.0|1.0361|1.2149|

### picaro-v6

#### Official BPB

|Stage|ES|CA|GL|EU|Weighted|Wiki|Gazette|Batch|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|raw|0.858300739|0.931468908|0.987410256|1.060855858|0.939267300|0.985958898|0.726921427|8|431.638|
|s1|0.858278797|0.931431747|0.987389168|1.060817721|0.939239246|0.985928484|0.726902563|4|340.471|
|s3|0.858217354|0.931353950|0.987191440|1.060542118|0.939104443|0.985725388|0.727060452|4|306.322|
|s4|0.858685321|0.932606183|0.987170942|1.059914933|0.939412540|0.985930911|0.727999669|4|524.353|
|s8|0.857642740|0.931045665|0.985964951|1.059138652|0.938286950|0.984898525|0.726359001|4|530.328|

#### Paired comparisons

|Comparison|Gain (mBPB)|Paired 95% interval (mBPB)|P(gain > 0)|Winner changed excluding top 5|
|---|---:|---:|---:|---:|
|raw → s1|+0.028054|[0.024903, 0.031484]|1.0000|No|
|s1 → s3|+0.134803|[0.085329, 0.186806]|1.0000|No|
|raw → s3|+0.162857|[0.112803, 0.214405]|1.0000|No|
|s3 → s4|-0.308097|[-0.558317, -0.060330]|0.0082|No|
|raw → s4|-0.145240|[-0.406151, 0.114283]|0.1350|No|
|s4 → s8|+1.125590|[1.029765, 1.229186]|1.0000|No|
|raw → s8|+0.980350|[0.778943, 1.185758]|1.0000|No|
|s3 → s8|+0.817494|[0.622461, 1.014083]|1.0000|No|

#### BPB by position

|Position|raw|s1|s3|s4|s8|
|---|---:|---:|---:|---:|---:|
|0–99|1.036131592|1.036084288|1.035764775|1.035077560|1.034490667|
|100–199|0.944878410|0.944856488|0.944744883|0.944963210|0.944003182|
|200–299|0.929473712|0.929452605|0.929399139|0.929536653|0.928494896|
|300–399|0.925400419|0.925373793|0.925317997|0.925968680|0.924815589|
|400–499|0.926922005|0.926894453|0.926730291|0.927246644|0.926021036|
|500–599|0.926401921|0.926376370|0.926203571|0.926991963|0.925617870|
|600–699|0.919507310|0.919480781|0.919432839|0.919816268|0.918430404|
|700–799|0.919477280|0.919451777|0.919303152|0.919727245|0.918435631|
|800–899|0.912992410|0.912970076|0.912878139|0.913382583|0.912160280|
|900–999|0.924202611|0.924167148|0.924008457|0.924428247|0.923208035|

#### Isolated verification and peak CUDA allocation

|Stage|Tensor elements|Max logsumexp error|Zeros bytes|Unique bytes|Ratio|Zeros s|Unique s|
|---|---:|---:|---:|---:|---:|---:|---:|
|raw|1,950,203,303|4.76837158e-07|9,026,833,920|9,026,833,920|1.0|1.8885|45.7317|
|s1|1,954,615,207|4.76837158e-07|9,060,656,640|9,060,656,640|1.0|1.9112|31.7016|
|s3|1,954,615,207|4.76837158e-07|9,060,656,640|9,060,656,640|1.0|1.9886|2.5759|
|s4|2,201,299,489|4.76837158e-07|9,060,657,152|9,060,657,152|1.0|2.3507|40.9139|
|s8|2,201,299,489|4.76837158e-07|9,060,657,152|9,060,657,152|1.0|2.8807|42.9822|

## Artifacts

The lab stores results under `artifacts/phase0/v2/{baseline,picaro-v6}/`. Each directory contains `calibration.json`, `frozen_v2.json`, the final stage 8 export, official run directories, `verify_*.json`, `position*.json`, `*_diagnostico_bpb.json` and `*_bootstrap_pareado.json`. I checked the four earlier Pícaro exports against the frozen configurations before the wait. Those four checkpoint directories were absent at final review. Their official scores, gate records, positional reports and paired results remain available. The parent directory holds `mirror.json`, `rls_benchmark.json` and `verify_quijote.json`. The repository contains code, tests and this report. The signed commits exclude model files and sample data.
