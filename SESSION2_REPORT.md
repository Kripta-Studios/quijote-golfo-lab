# Phase 0 causal adaptation on the RTX 5070 Ti

**Use S0.8 on the baseline and keep Pícaro v6 raw.** On the official 600-document rolling task, adaptation reduced baseline BPB from 1.16876296 to 1.16029865. On Pícaro it increased BPB from 0.93926730 to 0.93942705. Lower BPB is better.

## Evaluation protocol

I used the supplied Windows environment with Python 3.11.15, Torch 2.11.0+cu128, Transformers 4.57.6, safetensors 0.8.0 and lm_eval 0.4.13. The repository declares Python 3.12. I kept the shared interpreter. GPU jobs took the shared exclusive `artifacts/gpu.lock` and released it on exit.

The official `spanislm_bpb_heldout` v1.2 tasks cover 600 documents. The window has 1,000 tokens and the prefix ID is 1. I used the Hugging Face backend with FP32 checkpoints and logged samples. No training or calibration code reads exam data. I kept the exam and its scoring scripts unchanged.

Weighted BPB uses 40% Spanish and 20% each Catalan, Galician and Basque. I applied the same language weights within each source group and positional decile. Wiki denotes `persus_v1` and Gazette denotes `boletines_v0`. The two source columns have different byte counts by language. Their simple weighted mean need not equal the full score.

Each seconds column reports one complete harness measurement from `total_evaluation_time_seconds`. Startup, shared machine load and model loading varied. Use these numbers to estimate local run cost. They do not establish a speedup. The paired intervals use the official bootstrap with seed 20261228 and 5,000 replicates. Positive gains favor the added component. The exclusion check removes five long documents per language by byte count.

## Calibration

The fixed seed 149 sampler selected one contiguous fragment of 96 to 1,000 tokens per row from training rows 385,000 through 499,999. It split on EOS, excluded duplicate token sequences, and used disjoint rows for tune and check. The shard has Wiki and web labels. A multilingual legal regex selected Gazette proxies from web text. These are document fragments and the regex is a proxy for official bulletins.

|Split|ES|CA|GL|EU|Wiki|Gazette proxy|Tokens|
|---|---:|---:|---:|---:|---:|---:|---:|
|Tune|280|140|140|140|574|126|533,690|
|Check|120|60|60|60|246|54|237,318|

I used ck_050 for calibration and ck_100 for official measurement. The baseline uses about 250,000 rows at its midpoint. Pícaro records 379,200 prefix rows at ck_050. I fit a separate Ledoit-Wolf whitening matrix for each checkpoint on prefixes of the first 50,000 training rows, with a 1% mean-eigenvalue ridge. The baseline prefixes contain 128 tokens each.

Six joint proposals drawn with seed 101 competed on 48 tune fragments capped at 256 tokens. I scored the selected proposal on all 700 tune fragments and chose the mixture weights per stage there. I froze the resulting JSON before evaluating all 300 check fragments once. The check scores test transfer between splits. The scores across splits are not paired.

S0.5 adds the suffix model to the neural distribution. S0.6 adds the cache. S0.7 updates the readout before both memory experts. These stages use static weights. S0.8 adds Newton temperature, Soft-Bayes and Fixed-Share. The Session 1 modules were disabled throughout both ladders.

## Engineering checks

Each observed input token closes the previous prediction. Predictions issued at that position can use that observation. The wrapper starts a fresh backbone context at EOS and never updates backbone weights. The working states live inside the call. The wrapper uses at most two rows per inner forward. Returning a dense FP32 logit tensor still costs `4 × B × T × V` bytes. A batch of 16 full windows requires 1,048,576,000 output bytes before scratch space.

The independent trie tests use synthetic sequences and actual Wiki training fragments in all four languages. The RLS reference updates the full weight and momentum matrices after each observation. The chunked path uses 32-token triangular solves, sequential residuals and matrix updates at the boundary. FP32 reduction order changes rounding. The numerical criterion is maximum absolute error below 0.00001. Bitwise equality is a separate requirement for repeating an identical forward.

The optional runtime hooks accept a Session 1 DFA via `wrapper.dfa` and index modules via `wrapper.experts.extend(...)`. The DFA exposes `apply_mask(logits, ids)`. The memory modules expose `query_batch(ids, probabilities)`. A CPU smoke test loaded the real DFA, raw FM, canonical FM and morphology safetensors and produced finite [1, 12, 16384] logits with maximum normalization error 1.19e-7. The standalone checkpoint exports cover the measured stages. They do not package the optional Session 1 modules.

## Baseline

S0.8 improved weighted BPB by **0.00846431** on all 600 documents. The paired 95% interval was [0.00740305, 0.00950428]. Removing the five longest documents per language left a gain of 0.00830611. The cache made the largest incremental contribution. RLS made the smallest and took the most GPU time among the individual adaptation modules.

I used `rubenfb23/parametro-golfo-baseline` at revision `c189f59ea71dba6ea6024bca417bad80d575182a` with harness batch size 8. S0.0 used the downloaded model. S0.5 through S0.8 used standalone Hugging Face exports. The export check compared every persistent tensor against the reloaded checkpoint.

|Stage|ES|CA|GL|EU|Weighted|Wiki|Gazette|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S0.0|1.04910910|1.17350217|1.22970678|1.34238768|1.16876296|1.21779826|0.94606401|63.11|
|S0.5|1.04772831|1.17218137|1.22680154|1.33897257|1.16668242|1.21567230|0.94406874|129.73|
|S0.6|1.04575704|1.16922696|1.22180038|1.33432396|1.16337307|1.21257131|0.93963364|103.48|
|S0.7|1.04558207|1.16897497|1.22140916|1.33397221|1.16310410|1.21237378|0.93893909|233.79|
|S0.8|1.04288280|1.16607868|1.21841774|1.33123123|1.16029865|1.20982273|0.93478669|231.02|

|Step|BPB gain|95% paired interval|P(gain > 0)|Winner changed without top 5|
|---|---:|---:|---:|---|
|S0.0 to S0.5|0.00208054|[0.00166966, 0.00247271]|1.0000|False|
|S0.5 to S0.6|0.00330935|[0.00274958, 0.00381226]|1.0000|False|
|S0.6 to S0.7|0.00026898|[0.00023067, 0.00031035]|1.0000|False|
|S0.7 to S0.8|0.00280545|[0.00250541, 0.00312442]|1.0000|False|

|ck_050 split|S0.0|S0.5|S0.6|S0.7|S0.8|
|---|---:|---:|---:|---:|---:|
|Tune|1.07133026|1.06839362|1.06447904|1.06397643|1.06102607|
|Check|0.92545952|0.92324206|0.91968347|0.91921612|0.91688016|

The selected discount was 0.45 with concentration 4. Cache temperature was 16, recency 0.1 and warmup 256. The RLS weight and bias rates were 0.1 and 0.01, with decay 0.995, momentum 0.5, ridge 128 and forgetting factor 1. Newton used initial inverse temperature 1.02, damping 512 and no forgetting. The Soft-Bayes rate was 0.1 and the fixed share was 0.02. The neural and DAWG priors were [0.98, 0.02] at S0.5. The neural, DAWG and cache priors were [0.915, 0.005, 0.08] thereafter.

## GPU workspace

I measured in-place updates on four 1,000-token rows with 768 hidden features and a 16,384-token vocabulary. I restored inputs outside the timed interval, warmed up each module, and synchronized before and after each of five repetitions. Peak bytes are the increase in PyTorch allocated memory above the resident inputs and buffers. The zeros and random peaks matched within each module.

|Module|Extra peak bytes|Zeros median ms [range]|Random median ms [range]|
|---|---:|---:|---:|
|DAWG|34,948,096|6.20 [6.00, 6.87]|6.79 [6.53, 7.29]|
|Cache|39,100,928|3.65 [3.57, 4.49]|5.53 [5.36, 5.75]|
|RLS|228,741,120|268.15 [264.90, 294.54]|275.65 [267.97, 277.60]|

RLS still materializes two dense FP32 readouts per row. Their updates account for substantial memory traffic at each chunk. The measured timings exceed the blueprint estimates. The code uses FP32 GEMMs and does not enable TF32 to obtain Tensor Core throughput.

## Baseline positional results

Each of the ten official positional runs processed 1,291,570 tokens covering 4,643,844 bytes. Weighted BPB from the positional script agreed with the matching harness score to within 3.36e-8. The local launcher registered the wrapper with Transformers because the official script does not set `trust_remote_code`. Every stage improved every decile.

|Position|Raw|S0.5|S0.6|S0.7|S0.8|Raw to S0.8 gain|
|---|---:|---:|---:|---:|---:|---:|
|0 to 99|1.28200040|1.28157001|1.28005277|1.27989835|1.27875050|+0.00324990|
|100 to 199|1.17524707|1.17449743|1.17314962|1.17292022|1.17105807|+0.00418900|
|200 to 299|1.15623028|1.15482749|1.15301326|1.15272317|1.15028564|+0.00594464|
|300 to 399|1.15155828|1.15006324|1.14775390|1.14749553|1.14491697|+0.00664131|
|400 to 499|1.15103909|1.14898321|1.14629399|1.14599495|1.14313557|+0.00790352|
|500 to 599|1.15416945|1.15228420|1.14980647|1.14953616|1.14655578|+0.00761367|
|600 to 699|1.14599579|1.14332060|1.13907237|1.13877854|1.13541987|+0.01057592|
|700 to 799|1.14635789|1.14259382|1.13734988|1.13704271|1.13342207|+0.01293582|
|800 to 899|1.13782365|1.13385640|1.12711404|1.12677116|1.12284799|+0.01497565|
|900 to 999|1.15715988|1.15302001|1.14534594|1.14505304|1.14041024|+0.01674964|

## Pícaro v6

I used `Mindcraft/picaro-v6-minigolfo-s101` at revision `095a4d01d70f5f056398ed2e9ae6b54c0b7ed2f7` with harness batch size 4. Only ck_050 and ck_100 were needed. Each whitening estimate used 32-token training prefixes. The two anchors selected the same joint proposal. Pícaro selected much less weight on the new experts, [0.995, 0.005] at S0.5 and [0.993, 0.005, 0.002] thereafter. Those are the minimum nonzero expert weights in the search grid. The check scores failed the monotonicity criterion. The raw checkpoint won both splits.

|ck_050 split|S0.0|S0.5|S0.6|S0.7|S0.8|
|---|---:|---:|---:|---:|---:|
|Tune|0.82776995|0.82829878|0.82836811|0.82847150|0.82793499|
|Check|0.71331895|0.71379748|0.71385697|0.71392208|0.71338951|

### Fitting the backbone and restoring repeatability

All Pícaro stages use the same FP32 inference adapter. S0.0 disables all Phase 0 experts. The checkpoint's phrase index stays in host memory because its lookup uses NumPy. The router packs selected tokens into 64-row tiles to avoid replicating a weight matrix per token. On 128 input tokens, the maximum hidden-state difference from direct expert selection measured 1.91e-6 at ck_050 and 3.81e-6 at ck_100. All stages share the same frozen weights.

The first raw GPU integrity run detected 1.91e-6 of drift even on identical inputs. The future and batch probes also differed by 1.91e-6 and the EOS probe by 9.54e-7. I traced this to unordered sums of duplicate pointer and phrase keys. The adapter now groups identical keys and sums in a fixed order within the Pícaro call. I kept the original ck_050 calibration and restarted the official ladder from S0.0. The following official results use the corrected adapter throughout. The calibration table above predates the reduction fix.

### Official results

**Keep raw Pícaro.** Its 0.93926730 BPB reproduces the published 0.9393. S0.8 was the best adapted stage at 0.93942705, which is **0.00012705 above 0.9393** and **0.00015975 above measured raw**. The paired 95% interval for the increase was [0.00011280, 0.00020339]. Removing the five longest documents per language left an increase of 0.00014414. RLS and the online mixer recovered much of the loss from the extra copy experts. The small gains on Gazette and Basque did not offset losses elsewhere. Pícaro already includes pointer, n-gram and phrase mechanisms. This experiment measures the incremental value of the stack on top of them.

|Stage|ES|CA|GL|EU|Weighted|Wiki|Gazette|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S0.0|0.85830074|0.93146891|0.98741026|1.06085586|0.93926730|0.98595890|0.72692143|329.62|
|S0.5|0.85892163|0.93222682|0.98802500|1.06139678|0.93989837|0.98661172|0.72744786|281.61|
|S0.6|0.85900742|0.93233644|0.98809094|1.06145811|0.93998006|0.98670873|0.72744512|356.81|
|S0.7|0.85895116|0.93227700|0.98796643|1.06133753|0.93989665|0.98667407|0.72709685|451.41|
|S0.8|0.85851914|0.93172061|0.98753142|1.06084495|0.93942705|0.98616899|0.72679880|492.92|

|Step|BPB gain|95% paired interval|P(gain > 0)|Winner changed without top 5|
|---|---:|---:|---:|---|
|S0.0 to S0.5|-0.00063107|[-0.00065338, -0.00060681]|0.0000|False|
|S0.5 to S0.6|-0.00008169|[-0.00008879, -0.00007386]|0.0000|False|
|S0.6 to S0.7|0.00008341|[0.00006562, 0.00010241]|1.0000|False|
|S0.7 to S0.8|0.00046960|[0.00042860, 0.00051211]|1.0000|False|

### Pícaro positional results

S0.8 lost to raw in nine deciles. The largest loss was in positions 0 to 99. Within that first decile, S0.8 also lost to S0.7 by 0.00008396 BPB. This fails the roadmap's early-position gate.

|Position|Raw|S0.5|S0.6|S0.7|S0.8|Raw to S0.8 gain|
|---|---:|---:|---:|---:|---:|---:|
|0 to 99|1.03613159|1.03654036|1.03652939|1.03643919|1.03652315|-0.00039156|
|100 to 199|0.94487841|0.94557592|0.94565949|0.94559110|0.94510891|-0.00023050|
|200 to 299|0.92947371|0.93016388|0.93026486|0.93016623|0.92966701|-0.00019330|
|300 to 399|0.92540042|0.92607956|0.92617358|0.92611424|0.92564436|-0.00024395|
|400 to 499|0.92692200|0.92758114|0.92767480|0.92757236|0.92698876|-0.00006676|
|500 to 599|0.92640192|0.92707021|0.92718313|0.92712125|0.92646704|-0.00006512|
|600 to 699|0.91950731|0.92017020|0.92028932|0.92021788|0.91969340|-0.00018609|
|700 to 799|0.91947728|0.92003471|0.92010834|0.92001280|0.91945312|+0.00002416|
|800 to 899|0.91299241|0.91367653|0.91375327|0.91362928|0.91305824|-0.00006583|
|900 to 999|0.92420261|0.92482436|0.92491247|0.92484686|0.92426289|-0.00006028|

## Integrity, numerical tests and resource limits

The suite reproduced the seeded inputs and perturbations of [PR 149 at b04f0e8](https://github.com/cervanteslabs/parametro-golfo/blob/b04f0e868b8c95c247c4b895074d6fa6df75f686/leaderboard/verificar.py). All nine tested exports passed. For every row, future, batch, repeated-call and EOS differences were exactly 0.0. All logits were finite on random, zero and mid-UTF-8 windows. The raw baseline is the ordinary downloaded causal LM and does not provide the wrapper's EOS isolation or normalized output contract.

The B=16, T=1000 probes measured peak memory with `torch.cuda.max_memory_allocated`. Each unique-token to all-zeros peak ratio was 1.0000. These measurements cover the requested dummy probes. The official ladder used fixed batch sizes. I did not run automatic batch selection. Each time is one synchronized forward, including host lookups and transfers.

|Anchor|Stage|Max logsumexp error|Peak allocated bytes on both probes|Zeros seconds|Unique seconds|
|---|---|---:|---:|---:|---:|
|baseline|S0.5|2.3841858e-07|1,994,224,128|0.546|0.539|
|baseline|S0.6|2.3841858e-07|2,126,352,384|0.617|0.667|
|baseline|S0.7|2.3841858e-07|2,126,352,384|1.615|1.627|
|baseline|S0.8|4.7683716e-07|2,126,376,448|2.289|2.547|
|picaro-v6|S0.0|4.7683716e-07|9,026,571,264|1.995|34.904|
|picaro-v6|S0.5|7.1525574e-07|9,026,571,776|1.915|2.308|
|picaro-v6|S0.6|7.1525574e-07|9,026,571,776|1.873|2.358|
|picaro-v6|S0.7|4.7683716e-07|9,026,571,776|2.736|3.142|
|picaro-v6|S0.8|4.7683716e-07|9,026,571,776|2.849|15.782|

The final CUDA-enabled pytest run passed all 48 tests. Ruff lint and formatting checks passed. The CUDA test compares C=32 with both C=1 and a direct primal implementation, then requires a repeat forward to be bit-identical. The CPU cases include equal decay and momentum, several resets within a chunk and resets on boundaries. A stress test with an unstable forgetting factor of 0.75 requires a failed factorization to raise an error instead of returning NaNs. The measured configuration uses 1.0. The fallback modes use eight whitened coordinates or bias alone.

I applied the pstack principles by testing numerical behavior against independent references, keeping the checkpoint adapter separate from the experts, and tracing the failed repeatability check to duplicate reductions. Regression tests also cover the GPT-2 hidden-size alias when saving and restoring a model. Only the tested backbones have evidence of compatibility. A future remote-code backbone needs a compatible readout or an adapter.

## Reproducing the measurements

The local results live under `../../artifacts/phase0/session2`. Read `baseline` and `picaro-v6/ordered` for the official samples, paired JSON and positional diagnostics. Pícaro exports and PR results are siblings named `orderedN` and `orderedN.json`. Earlier Pícaro outputs outside the ordered series are superseded. The calibration and whitening files are directly inside `baseline` and `picaro-v6`.

To inspect the measured tables from this worktree, use the shared interpreter.

```powershell
$py = (Resolve-Path ../../.venv/Scripts/python.exe).Path
& $py -m phase0.results baseline
& $py -m phase0.results picaro-v6/ordered
```

For a new run, use a fresh directory with the two checkpoint pairs already under `../../artifacts/models`. The Pícaro adapter now uses ordered reductions during calibration too. The last digits may differ. The evaluation CLI refuses to overwrite completed results.

```powershell
$env:PHASE0_RUN_DIR = [IO.Path]::GetFullPath("$PWD/../../artifacts/phase0/replay")
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
& $py -m phase0.dev_mirror
foreach ($ck in 'ck_050','ck_100') {
    & $py -m phase0.whiten baseline $ck --length 128 --batch 64
    & $py -m phase0.whiten picaro-v6 $ck --length 32 --batch 128
}
foreach ($anchor in 'baseline','picaro-v6') {
    $batch = if ($anchor -eq 'baseline') { 8 } else { 4 }
    & $py -m phase0.calibrate $anchor
    & $py -m phase0.benchmark $anchor 0 5 6 7 8 --batch $batch
    & $py -m phase0.benchmark $anchor 5 6 7 8 --diagnostics
    & $py -m phase0.results $anchor
    $dir = Join-Path $env:PHASE0_RUN_DIR $anchor
    foreach ($stage in 0,5,6,7,8) {
        & $py -m phase0.position $anchor $stage
        if ($stage -or $anchor -eq 'picaro-v6') {
            & $py -m phase0.verify_pr149 "$dir/${anchor}_stage$stage" "$dir/verify$stage.json"
        }
    }
}
$env:OMP_NUM_THREADS = '2'
$env:PHASE0_TEST_CUDA = '1'
& $py -m phase0.runtime -m pytest -q -s
& $py -m ruff check
```
