# Phase 0 exact memory and token masking

The goal was to deliver causal probability experts for Session 2 and verify them on all 500,000 Minigolfo rows. The DFA rejected **0 of 500,000,000 training targets**. The baseline gained **0.001399926 BPB**. The one missed target was the sub-millisecond dense FP32 mask.

## Council audit

At 8 × 1,000 × 16,384, canonical FM peak allocated CUDA memory fell from 4,086,739,456 bytes to **1,200,754,688 bytes** at order 24. Full order peaked at **1,200,754,688 bytes**. Both passed the 1.3 GB cap in `phase0.bench_memory_gpu`. The largest absolute difference from CPU was 5.96e-08. The batch and future differences were zero. See `memory_gpu.json`.

The canonical GPU query now composes at most 256 positions per chunk. The CPU builder for sparse results stores the observed entries in each row. At full order on the first eight training windows, the packed canonical result contained 803,902 entries and occupied 6,495,220 bytes including row offsets and scales. This counts the packed arrays alone. The old worst-case position and mass arrays reserved 1,048,576,000 bytes.

With compiler discovery disabled, a 64-position comparison on the saved full indexes gave maximum absolute differences of 0 for raw FM, 5.96e-8 for canonical FM and 0 for morphology. The trie also matched all sparse outputs bit for bit. See `fallback_parity.json`. Tests cover signed block queries, top-k ties, split UTF-8 letters, compilation failures and a read-only package cache.

The morphology expert now redistributes only the neural mass assigned to continuations. For complete characters it uses tokens starting with a letter, including partial byte prefixes with a possible letter completion. Inside a split character it uses continuation bytes. With the saved trie, the conditional scales after ` lanen` and ` bertako` were 0.03125 and 0.14535. The changes to the probabilities of ` artean`, comma and period were exactly zero for both words. The probabilities of `gatik` and `entzat` rose from 1/16,384 to 0.283659 and 0.008660 respectively under a uniform base.

## Measurements

Windows, Ryzen 9 9955HX, 32 OpenMP threads, MinGW GCC 15.2, RTX 5070 Ti Laptop GPU, shared Python 3.11.15, Torch 2.11.0+cu128 and tokenizers 0.22.2. The local artifacts live in `../../artifacts/phase0/`. All four safetensors files passed tensor-by-tensor reload checks. Build times are single runs excluding Parquet reads and saves. Peak RAM is the process peak working set, including the input and libraries.

| Artifact | Build seconds | Peak GB | File bytes |
|---|---:|---:|---:|
| `bpe_product_dfa.safetensors` | 0.606 | 0.926 including sweep | 33,823,296 |
| `fm_raw_500000.safetensors` | 22.002 | 7.022 | 931,743,972 |
| `fm_canonical_500000.safetensors` | 18.773 | 7.025 | 931,743,972 |
| `morph_trie_500k.safetensors` | 3.043 | 4.008 | 56,327,758 |

**DFA.** The 8.924 s sweep included Parquet reads and processed 56.03 million pairs/s. It blocked 3.722282% of vocabulary entries weighted by training contexts. All 46,616 synthetic and 186,452 rolling targets passed. The BPE oracle matched all 16,126 merges and 100,000 seeded extra pairs. Unicode White_Space excludes U+001C through U+001F, so the frozen vocabulary gives 159 punctuation tokens, six single-whitespace tokens besides space and 5,128 guaranteed non-space starts. See `bpe_dfa_verification.json` for the tokenizer digest and exact rates.

**GPU mask.** At 8 × 1,000 × 16,384, the fused FP32 kernel took 1.870 ms per batch, range 1.835 to 1.949 ms. A same-size copy took 1.814 ms, range 1.795 to 1.900 ms. These are medians of nine interleaved samples of ten calls. Reading and writing 1,048,576,000 bytes takes at least 1.560 ms at the device's 672.048 GB/s peak DRAM bandwidth. Peak CUDA allocation was 1.083 GB. All 131,072,000 mask decisions matched the CPU. Maximum FP32 logsumexp error was 4.77e-7. Future, batch, EOS reset and state leakage differences were zero. See `bpe_dfa_gpu.json`.

**FM verification.** Each view includes 500,500,000 stored token IDs and one sentinel per row, including the terminal sentinel. The canonical map preserves partial bytes via surrogateescape, strips one leading ASCII space and yields 12,503 classes. Both views matched direct row scans on all 1,000 random contexts of length 1 through 12, for complete and top-64 counts. The 20 blocks per view each cover 25,000 rows. All 800 prefix and out-of-fold comparisons per view matched direct scans. Building, saving and checking the blocks took 31.33 s raw and 22.63 s canonical. Each set occupies 935,490,000 bytes. See `fm_*500000*.json` and `blocks_*_500000/verification.json`.

**Query latency.** Medians and ranges in µs/token for 8 × 1,000 inputs. CPU runs used uniform base probabilities. GPU runs applied softmax to seeded random logits. GPU timings include CPU lookup, transfers and synchronization. FM uses the top 64 continuations at each active suffix. The timing inputs are training windows, so the measurements include self-matches and do not estimate held-out quality.

| Expert | CPU dense, order 24 | CPU dense, all orders | GPU dense, order 24 |
|---|---:|---:|---:|
| Raw | 10.37 [8.83, 13.46] | 10.05 [9.32, 14.04] | 9.13 [8.84, 9.69] |
| Canonical | 9.23 [8.09, 9.46] | 9.35 [8.83, 9.86] | 9.99 [9.74, 10.37] |

The trie stored 119,424,945 retained boundaries, 1,499,486 nodes and 5,543,314 choices. Sparse CPU lookup with Witten-Bell smoothing took 0.074 [0.068, 0.170] µs/token. Dense CPU output took 9.981 [9.200, 12.819] and dense GPU output took 0.678 [0.613, 0.800]. Verified final-token hits for *etxeetatik* (89), *taldearekin* (835), *lanengatik* (61), *bertakoentzat* (15), *administraciones* (2,640), *organizacións* (2,171) and *declaracions* (1,199). CPU medians use five warm runs for FM and nine for morphology. GPU medians use seven. See `morph_verification.json`, `morph_gated_cpu.json` and `memory_gpu.json`.

## Frozen baseline at 7245195

A single paired run used identical FP32 logits from `rubenfb23/parametro-golfo-baseline/ck_100`, lm-eval 0.4.13 rolling windows, prefix ID 1, the bits-per-byte metric and official language weights. It covered 600 documents, 4,643,844 bytes and 1,291,570 targets in 47.41 s. Maximum difference from the published baseline by language was 6.60e-9 BPB. Only the DFA was applied. No exam data entered the builders or tuning. See `baseline_dfa_bpb.json`.

| Language | Baseline BPB | With DFA | Reduction |
|---|---:|---:|---:|
| Spanish | 1.049109 | 1.048228 | 0.000881 |
| Catalan | 1.173502 | 1.172222 | 0.001280 |
| Galician | 1.229707 | 1.228069 | 0.001638 |
| Basque | 1.342388 | 1.340068 | 0.002320 |
| Weighted | 1.168763 | 1.167363 | 0.001400 |

## Session 2 integration

Import the four experts and `HybridFMIndex` from `phase0`. Use `BPEProductDFA.from_tokenizer_json(path)` and `apply_mask(logits, input_ids)` for normalized log probabilities. The memory experts accept `query_batch(input_ids, base_probs)` and return FP32 probabilities on the neural device. Apply the DFA to the final mixture too. Use `top_k=None` for untruncated FM smoothing. With the default 64, omitted mass backs off to the next shorter context. The default discount is 0.5 and concentration is 1. Set concentration via `theta=0` for PPM-D. The canonical expert splits zero-neural-mass classes uniformly.

For training, `bank.for_block(m, epoch=1)` reads earlier blocks only. Later epochs subtract block m before pruning. Build each exported view with `n_rows=rows_seen` at that cut. The full artifacts here are for ck_100.

Register the four experts as submodules with empty constructors. One safetensors checkpoint can restore the module under `torch.device("meta")` with `load_state_dict(..., assign=True)`. The three memory indexes keep contiguous CPU buffers when the parent moves to CUDA. `phase0.export.export_runtime(directory)` embeds the C++ query sources in Python. Native compilation retries in the system temporary directory if the package cache is read-only. Inference falls back to NumPy and PyTorch if compilation fails. New index builds require GCC with OpenMP. The staging test loads the verifier's file subset. It does not run an official wrapper submission.

## Reproduce

Run in this worktree. The GPU entry points acquire `../../artifacts/gpu.lock`. The held-out command performs an evaluation and is separate from build and test commands.

```powershell
$py = (Resolve-Path ../../.venv/Scripts/python.exe).Path
$env:OMP_NUM_THREADS = '32'
$env:OMP_WAIT_POLICY = 'PASSIVE'
& $py -m ruff check
& $py -m pytest -q -W error
& $py -m phase0.verify_dfa
& $py -m phase0.bench_gpu
foreach ($view in 'raw','canonical') {
    & $py -m phase0.bench_fm $view
    & $py -m phase0.bench_fm $view --verify
    & $py -m phase0.bench_fm $view --hybrid
}
& $py -m phase0.bench_morph
& $py -m phase0.bench_memory_gpu
```

The paired measurement used `& $py -m phase0.eval_dfa`. The audit removed a second log-softmax in the evaluation script. The BPB table records the original run. The audit did not repeat the held-out evaluation. All 48 tests passed with warnings as errors. Ruff checks and formatting passed. The local decision log is `session1_decisions.tsv` in the artifacts directory.
