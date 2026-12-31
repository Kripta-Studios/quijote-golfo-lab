# Quijote-X architecture and verification

The goal was to build both growth schedules, measure their training cost, and check the exported model against the local leaderboard loader. Both Mini phases completed BF16 forward and backward at 1,000 tokens with microbatches of 4 and 8. Both full-size growth checks preserved the logits exactly. The reference parameter totals in docs/02 differ slightly from the implementation.

## Parameters and growth

| Preset | Unique parameters | Serialized elements | Final difference vs docs/02 |
| --- | ---: | ---: | ---: |
| Mini Phase A | 1,146,182,842 | 1,146,530,828 | |
| Mini final | 1,778,229,566 | 1,778,580,896 | −223,954 |
| Golfo Phase A | 4,387,535,354 | 4,387,886,228 | |
| Golfo final | 6,334,523,518 | 6,334,878,952 | −366,282 |

The first column counts each tied weight once. The leaderboard counts all safetensors elements, including integer tokenizer tables, balancing biases, and BatchNorm buffers. Its actual Mini count matched the serialized prediction. Golfo's serialized count comes from the state dictionary with the duplicate output weight removed. The final trainable totals differ by 0.0126% and 0.0058% respectively. The blueprint specifies rounded subsystem totals and leaves several projection and gate layouts open. The implementation uses per-layer PLE tables and projections, shared per-head QK norm scales, and two 16-dimensional factors per 32-dimensional half-query. It adds no padding parameters.

| Growth | Batch × length | New parameter tensors | Maximum absolute logit difference |
| --- | ---: | ---: | ---: |
| Mini 12 to 20 | 1 × 192 | 348 | 0.0 |
| Golfo 16 to 24 | 1 × 192 | 340 | 0.0 |

Both ran on the RTX 5070 Ti Laptop GPU. [Golfo](artifacts/quijote_x/golfo_growth.json) staged Chorus and six original layers through CPU memory and peaked at 9,679,696,384 GPU bytes. This check covers growth and evaluation only. The tests also exercise nonzero skip, readout, backout, and Cayley parameters. The original parameter objects keep their optimizer identities. The returned list names only inserted tensors.

The blueprints give global attention indices for Phase A but leave the complete mapping open. Mini retains final indices `0,1,2,3,5,6,8,10,11,14,16,19`. Golfo retains `0,1,2,3,4,5,6,7,9,13,14,15,16,20,22,23`. Phase A reads the retained states at the final readout boundaries, so learned readout weights survive expansion. Applying the depth fractions independently to each phase would move the taps. The auxiliary CPL tap follows the requested zero-based floor of 2L/3, hence L13 for Mini final despite the L14 label in docs/02. The 18-layer preset uses a fixed depth and a 5/6/5 reverse taper. The proxy quarters each production table's slot count.

## Session 4 integration checks

The CUDA AMP regression runs a training forward and backward on the small Phase A preset with grouped experts and FP32 master weights. A second run casts G4b and G4c to BF16. Both failed before the fix because the grouped kernel received BF16 activations and FP32 matrices. Casting the three expert matrices at dispatch keeps the master gradients in FP32. Both runs now produce finite, nonzero expert and sparse table gradients. PyTorch reports an unfused RMSNorm fallback for mixed input and weight dtypes.

G3a contains the tied token embedding and the per-layer unigram embeddings. G3b excludes all embeddings. Both refreshed audits agreed on the group counts. The parameter totals and FLOPs stayed unchanged.

| Preset | PLE parameters moved | G3a | G3b |
| --- | ---: | ---: | ---: |
| Mini Phase A | 5,767,168 | 14,155,776 | 154,810 |
| Mini final | 9,961,472 | 18,350,080 | 237,886 |
| Golfo Phase A | 7,864,320 | 18,350,080 | 233,978 |
| Golfo final | 12,058,624 | 22,544,384 | 331,902 |

With the default 16 CPU threads, the original export comparison differed by up to 1.78814e-7. The FP32 test now allows absolute and relative tolerances of 1e-5 against the original model and 1e-6 across different sparse batch sizes. The local and automatic loaders must produce identical logits. State dictionaries and same-batch causality checks remain exact.

## RTX 5070 Ti results

[Raw samples, losses and GPU metadata](artifacts/quijote_x/benchmark.json) record 12,820,480,000 device bytes and 11,559,501,824 free bytes at startup. Each case used one warmup, then five synchronized wall-clock samples with seed 101. The run used rows 0 through microbatch minus one of the first training shard, 1,000 input IDs per row, shifted FP32 cross-entropy, BF16 model weights, grouped expert GEMMs, and backward. The timer excludes data loading, gradient clearing and validation. Each iteration checked loss and a nonzero finite gradient. The results exclude optimizer states and updates. They do not establish that full optimizer training fits 12 GB.

| Case | Median tokens/s | Range, tokens/s | Peak allocated bytes | Peak reserved bytes |
| --- | ---: | ---: | ---: | ---: |
| Mini Phase A, 4 | 4,098.581 | 3,170.581 to 4,401.282 | 4,669,594,624 | 5,171,576,832 |
| Mini Phase A, 8 | 6,483.855 | 5,910.541 to 6,616.714 | 4,859,111,424 | 6,109,003,776 |
| Mini final, 4 | 1,986.509 | 1,769.595 to 2,058.692 | 7,224,260,096 | 7,860,125,696 |
| Mini final, 8 | 4,350.799 | 3,764.166 to 4,520.703 | 7,447,466,496 | 8,363,442,176 |
| One UltraMem block, 8,000 latent rows | 705,921.803 | 666,594.452 to 708,836.532 | 558,734,848 | 662,700,032 |

The run checkpointed transformer layers and kept the shared Chorus read, injections and output heads outside recomputation. Set `model.checkpoint_layers` to a frozenset of indices to narrow recomputation. Recomputed BatchNorm statistics are restored. Final measurements use the actual newly grown model, with the new write ports still zero. It evaluates every block. The benchmark uses random table initialization. The separate export check uses PPMI.

The installed PyTorch CUDA backend lacks BF16 per-sample weight backward for `embedding_bag`. Forward stays fused. Backward uses native value gradients and computes the missing dot products in chunks of at most 512 tokens with FP32 products. The CPU reference test compares both gradients on repeated slots across a chunk boundary. Triton was unavailable. The measurements give absolute rates without attributing a speedup to a specific kernel.

## FLOPs

The [RTX counter report](artifacts/quijote_x/flops_audit_report.json) includes the complete physical Chorus bank and the number of dispatched real pairs for each layer. The CUDA and CPU counters agree exactly at a common routing rate. Their random initializations produced different assignments.

| CUDA preset | Real pairs | 6ND FLOPs per token | Counter FLOPs per token |
| --- | ---: | ---: | ---: |
| Mini Phase A | 74,042 | 216,293,812.608 | 236,997,599.232 |
| Mini final | 134,084 | 318,948,153.216 | 351,939,452.928 |
| Golfo Phase A | 106,016 | 364,781,412.48 | 395,196,211.2 |
| Golfo final | 167,577 | 505,794,514.56 | 551,467,376.64 |

| Integrated projection | Mini, 915M tokens | Golfo, 2,310M tokens |
| --- | ---: | ---: |
| 6ND, 25% A and 75% final, FLOPs per token | 293,284,568.064 | 470,541,239.04 |
| 6ND total before auxiliaries | 268,355,379,778,560,000 | 1,086,950,262,182,400,000 |
| Counter plus auxiliaries, FLOPs per token | 325,789,621.420032 | 516,498,781.96224 |
| Counter plus auxiliaries, total | 298,097,503,599,329,280 | 1,193,112,186,332,774,400 |
| Requested cap | 298,900,000,000,000,000 | 1,194,000,000,000,000,000 |
| Remaining margin | 0.26848% | 0.07436% |
| At 6.8 real routes, total | 292,508,653,112,524,800 | 1,165,323,717,063,475,200 |
| At 8 real routes, total | 302,953,577,368,780,800 | 1,206,525,518,689,075,200 |

Both all-real cases exceed the caps. Track actual real dispatches during training and stop by cumulative FLOPs. At eight real routes throughout, the upper token counts are 902,757,123 and 2,286,018,784. The numbers in docs/02 are reference estimates. The measured rates here differ from the stated 326.72M and 516.91M FLOPs per token.

The audit runs one forward and backward for each full-width module at batch 1, length 1,000, in FP32 training mode. It frees each layer's gradients before starting the next. An end-to-end tiny test compares the exact counter totals after accounting for the difference in real expert assignments. The counter uses `SDPBackend.MATH` and `use_grouped_mm=False`. It counts actual chunked attention matrix shapes including masked padding. The analytical estimate counts each active matrix weight six times per token. Both estimates exclude checkpoint recomputation. The report adds the requested 0.8% auxiliary allowance separately. It does not measure HTSS or CPL training.

The [CPU cross-check](artifacts/quijote_x/flops_cpu.json) uses the full-shape gather-only Chorus bank on the meta device. Its integrated estimates with the allowance were 297,961,773,984,645,120 Mini FLOPs and 1,192,855,533,443,481,600 Golfo FLOPs. These are projections from a synthetic batch at random initialization. The dual bias target does not guarantee a ceiling on real routing.

## Causality and export

For both full Mini phases, future, batchmate, prior-document and repeated-call deltas were all 0.0 in BF16 evaluation. The probe used two 192-token rows, an EOS at position 72, and a changed future starting at position 141. Training BatchNorm uses batch statistics by design. Evaluation freezes them. Tests compare document-local convolution, global attention, sliding attention, and their gradients against direct references.

The [full Mini export](artifacts/quijote_x/export.json) loaded the PPMI initialization, saved two safetensors shards, removed files outside the verifier allowlist, and ran `verificar.preparar_modelo` with reviewed code and `verificar.contar_parametros`. Offline `AutoModelForCausalLM` with `trust_remote_code=True` and automatic dtype restored BF16 weights, 12,503 canonical classes, and a maximum logit difference of 0.0 on the first 32 training tokens. Both auto-map entries are local. The tokenizer vocabulary subset in the source tree comes from the official ByteLevel tokenizer credited in NOTICE. Its derived tables persist in the checkpoint. No held-out evaluation, Hub upload, or five-checkpoint leaderboard submission ran.

## Train-only initialization

The CLI defaults to `--preset mini`. Use `--preset golfo` for widths 192 and 96 and the default output `artifacts/quijote_x/ppmi_svd_golfo.safetensors`. The CLI tests exercise both widths and output names with reduced slot counts and a synthetic training shard. The full-shard results below cover Mini.

The CPU initializer read only `train-00000-of-00004.parquet`, 500,000 rows of 1,001 token IDs. External sorting counted 1,493,247,955 valid context-target pairs. The top 500,000 contexts comprised 272,678 bigrams, 175,094 trigrams and 52,228 four-grams. Their 526,623,690 observations gave 84,812,848 distinct cells and 78,941,942 positive PPMI entries. The rank-128 randomized decomposition uses 16 oversampling columns and two power iterations. Canonical bigrams and trigrams use the first 64 components. The initializer averages hash collisions and fills untouched buckets with Gaussian samples. This CPU preprocessing used no neural training FLOPs.

The local artifact `artifacts/quijote_x/ppmi_svd_mini.safetensors` is 1,342,177,560 bytes. Git ignores weights. Both FP32 tables were finite with sample standard deviation 0.019999999552965164. Exact had 794,728 occupied buckets and canonical had 547,224. SHA-256 is `d4973626ca7966cc9a983809f1db89a9464065c9a31c39d31c928e514504f8f8`.

## Reproduction

Ruff passed. Both verbose and quiet pytest runs passed all 47 tests with `OMP_NUM_THREADS` unset, including both CUDA AMP cases. The [decision log](artifacts/quijote_x/decisions.tsv) records the original implementation decisions. The CPU audit writes `flops_cpu.json` and the CUDA audit writes `flops_audit_report.json`.

The shared interpreter reported Python 3.11.15, Torch 2.11.0+cu128 and Transformers 4.57.6. The project metadata requests Python 3.12. These runs used the supplied environment unchanged. Run the following in PowerShell at the worktree root. The CUDA commands acquire the shared lock and release it on exit.

```powershell
$py = "../../.venv/Scripts/python.exe"
$env:HF_MODULES_CACHE = "$pwd/.pytest_cache/hf"
& $py -m ruff check
& $py -m pytest -v
& $py -m pytest -q
& $py -m quijote_x.ppmi_svd_init ../../datos/data/train-00000-of-00004.parquet ../../parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json
& $py -m quijote_x.verify_export
& $py -m quijote_x.benchmark
& $py -m quijote_x.verify_growth
& $py -m quijote_x.flops_audit
& $py -m quijote_x.flops_audit --cuda
```
