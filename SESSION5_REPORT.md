# Quijote-X training and ablation verification

The goal was to grow the real model during training, resume either depth, and run all twelve controlled recipes against an ordered training stream.

## CUDA evidence

The shared Python 3.11 environment used PyTorch 2.11.0+cu128 and an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Every CUDA case acquired the shared `artifacts/gpu.lock` through `quijote_x.gpu_lock.gpu_lock`. I timed 20 optimizer steps per full preset, with one 1,000-token row per step and seed 101. The wall clock includes lazy optimizer allocation, FLOP counting, the data reader, forward, backward and parameter updates. CUDA synchronization brackets the timer. It excludes model construction, corpus preparation, checkpoint writes and evaluation. Peak bytes come from the PyTorch allocator. Other device allocations can raise total VRAM use.

| Full preset | Elapsed seconds | Tokens/s | Peak allocated bytes | Peak reserved bytes | Skips | Non-finite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| proxy_p100k | 45.0623895 | 443.829105 | 8,501,714,432 | 10,166,992,896 | 0 | 0 |
| mini_phase_a | 29.4179113 | 679.857920 | 8,669,108,736 | 10,548,674,560 | 0 | 0 |

Both models used grouped expert GEMMs, BF16 autocast, FP32 expert and dense master weights and BF16 G4b and G4c tables. They ran FullTwoSidedSOAP, NorMuonPolarExpress3D, SafeDenseAdEMAMix, router AdamW and RowAdamINT8Sparse. PyTorch reported the unfused RMSNorm fallback for mixed dtypes. Both had 11,561,598,976 free GPU bytes at startup and optimizer state in all seven groups by step 20. The fixed-depth checks use a single price throughout, so their phase B ledger field records all compute even for the standalone 12-layer model.

The [machine-readable results](artifacts/train/session5.json) include the timing samples, loss traces, group counts, checkpoint charges and loader result.

Each measurement covers one run. These figures establish early training feasibility at batch one. They do not establish maximum batch size, overnight stability, or enough memory for growth and the late FP32 EMA and soup buffers. The full-size probes use the real DFA, alignment, HTSS and CPL. They omit FM queries. These memory checks use the full shard's statistics. Stage 1 ablations instead fit unigrams on the allowed 100,000 rows.

### Growth, resume and export

The proof uses the real 16,384-token vocabulary and the small Quijote-X hidden dimensions. It reads the first 100 rows twice and slices the real alignment to that prefix. The trainer divides the prefix into 20 blocks of five rows. The FM mixture first has earlier text to query at step six. In epoch two it excludes the current block. The high-register RHO index uses the same boundaries. The trainer applies the DFA to NTP and uses the next position's masked logits for HTSS. FM dropout selects the neural loss on 30% of positions in expectation. Other positions use equal weights for mixture and neural NLL.

The 200-step CUDA run processed 200,000 targets with exactly 100 repeated rows. It grew at step 50 with a maximum absolute logit difference of 0.0 on the eval probe. A fresh trainer restored all model and objective tensors exactly at step 100. It finished with zero skips and zero non-finite updates. The timed run took 270.2943 seconds including checkpoint writes and reload. Peak allocation was 1,034,348,032 bytes. The teacher used 4,259,918,848 counted FLOPs against a reserve of 7,603,333,333.

| Checkpoint | Step | Layers | Declared FLOPs | Counted FLOPs |
| --- | ---: | ---: | ---: | ---: |
| ck_010 | 23 | 12 | 152,066,666,670 | 135,880,990,208 |
| ck_025 | 57 | 20 | 380,166,666,675 | 347,685,496,064 |
| ck_050 | 104 | 20 | 760,333,333,350 | 674,147,558,400 |
| ck_075 | 152 | 20 | 1,140,500,000,025 | 1,005,029,515,008 |
| ck_100 | 200 | 20 | 1,520,666,666,700 | 1,326,841,017,088 |

The final optimizer state covers 246 G1 tensors, 54 G2, 20 G3a, 455 G3b, 18 G4a, 54 G4b and 3 G4c. Five optimizer objects implement the seven model groups. The counts measure initialized state. The exported tied embedding is BF16 and every exported tensor is finite.

The HF test scores two locally decoded rows, 490000 and 490001, with an offline rolling log-likelihood task. Both examples scored successfully at 2.7773949995 bits per byte. This checks the loader and evaluation path. The earlier 200-row single-pass check scored 2.5335778812. Its FM queries all backed off to the neural model in block zero. The two-epoch run supersedes it and includes the per-phase counter fields in resume.pt.

## Production accounting

The planner uses the all-real expert cost for each depth. It reserves up to 0.5% for teacher forwards on the highest SNIS batches. It ends a batch at the quarter-token boundary even when that splits a CBS batch. It rounds the charge per percentage point up to cover the most expensive whole-row interval and books any rounding difference at its checkpoint. The percentages are exact on this conservative ledger. `flops_ext_audit_cum` separately records PyTorch's counted student, teacher and gradient-probe operations. Optimizer math, validation, the growth comparison and operations unsupported by the counter are outside that measurement.

| Plan | Phase A rows | Total rows | Repeated rows | Declared FLOPs | Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| M4 | 222,378 | 889,512 | 389,512 | 298,898,708,819,700,600 | 298,900,000,000,000,000 |
| Golfo | 563,122 | 2,252,488 | 252,488 | 1,193,999,515,926,374,400 | 1,194,000,000,000,000,000 |

The table gives planned budgets. Full M4 and Golfo training runs remain unmeasured. Conservative dispatch prices reduce the token counts relative to the blueprint's target routing rates. The final Golfo config has 6,334,523,518 unique parameters. The trainer uses Session 3's audited active counts for 6ND.

The expansion preserves the identities of the original parameters. Optimizer partitioning uses those identities to keep the state of retained tensors and to isolate new parameters. The new groups ramp linearly over 2% of total tokens. Router and memory telemetry follow the renamed modules. The controller reads the current model each batch. WSD-S first collects the expanded model at 80% of FLOPs. Only `ck_010` has the earlier topology. The CPU test compares uninterrupted and resumed histories, logs and final tensors.

## Ordered data and ablations

Only shard 00000 was present. A four-file fixture with distinct rows checked order, epoch wrap and rejection of missing, duplicate and reordered paths. For a memory test, four temporary hard links to shard 00000 supplied 2,000,000 rows and 2,000,000,000 targets. The full classifier fit, scoring, calibration, SNIS, save, reload and array comparison took 164.656 seconds. Windows reported a process peak working set of 1,718,480,896 bytes. All 4,507,132 segment labels, Wiki and gazette scores, ends, weights and row weights matched four copies of the original NPZ. This measures a full-size replicated workload. It cannot verify the other shards' contents or distributions.

An earlier attempt overlapped a full model load and failed under host memory pressure. The successful run opened one Parquet file at a time and disabled threaded decoding. The temporary replicas were removed after comparison.

Stage 1 uses the quarter-sized tables in `proxy_p100k()`, 100,000 ordered rows and 183,000 total row visits. It excludes the 500k PPMI and FM tables and the full-shard alignment. Validation reports raw neural BPB over rows 490000 through 491999 at the five cuts. A partial `--max-steps` run scores one validation microbatch and records the sample count. M0 through M2 retain epoch-two dropout without confidence damping or SNIS. M3 and later add both.

The Mini PPMI file is in the sibling architecture worktree. A separate CPU load of M4 matched every exact and canonical table element to its BF16-converted source. The ladder checks the lab artifact directory first. Production Golfo requires all four real shards, `artifacts/train/golfo_2m_distalign.npz` and `artifacts/quijote_x/ppmi_svd_golfo.safetensors`. Generate the alignment with `python -m train.dist_align --shard` followed by all four paths in order, then `--tokenizer` and `--output`. The existing spectral builder accepts `--preset golfo`.

## Reproduction

Run these commands in the worktree. Use a fresh output directory for each training run. Pass `--resume` and the same options to continue a ladder run. The step cap is absolute.

```powershell
$py = "../../.venv/Scripts/python.exe"
& $py -m train.run_ladder --rung m4 --out ../../artifacts/train/m4 --dry-run
& $py -m train.run_ladder --rung p100k_full --out ../../artifacts/train/proxy --max-steps 1
& $py -m train.verify_session5 --case tiny --out ../../artifacts/train/s5-wrap
& $py -m train.verify_session5 --case proxy_p100k --out ../../artifacts/train/s5-proxy_p100k
& $py -m train.verify_session5 --case mini_phase_a --out ../../artifacts/train/s5-mini_phase_a
& $py -m infra.runpod_launch --plan-pod --rung golfo > golfo.sh
& $py -m pytest -q
& $py -m ruff check
& $py -m ruff format --check
```

All twelve plans were tested offline with stubbed commands. Run a generated script from the checkout on the pod with `LAB_ROOT`, `RUNPOD_POD_ID`, `HF_REPO` and `HF_TOKEN` configured. It also needs authenticated `runpodctl`, `hf` and `timeout`. The training timeout is three hours or six for Golfo. The EXIT trap attempts a bounded upload excluding private resume files, then tries pod removal up to three times. Host failure or loss of API access can prevent cleanup. No pod was provisioned and no data was uploaded. Plans do not read credentials. `--check-stock` prefers an explicit `--env-file`, then the environment and local TOML when no file was selected.

## Engineering checks

The full pytest run passed 248 tests with one mixed-dtype RMSNorm warning. While the suite waited for the GPU I consolidated the two planners, made decoding single-threaded and added shape checks to dry runs. I reran the affected tests separately. The trainer and ladder set passed 36 tests. The final ladder, reader and alignment set passed 51 tests. Ruff lint and format checks passed for the repository. Ruff reformatted one pre-existing Python example in docs/04.

Before implementation, the new trainer test failed on the missing planner. Other tests reproduced the M0 audit calling a disabled Chorus, missing FM and shard APIs, and rejected RunPod CLI options. I used the available Codex workers for the implementation and review. A cross-vendor review was unavailable.

| pstack principle | Decision |
| --- | --- |
| Prove It Works | Run the real model, reload every saved tensor at step 100 and score the BF16 export. |
| Boundary Discipline | Reject incomplete and reordered shard lists before reading. Keep key discovery out of script generation. |
| Fix Root Causes | Preserve state by tensor identity because growth renames old layers. |
| Subtract Before You Add | Use one planner for fixed and growing models and one shared GPU lock. |
| Type System Discipline | Represent rungs with a string enum and prices, steps and recipes with frozen dataclasses. |
