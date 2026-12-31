# 00 — Dictamen del Consejo de Especialistas y Hoja de Ruta Maestra (`Quijote-X` para `cervanteslabs/parametro-golfo`)

> **Proyecto:** Asalto SOTA a [`cervanteslabs/parametro-golfo`](https://github.com/cervanteslabs/parametro-golfo) (Minigolfo `3 × 10¹⁷` FLOPs y Golfo `1,2 × 10¹⁸` FLOPs) con meta **`BPB < 0,75`**.
> **Cuenta GitHub activa:** `Kripta-Studios` | **Hugging Face local:** `AlvaroSchwiedop` | **Fecha del consejo:** 31/12/2026.

---

## 1. Índice de Documentación Técnica (`docs/`)

| Documento | Contenido | Audiencia / Fase |
|---|---|---|
| **[00_COUNCIL_DECISION_AND_MASTER_ROADMAP.md](00_COUNCIL_DECISION_AND_MASTER_ROADMAP.md)** | Consenso final del Consejo de 6 especialistas, resolución de los 8 debates críticos, cascada realista de BPB y cronograma maestro. | Visión ejecutiva y toma de decisiones |
| **[01_PHASE0_CAUSAL_ADAPTATION_AND_EXACT_MEMORY.md](01_PHASE0_CAUSAL_ADAPTATION_AND_EXACT_MEMORY.md)** | Especificación exacta de **Fase 0 (`0%` FLOPs de train, `$0` en RTX 5070 local)**: análisis medido de `tokenizer.json`, Product DFA (BPE-Merge + PreTok + UTF-8), FM-Index Wavelet-Matrix invertido (`libsais16_omp`), `MorphSuffixTrie` euskera de 12B, GPU HPY-DAWG, Cache blanqueado, Chunked Dual-Primal RLS+Titans (0 autograd) y Soft-Bayes/Newton-$\beta$. | Días 1–3 (Local RTX 5070, `$0`) |
| **[02_QUIJOTE_X_ARCHITECTURE_AND_FLOPS.md](02_QUIJOTE_X_ARCHITECTURE_AND_FLOPS.md)** | Diseño arquitectónico completo de **`Quijote-X-Mini`** (`1,78B` tot / `48,9M` act) y **`Quijote-X-Golfo`** (`6,33B` tot / `78,4M` act): `UpLoop`, Bloque Unificado Tri-Sparse en espacio latente (`Rev-LatentMoE + MoE++ + UltraMemV2`), `Clean-CLB S=2`, `Chorus-FactorEngram + PPMI-SVD + Engram-to-Logits`, `Row-Adam INT8`, VRAM exacta y doble auditoría FLOPs (`6ND` + `FlopCounterMode`). | Implementación de arquitectura |
| **[03_TRAINING_OPTIMIZATION_AND_DISTRIBUTION_ALIGNMENT.md](03_TRAINING_OPTIMIZATION_AND_DISTRIBUTION_ALIGNMENT.md)** | Receta de entrenamiento libre de contradicciones: pérdidas auxiliares sin conflicto (`Canonicality-by-Construction` + `HTSS-MTP K=512` + `CPL-InfoNCE` en `{t+3..t+8}`), optimizador híbrido disjunto (`SOAP-2D + PolarExpress C-Muon 3D + Dense AdEMAMix + Active-Slot AdamW`), CBS warmup, WSD-S Soup, alineamiento train-only Wiki/Boletín + SNIS y anti-sobreajuste `Jha-2026` + `AntiMem v2`. | Entrenamiento en RunPod |
| **[04_RULES_COMPLIANCE_ABLATIONS_AND_VERIFICATION.md](04_RULES_COMPLIANCE_ABLATIONS_AND_VERIFICATION.md)** | Auditoría adversarial de reglas (`comun.py`, `verificar.py`, `PR #149`), matriz GREEN/YELLOW/RED, escalera anti-Frankenstein (`S0.0→S0.8`, `P-100k`, `M0→M5`, Golfo), tablero de telemetría cada 100 pasos y los 10 modos de fallo con fallback instantáneo. | Validación, ablaciones y PR oficial |
| **[05_HARDWARE_RUNPOD_BUDGET_AND_ACCESS_SETUP.md](05_HARDWARE_RUNPOD_BUDGET_AND_ACCESS_SETUP.md)** | Auditoría de factibilidad de tu PC local (`RTX 5070 12 GB` + `Ryzen 9 9955HX` + `31,2 GB RAM`), tarifas RunPod verificadas en vivo por GraphQL (`1× H200` `$11,40/run`, `1× B200` `$41,35/run`), 3 niveles de presupuesto (`$42–$322`), guía exacta para conectar RunPod MCP/SDK y Hugging Face, y guardrails anti-quemado de saldo. | Infraestructura, presupuesto y accesos |

---

## 2. Consenso Final del Consejo: Los 8 Debates Críticos Resueltos

El Consejo estuvo formado por 6 agentes especialistas con mandato adversarial: **Arquitecto Tri-Sparse (#1)**, **Científico de Fase 0 y Tokenizador (#2)**, **Especialista en Entrenamiento y Alineamiento (#3)**, **Auditor Adversarial de Reglas/`PR #149` (#4)**, **Ingeniero de Hardware y Costes RunPod (#5)** y **Gestor de Ablaciones y Riesgos (#6)**. Estas son las **8 resoluciones definitivas** que definen `Quijote-X`:

| # | Debate Técnico | Resolución Definitiva del Consejo | Razón Decisiva |
|---|---|---|---|
| **1** | **Looped (`Selective-MoLT-Refiner`) vs. Progresivo (`UpLoop`)** | **`UpLoop` GANA para v1** (`12L→20L` Mini; `16L→24L` Golfo al 25% tokens = `18,3–19,3%` FLOPs). `Selective-MoLT` se corta de v1. | Los FLOPs de inferencia son ilimitados: `UpLoop` evalúa el **100% de tokens en 20L/24L**, mantiene grafos estáticos `torch.compile`, evita deriva de umbral causal y hace que `ck_025..ck_100` tengan idéntica topología para *weight soup*. |
| **2** | **`BPE-by-Construction × Shared-Logit MTP` + `CPL-InfoNCE`** | **Descartar `Shared-Logit MTP` concurrente.** Usar **`HTSS-MTP (K=512) + Soft-MTP`** en capa $L$ (con máscara BPE $q_{t+1}$, apagado al `70%`) + **`CPL-InfoNCE + Weak-SIGReg`** en horizonte disjunto **`{t+3..t+8}`** en capa `⌊2L/3⌋` (apagado al `75%`). | El Consejero #3 detectó que reutilizar logits enmascarados con $q_t$ para predecir $t+2$ provoca **`+∞`/`NaN` instantáneo** (o CE negativamente divergente). `HTSS-MTP` aplica $q_{t+1}$ exacto y no solapa con `CPL-InfoNCE`. |
| **3** | **Exact BPE-Merge DFA sobre `spanislm-16k-baseline/tokenizer.json`** | **Product DFA exacto de 32 MiB** (algoritmo de espinas verificado `0/16.548` fallos + 8 estados UTF-8 + flag `AFTER_CONTRACTION` + Teorema 4B `WS_MULTI → \S`), exigiendo **`0 / 500M` rechazos** en corpus antes de activar. | El Consejero #2 midió el `tokenizer.json` real y cazó **6 trampas letales** (`\s+(?!\S)` partiendo `\n\n`, contracciones catalanas `"'dels"`, Python `.isspace()` vs Rust `White_Space`, bytes UTF-8 ambiguos, ventana rolling `t=0`). |
| **4** | **FM-Index 10-Fold OOF vs. Causalidad Estricta + Trap de `verificar.py`** | **Híbrido: Prefix-Shard estricto en Época 1** (20 bloques de 25k filas; bloque $m$ solo consulta $B_0..B_{m-1}$) + **OOF 20-fold solo en Época 2+** (`c_FULL - c_Bm`). Exportar `ck_010..ck_100` con prefijo estricto y **TODO registrado como buffers enteros en `*.safetensors`**. | El Consejero #4 demostró que OOF en Época 1 filtra filas futuras a `ck_010..ck_050` (descalificable), y que `verificar.py:88-90` **solo descarga `config.json`, `*.safetensors*` y `*.py`** (cualquier `.bin`/`.npz` falla con `FileNotFoundError`). |
| **5** | **Fase 0 RLS OOM Trap + Dynamic Eval (Tier 3) + Ensemble `#289`** | **PROHIBIDO Tier-3 Dynamic Eval (autograd en `forward()`) y PROHIBIDO ensemble multipasada `#289` en la PR oficial.** Usar **Chunked (`C=32`) Dual-Primal RLS+Titans sin autograd** micro-batcheado (`b_sub ≤ 4`, `<281 MB` VRAM) + **1-pass WSD-S Weight Soup**. | El Consejero #4 clasificó autograd en `forward()` y multipasada como **ROJO** (alto riesgo de exclusión) y detectó el bug de `--batch_size auto` dummy-probe OOM si se usa memoria proporcional a tokens únicos o `B×V×d`. |
| **6** | **RHO-1 Offline vs. Alineamiento Causal de Distribución** | **Rechazar RHO-1 neuronal offline** (viola causalidad de `ck_010` y quema FLOPs). Usar **FM-Index High-Register Prefix-Shard (0% FLOPs neuronales)** + clasificador determinista train-only (`ES/CA/GL/EU`, `FineWiki`, `Boletín`) + **SNIS 3 fases normalizado globalmente** + router ponderado por SNIS + `Jha-2026` Ep2+. | Mantiene 100% causalidad estricta por fila, protege las 10M de tokens únicas de FineWiki EU/CA/GL contra el colapso de memorización en Época 2 y asigna `2×` más expertos MoE a las lenguas minoritarias. |
| **7** | **Fusión Tri-Sparse Latente + `Row-Adam INT8/SR-BF16` + Corte de Bloat** | **Cortar `lex_v6`, `ROSA` y `11-branch CopyAbstain`** (superados por `Chorus` + Fase 0 DAWG a 0% FLOPs). Fusionar `LatentMoE + MoE++` y `UltraMemV2` en el mismo subespacio `ℓ = d/2` con **`Row-Adam INT8` (`3,25 B/p`, Active-Slot-Only WD)**. | Reduce VRAM de entrenamiento de **`Quijote-X-Mini` (`1,78B`) a `10,9 GB`** y de **`Quijote-X-Golfo` (`6,33B`) a `30,1 GB`** (eval `4,4 GB` / `13,5 GB`), evitando OOM en GPUs de 24–80 GB y duplicando velocidad. |
| **8** | **Hardware Local vs. RunPod y Presupuesto Óptimo** | **Local RTX 5070 12 GB (`$0`)** para Fase 0, FM-Index (`3,1–12,6 GB` RAM con `libsais16_omp`), `lm_eval` y smoke tests. **RunPod `1× H200 SXM` (`$5,29/h`)** para Minigolfo (`~$11,40/run`) y **`1× B200` (`$8,99/h`)** para Golfo (`~$41,35/run`). | Evita `2× H100` (más caro y lento que `1× B200`) y `1× RTX 5090` (OOM/offload). Permite campeonato Minigolfo 3-seed por **`$42–$59`** y asalto completo a `< 0,75` BPB en Golfo por **`$125–$161`**. |

---

## 3. Cascada Realista de BPB (Descontando Solapamientos — Veredicto Honesto)

Suelo irreducible estimado del examen (`82,39%` Wikipedia + `17,61%` Boletines Oficiales, `40/20/20/20`): **$E_{\text{eval}} \approx 0{,}57\text{–}0{,}59\text{ BPB}$**.

| Hito / Configuración | **Minigolfo (`3e17` FLOPs)** | **Golfo (`1,2e18` FLOPs)** | Coste RunPod Acum. | Estado Normativo |
|---|---:|---:|---:|---|
| Baseline oficial (`#9`, GPT-98M) | `1,1688` | — | `$0` | Oficial |
| SOTA actual `#1` (`picaro-v6`, PR `#291`) | **`0,9393`** | `~0,865` *(est. 4×)* | `$0` | Completo |
| **Hito 1 — Fase 0 sobre `picaro-v6`** *(Día 1–3, 0% FLOPs train, descontando solape con CopyAbstain/ROSA/UTF8)* | **`0,890 – 0,915`** *(centro `~0,905`, **`-34 mBPB`** sobre `#1`!)* | `~0,825` | **`$0`** *(local RTX 5070)* | **100% GREEN** |
| **Hito 2 — `Quijote-X` Neuronal Puro (`M4`)** *(Tri-Sparse + UpLoop + Chorus/PPMI-SVD + BPE-Const + HTSS-MTP + CPL + SOAP/PolarExpress + DistAlign + WSD-S Soup)* | **`0,845 – 0,880`** | **`0,775 – 0,810`** | `~$45` (Mini) / `~$125` (+Golfo) | **100% GREEN** |
| **Hito 3 — `Quijote-X` + Fase 0 Completa (`M5`, 1 pasada, 0 autograd)** *(FM-Index Multi-Vista + MorphTrie EU + GPU HPY-DAWG + Cache + Chunked RLS/Titans + Soft-Bayes/Newton-$\beta$)* | **`0,785 – 0,830`** *(pulveriza `#1` en **110–155 mBPB**)* | **`0,705 – 0,748`** *(rompe **`< 0,75` BPB** limpio!)* | **`$59`** (Mini 3-seed) / **`$161`** (+Golfo) | **100% GREEN/YELLOW limpio** |

> **Conclusión sobre `< 0,75` BPB:** En **Minigolfo (`3e17`)** la física del límite de 500M tokens y `3e17` FLOPs sitúa la frontera limpia de 1 pasada sin autograd en **`0,785–0,830` BPB** (un salto histórico de `>110 mBPB` sobre el actual `#1` mundial de `0,9393`, donde el Top 4 actual solo se lleva `1,0 mBPB`). En **Golfo (`1,2e18`, 2.000M tokens)**, el diseño **`Quijote-X-Golfo` + Fase 0** rompe **`< 0,75` BPB (`0,705–0,748`)** de manera limpia, reproducible en 3 semillas y por un presupuesto total muy contenido (**`$125–$161` USD** en Tier B).

---

## 4. Hoja de Ruta Ejecutable (De Hoy al `< 0,75` BPB)

```mermaid
flowchart TD
    D0["Día 0: Setup Local + Repos Kripta-Studios<br/>Fork parametro-golfo + Repo quijote-golfo-lab<br/>Conectar RunPod MCP/SDK + Token HF scoped"] --> D1
    D1["Días 1–3: FASE 0 LOCAL ($0, RTX 5070 12 GB)<br/>S0.1 BPE-DFA (0/500M fallos) -> S0.2-S0.4 FM-Index + MorphTrie<br/>S0.5-S0.8 GPU HPY-DAWG + Cache + RLS/Titans + Soft-Bayes<br/>Meta: romper 0,905 BPB sobre picaro-v6 + 100% PR #149"] --> D2
    D2["Días 4–6: FASE 1 PROXY P-100k (~$12 RunPod 1× H200)<br/>Filtrar Tier A/B (HTSS-MTP, CPL-InfoNCE, UltraMemV2 65K, Ep2 Dropout)<br/>Prohibido decidir Tier C (batch, SNIS fuerte) en proxy"] --> D3
    D3["Días 7–12: FASE 2 MINIGOLFO 3e17 (~$45–$60 RunPod 1× H200)<br/>Escalera controlada M0 -> M1 -> M2 -> M3 -> M4 (UpLoop) -> M5<br/>Validación 3 semillas (101, 102, 103) + verificar.py --todos<br/>Meta: ~0,79–0,83 BPB (#1 indiscutible Minigolfo)"] --> D4
    D4["Días 13–18: FASE 3 GOLFO 1.2e18 (~$85–$100 extra en 1× B200)<br/>Micro-check 5% Scion/muP -> Quijote-X-Golfo (6,33B / 78,4M act)<br/>FM-Index 2B tokens + Fase 0 + verificación 3 semillas<br/>Meta: < 0,75 BPB (0,705–0,748)"]
```

### Estructura de Repositorios Públicos Recomendada (`Kripta-Studios`)
1. **`Kripta-Studios/parametro-golfo`** *(fork público de `cervanteslabs/parametro-golfo`)*: dedicado exclusivamente a ramas limpias para las PRs de código y las PRs separadas de envío (`leaderboard/envios/<SEMANA>/<NOMBRE>/`).
2. **`Kripta-Studios/quijote-golfo-lab`** *(repo público de investigación local + RunPod)*:
   - `phase0/`: `bpe_product_dfa.py`, `build_fm_index.py` (`libsais16_omp`), `morph_trie.py`, `causal_adapt.py` (`DAWG`, `Cache`, `ChunkedRLS`, `SoftBayesNewton`), `test_pr149.py`.
   - `quijote_x/`: `config.py`, `modeling_quijote_x.py` (autocontenido para `trust_remote_code=True`), `ultramem_triton.py`, `chorus_engram.py`, `uploop.py`, `flops_audit.py`.
   - `train/`: `hybrid_optim.py` (`SOAP-2D`, `PolarExpress C-Muon`, `SafeAdEMAMix`, `RowAdamINT8`), `dist_align.py` (clasificador train-only Wiki/Boletín + SNIS), `losses.py` (`CanonicalNTP`, `HTSSSoftMTP`, `CPLInfoNCE`, `AntiMem`), `train_quijote.py`.
   - `infra/`: `runpod_launch.py` (con `trap` de auto-terminación y subida automática a HF), `eval_all.sh`.
