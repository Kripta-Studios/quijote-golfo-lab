# 04 — Auditoría Adversarial de Reglas, Escalera de Ablaciones, Telemetría y Gestión de Riesgos

> **Objetivo:** Blindar el proyecto frente a **descalificaciones automáticas (`comun.py` / `verificar.py` / `PR #149`)**, **modelos Frankenstein** y **inversiones de escalado en horizonte corto** (`#280`, `#224`, `#245`).

---

## 1. Auditoría de Descalificadores Automáticos y Trampas de `verificar.py`

1. **Lista blanca de descarga de `verificar.py:88-90`:**
   ```python
   allow_patterns = [
       f"{c}/{p}"
       for c in cortes
       for p in ("config.json", "*.safetensors*")
       + (("*.py",) if args.codigo_revisado else ())
   ]
   ```
   - **Regla obligatoria:** Jamás guardar FM-Index, Product DFA o `MorphSuffixTrie` en `.bin`, `.npz`, `.npy` o `.pt`. Registrar **todos** los arrays enteros como buffers `persistent=True` del `nn.Module` (exportados en shard `*.safetensors` + `model.safetensors.index.json`), y rellenar `envio.json["parametros"]["totales"]` ejecutando directamente `verificar.contar_parametros(ck_100_dir)` (tolerancia `0,1%`, error objetivo `0`).
   - `auto_map` debe usar módulos locales (`"modeling_quijote_x.QuijoteXForCausalLM"`), nunca rutas con `"--"`.
2. **Sobrescritura de tokenizador y precisión (`verificar.py:36-39, 63-68`):**
   - `verificar.py` sobrescribe `tokenizer.json` y `tokenizer_config.json`, y lanza `lm_eval` con `dtype="auto"` (según `config.json["torch_dtype"]`). Fijar `config.json["max_position_embeddings"] = 1000` y validar que BF16 vs FP32 difiera `< 0,0002` BPB (tolerancia `TOLERANCIA = 0,001`).
3. **Regla de `FLOPs` y `"6ND"` (`comun.py:98-100`):**
   - Al usar `UpLoop`, `MoE++`, `UltraMemV2`, `HTSS-MTP` y `CPL-InfoNCE`, **nunca** declarar `"como_se_cuentan_los_flops": "6ND"`. Declarar la fórmula íntegra por etapas + `FlopCounterMode` (`SDPBackend.MATH`, `use_grouped_mm=False`) manteniendo margen `≤ 2,989e17` (Mini) / `≤ 1,194e18` (Golfo).
   - Guardar `ck_010..ck_100` exactamente al `10/25/50/75/100%` de **FLOPs acumulados**.
4. **Regla de `filas_repetidas` y `filas_calibracion_extra = 0`:**
   - `tokens - 1000 * filas_repetidas <= 500_000_000` (Mini) / `2_000_000_000` (Golfo).
   - Cero filas extra de calibración fuera de orden (evitando la bandera `[ ] Pendiente de confirmación` de `#284`/`#289`).

### Matriz de Riesgo Normativo (GREEN / YELLOW / RED)

| Técnica | Clasificación | Decisión para PR Oficial |
|---|---|---|
| Exact BPE-Merge + PreTok + UTF-8 Product DFA | **GREEN** | **Incluir** (`0/500M` rechazos verificados; inicio permisivo en ventanas rolling). |
| Multi-View FM-Index + `MorphSuffixTrie` (prefix-capped en `*.safetensors`) | **GREEN** | **Incluir** (Prefix-Shard en Ep1, 20-fold OOF solo en Ep2+, `ck_010..ck_100` acotados a filas vistas). |
| Online GPU HPY-DAWG + Continuous Cache + Soft-Bayes + Newton-$\beta$ | **GREEN** | **Incluir** (local por `forward()`, `<eos>` reset, FP32, `b_sub ≤ 4`). |
| Chunked Dual-Primal RLS+Titans (0 autograd, `b_sub ≤ 4`) | **YELLOW → GREEN** | **Incluir** (equivalente a capa recurrente DeltaNet/Titans causal; documentar abiertamente). |
| `UpLoop` (`12L→20L` antes de `ck_025`) + 1-pass WSD-S Weight Soup | **YELLOW / GREEN** | **Incluir** (auditoría explícita por etapas; `ck_025..ck_100` topología idéntica). |
| Clasificador Train-Only Wiki/Boletín + SNIS + FM-Index Prefix-Shard RHO-1 | **GREEN / YELLOW** | **Incluir** (cero contacto con examen, cero reordenación, cero RHO-1 neuronal offline). |
| **Tier-3 Dynamic Eval (`autograd` dentro de `forward()`)** | **RED** | **EXCLUIR de la PR oficial** (riesgo extremo de exclusión y OOM en `verificar.py`). |
| **Ensemble multipasada (`#289`, 2 forwards en `ck_100`)** | **RED** | **EXCLUIR de la PR oficial** (sustituido por 1-pass WSD-S Weight Soup). |

---

## 2. Escalera de Ablaciones Anti-Inversión (4 Etapas)

### Etapa 0 — Local `$0` (RTX 5070, 0 FLOPs train): `S0.0 → S0.8`
Evaluar incrementalmente en **dos anclas** (`baseline 1,1688` y `picaro-v6 0,9393`) ajustando hiperparámetros únicamente sobre `dev_mirror` (`filas 385k..499k` no vistas por `ck_050`), exigiendo en cada peldaño `bootstrap_pareado.py` con **`P(delta > 0) ≥ 0,99`**, `diagnostico_bpb.py --excluir-top 5` (`cambia_ganador == False`), `bpb_por_posicion.py` sin regresión en `pos 0..99`, y la **suite `PR #149` de 4 vías** (`future_diff == 0`, `batch_diff == 0`, `state_leak_diff == 0`, `eos_reset_diff == 0`):
- `S0.1` (`+BPE-DFA`, `0/500M` rechazos) → `S0.2` (`+Raw FM`) → `S0.3` (`+Canon FM`) → `S0.4` (`+Basque MorphTrie`, EU `≤ -2,5 mBPB`) → `S0.5` (`+GPU HPY-DAWG`) → `S0.6` (`+Whitened Cache`) → `S0.7` (`+Chunked RLS/Titans`) → `S0.8` (`+Soft-Bayes + Newton-β`).

### Etapa 1 — Proxy Multi-Época `P-100k` (`~15–20%` FLOPs, `100k` filas × `1,83` épocas)
Simula el acantilado de memorización de Época 2 a `1/5` del coste, escalando tablas dispersas `1/4×` (`UltraMem 65K`, `Chorus 1M`) para mantener visitas/slot constantes. **Taxonomía estricta de confianza:**
- **Tier A (Decidir Go/Kill en `P-100k`):** `BPE-by-Construction`, `HTSS-MTP`, `CPL-InfoNCE`, `Epoch-2 Dropout`, `Query BN`, estabilidad `SOAP/PolarExpress/Row-Adam INT8`.
- **Tier B (Señal direccional; confirmar en `3e17`):** `Rev-LatentMoE`, `UltraMemV2`, `Chorus-FactorEngram`, `UpLoop`.
- **Tier C (PROHIBIDO decidir en `P-100k` — solo en `3e17` completo):** Batch size `B=24/48/64` (`#280`), fracción `MoE++` zero-slots (`#245`), SNIS agresivo (`100k` solo tiene 2M de EU Wiki!), y WSD-S Soup.

### Etapa 2 — Escalera Controlada Minigolfo (`3e17`, ≤ 10 runs totales, umbral `≥ 3,5 mBPB ≈ 2σ_seed`)

| Peldaño | Composición Aditiva | Puerta **Go** (vs. Anterior) | Acción **Kill / Fallback** |
|---|---|---|---|
| **`M0`** | Tronco `18L` limpio: `SWA-128+Global` + `Clean-CLB S=2` + `Rev-LatentMoE` + `MoE++ (15%)` + `SOAP-2D / PolarExpress-3D / AdEMAMix` + CBS `B=24→48→64` + `WSD-S` + Ep2 Dropout | Neuronal puro **`≤ 0,935`** (`-10 mBPB` vs `#280`) | Revisar `zero_frac` MoE++ y estabilidad SOAP; fallback a PolarExpress en 2D |
| **`M1`** | `M0` + **`UltraMemV2` unificado (`262K`)** + **`Chorus 4M` (PPMI-SVD)** + `FactorEngram` + `Engram-to-Logits` + `BPE-by-Construction` | **`Δ ≤ -8,0 mBPB`** (`≤ 0,927`) y throughput `≥ 75%` de `M0` | Separar `M1a` (UltraMem) vs `M1b` (Chorus) si `-8 < Δ ≤ -3` |
| **`M2`** | `M1` + **`HTSS-MTP (K=512) + Soft-MTP`** + **`CPL-InfoNCE + Weak-SIGReg`** + Co-entrenamiento FM-Index Prefix-Shard/OOF | **`Δ ≤ -4,0 mBPB`** (`≤ 0,923`) y `P(δ>0) ≥ 0,99` | Quitar `CPL-InfoNCE` primero; subir dropout FM `0,25→0,50` si el tronco se vuelve perezoso |
| **`M3`** | `M2` + **Alineamiento Train-Only (Wiki/Boletín + SNIS 3 fases + Router SNIS + FM-RHO-1)** + `AntiMem v2` | **`Δ ≤ -18,0 mBPB`** (`≤ 0,905`), EU `≤ -25 mBPB`, `ck_100 < ck_075` | Si EU sobreajusta en Ep2: bajar `w_max` `40%` y subir `p_exp → 0,35` |
| **`M4`** | `M3` + **`UpLoop` (`12L → 20L` al 25% tok)** | **`Δ ≤ -3,5 mBPB`** sobre `M3` y `ck_100 < ck_075` | Si `< 2,5 mBPB`, mantener `M3` `18L` limpio sin riesgo |
| **`M5`** | `M4_best` + **WSD-S Cooldown Weight Soup** + **Fase 0 Completa (`S0.1..S0.8`)** | Fase 0 añade **`≤ -35 mBPB`** → **`< 0,830` BPB** (meta `0,785–0,820`) + `verificar.py --todos` | Re-calibrar pesos de `Soft-Bayes` y $\lambda_{\text{rls}}$ sobre `dev_mirror` |

### Etapa 3 — Escalado a Golfo (`1,2e18`, `2B` tokens) y Verificación 3 Semillas (`101, 102, 103`)
1. **Micro-check `Scion/muP` al 5% (`6e16` FLOPs, 3 multiplicadores LR `{0,7×; 1,0×; 1,4×}`):** Verificar que `update_rms / param_rms` coincide con Minigolfo en `±15%`.
2. **Recalibración por cambio de época (`1,83 ep → 1,155 ep`):** Bajar dropout Ep2 (`0,25 → 0,15`), subir tope SNIS (`w_max: 5,0 → 6,0`), escalar `UltraMemV2` (`590K×320`), `Chorus` (`1,1B`), FM-Index (`2B` tokens) y batch (`B=32→64→96`).
3. **Verificación formal:** 3 semillas en `M5` y Golfo, `bootstrap_pareado.py` (`5.000` réplicas), `diagnostico_bpb.py --excluir-top 5`, `leaderboard/generar.py --comprobar` y `leaderboard/verificar.py --todos --codigo-revisado`.

---

## 3. Telemetría Cada 100 Pasos y Top-10 Modos de Fallo con Fallback Instantáneo

Registrar en `metrics.jsonl` cada 100 pasos: BPB por idioma/dominio, `mem_gap(EU-Wiki)` pre-paso (Ep1 vs Ep2 en la misma fila, cero contacto con examen!), `router_norm_H`, `dead_experts_cnt`, `moe_pp_zero_frac`, `um_slot_util_1k`, `snis_ess_ratio` global y EU, `grad_norm`/`rel_step` por optimizador, `grad_cos_aux_ntp` en capa `⌊2L/3⌋`, y `flops_ext_audit_cum`.

| # | Modo de Fallo | Disparo en Telemetría (Rojo) | Fallback Instantáneo |
|---|---|---|---|
| **1** | Lentitud gather `UltraMemV2` | `tok/s` cae `>30%` vs `M0` | Agrupar 4 slots contiguos (`16×4`) y colocar UltraMemV2 en capas pares (`9` capas en vez de `18`). |
| **2** | Divergencia SOAP en GQA | `soap_cond > 1e6` o `≥3` NaN en 200 pasos | Forzar SOAP 1-sided en `W_k, W_v` (`ε=1e-4`), o fallback total a **Polar Express (5+1) C-Muon** en 2D. |
| **3** | Sobreajuste SNIS en 10M EU Wiki | `mem_gap(EU-Wiki) > 0,35` o `EU ESS/N < 0,15` | Tope de épocas efectivas `≤ 3,5`, bajar `w_max` `40%`, subir `p_exp → 0,35`, o activar SNIS solo en el último `35%`. |
| **4** | Pico en transición `UpLoop` (`25%`) | `Δloss > +0,03` nats tras crecer | Verificar $\beta=(0,0)$, reset de momento solo en capas nuevas y mini-warmup `2%`; si persiste, revertir a `18L` uniforme. |
| **5** | Sobre-adaptación RLS en prefijos | `bpb_por_posicion` empeora `> +1 mBPB` en `pos 0..99` | Subir puerta warmup `t/48 → t/64`, ridge `λ_rls` `2×`, o reducir RLS a rango `r=8` + sesgo $\Delta b_t$. |
| **6** | Colapso o abuso de slots MoE++ | `zero_frac < 3%` o `> 35%` | Separar objetivo de bias `c_zero = 0,15`; si persiste, poner `MoE++ = 0` (LatentMoE puro). |
| **7** | Falso positivo en BPE-DFA | `≥ 1` rechazo en barrido 500M tokens | Cambiar bans BPE no-UTF8 a penalización suave `-12,0` (imposible generar `inf`), manteniendo `-inf` solo en UTF-8 DFA. |
| **8** | Tronco perezoso por co-train FM | Logits neuronales solos pierden `> +6 mBPB` | Aplicar dropout estocástico de FM (`p=0,30`) + pérdida `0,5·mix + 0,5·net`, o desacoplar FM a Fase 0 pura. |
| **9** | Interferencia `CPL-InfoNCE`/`HTSS` | `grad_cos_aux_ntp < -0,05` durante `> 300` pasos | Reducir `λ` al `50%` y terminar annealing en `u=0,65`; fallback: desactivar `CPL-InfoNCE` y mantener solo `HTSS-MTP`. |
| **10** | Deriva `verificar.py > 0,001` o OOM | `batch_diff > 1e-4` o `OOM` en `--batch_size auto` | Ejecutar toda Fase 0 en **FP32**, micro-batch `b_sub ≤ 4`, y verificar `peak_vram(random) <= 1,05 × peak_vram(zeros)`. |
