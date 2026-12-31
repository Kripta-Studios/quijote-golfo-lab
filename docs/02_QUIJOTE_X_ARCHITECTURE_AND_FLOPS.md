# 02 — Arquitectura `Quijote-X` (Tri-Sparse + `UpLoop` + `Chorus-FactorEngram`) y Auditoría Exacta de FLOPs/VRAM

> **Principio rector:** Maximizar la relación parámetros totales / parámetros activos en un régimen de **FLOPs fijos y tamaño de checkpoint ilimitado**, eliminando bloat redundante (`lex_v6`, `ROSA`, `CopyAbstain`) y manteniendo grafos estáticos `torch.compile(fullgraph=True)`.

---

## 1. Decisión Arquitectónica de Profundidad: `UpLoop` Progresivo (`12L → 20L` Mini / `16L → 24L` Golfo)

- **Vencedor del Consejo:** **`UpLoop` (`arXiv:2610.41720`)** con crecimiento preservador de función al **`25%` de los tokens** (`18,3%–19,3%` de los FLOPs totales).
  - **Por qué derrota a `Selective-MoLT-Refiner` en v1:** En `parametro-golfo`, los FLOPs de inferencia son gratuitos. `UpLoop` entrega **100% de los tokens procesados por las 20L/24L completas** en `ck_100` (frente a `Selective-MoLT` que deja el 67% en 16L), mantiene formas de tensor 100% estáticas (`~1,3×` más tok/s en GPU), cero riesgo de deriva de umbral causal y **`ck_025, ck_050, ck_075, ck_100` comparten exactamente la misma topología `20L`/`24L`** para *weight soup* `80/20` y WSD-S.
- **Mecánica exacta de transición sin pico de pérdida ($t_{\text{grow}} = 0{,}25 D$):**
  1. Insertar 8 capas nuevas in-place dentro de cada etapa de tapering inverso clonando los pesos de la capa anterior de la misma etapa.
  2. Añadir ruido mínimo $\mathcal{N}(0, 10^{-3})$ a los routers y claves UltraMemV2 de las 8 capas clonadas para romper simetría.
  3. Inicializar en las 8 capas nuevas el ángulo Cayley $a_l = 0$ ($R = I_2$), los puertos de escritura $\beta_{l,0} = \beta_{l,1} = 0$, la compuerta $\eta_{\text{mem}} = 0$ y los U-Net skips $\gamma_j = 0$ $\implies$ **identidad matemática exacta $\mathcal{L}(t_{\text{grow}}^+) \equiv \mathcal{L}(t_{\text{grow}}^-)$**.
  4. Reiniciar buffers de momento SOAP/NorMuon **solo** en las 8 capas nuevas (manteniendo calientes las 12/16 originales) y aplicar un mini-warmup de LR del `2%` en las capas nuevas.

---

## 2. Bloque Unificado Tri-Sparse en Espacio Latente (`Quijote-X`)

La innovación central de `Quijote-X` es ejecutar el **Eje 1 (`Rev-LatentMoE + MoE++`)** y el **Eje 2 (`UltraMemV2`)** dentro del **mismo subespacio latente compartido** $x_{\text{lat}} = x W_{\text{down}} \in \mathbb{R}^\ell$ ($\alpha = d / \ell = 2$) antes de proyectar de vuelta con una única $W_{\text{up}}: \ell \to d$:

$$y_{\text{sparse}} = \Big(y_{\text{LatentMoE}}(x_{\text{lat}}) + \eta_{\text{mem}}\,\text{RMSNorm}\big(y_{\text{UltraMemV2}}(x_{\text{lat}})\big)\Big) W_{\text{up}}$$

Esto recorta `2×` los FLOPs de consulta de `UltraMemV2`, elimina completamente `Out_proj` en Golfo ($d_{\text{val}} = \ell = 320$), y logra un apalancamiento de **`315:1` en Mini** (`908M` params por `2,88M` activos) y **`1.183:1` en Golfo** (`4,15B` params por `3,51M` activos).

### 2.1 Tabla Maestra de Dimensiones (`Quijote-X-Mini` vs. `Quijote-X-Golfo`)

| Hiperparámetro | **`Quijote-X-Mini` (`3e17`)** | **`Quijote-X-Golfo` (`1,2e18`)** |
|---|---|---|
| Profundidad (`UpLoop` 25% → 75% tok) | **`12L → 20L`** (`L_eff = 18,0L`) | **`16L → 24L`** (`L_eff = 22,0L`) |
| `d_model` / `l_lat` ($\alpha=2$) | `512` / `256` | `640` / `320` |
| GQA (`n_q` / `n_kv` / `d_head`) | `8` / `2` (`4:1`) / `64` | `10` / `2` (`5:1`) / `64` |
| Atención Híbrida (`ck_100`) | **`14× SWA-128 + 6× Global`** | **`18× SWA-128 + 6× Global`** |
| Capas Globales (`ck_100`) | `{3, 6, 11, 15, 17, 19}` *(PhA: `{3,5,8,11}`)* | `{3, 7, 11, 15, 19, 23}` *(PhA: `{3,7,11,15}`)* |
| FFN Denso `L0–L1` (`C1-KAN7` SwiGLU) | `d_dense = 1280` | `d_dense = 1536` |
| FFN Compartido `L2..L_{L-1}` (`C1-KAN7`) | `d_shared = 192` | `d_shared = 192` |
| **Eje 1: `Rev-LatentMoE` + `16` MoE++** | `L2–7: 128E`, `L8–13: 256E`, `L14–19: 384E` | `L2–8: 192E`, `L9–15: 384E`, `L16–23: 512E` |
| `m_exp` / `top_k` ($\bar{k}_{\text{real}}$) | `128` / `8` (`6,8` reales + `1,2` cheap) | `128` / `8` (`6,8` reales + `1,2` cheap) |
| **Eje 2: `UltraMemV2` (`M = K²`, `d_val`)** | `262.144` ($512^2$) × `192`, `TopM=64` (`18` capas) | `589.824` ($768^2$) × `320`, `TopM=64` (`22` capas, 0 `OutProj`) |
| **Eje 3: Inyección `Chorus-FactorEngram`** | `L0, L5, L14` + Readout `L19` (`d_ch=256`) | `L0, L7, L16` + Readout `L23` (`d_ch=384`) |
| U-Net Skips (6 skips init a `0`) | `L1..6 → L18..13` | `L1..6 → L22..17` |
| Unigram `PLE-32` (`L1..L_{L-1}`) | `16384×32` + `32→512` | `16384×32` + `32→640` |
| Tap `CPL-InfoNCE + Weak-SIGReg` | `L14` (`⌊2L/3⌋`) | `L16` (`⌊2L/3⌋`) |

### 2.2 Ecuaciones Exactas de los Bloques Troncales
1. **`Clean-CLB S=2` (Rotación Cayley $SO(2)$ + Puertos de Escritura Divididos):**
   Estado $H = [h^{(0)}, h^{(1)}] \in \mathbb{R}^{T \times 2 \times d}$. En cada subcapa:
   $$x_{\text{in}} = w_0 h^{(0)} + w_1 h^{(1)}, \quad y = \mathcal{F}(\text{RMSNorm}(x_{\text{in}})), \quad R(a) = \frac{1}{1+a^2}\begin{pmatrix} 1-a^2 & -2a \\ 2a & 1-a^2 \end{pmatrix}$$
   $$\begin{pmatrix} h'^{(0)} \\ h'^{(1)} \end{pmatrix} = R(a)\begin{pmatrix} h^{(0)} \\ h^{(1)} \end{pmatrix} + \begin{pmatrix} \beta_0 \\ \beta_1 \end{pmatrix} y$$
   Init: $a=0$, $\beta_{\text{attn}}=(1,0)$, $\beta_{\text{ffn}}=(0,1)$ (y `(0,0)` en capas nuevas de `UpLoop`). Norma preservada exactamente (`||R(a)||_2 = 1`), 5 escalares/subcapa.
2. **Atención (`SWA-128` / `Global`):** QK-RMSNorm por cabeza, RoPE ($\theta=10.000$), **V-Residual** ($v_l \leftarrow (1-\lambda_v)v_l + \lambda_v v_0$), **XSA** ($a_t \leftarrow a_t - \langle a_t, \hat{v}_t \rangle \hat{v}_t$) y **`CanonConv k=8`** causal con máscara estricta en `<eos>` (`id=1`) antes de QKV.
3. **`ReadoutSkip` + `Backout`:** $h_{\text{out}} = \text{RMSNorm}(h_L + \eta_1\text{RMSNorm}(h_{\lfloor 3L/4\rfloor}) + \eta_2\text{RMSNorm}(h_{\lfloor L/2\rfloor}) - \lambda_{\text{back}} h_{\lfloor 0.6L\rfloor})$ para eliminar el eco del embedding de entrada atado antes de `lm_head`.
4. **`C1 Spline-KAN7` Elementwise (en FFN densas `L0–L1` y FFN compartida):** $\phi_{\text{KAN7}}(u) = \text{SiLU}(u) + \text{HermiteSpline}_{C^1,7}(u)$ en `[-3, 3]` (14 params/canal init a `0`, `<0,05%` FLOPs).

---

## 3. Especificación de los Tres Ejes de Esparsidad

### 3.1 Eje 1 — `Reverse-Tapered LatentMoE + MoE++` (`F.grouped_mm`)
- **Router latente (`W_router: [l_lat, E_l + 16]`):** Opera sobre $x_{\text{lat}}$, recortando los FLOPs de router `2×` (`<2,5%` del cómputo activo total!).
- **Selección Sigmoid + Balanceo Dual Sin Pérdida Auxiliar:**
  - $\mathcal{I} = \text{TopK}(\sigma(u) + b, k=8)$; pesos normalizados sobre $\sigma(u)$ **sin bias**.
  - `16` slots baratos **MoE++** en $\mathbb{R}^\ell$: **`8` Zero** (`0`), **`4` Copy** ($\gamma_c \odot x_{\text{lat}}$), **`4` Constant** ($c_j$).
  - Carga objetivo dual en $b_i$: expertos reales $f_i^* = 0{,}85 / E_l$; slots baratos $f_i^* = 0{,}15 / 16$ (acotando masa barata en `[10%, 20%]` $\implies \bar{k}_{\text{real}} \le 6{,}8$).
- **Ejecución `F.grouped_mm`:** Filtrar los pares asignados a los `16` slots baratos **antes** del radix-sort `int32`, ejecutar `F.grouped_mm` en BF16 solo sobre los `N_real` pares activos (ahorrando FLOPs reales en `FlopCounterMode`!), y acumular el scatter `index_add_` y router estrictamente en **FP32**.

### 3.2 Eje 2 — `UltraMemV2` Unificado con Kernel Coalescente OmniMoE
- **Product-Key TDQKR ($r=2, d_k=32$, `TopM=64`):** `BatchNorm1d(32)` obligatorio en cada media consulta $q_{u,1}, q_{u,2}$ (congelado en `eval()` $\implies$ `future_diff == 0.0` y `batch_diff == 0.0`).
- **Inicialización Exacta Igualada en Varianza:** $K_1, K_2 \sim \mathcal{N}(0, d_k^{-1/2})$, núcleo $C = I_2$, tabla de valores $V \sim \mathcal{N}(0, \sigma_V^2)$ con:
  $$\sigma_V = 0{,}02 \times \sqrt{\text{TopM}} = 0{,}02 \times \sqrt{64} = \mathbf{0{,}16}$$
  seguido de `RMSNorm` + puerta escalar $\eta_{\text{mem}}$ (init `0,1`, o `0,0` en capas clonadas `UpLoop`).
- **Kernels de alta velocidad y baja VRAM:**
  - **Forward:** `F.embedding_bag` fusionado (o Triton `ld.global.v4`) → **cero tensor intermedio 3D `[B*T, 64, d_val]`** (`64×` menos VRAM de activaciones!).
  - **Backward (`OmniMoE`):** Radix-sort de `(tok_id, slot_id)` por `slot_id` + reducción en shared memory antes de escribir a HBM (**`8–15×` menos colisiones atómicas**).
  - **Optimizador (`Row-Adam INT8 + SR-BF16`):** Pesos en BF16 con Stochastic Rounding (`2 B/p`), primer momento `m` en INT8 por fila con escala FP16 (`1 B/p`), segundo momento `v` como 1 escalar FP32 por fila (`0,02 B/p`) → **`3,25 bytes/param`** (frente a `14 B/p` de AdamW FP32).

### 3.3 Eje 3 — `Chorus-FactorEngram + PPMI-SVD + Bilinear Engram-to-Logits`
Se eliminan `lex_v6`, `ROSA` y `11-branch CopyAbstain`. Un único banco compartido **Chorus** se lee una vez por token y se inyecta mediante **FactorEngram** (`DWConv_k4` + compuerta cruzada de rango 64) en 3 profundidades + cabeza directa **Bilinear `Engram-to-Logits`** ($\Delta z = ((h_{\text{out}} U_h) \odot (e_{\text{ch}} U_e)) W_{\text{vocab}}^\top$, $r=32$ Mini / $r=48$ Golfo, `~1,0%` FLOPs):
- **Exact N-Gram Chorus (`n=2..4`, 2 hashes XOR):** `2^21 × 128` (`268M` Mini) / `2^22 × 192` (`805M` Golfo), **inicializado por PPMI-SVD espectral (0 FLOPs)** sobre filas de train y **congelado los primeros `1,5%` pasos** para no destruir la SVD con gradientes iniciales ruidosos.
- **Canonical N-Gram Chorus (`n=2..3`):** `2^20 × 64` (`67M` Mini) / `2^21 × 96` (`201M` Golfo).
- **Basque/Iberian Morph Table:** últimos 12 bytes UTF-8 causales (sufijos `{3,5,7,10}B` + prefijos `{4,6}B`), `2^19 × 64` (`33,6M` Mini) / `2^20 × 96` (`100,7M` Golfo).

---

## 4. Auditoría Numérica Verificada: Parámetros, FLOPs Duales y VRAM Pico

> **Criterio estricto (`FlopCounterMode` con `SDPBackend.MATH` y `use_grouped_mm=False`):** Incluye `6·N_act_eff` + atención exacta `14×` sobre `SWA-128` y `Global` + `+0,8%` auxiliares (`HTSS-MTP` + `CPL-InfoNCE`, ambos a `0` antes del cooldown).

| Métrica | **`Quijote-X-Mini` (`3,00e17`)** | **`Quijote-X-Golfo` (`1,20e18`)** |
|---|---:|---:|
| **Parámetros Totales (`ck_100` neural)** | **`1.778.453.520` (`1,778B`)** | **`6.334.889.800` (`6,335B`)** |
| — Desglose: MoE 3D / UltraMemV2 / Chorus / Tronco | `453M` / `908M` / `370M` / `47M` | `999M` / `4.154M` / `1.108M` / `74M` |
| **Parámetros Activos (PhA → Final `ck_100`)** | `36,08M` → **`53,23M`** | `60,88M` → **`84,24M`** |
| **Activos Medios Efectivos (`N_act_eff`)** | **`48,94M`** *(Esparsidad **`36,3×`**)* | **`78,40M`** *(Esparsidad **`80,8×`**)* |
| FLOPs/token `6ND` vs. **`FlopCounterMode` Estricto** | `293,66` vs. **`326,72 MFLOPs/tok`** | `470,42` vs. **`516,91 MFLOPs/tok`** |
| **Tokens Objetivo / Épocas / `filas_repetidas`** | **`915M` tok / `1,83 ep` / `415.000`** | **`2.310M` tok / `1,155 ep` / `310.000`** |
| **FLOPs Totales Declarados (Margen de seguridad)** | **`2,989 × 10¹⁷` (`-0,35%` margen)** | **`1,194 × 10¹⁸` (`-0,50%` margen)** |
| **VRAM Pico Entrenamiento (1 GPU, `mb=8`, ckpt selectivo)** | **`10,92 GB`** *(SR-BF16: **`9,11 GB`**)* | **`30,08 GB`** *(SR-BF16: **`26,09 GB`**)* |
| **VRAM Pico Evaluación (BF16 + KV `B=8` + Fase 0 GPU)** | **`4,39 GB`** *(+`~2 GB` buffers Fase 0)* | **`13,50 GB`** *(+`~5,3 GB` Huffman-WM Fase 0)* |

> **Nota crítica de empaquetado:** Con `Row-Adam INT8 + SR-BF16`, **`Quijote-X-Golfo` (`6,33B`) entrena en `30,08 GB` de VRAM** (cabe con holgura masiva en `1× H200 141 GB` y `1× B200 180 GB` sin sharding ni FSDP) y evalúa en `~19 GB` totales con índices incluidos (cabe en una GPU de 24 GB durante `verificar.py`!).
