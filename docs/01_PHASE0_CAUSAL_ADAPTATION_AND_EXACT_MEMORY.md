# 01 — Fase 0: Autómata BPE Exacto, FM-Index Multi-Vista y Adaptación Causal Online (`0%` FLOPs de Entrenamiento)

> **Entorno objetivo:** PC local (`RTX 5070 12 GB` + `Ryzen 9 9955HX 16c/32t` + `31,2 GB RAM`) a **`$0`**.
> **Cumplimiento:** `0%` FLOPs de entrenamiento, **0 `autograd`**, 100% causal (`future_diff == 0.0`, `batch_diff == 0.0`, reseteo en `<eos>`), serializable íntegro en `*.safetensors` (`verificar.py` compliant).

---

## 1. Análisis Real Medido de `spanislm-16k-baseline/tokenizer.json` y Product DFA Exacto

### 1.1 Propiedades Medidas Directamente del Tokenizador Oficial
Verificado sobre `parametro-golfo/tokenizer/spanislm-16k-baseline/tokenizer.json` (SHA-256 `05427ec6...`):
- **Pipeline:** `normalizer=null`, `post_processor=null`, `padding=null`.
- **Pre-tokenizador:** `ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=true)` — regex exacta de GPT-2 (`tokenizers 0.23.3`, sensible a mayúsculas):
  ```regex
  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
  ```
- **Vocabulario (`V = 16.384`):**
  - `0 = <bos>`, `1 = <eos>` (`special: true`).
  - `2..257`: los 256 bytes individuales ByteLevel.
  - `258..16383`: `16.126` fusiones BPE con **`merge_id_order_mismatch == 0`** (`vocab[a+b] == 258 + rank(a,b)` exacto) y **`non_canonical_single_tokens == 0`** (todo token individual es canónico).
  - **Partición exacta de los `16.382` tokens no especiales:**
    - `SP_L`: `10.741` | `L`: `4.821` | `SP_N`: `209` | `N`: `146` | `SP_P`: `71` | `P`: `155`
    - `SP_1` (`' '`, id `222`): `1` | `WS_1`: `10` | `WS_MULTI` (`len(chars) >= 2` espacio puro): `71` (67 secuencias de espacios + `1224:"\n\n"`, `3859:"\n "`, `9014:" \n"`, `14935:"\n\n\n"`).
    - `CONTR` (contracciones mixtas): **solo 2 tokens**, `4532 ("'s")` y `15471 ("'t")`.
    - `PARTIAL` (UTF-8 incompleto): `155` tokens (`66` empiezan por byte de continuación `0x80..0xBF`; `89` acaban en medio de un codepoint, incluyendo los **13 bytes imposibles** RFC 3629 `c0, c1, f5..ff`).

### 1.2 Las 6 Trampas de Falsos Positivos Detectadas y Neutralizadas
Cualquier tabla BPE ingenua produciría `-inf` (`NaN` BPB) en texto ibérico real si no resuelve estas 6 trampas exactas:
1. **Lookahead negativo `\s+(?!\S)` parte fusiones de espacios/saltos:** En `"\n\nEl..."` (todos los párrafos de Wikipedia/BOE), `\s+(?!\S)` produce `["\n", "\n"] -> [200, 200]` aunque `(200, 200) -> 1224` exista.
   - **Regla:** Nunca aplicar bans BPE entre dos tokens de espacio puro. A cambio, el **Teorema 4B (Bonus de Lookahead)** demuestra que CUALQUIER token `WS_MULTI` (`71` tokens) solo puede provenir de `\s+(?!\S)` y por tanto **NUNCA** puede ir seguido por un token cuyo primer codepoint sea no-espacio garantizado (`L, N, P, CONTR` = **`5.124` tokens 100% prohibidos**). *(Medir longitud en codepoints Unicode, no bytes: `\xa0` son 2 bytes pero 1 carácter.)*
2. **Palabras con apóstrofo en catalán/castellano disparan contracciones GPT-2:** `"'dels"` parte en `["'d", "els"] -> [8("'"), 69("d"), "els"]`; igualmente `"'més"`, `"'reial"`, `"'veu"`, `"'lloc"`, `"'sobre"`, `"'tots"`.
   - **Regla:** Mantener flag causal de 1 bit `AFTER_CONTRACTION = (x_t in {4532, 15471}) or (x_{t-1} == 8 and x_t in {285, 703, 78, 3179, 69})` (y `True` en `t=0` si `x_0` está en ese conjunto en ventana rolling sin `<eos>`). Suprimir bans `L -> L` **únicamente** cuando `AFTER_CONTRACTION == True`.
3. **Python `.isspace()` difiere de Rust Unicode `White_Space`:** Tokens `218..221` (`\x1c..\x1f`) son `isspace()=True` en Python pero clase `P` en Rust `regex`. Clasificar `\s` estrictamente con `PropList.txt` (`White_Space`).
4. **Bytes parciales UTF-8 ambiguos:** `0xC3` inicia tanto letras (`á`) como símbolos (`×`); `0xE2 0x80` (`349`) inicia puntuación (`—`) y espacios finos (`\u2009`). Nunca aplicar bans intra-chunk ni Teorema 4B hacia tokens `PARTIAL`; al cerrar un codepoint partido, poner `prev_class = UNKNOWN` durante 1 paso (`<0,1%` de tokens).
5. **Inicio de ventanas rolling `t = 0` (`context_len = 1`):** En `lm_eval 0.4.13`, la Ventana 2 empieza con `input[0] = tok[999] != <eos>`. Si `t=0` y `x_0 in {2962, 8319}` (`82ac`/`bbbf`), tomar la unión de estados UTF-8 `{0, 1}`; sincroniza al 100% en `t >= 2`.
6. **Nunca prohibir `<bos>` (`0`) ni `<eos>` (`1`)**, ya que son tokens `special: true`.

### 1.3 Algoritmo de Espinas ($O(1)$ por fusión) y Tasas de Bloqueo Medidas
Con la espina derecha `R(u)` y la espina izquierda `L(v)` del árbol de fusiones único de cada token, el par `(u, v)` dentro del mismo pre-token es **ilegal por BPE** si y solo si $\exists (a, r_a, \text{abs}_a) \in R(u),\; (b, r_b, \text{abs}_b) \in L(v)$ con $r = \text{rank}(a,b)$ cumpliendo $r < \text{abs}_a \land r \le \text{abs}_b$ (empate exacto izquierda-a-derecha).
- **Verificación ya realizada sobre `tokenizer.json`:** `0 / 16.548` discrepancias frente a BPE fuerza bruta en `0,31 s`.
- **Porcentaje exacto de vocabulario bloqueado:**
  - `L -> L` (sin contracción): **`12,01%`** | `N -> N`: **`30,91%`** | `P -> P`: **`3,25%`**
  - `SP_1 -> L`: **`91,81%`** (`4.426/4.821`) | `SP_1 -> N`: **`100,00%`** | `SP_1 -> P`: **`65,81%`**
  - `WS_MULTI -> {L,N,P,CONTR}`: **`100,00%`** (`5.124` tokens)
  - Estados UTF-8 `1..7` (DFA mínimo de 8 estados RFC 3629): **`99,6% – 99,9%`** del vocabulario bloqueado.
- **Almacenamiento en `safetensors` y latencia:** Matriz empaquetada por bits `[16384, 256]` en `int64` = **`32,00 MiB`** + tabla UTF-8 `[8, 256]` `int64` (`16 KB`) + LUTs 1D (`64 KB`). Búsqueda en GPU para `[B=8, T=1000]`: **`~0,8 ms`**.
- **Puerta de seguridad obligatoria:** Antes de desplegar, barrer los **500.000.000 de tokens del shard 0** + suite de tortura Unicode/catalán/espacios y exigir **`false_bans == 0`**. (Red de seguridad opcional en ablaciones: penalización `-12.0` en lugar de `-inf` para bans BPE no-UTF8 si hubiera duda, manteniendo `-inf` exacto en el DFA UTF-8.)

---

## 2. FM-Index Multi-Vista Invertido + Trie Morfológico Euskera de 12 Bytes

### 2.1 Construcción en CPU Local (`Ryzen 9 9955HX`, `31,2 GB RAM`) con `libsais16_omp`
- **Centinela entre filas:** Concatenar las filas de `1.001` tokens insertando el centinela `0` (`<bos>`, ausente en el corpus) entre cada fila e invertir el array a $T^{\text{rev}}$ ($N = 500{,}5\text{M}$ Minigolfo; $N = 2{,}004\text{B}$ Golfo). Detener toda búsqueda hacia atrás en `0` (`<bos>`) y `1` (`<eos>`) para impedir n-gramas espurios entre filas.
- **Algoritmo:** **`libsais16_omp`** (C + OpenMP 32 hilos, alfabeto nativo `uint16_t` y **`int32_t` SA** incluso para los `2,004B < 2^{31}-1` tokens de Golfo!).
  - **Minigolfo (`500,5M`):** `T_rev` (`1,0 GB`) + `SA` (`2,0 GB`) + aux (`0,1 GB`) = **`3,1 GB` pico RAM**, **`< 25 s` por vista**.
  - **Golfo (`2,004B`):** `T_rev` (`4,0 GB`) + `SA` (`8,0 GB`) + aux (`0,6 GB`) = **`12,6 GB` pico RAM**, **`< 90 s` por vista** (construyendo cada vista secuencialmente y liberando `SA` antes de armar la Wavelet Matrix).
- **Truco Zero-SA en inferencia:** Al indexar $T^{\text{rev}}$, el rango `BWT[l_k : r_k]` del contexto invertido $(x_{t-1}, \dots, x_{t-k})$ contiene **directamente todos los tokens siguientes $x_t$**. Mediante `range_list_freq(l_k, r_k)` (DFS con poda top-`K=64` sobre la Wavelet Matrix, **`2–5 µs`**), **`SA` se descarta tras la construcción y jamás se guarda en el checkpoint**.

### 2.2 Las Tres Vistas Complementarias (Empaquetadas en `*.safetensors`)
1. **Vista 1 — FM-Index Crudo (`1..∞`-gramas exactos):** Wavelet Matrix de 14 bits sobre $\text{BWT}(T^{\text{rev}})$ (`931 MB` fijo / `~640 MB` Huffman-WM en Minigolfo; `3,73 GB` / `~2,55 GB` en Golfo). Suavizado recursivo Pitman-Yor/PPM-D sobre todas las profundidades activas respaldado en $G_0 = P_{\text{neural}}$.
2. **Vista 2 — FM-Index Canónico ($\phi_{\text{canon}}$):** `NFC -> NFD -> quitar categoría Mn (tildes) -> .lower() -> quitar ' ' inicial` *(sin NFKC para no colapsar ordinales del BOE `1.º`/`2.ª`!)*. Medido en `spanislm-16k`: **`V_c = 12.503` clases** (`2.266` clases multi-token cubriendo `6.147` tokens). La probabilidad canónica $P_{\text{FM,canon}}(\hat{w})$ se desagrega sobre $w \in \phi^{-1}(\hat{w})$ condicionalmente con $P_{\text{neural}}(w \mid w \in \phi^{-1}(\hat{w}))$.
3. **Vista 3 — `MorphSuffixTrie` (Ataque Directo al Euskera `1,061` BPB y Flexión Ibérica):**
   - En cada frontera de token dentro de una palabra `\p{L}+`, indexa los últimos `2..12` bytes UTF-8 invertidos (incluyendo `' '` `0x20` inicial para cubrir también prefijos de palabra como `" Gipuzko"` o `" disposi"`) → recuentos exactos del siguiente token BPE.
   - Poda nodos con frecuencia `< 5` (Mini) / `< 8` (Golfo) → `~2,5M–3,5M` nodos, top-`K ≤ 8` continuaciones/nodo en formato CSR plano (`135 MB` Mini / `320 MB` Golfo). Búsqueda: `≤ 12` búsquedas binarias (**`< 300 ns/token`**).

| Buffer registrado en `*.safetensors` (`persistent=True`) | Minigolfo (14b fijo) | Minigolfo (Huffman-WM) | Golfo (14b fijo) | Golfo (Huffman-WM) |
|---|---:|---:|---:|---:|
| Vista 1: Raw Reversed FM-Index WM | `931 MB` | `~640 MB` | `3.726 MB` | `~2.550 MB` |
| Vista 2: Canonical Reversed FM-Index WM (`V_c=12.503`) | `931 MB` | `~590 MB` | `3.726 MB` | `~2.350 MB` |
| Vista 3: `MorphSuffixTrie` (12B CSR) | `135 MB` | `135 MB` | `320 MB` | `320 MB` |
| Product DFA Bit-Packed + Blanqueo $\Sigma^{-1/2}$ | `35 MB` | `35 MB` | `35 MB` | `35 MB` |
| **Total Buffers No-Paramétricos Fase 0** | **`2,03 GB`** | **`~1,40 GB`** | **`7,81 GB`** | **`~5,26 GB`** |

### 2.3 Regla de Causalidad Estricta de Índices (Resolución del Consejo #2 + #4)
- **Co-entrenamiento Época 1:** Particionar las filas en **20 bloques secuenciales** $B_0..B_{19}$ (`25k` filas/bloque en Mini; `100k` en Golfo). Al entrenar el bloque $B_m$, consultar **exclusivamente** $B_0 \cup \dots \cup B_{m-1}$ (`0%` fuga de filas futuras, `0%` autofuga).
- **Co-entrenamiento Época 2+:** Todas las filas ya fueron vistas legalmente en Época 1; consultar resta exacta 20-fold OOF `c(FULL) - c(B_m)` en 2 consultas (`0%` autofuga, habilita singletons `count=1`).
- **Exportación (`ck_010..ck_100`):** Cada corte empaqueta su FM-Index + MorphTrie construido estrictamente sobre `[0 .. filas_vistas(corte))`.

---

## 3. Pila de Adaptación Causal Online dentro de Ventana (`forward()`-only, 0 Autograd, `PR #149`)

> **Invariantes absolutos:** Todos los estados se crean locales dentro de `forward()`, separados por índice `b`, reseteados a estado inicial en `input_ids == 1` (`<eos>`), operando estrictamente sobre observaciones pasadas `(h_{t-1}, x_t)` antes de emitir `logits[:, t]`, en **FP32**, y micro-batcheados internamente en sub-lotes de **`b_sub ≤ 4`** (eliminando cualquier riesgo de OOM durante `lm_eval --batch_size auto`).

### 3.1 Módulo B — GPU `L(t,i)` Online Intra-Doc HPY-PPM-C DAWG ($G_0 = P_{\text{neural}}$)
1. **Matriz de longitudes de sufijo $L(b,t,i)$ sin bucles en 10 pasos de doblado paralelo:**
   - `M_doc = (i < t) & (doc_id[t] == doc_id[i])`; `L = ((x[t] == x[i]) & M_doc).to(int16)`.
   - Para `step in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)`: `L = torch.where(L == step, L + pad(L[:-step, :-step]), L)` (`< 0,5 ms` en GPU).
2. **Recursión Pitman-Yor compacta sobre IDs locales `0..T-1` (`U ≤ 1000`):**
   - Escalera geométrica de órdenes $m \in \{0, 1, 2, 3, 5, 8, 14, 24\}$. Para cada $m$, acumular recuentos causales de continuación `x[i+1]` con `(L >= m) & M_doc`.
   - Recursión bottom-up desde medida base neuronal $G_0 = P_{\text{neural}}$:
     $$P_m(w) = \frac{\max(c_m(w) - d_m, 0)}{C_m + \theta_m} + \frac{\theta_m + d_m U_m}{C_m + \theta_m} P_{m_{\text{prev}}}(w)$$
   - Sin match ($C_m = 0$), el peso de respaldo es exactamente `1,0` (cero dilución). Acumula un escalar `base_scale[b,t]` y masa aditiva dispersa sobre tokens vistos `copy_mass[b,t,loc]`, proyectando una única vez a `V = 16.384` (`~2 ms`, `< 90 MB` VRAM).

### 3.2 Módulo C — Whitened Continuous Neural Cache (Grave 2017)
- **Offline (solo train):** Estimar $\mu, \Sigma$ sobre 50k filas de train con shrinkage Ledoit-Wolf ($\epsilon = 10^{-2}\text{tr}(\Sigma_0)/d$); guardar $W_{\text{wh}} = \Sigma^{-1/2} \in \mathbb{R}^{d \times d}$ (`1 MB` FP32 en `safetensors`).
- **Online:** $\tilde{h}_{b,t} = \text{norm}(W_{\text{wh}}(h_{b,t}-\mu))$; $S[b,t,i] = \theta_c \langle \tilde{h}_{b,t}, \tilde{h}_{b,i}\rangle - \lambda_{\text{rec}}\log(1 + t - i)$ enmascarado con `M_doc`; $A = \text{softmax}_i(S)$; dispersión sobre `x[b,i+1]` con rampa $\gamma_c(t) = n_{\text{doc}}(t)/(n_{\text{doc}}(t) + \kappa_c)$ (`~0,4 ms`, `< 50 MB` VRAM).

### 3.3 Módulo A — Chunked (`C=32`) Dual-Primal Preconditioned RLS + Titans-Momentum en `lm_head` + $\Delta b_t$ (0 Autograd)
Matemáticamente **idéntico bit-a-bit** a actualizar $\Delta W_t, M_t \in \mathbb{R}^{V \times d}$ en cada token, pero ejecutado con GEMMs de Tensor Core cada `C = 32` tokens y micro-batcheado en `b_sub ≤ 4` (**`≤ 281 MB` VRAM pico constantes**, inmune al dummy-probe de `--batch_size auto`!):
1. **Ganancias Kalman RLS ($P_t \in \mathbb{R}^{d \times d}$, cabe en caché L2):** $P_0 = \lambda_{\text{rls}}^{-1}\Sigma^{-1}$ (reseteado en `<eos>`). Para cada $t$: $q_t = P_t h_t$, $k_t = q_t / (\rho_{\text{rls}} + h_t^\top q_t)$, $P_{t+1} = \rho_{\text{rls}}^{-1}(P_t - k_t q_t^\top)$ (simetrizar cada 32 pasos).
2. **Por bloque de 32 tokens ($t_0 = 0, 32, \dots$):**
   - Inicio de bloque: 1 GEMM `H_blk @ dW_blk.T` da las contribuciones inter-bloque de los 32 tokens.
   - Bucle interno `j = 0..31`: gradiente exacto cerrado $g_{t-1} = e_{x_t} - p_{t-1}$ (sobre probabilidades ya enmascaradas por el Product DFA!) guardado en `G_blk[b_sub, 32, V]`. Delta intra-bloque dual exacto:
     $$\Delta s^{\text{intra}}_j = \eta_W \sum_{i < j} \frac{\gamma_w^{j-i} - \beta_m^{j-i}}{\gamma_w - \beta_m}\,(k_i^\top h_j)\,g_i + \Delta b_j$$
     con puerta de warmup causal $g_{\text{warm}}(t) = \min(1, t/48)$ y recorte suave `6 * tanh(ds / 6)`.
   - Fin de bloque: 1 GEMM actualiza `M_blk` y `dW_blk` (anulando filas previas a `<eos>` si hubo corte).
- **Coste:** `~12–18 ms` por 8 ventanas (`< 3 s` en todo el examen de 600 documentos).

### 3.4 Módulo D — Temperatura Causal Newton-1D + Meta-Mezclador `Soft-Bayes + Fixed-Share`
1. **Temperatura Causal Newton-1D ($\beta_t = 1/\tau_t \in [0,5;\,2,0]$):** Sobre $z_t = z_{\text{base},t} + \Delta s_{\text{RLS},t}$, derivadas exactas $\ell'(\beta_t) = \mu_z - z_{t,x_{t+1}} + \lambda_\beta(\beta_t-\beta_0)$ y $\ell''(\beta_t) = \text{Var}_{p_t}(z_t) + \lambda_\beta > 0$:
   $$H_{t+1} = \gamma_\beta H_t + \text{Var}_{p_t}(z_t), \qquad \beta_{t+1} = \text{clip}\!\left(\beta_t - \frac{\ell'(\beta_t)}{H_{t+1} + H_0},\; 0{,}5,\; 2{,}0\right)$$
2. **Meta-Mezclador `Soft-Bayes + Fixed-Share` sobre $M = 5$ expertos `[Neural+RLS+β, FM_Raw, FM_Canon+Morph, DAWG, Cache]`** (todos pre-enmascarados por el Product DFA):
   $$\tilde{w}_{t+1,m} = w_{t,m}\!\left[(1 - \eta_{\text{sb}}) + \eta_{\text{sb}}\,\frac{P_t^{(m)}(x_{t+1})}{P_{\text{mix},t}(x_{t+1}) + 10^{-12}}\right], \qquad w_{t+1,m} = (1 - \alpha_{\text{fs}})\,\tilde{w}_{t+1,m} + \alpha_{\text{fs}}\,\pi_m$$

---

## 4. Calibración Sin Tocar el Examen y Ganancias Honestas (Descontando Solape)

- **Protocolo de calibración 100% limpio (`dev_mirror`, cero memorización, cero contacto con `evals/bpb_heldout`):**
  - Usar `ck_050` (que solo vio las primeras `~382.500` filas) evaluado sobre `1.000` documentos construidos estrictamente a partir de las **filas no vistas `385.000..499.999`**, estratificados a `40/20/20/20` (`ES/CA/GL/EU`) y `82%` Wiki / `18%` Boletín-regex (divididos 700 tune / 300 check), con FM-Index dev sobre `0..382.500`.
  - Ajustar los ~13 escalares + 4 pesos prior $\pi$ en `< 15 min` en la RTX 5070, congelar en JSON y lanzar una sola evaluación oficial sobre `ck_100`.

| Módulo Fase 0 | Marginal sobre `picaro-v6` (`0,9393`) | Marginal sobre `Quijote-X` limpio *(sin CopyAbstain/ROSA/UTF8)* |
|---|---:|---:|
| 1a. DFA UTF-8 8 estados | `0,0 mBPB` *(ya incluido en `picaro-v6`)* | `-1,6 a -2,0 mBPB` |
| 1b. Product DFA BPE-Merge + Lookahead | `-1,5 a -3,0 mBPB` | `-1,8 a -3,5 mBPB` |
| 2. Multi-View FM-Index (`Raw + Canon + Basque MorphTrie`) | `-3,0 a -6,5 mBPB` | `-8,5 a -14,0 mBPB` |
| 3. Módulo B: GPU `L(t,i)` HPY-PPM-C DAWG ($G_0$) | `-5,0 a -10,5 mBPB` *(55% solape con CopyAbstain)* | `-14,0 a -22,0 mBPB` |
| 4. Módulo C: Whitened Continuous Cache | `-3,5 a -7,0 mBPB` | `-6,0 a -11,0 mBPB` |
| 5. Módulo A: Chunked `C=32` RLS + Titans (0 autograd) | **`-8,0 a -15,0 mBPB`** *(máx. ortogonalidad)* | `-5,5 a -11,0 mBPB` |
| 6. Módulo D: Soft-Bayes + Fixed-Share + Newton-$\beta$ | `-3,5 a -7,0 mBPB` | `-5,0 a -9,5 mBPB` |
| **Total Apilado Honesto** | **`-24,5 a -49,0 mBPB` (centro `~0,905` BPB)** | **`-42,4 a -73,0 mBPB` (centro `-56 mBPB`)** |
