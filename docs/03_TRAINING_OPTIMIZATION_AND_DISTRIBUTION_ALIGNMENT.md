# 03 — Dinámica de Entrenamiento, Optimizadores Híbridos, Pérdidas Auxiliares y Alineamiento de Distribución

> **Garantía de consistencia:** Receta 100% libre de contradicciones matemáticas, verificada contra `baseline/train.py`, `leaderboard/comun.py` y las reglas de orden estricto de filas (`afaac338`, `EOS_ID=1`, `CTX=1000`).

---

## 1. Resolución de Conflictos entre Pérdidas Auxiliares

### 1.1 El Bug Letal Detectado: `BPE-by-Construction × Shared-Logit MTP`
Si se aplica la máscara canónica BPE $\mathcal{M}_{\text{BPE}}(q_t)$ a los logits $z_t^{\text{raw}}$ (para predecir $y_{t+1}$) y se reutilizan esos mismos logits para supervisar $y_{t+2}$ (`Shared-Logit MTP`):
1. **Explosión `NaN`/`+∞`:** $y_{t+2}$ obedece al estado de autómata $q_{t+1}$, **no** a $q_t$. Cuando $x_t$ es un byte inicial UTF-8 (`0xC3`) o fundiría con $y_{t+2}$, $\mathcal{M}_{\text{BPE}}(q_t)[y_{t+2}] = -\infty \implies \mathcal{L}_{t+2} = +\infty$.
2. **CE Negativa Divergente:** Mezclar numerador sin máscara con denominador enmascarado $\operatorname{LSE}(z_t^{\text{canon}})$ rompe $\sum_v p_v = 1$ y hace diverger los logits ilegales a $+\infty$.
3. **Resolución del Consejo:** **Eliminar `Shared-Logit MTP` concurrente.** Combinar dos pérdidas auxiliares **100% ortogonales** tanto en profundidad como en horizonte temporal:
   - **`HTSS-MTP (K=512) + Soft-MTP` en Capa $L$ (horizonte exacto $k=2$):** Como el adaptador condiciona en $[h_t^{(L)}; \hat{e}_{t+1}]$, el estado BPE exacto para $y_{t+2}$ es **$q_{t+1}$** (ya calculado para la posición $t+1$), aplicado directamente sobre el subconjunto de `512` candidatos. Cero `NaN`, cero difusión sobre los logits primarios $t+1$.
   - **`CPL-InfoNCE + Weak-SIGReg` en Capa $\ell_{\text{CPL}} = \lfloor 2L/3 \rfloor$ (horizonte semántico $\mathcal{W}_{\text{mid}} = \{t+3, \dots, t+8\}$):** Empieza en $t+3$ (cero solapamiento con $k=2$) y actúa a 6–7 capas de `lm_head` (cero conflicto de *gauge*).

### 1.2 Ecuación Total y Calendario de Apagado Estricto (`u = FLOPs_usados / FLOPs_totales`)
$$\mathcal{L}_{\text{total}}(u) = \mathcal{L}_{\text{NTP}}^{\text{SNIS+RHO}} + \lambda_{\text{MTP}}(u)\,\mathcal{L}_{\text{HTSS-SoftMTP}} + \lambda_{\text{CPL}}(u)\,\mathcal{L}_{\text{CPL-InfoNCE}} + \lambda_{\text{SIG}}(u)\,\mathcal{L}_{\text{Weak-SIGReg}} + \lambda_z(u)\,\mathcal{L}_{z\text{-loss}} + \lambda_{\text{CD}}(u)\,\mathcal{L}_{\text{ConfDamp}}$$

1. **Primary Canonical NTP:** Nunca enmascarar `<eos>`; al ver `x_t == 1`, el autómata BPE+UTF-8 reinicia al estado de inicio de documento $q_0$.
2. **`HTSS-MTP (K=512) + Soft-MTP` (`+0,50%–0,62%` FLOPs amortizados):**
   - Máscara estricta intra-documento: $m_{b,t}^{\text{MTP}} = \mathbf{1}[t \le T-2] \cdot \mathbf{1}[x_{b,t} \ne 1] \cdot \mathbf{1}[y_{b,t} \ne 1]$.
   - Embedding blando *Soft-MTP*: $\hat{e}_{t+1} = (1-\gamma)e(y_t) + \gamma\sum_{v \in \text{Top32}(p_t^{\text{canon}})} \hat{p}_{t,v} e(v)$ (straight-through; $\gamma: 0 \to 0{,}50$ en $u \in [0{,}05;\,0{,}20]$).
   - Adaptador cuello de botella `r=128` (Mini) / `r=160` (Golfo) + `256` head exactos + `256` tail compartidos ($\propto p_{\text{uni}}^{0.75}$, corrección $-\log q(v)$ + máscara $\mathcal{M}_{\text{BPE}}(q_{t+1})$).
   - **Calendario $\lambda_{\text{MTP}}(u)$:** Warmup `0 → 0,25` (`[0; 0,03]`) → meseta `0,25` (`[0,03; 0,50]`) → coseno `0,25 → 0,00` (`[0,50; 0,70]`) → **APAGADO TOTAL (`u > 0,70`, 0 FLOPs)**.
3. **`CPL-InfoNCE + Weak-SIGReg` (`+0,06%–0,07%` FLOPs amortizados):**
   - Stride $s=4$ con fase rotatoria $\phi = \text{step} \bmod 4$, estrictamente intra-documento (`doc_id[t+δ] == doc_id[t]`), objetivo EMA ($\tau=0{,}996$) ponderado $0{,}8^{\delta-3}$ en $\{t+3..t+8\}$, **excluyendo negativos del mismo documento** ($\tau_{\text{NCE}} = 0{,}07$).
   - `Weak-SIGReg`: `32` proyecciones aleatorias por paso, distancia característica Epps-Pulley a $\mathcal{N}(0,1)$.
   - **Calendario:** $\lambda_{\text{CPL}}$: `0 → 0,05` (`[0; 0,05]`) → `0,05` (`[0,05; 0,55]`) → coseno `0,05 → 0,00` (`[0,55; 0,75]`) → **APAGADO TOTAL (`u > 0,75`)**; $\lambda_{\text{SIG}} = 0{,}10\,\lambda_{\text{CPL}}$.
4. **`Z-loss`:** $\text{mean}(\operatorname{LSE}(z^{\text{canon}})^2)$, $\lambda_z = 10^{-4}$ decayendo linealmente a `2e-5` en $u \in [0{,}95;\,1{,}00]$.

---

## 2. Partición Disjunta del Optimizador Híbrido (Con `assert` en Runtime)

| Grupo | Optimizador | Tensores Asignados | Hiperparámetros (Mini / Golfo) | Guardrails Críticos |
|---|---|---|---|---|
| **G1: 2D Densas** | **Full Two-Sided SOAP + CWD** | **Separados** `W_q, W_k, W_v, W_o`; `L0–L1` y Shared `W_gate, W_up, W_down`; `W_lat_down/up`; `UltraMem query/out`; `HTSS/CPL/FactorEngram/Bilin` | `lr=1,5e-3 / 1,2e-3`, `betas=(0,90; 0,95)`, `freq=10`, `eps=1e-8`, `CWD=0,10→0,15` (Ep2+) | **Jamás fusionar QKV ni gate+up.** Factores Kronecker en FP32; fallback automático a SOAP 1-sided si `cond > 1e5` o `dim > 2048`. |
| **G2: 3D MoE** | **NorMuon Polar Express (5+1) + Cautious Mask + CWD** | Tensores 3D separados `experts.W_gate/up/down` | `lr=1,8e-2 / 1,5e-2`, `mom=0,95` Nesterov, `nor_beta2=0,95`, `CWD=0,05→0,12` | **Zero-Grad Guard** (`||M_e||_F < 1e-7 → skip`); máscara cautelosa `1[O⊙G>0]` reescalada. |
| **G3a: Emb Atados** | **Safe Dense-Only AdEMAMix** | `emb.weight / lm_head.weight` | `lr=3,0e-3 / 2,5e-3`, `α=3,0`, `β3=0,998`, `T_ramp=15%`, `wd=0,01→0,02` | Memoria lenta protege tokens raros EU/GL/CA. |
| **G3b: Aux 1D Densos** | **Safe Dense-Only AdEMAMix** | RMSNorms, QK-Norms, Query BN affine, **Clean-CLB Cayley**, CanonConv 1D, KAN7 knots, MoE++ Constant, puertas | `lr=2,0e-3 / 1,5e-3`, `α=5,0`, `β3=0,999`, `T_ramp=15%`, `wd=0,0` | **`assert` bloqueante:** prohíbe cualquier nombre `engram\|chorus\|hash\|ultramem\|router\|moe_bias` (evita fallo de PR `#192`/`#236`). |
| **G4a: Routers** | **Fused AdamW** | `router.weight` (`bias_bal` sin gradiente) | `lr=1,0e-3 / 8e-4`, `wd=0,01→0,05` (Ep2+), `clip=0,5` | Previene saturación temprana de routers en Ep2. |
| **G4b: UltraMemV2** | **`Row-Adam INT8 + SR-BF16` (Active-Slot-Only WD)** | `ultramem.keys_1/2` (`wd=0`), `ultramem.values` | Keys `2,0e-3 / 1,5e-3`; Vals `4,0e-3 / 3,0e-3`, **Active-Slot-Only WD** `0,0→0,08` | **Bug crítico evitado:** WD global de AdamW destruye slots inactivos exponencialmente; aplicar WD **solo a slots tocados en el paso**. |
| **G4c: Chorus/Morph** | **`Row-Adam INT8 + SR-BF16` (Active-Bucket-Only WD)** | Banco Chorus `4M` (PPMI-SVD), tabla morfológica EU | **Congelar `Chorus` en `u ∈ [0; 0,015]`**, rampa a `1,5e-3`; Active WD `0,005→0,04` | Congelar el `1,5%` inicial preserva la inicialización espectral PPMI-SVD. |

### 2.1 CBS Batch-Size Warmup, WSD-S `1-sqrt`, Cooldown Weight Soup y Auto-Destilación EMA
- **Batch-Size Warmup en 2 etapas (orden estricto sin saltar filas):**
  - **Minigolfo:** `B = 24` ($u \in [0; 0,10]$) → `B = 48` ($u \in (0,10; 0,80]$) → `B = 64` ($u \in (0,80; 1,00]$).
  - **Golfo:** `B = 32` → `B = 64` → `B = 96`.
  - Fase 1 corre a $0{,}707\,\eta_{\max}$; en $u=0{,}10$ sube a $1{,}0\,\eta_{\max}$ en `0,5%` de pasos ($\sqrt{B_2/B_1}$). En $u=0{,}80$ no sube LR: la caída de varianza se suma al cooldown `1-sqrt` (`floor=0,01`).
- **WSD-S Cooldown Weight Soup (1 sola pasada, 0% FLOPs extra):**
  - Activar $\theta_{\text{EMA-cd}}$ ($\tau=0{,}995$) desde $u=0{,}80$, guardar cortes en `{0,80; 0,90; 0,95; 1,00}` y exportar `ck_100`:
    $$\theta_{\text{soup}} = 0{,}45\,\theta(1{,}00) + 0{,}25\,\theta_{\text{EMA-cd}}(1{,}00) + 0{,}15\,\theta(0{,}95) + 0{,}10\,\theta(0{,}90) + 0{,}05\,\theta(0{,}80)$$
  - **Fix de `Query BatchNorm`:** Congelar estadísticas `running_mean/var` en $u=0{,}98$ e interpolarlas con los mismos pesos de la sopa.
- **Auto-Destilación EMA Born-Again (presupuestada explícitamente en `+0,50%` FLOPs):** En $u \in [0{,}82;\,0{,}97]$, ejecutar un forward sin gradiente de $\theta_{\text{EMA-cd}}$ solo en el **`10%` de pasos con mayor peso SNIS** (protegiendo Wiki/Boletín EU/CA/GL) con $T_{\text{KD}}=1{,}5$, $\lambda_{\text{KD}}=0{,}15 \to 0$ en $u=0{,}97$.

---

## 3. Alineamiento de Distribución 100% Train-Only y Anti-Sobreajuste Época ≥ 2

### 3.1 Clasificador Determinista de Segmentos (CPU Offline `< 3 min`, 0 Contacto con Examen)
Dividir cada fila de 1.001 tokens en documentos en `EOS_ID=1` y puntuar deterministamente (semilla `101`, estrictamente sobre filas del train):
1. **Idioma (`ES/CA/GL/EU`, `>99,7%`):** Semillas léxicas cerradas + 2 rondas de self-training con char `3–5`-gramas L2 (verificando marginales `70/10/10/10 ± 0,5%`).
2. **FineWiki PU (`p_wiki ∈ [0,1]`):** Clasificador Positive-Unlabeled (calibración Elkan-Noto al prior `20%` FineWiki) para rescatar el `~5–8%` extra de prosa enciclopédica dentro de FineWeb-2.
3. **Boletines Oficiales Ibéricos (`p_gaz ∈ [0,1]`):** Detector jurídico-administrativo en 4 lenguas (`Artículo/Article/Artigo/artikulua`, `Disposición/Disposició/Xedapen`, `Real Decreto/Dekretua`, `Resolución/Ebazpena`, `BOE/DOGC/DOG/BOPV/EHAA`, `Ley/Llei/Lei/Legea \d+/\d{4}`) + 1 ronda de auto-expansión TF-IDF sobre el top `1,5%`.

### 3.2 SNIS Temperado y Recortado en 3 Fases + Balanceo MoE Ponderado + RHO-1 Causal (0% FLOPs Neuronales)

| Fase | Progreso $u$ | $\epsilon_{\text{web}}$ | $\tau_{\text{lang}}$ | $\tau_{\text{dom}}$ | $[w_{\min}, w_{\max}]$ (Mini / Golfo) | $\text{ESS}/N$ objetivo |
|---|---:|---:|---:|---:|---:|---:|
| **Fase 1 (Base)** | `0,00 → 0,25` | `0,50` | `0,50` | `0,35` | `[0,50; 2,00]` / `[0,50; 2,00]` | `≥ 0,85` |
| **Fase 2 (Transición)** | `0,25 → 0,80` | `0,25` | `0,85` | `0,65` | `[0,30; 3,50]` / `[0,28; 4,00]` | `0,60 – 0,72` |
| **Fase 3 (Cooldown)** | `0,80 → 1,00` | `0,10` | `1,00` | `0,85` | `[0,15; 5,00]` / `[0,12; 6,00]` | `0,42 – 0,55` |

- **Normalización global con guarda de batch:** Dividir por la media global precalculada $\bar{w}_{\text{global}}(u)$ y aplicar clamp suave de batch `[0,65; 1,50]` (evitando que lotes homogéneos anulen SNIS).
- **Balanceo MoE ponderado por SNIS:** Sustituir recuento bruto por carga ponderada $\tilde{c}_e = \sum \tilde{w}_{b,t}\mathbf{1}[e \in \text{TopK}]$ en la actualización de $b_e$ ($\gamma_{\text{bal}} = 10^{-3} \to 0$ en `[0,80; 0,95]`), asignando `2×` más expertos especializados a CA/GL/EU.
- **RHO-1 100% Causal a `0,00%` FLOPs Neuronales (Resolución #3 + #4):** Puntuar tokens con un **FM-Index de Alto Registro (`p_wiki > 0,5` o `p_gaz > 0,5`) construido en Prefix-Shard estricto en Época 1** (bloque $m$ solo ve $B_0..B_{m-1}$) y **20-fold OOF en Época 2+**; peso continuo suave $r_{b,t} = 1 + \kappa(u)\tanh(\text{zscore}(\ell^{\text{NTP}} - \mathcal{L}_{\text{ref}}))$ con $\kappa = 0{,}35 \to 0$ en `[0,85; 0,95]`.

### 3.3 Pila Anti-Sobreajuste Época ≥ 2 (`Jha et al. 2026` + `AntiMem v2`)
Protege especialmente las `~10M` de tokens únicas de FineWiki EU/CA/GL en Minigolfo (multiplicador `1,25×` en filas High-SNIS $\tilde{w}>2$; reducido a `0,55×` en Golfo donde hay `4×` datos únicos). Toda la pila decae a **`0,00` en $u \in [0,95;\,1,00]$**:

| Mecanismo | Pico Minigolfo (`Std / High-SNIS`) | Pico Golfo (`Std / High-SNIS`) | Regla |
|---|---:|---:|---|
| `expert_output_dropout` (Jha-2026) | `0,25 / 0,32` | `0,15 / 0,20` | Anula salidas de expertos completos (siempre `≥ 1` activo). |
| `ultramem_slot_dropout` | `0,30 / 0,38` | `0,18 / 0,24` | Drop entre Top-64 slots, renormalizando pesos vivos. |
| `chorus_lookup_dropout` | `0,20 / 0,25` | `0,12 / 0,15` | Impide que el tronco descanse en atajos léxicos memorizados. |
| `router_noise` ($\sigma$) | `0,15·std(s)` | `0,10·std(s)` | Rompe la congelación temprana de routers en Ep2. |
| `Confidence-Damping` (`AntiMem v2`) | $\lambda=0{,}35, \tau=0{,}92$ | $\lambda=0{,}20, \tau=0{,}92$ | $\mathbf{1}[p_y>\tau](p_y-\tau)^2$; cero sesgo en tokens inciertos. |
| `NEFTune` (solo Ep ≥ 2) | $\alpha = 5{,}0$ | $\alpha = 3{,}0$ | Solo sobre embeddings continuos (nunca corrompe IDs discretos!). |
