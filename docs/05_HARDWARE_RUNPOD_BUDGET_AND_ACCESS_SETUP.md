# 05 — Factibilidad de Hardware Local, Presupuesto RunPod (Tarifas en Vivo) y Guía de Accesos (RunPod + HF)

> **Auditoría verificada en vivo** el 31/12/2026 contra tu máquina local, Hugging Face (`HfApi`) y la GraphQL API de RunPod.

---

## 1. Auditoría de tu PC Local: Qué SÍ y Qué NO Hacer en Local

**Especificaciones medidas de esta máquina:**
- **CPU:** AMD Ryzen 9 9955HX (**16 núcleos / 32 hilos**)
- **RAM:** `31,2 GB` (`~22–26 GB` disponibles cerrando apps / en WSL2)
- **GPU:** NVIDIA GeForce **RTX 5070 Laptop GPU (`12 GB` GDDR7, 120 W TGP, `384 GB/s`, `~43–45 TFLOPS` BF16 pico, `~10,8 GB` útiles bajo Windows WDDM)**
- **Disco:** `C:` `153,3 GB` libres | `D:` `94,6 GB` libres
- **Entorno ya instalado:** `uv`, Python `3.12.13`, `WSL2 Ubuntu-24.04`, `git`, `gh` (`Kripta-Studios`), `hf` (`AlvaroSchwiedop`), `node`/`npx`.

### Veredicto de Factibilidad
- **SÍ (100% factible en local a `$0`):**
  1. **Toda la Fase 0 completa (`S0.0 → S0.8`):** Construcción y verificación del Product DFA BPE+UTF-8 (`< 2 min`, `< 2 GB` RAM), construcción del FM-Index Wavelet-Matrix con `libsais16_omp` (`3,1 GB` RAM y `< 25 s/vista` en Minigolfo; `12,6 GB` RAM y `< 90 s/vista` en Golfo 2B usando `int32` SA!), `MorphSuffixTrie` (`< 2 min`), y evaluación completa `lm_eval` de `baseline` (`1,5 GB` VRAM), `picaro-v6` (`3,0 GB` VRAM) y `Quijote-X-Mini` (`4,4 GB` VRAM + `2 GB` buffers).
  2. **Suite `PR #149`, tests unitarios y `verificar.py` local.**
  3. **Smoke tests de código (`Quijote-X-Mini` con `Row-Adam INT8 + SR-BF16`):** Gracias al hallazgo del Consejero #1 (`9,11 GB` VRAM pico con `mb=8`!), incluso un micro-run de 10M–20M tokens de `Quijote-X-Mini` cabe en tu RTX 5070 12 GB para validar que no hay bugs antes de gastar 1 céntimo en RunPod.
- **NO (Necesitamos alquilar en RunPod para entrenar `3e17` y `1,2e18`):**
  1. **Muro de ancho de banda y cómputo:** Los MoE pequeños de gran vocabulario/memoria están limitados por ancho de banda HBM (`picaro-v6` rindió `67,4 TFLOPS` efectivos en una B200 de `8,0 TB/s`). Tu RTX 5070 Laptop tiene **`20,8×` menos ancho de banda (`384 GB/s`)** y límite térmico de 120 W: un solo run de Minigolfo (`3e17`) tardaría **`18–45+ horas`** (y **`80–160+ horas`** en Golfo, donde además `Quijote-X-Golfo` de `30,1 GB` VRAM no cabe en 12 GB y haría OOM).
  2. **Decisión económica obvia:** Alquilar **`1× H200 SXM` en RunPod cuesta solo `~$11,40` por un run completo de Minigolfo (`~2,15 h`)**, ahorrándote 30+ horas de desgaste térmico en el portátil.

---

## 2. Tarifas RunPod Verificadas en Vivo y Mejor GPU (`$/FLOP`)

| GPU (Secure Cloud On-Demand) | VRAM | Ancho Banda | Precio/hora | Stock Vivo | **Minigolfo `3e17`** (`Quijote-X-Mini`) | **Golfo `1,2e18`** (`Quijote-X-Golfo`, `30,1 GB` train) | Veredicto |
|---|---:|---:|---:|---|---:|---:|---|
| **`1× H200 SXM`** 🏆 | `141 GB` | `4,8 TB/s` | **`$5,29/h`** | **High** | `~2,15 h` → **`$11,37`** | `~7,4 h` → **`$39,15`** | **GANADOR `$/FLOP` Minigolfo y ablaciones** |
| **`1× B200`** 🏆 | `180 GB` | `8,0 TB/s` | **`$8,99/h`** | **High** | `~1,40 h` → **`$12,59`** | `~4,6 h` → **`$41,35`** | **GANADOR Golfo (`+$2,20` vs H200, ahorra `2,8 h`!)** |
| `1× H100 SXM` | `80 GB` | `3,35 TB/s` | `$4,39/h` | High | `~3,0 h` → `$13,17` | `~9,5–10,5 h` → `~$44` *(cabe gracias a `Row-Adam INT8` `30,1 GB`!)* | Peor `$/FLOP` que H200 y B200 |
| `2× H100 SXM` | `160 GB` | `6,7 TB/s` | `$8,78/h` | High | `~1,55 h` → `$13,61` | `~5,5 h` → `$48,29` | **Evitar:** más caro y lento que `1× B200` |
| `1× RTX PRO 6000` *(dark horse)* | `96 GB` | `1,8 TB/s` | `$2,69/h` | Medium | `~4,0 h` → **`$10,76`** | `~14 h` → `~$38` | Opción económica si no importa esperar |
| `1× A100 SXM 80G` | `80 GB` | `2,0 TB/s` | `$2,19/h` | Medium | `~6,4 h` → `$14,02` | `~22 h` → `~$48` | Lenta y peor `$/FLOP` |
| `1× RTX 5090` | `32 GB` | `1,79 TB/s` | `$1,39/h` | Low | `~6–8 h` → `~$10` *(apretada)* | OOM en 6,33B | Solo útil para pruebas pequeñas |

- **Almacenamiento RunPod:** **Network Volume** (persistente entre pods, requiere Secure Cloud): **`$0,09/GB/mes`** (`100 GB = $9/mes = $0,30/día`). Egress: **`$0` gratis**. **Trampa a evitar:** nunca dejar un pod en estado *Stopped* con *Pod Volume Disk* (cobra `$0,20/GB/mes`); guardar todo en Network Volume `/workspace` y hacer **Terminate** inmediato al acabar.
- **Nota Spot:** RunPod **no ofrece Spot** en `B200`/`H200`/`H100` (facturación On-Demand por segundo).
- **Coste de ablaciones rápidas (`P-100k` / 25% Minigolfo):** **`~$2,85`** en `1× H200 SXM` (`~32 min`) o **`~$3,15`** en `1× B200` (`~21 min`).

---

## 3. Tres Niveles de Presupuesto Recomendados (USD Totales, incl. ~15% Margen Operativo)

| Nivel | Objetivo | Desglose Principal | **Presupuesto Total** |
|---|---|---|---:|
| **Nivel A — Asalto Minigolfo SOTA** | Pulverizar `0,9393` (meta `~0,79–0,83` BPB) con verificación oficial 3 semillas | Fase 0 local (`$0`) + Network Volume `50 GB` (`$4,50`) + `4–5` ablaciones 25% en H200 (`$12–$14`) + `2–3` runs completos `3e17` (`$23–$34`) + buffer (`$6`) | **`$42 – $59 USD`** |
| **Nivel B — Campeonato Minigolfo + Golfo `< 0,75` BPB** *(Recomendado)* | `#1` Minigolfo 3-seed + **1 run completo Golfo `1,2e18` rompiendo `< 0,75` BPB** | Network Volume `120 GB` (`$10,80`) + `6–10` ablaciones H200 (`$17–$29`) + `3–4` runs Minigolfo H200 (`$34–$45`) + micro-check 5% Golfo (`$4,50`) + **1× Golfo completo en B200 (`$41,35`)** + evals/buffer (`$18–$25`) | **`$125 – $161 USD`** |
| **Nivel C — Dominio Total 3-Seed Minigolfo + Golfo** | 3 semillas verificadas en ambos tracks + ramas WSD-S Cooldown | Todo Nivel B + `3` ablaciones Golfo B200 (`$27`) + `3×` Golfo completo B200 (`$124`) + `3` ramas WSD-S (`$20`) + Volume `250 GB` + buffer | **`$280 – $322 USD`** |

---

## 4. Estado Actual de tus Accesos y Qué Hacer Exactamente

### 4.1 RunPod (API Key YA EXISTE; Falta Registrar el MCP en Antigravity)
- **Estado verificado hoy (sin exponer secretos):**
  - Tu clave **`RUNPOD_API_KEY`** ya está en **`C:\Users\Álvaro Schwiedop\.runpod\config.toml`** y en los `.env` de `KriptaStudios\investigacion-encoder-jepa-pusht\.env` y `melee-world-model-research\.env`.
  - El **MCP de RunPod está configurado en `~/.codex/config.toml`**, pero **`C:\Users\Álvaro Schwiedop\.gemini\antigravity\mcp_config.json` está vacío**, por eso este agente aún no ve herramientas MCP de RunPod.
- **Cómo darme acceso (2 opciones — puedes usar la Opción B desde ya y añadir la Opción A cuando quieras):**
  - **Opción A (Activar RunPod MCP en Antigravity):** Añade este bloque a `C:\Users\Álvaro Schwiedop\.gemini\antigravity\mcp_config.json` poniendo tu clave (de `~/.runpod/config.toml`) y recarga los servidores MCP en Antigravity:
    ```json
    {
      "mcpServers": {
        "runpod": {
          "command": "cmd",
          "args": ["/c", "npx", "-y", "@runpod/mcp-server@latest"],
          "env": {
            "RUNPOD_API_KEY": "<TU_CLAVE_DE_~/.runpod/config.toml>"
          }
        }
      }
    }
    ```
  - **Opción B (Inmediata, sin reiniciar Antigravity):** Como `~/.runpod/config.toml` ya existe en este PC, nuestros scripts locales (`uv run --with runpod python ...`) pueden consultar saldo, listar datacenters con stock de `H200`/`B200`, crear el Network Volume y lanzar/terminar pods directamente por la API oficial de RunPod en cuanto me des luz verde.

### 4.2 Hugging Face (YA LOGUEADO en Windows; 2 Pasos Recomendados Antes de RunPod)
- **Estado verificado hoy:** `hf auth whoami` → **`AlvaroSchwiedop`** (OAuth activo hasta `2027-01-30`, `orgs: []`). El dataset `rubenfb23/parametro-golfo-train` (`3,44 GB`) es público y descarga en `< 15 s`.
- **Acciones recomendadas antes del primer pod en RunPod:**
  1. **Decidir namespace de pesos:** Subir checkpoints bajo `AlvaroSchwiedop/quijote-x-*` (listo hoy) **o** crear la org gratuita `Kripta-Studios` en `https://huggingface.co/organizations/new` para coherencia con GitHub.
  2. **Crear un Fine-Grained Write Token para RunPod:** Nunca copiar tu sesión OAuth personal a un pod alquilado; crea un token *Fine-Grained* limitado solo a escritura sobre tus repos de checkpoints y guárdalo como `HF_TOKEN` en un `.env` local (ignorado por Git) o como Secret en RunPod.
  3. *(Opcional si usamos WSL2 `Ubuntu-24.04`)*: Instalar `hf` dentro de WSL2 con `uv tool install huggingface_hub && hf auth login` y añadir `memory=22GB` en `%USERPROFILE%\.wslconfig`.

### 4.3 Guardrails Obligatorios Anti-Quemado de Saldo en RunPod
1. **Crear Network Volume en un datacenter con stock High de `H200 SXM` Y `B200`** (permite alternar entre H200 para Minigolfo y B200 para Golfo compartiendo `/workspace/data`, `/workspace/hf_cache`, `/workspace/uv_cache` y `/workspace/checkpoints`).
2. **Desactivar auto-recarga** en RunPod y cargar solo el presupuesto del nivel elegido (ej. `$60` para Nivel A).
3. **Auto-terminación garantizada en cada script de lanzamiento:**
   ```bash
   trap 'python infra/upload_ckpts_hf.py; sleep 60; runpodctl remove pod "$RUNPOD_POD_ID"' EXIT
   timeout 3h uv run python train/train_quijote.py ...   # 3h Minigolfo | 6h Golfo
   ```
   Así, aunque el entrenamiento termine de madrugada o falle, el pod sube checkpoints/logs y **se autodestruye automáticamente**.
