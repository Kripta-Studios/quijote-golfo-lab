# Quijote-X — Research & Causal Adaptation Lab for `parametro-golfo`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![NOTICE Required](https://img.shields.io/badge/Attribution-NOTICE_Required-important)](NOTICE)

Laboratorio público de **Kripta Studios** para el reto abierto [`cervanteslabs/parametro-golfo`](https://github.com/cervanteslabs/parametro-golfo) (Minigolfo `3 × 10¹⁷` FLOPs y Golfo `1,2 × 10¹⁸` FLOPs en Castellano, Catalán, Gallego y Euskera).

- **Fork oficial para PRs y envíos al leaderboard:** [`Kripta-Studios/parametro-golfo`](https://github.com/Kripta-Studios/parametro-golfo)
- **Objetivo técnico:**
  - **Fase 0 (`0%` FLOPs de entrenamiento):** Product DFA exacto (`BPE-Merge + Pre-Tokenizer + RFC 3629 UTF-8`), FM-Index Wavelet-Matrix multi-vista (`Raw + Canonical`) + `MorphSuffixTrie` (12B euskera/ibérico), GPU `L(t,i)` HPY-PPM-C DAWG, Continuous Neural Cache blanqueado, Chunked Dual-Primal RLS+Titans (0 autograd) y meta-mezclador `Soft-Bayes + Fixed-Share + Newton-1D Temp`, 100% conforme con `PR #149` y `verificar.py`.
  - **Arquitectura `Quijote-X` (`Minigolfo 3e17` y `Golfo 1,2e18`):** `UpLoop` progresivo (`12L→20L` / `16L→24L`), Bloque Unificado Tri-Sparse en espacio latente (`Reverse-Tapered LatentMoE + MoE++ + UltraMemV2`), `Clean-CLB S=2`, `Chorus-FactorEngram + PPMI-SVD + Bilinear Engram-to-Logits`, `HTSS-MTP (K=512) + Soft-MTP`, `CPL-InfoNCE + Weak-SIGReg`, optimizador híbrido (`SOAP-2D + PolarExpress C-Muon 3D + Safe AdEMAMix + Row-Adam INT8`) y alineamiento de distribución train-only Wiki/Boletines.

## Documentación Técnica Completa (`docs/`)

| Documento | Descripción |
|---|---|
| [`docs/00_COUNCIL_DECISION_AND_MASTER_ROADMAP.md`](docs/00_COUNCIL_DECISION_AND_MASTER_ROADMAP.md) | Consenso del Consejo de 6 especialistas, 8 resoluciones clave, cascada de BPB y hoja de ruta. |
| [`docs/01_PHASE0_CAUSAL_ADAPTATION_AND_EXACT_MEMORY.md`](docs/01_PHASE0_CAUSAL_ADAPTATION_AND_EXACT_MEMORY.md) | Especificación exacta de Fase 0 (Product DFA sobre `tokenizer.json`, FM-Index, MorphTrie, DAWG, Cache, RLS/Titans, Soft-Bayes). |
| [`docs/02_QUIJOTE_X_ARCHITECTURE_AND_FLOPS.md`](docs/02_QUIJOTE_X_ARCHITECTURE_AND_FLOPS.md) | Arquitectura `Quijote-X-Mini` (`1,78B / 48,9M`) y `Quijote-X-Golfo` (`6,33B / 78,4M`), VRAM y auditoría dual FLOPs. |
| [`docs/03_TRAINING_OPTIMIZATION_AND_DISTRIBUTION_ALIGNMENT.md`](docs/03_TRAINING_OPTIMIZATION_AND_DISTRIBUTION_ALIGNMENT.md) | Pérdidas auxiliares sin conflicto, optimizadores híbridos, CBS warmup, WSD-S Soup y alineamiento Wiki/Boletín + `Jha-2026`. |
| [`docs/04_RULES_COMPLIANCE_ABLATIONS_AND_VERIFICATION.md`](docs/04_RULES_COMPLIANCE_ABLATIONS_AND_VERIFICATION.md) | Auditoría adversarial (`comun.py`, `verificar.py`, `PR #149`), escalera de ablaciones, telemetría y 10 fallbacks. |
| [`docs/05_HARDWARE_RUNPOD_BUDGET_AND_ACCESS_SETUP.md`](docs/05_HARDWARE_RUNPOD_BUDGET_AND_ACCESS_SETUP.md) | Factibilidad hardware local, tarifas RunPod, presupuestos y guía de accesos RunPod/HF. |

## Estructura del Repositorio

```text
quijote-golfo-lab/
├── LICENSE          # Apache License 2.0
├── NOTICE           # Aviso obligatorio de atribución (Apache-2.0 §4(d))
├── docs/            # Planos de ingeniería completos (00..05)
├── phase0/          # Product DFA, FM-Index, MorphTrie, adaptación causal online y suite PR #149
├── quijote_x/       # Arquitectura Tri-Sparse, UpLoop, UltraMemV2, Chorus-FactorEngram y auditoría FLOPs
├── train/           # Optimizadores híbridos, alineamiento train-only, pérdidas auxiliares y trainer
├── infra/           # Scripts de lanzamiento RunPod con auto-terminación y evaluación oficial
└── tests/           # Tests unitarios y de causalidad/determinismo
```

## Licencia y Atribución Obligatoria

Este proyecto se publica bajo la licencia **[Apache-2.0](LICENSE)** junto con el archivo **[NOTICE](NOTICE)** obligatorio conforme a la Sección 4(d) de Apache-2.0. Cualquier copia, modificación o trabajo derivado debe conservar los avisos de copyright y el archivo `NOTICE` de **Kripta Studios**.
