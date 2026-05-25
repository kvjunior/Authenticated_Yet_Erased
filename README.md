<!-- ============================================================
     README.md  –  Authenticated, Yet Erased
     Byzantine-Resilient Cooperative Perception for VRU Safety
     under Cryptographically Valid V2X
     IEEE Transactions on Intelligent Transportation Systems
     ============================================================ -->

<div align="center">

# Authenticated, Yet Erased

### Byzantine-Resilient Cooperative Perception for VRU Safety under Cryptographically Valid V2X

**IEEE Transactions on Intelligent Transportation Systems (T-ITS)**  
Regular Paper · Double-column IEEEtran · Seed `0xA1EE7A5ED`

[![License: MIT](https://img.shields.io/badge/License-MIT-1B3D6F.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3D8FC0.svg)](https://www.python.org/)
[![SUMO 1.18+](https://img.shields.io/badge/SUMO-1.18%2B-1F6B3E.svg)](https://sumo.dlr.de/)
[![OpenCDA](https://img.shields.io/badge/OpenCDA-0.1.2-5A3A0A.svg)](https://opencda-simulation.readthedocs.io/)
[![Reproducible](https://img.shields.io/badge/Reproducible-deterministic%20seeds-981C1C.svg)](#reproducibility)

</div>

---

## Abstract

Cooperative Perception Messages (CPMs) under ETSI TS 103 324 are the sole
information source about nearby pedestrians, cyclists, and wheelchair users
for autonomous vehicles; those road users carry no V2X transmitter and have
no cryptographic recourse of their own. Every CPM is authenticated under
IEEE 1609.2—recipients verify message origin and integrity. This guarantee
does not extend to content truth. A vehicle with compromised software
retains valid credentials, constructs any standards-compliant CPM, and
broadcasts a perfectly verifying message that silently erases, displaces,
or fabricates vulnerable road user (VRU) detections.

We formalise this threat as the **Byzantine-but-Cryptographically-Valid
(B-CV) adversary**, characterised by the capability tuple ⟨Σ, K, O, T⟩,
and implement three realisations: VRU erasure, displacement, and
fabrication. At a 30 % B-CV attacker fraction, the trust-after-authentication
baseline reaches **188.1 NM/h** and **3.21 C/h** in the school-zone
scenario. **Cross-Validated Fusion (CVF)** closes this content-validation
gap: **0.943 TPR**, **0.974 AUROC**, a structural fabrication-rejection
guarantee when k > g (Proposition 1), and **0.81 ms** end-to-end
latency leaving 98.8 % of the ETSI T_GenCpm budget intact. Child
pedestrians: 94.7 → 17.3 NM/h (−81.7 %). Gini: 0.232 → 0.119.

---

## Table of Contents

- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Reproducibility](#reproducibility)
- [Experimental Setup](#experimental-setup)
- [The B-CV Adversary](#the-b-cv-adversary)
- [Cross-Validated Fusion (CVF)](#cross-validated-fusion-cvf)
- [Figure Gallery](#figure-gallery)
- [License](#license)

---

## Key Results

All results are at α = 0.30 (30 % attacker fraction), pooled across
4 ETSI-compliant scenarios, n = 20 runs per condition, B = 10 000
bootstrap replications, 95 % CI.

| Metric | TAA baseline | CVF (this work) | Δ |
|---|---|---|---|
| Near-misses / h (pooled) | 132.7 | 54.9 | −58.7 % |
| Collisions / h (school zone) | 3.21 | 0.47 | −85.4 % |
| Fabrication AUROC | — | 0.978 | Prop. 1 ✓ |
| Displacement AUROC | — | 0.961 | hardest class |
| Macro-average AUROC | — | 0.974 | α = 0.20 |
| Child-pedestrian NM/h | 94.7 | 17.3 | **−81.7 %** |
| Gini coefficient | 0.232 | 0.119 | −48.7 % |
| End-to-end latency (median) | — | 0.81 ms | 98.8 % budget left |
| End-to-end latency (p95) | — | 1.21 ms | |
| Displacement success rate | 27.1 % | 2.5 % | |
| Stealth score (all attacks) | ≥ 0.992 | — | channel-indistinguishable |

**Statistical tests:** CVF vs. TAA — t = −24.31, Cohen's d = −2.43
(very large effect), p < 10⁻⁶ (Holm–Bonferroni corrected).

---

## Repository Structure

```
authenticated-yet-erased/
│
├── paper/
│   └── authenticated_yet_erased.tex   # Full IEEE T-ITS LaTeX source
│
├── figures/                           # Camera-ready figure outputs (PDF + PNG)
│   ├── fig1_system_overview.pdf
│   ├── fig4_roc.pdf
│   ├── fig5_equity.pdf
│   └── fig6_ablation_latency.pdf
│
├── scripts/                           # Figure generation (600 DPI, Times New Roman)
│   ├── fig1_system_overview.py
│   ├── fig4_roc.py
│   ├── fig5_equity.py
│   └── fig6_ablation_latency.py
│
├── benchmark/
│   ├── scenarios/                     # SUMO scenario configs (4 scenarios)
│   │   ├── urban_signalized/
│   │   ├── school_zone/
│   │   ├── suburban_arterial/
│   │   └── unsignalized_crosswalk/
│   │
│   ├── attacks/                       # B-CV attack implementations
│   │   ├── erasure.py
│   │   ├── displacement.py
│   │   └── fabrication.py            # ZhangFabricationAttacker variant included
│   │
│   ├── baselines/                     # Comparison methods
│   │   ├── trust_after_auth.py       # TAA (ETSI §5.2 normative default)
│   │   ├── cad.py                    # Zhang et al. 2024
│   │   └── robosac.py                # Li et al. 2023 — primary baseline
│   │
│   ├── cvf/                           # Cross-Validated Fusion
│   │   ├── layer1_kinematic.py       # s_k: kinematic plausibility score
│   │   ├── layer2_corroboration.py   # s_c: k-of-n corroboration score
│   │   ├── layer3_reputation.py      # s_r: Bayesian pseudonym reputation
│   │   ├── fusion.py                 # Geometric-mean fusion + decision rule
│   │   └── proposition1.py           # Fabrication bound verification
│   │
│   ├── metrics/
│   │   ├── safety.py                 # NM/h (TTC < 1.5 s), C/h (TTC < 0.5 s)
│   │   ├── detection.py              # TPR, FPR, AUROC (bootstrap CI)
│   │   ├── equity.py                 # Gini coefficient, per-VRU NM/h
│   │   └── stealth.py                # ΔAP non-target stealth metric
│   │
│   └── run_experiment.py             # Main entry point (see Quick Start)
│
├── configs/
│   └── hyperparams.yaml              # All CVF hyperparameters (Table II)
│
├── environment.yml                    # Conda environment
├── requirements.txt                   # pip requirements
└── README.md
```

---

## Quick Start

### Prerequisites

| Dependency | Version | Notes |
|---|---|---|
| Python | ≥ 3.10 | |
| SUMO | ≥ 1.18 | with `SUMO_HOME` set |
| OpenCDA | 0.1.2 | cooperative driving simulator |
| CUDA | ≥ 11.8 | optional; falls back to CPU |
| cuDNN | deterministic | set via `CUBLAS_WORKSPACE_CONFIG=:4096:8` |

### Installation

```bash
git clone https://github.com/your-org/authenticated-yet-erased.git
cd authenticated-yet-erased

# Conda (recommended)
conda env create -f environment.yml
conda activate bcv-cvf

# Or pip
pip install -r requirements.txt
```

### Run a single experiment (CVF, urban_signalized, α = 0.20)

```bash
python benchmark/run_experiment.py \
    --scenario urban_signalized \
    --alpha 0.20 \
    --method cvf \
    --seed 0xA1EE7A5ED \
    --n-runs 20
```

### Run the full benchmark (all scenarios × α × methods)

```bash
python benchmark/run_experiment.py \
    --all \
    --parallelism 32 \
    --output results/
# Expected runtime: 18–22 min on 4× RTX 3090 / Xeon Silver 4314
```

### Regenerate all figures

```bash
cd scripts
for fig in fig1_system_overview fig4_roc fig5_equity fig6_ablation_latency; do
    python ${fig}.py
done
# Outputs written to ../figures/ as PDF and PNG at 600 DPI
```

---

## Reproducibility

Every quantitative claim in the paper can be independently verified.

**Seed derivation.** The master seed `0xA1EE7A5ED` is expanded via
SHA-256 to per-run seeds passed to NumPy, Python `random`, SUMO traffic
demand generation, and PyTorch (deterministic mode). Each run writes a
JSON manifest containing its exact seed, software versions, and hardware
fingerprint.

**Determinism settings.**

```python
# From benchmark/run_experiment.py
import os, torch, numpy as np, random

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
np.random.seed(derived_seed)
random.seed(derived_seed)
```

**Hardware reference.** Results in the paper were produced on:
4× RTX 3090 · Xeon Silver 4314 (64 cores) · 384 GB DDR4 ·
CentOS 7.9 · cuDNN deterministic mode.

---

## Experimental Setup

### Simulation parameters

| Parameter | Value |
|---|---|
| Simulator | SUMO 1.18 + OpenCDA 0.1.2 |
| Vehicles per scenario | 30 |
| VRUs per scenario | 25 |
| Run duration | 600 s |
| Timestep | 50 ms |
| Warm-up | 32 steps |
| T_GenCpm lower bound | 100 ms |
| Runs per condition | 20 |
| Bootstrap replications | B = 10 000 |

### Scenarios

| ID | Road type | Speed limit | Baseline NM/h (α = 0) |
|---|---|---|---|
| urban_signalized | Urban intersection | 50 km/h | 41.8 ± 3.7 |
| school_zone | School zone | 30 km/h | 72.4 ± 5.8 |
| suburban_arterial | Suburban road | 70 km/h | 19.6 ± 2.4 |
| unsignalized_crosswalk | Unsignalized crossing | 50 km/h | 58.7 ± 5.0 |

### Baselines

| Method | Description | Reference |
|---|---|---|
| **TAA** | Trust-after-authentication (ETSI §5.2 normative default) | ETSI TS 103 324 |
| **CAD** | Cooperative anomaly detection | Zhang et al., 2024 |
| **ROBOSAC** | Randomized consensus | Li et al., 2023 |
| **CVF** | Cross-Validated Fusion (this work) | — |

---

## The B-CV Adversary

A **Byzantine-but-Cryptographically-Valid** adversary is an ETSI-registered
on-board unit that constructs any standards-compliant CPM, signs it under a
valid rotating pseudonym, and transmits a message that verifies at every
recipient—while the payload need not reflect the physical world.

### Capability tuple ⟨Σ, K, O, T⟩

| Component | Meaning | Default |
|---|---|---|
| Σ | Attack surface (erasure / displacement / fabrication) | Σ₁ (single attack type) |
| K | Knowledge level (white-box / grey-box / black-box) | K_wb (white-box sensor access) |
| O | Coordination (solo / coordinated) | O_bc (solo, black-channel coord.) |
| T | Compute budget | τ = 100 ms (fail-open) |

### Attack realisations

| Attack | Description | Stealth score | Success rate (TAA) |
|---|---|---|---|
| **Erasure** | Remove VRU from CPM payload | 0.997 | — |
| **Displacement** | Shift VRU position by δ ∈ P(r, k) | 0.992 | 27.1 % → 2.5 % (CVF) |
| **Fabrication** | Inject non-existent VRU | 0.998 | Rejected w.p. 1 when k > g |

All three attacks maintain kinematic plausibility by construction
(predicates verified before transmission) and are channel-indistinguishable
from honest CPMs (stealth score ≥ 0.992).

---

## Cross-Validated Fusion (CVF)

CVF composes three independent content-validation layers. A
**geometric-mean fusion** rule ensures a single layer failure
collapses the composite score to zero.

### Layer 1 — Kinematic plausibility (s_k)

```
s_k = min_j  clip( (b̃_j − f_j) / b̃_j ,  0, 1 )
```

Compares reported kinematics against per-VRU-class envelopes.
O(1) per record. An optional focal-loss learned head adds +0.03 AUROC.

### Layer 2 — k-of-n corroboration (s_c)

```
s_c = min(1,  max(0,  (c − k + 1) / (n − k + 1)) )
```

Requires c ≥ k independent corroborating reports. When c < k,
s_c = 0 → composite S = 0 → **reject**.

> **Proposition 1.** When k > g, any fabricated VRU detection is
> rejected with probability 1. Proof: a coordinated group of g
> attackers can contribute at most g corroborating reports;
> c ≤ g < k forces s_c = 0.
>
> *Empirical gap:* AUROC exceeds the analytical lower bound by
> 0.053–0.411 across α ∈ {0.00, 0.05, 0.10, 0.20, 0.30}.

### Layer 3 — Bayesian pseudonym reputation (s_r)

```
s_r = α_ps / (α_ps + β_ps)       Beta(1, 1) prior
```

Exponential decay λ = ln 2 / τ_rep prevents stale reputation
from penalising legitimate pseudonym rotation.

### Fusion and decision rule

```
S = s_k^{w_k} · s_c^{w_c} · s_r^{w_r}

Accept   if  S ≥ θ_accept  (= 0.72)
Reject   if  S ≤ θ_reject  (= 0.38)
Pending  otherwise
```

### Hyperparameters (Table II in paper)

| Parameter | Value | Sensitivity |
|---|---|---|
| k (corroboration threshold) | 2 | AUROC variation ≤ 0.018 |
| n (pool size) | 5 | |
| g_max (max attacker group) | 1 | |
| w_k | 0.50 | |
| w_c | 0.35 | |
| w_r | 0.15 | |
| θ_accept | 0.72 | |
| θ_reject | 0.38 | |
| τ_rep (reputation decay) | 300 s | |
| δ_min (dead-band) | 0.05 | |

---

## Figure Gallery

All figures are generated at 600 DPI in IEEE T-ITS double-column
format (7.16 × variable inches) using Times New Roman / Liberation
Serif at 7 pt base.

| Figure | Caption summary | Script |
|---|---|---|
| **Fig. 1** — System overview | Five-layer V2X topology · B-CV attack sequence · Standards guarantee table | `scripts/fig1_system_overview.py` |
| **Fig. 4** — ROC curves | Per-attack-class ROC at α = 0.20 · Proposition 1 empirical validation | `scripts/fig4_roc.py` |
| **Fig. 5** — Equity | Per-VRU-kind NM/h · Lorenz curves (Gini 0.232 → 0.119) | `scripts/fig5_equity.py` |
| **Fig. 6** — Ablation & latency | Layer ablation (AUROC, NM/h) · Per-stage latency waterfall | `scripts/fig6_ablation_latency.py` |

---

## Related Work

| Work | Attack target | Method | CVF gap |
|---|---|---|---|
| Tu et al. 2021 | 3D object detection | adversarial LiDAR | no CPM model |
| Zhang et al. 2024 | CPM fabrication | CAD (TPR 14.3 %) | 64.9 pp TPR gap |
| Li et al. 2023 (ROBOSAC) | cooperative perception | randomized consensus | no content validation |
| Zhao et al. 2024 (MADE) | model deviation | anomaly detection | no VRU focus |
| Wang et al. 2026 (CP-FREEZER) | CPM replay | cryptographic binding | no displacement/erasure |

CVF addresses all four open gaps simultaneously: CPM-level content
validation, cryptographically valid adversary model, VRU-specific equity
analysis, and a formal guarantee (Proposition 1).

---

## License

This repository is released under the [MIT License](LICENSE).
The SUMO simulation scenarios incorporate assets from the Eclipse SUMO
project (EPL-2.0); see `benchmark/scenarios/LICENSE-SUMO`.

---

<div align="center">

Authentication certifies the sender. Content validation certifies the payload.
**This paper closes the gap between them.**

</div>
