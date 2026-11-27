# Blind Discovery of Open Transmission Eigenchannels Through Lossy, Partial-Aperture Opaque Media

**Author:** Jonas Höppner (Independent Researcher, ORCID [`0009-0004-4311-7708`](https://orcid.org/0009-0004-4311-7708), `contact@jonashoeppner.com`)  
**Version:** `v1.1.0` (`2026-11-27`) · **Zenodo DOI:** [`10.5281/zenodo.24573669`](https://doi.org/10.5281/zenodo.24573669) · **Offline Interactive Companion Site:** [`site/index.html`](site/index.html)  
**Code License:** `AGPL-3.0-or-later` ([`LICENSE`](LICENSE)) · **Defensive Prior-Art Disclosure & Documentation:** `CC0-1.0 / CC-BY-4.0` ([`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md), [`DEFENSIVE_DISCLOSURE.pdf`](DEFENSIVE_DISCLOSURE.pdf))

---

## Overview

In lossless, full-aperture wave scattering, flux conservation $R^\dagger R + T^\dagger T = I$ implies that minimizing front-side reflection $\min_{\|u\|=1} \|R u\|_2^2$ directly discovers maximally transmitting **open eigenchannels**. In realistic opaque media—human cranial bone, coarse-grained austenitic steel welds, composite structures, turbid biological tissue, or reinforced walls—two physical traps break this equivalence:

1. **Trap A — Coherent Perfect Absorption ("Black Hole") Traps:** Localized dissipative pockets or critical resonances satisfy $R u \approx 0$ while absorbing $>95\%$ of incident energy inside the barrier ($\tau \approx 0.04$).
2. **Trap B — Partial-Aperture Side Leakage:** When an array controls only a finite aperture $V_A$ ($N_A < N_{\text{prop}}$), naive reflection minimization launches grazing waves that leak laterally off-aperture ($L_{\text{side}} + L_{\text{front}} > 63\%$) rather than crossing the barrier.

This repository proves **when** front-side-only multi-frequency reflection matrices $R_A(\omega)$ mathematically suffice to separate true open eigenchannels from both traps—and **when they provably cannot**—providing a unified suite of analytic multi-frequency operators and port-dimension-agnostic, unitary-equivariant neural operators validated across:

- **Exact 2D DtN Helmholtz Anti-Inverse-Crime & Zero-Shot OOD Fortress** (`16/14 ppw` shifted grids, 25/20/18 dB SNR, 15%/6% bandwidth, ±5%/4° calibration jitter, 30/30 Phase-Shuffled Null & Control C gates).
- **2D Coupled Anisotropic Elastodynamic (P + S Shear Waves) Benchmarks** using published skull constants (ITRUSST + White et al. 2006) and four calibrated real-world material cards (Orthotropic Oak Wood, Z-layer PLA-FDM, real `D=90 mm, t=4.0 mm` Stoneware Coffee Mug with a hidden Stainless-304 spoon, and Voronoi polycrystalline Stainless-304 Steel Weld with Zener anisotropy $A = 3.761$).
- **Realistic 3D Variable-Density + Causal SLS/Zener Multi-Physics (792 walls)** with full hardware *Störfaktoren* (`-25..-35 dB` crosstalk, resonant piezo bandpass, near-field blanking, 12-bit ADC, dead transducers) and **zero-shot $4\times 4 \to 8\times 8$ (64-port) array scaling**.
- **Strict Zero-Shot Real Human Skull CT Validation** directly on official open-access `ITRUSST BM8/BM9` human skull masks (`10.5281/zenodo.6020543`), with zero retraining.

---

## Key Verified Results

### 1. Formal Theory (Machine-Verified to $\sim 10^{-15}$)
- **Theorem 1 (Sub-Unitary Conservation & Exact Oracle Identity):** $R_A^H R_A + T_A^H T_A + L_{\text{dark}} = I_{N_A}$ with $L_{\text{dark}} = A_{\text{slab}} + L_{\text{side}} + L_{\text{front}} \succeq 0$; exact conservation error $7.09 \times 10^{-15}$, oracle eigenvector residual $2.22 \times 10^{-16}$.
- **Theorem 2 (Impossibility & Multi-Port Observability):** Proves exact 1-port $(\gamma_2, \gamma_a)$ non-identifiability across $\mathbb{C}$ ($\max|r_{\text{open}} - r_{\text{CPA}}| = 0$) and matched-absorber Fisher information $= 0$ (Control C), contrasted with multi-port ($N_A > 1$) Causal Block-Hankel ($2.95 \times 10^{12}$ corridor/pocket ratio), Mayo–Antoulas Loewner direct-feedthrough invariance ($3.17 \times 10^{-16}$), and virtual-gain CPA separation ($247.74\times$).
- **Theorem 3 (BCH Lie–Trotter De-Hybridization):** Proves that the symmetric Kraus channel $T_{\text{LT}} = e^{-\hat{L}/2} e^{-\alpha H_{\text{sd}}} e^{-\hat{L}/2}$ suppresses non-commuting pocket hybridization exponentially as $O(e^{-\ell_p})$ versus polynomial $O(\ell_p^{-2})$ for additive penalties (**199.2× tighter** at $\ell_p = 10$; 3rd-order BCH verified to $8.76 \times 10^{-10}$).

### 2. Multi-Physics Benchmark Summary (% of Hidden Oracle Transmission $\tau / \tau_{\text{oracle}}$)

| Benchmark Domain & Physics | Ports | Random Haar | Naive Min-$R$ | Best Analytic Blind | Neural Equivariant Blind | Behind-Barrier M4 Target Echo Gain |
|---|---:|---:|---:|---:|---:|---|
| **2D Helmholtz Locked Held-Out** (`301–304`, 25 dB / 15% BW) | 12–16 | 31.8% | 38.3% *(worst 16.2%)* | **`WM-29`: 63.5%** *(worst 52.6%)* | **`NE-11`: 63.3%** *(20 dB: 64.2%, 6% BW: 64.5%)* | `HY-11`: **5.54× Rand / 15.8× Min-$R$** (SCR 20.8×) |
| **2D Helmholtz Zero-Shot OOD** (`601–603`: Curved Skull, Maze, 3-Pocket Desk) | 12–16 | 26.4% | 25.2% *(worst 1.4%)* | **`WM-29`: 59.5%** *(worst 43.6%)* | **`NE-11`: 58.3%** *(Skull **82.7%**, Harsh **60.8%**)* | — |
| **2D Coupled Elastic (P+S) Skull Waveguide** (`54.5%` pure S-wave, zero-shot) | 12 | 28.3% | 25.0% *(FAIL null)* | **`WM-29`: 53.7%** *(2.15× Min-$R$)* | **`NE-11`: 74.0%** *(2.96× Min-$R$, 20 dB: 76.9%)* | — |
| **3D Variable-Density + Causal SLS Held-Out** (64 walls, full electronics) | 16 (4×4) | 14.3% | 6.7% | `WM24-FA`: 63.9% | **`RawR-v2 FA`: 78.4%** *(worst 70.4%; Dead-2: 78.7%)* | — |
| **3D Anatomical Curved Skull OOD** (32 BM4 skulls, full electronics) | 16 (4×4) | 10.0% | 2.6% | `WM24-FA`: 40.5% | **`RawR-v2 FA`: 71.6%** *(Harsh 18 dB/6% BW: **78.4%**)* | **`RawR-v2 FA`: 38.9× Rand / 2,567× Min-$R$** |
| **Real Human Skull CT (`ITRUSST BM8/BM9`) — Conformal 4×4** (zero-shot) | 16 (4×4) | 10.1% | 0.5% | **`WM24-FA`: 74.3%** | **`RawR-v2 CW/FA`: 66.9% / 64.2%** *(Dead-2: -0.8 pts)* | **`RawR-v2 FA`: 10.97× Rand / 369.2× Min-$R$** |
| **Real Human Skull CT (`ITRUSST BM8/BM9`) — Zero-Shot 8×8 (64-Port)** | **64 (8×8)** | 9.2% | 0.5% | **`WM24-FA`: 85.0%** *(peak **96.0%**)* | **`RawR-v2 FA`: 73.0%** *(zero retraining!)* | — |
| **Calibrated Anisotropic Elastic Materials** (Oak, PLA-FDM, Coffee Mug, SS 304 Weld) | 12 | 39.1% | 28.8% *(0/4 null)* | **`WM-29`: 67.6%** *(4/4 null; SS304 **91.1%**)* | **`NE-11`: 69.5%** *(PLA **66.8%**, Mug **83.5%**)* | Mug hidden spoon: **`NE-11` 7.33× Rand / 25.1× Min-$R$** |

---

## `v1.1.0` Computational & Real-Lab Validation Update

`v1.1.0` closes the gap from fluid-acoustic simulations to **true 3D coupled anisotropic elastodynamics (P+S)** and **unmodified real physical laboratory ultrasonic/optical hardware**—using the exact same frozen `v1.0.0` operators and neural weights (`weights/ne11_2d.npz`, `weights/rawr_v2_3d.pt`) with **zero retraining and zero retuning**:

### 1. True 3D Coupled Anisotropic Elastodynamics (P+S, NVIDIA L4 — [`paper/data/colab_3d_elastic_v11_results.json`](paper/data/colab_3d_elastic_v11_results.json))
- **3D Coupled Elastic Real Human Skull CT (`ITRUSST BM8/BM9` at native `0.25 mm`, `500 kHz`, `82.1%–86.0%` pure 3D S-wave energy, reciprocity $3.68 \times 10^{-7}$):** Adding 3D shear waves shifts the front reflection matrix by **`98.1%`** relative to fluid-acoustic simulation—an honest physical discovery that induces severe specular sign-inversion breaking both `Naive Min-R` (`0.28%–1.06%`) and fixed-threshold analytics (`SP-14`/`WM-29`/`WM24-FA`: `2.11%–6.07%`). By contrast, **frozen scale-invariant `RawR-v2` (never trained on elastic waves!) survives zero-shot on 4/4 real 3D elastic CT windows**: **`70.3%–81.9%` CW** and **`98.2%–109.2%` FA** of $f_0$ Oracle on conformal BM9 M1 windows (`56.0%–65.0%` CW / `60.5%–66.3%` FA on flat BM9 & occipital BM8), delivering **`357.9×` Min-$R$ (`12.7×` Random) for `RawR-v2 CW`** and **`326.9×` Min-$R$ (`11.6×` Random) for `RawR-v2 FA`** behind-skull M4 intracranial target echo!
- **3D Voronoi Stainless-304 Steel Weld (`120` 3D $SO(3)$-rotated grains, Zener $A = 3.761$, `2.2 MHz`) + Live Growing 3D Subsurface Crack:** Intact transmission hits **`94.7%` Oracle** (`RawR-v2 CW`, `WM-29 94.5%`, `WM24-FA 94.6%`, `SP-14 94.3%` vs. `Min-R 0.12%`). For a hidden 30% subsurface crack, **`WM-29` amplifies the M4 differential echo by `1,779.5×` Min-$R$ (`14.1×` Random)**; for a hidden 60% deep subsurface crack with zero front-face breach, **`RawR-v2 FA` hits `2,118.9×` Min-$R$ (`24.5×` Random)**!
- **3D Oak Wood 8-Piezo Plate Digital Twin (`148×148×4 mm`, `10–16 kHz`, Blu-Tack Trap-A):** Establishes the exact low-cost (~€20) physical desk-rig recipe (`14 mm` center-to-center pitch $\approx 0.47\,\lambda_{A0,R}$): predicted **`WM-29 63.8%`** (`WM24-FA 63.8%`, `RawR-CW 60.3%` vs. `Min-R 38.5%`, remaining **`66.0%`** even under `15 dB` USB audio noise).

### 2. Zero-Shot Real Physical Lab Ultrasonic Phased-Array & Optical Hardware ([`paper/data/real_lab_hardware_results.json`](paper/data/real_lab_hardware_results.json))
- **100% Unmodified Real Ultrasonic Phased-Array FMC (`ndtatbristol/arim`, University of Bristol NDT Lab, Imasonic `64×64` Al + NLOS SDH, real `7.4%–7.7%` reciprocity error, `18.2–18.4 dB` SNR):** `Naive Min-R` collapses to **`4.3%`** (`16-el`) / **`0.57%`** (`32-el`), while frozen **`NE-11` (178p, trained strictly on synthetic 2D Helmholtz!) hits `92.7%`** (`16-el`), **`SP-14` hits `89.7%` (`16-el`) / `94.9%` (`32-el`, `166×` Min-$R$)**, and **`WM-29` hits `88.4%` (`16-el`) / `91.7%` (`32-el`)** — all passing the `100×` Phase-Shuffled Null.
- **Strict Causal Time Split on Real Water-Immersion Aluminum + Back-Wall Notch (`4.75 MHz`):** Using strictly the front water–Al interface echo (`11.5–20.5 µs`) to predict the held-out transmitted back-wall+notch echo (`23.5–32.0 µs`), **`WM-29` achieves `33.7%`** and **`SP-14` achieves `30.8%`** (both PASS Phase-Shuffled Null `19.9%–20.5%`), vs. `Naive Min-R 13.7%` (FAIL Null `17.1%`).
- **Real-Hardware Trap-A Viscoelastic Pad Rejection (4/4 real arrays, including `5 MHz` 18-el Steel `5850 m/s` FMC):** `Naive Min-R` dumps **`93.4%–98.6%`** of energy into the absorber pad; frozen **`WM-29` avoids `98.1%–99.9%` of the pad** (`0.11%–1.88%` trap energy).
- **Multi-Domain Experimental Audits:** On real optical multimode fiber transmission matrices (`Popoff PRX 2021`, `110×110`, `1.55 µm`), the open eigenchannel retains **`93.8%` Oracle** even after mechanical bending decorrelates the matrix to `0.444`; on real microwave waveguide measurements (`Horodynski/Rotter`, `10.5281/zenodo.10207638`, `20×20`), exact reciprocity holds to `2.91 × 10⁻¹⁵`.
- **Honest Real-Hardware Boundary:** On a homogeneous non-scattering contact aluminum mirror block (`contact_notch_aluminium.mat`, `eff_rank = 3.63/16`), reflection-minimization steering fails (`WM-29 2.0%`), confirming a scattering/impedance barrier is physically required—while Trap-A pad rejection still succeeds (`1.88%` vs. `Min-R 93.4%`).

### 3. Offline Layman-Friendly Interactive Companion Website ([`site/index.html`](site/index.html))
Open [`site/index.html`](site/index.html) directly in any browser (see [`site/README.md`](site/README.md)) for an accessible, 100% offline visual tour of Trap A/B, the blind discovery pipeline, all verified 2D/3D/elastic/real-lab benchmarks, and an interactive wave-channel demonstrator—zero external CDNs, trackers, or network calls.

---

## Honest Limitations & Verified Falsification Boundaries

Scientific rigor requires explicitly reporting every regime where blind front-side discovery fails or degrades:

1. **Theorem 2a/2b Hard Limits:** Single-port ($N_A = 1$) resonant cavities and impedance-matched reflectionless absorbers ($R_A(\omega) \equiv 0$, Control C) are provably unidentifiable from front-side reflection; all operators enforce an explicit observability gate.
2. **Regime E1 — Smooth Convex Mirror Specular Sign Inversion:** When a flat array probes a smooth, thick, high-contrast convex shell (`ITRUSST BM4` / smooth curved bone), specular rays from the central normal crown reflect straight back into the array while oblique rays deflect off-aperture, causing $r_{\text{oracle}} > \bar{r}$ (specular sign inversion). Conformal array geometry, frequency-agile Fabry–Pérot selection (`WM24-FA`), or unitary-equivariant learned operators (`RawR-v2`) recover high transmission, whereas pure CW min-$R$ heuristics invert.
3. **Off-Resonance Lamb-Wave Trapping (Ceramic Coffee Mug):** Probing the `4.0 mm` stoneware wall ($Z_P = 11.57\text{ MRayl}$) far below its half-wave thickness resonance ($f_{\text{FP}} = c_P / 2t \approx 651\text{ kHz}$), e.g., at `250 kHz`, traps `93.4%` of energy in circumferential shell Lamb waves; matching the `650 kHz` Fabry–Pérot window restores `83.5%` Oracle penetration and `25.1×` hidden-spoon echo gain.
4. **Airborne vs. Coupled Impedance Wall:** Acoustic impedance mismatch reflects `99.86%–99.996%` of airborne sound off solid oak, PLA, stoneware, and stainless steel; practical acoustic deployment requires water/gel coupling or matched NDT wedges (consistent with clinical ultrasound and industrial PAUT/FMC).
5. **Domain-Shift Edge Case (`NE-11` on Orthotropic Oak):** Frozen `NE-11` (trained strictly on isotropic 2D Helmholtz) tied the phase-shuffled null on orthotropic Oak Wood (`42.9%` vs. `42.9%`), whereas physics-based `WM-29` (`68.0%`), `WM-16` (`51.5%`), and `SP-14` (`47.1%`) all passed cleanly.
6. **Simulation & Hardware Scope:** While `v1.1.0` adds full 3D coupled anisotropic elastodynamic (P+S) verification on real `ITRUSST BM8/BM9` human skull CTs (`0.25 mm`) and zero-shot real physical laboratory ultrasonic phased-array FMC benchmarks, continuous Hounsfield-unit CT elastodynamics and live closed-loop physical 8-piezo oak-plate desk-rig experiments (`10–16 kHz`) remain the immediate next validation milestone.

---

## Quick Start

```bash
# 1. Create a Python 3.10+ environment with scientific dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install numpy scipy matplotlib
# Optional (for 3D RawRUnitaryEquivariantNetV2 verification):
pip install torch

# 2. Run the automated physics, equivariance, anti-leak & reproducibility suite
python tests/verify_all.py

# 3. Rebuild the offline Defensive Disclosure PDF (pure stdlib, zero network)
python scripts/build_disclosure_pdf.py

# 4. Dry-run the clean public release stager & anti-leak auditor
python scripts/stage_v1_release.py --self-test --strict-placeholders
```

---

## Repository Structure

```text
.
├── paper/
│   ├── manuscript.tex            # Publication-grade LaTeX manuscript (Sec. 1–9, 27 pp.)
│   ├── manuscript.pdf            # Compiled zero-overflow PDF (27 pp., 80/80 citations)
│   ├── references.bib            # 80 verified peer-reviewed DOIs / arXiv entries
│   ├── figures/                  # High-DPI deterministic benchmark & wavefield figures
│   └── data/                     # Frozen JSON benchmark logs & physics gate audits
├── src/blind_eigenchannels/      # Solvers (2D Helmholtz, 2D Voigt Elastic P+S) & blind operators
├── benchmarks/                   # 2D Fortress, Alchemist Material Bridge, 3D & ITRUSST CT notebooks
├── weights/                      # Frozen zero-shot weights (ne11_2d.npz, rawr_v2_3d.pt)
├── tests/                        # Automated verification suite (verify_all.py)
├── site/                         # 100% offline layman-friendly companion site (index.html)
├── scripts/                      # Offline PDF builder & anti-leak release stager
├── DEFENSIVE_DISCLOSURE.md       # Worldwide enabling defensive prior-art publication (CC0 / CC-BY)
├── DEFENSIVE_DISCLOSURE.pdf      # Offline compiled prior-art PDF
├── CITATION.cff                  # Standard citation metadata
├── LICENSE                       # AGPL-3.0-or-later (software & weights)
├── LICENSE-COMMERCIAL.md         # Dual-licensing terms & CC0-1.0 / CC-BY-4.0 disclosure carve-out
└── THIRD_PARTY_LICENSES.md       # Dependency & ITRUSST CT data provenance audit
```

---

## Citation & Defensive Prior Art

If you build upon the theory, benchmarks, or operators in this repository, please cite [`CITATION.cff`](CITATION.cff) or the manuscript in `paper/manuscript.tex`. All algorithms, mathematical formulations, and cross-domain embodiments (medical transcranial ultrasound, industrial NDT, biophotonics, RF/mmWave/RIS, seismic, and sonar) are dedicated to the public domain as enabling defensive prior art in [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md) and [`DEFENSIVE_DISCLOSURE.pdf`](DEFENSIVE_DISCLOSURE.pdf).
