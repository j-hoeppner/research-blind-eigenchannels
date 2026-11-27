# Formal Defensive Publication & Enabling Technical Prior-Art Disclosure

## Document Metadata (TDCommons / Patent-Examiner Front Matter)

| Field | Value |
|---|---|
| **Document Title** | *Blind Discovery of Open Transmission Eigenchannels through Lossy, Partial-Aperture Opaque Media via Multi-Frequency Reflection Operators, Causal Block-Hankel & Loewner Gramians, Lie–Trotter Kraus Channels, Frequency-Agile Selection, and Unitary-Equivariant Neural Reflection Operators* |
| **Disclosure Type** | Public Defensive Publication / Enabling Non-Patent Literature (NPL) Prior Art (35 U.S.C. §§ 102, 103, 112(a); EPC Arts. 54, 56, 83; PCT Rule 33) |
| **Disclosure Date** | `2026-11-27` |
| **Version / Archive Reference** | `v1.1.0` (superseding `v1.0.0` Zenodo DOI `10.5281/zenodo.24573669`; GitHub Release, Technical Disclosure Commons, Software Heritage SWHID, arXiv preprint) |
| **Author / Disclosing Party** | Jonas Höppner (Independent Researcher, `contact@jonashoeppner.com`, ORCID: `0009-0004-4311-7708`) |
| **Associated Manuscript** | *Blind Discovery of Open Transmission Eigenchannels through Lossy, Partial-Aperture Opaque Media* (`paper/manuscript.tex`) |
| **Document License** | **`CC0 1.0 Universal` (Public Domain Dedication) / `CC-BY-4.0` (Creative Commons Attribution 4.0 International)** — explicitly carved out from the `AGPL-3.0-or-later` license on reference repository source code so Google Patents, Technical Disclosure Commons (TDCommons), USPTO, EPO, WIPO, JPO, CNIPA, and third parties may mirror, index, archive, and quote this disclosure verbatim |
| **IPC / CPC Classification Codes** | **Medical Ultrasound & HIFU:** `A61B 8/00` · `A61B 8/08` · `A61N 7/00` · `A61N 7/02` \| **Industrial NDT:** `G01N 29/04` · `G01N 29/26` · `G01N 29/44` \| **Optics & Biophotonics:** `G01N 21/47` · `G02B 27/00` · `G02B 27/48` \| **RF/mmWave/THz MIMO & RIS:** `H04B 7/04` · `H04B 7/06` · `G01S 13/89` \| **Seismic/Geophysics:** `G01V 1/28` · `G01V 1/30` \| **Sonar/Acoustics:** `G01S 15/89` · `G10K 11/34` \| **Physics-Equivariant Neural Operators:** `G06N 3/04` · `G06N 3/08` |
| **Keywords** | open transmission eigenchannels, single-sided reflection matrix, blind wavefront shaping, coherent perfect absorption (CPA), partial aperture leakage, dark-loss operator, dual-gated off-frequency backscatter, causal Block-Hankel Gramian, Mayo–Antoulas Loewner matrix, virtual gain, Baker–Campbell–Hausdorff (BCH), Lie–Trotter Kraus channel, confocal shadow imaging, unitary-equivariant neural operator, Daleckii–Krein differentiable eigh, frequency-agile Fabry–Pérot window, transcranial ultrasound, ITRUSST skull CT, ultrasonic NDT, austenitic weld, elastodynamic P+S waves, behind-barrier target echo, SLM biophotonics, through-wall MIMO, RIS, seismic, sonar |

---

## Table of Contents

1. [Legal Purpose, License Carve-Out & Scope of Disclosure](#legal-purpose-license-carve-out--scope-of-disclosure)
2. [Abstract of Disclosed System](#abstract-of-disclosed-system)
3. [Mechanism 1: Blind Reflection-Only Multi-Frequency Scattering Formulation & Trap Separation Theory](#mechanism-1-blind-reflection-only-multi-frequency-scattering-formulation--trap-separation-theory)
4. [Mechanism 2: Diffraction-Invariant Off-Frequency Incoherent Backscatter (`H_off`) & Dual-Gated Spectral Operators (`SP-14`)](#mechanism-2-diffraction-invariant-off-frequency-incoherent-backscatter-h_off--dual-gated-spectral-operators-sp-14)
5. [Mechanism 3: Causal Multi-Frequency Block-Hankel Gramians, Loewner Matrices & Zero-Grid Eigenchannel Selectors (`WM-16`)](#mechanism-3-causal-multi-frequency-block-hankel-gramians-loewner-matrices--zero-grid-eigenchannel-selectors-wm-16)
6. [Mechanism 4: BCH Lie–Trotter Kraus Channel Operator (`WM-29`) & Fused Two-Pass Confocal-Shadow Hybrid (`HY-11`)](#mechanism-4-bch-lietrotter-kraus-channel-operator-wm-29--fused-two-pass-confocal-shadow-hybrid-hy-11)
7. [Mechanism 5: Exact Unitary-Equivariant Neural Reflection Operators (`NE-11` & `RawRUnitaryEquivariantNetV2`)](#mechanism-5-exact-unitary-equivariant-neural-reflection-operators-ne-11--rawrunitaryequivariantnetv2)
8. [Mechanism 6: Frequency-Agile Fabry–Pérot / Resonant-Window Selection (`WM-24-FA`), Conformal Array Geometry & Regime E1 Sign-Inversion Mitigation](#mechanism-6-frequency-agile-fabryprot--resonant-window-selection-wm-24-fa-conformal-array-geometry--regime-e1-sign-inversion-mitigation)
9. [Mechanism 7: Front-Side Behind-Barrier Target Echo Amplification (M4) & Calibrated Anisotropic Elastic (P+S) Material-Card Integration](#mechanism-7-front-side-behind-barrier-target-echo-amplification-m4--calibrated-anisotropic-elastic-ps-material-card-integration)
10. [Mechanism 8: Comprehensive Cross-Domain Enabling Generalizations & Structural Equivalents](#mechanism-8-comprehensive-cross-domain-enabling-generalizations--structural-equivalents)
11. [Section 9: Representative Claim-Style Defensive Clauses (Clauses 1–20)](#section-9-representative-claim-style-defensive-clauses-clauses-120)
12. [Enabling Verification & Reproducibility Record](#enabling-verification--reproducibility-record)

---

## Legal Purpose, License Carve-Out & Scope of Disclosure

This document is intentionally published without restriction on technical disclosure so that every mathematical theorem, blind single-sided reflection operator, matrix construction, regularization threshold, neural architecture, differentiable eigendecomposition training objective, frequency-agile selection law, behind-barrier echo amplification protocol, hardware acquisition workflow, and cross-domain physical embodiment described herein constitutes **publicly accessible, fully enabling prior art** as of `2026-11-27` under **35 U.S.C. §§ 102, 103, 112(a)**, **EPC Arts. 54, 56, 83**, and **PCT Rule 33**. Its explicit purpose is to prevent third-party patenting of these methods, operators, neural architectures, and cross-domain wave-physics system combinations while preserving global freedom to operate for researchers, clinicians, NDT engineers, open-source developers, and industry practitioners.

> **Explicit Document License & Clean-Room Carve-Out:** The text, equations, tables, algorithms, and technical disclosures in `DEFENSIVE_DISCLOSURE.md` and its compiled companion `DEFENSIVE_DISCLOSURE.pdf` are **dedicated as public enabling prior art and waived under `CC0 1.0 Universal` and alternatively licensed under `CC-BY-4.0` to the fullest extent permitted by applicable law** (including under EU and German statutory copyright frameworks). Independent **clean-room reimplementations** of the mathematical operators, neural architectures, and wave-control methods disclosed herein are free of patent claims and `AGPL-3.0-or-later` copyleft obligations. Copyright in the repository's reference Python/PyTorch source code (`src/`, `benchmarks/`, `hardware/`, `tests/`, `scripts/`), pretrained weight binaries (`weights/`), and verification suites remains governed by [`LICENSE`](LICENSE) (`AGPL-3.0-or-later`) or a separate written commercial license per [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md).
>
> **Severability & Good-Faith Prior-Art Notice:** The author has made a good-faith effort to review and cite related academic and patent literature (77 verified DOIs/arXiv IDs archived in `paper/references.bib`, spanning DMPK open channels, Coherent Perfect Absorption, Wigner–Smith / complex reflection time delays, Ultrasound Matrix Imaging / Distortion Matrix / CLASS, data-driven Hankel/Loewner ROMs, Riemannian SPD geometry, and differentiable `eigh`); each mechanism, equation, operator, neural layer, and cross-domain combination disclosed herein stands independently as enabling prior art. If any individual sub-element is already known in existing prior art or subject to third-party rights, all remaining disclosures and novel combinations remain wholly unaffected. This disclosure makes no claim of patent exclusivity and no warranty of freedom to operate.

---

## Abstract of Disclosed System

We disclose a complete mathematical, algorithmic, neural, and hardware framework for **blind single-sided discovery of high-transmission open eigenchannels through lossy, heterogeneous, dispersive, anisotropic, and partial-aperture opaque barriers** using **strictly front-side multi-frequency complex reflection matrices `R_A(ω_k) ∈ C^{N_A × N_A}`** and known front-transducer geometry, with **zero far-side sensors, zero guidestars, zero medium priors, and zero regime flags**.

In lossless closed waveguides, energy conservation `Rᴴ R + Tᴴ T = I` equates minimizing reflected power `‖R u‖²` with maximizing transmission `‖T u‖²`. In realistic lossy, open, partial-aperture media, two fundamental physical traps catastrophically break naive reflection minimization: **(Trap A)** localized broadband absorber pockets and critical-coupled Coherent Perfect Absorption (CPA) cavities where `R_A u ≈ 0` yields ~100% internal absorption (`τ ≈ 0`), and **(Trap B)** partial-aperture lateral/angular leakage where energy misses the finite front array (`R_A u ≈ 0`, `l_leak → 1`, `τ ≈ 0`). **Mechanism 1** establishes the exact Sub-Unitary Conservation Law (`R_Aᴴ R_A + T_Aᴴ T_A + L_dark = I`), the exact Oracle Identity (`u_oracle = argmin uᴴ (H_0 + L_dark) u`), two sharp impossibility theorems (1-port CMT isomorphism and matched-absorber zero Fisher information requiring an explicit observability gate), and multi-port (`N_A > 1`) Causal Block-Hankel / Mayo–Antoulas Loewner identifiability. **Mechanisms 2–7** disclose self-contained, zero-regime-flag operators—**Dual-Gated Off-Frequency Spectral Black-Hole (`SP-14`)**, **Zero-Grid Causal Block-Hankel / Loewner Beer–Lambert Pencil (`WM-16`)**, **BCH Lie–Trotter Kraus Channel (`WM-29`, achieving `O(e^{−ℓ_p})` exponential de-hybridization, `199.2×` tighter than linear penalties)**, **Two-Pass Confocal-Shadow Hybrid (`HY-11`)**, **Exact Unitary-Equivariant Neural Reflection Operators (`NE-11`, 178 params, `0.00e+00` equivariance; `RawRUnitaryEquivariantNetV2`, 3,921 params, `1.06e-6` equivariance, arbitrary `N × N` zero-shot scaling)**, **Frequency-Agile Fabry–Pérot Window Selection (`WM-24-FA`)**, **Conformal Array Sign-Inversion Mitigation**, and **Behind-Barrier Target Echo Amplification (M4)**—verified across 2D Helmholtz, 2D Voigt anisotropic coupled P+S elastodynamics (4 real calibrated materials + cortical/trabecular bone), 3D variable-density SLS FDTD, and real human skull CT volumes (`ITRUSST BM8/BM9`, `10.5281/zenodo.6020543`). **Mechanism 8** provides concrete cross-domain enabling embodiments across medical ultrasound/HIFU, industrial NDT, biophotonics/SLMs, RF/mmWave/THz MIMO & RIS, seismic, sonar, real-time FPGA/ASIC sweep hardware, and closed-loop digital twins. **Section 9** enumerates **20 numbered claim-style defensive clauses** for direct examiner citation.

---

## Mechanism 1: Blind Reflection-Only Multi-Frequency Scattering Formulation & Trap Separation Theory

Consider any linear reciprocal (or generalized adjoint-pair) wave propagation medium (acoustic, elastodynamic P+S, optical/electromagnetic, RF/microwave, or seismic) probed from a single front side `A` by an `N_A`-port transducer/antenna/SLM array across `K ≥ 3` discrete frequencies `{f_1, …, f_K}` spanning fractional bandwidth `BW = (f_K − f_1) / f_0` around target frequency `f_0` (verified down to `BW = 6%`, matching resonant 40 kHz piezo capsules, and `18–25 dB` measurement SNR with `±5%` gain and `±4°` phase calibration jitter). Let `V_A ∈ C^{N_prop × N_A}` (`V_Aᴴ V_A = I_{N_A}`) be the orthonormal front-array port basis inside the `N_prop` propagating lead modes, `R_A(ω_k) = V_Aᴴ R(ω_k) V_A ∈ C^{N_A × N_A}` (`R_A = R_Aᵀ` by reciprocity) the observed front reflection matrix, and `T_A(ω_k) = T(ω_k) V_A` the hidden front-to-back transmission matrix.

### 1.1 Theorem 1 — Sub-Unitary Partial-Aperture Energy Conservation & Exact Oracle Identity

For every frequency `ω` and nonnegative material attenuation `Im(k²(r)) ≥ 0` inside the barrier `Ω_slab` and lateral open boundaries `Ω_side`, discrete Green's identity with exact Dirichlet-to-Neumann (DtN) leads yields:

```text
R_Aᴴ R_A  +  T_Aᴴ T_A  +  L_dark  =  I_{N_A},       (Exact Sub-Unitary Conservation)

L_dark  :=  A_slab  +  L_side  +  L_front  ⪰  0,
  where:  A_slab  = V_Aᴴ M_abs,slab V_A                         (internal barrier absorption)
          L_side  = V_Aᴴ M_abs,side V_A                         (lateral open-space leakage)
          L_front = V_Aᴴ Rᴴ (I_{N_prop} − V_A V_Aᴴ) R V_A      (uncollected front-plane scatter)
```

Defining the observable reflection Gramian `H_0 := R_A(ω_0)ᴴ R_A(ω_0)`, the hidden maximum-transmission open eigenchannel `u_oracle = argmax_{‖u‖=1} ‖T_A u‖²` satisfies the exact Hermitian eigenvalue identity:

```text
u_oracle  =  argmin_{‖u‖_2 = 1}  uᴴ ( H_0  +  L_dark ) u,       τ_oracle  =  1 − λ_min( H_0 + L_dark )
```

**Corollary 1.1 (Optimal Nonzero Reflection Trade-Off):** Whenever `[H_0, L_dark] ≠ 0` and the minimum eigenspace of `H_0` is not contained in `ker(L_dark)`, the optimal transmitting eigenchannel generically accepts **strictly nonzero observable reflection** `r_obs(u_oracle) > λ_min(H_0)` whenever the dark-loss reduction satisfies `ΔL_dark < −Δr_obs`. Machine-precision verification (`src/blind_eigenchannels/theory_verify.py`):

| Geometry | Full Cons. Err `‖·‖_2` | Partial-Ap Err `‖·‖_2` | Reciprocity Err | `1 − \|u_svdᴴ u_HL\|` | `\|τ_svd − (1−λ_min)\|` | `‖[H_0, L_dark]‖_F` | `r_oracle` vs `r_minR` | `τ_oracle` vs `τ_minR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Aperture (`N_A = 12`) | `7.13e-15` | `7.13e-15` | `1.25e-14` | `1.11e-15` | `4.44e-16` | `0.067` | `0.0481` vs `0.0048` | `0.352` vs `0.205` |
| 16-Elem Desk Rig (`N_A = 12`) | `8.12e-15` | `7.09e-15` | `1.06e-14` | `2.22e-16` | `1.22e-15` | `0.034` | `0.0310` vs `0.0001` | `0.345` vs `0.069` |

### 1.2 Theorem 2 — Sharp Impossibility Limits, Mandatory Observability Gate & Multi-Port Identifiability

1. **Theorem 2a (1-Port Single-Resonance `(γ_2, γ_a)` Non-Identifiability Isomorphism):** For a single-port resonant mode (`N_A = 1`) coupled to front port 1 (`γ_1 > 0`), back transmission port 2 (`γ_2 ≥ 0`), and internal loss (`γ_a ≥ 0`), temporal Coupled-Mode Theory gives `r(ω) = r_bg − 2γ_1 / [i(ω − ω_0) + γ_1 + γ_2 + γ_a]`. Because `r(ω)` depends on `(γ_2, γ_a)` solely through `γ_dark := γ_2 + γ_a`, a 100% transparent open channel (`γ_2 = γ_dark, γ_a = 0, τ(ω_0) = 1.000`) and a 100% opaque critical-coupled CPA trap (`γ_2 = 0, γ_a = γ_dark, τ(ω) ≡ 0.000`) satisfy `max_{ω ∈ C} |r_open(ω) − r_CPA(ω)| = 0.00e+00` across the **entire complex frequency plane** `ω ∈ C`. Blind single-sided discovery is therefore mathematically impossible for `N_A = 1` without prior absorption bounds.
2. **Theorem 2b (Matched Homogeneous Absorber / Control C Impossibility & Mandatory Observability Gate):** If `R_A(ω) ≡ 0` across the band (impedance-matched graded absorber), noisy measurement `R_meas(ω) = N(ω)` has Fisher Information `I(T_A | R_meas) ≡ 0`. Every blind operator therefore executes a mandatory front-side observability gate prior to wavefront emission:
   ```text
   P_refl   = (1 / (K · N_A)) · Σ_{k=1}^K ‖R_A(f_k)‖_F²
   V_speck  = (1 / (K · N_A)) · Σ_{k=1}^K ‖R_A(f_k) − R̄_A‖_F²,      R̄_A = (1/K) Σ_k R_A(f_k)
   OBSERVABLE  ⇔  (P_refl > τ_P)  ∧  (V_speck > τ_V),               (default: τ_P = 0.015, τ_V = 0.004)
   ```
   When `OBSERVABLE = False`, the controller flags low observability rather than emitting a spurious zero-reflection wavefront.
3. **Theorem 2c (Multi-Port `N_A > 1` Causal Block-Hankel & Mayo–Antoulas Loewner Identifiability):** For a multi-port (`N_A > 1`) reciprocal causal reflection matrix admitting state-space realization `R(z) = D + C (z I − A)⁻¹ B` (Markov parameters `R_k = C A^{k−1} B` for `k ≥ 1`, prompt specular direct-feedthrough `D = Dᵀ`), define the **Causal Block-Hankel Matrix** `H_{p,q} = R_{p+q+1} = C A^{p+q} B`, its controllability Gramian `W_H = Σ_{p,q} R_{p+q+1}ᴴ R_{p+q+1}`, and the **Mayo–Antoulas Frequency Loewner Matrix** `L_{ij} = [R(μ_i) − R(λ_j)] / (μ_i − λ_j)` over alternating frequency partitions `{μ_i}, {λ_j}`:
   - **Exact Direct-Feedthrough (`D`) Invariance:** `L_{ij} = −C (μ_i I − A)⁻¹ (λ_j I − A)⁻¹ B` and `W_H` are **identically invariant to prompt specular reflection `D`** (verified relative error **`3.17e-16`** under `‖D_pert‖_F ≈ 30`).
   - **Subspace Separation:** Broadband dark pockets and side-leakage modes (`‖C A^{k−1} B u‖ ≤ ε`) are separated from multiple-scattering open corridors by `W_H` (verified corridor/pocket ratio **`2.95e+12`**), while isolated high-Q CPA traps (pole `z_p = r_p e^{iω_0 Δt}`, `1 − r_p ≪ 1 − r_corr`) are separated from open corridors by virtual-gain complex-frequency continuation `z_vg = e^{−γ} e^{iω_0 Δt}` (verified CPA/corridor separation **`247.74×`** when both satisfy exact `R(1)u = 0`).
4. **Anti-Overfitting Verification & Null-Control Standard:** Every blind operator disclosed below is a **single frozen unified function with zero regime flags** audited by AST inspection (zero hidden field access), validated on locked anti-inverse-crime held-out grids (`16 ppw / 14 ppw` vs. `14 ppw / 12 ppw` dev, shifted depths, `25 dB` and `20 dB` SNR, `15%` and `6%` BW, `±5%` gain / `±4°` phase jitter) and **100× Amplitude-Preserving Phase-Shuffled Null Controls** (`u_shuf = |u| ⊙ exp(i φ_rand)`, `φ_rand ~ U[0, 2π)`) proving genuine coherent phase shaping rather than amplitude/aperture apodization.

---

## Mechanism 2: Diffraction-Invariant Off-Frequency Incoherent Backscatter (`H_off`) & Dual-Gated Spectral Operators (`SP-14`)

A naïve front-plane spatial dark-zone detector at `x = 0` fails whenever an absorber pocket lies several wavelengths deep (`2–6 λ`) or off-center because standoff diffraction smears the shadow at `x = 0`. Mechanism 2 eliminates standoff diffraction entirely in **pure matrix port space** with **zero spatial grid and zero backpropagation** (`5.8 ms/call`):

### 2.1 Front-Side Aperture Leakage Operator (`M_ap`)

Computed purely from known front transducer positions `y ∈ [y_min, y_max]` and background wavenumber `k_0 = 2π f_0 / c_0` (`M_ap ≡ 0` automatically when full aperture):

```text
s_norm(y)   = clamp((y − y_min) / (y_max − y_min), 0, 1)
w_edge(y)   = 1 − sin²(π · s_norm(y))  inside [y_min, y_max],   1.0 outside
w_ang(m)    = clamp((sin θ_m − sin θ_max) / (1 − sin θ_max), 0, 1)²,    sin θ_m = k_{y,m} / k_0,  θ_max = 32°
M_ap        = 0.5 · S_portᴴ diag(w_edge) S_port  +  1.5 · V_A0ᴴ diag(w_ang) V_A0
```

### 2.2 Off-Frequency Incoherent Backscatter (`H_off`) & Dual Relative × Absolute-Flux Gate (`M_bh`)

1. **Frequency-Excluded Backscatter Matrix (`H_off`):** Exclude target frequency `f_0` so a narrowband coherent open eigenchannel (which has `R(f_0) u ≈ 0` at `f_0` but reflects brightly off-resonance) is never artificially darkened—essential at `6%` narrowband BW:
   ```text
   H_off  =  (1 / |K_off|) · Σ_{k : f_k ≠ f_0} R_A(f_k)ᴴ R_A(f_k)   ⪰  0
   ```
2. **Aperture-Safe Interior Subspace Calibration (`U_int`):** For partial apertures, restrict calibration to non-leaking interior eigenmodes of `M_ap` (`λ_ap < 0.65`, minimum 5 modes) so edge-diffraction modes do not bias the bright-wall reference. Diagonalize `H_int = U_intᴴ H_off U_int = E_int diag(λ_1, …, λ_r) E_intᴴ`, lift `Q = U_int E_int`, and compute `λ_75 = percentile_75({λ_i})`.
3. **Dual Relative × Absolute-Flux Black-Hole Gate:** A localized broadband absorber pocket is **both** anomalously dimmer than the surrounding wall (`λ_i / λ_75 < τ_rel`) **and** genuinely dark in dimensionless flux-normalized power (`λ_i < τ_abs`):
   ```text
   d_rel,i  = clamp((τ_rel − λ_i / λ_75) / τ_rel, 0, 1),       τ_rel = 0.38   (protects uniformly lossy slabs S4/H4)
   d_abs,i  = clamp((τ_abs − λ_i)        / τ_abs, 0, 1),       τ_abs = 0.072  (protects bright-mirror CPA rod corridors S3/H3)
   d_i      = (d_rel,i · d_abs,i)^{1.25},                      md = max_i d_i
   M_bh     = Q diag(d_1, …, d_r) Qᴴ
   ```
   *Physical proof of dual-gate necessity:* On a high-Q CPA cavity backed by a bright front mirror (`H3`), the healthy transmitting rod corridor has `λ_i ≈ 0.13–0.21 > τ_abs = 0.072` (`d_abs,i = 0`), preventing a bright mirror from falsely masking the open rod corridor. On a uniform lossy wall (`H4`), `λ_i / λ_75` remains high (`d_rel,i ≈ 0`), preventing false positives.
4. **Self-Regulated Virtual-Gain Operator (`H_vg`):** Compute the causal baseband impulse response `R_env(t) = Σ_k w_k R_A(f_k) exp(−2πi(f_k − f_0)t)` on `t ∈ [0, t_max]` (`t_max = 0.55 / Δf`, Hamming/raised-cosine window keeping edges alive at 5-point `6%` BW), form Laplace-amplified virtual gain `R_vg = ∫_0^{t_max} exp(+γ_vg t) R_env(t) dt` (`γ_vg = 2.2 / t_max`), Frobenius-scale `H_vg = (‖R_0‖_F / ‖R_vg‖_F)² R_vgᴴ R_vg`, and smoothly attenuate virtual-gain weight with measured black-hole contrast `md` so `H_vg` destroys high-Q CPA traps (`md ≈ 0`) without pulling wavefronts back into silent broadband pockets (`md > 0.3`):
   ```text
   β_vg    = 0.42 / (1 + 3.0 · md)
   H_SP14  = (1 − β_vg) · H_0  +  β_vg · H_vg  +  0.35 · M_ap  +  0.90 · M_bh
   u_SP14  = argmin_{‖u‖=1}  uᴴ H_SP14 u
   ```

**Verified Locked Held-Out Performance (`SP-14`, seeds `301–304`, shifted 16/14 ppw grids, `5.8 ms/call`):** **`60.2%` mean / `43.1%` worst** (`+10.4 pts` mean and `+28.0 pts` worst over M3.5 `49.8% / 15.1%`; `H3 CPA = 92.8%`, `H4 Uniform = 72.8%`, `H5a = 57.6%`, `H5b = 46.1%`; `20 dB / 6% BW = 61.1% mean / 45.3% worst`; passes `6/6` Phase-Shuffled Null & Control C across all 4 noise/BW conditions).

---

## Mechanism 3: Causal Multi-Frequency Block-Hankel Gramians, Loewner Matrices & Zero-Grid Eigenchannel Selectors (`WM-16`)

To achieve even stronger dark-loss alignment without any spatial imaging grid (100% invariant to internal refraction, curved surfaces, and elastic mode conversion), Mechanism 3 unites control-theoretic causal Hankel/Loewner Gramians with Riemannian SPD geometry and a **Beer–Lambert Matrix-Exponential Generalized Eigenvalue Pencil** (`WM-16`, `12.6 ms/call`):

1. **Anti-Causal Noise-Floor Denoised Causal Block-Hankel Gramian (`W_H`):** From causal impulse response `R_env(t)` (`t ∈ [0, t_max]`, `t_max = min(0.48/Δf, 36/f_0)` cycle-normalized invariant to frequency spacing) and mirrored anti-causal noise floor `σ_n² = mean_{t < −0.2 t_max} |R_env(t)|²`, define SNR gate `g_SNR(t) = clamp((E(t) − 0.7 σ_n²) / (E(t) + 10⁻¹²), 0.15, 1.0)` and time-weighted causal Block-Hankel controllability Gramian:
   ```text
   W_H  =  ∫_0^{t_max} (t / t_max) · g_SNR(t) · R_env(t)ᴴ R_env(t) dt   ⪰  0
   ```
   (corresponding to the continuous limit of `Σ_{p,q} R_{p+q+1}ᴴ R_{p+q+1}` with exact rejection of `t = 0` prompt specular direct feedthrough `D`).
2. **Mayo–Antoulas Direct-Feedthrough-Cancelled Loewner Gramian (`W_L`):** Partition measured frequencies into alternating disjoint sets `M = {f_{2i}}` and `Λ = {f_{2j+1}}`, form divided-difference blocks `L_{ij} = (R_A(μ_i) − R_A(λ_j)) / ((μ_i − λ_j) / f_0)`, and sum the positive-semidefinite Loewner Gramian `W_L = Σ_{i,j} w_{ij} L_{ij}ᴴ L_{ij} ⪰ 0`.
3. **Riemannian Log-Euclidean Geometric Mean (`H_logE`):** On the Hermitian SPD cone (`ε = 2×10⁻³`), compute `H_logE = exp((1/|K_off|) Σ_{k ∈ K_off} log(R_kᴴ R_k + ε I)) − ε I`, which suppresses single-frequency specular outliers far more sharply than arithmetic averaging.
4. **Dual-Gated Modal Dark-Loss Optical Depth (`M_mod`):** Fuse normalized `(W_H, H_logE, W_L)` inside the aperture-safe interior subspace `U_int`, apply the dual relative × absolute-flux (`H_off < 0.095`) gate with `0.05` deadzone (preventing uniform-wall noise ripple), and assemble total zero-grid dark optical depth `L_dark = 4.2 · M_mod + 1.8 · M_ap`.
5. **Beer–Lambert Matrix-Exponential Generalized Pencil (`WM-16`):** Exponentiate `L_dark` onto the SPD survival cone `S_surv = exp(−L_dark)` (`S_surv^{1/2} = exp(−L_dark / 2)`), build clean-metric-calibrated virtual gain `H_vg` and short-dwell Gaussian-band `H_gauss` into `H_sd = (H_0 + c_vg H_vg + c_g H_gauss) / (1 + c_vg + c_g)` (`c_vg = 0.85 − 0.50 p_ev`, `c_g = 0.55 − 0.30 p_ev`), and solve the scale-invariant generalized eigenvalue problem with reflection floor `δ = 0.22 · max(P_refl, 0.10)`:
   ```text
   ( H_sd  +  δ · I ) u  =  μ · exp(−L_dark) u,       u_WM16 = eigenvector of smallest μ
   ```

**Verified Locked Held-Out Performance (`WM-16`, zero spatial grid):** **`62.2%` mean / `46.4%` worst** (`+12.4 pts` mean, `+31.3 pts` worst over M3.5; `H4 Uniform = 75.3%`, beating every linear baseline on uniform loss; `OOD Fortress = 47.7%`).

---

## Mechanism 4: BCH Lie–Trotter Kraus Channel Operator (`WM-29`) & Fused Two-Pass Confocal-Shadow Hybrid (`HY-11`)

### 4.1 Theorem 3 — Baker–Campbell–Hausdorff (BCH) De-Hybridization & Lie–Trotter Kraus Channel (`WM-29`)

In multi-pocket or partial-aperture barriers, the short-dwell reflection operator `H_sd ⪰ 0` and the estimated dark-loss optical depth `L̂_dark ⪰ 0` **do not commute** (`[H_sd, L̂_dark] ≠ 0`), causing additive linear penalties `α H_sd + L̂_dark` (and identically `exp(−(α H_sd + L̂_dark))`) to suffer slow **polynomial `O(ℓ_p⁻²)` energy leakage** into absorber pockets of optical depth `ℓ_p`. Mechanism 4 replaces linear penalties with the **symmetric Lie–Trotter Kraus Quantum-Channel Transmission Operator** on the Riemannian SPD cone:

```text
T_LT  :=  exp(−L̂_dark / 2) · exp(−α · H_sd) · exp(−L̂_dark / 2)   ≻  0,       u_WM29  =  argmax_{‖u‖=1} uᴴ T_LT u
```

- **Symmetric BCH Effective Hamiltonian:** Defining `H_eff := −log(T_LT)`, the exact symmetric BCH expansion yields:
  ```text
  H_eff  =  (α H_sd + L̂)  −  (1/24) [L̂, [L̂, α H_sd]]  +  (1/12) [α H_sd, [α H_sd, L̂]]  +  O(‖(α H_sd, L̂)‖⁵)
  ```
  Verified at `ε = 0.05`: 1st-order error `3.361e-6` drops to 3rd-order symmetric BCH error **`8.756e-10`** (**`3,838×`** tighter).
- **Exponential vs. Polynomial De-Hybridization Bound:** On the canonical non-commuting 2×2 pocket-corridor block `H = [[r_c, g], [g, 0]]`, `L = diag(0, ℓ_p)`, additive penalty leakage decays only as `η_dark^add = α² g² / (ℓ_p − α r_c)² = O(ℓ_p⁻²)`, whereas Lie–Trotter Kraus damping achieves **exponential de-hybridization** `η_dark^LT = (p_12 / p_11)² e^{−ℓ_p} = O(e^{−ℓ_p})` (**`10.4×`** at `ℓ_p = 6`, **`42.6×`** at `ℓ_p = 8`, **`199.2×`** suppression at `ℓ_p = 10`), while remaining `C^∞` smooth and reducing continuously to `exp(−α H_sd)` on uniform walls (`L̂ ≈ 0`).
- **Complete `WM-29` Operator Construction (`16.6 ms/call`):**
  1. **Reciprocal Double-Focused Confocal + Causal-Hankel 2D Shadow (`M_sh`):** On a coarse blind homogeneous-background focal grid (`9` depths `x ∈ [1.6, 5.8] λ_0`, `32` transverse points `y`), form exact Lorentz-reciprocal double-focused reflection matrices `R_foc(x, f_k) = U_k(x) R_A(f_k) U_k(x)ᵀ`, compute Gaussian-smoothed confocal intensity `I_s`, D-cancelled confocal speckle variance `V_s`, and focused Causal-Hankel + Coda survival `C_s`, fuse via geometric-mean coincidence `act = r_I^{0.35} r_V^{0.35} r_C^{0.30}` with per-depth 85th-percentile normalization and absolute high-flux mirror guard (`abs_flux_cap = 0.38`), and project shadow weights `W_shadow` back into port space `M_sh = (N_A / N_pix) U_0ᵀ diag(W_shadow) U_0*`.
  2. **Fused Dark Optical Depth & Kraus Factor:** `L̂_dark = 6.2 M_sh + 3.8 M_mod + 2.5 M_ap`, `K_surv = exp(−L̂_dark / 2)`.
  3. **Persistent Short-Dwell Bures/Gauss/BB Numerator:** Compute `pkt_ev = clip(max(max_sh/0.15, md/0.24), 0, 1)`, clean-metric-projected virtual gain `H_vg` (`γ_vg = 2.2 − 0.55 pkt_ev`), Riemannian Bures power-0.5 mean `H_bures = (Σ w_k H_k^{1/2})²`, `H_broad = 0.40 H_bb + 0.35 H_bures + 0.25 H_gauss`, `H_sd = (H_0 + c_vg H_vg + c_sd H_broad) / (1 + c_vg + c_sd)` (`c_vg = 0.95 − 0.72 pkt_ev`, `c_sd = 0.65 − 0.15 pkt_ev`), and `α = 2.4 / max(P_refl, 0.14)`.
  4. **Top Eigenvector of `T_LT = K_surv exp(−α H_sd) K_surv`:** Selects the maximum-survival open eigenchannel.

### 4.2 Fused Two-Pass Confocal-Shadow Hybrid (`HY-11`)

An alternative two-pass linear/subspace hybrid (`HY-11`, `24.9 ms/call`) executes Pass 1 using the coarse blind double-focused confocal + late-coda 2D shadow operator `M_shadow` coupled with shadow-regulated virtual gain (`w_vg` smoothly `0.45 → 0.10`, `γ_vg` `2.2 → 1.6`), identifies the clean-corridor subspace orthogonal to severe pocket modes, and executes Pass 2 inside the projected clean corridor to eliminate residual single-frequency `r = 0` pocket bias.

**Verified 2D Locked Held-Out (`301–304`) & Zero-Shot OOD Fortress (`601–603`: Curved Skull, Hard Rod Maze, Triple-Pocket 18 dB Desk Rig):**

| Operator | Grid? | Runtime | 2D Held-Out (25 dB/15%) | 2D Harsh (20 dB/6% BW) | Zero-Shot OOD Primary | Zero-Shot OOD Harsh | Phase-Shuf Null & Ctrl C |
|---|---|---:|---:|---:|---:|---:|---|
| `Random_Haar` | — | `0.0 ms` | `31.8%` (w `25.3%`) | `31.8%` (w `25.3%`) | `26.4%` (w `15.9%`) | `26.4%` | Baseline |
| `Naive_MinR` | None | `3.9 ms` | `38.3%` (w `16.2%`) | `40.1%` (w `14.7%`) | `25.2%` (w `1.4%`) | `26.0%` | FAIL (4/6 fail) |
| `M35_UNIFIED_BLIND` | x=0 | `6.9 ms` | `49.8%` (w `15.1%`) | `52.0%` (w `17.9%`) | `33.9%` (w `19.8%`) | `37.0%` | FAIL (3/6 fail) |
| **`SP-14` (`DualGatedBH`)** | **Zero-Grid** | **`5.8 ms`** | **`60.2%` (w `43.1%`)** | **`61.1%` (w `45.3%`)** | `44.4%` (w `23.6%`) | `37.6%` | **PASS (all)** |
| **`WM-16` (`ZeroGridBL`)** | **Zero-Grid** | **`12.6 ms`** | **`62.2%` (w `46.4%`)** | `58.9%` (w `39.7%`) | `47.7%` (w `24.7%`) | `44.6%` | **PASS (all)** |
| **`HY-11` (`FusedTwoPass`)** | Coarse 2D | `24.9 ms` | **`62.4%` (w `48.9%`)** | **`65.1%` (w `55.0%`)** | `55.9%` (w `34.0%`) | `53.0%` | **PASS (all)** |
| **`WM-29` (`LieTrotter`)** | Coarse 2D | `16.6 ms` | **`63.5%` (w `52.6%`)** | **`63.6%` (w `48.3%`)** | **`59.5%` (w `43.6%`)** | `54.4%` | **PASS (all)** |
| **`NE-11` (`178-p Neural`)** | Coarse 2D | `18.0 ms` | **`63.3%` (w `39.8%`)** | **`65.0%` (w `48.6%`)** | `58.3%` (w `38.6%`) | **`60.8%`** | **PASS (all)** |

---

## Mechanism 5: Exact Unitary-Equivariant Neural Reflection Operators (`NE-11` & `RawRUnitaryEquivariantNetV2`)

Standard spatial CNNs, FNOs, and fixed-dimension SPDNet `BiMap` layers fail across array sizes `N_A` and break port-basis unitary symmetry `R_A(ω) → U R_A(ω) Uᵀ` (`U ∈ U(N_A)`). Mechanism 5 discloses two **strictly unitary-equivariant, port-dimension-agnostic complex matrix neural operators** trained end-to-end through **gauge-safe Daleckii–Krein differentiable complex eigendecomposition** using **zero far-side data at inference**:

### 5.1 Gauge-Safe Daleckii–Krein Differentiable `eigh` & CVaR / Zero-False-Positive Objective

Given predicted Hermitian effective operator `H_eff(θ) = V diag(λ_1, …, λ_{N_A}) Vᴴ`, compute the temperature-annealed Gibbs density matrix `ρ_β = exp(−β H_eff) / Tr(exp(−β H_eff)) = V diag(p_1, …, p_{N_A}) Vᴴ` (`β` annealed `12 → 40 → 100`) and expected hidden transmission `τ_β = Tr(ρ_β T_Aᴴ T_A)`. Its exact gauge-invariant gradient with respect to `H_eff` avoids all degenerate-eigenvector `1/(λ_i − λ_j)` blow-ups via the Daleckii–Krein Fréchet derivative matrix `F_{ij}`:

```text
F_{ij}  =  (p_i − p_j) / (λ_i − λ_j)   if |λ_i − λ_j| > 10⁻⁸,    else  −β · p_i
∂τ_β / ∂H_eff  =  V · [ F ⊙ (Vᴴ (G_T − τ_β I) V) ] · Vᴴ,         G_T := T_Aᴴ T_A
```

The training objective maximizes a **convex combination of mean and worst-case softmin/CVaR fractional Oracle transmission** across multi-SNR (`18–25 dB`), multi-BW (`6%–15%`), calibration-jittered synthetic walls (`L_total = −[0.65 mean(τ_β/τ_orc) + 0.35 softmin(τ_β/τ_orc)] + λ_L2 ‖θ‖² + λ_ZFP L_ZFP`), where `L_ZFP` penalizes spurious dark-loss activation on uniform walls.

### 5.2 `NE-11`: 178-Parameter Pure Unitary-Equivariant Spectral+Confocal Neural Operator

- **Architecture (`178` frozen FP64 parameters, pure NumPy/SciPy inference `18.0 ms/call`):** Consumes strictly unitary- and `N_A`-invariant per-eigenmode features `Z_spec ∈ R^{r_int × 10}` of `H_off` (ratios to 75th/50th percentiles, log flux, speckle variance, coherent mean ratio, late coda, Block-Hankel dwell, Log-Euclidean mean, aperture weight) and per-pixel coarse confocal features `P_conf ∈ R^{N_pix × 6}` through two tiny shared 8-hidden-unit MLPs with **`ReLU²` deadzone non-negativity** (`φ(z) = max(0, z)²`, autonomously learning exact zero-false-positive deadzones on uniform walls without hand-crafted gates), paired with Thouless-band Gaussian-weighted `H_near` (`σ_f = 0.030 f_0`, invariant between `6%` and `15%` BW), `H_vg1/2`, and front aperture weights `(M_edge, M_ang30, M_ang44)`.
- **Exact Unitary Equivariance:** Verified error **`0.00e+00`** under random unitary basis rotations `U ∈ U(N_A)` (machine-exact because the spectral MLP acts strictly on invariant eigenvalues and reconstructs `Q diag(f_θ(Z_spec)) Qᴴ`).
- **Zero-Shot Cross-Physics Transfer:** Trained **strictly on 2D scalar Helmholtz** (`501–524`), transfers zero-shot to **2D coupled P+S elastic cortical/trabecular bone waveguides** (`74.0%` Oracle, `2.96×` Min-R, `20 dB = 76.9%`), **PLA-FDM** (`66.8%`), **Stoneware Coffee Mug** (`83.5%`), and **Stainless 304 Steel Weld** (`84.8%`).

### 5.3 `RawRUnitaryEquivariantNetV2`: 3,921-Parameter Port-Dimension-Agnostic Raw-`R(ω)` 3D Neural Operator

- **Architecture (`3,921` parameters, `weights/rawr_v2_3d.pt`):** Maps raw multi-frequency complex front reflection matrices `{R_A(f_k)}_{k=1}^K ∈ C^{N_A × N_A}` directly to Hermitian operators `H_eff(f_k)` and scalar frequency-agility scores `s(f_k)` for **arbitrary port count `N_A`** (`4×4 = 16`, `8×8 = 64`, or any `N × N` planar/conformal array!) using strictly equivariant matrix-polynomial, Gramian, spectral-filter, and trace-invariant message-passing blocks:
  ```text
  H_k = R_kᴴ R_k,   S_k = R_k R_kᴴ,   P_k = ψ_θ(eig(H_k))  (shared eigenvalue MLP),
  Z^{(ℓ+1)} = Σ_m α_{ℓ,m}(Tr invariants) · Φ_m(Z^{(ℓ)}, H_k, H_off, W_H, M_ap)
  ```
  guaranteeing `T(U R_A Uᵀ) = U* T(R_A) Uᵀ` across any `U ∈ U(N_A)` and invariant frequency-head scores `s(U R_A Uᵀ) = s(R_A)`.
- **Exact Symmetry & Real-Hardware Fault-Tolerance Verification (`paper/data/summary_all_benchmarks.json`, `paper/data/colab_real_skull_results.json`, NVIDIA L4, frozen weights trained strictly on 640 synthetic 3D variable-density SLS FDTD walls, zero retraining on real skulls):**
  - **Unitary Equivariance Error:** **`1.064e-06`** (FP32); **Frequency-Head Invariance Error:** **`4.098e-08`**.
  - **3D Held-Out Realistic Sim-to-Real (`4×4`, 25 dB + crosstalk + dead-time blanking + 12-bit ADC):** **`74.5%` CW / `78.4%` FA** (vs. `6.7%` Min-R, `14.3%` Random, `15.3%` Shuf); **3D OOD Anatomical Curved Skull (`4×4`, 32 skulls):** **`60.5%` CW / `71.6%` FA** (vs. `2.6%` Min-R, `10.0%` Random, `40.5%` `WM24-FA`).
  - **Dead Transducer Fault Tolerance (Zero Retraining):** `4×4` with **2 dead elements** (`12.5%` array failure): **`74.5%` CW / `78.7%` FA** (**zero drop!**); zero-shot `8×8` (64 ports) with **6 dead elements**: **`45.9%` CW / `55.4%` FA** (vs. `7.2%` Min-R).
  - **Harsh Field Stress (`18 dB SNR`, `6% BW`, `-25 dB` crosstalk):** 3D held-out **`74.0%` CW / `78.5%` FA**; 3D OOD anatomical skull **`65.4%` CW / `78.4%` FA** (vs. `3.9%` Min-R).
  - **Zero-Shot Real Human Skull CT (`ITRUSST BM8/BM9`, 6 clinical cranial windows: parietal M1, occipital V1, temporal squama, frontal superior, stratified diploë + sinus pockets):** Conformal `4×4` **`66.9%` CW / `64.2%` FA** (vs. **`0.49%` Min-R** — **`136×` gain!**); Conformal `4×4` with **2 dead elements + 6% BW**: **`65.7%` CW / `63.5%` FA**; **Zero-Shot `8×8` (64-port, 4× larger unseen array!)**: **`65.3%` CW / `73.0%` FA** (worst `57.3%`, vs. **`0.54%` Min-R** — **`135×` gain!**; `6/6` beat Phase-Shuffled Null).

---

## Mechanism 6: Frequency-Agile Fabry–Pérot / Resonant-Window Selection (`WM-24-FA`), Conformal Array Geometry & Regime E1 Sign-Inversion Mitigation

### 6.1 Discovery & Exact Physical Characterization of Regime E1 (Specular Sign-Inversion Boundary)

In thick, high-impedance, curved barriers with strong oblique P↔S shear mode conversion (exemplified by **ITRUSST BM4 7.0 mm convex parietal skull**, `R_curv = 56 mm`, `Z_cortical = 5.18 MRayl = 3.45× water`, critical P-wave angle `θ_{c,P} = arcsin(1500/2800) = 32.4°`, shear wave attenuation `α_S = 115–185 Np/m ≈ 2.5× α_P`, verified pure S-wave curl energy **`65.8%`**), flat arrays experience an **exact reflection–transmission sign inversion**:

```text
Regime E1 Condition:    r_obs(u_oracle)  >  mean_r  =  (1/N_A) Tr(H_0)
```

For ITRUSST BM4 convex skull (`seed 701`), `r_oracle = 0.387 ≫ mean_r = 0.170` (`H_0` eigenvalues ordered smallest-to-largest yield `%Oracle = [0.3%, 0.6%, 2.0%, …, 76.5%, 68.8%, 47.7%]`), because every low-reflection wavefront is either an oblique critical-angle shear-converted trap (`θ > 32.4°`) or a convex-deflected ray missing the flat array. Consequently, every fixed-frequency reflection-minimizing operator collapses (`Min-R 0.4%`, `WM-29 6.9%`, `SP-14 9.7%`).

### 6.2 Three Physically Grounded Mitigations Disclosed & Verified

1. **Frequency-Agile Joint `(f*, u*)` Fabry–Pérot Window Selection (`WM-24-FA`):** Rather than fixing a single operating frequency `f_0` where wall thickness `d` hits destructive anti-resonance, jointly select `(f_k*, u*)` across the measured frequency sweep `{f_1, …, f_K}` by evaluating the blind survival / short-dwell objective (or learned invariant frequency head `s_θ(f_k)` in `RawRUnitaryEquivariantNetV2`) at every candidate sub-band center `f_k` and locking onto the barrier's **constructive Fabry–Pérot half-wave transmission window** (`d ≈ n λ_bone / 2`, where specular reflection dips while coherent transmission peaks!).
   - *Verified on Real Human Skull CT (`ITRUSST BM8/BM9`, `paper/data/colab_real_skull_results.json`):* Even on a **flat `4×4` array** with 6/6 sign-inverted windows, `WM-24-FA` leaps from `12.1%` (CW `WM24_3DAp`) to **`69.6%` Oracle** (`120×` Min-R `0.58%`); on **conformal `4×4`** it hits **`74.3%`** (`152×` Min-R `0.49%`); and on **zero-shot `8×8` (64 ports)** it achieves **`85.0%` Oracle** (peaking at **`96.0%`** on temporal diploë window `W6`, `157×` Min-R `0.54%`)!
2. **Conformal Array Curvature Matching:** Conforming the phased-array surface to the local outer-table contour restores near-normal incidence (`θ < θ_{c,P}`), eliminating convex specular deflection out of the receive aperture. On real `ITRUSST BM8/BM9` skulls, switching from flat to conformal lifts fixed-frequency `WM24_3DAp` from **`12.1% → 51.7%`** (`4×4`) and **`14.8% → 84.9%`** (`8×8` parietal `W1`), and lifts `RawR-v2` CW from **`59.8% → 66.9%`**.
3. **Learned Sign-Inversion Resilience (`RawRUnitaryEquivariantNetV2`):** Because `RawRUnitaryEquivariantNetV2` learns non-monotonic eigenvalue weightings over `H_k = R_kᴴ R_k` (capable of penalizing both `r → 0` deflected/oblique-shear traps and `r → 1` mirrors while selecting the moderate-`r` normal-incidence transmitting core), it maintains **`59.8%` CW** even on flat `4×4` sign-inverted human skulls (`103×` Min-R `0.58%`) and **`66.9%` CW** on conformal `4×4` skulls (`136×` Min-R).

---

## Mechanism 7: Front-Side Behind-Barrier Target Echo Amplification (M4) & Calibrated Anisotropic Elastic (P+S) Material-Card Integration

### 7.1 Front-Side Behind-Barrier Target Echo Amplification (M4 Protocol)

Once a blind front-side operator selects open eigenchannel `(f*, u*)` (purely from barrier reflection `R_A(ω)`), transmitting `u*` and recording the late-gated differential front-side echo `ΔR_target(f*) = R_with_target(f*) − R_barrier_only(f*)` amplifies the round-trip target return power `E_echo = ‖ΔR_target(f*) u*‖²` quadratically with one-way transmission (`∝ τ²` by Lorentz reciprocity!):

| Behind-Barrier Target Scenario (M4) | Random Input | Naive Min-R | Best Blind Operator | Gain vs. Random | Gain vs. Naive Min-R |
|---|---:|---:|---|---:|---:|
| **3D Anatomical Skull + Intracranial Target** (`4×4`, `RawR-v2 FA`) | `5.09e-7` | `7.72e-9` | `RawR-v2 FA` (`1.98e-5`) | **`38.9×`** | **`2,567.3×`** |
| **Real Human Skull CT (`ITRUSST BM9`) Conformal `4×4` + Target** | `2.07e-7` | `6.16e-9` | `RawR-v2 FA` (`2.27e-6`) | **`11.0×`** | **`369.2×`** |
| **Real Human Skull CT (`ITRUSST BM9`) Flat `4×4` + Target** | `1.54e-7` | `1.53e-8` | `RawR-v2 FA` (`1.37e-6`) | **`8.9×`** | **`90.0×`** |
| **Stoneware Coffee Mug (`D=90 mm, t=4 mm`) + Hidden 3.2 mm Steel Spoon** | `1.89e-3` | `5.52e-4` | `NE-11` (`1.38e-2`) / `SP-14` (`1.31e-2`) | **`7.33×`** / `6.96×` | **`25.08×`** / `23.81×` |

*`v1.1.0` 3D Coupled Elastic (P+S) Extension:* The M4 protocol is additionally verified in full 9-component 3D coupled anisotropic elastodynamics (`paper/data/colab_3d_elastic_v11_results.json`, see Enabling Verification Record below), achieving **`357.9×` Min-R (`12.7×` Random, `RawR-v2 CW`) / `326.9×` Min-R (`11.6×` Random, `RawR-v2 FA`)** behind 3D elastic real human skull CT (`ITRUSST BM9`, `84.5%` pure 3D S-wave) and **`1,779.5×`–`2,118.9×` Min-R** on growing hidden 3D subsurface cracks inside a 120-grain 3D Voronoi `stainless_304` weld with zero front-face breach.

### 7.2 Calibrated 2D Voigt Anisotropic Elastic (P+S) Material-Card Bridge & Impedance-Coupling Audit

Using an exact staggered-grid Virieux elastodynamic FDTD solver (`src/blind_eigenchannels/elastic_2d.py`) supporting full 2D Voigt stiffness tensors `(C_11, C_22, C_12, C_66)`, local grain rotation `R(θ_g)`, viscoelastic Kelvin–Voigt/SLS damping `(α_P, α_S)`, Betti–Rayleigh flux-normalized transducers (reciprocity `1.2e-7–3.5e-7`), and Helmholtz `|∇ × v|` vs. `|∇ · v|` shear decomposition, **zero-shot** blind operators (zero elastic retuning!) were verified across four calibrated real-world materials from Alchemist 3D Material Card ABI v1 (`paper/data/alchemist_materials_results.json`):

| Calibrated Real Material (2D Voigt Elastic P+S) | Coupling (`T_air` → `T_coupled`) | `f_0` & Shear Frac | Random | Naive Min-R | `SP-14` (0-Grid) | `WM-16` (0-Grid) | `WM-29` (Lie–Trotter) | `NE-11` (178-p Neural) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Oak Wood** (Orthotropic `E_L=12.5, E_R=1.85 GPa`) | Water/gel (`0.14% → 98.6%`) | `420 kHz`, `25.5% S` | `38.5%` | `33.5%` (FAIL) | `47.1%` | `51.5%` | **`68.0%`** (PASS) | `42.9%` |
| **PLA-FDM Plastic** (Z-layer anisotropy `0.483`) | Water/gel (`0.07% → 95.3%`) | `350 kHz`, `70.4% S` | `32.2%` | `16.0%` (FAIL) | `42.2%` | `17.3%` | `39.1%` | **`66.8%`** (PASS) |
| **Stoneware Coffee Mug** (`D=90 mm, t=4 mm`, conformal) | Conformal gel (`0.014% → 40.1%`) | `650 kHz`, `82.4% S` | `24.8%` | `17.8%` (FAIL) | `74.0%` | `62.9%` | `72.4%` | **`83.5%`** (PASS) |
| **Stainless 304 Steel Weld** (68 Voronoi grains, Zener `A=3.761`) | Matched wedge (`0.004% → 100%`) | `2.2 MHz`, `37.9% S` | `60.7%` | `47.9%` (FAIL) | `89.6%` | `88.2%` | **`91.1%`** (PASS) | `84.8%` |
| **Disordered Cortical/Trabecular Bone** (`E2`, 3 seeds `711–713`) | Water (`500 kHz`) | `500 kHz`, `54.5% S` | `28.3%` | `25.0%` (FAIL) | `48.8%` | `41.8%` | **`53.7%`** (PASS) | **`74.0%`** (PASS) |

*Airborne vs. Coupled Impedance Audit:* Airborne ultrasound (`Z_air = 413 Rayl`) reflects `99.86%–99.996%` at the first solid interface (`T_air = 0.004%–0.14%`), making couplant matching (water/gel `1.47 MRayl` for wood/polymers/ceramics/tissue, matched Rexolite/steel wedges for high-`Z` metals) physically essential for high-SNR single-sided reflection-matrix acquisition.

---

## Mechanism 8: Comprehensive Cross-Domain Enabling Generalizations & Structural Equivalents

Because Theorems 1–3 and Mechanisms 2–7 depend solely on **sub-unitary energy conservation `R_Aᴴ R_A + T_Aᴴ T_A + L_dark = I`**, **causality**, **reciprocity (`R_A = R_Aᵀ`, or generalized adjoint pairs `(R_A, R_A^adj)` in non-reciprocal/magnetic/moving media)**, and **port-basis unitary symmetry `U(N_A)`**, they apply directly across every linear wave domain. To ensure complete worldwide enablement under **35 U.S.C. § 112(a)** and **EPC Art. 83** and foreclose narrow single-modality design-around patents, we explicitly disclose the mathematical mappings and physical embodiments for all eight domains below:

### 8.1 (a) Transcranial Medical Ultrasound, HIFU/LIFU Neuromodulation & Blood-Brain Barrier Opening

- **Physical Array & Acquisition:** Planar, phased, or patient-conformal hemispherical 2D ultrasound matrix arrays (`N_A = 16` to `4,096` piezo/CMUT/PMUT elements, `0.20–1.5 MHz`) coupled via degassed water or acoustic hydrogel over cranial windows (temporal, parietal, occipital, frontal). Acquire broadband complex `R_A(f_k)` via low-MI diagnostic Hadamard-coded or element-by-element Full Matrix Capture (`MI < 0.2`, well below thermal/cavitation thresholds) over `6%–30%` fractional BW, optionally blanking TX/RX ring-down `t < t_blank`.
- **Blind Open-Channel & Safe Frequency-Window Therapy Delivery:** Execute `WM-29`, `WM-24-FA`, or `RawRUnitaryEquivariantNetV2` to identify `(f*, u*)` maximizing intracranial transmission while actively steering acoustic energy **around** high-attenuation diploë pockets, frontal/ethmoid air sinuses, and critical-angle (`θ > 32°`) shear-heating cortical zones—reducing skull thermal rise `ΔT_skull ∝ α_P |p_P|² + α_S |p_S|²` per unit delivered brain intensity for LIFU neuromodulation, microbubble-mediated BBB opening, or HIFU thermal ablation without requiring a preoperative CT scan.
- **Hybrid UMI / M4 Guidance:** Combine blind open-channel steering with Ultrasound Matrix Imaging (UMI) or passive cavitation detection (PCD) by transmitting `u*` (or top-`m` open eigenchannels `U_open`) to boost deep intracranial microbubble/target echo SNR (`90×–2,567×` over naive min-`R`) prior to iterative distortion-matrix focusing.

### 8.2 (b) Industrial Non-Destructive Testing (Austenitic Welds, CFRP Composites, Additive Manufacturing, Li-Ion Battery Cells, Concrete & Ceramic Vessels)

- **FMC / PAUT Integration:** Standard Full Matrix Capture (FMC) phased-array instruments (`20 kHz–15 MHz`, 1D linear `16–128` elements or 2D matrix `8×8–32×32`, direct contact, immersion, or Rexolite/elastomer delay wedge) already record the full time-domain transfer matrix `K_{ij}(t)`; applying windowed FFT over `[t_front, t_coda]` directly yields `R_A(f_k)` for `SP-14`, `WM-16`, `WM-29`, `HY-11`, `NE-11`, or `RawRUnitaryEquivariantNetV2` (zero-shot transfer verified in `v1.1.0` directly on unmodified University of Bristol NDT Lab Imasonic `64×64` ultrasonic FMC hardware: `NE-11 92.7%` 16-el, `SP-14 94.9%` / `166×` Min-R 32-el, `WM-29 91.7%`; see Section 12).
- **Specific Industrial Media:**
  1. *Coarse-Grained Austenitic Welds & Ti/Ni Aerospace Forgings (`1–5 MHz`):* Steers through anisotropic Voronoi/columnar grains (`Zener A ≈ 3.8`) without mistaking grain-boundary mode-conversion traps for open paths (`91.1%` Oracle verified in 2D and **`94.7%` intact / `1,779.5×–2,118.9×` Min-R** hidden 3D subsurface crack M4 echo verified on 120-grain 3D Voronoi `stainless_304` weld).
  2. *CFRP/GFRP Laminates & Additive Manufacturing (LPBF / FDM):* Routes around localized porosity clusters, resin-rich pockets, or Z-layer delaminations (`66.8%` verified on Z-anisotropic PLA-FDM) to inspect hidden subsurface stiffeners or internal cooling channels.
  3. *Li-Ion / Solid-State Battery Cells (`0.5–5 MHz`):* Penetrates multi-layer jellyroll/pouch stacks across dry-spot gas pockets (broadband dark/specular traps) to probe deep separator integrity, Li-plating stiffening, and state-of-charge ToF without damaging the sealed casing.
  4. *Reinforced Concrete & Civil Infrastructure (`20–100 kHz`):* Discovers open transmission paths through cm-scale coarse aggregate clutter and air voids to detect deep rebar corrosion, post-tensioning duct voids, or back-side spalling.
  5. *Ceramic Vessels, Glass & Industrial Piping (`0.2–2 MHz`):* Conformal gel-coupled arrays penetrate curved walls (`83.5%` Oracle and `25.1×` hidden internal object M4 echo verified on stoneware vessel) for sealed-container inspection and level/foreign-body detection.

### 8.3 (c) Optical & Biophotonic Wavefront Shaping (SLM / DMD / Photonic Integrated Circuits through Biological Tissue, Fog & Multimode Fibers)

- **Complex Optical Reflection Matrix Acquisition:** Measure broadband/multi-spectral optical reflection matrix `R_A(λ_k)` via phase-stepping or off-axis digital holography using a liquid-crystal Spatial Light Modulator (SLM), Digital Micromirror Device (DMD), MEMS mirror array, or silicon-photonics Mach–Zehnder Interferometer (MZI) mesh paired with a swept-source laser (`Δλ / λ_0 = 2%–15%`) or supercontinuum + spectrometer.
- **Guidestar-Free Deep-Tissue Energy Delivery & Endoscopy:** Apply `SP-14`, `WM-16`, `WM-29`, or unitary-equivariant neural operators directly in k-space / Hadamard / fiber-mode bases to maximize forward photon delivery through absorbing turbid dermis, cranial bone, scattering fog, or bent multimode optical fibers without fluorescent/photoacoustic guidestars—explicitly avoiding localized hemoglobin/melanin absorption pockets (Trap A) and finite-NA objective leakage (Trap B, encoded in `M_ap` via pupil NA cutoff `sin θ_max = NA / n_0`).
- **Two-Photon / Raman / Optogenetic Depth Boost:** Boosting ballistic+diffusive forward flux `τ` yields quadratic `τ²` enhancement in two-photon fluorescence excitation and deep reflection-mode confocal/OCT signal behind scattering layers.

### 8.4 (d) RF, Microwave, mmWave & THz Through-Wall Imaging, 5G/6G MIMO & Reconfigurable Intelligent Surfaces (RIS)

- **Broadband `S_11(f_k)` Matrix Acquisition:** An `N_A`-antenna phased array, multi-port Vector Network Analyzer (VNA), OFDM massive-MIMO base station, or programmable Reconfigurable Intelligent Surface (RIS) measures the complex multi-port reflection matrix `S_11(f_k) ∈ C^{N_A × N_A}` (calibrated for antenna return loss `S_11,free(f_k)` via free-space subtraction `R_A(f_k) = S_11(f_k) − S_11,free(f_k)`) across sub-GHz, 2.4–6 GHz, 28–77 GHz mmWave, or 0.1–1 THz sub-bands.
- **Blind Through-Wall Penetration & Passive Target Detection (M4):** Using `WM-16` (zero-grid), `WM-29`, `WM-24-FA`, or `RawRUnitaryEquivariantNetV2`, compute transmit precoding vector `w* = u*` (and optimal OFDM sub-carrier `f*`) that steers electromagnetic power through reinforced concrete, rebar-loaded masonry, lossy drywall, or foliage while avoiding metallic absorber traps, resonant cavity dead-zones, and sidelobe radiation leakage (`M_ap` defined over array angular beamspace `|sin θ| > sin θ_max`)—enabling **non-cooperative** through-wall communication initiation, blind search-and-rescue vital-sign radar echo boosting (M4), and zero-CSI RIS phase-profile initialization (`arg(u*)` quantized to 1–3 bit PIN/varactor diode states).

### 8.5 (e) Geophysical, Borehole Seismic & Subsurface Imaging

- **Active Multi-Component Seismic Reflection Matrix:** Acquire single-sided surface geophone/DAS-fiber or cross-borehole active-source elastic reflection matrices `R_A(ω_k)` (`5 Hz–2 kHz`, multi-component P/SV/SH) through heterogeneous overburden, weathered soil, permafrost, salt domes, or fractured basalt layers.
- **Elastic Dark-Loss & Surface-Wave Trap Rejection:** Causal Block-Hankel (`W_H`), Mayo–Antoulas Loewner (`W_L`), and Lie–Trotter Kraus (`WM-29`) operators separate genuine deep-penetrating body-wave open eigenchannels from surface Rayleigh/Love ground-roll traps, shallow viscoelastic peat/gas-cloud absorption pockets, and finite-spread edge diffraction (`M_ap`), amplifying weak deep reservoir or tunnel target echoes via M4 differential reflection.

### 8.6 (f) Underwater Sonar, Sediment Penetration & Marine Bioacoustics

- **Active Multibeam / Synthetic-Aperture Sonar Arrays:** Acquire multi-frequency complex echo matrices `R_A(ω_k)` (`1 kHz–500 kHz`) from hull-mounted, towed, or AUV-mounted 1D/2D hydrophone-projector arrays probing through stratified, bubbly, gas-bearing, or attenuative seabed sediments, kelp forests, or thermal/salinity shear layers.
- **Buried-Object & Sub-Bottom Penetration:** Apply `WM-16`, `WM-29`, `WM-24-FA`, or `RawRUnitaryEquivariantNetV2` to route acoustic energy around high-loss gas/mud pockets and steer through resonant sediment windows, boosting buried pipeline, cable, archaeological, or unexploded-ordnance (UXO) M4 echoes while flagging reflectionless homogeneous-mud regimes via the Theorem 2b observability gate.

### 8.7 (g) Real-Time FPGA / GPU / ASIC Matrix-Sweep Hardware & Multiplexed Low-Cost Arrays

- **Hardware Matrix-Sweep Acquisition (`hardware/desk_rig_sweep.py`):** Support both parallel full-duplex phased arrays (FPGA/SoC beamformers, ultrasound research scanners, multi-port VNAs), **ultra-low-cost time-division-multiplexed (TDM) air/water arrays** (e.g., 8–16 element 40 kHz transducers driven via commodity USB multi-channel audio DAC/ADC + analog multiplexer `CD74HC4067` + preamps, ~€135 BOM), and **direct-contact flexural (`A_0` Lamb-wave) solid-plate piezo-disc embodiments** (verified in `v1.1.0` 3D anisotropic elastic FDTD on a `148×148×4 mm` orthotropic oak/birch board bonded with `8× 12 mm` brass piezo discs at **`14 mm` pitch** `≈ 0.47 λ_{A0,R}`, operating directly in the `10–16 kHz` commodity 48 kHz USB audio passband with a viscoelastic Blu-Tack Trap-A absorber patch and glued scatterers, achieving **`WM-29 63.8%–66.0%`** vs. `Min-R 38.5%` even at `15 dB` noise, ~€20 BOM) using orthogonal Golay/Hadamard or swept-sine (Farina/chirp) excitation to measure full `N_A × N_A × K` complex `R_A(f_k)` in milliseconds.
- **Real-Time Embedded Eigenchannel Execution:** Because `SP-14` (`5.8 ms` CPU), `WM-16` (`12.6 ms` CPU), `WM-29` (`16.6 ms` CPU), and `NE-11` (`178` FP32/FP16 parameters) require only `O(N_A³)` small-matrix eigendecompositions (`N_A = 8–64`), they execute at **50–500 Hz frame rates** on embedded ARM/FPGA/DSP/GPU hardware (including quantized FP16/BF16/INT8 neural inference for `RawRUnitaryEquivariantNetV2` and fixed-point CORDIC/Jacobi Hermitian `eigh` on FPGA/ASIC), immediately driving DAC transmit phases/amplitudes (`u*`) or phase-only quantized hardware arrays (`exp(i · arg(u*))`).

### 8.8 (h) Closed-Loop Multi-Physics Digital-Twin Calibration & Online Adaptation

- **Sim-to-Real Material-Card Coupling & Online Adaptation:** Pair a fast forward multi-physics digital twin (e.g., distilled Material Card ABI v1 elastic/thermal tensors `(C_ij(T), ρ(T), Q⁻¹(T))` feeding 2D/3D Helmholtz or coupled P+S FDTD) with live measured front-side `R_A(ω_k)`:
  1. *Zero-Shot Deployment:* Run frozen `WM-29` / `RawRUnitaryEquivariantNetV2` directly on live hardware `R_A(ω_k)` without retraining.
  2. *Online Test-Time Calibration & Drift Tracking:* Continuously monitor front-side reciprocity residual `‖R_A − R_Aᵀ‖_F / ‖R_A‖_F`, dead-element diagonal drop (`‖R_A[:, j]‖_2 < τ_dead`), anti-causal noise floor `σ_n²`, and observability `(P_refl, V_speck)`; automatically mask dead ports, recompute `M_ap` over surviving active ports, and track moving/heating barriers in real time (`10–100 ms` cadence) via sliding-window updates of `(H_0, H_off, W_H, M_sh)` or low-rank online LoRA/EKF updates of `RawRUnitaryEquivariantNetV2` weights using synthetic twin rollouts calibrated to the observed reflection spectrum.
  3. *Generalized Non-Reciprocal & Vector/Polarized Extensions:* In non-reciprocal media (`R_A ≠ R_Aᵀ`, e.g., magnetized ferrites, moving fluids/Doppler flow, active metasurfaces), replace symmetric `R_foc = U R_A Uᵀ` with adjoint-pair focusing `R_foc = U_rx R_A U_txᵀ` and singular-value Gramians `R_Aᴴ R_A` while preserving all sub-unitary conservation, Block-Hankel, Loewner, Lie–Trotter, and unitary-equivariant neural mechanisms identically. For polarized EM (H/V) or multi-component elastic (P/SV/SH) arrays, block-stack polarization ports into `R_A ∈ C^{(2 N_A) × (2 N_A)}` or `C^{(3 N_A) × (3 N_A)}` without changing a single operator equation.

---

## Section 9: Representative Claim-Style Defensive Clauses (Clauses 1–20)

To facilitate direct 1-to-1 Office Action mapping under **35 U.S.C. §§ 102/103** and **EPC Arts. 54/56** by USPTO, EPO, WIPO, JPO, and CNIPA patent examiners, the following 20 representative independent and dependent claim-style clauses summarize the disclosed inventions:

1. **Single-Sided Blind Open-Eigenchannel Discovery via Sub-Unitary Dark-Loss Estimation:** A computer-implemented wave-control method comprising: acquiring a multi-frequency complex front-side reflection matrix sequence `{R_A(f_k)}_{k=1}^K ∈ C^{N_A × N_A}` from an `N_A`-port (`N_A ≥ 2`) transducer, antenna, or optical array facing one side of a lossy, heterogeneous, or partial-aperture opaque barrier without any far-side sensor or guidestar; constructing a front-side estimate `L̂_dark ⪰ 0` of the hidden sub-unitary dark-loss operator `L_dark = I − R_Aᴴ R_A − T_Aᴴ T_A` combining internal barrier absorption traps and partial-aperture leakage; combining `L̂_dark` with a reflection/dwell operator derived from `{R_A(f_k)}` to select an incident complex wavefront vector `u* ∈ C^{N_A}` (and optionally an operating frequency `f*`); and driving the front-side array with `u*` to maximize hidden forward energy transmission `‖T_A u*‖²` while avoiding localized absorber traps, coherent perfect absorption (CPA) resonances, and aperture side leakage.
2. **Mandatory Front-Side Observability Gate (Matched-Absorber Impossibility Guard):** The method of Clause 1, further comprising evaluating an observability predicate from `{R_A(f_k)}` prior to wavefront emission, requiring both mean normalized reflection power `P_refl = (1/(K N_A)) Σ_k ‖R_A(f_k)‖_F² > τ_P` and cross-frequency speckle variance `V_speck = (1/(K N_A)) Σ_k ‖R_A(f_k) − R̄_A‖_F² > τ_V`, and outputting a low-observability warning flag whenever the barrier approaches an impedance-matched homogeneous absorber whose reflection response carries zero Fisher information about transmission.
3. **Diffraction-Invariant Off-Frequency Incoherent Backscatter Operator (`H_off`):** The method of Clause 1, wherein localized broadband absorber pockets at arbitrary unknown depth and transverse offset are detected strictly in port space without spatial backpropagation by forming the target-frequency-excluded incoherent reflection Gramian `H_off = (1/|K_off|) Σ_{f_k ≠ f_0} R_A(f_k)ᴴ R_A(f_k)` and diagonalizing `H_off` inside an aperture-safe interior port subspace `U_int` derived from known front-array geometry.
4. **Dual Relative × Absolute-Flux Black-Hole Rejection Gate (`SP-14`):** The method of Clause 3, wherein each interior eigenmode `λ_i` of `H_off` is assigned a dark-loss weight `d_i = (d_rel,i · d_abs,i)^p` gated simultaneously by a relative wall-contrast deficit `d_rel,i = clamp((τ_rel − λ_i / λ_75)/τ_rel, 0, 1)` (preventing false positives on uniformly lossy barriers) and an absolute dimensionless reflected-flux deficit `d_abs,i = clamp((τ_abs − λ_i)/τ_abs, 0, 1)` (preventing bright specular mirrors in high-Q CPA barriers from falsely masking healthy transmitting rod corridors), constructing `M_bh = Q diag(d) Qᴴ`.
5. **Self-Regulated Complex-Frequency Virtual-Gain CPA Suppression:** The method of Clause 4, further comprising computing a causal baseband impulse response `R_env(t)` from `{R_A(f_k)}`, evaluating a Laplace-amplified virtual-gain operator `R_vg = ∫ exp(+γ_vg t) R_env(t) dt` (`H_vg ∝ R_vgᴴ R_vg`) to penalize long-dwell trapped CPA cavities and diffusive loss modes, and continuously attenuating the virtual-gain weight `β_vg = β_0 / (1 + c · md)` as a function of measured black-hole contrast `md = max_i d_i` so virtual gain suppresses CPA traps on mirror/uniform walls without steering wavefronts back into silent broadband absorber pockets.
6. **Front-Side Partial-Aperture Edge & Steep-Angle Leakage Operator (`M_ap`):** The method of Clause 1, further comprising constructing a strictly geometry-derived positive-semidefinite leakage penalty `M_ap = w_1 S_portᴴ diag(w_edge) S_port + w_2 V_A0ᴴ diag(w_ang) V_A0` penalizing array-edge spatial concentration and transverse incidence angles exceeding a cutoff `θ_max` (`sin θ_m = k_{y,m}/k_0 > sin θ_max`), which vanishes identically (`M_ap ≡ 0`) under full-aperture coverage.
7. **Direct-Feedthrough-Invariant Causal Block-Hankel & Mayo–Antoulas Loewner Gramians (`WM-16`):** The method of Clause 1, wherein internal multiple-scattering survival is separated from prompt front-surface specular reflections `D` without any spatial grid by computing: (a) an anti-causal-noise-gated time-weighted Causal Block-Hankel Gramian `W_H = ∫_0^{t_max} (t/t_max) g_SNR(t) R_env(t)ᴴ R_env(t) dt`, (b) a Mayo–Antoulas divided-difference Loewner Gramian `W_L = Σ_{i,j} w_{ij} L_{ij}ᴴ L_{ij}` with `L_{ij} = (R_A(μ_i) − R_A(λ_j))/(μ_i − λ_j)` satisfying exact invariance to `D`, and (c) a Riemannian Log-Euclidean geometric mean `H_logE = exp((1/|K_off|) Σ log(R_kᴴ R_k + ε I)) − ε I`, fused into a dual-gated modal dark-loss optical depth `L̂_dark`.
8. **Beer–Lambert Matrix-Exponential Generalized Eigenvalue Pencil:** The method of Clause 7, selecting the open eigenchannel `u*` as the principal generalized eigenvector minimizing `uᴴ (H_sd + δ I) u / uᴴ exp(−L̂_dark) u`, where `H_sd` combines real-frequency reflection `H_0` with short-dwell virtual-gain and narrowband/Bures frequency-averaged operators, `δ ∝ max(P_refl, P_min)` provides a scale-invariant reflection floor preventing near-zero-`r` pocket capture, and `exp(−L̂_dark)` acts as a Beer–Lambert survival metric on the Hermitian SPD cone.
9. **Baker–Campbell–Hausdorff Lie–Trotter Kraus Channel Operator (`WM-29`):** The method of Clause 1, selecting the open eigenchannel `u*` as the dominant eigenvector maximizing `uᴴ T_LT u` of the strictly positive-definite symmetric Lie–Trotter Kraus quantum-channel transmission operator `T_LT = exp(−L̂_dark / 2) · exp(−α H_sd) · exp(−L̂_dark / 2)`, wherein the symmetric operator splitting exponentially suppresses non-commuting `[H_sd, L̂_dark] ≠ 0` pocket-corridor hybridization as `O(e^{−ℓ_p})` rather than the `O(ℓ_p⁻²)` polynomial leakage of linear penalties `α H_sd + L̂_dark` while smoothly reducing to `exp(−α H_sd)` on uniform walls (`L̂_dark ≈ 0`).
10. **Lorentz-Reciprocal Double-Focused Confocal + Causal-Hankel 2D/3D Shadow Imaging (`HY-11` / `WM-29`):** The method of Clause 1 or 9, further comprising projecting `{R_A(f_k)}` onto a coarse blind homogeneous-background focal grid using exact reciprocal double focusing `R_foc(x; f_k) = U_k(x) R_A(f_k) U_k(x)ᵀ` (or adjoint pairs `U_rx R_A U_txᵀ`), forming a geometric-mean coincidence map of smoothed confocal backscatter intensity `I_s`, confocal frequency-speckle variance `V_s`, and focused causal Block-Hankel / late-coda survival `C_s` with per-depth percentile normalization and an absolute high-flux mirror guard, and back-projecting detected shadow weights into a port-space avoidance operator `M_sh` (optionally followed by two-pass clean-corridor subspace re-evaluation).
11. **Exact Unitary-Equivariant Spectral+Confocal Neural Dark-Loss Operator (`NE-11`):** A physics-equivariant neural wave-control operator comprising shared permutation- and unitary-invariant eigenmode and confocal pixel MLPs with non-negative squared-ReLU (`ReLU²`) deadzone outputs that map dimensionless invariants of `{R_A(f_k)}` and Thouless-band Gaussian-weighted `H_near` to a strictly positive-semidefinite predicted dark-loss operator `L̂_dark(θ) ⪰ 0`, satisfying exact unitary equivariance `L̂_dark(U R_A Uᵀ) = U* L̂_dark(R_A) Uᵀ` to machine precision across arbitrary array port counts `N_A`.
12. **Port-Dimension-Agnostic Raw-`R(ω)` Complex Unitary-Equivariant Neural Operator (`RawRUnitaryEquivariantNetV2`):** A neural network operating directly on raw multi-frequency complex reflection matrices `{R_A(f_k)} ∈ C^{K × N_A × N_A}` via unitary-equivariant complex matrix-polynomial, Gramian, eigenvalue-MLP spectral-filter, and trace-invariant message-passing layers to output Hermitian eigenchannel selection operators `H_eff(f_k)` and unitary-invariant frequency-selection scores `s(f_k)` for arbitrary unseen port dimensions `N_A` (including zero-shot scaling from `4×4` to `8×8` arrays and zero-retraining fault tolerance under dead array elements).
13. **End-to-End Training via Gauge-Safe Daleckii–Krein Differentiable Complex `eigh` & CVaR Objective:** A training method for the neural operators of Clauses 11 or 12 using synthetic wave-scattering simulations, computing a temperature-annealed Gibbs density matrix `ρ_β = exp(−β H_eff) / Tr(exp(−β H_eff))` and backpropagating exact gauge-safe Daleckii–Krein Fréchet derivatives `F_{ij} = (p_i − p_j)/(λ_i − λ_j)` (with smooth limit `−β p_i` as `λ_i → λ_j`) to maximize a combined mean and worst-case softmin/CVaR fractional Oracle transmission objective with zero-false-positive uniform-wall regularization and multi-SNR/multi-BW/calibration-jitter augmentation.
14. **Frequency-Agile Joint `(f*, u*)` Fabry–Pérot Resonant-Window Selection (`WM-24-FA`):** The method of Clause 1 or 12, wherein the controller sweeps multiple candidate center frequencies `{f_k}` across the transducer bandwidth, jointly evaluates blind eigenchannel survival or learned invariant frequency scores `s(f_k)` at each candidate sub-band, and locks transmit excitation onto `(f*, u*)` matching a constructive Fabry–Pérot transmission window of the barrier to overcome single-frequency anti-resonance and specular reflection–transmission sign inversion (`r_oracle > mean_r`).
15. **Conformal Array Curvature Matching & Sign-Inversion Mitigation:** The method of Clause 1 or 14, wherein a 1D/2D phased array is conformed to a curved high-impedance barrier (such as a human cranium or curved ceramic/metallic vessel) to maintain local near-normal incidence below the P-to-S critical mode-conversion angle `θ_{c,P} = arcsin(c_0 / c_P)`, combined with `WM-24-FA` or non-monotonic eigenvalue-weighted `RawRUnitaryEquivariantNetV2` operators to suppress convex deflection and shear-conversion traps.
16. **Front-Side Behind-Barrier Target Echo Amplification Protocol (M4):** A single-sided behind-barrier sensing method comprising: blindly selecting an open eigenchannel `(f*, u*)` solely from front-side barrier reflection `{R_A(f_k)}` according to any of Clauses 1–15; transmitting `u*` through the barrier; and extracting the late-gated or differential front-side target echo `ΔR_target(f*) u*`, achieving quadratic (`∝ τ²`) round-trip target echo power amplification relative to naive reflection minimization or random illumination without far-side calibration.
17. **Elastodynamic Anisotropic Coupled P+S Blind Penetration & Calibrated Material-Card Verification:** The method of any of Clauses 1–16 applied to elastodynamic barriers exhibiting full Voigt stiffness anisotropy, polycrystalline Voronoi grain scattering, or viscoelastic P↔S shear mode conversion (including cortical/trabecular bone, austenitic stainless steel welds, orthotropic timber, anisotropic additive-manufactured polymers, and porous ceramics), coupled via impedance-matched liquid/gel/solid wedges to suppress first-interface air reflection.
18. **Transcranial Focused Ultrasound (tFUS / LIFU / HIFU) & Biophotonic SLM System:** A medical ultrasound or optical biophotonics system comprising an `N_A`-element ultrasound phased array (`0.2–1.5 MHz`) or SLM/DMD/MZI optical wavefront shaper, a broadband complex reflection-matrix acquisition unit, and a real-time processor executing any of Clauses 1–16 to deliver focused therapeutic ultrasound (neuromodulation, blood-brain barrier opening, ablation) or deep-tissue optical energy through cranial bone or absorbing biological tissue without a preoperative CT scan or far-side guidestar.
19. **Industrial NDT, Through-Wall RF/mmWave/THz MIMO/RIS, Seismic & Sonar Apparatus:** A sensing or communications apparatus comprising an ultrasonic FMC/PAUT probe, an RF/mmWave/THz MIMO or Reconfigurable Intelligent Surface (RIS) transceiver measuring calibrated `S_11(f_k)`, an active seismic array, or a multibeam/synthetic-aperture sonar array coupled to a real-time processor executing any of Clauses 1–17 to blindly penetrate welds, composites, battery cells, reinforced walls, overburden rock, or gas-bearing seabed sediments and amplify hidden target echoes or non-cooperative links.
20. **Real-Time Embedded / Multiplexed Sweep Hardware & Closed-Loop Fault-Tolerant Digital Twin:** An embedded FPGA/GPU/ASIC or low-cost multiplexed TDM array controller executing any of Clauses 1–19 at real-time frame rates (`< 25 ms/update`), continuously auditing front-side reciprocity `‖R_A − R_Aᵀ‖_F / ‖R_A‖_F`, dead-element diagonal drop, anti-causal noise floor `σ_n²`, and Theorem 2b observability `(P_refl, V_speck)`, automatically masking failed transducer elements and updating `M_ap` on surviving active ports, and optionally coupling live `R_A(ω_k)` streams to a multi-physics digital twin for online test-time adaptation.

---

## Enabling Verification & Reproducibility Record

### `v1.1.0` Enabling Validation & Real-Hardware Embodiment Record

`v1.1.0` extends the `v1.0.0` verification record (Zenodo DOI `10.5281/zenodo.24573669`) with **strict zero-shot transfer** of the exact frozen `v1.0.0` operators and neural weights (`weights/ne11_2d.npz`, `weights/rawr_v2_3d.pt`, zero retraining and zero retuning) to **unmodified real physical laboratory hardware matrices** (`paper/data/real_lab_hardware_results.json`) and **full 9-component 3D coupled anisotropic elastodynamics (P+S)** (`paper/data/colab_3d_elastic_v11_results.json`, NVIDIA L4, fluid-solid 3D reciprocity `3.68e-7`):

#### 1. Zero-Shot Transfer to Unmodified Real Physical Laboratory Hardware (`paper/data/real_lab_hardware_results.json`)

- **Unmodified University of Bristol NDT Lab Imasonic `64×64` Al + NLOS SDH FMC (`ndtatbristol/arim`, measured reciprocity error `7.37%–7.67%`, passband SNR `18.15–18.39 dB`):** `Naive Min-R` collapses to **`4.33%`** (`16-el`, `2.75 MHz`) / **`0.57%`** (`32-el`, `2.50 MHz`), while frozen **`NE-11`** (178 params, trained strictly on synthetic 2D Helmholtz) hits **`92.68%`** (`16-el`), **`SP-14`** hits **`89.68%` (`16-el`) / `94.86%` (`32-el`, `166×` Min-R)**, and **`WM-29`** hits **`88.40%` (`16-el`) / `91.69%` (`32-el`)** — all passing the `100×` Phase-Shuffled Null (`19.1%–40.3%`).
- **Strict Causal Time Split on Real Water-Immersion Aluminum + Back-Wall Notch (`4.75 MHz`, `32.76 dB` SNR):** Feeding strictly the front water–Al interface echo (`11.5–20.5 µs`) to predict the held-out transmitted back-wall+notch echo (`23.5–32.0 µs`), **`WM-29` achieves `33.67%`** and **`SP-14` achieves `30.84%`** (both PASS Phase-Shuffled Null `19.92%–20.48%`), vs. `Naive Min-R 13.71%` (FAIL Null `17.08%`).
- **Real-Hardware Trap-A Viscoelastic Pad Rejection (4/4 real ultrasonic arrays, including `5 MHz` 18-el Steel `5850 m/s` full FMC `ultrasunix`):** `Naive Min-R` dumps **`93.44%–98.55%`** of incident energy into the absorber pad, whereas frozen **`WM-29` avoids `98.12%–99.89%` of the pad** (`0.11%–1.88%` trap energy).
- **Multi-Domain Experimental Audits & Honest Hardware Boundary:** On real optical multimode fiber `110×110` transmission matrices (`Popoff PRX 2021`, `10.1103/PhysRevX.11.021060`, `1.55 µm`), the open eigenchannel retains **`93.82%` Oracle** even after mechanical bending decorrelates the matrix to `0.4437`; on a real `20×20` microwave waveguide S-matrix (`Horodynski/Rotter`, `10.5281/zenodo.10207638`), reciprocity holds to `2.911e-15`. On a homogeneous non-scattering contact aluminum mirror block (`contact_notch_aluminium.mat`, `eff_rank = 3.63/16`), reflection-minimization steering fails (`WM-29 2.04%`), confirming that a scattering/impedance barrier is required while Trap-A pad avoidance still succeeds (`1.88%` vs. `Min-R 93.44%`).

#### 2. Full 9-Component 3D Coupled Anisotropic Elastodynamics (P+S) Verification (`paper/data/colab_3d_elastic_v11_results.json`)

| `v1.1.0` 3D Coupled Elastic Scenario (NVIDIA L4, Zero Elastic Retraining) | Key Physics & Reciprocity | Naive Min-R | Fixed-Threshold Analytics (`WM-29` / `WM-24-FA`) | Frozen `RawR-v2` (CW / FA) | Behind-Barrier / Subsurface M4 Echo Gain |
|---|---|---:|---:|---:|---|
| **3D Elastic Real Skull CT (`ITRUSST BM8/BM9`, `0.25 mm`, `500 kHz`, 4 windows)** | `82.1%–86.0%` 3D S-wave, **`98.1%` R-shift** vs fluid, recip `2.8e-8` | `0.28%–1.06%` | `2.16%–4.39%` / `2.84%–6.07%` *(honest sign-inv failure)* | **`70.3%–81.9%` CW / `98.2%–109.2%` FA** *(conformal M1; `56.0%–65.0%` flat/occipital)* | **`357.9×` Min-R (`12.7×` Rand, `RawR-CW`)** / **`326.9×` (`11.6×` Rand, `RawR-FA`)** |
| **3D Voronoi `stainless_304` Weld (120 3D grains, Zener `A=3.761`, `2.2 MHz`) + Growing Crack** | `16.6%` S-wave, recip `1.08e-9`, 0% / 30% / 60% subsurface crack | `0.12%` *(intact)* | **`94.52%` / `94.55%`** *(intact)* | **`94.69%` CW / `86.16%` FA** *(intact)* | 30% crack: **`1,779.5×` Min-R (`WM-29`)**; 60% deep crack: **`2,118.9×` Min-R (`24.5×` Rand, `RawR-FA`)** |
| **3D Orthotropic Oak 8-Piezo Plate (`148×148×4 mm`, `14 mm` pitch, `10–16 kHz`)** | `60.7%` S-wave (`A_0` flexural), recip `1.42e-8`, Blu-Tack Trap-A | `38.46%` | **`63.81%` / `63.84%`** *(15 dB noise: **`65.98%`**)* | `60.30%` CW / `58.19%` FA | Direct-contact ~€20 USB-audio desk-rig blueprint (`0.47 λ_{A0,R}`) |

### Source Reproducibility Commands

All mathematical theorems (Theorems 1–3 to `10⁻¹⁴–10⁻¹⁶`), zero-shot 2D Helmholtz held-out (`301–304`) and OOD Fortress (`601–603`) benchmarks, 2D & 3D coupled P+S elastodynamic benchmarks (4 calibrated Alchemist 3D Material Card materials + cortical/trabecular bone + Regime E1 falsification boundary + 3D elastic ITRUSST BM8/BM9 skulls, 120-grain 3D Voronoi weld, and 3D oak piezo plate), unmodified real physical laboratory hardware evaluations, frozen neural weights (`weights/ne11_2d.npz`, `weights/rawr_v2_3d.pt`), and clean release audits are reproducible from source via:

- `python tests/verify_all.py` (exact Theorems 1–3 verification, `NE-11` `0.00e+00` unitary equivariance, operator smoke checks, and Control C observability gate)
- `python benchmarks/run_2d_benchmark.py --quick` (and full mode for seeds `301–304` + OOD `601–603`)
- `python benchmarks/run_alchemist_materials.py` (4-material anisotropic Voigt elastic P+S benchmark + M4 hidden spoon echo)
- `python hardware/desk_rig_sweep.py --dry-run` (physical array sweep & `WM-29` playback protocol self-test)
- `python -B scripts/build_disclosure_pdf.py` (standalone offline `DEFENSIVE_DISCLOSURE.pdf` compilation)
- `python -B scripts/stage_v1_release.py --self-test --strict-placeholders` (clean single-commit `v1.1.0` public export & anti-leak audit covering `site/index.html`)
