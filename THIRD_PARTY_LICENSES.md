# Third-Party Licenses & External Data Provenance Audit

> **Engineering Notice:** This document is an engineering license and data-provenance compliance audit maintained to keep this repository clean under its **Path B Dual-License** (`AGPL-3.0-or-later` + Commercial License per [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)). **It is not formal legal advice** — organizations deploying commercial derivatives should confirm upstream terms with their own legal counsel.

---

## Executive Summary

| Repository Area | Third-Party Code Vendored? | Upstream Copyleft / Non-Commercial Contamination? | Commercial Dual-License Readiness |
| :--- | :--- | :--- | :--- |
| **Core Library (`src/blind_eigenchannels/`), Benchmarks (`benchmarks/`), Hardware (`hardware/`), Tests (`tests/`) & Scripts (`scripts/`)** | **None (0 vendored libraries)** | **None** (permissive BSD/PSF scientific Python stack only) | **100% Clean** |
| **Frozen Neural Weights (`weights/ne11_2d.npz`, `weights/rawr_v2_3d.pt`)** | **None** (trained strictly on synthetic first-principles 2D/3D Helmholtz & variable-density SLS FDTD waves) | **None** (zero third-party training data; ITRUSST real CT skulls used **strictly for zero-shot evaluation**, never training) | **100% Clean** |
| **Published Material Constants (Alchemist 3D Material Card ABI v1 & ITRUSST/White 2006 tables)** | **None** (zero `.tdb` databases or third-party binaries redistributed) | **None** (peer-reviewed published physical constants only) | **100% Clean** |
| **External Real Human Skull CT Validation (`benchmarks/colab_real_human_skull_ct.ipynb`)** | Downloaded on demand from Zenodo inside Colab (not bundled in repository) | **None** (`CC-BY-4.0`, commercial use permitted with attribution) | **100% Clean (with CC-BY-4.0 attribution)** |

---

## 1. Runtime & Development Dependencies

**Zero third-party source libraries are vendored or statically bundled.** All Helmholtz DtN solvers, 2D Voigt anisotropic coupled P+S staggered-grid Virieux FDTD solvers, spectral/Hankel/Loewner/Lie–Trotter operators, unitary-equivariant neural operators, PDF disclosure builders, and release audit scripts are written from scratch in Python 3.

| Dependency | Scope | License | Commercial Compatibility |
| :--- | :--- | :--- | :--- |
| **Python 3 Standard Library** (`>= 3.10`) | Entire repo; `scripts/build_disclosure_pdf.py` & `scripts/stage_v1_release.py` use **stdlib only** | **PSF-2.0** | Permissive; zero copyleft |
| **NumPy** | `src/blind_eigenchannels/`, `benchmarks/`, `tests/`, `hardware/` | **BSD-3-Clause** | Permissive; retain copyright notice if redistributed |
| **SciPy** | Sparse direct LU (`scipy.sparse.linalg.splu`), matrix exponential, Gaussian filtering, optimization | **BSD-3-Clause** | Permissive; retain copyright notice if redistributed |
| **Matplotlib** | Benchmark figure generation & diagnostic plotting | **Matplotlib License (PSF-based)** | Permissive |
| **PyTorch** *(optional)* | 3D `RawRUnitaryEquivariantNetV2` (`weights/rawr_v2_3d.pt`) inference & Colab GPU training | **BSD-3-Clause** | Permissive; optional dependency (pure NumPy/SciPy runs all 2D & analytic operators + `NE-11`) |
| **Microsoft Edge / Chromium** *(optional build tool)* | Invoked out-of-process by `scripts/build_disclosure_pdf.py` to compile `DEFENSIVE_DISCLOSURE.pdf` | System browser binary | Never linked or redistributed |

---

## 2. External Real-World Validation Datasets & Published Constants Provenance

### 2.1 ITRUSST Real Human Skull CT Benchmarks (BM8 & BM9)

The 3D zero-shot transcranial validation notebook (`benchmarks/colab_real_human_skull_ct.ipynb`, results archived in `paper/data/colab_real_skull_results.json`) downloads real human skull CT segmentation volumes on demand from Zenodo **strictly for frozen-weight zero-shot evaluation** (zero retraining performed on real CT data):

- **Source Publication:** J.-F. Aubry, O. Bates, C. Boehm, K. Butts Pauly, D. Christensen, C. Cueto, P. Gélat, L. Guasch, J. Jaros, Y. Jing, R. Jones, N. Li, P. Marty, H. Montanaro, E. Neufeld, S. Pichardo, G. Pinton, A. Pulkkinen, A. Stanziola, A. Thielscher, B. Treeby, and E. van 't Wout, *"Benchmark problems for transcranial ultrasound simulation: Intercomparison of compressional wave models,"* *Journal of the Acoustical Society of America* **152**(2), 1003–1019 (2022). DOI: `10.1121/10.0013426`.
- **Dataset Repository:** Zenodo Record `6020543` — DOI: `10.5281/zenodo.6020543` (`SKULL-MAPS/skull_mask_bm8_dx_0.25mm.mat` SHA-256 `8140f56e...`, `SKULL-MAPS/skull_mask_bm9_dx_0.25mm.mat` SHA-256 `3a772641...`).
- **License:** **`CC-BY-4.0`** (Creative Commons Attribution 4.0 International — commercial and non-commercial use permitted with attribution).
- **Redistribution Status:** Raw `.mat` CT volumes are **NOT redistributed** in this repository; users fetch them directly from Zenodo when re-running the Colab notebook.

### 2.2 Published Physical & Elastic Constants (Zero Proprietary Databases)

1. **Transcranial Compressional & Shear Constants:** Published Table I values from Aubry et al. (2022, DOI `10.1121/10.0013426`), IT'IS Foundation Tissue Properties Database V4.1 (DOI `10.13099/VIP21000-04-1`), White, Clement & Hynynen (2006, *Ultrasound Med. Biol.* 32(7), 1085–1096, DOI `10.1016/j.ultrasmedbio.2006.03.015`), and Pichardo, Sin & Hynynen (2011, DOI `10.1088/0031-9155/56/1/014`; 2017, DOI `10.1088/1361-6560/aa7ccc`).
2. **Alchemist 3D Material Card ABI v1 Constants (`benchmarks/run_alchemist_materials.py`):** Four cross-domain elastic benchmark materials (`oak_wood`, `pla_fdm`, `stoneware_handmade`, `stainless_304`) plus `water` couplant use published peer-reviewed scientific handbook constants (USDA Forest Products Laboratory *Wood Handbook* orthotropic oak moduli; published FDM PLA Z-layer anisotropy ratio; published vitrified stoneware elastic/porosity moduli and generic cylindrical mug dimensions; ASM/single-crystal FCC 304 stainless steel $C_{11}/C_{12}/C_{44}$ with Zener anisotropy $A = 3.761$; IAPWS-95 water). **Zero proprietary `.tdb` files or third-party material databases are included.**

---

## 3. Required Attribution Notice

When redistributing results, notebooks, or derivative evaluations referencing the ITRUSST BM8/BM9 real human skull CT benchmark or upstream scientific packages, retain the following attribution notice:

```text
Third-Party Scientific Data & Software Attributions

- ITRUSST Transcranial Ultrasound Benchmark Dataset (BM8/BM9 Skull Maps):
  Aubry, Treeby et al., J. Acoust. Soc. Am. 152(2), 1003-1019 (2022), DOI: 10.1121/10.0013426.
  Dataset DOI: 10.5281/zenodo.6020543, licensed under CC-BY-4.0
  (https://creativecommons.org/licenses/by/4.0/).

- Scientific Python Ecosystem:
  NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), Matplotlib (PSF-based), PyTorch (BSD-3-Clause).
```

---

## Related Documents

- Open-source license (`AGPL-3.0-or-later`): [`LICENSE`](LICENSE)
- Dual-licensing & commercial terms: [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)
- Public technical prior-art disclosure: [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md)
- Project overview & reproduction guide: [`README.md`](README.md)
- Citation metadata: [`CITATION.cff`](CITATION.cff)
