# Dual-Licensing Policy & Commercial License Terms

**Copyright (C) 2026 Jonas Höppner. All rights reserved.**  
**Author / Licensor:** Jonas Höppner (ORCID: `0009-0004-4311-7708`)  
**Contact:** `contact@jonashoeppner.com`

This repository (*Blind Discovery of Open Transmission Eigenchannels through Lossy, Partial-Aperture Opaque Media*) is distributed under a **Path B Dual-Licensing Model** designed to keep the exact wave-scattering solvers, model-free spectral and Lie–Trotter Kraus operators, unitary-equivariant neural operators, pretrained weights, and anti-overfitting verification suites permanently open for scientific research, education, and open-source collaboration, while enabling proprietary embedded, OEM, clinical, industrial, and cloud/SaaS integration through a direct commercial license.

---

## 1. Open-Source License Tier (`AGPL-3.0-or-later`)

Unless you have entered into a separate written commercial license agreement with **Jonas Höppner**, all source code (`src/`, `benchmarks/`, `hardware/`, `tests/`, `scripts/`), pretrained neural operator weights (`weights/`), and verification suites in this repository are licensed under the **GNU Affero General Public License, version 3 or (at your option) any later version** (`SPDX-License-Identifier: AGPL-3.0-or-later`). See the full verbatim license text in [`LICENSE`](LICENSE).

### Who can use the `AGPL-3.0-or-later` tier for free?

- **Academic researchers, universities, and public research institutes** reproducing benchmarks, validating transcranial/NDT/optical/RF wave transport, publishing papers, or extending the solvers and operators.
- **Students, educators, independent makers, and open-hardware builders** studying mesoscopic wave scattering, Hankel/Loewner operator theory, Lie–Trotter SPD geometry, or building low-cost acoustic phased arrays.
- **Open-source projects** that distribute their combined or derivative works under compatible `AGPL-3.0-or-later` terms.
- **Internal private evaluation** (running and modifying the software privately inside an organization without conveying copies or offering network interaction to third-party users).

### Key Reciprocity & Patent Protections in AGPL-3.0

1. **Strong Copyleft Distribution (AGPL §§ 4–6):** Any conveyed copy, modified version, or combined work based on this repository must be licensed as a whole under `AGPL-3.0-or-later` with complete Corresponding Source (including trained derivative model weights when distributed as part of a combined work).
2. **Remote Network-Use Reciprocity (AGPL § 13):** If you modify this software and allow third-party users to interact with it remotely over a computer network (including cloud beamforming APIs, hosted NDT analytics platforms, remote clinical treatment-planning services, or SaaS digital-twin portals), you **must** prominently offer all such network users an opportunity to receive the complete Corresponding Source of your modified version at no charge.
3. **Express Patent Grant & Defensive Retaliation (AGPL §§ 8, 10, 11):** Every contributor grants downstream recipients a worldwide, royalty-free license under their essential patent claims covering their contributor version (§ 11). Recipients may not initiate patent infringement litigation alleging that the Program infringes a patent claim (§ 10), and non-compliance automatically terminates license rights including patent grants (§ 8).

---

## 2. Commercial License Tier (Proprietary / Embedded / OEM / SaaS)

If your organization wishes to integrate this codebase or its pretrained weights into a proprietary product, instrument, firmware, or closed-source cloud service in a manner incompatible with `AGPL-3.0-or-later`, you may obtain a **Commercial License** directly from the copyright holder:

- **Medical Ultrasound, Transcranial FUS / LIFU / HIFU & Neuromodulation Devices:** Embed the reflection-only eigenchannel operators (`WM-29`, `WM-16`, `SP-14`, `HY-11`, `WM-24-FA`) or unitary-equivariant neural operators (`NE-11`, `RawRUnitaryEquivariantNetV2`) into closed-source clinical ultrasound consoles, transcranial phased-array beamformers, blood-brain barrier opening systems, or treatment-planning software without disclosing proprietary firmware.
- **Industrial Ultrasonic NDT & FMC/PAUT Instruments:** Integrate blind through-grain / through-barrier open-channel selection and behind-barrier target echo amplification (M4) into commercial phased-array ultrasonic testers for austenitic welds, Ti/Ni aerospace forgings, CFRP composites, additive manufacturing, Li-ion battery cells, ceramic vessels, or concrete infrastructure.
- **Optical & Biophotonic Wavefront-Shaping Systems:** Deploy reflection-matrix eigenchannel discovery in proprietary SLM/DMD microscopy, deep-tissue biophotonics, endoscopic multimode fiber probes, or photonic integrated circuits.
- **RF, Microwave, mmWave, THz, 5G/6G MIMO & RIS Hardware:** Integrate complex $S_{11}(\omega)$ reflection-matrix eigenchannel steering and frequency-agile resonant windowing into proprietary through-wall radar, MIMO transceivers, or Reconfigurable Intelligent Surface controllers.
- **Geophysical, Borehole Seismic & Underwater Sonar Platforms:** Embed single-sided blind penetration operators into closed-source seismic/sonar acquisition consoles or autonomous underwater vehicle (AUV) payloads.
- **Commercial Cloud / SaaS Deployment:** Host modified solvers, digital-twin pipelines, or neural inference endpoints as a closed-source cloud API without triggering AGPL § 13 source-disclosure obligations.

### Requesting a Commercial License

To inquire about commercial licensing, OEM redistribution, embedded firmware rights, or enterprise SaaS terms, contact:

- **Licensor / Copyright Holder:** Jonas Höppner
- **Licensing Inquiries:** `contact@jonashoeppner.com`
- **Please include:** Organization name, target domain and deployment model (embedded instrument / OEM SDK / desktop / SaaS), target components (`src/blind_eigenchannels/`, `weights/`), and approximate deployment scale.

No third party is authorized to grant commercial exceptions or sublicenses to this codebase without written authorization from Jonas Höppner.

---

## 3. Contributions & Dual-Licensing Integrity

To preserve the copyright holder's ability to offer both the `AGPL-3.0-or-later` open-source tier and the Commercial License tier cleanly, external pull requests may require a lightweight Contributor License Agreement (CLA) granting Jonas Höppner copyright assignment or a broad sublicensable license. Until a formal CLA process is published, submitting a patch does not transfer commercial sublicensing rights unless explicitly agreed in writing.

---

## 4. Defensive Prior-Art Notice & Clean-Room Carve-Out

All core physical theorems, blind single-sided reflection-matrix formulations, dual-gated off-frequency backscatter operators (`SP-14`), causal Block-Hankel and Mayo–Antoulas Loewner Gramians (`WM-16`), BCH Lie–Trotter Kraus channel operators (`WM-29`), two-pass confocal-shadow hybrids (`HY-11`), unitary-equivariant neural reflection operators (`NE-11`, `RawRUnitaryEquivariantNetV2`), frequency-agile resonant-window selectors (`WM-24-FA`), behind-barrier echo amplification (M4), and cross-domain generalizations disclosed in [`DEFENSIVE_DISCLOSURE.md`](DEFENSIVE_DISCLOSURE.md) and its compiled companion [`DEFENSIVE_DISCLOSURE.pdf`](DEFENSIVE_DISCLOSURE.pdf) are **dedicated as public enabling prior art and waived under `CC0 1.0 Universal` and alternatively licensed under `CC-BY-4.0` to the fullest extent permitted by law** (including under EU and German statutory copyright frameworks).

Anyone is free to reference, mirror, archive, and quote `DEFENSIVE_DISCLOSURE.md` and `DEFENSIVE_DISCLOSURE.pdf` as non-patent literature prior art under **35 U.S.C. §§ 102/103/112(a)**, **EPC Arts. 54/56/83**, and **PCT Rule 33**, and **independent clean-room reimplementations of the mathematical operators, neural architectures, and physical methods disclosed therein are free of patent claims and `AGPL-3.0-or-later` copyleft obligations**. Copyright and license compliance for the **reference Python/PyTorch source code, pretrained weight binaries (`weights/`), benchmarks, hardware scripts, and verification suites** in this repository remains dual-licensed under [`LICENSE`](LICENSE) (`AGPL-3.0-or-later`) or a separate written commercial license from Jonas Höppner.
