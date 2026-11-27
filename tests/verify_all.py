#!/usr/bin/env python3
"""Comprehensive 8-Gate Verification & Release Audit Suite.

Run from the repository root:
    python tests/verify_all.py

Gates verified:
  1. Theorems 1-3 exact physics verification (`blind_eigenchannels.theory_verify`)
  2. Frozen neural weights (`ne11_2d.npz`, `rawr_v2_3d.pt`) & exact U(N_A) equivariance
  3. 2D benchmark (`benchmarks/run_2d_benchmark.py --quick`) + Phase-Shuffled Null + Control C
  4. Standalone Alchemist Material-Card Bridge (`benchmarks/run_alchemist_materials.py`)
  5. Hardware desk-rig dry-run (`hardware/desk_rig_sweep.py --dry-run`)
  6. Manuscript <-> BibTeX <-> Defensive Disclosure <-> JSON numerical & asset consistency
  7. Legal, licensing, metadata & compiled DEFENSIVE_DISCLOSURE.pdf integrity
  8. Clean-room release staging & anti-leak audit (`scripts/stage_v1_release.py --self-test --strict-placeholders`)
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _random_haar_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 1e-15, np.abs(d), 1.0)
    return (q * ph[None, :]).astype(np.complex128)


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate_1_theorems() -> str:
    """Gate 1: Machine-precision verification of Theorems 1-3."""
    from blind_eigenchannels.theory_verify import run_all_verifications

    res = run_all_verifications()
    t1_full = res["theorem1"]["full_aperture"]
    t1_part = res["theorem1"]["partial_aperture_16el"]
    t2 = res["theorem2"]
    t3 = res["theorem3"]

    full_err = float(t1_full["full_conservation_opnorm_err"])
    sub_err = float(t1_part["partial_ap_conservation_opnorm_err"])
    recip_err = float(t1_part["reciprocity_rel_err"])
    eig_res = abs(float(t1_part["oracle_eigenvector_1_minus_overlap"]))
    cmt_iso = float(t2["thm2a_1port_cmt_isomorphism_max_err_over_C"])
    hankel_ratio = float(t2["thm2c_hankel_corridor_to_pocket_ratio"])
    loewner_err = float(t2["thm2c_loewner_D_invariance_rel_err"])
    vg_sep = float(t2["thm2c_vg_cpa_to_corridor_ratio"])
    lp10_rows = [row for row in t3["thm3a_2x2_sweep"] if abs(float(row["l_p"]) - 10.0) < 1e-9]
    assert lp10_rows, "Missing l_p=10.0 row in Theorem 3 sweep"
    bch_supp = float(lp10_rows[0]["suppression_factor_add_over_lt"])
    bch_3rd = float(t3["thm3b_bch_order3_err"])

    assert full_err < 1e-12, f"Theorem 1 full conservation err too large: {full_err}"
    assert sub_err < 1e-12, f"Theorem 1 partial conservation err too large: {sub_err}"
    assert recip_err < 1e-12, f"Theorem 1 reciprocity err too large: {recip_err}"
    assert eig_res < 1e-12, f"Theorem 1 oracle eigenvector residual too large: {eig_res}"
    assert cmt_iso < 1e-12, f"Theorem 2a 1-port CMT isomorphism err too large: {cmt_iso}"
    assert hankel_ratio > 1e10, f"Theorem 2c Hankel ratio too small: {hankel_ratio}"
    assert loewner_err < 1e-12, f"Theorem 2c Loewner feedthrough err too large: {loewner_err}"
    assert vg_sep > 100.0, f"Theorem 2c virtual-gain separation too small: {vg_sep}"
    assert bch_supp > 100.0, f"Theorem 3 BCH suppression too small: {bch_supp}"
    assert bch_3rd < 1e-8, f"Theorem 3 3rd-order BCH err too large: {bch_3rd}"

    return (
        f"sub_err={sub_err:.2e}, CMT_iso={cmt_iso:.2e}, "
        f"Hankel={hankel_ratio:.2e}, Loewner={loewner_err:.2e}, "
        f"BCH_supp={bch_supp:.1f}x"
    )


def gate_2_weights_and_equivariance() -> str:
    """Gate 2: Frozen weights integrity and exact U(N_A) equivariance for N=12, 16, 32."""
    from blind_eigenchannels.helmholtz_2d import C0_AIR, F0_AIR, LAMBDA0_AIR
    from blind_eigenchannels.neural_operators import (
        extract_ne11_physics_bundle,
        load_ne11_model,
    )

    ne11_path = REPO_ROOT / "weights" / "ne11_2d.npz"
    rawr_path = REPO_ROOT / "weights" / "rawr_v2_3d.pt"
    assert ne11_path.is_file() and ne11_path.stat().st_size > 500, "Missing or empty weights/ne11_2d.npz"
    assert rawr_path.is_file() and rawr_path.stat().st_size > 1000, "Missing or empty weights/rawr_v2_3d.pt"

    net, theta = load_ne11_model(ne11_path)
    assert net.n_params == 178 and theta.size == 178, f"Expected 178 NE-11 params, got {theta.size}"
    assert np.all(np.isfinite(theta)), "Non-finite entries in NE-11 weights"

    rng = np.random.default_rng(20261126)
    freqs = np.linspace(F0_AIR * 0.925, F0_AIR * 1.075, 11)
    idx0 = 5
    h = LAMBDA0_AIR / 16.0

    max_spec_err = 0.0
    max_full_err = 0.0
    for n_a in (12, 16, 32):
        # Generate physically plausible passive reciprocal multi-frequency reflection matrices
        n_modes = n_a + 4
        pole_f = F0_AIR * (1.0 + rng.uniform(-0.08, 0.08, size=n_modes))
        pole_g = F0_AIR * rng.uniform(0.015, 0.06, size=n_modes)
        W = (rng.normal(size=(n_a, n_modes)) + 1j * rng.normal(size=(n_a, n_modes))) / np.sqrt(2.0 * n_modes)
        R_list = []
        for fk in freqs:
            denom = (fk - pole_f) - 1j * pole_g
            Rk = (W * (1.0 / denom)[None, :]) @ W.T
            R_list.append(Rk)
        R_band = np.stack(R_list, axis=0)
        s_max = max(float(np.linalg.svd(Rk, compute_uv=False)[0]) for Rk in R_band)
        R_band = (0.65 / max(s_max, 1e-12)) * R_band

        U = _random_haar_unitary(n_a, rng)
        U_c = U.conj()
        R_rot = np.einsum("ab,kbc,dc->kad", U, R_band, U)  # U R_k U^T

        ny = max(128, (n_a + 4) * 10)
        pkt = {
            "freqs": freqs,
            "idx0": idx0,
            "f0": float(freqs[idx0]),
            "V_A0": None,
            "Phi": None,
            "ny": ny,
            "h": h,
            "c0": C0_AIR,
            "n_A": n_a,
            "transducer_y": None,
        }

        b_orig = extract_ne11_physics_bundle(pkt, R_band, bw_frac=0.15)
        b_rot = extract_ne11_physics_bundle(pkt, R_rot, bw_frac=0.15)

        # (a) End-to-end R -> U R U^T spectral equivariance
        H_orig = net.forward_H(theta, b_orig, use_confocal=False)
        H_rot = net.forward_H(theta, b_rot, use_confocal=False)
        H_exp = U_c @ H_orig @ U_c.conj().T
        spec_err = float(np.linalg.norm(H_rot - H_exp, "fro") / max(np.linalg.norm(H_exp, "fro"), 1e-15))
        max_spec_err = max(max_spec_err, spec_err)
        assert spec_err < 1e-13, f"NE-11 spectral equivariance failed for N={n_a}: {spec_err:.3e}"

        # (b) Full (spectral + confocal) operator equivariance under consistent basis rotation
        b_full_rot = dict(b_orig)
        b_full_rot["base_ops"] = np.einsum("ab,kbc,dc->kad", U_c, b_orig["base_ops"], U_c.conj())
        b_full_rot["Q_spec"] = U_c @ b_orig["Q_spec"]
        b_full_rot["U0_flat"] = b_orig["U0_flat"] @ U_c.T
        H_full_orig = net.forward_H(theta, b_orig, use_confocal=True)
        H_full_rot = net.forward_H(theta, b_full_rot, use_confocal=True)
        H_full_exp = U_c @ H_full_orig @ U_c.conj().T
        full_err = float(np.linalg.norm(H_full_rot - H_full_exp, "fro") / max(np.linalg.norm(H_full_exp, "fro"), 1e-15))
        max_full_err = max(max_full_err, full_err)
        assert full_err < 1e-13, f"NE-11 full equivariance failed for N={n_a}: {full_err:.3e}"

    # Verify rawr_v2_3d.pt SHA-256 matches frozen metadata JSONs
    rawr_sha = hashlib.sha256(rawr_path.read_bytes()).hexdigest()
    expected_prefix = "8b529da9c23559e4"
    assert rawr_sha.startswith(expected_prefix), f"rawr_v2_3d.pt SHA mismatch: {rawr_sha}"

    skull_json = json.loads((REPO_ROOT / "paper" / "data" / "colab_real_skull_results.json").read_text(encoding="utf-8"))
    summary_json = json.loads((REPO_ROOT / "paper" / "data" / "summary_all_benchmarks.json").read_text(encoding="utf-8"))
    assert skull_json["frozen_weights_sha256_prefix"] == expected_prefix
    assert summary_json["track_3_3d_real_human_skull_ct_itrusst"]["frozen_weights_sha256_prefix"] == expected_prefix

    torch_note = "torch=not_installed (binary SHA verified)"
    if importlib.util.find_spec("torch") is not None:
        import torch
        from blind_eigenchannels.neural_operators import RawRUnitaryEquivariantNetV2

        ckpt = torch.load(str(rawr_path), map_location="cpu", weights_only=False)
        model3d = RawRUnitaryEquivariantNetV2()
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model3d.load_state_dict(state)
        model3d.eval()
        n_params_3d = sum(p.numel() for p in model3d.parameters())
        assert n_params_3d == 3921, f"Expected 3921 RawR-v2 params, got {n_params_3d}"
        torch_note = f"torch=verified ({n_params_3d} params)"

    return (
        f"NE-11 N=(12,16,32) spec_eq={max_spec_err:.2e}, full_eq={max_full_err:.2e}; "
        f"rawr_v2 SHA={rawr_sha[:16]} ({torch_note})"
    )


def gate_3_2d_benchmark() -> str:
    """Gate 3: Run benchmarks/run_2d_benchmark.py --quick and verify WM-29, NE-11, Null & Control C."""
    script = REPO_ROOT / "benchmarks" / "run_2d_benchmark.py"
    with tempfile.TemporaryDirectory(prefix="verify_2d_") as tmp:
        out_json = Path(tmp) / "bench_2d.json"
        proc = subprocess.run(
            [sys.executable, "-B", str(script), "--quick", "--out", str(out_json)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"run_2d_benchmark.py failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        data = json.loads(out_json.read_text(encoding="utf-8"))

    assert data["control_c_pass"] is True, "Control C matched-absorber observability gate failed"
    parts = []
    for suite, seeds in data["cases"].items():
        for seed, row in seeds.items():
            m = row["methods"]
            minr = float(m["Naive_MinR"]["pct_oracle"])
            wm29 = float(m["WM29"]["pct_oracle"])
            wm29_shuf = float(m["WM29"]["shuf_pct_oracle"])
            ne11 = float(m["NE11"]["pct_oracle"])
            ne11_shuf = float(m["NE11"]["shuf_pct_oracle"])

            assert m["WM29"]["observable"] is True and m["NE11"]["observable"] is True
            assert wm29 > minr, f"{suite} s={seed}: WM-29 ({wm29}%) did not beat Min-R ({minr}%)"
            assert ne11 > minr, f"{suite} s={seed}: NE-11 ({ne11}%) did not beat Min-R ({minr}%)"
            assert wm29 > wm29_shuf, f"{suite} s={seed}: WM-29 ({wm29}%) failed Phase-Shuffled Null ({wm29_shuf}%)"
            assert ne11 > ne11_shuf, f"{suite} s={seed}: NE-11 ({ne11}%) failed Phase-Shuffled Null ({ne11_shuf}%)"
            parts.append(f"{suite}(s={seed}): MinR={minr:.1f}% < WM29={wm29:.1f}%, NE11={ne11:.1f}%")

    return "; ".join(parts) + "; Control_C=PASS"


def gate_4_alchemist_standalone() -> str:
    """Gate 4: Verify standalone Alchemist Material-Card Bridge embedded constants match JSON."""
    mod = _load_module_from_path("run_alchemist_materials", REPO_ROOT / "benchmarks" / "run_alchemist_materials.py")
    embedded = mod.EMBEDDED_MATERIAL_CARDS
    required_keys = {"water", "oak_wood", "pla_fdm", "stoneware_handmade", "stainless_304", "mug_meta"}
    assert required_keys.issubset(embedded.keys()), f"Missing embedded keys: {required_keys - set(embedded.keys())}"

    # Force standalone fallback by temporarily pointing REPO_ROOT at an isolated empty directory
    orig_root = mod.REPO_ROOT
    try:
        with tempfile.TemporaryDirectory(prefix="standalone_cards_") as tmp:
            mod.REPO_ROOT = Path(tmp) / "isolated_repo"
            mod.REPO_ROOT.mkdir(parents=True, exist_ok=True)
            cards, source = mod.load_material_cards()
    finally:
        mod.REPO_ROOT = orig_root

    assert source == "embedded_standalone_cards", f"Expected embedded fallback, got {source}"
    assert cards is embedded, "Fallback did not return EMBEDDED_MATERIAL_CARDS"

    ref = json.loads((REPO_ROOT / "paper" / "data" / "alchemist_materials_results.json").read_text(encoding="utf-8"))
    mats = ref["materials"]
    imp = ref["airborne_vs_coupled_impedance_audit"]

    # Water couplant
    assert abs(cards["water"]["reference_state"]["rho0_kg_m3"] - imp["water_gel_couplant"]["rho_kg_m3"]) < 1e-6
    c_w = np.sqrt(cards["water"]["reference_state"]["K_Pa"] / cards["water"]["reference_state"]["rho0_kg_m3"])
    assert abs(c_w - imp["water_gel_couplant"]["c_P_m_s"]) < 0.1

    # Oak wood
    oak_c = mats["oak_wood"]["card_params"]
    assert abs(cards["oak_wood"]["reference_state"]["rho0_kg_m3"] - oak_c["rho0"]) < 1e-6
    assert abs(cards["oak_wood"]["elasticity_eos"]["E_L_GPa"] - oak_c["E_L_GPa"]) < 1e-6
    assert abs(cards["oak_wood"]["elasticity_eos"]["E_R_GPa"] - oak_c["E_R_GPa"]) < 1e-6
    assert abs(cards["oak_wood"]["fracture_acoustics"]["internal_friction_Q_inv_solid"] - oak_c["Q_inv"]) < 1e-6

    # PLA-FDM
    pla_c = mats["pla_fdm"]["card_params"]
    assert abs(cards["pla_fdm"]["reference_state"]["rho0_kg_m3"] - pla_c["rho0"]) < 1e-6
    assert abs(cards["pla_fdm"]["reference_state"]["K_Pa"] / 1e9 - pla_c["K_GPa"]) < 1e-2
    assert abs(cards["pla_fdm"]["reference_state"]["G_Pa"] / 1e9 - pla_c["G_GPa"]) < 1e-2
    assert abs(cards["pla_fdm"]["anisotropy"]["z_to_xy_strength_ratio"] - pla_c["z_to_xy_ratio"]) < 1e-6
    assert abs(cards["pla_fdm"]["fracture_acoustics"]["internal_friction_Q_inv_solid"] - pla_c["Q_inv"]) < 1e-6

    # Stoneware coffee mug
    mug_c = mats["ceramic_coffee_mug"]["card_params"]
    assert abs(cards["stoneware_handmade"]["reference_state"]["rho0_kg_m3"] - mug_c["rho0"]) < 1e-6
    assert abs(cards["stoneware_handmade"]["reference_state"]["K_Pa"] / 1e9 - mug_c["K_GPa"]) < 1e-2
    assert abs(cards["stoneware_handmade"]["reference_state"]["G_Pa"] / 1e9 - mug_c["G_GPa"]) < 1e-2
    assert abs(cards["mug_meta"]["dimensions"]["d"] - mug_c["captured_mug_d_mm"]) < 1e-6
    assert abs(cards["mug_meta"]["dimensions"]["t"] - mug_c["captured_mug_t_mm"]) < 1e-6

    # Stainless 304 steel weld
    ss_c = mats["stainless_304"]["card_params"]
    ss_cij = cards["stainless_304"]["elasticity_eos"]["cubic_Cij_alpha_GPa"]
    assert abs(cards["stainless_304"]["reference_state"]["rho0_kg_m3"] - ss_c["rho0"]) < 1e-6
    assert abs(ss_cij["C11"] - ss_c["C11_GPa"]) < 1e-6
    assert abs(ss_cij["C12"] - ss_c["C12_GPa"]) < 1e-6
    assert abs(ss_cij["C44"] - ss_c["C44_GPa"]) < 1e-6
    assert abs(ss_cij["zener_A"] - ss_c["zener_A"]) < 1e-3

    return "standalone fallback verified; all 5 material cards + mug geometry match alchemist_materials_results.json"


def gate_5_hardware_dry_run() -> str:
    """Gate 5: Run hardware/desk_rig_sweep.py --dry-run and assert reciprocity + pocket dodging."""
    script = REPO_ROOT / "hardware" / "desk_rig_sweep.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"desk_rig_sweep.py --dry-run failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    out = proc.stdout

    m_recip = re.search(r"recip_err=([0-9eE.+\-]+)", out)
    m_obs = re.search(r"observable=(True|False)", out)
    m_pkt = re.search(r"Min-R=([0-9.]+)%\s*->\s*WM-29=([0-9.]+)%", out)
    assert m_recip and m_obs and m_pkt, f"Unexpected desk_rig_sweep output:\n{out}"

    recip_err = float(m_recip.group(1))
    obs = m_obs.group(1) == "True"
    minr_pct = float(m_pkt.group(1))
    wm29_pct = float(m_pkt.group(2))

    assert obs is True, "Desk rig dry-run flagged observable=False"
    assert recip_err < 1e-12, f"Desk rig reciprocity error too high: {recip_err:.3e}"
    assert minr_pct > 95.0, f"Expected Min-R pocket trapping > 95%, got {minr_pct:.1f}%"
    assert wm29_pct < 5.0, f"Expected WM-29 pocket dodging < 5%, got {wm29_pct:.1f}%"

    return f"rc=0, recip={recip_err:.2e}, pocket_energy: Min-R={minr_pct:.1f}% -> WM-29={wm29_pct:.1f}%"


def gate_6_manuscript_bib_json_consistency() -> str:
    """Gate 6: Audit Manuscript <-> BibTeX <-> Defensive Disclosure <-> README <-> JSON consistency."""
    tex_path = REPO_ROOT / "paper" / "manuscript.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"
    disc_path = REPO_ROOT / "DEFENSIVE_DISCLOSURE.md"
    readme_path = REPO_ROOT / "README.md"

    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    disc = disc_path.read_text(encoding="utf-8")
    readme = readme_path.read_text(encoding="utf-8")

    # 1. Verify every \includegraphics resolves to a valid non-empty PNG in paper/figures/
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(imgs) >= 7, f"Expected >= 7 figures in manuscript.tex, found {len(imgs)}"
    for rel in imgs:
        p = (REPO_ROOT / "paper" / rel).resolve()
        assert p.is_file(), f"Missing figure referenced by manuscript.tex: {rel}"
        assert p.parent == (REPO_ROOT / "paper" / "figures").resolve(), f"Figure not in paper/figures/: {rel}"
        raw = p.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) > 10_000, f"Invalid or tiny PNG: {rel}"

    # 2. Verify every \cite key exists in references.bib, zero duplicates, balanced braces, valid DOI/arXiv
    cites: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            if k.strip():
                cites.add(k.strip())
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib)
    assert len(bib_keys) == len(set(bib_keys)), "Duplicate BibTeX entry keys found"
    missing_cites = sorted(cites - set(bib_keys))
    assert not missing_cites, f"Undefined citation keys in manuscript.tex: {missing_cites}"
    assert bib.count("{") == bib.count("}"), f"Unbalanced braces in references.bib ({bib.count('{')} vs {bib.count('}')})"

    entries = re.split(r"(?m)^@\w+\{", bib)[1:]
    assert len(entries) == len(bib_keys)
    doi_re = re.compile(r"doi\s*=\s*\{10\.\d{4,9}/[^\s{}]+\}")
    arxiv_re = re.compile(r"eprint\s*=\s*\{\d{4}\.\d{4,5}\}")
    for key, body in zip(bib_keys, entries):
        assert doi_re.search(body) or arxiv_re.search(body), f"BibTeX entry '{key}' missing valid DOI or arXiv eprint"

    # 3. Cross-check JSON headline numbers against manuscript.tex, DEFENSIVE_DISCLOSURE.md, and README.md
    summary = json.loads((REPO_ROOT / "paper" / "data" / "summary_all_benchmarks.json").read_text(encoding="utf-8"))
    alch = json.loads((REPO_ROOT / "paper" / "data" / "alchemist_materials_results.json").read_text(encoding="utf-8"))
    skull = json.loads((REPO_ROOT / "paper" / "data" / "colab_real_skull_results.json").read_text(encoding="utf-8"))
    m1m2 = json.loads((REPO_ROOT / "paper" / "data" / "m1_m2_summary.json").read_text(encoding="utf-8"))

    # Verify all four data JSONs are internally consistent
    t1 = summary["track_1_2d_verified_leaderboard"]
    t2 = summary["track_2_3d_variable_density_sls"]
    t3 = summary["track_3_3d_real_human_skull_ct_itrusst"]
    t4 = summary["track_4_2d_coupled_elastic_ps"]
    t5 = summary["track_5_alchemist_3d_materials_bridge"]

    def _f1(val: float) -> str:
        return str(Decimal(f"{val:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

    def _f2(val: float) -> str:
        return str(Decimal(f"{val:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    # Verify M1/M2 conservation & trap numbers
    assert abs(m1m2["M2_TrapA"]["minR"]["a_slab"] - 0.958) < 0.002
    assert abs(m1m2["M2_TrapB"]["minR"]["l_total"] - 0.630) < 0.002

    # Compute exact 4-material means from Track 5 summary
    mat_list = list(t5["materials_summary"].values())
    wm29_4mat_mean = sum(m["methods"]["WM29_LieTrotter"]["pct_oracle"] for m in mat_list) / len(mat_list)
    ne11_4mat_mean = sum(m["methods"]["NE11_PureMLP_ZFP"]["pct_oracle"] for m in mat_list) / len(mat_list)

    # Check key headline percentages appear consistently across all 3 documents
    doc_triples: list[tuple[str, float, list[tuple[str, str]]]] = [
        ("2D Held-Out WM-29 mean", t1["WM29_LieTrotter"]["heldout_25db_15bw_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D Held-Out WM-29 worst", t1["WM29_LieTrotter"]["heldout_25db_15bw_worst_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D Held-Out NE-11 mean", t1["NE11_PureMLP_ZFP"]["heldout_25db_15bw_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D OOD WM-29 mean", t1["WM29_LieTrotter"]["ood_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D OOD NE-11 mean", t1["NE11_PureMLP_ZFP"]["ood_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("3D Held-Out Random", t2["verification"]["heldout_4x4_sim2real"]["random_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("3D Held-Out RawR-v2 FA", t2["verification"]["heldout_4x4_sim2real"]["fa_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("3D OOD Skull RawR-v2 FA", t2["verification"]["ood_skull_4x4_sim2real"]["fa_mean_pct"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Real Skull Conformal 4x4 WM24-FA", t3["aggregates"]["conformal_4x4"]["wm24_fa_mean"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Real Skull Conformal 4x4 RawR-v2 CW", t3["aggregates"]["conformal_4x4"]["rawr_v2_cw_mean"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Real Skull 8x8 WM24-FA", t3["aggregates"]["zero_shot_8x8_64port"]["wm24_fa_mean"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Real Skull 8x8 RawR-v2 FA", t3["aggregates"]["zero_shot_8x8_64port"]["rawr_v2_fa_mean"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D Elastic E2 shear frac", 100.0 * t4["regime_E2_shear_energy_frac"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D Elastic E2 NE-11 mean", t4["regime_E2_aggregate_3seed_25db"]["NE11_Neural"]["mean_pct_oracle"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("2D Elastic E2 WM-29 mean", t4["regime_E2_aggregate_3seed_25db"]["WM29_LieTrotter"]["mean_pct_oracle"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Alchemist PLA shear frac", 100.0 * alch["materials"]["pla_fdm"]["physics_gates"]["shear_energy_frac_mean"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc)]),
        ("Alchemist Mug NE-11", alch["materials"]["ceramic_coffee_mug"]["methods"]["NE11_PureMLP_ZFP"]["pct_oracle"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Alchemist SS304 WM-29", alch["materials"]["stainless_304"]["methods"]["WM29_LieTrotter"]["pct_oracle"],
         [("manuscript.tex", tex), ("DEFENSIVE_DISCLOSURE.md", disc), ("README.md", readme)]),
        ("Alchemist 4-Mat Mean WM-29", wm29_4mat_mean,
         [("manuscript.tex", tex), ("README.md", readme)]),
        ("Alchemist 4-Mat Mean NE-11", ne11_4mat_mean,
         [("manuscript.tex", tex), ("README.md", readme)]),
    ]
    for label, val, docs in doc_triples:
        s1, s2 = _f1(float(val)), _f2(float(val))
        for dname, content in docs:
            assert (s1 in content) or (s2 in content), (
                f"Numerical mismatch for {label}: expected '{s1}' or '{s2}' in {dname}"
            )

    # Verify cross-JSON agreement between colab_real_skull_results.json and summary_all_benchmarks.json
    assert abs(skull["aggregates"]["conformal_4x4"]["wm24_fa_mean"] - t3["aggregates"]["conformal_4x4"]["wm24_fa_mean"]) < 1e-6
    assert abs(skull["aggregates"]["zero_shot_8x8_64port"]["rawr_v2_fa_mean"] - t3["aggregates"]["zero_shot_8x8_64port"]["rawr_v2_fa_mean"]) < 1e-6
    assert abs(
        alch["materials"]["ceramic_coffee_mug"]["m4_spoon_target_echo"]["NE11_PureMLP_ZFP"]["gain_vs_minr_x"]
        - t5["materials_summary"]["ceramic_coffee_mug"]["m4_spoon_target_echo"]["NE11_PureMLP_ZFP"]["gain_vs_minr_x"]
    ) < 1e-6

    # Ensure zero stale nonexistent file references in docs
    assert "LICENSE-DOCS" not in readme, "Stale nonexistent LICENSE-DOCS reference in README.md"
    assert "colab_3d_realistic_results.json" not in disc, "Nonexistent colab_3d_realistic_results.json reference in DEFENSIVE_DISCLOSURE.md"
    assert "theory_foundations.py" not in tex, "Stale theory_foundations.py reference in manuscript.tex"

    return (
        f"{len(imgs)} PNG figures valid; {len(cites)}/{len(bib_keys)} citations matched "
        f"(0 undefined, balanced braces, valid DOIs/arXiv); {len(doc_triples)} headline metrics cross-checked"
    )


def gate_7_legal_and_pdf() -> str:
    """Gate 7: Verify DEFENSIVE_DISCLOSURE.pdf, AGPL-3.0 LICENSE, metadata, CC0/CC-BY carve-out & 20 clauses."""
    pdf_path = REPO_ROOT / "DEFENSIVE_DISCLOSURE.pdf"
    lic_path = REPO_ROOT / "LICENSE"
    comm_path = REPO_ROOT / "LICENSE-COMMERCIAL.md"
    tp_path = REPO_ROOT / "THIRD_PARTY_LICENSES.md"
    cff_path = REPO_ROOT / "CITATION.cff"
    disc_path = REPO_ROOT / "DEFENSIVE_DISCLOSURE.md"
    tex_path = REPO_ROOT / "paper" / "manuscript.tex"

    assert pdf_path.is_file(), "Missing DEFENSIVE_DISCLOSURE.pdf"
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-"), "DEFENSIVE_DISCLOSURE.pdf does not start with %PDF-"
    assert len(pdf_bytes) > 100_000, f"DEFENSIVE_DISCLOSURE.pdf unexpectedly small ({len(pdf_bytes)} bytes)"

    lic = lic_path.read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in lic
    assert "Version 3, 19 November 2007" in lic
    assert len(lic) > 30_000, "LICENSE appears truncated"

    comm = comm_path.read_text(encoding="utf-8")
    tp = tp_path.read_text(encoding="utf-8")
    cff = cff_path.read_text(encoding="utf-8")
    disc = disc_path.read_text(encoding="utf-8")
    tex = tex_path.read_text(encoding="utf-8")

    # Metadata consistency across repository
    orcid = "0009-0004-4311-7708"
    email = "contact@jonashoeppner.com"
    date_str = "2026-11-27"
    for fname, content in (
        ("CITATION.cff", cff),
        ("DEFENSIVE_DISCLOSURE.md", disc),
        ("LICENSE-COMMERCIAL.md", comm),
    ):
        assert "Jonas" in content and "Höppner" in content, f"Author name missing in {fname}"
        assert orcid in content, f"ORCID missing in {fname}"
        assert email in content, f"Contact email missing in {fname}"
    assert date_str in cff and date_str in disc, f"Publication date {date_str} missing in CITATION.cff / DEFENSIVE_DISCLOSURE.md"
    assert ("Höppner" in tex or r"H{\"o}ppner" in tex) and orcid in tex and email in tex
    assert "AGPL-3.0-or-later" in cff and "AGPL-3.0-or-later" in comm and "AGPL-3.0-or-later" in tp

    # CC0 1.0 / CC-BY-4.0 defensive prior-art carve-out
    for fname, content in (("DEFENSIVE_DISCLOSURE.md", disc), ("LICENSE-COMMERCIAL.md", comm)):
        assert "CC0 1.0" in content and "CC-BY-4.0" in content, f"CC0 1.0 / CC-BY-4.0 carve-out missing in {fname}"

    # Verify all 20 numbered defensive clauses in Section 9 of DEFENSIVE_DISCLOSURE.md
    sec9_idx = disc.find("## Section 9:")
    assert sec9_idx != -1, "Section 9 missing in DEFENSIVE_DISCLOSURE.md"
    sec9 = disc[sec9_idx:]
    found_clauses = [int(m.group(1)) for m in re.finditer(r"(?m)^(\d+)\.\s+\*\*", sec9)]
    assert found_clauses == list(range(1, 21)), f"Expected clauses 1..20, found {found_clauses}"

    return (
        f"PDF={len(pdf_bytes):,}B (%PDF-), AGPL-3.0 verbatim ({len(lic):,} chars), "
        f"metadata consistent (ORCID {orcid}, {date_str}), CC0/CC-BY carve-out + 20/20 clauses verified"
    )


def gate_8_clean_room_release() -> str:
    """Gate 8: Run scripts/stage_v1_release.py --self-test --strict-placeholders and assert 0 leaks."""
    script = REPO_ROOT / "scripts" / "stage_v1_release.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--self-test", "--strict-placeholders"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, f"stage_v1_release.py failed (rc={proc.returncode}):\n{out}"
    assert "[PASS]" in out, f"Missing [PASS] marker in stage_v1_release.py output:\n{out}"

    zero_checks = [
        "Missing required entries",
        "Excluded path leaks",
        "Forbidden word hits",
        "Local user path leaks",
        "Secret pattern hits",
        "Oversize files (>50 MB)",
        "Broken relative MD links",
        "Author placeholders",
    ]
    for label in zero_checks:
        m = re.search(rf"{re.escape(label)}\s*:\s*(\d+)", out)
        assert m is not None and int(m.group(1)) == 0, f"Expected '{label}: 0', output:\n{out}"

    m_staged = re.search(r"Staged files\s*:\s*(\d+)", out)
    n_staged = int(m_staged.group(1)) if m_staged else -1
    return f"[PASS] {n_staged} staged files, 0 leaks, 0 local paths, 0 secrets, 0 broken links, 0 placeholders"


def main() -> int:
    gates: list[tuple[str, Callable[[], str]]] = [
        ("Gate 1 — Theorems 1-3 (theory_verify)", gate_1_theorems),
        ("Gate 2 — Frozen Weights & Exact U(N_A) Equivariance", gate_2_weights_and_equivariance),
        ("Gate 3 — 2D Benchmark, Phase-Shuffled Null & Control C", gate_3_2d_benchmark),
        ("Gate 4 — Standalone Alchemist Material-Card Bridge", gate_4_alchemist_standalone),
        ("Gate 5 — Hardware Desk Rig Dry-Run", gate_5_hardware_dry_run),
        ("Gate 6 — Manuscript <-> BibTeX <-> Disclosure <-> JSON Audit", gate_6_manuscript_bib_json_consistency),
        ("Gate 7 — Legal, Licensing, Metadata & PDF Integrity", gate_7_legal_and_pdf),
        ("Gate 8 — Clean-Room Release & Anti-Leak Gate", gate_8_clean_room_release),
    ]

    t_all = time.perf_counter()
    passed = 0
    print("=" * 78)
    print("Blind Discovery of Open Transmission Eigenchannels — 8-Gate Release Audit")
    print("=" * 78)
    for title, fn in gates:
        t0 = time.perf_counter()
        try:
            detail = fn()
            dt = time.perf_counter() - t0
            passed += 1
            print(f"[PASS] {title} ({dt:.2f}s)")
            print(f"       {detail}")
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"[FAIL] {title} ({dt:.2f}s)")
            print(f"       {type(exc).__name__}: {exc}")

    print("=" * 78)
    print(f"Summary: {passed}/{len(gates)} gates passed in {time.perf_counter() - t_all:.2f}s.")
    return 0 if passed == len(gates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
