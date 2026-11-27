"""Standalone 2D Held-Out (Seeds 301-304) + OOD Fortress (Seeds 601-603) + Control C Benchmark.

Reproduces the anti-overfitting locked held-out and zero-shot OOD evaluations for:
  Naive Min-R, SP-14, WM-16, WM-29, HY-11, and NE-11 (178-param Pure MLP),
including 100x amplitude-preserving Phase-Shuffled Null controls and Control C observability gate.

Usage:
  python benchmarks/run_2d_benchmark.py --quick   # Fast CI smoke test (1 seed, subset of suites)
  python benchmarks/run_2d_benchmark.py           # Full locked held-out + OOD fortress
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blind_eigenchannels.helmholtz_2d import (
    C0_AIR,
    F0_AIR,
    LAMBDA0_AIR,
    add_side_pml_absorption,
    channel_energy_budget,
    corrupt_reflection_band,
    make_rod_forest,
    make_transducer_subspace,
    neumann_modes,
    solve_scattering,
)
from blind_eigenchannels.operators import (
    hy11_fused_two_pass,
    min_r,
    oracle_channel,
    phase_shuffled_null,
    sp14_dual_gated_bh,
    wm16_zero_grid_bl,
    wm29_lie_trotter,
)
from blind_eigenchannels.neural_operators import ne11_pure_mlp_selector


def _add_random_pocket(
    n_sq: np.ndarray,
    rng: np.random.Generator,
    x_bounds: tuple[int, int],
    y_bounds: tuple[int, int],
    rx_range: tuple[float, float],
    ry_range: tuple[float, float],
    back_thick: int,
) -> tuple[int, int, int, int]:
    nx, ny = n_sq.shape
    rx = float(rng.uniform(*rx_range))
    ry = float(rng.uniform(*ry_range))
    cx = float(rng.uniform(x_bounds[0] + rx, x_bounds[1] - rx - back_thick))
    cy = float(rng.uniform(y_bounds[0] + ry, y_bounds[1] - ry))
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
    ell = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    n_sq += 1j * float(rng.uniform(0.50, 0.78)) * (np.clip(1.0 - ell, 0.0, 1.0) ** 1.5)
    bw_x0 = int(round(cx + 0.75 * rx))
    bw_x1 = min(nx - 10, bw_x0 + back_thick)
    back_wall = (xx >= bw_x0) & (xx <= bw_x1) & (np.abs(yy - cy) <= ry + 2.5)
    n_sq[back_wall] = -2.5 + 1j * 0.20
    return (int(cx - rx), bw_x1, int(cy - ry - 3), int(cy + ry + 3))


def build_h1_offcenter_pocket(seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed * 19 + 5)
    h = LAMBDA0_AIR / 16.0
    nx, ny = 164, 128
    y_bounds = (7, 70) if (seed % 2 == 0) else (58, ny - 7)
    n_sq_p = np.ones((nx, ny), dtype=np.complex128)
    box = _add_random_pocket(n_sq_p, rng, (36, 114), y_bounds, (13.5, 19.0), (17.0, 25.0), 11)
    rods, sm = make_rod_forest(nx, ny, h, 34, 138, 0, 55, 3.4, 1.6, 0.012, seed=seed, exclude_boxes=[box])
    mask_p = np.abs(n_sq_p - 1.0) > 1e-6
    rods[mask_p] = n_sq_p[mask_p]
    return rods, sm, h


def build_h2_two_pockets(seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed * 37 + 13)
    h = LAMBDA0_AIR / 16.0
    nx, ny = 164, 128
    n_sq_p = np.ones((nx, ny), dtype=np.complex128)
    b1 = _add_random_pocket(n_sq_p, rng, (36, 104), (5, 60), (12.5, 16.0), (13.5, 17.0), 10)
    b2 = _add_random_pocket(n_sq_p, rng, (40, 110), (68, ny - 5), (12.5, 16.0), (13.5, 17.0), 10)
    rods, sm = make_rod_forest(nx, ny, h, 34, 138, 0, 48, 3.2, 1.6, 0.010, seed=seed, exclude_boxes=[b1, b2])
    mask_p = np.abs(n_sq_p - 1.0) > 1e-6
    rods[mask_p] = n_sq_p[mask_p]
    return rods, sm, h


def build_h4_uniform(seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    h = LAMBDA0_AIR / 16.0
    nx, ny = 164, 128
    return make_rod_forest(nx, ny, h, 34, 138, 0, 70, 3.4, 1.8, 0.025, seed=seed)


def build_h5b_deskrig(seed: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    rng = np.random.default_rng(seed * 47 + 23)
    h = LAMBDA0_AIR / 14.0
    nx, ny, pml_cells = 152, 280, 42
    n_sq_p = np.ones((nx, ny), dtype=np.complex128)
    y_b = (98, 147) if (seed % 2 == 0) else (133, 182)
    box = _add_random_pocket(n_sq_p, rng, (38, 102), y_b, (12.8, 16.3), (14.0, 18.7), 11)
    n_sq, sm = make_rod_forest(nx, ny, h, 36, 120, pml_cells, 95, 3.25, 1.7, 0.020, seed=seed, exclude_boxes=[box])
    mask_p = np.abs(n_sq_p - 1.0) > 1e-6
    n_sq[mask_p] = n_sq_p[mask_p]
    return n_sq, sm, h, pml_cells


def build_ood1_curved_skull(seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed * 53 + 11)
    h = LAMBDA0_AIR / 16.0
    nx, ny = 164, 128
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64))
    y_norm = (yy - 0.5 * ny) / (0.5 * ny)
    curve_amp = float(rng.uniform(10.0, 16.0))
    tilt = float(rng.uniform(-4.0, 4.0))
    x_mid = 82.0 + curve_amp * (y_norm ** 2 - 0.35) + tilt * y_norm
    thick_mod = 1.0 + 0.14 * np.sin(2.0 * np.pi * y_norm + float(rng.uniform(0, 6.28)))
    d_outer = 11.0 * thick_mod
    d_diploe = 26.0 * (1.0 + 0.12 * np.cos(1.7 * np.pi * y_norm + float(rng.uniform(0, 6.28))))
    d_inner = 10.0 * thick_mod
    outer_bone = (xx >= x_mid - 0.5 * d_diploe - d_outer) & (xx < x_mid - 0.5 * d_diploe)
    diploe = (xx >= x_mid - 0.5 * d_diploe) & (xx < x_mid + 0.5 * d_diploe)
    inner_bone = (xx >= x_mid + 0.5 * d_diploe) & (xx <= x_mid + 0.5 * d_diploe + d_inner)
    slab_mask = outer_bone | diploe | inner_bone

    n_sq = np.ones((nx, ny), dtype=np.complex128)
    bone_re = float(rng.uniform(2.2, 2.7))
    n_sq[outer_bone] = bone_re + 1j * 0.015
    n_sq[inner_bone] = (bone_re - 0.15) + 1j * 0.015

    disorder = np.zeros((nx, ny), dtype=np.float64)
    for _ in range(28):
        disorder += np.cos(rng.uniform(0.12, 0.42) * xx + rng.uniform(0.12, 0.42) * yy + rng.uniform(0, 6.28))
    disorder /= max(float(np.std(disorder)), 1e-6)
    n_sq[diploe] = np.clip(1.65 + 0.48 * disorder, 0.75, 2.85)[diploe] + 1j * np.clip(0.022 + 0.012 * np.maximum(disorder, 0.0), 0.010, 0.065)[diploe]

    cy_p = float(rng.uniform(24.0, 56.0)) if (seed % 2 == 0) else float(rng.uniform(72.0, ny - 24.0))
    y_norm_p = (cy_p - 0.5 * ny) / (0.5 * ny)
    cx_p = 82.0 + curve_amp * (y_norm_p ** 2 - 0.35) + tilt * y_norm_p - 2.0
    rx_p, ry_p = float(rng.uniform(14.0, 18.0)), float(rng.uniform(18.0, 24.0))
    ell = ((xx - cx_p) / rx_p) ** 2 + ((yy - cy_p) / ry_p) ** 2
    n_sq += 1j * float(rng.uniform(0.55, 0.80)) * (np.clip(1.0 - ell, 0.0, 1.0) ** 1.4)
    sinus_back = (xx >= cx_p + 0.6 * rx_p) & (xx <= cx_p + 0.6 * rx_p + 10.0) & (np.abs(yy - cy_p) <= ry_p + 2.0)
    n_sq[sinus_back] = -2.4 + 1j * 0.18
    slab_mask |= (ell < 1.0) | sinus_back
    return n_sq, slab_mask, h


def build_control_c() -> tuple[np.ndarray, np.ndarray, float]:
    h = LAMBDA0_AIR / 16.0
    nx, ny = 164, 128
    n_sq = np.ones((nx, ny), dtype=np.complex128)
    sm = np.zeros((nx, ny), dtype=bool)
    sm[34:138, :] = True
    n_sq[34:138, :] += 1j * 0.9 * (np.linspace(0.0, 1.0, 104) ** 2)[:, None]
    return n_sq, sm, h


def simulate_blind_case(
    n_sq: np.ndarray,
    slab_mask: np.ndarray,
    h: float,
    pml_cells: int = 0,
    partial_aperture: bool = False,
    n_freqs: int = 15,
) -> tuple[dict, object]:
    freqs = np.linspace(F0_AIR * 0.925, F0_AIR * 1.075, n_freqs)
    idx0 = n_freqs // 2
    nx, ny = n_sq.shape
    Phi, lam = neumann_modes(ny)

    k0_ref = 2.0 * np.pi * freqs[idx0] / C0_AIR
    k_sq0 = (k0_ref ** 2) * n_sq
    side_mask = np.zeros_like(slab_mask)
    if pml_cells > 0:
        k_sq0, side_mask = add_side_pml_absorption(k_sq0, k0_ref, pml_cells=pml_cells, sigma_max_factor=0.30)
    res0 = solve_scattering(k_sq0, freqs[idx0], C0_AIR, h, slab_mask=slab_mask, side_pml_mask=side_mask, Phi=Phi, lam=lam)

    if partial_aperture:
        cy = 0.5 * ny * h
        _, centers_y = make_transducer_subspace(
            Phi, res0.prop_indices, ny, h, n_transducers=16,
            aperture_y_min=cy - 2.6 * LAMBDA0_AIR, aperture_y_max=cy + 2.6 * LAMBDA0_AIR,
        )
        y = (np.arange(ny, dtype=np.float64) + 0.5) * h
        G = np.exp(-0.5 * ((y[:, None] - centers_y[None, :]) / (1.2 * h)) ** 2)
        G /= np.linalg.norm(G, axis=0, keepdims=True)
        Phi_p0 = Phi[:, res0.prop_indices]
        _, s0, vh0 = np.linalg.svd(Phi_p0.T @ G, full_matrices=False)
        keep = s0 > 1e-3 * s0[0]
        W_port = G @ (vh0[keep].conj().T / s0[keep][None, :])
        V_A0 = (Phi_p0.T @ W_port).astype(np.complex128)
        n_A = W_port.shape[1]
        transducer_y = centers_y
    else:
        W_port, V_A0, transducer_y = None, None, None
        n_A = res0.n_prop

    R_band = []
    for k, f in enumerate(freqs):
        if k == idx0:
            res = res0
        else:
            k0 = 2.0 * np.pi * f / C0_AIR
            k_sq = (k0 ** 2) * n_sq
            sm = side_mask
            if pml_cells > 0:
                k_sq, sm = add_side_pml_absorption(k_sq, k0, pml_cells=pml_cells, sigma_max_factor=0.30)
            res = solve_scattering(k_sq, f, C0_AIR, h, slab_mask=slab_mask, side_pml_mask=sm, Phi=Phi, lam=lam)
        if partial_aperture:
            assert W_port is not None
            V_k = (Phi[:, res.prop_indices].T @ W_port).astype(np.complex128)
            R_band.append(V_k.conj().T @ res.R @ V_k)
        else:
            n_c = min(n_A, res.n_prop)
            Rk = np.zeros((n_A, n_A), dtype=np.complex128)
            Rk[:n_c, :n_c] = res.R[:n_c, :n_c]
            R_band.append(Rk)

    blind_packet = {
        "freqs": freqs,
        "idx0": idx0,
        "f0": float(freqs[idx0]),
        "R_band": np.stack(R_band, axis=0),
        "V_A0": V_A0,
        "Phi": Phi,
        "ny": ny,
        "h": h,
        "n_A": n_A,
        "transducer_y": transducer_y,
        "bw_frac": 0.15,
    }
    return blind_packet, res0


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone 2D Held-Out & OOD Blind Eigenchannel Benchmark")
    ap.add_argument("--quick", action="store_true", help="Fast CI smoke test (1 seed, 2 suites + Control C)")
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.quick:
        cases = [
            ("H1_OffCenterPocket", 301, build_h1_offcenter_pocket(301), 0, False),
            ("OOD1_CurvedSkull", 601, build_ood1_curved_skull(601), 0, False),
        ]
        n_freqs = 11
        n_shuf = 40
    else:
        cases = []
        for s in [301, 302, 303, 304]:
            cases.append(("H1_OffCenterPocket", s, build_h1_offcenter_pocket(s), 0, False))
            cases.append(("H2_TwoPockets", s, build_h2_two_pockets(s), 0, False))
            cases.append(("H4_UniformNoPocket", s, build_h4_uniform(s), 0, False))
            n_sq, sm, h, pml = build_h5b_deskrig(s)
            cases.append(("H5b_DeskRig_OffCenterPocket", s, (n_sq, sm, h), pml, True))
        for s in [601, 602, 603]:
            cases.append(("OOD1_CurvedSkull", s, build_ood1_curved_skull(s), 0, False))
        n_freqs = 21
        n_shuf = 100

    selectors = {
        "Naive_MinR": lambda d, R: (min_r(R, d["idx0"]), True),
        "SP14": lambda d, R: sp14_dual_gated_bh(d, R, bw_frac=0.15),
        "WM16": lambda d, R: wm16_zero_grid_bl(d, R, bw_frac=0.15),
        "WM29": lambda d, R: wm29_lie_trotter(d, R, bw_frac=0.15),
        "HY11": lambda d, R: hy11_fused_two_pass(d, R, bw_frac=0.15),
        "NE11": lambda d, R: ne11_pure_mlp_selector(d, R, bw_frac=0.15),
    }

    print(f"Running 2D Benchmark ({'QUICK' if args.quick else 'FULL'}, {len(cases)} cases + Control C)...")
    summary: dict[str, dict] = {}
    for suite, seed, (n_sq, sm, h), pml, part in cases:
        pkt, res0 = simulate_blind_case(n_sq, sm, h, pml_cells=pml, partial_aperture=part, n_freqs=n_freqs)
        R_meas = corrupt_reflection_band(pkt["R_band"], snr_db=25.0, cal_amp_std=0.05, cal_phase_deg=4.0, seed=seed + 9100)
        V_A0 = pkt["V_A0"]
        T_A = res0.T if V_A0 is None else (res0.T @ V_A0)
        _, tau_orc = oracle_channel(T_A)

        row = {"tau_oracle": round(tau_orc, 5), "methods": {}}
        for mname, fn in selectors.items():
            u, obs = fn(pkt, R_meas)
            tau = channel_energy_budget(res0, u, V_A=V_A0)["tau"]
            shuf = phase_shuffled_null(
                u, lambda v: channel_energy_budget(res0, v, V_A=V_A0)["tau"], n_draws=n_shuf, seed=1337 + seed
            )
            row["methods"][mname] = {
                "pct_oracle": round(100.0 * tau / max(tau_orc, 1e-12), 2),
                "shuf_pct_oracle": round(100.0 * shuf / max(tau_orc, 1e-12), 2),
                "observable": bool(obs),
            }
        summary.setdefault(suite, {})[str(seed)] = row
        print(
            f"  {suite:<28} s={seed} | MinR={row['methods']['Naive_MinR']['pct_oracle']:5.1f}% | "
            f"SP14={row['methods']['SP14']['pct_oracle']:5.1f}% | WM16={row['methods']['WM16']['pct_oracle']:5.1f}% | "
            f"WM29={row['methods']['WM29']['pct_oracle']:5.1f}% | HY11={row['methods']['HY11']['pct_oracle']:5.1f}% | "
            f"NE11={row['methods']['NE11']['pct_oracle']:5.1f}% (Shuf={row['methods']['NE11']['shuf_pct_oracle']:.1f}%)"
        )

    # Control C matched-absorber impossibility gate
    pkt_c, _ = simulate_blind_case(*build_control_c(), n_freqs=n_freqs)
    R_c = corrupt_reflection_band(pkt_c["R_band"], snr_db=25.0, cal_amp_std=0.05, cal_phase_deg=4.0, seed=9100)
    _, obs_wm29 = wm29_lie_trotter(pkt_c, R_c, bw_frac=0.15)
    _, obs_ne11 = ne11_pure_mlp_selector(pkt_c, R_c, bw_frac=0.15)
    ctrl_c_pass = (not obs_wm29) and (not obs_ne11)
    print(f"  Control C Matched-Absorber Gate: WM29_obs={obs_wm29}, NE11_obs={obs_ne11} -> {'PASS' if ctrl_c_pass else 'FAIL'}")
    print(f"Completed in {time.perf_counter() - t0:.1f}s.")
    assert ctrl_c_pass, "Control C observability gate must flag matched absorber as unobservable!"

    if args.out:
        Path(args.out).write_text(json.dumps({"cases": summary, "control_c_pass": ctrl_c_pass}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
