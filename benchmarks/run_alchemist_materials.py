"""Standalone 4-Material Anisotropic Elastic (P+S) Alchemist 3D Material-Card Bridge Benchmark.

Reproduces zero-shot blind open eigenchannel discovery across four calibrated engineering &
everyday materials:
  1. European White Oak (orthotropic timber, E_L=12.5 GPa, E_R=1.85 GPa, knot + rot pocket)
  2. FDM 3D-Printed PLA (Z-layer anisotropy 0.4828, 28 partial-infill voids + delamination pocket)
  3. Handmade Ceramic Coffee Mug (D=90 mm, t=4.0 mm porous stoneware, conformal gel array at
     650 kHz half-wave Fabry-Perot resonance + M4 hidden Stainless-304 spoon target echo!)
  4. 304 Austenitic Stainless Steel Weld (68 Voronoi cubic grains with Zener A=3.761 + slag trap)

Material Card Loading:
  Reads calibrated JSON cards from `../lab-graphics-engine-private/cards/` when present,
  and automatically falls back to verified embedded public physical constants so any external
  reviewer can reproduce the benchmark 100% standalone.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blind_eigenchannels.elastic_2d import (
    calibrate_ref_and_mirror,
    extract_scattering_and_shear,
    make_similitude_blind_packet,
    planar_monitor,
    run_anisotropic_2d_fdtd_batched,
)
from blind_eigenchannels.helmholtz_2d import corrupt_reflection_band
from blind_eigenchannels.operators import (
    min_r,
    phase_shuffled_null,
    sp14_dual_gated_bh,
    wm16_zero_grid_bl,
    wm29_lie_trotter,
)
from blind_eigenchannels.neural_operators import ne11_pure_mlp_selector

Z_AIR = 1.204 * 343.0

# Verified public physical constants (embedded fallback for 100% standalone reproducibility)
EMBEDDED_MATERIAL_CARDS: dict[str, dict[str, Any]] = {
    "water": {
        "reference_state": {"rho0_kg_m3": 998.2, "K_Pa": 2178605000.0, "G_Pa": 0.0},
        "fracture_acoustics": {"internal_friction_Q_inv_solid": 1e-5},
    },
    "oak_wood": {
        "reference_state": {"rho0_kg_m3": 720.0, "nu": 0.35, "G_Pa": 4629629629.6},
        "elasticity_eos": {"E_L_GPa": 12.5, "E_R_GPa": 1.85, "E_T_GPa": 0.95},
        "fracture_acoustics": {"internal_friction_Q_inv_solid": 0.008},
    },
    "pla_fdm": {
        "reference_state": {"rho0_kg_m3": 1240.0, "K_Pa": 4166666666.7, "G_Pa": 1286764705.9},
        "anisotropy": {"z_to_xy_strength_ratio": 0.4828},
        "fracture_acoustics": {"internal_friction_Q_inv_solid": 0.018},
    },
    "stoneware_handmade": {
        "reference_state": {"rho0_kg_m3": 2220.0, "K_Pa": 32098765432.1, "G_Pa": 21138211382.1, "porosity_pct": 5.0},
        "fracture_acoustics": {"internal_friction_Q_inv_solid": 0.0022},
    },
    "stainless_304": {
        "reference_state": {"rho0_kg_m3": 7900.0, "K_Pa": 154761904761.9, "G_Pa": 75581395348.8},
        "elasticity_eos": {"cubic_Cij_alpha_GPa": {"C11": 205.0, "C12": 138.0, "C44": 126.0, "zener_A": 3.761}},
        "fracture_acoustics": {"internal_friction_Q_inv_solid": 0.0004},
    },
    "mug_meta": {
        "dimensions": {"d": 90.0, "h": 90.0, "t": 4.0, "tb": 8.0, "taper": 0.82},
    },
}


def load_material_cards() -> tuple[dict[str, dict[str, Any]], str]:
    """Load calibrated material cards from sibling Alchemist 3D repo if present, else embedded fallback."""
    sibling = REPO_ROOT.parent / "lab-graphics-engine-private"
    cards_dir = sibling / "cards"
    mug_meta = sibling / "captures" / "20261126_230304_ceramic_coffee_mug" / "meta.json"
    if cards_dir.exists() and mug_meta.exists():
        loaded: dict[str, dict[str, Any]] = {}
        for nm in ("water", "oak_wood", "pla_fdm", "stoneware_handmade", "stainless_304"):
            loaded[nm] = json.loads((cards_dir / nm / "card.json").read_text(encoding="utf-8"))
        loaded["mug_meta"] = json.loads(mug_meta.read_text(encoding="utf-8"))
        return loaded, "sibling_alchemist_cards"
    return EMBEDDED_MATERIAL_CARDS, "embedded_standalone_cards"


def _eval_tau(M_T: np.ndarray, u: np.ndarray) -> float:
    u_n = np.asarray(u, dtype=np.complex128).ravel()
    u_n = u_n / max(float(np.linalg.norm(u_n)), 1e-12)
    return max(float(np.real(u_n.conj().T @ M_T @ u_n)), 0.0)


def _evaluate_selectors(
    sc: dict,
    freqs: np.ndarray,
    idx0: int,
    ny: int,
    h: float,
    tx_y: np.ndarray,
    c_lead: float,
    seed: int,
) -> tuple[dict, dict]:
    R_noisy = corrupt_reflection_band(sc["R_band"], snr_db=25.0, cal_amp_std=0.04, cal_phase_deg=3.0, seed=seed + 5000)
    blind = make_similitude_blind_packet(freqs, idx0, R_noisy, ny, h, tx_y, c_lead)

    vecs = {
        "Naive_MinR": min_r(R_noisy, idx0),
        "SP14_DualGatedBH": sp14_dual_gated_bh(blind, R_noisy, bw_frac=0.15)[0],
        "WM16_ZeroGridBL": wm16_zero_grid_bl(blind, R_noisy, bw_frac=0.15)[0],
        "WM29_LieTrotter": wm29_lie_trotter(blind, R_noisy, bw_frac=0.15)[0],
        "NE11_PureMLP_ZFP": ne11_pure_mlp_selector(blind, R_noisy, bw_frac=0.15)[0],
    }
    M_T = sc["M_T"]
    orc = sc["tau_oracle"]
    out = {"Random": {"pct_oracle": round(100.0 * sc["tau_rand"] / max(orc, 1e-12), 2)}}
    for mname, u in vecs.items():
        t_u = _eval_tau(M_T, u)
        sh_u = phase_shuffled_null(u, lambda v: _eval_tau(M_T, v), n_draws=100, seed=2026 + seed)
        pct = 100.0 * t_u / max(orc, 1e-12)
        sh_pct = 100.0 * sh_u / max(orc, 1e-12)
        out[mname] = {
            "pct_oracle": round(pct, 2),
            "shuf_pct_oracle": round(sh_pct, 2),
            "passes_phase_shuf_null": bool(pct > sh_pct),
        }
    return out, vecs


def _water_ref_mirror(nx: int, ny: int, h: float, pml: int, rho_w: float, K_w: float, x_mir: int) -> tuple[dict, dict]:
    c_w = math.sqrt(K_w / rho_w)
    ref = {
        "nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": c_w,
        "rho": np.full((nx, ny), rho_w, dtype=np.float32),
        "C11": np.full((nx, ny), K_w, dtype=np.float32),
        "C22": np.full((nx, ny), K_w, dtype=np.float32),
        "C12": np.full((nx, ny), K_w, dtype=np.float32),
        "C66": np.zeros((nx, ny), dtype=np.float32),
        "gamma_n": np.zeros((nx, ny), dtype=np.float32),
        "gamma_s": np.zeros((nx, ny), dtype=np.float32),
        "mask_solid": np.zeros((nx, ny), dtype=bool),
    }
    mir = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref.items()}
    mir["rho"][x_mir:, :] = 30.0 * rho_w
    mir["C11"][x_mir:, :] = 30.0 * K_w
    mir["C22"][x_mir:, :] = 30.0 * K_w
    mir["C12"][x_mir:, :] = 30.0 * K_w
    return ref, mir


def run_oak(cards: dict) -> dict:
    oak_ref, oak_eos, oak_fa = cards["oak_wood"]["reference_state"], cards["oak_wood"]["elasticity_eos"], cards["oak_wood"]["fracture_acoustics"]
    rho_w, K_w = float(cards["water"]["reference_state"]["rho0_kg_m3"]), float(cards["water"]["reference_state"]["K_Pa"])
    c_w = math.sqrt(K_w / rho_w)

    rho0, nu_LR = float(oak_ref["rho0_kg_m3"]), float(oak_ref["nu"])
    E_L, E_R = float(oak_eos["E_L_GPa"]) * 1e9, float(oak_eos["E_R_GPa"]) * 1e9
    delta = 1.0 - (nu_LR ** 2) * (E_R / E_L)
    C_RR, C_LL, C_RL, G_LR = E_R / delta, E_L / delta, nu_LR * E_R / delta, 0.089 * E_L
    Q_inv = float(oak_fa["internal_friction_Q_inv_solid"])

    f0, h, nx, ny, pml, n_ports = 420_000.0, 0.18e-3, 160, 168, 24, 12
    tx_x, inc_x, rx_x = 40, 44, 126
    tx_y = np.round(np.linspace(ny // 2 - 57, ny // 2 + 57, n_ports)).astype(int)
    tx_coords = [(tx_x, int(y)) for y in tx_y]
    freqs, idx0 = np.linspace(f0 * 0.85, f0 * 1.15, 21), 10

    rng = np.random.default_rng(8101)
    x_m = np.broadcast_to(np.arange(nx, dtype=np.float64)[:, None] * h, (nx, ny))
    y_m = np.broadcast_to((np.arange(ny, dtype=np.float64)[None, :] - 0.5 * (ny - 1)) * h, (nx, ny))
    x_front, slab_thick = 58 * h, 8.64e-3
    mask_slab = (x_m >= x_front) & (x_m < x_front + slab_thick)

    rho = np.full((nx, ny), rho_w, dtype=np.float32)
    C11 = np.full((nx, ny), K_w, dtype=np.float32)
    C22 = np.full((nx, ny), K_w, dtype=np.float32)
    C12 = np.full((nx, ny), K_w, dtype=np.float32)
    C66 = np.zeros((nx, ny), dtype=np.float32)
    gam_n = np.zeros((nx, ny), dtype=np.float32)
    gam_s = np.zeros((nx, ny), dtype=np.float32)

    rc = (x_m - x_front) * math.cos(math.radians(14.0)) + y_m * math.sin(math.radians(14.0))
    rings = 0.25 * np.sin(2.0 * np.pi * rc / 2.2e-3) + 0.12 * np.sin(2.0 * np.pi * rc / 1.1e-3 + 0.7)
    het = gaussian_filter(rng.normal(size=(nx, ny)), sigma=2.5)
    het /= max(float(np.std(het)), 1e-6)
    mr = np.clip(1.0 + rings + 0.15 * het, 0.72, 1.55)
    rho[mask_slab] = (rho0 * np.clip(1.0 + 0.16 * rings[mask_slab] + 0.08 * het[mask_slab], 0.80, 1.25)).astype(np.float32)
    C11[mask_slab] = (C_RR * mr[mask_slab]).astype(np.float32)
    C22[mask_slab] = (C_LL * mr[mask_slab]).astype(np.float32)
    C12[mask_slab] = (C_RL * mr[mask_slab]).astype(np.float32)
    C66[mask_slab] = (G_LR * mr[mask_slab]).astype(np.float32)

    in_knot = ((((x_m - (x_front + 0.52 * slab_thick)) / 1.8e-3) ** 2 + ((y_m - 2.2e-3) / 2.2e-3) ** 2) <= 1.0) & mask_slab
    rho[in_knot], C11[in_knot], C22[in_knot], C12[in_knot], C66[in_knot] = 980.0, np.float32(0.55 * C_LL), np.float32(0.75 * C_LL), np.float32(1.6 * C_RL), np.float32(2.1 * G_LR)

    for _ in range(18):
        ri = float(rng.uniform(0.5e-3, 0.85e-3))
        cxi, cyi = float(rng.uniform(x_front + 0.7e-3, x_front + slab_thick - 0.7e-3)), float(rng.uniform(-11.0e-3, 11.0e-3))
        if ((cxi - (x_front + 0.45 * slab_thick)) / 3.2e-3) ** 2 + ((cyi + 3.4e-3) / 3.6e-3) ** 2 < 1.0:
            continue
        mi = (((x_m - cxi) ** 2 + (y_m - cyi) ** 2) <= ri ** 2) & mask_slab
        C11[mi] *= 1.85
        C66[mi] *= 1.55

    gam_base = 2.0 * math.pi * f0 * Q_inv
    gam_n[mask_slab], gam_s[mask_slab] = gam_base, 1.6 * gam_base

    w_pkt = np.clip(1.0 - (((x_m - (x_front + 0.45 * slab_thick)) / 2.8e-3) ** 2 + ((y_m + 3.4e-3) / 3.3e-3) ** 2), 0.0, 1.0) ** 1.3
    in_pkt = (w_pkt > 0.05) & mask_slab
    rho[in_pkt] = rho[in_pkt] * (1.0 - 0.35 * w_pkt[in_pkt]) + 920.0 * (0.35 * w_pkt[in_pkt])
    C11[in_pkt] = C11[in_pkt] * (1.0 - 0.35 * w_pkt[in_pkt]) + K_w * (0.35 * w_pkt[in_pkt])
    C22[in_pkt] = C22[in_pkt] * (1.0 - 0.50 * w_pkt[in_pkt]) + (2.0 * K_w) * (0.50 * w_pkt[in_pkt])
    C12[in_pkt] = np.minimum(C12[in_pkt], 0.45 * np.sqrt(C11[in_pkt] * C22[in_pkt]))
    C66[in_pkt] = np.maximum(C66[in_pkt] * (1.0 - 0.30 * w_pkt[in_pkt]), np.float32(0.70 * G_LR))
    gam_n[in_pkt] += (2.0 * 420.0 * 1600.0 * w_pkt[in_pkt]).astype(np.float32)
    gam_s[in_pkt] += (2.0 * 520.0 * 1200.0 * w_pkt[in_pkt]).astype(np.float32)

    w_side = np.clip((np.abs(y_m) - 10.6e-3) / 3.6e-3, 0.0, 1.0) ** 2
    in_side = (w_side > 0.0) & mask_slab
    gam_n[in_side] += (2.0 * 240.0 * 1600.0 * w_side[in_side]).astype(np.float32)
    gam_s[in_side] += (2.0 * 320.0 * 1200.0 * w_side[in_side]).astype(np.float32)

    c_max = float(np.sqrt(np.max(np.maximum(C11, C22) / rho)))
    dt = float(0.75 * h / (math.sqrt(2.0) * max(c_max * 1.05, 5500.0)))
    model = {"nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": c_w, "rho": rho, "C11": C11, "C22": C22, "C12": C12, "C66": C66, "gamma_n": gam_n, "gamma_s": gam_s, "mask_solid": mask_slab}
    ref_m, mir_m = _water_ref_mirror(nx, ny, h, pml, rho_w, K_w, 58)
    inc_pts, rx_pts = planar_monitor(inc_x, 1, ny, h), planar_monitor(rx_x, 1, ny, h)
    r_ref = run_anisotropic_2d_fdtd_batched(ref_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1800)
    r_mir = run_anisotropic_2d_fdtd_batched(mir_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1800)
    cal = calibrate_ref_and_mirror(r_ref, r_mir)
    r_obj = run_anisotropic_2d_fdtd_batched(model, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1800, record_fields_f0=True)
    sc = extract_scattering_and_shear(r_obj, r_ref, cal, model)
    methods, _ = _evaluate_selectors(sc, freqs, idx0, ny, h, tx_y, c_w, 8101)
    return {"key": "oak_wood", "recip_err": sc["recip_err"], "max_sR": sc["max_sR"], "shear_frac": sc["shear_frac_mean"], "methods": methods}


def run_mug(cards: dict) -> dict:
    st_ref, st_fa = cards["stoneware_handmade"]["reference_state"], cards["stoneware_handmade"]["fracture_acoustics"]
    rho_w, K_w = float(cards["water"]["reference_state"]["rho0_kg_m3"]), float(cards["water"]["reference_state"]["K_Pa"])
    ss_ref = cards["stainless_304"]["reference_state"]
    c_w = math.sqrt(K_w / rho_w)
    rho_st, K_st, G_st = float(st_ref["rho0_kg_m3"]), float(st_ref["K_Pa"]), float(st_ref["G_Pa"])
    M_st, lam_st = K_st + (4.0 / 3.0) * G_st, K_st - (2.0 / 3.0) * G_st
    Q_inv = float(st_fa["internal_friction_Q_inv_solid"])

    R_out = 0.5 * float(cards["mug_meta"]["dimensions"]["d"]) * 1e-3
    t_wall = float(cards["mug_meta"]["dimensions"]["t"]) * 1e-3
    R_in = R_out - t_wall

    f0, h, nx, ny, pml, n_ports = 650_000.0, 0.20e-3, 176, 176, 24, 12
    freqs, idx0 = np.linspace(f0 * 0.85, f0 * 1.15, 21), 10
    x_m = np.broadcast_to(np.arange(nx, dtype=np.float64)[:, None] * h, (nx, ny))
    y_m = np.broadcast_to((np.arange(ny, dtype=np.float64)[None, :] - 0.5 * (ny - 1)) * h, (nx, ny))
    x_apex = 60 * h
    xc = x_apex + R_out
    r_grid = np.sqrt((x_m - xc) ** 2 + y_m ** 2)
    phi_grid = np.arctan2(y_m, xc - x_m)

    R_arr = R_out + 1.8e-3
    phis_arr = np.linspace(math.radians(-9.2), math.radians(9.2), n_ports)
    tx_coords = [(int(round((xc - R_arr * math.cos(ph)) / h)), int(round((R_arr * math.sin(ph)) / h + 0.5 * (ny - 1)))) for ph in phis_arr]
    tx_y = np.array([c[1] for c in tx_coords], dtype=int)

    R_inc = R_out + 0.8e-3
    phis_inc = np.linspace(math.radians(-14.0), math.radians(14.0), 110)
    inc_pts = {
        "ix": np.round((xc - R_inc * np.cos(phis_inc)) / h).astype(np.int64),
        "iy": np.round((R_inc * np.sin(phis_inc)) / h + 0.5 * (ny - 1)).astype(np.int64),
        "nx_n": np.cos(phis_inc).astype(np.float32),
        "ny_n": (-np.sin(phis_inc)).astype(np.float32),
        "ds": np.full(len(phis_inc), R_inc * (phis_inc[1] - phis_inc[0]), dtype=np.float64),
    }
    rx_pts = planar_monitor(128, pml, ny - pml, h)

    rng = np.random.default_rng(8303)
    mask_wall = (r_grid <= R_out) & (r_grid >= R_in) & (np.abs(phi_grid) < math.radians(26.0))
    rho = np.full((nx, ny), rho_w, dtype=np.float32)
    C11 = np.full((nx, ny), K_w, dtype=np.float32)
    C22 = np.full((nx, ny), K_w, dtype=np.float32)
    C12 = np.full((nx, ny), K_w, dtype=np.float32)
    C66 = np.zeros((nx, ny), dtype=np.float32)
    gam_n = np.zeros((nx, ny), dtype=np.float32)
    gam_s = np.zeros((nx, ny), dtype=np.float32)

    het = gaussian_filter(rng.normal(size=(nx, ny)), sigma=1.8)
    het /= max(float(np.std(het)), 1e-6)
    grog = np.clip(1.0 + 0.14 * het, 0.78, 1.28)
    rho[mask_wall] = (rho_st * np.clip(1.0 + 0.08 * het[mask_wall], 0.85, 1.15)).astype(np.float32)
    C11[mask_wall] = (M_st * grog[mask_wall]).astype(np.float32)
    C22[mask_wall] = (M_st * grog[mask_wall]).astype(np.float32)
    C12[mask_wall] = (lam_st * grog[mask_wall]).astype(np.float32)
    C66[mask_wall] = (G_st * grog[mask_wall]).astype(np.float32)

    in_pores = (rng.random((nx, ny)) < 0.055) & mask_wall
    rho[in_pores], C11[in_pores], C22[in_pores], C12[in_pores], C66[in_pores] = 1550.0, 0.45 * M_st, 0.45 * M_st, 0.45 * lam_st, 0.40 * G_st
    gam_base = 2.0 * math.pi * f0 * Q_inv
    gam_n[mask_wall], gam_s[mask_wall] = gam_base, 1.5 * gam_base

    phi_pkt, r_pkt = math.radians(-4.2), 0.5 * (R_out + R_in)
    w_pkt = np.clip(1.0 - (((x_m - (xc - r_pkt * math.cos(phi_pkt))) / 2.2e-3) ** 2 + ((y_m - r_pkt * math.sin(phi_pkt)) / 3.0e-3) ** 2), 0.0, 1.0) ** 1.3
    in_pkt = (w_pkt > 0.05) & mask_wall
    rho[in_pkt] = rho[in_pkt] * (1.0 - 0.30 * w_pkt[in_pkt]) + 1500.0 * (0.30 * w_pkt[in_pkt])
    C11[in_pkt] = C11[in_pkt] * (1.0 - 0.55 * w_pkt[in_pkt]) + (0.35 * M_st) * (0.55 * w_pkt[in_pkt])
    C22[in_pkt] = C22[in_pkt] * (1.0 - 0.55 * w_pkt[in_pkt]) + (0.35 * M_st) * (0.55 * w_pkt[in_pkt])
    C12[in_pkt] = np.minimum(C12[in_pkt], 0.45 * np.sqrt(C11[in_pkt] * C22[in_pkt]))
    C66[in_pkt] = np.maximum(C66[in_pkt] * (1.0 - 0.55 * w_pkt[in_pkt]), np.float32(0.40 * G_st))
    gam_n[in_pkt] += (2.0 * 480.0 * 4200.0 * w_pkt[in_pkt]).astype(np.float32)
    gam_s[in_pkt] += (2.0 * 650.0 * 2800.0 * w_pkt[in_pkt]).astype(np.float32)

    dt = float(0.75 * h / (math.sqrt(2.0) * max(float(np.sqrt(np.max(C11 / rho))) * 1.05, 6500.0)))
    model_empty = {"nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": c_w, "rho": rho, "C11": C11, "C22": C22, "C12": C12, "C66": C66, "gamma_n": gam_n, "gamma_s": gam_s, "mask_solid": mask_wall}
    ref_m, _ = _water_ref_mirror(nx, ny, h, pml, rho_w, K_w, 60)
    mir_m = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref_m.items()}
    in_mir = r_grid <= R_out
    mir_m["rho"][in_mir], mir_m["C11"][in_mir], mir_m["C22"][in_mir], mir_m["C12"][in_mir] = 30.0 * rho_w, 30.0 * K_w, 30.0 * K_w, 30.0 * K_w

    r_ref = run_anisotropic_2d_fdtd_batched(ref_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1900, open_y_pml=True)
    r_mir = run_anisotropic_2d_fdtd_batched(mir_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1900, open_y_pml=True)
    cal = calibrate_ref_and_mirror(r_ref, r_mir)
    r_emp = run_anisotropic_2d_fdtd_batched(model_empty, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1900, open_y_pml=True, record_fields_f0=True)
    sc = extract_scattering_and_shear(r_emp, r_ref, cal, model_empty)
    methods, vecs = _evaluate_selectors(sc, freqs, idx0, ny, h, tx_y, c_w, 8303)

    # M4 hidden Stainless-304 spoon echo
    model_sp = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in model_empty.items()}
    in_sp = ((x_m - (x_apex + t_wall + 7.2e-3)) ** 2 + (y_m - 2.2e-3) ** 2) <= (1.6e-3 ** 2)
    rho_ss, K_ss, G_ss = float(ss_ref["rho0_kg_m3"]), float(ss_ref["K_Pa"]), float(ss_ref["G_Pa"])
    model_sp["rho"][in_sp], model_sp["C11"][in_sp], model_sp["C22"][in_sp], model_sp["C12"][in_sp], model_sp["C66"][in_sp] = rho_ss, K_ss + (4.0 / 3.0) * G_ss, K_ss + (4.0 / 3.0) * G_ss, K_ss - (2.0 / 3.0) * G_ss, G_ss
    r_sp = run_anisotropic_2d_fdtd_batched(model_sp, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1900, open_y_pml=True)
    sc_sp = extract_scattering_and_shear(r_sp, r_ref, cal, model_sp)
    dR0 = sc_sp["R_band"][idx0] - sc["R_band"][idx0]
    E_dR = 0.5 * (dR0.conj().T @ dR0 + (dR0.conj().T @ dR0).conj().T)
    e_rand = float(np.real(np.trace(E_dR)) / n_ports)
    m4 = {k: round(float(np.real(u.conj().T @ E_dR @ u)) / max(e_rand, 1e-30), 2) for k, u in vecs.items()}
    m4["Oracle"] = round(float(np.real(sc["u_oracle"].conj().T @ E_dR @ sc["u_oracle"])) / max(e_rand, 1e-30), 2)
    return {"key": "ceramic_coffee_mug", "recip_err": sc["recip_err"], "max_sR": sc["max_sR"], "shear_frac": sc["shear_frac_mean"], "methods": methods, "m4_spoon_echo_x_rand": m4}


def run_pla(cards: dict) -> dict:
    pla_ref, pla_an, pla_fa = cards["pla_fdm"]["reference_state"], cards["pla_fdm"]["anisotropy"], cards["pla_fdm"]["fracture_acoustics"]
    rho_w, K_w = float(cards["water"]["reference_state"]["rho0_kg_m3"]), float(cards["water"]["reference_state"]["K_Pa"])
    c_w = math.sqrt(K_w / rho_w)

    rho0, K_pla, G_pla = float(pla_ref["rho0_kg_m3"]), float(pla_ref["K_Pa"]), float(pla_ref["G_Pa"])
    z_ratio, Q_inv = float(pla_an["z_to_xy_strength_ratio"]), float(pla_fa["internal_friction_Q_inv_solid"])
    M_xy, lam_xy = K_pla + (4.0 / 3.0) * G_pla, K_pla - (2.0 / 3.0) * G_pla
    C11_base, C22_base, C12_base, C66_base = 0.72 * M_xy, M_xy, 0.78 * lam_xy, G_pla * math.sqrt(z_ratio)

    f0, h, nx, ny, pml, n_ports = 350_000.0, 0.16e-3, 172, 184, 24, 12
    tx_x, inc_x, rx_x = 40, 44, 136
    tx_y = np.round(np.linspace(ny // 2 - 77, ny // 2 + 77, n_ports)).astype(int)
    tx_coords = [(tx_x, int(y)) for y in tx_y]
    freqs, idx0 = np.linspace(f0 * 0.85, f0 * 1.15, 21), 10

    rng = np.random.default_rng(8202)
    x_m = np.broadcast_to(np.arange(nx, dtype=np.float64)[:, None] * h, (nx, ny))
    y_m = np.broadcast_to((np.arange(ny, dtype=np.float64)[None, :] - 0.5 * (ny - 1)) * h, (nx, ny))
    x_front, slab_thick = 60 * h, 8.64e-3
    mask_slab = (x_m >= x_front) & (x_m < x_front + slab_thick)

    rho = np.full((nx, ny), rho_w, dtype=np.float32)
    C11 = np.full((nx, ny), K_w, dtype=np.float32)
    C22 = np.full((nx, ny), K_w, dtype=np.float32)
    C12 = np.full((nx, ny), K_w, dtype=np.float32)
    C66 = np.zeros((nx, ny), dtype=np.float32)
    gam_n = np.zeros((nx, ny), dtype=np.float32)
    gam_s = np.zeros((nx, ny), dtype=np.float32)

    rho[mask_slab], C11[mask_slab], C22[mask_slab], C12[mask_slab], C66[mask_slab] = rho0, C11_base, C22_base, C12_base, C66_base
    seam_mask = mask_slab & (((np.arange(nx)[:, None] - 60) % 4) == 0)
    C11[seam_mask] *= (0.52 + 0.48 * z_ratio)
    C66[seam_mask] *= (0.55 + 0.45 * z_ratio)
    C12[seam_mask] = np.minimum(C12[seam_mask], 0.60 * np.sqrt(C11[seam_mask] * C22[seam_mask]))

    x_pkt, y_pkt = x_front + 0.48 * slab_thick, 3.8e-3
    w_pkt = np.clip(1.0 - (((x_m - x_pkt) / 3.0e-3) ** 2 + ((y_m - y_pkt) / 3.6e-3) ** 2), 0.0, 1.0) ** 1.3
    for _ in range(28):
        ri = float(rng.uniform(0.42e-3, 0.78e-3))
        cxi, cyi = float(rng.uniform(x_front + 0.7e-3, x_front + slab_thick - 0.7e-3)), float(rng.uniform(-11.5e-3, 11.5e-3))
        if ((cxi - x_pkt) / 3.4e-3) ** 2 + ((cyi - y_pkt) / 4.0e-3) ** 2 < 0.9:
            continue
        m_v = (((x_m - cxi) ** 2 + (y_m - cyi) ** 2) <= ri ** 2) & mask_slab
        rho[m_v], C11[m_v], C22[m_v], C12[m_v], C66[m_v] = 740.0, 0.42 * K_w, 0.42 * K_w, 0.42 * K_w, 0.0

    gam_base = 2.0 * math.pi * f0 * Q_inv
    gam_n[mask_slab], gam_s[mask_slab] = gam_base, 1.4 * gam_base
    in_pkt = (w_pkt > 0.05) & mask_slab
    rho[in_pkt] = rho[in_pkt] * (1.0 - 0.25 * w_pkt[in_pkt]) + rho_w * (0.25 * w_pkt[in_pkt])
    C11[in_pkt] = C11[in_pkt] * (1.0 - 0.45 * w_pkt[in_pkt]) + K_w * (0.45 * w_pkt[in_pkt])
    C22[in_pkt] = C22[in_pkt] * (1.0 - 0.35 * w_pkt[in_pkt]) + K_w * (0.35 * w_pkt[in_pkt])
    C12[in_pkt] = np.minimum(C12[in_pkt], 0.55 * np.sqrt(C11[in_pkt] * C22[in_pkt]))
    C66[in_pkt] = np.maximum(C66[in_pkt] * (1.0 - 0.35 * w_pkt[in_pkt]), np.float32(0.55 * C66_base))
    gam_n[in_pkt] += (2.0 * 440.0 * 1800.0 * w_pkt[in_pkt]).astype(np.float32)
    gam_s[in_pkt] += (2.0 * 580.0 * 1000.0 * w_pkt[in_pkt]).astype(np.float32)

    w_side = np.clip((np.abs(y_m) - 11.2e-3) / 3.4e-3, 0.0, 1.0) ** 2
    in_side = (w_side > 0.0) & mask_slab
    gam_n[in_side] += (2.0 * 240.0 * 1800.0 * w_side[in_side]).astype(np.float32)
    gam_s[in_side] += (2.0 * 320.0 * 1000.0 * w_side[in_side]).astype(np.float32)

    c_max = float(np.sqrt(np.max(np.maximum(C11, C22) / rho)))
    dt = float(0.75 * h / (math.sqrt(2.0) * max(c_max * 1.05, 2500.0)))
    model = {"nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": c_w, "rho": rho, "C11": C11, "C22": C22, "C12": C12, "C66": C66, "gamma_n": gam_n, "gamma_s": gam_s, "mask_solid": mask_slab}
    ref_m, mir_m = _water_ref_mirror(nx, ny, h, pml, rho_w, K_w, 60)
    inc_pts, rx_pts = planar_monitor(inc_x, 1, ny, h), planar_monitor(rx_x, 1, ny, h)
    r_ref = run_anisotropic_2d_fdtd_batched(ref_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650)
    r_mir = run_anisotropic_2d_fdtd_batched(mir_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650)
    cal = calibrate_ref_and_mirror(r_ref, r_mir)
    r_obj = run_anisotropic_2d_fdtd_batched(model, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650, record_fields_f0=True)
    sc = extract_scattering_and_shear(r_obj, r_ref, cal, model)
    methods, _ = _evaluate_selectors(sc, freqs, idx0, ny, h, tx_y, c_w, 8202)
    return {"key": "pla_fdm", "recip_err": sc["recip_err"], "max_sR": sc["max_sR"], "shear_frac": sc["shear_frac_mean"], "methods": methods}


def run_stainless_304(cards: dict) -> dict:
    ss_ref = cards["stainless_304"]["reference_state"]
    ss_eos = cards["stainless_304"]["elasticity_eos"]["cubic_Cij_alpha_GPa"]
    ss_fa = cards["stainless_304"]["fracture_acoustics"]

    rho0, K_vrh, G_vrh = float(ss_ref["rho0_kg_m3"]), float(ss_ref["K_Pa"]), float(ss_ref["G_Pa"])
    M_vrh, lam_vrh = K_vrh + (4.0 / 3.0) * G_vrh, K_vrh - (2.0 / 3.0) * G_vrh
    cP_vrh = math.sqrt(M_vrh / rho0)
    c11_sc, c12_sc, c44_sc = float(ss_eos["C11"]) * 1e9, float(ss_eos["C12"]) * 1e9, float(ss_eos["C44"]) * 1e9
    H_aniso = 2.0 * c44_sc - (c11_sc - c12_sc)
    Q_inv = float(ss_fa["internal_friction_Q_inv_solid"])

    f0, h, nx, ny, pml, n_ports = 2_200_000.0, 0.080e-3, 168, 224, 24, 12
    tx_x, inc_x, rx_x = 40, 44, 134
    tx_y = np.round(np.linspace(ny // 2 - 94, ny // 2 + 94, n_ports)).astype(int)
    tx_coords = [(tx_x, int(y)) for y in tx_y]
    freqs, idx0 = np.linspace(f0 * 0.85, f0 * 1.15, 21), 10

    rng = np.random.default_rng(8404)
    x_m = np.broadcast_to(np.arange(nx, dtype=np.float64)[:, None] * h, (nx, ny))
    y_m = np.broadcast_to((np.arange(ny, dtype=np.float64)[None, :] - 0.5 * (ny - 1)) * h, (nx, ny))
    x_front, slab_thick = 58 * h, 5.12e-3
    mask_weld = (x_m >= x_front) & (x_m < x_front + slab_thick)

    rho = np.full((nx, ny), rho0, dtype=np.float32)
    C11 = np.full((nx, ny), M_vrh, dtype=np.float32)
    C22 = np.full((nx, ny), M_vrh, dtype=np.float32)
    C12 = np.full((nx, ny), lam_vrh, dtype=np.float32)
    C66 = np.full((nx, ny), G_vrh, dtype=np.float32)
    gam_n = np.zeros((nx, ny), dtype=np.float32)
    gam_s = np.zeros((nx, ny), dtype=np.float32)

    n_grains = 68
    gx = rng.uniform(x_front, x_front + slab_thick, size=n_grains)
    gy = rng.uniform(-8.5e-3, 8.5e-3, size=n_grains)
    g_theta = rng.uniform(0.0, 0.5 * math.pi, size=n_grains)
    d2 = (x_m[mask_weld][:, None] - gx[None, :]) ** 2 + (y_m[mask_weld][:, None] - gy[None, :]) ** 2
    s2t = np.sin(2.0 * g_theta[np.argmin(d2, axis=1)]) ** 2
    C11_g = c11_sc + 0.5 * H_aniso * s2t
    C11[mask_weld], C22[mask_weld] = C11_g.astype(np.float32), C11_g.astype(np.float32)
    C12[mask_weld] = (c12_sc - 0.5 * H_aniso * s2t).astype(np.float32)
    C66[mask_weld] = (c44_sc - 0.5 * H_aniso * s2t).astype(np.float32)

    gam_base = 2.0 * math.pi * f0 * Q_inv
    gam_n[mask_weld], gam_s[mask_weld] = gam_base, 1.5 * gam_base

    x_pkt, y_pkt = x_front + 0.45 * slab_thick, -2.8e-3
    w_pkt = np.clip(1.0 - (((x_m - x_pkt) / 1.9e-3) ** 2 + ((y_m - y_pkt) / 2.6e-3) ** 2), 0.0, 1.0) ** 1.3
    in_pkt = (w_pkt > 0.05) & mask_weld
    rho[in_pkt] = rho[in_pkt] * (1.0 - 0.30 * w_pkt[in_pkt]) + 4600.0 * (0.30 * w_pkt[in_pkt])
    C11[in_pkt] = C11[in_pkt] * (1.0 - 0.45 * w_pkt[in_pkt]) + (0.55 * M_vrh) * (0.45 * w_pkt[in_pkt])
    C22[in_pkt] = C22[in_pkt] * (1.0 - 0.45 * w_pkt[in_pkt]) + (0.55 * M_vrh) * (0.45 * w_pkt[in_pkt])
    C12[in_pkt] = np.minimum(C12[in_pkt], 0.50 * np.sqrt(C11[in_pkt] * C22[in_pkt]))
    C66[in_pkt] = np.maximum(C66[in_pkt] * (1.0 - 0.35 * w_pkt[in_pkt]), np.float32(34.0e9))
    gam_n[in_pkt] += (2.0 * 780.0 * 4800.0 * w_pkt[in_pkt]).astype(np.float32)
    gam_s[in_pkt] += (2.0 * 1100.0 * 2800.0 * w_pkt[in_pkt]).astype(np.float32)

    w_side = np.clip((np.abs(y_m) - 7.6e-3) / 2.2e-3, 0.0, 1.0) ** 2
    in_side = (w_side > 0.0) & mask_weld
    gam_n[in_side] += (2.0 * 350.0 * 4800.0 * w_side[in_side]).astype(np.float32)
    gam_s[in_side] += (2.0 * 500.0 * 2800.0 * w_side[in_side]).astype(np.float32)

    dt = float(0.75 * h / (math.sqrt(2.0) * max(float(np.sqrt(np.max(C11 / rho))) * 1.05, 6500.0)))
    model = {"nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": cP_vrh, "rho": rho, "C11": C11, "C22": C22, "C12": C12, "C66": C66, "gamma_n": gam_n, "gamma_s": gam_s, "mask_solid": mask_weld}
    ref_m = {
        "nx": nx, "ny": ny, "h": h, "pml": pml, "c_pml_ref": cP_vrh,
        "rho": np.full((nx, ny), rho0, dtype=np.float32),
        "C11": np.full((nx, ny), M_vrh, dtype=np.float32),
        "C22": np.full((nx, ny), M_vrh, dtype=np.float32),
        "C12": np.full((nx, ny), lam_vrh, dtype=np.float32),
        "C66": np.full((nx, ny), G_vrh, dtype=np.float32),
        "gamma_n": np.zeros((nx, ny), dtype=np.float32),
        "gamma_s": np.zeros((nx, ny), dtype=np.float32),
        "mask_solid": np.zeros((nx, ny), dtype=bool),
    }
    mir_m = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ref_m.items()}
    mir_m["rho"][58:, :], mir_m["C11"][58:, :], mir_m["C22"][58:, :], mir_m["C12"][58:, :], mir_m["C66"][58:, :] = 30.0 * rho0, 30.0 * M_vrh, 30.0 * M_vrh, 30.0 * lam_vrh, 30.0 * G_vrh

    inc_pts, rx_pts = planar_monitor(inc_x, 1, ny, h), planar_monitor(rx_x, 1, ny, h)
    r_ref = run_anisotropic_2d_fdtd_batched(ref_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650)
    r_mir = run_anisotropic_2d_fdtd_batched(mir_m, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650)
    cal = calibrate_ref_and_mirror(r_ref, r_mir)
    r_obj = run_anisotropic_2d_fdtd_batched(model, tx_coords, inc_pts, rx_pts, freqs, f0, dt, 1650, record_fields_f0=True)
    sc = extract_scattering_and_shear(r_obj, r_ref, cal, model)
    methods, _ = _evaluate_selectors(sc, freqs, idx0, ny, h, tx_y, cP_vrh, 8404)
    return {"key": "stainless_304", "recip_err": sc["recip_err"], "max_sR": sc["max_sR"], "shear_frac": sc["shear_frac_mean"], "methods": methods}


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Alchemist 3D Material-Card Elastic P+S Bridge Benchmark")
    ap.add_argument(
        "--materials",
        nargs="+",
        default=["oak_wood", "pla_fdm", "ceramic_coffee_mug", "stainless_304"],
        help="Materials to run (oak_wood, pla_fdm, ceramic_coffee_mug, stainless_304)",
    )
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    cards, source_mode = load_material_cards()
    print(f"Loaded material cards ({source_mode}). Running {args.materials}...", flush=True)
    t0 = time.perf_counter()
    dispatch = {
        "oak_wood": run_oak,
        "pla_fdm": run_pla,
        "ceramic_coffee_mug": run_mug,
        "stainless_304": run_stainless_304,
    }
    results = {}
    with ProcessPoolExecutor(max_workers=min(len(args.materials), 4)) as ex:
        futs = {ex.submit(dispatch[m], cards): m for m in args.materials if m in dispatch}
        for fut in as_completed(futs):
            res = fut.result()
            results[res["key"]] = res
            print(
                f"  [{res['key']}] recip={res['recip_err']:.2e} | max_sR={res['max_sR']:.3f} | S-wave={100*res['shear_frac']:.1f}% | "
                f"MinR={res['methods']['Naive_MinR']['pct_oracle']:.1f}% | WM29={res['methods']['WM29_LieTrotter']['pct_oracle']:.1f}% | "
                f"NE11={res['methods']['NE11_PureMLP_ZFP']['pct_oracle']:.1f}%",
                flush=True,
            )
            if "m4_spoon_echo_x_rand" in res:
                print(f"    M4 Spoon Echo (x Random): {res['m4_spoon_echo_x_rand']}", flush=True)
    print(f"Done in {time.perf_counter() - t0:.1f}s.")
    if args.out:
        Path(args.out).write_text(json.dumps({"source_mode": source_mode, "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
