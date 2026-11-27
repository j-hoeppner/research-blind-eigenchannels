"""Zero-Shot Blind Open-Eigenchannel Discovery Operators (Analytic, Spectral & Operator-Theoretic).

All blind operators take strictly front-side noisy reflection-matrix spectra R_band(f_k)
and known front-side aperture/lead geometry (zero ground-truth access, zero regime flags):
  - wm29_lie_trotter     : Lie-Trotter Quantum-Channel Transmission Operator (BCH de-hybridization)
  - wm16_zero_grid_bl    : Pure Zero-Grid Beer-Lambert Matrix-Exponential Generalized Pencil
  - sp14_dual_gated_bh   : Self-Regulated Virtual-Gain + Dual-Gated Off-Freq Black-Hole Rejection
  - hy11_fused_two_pass  : 2-Pass Clean-Corridor Confocal-Shadow + Spectral-BH Hybrid
  - wm24_freq_agile      : Zero-Grid Frequency-Agile Lie-Trotter (f*, u*) selector (2D & 3D)
Plus standard baselines & null controls:
  - min_r, random_input, phase_shuffled_null, oracle_channel, check_observability.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import scipy.linalg as sla
from scipy.ndimage import gaussian_filter

from .helmholtz_2d import C0_AIR, lead_propagation_factors, neumann_modes


def _herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.conj().T)


def _spd_expm_neg(M: np.ndarray, scale: float = 1.0) -> np.ndarray:
    ev, Q = np.linalg.eigh(_herm(M))
    w = np.exp(-scale * np.maximum(ev, 0.0))
    return _herm((Q * w[None, :]) @ Q.conj().T)


def get_front_geometry(data: dict) -> dict:
    """Extract strictly front-side lead/array geometry from a blind packet."""
    freqs = np.asarray(data["freqs"], dtype=np.float64)
    idx0 = int(data["idx0"])
    f0 = float(freqs[idx0])
    ny = int(data["ny"])
    h = float(data["h"])
    V_A0_raw = data.get("V_A0", None)
    if "n_A" in data:
        n_A = int(data["n_A"])
    elif V_A0_raw is not None:
        n_A = int(np.asarray(V_A0_raw).shape[1])
    else:
        n_A = int(data.get("R_band", np.zeros((1, 1, 1))).shape[1])
    c0 = float(data.get("c0", C0_AIR))
    Phi = data.get("Phi")
    if Phi is None:
        Phi, lam = neumann_modes(ny)
    else:
        Phi = np.asarray(Phi, dtype=np.float64)
        _, lam = neumann_modes(ny)
    k0 = 2.0 * np.pi * f0 / c0
    _, prop_indices, theta_prop = lead_propagation_factors(k0, h, lam)
    V_A0 = data.get("V_A0", None)
    if V_A0 is not None:
        V_A0 = np.asarray(V_A0, dtype=np.complex128)
    transducer_y = data.get("transducer_y", None)
    if transducer_y is not None:
        transducer_y = np.asarray(transducer_y, dtype=np.float64)
    Phi_p = Phi[:, prop_indices]
    S_port = Phi_p if V_A0 is None else (Phi_p @ V_A0)
    return {
        "freqs": freqs,
        "idx0": idx0,
        "f0": f0,
        "c0": c0,
        "k0": k0,
        "lam0": c0 / f0,
        "ny": ny,
        "h": h,
        "n_A": n_A,
        "Phi": Phi,
        "prop_indices": prop_indices,
        "theta_prop": theta_prop,
        "V_A0": V_A0,
        "transducer_y": transducer_y,
        "S_port": S_port,
    }


def slice_band(
    freqs: np.ndarray,
    idx0: int,
    R_band_meas: np.ndarray,
    bw_frac: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Slice requested fractional bandwidth around f0."""
    f0 = float(freqs[idx0])
    half_bw = 0.5 * bw_frac * f0
    mask_bw = np.abs(freqs - f0) <= half_bw + 1e-6
    if int(np.sum(mask_bw)) < 3:
        mask_bw = np.zeros(len(freqs), dtype=bool)
        mask_bw[max(0, idx0 - 1) : min(len(freqs), idx0 + 2)] = True
    f_sub = freqs[mask_bw]
    R_sub = R_band_meas[mask_bw]
    sub_idx0 = int(np.argmin(np.abs(f_sub - f0)))
    return f_sub, R_sub, sub_idx0


def check_observability(R_sub: np.ndarray) -> tuple[bool, float, float]:
    """Strictly front-side observability gate (flags matched-absorber Control C)."""
    n_A = R_sub.shape[1]
    mean_refl_power = float(np.mean(np.sum(np.abs(R_sub) ** 2, axis=(1, 2)) / n_A))
    R_mean = np.mean(R_sub, axis=0)
    speckle_var = float(np.mean(np.sum(np.abs(R_sub - R_mean[None, :, :]) ** 2, axis=(1, 2)) / n_A))
    observable = (mean_refl_power > 0.015) and (speckle_var > 0.004)
    return observable, mean_refl_power, speckle_var


def build_front_aperture_penalty(geom: dict, theta_max_deg: float = 32.0) -> np.ndarray:
    """Front-side edge & steep-angle leakage penalty M_ap from known front array ONLY."""
    n_A = geom["n_A"]
    V_A0 = geom["V_A0"]
    if V_A0 is None:
        return np.zeros((n_A, n_A), dtype=np.complex128)
    S_port = geom["S_port"]
    ny = geom["ny"]
    h = geom["h"]
    k0 = geom["k0"]

    y = (np.arange(ny, dtype=np.float64) + 0.5) * h
    y_min = float(np.min(geom["transducer_y"]))
    y_max = float(np.max(geom["transducer_y"]))
    width = y_max - y_min
    s_norm = np.clip((y - y_min) / max(width, 1e-12), 0.0, 1.0)
    interior_win = np.sin(np.pi * s_norm) ** 2
    outside = (y < y_min) | (y > y_max)
    edge_weight = 1.0 - interior_win
    edge_weight[outside] = 1.0
    M_edge = (S_port.conj().T * edge_weight[None, :]) @ S_port

    m = geom["prop_indices"].astype(np.float64)
    ky = m * np.pi / (ny * h)
    sin_th = np.clip(ky / k0, 0.0, 1.0)
    sin_cut = np.sin(np.deg2rad(theta_max_deg))
    ang_weight = np.clip((sin_th - sin_cut) / max(1.0 - sin_cut, 1e-6), 0.0, 1.0) ** 2
    M_ang = (V_A0.conj().T * ang_weight[None, :]) @ V_A0
    return _herm(0.5 * M_edge + 1.5 * M_ang)


# ---------------------------------------------------------------------------
# Baselines, Null Controls & Oracle
# ---------------------------------------------------------------------------

def min_r(R_band_meas: np.ndarray, idx0: Optional[int] = None) -> np.ndarray:
    """Naive single-frequency Min-R baseline: bottom eigenvector of R(f0)^H R(f0)."""
    k0 = R_band_meas.shape[0] // 2 if idx0 is None else int(idx0)
    R0 = R_band_meas[k0]
    u = np.linalg.eigh(_herm(R0.conj().T @ R0))[1][:, 0]
    return u / max(float(np.linalg.norm(u)), 1e-12)


def random_input(n_ports: int, seed: Optional[int] = None) -> np.ndarray:
    """Haar-random unit wavefront in C^{n_ports}."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n_ports) + 1j * rng.normal(size=n_ports)
    return z / max(float(np.linalg.norm(z)), 1e-12)


def phase_shuffled_null(
    u: np.ndarray,
    eval_fn: Callable[[np.ndarray], float],
    n_draws: int = 100,
    seed: int = 1337,
) -> float:
    """Amplitude-preserving phase-shuffled null control (tests genuine phase coherence)."""
    u_n = np.asarray(u, dtype=np.complex128).ravel()
    u_n = u_n / max(float(np.linalg.norm(u_n)), 1e-12)
    amp = np.abs(u_n)
    rng = np.random.default_rng(seed)
    vals = [
        float(eval_fn(amp * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, len(amp)))))
        for _ in range(n_draws)
    ]
    return float(np.mean(vals))


def oracle_channel(T_or_MT: np.ndarray, is_gram: bool = False) -> tuple[np.ndarray, float]:
    """Exact hidden Oracle open eigenchannel maximizing u^H T^H T u."""
    M_T = _herm(T_or_MT) if is_gram else _herm(T_or_MT.conj().T @ T_or_MT)
    ev, Q = np.linalg.eigh(M_T)
    return Q[:, -1], float(max(ev[-1], 0.0))


# ---------------------------------------------------------------------------
# Core Operator Building Blocks (Causal Hankel, Loewner, Riemannian SPD, Shadow)
# ---------------------------------------------------------------------------

def _compute_causal_operators(
    f_sub: np.ndarray,
    f0: float,
    R_sub: np.ndarray,
    R0: np.ndarray,
    n_t: int = 64,
) -> dict:
    K, n_A, _ = R_sub.shape
    if K >= 7:
        win = np.hanning(K)
    elif K >= 3:
        win = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(K) / (K - 1))
    else:
        win = np.ones(K)
    w_norm = win / max(float(np.sum(win)), 1e-12)

    df = float(np.median(np.diff(f_sub))) if K >= 2 else 0.015 * f0
    t_max = 0.55 / max(df, 1.0)
    t_grid = np.linspace(0.0, t_max, n_t)
    dt = float(t_grid[1] - t_grid[0])
    phase_inv = np.exp(-2j * np.pi * np.outer(t_grid, f_sub - f0))
    R_t = np.tensordot(phase_inv * w_norm[None, :], R_sub, axes=([1], [0]))

    L_h = max(4, (n_t - 2) // 2)
    w_hank = np.zeros(n_t, dtype=np.float64)
    for p in range(L_h):
        for q in range(L_h):
            idx = p + q + 1
            if idx < n_t:
                w_hank[idx] += 1.0
    w_hank /= max(float(np.sum(w_hank)), 1.0)
    W_H = _herm(np.einsum("t,tji,tjl->il", w_hank, R_t.conj(), R_t))

    t1 = max(2, int(0.20 * n_t))
    t2 = max(t1 + 2, int(0.80 * n_t))
    H_coda = _herm(np.einsum("tji,tjl->il", R_t[t1:t2].conj(), R_t[t1:t2]) * dt)

    df_rel = (f_sub - f0) / max(f0, 1.0)
    H_all = np.einsum("kji,kjl->kil", R_sub.conj(), R_sub)
    H_bb = _herm(np.mean(H_all, axis=0))

    w_g = np.exp(-0.5 * (df_rel / 0.032) ** 2)
    w_g /= max(float(np.sum(w_g)), 1e-12)
    H_gauss = _herm(np.tensordot(w_g, H_all, axes=([0], [0])))

    sqrt_sum = np.zeros((n_A, n_A), dtype=np.complex128)
    for k in range(K):
        ev, Q = np.linalg.eigh(_herm(H_all[k]))
        sqrt_sum += w_g[k] * ((Q * np.sqrt(np.maximum(ev, 0.0) + 1e-4)[None, :]) @ Q.conj().T)
    H_bures = _herm(sqrt_sum @ sqrt_sum)

    def _build_vg(gamma_fac: float, P_clean_sqrt: Optional[np.ndarray] = None) -> np.ndarray:
        gamma = gamma_fac / max(t_max, 1e-12)
        R_vg = np.tensordot(np.exp(gamma * t_grid) * dt, R_t, axes=([0], [0]))
        if P_clean_sqrt is not None:
            n0 = float(np.linalg.norm(R0 @ P_clean_sqrt, "fro"))
            nv = float(np.linalg.norm(R_vg @ P_clean_sqrt, "fro"))
        else:
            n0 = float(np.linalg.norm(R0, "fro"))
            nv = float(np.linalg.norm(R_vg, "fro"))
        s_vg = n0 / max(nv, 1e-12)
        return _herm((R_vg.conj().T @ R_vg) * (s_vg ** 2))

    return {
        "W_H": W_H,
        "H_coda": H_coda,
        "H_bb": H_bb,
        "H_gauss": H_gauss,
        "H_bures": H_bures,
        "R_t": R_t,
        "t_grid": t_grid,
        "t_max": t_max,
        "build_vg": _build_vg,
    }


def _compute_loewner_gramian(f_sub: np.ndarray, f0: float, R_sub: np.ndarray) -> np.ndarray:
    K, n_A, _ = R_sub.shape
    df_rel = (f_sub - f0) / max(f0, 1.0)
    bw = max(float(df_rel[-1] - df_rel[0]), 1e-6)
    w_norm = 2.0 * df_rel / bw
    idx_mu = np.arange(0, K, 2)
    idx_la = np.arange(1, K, 2)
    if len(idx_la) == 0:
        idx_la = idx_mu
    W_L = np.zeros((n_A, n_A), dtype=np.complex128)
    count = 0
    for i in idx_mu:
        for j in idx_la:
            dw = float(w_norm[i] - w_norm[j])
            if abs(dw) < 1e-6:
                continue
            Lij = (R_sub[i] - R_sub[j]) / dw
            W_L += Lij.conj().T @ Lij
            count += 1
    if count > 0:
        W_L = _herm(W_L / count)
    return W_L


def _compute_spd_riemannian_means(f_sub: np.ndarray, f0: float, R_sub: np.ndarray, eps: float = 2e-3) -> dict:
    df_abs = np.abs(f_sub - f0)
    R_off = R_sub[df_abs > 1e-6] if int(np.sum(df_abs > 1e-6)) >= 2 else R_sub
    K, n_A, _ = R_off.shape
    H_list = np.einsum("kji,kjl->kil", R_off.conj(), R_off)
    H_arith = _herm(np.mean(H_list, axis=0))

    log_sum = np.zeros((n_A, n_A), dtype=np.complex128)
    for k in range(K):
        ev, Q = np.linalg.eigh(_herm(H_list[k]))
        ev = np.maximum(ev, 0.0) + eps
        log_sum += (Q * np.log(ev)[None, :]) @ Q.conj().T

    L_mean = _herm(log_sum / K)
    ev_l, Q_l = np.linalg.eigh(L_mean)
    H_logE = _herm((Q_l * np.exp(ev_l)[None, :]) @ Q_l.conj().T)
    return {"H_arith": H_arith, "H_logE": H_logE}


def _interior_subspace(M_ap: np.ndarray, is_partial_ap: bool, thresh: float = 0.65) -> np.ndarray:
    n_A = M_ap.shape[0]
    if not is_partial_ap:
        return np.eye(n_A, dtype=np.complex128)
    ap_ev, ap_ec = np.linalg.eigh(_herm(M_ap))
    n_keep = max(5, int(np.sum(ap_ev < thresh)))
    return ap_ec[:, :n_keep]


def _dual_gated_modal_dark_operator(
    W_H: np.ndarray,
    H_logE: np.ndarray,
    W_L: np.ndarray,
    H_off: np.ndarray,
    M_ap: np.ndarray,
    is_partial_ap: bool,
    tau_abs_off: float = 0.095,
    deadzone: float = 0.05,
) -> tuple[np.ndarray, float]:
    U_int = _interior_subspace(M_ap, is_partial_ap, thresh=0.65)

    def _one(Op: np.ndarray, tau_rel: float) -> tuple[np.ndarray, float]:
        Op_int = _herm(U_int.conj().T @ Op @ U_int)
        ev, Q_int = np.linalg.eigh(Op_int)
        ev = np.maximum(ev, 0.0)
        ref75 = float(np.percentile(ev, 75))
        if ref75 < 1e-8:
            return np.zeros_like(Op), 0.0
        rel = ev / ref75
        d_rel = np.clip((tau_rel - rel) / max(tau_rel, 1e-6), 0.0, 1.0)
        Q = U_int @ Q_int
        flux_off = np.maximum(np.real(np.sum(Q.conj() * (H_off @ Q), axis=0)), 0.0)
        d_abs = np.clip((tau_abs_off - flux_off) / max(tau_abs_off, 1e-6), 0.0, 1.0)
        raw = (d_rel * d_abs) ** 1.15
        deficit = np.clip((raw - deadzone) / max(1.0 - deadzone, 1e-6), 0.0, 1.0)
        return _herm((Q * deficit[None, :]) @ Q.conj().T), float(np.max(deficit))

    M_hk, d_hk = _one(W_H, 0.36)
    M_le, d_le = _one(H_logE, 0.38)
    M_lw, d_lw = _one(W_L, 0.42)
    M_mod = _herm(0.45 * M_hk + 0.30 * M_le + 0.25 * M_lw)
    return M_mod, max(d_hk, d_le, d_lw)


def _build_reciprocal_hankel_confocal_shadow(
    R_sub: np.ndarray,
    f_sub: np.ndarray,
    f0: float,
    W_H: np.ndarray,
    H_coda: np.ndarray,
    H_off: np.ndarray,
    geom: dict,
    contrast_thresh: float = 0.47,
    ramp_width: float = 0.26,
    abs_flux_cap: float = 0.38,
) -> tuple[np.ndarray, float, dict]:
    n_A = geom["n_A"]
    ny = geom["ny"]
    h = geom["h"]
    W = ny * h
    c0 = geom["c0"]
    lam0 = geom["lam0"]
    V_A0 = geom["V_A0"]
    prop_indices = geom["prop_indices"]

    if geom["transducer_y"] is not None:
        y_min = float(np.min(geom["transducer_y"]))
        y_max = float(np.max(geom["transducer_y"]))
        margin_y = 0.15 * lam0
    else:
        y_min = 0.0
        y_max = W
        margin_y = 0.20 * lam0

    x_depths_lam = np.linspace(1.6, 5.8, 9)
    ny_img = 32
    x_grid = x_depths_lam * lam0
    y_grid = np.linspace(y_min + margin_y, y_max - margin_y, ny_img)
    nx_i, ny_i = len(x_grid), len(y_grid)
    dy_img = float(y_grid[1] - y_grid[0])

    K_loc = np.exp(-0.5 * ((y_grid[:, None] - y_grid[None, :]) / (0.35 * lam0)) ** 2)
    K_loc /= np.sum(K_loc, axis=0, keepdims=True)

    m_vals = prop_indices.astype(np.float64)
    ky = m_vals * np.pi / W
    c_m = np.full_like(m_vals, np.sqrt(2.0 / W))
    c_m[m_vals == 0] = np.sqrt(1.0 / W)
    Phi_img = np.cos(np.outer(y_grid, ky)) * c_m[None, :]

    def _compute_U_foc(freq_val: float) -> np.ndarray:
        kf = 2.0 * np.pi * freq_val / c0
        kx_sq = kf ** 2 - ky ** 2
        prop = kx_sq > (0.10 * kf) ** 2
        kx = np.zeros_like(ky)
        kx[prop] = np.sqrt(kx_sq[prop])
        amp = np.zeros_like(ky)
        amp[prop] = np.sqrt(kx[prop] / kf)
        phase_x = np.exp(1j * np.outer(x_grid, kx)) * amp[None, :]
        A_modes = phase_x[:, None, :] * Phi_img[None, :, :]
        A_port = A_modes[:, :, :n_A] if V_A0 is None else np.tensordot(A_modes, V_A0, axes=([2], [0]))
        U = A_port.conj()
        U /= np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-12)
        return U

    U0 = _compute_U_foc(f0)
    U_all = np.stack([_compute_U_foc(float(fk)) for fk in f_sub], axis=0)

    tr_h = max(float(np.real(np.trace(W_H))), 1e-12)
    tr_c = max(float(np.real(np.trace(H_coda))), 1e-12)
    H_hc = _herm(0.55 * (W_H / tr_h) + 0.45 * (H_coda / tr_c))

    I_conf = np.zeros((nx_i, ny_i), dtype=np.float64)
    V_conf = np.zeros((nx_i, ny_i), dtype=np.float64)
    C_hc = np.zeros((nx_i, ny_i), dtype=np.float64)
    F_abs = np.zeros((nx_i, ny_i), dtype=np.float64)

    for ix in range(nx_i):
        Ux = U_all[:, ix, :, :]
        Rf = Ux @ R_sub @ np.swapaxes(Ux, 1, 2)
        I_conf[ix] = np.sum(K_loc * np.mean(np.abs(Rf) ** 2, axis=0), axis=0)
        dRf = Rf - np.mean(Rf, axis=0, keepdims=True)
        V_conf[ix] = np.sum(K_loc * np.mean(np.abs(dRf) ** 2, axis=0), axis=0)

        U0x = U0[ix]
        C_hc[ix] = np.maximum(np.real(np.sum(U0x.conj() * (U0x @ H_hc.T), axis=1)), 0.0)
        F_abs[ix] = np.maximum(np.real(np.sum(U0x.conj() * (U0x @ H_off.T), axis=1)), 0.0)

    sig_x = 0.75 * lam0 / max(float(x_grid[1] - x_grid[0]), 1e-9)
    sig_y = 0.32 * lam0 / max(dy_img, 1e-9)
    I_s = gaussian_filter(I_conf, sigma=(sig_x, sig_y), mode="nearest")
    V_s = gaussian_filter(V_conf, sigma=(sig_x, sig_y), mode="nearest")
    C_s = gaussian_filter(C_hc, sigma=(sig_x, sig_y), mode="nearest")
    F_s = gaussian_filter(F_abs, sigma=(sig_x, sig_y), mode="nearest")

    if float(np.percentile(I_s, 85)) < 1e-5:
        return np.zeros((n_A, n_A), dtype=np.complex128), 0.0, {"min_rel": 1.0, "max_shadow": 0.0}

    def _norm_depth(arr: np.ndarray) -> np.ndarray:
        refs = np.percentile(arr, 85, axis=1, keepdims=True)
        return np.clip(arr / np.maximum(refs, 1e-9), 1e-6, 10.0)

    act_2d = (_norm_depth(I_s) ** 0.35) * (_norm_depth(V_s) ** 0.35) * (_norm_depth(C_s) ** 0.30)
    rel_act = act_2d / np.maximum(np.percentile(act_2d, 85, axis=1, keepdims=True), 1e-9)
    min_rel = float(np.min(rel_act))

    w_rel = np.clip((contrast_thresh - rel_act) / ramp_width, 0.0, 1.0) ** 1.2
    abs_gate = np.clip((abs_flux_cap - F_s) / max(0.35 * abs_flux_cap, 1e-6), 0.0, 1.0)
    W_shadow = w_rel * abs_gate
    max_shadow = float(np.max(W_shadow))

    n_pix = nx_i * ny_i
    U0_flat = U0.reshape(n_pix, n_A)
    M_shadow = ((U0_flat.T * W_shadow.ravel()[None, :]) @ U0_flat.conj()) * (n_A / float(n_pix))
    return _herm(M_shadow), max_shadow, {
        "min_rel": min_rel, "max_shadow": max_shadow,
        "x_grid": x_grid, "y_grid": y_grid, "W_shadow": W_shadow,
    }


# ---------------------------------------------------------------------------
# Exported Verified Zero-Shot Blind Selectors
# ---------------------------------------------------------------------------

def wm29_lie_trotter(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: Optional[float] = None,
) -> tuple[np.ndarray, bool]:
    """WM-29: Lie-Trotter Quantum-Channel Transmission Operator on the Riemannian SPD Cone:
        T_LT = exp(-L_dark / 2) @ exp(-alpha * H_sd) @ exp(-L_dark / 2).
    Returns (u_opt, observable_bool)."""
    bw = float(data.get("bw_frac", 0.15)) if bw_frac is None else float(bw_frac)
    geom = get_front_geometry(data)
    f_sub, R_sub, s0 = slice_band(geom["freqs"], geom["idx0"], R_band_meas, bw)
    R0 = R_sub[s0]
    H0 = _herm(R0.conj().T @ R0)
    M_ap = build_front_aperture_penalty(geom)
    is_part = geom["V_A0"] is not None

    obs, mean_rp, _ = check_observability(R_sub)
    co = _compute_causal_operators(f_sub, geom["f0"], R_sub, R0)
    W_L = _compute_loewner_gramian(f_sub, geom["f0"], R_sub)
    spd = _compute_spd_riemannian_means(f_sub, geom["f0"], R_sub, eps=2e-3)
    H_off = spd["H_arith"]

    M_sh, max_sh, _ = _build_reciprocal_hankel_confocal_shadow(
        R_sub, f_sub, geom["f0"], co["W_H"], co["H_coda"], H_off, geom,
        contrast_thresh=0.47, ramp_width=0.26, abs_flux_cap=0.38,
    )
    M_mod, md = _dual_gated_modal_dark_operator(
        co["W_H"], spd["H_logE"], W_L, H_off, M_ap, is_part, tau_abs_off=0.095, deadzone=0.06
    )

    L_dark = _herm(6.2 * M_sh + 3.8 * M_mod + 2.5 * M_ap)
    K_surv = _spd_expm_neg(L_dark, scale=0.5)
    pkt_ev = float(np.clip(max(max_sh / 0.15, md / 0.24), 0.0, 1.0))
    H_vg = co["build_vg"](2.2 - 0.55 * pkt_ev, P_clean_sqrt=K_surv)

    c_vg = 0.95 - 0.72 * pkt_ev
    c_sd = 0.65 - 0.15 * pkt_ev
    H_broad = _herm(0.40 * co["H_bb"] + 0.35 * co["H_bures"] + 0.25 * co["H_gauss"])
    H_sd = _herm((H0 + c_vg * H_vg + c_sd * H_broad) / (1.0 + c_vg + c_sd))

    alpha = 2.4 / max(mean_rp, 0.14)
    T_LT = _herm(K_surv @ _spd_expm_neg(H_sd, scale=alpha) @ K_surv)
    u = np.linalg.eigh(T_LT)[1][:, -1]
    return u / max(float(np.linalg.norm(u)), 1e-12), bool(obs)


def wm16_zero_grid_bl(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: Optional[float] = None,
) -> tuple[np.ndarray, bool]:
    """WM-16: Pure Zero-Grid Beer-Lambert Matrix-Exponential Generalized Pencil
        (H_sd + delta * I) u = mu * exp(-L_dark_modal) u.
    100% refraction-invariant (zero spatial grid). Returns (u_opt, observable_bool)."""
    bw = float(data.get("bw_frac", 0.15)) if bw_frac is None else float(bw_frac)
    geom = get_front_geometry(data)
    f_sub, R_sub, s0 = slice_band(geom["freqs"], geom["idx0"], R_band_meas, bw)
    R0 = R_sub[s0]
    H0 = _herm(R0.conj().T @ R0)
    M_ap = build_front_aperture_penalty(geom)
    is_part = geom["V_A0"] is not None

    obs, mean_rp, _ = check_observability(R_sub)
    co = _compute_causal_operators(f_sub, geom["f0"], R_sub, R0)
    W_L = _compute_loewner_gramian(f_sub, geom["f0"], R_sub)
    spd = _compute_spd_riemannian_means(f_sub, geom["f0"], R_sub, eps=2e-3)

    M_mod, md = _dual_gated_modal_dark_operator(
        co["W_H"], spd["H_logE"], W_L, spd["H_arith"], M_ap, is_part, tau_abs_off=0.095, deadzone=0.05
    )

    L_dark = _herm(4.2 * M_mod + 1.8 * M_ap)
    S_surv = _spd_expm_neg(L_dark, scale=1.0)
    S_sqrt = _spd_expm_neg(L_dark, scale=0.5)

    pkt_ev = float(np.clip(md / 0.25, 0.0, 1.0))
    H_vg = co["build_vg"](2.2 - 0.5 * pkt_ev, P_clean_sqrt=S_sqrt)
    c_vg = 0.85 - 0.50 * pkt_ev
    c_g = 0.55 - 0.30 * pkt_ev
    H_sd = _herm((H0 + c_vg * H_vg + c_g * co["H_gauss"]) / (1.0 + c_vg + c_g))

    delta = 0.22 * max(mean_rp, 0.10)
    A = _herm(H_sd + delta * np.eye(geom["n_A"], dtype=np.complex128))
    u = sla.eigh(A, S_surv)[1][:, 0]
    return u / max(float(np.linalg.norm(u)), 1e-12), bool(obs)


def sp14_dual_gated_bh(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """SP-14: Self-Regulated Virtual-Gain + Dual-Gated Off-Frequency Spectral Black-Hole Rejection.
    Pure zero-grid spectral operator. Returns (u_opt, observable_bool)."""
    geom = get_front_geometry(data)
    f_sub, R_sub, s0 = slice_band(geom["freqs"], geom["idx0"], R_band_meas, bw_frac)
    df = float(geom["freqs"][1] - geom["freqs"][0]) if len(geom["freqs"]) > 1 else 0.015 * geom["f0"]
    R0 = R_sub[s0]
    H0 = _herm(R0.conj().T @ R0)
    M_ap = build_front_aperture_penalty(geom)
    obs, _, _ = check_observability(R_sub)

    K_sub = len(f_sub)
    if K_sub >= 7:
        win = np.hanning(K_sub)
    elif K_sub >= 3:
        win = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(K_sub) / (K_sub - 1))
    else:
        win = np.ones(K_sub)
    w_norm = win / np.sum(win)
    t_max = 0.55 / max(df, 1.0)
    t_grid = np.linspace(0.0, t_max, 96)
    dt = float(t_grid[1] - t_grid[0])
    phase_inv = np.exp(-2j * np.pi * np.outer(t_grid, f_sub - geom["f0"]))
    R_env_t = np.tensordot(phase_inv * w_norm[None, :], R_sub, axes=([1], [0]))
    R_vg = np.tensordot(np.exp((2.2 / t_max) * t_grid) * dt, R_env_t, axes=([0], [0]))
    scale_vg = float(np.linalg.norm(R0, "fro")) / max(float(np.linalg.norm(R_vg, "fro")), 1e-12)
    H_vg = _herm((R_vg.conj().T @ R_vg) * (scale_vg ** 2))

    df_abs = np.abs(f_sub - geom["f0"])
    R_off = R_sub[df_abs > 1e-6] if int(np.sum(df_abs > 1e-6)) >= 2 else R_sub
    H_off = _herm(np.mean(np.einsum("kji,kjl->kil", R_off.conj(), R_off), axis=0))

    U_int = _interior_subspace(M_ap, geom["V_A0"] is not None, thresh=0.65)
    H_int = _herm(U_int.conj().T @ H_off @ U_int)
    evals, evecs = np.linalg.eigh(H_int)
    evals = np.maximum(evals, 0.0)
    ref75 = float(np.percentile(evals, 75))
    if ref75 < 1e-5:
        M_bh, md = np.zeros_like(H0), 0.0
    else:
        d_rel = np.clip((0.38 - evals / ref75) / 0.38, 0.0, 1.0)
        d_abs = np.clip((0.072 - evals) / 0.072, 0.0, 1.0)
        deficit = (d_rel * d_abs) ** 1.25
        md = float(np.max(deficit))
        Q = U_int @ evecs
        M_bh = _herm((Q * deficit[None, :]) @ Q.conj().T)

    beta_vg = 0.42 / (1.0 + 3.0 * md)
    H_tot = _herm((1.0 - beta_vg) * H0 + beta_vg * H_vg + 0.35 * M_ap + 0.90 * M_bh)
    u = np.linalg.eigh(H_tot)[1][:, 0]
    return u / max(float(np.linalg.norm(u)), 1e-12), bool(obs)


def hy11_fused_two_pass(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """HY-11: 2-Pass Clean-Corridor Subspace Projection + Fused Confocal/Spectral BH + Short-Dwell.
    Returns (u_opt, observable_bool)."""
    geom = get_front_geometry(data)
    f_sub, R_sub, s0 = slice_band(geom["freqs"], geom["idx0"], R_band_meas, bw_frac)
    R0 = R_sub[s0]
    H0 = _herm(R0.conj().T @ R0)
    H_bb = _herm(np.mean(np.einsum("kji,kjl->kil", R_sub.conj(), R_sub), axis=0))
    n_A = geom["n_A"]

    obs, mean_rp, _ = check_observability(R_sub)
    M_ap = build_front_aperture_penalty(geom)
    co = _compute_causal_operators(f_sub, geom["f0"], R_sub, R0)
    spd = _compute_spd_riemannian_means(f_sub, geom["f0"], R_sub, eps=2e-3)
    H_off = spd["H_arith"]

    M_sh, max_sh, _ = _build_reciprocal_hankel_confocal_shadow(
        R_sub, f_sub, geom["f0"], co["W_H"], co["H_coda"], H_off, geom,
        contrast_thresh=0.47, ramp_width=0.26, abs_flux_cap=0.40,
    )

    U_int = _interior_subspace(M_ap, geom["V_A0"] is not None, thresh=0.65)
    H_int = _herm(U_int.conj().T @ H_off @ U_int)
    evals, evecs = np.linalg.eigh(H_int)
    evals = np.maximum(evals, 0.0)
    ref75 = float(np.percentile(evals, 75))
    if ref75 < 1e-5:
        M_bh, max_bh = np.zeros_like(H0), 0.0
    else:
        d_rel = np.clip((0.38 - evals / ref75) / 0.38, 0.0, 1.0)
        d_abs = np.clip((0.072 - evals) / 0.072, 0.0, 1.0)
        deficit = (d_rel * d_abs) ** 1.25
        Q = U_int @ evecs
        M_bh_raw = _herm((Q * deficit[None, :]) @ Q.conj().T)
        ev_b, ec_b = np.linalg.eigh(M_bh_raw)
        ev_b_clean = np.clip((ev_b - 0.08) / 0.92, 0.0, 1.0)
        M_bh = _herm((ec_b * ev_b_clean[None, :]) @ ec_b.conj().T)
        max_bh = float(np.max(ev_b_clean))

    pkt_ev = float(np.clip(max(max_sh / 0.16, max_bh / 0.18), 0.0, 1.0))
    c_vg_eff = 1.0 + (0.12 - 1.0) * pkt_ev
    c_bb_eff = 0.50 * (1.0 - pkt_ev)
    gamma_eff = 2.2 + (1.6 - 2.2) * pkt_ev
    H_vg = co["build_vg"](gamma_eff)
    H_refl = _herm((H0 + c_vg_eff * H_vg + c_bb_eff * H_bb) / (1.0 + c_vg_eff + c_bb_eff))

    scale_sh = max(mean_rp, 0.12) / 0.20
    M_pocket = _herm((2.2 * scale_sh) * M_sh + 0.85 * M_bh)

    if pkt_ev > 0.2:
        ev_p, ec_p = np.linalg.eigh(M_pocket)
        n_clean = max(max(5, n_A // 3), int(np.sum(ev_p < 0.45)))
        U_clean = ec_p[:, :n_clean]
    else:
        U_clean = np.eye(n_A, dtype=np.complex128)

    H_full = _herm(H_refl + 0.35 * M_ap + M_pocket)
    u_sub = np.linalg.eigh(_herm(U_clean.conj().T @ H_full @ U_clean))[1][:, 0]
    u = U_clean @ u_sub
    return u / max(float(np.linalg.norm(u)), 1e-12), bool(obs)


def wm24_freq_agile(
    R_band: np.ndarray,
    freqs: np.ndarray,
    idx0: Optional[int] = None,
    M_ap: Optional[np.ndarray] = None,
    freq_agile: bool = True,
) -> tuple[np.ndarray, int, bool]:
    """WM-24-FA: Dimension-Agnostic Zero-Grid Lie-Trotter Frequency-Agile (f*, u*) Selector.
    Works identically for 2D waveguides and 3D 4x4 (16-port) or 8x8 (64-port) clinical arrays.
    Returns (u_opt, best_freq_idx, observable_bool)."""
    K, n_A, _ = R_band.shape
    k0 = K // 2 if idx0 is None else int(idx0)
    f0 = float(freqs[k0])
    M_ap_u = np.zeros((n_A, n_A), dtype=np.complex128) if M_ap is None else _herm(M_ap)
    obs, mean_rp, _ = check_observability(R_band)

    H_all = np.einsum("kji,kjl->kil", R_band.conj(), R_band)
    H_bb = _herm(np.mean(H_all, axis=0))

    ev, Q = np.linalg.eigh(H_bb)
    ev = np.maximum(ev, 0.0)
    r75 = float(np.percentile(ev, 75))
    if r75 > 1e-6:
        d_rel = np.clip((0.38 - ev / r75) / 0.38, 0.0, 1.0)
        d_abs = np.clip((0.095 - ev) / 0.095, 0.0, 1.0)
        d = np.clip(((d_rel * d_abs) ** 1.15 - 0.05) / 0.95, 0.0, 1.0)
        M_mod = _herm((Q * d[None, :]) @ Q.conj().T)
    else:
        M_mod = np.zeros_like(H_bb)

    L_dark = _herm(4.0 * M_mod + 2.8 * M_ap_u)
    K_surv = _spd_expm_neg(L_dark, scale=0.5)
    alpha = 2.4 / max(mean_rp, 0.14)

    cand_ks = list(range(1, K - 1)) if (freq_agile and K >= 3) else [k0]
    best_sc, best_u, best_k = -1.0, np.zeros(n_A, dtype=np.complex128), k0
    for k in cand_ks:
        df_k = (freqs - freqs[k]) / max(f0, 1.0)
        wg = np.exp(-0.5 * (df_k / 0.032) ** 2)
        wg /= max(float(np.sum(wg)), 1e-12)
        H_sd = _herm(0.65 * H_all[k] + 0.35 * np.tensordot(wg, H_all, axes=([0], [0])))
        T_LT = _herm(K_surv @ _spd_expm_neg(H_sd, scale=alpha) @ K_surv)
        ev_t, Q_t = np.linalg.eigh(T_LT)
        if float(ev_t[-1]) > best_sc:
            best_sc, best_u, best_k = float(ev_t[-1]), Q_t[:, -1], k
    return best_u / max(float(np.linalg.norm(best_u)), 1e-12), int(best_k), bool(obs)
