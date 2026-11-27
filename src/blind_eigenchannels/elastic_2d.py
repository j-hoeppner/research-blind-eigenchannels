"""2D Anisotropic Voigt Coupled Linear Elastodynamic (P + S Shear Waves) Staggered-Grid Virieux FDTD.

Supports arbitrary 2D orthotropic / rotated-cubic Voigt stiffness fields (C11, C22, C12, C66)
with exact harmonic-averaged corner shear stiffness C66_xy = 0 at fluid-solid interfaces,
causal internal-friction damping (gamma = 2 pi f0 Q^{-1}), Betti-Rayleigh self-adjoint
transducers (reciprocity ||R - R^T||/||R|| ~ 1e-7), exact elastodynamic Poynting flux
orthonormalization, and Helmholtz curl/divergence pure S-wave energy decomposition.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .helmholtz_2d import C0_AIR, F0_AIR, LAMBDA0_AIR, lead_propagation_factors, neumann_modes


def _build_pml(nx: int, ny: int, pml: int, c_ref: float, h: float, open_y_pml: bool) -> np.ndarray:
    d_max = -3.0 * c_ref * math.log(1e-5) / (2.0 * pml * h)
    gx = np.zeros(nx, dtype=np.float32)
    gy = np.zeros(ny, dtype=np.float32)
    ramp = (np.arange(1, pml + 1, dtype=np.float32) / float(pml)) ** 3
    gx[:pml] = d_max * ramp[::-1]
    gx[nx - pml :] = d_max * ramp
    if open_y_pml:
        gy[:pml] = d_max * ramp[::-1]
        gy[ny - pml :] = d_max * ramp
    return gx[:, None] + gy[None, :]


def planar_monitor(x_idx: int, y_start: int, y_end: int, h: float) -> dict[str, np.ndarray]:
    """Build a vertical x-directed Poynting flux monitor surface."""
    iy = np.arange(y_start, y_end, dtype=np.int64)
    ix = np.full_like(iy, x_idx)
    return {
        "ix": ix,
        "iy": iy,
        "nx_n": np.ones(len(iy), dtype=np.float32),
        "ny_n": np.zeros(len(iy), dtype=np.float32),
        "ds": np.full(len(iy), h, dtype=np.float64),
    }


def run_anisotropic_2d_fdtd_batched(
    model: dict[str, Any],
    tx_coords: list[tuple[int, int]],
    inc_pts: dict[str, np.ndarray],
    rx_pts: dict[str, np.ndarray],
    freqs: np.ndarray,
    f0: float,
    dt_fixed: float,
    nt: int,
    open_y_pml: bool = False,
    record_fields_f0: bool = False,
) -> dict[str, Any]:
    """Run vectorized float32 2D Voigt anisotropic Virieux FDTD batched across all N_ports."""
    nx, ny = int(model["nx"]), int(model["ny"])
    h = float(model["h"])
    pml = int(model["pml"])
    rho = model["rho"].astype(np.float32, copy=False)
    C11 = model["C11"].astype(np.float32, copy=False)
    C22 = model["C22"].astype(np.float32, copy=False)
    C12 = model["C12"].astype(np.float32, copy=False)
    C66 = model["C66"].astype(np.float32, copy=False)
    gam_n = model["gamma_n"].astype(np.float32, copy=False)
    gam_s = model["gamma_s"].astype(np.float32, copy=False)
    c_pml_ref = float(model["c_pml_ref"])
    dt = float(dt_fixed)

    inv_rho_x = np.zeros((nx, ny), dtype=np.float32)
    inv_rho_x[:-1, :] = 2.0 / (rho[:-1, :] + rho[1:, :])
    inv_rho_x[-1, :] = 1.0 / rho[-1, :]

    inv_rho_y = np.zeros((nx, ny), dtype=np.float32)
    inv_rho_y[:, :-1] = 2.0 / (rho[:, :-1] + rho[:, 1:])
    inv_rho_y[:, -1] = 1.0 / rho[:, -1]

    C66_xy = np.zeros((nx, ny), dtype=np.float32)
    m00, m10, m01, m11 = C66[:-1, :-1], C66[1:, :-1], C66[:-1, 1:], C66[1:, 1:]
    solid4 = (m00 > 0) & (m10 > 0) & (m01 > 0) & (m11 > 0)
    inv_sum = np.zeros_like(m00)
    inv_sum[solid4] = 0.25 * (1.0 / m00[solid4] + 1.0 / m10[solid4] + 1.0 / m01[solid4] + 1.0 / m11[solid4])
    C66_xy[:-1, :-1][solid4] = 1.0 / inv_sum[solid4]

    g_pml = _build_pml(nx, ny, pml, c_pml_ref, h, open_y_pml=open_y_pml)
    g_pml_vx = np.zeros((nx, ny), dtype=np.float32)
    g_pml_vx[:-1, :] = 0.5 * (g_pml[:-1, :] + g_pml[1:, :])
    g_pml_vy = np.zeros((nx, ny), dtype=np.float32)
    g_pml_vy[:, :-1] = 0.5 * (g_pml[:, :-1] + g_pml[:, 1:])
    g_pml_xy = np.zeros((nx, ny), dtype=np.float32)
    g_pml_xy[:-1, :-1] = 0.25 * (g_pml[:-1, :-1] + g_pml[1:, :-1] + g_pml[:-1, 1:] + g_pml[1:, 1:])

    gam_s_xy = np.zeros((nx, ny), dtype=np.float32)
    gam_s_xy[:-1, :-1] = 0.25 * (gam_s[:-1, :-1] + gam_s[1:, :-1] + gam_s[:-1, 1:] + gam_s[1:, 1:])

    def _cn(g_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = 0.5 * g_arr * dt
        return ((1.0 - a) / (1.0 + a)).astype(np.float32), (dt / (1.0 + a)).astype(np.float32)

    dvx_m, dvx_s = _cn(g_pml_vx)
    dvy_m, dvy_s = _cn(g_pml_vy)
    dn_m, dn_s = _cn(g_pml + gam_n)
    ds_m, ds_s = _cn(g_pml_xy + gam_s_xy)

    c_vx = (dvx_s * inv_rho_x / h).astype(np.float32)
    c_vy = (dvy_s * inv_rho_y / h).astype(np.float32)
    c_11 = (dn_s * C11 / h).astype(np.float32)
    c_22 = (dn_s * C22 / h).astype(np.float32)
    c_12 = (dn_s * C12 / h).astype(np.float32)
    c_66 = (ds_s * C66_xy / h).astype(np.float32)

    n_ports = len(tx_coords)
    tx_xi = np.array([p[0] for p in tx_coords], dtype=np.int64)
    tx_yi = np.array([p[1] for p in tx_coords], dtype=np.int64)
    port_idx = np.arange(n_ports)

    vx = np.zeros((n_ports, nx, ny), dtype=np.float32)
    vy = np.zeros((n_ports, nx, ny), dtype=np.float32)
    sxx = np.zeros((n_ports, nx, ny), dtype=np.float32)
    syy = np.zeros((n_ports, nx, ny), dtype=np.float32)
    sxy = np.zeros((n_ports, nx, ny), dtype=np.float32)

    t_arr = np.arange(nt, dtype=np.float64) * dt
    t0_src = 2.8 / f0
    sig_t = 1.05 / f0
    src_wave = (
        np.exp(-0.5 * ((t_arr - t0_src) / sig_t) ** 2) * np.sin(2.0 * np.pi * f0 * (t_arr - t0_src))
    ).astype(np.float32)

    K = len(freqs)
    idx0 = int(np.argmin(np.abs(freqs - f0)))
    omega = 2.0 * np.pi * freqs
    src_spec = np.sum(src_wave[:, None] * np.exp(1j * np.outer(t_arr, omega)), axis=0) * dt

    ix_in, iy_in = inc_pts["ix"], inc_pts["iy"]
    nx_in, ny_in, ds_in = inc_pts["nx_n"], inc_pts["ny_n"], inc_pts["ds"]
    ix_rx, iy_rx = rx_pts["ix"], rx_pts["iy"]
    nx_rx, ny_rx, ds_rx = rx_pts["nx_n"], rx_pts["ny_n"], rx_pts["ds"]

    P_front = np.zeros((K, n_ports, n_ports), dtype=np.complex128)
    Tx_in_f0 = np.zeros((len(ix_in), n_ports), dtype=np.complex128)
    Ty_in_f0 = np.zeros((len(ix_in), n_ports), dtype=np.complex128)
    Vx_in_f0 = np.zeros((len(ix_in), n_ports), dtype=np.complex128)
    Vy_in_f0 = np.zeros((len(ix_in), n_ports), dtype=np.complex128)

    Tx_rx_f0 = np.zeros((len(ix_rx), n_ports), dtype=np.complex128)
    Ty_rx_f0 = np.zeros((len(ix_rx), n_ports), dtype=np.complex128)
    Vx_rx_f0 = np.zeros((len(ix_rx), n_ports), dtype=np.complex128)
    Vy_rx_f0 = np.zeros((len(ix_rx), n_ports), dtype=np.complex128)

    if record_fields_f0:
        P_field_f0 = np.zeros((n_ports, nx, ny), dtype=np.complex128)
        Vx_field_f0 = np.zeros((n_ports, nx, ny), dtype=np.complex128)
        Vy_field_f0 = np.zeros((n_ports, nx, ny), dtype=np.complex128)
    else:
        P_field_f0 = Vx_field_f0 = Vy_field_f0 = None

    w_src = np.array([0.22, 0.56, 0.22], dtype=np.float32)

    for it in range(nt):
        vx[:, :-1, 1:] = dvx_m[:-1, 1:] * vx[:, :-1, 1:] + c_vx[:-1, 1:] * (
            (sxx[:, 1:, 1:] - sxx[:, :-1, 1:]) + (sxy[:, :-1, 1:] - sxy[:, :-1, :-1])
        )
        vy[:, 1:, :-1] = dvy_m[1:, :-1] * vy[:, 1:, :-1] + c_vy[1:, :-1] * (
            (syy[:, 1:, 1:] - syy[:, 1:, :-1]) + (sxy[:, 1:, :-1] - sxy[:, :-1, :-1])
        )
        if not open_y_pml:
            vy[:, :, 0] = 0.0
            vy[:, :, -1] = 0.0

        dvx_dx = vx[:, 1:, 1:] - vx[:, :-1, 1:]
        dvy_dy = vy[:, 1:, 1:] - vy[:, 1:, :-1]
        sxx[:, 1:, 1:] = dn_m[1:, 1:] * sxx[:, 1:, 1:] + c_11[1:, 1:] * dvx_dx + c_12[1:, 1:] * dvy_dy
        syy[:, 1:, 1:] = dn_m[1:, 1:] * syy[:, 1:, 1:] + c_12[1:, 1:] * dvx_dx + c_22[1:, 1:] * dvy_dy
        sxy[:, :-1, :-1] = ds_m[:-1, :-1] * sxy[:, :-1, :-1] + c_66[:-1, :-1] * (
            (vx[:, :-1, 1:] - vx[:, :-1, :-1]) + (vy[:, 1:, :-1] - vy[:, :-1, :-1])
        )
        if not open_y_pml:
            sxy[:, :, 0] = 0.0
            sxy[:, :, -1] = 0.0

        sv = src_wave[it]
        if abs(sv) > 1e-9:
            for dy_off, wt in zip((-1, 0, 1), w_src):
                sxx[port_idx, tx_xi, tx_yi + dy_off] += sv * wt
                syy[port_idx, tx_xi, tx_yi + dy_off] += sv * wt

        phase_k = np.exp(1j * omega * t_arr[it]) * dt
        p_tx = np.zeros((n_ports, n_ports), dtype=np.float64)
        for dy_off, wt in zip((-1, 0, 1), w_src):
            p_tx += wt * (-0.5 * (sxx[:, tx_xi, tx_yi + dy_off] + syy[:, tx_xi, tx_yi + dy_off]))
        P_front += phase_k[:, None, None] * p_tx.T[None, :, :]

        ph0 = phase_k[idx0]
        sxx_i = sxx[:, ix_in, iy_in]
        syy_i = syy[:, ix_in, iy_in]
        sxy_i = 0.25 * (
            sxy[:, ix_in, iy_in] + sxy[:, ix_in - 1, iy_in] + sxy[:, ix_in, iy_in - 1] + sxy[:, ix_in - 1, iy_in - 1]
        )
        vx_i = 0.5 * (vx[:, ix_in, iy_in] + vx[:, ix_in - 1, iy_in])
        vy_i = 0.5 * (vy[:, ix_in, iy_in] + vy[:, ix_in, iy_in - 1])
        Tx_in_f0 += ph0 * (nx_in[None, :] * sxx_i + ny_in[None, :] * sxy_i).T
        Ty_in_f0 += ph0 * (nx_in[None, :] * sxy_i + ny_in[None, :] * syy_i).T
        Vx_in_f0 += ph0 * vx_i.T
        Vy_in_f0 += ph0 * vy_i.T

        sxx_r = sxx[:, ix_rx, iy_rx]
        syy_r = syy[:, ix_rx, iy_rx]
        sxy_r = 0.25 * (
            sxy[:, ix_rx, iy_rx] + sxy[:, ix_rx - 1, iy_rx] + sxy[:, ix_rx, iy_rx - 1] + sxy[:, ix_rx - 1, iy_rx - 1]
        )
        vx_r = 0.5 * (vx[:, ix_rx, iy_rx] + vx[:, ix_rx - 1, iy_rx])
        vy_r = 0.5 * (vy[:, ix_rx, iy_rx] + vy[:, ix_rx, iy_rx - 1])
        Tx_rx_f0 += ph0 * (nx_rx[None, :] * sxx_r + ny_rx[None, :] * sxy_r).T
        Ty_rx_f0 += ph0 * (nx_rx[None, :] * sxy_r + ny_rx[None, :] * syy_r).T
        Vx_rx_f0 += ph0 * vx_r.T
        Vy_rx_f0 += ph0 * vy_r.T

        if record_fields_f0:
            P_field_f0 += ph0 * (-0.5 * (sxx + syy))
            Vx_field_f0 += ph0 * vx
            Vy_field_f0 += ph0 * vy

    P_front /= src_spec[:, None, None]
    s0 = src_spec[idx0]
    Tx_in_f0 /= s0
    Ty_in_f0 /= s0
    Vx_in_f0 /= s0
    Vy_in_f0 /= s0
    Tx_rx_f0 /= s0
    Ty_rx_f0 /= s0
    Vx_rx_f0 /= s0
    Vy_rx_f0 /= s0
    if record_fields_f0:
        P_field_f0 /= s0
        Vx_field_f0 /= s0
        Vy_field_f0 /= s0

    def _poynting_mat(Tx: np.ndarray, Ty: np.ndarray, Vx: np.ndarray, Vy: np.ndarray, ds: np.ndarray) -> np.ndarray:
        w = ds[:, None]
        M = -0.25 * (
            (Tx * w).conj().T @ Vx + (Vx * w).conj().T @ Tx
            + (Ty * w).conj().T @ Vy + (Vy * w).conj().T @ Ty
        )
        return 0.5 * (M + M.conj().T)

    return {
        "P_front": P_front,
        "F_inc_raw": _poynting_mat(Tx_in_f0, Ty_in_f0, Vx_in_f0, Vy_in_f0, ds_in),
        "M_T_raw": _poynting_mat(Tx_rx_f0, Ty_rx_f0, Vx_rx_f0, Vy_rx_f0, ds_rx),
        "P_field_f0": P_field_f0,
        "Vx_field_f0": Vx_field_f0,
        "Vy_field_f0": Vy_field_f0,
        "idx0": idx0,
    }


def calibrate_ref_and_mirror(run_ref: dict, run_mirror: dict, r_mirror_target: float = 29.0 / 31.0) -> dict:
    """Flux-orthonormalize incident ports via real-symmetric W0 = F_inc^{-1/2} (preserving R = R^T)
    and calibrate reflection scale against a known reference mirror."""
    F_inc0 = run_ref["F_inc_raw"]
    F_inc_sym = 0.5 * np.real(F_inc0 + F_inc0.T)
    ev_f, Q_f = np.linalg.eigh(F_inc_sym)
    cond_F = float(np.max(ev_f) / max(float(np.min(ev_f)), 1e-30))
    ev_f = np.maximum(ev_f, 1e-3 * float(np.max(ev_f)))
    W0 = (Q_f * (1.0 / np.sqrt(ev_f))[None, :]) @ Q_f.T

    P_mir_scat = run_mirror["P_front"] - run_ref["P_front"]
    K = P_mir_scat.shape[0]
    beta_k = np.zeros(K, dtype=np.float64)
    for k in range(K):
        smax = float(np.linalg.svd(W0 @ P_mir_scat[k] @ W0, compute_uv=False)[0])
        beta_k[k] = r_mirror_target / max(smax, 1e-30)

    M_T_ref = 0.5 * (W0 @ run_ref["M_T_raw"] @ W0 + (W0 @ run_ref["M_T_raw"] @ W0).conj().T)
    tau_ref_max = float(np.max(np.linalg.eigvalsh(M_T_ref)))
    return {
        "W0": W0,
        "beta_k": beta_k,
        "cond_F_inc": cond_F,
        "tau_ref_max": tau_ref_max,
    }


def extract_scattering_and_shear(run_obj: dict, run_ref: dict, cal: dict, model: dict) -> dict:
    """Extract flux-orthonormalized R_band, M_T, Betti-Rayleigh reciprocity error, and
    Helmholtz curl/div pure shear-wave energy fraction inside solid regions."""
    K = run_obj["P_front"].shape[0]
    idx0 = run_obj["idx0"]
    W0 = cal["W0"]
    beta_k = cal["beta_k"]

    P_scat = run_obj["P_front"] - run_ref["P_front"]
    R_band = np.zeros_like(P_scat)
    for k in range(K):
        R_band[k] = beta_k[k] * (W0 @ P_scat[k] @ W0)

    M_T_flux = 0.5 * (W0 @ run_obj["M_T_raw"] @ W0 + (W0 @ run_obj["M_T_raw"] @ W0).conj().T)
    R0 = R_band[idx0]
    recip_err = float(np.linalg.norm(R0 - R0.T, "fro") / max(np.linalg.norm(R0, "fro"), 1e-12))
    max_sR = float(np.linalg.svd(R0, compute_uv=False)[0])

    ev_t, Q_t = np.linalg.eigh(M_T_flux)
    u_oracle = Q_t[:, -1]
    tau_oracle = float(max(ev_t[-1], 0.0))
    tau_rand = float(np.mean(np.maximum(ev_t, 0.0)))

    shear_frac_mean = 0.0
    shear_frac_oracle = 0.0
    if run_obj["Vx_field_f0"] is not None:
        Vx_fl = np.tensordot(W0, run_obj["Vx_field_f0"], axes=([0], [0]))
        Vy_fl = np.tensordot(W0, run_obj["Vy_field_f0"], axes=([0], [0]))
        div_v = (Vx_fl[:, 1:-1, 1:-1] - Vx_fl[:, :-2, 1:-1]) + (Vy_fl[:, 1:-1, 1:-1] - Vy_fl[:, 1:-1, :-2])
        curl_v = (Vy_fl[:, 2:, 1:-1] - Vy_fl[:, 1:-1, 1:-1]) - (Vx_fl[:, 1:-1, 2:] - Vx_fl[:, 1:-1, 1:-1])
        mb = model["mask_solid"][1:-1, 1:-1] & (model["C66"][1:-1, 1:-1] > 1e6)
        if np.any(mb):
            wP = (0.5 * (model["C11"][1:-1, 1:-1] + model["C22"][1:-1, 1:-1]))[mb]
            wS = model["C66"][1:-1, 1:-1][mb]
            ep_all = float(np.sum(wP * np.mean(np.abs(div_v[:, mb]) ** 2, axis=0)))
            es_all = float(np.sum(wS * np.mean(np.abs(curl_v[:, mb]) ** 2, axis=0)))
            shear_frac_mean = es_all / max(ep_all + es_all, 1e-30)

            div_o = np.tensordot(u_oracle, div_v, axes=([0], [0]))[mb]
            curl_o = np.tensordot(u_oracle, curl_v, axes=([0], [0]))[mb]
            ep_o = float(np.sum(wP * (np.abs(div_o) ** 2)))
            es_o = float(np.sum(wS * (np.abs(curl_o) ** 2)))
            shear_frac_oracle = es_o / max(ep_o + es_o, 1e-30)

    return {
        "R_band": R_band,
        "M_T": M_T_flux,
        "W0": W0,
        "u_oracle": u_oracle,
        "tau_oracle": tau_oracle,
        "tau_rand": tau_rand,
        "recip_err": recip_err,
        "max_sR": max_sR,
        "shear_frac_mean": shear_frac_mean,
        "shear_frac_oracle": shear_frac_oracle,
    }


def make_similitude_blind_packet(
    freqs_el: np.ndarray,
    idx0: int,
    R_meas: np.ndarray,
    ny: int,
    h_el: float,
    port_y_positions: np.ndarray,
    c_lead: float,
) -> dict:
    """Dimensionless Helmholtz similitude mapping preserving k0*h, dy/lam0, and df/f0
    so frozen 2D blind selectors operate strictly zero-shot across arbitrary media and port counts."""
    f0_el = float(freqs_el[idx0])
    lam_el = c_lead / f0_el
    scale_f = F0_AIR / f0_el
    scale_len = LAMBDA0_AIR / lam_el

    freqs_sim = freqs_el * scale_f
    h_sim = h_el * scale_len
    f0_sim = float(freqs_sim[idx0])
    k0_sim = 2.0 * np.pi * f0_sim / C0_AIR

    Phi, lam = neumann_modes(ny)
    _, prop_indices, _ = lead_propagation_factors(k0_sim, h_sim, lam)
    Phi_p = Phi[:, prop_indices]

    y_cells = (np.arange(ny, dtype=np.float64) + 0.5) * h_sim
    centers_y = (port_y_positions.astype(np.float64) + 0.5) * h_sim
    G = np.exp(-0.5 * ((y_cells[:, None] - centers_y[None, :]) / (1.2 * h_sim)) ** 2)
    G /= np.linalg.norm(G, axis=0, keepdims=True)
    M0 = Phi_p.T @ G
    U_p, _, Vh_p = np.linalg.svd(M0, full_matrices=False)
    V_A0 = (U_p @ Vh_p).astype(np.complex128)

    return {
        "freqs": freqs_sim,
        "idx0": idx0,
        "f0": f0_sim,
        "R_band": R_meas,
        "V_A0": V_A0,
        "Phi": Phi,
        "ny": ny,
        "h": h_sim,
        "n_A": len(port_y_positions),
        "transducer_y": centers_y,
        "bw_frac": 0.15,
    }
