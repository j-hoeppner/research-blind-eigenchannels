"""Exact 2D Lossy Acoustic Helmholtz Waveguide, Partial-Aperture Scattering & Adjoint FWI Solver.

Conventions:
- Time-harmonic e^{-i omega t}, outgoing radiation ~ e^{+i k x}.
- Absorption: Im(k^2) >= 0 (i.e., Im(n^2) >= 0).
- Transverse boundary at y = 0, W: rigid acoustic walls (cell-centered Neumann).
- Longitudinal boundaries at x = 0 (front) and x = L_x (back): exact discrete
  Dirichlet-to-Neumann (DtN) self-energy operators in the discrete cosine eigenbasis,
  yielding zero lead-reflection error and machine-precision energy conservation:
      R^H R + T^H T + M_abs = I_{N_prop}   (to ~1e-14).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

C0_AIR: float = 343.0
F0_AIR: float = 40_000.0
LAMBDA0_AIR: float = C0_AIR / F0_AIR


@dataclass
class ScatteringResult:
    freq_hz: float
    k0: float
    h: float
    nx: int
    ny: int
    n_prop: int
    prop_indices: np.ndarray        # (n_prop,)
    theta_prop: np.ndarray          # (n_prop,) discrete longitudinal phase step
    R: np.ndarray                   # (n_prop, n_prop) flux-normalized front reflection
    T: np.ndarray                   # (n_prop, n_prop) flux-normalized front->back transmission
    R_back: Optional[np.ndarray]    # (n_prop, n_prop) back->back reflection (if requested)
    T_back: Optional[np.ndarray]    # (n_prop, n_prop) back->front transmission (if requested)
    P_left: Optional[np.ndarray]    # (nx * ny, n_prop) full interior fields for unit-flux left modes
    M_abs_total: np.ndarray         # (n_prop, n_prop) total internal absorption operator
    M_abs_slab: np.ndarray          # (n_prop, n_prop) slab-only material absorption operator
    M_abs_side: np.ndarray          # (n_prop, n_prop) side-PML leakage operator


def neumann_modes(ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact orthonormal eigenvectors Phi (ny, ny) and eigenvalues lam (ny,)
    of the 1D cell-centered Neumann discrete Laplacian h^2 D_yy."""
    j = np.arange(ny, dtype=np.float64)
    m = np.arange(ny, dtype=np.float64)
    Phi = np.cos(np.outer(j + 0.5, m) * (np.pi / ny))
    scales = np.full(ny, np.sqrt(2.0 / ny), dtype=np.float64)
    scales[0] = np.sqrt(1.0 / ny)
    Phi *= scales[None, :]
    lam = -4.0 * np.sin(0.5 * np.pi * m / ny) ** 2
    return Phi, lam


def lead_propagation_factors(k0: float, h: float, lam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact discrete lead propagation factors z_m = exp(i theta_m),
    propagating mode indices, and theta_prop for a uniform lead with wavenumber k0."""
    c = 1.0 - 0.5 * ((k0 * h) ** 2 + lam)
    z = np.empty_like(c, dtype=np.complex128)
    prop_mask = (c > -1.0) & (c < 1.0)
    evan_pos = c >= 1.0
    evan_neg = c <= -1.0

    theta_p = np.arccos(c[prop_mask])
    z[prop_mask] = np.cos(theta_p) + 1j * np.sin(theta_p)
    z[evan_pos] = c[evan_pos] - np.sqrt(c[evan_pos] ** 2 - 1.0)
    z[evan_neg] = c[evan_neg] + np.sqrt(c[evan_neg] ** 2 - 1.0)

    prop_indices = np.nonzero(prop_mask)[0]
    return z, prop_indices, theta_p


def build_helmholtz_matrix(
    k_sq_grid: np.ndarray,
    k0: float,
    h: float,
    Phi: Optional[np.ndarray] = None,
    lam: Optional[np.ndarray] = None,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble sparse complex-symmetric 2D Helmholtz matrix A (nx*ny, nx*ny)
    with exact discrete DtN lead operators at x=0 and x=nx-1."""
    nx, ny = k_sq_grid.shape
    N = nx * ny
    if Phi is None or lam is None:
        Phi, lam = neumann_modes(ny)

    z, prop_indices, theta_prop = lead_propagation_factors(k0, h, lam)
    Sigma = (Phi * z[None, :]) @ Phi.T

    ex = np.ones(nx, dtype=np.float64)
    Dxx = sp.diags([ex[:-1], -2.0 * ex, ex[:-1]], [-1, 0, 1], shape=(nx, nx), format="csc")

    ey = np.ones(ny, dtype=np.float64)
    diag_y = np.full(ny, -2.0, dtype=np.float64)
    diag_y[0] = -1.0
    diag_y[-1] = -1.0
    Dyy = sp.diags([ey[:-1], diag_y, ey[:-1]], [-1, 0, 1], shape=(ny, ny), format="csc")

    L = (
        sp.kron(Dxx, sp.eye(ny, format="csc"), format="csc")
        + sp.kron(sp.eye(nx, format="csc"), Dyy, format="csc")
    ).astype(np.complex128)

    pot = sp.diags((h ** 2) * k_sq_grid.reshape(N), 0, shape=(N, N), format="csc")

    rows_b, cols_b = np.meshgrid(np.arange(ny), np.arange(ny), indexing="ij")
    rows_b = rows_b.ravel()
    cols_b = cols_b.ravel()
    vals_b = Sigma.ravel()

    offset_r = (nx - 1) * ny
    rows_all = np.concatenate([rows_b, rows_b + offset_r])
    cols_all = np.concatenate([cols_b, cols_b + offset_r])
    vals_all = np.concatenate([vals_b, vals_b])
    B_sigma = sp.csc_matrix((vals_all, (rows_all, cols_all)), shape=(N, N))

    A = (L + pot + B_sigma).tocsc()
    return A, Phi, prop_indices, theta_prop, z


def solve_scattering(
    k_sq_grid: np.ndarray,
    freq_hz: float,
    c0: float,
    h: float,
    slab_mask: Optional[np.ndarray] = None,
    side_pml_mask: Optional[np.ndarray] = None,
    compute_both_sides: bool = False,
    Phi: Optional[np.ndarray] = None,
    lam: Optional[np.ndarray] = None,
) -> ScatteringResult:
    """Solve exact flux-normalized scattering matrices R, T and absorption operators."""
    nx, ny = k_sq_grid.shape
    N = nx * ny
    k0 = 2.0 * np.pi * freq_hz / c0

    A, Phi, prop_indices, theta_prop, _ = build_helmholtz_matrix(k_sq_grid, k0, h, Phi=Phi, lam=lam)
    lu = spla.splu(A)

    n_prop = len(prop_indices)
    Phi_p = Phi[:, prop_indices]
    sqrt_sin = np.sqrt(np.sin(theta_prop))

    rhs_left_col0 = Phi_p * (2j * sqrt_sin)[None, :]
    B_left = np.zeros((N, n_prop), dtype=np.complex128)
    B_left[:ny, :] = rhs_left_col0

    P_left = lu.solve(B_left)

    A0 = Phi_p.T @ P_left[:ny, :]
    A_end = Phi_p.T @ P_left[(nx - 1) * ny :, :]

    R = (sqrt_sin[:, None] * A0) - np.eye(n_prop, dtype=np.complex128)
    T = sqrt_sin[:, None] * A_end

    R_back = None
    T_back = None
    if compute_both_sides:
        B_right = np.zeros((N, n_prop), dtype=np.complex128)
        B_right[(nx - 1) * ny :, :] = rhs_left_col0
        P_right = lu.solve(B_right)
        A0_r = Phi_p.T @ P_right[:ny, :]
        A_end_r = Phi_p.T @ P_right[(nx - 1) * ny :, :]
        R_back = (sqrt_sin[:, None] * A_end_r) - np.eye(n_prop, dtype=np.complex128)
        T_back = sqrt_sin[:, None] * A0_r

    im_k2_h2 = (h ** 2) * np.imag(k_sq_grid).reshape(N)
    M_abs_total = (P_left.conj().T * im_k2_h2[None, :]) @ P_left

    if slab_mask is not None:
        w_slab = im_k2_h2 * slab_mask.reshape(N)
        M_abs_slab = (P_left.conj().T * w_slab[None, :]) @ P_left
    else:
        M_abs_slab = M_abs_total.copy()

    if side_pml_mask is not None:
        w_side = im_k2_h2 * side_pml_mask.reshape(N)
        M_abs_side = (P_left.conj().T * w_side[None, :]) @ P_left
    else:
        M_abs_side = np.zeros_like(M_abs_total)

    return ScatteringResult(
        freq_hz=freq_hz,
        k0=k0,
        h=h,
        nx=nx,
        ny=ny,
        n_prop=n_prop,
        prop_indices=prop_indices,
        theta_prop=theta_prop,
        R=R,
        T=T,
        R_back=R_back,
        T_back=T_back,
        P_left=P_left,
        M_abs_total=M_abs_total,
        M_abs_slab=M_abs_slab,
        M_abs_side=M_abs_side,
    )


def adjoint_fwi_gradient(
    n_sq_grid: np.ndarray,
    freqs: np.ndarray,
    R_meas_list: list[np.ndarray],
    h: float,
    c0: float = C0_AIR,
    V_A_list: Optional[list[Optional[np.ndarray]]] = None,
    pml_cells: int = 0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact discrete adjoint gradient of multi-frequency reflection-only FWI misfit
    J = 0.5 / K * sum_k ||R_pred(f_k) - R_meas(f_k)||_F^2 w.r.t. Re(n^2) and Im(n^2)."""
    nx, ny = n_sq_grid.shape
    N = nx * ny
    Phi, lam = neumann_modes(ny)
    grad_re = np.zeros((nx, ny), dtype=np.float64)
    grad_im = np.zeros((nx, ny), dtype=np.float64)
    total_loss = 0.0
    n_f = len(freqs)

    for idx_f, (f, R_meas) in enumerate(zip(freqs, R_meas_list)):
        k0 = 2.0 * np.pi * float(f) / c0
        k_sq = (k0 ** 2) * n_sq_grid
        if pml_cells > 0:
            k_sq, _ = add_side_pml_absorption(k_sq, k0, pml_cells=pml_cells, sigma_max_factor=0.30)

        A, _, prop_idx, theta_prop, _ = build_helmholtz_matrix(k_sq, k0, h, Phi=Phi, lam=lam)
        lu = spla.splu(A)
        Phi_p = Phi[:, prop_idx]
        sqrt_sin = np.sqrt(np.sin(theta_prop))
        V_k = None if V_A_list is None else V_A_list[idx_f]
        n_A = R_meas.shape[0]

        if V_k is None:
            m_use = min(n_A, len(prop_idx))
            B_fwd = np.zeros((N, m_use), dtype=np.complex128)
            B_fwd[:ny, :] = Phi_p[:, :m_use] * (2j * sqrt_sin[:m_use])[None, :]
            C_col0 = sqrt_sin[:m_use, None] * Phi_p[:, :m_use].T
            P = lu.solve(B_fwd)
            R_pred = C_col0 @ P[:ny, :] - np.eye(m_use, dtype=np.complex128)
            E = R_pred - R_meas[:m_use, :m_use]
            w_f = 1.0 / n_f
            total_loss += 0.5 * w_f * float(np.sum(np.abs(E) ** 2))
            B_adj = np.zeros((N, m_use), dtype=np.complex128)
            B_adj[:ny, :] = -w_f * (C_col0.T @ E.conj())
            Lam = lu.solve(B_adj)
        else:
            B_fwd = np.zeros((N, n_A), dtype=np.complex128)
            B_fwd[:ny, :] = (Phi_p * (2j * sqrt_sin)[None, :]) @ V_k
            C_col0 = V_k.conj().T @ (sqrt_sin[:, None] * Phi_p.T)
            P = lu.solve(B_fwd)
            R_pred = C_col0 @ P[:ny, :] - np.eye(n_A, dtype=np.complex128)
            E = R_pred - R_meas
            w_f = 1.0 / n_f
            total_loss += 0.5 * w_f * float(np.sum(np.abs(E) ** 2))
            B_adj = np.zeros((N, n_A), dtype=np.complex128)
            B_adj[:ny, :] = -w_f * (C_col0.T @ E.conj())
            Lam = lu.solve(B_adj)

        # Since A = A^T, dJ/d(k^2 h^2) = Re(sum_m Lam_m * P_m)
        sens = np.sum(Lam * P, axis=1).reshape(nx, ny) * ((k0 * h) ** 2)
        grad_re += np.real(sens)
        grad_im -= np.imag(sens)

    return total_loss, grad_re, grad_im


def make_transducer_subspace(
    Phi: np.ndarray,
    prop_indices: np.ndarray,
    ny: int,
    h: float,
    n_transducers: int,
    aperture_y_min: float,
    aperture_y_max: float,
    element_sigma_cells: float = 1.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build flux-orthonormalized front-array subspace V_A (n_prop, n_A) for
    n_transducers equally spaced Gaussian-apodized transducers."""
    y = (np.arange(ny, dtype=np.float64) + 0.5) * h
    centers_y = np.linspace(aperture_y_min, aperture_y_max, n_transducers)
    sigma_y = element_sigma_cells * h

    G = np.exp(-0.5 * ((y[:, None] - centers_y[None, :]) / sigma_y) ** 2)
    G /= np.linalg.norm(G, axis=0, keepdims=True)

    Phi_p = Phi[:, prop_indices]
    M = Phi_p.T @ G
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    keep = s > 1e-6 * s[0]
    V_A = U[:, keep].astype(np.complex128)
    return V_A, centers_y


def channel_energy_budget(
    res: ScatteringResult,
    u: np.ndarray,
    V_A: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute exact energy partition r_obs + l_front + l_side + a_slab + tau = 1
    for unit-norm input u in C^{N_A} (or C^{N_prop} if V_A is None)."""
    u = np.asarray(u, dtype=np.complex128).ravel()
    u = u / max(float(np.linalg.norm(u)), 1e-15)
    if V_A is None:
        c = u
        r_obs = float(np.linalg.norm(res.R @ c) ** 2)
        l_front = 0.0
    else:
        c = V_A @ u
        r_full = res.R @ c
        r_in_A = V_A.conj().T @ r_full
        r_obs = float(np.linalg.norm(r_in_A) ** 2)
        l_front = float(np.linalg.norm(r_full) ** 2 - r_obs)

    tau = float(np.linalg.norm(res.T @ c) ** 2)
    a_slab = float(np.real(c.conj().T @ res.M_abs_slab @ c))
    l_side = float(np.real(c.conj().T @ res.M_abs_side @ c))
    total = r_obs + l_front + l_side + a_slab + tau
    return {
        "r_obs": r_obs,
        "l_front": l_front,
        "l_side": l_side,
        "l_total": l_front + l_side,
        "a_slab": a_slab,
        "tau": tau,
        "sum": total,
        "err": abs(total - 1.0),
    }


def add_side_pml_absorption(
    k_sq_grid: np.ndarray,
    k0: float,
    pml_cells: int,
    sigma_max_factor: float = 0.35,
    order: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Add smooth polynomial absorbing layers on top/bottom y edges to mimic open sides."""
    nx, ny = k_sq_grid.shape
    out = k_sq_grid.copy()
    mask = np.zeros((nx, ny), dtype=bool)
    if pml_cells <= 0:
        return out, mask

    ramp = np.linspace(1.0, 0.0, pml_cells, endpoint=False) ** order
    im_profile = (k0 ** 2) * sigma_max_factor * ramp
    out[:, :pml_cells] += 1j * im_profile[None, :]
    out[:, ny - pml_cells :] += 1j * im_profile[::-1][None, :]
    mask[:, :pml_cells] = True
    mask[:, ny - pml_cells :] = True
    return out, mask


def make_rod_forest(
    nx: int,
    ny: int,
    h: float,
    x_start: int,
    x_end: int,
    y_margin: int,
    n_rods: int,
    rod_radius_cells: float,
    dn_sq_real: float,
    base_loss_imag: float,
    seed: int = 42,
    exclude_boxes: Optional[list[tuple[int, int, int, int]]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a random 2D rod forest permittivity-like contrast n^2(x, y)."""
    rng = np.random.default_rng(seed)
    n_sq = np.ones((nx, ny), dtype=np.complex128)
    slab_mask = np.zeros((nx, ny), dtype=bool)
    slab_mask[x_start:x_end, y_margin : ny - y_margin] = True

    if base_loss_imag > 0:
        n_sq[slab_mask] += 1j * base_loss_imag

    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
    centers: list[tuple[float, float]] = []
    min_dist = 2.3 * rod_radius_cells
    attempts = 0
    while len(centers) < n_rods and attempts < n_rods * 80:
        attempts += 1
        cx = rng.uniform(x_start + rod_radius_cells + 1, x_end - rod_radius_cells - 1)
        cy = rng.uniform(y_margin + rod_radius_cells + 1, ny - y_margin - rod_radius_cells - 1)
        if exclude_boxes:
            if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for (bx0, bx1, by0, by1) in exclude_boxes):
                continue
        if all((cx - ox) ** 2 + (cy - oy) ** 2 >= min_dist ** 2 for ox, oy in centers):
            centers.append((cx, cy))

    for cx, cy in centers:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        n_sq[r2 <= rod_radius_cells ** 2] += dn_sq_real
    return n_sq, slab_mask


def corrupt_reflection_band(
    R_band: np.ndarray,
    snr_db: float = 25.0,
    cal_amp_std: float = 0.04,
    cal_phase_deg: float = 3.0,
    seed: int = 123,
) -> np.ndarray:
    """Apply reciprocal transducer gain/phase calibration jitter and complex Gaussian noise."""
    rng = np.random.default_rng(seed)
    K, n_A, _ = R_band.shape
    R_out = R_band.copy()

    if cal_amp_std > 0.0 or cal_phase_deg > 0.0:
        amp = np.clip(1.0 + rng.normal(0.0, cal_amp_std, size=n_A), 0.70, 1.30)
        phase = rng.normal(0.0, np.deg2rad(cal_phase_deg), size=n_A)
        g = amp * np.exp(1j * phase)
        R_out = R_out * g[None, :, None] * g[None, None, :]

    if np.isfinite(snr_db):
        sig_rms = float(np.sqrt(np.mean(np.abs(R_out) ** 2)))
        noise_std = max(sig_rms, 1e-4) * (10.0 ** (-snr_db / 20.0)) / np.sqrt(2.0)
        noise = rng.normal(0.0, noise_std, size=R_out.shape) + 1j * rng.normal(0.0, noise_std, size=R_out.shape)
        R_out = R_out + 0.5 * (noise + np.swapaxes(noise, 1, 2))
    return R_out
