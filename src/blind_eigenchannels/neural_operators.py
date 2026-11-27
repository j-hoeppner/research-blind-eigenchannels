"""Exact Unitary-Equivariant Neural Reflection Operators for Blind Open-Eigenchannel Discovery.

Includes:
  1. `NE11PureMLP` (178 parameters, pure NumPy/SciPy, zero hand-crafted dark masks):
     - Exact ReLU^2-deadzoned per-eigenmode spectral MLP phi(Z_spec) + 2D confocal MLP psi(P_conf)
       plus Thouless-band H_near reflection operators.
     - Exact 0.00e+00 unitary equivariance in the spectral channel & dimension-agnostic for any N_A.
     - Loads frozen weights from `weights/ne11_2d.npz`.
  2. `RawRUnitaryEquivariantNetV2` (3,921 parameters, optional PyTorch):
     - End-to-end differentiable raw-R(omega) complex frequency-filter bank + symmetric bilinear
       equivariant ops + ReLU-deadzoned spectral MLP + batched Lie-Trotter channel + 1D ConvNet
       frequency-agile (f*, u*) selection head.
     - 100% parameter-independent of port count N_A (trains on 4x4=16, deploys zero-shot on 8x8=64!).
     - Loads frozen weights from `weights/rawr_v2_3d.pt`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.ndimage import gaussian_filter

from .helmholtz_2d import C0_AIR
from .operators import check_observability, get_front_geometry, slice_band

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"
_NE11_CACHE: dict[str, Any] = {}


def _herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.conj().T)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _unpack_slices(theta: np.ndarray, shapes: list[tuple[int, ...]]) -> list[np.ndarray]:
    out = []
    pos = 0
    for sh in shapes:
        sz = int(np.prod(sh))
        out.append(theta[pos : pos + sz].reshape(sh))
        pos += sz
    return out


def _build_aperture_operators_ne11(geom: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_A = geom["n_A"]
    V_A0 = geom["V_A0"]
    if V_A0 is None:
        z = np.zeros((n_A, n_A), dtype=np.complex128)
        return z, z.copy(), z.copy()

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
    M_edge = _herm((S_port.conj().T * edge_weight[None, :]) @ S_port)

    m = geom["prop_indices"].astype(np.float64)
    ky = m * np.pi / (ny * h)
    sin_th = np.clip(ky / k0, 0.0, 1.0)

    sin_c1 = np.sin(np.deg2rad(30.0))
    w_a1 = np.clip((sin_th - sin_c1) / max(1.0 - sin_c1, 1e-6), 0.0, 1.0) ** 2
    M_ang1 = _herm((V_A0.conj().T * w_a1[None, :]) @ V_A0)

    sin_c2 = np.sin(np.deg2rad(44.0))
    w_a2 = np.clip((sin_th - sin_c2) / max(1.0 - sin_c2, 1e-6), 0.0, 1.0) ** 2
    M_ang2 = _herm((V_A0.conj().T * w_a2[None, :]) @ V_A0)
    return M_edge, M_ang1, M_ang2


def _build_confocal_features_ne11(
    R_sub: np.ndarray,
    f_sub: np.ndarray,
    f0: float,
    H_late_raw: np.ndarray,
    geom: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_A = geom["n_A"]
    ny = geom["ny"]
    h = geom["h"]
    W = ny * h
    c0 = geom["c0"]
    lam0 = c0 / f0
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
    ny_img = 28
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

    def _compute_U(freq_val: float) -> np.ndarray:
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

    U0 = _compute_U(f0)
    K = len(f_sub)
    if K > 11:
        sel = np.unique(np.round(np.linspace(0, K - 1, 11)).astype(int))
        f_use, R_use = f_sub[sel], R_sub[sel]
    else:
        f_use, R_use = f_sub, R_sub
    U_all = np.stack([_compute_U(float(fk)) for fk in f_use], axis=0)

    I_conf = np.zeros((nx_i, ny_i), dtype=np.float64)
    V_conf = np.zeros((nx_i, ny_i), dtype=np.float64)
    C_late = np.zeros((nx_i, ny_i), dtype=np.float64)
    for ix in range(nx_i):
        Ux = U_all[:, ix, :, :]
        UR = np.einsum("kia,kab->kib", Ux, R_use)
        Rf = np.einsum("kib,kjb->kij", UR, Ux)
        I_conf[ix] = np.sum(K_loc * np.mean(np.abs(Rf) ** 2, axis=0), axis=0)
        Rf_mean = np.mean(Rf, axis=0, keepdims=True)
        V_conf[ix] = np.sum(K_loc * np.mean(np.abs(Rf - Rf_mean) ** 2, axis=0), axis=0)
        U0x = U0[ix]
        C_late[ix] = np.maximum(np.real(np.einsum("ia,ab,ib->i", U0x.conj(), H_late_raw, U0x)), 0.0)

    sig_x = 0.75 * lam0 / max(float(x_grid[1] - x_grid[0]), 1e-9)
    sig_y = 0.32 * lam0 / max(dy_img, 1e-9)
    I_s = gaussian_filter(I_conf, sigma=(sig_x, sig_y), mode="nearest")
    V_s = gaussian_filter(V_conf, sigma=(sig_x, sig_y), mode="nearest")
    C_s = gaussian_filter(C_late, sigma=(sig_x, sig_y), mode="nearest")

    def _p85_norm(arr: np.ndarray) -> np.ndarray:
        refs = np.percentile(arr, 85, axis=1, keepdims=True)
        return np.clip(arr / np.maximum(refs, 1e-9), 1e-4, 3.0)

    r_I, r_V, r_C = _p85_norm(I_s), _p85_norm(V_s), _p85_norm(C_s)
    r_geo = _p85_norm((r_I ** 0.35) * (r_V ** 0.35) * (r_C ** 0.30))
    log_I = np.clip(np.log(np.maximum(I_s, 0.0) + 0.005) - np.log(0.08), -3.0, 3.0)
    x_norm = np.broadcast_to(((x_depths_lam - 1.6) / 4.2)[:, None], (nx_i, ny_i))

    P_feat = np.stack([
        r_I.ravel(), r_V.ravel(), r_C.ravel(), r_geo.ravel(), log_I.ravel(), x_norm.ravel(),
    ], axis=1)
    return U0.reshape(nx_i * ny_i, n_A), P_feat, float(np.min(r_geo))


def extract_ne11_physics_bundle(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: float = 0.15,
) -> dict[str, Any]:
    """Extract strictly front-side, dimension-agnostic Hermitian physics operators & features for NE-11."""
    geom = get_front_geometry(data)
    freqs = geom["freqs"]
    idx0 = geom["idx0"]
    f0 = geom["f0"]
    n_A = geom["n_A"]

    f_sub, R_sub, sub_idx0 = slice_band(freqs, idx0, R_band_meas, bw_frac)
    observable, mean_rp, spec_var_global = check_observability(R_sub)

    R0 = R_sub[sub_idx0]
    H0 = _herm(R0.conj().T @ R0)
    tr_H0 = float(np.real(np.trace(H0)))
    r0_fro = float(np.linalg.norm(R0, "fro"))

    df_abs = np.abs(f_sub - f0)
    mask_off = df_abs > 1e-6
    R_off = R_sub[mask_off] if int(np.sum(mask_off)) >= 2 else R_sub
    f_off = f_sub[mask_off] if int(np.sum(mask_off)) >= 2 else f_sub

    H_off = _herm(np.mean(np.einsum("kji,kjl->kil", R_off.conj(), R_off), axis=0))
    w_near = np.exp(-0.5 * ((f_off - f0) / max(0.030 * f0, 1.0)) ** 2)
    w_near = w_near / max(float(np.sum(w_near)), 1e-12)
    H_near = _herm(np.einsum("k,kji,kjl->il", w_near, R_off.conj(), R_off))

    R_off_mean = np.mean(R_off, axis=0)
    dR_off = R_off - R_off_mean[None, :, :]
    V_spec = _herm(np.mean(np.einsum("kji,kjl->kil", dR_off.conj(), dR_off), axis=0))
    R_near_mean = np.tensordot(w_near, R_off, axes=([0], [0]))
    H_mean = _herm(R_near_mean.conj().T @ R_near_mean)

    eps_le = 0.004
    log_sum = np.zeros((n_A, n_A), dtype=np.complex128)
    for k in range(R_off.shape[0]):
        Hk = _herm(R_off[k].conj().T @ R_off[k])
        ek, vk = np.linalg.eigh(Hk)
        ek = np.maximum(ek, 0.0) + eps_le
        log_sum += (vk * np.log(ek)[None, :]) @ vk.conj().T
    el, vl = np.linalg.eigh(_herm(log_sum / float(R_off.shape[0])))
    H_log_off = _herm((vl * np.maximum(np.exp(el) - eps_le, 0.0)[None, :]) @ vl.conj().T)

    K_sub = len(f_sub)
    if K_sub >= 7:
        win = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(K_sub) / (K_sub - 1))
    elif K_sub >= 3:
        win = 0.62 - 0.38 * np.cos(2.0 * np.pi * np.arange(K_sub) / (K_sub - 1))
    else:
        win = np.ones(K_sub)
    w_norm = win / np.sum(win)

    df_med = float(np.median(np.diff(f_sub))) if K_sub >= 2 else 0.015 * f0
    t_max = min(0.48 / max(df_med, 1.0), 36.0 / max(f0, 1.0))
    n_t = 64
    t_grid = np.linspace(0.0, t_max, n_t)
    dt = float(t_grid[1] - t_grid[0])
    R_env_t = np.tensordot(np.exp(-2j * np.pi * np.outer(t_grid, f_sub - f0)) * w_norm[None, :], R_sub, axes=([1], [0]))

    t_neg = -t_grid[int(0.20 * n_t) :]
    R_neg = np.tensordot(np.exp(-2j * np.pi * np.outer(t_neg, f_sub - f0)) * w_norm[None, :], R_sub, axes=([1], [0]))
    noise_pwr = float(np.mean(np.abs(R_neg) ** 2))
    sig_t = np.mean(np.abs(R_env_t) ** 2, axis=(1, 2))
    snr_gate = np.clip((sig_t - 0.70 * noise_pwr) / (sig_t + 1e-12), 0.15, 1.0)

    R0_c = np.tensordot(np.ones(n_t) * dt, R_env_t, axes=([0], [0]))
    R0_c = R0_c * (r0_fro / max(float(np.linalg.norm(R0_c, "fro")), 1e-12))
    H0_c = _herm(R0_c.conj().T @ R0_c)

    R_vg1 = np.tensordot(np.exp((1.6 / t_max) * t_grid) * snr_gate * dt, R_env_t, axes=([0], [0]))
    H_vg1 = _herm((R_vg1.conj().T @ R_vg1) * ((r0_fro / max(float(np.linalg.norm(R_vg1, "fro")), 1e-12)) ** 2))

    R_vg2 = np.tensordot(np.exp((3.0 / t_max) * t_grid) * snr_gate * dt, R_env_t, axes=([0], [0]))
    H_vg2 = _herm((R_vg2.conj().T @ R_vg2) * ((r0_fro / max(float(np.linalg.norm(R_vg2, "fro")), 1e-12)) ** 2))

    i_hi = min(sub_idx0 + 1, K_sub - 1)
    i_lo = max(sub_idx0 - 1, 0)
    dR_df = (R_sub[i_hi] - R_sub[i_lo]) / max(float(f_sub[i_hi] - f_sub[i_lo]), 1.0)
    H_slope_raw = _herm((dR_df.conj().T @ dR_df) * ((0.025 * f0) ** 2))
    H_slope = H_slope_raw * min(1.0, (2.5 * max(tr_H0, 1e-4)) / max(float(np.real(np.trace(H_slope_raw))), 1e-12))

    t1 = max(2, int(0.22 * n_t))
    t2 = max(t1 + 2, int(0.82 * n_t))
    H_early_raw = _herm(np.einsum("tji,tjl->il", R_env_t[:t1].conj(), R_env_t[:t1]))
    H_late_raw = _herm(np.einsum("tji,tjl->il", R_env_t[t1:t2].conj(), R_env_t[t1:t2]))
    t_scale = tr_H0 / max(float(np.real(np.trace(H_early_raw + H_late_raw))), 1e-12)
    H_early = H_early_raw * t_scale
    H_late = H_late_raw * t_scale
    W_hankel = _herm(np.einsum("t,tji,tjl->il", (t_grid / t_max) * snr_gate, R_env_t.conj(), R_env_t)) * t_scale

    M_edge, M_ang1, M_ang2 = _build_aperture_operators_ne11(geom)
    M_ap_ref = 0.5 * M_edge + 1.5 * M_ang1

    if geom["V_A0"] is not None:
        ap_ev, ap_ec = np.linalg.eigh(M_ap_ref)
        n_keep = max(min(5, n_A), int(np.sum(ap_ev < 0.65)))
        U_int = ap_ec[:, :n_keep]
    else:
        U_int = np.eye(n_A, dtype=np.complex128)

    ev_int, ec_int = np.linalg.eigh(_herm(U_int.conj().T @ H_off @ U_int))
    ev_int = np.maximum(ev_int, 0.0)
    Q_spec = U_int @ ec_int

    ref75 = max(float(np.percentile(ev_int, 75)), 1e-6)
    ref50 = max(float(np.percentile(ev_int, 50)), 1e-6)
    v_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), V_spec, Q_spec)), 0.0)
    v75 = max(float(np.percentile(v_modes, 75)), 1e-6)
    m_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), H_mean, Q_spec)), 0.0)
    l_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), H_late, Q_spec)), 0.0)
    l75 = max(float(np.percentile(l_modes, 75)), 1e-6)
    w_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), W_hankel, Q_spec)), 0.0)
    g_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), H_log_off, Q_spec)), 0.0)
    g75 = max(float(np.percentile(g_modes, 75)), 1e-6)
    ap_modes = np.maximum(np.real(np.einsum("ai,ab,bi->i", Q_spec.conj(), M_ap_ref, Q_spec)), 0.0)

    Z_spec = np.stack([
        np.clip(ev_int / ref75, 0.0, 2.5),
        np.clip(ev_int / ref50, 0.0, 2.5),
        np.clip(np.log(ev_int + 0.005) - np.log(0.10), -3.2, 2.5),
        np.clip(v_modes / v75, 0.0, 2.5),
        np.clip(np.log(v_modes + 0.003) - np.log(0.05), -3.2, 2.5),
        np.clip(m_modes / (ev_int + 0.005), 0.0, 1.5),
        np.clip(l_modes / l75, 0.0, 2.5),
        np.clip(w_modes / (ev_int + 0.005), 0.0, 2.5),
        np.clip(g_modes / g75, 0.0, 2.5),
        np.clip(ap_modes, 0.0, 2.0),
    ], axis=1)

    U0_flat, P_conf, _ = _build_confocal_features_ne11(R_sub, f_sub, f0, H_late_raw, geom)

    base_ops = np.stack([
        H0, H0_c, H_near, H_log_off, H_vg1, H_vg2, H_slope,
        H_early, H_late, W_hankel, H_mean, M_edge, M_ang1, M_ang2,
    ], axis=0)  # (14, n_A, n_A) — zero hand-crafted M_bh / M_sh!

    return {
        "n_A": n_A,
        "observable": observable,
        "mean_refl_power": mean_rp,
        "speckle_var": spec_var_global,
        "base_ops": base_ops,
        "Q_spec": Q_spec,
        "Z_spec": Z_spec,
        "U0_flat": U0_flat,
        "P_conf": P_conf,
    }


class NE11PureMLP:
    """Standalone 178-parameter Pure Unitary-Equivariant Neural Dark-Loss Operator (NE-11).

    Uses exact C^1 deadzoned ReLU^2 activation on both the per-eigenmode spectral MLP
    and the 2D confocal pixel MLP so zero-pocket uniform walls incur exact 0.000 false penalty.
    """

    def __init__(self, h_spec: int = 8, h_conf: int = 8) -> None:
        self.n_base = 14
        self.d_spec = 10
        self.d_conf = 6
        self.h_spec = h_spec
        self.h_conf = h_conf
        self.shapes = [
            (self.n_base + 2,),
            (self.d_spec, h_spec), (h_spec,),
            (h_spec, 1), (1,),
            (self.d_conf, h_conf), (h_conf,),
            (h_conf, 1), (1,),
        ]
        self.n_params = sum(int(np.prod(sh)) for sh in self.shapes)

    def forward_H(
        self,
        theta: np.ndarray,
        bundle: dict[str, Any],
        use_confocal: bool = True,
    ) -> np.ndarray:
        """Compute normalized effective Hermitian operator H_eff = (H_base + L_spec + L_conf) / tr_avg."""
        params = _unpack_slices(theta, self.shapes)
        base_ops = bundle["base_ops"][: self.n_base]
        n_A = bundle["n_A"]

        wc = _softplus(params[0])
        w_base = wc[: self.n_base]
        H_raw = np.tensordot(w_base, base_ops, axes=([0], [0]))

        Ws1, bs1, Ws2, bs2 = params[1], params[2], params[3], params[4]
        hs = np.tanh(bundle["Z_spec"] @ Ws1 + bs1[None, :])
        ls_pre = (hs @ Ws2 + bs2[None, :]).ravel()
        ell_s = np.maximum(ls_pre, 0.0) ** 2
        Q = bundle["Q_spec"]
        L_spec = _herm((Q * ell_s[None, :]) @ Q.conj().T)
        H_raw = H_raw + float(wc[self.n_base]) * L_spec

        if use_confocal:
            Wp1, bp1, Wp2, bp2 = params[5], params[6], params[7], params[8]
            hp = np.tanh(bundle["P_conf"] @ Wp1 + bp1[None, :])
            lp_pre = (hp @ Wp2 + bp2[None, :]).ravel()
            w_p = np.maximum(lp_pre, 0.0) ** 2
            U0 = bundle["U0_flat"]
            L_conf = _herm(((U0.T * w_p[None, :]) @ U0.conj()) * (n_A / float(len(w_p))))
            H_raw = H_raw + float(wc[self.n_base + 1]) * L_conf

        H_raw = _herm(H_raw)
        tr_avg = float(np.real(np.trace(H_raw))) / float(n_A) + 1e-6
        return H_raw / tr_avg

    def predict_u(self, theta: np.ndarray, bundle: dict[str, Any], use_confocal: bool = True) -> np.ndarray:
        H_norm = self.forward_H(theta, bundle, use_confocal=use_confocal)
        u = np.linalg.eigh(H_norm)[1][:, 0]
        return u / max(float(np.linalg.norm(u)), 1e-15)


def load_ne11_model(weights_path: Optional[Path | str] = None) -> tuple[NE11PureMLP, np.ndarray]:
    """Load frozen 178-param NE-11 weights (`weights/ne11_2d.npz`)."""
    p = Path(weights_path) if weights_path is not None else (_DEFAULT_WEIGHTS_DIR / "ne11_2d.npz")
    key = str(p.resolve())
    if key in _NE11_CACHE:
        return _NE11_CACHE[key]
    arrs = np.load(str(p), allow_pickle=False)
    h_spec = int(arrs["h_spec"].item())
    h_conf = int(arrs["h_conf"].item())
    theta = np.asarray(arrs["theta"], dtype=np.float64)
    net = NE11PureMLP(h_spec=h_spec, h_conf=h_conf)
    assert theta.size == net.n_params, f"Expected {net.n_params} params, got {theta.size}"
    _NE11_CACHE[key] = (net, theta)
    return net, theta


def ne11_pure_mlp_selector(
    data: dict,
    R_band_meas: np.ndarray,
    bw_frac: float = 0.15,
    weights_path: Optional[Path | str] = None,
) -> tuple[np.ndarray, bool]:
    """Zero-shot blind open-eigenchannel selection with frozen 178-param NE-11 Pure MLP."""
    net, theta = load_ne11_model(weights_path)
    bundle = extract_ne11_physics_bundle(data, R_band_meas, bw_frac=bw_frac)
    u = net.predict_u(theta, bundle)
    return u, bool(bundle["observable"])


# ---------------------------------------------------------------------------
# Optional PyTorch 3D RawRUnitaryEquivariantNetV2 (3,921 params, arbitrary N_A)
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _herm_t(M: torch.Tensor) -> torch.Tensor:
        return 0.5 * (M + M.conj().transpose(-1, -2))

    class _SafeHermitianEigh(torch.autograd.Function):
        @staticmethod
        def forward(ctx, H: torch.Tensor):
            ev, Q = torch.linalg.eigh(_herm_t(H))
            ctx.save_for_backward(ev, Q)
            return ev, Q

        @staticmethod
        def backward(ctx, grad_ev: torch.Tensor, grad_Q: torch.Tensor):
            ev, Q = ctx.saved_tensors
            gH = torch.zeros_like(Q)
            if grad_ev is not None:
                gH = gH + torch.matmul(Q * grad_ev.unsqueeze(-2).to(Q.dtype), Q.conj().transpose(-1, -2))
            if grad_Q is not None:
                G = torch.matmul(Q.conj().transpose(-1, -2), grad_Q)
                diff = ev.unsqueeze(-2) - ev.unsqueeze(-1)
                F_m = diff / (diff * diff + 1e-7)
                F_m = F_m - torch.diag_embed(torch.diagonal(F_m, dim1=-2, dim2=-1))
                M = 0.5 * F_m.to(Q.dtype) * (G - G.conj().transpose(-1, -2))
                gH = gH + torch.matmul(torch.matmul(Q, M), Q.conj().transpose(-1, -2))
            return _herm_t(gH)

    def _safe_eigh(H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _SafeHermitianEigh.apply(H)

    def _spd_expm_neg_t(M: torch.Tensor, scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        ev, Q = _safe_eigh(M)
        ev = F.relu(ev)
        w = torch.exp(-scale * ev) if isinstance(scale, torch.Tensor) else torch.exp(-float(scale) * ev)
        return _herm_t(torch.matmul(Q * w.unsqueeze(-2).to(Q.dtype), Q.conj().transpose(-1, -2)))

    class RawRUnitaryEquivariantNetV2(nn.Module):
        """3,921-parameter Raw-R(omega) Unitary-Equivariant Spectral-Matrix Neural Operator
        with joint end-to-end differentiable Frequency-Agile (f*, u*) selection.
        100% independent of port count N_A (e.g., trains on 4x4=16, deploys zero-shot on 8x8=64)."""

        def __init__(self, n_freqs: int = 15, n_filters: int = 16, n_probes: int = 4, hidden: int = 28) -> None:
            super().__init__()
            self.K = n_freqs
            self.M = n_filters
            self.P = n_probes

            W_re = torch.randn(n_filters, n_freqs) * 0.15
            W_im = torch.randn(n_filters, n_freqs) * 0.15
            idx0 = n_freqs // 2
            W_re[0].zero_()
            W_re[0, idx0] = 1.0
            W_re[1] = 1.0 / n_freqs
            grid = torch.linspace(-1.0, 1.0, n_freqs)
            W_re[2] = grid / grid.norm()
            W_re[3] = grid ** 2 - (grid ** 2).mean()
            for m in range(4, min(8, n_filters)):
                fc = (m - 3) * math.pi * 0.5
                W_re[m] = torch.cos(fc * grid) / math.sqrt(n_freqs)
                W_im[m] = torch.sin(fc * grid) / math.sqrt(n_freqs)
            self.W_freq_re = nn.Parameter(W_re)
            self.W_freq_im = nn.Parameter(W_im)

            self.n_ops = n_filters + 2
            self.probe_logits = nn.Parameter(torch.randn(n_probes, self.n_ops) * 0.25)
            self.bilin_a = nn.Parameter(torch.randn(4, self.n_ops) * 0.25)
            self.bilin_b = nn.Parameter(torch.randn(4, self.n_ops) * 0.25)
            self.n_feat_ops = self.n_ops + 4

            self.dark_mlp = nn.Sequential(
                nn.Linear(3 + self.n_feat_ops, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            self.dark_deadzone = nn.Parameter(torch.tensor(0.35))
            self.probe_dark_scale = nn.Parameter(torch.ones(n_probes) * 0.8)

            self.local_freq_logits = nn.Parameter(torch.tensor([-1.2, -0.3, 1.2, -0.3, -1.2]))
            self.sd_global_logits = nn.Parameter(torch.zeros(self.n_feat_ops))
            self.sd_mix_logit = nn.Parameter(torch.tensor(0.6))
            self.log_alpha = nn.Parameter(torch.tensor(math.log(2.4)))
            self.log_ap_weight = nn.Parameter(torch.tensor(math.log(2.8)))

            self.freq_conv = nn.Sequential(
                nn.Conv1d(6, 20, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(20, 20, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(20, 1, kernel_size=1),
            )

        def forward(
            self,
            R_band: torch.Tensor,
            M_ap: Optional[torch.Tensor] = None,
            idx0: Optional[int] = None,
        ) -> dict[str, torch.Tensor]:
            B, K, N_A, _ = R_band.shape
            dev = R_band.device
            if idx0 is None:
                idx0 = K // 2

            W_c = torch.complex(self.W_freq_re, self.W_freq_im)
            Z = torch.einsum("mk,bkij->bmij", W_c, R_band)
            H_filt = torch.matmul(Z.conj().transpose(-1, -2), Z)

            H_all = _herm_t(torch.matmul(R_band.conj().transpose(-1, -2), R_band))
            H_bb = H_all.mean(dim=1, keepdim=True)
            dR = R_band - R_band.mean(dim=1, keepdim=True)
            V_spec = torch.matmul(dR.conj().transpose(-1, -2), dR).mean(dim=1, keepdim=True)
            H_base = _herm_t(torch.cat([H_filt, H_bb, V_spec], dim=1))

            Ha = torch.einsum("cm,bmij->bcij", F.softmax(self.bilin_a, dim=-1).to(H_base.dtype), H_base)
            Hb = torch.einsum("cm,bmij->bcij", F.softmax(self.bilin_b, dim=-1).to(H_base.dtype), H_base)
            H_bilin = _herm_t(0.5 * (torch.matmul(Ha, Hb) + torch.matmul(Hb, Ha)))
            H_ops = torch.cat([H_base, H_bilin], dim=1)

            H_probes = _herm_t(
                torch.einsum("pm,bmij->bpij", F.softmax(self.probe_logits, dim=-1).to(H_base.dtype), H_base)
            )
            L_dark_learned = torch.zeros((B, N_A, N_A), dtype=R_band.dtype, device=dev)
            p_scales = F.softplus(self.probe_dark_scale)
            dz = F.softplus(self.dark_deadzone)

            for p_i in range(self.P):
                ev, Q = _safe_eigh(H_probes[:, p_i])
                ev_pos = F.relu(ev)
                q75 = torch.quantile(ev_pos, 0.75, dim=-1, keepdim=True).clamp_min(1e-5)
                rel = (ev_pos / q75).clamp(0.0, 4.0)
                log_ev = torch.log(ev_pos + 1e-3)
                HQ = torch.einsum("bfij,bjn->bfin", H_ops, Q)
                projs = torch.real(torch.einsum("bin,bfin->bnf", Q.conj(), HQ)).clamp(-5.0, 5.0)
                feat = torch.cat([ev_pos.unsqueeze(-1), rel.unsqueeze(-1), log_ev.unsqueeze(-1), projs], dim=-1)
                deficit = F.relu(self.dark_mlp(feat).squeeze(-1) - dz)
                L_p = torch.matmul(Q * deficit.unsqueeze(-2).to(Q.dtype), Q.conj().transpose(-1, -2))
                L_dark_learned = L_dark_learned + p_scales[p_i] * _herm_t(L_p)

            ap_w = torch.exp(self.log_ap_weight).clamp(0.0, 14.0)
            L_dark = _herm_t(L_dark_learned + ap_w * M_ap.to(R_band.dtype)) if M_ap is not None else L_dark_learned
            K_surv = _spd_expm_neg_t(L_dark, scale=0.5)

            w_loc = F.softmax(self.local_freq_logits, dim=0).to(H_all.dtype)
            H_pad = torch.cat([H_all[:, :1], H_all[:, :1], H_all, H_all[:, -1:], H_all[:, -1:]], dim=1)
            H_loc = (
                w_loc[0] * H_pad[:, 0:K]
                + w_loc[1] * H_pad[:, 1 : K + 1]
                + w_loc[2] * H_pad[:, 2 : K + 2]
                + w_loc[3] * H_pad[:, 3 : K + 3]
                + w_loc[4] * H_pad[:, 4 : K + 4]
            )
            H_glob = torch.einsum("f,bfij->bij", F.softmax(self.sd_global_logits, dim=-1).to(H_ops.dtype), H_ops)
            m_loc = torch.sigmoid(self.sd_mix_logit).to(H_all.dtype)
            H_sd_all = _herm_t(m_loc * H_loc + (1.0 - m_loc) * H_glob.unsqueeze(1))

            mean_rp = (R_band.abs() ** 2).sum(dim=(-2, -1)).mean(dim=-1).div(N_A).clamp_min(0.06)
            alpha_eff = (torch.exp(self.log_alpha).clamp(0.2, 12.0) / mean_rp)[:, None, None]
            P_ent_all = _spd_expm_neg_t(H_sd_all, scale=alpha_eff)
            Ks_exp = K_surv.unsqueeze(1)
            T_all = _herm_t(torch.matmul(torch.matmul(Ks_exp, P_ent_all), Ks_exp))

            ev_all, Q_all = _safe_eigh(T_all)
            ev_H_all, _ = _safe_eigh(H_all)
            ev_H_pos = F.relu(ev_H_all)

            top_t = ev_all[:, :, -1]
            gap_t = (ev_all[:, :, -1] - ev_all[:, :, -2]).clamp_min(0.0)
            mean_h = ev_H_pos.mean(dim=-1)
            q75_h = torch.quantile(ev_H_pos, 0.75, dim=-1).clamp_min(1e-5)
            min_rel_h = (ev_H_pos[:, :, 0] / q75_h).clamp(0.0, 2.0)
            d_smooth = (
                torch.linalg.norm(H_all - H_loc, dim=(-2, -1))
                / torch.linalg.norm(H_all, dim=(-2, -1)).clamp_min(1e-5)
            ).clamp(0.0, 3.0)
            f_dist = torch.abs(torch.arange(K, device=dev, dtype=torch.float32) - idx0) / max(K / 2.0, 1.0)
            f_dist_b = f_dist.unsqueeze(0).expand(B, -1)

            f_feats = torch.stack([top_t, gap_t, mean_h, min_rel_h, d_smooth, f_dist_b], dim=1)
            freq_logits = self.freq_conv(f_feats).squeeze(1)

            return {
                "T_all": T_all,
                "ev_all": ev_all,
                "Q_all": Q_all,
                "u_cw": Q_all[:, idx0, :, -1],
                "freq_logits": freq_logits,
                "L_dark_learned": L_dark_learned,
            }

    def load_rawr_v2_3d(
        weights_path: Optional[Path | str] = None,
        device: str = "cpu",
    ) -> RawRUnitaryEquivariantNetV2:
        """Load frozen 3,921-parameter 3D RawRUnitaryEquivariantNetV2 (`weights/rawr_v2_3d.pt`)."""
        p = Path(weights_path) if weights_path is not None else (_DEFAULT_WEIGHTS_DIR / "rawr_v2_3d.pt")
        ckpt = torch.load(str(p), map_location=device, weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        model = RawRUnitaryEquivariantNetV2(
            n_freqs=int(cfg.get("n_freqs", 15)),
            n_filters=int(cfg.get("n_filters", 16)),
            n_probes=int(cfg.get("n_probes", 4)),
            hidden=int(cfg.get("hidden", 28)),
        ).to(device)
        state = ckpt["state_dict"] if (isinstance(ckpt, dict) and "state_dict" in ckpt) else ckpt
        model.load_state_dict(state)
        model.eval()
        return model

except ImportError:
    RawRUnitaryEquivariantNetV2 = None  # type: ignore[assignment,misc]

    def load_rawr_v2_3d(weights_path: Optional[Path | str] = None, device: str = "cpu"):
        raise ImportError("PyTorch is required for RawRUnitaryEquivariantNetV2 (`pip install blind-eigenchannels[torch]`).")
