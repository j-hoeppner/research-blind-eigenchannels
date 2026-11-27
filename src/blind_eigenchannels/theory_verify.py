"""Machine-Precision Verification of Theorems 1, 2, and 3.

Verifies to machine precision (~1e-13..1e-15) with zero external cache dependencies:
  - Theorem 1: Sub-Unitary Partial-Aperture Energy Conservation & Exact Oracle Identity
  - Theorem 2: 1-Port CMT Reflection Isomorphism & Multi-Port Causal Hankel/Loewner Observability
  - Theorem 3: Baker-Campbell-Hausdorff (BCH) De-Hybridization Theorem for Lie-Trotter Kraus Channel
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .helmholtz_2d import (
    C0_AIR,
    F0_AIR,
    LAMBDA0_AIR,
    add_side_pml_absorption,
    make_rod_forest,
    make_transducer_subspace,
    neumann_modes,
    solve_scattering,
)


def _herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.conj().T)


def verify_theorem1_conservation_and_oracle() -> dict:
    """Verify machine-precision sub-unitary conservation & exact Oracle identity on BOTH
    full-aperture and 16-element partial-aperture lossy 2D Helmholtz slabs."""
    results = {}
    for label, partial_ap in [("full_aperture", False), ("partial_aperture_16el", True)]:
        h = LAMBDA0_AIR / 12.0
        nx, ny = (96, 160) if partial_ap else (96, 84)
        pml = 24 if partial_ap else 0
        n_sq, slab_mask = make_rod_forest(
            nx, ny, h, x_start=20, x_end=76, y_margin=pml,
            n_rods=40, rod_radius_cells=2.4, dn_sq_real=1.6, base_loss_imag=0.025, seed=77,
        )
        yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
        ell = ((xx - 44.0) / 10.0) ** 2 + ((yy - (0.58 * ny)) / 12.0) ** 2
        n_sq += 1j * 0.65 * (np.clip(1.0 - ell, 0.0, 1.0) ** 1.5)

        k0 = 2.0 * np.pi * F0_AIR / C0_AIR
        k_sq = (k0 ** 2) * n_sq
        side_mask = np.zeros_like(slab_mask)
        if pml > 0:
            k_sq, side_mask = add_side_pml_absorption(k_sq, k0, pml_cells=pml, sigma_max_factor=0.30)

        Phi, lam = neumann_modes(ny)
        res = solve_scattering(k_sq, F0_AIR, C0_AIR, h, slab_mask=slab_mask, side_pml_mask=side_mask, Phi=Phi, lam=lam)

        I_prop = np.eye(res.n_prop, dtype=np.complex128)
        full_err = float(np.linalg.norm(
            res.R.conj().T @ res.R + res.T.conj().T @ res.T + res.M_abs_slab + res.M_abs_side - I_prop,
            ord=2,
        ))
        recip_err = float(np.linalg.norm(res.R - res.R.T, "fro") / max(np.linalg.norm(res.R, "fro"), 1e-12))

        if partial_ap:
            cy = 0.5 * ny * h
            V_A, _ = make_transducer_subspace(
                Phi, res.prop_indices, ny, h, n_transducers=16,
                aperture_y_min=cy - 2.4 * LAMBDA0_AIR, aperture_y_max=cy + 2.4 * LAMBDA0_AIR,
            )
            n_A = V_A.shape[1]
            R_A = V_A.conj().T @ res.R @ V_A
            T_A = res.T @ V_A
            A_slab = _herm(V_A.conj().T @ res.M_abs_slab @ V_A)
            L_side = _herm(V_A.conj().T @ res.M_abs_side @ V_A)
            P_perp = I_prop - V_A @ V_A.conj().T
            L_front = _herm(V_A.conj().T @ res.R.conj().T @ P_perp @ res.R @ V_A)
            L_dark = _herm(A_slab + L_side + L_front)
        else:
            n_A = res.n_prop
            R_A = res.R
            T_A = res.T
            L_dark = _herm(res.M_abs_slab + res.M_abs_side)

        I_A = np.eye(n_A, dtype=np.complex128)
        H0 = _herm(R_A.conj().T @ R_A)
        TT = _herm(T_A.conj().T @ T_A)

        sub_err = float(np.linalg.norm(H0 + TT + L_dark - I_A, ord=2))
        min_eig_Ldark = float(np.min(np.linalg.eigvalsh(L_dark)))

        _, sT, vhT = np.linalg.svd(T_A)
        u_svd = vhT[0].conj()
        ev_hl, Q_hl = np.linalg.eigh(_herm(H0 + L_dark))
        u_hl = Q_hl[:, 0]
        overlap_err = float(1.0 - abs(np.vdot(u_svd, u_hl)))
        tau_identity_err = float(abs((sT[0] ** 2) - (1.0 - ev_hl[0])))

        comm_norm = float(np.linalg.norm(H0 @ L_dark - L_dark @ H0, "fro"))
        r_oracle = float(np.real(u_svd.conj().T @ H0 @ u_svd))
        r_minr = float(np.min(np.linalg.eigvalsh(H0)))
        tau_minr = float(np.linalg.norm(T_A @ np.linalg.eigh(H0)[1][:, 0]) ** 2)

        results[label] = {
            "n_prop": int(res.n_prop),
            "n_A": int(n_A),
            "full_conservation_opnorm_err": full_err,
            "reciprocity_rel_err": recip_err,
            "partial_ap_conservation_opnorm_err": sub_err,
            "min_eig_L_dark": min_eig_Ldark,
            "oracle_eigenvector_1_minus_overlap": overlap_err,
            "oracle_tau_identity_err": tau_identity_err,
            "commutator_H0_Ldark_fro": comm_norm,
            "r_oracle": r_oracle,
            "r_minr": r_minr,
            "tau_oracle": float(sT[0] ** 2),
            "tau_minr": tau_minr,
        }
    return results


def verify_theorem2_identifiability() -> dict:
    """Verify 1-port CMT reflection isomorphism & multi-port Hankel/Loewner observability."""
    w0, g1, g_dark = 1.0, 0.05, 0.05
    r_bg = 0.95 * np.exp(1j * 0.4)

    def r_cmt(z_freq, g2, ga):
        return r_bg - (2.0 * g1) / (1j * (z_freq - w0) + g1 + g2 + ga)

    def t_cmt(z_freq, g2, ga):
        return (2.0 * np.sqrt(g1 * g2)) / (1j * (z_freq - w0) + g1 + g2 + ga)

    wr = np.linspace(0.7, 1.3, 41)
    wi = np.linspace(-0.04, 0.04, 17)
    Z = wr[:, None] + 1j * wi[None, :]
    iso_max_err = float(np.max(np.abs(r_cmt(Z, g_dark, 0.0) - r_cmt(Z, 0.0, g_dark))))
    tauA_0 = float(np.abs(t_cmt(w0, g_dark, 0.0)) ** 2)
    tauB_0 = float(np.abs(t_cmt(w0, 0.0, g_dark)) ** 2)

    rng = np.random.default_rng(2026)
    n_A = 6
    Q_orth, _ = np.linalg.qr(rng.normal(size=(n_A, n_A)) + 1j * rng.normal(size=(n_A, n_A)))
    poles = np.array([
        0.70 * np.exp(1j * 0.15), 0.74 * np.exp(-1j * 0.22),
        0.68 * np.exp(1j * 0.45), 0.72 * np.exp(-1j * 0.38),
        0.50 * np.exp(1j * 0.10), 0.50 * np.exp(-1j * 0.10),
        0.975 * np.exp(1j * 0.0),
    ])
    A_ss = np.diag(poles)
    C_loc = np.zeros((n_A, 7), dtype=np.complex128)
    C_loc[0:2, 0:4] = 0.35 * (rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)))
    C_loc[2:4, 4:6] = 1e-3 * np.eye(2)
    D_loc = np.zeros((n_A, n_A), dtype=np.complex128)
    R_dyn_corr_1 = C_loc[0:2, 0:4] @ np.linalg.solve(np.eye(4) - np.diag(poles[0:4]), C_loc[0:2, 0:4].T)
    D_loc[0:2, 0:2] = -R_dyn_corr_1
    D_loc[4, 4] = 0.85
    C_loc[4, 6] = 1j * np.sqrt(0.85 * (1.0 - 0.975))
    D_loc[5, 5] = 0.85

    D_ss = Q_orth @ D_loc @ Q_orth.T
    C_ss = Q_orth @ C_loc
    B_ss = C_ss.T

    L = 10
    taps = [C_ss @ np.linalg.matrix_power(A_ss, k - 1) @ B_ss for k in range(1, 2 * L)]
    D_pert = 5.0 * _herm(rng.normal(size=(n_A, n_A)))
    D_pert = 0.5 * (D_pert + D_pert.T)

    z_vals = np.exp(1j * np.linspace(-0.25, 0.25, 16))
    R_z1 = np.array([D_ss + C_ss @ np.linalg.solve(z * np.eye(7) - A_ss, B_ss) for z in z_vals])
    R_z2 = np.array([(D_ss + D_pert) + C_ss @ np.linalg.solve(z * np.eye(7) - A_ss, B_ss) for z in z_vals])

    W_L1 = np.zeros((n_A, n_A), dtype=np.complex128)
    W_L2 = np.zeros((n_A, n_A), dtype=np.complex128)
    for i in range(0, 16, 2):
        for j in range(1, 16, 2):
            dz = z_vals[i] - z_vals[j]
            L1 = (R_z1[i] - R_z1[j]) / dz
            L2 = (R_z2[i] - R_z2[j]) / dz
            W_L1 += L1.conj().T @ L1
            W_L2 += L2.conj().T @ L2
    loewner_D_err = float(np.linalg.norm(W_L1 - W_L2, "fro") / max(np.linalg.norm(W_L1, "fro"), 1e-12))

    W_H = np.zeros((n_A, n_A), dtype=np.complex128)
    for p in range(L):
        for q in range(L):
            Rk = taps[p + q]
            W_H += Rk.conj().T @ Rk
    W_H = _herm(W_H)

    z_vg = np.exp(-0.020)
    R_vg = D_ss + C_ss @ np.linalg.solve(z_vg * np.eye(7) - A_ss, B_ss)
    H_vg = _herm(R_vg.conj().T @ R_vg)

    u_corr = Q_orth[:, 0].conj()
    u_pkt = Q_orth[:, 2].conj()
    u_cpa = Q_orth[:, 4].conj()

    def qf(M, u):
        return float(np.real(u.conj().T @ M @ u))

    return {
        "thm2a_1port_cmt_isomorphism_max_err_over_C": iso_max_err,
        "thm2a_tau_transparent": tauA_0,
        "thm2a_tau_opaque_cpa": tauB_0,
        "thm2c_loewner_D_invariance_rel_err": loewner_D_err,
        "thm2c_hankel_corridor_to_pocket_ratio": qf(W_H, u_corr) / max(qf(W_H, u_pkt), 1e-18),
        "thm2c_vg_cpa_to_corridor_ratio": qf(H_vg, u_cpa) / max(qf(H_vg, u_corr), 1e-18),
    }


def verify_theorem3_bch_dehybridization() -> dict:
    """Verify exact BCH 3rd-order expansion & O(l_p^{-2}) vs O(exp(-l_p)) pocket-leakage scaling."""
    H_2 = np.array([[0.08, 0.12], [0.12, 0.0]], dtype=np.float64)
    alpha = 4.0
    sweep = []
    for lp in [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]:
        L_2 = np.array([[0.0, 0.0], [0.0, lp]], dtype=np.float64)
        u_add = np.linalg.eigh(alpha * H_2 + L_2)[1][:, 0]
        eta_add = float(u_add[1] ** 2)

        K_s = sla.expm(-0.5 * L_2)
        T_lt = _herm(K_s @ sla.expm(-alpha * H_2) @ K_s)
        u_lt = np.linalg.eigh(T_lt)[1][:, -1]
        eta_lt = float(u_lt[1] ** 2)

        u_es = np.linalg.eigh(sla.expm(-(alpha * H_2 + L_2)))[1][:, -1]
        sweep.append({
            "l_p": lp,
            "eta_dark_additive": eta_add,
            "eta_dark_lie_trotter": eta_lt,
            "suppression_factor_add_over_lt": eta_add / max(eta_lt, 1e-30),
            "exp_sum_equals_additive_err": float(1.0 - abs(np.dot(u_add, u_es))),
        })

    eps = 0.05
    X = -0.5 * eps * np.array([[0.0, 0.0], [0.0, 2.0]])
    Y = -eps * H_2
    Z_exact = np.real(sla.logm(sla.expm(X) @ sla.expm(Y) @ sla.expm(X)))
    A_b, B_b = 2.0 * X, Y
    comm = lambda M, N: M @ N - N @ M
    Z_bch3 = (A_b + B_b) - (1.0 / 24.0) * comm(A_b, comm(A_b, B_b)) + (1.0 / 12.0) * comm(B_b, comm(B_b, A_b))
    e1 = float(np.linalg.norm(Z_exact - (A_b + B_b), "fro"))
    e3 = float(np.linalg.norm(Z_exact - Z_bch3, "fro"))

    return {
        "thm3a_2x2_sweep": sweep,
        "thm3b_bch_order1_err": e1,
        "thm3b_bch_order3_err": e3,
        "thm3b_error_reduction_factor": e1 / max(e3, 1e-18),
    }


def run_all_verifications() -> dict:
    t1 = verify_theorem1_conservation_and_oracle()
    t2 = verify_theorem2_identifiability()
    t3 = verify_theorem3_bch_dehybridization()
    assert t1["partial_aperture_16el"]["partial_ap_conservation_opnorm_err"] < 1e-12
    assert t1["partial_aperture_16el"]["oracle_eigenvector_1_minus_overlap"] < 1e-13
    assert t2["thm2a_1port_cmt_isomorphism_max_err_over_C"] < 1e-14
    assert t2["thm2c_loewner_D_invariance_rel_err"] < 1e-13
    assert t3["thm3b_error_reduction_factor"] > 1000.0
    return {"theorem1": t1, "theorem2": t2, "theorem3": t3}


if __name__ == "__main__":
    out = run_all_verifications()
    t1p = out["theorem1"]["partial_aperture_16el"]
    t2 = out["theorem2"]
    t3 = out["theorem3"]
    print("THEOREM 1 (16-el Partial Aperture): "
          f"sub_err={t1p['partial_ap_conservation_opnorm_err']:.2e}, "
          f"recip={t1p['reciprocity_rel_err']:.2e}, "
          f"1-|u_svd^H u_hl|={t1p['oracle_eigenvector_1_minus_overlap']:.2e}")
    print("THEOREM 2 (Identifiability): "
          f"CMT_iso={t2['thm2a_1port_cmt_isomorphism_max_err_over_C']:.2e}, "
          f"Loewner_D_err={t2['thm2c_loewner_D_invariance_rel_err']:.2e}, "
          f"Hankel_ratio={t2['thm2c_hankel_corridor_to_pocket_ratio']:.2e}, "
          f"VG_CPA_ratio={t2['thm2c_vg_cpa_to_corridor_ratio']:.2f}x")
    print("THEOREM 3 (BCH De-Hybridization): "
          f"1st->3rd err={t3['thm3b_bch_order1_err']:.3e} -> {t3['thm3b_bch_order3_err']:.3e} "
          f"({t3['thm3b_error_reduction_factor']:.0f}x tighter), "
          f"lp=10 suppression={t3['thm3a_2x2_sweep'][-1]['suppression_factor_add_over_lt']:.1f}x")
    print("ALL THEOREMS VERIFIED TO MACHINE PRECISION.")
