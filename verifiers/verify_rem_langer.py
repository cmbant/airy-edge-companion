"""
Numerical checks accompanying remainder.tex Propositions 1.1-1.3 (the proofs are in the note; this script
is evidence, not a proof):
  1. Proposition 1.1 (proved in the note): the closed form C_* = 4 * pi * (3*pi/2)^(1/3) of Lemma ID,
     checked both via the large-lobe Euler-Maclaurin limit and continuum-subtracted window products.
  2. Proposition 1.2 (proved in the note, with relative error exp(O(c'^(-2/3))) in part (2)): the
     real-analytic Langer coordinate tau(x) on (0, infty), the exact lobe action identity
     -(U+L)(x) = 2*pi*k_tip*|tau(x)|^(3/2), and the observed size of the relative error of the comb-to-Airy
     formula across lobe points, band cell midpoints and exact cell minima x = chi'_k (numerical evidence:
     max |log error| c'^(2/3) stays bounded for c <= 4096, matching the proved O(c'^(-2/3)) rate).
  3. Proposition 1.3 (proved in the note given lem:A.4 and (F-far); this section is numerical evidence for
     its decimal evaluation only): the closed-form (c')^(-1/3) vacuum threshold shift of the retired note a research note and
     a research note and its comparison with direct quadrature of the Cardy pairing at c <= 2048 (offsets
     of about 1.2-1.4% that do not visibly decay over this range; consistent with the O(c'^(-1/3))
     relative error the proof leaves at finite c). The ball-arithmetic enclosure of I_M(infty) is in
     certify_spinless_details.py.
"""
import sys
import time
import numpy as np
from scipy.special import ai_zeros, airy, ive
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, "code")
import explore_upper_comb as euc

t_start = time.time()
XI = euc.XI
XB = euc.XB
KTIP = euc.KTIP
A1 = euc.A1
kappa = (1.5 * np.pi) ** (2.0 / 3.0)
INV_LAMBDA_V = 1.0 / 12.0 + XB
A_OPT = (2.0 / 3.0) * XI * (KTIP ** (-2.0 / 3.0)) * abs(A1) / kappa
C_star = 4.0 * np.pi * np.sqrt(kappa)

print("=== 1. Exact Closed Form C_* = 4*pi*(3*pi/2)^(1/3) (Proposition 1.1) ===")
print(f"C_*      = {C_star:.15f}")
print(f"log(C_*) = {np.log(C_star):.15f}  (cf. a research note empirical 3.04776)")

M_z = 30000
a_z, _, _, aip_z = ai_zeros(M_z)
k_z = np.arange(1, M_z + 1, dtype=float)
Phi_z = (k_z - 0.25) ** (2.0 / 3.0)
Phi_zp1 = (k_z + 0.75) ** (2.0 / 3.0)
u_z = -kappa * Phi_z


def eval_W_design(u_arr, u_sites, ep_u, uf):
    """Evaluate W_D(u) cleanly including at or near Airy zeros a_k."""
    u_arr = np.atleast_1d(u_arr).astype(float)
    ai_v = airy(u_arr)[0]
    out = np.empty_like(u_arr)
    ep2 = ep_u ** 2
    M = len(u_sites)
    for j, uj in enumerate(u_arr):
        du_a = uj - a_z[1:M]
        du_w = uj - u_sites[1:M]
        near = np.abs(du_a) < 1e-6
        mask = ~near
        lp = np.sum(np.log((du_w[mask] ** 2 + ep2[mask]) / (du_a[mask] ** 2)))
        if np.any(near):
            idx = int(np.where(near)[0][0])
            ak = a_z[idx + 1]
            apk = aip_z[idx + 1]
            dua = du_a[idx]
            ai_over_du = apk * (1.0 + (ak / 6.0) * dua ** 2)
            base = -(ai_over_du ** 2) * (uj - uf) / (uj - a_z[0]) ** 2 * (du_w[idx] ** 2 + ep2[idx])
        else:
            base = -(ai_v[j] ** 2) * (uj - uf) / (uj - a_z[0]) ** 2
        out[j] = base * np.exp(lp)
    return out


# Check 1A: Large-lobe Euler-Maclaurin identity (proof of Proposition 1.1)
sA = np.abs(a_z) / kappa
for R in [20.0, 80.0, 320.0]:
    K = M_z
    disc_lobe = 2.0 * np.sum(np.log(R + sA[:K]))
    # Exact integral 2 * int_0^{K+1/4} log(R + v^(2/3)) dv:
    int_lobe, _ = quad(lambda v: 2.0 * np.log(R + v ** (2.0 / 3.0)), 0.0, K + 0.25, epsabs=1e-12, epsrel=1e-12)
    lhs_rem = disc_lobe - int_lobe + 0.5 * np.log(R)
    print(f"  Large-lobe E-M remainder at R={R:5.1f} (should -> 0 as O(1/R)): {lhs_rem:+.6e}  (R*rem = {R*lhs_rem:+.4f})")
    assert abs(R * lhs_rem) < 0.02

# Check 1B: Continuum-subtracted window product ratio -> 1 as O(1/K)
sig_test = 1.1
ep_u_25 = 0.25 * (Phi_zp1[1:] - Phi_z[1:]) * kappa
w_lim = C_star * kappa * abs(eval_W_design(np.array([-kappa * sig_test]), u_z, ep_u_25, u_z[0])[0])
for K in [5000, 10000, 20000, 30000]:
    kk = np.arange(1, K + 1, dtype=float)
    Pk = (kk - 0.25) ** (2.0 / 3.0)
    Pkp1 = (kk + 0.75) ** (2.0 / 3.0)
    epk = 0.25 * (Pkp1 - Pk)
    T = K + 0.25
    Tau = T ** (2.0 / 3.0)
    cont = (
        2.0 * Tau ** 1.5 * np.log(Tau - sig_test)
        - (4.0 / 3.0) * Tau ** 1.5
        - 4.0 * sig_test * np.sqrt(Tau)
        + 2.0 * (sig_test ** 1.5) * np.log((np.sqrt(Tau) + np.sqrt(sig_test)) / (np.sqrt(Tau) - np.sqrt(sig_test)))
    )
    disc = np.log(abs(sig_test - Pk[0])) + np.sum(np.log((sig_test - Pk[1:]) ** 2 + epk[1:] ** 2))
    ratio = np.exp(disc - cont) / w_lim
    print(f"  Window product / (C_* kappa |W|) at K={K:5d}: {ratio:.9f}  (K*(1-ratio) = {K*(1.0-ratio):.4f})")
    assert abs(K * (1.0 - ratio)) < 0.10

print("\n=== 2. Global Real-Analytic Langer Coordinate tau(x) & Uniform O((c')^(-2/3)) Bound (Proposition 1.2) ===")
s_quad, w_quad = np.polynomial.legendre.leggauss(64)
t_01 = 0.5 * (s_quad + 1.0)
wt_01 = 0.5 * w_quad


def H_analytic(r):
    r = np.atleast_1d(r).astype(float)
    u = 2.0 * np.sinh(0.5 * np.pi * r) ** 2 + np.sqrt(2.0) * np.sinh(np.pi * r)
    r_safe = np.where(r == 0.0, 1.0, r)
    g1 = np.where(r == 0.0, np.sqrt(2.0) * np.pi, u / r_safe)
    out = np.empty_like(r)
    for i0 in range(0, len(r), 4000):
        uu = u[i0 : i0 + 4000, None]
        g2 = 2.0 * np.sum(wt_01[None, :] / np.sqrt(2.0 + uu * (t_01[None, :] ** 2)), axis=1)
        out[i0 : i0 + 4000] = (4.0 / (3.0 * np.pi)) * np.sqrt(g1[i0 : i0 + 4000]) * g2
    return out


def tau_and_deriv(x):
    x = np.atleast_1d(x).astype(float)
    r = x - XI
    tau = np.empty_like(x)
    dtau = np.empty_like(x)
    for i0 in range(0, len(x), 2000):
        rr = r[i0 : i0 + 2000]
        r_mat = rr[:, None] * (t_01[None, :] ** 2)
        H_mat = H_analytic(r_mat.ravel()).reshape(r_mat.shape)
        J_r = np.sum(2.0 * (t_01[None, :] ** 2) * H_mat * wt_01[None, :], axis=1)
        tau[i0 : i0 + 2000] = rr * (J_r / (2.0 * KTIP)) ** (2.0 / 3.0)
        dtau[i0 : i0 + 2000] = (2.0 / 3.0) * ((2.0 * KTIP) ** (-2.0 / 3.0)) * H_analytic(rr) / (J_r ** (1.0 / 3.0))
    return tau, dtau


def inv_tau(tau_target):
    tau_target = np.atleast_1d(tau_target).astype(float)
    x = euc.chi_of_count(KTIP * np.maximum(tau_target, 0.0) ** 1.5, 1.0)
    for _ in range(5):
        tv, dtv = tau_and_deriv(x)
        x = x - (tv - tau_target) / dtv
    return x


def K_smooth_tip(x):
    x = np.atleast_1d(x).astype(float)
    r = x - XI
    tau, _ = tau_and_deriv(x)
    tau_safe = np.where(np.abs(r) < 1e-7, 1.0, np.abs(tau))
    ratio = np.where(np.abs(r) < 1e-7, 1.0, np.tanh(0.5 * np.pi * np.abs(r)) / (0.5 * np.pi * tau_safe))
    return np.log(ratio * np.sqrt(2.0) * np.tanh(0.5 * np.pi * (x + XI)))


lobe_pts = np.linspace(0.01, XI - 1e-6, 12)
max_lobe_err = 0.0
for x0 in lobe_pts:
    lhs = 2.0 * np.pi * KTIP * abs(tau_and_deriv(np.array([x0]))[0][0]) ** 1.5
    rhs, _ = quad(lambda y: (4.0 / 3.0) * np.arccos(np.sinh(np.pi * y)), x0, XI, epsabs=1e-14, epsrel=1e-14)
    max_lobe_err = max(max_lobe_err, abs(lhs - rhs))
tp_grid = tau_and_deriv(np.linspace(0.01, 2.5, 250))[1]
tp_xi = float(tau_and_deriv([XI])[1][0])
print(f"Max error in exact lobe action identity -(U+L) = 2*pi*k_tip*|tau|^1.5: {max_lobe_err:.3e}")
print(f"tau'(x) on [0.01, 2.50]: min = {tp_grid.min():.6f}, max = {tp_grid.max():.6f}, tau'(xi_*) = {tp_xi:.12f}")
assert max_lobe_err < 1e-13 and tp_grid.min() > 0.98 and abs(tp_xi - 1.0) < 1e-12

print("\nUniform O((c')^(-2/3)) test for RAMPED comb across lobe, band midpoints, AND exact cell minima x = chi'_k:")
M_mod = 14000
for c in [256, 1024, 4096]:
    cp = c - 1.0
    lc = (KTIP * cp) ** (-2.0 / 3.0)
    nmax = int(cp * 0.5 * euc._spl(np.sqrt(8.5 - XI))) + 2
    ks = np.arange(1, max(nmax + 2, M_mod + 2))
    cnt = ks - 0.25
    N_Ai = int(np.ceil(cp ** (1.0 / 6.0)))
    cnt[0] = (2.0 / (3.0 * np.pi)) * abs(A1 - 1.20 * cp ** (-1.0 / 3.0)) ** 1.5
    cnt[1:N_Ai] = (2.0 / (3.0 * np.pi)) * np.abs(a_z[1:N_Ai]) ** 1.5

    sig_sites = cnt ** (2.0 / 3.0)
    chi_ref = inv_tau(lc * ((ks[: nmax + 2] - 0.25) ** (2.0 / 3.0)))
    chi = inv_tau(lc * sig_sites[: nmax + 1])
    chi_f = chi[0]
    chi_p = chi[1:-1]
    ell_ref = chi_ref[2 : nmax + 1] - chi_ref[1:nmax]

    N_tr = max(2.0, cp * 0.5 * euc._spl(np.sqrt(cp ** (-0.6))))
    N_II = cp * 0.5 * euc._spl(np.sqrt(0.4))
    eta2_all = np.minimum(0.0625, 0.04 * np.minimum(ks[1:], N_tr) / np.sqrt(cp) + 0.09 * (ks[1:] / cp) ** (5.0 / 6.0))
    eta2_all = np.where(ks[1:] >= N_II, 0.0625, eta2_all)
    eta_all = np.sqrt(eta2_all)
    eps_x = eta_all[: len(ell_ref)] * ell_ref

    C_obj = euc.Comb(c, f=1, eta0=0.25)
    C_obj.chi_f = chi_f
    C_obj.chi = chi_p
    C_obj.eps = eps_x
    C_obj.sin2 = np.sin(0.5 * np.pi * eps_x) ** 2

    u_sites = -kappa * sig_sites[:M_mod]
    uf = u_sites[0]
    Phi_ref = (ks[1 : M_mod + 1] - 0.25) ** (2.0 / 3.0)
    ep_u = eta_all[: M_mod - 1] * np.diff(Phi_ref) * kappa

    # Sample lobe points (where action < 35), 25 midpoints up to x = 1.4, and 25 exact cell minima up to x = 1.4
    x_lobe_cand = np.linspace(0.18, chi_f - 0.3 * lc, 20)
    t_lobe_cand, _ = tau_and_deriv(x_lobe_cand)
    pts_lobe = x_lobe_cand[(2.0 * np.pi * np.maximum(0.0, -t_lobe_cand / lc) ** 1.5) < 35.0]

    idx_band = np.where(chi_p < 1.40)[0]
    s_idx = np.unique(np.linspace(0, len(idx_band) - 2, 25, dtype=int))
    pts_mid = 0.5 * (chi_p[s_idx] + chi_p[s_idx + 1])
    pts_min = chi_p[s_idx]

    for tag, pts in [("lobe", pts_lobe), ("band midpoints", pts_mid), ("EXACT cell minima", pts_min)]:
        tb, _ = tau_and_deriv(pts)
        Ksb = K_smooth_tip(pts)
        Be = np.abs(C_obj.h0e_real(pts)) * np.cosh(0.5 * np.pi * pts) ** 2
        lhs = Be / (2.0 * np.sqrt(2.0) / (np.pi * lc)) ** 1.5
        Wv = C_star * kappa * np.abs(eval_W_design(-kappa * (tb / lc), u_sites, ep_u, uf))
        log_err = np.log(lhs / Wv) + 1.5 * Ksb
        mx = float(np.max(np.abs(log_err)))
        print(f"  c={c:4d} {tag:18s}: max|log_err| = {mx:.5f},  max|log_err|*(c')^(2/3) = {mx * cp**(2.0/3.0):.4f}")
        assert mx * cp ** (2.0 / 3.0) < 2.0

print("\n=== 3. Exact Analytic Formula for the (c')^(-1/3) Vacuum Shift (Proposition 1.3) ===")


def M_weight(x):
    x = np.atleast_1d(x).astype(float)
    r = x - XI
    tau, dtau = tau_and_deriv(x)
    r_safe = np.where(r == 0.0, 1.0, np.abs(r))
    ratio_inv = np.where(r == 0.0, 1.0, (0.5 * np.pi * np.abs(tau)) / np.tanh(0.5 * np.pi * r_safe))
    exp_mKs = ratio_inv / (np.sqrt(2.0) * np.tanh(0.5 * np.pi * (x + XI)))
    num = np.sqrt(x) * (1.0 - np.exp(-4.0 * np.pi * x)) ** 2 / np.cosh(0.5 * np.pi * x) ** 2 * (exp_mKs ** 1.5) / dtau
    den = np.sqrt(XI) * (1.0 - np.exp(-4.0 * np.pi * XI)) ** 2 / np.cosh(0.5 * np.pi * XI) ** 2
    return num / den


mp0 = (M_weight(np.array([XI + 1e-6]))[0] - M_weight(np.array([XI - 1e-6]))[0]) / 2e-6


def integrand_s(s):
    if s < 1e-4:
        return 2.0 * mp0
    x = XI + s * s
    tau, dtau = tau_and_deriv(np.array([x]))
    return (M_weight(np.array([x]))[0] - 1.0) * dtau[0] / (tau[0] ** 1.5) * 2.0 * s


x_top = 14.0
I_s_near = 2.0 * mp0 * 1e-4 + quad(integrand_s, 1e-4, 1e-2, epsabs=1e-11, epsrel=1e-11)[0]
I_s_15_rest, _ = quad(integrand_s, 1e-2, np.sqrt(1.5 - XI), epsabs=1e-11, epsrel=1e-11, limit=200)
I_s_15 = I_s_near + I_s_15_rest
I_s_far, _ = quad(integrand_s, np.sqrt(1.5 - XI), np.sqrt(x_top - XI), epsabs=1e-11, epsrel=1e-11, limit=200)
I_M_trunc15 = I_s_15 - 2.0 / np.sqrt(tau_and_deriv([1.5])[0][0])
I_M_inf = I_s_15 + I_s_far - 2.0 / np.sqrt(tau_and_deriv([x_top])[0][0])
print(f"Hadamard finite-part integral I_M(infty) = {I_M_inf:.10f},  I_M(xmax=1.5) = {I_M_trunc15:.10f}")

# Compute exact d_star and V'(d_star) for N=0, eta0=0.25 reference comb
ep2_25_all = (0.25 * (Phi_zp1 - Phi_z) * kappa) ** 2


def V_ref_eta25(d):
    R1 = float(np.exp(np.sum(np.log(((A1 - u_z[1:]) ** 2 + ep2_25_all[1:]) / (A1 - a_z[1:]) ** 2))))
    n_cut = 3000
    an = a_z[1:n_cut]
    un = u_z[1:n_cut]
    epn2 = ep2_25_all[1:n_cut]
    pref = ((an - un) ** 2 + epn2) * ((A1 - d) - an) / (an - A1) ** 2
    lp = np.zeros(n_cut - 1)
    for s0 in range(1, M_z, 5000):
        s1 = min(s0 + 5000, M_z)
        duw = an[:, None] - u_z[None, s0:s1]
        dua = an[:, None] - a_z[None, s0:s1]
        rat = (duw ** 2 + ep2_25_all[None, s0:s1]) / np.where(dua == 0.0, 1.0, dua ** 2)
        if s0 < n_cut:
            for idx in range(s0 - 1, min(s1, n_cut) - 1):
                rat[idx, idx - (s0 - 1)] = 1.0
        lp += np.sum(np.log(rat), axis=1)
    Pi_d = pref * np.exp(lp)
    tail = 3.0 * Pi_d[-1] * n_cut
    return -d * R1 + float(np.sum(Pi_d)) + tail


d_star = brentq(V_ref_eta25, 0.28, 0.31, xtol=1e-10)
Vp_25 = (V_ref_eta25(d_star + 1e-6) - V_ref_eta25(d_star - 1e-6)) / 2e-6
avg_exact_25 = np.cosh(2.0 * np.pi * 0.25) / (2.0 * np.pi)
c_tail_25 = avg_exact_25 / np.sqrt(kappa)
pred_shift_inf = -(c_tail_25 * (KTIP ** (-1.0 / 3.0)) * I_M_inf) / Vp_25
pred_shift_15 = -(c_tail_25 * (KTIP ** (-1.0 / 3.0)) * I_M_trunc15) / Vp_25
print(f"eta0=0.25 comb: d_* = {d_star:.8f}, V'(d_*) = {Vp_25:.8f}, <W|u|^1.5> = {avg_exact_25:.8f}")
print(f"Analytic prediction for lim (d_vac(c) - d_*)*(c')^(1/3): {pred_shift_inf:.6f} (full band), {pred_shift_15:.6f} (xmax=1.5)")
print(f"Corresponding Delta shift -(A_opt/|a_1|)*|pred|:         {(A_OPT/abs(A1))*pred_shift_inf:.6f} (cf. a research note S7 empirical -0.116)")

gl8_x, gl8_w = np.polynomial.legendre.leggauss(8)
gl4_x, gl4_w = np.polynomial.legendre.leggauss(4)
for c_test in [128, 256, 512, 1024, 2048]:
    cp = c_test - 1.0
    a = cp / 12.0
    C0 = euc.Comb(c_test, f=1, eta0=0.25, N=0, etastar=0.25, d=d_star, xmax_sites=7.5)
    edges_lo = np.concatenate([np.linspace(max(0.0, XI - 0.12), C0.chi[0], 100), C0.chi[C0.chi < 1.2][1:]])
    edges_hi = C0.chi[(C0.chi >= 1.2) & (C0.chi < 2.8)]
    X_lo = np.concatenate([0.5 * (b_ - a_) * gl8_x + 0.5 * (a_ + b_) for a_, b_ in zip(edges_lo[:-1], edges_lo[1:])])
    W_lo = np.concatenate([0.5 * (b_ - a_) * gl8_w for a_, b_ in zip(edges_lo[:-1], edges_lo[1:])])
    X_hi = np.concatenate([0.5 * (b_ - a_) * gl4_x + 0.5 * (a_ + b_) for a_, b_ in zip(edges_hi[:-1], edges_hi[1:])])
    W_hi = np.concatenate([0.5 * (b_ - a_) * gl4_w for a_, b_ in zip(edges_hi[:-1], edges_hi[1:])])
    X = np.concatenate([X_lo, X_hi])
    W = np.concatenate([W_lo, W_hi])
    tf0 = np.tanh(0.5 * np.pi * (X - C0.chi_f)) * np.tanh(0.5 * np.pi * (X + C0.chi_f))
    base_h0 = C0.h0e_real(X) / tf0
    z = cp * 2.0 * np.pi / 3.0 * X
    Vs = lambda al: ive(0, z * np.sqrt(max(al, 0) / a)) * np.exp(z * (np.sqrt(max(al, 0) / a) - 1.0))
    base_wt = base_h0 * (Vs(a) - 2.0 * Vs(a - 1.0) + Vs(a - 2.0)) * (2.0 * cp / 3.0) * X * W
    msk15 = X <= 1.5

    def vac_d(d, msk=None):
        chif = euc.chi_of_count((2.0 / (3.0 * np.pi)) * abs(A1 - d) ** 1.5, cp)[0]
        tf = np.tanh(0.5 * np.pi * (X - chif)) * np.tanh(0.5 * np.pi * (X + chif))
        return float(np.sum(base_wt[msk] * tf[msk])) if msk is not None else float(np.sum(base_wt * tf))

    dv15 = brentq(lambda d: vac_d(d, msk15), -1.0, 0.35, xtol=1e-6)
    dv28 = brentq(vac_d, -1.0, 0.35, xtol=1e-6)
    print(
        f"  c={c_test:4d}: (d_vac - d_*)*(c')^(1/3) = {(dv15 - d_star)*cp**(1.0/3.0):+.5f} [xmax=1.5, pred {pred_shift_15:+.5f}], "
        f"{(dv28 - d_star)*cp**(1.0/3.0):+.5f} [xmax=2.8, pred {pred_shift_inf:+.5f}]"
    )
    assert abs((dv15 - d_star) * cp ** (1.0 / 3.0) - pred_shift_15) < 0.025
    assert abs((dv28 - d_star) * cp ** (1.0 / 3.0) - pred_shift_inf) < 0.025

print(f"\nALL CHECKS PASSED in {time.time() - t_start:.1f}s")
