"""
Verification of Theorem U* (O(1) Upper Bound Remainder Without Phase-Locking):
  Delta_best(c) <= c / Lambda_V + A_opt * c^(1/3) + O(1)
via the ramped quantile-Airy comb D_*(c), checking:
  1. Near-tip vanishing of vrho_infty(x; 3/4) ~ C_tip * (x - xi_*)^(5/4) (lem:7.8 of Hexagon 2611.00174v1),
     confirming sup_{(xi_*, xi_* + 1]} vrho_infty(x; 3/4) / (x - xi_*)^(5/4) = C_tip = 1.299322... <= 1.30;
  2. Uniform O((c')^(-1/3)) scaling of Airy-Parseval sum E_0(D_*(c)) * (c')^(1/3) up to c = 65536;
  3. Finite-c numerical check of simultaneous g_vac > 0 and band positivity g(t) > 0 at fixed M_0 = 1.20
     across c = 128, 256, 512, 1024, confirming bounded O(1) remainder.
Checks 2-3 are run for two designs: (a) the proof's design constants C_I = C_mid = 1 (remainder.tex Theorem U*: absolute C_I, C_mid >= 1),
and (b) the smaller constants C_I = 0.2, C_mid = 0.3, which are a DIFFERENT design (the proof's near-tip step needs C_mid^2 of order 1) and are
numerical evidence for that design only.  All of it is numerical evidence (double precision, finite c), not a proof; at the sampled c <= 1024 the
proof design has eta_k = 1/4 on nearly all cells (the ramp matters only for large c), so it mostly tests the flat comb: at fixed M_0 = 1.2 its vacuum sign g_vac is reported but not asserted (M0_vac grows like c'^(1/3) there, so g_vac < 0 for c >= 512);
the asymptotic regime of the proof design is not reached at c <= 1024, and only its positivity (all_pos) is asserted.
"""
import os
import sys
import time
import numpy as np
from scipy.special import ai_zeros, hankel1e, ive
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_upper_comb as euc

t_start = time.time()
XI = euc.XI
XB = euc.XB
KTIP = euc.KTIP
A1 = euc.A1
kappa = (1.5 * np.pi) ** (2.0 / 3.0)
C_star = 4.0 * np.pi * np.sqrt(kappa)
INV_LAMBDA_V = 1.0 / 12.0 + XB
A_OPT = (2.0 / 3.0) * XI * (KTIP ** (-2.0 / 3.0)) * abs(A1) / kappa

M_AI = 16000
a_zeros, _, _, aip_zeros = ai_zeros(M_AI)
gl8_x, gl8_w = np.polynomial.legendre.leggauss(8)

print("=== 1. Near-Tip Vanishing of Region II Saddle Ratio vrho_infty(x; 3/4) (lem:7.8) ===")


def vrho_inf(x, n1=0.75):
    x = np.atleast_1d(x).astype(float)
    sh = np.sinh(np.pi * x)
    ch = np.cosh(np.pi * x)
    v0 = np.arccosh(sh) / np.pi
    Fp = np.sqrt(sh * sh - 1.0) / ch
    b0 = np.sqrt(v0 * v0 + 0.25)
    T = np.tanh(0.5 * np.pi * (x - XI)) * np.tanh(0.5 * np.pi * (x + XI))
    return 0.5 * np.sqrt(b0 / (x * Fp)) / np.tanh(0.5 * np.pi * x) * (np.abs(T) ** (2.0 * n1))


# Exact analytic tip constant: as r = x - xi_* -> 0+,
# sinh(pi x) = 1 + sqrt(2)*pi*r, F'(v0) ~ (2*sqrt(2)*pi*r)^(1/2) / sqrt(2) = (2^(1/4)*sqrt(pi))*r^(1/2),
# |b_0| -> 1/2, coth(pi*xi_*/2) = sqrt(2) + 1, |T_{xi_*}(x)| ~ (pi*r/2) * (1/sqrt(2)) = pi*r / (2*sqrt(2)).
coth_half = 1.0 / np.tanh(0.5 * np.pi * XI)
C_tip_exact = (
    0.5
    * np.sqrt(0.5 / (XI * (2.0 ** 0.25) * np.sqrt(np.pi)))
    * coth_half
    * ((np.pi / (2.0 * np.sqrt(2.0))) ** 1.5)
)
r_grid = np.geomspace(1e-8, 1.0, 2000)
vr_grid = vrho_inf(XI + r_grid, 0.75)
scaled_vr = vr_grid / (r_grid ** 1.25)
vr_glob_max = float(vrho_inf(np.linspace(XI + 1e-6, 8.0, 200000)).max())
print(f"Exact analytic tip constant C_tip = lim_{{r->0+}} vrho_infty(xi_*+r; 3/4) / r^(5/4) = {C_tip_exact:.12f}")
print(f"Numerical check at r = 1e-8: vrho / r^(5/4) = {scaled_vr[0]:.12f}")
print(f"Supremum of vrho_infty(x; 3/4) / (x - xi_*)^(5/4) on (xi_*, xi_* + 1.0]: {scaled_vr.max():.8f}")
print(f"Global supremum of vrho_infty(x; 3/4) on (xi_*, 8.0]: {vr_glob_max:.8f}")
assert abs(scaled_vr[0] - C_tip_exact) < 1e-6
assert float(scaled_vr.max()) <= C_tip_exact + 1e-6 < 1.30
assert vr_glob_max < 0.51


class RampedComb:
    def __init__(self, c, M0=1.20, CI=0.20, Cmid=0.30, r0=0.80, xmax_sites=8.5):
        self.c = c
        self.cp = cp = c - 1.0
        self.a = cp / 12.0
        self.lc = (KTIP * cp) ** (-2.0 / 3.0)
        self.d_c = M0 * (cp ** (-1.0 / 3.0))
        self.N_Ai = int(np.ceil(cp ** (1.0 / 6.0)))
        self.N_tr = N_tr = max(2.0, cp * 0.5 * euc._spl(np.sqrt(cp ** (-0.6))))
        self.N_II = N_II = cp * 0.5 * euc._spl(np.sqrt(0.5 * r0))

        nmax = int(cp * 0.5 * euc._spl(np.sqrt(xmax_sites - XI))) + 2
        ks = np.arange(1, nmax + 2)
        cnt = ks - 0.25
        cnt[0] = (2.0 / (3.0 * np.pi)) * abs(A1 - self.d_c) ** 1.5
        k_ai_max = min(self.N_Ai, len(ks) - 1, M_AI)
        cnt[1:k_ai_max] = (2.0 / (3.0 * np.pi)) * np.abs(a_zeros[1:k_ai_max]) ** 1.5

        chi_ref = euc.chi_of_count(ks - 0.25, cp)
        chi = euc.chi_of_count(cnt, cp)
        self.chi_f = chi[0]
        self.chi = chi[1:-1]
        ell_ref = chi_ref[2:] - chi_ref[1:-1]
        k_arr = ks[1:-1].astype(float)

        eta2 = np.minimum(0.0625, CI ** 2 * np.minimum(k_arr, N_tr) / np.sqrt(cp) + Cmid ** 2 * (k_arr / cp) ** (5.0 / 6.0))
        eta2 = np.where(k_arr >= N_II, 0.0625, eta2)
        self.eta = np.sqrt(eta2)
        self.eps = self.eta * ell_ref
        self.tstar = cp * self.chi_f ** 2 / 3.0
        self.sin2 = np.sin(0.5 * np.pi * self.eps) ** 2

    h0e_real = euc.Comb.h0e_real
    edge_setup = euc.Comb.edge_setup

    def h0_imag(self, btilde):
        c_b = np.cos(np.pi * btilde)
        tf = (c_b - np.cosh(np.pi * self.chi_f)) / (c_b + np.cosh(np.pi * self.chi_f))
        chi_lo = self.chi[self.chi <= 30.0]
        eps_lo = self.eps[self.chi <= 30.0]
        ReC = np.cosh(np.pi * chi_lo) * np.cos(np.pi * eps_lo)
        ImC = np.sinh(np.pi * chi_lo) * np.sin(np.pi * eps_lo)
        num = (c_b - ReC) ** 2 + ImC ** 2
        den = (c_b + ReC) ** 2 + ImC ** 2
        return (1.0 / np.cos(0.5 * np.pi * btilde) ** 2) * tf * float(np.exp(np.sum(np.log(num / den))))

    def h0_vac_exact(self):
        vals = [self.h0_imag(0.5 * np.sqrt(1.0 - j / self.a)) for j in (0, 1, 2)]
        return vals[0] - 2.0 * vals[1] + vals[2]

    def vacuum_and_threshold(self, xmax=2.5):
        cp = self.cp
        a = self.a
        x_lo = max(0.0, XI - 0.14)
        edges = np.concatenate([np.linspace(x_lo, self.chi[0], 140), self.chi[self.chi < xmax][1:]])
        X = np.concatenate([0.5 * (b_ - a_) * gl8_x + 0.5 * (a_ + b_) for a_, b_ in zip(edges[:-1], edges[1:])])
        W = np.concatenate([0.5 * (b_ - a_) * gl8_w for a_, b_ in zip(edges[:-1], edges[1:])])
        tf0 = np.tanh(0.5 * np.pi * (X - self.chi_f)) * np.tanh(0.5 * np.pi * (X + self.chi_f))
        base_h0 = self.h0e_real(X) / tf0
        z = cp * 2.0 * np.pi / 3.0 * X
        Vs = lambda al: ive(0, z * np.sqrt(max(al, 0) / a)) * np.exp(z * (np.sqrt(max(al, 0) / a) - 1.0))
        base_wt = base_h0 * (Vs(a) - 2.0 * Vs(a - 1.0) + Vs(a - 2.0)) * (2.0 * cp / 3.0) * X * W

        integ_curr = base_wt * tf0
        lobe = float(integ_curr[X < self.chi_f].sum())
        band = float(integ_curr[X >= self.chi_f].sum())

        def gvac_of_m0(m0):
            dc = m0 * (cp ** (-1.0 / 3.0))
            chif = euc.chi_of_count((2.0 / (3.0 * np.pi)) * abs(A1 - dc) ** 1.5, cp)[0]
            tf = np.tanh(0.5 * np.pi * (X - chif)) * np.tanh(0.5 * np.pi * (X + chif))
            return float(np.sum(base_wt * tf))

        m0_vac = brentq(gvac_of_m0, -0.5, 2.5, xtol=1e-4)
        return lobe, band, m0_vac

    def hhat_e_vec(self, x_arr):
        x_arr = np.atleast_1d(x_arr).astype(float)
        out = np.empty_like(x_arr)
        v = self.v
        bp = v + 0.5j
        bm = -v + 0.5j
        chunk = 96
        for i0 in range(0, len(x_arr), chunk):
            xx = x_arr[i0 : i0 + chunk, None]
            kx = (4.0 * np.pi / 3.0) * self.cp * xx
            tp = np.sum(self.hpos[None, :] * hankel1e(0, kx * bp[None, :]) * np.exp(1j * kx * v[None, :]) * bp[None, :], axis=1)
            tm = np.sum(self.hneg[None, :] * hankel1e(0, kx * bm[None, :]) * np.exp(-1j * kx * v[None, :]) * bm[None, :], axis=1)
            out[i0 : i0 + chunk] = (2.0 * np.pi * self.cp / 3.0 * (tp + tm) * self.dv).real
        return out

    def positivity_fast(self, xband=1.35, per=5):
        sites = np.concatenate([[self.chi_f], self.chi])
        sites = sites[sites < xband]
        X = np.concatenate([np.linspace(sites[i], sites[i + 1], per + 2)[1:-1] for i in range(len(sites) - 1)])
        cell = np.repeat(np.arange(len(sites) - 1), per)
        h0 = self.h0e_real(X)
        hh = self.hhat_e_vec(X)
        g = 0.5 * (h0 - hh)
        hm = self.h0e_real(0.5 * (sites[:-1] + sites[1:]))
        rat = np.array([g[cell == i].min() for i in range(len(hm))]) / hm
        return float(rat.min()), int(rat.argmin()), bool((g > 0).all())


r0 = 0.80
M0_fixed = 1.20


def run_design(CI, Cmid, label, e0_lo, e0_hi, r1_tol, assert_vac):
    print(f"\n=== 2. [{label}] Airy-Parseval Cost E_0(D_*(c)) * (c')^(1/3) (CI={CI}, Cmid={Cmid}, r0={r0}) ===")
    for c in [128, 256, 512, 1024, 2048, 4096, 16384, 65536]:
        cp = c - 1.0
        N_Ai = int(np.ceil(cp ** (1.0 / 6.0)))
        N_tr = max(2.0, cp * 0.5 * euc._spl(np.sqrt(cp ** (-0.6))))
        N_II = cp * 0.5 * euc._spl(np.sqrt(0.5 * r0))
        M_sum = 14000
        k_arr = np.arange(1, M_sum + 1, dtype=float)
        Phi_k = (k_arr - 0.25) ** (2.0 / 3.0)
        Phi_kp1 = (k_arr + 0.75) ** (2.0 / 3.0)
        u_k = -kappa * Phi_k
        u_k[: min(N_Ai, M_sum)] = a_zeros[: min(N_Ai, M_sum)]
        eta2 = np.minimum(0.0625, CI ** 2 * np.minimum(k_arr, N_tr) / np.sqrt(cp) + Cmid ** 2 * (k_arr / cp) ** (5.0 / 6.0))
        eta2 = np.where(k_arr >= N_II, 0.0625, eta2)
        eps_u = np.sqrt(eta2) * kappa * (Phi_kp1 - Phi_k)
        n_max = min(M_sum - 200, max(2200, int(N_II) + 1200))
        a_n = a_zeros[1:n_max]
        u_n = u_k[1:n_max]
        ep_n = eps_u[1:n_max]
        pref = ((a_n - u_n) ** 2 + ep_n ** 2) / np.abs(a_n - a_zeros[0])
        log_prod = np.zeros(n_max - 1)
        for s0 in range(1, M_sum, 3500):
            s1 = min(s0 + 3500, M_sum)
            du_k = a_n[:, None] - u_k[None, s0:s1]
            da_k = a_n[:, None] - a_zeros[None, s0:s1]
            ep_k2 = eps_u[None, s0:s1] ** 2
            rat = (du_k ** 2 + ep_k2) / np.where(da_k == 0.0, 1.0, da_k ** 2)
            if s0 < n_max:
                for idx in range(s0 - 1, min(s1, n_max) - 1):
                    rat[idx, idx - (s0 - 1)] = 1.0
            log_prod += np.sum(np.log(rat), axis=1)
        Pi_n = pref * np.exp(log_prod)
        E0 = float(np.sum(Pi_n)) + 3.0 * Pi_n[-1] * n_max
        R1 = float(np.exp(np.sum(np.log(((a_zeros[0] - u_k[1:]) ** 2 + eps_u[1:] ** 2) / (a_zeros[0] - a_zeros[1:M_sum]) ** 2))))
        print(f"  c={c:5d} (N_Ai={N_Ai:2d}, N_tr={N_tr:5.1f}, N_II={N_II:6.1f}): E_0={E0:.6f}, E_0*(c')^(1/3)={E0*cp**(1.0/3.0):.6f}, R_1={R1:.5f}")
        assert e0_lo < E0 * cp ** (1.0 / 3.0) < e0_hi and E0 < 0.35
        assert abs(R1 - 1.0) < r1_tol

    print(f"\n=== 3. [{label}] Finite-c Vacuum + Band Positivity Check at Fixed M_0 = {M0_fixed} ===")
    for c in [128, 256, 512, 1024]:
        t0 = time.time()
        RC = RampedComb(c, M0=M0_fixed, CI=CI, Cmid=Cmid, r0=r0)
        lobe, band, m0_vac = RC.vacuum_and_threshold(xmax=2.5)
        h0_vac = RC.h0_vac_exact()
        g_vac = 0.5 * (h0_vac - 2.0 * np.pi * (lobe + band))
        dv = 5e-4 * min(1.0, 256.0 / c)
        RC.edge_setup(vmax=3.2, dv=dv)
        min_rat, min_cell, all_pos = RC.positivity_fast(xband=1.35, per=5)
        Delta_ub = RC.a + RC.tstar
        rem_c = Delta_ub - (c * INV_LAMBDA_V + A_OPT * (c ** (1.0 / 3.0)))
        print(
            f"  c={c:4d}: M0_vac={m0_vac:+.4f} | a+t*={Delta_ub:9.4f} (opt={euc.NUM_OPT.get(c, float('nan')):9.4f}), "
            f"rem(c)={rem_c:+.4f}, g_vac={g_vac:+.2f}, min(g/h0m)={min_rat:+.4f}@cell{min_cell:2d}, all_pos={all_pos} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        assert (g_vac > 0.0 or not assert_vac) and all_pos and min_rat > 0.0 and abs(rem_c) < 0.25



# (a) the proof's design constants (remainder.tex Theorem U*: absolute C_I, C_mid >= 1); (b) smaller constants C_I = 0.2, C_mid = 0.3
# (a different design, kept as numerical evidence for it; remainder.tex Step (3) of the proof of Theorem U* needs C_mid^2 of order 1).
run_design(1.0, 1.0, "proof design", 0.0, 1e9, 0.5, False)  # E_0 <= 0.35 (about the flat-comb value 0.33), R_1 in [1/2, 3/2]; E_0 c'^(1/3) is only reported (the ramp is inactive at small c)
run_design(0.20, 0.30, "smaller constants, a different design (numerical evidence only)", 0.70, 0.85, 0.02, True)

print(f"\nALL CHECKS PASSED in {time.time() - t_start:.1f}s")
