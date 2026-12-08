"""
Verification of:
  1. Theorem B-stab (PROVED): Sharp Quantitative Sign Uncertainty on G:
       lim_{delta -> 0+} delta^(-1) inf { int_R f / ||f||_1 : f in G\\{0}, f >= 0 on (-infty, a_1 + delta] }
         = 1 / (2 L_*) = 1.2180230048,   L_* = int_{a_1}^infty Ai(u)^2 / (u - a_1) du.
     Also verifies Clark-Airy inequality int_R f >= f(t) / K(t, t) (Theorem 1.1 of clark_airy.tex)
     and a K = 4 multi-node LP whose values are NUMERICAL EVIDENCE only: positivity is imposed on a finite grid (which lowers the
     minimum) on a finite basis (which raises it), so they are not rigorous bounds in either direction; they are checked to lie within 0.02 of 1 / (2 L_*)
     (they lie below it: 1.211, 1.207, 1.205).
  2. Theorem L* ingredients (PROVED GIVEN PAPER'S LEMMAS):
     - Complex holomorphic Langer coordinate u_tilde(b) on |b - xi_*| <= 0.12 eliminating the
       O((c')^(-2/3) |zeta|^(5/2)) drift in blowup_limit.tex Lemma T2 identically:
         -(4/3) Re(u_tilde(b)^(3/2)) == c' (U + Re L)(b)  to 1e-15 at complex b!
     - Half-disc unfolded damped arc average scaling as O(1 / (eps * A)).
  3. SVD-WLS Asymptotic Expansion Analysis of Table 2 of Hexagon 2611.00174v1 & Matched Asymptotics for B_0.
"""
import sys
import time
import numpy as np
from scipy.special import ai_zeros, airy, airye
from scipy.integrate import quad
from scipy.optimize import linprog



t_start = time.time()
XI = np.arcsinh(1.0) / np.pi  # xi_*
XB = XI ** 2 / 3.0  # xibar
KTIP = 4.0 * 2.0 ** 0.75 / (9.0 * np.sqrt(np.pi))  # k_tip
kappa = (1.5 * np.pi) ** (2.0 / 3.0)
K_POT = (8.0 / 9.0) * np.sqrt(2.0 * np.sqrt(2.0) * np.pi)  # = 2 * pi * KTIP
beta_bu = (0.75 * K_POT) ** (2.0 / 3.0)  # = kappa = (3*pi/2)^(2/3)
INV_LAMBDA_V = 1.0 / 12.0 + XB

a_zeros, _, _, aip_zeros = ai_zeros(4000)
A1 = a_zeros[0]
AP1_SQ = aip_zeros[0] ** 2
A_OPT = (2.0 / 3.0) * XI * (KTIP ** (-2.0 / 3.0)) * abs(A1) / kappa

print("=== 1. Theorem B-stab: Sharp Quantitative Sign Uncertainty on G ===")
L_near, _ = quad(lambda t: airy(A1 + t)[0] ** 2 / t, 0.0, 0.5, epsabs=1e-14, epsrel=1e-14)
L_far, _ = quad(lambda u: airy(u)[0] ** 2 / (u - A1), A1 + 0.5, 25.0, epsabs=1e-14, epsrel=1e-14)
L_star = L_near + L_far
slope_L1 = 1.0 / (2.0 * L_star)
slope_lobe = 1.0 / L_star
print(f"a_1                        = {A1:.15f}")
print(f"Ai'(a_1)^2 = K(a_1, a_1)   = {AP1_SQ:.15f}")
print(f"L_* = int_{{a_1}}^inf f_*_- = {L_star:.15f}   (||f_*||_1 = 2 L_* = {2*L_star:.15f})")
print(f"Sharp L^1 stability slope  = 1 / (2 L_*) = {slope_L1:.15f}")
print(f"Sharp lobe stability slope = 1 / L_*     = {slope_lobe:.15f}")
assert abs(slope_L1 - 1.2180230048) < 1e-8

# Check deformed extremal family f_delta(u) = -(Ai(u)/(u-a_1))^2 * (u - a_1 - delta)
for delta in [0.10, 0.05, 0.01, 0.002, 0.0004]:
    def f_del(u):
        du = u - A1
        if abs(du) < 1e-6:
            q = aip_zeros[0] * (1.0 + A1 * (du ** 2) / 6.0 + (du ** 3) / 12.0)
            return -(q ** 2) * (du - delta)
        return -(airy(u)[0] / du) ** 2 * (du - delta)

    m_minus, _ = quad(lambda u: -f_del(u), A1 + delta, 25.0, epsabs=1e-14, epsrel=1e-14)
    norm_L1 = delta + 2.0 * m_minus  # exact since int_R f_delta = delta and f_delta >= 0 on (-inf, a_1+delta]
    ratio_L1 = (delta / norm_L1) / delta
    # Also check Clark-Airy pointwise inequality int_R f_delta >= f_delta(t)/K(t,t) on [a_1, a_1+delta]
    t_grid = np.linspace(A1, A1 + delta, 9)
    ai_t, aip_t, _, _ = airy(t_grid)
    K_tt = aip_t ** 2 - t_grid * (ai_t ** 2)
    f_vals = np.array([f_del(t) for t in t_grid])
    max_clark_lb = float(np.max(f_vals / K_tt))
    print(
        f"  delta={delta:6.4f}: (int f / ||f||_1)/delta = {ratio_L1:.10f} (diff from 1/(2L_*): {ratio_L1 - slope_L1:+.3e}), "
        f"max_{{t in [a1,a1+d]}} f(t)/K(t,t) = {max_clark_lb:.8f} (<= delta={delta:.4f})"
    )
    assert ratio_L1 > slope_L1 and max_clark_lb <= delta + 1e-12
    if delta == 0.0004:
        assert abs(ratio_L1 - slope_L1) < 1e-4

# Multi-node LP (K = 4, as dual_spectrum.tex S6, down to delta = 0.005); numerical evidence only (grid positivity, finite basis).
K_lp = 4
ak = a_zeros[:K_lp]
u_lobe = np.linspace(0.0, 12.0, 600)  # shifted from a_1 + delta
for delta in [0.05, 0.02, 0.005]:
    u1 = A1 + delta
    # Basis: f_m(u) = Ai(u)^2 * (u1 - u) * ((u - A1)^m) / prod_{j=1}^K (u - a_j)^2, m = 0..2K-2
    deg = 2 * K_lp - 2
    # Exact integral J_m = sum_{n=1}^K (u1 - a_n) (a_n - A1)^m / prod_{j != n} (a_n - a_j)^2
    J_vec = np.zeros(deg + 1)
    for n in range(K_lp):
        prod_other = np.prod([(ak[n] - ak[j]) ** 2 for j in range(K_lp) if j != n])
        for m in range(deg + 1):
            J_vec[m] += (u1 - ak[n]) * ((ak[n] - A1) ** m) / prod_other
    # Lobe integral L_m = int_{u1}^inf -f_m(u) du (note on u > u1, u1 - u < 0 so M >= 0 => f <= 0)
    L_vec = np.zeros(deg + 1)
    for m in range(deg + 1):
        def integ_lobe(u):
            du1 = u - A1
            if abs(du1) < 1e-5:
                ai_o = aip_zeros[0] * (1.0 + A1 * du1 ** 2 / 6.0)
                den_rest = np.prod([(u - ak[j]) ** 2 for j in range(1, K_lp)])
                return (ai_o ** 2) * (u - u1) * (du1 ** m) / den_rest
            return (airy(u)[0] ** 2) * (u - u1) * (du1 ** m) / np.prod([(u - ak[j]) ** 2 for j in range(K_lp)])
        L_vec[m], _ = quad(integ_lobe, u1, 20.0, epsabs=1e-11, epsrel=1e-11)
    # Positivity grid for M(u) = sum c_m (u - A1)^m >= 0 on R
    u_pos = np.concatenate([np.linspace(-40.0, 12.0, 500), ak])
    V_pos = np.vstack([(u_pos - A1) ** m for m in range(deg + 1)]).T
    # Minimize J_vec . c subject to (J_vec + 2 L_vec) . c == 1 and -V_pos . c <= 0, plus leading coeff c_{deg} >= 0
    A_ub = np.vstack([-V_pos, -np.eye(1, deg + 1, deg)])
    b_ub = np.zeros(A_ub.shape[0])
    A_eq = (J_vec + 2.0 * L_vec)[None, :]
    b_eq = np.array([1.0])
    res = linprog(J_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(None, None), method="highs")
    print(f"  LP (K={K_lp}) at delta={delta:5.3f}: LP value of min(int f / ||f||_1)/delta = {res.fun / delta:.8f}  (grid LP, evidence only; exact limit 1/(2L_*) = {slope_L1:.8f})")
    assert res.status == 0 and abs(res.fun / delta - slope_L1) < 0.02

print("\n=== 2. Theorem L* ingredients: Holomorphic Langer Coordinate u_tilde(b) & Half-Disc Arc Scaling ===")
# Exact holomorphic potential Psi(b) - Psi(xi_*) on complex slit-free neighbourhood |b - xi_*| <= 0.12:
# Recall blowup_limit.tex Lemma T2: Psi'(b) = (4/3) arccos(sinh(pi b)) for b < xi_* extended holomorphically!
# Specifically, with u_sh(b) = sinh(pi b) - 1 = (b - xi_*) * g1(b - xi_*),
# arccos(1 + u_sh) = sqrt(-u_sh) * int_0^1 2 dt / sqrt(2 + u_sh * t^2) (principal sqrt, cut u_sh > 0 i.e. b real > xi_*).
s_q, w_q = np.polynomial.legendre.leggauss(64)
t01 = 0.5 * (s_q + 1.0)
wt01 = 0.5 * w_q


def u_tilde_complex(b, cp):
    """Holomorphic Langer coordinate u_tilde(b) on |b - xi_*| < 0.25."""
    z = b - XI  # complex displacement; slit is z real > 0, so xi_* - b = -z has principal sqrt off z > 0
    u_sh = np.sinh(np.pi * b) - 1.0
    # H_hol(z) := (4 / (3*pi)) * sqrt(u_sh / z) * int_0^1 2 dt / sqrt(2 + u_sh * t^2), holomorphic with H_hol(0) = 3*KTIP
    def H_hol(zz):
        ush = np.sinh(np.pi * (XI + zz)) - 1.0
        ratio = np.sqrt(2.0) * np.pi if abs(zz) < 1e-8 else ush / zz
        integ = np.sum(2.0 * wt01 / np.sqrt(2.0 + ush * (t01 ** 2)))
        return (4.0 / (3.0 * np.pi)) * np.sqrt(ratio) * integ

    # J_hol(z) = int_0^1 2 s^2 H_hol(z s^2) ds, holomorphic with J_hol(0) = 2 * KTIP
    J_val = sum(2.0 * (s ** 2) * H_hol(z * (s ** 2)) * w for s, w in zip(t01, wt01))
    # Psi(b) - Psi(xi_*) = -pi * (-z)^(3/2) * J_hol(z) = -K_POT * (-z)^(3/2) * (J_hol(z) / (2*KTIP))
    A_hol = J_val / (2.0 * KTIP)
    return beta_bu * (cp ** (2.0 / 3.0)) * (-z) * (A_hol ** (2.0 / 3.0))


def exact_c_U_plus_ReL(b, cp):
    """Direct contour integration of Psi'(w) = (4/3) arccos(sinh(pi w)) from xi_* to b via s = t^2."""
    z = b - XI
    vals = []
    for t in t01:
        s = t * t
        w = XI + s * z
        sh = np.sinh(np.pi * w)
        ac = np.arccos(sh + 0j)
        vals.append((4.0 / 3.0) * ac * z * (2.0 * t))
    Psi_diff = np.sum(np.array(vals) * wt01)
    return cp * Psi_diff.real


cp_test = 1000.0
test_bs = [XI + 0.08 * np.exp(1j * th) for th in [0.2, 0.7, 1.5, 2.4, 3.0, -0.9, -2.1]]
max_pot_err = 0.0
max_lin_err = 0.0
for b_pt in test_bs:
    ut = u_tilde_complex(b_pt, cp_test)
    lhs_ut = -(4.0 / 3.0) * ((ut ** 1.5).real)
    rhs_pot = exact_c_U_plus_ReL(b_pt, cp_test)
    u_lin = beta_bu * (cp_test ** (2.0 / 3.0)) * (XI - b_pt)
    lhs_lin = -(4.0 / 3.0) * ((u_lin ** 1.5).real)
    max_pot_err = max(max_pot_err, abs(lhs_ut - rhs_pot))
    max_lin_err = max(max_lin_err, abs(lhs_lin - rhs_pot))
print(f"At |b - xi_*| = 0.08, c' = 1000 (|u| ~ 12.6):")
print(f"  Linear window coordinate |-(4/3)Re(u_lin^1.5) - c'(U+Re L)| max drift : {max_lin_err:.4e}")
print(f"  Holomorphic Langer coord |-(4/3)Re(u_tilde^1.5) - c'(U+Re L)| max err : {max_pot_err:.4e} (ZERO drift!)")
assert max_lin_err > 0.1 and max_pot_err < 1e-12

# Check exact O(1 / (eps * A)) scaling of the good-radii-averaged half-disc Poisson kernel sup_t (1/M) sum_j K_{a_j, eps}(t):
th_s, w_th = np.polynomial.legendre.leggauss(96)
th_grid = 0.5 * np.pi * (th_s + 1.0)  # (0, pi)
w_th_grid = 0.5 * np.pi * w_th
for A_val, eps_val in [(12.0, 0.20), (24.0, 0.20), (24.0, 0.10), (48.0, 0.10)]:
    M_rad = max(4, int(A_val ** 2 / 16.0))
    r_j = np.arange(M_rad, 2 * M_rad, dtype=float) + 0.5
    a_j = np.sqrt(r_j)  # M_rad radii in [A/4, A/sqrt(8)]
    t_samples = np.concatenate([np.linspace(0.0, 0.9 * A_val, 40), np.sqrt(r_j[:8] - eps_val)])
    z_mat = a_j[:, None] * np.exp(1j * th_grid[None, :])  # (M_rad, 96)
    w_raw = np.sqrt(z_mat ** 2 - eps_val)
    w_mat = np.where(w_raw.imag < 0.0, -w_raw, w_raw)  # root in upper half-plane H
    y_mat = w_mat.imag
    damp_mat = np.exp(-2.0 * eps_val * a_j[:, None] * np.sin(th_grid[None, :])) * a_j[:, None]
    # Evaluate K_{a_j, eps}(t) averaged over j for each t in t_samples
    sup_K = 0.0
    for t_pt in t_samples:
        P_mat = y_mat / (np.pi * np.abs(w_mat - t_pt) ** 2)
        K_avg_t = float(np.mean(np.sum(P_mat * damp_mat * w_th_grid[None, :], axis=1)))
        sup_K = max(sup_K, K_avg_t)
    print(f"  Good-radii avg kernel sup_t <K_{{a_j,eps}}(t)> (A={A_val:4.1f}, eps={eps_val:4.2f}): sup = {sup_K:.5f},  (eps*A)*sup = {eps_val*A_val*sup_K:.4f}")
    assert 1.0 < eps_val * A_val * sup_K < 2.5

print("\n=== 3. SVD-WLS Asymptotic Expansion Analysis of Table 2 (Hexagon 2611.00174v1) ===")
TAB2 = [
    (24, 3.440977, 4.3e-5),
    (48, 6.244701, 2.6e-5),
    (64, 8.086588, 2.5e-8),
    (96, 11.736817, 6.5e-5),
    (100, 12.190911, 7.7e-5),
    (128, 15.359989, 4.0e-8),
    (192, 22.560582, 2.3e-4),
    (256, 29.724792, 1.4e-5),
    (288, 33.297942, 4.3e-4),
    (300, 34.636636, 4.6e-4),
    (384, 43.992503, 1.9e-5),
    (400, 45.772111, 5.2e-4),
    (500, 56.880799, 1.4e-3),
    (512, 58.212412, 4.0e-5),
    (600, 67.970939, 1.1e-3),
    (700, 79.047416, 2.0e-3),
    (768, 86.573118, 1.2e-3),
    (1000, 112.220831, 3.0e-3),
    (1024, 114.871949, 2.8e-3),
    (1200, 134.304424, 2.5e-3),
    (1400, 156.370479, 5.2e-3),
    (1536, 171.367432, 4.5e-3),
    (1800, 200.464339, 8.0e-3),
    (2048, 227.783400, 1.0e-2),
]


def svd_wls(X, y, s):
    s_eff = np.hypot(s, 3.0e-7)  # 6-decimal-place rounding floor of Table 2
    Xw = X / s_eff[:, None]
    yw = y / s_eff
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    beta = Vt.T @ ((U.T @ yw) / S)
    cov = (Vt.T / (S ** 2)) @ Vt
    chi2 = float(np.sum((yw - Xw @ beta) ** 2))
    dof = max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2 / dof))
    return beta, se, chi2, dof


for c_min in [48, 64, 96, 128]:
    sub = [(c, D, s) for (c, D, s) in TAB2 if c >= c_min]
    cp = np.array([x[0] - 1.0 for x in sub])
    y = np.array([x[1] for x in sub]) - cp * INV_LAMBDA_V - A_OPT * (cp ** (1.0 / 3.0))
    s = np.array([x[2] for x in sub])
    for m in [3, 4]:
        X = np.vstack([cp ** (-j / 3.0) for j in range(m)]).T
        beta, se, chi2, dof = svd_wls(X, y, s)
        B0 = beta[0] - INV_LAMBDA_V
        print(
            f"  c>={c_min:3d} (n={len(sub):2d}), m={m}: c0={beta[0]:+.5f}+-{se[0]:.5f} (B0={B0:+.5f}+-{se[0]:.5f}), "
            f"c1={beta[1]:+.4f}+-{se[1]:.4f}, c2={beta[2]:+.4f}, chi2/dof={chi2:.2f}/{dof}"
        )
        assert -0.19 < B0 < -0.17

sub = [(c, D, s) for (c, D, s) in TAB2 if c >= 64]
cp = np.array([x[0] - 1.0 for x in sub])
y = np.array([x[1] for x in sub]) - cp * INV_LAMBDA_V - A_OPT * (cp ** (1.0 / 3.0))
s = np.array([x[2] for x in sub])
for label, col in [("c_{1/6}*(c')^(1/6)", cp ** (1.0 / 6.0)), ("c_log*log(c')", np.log(cp))]:
    X = np.vstack([col, np.ones_like(cp), cp ** (-1.0 / 3.0), cp ** (-2.0 / 3.0)]).T
    beta, se, chi2, dof = svd_wls(X, y, s)
    print(f"  Competing fit [{label:18s}]: coeff = {beta[0]:+.6f} +- {se[0]:.6f}, B0 = {beta[1]-INV_LAMBDA_V:+.5f}, chi2/dof = {chi2:.2f}/{dof}")
    assert abs(beta[0]) <= 1.5 * se[0]

print(f"\nALL CHECKS PASSED in {time.time() - t_start:.1f}s")
