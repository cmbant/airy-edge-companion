#!/usr/bin/env python3
"""Exact symbolic and numerical consistency checks for the all-level two-sided
O(1) theorem (Lemma L.1a and Theorem L.2 in
u1c_o1_lower.tex, Proposition TE.0' in
two_edge_bootstrap.tex, and Theorem O.9' in
u1c_o1_upper.tex).

Classes:
- Part A [exact symbolic]: Wronskian W[N,M] = D/pi, zero-point identity
  N'(t) = s D(t), D(t)/N'(t)^2 = (K(t,t) + s^2(PQ'-QP'))^{-1}, and the
  universal degree-exponent identity m_0 - 2*kappa_N = 3/2.
- Part B [numerical evidence / consistency]: explicit Hermite-Biehler pairs at
  m_0 = 1, 2, 3 (Regime III), 4 (R_4), and 5 checking D(t_n) > 0, t_{m_0} <= a_1,
  int H_neg = I_N, int G_N = 0 via multi-X tail extrapolation in
  (1, X^{-1/2}, X^{-3/2}, X^{-5/2}) with fitted X^{-1/2} coefficient beta_inf/pi
  and |extrapolated integral| <= 1e-6, dense-grid supremum M_G on |u - t_j| <= 1,
  upper-seed positivity on the band and at all prescribed nodes, and an
  algebraic consistency check of the lower-bound theta-shift margin.
- Part C [negative regression]: non-Hermite-Biehler pair (root in C_+) fails
  PQ' - QP' >= 0 and produces a non-real zero of N.
"""
import sys
import numpy as np
import sympy as sp
import mpmath as mp
from scipy import integrate, special

ok = True


def check(name, cond, info=""):
    global ok
    cond = bool(cond)
    ok &= cond
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""), flush=True)


# ------------------------------------------------------------------ Part A
print("== Part A: Exact symbolic identities (SymPy)")
u, s = sp.symbols("u s", real=True)
P = sp.Function("P")(u)
Q = sp.Function("Q")(u)
Ai = sp.Function("Ai")(u)
Bi = sp.Function("Bi")(u)
Aip = sp.Function("Aip")(u)
Bip = sp.Function("Bip")(u)

N_expr = P * Ai + Q * Aip
M_expr = P * Bi + Q * Bip
Np_expr = (sp.diff(P, u) + u * Q) * Ai + (P + sp.diff(Q, u)) * Aip
Mp_expr = (sp.diff(P, u) + u * Q) * Bi + (P + sp.diff(Q, u)) * Bip
D_expr = P * (P + sp.diff(Q, u)) - Q * (sp.diff(P, u) + u * Q)

W_NM = sp.expand(N_expr * Mp_expr - Np_expr * M_expr)
W_AiBi = Ai * Bip - Aip * Bi
check("A1: W[N,M] = D * W[Ai,Bi]", sp.simplify(W_NM - D_expr * W_AiBi) == 0)

Np_at_zero = sp.simplify(Np_expr.subs({Ai: -s * Q, Aip: s * P}))
check("A2: N'(t) = s * D(t) at N(t)=0", sp.simplify(Np_at_zero - s * D_expr) == 0)

K_at_zero = (s * P) ** 2 - u * (-s * Q) ** 2
D_decomp = K_at_zero + s**2 * (P * sp.diff(Q, u) - Q * sp.diff(P, u))
check("A3: s^2 D(t) = K(t,t) + s^2(P Q' - Q P')", sp.simplify(s**2 * D_expr - D_decomp) == 0)

p_sym, q_sym = sp.symbols("p q", integer=True, nonnegative=True)
check("A4a: m_0 - 2*kappa_N = 3/2 (p > q)", sp.simplify((2 * p_sym + 1) - 2 * (p_sym - sp.Rational(1, 4)) - sp.Rational(3, 2)) == 0)
check("A4b: m_0 - 2*kappa_N = 3/2 (p <= q)", sp.simplify((2 * q_sym + 2) - 2 * (q_sym + sp.Rational(1, 4)) - sp.Rational(3, 2)) == 0)


# ------------------------------------------------------------------ Part B
print("\n== Part B: Explicit Hermite-Biehler instances (m_0 = 1, 2, 3, 4, 5)")
mp.mp.dps = 25

a1 = mp.airyaizero(1)
a1p = mp.airyaizero(1, derivative=1)
beta1 = (mp.pi**2 * mp.sqrt(3)) ** (mp.mpf(2) / 3)


def eval_poly(coeffs, z):
    val = mp.mpf(0) if not isinstance(z, mp.mpc) else mp.mpc(0)
    for c in reversed(coeffs):
        val = val * z + c
    return val


def eval_poly_f(coeffs_f, x):
    val = 0.0
    for c in reversed(coeffs_f):
        val = val * x + c
    return val


def diff_poly(coeffs):
    return [k * coeffs[k] for k in range(1, len(coeffs))] if len(coeffs) > 1 else [mp.mpf(0)]


def hb_from_roots(c0, roots):
    """Build (P, Q) with Q + i P = c0 * prod(u - w_j), roots w_j in C_-."""
    poly = [mp.mpc(c0)]
    for w in roots:
        nxt = [mp.mpc(0)] * (len(poly) + 1)
        for j, a in enumerate(poly):
            nxt[j] -= a * w
            nxt[j + 1] += a
        poly = nxt
    Q_c = [mp.re(a) for a in poly]
    P_c = [mp.im(a) for a in poly]
    while len(P_c) > 1 and abs(P_c[-1]) < mp.mpf("1e-22"):
        P_c.pop()
    while len(Q_c) > 1 and abs(Q_c[-1]) < mp.mpf("1e-22"):
        Q_c.pop()
    return P_c, Q_c


def deg_poly(coeffs):
    if len(coeffs) == 1 and abs(coeffs[0]) < mp.mpf("1e-22"):
        return -10**6
    return len(coeffs) - 1


def find_top_zeros(N_fn, Np_fn, count, u_hi=10.0, u_lo=-35.0, step=0.05):
    zeros = []
    x = mp.mpf(u_hi)
    f_prev = N_fn(x)
    while x > u_lo and len(zeros) < count:
        x_next = x - step
        f_next = N_fn(x_next)
        if f_prev == 0:
            zeros.append(x)
        elif f_prev * f_next < 0:
            lo, hi = x_next, x
            for _ in range(90):
                mid = (lo + hi) / 2
                fm = N_fn(mid)
                if fm * N_fn(lo) <= 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < mp.mpf("1e-22"):
                    break
            r = (lo + hi) / 2
            for _ in range(5):
                r = r - N_fn(r) / Np_fn(r)
            zeros.append(r)
        x, f_prev = x_next, f_next
    return zeros


def f1_fn(x):
    if abs(x - a1) < mp.mpf("1e-10"):
        return mp.airyai(a1, 1) ** 2 * (x - a1)
    return mp.airyai(x) ** 2 / (x - a1)


def g1_fn(x):
    if abs(x - a1) < mp.mpf("1e-10"):
        return mp.airyai(a1, 1) ** 2
    return mp.airyai(x) ** 2 / (x - a1) ** 2


def g1p_fn(x):
    if abs(x - a1p) < mp.mpf("1e-10"):
        return (a1p * mp.airyai(a1p)) ** 2
    return mp.airyai(x, 1) ** 2 / (x - a1p) ** 2


def quad_oscillatory_float(func, a_lo, b_hi, step=2.0):
    """Accurate double-precision cumulative integration on [a_lo, b_hi] by subintervals."""
    pts = np.arange(a_lo, b_hi, step)
    if len(pts) == 0 or pts[-1] < b_hi:
        pts = np.append(pts, b_hi)
    total = 0.0
    for i in range(len(pts) - 1):
        val, _ = integrate.quad(func, float(pts[i]), float(pts[i + 1]), epsabs=1e-13, epsrel=1e-13, limit=200)
        total += val
    return total


cases = [
    ("m0=1 (Airy)", mp.mpc(0, 1), []),
    ("m0=2 (Clark alpha=pi/3)", mp.mpc(-mp.sin(mp.pi / 3), mp.cos(mp.pi / 3)), []),
    ("m0=3 (Regime III, deg B=1)", mp.mpc(0, 1), [mp.mpc(1, -1)]),
    ("m0=4 (R_4, deg B=1 free phase)", mp.mpc(1, 1), [mp.mpc(0.5, -1.5)]),
    ("m0=5 (deg B=2, fixed phase)", mp.mpc(0, 1), [mp.mpc(1, -1), mp.mpc(-1, -2)]),
]

# Phase-locked X_k where cos((4/3) X_k^{3/2}) = 0 and sin((4/3) X_k^{3/2}) = +1
# (even n), so the leading O(X^{-2}) oscillatory tail vanishes identically and
# the next O(X^{-5/2}) cross-term oscillation is absorbed into the X^{-5/2} basis.
X_PHASE_LOCKED = [float((0.75 * np.pi * (n + 0.5)) ** (2.0 / 3.0)) for n in (2000, 3200, 5000, 8000, 12800)]

for label, c0, roots in cases:
    P_c, Q_c = hb_from_roots(c0, roots)
    Pp_c, Qp_c = diff_poly(P_c), diff_poly(Q_c)
    P_f, Q_f = [float(v) for v in P_c], [float(v) for v in Q_c]
    p_deg, q_deg = deg_poly(P_c), deg_poly(Q_c)
    m0 = max(2 * p_deg + 1, 2 * q_deg + 2)
    beta_GN = P_c[-1] ** 2 if p_deg > q_deg else Q_c[-1] ** 2

    def N_fn(x, P_c=P_c, Q_c=Q_c):
        return eval_poly(P_c, x) * mp.airyai(x) + eval_poly(Q_c, x) * mp.airyai(x, 1)

    def Np_fn(x, P_c=P_c, Q_c=Q_c, Pp_c=Pp_c, Qp_c=Qp_c):
        return (eval_poly(Pp_c, x) + x * eval_poly(Q_c, x)) * mp.airyai(x) + (
            eval_poly(P_c, x) + eval_poly(Qp_c, x)
        ) * mp.airyai(x, 1)

    def D_fn(x, P_c=P_c, Q_c=Q_c, Pp_c=Pp_c, Qp_c=Qp_c):
        Pv, Qv = eval_poly(P_c, x), eval_poly(Q_c, x)
        Ppv, Qpv = eval_poly(Pp_c, x), eval_poly(Qp_c, x)
        return Pv * (Pv + Qpv) - Qv * (Ppv + x * Qv)

    zs = find_top_zeros(N_fn, Np_fn, m0 + 2)
    check(f"{label}: found {m0+2} top zeros", len(zs) == m0 + 2, f"t_m0={mp.nstr(zs[m0-1], 6)}")
    t_top = zs[:m0]
    t_top_f = [float(t) for t in t_top]
    tm0 = t_top[-1]
    check(f"{label}: t_{{m_0}} <= a_1", tm0 <= a1 + mp.mpf("1e-20"), f"t_m0={mp.nstr(tm0, 7)}, a1={mp.nstr(a1, 7)}")
    check(f"{label}: D(t_n) > 0 for all top zeros", all(D_fn(t) > 0 for t in zs))

    def G_N(x, N_fn=N_fn, t_top=t_top):
        for tj in t_top:
            if abs(x - tj) < mp.mpf("1e-10"):
                return mp.mpf(0)
        prod = mp.mpf(1)
        for tj in t_top:
            prod *= tj - x
        return N_fn(x) ** 2 / prod

    def G_N_prime(x, N_fn=N_fn, Np_fn=Np_fn, t_top=t_top):
        for k, tk in enumerate(t_top):
            if abs(x - tk) < mp.mpf("1e-8"):
                prod = mp.mpf(1)
                for i, ti in enumerate(t_top):
                    if i != k:
                        prod *= ti - tk
                return -Np_fn(tk) ** 2 / prod
        prod = mp.mpf(1)
        log_d = mp.mpf(0)
        for tj in t_top:
            prod *= tj - x
            log_d += 1 / (tj - x)
        Nv, Npv = N_fn(x), Np_fn(x)
        return (2 * Nv * Npv + Nv * Nv * log_d) / prod

    def G_N_float(x, P_f=P_f, Q_f=Q_f, t_top_f=t_top_f):
        for tj in t_top_f:
            if abs(x - tj) < 1e-9:
                return 0.0
        ai, aip, _, _ = special.airy(x)
        Nv = eval_poly_f(P_f, x) * ai + eval_poly_f(Q_f, x) * aip
        prod = 1.0
        for tj in t_top_f:
            prod *= tj - x
        return (Nv * Nv) / prod

    def H_neg_float(x, P_f=P_f, Q_f=Q_f, t_top_f=t_top_f):
        tm = t_top_f[-1]
        if abs(x - tm) < 1e-8:
            return float(H_neg_mp(mp.mpf(x)))
        return G_N_float(x) / (tm - x)

    def H_neg_mp(x, N_fn=N_fn, Np_fn=Np_fn, t_top=t_top):
        tm = t_top[-1]
        if abs(x - tm) < mp.mpf("1e-10"):
            prod = mp.mpf(1)
            for tj in t_top[:-1]:
                prod *= tj - tm
            return Np_fn(tm) ** 2 / prod
        for tj in t_top[:-1]:
            if abs(x - tj) < mp.mpf("1e-10"):
                return mp.mpf(0)
        prod = (tm - x) ** 2
        for tj in t_top[:-1]:
            prod *= tj - x
        return N_fn(x) ** 2 / prod

    # 1. Exact Blaschke quadrature check for int H_neg = I_N (with multi-X tail extrapolation)
    prod_gaps = mp.mpf(1)
    for tj in t_top[:-1]:
        prod_gaps *= tj - tm0
    I_N_exact = D_fn(tm0) / prod_gaps
    # Cumulative integrals of G_N and H_neg on [-X_k, 15]
    X_sorted = X_PHASE_LOCKED
    base_G = quad_oscillatory_float(G_N_float, -X_sorted[0], 15.0, step=1.5)
    base_H = quad_oscillatory_float(H_neg_float, -X_sorted[0], 15.0, step=1.5)
    vals_G = [base_G]
    vals_H = [base_H]
    for idx in range(len(X_sorted) - 1):
        vals_G.append(vals_G[-1] + quad_oscillatory_float(G_N_float, -X_sorted[idx + 1], -X_sorted[idx], step=2.0))
        vals_H.append(vals_H[-1] + quad_oscillatory_float(H_neg_float, -X_sorted[idx + 1], -X_sorted[idx], step=2.0))

    # Fit I_G(X) = c0 - c1 * X^{-1/2} - c2 * X^{-3/2} - c3 * X^{-5/2}
    A_mat = np.array([[1.0, -(X ** -0.5), -(X ** -1.5), -(X ** -2.5)] for X in X_sorted])
    coeffs_G, _, _, _ = np.linalg.lstsq(A_mat, np.array(vals_G), rcond=None)
    c0_G, c1_G = float(coeffs_G[0]), float(coeffs_G[1])
    target_tail_coeff = float(beta_GN / mp.pi)
    rel_tail_err = abs(c1_G - target_tail_coeff) / target_tail_coeff
    check(f"{label}: int G_N = 0 (tail-extrapolated <= 1e-6)",
          abs(c0_G) <= 1e-6 and rel_tail_err < 1e-4,
          f"c0={c0_G:.2e}, c1={c1_G:.7f}, beta_inf/pi={target_tail_coeff:.7f}, rel_c1={rel_tail_err:.2e}")

    # Fit I_H(X) = h0 - h1 * X^{-3/2} - h2 * X^{-5/2} - h3 * X^{-7/2}
    A_H = np.array([[1.0, -(X ** -1.5), -(X ** -2.5), -(X ** -3.5)] for X in X_sorted])
    coeffs_H, _, _, _ = np.linalg.lstsq(A_H, np.array(vals_H), rcond=None)
    h0_H = float(coeffs_H[0])
    rel_err_H = abs(h0_H - float(I_N_exact)) / float(I_N_exact)
    check(f"{label}: int H_neg = I_N (Blaschke quadrature, extrapolated)",
          rel_err_H < 1e-6,
          f"exact={float(I_N_exact):.8f}, extrap={h0_H:.8f}, rel={rel_err_H:.2e}")

    # 2. Exact G_N'(t_j) and dense-grid supremum M_G = max_{j<m_0} sup_{|u-t_j|<=1} |G_N'(u)|
    G_derivs = [G_N_prime(tj) for tj in t_top]
    check(f"{label}: G_N'(t_{{m_0}}) < 0", G_derivs[-1] < 0)

    # Dense-grid supremum on [t_j - 1, t_j + 1] (201 points per interval)
    def sup_abs_GN_prime(centers):
        best = mp.mpf(0)
        for tc in centers:
            for k_pt in range(-100, 101):
                u_pt = tc + mp.mpf(k_pt) / 100
                val = abs(G_N_prime(u_pt))
                if val > best:
                    best = val
        return best

    if m0 == 1:
        c_b = mp.mpf(1)
        s_fl = mp.mpf(1)
        M_G = sup_abs_GN_prime([t_top[0]])
    else:
        c_b = mp.mpf("0.5") * min(
            [mp.mpf(1)] + [(g1_fn(tj) + g1p_fn(tj)) / (1 + abs(f1_fn(tj))) for tj in t_top[:-1]]
        )
        S_vals = [g1_fn(tj) + g1p_fn(tj) - c_b * f1_fn(tj) for tj in t_top[:-1]]
        s_fl = min(S_vals)
        check(f"{label}: S_fl(t_j) > 0 for all j < m_0", s_fl > 0, f"s_fl={mp.nstr(s_fl, 5)}")
        M_G = sup_abs_GN_prime(t_top[:-1])

    gamma2 = 4 * M_G * beta1 / s_fl
    gamma1 = 2 * gamma2 * (1 + abs(a1p)) / I_N_exact
    delta = min(mp.mpf("1e-3"), mp.mpf("0.1") / max(gamma1, gamma2, mp.mpf(1)))
    u0 = tm0 - 2 * gamma1 * delta

    def F_seed(x, G_N=G_N, H_neg_mp=H_neg_mp, gamma1=gamma1, gamma2=gamma2, delta=delta, c_b=c_b):
        return G_N(x) - gamma1 * delta * H_neg_mp(x) + gamma2 * delta * (g1_fn(x) + g1p_fn(x) - c_b * f1_fn(x))

    band_pts = [u0, u0 - mp.mpf("0.5"), zs[m0], zs[m0 + 1], mp.mpf(-25), mp.mpf(-50)]
    check(f"{label}: F^(m0) > 0 on sample band points <= u_0", all(F_seed(x) > 0 for x in band_pts),
          f"M_G={mp.nstr(M_G, 5)}")
    if m0 >= 2:
        node_ok = True
        for tj in t_top[:-1]:
            for sh in (-mp.mpf("0.5"), mp.mpf(0), mp.mpf("0.5")):
                if F_seed(tj + sh * beta1 * delta) <= 0:
                    node_ok = False
        check(f"{label}: F^(m0) > 0 across O(delta)-window at every prescribed t_j", node_ok)

    # 3. Algebraic consistency check of the lower-bound theta-shift margin
    w_stars = [Np_fn(tj) ** 2 / D_fn(tj) for tj in t_top]
    kappa_star = abs(G_derivs[-1]) / 4
    C1 = 1 + sup_abs_GN_prime(t_top)
    W_top = sum(2 / w for w in w_stars[:-1]) if m0 >= 2 else mp.mpf(0)
    theta = min(mp.mpf("0.5"), (kappa_star / (4 * w_stars[-1])) / (2 * C1 * W_top + 1))
    net_coeff = (kappa_star / (2 * w_stars[-1])) - 2 * C1 * W_top * theta
    check(f"{label}: [algebraic consistency check] theta-shift net coeff >= kappa_*/(4 w_{{m0}}^*)",
          net_coeff >= kappa_star / (4 * w_stars[-1]) - mp.mpf("1e-22"),
          f"theta={mp.nstr(theta, 4)}, net={mp.nstr(net_coeff, 4)}")


# ------------------------------------------------------------------ Part C
print("\n== Part C: Negative regression (non-Hermite-Biehler pair)")
P_bad = [mp.mpf(1), mp.mpf("0.3")]
Q_bad = [mp.mpf(-2), mp.mpf(0), mp.mpf(1)]
Pp_bad, Qp_bad = diff_poly(P_bad), diff_poly(Q_bad)
pq_bad = eval_poly(P_bad, mp.mpf(-5)) * eval_poly(Qp_bad, mp.mpf(-5)) - eval_poly(Q_bad, mp.mpf(-5)) * eval_poly(Pp_bad, mp.mpf(-5))
check("C1 [NEGATIVE REGRESSION]: non-HB pair violates P Q' - Q P' >= 0", pq_bad < 0, f"PQ'-QP'(-5)={mp.nstr(pq_bad, 4)}")

def N_bad(z):
    return (1 + mp.mpf("0.3") * z) * mp.airyai(z) + (z * z - 2) * mp.airyai(z, 1)

z_root = mp.findroot(N_bad, mp.mpc(-1.3, 0.4))
check("C2 [NEGATIVE REGRESSION]: non-HB N has non-real zero",
      abs(mp.im(z_root)) > mp.mpf("0.1") and abs(N_bad(z_root)) < mp.mpf("1e-18"),
      f"z={mp.nstr(z_root, 7)}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED", flush=True)
sys.exit(0 if ok else 1)
