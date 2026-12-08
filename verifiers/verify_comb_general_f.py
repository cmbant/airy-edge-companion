#!/usr/bin/env python3
"""Numerical sanity checks for generalized comb estimates K0-K8 (general f >= 1,
general eta_0 in (0, 1/4], lobe bound K6(b), j=1 overshoot K5, K1(d) on Re(zeta)>=0,
and Theorem T2 / Proposition 1.3 ingredients).

Numerical evidence only: the lemmas are proved analytically (and K8's finite rational
inequalities are checked in exact rational arithmetic by certify_vrho_055.py).
"""
import numpy as np
import mpmath as mp
from scipy.integrate import quad, cumulative_trapezoid
from scipy.interpolate import interp1d

pi = np.pi
XS = np.arcsinh(1) / pi
KT = 4 * 2 ** 0.75 / (9 * np.sqrt(pi))
C1 = 3 * pi / (20 * np.sqrt(2))
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def rho(y):
    y = np.asarray(y, float)
    return np.where(y > XS, 4 / (3 * pi) * np.arccosh(np.maximum(np.sinh(pi * y), 1.0)), 0.0)


# Precompute N(y) and its inverse
rg = np.concatenate([[0], np.geomspace(1e-12, 12, 400000)])
yg = XS + rg
Ng = 0.5 * cumulative_trapezoid(rho(yg), yg, initial=0)
invN = interp1d(Ng, yg, kind="cubic")

# ---------------- K0(c): sharp lower bound r_a >= lam * Phi_a * (1 - (2*C1/3)*lam*Phi_a) ----------------
ok_k0 = True
for cp in (100.0, 500.0, 2000.0):
    lam = (KT * cp) ** (-2 / 3)
    for a in np.geomspace(0.3, cp * 0.5, 500):
        Phi_a = (a - 0.25) ** (2 / 3)
        ra = float(invN((a - 0.25) / cp)) - XS
        lo = lam * Phi_a * (1 - (2 * C1 / 3) * lam * Phi_a)
        hi = lam * Phi_a
        if not (lo - 1e-10 <= ra <= hi + 1e-10):
            ok_k0 = False
            break
check(ok_k0, "K0(c) lam*Phi_a*(1 - (2*C1/3)*lam*Phi_a) <= r_a <= lam*Phi_a")

# ---------------- K1(b): delta <= 5 * eps^2 / d^2 for ALL x >= 0, chi >= 0, eps <= 1/8 ----------------
rng = np.random.default_rng(42)
max_ratio = 0.0
for _ in range(2000):
    x = 4.0 * rng.random()
    chi = 4.0 * rng.random()
    if abs(x - chi) < 1e-4:
        continue
    eps = 0.125 * rng.random()
    d = abs(x - chi)
    zm, zp = pi * (x - chi) / 2, pi * (x + chi) / 2
    S2 = np.sin(pi * eps / 2) ** 2
    q = ((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) * ((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
    T2 = (np.tanh(zm) * np.tanh(zp)) ** 2
    if T2 == 0 or eps == 0:
        continue
    delta = np.log(q / T2)
    max_ratio = max(max_ratio, delta * d * d / (eps * eps))
check(max_ratio < 5.0, f"K1(b) global bound delta <= 5 eps^2/d^2 (observed max coeff {max_ratio:.4f})")

# ---------------- K1(c): |d_y f_x(y)| < 1/(x-y) for y < x ----------------
ok_k1c = True
for _ in range(500):
    y = XS + 3 * rng.random()
    x = y + 1e-4 + 3 * rng.random()
    df = -pi / np.sinh(pi * (x - y)) + pi / np.sinh(pi * (x + y))
    if not (df < 0 and abs(df) < 1 / (x - y)):
        ok_k1c = False
check(ok_k1c, "K1(c) -1/(x-y) < d_y f_x(y) < 0 for y < x")

# ---------------- K1(d): phi_zeta(b) analytic and exponentially decaying for Re(zeta) >= 0 ----------------
ok_k1d = True
max_val = 0.0
for _ in range(500):
    re_z = 3.0 * rng.random()  # includes [0, XS]!
    im_z = 0.125 * (2 * rng.random() - 1)
    zeta = re_z + 1j * im_z
    x = 6.0 * rng.random() - 3.0
    y = 0.5 + 0.25 * (2 * rng.random() - 1)
    b = x + 1j * y
    dphi_b = pi / np.sinh(pi * (b - zeta)) + pi / np.sinh(pi * (b + zeta))
    scale = np.exp(pi * abs(re_z - abs(x)))
    max_val = max(max_val, abs(dphi_b) * scale)
check(max_val < 50.0, f"K1(d) |d_b phi_zeta(b)| <= C e^{{-pi|Re(zeta)-|x||}} on Re(zeta)>=0 (max C={max_val:.2f})")

# ---------------- K5: elementary j=1 overshoot mu_1(eta_0) >= eta_0^2 / 16 ----------------
ok_ov = True
for eta0 in (0.01, 0.05, 0.125, 0.25):
    us = np.linspace(0, 1, 201)
    vals = []
    for u in us:
        Iu = (u + 0.5) * np.log(u + 0.5) + (1.5 - u) * np.log(1.5 - u) - 2.0
        h1 = np.log(u * u + eta0 * eta0) + np.log((u - 1) ** 2 + eta0 * eta0) - 2 * Iu
        vals.append(0.25 * np.exp(h1))
    mu1 = min(vals)
    if mu1 < eta0 ** 2 / 16.0:
        ok_ov = False
check(ok_ov, "K5 j=1 elementary bound mu_1(eta_0) >= eta_0^2 / 16")

# ---------------- K3, K4, K5, K6(a), K6(b) for f = 1, 2, 3 and eta_0 = 1/4, 1/8 ----------------
def U_lobe(x):
    """Exact U(x) = -L(x) - (4/3) int_x^{xi*} (pi/2 - arcsin(sinh(pi s))) ds for 0 <= x <= xi*."""
    dfc = -4 / 3 * quad(lambda s: pi / 2 - np.arcsin(np.sinh(pi * s)), x, XS, limit=200)[0]
    return -2 * pi * x / 3 + dfc


def run_general_f_checks(cp, f, eta0):
    lam = (KT * cp) ** (-2 / 3)
    Kmax = int(cp * Ng[-1]) - 5
    a_arr = np.arange(1, Kmax + 1)
    chi = invN((a_arr - 0.25) / cp)  # chi[k-1] = chi_k
    ell = np.diff(chi)               # ell[k-1] = ell_k
    ca = lambda t: invN((np.asarray(t) - 0.25) / cp)
    chip = lambda t: 2 / (cp * rho(ca(t)))
    Gf = lambda t: chip(t) ** 2 / (ca(t) - XS)
    Gtot = Gf(1.5) + quad(Gf, 1.5, Kmax - 2, limit=400)[0]

    # K4 & K5 (j=4) on cells n >= f + 4
    worst_k4 = 1e9
    max_k6a = -1e9
    for n in (f + 2, f + 4, f + 8, f + 20):
        for u in (0.05, 0.5, 0.9):
            x = chi[n - 1] + u * (chi[n] - chi[n - 1])
            if chi[-1] < x + 6:
                continue
            phi = lambda t: np.log(np.abs(np.tanh(pi * (x - ca(t)) / 2))) + np.log(np.tanh(pi * (x + ca(t)) / 2))
            Kc = int(np.searchsorted(chi, x + 6))
            ck = chi[f:Kc]  # k = f+1 .. Kc
            ek = eta0 * ell[f:Kc]
            S2 = np.sin(pi * ek / 2) ** 2
            zm, zp = pi * (ck - x) / 2, pi * (ck + x) / 2
            logq = np.log((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) + np.log((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
            nu = cp * np.interp(x, yg, Ng) + 0.25
            I_f = quad(phi, f, nu, limit=300)[0] + quad(phi, nu, Kc + 0.5, limit=300, points=[nu + 1])[0]
            # LHS = log|B^(f)(x)| + c'L - c'P^(f)
            LHS = phi(float(f)) + logq.sum() - 2 * I_f
            max_k6a = max(max_k6a, LHS)
            if n >= f + 4:
                j = 4
                Jend = phi(float(f)) - 2 * quad(phi, f, f + 0.5)[0]
                hole_idx = np.arange(n - j + 1, n + j + 1) - (f + 1)
                Hm = logq[hole_idx].sum() - 2 * (quad(phi, n - j + 0.5, nu, limit=200)[0] + quad(phi, nu, n + j + 0.5, limit=200)[0])
                s = x - XS
                worst_k4 = min(worst_k4, LHS - Jend - Hm + Gtot / (6 * s))

    # K6(b): lobe upper bound on x in [0, XS)
    max_k6b = -1e9
    max_k6b_T = -1e9
    n1 = f - 0.25
    for x in (0.0, 0.05, 0.15, XS - 2 * lam, XS - 0.2 * lam):
        if x < 0:
            continue
        phi = lambda t: np.log(np.abs(np.tanh(pi * (x - ca(t)) / 2))) + np.log(np.tanh(pi * (x + ca(t)) / 2))
        Kc = int(np.searchsorted(chi, x + 6))
        ck = chi[f:Kc]
        ek = eta0 * ell[f:Kc]
        S2 = np.sin(pi * ek / 2) ** 2
        zm, zp = pi * (ck - x) / 2, pi * (ck + x) / 2
        logq = np.log((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) + np.log((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
        logB = phi(float(f)) + logq.sum()
        cU = cp * U_lobe(x)
        cPf = -2 * quad(phi, 0.25, f, limit=200)[0]
        diff = logB - cU - cPf
        max_k6b = max(max_k6b, diff)
        # Also check log|B| - c'U <= 2 n1 |log|T_{xi*}(x)|| + C_-
        logTxs = np.log(abs(np.tanh(pi * (XS - x) / 2))) + np.log(np.tanh(pi * (XS + x) / 2))
        max_k6b_T = max(max_k6b_T, logB - cU + 2 * n1 * logTxs)

    return worst_k4, max_k6a, max_k6b, max_k6b_T


for f in (1, 2, 3):
    for eta0 in (0.25, 0.125):
        w4, m6a, m6b, m6bT = run_general_f_checks(600.0, f, eta0)
        check(w4 >= -1e-6, f"K4 (f={f}, eta0={eta0}) lower bound margin >= 0 (min {w4:.4f})")
        check(m6a < 3.0, f"K6(a) (f={f}, eta0={eta0}) band upper bound <= C_+ (max {m6a:.4f})")
        check(m6b < 1.0 and m6bT < 1.0,
              f"K6(b) (f={f}, eta0={eta0}) lobe upper bound <= C_- (max diff {m6b:.4f}, vs T_xs {m6bT:.4f})")

print("ALL PASS" if not FAIL else f"FAILURES: {len(FAIL)}")
raise SystemExit(1 if FAIL else 0)
