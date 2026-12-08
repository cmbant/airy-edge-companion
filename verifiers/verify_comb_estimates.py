#!/usr/bin/env python3
"""Numerical sanity checks for comb_estimates.tex (Lemmas K0-K7).

Numerical evidence only: the lemmas are proved analytically. Each check
asserts the inequality or identity at sample points:
  K0  rho_U' >= 4/3, rho_U' decreasing, r (log rho_U)' <= 1, N bounds;
  K1  edge modulus of a pair = 1, T(i/2) = -1, detuning bound;
  K2  Riesz identity on band and lobe; slit jump of d_y U equals 2 pi rho_U;
  K4  log|B|+c'L-c'P-J_end-H^-_{n,4} >= -2 e_L bound of the proof, on real combs;
  K5  |H^-_{n,4}-h^-_4(u)| decreases like 1/n;
  K6  log|B|+c'L-c'P stays bounded on cells n >= 3;
  K7  Hankel involution normalisation on a Gaussian.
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


def drho(y):
    s = np.sinh(pi * y)
    return 4 / 3 * np.sqrt((s * s + 1) / (s * s - 1))


# ---------------- K0 ----------------
r = np.geomspace(1e-7, 60, 4000)
y = XS + r
d = drho(y)
check(np.all(d >= 4 / 3 - 1e-12) and np.all(np.diff(d) <= 1e-12), "K0(a) rho' >= 4/3 and decreasing")
check(np.max(r * d / rho(y)) <= 1 + 1e-9, "K0(a) r (log rho)' <= 1 (max %.6f)" % np.max(r * d / rho(y)))
Phi = rho(y) ** 2
check(np.all(Phi >= 9 * KT ** 2 * r * (1 - 1e-9)) and np.all(Phi <= 9 * KT ** 2 * r + 16 / 9 * r ** 2 + 1e-12),
      "K0(a) 9k^2 r <= rho^2 <= 9k^2 r + 16 r^2/9")
rg = np.concatenate([[0], np.geomspace(1e-12, 12, 400000)])
yg = XS + rg
Ng = 0.5 * cumulative_trapezoid(rho(yg), yg, initial=0)
mask = (rg > 1e-6) & (rg < 5)
check(np.all(Ng[mask] >= KT * rg[mask] ** 1.5 * (1 - 1e-6)) and np.all(Ng[mask] <= KT * rg[mask] ** 1.5 * (1 + C1 * rg[mask]) * (1 + 1e-6)),
      "K0(c) k r^1.5 <= N <= k r^1.5 (1 + C1 r)")
inv = interp1d(Ng, yg, kind="cubic")

# ---------------- K1 ----------------
rng = np.random.default_rng(1)
ok_edge = ok_half = ok_det = True
for _ in range(200):
    chi, eps, v = XS + 3 * rng.random(), rng.random() / 8, 6 * rng.random() - 3
    b = v + 0.5j
    T = lambda z: np.tanh(pi * (b - z) / 2) * np.tanh(pi * (b + z) / 2)
    ok_edge &= abs(abs(T(chi + 1j * eps) * T(chi - 1j * eps)) - 1) < 1e-12 and abs(abs(T(chi)) - 1) < 1e-12
    bb = 0.5j
    ok_half &= abs(np.tanh(pi * (bb - chi - 1j * eps) / 2) * np.tanh(pi * (bb + chi + 1j * eps) / 2) + 1) < 1e-12
    x = XS + 3 * rng.random()
    Tx = lambda z: np.tanh(pi * (x - z) / 2) * np.tanh(pi * (x + z) / 2)
    q = abs(Tx(chi + 1j * eps) * Tx(chi - 1j * eps))
    dd = abs(x - chi)
    delta = np.log(q / Tx(chi).real ** 2)
    ok_det &= (delta >= -1e-12) and (delta <= eps ** 2 / dd ** 2 + 10 * eps ** 2 * np.exp(-pi * dd) + 1e-12)
check(ok_edge, "K1(a) |T_chi| = |T_{chi+ie} T_{chi-ie}| = 1 on the edge")
check(ok_half, "K1(a) T_zeta(i/2) = -1")
check(ok_det, "K1(b) 0 <= delta <= eps^2/d^2 + 10 eps^2 e^{-pi d}")

# ---------------- K2 ----------------
mp.mp.dps = 25
xsm = mp.asinh(1) / mp.pi
rho_m = lambda t: mp.mpf(4) / (3 * mp.pi) * mp.acosh(mp.sinh(mp.pi * t))
logT = lambda t, x: mp.log(abs(mp.tanh(mp.pi * (x - t) / 2))) + mp.log(mp.tanh(mp.pi * (x + t) / 2))
err = 0
for x in [mp.mpf("0.35"), mp.mpf("0.9"), mp.mpf("2.0")]:
    u = mp.quad(lambda t: rho_m(t) * logT(t, x), [xsm, x, x + 1, x + 6, mp.inf])
    err = max(err, abs(u + 2 * mp.pi * x / 3))
for x in [mp.mpf("0.05"), mp.mpf("0.2")]:
    u = mp.quad(lambda t: rho_m(t) * logT(t, x), [xsm, xsm + 1, xsm + 6, mp.inf])
    dfc = -mp.mpf(4) / 3 * mp.quad(lambda s: mp.pi / 2 - mp.asin(mp.sinh(mp.pi * s)), [x, xsm])
    err = max(err, abs(u + 2 * mp.pi * x / 3 - dfc))
check(err < 1e-15, "K2 Riesz identity on band (=-L) and lobe (=U of Lemma G), max err %.1e" % err)
jerr = 0
for x in [0.4, 1.0, 2.5]:
    p = complex(mp.asinh(-1j * mp.sinh(mp.pi * (x + 1e-14j)))) / pi
    jerr = max(jerr, abs(8 / 3 * pi * p.real - 2 * pi * float(rho(x))))
check(jerr < 1e-8, "K2 slit jump 2 d_yU(x+i0) = 2 pi rho_U(x) with Re p(x+i0) > 0")


# ---------------- K4, K5, K6 on real combs ----------------
def comb_checks(cp, ns, us, eta0=0.25, j=4):
    lam = (KT * cp) ** (-2 / 3)
    Kmax = int(cp * Ng[-1]) - 5
    a = np.arange(1, Kmax + 1)
    chi = inv((a - 0.25) / cp)
    ell = np.diff(chi)
    ca = lambda t: inv((np.asarray(t) - 0.25) / cp)
    rows = []
    # constant of the proof: G(3/2) + int_{3/2}^inf G, G = chi'^2 / r
    chip = lambda t: 2 / (cp * rho(ca(t)))
    Gf = lambda t: chip(t) ** 2 / (ca(t) - XS)
    Gtot = Gf(1.5) + quad(Gf, 1.5, Kmax - 2, limit=400)[0]
    for n in ns:
        for u in us:
            x = chi[n - 1] + u * (chi[n] - chi[n - 1])
            if chi[-1] < x + 6:
                continue
            phi = lambda t: np.log(np.abs(np.tanh(pi * (x - ca(t)) / 2))) + np.log(np.tanh(pi * (x + ca(t)) / 2))
            ck = chi[1:]
            ek = eta0 * np.append(ell, ell[-1])[1:]
            S2 = np.sin(pi * ek / 2) ** 2
            zm, zp = pi * (ck - x) / 2, pi * (ck + x) / 2
            logq = np.log((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) + np.log((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
            Kc = int(np.searchsorted(chi, x + 6))
            nu = cp * np.interp(x, yg, Ng) + 0.25
            I1 = quad(phi, 1, nu, limit=400)[0] + quad(phi, nu, Kc + 0.5, limit=400, points=[nu + 1])[0]
            LHS = phi(1.0) + logq[:Kc - 1].sum() - 2 * I1           # log|B| + c'L - c'P
            Jend = phi(1.0) - 2 * quad(phi, 1, 1.5)[0]
            hole = np.arange(n - j + 1, n + j + 1)
            Hm = logq[hole - 2].sum() - 2 * (quad(phi, n - j + 0.5, nu, limit=200)[0] + quad(phi, nu, n + j + 0.5, limit=200)[0])
            hm = sum(np.log((u - i) ** 2 + eta0 ** 2) for i in range(-j + 1, j + 1)) \
                - 2 * quad(lambda v: np.log(abs(u - v)), -j + 0.5, j + 0.5, points=[u])[0]
            s = x - XS
            rows.append((n, u, LHS, Jend, Hm, hm, Gtot / (6 * s), lam))
    return rows


worst_lower = 1e9
holes = {}
upper = []
for cp in (300.0, 1200.0):
    rows = comb_checks(cp, (5, 8, 16, 32, 64), (0.05, 0.5, 0.9))
    for (n, u, LHS, Jend, Hm, hm, eLb, lam) in rows:
        worst_lower = min(worst_lower, LHS - Jend - Hm + eLb)
        holes.setdefault(n, []).append(abs(Hm - hm))
        upper.append(LHS)
    rows3 = comb_checks(cp, (3, 4), (0.05, 0.5, 0.95), j=1)
    upper += [row[2] for row in rows3]
check(worst_lower >= 0, "K4 log|B|+c'L-c'P-J_end-H^-_{n,4} >= -2e_L bound (min margin %.4f)" % worst_lower)
errs = [max(holes[n]) for n in sorted(holes)]
print("     K5 max|H^- - h^-_4| by n=%s: %s" % (sorted(holes), ["%.4f" % e for e in errs]))
check(all(e2 < e1 for e1, e2 in zip(errs, errs[1:])) and errs[-1] * 64 < 1.0, "K5 hole error decreases and n*err stays bounded")
check(max(upper) < 3.0, "K6 log|B|+c'L-c'P bounded on cells n>=3 (max %.4f)" % max(upper))

# ---------------- K7 ----------------
H = lambda f, s: 2 * pi * quad(lambda t: f(t) * float(mp.besselj(0, 4 * pi * np.sqrt(s * t))), 0, 60, limit=400)[0]
g1 = lambda t: np.exp(-t)
check(abs(H(g1, 0.3) - 2 * pi * np.exp(-4 * pi ** 2 * 0.3)) < 1e-8, "K7 Hankel normalisation e^{-t} -> 2 pi e^{-4 pi^2 s}")

print("ALL PASS" if not FAIL else "FAILURES: %d" % len(FAIL))
raise SystemExit(1 if FAIL else 0)
