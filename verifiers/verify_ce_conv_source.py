#!/usr/bin/env python3
"""Numerical checks for the convolution source of Paper I, Lemma O.11g (ceo:gauss)
and Lemma O.12 (ceo:conv) in sign_uncertainty/paper/ce_o1_route.tex.

    S_c(u) = int_0^oo w_c(y) g_1(u+y) dy,  w_c = gam*eps*e^{-y} + theta*w_h,
    w_h(y) = eta(y) (hy/(1+hy))^p y^{-3/2},  h = lam*eps^2,  eps = c^{-1/3}.

Numerical evidence only (quadrature in double precision); no proof rests on it.
Checks:
  A  int g_1 = 1, first moment M_1 finite;
  B  mass (O.12(1)): int w_c vs (gam + theta*B_p*sqrt(lam))*eps, B_p = B(p-1/2,1/2);
  C  negative tail (O.12(2)): S_c(-x)(1+x)^{3/2} bounded, and
     S_c(-x) x^{3/2}/(theta*rho(hx)) >= (3/4)^p (4/5)^{3/2} int_{-1}^1 g_1;
  D  Gaussian form (O.11g, eq. ceo:gauss.1) against the direct twisted transform;
  E  product formula (O.12(3)) at sample z;
  F  bounds (ceo:gauss.2): g~_1(ix)(1+x)^{9/2} and |g~_1(iz)|(1+Re z)^{9/2};
  G  pre-edge ratio (O.12(6)): |W(w)|/W(x) for Re w >= x/2 on a grid.
"""
import math
import warnings
warnings.simplefilter("ignore")  # quad subdivision warnings on the slowly decaying g_1 tail
import numpy as np
from scipy.special import airy, ai_zeros, beta
from scipy.integrate import quad

K = 2 ** (2 / 3)
CS = (math.pi ** 2 / 3) ** (1 / 3)
A1 = float(ai_zeros(1)[0][0])
AIP_A1 = float(airy(A1)[1])
P, LAM, GAM, THETA, M_SPL, KAPPA = 0.75, 1.0, 1.0, 1.0, 4, 1.0
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def g1(u):
    u = np.asarray(u, dtype=float)
    ai = airy(u)[0]
    d = u - A1
    out = np.where(np.abs(d) > 1e-6, ai ** 2 / np.where(np.abs(d) > 1e-6, d, 1.0) ** 2, AIP_A1 ** 2)
    return out


def eta(y):
    def psi(t):
        return np.where(t > 0, np.exp(-1.0 / np.where(t > 0, t, 1.0)), 0.0)
    a, b = psi(y - 1.0), psi(2.0 - y)
    return np.where(y >= 2, 1.0, np.where(y <= 1, 0.0, a / np.where(a + b > 0, a + b, 1.0)))


def rho(t):
    return (t / (1 + t)) ** P


def w_h(y, h):
    y = np.asarray(y, dtype=float)
    return np.where(y > 1, eta(y) * rho(h * y) / np.where(y > 0, y, 1.0) ** 1.5, 0.0)


def w_c(y, eps, h):
    return GAM * eps * np.exp(-y) + THETA * w_h(y, h)


# ---- A
I0 = sum(quad(lambda u: float(g1(u)), a, b, limit=400)[0] for a, b in [(-400, -50), (-50, 0), (0, 20)])
tail = quad(lambda x: 1 / (math.pi * x ** 2.5), 400, np.inf)[0]
M1 = sum(quad(lambda u: abs(u) * float(g1(u)), a, b, limit=400)[0] for a, b in [(-400, -50), (-50, 0), (0, 20)])
check("A: int g_1 = 1", abs(I0 + tail - 1) < 2e-3, f"(int={I0 + tail:.6f})")
check("A: first moment finite", M1 < 50, f"(M_1 on [-400,20] = {M1:.4f})")

# ---- B
Bp = beta(P - 0.5, 0.5)
for c in [1e3, 1e5, 1e7]:
    eps = c ** (-1 / 3); h = LAM * eps ** 2
    m = GAM * eps + THETA * (quad(lambda y: float(w_h(y, h)), 1, 2)[0]
                             + quad(lambda y: rho(h * y) * y ** -1.5, 2, np.inf, limit=400)[0])
    pred = (GAM + THETA * Bp * math.sqrt(LAM)) * eps
    check(f"B: mass c={c:.0e}", abs(m / pred - 1) < 3 * eps ** (2 * P - 1), f"(ratio {m / pred:.5f}, B_p={Bp:.5f})")


# ---- C
def S_neg(x, eps, h):
    f = lambda v: float(w_c(x + v, eps, h) * g1(v))
    pts = sorted(set([-x, -x / 2, -1.0, 1.0 - x, 2.0 - x, 0.0, 10.0]))
    pts = [p for p in pts if p >= -x]
    return sum(quad(f, a, b, limit=400)[0] for a, b in zip(pts[:-1], pts[1:]))


c = 1e6; eps = c ** (-1 / 3); h = LAM * eps ** 2
gm11 = quad(lambda u: float(g1(u)), -1, 1)[0]
bconst = 0.75 ** P * 0.8 ** 1.5 * gm11
up, lo = [], []
for x in [0.0, 1.0, 4.0, 10.0, 30.0, 100.0, 300.0, 1000.0]:
    s = S_neg(x, eps, h)
    up.append(s * (1 + x) ** 1.5)
    if x >= 4:
        lo.append(s * x ** 1.5 / (THETA * rho(h * x)))
check("C: S_c(-x)(1+x)^{3/2} bounded", max(up) < 5, f"(max {max(up):.4f})")
check("C: lower tail ratio >= b", min(lo) >= bconst, f"(min {min(lo):.4f} >= b={bconst:.4f})")

# ---- D, F: Gaussian form
tq, wq = np.polynomial.legendre.leggauss(160)
T = 14.0
tt = (tq + 1) * T / 2; wt = wq * T / 2
phi1 = airy(tt + A1)[0] / AIP_A1


def gt1_gauss(y):
    E = np.exp(-y * (tt[:, None] + tt[None, :]) / 2 - (tt[:, None] - tt[None, :]) ** 2 / (4 * y))
    return K / np.sqrt(4 * math.pi * y) * np.sum(wt[:, None] * wt[None, :] * phi1[:, None] * phi1[None, :] * E)


ug = np.linspace(-300, 20, 320001); gu = g1(ug); du = ug[1] - ug[0]


def gt1_direct(y):
    f = gu * np.exp(y * ug)
    return K * np.exp(-y ** 3 / 12) * (np.sum(f) - 0.5 * (f[0] + f[-1])) * du


errs = []
for y in [1.0, 2.0, 3.0 + 1.0j, 2.0 - 1.5j, 4.0 + 0.5j]:
    a, b = gt1_gauss(y), gt1_direct(y)
    errs.append(abs(a - b) / abs(b))
check("D: Gaussian form vs direct transform", max(errs) < 1e-5, f"(max rel err {max(errs):.2e})")

xs = np.linspace(0.3, 30, 60)
rr = np.array([gt1_gauss(x).real * (1 + x) ** 4.5 for x in xs])
check("F: g~_1(ix)(1+x)^{9/2} bounded above and below", rr.min() > 0.05 and rr.max() < 50,
      f"(range [{rr.min():.4f}, {rr.max():.4f}])")
zz = [x + 1j * yv for x in [0.5, 2.0, 8.0] for yv in np.linspace(-30, 30, 25)]
ratio_up = max(abs(gt1_gauss(z)) * (1 + z.real) ** 4.5 for z in zz)
check("F: |g~_1(iz)|(1+Re z)^{9/2} bounded", ratio_up < 50, f"(max {ratio_up:.4f})")


# ---- E: product formula
def Lw(z, eps, h):
    v1 = GAM * eps / (1 + z)
    re = quad(lambda y: float(w_h(y, h)) * (np.exp(-z * y)).real, 1, np.inf, limit=800)[0]
    im = quad(lambda y: float(w_h(y, h)) * (np.exp(-z * y)).imag, 1, np.inf, limit=800)[0]
    return v1 + THETA * (re + 1j * im)


c = 8.0; eps = c ** (-1 / 3); h = LAM * eps ** 2
yg = np.linspace(0, 120, 6001); dy = yg[1] - yg[0]
wy = w_c(yg, eps, h); wy[0] *= 0.5
uu = np.linspace(-60, 12, 1801); dU = uu[1] - uu[0]
Sc = np.array([np.sum(wy * g1(u + yg)) * dy for u in uu])
errs = []
for z in [1.0, 1.5 + 0.5j, 2.0 - 1.0j]:
    direct = K * np.exp(-z ** 3 / 12) * np.trapezoid(Sc * np.exp(z * uu), dx=dU)
    prod = gt1_gauss(z) * Lw(z, eps, h)
    errs.append(abs(direct - prod) / abs(prod))
check("E: product formula at sample z", max(errs) < 2e-3, f"(max rel err {max(errs):.2e}; truncated grids)")

# ---- G: pre-edge ratio
c = 1e6; eps = c ** (-1 / 3); h = LAM * eps ** 2; d0 = KAPPA * eps


def Mpsi(w):
    a = CS * d0 * w / M_SPL
    return ((1 - np.exp(-a)) / a) ** M_SPL


def W(w):
    return Mpsi(w) * gt1_gauss(CS * w) * Lw(CS * w, eps, h)


worst = 0.0
for x in [0.4, 1.0, 3.0, 10.0]:
    Wx = W(x).real
    for xr in [x / 2, x, 2 * x]:
        for yv in np.linspace(-6, 6, 9):
            worst = max(worst, abs(W(xr + 1j * yv)) / Wx)
check("G: pre-edge ratio |W(w)|/W(x), Re w >= x/2", worst < 2 ** M_SPL * 10, f"(max {worst:.4f})")

print("ALL PASS" if ok_all else "SOME FAILED")
raise SystemExit(0 if ok_all else 1)
