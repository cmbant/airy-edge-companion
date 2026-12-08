#!/usr/bin/env python3
"""Checks for modular_bootstrap/paper/constant_term_slit_strip.tex (candidate spinless constant term c_0*).

(1) Closed form c_0* = (3/(4 sqrt2))(1+2/pi) xi* - 4 xi*^2 and B_0* = c_0* - 1/Lambda_V.
(2) The four pieces of G_outer'(0) (Theorem C4, Step 3): t_4 by quadrature against its closed
    form 4 + 8/pi - 16 sqrt2 xi*, and the sum t_1+..+t_4 = 3 + 6/pi - 16 sqrt2 xi*.
(3) Numerical evidence only: weighted least-squares fits of the finite-c optima of
    [Hexagon, tab:2] (data as in verify_rem_lower_stability.py) to
    c'/Lambda_V + A_opt c'^{1/3} + d0 + d1 c'^{-1/3} + d2 c'^{-2/3} + d3 c'^{-1}, compared with
    c_0* and with the Langer coefficient c_1^Langer of Proposition C1.
"""
import numpy as np
import mpmath as mp
from scipy.special import ai_zeros

FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


mp.mp.dps = 40
xs = mp.asinh(1) / mp.pi
inv_LV = mp.mpf(1) / 12 + xs ** 2 / 3
c0s = 3 / (4 * mp.sqrt(2)) * (1 + 2 / mp.pi) * xs - 4 * xs ** 2
B0s = c0s - inv_LV
print("c_0* = %s   B_0* = %s" % (mp.nstr(c0s, 16), mp.nstr(B0s, 16)))
check(abs(c0s + mp.mpf("0.0713300993429404")) < 1e-15, "c_0* closed form value")
check(abs(B0s + mp.mpf("0.1808995197008612")) < 1e-15, "B_0* = c_0* - 1/Lambda_V")

t1 = 2 - 8 / mp.pi
t2 = -4 + 6 / mp.pi
t3 = mp.mpf(1)
s0 = 3 - 2 * mp.sqrt(2)
t4q = 128 / mp.pi * mp.quad(lambda s: s ** 2 / ((1 - s ** 2) * (1 + s) * mp.sqrt((s0 - s) * (1 / s0 - s))), [0, s0 / 2, s0])
t4c = 4 + 8 / mp.pi - 16 * mp.sqrt(2) * xs
check(abs(t4q - t4c) < 1e-12, "t_4 quadrature = 4 + 8/pi - 16 sqrt2 xi* (diff %.1e)" % float(abs(t4q - t4c)))
G1 = t1 + t2 + t3 + t4c
check(abs(G1 - (3 + 6 / mp.pi - 16 * mp.sqrt(2) * xs)) < 1e-30, "G'(0) = t1+t2+t3+t4 = 3 + 6/pi - 16 sqrt2 xi* = %s" % mp.nstr(G1, 15))
check(abs(xs / (4 * mp.sqrt(2)) * G1 - c0s) < 1e-30, "c_0* = inf J = alpha_tip G'(0), alpha_tip = xi*/(4 sqrt2)")

# (3) fits to Table 2 (numerical evidence)
TAB2 = [(24, 3.440977, 4.3e-5), (48, 6.244701, 2.6e-5), (64, 8.086588, 2.5e-8), (96, 11.736817, 6.5e-5),
        (100, 12.190911, 7.7e-5), (128, 15.359989, 4.0e-8), (192, 22.560582, 2.3e-4), (256, 29.724792, 1.4e-5),
        (288, 33.297942, 4.3e-4), (300, 34.636636, 4.6e-4), (384, 43.992503, 1.9e-5), (400, 45.772111, 5.2e-4),
        (500, 56.880799, 1.4e-3), (512, 58.212412, 4.0e-5), (600, 67.970939, 1.1e-3), (700, 79.047416, 2.0e-3),
        (768, 86.573118, 1.2e-3), (1000, 112.220831, 3.0e-3), (1024, 114.871949, 2.8e-3), (1200, 134.304424, 2.5e-3),
        (1400, 156.370479, 5.2e-3), (1536, 171.367432, 4.5e-3), (1800, 200.464339, 8.0e-3), (2048, 227.783400, 1.0e-2)]
XI = float(xs)
KTIP = 4 * 2 ** 0.75 / (9 * np.sqrt(np.pi))
kappa = (1.5 * np.pi) ** (2 / 3)
A_OPT = (2 / 3) * XI * KTIP ** (-2 / 3) * abs(ai_zeros(1)[0][0]) / kappa
C1L = 0.6990415220
for cmin in (48, 64, 96):
    sub = [t for t in TAB2 if t[0] >= cmin]
    cp = np.array([t[0] - 1.0 for t in sub])
    y = np.array([t[1] for t in sub]) - cp * float(inv_LV) - A_OPT * cp ** (1 / 3)
    s = np.hypot(np.array([t[2] for t in sub]), 3e-7)
    X = np.array([cp ** 0, cp ** (-1 / 3), cp ** (-2 / 3), cp ** (-1)]).T / s[:, None]
    b = np.linalg.lstsq(X, y / s, rcond=None)[0]
    r = y / s - X @ b
    chi2, dof = float(r @ r), len(y) - 4
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * max(1.0, chi2 / dof))
    print("     c>=%d: d0=%.5f+-%.5f (pull vs c_0* %+.2f sigma), d1=%.4f+-%.4f (c_1^Langer %.4f), chi2/dof=%.2f/%d"
          % (cmin, b[0], se[0], (b[0] - float(c0s)) / se[0], b[1], se[1], C1L, chi2, dof))
    if cmin == 48:
        check(abs(b[0] - float(c0s)) < 2 * se[0] and abs(b[1] - C1L) < 2 * se[1],
              "Table 2 fit (c>=48): d0 and d1 within 2 sigma of c_0* and c_1^Langer (numerical evidence)")
print("ALL PASS" if not FAIL else "FAILURES: %d" % len(FAIL))
raise SystemExit(1 if FAIL else 0)
