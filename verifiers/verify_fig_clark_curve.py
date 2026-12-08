"""Checks the drawn curve of Figure fig:clark-curve (modular_bootstrap_main.tex):
the TikZ polyline is the two-level curve A_2^*(A_1) of Theorem 2.1 (virasoro_two_level.tex, gt:2.1), computed from the
Airy zeros and the Clark node z_2(alpha) exactly as in verify_gen_clark_airy.py part (4).
The TikZ coordinates are in A_1, A_2 units. The vertical axis starts at 0.25.
Checks: (i) each drawn point lies within 2e-6 of the computed A_2^*; (ii) the computed slope is in (0,1) and tends to 1 as A_1 -> A_opt;
(iii) A_2^*(A_opt) = l_V|a_2| and A_2^* -> A_opt as A_1 -> -infinity (left asymptote).
# log: verify_fig_clark_curve.txt
"""
from pathlib import Path
import re

import numpy as np
from scipy.optimize import brentq
from scipy.special import ai_zeros, airy, airye


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("PASS " + name)


a1, a2 = ai_zeros(2)[0]
xi = np.arcsinh(1) / np.pi
Kc = 8/9 * np.sqrt(2 * np.sqrt(2) * np.pi)
beta = (3*Kc/4)**(2/3)
sc = 2 * xi / (3 * beta)
Aopt = sc * abs(a1)
lV_a2 = sc * abs(a2)


def psi(x, al):
    A, Ap, _, _ = airy(x)
    return np.cos(al)*A - np.sin(al)*Ap

def alpha_of(u1):
    A, Ap, _, _ = airye(u1) if u1 > 0 else airy(u1)
    return np.arctan2(A, Ap) if Ap > 0 else np.arctan2(-A, -Ap)


def A2star(A1):
    al = alpha_of(-A1/sc)
    return sc*abs(brentq(lambda x: psi(x, al), a2 + 1e-12, a1 - 1e-12, xtol=1e-14))

# Read both the upper boundary of the fill and the visible curve.
root = Path(__file__).resolve().parents[1]
source = root / "paper" / "modular_bootstrap_main.tex"
if not source.is_file():
    source = root / "modular_bootstrap" / "paper" / "modular_bootstrap_main.tex"
label = r"\label{fig:clark-curve}"
before, found, _ = source.read_text(encoding="utf-8").partition(label)
if not found:
    raise ValueError(f"missing {label} in {source}")
figure = before.rsplit(r"\begin{figure}", 1)[-1]
point = r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)"
paths = re.findall(r"plot coordinates\s*\{([^{}]+)\}", figure)
curves = [re.findall(point, path) for path in paths]
check("the shaded boundary and drawn curve have the same coordinates",
      len(curves) == 2 and bool(curves[0]) and curves[0] == curves[1])
drawn = np.array(curves[0], dtype=float)
check("coordinates increase to the rounded open endpoint",
      np.all(np.diff(drawn[:, 0]) > 0) and abs(drawn[-1, 0] - Aopt) < 1e-6)

worst = 0.0
print("   drawn point (A_1, A_2)       computed A_2^*   difference")
for i, (A1, A2) in enumerate(drawn):
    reference = lV_a2 if i == len(drawn) - 1 else A2star(A1)
    worst = max(worst, abs(A2 - reference))
    print(f"   ({A1:+.6f}, {A2:.6f})        {reference:.8f}      {A2 - reference:+.2e}")
check(f"(i) every drawn point is within 2e-6 of A_2^* (worst deviation {worst:.2e})", worst < 2e-6)

grid = np.linspace(-6, Aopt - 1e-4, 4000)
v = np.array([A2star(t) for t in grid])
slope = np.diff(v) / np.diff(grid)
check("(ii) slope in (0,1) on the grid, tending to 1 at A_opt (min %.4f, max %.4f, last %.4f)" % (slope.min(), slope.max(), slope[-1]),
      slope.min() > 0 and slope.max() < 1 and slope[-1] > 0.9)
check("(iii) A_2^*(A_opt^-) = l_V|a_2| = %.8f (computed %.8f)" % (lV_a2, A2star(Aopt - 1e-7)),
      abs(A2star(Aopt - 1e-7) - lV_a2) < 1e-5)
check("(iii) left asymptote: A_2^*(-10^3) - A_opt = %.2e (-> 0)" % (A2star(-1000.0) - Aopt), abs(A2star(-1000.0) - Aopt) < 1e-2)
print("RESULT: all checks passed")
