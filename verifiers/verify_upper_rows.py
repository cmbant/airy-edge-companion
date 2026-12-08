"""Regression of the n_1-independent certified rows (tab:4 of app:G) of Hexagon 2611.00174v1 that the modified comb (first kept site at index 1) reuses (modular_bootstrap/paper/upper_transfer.tex, section 2).
# log: verify_upper_rows.txt
Class: NUMERICAL EVIDENCE only (double precision, dense grids; the paper's rows are interval-arithmetic certificates and are NOT re-certified here).
The purpose is to confirm the reading that these rows involve no first-site index: they are statements about the hole functions h^-_j, h^+_1 (a window of sites
around x, deep in the band), about the zero law rho_U, and about tanh.  Rows:
  3: mu_1 >= 0.536, mu_4 >= 0.699 at eta_0 = 1/4  (floor of the detuned comb, Region II);
  7: sup h^+_1 = 6 - 4 log 3 <= 1.606  (upper bound constant, tail of the vacuum);
  8: min_u h^-_1(u; eta) = 2 log eta + log(1 + eta^2) + I(0), I(0) = 4 - 3 log 3 + 4 log 2 >= 3.476 for 0 < eta <= 0.3  (overshoot constant T > 0, Region I);
  9: 1.3 r (log rho_U)'(xi* + r) <= 0.95 (0 < r <= 0.64) and (log rho_U)' <= 3.10 (r >= 0.18)  (concavity threshold; law only);
 10: 0 < (log tanh z)' <= 1.24 for z >= arcsinh(1) - 0.25 (window factors).
Row 5 (far-left remainder, which does depend on the index of the first pair) is recomputed for the comb whose first pair has index 2 (simple zero at index 1):
 e^_L(s) = (1/24) sum_{k=2}^{k^_0 - 1} sup_{k-1/2 <= a <= k+1/2} |phi^''_s(a)|,  k^_0(s) = min{k >= 2: Phi_{k-1/2} >= 1.02 s/2.3},  phi^''_s(a) = (2/9)(s - 3 Phi_a) Phi_a^{-2} (s - Phi_a)^{-2},  Phi_a = (a - 1/4)^{2/3}
(the paper has k from 3; its bound is 0.00186 on 3 <= s <= Phi_602).  The new value is finite and small; the only role of row 5 in Regions I-II is finiteness (e_L -> 0 in Region II)."""
import numpy as np
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " " + info)
def Fh(t):
    t = np.asarray(t, dtype=float); out = np.zeros_like(t); m = t != 0
    out[m] = t[m]*np.log(np.abs(t[m])) - t[m]; return out
def hminus(u, j, eta):
    i = np.arange(-j + 1, j + 1)
    s = np.log((u[:, None] - i[None, :])**2 + eta**2).sum(1)
    al, be = -j + 0.5, j + 0.5
    return s - 2*(Fh(u - al) - Fh(u - be))
def hplus(u, j):
    i = np.arange(-j + 1, j + 1)
    s = np.log(u + j) + 2*np.log(np.abs(u[:, None] - i[None, :])).sum(1) + np.log(j + 1 - u)
    return s - 2*(Fh(u + j) - Fh(u - (j + 1)))
u = np.linspace(1e-9, 1 - 1e-9, 400001)
mu1 = (0.25*np.exp(hminus(u, 1, 0.25))).min(); mu4 = (0.25*np.exp(hminus(u, 4, 0.25))).min()
check("(row 3) mu_1 = %.5f >= 0.536 (closed form 17 e^4/1728 = %.5f), mu_4 = %.5f >= 0.699" % (mu1, 17*np.exp(4)/1728, mu4), mu1 > 0.536 and mu4 > 0.699 and abs(mu1 - 17*np.exp(4)/1728) < 1e-4)
hp = hplus(u, 1)
check("(row 7) sup h^+_1 = %.5f = 6 - 4 log 3 = %.5f <= 1.606" % (hp.max(), 6 - 4*np.log(3)), abs(hp.max() - (6 - 4*np.log(3))) < 1e-6 and hp.max() < 1.606)
I0 = 4 - 3*np.log(3) + 4*np.log(2)
worst = 1e9
for eta in (0.02, 0.1, 0.25, 0.3):
    h = hminus(u, 1, eta); worst = min(worst, h.min() - (2*np.log(eta) + np.log(1 + eta**2) + 3.476))
check("(row 8) min h^-_1(.; eta) >= 2 log eta + log(1 + eta^2) + 3.476 for eta in {0.02, .1, .25, .3} (I(0) = %.5f)" % I0, worst > 0 and I0 > 3.476, "(worst slack %.4f)" % worst)
# row 9, 10
d = np.linspace(1e-9, 2.0, 400001)                   # delta = pi r
xs = np.arcsinh(1.0)
rho = lambda dl: (4/(3*np.pi))*np.arccosh(np.sinh(xs + dl))
h = 1e-7
def dlogrho(dl): return (np.log(rho(dl + h)) - np.log(rho(dl - h)))/(2*h)*np.pi          # d/dx = pi d/d(delta)
r = np.linspace(1e-6, 0.64, 20000); dl = np.pi*r
val = 1.3*r*dlogrho(dl)
r2 = np.linspace(0.18, 8.0, 20000)
check("(row 9) 1.3 r (log rho)' <= 0.95 on (0, 0.64] (max %.4f) and (log rho)' <= 3.10 on [0.18, 8] (max %.4f)" % (val.max(), dlogrho(np.pi*r2).max()), val.max() < 0.95 and dlogrho(np.pi*r2).max() < 3.10)
z = np.linspace(xs - 0.25, 6, 100001); dt = 2/np.sinh(2*z)
check("(row 10c) (log tanh z)' = 2/sinh 2z in (0, 1.24] for z >= arcsinh 1 - 0.25 (max %.4f)" % dt.max(), dt.min() > 0 and dt.max() < 1.24)
# row 5 analogue with first pair at index 2
Phi = lambda a: (a - 0.25)**(2/3)
def phi2(sig, a): return (2/9)*(sig - 3*Phi(a))/(Phi(a)**2*(sig - Phi(a))**2)
def ehat(sig):
    k = 2
    while Phi(k - 0.5) < 1.02*sig/2.3: k += 1
    tot = 0.0
    for kk in range(2, k):
        tot += max(abs(phi2(sig, kk - 0.5)), abs(phi2(sig, kk + 0.5)))
    return tot/24
smax = Phi(602)
grid = np.concatenate([np.linspace(3.0, 12.0, 200001), np.linspace(12.0, smax, 200001)])
ev = np.array([ehat(s) for s in grid[::5]])
print("    first pair at index 2: sup e^_L over [3, Phi_602] on a grid = %.5f (the paper, first pair at index 3: 0.00186 certified)" % ev.max())
check("(row 5') e^_L(s) <= 0.02 on [3, Phi_602] for the comb with first pair at index 2 (finite; only finiteness is used)", ev.max() < 0.02)
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
