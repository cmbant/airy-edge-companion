"""Sampled regression of the re-indexed app:E bounds (modular_bootstrap/paper/upper_transfer.tex section 9).  NUMERICAL EVIDENCE, double precision, not a certificate.
# log: verify_upper_appE_bounds.txt

For the reference comb with first kept site at index f (c' N(chi_a) = a - 1/4, sites chi_k, pairs eta_0 = 1/4 from k = f+1) and c' in {1e4, 1e5},
f in {1, 2, 4}, this script evaluates, from the definitions of Hexagon 2611.00174v1 app:E and for x sampled on the cells (a few points per cell),
the quantities whose bounds the replay proves, and compares them with those bounds:

 (a) lem:E-Jend    0 <= J_end(x) = f_x(chi_f) - 2 int_f^{f+1/2} phi  <=  (1/2) ((f+3/4)/(f-1/4))^{1/2}   for x >= chi_{f+1}
 (b) lem:E-detune  0 <= sum_{k >= f+1, k != n, n+1} log(q_k/T_{chi_k}^2) <= 17.8 eta_0^2                for x in cell n >= f
 (c) lem:E-farleft(b),(c)  k_0(x) <= n - 1 on cells n >= max(6, f+2) and x - chi_a >= (5/23)(x - xi*) for all a <= k_0 - 1/2 (k_0 >= f+2)
 (d) lem:E-farleft(c)  e_L(x) <= (18.7 s^{-3/2} + 4.1 s^{-1} + 8.3 s^{-2})/24, s = (x - xi*)/lambda, x - xi* <= 1, and e_L <= 0.25 on cells n >= 6
     (the term C lambda^{3/2} of the proved bound is not evaluated; the sampled e_L stays far below the main terms, see the ratio printed)
 (e) site map consistency: c' N(chi_a) = a - 1/4 to 1e-6.
The constants themselves are certified in certify_upper_appE_constants.py."""
import numpy as np
from scipy.interpolate import CubicSpline

xs = np.arcsinh(1) / np.pi
ktip = 4 * 2 ** 0.75 / (9 * np.sqrt(np.pi))
eta0 = 0.25


def rho(y):
    return 4 / (3 * np.pi) * np.arccosh(np.sinh(np.pi * y))


s_grid = np.linspace(0, 2.0, 400001)
y_grid = xs + s_grid ** 2
integrand = np.where(s_grid > 0, 0.5 * rho(y_grid) * 2 * s_grid, 0.0)
Ncum = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(s_grid))])
Ninv = CubicSpline(Ncum, y_grid)
Nfun = CubicSpline(y_grid, Ncum)

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" " + info if info else ""))


def chi(a, cp):
    return Ninv((np.asarray(a, dtype=float) - 0.25) / cp)


def fx(x, y):
    return np.log(np.abs(np.tanh(np.pi * (x - y) / 2))) + np.log(np.tanh(np.pi * (x + y) / 2))


def phi_dd_sup(x, k, cp):
    a = np.linspace(k - 0.5, k + 0.5, 81)
    h = a[1] - a[0]
    ph = fx(x, chi(a, cp))
    return np.max(np.abs((ph[2:] - 2 * ph[1:-1] + ph[:-2]) / h ** 2))


def eL_k0(x, f, cp):
    ethr = min(xs + (x - xs) / 2.3, max(xs + 0.18, x - 1))
    k0 = f + 1
    while chi(k0 - 0.5, cp) < ethr:
        k0 += 1
    return sum(phi_dd_sup(x, k, cp) for k in range(f + 1, k0)) / 24, k0


for cp in (1e4, 1e5):
    lam = (ktip * cp) ** (-2 / 3)
    # (e) site map
    aa = np.array([1.0, 2.0, 5.5, 40.0, 300.0])
    err = np.max(np.abs(cp * Nfun(chi(aa, cp)) - (aa - 0.25)))
    check("(e) c'=%g: |c' N(chi_a) - (a - 1/4)| <= 1e-6 on test sites (max %.1e)" % (cp, err), err < 1e-6)
    K = 3000
    ks = np.arange(1, K + 1)
    ch, ch1 = chi(ks, cp), chi(ks + 1, cp)
    gam = np.cos(np.pi * eta0 * (ch1 - ch))
    for f in (1, 2, 4):
        # (a)
        CJ = 0.5 * np.sqrt((f + 0.75) / (f - 0.25))
        jmax, jmin = -1.0, 1.0
        a_grid = np.linspace(f, f + 0.5, 1501)
        for x in chi(np.linspace(f + 1, f + 40, 200), cp):
            ph = fx(x, chi(a_grid, cp))
            J = ph[0] - 2 * np.trapezoid(ph, a_grid)
            jmax, jmin = max(jmax, J), min(jmin, J)
        check("(a) c'=%g f=%d: 0 <= J_end <= C_J(f) = %.4f (sampled range [%.4f, %.4f])" % (cp, f, CJ, jmin, jmax), jmin >= -1e-9 and jmax <= CJ)
        # (b)
        dmax, dmin = 0.0, 1.0
        for n in list(range(f, 40)) + [100, 300, 1000]:
            for u in (0.02, 0.2, 0.5, 0.8, 0.98):
                x = float(chi(n + u, cp))
                sel = (ks >= f + 1) & (ks != n) & (ks != n + 1)
                tot = 0.0
                for sgn in (1, -1):
                    A = np.cosh(np.pi * (ch[sel] - sgn * x))
                    g = gam[sel]
                    tot += np.sum(np.log((A - g) * (A + 1) / ((A + g) * (A - 1))))
                dmax, dmin = max(dmax, tot / eta0 ** 2), min(dmin, tot / eta0 ** 2)
        check("(b) c'=%g f=%d: 0 <= sum log(q/T^2)/eta0^2 <= 17.8 (sampled range [%.3f, %.3f])" % (cp, f, dmin, dmax), dmin >= -1e-9 and dmax <= 17.8)
        # (c), (d)
        n0 = max(6, f + 2)
        worst_ratio, worst_eL, c_ok = 0.0, 0.0, True
        for n in range(n0, 120):
            for u in (0.0, 0.3, 0.6, 0.95):
                x = float(chi(n + u, cp))
                eL, k0 = eL_k0(x, f, cp)
                if k0 > n - 1:
                    c_ok = False
                if k0 >= f + 2 and not (x - float(chi(k0 - 0.5, cp)) >= (5 / 23) * (x - xs)):
                    c_ok = False
                if x - xs <= 1:
                    sg = (x - xs) / lam
                    bound = (18.7 * sg ** -1.5 + 4.1 / sg + 8.3 / sg ** 2) / 24
                    worst_ratio = max(worst_ratio, eL / bound)
                worst_eL = max(worst_eL, eL)
        check("(c) c'=%g f=%d: k_0 <= n-1 and x - chi_a >= (5/23)(x - xi*) on all sampled cells n = %d..119" % (cp, f, n0), c_ok)
        check("(d) c'=%g f=%d: e_L <= main terms of (E-eL-explicit) (max e_L/bound = %.3f) and e_L <= 0.25 (max e_L = %.5f)" % (cp, f, worst_ratio, worst_eL),
              worst_ratio <= 1.0 and worst_eL <= 0.25)

print("ALL CHECKS PASS" if ok else "CHECK FAILED")
raise SystemExit(0 if ok else 1)
