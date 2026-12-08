"""Regressions for spinning_calibration.tex C1-C3.

Checks finite-c symmetrized adjoint ratios (including the axis limit), the
calibrated contact, analytic derivative formulas, and the geometric weighted
inverse bound. Finite sampling supplements the analytic proofs in the note.
It also samples the R_1/R_2 split of the adjoint used in spinning_s4.tex,
Lemma 2.4, and the joint adjoint coercivity of the superseded route.
"""

import numpy as np

XI = np.arcsinh(1.0) / np.pi
SIGMA = 1 / 20
S = XI**2
ALPHA = -2*XI/(1+S) + 4/np.sinh(XI) - 8*np.pi/np.expm1(4*np.pi*XI)


def phi(x):
    x = np.asarray(x)
    safe = np.where(x == 0, 1., x)
    return np.where(x == 0, 0., np.tanh(x/2)**2 / (-np.expm1(-4*np.pi*safe)))


def phi_c(x, cp):
    gamma = np.sqrt(1 - 24/cp)
    safe = np.where(x == 0, 1., x)
    F = (-np.expm1(-np.pi*cp*(1+gamma)*safe/3)) * (-np.expm1(-8*np.pi*safe/(1+gamma)))
    return np.where(x == 0, 3/(32*np.pi**2*cp), np.tanh(x/2)**2/F)


def prefactor(x):
    return (1+S)/(1+x*x) * np.exp(-ALPHA*(x*x-S)/(2*XI) - (x*x-S)**2)


def ratio(xi, d, cp):
    pair = phi_c(xi+d, cp) * phi_c(xi-d, cp) / phi(XI)**2
    first = prefactor(xi) * np.exp(-(d/SIGMA)**2)
    second = prefactor(d) * np.exp(-(xi/SIGMA)**2 - cp*2*np.pi*(xi-d)/3)
    return pair * (first + second)


# The derivative proof uses sinh(k*x) >= k*sinh(x), not a fitted grid constant.
x = np.geomspace(1e-5, 5, 2000)
log_first = 2/np.sinh(x) - 4*np.pi/np.expm1(4*np.pi*x)
log_second = -2*np.cosh(x)/np.sinh(x)**2 + 4*np.pi**2/np.sinh(2*np.pi*x)**2
assert np.all(log_first > 0) and np.all(log_second < 0)
A_second = 1/(1+x*x)**2 + log_second/(2*x*x) - log_first/(2*x**3)
assert np.all(A_second <= 1)
print(f"Calibration: alpha_1={ALPHA:.12f}, Lambda_0=1, sigma=1/20")
print("PASS derivative/concavity regressions used by the global Taylor bound")

# Sample the canonical chamber with extra points at the edge and axes.
xi = np.unique(np.r_[np.linspace(0, 1.5, 401), XI + np.linspace(-0.02, 0.02, 101)])
d = xi[:, None] * np.linspace(0, 1, 161)[None, :]
xx = np.broadcast_to(xi[:, None], d.shape)
lim_bound = np.exp(-0.5*(xx*xx-S)**2 - (d/SIGMA)**2)
for c in [40, 128, 512, 2048, 8192]:
    cp = c-1
    R = ratio(xx, d, cp)
    scaled_excess = np.max((R-lim_bound)*cp)
    assert np.all(R >= 0) and scaled_excess < 10
    edge = float(ratio(np.array(XI), np.array(0.), cp))
    assert cp*abs(edge-1) < 10
    step = 1e-5
    slope = (ratio(np.array(XI+step), np.array(0.), cp)-ratio(np.array(XI-step), np.array(0.), cp))/(2*step)
    assert abs(slope)*cp < 100
    print(f"c={c}: max c'*(R-bound)={scaled_excess:.8f}; edge R={edge:.10f}; c'*edge slope={float(cp*slope):.7f}")

# Additional joint-tip coercivity regression (superseded route: joint-tip adjoint coercivity).
# C1 bounds the exact ratio R <= exp(-E) + C/c', where
# E=(xi^2-XI^2)^2/2 + d^2/SIGMA^2. This grid checks a *weaker*
# explicit consequence; the elementary exp inequality proves the theorem.
gap = np.minimum((xx-XI)**2, 1) + np.minimum(d*d, 1)
for cp in [39, 127, 511, 2047, 8191]:
    R = ratio(xx, d, cp)
    assert np.min(1-R+11/cp-0.01*gap) > -1e-11
print("PASS sampled joint longitudinal/transverse adjoint coercivity")
print("Sampling is diagnostic: the analytic proof uses C1 and 1-exp(-u).")

# Mass-only two-shell obstruction (closed route, a research note).
# These weighted Dirac measures obey D4 symmetry, vacuum >= 0, and gap
# sign placement, but are NOT Fourier-odd entire functionals.
def ratio_parts(xi, d, cp):
    pair = phi_c(xi+d, cp) * phi_c(xi-d, cp) / phi(XI)**2
    first = pair * prefactor(xi) * np.exp(-(d/SIGMA)**2)
    second = pair * prefactor(d) * np.exp(-(xi/SIGMA)**2 - cp*2*np.pi*(xi-d)/3)
    return float(first), float(second)

previous = None
for cp in [1e4, 1e5, 1e6, 1e7]:
    eps = cp**(-2/3)
    b = XI - .1*eps
    dplus = np.sqrt(4*.1*XI*eps)
    assert b*b < XI*XI and b*b+dplus*dplus > XI*XI
    m0, q0 = ratio_parts(b, 0., cp)
    m1, q1 = ratio_parts(b, dplus, cp)
    # Pushforward scalar TV is bounded by the signed main-atom
    # difference plus the two exponentially small swap atoms.
    tv_bound = .5 * (abs(m1-m0) + q0 + q1)
    assert tv_bound < 30*eps, (cp, tv_bound/eps)
    if previous is not None:
        assert tv_bound < previous
    previous = tv_bound
    if cp >= 1e6:
        logphi_second = (-2*np.cosh(XI)/np.sinh(XI)**2
                         + 4*np.pi**2/np.sinh(2*np.pi*XI)**2)
        kappa_perp = SIGMA**(-2) - logphi_second
        limit = .5 * 4 * .1 * XI * kappa_perp
        assert abs(tv_bound/eps - limit) < 0.2, (cp, tv_bound/eps, limit)
    print("PASS mass-only two-shell countermodel: n=",int(cp),
          "TV upper bound=",tv_bound,"TV/eps=",tv_bound/eps)
print("Mass-only cancellation is not an S4 counterexample: Fourier oddness absent.")

# Rationalized lambda-1 avoids cancellation for large c.
r = XI/2
for cp in [39., 127., 511., 8191., 1e8]:
    gamma = np.sqrt(1-24/cp)
    lam_minus_one = (24/cp)/(gamma*(1+gamma))
    assert cp*lam_minus_one >= 12
    for m in [1, 2, 7, 20]:
        power_diff = np.expm1(m*np.log1p(lam_minus_one))
        exponent = np.pi*cp*r*power_diff/3
        assert exponent >= 4*np.pi*r*m - 1e-12
print("PASS weighted telescoping geometric bound, uniform in c away from the axes")
print("Non-vanishing of the projected Airy limit is not checked or assumed.")
