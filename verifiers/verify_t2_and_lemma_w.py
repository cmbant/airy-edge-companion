#!/usr/bin/env python3
"""Numerical sanity checks for:
  1. Generalized Lemma W + Lemma ID at f = 1, 2, 3 (on both lobe and band);
  2. Theorem T2 window limit and absolute deep-lobe bound (T2-left) with lobe-side zero p > 0;
  3. Lemma K5 elementary j=1 overshoot at f = 1, 2, 3.

Evaluated in log-space to avoid float64 overflow of exp(c' L(x)).
Numerical evidence only: all results are proved analytically in comb_estimates.tex and upper_transfer.tex.
"""
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.special import airy, ai_zeros

pi = np.pi
XS = np.arcsinh(1) / pi
KT = 4 * 2 ** 0.75 / (9 * np.sqrt(pi))
KAP = (3 * pi / 2) ** (2 / 3)
CSTAR = 4 * pi * np.sqrt(KAP)
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def rho(y):
    y = np.asarray(y, float)
    return np.where(y > XS, 4 / (3 * pi) * np.arccosh(np.maximum(np.sinh(pi * y), 1.0)), 0.0)


rg = np.concatenate([[0], np.geomspace(1e-12, 10, 300000)])
yg = XS + rg
Ng = 0.5 * cumulative_trapezoid(rho(yg), yg, initial=0)
invN = interp1d(Ng, yg, kind="cubic")

a_zeros = ai_zeros(400)[0]  # negative Airy zeros a_1, a_2, ...


def U_lobe(x):
    dfc = -4 / 3 * quad(lambda s: pi / 2 - np.arcsin(np.sinh(pi * s)), x, XS, limit=200)[0]
    return -2 * pi * x / 3 + dfc


def eval_logB_ref(x, chi, ell, f, eta0=0.25):
    """Return (sign, log|B^{(f)}(x)|) using sites up to chi_k > x + 8."""
    Kc = int(np.searchsorted(chi, x + 8.0))
    Tf = np.tanh(pi * (x - chi[f - 1]) / 2) * np.tanh(pi * (x + chi[f - 1]) / 2)
    sgn = 1.0 if Tf >= 0 else -1.0
    logB = np.log(abs(Tf))
    ck = chi[f:Kc]
    ek = eta0 * ell[f:Kc]
    S2 = np.sin(pi * ek / 2) ** 2
    zm, zp = pi * (ck - x) / 2, pi * (ck + x) / 2
    logq = np.log((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) + np.log((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
    return sgn, logB + float(np.sum(logq))


def eval_W_ref(u, f, eta0=0.25, K=350):
    """Evaluate W^{(f)}(u) for the reference comb (u_k = -KAP * Phi_k)."""
    k = np.arange(1, K + 1)
    Phi = (k - 0.25) ** (2 / 3)
    uk = -KAP * Phi
    ek = KAP * eta0 * (np.append(np.diff(Phi), (K + 0.75) ** (2 / 3) - Phi[-1]))
    ai = airy(u)[0]
    num = -ai * ai * (u - uk[f - 1])
    den_f = np.prod((u - a_zeros[:f]) ** 2)
    prod_tail = np.prod(((u - uk[f:]) ** 2 + ek[f:] ** 2) / ((u - a_zeros[f:K]) ** 2))
    return num / den_f * prod_tail


# ---------------- 1. Lemma W + ID at f = 1, 2, 3 ----------------
for f in (1, 2, 3):
    n1 = f - 0.25
    errs = []
    for cp in (800.0, 3200.0):
        lam = (KT * cp) ** (-2 / 3)
        Kmax = int(cp * Ng[-1]) - 5
        chi = invN((np.arange(1, Kmax + 1) - 0.25) / cp)
        ell = np.diff(chi)
        logKtilde = -2 * np.log(np.cosh(pi * XS / 2)) + 2 * n1 * np.log(2 * np.sqrt(2) / (pi * lam))
        Cf = CSTAR * (KAP ** (2 * (f - 1)))
        rel_errs = []
        for sigma in (-0.8, 0.2, 1.5, 2.8):
            x = XS + lam * sigma
            sgn, logB = eval_logB_ref(x, chi, ell, f)
            log_h0_eL = logB - 2 * np.log(np.cosh(pi * x / 2)) + cp * 2 * pi * x / 3
            lhs = sgn * np.exp(log_h0_eL - logKtilde)
            rhs = Cf * KAP * eval_W_ref(-KAP * sigma, f)
            rel_errs.append(abs(lhs - rhs) / max(abs(rhs), 1e-6))
        errs.append(max(rel_errs))
    # Expect error to scale like O(n_1 * lam) = O(cp^{-2/3}), so 4^{-2/3} ~ 0.397
    check(errs[1] < 0.55 * errs[0] and errs[1] < 0.10 * f,
          f"Lemma W + ID at f={f}: max rel err c'=800 -> {errs[0]:.4f}, c'=3200 -> {errs[1]:.4f} (ratio {errs[1]/errs[0]:.3f})")

# ---------------- 2. Theorem T2 with lobe-side zero p = +0.5 > 0, q = -3.2 < 0 ----------------
p_val, q_val = 0.5, -3.2
u3_val, e3_val = -5.5, 0.25
errs_t2 = []
max_lobe_ratio = 0.0
for cp in (800.0, 3200.0):
    lam = (KT * cp) ** (-2 / 3)
    Kmax = int(cp * Ng[-1]) - 5
    chi = invN((np.arange(1, Kmax + 1) - 0.25) / cp)
    ell = np.diff(chi)
    chi_p = XS - lam * p_val / KAP
    chi_q = XS - lam * q_val / KAP
    chi_3 = XS - lam * u3_val / KAP
    eps_3 = lam * e3_val / KAP

    def eval_logB2(x):
        sgn2, logBref2 = eval_logB_ref(x, chi, ell, f=2)
        Tq = np.tanh(pi * (x - chi_q) / 2) * np.tanh(pi * (x + chi_q) / 2)
        T2 = np.tanh(pi * (x - chi[1]) / 2) * np.tanh(pi * (x + chi[1]) / 2)
        Tp = np.tanh(pi * (x - chi_p) / 2) * np.tanh(pi * (x + chi_p) / 2)
        sgn = sgn2 * np.sign(Tq / T2) * np.sign(Tp)
        def log_pair_q(c, e):
            S2 = np.sin(pi * e / 2) ** 2
            zm, zp = pi * (c - x) / 2, pi * (c + x) / 2
            return np.log((np.sinh(zm) ** 2 + S2) / (np.cosh(zm) ** 2 - S2)) + np.log((np.sinh(zp) ** 2 + S2) / (np.cosh(zp) ** 2 - S2))
        logB2 = logBref2 + np.log(abs(Tp)) + np.log(abs(Tq)) - np.log(abs(T2)) + log_pair_q(chi_3, eps_3) - log_pair_q(chi[2], 0.25 * ell[2])
        return sgn, logB2

    def eval_W2(u, K=350):
        k = np.arange(1, K + 1)
        Phi = (k - 0.25) ** (2 / 3)
        uk = -KAP * Phi
        ek = KAP * 0.25 * np.append(np.diff(Phi), (K + 0.75) ** (2 / 3) - Phi[-1])
        uk[2] = u3_val
        ek[2] = e3_val
        ai = airy(u)[0]
        pref = ai * ai * (u - p_val) * (u - q_val) / (((u - a_zeros[0]) ** 2) * ((u - a_zeros[1]) ** 2))
        tail = np.prod(((u - uk[2:]) ** 2 + ek[2:] ** 2) / ((u - a_zeros[2:K]) ** 2))
        return pref * tail

    logK2tilde = -2 * np.log(np.cosh(pi * XS / 2)) + 2.5 * np.log(2 * np.sqrt(2) / (pi * lam))
    rel_errs = []
    for sigma in (-0.6, 0.2, 1.5, 2.5):
        x = XS + lam * sigma
        sgn, logB2 = eval_logB2(x)
        log_h2_eL = logB2 - 2 * np.log(np.cosh(pi * x / 2)) + cp * 2 * pi * x / 3
        lhs = sgn * np.exp(log_h2_eL - logK2tilde)
        rhs = CSTAR * (KAP ** 2) * eval_W2(-KAP * sigma)
        rel_errs.append(abs(lhs - rhs) / max(abs(rhs), 1e-6))
    errs_t2.append(max(rel_errs))

    # Check (T2-left): |B_2(x)| e^{c'L(x)} <= C * d^{-5/2} e^{c'(U+L)(x)} for d = XS - x >= 2*lam
    for d in (2 * lam, 5 * lam, 0.05, 0.15, 0.25):
        x = XS - d
        if x < 0:
            continue
        _, logB2 = eval_logB2(x)
        log_ratio = logB2 + cp * 2 * pi * x / 3 - (-2.5 * np.log(d) + cp * (U_lobe(x) + 2 * pi * x / 3))
        max_lobe_ratio = max(max_lobe_ratio, float(np.exp(log_ratio)))

check(errs_t2[1] < 0.5 * errs_t2[0] and errs_t2[1] < 0.10,
      f"Theorem T2 (p=+0.5>0) window limit: c'=800 -> {errs_t2[0]:.4f}, c'=3200 -> {errs_t2[1]:.4f} (ratio {errs_t2[1]/errs_t2[0]:.3f})")
check(max_lobe_ratio < 5.0,
      f"Theorem T2 (T2-left) lobe bound |B_2|e^{{c'L}} / (d^{{-5/2}} e^{{c'(U+L)}}) bounded (max {max_lobe_ratio:.4f})")

# ---------------- 3. Lemma K5 j=1 overshoot at f = 1, 2, 3 ----------------
cp = 1200.0
lam = (KT * cp) ** (-2 / 3)
Kmax = int(cp * Ng[-1]) - 5
chi = invN((np.arange(1, Kmax + 1) - 0.25) / cp)
ell = np.diff(chi)
for f in (1, 2, 3):
    n1 = f - 0.25
    min_ov = 1e9
    for n in (f + 4, f + 10, f + 30):
        for u in (0.0, 0.25, 0.5, 0.75):
            x = chi[n - 1] + u * ell[n - 1]
            _, logB = eval_logB_ref(x, chi, ell, f, eta0=0.25)
            log_ratio = logB + cp * 2 * pi * x / 3 - 2 * n1 * np.log(2 / (pi * (x - XS)))
            min_ov = min(min_ov, float(np.exp(log_ratio)))
    check(min_ov > 0.1, f"Lemma K5 j=1 overshoot at f={f}: min |B|e^{{c'L}} / (2/(pi(x-xi*)))^{{2n_1}} = {min_ov:.4f}")

print("ALL PASS" if not FAIL else f"FAILURES: {len(FAIL)}")
raise SystemExit(1 if FAIL else 0)
