#!/usr/bin/env python3
"""Kernel-level check of the two-term strip-edge expansion in Lemma ctu.4(2) (constant_term_universality.tex).

What is checked (mpmath, 40 digits; numerical evidence, not a proof):
  the pointwise quotient  R(x,v) := k(x,v) / V(t(x)),   k(x,v) := -2*pi*(x/b)^p J_p(k_x b),
  with b = v + i/2, k_x = (4 pi/3) c x, t = c x^2/3, a = c/12, V = sum_r c_r K_{a-r},
  K_alpha(t) = (t/alpha)^{p/2} I_p(4 pi sqrt(alpha t)),  Q(q) = sum_r c_r q^r evaluated at q = e^{-4 pi x},
  against the lemma's integrand factor
  F(x,v) := -(sqrt2 pi/sqrt b)(i/(2b))^p e^{-i(k_x v - pi/4)} / Q(e^{-4 pi x}) [1 - a2/c - 3i(4p^2-1)/(32 pi c x b)],
  a2 = -3(4p^2-1)/(16 pi x) + (1/Q) sum_r c_r (6w-3-12 pi r x) r e^{-4 pi r x},  w = p+1.
  Since G(v+i/2) = int g V R dt up to the J_p -> H^(2)_p/2 error e^{-c L(x)}, this is exactly the
  x-dependent content of the lemma; the integration against g V dt and the x <= xi_*/2 part are
  analytic (part (1)) and are not tested here.  Here e^{-cL} is compared separately (term 'tail').
Asserts: for p = 0..3, c in {200, 800}, Q in {(1-q)^2, (1-q^{1/2})^2, (1-q)^4(1-q^2)^2}, several (x, v):
  |R/F - 1| <= C c^{-2} (C = 100), the error drops by a factor >= 8 from c=200 to 800 (quadratic decay), and the
  superseded forms (overall sign +; Hankel-term sign +; a2 sign +) give relative error 2, and errors >= c/50 times the
  corrected one with c*err bounded below (first-order decay only).
"""
import mpmath as mp

mp.mp.dps = 40
PI = mp.pi


def poly_mul(A, B):
    out = {}
    for r1, c1 in A.items():
        for r2, c2 in B.items():
            out[r1 + r2] = out.get(r1 + r2, 0) + c1 * c2
    return out


def poly_pow(A, n):
    out = {mp.mpf(0): 1}
    for _ in range(n):
        out = poly_mul(out, A)
    return out


def factor(mu, n):  # (1 - q^mu)^n
    return poly_pow({mp.mpf(0): 1, mp.mpf(mu): -1}, n)


QS = {
    "(1-q)^2": factor(1, 2),
    "(1-q^1/2)^2": factor(mp.mpf(1) / 2, 2),
    "(1-q)^4(1-q^2)^2": poly_mul(factor(1, 4), factor(2, 2)),
}


def evaluate(p, c, Qc, x, v):
    c = mp.mpf(c)
    x = mp.mpf(x)
    v = mp.mpf(v)
    w = p + 1
    a = c / 12
    t = c * x**2 / 3
    b = mp.mpc(v, mp.mpf(1) / 2)
    kx = 4 * PI * c * x / 3
    V = sum(cr * (t / (a - r)) ** (mp.mpf(p) / 2) * mp.besseli(p, 4 * PI * mp.sqrt((a - r) * t)) for r, cr in Qc.items())
    k = -2 * PI * (x / b) ** p * mp.besselj(p, kx * b)
    R = k / V
    q = mp.e ** (-4 * PI * x)
    Qv = sum(cr * q**r for r, cr in Qc.items())
    a2 = -3 * (4 * p**2 - 1) / (16 * PI * x) + sum(
        cr * (6 * w - 3 - 12 * PI * r * x) * r * q**r for r, cr in Qc.items()
    ) / Qv
    han = 3j * (4 * p**2 - 1) / (32 * PI * c * x * b)
    pref = (mp.sqrt(2) * PI / mp.sqrt(b)) * (1j / (2 * b)) ** p * mp.expj(-(kx * v - PI / 4)) / Qv

    def F(sgn, hs, as_):
        return sgn * pref * (1 - as_ * a2 / c - hs * han)

    # J_p = (H1 + H2)/2: the H^(1) part is the e^{-cL} tail relative to H^(2); report it for the record
    tail = abs(mp.besselj(p, kx * b) * 2 - mp.hankel2(p, kx * b)) / abs(mp.hankel2(p, kx * b))
    err = lambda f: abs(R / f - 1)
    return err(F(-1, 1, 1)), err(F(+1, 1, 1)), err(F(-1, -1, 1)), err(F(-1, 1, -1)), tail, abs(a2)


def main():
    pts = [(0.3, 0.0), (0.3, 3.0), (0.6, 0.5), (1.0, 0.0), (1.0, 5.0), (2.0, 1.0)]
    worst = 0
    n = 0
    for qn, Qc in QS.items():
        for p in range(4):
            e200, e800 = [], []
            for x, v in pts:
                r2 = evaluate(p, 200, Qc, x, v)
                r8 = evaluate(p, 800, Qc, x, v)
                for c, r in ((200, r2), (800, r8)):
                    new, old_sign, old_han, old_a2, tail, a2abs = r
                    assert new * c**2 <= 100, (qn, p, c, x, v, new)
                    worst = max(worst, float(new * c**2))
                    assert abs(old_sign - 2) < 1e-2, (qn, p, c, x, v, old_sign)
                    assert tail < mp.mpf(10) ** (-20), tail
                    assert old_han >= (c / 50) * new, (qn, p, c, x, v, old_han, new)
                    # first-order size of the Hankel term: 2|3(4p^2-1)|/(32 pi c x |b|) at b = v + i/2
                    h1 = 2 * abs(3 * (4 * p**2 - 1)) / (32 * PI * c * x * abs(mp.mpc(v, 0.5)))
                    assert 0.8 * h1 <= old_han <= 1.2 * h1, (qn, p, c, x, v, old_han, h1)
                    if a2abs > 1e-3:
                        assert old_a2 >= (c / 50) * new and old_a2 * c >= 0.5 * float(a2abs), (qn, p, c, x, v)
                e200.append(r2[0])
                e800.append(r8[0])
                n += 1
            ratios = [float(a / b) for a, b in zip(e200, e800) if b > 0]
            assert min(ratios) >= 8, (qn, p, ratios)
            print(f"Q={qn:18s} p={p}: max err*c^2 over grid = "
                  f"{max(float(e * 200**2) for e in e200):.3f} (c=200), {max(float(e * 800**2) for e in e800):.3f} (c=800); "
                  f"min error ratio 200->800 = {min(ratios):.1f}")
    print(f"PASS: {n} grid points; worst c^2 * relative error of the corrected two-term formula = {worst:.3f} <= 100;"
          " old overall sign: relative error 2; old Hankel / a2 signs: error >= c/50 times the corrected one, first order in 1/c.")


if __name__ == "__main__":
    main()
