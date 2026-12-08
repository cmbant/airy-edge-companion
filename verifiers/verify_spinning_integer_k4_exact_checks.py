#!/usr/bin/env python3
"""Exact-rational (Fraction + SymPy identities) proofs of Lemma K.4 Check 1 (K29) and Check 6a.

Zero Arb, zero floating-point proof steps. Replaces two Arb inputs of
certify_spinning_integer_exact_slope.py (which stays as an independent cross-check):

  Check 1 (K29):  f(D) := 12 C_1^orig(b_t(kappa_*, D), D) has f'' < -117.6 on [0, 0.004]
                  (SymPy-verified derivative formulas, 448+240 one-dimensional s-bins + analytic tails; no D-bins),
                  hence f(D) - d_0 D <= -58.8 D^2 (f(0) = 0 because sinh(pi xi_*) = 1).
  Check 6a:       12 C_1^orig(b_t(kappa, D), D) < 0 on [0.072, kappa/2), kappa in [kappa_* - 1e-4, kappa_*]:
                  (F23) for b_t <= 0.08; d/dD < -0.5 on b_t >= 0.08 (24 D-bins); one point bound at
                  Delta = 0.072 valid for every kappa in the range (sinh from kappa_* - 1e-4, log term at
                  kappa_*), so no reduction of kappa to kappa_* (Lemma F.3(1)) is used.

Proofs: paper/spinning_integer_exact_slope.tex, Lemma K.4a (exact-rational proofs of Check 1 and Check 6a).
"""
import math
from fractions import Fraction
import sympy as sp

PI_LO = Fraction(3141592653589793, 10 ** 15)
PI_HI = Fraction(3141592653589794, 10 ** 15)
HALF = Fraction(1, 2)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"CHECK FAILED: {msg}")


def round_iv(lo, hi, scale: int = 10 ** 15):
    """Outward rational rounding (denominators <= scale), self-certified."""
    r_lo = Fraction((lo.numerator * scale) // lo.denominator, scale)
    r_hi = Fraction(-((-hi.numerator * scale) // hi.denominator), scale)
    check(r_lo <= lo and hi <= r_hi, "round_iv outward")
    return r_lo, r_hi


def _hull(ps):
    return round_iv(min(ps), max(ps))


def iv_sub(a, b):
    return round_iv(a[0] - b[1], a[1] - b[0])


def iv_mul(a, b):
    return _hull([x * y for x in a for y in b])


def iv_div_pos(a, b):
    check(b[0] > 0, "iv_div_pos denominator")
    return _hull([x / y for x in a for y in b])


def _certify_pi() -> None:
    """PI_LO < pi < PI_HI from Machin: pi/4 = 4 atan(1/5) - atan(1/239), alternating-series tails."""
    def atan_inv(m, n):
        x = Fraction(1, m)
        lo = sum((-1) ** k * x ** (2 * k + 1) / (2 * k + 1) for k in range(2 * n))
        return lo, lo + x ** (4 * n + 1) / (4 * n + 1)
    a5, a239 = atan_inv(5, 14), atan_inv(239, 5)
    check(PI_LO < 4 * (4 * a5[0] - a239[1]) and 4 * (4 * a5[1] - a239[0]) < PI_HI, "Machin enclosure of pi")


def sqrt_iv(q: Fraction, digits: int = 15):
    check(q >= 0, "sqrt_iv negative input")
    scale = 10 ** digits
    r = math.isqrt((q.numerator * scale ** 2) // q.denominator)
    lo, hi = Fraction(r, scale), Fraction(r + 1, scale)
    check(lo * lo <= q <= hi * hi, "sqrt_iv")
    return lo, hi


def exp_iv(x: Fraction):
    """exp(x) enclosure: halve to |y| <= 1/2, degree-14 Taylor + geometric remainder, square back."""
    k, y = 0, x
    while abs(y) > HALF:
        y, k = y / 2, k + 1
    s = term = Fraction(1)
    for j in range(1, 15):
        term = term * y / j
        s += term
    rem = abs(y) ** 15 / (math.factorial(15) * (1 - abs(y) / 16))
    lo, hi = round_iv(s - rem, s + rem)
    check(lo > 0, "exp_iv positivity")
    for _ in range(k):
        lo, hi = round_iv(lo * lo, hi * hi)
    return lo, hi


def sinh_cosh_iv(x: Fraction):
    check(x >= 0, "sinh_cosh_iv nonneg")
    elo, ehi = exp_iv(x)
    il, ih = 1 / ehi, 1 / elo
    sh_lo, sh_hi = round_iv((elo - ih) / 2, (ehi - il) / 2)
    ch_lo, ch_hi = round_iv((elo + il) / 2, (ehi + ih) / 2)
    check(0 <= sh_lo <= sh_hi and 1 <= ch_lo <= ch_hi, "sinh_cosh_iv")
    return sh_lo, sh_hi, ch_lo, ch_hi


def _series_log(t):
    """2 atanh(t) enclosure for 0 <= t <= 1/5 (truncation after 9 terms, geometric tail)."""
    s = 2 * sum(t ** (2 * j + 1) / (2 * j + 1) for j in range(9))
    return s, s + 2 * t ** 19 / (19 * (1 - t * t))


# log 2 = 2 atanh(1/3): 18 terms plus geometric tail
_s = 2 * sum(Fraction(1, 3) ** (2 * k + 1) / (2 * k + 1) for k in range(18))
LOG2_LO, LOG2_HI = round_iv(_s, _s + 2 * Fraction(1, 3) ** 37 / (37 * (1 - Fraction(1, 9))))


def log_iv(x: Fraction):
    check(x > 0, "log_iv positive input")
    k, m = 0, x
    while m > Fraction(3, 2):
        m, k = m / 2, k + 1
    while m < Fraction(3, 4):
        m, k = m * 2, k - 1
    neg = m < 1
    if neg:
        m = 1 / m
    t = (m - 1) / (m + 1)
    check(0 <= t <= Fraction(1, 5), "log_iv reduced range")
    mlo, mhi = round_iv(*_series_log(t))
    if neg:
        mlo, mhi = -mhi, -mlo
    if k >= 0:
        return round_iv(k * LOG2_LO + mlo, k * LOG2_HI + mhi)
    return round_iv(k * LOG2_HI + mlo, k * LOG2_LO + mhi)


def asinh_iv(x: Fraction):
    check(x >= 0, "asinh_iv nonneg")
    return round_iv(log_iv(x + sqrt_iv(x * x + 1)[0])[0], log_iv(x + sqrt_iv(x * x + 1)[1])[1])


def consts_iv():
    as1_lo, as1_hi = asinh_iv(Fraction(1))
    xi_lo, xi_hi = as1_lo / PI_HI, as1_hi / PI_LO
    ks_lo, ks_hi = 4 * xi_lo * xi_lo, 4 * xi_hi * xi_hi
    return xi_lo, xi_hi, ks_lo, ks_hi, ks_lo - Fraction(1, 10000)


def coth_iv(x):
    """Enclosure (lo, hi) of coth(x) for an exact rational x > 0."""
    sh_lo, sh_hi, ch_lo, ch_hi = sinh_cosh_iv(x)
    return ch_lo / sh_hi, ch_hi / sh_lo


def xs_lo(sh_b_lo, s):
    """Lower bound of x(s; b_t) = asinh(sinh(pi b_t) cosh s)/pi, given sinh(pi b_t) >= sh_b_lo."""
    return asinh_iv(sh_b_lo * sinh_cosh_iv(s)[2])[0] / PI_HI


def check_6a() -> None:
    print("[Check 6a: plain large-Delta tip slope]", flush=True)
    _, _, ks_lo, ks_hi, kl_lo = consts_iv()
    b_cut, d_lo, s0 = Fraction(8, 100), Fraction(72, 1000), Fraction(3, 2)
    # (F23) on b_t <= 0.08:  12 C_1 <= (8/pi) log sinh(pi b_t) + 8 sqrt(D),  D < kappa_*/2
    f23 = (8 / PI_HI) * log_iv(sinh_cosh_iv(PI_HI * b_cut)[1])[1] + 8 * sqrt_iv(ks_hi / 2)[1]
    check(f23 < Fraction(-30, 100), f"F23 {float(f23)}")
    d_hi = (ks_hi - 4 * b_cut * b_cut) / 2
    coth_s0, coth_1 = coth_iv(s0)[1], coth_iv(Fraction(1))[1]
    s3 = sqrt_iv(Fraction(3))[0]
    worst, nb = Fraction(-100), 24
    for j in range(nb):
        da, db = d_lo + (d_hi - d_lo) * j / nb, d_lo + (d_hi - d_lo) * (j + 1) / nb
        bt_lo = max(b_cut, sqrt_iv(max(Fraction(0), (kl_lo - 2 * db) / 4))[0])
        bt_hi = sqrt_iv((ks_hi - 2 * da) / 4)[1]
        sh_blo = sinh_cosh_iv(PI_LO * bt_lo)[0]
        coth_bt = coth_iv(PI_HI * bt_hi)[0]  # coth(pi b)/b decreasing: its box minimum is at bt_hi
        x1, xm, x0 = xs_lo(sh_blo, Fraction(1)), xs_lo(sh_blo, s0 / 2), xs_lo(sh_blo, s0)
        # I = int Delta tanh(pi x)/(pi (x^2+D)^{3/2}) ds: [0,1] by min(D/(pi b^3), 2/(3 sqrt3)), [1,oo) by x-substitution
        I_ub = min(db / (PI_LO * bt_lo ** 3), Fraction(2) / (3 * s3)) + coth_1 * (1 - x1 / sqrt_iv(x1 * x1 + db)[1])
        check(I_ub < Fraction(3, 2), "I_ub < 1.5")
        peak = Fraction(2) / (3 * s3 * da)  # sup_x x/(x^2+D)^{3/2} = 2/(3 sqrt3 D)

        def bin_ub(xl):  # sup of x/(x^2+D)^{3/2} over x >= xl, D in [da, db] (monotone for xl^2 >= db/2)
            return min(peak, xl / sqrt_iv(xl * xl + da)[0] ** 3) if xl * xl >= db / 2 else peak

        j_tail = PI_HI * coth_iv(PI_LO * x0)[1] * coth_s0 / sqrt_iv(x0 * x0 + da)[0]
        deriv = -(4 * coth_bt / bt_hi) * (1 - I_ub / 2) + (4 / PI_LO) * (s0 / 2 * (bin_ub(bt_lo) + bin_ub(xm)) + j_tail)
        check(deriv < Fraction(-1, 2), f"d/dD bound failed on [{float(da)},{float(db)}]: {float(deriv)}")
        worst = max(worst, deriv)
    # single Delta = 0.072, ALL kappa in [kappa_* - 1e-4, kappa_*]: left-Riemann sum on [0, 7/2] + exact-substitution tail
    bt_hi = sqrt_iv((ks_hi - 2 * d_lo) / 4)[1]
    # Lower sinh(pi b_t) at the LOWER kappa end kl_lo = kappa_* - 1e-4 (not ks_lo), and the log term at the
    # upper kappa end ks_hi: the integrand decreases in b_t and the log term increases, so the bound below
    # holds for every kappa in [kappa_* - 1e-4, kappa_*] at Delta = 0.072, with no appeal to F.3(1).
    sh_blo = sinh_cosh_iv(PI_LO * sqrt_iv(max(Fraction(0), (kl_lo - 2 * d_lo) / 4))[0])[0]
    log_hi = log_iv(sinh_cosh_iv(PI_HI * bt_hi)[1])[1]
    s_top, n_r = Fraction(7, 2), 100
    I_pt = Fraction(0)
    for m in range(n_r):
        xm = xs_lo(sh_blo, s_top * m / n_r)
        I_pt += (s_top / n_r) * (1 - xm / sqrt_iv(xm * xm + d_lo)[1])
    x_end = xs_lo(sh_blo, s_top)
    I_pt += PI_HI * coth_iv(PI_LO * x_end)[1] * coth_iv(s_top)[1] * (sqrt_iv(x_end * x_end + d_lo)[1] - x_end)
    val = (16 / PI_HI) * log_hi + (8 / PI_LO) * I_pt
    check(val < Fraction(-5, 1000), f"point bound failed: {float(val)}")
    # Report explicitly verified outward decimal bounds, not nearest-rounded floats.
    check(f23 < Fraction("-0.3158") and worst < Fraction("-0.592")
          and val < Fraction("-0.0061"), "Check 6a reported bounds")
    print("  OK Check 6a: F23 < -0.3158, max d/dD < -0.592 < -0.5, "
          "12 C1_orig(kappa, 0.072) < -0.0061 < -0.005 for all kappa in range", flush=True)


def sym0(expr, msg):
    check(sp.simplify(expr) == 0, msg)


def check_k29() -> None:
    print("[Check 1 (K29): base curvature and uniform third derivative]", flush=True)
    b, D, x = sp.symbols("b D x", positive=True)
    p, q, r = sp.symbols("p q r", positive=True)
    R = sp.Rational
    gpp = -(sp.pi/(b*b*sp.sinh(sp.pi*b)**2) + sp.coth(sp.pi*b)/b**3)
    g3 = -(3*sp.pi/(4*b**4*sp.sinh(sp.pi*b)**2)
           + sp.pi**2*sp.cosh(sp.pi*b)/(2*b**3*sp.sinh(sp.pi*b)**3)
           + 3*sp.coth(sp.pi*b)/(4*b**5))
    sym0(-sp.diff(gpp,b)/(4*b)-g3, "g''' formula")
    phi = 1-x/sp.sqrt(x*x+D)
    # p=-dx/dD, q=-d²x/dD², r=-d³x/dD³ (positive).
    chain2 = sp.diff(phi,D,2)-2*p*sp.diff(phi,D,x)+p*p*sp.diff(phi,x,2)-q*sp.diff(phi,x)
    sym0(chain2.subs(D,0)-(2*x*p-R(3,4))/x**4, "base second derivative")
    chain3 = (sp.diff(phi,D,3)-3*p*sp.diff(phi,D,2,x)
              + 3*p*p*sp.diff(phi,D,x,2)-p**3*sp.diff(phi,x,3)
              - 3*q*sp.diff(phi,D,x)+3*p*q*sp.diff(phi,x,2)-r*sp.diff(phi,x))
    y, t = x*p, D/x**2
    P = R(15,8)-9*y+9*y*y
    combined = (x/(x*x+D)**R(7,2)*(P+t*(R(9,4)*y-R(27,2)*y*y))
                + 3*D*p**3*(4*x*x-D)/(x*x+D)**R(7,2)
                + 3*q*(2*x*x-D)/(2*(x*x+D)**R(5,2))
                + 9*D*p*q*x/(x*x+D)**R(5,2)+D*r/(x*x+D)**R(3,2))
    sym0(chain3-combined, "third derivative with cancellation")
    C,S,H = sp.symbols("C S H", positive=True)
    xb = H*C/sp.sqrt(1+S*S*C*C)
    xbb = -sp.pi*S*C*(C*C-1)/(1+S*S*C*C)**R(3,2)
    xbbb = -sp.pi**2*H*C*(C*C-1)*(1-2*S*S*C*C)/(1+S*S*C*C)**R(5,2)
    sym0((sp.diff(xb,H)*sp.pi*S+sp.diff(xb,S)*sp.pi*H-xbb).subs(H**2,1+S*S),
         "x_bb cancellation")
    sym0(sp.diff(xbb,S)*sp.pi*H-xbbb, "x_bbb")
    sym0(sp.diff(xb,C)-H/(1+S*S*C*C)**R(3,2), "x_b monotone in C")

    def grid(n1,n2):
        return ([Fraction(2*k,n1) for k in range(n1)]
                + [2+Fraction(7*k,n2) for k in range(n2+1)])

    def accum(a,ds,v):
        # Factor 8/pi, using the correct endpoint for the sign.
        return round_iv(Fraction(-10000),a+(8/PI_HI if v<=0 else 8/PI_LO)*ds*v)[1]

    b0lo,b0hi,_,_,_ = consts_iv()
    s2lo,s2hi = sqrt_iv(Fraction(2))
    S_c,Dmax = Fraction(9),Fraction("0.004")

    # 448 integration cells for f''(0), where sinh(pi*b)=1 exactly.
    gpp0 = -(PI_LO/b0hi**2+s2lo/b0hi**3)
    s_grid = grid(320,128)
    cs = [sinh_cosh_iv(s)[2:] for s in s_grid]
    integral_ub = Fraction(0)
    for k in range(len(s_grid)-1):
        C0,C1 = cs[k][0],cs[k+1][1]
        xl,xh = round_iv(asinh_iv(C0)[0]/PI_HI,asinh_iv(C1)[1]/PI_LO)
        xb_hi = s2hi*C1/sqrt_iv(1+C1*C1)[0]
        B = xh*xb_hi/(2*b0lo)-Fraction(3,4)
        v = min(B/(xh if B<=0 else xl)**4,
                xb_hi/(2*b0lo*xl**3)-Fraction(3,4)/xh**4)
        integral_ub = accum(integral_ub,s_grid[k+1]-s_grid[k],v)
    # For s>=9, s/pi <= x <= (s+1)/pi and xb<=sqrt(2).
    check(log_iv(1+s2hi)[1]<1, "asinh(1)<1")
    tail = (8/PI_LO*s2hi/(2*b0lo)*PI_HI**3/(2*S_c**2)
            - 8/PI_HI*Fraction(3,4)*PI_LO**4/(3*(S_c+1)**3))
    base = gpp0+integral_ub+tail
    check(base<Fraction("-119.92"), "base curvature")
    print("  OK K29 base: 448 cells; f''(0) < -119.92", flush=True)

    # Uniform third derivative on the whole D interval: 240 s-cells.
    # g''' is bounded above by its value at b0, where S=1,H=sqrt(2).
    g3_ub = -(3*PI_LO/(4*b0hi**4)+PI_LO**2*s2lo/(2*b0hi**3)
              +3*s2lo/(4*b0hi**5))
    bl,bh = sqrt_iv(b0lo*b0lo-Dmax/2)[0],b0hi
    sl,_,_,cl = sinh_cosh_iv(PI_LO*bl)
    # S<=1, 2*S²*C²>1, so x_bb<=0 and x_bbb>=0.
    check(2*sl*sl>1,"x_bbb nonnegative")
    s_grid = grid(160,80)
    cs = [sinh_cosh_iv(s)[2:] for s in s_grid]
    integral_ub = Fraction(0)

    def polynomial(y):
        return Fraction(15,8)-9*y+9*y*y

    for k in range(len(s_grid)-1):
        C0,C1 = cs[k][0],cs[k+1][1]
        xl,xh = round_iv(asinh_iv(sl*C0)[0]/PI_HI,asinh_iv(C1)[1]/PI_LO)
        # x_b decreases with b and increases with C.
        xb_lo = s2lo*C0/sqrt_iv(1+C0*C0)[1]
        xb_hi = cl*C1/sqrt_iv(1+(sl*C1)**2)[0]
        pl,ph = xb_lo/(4*bh),xb_hi/(4*bl)
        yl,yh = xl*pl,xh*ph
        check(yl>Fraction(1,6),"nonpositive t correction")
        check(6*xl*xl>Dmax,"decreasing x/(x²+D)^(7/2)")
        # Convex quadratic in y; keep the sign for the prefactor.
        B = max(polynomial(yl),polynomial(yh))
        A = xh*xh+Dmax
        t123 = B/xl**6 if B>=0 else B*xh/(A**3*sqrt_iv(A)[1])
        xbbabs = min(PI_HI*C1*(C1*C1-1)/sqrt_iv(1+(sl*C0)**2)[0]**3,
                     PI_HI/sl**2)
        qh = (xbbabs+xb_hi/bl)/(16*bl**2)
        # H/S^3 decreases in b; x_bbb <= 2*pi^2*H/S^3.
        rh = (2*PI_HI**2*cl/sl**3+3*xbbabs/bl+3*xb_hi/bl**2)/(64*bl**3)
        v = (t123+12*Dmax*ph**3/xl**5+3*qh/xl**3
             +9*Dmax*ph*qh/xl**4+Dmax*rh/xl**3)
        integral_ub = accum(integral_ub,s_grid[k+1]-s_grid[k],v)

    # Tail: x >= (s+log S)/pi. Drop the negative term in P and the
    # nonpositive t correction, and integrate the remaining inverse powers.
    xb_hi = cl/sl
    ph = xb_hi/(4*bl)
    xbbabs = PI_HI/sl**2
    qh = (xbbabs+xb_hi/bl)/(16*bl**2)
    rh = (2*PI_HI**2*cl/sl**3+3*xbbabs/bl+3*xb_hi/bl**2)/(64*bl**3)
    c = -log_iv(sl)[0]
    m = (S_c-c)/PI_HI
    check(m>0,"third-derivative tail start")
    tail = (8/PI_LO*PI_HI*(Fraction(15,8)/(5*m**5)+9*ph*ph/(3*m**3)
            +12*Dmax*ph**3/(4*m**4)+3*qh/(2*m*m)
            +9*Dmax*ph*qh/(3*m**3)+Dmax*rh/(2*m*m)))
    check(g3_ub+integral_ub+tail<Fraction(562),"uniform third derivative")
    print("  OK K29 third derivative: 240 cells; f'''(D) < 562", flush=True)
    check(Fraction("-119.92")+Dmax*562<Fraction("-117.6"),"K29 combined")
    print("  OK K29: 688 cells, zero D-subdivisions; "
          "f''(D) < -117.672 < -117.6 => c_quad > 58.8", flush=True)


def main() -> None:
    _certify_pi()
    check_6a()
    check_k29()
    print("PASS: K.4 Check 1 (K29, c_quad > 58.8 > 58.5) and Check 6a, exact rational (zero Arb)", flush=True)


if __name__ == "__main__":
    main()
