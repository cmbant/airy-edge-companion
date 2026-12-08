#!/usr/bin/env python3
"""Exact scalar checks for the analytic real-collar proof of Lemma K.4(1).

See spinning_integer_exact_slope.tex, real-collar proof. No parameter
subdivision, quadrature, Arb, floating-point arithmetic or SymPy. The
calculus inequalities and the logarithmic integral are proved in the TeX;
this script verifies the rational constants, including elementary function
bounds via convergent series. Run directly or call collar_bounds().
"""
from fractions import Fraction as Q
from math import factorial


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def atan_bounds(x, n=12):
    # Even number of alternating terms: lower sum, next term upper error.
    lo = sum((-1)**k * x**(2*k+1) / (2*k+1) for k in range(2*n))
    return lo, lo + x**(4*n+1) / (4*n+1)


def log_bounds(x, n=24):
    # x >= 1, log x = 2 atanh((x-1)/(x+1)).
    t = (x-1)/(x+1)
    require(0 <= t < 1, "log domain")
    lo = 2*sum(t**(2*k+1)/(2*k+1) for k in range(n))
    return lo, lo + 2*t**(2*n+1)/((2*n+1)*(1-t*t))


def exp_bounds(x, n=64):
    require(0 <= x < n+2, "exp geometric tail domain")
    lo = sum(x**k/factorial(k) for k in range(n+1))
    return lo, lo + x**(n+1)/factorial(n+1)/(1-x/(n+2))


def collar_bounds(p2=(7, 41, 356, -333, -106),
                  p3=(-13, -7, -1544, 1498, -535)):
    """Return certified rational upper bounds (h/xi^2, w, M15, M_e05, q_orig)."""
    P, U = Q("3.1415926"), Q("3.1415927")
    l5, u5 = atan_bounds(Q(1, 5))
    l239, u239 = atan_bounds(Q(1, 239))
    require(P < 16*l5-4*u239 and 16*u5-4*l239 < U, "Machin pi")
    sl, su = Q("1.4142135"), Q("1.4142136")
    require(sl*sl < 2 < su*su, "sqrt 2")
    al, ah = log_bounds(1+sl)[0], log_bounds(1+su)[1]
    xl, xh = Q("0.2805499"), Q("0.2805500")
    require(xl < al/U and ah/P < xh, "xi_star")
    require(log_bounds(Q(2))[1] < Q("0.694"), "log 2")

    r = Q("0.015")
    u = r*r
    Bmin = Q("0.28049")
    # |b'(u)|=1/(pi*(1+u)*sqrt(2*(1-u))) < 0.226.
    require(Q("1.414")**2 < 2*(1-u) and 1/(P*Q("1.414")) < Q("0.226")
            and xl-Q("0.226")*u > Bmin, "real-collar b")
    # t1'(u) = b/(xi_star*(1-u)^(3/2)) - sqrt(2)/(pi*xi_star*(1-u^2)).
    # (1-u)^(3/2) >= 1-2u; use 1-u^2 >= 1-u*u.
    lower = Bmin/xh - su/(P*xl*(1-u*u))
    upper = xh/(xl*(1-2*u)) - sl/(U*xh)
    require(-Q("0.61") < lower and upper < -Q("0.60"), "t1/xi^2")
    # F_*(b) <= pi/xi_star by convexity of arcsin(sinh(pi*b)).
    eF = Q(73300)
    require(exp_bounds(U/xl)[1] < eF, "exp F upper")
    # asin(sqrt(2)*xi/sqrt(1+xi^2)) <= sqrt(2)*r/sqrt(1-2*r^2).
    require(Q("0.99977")**2 < 1-2*u and su*r/Q("0.99977") < Q("0.02122"), "asin upper")
    q = Q("0.000017")
    require(exp_bounds((P-2*Q("0.02122"))/xh)[0]*q > 1, "q_star upper")
    z = Q("0.99998")  # z <= sqrt(z_actual) and z <= z_actual
    require(z < 1-q and z*z*Q("0.15")/(r+Q("0.03")) > Q("3.3"), "e_a lower")
    w = Q("0.037")
    require(exp_bounds(Q("3.3"))[0]*w > 1, "w upper")
    # B <= 2*xi, |tau| <= 1, 0 <= 1-B <= 1, 0 < z_actual < 1.
    G2 = 8*r*sum(abs(c) for c in p2)
    G3 = 8*r*sum(abs(c) for c in p3)
    AA = 64*r**4*13  # 0 < 1+(1/4)*sqrt(z_actual)*tau <= 1
    G1 = Q("0.61")*eF

    def remainder(R):
        require(w*R < 1 and w*q < 1, "pole separation")
        return (R+q)**2*(AA*w*w/((1-w*q)**2*(1-w*R)) + G2 + G3*(R+2*q))

    # h = t1 - A*(w*q_star)^2/(1-w*q_star)^2 - g2*q_star^2 - 2*g3*q_star^3.
    h = -Q("0.60") + G2*q*q + 2*G3*q**3
    m15 = G1*(Q("1.5")+q) + remainder(Q("1.5"))
    # Signed real-part bound: q0 <= q_star; retain cancellation of -t1.
    er = Q("1.649")
    require(exp_bounds(Q("0.5"))[1] < er, "exp 1/2")
    me05 = Q("0.61")*(er-1) + remainder(er*q)
    require(h < -Q("0.59999") and m15 < 69000 and me05 < Q("0.397"), "analytic P4 bounds")

    # q_orig: A=sinh(pi*b_t)^2 >= 1-16*(delta+2*Delta)/4 >= .999.
    D = Q("0.00005")
    b = Q("0.28045")
    require(xl*xl-D > b*b and U*su/xl < 16 and 1-16*D > Q("0.999"), "tip range")
    A = Q("0.999")
    # K(x)=1+x/sqrt(x*x+Delta), K(b_t) >= 2-Delta/(2*b_t^2).
    Klo = 2-D/(2*b*b)
    require(Klo > Q("1.9996") and D/b**3 < Q("0.0023"), "K bounds")
    # For 0<=s<=1/2, x'(s) <= sqrt(2)/(pi*sqrt(A)) < .46.
    require(Q("0.9994")**2 < A and su/(P*Q("0.9994")) < Q("0.46"), "x prime on first half")
    require(Q("0.0023")*Q("0.46")/Klo < Q("0.001") and 2/Klo < 1+Q("0.001")/2,
            "K(x(s))/K(b_t) <= 1+.001*s")
    # sqrt(A/(A+s)) <= 1-(1-1/sqrt(2))*s, by chord at A=1.
    require(1-1/sl-Q("0.001") > Q("0.29"), "F prime ratio")
    F0 = Q("7.04")
    F1lo, F1hi = Q("5.65"), Q("5.66")
    require(8*P*b > F0 and 2*Klo*sl > F1lo and F1hi**2 > 16*(1+1/A), "F0/F1 bounds")
    # For -r^2 <= s <= 0, x>=.28, x' <= .23 and x'' <= x' <= .23.
    # x(0)>=b, |x'|<=.23, so x(s)>=b-.23*r^2>.28.
    require(Q("0.9993")**2 < A-u and su/(2*P*Q("0.9993")) < Q("0.23")
            and b-Q("0.23")*u > Q("0.28"), "negative-side x bounds")
    require(4*U*(2*Q("0.23") + D/Q("0.28")**3*Q("0.23")**2) < 7, "F double prime upper")
    # H33 with v_s -> 1: log-majorant integral = (1+2*log 2)/3.
    # atan inequalities follow by integrating 1-t^2 <= 1/(1+t^2) <= 1-t^2+t^4.
    qo = (Q(7, 2)*r - 2/U*(Q(1, 3)-u/5)*F0
          - 2/U*(1-u/3)*F1lo + 2/P*F1hi*Q("0.71")*(1+2*Q("0.694"))/3)
    require(qo < -Q("2.99"), "q_orig upper")
    return -Q("0.59999"), w, Q(69000), Q("0.397"), -Q("2.99")


def main():
    collar_bounds()
    print("PASS K.4(1) analytic real collar: h_4/xi^2 < -0.59999, w_4 < 0.037,")
    print("  M15 < 69000, signed M_e05 < 0.397, q_orig < -2.99")
    print("ALL PASS (exact rational; no subdivisions)")


if __name__ == "__main__":
    main()
