#!/usr/bin/env python3
"""Exact arithmetic regression for the analytic hole floor (Lemma A_II)."""
from fractions import Fraction
from math import factorial, prod


def main():
    eta_squared = Fraction(1, 16)
    for j in (1, 4):
        sites = (Fraction(2 * k + 1, 2) for k in range(j))
        endpoint_sum = sum(
            (Fraction(1, 4) + eta_squared - a**2)
            / ((Fraction(1, 4) + eta_squared - a**2) ** 2 + a**2 / 4)
            for a in sites
        )
        if endpoint_sum >= Fraction(1, j):
            raise SystemExit(f"FAIL: derivative comparison at j={j}")
    print("PASS: analytic derivative endpoint comparisons for j=1,4")

    e_lower = sum(Fraction(1, factorial(k)) for k in range(8))
    floor = (
        e_lower**16
        * prod(i**2 + eta_squared for i in range(-3, 5))
        * Fraction(2, 9)**9
        * Fraction(2, 7)**7
        / 4
    )
    if floor <= Fraction(7, 10):
        raise SystemExit("FAIL: mu_4 floor")
    print("PASS: mu_4 > 0.700 from the degree-seven Taylor lower bound")


if __name__ == '__main__':
    main()
