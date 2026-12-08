#!/usr/bin/env python3
"""Complete alternative numerical Check 4 without epsilon regularisation.

Recompute all boundary and weighted-transfer inequalities using exact
rational arithmetic; no historical Check 4 log is consumed. The
analytic transfer is documented in a research note. Recompute K.4a(1)
locally before using its plain curvature constant 58.8.
"""
from fractions import Fraction as Q
from verify_spinning_integer_pf_slit_secants import pf_slit_bounds
from verify_spinning_integer_pf_raw_edge import raw_edge_bounds
from verify_spinning_integer_pf_core import core_bounds
from verify_spinning_integer_k4_exact_checks import check, _certify_pi, check_k29


def combine(core,slit,raw):
    # K.4a: f(D)-d0*D <= -58.8*D^2. Harmonic h cancels and
    # the calibrated edge contributes -d0*D by H26.
    c=Q('58.8')-core-slit-raw/Q('.00005')
    check(c>=Q('4.2'),'uniform quadratic margin')
    check(c*Q('.00005')**2>=Q('1.05e-8'),'uniform tip margin')
    print('PASS recombination: finite edge <8.4*Delta^2, whole slit <13.2*Delta^2')
    print('  outer edge <.00165*Delta; effective slope <= -4.2*Delta^2 <= -1.05e-8')
    print('  throughout [.00005,.0038], no historical Check 4 numerical inputs')
    return c


def main():
    import os
    _certify_pi()
    check_k29()  # standalone: verify the curvature prerequisite as well
    slit=pf_slit_bounds();raw=raw_edge_bounds()
    core=core_bounds(int(os.environ.get('CERT_PROCS','4')))
    return combine(core,slit,raw)

if __name__=='__main__':main()
