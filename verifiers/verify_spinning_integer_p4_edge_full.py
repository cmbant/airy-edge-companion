#!/usr/bin/env python3
"""Complete exact-rational alternative to K.4(1) edge Check 3.

Recompute every coefficient, local, outer and noncompact bound; no Arb
or historical edge logs. The main TeX retains the sharper historical
Arb certificate, while this alternative proves the required margin.
"""
from fractions import Fraction as Q
from verify_spinning_integer_k4_exact_checks import check
from verify_spinning_integer_edge_local import local_edge_bounds
from verify_spinning_integer_p4_edge_outer import outer_edge_bounds
from verify_spinning_integer_p4_edge_tail import tail_bounds


def edge_bounds(workers=4):
    local, cutoff = local_edge_bounds()
    check(cutoff <= 20, 'local far radial cutoff')
    outer = outer_edge_bounds(workers)
    tail = tail_bounds(workers)
    total = local + outer + tail
    check(total <= Q('4.759'), 'whole P4 edge bound')
    check(Q('10.94') + Q('3e-15') + total < Q('15.70'),
          'whole P4 boundary bound')
    check(Q('58.8') - Q('10.94') - Q('3e-15') - total > Q('43.10'),
          'whole P4 quadratic margin')
    print('PASS P4 whole edge: D_e < 4.759; D_tot < 15.70; c1 > 43.10')
    return total


if __name__ == '__main__':
    import os
    edge_bounds(int(os.environ.get('CERT_PROCS', '4')))
