"""PM.13: numerical quadrature regressions for the shift and Jensen/relative-entropy identities."""
import mpmath as mp

mp.mp.dps = 45
xi = mp.asinh(1)/mp.pi

def x(t):
    return mp.asinh(mp.sqrt(mp.sqrt(1+t*t)))/mp.pi

ix = mp.quad(lambda t: 1/(2*mp.pi*(1+t*t)**mp.mpf('.75')*mp.sqrt(1+mp.sqrt(1+t*t))), [0,1,mp.inf])
assert abs(ix-xi/mp.sqrt(2)) < mp.mpf('1e-40')
print('Shift contribution integral: high-precision regression PASS')

# Test strict comparison, equality for identical normalized amplitudes,
# and a small positive shift. These are numerical tests, not a sign proof.
for shifts, powers, weights, equality in [
    ([0,3],[2,1],[mp.mpf('.6'),mp.mpf('1.4')],False),
    ([0,0],[2,2],[1,3],True),
    ([0,mp.mpf('.001')],[0,1],[1,2],False),
]:
    a0 = [d*mp.exp(-4*mp.pi*r*xi)*(-mp.expm1(-4*mp.pi*xi))**k for d,r,k in zip(weights,shifts,powers)]
    p = [a/sum(a0) for a in a0]
    def defects(t):
        xx = x(t)
        f = [-4*mp.pi*r*(xx-xi)+k*mp.log((-mp.expm1(-4*mp.pi*xx))/(-mp.expm1(-4*mp.pi*xi))) for r,k in zip(shifts,powers)]
        total = sum(pp*mp.exp(ff) for pp,ff in zip(p,f))
        pt = [pp*mp.exp(ff)/total for pp,ff in zip(p,f)]
        jensen = mp.log(total)-sum(pp*ff for pp,ff in zip(p,f))
        kl = sum(pp*mp.log(pp/qq) for pp,qq in zip(p,pt))
        return jensen, kl
    for t in (mp.mpf('.001'), mp.mpf('.1'), 1, 10, 100):
        jensen, kl = defects(t)
        assert abs(jensen-kl) < mp.mpf('1e-40')
        assert kl >= -mp.mpf('1e-40')
    def integrand(t):
        return defects(t)[0]/t**2
    j = mp.quad(integrand,[mp.mpf('1e-15'),1,100,mp.inf])
    if equality:
        assert abs(j) < mp.mpf('1e-30')
    else:
        assert j > mp.mpf('1e-6')
print('Strict, equality and small-shift Jensen/KL cases: numerical regressions PASS')
