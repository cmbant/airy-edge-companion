"""Checks for Lemma S (sharp entropy) and Lemma E (edge mass) of the retired note a research note (now Lemma T4 of paper/blowup_limit.tex).
# log: verify_slit_harmonic_measure.txt
Harmonic measure of the slit strip D (Hexagon 2611.00174, Lemma 6.3 / B.1) seen from real x = xs - delta.
Numerical evidence for the constants; the proofs are in the note.
 (1) Jacobian: 1/|b'(s)| <= 2.61/|s - s_*| on (-1,0)                       [paper, B.2]
 (2) Fold involution s -> s~ (same x): |s~ - s_*| >= k |s - s_*| on (-1,0) with k = 1/sqrt2 (ratio = sqrt2/(1-s), infimum approached as s -> -1)
 (3) Cauchy constant E log+(1/|C|) = 2G/pi (G Catalan)
 (4) H(delta) - log(1/delta) bounded above (sharp coefficient 1), (1-m)/sqrt(delta) bounded,
     Im z_b / sqrt(delta) in [0.3, C]."""
import numpy as np
from scipy.integrate import quad
xs = np.arcsinh(1)/np.pi; s_lo = 1-np.sqrt(2); s_hi = 1+np.sqrt(2)
bre = lambda s: np.log(abs((s-1)/(s*(s+1))))/(2*np.pi)
invjac = lambda s: 2*np.pi*abs(s)*abs(s*s-1)/(abs(s-s_lo)*abs(s-s_hi))
other = lambda s: 1/(np.exp(2*np.pi*bre(s))*s)
ok = True
S = np.concatenate([np.linspace(-1+1e-9, s_lo-1e-9, 20000), np.linspace(s_lo+1e-9, -1e-9, 20000)])
j = max(invjac(s)*abs(s-s_lo) for s in S)
print(f"(1) max |s-s_*|/|b'| on (-1,0) = {j:.4f}  (cited bound <= 2.61; observed max < 1)"); ok &= (j <= 2.61) and (j < 1)
rat = [(abs(other(s)-s_lo)/abs(s-s_lo), s) for s in S]
k, s_arg = min(rat)
dev = max(abs(r - np.sqrt(2)/(1-s)) for r, s in rat)
print(f"(2) min |s~-s_*|/|s-s_*| = {k:.6f} at s = {s_arg:.9f}  (1/sqrt2 = {1/np.sqrt(2):.6f}; max deviation from sqrt2/(1-s) = {dev:.2e})")
ok &= (k >= 1/np.sqrt(2) - 1e-9) and (s_arg < -1 + 1e-6) and (dev < 1e-6)
cat = 0.915965594177219
e = quad(lambda u: np.log(1/u)*2/(np.pi*(1+u*u)), 0, 1)[0]
print(f"(3) E log+(1/|Cauchy|) = {e:.10f}, 2G/pi = {2*cat/np.pi:.10f}"); ok &= abs(e-2*cat/np.pi) < 1e-9
def zb(x):
    lam = np.exp(2*np.pi*x); r = np.roots([lam, lam-1, 1]); return r[np.argmax(r.imag)]
P = lambda s, z: z.imag/(np.pi*abs(s-z)**2)
def stats(d):
    z = zb(xs-d); dens = lambda s: P(s,z)*invjac(s) + P(other(s),z)*invjac(other(s))
    H = m = 0.0
    for a, b in [(-1, s_lo), (s_lo, 0), (1, s_hi), (s_hi, np.inf)]:
        pts = [p for p in (z.real-3*z.imag, z.real, z.real+3*z.imag) if a < p < b] if np.isfinite(b) else None
        H += quad(lambda s: P(s,z)*np.log(dens(s)), a, b, points=pts, limit=500)[0]
        m += quad(lambda s: P(s,z), a, b, points=pts, limit=500)[0]
    return H, 1-m, z.imag
print("(4) delta     H-log(1/d)  (1-m)/sqrt(d)  Imz/sqrt(d)")
rows = [(d, *stats(d)) for d in [0.28, 0.2, 0.1, 0.03, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]]
for d, H, em, y in rows: print(f"  {d:8.1e}  {H-np.log(1/d):9.4f}  {em/np.sqrt(d):10.4f}  {y/np.sqrt(d):10.4f}")
ok &= max(H-np.log(1/d) for d,H,_,_ in rows) < 0
ok &= max(em/np.sqrt(d) for d,_,em,_ in rows) < 1.5
ok &= min(y/np.sqrt(d) for d,_,_,y in rows) >= 0.3
print("ALL CHECKS PASS" if ok else "CHECK FAILED"); raise SystemExit(0 if ok else 1)
