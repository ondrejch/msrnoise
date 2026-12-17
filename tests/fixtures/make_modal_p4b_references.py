"""Generator of tests/fixtures/modal_p4b_references.json (card TASK-20261012-03
P4b): the test author's own references for the disk modes of the 3-D
cylinder, computed with mpmath only (no msrnoise or scipy import).

1. Zeros j_m,n of J_m (mpmath.besseljzero, 40 significant digits) at the
   orders and indices below: inside the scipy.special.jn_zeros block (n <=
   1000), just beyond it (n = 1001, the first McMahon + Newton zero of
   modal.bessel_zeros), at the worst indices of the test author's survey
   against scipy, and far beyond it (n = 40000 at m = 56, whose jn_zeros
   call never returns; n = 10^6 at m = 0 and m = 200, the largest index of
   G4b.1's off-axis series).
2. The static-fuel (u = 0) 3-D Green's function of the cylinder r <= R,
   0 <= z <= H (zero flux on every boundary), one group, one delayed
   family, at a few points: the msrnoise response to a unit point source
   at (r0, theta0, z0) solves

       -D lap G + Sigma(s) G = delta,
       Sigma(s) = sigma_a + s/v - nu_sigma_f (1 - beta s/(lambda + s)),  s = i omega,

   summed over the axial sine modes, G = sum_q (2/H) sin(q pi z/H)
   sin(q pi z0/H) g_q/D with kappa_q^2 = Sigma/D + (q pi/H)^2, and the
   disk's Dirichlet Green's function of -lap + kappa^2 written by Graf's
   addition theorem (free-space term plus the regular image part):

       g = (1/2 pi) [K_0(kappa rho) - sum_m eps_m cos(m (theta - theta0))
           K_m(kappa R) I_m(kappa r) I_m(kappa r0)/I_m(kappa R)],

   rho the transverse distance, eps_0 = 1, eps_m = 2. The q sum runs to
   q_max = ceil(115 H/(pi rho)) (the terms fall like exp(-q pi rho/H), so
   the tail is below e^-115 relative), the m sum until the radial factor
   eps_m K_m I_m I_m/I_m (without cos(m (theta - theta0)), which vanishes
   at single orders) is below 1e-45 of the running sum for 3 orders. The medium is G4b.2's gate medium:
   msr_1g_flowing with sigma_a = nu_sigma_f - D ((j01/R)^2 + (pi/H)^2),
   formed here in double precision from the double j01 stored beside it.

Run with a python that has mpmath (system python3, mpmath 1.2.1, wrote the
stored fixture, which records the version; the repository venv has mpmath too
since it joined the ``test`` extra on 2026-10-31):

    python3 tests/fixtures/make_modal_p4b_references.py OUT.json
"""
from __future__ import annotations

import json
import math
import sys

import mpmath as mp

DIGITS = 40
ZEROS = [(0, 1), (0, 1000), (1, 1000), (0, 1001), (1, 1001), (56, 1001), (90, 1137),
         (100, 1001), (100, 1377), (200, 1001), (200, 1981), (260, 1217), (340, 1228),
         (56, 40000), (0, 1000000), (200, 1000000)]
J01_DOUBLE = 2.4048255576957724     # repr of scipy.special.jn_zeros(0, 1)[0]
R, H = 75.0, 100.0
BASE = dict(D=1.0, v=2.2e+5, nu_sigma_f=1.0e-2, beta=0.0064, lam=0.0784)
SOURCE = (20.0, 0.0, 40.0)
POINTS = [(5.0, 0.0, 10.0), (35.0, 45.0, 50.0), (65.0, 180.0, 90.0), (45.0, 135.0, 30.0)]
OMEGAS = [0.1, 10.0]


def _sigma_a():
    b = BASE
    return b['nu_sigma_f']-b['D']*((J01_DOUBLE/R)**2+(math.pi/H)**2)


def _green(point, omega, sigma_a):
    b = BASE
    r, th, z = (mp.mpf(repr(v)) for v in point)
    r0, th0, z0 = (mp.mpf(repr(v)) for v in SOURCE)
    D, v, nsf = mp.mpf(repr(b['D'])), mp.mpf(repr(b['v'])), mp.mpf(repr(b['nu_sigma_f']))
    beta, lam = mp.mpf(repr(b['beta'])), mp.mpf(repr(b['lam']))
    Rm, Hm = mp.mpf(repr(R)), mp.mpf(repr(H))
    s = 1j*mp.mpf(repr(omega))
    sig = mp.mpf(repr(sigma_a))+s/v-nsf*(1-beta*s/(lam+s))
    dth = (th-th0)*mp.pi/180
    rho = mp.sqrt(r*r+r0*r0-2*r*r0*mp.cos(dth))
    q_max = int(mp.ceil(115*Hm/(mp.pi*rho)))
    total = mp.mpc(0)
    for q in range(1, q_max+1):
        kap = mp.sqrt(sig/D+(q*mp.pi/Hm)**2)
        if mp.re(kap) < 0:
            kap = -kap
        g = mp.besselk(0, kap*rho)
        reg = mp.mpc(0)
        m, small = 0, 0
        while True:
            a = (mp.besselk(m, kap*Rm)*mp.besseli(m, kap*r)*mp.besseli(m, kap*r0)
                 / mp.besseli(m, kap*Rm))*(1 if m == 0 else 2)
            reg += a*mp.cos(m*dth)
            # stop on the radial factor's size (cos(m dth) can vanish at one m)
            small = small+1 if abs(a) < mp.mpf(10)**-45*abs(reg) else 0
            if m > 4 and small >= 3:
                break
            m += 1
        gq = (g-reg)/(2*mp.pi)
        chi = 2/Hm*mp.sin(q*mp.pi*z/Hm)*mp.sin(q*mp.pi*z0/Hm)
        total += chi*gq/D
    return total, q_max


def _one(job):
    mp.mp.dps = DIGITS
    p, w = job
    g, q_max = _green(p, w, _sigma_a())
    return dict(point=list(p), omega=w, q_max=q_max, re=mp.nstr(mp.re(g), 30),
                im=mp.nstr(mp.im(g), 30))


def main(out):
    import multiprocessing
    mp.mp.dps = DIGITS
    zeros = [dict(m=m, n=n, j=mp.nstr(mp.besseljzero(m, n), 30)) for m, n in ZEROS]
    sa = _sigma_a()
    jobs = [(p, w) for w in OMEGAS for p in POINTS]
    with multiprocessing.Pool(len(jobs)) as pool:
        green = pool.map(_one, jobs)
    data = dict(card='TASK-20261012-03 P4b', generator='tests/fixtures/make_modal_p4b_references.py',
                mpmath=mp.__version__, digits=DIGITS, zeros=zeros,
                static_green=dict(R=R, H=H, medium=dict(BASE, sigma_a=sa),
                                  sigma_a_repr=repr(sa), j01_double=J01_DOUBLE,
                                  source=list(SOURCE), values=green))
    with open(out, 'w') as f:
        json.dump(data, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main(sys.argv[1])
