"""Generator of tests/fixtures/modal_p4a_references.json (card TASK-20261012-03
P4a, G4a.2: the test author's own mpmath series for one swap-identity
case, and a second case at W != H and D != 1).

Static fuel (u = 0) on the rectangle [0, W] x [0, H], zero flux on every
side, one group, one delayed family. The msrnoise response to a unit point
source at (x0, z0) solves

    -D lap R + Sigma(s) R = delta(x - x0) delta(z - z0),
    Sigma(s) = sigma_a + s/v - nu_sigma_f (1 - beta s/(lambda + s)),  s = i omega.

Transverse route: R = sum_p psi_p(x) psi_p(x0) g(z, z0; kappa_p, H)/D,
psi_p = sqrt(2/W) sin(p pi x/W), kappa_p^2 = (Sigma + D (p pi/W)^2)/D,
g(z, z0; k, L) = sinh(k z<) sinh(k (L - z>))/(k sinh(k L)) (the solution of
-g'' + k^2 g = delta on [0, L], zero at both ends).
Axial route: R = sum_q chi_q(z) chi_q(z0) g(x, x0; kappa_q, W)/D,
chi_q = sqrt(2/H) sin(q pi z/H), kappa_q^2 = (Sigma + D (q pi/H)^2)/D.

Each route is summed over 400 modes at 40 significant digits (mpmath; no
msrnoise import). The inputs are the doubles given below (their repr is
stored); sigma_a = nu_sigma_f - D ((pi/W)^2 + (pi/H)^2) is formed in double
precision here, so the fixture and the test use the same double. Run with a
python that has mpmath (system python3, mpmath 1.2.1, wrote the stored
fixture, which records the version; the repository venv has mpmath too since
it joined the ``test`` extra on 2026-10-31):

    python3 tests/fixtures/make_modal_p4a_references.py OUT.json
"""
from __future__ import annotations

import json
import math
import sys

import mpmath as mp

N_MODES = 400
DIGITS = 40


def _points(W, H, x0, z0):
    """The 9 x 9 interior grid x_i = i W/10, z_j = j H/10 (i, j = 1..9) with
    |x - x0| >= 5 cm and |z - z0| >= 5 cm (G4a.2)."""
    out = []
    for i in range(1, 10):
        for j in range(1, 10):
            x, z = i*W/10.0, j*H/10.0
            if abs(x-x0) >= 5.0 and abs(z-z0) >= 5.0:
                out.append((x, z))
    return out


def _cases():
    base = dict(v=2.2e+5, nu_sigma_f=1.0e-2, beta=0.0064, lam=0.0784)
    a = dict(base, name='A_toy_W100_D1', W=100.0, H=100.0, D=1.0, x0=30.0, z0=40.0,
             omega=1.0)
    b = dict(base, name='B_W70_D1.7', W=70.0, H=100.0, D=1.7, x0=21.0, z0=40.0,
             omega=10.0)
    for c in (a, b):
        c['sigma_a'] = c['nu_sigma_f']-c['D']*((math.pi/c['W'])**2+(math.pi/c['H'])**2)
        c['points'] = _points(c['W'], c['H'], c['x0'], c['z0'])
    return [a, b]


def _g(k, s, s0, L):
    lo, hi = min(s, s0), max(s, s0)
    return mp.sinh(k*lo)*mp.sinh(k*(L-hi))/(k*mp.sinh(k*L))


def _series(c, route):
    W, H, D = (mp.mpf(repr(c[k])) for k in ('W', 'H', 'D'))
    sa, nsf, v = (mp.mpf(repr(c[k])) for k in ('sigma_a', 'nu_sigma_f', 'v'))
    beta, lam = mp.mpf(repr(c['beta'])), mp.mpf(repr(c['lam']))
    s = mp.mpc(0, mp.mpf(repr(c['omega'])))
    sigma = sa+s/v-nsf*(1-beta*s/(lam+s))
    x0, z0 = mp.mpf(repr(c['x0'])), mp.mpf(repr(c['z0']))
    pts = [(mp.mpf(repr(x)), mp.mpf(repr(z))) for x, z in c['points']]
    acc = [mp.mpc(0) for _ in pts]
    for p in range(1, N_MODES+1):
        if route == 'transverse':
            L, t0, s0 = W, x0, z0
            k = mp.sqrt((sigma+D*(p*mp.pi/W)**2)/D)
        else:
            L, t0, s0 = H, z0, x0
            k = mp.sqrt((sigma+D*(p*mp.pi/H)**2)/D)
        wt0 = mp.sqrt(2/L)*mp.sin(p*mp.pi*t0/L)
        for i, (x, z) in enumerate(pts):
            t, sv = (x, z) if route == 'transverse' else (z, x)
            other = W if route == 'axial' else H
            acc[i] += mp.sqrt(2/L)*mp.sin(p*mp.pi*t/L)*wt0*_g(k, sv, s0, other)/D
    return acc


def main(out):
    mp.mp.dps = DIGITS
    cases = []
    for c in _cases():
        rec = {k: c[k] for k in ('name', 'W', 'H', 'D', 'v', 'nu_sigma_f', 'beta', 'lam',
                                 'x0', 'z0', 'omega', 'sigma_a')}
        rec['sigma_a_repr'] = repr(c['sigma_a'])
        rec['points'] = c['points']
        for route in ('transverse', 'axial'):
            vals = _series(c, route)
            rec[route] = [[mp.nstr(mp.re(v), 30), mp.nstr(mp.im(v), 30)] for v in vals]
        cases.append(rec)
    doc = dict(generator='tests/fixtures/make_modal_p4a_references.py',
               mpmath=mp.__version__, digits=DIGITS, n_modes=N_MODES,
               response='msrnoise response R (= -G_D) to a unit point source, one group',
               cases=cases)
    with open(out, 'w') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'modal_p4a_references.json')
