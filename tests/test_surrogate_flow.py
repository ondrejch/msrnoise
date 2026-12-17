"""TASK-20261015-01 P6c: flowing states, kernels and labels with a loop in
msrnoise.surrogate (``flowing_state``, ``noise_kernel`` on a loop state,
``write_kernel`` / ``read_kernel`` of a flowing kernel,
``MSRE_APPROXIMATIONS``, ``MSRE_PLANE_APPROXIMATIONS`` and the deck rule
of ``with_plane_homogenization``), card criteria L2, L3' and L3-I (the L3
addendum of 2026-11-10, OQ-65), L4, L5, L6 and L7.

Test system TS-1-F (card): TS-1 of P4a (reflector 0-20 cm | core 20-60 cm
| reflector 60-80 cm, the F8 coefficients, region scatter) as a 'z' set of
forty 2 cm slices, so m cells per slice give dz = 2/m cm (m = 2, 4, 8, 16:
1, 0.5, 0.25, 0.125 cm) and z = 30 cm is a face at every m; u = 170.027/9.4
cm/s (the card's L3' value; its TS-1-F text rounds it to 18.087979),
loop_time_s 10 s, zero-flux faces; P1F (S3 (b)'s one family) and P3F (F8's
three families); MSRE_APPROXIMATIONS as the set's labels.

References are the test author's, from the card and the documented
equations, not from the implementation:

* the exact flowing system (``my_system``): the ODE state (phi_g, J_g, C_i),
  J = -D phi', u C_i' = sum_h beta_ih nu_sigma_f,h phi_h - (lambda_i + i
  omega) C_i, solved by multiple shooting on 1 cm segments
  (scipy.linalg.expm per region, one dense numpy solve), zero-flux rows and
  the loop rows C_i(0) = r exp(-(lambda_i + i omega) tau) C_i(L) written
  here; its critical factor s (``my_crit_s``: the det sign of that system
  bisected to the last bit; P3F gives 0.8069072802628259, within 7e-15 of
  the card's LF6 value 0.8069072802628203) and its point-source response
  (``my_psr``: a jump [J_g] = +1 at x0), which reproduces the card's
  ``flowing.point_source_response`` within 1e-10;
* the dense FV block with the loop (``tests/fv_percell_ref.blocks``, its
  own H_k = r exp(-(lambda_k + s) tau) on the inlet entry -u/dx_0 H_k), its
  dense lambda-mode and dense kernel solves, kappa_1 from the dense inverse;
* the loop transfer H_i = r exp(-lambda_i tau) (cos omega tau - i sin omega
  tau) in ``math`` (M1 and M1b live in the shared
  ``transport.loop_transfer``: killed by this transcription, by the block's
  inlet entry and by every dense comparison);
* the card's texts of MSRE_APPROXIMATIONS and MSRE_PLANE_APPROXIMATIONS
  (P6 addendum, D13 for the MSRE sets) transcribed here item by item.

Every criterion runs in the default suite, L3' on all three meshes (owl,
6 threads, about 5 s for the module): s comes from the test author's own
reference, so L3' needs no ``critical_nu_sigma_f`` call. Opt-in
``MSRNOISE_WP2_P6C_FULL=1`` (about 16 s more): the card's s,
``flowing.critical_nu_sigma_f(..., steady='multiple_shooting')`` with the
loop, for P3F and P1F against the test author's s (1e-12 relative) and L2
against it. No test reads ``00runs/``. L7 skips until P6a's
MSRE_APPROXIMATIONS is in ``tools/mgxs_surrogate.py``.

Mutants (the card's minimum, the implementer's M1-M43 and the test
author's) are killed in the default suite: the loop transfer without the
decay or with the flipped exponent (transcription, inlet entry, every
dense comparison, L2, L3'), the return fraction squared or fixed at 1 (the
dense identity and L3-I at r = 0.5), tau_L with the slab transit added
(dense lambda-mode, dense identity, L3-I, L3'), the loop dropped from the
per-omega operator (dense identity, L3-I, L3') or from A(0) (refused),
trans='H' on the adjoint (dense identity, L4), the state on the raw
nu_sigma_f (refused), every label and refusal rule (L5, L6), and the
plane texts of TRIGA on an MSRE set. Equivalent: the flowing state's
record without its own return_fraction or loop_time_s (lambda_mode's
record already holds both values), and an open-inlet kernel passing the
state's return fraction (H = 0 for loop_time_s None; lambda_mode refuses
a return fraction outside [0, 1] even then).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

import fv_percell_ref as R
from msrnoise import flowing, transport
from msrnoise import surrogate as sg

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)
FULL = os.environ.get('MSRNOISE_WP2_P6C_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P6C_FULL=1')
C_POLE = 10.0                       # K3's rule: 10 kappa_1 eps max|K|

# ================================================================ TS-1-F
CORE = dict(D=[1.4, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 6.0e-2],
            nu_sigma_f=[3.0e-3, 9.0e-2], scatter=[[0.0, 0.0], [2.0e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
REFL = dict(D=[1.3, 0.16], v=[1.8e7, 3.0e5], sigma_a=[5.0e-4, 2.0e-2],
            nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 1.0e-4], [3.2e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
LAYERS = ((0.0, 20.0, REFL), (20.0, 60.0, CORE), (60.0, 80.0, REFL))
L_SLAB = 80.0
P1F = (dict(beta=[6.5e-3, 6.5e-3], chi=[0.9, 0.1], **{'lambda': 0.08}),)
P3F = (dict(beta=[2.5e-4, 2.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
       dict(beta=[2.0e-3, 2.0e-3], chi=[1.0, 0.0], **{'lambda': 0.3}),
       dict(beta=[3.0e-3, 3.0e-3], chi=[1.0, 0.0], **{'lambda': 3.0}))
FAMILIES = {'P1F': P1F, 'P3F': P3F}
U = 170.027/9.4
TAU = 10.0
SLICE = 2.0
S_LF6 = 0.8069072802628203          # the card's LF6 s (P3F, r = 1)
W3 = (1.0, 10.0, 1e3)               # L3' and L3-I
OMEGA_W = [10.0**(k/4.0) for k in range(13)]
OMEGA_DC = [0.01, 0.03, 0.1, 0.3]

# the card's D13 texts for the MSRE sets (P6 addendum), transcribed
CARD_MSRE = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged: core, '
    'downcomer, vessel, cavity and thermal shield)',
    "(2) Fick's law with D = 1/(3 sigma_tr), in-scatter P1 transport approximation",
    '(3) P0 isotropic scattering with multiplicity, reduced absorption',
    '(4) one precursor set for the whole slab',
    '(5) condensation with the static CE spectrum, held fixed under perturbation',
    '(6s) static fuel: the stagnant limit u = 1e-8 cm/s with an open inlet (MSRE static '
    'companion)',
    "(6m) flowing fuel: one salt speed u for the whole slab, the core channel speed, so the "
    "downcomer's downflow and the slower head flow are not represented and precursors also "
    'move through the salt-free end slices; the rest of the circulation time is a pure loop '
    'delay with return fraction 1 and no emission (MSRE)',
    '(7) the slab truncated with zero-flux faces',
    '(8) no transverse-leakage term',
    '(9) zero power, no feedback',
    '(10) the CE run has static fuel: precursor drift enters through msrnoise only',
)
ITEM6S, ITEM6M = CARD_MSRE[5], CARD_MSRE[6]
TRIGA6 = '(6) the stagnant limit u = 1e-8 cm/s with an open inlet (TRIGA)'
ITEM7 = '(7) the slab truncated with zero-flux faces'

# P6c (6m) label amendment (REV-9c0bc28-01): a loop state or kernel states its own
# return fraction r. The expected text is the test author's: the set's item with its
# 'return fraction 1 ' phrase replaced by the shortest round-trip repr of r, trailing
# '.0' trimmed, written out here as literals.
RF_TEXT = ((1.0, '1'), (0.5, '0.5'), (1.0/3.0, '0.3333333333333333'),
           (0.1 + 0.2, '0.30000000000000004'))
RF_T = dict(RF_TEXT)
assert ITEM6M.count('return fraction 1 and no emission') == 1


def item6m_at(t: str) -> str:
    """The (6m) item of a loop state or kernel whose return fraction reads t."""
    return ITEM6M.replace('return fraction 1 and no emission',
                          'return fraction ' + t + ' and no emission')


def loop_items(r: float) -> list:
    """The approximations of a loop state or kernel of the card's MSRE set at r."""
    t = RF_T[r]
    return [item6m_at(t) if a == ITEM6M else a for a in CARD_MSRE if a != ITEM6S]


def _card_msre_plane():
    """P4c2's plane items (1), (2), (8) with the MSRE parenthesis of (1) and
    the r = 156.21 cm cylinder; the other items MSRE_APPROXIMATIONS'."""
    p1 = CARD_MSRE[0] + ', except D (item 2)'
    p2 = sg.PLANE_APPROXIMATIONS[1]
    p8 = sg.PLANE_APPROXIMATIONS[7].replace('the r = 90 cm vacuum cylinder',
                                            'the r = 156.21 cm vacuum cylinder')
    assert p8 != sg.PLANE_APPROXIMATIONS[7]
    return (p1, p2) + CARD_MSRE[2:8] + (p8,) + CARD_MSRE[9:]


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _prov() -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


def ts1f_set(fam=P3F, approx=CARD_MSRE) -> sg.SurrogateSet:
    """TS-1-F as forty 2 cm slices on z = [0, 80] cm."""
    R_ = int(round(L_SLAB/SLICE))
    z = np.arange(R_+1)*SLICE
    xc = 0.5*(z[:-1]+z[1:])
    core = (xc > 20.0) & (xc < 60.0)

    def pick(k):
        return np.where(core[:, None], np.array(CORE[k], float)[None],
                        np.array(REFL[k], float)[None])
    S = np.where(core[:, None, None], np.array(CORE['scatter'])[None],
                 np.array(REFL['scatter'])[None])
    sa, ns = pick('sigma_a'), pick('nu_sigma_f')
    C = len(fam)
    return sg.SurrogateSet(
        D=pick('D'), v=pick('v'), sigma_a=sa, sigma_t=sa+S.sum(axis=1), nu_sigma_f=ns,
        chi_prompt=pick('chi_prompt'), scatter=S, flux=np.ones((R_, 2)),
        fission_production=ns.sum(axis=1), beta=np.array([f['beta'] for f in fam]),
        chi_delayed=np.array([f['chi'] for f in fam]),
        lambda_=np.array([f['lambda'] for f in fam]), beta_region=np.zeros((R_, C, 2)),
        lambda_region=np.zeros((R_, C)), chi_fallback=~core,
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]), group_structure='CASMO-2',
        layout='z', z_edges_cm=z, provenance=_prov(), approximations=approx)


@lru_cache(maxsize=None)
def SET(fam: str = 'P3F', deck: str = 'msre') -> sg.SurrogateSet:
    approx = {'msre': CARD_MSRE, 'triga': sg.APPROXIMATIONS}[deck]
    return ts1f_set(FAMILIES[fam], approx)


@lru_cache(maxsize=None)
def FSTATE(fam: str, m: int, r: float = 1.0, tau: float = TAU):
    return sg.flowing_state(SET(fam), m, u=U, loop_time_s=tau, return_fraction=r)


# ================================================================ the test author's FV side
def my_cells(m: int) -> dict:
    """Per-cell TS-1-F arrays by np.repeat of the slice rows."""
    s = SET()
    w = np.full(int(round(L_SLAB/SLICE))*m, SLICE/m)
    reg = np.repeat(np.arange(s.n_regions), m)

    def T(a):
        return np.ascontiguousarray(np.asarray(a)[reg].T)
    return dict(w=w, n=w.size, D=T(s.D), v=T(s.v), sa=T(s.sigma_a), ns=T(s.nu_sigma_f),
                chi=T(s.chi_prompt),
                S=np.ascontiguousarray(np.asarray(s.scatter)[reg].transpose(1, 2, 0)),
                x=R.centres(w), faces=np.concatenate([[0.0], np.cumsum(w)]))


def my_A(c, fam, k, omega, *, tau=TAU, r=1.0, left='zero_flux', right='zero_flux'):
    """Dense A(omega) of the critical FV system (nu_sigma_f / k) with the loop."""
    A0, B = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns']/k, c['chi'], c['S'],
                     [dict(p) for p in fam], u=U, omega=omega, left=left, right=right,
                     loop_time_s=tau, return_fraction=r)
    return A0 + B


def kappa1(A: np.ndarray) -> float:
    return float(np.abs(A).sum(axis=0).max()*np.abs(np.linalg.inv(A)).sum(axis=0).max())


def cells_in(c, window):
    z0, z1 = window
    f = c['faces']
    return np.flatnonzero((f[:-1] >= z0-1e-9) & (f[1:] <= z1+1e-9))


def my_rhs(c, fam, st, spec):
    kind, g, window = spec
    n, G, C = c['n'], 2, len(fam)
    cells = cells_in(c, window)
    b = np.zeros(n*(G+C), dtype=complex)
    phi0 = np.asarray(st.phi0)
    if kind == 'absorption':
        b[g*n+cells] = -phi0[g, cells]
    elif kind == 'source':
        b[g*n+cells] = 1.0/float(c['w'][cells].sum())
    else:
        beta = np.array([p['beta'] for p in fam], float)
        bh = beta.sum(axis=0)
        prod = (c['ns'][:, cells]/st.k)*phi0[:, cells]
        for gg in range(G):
            b[gg*n+cells] = c['chi'][gg, cells]*((1.0-bh)[:, None]*prod).sum(axis=0)
        for i in range(C):
            b[(G+i)*n+cells] = (beta[i][:, None]*prod).sum(axis=0)
    return b


def my_row(c, fam, st, spec):
    kind, g, window = spec
    n, G, C = c['n'], 2, len(fam)
    cells = cells_in(c, window)
    r = np.zeros(n*(G+C))
    if kind == 'flux':
        r[g*n+cells] = c['w'][cells]/float(c['w'][cells].sum())
    else:
        for h in range(G):
            r[h*n+cells] = (c['ns'][h, cells]/st.k)*c['w'][cells]
    return r


def prod_mode(spec):
    kind, g, w = spec
    return {'absorption': lambda: sg.absorption_mode(g, w), 'fission': lambda: sg.fission_mode(w),
            'source': lambda: sg.source_mode(g, w)}[kind]()


def prod_det(spec):
    kind, g, w = spec
    return sg.flux_detector(g, w) if kind == 'flux' else sg.fission_rate_detector(w)


MODES = [('absorption', 0, (20.0, 60.0)), ('absorption', 1, (28.0, 34.0)),
         ('fission', None, (24.0, 40.0)), ('fission', None, (29.0, 30.0)),
         ('source', 0, (29.0, 30.0)), ('source', 1, (50.0, 51.0)), ('source', 1, (2.0, 6.0))]
DETS = [('flux', 0, (0.0, 80.0)), ('flux', 1, (30.0, 31.0)), ('flux', 1, (70.0, 80.0)),
        ('fission_rate', None, (20.0, 60.0)), ('fission_rate', None, (44.0, 46.0))]


def pole_check(K, ref, kap, what):
    for f in range(K.shape[0]):
        bound = C_POLE*kap[f]*EPS*float(np.abs(ref[f]).max())
        err = float(np.abs(K[f]-ref[f]).max())
        assert err <= bound, f'{what}: omega index {f}: {err:.3e} > {bound:.3e}'


# ================================================================ the test author's exact system
def _ode(m, fam, s, omega):
    """State (phi_0, phi_1, J_0, J_1, C_1..C_C), J = -D phi'."""
    G, C = 2, len(fam)
    n = 2*G+C
    D, v, sa = (np.array(m[k], float) for k in ('D', 'v', 'sigma_a'))
    ns = s*np.array(m['nu_sigma_f'], float)
    S = np.array(m['scatter'], float)
    chi = np.array(m['chi_prompt'], float)
    beta = np.array([f['beta'] for f in fam], float)
    chid = np.array([f['chi'] for f in fam], float)
    lam = np.array([f['lambda'] for f in fam], float)
    bh = beta.sum(axis=0)
    M = np.zeros((n, n), complex)
    for g in range(G):
        M[g, G+g] = -1.0/D[g]
        out = sum(S[h, g] for h in range(G) if h != g)
        for h in range(G):
            loss = -chi[g]*(1.0-bh[h])*ns[h]
            loss += (1j*omega/v[g] + sa[g] + out) if h == g else -S[g, h]
            M[G+g, h] = -loss
        for i in range(C):
            M[G+g, 2*G+i] = chid[i, g]*lam[i]
    for i in range(C):
        M[2*G+i, :G] = beta[i]*ns/U
        M[2*G+i, 2*G+i] = -(lam[i]+1j*omega)/U
    return M


def _nodes(extra=()):
    xs = {float(x) for a, b, _ in LAYERS for x in np.linspace(a, b, int(b-a)+1)}
    return np.array(sorted(xs | {float(e) for e in extra}))


def _layer(x):
    for a, b, m in LAYERS:
        if a <= x < b:
            return m
    return LAYERS[-1][2]


def my_system(fam, s, omega, tau, r, nodes, src=None):
    """Multiple shooting: Y_{k+1} = T_k Y_k (+ e_J at the source node),
    phi(0) = phi(L) = 0, C_i(0) = r exp(-(lambda_i + i omega) tau) C_i(L)."""
    G, C = 2, len(fam)
    n, K = 2*G+C, nodes.size
    lam = np.array([f['lambda'] for f in fam], float)
    H = r*np.exp(-lam*tau)*complex(math.cos(omega*tau), -math.sin(omega*tau))
    A = np.zeros((n*K, n*K), complex)
    b = np.zeros(n*K, complex)
    row = 0
    for g in range(G):
        A[row, g] = 1.0
        row += 1
    for i in range(C):
        A[row, 2*G+i] = 1.0
        A[row, (K-1)*n+2*G+i] = -H[i]
        row += 1
    for k in range(K-1):
        h = nodes[k+1]-nodes[k]
        A[row:row+n, k*n:(k+1)*n] = expm(_ode(_layer(0.5*(nodes[k]+nodes[k+1])), fam, s,
                                               omega)*h)
        A[row:row+n, (k+1)*n:(k+2)*n] = -np.eye(n)
        if src is not None and nodes[k+1] == src[0]:
            b[row+G+src[1]] = -1.0
        row += n
    for g in range(G):
        A[row, (K-1)*n+g] = 1.0
        row += 1
    return A, b


@lru_cache(maxsize=None)
def my_crit_s(fam: str, r: float = 1.0, tau: float = TAU) -> float:
    """The exact critical common nu_sigma_f factor: the det sign of the
    steady multiple-shooting system bisected to the last bit in a 2 %
    bracket around the FV estimate (m = 2), the fundamental certified by a
    positive null flux."""
    families = FAMILIES[fam]
    nodes = _nodes()

    def sign(s):
        return float(np.linalg.slogdet(my_system(families, s, 0.0, tau, r, nodes)[0].real)[0])
    s0 = 1.0/FSTATE(fam, 2, r, tau).k
    a, b = s0*0.98, s0*1.02
    fa = sign(a)
    assert sign(b) != fa
    while True:
        mid = 0.5*(a+b)
        if mid <= a or mid >= b:
            break
        if sign(mid) == fa:
            a = mid
        else:
            b = mid
    s = 0.5*(a+b)
    _, _, vt = np.linalg.svd(my_system(families, s, 0.0, tau, r, nodes)[0].real)
    y = vt[-1].reshape(nodes.size, -1)
    phi = y[1:-1, :2]*np.sign(y[1:-1, 0].sum())
    assert np.all(phi > 0), 'the root is not the fundamental'
    return s


def my_psr(fam, s, omega, x0, g, xs, tau=TAU, r=1.0):
    """phi_h(x) for a unit point source at x0 in group g ([J_g] = +1)."""
    nodes = _nodes([x0])
    n = 4+len(fam)
    A, b = my_system(fam, s, omega, tau, r, nodes, src=(x0, g))
    Y = np.linalg.solve(A, b).reshape(-1, n)
    out = np.empty((2, len(xs)), complex)
    for j, x in enumerate(xs):
        k = int(np.searchsorted(nodes, x, side='right'))-1
        out[:, j] = (expm(_ode(_layer(x), fam, s, omega)*(x-nodes[k]))@Y[k])[:2]
    return out


def card_regions(factor: float):
    """The card's reference inputs: TS-1-F regions with nu_sigma_f * factor."""
    def med(m):
        return dict(D=m['D'], v=m['v'], sigma_a=m['sigma_a'],
                    nu_sigma_f=[factor*x for x in m['nu_sigma_f']], u=U,
                    scatter=m['scatter'], chi_prompt=m['chi_prompt'])
    return med(CORE), [dict(x0=a, x1=b, medium=med(m)) for a, b, m in LAYERS]


def card_psr(factor, omega, x0, g, xs):
    root, regs = card_regions(factor)
    return flowing.point_source_response(root, list(P3F), L_SLAB, TAU, 1.0, xs, x0, omega,
                                         group=g, regions=regs, left='zero_flux',
                                         right='zero_flux')['phi']


# ================================================================ M1, M1b: the loop transfer
@pytest.mark.parametrize('lam', [0.0124, 0.08, 0.3, 3.0])
@pytest.mark.parametrize('tau', [10.0, 0.37])
@pytest.mark.parametrize('r', [1.0, 0.5])
def test_loop_transfer_transcription(lam, tau, r):
    """transport.loop_transfer = r exp(-lambda tau) (cos omega tau - i sin
    omega tau) at omega 0, 1, 10 and 1e3 rad/s (shared by the FV and the
    exact references: M1 drops the decay, M1b flips the exponent)."""
    for w in (0.0, 1.0, 10.0, 1e3):
        want = r*math.exp(-lam*tau)*complex(math.cos(w*tau), -math.sin(w*tau))
        got = complex(transport.loop_transfer(w, lam, tau, r))
        assert abs(got-want) <= 4*EPS*abs(want), (w, got, want)


def test_loop_transfer_underflows_on_a_long_loop():
    """L5's premise: at loop_time_s = 1e6 s the transfer is exactly 0 for
    every family with lambda >= 0.0124 /s."""
    for lam in (0.0124, 0.08, 0.3, 3.0):
        assert transport.loop_transfer(0.0, lam, 1e6, 1.0) == 0.0


@pytest.mark.parametrize('r', [1.0, 0.5])
def test_block_inlet_entry(r):
    """The kernel's block, flowing.coupled_block_arrays on cell_arrays(2, u)
    with the loop: the inlet cell's precursor row couples to the outlet
    cell by -u/dx_0 H_i, H_i transcribed here, at omega 10 rad/s; 0 for the
    open inlet."""
    s = SET()
    ca = s.cell_arrays(2, U)
    n, G = ca['mesh'].n_cells, 2
    dx0 = float(ca['mesh'].cell_widths[0])
    w = 10.0
    for loop in (TAU, None):
        A = flowing.coupled_block_arrays(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'],
                                         ca['nu_sigma_f'], U, s.precursors(), w, loop, r,
                                         ca['scatter'], 'zero_flux', 'zero_flux', groups=G,
                                         chi_prompt=ca['chi_prompt']).tocsr()
        for i, p in enumerate(P3F):
            row = (G+i)*n
            got = complex(A[row, row+n-1])
            if loop is None:
                assert got == 0
                continue
            H = r*math.exp(-p['lambda']*TAU)*complex(math.cos(w*TAU), -math.sin(w*TAU))
            want = -U/dx0*H
            assert abs(got-want) <= 8*EPS*abs(want), (i, got, want)


# ================================================================ flowing_state against dense
@pytest.mark.parametrize('fam', ['P1F', 'P3F'])
@pytest.mark.parametrize('r', [1.0, 0.5])
def test_flowing_state_against_dense(fam, r):
    """flowing_state(m = 2) = the dense lambda-mode of the FV block with the
    loop (zero-flux faces, tau 10 s, return fraction r): k_FV within 1e-12
    relative, phi0 within 1e-9 of its maximum (after the scale)."""
    st = FSTATE(fam, 2, r)
    c = my_cells(2)
    A0, B = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns'], c['chi'], c['S'],
                     [dict(p) for p in FAMILIES[fam]], u=U, left='zero_flux',
                     right='zero_flux', loop_time_s=TAU, return_fraction=r)
    w, x, _, _ = R.dense_lambda_mode(A0, B, 2*c['n'])
    assert st.k == pytest.approx(w[0].real, rel=1e-12)
    phi = x[:2*c['n']].reshape(2, -1)
    mine = np.asarray(st.phi0)/np.asarray(st.phi0).max()
    phi = phi/phi.max()
    assert np.abs(mine-phi).max() <= 1e-9
    # the loop is visible at this tolerance: the open inlet is another k
    A0o, Bo = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns'], c['chi'], c['S'],
                       [dict(p) for p in FAMILIES[fam]], u=U, left='zero_flux',
                       right='zero_flux')
    assert abs(R.dense_lambda_mode(A0o, Bo, 2*c['n'])[0][0].real/st.k-1.0) > 1e-5


def test_flowing_state_return_fraction_moves_k():
    """r = 0.5 is another state than r = 1 (well above roundoff), so a
    return fraction dropped or squared shows in the dense comparison."""
    k1, k5 = FSTATE('P3F', 2, 1.0).k, FSTATE('P3F', 2, 0.5).k
    assert abs(k1/k5-1.0) > 1e-5


# ================================================================ L2
L2_PIN = {'P1F': (1.1447243864259882e-05, 2.1031018761840796),
          'P3F': (1.4344436832902652e-05, 1.9346167860919148)}


def test_l2_reference_s_matches_the_card():
    """The test author's exact s (P3F, r = 1) equals the card's LF6 value
    0.8069072802628203 within 1e-12 relative (measured 7e-15)."""
    assert my_crit_s('P3F') == pytest.approx(S_LF6, rel=1e-12)


@pytest.mark.parametrize('fam', ['P1F', 'P3F'])
def test_l2_flowing_lambda_mode(fam):
    """L2: |1/k_FV - s| <= 3e-5 at dz = 0.25 cm, order >= 1.8 between 0.5
    and 0.25 cm, Richardson (0.5, 0.25) within 3e-6 of s (measured P1F
    1.1447e-5, 2.103, -1.13e-6; P3F 1.4344e-5, 1.935, +8.47e-7)."""
    s = my_crit_s(fam)
    d = {m: 1.0/FSTATE(fam, m).k - s for m in (4, 8)}
    order = math.log2(d[4]/d[8])
    rich = (4.0*d[8]-d[4])/3.0
    assert abs(d[8]) <= 3e-5
    assert order >= 1.8
    assert abs(rich) <= 3e-6
    e_pin, o_pin = L2_PIN[fam]
    assert d[8] == pytest.approx(e_pin, rel=1e-6)
    assert order == pytest.approx(o_pin, rel=1e-6)


@pytest.mark.parametrize('fam', ['P1F', 'P3F'])
@pytest.mark.parametrize('m', [4, 8])
def test_l2_positivity_and_slopes(fam, m):
    """D8: phi0 and psi0 positive in every group and cell; zero-flux face
    currents J(0) > 0 and J(L) < 0 in every group."""
    st = FSTATE(fam, m)
    pos = st.record['positivity']
    assert pos['holds'] is True
    assert np.all(np.asarray(st.phi0) > 0) and np.all(np.asarray(st.psi0) > 0)
    assert len(pos['face_current_left']) == 2 and len(pos['face_current_right']) == 2
    assert all(j > 0 for j in pos['face_current_left'])
    assert all(j < 0 for j in pos['face_current_right'])
    assert st.record['left'] == 'zero_flux' and st.record['right'] == 'zero_flux'


# ================================================================ L5
def test_l5_long_loop_is_the_open_inlet():
    """L5: a loop of 1e6 s gives k within 1e-12 relative of lambda_mode at
    the same u with loop_time_s None."""
    s = SET()
    ca = s.cell_arrays(4, U)
    st = sg.flowing_state(s, 4, u=U, loop_time_s=1e6)
    op = sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                        s.precursors(), u=U, scatter=ca['scatter'],
                        chi_prompt=ca['chi_prompt'], groups=2, left='zero_flux',
                        right='zero_flux', loop_time_s=None)
    assert st.k == pytest.approx(op.k, rel=1e-12)
    assert abs(FSTATE('P3F', 4).k/op.k-1.0) > 1e-5      # the 10 s loop is not


NAN, INF = float('nan'), float('inf')
BAD_ARGS = {
    'r 0': dict(return_fraction=0.0), 'r -0.1': dict(return_fraction=-0.1),
    'r above 1': dict(return_fraction=1.0000000000000002), 'r NaN': dict(return_fraction=NAN),
    'r True': dict(return_fraction=True), 'r complex': dict(return_fraction=0.5+0j),
    'tau 0': dict(loop_time_s=0.0), 'tau -1': dict(loop_time_s=-1.0),
    'tau NaN': dict(loop_time_s=NAN), 'tau inf': dict(loop_time_s=INF),
    'tau None': dict(loop_time_s=None), 'tau True': dict(loop_time_s=True),
    'u 0': dict(u=0.0), 'u -1': dict(u=-1.0), 'u NaN': dict(u=NAN), 'u inf': dict(u=INF),
    'u True': dict(u=True),
}


BAD_ARG_MSG = {'r': 'return_fraction must', 'tau': 'loop_time_s must be',
               'u': r'\bu must be (finite and positive|a real number)'}


@pytest.mark.parametrize('case', sorted(BAD_ARGS))
def test_l5_l6_flowing_state_refusals(case):
    """L5, L6: return_fraction outside (0, 1], loop_time_s or u not finite
    and > 0 (NaN, inf, 0, negative), and non-real or bool values refused by
    flowing_state's own argument check (the message names the argument;
    a NaN or inf u reaching cell_arrays, or a NaN loop_time_s reaching
    transport.loop_transfer, would be refused there with another text)."""
    kw = dict(u=U, loop_time_s=TAU, return_fraction=1.0)
    kw.update(BAD_ARGS[case])
    with pytest.raises(ValueError, match=BAD_ARG_MSG[case.split()[0]]):
        sg.flowing_state(SET(), 2, **kw)


def test_l5_flowing_state_bounds_accepted():
    """The closed end of (0, 1] and small positive values are accepted."""
    assert sg.flowing_state(SET(), 1, u=U, loop_time_s=TAU, return_fraction=1.0).k > 0
    assert sg.flowing_state(SET(), 1, u=U, loop_time_s=1e-3, return_fraction=1e-3).k > 0
    assert sg.flowing_state(SET(), 1, u=U, loop_time_s=TAU,
                            return_fraction=np.float64(0.75)).k > 0


def test_l5_l6_triga_set_refused():
    """L5, L6: a set without a (6m) item (TRIGA's APPROXIMATIONS) has no
    flowing state."""
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.flowing_state(SET('P3F', 'triga'), 2, u=U, loop_time_s=TAU)
    only_6s = tuple(a for a in CARD_MSRE if a != ITEM6M)
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.flowing_state(ts1f_set(P3F, only_6s), 2, u=U, loop_time_s=TAU)


def test_l5_fuel_item_is_read_by_prefix():
    """The label rules read the prefixes: a TRIGA set whose extra item only
    mentions (6m) inside its text has no flowing state."""
    approx = sg.APPROXIMATIONS + ('(11) unlike the (6m) item of the MSRE sets, no loop',)
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.flowing_state(ts1f_set(P3F, approx), 2, u=U, loop_time_s=TAU)


# ================================================================ state record and labels
@pytest.mark.parametrize('r', [1.0, 0.5])
def test_flowing_state_record_and_labels(r):
    """The record is static_state's with inlet 'loop', loop_time_s and
    return_fraction; the labels drop (6s) (and would drop TRIGA's (6)),
    keep (6m), and keep the set's order; the problem carries the loop."""
    st = FSTATE('P3F', 2, r)
    rec = st.record
    assert rec['inlet'] == 'loop'
    assert rec['loop_time_s'] == TAU and type(rec['loop_time_s']) is float
    assert rec['return_fraction'] == r
    assert rec['m'] == 2 and rec['surrogate_sha256'] == SET().sha256
    assert rec['static_note'] == sg.STATIC_NOTE
    lab = rec['labels']
    assert lab['normalization'] == sg.STATE_NORMALIZATION
    assert list(lab['approximations']) == loop_items(r)   # (6m) states r (P6c amendment)
    assert st.problem['loop_time_s'] == TAU and st.problem['return_fraction'] == r
    assert st.problem['left'] == st.problem['right'] == 'zero_flux'
    np.testing.assert_array_equal(st.region, np.repeat(np.arange(40), 2))


def test_flowing_state_labels_drop_triga_item_6():
    """A set holding TRIGA's (6) beside the MSRE items: the loop state's
    labels drop (6) and (6s)."""
    approx = CARD_MSRE[:5] + (TRIGA6,) + CARD_MSRE[5:]
    st = sg.flowing_state(ts1f_set(P3F, approx), 1, u=U, loop_time_s=TAU)
    assert list(st.record['labels']['approximations']) == [
        a for a in approx if a not in (TRIGA6, ITEM6S)]


def test_static_state_unchanged_on_an_msre_set():
    """static_state is unchanged by P6c: open inlet, the set's own labels
    (both MSRE fuel items), bitwise the lambda_mode with loop_time_s None."""
    s = SET()
    st = sg.static_state(s, 2)
    assert st.record['inlet'] == 'open (loop_time_s None)'
    assert st.problem['loop_time_s'] is None
    assert list(st.record['labels']['approximations']) == list(CARD_MSRE)
    ca = s.cell_arrays(2, sg.STAGNANT_U)
    ref = sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                         s.precursors(), u=sg.STAGNANT_U, scatter=ca['scatter'],
                         chi_prompt=ca['chi_prompt'], groups=2)
    assert st.k == ref.k
    np.testing.assert_array_equal(st.phi0, ref.phi0)


# ================================================================ kernels: dense identity, L4
@lru_cache(maxsize=None)
def kernel_and_dense(r: float, route: str):
    fam = P3F
    st = FSTATE('P3F', 2, r)
    c = my_cells(2)
    omegas = [0.01, 1.0, 10.0, 1e3]
    K = sg.noise_kernel(SET(), st, [prod_mode(x) for x in MODES],
                        [prod_det(x) for x in DETS], omegas, route=route)
    Bm = np.stack([my_rhs(c, fam, st, x) for x in MODES], axis=1)
    Rm = np.stack([my_row(c, fam, st, x) for x in DETS], axis=0)
    ref = np.empty_like(K.K)
    kap = []
    for f, w in enumerate(omegas):
        A = my_A(c, fam, st.k, w, r=r)
        ref[f] = Rm@np.linalg.solve(A, Bm)
        kap.append(kappa1(A))
    return K, ref, np.array(kap)


@pytest.mark.parametrize('route', ['forward', 'adjoint'])
@pytest.mark.parametrize('r', [1.0, 0.5])
def test_kernel_equals_dense_reference_with_the_loop(route, r):
    """noise_kernel on flowing_state(m = 2) = r_d^T A^-1 b_j of the test
    author's dense block with the loop (every mode and detector kind) within
    10 kappa_1 eps max|K|, per omega, both routes, r = 1 and 0.5."""
    K, ref, kap = kernel_and_dense(r, route)
    pole_check(K.K, ref, kap, f'{route} r={r}')
    # R0 = r_d^T phi0
    c = my_cells(2)
    st = FSTATE('P3F', 2, r)
    R0 = [my_row(c, P3F, st, d)[:2*c['n']]@np.asarray(st.phi0).ravel() for d in DETS]
    np.testing.assert_allclose(K.R0, R0, rtol=1e-13)


@pytest.mark.parametrize('r', [1.0, 0.5])
def test_kernel_loop_is_visible(r):
    """The same kernel with the loop dropped from A (the open inlet at the
    state's k) differs from the reference by far more than its bound: the
    dense identity sees a loop dropped from the per-omega operator."""
    K, ref, kap = kernel_and_dense(r, 'forward')
    c = my_cells(2)
    st = FSTATE('P3F', 2, r)
    A0, B = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns']/st.k, c['chi'], c['S'],
                     [dict(p) for p in P3F], u=U, omega=1.0, left='zero_flux',
                     right='zero_flux')
    Bm = np.stack([my_rhs(c, P3F, st, x) for x in MODES], axis=1)
    Rm = np.stack([my_row(c, P3F, st, x) for x in DETS], axis=0)
    open_ = Rm@np.linalg.solve(A0+B, Bm)
    bound = C_POLE*kap[1]*EPS*float(np.abs(ref[1]).max())
    assert float(np.abs(open_-ref[1]).max()) > 1e3*bound


def test_l4_forward_and_adjoint_routes():
    """L4: on TS-1-F at dz = 1 cm the forward and adjoint kernels agree
    within 10 kappa_1 eps max|K| at every omega of Omega_W and Omega_DC."""
    st = FSTATE('P3F', 2)
    c = my_cells(2)
    omegas = OMEGA_DC + OMEGA_W
    modes = [prod_mode(x) for x in MODES]
    dets = [prod_det(x) for x in DETS]
    Kf = sg.noise_kernel(SET(), st, modes, dets, omegas, route='forward')
    Ka = sg.noise_kernel(SET(), st, modes, dets, omegas, route='adjoint')
    assert Kf.labels['operator']['inlet'] == Ka.labels['operator']['inlet'] == 'loop'
    kap = np.array([kappa1(my_A(c, P3F, st.k, w)) for w in omegas])
    pole_check(Ka.K, Kf.K, kap, 'adjoint vs forward')


# ================================================================ L3-I
@pytest.mark.parametrize('r', [1.0, 0.5])
def test_l3i_loop_wiring_identity(r):
    """L3-I: noise_kernel(source_mode(g, (29, 30)), flux detectors on every
    cell) = flowing.solve_coupled_arrays on cell_arrays(2, u) with every
    nu_sigma_f / k_FV, loop_time_s 10, loop_transfer_ratio r, zero-flux
    faces and the same source (density 1/dz in that cell and group), within
    10 kappa_1 eps max|K| per omega (kappa_1 of the dense 400 x 400 block
    with the loop)."""
    s = SET()
    st = FSTATE('P3F', 2, r)
    ca = s.cell_arrays(2, U)
    n = ca['mesh'].n_cells
    dx = np.asarray(ca['mesh'].cell_widths)
    edges = np.concatenate([[0.0], np.cumsum(dx)])
    dets = [sg.flux_detector(h, (float(edges[i]), float(edges[i+1])))
            for h in (0, 1) for i in range(n)]
    modes = [sg.source_mode(g, (29.0, 30.0)) for g in (0, 1)]
    K = sg.noise_kernel(s, st, modes, dets, W3).K
    k_src = int(np.flatnonzero(np.isclose(edges[:-1], 29.0))[0])
    c = my_cells(2)
    for f, w in enumerate(W3):
        kap = kappa1(my_A(c, P3F, st.k, w, r=r))
        Kd = np.empty((2*n, 2), complex)
        for g in (0, 1):
            q = np.zeros((2, n))
            q[g, k_src] = 1.0/dx[k_src]
            phi, _ = flowing.solve_coupled_arrays(
                ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f']/st.k, U,
                s.precursors(), w, loop_time_s=TAU, loop_transfer_ratio=r,
                scatter=ca['scatter'], source_n=q, left='zero_flux', right='zero_flux',
                groups=2, chi_prompt=ca['chi_prompt'])
            Kd[:, g] = np.asarray(phi).ravel()
        bound = C_POLE*kap*EPS*float(np.abs(K[f]).max())
        assert float(np.abs(K[f]-Kd).max()) <= bound, (r, w)


# ================================================================ L3'
@lru_cache(maxsize=None)
def l3prime():
    """e[(m, side, omega, g, h)] of L3' and the reading-1 values."""
    s = my_crit_s('P3F')
    E, E1 = {}, {}
    for m in (4, 8, 16):
        st = FSTATE('P3F', m)
        dz = SLICE/m
        n = int(round(L_SLAB/dz))
        x = R.centres(np.full(n, dz))
        sides = {'below': (30.0-dz, 30.0), 'above': (30.0, 30.0+dz)}
        keys = [(side, g) for side in sides for g in (0, 1)]
        modes = [sg.source_mode(g, sides[side]) for side, g in keys]
        dets = [sg.flux_detector(h, (i*dz, (i+1)*dz)) for h in (0, 1) for i in range(n)]
        K = sg.noise_kernel(SET(), st, modes, dets, W3, route='forward').K
        for f, w in enumerate(W3):
            for j, (side, g) in enumerate(keys):
                x0 = float(np.mean(sides[side]))
                ref = card_psr(s, w, x0, g, x)
                ref1 = card_psr(1.0/st.k, w, x0, g, x) if m == 8 else None
                for h in (0, 1):
                    Kh = K[f, h*n:(h+1)*n, j]
                    E[(m, side, w, g, h)] = float(np.abs(Kh-ref[h]).max()/np.abs(ref[h]).max())
                    if ref1 is not None:
                        E1[(side, w, g, h)] = float(np.abs(Kh-ref1[h]).max()
                                                    / np.abs(ref1[h]).max())
    return E, E1


def _keys(E, m):
    return [k[1:] for k in E if k[0] == m]


def test_l3prime_reference_is_the_test_authors():
    """The card's reference (flowing.point_source_response at the exact s)
    equals the test author's multiple-shooting response within 1e-10 per
    response group (measured <= 3.5e-12) at the m = 4 centres, every omega
    and source group (the loop transfer of the reference included)."""
    s = my_crit_s('P3F')
    x = R.centres(np.full(160, 0.5))
    for w in W3:
        for g in (0, 1):
            mine = my_psr(P3F, s, w, 29.75, g, x)
            ref = card_psr(s, w, 29.75, g, x)
            for h in (0, 1):
                assert np.abs(mine[h]-ref[h]).max() <= 1e-10*np.abs(ref[h]).max(), (w, g, h)


def test_l3prime_a_bound_at_m8():
    """L3' (a): e <= 5e-3 at m = 8 for every (side, omega, g, h); largest
    2.8531e-3 (1 rad/s), as on record."""
    E, _ = l3prime()
    e8 = {k: E[(8,)+k] for k in _keys(E, 8)}
    assert len(e8) == 24
    worst = max(e8.values())
    assert worst <= 5e-3
    assert worst == pytest.approx(2.8531425884794595e-03, rel=1e-6)


def test_l3prime_b_no_error_floor():
    """L3' (b): e(16) < e(8) strictly for every key (worst ratio 0.508)."""
    E, _ = l3prime()
    ratios = [E[(16,)+k]/E[(8,)+k] for k in _keys(E, 8)]
    assert len(ratios) == 24 and all(q < 1.0 for q in ratios)
    assert max(ratios) == pytest.approx(0.5078768808026568, rel=1e-5)


def test_l3prime_c_order_at_1e3():
    """L3' (c): at omega = 1e3 rad/s log2(e(4)/e(8)) >= 1.7 and
    log2(e(8)/e(16)) >= 1.7 for every key (smallest 1.873 and 1.940)."""
    E, _ = l3prime()
    keys = [k for k in _keys(E, 8) if k[1] == 1e3]
    assert len(keys) == 8
    o48 = [math.log2(E[(4,)+k]/E[(8,)+k]) for k in keys]
    o816 = [math.log2(E[(8,)+k]/E[(16,)+k]) for k in keys]
    assert min(o48) >= 1.7 and min(o816) >= 1.7
    assert min(o48) == pytest.approx(1.8725696140076613, rel=1e-6)
    assert min(o816) == pytest.approx(1.9402983532212614, rel=1e-6)


def test_l3prime_reading_1_fails_the_bound():
    """M37: with reading 1's reference (nu_sigma_f / k_FV(m = 8)) the same
    kernels fail (a): e at 1 rad/s 1.72e-2 > 5e-3, as on record; so the
    own-critical reference is the one gated."""
    _, E1 = l3prime()
    worst = max(v for k, v in E1.items() if k[1] == 1.0)
    assert worst > 5e-3
    assert worst == pytest.approx(1.72e-2, rel=1e-2)


@full_only
@pytest.mark.parametrize('fam', ['P3F', 'P1F'])
def test_full_card_critical_nu_sigma_f(fam):
    """Opt-in: the card's s, critical_nu_sigma_f(core, fam, 80, 10, 1,
    regions, zero-flux faces, steady='multiple_shooting'), equals the test
    author's within 1e-12 relative, and L2 holds against it."""
    families = [dict(p) for p in FAMILIES[fam]]
    root, regs = card_regions(1.0)
    s_card, _ = flowing.critical_nu_sigma_f(root, families, L_SLAB, TAU, 1.0, regions=regs,
                                            left='zero_flux', right='zero_flux',
                                            steady='multiple_shooting')
    assert s_card == pytest.approx(my_crit_s(fam), rel=1e-12)
    d = {m: 1.0/FSTATE(fam, m).k - s_card for m in (4, 8)}
    assert abs(d[8]) <= 3e-5 and math.log2(d[4]/d[8]) >= 1.8
    assert abs((4.0*d[8]-d[4])/3.0) <= 3e-6


# ================================================================ L6: kernel labels and records
def _kern(r=1.0, route='forward', st=None, s=None):
    s = SET() if s is None else s
    st = FSTATE('P3F', 2, r) if st is None else st
    return sg.noise_kernel(s, st, [sg.source_mode(0, (29.0, 30.0)), sg.fission_mode((20.0, 60.0))],
                           [sg.flux_detector(1, (0.0, 80.0)),
                            sg.fission_rate_detector((20.0, 60.0))], [1.0, 100.0], route=route)


@pytest.mark.parametrize('r', [1.0, 0.5])
def test_l6_loop_kernel_labels_and_record(r):
    """L6: a loop kernel's labels hold (6m) and neither (6s) nor TRIGA's
    (6), keep (7) on zero-flux faces, in the set's order; the labels
    operator and the record name inlet 'loop', u, loop_time_s and
    return_fraction."""
    k = _kern(r)
    assert list(k.labels['approximations']) == loop_items(r)   # (6m) states r (P6c)
    op = k.labels['operator']
    assert op['inlet'] == 'loop' and op['u_cm_s'] == U
    assert op['loop_time_s'] == TAU and op['return_fraction'] == r
    assert tuple(op['faces']) == ('zero_flux', 'zero_flux')
    assert op['m'] == 2 and op['n_cells'] == 80 and op['k_fv'] == FSTATE('P3F', 2, r).k
    rec = k.record
    assert rec['inlet'] == 'loop' and rec['u_cm_s'] == U
    assert rec['loop_time_s'] == TAU and rec['return_fraction'] == r
    assert tuple(rec['faces']) == ('zero_flux', 'zero_flux')


@pytest.mark.parametrize('u, want', [(sg.STAGNANT_U, 'stagnant'), (1e-2, 'moving')])
def test_l6_stagnant_msre_kernel_labels(u, want):
    """L6: an open-inlet MSRE kernel drops every (6m) item; off u = 1e-8
    cm/s it drops (6s) too; inlet 'open', no loop keys in the record."""
    s = SET()
    st = sg.static_state(s, 2, u=u)
    k = _kern(st=st)
    drop = {ITEM6M} if want == 'stagnant' else {ITEM6M, ITEM6S}
    assert list(k.labels['approximations']) == [a for a in CARD_MSRE if a not in drop]
    assert k.labels['operator']['inlet'] == 'open' and k.record['inlet'] == 'open'
    assert 'loop_time_s' not in k.record and 'loop_time_s' not in k.labels['operator']


def test_l6_stagnant_msre_kernel_round_trip(tmp_path):
    """A stagnant MSRE kernel (with (6s), without TRIGA's (6)) is written
    and read back."""
    k = _kern(st=sg.static_state(SET(), 2))
    sg.write_kernel(k, tmp_path/'k')
    back = sg.read_kernel(tmp_path/'k')
    np.testing.assert_array_equal(back.K, k.K)
    assert list(back.labels['approximations']) == list(k.labels['approximations'])


@pytest.mark.parametrize('r', [1.0, 0.5])
def test_l6_loop_kernel_round_trip(r, tmp_path):
    """A flowing kernel with a loop is written and read back unchanged."""
    k = _kern(r, route='adjoint')
    sg.write_kernel(k, tmp_path/'k')
    back = sg.read_kernel(tmp_path/'k')
    np.testing.assert_array_equal(back.K, k.K)
    assert back.sha256 == k.sha256
    assert back.labels['operator']['return_fraction'] == r
    assert back.record['loop_time_s'] == TAU


def test_l6_reflecting_loop_kernel_item_7(tmp_path):
    """A loop state on a reflecting face (lambda_mode with the loop): the
    kernel drops item (7) and is written; with (7) put back it is refused."""
    s = SET()
    ca = s.cell_arrays(2, U)
    st = sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                        s.precursors(), u=U, scatter=ca['scatter'],
                        chi_prompt=ca['chi_prompt'], groups=2, left='reflecting',
                        right='zero_flux', loop_time_s=TAU)
    k = _kern(st=st)
    ap = list(k.labels['approximations'])
    assert ITEM7 not in ap and ITEM6M in ap
    assert tuple(k.labels['operator']['faces']) == ('reflecting', 'zero_flux')
    lab = sg._thaw(k.labels)
    lab['approximations'] = ap[:6] + [ITEM7] + ap[6:]
    bad = dataclasses.replace(k, labels=lab)
    sg.write_kernel(k, tmp_path/'good')
    with pytest.raises(ValueError, match=r'\(7\)|zero-flux'):
        sg.write_kernel(bad, tmp_path/'bad')


def test_l6_triga_set_with_a_loop_refused():
    """L6: noise_kernel refuses a loop state of a TRIGA set (no (6m))."""
    s = SET('P3F', 'triga')
    ca = s.cell_arrays(2, U)
    st = sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                        s.precursors(), u=U, scatter=ca['scatter'],
                        chi_prompt=ca['chi_prompt'], groups=2, left='zero_flux',
                        right='zero_flux', loop_time_s=TAU)
    with pytest.raises(ValueError, match='loop'):
        _kern(st=st, s=s)


def _edit(k, lab_fn=None, rec_fn=None):
    lab, rec = sg._thaw(k.labels), sg._thaw(k.record)
    if lab_fn:
        lab_fn(lab)
    if rec_fn:
        rec_fn(rec)
    return dataclasses.replace(k, labels=lab, record=rec)


def _both(key, val):
    def lab(x):
        x['operator'][key] = val

    def rec(x):
        x[key] = val
    return lab, rec


def _add(item, at=5):
    def f(lab):
        lab['approximations'] = lab['approximations'][:at] + [item] + lab['approximations'][at:]
    return f


def _drop(item):
    def f(lab):
        lab['approximations'] = [a for a in lab['approximations'] if a != item]
    return f


def _drop_prefix(prefix):
    """Drop every item that starts with prefix (the (6m) item at any r)."""
    def f(lab):
        lab['approximations'] = [a for a in lab['approximations']
                                 if not a.startswith(prefix)]
    return f


def _rec(key, val):
    def f(rec):
        rec[key] = val
    return f


def _rec_del(key):
    def f(rec):
        del rec[key]
    return f


BAD_LOOP_KERNELS = {
    '(6s) added': (_add(ITEM6S), None),
    'TRIGA (6) added': (_add(TRIGA6), None),
    '(6m) dropped': (_drop_prefix('(6m)'), None),   # the item carries r = 0.5 here (P6c)
    'record loop_time_s differs': (None, _rec('loop_time_s', 11.0)),
    'record return_fraction differs': (None, _rec('return_fraction', 0.25)),
    'record without loop_time_s': (None, _rec_del('loop_time_s')),
    'record without return_fraction': (None, _rec_del('return_fraction')),
    'record inlet open': (None, _rec('inlet', 'open')),
    'record u differs': (None, _rec('u_cm_s', 2*U)),
    'tau 0': _both('loop_time_s', 0.0),
    'tau -1': _both('loop_time_s', -1.0),
    'r 0': _both('return_fraction', 0.0),
    'r 1.5': _both('return_fraction', 1.5),
    'u 0': _both('u_cm_s', 0.0),
    'u -1': _both('u_cm_s', -1.0),
    'item 7 dropped': (_drop(ITEM7), None),
}


@pytest.mark.parametrize('case', sorted(BAD_LOOP_KERNELS))
def test_l6_loop_kernel_refused_on_write_and_read(case, tmp_path, monkeypatch):
    """L6: a loop kernel whose labels and operator disagree (a stagnant fuel
    item, no (6m), a record value not the labels', loop_time_s or u not >
    0, a return fraction outside (0, 1], item (7) wrong) is refused by
    write_kernel and, written past the check, by read_kernel."""
    bad = _edit(_kern(0.5), *BAD_LOOP_KERNELS[case])
    with pytest.raises(ValueError):
        sg.write_kernel(bad, tmp_path/'w')
    assert not (tmp_path/'w'/'manifest.json').exists()
    with monkeypatch.context() as mp:
        mp.setattr(sg, '_require_kernel_labels', lambda kern, what: None)
        sg.write_kernel(bad, tmp_path/'r')
    with pytest.raises(ValueError):
        sg.read_kernel(tmp_path/'r')


def test_l6_stagnant_kernel_with_6m_refused(tmp_path, monkeypatch):
    """L6: an open-inlet MSRE kernel holding a (6m) item is refused on write
    and read."""
    k = _kern(st=sg.static_state(SET(), 2))
    bad = _edit(k, _add(ITEM6M, 6))
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.write_kernel(bad, tmp_path/'w')
    with monkeypatch.context() as mp:
        mp.setattr(sg, '_require_kernel_labels', lambda kern, what: None)
        sg.write_kernel(bad, tmp_path/'r')
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.read_kernel(tmp_path/'r')


# ================================================================ P6c (6m) label amendment
# L6a-L6d (REV-9c0bc28-01, owner ruling 2026-11-10): a loop state or kernel states its own
# return fraction in its (6m) item; the set keeps the r = 1 text.
@lru_cache(maxsize=None)
def LOOP_KERNEL(r: float):
    return _kern(r)


def _six_m(approx) -> list:
    return [a for a in approx if a.startswith('(6m)')]


@pytest.mark.parametrize('r, t', RF_TEXT)
def test_l6a_6m_item_states_r(r, t):
    """L6a: on L3-I's setting (TS-1-F, P3F, m = 2, loop_time_s 10) the (6m) item of the state's
    labels and of the loop kernel's labels is the set's text with 'return fraction 1 '
    replaced by 'return fraction <t> '; float(t) is r; every other item is the set's, in its
    order; at r = 1 both are the set's text bit for bit."""
    assert float(t) == r
    want = CARD_MSRE[6].replace('return fraction 1 ', 'return fraction ' + t + ' ')
    assert want.count('return fraction ' + t + ' and no emission') == 1
    st, k = FSTATE('P3F', 2, r), LOOP_KERNEL(r)
    for labs in (st.record['labels']['approximations'], k.labels['approximations']):
        assert _six_m(labs) == [want]
        assert list(labs) == [want if a == CARD_MSRE[6] else a
                              for a in CARD_MSRE if a != CARD_MSRE[5]]
        if r == 1.0:
            assert _six_m(labs) == [CARD_MSRE[6]] == [sg.MSRE_APPROXIMATIONS[6]]
    # the kernel and the state agree with each other (A8: one of them left at the r = 1 text)
    assert (_six_m(st.record['labels']['approximations'])
            == _six_m(k.labels['approximations']))


def test_l6a_text_is_literal_for_the_four_returns():
    """L6a: the four texts are written out (not computed from the rule under test)."""
    assert item6m_at('1') == CARD_MSRE[6]
    assert item6m_at('0.5').endswith('pure loop delay with return fraction 0.5 and no '
                                     'emission (MSRE)')
    assert item6m_at('0.3333333333333333').endswith('return fraction 0.3333333333333333 and no '
                                                    'emission (MSRE)')
    assert item6m_at('0.30000000000000004').endswith(
        'return fraction 0.30000000000000004 and no emission (MSRE)')


def test_l6a_the_set_is_not_changed_by_the_calls():
    """L6a: approximations, labels() and sha256 of the set, and the module's
    MSRE_APPROXIMATIONS, are the same after an r = 0.5 state, a kernel at r = 0.5, and an
    r = 1 state after them (no text left behind)."""
    s = ts1f_set(P3F, sg.MSRE_APPROXIMATIONS)
    before = (tuple(s.approximations), tuple(s.labels()['approximations']), s.sha256,
              tuple(sg.MSRE_APPROXIMATIONS))
    assert 'return fraction 1 and no emission' in before[0][6]
    st = sg.flowing_state(s, 2, u=U, loop_time_s=TAU, return_fraction=0.5)
    assert _six_m(st.record['labels']['approximations']) == [item6m_at('0.5')]
    k = _kern(0.5, st=st, s=s)
    assert _six_m(k.labels['approximations']) == [item6m_at('0.5')]
    st1 = sg.flowing_state(s, 2, u=U, loop_time_s=TAU, return_fraction=1.0)
    assert _six_m(st1.record['labels']['approximations']) == [CARD_MSRE[6]]
    after = (tuple(s.approximations), tuple(s.labels()['approximations']), s.sha256,
             tuple(sg.MSRE_APPROXIMATIONS))
    assert after == before
    assert tuple(sg.MSRE_APPROXIMATIONS) == CARD_MSRE
    assert sg.MSRE_APPROXIMATIONS[6] == CARD_MSRE[6]


def test_l6a_every_kept_6m_item_is_rewritten(tmp_path):
    """L6a: a set with two (6m) items: both state r, in their places (an item (11) added)."""
    extra = ('(6m) second flowing note on the 1 cm tally slices, a pure loop delay with '
             'return fraction 1 and no emission again')
    approx = CARD_MSRE[:7] + (extra,) + CARD_MSRE[7:]
    s = ts1f_set(P3F, approx)
    st = sg.flowing_state(s, 2, u=U, loop_time_s=TAU, return_fraction=0.5)
    want = [a.replace('return fraction 1 and no emission',
                      'return fraction 0.5 and no emission') if a.startswith('(6m)') else a
            for a in approx if a != CARD_MSRE[5]]
    assert list(st.record['labels']['approximations']) == want
    assert len(_six_m(want)) == 2 and all('return fraction 0.5 and' in a for a in _six_m(want))
    k = _kern(0.5, st=st, s=s)
    assert list(k.labels['approximations']) == want
    # the write check judges every (6m) item: the second one left at the r = 1 text is refused
    bad = _edit(k, lambda lab: lab.__setitem__('approximations', [
        extra if a.startswith('(6m) second') else a for a in lab['approximations']]))
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.write_kernel(bad, tmp_path/'bad')


T5 = item6m_at('0.5')
# an r = 0.5 kernel's (6m) item replaced by `text` (L6b): each must be refused
BAD_6M_TEXT = {
    'says 1 (the set text)': CARD_MSRE[6],
    'says 0.50': item6m_at('0.50'),
    'says 0.5 and 0.5 as 0.5x': T5.replace('0.5 and no emission', '0.5x and no emission'),
    'tail changed': T5.replace('0.5 and no emission', '0.5 and some emission'),
    'both phrases, 0.5 first': T5 + '; with return fraction 1 and no emission',
    'both phrases, 1 first': CARD_MSRE[6] + '; with return fraction 0.5 and no emission',
    'both 0.5 phrases': T5 + '; with return fraction 0.5 and no emission',
    '0.5 phrase without the anchor': CARD_MSRE[6] + ' (0.5 and no emission)',
    'no anchor': CARD_MSRE[6].replace('with return fraction 1', 'with a full return'),
    'r = 1/3 text': item6m_at('0.3333333333333333'),
}


def _swap_6m(text):
    def f(lab):
        lab['approximations'] = [text if a.startswith('(6m)') else a
                                 for a in lab['approximations']]
    return f


@pytest.mark.parametrize('case', sorted(BAD_6M_TEXT))
def test_l6b_wrong_6m_text_refused_on_write_and_read(case, tmp_path, monkeypatch):
    """L6b: an r = 0.5 kernel whose (6m) item does not state 0.5 exactly once after the anchor
    is refused by write_kernel (nothing written) and, written past the check, by read_kernel."""
    bad = _edit(LOOP_KERNEL(0.5), _swap_6m(BAD_6M_TEXT[case]))
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.write_kernel(bad, tmp_path/'w')
    assert not (tmp_path/'w'/'manifest.json').exists()
    with monkeypatch.context() as mp:
        mp.setattr(sg, '_require_kernel_labels', lambda kern, what: None)
        sg.write_kernel(bad, tmp_path/'r')
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.read_kernel(tmp_path/'r')


@pytest.mark.parametrize('r, wrong', [(1.0, '0.5'), (1.0, '1.0'), (0.5, '1'),
                                      (1.0/3.0, '0.333333'), (0.1 + 0.2, '0.3'),
                                      (0.1 + 0.2, '0.30000000000000004 ')])
def test_l6b_text_of_another_return_refused(r, wrong, tmp_path, monkeypatch):
    """L6b: a kernel of return fraction r (r = 1 carrying the 0.5 text included) with a (6m)
    item stating another number, untrimmed (1.0), %g-rounded (0.333333) or rounded (0.3) is
    refused on write and on read."""
    text = item6m_at(wrong)
    assert text != _six_m(LOOP_KERNEL(r).labels['approximations'])[0]
    bad = _edit(LOOP_KERNEL(r), _swap_6m(text))
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.write_kernel(bad, tmp_path/'w')
    with monkeypatch.context() as mp:
        mp.setattr(sg, '_require_kernel_labels', lambda kern, what: None)
        sg.write_kernel(bad, tmp_path/'r')
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.read_kernel(tmp_path/'r')


@pytest.mark.parametrize('r, t', RF_TEXT)
def test_l6b_round_trip_keeps_the_r_text(r, t, tmp_path):
    """L6b: write_kernel then read_kernel round-trips the kernel with the (6m) text of r
    (0.5 included), labels, K, sha256 and record equal."""
    k = LOOP_KERNEL(r)
    sg.write_kernel(k, tmp_path/'k')
    back = sg.read_kernel(tmp_path/'k')
    np.testing.assert_array_equal(back.K, k.K)
    assert back.sha256 == k.sha256
    assert _six_m(back.labels['approximations']) == [item6m_at(t)]
    assert list(back.labels['approximations']) == loop_items_t(t)
    assert back.labels['operator']['return_fraction'] == r


def loop_items_t(t: str) -> list:
    return [item6m_at(t) if a == ITEM6M else a for a in CARD_MSRE if a != ITEM6S]


def test_l6b_labels_operator_r_rules_the_check(tmp_path):
    """L6b: the text is judged against the labels operator's return_fraction (which the
    record check has matched), not against the text at r = 1: the same kernel with its
    operator and record both at 0.25 and the 0.5 text is refused, and with the 0.25 text
    accepted."""
    k = _edit(LOOP_KERNEL(0.5), *_both('return_fraction', 0.25))
    with pytest.raises(ValueError, match=r'\(6m\)'):
        sg.write_kernel(k, tmp_path/'bad')
    ok = _edit(k, _swap_6m(item6m_at('0.25')))
    sg.write_kernel(ok, tmp_path/'ok')
    assert _six_m(sg.read_kernel(tmp_path/'ok').labels['approximations']) == [item6m_at('0.25')]


# L6c: the anchor
BAD_SETS_6M = {
    'no anchor': CARD_MSRE[6].replace('with return fraction 1', 'with a full return'),
    'anchor twice': CARD_MSRE[6] + ' (again with return fraction 1 and no emission)',
    'anchor twice, first one off': CARD_MSRE[6].replace(
        'with return fraction 1 and', 'with return fraction 2 and') +
        ' (again with return fraction 1 and no emission)',
    'return fraction 2': CARD_MSRE[6].replace('return fraction 1 ', 'return fraction 2 '),
    'return fraction 1.0': CARD_MSRE[6].replace('return fraction 1 ', 'return fraction 1.0 '),
    'no tail': CARD_MSRE[6].replace('return fraction 1 and no emission',
                                    'return fraction 1, no emission'),
}


@pytest.mark.parametrize('case', sorted(BAD_SETS_6M))
def test_l6c_anchor_refused_by_flowing_state(case, monkeypatch):
    """L6c: flowing_state refuses (ValueError naming (6m)) a set whose (6m) item does not hold
    'with return fraction ' exactly once followed by '1 and no emission'; before the solve."""
    approx = tuple(BAD_SETS_6M[case] if a == CARD_MSRE[6] else a for a in CARD_MSRE)
    bad = ts1f_set(P3F, approx)
    with monkeypatch.context() as mp:
        def boom(*a, **kw):
            raise AssertionError('the solve ran before the label check')
        mp.setattr(sg, 'lambda_mode', boom)
        with pytest.raises(ValueError, match=r'\(6m\)'):
            sg.flowing_state(bad, 1, u=U, loop_time_s=TAU, return_fraction=0.5)
        with pytest.raises(ValueError, match=r'\(6m\)'):
            sg.flowing_state(bad, 1, u=U, loop_time_s=TAU, return_fraction=1.0)


@pytest.mark.parametrize('case', sorted(BAD_SETS_6M))
def test_l6c_open_inlet_unchanged_by_the_anchor(case):
    """L6c / rule 5: the anchor is judged with a loop only: static_state of the same set
    works and keeps the set's own labels, and its stagnant kernel drops the (6m) item, as at
    29d6767."""
    approx = tuple(BAD_SETS_6M[case] if a == CARD_MSRE[6] else a for a in CARD_MSRE)
    st = sg.static_state(ts1f_set(P3F, approx), 2)
    assert list(st.record['labels']['approximations']) == list(approx)
    k = _kern(st=st, s=ts1f_set(P3F, approx))
    assert list(k.labels['approximations']) == [a for a in approx if not a.startswith('(6m)')]


def test_l6c_noise_kernel_refuses_a_state_with_an_unanchored_set():
    """L6c: noise_kernel of a loop state with a set whose (6m) item lacks the anchor is
    refused, naming noise_kernel and (6m)."""
    bad = ts1f_set(P3F, tuple(BAD_SETS_6M['no anchor'] if a == CARD_MSRE[6] else a
                              for a in CARD_MSRE))
    with pytest.raises(ValueError, match=r'noise_kernel.*\(6m\)|\(6m\).*noise_kernel'):
        _kern(st=FSTATE('P3F', 2, 0.5), s=bad)


# L6d: bitwise against 29d6767 (the parent of the amendment)
OLD_SHA = '29d6767c2427b885aa41b75c75b39f722cf0ac25'

_OLD_SCRIPT = r"""
import importlib.util, pickle, sys
sys.path.insert(0, sys.argv[4])
spec = importlib.util.spec_from_file_location('_flow_at_old', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules['_flow_at_old'] = mod
spec.loader.exec_module(mod)
sg = mod.sg
assert sg.__file__.startswith(sys.argv[2]), sg.__file__
out = {}
for r in (1.0, 0.5):
    st = mod.FSTATE('P3F', 2, r)
    k = mod._kern(r)
    out[r] = dict(k_state=st.k, phi0=st.phi0, srec=sg._thaw(st.record), K=k.K,
                  krec=sg._thaw(k.record), klab=sg._thaw(k.labels), ksha=mod._masked_sha(sg, k))
sst = sg.static_state(mod.SET(), 2)
sk = mod._kern(st=sst)
out['stag'] = dict(k_state=sst.k, phi0=sst.phi0, srec=sg._thaw(sst.record), K=sk.K,
                   krec=sg._thaw(sk.record), klab=sg._thaw(sk.labels), ksha=mod._masked_sha(sg, sk))
pickle.dump(out, open(sys.argv[3], 'wb'))
"""


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _same(a, b, path='') -> list:
    """Paths at which a and b differ bit for bit (arrays by bytes, floats by ==)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f'{path}: keys {sorted(set(a) ^ set(b))}'] if set(a) != set(b) else []
        for key in sorted(set(a) & set(b), key=str):
            out += _same(a[key], b[key], f'{path}/{key}')
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f'{path}: length']
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _same(x, y, f'{path}[{i}]')]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return [] if (a.dtype == b.dtype and a.shape == b.shape
                      and a.tobytes() == b.tobytes()) else [f'{path}: array']
    return [] if (type(a) is type(b) and a == b) else [f'{path}: {a!r} != {b!r}']


VERSION_MASK = '<msrnoise version masked>'


def _mask_version(obj):
    """A copy of obj with every msrnoise_version value (at any depth) replaced by
    VERSION_MASK; the keys stay and nothing else changes."""
    if isinstance(obj, dict):
        return {k: (VERSION_MASK if k == 'msrnoise_version' else _mask_version(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask_version(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_mask_version(v) for v in obj)
    return obj


def _masked_sha(sgm, k) -> str:
    """The kernel's sha256 (of its npz, which holds the record) with the record's
    msrnoise_version masked (_mask_version); sgm is the surrogate module of k."""
    return dataclasses.replace(k, record=_mask_version(sgm._thaw(k.record))).sha256


@lru_cache(maxsize=None)
def _old_outputs():
    import tarfile
    import io
    import pickle
    import subprocess
    import tempfile
    env = _clean_env()
    probe = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', OLD_SHA + '^{commit}'],
                           env=env, capture_output=True)
    if probe.returncode != 0:
        return None
    tar = subprocess.run(['git', '-C', str(ROOT), 'archive', OLD_SHA, 'src'], env=env,
                         capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory(prefix='p6c_l6d_') as td:
        tmp = Path(td)
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            tf.extractall(tmp, filter='data')
        script = tmp/'old.py'
        script.write_text(_OLD_SCRIPT)
        out = tmp/'out.pkl'
        env['PYTHONPATH'] = str(tmp/'src')
        subprocess.run([sys.executable, str(script), str(Path(__file__).resolve()),
                        str(tmp/'src'), str(out), str(Path(__file__).resolve().parent)],
                       env=env, check=True, capture_output=True)
        return pickle.loads(out.read_bytes())


def _new_outputs(r):
    st, k = FSTATE('P3F', 2, r), LOOP_KERNEL(r)
    return dict(k_state=st.k, phi0=st.phi0, srec=sg._thaw(st.record), K=k.K,
                krec=sg._thaw(k.record), klab=sg._thaw(k.labels), ksha=_masked_sha(sg, k))


def _restate(x, old_text, new_text):
    """x with every string equal to old_text replaced by new_text (recursively)."""
    if isinstance(x, dict):
        return {k: _restate(v, old_text, new_text) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_restate(v, old_text, new_text) for v in x)
    return new_text if isinstance(x, str) and x == old_text else x


def test_l6d_bitwise_against_the_parent():
    """L6d: stagnant outputs and, on L3-I's settings, K, k, phi0 and the records are bit for
    bit those of 29d6767 (computed in a child on an export of that commit, so on the same
    OpenBLAS kernel); at r = 1 the labels and the kernel sha256 too; at r = 0.5 the old
    outputs with their (6m) text replaced by the r = 0.5 text are the new ones, and only the
    kernel sha256 (it covers the labels) differs. Every msrnoise_version value is masked
    on both sides, in the kernel sha256 too (_masked_sha: the npz holds the record; the
    package version, owner 2026-12-04, "Mask msrnoise_version")."""
    old = _old_outputs()
    if old is None:
        pytest.skip(f'{OLD_SHA[:7]} is not in this repository')
    old = _mask_version(old)
    sst = sg.static_state(SET(), 2)
    sk = _kern(st=sst)
    new_stag = _mask_version(dict(k_state=sst.k, phi0=sst.phi0, srec=sg._thaw(sst.record), K=sk.K,
                                  krec=sg._thaw(sk.record), klab=sg._thaw(sk.labels), ksha=_masked_sha(sg, sk)))
    assert _same(old['stag'], new_stag) == []
    assert _same(old[1.0], _mask_version(_new_outputs(1.0))) == []
    new = _mask_version(_new_outputs(0.5))
    for key in ('k_state', 'phi0', 'K'):
        assert _same(old[0.5][key], new[key]) == []
    assert old[0.5]['klab']['approximations'] != new['klab']['approximations']
    restated = _restate(old[0.5], CARD_MSRE[6], item6m_at('0.5'))
    assert _same({k: v for k, v in restated.items() if k != 'ksha'},
                 {k: v for k, v in new.items() if k != 'ksha'}) == []
    assert old[0.5]['ksha'] != new['ksha']


# ================================================================ texts and the plane deck rule
def test_msre_approximations_are_the_cards():
    """MSRE_APPROXIMATIONS and MSRE_PLANE_APPROXIMATIONS equal the card's
    texts item by item (eleven items each, (6s) and (6m) as prefixes)."""
    assert tuple(sg.MSRE_APPROXIMATIONS) == CARD_MSRE
    assert tuple(sg.MSRE_PLANE_APPROXIMATIONS) == _card_msre_plane()
    assert sg.STATIC_FUEL_PREFIX == '(6s)' and sg.FLOWING_FUEL_PREFIX == '(6m)'
    plane = sg.MSRE_PLANE_APPROXIMATIONS
    assert plane[0].endswith(', except D (item 2)')
    assert 'r = 156.21 cm' in plane[8] and 'r = 90 cm' not in plane[8]


def test_l7_tool_texts():
    """L7: once P6a has landed, the import tool's MSRE_APPROXIMATIONS equal
    the module's (and the card's) item by item."""
    spec = importlib.util.spec_from_file_location('_mgxs_surrogate_p6c', ROOT/'tools'
                                                  / 'mgxs_surrogate.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    if not hasattr(tool, 'MSRE_APPROXIMATIONS'):
        pytest.skip('P6a (the MSRE deck profile of the import tool) has not landed')
    assert len(tool.MSRE_APPROXIMATIONS) == len(sg.MSRE_APPROXIMATIONS)
    for a, b in zip(tool.MSRE_APPROXIMATIONS, sg.MSRE_APPROXIMATIONS):
        assert a == b
    assert tuple(tool.MSRE_APPROXIMATIONS) == CARD_MSRE


def _plane_file(path: Path, s: sg.SurrogateSet) -> Path:
    """A one-structure plane.npz in the import tool's layout for set s."""
    R_, G = s.n_regions, s.groups
    rng = np.random.default_rng(6)
    D_J = s.D*rng.uniform(0.9, 1.1, (R_, G))
    mask = np.zeros((R_, G), bool)
    mask[0] = True
    parts = dict(D_J=D_J, D_J_std=0.01*D_J, D_plane=np.where(mask, s.D, D_J),
                 D_plane_std=np.where(mask, s.D_std, 0.01*D_J), unresolved=mask,
                 Sigma_L=0.5*s.sigma_a, Sigma_L_std=0.01*s.sigma_a)
    arrays = {f'{s.group_structure}__{k}': np.asarray(v) for k, v in parts.items()}
    arrays['z_edges_cm'] = np.asarray(s.z_edges_cm)
    meta = dict(kind=sg.PLANE_KIND, structures=[s.group_structure],
                z_set_sha256={s.group_structure: s.sha256}, k0=3, k1=3+R_-1,
                group_edges_ev_msrnoise={s.group_structure: s.group_edges_ev.tolist()},
                n_replicas=5, seeds=[1, 2, 3, 4, 5], rules={}, thresholds={})
    arrays['metadata'] = np.array(json.dumps(meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as fh:
        np.savez(fh, **arrays)
    return path


@pytest.mark.parametrize('deck', ['msre', 'triga'])
def test_plane_set_follows_the_deck(deck, tmp_path):
    """with_plane_homogenization: an MSRE set (a (6m) item) gets
    MSRE_PLANE_APPROXIMATIONS and the r = 156.21 cm cylinder in its
    provenance; a TRIGA set PLANE_APPROXIMATIONS and r = 90 cm."""
    s = SET('P3F', deck)
    out = sg.with_plane_homogenization(s, _plane_file(tmp_path/'plane.npz', s))
    text = sg._thaw(out.provenance)['plane']['transverse_leakage']
    if deck == 'msre':
        assert tuple(out.approximations) == _card_msre_plane()
        assert 'r = 156.21 cm' in text and 'r = 90 cm' not in text
        st = sg.flowing_state(out, 2, u=U, loop_time_s=TAU)
        k = _kern(st=st, s=out)
        assert list(k.labels['approximations']) == [
            a for a in _card_msre_plane() if a != ITEM6S]
    else:
        assert tuple(out.approximations) == sg.PLANE_APPROXIMATIONS
        assert 'r = 90 cm' in text and 'r = 156.21 cm' not in text


UNKNOWN_DECKS = {
    'no fuel item': tuple(a for a in sg.APPROXIMATIONS if a != TRIGA6),
    'MSRE (6s) only': tuple(a for a in CARD_MSRE if a != ITEM6M),
    'TRIGA (6) and (6m)': sg.APPROXIMATIONS + (ITEM6M,),
    'TRIGA (6) and (6s)': sg.APPROXIMATIONS + (ITEM6S,),
}


@pytest.mark.parametrize('case', sorted(UNKNOWN_DECKS))
def test_plane_set_of_an_unknown_deck_refused(case, tmp_path):
    """with_plane_homogenization refuses a set of an unknown deck (neither
    TRIGA's (6) alone nor a (6m) item without it)."""
    s = ts1f_set(P3F, UNKNOWN_DECKS[case])
    with pytest.raises(ValueError, match='unknown deck'):
        sg.with_plane_homogenization(s, _plane_file(tmp_path/'plane.npz', s))
