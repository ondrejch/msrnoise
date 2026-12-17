"""TASK-20261015-01 P4b: the noise kernels of msrnoise.surrogate
(``noise_kernel``, its modes and detectors, ``write_kernel`` and
``read_kernel``), card criteria K1-K7.

References are the test author's, written from the card (D7-D13, K1-K7)
and the documented FV equations, not from the implementation:

* the FV block A(omega) of the critical system (every nu_sigma_f / k_FV)
  assembled densely by ``tests/fv_percell_ref.py`` (``blocks``: no msrnoise
  assembly), or sparsely from its steady ``sparse_blocks`` plus the
  omega terms s/v and s for the record surrogate; per-cell arrays expanded
  from the region arrays here (np.repeat), never through ``cell_arrays``;
* the mode right-hand sides and detector rows of D9 transcribed from the
  card: absorption b_g = -phi0_g on W; the relative fission mode
  b_n,g = chi_p,g sum_h (1 - beta_h) (nu_sigma_f,h / k) phi0_h and
  b_C,i = sum_h beta_ih (nu_sigma_f,h / k) phi0_h on W; the source mode
  1/|W| on W; the flux detector (1/|W|) sum_W dx phi_g; the fission-rate
  detector sum_W sum_h (nu_sigma_f,h / k) phi_h dx; window cells from the
  test author's own face coordinates in z (z_lo != 0);
* K = r^T A^-1 b by a dense numpy solve, checked within 10 kappa_1 eps
  (kappa_1 = ||A||_1 ||A^-1||_1 from the dense inverse; AGENTS.md, the
  1/omega pole rule, C = 10);
* K1's exact reference is the card's ``flowing.point_source_response``
  on ``regions(u)`` with nu_sigma_f / k_FV (multiple shooting, a source
  problem); the stagnant limit by R = 2 G(1e-2) - G(2e-2) (D7), the
  extrapolation direction itself checked on the exact reference (R from
  (1e-2, 2e-2) against R from (2.5e-3, 5e-3) at 1 and 10 rad/s, where the
  u-dependence is linear: their difference is 0.015 and 0.0034 of
  |G(1e-2) - G(2e-2)|, the reversed direction 2.25);
* K4's identity is ``mpact.noise_kernel`` (the card's named comparator),
  on a one-region set and on a four-region set with one uniform scatter,
  reflecting faces (mpact's block has them).

Default suite (synthetic 'z' sets, no 00runs/ input):

* SYN_EQ: nine 2 cm slices (z_lo = -19 cm; reflector | six fuel slices |
  two reflector slices), G = 2, C = 2 (beta by fissioning group,
  chi_d != chi_p, lambda 0.08 and 1.2 /s), an upscatter, chi_p per region,
  D != 1, k_FV = 0.5617 (far from 1): K1 (both parts, e <= 5e-3 at
  dz = 0.25 cm on Omega_G, order >= 1.6 between dz = 0.5 and 0.25 at
  Omega_P), K2, K6.
* SYN_UNEQ: the same media on unequal slices (4, 2, 3, 2.5, 3, 2, 3.5, 3,
  2 cm), so the cell widths differ and dx-weighting is visible: the
  identity against the dense reference (both routes, both face pairs,
  Omega_DC and Omega_W points, every mode and detector kind, windows over
  region edges and one-cell windows), R0 and K_relative, the solve count
  (one splu per omega, trans 'N' per mode, 'T' per detector), K3 on m = 2,
  every refusal (K5: omega <= 0, a non-critical state, a state of another
  set, mesh or inlet, windows off the cell faces or the slab), K5's
  artifacts (labels with item (6), the manifest last, every sha256, the
  reader's refusals on artifacts re-packed here with consistent hashes);
  the per-item label rule (each of D13 items (6) and (7) kept only when
  true of the operator: (6) only at u = 1e-8 cm/s, (7) only on two
  zero-flux faces; on all four face pairs at u = 1e-8, 1e-9 and 1e-2 cm/s,
  written and read back at 1e-8, refused elsewhere; the set's own order
  kept, by value, on a set whose list is reversed).
  (Equal slices for K1: on unequal neighbouring cells across a D jump
  flowing.leakage's harmonic face D over the centre distance is first
  order, so k_FV and K converge at order 1.2-1.5 there; not P4b's code.)
* K4 on uniform-scatter sets (one region, and four regions), dx = 1.1 cm,
  every pair of perturbed and read groups.

Runs of record (``00runs/``, skipped when absent or unreadable): since
TASK-20261130-01 P6 the P4b kernels of record
(``00runs/wp2_surrogate/2026-10-22/p4b/``) and the P4c4 record are checked by a
record pin (the manifest, the record's own hash list, and every file read),
a verdict pin (run_record.json: no stop, every judged gate passed, the readings
of record) and one reader smoke per format (``read_kernel`` on a kernel of
record, ``surrogate.read`` on a record set and a plane set, P4c3's
ce_reference.npz); the re-derivations of the stored kernels and of K2-K8 on the
records are at ``refs/test-trim/pre-p6``. Opt-in ``MSRNOISE_WP2_P4B_FULL=1``
(about 70 s): K1 on the record surrogate as the card states it (five
source positions, both groups, Omega_G at dz = 0.25 cm, the order at
Omega_P), K7 (reported) and K1 on the plane set.

Mutants (the card's minimum and the implementer's list) are killed in the
default suite, none by the record tests alone: the delayed emission
without lambda (dense reference, K1, K4), trans='H' (K3, the solve spy,
the dense reference), the mode sign and group 0's phi0 in group 1's mode
(dense reference, K4), detector weights of the wrong group (dense
reference, K4, R0), a window off by one cell (dense reference, K4, R0),
and the Richardson direction (``test_k1_richardson_direction``: it is
invisible at Omega_G, where |G(1e-2) - G(2e-2)| is 5e-7 of the response).

P4c4 (the same kernels on the plane sets of P4c3; the section at the end of
this module): default-suite synthetic tests with a ``transverse_leakage``
member (dense reference on both routes, K4 against ``mpact`` on sigma_a +
Sigma_L, K1 against ``regions(u)``) kill the member mutants (dropped in the
dynamic operator, in ``cell_arrays``, in ``regions()``, folded twice) with no
``00runs/`` input.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import os
import re
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import fv_percell_ref as R
from msrnoise import flowing, mpact
from msrnoise import surrogate as sg
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(float).eps)
FULL = os.environ.get('MSRNOISE_WP2_P4B_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P4B_FULL=1')

# D10 (exact doubles: 10 ** (k/4))
OMEGA_W = [10.0**(k/4.0) for k in range(13)]
OMEGA_G = OMEGA_W[4:]
OMEGA_P = [10.0, 100.0, 1000.0]
OMEGA_DC = [0.01, 0.03, 0.1, 0.3]
U_REF = (1e-2, 2e-2)            # D7's exact-reference speeds
C_POLE = 10.0                   # AGENTS.md: C fixed before any ratio is seen
ITEM6 = '(6) the stagnant limit u = 1e-8 cm/s with an open inlet (TRIGA)'
ITEM7 = '(7) the slab truncated with zero-flux faces'


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def richardson(g_u, g_2u):
    """D7: R = 2 G(u) - G(2u), the linear extrapolation to u = 0."""
    return 2.0*np.asarray(g_u) - np.asarray(g_2u)


# ================================================================ synthetic sets
def syn_set(widths=(2.0,)*9, z_lo: float = -19.0, **edit) -> sg.SurrogateSet:
    """Nine regions (0 reflector, 1-6 fuel, 7-8 reflectors), G = 2, C = 2."""
    w = np.asarray(widths, dtype=float)
    R_ = w.size
    assert R_ == 9
    fuel = np.array([0, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    D = np.array([[1.15, 0.25], [1.40, 0.42], [1.38, 0.40], [1.42, 0.43], [1.36, 0.41],
                  [1.41, 0.44], [1.39, 0.39], [1.18, 0.27], [0.95, 0.85]])
    v = np.array([[1.6e+7, 3.1e+5]]*R_)*np.linspace(0.97, 1.03, R_)[:, None]
    sa = np.array([[4.0e-4, 1.9e-2], [2.4e-3, 6.0e-2], [2.5e-3, 6.3e-2], [2.3e-3, 5.8e-2],
                   [2.6e-3, 6.5e-2], [2.4e-3, 6.1e-2], [2.5e-3, 5.9e-2], [4.2e-4, 2.0e-2],
                   [1.0e-4, 3.0e-4]])
    ns = np.zeros((R_, 2))
    ns[fuel] = np.array([[3.4e-3, 1.05e-1], [3.5e-3, 1.10e-1], [3.3e-3, 1.02e-1],
                         [3.6e-3, 1.12e-1], [3.4e-3, 1.07e-1], [3.5e-3, 1.04e-1]])
    sc = np.zeros((R_, 2, 2))
    sc[:, 1, 0] = [4.4e-2, 1.9e-2, 1.95e-2, 1.85e-2, 2.0e-2, 1.9e-2, 1.92e-2, 4.3e-2, 6.0e-3]
    sc[:, 0, 1] = [1.5e-4, 0.0, 3.0e-5, 0.0, 2.0e-5, 0.0, 0.0, 1.4e-4, 1.0e-4]
    sc[:, 0, 0] = 1.0e-3*np.arange(R_)/R_          # in-group: cancels in the out-scatter
    chi = np.array([[0.99, 0.01]]*R_)
    chi[fuel] = [[0.975, 0.025], [0.97, 0.03], [0.98, 0.02], [0.965, 0.035],
                 [0.972, 0.028], [0.978, 0.022]]
    arrays = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns, chi_prompt=chi,
        scatter=sc, flux=np.ones((R_, 2)), fission_production=ns.sum(axis=1),
        beta=np.array([[4.0e-3, 9.0e-3], [6.0e-3, 2.0e-3]]),
        chi_delayed=np.array([[0.80, 0.20], [0.92, 0.08]]),
        lambda_=np.array([0.08, 1.2]),
        beta_region=np.zeros((R_, 2, 2)), lambda_region=np.zeros((R_, 2)),
        chi_fallback=~fuel, group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=z_lo + np.concatenate([[0.0], np.cumsum(w)]))
    arrays.update(edit)
    return sg.SurrogateSet(group_structure='CASMO-2', layout='z', provenance=_prov(),
                           **arrays)


def _prov() -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


def uniform_set(R_: int) -> sg.SurrogateSet:
    """K4: R_ regions on z = [-7, 6.2] cm (equal widths), one (G, G) scatter
    in every region (an upscatter), G = 2, C = 2; R_ = 1 is the card's
    one-region set, R_ = 4 a reflector | fuel | fuel | reflector variant."""
    w = np.full(R_, 13.2/R_)
    if R_ == 1:
        D = np.array([[1.3, 0.38]])
        sa = np.array([[2.4e-3, 6.0e-2]])
        ns = np.array([[3.5e-3, 1.1e-1]])
        chi = np.array([[0.97, 0.03]])
        v = np.array([[1.6e+7, 3.0e+5]])
    else:
        D = np.array([[1.15, 0.25], [1.40, 0.42], [1.36, 0.40], [1.2, 0.3]])
        sa = np.array([[4.0e-4, 1.9e-2], [2.4e-3, 6.0e-2], [2.6e-3, 6.4e-2], [5.0e-4, 2.2e-2]])
        ns = np.array([[0.0, 0.0], [3.5e-3, 1.1e-1], [3.3e-3, 1.05e-1], [0.0, 0.0]])
        chi = np.array([[0.99, 0.01], [0.97, 0.03], [0.975, 0.025], [0.99, 0.01]])
        v = np.array([[1.6e+7, 3.0e+5]]*4)*np.array([[1.0], [1.01], [0.99], [1.02]])
    S = np.array([[0.0, 2.0e-4], [1.9e-2, 0.0]])
    sc = np.repeat(S[None], R_, axis=0)
    arrays = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns, chi_prompt=chi,
        scatter=sc, flux=np.ones((R_, 2)), fission_production=ns.sum(axis=1),
        beta=np.array([[4.0e-3, 9.0e-3], [6.0e-3, 2.0e-3]]),
        chi_delayed=np.array([[0.80, 0.20], [0.92, 0.08]]),
        lambda_=np.array([0.08, 1.2]),
        beta_region=np.zeros((R_, 2, 2)), lambda_region=np.zeros((R_, 2)),
        chi_fallback=ns.sum(axis=1) == 0, group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=-7.0 + np.concatenate([[0.0], np.cumsum(w)]))
    return sg.SurrogateSet(group_structure='CASMO-2', layout='z', provenance=_prov(),
                           **arrays)


UNEQUAL = (4.0, 2.0, 3.0, 2.5, 3.0, 2.0, 3.5, 3.0, 2.0)


@lru_cache(maxsize=None)
def SYN_EQ() -> sg.SurrogateSet:
    return syn_set()


@lru_cache(maxsize=None)
def SYN_UNEQ() -> sg.SurrogateSet:
    return syn_set(UNEQUAL)


@lru_cache(maxsize=None)
def state_of(which: str, m: int, u: float = sg.STAGNANT_U, left='zero_flux',
             right='zero_flux'):
    s = {'eq': SYN_EQ, 'uneq': SYN_UNEQ}[which]()
    if (left, right) == ('zero_flux', 'zero_flux'):
        return sg.static_state(s, m, u=u)
    return faced_state(s, m, u, left, right)


def faced_state(s, m, u, left, right, loop_time_s=None):
    """lambda_mode on the product's cell_arrays(m, u) with any faces (the
    states noise_kernel accepts besides static_state)."""
    ca = s.cell_arrays(m, u)
    return sg.lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                          s.precursors(), u=ca['u'], scatter=ca['scatter'],
                          chi_prompt=ca['chi_prompt'], groups=ca['groups'], left=left,
                          right=right, loop_time_s=loop_time_s)


# ================================================================ the test author's FV side
def my_cells(s: sg.SurrogateSet, m: int) -> dict:
    """Each region cut into m equal cells; per-cell arrays by np.repeat of
    the region rows; faces in deck z (z_lo + cumulated widths)."""
    dz = np.diff(np.asarray(s.z_edges_cm, dtype=float))
    w = np.repeat(dz/m, m)
    reg = np.repeat(np.arange(s.n_regions), m)
    T = lambda a: np.ascontiguousarray(np.asarray(a)[reg].T)       # noqa: E731
    faces = float(s.z_edges_cm[0]) + np.concatenate([[0.0], np.cumsum(w)])
    return dict(w=w, reg=reg, faces=faces, D=T(s.D), v=T(s.v), sa=T(s.sigma_a),
                ns=T(s.nu_sigma_f), chi=T(s.chi_prompt),
                S=np.ascontiguousarray(np.asarray(s.scatter)[reg].transpose(1, 2, 0)),
                n=w.size, G=s.groups, C=s.families, L=float(dz.sum()))


def my_window(c: dict, window) -> np.ndarray:
    """Cells whose two faces lie in [z0, z1] (1e-9 L slack for roundoff)."""
    z0, z1 = window
    tol = 1e-9*c['L']
    f = c['faces']
    inside = (f[:-1] >= z0 - tol) & (f[1:] <= z1 + tol)
    return np.flatnonzero(inside)


def cell_window(c: dict, i: int) -> tuple:
    return (float(c['faces'][i]), float(c['faces'][i+1]))


def my_rhs(c: dict, st, spec) -> np.ndarray:
    kind, g, window = spec
    n, G, C = c['n'], c['G'], c['C']
    cells = my_window(c, window)
    assert cells.size
    b = np.zeros(n*(G+C), dtype=complex)
    phi0 = np.asarray(st.phi0)
    k = st.k
    if kind == 'absorption':
        b[g*n + cells] = -phi0[g, cells]
    elif kind == 'source':
        b[g*n + cells] = 1.0/float(c['w'][cells].sum())
    elif kind == 'fission':
        beta = np.array([p['beta'] for p in st.problem['precursors']], dtype=float)
        bh = beta.sum(axis=0)
        prod = (c['ns'][:, cells]/k)*phi0[:, cells]               # (G, |W|)
        for gg in range(G):
            b[gg*n + cells] = c['chi'][gg, cells]*((1.0 - bh)[:, None]*prod).sum(axis=0)
        for i in range(C):
            b[(G+i)*n + cells] = (beta[i][:, None]*prod).sum(axis=0)
    else:
        raise AssertionError(kind)
    return b


def my_row(c: dict, st, spec) -> np.ndarray:
    kind, g, window = spec
    n, G, C = c['n'], c['G'], c['C']
    cells = my_window(c, window)
    r = np.zeros(n*(G+C))
    if kind == 'flux':
        r[g*n + cells] = c['w'][cells]/float(c['w'][cells].sum())
    elif kind == 'fission_rate':
        for h in range(G):
            r[h*n + cells] = (c['ns'][h, cells]/st.k)*c['w'][cells]
    else:
        raise AssertionError(kind)
    return r


def my_A(c: dict, st, omega: float) -> np.ndarray:
    """Dense A(omega) of the critical system (fv_percell_ref.blocks, nu_sigma_f
    divided by the state's k), the state's faces, speed and an open inlet."""
    p = st.problem
    A0, B = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns']/st.k, c['chi'], c['S'],
                     [dict(x) for x in p['precursors']], u=float(p['u']), omega=omega,
                     left=p['left'], right=p['right'])
    return A0 + B


def kappa1(A: np.ndarray) -> float:
    return float(np.abs(A).sum(axis=0).max()*np.abs(np.linalg.inv(A)).sum(axis=0).max())


def prod_mode(spec):
    kind, g, w = spec
    return {'absorption': lambda: sg.absorption_mode(g, w), 'fission': lambda: sg.fission_mode(w),
            'source': lambda: sg.source_mode(g, w)}[kind]()


def prod_det(spec):
    kind, g, w = spec
    return sg.flux_detector(g, w) if kind == 'flux' else sg.fission_rate_detector(w)


def my_kernel(c, st, modes, dets, omegas):
    """K[f, d, j] = r_d^T A(omega_f)^-1 b_j (dense numpy solve) and kappa_1."""
    Bm = np.stack([my_rhs(c, st, m) for m in modes], axis=1)
    Rm = np.stack([my_row(c, st, d) for d in dets], axis=0)
    K = np.empty((len(omegas), len(dets), len(modes)), dtype=complex)
    kap = []
    for f, w in enumerate(omegas):
        A = my_A(c, st, w)
        K[f] = Rm @ np.linalg.solve(A, Bm)
        kap.append(kappa1(A))
    return K, np.array(kap)


# windows on SYN_UNEQ (z edges -19, -15, -13, -10, -7.5, -4.5, -2.5, 1, 4, 6)
W_SLAB = (-19.0, 6.0)
W_FUEL3 = (-15.0, -7.5)         # fuel slices 1-3 (two region edges inside)
W_MIXED = (-10.0, 4.0)          # fuel slices 3-6 and reflector 7
W_REFL = (1.0, 6.0)             # reflectors 7-8: no fission there
W_LOW = (-19.0, -15.0)          # the lower reflector


def uneq_specs(m: int):
    c = my_cells(SYN_UNEQ(), m)
    one_fuel = cell_window(c, 2*m + 1)            # a fuel cell of region 2
    last = cell_window(c, c['n'] - 1)             # the slab's last cell
    modes = ([('absorption', g, w) for g in (0, 1) for w in (W_FUEL3, W_MIXED, W_REFL, W_SLAB)]
             + [('absorption', 1, one_fuel), ('absorption', 0, last)]
             + [('fission', None, w) for w in (W_FUEL3, W_MIXED, W_SLAB)]
             + [('fission', None, one_fuel)]
             + [('source', g, w) for g in (0, 1) for w in (W_MIXED, one_fuel)]
             + [('source', 1, W_LOW)])
    dets = ([('flux', g, w) for g in (0, 1) for w in (W_FUEL3, W_REFL, W_SLAB, one_fuel)]
            + [('flux', 1, last), ('flux', 0, W_LOW)]
            + [('fission_rate', None, w) for w in (W_FUEL3, W_MIXED, W_SLAB, one_fuel)])
    assert len(modes) != len(dets)
    return c, modes, dets


def kernel_of(which, m, modes, dets, omegas, route='forward', st=None, **kw):
    s = {'eq': SYN_EQ, 'uneq': SYN_UNEQ}[which]()
    st = state_of(which, m) if st is None else st
    return sg.noise_kernel(s, st, [prod_mode(x) for x in modes], [prod_det(x) for x in dets],
                           omegas, route=route, **kw)


def pole_check(K, ref, kap, what: str):
    """max|K - ref| <= C kappa_1 eps max|ref| at every omega (C = 10)."""
    ratios = []
    for f in range(K.shape[0]):
        bound = C_POLE*kap[f]*EPS*float(np.abs(ref[f]).max())
        err = float(np.abs(K[f] - ref[f]).max())
        ratios.append(err/bound)
        assert err <= bound, f'{what}: omega index {f}: {err:.3e} > {bound:.3e}'
    return max(ratios)


# ================================================================ identity with the dense reference
FACES = [('zero_flux', 'zero_flux'), ('reflecting', 'zero_flux'), ('zero_flux', 'reflecting')]
ID_OMEGAS = [0.01, 0.3, 1.0, 10.0**1.25, 1000.0]


@pytest.mark.parametrize('route', ['forward', 'adjoint'])
@pytest.mark.parametrize('faces', FACES, ids=lambda f: f'{f[0]}-{f[1]}')
def test_kernel_equals_dense_reference(route, faces):
    """Every mode kind (absorption in both groups, the relative fission mode
    with its precursor births, the source mode) and both detector kinds,
    windows over region edges, one-cell windows (the slab's last cell
    included) on unequal cells: K equals r^T A^-1 b of the test author's
    dense block within 10 kappa_1 eps max|K| at every omega (kappa_1 up to
    2.1e6; measured at most 3.3e-3 of that bound, per detector 4.7e-12
    relative); the state is lambda_mode on cell_arrays for the reflecting
    pairs (D8's faces)."""
    m = 4
    c, modes, dets = uneq_specs(m)
    st = state_of('uneq', m, sg.STAGNANT_U, *faces)
    kern = kernel_of('uneq', m, modes, dets, ID_OMEGAS, route=route, st=st)
    assert kern.K.shape == (len(ID_OMEGAS), len(dets), len(modes))
    assert kern.route == route
    ref, kap = my_kernel(c, st, modes, dets, ID_OMEGAS)
    ratio = pole_check(kern.K, ref, kap, f'{route} {faces}')
    assert ratio < 0.1                                    # measured <= 3.3e-3
    # every entry matters: no kernel row or column is identically zero
    assert np.all(np.abs(ref).max(axis=(0, 2)) > 0) and np.all(np.abs(ref).max(axis=(0, 1)) > 0)


def test_kernel_reference_sensitivities():
    """The reference itself separates the card's mutants: the delayed
    emission chi_d lambda (dropping lambda), the mode sign, the precursor
    births of the fission mode and the omega sign each move K by far more
    than the identity bound (the bound is 10 kappa_1 eps, ~1e-9 here)."""
    m = 4
    c, modes, dets = uneq_specs(m)
    st = state_of('uneq', m)
    ref, kap = my_kernel(c, st, modes, dets, [0.3])
    scale = float(np.abs(ref[0]).max())
    assert C_POLE*kap[0]*EPS < 1e-8
    # lambda dropped from the neutron rows' delayed emission
    p = [dict(x) for x in st.problem['precursors']]
    A0, B = R.blocks(c['w'], c['D'], c['v'], c['sa'], c['ns']/st.k, c['chi'], c['S'], p,
                     u=sg.STAGNANT_U, omega=0.3, left='zero_flux', right='zero_flux')
    A = A0 + B
    n, G = c['n'], c['G']
    for i, pr in enumerate(p):
        for g in range(G):
            blk = A[g*n:(g+1)*n, (G+i)*n:(G+i+1)*n]
            blk[np.arange(n), np.arange(n)] /= pr['lambda']
    Bm = np.stack([my_rhs(c, st, x) for x in modes], axis=1)
    Rm = np.stack([my_row(c, st, x) for x in dets], axis=0)
    K_m1 = Rm @ np.linalg.solve(A, Bm)
    assert np.abs(K_m1 - ref[0]).max() > 1e-3*scale
    # conjugate convention exp(-i omega t)
    conj, _ = my_kernel(c, st, modes, dets, [-0.3])
    assert np.abs(conj[0] - ref[0]).max() > 1e-3*scale


def test_kernel_record_R0_and_relative():
    """R0 is each detector's static reading of phi0 (the test author's rows
    on phi0), the whole-slab fission rate is 1 (unit production of the
    critical system, D8), K_relative = K / R0 per detector, and the record
    carries the operator, the route and the state's k."""
    m = 4
    c, modes, dets = uneq_specs(m)
    st = state_of('uneq', m)
    kern = kernel_of('uneq', m, modes, dets, [1.0])
    phi0 = np.concatenate([np.asarray(st.phi0).ravel(), np.zeros(c['n']*c['C'])])
    R0 = np.array([my_row(c, st, d) @ phi0 for d in dets])
    np.testing.assert_allclose(kern.R0, R0, rtol=1e-13, atol=0)
    slab = [i for i, d in enumerate(dets) if d == ('fission_rate', None, W_SLAB)]
    assert abs(kern.R0[slab[0]] - 1.0) <= 1e-13
    np.testing.assert_array_equal(kern.K_relative, kern.K/kern.R0[None, :, None])
    assert kern.record['k_fv'] == st.k
    assert kern.record['route'] == 'forward'
    assert kern.record['n_cells'] == c['n'] and kern.record['m'] == m
    assert list(kern.record['R0']) == kern.R0.tolist()
    assert kern.mode_names == [prod_mode(x).name for x in modes]
    assert kern.detector_names == [prod_det(x).name for x in dets]
    assert [d['kind'] for d in kern.detectors] == [x[0] for x in dets]
    assert [tuple(d['window_z_cm']) for d in kern.modes] == [tuple(map(float, x[2]))
                                                              for x in modes]
    np.testing.assert_array_equal(kern.f_hz, kern.omega_rad_s/(2*math.pi))


class _SpyLU:
    def __init__(self, lu, log):
        self._lu, self._log = lu, log

    def solve(self, b, trans='N'):
        self._log.append(trans)
        return self._lu.solve(b, trans=trans)


@pytest.mark.parametrize('route', ['forward', 'adjoint'])
def test_one_lu_per_omega_and_the_solves(route, monkeypatch):
    """One splu of A(omega) per omega; 'forward' solves once per mode
    (trans 'N'), 'adjoint' once per detector with trans='T' (never 'H':
    for a real row it gives conj(y), AGENTS.md)."""
    m = 2
    c, modes, dets = uneq_specs(m)
    st = state_of('uneq', m)
    calls = []
    real = sg.splu

    def spy(A, *a, **k):
        log = []
        calls.append((A.shape, log))
        return _SpyLU(real(A, *a, **k), log)

    monkeypatch.setattr(sg, 'splu', spy)
    omegas = [0.1, 10.0, 1000.0]
    kern = kernel_of('uneq', m, modes, dets, omegas, route=route, st=st)
    N = c['n']*(c['G'] + c['C'])
    assert [sh for sh, _ in calls] == [(N, N)]*len(omegas)
    want = ['N']*len(modes) if route == 'forward' else ['T']*len(dets)
    for _, log in calls:
        assert log == want
    assert kern.record['backward_error_axes'][1] == ('mode' if route == 'forward'
                                                     else 'detector')


# ================================================================ K3 routes
def test_k3_forward_and_adjoint_routes_m2():
    """K3 on the m = 2 mesh: the routes differ by at most 10 kappa_1 eps max|K|
    at every omega in Omega_W and Omega_DC, kappa_1 from the dense inverse of
    the test author's A(omega); both differ from the conjugate route
    (trans='H') by O(1)."""
    m = 2
    c, modes, dets = uneq_specs(m)
    st = state_of('uneq', m)
    omegas = OMEGA_DC + OMEGA_W
    kf = kernel_of('uneq', m, modes, dets, omegas, 'forward', st=st)
    ka = kernel_of('uneq', m, modes, dets, omegas, 'adjoint', st=st)
    worst = 0.0
    for f, w in enumerate(omegas):
        kap = kappa1(my_A(c, st, w))
        bound = C_POLE*kap*EPS*float(np.abs(kf.K[f]).max())
        diff = float(np.abs(kf.K[f] - ka.K[f]).max())
        assert diff <= bound, (w, diff, bound)
        worst = max(worst, diff/bound)
        # the conjugate route is visibly wrong at every omega > 0
        assert float(np.abs(np.conj(ka.K[f]) - kf.K[f]).max()) > 1e-6*np.abs(kf.K[f]).max()
    assert worst < 0.1


# ================================================================ K4 identity with mpact
@pytest.mark.parametrize('R_', [1, 4])
@pytest.mark.parametrize('pg,rg', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_k4_absorption_cell_kernels_equal_mpact(R_, pg, rg):
    """K4: absorption in one cell (delta sigma_a = 1 /cm, group pg) read by
    one-cell flux detectors (group rg) equals mpact.noise_kernel's
    K[omega, j, r] within 1e-13 relative, on a uniform-scatter set with
    reflecting faces (mpact's block), dx = 1.1 cm (|W| != 1)."""
    s = uniform_set(R_)
    m = 12//R_
    st = faced_state(s, m, sg.STAGNANT_U, 'reflecting', 'reflecting')
    c = my_cells(s, m)
    n = c['n']
    basis = mpact.BasisState(st.mesh, c['D'], c['v'], c['sa'], c['ns']/st.k, sg.STAGNANT_U,
                             np.asarray(s.scatter[0]), np.asarray(st.phi0), s.precursors(),
                             chi_prompt=c['chi'])
    omegas = [0.1, 1.0, 10.0, 1000.0]
    ref = mpact.noise_kernel(basis, omegas, pert_group=pg, response_group=rg)['kernel']
    modes = [sg.absorption_mode(pg, cell_window(c, j)) for j in range(n)]
    dets = [sg.flux_detector(rg, cell_window(c, r)) for r in range(n)]
    K = sg.noise_kernel(s, st, modes, dets, omegas).K
    for f in range(len(omegas)):
        err = np.abs(K[f] - ref[f].T).max()
        assert err <= 1e-13*np.abs(ref[f]).max(), (f, err)
    np.testing.assert_allclose(c['w'], 1.1, rtol=1e-14)


# ================================================================ K2 stagnant limit
def test_k2_stagnant_limit():
    """K2: kernels at u = 1e-8 and 1e-9 cm/s (each with its own critical
    state) agree within 1e-7 per detector on Omega_W (measured 4.2e-10)."""
    s = SYN_EQ()
    m = 4
    c = my_cells(s, m)
    wins = [(-17.0 + 2*j, -15.0 + 2*j) for j in range(6)] + [(-19.0, -1.0)]
    modes = sg.default_modes(s, wins)
    dets = sg.default_detectors(s, wins)
    st8 = sg.static_state(s, m)
    st9 = sg.static_state(s, m, u=1e-9)
    assert st9.problem['u'] == 1e-9
    K8 = sg.noise_kernel(s, st8, modes, dets, OMEGA_W).K
    K9 = sg.noise_kernel(s, st9, modes, dets, OMEGA_W).K
    e = np.abs(K8 - K9).max(axis=(0, 2))/np.abs(K9).max(axis=(0, 2))
    assert e.max() <= 1e-7
    assert c['n'] == 36 and len(modes) == 21 and len(dets) == 14


# ================================================================ K1 FV against the exact reference
K1_Z = (-18.0, -15.0, -11.0, -7.0, -3.0)      # reflector centre, fuel, upper reflector


@lru_cache(maxsize=None)
def exact_phi(which: str, k: float, u: float, x_src: float, group: int, omega: float,
              m: int) -> np.ndarray:
    """point_source_response at every cell centre of the m-mesh, (G, n), for
    the set's regions(u) with nu_sigma_f / k, zero-flux faces, open inlet."""
    s = {'eq': SYN_EQ, 'uneq': SYN_UNEQ}[which]() if isinstance(which, str) else which
    return _exact(s, k, u, x_src, group, omega, my_cells(s, m))


def _exact(s, k, u, x_src, group, omega, c):
    regs = s.regions(u)
    for r in regs:
        r['medium']['nu_sigma_f'] = [x/k for x in r['medium']['nu_sigma_f']]
    xs = 0.5*(c['faces'][:-1] + c['faces'][1:]) - float(s.z_edges_cm[0])
    out = flowing.point_source_response(regs[0]['medium'], s.precursors(), s.slab_length,
                                        None, 1.0, xs, x_src, omega, group=group,
                                        regions=regs, left='zero_flux', right='zero_flux')
    return np.atleast_2d(np.asarray(out['phi']))


def k1_errors(s, which, m, omegas, part: str, src_z=K1_Z):
    """e per (omega, source, group of the source, response group): FV (a) at
    u = 1e-2 against G(1e-2); (b) at u = 1e-8 against R = 2 G(1e-2) - G(2e-2)."""
    c = my_cells(s, m)
    n, G = c['n'], c['G']
    xc = 0.5*(c['faces'][:-1] + c['faces'][1:])
    cells = [int(np.argmin(np.abs(xc - z))) for z in src_z]
    u = U_REF[0] if part == 'a' else sg.STAGNANT_U
    st = sg.static_state(s, m, u=u)
    modes = [sg.source_mode(g, cell_window(c, i)) for i in cells for g in range(G)]
    dets = [sg.flux_detector(g, cell_window(c, i)) for g in range(G) for i in range(n)]
    K = sg.noise_kernel(s, st, modes, dets, omegas).K
    e = np.empty((len(omegas), len(cells), G, G))
    for f, w in enumerate(omegas):
        for a, i in enumerate(cells):
            x_src = float(xc[i] - s.z_edges_cm[0])
            for g in range(G):
                fv = K[f, :, a*G + g].reshape(G, n)
                if part == 'a':
                    ref = _exact_c(s, which, st.k, U_REF[0], x_src, g, w, m)
                else:
                    ref = richardson(_exact_c(s, which, st.k, U_REF[0], x_src, g, w, m),
                                     _exact_c(s, which, st.k, U_REF[1], x_src, g, w, m))
                for h in range(G):
                    e[f, a, g, h] = np.abs(fv[h] - ref[h]).max()/np.abs(ref[h]).max()
    return e


def _exact_c(s, which, k, u, x_src, g, w, m):
    if which is None:
        return _exact(s, k, u, x_src, g, w, my_cells(s, m))
    return exact_phi(which, k, u, x_src, g, w, m)


@pytest.mark.parametrize('part', ['a', 'b'])
def test_k1_fv_against_exact_synthetic(part):
    """K1 (a) and (b) on SYN_EQ (2 cm slices like the record): e <= 5e-3 in
    every group, source and omega in Omega_G at dz = 0.25 cm (m = 8;
    measured 1.81e-3), order >= 1.6 between dz = 0.5 and 0.25 at Omega_P
    (measured 1.83-1.99) for every source and group; the one-cell box source
    (density 1/dz) at the cell centre x_c is the point source at x_c."""
    s = SYN_EQ()
    e8 = k1_errors(s, 'eq', 8, OMEGA_G, part)
    assert e8.max() <= 5e-3, e8.max()
    e8p = e8[[OMEGA_G.index(w) for w in OMEGA_P]]
    e4p = k1_errors(s, 'eq', 4, OMEGA_P, part)
    order = np.log2(e4p.max(axis=3)/e8p.max(axis=3))
    assert order.min() >= 1.6, order.min()


@pytest.mark.parametrize('omega', [1.0, 10.0])
def test_k1_richardson_direction(omega):
    """D7's R = 2 G(1e-2) - G(2e-2) extrapolates the exact reference to
    u -> 0: on SYN_EQ, R from (1e-2, 2e-2) and R from (2.5e-3, 5e-3) agree
    within 0.25 |G(1e-2) - G(2e-2)| (measured 0.015 at 1 rad/s, 0.0034 at
    10 rad/s); the reversed direction 2 G(2u) - G(u) misses by 2.25 of it."""
    s = SYN_EQ()
    st = sg.static_state(s, 4)
    c = my_cells(s, 4)
    x_src = float(0.5*(c['faces'][9] + c['faces'][10]) - s.z_edges_cm[0])
    G = {u: _exact(s, st.k, u, x_src, 1, omega, c) for u in (1e-2, 2e-2, 2.5e-3, 5e-3)}

    def e(a, b):
        return max(np.abs(a[h] - b[h]).max()/np.abs(b[h]).max() for h in range(2))

    d = e(G[1e-2], G[2e-2])
    assert d > 1e-8                                   # the u-dependence is resolved
    assert e(richardson(G[1e-2], G[2e-2]), richardson(G[2.5e-3], G[5e-3])) <= 0.25*d
    # and the reversed extrapolation is not the stagnant limit
    rev = e(2*G[2e-2] - G[1e-2], 2*G[5e-3] - G[2.5e-3])
    assert rev >= 1.0*d


# ================================================================ K6 normalization
@pytest.mark.parametrize('cfac', [3.7, 0.25])
@pytest.mark.parametrize('route', ['forward', 'adjoint'])
def test_k6_normalization(cfac, route):
    """K6: phi0 -> c phi0 (and C0 -> c C0) scales K and R0 by c within 1e-14
    relative and leaves K / R_d0 invariant (within 1e-14)."""
    s = SYN_EQ()
    m = 4
    st = sg.static_state(s, m)
    stc = dataclasses.replace(st, phi0=cfac*np.asarray(st.phi0), C0=cfac*np.asarray(st.C0))
    wins = [(-17.0, -11.0), (-11.0, -5.0), (-19.0, -1.0)]
    modes = sg.default_modes(s, wins) + [sg.source_mode(0, (-13.0, -11.0))]
    dets = sg.default_detectors(s, wins)
    k1 = sg.noise_kernel(s, st, modes, dets, [0.1, 10.0, 1000.0], route=route)
    kc = sg.noise_kernel(s, stc, modes, dets, [0.1, 10.0, 1000.0], route=route)
    np.testing.assert_allclose(kc.R0, cfac*k1.R0, rtol=1e-14, atol=0)
    src = [j for j, md in enumerate(modes) if md.kind == 'source']
    pert = [j for j in range(len(modes)) if j not in src]
    for f in range(3):
        a, b = kc.K[f][:, pert], cfac*k1.K[f][:, pert]
        assert np.abs(a - b).max() <= 1e-14*np.abs(b).max()
        ar, br = kc.K_relative[f][:, pert], k1.K_relative[f][:, pert]
        assert np.abs(ar - br).max() <= 1e-14*np.abs(br).max()
        # a source mode does not scale with phi0: its K_relative scales by 1/c
        a, b = kc.K[f][:, src], k1.K[f][:, src]
        assert np.abs(a - b).max() <= 1e-14*np.abs(b).max()


# ================================================================ K5 labels and refusals
def _kernel(route='forward', m=2, **kw):
    s = SYN_UNEQ()
    st = state_of('uneq', m)
    modes = sg.default_modes(s, [W_FUEL3, W_SLAB])
    dets = sg.default_detectors(s, [W_FUEL3, W_SLAB])
    return sg.noise_kernel(s, st, modes, dets, [0.1, 1.0, 100.0], route=route, **kw)


ME = {'delta_rho_pcm': 2726.214539249949, 'reading': 'synthetic stated model error'}


def test_k5_labels_in_memory():
    """D13 labels: generator, model_fidelity, the surrogate sha256, the
    normalization and the set's approximation list with item (6); the
    operator (u, open inlet, faces, m, k_FV); the note; the stated model
    error carried as given."""
    s = SYN_UNEQ()
    kern = _kernel(model_error=ME)
    lab = sg._thaw(kern.labels)
    assert lab['generator'] == 'openmc.mgxs'
    assert lab['model_fidelity'] == 'diffusion_surrogate'
    assert lab['surrogate_sha256'] == s.sha256
    assert lab['normalization'] == sg.KERNEL_NORMALIZATION and lab['normalization']
    assert lab['approximations'] == list(s.approximations)
    assert ITEM6 in lab['approximations'] and sg.STAGNANT_ITEM == ITEM6
    op = lab['operator']
    assert op['u_cm_s'] == 1e-8 and op['inlet'] == 'open'
    assert op['faces'] == ['zero_flux', 'zero_flux'] and op['m'] == 2
    assert op['k_fv'] == state_of('uneq', 2).k and op['n_cells'] == 18
    assert lab['model_error'] == ME
    assert lab['note'] == sg.KERNEL_NOTE
    assert 'static agreement' in lab['note']
    assert 'model_error' not in sg._thaw(_kernel().labels)


def test_k5_write_and_read_round_trip(tmp_path, monkeypatch):
    """write_kernel: kernel.npz, then manifest.json (written last: a failed npz
    write leaves no manifest), the sha256 of the npz and of every member
    (hashlib, re-derived here), the labels (D13 with item 6); read_kernel
    returns the kernel bit for bit; a second write is refused."""
    kern = _kernel(route='adjoint', model_error=ME)
    d = tmp_path/'k'
    order = []
    real = sg._write_bytes_atomic

    def rec(path, data):
        order.append(Path(path).name)
        return real(path, data)

    monkeypatch.setattr(sg, '_write_bytes_atomic', rec)
    man = sg.write_kernel(kern, d)
    assert order == ['kernel.npz', 'manifest.json']
    assert sorted(p.name for p in d.iterdir()) == ['kernel.npz', 'manifest.json']
    raw = (d/'kernel.npz').read_bytes()
    assert man['kernel_sha256'] == hashlib.sha256(raw).hexdigest() == kern.sha256
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for key, entry in man['arrays'].items():
            assert hashlib.sha256(zf.read(key + '.npy')).hexdigest() == entry['sha256']
    on_disk = json.loads((d/'manifest.json').read_text())
    assert on_disk == json.loads(json.dumps(man))
    lab = on_disk['labels']
    assert set(lab) >= {'generator', 'model_fidelity', 'surrogate_sha256', 'normalization',
                        'approximations', 'operator'}
    assert ITEM6 in lab['approximations'] and lab['model_error'] == ME
    back = sg.read_kernel(d)
    np.testing.assert_array_equal(back.K, kern.K)
    np.testing.assert_array_equal(back.R0, kern.R0)
    np.testing.assert_array_equal(back.omega_rad_s, kern.omega_rad_s)
    assert back.route == 'adjoint' and back.sha256 == kern.sha256
    assert sg._thaw(back.labels) == sg._thaw(kern.labels)
    assert back.mode_names == kern.mode_names and back.detector_names == kern.detector_names
    assert back.K.dtype == np.complex128
    with pytest.raises(sg.ArtifactExistsError):
        sg.write_kernel(kern, d)
    other = tmp_path/'nonempty'
    other.mkdir()
    (other/'x').write_text('x')
    with pytest.raises(sg.ArtifactExistsError):
        sg.write_kernel(kern, other)
    # a failed npz write leaves no manifest (the completion marker)
    order.clear()

    def boom(path, data):
        raise OSError('disk full')

    monkeypatch.setattr(sg, '_write_bytes_atomic', boom)
    with pytest.raises(OSError):
        sg.write_kernel(kern, tmp_path/'failed')
    assert not (tmp_path/'failed'/'manifest.json').exists()


def _repack(src: Path, dst: Path, *, members=None, man_edit=None, member_sha=True,
            npz_sha=True, meta_edit=None):
    """Copy a kernel artifact, replacing npz members (arrays) and editing the
    manifest; member and npz sha256 (and shape / dtype entries) recomputed
    unless told not to, so a refusal comes from the rule under test."""
    man = json.loads((src/'manifest.json').read_text())
    with zipfile.ZipFile(src/'kernel.npz') as zf:
        raw = {n[:-4]: zf.read(n) for n in zf.namelist()}
    members = dict(members or {})
    if meta_edit is not None:
        meta = json.loads(str(np.load(io.BytesIO(raw['metadata']))[()]))
        meta_edit(meta)
        members['metadata'] = np.array(json.dumps(meta, sort_keys=True,
                                                  separators=(',', ':')))
    for key, arr in members.items():
        buf = io.BytesIO()
        np.lib.format.write_array(buf, np.asarray(arr), allow_pickle=False)
        raw[key] = buf.getvalue()
        if member_sha:
            man['arrays'][key] = dict(sha256=hashlib.sha256(raw[key]).hexdigest(),
                                      shape=list(np.shape(arr)), dtype=np.asarray(arr).dtype.str)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
        for key, data in raw.items():
            zf.writestr(key + '.npy', data)
    npz = buf.getvalue()
    if npz_sha:
        man['kernel_sha256'] = hashlib.sha256(npz).hexdigest()
    if man_edit is not None:
        man_edit(man)
    dst.mkdir()
    (dst/'kernel.npz').write_bytes(npz)
    (dst/'manifest.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    return dst


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    d = tmp_path_factory.mktemp('kern')/'k'
    kern = _kernel(model_error=ME)
    sg.write_kernel(kern, d)
    return d, kern


def test_k5_repack_is_accepted(written, tmp_path):
    """The re-packer's own artifact (same members, recomputed sha256) reads:
    every refusal below comes from its rule."""
    d, kern = written
    back = sg.read_kernel(_repack(d, tmp_path/'same'))
    np.testing.assert_array_equal(back.K, kern.K)


def _set_labels(fn):
    def edit_man(man):
        fn(man['labels'])
        fn(man['metadata']['labels'])

    def edit_meta(meta):
        fn(meta['labels'])
    return edit_man, edit_meta


def _drop_item6(lab):
    lab['approximations'] = [a for a in lab['approximations'] if a != ITEM6]


def _u_1e2(lab):
    lab['operator']['u_cm_s'] = 1e-2


def _loop(lab):
    lab['operator']['inlet'] = 'loop'


@pytest.mark.parametrize('case', ['no_labels', 'empty_labels', 'labels_differ', 'npz_tampered',
                                  'member_sha', 'K_real', 'K_transposed', 'omega_negative',
                                  'K_nan', 'no_item6', 'u_1e-2', 'loop', 'metadata_differs',
                                  'no_manifest', 'model_fidelity', 'R0_zero'])
def test_k5_reader_refusals(written, tmp_path, case):
    """read_kernel refuses: a kernel without labels (the card's K5), labels
    differing from the npz metadata's, a tampered npz, a member whose sha256
    differs (npz sha256 updated), K of another dtype or shape, omega <= 0, a
    non-finite K, labels without item (6) or of a non-stagnant operator
    (consistent everywhere), metadata differing from the manifest's, no
    manifest, another model_fidelity, R0 <= 0."""
    d, kern = written
    dst = tmp_path/'bad'
    K = np.asarray(kern.K)
    if case == 'no_labels':
        _repack(d, dst, man_edit=lambda m: m.pop('labels'))
    elif case == 'empty_labels':
        _repack(d, dst, man_edit=lambda m: m.__setitem__('labels', {}))
    elif case == 'labels_differ':
        _repack(d, dst, man_edit=lambda m: m['labels'].__setitem__('normalization', 'other'))
    elif case == 'npz_tampered':
        _repack(d, dst, members={'K': K*(1 + 1e-12)}, npz_sha=False)
    elif case == 'member_sha':
        _repack(d, dst, members={'K': K*(1 + 1e-12)}, member_sha=False)
    elif case == 'K_real':
        _repack(d, dst, members={'K': K.real.copy()})
    elif case == 'K_transposed':
        _repack(d, dst, members={'K': np.ascontiguousarray(K.transpose(0, 2, 1))})
    elif case == 'omega_negative':
        w = np.asarray(kern.omega_rad_s).copy()
        w[0] = -w[0]
        _repack(d, dst, members={'omega_rad_s': w})
    elif case == 'K_nan':
        K2 = K.copy()
        K2[0, 0, 0] = complex(np.nan, 0.0)
        _repack(d, dst, members={'K': K2})
    elif case == 'R0_zero':
        R0 = np.asarray(kern.R0).copy()
        R0[0] = 0.0
        _repack(d, dst, members={'R0': R0})
    elif case in ('no_item6', 'u_1e-2', 'loop'):
        fn = {'no_item6': _drop_item6, 'u_1e-2': _u_1e2, 'loop': _loop}[case]
        em, et = _set_labels(fn)
        _repack(d, dst, man_edit=em, meta_edit=et)
    elif case == 'metadata_differs':
        _repack(d, dst, man_edit=lambda m: m['metadata'].__setitem__('route', 'adjoint'))
    elif case == 'no_manifest':
        _repack(d, dst)
        (dst/'manifest.json').unlink()
    elif case == 'model_fidelity':
        _repack(d, dst, man_edit=lambda m: m.__setitem__('model_fidelity', 'mpact'))
    with pytest.raises(ValueError):
        sg.read_kernel(dst)


def test_k5_writer_refusals(tmp_path):
    """write_kernel refuses a kernel whose labels lack item (6), a kernel off
    the stagnant limit (u = 1e-2 cm/s) and a non-kernel; SurrogateKernel
    refuses labels without D13 keys."""
    kern = _kernel()
    lab = sg._thaw(kern.labels)
    _drop_item6(lab)
    no6 = dataclasses.replace(kern, labels=lab)
    with pytest.raises(ValueError, match=r'\(6\)'):
        sg.write_kernel(no6, tmp_path/'a')
    lab = sg._thaw(kern.labels)
    _loop(lab)
    with pytest.raises(ValueError):
        sg.write_kernel(dataclasses.replace(kern, labels=lab), tmp_path/'b')
    s = SYN_UNEQ()
    st = sg.static_state(s, 2, u=1e-2)
    k2 = sg.noise_kernel(s, st, sg.default_modes(s, [W_SLAB]), sg.default_detectors(s, [W_SLAB]),
                         [1.0])
    assert k2.labels['operator']['u_cm_s'] == 1e-2
    with pytest.raises(ValueError):
        sg.write_kernel(k2, tmp_path/'c')
    with pytest.raises(ValueError):
        sg.write_kernel(kern.K, tmp_path/'d')
    for key in ('generator', 'model_fidelity', 'surrogate_sha256', 'normalization',
                'approximations', 'operator'):
        lab = sg._thaw(kern.labels)
        lab.pop(key)
        with pytest.raises(ValueError):
            dataclasses.replace(kern, labels=lab)
    for x in 'abcd':
        assert not (tmp_path/x/'manifest.json').exists()


def _u_small(u: float):
    def fn(lab):
        lab['operator']['u_cm_s'] = u
    return fn


@pytest.mark.parametrize('u', [1e-9, 1e-7])
def test_k5_small_u_off_the_stagnant_limit_refused(written, tmp_path, u):
    """Only u = 1e-8 cm/s is the stagnant limit (D13 item 6), not every small
    u: write_kernel refuses a kernel whose labels keep item (6) but whose
    operator states u = 1e-9 (K2's speed) or 1e-7 cm/s, and read_kernel
    refuses the same labels in a consistent repack (manifest labels, manifest
    metadata labels and npz metadata labels all edited); both refusals name
    the u found (REV-c1fbae9-01, the verifier's V8: u <= 1e-6 accepted)."""
    d, kern = written
    lab = sg._thaw(kern.labels)
    _u_small(u)(lab)
    assert ITEM6 in lab['approximations'] and lab['operator']['inlet'] == 'open'
    bad = dataclasses.replace(kern, labels=lab)
    msg = rf'stagnant limit .*this one has u = {u!r}'
    with pytest.raises(ValueError, match=msg):
        sg.write_kernel(bad, tmp_path/'w')
    assert not (tmp_path/'w'/'manifest.json').exists()
    em, et = _set_labels(_u_small(u))
    dst = _repack(d, tmp_path/'r', man_edit=em, meta_edit=et)
    man = json.loads((dst/'manifest.json').read_text())
    assert man['labels']['operator']['u_cm_s'] == u
    assert man['labels'] == man['metadata']['labels']
    with pytest.raises(ValueError, match=msg):
        sg.read_kernel(dst)


def test_k5_k2_kernel_at_1e9_not_written(tmp_path):
    """K2's u = 1e-9 cm/s kernel, as noise_kernel returns it, records its own
    u in the operator and is not written (it is not the stagnant limit of
    D13 item 6); no manifest is left (REV-c1fbae9-01, V8)."""
    s = SYN_UNEQ()
    st9 = sg.static_state(s, 2, u=1e-9)
    k9 = sg.noise_kernel(s, st9, sg.default_modes(s, [W_SLAB]), sg.default_detectors(s, [W_SLAB]),
                         [1.0])
    assert k9.labels['operator']['u_cm_s'] == 1e-9
    with pytest.raises(ValueError):
        sg.write_kernel(k9, tmp_path/'k9')
    assert not (tmp_path/'k9'/'manifest.json').exists()


# ---------------------------------------------------------------- D13 items (6) and (7) per operator
LABEL_FACES = [('zero_flux', 'zero_flux'), ('reflecting', 'reflecting'),
               ('zero_flux', 'reflecting'), ('reflecting', 'zero_flux')]
LABEL_U = [1e-8, 1e-9, 1e-2]       # the stagnant limit, K2's speed, D7's reference speed
# items kept, by number: (keep (6), keep (7)) -> D13 item numbers in the set's order
LABEL_ITEMS = {(True, True): [1, 2, 3, 4, 5, 6, 7, 8, 9],
               (True, False): [1, 2, 3, 4, 5, 6, 8, 9],
               (False, True): [1, 2, 3, 4, 5, 7, 8, 9],
               (False, False): [1, 2, 3, 4, 5, 8, 9]}


def test_k5_label_item_constants():
    """The two operator items, transcribed from D13: (6) the stagnant limit,
    (7) the zero-flux faces; the module's constants are those strings. The
    faces a written kernel may state are zero_flux and reflecting."""
    assert sg.APPROXIMATIONS[5] == sg.STAGNANT_ITEM == ITEM6
    assert sg.APPROXIMATIONS[6] == sg.ZERO_FLUX_ITEM == ITEM7
    assert sg.KERNEL_FACES == ('zero_flux', 'reflecting')
    assert [a[:3] for a in sg.APPROXIMATIONS] == [f'({i})' for i in range(1, 10)]


@pytest.mark.parametrize('u', LABEL_U, ids=lambda u: f'u{u:g}')
@pytest.mark.parametrize('faces', LABEL_FACES, ids=lambda f: f'{f[0]}-{f[1]}')
def test_k5_label_items_per_operator(written, faces, u, tmp_path):
    """D13 items (6) and (7) state the operator, and each is kept only when
    true of it (fa52f71, b039011): (6) only at u = 1e-8 cm/s (the exact
    double), (7) only when both faces are zero-flux (dropped on
    reflecting/reflecting and on either mixed pair). They drop
    independently, so a reflecting face at u = 1e-9 keeps 7 items; the
    others keep the set's order. The operator and the record name the
    faces in order and the u. At u = 1e-8 every face pair is written (the
    manifest and its metadata hold the labels as returned) and read back
    with the same labels and K; off it write_kernel refuses and leaves no
    manifest, and read_kernel refuses the same labels and record in a
    consistent repack of a written artifact. Both refusals are the u check,
    which comes first and names the u found (aeb2187, REV-fa52f71-01): until
    aeb2187 they were the item (6) refusal, whose message did not name it."""
    s = SYN_UNEQ()
    st = state_of('uneq', 2, u, *faces)
    assert (st.problem['left'], st.problem['right']) == faces and st.problem['u'] == u
    kern = sg.noise_kernel(s, st, sg.default_modes(s, [W_FUEL3, W_SLAB]),
                           sg.default_detectors(s, [W_FUEL3, W_SLAB]), [0.1, 1.0])
    keep6, keep7 = u == 1e-8, faces == ('zero_flux', 'zero_flux')
    want = LABEL_ITEMS[keep6, keep7]
    lab = sg._thaw(kern.labels)
    ap = lab['approximations']
    assert [a[:3] for a in ap] == [f'({i})' for i in want]
    assert ap == [sg.APPROXIMATIONS[i - 1] for i in want]
    assert (ITEM6 in ap) is keep6 and (ITEM7 in ap) is keep7
    assert len(ap) == 9 - (not keep6) - (not keep7)
    assert s.approximations == sg.APPROXIMATIONS            # the set itself unchanged
    assert sg._thaw(s.labels())['approximations'] == list(sg.APPROXIMATIONS)
    op = lab['operator']
    assert op['faces'] == list(faces) and op['u_cm_s'] == u and op['inlet'] == 'open'
    assert list(kern.record['faces']) == list(faces) and kern.record['u_cm_s'] == u
    d = tmp_path/'k'
    if keep6:
        man = sg.write_kernel(kern, d)
        assert man['labels']['approximations'] == ap
        on_disk = json.loads((d/'manifest.json').read_text())
        assert on_disk['labels'] == on_disk['metadata']['labels'] == json.loads(json.dumps(lab))
        back = sg.read_kernel(d)
        assert sg._thaw(back.labels) == lab
        np.testing.assert_array_equal(back.K, kern.K)
        assert back.sha256 == kern.sha256 == man['kernel_sha256']
    else:
        msg = rf"stagnant limit .*this one has u = {re.escape(repr(u))}, inlet 'open'$"
        with pytest.raises(ValueError, match=msg):
            sg.write_kernel(kern, d)
        assert not (d/'manifest.json').exists()
        src, _ = written
        rec = sg._thaw(kern.record)

        def put(target, value):
            target.clear()
            target.update(json.loads(json.dumps(value)))

        def edit_man(m):
            put(m['labels'], lab)
            put(m['metadata']['labels'], lab)
            put(m['metadata']['record'], rec)

        def edit_meta(m):
            put(m['labels'], lab)
            put(m['record'], rec)

        dst = _repack(src, tmp_path/'r', man_edit=edit_man, meta_edit=edit_meta)
        on_disk = json.loads((dst/'manifest.json').read_text())
        assert on_disk['labels'] == on_disk['metadata']['labels'] == json.loads(json.dumps(lab))
        assert on_disk['metadata']['record'] == json.loads(json.dumps(rec))
        assert on_disk['metadata']['record']['u_cm_s'] == u
        with pytest.raises(ValueError, match=msg):
            sg.read_kernel(dst)


# ---------------------------------------------------------- write_kernel / read_kernel label rules
ZF, RF = 'zero_flux', 'reflecting'
_DROP = object()                   # remove the key


def _label_edit(*, faces=None, rec_faces=None, u=None, rec_u=None, inlet=None, rec_inlet=None,
                item6=True, item7=True, record=None):
    """An edit fn(labels, record) -> (labels, record) of a zero-flux kernel at
    u = 1e-8 cm/s (all nine items, record zero_flux/zero_flux, 1e-8, open).
    faces, u, inlet set the labels operator and, unless rec_* is given, the
    record alike (_DROP removes the key); item6 / item7 False drop the item;
    record (not None) replaces the whole record."""
    def fn(lab, rec):
        op = lab['operator']
        for key, val, rval in (('faces', faces, rec_faces), ('u_cm_s', u, rec_u),
                               ('inlet', inlet, rec_inlet)):
            for target, v in ((op, val), (rec, val if rval is None else rval)):
                if v is _DROP:
                    target.pop(key)
                elif v is not None:
                    target[key] = list(v) if isinstance(v, tuple) else v
        drop = ([] if item6 else [ITEM6]) + ([] if item7 else [ITEM7])
        lab['approximations'] = [a for a in lab['approximations'] if a not in drop]
        return lab, (rec if record is None else record)
    return fn


def _u_msg(u, inlet='open'):
    return (r'only a kernel of the stagnant limit \(u = 1e-08 cm/s, open inlet, D13 item 6\) '
            rf'is written; this one has u = {re.escape(repr(u))}, inlet {re.escape(repr(inlet))}$')


def _faces_msg(faces):
    return (rf'the labels operator faces {re.escape(repr(faces))} are not a pair \(left, right\) '
            r"from \['zero_flux', 'reflecting'\]$")


def _rec_msg(got, faces=(ZF, ZF)):
    return (rf'the record operator {re.escape(repr(got))} is not the labels operator '
            rf"\(u_cm_s 1e-08, faces {re.escape(repr(list(faces)))}, inlet 'open'\)$")


def _got(u=1e-8, faces=(ZF, ZF), inlet='open'):
    return {'u_cm_s': u, 'faces': None if faces is None else list(faces), 'inlet': inlet}


ITEM6_MSG = rf'the labels do not hold approximation \(6\), {re.escape(repr(ITEM6))} \(D13\)$'
ITEM7_ABSENT_MSG = (rf'the labels do not hold approximation \(7\), {re.escape(repr(ITEM7))}, on '
                    r'two zero-flux faces \(D13\)$')


def _item7_msg(faces):
    return (rf'the labels hold approximation \(7\), {re.escape(repr(ITEM7))}, on the faces '
            rf'{re.escape(repr(list(faces)))} \(D13: only on two zero-flux faces\)$')


U_UP, U_DOWN = math.nextafter(1e-8, 1.0), math.nextafter(1e-8, 0.0)
# case -> (edit, refusal regex or None for accepted). The rules, in their order:
# (1) u = 1e-8 and an open inlet, (2) faces a pair from KERNEL_FACES, (3) the record's
# u_cm_s, faces and inlet those of the labels, (4) item (6) present, (5) item (7) present
# exactly on two zero-flux faces (aeb2187).
LABEL_RULES = {
    'ok_zf': (_label_edit(), None),
    'ok_rr': (_label_edit(faces=(RF, RF), item7=False), None),
    'ok_zr': (_label_edit(faces=(ZF, RF), item7=False), None),
    'ok_rz': (_label_edit(faces=(RF, ZF), item7=False), None),
    # (1)
    'u_next_up': (_label_edit(u=U_UP), _u_msg(U_UP)),
    'u_next_down': (_label_edit(u=U_DOWN), _u_msg(U_DOWN)),
    'u_missing': (_label_edit(u=_DROP), _u_msg(None)),
    'loop_both': (_label_edit(inlet='loop'), _u_msg(1e-8, 'loop')),
    'inlet_missing': (_label_edit(inlet=_DROP), _u_msg(1e-8, None)),
    # (2)
    'faces_vacuum_bogus': (_label_edit(faces=('vacuum', 'bogus'), item7=False),
                           _faces_msg(['vacuum', 'bogus'])),
    'faces_vacuum_vacuum': (_label_edit(faces=('vacuum', 'vacuum'), item7=False),
                            _faces_msg(['vacuum', 'vacuum'])),
    'faces_zf_robin': (_label_edit(faces=(ZF, 'robin'), item7=False),
                       _faces_msg([ZF, 'robin'])),
    'faces_one': (_label_edit(faces=(RF,), item7=False), _faces_msg([RF])),
    'faces_three_zf': (_label_edit(faces=(ZF, ZF, ZF)), _faces_msg([ZF, ZF, ZF])),
    'faces_empty': (_label_edit(faces=(), item7=False), _faces_msg([])),
    'faces_missing': (_label_edit(faces=_DROP, item7=False), _faces_msg(None)),
    # (3)
    'record_u': (_label_edit(rec_u=1e-2), _rec_msg(_got(u=1e-2))),
    'record_u_next_up': (_label_edit(rec_u=U_UP), _rec_msg(_got(u=U_UP))),
    'record_faces_rr': (_label_edit(rec_faces=(RF, RF)), _rec_msg(_got(faces=(RF, RF)))),
    'record_faces_reversed': (_label_edit(faces=(ZF, RF), rec_faces=(RF, ZF), item7=False),
                              _rec_msg(_got(faces=(RF, ZF)), (ZF, RF))),
    # only the right face differs (REV-1fb94c7-01: a left-face-only comparison writes these)
    'record_right_face': (_label_edit(rec_faces=(ZF, RF)), _rec_msg(_got(faces=(ZF, RF)))),
    'record_right_face_rr': (_label_edit(faces=(RF, RF), rec_faces=(RF, ZF), item7=False),
                             _rec_msg(_got(faces=(RF, ZF)), (RF, RF))),
    # only the left face differs (REV-f64a38b-01: a right-face-only comparison writes these)
    'record_left_face': (_label_edit(rec_faces=(RF, ZF)), _rec_msg(_got(faces=(RF, ZF)))),
    'record_left_face_rr': (_label_edit(faces=(RF, RF), rec_faces=(ZF, RF), item7=False),
                            _rec_msg(_got(faces=(ZF, RF)), (RF, RF))),
    'record_left_face_rz': (_label_edit(faces=(RF, ZF), rec_faces=(ZF, ZF), item7=False),
                            _rec_msg(_got(faces=(ZF, ZF)), (RF, ZF))),
    'record_inlet': (_label_edit(rec_inlet='loop'), _rec_msg(_got(inlet='loop'))),
    'record_no_u': (_label_edit(rec_u=_DROP), _rec_msg(_got(u=None))),
    'record_no_faces': (_label_edit(rec_faces=_DROP), _rec_msg(_got(faces=None))),
    'record_no_inlet': (_label_edit(rec_inlet=_DROP), _rec_msg(_got(inlet=None))),
    'record_list': (_label_edit(record=[1e-8, ZF, ZF, 'open']), _rec_msg('tuple')),
    'record_int': (_label_edit(record=5), _rec_msg('int')),
    # (4), (5)
    'no_item6': (_label_edit(item6=False), ITEM6_MSG),
    'no_item7_zf': (_label_edit(item7=False), ITEM7_ABSENT_MSG),
    'item7_rr': (_label_edit(faces=(RF, RF)), _item7_msg((RF, RF))),
    'item7_zr': (_label_edit(faces=(ZF, RF)), _item7_msg((ZF, RF))),
    'item7_rz': (_label_edit(faces=(RF, ZF)), _item7_msg((RF, ZF))),
    # two rules broken: the first in the order refuses
    'order_u_faces': (_label_edit(u=1e-2, faces=('vacuum', 'bogus'), item7=False),
                      _u_msg(1e-2)),
    'order_u_item6': (_label_edit(u=1e-2, item6=False), _u_msg(1e-2)),
    'order_faces_record': (_label_edit(faces=('vacuum', 'bogus'), rec_faces=(ZF, ZF),
                                       item7=False), _faces_msg(['vacuum', 'bogus'])),
    'order_record_item6': (_label_edit(rec_u=1e-2, item6=False), _rec_msg(_got(u=1e-2))),
    'order_record_item7': (_label_edit(rec_faces=(RF, RF), item7=False),
                           _rec_msg(_got(faces=(RF, RF)))),
    'order_item6_item7': (_label_edit(faces=(RF, RF), item6=False), ITEM6_MSG),
}


@pytest.mark.parametrize('case', sorted(LABEL_RULES))
def test_k5_kernel_label_rules(written, tmp_path, case):
    """write_kernel and read_kernel hold a kernel's labels to those
    noise_kernel gives for its operator, in this order (aeb2187,
    REV-b039011-01, REV-fa52f71-01): (1) u = 1e-8 cm/s exactly, with an open
    inlet (the message names the u and inlet found: the next doubles up and
    down, a missing u or inlet, a consistent loop inlet); (2) the faces a
    pair (left, right) from zero_flux and reflecting (not vacuum or robin,
    not one, three or no faces, not missing); (3) the record's u_cm_s,
    faces (in order: a reversed mixed pair is refused, and so is a pair
    that differs on one face only, left or right) and inlet those of the
    labels,
    every key present, the record a mapping; (4) item (6)
    present; (5) item (7) present exactly when both faces are zero-flux
    (refused on reflecting/reflecting and either mixed pair, and missing on
    zero-flux/zero-flux). With two rules broken the first in that order
    refuses. Each case is the written zero-flux kernel's labels and record
    edited: write_kernel refuses it in memory (no manifest left) and
    read_kernel the same edit in a consistent repack (manifest labels,
    manifest metadata labels and record, npz metadata labels and record).
    The ok cases are accepted by both, the labels and record read back as
    edited (the rules hold labels only; K is the zero-flux kernel's)."""
    d, kern = written
    edit, msg = LABEL_RULES[case]
    lab, rec = edit(sg._thaw(kern.labels), sg._thaw(kern.record))
    bad = dataclasses.replace(kern, labels=lab, record=rec)

    def edit_man(man):
        lab_m, rec_m = edit(man['labels'], man['metadata']['record'])
        man['labels'] = lab_m
        man['metadata']['labels'] = json.loads(json.dumps(lab_m))
        man['metadata']['record'] = rec_m

    def edit_meta(meta):
        meta['labels'], meta['record'] = edit(meta['labels'], meta['record'])

    dst = _repack(d, tmp_path/'r', man_edit=edit_man, meta_edit=edit_meta)
    on_disk = json.loads((dst/'manifest.json').read_text())
    assert on_disk['labels'] == on_disk['metadata']['labels'] == json.loads(json.dumps(lab))
    assert on_disk['metadata']['record'] == json.loads(json.dumps(rec))
    w = tmp_path/'w'
    if msg is None:
        man = sg.write_kernel(bad, w)
        assert man['labels'] == json.loads(json.dumps(lab))
        for where in (w, dst):
            back = sg.read_kernel(where)
            assert sg._thaw(back.labels) == lab and sg._thaw(back.record) == rec
            np.testing.assert_array_equal(back.K, kern.K)
        return
    with pytest.raises(ValueError, match='^write_kernel: ' + msg):
        sg.write_kernel(bad, w)
    assert not (w/'manifest.json').exists()
    with pytest.raises(ValueError, match=f'^read_kernel {re.escape(str(dst))}: ' + msg):
        sg.read_kernel(dst)


def test_k5_label_items_keep_the_sets_order():
    """The kept items are the set's own approximations in the set's own
    order, dropped by value: not by position, not sorted, not re-read from
    the module's APPROXIMATIONS. A set whose list is D13 reversed plus a
    test-only tenth item keeps it as given on two zero-flux faces at
    u = 1e-8 cm/s, less (7) on reflecting faces, less (6) at u = 1e-9 on
    zero-flux faces, and less both on a mixed pair at u = 1e-9."""
    rev = tuple(reversed(sg.APPROXIMATIONS)) + ('(10) a test-only item',)
    s = syn_set(UNEQUAL, approximations=rev)
    assert s.approximations == rev
    modes = sg.default_modes(s, [W_SLAB])
    dets = sg.default_detectors(s, [W_SLAB])
    # rev = (9), (8), (7), (6), (5), (4), (3), (2), (1), (10): (7) at index 2, (6) at 3
    cases = {(1e-8, 'zero_flux', 'zero_flux'): list(range(10)),
             (1e-8, 'reflecting', 'reflecting'): [0, 1, 3, 4, 5, 6, 7, 8, 9],
             (1e-9, 'zero_flux', 'zero_flux'): [0, 1, 2, 4, 5, 6, 7, 8, 9],
             (1e-9, 'zero_flux', 'reflecting'): [0, 1, 4, 5, 6, 7, 8, 9]}
    for (u, left, right), keep in cases.items():
        st = faced_state(s, 2, u, left, right)
        k = sg.noise_kernel(s, st, modes, dets, [1.0])
        got = sg._thaw(k.labels)['approximations']
        assert got == [rev[i] for i in keep], (u, left, right)
        assert got[-1] == '(10) a test-only item' and got[0] == sg.APPROXIMATIONS[8]


def _fidelity(value):
    def fn(lab):
        lab['model_fidelity'] = value
    return fn


@pytest.mark.parametrize('value', ['mpact', 'diffusion_surrogate ', None],
                         ids=['mpact', 'trailing_space', 'null'])
def test_k5_labels_model_fidelity_refused(written, tmp_path, value):
    """The labels' own model_fidelity (D13) must be 'diffusion_surrogate':
    SurrogateKernel refuses other labels in memory, and read_kernel refuses a
    consistent repack whose labels (manifest, manifest metadata, npz
    metadata) say otherwise while the manifest's and the metadata's top-level
    model_fidelity stay 'diffusion_surrogate' (REV-c1fbae9-01, the
    verifier's V19: the labels' check removed)."""
    d, kern = written
    lab = sg._thaw(kern.labels)
    _fidelity(value)(lab)
    msg = rf'labels model_fidelity {value!r}'
    with pytest.raises(ValueError, match=msg):
        dataclasses.replace(kern, labels=lab)
    em, et = _set_labels(_fidelity(value))
    dst = _repack(d, tmp_path/'r', man_edit=em, meta_edit=et)
    man = json.loads((dst/'manifest.json').read_text())
    assert man['model_fidelity'] == man['metadata']['model_fidelity'] == 'diffusion_surrogate'
    assert man['labels']['model_fidelity'] == value
    assert man['labels'] == man['metadata']['labels']
    with pytest.raises(ValueError, match=msg):
        sg.read_kernel(dst)


@pytest.mark.parametrize('omegas', [[0.0], [-1.0], [1.0, -1e-3], [float('nan')],
                                    [float('inf')], [], [[1.0, 2.0]]],
                         ids=['zero', 'negative', 'one_negative', 'nan', 'inf', 'empty', '2d'])
def test_k5_omega_refused(omegas):
    """omega <= 0 (and non-finite or malformed grids) is refused: the critical
    kernel has a 1/omega pole at DC."""
    s = SYN_UNEQ()
    with pytest.raises(ValueError):
        sg.noise_kernel(s, state_of('uneq', 2), sg.default_modes(s, [W_SLAB]),
                        sg.default_detectors(s, [W_SLAB]), omegas)


def test_k5_noncritical_state_refused():
    """A non-critical state is refused: k off by 1e-6 relative (residual
    ~1e-6, 1000x above the 1e-9 rule) in either direction; k off by 1e-13
    (1e4x below) is accepted, as is the state itself (residual 2.3e-14); the
    recorded residual is the documented ratio (1e-10 reads 1e-10)."""
    s = SYN_UNEQ()
    st = state_of('uneq', 2)
    modes, dets = sg.default_modes(s, [W_SLAB]), sg.default_detectors(s, [W_SLAB])
    k0 = sg.noise_kernel(s, st, modes, dets, [1.0])
    assert k0.record['critical_residual'] <= 1e-12
    for fac in (1 + 1e-6, 1 - 1e-6):
        with pytest.raises(ValueError, match='critical'):
            sg.noise_kernel(s, dataclasses.replace(st, k=st.k*fac), modes, dets, [1.0])
    ok = sg.noise_kernel(s, dataclasses.replace(st, k=st.k*(1 + 1e-13)), modes, dets, [1.0])
    assert ok.record['critical_residual'] <= 1e-11
    # the operator uses the state's k: nu_sigma_f / k
    assert ok.labels['operator']['k_fv'] == st.k*(1 + 1e-13)
    # the measure is ||A(0) x0|| / ||F x0||, F the fission part WITH nu_sigma_f / k:
    # k' = k (1 + d) gives A(0) x0 = (1/k' - 1/k) B x0 and F x0 = -B x0 / k', so
    # the ratio is |1 - k'/k| = d whatever k (SYN_EQ: k = 0.56, so a fission part
    # without / k would read d / k = 1.78 d); d = 1e-10, 5000x above roundoff
    se = SYN_EQ()
    st4 = state_of('eq', 4)
    assert st4.k < 0.6
    d = 1e-10
    kd = sg.noise_kernel(se, dataclasses.replace(st4, k=st4.k*(1 + d)),
                         sg.default_modes(se, [(-17.0, -5.0)]),
                         sg.default_detectors(se, [(-17.0, -5.0)]), [1.0])
    assert abs(kd.record['critical_residual']/d - 1.0) <= 1e-2
    assert kd.record['critical_rtol'] == 1e-9


def test_k5_state_refusals():
    """noise_kernel refuses a state of another set (another v: the steady
    state is the same, so only the identity check sees it), of another
    mesh (an m that does not divide), with a loop, with phi0 not positive
    (the negated, still critical state), and non-states; a state of the same
    set at another m is accepted."""
    s = SYN_UNEQ()
    modes, dets = sg.default_modes(s, [W_SLAB]), sg.default_detectors(s, [W_SLAB])
    other = syn_set(UNEQUAL, v=np.asarray(s.v)*1.1)
    st_other = sg.static_state(other, 2)
    assert abs(st_other.k - state_of('uneq', 2).k) <= 1e-12*st_other.k
    with pytest.raises(ValueError):
        sg.noise_kernel(s, st_other, modes, dets, [1.0])
    st = state_of('uneq', 2)
    loop = faced_state(s, 2, sg.STAGNANT_U, 'zero_flux', 'zero_flux', loop_time_s=4.0)
    with pytest.raises(ValueError, match='loop'):
        sg.noise_kernel(s, loop, modes, dets, [1.0])
    # the negated state is still critical: only the positivity rule refuses it
    # ('not positive', not R0's 'finite and positive'); a zero flux entry too,
    # before the criticality check it would also fail
    neg = dataclasses.replace(st, phi0=-np.asarray(st.phi0), C0=-np.asarray(st.C0))
    with pytest.raises(ValueError, match='not positive'):
        sg.noise_kernel(s, neg, modes, dets, [1.0])
    phi_z = np.array(st.phi0)
    phi_z[1, 3] = 0.0
    with pytest.raises(ValueError, match='not positive'):
        sg.noise_kernel(s, dataclasses.replace(st, phi0=phi_z), modes, dets, [1.0])
    with pytest.raises(ValueError):
        sg.noise_kernel(s, None, modes, dets, [1.0])
    trunc = dataclasses.replace(st, phi0=np.asarray(st.phi0)[:, :-1],
                                C0=np.asarray(st.C0)[:, :-1])
    with pytest.raises(ValueError):
        sg.noise_kernel(s, trunc, modes, dets, [1.0])
    sg.noise_kernel(s, state_of('uneq', 4), modes, dets, [1.0])
    with pytest.raises(ValueError):
        sg.noise_kernel(s, st, modes, dets, [1.0], route='hermitian')
    with pytest.raises(ValueError):
        sg.noise_kernel(s, st, modes, dets, [1.0], model_error={})


def test_k5_window_and_spec_refusals():
    """Windows must have cell faces as edges and lie in the slab (deck z);
    fission modes and fission-rate detectors need fission in the window;
    groups in range; names unique; non-'z' and malformed specs refused."""
    s = SYN_UNEQ()
    st = state_of('uneq', 2)
    md, dt = sg.default_modes(s, [W_SLAB]), sg.default_detectors(s, [W_SLAB])

    def run(modes=md, dets=dt):
        return sg.noise_kernel(s, st, modes, dets, [1.0])

    run()
    for w in [(-19.0, -14.5), (-18.5, -15.0), (-20.0, -15.0), (1.0, 6.5), (-38.0, -30.0)]:
        with pytest.raises(ValueError):
            run(modes=[sg.absorption_mode(0, w)])
        with pytest.raises(ValueError):
            run(dets=[sg.flux_detector(0, w)])
    # a window given in slab x (x = z - z_lo) is not the deck window
    with pytest.raises(ValueError):
        run(modes=[sg.absorption_mode(0, (0.0, 4.0))])
    with pytest.raises(ValueError):
        run(modes=[sg.fission_mode(W_REFL)])
    with pytest.raises(ValueError):
        run(dets=[sg.fission_rate_detector(W_REFL)])
    with pytest.raises(ValueError):
        run(modes=[sg.absorption_mode(2, W_SLAB)])
    with pytest.raises(ValueError):
        run(dets=[sg.flux_detector(2, W_SLAB)])
    with pytest.raises(ValueError):
        run(modes=[sg.absorption_mode(0, W_SLAB), sg.absorption_mode(1, W_SLAB, name='x'),
                   sg.absorption_mode(0, W_FUEL3, name='x')])
    with pytest.raises(ValueError):
        run(modes=[])
    with pytest.raises(ValueError):
        run(modes=[('absorption', 0, W_SLAB)])
    for bad in [lambda: sg.absorption_mode(0, (1.0, 1.0)), lambda: sg.absorption_mode(-1, W_SLAB),
                lambda: sg.absorption_mode(True, W_SLAB), lambda: sg.fission_mode((1.0,)),
                lambda: sg.KernelMode('fission', W_SLAB, 0),
                lambda: sg.KernelMode('void', W_SLAB, 0),
                lambda: sg.KernelDetector('fission_rate', W_SLAB, 1),
                lambda: sg.flux_detector(None, W_SLAB),
                lambda: sg.absorption_mode(0, (float('nan'), 1.0))]:
        with pytest.raises(ValueError):
            bad()


def test_default_modes_and_detectors_are_d9():
    """default_modes: absorption in group 0 and G - 1 over every window, then
    the fission mode; default_detectors: the lowest group's window average
    and the window fission rate; slab_window the whole slab in z."""
    s = SYN_UNEQ()
    wins = [W_FUEL3, W_SLAB]
    md = sg.default_modes(s, wins)
    assert [(x.kind, x.group, x.window) for x in md] == (
        [('absorption', 0, w) for w in wins] + [('absorption', 1, w) for w in wins]
        + [('fission', None, w) for w in wins])
    dt = sg.default_detectors(s, wins)
    assert [(x.kind, x.group, x.window) for x in dt] == (
        [('flux', 1, w) for w in wins] + [('fission_rate', None, w) for w in wins])
    assert sg.slab_window(s) == W_SLAB


# ================================================================ runs of record (00runs)
RUNS_ENV = 'MSRNOISE_WP2_P4B_RUNS'
P4B_REL = Path('wp2_surrogate')/'2026-10-22'/'p4b'
P3_REL = Path('wp2_surrogate')/'2026-10-20'/'p3'
RECORD_SETS = {'casmo-2': 'c483c2f8d2c8a6005f30821b448f78a8d2d62cbee02000fd02864968438ea7ee',
               'casmo-4': '93f7ec5e517877d4d8d9ac4266168be9e82882339e0afd7b6347b3e513906108',
               'casmo-8': '7c042dcd73868c3fd92a186f8bf7b36e9b560710e846f564f9a18e6e976abc0a'}
K_CE = 0.9944825753093116                  # P3 ce_reference (k_combined)
K_FV_M8 = 1.022196077906976                # P4a S4 of record, CASMO-2, m = 8 (native)
DELTA_RHO_M8 = {'casmo-2': 2726.214539249949, 'casmo-4': 2500.9958947521004,
                'casmo-8': 2391.155979687365}           # P4a S4 of record (native)
# the kernels of record: name -> (structure, m, route); kernel.npz sha256 per leg
RECORD_KERNELS = {
    'casmo-2_m2_forward': ('casmo-2', 2, 'forward'),
    'casmo-2_m4_forward': ('casmo-2', 4, 'forward'),
    'casmo-2_m8_forward': ('casmo-2', 8, 'forward'),
    'casmo-2_m8_adjoint': ('casmo-2', 8, 'adjoint'),
    'casmo-4_m8_forward': ('casmo-4', 8, 'forward'),
    'casmo-8_m8_forward': ('casmo-8', 8, 'forward')}
RECORD_NPZ_SHA256 = {
    'native': {
        'casmo-2_m2_forward': '5c385b3da1e64c8cfd58b047a254995250bb3ed0cf1775bb60d0a445d08901d2',
        'casmo-2_m4_forward': '08b66eeba8980ea78ae01cd33586b554709be75d9a85d701fdafe7e0b67bca80',
        'casmo-2_m8_adjoint': '8ae23fb5ed096771b85ac1c8fe01b7b278d03a7a95bdfe1239dd7b68d40cf2c2',
        'casmo-2_m8_forward': 'e0e0290e3f8b8ae6534f48d51a06aedde9723e24538df91d8837867b271c9157',
        'casmo-4_m8_forward': '524566e1e5447c4faea0486a5471685110b890a9a9c9781d8a9f845ccfa0415e',
        'casmo-8_m8_forward': '98266421b198c5d02008a04b193b50faf7157b3c8236433a374782141e605788'},
    'haswell': {
        'casmo-2_m2_forward': '13b1719d2db9dfde4d49496b05c27e8dc01dcc0b2767b5512361a8419d2f0988',
        'casmo-2_m4_forward': '18d2af133bc21298a683f55838f5bf3e67d512f0b0638e4f74c9af7b4b75e064',
        'casmo-2_m8_adjoint': '54b05a01fdae148854d762d4a9711e8a36b868b294177c93e460746a9e9523b9',
        'casmo-2_m8_forward': '7a828dd554046c5ea11a5585d606dc69a3d002eff67299d6defa63ac483ee4eb',
        'casmo-4_m8_forward': '76cfc8c19130a35dcb7a8d93a73a4d2b3079222e198b5a5dea026eb18b8ed9b2',
        'casmo-8_m8_forward': '571a12f8648a0f6a5770e0174925d49ee3889da40d232825dd05d7b7c8d09727'}}


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs holding the P4b and P3 records: MSRNOISE_WP2_P4B_RUNS if
    set, else 00runs of this checkout or of the main worktree of a linked
    one (git rev-parse --git-common-dir, no GIT_* variable). Unreadable is
    absent."""
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT/'00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT/common).resolve().parent
                cands.append(main/'00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_dir(c/P4B_REL/'native'/'kernels') \
                and readable_file(c/P3_REL/'export_record'/'surrogate_z_casmo-2'/'manifest.json'):
            return c
    return None


@pytest.fixture(scope='module')
def runs() -> Path:
    root = _runs_root()
    if root is None:
        pytest.skip('the P4b / P3 runs of record (00runs/wp2_surrogate/) are absent or '
                    'unreadable')
    return root


@lru_cache(maxsize=None)
def record_set(root: Path, structure: str) -> sg.SurrogateSet:
    d = root/P3_REL/'export_record'/f'surrogate_z_{structure}'
    if not readable_file(d/'manifest.json'):
        pytest.skip(f'{d} is absent or unreadable')
    s = sg.read(d)
    assert s.sha256 == RECORD_SETS[structure]
    return s


def record_kernel(root: Path, leg: str, name: str) -> tuple:
    d = root/P4B_REL/leg/'kernels'/name
    if not readable_file(d/'manifest.json') or not readable_file(d/'kernel.npz'):
        pytest.skip(f'{d} is absent or unreadable')
    return d, sg.read_kernel(d)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- opt-in TRIGA grids
RECORD_K1_Z = (-30.0, -15.0, 0.0, 10.0, -49.0)   # the card's four, then the reflector slice


@full_only
@pytest.mark.parametrize('part', ['a', 'b'])
def test_record_k1_fv_against_exact(runs, part):
    """K1 on the record surrogate (CASMO-2) as the card states it: one-cell box
    sources in groups 0 and 1 at the cell centres nearest z = -30, -15, 0,
    +10 cm and at the centre of the reflector slice 10 cm below the lowest
    fueled slice (z = -49 cm); responses at every cell centre; (a) FV at
    u = 1e-2 against point_source_response at u = 1e-2, (b) FV at u = 1e-8
    against R = 2 G(1e-2) - G(2e-2). e <= 5e-3 in every group, source and
    omega in Omega_G at dz = 0.25 cm (measured 3.68e-3, both parts); order
    >= 1.6 between 0.5 and 0.25 cm at Omega_P (measured min 1.92); Omega_W
    below 10 rad/s and Omega_DC reported (3.9e-3 at 1 rad/s rising to
    1.7e-2 at 0.01 rad/s: the near-critical saturation)."""
    s = record_set(runs, 'casmo-2')
    fueled = np.flatnonzero(np.asarray(s.nu_sigma_f).sum(axis=1) > 0)
    assert float(s.z_edges_cm[fueled[0]]) == -40.0
    e8 = k1_errors(s, None, 8, OMEGA_G, part, RECORD_K1_Z)
    e4 = k1_errors(s, None, 4, OMEGA_P, part, RECORD_K1_Z)
    e8p = e8[[OMEGA_G.index(w) for w in OMEGA_P]]
    order = np.log2(e4.max(axis=3)/e8p.max(axis=3))
    low = k1_errors(s, None, 8, OMEGA_DC + OMEGA_W[:4], part, RECORD_K1_Z)
    print(f'\nK1 ({part}) record: max e on Omega_G {e8.max():.3e}; order min '
          f'{order.min():.3f}; reported e at ' + ', '.join(
              f'{w:g}: {low[i].max():.3e}' for i, w in enumerate(OMEGA_DC + OMEGA_W[:4])))
    assert e8.max() <= 5e-3
    assert order.min() >= 1.6


@full_only
def test_record_k7_reported(runs):
    """K7 (reported, no band): e(K_CASMO-2, K_CASMO-8) and e(K_CASMO-4,
    K_CASMO-8) for the fission-rate detectors and the lowest-group
    absorption modes on Omega_W (D11, per detector), K on Omega_DC, and the
    mesh sensitivity e(K_m4, K_m8) of CASMO-2, from the kernels of record
    (native); printed. The lowest group of each structure is another
    energy range (CASMO-2 group 1 against CASMO-8 group 7), so the
    absorption modes differ in meaning: measured e(C2, C8) 0.886, e(C4, C8)
    0.820, mesh 1.0e-3."""
    K = {n: record_kernel(runs, 'native', n)[1] for n in RECORD_KERNELS}
    w_idx = slice(4, 17)
    det = slice(11, 22)          # fission-rate detectors
    low = slice(11, 22)          # absorption in the lowest group

    def e(a, b):
        x, y = a[w_idx][:, det, low], b[w_idx][:, det, low]
        return float((np.abs(x - y).max(axis=(0, 2))/np.abs(y).max(axis=(0, 2))).max())

    e28 = e(K['casmo-2_m8_forward'].K, K['casmo-8_m8_forward'].K)
    e48 = e(K['casmo-4_m8_forward'].K, K['casmo-8_m8_forward'].K)
    k2 = K['casmo-2_m8_forward'].K
    em = float((np.abs(K['casmo-2_m4_forward'].K[w_idx] - k2[w_idx]).max(axis=(0, 2))
                / np.abs(k2[w_idx]).max(axis=(0, 2))).max())
    dc = np.abs(k2[:4]).max(axis=(1, 2))
    print(f'\nK7: e(C2, C8) = {e28:.3e}, e(C4, C8) = {e48:.3e}, mesh e(m4, m8) = {em:.3e}; '
          f'max|K| on Omega_DC = {dc.tolist()}')
    assert all(np.isfinite([e28, e48, em])) and np.all(np.isfinite(dc))


# ================================================================ P4c4: the kernels on the plane set
# Card TASK-20261015-01 P4c4 (runs only): P4b's noise_kernel / write_kernel on
# the plane sets of P4c3 (D = D_plane, transverse_leakage = Sigma_L,
# PLANE_APPROXIMATIONS). The record is 00runs/wp2_surrogate/2026-11-10/p4c4/;
# since TASK-20261130-01 P6 it is checked by its record pin, verdict pin and
# reader smokes (below), and the opt-in K1 (test_p4c4_k1_full).
#
# Default-suite additions (synthetic, no 00runs): a set with a
# transverse_leakage member on the dense reference (both routes), against
# mpact.noise_kernel (K4 with sigma_a + Sigma_L), and K1 against the exact
# reference (whose regions() carry the member): they kill the member
# mutants (dropped in the operator, folded twice, dropped in regions()).
P4C4_REL = Path('wp2_surrogate')/'2026-11-10'/'p4c4'
P4C3_REL = Path('wp2_surrogate')/'2026-11-06'/'p4c3'
P4C4_MANIFEST_SHA = '0d7be1b8b2bc8524e77139c66765d158b701be87dc26f5ee189d625227246a45'
P4C4_RUN_RECORD_SHA = 'b210397bf613f4aabc7f460b1f7375ab828e5f1d9f3b11c0845bfadedfd9adaa'
PLANE_SETS = {'casmo-2': '6395e95b580a07450b45ebcfd1920cc41af5bcb8280612f5aa19f3d5217aaa4e',
              'casmo-4': '6ab4242b9d3eeabc402fc391725e8d0d0dcfe3bc14fed0846be014b559c3f29f',
              'casmo-8': '928517afe2ab189c0deada7affb4cfc78ffa70b7d4dfe5a300c790c3edc7b34e'}
K_CE_PLANE = 0.9944825753093409          # this export's ce_reference.npz k_combined[0]


def _candidate_roots() -> list:
    """The 00runs candidates of _runs_root (MSRNOISE_WP2_P4B_RUNS, else this
    checkout's and the main worktree's), no GIT_* variable."""
    if os.environ.get(RUNS_ENV):
        return [Path(os.environ[RUNS_ENV])]
    cands = [ROOT/'00runs']
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT/common).resolve().parent
                         / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    return cands


@lru_cache(maxsize=None)
def _p4c4_root() -> Path | None:
    for c in _candidate_roots():
        if readable_file(c/P4C4_REL/'manifest.json') \
                and readable_file(c/P4C4_REL/'run_record.json') \
                and readable_dir(c/P4C4_REL/'native'/'kernels') \
                and readable_dir(c/P4C4_REL/'haswell'/'kernels') \
                and readable_dir(c/P4B_REL/'native'/'kernels') \
                and readable_dir(c/P4B_REL/'haswell'/'kernels') \
                and readable_file(c/P4C3_REL/'plane_sets'/'z_casmo-2'/'manifest.json') \
                and readable_file(c/P4C3_REL/'readings'/'q3_q9.json') \
                and readable_file(c/P4C3_REL/'readings'/'q8b_20_59.json') \
                and readable_file(c/P4C3_REL/'export_record'/'ce_reference.npz') \
                and readable_file(c/P3_REL/'export_record'/'surrogate_z_casmo-2'/'manifest.json'):
            return c
    return None


@pytest.fixture(scope='module')
def p4c4() -> Path:
    root = _p4c4_root()
    if root is None:
        pytest.skip('the P4c4 / P4c3 / P4b / P3 records (00runs/wp2_surrogate/) are absent '
                    'or unreadable')
    return root


@lru_cache(maxsize=None)
def plane_set(root: Path, structure: str) -> sg.SurrogateSet:
    d = root/P4C3_REL/'plane_sets'/f'z_{structure}'
    if not readable_file(d/'manifest.json'):
        pytest.skip(f'{d} is absent or unreadable')
    return sg.read(d)


def my_cells_plane(s: sg.SurrogateSet, m: int) -> dict:
    """my_cells for a set with the transverse_leakage member: the removal of the
    solvers is sigma_a + Sigma_L (card OQ-42, P4c2), added here per cell with
    np.repeat, never through cell_arrays."""
    c = my_cells(s, m)
    c['sa'] = c['sa'] + np.ascontiguousarray(np.asarray(s.transverse_leakage)[c['reg']].T)
    return c


@full_only
@pytest.mark.parametrize('part', ['a', 'b'])
def test_p4c4_k1_full(p4c4, part):
    """K1 on the plane set (CASMO-2) as the card states it: five sources (the
    card's four and the reflector slice at z = -49 cm), both groups, Omega_G at
    dz = 0.25 cm: e <= 5e-3 (measured 3.935e-3 here; the run of record has
    3.909e-3: the sources sit on cell faces, the test takes the left cell of
    a tie, the driver may take the other), order >= 1.6 between 0.5 and 0.25
    cm at Omega_P (measured min 1.956 here, 1.875 in the record); Omega_W below
    10 rad/s and Omega_DC reported (2.15e-2 at 0.01 rad/s)."""
    s = plane_set(p4c4, 'casmo-2')
    e8 = k1_errors(s, None, 8, OMEGA_G, part, RECORD_K1_Z)
    e4 = k1_errors(s, None, 4, OMEGA_P, part, RECORD_K1_Z)
    e8p = e8[[OMEGA_G.index(w) for w in OMEGA_P]]
    order = np.log2(e4.max(axis=3)/e8p.max(axis=3))
    low = k1_errors(s, None, 8, OMEGA_DC + OMEGA_W[:4], part, RECORD_K1_Z)
    print(f'\nK1 ({part}) plane: max e on Omega_G {e8.max():.3e}; order min {order.min():.3f}; '
          'reported e at ' + ', '.join(
              f'{w:g}: {low[i].max():.3e}' for i, w in enumerate(OMEGA_DC + OMEGA_W[:4])))
    assert e8.max() <= 5e-3
    assert order.min() >= 1.6
    assert 3.5e-3 <= e8.max() <= 4.2e-3
    assert float(low[0].max()) == pytest.approx(2.15e-2, rel=2e-2)


# ---------------------------------------------------------------- P6: the collapsed record tests
# TASK-20261130-01 P6 collapsed the record tests of P4b and P4c4 into the record pins, the
# verdict pins and one reader smoke per record format; the re-derivations of the stored
# kernels, K2-K8 on the records, the labels and the refusals on the record kernels are at
# refs/test-trim/pre-p6. The opt-in tests above (MSRNOISE_WP2_P4B_FULL=1) stay.
P4B_MANIFEST_SHA = 'b8e57b9f0fd851f492f580a6abd777a589ffd5666caa38fc62075604774f93b5'
P4B_RUN_RECORD_SHA = '243fc59019300b3c48f66d1ac4d24a370c0db562b5317f29f51456662026e448'
CE_PLANE_SHA = '5b8d8c318c34fbbc17d4a185626310d9d68dffaabe2f090906c7d5a0aef077f0'
#: the judged gates of both runs of record (K7, K8 reported) and P4c4's K8 readings of record
P4B_JUDGED = ('K1', 'K2', 'K3', 'K4', 'K5', 'K6')
P4C4_JUDGED = P4B_JUDGED + ('Labels',)
K8_PRIMARY = {'native': {'K': ('strongly sensitive', 0.20915457076897123),
                         'K_relative': ('sensitive', 0.013802437922096983)},
              'haswell': {'K': ('strongly sensitive', 0.20915457076898564),
                          'K_relative': ('sensitive', 0.013802437922106137)}}
KERNEL_SMOKE = 'native/kernels/casmo-2_m8_forward'


def _need_files(root: Path, *rels) -> None:
    for rel in rels:
        if not readable_file(root/rel):
            pytest.skip(f'{rel} is absent or unreadable')


def _arrays_bitwise(obj, npz: Path, names: dict) -> None:
    """Each attribute names[member] of obj (a reader's parsed artifact) equals the npz member
    read by numpy (no pickle): dtype, shape and bytes."""
    with np.load(npz, allow_pickle=False) as z:
        assert set(names) <= set(z.files), sorted(set(names) - set(z.files))
        for member, attr in names.items():
            want, got = z[member], getattr(obj, attr)
            assert got is not None, member
            got = np.asarray(got)
            assert (got.dtype, got.shape) == (want.dtype, want.shape), member
            assert got.tobytes() == want.tobytes(), member


def _set_bitwise(s, npz: Path) -> None:
    """Every array member of a surrogate set's npz (not the metadata) is the set's attribute of
    that name (``lambda`` is ``lambda_``) bit for bit."""
    with np.load(npz, allow_pickle=False) as z:
        members = [k for k in z.files if k != 'metadata']
    assert {'D', 'nu_sigma_f', 'scatter', 'beta'} <= set(members)
    _arrays_bitwise(s, npz, {k: ('lambda_' if k == 'lambda' else k) for k in members})


def test_record_p6_record_pin(runs):
    """The record pin, P4b: manifest.json (written last; its ``files`` is the record's own
    hash list) has its pinned digest and lists run_record.json and the smoke kernel's files at
    their digests; the kernel.npz is RECORD_NPZ_SHA256's."""
    d = runs/P4B_REL
    _need_files(d, 'manifest.json', 'run_record.json')
    assert _sha256_file(d/'manifest.json') == P4B_MANIFEST_SHA
    files = json.loads((d/'manifest.json').read_text())['files']
    assert files['run_record.json'] == P4B_RUN_RECORD_SHA == _sha256_file(d/'run_record.json')
    for f in ('kernel.npz', 'manifest.json'):
        rel = f'{KERNEL_SMOKE}/{f}'
        assert files[rel] == _sha256_file(d/rel), rel
    assert files[f'{KERNEL_SMOKE}/kernel.npz'] == RECORD_NPZ_SHA256['native']['casmo-2_m8_forward']


def test_record_p6_verdict_pin(runs):
    """The verdict pin, P4b: run_record.json at its digest has no stop, every judged gate K1-K6
    passed on both legs and K7 reported (no verdict), with K1's error on Omega_G of record
    (3.65e-3 against the bound 5e-3)."""
    d = runs/P4B_REL
    _need_files(d, 'run_record.json')
    assert _sha256_file(d/'run_record.json') == P4B_RUN_RECORD_SHA
    rr = json.loads((d/'run_record.json').read_text())
    assert rr['stops'] == []
    for leg in ('native', 'haswell'):
        g = rr['gates'][leg]
        assert all(g[k]['pass_'] is True for k in P4B_JUDGED), leg
        assert g['K7 (reported)']['pass_'] is None, leg
        assert g['K1']['value']['bound'] == 5e-3
    assert rr['gates']['native']['K1']['value']['e_max_omega_G'] == 0.003649770147143809


def test_record_p6_reader_smoke_kernel(runs):
    """Reader smoke, kernel artifacts (manifest JSON + kernel.npz): ``surrogate.read_kernel``
    reads CASMO-2 m = 8 (native); its sha256 is the pin, its labels carry the stated model
    error of record bit for bit (k_CE, k_FV and Delta rho of P4a's S4, 'STOP for owner'), and
    its parsed K, R0 and omega are the stored members bit for bit."""
    d, kern = record_kernel(runs, 'native', 'casmo-2_m8_forward')
    assert kern.sha256 == RECORD_NPZ_SHA256['native']['casmo-2_m8_forward']
    assert kern.K.shape == (17, 22, 33) and kern.route == 'forward'
    me = sg._thaw(kern.labels)['model_error']
    assert (me['k_ce'], me['k_fv'], me['delta_rho_pcm']) == (K_CE, K_FV_M8,
                                                             DELTA_RHO_M8['casmo-2'])
    assert me['s4_reading_casmo2_m8'] == 'STOP for owner'
    # the parsed arrays are the stored ones bit for bit (numpy's reader as the independent one;
    # kern.sha256 is the verified file's, so it alone does not see the parsed content)
    _arrays_bitwise(kern, d/'kernel.npz', {'K': 'K', 'R0': 'R0', 'omega_rad_s': 'omega_rad_s'})


def test_record_p6_reader_smoke_surrogate_sets(runs):
    """Reader smoke, surrogate sets: ``surrogate.read`` reads the P3 record set (CASMO-2) and
    its content hash is the pin, and every array it parsed is the stored member bit for bit."""
    s = record_set(runs, 'casmo-2')
    assert s.sha256 == RECORD_SETS['casmo-2']
    _set_bitwise(s, runs/P3_REL/'export_record'/'surrogate_z_casmo-2'/'surrogate.npz')


def test_p4c4_p6_record_pin(p4c4):
    """The record pin, P4c4: manifest.json (its ``files`` the record's own hash list) and
    run_record.json have their pinned digests and the manifest lists run_record.json at its
    digest; P4c3's ce_reference.npz (read by the npz smoke) has its pinned digest."""
    d = p4c4/P4C4_REL
    assert _sha256_file(d/'manifest.json') == P4C4_MANIFEST_SHA
    files = json.loads((d/'manifest.json').read_text())['files']
    assert files['run_record.json'] == P4C4_RUN_RECORD_SHA == _sha256_file(d/'run_record.json')
    assert _sha256_file(p4c4/P4C3_REL/'export_record'/'ce_reference.npz') == CE_PLANE_SHA


def test_p4c4_p6_verdict_pin(p4c4):
    """The verdict pin, P4c4: run_record.json at its digest has no stop, every judged gate
    (K1-K6 and the labels) passed on both legs, K7 and K8 reported, and K8's readings of record
    for the primary: K 'strongly sensitive' (e 0.209), K/R_d0 'sensitive' (e 0.0138)."""
    rr = json.loads((p4c4/P4C4_REL/'run_record.json').read_text())
    assert _sha256_file(p4c4/P4C4_REL/'run_record.json') == P4C4_RUN_RECORD_SHA
    assert rr['stops'] == []
    for leg in ('native', 'haswell'):
        g = rr['gates'][leg]
        assert all(g[k]['pass_'] is True for k in P4C4_JUDGED), leg
        assert g['K7 (reported)']['pass_'] is None and g['K8 (reported)']['pass_'] is None
        prim = g['K8 (reported)']['value']['primary']
        assert {k: (prim[k]['reading'], prim[k]['e_max']) for k in ('K', 'K_relative')} == \
            K8_PRIMARY[leg], leg


def test_p4c4_p6_reader_smoke_plane_set_and_npz(p4c4):
    """Reader smokes, P4c3's plane set (``surrogate.read``: its content hash is the pin, and it
    carries the transverse_leakage member) and its ce_reference.npz (k_combined[0], this
    export's k_CE, bit for bit)."""
    s = sg.read(p4c4/P4C3_REL/'plane_sets'/'z_casmo-2')
    assert s.sha256 == PLANE_SETS['casmo-2'] and s.transverse_leakage is not None
    _set_bitwise(s, p4c4/P4C3_REL/'plane_sets'/'z_casmo-2'/'surrogate.npz')
    with np.load(p4c4/P4C3_REL/'export_record'/'ce_reference.npz', allow_pickle=False) as z:
        assert float(z['k_combined'][0]) == K_CE_PLANE


# ---------------------------------------------------------------- the transverse_leakage member, synthetic
def _tl(R_: int = 9) -> np.ndarray:
    """A transverse removal per region and group, D != 1 media, about 5 % of the
    fast and 12 % of the thermal absorption (a plane set's Sigma_L is 5-10 %)."""
    base = np.array([[2.0e-4, 6.0e-3], [1.1e-4, 7.0e-3], [1.4e-4, 6.5e-3], [1.2e-4, 7.5e-3],
                     [1.0e-4, 8.0e-3], [1.3e-4, 7.2e-3], [1.5e-4, 6.8e-3], [2.2e-4, 5.0e-3],
                     [5.0e-5, 1.0e-4]])
    return base[:R_]


@lru_cache(maxsize=None)
def SYN_TL_UNEQ() -> sg.SurrogateSet:
    return syn_set(UNEQUAL, transverse_leakage=_tl())


@lru_cache(maxsize=None)
def SYN_TL_EQ() -> sg.SurrogateSet:
    return syn_set(transverse_leakage=_tl())


@pytest.mark.parametrize('route', ['forward', 'adjoint'])
def test_p4c4_transverse_member_dense_reference(route):
    """A surrogate with the transverse_leakage member (SYN_TL_UNEQ: unequal
    slices, D != 1): the state is annihilated by the test author's A(0) with
    sigma_a + Sigma_L (once: the removal of the solvers, card OQ-42), and the
    kernels of both routes equal the dense reference r^T A^-1 b built with
    that removal within 10 kappa_1 eps max|K|, at Omega_DC and Omega_W points,
    on every mode and detector kind. The same set without the member has
    another k_FV."""
    s = SYN_TL_UNEQ()
    base = syn_set(UNEQUAL)
    m = 2
    st = sg.static_state(s, m)
    st0 = sg.static_state(base, m)
    assert abs(st.k - st0.k) > 1e-3*st0.k
    c = my_cells_plane(s, m)
    n = c['n']
    modes = [('absorption', g, w) for g in (0, 1) for w in (W_FUEL3, W_REFL, W_SLAB)] \
        + [('fission', None, w) for w in (W_FUEL3, W_SLAB)] + [('source', 1, W_MIXED)]
    dets = [('flux', g, w) for g in (0, 1) for w in (W_FUEL3, W_REFL, W_SLAB)] \
        + [('fission_rate', None, w) for w in (W_FUEL3, W_MIXED, W_SLAB)] + [('flux', 1, W_LOW)]
    x0 = np.concatenate([np.asarray(st.phi0).ravel(), np.asarray(st.C0).ravel()])
    A0 = my_A(c, st, 0.0)
    ref0 = float(np.abs((c['ns']/st.k)*np.asarray(st.phi0)).max())
    assert float(np.abs(A0 @ x0).max()) <= 1e-8*ref0
    omegas = [0.01, 0.3, 1.0, 10.0**1.25, 1000.0]
    K, kap = my_kernel(c, st, modes, dets, omegas)
    got = sg.noise_kernel(s, st, [prod_mode(x) for x in modes], [prod_det(x) for x in dets],
                          omegas, route=route)
    pole_check(got.K, K, kap, f'transverse member, {route}')
    assert n == 18 and len(modes) != len(dets)


@pytest.mark.parametrize('R_', [1, 4])
@pytest.mark.parametrize('pg,rg', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_p4c4_k4_transverse_equals_mpact(R_, pg, rg):
    """K4 with the member: on a uniform-scatter set with a transverse_leakage
    member (reflecting faces, dx = 1.1 cm) the absorption cell kernels of
    noise_kernel equal mpact.noise_kernel on sigma_a + Sigma_L within 1e-13
    relative (mpact has no member: the sum is the removal)."""
    base = uniform_set(R_)
    tl = np.array([[1.5e-4, 6.0e-3]]) if R_ == 1 else np.array(
        [[2.0e-4, 5.0e-3], [1.1e-4, 7.0e-3], [1.4e-4, 6.5e-3], [2.2e-4, 4.0e-3]])
    s = dataclasses.replace(base, transverse_leakage=tl)
    m = 12//R_
    st = faced_state(s, m, sg.STAGNANT_U, 'reflecting', 'reflecting')
    c = my_cells_plane(s, m)
    n = c['n']
    basis = mpact.BasisState(st.mesh, c['D'], c['v'], c['sa'], c['ns']/st.k, sg.STAGNANT_U,
                             np.asarray(s.scatter[0]), np.asarray(st.phi0), s.precursors(),
                             chi_prompt=c['chi'])
    omegas = [0.1, 1.0, 10.0, 1000.0]
    ref = mpact.noise_kernel(basis, omegas, pert_group=pg, response_group=rg)['kernel']
    modes = [sg.absorption_mode(pg, cell_window(c, j)) for j in range(n)]
    dets = [sg.flux_detector(rg, cell_window(c, r)) for r in range(n)]
    K = sg.noise_kernel(s, st, modes, dets, omegas).K
    for f in range(len(omegas)):
        err = np.abs(K[f] - ref[f].T).max()
        assert err <= 1e-13*np.abs(ref[f]).max(), (f, err)
    plain = faced_state(base, m, sg.STAGNANT_U, 'reflecting', 'reflecting')
    assert abs(plain.k - st.k) > 1e-3*st.k


@pytest.mark.parametrize('part', ['a', 'b'])
def test_p4c4_k1_transverse_synthetic(part):
    """K1 on SYN_TL_EQ (2 cm slices, a transverse_leakage member, D != 1): e <=
    5e-3 at dz = 0.25 cm for two sources and omega = 10 and 100 rad/s, order
    >= 1.6 between 0.5 and 0.25 cm. The exact reference is
    point_source_response on regions(u) of the set (its removal sigma_a +
    Sigma_L): a regions() or a kernel operator that drops, or doubles, the
    member differs by 1e-2 or more (an effect of Sigma_L on the response of
    about 10 %)."""
    s = SYN_TL_EQ()
    zs = (-15.0, -5.0)
    om = [10.0, 100.0]
    e8 = k1_errors(s, None, 8, om, part, zs)
    e4 = k1_errors(s, None, 4, om, part, zs)
    order = np.log2(e4.max(axis=3)/e8.max(axis=3))
    assert e8.max() <= 5e-3, e8.max()
    assert order.min() >= 1.6, order.min()
