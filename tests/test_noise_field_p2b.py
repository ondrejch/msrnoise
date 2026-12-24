"""Gates G2b.1 (c) and G2b.2-G2b.8 of card TASK-20261012-03 P2b (exact-route
checks of propagating and local-white covariances and the exact-route record
of msrnoise.noise_field: exact_local_white_csd, EXACT_ROUTE_DOMAINS,
exact_route_record and field_csd's exact_route_checked), with the owner's
post-results decisions of 2026-10-19:

* G2b.3, "Narrow the record": R8 claims a fission-void term class (void0,
  void) only on the four zero-flux slabs (fission_void_systems = 'ZF4');
  abs keeps all of C8, and the other rows keep their systems. Original:
  R8 on all of C8 for every term class; the reflecting slabs' fission-void
  values (e_pair <= 2e-2 at 512 cells and e(2048) < e(512) failed there)
  are reported, not gated.
* G2b.5 (a), "Narrow rows R3-R5": a gated point (configuration, omega) of
  Omega_Q that failed is not claimed, and an interval between consecutive
  gated points is claimed only when both endpoints passed; the
  per-detector rule is unchanged. The failed points are pinned here
  literally (FAILED_POINTS) and the opt-in grid recomputes them. Original:
  every row's whole closed interval.
* OQ-25 (b): the opt-in grids run native; the Haswell leg runs the default
  module plus G2b.3 and G2b.4 on the 2-G zero-flux open-inlet slab.
* OQ-23, OQ-24, OQ-26 and OQ-27: the defaults.

References, derived here and not read from the code under test or from the
implementer's scripts:

* G2b.2 (a): the bare zero-flux slab without precursors, sigma_a =
  nu_sigma_f - D (pi/L)^2: phi(x) = sin(B x<) sin(B (L - x>))/(D B sin(B L)),
  B^2 = (nu_sigma_f - sigma_a - i omega/v)/D (the msrnoise response to a
  unit point source, -G_D); window integrals in closed form (split at x0,
  product forms of the sine differences), face currents J(0) = sin(B (L -
  x0))/sin(B L) and -J(L) = sin(B x0)/sin(B L); phi0 = A sin(pi x/L), A =
  pi/(2 L nu_sigma_f); S_y by my own x0 rule (20 Gauss-Legendre nodes per
  piece of at most 1 cm). Also at D = 1.7, where a dropped D shows.
* G2b.2 (c): my own steady state (static_reference_cell_averages and
  state_at_points), strengths, flowing.point_source_response calls, window
  integrals (20 nodes per piece of at most 1 cm, split at x0), face
  currents, own normalization and electronics, and the x0 rule of card C1
  rebuilt here.
* G2b.4 and G2b.5 (b): S_y = S_in int p_l(k - k') y(k') y(k')^H dk', p_l(q)
  = (l/pi)/(1 + q^2 l^2), k = omega/u_p, y(k') the FV rows (P2's my_row)
  applied to the exact cell averages of
  flowing.propagating_reference_cell_averages at wavenumber k' (G2.7's
  convention), by composite Gauss-Legendre in k' on |k'| <= 30 rad/cm
  (kprime_breakpoints: geometric around 0 and around each carrier
  wavenumber; one set of responses serves every l and u_p; m and m + 4
  nodes per panel). The reference is evaluated on a support mesh whose
  edges are 0, L and the ends of the intervals the rows integrate (a
  window's two cut cells and the run of whole cells between them, the face
  cells), checked against the full mesh within 1e-12 at every omega.
* G2b.5 (a), G2b.6: G2.7's per-detector metric e_d = |y_FV,d - y_ex,d| /
  |y_ex,d|, y_FV = field_csd's rank1_factor, y_ex as above at k = omega/u_p
  on the same support mesh (the 256-cell rows included).
* G2b.7: the card's table and call list written out here; the C8 media
  read from the YAML files; a fresh default scan (P1's _critical); P2's
  flag rule (_my_flags); the narrowed claim rule rewritten here
  (my_claimed).

Metrics: e_pair(S, R) = max_ij |S_ij - R_ij|/sqrt(R_ii R_jj) over the D x D
matrix at one omega; the matrix metric max|S - R|/max|R| reported.

Default suite (about 2 min on an idle owl): G2b.1 (c); G2b.7 in full with
the narrowing; G2b.8; G2b.2 (a) at 0.1 and 30 rad/s with sigma^2 = 1, at D
= 1.7 on the zone [20, 40] cm, and the functionals' piece rule at D = 1.7,
and (c) on two cases and on unequal group betas; G2b.3 on the 1-G
zero-flux loop slab at 512 cells, 0.1 and 3 rad/s, abs and void0, sigma^2
= 1; G2b.4 on that slab at 256 cells, 0.3 rad/s, l = 20 cm, abs (m = 4
against 8); G2b.5 (a) on that slab with in-between points; G2b.6 at 0.1
and 30 rad/s on it. MSRNOISE_ST_P2B_FULL=1 runs every grid (G2b.2 (a) and
(b), G2b.3, G2b.4 and G2b.5 (b) with m = 8 against 12, G2b.5 (a) and
G2b.6); MSRNOISE_ST_P2B_CASES (comma-separated configuration ids, e.g.
2g-zero_flux-open) limits the opt-in grids to those configurations
(OQ-25 (b)'s Haswell leg).
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from msrnoise import config, flowing, noise_field as nf, noise_sim as ns
from msrnoise.mesh import Mesh1D, slab_1d

import test_noise_field_p1 as p1
import test_noise_field_p2 as p2

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_ST_P2B_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P2B_FULL=1')
_CASES = os.environ.get('MSRNOISE_ST_P2B_CASES')

L = p1.L
OMEGA_P = (0.1, 0.3, 0.8, 3.0, 30.0)
OMEGA_Q = tuple(sorted(set(OMEGA_P) | {10.0**(-1+k/4) for k in range(10)}))
OMEGA_PP = tuple(sorted(set(OMEGA_P) | {1.0, 10.0}))
C8 = p1.C8
ZF4 = p1.ZF4
ZF_LOOP = p2.ZF_LOOP
REFL4 = tuple(c for c in C8 if c[1] == 'reflecting')
ZFL1 = ('msr_1g_flowing', 'zero_flux', 8.0)
_id = p1._id
ZONES = tuple((20.0*j, 20.0*(j+1)) for j in range(5))
W10, W17, W30 = 10.0, 10.0**1.25, 30.0
# Owner decision 2026-10-19 (G2b.5 (a), post-results): the failed gated points
# of R3-R5 (written out here; recomputed by the opt-in G2b.5 (a) grid).
FAILED_POINTS = {
    'R3': {('1g-reflecting-loop', W10), ('1g-reflecting-loop', W17),
           ('1g-reflecting-open', W10), ('2g-reflecting-loop', W10),
           ('2g-reflecting-loop', W17), ('2g-reflecting-loop', W30),
           ('2g-reflecting-open', W17), ('2g-reflecting-open', W30)},
    'R4': {('1g-reflecting-loop', W10), ('1g-reflecting-open', W10)},
    'R5': {('2g-zero_flux-open', W10)},
}


def _sel(configs):
    """The opt-in configurations, limited by MSRNOISE_ST_P2B_CASES."""
    if not _CASES:
        return tuple(configs)
    want = {v.strip() for v in _CASES.split(',') if v.strip()}
    return tuple(c for c in configs if _id(c) in want)


def _system(c, n):
    return p1._system(*c, n)


def _dets(s, c):
    return p1.d1d(s.G, c[1] == 'zero_flux')


def _abs(s):
    return nf.void_terms(s, c_f=0.0, c_r=0.0)


def _void0(s):
    return nf.void_terms(s, c_r=0.0)


def _terms(s, kind):
    return {'abs': _abs, 'void0': _void0, 'void': nf.void_terms}[kind](s)


def _term_kinds(c):
    return ('abs', 'void0') if c[0] == 'msr_1g_flowing' else ('abs', 'void0', 'void')


def e_pair(S, R):
    """max_ij |S_ij - R_ij|/sqrt(R_ii R_jj) over a D x D matrix."""
    S, R = np.asarray(S), np.asarray(R)
    d = np.sqrt(np.real(np.diag(R)))
    return float((np.abs(S-R)/np.outer(d, d)).max())


def e_mat(S, R):
    return float(np.abs(np.asarray(S)-R).max()/np.abs(R).max())


def _edges(m):
    e = np.concatenate([[0.0], np.cumsum(m.cell_widths)])
    e[-1] = float(m.length)
    return e


def zone_means(m, a, b):
    """The cell means of the indicator 1[a, b] cm (overlap/dx)."""
    e = _edges(m)
    return np.clip(np.minimum(e[1:], b)-np.maximum(e[:-1], a), 0.0, None)/m.cell_widths


# ===========================================================================
# G2b.1 (c): field_csd's key set
# ===========================================================================

P2_KEYS = {'f_hz', 'omega_rad_s', 'S_y', 'S_e', 'detector_noise', 'apsd', 'coherence',
           'phase', 'conventions', 'below_verified_band', 'above_verified_band',
           'verified_band_rad_s', 'verified_band_hz', 'covariance', 'rank1_factor',
           'rank1_level', 'propagating_unverified', 'propagating_verification',
           'backward_error', 'backward_error_axes', 'amplitude_unit',
           'amplitude_unit_text', 'definition', 'terms', 'detectors', 'system'}


def test_g2b1c_field_csd_keys():
    """Gate G2b.1 (c): the keys of field_csd's result are P2's
    (noise_field.py:1191-1207 at f6d041d, written out here) plus exactly
    exact_route_checked ((F,) bool) and exact_route_verification (a dict),
    for a propagating, a local-white and an explicit covariance."""
    s = _system(ZFL1, 64)
    det = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    for cov in (nf.propagating(s, 1.0), nf.local_white(s, 1.0),
                nf.explicit_covariance(np.eye(64))):
        r = nf.field_csd(s, det, _abs(s), cov, [0.3, 3.0])
        assert set(r) == P2_KEYS | {'exact_route_checked', 'exact_route_verification'}
        assert r['exact_route_checked'].dtype == bool and r['exact_route_checked'].shape == (2,)
        assert isinstance(r['exact_route_verification'], dict)


# ===========================================================================
# G2b.7 the record
# ===========================================================================

TABLE = (
    ('R1', 'G2.7 (a1); G2b.6', 'C8', (1024,), ('rank1(u)',), ('void0',), (0.1, 0.8)),
    ('R2', 'G2.7 (a2); G2b.6', 'C8', (1024,), ('rank1(u)',), ('abs',), (0.1, 30.0)),
    ('R3', 'G2b.5 (a)', 'C8', (1024,), ('rank1(40)',), ('abs',), (0.1, 30.0)),
    ('R4', 'G2b.5 (a)', 'C8', (1024,), ('rank1(10)',), ('abs',), (0.1, 10.0)),
    ('R5', 'G2b.5 (a)', 'ZF4', (1024,), ('rank1(40)',), ('void0',), (0.1, 30.0)),
    ('R6', 'G2b.4', 'ZF4', (1024,),
     ('decorrelated(5, u)', 'decorrelated(20, u)', 'decorrelated(100, u)'),
     ('abs', 'void0'), (0.1, 30.0)),
    ('R7', 'G2b.5 (b)', 'ZF-loop', (1024,), ('decorrelated(20, 10)', 'decorrelated(20, 40)'),
     ('abs', 'void0'), (0.1, 30.0)),
    ('R8', 'G2b.3', 'C8', (512, 1024, 2048), ('local_white',), ('abs', 'void0', 'void'),
     (0.1, 30.0)),
    # card TASK-20261202-07 C2b (OQ-20): the composition set of C1.4
    ('R9', 'C1.4 (TASK-20261202-07)', 'C8', (1024,), ('rank1(u)',), ('fissile0.6',),
     (0.1, 0.8)),
)


def test_g2b7a_domains_table():
    """Gate G2b.7 (a): EXACT_ROUTE_DOMAINS equals card C's table (written
    out here; R9 added by card TASK-20261202-07 C2b, OQ-20, R1-R8
    unchanged), with the owner's narrowing of 2026-10-19: R8's
    fission_void_systems 'ZF4' (None elsewhere); R3-R5 gated on Omega_Q (14
    points, built here) with the failed points of FAILED_POINTS (none
    elsewhere); the system sets C8, ZF4 and ZF-loop; the record's text
    names the narrowing and the not_checked list holds E's items with the
    two narrowed ones."""
    assert len(OMEGA_Q) == 14 and OMEGA_Q[0] == 0.1 and OMEGA_Q[-1] == 30.0
    rows = nf.EXACT_ROUTE_DOMAINS
    assert [r['row'] for r in rows] == [t[0] for t in TABLE]
    for r, (row, backed, systems, n, cov, terms, om) in zip(rows, TABLE):
        assert r['backed_by'] == backed and r['systems'] == systems, row
        assert tuple(r['n_cells']) == n and tuple(r['covariance']) == cov, row
        assert tuple(r['terms']) == terms and tuple(r['omega_rad_s']) == om, row
        assert r['fission_void_systems'] == ('ZF4' if row == 'R8' else None), row
        if row in FAILED_POINTS:
            np.testing.assert_allclose(r['gated_omega_rad_s'], OMEGA_Q, rtol=1e-15, atol=0)
            got = {(c, w) for c, w in r['failed_points']}
            assert len(got) == len(r['failed_points']) == len(FAILED_POINTS[row])
            for c, w in got:
                assert any(c == c2 and abs(w-w2) <= 1e-15*w2 for c2, w2 in FAILED_POINTS[row])
        else:
            assert r['gated_omega_rad_s'] is None and tuple(r['failed_points']) == (), row
    ids = tuple(_id(c) for c in C8)
    assert set(nf.SYSTEM_SETS['C8']) == set(ids) and len(nf.SYSTEM_SETS['C8']) == 8
    assert set(nf.SYSTEM_SETS['ZF4']) == {_id(c) for c in ZF4}
    assert set(nf.SYSTEM_SETS['ZF-loop']) == {_id(c) for c in ZF_LOOP}
    rule = nf.EXACT_ROUTE_RULE
    assert '2026-10-19' in rule and 'zero-flux' in rule and 'both passed' in rule
    nc = ' | '.join(nf.EXACT_ROUTE_NOT_CHECKED)
    for item in ('partial windows', 'explicit covariances', 'stagnant systems',
                 'source terms', 'removal term', 'reflecting slabs', 'R3-R5'):
        assert item in nc, item
    assert 'narrowing' in nf.EXACT_ROUTE_BASIS


def test_g2b7a_media_and_critical_values():
    """Gate G2b.7 (a): the embedded media equal the YAML files by value
    (medium and precursors), the files' sha256 are A7's, and the embedded
    critical sigma_a equal a fresh default scan (P1's _critical) within
    1e-12 relative, configuration by configuration."""
    a7 = {'msr_1g_flowing': 'e728652d', 'msr_2g_flowing': '84e8be9d'}
    for name, prefix in a7.items():
        path = ROOT/'configs'/'materials'/f'{name}.yaml'
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        emb = nf.C8_MEDIA[name]
        assert sha.startswith(prefix) and emb['sha256'] == sha
        assert emb['path'] == f'configs/materials/{name}.yaml'
        y = config.load_yaml(path)
        assert emb['medium'] == y['medium'] and emb['precursors'] == y['precursors']
    assert set(nf.C8_CRITICAL_SIGMA_A) == {_id(c) for c in C8}
    for c in C8:
        fresh = np.atleast_1d(np.asarray(p1._critical(*c)[0], dtype=float))
        emb = np.asarray(nf.C8_CRITICAL_SIGMA_A[_id(c)], dtype=float)
        assert emb.shape == fresh.shape
        assert np.all(np.abs(emb-fresh) <= 1e-12*np.abs(fresh)), (c, emb, fresh)


def _check_p2_flags(s, terms, cov, omega, r):
    """G2b.7 (c): propagating_unverified and its record are P2's rule
    (_my_flags); all False with record None for other covariances."""
    if isinstance(cov, nf.PropagatingCovariance):
        fission = any(isinstance(t, ns.Term) and t.kind == 'fission' for t in terms)
        expect, res = p2._my_flags(s, fission, omega)
        np.testing.assert_array_equal(r['propagating_unverified'], expect)
        rec = r['propagating_verification']
        assert rec['fission_term'] == fission and rec['omega_max_rad_s'] == 30.0
        dx = float(s.mesh.cell_widths.max())
        assert rec['mesh_coarse'] == bool(s.n < 1024 or dx > (100.0/1024.0)*(1+1e-12))
        if res is not None and s.kind == 'flowing':
            assert rec['advected_omega_res']['omega_res_rad_s'] == pytest.approx(res, rel=1e-14)
    else:
        assert not np.any(r['propagating_unverified'])
        assert r['propagating_verification'] is None


def _rec(s, dets, terms, cov, omega):
    """field_csd's exact-route domain per omega (and the record), with the
    G2b.7 (c) flag check; the record equals exact_route_record's."""
    omega = list(np.atleast_1d(omega))
    r = nf.field_csd(s, dets, terms, cov, omega)
    _check_p2_flags(s, terms, cov, np.asarray(omega, dtype=float), r)
    rec = r['exact_route_verification']
    np.testing.assert_array_equal(r['exact_route_checked'], [d is not None for d in rec['domain']])
    return rec['domain'], rec


def _direct(s, **medium_changes):
    """A directly built flowing NoiseSystem (no scan, no criticality test):
    s's mesh, faces, loop, return fraction and phi0, its medium with the
    given changes (precursors=..., loop_time_s=..., return_fraction=...,
    faces=... override those of s)."""
    pre = medium_changes.pop('precursors', s.precursors)
    loop = medium_changes.pop('loop_time_s', s.loop_time_s)
    rf = medium_changes.pop('return_fraction', s.return_fraction)
    faces = medium_changes.pop('faces', s.faces)
    return ns.NoiseSystem('flowing', s.mesh, dict(s.medium, **medium_changes), list(pre),
                          np.array(s.phi0), s.verified_band_rad_s, loop, rf,
                          name='direct', faces=faces)


def test_g2b7b_rank1_intervals():
    """Gate G2b.7 (b), first calls: the 1-G zero-flux loop slab at 1024
    cells, D_1D, void0 at rank 1, omega (0.1, 0.5, 0.8, 0.801, 3) -> (R1,
    R1, R1, None, None) (0.801 is below omega_res = 0.8014: R1's top is
    0.8); abs, (0.1, 30, 31) -> (R2, R2, None). Added: both ends within the
    1e-12 relative tolerance, (0.1 (1 - 5e-13), 0.8 (1 + 5e-13), 30 (1 +
    5e-13)) -> claimed, (0.1 (1 - 2e-12), 0.8 (1 + 2e-12), 30 (1 + 2e-12))
    -> None; the record's classes (system, detectors, covariance, terms,
    row)."""
    s = _system(ZFL1, 1024)
    dets = _dets(s, ZFL1)
    dom, rec = _rec(s, dets, _void0(s), nf.propagating(s, 1.0), (0.1, 0.5, 0.8, 0.801, 3.0))
    assert dom == ['R1', 'R1', 'R1', None, None]
    assert rec['system_class'] == '1g-zero_flux-loop' and rec['system_class_failed'] is None
    assert rec['detectors_in_class'] is True and rec['detector_outside'] is None
    assert rec['covariance_class'] == 'rank1(u)' and rec['term_class'] == 'void0'
    assert rec['row'] == 'R1' and rec['n_cells'] == 1024
    assert rec['rule'] == nf.EXACT_ROUTE_RULE
    assert rec['not_checked'] == list(nf.EXACT_ROUTE_NOT_CHECKED)
    assert [d['row'] for d in rec['domains']] == [t[0] for t in TABLE]
    assert set(rec['basis']) >= {'R1', 'R8', 'metrics', 'narrowing'}
    dom, rec = _rec(s, dets, _abs(s), nf.propagating(s, 1.0), (0.1, 30.0, 31.0))
    assert dom == ['R2', 'R2', None] and rec['term_class'] == 'abs'
    tol_in = (0.1*(1-5e-13), 0.8*(1+5e-13))
    tol_out = (0.1*(1-2e-12), 0.8*(1+2e-12))
    assert _rec(s, dets, _void0(s), nf.propagating(s, 1.0), tol_in+tol_out)[0] == \
        ['R1', 'R1', None, None]
    assert _rec(s, dets, _abs(s), nf.propagating(s, 1.0), (30.0*(1+5e-13), 30.0*(1+2e-12)))[0] \
        == ['R2', None]


def test_g2b7b_meshes_and_geometry():
    """Gate G2b.7 (b): void0 at rank 1 at 512 and at 2048 cells -> None; a
    graded 1024-cell mesh -> None (its widths); L = 120 cm with 1228 cells
    -> None (its length). Added: L = 100 (1 + 1e-9) cm -> None, L = 100 (1
    + 5e-13) cm -> R1 (directly built); the widths compared exactly
    (verifier mutant V9, REV-110fafd-03): 1024 cells with widths 511 and
    512 moved by +1e-9 and -1e-9 relative (length 100 cm, the same double)
    -> None naming the widths, unmoved (the same construction) -> R1."""
    w = (0.1, 0.3)
    for n in (512, 2048):
        s = _system(ZFL1, n)
        dom, rec = _rec(s, _dets(s, ZFL1), _void0(s), nf.propagating(s, 1.0), w)
        assert dom == [None, None] and rec['system_class'] == '1g-zero_flux-loop', n
        assert rec['row'] is None
    med, pre = p1._material('msr_1g_flowing')
    g = ns.flowing_system(p1._graded(1024, 1.5), med, pre, 8.0, 1.0,
                          verified_band_rad_s=(0.1, 1e3), left='zero_flux', right='zero_flux')
    dom, rec = _rec(g, _dets(g, ZFL1), _void0(g), nf.propagating(g, 1.0), w)
    assert dom == [None, None] and rec['system_class'] is None
    assert 'width' in rec['system_class_failed']
    s120 = ns.flowing_system(slab_1d(120.0, 1228), med, pre, 8.0, 1.0,
                             verified_band_rad_s=(0.1, 1e3), left='zero_flux', right='zero_flux')
    dom, rec = _rec(s120, _dets(s120, ZFL1), _void0(s120), nf.propagating(s120, 1.0), w)
    assert dom == [None, None] and rec['system_class'] is None
    assert 'length' in rec['system_class_failed']
    s = _system(ZFL1, 1024)
    for length, row in ((L*(1+1e-9), None), (L*(1+5e-13), 'R1')):
        d = ns.NoiseSystem('flowing', slab_1d(length, 1024), s.medium, s.precursors,
                           np.array(s.phi0), s.verified_band_rad_s, 8.0, 1.0, faces=s.faces)
        assert _rec(d, _dets(d, ZFL1), _void0(d), nf.propagating(d, 1.0), w)[0] == [row]*2
    for off, row in ((0.0, 'R1'), (1e-9, None)):
        wd = np.full(1024, L/1024)
        wd[511] *= 1+off
        wd[512] *= 1-off
        assert wd.sum() == L
        d = ns.NoiseSystem('flowing', Mesh1D(np.cumsum(wd)-wd/2, wd, L), s.medium, s.precursors,
                           np.array(s.phi0), s.verified_band_rad_s, 8.0, 1.0, faces=s.faces)
        dom, rec = _rec(d, _dets(d, ZFL1), _void0(d), nf.propagating(d, 1.0), w)
        assert dom == [row]*2, off
        assert (rec['system_class_failed'] is None) == (row is not None), off
        if row is None:
            assert 'width' in rec['system_class_failed']


def test_g2b7b_medium_by_value():
    """Gate G2b.7 (b): D x (1 + 1e-9) in a directly built system -> None;
    sigma_a x (1 + 2e-5) (directly built) -> None, x (1 + 1e-7) -> R1
    (directly built, and through flowing_system with that sigma_a
    supplied). Added (mutant MR8): v, nu_sigma_f, u, beta, lambda each
    moved by 1e-12 relative -> None; on the 2-G slab scatter, chi_prompt
    and the precursor chi moved -> None, unmoved (directly built) -> R1."""
    s = _system(ZFL1, 1024)
    dets = _dets(s, ZFL1)
    w = (0.1, 0.5)
    cov = nf.propagating(s, 1.0)
    sa = float(s.medium['sigma_a'])
    assert _rec(_direct(s), dets, _void0(s), cov, w)[0] == ['R1', 'R1']
    bad = dict(D=1.0*(1+1e-9), v=2.2e5*(1+1e-12), nu_sigma_f=1.0e-2*(1+1e-12),
               u=20.0*(1+1e-12), sigma_a=sa*(1+2e-5))
    for key, val in bad.items():
        d = _direct(s, **{key: val})
        dom, rec = _rec(d, dets, _void0(d), nf.propagating(d, 1.0, u_p=20.0), w)
        assert dom == [None, None], key
        assert rec['system_class'] is None and rec['system_class_failed'], key
    for pre in ([{'beta': 0.0064*(1+1e-12), 'lambda': 0.0784}],
                [{'beta': 0.0064, 'lambda': 0.0784*(1+1e-12)}],
                [{'beta': 0.0064, 'lambda': 0.0784}, {'beta': 1e-6, 'lambda': 1.0}]):
        d = _direct(s, precursors=pre)
        assert _rec(d, dets, _void0(d), cov, w)[0] == [None, None], pre
    d = _direct(s, sigma_a=sa*(1+1e-7))
    assert _rec(d, dets, _void0(d), cov, w)[0] == ['R1', 'R1']
    med, pre = p1._material('msr_1g_flowing')
    f = ns.flowing_system(s.mesh, med, pre, 8.0, 1.0, verified_band_rad_s=(0.1, 1e3),
                          sigma_a=sa*(1+1e-7), left='zero_flux', right='zero_flux')
    assert f.medium['sigma_a'] == sa*(1+1e-7)
    assert _rec(f, dets, _void0(f), nf.propagating(f, 1.0), w)[0] == ['R1', 'R1']
    c2 = ('msr_2g_flowing', 'zero_flux', 8.0)
    s2 = _system(c2, 1024)
    d2 = _dets(s2, c2)
    cov2 = nf.propagating(s2, 1.0)
    assert _rec(_direct(s2), d2, _void0(s2), cov2, w)[0] == ['R1', 'R1']
    pre2 = s2.precursors[0]
    for change in (dict(scatter=[[0.0, 0.0], [8.3e-3*(1+1e-12), 0.0]]),
                   dict(chi_prompt=[1.0-1e-13, 1e-13]),
                   dict(precursors=[dict(pre2, chi=[1.0-1e-13, 1e-13])]),
                   dict(precursors=[dict(pre2, beta=[6.4e-3, 6.4e-3*(1+1e-12)])])):
        d = _direct(s2, **change)
        assert _rec(d, d2, _void0(d), nf.propagating(d, 1.0), w)[0] == [None, None], change


def test_g2b7b_covariance_classes():
    """Gate G2b.7 (b): ell = 20 at 3 rad/s -> R6, ell = 30 -> None, ell =
    20 (1 + 1e-9) -> None; u_p = 10, abs, at 10 and 17.8 rad/s -> (R4,
    None); u_p = 10, void0 -> None; u_p = 40, void0 on the 1-G reflecting
    loop slab -> None. Added: ell 5 and 100 and 20 (1 + 5e-13) -> R6; u_p =
    40 abs -> R3, void0 -> R5 (1-G zero-flux loop, no failed point); u_p =
    u (1 + 5e-13) -> R1, u (1 + 2e-12) and u (1 + 1e-9) -> None, u_p = 25
    -> None; a
    propagating window (0, 99) cm -> None (mutant MR3), the window (0, 100)
    given explicitly -> R1; u_p = 10 and 40 at l = 20 -> R7 and at l = 5
    -> None."""
    s = _system(ZFL1, 1024)
    dets = _dets(s, ZFL1)
    v0, ab = _void0(s), _abs(s)
    for ell, row in ((20.0, 'R6'), (30.0, None), (20.0*(1+1e-9), None), (5.0, 'R6'),
                     (100.0, 'R6'), (20.0*(1+5e-13), 'R6'), (20.0*(1+2e-12), None)):
        dom, rec = _rec(s, dets, v0, nf.propagating(s, 1.0, ell=ell), 3.0)
        assert dom == [row], ell
        if row:
            assert rec['covariance_class'] == f'decorrelated({ell:.0f}, u)'
    dom, rec = _rec(s, dets, ab, nf.propagating(s, 1.0, u_p=10.0), (10.0, 17.8))
    assert dom == ['R4', None] and rec['covariance_class'] == 'rank1(10)'
    assert _rec(s, dets, v0, nf.propagating(s, 1.0, u_p=10.0), (0.1, 3.0))[0] == [None, None]
    assert _rec(s, dets, ab, nf.propagating(s, 1.0, u_p=40.0), (0.1, 30.0))[0] == ['R3', 'R3']
    assert _rec(s, dets, v0, nf.propagating(s, 1.0, u_p=40.0), (0.1, 30.0))[0] == ['R5', 'R5']
    c = ('msr_1g_flowing', 'reflecting', 8.0)
    sr = _system(c, 1024)
    assert _rec(sr, _dets(sr, c), _void0(sr), nf.propagating(sr, 1.0, u_p=40.0),
                (0.1, 3.0))[0] == [None, None]
    for u_p, row in ((20.0*(1+5e-13), 'R1'), (20.0*(1+2e-12), None), (20.0*(1+1e-9), None),
                     (25.0, None)):
        assert _rec(s, dets, v0, nf.propagating(s, 1.0, u_p=u_p), 0.3)[0] == [row], u_p
    dom, rec = _rec(s, dets, v0, nf.propagating(s, 1.0, window=(0.0, 99.0)), 0.3)
    assert dom == [None] and rec['covariance_class'] is None
    assert _rec(s, dets, v0, nf.propagating(s, 1.0, window=(0.0, 100.0)), 0.3)[0] == ['R1']
    for u_p in (10.0, 40.0):
        for ell, row in ((20.0, 'R7'), (5.0, None)):
            dom, rec = _rec(s, dets, ab, nf.propagating(s, 1.0, u_p=u_p, ell=ell), 3.0)
            assert dom == [row], (u_p, ell)


def test_g2b7b_detector_class():
    """Gate G2b.7 (b): the window [20.5, 61.7] cm -> None; a point
    detector, a window [10, 20] -> None; 2-G weights (1, 0.5) -> None,
    weights (2, 0) -> as (1, 0); a D_1D subset with electronics and 'own'
    -> as the full set. Added: (2, 2) -> as (1, 1), (-1, 0) -> None, a
    uniform detector -> None, [z - 1, z + 1 + 1e-12] -> None, a reflecting
    slab's windows in any order -> claimed; a face current's weights are
    judged too (verifier mutant V1, REV-110fafd-02): (1, 0.5) and (0, 1)
    -> None naming it, (2, 2) -> as (1, 1)."""
    s = _system(ZFL1, 1024)
    v0, cov = _void0(s), nf.propagating(s, 1.0)
    w = (0.1, 0.8, 0.801)
    full = _rec(s, _dets(s, ZFL1), v0, cov, w)[0]
    assert full == ['R1', 'R1', None]
    el = {'gain': 2.5, 'time_constant_s': 0.05, 'delay_s': 0.2}
    sub = [ns.Detector('w60', 'window', x_lo_cm=59.0, x_hi_cm=61.0, normalization='own',
                       electronics=el),
           nf.FaceCurrent('R', 'right', normalization='own', electronics=el),
           ns.Detector('w15', 'window', x_lo_cm=14.0, x_hi_cm=16.0)]
    assert _rec(s, sub, v0, cov, w)[0] == full
    for bad in (ns.Detector('wb', 'window', x_lo_cm=20.5, x_hi_cm=61.7),
                ns.Detector('p', 'point', x_cm=30.0),
                ns.Detector('w1020', 'window', x_lo_cm=10.0, x_hi_cm=20.0),
                ns.Detector('u', 'uniform'),
                ns.Detector('wz', 'window', x_lo_cm=29.0, x_hi_cm=31.0+1e-12)):
        dom, rec = _rec(s, sub+[bad], v0, cov, w)
        assert dom == [None]*3 and rec['detectors_in_class'] is False, bad
        assert bad.name in rec['detector_outside']
    c2 = ('msr_2g_flowing', 'zero_flux', 8.0)
    s2 = _system(c2, 1024)
    ab2, cov2 = _abs(s2), nf.propagating(s2, 1.0)
    w2 = (0.1, 30.0, 31.0)
    for g, expect in (((1.0, 0.0), ['R2', 'R2', None]), ((2.0, 0.0), ['R2', 'R2', None]),
                      ((1.0, 1.0), ['R2', 'R2', None]), ((2.0, 2.0), ['R2', 'R2', None]),
                      ((1.0, 0.5), [None]*3), ((-1.0, 0.0), [None]*3), ((0.0, 1.0), [None]*3)):
        dets = [ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=g),
                nf.FaceCurrent('L', 'left', groups=(1.0, 0.0))]
        assert _rec(s2, dets, ab2, cov2, w2)[0] == expect, g
    for g, expect in (((1.0, 0.5), [None]*3), ((0.0, 1.0), [None]*3),
                      ((2.0, 2.0), ['R2', 'R2', None])):
        dets = [ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 0.0)),
                nf.FaceCurrent('L', 'left', groups=g)]
        dom, rec = _rec(s2, dets, ab2, cov2, w2)
        assert dom == expect, g
        assert (rec['detector_outside'] is None) == (expect[0] is not None), g
        if expect[0] is None:
            assert "'L'" in rec['detector_outside'], g
    cr = ('msr_2g_flowing', 'reflecting', None)
    sr = _system(cr, 1024)
    assert _rec(sr, _dets(sr, cr)[::-1], _abs(sr), nf.propagating(sr, 1.0), w2)[0] == \
        ['R2', 'R2', None]


def test_g2b7b_term_classes():
    """Gate G2b.7 (b): the 2-G default void (with removal) at rank 1 ->
    None and local white at 1024 cells (zero-flux loop slab) -> R8;
    void_terms(c_a=2, c_f=2, c_r=0) -> void0; (c_a=1, c_f=0.5) -> None; abs
    written in 1/cm with the same absolute amplitudes -> abs; a source term
    -> None. Added (mutants MR16, MR17): c_a = c_f = -1 -> void0, c_a = 3
    (abs) -> abs, void0 written in 1/cm -> void0, c_a = 0, c_f = 1 (fission
    only) -> None, the removal alone -> None, void with c_r = 2 -> None;
    exact_route_record called directly (field_csd refuses mixed units) with
    a source term beside abs or void0 -> no class (mutant MR21, equivalent
    through field_csd). Added (REV-110fafd-03; called directly, mixed
    units): void0 with the removal 1 <- 0 of -8.3e-3 1/cm -> void (R8),
    with the transposed 0 <- 1 of the same amplitude -> no class (kills a
    removal amplitude stored without its direction). The verifier's mutant
    V6 (the removal's index (to, from) transposed in _amplitude_vector) is
    equivalent: the call's vector and the void references are built with
    the same one-to-one layout, and _term_class uses only dot products and
    maxima, which one common permutation of the entries leaves unchanged.
    Added (verifier mutant V13, REV-c0ef227-02: the removal's sign dropped
    in _amplitude_vector): void with c_r = -1, the removal of the wrong
    sign, -> None at local white, 1024 cells, 0.3 rad/s."""
    c2 = ('msr_2g_flowing', 'zero_flux', 8.0)
    s2 = _system(c2, 1024)
    d2 = _dets(s2, c2)
    dom, rec = _rec(s2, d2, nf.void_terms(s2), nf.propagating(s2, 1.0), (0.1, 3.0))
    assert dom == [None, None] and rec['term_class'] == 'void'
    dom, rec = _rec(s2, d2, nf.void_terms(s2), nf.local_white(s2, 1.0), (0.1, 30.0))
    assert dom == ['R8', 'R8'] and rec['term_class'] == 'void'
    s = _system(ZFL1, 1024)
    dets = _dets(s, ZFL1)
    cov = nf.propagating(s, 1.0)
    sa = float(s.medium['sigma_a'])
    nsf = float(s.medium['nu_sigma_f'])
    cases = (
        (nf.void_terms(s, c_a=2.0, c_f=2.0, c_r=0.0), 'void0', 'R1'),
        (nf.void_terms(s, c_a=-1.0, c_f=-1.0, c_r=0.0), 'void0', 'R1'),
        (nf.void_terms(s, c_a=1.0, c_f=0.5, c_r=0.0), None, None),
        (nf.void_terms(s, c_a=0.0, c_f=1.0, c_r=0.0), None, None),
        (nf.void_terms(s, c_a=3.0, c_f=0.0, c_r=0.0), 'abs', 'R2'),
        ((ns.Term('absorption', ns.uniform(), (1.0,), '1/cm', -sa),), 'abs', 'R2'),
        ((ns.Term('absorption', ns.uniform(), (1.0,), '1/cm', -sa),
          ns.Term('fission', ns.uniform(), (1.0,), '1/cm', -nsf)), 'void0', 'R1'),
        ((ns.Term('source', ns.uniform(), 0, 'n/(cm^3 s)', 1.0),), None, None),
    )
    for terms, cls, row in cases:
        dom, rec = _rec(s, dets, terms, cov, 0.3)
        assert rec['term_class'] == cls and dom == [row], (terms, rec['term_class'])
    src = ns.Term('source', ns.uniform(), 0, 'n/(cm^3 s)', 1.0)
    for terms in ((src,), _abs(s)+(src,), _void0(s)+(src,)):
        checked, rec = nf.exact_route_record(s, dets, terms, nf.local_white(s, 1.0), [0.3])
        assert not checked.any() and rec['term_class'] is None, terms
        assert rec['term_class_failed'] == 'a source term'
    ab2 = _abs(s2)
    for terms, cls in (((nf.RemovalTerm(1, 0, 'relative', -1.0),), None),
                       (nf.void_terms(s2, c_r=2.0), None),
                       (nf.void_terms(s2, c_r=-1.0), None),
                       (ab2, 'abs')):
        assert _rec(s2, d2, terms, nf.local_white(s2, 1.0), 0.3)[1]['term_class'] == cls
    v0r = nf.void_terms(s2, c_r=0.0)
    for rem, cls in ((nf.RemovalTerm(1, 0, '1/cm', -8.3e-3), 'void'),
                     (nf.RemovalTerm(0, 1, '1/cm', -8.3e-3), None)):
        checked, rec = nf.exact_route_record(s2, d2, v0r+(rem,), nf.local_white(s2, 1.0), [0.3])
        assert rec['term_class'] == cls, rem
        assert checked.tolist() == [cls is not None], rem


def test_g2b7b_local_white_classes():
    """Gate G2b.7 (b): local white sigma^2 = 1 at 256, 512, 1024 and 2048
    cells -> (None, R8, R8, R8) (and 4096 cells -> None); the indicator of [20, 40] cm, and that
    plus 0.5 x the indicator of [60, 80] cm (cell means, 1024 cells) -> R8;
    sigma^2 in one cell, or a linear ramp -> None. Added (mutants MR10,
    MR18): sigma^2 = 1e-20 and 1e20 x uniform -> R8, a ramp of amplitude
    1e-13 -> None, the zone combination with 1e-11 relative noise -> None;
    on a 4-cell slab (cell means of the zones straddle the cells) sigma^2 =
    (0.8, 0, 0.4, 0) needs a negative zone coefficient (exactly z0 + 2/3 z3
    - 1/6 z4) -> covariance class None, z0 + z3 -> local_white."""
    for n, row in ((256, None), (512, 'R8'), (1024, 'R8'), (2048, 'R8'), (4096, None)):
        s = _system(ZFL1, n)
        dom, rec = _rec(s, _dets(s, ZFL1), _void0(s), nf.local_white(s, 1.0), (0.1, 30.0))
        assert dom == [row, row] and rec['covariance_class'] == 'local_white', n
    s = _system(ZFL1, 1024)
    m, dets, v0 = s.mesh, _dets(s, ZFL1), _void0(s)
    z = [zone_means(m, a, b) for a, b in ZONES]
    xc = m.cell_centers
    for sig, row in ((z[1], 'R8'), (z[1]+0.5*z[3], 'R8'), (1e-20*np.ones(1024), 'R8'),
                     (1e20*np.ones(1024), 'R8'), (np.eye(1024)[300], None),
                     (xc/L, None), (1e-13*xc/L, None),
                     (z[1]*(1+1e-11*np.sin(xc)), None)):
        dom, rec = _rec(s, dets, v0, nf.local_white(s, sig), 3.0)
        assert dom == [row], (sig[:3], rec['covariance_class_failed'])
        assert (rec['covariance_class'] == 'local_white') == (row is not None)
    s4 = _system(ZFL1, 4)
    d4 = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    z4 = [zone_means(s4.mesh, a, b) for a, b in ZONES]
    neg = np.array([0.8, 0.0, 0.4, 0.0])
    np.testing.assert_allclose(z4[0]+2/3*z4[3]-1/6*z4[4], neg, rtol=0, atol=1e-15)
    dom, rec = _rec(s4, d4, _void0(s4), nf.local_white(s4, neg), 3.0)
    assert dom == [None] and rec['covariance_class'] is None
    assert _rec(s4, d4, _void0(s4), nf.local_white(s4, z4[0]+z4[3]), 3.0)[1][
        'covariance_class'] == 'local_white'


def _stagnant(n=64):
    med, pre = p1._material('msr_1g_baseline')
    return ns.stagnant_system(slab_1d(L, n), med, pre, verified_band_rad_s=(0.1, 1e3))


def test_g2b7b_explicit_and_stagnant():
    """Gate G2b.7 (b): an explicit covariance -> None and a stagnant system
    -> None (record classes None, nothing raised)."""
    s = _system(ZFL1, 1024)
    dets = _dets(s, ZFL1)
    dom, rec = _rec(s, dets, _void0(s), nf.explicit_covariance(np.eye(1024)), (0.1, 3.0))
    assert dom == [None, None] and rec['covariance_class'] is None
    assert rec['system_class'] == '1g-zero_flux-loop'
    st = _stagnant()
    dets = [ns.Detector(f'w{z}', 'window', x_lo_cm=z-1.0, x_hi_cm=z+1.0) for z in (15, 45, 90)]
    for cov in (nf.local_white(st, 1.0), nf.propagating(st, 1.0, u_p=20.0)):
        dom, rec = _rec(st, dets, _abs(st), cov, (0.1, 3.0))
        assert dom == [None, None] and rec['system_class'] is None


def test_g2b7_c8_ids_and_direct_variants():
    """G2b.7 (b) continued (mutants MR13, MR14, MR20): each C8
    configuration at 64 cells is classed as its own id (the critical
    sigma_a of the loop and the open inlet differ by 1.4e-3, so a wrong
    configuration's value would refuse); directly built systems with the
    sigma_a of the zero-flux loop slab but a 20 s loop, a return fraction
    0.9, or mixed faces -> no class."""
    s64 = {}
    for c in C8:
        s = _system(c, 64)
        s64[c] = s
        det = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0,)*s.G)]
        _, rec = _rec(s, det, _abs(s), nf.local_white(s, 1.0), 0.3)
        assert rec['system_class'] == _id(c) and rec['system_class_failed'] is None, c
        assert rec['row'] is None and rec['n_cells'] == 64
    s = _system(ZFL1, 1024)
    det = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0),
           nf.FaceCurrent('L', 'left')]
    assert _rec(_direct(s), det, _void0(s), nf.propagating(s, 1.0), 0.3)[0] == ['R1']
    for change in (dict(loop_time_s=20.0), dict(return_fraction=0.9),
                   dict(faces=('zero_flux', 'reflecting'))):
        d = _direct(s, **change)
        dom, rec = _rec(d, det, _void0(d), nf.propagating(d, 1.0), 0.3)
        assert dom == [None] and rec['system_class'] is None, change
        assert rec['system_class_failed'], change
    so = _direct(s, loop_time_s=None)
    _, rec = _rec(so, det, _void0(so), nf.propagating(so, 1.0), 0.3)
    assert rec['system_class'] is None and 'zero_flux-open' in rec['system_class_failed']


def test_g2b7c_record_never_raises_on_direct_systems():
    """Gate G2b.7 (c): on P4a-like directly built systems (sigma_a + D B^2,
    nu_sigma_f scaled; 1-G and 2-G) field_csd returns, with
    exact_route_checked False and the P2 flags unchanged; also on a 3-group
    system, and on a directly built 1-G system with sigma_a = 0, where the
    term-class test itself raises inside (void_terms has no absorption
    term): the record says 'not classified' (mutant MR11)."""
    B2 = (math.pi/100.0)**2
    for c in (ZFL1, ('msr_2g_flowing', 'zero_flux', None)):
        s = _system(c, 1024)
        D = np.broadcast_to(np.asarray(s.medium['D'], dtype=float), (s.G,))
        sa = np.asarray(s.medium['sigma_a'], dtype=float)
        nsf = np.asarray(s.medium['nu_sigma_f'], dtype=float)
        d = _direct(s, sigma_a=(sa+D*B2 if s.G > 1 else float(sa+D[0]*B2)),
                    nu_sigma_f=(1.1*nsf if s.G > 1 else 1.1*float(nsf)))
        for cov in (nf.propagating(d, 1.0), nf.local_white(d, 1.0)):
            dom, rec = _rec(d, _dets(d, c), _void0(d), cov, (0.1, 3.0))
            assert dom == [None, None] and rec['system_class'] is None
    s = _system(ZFL1, 256)
    det = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    d0 = _direct(s, sigma_a=0.0)
    for terms in ((ns.Term('fission', ns.uniform(), 0, 'relative', -1.0),),
                  (ns.Term('absorption', ns.uniform(), 0, '1/cm', -1e-3),)):
        dom, rec = _rec(d0, det, terms, nf.local_white(d0, 1.0), (0.3,))
        assert dom == [None] and rec['term_class'] is None
        assert rec['term_class_failed'].startswith('not classified'), rec['term_class_failed']
    med3 = dict(D=[1.5, 1.0, 0.5], v=[1e7, 1e6, 3e5], sigma_a=[1e-3, 5e-3, 1e-2],
                nu_sigma_f=[1e-3, 2e-3, 2e-2], u=20.0, chi_prompt=[1.0, 0.0, 0.0],
                scatter=[[0.0, 0.0, 0.0], [5e-3, 0.0, 0.0], [0.0, 5e-3, 0.0]])
    s3 = ns.NoiseSystem('flowing', slab_1d(L, 64), med3, [], np.ones((3, 64)), (0.1, 1e3),
                        8.0, 1.0)
    det3 = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 1.0, 1.0))]
    for cov in (nf.local_white(s3, 1.0), nf.propagating(s3, 1.0)):
        dom, rec = _rec(s3, det3, nf.void_terms(s3), cov, (0.3,))
        assert dom == [None] and rec['system_class'] is None
        assert rec['detectors_in_class'] is False


# ---------------------------------------------------------------------------
# the owner's narrowing (2026-10-19): R8 fission void, R3-R5 points/intervals
# ---------------------------------------------------------------------------

def test_r8_fission_void_on_zero_flux_slabs_only():
    """Owner decision G2b.3 (2026-10-19): local white at 1024 cells claims
    abs on every C8 configuration and the fission void (void0; on 2-G also
    the default void) only on the four zero-flux slabs, any inlet; also at
    512 and 2048 cells on the 2-G reflecting loop and 2-G zero-flux open
    slabs (mutants MN2, MN3, MN10). Rank 1 is unchanged: R1 claims void0 on
    the reflecting slabs (mutant MN9)."""
    w = (0.1, 30.0)
    for c in C8:
        for n in ((512, 1024, 2048) if c in (('msr_2g_flowing', 'reflecting', 8.0),
                                             ('msr_2g_flowing', 'zero_flux', None)) else (1024,)):
            s = _system(c, n)
            dets = _dets(s, c)
            for kind in _term_kinds(c):
                dom, rec = _rec(s, dets, _terms(s, kind), nf.local_white(s, 1.0), w)
                expect = 'R8' if (kind == 'abs' or c[1] == 'zero_flux') else None
                assert dom == [expect]*2, (c, n, kind)
                assert rec['term_class'] == kind and rec['covariance_class'] == 'local_white'
        if c[1] == 'reflecting':
            s = _system(c, 1024)
            assert _rec(s, _dets(s, c), _void0(s), nf.propagating(s, 1.0), (0.3, 0.8))[0] == \
                ['R1', 'R1'], c


def my_claimed(row, cid, w):
    """The narrowed claim rule rewritten here (card C2 and the owner's
    G2b.5 (a) narrowing): w in [lo (1 - 1e-12), hi (1 + 1e-12)]; for a
    row with failed points of this configuration, a w within 1e-12
    relative of a gated frequency is claimed iff that frequency did not
    fail, and a w between two consecutive gated frequencies iff neither
    failed."""
    lo, hi = next(t[6] for t in TABLE if t[0] == row)
    if not lo*(1-1e-12) <= w <= hi*(1+1e-12):
        return False
    failed = [v for c, v in FAILED_POINTS.get(row, ()) if c == cid]
    if not failed:
        return True
    grid = OMEGA_Q

    def bad(g):
        return any(abs(g-v) <= 1e-12*v for v in failed)
    for g in grid:
        if abs(w-g) <= 1e-12*g:
            return not bad(g)
    i = sum(1 for g in grid if g < w)
    return 0 < i < len(grid) and not bad(grid[i-1]) and not bad(grid[i])


def _narrowing_omegas():
    """Omega_Q, every midpoint, 1e-9 relative inside both neighbours of each
    gated point, one ulp off each gated point, and the literal points of
    the mutant list (4, 7, 12, 13, 17.8 rad/s) and points outside."""
    g = np.array(OMEGA_Q)
    mid = np.sqrt(g[1:]*g[:-1])
    near = np.concatenate([g*(1+1e-9), g*(1-1e-9)])
    ulp = np.concatenate([np.nextafter(g, np.inf), np.nextafter(g, 0)])
    extra = np.array([4.0, 7.0, 12.0, 13.0, 17.8, 0.05, 31.0, 10.5])
    return np.unique(np.concatenate([g, mid, near, ulp, extra]))


def test_r3_r5_failed_points_and_intervals():
    """Owner decision G2b.5 (a) (2026-10-19): for every configuration of
    R3 (abs, u_p = 40), R4 (abs, u_p = 10) and R5 (void0, u_p = 40, ZF4) at
    1024 cells, exact_route_record's pattern on _narrowing_omegas (gated
    points, midpoints, points 1e-9 relative and one ulp off each gated
    point, the literal points of the mutant list) equals my_claimed. Then
    the literal pins through field_csd: R3 on 1g-reflecting-open: 10 None,
    7 and 13 None (both intervals touching 10 dropped), 10^0.75 and
    10^1.25 R3 (the passing neighbours claimed), 0.3 and 20 R3; 10^1.25
    one ulp below R3; 10^0.75 (1 + 1e-9) None; R3 on 2g-zero_flux-loop at
    10 and 12 R3; R2 on 1g-reflecting-loop at 10 R2; R4 on
    1g-reflecting-loop at 10 None, on 2g-reflecting-loop at 7 and 10 R4;
    R5 on 2g-zero_flux-open at 4 R5, at 10, 7 and 13 None (mutants
    MN4-MN7, MN11-MN16)."""
    om = _narrowing_omegas()
    count = 0
    for row, u_p, kind, configs in (('R3', 40.0, 'abs', C8), ('R4', 10.0, 'abs', C8),
                                    ('R5', 40.0, 'void0', ZF4)):
        for c in configs:
            s = _system(c, 1024)
            dets = _dets(s, c)
            terms = _terms(s, kind)
            checked, rec = nf.exact_route_record(s, dets, terms,
                                                 nf.propagating(s, 1.0, u_p=u_p), om)
            expect = np.array([my_claimed(row, _id(c), float(w)) for w in om])
            bad = np.flatnonzero(checked != expect)
            assert bad.size == 0, (row, c, om[bad], checked[bad])
            assert set(rec['domain']) <= {row, None}
            count += int(expect.sum())
    assert count > 0
    pins = (
        ('1g-reflecting-open', 40.0, 'abs', (10.0, 7.0, 13.0, 10**0.75, 10**1.25, 0.3, 20.0,
                                             np.nextafter(10**1.25, 0), 10**0.75*(1+1e-9)),
         [None, None, None, 'R3', 'R3', 'R3', 'R3', 'R3', None]),
        ('2g-zero_flux-loop', 40.0, 'abs', (10.0, 12.0), ['R3', 'R3']),
        ('1g-reflecting-loop', None, 'abs', (10.0, 17.8), ['R2', 'R2']),
        ('1g-reflecting-loop', 10.0, 'abs', (10.0, 7.0, 0.3), [None, None, 'R4']),
        ('2g-reflecting-loop', 10.0, 'abs', (7.0, 10.0), ['R4', 'R4']),
        ('2g-zero_flux-open', 40.0, 'void0', (4.0, 10.0, 7.0, 13.0, 25.0),
         ['R5', None, None, None, 'R5']),
    )
    by_id = {_id(c): c for c in C8}
    for cid, u_p, kind, w, expect in pins:
        c = by_id[cid]
        s = _system(c, 1024)
        dom, _ = _rec(s, _dets(s, c), _terms(s, kind), nf.propagating(s, 1.0, u_p=u_p), w)
        assert dom == expect, (cid, u_p, kind, w, dom)


# ===========================================================================
# G2b.8 refusals of exact_local_white_csd
# ===========================================================================

def test_g2b8_refusals(monkeypatch):
    """Gate G2b.8: ValueError for a stagnant system, a covariance that is
    not local white (propagating, explicit) or is on another mesh, a point
    detector, a non-uniform term shape, mixed units, nodes or x_nodes not a
    positive integer (0, -1, 2.0, True, numpy True), piece_cm not finite
    and positive (0, -1, inf, nan, True), omega not finite and positive (0,
    -1, inf, nan); and a reference refusal (point_source_response
    monkeypatched to refuse past x0 = 50 cm) raised again naming x0 and
    omega. Added: a face current on a reflecting face, a window outside
    the slab."""
    s = _system(ZFL1, 16)
    det = [ns.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    cov = nf.local_white(s, 1.0)
    ab = _abs(s)

    def call(sys_=s, dets=det, terms=ab, cv=cov, omega=(0.3,), **kw):
        return nf.exact_local_white_csd(sys_, dets, terms, cv, omega, **kw)
    st = _stagnant(16)
    with pytest.raises(ValueError, match='flowing'):
        call(sys_=st, cv=nf.local_white(st, 1.0), terms=_abs(st))
    for cv in (nf.propagating(s, 1.0), nf.explicit_covariance(np.eye(16))):
        with pytest.raises(ValueError, match='local_white'):
            call(cv=cv)
    with pytest.raises(ValueError, match='mesh'):
        call(cv=nf.local_white(_system(ZFL1, 32), 1.0))
    with pytest.raises(ValueError, match='point'):
        call(dets=[ns.Detector('p', 'point', x_cm=30.0)])
    with pytest.raises(ValueError, match='shape'):
        call(terms=(ns.Term('absorption', ns.window(10.0, 20.0), 0, 'relative', -1.0),))
    with pytest.raises(ValueError, match='unit'):
        call(terms=(ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0),
                    ns.Term('fission', ns.uniform(), 0, '1/cm', -1e-3)))
    for key in ('nodes', 'x_nodes'):
        for bad in (0, -1, 2.0, True, np.True_):
            with pytest.raises(ValueError, match=key):
                call(**{key: bad})
    for bad in (0.0, -1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match='piece_cm'):
            call(piece_cm=bad)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            call(omega=(0.3, bad))
    sr = _system(('msr_1g_flowing', 'reflecting', 8.0), 16)
    with pytest.raises(ValueError, match='zero_flux'):
        call(sys_=sr, dets=[nf.FaceCurrent('L', 'left')], cv=nf.local_white(sr, 1.0),
             terms=_abs(sr))
    with pytest.raises(ValueError, match='window'):
        call(dets=[ns.Detector('w', 'window', x_lo_cm=90.0, x_hi_cm=101.0)])
    real = flowing.point_source_response

    def refusing(*args, **kw):
        if args[6] > 50.0:
            raise ValueError('synthetic refusal')
        return real(*args, **kw)
    monkeypatch.setattr(flowing, 'point_source_response', refusing)
    with pytest.raises(ValueError, match=r'x0 = 5\d\.\d+ cm') as exc:
        call(omega=(3.0,), nodes=2, piece_cm=10.0)
    assert 'omega = 3.0' in str(exc.value) and 'synthetic refusal' in str(exc.value)


# ===========================================================================
# G2b.2 the exact local-white route
# ===========================================================================

def cf_system(n=256, D=1.0):
    """The 1-G medium of msr_1g_flowing with diffusion coefficient D,
    without precursor families, zero flux on both faces, open inlet, sigma_a
    = nu_sigma_f - D (pi/L)^2 supplied (critical; phi0 = A sin(pi x/L))."""
    med, _ = p1._material('msr_1g_flowing')
    med = dict(med, D=D)
    sa = med['nu_sigma_f']-D*(math.pi/L)**2
    return ns.flowing_system(slab_1d(L, n), med, [], None, 1.0, verified_band_rad_s=(0.1, 1e3),
                             sigma_a=sa, left='zero_flux', right='zero_flux', name=f'cf-D{D:g}')


def _sin_int(B, p, q):
    """int_p^q sin(B x) dx = 2 sin(B (p + q)/2) sin(B (q - p)/2)/B."""
    return 2.0*np.sin(B*(p+q)/2)*np.sin(B*(q-p)/2)/B


def _sinL_int(B, p, q):
    """int_p^q sin(B (L - x)) dx = 2 sin(B (L - (p + q)/2)) sin(B (q - p)/2)/B."""
    return 2.0*np.sin(B*(L-(p+q)/2))*np.sin(B*(q-p)/2)/B


def _interval(det):
    return (0.0, L) if det.kind == 'uniform' else (float(det.x_lo_cm), float(det.x_hi_cm))


def cf_detector_green(s, det, x0, omega):
    """The exact detector functional of the msrnoise response to a unit
    point source at x0 (delta(x - x0)) on the cf_system slab: phi(x) =
    sin(B x<) sin(B (L - x>))/(D B sin(B L)), B^2 = (nu_sigma_f - sigma_a -
    i omega/v)/D (-D phi'' + (i omega/v + sigma_a - nu_sigma_f) phi =
    delta; [D phi'] = -1 at x0). Window or uniform: (1/(b - a)) int_a^b
    phi dx in closed form (split at x0); face current J(0) = sin(B (L -
    x0))/sin(B L) (left), -J(L) = sin(B x0)/sin(B L) (right), J = +D phi'."""
    med = s.medium
    D, v, nsf = float(med['D']), float(med['v']), float(med['nu_sigma_f'])
    sa = float(np.asarray(med['sigma_a']).ravel()[0])
    B = np.sqrt(complex((nsf-sa-1j*omega/v)/D))
    x0 = np.asarray(x0, dtype=float)
    sBL = np.sin(B*L)
    if isinstance(det, nf.FaceCurrent):
        return (np.sin(B*(L-x0)) if det.face == 'left' else np.sin(B*x0))/sBL
    a, b = _interval(det)
    left, right = x0 <= a, x0 >= b
    mid = ~(left | right)
    out = np.empty(x0.shape, dtype=complex)
    out[left] = np.sin(B*x0[left])*_sinL_int(B, a, b)
    out[right] = np.sin(B*(L-x0[right]))*_sin_int(B, a, b)
    xm = x0[mid]
    out[mid] = np.sin(B*(L-xm))*_sin_int(B, a, xm)+np.sin(B*xm)*_sinL_int(B, xm, b)
    return out/(D*B*sBL*(b-a))


def cf_phi0(s, x):
    """phi0 = A sin(pi x/L), A = pi/(2 L nu_sigma_f) (unit production)."""
    nsf = float(s.medium['nu_sigma_f'])
    return math.pi/(2*L*nsf)*np.sin(math.pi*np.asarray(x, dtype=float)/L)


def cf_y0(s, det):
    """The exact steady detector value: window (A/(b - a)) int_a^b sin(pi
    x/L) dx; face current D A pi/L on either face."""
    nsf, D = float(s.medium['nu_sigma_f']), float(s.medium['D'])
    A = math.pi/(2*L*nsf)
    if isinstance(det, nf.FaceCurrent):
        return D*A*math.pi/L
    a, b = _interval(det)
    return float(np.real(A*_sin_int(math.pi/L, a, b)/(b-a)))


def _my_weights(groups, G):
    if isinstance(groups, (int, np.integer)):
        w = np.zeros(G)
        w[int(groups)] = 1.0
        return w
    return np.asarray(groups, dtype=float)


def my_elec(det, omega):
    """E(omega) = gain exp(-i omega delay)/(1 + i omega tau); 1 without."""
    el = det.electronics
    if el is None:
        return 1.0+0j
    return el.get('gain', 1.0)*np.exp(-1j*omega*el.get('delay_s', 0.0)) \
        / (1.0+1j*omega*el.get('time_constant_s', 0.0))


def cf_strength(s, terms, x0):
    """Point strength per unit amplitude at x0 (1-G, no precursors):
    absorption -delta phi0(x0) (delta = coefficient x weight x sigma_a,
    relative, or x 1, 1/cm); fission +delta phi0(x0); source coefficient x
    weight."""
    sa = float(np.asarray(s.medium['sigma_a']).ravel()[0])
    nsf = float(s.medium['nu_sigma_f'])
    out = np.zeros(np.shape(x0))
    for t in terms:
        w = float(_my_weights(t.groups, 1)[0])
        if t.kind == 'source':
            out = out+t.coefficient*w
            continue
        x = sa if t.kind == 'absorption' else nsf
        delta = t.coefficient*w*(x if t.unit == ns.RELATIVE else 1.0)
        out = out+(-1.0 if t.kind == 'absorption' else 1.0)*delta*cf_phi0(s, x0)
    return out


def cf_responses(s, dets, terms, x0, omega):
    """Y (Q, D): the closed-form detector responses to the term set's point
    forcing at the points x0 (own: over cf_y0; electronics my_elec)."""
    st = cf_strength(s, terms, x0)
    Y = np.empty((np.size(x0), len(dets)), dtype=complex)
    for j, d in enumerate(dets):
        y = st*cf_detector_green(s, d, x0, omega)
        if d.normalization == 'own':
            y = y/cf_y0(s, d)
        Y[:, j] = y*my_elec(d, omega)
    return Y


def my_x0_rule(s, dets, sigma2, nodes, piece):
    """(x0, weights v_q sigma^2(x_q), cells): breakpoints 0, L, the ends of
    every window detector and every cell edge where sigma^2 changes; each
    interval cut into ceil(len/piece) equal pieces; `nodes` Gauss-Legendre
    nodes per piece; sigma^2 of the cell holding the interval; zero-sigma^2
    intervals skipped (card C1, rebuilt here)."""
    m = s.mesh
    e = _edges(m)
    sigma2 = np.asarray(sigma2, dtype=float)
    bp = {0.0, L}
    for d in dets:
        if isinstance(d, ns.Detector) and d.kind == 'window':
            bp.update((float(d.x_lo_cm), float(d.x_hi_cm)))
    for k in range(m.n_cells-1):
        if sigma2[k] != sigma2[k+1]:
            bp.add(float(e[k+1]))
    bp = np.array(sorted(bp))
    t, v = leggauss(nodes)
    xs, ws, cs = [], [], []
    for a, b in zip(bp[:-1], bp[1:]):
        k = int(np.searchsorted(e, 0.5*(a+b), side='right'))-1
        if sigma2[k] == 0:
            continue
        cnt = max(1, math.ceil((b-a)/piece-1e-9))
        pe = a+(b-a)*np.arange(cnt+1)/cnt
        for lo, hi in zip(pe[:-1], pe[1:]):
            xs.append(0.5*(hi-lo)*t+0.5*(hi+lo))
            ws.append(0.5*(hi-lo)*v*sigma2[k])
            cs.append(np.full(nodes, k))
    return np.concatenate(xs), np.concatenate(ws), np.concatenate(cs)


def cf_csd(s, dets, terms, sigma2, omega, nodes=20, piece=1.0):
    """S_y (D, D) = int sigma^2 Y Y^H dx0 of the closed form on my_x0_rule
    (20 nodes per piece of at most 1 cm by default)."""
    x0, wq, _ = my_x0_rule(s, dets, sigma2, nodes, piece)
    Y = cf_responses(s, dets, terms, x0, omega)
    return np.einsum('q,qd,qe->de', wq, Y, Y.conj())


def _cf_terms(s, kind):
    return _abs(s) if kind == 'abs' else (ns.Term('source', ns.uniform(), 0, 'n/(cm^3 s)', 1.0),)


def _cf_dets(electronics=False):
    dets = p1.d1d(1, True)
    if electronics:
        el = {'gain': 1.5, 'time_constant_s': 0.02, 'delay_s': 0.05}
        dets += [ns.Detector('w45e', 'window', x_lo_cm=44.0, x_hi_cm=46.0, electronics=el),
                 nf.FaceCurrent('Le', 'left', normalization='own', electronics=el)]
    return dets


def _cf_check(s, dets, kind, sig, omegas, record_property, tag):
    """The route against the closed form: e_pair(route, closed form on my x0
    rule) <= 1e-9 per omega; at the route's own nodes the responses within
    1e-10 (near the 1/omega pole the route's last digits are conditioned:
    measured at most 4e-12); y0 the exact steady functionals within 1e-12;
    x0 and weights my rebuilt rule within 1e-13 cm (bitwise in the probe)."""
    terms = _cf_terms(s, kind)
    ex = nf.exact_local_white_csd(s, dets, terms, nf.local_white(s, sig), omegas)
    x0, wq, _ = my_x0_rule(s, dets, sig, 8, 2.0)
    assert x0.shape == ex['x0'].shape
    np.testing.assert_allclose(ex['x0'], x0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(ex['weights'], wq, rtol=1e-13, atol=0)
    y0 = np.array([cf_y0(s, d) for d in dets])
    assert np.abs(ex['y0']-y0).max() <= 1e-12*np.abs(y0).max()
    worst = 0.0
    for i, w in enumerate(omegas):
        R = cf_csd(s, dets, terms, sig, w)
        e = e_pair(ex['S_y'][i], R)
        Yc = cf_responses(s, dets, terms, ex['x0'], w)
        ey = float(np.abs(Yc-ex['responses'][i]).max()/np.abs(Yc).max())
        assert e <= 1e-9, (tag, kind, w, e)
        assert ey <= 1e-10, (tag, kind, w, ey)
        worst = max(worst, e)
    record_property(f'{tag}_{kind}_e_pair_max', worst)
    return ex


def test_g2b2a_closed_form(record_property):
    """Gate G2b.2 (a): the 1-G medium of msr_1g_flowing without precursor
    families, zero flux on both faces, open inlet, sigma_a = nu_sigma_f - D
    (pi/100)^2 supplied, 256 cells; D_1D; sigma^2 = 1 (and the zone [20, 40] cm, opt-in);
    terms abs and a source term; omega 0.1 and 30 rad/s (and 3, opt-in):
    exact_local_white_csd against the closed form of cf_detector_green on
    my own x0 rule (20 nodes per piece of at most 1 cm), e_pair <= 1e-9
    (_cf_check). Measured (owl, native): at most 1.7e-14; the responses at
    the route's nodes at most 4e-12 (0.1 rad/s) and 1e-13 elsewhere. (The
    uniform detector's functional is checked in test_g2b2c, where it is
    cheap: its 600 points per solve would make this test 5x slower.)"""
    s = cf_system(256, 1.0)
    dets = _cf_dets()
    omegas = (0.1, 3.0, 30.0) if FULL else (0.1, 30.0)
    sigs = [('one', np.ones(256))]
    if FULL:
        sigs.append(('z20_40', zone_means(s.mesh, 20.0, 40.0)))
    for tag, sig in sigs:
        for kind in ('abs', 'src'):
            _cf_check(s, dets, kind, sig, omegas, record_property, tag)


def test_g2b2a_closed_form_at_d_not_1(record_property):
    """G2b.2 (a) at D = 1.7 cm (the AGENTS.md rule: a dropped factor D is
    invisible at D = 1), sigma^2 = 0.5 x the cell means of the zone [20, 40]
    cm (fractional at its two edge cells, so the weights carry sigma^2), with
    a window and an own face current behind electronics (E applied, not its
    conjugate), abs and the source term at 0.1 and 30 rad/s: as
    test_g2b2a_closed_form, e_pair <= 1e-9."""
    s = cf_system(256, 1.7)
    dets = _cf_dets(electronics=True)
    sig = 0.5*zone_means(s.mesh, 20.0, 40.0)
    assert set(np.round(sig, 12)) == {0.0, 0.5, 0.4, 0.2}
    for kind in ('abs', 'src'):
        ex = _cf_check(s, dets, kind, sig, (0.1, 30.0), record_property, 'D1.7')
        assert ex['weights'].sum() == pytest.approx(float((sig*s.mesh.cell_widths).sum()),
                                                    rel=1e-13)


def cf_point_green(s, x, x0, omega):
    """phi(x) (complex, x an array) of the msrnoise response to delta(x -
    x0) on the cf_system slab: sin(B x<) sin(B (L - x>))/(D B sin(B L)),
    the integrand of cf_detector_green."""
    med = s.medium
    D, v, nsf = float(med['D']), float(med['v']), float(med['nu_sigma_f'])
    sa = float(np.asarray(med['sigma_a']).ravel()[0])
    B = np.sqrt(complex((nsf-sa-1j*omega/v)/D))
    x = np.asarray(x, dtype=float)
    lo, hi = np.minimum(x, x0), np.maximum(x, x0)
    return np.sin(B*lo)*np.sin(B*(L-hi))/(D*B*np.sin(B*L))


def test_g2b2a_functional_piece_rule(record_property):
    """G2b.2 (a), the functional quadrature of card C1 (verifier mutant V5,
    REV-110fafd-03: the functionals ignore piece_cm; equivalent on D_1D's
    2-cm windows at the default x_nodes = 12, where either rule is exact to
    roundoff): x_nodes Gauss-Legendre nodes on each of the equal pieces of
    at most piece_cm of the detector interval, the interval cut at x0
    (_my_quad). On cf_system at D = 1.7 cm (64 cells), abs, sigma^2 = 1,
    3 rad/s, nodes 2, with a uniform detector (absolute and own) and the
    window [25, 47] cm, at (x_nodes, piece_cm) = (1, 10) and (3, 7): y0
    equals my rule applied to cf_phi0 within 1e-12 of max|y0| and the
    responses at every node my rule applied to cf_point_green (own over my
    y0) within 1e-10 (measured on owl 6e-16 and 5e-14). At (1, 10) my rule
    misses the exact functional (cf_responses) by more than 1e-3 (measured
    3.4e-3), so a route on another piece rule fails."""
    s = cf_system(64, 1.7)
    dets = [ns.Detector('u', 'uniform'), ns.Detector('uo', 'uniform', normalization='own'),
            ns.Detector('w', 'window', x_lo_cm=25.0, x_hi_cm=47.0)]
    terms = _abs(s)
    w = 3.0
    worst = 0.0
    for xn, pc in ((1, 10.0), (3, 7.0)):
        ex = nf.exact_local_white_csd(s, dets, terms, nf.local_white(s, 1.0), (w,), nodes=2,
                                      piece_cm=pc, x_nodes=xn)
        assert ex['x_nodes'] == xn and ex['piece_cm'] == pc
        x0 = my_x0_rule(s, dets, np.ones(64), 2, pc)[0]
        np.testing.assert_allclose(ex['x0'], x0, rtol=0, atol=1e-13)
        y0 = np.empty(len(dets))
        for j, d in enumerate(dets):
            x, q = _my_quad(*_interval(d), None, nodes=xn, piece=pc)
            y0[j] = float(cf_phi0(s, x)@q)
        assert np.abs(ex['y0']-y0).max() <= 1e-12*np.abs(y0).max(), (xn, ex['y0'], y0)
        st = cf_strength(s, terms, x0)
        Y = np.empty((x0.size, len(dets)), dtype=complex)
        for j, d in enumerate(dets):
            for k, xk in enumerate(x0):
                x, q = _my_quad(*_interval(d), float(xk), nodes=xn, piece=pc)
                Y[k, j] = st[k]*(cf_point_green(s, x, float(xk), w)@q)
            if d.normalization == 'own':
                Y[:, j] /= y0[j]
        e = float(np.abs(ex['responses'][0]-Y).max()/np.abs(Y).max())
        assert e <= 1e-10, (xn, pc, e)
        worst = max(worst, e)
        if xn == 1:
            Yc = cf_responses(s, dets[:1], terms, x0, w)
            assert float(np.abs(Yc-Y[:, :1]).max()/np.abs(Yc).max()) > 1e-3
    record_property('piece_rule_e_max', worst)


def my_steady(s, root_bracket=None):
    """(medium at the system's sigma_a, x -> (phi0 (G, nx), J0 (G, nx))):
    the exact critical state of the system (static_reference_cell_averages
    at its sigma_a, point values by state_at_points, real parts)."""
    sa = s.group_values('sigma_a')
    st = flowing.static_reference_cell_averages(
        s.medium, s.precursors, L, s.loop_time_s, s.return_fraction, s.mesh,
        sigma_a=(float(sa[0]) if s.G == 1 else sa), root_bracket=root_bracket,
        left=s.faces[0], right=s.faces[1])
    med = dict(s.medium, sigma_a=st['sigma_a'])

    def at(x):
        r = flowing.state_at_points(med, s.precursors, L, st['coefficient'], x)
        return (np.real(np.atleast_2d(np.asarray(r['phi']))),
                np.real(np.atleast_2d(np.asarray(r['J']))))
    return med, at


def my_strengths(s, terms, phi0x):
    """(s_n (G,), s_c (C,)) at a point of steady flux phi0x (G,), written
    here: absorption -delta_g phi0_g; fission chi_p,g sum_h (1 - sum_i
    beta_ih) delta_h phi0_h in g and sum_h beta_ih delta_h phi0_h on family
    i; source coefficient w_g; removal (g <- h) -delta phi0_h in h, +delta
    phi0_h in g (delta = coefficient x scatter[g, h], relative)."""
    G, C = s.G, s.C
    med = s.medium
    sa = np.broadcast_to(np.asarray(med['sigma_a'], dtype=float), (G,))
    nsf = np.broadcast_to(np.asarray(med['nu_sigma_f'], dtype=float), (G,))
    chi = np.asarray(med.get('chi_prompt', [1.0]), dtype=float)
    beta = np.array([np.broadcast_to(np.asarray(p['beta'], dtype=float), (G,))
                     for p in s.precursors]).reshape(C, G)
    sn, sc = np.zeros(G), np.zeros(C)
    for t in terms:
        if isinstance(t, nf.RemovalTerm):
            g, h = t.to_group, t.from_group
            d = t.coefficient*(np.asarray(med['scatter'], dtype=float)[g, h]
                               if t.unit == ns.RELATIVE else 1.0)
            sn[h] -= d*phi0x[h]
            sn[g] += d*phi0x[h]
            continue
        w = _my_weights(t.groups, G)
        if t.kind == 'source':
            sn += t.coefficient*w
            continue
        x = sa if t.kind == 'absorption' else nsf
        delta = t.coefficient*w*(x if t.unit == ns.RELATIVE else 1.0)
        if t.kind == 'absorption':
            sn -= delta*phi0x
        else:
            pert = delta*phi0x
            sn += chi*float(np.sum((1.0-beta.sum(axis=0))*pert))
            sc += beta@pert
    return sn, sc


def _my_quad(a, b, x0, nodes=20, piece=1.0):
    """Gauss-Legendre points and weights/(b - a) on [a, b], cut at x0
    inside, pieces of at most 1 cm, 20 nodes each."""
    cuts = [a, x0, b] if x0 is not None and a < x0 < b else [a, b]
    t, v = leggauss(nodes)
    xs, ws = [], []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        cnt = max(1, math.ceil((hi-lo)/piece-1e-9))
        pe = lo+(hi-lo)*np.arange(cnt+1)/cnt
        for p, q in zip(pe[:-1], pe[1:]):
            xs.append(0.5*(q-p)*t+0.5*(q+p))
            ws.append(0.5*(q-p)*v)
    return np.concatenate(xs), np.concatenate(ws)/(b-a)


def my_functionals(s, dets, field, x0):
    """(D,) the exact functionals of a state given by field(x) -> (phi, J)
    ((G, nx) each): window/uniform (1/(b - a)) int sum_g w_g phi_g by
    _my_quad (cut at x0); face current sum_g w_g J_out,g, J_out = J(0)
    (left), -J(L) (right)."""
    out = np.empty(len(dets), dtype=complex)
    for j, d in enumerate(dets):
        w = _my_weights(d.group_weights(s.G), s.G)
        if isinstance(d, nf.FaceCurrent):
            phi, J = field(np.array([0.0 if d.face == 'left' else L]))
            out[j] = w@(J[:, 0] if d.face == 'left' else -J[:, 0])
        else:
            a, b = _interval(d)
            x, q = _my_quad(a, b, x0)
            phi, _ = field(x)
            out[j] = w@(phi@q)
    return out


def my_point_response(s, dets, terms, med, steady, x0, omega, y0):
    """Y (D,) at x0: my strengths, one point_source_response call per
    nonzero source (group or family), my functionals, own over y0, my_elec."""
    phi0x = steady(np.array([x0]))[0][:, 0]
    sn, sc = my_strengths(s, terms, phi0x)
    srcs = [(dict(group=g), sn[g]) for g in range(s.G) if sn[g] != 0] + \
           [(dict(family=i), sc[i]) for i in range(s.C) if sc[i] != 0]

    def field(x):
        phi = np.zeros((s.G, x.size), dtype=complex)
        J = np.zeros_like(phi)
        for kw, a in srcs:
            r = flowing.point_source_response(med, s.precursors, L, s.loop_time_s,
                                              s.return_fraction, x, x0, omega,
                                              left=s.faces[0], right=s.faces[1], **kw)
            phi += a*np.atleast_2d(r['phi'])
            J += a*np.atleast_2d(r['J'])
        return phi, J
    y = my_functionals(s, dets, field, x0)
    for j, d in enumerate(dets):
        if d.normalization == 'own':
            y[j] /= y0[j]
        y[j] *= my_elec(d, omega)
    return y, len(srcs)


def check_route_spots(s, dets, terms, sig, ex, omegas, spots, root_bracket=None,
                      nodes=8, piece=2.0):
    """G2b.2 (c): the route's x0 and weights are my rebuilt rule (within
    1e-11 cm and 1e-12 relative: a zone edge on a 500-cell mesh is a cell
    edge whose double differs by up to 3e-13 cm between the mesh's centre +
    width/2 and my cumulative sum), they sum
    to int sigma^2 dx within 1e-13; y0 is my exact functional of my steady
    state within 1e-9 of max|y0| (the single-shooting point values of a 2-G
    steady state carry roundoff growing like exp(rate x), so two node sets
    differ by up to 1.5e-11 at x = 90 cm, 2-G zero flux; the FV y0 differs
    by O(dx^2), 1e-5); at the nodes `spots` my own point_source_response
    calls and strengths, own over the route's y0, reproduce `responses`
    within 1e-12 per node; S_y = sum_q v_q Y_q Y_q^H from the responses
    within 1e-13; point_solves and sigma_a are the system's."""
    x0, wq, _ = my_x0_rule(s, dets, sig, nodes, piece)
    np.testing.assert_allclose(ex['x0'], x0, rtol=0, atol=1e-11)
    np.testing.assert_allclose(ex['weights'], wq, rtol=1e-12, atol=0)
    tot = float((np.asarray(sig)*s.mesh.cell_widths).sum())
    assert abs(ex['weights'].sum()-tot) <= 1e-13*tot
    assert ex['sigma_a'] == s.group_values('sigma_a').tolist()
    med, steady = my_steady(s, root_bracket)
    y0 = np.real(my_functionals(s, dets, steady, None))
    assert np.abs(ex['y0']-y0).max() <= 1e-9*np.abs(y0).max()
    worst = 0.0
    for i, w in enumerate(omegas):
        S = np.einsum('q,qd,qe->de', ex['weights'], ex['responses'][i],
                      ex['responses'][i].conj())
        assert e_mat(ex['S_y'][i], S) <= 1e-13
        for q in spots:
            y, _ = my_point_response(s, dets, terms, med, steady, float(ex['x0'][q]), w,
                                     ex['y0'])
            e = float(np.abs(y-ex['responses'][i, q]).max()/np.abs(y).max())
            assert e <= 1e-12, (i, q, e)
            worst = max(worst, e)
    count = 0
    for q in range(ex['x0'].size):
        phi0x = steady(np.array([ex['x0'][q]]))[0][:, 0]
        sn, sc = my_strengths(s, terms, phi0x)
        count += int(np.count_nonzero(sn)+np.count_nonzero(sc))
    assert ex['point_solves'] == count*len(omegas)
    return worst


def test_g2b2c_spot_recomputation(record_property):
    """Gate G2b.2 (c) on two cases (check_route_spots): (1) the 1-G zero-
    flux loop slab at 512 cells with sigma_a = the scan root x (1 + 1e-6)
    supplied (the route must use the system's sigma_a, not the scan's),
    sigma^2 = the cell means of 1[20, 40] + 0.5 x 1[60, 80] cm (fractional
    edge cells), void0, D_1D with an absolute uniform detector (its 1/L)
    and an electronics window, nodes 3 per piece of at most 10 cm, 0.1 and
    3 rad/s, six nodes: the first, the last and one in each of the four
    fractional edge cells; (2) the 2-G zero-flux open slab at 256
    cells with the default void (removal included), sigma^2 = 1, the root
    bracket passed through, nodes 2 per 10 cm, 0.3 rad/s, three nodes."""
    med, pre = p1._material('msr_1g_flowing')
    sa = float(p1._critical(*ZFL1)[0])
    m = slab_1d(L, 512)
    s = ns.flowing_system(m, med, pre, 8.0, 1.0, verified_band_rad_s=(0.1, 1e3),
                          sigma_a=sa*(1+1e-6), left='zero_flux', right='zero_flux')
    assert float(s.medium['sigma_a']) == sa*(1+1e-6)
    el = {'gain': 0.7, 'time_constant_s': 0.1, 'delay_s': 0.3}
    dets = _dets(s, ZFL1)+[ns.Detector('u', 'uniform'),
                           ns.Detector('w45e', 'window', x_lo_cm=44.0, x_hi_cm=46.0,
                                       electronics=el)]
    sig = zone_means(m, 20.0, 40.0)+0.5*zone_means(m, 60.0, 80.0)
    terms = _void0(s)
    ex = nf.exact_local_white_csd(s, dets, terms, nf.local_white(s, sig), (0.1, 3.0),
                                  nodes=3, piece_cm=10.0)
    assert ex['root_bracket'] is None and ex['nodes'] == 3 and ex['piece_cm'] == 10.0
    _, _, cells = my_x0_rule(s, dets, sig, 3, 10.0)
    frac = [k for k in np.unique(cells) if sig[k] not in (1.0, 0.5)]
    assert len(frac) == 4
    spots = sorted({0, ex['x0'].size-1} | {int(np.flatnonzero(cells == k)[1]) for k in frac})
    assert len(spots) == 6
    w1 = check_route_spots(s, dets, terms, sig, ex, (0.1, 3.0), spots, nodes=3, piece=10.0)
    c2 = ('msr_2g_flowing', 'zero_flux', None)
    s2 = _system(c2, 256)
    br = p1._critical(*c2)[1]
    d2 = _dets(s2, c2)+[nf.FaceCurrent('Re', 'right', groups=(0.0, 1.0), electronics=el)]
    t2 = nf.void_terms(s2)
    assert any(isinstance(t, nf.RemovalTerm) for t in t2)
    ex2 = nf.exact_local_white_csd(s2, d2, t2, nf.local_white(s2, 1.0), (0.3,),
                                   nodes=2, piece_cm=10.0, root_bracket=br)
    assert ex2['root_bracket'] == list(br)
    q = ex2['x0'].size
    w2 = check_route_spots(s2, d2, t2, np.ones(256), ex2, (0.3,), (0, q//2, q-1),
                           root_bracket=br, nodes=2, piece=10.0)
    record_property('spot_e_max', max(w1, w2))


def test_g2b2c_unequal_group_betas(record_property):
    """G2b.2 (c) on a medium whose groups have unequal delayed fractions
    (verifier mutant V4, REV-110fafd-01: prompt fission born with the
    receiving group's beta, chi_p,g (1 - beta_g) sum_h delta_h phi0_h,
    against the AGENTS.md rule, the fissioning group's beta_h; every C8
    medium has equal group betas): msr_2g_flowing with the precursor beta
    (6.4e-3, 2.0e-3) and chi_prompt (0.9, 0.1) (prompt neutrons born in
    both groups), zero flux on both faces, 8 s loop, critical by the
    default scan, 128 cells; sigma^2 = 1, void0 (fission in both groups);
    windows (1, 1) absolute and (1, 0) own, face currents (1, 0) and own
    (0, 1) behind electronics; nodes 2 per 10 cm, 0.3 rad/s, three nodes
    (check_route_spots with my_strengths). The case is sensitive: at those
    nodes the receiving-group rule moves the prompt source by more than
    1e-3 of max|s_n| (measured 4.8e-3)."""
    beta, chi = [6.4e-3, 2.0e-3], [0.9, 0.1]
    med, pre = p1._material('msr_2g_flowing')
    s = ns.flowing_system(slab_1d(L, 128), dict(med, chi_prompt=chi), [dict(pre[0], beta=beta)],
                          8.0, 1.0, verified_band_rad_s=(0.1, 1e3), left='zero_flux',
                          right='zero_flux', name='unequal-beta')
    assert list(s.precursors[0]['beta']) == beta
    el = {'gain': 0.7, 'time_constant_s': 0.1, 'delay_s': 0.3}
    dets = [ns.Detector('w30', 'window', x_lo_cm=29.0, x_hi_cm=31.0, groups=(1.0, 1.0)),
            ns.Detector('w60o', 'window', x_lo_cm=59.0, x_hi_cm=61.0, groups=(1.0, 0.0),
                        normalization='own'),
            nf.FaceCurrent('L', 'left', groups=(1.0, 0.0)),
            nf.FaceCurrent('Ro', 'right', groups=(0.0, 1.0), normalization='own',
                           electronics=el)]
    terms = _void0(s)
    ex = nf.exact_local_white_csd(s, dets, terms, nf.local_white(s, 1.0), (0.3,), nodes=2,
                                  piece_cm=10.0)
    q = ex['x0'].size
    spots = (0, q//2, q-1)
    worst = check_route_spots(s, dets, terms, np.ones(128), ex, (0.3,), spots, nodes=2,
                              piece=10.0)
    _, steady = my_steady(s)
    b, c = np.array(beta), np.array(chi)
    for k in spots:
        phi0x = steady(np.array([ex['x0'][k]]))[0][:, 0]
        sn, _ = my_strengths(s, terms, phi0x)
        pert = -s.group_values('nu_sigma_f')*phi0x
        moved = c*(float((b*pert).sum())-b*float(pert.sum()))
        assert np.abs(moved).max() > 1e-3*np.abs(sn).max(), (k, moved, sn)
    record_property('unequal_beta_spot_e', worst)


# ===========================================================================
# G2b.3 local white against the exact route
# ===========================================================================

OMEGA_LW = tuple(sorted(set(OMEGA_PP) | {0.5, 5.0}))     # Omega_P+ and two between


def _lw_gated(c, kind):
    """R8 after the owner's narrowing: abs on C8, the fission void on ZF4."""
    return kind == 'abs' or c[1] == 'zero_flux'


def test_g2b3_local_white_default(record_property):
    """Gate G2b.3, the default-suite case: the 1-G zero-flux loop slab at
    512 cells, D_1D, abs and void0, sigma^2 = 1, 0.1 and 3 rad/s:
    e_pair(field_csd, exact_local_white_csd) <= 2e-2, and the record claims
    R8; with G2b.2 (c) at three nodes on the void0 route. Measured (owl,
    native): abs at most 1.76e-3, void0 at most 1.79e-3."""
    s = _system(ZFL1, 512)
    dets = _dets(s, ZFL1)
    br = p1._critical(*ZFL1)[1]
    cov = nf.local_white(s, 1.0)
    w = (0.1, 3.0)
    for kind in ('abs', 'void0'):
        terms = _terms(s, kind)
        ex = nf.exact_local_white_csd(s, dets, terms, cov, w, root_bracket=br)
        fv = nf.field_csd(s, dets, terms, cov, w)
        assert fv['exact_route_verification']['domain'] == ['R8', 'R8']
        e = [e_pair(fv['S_y'][i], ex['S_y'][i]) for i in range(2)]
        record_property(f'{kind}_e_pair', e)
        record_property(f'{kind}_e_mat', [e_mat(fv['S_y'][i], ex['S_y'][i]) for i in range(2)])
        assert max(e) <= 2e-2, (kind, e)
        if kind == 'void0':
            q = ex['x0'].size
            check_route_spots(s, dets, terms, np.ones(512), ex, w, (0, q//2, q-1),
                              root_bracket=br)


def _zone_indicator(m, j):
    """The exact indicator of [20 j, 20 (j + 1)] cm on a mesh whose cell
    edges hold 20 j (cells with centres inside)."""
    a, b = ZONES[j]
    return ((m.cell_centers > a) & (m.cell_centers < b)).astype(float)


@functools.lru_cache(maxsize=None)
def _lw_route(c, kind, j, fine=False):
    """exact_local_white_csd for zone j on the 500-cell mesh (cell edges at
    multiples of 0.2 cm hold every 20 j cm), the configuration's root
    bracket; the default rule on OMEGA_LW, the fine rule (12 nodes per 1
    cm, x_nodes 16) at 0.1 and 30 rad/s."""
    s = _system(c, 500)
    sig = _zone_indicator(s.mesh, j)
    kw = dict(nodes=12, piece_cm=1.0, x_nodes=16) if fine else {}
    om = (0.1, 30.0) if fine else OMEGA_LW
    return nf.exact_local_white_csd(s, _dets(s, c), _terms(s, kind), nf.local_white(s, sig),
                                    om, root_bracket=p1._critical(*c)[1], **kw)


def _lw_variants(m):
    """(name, sigma^2 cell means, zones summed for the exact route)."""
    return [('one', np.ones(m.n_cells), range(5))] + \
        [(f'z{j}', zone_means(m, *ZONES[j]), (j,)) for j in range(5)]


@full_only
@pytest.mark.parametrize('c', _sel(C8), ids=_id)
def test_g2b3_local_white_full(c, record_property):
    """Gate G2b.3 (opt-in) with G2b.2 (b) and (c) on each of its cases:
    the configuration at 256, 512, 1024 and 2048 cells, OMEGA_LW (Omega_P+
    and 0.5 and 5 rad/s between), D_1D, abs, void0 and (2-G) void, sigma^2
    = 1 and each zone indicator (cell means); the exact route per zone with
    its exact indicator on 500 cells, sigma^2 = 1 as their sum. Within R8 as
    narrowed (abs on C8, the fission void on ZF4): e_pair <= 2e-2 at 512,
    1024 and 2048 cells at every omega and e_pair(2048) < e_pair(512) at
    the Omega_P+ points; elsewhere (the reflecting fission void, 256 cells,
    the monotonicity between the gated points) reported. The record claims
    R8 exactly where the narrowed row says. G2b.2 (b): the default rule
    against (12 nodes, 1 cm, 16) at 0.1 and 30 rad/s, e_pair <= 1e-8 per
    term set and sigma^2. G2b.2 (c): per zone route, three nodes
    recomputed at 0.1 and 30 rad/s, weights summing to 20 cm."""
    s500 = _system(c, 500)
    for n in (256, 512, 1024, 2048):
        assert np.array_equal(_system(c, n).group_values('sigma_a'), s500.group_values('sigma_a'))
    gate_pts = [i for i, w in enumerate(OMEGA_LW) if w in OMEGA_PP]
    for kind in _term_kinds(c):
        ex = [_lw_route(c, kind, j) for j in range(5)]
        for j, r in enumerate(ex):
            assert r['weights'].sum() == pytest.approx(20.0, rel=1e-13)
            q = r['x0'].size
            check_route_spots(s500, _dets(s500, c), _terms(s500, kind), _zone_indicator(
                s500.mesh, j), _sub_omegas(r, (0.1, 30.0)), (0.1, 30.0), (0, q//2, q-1),
                root_bracket=p1._critical(*c)[1])
        fine = [_lw_route(c, kind, j, True) for j in range(5)]
        res = []
        for name, _, zs in _lw_variants(s500.mesh):
            for i, w in enumerate((0.1, 30.0)):
                k = OMEGA_LW.index(w)
                R = sum(ex[j]['S_y'][k] for j in zs)
                Rf = sum(fine[j]['S_y'][i] for j in zs)
                res.append(e_pair(R, Rf))
        record_property(f'{kind}_resolution_max', max(res))
        assert max(res) <= 1e-8, (c, kind, max(res))
        gated = _lw_gated(c, kind)
        table = {}
        for n in (256, 512, 1024, 2048):
            s = _system(c, n)
            for name, sig, zs in _lw_variants(s.mesh):
                fv = nf.field_csd(s, _dets(s, c), _terms(s, kind), nf.local_white(s, sig),
                                  OMEGA_LW)
                dom = fv['exact_route_verification']['domain']
                assert dom == [('R8' if gated and n >= 512 else None)]*len(OMEGA_LW), \
                    (c, kind, n, name)
                R = [sum(ex[j]['S_y'][i] for j in zs) for i in range(len(OMEGA_LW))]
                table[(n, name)] = (np.array([e_pair(fv['S_y'][i], R[i])
                                              for i in range(len(OMEGA_LW))]),
                                    np.array([e_mat(fv['S_y'][i], R[i])
                                              for i in range(len(OMEGA_LW))]))
        for name, _, _ in _lw_variants(s500.mesh):
            e = {n: table[(n, name)][0] for n in (256, 512, 1024, 2048)}
            record_property(f'{kind}_{name}_e_pair', {n: v.tolist() for n, v in e.items()})
            record_property(f'{kind}_{name}_e_mat', {n: table[(n, name)][1].tolist()
                                                     for n in (256, 512, 1024, 2048)})
            record_property(f'{kind}_{name}_order', [np.log2(e[n]/e[2*n]).tolist()
                                                     for n in (256, 512, 1024)])
            if gated:
                for n in (512, 1024, 2048):
                    assert np.all(e[n] <= 2e-2), (c, kind, name, n, e[n].max())
                assert np.all(e[2048][gate_pts] < e[512][gate_pts]), (c, kind, name)


def _sub_omegas(r, omegas):
    """The route result r restricted to the given omegas (S_y, responses)."""
    idx = [list(r['omega_rad_s']).index(w) for w in omegas]
    return dict(r, S_y=r['S_y'][idx], responses=r['responses'][idx],
                point_solves=r['point_solves']//len(r['omega_rad_s'])*len(idx))


# ===========================================================================
# G2b.4 finite l by an exact quadrature in k'; support mesh of the FV rows
# ===========================================================================

def row_intervals(s, det):
    """The FV row of det (G2.7's convention, P2's my_row) as intervals: per
    group a list of (a, b, c) with y = sum_g sum_I c int_I phi_g dx; a
    window's first and last overlapped cells keep their own coefficient
    (ov_k/sum ov)/dx_k, the cells between form one interval of coefficient
    1/sum ov; a face current is its face cell with (2 D_g/dx_b)/dx_b."""
    G, m = s.G, s.mesh
    dx = float(m.cell_widths[0])
    assert np.all(m.cell_widths == dx)
    e = np.arange(m.n_cells+1)*dx
    w = _my_weights(det.group_weights(G), G)
    out = []
    if isinstance(det, nf.FaceCurrent):
        D = np.broadcast_to(np.asarray(s.medium['D'], dtype=float), (G,))
        b = 0 if det.face == 'left' else m.n_cells-1
        return [[(e[b], e[b+1], w[g]*2.0*D[g]/dx/dx)] if w[g] else [] for g in range(G)]
    a, b = float(det.x_lo_cm), float(det.x_hi_cm)
    ov = np.clip(np.minimum(e[1:], b)-np.maximum(e[:-1], a), 0.0, None)
    tot = ov.sum()
    k = np.flatnonzero(ov > 0)
    i0, i1 = int(k[0]), int(k[-1])
    for g in range(G):
        if not w[g]:
            out.append([])
            continue
        iv = [(e[i0], e[i0+1], w[g]*ov[i0]/tot/dx)]
        if i1 > i0+1:
            iv.append((e[i0+1], e[i1], w[g]/tot))
        if i1 > i0:
            iv.append((e[i1], e[i1+1], w[g]*ov[i1]/tot/dx))
        out.append(iv)
    return out


def support_rows(systems_dets):
    """(support mesh, [T (D, G n_sup)] per (system, detectors)): the mesh
    whose edges are 0, L and every interval end of every row of the pairs,
    and each pair's rows over it (y = T phi_sup.ravel(), group-major)."""
    ivs = [[row_intervals(s, d) for d in dets] for s, dets in systems_dets]
    pts = {0.0, L}
    for per_sys in ivs:
        for per_det in per_sys:
            for per_g in per_det:
                for a, b, _ in per_g:
                    pts.update((float(a), float(b)))
    edges = np.array(sorted(pts))
    widths = np.diff(edges)
    mesh = Mesh1D(edges[:-1]+widths/2, widths, L)
    nsup = widths.size
    Ts = []
    for (s, dets), per_sys in zip(systems_dets, ivs):
        T = np.zeros((len(dets), s.G*nsup))
        for d, per_det in enumerate(per_sys):
            for g, per_g in enumerate(per_det):
                for a, b, cf in per_g:
                    i, j = int(np.searchsorted(edges, a)), int(np.searchsorted(edges, b))
                    assert edges[i] == a and edges[j] == b
                    T[d, g*nsup+i:g*nsup+j] += cf*widths[i:j]
        Ts.append(T)
    return mesh, Ts


@functools.lru_cache(maxsize=None)
def _support(c, cells):
    pairs = [(_system(c, n), _dets(_system(c, n), c)) for n in cells]
    mesh, Ts = support_rows(pairs)
    return mesh, dict(zip(cells, Ts))


def _forcing(c, key):
    return p2.exact_forcing(c, 1.0, 0.0) if key == 'abs' else p2.exact_forcing(c, 0.0, 1.0)


def _reference(c, mesh, w, k, key):
    """(cell averages (G n_mesh,), error estimate) of
    propagating_reference_cell_averages on mesh at wavenumber k, the
    absorption ('abs') or fission ('fis') amplitudes of the void, the
    configuration's critical sigma_a and root bracket."""
    s = _system(c, 64)
    sa, br = p1._critical(*c)
    r = flowing.propagating_reference_cell_averages(
        s.medium, s.precursors, mesh, float(w), s.loop_time_s, s.return_fraction,
        _forcing(c, key), k=float(k), sigma_a=sa, root_bracket=br, left=s.faces[0],
        right=s.faces[1])
    return np.atleast_2d(np.asarray(r['phi'])).ravel(), r['error_estimate']


def _factors(c, n, w):
    s = _system(c, n)
    return np.array([p2.my_factor(s, d, w) for d in _dets(s, c)])


def check_support(c, cells, w, ks, key='abs'):
    """The support mesh against the full mesh: at each k, the rows applied
    to the full mesh's exact cell averages (P2's my_rows) and to the support
    mesh's, max|difference|/max|y| <= 1e-12, for every mesh of `cells`."""
    mesh, T = _support(c, cells)
    worst = 0.0
    for k in ks:
        sup = _reference(c, mesh, w, k, key)[0]
        for n in cells:
            s = _system(c, n)
            full = _reference(c, s.mesh, w, k, key)[0]
            R = p2.my_rows(s, _dets(s, c), w)[0]
            yf, ys = R@full, T[n]@sup
            e = float(np.abs(ys-yf).max()/np.abs(yf).max())
            assert e <= 1e-12, (c, n, w, k, e)
            worst = max(worst, e)
    return worst


KP_MAX = 30.0


def kprime_breakpoints(kps):
    """Breakpoints on [-30, 30] rad/cm: 0, +-0.005 2^j (j = 0..12), +-30
    (the response peak at k' = 0 and its |k'|^-2 tails); for each carrier
    wavenumber kp = omega/u_p >= 0.02, kp +- 0.0025 2^j (j = 0..6) (the
    Lorentzian of every l in {5, 20, 100} cm at kp; below 0.02 the grid at
    0 holds it). Breakpoints closer than 1e-12 rad/cm are merged."""
    b = [0.0, -KP_MAX, KP_MAX]+[sg*0.005*2.0**j for j in range(13) for sg in (-1.0, 1.0)]
    for kp in kps:
        if kp >= 0.02:
            b += [kp+sg*0.0025*2.0**j for j in range(7) for sg in (-1.0, 1.0)]
    b = np.array(sorted(b))
    return b[np.concatenate([[True], np.diff(b) > 1e-12])]


def kprime_rule(kps, m):
    """(k' (Q,), weights (Q,)): m-point Gauss-Legendre on every panel."""
    bp = kprime_breakpoints(kps)
    t, v = leggauss(m)
    lo, hi = bp[:-1], bp[1:]
    x = (0.5*(hi-lo)[:, None]*t[None, :]+0.5*(hi+lo)[:, None]).ravel()
    return x, (0.5*(hi-lo)[:, None]*v[None, :]).ravel()


def lorentz(q, ell):
    """p_l(q) = (l/pi)/(1 + q^2 l^2): exp(-|d|/l) = int p_l(q) exp(i q d) dq,
    so exp(-i k d) exp(-|d|/l) = int p_l(k - k') exp(-i k' d) dk'."""
    return (ell/np.pi)/(1.0+(q*ell)**2)


def lorentz_mass(k, ell, K=KP_MAX):
    """int_{-K}^{K} p_l(k - k') dk' = (atan((K - k) l) + atan((K + k) l))/pi."""
    return (math.atan((K-k)*ell)+math.atan((K+k)*ell))/math.pi


def _kps(c, w, speeds):
    u = _system(c, 64).u
    return tuple(w/(u if v is None else v) for v in speeds)


@functools.lru_cache(maxsize=None)
def _kprime_set(c, w, ms, cells, keys, speeds):
    """{m: (k', weights, {n: {key: Y (Q, D)}}, max estimate)}: the responses
    y(k') = factors x T_n phi_sup(k') at the nodes of kprime_rule(kps, m),
    kps the carrier wavenumbers w/u_p of `speeds` (None: the salt speed),
    for each key ('abs', 'fis')."""
    mesh, T = _support(c, cells)
    kps = _kps(c, w, speeds)
    fac = {n: _factors(c, n, w) for n in cells}
    out = {}
    for m in ms:
        x, v = kprime_rule(kps, m)
        Y = {n: {key: np.empty((x.size, T[n].shape[0]), dtype=complex) for key in keys}
             for n in cells}
        est = 0.0
        for q, kq in enumerate(x):
            for key in keys:
                phi, e = _reference(c, mesh, w, kq, key)
                est = max(est, e)
                for n in cells:
                    Y[n][key][q] = fac[n]*(T[n]@phi)
        out[m] = (x, v, Y, est)
    return out


def kprime_csd(data, m, n, kind, kp, ell, S_in=1.0):
    """S_y = S_in sum_q v_q p_l(kp - k'_q) y_q y_q^H on rule m, mesh n."""
    x, v, Y, _ = data[m]
    y = Y[n]['abs'] if kind == 'abs' else Y[n]['abs']+Y[n]['fis']
    return S_in*np.einsum('q,qd,qe->de', v*lorentz(kp-x, ell), y, y.conj())


def _fv_decorrelated(c, n, kind, w, ell, u_p=None):
    s = _system(c, n)
    return nf.field_csd(s, _dets(s, c), _terms(s, kind), nf.propagating(s, 1.0, u_p=u_p, ell=ell),
                        [w])


def test_g2b4_finite_l_default(record_property):
    """Gate G2b.4, the default-suite case: the 1-G zero-flux loop slab at
    256 cells (the k' rule does not depend on the mesh), 0.3 rad/s, l = 20
    cm, u_p = u, abs: my k' quadrature with m = 4 and m + 4 = 8 nodes per
    panel agrees within 1e-3 (resolved), field_csd against it (m = 8)
    e_pair <= 2e-2; the rule's Lorentzian mass equals the closed form within
    1e-10 (measured 1.0e-12) and its weights sum to 60 rad/cm; the support mesh equals the
    full mesh within 1e-12 at the nodes nearest k = omega/u and 0; the
    record is None (256 cells). Measured (owl, native): m = 4 against 8
    4.8e-6; FV 6.24e-3 (P2's G2.8 default case, against its theta route,
    6.32e-3)."""
    c, w, ell = ZFL1, 0.3, 20.0
    data = _kprime_set(c, w, (4, 8), (256,), ('abs',), (None,))
    kp = _kps(c, w, (None,))[0]
    x, v, _, est = data[8]
    assert v.sum() == pytest.approx(60.0, rel=1e-14) and est <= 1e-3
    assert abs(float((v*lorentz(kp-x, ell)).sum())-lorentz_mass(kp, ell)) <= 1e-10
    near = [float(x[np.argmin(np.abs(x-kp))]), float(x[np.argmin(np.abs(x))])]
    check_support(c, (256,), w, near)
    S4, S8 = (kprime_csd(data, m, 256, 'abs', kp, ell) for m in (4, 8))
    res = e_pair(S4, S8)
    fv = _fv_decorrelated(c, 256, 'abs', w, ell)
    efv = e_pair(fv['S_y'][0], S8)
    record_property('e_m4_m8', res)
    record_property('e_fv_256', efv)
    record_property('e_fv_256_mat', e_mat(fv['S_y'][0], S8))
    assert res <= 1e-3 and efv <= 2e-2, (res, efv)
    assert fv['exact_route_checked'].tolist() == [False]


G2B4_CASES = [(c, w) for c in _sel(ZF4) for w in OMEGA_P] + \
    [(c, 10.0) for c in _sel((ZFL1,))]     # an in-between point the record claims


@full_only
@pytest.mark.parametrize('c,w', G2B4_CASES, ids=[f'{_id(c)}-w{w:g}' for c, w in G2B4_CASES])
def test_g2b4_g2b5b_finite_l_full(c, w, record_property):
    """Gates G2b.4 and G2b.5 (b) (opt-in): the configuration at 1024 cells,
    D_1D, abs and void0; G2b.4: l in {5, 20, 100} cm at u_p = u; G2b.5 (b)
    (zero-flux loop slabs): l = 20 cm at u_p in {10, 40} cm/s. One response
    set per (configuration, omega) on the support mesh of the 1024-cell rows
    (and 512 and 256 where reported) serves every l and u_p: resolved when
    m = 8 and m = 12 agree within 1e-3 in e_pair, field_csd against m = 12
    e_pair <= 2e-2; the record claims R6 and R7 there. The support mesh is
    checked against the full mesh at the nodes nearest each carrier
    wavenumber and 0. Reported (G2b.9): the matrix metric, l at 512 cells on
    the loop slabs at 0.3 and 3 rad/s, and exact_propagating_csd's plain and
    two-panel 128-node rules on the 1-G loop slab at 3 and 30 rad/s (256
    cells; values or the refusal). Added: 10 rad/s on the 1-G loop slab, a
    point between Omega_P's 3 and 30 rad/s that R6 and R7 claim (OQ-26)."""
    loop = c in ZF_LOOP
    speeds = (None, 10.0, 40.0) if loop else (None,)
    cells = (256, 512, 1024) if c == ZFL1 else ((512, 1024) if loop else (1024,))
    data = _kprime_set(c, w, (8, 12), cells, ('abs', 'fis'), speeds)
    kps = _kps(c, w, speeds)
    x = data[12][0]
    near = sorted({float(x[np.argmin(np.abs(x-k))]) for k in kps+(0.0,)})
    record_property('support_e', check_support(c, cells, w, near))
    record_property('estimate_max', max(data[m][3] for m in (8, 12)))
    cases = [(None, ell, 'R6') for ell in (5.0, 20.0, 100.0)]
    if loop:
        cases += [(10.0, 20.0, 'R7'), (40.0, 20.0, 'R7')]
    for u_p, ell, row in cases:
        kp = kps[speeds.index(u_p)]
        for kind in ('abs', 'void0'):
            S8, S12 = (kprime_csd(data, m, 1024, kind, kp, ell) for m in (8, 12))
            res = e_pair(S8, S12)
            fv = _fv_decorrelated(c, 1024, kind, w, ell, u_p)
            efv = e_pair(fv['S_y'][0], S12)
            tag = f'up{u_p}_l{ell:g}_{kind}'
            record_property(f'{tag}_res', res)
            record_property(f'{tag}_fv', efv)
            record_property(f'{tag}_fv_mat', e_mat(fv['S_y'][0], S12))
            assert res <= 1e-3, (c, w, u_p, ell, kind, res)
            assert efv <= 2e-2, (c, w, u_p, ell, kind, efv)
            assert fv['exact_route_verification']['domain'] == [row]
            if loop and w in (0.3, 3.0):
                fv5 = _fv_decorrelated(c, 512, kind, w, ell, u_p)
                record_property(f'{tag}_fv512', e_pair(fv5['S_y'][0],
                                                       kprime_csd(data, 12, 512, kind, kp, ell)))
    if c == ZFL1 and w in (3.0, 30.0):
        s = _system(c, 256)
        br = p1._critical(*c)[1]
        for ell in (5.0, 20.0, 100.0):
            R = kprime_csd(data, 12, 256, 'void0', kps[0], ell)
            for panels in (1, 2):
                try:
                    ex = nf.exact_propagating_csd(s, _dets(s, c), _void0(s), [w], S_in=1.0,
                                                  ell=ell, n_theta=128, panels=panels,
                                                  root_bracket=br)
                    val = e_pair(ex['S_y'][0], R)
                except ValueError as exc:
                    val = f'refused: {str(exc)[:160]}'
                record_property(f'theta128_p{panels}_l{ell:g}', val)


# ===========================================================================
# G2b.5 (a) carrier speed and G2b.6 (G2.7 on Omega_Q), rank 1
# ===========================================================================

RANK1_ROWS = (('R3', 40.0, 'abs', 30.0), ('R4', 10.0, 'abs', 10.0), ('R5', 40.0, 'void0', 30.0))


@functools.lru_cache(maxsize=None)
def _rank1_exact(c, w, u_p):
    """{n: {'abs': y (D,), 'fis': y (D,)}} for n = 256 and 1024: the FV
    rows applied to the exact cell averages at k = omega/u_p (None: the
    salt speed), on the support mesh of both meshes' rows."""
    cells = (256, 1024)
    mesh, T = _support(c, cells)
    k = _kps(c, w, (u_p,))[0]
    out = {n: {} for n in cells}
    for key in ('abs', 'fis'):
        phi, est = _reference(c, mesh, w, k, key)
        assert est <= 1e-3
        for n in cells:
            out[n][key] = _factors(c, n, w)*(T[n]@phi)
    return out


@functools.lru_cache(maxsize=None)
def _rank1_fv(c, n, u_p, kind, omegas):
    s = _system(c, n)
    return nf.field_csd(s, _dets(s, c), _terms(s, kind), nf.propagating(s, 1.0, u_p=u_p),
                        list(omegas))


def rank1_errors(c, u_p, kind, omegas):
    """{n: e (F, D)}, e_d = |y_FV,d - y_ex,d|/|y_ex,d| (G2.7's metric) at
    256 and 1024 cells, and the 1024-cell record's domains."""
    out = {}
    for n in (256, 1024):
        m = _rank1_fv(c, n, u_p, kind, tuple(omegas))['rank1_factor']
        y = np.array([_rank1_exact(c, w, u_p)[n]['abs'] +
                      (_rank1_exact(c, w, u_p)[n]['fis'] if kind == 'void0' else 0.0)
                      for w in omegas])
        out[n] = np.abs(m-y)/np.abs(y)
    dom = _rank1_fv(c, 1024, u_p, kind, tuple(omegas))['exact_route_verification']['domain']
    return out, dom


def _failures(e):
    """Per omega: some detector with e(1024) > 2e-2 or e(1024) >= e(256)."""
    return np.any((e[1024] > 2e-2) | (e[1024] >= e[256]), axis=1)


def _check_rank1_rows(c, omegas, record_property, between=()):
    """G2b.5 (a) on configuration c: for R3-R5 (R5 on ZF4 only), at the
    gated points of the row's interval the bound e_d(1024) <= 2e-2 holds
    for every detector, and the points where e_d(1024) < e_d(256) fails for
    some detector are exactly the owner's failed points of this
    configuration (FAILED_POINTS), so the record claims only passing points;
    at the `between` points the record claims, e_d(1024) <= 2e-2 and
    e_d(1024) < e_d(256). Returns the reported values outside the rows."""
    cid = _id(c)
    for row, u_p, kind, top in RANK1_ROWS:
        if row == 'R5' and c[1] != 'zero_flux':
            continue
        e, dom = rank1_errors(c, u_p, kind, omegas)
        inside = np.array([w <= top*(1+1e-12) for w in omegas])
        fail = _failures(e) & inside
        assert np.all(e[1024][inside] <= 2e-2), (c, row, e[1024][inside].max())
        got = {(cid, float(w)) for w, f in zip(omegas, fail) if f}
        want = {(a, b) for a, b in FAILED_POINTS[row] if a == cid}
        assert {(a, round(b, 9)) for a, b in got} == {(a, round(b, 9)) for a, b in want}, \
            (row, c, sorted(got), sorted(want))
        assert dom == [row if my_claimed(row, cid, w) else None for w in omegas]
        ratio = e[1024]/e[256]
        record_property(f'{row}_e1024_max', float(e[1024][inside].max()))
        record_property(f'{row}_ratio_max_claimed', float(ratio[inside & ~fail].max()))
        if fail.any():
            record_property(f'{row}_ratio_min_failed', float(ratio[fail].max(axis=1).min()))
        if between:
            eb, domb = rank1_errors(c, u_p, kind, between)
            claimed = np.array([d is not None for d in domb])
            for w, d, e1, e2 in zip(between, domb, eb[1024], eb[256]):
                if d is not None:
                    assert np.all(e1 <= 2e-2) and np.all(e1 < e2), (c, row, w)
            if claimed.any():
                record_property(f'{row}_between_claimed_e1024_max',
                                float(eb[1024][claimed].max()))
    outside = {}
    e, _ = rank1_errors(c, 10.0, 'abs', omegas)
    above = np.array([w > 10.0 for w in omegas])
    outside['abs_up10_above10_e1024_max'] = float(e[1024][above].max())
    e, _ = rank1_errors(c, 10.0, 'void0', omegas)
    outside['void0_up10_e1024_max'] = float(e[1024].max())
    if c[1] == 'reflecting':
        e, _ = rank1_errors(c, 40.0, 'void0', omegas)
        outside['void0_up40_reflecting_e1024_max'] = float(e[1024].max())
    for k, v in outside.items():
        record_property(k, v)
    return outside


def _check_g2b6(c, omegas, record_property):
    """G2b.6 on c at 1024 cells: void0 at u_p = u at the omegas <= 0.8 and
    abs at every omega, e_d <= 2e-2; the record claims R1 and R2 there."""
    w1 = tuple(w for w in omegas if w <= 0.8)
    e, dom = rank1_errors(c, None, 'void0', w1)
    assert np.all(e[1024] <= 2e-2), (c, e[1024].max())
    assert dom == ['R1']*len(w1)
    record_property('R1_e1024_max', float(e[1024].max()))
    e, dom = rank1_errors(c, None, 'abs', omegas)
    assert np.all(e[1024] <= 2e-2), (c, e[1024].max())
    assert dom == ['R2']*len(omegas)
    record_property('R2_e1024_max', float(e[1024].max()))


def test_g2b5a_carrier_speed_default(record_property):
    """Gate G2b.5 (a), the default-suite case (_check_rank1_rows): the 1-G
    zero-flux loop slab, Omega_Q, u_p = 40 (abs: R3; void0: R5) and 10
    cm/s (abs up to 10 rad/s: R4), with no failed point (the owner's list
    has none for it); the in-between points 0.2, 2, 7 and 20 rad/s, which
    the record claims, pass too; the support mesh equals the full mesh at
    every omega of Omega_Q (abs, u_p = 40). Outside R3-R5 reported (u_p =
    10 cm/s above 10 rad/s; void0 at u_p = 10 cm/s). Measured (owl,
    native): R3-R5 e_d(1024) at most 3.3e-3."""
    for w in OMEGA_Q:
        check_support(ZFL1, (256, 1024), w, _kps(ZFL1, w, (40.0,)))
    _check_rank1_rows(ZFL1, OMEGA_Q, record_property, between=(0.2, 2.0, 7.0, 20.0))


def test_g2b6_default(record_property):
    """Gate G2b.6, the default-suite case: the 1-G zero-flux loop slab at
    1024 cells, 0.1 and 30 rad/s: void0 at u_p = u (0.1 rad/s) and abs (both)
    e_d <= 2e-2, claimed R1 and R2."""
    _check_g2b6(ZFL1, (0.1, 30.0), record_property)


@full_only
@pytest.mark.parametrize('c', _sel(C8), ids=_id)
def test_g2b5a_g2b6_full(c, record_property):
    """Gates G2b.5 (a) and G2b.6 (opt-in) on configuration c: Omega_Q, the
    midpoints of Omega_Q as in-between points, 256 and 1024 cells; the
    failed points recomputed equal the owner's list (_check_rank1_rows);
    G2b.6 (_check_g2b6); the support mesh against the full mesh at every
    omega (abs, u_p = 40)."""
    for w in OMEGA_Q:
        check_support(c, (256, 1024), w, _kps(c, w, (40.0,)))
    g = np.array(OMEGA_Q)
    _check_rank1_rows(c, OMEGA_Q, record_property, between=tuple(np.sqrt(g[1:]*g[:-1])))
    _check_g2b6(c, OMEGA_Q, record_property)
