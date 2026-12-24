"""Checks FL1-FL9 of card TASK-20261025-07 P2c (V9: a blockage as a flow
change in one channel of an msrnoise.fv2d x-z system, in
msrnoise.void_noise), addendum of 2026-11-19, section C, with the owner's
defaults of 2026-11-19 (OQ-D2: 'none' and 'conserved' as a required
keyword, records on 'conserved'; OQ-D3: x-z only).

References, derived here from the card and not read from the code under
test or the implementer's drivers:

* FL1 (a), (b): the per-column ``perturbations.velocity_forcing`` (shape
  ones, delta_u 1.0, the column's u_i, s nu_sigma_f, the column's phi0
  and c0) packed in this file's own layout; for a mixed inlet the inlet
  rows' extra term written here from the outlet weights w_j = u_j A_j/Q:
  (h_c(omega)/dz_0) u_i sum_j dw_j C0_(c,j,out), dw_j = ([j in B] A_j - w_j
  A_B)/Q, h_c(omega) = r exp(-(lambda_c + i omega) tau): the weights formed
  at the outlet reach the inlet one loop time later (corrected 2026-12-21,
  TASK-20261221-02; the reference held h_c(0) before). FL1 (c): -(D_B x0)
  and the conserved combination b_none(B) - (A_B/A_R) b_none(R), D_S from
  ``fv2d.block_velocity_derivative(sys2, 0.0, S)`` for the part that does
  not depend on omega, the own closed form for the rest, the column areas
  from the test's own edges. FL1 (d): c_j from the own edges.
* FL2: an own forward route: the forcing built here at each omega, its
  precursor part through ``fv2d.solve``, the detector rows of
  ``fv2d.detector_rows``, the own y0 = r_d . x0, 1/y0 for 'own' and the own
  electronics E = gain exp(-i omega delay)/(1 + i omega tau).
* FL3: an own 1-D FV solve (``flowing.coupled_block_arrays`` with u = 20,
  sigma_a 0.01, s nu_sigma_f, the loop, zero-flux faces) of the module's
  forcing restricted to column 0, read on the own overlap of [47.5, 52.5]
  and divided by the same functional of phi0; bound max(1e-12, 10 kappa_1
  eps), kappa_1 from the dense inverse of the 2-D block.
* FL4: sums of the module's own single-column transfers (term scale,
  NRH 40).
* FL5: ``flowing.critical_nu_sigma_f`` (sigma_a 0.01 held),
  ``static_reference_cell_averages`` and
  ``propagating_reference_cell_averages(..., {'u': 1.0}, k=0.0)``,
  h_exact = (ov . phi)/(ov . phi0).
* FL6: the same calls with a LocalizedSource stand-in of the same name,
  psd and unit (window [0, 1]).
* FL7: the Y3/Y4 readings of the P3 statistical precedent (single stage,
  R = 64, Sidak family alpha 1e-3), S_aug written here.
* FL9: the refusals, the advected flag against ``fv2d.advected_omega_res``,
  a fresh interpreter for the import rule.

Default suite: FL1 (32^2, SYS-V2, SYS-G), FL2 and FL3 at the four omegas
{0.1, 1, 10, 30} rad/s, FL4, FL5, FL6, FL9 and the API checks.
``MSRNOISE_VOID_P2C_FULL=1`` adds FL1 at 64^2, FL2 and FL3 at the 14
omegas of ``noise_field.OMEGA_Q_RAD_S``, FL7 and the reported FL8 (values
printed and, in full mode, written to a JSON file: ``$MSRNOISE_VOID_P2C_VALUES`` if set,
else ``void_p2c_values.json`` in the pytest basetemp). The roundoff-level values likewise;
no test pins a kernel-dependent double.
"""
from __future__ import annotations

import dataclasses
import json
import functools
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.stats

from msrnoise import flowing, fv2d, modal, perturbations, spectra
from msrnoise import noise_field as nf
from msrnoise import noise_sim as ns
from msrnoise import synthesis as sy
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d

FULL = os.environ.get('MSRNOISE_VOID_P2C_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P2C_FULL=1')

ROOT = Path(__file__).resolve().parents[1]

_VALUES: list[str] = []
_VALUES_PATH: list[Path] = []


_RECORD: list = []


@pytest.fixture(autouse=True)
def _record_values(record_property):
    _RECORD[:] = [record_property]
    yield
    _RECORD.clear()


def emit(msg: str) -> None:
    """Print a reported value and keep it for the full-mode JSON file."""
    print(msg)
    _VALUES.append(msg)
    if _RECORD:                       # also into the junit XML (survives a removed basetemp)
        _RECORD[0](f'value_{len(_VALUES):04d}', msg)
    if _VALUES_PATH:
        _VALUES_PATH[0].write_text(json.dumps({'full': FULL, 'lines': _VALUES}, indent=1))


@pytest.fixture(scope='session', autouse=True)
def _values_file(tmp_path_factory):
    env = os.environ.get('MSRNOISE_VOID_P2C_VALUES')
    path = Path(env) if env else tmp_path_factory.getbasetemp() / 'void_p2c_values.json'
    if FULL:
        path.parent.mkdir(parents=True, exist_ok=True)
        _VALUES_PATH.append(path)
    yield
    if FULL and _VALUES_PATH:
        _VALUES_PATH[0].write_text(json.dumps({'full': FULL, 'lines': _VALUES}, indent=1))

TWO_PI = 2.0 * np.pi
EPS = np.finfo(float).eps
W = H = 100.0
TAU = 8.0
BAND = (0.1, 1.0e3)
INLETS = ('mixed', 'channel', 'open')
R_INLET = {'mixed': 0.9, 'channel': 1.0, 'open': 1.0}
REDISTRIBUTIONS = ('none', 'conserved')
ELEC = dict(gain=2.0, time_constant_s=0.05, delay_s=0.01)

OMEGA_FOUR = (0.1, 1.0, 10.0, 30.0)
OMEGA_Q = tuple(nf.OMEGA_Q_RAD_S)
OMEGA_FL = OMEGA_Q if FULL else OMEGA_FOUR
OMEGA_REDZ = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
SIZES = [32, pytest.param(64, marks=full_only)]

# L-F and F-S (records)
FS = 16.0
N = 2 ** 14
M = 2 ** 10
BAND_HZ = (0.1 / TWO_PI, 30.0 / TWO_PI)
R = 64
ENTROPY_LF = 2026111901
ENTROPY_FS = 2026111902
FAMILY_ALPHA = 1e-3
EXCLUDE_RTOL = 1e-12
LF_A = (6.0e-3, 5.9e-3, 5.8e-3, 5.7e-3)

EXACT_NOTE = ('no exact route covers a 2-D flow source; FL5 compares the '
              'one-dimensional reduction with the exact 1-D reference')


# ===========================================================================
# helpers: metrics, media, grids, systems, detectors, sources
# ===========================================================================

def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    return float(np.abs(x - ref).max() / np.abs(ref).max())


def _e_per(x, ref) -> np.ndarray:
    return np.array([_e(a, b) for a, b in zip(x, ref)])


def medium(groups: int = 1):
    key = 'msr_1g_flowing' if groups == 1 else 'msr_2g_flowing'
    m = nf.C8_MEDIA[key]
    return dict(m['medium']), [dict(p) for p in m['precursors']]


def uniform_edges(n):
    return W * np.arange(n + 1) / n


def graded_edges(n):
    return W * np.linspace(0.0, 1.0, n + 1) ** 1.4


def u1_means(edges):
    """Cell means of U1(x) = 20 (1 + 0.3 cos(pi x/W)) per column (own copy)."""
    a, b = edges[:-1], edges[1:]
    return 20.0 * (1.0 + 0.3 * (W / (math.pi * (b - a))) *
                   (np.sin(math.pi * b / W) - np.sin(math.pi * a / W)))


@dataclasses.dataclass(frozen=True)
class Spec:
    """A test system: kind 'V' (SYS-V, SYS-V2 with groups=2), 'G' (SYS-G),
    'RED' (RED32 / REDZ: uniform 20 cm/s, reflecting x faces)."""
    kind: str
    inlet: str = 'mixed'
    n: int = 32
    nz: int | None = None
    groups: int = 1
    r: float | None = None
    blocked_factor: float = 0.5
    nu_scale: float | None = None

    @property
    def nx(self):
        return self.n

    @property
    def n_z(self):
        return self.n if self.nz is None else self.nz

    @property
    def i_b(self):
        return self.n // 2

    def edges(self):
        return graded_edges(self.n) if self.kind == 'G' else uniform_edges(self.n)

    def speeds(self):
        if self.kind == 'RED':
            return np.full(self.n, 20.0)
        u = u1_means(self.edges())
        u[self.i_b] *= self.blocked_factor
        return u

    def return_fraction(self):
        return R_INLET[self.inlet] if self.r is None else self.r


@functools.lru_cache(maxsize=None)
def build(spec: Spec):
    med, pre = medium(spec.groups)
    if spec.kind == 'G':
        grid = fv2d.grid_xz(W, H, x_edges=spec.edges(), nz=spec.n_z)
    else:
        grid = fv2d.grid_xz(W, H, spec.n, spec.n_z)
    faces_x = ('reflecting', 'reflecting') if spec.kind == 'RED' else ('zero_flux', 'zero_flux')
    loop = None if spec.inlet == 'open' else TAU
    return fv2d.system_2d(grid, spec.speeds(), spec.inlet, med, pre, loop_time_s=loop,
                          return_fraction=spec.return_fraction(), faces_x=faces_x,
                          verified_band_rad_s=BAND, nu_scale=spec.nu_scale,
                          name=f'{spec.kind}-{spec.inlet}-{spec.n}')


def sys_v(n=32, inlet='mixed', groups=1):
    return Spec('V', inlet, n, groups=groups)


SYS_V2 = Spec('V', 'mixed', 32, groups=2)
SYS_V2_CHANNEL = Spec('V', 'channel', 32, groups=2)
SYS_G = Spec('G', 'mixed', 32)


def dv(spec: Spec, with_elec: bool = False):
    """DV (all 'own'): b25, b75 in column i_b, f75 on [10, 20], R75 the right
    patch; b75e (FL2) b75 with electronics."""
    e = spec.edges()
    lo, hi = float(e[spec.i_b]), float(e[spec.i_b + 1])
    g = None if spec.groups == 1 else (1.0, 1.0)
    kw = dict(groups=g, normalization='own')
    out = [modal.InCoreDetector('b25', modal.transverse_window(lo, hi), 'window',
                                z_lo_cm=22.5, z_hi_cm=27.5, **kw),
           modal.InCoreDetector('b75', modal.transverse_window(lo, hi), 'window',
                                z_lo_cm=72.5, z_hi_cm=77.5, **kw),
           modal.InCoreDetector('f75', modal.transverse_window(10.0, 20.0), 'window',
                                z_lo_cm=72.5, z_hi_cm=77.5, **kw),
           modal.PatchDetector('R75', 'right', 72.5, 77.5, **kw)]
    if with_elec:
        out.append(modal.InCoreDetector('b75e', modal.transverse_window(lo, hi), 'window',
                                        z_lo_cm=72.5, z_hi_cm=77.5, electronics=dict(ELEC),
                                        **kw))
    return out


def u50():
    return modal.InCoreDetector('u50', modal.transverse_uniform(), 'window', z_lo_cm=47.5,
                                z_hi_cm=52.5, normalization='own')


def flw(redistribution, columns, psd=None, name='blk'):
    return vn.flow_source(name, psd=vn.lorentzian_psd(1.0, 1.0) if psd is None else psd,
                          columns=columns, redistribution=redistribution)


def own_electronics(omega, gain, time_constant_s, delay_s):
    return gain * np.exp(-1j * omega * delay_s) / (1.0 + 1j * omega * time_constant_s)


def own_sets(spec: Spec, columns):
    B = np.array(sorted(columns), dtype=np.int64)
    R_ = np.array([j for j in range(spec.nx) if j not in set(B.tolist())], dtype=np.int64)
    A = np.diff(spec.edges())
    return B, R_, A, float(A[B].sum()), float(A[R_].sum()) if R_.size else 0.0


def own_x0(sys2):
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.zeros((nx, G + C, nz))
    X[:, :G, :] = np.transpose(sys2.phi0, (1, 0, 2))
    X[:, G:, :] = np.transpose(sys2.c0, (1, 0, 2))
    return X.ravel()


def own_unpack_c(sys2, b):
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.asarray(b).reshape(nx, G + C, nz)
    return X[:, :G, :].transpose(1, 0, 2), X[:, G:, :].transpose(1, 0, 2)


def own_forcing(spec: Spec, redistribution, columns, omega):
    """b(omega) = -(D_B x0) + (A_B/A_R)(D_R x0) (the second term 'conserved'
    only), D_S at omega = 0, own sets, own areas, own x0; a mixed inlet's
    weight term moved from h_c(0) to h_c(omega) by the own closed form
    (mixed_inlet_term), all other terms at h_c(0)."""
    sys2 = build(spec)
    B, R_, A, AB, AR = own_sets(spec, columns)
    x0 = own_x0(sys2)
    b = -(fv2d.block_velocity_derivative(sys2, 0.0, B) @ x0)
    if redistribution == 'conserved':
        b = b - (AB / AR) * (-(fv2d.block_velocity_derivative(sys2, 0.0, R_) @ x0))
    b = np.array(b, dtype=complex)
    if spec.inlet == 'mixed':
        term = (mixed_inlet_term(spec, columns, omega, redistribution)
                - mixed_inlet_term(spec, columns, 0.0, redistribution))
        b[precursor_rows(sys2, 0)] += term.T.ravel()       # ordered (column, family)
    return b


def per_column_forcing(spec: Spec, columns):
    """Packed per-column perturbations.velocity_forcing on the set (zero
    elsewhere)."""
    sys2 = build(spec)
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.zeros((nx, G + C, nz), dtype=complex)
    nsf = sys2.critical_nu_sigma_f
    for i in columns:
        _, bc = perturbations.velocity_forcing(
            np.ascontiguousarray(sys2.phi0[:, i, :]), np.ascontiguousarray(sys2.c0[:, i, :]),
            np.ones(nz), 1.0, sys2.precursors, float(sys2.profile[i]), nsf)
        X[i, G:, :] = bc
    return X.ravel()


def mixed_inlet_term(spec: Spec, columns, omega, redistribution='none'):
    """(C, n_x) the closed form of the mixed inlet rows' extra term:
    (h_c(omega)/dz_0) u_i sum_j dw_j C0_(c,j,out), dw_j = (c_j A_j - w_j
    sum_l c_l A_l)/Q, c_j the column speed changes (own_weights)."""
    sys2 = build(spec)
    _, pre = medium(spec.groups)
    c_j, A, _ = own_weights(spec, redistribution, columns)
    u = spec.speeds()
    Q = float(np.sum(u * A))
    w = u * A / Q
    dw = (c_j * A - w * float(np.sum(c_j * A))) / Q
    dz0 = H / spec.n_z
    out = np.zeros((len(pre), spec.nx), dtype=complex)
    for c, p in enumerate(pre):
        h = spec.return_fraction() * np.exp(-(p['lambda'] + 1j * float(omega)) * TAU)
        cout = sys2.c0[c, :, -1]
        out[c] = (h / dz0) * u * float(np.sum(dw * cout))
    return out


def precursor_rows(sys2, k_slice):
    """Index array of the precursor rows of every column at axial cells k_slice."""
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    idx = np.arange(sys2.n_unknowns).reshape(nx, G + C, nz)
    return idx[:, G:, k_slice].ravel()


def own_forward(spec: Spec, detectors, redistribution, columns, omega):
    """(F, D) the own forward route on the own forcing."""
    sys2 = build(spec)
    rows = fv2d.detector_rows(sys2, detectors)
    y0 = rows @ own_x0(sys2)
    out = np.empty((len(omega), len(detectors)), dtype=complex)
    for i, w in enumerate(omega):
        _, c_part = own_unpack_c(sys2, own_forcing(spec, redistribution, columns, float(w)))
        x = fv2d.solve(sys2, float(w), source_c=np.ascontiguousarray(c_part))['x']
        raw = rows @ x
        for j, d in enumerate(detectors):
            v = raw[j]
            if d.normalization == 'own':
                v = v / y0[j]
            if d.electronics is not None:
                v = v * own_electronics(float(w), **d.electronics)
            out[i, j] = v
    return out, y0


# ===========================================================================
# FL1 forcing
# ===========================================================================

def _sets(spec):
    n = spec.nx
    return [(spec.i_b,), (0, 5, spec.i_b, n - 1)]


@pytest.mark.parametrize('n', SIZES)
@pytest.mark.parametrize('inlet', ('open', 'channel'))
def test_fl1a_open_channel_none_equals_per_column_velocity_forcing(n, inlet):
    spec = sys_v(n, inlet)
    sys2 = build(spec)
    for cols in _sets(spec):
        f = vn.channel_flow_forcing(sys2, flw('none', cols))
        ref = per_column_forcing(spec, cols)
        e = _e(f['b'], ref)
        emit(f'FL1 (a) SYS-V {n}^2 {inlet} B={cols}: e = {e:.3e}')
        assert e <= 1e-12, e


def test_fl1a_two_group_channel():
    sys2 = build(SYS_V2_CHANNEL)
    for cols in _sets(SYS_V2_CHANNEL):
        f = vn.channel_flow_forcing(sys2, flw('none', cols))
        e = _e(f['b'], per_column_forcing(SYS_V2_CHANNEL, cols))
        emit(f'FL1 (a) SYS-V2 channel B={cols}: e = {e:.3e}')
        assert e <= 1e-12, e


@pytest.mark.parametrize('spec', [sys_v(32), pytest.param(sys_v(64), marks=full_only), SYS_V2],
                         ids=['V32', 'V64', 'V2'])
def test_fl1b_mixed_rows_and_inlet_closed_form(spec):
    sys2 = build(spec)
    for cols in _sets(spec):
        bb = per_column_forcing(spec, cols)
        interior = precursor_rows(sys2, slice(1, None))
        inlet = precursor_rows(sys2, 0)            # ordered (column, family)
        for w in OMEGA_FOUR:
            b = vn.channel_flow_forcing(sys2, flw('none', cols), w)['b']
            e_int = float(np.abs(b[interior] - bb[interior]).max() / np.abs(bb[interior]).max())
            diff = (b - bb)[inlet].reshape(sys2.nx, sys2.C).T
            closed = mixed_inlet_term(spec, cols, w)
            e_in = float(np.abs(diff - closed).max() / np.abs(b).max())
            emit(f'FL1 (b) {sys2.name} G={spec.groups} B={cols} omega={w:g}: rows k>=1 e = '
                 f'{e_int:.3e}, inlet rows {e_in:.3e} of max|b| (term max '
                 f'{np.abs(closed).max():.3e})')
            assert e_int <= 1e-12, e_int
            assert e_in <= 1e-12, e_in
            # the inlet term is not negligible: the mixed weights' change is in b
            assert np.abs(closed).max() > 1e-6 * np.abs(b).max()


@pytest.mark.parametrize('spec', [sys_v(32, 'mixed'), sys_v(32, 'channel'), sys_v(32, 'open'),
                                  SYS_V2, SYS_G], ids=['Vm', 'Vc', 'Vo', 'V2', 'G'])
def test_fl1c_none_bitwise_and_conserved_combination(spec):
    sys2 = build(spec)
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    assert np.array_equal(x0, own_x0(sys2))
    for cols in _sets(spec):
        B, R_, A, AB, AR = own_sets(spec, cols)
        # the omega-independent part: a mixed inlet at omega = 0 (omega is required there)
        om0 = (0.0,) if spec.inlet == 'mixed' else ()
        none = vn.channel_flow_forcing(sys2, flw('none', cols), *om0)
        ref_none = -(fv2d.block_velocity_derivative(sys2, 0.0, B) @ x0)
        assert none['b'].dtype == complex and none['b'].shape == (sys2.n_unknowns,)
        assert np.array_equal(none['b'], ref_none)
        b_r = -(fv2d.block_velocity_derivative(sys2, 0.0, R_) @ x0)
        cons = vn.channel_flow_forcing(sys2, flw('conserved', cols), *om0)
        ref = ref_none - (AB / AR) * b_r
        e = _e(cons['b'], ref)
        emit(f'FL1 (c) {sys2.name} B={cols}: conserved e = {e:.3e}')
        assert e <= 1e-14, e
        # the same combination and the own forcing at omega > 0
        for w in OMEGA_FOUR if spec.inlet == 'mixed' else ():
            none_w, rest_w, cons_w = (
                vn.channel_flow_forcing(sys2, src, w)['b']
                for src in (flw('none', cols), flw('none', tuple(R_.tolist())),
                            flw('conserved', cols)))
            e_w = max(_e(cons_w, none_w - (AB / AR) * rest_w),
                      _e(none_w, own_forcing(spec, 'none', cols, w)),
                      _e(cons_w, own_forcing(spec, 'conserved', cols, w)))
            emit(f'FL1 (c) {sys2.name} B={cols} omega={w:g}: conserved e = {e_w:.3e}')
            assert e_w <= 1e-14, (w, e_w)
        # neutron rows exactly zero; source_c is b's precursor part
        phi_part, c_part = own_unpack_c(sys2, cons['b'])
        assert np.all(phi_part == 0.0)
        assert cons['source_c'].shape == (sys2.C, sys2.nx, sys2.nz)
        assert np.array_equal(cons['source_c'], c_part)
        assert np.array_equal(none['source_c'], own_unpack_c(sys2, none['b'])[1])
        # the summary
        assert cons['columns'] == tuple(int(c) for c in B)
        assert cons['rest_columns'] == tuple(int(c) for c in R_)
        assert np.array_equal(cons['areas'], A) or _e(cons['areas'], A) <= 1e-15
        assert abs(cons['area_set'] - AB) <= 1e-14 * AB
        assert abs(cons['area_rest'] - AR) <= 1e-14 * AR
        assert abs(cons['conserved_coefficient'] - AB / AR) <= 1e-14 * AB / AR
        assert none['conserved_coefficient'] is None
        assert none['redistribution'] == 'none' and cons['redistribution'] == 'conserved'
        assert np.array_equal(cons['weights'], vn.channel_flow_weights(sys2, flw('conserved', cols)))
        assert np.array_equal(none['weights'], vn.channel_flow_weights(sys2, flw('none', cols)))
        assert cons['max_abs_b'] == float(np.abs(cons['b']).max())
        assert isinstance(cons['definition'], str) and 'block_velocity_derivative' in cons['definition']


def own_weights(spec: Spec, redistribution, columns):
    B, R_, A, AB, AR = own_sets(spec, columns)
    c = np.zeros(spec.nx)
    c[B] = 1.0
    if redistribution == 'conserved':
        c[R_] = -AB / AR
    return c, A, AB


@pytest.mark.parametrize('spec', [SYS_G, sys_v(32)], ids=['G', 'V'])
def test_fl1d_weights(spec):
    sys2 = build(spec)
    for cols in _sets(spec) + [tuple(range(5, 12))]:
        for red in REDISTRIBUTIONS:
            c = vn.channel_flow_weights(sys2, flw(red, cols))
            ref, A, AB = own_weights(spec, red, cols)
            assert c.shape == (spec.nx,)
            e = _e(c, ref)
            assert e <= 1e-15, (red, cols, e)
            if red == 'conserved':
                s = abs(float(np.sum(c * A)))
                assert s <= 1e-14 * AB, (cols, s)
            else:
                assert np.array_equal(c, ref)


def test_fl1d_graded_areas_differ_from_column_count():
    """On SYS-G the conserved coefficient A_B/A_R differs from 1/(n_x - 1)
    and from dz/(n_z - 1)-based counts (the areas are the x widths)."""
    c = vn.channel_flow_weights(build(SYS_G), flw('conserved', (16,)))
    A = np.diff(graded_edges(32))
    assert abs(c[0] - (-A[16] / (A.sum() - A[16]))) <= 1e-15
    assert abs(c[0] - (-1.0 / 31.0)) > 1e-3


# ===========================================================================
# FL2 adjoint = forward
# ===========================================================================

FL2_SPECS = [sys_v(32, 'mixed'), sys_v(32, 'channel'), sys_v(32, 'open'), SYS_V2]


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('spec', FL2_SPECS, ids=['Vm', 'Vc', 'Vo', 'V2'])
def test_fl2_adjoint_equals_own_forward(spec, red):
    sys2 = build(spec)
    dets = dv(spec, with_elec=True)
    cols = (spec.i_b,)
    om = np.array(OMEGA_FL)
    res = vn.channel_flow_transfers(sys2, dets, flw(red, cols), om)
    ref, y0 = own_forward(spec, dets, red, cols, om)
    assert res['h'].shape == (om.size, len(dets))
    assert res['method'] == 'adjoint'
    e = _e_per(res['h'], ref)
    emit(f'FL2 {sys2.name} G={spec.groups} {red}: adjoint vs own forward max e = {e.max():.3e}')
    assert np.all(e <= 1e-12), e
    assert _e(res['y0'], y0) <= 1e-14
    fwd = vn.channel_flow_transfers(sys2, dets, flw(red, cols), om, method='forward')
    e2 = _e_per(fwd['h'], res['h'])
    assert np.all(e2 <= 1e-12), e2
    assert fwd['method'] == 'forward'
    assert fwd['backward_error'].shape == (om.size,)
    assert res['backward_error'].shape == (om.size, len(dets))
    # the electronics detector is b75 times E (exactly the own E, to roundoff)
    j, je = 1, len(dets) - 1
    E = own_electronics(om, **ELEC)
    assert np.max(np.abs(res['h'][:, je] - res['h'][:, j] * E) / np.abs(res['h'][:, je])) <= 1e-13


def test_fl2_own_normalization_and_absolute_detectors():
    """An 'absolute' detector reads r . x without 1/y0; 'own' divides."""
    spec = sys_v(32, 'mixed')
    sys2 = build(spec)
    e = spec.edges()
    lo, hi = float(e[16]), float(e[17])
    a = modal.InCoreDetector('abs', modal.transverse_window(lo, hi), 'window', z_lo_cm=72.5,
                             z_hi_cm=77.5)
    o = modal.InCoreDetector('own', modal.transverse_window(lo, hi), 'window', z_lo_cm=72.5,
                             z_hi_cm=77.5, normalization='own')
    om = np.array([0.3, 3.0])
    res = vn.channel_flow_transfers(sys2, [a, o], flw('none', (16,)), om)
    y0 = fv2d.detector_rows(sys2, [a])[0] @ own_x0(sys2)
    assert abs(res['y0'][0] - y0) <= 1e-14 * abs(y0)
    assert _e(res['h'][:, 1], res['h'][:, 0] / y0) <= 1e-13
    ref, _ = own_forward(spec, [a], 'none', (16,), om)
    assert _e(res['h'][:, 0], ref[:, 0]) <= 1e-12


# ===========================================================================
# FL3 one-dimensional reduction
# ===========================================================================

def red32(inlet):
    return Spec('RED', inlet, 32)


def one_d_solve(sys2, inlet, omega, source_c_col, source_inlet=None):
    """Own 1-D FV solve of column 0's forcing: returns the flux (n,)."""
    med, pre = medium(1)
    n = sys2.nz
    zm = slab_1d(H, n)
    nsf = float(sys2.critical_nu_sigma_f[0])
    loop = None if inlet == 'open' else TAU
    A = flowing.coupled_block_arrays(zm, np.full((1, n), 1.0), np.full((1, n), med['v']),
                                     np.full((1, n), 0.01), np.full((1, n), nsf), 20.0, pre,
                                     float(omega), loop, R_INLET[inlet], np.zeros((1, 1)),
                                     'zero_flux', 'zero_flux', groups=1,
                                     chi_prompt=np.ones((1, n)))
    rhs = np.zeros(2 * n, dtype=complex)
    rhs[n:] = source_c_col
    if source_inlet is not None:
        rhs[n] += (20.0 / (H / n)) * source_inlet
    x = spla.spsolve(sp.csc_matrix(A, dtype=complex), rhs)
    return x[:n]


def overlap(n, lo=47.5, hi=52.5, L=H):
    e = L * np.arange(n + 1) / n
    return np.clip(np.minimum(e[1:], hi) - np.maximum(e[:-1], lo), 0.0, None)


@functools.lru_cache(maxsize=None)
def kappa1(spec: Spec, omega: float) -> float:
    A = build(spec).block(omega).toarray()
    return float(np.linalg.norm(A, 1) * np.linalg.norm(np.linalg.inv(A), 1))


@pytest.mark.parametrize('inlet', INLETS)
def test_fl3_one_dimensional_reduction(inlet):
    spec = red32(inlet)
    sys2 = build(spec)
    src = flw('none', tuple(range(32)))
    om = np.array(OMEGA_FL)
    res = vn.channel_flow_transfers(sys2, [u50()], src, om)
    ov = overlap(32)
    phi0 = sys2.phi0[0, 0, :]
    den = ov @ phi0
    for i, w in enumerate(om):
        f = vn.channel_flow_forcing(sys2, src, float(w))
        phi = one_d_solve(sys2, inlet, w, f['source_c'][:, 0, :].ravel())
        h1 = (ov @ phi) / den
        e = abs(res['h'][i, 0] - h1) / abs(h1)
        k1 = kappa1(spec, float(w))
        bound = max(1e-12, 10.0 * k1 * EPS)
        # reported: the 1-D source of velocity_forcing_fv (default path)
        _, bc, qin = perturbations.velocity_forcing_fv(
            slab_1d(H, 32), phi0[None, :], sys2.c0[:, 0, :], 1.0, sys2.precursors, 20.0,
            sys2.critical_nu_sigma_f, k=0.0, omega=float(w),
            loop_time_s=None if inlet == 'open' else TAU, return_fraction=R_INLET[inlet])
        phi_fv = one_d_solve(sys2, inlet, w, np.asarray(bc).ravel(), np.asarray(qin)[0])
        e_fv = abs(res['h'][i, 0] - (ov @ phi_fv) / den) / abs(h1)
        emit(f'FL3 RED32 {inlet} omega={w:g}: e = {e:.3e}, bound {bound:.3e} '
              f'(kappa_1 {k1:.3e}, margin {bound / max(e, 1e-300):.0f}x); '
              f'reported velocity_forcing_fv route e = {e_fv:.3e}')
        assert e <= bound, (w, e, bound)
    # the 2-D response is uniform in x: every column reads the same
    det_cols = [modal.InCoreDetector(f'c{j}', modal.transverse_window(W * j / 32, W * (j + 1) / 32),
                                     'window', z_lo_cm=47.5, z_hi_cm=52.5, normalization='own')
                for j in (0, 13, 31)]
    hc = vn.channel_flow_transfers(sys2, det_cols, src, np.array([1.0]))['h'][0]
    assert np.max(np.abs(hc - hc[0])) <= 1e-10 * abs(hc[0])


# ===========================================================================
# FL4 linearity
# ===========================================================================

def test_fl4_linearity():
    spec = sys_v(32, 'mixed')
    sys2 = build(spec)
    dets = dv(spec)
    om = np.array(OMEGA_FOUR)
    singles = np.stack([vn.channel_flow_transfers(sys2, dets, flw('none', (i,)), om)['h']
                        for i in range(32)])
    allc = vn.channel_flow_transfers(sys2, dets, flw('none', tuple(range(32))), om)['h']
    scale = np.abs(singles).sum(axis=0).max(axis=1)            # (F,) max_d sum_terms
    d1 = np.abs(singles.sum(axis=0) - allc).max(axis=1) / scale
    B, R_, A, AB, AR = own_sets(spec, (16,))
    hb = singles[16]
    hr = vn.channel_flow_transfers(sys2, dets, flw('none', tuple(R_.tolist())), om)['h']
    hc = vn.channel_flow_transfers(sys2, dets, flw('conserved', (16,)), om)['h']
    terms = np.abs(hb) + (AB / AR) * np.abs(hr)
    d2 = np.abs(hc - (hb - (AB / AR) * hr)).max(axis=1) / terms.max(axis=1)
    emit(f'FL4: sum of single columns vs all: {d1.max():.3e}; conserved vs combination '
          f'{d2.max():.3e} (term scale)')
    assert np.all(d1 <= 1e-13), d1
    assert np.all(d2 <= 1e-13), d2
    # the redistribution matters: conserved differs from none by far more
    assert np.max(np.abs(hc - hb)) > 1e-6 * np.abs(hb).max()


# ===========================================================================
# FL5 accuracy against the exact 1-D reference
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _crit_medium(inlet):
    med, pre = medium(1)
    med = dict(med, sigma_a=0.01)
    loop = None if inlet == 'open' else TAU
    nsf = flowing.critical_nu_sigma_f(med, pre, H, loop, 1.0, left='zero_flux',
                                      right='zero_flux')
    return dict(med, nu_sigma_f=float(nsf)), pre, loop


@functools.lru_cache(maxsize=None)
def _exact(inlet_key, nz):
    """h_exact at OMEGA_REDZ for the loop ('loop') or open ('open') slab."""
    med, pre, loop = _crit_medium('open' if inlet_key == 'open' else 'channel')
    mesh = slab_1d(H, nz)
    ov = overlap(nz)
    st = flowing.static_reference_cell_averages(med, pre, H, loop, 1.0, mesh, sigma_a=0.01,
                                                left='zero_flux', right='zero_flux')
    den = ov @ np.asarray(st['phi0']).ravel()
    out = []
    for w in OMEGA_REDZ:
        pr = flowing.propagating_reference_cell_averages(
            med, pre, mesh, w, loop, 1.0, {'u': 1.0}, k=0.0, sigma_a=0.01,
            left='zero_flux', right='zero_flux')
        out.append((ov @ np.asarray(pr['phi']).ravel()) / den)
    return np.array(out)


def redz(inlet, nz):
    return Spec('RED', inlet, 2, nz=nz, r=1.0)


@pytest.mark.parametrize('inlet', INLETS)
def test_fl5_accuracy_against_exact_reference(inlet):
    errs = {}
    for nz in (128, 256, 512):
        sys2 = build(redz(inlet, nz))
        h = vn.channel_flow_transfers(sys2, [u50()], flw('none', (0, 1)),
                                      np.array(OMEGA_REDZ))['h'][:, 0]
        ex = _exact('open' if inlet == 'open' else 'loop', nz)
        errs[nz] = np.abs(h - ex) / np.abs(ex)
    for i, w in enumerate(OMEGA_REDZ):
        e128, e256, e512 = errs[128][i], errs[256][i], errs[512][i]
        emit(f'FL5 {inlet} omega={w:g}: e(128) {e128:.4e}, e(256) {e256:.4e}, '
              f'e(512) {e512:.4e}; order log2(e256/e512) = {math.log2(e256 / e512):.3f}')
        assert e512 <= 2e-2, (w, e512)
        assert e512 < e256 < e128, (w, e128, e256, e512)


# ===========================================================================
# FL6 CSD and records plumbing
# ===========================================================================

def lf_h(omega):
    """L-F synthetic transfers (F, 4): a_d/(1 + 0.5 i omega)."""
    return np.asarray(LF_A)[None, :] / (1.0 + 0.5j * np.asarray(omega))[:, None]


def stand_in(name='blk', psd=None):
    return vn.localized_source(name, kind='absorber',
                               psd=vn.lorentzian_psd(1.0, 1.0) if psd is None else psd,
                               amplitude_unit='cm/s', shape='window', x_lo_cm=0.0, x_hi_cm=1.0)


def band_grid(fs=FS, n=N):
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    bins = np.flatnonzero((f >= BAND_HZ[0]) & (f <= BAND_HZ[1]))
    return bins, f[bins], TWO_PI * f[bins]


def lorentz(level, tau, omega):
    return level / (1.0 + (np.asarray(omega) * tau) ** 2)


def noise_from(h, s_q):
    apsd = s_q[:, None] * (h.real ** 2 + h.imag ** 2)
    return np.diag(1.0e-3 * apsd.max(axis=0)).astype(complex)


def _seed(entropy, index):
    return np.random.SeedSequence(entropy).spawn(R)[index]


def _arrays_equal(a: dict, b: dict):
    keys = [k for k, v in b.items() if isinstance(v, np.ndarray)]
    assert keys
    for k in keys:
        assert k in a and isinstance(a[k], np.ndarray), k
        assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, k
        assert np.array_equal(a[k], b[k]), k
    return keys


def test_fl6a_csd_equals_stand_in():
    om = np.array(OMEGA_Q)
    h = lf_h(om)
    src = flw('conserved', (16,))
    res = vn.localized_csd(h[None], [src], om)
    ref = vn.localized_csd(h[None], [stand_in()], om)
    assert np.array_equal(res['S_y'], ref['S_y'])
    assert np.array_equal(res['S_q'][:, 0], src.psd_column(om))
    _arrays_equal(res, ref)
    assert res['sources'] == ('blk',)
    # the S_y is S_q h h^H (own)
    own = lorentz(1.0, 1.0, om)[:, None, None] * h[:, :, None] * h.conj()[:, None, :]
    assert _e(res['S_y'], own) <= 1e-14
    # with detector noise, and with a second (localized) source
    s_e = noise_from(h, lorentz(1.0, 1.0, om))
    two = vn.localized_csd(np.stack([h, 0.5 * h]), [src, stand_in('other')], om, noise_csd=s_e)
    two_ref = vn.localized_csd(np.stack([h, 0.5 * h]), [stand_in(), stand_in('other')], om,
                               noise_csd=s_e)
    assert np.array_equal(two['S_y'], two_ref['S_y'])


def test_fl6a_csd_on_channel_flow_transfers():
    """The plumbing on transfers of the module itself (SYS-V 32^2 mixed)."""
    spec = sys_v(32)
    om = np.array([0.3, 3.0])
    src = flw('conserved', (16,))
    h = vn.channel_flow_transfers(build(spec), dv(spec), src, om)['h']
    res = vn.localized_csd(h[None], [src], om)
    ref = vn.localized_csd(h[None], [stand_in()], om)
    assert np.array_equal(res['S_y'], ref['S_y'])


@pytest.mark.parametrize('index', (0, 1))
def test_fl6b_records_equal_stand_in(index):
    bins, f_b, om_b = band_grid()
    assert bins.size == 4873
    h = lf_h(om_b)
    s_e = noise_from(h, lorentz(1.0, 1.0, om_b))
    src = flw('conserved', (16,))
    res = vn.localized_records(h[None], [src], FS, N, BAND_HZ, _seed(ENTROPY_LF, index),
                               noise_csd_band=s_e)
    ref = vn.localized_records(h[None], [stand_in()], FS, N, BAND_HZ, _seed(ENTROPY_LF, index),
                               noise_csd_band=s_e)
    keys = _arrays_equal(res, ref)
    assert 'x' in keys and 'S_aug' in keys
    assert res['channels'] == ('q:blk', 0, 1, 2, 3) == ref['channels']
    assert res['units'][0] == 'cm/s' and res['units'] == ref['units']
    assert res['source_channels'] == (0,) and res['detector_channels'] == (1, 2, 3, 4)
    assert res['factor'] == 'cholesky'
    assert res['x'].shape == (5, N)


def test_fl6b_records_two_sources_with_flow():
    """A FlowSource beside a LocalizedSource: channel order and units."""
    bins, f_b, om_b = band_grid(FS, 2 ** 10)
    h = lf_h(om_b)
    s_e = noise_from(h, lorentz(1.0, 1.0, om_b))
    hs = vn.localized_source('hs', kind='hot_spot', psd=vn.lorentzian_psd(1.0, 5.0),
                             amplitude_unit='K', shape='window', x_lo_cm=0.0, x_hi_cm=1.0)
    res = vn.localized_records(np.stack([h, 0.3 * h]), [hs, flw('none', (3,))], FS, 2 ** 10,
                               BAND_HZ, 7, noise_csd_band=s_e)
    assert res['channels'][:2] == ('q:hs', 'q:blk')
    assert res['units'][:2] == ('K', 'cm/s')


# ===========================================================================
# FL9 API and refusals
# ===========================================================================

def test_fl9_flow_source_construction_and_storage():
    s = vn.flow_source('q1', psd=2.0, columns=[7, 2, 5], redistribution='none')
    assert isinstance(s, vn.FlowSource)
    assert s.columns == (2, 5, 7) and all(type(c) is int for c in s.columns)
    s2 = vn.flow_source('q2', psd=vn.lorentzian_psd(1.0, 1.0),
                        columns=np.array([4, 1], dtype=np.int32), redistribution='conserved')
    assert s2.columns == (1, 4)
    s3 = vn.flow_source('q3', psd=1.0, columns=(np.int64(0),), redistribution='none')
    assert s3.columns == (0,)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.columns = (1,)
    assert s.kind == 'flow' and s.amplitude_unit == 'cm/s'
    assert vn.FLOW_REDISTRIBUTIONS == ('none', 'conserved')
    # direct construction runs the same validation
    with pytest.raises(ValueError):
        vn.FlowSource('x', 1.0, (1, 1), 'none')


def test_fl9_psd_column():
    om = np.array([0.05, 0.3, 1.0, 7.0, 30.0])
    s = flw('none', (1,), psd=vn.lorentzian_psd(2.5, 0.4))
    col = s.psd_column(om)
    assert col.shape == (5,)
    assert np.max(np.abs(col - lorentz(2.5, 0.4, om)) / lorentz(2.5, 0.4, om)) <= 1e-15
    white = flw('none', (1,), psd=3.0)
    assert np.array_equal(white.psd_column(om), np.full(5, 3.0))
    with pytest.raises(ValueError):
        s.psd_column(np.array([0.0, 1.0]))


@pytest.mark.parametrize('kwargs, match', [
    (dict(columns=(1, 1)), 'distinct'),
    (dict(columns=()), 'empty'),
    (dict(columns=(True,)), 'columns'),
    (dict(columns=(np.bool_(True),)), 'columns'),
    (dict(columns=(1.0,)), 'columns'),
    (dict(columns=(2, 3.0)), 'columns'),
    (dict(columns=('a',)), 'columns'),
    (dict(columns=(-1,)), 'columns'),
    (dict(columns=3), 'columns'),
    (dict(columns='12'), 'columns'),
    (dict(columns=np.array([[1, 2]])), 'columns'),
    (dict(redistribution='partial'), 'redistribution'),
    (dict(redistribution=None), 'redistribution'),
    (dict(psd=-1.0), 'psd'),
    (dict(psd=float('nan')), 'psd'),
    (dict(psd='lorentzian'), 'psd'),
    (dict(psd=None), 'psd'),
    (dict(name=''), 'name'),
    (dict(name=3), 'name'),
])
def test_fl9_flow_source_refusals(kwargs, match):
    args = dict(name='q', psd=1.0, columns=(1,), redistribution='none')
    args.update(kwargs)
    name = args.pop('name')
    with pytest.raises(ValueError, match=match):
        vn.flow_source(name, **args)


def test_fl9_redistribution_has_no_default_and_keywords_only():
    with pytest.raises(TypeError):
        vn.flow_source('q', psd=1.0, columns=(1,))
    with pytest.raises(TypeError):
        vn.flow_source('q', 1.0, (1,), 'none')


@functools.lru_cache(maxsize=None)
def _rz_system():
    med, pre = medium(1)
    return fv2d.system_2d(fv2d.grid_rz(50.0, 100.0, 8, 8), 20.0, 'open', med, pre,
                          verified_band_rad_s=BAND)


@functools.lru_cache(maxsize=None)
def _no_family_system():
    med, _ = medium(1)
    return fv2d.system_2d(fv2d.grid_xz(W, H, 8, 8), 20.0, 'open', med, [],
                          verified_band_rad_s=BAND)


def _calls(sys2, src, dets=None, om=(1.0,)):
    dets = [u50()] if dets is None else dets
    return [lambda: vn.channel_flow_weights(sys2, src),
            lambda: vn.channel_flow_forcing(sys2, src),
            lambda: vn.channel_flow_transfers(sys2, dets, src, np.array(om))]


def test_fl9_system_refusals():
    src = flw('none', (1,))
    for bad in (None, 'sys', ns, build(sys_v(32)).grid):
        for call in _calls(bad, src):
            with pytest.raises(ValueError, match='System2D'):
                call()
    for call in _calls(_rz_system(), src):
        with pytest.raises(ValueError, match='x-z'):
            call()
    # no critical state: forcing and transfers refused, weights need none
    sup = build(Spec('V', 'mixed', 32, nu_scale=0.9))
    assert sup.phi0 is None
    w = vn.channel_flow_weights(sup, flw('conserved', (16,)))
    assert w[16] == 1.0
    for call in _calls(sup, src)[1:]:
        with pytest.raises(ValueError, match='critical state'):
            call()
    # no precursor family: the forcing would be zero
    for call in _calls(_no_family_system(), src)[1:]:
        with pytest.raises(ValueError, match='precursor'):
            call()


def test_fl9_column_range_and_conserved_rest_refusals():
    sys2 = build(sys_v(32))
    for cols in ((32,), (31, 32), (0, 40)):
        for call in _calls(sys2, flw('none', cols)):
            with pytest.raises(ValueError, match='outside'):
                call()
    # the last and first columns are accepted
    assert vn.channel_flow_weights(sys2, flw('none', (0, 31)))[[0, 31]].tolist() == [1.0, 1.0]
    allc = tuple(range(32))
    for call in _calls(sys2, flw('conserved', allc)):
        with pytest.raises(ValueError, match='conserved'):
            call()
    # 'none' with every column is accepted
    assert np.array_equal(vn.channel_flow_weights(sys2, flw('none', allc)), np.ones(32))
    # one column left over is enough for 'conserved'
    c = vn.channel_flow_weights(sys2, flw('conserved', tuple(range(31))))
    assert c[31] == -31.0 or abs(c[31] + 31.0) <= 1e-13


def test_fl9_source_detector_method_omega_refusals():
    sys2 = build(sys_v(32))
    src = flw('none', (16,))
    loc = stand_in()
    for fn in (lambda s: vn.channel_flow_weights(sys2, s),
               lambda s: vn.channel_flow_forcing(sys2, s),
               lambda s: vn.channel_flow_transfers(sys2, [u50()], s, np.array([1.0]))):
        with pytest.raises(ValueError, match='FlowSource'):
            fn(loc)
        with pytest.raises(ValueError, match='FlowSource'):
            fn('blk')
    nsd = ns.Detector('d', 'window', x_lo_cm=70.0, x_hi_cm=80.0, normalization='own')
    for dets in ([nsd], [], [u50(), nsd], 'u50', u50(), 5, [u50(), u50()]):
        with pytest.raises(ValueError, match='detector'):
            vn.channel_flow_transfers(sys2, dets, src, np.array([1.0]))
    for method in ('lu', 'Adjoint', None, ''):
        with pytest.raises(ValueError, match='method'):
            vn.channel_flow_transfers(sys2, [u50()], src, np.array([1.0]), method=method)
    # refused up front, naming the input (not by a later solve at that omega)
    for method in ('adjoint', 'forward'):
        for om in ([0.0], [-1.0], [1.0, 0.0], [float('nan')], [float('inf')], [],
                   [[1.0, 2.0]]):
            with pytest.raises(ValueError, match='omega_rad_s'):
                vn.channel_flow_transfers(sys2, [u50()], src, np.array(om), method=method)


def test_fl9_flags_and_record():
    spec = sys_v(32, 'mixed')
    sys2 = build(spec)
    rec = fv2d.advected_omega_res(sys2)
    per = np.array(rec['per_column_rad_s'])
    lo, hi = float(per.min()), float(per.max())
    assert rec['omega_res_rad_s'] == lo and hi > 1.2 * lo
    om = np.array([0.5 * lo, 0.95 * lo, 1.05 * lo, math.sqrt(lo * hi), 2.0 * hi, 0.1, 1.0,
                   2.0e+3])
    om.sort()
    for method in ('adjoint', 'forward'):
        res = vn.channel_flow_transfers(sys2, [u50()], flw('none', (16,)), om, method=method)
        own = om > lo
        assert res['advected_above_omega_res'].dtype == bool
        assert np.array_equal(res['advected_above_omega_res'], own)
        assert own.any() and (~own).any()
        assert res['advected_omega_res'] == rec
        assert res['exact_route_checked'].shape == om.shape
        assert res['exact_route_checked'].dtype == bool and not res['exact_route_checked'].any()
        assert res['exact_route_note'] == EXACT_NOTE
        assert np.array_equal(res['below_verified_band'], om < BAND[0])
        assert np.array_equal(res['above_verified_band'], om > BAND[1])
        assert tuple(res['verified_band_rad_s']) == BAND
        assert np.array_equal(res['omega_rad_s'], om)
        assert np.max(np.abs(res['f_hz'] - om / TWO_PI) / (om / TWO_PI)) <= 1e-15
    # the card's note: on SYS-V the slowest column's bound lies below 0.1 rad/s
    assert lo < 0.1


def test_fl9_transfer_record_contents():
    spec = sys_v(32, 'mixed')
    sys2 = build(spec)
    dets = dv(spec)
    src = flw('conserved', (16,))
    res = vn.channel_flow_transfers(sys2, dets, src, np.array([1.0, 2.0]))
    f, f2 = (vn.channel_flow_forcing(sys2, src, w) for w in (1.0, 2.0))
    assert 'omega_rad_s' not in res['forcing']
    assert 'b' not in res['forcing'] and 'source_c' not in res['forcing']
    for k in ('weights', 'areas'):
        assert np.array_equal(res['forcing'][k], f[k]), k
    for k in ('columns', 'rest_columns', 'area_set', 'area_rest', 'conserved_coefficient',
              'redistribution', 'definition'):
        assert res['forcing'][k] == f[k], k
    assert res['forcing']['max_abs_b'] == max(f['max_abs_b'], f2['max_abs_b'])
    assert res['source'] == src.describe()
    assert [d['name'] for d in res['detectors']] == ['b25', 'b75', 'f75', 'R75']
    assert res['system'] == sys2.describe()
    assert len(res['units']) == 4 and all('cm/s' in u for u in res['units'])
    assert res['backward_error_axes'] == ('f', 'detector')
    assert np.all(res['backward_error'] <= 1e-12)
    assert isinstance(res['definition'], str) and 'A(omega)^{-T}' in res['definition']


def test_fl9_describe_and_conventions():
    s = flw('conserved', (16, 3))
    d = s.describe()
    assert d['name'] == 'blk'
    assert d['transport_law']['status'] == 'grounded'
    assert 'fv2d' in d['transport_law']['grounding']
    for k in ('strength', 'spectrum', 'channel', 'redistribution'):
        assert d[k]['status'] == 'labeled assumption', k
    assert d['channel']['columns'] == [3, 16]
    assert d['redistribution']['value'] == 'conserved'
    assert d['amplitude_unit']['value'] == 'cm/s'
    lit = d['literature']
    assert 'chvala-2024-msrr-ssl.md' in lit['ssl']
    assert 'pazsit-2009-ssm2009-38.md' in lit['ssm09']
    assert 'dykin-2016-ane90.md' in lit['ane90']
    assert isinstance(d['model'], str) and d['model']
    assert vn.flow_source('n', psd=1.0, columns=(1,), redistribution='none').describe()[
        'redistribution']['value'] == 'none'
    conv = vn.conventions()
    for k in ('flow_source', 'flow_weights', 'flow_forcing', 'flow_transfer', 'flow_records'):
        assert isinstance(conv[k], str) and conv[k], k
    assert "'q:<name>'" in conv['flow_records'] and 'cm/s' in conv['flow_records']
    assert EXACT_NOTE in conv['flow_transfer']
    for name in ('FLOW_REDISTRIBUTIONS', 'FlowSource', 'flow_source', 'channel_flow_weights',
                 'channel_flow_forcing', 'channel_flow_transfers'):
        assert name in vn.__all__, name
        assert hasattr(vn, name), name


def test_fl9_check_sources_accepts_flow_and_unique_names():
    om = np.array([1.0, 2.0])
    h = lf_h(om)
    with pytest.raises(ValueError, match='unique|duplicate|names'):
        vn.localized_csd(np.stack([h, h]), [flw('none', (1,)), stand_in('blk')], om)
    res = vn.localized_csd(h[None], flw('none', (1,)), om)     # a single source
    assert res['sources'] == ('blk',)


def test_fl9_fresh_import_loads_no_solver():
    code = (
        'import sys\n'
        'import msrnoise.void_noise\n'
        'bad = sorted(m for m in sys.modules if m in {"msrnoise.flowing", "msrnoise.noise_sim",'
        ' "msrnoise.noise_field", "msrnoise.modal", "msrnoise.feedback",'
        ' "msrnoise.time_domain", "msrnoise.fv2d"} or m == "msrnoise.inverse"'
        ' or m.startswith("msrnoise.inverse."))\n'
        'print("OK" if not bad else f"FOUND: {bad}")\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env,
                          cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == 'OK', proc.stdout


# ===========================================================================
# FL7 statistical family (full)
# ===========================================================================

def t_crit(r: int, m: int) -> float:
    p = -np.expm1(np.log1p(-FAMILY_ALPHA) / m)
    return float(scipy.stats.t.ppf(1.0 - p / 2.0, r - 1))


def own_s_aug(h, s_q, s_e):
    """S_aug = S_q k k^H + (0 (+) S_e), k = (1; h), one source."""
    f, d = h.shape
    k = np.concatenate([np.ones((f, 1), dtype=complex), h], axis=1)
    out = s_q[:, None, None] * (k[:, :, None] * k.conj()[:, None, :])
    out[:, 1:, 1:] += s_e
    return out


@functools.lru_cache(maxsize=None)
def _fs_transfers():
    bins, f_b, om_b = band_grid()
    spec = sys_v(32, 'mixed')
    t0 = time.perf_counter()
    res = vn.channel_flow_transfers(build(spec), dv(spec), flw('conserved', (16,)), om_b)
    emit(f'F-S transfers at {om_b.size} bins: {time.perf_counter() - t0:.1f} s')
    return res['h']


@functools.lru_cache(maxsize=None)
def _campaign():
    bins, f_b, om_b = band_grid()
    h = _fs_transfers()
    s_q = lorentz(1.0, 1.0, om_b)
    s_e = noise_from(h, s_q)
    s_aug = own_s_aug(h, s_q, s_e)
    e_var = np.real(s_aug).sum(axis=0) * (FS / N)
    fk = np.fft.rfftfreq(M, d=1.0 / FS)
    ks = np.arange(1, M // 2)
    ks = ks[(fk[ks] >= BAND_HZ[0]) & (fk[ks] <= BAND_HZ[1])]
    ew = sy.expected_welch(s_aug, FS, N, M, BAND_HZ)
    cs, shat = [], []
    src = flw('conserved', (16,))
    t0 = time.perf_counter()
    for ss in np.random.SeedSequence(ENTROPY_FS).spawn(R):
        res = vn.localized_records(h[None], [src], FS, N, BAND_HZ, ss, noise_csd_band=s_e)
        x = res['x']
        cs.append(x @ x.T / N)
        shat.append(sy.welch_csd(x, FS, M)['S_hat'][ks])
    wall = time.perf_counter() - t0
    return dict(C=np.stack(cs), Shat=np.stack(shat), E_var=e_var, E_welch=ew['E'][ks], ks=ks,
                wall=wall, s_aug=s_aug, res0=res)


def var_t(c, e_var):
    p = c.shape[1]
    iu = np.triu_indices(p)
    smp = c[:, iu[0], iu[1]]
    sd = smp.std(axis=0, ddof=1)
    t = (smp.mean(axis=0) - e_var[iu]) / (sd / np.sqrt(c.shape[0]))
    return dict(m=t.size, tcrit=t_crit(c.shape[0], t.size), max_abs_t=float(np.abs(t).max()),
                sd_t=float(t.std(ddof=1)))


def welch_t(shat, e, ks):
    """Y4: Re of the diagonal, Re and Im of the strict upper triangle; a
    statistic whose seed sd <= 1e-12 sqrt(E_dd E_ee) is excluded (listed)."""
    r, p = shat.shape[0], shat.shape[2]
    edd = np.real(np.einsum('kdd->kd', e))
    cols, exp, thr, labels = [], [], [], []
    for d in range(p):
        cols.append(shat[:, :, d, d].real)
        exp.append(e[:, d, d].real)
        thr.append(edd[:, d])
        labels += [(int(k), d, d, 're') for k in ks]
    for d in range(p):
        for f in range(d + 1, p):
            g = np.sqrt(np.abs(edd[:, d] * edd[:, f]))
            for part, fn in (('re', np.real), ('im', np.imag)):
                cols.append(fn(shat[:, :, d, f]))
                exp.append(fn(e[:, d, f]))
                thr.append(g)
                labels += [(int(k), d, f, part) for k in ks]
    smp = np.concatenate(cols, axis=1)
    exp = np.concatenate(exp)
    thr = np.concatenate(thr)
    sd = smp.std(axis=0, ddof=1)
    excl = sd <= EXCLUDE_RTOL * thr
    keep = ~excl
    t = (smp.mean(axis=0)[keep] - exp[keep]) / (sd[keep] / np.sqrt(r))
    m = int(keep.sum())
    return dict(m=m, tcrit=t_crit(r, m), max_abs_t=float(np.abs(t).max()),
                sd_t=float(t.std(ddof=1)),
                excluded=[labels[i] for i in np.flatnonzero(excl)], n_tests=len(labels))


@full_only
def test_fl7_records_s_aug_and_variance():
    camp = _campaign()
    res0 = camp['res0']
    assert _e_per(res0['S_aug'], camp['s_aug']).max() <= 1e-14
    v = var_t(camp['C'], camp['E_var'])
    emit(f'FL7 L7 F-S: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, m = {v["m"]}, '
          f'sd(t) {v["sd_t"]:.3f}, campaign wall {camp["wall"]:.1f} s')
    assert v['m'] == 15 and round(v['tcrit'], 4) == 4.2719
    assert v['max_abs_t'] <= v['tcrit'], v


@full_only
def test_fl7_welch():
    camp = _campaign()
    assert camp['ks'][0] == 2 and camp['ks'][-1] == 305
    v = welch_t(camp['Shat'], camp['E_welch'], camp['ks'])
    emit(f'FL7 L8 F-S: max|t| = {v["max_abs_t"]:.4f}, t_crit = {v["tcrit"]:.4f}, m = {v["m"]}, '
          f'sd(t) {v["sd_t"]:.3f}, excluded {len(v["excluded"])}: {v["excluded"][:10]}')
    assert v['n_tests'] == 7600
    if v['m'] == 7600:
        assert round(v['tcrit'], 4) == 5.9450
    assert v['max_abs_t'] <= v['tcrit'], (v['max_abs_t'], v['tcrit'], v['m'])


# ===========================================================================
# FL8 reported (full; none judged)
# ===========================================================================

@full_only
@pytest.mark.parametrize('n', (32, 64))
def test_fl8_i_ii_local_against_global(n):
    spec = sys_v(n, 'mixed')
    sys2 = build(spec)
    om = np.array(OMEGA_Q)
    for red in REDISTRIBUTIONS:
        t0 = time.perf_counter()
        h = vn.channel_flow_transfers(sys2, dv(spec), flw(red, (spec.i_b,)), om)['h']
        a = np.abs(h)
        spread = (a.max(axis=1) - a.min(axis=1)) / a.mean(axis=1)
        ph = np.angle(h[:, 1] / h[:, 0])
        emit(f'FL8 (i) {n}^2 {red}: spread ' +
              ', '.join(f'{w:.3g}:{s:.3e}' for w, s in zip(om, spread)))
        emit(f'FL8 (ii) {n}^2 {red}: arg(h_b75/h_b25) ' +
              ', '.join(f'{w:.3g}:{p:+.4f}' for w, p in zip(om, ph)))
        emit(f'FL8 (vii) {n}^2 {red}: {om.size} omegas in {time.perf_counter() - t0:.2f} s')


@full_only
def test_fl8_iii_static_blockage():
    base = build(Spec('V', 'mixed', 32, blocked_factor=1.0))
    y_ref = fv2d.static_readings(base, dv(sys_v(32)))
    for fac in (0.75, 0.5, 0.25):
        s2 = build(Spec('V', 'mixed', 32, blocked_factor=fac))
        y = fv2d.static_readings(s2, dv(sys_v(32)))
        emit(f'FL8 (iii) i_b at {fac:g} of U1: s/s(1.0) - 1 = {s2.nu_scale / base.nu_scale - 1:+.4e}; '
              'readings/ref - 1 = ' + ', '.join(f'{v:+.3e}' for v in y / y_ref - 1))


@full_only
def test_fl8_iv_v_variance_and_flags():
    bins, f_b, om_b = band_grid()
    spec = sys_v(32, 'mixed')
    sys2 = build(spec)
    sub = np.arange(0, om_b.size, 16)
    for red in REDISTRIBUTIONS:
        res = vn.channel_flow_transfers(sys2, dv(spec), flw(red, (16,)), om_b[sub])
        apsd = lorentz(1.0, 1.0, om_b[sub])[:, None] * np.abs(res['h']) ** 2
        var = np.trapezoid(apsd, f_b[sub], axis=0)
        emit(f'FL8 (iv) {red}: band-integrated variance (every 16th bin, trapezoid) ' +
              ', '.join(f'{v:.4e}' for v in var))
        frac = float(np.mean(res['advected_above_omega_res']))
        emit(f'FL8 (v) {red}: advected_omega_res {res["advected_omega_res"]["omega_res_rad_s"]:.4g} '
              f'rad/s; fraction of the sampled band flagged {frac:.3f}')
