"""Checks CF1-CF8 of card TASK-20261025-07 P2d (V9 on the cylinder: the
flow source of P2c on an msrnoise.fv2d r-z system, a ring of radial columns
and an azimuthally localized channel section, in msrnoise.void_noise),
addendum of 2026-11-20, section D, with the owner's defaults of 2026-11-20
(OQ-E1 (a) ring and channel, OQ-E2 (a) ring 3 at half speed, OQ-E5 (a) 2-G
on SYS-R2 only).

References, derived here from the card and not read from the code under
test or the implementer's drivers:

* CF1 (a), (b): the per-column ``perturbations.velocity_forcing`` (shape
  ones, delta_u 1.0, the column's own speed u_i, s nu_sigma_f, the column's
  phi0 and c0) packed in this file's own layout; for a mixed inlet the inlet
  rows' extra term written here with the own annulus areas A_j = pi
  (r_(j+1)^2 - r_j^2): (h_c(omega)/dz_0) u_i sum_j dw_j C0_(c,j,out), dw_j =
  ([j in B] A_j - w_j A_B)/Q, w_j = u_j A_j/Q, h_c(omega) = r exp(-(lambda_c
  + i omega) tau): the weights formed at the outlet reach the inlet one loop
  time later (corrected 2026-12-21, TASK-20261221-02; the references of CF1,
  CF2 and the balances held h_c(0) before, which stays the factor of the
  static inlet concentration). CF1 (c), at omega = 0: -(D_B x0), D_S from
  ``fv2d.block_velocity_derivative(sys2, 0.0, S)``, and b_none(B) - (A_B/A_R) b_none(R) with the own areas. CF1
  (d): -sum_i w_(m,i) D_i^(m) x0 with D_i^(m) the order-m single-column
  derivative and the own weights (``fv2d.rz_source_weights`` and the
  card's 'conserved' transform written here), plus, for a mixed inlet at m
  >= 1, the static inflow + w_(m,i) C0_in,c/dz_0 on the inlet rows (V9c-M2
  as amended by the owner 2026-11-20, REV-2cf6fb5-01: the inlet row (u_i/
  dz_0)(C_(i,0) - C_in) linearized in delta_u; the order-m block of a mixed
  inlet is the open inlet's), C0_in = h_c(0) sum_j W_j C0_(c,j,out) with
  the own flow weights. CF1 (e): the own areas. CF1 (f): every precursor
  row by hand from the upwind rows (u_i/dz)(C_k - C_(k-1)), C_(-1) = C_in,
  linearized about the static state (no fv2d derivative).
* Per-column precursor balances (REV-f332a65-01), with no use of the
  forcing's formula: (a) the forcing integrated over a column telescopes to
  -w_i (C0_out - C0_in) (+ the order-0 mixing-weight term); (b) the
  response that fv2d.solve gives to the module's forcing satisfies, per
  column and family, change of production + change of inflow = change of
  outflow + decay (+ i omega accumulation), orders >= 1 also at omega = 0
  (a steady state), with the static state's own balance as the anchor.
  Systems: SYS-R (three inlets), SYS-R2 (mixed, channel), and SYS-RF
  (SYS-R with two precursor families; mixed, channel).
* CF2: an own forward route per order: the own forcing, its precursor
  part through ``fv2d.solve(..., order=m)`` for cos and sin, the rows and
  azimuth factors of ``fv2d.rz_detector_rows``, y0 from
  ``fv2d.rz_static_readings``, 1/y0 for 'own', the own electronics E = gain
  exp(-i omega delay)/(1 + i omega tau); partial sums at the checkpoints.
* CF3: rotation and mirror of the standoff array (SA order: azimuth a,
  then axial index), sums of the module's own single-column ring transfers
  (term scale, NRH 40).
* CF4: the landed P2c x-z route ``channel_flow_transfers`` on the x-z twin;
  bound max(1e-12, 10 kappa_1 eps), kappa_1 from the dense inverse of the
  order-0 r-z block. Reported (full, CF7 (vi)): the exact 1-D reference of
  P2c's FL5 (``flowing.critical_nu_sigma_f`` with sigma_a 0.01 held,
  ``static_reference_cell_averages``,
  ``propagating_reference_cell_averages(..., {'u': 1.0}, k=0.0)``).
* CF5: the module's own checkpoints at m_max = 128.
* CF6: the same calls with a LocalizedSource stand-in of the same name,
  psd and unit (window [0, 1]).
* CF8: the refusals, the advected flag against ``fv2d.advected_omega_res``,
  a fresh interpreter for the import rule.

Default suite: CF1 and the balances at (15, 32), SYS-R2 and SYS-RF, CF2
and CF4 at the four omegas {0.1, 1, 10, 30} rad/s, CF3, CF5, CF6, CF8 and
the API checks.
CF2 runs a strength-2 covering subset of its grid (15 of 18 cases,
TASK-20261130-01 P4); ``MSRNOISE_TRIM_FULL=1`` runs all 18.
``MSRNOISE_VOID_P2D_FULL=1`` adds CF1 at (30, 64), CF2 (all 18 cases)
and CF4 at the 14 omegas of ``noise_field.OMEGA_Q_RAD_S``, CF5 at (30,
64) and the reported CF7 (values printed and, in full mode, written to a JSON file:
``$MSRNOISE_VOID_P2D_VALUES`` if set, else ``void_p2d_values.json`` in the
pytest basetemp). No test pins a kernel-dependent double.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from msrnoise import flowing, fv2d, modal, perturbations
from msrnoise import noise_field as nf
from msrnoise import noise_sim as ns
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d

FULL = os.environ.get('MSRNOISE_VOID_P2D_FULL') == '1'
# TASK-20261130-01 P4: the umbrella opt-in of the trimmed grids (CF2 only here).
TRIM_FULL = os.environ.get('MSRNOISE_TRIM_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_P2D_FULL=1')

ROOT = Path(__file__).resolve().parents[1]

_VALUES: list[str] = []
_VALUES_PATH: list[Path] = []


def emit(msg: str) -> None:
    """Print a reported value and keep it for the full-mode JSON file."""
    print(msg)
    _VALUES.append(msg)
    if _VALUES_PATH:
        _VALUES_PATH[0].write_text(json.dumps({'full': FULL, 'lines': _VALUES}, indent=1))


@pytest.fixture(scope='session', autouse=True)
def _values_file(tmp_path_factory):
    env = os.environ.get('MSRNOISE_VOID_P2D_VALUES')
    path = Path(env) if env else tmp_path_factory.getbasetemp() / 'void_p2d_values.json'
    if FULL:
        path.parent.mkdir(parents=True, exist_ok=True)
        _VALUES_PATH.append(path)
    yield
    if FULL and _VALUES_PATH:
        _VALUES_PATH[0].write_text(json.dumps({'full': FULL, 'lines': _VALUES}, indent=1))


TWO_PI = 2.0 * np.pi
EPS = np.finfo(float).eps
R_CM = 75.0
H = 100.0
TAU = 8.0
BAND = (0.1, 1.0e3)
INLETS = ('mixed', 'channel', 'open')
R_INLET = {'mixed': 0.9, 'channel': 1.0, 'open': 1.0}
REDISTRIBUTIONS = ('none', 'conserved')
RING_EDGES = (0.0, 30.0, 50.0, 65.0, 75.0)
U4_SPEEDS = (24.0, 22.0, 19.0, 16.0)
ELEC = dict(gain=2.0, time_constant_s=0.05, delay_s=0.01)
M_MAX = 16
CHAN_R, CHAN_A = 57.5, 5.0

OMEGA_FOUR = (0.1, 1.0, 10.0, 30.0)
OMEGA_Q = tuple(nf.OMEGA_Q_RAD_S)
OMEGA_CF = OMEGA_Q if FULL else OMEGA_FOUR

# L-R (records): P2c's L-F grid and synthetic transfers
FS = 16.0
N = 2 ** 14
BAND_HZ = (0.1 / TWO_PI, 30.0 / TWO_PI)
R_SEEDS = 64
ENTROPY_LR = 2026112001
LR_A = (6.0e-3, 5.9e-3, 5.8e-3, 5.7e-3)

EXACT_NOTE = ('no exact route covers a 2-D flow source; CF4 compares the '
              'one-dimensional reduction with the landed x-z route')


# ===========================================================================
# helpers: metrics, media, systems, detectors, sources
# ===========================================================================

def _e(x, ref) -> float:
    x, ref = np.asarray(x, dtype=complex), np.asarray(ref, dtype=complex)
    return float(np.abs(x - ref).max() / np.abs(ref).max())


def _e_per(x, ref) -> np.ndarray:
    return np.array([_e(a, b) for a, b in zip(x, ref)])


# two families (1-G, total beta 0.0064 as C8's one family): the families'
# loop decays and outlet concentrations differ, so a family mix-up is visible
TWO_FAMILIES = ({'beta': 0.0040, 'lambda': 0.0784}, {'beta': 0.0024, 'lambda': 0.4})


def medium(groups: int = 1, families: int = 1):
    key = 'msr_1g_flowing' if groups == 1 else 'msr_2g_flowing'
    m = nf.C8_MEDIA[key]
    if families == 2:
        assert groups == 1
        return dict(m['medium']), [dict(p) for p in TWO_FAMILIES]
    return dict(m['medium']), [dict(p) for p in m['precursors']]


@dataclasses.dataclass(frozen=True)
class Spec:
    """kind 'R' (SYS-R; SYS-R2 with groups=2; ring 3 at speed ring3) or
    'RED' (REDR: (2, nz), uniform 20 cm/s, reflecting wall)."""
    kind: str = 'R'
    inlet: str = 'mixed'
    nr: int = 15
    nz: int = 32
    groups: int = 1
    ring3: float = 9.5
    nu_scale: float | None = None
    families: int = 1

    def edges(self):
        return R_CM * np.arange(self.nr + 1) / self.nr

    def centers(self):
        e = self.edges()
        return 0.5 * (e[:-1] + e[1:])

    def areas(self):
        e = self.edges()
        return math.pi * (e[1:] ** 2 - e[:-1] ** 2)

    def speeds(self):
        if self.kind == 'RED':
            return np.full(self.nr, 20.0)
        sp = (24.0, 22.0, self.ring3, 16.0)
        c = self.centers()
        k = np.searchsorted(np.asarray(RING_EDGES), c, side='right') - 1
        return np.array([sp[i] for i in k], dtype=float)

    def ring3_columns(self):
        c = self.centers()
        return tuple(int(i) for i in np.flatnonzero((c > 50.0) & (c < 65.0)))


def sys_r(inlet='mixed', nr=15, nz=32, groups=1, ring3=9.5):
    return Spec('R', inlet, nr, nz, groups, ring3)


SYS_R2 = Spec('R', 'mixed', 15, 32, groups=2)
SYS_R2_CHANNEL = Spec('R', 'channel', 15, 32, groups=2)
SYS_RF = Spec('R', 'mixed', 15, 32, families=2)       # SYS-R, two families
SYS_RF_CHANNEL = Spec('R', 'channel', 15, 32, families=2)


def redr(inlet, nz=64):
    return Spec('RED', inlet, 2, nz)


@functools.lru_cache(maxsize=None)
def build(spec: Spec):
    med, pre = medium(spec.groups, spec.families)
    grid = fv2d.grid_rz(R_CM, H, spec.nr, spec.nz)
    if spec.kind == 'RED':
        prof, faces_x = 20.0, ('zero_flux', 'reflecting')
    else:
        prof = fv2d.ring_profile(grid, list(RING_EDGES), [24.0, 22.0, spec.ring3, 16.0])
        faces_x = ('zero_flux', 'zero_flux')
    loop = None if spec.inlet == 'open' else TAU
    return fv2d.system_2d(grid, prof, spec.inlet, med, pre, loop_time_s=loop,
                          return_fraction=R_INLET[spec.inlet], faces_x=faces_x,
                          verified_band_rad_s=BAND, nu_scale=spec.nu_scale,
                          name=f'{spec.kind}-{spec.inlet}-{spec.nr}x{spec.nz}-G{spec.groups}'
                               + ('' if spec.families == 1 else f'-F{spec.families}'))


def sa(groups=None):
    return tuple(modal.standoff_array(100.0, 8, 6, 30.0, normalization='own', groups=groups))


@functools.lru_cache(maxsize=None)
def dr(groups: int = 1, with_elec: bool = False):
    """DR (all 'own'): SA(8, 6, 30) then c75, o75, x75 (and c75e)."""
    gs = None if groups == 1 else (1.0, 0.0)
    gi = None if groups == 1 else (1.0, 1.0)
    out = list(sa(gs))
    kw = dict(groups=gi, normalization='own')
    out += [modal.DiskInCoreDetector('c75', CHAN_R, 0.0, 72.5, 77.5, **kw),
            modal.DiskInCoreDetector('o75', CHAN_R, 180.0, 72.5, 77.5, **kw),
            modal.DiskInCoreDetector('x75', 0.0, 0.0, 72.5, 77.5, **kw)]
    if with_elec:
        out.append(modal.DiskInCoreDetector('c75e', CHAN_R, 0.0, 72.5, 77.5,
                                            electronics=dict(ELEC), **kw))
    return tuple(out)


N_SA = 48


def sa_index(a, k):
    """SA order: azimuth a (0..7), then axial index k (0..5)."""
    return (a % 8) * 6 + k


def ring(red, columns, name='ring3', psd=None):
    return vn.flow_source(name, psd=vn.lorentzian_psd(1.0, 1.0) if psd is None else psd,
                          columns=columns, redistribution=red)


def chan(red, theta=0.0, name='ch', psd=None):
    return vn.disk_flow_source(name, psd=vn.lorentzian_psd(1.0, 1.0) if psd is None else psd,
                               shape=modal.disk_channel(CHAN_R, theta, CHAN_A),
                               redistribution=red)


def source_of(spec: Spec, key: str, red: str):
    if key == 'RING':
        return ring(red, spec.ring3_columns())
    if key == 'CHAN':
        return chan(red)
    if key == 'CHAN45':
        return chan(red, 45.0)
    raise KeyError(key)


def own_electronics(omega, gain, time_constant_s, delay_s):
    return gain * np.exp(-1j * omega * delay_s) / (1.0 + 1j * omega * time_constant_s)


def own_x0(sys2):
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.zeros((nx, G + C, nz))
    X[:, :G, :] = np.transpose(sys2.phi0, (1, 0, 2))
    X[:, G:, :] = np.transpose(sys2.c0, (1, 0, 2))
    return X.ravel()


def own_unpack(sys2, b):
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.asarray(b).reshape(nx, G + C, nz)
    return X[:, :G, :].transpose(1, 0, 2), np.ascontiguousarray(X[:, G:, :].transpose(1, 0, 2))


def own_sets(spec: Spec, columns):
    B = np.array(sorted(columns), dtype=np.int64)
    R_ = np.array([j for j in range(spec.nr) if j not in set(B.tolist())], dtype=np.int64)
    A = spec.areas()
    return B, R_, A, float(A[B].sum()), float(A[R_].sum()) if R_.size else 0.0


@functools.lru_cache(maxsize=None)
def own_weights(spec: Spec, key: str, red: str, m_max: int):
    """(cos, sin) (m_max + 1, n_r) by the card's V9c-M1, own areas."""
    sys2 = build(spec)
    cos = np.zeros((m_max + 1, spec.nr))
    sin = np.zeros((m_max + 1, spec.nr))
    A = spec.areas()
    if key == 'RING':
        B, R_, A, AB, AR = own_sets(spec, spec.ring3_columns())
        cos[0, B] = 1.0
        if red == 'conserved':
            cos[0, R_] = -AB / AR
        return cos, sin
    theta = 45.0 if key == 'CHAN45' else 0.0
    sw = fv2d.rz_source_weights(sys2, modal.disk_channel(CHAN_R, theta, CHAN_A), m_max)
    wc, ws = np.asarray(sw['cos'], dtype=float), np.asarray(sw['sin'], dtype=float)
    if red == 'none':
        return wc.copy(), ws.copy()
    AS = float(np.sum(wc[0] * A))
    k = AS / (float(np.sum(A)) - AS)
    cos[0] = wc[0] - k * (1.0 - wc[0])
    cos[1:] = (1.0 + k) * wc[1:]
    sin[1:] = (1.0 + k) * ws[1:]
    return cos, sin


@functools.lru_cache(maxsize=None)
def column_derivative_x0(spec: Spec, i: int, m: int):
    sys2 = build(spec)
    return np.asarray(fv2d.block_velocity_derivative(sys2, 0.0, [i], order=m) @ own_x0(sys2),
                      dtype=complex)


def own_index(spec: Spec, field: int, i: int, k: int, G: int, C: int) -> int:
    """This file's layout (n_r, G + C, n_z): field f of column i, cell k."""
    return (i * (G + C) + field) * spec.nz + k


@functools.lru_cache(maxsize=None)
def own_static_inlet(spec: Spec) -> np.ndarray:
    """(C, n_r) the static inlet concentration C0_in,c,i: 0 (open), h_c(0)
    C0_(c,i,out) (channel: the column's own loop), h_c(0) sum_j W_j
    C0_(c,j,out) (mixed: the flow-weighted plenum), W_j = u_j A_j/sum_l u_l
    A_l with the own speeds and annulus areas, h_c(0) = r exp(-lambda_c
    tau), C0_out the last axial cell of the static state."""
    sys2 = build(spec)
    _, pre = medium(spec.groups, spec.families)
    out = np.asarray(sys2.c0, dtype=float)[:, :, -1]
    cin = np.zeros_like(out)
    if spec.inlet == 'open':
        return cin
    u, A = spec.speeds(), spec.areas()
    W = u * A / float(np.sum(u * A))
    for c, p in enumerate(pre):
        h0 = R_INLET[spec.inlet] * math.exp(-p['lambda'] * TAU)
        cin[c] = h0 * (out[c] if spec.inlet == 'channel' else float(np.sum(W * out[c])))
    return cin


def own_order_forcing(spec: Spec, wc_m, ws_m, m, omega):
    """(b_cos, b_sin) = -sum_i w_(m,i) D_i^(m) x0 (own sum over columns), plus,
    for a mixed inlet at m >= 1, the static inflow + w_(m,i) C0_in,c/dz_0 on
    the inlet row of column i and family c (V9c-M2 as amended 2026-11-20).

    The inlet row of column i is (u_i/dz_0)(C_(i,0) - C_in). Linearized in a
    local speed delta_u it gives (delta_u/dz_0)(C0_(i,0) - C0_in) +
    (u_i/dz_0)(delta C_(i,0) - delta C_in): the product delta_u_m C0_in is of
    order m, while delta C_in (the plenum: the weights and the outlet mean)
    is of order 0 only, and its weight part, formed at the outlet one loop
    time ago, carries h_c(omega): the omega = 0 derivative's h_c(0) is
    replaced there (own_mixing_term). D_i^(m) of a mixed inlet at m >= 1 is the open
    inlet's (C0_(i,0)/dz_0 on the inlet row), so the inflow is added here."""
    sys2 = build(spec)
    N_ = sys2.n_unknowns
    bc = np.zeros(N_, dtype=complex)
    bs = np.zeros(N_, dtype=complex)
    for i in range(spec.nr):
        if wc_m[i] == 0.0 and ws_m[i] == 0.0:
            continue
        v = column_derivative_x0(spec, i, m)
        bc = bc - wc_m[i] * v
        bs = bs - ws_m[i] * v
    if spec.inlet == 'mixed' and m >= 1:
        cin = own_static_inlet(spec)
        dz0 = H / spec.nz
        G, C = sys2.G, sys2.C
        for c in range(C):
            rows = np.array([own_index(spec, G + c, i, 0, G, C) for i in range(spec.nr)])
            bc[rows] = bc[rows] + np.asarray(wc_m) * cin[c] / dz0
            bs[rows] = bs[rows] + np.asarray(ws_m) * cin[c] / dz0
    if spec.inlet == 'mixed' and m == 0:
        term = own_mixing_term(spec, wc_m, omega) - own_mixing_term(spec, wc_m, 0.0)
        for c in range(sys2.C):
            rows = np.array([own_index(spec, sys2.G + c, i, 0, sys2.G, sys2.C)
                             for i in range(spec.nr)])
            bc[rows] = bc[rows] + term[c]
    return bc, bs


def module_forcing(spec: Spec, src, m, m_max, omega):
    """rz_flow_forcing of the module; omega_rad_s is passed only where it is
    required (order 0 of a mixed inlet)."""
    kw = dict(omega_rad_s=float(omega)) if spec.inlet == 'mixed' and m == 0 else {}
    return vn.rz_flow_forcing(build(spec), src, m, m_max=m_max, **kw)


def forcing_omegas(spec: Spec, m) -> tuple:
    """The omegas at which an order's forcing is checked: the four of the
    default suite where it depends on omega, else one."""
    return OMEGA_FOUR if spec.inlet == 'mixed' and m == 0 else (0.0,)


def own_mixing_term(spec: Spec, w, omega) -> np.ndarray:
    """(C, n_r): the order-0 mixing-weight term of a mixed inlet on the inlet
    rows, (h_c(omega)/dz_0) u_i sum_j dW_j C0_(c,j,out), dW_j = (w_j A_j - W_j
    sum_l w_l A_l)/Q (the derivative of W_j = u_j A_j/Q along the speed
    pattern w), Q = sum_l u_l A_l; own speeds and areas."""
    sys2 = build(spec)
    _, pre = medium(spec.groups, spec.families)
    u, A = spec.speeds(), spec.areas()
    Q = float(np.sum(u * A))
    W = u * A / Q
    w = np.asarray(w, dtype=float)
    dW = (w * A - W * float(np.sum(w * A))) / Q
    out = np.asarray(sys2.c0, dtype=float)[:, :, -1]
    term = np.zeros((len(pre), spec.nr), dtype=complex)
    for c, p in enumerate(pre):
        h = R_INLET[spec.inlet] * np.exp(-(p['lambda'] + 1j * float(omega)) * TAU)
        term[c] = (h / (H / spec.nz)) * u * float(np.sum(dW * out[c]))
    return term


def own_upwind_forcing(spec: Spec, w, m, omega=0.0) -> np.ndarray:
    """(N,) complex, row by row from the upwind precursor rows (u_i/dz)(C_k
    - C_(k-1)), C_(-1) = C_in, linearized in delta_u_m = w (n_r,) per unit
    amplitude about the static state: -w_i (C0_k - C0_(k-1))/dz on every
    precursor row, C0_(-1) = C0_in (own_static_inlet), plus the mixing-weight
    term at omega (own_mixing_term) on the inlet rows of a mixed inlet at order 0
    only; zero on the neutron rows."""
    sys2 = build(spec)
    G, C, nr, nz = sys2.G, sys2.C, spec.nr, spec.nz
    dz = H / nz
    c0 = np.asarray(sys2.c0, dtype=float)
    cin = own_static_inlet(spec)
    w = np.asarray(w, dtype=float)
    X = np.zeros((nr, G + C, nz), dtype=complex)
    for c in range(C):
        prev = np.concatenate([cin[c][:, None], c0[c][:, :-1]], axis=1)
        X[:, G + c, :] = -w[:, None] * (c0[c] - prev) / dz
    if spec.inlet == 'mixed' and m == 0:
        X[:, G:, 0] += own_mixing_term(spec, w, omega).T
    return X.ravel()


def per_column_forcing(spec: Spec, columns):
    """Packed per-column perturbations.velocity_forcing on the set (zero
    elsewhere), own speeds."""
    sys2 = build(spec)
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.zeros((nx, G + C, nz), dtype=complex)
    nsf = sys2.critical_nu_sigma_f
    u = spec.speeds()
    for i in columns:
        _, bc = perturbations.velocity_forcing(
            np.ascontiguousarray(sys2.phi0[:, i, :]), np.ascontiguousarray(sys2.c0[:, i, :]),
            np.ones(nz), 1.0, sys2.precursors, float(u[i]), nsf)
        X[i, G:, :] = bc
    return X.ravel()


def mixed_inlet_term(spec: Spec, columns, omega):
    """(C, n_r): (h_c(omega)/dz_0) u_i sum_j dw_j C0_(c,j,out), annulus areas."""
    sys2 = build(spec)
    _, pre = medium(spec.groups, spec.families)
    B, R_, A, AB, AR = own_sets(spec, columns)
    u = spec.speeds()
    Q = float(np.sum(u * A))
    w = u * A / Q
    inb = np.zeros(spec.nr)
    inb[B] = 1.0
    dw = (inb * A - w * AB) / Q
    dz0 = H / spec.nz
    out = np.zeros((len(pre), spec.nr), dtype=complex)
    for c, p in enumerate(pre):
        h = R_INLET[spec.inlet] * np.exp(-(p['lambda'] + 1j * float(omega)) * TAU)
        out[c] = (h / dz0) * u * float(np.sum(dw * sys2.c0[c, :, -1]))
    return out


def precursor_rows(sys2, k_slice):
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    idx = np.arange(sys2.n_unknowns).reshape(nx, G + C, nz)
    return idx[:, G:, k_slice].ravel()


@functools.lru_cache(maxsize=None)
def own_rows(spec: Spec, groups: int, with_elec: bool, m: int, m_max: int):
    return fv2d.rz_detector_rows(build(spec), dr(groups, with_elec), m, m_max=m_max)


@functools.lru_cache(maxsize=None)
def module_transfers(spec: Spec, key: str, red: str, omegas: tuple, m_max: int = M_MAX,
                     method: str = 'adjoint', checkpoints=None, with_elec: bool = True):
    t0 = time.perf_counter()
    res = vn.rz_flow_transfers(build(spec), dr(spec.groups, with_elec), source_of(spec, key, red),
                               np.array(omegas), m_max=m_max, checkpoints=checkpoints,
                               method=method)
    res['wall_s'] = time.perf_counter() - t0
    return res


CPS = (0, 1, 5, 16)


def own_forward(spec: Spec, key: str, red: str, omegas, m_max: int = M_MAX, cps=CPS,
                with_elec: bool = True):
    """(h (F, D), partial sums (Q, F, D), y0 (D,)) by the own forward route."""
    sys2 = build(spec)
    dets = dr(spec.groups, with_elec)
    wc, ws = own_weights(spec, key, red, m_max)
    om = np.asarray(omegas, dtype=float)
    acc = np.zeros((om.size, len(dets)), dtype=complex)
    parts = np.zeros((len(cps), om.size, len(dets)), dtype=complex)
    for m in range(m_max + 1):
        if np.any(wc[m] != 0.0) or np.any(ws[m] != 0.0):
            rr = own_rows(spec, spec.groups, with_elec, m, m_max)
            rows = rr['rows']
            for k, w in enumerate(om):
                if k == 0 or (spec.inlet == 'mixed' and m == 0):
                    bc, bs = own_order_forcing(spec, wc[m], ws[m], m, float(w))
                for b, fac in ((bc, rr['cos']), (bs, rr['sin'])):
                    if not np.any(b):
                        continue
                    x = fv2d.solve(sys2, float(w), source_c=own_unpack(sys2, b)[1], order=m)['x']
                    acc[k] += np.asarray(fac) * (rows @ x)
        if m in cps:
            parts[cps.index(m)] = acc
    y0 = fv2d.rz_static_readings(sys2, dets)

    def finish(a):
        a = a.copy()
        for j, d in enumerate(dets):
            if d.normalization == 'own':
                a[..., j] = a[..., j] / y0[j]
            if d.electronics is not None:
                a[..., j] = a[..., j] * own_electronics(om, **d.electronics)
        return a

    return finish(acc), finish(parts), y0


# ===========================================================================
# the systems themselves (sanity of the own copies the references use)
# ===========================================================================

def test_systems_match_the_card():
    for spec in (sys_r('mixed'), sys_r('open'), SYS_R2):
        sys2 = build(spec)
        assert sys2.grid.geometry == 'rz' and sys2.nx == 15 and sys2.nz == 32
        assert np.array_equal(sys2.profile, spec.speeds())
        assert spec.ring3_columns() == (10, 11, 12)
        assert np.max(np.abs(sys2.grid.column_areas() - spec.areas())) <= 1e-13 * spec.areas().max()
        assert np.array_equal(sys2.pack(sys2.phi0, sys2.c0), own_x0(sys2))
    assert sys_r(nr=30, nz=64).ring3_columns() == tuple(range(20, 26))
    assert np.array_equal(sys_r('mixed').speeds()[10:13], [9.5, 9.5, 9.5])
    # the section lies inside ring 3; its discrete area is pi a^2 (Z-5)
    sw = fv2d.rz_source_weights(build(sys_r()), modal.disk_channel(CHAN_R, 0.0, CHAN_A), 2)
    a_s = float(np.sum(np.asarray(sw['cos'][0]) * sys_r().areas()))
    assert abs(a_s - math.pi * CHAN_A ** 2) <= 1e-12 * a_s
    assert np.flatnonzero(sw['cos'][0]).tolist() == [10, 11, 12]


# ===========================================================================
# CF1 forcing
# ===========================================================================

def _ring_sets(spec):
    return [spec.ring3_columns(), (0, spec.nr - 1)]


CF1_OPEN_CHANNEL = [sys_r('open'), sys_r('channel'),
                    pytest.param(sys_r('open', 30, 64), marks=full_only),
                    pytest.param(sys_r('channel', 30, 64), marks=full_only), SYS_R2_CHANNEL]


@pytest.mark.parametrize('spec', CF1_OPEN_CHANNEL, ids=['o15', 'c15', 'o30', 'c30', 'R2c'])
def test_cf1a_ring_none_equals_per_column_velocity_forcing(spec):
    sys2 = build(spec)
    for cols in _ring_sets(spec):
        f = vn.rz_flow_forcing(sys2, ring('none', cols), 0, m_max=0)
        e = _e(f['b_cos'], per_column_forcing(spec, cols))
        emit(f'CF1 (a) {sys2.name} B={cols}: e = {e:.3e}')
        assert e <= 1e-12, e
        assert f['b_cos'].dtype == complex and f['b_cos'].shape == (sys2.n_unknowns,)
        assert not np.any(f['b_sin'])


CF1_MIXED = [sys_r('mixed'), pytest.param(sys_r('mixed', 30, 64), marks=full_only), SYS_R2]


@pytest.mark.parametrize('spec', CF1_MIXED, ids=['m15', 'm30', 'R2'])
def test_cf1b_mixed_rows_and_inlet_closed_form(spec):
    sys2 = build(spec)
    for cols in _ring_sets(spec):
        bb = per_column_forcing(spec, cols)
        interior = precursor_rows(sys2, slice(1, None))
        inlet = precursor_rows(sys2, 0)
        for w in OMEGA_FOUR:
            b = vn.rz_flow_forcing(sys2, ring('none', cols), 0, m_max=3, omega_rad_s=w)['b_cos']
            e_int = float(np.abs(b[interior] - bb[interior]).max() / np.abs(bb[interior]).max())
            diff = (b - bb)[inlet].reshape(sys2.nx, sys2.C).T
            closed = mixed_inlet_term(spec, cols, w)
            e_in = float(np.abs(diff - closed).max() / np.abs(b).max())
            emit(f'CF1 (b) {sys2.name} B={cols} omega={w:g}: rows k>=1 e = {e_int:.3e}, inlet '
                 f'rows {e_in:.3e} of max|b| (term max {np.abs(closed).max():.3e})')
            assert e_int <= 1e-12, e_int
            assert e_in <= 1e-12, e_in
            assert np.abs(closed).max() > 1e-6 * np.abs(b).max()


@pytest.mark.parametrize('spec', [sys_r('mixed'), sys_r('channel'), sys_r('open'), SYS_R2],
                         ids=['m', 'c', 'o', 'R2'])
def test_cf1c_ring_none_bitwise_and_conserved_combination(spec):
    sys2 = build(spec)
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    for cols in _ring_sets(spec):
        B, R_, A, AB, AR = own_sets(spec, cols)
        none = module_forcing(spec, ring('none', cols), 0, 0, 0.0)
        ref_none = -(fv2d.block_velocity_derivative(sys2, 0.0, B) @ x0)
        assert np.array_equal(none['b_cos'], ref_none)
        b_r = -(fv2d.block_velocity_derivative(sys2, 0.0, R_) @ x0)
        cons = module_forcing(spec, ring('conserved', cols), 0, 0, 0.0)
        e = _e(cons['b_cos'], ref_none - (AB / AR) * b_r)
        emit(f'CF1 (c) {sys2.name} B={cols}: conserved e = {e:.3e}')
        assert e <= 1e-14, e
        # the same combination and the own forcing at omega > 0
        for w in OMEGA_FOUR if spec.inlet == 'mixed' else ():
            none_w, rest_w, cons_w = (
                module_forcing(spec, src, 0, 0, w)['b_cos']
                for src in (ring('none', cols), ring('none', tuple(R_.tolist())),
                            ring('conserved', cols)))
            c_w = np.full(spec.nr, -AB / AR)
            c_w[B] = 1.0
            own_w = own_order_forcing(spec, c_w, np.zeros(spec.nr), 0, w)[0]
            e_w = max(_e(cons_w, none_w - (AB / AR) * rest_w), _e(cons_w, own_w))
            emit(f'CF1 (c) {sys2.name} B={cols} omega={w:g}: conserved e = {e_w:.3e}')
            assert e_w <= 1e-14, (w, e_w)
        phi_part, c_part = own_unpack(sys2, cons['b_cos'])
        assert np.all(phi_part == 0.0)
        assert cons['source_c_cos'].shape == (sys2.C, sys2.nx, sys2.nz)
        assert np.array_equal(cons['source_c_cos'], c_part)
        assert not np.any(cons['source_c_sin'])
        assert abs(cons['area_set'] - AB) <= 1e-14 * AB
        assert abs(cons['area_rest'] - AR) <= 1e-14 * AR
        assert abs(cons['conserved_coefficient'] - AB / AR) <= 1e-14 * AB / AR
        assert none['conserved_coefficient'] is None
        assert cons['form'] == 'ring' and cons['solved'] is True and cons['order'] == 0
        assert cons['max_abs_b'] == float(np.abs(cons['b_cos']).max())
        # orders >= 1 of a ring: zero forcing, not solved
        f1 = vn.rz_flow_forcing(sys2, ring('conserved', cols), 1, m_max=2)
        assert f1['solved'] is False and not np.any(f1['b_cos']) and not np.any(f1['b_sin'])


def test_cf1c_ring_areas_are_annuli_not_widths():
    """The conserved coefficient is the annulus ratio, not n_B/n_R (uniform dr)."""
    spec = sys_r()
    w = vn.rz_flow_weights(build(spec), ring('conserved', (10, 11, 12)), m_max=0)
    B, R_, A, AB, AR = own_sets(spec, (10, 11, 12))
    assert abs(w['conserved_coefficient'] - AB / AR) <= 1e-14 * AB / AR
    assert abs(w['conserved_coefficient'] - 3.0 / 12.0) > 1e-2


CF1D_ORDERS = (0, 1, 2, 5, 16)


@pytest.mark.parametrize('key', ('CHAN', 'CHAN45'))
@pytest.mark.parametrize('inlet', INLETS)
def test_cf1d_channel_orders_against_own_sum(inlet, key):
    spec = sys_r(inlet)
    sys2 = build(spec)
    worst = 0.0
    for red in REDISTRIBUTIONS:
        src = source_of(spec, key, red)
        wc, ws = own_weights(spec, key, red, M_MAX)
        for m, om in [(m, om) for m in CF1D_ORDERS for om in forcing_omegas(spec, m)]:
            f = module_forcing(spec, src, m, M_MAX, om)
            bc, bs = own_order_forcing(spec, wc[m], ws[m], m, om)
            # each part relative to the order's forcing scale (at 45 deg one of
            # cos(m theta0), sin(m theta0) is roundoff-small for even m)
            den = max(np.abs(bc).max(), np.abs(bs).max())
            assert den > 0.0
            e = float(np.abs(f['b_cos'] - bc).max() / den)
            assert e <= 1e-14, (red, m, e)
            worst = max(worst, e)
            if m == 0 or key == 'CHAN':
                assert not np.any(bs) and not np.any(f['b_sin']), (red, m)
            else:
                es = float(np.abs(f['b_sin'] - bs).max() / den)
                assert es <= 1e-14, (red, m, es)
                worst = max(worst, es)
            assert f['form'] == 'channel' and f['order'] == m and f['m_max'] == M_MAX
            assert np.max(np.abs(f['weights_cos'] - wc[m])) <= 1e-15 * max(np.abs(wc[m]).max(), 1e-300)
            assert np.max(np.abs(f['weights_sin'] - ws[m])) <= 1e-15 * max(np.abs(ws[m]).max(), 1e-300)
            assert np.all(own_unpack(sys2, f['b_cos'])[0] == 0.0)
            assert np.array_equal(f['source_c_sin'], own_unpack(sys2, f['b_sin'])[1])
    # the order-0 mixed forcing carries the mixing-weight term (on the inlet
    # rows of the columns outside the section); m >= 1 does not, and its
    # static inflow sits on the section's columns only
    if inlet == 'mixed':
        f0 = vn.rz_flow_forcing(sys2, chan('none'), 0, m_max=1, omega_rad_s=1.0)['b_cos']
        inl = precursor_rows(sys2, 0)
        cols = [i for i in range(spec.nr) if i not in (10, 11, 12)]
        rows_out = np.array([sys2.index(sys2.G, i, 0) for i in cols])
        assert np.abs(f0[rows_out]).max() > 1e-6 * np.abs(f0).max()
        f1 = vn.rz_flow_forcing(sys2, chan('none'), 1, m_max=1)['b_cos']
        assert np.all(f1[rows_out] == 0.0)
        assert np.abs(f1[inl]).max() > 0.0
    emit(f'CF1 (d) SYS-R {inlet} {key}: worst e over m {CF1D_ORDERS}, both redistributions '
         f'= {worst:.3e}')


@pytest.mark.parametrize('spec', [sys_r(), SYS_R2], ids=['R', 'R2'])
def test_cf1e_weights(spec):
    sys2 = build(spec)
    A = spec.areas()
    # ring
    for cols in _ring_sets(spec):
        B, R_, A, AB, AR = own_sets(spec, cols)
        w = vn.rz_flow_weights(sys2, ring('conserved', cols), m_max=4)
        assert w['cos'].shape == (5, spec.nr) and w['sin'].shape == (5, spec.nr)
        assert not np.any(w['cos'][1:]) and not np.any(w['sin'])
        s = abs(float(np.sum(w['cos'][0] * A)))
        assert s <= 1e-14 * AB, s
        assert np.all(w['cos'][0][B] == 1.0)
        assert np.max(np.abs(w['cos'][0][R_] + AB / AR)) <= 1e-15 * AB / AR
        assert w['orders_nonzero'] == [0] and w['form'] == 'ring'
        assert w['columns'] == tuple(int(c) for c in B)
        assert w['rest_columns'] == tuple(int(c) for c in R_)
        assert w['source_weights'] is None
        wn = vn.rz_flow_weights(sys2, ring('none', cols), m_max=0)
        ref = np.zeros(spec.nr)
        ref[B] = 1.0
        assert np.array_equal(wn['cos'][0], ref) and wn['conserved_coefficient'] is None
    # channel
    for key in ('CHAN', 'CHAN45'):
        wn = vn.rz_flow_weights(sys2, source_of(spec, key, 'none'), m_max=M_MAX)
        w = vn.rz_flow_weights(sys2, source_of(spec, key, 'conserved'), m_max=M_MAX)
        theta = 45.0 if key == 'CHAN45' else 0.0
        sw = fv2d.rz_source_weights(sys2, modal.disk_channel(CHAN_R, theta, CHAN_A), M_MAX)
        assert np.array_equal(wn['cos'], np.asarray(sw['cos']))
        assert np.array_equal(wn['sin'], np.asarray(sw['sin']))
        a_s = float(np.sum(np.asarray(sw['cos'][0]) * A))
        a_r = float(np.sum(A)) - a_s
        k = a_s / a_r
        assert abs(w['area_set'] - a_s) <= 1e-15 * a_s
        assert abs(w['area_rest'] - a_r) <= 1e-14 * a_r
        assert abs(w['conserved_coefficient'] - k) <= 1e-14 * k
        s0 = abs(float(np.sum(w['cos'][0] * A)))
        emit(f'CF1 (e) {sys2.name} {key}: |sum_i c_0,i A_i|/A_S = {s0 / a_s:.3e}')
        assert s0 <= 1e-14 * a_s, s0
        ref1 = (1.0 + k) * np.asarray(sw['cos'][1:])
        assert np.max(np.abs(w['cos'][1:] - ref1)) <= 1e-15 * np.abs(ref1).max()
        if key == 'CHAN45':
            refs = (1.0 + k) * np.asarray(sw['sin'][1:])
            assert np.max(np.abs(w['sin'][1:] - refs)) <= 1e-15 * np.abs(refs).max()
        else:
            assert not np.any(w['sin'])
        ref0 = np.asarray(sw['cos'][0]) - k * (1.0 - np.asarray(sw['cos'][0]))
        assert np.max(np.abs(w['cos'][0] - ref0)) <= 1e-15 * np.abs(ref0).max()
        assert np.all(w['cos'][0][[0, 1, 14]] < 0.0)
        assert w['orders_nonzero'] == list(range(M_MAX + 1))
        assert w['form'] == 'channel' and w['columns'] is None and w['rest_columns'] is None
        assert w['redistribution'] == 'conserved' and wn['redistribution'] == 'none'
        assert w['m_max'] == M_MAX
        assert set(w['source_weights']) >= {'nodes', 'rel_change', 'method'}
        assert np.max(np.abs(w['areas'] - A)) <= 1e-13 * A.max()


# ===========================================================================
# CF1 (f): the forcing row by row; per-column precursor balances (REV-f332a65-01)
# ===========================================================================

BAL_SPECS = [sys_r('mixed'), sys_r('channel'), sys_r('open'), SYS_R2, SYS_R2_CHANNEL, SYS_RF,
             SYS_RF_CHANNEL]
BAL_IDS = ['m', 'c', 'o', 'R2', 'R2c', 'RF', 'RFc']


def test_two_family_systems():
    """SYS-RF: two families whose static inlets differ (a family mix-up shows)."""
    for spec in (SYS_RF, SYS_RF_CHANNEL):
        sys2 = build(spec)
        assert sys2.C == 2 and sys2.G == 1
        assert [p['lambda'] for p in sys2.precursors] == [0.0784, 0.4]
    cin = own_static_inlet(SYS_RF)
    assert abs(cin[0, 0] / cin[1, 0] - 1.0) > 0.5
    assert np.all(cin[:, 0:1] == cin)          # one plenum for every column


@pytest.mark.parametrize('spec', BAL_SPECS, ids=BAL_IDS)
def test_cf1f_upwind_rows_by_hand(spec):
    """Every precursor row of the module's forcing against the own row-by-row
    linearization of the upwind rows (own_upwind_forcing), CHAN and CHAN45,
    both redistributions, m in CF1D_ORDERS (order 0 of a mixed inlet at the
    four omegas); each part relative to the order's
    scale (max over cos and sin)."""
    sys2 = build(spec)
    worst = 0.0
    for key in ('CHAN', 'CHAN45'):
        for red in REDISTRIBUTIONS:
            src = source_of(spec, key, red)
            wc, ws = own_weights(spec, key, red, M_MAX)
            for m, om in [(m, om) for m in CF1D_ORDERS for om in forcing_omegas(spec, m)]:
                f = module_forcing(spec, src, m, M_MAX, om)
                rc = own_upwind_forcing(spec, wc[m], m, om)
                rs = own_upwind_forcing(spec, ws[m], m, om)
                den = max(np.abs(rc).max(), np.abs(rs).max())
                assert den > 0.0
                for b, ref in ((f['b_cos'], rc), (f['b_sin'], rs)):
                    e = float(np.abs(b - ref).max() / den)
                    assert e <= 1e-12, (key, red, m, e)
                    worst = max(worst, e)
            if spec.inlet == 'mixed':
                # the static inflow is a visible part of the m >= 1 inlet rows
                cin = own_static_inlet(spec)
                inflow = np.abs(wc[1])[None, :] * np.abs(cin) / (H / spec.nz)
                assert inflow.max() > 0.1 * np.abs(own_upwind_forcing(spec, wc[1], 1)).max()
    emit(f'CF1 (f) {sys2.name}: rows by hand, worst e over CHAN, CHAN45, m {CF1D_ORDERS}, '
         f'both redistributions = {worst:.3e}')


@pytest.mark.parametrize('spec', BAL_SPECS, ids=BAL_IDS)
def test_balance_a_forcing_per_column(spec):
    """Column balance of the forcing (the upwind rows telescope): per column
    i and family c, sum_k dz_k b[i, c, k] = -w_i (C0_(c,i,out) - C0_(c,i,in))
    (the change of the static outflow less that of the static inflow), plus
    u_i h_c(omega) sum_j dW_j C0_(c,j,out) for a mixed inlet at order 0 (the
    plenum's weights of one loop time ago); every order 0..M_MAX, both
    parts, order 0 of a mixed inlet at the four omegas."""
    sys2 = build(spec)
    dz = np.full(spec.nz, H / spec.nz)
    out = np.asarray(sys2.c0, dtype=float)[:, :, -1]
    cin = own_static_inlet(spec)
    worst = 0.0
    for key in ('CHAN', 'CHAN45'):
        for red in REDISTRIBUTIONS:
            src = source_of(spec, key, red)
            wc, ws = own_weights(spec, key, red, M_MAX)
            for m, om in [(m, om) for m in range(M_MAX + 1) for om in forcing_omegas(spec, m)]:
                f = module_forcing(spec, src, m, M_MAX, om)
                parts = []
                for b, w in ((f['b_cos'], wc[m]), (f['b_sin'], ws[m])):
                    phi_b, c_b = own_unpack(sys2, b)
                    assert np.all(phi_b == 0.0)
                    lhs = c_b @ dz                                   # (C, n_r)
                    rhs = -w[None, :] * (out - cin)
                    if spec.inlet == 'mixed' and m == 0:
                        rhs = rhs + own_mixing_term(spec, w, om) * (H / spec.nz)
                    scale = np.abs(w)[None, :] * (np.abs(out) + np.abs(cin))
                    parts.append((lhs, rhs, float(scale.max())))
                den = max(p[2] for p in parts)
                assert den > 0.0
                for lhs, rhs, _ in parts:
                    e = float(np.abs(lhs - rhs).max() / den)
                    assert e <= 1e-12, (key, red, m, e)
                    worst = max(worst, e)
    emit(f'Balance (a) {sys2.name}: forcing per column, worst e over m 0..{M_MAX} = {worst:.3e}')


# (order, omega): orders >= 1 at omega = 0 (a steady state: only order 0 is
# critical), order 0 and two more at omega > 0 (with the accumulation i omega)
BAL_CASES = ((0, 0.1), (0, 1.0), (1, 0.0), (2, 0.0), (5, 0.0), (16, 0.0), (1, 1.0), (5, 10.0))


def own_production(sys2, phi) -> np.ndarray:
    """(C, n_r, n_z) delayed production beta_(c,g) s nu_sigma_f,g phi_g."""
    nsf = np.asarray(sys2.critical_nu_sigma_f, dtype=float)
    out = np.zeros((sys2.C,) + phi.shape[1:], dtype=phi.dtype)
    for c, p in enumerate(sys2.precursors):
        beta = np.broadcast_to(np.asarray(p['beta'], dtype=float), (sys2.G,))
        for g in range(sys2.G):
            out[c] = out[c] + beta[g] * nsf[g] * phi[g]
    return out


@pytest.mark.parametrize('spec', BAL_SPECS, ids=BAL_IDS)
def test_balance_b_response_per_column(spec):
    """Per-column precursor balance of the response, independent of the
    forcing's formula: the module's forcing drives fv2d.solve at order m and
    omega; per column i and family c (z-integrals sum_k dz_k),

        change of production + change of inflow
            = change of outflow + decay (+ i omega accumulation),

    production beta s nu_sigma_f delta phi, outflow delta(u C)_out = w_i
    C0_out + u_i delta C_out, inflow delta(u C)_in = w_i C0_in + u_i delta C_in
    (+ the order-0 mixing-weight term, at h_c(omega): the weights leave the
    outlet one loop time before the salt enters, as delta C_out does); delta
    C_in = 0 (open), h_c(omega) delta C_(i,out) (channel),
    h_c(omega) sum_j W_j delta C_(j,out) (mixed, order 0; zero at m >= 1).
    The static state's own balance anchors the production and inflow."""
    sys2 = build(spec)
    pre = sys2.precursors
    u, A = spec.speeds(), spec.areas()
    W = u * A / float(np.sum(u * A))
    dz = np.full(spec.nz, H / spec.nz)
    c0 = np.asarray(sys2.c0, dtype=float)
    out0 = c0[:, :, -1]
    cin0 = own_static_inlet(spec)
    # the static anchor: production = u (C0_out - C0_in) + lambda int C0
    P0 = own_production(sys2, np.asarray(sys2.phi0, dtype=float)) @ dz
    for c, p in enumerate(pre):
        lhs = u * (out0[c] - cin0[c]) + p['lambda'] * (c0[c] @ dz)
        e0 = float(np.abs(lhs - P0[c]).max() / np.abs(P0[c]).max())
        assert e0 <= 1e-12, (c, e0)
    worst = 0.0
    for key in ('CHAN', 'CHAN45'):
        for red in REDISTRIBUTIONS:
            src = source_of(spec, key, red)
            wc, ws = own_weights(spec, key, red, M_MAX)
            for m, om in BAL_CASES:
                f = module_forcing(spec, src, m, M_MAX, om)
                for part, w in (('cos', wc[m]), ('sin', ws[m])):
                    if not np.any(w):
                        assert not np.any(f['source_c_' + part])
                        continue
                    sol = fv2d.solve(sys2, om, source_c=f['source_c_' + part], order=m)
                    dphi, dc = own_unpack(sys2, sol['x'])
                    dout = dc[:, :, -1]
                    dP = own_production(sys2, dphi) @ dz
                    for c, p in enumerate(pre):
                        lam = p['lambda']
                        hw = R_INLET[spec.inlet] * np.exp(-(lam + 1j * om) * TAU)
                        if spec.inlet == 'open':
                            dcin = np.zeros(spec.nr, dtype=complex)
                        elif spec.inlet == 'channel':
                            dcin = hw * dout[c]
                        elif m == 0:
                            dcin = np.full(spec.nr, hw * np.sum(W * dout[c]))
                        else:
                            dcin = np.zeros(spec.nr, dtype=complex)
                        inflow = w * cin0[c] + u * dcin
                        if spec.inlet == 'mixed' and m == 0:
                            inflow = inflow + own_mixing_term(spec, w, om)[c] * (H / spec.nz)
                        outflow = w * out0[c] + u * dout[c]
                        decay = (lam + 1j * om) * (dc[c] @ dz)
                        scale = max(float(np.abs(t).max()) for t in (dP[c], inflow, outflow, decay))
                        e = float(np.abs(dP[c] + inflow - outflow - decay).max() / scale)
                        assert e <= 1e-12, (key, red, m, om, part, c, e)
                        worst = max(worst, e)
    emit(f'Balance (b) {sys2.name}: response per column, worst e over {BAL_CASES} = '
         f'{worst:.3e}')


# ===========================================================================
# CF2 adjoint = forward
# ===========================================================================

CF2_SPECS = [sys_r('mixed'), sys_r('channel'), sys_r('open'), SYS_R2]
CF2_GRID = [(s, k, r) for s in CF2_SPECS for k in ('RING', 'CHAN') for r in REDISTRIBUTIONS]
CF2_GRID += [(sys_r('mixed'), 'CHAN45', r) for r in REDISTRIBUTIONS]


def _cf2_id(case):
    s, k, r = case
    return f'{s.inlet}-G{s.groups}-{k}-{r}'


# TASK-20261130-01 P4 (card rule 1): the default leg runs the strength-2
# covering subset of the 18-case grid, chosen greedily in collection order
# over the factors (spec, key, red) by scripts/test_trim.py grid-subset;
# every pair of factor levels is still met. The three CHAN-conserved cases
# left out had no unique arc and were the only killer of no frozen-sample
# mutant at base. MSRNOISE_VOID_P2D_FULL=1 or MSRNOISE_TRIM_FULL=1 runs the
# whole grid, with the same node ids.
CF2_LEFT_OUT = ('channel-G1-CHAN-conserved', 'open-G1-CHAN-conserved', 'mixed-G2-CHAN-conserved')
CF2_CASES = (CF2_GRID if FULL or TRIM_FULL
             else [c for c in CF2_GRID if _cf2_id(c) not in CF2_LEFT_OUT])
assert set(CF2_LEFT_OUT) <= {_cf2_id(c) for c in CF2_GRID}


@pytest.mark.parametrize('spec, key, red', CF2_CASES, ids=[_cf2_id(c) for c in CF2_CASES])
def test_cf2_adjoint_equals_own_forward(spec, key, red):
    sys2 = build(spec)
    om = OMEGA_CF
    res = module_transfers(spec, key, red, om, checkpoints=CPS)
    ref, parts, y0 = own_forward(spec, key, red, om)
    dets = dr(spec.groups, True)
    assert res['h'].shape == (len(om), len(dets)) and res['method'] == 'adjoint'
    e = _e_per(res['h'], ref)
    emit(f'CF2 {sys2.name} {key} {red}: adjoint vs own forward max e = {e.max():.3e} '
         f'({res["wall_s"]:.1f} s)')
    assert np.all(e <= 1e-12), e
    # partial sums at the checkpoints
    assert res['checkpoints'] == list(CPS)
    assert res['h_checkpoints'].shape == (len(CPS), len(om), len(dets))
    for q, M in enumerate(CPS):
        eq = _e_per(res['h_checkpoints'][q], parts[q])
        assert np.all(eq <= 1e-12), (M, eq)
    assert np.array_equal(res['h_checkpoints'][-1], res['h'])
    assert _e(res['y0'], y0) <= 1e-14
    want = [0] if key == 'RING' else list(range(M_MAX + 1))
    assert res['orders_solved'] == want and res['m_max'] == M_MAX
    be = res['backward_error']
    assert be.shape == (len(om), M_MAX + 1, len(dets))
    assert res['backward_error_axes'] == ('f', 'order', 'detector')
    assert np.all(be[:, want] <= 1e-12)
    unsolved = [m for m in range(M_MAX + 1) if m not in want]
    assert np.all(be[:, unsolved] == 0.0)
    # electronics: c75e is c75 times E
    j, je = len(dets) - 4, len(dets) - 1
    E = own_electronics(np.array(om), **ELEC)
    assert np.max(np.abs(res['h'][:, je] - res['h'][:, j] * E) / np.abs(res['h'][:, je])) <= 1e-13
    # the forward method
    fwd = module_transfers(spec, key, red, om, method='forward')
    e2 = _e_per(fwd['h'], res['h'])
    assert np.all(e2 <= 1e-12), e2
    assert fwd['method'] == 'forward'
    assert fwd['backward_error'].shape == (len(om), M_MAX + 1)
    assert fwd['backward_error_axes'] == ('f', 'order')
    assert np.all(fwd['backward_error'][:, unsolved] == 0.0)
    assert np.all(fwd['backward_error'][:, want] <= 1e-12)
    assert fwd['h_checkpoints'].shape == (0, len(om), len(dets)) and fwd['checkpoints'] == []


def test_cf2_own_normalization_and_absolute_detectors():
    """An 'absolute' detector reads without 1/y0; 'own' divides."""
    spec = sys_r('mixed')
    sys2 = build(spec)
    a = modal.DiskInCoreDetector('abs', CHAN_R, 0.0, 72.5, 77.5)
    o = modal.DiskInCoreDetector('own', CHAN_R, 0.0, 72.5, 77.5, normalization='own')
    sa_abs = modal.DiskStandoffDetector('sabs', 90.0, 50.0, 30.0)
    om = np.array([0.3, 3.0])
    res = vn.rz_flow_transfers(sys2, [a, o, sa_abs], chan('none', 45.0), om, m_max=4)
    y0 = fv2d.rz_static_readings(sys2, [a, o, sa_abs])
    assert _e(res['y0'], y0) <= 1e-14
    assert _e(res['h'][:, 1], res['h'][:, 0] / y0[0]) <= 1e-13
    assert res['units'][0] != res['units'][1]
    assert all('cm/s' in u for u in res['units'])


# ===========================================================================
# CF3 symmetry and linearity
# ===========================================================================

def _sa_h(spec, key, red):
    return module_transfers(spec, key, red, OMEGA_FOUR, checkpoints=CPS)


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
def test_cf3ab_rotation_and_mirror(red):
    spec = sys_r('mixed')
    h = _sa_h(spec, 'CHAN', red)['h'][:, :N_SA]
    h45 = _sa_h(spec, 'CHAN45', red)['h'][:, :N_SA]
    scale = np.abs(h).max(axis=1)
    rot = np.zeros(len(OMEGA_FOUR))
    mir = np.zeros(len(OMEGA_FOUR))
    for a in range(8):
        for k in range(6):
            rot = np.maximum(rot, np.abs(h45[:, sa_index(a, k)] - h[:, sa_index(a - 1, k)]))
            mir = np.maximum(mir, np.abs(h[:, sa_index(a, k)] - h[:, sa_index(8 - a, k)]))
    rot, mir = rot / scale, mir / scale
    emit(f'CF3 (a) {red}: rotation by 45 deg max {rot.max():.3e}; (b) mirror max {mir.max():.3e}')
    assert np.all(rot <= 1e-12), rot
    assert np.all(mir <= 1e-12), mir
    # the response is not azimuthally uniform (the test is not vacuous)
    assert np.abs(h[:, sa_index(0, 3)] - h[:, sa_index(4, 3)]).min() > 1e-3 * scale.min()
    assert np.abs(h45[:, sa_index(1, 3)] - h45[:, sa_index(0, 3)]).min() > 1e-3 * scale.min()


@functools.lru_cache(maxsize=None)
def single_ring(spec: Spec, i: int, omegas: tuple):
    return vn.rz_flow_transfers(build(spec), dr(spec.groups, True), ring('none', (i,), name=f'r{i}'),
                                np.array(omegas), m_max=0)['h']


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
def test_cf3c_order0_checkpoint_is_sum_of_rings(red):
    spec = sys_r('mixed')
    res = _sa_h(spec, 'CHAN', red)
    h0 = res['h_checkpoints'][CPS.index(0)]
    wc, _ = own_weights(spec, 'CHAN', red, M_MAX)
    w0 = wc[0]
    acc = np.zeros_like(h0)
    terms = np.zeros(h0.shape)
    for i in range(spec.nr):
        if w0[i] == 0.0:
            continue
        hi = single_ring(spec, i, OMEGA_FOUR)
        acc = acc + w0[i] * hi
        terms = terms + abs(w0[i]) * np.abs(hi)
    d = np.abs(h0 - acc).max(axis=1) / terms.max(axis=1)
    emit(f'CF3 (c) {red}: order-0 checkpoint vs sum_i w_0,i h(ring i): {d.max():.3e} (term scale)')
    assert np.all(d <= 1e-13), d
    # higher orders matter on SA
    assert _e(res['h'][:, :N_SA], h0[:, :N_SA]) > 1e-3


def test_cf3d_ring_linearity():
    spec = sys_r('mixed')
    om = OMEGA_FOUR
    B, R_, A, AB, AR = own_sets(spec, spec.ring3_columns())
    singles = np.stack([single_ring(spec, int(i), om) for i in B])
    hb = module_transfers(spec, 'RING', 'none', om, checkpoints=CPS)['h']
    d1 = np.abs(singles.sum(axis=0) - hb).max(axis=1) / np.abs(singles).sum(axis=0).max(axis=1)
    hr = vn.rz_flow_transfers(build(spec), dr(1, True), ring('none', tuple(int(j) for j in R_), name='rest'),
                              np.array(om), m_max=0)['h']
    hc = module_transfers(spec, 'RING', 'conserved', om, checkpoints=CPS)['h']
    terms = np.abs(hb) + (AB / AR) * np.abs(hr)
    d2 = np.abs(hc - (hb - (AB / AR) * hr)).max(axis=1) / terms.max(axis=1)
    emit(f'CF3 (d): sum over the ring columns vs ring {d1.max():.3e}; conserved vs combination '
         f'{d2.max():.3e} (term scale)')
    assert np.all(d1 <= 1e-13), d1
    assert np.all(d2 <= 1e-13), d2
    assert np.max(np.abs(hc - hb)) > 1e-6 * np.abs(hb).max()


# ===========================================================================
# CF4 one-dimensional reduction
# ===========================================================================

def u50_rz():
    return modal.DiskInCoreDetector('u50', 0.0, 0.0, 47.5, 52.5, normalization='own')


def u50_xz():
    return modal.InCoreDetector('u50', modal.transverse_uniform(), 'window', z_lo_cm=47.5,
                                z_hi_cm=52.5, normalization='own')


@functools.lru_cache(maxsize=None)
def xz_twin(inlet, nz=64):
    med, pre = medium(1)
    loop = None if inlet == 'open' else TAU
    return fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 2, nz), 20.0, inlet, med, pre,
                          loop_time_s=loop, return_fraction=R_INLET[inlet],
                          faces_x=('reflecting', 'reflecting'), verified_band_rad_s=BAND,
                          name=f'twin-{inlet}')


@functools.lru_cache(maxsize=None)
def kappa1(spec: Spec, omega: float) -> float:
    A = build(spec).block(omega, order=0).toarray()
    return float(np.linalg.norm(A, 1) * np.linalg.norm(np.linalg.inv(A), 1))


@pytest.mark.parametrize('inlet', INLETS)
def test_cf4_one_dimensional_reduction(inlet):
    spec = redr(inlet)
    sys2 = build(spec)
    om = np.array(OMEGA_CF)
    h = vn.rz_flow_transfers(sys2, [u50_rz()], ring('none', (0, 1)), om, m_max=0)['h'][:, 0]
    twin = vn.channel_flow_transfers(xz_twin(inlet), [u50_xz()],
                                     vn.flow_source('blk', psd=1.0, columns=(0, 1),
                                                    redistribution='none'), om)['h'][:, 0]
    for i, w in enumerate(om):
        e = abs(h[i] - twin[i]) / abs(twin[i])
        k1 = kappa1(spec, float(w))
        bound = max(1e-12, 10.0 * k1 * EPS)
        emit(f'CF4 REDR {inlet} omega={w:g}: e = {e:.3e}, bound {bound:.3e} (kappa_1 {k1:.3e}, '
             f'margin {bound / max(e, 1e-300):.0f}x)')
        assert e <= bound, (w, e, bound)
    # the 2-D response is uniform in r (a wall-side point reads the same)
    pts = [modal.DiskInCoreDetector(f'p{j}', r, th, 47.5, 52.5, normalization='own')
           for j, (r, th) in enumerate(((0.0, 0.0), (20.0, 30.0), (60.0, 200.0)))]
    hp = vn.rz_flow_transfers(sys2, pts, ring('none', (0, 1)), np.array([1.0]), m_max=0)['h'][0]
    assert np.max(np.abs(hp - hp[0])) <= 1e-10 * abs(hp[0])


# ===========================================================================
# CF5 convergence in m_max
# ===========================================================================

CF5_CPS = (16, 32, 64, 128)


@functools.lru_cache(maxsize=None)
def cf5_run(spec: Spec):
    return module_transfers(spec, 'CHAN', 'conserved', OMEGA_FOUR, m_max=128,
                            checkpoints=CF5_CPS, with_elec=False)


def _d(res, sl):
    hc = res['h_checkpoints'][:, :, sl]
    out = {}
    for q, M in enumerate(CF5_CPS[:-1]):
        a, b = hc[q], hc[q + 1]
        out[M] = float((np.abs(a - b).max(axis=1) / np.abs(b).max(axis=1)).max())
    return out


@pytest.mark.parametrize('spec', [sys_r('mixed'), pytest.param(sys_r('mixed', 30, 64),
                                                                 marks=full_only)],
                         ids=['15x32', '30x64'])
def test_cf5_convergence_in_m_max(spec):
    res = cf5_run(spec)
    assert res['orders_solved'] == list(range(129)) and res['m_max'] == 128
    assert res['checkpoints'] == list(CF5_CPS)
    assert np.array_equal(res['h_checkpoints'][-1], res['h'])
    d_sa = _d(res, slice(0, N_SA))
    d_in = _d(res, slice(N_SA, N_SA + 3))
    emit(f'CF5 {build(spec).name}: SA d(16) {d_sa[16]:.3e} (reported), d(32) {d_sa[32]:.3e} '
         f'(gate 1e-5), d(64) {d_sa[64]:.3e} (gate 1e-6); in-core d(16) {d_in[16]:.3e}, '
         f'd(32) {d_in[32]:.3e}, d(64) {d_in[64]:.3e} (reported); {res["wall_s"]:.1f} s')
    assert d_sa[32] <= 1e-5, d_sa
    assert d_sa[64] <= 1e-6, d_sa
    # the truncation is visible at 16 (the checkpoints are distinct sums)
    assert d_sa[16] > d_sa[32] > 0.0


# ===========================================================================
# CF6 CSD and records plumbing
# ===========================================================================

def lr_h(omega):
    return np.asarray(LR_A)[None, :] / (1.0 + 0.5j * np.asarray(omega))[:, None]


def stand_in(name='ch', psd=None):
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


def _arrays_equal(a: dict, b: dict):
    keys = [k for k, v in b.items() if isinstance(v, np.ndarray)]
    assert keys
    for k in keys:
        assert k in a and isinstance(a[k], np.ndarray), k
        assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, k
        assert np.array_equal(a[k], b[k]), k
    return keys


def test_cf6a_csd_equals_stand_in():
    om = np.array(OMEGA_Q)
    h = lr_h(om)
    src = chan('conserved')
    res = vn.localized_csd(h[None], [src], om)
    ref = vn.localized_csd(h[None], [stand_in()], om)
    assert np.array_equal(res['S_y'], ref['S_y'])
    assert np.array_equal(res['S_q'][:, 0], src.psd_column(om))
    _arrays_equal(res, ref)
    assert res['sources'] == ('ch',)
    own = lorentz(1.0, 1.0, om)[:, None, None] * h[:, :, None] * h.conj()[:, None, :]
    assert _e(res['S_y'], own) <= 1e-14
    s_e = noise_from(h, lorentz(1.0, 1.0, om))
    two = vn.localized_csd(np.stack([h, 0.5 * h]), [src, ring('none', (3,), name='r3')], om,
                           noise_csd=s_e)
    two_ref = vn.localized_csd(np.stack([h, 0.5 * h]), [stand_in(), stand_in('r3')], om,
                               noise_csd=s_e)
    assert np.array_equal(two['S_y'], two_ref['S_y'])
    # a single DiskFlowSource is accepted as is
    one = vn.localized_csd(h[None], src, om)
    assert np.array_equal(one['S_y'], res['S_y'])


def test_cf6a_csd_on_rz_flow_transfers():
    spec = sys_r('mixed')
    om = np.array([0.3, 3.0])
    src = chan('conserved')
    h = vn.rz_flow_transfers(build(spec), dr(), src, om, m_max=8)['h']
    res = vn.localized_csd(h[None], [src], om)
    ref = vn.localized_csd(h[None], [stand_in()], om)
    assert np.array_equal(res['S_y'], ref['S_y'])


@pytest.mark.parametrize('index', (0, 1))
def test_cf6b_records_equal_stand_in(index):
    bins, f_b, om_b = band_grid()
    assert bins.size == 4873
    h = lr_h(om_b)
    s_e = noise_from(h, lorentz(1.0, 1.0, om_b))
    src = chan('conserved')
    seed = np.random.SeedSequence(ENTROPY_LR).spawn(R_SEEDS)[index]
    seed2 = np.random.SeedSequence(ENTROPY_LR).spawn(R_SEEDS)[index]
    res = vn.localized_records(h[None], [src], FS, N, BAND_HZ, seed, noise_csd_band=s_e)
    ref = vn.localized_records(h[None], [stand_in()], FS, N, BAND_HZ, seed2, noise_csd_band=s_e)
    keys = _arrays_equal(res, ref)
    assert 'x' in keys and 'S_aug' in keys
    assert res['channels'] == ('q:ch', 0, 1, 2, 3) == ref['channels']
    assert res['units'][0] == 'cm/s' and res['units'] == ref['units']
    assert res['source_channels'] == (0,) and res['detector_channels'] == (1, 2, 3, 4)
    assert res['x'].shape == (5, N)


# ===========================================================================
# CF8 API and refusals
# ===========================================================================

def test_cf8_disk_flow_source_construction():
    s = chan('none')
    assert isinstance(s, vn.DiskFlowSource)
    assert s.kind == 'disk_flow' and s.amplitude_unit == 'cm/s'
    assert s.shape.describe() == modal.disk_channel(CHAN_R, 0.0, CHAN_A).describe()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.redistribution = 'conserved'
    om = np.array([0.05, 0.3, 1.0, 7.0, 30.0])
    c = chan('none', psd=vn.lorentzian_psd(2.5, 0.4)).psd_column(om)
    assert np.max(np.abs(c - lorentz(2.5, 0.4, om)) / lorentz(2.5, 0.4, om)) <= 1e-15
    assert np.array_equal(chan('none', psd=3.0).psd_column(om), np.full(5, 3.0))
    with pytest.raises(ValueError):
        s.psd_column(np.array([0.0, 1.0]))
    # direct construction runs the same validation
    with pytest.raises(ValueError):
        vn.DiskFlowSource('x', 1.0, modal.disk_point(10.0, 0.0), 'none')
    with pytest.raises(TypeError):
        vn.disk_flow_source('q', psd=1.0, shape=modal.disk_channel(10.0, 0.0, 1.0))
    with pytest.raises(TypeError):
        vn.disk_flow_source('q', 1.0, modal.disk_channel(10.0, 0.0, 1.0), 'none')


@pytest.mark.parametrize('kwargs, match', [
    (dict(shape=modal.disk_point(10.0, 0.0)), 'channel'),
    (dict(shape='channel'), 'DiskShape'),
    (dict(shape=None), 'DiskShape'),
    (dict(shape=modal.DiskInCoreDetector('d', 1.0, 0.0, 1.0, 2.0)), 'DiskShape'),
    (dict(redistribution='partial'), 'redistribution'),
    (dict(redistribution=None), 'redistribution'),
    (dict(psd=-1.0), 'psd'),
    (dict(psd=float('nan')), 'psd'),
    (dict(psd='lorentzian'), 'psd'),
    (dict(psd=None), 'psd'),
    (dict(name=''), 'name'),
    (dict(name=3), 'name'),
])
def test_cf8_disk_flow_source_refusals(kwargs, match):
    args = dict(name='q', psd=1.0, shape=modal.disk_channel(10.0, 0.0, 1.0),
                redistribution='none')
    args.update(kwargs)
    name = args.pop('name')
    with pytest.raises(ValueError, match=match):
        vn.disk_flow_source(name, **args)


@functools.lru_cache(maxsize=None)
def _no_family_system():
    med, _ = medium(1)
    return fv2d.system_2d(fv2d.grid_rz(R_CM, H, 6, 8), 20.0, 'open', med, [],
                          verified_band_rad_s=BAND)


@functools.lru_cache(maxsize=None)
def _xz_system():
    med, pre = medium(1)
    return fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 6, 8), 20.0, 'open', med, pre,
                          verified_band_rad_s=BAND)


def _calls(sys2, src, dets=None, om=(1.0,), m_max=2):
    dets = list(dr()) if dets is None else dets
    return [lambda: vn.rz_flow_weights(sys2, src, m_max=m_max),
            lambda: vn.rz_flow_forcing(sys2, src, 0, m_max=m_max),
            lambda: vn.rz_flow_transfers(sys2, dets, src, np.array(om), m_max=m_max)]


def test_cf8_system_refusals():
    for src in (chan('none'), ring('none', (11,))):
        for bad in (None, 'sys', build(sys_r()).grid, ns):
            for call in _calls(bad, src):
                with pytest.raises(ValueError, match='System2D'):
                    call()
        for call in _calls(_xz_system(), src, dets=[u50_xz()]):
            with pytest.raises(ValueError, match='r-z'):
                call()
        sup = build(Spec('R', 'mixed', 15, 32, nu_scale=0.9))
        assert sup.phi0 is None
        assert vn.rz_flow_weights(sup, src, m_max=2)['cos'].shape == (3, 15)
        for call in _calls(sup, src)[1:]:
            with pytest.raises(ValueError, match='critical state'):
                call()
        for call in _calls(_no_family_system(), src, dets=[u50_rz()])[1:]:
            with pytest.raises(ValueError, match='precursor'):
                call()
    # the x-z routes refuse an r-z system and name the r-z functions
    with pytest.raises(ValueError, match='rz_flow'):
        vn.channel_flow_forcing(build(sys_r()), ring('none', (11,)))


def test_cf8_source_shape_and_column_refusals():
    sys2 = build(sys_r())
    for cols in ((15,), (14, 15), (0, 40)):
        for call in _calls(sys2, ring('none', cols)):
            with pytest.raises(ValueError, match='outside'):
                call()
    assert vn.rz_flow_weights(sys2, ring('none', (0, 14)), m_max=0)['cos'][0][[0, 14]].tolist() \
        == [1.0, 1.0]
    for call in _calls(sys2, ring('conserved', tuple(range(15)))):
        with pytest.raises(ValueError, match='conserved'):
            call()
    assert np.array_equal(vn.rz_flow_weights(sys2, ring('none', tuple(range(15))),
                                             m_max=0)['cos'][0], np.ones(15))
    # a section beyond the disk: refused naming the source (the input)
    for sh in ((72.0, 0.0, 5.0), (0.0, 0.0, 75.5), (74.0, 90.0, 1.5)):
        src = vn.disk_flow_source('far', psd=1.0, shape=modal.disk_channel(*sh),
                                  redistribution='none')
        for call in _calls(sys2, src):
            with pytest.raises(ValueError, match="disk flow source 'far'.*outside"):
                call()
    # a section exactly at the wall is accepted
    edge = vn.disk_flow_source('edge', psd=1.0, shape=modal.disk_channel(70.0, 0.0, 5.0),
                               redistribution='conserved')
    assert vn.rz_flow_weights(sys2, edge, m_max=1)['area_rest'] > 0.0
    # 'conserved' with A_R <= 0: the section is the whole disk
    whole = vn.disk_flow_source('whole', psd=1.0, shape=modal.disk_channel(0.0, 0.0, R_CM),
                                redistribution='conserved')
    for call in _calls(sys2, whole):
        with pytest.raises(ValueError, match='conserved'):
            call()
    whole_none = dataclasses.replace(whole, redistribution='none')
    assert np.all(vn.rz_flow_weights(sys2, whole_none, m_max=0)['cos'][0] == 1.0) or \
        np.max(np.abs(vn.rz_flow_weights(sys2, whole_none, m_max=0)['cos'][0] - 1.0)) <= 1e-12
    # not a flow source
    loc = stand_in()
    for bad in (loc, 'ch', None):
        for call in _calls(sys2, bad):
            with pytest.raises(ValueError, match='FlowSource'):
                call()


@pytest.mark.parametrize('m_max', (-1, 1.5, True, np.bool_(True), '3', None, 2.0))
def test_cf8_m_max_refusals(m_max):
    sys2 = build(sys_r())
    for call in _calls(sys2, chan('none'), m_max=m_max):
        with pytest.raises(ValueError, match='m_max'):
            call()


def test_cf8_m_max_numpy_integer_and_zero():
    sys2 = build(sys_r())
    w = vn.rz_flow_weights(sys2, chan('none'), m_max=np.int64(3))
    assert w['m_max'] == 3 and w['cos'].shape == (4, 15)
    r = vn.rz_flow_transfers(sys2, [u50_rz()], chan('none'), np.array([1.0]), m_max=0)
    assert r['orders_solved'] == [0] and r['backward_error'].shape == (1, 1, 1)


@pytest.mark.parametrize('order', (-1, 3, 1.0, True, None))
def test_cf8_order_refusals(order):
    with pytest.raises(ValueError, match='order'):
        vn.rz_flow_forcing(build(sys_r()), chan('none'), order, m_max=2)


@pytest.mark.parametrize('cps', [(-1,), (3,), (0, 3), (True,), (1.5,), 'ab', 3, (None,)])
def test_cf8_checkpoint_refusals(cps):
    with pytest.raises(ValueError, match='checkpoints'):
        vn.rz_flow_transfers(build(sys_r()), [u50_rz()], chan('none'), np.array([1.0]),
                             m_max=2, checkpoints=cps)


def test_cf8_checkpoints_sorted_and_at_bounds():
    r = vn.rz_flow_transfers(build(sys_r()), [dr()[N_SA]], chan('none'), np.array([1.0]),
                             m_max=2, checkpoints=[2, 0])
    assert r['checkpoints'] == [0, 2]
    assert np.array_equal(r['h_checkpoints'][1], r['h'])
    assert not np.array_equal(r['h_checkpoints'][0], r['h'])


def test_cf8_detector_method_omega_refusals():
    sys2 = build(sys_r())
    src = chan('none')
    nsd = ns.Detector('d', 'window', x_lo_cm=70.0, x_hi_cm=80.0, normalization='own')
    for dets in ([nsd], [], [u50_rz(), nsd], [u50_xz()], 'u50', 5, [u50_rz(), u50_rz()]):
        with pytest.raises(ValueError, match='detector'):
            vn.rz_flow_transfers(sys2, dets, src, np.array([1.0]), m_max=1)
    # a detector outside the disk (fv2d's own refusal passes through)
    with pytest.raises(ValueError, match='outside'):
        vn.rz_flow_transfers(sys2, [modal.DiskInCoreDetector('far', 80.0, 0.0, 1.0, 2.0)], src,
                             np.array([1.0]), m_max=1)
    for method in ('lu', 'Adjoint', None, ''):
        with pytest.raises(ValueError, match='method'):
            vn.rz_flow_transfers(sys2, [u50_rz()], src, np.array([1.0]), m_max=1, method=method)
    for method in ('adjoint', 'forward'):
        for om in ([0.0], [-1.0], [1.0, 0.0], [float('nan')], [float('inf')], [],
                   [[1.0, 2.0]]):
            with pytest.raises(ValueError, match='omega_rad_s'):
                vn.rz_flow_transfers(sys2, [u50_rz()], src, np.array(om), m_max=1,
                                     method=method)


def test_cf8_flags_and_record():
    spec = sys_r('mixed')
    sys2 = build(spec)
    rec = fv2d.advected_omega_res(sys2)
    lo = rec['omega_res_rad_s']
    assert lo < BAND[0]           # SYS-R (15, 32): every band omega is flagged
    om = np.sort(np.array([0.5 * lo, 0.95 * lo, 1.05 * lo, 0.1, 1.0, 2.0e+3]))
    for src in (chan('conserved', 45.0), ring('none', (11,))):
        for method in ('adjoint', 'forward'):
            res = vn.rz_flow_transfers(sys2, [u50_rz()], src, om, m_max=2, method=method)
            own = om > lo
            assert res['advected_above_omega_res'].dtype == bool
            assert np.array_equal(res['advected_above_omega_res'], own)
            assert own.any() and (~own).any()
            assert res['advected_omega_res'] == rec
            assert res['exact_route_checked'].shape == om.shape
            assert res['exact_route_checked'].dtype == bool
            assert not res['exact_route_checked'].any()
            assert res['exact_route_note'] == EXACT_NOTE
            assert np.array_equal(res['below_verified_band'], om < BAND[0])
            assert np.array_equal(res['above_verified_band'], om > BAND[1])
            assert tuple(res['verified_band_rad_s']) == BAND
            assert np.array_equal(res['omega_rad_s'], om)
            assert np.max(np.abs(res['f_hz'] - om / TWO_PI) / (om / TWO_PI)) <= 1e-15


def test_cf8_transfer_record_contents():
    spec = sys_r('mixed')
    sys2 = build(spec)
    src = chan('conserved', 45.0)
    res = vn.rz_flow_transfers(sys2, dr(), src, np.array([1.0, 2.0]), m_max=3)
    w = vn.rz_flow_weights(sys2, src, m_max=3)
    fo = res['forcing']
    for k in ('weights_cos', 'weights_sin'):
        assert np.array_equal(fo[k], w[k.replace('weights_', '')]), k
    assert np.array_equal(fo['areas'], w['areas'])
    for k in ('area_set', 'area_rest', 'conserved_coefficient', 'redistribution', 'columns',
              'rest_columns'):
        assert fo[k] == w[k], k
    assert fo['orders_solved'] == [0, 1, 2, 3] and len(fo['max_abs_b']) == 4
    for m in range(4):
        assert fo['max_abs_b'][m] == max(module_forcing(spec, src, m, 3, w)['max_abs_b']
                                         for w in (1.0, 2.0))
    assert 'omega_rad_s' not in fo
    assert res['source'] == src.describe()
    assert [d['name'] for d in res['detectors']] == [d.name for d in dr()]
    assert res['system'] == sys2.describe()
    assert len(res['units']) == len(dr()) and all('cm/s' in u for u in res['units'])
    assert isinstance(res['definition'], str) and 'trans' in res['definition']
    assert res['y0'].shape == (len(dr()),)


def test_cf8_describe_conventions_exports():
    s = chan('conserved', 45.0)
    d = s.describe()
    assert d['name'] == 'ch'
    assert d['transport_law']['status'] == 'grounded'
    assert 'fv2d' in d['transport_law']['grounding']
    for k in ('strength', 'spectrum', 'channel', 'redistribution'):
        assert d[k]['status'] == 'labeled assumption', k
    assert d['channel']['shape'] == modal.disk_channel(CHAN_R, 45.0, CHAN_A).describe()
    assert d['redistribution']['value'] == 'conserved'
    assert d['amplitude_unit']['value'] == 'cm/s'
    assert d['kind']['value'] == 'disk_flow'
    lit = d['literature']
    assert 'chvala-2024-msrr-ssl.md' in lit['ssl']
    assert 'pazsit-2009-ssm2009-38.md' in lit['ssm09']
    assert 'dykin-2016-ane90.md' in lit['ane90']
    assert isinstance(d['model'], str) and d['model']
    assert chan('none').describe()['redistribution']['value'] == 'none'
    conv = vn.conventions()
    for k in ('rz_flow_source', 'rz_flow_weights', 'rz_flow_forcing', 'rz_flow_transfer',
              'rz_flow_records'):
        assert isinstance(conv[k], str) and conv[k], k
    assert EXACT_NOTE in conv['rz_flow_transfer']
    assert "'q:<name>'" in conv['rz_flow_records'] and 'cm/s' in conv['rz_flow_records']
    for k in ('flow_source', 'flow_weights', 'flow_forcing', 'flow_transfer', 'flow_records'):
        assert isinstance(conv[k], str) and conv[k], k
    for name in ('DiskFlowSource', 'disk_flow_source', 'rz_flow_weights', 'rz_flow_forcing',
                 'rz_flow_transfers', 'FlowSource', 'flow_source', 'channel_flow_transfers'):
        assert name in vn.__all__, name
        assert hasattr(vn, name), name


def test_cf8_fresh_import_loads_no_solver():
    code = (
        'import sys\n'
        'import msrnoise.void_noise as vn\n'
        'vn.disk_flow_source\n'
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
# CF7 reported (full; none judged)
# ===========================================================================

CF7_LOG = np.geomspace(0.1, 30.0, 25)


@functools.lru_cache(maxsize=None)
def cf7_run(spec: Spec, key: str, red: str):
    om = tuple(np.unique(np.concatenate([np.array(OMEGA_Q), CF7_LOG])))
    m_max = 0 if key == 'RING' else 64
    return om, module_transfers(spec, key, red, om, m_max=m_max, with_elec=False)


@full_only
@pytest.mark.parametrize('nr, nz', [(15, 32), (30, 64)], ids=['15x32', '30x64'])
def test_cf7_i_ii_iv_v_vii(nr, nz):
    spec = sys_r('mixed', nr, nz)
    for key in ('RING', 'CHAN'):
        for red in REDISTRIBUTIONS:
            om, res = cf7_run(spec, key, red)
            om = np.array(om)
            q = np.array([np.argmin(np.abs(om - w)) for w in OMEGA_Q])
            h = res['h']
            a = np.abs(h[q, :N_SA])
            spread = (a.max(axis=1) - a.min(axis=1)) / a.mean(axis=1)
            emit(f'CF7 (i) {nr}x{nz} {key} {red}: SA spread ' +
                 ', '.join(f'{w:.3g}:{s:.3e}' for w, s in zip(OMEGA_Q, spread)))
            if key == 'CHAN':
                Y = modal.ring_harmonics(h[q, :N_SA], 8, 6, axis=1)
                mag = np.abs(Y).reshape(len(q), 8, 6).max(axis=2)
                for w, row in zip(OMEGA_Q, mag):
                    emit(f'CF7 (i) {nr}x{nz} CHAN {red} omega={w:.3g}: max_k |Y_l,k|, l=0..7: ' +
                         ', '.join(f'{v:.3e}' for v in row))
            ph = np.angle(h[q, N_SA] / h[q, N_SA + 2])
            emit(f'CF7 (ii) {nr}x{nz} {key} {red}: arg(h_c75/h_x75) ' +
                 ', '.join(f'{w:.3g}:{p:+.4f}' for w, p in zip(OMEGA_Q, ph)))
            if red == 'conserved':
                band = (om >= BAND_HZ[0] * TWO_PI) & (om <= BAND_HZ[1] * TWO_PI)
                apsd = lorentz(1.0, 1.0, om[band])[:, None] * np.abs(h[band]) ** 2
                var = np.trapezoid(apsd, om[band] / TWO_PI, axis=0)
                emit(f'CF7 (iv) {nr}x{nz} {key} conserved: band variance (trapezoid on '
                     f'{int(band.sum())} omegas in 0.1-30 rad/s, Lorentzian 1.0, 1.0 s) SA min '
                     f'{var[:N_SA].min():.4e} max {var[:N_SA].max():.4e}; c75 {var[N_SA]:.4e}, '
                     f'o75 {var[N_SA + 1]:.4e}, x75 {var[N_SA + 2]:.4e}')
            emit(f'CF7 (vii) {nr}x{nz} {key} {red}: {om.size} omegas, m_max '
                 f'{res["m_max"]}: {res["wall_s"]:.1f} s')
    bins, f_b, om_b = band_grid()
    lo = fv2d.advected_omega_res(build(spec))['omega_res_rad_s']
    emit(f'CF7 (v) {nr}x{nz}: advected_omega_res {lo:.4g} rad/s; fraction of the {om_b.size} '
         f'band bins flagged {float(np.mean(om_b > lo)):.4f}')


@full_only
def test_cf7_iii_static_ring_blockage():
    for nr, nz in ((15, 32), (30, 64)):
        base = build(sys_r('mixed', nr, nz, ring3=19.0))
        y_ref = fv2d.rz_static_readings(base, dr())
        for fac in (0.75, 0.5, 0.25):
            s2 = build(sys_r('mixed', nr, nz, ring3=19.0 * fac))
            y = fv2d.rz_static_readings(s2, dr())
            emit(f'CF7 (iii) {nr}x{nz} ring 3 at {fac:g} of 19.0 cm/s: s/s(1.0) - 1 = '
                 f'{s2.nu_scale / base.nu_scale - 1:+.4e}; readings/ref - 1: SA a0_z3 '
                 f'{y[sa_index(0, 2)] / y_ref[sa_index(0, 2)] - 1:+.3e}, c75 '
                 f'{y[N_SA] / y_ref[N_SA] - 1:+.3e}, x75 {y[N_SA + 2] / y_ref[N_SA + 2] - 1:+.3e}')


@functools.lru_cache(maxsize=None)
def _crit_medium(loop, r):
    med, pre = medium(1)
    med = dict(med, sigma_a=0.01)
    nsf = flowing.critical_nu_sigma_f(med, pre, H, loop, r, left='zero_flux', right='zero_flux')
    return dict(med, nu_sigma_f=float(nsf)), pre


def _overlap(n, lo=47.5, hi=52.5):
    e = H * np.arange(n + 1) / n
    return np.clip(np.minimum(e[1:], hi) - np.maximum(e[:-1], lo), 0.0, None)


@functools.lru_cache(maxsize=None)
def _exact(inlet, nz):
    loop = None if inlet == 'open' else TAU
    r = R_INLET[inlet]
    med, pre = _crit_medium(loop, r)
    mesh = slab_1d(H, nz)
    ov = _overlap(nz)
    st = flowing.static_reference_cell_averages(med, pre, H, loop, r, mesh, sigma_a=0.01,
                                                left='zero_flux', right='zero_flux')
    den = ov @ np.asarray(st['phi0']).ravel()
    out = []
    for w in OMEGA_FOUR:
        pr = flowing.propagating_reference_cell_averages(
            med, pre, mesh, w, loop, r, {'u': 1.0}, k=0.0, sigma_a=0.01,
            left='zero_flux', right='zero_flux')
        out.append((ov @ np.asarray(pr['phi']).ravel()) / den)
    return np.array(out)


@full_only
@pytest.mark.parametrize('inlet', INLETS)
def test_cf7_vi_exact_reference(inlet):
    errs = {}
    nzs = (32, 64, 128, 256, 512)
    for nz in nzs:
        h = vn.rz_flow_transfers(build(redr(inlet, nz)), [u50_rz()], ring('none', (0, 1)),
                                 np.array(OMEGA_FOUR), m_max=0)['h'][:, 0]
        ex = _exact(inlet, nz)
        errs[nz] = np.abs(h - ex) / np.abs(ex)
    for i, w in enumerate(OMEGA_FOUR):
        es = [errs[nz][i] for nz in nzs]
        orders = [math.log2(es[j] / es[j + 1]) for j in range(len(nzs) - 1)]
        emit(f'CF7 (vi) REDR {inlet} omega={w:g}: e ' +
             ', '.join(f'{nz}:{e:.4e}' for nz, e in zip(nzs, es)) + '; orders ' +
             ', '.join(f'{o:.3f}' for o in orders))
        assert all(np.isfinite(es))
