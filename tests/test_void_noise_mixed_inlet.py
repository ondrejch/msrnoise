"""Checks M0-M8 of card TASK-20261221-02 P1: the flow forcing of
msrnoise.void_noise on a 'mixed' inlet of an msrnoise.fv2d system, x-z
(channel_flow_*) and r-z (rz_flow_*, a ring and a channel section).

The inlet row of column i and family c is u_i(t) [C_i,0(t) - C_in(t)]/dz_0
with C_in(t) = r exp(-lambda tau) sum_j w_j(t - tau) C_j,out(t - tau), w_j =
u_j A_j/sum_k u_k A_k. Linearized for delta u_j = c_j delta_u:

    b_i = -(c_i/dz_0)[C0_i,0 - C0_in] + (u_i/dz_0) h(omega) sum_j dw_j C0_j,out,
    C0_in = h(0) sum_j w_j C0_j,out,  dw_j = (c_j A_j - w_j sum_l c_l A_l)/Q,

h(omega) = r exp(-(lambda + i omega) tau). The code before the correction had
h(0) on both terms.

References, derived here from these equations. No test of this module calls
``fv2d.block_velocity_derivative``:

* M0: every row of the forcing against ``own_forcing`` above (the interior
  rows -c_i (C0_k - C0_(k-1))/dz_k), on the static state of the system; the
  six systems of the P2c and P2d modules and the graded two-family systems
  of M2, all inlets there.
* M1: the first harmonic of the nonlinear flow-weighted mixing of fixed
  outlet concentrations with u_j(t) = u_j + eps c_j cos(omega t), 4096
  samples per period.
* M2: ``OwnFV``, a dense finite-volume operator written here row by row from
  the balance equations (two groups with down- and up-scatter, two families,
  5 x 7 graded cells, x-z and r-z, orders m of the cylinder), with its own
  critical state (dense eigen-solve): the state against ``fv2d.solve`` on the
  module's ``source_c``, and the transfers of both methods over an omega
  axis, sections with orders 0..2 included.
* M3: the nonlinear time-dependent rows of the same system, with u(t),
  w(t - tau) and C_out(t - tau), evaluated on x0 + eps Re(X exp(i omega t)):
  first harmonic of the residual.
* M4: a Chebyshev collocation of the continuous r-z equations (the radial
  variable r^2, so that the axis is a regular point) for u(r) = 20 (1 - 0.6
  (r/R)^2) and the speed patterns exp(-(r/20)^2) and the same less its area
  mean, the module's forcing summed over single rings.
* M6: the refusals and the record; M7: at uniform speed with every column in
  the set the weights do not change, so omega has no effect.

Each of M0-M4 also evaluates the uncorrected form (the module's own forcing
at omega = 0, used at omega > 0) and requires it to miss by the stated
"power" (so a weakened test fails).

``MSRNOISE_VOID_MIXED_FULL=1`` adds M4 at (96, 96) with the ratio per
halving. No test pins a kernel-dependent double.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import os

import numpy as np
import pytest

from msrnoise import fv2d, modal
from msrnoise import noise_field as nf
from msrnoise import void_noise as vn
from msrnoise.mesh import Mesh1D

FULL = os.environ.get('MSRNOISE_VOID_MIXED_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_VOID_MIXED_FULL=1')

TWO_PI = 2.0 * np.pi
BAND = (0.1, 1.0e3)
REDISTRIBUTIONS = ('none', 'conserved')
OMEGA_M0 = (0.1, 1.0, 10.0, 30.0)
CHAN = modal.disk_channel(57.5, 0.0, 5.0)            # in ring 3 of SYS-R
SMALL_CHAN = modal.disk_channel(40.0, 0.0, 7.0)      # over columns 1 and 2 of the small r-z grid


@pytest.fixture
def emit(record_property):
    """Print a value and store it in the junit XML."""
    count = [0]

    def put(msg):
        print(msg)
        record_property(f'value_{count[0]:03d}', msg)
        count[0] += 1
    return put


# ===========================================================================
# systems
# ===========================================================================

def mesh_of(edges) -> Mesh1D:
    e = np.asarray(edges, dtype=float)
    return Mesh1D(0.5 * (e[1:] + e[:-1]), np.diff(e), float(e[-1]))


@dataclasses.dataclass(frozen=True)
class Case:
    """A system by its own data: geometry, transverse and axial edges, column
    speeds, inlet, loop, medium, families."""
    geometry: str
    x_edges: tuple
    z_edges: tuple
    speeds: tuple
    inlet: str = 'mixed'
    tau: float = 8.0
    r: float = 0.9
    medium: str = '1g'
    faces_x: tuple = ('zero_flux', 'zero_flux')
    name: str = 'case'

    @property
    def nx(self):
        return len(self.x_edges) - 1

    @property
    def dz(self):
        return np.diff(np.array(self.z_edges))

    @property
    def u(self):
        return np.array(self.speeds)

    def areas(self):
        e = np.array(self.x_edges)
        return np.diff(e) if self.geometry == 'xz' else math.pi * np.diff(e ** 2)

    def data(self):
        """(medium dict, families)."""
        if self.medium == 'own2g':
            return own_two_group()
        key = {'1g': 'msr_1g_flowing', '2g': 'msr_2g_flowing', '1g2f': 'msr_1g_flowing'}[
            self.medium]
        m = nf.C8_MEDIA[key]
        pre = [dict(p) for p in m['precursors']]
        if self.medium == '1g2f':
            pre = [{'beta': 0.0040, 'lambda': 0.0784}, {'beta': 0.0024, 'lambda': 0.4}]
        return dict(m['medium']), pre

    def h(self, lam, omega):
        """The loop: decay and delay, no library call."""
        return 0.0 if self.inlet == 'open' else \
            self.r * np.exp(-(lam + 1j * float(omega)) * self.tau)


def own_two_group():
    """Two groups with up-scatter, two families of different decay and spectrum."""
    med = dict(D=[1.4, 0.7], v=[2.0e7, 3.5e5], sigma_a=[0.003, 0.018], u=20.0,
               nu_sigma_f=[0.0016, 0.021], chi_prompt=[0.97, 0.03],
               scatter=[[0.0, 0.0004], [0.0095, 0.0]])
    pre = [{'beta': [0.0031, 0.0036], 'lambda': 0.05, 'chi': [1.0, 0.0]},
           {'beta': [0.0029, 0.0024], 'lambda': 0.21, 'chi': [0.9, 0.1]}]
    return med, pre


@functools.lru_cache(maxsize=None)
def build(case: Case):
    med, pre = case.data()
    zm = mesh_of(case.z_edges)
    if case.geometry == 'xz':
        grid = fv2d.grid_xz(case.x_edges[-1], x_edges=list(case.x_edges), z_mesh=zm)
    else:
        grid = fv2d.grid_rz(case.x_edges[-1], r_edges=list(case.x_edges), z_mesh=zm)
    return fv2d.system_2d(grid, case.u, case.inlet, med, pre,
                          loop_time_s=None if case.inlet == 'open' else case.tau,
                          return_fraction=1.0 if case.inlet == 'open' else case.r,
                          faces_x=case.faces_x, verified_band_rad_s=BAND, name=case.name)


def small(geometry, inlet='mixed'):
    """5 x 7 graded cells, two groups, two families. The radial edges are
    chosen so that the weights of both column sets of m0_sources change by
    enough for the stated powers (the slow and fast annuli nearly cancel on
    other edges)."""
    x_edges = ((0.0, 13.0, 23.0, 38.0, 46.0, 62.0) if geometry == 'xz' else
               (0.0, 16.0, 37.0, 61.0, 87.0, 97.0))
    return Case(geometry, x_edges,
                (0.0, 7.0, 17.0, 26.0, 40.0, 49.0, 61.0, 70.0),
                (20.0, 17.0, 9.0, 14.0, 8.0), inlet, 8.0, 0.85, 'own2g',
                name=f'small-{geometry}-{inlet}')


def _xz32(name, medium, graded=False):
    t = np.linspace(0.0, 1.0, 33)
    e = 100.0 * (t ** 1.4 if graded else t)
    mean = 1.0 + 0.3 * 100.0 / (math.pi * np.diff(e)) * np.diff(np.sin(math.pi * e / 100.0))
    u = 20.0 * mean
    u[16] *= 0.5
    return Case('xz', tuple(e), tuple(100.0 * t), tuple(u), medium=medium, name=name)


def _rz15(name, medium):
    e = np.linspace(0.0, 75.0, 16)
    c = 0.5 * (e[1:] + e[:-1])
    u = np.select([c < 30.0, c < 50.0, c < 65.0], [24.0, 22.0, 9.5], 16.0)
    return Case('rz', tuple(e), tuple(np.linspace(0.0, 100.0, 33)), tuple(u), medium=medium,
                name=name)


SYS_V, SYS_V2, SYS_G = _xz32('SYS-V', '1g'), _xz32('SYS-V2', '2g'), _xz32('SYS-G', '1g', True)
SYS_R, SYS_R2, SYS_RF = _rz15('SYS-R', '1g'), _rz15('SYS-R2', '2g'), _rz15('SYS-RF', '1g2f')
SMALL = [small('xz'), small('rz')]


# ===========================================================================
# sources and own weights
# ===========================================================================

def ring(red, columns, name='q'):
    return vn.flow_source(name, psd=1.0, columns=columns, redistribution=red)


def section(red, shape=CHAN, name='q'):
    return vn.disk_flow_source(name, psd=1.0, shape=shape, redistribution=red)


def ring_changes(case: Case, red, columns) -> np.ndarray:
    """c_j of a set of whole columns."""
    A = case.areas()
    inset = np.isin(np.arange(case.nx), columns)
    return np.where(inset, 1.0, 0.0 if red == 'none' else -A[inset].sum() / A[~inset].sum())


def section_changes(case: Case, red, shape, m_max):
    """(m_max + 1, n_r) (cos, sin) of delta u/delta_u = 1 inside the section and
    0 or -A_S/(A - A_S) outside (the projections of the indicator from fv2d)."""
    w = fv2d.rz_source_weights(build(case), shape, m_max)
    cos, sin = np.array(w['cos']), np.array(w['sin'])
    if red == 'conserved':
        A = case.areas()
        k = (cos[0] @ A) / (A.sum() - cos[0] @ A)
        cos, sin = (1.0 + k) * cos, (1.0 + k) * sin
        cos[0] -= k
    return cos, sin


def module_forcing(case: Case, source, omega, m=0, m_max=0):
    """(b, record), b the packed forcing of the module (cos part in r-z)."""
    if case.geometry == 'xz':
        f = vn.channel_flow_forcing(build(case), source, omega)
        return f['b'], f
    f = vn.rz_flow_forcing(build(case), source, m, m_max=m_max, omega_rad_s=omega)
    return f['b_cos'], f


def module_source_c(case: Case, source, omega):
    f = module_forcing(case, source, omega)[1]
    return f['source_c'] if case.geometry == 'xz' else f['source_c_cos']


# ===========================================================================
# the own forcing (all rows)
# ===========================================================================

def own_inlet_terms(case: Case, c, c0, omega, m=0):
    """(first, weight) (C, n_x): -(c_i/dz_0)[C0_i,0 - C0_in] and
    (u_i/dz_0) h(omega) sum_j dw_j C0_j,out (mixed inlet, order 0 only)."""
    _, pre = case.data()
    u, A, dz0 = case.u, case.areas(), case.dz[0]
    Q = float(np.sum(u * A))
    w = u * A / Q
    dw = (c * A - w * float(np.sum(c * A))) / Q
    first = np.zeros((len(pre), case.nx), dtype=complex)
    weight = np.zeros_like(first)
    for f, p in enumerate(pre):
        out = c0[f, :, -1]
        h0 = case.h(p['lambda'], 0.0)
        cin = h0 * (float(np.sum(w * out)) if case.inlet == 'mixed' else out)
        first[f] = -(c / dz0) * (c0[f, :, 0] - cin)
        if case.inlet == 'mixed' and m == 0:
            weight[f] = (u / dz0) * case.h(p['lambda'], omega) * float(np.sum(dw * out))
    return first, weight


def own_forcing(case: Case, c, c0, omega, m=0) -> np.ndarray:
    """(C, n_x, n_z) the linearized upwind rows of every cell."""
    b = np.zeros(c0.shape, dtype=complex)
    b[:, :, 1:] = -c[None, :, None] * np.diff(c0, axis=2) / case.dz[None, None, 1:]
    first, weight = own_inlet_terms(case, c, c0, omega, m)
    b[:, :, 0] = first + weight
    return b


# ===========================================================================
# M0 row identity
# ===========================================================================

def m0_sources(case: Case, red):
    """(label, source, column changes)."""
    if case.nx == 5:
        sets = [(2,), (0, 3)]
    elif case.geometry == 'xz':
        sets = [(16,), (0, 5, 16, 31)]
    else:
        sets = [(10, 11, 12), (0, 14)]
    out = [(str(s), ring(red, s), ring_changes(case, red, s)) for s in sets]
    if case.geometry == 'rz':
        shape = CHAN if case.nx == 15 else SMALL_CHAN
        out.append(('section', section(red, shape), section_changes(case, red, shape, 0)[0][0]))
    return out


M0_CASES = [SYS_V, SYS_V2, SYS_G, SYS_R, SYS_R2, SYS_RF] + SMALL


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('case', M0_CASES, ids=lambda c: c.name)
def test_m0_every_row_against_the_linearized_balance(case, red, emit):
    sys2 = build(case)
    c0 = np.asarray(sys2.c0)
    for label, src, c in m0_sources(case, red):
        for om in OMEGA_M0:
            b, f = module_forcing(case, src, om)
            ref = own_forcing(case, c, c0, om)
            phi_rows, c_rows = sys2.unpack(b)
            assert not np.any(phi_rows)
            scale = np.abs(ref).max()
            e = float(np.abs(c_rows - ref).max() / scale)
            before = float(np.abs(sys2.unpack(module_forcing(case, src, 0.0)[0])[1]
                                  - ref).max() / scale)
            # the size the wrong factor must have, from the closed form alone
            size = float(np.abs(own_inlet_terms(case, c, c0, om)[1]
                                - own_inlet_terms(case, c, c0, 0.0)[1]).max() / scale)
            emit(f'M0 {case.name} {label} {red} omega={om:g}: e = {e:.3e}; omega = 0 form '
                 f'{before:.3e}')
            assert e <= 1e-12, (label, om, e)
            assert size > 1e-6 and before >= 0.5 * size, (label, om, before, size)
            assert f['omega_rad_s'] == om
            assert f['max_abs_b'] == float(np.abs(b).max())


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('inlet', ('open', 'channel'))
@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m0_open_and_channel_inlets_have_no_weight_term(geometry, inlet, red):
    """The rows of the open and channel inlets; omega_rad_s is optional there
    and changes nothing, bit for bit."""
    case = small(geometry, inlet)
    sys2 = build(case)
    for label, src, c in m0_sources(case, red):
        b0, f0 = module_forcing(case, src, None)
        assert f0['omega_rad_s'] is None
        ref = own_forcing(case, c, np.asarray(sys2.c0), 0.0)
        assert np.abs(sys2.unpack(b0)[1] - ref).max() <= 1e-12 * np.abs(ref).max(), label
        for om in (0.0, 0.3, 10.0):
            b, f = module_forcing(case, src, om)
            assert np.array_equal(b, b0) and f['omega_rad_s'] == om, (label, om)


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
def test_m0_orders_above_zero_carry_the_static_inflow_only(red):
    """r-z, mixed, m >= 1: dw_j holds azimuthal averages, so there is no
    weight term; the static inflow keeps h(0) at every omega."""
    case = small('rz')
    sys2 = build(case)
    shape = modal.disk_channel(40.0, 25.0, 7.0)
    cos, sin = section_changes(case, red, shape, 3)
    c0 = np.asarray(sys2.c0)
    for m in (1, 2, 3):
        base = vn.rz_flow_forcing(sys2, section(red, shape), m, m_max=3)
        assert base['omega_rad_s'] is None
        for part, w in (('cos', cos), ('sin', sin)):
            ref = own_forcing(case, w[m], c0, 0.0, m)
            got = sys2.unpack(base['b_' + part])[1]
            assert np.abs(got - ref).max() <= 1e-12 * np.abs(ref).max(), (m, part)
        for om in (0.3, 10.0):
            f = vn.rz_flow_forcing(sys2, section(red, shape), m, m_max=3, omega_rad_s=om)
            assert np.array_equal(f['b_cos'], base['b_cos'])
            assert np.array_equal(f['b_sin'], base['b_sin'])


# ===========================================================================
# M1 the mixing junction in the time domain
# ===========================================================================

M1_CASES = [(SYS_V, 'none'), (SYS_V, 'conserved'), (SYS_RF, 'none'), (SYS_RF, 'conserved'),
            (small('xz'), 'none'), (small('rz'), 'conserved')]


@pytest.mark.parametrize('case, red', M1_CASES, ids=[f'{c.name}-{r}' for c, r in M1_CASES])
def test_m1_nonlinear_mixing_first_harmonic(case, red, emit):
    c0 = np.asarray(build(case).c0)
    _, pre = case.data()
    u, A, eps, n = case.u, case.areas(), 1e-4, 4096
    for label, src, c in m0_sources(case, red):
        first, _ = own_inlet_terms(case, c, c0, 0.0)
        for om in (0.1, 0.3, 1.0):
            t = TWO_PI / om * np.arange(n) / n
            u_late = u + eps * np.multiply.outer(np.cos(om * (t - case.tau)), c)
            w_late = u_late * A / (u_late @ A)[:, None]
            rows = {w: build(case).unpack(module_forcing(case, src, w)[0])[1][:, :, 0]
                    for w in (om, 0.0)}
            for f, p in enumerate(pre):
                c_in = case.r * math.exp(-p['lambda'] * case.tau) * (w_late @ c0[f, :, -1])
                ref = 2.0 / (n * eps) * np.sum((c_in - c_in.mean()) * np.exp(-1j * om * t))
                got, old = ((rows[w][f] - first[f]) * case.dz[0] / u for w in (om, 0.0))
                e = float(np.abs(got - ref).max() / abs(ref))
                power = float(np.abs(old - ref).min() / abs(ref))
                emit(f'M1 {case.name} {label} {red} family {f} omega={om:g}: {e:.3e}, omega = 0 '
                     f'form {power:.3e}')
                assert e <= 1e-6, (label, om, f, e)
                assert power >= 0.1, (label, om, f, power)


# ===========================================================================
# M2, M3 the own dense finite-volume system
# ===========================================================================

class OwnFV:
    """Dense rows of the balance equations, unknowns (field, column, cell),
    fields the G fluxes then the C precursor concentrations."""

    def __init__(self, case: Case):
        self.case = case
        med, self.pre = case.data()
        self.G, self.C = len(med['D']), len(self.pre)
        self.nx, self.nz = case.nx, len(case.z_edges) - 1
        self.shape = (self.G + self.C, self.nx, self.nz)
        self.N = int(np.prod(self.shape))
        self.med = {k: np.asarray(v, dtype=float) for k, v in med.items()}
        e, z = np.array(case.x_edges), np.array(case.z_edges)
        self.rc, self.zc = 0.5 * (e[1:] + e[:-1]), 0.5 * (z[1:] + z[:-1])
        self.face = np.ones(e.size) if case.geometry == 'xz' else TWO_PI * e
        self.vol = np.diff(e) if case.geometry == 'xz' else math.pi * np.diff(e ** 2)
        self.dx, self.dz = np.diff(e), np.diff(z)
        self.A0 = self._rows(np.zeros(self.G), order=0) + self._inlet(0.0)
        self.F = self.A0 - self._rows(self.med['nu_sigma_f'], order=0) - self._inlet(0.0)
        k, X = np.linalg.eig(np.linalg.solve(self.A0, self.F))
        j = int(np.argmax(np.abs(k)))
        self.s = 1.0 / float(k[j].real)
        x = X[:, j].real
        for _ in range(3):                         # power steps remove the eig roundoff
            x = np.linalg.solve(self.A0, self.F @ x)
            x /= np.abs(x).max()
        x = x.reshape(self.shape)
        nsf = self.s * self.med['nu_sigma_f']
        power = np.einsum('g,gik,i,k->', nsf, x[:self.G], self.vol, self.dz)
        self.x0 = x / power
        assert np.all(self.x0 > 0.0)

    def at(self, f, i, k):
        return (f * self.nx + i) * self.nz + k

    def _rows(self, nsf, order, omega=0.0):
        """Everything but the return of the loop at the inlet."""
        G, m = self.G, self.med
        A = np.zeros((self.N, self.N), dtype=complex if omega else float)
        beta = np.array([p['beta'] for p in self.pre])
        for i in range(self.nx):
            for k in range(self.nz):
                for g in range(G):
                    r, D = self.at(g, i, k), m['D'][g]
                    A[r, r] += m['sigma_a'][g] + m['scatter'][:, g].sum() \
                        + D * (order / self.rc[i]) ** 2 * (order > 0)
                    if omega:
                        A[r, r] += 1j * omega / m['v'][g]
                    for side in (0, 1):                                  # transverse faces
                        j, a = i + 2 * side - 1, self.face[i + side] / self.vol[i]
                        if 0 <= j < self.nx:
                            q = D * a / abs(self.rc[j] - self.rc[i])
                            A[r, r] += q
                            A[r, self.at(g, j, k)] -= q
                        else:
                            A[r, r] += 2.0 * D * a / self.dx[i]           # axis: a = 0
                        l = k + 2 * side - 1                              # axial faces
                        if 0 <= l < self.nz:
                            q = D / abs(self.zc[l] - self.zc[k]) / self.dz[k]
                            A[r, r] += q
                            A[r, self.at(g, i, l)] -= q
                        else:
                            A[r, r] += 2.0 * D / self.dz[k] ** 2
                    for h in range(G):
                        A[r, self.at(h, i, k)] -= m['scatter'][g, h] \
                            + m['chi_prompt'][g] * (1.0 - beta[:, h].sum()) * nsf[h]
                    for c, p in enumerate(self.pre):
                        A[r, self.at(G + c, i, k)] -= p['chi'][g] * p['lambda']
                for c, p in enumerate(self.pre):
                    r, rate = self.at(G + c, i, k), self.case.u[i] / self.dz[k]
                    A[r, r] += p['lambda'] + rate
                    if omega:
                        A[r, r] += 1j * omega
                    if k:
                        A[r, r - 1] -= rate
                    for g in range(G):
                        A[r, self.at(g, i, k)] -= beta[c, g] * nsf[g]
        return A

    def _inlet(self, omega):
        """The loop's return, -(u_i/dz_0) h(omega) w_j."""
        case = self.case
        E = np.zeros((self.N, self.N), dtype=complex if omega else float)
        area = case.areas()
        w = case.u * area / np.sum(case.u * area)
        for c, p in enumerate(self.pre):
            h = case.h(p['lambda'], omega)
            h = h if omega else h.real
            for i in range(self.nx):
                for j in range(self.nx):
                    E[self.at(self.G + c, i, 0), self.at(self.G + c, j, self.nz - 1)] = \
                        -case.u[i] / self.dz[0] * h * w[j]
        return E

    @functools.lru_cache(maxsize=None)
    def block(self, omega, order=0):
        A = self._rows(self.s * self.med['nu_sigma_f'], order, omega)
        return A if order else A + self._inlet(omega)

    def solve(self, b_c, omega, order=0):
        """(G + C, n_x, n_z) for a source b_c (C, n_x, n_z) on the precursor rows."""
        rhs = np.zeros(self.shape, dtype=complex)
        rhs[self.G:] = b_c
        return np.linalg.solve(self.block(omega, order), rhs.ravel()).reshape(self.shape)

    @functools.cached_property
    def fixed(self):
        """The rows that hold no speed: all but u_i(t) (C_k - C_(k-1))/dz_k."""
        A = self._rows(self.s * self.med['nu_sigma_f'], 0)
        for i in range(self.nx):
            for c in range(self.C):
                for k in range(self.nz):
                    r, rate = self.at(self.G + c, i, k), self.case.u[i] / self.dz[k]
                    A[r, r] -= rate
                    if k:
                        A[r, r - 1] += rate
        return A

    def residual(self, state, rate_of_change, u_now, u_late, state_late):
        """The nonlinear time-dependent rows at one time: (1/v) dphi/dt, dC/dt,
        the speed now, and at the inlet the weights and the outlet
        concentrations of one loop time ago."""
        R = (self.fixed @ state.ravel()).reshape(self.shape)
        for g in range(self.G):
            R[g] += rate_of_change[g] / self.med['v'][g]
        area = self.case.areas()
        w = u_late * area / np.sum(u_late * area)
        for c, p in enumerate(self.pre):
            C, C_late = state[self.G + c], state_late[self.G + c]
            c_in = self.case.r * math.exp(-p['lambda'] * self.case.tau) * np.sum(w * C_late[:, -1])
            up = np.column_stack([np.full(self.nx, c_in), C[:, :-1]])
            R[self.G + c] += rate_of_change[self.G + c] + u_now[:, None] * (C - up) / self.dz
        return R


@functools.lru_cache(maxsize=None)
def own_fv(geometry) -> OwnFV:
    return OwnFV(small(geometry))


@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m2_own_static_state(geometry):
    """The own critical scale and state against the library's (the systems are the same)."""
    own, sys2 = own_fv(geometry), build(small(geometry))
    assert abs(own.s / sys2.nu_scale - 1.0) <= 1e-11
    for x, ref in ((sys2.phi0, own.x0[:2]), (sys2.c0, own.x0[2:])):
        assert np.abs(np.asarray(x) - ref).max() <= 1e-10 * np.abs(ref).max()


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m2_response_against_the_own_solve(geometry, red, emit):
    case, own = small(geometry), own_fv(geometry)
    sys2 = build(case)
    for label, src, c in m0_sources(case, red):
        for om in (0.1, 1.0, 10.0):
            ref = own.solve(own_forcing(case, c, own.x0[own.G:], om), om)
            err = []
            for w in (om, 0.0):
                r = fv2d.solve(sys2, om, source_c=module_source_c(case, src, w))
                x = np.concatenate([r['phi'], r['c']])
                err.append(float(np.abs(x - ref).max() / np.abs(ref).max()))
            emit(f'M2 {geometry} {label} {red} omega={om:g}: {err[0]:.3e}, omega = 0 form '
                 f'{err[1]:.3e}')
            assert err[0] <= 1e-9, (label, om, err)
            assert err[1] >= 1e-2, (label, om, err)


AXIS = (0.05, 0.1, 0.4, 1.0, 10.0)


def _detectors(geometry):
    kw = dict(groups=(0.3, 1.0))
    if geometry == 'xz':
        return [modal.InCoreDetector('in', modal.transverse_window(13.0, 38.0), 'window',
                                     z_lo_cm=26.0, z_hi_cm=49.0, **kw),
                modal.PatchDetector('wall', 'right', 40.0, 61.0, **kw)]
    return [modal.DiskInCoreDetector('in', 30.0, 40.0, 26.0, 49.0, **kw),
            modal.DiskPatchDetector('wall', 0.0, 60.0, 40.0, 61.0, **kw)]


@pytest.mark.parametrize('method', ('adjoint', 'forward'))
@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m2_transfers_over_an_omega_axis(geometry, red, method, emit):
    """The transfers of both methods against the own solve at every omega of
    the axis (sections with orders 0..2); the summary's max_abs_b is the
    maximum over the axis."""
    case, own = small(geometry), own_fv(geometry)
    sys2, dets, G = build(case), _detectors(geometry), own.G
    m_max = 2 if geometry == 'rz' else 0
    for label, src, c in m0_sources(case, red):
        if geometry == 'xz':
            res = vn.channel_flow_transfers(sys2, dets, src, np.array(AXIS), method=method)
            orders = [(c, 0.0 * c, dict(rows=fv2d.detector_rows(sys2, dets), cos=1.0, sin=0.0))]
        else:
            res = vn.rz_flow_transfers(sys2, dets, src, np.array(AXIS), m_max=m_max,
                                       method=method)
            cs, sn = (section_changes(case, red, src.shape, m_max) if label == 'section'
                      else (np.outer([1.0, 0.0, 0.0], c), np.zeros((3, case.nx))))
            orders = [(cs[m], sn[m], fv2d.rz_detector_rows(sys2, dets, m, m_max=m_max))
                      for m in range(m_max + 1)]
        ref = np.zeros((len(AXIS), len(dets)), dtype=complex)
        top = np.zeros((len(AXIS), len(orders)))
        for n, om in enumerate(AXIS):
            for m, (wc, ws, rr) in enumerate(orders):
                for w, fac in ((wc, rr['cos']), (ws, rr['sin'])):
                    if not np.any(w):
                        continue
                    b = own_forcing(case, w, own.x0[G:], om, m)
                    top[n, m] = max(top[n, m], np.abs(b).max())
                    x = own.solve(b, om, m)
                    ref[n] += np.asarray(fac) * (rr['rows'] @ sys2.pack(x[:G], x[G:]))
        e = np.abs(res['h'] - ref).max(axis=1) / np.abs(ref).max(axis=1)
        emit(f'M2 transfers {geometry} {label} {red} {method}: {e.max():.3e}')
        assert np.all(e <= 1e-9), (label, e)
        got = np.ravel(res['forcing']['max_abs_b'])
        want = top.max(axis=0)[top.max(axis=0) > 0.0]
        assert got.shape == want.shape and np.all(np.abs(got / want - 1.0) <= 1e-12), (got, want)
        assert 'omega_rad_s' not in res['forcing']


@pytest.mark.parametrize('method', ('adjoint', 'forward'))
@pytest.mark.parametrize('case, columns, axis',
                         [(SYS_V, (0,), (0.1, 0.3, 1.0)),
                          (SYS_R, tuple(range(8)), (0.03, 0.1, 1.0))], ids=['SYS-V', 'SYS-R'])
def test_m2_max_abs_b_is_the_maximum_over_the_axis(case, columns, axis, method):
    """Sources whose forcing is largest away from the last omega of the axis."""
    sys2, src = build(case), ring('none', columns)
    c0, c = np.asarray(sys2.c0), ring_changes(case, 'none', columns)
    own = [np.abs(own_forcing(case, c, c0, om)).max() for om in axis]
    assert max(own) > 1.001 * own[-1]
    if case.geometry == 'xz':
        det = [modal.InCoreDetector('d', modal.transverse_uniform(), 'window', z_lo_cm=40.0,
                                    z_hi_cm=60.0)]
        res = vn.channel_flow_transfers(sys2, det, src, np.array(axis), method=method)
    else:
        det = [modal.DiskInCoreDetector('d', 20.0, 0.0, 40.0, 60.0)]
        res = vn.rz_flow_transfers(sys2, det, src, np.array(axis), m_max=0, method=method)
    got = float(np.ravel(res['forcing']['max_abs_b'])[0])
    assert abs(got / max(own) - 1.0) <= 1e-12, (got, own)


@pytest.mark.parametrize('red', REDISTRIBUTIONS)
@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m3_nonlinear_time_dependent_rows(geometry, red, emit):
    """The largest column speed change is 1e-4 cm/s for every source: eps =
    1e-4/max|c_j|, since the azimuthal mean of a section is a few percent of a
    ring's (at eps = 1e-4 its residual is the roundoff of the static rows,
    which falls as 1/eps)."""
    case, own = small(geometry), own_fv(geometry)
    sys2, n = build(case), 16
    for label, src, c in m0_sources(case, red):
        eps = 1e-4 / np.abs(c).max()
        for om in (0.1, 1.0, 10.0):
            scale = np.abs(own_forcing(case, c, own.x0[own.G:], om)).max()
            out = []
            for w in (om, 0.0):
                r = fv2d.solve(sys2, om, source_c=module_source_c(case, src, w))
                X = np.concatenate([r['phi'], r['c']])
                harmonic = np.zeros(own.shape, dtype=complex)
                for t in TWO_PI / om * np.arange(n) / n:
                    now, late = np.exp(1j * om * t), np.exp(1j * om * (t - case.tau))
                    R = own.residual(own.x0 + eps * (X * now).real,
                                     eps * (1j * om * X * now).real,
                                     case.u + eps * c * now.real, case.u + eps * c * late.real,
                                     own.x0 + eps * (X * late).real)
                    harmonic += 2.0 / n * R * np.exp(-1j * om * t)
                out.append(float(np.abs(harmonic).max() / (eps * scale)))
            emit(f'M3 {geometry} {label} {red} omega={om:g}: {out[0]:.3e}, omega = 0 form '
                 f'{out[1]:.3e}')
            assert out[0] <= 1e-6, (label, om, out)
            assert out[1] >= 0.1, (label, om, out)


# ===========================================================================
# M4 the continuous r-z equations
# ===========================================================================

M4_R, M4_H, M4_TAU, M4_RF = 60.0, 80.0, 8.0, 0.9
M4_OMEGA = (0.1, 0.3, 1.0)
M4_BOUND = {48: (0.06, 0.06, 0.10), 96: (0.03, 0.03, 0.06)}


def chebyshev(n, length):
    """(points on [0, length] ascending, differentiation matrix, integration weights)."""
    th = math.pi * np.arange(n + 1) / n
    x = -np.cos(th)
    s = np.where((np.arange(n + 1) == 0) | (np.arange(n + 1) == n), 2.0, 1.0) \
        * (-1.0) ** np.arange(n + 1)
    d = x[:, None] - x[None, :] + np.eye(n + 1)
    D = np.outer(s, 1.0 / s) / d
    D -= np.diag(D.sum(axis=1))
    # weights exact on the Chebyshev polynomials up to degree n
    T = np.cos(np.outer(np.arange(n + 1), np.arccos(np.clip(x, -1.0, 1.0))))
    mom = np.array([0.0 if q % 2 else 2.0 / (1.0 - q * q) for q in range(n + 1)])
    return 0.5 * length * (x + 1.0), 2.0 / length * D, 0.5 * length * np.linalg.solve(T, mom)


def interpolation(nodes, x):
    """Barycentric matrix from Chebyshev extreme points to x (no x on a node)."""
    n = nodes.size - 1
    w = (-1.0) ** np.arange(n + 1) * np.where((np.arange(n + 1) % n) == 0, 0.5, 1.0)
    q = w / (np.asarray(x)[:, None] - nodes[None, :])
    return q / q.sum(axis=1, keepdims=True)


def m4_pattern(kind):
    """c(r) and the constant subtracted (the area mean for 'zero-mean')."""
    mean = (20.0 / M4_R) ** 2 * (1.0 - math.exp(-(M4_R / 20.0) ** 2))
    return 0.0 if kind == 'gauss' else mean


@functools.lru_cache(maxsize=None)
def collocation(nr, nz):
    """{(kind, omega): flux function} of the continuous problem. Radial
    variable q = r^2: (1/r)(r phi')' = 4 (q phi_q)_q, regular at q = 0."""
    med = nf.C8_MEDIA['msr_1g_flowing']
    D, v, sa, nsf = (med['medium'][k] for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'))
    beta, lam = med['precursors'][0]['beta'], med['precursors'][0]['lambda']
    q, Dq, Wq = chebyshev(nr, M4_R ** 2)
    z, Dz, _ = chebyshev(nz, M4_H)
    n, shape = q.size * z.size, (q.size, z.size)
    I, Ir, Iz = np.eye(n), np.eye(q.size), np.eye(z.size)
    lap = np.kron(4.0 * (np.diag(q) @ Dq @ Dq + Dq), Iz) + np.kron(Ir, Dz @ Dz)
    u = 20.0 * (1.0 - 0.6 * q / M4_R ** 2)
    adv = np.kron(np.diag(u), Dz)
    idx = np.arange(n).reshape(shape)
    wall = np.unique(np.concatenate([idx[-1], idx[:, 0], idx[:, -1]]))
    w = Wq * u / (Wq @ u)

    def h(om):
        return M4_RF * np.exp(-(lam + 1j * om) * M4_TAU)

    def matrices(om):
        a = np.zeros((2 * n, 2 * n), dtype=complex)
        f = np.zeros((2 * n, 2 * n))
        a[:n, :n], a[:n, n:] = -D * lap + (sa + 1j * om / v) * I, -lam * I
        a[n:, n:] = (lam + 1j * om) * I + adv
        f[:n, :n], f[n:, :n] = (1.0 - beta) * nsf * I, beta * nsf * I
        a[wall], f[wall] = 0.0, 0.0
        a[wall, wall] = 1.0
        inlet = n + idx[:, 0]
        a[inlet], f[inlet] = 0.0, 0.0
        a[inlet, inlet] = 1.0
        for j in range(q.size):
            a[inlet, n + idx[j, -1]] -= h(om) * w[j]
        return a, f

    a0, f0 = matrices(0.0)
    a0 = a0.real
    step = np.linalg.solve(a0, f0)
    x, k = np.ones(2 * n), 1.0
    for _ in range(400):
        y = step @ x
        k_new = float(np.abs(y[:n]).max())
        x, done, k = y / k_new, abs(k_new / k - 1.0) < 1e-15, k_new
        if done:
            break
    s = 1.0 / k
    phi0 = x[:n].reshape(shape)
    # unit total production, as fv2d normalizes: 2 pi r dr = pi dq
    zw = chebyshev(nz, M4_H)[2]
    x = x / (s * nsf * math.pi * (Wq @ phi0 @ zw))
    c0 = x[n:].reshape(shape)
    out = {}
    for om in M4_OMEGA:
        a, f = matrices(om)
        lu = np.linalg.inv(a - s * f)
        for kind in ('gauss', 'zero-mean'):
            c = np.exp(-q / 400.0) - m4_pattern(kind)
            rhs = np.zeros(2 * n, dtype=complex)
            rhs[n:] = -(c[:, None] * (c0 @ Dz.T)).ravel()
            dw = Wq * (c - u * (Wq @ c) / (Wq @ u)) / (Wq @ u)
            rhs[n + idx[:, 0]] = h(om) * (dw @ c0[:, -1])
            out[kind, om] = (lu @ rhs)[:n].reshape(shape)
    return q, z, out


def m4_reference(orders, rc, zc):
    q, z, out = collocation(*orders)
    P, Q = interpolation(q, np.asarray(rc) ** 2), interpolation(z, zc)
    return {key: P @ phi @ Q.T for key, phi in out.items()}


def l2(x, ref, rc):
    w = np.asarray(rc)[:, None]
    return float(np.sqrt(np.sum(w * np.abs(x - ref) ** 2) / np.sum(w * np.abs(ref) ** 2)))


@functools.lru_cache(maxsize=None)
def m4_errors(n):
    """{(kind, omega): (error of the module, error of its omega = 0 form)}."""
    med = nf.C8_MEDIA['msr_1g_flowing']
    grid = fv2d.grid_rz(M4_R, M4_H, n, n)
    e = np.linspace(0.0, M4_R, n + 1)
    rc, zc = 0.5 * (e[1:] + e[:-1]), M4_H * (np.arange(n) + 0.5) / n
    prof = 20.0 * (1.0 - 0.6 * 0.5 * (e[1:] ** 2 + e[:-1] ** 2) / M4_R ** 2)   # cell means
    sys2 = fv2d.system_2d(grid, prof, 'mixed', dict(med['medium']),
                          [dict(p) for p in med['precursors']], loop_time_s=M4_TAU,
                          return_fraction=M4_RF, verified_band_rad_s=BAND, name=f'M4-{n}')
    gauss = 400.0 * (np.exp(-e[:-1] ** 2 / 400.0) - np.exp(-e[1:] ** 2 / 400.0)) \
        / np.diff(e ** 2)
    ref = m4_reference((18, 38), rc, zc)
    rings = {om: np.stack([vn.rz_flow_forcing(sys2, ring('none', (i,)), 0, m_max=0,
                                              omega_rad_s=om)['source_c_cos'] for i in range(n)])
             for om in (0.0,) + M4_OMEGA}
    out = {}
    for kind in ('gauss', 'zero-mean'):
        c = gauss - m4_pattern(kind)
        for om in M4_OMEGA:
            out[kind, om] = tuple(
                l2(fv2d.solve(sys2, om, source_c=np.tensordot(c, rings[w], axes=1))['phi'][0],
                   ref[kind, om], rc) for w in (om, 0.0))
    return out


def test_m4_collocation_self_convergence(emit):
    x = (np.arange(24) + 0.5) / 24
    a, b = (m4_reference(o, M4_R * x, M4_H * x) for o in ((13, 28), (18, 38)))
    d = max(l2(a[key], b[key], M4_R * x) for key in b)
    emit(f'M4 collocation (13, 28) against (18, 38): {d:.3e}')
    assert d <= 1e-5, d


def _m4_judge(n, emit):
    err = m4_errors(n)
    for (kind, om), (e, before) in err.items():
        emit(f'M4 {n}x{n} {kind} omega={om:g}: L2 error {e:.4f}, omega = 0 form {before:.4f}')
    for (kind, om), (e, before) in err.items():
        assert e <= M4_BOUND[n][M4_OMEGA.index(om)], (kind, om, e)
    return err


def test_m4_continuous_reference_48(emit):
    for key, (_, before) in _m4_judge(48, emit).items():
        assert before >= 0.15, (key, before)


@full_only
def test_m4_continuous_reference_96_and_order(emit):
    fine, coarse = _m4_judge(96, emit), m4_errors(48)
    for key in fine:
        ratio = coarse[key][0] / fine[key][0]
        emit(f'M4 {key}: ratio per halving {ratio:.3f}')
        assert ratio >= 1.5, (key, ratio)


# ===========================================================================
# M6 the interface
# ===========================================================================

def test_m6_omega_is_required_on_a_mixed_inlet():
    for case in (small('xz'), small('rz')):
        srcs = [ring('none', (2,)), ring('conserved', (0, 3))]
        if case.geometry == 'rz':
            srcs += [section(red, SMALL_CHAN) for red in REDISTRIBUTIONS]
        for src in srcs:
            with pytest.raises(ValueError, match='omega_rad_s'):
                if case.geometry == 'xz':
                    vn.channel_flow_forcing(build(case), src)
                else:
                    vn.rz_flow_forcing(build(case), src, 0, m_max=2)
    # a ring has no forcing at orders above zero: omega is optional there
    f = vn.rz_flow_forcing(build(small('rz')), ring('none', (2,)), 1, m_max=2)
    assert f['solved'] is False and f['omega_rad_s'] is None and not np.any(f['b_cos'])


@pytest.mark.parametrize('bad', [True, np.bool_(False), -0.1, float('nan'), float('inf'), 1j, '1',
                                 np.array([1.0, 2.0])],
                         ids=['True', 'False', 'negative', 'nan', 'inf', 'complex', 'str', 'array'])
@pytest.mark.parametrize('inlet', ('mixed', 'channel', 'open'))
def test_m6_omega_refusals(inlet, bad):
    with pytest.raises(ValueError, match='omega_rad_s'):
        vn.channel_flow_forcing(build(small('xz', inlet)), ring('none', (2,)), bad)
    for m in (0, 1):
        with pytest.raises(ValueError, match='omega_rad_s'):
            vn.rz_flow_forcing(build(small('rz', inlet)),
                               section('none', SMALL_CHAN), m, m_max=1,
                               omega_rad_s=bad)


def test_m6_omega_forms():
    """Zero, an int, and a numpy scalar are real numbers >= 0; r-z takes the
    keyword only."""
    sys2, src = build(small('xz')), ring('none', (2,))
    ref = vn.channel_flow_forcing(sys2, src, 1.0)
    for w in (1, np.float64(1.0), np.int64(1)):
        f = vn.channel_flow_forcing(sys2, src, w)
        assert np.array_equal(f['b'], ref['b']) and type(f['omega_rad_s']) is float
    assert vn.channel_flow_forcing(sys2, src, omega_rad_s=0)['omega_rad_s'] == 0.0
    with pytest.raises(TypeError):
        vn.rz_flow_forcing(build(small('rz')), src, 0, 1.0, m_max=0)


def test_m6_plenum_stays_refused():
    med, pre = own_two_group()
    base = small('xz')
    for case in (base, small('rz')):
        zm = mesh_of(case.z_edges)
        e = list(case.x_edges)
        grid = (fv2d.grid_xz(e[-1], x_edges=e, z_mesh=zm) if case is base else
                fv2d.grid_rz(e[-1], r_edges=e, z_mesh=zm))
        sys2 = fv2d.system_2d(grid, case.u, 'plenum', med, pre, loop_time_s=case.tau,
                              return_fraction=case.r, verified_band_rad_s=BAND,
                              plenum=dict(f_b=0.1, tau_b=1.0, tau_m=2.0))
        for om in (None, 1.0):
            with pytest.raises(ValueError, match='plenum'):
                module = (lambda: vn.channel_flow_forcing(sys2, ring('none', (2,)), om)) \
                    if case is base else \
                    (lambda: vn.rz_flow_forcing(sys2, ring('none', (2,)), 0, m_max=0,
                                                omega_rad_s=om))
                module()


def test_m6_texts_state_the_loop_terms():
    """The definitions name h_c(omega) on the weight term, and 'none' says
    that the change of the loop transit is omitted."""
    conv = vn.conventions()
    f = vn.channel_flow_forcing(build(small('xz')), ring('none', (2,)), 1.0)
    g = vn.rz_flow_forcing(build(small('rz')), ring('none', (2,)), 0, m_max=0, omega_rad_s=1.0)
    for text in (f['definition'], g['definition'], conv['flow_forcing'], conv['flow_transfer'],
                 conv['rz_flow_forcing'], conv['rz_flow_transfer']):
        assert 'h_c(omega)' in text and 'h_c(0)' in text and 'omitted' in text
    for src in (ring('none', (2,)), section('none')):
        d = src.describe()
        assert 'loop transit' in str(d['redistribution']) and 'omitted' in str(d['redistribution'])
        assert 'one loop time later' in str(d['transport_law'])


# ===========================================================================
# M7 uniform speed, every column: the weights do not change
# ===========================================================================

@pytest.mark.parametrize('geometry', ('xz', 'rz'))
def test_m7_no_weight_change_no_omega_dependence(geometry):
    case = dataclasses.replace(small(geometry), speeds=(20.0,) * 5, name=f'uniform-{geometry}')
    sys2, src = build(case), ring('none', tuple(range(5)))
    b0 = module_forcing(case, src, 0.0)[0]
    axis = np.array([0.1, 1.0, 10.0])
    dets = _detectors(geometry)
    res = (vn.channel_flow_transfers(sys2, dets, src, axis) if geometry == 'xz' else
           vn.rz_flow_transfers(sys2, dets, src, axis, m_max=0))
    if geometry == 'xz':
        rows, fac = fv2d.detector_rows(sys2, dets), 1.0
    else:
        rr = fv2d.rz_detector_rows(sys2, dets, 0, m_max=0)
        rows, fac = rr['rows'], rr['cos']
    for n, om in enumerate(axis):
        b = module_forcing(case, src, om)[0]
        assert np.abs(b - b0).max() <= 1e-12 * np.abs(b0).max(), om
        x = fv2d.solve(sys2, om, source_c=sys2.unpack(b0)[1])['x']
        ref = fac * (rows @ x)
        assert np.abs(res['h'][n] - ref).max() <= 1e-12 * np.abs(ref).max(), om
