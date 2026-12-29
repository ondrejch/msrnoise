"""The finite-volume (FV) noise system at its own critical state
(``msrnoise.critical_state``).

References, all of this module and none from the package:

- ``OwnFV``: the steady and dynamic FV blocks of a flowing slab as dense
  matrices, written from the balance equations (diffusion with half-cell
  zero-flux or reflecting faces, first-order upwind precursors, loop return
  ``C(0) = r exp(-(lambda + i omega) tau) C(L)``); its k is the dominant
  eigenvalue of ``-A0^-1 B``, its mode the null vector. ``respond`` adds the
  relative power as one more unknown, with the thermal feedback in the
  neutron, precursor, and power rows, and solves for a uniform relative
  fission or absorption perturbation of every group;
- ``exact_slab``: the continuous one-group slab, static state and response
  carried together by one matrix exponential, criticality by a root of the
  boundary condition;
- ``feedback_factor``: the one-node thermal balance by hand, F, the relative
  change of ``nu_sigma_f`` per unit dP/P0. The zero-frequency limit of the
  closed-loop power response is ``1/K_fb``, ``K_fb = -F(0)``.

What is judged: the default keeps the state of the continuous model;
criticality, mode, and normalization of the returned system; the per-cell
route ``noise_sim.cell_system``; the response at low frequency against
``exact_slab``; the zero-frequency gain of the closed loop (its real part,
and an imaginary part that vanishes with omega); the estimate of the offset
against the difference of the two systems, in each normalization that the
module names; the refusal of the exact routes; and the refusals and records
of the module.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import subprocess
import sys
import types

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq

from msrnoise import critical_state as cs
from msrnoise import feedback as fb
from msrnoise import noise_field as nf
from msrnoise import noise_sim as ns
from msrnoise import surrogate
from msrnoise.mesh import Mesh1D, slab_1d

BAND = (0.1, 1.0e+3)
MED1 = {'D': 1.0, 'v': 2.2e+5, 'sigma_a': 1.0e-2, 'nu_sigma_f': 1.0e-2, 'u': 20.0}
PRE1 = [{'beta': 0.0064, 'lambda': 0.0784}]
MED2 = {'D': [1.45, 0.85], 'v': [1.8e+7, 4.0e+5], 'sigma_a': [2.0e-3, 1.73e-2],
        'nu_sigma_f': [1.0e-3, 2.02e-2], 'u': 20.0,
        'scatter': [[0.0, 0.0], [8.3e-3, 0.0]], 'chi_prompt': [1.0, 0.0]}
PRE2 = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
# another slab: two families, 6 s loop
MEDR = {'D': 1.2, 'v': 2.2e+5, 'sigma_a': 0.012, 'nu_sigma_f': 0.012, 'u': 20.0}
PRER = [{'beta': 0.0030, 'lambda': 0.08}, {'beta': 0.0035, 'lambda': 1.2}]

# name: (medium, precursors, face on both sides, loop time s, k_FV - 1 at 512
# cells, three digits)
SEVEN = {
    '1g-refl-8s': (MED1, PRE1, 'reflecting', 8.0, 8.85e-7),
    '1g-refl-40s': (MED1, PRE1, 'reflecting', 40.0, 1.62e-6),
    '2g-refl-8s': (MED2, PRE2, 'reflecting', 8.0, 8.84e-7),
    '1g-zero-8s': (MED1, PRE1, 'zero_flux', 8.0, 1.48e-6),
    '1g-zero-open': (MED1, PRE1, 'zero_flux', None, 2.10e-6),
    '2g-zero-8s': (MED2, PRE2, 'zero_flux', 8.0, 1.71e-6),
    '2g-zero-open': (MED2, PRE2, 'zero_flux', None, 2.33e-6)}
NAMES = tuple(SEVEN)
ZERO_FLUX = tuple(k for k in NAMES if '-zero-' in k)
FUNCTIONS = {'own_critical_system': cs.own_critical_system,
             'critical_record': cs.critical_record,
             'critical_offset': lambda s: cs.critical_offset(s, [1.0])}


# ------------------------------------------------------------------ systems


@functools.lru_cache(maxsize=None)
def _sigma_a(name):
    """The continuous model's critical sigma_a (the same on every mesh)."""
    med, pre, face, loop, _ = SEVEN[name]
    s = ns.flowing_system(slab_1d(100.0, 16), med, pre, loop, 1.0, verified_band_rad_s=BAND,
                          left=face, right=face)
    return s.medium['sigma_a']


@functools.lru_cache(maxsize=None)
def present(name, n):
    med, pre, face, loop, _ = SEVEN[name]
    return ns.flowing_system(slab_1d(100.0, n), med, pre, loop, 1.0, verified_band_rad_s=BAND,
                             sigma_a=_sigma_a(name), left=face, right=face, name=name)


@functools.lru_cache(maxsize=None)
def own(name, n):
    return cs.own_critical_system(present(name, n))


@functools.lru_cache(maxsize=None)
def loop6s(n):
    """MEDR and PRER, 100 cm, a loop of 6 s that returns everything."""
    return ns.flowing_system(slab_1d(100.0, n), MEDR, PRER, 6.0, 1.0, verified_band_rad_s=BAND)


@functools.lru_cache(maxsize=None)
def loop6s_own(n):
    return cs.own_critical_system(loop6s(n))


def graded_mesh(length, n, ratio):
    """Cells growing from the inlet, the last ``ratio`` times the first."""
    w = np.geomspace(1.0, ratio, n)
    w *= length/w.sum()
    return Mesh1D(np.cumsum(w)-w/2, w, float(length))


@functools.lru_cache(maxsize=None)
def awkward(G):
    """Everything that a shortcut would drop, at once: a graded mesh (last
    cell 30 times the first), different faces, D != 1, and a loop that
    returns 60 % of the precursors."""
    med, pre = (dict(MEDR, D=1.7), PRER) if G == 1 else (MED2, PRE2)
    return ns.flowing_system(graded_mesh(80.0, 48, 30.0), med, pre, 5.0, 0.6,
                             verified_band_rad_s=BAND, left='reflecting', right='zero_flux',
                             name='awkward')


def two_by_two():
    """G = n = 2, where a 1-D array of length 2 is ambiguous."""
    return ns.flowing_system(slab_1d(100.0, 2), MED2, PRE2, 8.0, 1.0, verified_band_rad_s=BAND,
                             left='zero_flux', right='zero_flux')


def stagnant():
    med = dict(MED1, u=0.0)
    return ns.stagnant_system(slab_1d(100.0, 16), med, PRE1, verified_band_rad_s=BAND)


# ------------------------------------------------------- this module's FV block


class OwnFV:
    """Dense FV blocks of a flowing NoiseSystem's data: rows in balance form,
    unknowns (phi_1..phi_G, C_1..C_I) per cell."""

    def __init__(self, s):
        med, self.s = s.medium, s
        self.dx = dx = np.asarray(s.mesh.cell_widths, dtype=float)
        self.n = n = dx.size
        vec = {k: np.atleast_1d(np.asarray(med[k], dtype=float))
               for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
        self.G = G = vec['D'].size
        self.I = len(s.precursors)
        self.v, self.nsf = vec['v'], vec['nu_sigma_f']
        self.u = float(med['u'])
        self.lam = np.array([p['lambda'] for p in s.precursors], dtype=float)
        self.beta = np.array([np.broadcast_to(p['beta'], (G,)) for p in s.precursors], dtype=float)
        self.chi = np.array([np.broadcast_to(p.get('chi', 1.0), (G,)) for p in s.precursors],
                            dtype=float)
        chi_p = np.broadcast_to(np.asarray(med.get('chi_prompt', 1.0), dtype=float), (G,))
        S = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float)
        N = n*(G+self.I)
        self.A0, self.B = np.zeros((N, N)), np.zeros((N, N))
        one = np.eye(n)
        for g in range(G):
            D, M = vec['D'][g], np.zeros((n, n))
            for i in range(n-1):                      # current between cells i and i+1
                K = D/((dx[i]+dx[i+1])/2)
                M[i, i] += K/dx[i]
                M[i, i+1] -= K/dx[i]
                M[i+1, i+1] += K/dx[i+1]
                M[i+1, i] -= K/dx[i+1]
            for i, face in ((0, s.faces[0]), (n-1, s.faces[1])):
                if face == 'zero_flux':               # half a cell to the face
                    M[i, i] += 2*D/dx[i]**2
            out = sum(S[h, g] for h in range(G) if h != g)
            self.A0[self.at(g), self.at(g)] = M+(vec['sigma_a'][g]+out)*one
            for h in range(G):
                if h != g:
                    self.A0[self.at(g), self.at(h)] -= S[g, h]*one
                self.B[self.at(g), self.at(h)] = \
                    -chi_p[g]*(1-self.beta[:, h].sum())*self.nsf[h]*one
        for i in range(self.I):
            for g in range(G):
                self.A0[self.at(g), self.at(G+i)] = -self.chi[i, g]*self.lam[i]*one
                self.B[self.at(G+i), self.at(g)] = -self.beta[i, g]*self.nsf[g]*one

    def at(self, k):
        return slice(k*self.n, (k+1)*self.n)

    def loss(self, omega=0.0):
        """The block without fission at omega (precursor transport included)."""
        s, n, A = self.s, self.n, self.A0.astype(complex)
        for g in range(self.G):
            A[self.at(g), self.at(g)] += 1j*omega/self.v[g]*np.eye(n)
        for i in range(self.I):
            d = self.lam[i]+1j*omega
            T = np.diag(self.u/self.dx+d)-np.diag(self.u/self.dx[1:], -1)
            if s.loop_time_s is not None:
                T[0, -1] -= self.u/self.dx[0]*s.return_fraction*np.exp(-d*s.loop_time_s)
            A[self.at(self.G+i), self.at(self.G+i)] = T
        return A if omega else A.real

    def k_and_mode(self):
        """The dominant eigenvalue of -A0^-1 B and its flux at unit
        production of the critical system."""
        w, V = np.linalg.eig(-np.linalg.solve(self.loss(), self.B))
        j = int(np.argmax(w.real))
        phi = V[:self.G*self.n, j].real.reshape(self.G, self.n)
        k = float(w[j].real)
        return k, phi*k/float(np.sum(self.nsf[:, None]*phi*self.dx))

    def respond(self, omega, F=0.0, kind='fission'):
        """(p, h, phi): dP/P0, the flux change weighted with nu_sigma_f over
        the same integral of phi0, and the flux change per group and cell,
        for a unit relative change of nu_sigma_f ('fission') or sigma_a
        ('absorption') in every group. The thermal feedback changes
        nu_sigma_f by F p, so with e the given change of nu_sigma_f
          (L + B) x + F p B x0 = -e B x0  (- sigma_a phi0),
          p = h + e + F p."""
        N, nG = self.A0.shape[0], self.G*self.n
        x0 = np.concatenate([self.s.phi0.ravel(), np.zeros(self.I*self.n)])
        P = np.concatenate([(self.nsf[:, None]*self.dx).ravel(), np.zeros(self.I*self.n)])
        P /= P@x0
        e = 1.0 if kind == 'fission' else 0.0
        M, b = np.zeros((N+1, N+1), dtype=complex), np.zeros(N+1, dtype=complex)
        M[:N, :N], M[:N, N] = self.loss(omega)+self.B, F*(self.B@x0)
        M[N, :N], M[N, N] = -P, 1.0-F
        b[:N], b[N] = -e*(self.B@x0), e
        if kind == 'absorption':
            sa = np.atleast_1d(np.asarray(self.s.medium['sigma_a'], dtype=float))
            b[:nG] -= (sa[:, None]*self.s.phi0).ravel()
        y = np.linalg.solve(M, b)
        return y[N], P@y[:N], y[:nG].reshape(self.G, self.n)


# -------------------------------------------- the continuous one-group slab


def exact_slab(med, pre, length, loop, omegas, n):
    """Cell averages (F, n) of the response of the continuous reflecting slab
    at its own critical sigma_a to a unit relative absorption change, for a
    static state at unit production; and that sigma_a."""
    D, v, nsf, u = (float(med[k]) for k in ('D', 'v', 'nu_sigma_f', 'u'))
    beta = np.array([p['beta'] for p in pre])
    lam = np.array([p['lambda'] for p in pre])
    I, m = len(pre), 2+len(pre)

    def matrix(sa, omega):
        """y' = M y, y = (phi, J = D phi', C_i)."""
        M = np.zeros((m, m), dtype=complex)
        M[0, 1] = 1/D
        M[1, 0] = 1j*omega/v+sa-(1-beta.sum())*nsf
        M[1, 2:] = -lam
        M[2:, 0] = beta*nsf/u
        M[2:, 2:] = np.diag(-(lam+1j*omega)/u)
        return M

    def static(sa):
        """(J(L), y(0)) for phi(0) = 1, J(0) = 0, C(0) = exp(-lam tau) C(L)."""
        T = expm(matrix(sa, 0.0)*length).real
        ret = np.exp(-lam*loop)
        c0 = np.linalg.solve(np.eye(I)-ret[:, None]*T[2:, 2:], ret*T[2:, 0])
        y0 = np.concatenate([[1.0, 0.0], c0])
        return T[1]@y0, y0

    sa = brentq(lambda s: static(s)[0], nsf*(1-beta.sum()), nsf, xtol=1e-17, rtol=1e-15)
    y0 = static(sa)[1]
    out = []
    for omega in omegas:
        # z = (response y, static y, integral of phi, integral of phi0)
        Z = np.zeros((2*m+2, 2*m+2), dtype=complex)
        Z[:m, :m], Z[m:2*m, m:2*m] = matrix(sa, omega), matrix(sa, 0.0)
        Z[1, m] = sa                                  # the absorption source sigma_a phi0
        Z[2*m, 0] = Z[2*m+1, m] = 1.0
        T = expm(Z*length)
        ret = np.exp(-(lam+1j*omega)*loop)
        # unknown (phi(0), C(0)): J(L) = 0, C(0) = ret C(L)
        cols = [0]+list(range(2, m))
        forced = T[:m, m:2*m]@y0
        M = np.zeros((I+1, I+1), dtype=complex)
        M[0], rhs = T[1, cols], np.zeros(I+1, dtype=complex)
        rhs[0] = -forced[1]
        M[1:] = np.eye(I+1)[1:]-ret[:, None]*T[2:m][:, cols]
        rhs[1:] = ret*forced[2:]
        a = np.linalg.solve(M, rhs)
        z = np.zeros(2*m+2, dtype=complex)
        z[cols], z[m:2*m] = a, y0
        step, avg = expm(Z*(length/n)), []
        for _ in range(n):
            z = step@z
            avg.append(z[2*m])
        avg = np.diff(np.concatenate([[0.0], avg]))/(length/n)
        out.append(avg/(nsf*z[2*m+1].real))
    return np.array(out), sa


# ----------------------------------------------------------- the thermal model


PLANT = dict(Mf=6.0e+6, Mg=9.0e+6, hA=4.0e+5, gamma=0.93, a_s=-6.0e-5, a_g=-4.0e-5)


def plant(power, a_s=PLANT['a_s'], a_g=PLANT['a_g'], Mf=PLANT['Mf']):
    tm = fb.ThermalModel(power, Mf, PLANT['Mg'], PLANT['hA'], PLANT['gamma'],
                         loop_return_fraction_T=0.0, nodes=1)
    return fb.FeedbackModel(tm, fb.ProductionChannels(a_s, a_g))


def feedback_factor(system, power, omega, Mf=PLANT['Mf']):
    """Relative change of nu_sigma_f per unit dP/P0: one salt and one
    graphite temperature,
    (i w Mf + Wc + hA) T - hA Gamma = gamma P0,
    (i w Mg + hA) Gamma - hA T = (1 - gamma) P0, with Wc = Mf u/L."""
    p, w = dict(PLANT, Mf=Mf), 1j*omega
    Wc = p['Mf']*system.u/system.mesh.length
    T, Gam = np.linalg.solve([[w*p['Mf']+Wc+p['hA'], -p['hA']], [-p['hA'], w*p['Mg']+p['hA']]],
                             [p['gamma']*power, (1-p['gamma'])*power])
    return p['a_s']*T+p['a_g']*Gam


def fission_every_group(system):
    return ns.fission_mode('fission', groups=(1.0,)*system.G)


def flux(system):
    """One volume-average detector per group."""
    return [ns.Detector(f'g{g}', groups=g) for g in range(system.G)]


def worst(a, b):
    """Largest |a - b| over the largest |b|, per leading index."""
    ax = tuple(range(1, np.ndim(b)))
    return np.abs(a-b).max(axis=ax)/np.abs(b).max(axis=ax)


# -------------------------------------------------------------- the default


def test_the_default_system_keeps_the_state_of_the_continuous_model():
    """flowing_system is not at its own FV critical state: its offset has the
    three digits stated above, on all seven systems."""
    for name in NAMES:
        s = present(name, 512)
        r = cs.critical_record(s)
        assert r['k_fv_minus_1'] == pytest.approx(SEVEN[name][4], rel=1e-2), name
        assert np.array_equal(s.group_values('nu_sigma_f'),
                              np.atleast_1d(SEVEN[name][0]['nu_sigma_f'])), name
        assert r['at_own_state'] is False and r['critical_arm'] is None, name


def test_no_other_module_loads_it():
    """Opt-in: the workflows and solvers run without the module."""
    code = ('import sys\n'
            'import msrnoise.feedback, msrnoise.noise_field, msrnoise.modal\n'
            'import msrnoise.workflows.run_case, msrnoise.workflows.run_noise\n'
            'sys.exit(int("msrnoise.critical_state" in sys.modules))\n')
    assert subprocess.run([sys.executable, '-c', code], timeout=120).returncode == 0


# ------------------------------------------------------------- the own state


def _check_own(s, o):
    """The own state, with this module's own measures."""
    r = cs.critical_record(o)
    assert abs(r['k_fv_minus_1']) <= 1e-12
    assert r['at_own_state'] is True
    # the rule of cell_system on this system
    assert (r['critical_ratio'] <= ns.CELL_CRIT_RTOL
            or r['backward_error_componentwise'] <= ns.CELL_BACKWARD_RTOL)
    assert r['critical_arm'] in ('both', 'ratio', 'backward_error')
    # unit production of the critical system
    prod = np.sum(o.group_values('nu_sigma_f')[:, None]*o.phi0*o.mesh.cell_widths)
    assert abs(prod-1) <= 1e-12
    # everything but nu_sigma_f and phi0 as given
    assert np.array_equal(o.group_values('sigma_a'), s.group_values('sigma_a'))
    assert set(o.medium) == set(s.medium)
    for key in set(s.medium)-{'nu_sigma_f'}:
        assert np.array_equal(np.asarray(o.medium[key]), np.asarray(s.medium[key])), key
    for f in dataclasses.fields(ns.NoiseSystem):
        if f.init and f.name not in ('medium', 'phi0'):
            assert getattr(o, f.name) == getattr(s, f.name), f.name
    return r


@pytest.mark.parametrize('name', NAMES)
def test_the_returned_system_is_critical(name):
    for n in (64, 256, 512):
        s, o = present(name, n), own(name, n)
        _check_own(s, o)
        # one common factor on nu_sigma_f, the eigenvalue of the system as given
        ratio = s.group_values('nu_sigma_f')/o.group_values('nu_sigma_f')
        k = 1+cs.critical_record(s)['k_fv_minus_1']
        assert np.all(np.abs(ratio-k) <= 1e-12), n
        assert k-1 > 1e-7, n


@pytest.mark.parametrize('case', NAMES+('awkward-1g', 'awkward-2g', '1g-loop-6s', 'g=n=2'))
def test_against_a_dense_block_of_this_module(case):
    """k and the flux from an eigenvalue problem assembled here."""
    if case == 'g=n=2':
        s = two_by_two()
    elif case == '1g-loop-6s':
        s = loop6s(50)
    else:
        s = awkward(int(case[8])) if case.startswith('awkward') else present(case, 64)
    o = cs.own_critical_system(s)
    _check_own(s, o)
    k, phi = OwnFV(s).k_and_mode()
    # the offset is 7e-6 at least, so 1e-11 tells the sides, the faces, the
    # loop, and its return fraction apart
    assert abs(k-1) > 3e-6
    assert np.all(np.abs(s.group_values('nu_sigma_f')/o.group_values('nu_sigma_f')-k) <= 1e-11)
    assert cs.critical_record(s)['k_fv_minus_1'] == pytest.approx(k-1, abs=1e-11)
    assert np.abs(o.phi0/phi-1).max() <= 1e-9
    # and the returned system is singular for the block of this module
    mine = OwnFV(o)
    x = mine.loss()[mine.at(mine.G)][:, mine.G*mine.n:] if mine.I == 1 else None
    if x is not None:
        rows = mine.at(mine.G)
        c0 = np.linalg.solve(x, -(mine.B[rows, :mine.G*mine.n]@o.phi0.ravel()))
        x0 = np.concatenate([o.phi0.ravel(), c0])
        A = mine.loss()+mine.B
        assert (np.abs(A@x0)/(np.abs(A)@np.abs(x0))).max() <= 1e-13


@pytest.mark.parametrize('make', [lambda: present('2g-zero-8s', 64), lambda: awkward(1)],
                         ids=['2g', '1g-scalar'])
def test_the_given_system_is_not_written(make):
    s = make()
    medium, prec = s.medium, s.precursors
    before = (json.dumps({k: np.asarray(v).tolist() for k, v in medium.items()}),
              json.dumps([{k: np.asarray(v).tolist() for k, v in p.items()} for p in prec]),
              s.phi0.copy())
    o = cs.own_critical_system(s)
    assert s.medium is medium and o.medium is not medium
    assert json.dumps({k: np.asarray(v).tolist() for k, v in medium.items()}) == before[0]
    assert json.dumps([{k: np.asarray(v).tolist() for k, v in p.items()} for p in prec]) \
        == before[1]
    assert np.array_equal(s.phi0, before[2]) and not np.shares_memory(o.phi0, s.phi0)


def test_the_scale_of_the_given_flux_does_not_matter():
    s = present('1g-zero-8s', 64)
    o = cs.own_critical_system(s.scaled(7.0))
    assert np.array_equal(o.phi0, own('1g-zero-8s', 64).phi0)


def test_a_system_at_its_own_state_returns_an_equal_one():
    for o in (own('2g-zero-open', 64), own('1g-refl-8s', 256)):
        again = cs.own_critical_system(o)
        assert np.abs(again.group_values('nu_sigma_f')/o.group_values('nu_sigma_f')-1).max() \
            <= 1e-12
        assert np.abs(again.phi0/o.phi0-1).max() <= 1e-10
        est = cs.critical_offset(o, [1e-3, 1.0])
        # roundoff of k_FV (1e-14 to 1e-12) times a gain of up to 3e5
        assert np.all(est['estimate'] <= 1e-6) and not est['exceeds'].any()


def test_the_state_is_the_refined_one(monkeypatch):
    """lambda_mode(refine=1). On these uniform media the
    unrefined state also passes the acceptance rule (componentwise backward
    error 4e-16 to 3e-15 against 2e-16 to 3e-16), so the argument itself is
    read."""
    seen, real = [], surrogate.lambda_mode

    def spy(*a, **kw):
        seen.append(kw.get('refine', 0))
        return real(*a, **kw)
    monkeypatch.setattr(surrogate, 'lambda_mode', spy)
    for f in FUNCTIONS.values():
        f(present('1g-refl-8s', 64))
    assert len(seen) >= 3 and set(seen) == {1}


# ----------------------------------------------------- the acceptance rule


def _patched(monkeypatch, **change):
    real = surrogate.lambda_mode

    def off(*a, **kw):
        st = real(*a, **kw)
        return dataclasses.replace(st, **{k: f(getattr(st, k)) for k, f in change.items()})
    monkeypatch.setattr(surrogate, 'lambda_mode', off)


@pytest.mark.parametrize('change', [
    dict(k=lambda k: k*(1+1e-6)),
    dict(phi0=lambda p: p*(1+1e-4*np.linspace(0, 1, p.shape[1]))),
], ids=['k', 'flux'])
@pytest.mark.parametrize('given', ['present', 'own'])
def test_a_state_that_is_not_critical_is_refused(monkeypatch, change, given):
    """An eigenvalue off by 1e-6 or a flux off by 1e-4, on a system that is
    itself off criticality and on one that is not: the state returned is
    what must be judged, not the system given."""
    s = present('1g-refl-8s', 64) if given == 'present' else own('1g-refl-8s', 64)
    _patched(monkeypatch, **change)
    with pytest.raises(ValueError, match='not critical'):
        cs.own_critical_system(s)


def test_either_measure_accepts(monkeypatch):
    """The rule of cell_system: the ratio or the backward error."""
    s = awkward(2)
    both = cs.critical_record(cs.own_critical_system(s))
    assert both['critical_arm'] == 'both'
    for off, arm in (('CELL_CRIT_RTOL', 'backward_error'), ('CELL_BACKWARD_RTOL', 'ratio')):
        with monkeypatch.context() as m:
            m.setattr(ns, off, 0.0)
            r = cs.critical_record(cs.own_critical_system(s))
            assert r['critical_arm'] == arm and r['at_own_state'] is True
    monkeypatch.setattr(ns, 'CELL_CRIT_RTOL', 0.0)
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', 0.0)
    with pytest.raises(ValueError, match='not critical'):
        cs.own_critical_system(s)


@pytest.mark.parametrize('measures, arm', [
    ((1.0e-9, 2.0e-15), 'both'), ((1.0e-9, 1.0), 'ratio'), ((1.0, 2.0e-15), 'backward_error'),
    ((np.nextafter(1.0e-9, 1.0), 1.0), None), ((1.0, np.nextafter(2.0e-15, 1.0)), None),
    ((np.nan, np.nan), None)])
def test_the_two_bounds_themselves(monkeypatch, measures, arm):
    """1e-9 on the ratio, 2e-15 on the backward error, both included. Only the
    acceptance sees the given measures; the eigenvalue solve keeps its own."""
    s = present('1g-refl-8s', 64)
    monkeypatch.setattr(cs, 'surrogate', types.SimpleNamespace(
        **{**vars(surrogate), '_critical_measures': lambda *a: measures}))
    assert cs.critical_record(s)['critical_arm'] == arm
    if arm is None:
        with pytest.raises(ValueError, match='not critical'):
            cs.own_critical_system(s)
    else:
        cs.own_critical_system(s)


def test_a_slightly_wrong_flux_is_not_accepted():
    """A smooth error of 3e-10 in phi0 misses each bound by less than a factor
    of 1000 (seen on two kernels: ratio 3.9e-9, backward error 8.5e-13)."""
    s = cs.own_critical_system(awkward(2))
    r = cs.critical_record(dataclasses.replace(
        s, phi0=s.phi0*(1.0+3.0e-10*np.cos(np.linspace(0.0, np.pi, s.n)))))
    assert 2.0e-9 < r['critical_ratio'] < 1.0e-6
    assert 2.0e-14 < r['backward_error_componentwise'] < 2.0e-12
    assert r['critical_arm'] is None and r['at_own_state'] is False


@pytest.mark.parametrize('name', list(FUNCTIONS))
def test_refusals(name):
    f = FUNCTIONS[name]
    with pytest.raises(ValueError, match='stagnant'):
        f(stagnant())
    s = present('1g-refl-8s', 64)
    cells = ns.cell_system(my_state(s), verified_band_rad_s=BAND)
    with pytest.raises(ValueError, match='already builds it at its own'):
        f(cells)
    for other in (None, s.medium, my_state(s), 'flowing'):
        with pytest.raises(ValueError, match='NoiseSystem'):
            f(other)


# ---------------------------------------------------------------- the record


def test_the_record_of_both_states():
    s = awkward(2)
    o = cs.own_critical_system(s)
    rs, ro = cs.critical_record(s), cs.critical_record(o)
    dx = s.mesh.cell_widths
    for r in (rs, ro):
        assert json.loads(json.dumps(r)) == r
        assert r['k_fv_minus_1'] == r['k_fv']-1
        assert r['mesh']['n_cells'] == 48 and r['mesh']['length_cm'] == s.mesh.length
        assert (r['mesh']['dx_min_cm'], r['mesh']['dx_max_cm']) == (dx.min(), dx.max())
        assert r['faces'] == dict(left='reflecting', right='zero_flux')
        assert r['loop_time_s'] == 5.0 and r['return_fraction'] == 0.6
        assert r['critical_ratio_rtol'] == 1e-9
        assert r['backward_error_componentwise_rtol'] == 2e-15
    assert rs['at_own_state'] is False and rs['critical_arm'] is None
    assert ro['at_own_state'] is True and ro['critical_arm'] is not None
    assert 'is not at the critical state' in rs['state']
    assert 'is at the critical state' in ro['state']
    assert cs.critical_record(present('1g-zero-open', 64))['loop_time_s'] is None


def test_the_record_judges_the_flux_that_the_system_holds():
    """nu_sigma_f / k_FV with another flux is not at its own state, although
    its eigenvalue is 1."""
    o = own('1g-zero-8s', 64)
    tilted = dataclasses.replace(o, phi0=o.phi0*(1+1e-4*np.linspace(0, 1, o.n)))
    r = cs.critical_record(tilted)
    assert abs(r['k_fv_minus_1']) <= 1e-12
    assert r['critical_arm'] is None and r['at_own_state'] is False
    assert r['critical_ratio'] > 1e-7 and 'is not at' in r['state']


def test_the_record_judges_the_eigenvalue_too(monkeypatch):
    """With an acceptance bound that the offset system passes, |k_FV - 1|
    still tells the states apart."""
    monkeypatch.setattr(ns, 'CELL_CRIT_RTOL', 1.0)
    r = cs.critical_record(present('1g-refl-8s', 64))
    assert r['critical_arm'] == 'ratio' and r['critical_ratio_rtol'] == 1.0
    assert r['at_own_state'] is False and 'is not at' in r['state']
    assert cs.critical_record(own('1g-refl-8s', 64))['at_own_state'] is True


# ------------------------------------------------------- the per-cell route


def my_state(s):
    """lambda_mode of the system's own data, every coefficient per cell."""
    G, n, med = s.G, s.n, s.medium

    def cells(key):
        return np.repeat(np.atleast_1d(np.asarray(med[key], dtype=float))[:, None], n, axis=1)
    return surrogate.lambda_mode(
        s.mesh, cells('D'), cells('v'), cells('sigma_a'), cells('nu_sigma_f'),
        list(s.precursors), u=med['u'], scatter=med.get('scatter'),
        chi_prompt=med.get('chi_prompt', [1.0]), groups=G, left=s.faces[0], right=s.faces[1],
        loop_time_s=s.loop_time_s, return_fraction=s.return_fraction, refine=1)


@pytest.mark.parametrize('case', NAMES+('awkward-1g', 'awkward-2g'))
def test_equal_to_the_per_cell_route(case):
    s = awkward(int(case[8])) if case.startswith('awkward') else present(case, 256)
    o = cs.own_critical_system(s)
    c = ns.cell_system(my_state(s), verified_band_rad_s=BAND)
    modes = [ns.absorption_mode('abs'), fission_every_group(s),
             ns.absorption_mode('wave', ns.advected(), groups=s.G-1),
             ns.source_mode('source', ns.window(20.0, 40.0))]
    dets = flux(s)+[ns.Detector('w', 'window', x_lo_cm=10.0, x_hi_cm=30.0, groups=s.G-1),
                    ns.Detector('p', 'point', x_cm=61.0, groups=0)]
    w = np.logspace(-3, 3, 7)
    a, b = (ns.kernel(x, modes, dets, w)['K'] for x in (o, c))
    for m in range(len(modes)):                     # a source mode is larger by orders
        assert worst(a[:, :, m], b[:, :, m]).max() <= 1e-7, modes[m].name
    # the system as given is told apart by more than 50 times that
    assert worst(ns.kernel(s, modes, dets, w)['K'][:, :, 0], b[:, :, 0])[0] > 5e-6


# --------------------------------------------------- low-frequency accuracy


@pytest.mark.parametrize('n, bound', [(50, 1.5e-3), (400, 2.0e-4)])
def test_low_frequency_response_against_the_exact_slab(n, bound):
    w = [1e-3, 1e-2, 1e-1]
    ref, sa = exact_slab(MEDR, PRER, 100.0, 6.0, w, n)
    assert loop6s(n).medium['sigma_a'] == pytest.approx(sa, rel=1e-11)

    def error(s):
        got = np.array([ns.mode_responses(s, [ns.absorption_mode('a')], x)['delta_phi'][0, 0]
                        for x in w])
        return np.array([np.abs(g/r-1).max() for g, r in zip(got, ref)])
    assert np.all(error(loop6s_own(n)) <= bound)
    if n == 50:                                     # control: the state as given
        assert error(loop6s(n))[0] > 0.1


# ----------------------------------------------------- zero-frequency gain


@pytest.mark.parametrize('n', [50, 400])
def test_the_closed_loop_gain_at_zero_frequency(n):
    s, o = loop6s(n), loop6s_own(n)
    for power in (8.0e+6, 8.0e+4, 4.0e+4):
        k_fb = -feedback_factor(s, power, 0.0).real
        # by hand: dP/P0 = -eps/(P0 (a_s/Wc + a_g (1/Wc + (1 - gamma)/hA)))
        Wc = PLANT['Mf']*20.0/100.0
        assert k_fb == pytest.approx(power*(6e-5/Wc+4e-5*(1/Wc+0.07/4e+5)), rel=1e-12)

        def gain(x):
            return fb.kernel(x, plant(power), [fission_every_group(x)], flux(x),
                             [1e-7, 1e-6])['power'][:, 0]*k_fb
        g = gain(o)
        assert abs(g[1].real-1) <= 1e-4, power
        # what is left is a finite-frequency term, not an offset
        assert g[1].imag/g[0].imag == pytest.approx(10.0, rel=0.05), power
        assert abs(gain(s)[1].real-1) > 5e-4, power


# --------------------------------------------------------- the estimate


LOW = (1e-4, 1e-3, 1e-2, 0.1, 1.0)


def _judge_estimate(est, actual):
    judged = actual >= 1e-4
    assert judged[:3].all()
    miss = np.abs(est['estimate']/actual-1)[judged]
    assert miss.max() <= 0.02, miss


@pytest.mark.parametrize('name', NAMES)
def test_open_loop_estimate_is_the_difference_of_the_two_systems(name):
    s, o = present(name, 512), own(name, 512)
    est = cs.critical_offset(s, LOW)
    K = [ns.kernel(x, [ns.absorption_mode('a')], flux(x), LOW)['K'][:, :, 0] for x in (s, o)]
    actual = np.abs(K[0]/K[1]-1)
    for g in range(s.G):
        _judge_estimate(est, actual[:, g])
    assert est['loop'] == 'open'


@pytest.mark.parametrize('name', ['1g-refl-8s', '1g-refl-40s'])
def test_closed_loop_estimate(name):
    s, o = present(name, 512), own(name, 512)
    opened = cs.critical_offset(s, LOW)['estimate']
    for power in (8.0e+6, 8.0e+4):
        f = plant(power)
        est = cs.critical_offset(s, LOW, f)
        K = [fb.kernel(x, f, [ns.absorption_mode('a')], flux(x), LOW)['K'][:, 0, 0]
             for x in (s, o)]
        actual = np.abs(K[0]/K[1]-1)
        judged = actual >= 1e-4
        assert judged.any()
        assert np.abs(est['estimate']/actual-1)[judged].max() <= 0.02, power
        assert est['loop'] == 'closed'
        if power == 8.0e+6:                           # feedback removes the pole
            assert opened[0] > 100*est['estimate'][0]


GAIN_CASES = {'2g-zero-8s': lambda: present('2g-zero-8s', 64), 'awkward-1g': lambda: awkward(1),
              'awkward-2g': lambda: awkward(2), 'g=n=2': two_by_two}


@pytest.mark.parametrize('case', list(GAIN_CASES))
def test_gain_flux_response_and_estimate_against_a_dense_solve_of_this_module(case):
    """The power response G in every part (direct term, every group with
    weight 1, cell widths, loop), the flux response H (weighted with
    nu_sigma_f, over the same integral of phi0), and |k_FV - 1| times H, not
    G, in an open and in a closed loop."""
    s = GAIN_CASES[case]()
    mine = OwnFV(s)
    k, _ = mine.k_and_mode()
    w = np.array([3.0, 1e-3, 1e+4, 0.1, 1e+2])      # not sorted: one value per frequency
    power = 8.0e+6
    opened = [mine.respond(x) for x in w]
    closed = [mine.respond(x, feedback_factor(s, power, x)) for x in w]
    for est, ref in ((cs.critical_offset(s, w), opened),
                     (cs.critical_offset(s, w, plant(power)), closed)):
        G, H = (np.array([r[i] for r in ref]) for i in (0, 1))
        assert np.array_equal(est['omega_rad_s'], w)
        for key, want in (('gain', G), ('flux_response', H)):
            assert np.iscomplexobj(est[key]) and est[key].shape == w.shape
            assert np.abs(est[key]/want-1).max() <= 1e-7, key
        assert est['k_fv'] == pytest.approx(k, abs=1e-11)
        assert est['k_fv_minus_1'] == est['k_fv']-1
        assert not np.iscomplexobj(est['estimate'])
        assert np.abs(est['estimate']/(abs(k-1)*np.abs(H))-1).max() <= 1e-5
        # at 1e4 rad/s the direct term is most of G, so that H and G part
        assert abs(np.abs(G[2])/np.abs(H[2])-1) > 0.05


def test_the_flux_response_does_not_depend_on_the_scale_of_phi0():
    """A factor that is no power of two is not removed by the unit-production step: H must divide by the production
    of phi0 (1.3 here)."""
    s = awkward(1)
    w = [1e-3, 1.0, 1e+2]
    scaled = dataclasses.replace(s, phi0=1.3*s.phi0)
    for key in ('flux_response', 'gain', 'estimate'):
        a, b = (cs.critical_offset(x, w)[key] for x in (s, scaled))
        assert np.abs(b/a-1).max() <= 1e-6, key


def slow(G):
    """Slow neutrons, so that the open-loop H is near 1 at 20 to 50 rad/s."""
    med, pre = (dict(MED1, v=2.2e+3), PRE1) if G == 1 else (dict(MED2, v=[1.8e+5, 4.0e+3]), PRE2)
    return ns.flowing_system(slab_1d(100.0, 16), med, pre, 8.0, 1.0, verified_band_rad_s=BAND)


# power W, salt heat capacity J/K, omega rad/s; the first: open loop. With the
# light salt |G|, |G - 1|, and |H| all differ (1.04, 0.34, and 0.42 with one
# group at 50 rad/s); near zero frequency H = G, both 1.38 where |G - 1| = 0.39
MODERATE = {'open': (0.0, None, (0.1, 5.0, 20.0, 50.0)),
            '800 MW, light salt': (8.0e+8, 6.0e+3, (20.0, 50.0)),
            '8 GW, near zero frequency': (8.0e+9, 6.0e+6, (1e-3, 0.1))}


@pytest.mark.parametrize('G', [1, 2])
@pytest.mark.parametrize('loop', list(MODERATE))
def test_the_flux_response_is_the_difference_of_the_two_states_in_each_normalization(G, loop):
    """(k_FV - 1) H, complex, against present/own - 1 of two dense solves.

    Without k_FV - 1, the difference is H for the power of a fission and the
    power and the flux over phi0 of an absorption perturbation, H + 1 for the
    flux over phi0 of a fission perturbation, and H - 1 for the flux of an
    absorption perturbation in absolute units, both states at unit
    production. Neither G nor G - 1 agrees in the closed loop."""
    power, Mf, omega = MODERATE[loop]
    s = slow(G)
    o = cs.own_critical_system(s)
    k, _ = OwnFV(s).k_and_mode()
    est = cs.critical_offset(s, omega, plant(power, Mf=Mf) if power else None)
    assert est['loop'] == ('closed' if power else 'open')
    nsf = np.atleast_1d(np.asarray(s.medium['nu_sigma_f'], dtype=float))
    for i, w in enumerate(omega):
        F = feedback_factor(s, power, w, Mf) if power else 0.0
        (pf, hf, _), (qf, gf, _) = (OwnFV(x).respond(w, F) for x in (s, o))
        (pa, ha, xa), (qa, ga, ya) = (OwnFV(x).respond(w, F, 'absorption') for x in (s, o))
        H, gain = est['flux_response'][i], est['gain'][i]
        assert abs(H/hf-1) <= 1e-9 and abs(gain/pf-1) <= 1e-9
        # one flux number in absolute units: production with the given nu_sigma_f in both
        ax, ay = (float(nsf@z.real.sum(axis=1))+1j*float(nsf@z.imag.sum(axis=1)) for z in (xa, ya))
        slope = {'power, fission': (pf/qf-1, H), 'power, absorption': (pa/qa-1, H),
                 'flux over phi0, absorption': (ha/ga-1, H),
                 'flux over phi0, fission': (hf/gf-1, H+1),
                 'absolute flux, absorption': (ax/ay-1, H-1)}
        for what, (change, want) in slope.items():
            assert abs(change/(k-1)-want) <= 1.5e-3*max(abs(want), 1.0), (what, w)
        assert est['estimate'][i] == pytest.approx(abs(pf/qf-1), rel=1e-3)
        if power:
            assert abs(abs(gain-1)/abs(H)-1) > 0.1, w           # G - 1 is another number
            assert abs(abs(gain)/abs(H)-1) > 0.04 or w < 1.0, w      # and so is G


@pytest.mark.parametrize('name', ['1g-refl-8s', '2g-zero-open'])
def test_open_loop_gain_is_the_feedback_kernel_without_coefficients(name):
    """Up to 1e4 rad/s, where the direct term is most of the gain."""
    s = present(name, 256)
    w = np.logspace(-3, 4, 15)
    ref = fb.kernel(s, plant(8.0e+6, 0.0, 0.0), [fission_every_group(s)], flux(s), w)
    got = cs.critical_offset(s, w)['gain']
    assert np.abs(got/ref['power'][:, 0]-1).max() <= 1e-9
    assert abs(got[-1]) < 1.5 and abs(got[-1]-1) < 0.8


def test_a_system_below_criticality_has_a_positive_estimate():
    """k_FV < 1: the estimate is a magnitude."""
    s = present('1g-refl-8s', 64)
    low = dataclasses.replace(s, medium=dict(s.medium, nu_sigma_f=s.medium['nu_sigma_f']*(1-1e-4)))
    est = cs.critical_offset(low, [0.1, 1.0])
    k, _ = OwnFV(low).k_and_mode()
    assert est['k_fv_minus_1'] == pytest.approx(k-1, abs=1e-11) and k < 1
    assert np.all(est['estimate'] > 0.01) and est['exceeds'].all()


def test_the_flag_and_the_tolerance():
    s = present('1g-refl-8s', 64)
    est = cs.critical_offset(s, LOW)
    e = est['estimate']
    assert est['tol'] == 1e-2 and est['exceeds'].dtype == bool
    assert est['exceeds'].tolist() == [True, True, True, False, False]
    assert e[2] > 0.02 and e[3] < 0.005                 # far from the default tolerance
    at = cs.critical_offset(s, LOW, tol=float(e[2]))
    assert at['exceeds'].tolist() == [True, True, False, False, False]     # not at equality
    just = cs.critical_offset(s, LOW, tol=float(np.nextafter(e[2], 0)))
    assert just['exceeds'].tolist() == [True, True, True, False, False]
    one = cs.critical_offset(s, 1e-3)
    assert one['estimate'].shape == (1,) and one['estimate'][0] == e[1]
    for tol in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match='tol'):
            cs.critical_offset(s, LOW, tol=tol)
    for w in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            cs.critical_offset(s, [w])


# ------------------------------------------------------ the exact routes


def _exact_routes(s):
    det = [ns.Detector('w', 'window', x_lo_cm=20.0, x_hi_cm=60.0, groups=s.G-1)]
    terms = [ns.Term('absorption')]
    return (lambda: nf.exact_propagating_csd(s, det, terms, [1.0], S_in=1.0),
            lambda: nf.exact_local_white_csd(s, det, terms, nf.LocalWhiteCovariance(s, 1.0),
                                             [1.0], nodes=2, piece_cm=20.0))


@pytest.mark.parametrize('name', ZERO_FLUX)
def test_the_exact_routes_refuse_a_returned_system(name):
    for n in (512, 4096):
        for route in _exact_routes(own(name, n)):
            with pytest.raises(ValueError, match='phi0 is not a positive multiple'):
                route()


def test_control_the_exact_routes_take_the_system_as_given():
    for route in _exact_routes(present('1g-zero-8s', 512)):
        assert np.all(np.isfinite(route()['S_y']))


# ------------------------------------------------ the texts a user can see

def _no_card(message):
    """run_noise shows these texts to its users."""
    low = message.lower()
    assert 'task-' not in low and ' p1' not in low, message


def _message(call) -> str:
    with pytest.raises(ValueError) as exc:
        call()
    return str(exc.value)


def test_no_refusal_names_a_work_item(monkeypatch):
    s = present('1g-refl-8s', 64)
    cells = ns.cell_system(my_state(s), verified_band_rad_s=BAND)
    zero = dataclasses.replace(s, phi0=s.phi0*(np.arange(s.n) != 0))
    for f in FUNCTIONS.values():
        for other in (stagnant(), cells, s.medium):
            _no_card(_message(lambda: f(other)))
    text = _message(lambda: cs.critical_record(zero))
    assert 'phi0 must be positive' in text
    _no_card(text)
    # a response that is not finite: the open-loop solve is replaced
    real = ns.mode_responses
    with monkeypatch.context() as m:
        m.setattr(ns, 'mode_responses', lambda *a, **k: {
            'delta_phi': np.full_like(real(*a, **k)['delta_phi'], np.nan)})
        text = _message(lambda: cs.critical_offset(s, [1.0]))
    assert 'not finite' in text
    _no_card(text)
    monkeypatch.setattr(ns, 'CELL_CRIT_RTOL', -1.0)
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', -1.0)
    text = _message(lambda: cs.own_critical_system(s))
    assert 'not critical' in text
    _no_card(text)
