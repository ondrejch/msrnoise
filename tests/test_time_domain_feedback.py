"""Temperature feedback in msrnoise.time_domain (card TASK-20261027-03 P3,
with the inlet-temperature addendum of 2026-10-29).

Criteria of the card, each against a reference written here from the card
(D2-D4, D6, D8, D10, D11; TASK-20261025-03 D7-D9), never from
msrnoise.time_domain:

* D-FB  ``A_aug(omega) = A_a + i omega M_a + L_a(omega)`` within
        4 eps max|A_aug| (``feedback.augmented_block`` against the solver's
        A_a and M_a, and an L_a(omega) built here from
        ``transport.loop_transfer`` and the D3 thermal entry); A_a real;
* U-FB  the thermal rows of the solver's forcing (the fission modes' direct
        power term, the inlet mode) at 17 sample times of 1 rad/s against
        ``A Re(b_T exp(i omega t))``, b_T built here from D2/D3, within
        1e-14 of max|b_T| A;
* I-FB  the linearized gain (cos start, D7/D8 rule, the fit with one
        (-1)^k column) against K_disc of ``feedback.augmented_block`` at the
        warped omega' with both loops at the true omega, <= 1e-6 per pair;
        pairs below 1e-9 of their maximum over {0.01, 0.1, 1, 10} rad/s
        reported, not judged;
* L-FB  the same runs against ``feedback.kernel`` at the true omega,
        <= 2e-4 at N = 256, and the order rule where e_512 >= 10 e_I;
* N-FB  tS at power against the 0-D system of D11 with the D2 bilinear
        power and the D4 bilinear cross sections, written here and
        integrated by ``solve_ivp`` (DOP853, rtol 1e-12, atol 1e-14 per
        scaled component): gains <= 2e-4 at N = 256, the order rule where
        the N = 512 difference is >= 1e-8, and the window means;
* NW-1  every chord-Newton step converges within 30 iterations, and the
        record holds the largest count (counted here by wrapping the
        solver's factorizations);
* Z-TD  ``feedback=None`` and an all-zero model bitwise equal to the landed
        module (``064ef4c``, read from git; skipped without it) on the
        TASK-20261025-03 P1 fixtures and, opt-in, its owl subset; the
        all-zero model bitwise equal to ``feedback=None`` (no git needed);
* R-TD  refusals: a model the thermal setup refuses, a non-converging
        step, ``tau_L/dt`` not an integer within 1e-12;
* IT-1  the inlet law path against the Sinusoid path; ``sampled_law``;
* IT-2  the sampled-record identity ``Y_j = K_disc,j X_j`` in band;
* IT-3  the inlet and ``sampled_law`` refusals;
* M-FB-0 and M-FB as redesigned on 2026-10-29 (owner OQ-27 A = 0.01, OQ-28
        the 1/2 and 1/8 rule): the frozen-spectrum validity checks S1 and
        S2 with the test's own assembly, and the CN and BE orders on the
        card's judged pairs of the manufactured trajectory (the extra
        source built here; CN in the default leg, BE opt-in);
* RC-FB (owner OQ-29, "Add a residual check"; hook ``_step_residuals`` of
        ``d8123d4``): s_next <= 1e-10 at every step of every M-FB and N-FB
        run the module executes; the hook's refusals; hook on bitwise equal
        to hook off on every other key, and hook off bitwise equal to
        ``1504bc4`` (read from git; skipped without it).

The original M-FB stays history: the owner's ruling STOP-3 of 2026-10-29
replaced it by the redesign above.

Owner rulings of 2026-10-29 (post-results, from the implementer's smoke):
1. STOP-1 "Judge them at 2N": the L-FB bound 2e-4 is unchanged; the
   inlet-mode pairs on ``nodes='cells'`` at 1 rad/s are judged at N = 512
   (the N = 256 value is recorded). Their order rule still reads N = 256
   and N = 512.
2. STOP-2 "Order from actual dt": the observed order is
   ``p = log(e_1/e_2)/log(dt_1/dt_2)`` with the snapped step sizes of
   ``step_size``; the band is unchanged, read as the halving ratio
   ``2^p`` in [3.5, 4.5] (p in [1.807, 2.170]). On a delayed loop at
   0.01 rad/s the two step counts are 4 and 7 per loop delay, not a
   halving.
3. Card correction: the settle mutants (10 T_th dropped, T_th = M_f/hA) are
   visible at 0.1-10 rad/s, where 10 T_th = 1790 s binds, not at 0.01.

Owner ruling of 2026-10-30 (after the review of 170fcbc): the outlet
temperature's L-FB check, the test author's addition, is judged at 2N like
STOP-1 (bound 2e-4 and the order rule kept), on every nodes='cells' pair at
1 and 10 rad/s; it was reported only before.

Reading of N-FB's amplitudes (from the card text): ``a`` is the zero-power
response amplitude of TASK-20261025-03 N-1, ``A = a/|K_ns|`` with K_ns from
``noise_sim.kernel`` of the base system on the uniform ``own`` detector. P4
runs N-FB on the C1 ladder "with the same A_k as the zero-power ladder
(from noise_sim.kernel of the same base)" and reports "the at-power response
amplitude a_k,cl = A_k |K_cl,ref|" as a separate quantity, so ``a`` in
N-FB's window-mean floor ``1e-3 a`` is the zero-power one. The at-power
amplitude is recorded beside it.

Additions of the test author (each named in its docstring): D-FB on a
tau_L = 0 loop (``t0``); the solver's M_a, loop matrix and x0_inf against
their definitions; an independent Crank-Nicolson stepper of the augmented
system (linear, and nonlinear with full Newton) compared sample by sample
with ``integrate`` on short runs, the history hook included; the solver's
bilinear term and chord Jacobian against an independent N(z); the settle
rule of D8; ``discrete_kernel(feedback=...)`` against the independent
K_disc; the gain fit against an independent D8 fit with the (-1)^k column;
I-FB, L-FB and the order rule on the outlet salt temperature (its L-FB
value at N = 256 is 2.1e-4 to 3.5e-4 on nodes='cells' at 1 rad/s, and
6.1e-4 for the inlet mode at 10 rad/s on tZ, with e_256/e_512 = 4.00, the
CN frequency warp of the salt transit, omega tau_c (omega dt)^2/12; owner
ruling of 2026-10-30: judged at 2N like STOP-1, bound 2e-4 and the order
rule kept, on every nodes='cells' pair at 1 and 10 rad/s, N = 256 on the
rest); window sample 0 from the zero state with np.empty poisoned
(REV-1504bc4-01) and no ComplexWarning on a tau = 0 loop
(REV-1504bc4-02); the zero short-circuit's
temperatures against the forced augmented run; the chord convergence rule
of D8 on a solve with a forced roundoff floor.

Default leg: every cheap check, and the run-based criteria on a subset
chosen to keep the module within the card's 180 s (named in
``_DEFAULT_*``). ``MSRNOISE_FB_FULL=1`` runs every configuration, mode,
detector and frequency of the card.
"""
from __future__ import annotations

import functools
import importlib.util
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import splu

from msrnoise import feedback as fbm
from msrnoise import mesh, noise_sim as ns, synthesis, transport
from msrnoise import time_domain as td

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_FB_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_FB_FULL=1')
EPS = 2.0**-52
LANDED = '064ef4c'          # the merge that landed TASK-20261025-03 P1/P2 and P1 here

# ---------------------------------------------------------------------------
# fixtures of TASK-20261025-03 P1 (64 cells) and D10 (card values in SI)
# ---------------------------------------------------------------------------
MED_1G = dict(D=1.0, v=2.2e+5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=20.0)
PRE_1G = [{'beta': 0.0064, 'lambda': 0.0784}]
MED_2G = dict(D=[1.45, 0.85], v=[1.8e+7, 4.0e+5],
              sigma_a=[2.0e-3, 1.73e-2], nu_sigma_f=[1.0e-3, 2.02e-2],
              u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
              chi_prompt=[1.0, 0.0])
PRE_2G = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
BAND = (0.1, 1e3)

P0 = 8.0e+6               # W
WC = 3.6e+5               # W/K (steady core rise 22.222 K)
MG = 6.444e+6             # J/K
HA = 3.6e+4               # W/K
GAMMA = 0.934
ALPHA_S = -8.712e-5       # 1/K
ALPHA_G = -6.66e-5        # 1/K
MF_STAGNANT = 1.8e+6      # J/K
KS_STAGNANT = 3.6e+5      # W/K

TOL_I = 1e-6
TOL_L = 2e-4
FLOOR_I = 1e-9
ORDER_BAND = (3.5, 4.5)   # the halving ratio 2^p
TOL_N = 2e-4
I_OMEGAS = (0.01, 0.1, 1.0, 10.0)


@functools.lru_cache(maxsize=None)
def _system(name: str, n: int = 64):
    m = mesh.slab_1d(100.0, n)
    if name == 'tN_1g':
        return ns.flowing_system(m, MED_1G, PRE_1G, 8.0, 1.0, verified_band_rad_s=BAND)
    if name == 'tN_2g':
        return ns.flowing_system(m, MED_2G, PRE_2G, 8.0, 1.0, verified_band_rad_s=BAND)
    if name == 'tZ':
        return ns.flowing_system(m, MED_1G, PRE_1G, 2.0, 0.9, verified_band_rad_s=BAND,
                                 left='zero_flux', right='reflecting')
    if name == 'tO':
        return ns.flowing_system(m, MED_1G, PRE_1G, None, 1.0, verified_band_rad_s=BAND)
    if name == 't0':
        return ns.flowing_system(m, MED_1G, PRE_1G, 0.0, 0.5, verified_band_rad_s=BAND)
    if name == 'tS':
        return ns.stagnant_system(m, dict(MED_1G, u=0.0), PRE_1G, verified_band_rad_s=BAND)
    if name == 'tN_2g_l2':        # M-FB's 2-G tN: loop 2 s, r = 0.9
        return ns.flowing_system(m, MED_2G, PRE_2G, 2.0, 0.9, verified_band_rad_s=BAND)
    raise KeyError(name)


def _thermal_values(system) -> dict:
    """D10 totals: M_f = Wc L/u on a flowing system."""
    if system.kind == 'stagnant':
        return dict(Mf=MF_STAGNANT, Ks=KS_STAGNANT, Wc=0.0, sink=KS_STAGNANT)
    L, u = float(system.mesh.length), float(system.u)
    return dict(Mf=WC*L/u, Ks=None, Wc=WC, sink=WC)


def _model(system, nodes, r_T, alpha_s=ALPHA_S, alpha_g=ALPHA_G):
    th = _thermal_values(system)
    tm = fbm.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=th['Mf'],
                          graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                          salt_power_fraction=GAMMA, loop_return_fraction_T=r_T,
                          sink_conductance_W_per_K=th['Ks'], nodes=nodes)
    return fbm.FeedbackModel(tm, fbm.ProductionChannels(alpha_s, alpha_g))


# configurations: (system, nodes, r_T); the card's set and the tau_L = 0 loop
CARD_CONFIGS = tuple(
    (s, nodes, rT)
    for s in ('tN_1g', 'tN_2g', 'tZ', 'tO', 'tS')
    for nodes in (1, 'cells')
    for rT in ((0.0, 0.5) if s in ('tN_1g', 'tN_2g', 'tZ') else (0.0,)))
T0_CONFIGS = (('t0', 1, 0.5), ('t0', 'cells', 0.5))


def cid(cfg) -> str:
    s, nodes, rT = cfg
    return f"{s}-{'n1' if nodes == 1 else 'cells'}-rT{rT:g}"


def _split(name: str):
    """'tZ@32' -> ('tZ', 32); 'tZ' -> ('tZ', 64)."""
    s, _, n = name.partition('@')
    return s, int(n) if n else 64


@functools.lru_cache(maxsize=None)
def _tds(cfg, zero: bool = False):
    """The solver's system of a configuration: base fv_critical (flowing) or
    system (stagnant), D8; zero=True: every reactivity coefficient 0.0."""
    s, nodes, rT = cfg
    system = _system(*_split(s))
    base = 'fv_critical' if system.kind == 'flowing' else 'system'
    coeff = (0.0, 0.0) if zero else (ALPHA_S, ALPHA_G)
    return td.from_noise_system(system, base=base, feedback=_model(system, nodes, rT, *coeff))


# ---------------------------------------------------------------------------
# modes and detectors (TASK-20261025-03 P1, plus the inlet mode)
# ---------------------------------------------------------------------------
def _mode(name: str, G: int):
    if name == 'A_uniform':
        return ns.absorption_mode('A_uniform', ns.uniform(), 0, ns.RELATIVE)
    if name == 'F_uniform':
        return ns.fission_mode('F_uniform', ns.uniform(), 1 if G == 2 else 0, ns.RELATIVE)
    if name == 'A_advected':
        return ns.absorption_mode('A_advected', ns.advected(), 0, ns.RELATIVE)
    if name == 'A_window':
        return ns.absorption_mode('A_window', ns.window(40.0, 60.0), 0, '1/cm')
    if name == 'S_uniform':
        return ns.source_mode('S_uniform', ns.uniform(), 0)
    if name == 'T_inlet':
        return fbm.inlet_temperature_mode('T_inlet')
    raise KeyError(name)


def _mode_names(system) -> tuple:
    if system.kind == 'flowing':
        return ('A_uniform', 'F_uniform', 'A_advected', 'A_window', 'S_uniform', 'T_inlet')
    return ('A_uniform', 'F_uniform', 'A_window', 'S_uniform')


def _detectors(system) -> list:
    return ([ns.Detector(f'abs_g{g}', kind='uniform', groups=g, normalization='absolute')
             for g in range(system.G)]
            + [ns.Detector('own_up', kind='window', x_lo_cm=0.0, x_hi_cm=25.0, groups=0,
                           normalization='own'),
               ns.Detector('own_down', kind='window', x_lo_cm=75.0, x_hi_cm=100.0,
                           groups=0, normalization='own'),
               ns.Detector('own_point', kind='point', x_cm=50.0, groups=0,
                           normalization='own')])


# ---------------------------------------------------------------------------
# independent constructions
# ---------------------------------------------------------------------------
def _betas(system) -> np.ndarray:
    """beta_ih (C, G) from the precursor data."""
    G = system.G
    out = np.zeros((len(system.precursors), G))
    for i, p in enumerate(system.precursors):
        b = np.asarray(p['beta'], dtype=float)
        out[i] = b if b.ndim else np.full(G, float(b))
    return out


def _chi(system) -> np.ndarray:
    if system.G == 1:
        return np.ones(1)
    return np.asarray(system.medium['chi_prompt'], dtype=float)


def _group(system, key) -> np.ndarray:
    return np.asarray(system.group_values(key), dtype=float)


class Ctx:
    """Every piece of one configuration's augmented system, built here from
    the card (D1-D4, D8) and the base system's data: the node layout, the
    rates, the channel derivatives, M_a, L_a(omega), the forcing and N(z)."""

    def __init__(self, cfg, zero: bool = False):
        self.cfg = cfg
        self.tds = _tds(cfg, zero)
        sysb = self.tds.noise_system          # the base (rebuilt for fv_critical)
        self.system = sysb
        s, nodes, rT = cfg
        self.rT = rT
        G, n, C = sysb.G, sysb.n, sysb.C
        self.G, self.n, self.C = G, n, C
        self.N = n*(G + C)
        dx = np.asarray(sysb.mesh.cell_widths, dtype=float)
        L = float(sysb.mesh.length)
        self.dx, self.L = dx, L
        if nodes == 1:
            self.node = np.zeros(n, dtype=int)
            self.nT = 1
            self.w = np.array([1.0])
        else:
            self.node = np.arange(n)
            self.nT = n
            self.w = dx/dx.sum()
        self.NZ = self.N + 2*self.nT
        th = _thermal_values(sysb)
        self.th = th
        self.flowing = sysb.kind == 'flowing'
        self.loop = self.flowing and sysb.loop_time_s is not None
        self.tau = float(sysb.loop_time_s) if self.loop else None
        self.nu = _group(sysb, 'nu_sigma_f')
        self.phi0 = np.asarray(sysb.phi0, dtype=float)
        self.Pi0 = float((self.nu[:, None]*self.phi0*dx[None, :]).sum())
        self.rate_s = GAMMA*P0/(self.w*th['Mf'])
        self.rate_g = (1.0 - GAMMA)*P0/(self.w*MG)
        self.flow0 = (th['Mf']*float(sysb.u)/L)/(self.w[0]*th['Mf']) if self.flowing else 0.0
        ch = self.tds.feedback.channels         # the model this test built
        self.dnu_s = ch.alpha_salt_per_K*self.nu
        self.dnu_g = ch.alpha_graphite_per_K*self.nu
        self.betas = _betas(sysb)
        self.beta_h = self.betas.sum(axis=0)
        self.chi = _chi(sysb)
        v = np.atleast_1d(np.asarray(sysb.medium['v'], dtype=float))
        if v.size == 1 and G > 1:
            v = np.full(G, float(v[0]))
        self.Mdiag = np.concatenate([np.repeat(1.0/v[g], n) for g in range(G)]
                                    + [np.ones(n*C), np.ones(2*self.nT)])

    # --- L_a(omega) and the step matrix --------------------------------------
    def L_aug(self, omega: float) -> sp.csc_matrix:
        """L_a(omega): -(u/dx_0) r exp(-(lambda + i omega) tau) at (inlet row,
        last cell) per family, and -Wc/(w_0 M_f) r_T exp(-i omega tau_L) at
        (first salt row, last salt column); zero without a loop."""
        NZ = self.NZ
        if not self.loop:
            return sp.csc_matrix((NZ, NZ), dtype=complex)
        sysb, G, n = self.system, self.G, self.n
        u = float(sysb.u)
        rows, cols, vals = [], [], []
        for i, p in enumerate(sysb.precursors):
            h = transport.loop_transfer(omega, float(p['lambda']), self.tau,
                                        float(sysb.return_fraction))
            rows.append((G + i)*n)
            cols.append((G + i)*n + n - 1)
            vals.append(-(u/float(self.dx[0]))*h)
        rows.append(self.N)
        cols.append(self.N + self.nT - 1)
        vals.append(-self.flow0*self.rT*np.exp(-1j*omega*self.tau))
        return sp.csc_matrix((np.asarray(vals, dtype=complex), (rows, cols)),
                             shape=(NZ, NZ)).tocsc()

    @functools.cached_property
    def Z_ref(self):
        """feedback.augmented_block at 1 rad/s (the P1 assembly)."""
        return fbm.augmented_block(self.system, self.tds.feedback, 1.0)['matrix'].tocsc()

    @functools.cached_property
    def A_a(self) -> np.ndarray:
        """A_a = Re(A_aug(1) - L_a(1)) dense (the iM_a part is imaginary)."""
        Z = self.Z_ref.toarray() - self.L_aug(1.0).toarray()
        return np.ascontiguousarray(Z.real)

    @functools.cached_property
    def L0(self) -> np.ndarray:
        return np.ascontiguousarray(self.L_aug(0.0).toarray().real)

    # --- forcing --------------------------------------------------------------
    def rhs(self, mode, omega: float) -> np.ndarray:
        """(b_m, b_T,m) of a mode at omega from feedback.augmented_block."""
        out = fbm.augmented_block(self.system, self.tds.feedback, omega, modes=[mode])
        return np.asarray(out['rhs'][0], dtype=complex)

    def b_T(self, mode, omega: float) -> np.ndarray:
        """The thermal right side built here (D2, D3): the fission terms'
        direct power rate_j dm_j, or Wc/(w_0 M_f) on the first salt row."""
        nT = self.nT
        out = np.zeros(2*nT, dtype=complex)
        if isinstance(mode, fbm.InletTemperatureMode):
            out[0] = self.flow0
            return out
        for t in mode.terms:
            if t.kind != 'fission':
                continue
            dnu = self.term_unit(t)[:, None]*np.asarray(
                t.shape.cell_values(self.system, omega), dtype=complex)[None, :]
            cells = (dnu*self.phi0).sum(axis=0)*self.dx/self.Pi0
            dm = np.zeros(nT, dtype=complex)
            np.add.at(dm, self.node, cells)
            out[:nT] += self.rate_s*dm
            out[nT:] += self.rate_g*dm
        return out

    def term_unit(self, term) -> np.ndarray:
        G = self.G
        if isinstance(term.groups, int):
            w = np.zeros(G)
            w[term.groups] = 1.0
        else:
            w = np.asarray(term.groups, dtype=float)
        if term.kind == 'source' or term.unit != ns.RELATIVE:
            scale = np.ones(G)
        else:
            scale = _group(self.system, 'sigma_a' if term.kind == 'absorption'
                           else 'nu_sigma_f')
        return term.coefficient*w*scale

    def deltas(self, mode, omega: float, amp: float, t: float):
        """(dsa_m, dnu_m) (G, n) of a cos-start sinusoid at t (D5)."""
        dsa = np.zeros((self.G, self.n))
        dnu = np.zeros((self.G, self.n))
        if isinstance(mode, fbm.InletTemperatureMode):
            return dsa, dnu
        ph = np.exp(1j*omega*t)
        for term in mode.terms:
            c = self.term_unit(term)[:, None]*np.asarray(
                term.shape.cell_values(self.system, omega), dtype=complex)[None, :]
            v = amp*(c*ph).real
            if term.kind == 'absorption':
                dsa += v
            elif term.kind == 'fission':
                dnu += v
        return dsa, dnu

    # --- the bilinear term (D8) ----------------------------------------------
    def N_of(self, Z, dsa_m, dnu_m) -> np.ndarray:
        """N(z, t) for Z (NZ,) or (NZ, K): (dA_m + dA_T(theta)) dx on the
        neutron and precursor rows, -(rate_j/Pi0) sum_{N_j} sum_g dnu_tot
        dphi dx on the thermal rows."""
        Z = np.asarray(Z, dtype=float)
        one = Z.ndim == 1
        if one:
            Z = Z[:, None]
        G, n, C, N, nT = self.G, self.n, self.C, self.N, self.nT
        K = Z.shape[1]
        dphi = Z[:G*n].reshape(G, n, K)
        T = Z[N:N + nT][self.node]                     # (n, K)
        Gm = Z[N + nT:][self.node]
        dsa_tot = np.broadcast_to(dsa_m[:, :, None], (G, n, K))
        dnu_tot = (dnu_m[:, :, None] + self.dnu_s[:, None, None]*T[None]
                   + self.dnu_g[:, None, None]*Gm[None])
        prod = dnu_tot*dphi
        out = np.empty((self.NZ, K))
        prompt = np.einsum('h,hnk->nk', 1.0 - self.beta_h, prod)
        out[:G*n] = (dsa_tot*dphi - self.chi[:, None, None]*prompt[None]).reshape(G*n, K)
        out[G*n:N] = (-np.einsum('ih,hnk->ink', self.betas, prod)).reshape(C*n, K)
        cellp = np.einsum('gnk,n->nk', prod, self.dx)/self.Pi0
        q = np.zeros((nT, K))
        np.add.at(q, self.node, cellp)
        out[N:N + nT] = -self.rate_s[:, None]*q
        out[N + nT:] = -self.rate_g[:, None]*q
        return out[:, 0] if one else out

    def J_of(self, z, dsa_m, dnu_m) -> np.ndarray:
        """dN/dz at z: N is bilinear, so the central difference with unit
        steps is exact up to roundoff."""
        E = np.eye(self.NZ)
        return 0.5*(self.N_of(z[:, None] + E, dsa_m, dnu_m)
                    - self.N_of(z[:, None] - E, dsa_m, dnu_m))

    # --- detectors ------------------------------------------------------------
    def detect(self, dets, dphi) -> np.ndarray:
        return np.array([d.apply(self.system, dphi, None, d.steady(self.system))
                         for d in dets])


@functools.lru_cache(maxsize=None)
def _ctx(cfg, zero: bool = False) -> Ctx:
    return Ctx(cfg, zero)


@pytest.fixture
def note(request):
    """A measured value as a user property of the node (written to a junit
    file of family xunit1; never judged)."""
    def add(key, value):
        request.node.user_properties.append((key, str(value)))
    return add


def _relmax(got, ref) -> float:
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max()/np.abs(ref).max())


def _pairwise(got, ref) -> np.ndarray:
    got, ref = np.asarray(got), np.asarray(ref)
    return np.abs(got - ref)/np.abs(ref)


# --- K_disc (D9 of TASK-20261025-03 with the augmented block) ---------------
def _solve_refined(Z, r):
    lu = splu(sp.csc_matrix(Z, dtype=complex))
    z = lu.solve(r)
    for _ in range(2):
        z = z + lu.solve(r - Z@z)
    return z


@functools.lru_cache(maxsize=None)
def _k_disc(cfg, mode_name: str, omega: float, dt: float):
    """(K over the detectors, K of the outlet salt temperature, theta) of the
    periodic CN response: [A_aug(omega') - L_a(omega') + L_a(omega)] z = rhs
    at omega, omega' = (2/dt) tan(omega dt/2)."""
    c = _ctx(cfg)
    mode = _mode(mode_name, c.G)
    wp = (2.0/dt)*math.tan(omega*dt/2.0)
    Zp = fbm.augmented_block(c.system, c.tds.feedback, wp)['matrix'].tocsc()
    Z = (Zp - c.L_aug(wp) + c.L_aug(omega)).tocsc()
    z = _solve_refined(Z, c.rhs(mode, omega))
    dets = _detectors(c.system)
    dphi = z[:c.G*c.n].reshape(c.G, c.n)
    th = z[c.N:]
    return c.detect(dets, dphi), complex(th[c.nT - 1]), th


@functools.lru_cache(maxsize=None)
def _k_cl(cfg, mode_name: str, omega: float):
    """feedback.kernel at the true omega: (K over the detectors, dT_outlet)."""
    c = _ctx(cfg)
    mode = _mode(mode_name, c.G)
    out = fbm.kernel(c.system, c.tds.feedback, [mode], _detectors(c.system),
                     np.array([float(omega)]))
    return out['K'][0, :, 0], complex(out['dT_outlet'][0, 0])


def _fit(t, y, omega, amp, dt=None):
    """D8 of TASK-20261025-03, written here: least squares of y on
    [cos, sin, P_0..P_3(tau)] and, with dt, one (-1)^k column (k = t/dt);
    Y = a - i b, K = Y/A (cos start). Returns (K (D,), alternating (D,))."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    tau = 2.0*(t - t[0])/(t[-1] - t[0]) - 1.0
    cols = [np.cos(omega*t), np.sin(omega*t), np.ones_like(tau), tau,
            0.5*(3.0*tau**2 - 1.0), 0.5*(5.0*tau**3 - 3.0*tau)]
    if dt is not None:
        k = np.rint(t/dt)
        cols.append(1.0 - 2.0*(k % 2.0))
    A = np.stack(cols, axis=1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    K = (coef[0] - 1j*coef[1])/amp
    alt = coef[6] if dt is not None else None
    return K, alt


def _settle_ref(system, omega, *, thermal=True) -> float:
    """t_s = max(10 T, 20 T_c, 10 T_th) (D8), T_th = max(M_g/hA, M_f/(Wc +
    hA)) (stagnant Wc -> K_s); T_c of TASK-20261025-03 D7."""
    T = 2.0*math.pi/omega
    lam_min = min(float(p['lambda']) for p in system.precursors)
    if system.kind == 'stagnant':
        T_c = 1.0/lam_min
    else:
        tau = system.loop_time_s
        T_c = max((0.0 if tau is None else float(tau)) + system.mesh.length/float(system.u),
                  1.0/lam_min)
    t_s = max(10.0*T, 20.0*T_c)
    if not thermal:
        return t_s
    th = _thermal_values(system)
    T_th = max(MG/HA, th['Mf']/(th['sink'] + HA))
    return max(t_s, 10.0*T_th)


def _step_ref(system, omega, N) -> float:
    dt_max = 2.0*math.pi/omega/N
    tau = system.loop_time_s if system.kind == 'flowing' else None
    if tau is not None and tau > 0:
        return tau/math.ceil(tau/dt_max)
    return dt_max


# ---------------------------------------------------------------------------
# an independent Crank-Nicolson stepper of the augmented system
# ---------------------------------------------------------------------------
def _step_ind(c: Ctx, mode, *, omega, amp, dt, steps, linear, law=None,
              history=None, scheme='cn'):
    """z_k, k = 0..steps, of M_a z' + A_s z + L[z] + N(z, t) = f(t) by
    Crank-Nicolson (or backward Euler, the control): A_s = A_a (+ L_a(0) on
    a tau = 0 loop), the delayed loop L_a(0) z(t - tau) from the stored
    states (history(t) (C + 1,) for t <= 0), f(t) = A Re(rhs(omega) e^{i
    omega t}) or, for the inlet mode with a law, Wc/(w_0 M_f) a(t) on the
    first salt row; nonlinear: full Newton to roundoff."""
    NZ, N, nT = c.NZ, c.N, c.nT
    Mv = c.Mdiag
    delayed = c.loop and c.tau > 0
    A_s = c.A_a + (c.L0 if (c.loop and not delayed) else 0.0)
    m = int(round(c.tau/dt)) if delayed else None
    if delayed:
        assert abs(c.tau/dt - m) <= 1e-12*m
    r = c.rhs(mode, omega) if law is None else None
    th = 0.5 if scheme == 'cn' else 1.0

    def f(t):
        if law is not None:
            out = np.zeros(NZ)
            out[N] = c.flow0*float(law(t))
            return out
        return amp*(r*np.exp(1j*omega*t)).real

    out_rows = [(c.G + i)*c.n + c.n - 1 for i in range(c.C)] + [N + nT - 1]

    def past(z_hist, j):
        """L_a(0) applied to the state at step j (history for j <= 0)."""
        if j <= 0:
            v = np.zeros(NZ)
            if history is not None:
                v[out_rows] = np.asarray(history(j*dt), dtype=float)
            return c.L0@v
        return c.L0@z_hist[j]

    zs = np.zeros((steps + 1, NZ))
    left = np.diag(Mv/dt) + th*A_s
    right = np.diag(Mv/dt) - (1.0 - th)*A_s
    if linear:
        lu = np.linalg.inv(left)
    f_prev = f(0.0)
    n_prev = np.zeros(NZ)
    for k in range(steps):
        t1 = (k + 1)*dt
        f1 = f(t1)
        rhs = right@zs[k] + (1.0 - th)*(f_prev - n_prev) + th*f1
        if delayed:
            rhs = rhs - (1.0 - th)*past(zs, k - m) - th*past(zs, k + 1 - m)
        if linear:
            z = lu@rhs
            z = z + lu@(rhs - left@z)
        else:
            # Newton with the Jacobian refreshed every 4 increments (N is
            # bilinear, so the iteration contracts fast), to roundoff
            dsa, dnu = c.deltas(mode, omega, amp, t1)
            z = (2.0*zs[k] - zs[k - 1]) if k > 0 else zs[k].copy()
            prev = math.inf
            for j in range(80):
                if j % 4 == 0:
                    # SuperLU: a dense LAPACK LU of this size is dominated by
                    # BLAS thread contention on a loaded host
                    lu_j = splu(sp.csc_matrix(left + th*c.J_of(z, dsa, dnu)))
                F = left@z + th*c.N_of(z, dsa, dnu) - rhs
                d = lu_j.solve(-F)
                z = z + d
                # per block: the state and the temperatures, each to roundoff
                s = max(np.abs(d[:N]).max()/max(np.abs(z[:N]).max(), 1e-300),
                        np.abs(d[N:]).max()/max(np.abs(z[N:]).max(), 1e-300))
                if s <= 1e-15 or (s <= 1e-12 and s > 0.5*prev):
                    break
                prev = s
            else:
                raise AssertionError(f'the reference Newton did not converge at step {k + 1}')
            n_prev = c.N_of(z, dsa, dnu)
        zs[k + 1] = z
        f_prev = f1
    return zs


# ===========================================================================
# D-FB decomposition
# ===========================================================================
@pytest.mark.parametrize('omega', (0.1, 1.0, 10.0))
@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_dfb_decomposition(cfg, omega):
    """D-FB: max|A_aug(omega) - (A_a + i omega M_a + L_a(omega))| <= 4 eps
    max|A_aug(omega)|, A_aug from feedback.augmented_block on the base
    system, A_a and M_a the solver's, L_a(omega) built here; A_a real. The
    tau_L = 0 loop (t0) is the test author's addition."""
    c = _ctx(cfg)
    aug = td.augmented_system(c.tds)
    assert aug.A.dtype.kind == 'f', 'A_a must be stored real'
    Z = fbm.augmented_block(c.system, c.tds.feedback, omega)['matrix'].toarray()
    recon = (aug.A.toarray() + 1j*omega*np.diag(aug.M.diagonal())
             + c.L_aug(omega).toarray())
    err = float(np.abs(recon - Z).max())
    assert err <= 4*EPS*float(np.abs(Z).max()), f'D-FB {cid(cfg)} {omega}: {err:.3e}'


@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_dfb_mass_loop_and_scales(cfg):
    """Test author: M_a = diag(1/v_g, 1, 1) exactly (the thermal rows in rate
    form), the solver's L_a(omega) against the one built here (4 eps), the
    thermal loop coefficient -Wc/(w_0 M_f) r_T, x0_inf = ||(phi0, C0)||_inf
    with C0 solved here, dT_core = P0/Wc (stagnant P0/K_s) and T_th of D8."""
    c = _ctx(cfg)
    aug = td.augmented_system(c.tds)
    assert np.array_equal(aug.M.diagonal(), c.Mdiag)
    for w in (0.3, 2.0):
        La, Lm = aug.loop_matrix(w).toarray(), c.L_aug(w).toarray()
        assert np.abs(La - Lm).max() <= 4*EPS*max(np.abs(Lm).max(), 1.0)
    if c.loop:
        r, col, coeff = aug.thermal_loop
        assert (r, col) == (c.N, c.N + c.nT - 1)
        assert abs(coeff + c.flow0*c.rT) <= 4*EPS*c.flow0
    else:
        assert aug.thermal_loop is None
    # x0 = (phi0, C0): C0 from the precursor balance with the loop at omega = 0
    A0 = c.A_a[:c.N, :c.N] + c.L0[:c.N, :c.N]
    nG = c.G*c.n
    C0 = -np.linalg.solve(A0[nG:, nG:], A0[nG:, :nG]@c.phi0.ravel())
    x0 = max(np.abs(c.phi0).max(), np.abs(C0).max())
    assert abs(aug.x0_inf - x0) <= 1e-12*x0
    assert abs(aug.dT_core - P0/c.th['sink']) <= 1e-15*aug.dT_core
    T_th = max(MG/HA, c.th['Mf']/(c.th['sink'] + HA))
    assert abs(aug.T_th - T_th) <= 1e-15*T_th


def test_x0_inf_counts_precursors():
    """Test author (MX15): on a stagnant medium with nu_sigma_f > lambda/beta
    the steady precursor density exceeds the flux, so ||x0||_inf of D8's
    convergence scale is C0's: x0_inf = beta nu_sigma_f phi0/lambda."""
    m = mesh.slab_1d(10.0, 8)
    med = dict(D=1.0, v=2.2e+5, sigma_a=200.0, nu_sigma_f=200.0, u=0.0)
    system = ns.stagnant_system(m, med, PRE_1G, verified_band_rad_s=BAND)
    tds = td.from_noise_system(system, feedback=_model(system, 1, 0.0))
    phi0 = float(np.abs(system.phi0).max())
    C0 = 0.0064*200.0*phi0/0.0784
    assert C0 > 10*phi0
    assert abs(td.augmented_system(tds).x0_inf - C0) <= 1e-12*C0


# ===========================================================================
# U-FB forcing
# ===========================================================================
@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_ufb_forcing(cfg):
    """U-FB: the thermal rows of the solver's forcing at 17 sample times of
    omega = 1 rad/s equal A Re(b_T exp(i omega t)) within 1e-14 of max|b_T|
    A, b_T built here (D2: the fission modes' direct power rate_j dm_j; D3:
    Wc/(w_0 M_f) on the first salt row of the inlet mode); b_T equals the
    thermal right side of feedback.augmented_block. The neutron and
    precursor rows likewise against b_m (U-1's rule)."""
    c = _ctx(cfg)
    omega, amp = 1.0, 0.37
    T = 2.0*math.pi/omega
    for name in _mode_names(c.system):
        mode = _mode(name, c.G)
        r = c.rhs(mode, omega)
        bT = c.b_T(mode, omega)
        scale_T = max(float(np.abs(bT).max()), 1e-300)
        assert np.abs(r[c.N:] - bT).max() <= 1e-14*scale_T, f'b_T {name}'
        if name in ('F_uniform', 'T_inlet'):
            assert np.abs(bT).max() > 0
        else:
            assert np.all(bT == 0)
        bm = r[:c.N]
        for j in range(17):
            t = j*T/16.0
            f = td.forcing_at(c.tds, mode, td.Sinusoid(omega, amp), t)
            ph = np.exp(1j*omega*t)
            fT = amp*(bT*ph).real
            assert np.abs(f[c.N:] - fT).max() <= 1e-14*scale_T*amp, f'U-FB {name} t={t}'
            if np.abs(bm).max() > 0:
                assert np.abs(f[:c.N] - amp*(bm*ph).real).max() \
                    <= 1e-14*np.abs(bm).max()*amp, f'U-1 {name} t={t}'
            else:
                assert np.all(f[:c.N] == 0)


# ===========================================================================
# the settle rule of D8 (test author)
# ===========================================================================
@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_settle_rule(cfg):
    """Test author: settle_time with the model is max(10 T, 20 T_c, 10 T_th),
    T_th = max(M_g/hA, M_f/(Wc + hA)) (stagnant Wc -> K_s): 1790 s with D10
    wherever 10 T_th binds (0.1-10 rad/s); gain uses it; the all-zero model
    keeps the landed rule (the zero short-circuit)."""
    c = _ctx(cfg)
    zero = td.from_noise_system(c.system, feedback=_model(c.system, cfg[1], cfg[2], 0.0, 0.0))
    plain = td.from_noise_system(c.system)
    for omega in I_OMEGAS:
        ref = _settle_ref(c.system, omega)
        got = td.settle_time(c.tds, omega)
        assert abs(got - ref) <= 1e-14*ref, f'{omega}: {got!r} vs {ref!r}'
        if omega >= 0.1:
            assert abs(got - 1790.0) <= 1e-12*1790.0
        landed = _settle_ref(c.system, omega, thermal=False)
        assert td.settle_time(zero, omega) == td.settle_time(plain, omega)
        assert abs(td.settle_time(zero, omega) - landed) <= 1e-14*landed
        for N in (256, 512):
            dt = td.step_size(c.tds, omega, N)
            assert abs(dt - _step_ref(c.system, omega, N)) <= 4e-16*dt


def test_settle_rule_salt_branch():
    """Test author: T_th = max(M_g/hA, M_f/(Wc + hA)) of D8 on its salt
    branch: with M_g = 3.6e+4 J/K (M_g/hA = 1 s) the salt term binds,
    4.545 s flowing (Wc = M_f u/L) and stagnant (Wc -> K_s); D10's
    fixtures exercise only the graphite branch (179 s)."""
    for name in ('tN_1g', 'tS'):
        system = _system(name)
        th = _thermal_values(system)
        tm = fbm.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=th['Mf'],
                              graphite_heat_capacity_J_per_K=3.6e+4, conductance_W_per_K=HA,
                              salt_power_fraction=GAMMA, sink_conductance_W_per_K=th['Ks'])
        tds = td.from_noise_system(system, feedback=fbm.FeedbackModel(
            tm, fbm.ProductionChannels(ALPHA_S, ALPHA_G)))
        ref = th['Mf']/(th['sink'] + HA)
        assert ref > 3.6e+4/HA
        assert abs(td.augmented_system(tds).T_th - ref) <= 1e-15*ref


# ===========================================================================
# N(z) and the chord Jacobian (test author)
# ===========================================================================
@pytest.mark.parametrize('cfg', (('tZ', 'cells', 0.5), ('tN_2g', 1, 0.5), ('tS', 'cells', 0.0)),
                         ids=cid)
def test_bilinear_term_and_jacobian(cfg):
    """Test author: the solver's bilinear term N(z, t) (D8) and its chord
    Jacobian J_N(z) against N built here (D2 power, D4 channels, the mode's
    deltas on the neutron and precursor rows), at random states and a
    combined absorption-plus-fission mode; J_N against N's exact central
    difference (N is bilinear)."""
    c = _ctx(cfg)
    aug = td.augmented_system(c.tds)
    rng = np.random.default_rng(20261029)
    jac = td._JacobianPattern(aug, c.tds)
    for trial in range(3):
        z = np.concatenate([rng.normal(scale=1e-2, size=c.N), rng.normal(scale=3.0, size=2*c.nT)])
        dsa = rng.normal(scale=1e-4, size=(c.G, c.n))
        dnu = rng.normal(scale=1e-4, size=(c.G, c.n))
        mine = c.N_of(z, dsa, dnu)
        got = td._bilinear(aug, c.tds, z, dsa, dnu, np.empty(c.NZ))
        assert _relmax(got, mine) <= 1e-13
        assert _relmax(jac.bilinear(z, dsa, dnu, np.empty(c.NZ)), mine) <= 1e-13
        J = jac.matrix(z, dsa, dnu).toarray()
        Jm = c.J_of(z, dsa, dnu)
        assert np.abs(J - Jm).max() <= 1e-12*np.abs(Jm).max()


# ===========================================================================
# an independent Crank-Nicolson stepper against integrate (test author)
# ===========================================================================
STEP_DT = 0.25            # tau_L/dt = 32 (tN), 8 (tZ); the inlet law grid of IT-2
STEP_COUNT = 160
STEP_TOL = 1e-8           # measured <= 1.9e-10 (owl, SkylakeX)


def _step_modes(system) -> tuple:
    if FULL:
        return _mode_names(system)
    return ('F_uniform', 'T_inlet') if system.kind == 'flowing' else ('F_uniform', 'A_window')


def _compare_steps(c: Ctx, run, zs, dets, what):
    """Every window sample (steps 1..K) of every detector and of theta."""
    ym = np.array([c.detect(dets, z[:c.G*c.n].reshape(c.G, c.n)) for z in zs[1:]])
    assert run['y'].shape == ym.shape
    for j, d in enumerate(dets):
        e = _relmax(run['y'][:, j], ym[:, j])
        assert e <= STEP_TOL, f'{what} detector {d.name}: {e:.3e}'
    th = zs[1:, c.N:]
    for part, sl in (('salt', slice(0, c.nT)), ('graphite', slice(c.nT, 2*c.nT))):
        e = _relmax(run['theta'][:, sl], th[:, sl])
        assert e <= STEP_TOL, f'{what} {part} temperatures: {e:.3e}'
    e = _relmax(run['T_outlet'], th[:, c.nT - 1])
    assert e <= STEP_TOL, f'{what} T_outlet: {e:.3e}'


@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_step_identity_linear(cfg):
    """Test author: integrate(linear=True) with the model against the
    Crank-Nicolson stepping written here (A_a and L_a(0) as in D-FB, M_a,
    the delayed loop from the stored states, f(t) = A Re(rhs e^{i omega t})),
    160 steps of 0.25 s at 1 rad/s, every window sample of every detector
    and of the temperatures within 1e-8 of its maximum."""
    c = _ctx(cfg)
    dets = _detectors(c.system)
    for name in _step_modes(c.system):
        mode = _mode(name, c.G)
        run = td.integrate(c.tds, mode, td.Sinusoid(1.0, 1.0), dt=STEP_DT,
                           t_end=STEP_COUNT*STEP_DT, linear=True, detectors=dets,
                           window=(STEP_DT, STEP_COUNT*STEP_DT))
        zs = _step_ind(c, mode, omega=1.0, amp=1.0, dt=STEP_DT, steps=STEP_COUNT, linear=True)
        _compare_steps(c, run, zs, dets, f'{cid(cfg)} {name} linear')


_NL_STEP_CASES = (
    (('tZ', 'cells', 0.5), 'A_uniform'), (('tZ', 'cells', 0.5), 'T_inlet'),
    (('tN_2g', 1, 0.5), 'F_uniform'), (('t0', 'cells', 0.5), 'A_advected'),
    (('tS', 1, 0.0), 'F_uniform'), (('tO', 'cells', 0.0), 'A_window'),
)


@pytest.mark.parametrize('cfg,name', _NL_STEP_CASES, ids=lambda v: v if isinstance(v, str) else cid(v))
def test_step_identity_nonlinear(cfg, name):
    """Test author: integrate(linear=False) (chord-Newton, D8) against the
    Crank-Nicolson stepping written here with N(z, t) of D8 solved by full
    Newton to roundoff, 96 steps of 0.25 s at 1 rad/s, the amplitude set for
    an own-detector response near 0.3 (the linear run's maximum); every
    sample within 1e-8 of its maximum; NW-1 on the run."""
    c = _ctx(cfg)
    dets = _detectors(c.system)
    mode = _mode(name, c.G)
    steps = 96
    lin = _step_ind(c, mode, omega=1.0, amp=1.0, dt=STEP_DT, steps=steps, linear=True)
    own = np.abs(np.array([c.detect(dets, z[:c.G*c.n].reshape(c.G, c.n))
                           for z in lin[1:]])[:, c.G:]).max()
    amp = 0.3/own
    run = td.integrate(c.tds, mode, td.Sinusoid(1.0, amp), dt=STEP_DT, t_end=steps*STEP_DT,
                       linear=False, detectors=dets, window=(STEP_DT, steps*STEP_DT))
    zs = _step_ind(c, mode, omega=1.0, amp=amp, dt=STEP_DT, steps=steps, linear=False)
    _compare_steps(c, run, zs, dets, f'{cid(cfg)} {name} nonlinear')
    ch = run['record']['feedback']['chord']
    assert 1 <= ch['iterations_max'] <= 30 and ch['iterations_total'] >= steps


@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('cfg', (('tZ', 'cells', 0.5), ('tN_1g', 1, 0.5)), ids=cid)
def test_step_identity_history(cfg, linear):
    """Test author: the history hook on a delayed loop with the model, (C +
    1,) values for t <= 0 (the precursor outlet, then the outlet salt
    temperature), drives the run with no forcing; integrate against the
    stepping written here, which reads the same history for both loops."""
    c = _ctx(cfg)
    dets = _detectors(c.system)
    mode = _mode('A_uniform', c.G)

    def history(t):
        return np.array([2e-4*math.cos(0.3*t)]*c.C + [1.5 + 0.8*math.sin(0.2*t + 0.1)])

    steps = 80
    run = td.integrate(c.tds, mode, td.Sinusoid(1.0, 0.0), dt=STEP_DT, t_end=steps*STEP_DT,
                       linear=linear, detectors=dets, window=(STEP_DT, steps*STEP_DT),
                       history=history)
    zs = _step_ind(c, mode, omega=1.0, amp=0.0, dt=STEP_DT, steps=steps, linear=linear,
                   history=history)
    assert np.abs(zs[1:, c.N:]).max() > 0.1
    _compare_steps(c, run, zs, dets, f'{cid(cfg)} history')


@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('cfg,name', ((('tZ', 1, 0.5), 'F_uniform'),
                                      (('t0', 1, 0.5), 'T_inlet')),
                         ids=lambda v: v if isinstance(v, str) else cid(v))
def test_step_identity_backward_euler(cfg, name, linear):
    """Test author: scheme='be' (the control) with the model against the
    backward-Euler stepping written here (both loops at the new step,
    f_{k+1} only), 64 steps of 0.25 s at 1 rad/s, within 1e-8."""
    c = _ctx(cfg)
    dets = _detectors(c.system)
    mode = _mode(name, c.G)
    steps = 64
    amp = 1.0 if linear else (0.2 if name == 'T_inlet' else 1e-3)
    run = td.integrate(c.tds, mode, td.Sinusoid(1.0, amp), dt=STEP_DT, t_end=steps*STEP_DT,
                       scheme='be', linear=linear, detectors=dets,
                       window=(STEP_DT, steps*STEP_DT))
    zs = _step_ind(c, mode, omega=1.0, amp=amp, dt=STEP_DT, steps=steps, linear=linear,
                   scheme='be')
    _compare_steps(c, run, zs, dets, f'{cid(cfg)} {name} be')


# ===========================================================================
# discrete_kernel with the model (test author)
# ===========================================================================
@pytest.mark.parametrize('cfg', CARD_CONFIGS + T0_CONFIGS, ids=cid)
def test_discrete_kernel_matches_independent(cfg):
    """Test author: discrete_kernel(..., feedback) equals the K_disc built
    here (both loops at the true omega, the rest at omega') for every mode,
    detector and the outlet salt temperature, at {0.01, 0.1, 1, 10} rad/s,
    the D7 step of N = 256: <= 1e-9 of the largest |K| per mode."""
    c = _ctx(cfg)
    dets = _detectors(c.system)
    for name in _mode_names(c.system):
        mode = _mode(name, c.G)
        for omega in I_OMEGAS:
            dt = td.step_size(c.tds, omega, 256)
            K, KT, th = _k_disc(cfg, name, omega, dt)
            got = td.discrete_kernel(c.tds, mode, dets, omega, dt)
            assert abs(got['omega_warped'] - (2.0/dt)*math.tan(omega*dt/2.0)) \
                <= 1e-15*got['omega_warped']
            e = _relmax(got['K'], K)
            assert e <= 1e-9, f'{name} {omega}: K {e:.3e}'
            assert abs(got['K_T_outlet'] - KT) <= 1e-9*abs(KT), f'{name} {omega}: T_out'
            assert _relmax(got['theta'], th) <= 1e-9


# ===========================================================================
# I-FB and L-FB
# ===========================================================================
def _ifb_units() -> list:
    out = []
    for cfg in CARD_CONFIGS:
        for name in _mode_names(_system(cfg[0])):
            for omega in I_OMEGAS:
                out.append((cfg, name, omega))
    return out


# The default leg's I-FB/L-FB pairs (owl's times, the card's 180 s): the
# low frequencies where the at-power settle is short, chosen so that every
# mutant of the matrix that a run can see is seen by one of them.
_DEFAULT_IFB = {
    (('tZ', 'cells', 0.5), 'T_inlet', 0.1),
    (('tZ', 'cells', 0.5), 'F_uniform', 0.1),
    (('tN_2g', 1, 0.5), 'A_uniform', 0.01),
    (('tS', 1, 0.0), 'F_uniform', 0.1),
}
_DEFAULT_ORDER = {(('tZ', 'cells', 0.5), 'F_uniform', 0.1)}


def _stop1(cfg, name, omega) -> bool:
    """Owner ruling STOP-1: the inlet-mode pairs on nodes='cells' at 1 rad/s
    are judged at N = 512."""
    return name == 'T_inlet' and cfg[1] == 'cells' and omega == 1.0


def _outlet_2n(cfg, omega) -> bool:
    """Owner ruling of 2026-10-30 on the outlet temperature's L-FB value
    (judged at 2N like STOP-1): every nodes='cells' pair at 1 and 10 rad/s,
    every mode, is judged at N = 512 (bound 2e-4 and the order rule kept;
    the set fixed from the cause, the Crank-Nicolson warp of the salt
    transit, omega tau_c (omega dt)^2/12, not from the failures)."""
    return cfg[1] == 'cells' and omega in (1.0, 10.0)


@functools.lru_cache(maxsize=None)
def _gain_run(cfg, name, omega, N):
    c = _ctx(cfg)
    g = td.gain(c.tds, _mode(name, c.G), _detectors(c.system), omega, 1.0, N=N, linear=True)
    return dict(K=np.asarray(g['K']), KT=complex(g['K_T_outlet']), t=np.asarray(g['t']),
                y=np.asarray(g['y']), Tout=np.asarray(g['T_outlet']), dt=float(g['dt']),
                alt=np.asarray(g['alternating']), t_s=float(g['t_s']),
                window=tuple(g['window']), steps=int(g['steps']))


def _floor(cfg, name):
    """Per detector (and T_outlet) max |K_disc| over the four frequencies
    at N = 256 (I-FB's floor)."""
    c = _ctx(cfg)
    acc, accT = None, 0.0
    for w in I_OMEGAS:
        K, KT, _ = _k_disc(cfg, name, w, td.step_size(c.tds, w, 256))
        acc = np.abs(K) if acc is None else np.maximum(acc, np.abs(K))
        accT = max(accT, abs(KT))
    return acc, accT


@pytest.mark.parametrize('unit', _ifb_units(),
                         ids=lambda u: f'{cid(u[0])}-{u[1]}-{u[2]:g}')
def test_ifb_lfb(unit, note):
    """I-FB and L-FB on one (configuration, mode, frequency): the linearized
    gain (amplitude 1, cos start, the D7/D8 rule with the (-1)^k column)
    of every P1 detector and of the outlet salt temperature (the test
    author's addition) against K_disc (<= 1e-6 per pair, pairs below 1e-9
    of their maximum over the four frequencies reported) and, for the
    detectors and the outlet temperature, against feedback.kernel at the
    true omega (<= 2e-4; STOP-1's pairs at N = 512, and the outlet
    temperature at N = 512 on every nodes='cells' pair at 1 and 10 rad/s,
    the owner's ruling of 2026-10-30); the order rule on the N = 256/512 pair where e_512
    >= 10 e_I, 2^p in [3.5, 4.5] with p = log(e_256/e_512)/log(dt_256/
    dt_512) (STOP-2), the outlet temperature included. The solver's gain
    K, K_T_outlet and (-1)^k coefficient equal the fit written here
    (1e-10)."""
    cfg, name, omega = unit
    if not FULL and unit not in _DEFAULT_IFB:
        pytest.skip('opt-in: MSRNOISE_FB_FULL=1 (default-leg budget)')
    c = _ctx(cfg)
    fails = []
    r = _gain_run(cfg, name, omega, 256)
    # the fit, written here, and the solver's
    K_fit, alt = _fit(r['t'], r['y'], omega, 1.0, r['dt'])
    KT_fit, _ = _fit(r['t'], r['Tout'], omega, 1.0, r['dt'])
    tie = max(_relmax(r['K'], K_fit), abs(r['KT'] - KT_fit[0])/abs(KT_fit[0]),
              float(np.abs(r['alt'] - alt).max()/np.abs(K_fit).max()))
    note('fit_tie', f'{tie:.3e} (|(-1)^k| {float(np.abs(alt).max()/np.abs(K_fit).max()):.3e})')
    if not tie <= 1e-10:
        fails.append(f'fit tie {tie:.3e}')
    assert abs(r['t_s'] - _settle_ref(c.system, omega)) <= 1e-12*r['t_s']
    # I-FB
    Kd, KTd, _ = _k_disc(cfg, name, omega, r['dt'])
    fl, flT = _floor(cfg, name)
    judged = np.abs(Kd) >= FLOOR_I*fl
    eI = _pairwise(K_fit, Kd)
    eIT = abs(KT_fit[0] - KTd)/abs(KTd) if abs(KTd) >= FLOOR_I*flT else math.nan
    eI_j = float(np.max(eI[judged])) if judged.any() else math.nan
    note('I-FB', f'{eI_j:.3e} (T_out {eIT:.3e}; reported {np.sum(~judged)} pairs)')
    if judged.any() and not eI_j <= TOL_I:
        fails.append(f'I-FB {eI_j:.3e}')
    if not (math.isnan(eIT) or eIT <= TOL_I):
        fails.append(f'I-FB T_outlet {eIT:.3e}')
    # L-FB
    Kc, KTc = _k_cl(cfg, name, omega)
    e256 = _pairwise(K_fit, Kc)
    eT256 = abs(KT_fit[0] - KTc)/abs(KTc)
    need512 = (FULL or unit in _DEFAULT_ORDER or _stop1(cfg, name, omega)
               or _outlet_2n(cfg, omega))
    if need512:
        r2 = _gain_run(cfg, name, omega, 512)
        K2, _ = _fit(r2['t'], r2['y'], omega, 1.0, r2['dt'])
        KT2, _ = _fit(r2['t'], r2['Tout'], omega, 1.0, r2['dt'])
        e512 = _pairwise(K2, Kc)
        eT512 = abs(KT2[0] - KTc)/abs(KTc)
    eL = e512 if _stop1(cfg, name, omega) else e256
    nT_judged = 512 if _outlet_2n(cfg, omega) else 256
    eLT = eT512 if nT_judged == 512 else eT256
    note('L-FB', f'{eL.max():.3e} (N = {512 if _stop1(cfg, name, omega) else 256}; '
                 f'N=256 {e256.max():.3e}); T_out {eLT:.3e} (N = {nT_judged}; '
                 f'N=256 {eT256:.3e})')
    if not eL.max() <= TOL_L:
        fails.append(f'L-FB {eL.max():.3e} at {np.argmax(eL)}')
    if not eLT <= TOL_L:
        fails.append(f'L-FB T_outlet {eLT:.3e} (N = {nT_judged})')
    # order (STOP-2)
    if need512:
        lr = math.log(r['dt']/r2['dt'])
        rows = [(e256[j], e512[j], eI[j]) for j in range(len(Kd))] + [(eT256, eT512, eIT)]
        notes = []
        for a, b, ei in rows:
            if math.isnan(ei) or not b >= 10*ei:
                notes.append('below resolution')
                continue
            ratio = 2.0**(math.log(a/b)/lr)
            notes.append(f'{ratio:.4f}')
            if not ORDER_BAND[0] <= ratio <= ORDER_BAND[1]:
                fails.append(f'L-FB order 2^p = {ratio:.4f}')
        note('L-FB order', ', '.join(notes))
    assert not fails, f'{cid(cfg)} {name} {omega}: ' + '; '.join(fails)


# ===========================================================================
# N-FB: tS at power against the 0-D system of D11 (nonlinear)
# ===========================================================================
NFB_CFG = ('tS', 1, 0.0)
NFB_AMPS = (0.32, 0.08, 0.02, 0.005)
NFB_OMEGAS = (0.1, 1.0, 10.0)
_DEFAULT_NFB = {('F_uniform', 0.32, 0.1), ('A_uniform', 0.32, 0.1)}


def _own():
    return ns.Detector('own_uniform', kind='uniform', groups=0, normalization='own')


def _ode_tS(kind, omega, amp, t_eval):
    """D11's 0-D system of the stagnant uniform 1-G slab with D2's bilinear
    power and D4's bilinear production channels, in scaled variables y =
    (p, c lambda/beta, T/dT_core, Gamma/dT_core), dT_core = P0/K_s:

        Lambda p' = -beta p - a (1 + p) + (1 - beta) f (1 + p) + lambda c
        c'        = beta (p + f + f p) - lambda c
        M_f T'    = gamma P0 (p + f + f p) - (K_s + hA) T + hA Gamma
        M_g G'    = (1 - gamma) P0 (p + f + f p) + hA (T - Gamma)

    f = f_m + alpha_s T + alpha_g Gamma, a = a_m (sigma_a/nu_sigma_f = 1 on
    the critical slab); a_m or f_m = amp cos(omega t). DOP853, rtol 1e-12,
    atol 1e-14 per scaled component. Returns p at t_eval."""
    s = _system('tS')
    med = s.medium
    v, nusf, sa = float(med['v']), float(med['nu_sigma_f']), float(med['sigma_a'])
    assert sa == nusf
    beta, lam = float(s.precursors[0]['beta']), float(s.precursors[0]['lambda'])
    Lam = 1.0/(v*nusf)
    dTc = P0/KS_STAGNANT
    kf = 1.0 if kind == 'fission' else 0.0
    ka = 1.0 - kf

    def rhs(t, y):
        p, cs, Ts, Gs = y
        T, Gm = Ts*dTc, Gs*dTc
        x = amp*math.cos(omega*t)
        a = ka*x
        f = kf*x + ALPHA_S*T + ALPHA_G*Gm
        dP = p + f + f*p
        dp = (-beta*p - a*(1.0 + p) + (1.0 - beta)*f*(1.0 + p) + beta*cs)/Lam
        dc = lam*dP - lam*cs
        dT = (GAMMA*P0*dP - (KS_STAGNANT + HA)*T + HA*Gm)/MF_STAGNANT/dTc
        dG = ((1.0 - GAMMA)*P0*dP + HA*(T - Gm))/MG/dTc
        return (dp, dc, dT, dG)

    t_eval = np.asarray(t_eval, dtype=float)
    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), np.zeros(4), method='DOP853',
                    rtol=1e-12, atol=1e-14, t_eval=t_eval)
    assert sol.success, sol.message
    return sol.y[0]


@functools.lru_cache(maxsize=None)
def _nfb_amplitude(kind, omega):
    """|K_ns|: zero-power noise_sim.kernel of the base on the own detector."""
    s = _system('tS')
    mode = _mode('F_uniform' if kind == 'fission' else 'A_uniform', 1)
    K = ns.kernel(s, [mode], [_own()], np.array([omega]))['K'][0, 0, 0]
    return abs(complex(K))


@functools.lru_cache(maxsize=None)
def _nfb_run(kind, a, omega, N, nodes=1):
    cfg = ('tS', nodes, 0.0)
    c = _ctx(cfg)
    A = a/_nfb_amplitude(kind, omega)
    mode = _mode('F_uniform' if kind == 'fission' else 'A_uniform', 1)
    g = td.gain(c.tds, mode, [_own()], omega, A, N=N, linear=False, _step_residuals=True)
    return dict(A=A, t=np.asarray(g['t']), y=np.asarray(g['y'])[:, 0], dt=float(g['dt']),
                K=complex(g['K'][0]), chord=g['record']['feedback']['chord'],
                steps=int(g['steps']), sr=g['step_residuals'])


def _rcfb(sr, chord, steps, what):
    """RC-FB on one run: s_next <= 1e-10 at every step (D8's floor, the
    largest increment D8 accepts); the hook's iteration counts agree with
    the chord record. Returns (max s_next, failures)."""
    fails = []
    s_next = np.asarray(sr['s_next'])
    it = np.asarray(sr['iterations'])
    if s_next.shape != (steps,) or it.shape != (steps,) or it.dtype != np.int64:
        fails.append(f'{what}: step_residuals shapes {s_next.shape}, {it.shape}, {it.dtype}')
        return math.nan, fails
    worst = float(s_next.max())
    if not worst <= 1e-10:
        fails.append(f'{what}: RC-FB s_next {worst:.3e} > 1e-10 at '
                     f'{int(np.sum(s_next > 1e-10))} of {steps} steps')
    if not (int(it.max()) == chord['iterations_max'] and int(it.sum()) == chord['iterations_total']
            and int(np.argmax(it)) + 1 == chord['iterations_max_step']):
        fails.append(f'{what}: hook iterations disagree with the chord record')
    if not np.all(np.asarray(sr['s_last']) <= 1e-10):
        fails.append(f'{what}: an accepted increment above 1e-10')
    return worst, fails


def _nfb_units():
    return [(k, a, w) for k in ('fission', 'absorption') for a in NFB_AMPS for w in NFB_OMEGAS]


@pytest.mark.parametrize('unit', _nfb_units(), ids=lambda u: f'{u[0]}-{u[1]:g}-{u[2]:g}')
def test_nfb_nonlinear_against_ode(unit, note):
    """N-FB: G_TD of the nonlinear run (N = 256, cos start, the D7/D8 rule
    with the (-1)^k column; A = a/|K_ns|) against G_ODE of the 0-D system on
    the same sample times and fit: <= 2e-4; the window means |m_TD - m_ODE|
    <= 2e-4 max(|m_ODE|, 1e-3 a); the order rule (N = 512) where the N = 512
    difference is >= 1e-8; NW-1 on both runs. The card's stop (a <= 0.08
    diverged, |dy/y0| > 1, or not settled, delta > 1e-3 with P4's delta) is
    asserted with its own message. RC-FB (owner, OQ-29) on every step of
    every run, the hook on: s_next <= 1e-10. Default leg: absorption and
    fission at a = 0.32, 0.1 rad/s (N = 256)."""
    kind, a, omega = unit
    key = ('F_uniform' if kind == 'fission' else 'A_uniform', a, omega)
    if not FULL and key not in _DEFAULT_NFB:
        pytest.skip('opt-in: MSRNOISE_FB_FULL=1 (default-leg budget)')
    fails = []
    r = _nfb_run(kind, a, omega, 256)
    p = _ode_tS(kind, omega, r['A'], r['t'])
    G_td = _fit(r['t'], r['y'], omega, r['A'], r['dt'])[0][0]
    G_ode = _fit(r['t'], p, omega, r['A'], r['dt'])[0][0]
    d256 = abs(G_td - G_ode)/abs(G_ode)
    assert abs(r['K'] - G_td) <= 1e-10*abs(G_td)
    m_td, m_ode = float(np.mean(r['y'])), float(np.mean(p))
    dm, bound = abs(m_td - m_ode), TOL_N*max(abs(m_ode), 1e-3*a)
    c = _ctx(NFB_CFG)
    K_cl = fbm.kernel(c.system, c.tds.feedback, [_mode(key[0], 1)], [_own()],
                      np.array([omega]))['K'][0, 0, 0]
    note('N-FB', f'd256 {d256:.3e} mean {m_ode:.4e} |dm| {dm:.3e} bound {bound:.3e} '
                    f'chord max {r["chord"]["iterations_max"]} a_cl {r["A"]*abs(K_cl):.4e}')
    if not d256 <= TOL_N:
        fails.append(f'gain {d256:.3e}')
    if not dm <= bound:
        fails.append(f'window mean {dm:.3e} > {bound:.3e}')
    if not 1 <= r['chord']['iterations_max'] <= 30:
        fails.append(f"NW-1 {r['chord']['iterations_max']}")
    rc, f_rc = _rcfb(r['sr'], r['chord'], r['steps'], 'N = 256')
    fails += f_rc
    note('RC-FB', f'max s_next {rc:.3e} (N = 256)')
    half = r['y'].size//2
    m1, m2 = float(np.mean(r['y'][:half])), float(np.mean(r['y'][half:]))
    delta = abs(m2 - m1)/max(abs(m1), abs(m2), 1e-3*a)
    diverged = bool(np.abs(r['y']).max() > 1.0)
    note('settle', f'delta {delta:.3e} diverged {diverged}')
    if a <= 0.08:
        assert not diverged and delta <= 1e-3, \
            f'stop for the owner (card N-FB): diverged {diverged}, delta {delta:.3e}'
    if FULL:
        r2 = _nfb_run(kind, a, omega, 512)
        p2 = _ode_tS(kind, omega, r2['A'], r2['t'])
        G2 = _fit(r2['t'], r2['y'], omega, r2['A'], r2['dt'])[0][0]
        G2o = _fit(r2['t'], p2, omega, r2['A'], r2['dt'])[0][0]
        d512 = abs(G2 - G2o)/abs(G2o)
        if not 1 <= r2['chord']['iterations_max'] <= 30:
            fails.append(f"NW-1 N=512 {r2['chord']['iterations_max']}")
        rc2, f_rc2 = _rcfb(r2['sr'], r2['chord'], r2['steps'], 'N = 512')
        fails += f_rc2
        note('RC-FB N=512', f'max s_next {rc2:.3e}')
        if d512 >= 1e-8:
            ratio = d256/d512
            note('N-FB order', f'{ratio:.4f} (d512 {d512:.3e})')
            if not ORDER_BAND[0] <= ratio <= ORDER_BAND[1]:
                fails.append(f'order {ratio:.4f}')
        else:
            note('N-FB order', f'below resolution (d512 {d512:.3e})')
    assert not fails, f'N-FB {unit}: ' + '; '.join(fails)


# ===========================================================================
# NW-1: the chord record counted independently; D8's convergence rule
# ===========================================================================
class _CountLU:
    """A SuperLU factor whose solves are counted, with the scaled increment
    s_j of D8 of each solve recorded (d = -solve(R): s_j = max(|d_dx|_inf/
    x0_inf, |d_theta|_inf/theta_scale)); for the rule test an alternating
    offset is added to every solve (a forced roundoff floor)."""

    def __init__(self, lu, log, s_log, scales, offset=None):
        self.lu, self.log, self.s_log, self.offset, self.k = lu, log, s_log, offset, 0
        self.scales = scales

    def solve(self, b, *args, **kw):
        self.log[-1] += 1
        x = self.lu.solve(b, *args, **kw)
        if self.offset is not None:
            x = x + (1.0 if self.k % 2 == 0 else -1.0)*self.offset
            self.k += 1
        if self.scales is not None:
            n, x0, th = self.scales
            self.s_log[-1].append(max(float(np.abs(x[:n]).max())/x0,
                                      float(np.abs(x[n:]).max())/th))
        return x


def _patch_splu(monkeypatch, offset=None, scales=None):
    log, s_log = [], []

    def counting(a, *args, **kw):
        log.append(0)
        s_log.append([])
        return _CountLU(splu(a, *args, **kw), log, s_log, scales, offset)

    monkeypatch.setattr(td, 'splu', counting)
    return log, s_log


def _d8_rule_count(seq):
    """The 1-based iteration at which D8's rule stops (s_j <= 1e-12, or
    s_j <= 1e-10 and s_j > s_{j-1}/2), or None within 30."""
    prev = math.inf
    for j, s in enumerate(seq[:30], start=1):
        if s <= 1e-12 or (s <= 1e-10 and s > 0.5*prev):
            return j
        prev = s
    return None


def test_nw1_chord_record_counts(monkeypatch):
    """NW-1: every nonlinear step converges within 30 chord iterations and
    the record holds the largest count, its step and the total, counted
    here by wrapping the solver's factorizations (one per step, one solve
    per chord increment). Test author: every step stops exactly where D8's
    rule, applied here to the scaled increments of its solves, stops."""
    cfg = ('tZ', 'cells', 0.5)
    c = _ctx(cfg)
    mode = _mode('F_uniform', 1)
    steps = 120
    aug = td.augmented_system(c.tds)
    log, s_log = _patch_splu(monkeypatch, scales=(c.N, aug.x0_inf, aug.theta_scale))
    run = td.integrate(c.tds, mode, td.Sinusoid(1.0, 1.0e-3), dt=STEP_DT,
                       t_end=steps*STEP_DT, linear=False, detectors=_detectors(c.system),
                       window=(STEP_DT, steps*STEP_DT))
    ch = run['record']['feedback']['chord']
    assert len(log) == steps
    assert max(log) <= 30 and min(log) >= 1
    assert ch['iterations_max'] == max(log)
    assert ch['iterations_total'] == sum(log)
    assert ch['iterations_max_step'] == 1 + log.index(max(log))
    assert ch['limit'] == 30 and ch['steps'] == steps
    assert [_d8_rule_count(q) for q in s_log] == log


def test_chord_rule_roundoff_floor(monkeypatch):
    """Test author (D8's convergence rule): with an alternating offset of
    1.5e-11 dT_core added to the temperature rows of every chord solve, the
    scaled increments settle at about 3e-11, inside (1e-12, 1e-10]; D8
    accepts that floor (s_j <= 1e-10 and s_j > s_{j-1}/2), so the run
    completes, its detector outputs within 1e-8 of the run without the
    offset; every step stops exactly where D8's rule, applied here to the
    recorded increments, stops (on its floor clause). An offset of 1e-9
    dT_core (a floor above 1e-10) never converges: the ValueError of D8
    names the step, the time and the last increment (R-TD)."""
    cfg = ('tZ', 'cells', 0.5)
    c = _ctx(cfg)
    aug = td.augmented_system(c.tds)
    mode = _mode('F_uniform', 1)
    dets = _detectors(c.system)
    steps = 40
    kw = dict(dt=STEP_DT, t_end=steps*STEP_DT, linear=False, detectors=dets,
              window=(STEP_DT, steps*STEP_DT))
    clean = td.integrate(c.tds, mode, td.Sinusoid(1.0, 1.0e-3), **kw)
    scale = np.concatenate([np.zeros(c.N), np.full(2*c.nT, aug.theta_scale)])
    scales = (c.N, aug.x0_inf, aug.theta_scale)
    log, s_log = _patch_splu(monkeypatch, 1.5e-11*scale, scales)
    run = td.integrate(c.tds, mode, td.Sinusoid(1.0, 1.0e-3), **kw)
    assert len(log) == steps and 3 <= max(log) < 30
    assert [_d8_rule_count(q) for q in s_log] == log
    # every step stopped on the floor clause, s_j in (1e-12, 1e-10]
    assert all(1e-12 < q[-1] <= 1e-10 and q[-1] > 0.5*q[-2] for q in s_log)
    assert _relmax(run['y'], clean['y']) <= 1e-8
    _patch_splu(monkeypatch, 1e-9*scale)
    with pytest.raises(ValueError, match=r'did not converge at step 1 \(t = 0\.25 s\) within '
                                         r'30 iterations: last scaled increment'):
        td.integrate(c.tds, mode, td.Sinusoid(1.0, 1.0e-3), **kw)


# ===========================================================================
# R-TD refusals
# ===========================================================================
def test_rtd_refusals():
    """R-TD: a model the thermal setup refuses (sink conductance on a flowing
    system, none on a stagnant one, a node edge off the cell faces), a
    model at call time on a system built with another, settle with hA = 0,
    and tau_L/dt not an integer within 1e-12 on a delayed loop (accepted
    at 1e-13 off, refused at 1e-11 off), every one a ValueError."""
    sN, sS = _system('tN_1g'), _system('tS')
    th = _thermal_values(sN)

    def tm(**kw):
        base = dict(power_W=P0, salt_heat_capacity_J_per_K=th['Mf'],
                    graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                    salt_power_fraction=GAMMA)
        base.update(kw)
        return fbm.FeedbackModel(fbm.ThermalModel(**base),
                                 fbm.ProductionChannels(ALPHA_S, ALPHA_G))

    with pytest.raises(ValueError, match='sink_conductance'):
        td.from_noise_system(sN, base='fv_critical', feedback=tm(sink_conductance_W_per_K=1e5))
    with pytest.raises(ValueError, match='sink_conductance'):
        td.from_noise_system(sS, feedback=tm())
    with pytest.raises(ValueError, match='cell face'):
        td.from_noise_system(sN, feedback=tm(nodes=(0.0, 33.3, 100.0)))
    with pytest.raises(ValueError, match='feedback must be'):
        td.from_noise_system(sN, feedback='salt')
    c = _ctx(('tN_1g', 'cells', 0.5))
    other = _model(sN, 'cells', 0.5)
    mode = _mode('A_uniform', 1)
    with pytest.raises(ValueError, match='another feedback model'):
        td.integrate(c.tds, mode, td.Sinusoid(1.0, 1e-3), dt=0.25, t_end=1.0, feedback=other)
    with pytest.raises(ValueError, match='another feedback model'):
        td.gain(c.tds, mode, [], 1.0, 1.0, feedback=other)
    plain = td.from_noise_system(sN)
    with pytest.raises(ValueError, match='sink_conductance'):
        td.integrate(plain, mode, td.Sinusoid(1.0, 1e-3), dt=0.25, t_end=1.0,
                     feedback=tm(sink_conductance_W_per_K=1e5))
    with pytest.raises(ValueError, match='relaxation time'):
        td.settle_time(td.from_noise_system(sN, feedback=tm(conductance_W_per_K=0.0)), 1.0)
    for dt, ok in ((0.25*(1.0 + 1e-13), True), (0.25*(1.0 + 1e-11), False), (0.3, False)):
        for linear in (True, False):
            call = functools.partial(td.integrate, c.tds, mode, td.Sinusoid(1.0, 1e-4), dt=dt,
                                     t_end=2.0, linear=linear)
            if ok:
                assert call()['m'] == 32
            else:
                with pytest.raises(ValueError, match='tau/dt an integer'):
                    call()
        if not ok:
            with pytest.raises(ValueError, match='tau/dt an integer'):
                td.discrete_kernel(c.tds, mode, [], 1.0, dt)


def test_rtd_nonconverging_physical_step():
    """R-TD: a physical non-converging step: a 2 % relative absorption on tZ
    (nodes='cells', r_T = 0.5) drives the own response past 600 % at 1
    rad/s, and with dt = 0.25 s the chord iteration of step 8 has not
    converged after 30 increments (last scaled increment about 6e-6, four
    decades above D8's 1e-10): the ValueError of D8."""
    c = _ctx(('tZ', 'cells', 0.5))
    with pytest.raises(ValueError, match=r'did not converge at step \d+ \(t = [0-9.]+ s\) within '
                                         r'30 iterations: last scaled increment'):
        td.integrate(c.tds, _mode('A_uniform', 1), td.Sinusoid(1.0, 0.02), dt=STEP_DT,
                     t_end=10.0, linear=False)


# ===========================================================================
# Z-TD zero limit, bitwise
# ===========================================================================
def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


_RUN_KEYS = ('t', 'y', 't_all', 'dx_all', 'y_all', 'y0', 'm', 'dt', 'steps')
_GAIN_KEYS = ('K', 'c', 'residual_rms', 'settle_indicator', 'dt', 'm', 't_s', 'window',
              'steps', 't', 'y')


def _assert_bitwise(got, ref, keys, what):
    bad = [k for k in keys if not _same(got[k], ref[k])]
    assert not bad, f'{what}: not bitwise equal: {bad}'


@pytest.fixture(scope='session')
def landed(tmp_path_factory):
    """msrnoise.time_domain as landed (064ef4c), read from git and imported
    beside the current package (its relative imports resolve to the current
    msrnoise modules, which P3 leaves unchanged apart from the feedback
    helper). Skipped when the commit is not in the repository (a shallow
    checkout)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    root = os.environ.get('MSRNOISE_FB_GIT_ROOT', str(ROOT))
    try:
        p = subprocess.run(['git', '-C', root, 'show', f'{LANDED}:src/msrnoise/time_domain.py'],
                           env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git unavailable: {exc}')
    if p.returncode != 0:
        pytest.skip(f'{LANDED} is not in the repository (shallow checkout?)')
    path = tmp_path_factory.mktemp('landed')/'time_domain_landed.py'
    path.write_text(p.stdout)
    name = f'msrnoise._time_domain_landed_{LANDED}'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    assert not hasattr(mod, 'augmented_system')
    return mod


@pytest.fixture(scope='session')
def landed_feedback(tmp_path_factory):
    """msrnoise.feedback as landed (064ef4c), read from git (skipped without
    it)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    root = os.environ.get('MSRNOISE_FB_GIT_ROOT', str(ROOT))
    try:
        p = subprocess.run(['git', '-C', root, 'show', f'{LANDED}:src/msrnoise/feedback.py'],
                           env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git unavailable: {exc}')
    if p.returncode != 0:
        pytest.skip(f'{LANDED} is not in the repository (shallow checkout?)')
    path = tmp_path_factory.mktemp('landed_fb')/'feedback_landed.py'
    path.write_text(p.stdout)
    name = f'msrnoise._feedback_landed_{LANDED}'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('cfg', (('tZ', 'cells', 0.5), ('tN_2g', 1, 0.5), ('tS', 1, 0.0)),
                         ids=cid)
def test_feedback_kernel_unchanged(cfg, landed_feedback):
    """Test author (R-2 for the shared helper): feedback.kernel after P3's
    refactor of _thermal_matrix equals the landed module's bitwise (both
    routes, every mode, the inlet mode included, 0.01 to 10 rad/s), with the
    landed module's own model objects."""
    c = _ctx(cfg)
    lf = landed_feedback
    th = _thermal_values(c.system)
    model = lf.FeedbackModel(
        lf.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=th['Mf'],
                        graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                        salt_power_fraction=GAMMA, loop_return_fraction_T=cfg[2],
                        sink_conductance_W_per_K=th['Ks'], nodes=cfg[1]),
        lf.ProductionChannels(ALPHA_S, ALPHA_G))
    modes_new = [_mode(n, c.G) for n in _mode_names(c.system)]
    modes_old = [lf.inlet_temperature_mode('T_inlet') if isinstance(m, fbm.InletTemperatureMode)
                 else m for m in modes_new]
    dets = _detectors(c.system)
    w = np.array(I_OMEGAS)
    for route in ('augmented', 'loop'):
        new = fbm.kernel(c.system, c.tds.feedback, modes_new, dets, w, route=route)
        old = lf.kernel(c.system, model, modes_old, dets, w, route=route)
        for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                    'backward_error', 'thermal_backward_error'):
            assert _same(new[key], old[key]), f'{route} {key}'


P1_FIXTURES = ('tN_1g', 'tN_2g', 'tZ', 'tO', 't0', 'tS')


def _ztd_variants(system):
    """(label, td system, call keywords): feedback=None and the all-zero
    models (both node choices, r_T 0.5 on a loop)."""
    base = 'system'
    out = [('none', td.from_noise_system(system, base=base))]
    rT = 0.5 if (system.kind == 'flowing' and system.loop_time_s is not None) else 0.0
    for nodes in (1, 'cells'):
        out.append((f'zero-{nodes}', td.from_noise_system(
            system, base=base, feedback=_model(system, nodes, rT, 0.0, 0.0))))
    return out


@pytest.mark.parametrize('name', P1_FIXTURES)
def test_ztd_zero_model_bitwise(name):
    """Z-TD (no git): all-zero models (nodes 1 and 'cells') give integrate
    (linear and nonlinear, 120 steps at the D7 step of 1 rad/s),
    discrete_kernel, settle_time and step_size bitwise equal to
    feedback=None on the TASK-20261025-03 P1 fixtures, and gain (linear,
    0.1 rad/s, N = 16 for the budget: the landed settle rule, window and
    fit) on 'cells'. Test
    author: the zero run's temperatures and outputs, and discrete_kernel's
    temperatures, equal the forced augmented run's (the same discrete
    system, solved as one block) within 1e-8 of their maximum (measured
    <= 7.8e-11)."""
    system = _system(name)
    mode = _mode('A_uniform', system.G)
    dets = _detectors(system)
    variants = _ztd_variants(system)
    ref_td = variants[0][1]
    dt = td.step_size(ref_td, 1.0, 256)
    kw = dict(dt=dt, t_end=120*dt, detectors=dets, window=(dt, 120*dt))
    refs = {lin: td.integrate(ref_td, mode, td.Sinusoid(1.0, 1e-4), linear=lin, **kw)
            for lin in (True, False)}
    k_ref = td.discrete_kernel(ref_td, mode, dets, 1.0, dt)['K']
    for label, tdz in variants[1:]:
        for lin in (True, False):
            run = td.integrate(tdz, mode, td.Sinusoid(1.0, 1e-4), linear=lin, **kw)
            _assert_bitwise(run, refs[lin], _RUN_KEYS, f'{name} {label} linear={lin}')
            assert run['record']['feedback']['zero_short_circuit'] is True
            if label == 'zero-cells':
                forced = td.integrate(tdz, mode, td.Sinusoid(1.0, 1e-4), linear=lin,
                                      _force_augmented=True, **kw)
                assert _relmax(run['theta'], forced['theta']) <= 1e-8
                assert _relmax(run['y'], forced['y']) <= 1e-8
        dk = td.discrete_kernel(tdz, mode, dets, 1.0, dt)
        assert _same(dk['K'], k_ref)
        dkf = td.discrete_kernel(tdz, mode, dets, 1.0, dt, _force_augmented=True)
        assert _relmax(dk['theta'], dkf['theta']) <= 1e-8
        for w in (0.01, 1.0):
            assert td.settle_time(tdz, w) == td.settle_time(ref_td, w)
            assert td.step_size(tdz, w) == td.step_size(ref_td, w)
    tdz = variants[2][1]
    _assert_bitwise(td.gain(tdz, mode, dets, 0.1, 1.0, N=16, linear=True),
                    td.gain(ref_td, mode, dets, 0.1, 1.0, N=16, linear=True), _GAIN_KEYS,
                    f'{name} zero-cells gain')


@pytest.mark.parametrize('name', P1_FIXTURES)
def test_ztd_landed_bitwise(name, landed):
    """Z-TD: feedback=None and the all-zero models bitwise equal to the
    landed module (064ef4c) on the TASK-20261025-03 P1 fixtures: integrate
    (linear and nonlinear, 120 steps), discrete_kernel, settle_time,
    step_size and U-1's forcing for every variant; gain (0.1 rad/s, N = 16
    for the budget, linear, the fission mode) for feedback=None and
    'cells', and on base fv_critical (flowing fixtures) for feedback=None.
    The owl subset of TASK-20261025-03 (N = 256, the shipped cases) is
    test_ztd_owl_subset_bitwise (opt-in)."""
    system = _system(name)
    mode = _mode('A_uniform', system.G)
    fmode = _mode('F_uniform', system.G)
    dets = _detectors(system)
    old = landed.from_noise_system(system, base='system')
    dt = landed.step_size(old, 1.0, 256)
    kw = dict(dt=dt, t_end=120*dt, detectors=dets, window=(dt, 120*dt))
    refs = {lin: landed.integrate(old, mode, landed.Sinusoid(1.0, 1e-4), linear=lin, **kw)
            for lin in (True, False)}
    g_ref = landed.gain(old, fmode, dets, 0.1, 1.0, N=16, linear=True)
    k_ref = landed.discrete_kernel(old, mode, dets, 1.0, dt)['K']
    for label, tdn in _ztd_variants(system):
        for lin in (True, False):
            run = td.integrate(tdn, mode, td.Sinusoid(1.0, 1e-4), linear=lin, **kw)
            _assert_bitwise(run, refs[lin], _RUN_KEYS, f'{name} {label} linear={lin}')
        if label != 'zero-1':
            _assert_bitwise(td.gain(tdn, fmode, dets, 0.1, 1.0, N=16, linear=True), g_ref,
                            _GAIN_KEYS, f'{name} {label} gain')
        assert _same(td.discrete_kernel(tdn, mode, dets, 1.0, dt)['K'], k_ref)
        for w in (0.01, 0.1, 1.0, 10.0):
            assert td.settle_time(tdn, w) == landed.settle_time(old, w)
            assert td.step_size(tdn, w, 512) == landed.step_size(old, w, 512)
        for t in (0.0, 0.37, 2.5):
            f = td.forcing_at(tdn, mode, td.Sinusoid(1.0, 0.1), t)
            plan = landed._plan(old, mode, landed.Sinusoid(1.0, 0.1))[0]
            f_old = landed._deviation_forcing(old, *landed._plan_signals(plan, t, old.G, old.n))
            assert _same(f[:old.n_state], f_old)
    if system.kind == 'flowing':
        old_fv = landed.from_noise_system(system, base='fv_critical')
        new_fv = td.from_noise_system(system, base='fv_critical')
        assert new_fv.k_fv == old_fv.k_fv
        _assert_bitwise(td.gain(new_fv, mode, dets, 0.1, 1.0, N=16, linear=True),
                        landed.gain(old_fv, mode, dets, 0.1, 1.0, N=16, linear=True),
                        _GAIN_KEYS, f'{name} fv_critical gain')


# --- the TASK-20261025-03 owl subset on the shipped cases (opt-in) ----------
_OWL_SUBSET = (
    ('C2', 'A_uniform', 0.1, True, None), ('C2', 'A_uniform', 10.0, True, None),
    ('C3', 'A_fast', 1.0, True, None),
    ('C1', 'A_uniform', 1.0, False, 0), ('C1', 'A_uniform', 1.0, False, 4),
    ('C1', 'A_uniform', 1.0, False, 8),
    ('C2', 'A_uniform', 1.0, False, 0), ('C2', 'A_uniform', 1.0, False, 4),
    ('C2', 'A_uniform', 1.0, False, 8),
)
_CASE_FILES = {'C1': 't1_infinite_medium_1g', 'C2': 't1_flowing_slab_1g',
               'C3': 't1_flowing_slab_2g'}


@functools.lru_cache(maxsize=None)
def _case_system(case_id):
    from msrnoise import config
    return ns.system_from_case(config.load_case(ROOT/'configs'/'cases'/f'{_CASE_FILES[case_id]}.yaml'))


def _case_mode(case_id, slug):
    unit = '1/cm' if case_id == 'C1' else ns.RELATIVE
    return ns.absorption_mode(slug, ns.uniform(), 0, unit)


def _case_detectors(case_id, ladder):
    if case_id == 'C1':
        d = [ns.Detector('core', kind='uniform', normalization='absolute')]
        if ladder:
            d.append(ns.Detector('ref', kind='uniform', groups=0, normalization='own'))
        return d
    if case_id == 'C2':
        d = [ns.Detector('uniform', kind='uniform', normalization='absolute'),
             ns.Detector('upstream', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                         normalization='own'),
             ns.Detector('downstream', kind='window', x_lo_cm=75.0, x_hi_cm=100.0,
                         normalization='own')]
        if ladder:
            d.append(ns.Detector('ref', kind='uniform', groups=0, normalization='own'))
        return d
    return [ns.Detector('abs_g0', kind='uniform', groups=0, normalization='absolute'),
            ns.Detector('abs_g1', kind='uniform', groups=1, normalization='absolute'),
            ns.Detector('fast', kind='uniform', groups=0, normalization='own'),
            ns.Detector('thermal', kind='uniform', groups=1, normalization='own')]


@full_only
@pytest.mark.parametrize('spec', _OWL_SUBSET, ids=lambda s: f'{s[0]}-{s[1]}-{s[2]:g}-'
                         f"{'lin' if s[3] else 'k%d' % s[4]}")
def test_ztd_owl_subset_bitwise(spec, landed):
    """Z-TD on the TASK-20261025-03 owl subset (shipped cases): C2 A_uniform
    linear at 0.1 and 10 rad/s (bases system and fv_critical), C3 A_fast
    linear at 1 rad/s, C1 and C2 ladder k in {0, 4, 8} at 1 rad/s (A_k =
    0.32 2^-k/|K_ns,ref| of the base, C1 base system, C2 fv_critical):
    feedback=None and an all-zero model ('cells', r_T 0.5) bitwise equal to
    the landed module's gain."""
    case_id, slug, omega, linear, k = spec
    system = _case_system(case_id)
    mode = _case_mode(case_id, slug)
    dets = _case_detectors(case_id, ladder=not linear)
    bases = (('system', 'fv_critical') if linear and case_id != 'C1' else
             (('system',) if case_id == 'C1' else ('fv_critical',)))
    rT = 0.5 if system.kind == 'flowing' else 0.0
    for base in bases:
        old = landed.from_noise_system(system, base=base)
        if linear:
            amp = 1.0
        else:
            ref = next(d for d in dets if d.name == 'ref')
            K = ns.kernel(old.noise_system, [mode], [ref], np.array([omega]))['K'][0, 0, 0]
            amp = 0.32*2.0**(-k)/abs(complex(K))
        g_ref = landed.gain(old, mode, dets, omega, amp, N=256, linear=linear)
        for tdn in (td.from_noise_system(system, base=base),
                    td.from_noise_system(system, base=base,
                                         feedback=_model(system, 'cells', rT, 0.0, 0.0))):
            _assert_bitwise(td.gain(tdn, mode, dets, omega, amp, N=256, linear=linear), g_ref,
                            _GAIN_KEYS, f'{spec} {base}')


# ===========================================================================
# IT-1 the inlet law path
# ===========================================================================
IT_CONFIGS = (('tZ', 'cells', 0.5), ('tN_1g', 'cells', 0.5))


def _cos_law(omega, amp):
    def law(t):
        return amp*np.cos(omega*np.asarray(t, dtype=float))
    return law


@pytest.mark.parametrize('cfg', IT_CONFIGS, ids=cid)
def test_it1_forcing(cfg):
    """IT-1: the first salt row's forcing of the law a(t) = A cos(omega t)
    (A = 1 K, 1 rad/s) at 17 sample times equals Wc/(w_0 M_f) a(t) within
    1e-14 Wc/(w_0 M_f) A, Wc/(w_0 M_f) = u/dx_0 here ('cells'); nothing on
    any other row; equal to the Sinusoid path's forcing within the same."""
    c = _ctx(cfg)
    inlet = _mode('T_inlet', 1)
    omega, amp = 1.0, 1.0
    rate = c.flow0
    assert abs(rate - float(c.system.u)/float(c.dx[0])) <= 4*EPS*rate
    law = _cos_law(omega, amp)
    for j in range(17):
        t = j*(2.0*math.pi/omega)/16.0
        f = td.forcing_at(c.tds, inlet, law, t)
        fs = td.forcing_at(c.tds, inlet, td.Sinusoid(omega, amp), t)
        ref = rate*amp*math.cos(omega*t)
        assert abs(f[c.N] - ref) <= 1e-14*rate*amp
        assert np.all(np.delete(f, c.N) == 0)
        assert np.abs(f - fs).max() <= 1e-14*rate*amp


def _it1_compare(c, run_l, run_s, what):
    for j in range(run_s['y'].shape[1]):
        e = _relmax(run_l['y'][:, j], run_s['y'][:, j])
        assert e <= 1e-12, f'{what} detector {j}: {e:.3e}'
    e = _relmax(run_l['T_outlet'], run_s['T_outlet'])
    assert e <= 1e-12, f'{what} T_outlet: {e:.3e}'


@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('cfg', IT_CONFIGS, ids=cid)
def test_it1_law_path_short(cfg, linear):
    """IT-1, default leg: the law a(t) = A cos(omega t) against
    Sinusoid(omega, A, 'cos') (A = 1 K, 1 rad/s, the D7 step of N = 256),
    400 steps: every window sample of every P3 detector and of T_outlet
    within 1e-12 of its window maximum. The full rule (P3's settle and
    window) is test_it1_law_path_full (opt-in)."""
    c = _ctx(cfg)
    inlet = _mode('T_inlet', 1)
    dets = _detectors(c.system)
    dt = td.step_size(c.tds, 1.0, 256)
    kw = dict(dt=dt, t_end=400*dt, linear=linear, detectors=dets, window=(dt, 400*dt))
    run_s = td.integrate(c.tds, inlet, td.Sinusoid(1.0, 1.0), **kw)
    run_l = td.integrate(c.tds, inlet, _cos_law(1.0, 1.0), **kw)
    _it1_compare(c, run_l, run_s, f'{cid(cfg)} linear={linear}')


@full_only
@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('cfg', IT_CONFIGS, ids=cid)
def test_it1_law_path_full(cfg, linear):
    """IT-1 as the card states it: P3's step and settle rules (N = 256),
    the window [t_s, t_s + 10 T]; linear and nonlinear (NW-1)."""
    c = _ctx(cfg)
    inlet = _mode('T_inlet', 1)
    dets = _detectors(c.system)
    dt = td.step_size(c.tds, 1.0, 256)
    t_s = td.settle_time(c.tds, 1.0)
    t_end = t_s + 10.0*2.0*math.pi
    kw = dict(dt=dt, t_end=t_end, linear=linear, detectors=dets, window=(t_s, t_end))
    run_s = td.integrate(c.tds, inlet, td.Sinusoid(1.0, 1.0), **kw)
    run_l = td.integrate(c.tds, inlet, _cos_law(1.0, 1.0), **kw)
    _it1_compare(c, run_l, run_s, f'{cid(cfg)} linear={linear}')
    if not linear:
        assert run_l['record']['feedback']['chord']['iterations_max'] <= 30


def test_it1_sampled_law():
    """IT-1: sampled_law(x, fs)(k/fs) == x[k mod N] bitwise for every k in
    [-N, 2N] (N = 4096, fs = 4 Hz; the IT-2 record), as one vectorized call
    and as scalar calls; the same on non-dyadic grids (fs = 3 and 10 Hz,
    N = 7), where k/fs times fs is not always k, and at |t fs - k| = 5e-10
    on either side (rounding, not truncation); a scalar time gives a scalar."""
    N, fs = 4096, 4.0
    x = synthesis.synthesize_csd(np.full((511, 1, 1), 1.0e-2), fs, N, (1.0e-3, 0.5),
                                 20261029)['x'][0]
    law = td.sampled_law(x, fs)
    k = np.arange(-N, 2*N + 1)
    got = law(k/fs)
    assert got.shape == k.shape and _same(got, x[np.mod(k, N)])
    for kk in (-N, -1, 0, 1, N - 1, N, 2*N):
        v = law(kk/fs)
        assert np.ndim(v) == 0 and _same(v, x[kk % N])
    rec = np.array([0.5, -1.25, 2.0, 3.5, -0.75, 1.0, 4.25])
    for fsn in (3.0, 10.0):
        lw = td.sampled_law(rec, fsn)
        kk = np.arange(-7, 15)
        assert _same(lw(kk/fsn), rec[np.mod(kk, 7)])
        for off in (5e-10, -5e-10):
            assert _same(lw((kk + off)/fsn), rec[np.mod(kk, 7)])
    assert _same(td.sampled_law([1, 2, 3], 2.0)(np.array([0.5, 1.0])), np.array([2.0, 3.0]))


# ===========================================================================
# IT-2 the sampled-record identity
# ===========================================================================
IT2_N, IT2_FS, IT2_BAND, IT2_SEED, IT2_S = 4096, 4.0, (1.0e-3, 0.5), 20261029, 1.0e-2
IT2_CONFIGS = tuple(cfg for cfg in CARD_CONFIGS if cfg[0] != 'tS')
_DEFAULT_IT2 = {('tN_1g', 'cells', 0.5), ('tN_2g', 1, 0.0)}


@functools.lru_cache(maxsize=None)
def _it2_record():
    out = synthesis.synthesize_csd(np.full((511, 1, 1), IT2_S), IT2_FS, IT2_N, IT2_BAND,
                                   IT2_SEED)
    assert out['bins'][0] == 2 and out['bins'][-1] == 512 and out['bins'].size == 511
    return np.asarray(out['x'][0])


def _k_band(c: Ctx, dt):
    """K_disc,j (|B|, D + 1) at omega_j = 2 pi j fs/N, j = 2..512, for the
    inlet mode (rhs (0, Wc/(w_0 M_f) on the first salt row)): the P3
    detectors, then T_outlet; the block of D-FB, A_a + i omega' M_a +
    L_a(omega_j)."""
    dets = _detectors(c.system)
    bins = np.arange(2, 513)
    r = np.zeros(c.NZ, dtype=complex)
    r[c.N] = c.flow0
    A = sp.csc_matrix(c.A_a)
    Mm = sp.diags(c.Mdiag)
    out = np.empty((bins.size, len(dets) + 1), dtype=complex)
    for i, j in enumerate(bins):
        w = 2.0*math.pi*j*IT2_FS/IT2_N
        wp = (2.0/dt)*math.tan(w*dt/2.0)
        Z = (A + 1j*wp*Mm + c.L_aug(w)).tocsc()
        z = _solve_refined(Z, r)
        out[i, :-1] = c.detect(dets, z[:c.G*c.n].reshape(c.G, c.n))
        out[i, -1] = z[c.N + c.nT - 1]
    return bins, out


def _it2_q(system) -> int:
    th = _thermal_values(system)
    T_th = max(MG/HA, th['Mf']/(th['sink'] + HA))
    lam_min = min(float(p['lambda']) for p in system.precursors)
    tau = system.loop_time_s
    T_c = max((0.0 if tau is None else float(tau)) + system.mesh.length/float(system.u),
              1.0/lam_min)
    return math.ceil(max(20.0*T_c, 40.0*T_th)*IT2_FS/IT2_N)


@functools.lru_cache(maxsize=None)
def _it2_run(cfg, linear=True):
    c = _ctx(cfg)
    x = _it2_record()
    q = _it2_q(c.system)
    t_s = q*IT2_N/IT2_FS
    t_end = t_s + (IT2_N - 1)/IT2_FS
    run = td.integrate(c.tds, _mode('T_inlet', 1), td.sampled_law(x, IT2_FS), dt=1.0/IT2_FS,
                       t_end=t_end, linear=linear, detectors=_detectors(c.system),
                       window=(t_s, t_end))
    return dict(q=q, t_s=t_s, t=run['t'], y=run['y'], Tout=run['T_outlet'],
                steps=run['steps'], chord=run['record']['feedback']['chord'])


@pytest.mark.parametrize('cfg', IT2_CONFIGS, ids=cid)
def test_it2_record_identity(cfg, note):
    """IT-2: the 4096-sample K^2/Hz record (fs = 4 Hz, 1e-2 K^2/Hz on bins 2
    to 512, seed 20261029) through sampled_law on the inlet mode, linear,
    settle q N/fs with q = ceil(max(20 T_c, 40 T_th) fs/N) = 7 (7168 s),
    the window of N samples from record index 0 (32767 steps): max over the
    band of |Y_j - K_disc,j X_j| <= 1e-6 max |K_disc,j X_j| per detector and
    for T_outlet. Reported: the out-of-band ratio and the time-domain
    difference against synthesize_modes(K_disc, ...) of the same draws."""
    if not FULL and cfg not in _DEFAULT_IT2:
        pytest.skip('opt-in: MSRNOISE_FB_FULL=1 (the card names the default two)')
    c = _ctx(cfg)
    x = _it2_record()
    r = _it2_run(cfg)
    assert r['q'] == 7 and r['t_s'] == 7168.0 and r['steps'] == 32767
    assert r['t'].size == IT2_N and r['t'][0] == 7168.0
    bins, Kb = _k_band(c, 1.0/IT2_FS)
    X = np.fft.rfft(x)
    ys = np.concatenate([r['y'], r['Tout'][:, None]], axis=1)
    Y = np.fft.rfft(ys, axis=0)
    names = [d.name for d in _detectors(c.system)] + ['T_outlet']
    fails, leaks = [], []
    for j, nm in enumerate(names):
        pred = Kb[:, j]*X[bins]
        e = float(np.abs(Y[bins, j] - pred).max()/np.abs(pred).max())
        out_band = np.ones(Y.shape[0], dtype=bool)
        out_band[bins] = False
        leaks.append(f'{nm} {e:.2e}/{np.abs(Y[out_band, j]).max()/np.abs(Y[bins, j]).max():.2e}')
        if not e <= 1e-6:
            fails.append(f'{nm} {e:.3e}')
    xm = synthesis.synthesize_modes(Kb[:, :, None], np.full((511, 1, 1), IT2_S), None, IT2_FS,
                                    IT2_N, IT2_BAND, IT2_SEED)['x']
    tdiff = [float(np.abs(ys[:, j] - xm[j]).max()/np.abs(xm[j]).max()) for j in range(len(names))]
    note('IT-2 in-band/out-of-band', '; '.join(leaks))
    note('IT-2 time-domain vs synthesize_modes', ', '.join(f'{v:.2e}' for v in tdiff))
    assert not fails, f'IT-2 {cid(cfg)}: ' + '; '.join(fails)


@full_only
def test_it2_nonlinear_reported(note):
    """IT-2's reported nonlinear run (tZ, 'cells', r_T = 0.5, the same
    record): max |y_nl - y_lin|/max |y_lin| over the window per detector and
    T_outlet; NW-1 judged."""
    cfg = ('tZ', 'cells', 0.5)
    lin, nl = _it2_run(cfg, True), _it2_run(cfg, False)
    assert nl['chord']['iterations_max'] <= 30
    d = [_relmax(nl['y'][:, j], lin['y'][:, j]) for j in range(lin['y'].shape[1])]
    d.append(_relmax(nl['Tout'], lin['Tout']))
    note('IT-2 nonlinear', ', '.join(f'{v:.3e}' for v in d)
         + f"; chord max {nl['chord']['iterations_max']}")


# ===========================================================================
# IT-3 refusals
# ===========================================================================
def test_it3_refusals():
    """IT-3: an inlet mode without a model (integrate, gain, discrete_kernel,
    forcing_at name the feedback keyword); an inlet mode on a stagnant
    system; sampled_law with a record not 1-D, empty, not finite or not
    real, fs not finite or <= 0, and a time off the grid (named)."""
    inlet = _mode('T_inlet', 1)
    plain = td.from_noise_system(_system('tN_1g'))
    law = td.sampled_law([1.0, 2.0], 4.0)
    for call in (lambda: td.integrate(plain, inlet, td.Sinusoid(1.0, 1.0), dt=0.25, t_end=1.0),
                 lambda: td.integrate(plain, inlet, law, dt=0.25, t_end=1.0),
                 lambda: td.gain(plain, inlet, [], 1.0, 1.0),
                 lambda: td.discrete_kernel(plain, inlet, [], 1.0, 0.25),
                 lambda: td.forcing_at(plain, inlet, td.Sinusoid(1.0, 1.0), 0.0)):
        with pytest.raises(ValueError, match='feedback'):
            call()
    stag = _tds(('tS', 1, 0.0))
    for call in (lambda: td.integrate(stag, inlet, td.Sinusoid(1.0, 1.0), dt=0.25, t_end=1.0),
                 lambda: td.integrate(stag, inlet, law, dt=0.25, t_end=1.0),
                 lambda: td.gain(stag, inlet, [], 1.0, 1.0),
                 lambda: td.discrete_kernel(stag, inlet, [], 1.0, 0.25),
                 lambda: td.forcing_at(stag, inlet, td.Sinusoid(1.0, 1.0), 0.0)):
        with pytest.raises(ValueError, match='stagnant'):
            call()
    for rec in (np.ones((2, 3)), np.ones(0), [1.0, np.nan], [np.inf, 1.0], [1.0 + 1j, 2.0],
                5.0):
        with pytest.raises(ValueError, match='sampled_law'):
            td.sampled_law(rec, 4.0)
    for fs in (0.0, -4.0, np.inf, np.nan, True):
        with pytest.raises(ValueError, match='fs'):
            td.sampled_law([1.0, 2.0], fs)
    with pytest.raises(ValueError, match=r't = 0\.125 s is off the sample grid'):
        law(0.125)
    with pytest.raises(ValueError, match='off the sample grid'):
        law(np.array([0.0, 0.25, 0.25 + 2e-9/4.0]))
    c = _ctx(('tZ', 'cells', 0.5))
    with pytest.raises(ValueError, match='off the sample grid'):
        td.integrate(c.tds, inlet, td.sampled_law(np.ones(8), 3.0), dt=0.25, t_end=1.0)


# ===========================================================================
# M-FB (the redesign of 2026-10-29, owner OQ-27 A = 0.01, OQ-28 1/2 and 1/8)
# ===========================================================================
MFB_CONFIGS = (('tZ@32', 'cells', 0.5), ('tN_2g_l2@32', 'cells', 0.5))
MFB_EPS, MFB_OMEGA, MFB_AMP, MFB_TAU, MFB_T = 0.05, 2.0, 0.01, 2.0, 4.0
# card table: (m pairs judged, m pair reported) per fixture and scheme
MFB_PAIRS = {
    ('tZ@32', 'cn'): (((64, 128), (128, 256)), (32, 64)),
    ('tZ@32', 'be'): (((512, 1024), (1024, 2048)), (256, 512)),
    ('tN_2g_l2@32', 'cn'): (((256, 512), (512, 1024)), (128, 256)),
    ('tN_2g_l2@32', 'be'): (((1024, 2048), (2048, 4096)), (512, 1024)),
}
# the card's scales (s_g..., s_C, s_T) of the base fv_critical system
MFB_SCALES = {'tZ@32': (1.5637, 1.2765e-3, 22.222), 'tN_2g_l2@32': (0.9645, 0.4483, 8.181e-4, 22.222)}


def _mfb_mode():
    return ns.combined_mode('AF_g0', ns.absorption_mode('a', ns.uniform(), 0, ns.RELATIVE),
                            ns.fission_mode('f', ns.uniform(), 0, ns.RELATIVE))


class _Manufactured:
    """z_m,c(x_j, t) = eps s_c Phi_c(x_j) f(t) (M-1's f and Phi_c; c over the
    groups, the families, salt, graphite), the scales of the base system,
    and the extra source M_a z_m' + A_a z_m + L_a[z_m] + N(z_m, t) - f_mode(t)
    built here (nothing from time_domain)."""

    def __init__(self, c: Ctx):
        self.c = c
        sysb = c.system
        G, C, n, nT = c.G, c.C, c.n, c.nT
        x = np.asarray(sysb.mesh.cell_centers, dtype=float)
        L = c.L
        lam = np.array([float(p['lambda']) for p in sysb.precursors])
        s_g = np.abs(c.phi0).max(axis=1)
        prod = np.einsum('ih,h,hj->ij', c.betas, c.nu, c.phi0)
        s_C = (prod/lam[:, None]).max(axis=1)
        s_T = P0/c.th['Wc']
        self.scales = np.concatenate([s_g, s_C, [s_T, s_T]])
        shape = np.empty(c.NZ)
        base = 1.0 + 0.5*np.cos(np.pi*x/L)
        for comp in range(G + C):
            shape[comp*n:(comp + 1)*n] = MFB_EPS*self.scales[comp]*base*(1.0 + 0.25*comp)
        assert nT == n
        shape[c.N:c.N + nT] = MFB_EPS*s_T*base*(1.0 + 0.25*(G + C))
        shape[c.N + nT:] = MFB_EPS*s_T*base*(1.0 + 0.25*(G + C + 1))
        self.shape = shape
        self.blocks = ([(f'group {g}', slice(g*n, (g + 1)*n)) for g in range(G)]
                       + [(f'family {i}', slice((G + i)*n, (G + i + 1)*n)) for i in range(C)]
                       + [('salt', slice(c.N, c.N + nT)), ('graphite', slice(c.N + nT, c.NZ))])
        self.mode = _mfb_mode()
        self.r = c.rhs(self.mode, MFB_OMEGA)

    @staticmethod
    def f(t):
        if t < 0:
            return 0.0
        return t*t*(math.exp(-t/2.0) + 0.2*math.sin(2.0*t + 0.3))

    @staticmethod
    def fdot(t):
        if t < 0:
            return 0.0
        return (2.0*t*(math.exp(-t/2.0) + 0.2*math.sin(2.0*t + 0.3))
                + t*t*(-0.5*math.exp(-t/2.0) + 0.4*math.cos(2.0*t + 0.3)))

    def z(self, t):
        return self.shape*self.f(t)

    def source(self, t):
        c = self.c
        z = self.z(t)
        dsa, dnu = c.deltas(self.mode, MFB_OMEGA, MFB_AMP, t)
        fm = MFB_AMP*(self.r*np.exp(1j*MFB_OMEGA*t)).real
        return (c.Mdiag*self.shape*self.fdot(t) + c.A_a@z + c.L0@self.z(t - MFB_TAU)
                + c.N_of(z, dsa, dnu) - fm)

    def alpha(self, t, zero_ctx=None):
        """The rightmost root of the frozen spectrum -M_a^-1 (A_a + J_N(z_m(t),
        t) + L_a(0)) (L_a(0): both loops at omega = 0, no delay)."""
        c = self.c if zero_ctx is None else zero_ctx
        dsa, dnu = c.deltas(self.mode, MFB_OMEGA, MFB_AMP, t)
        K = c.A_a + c.J_of(self.z(t), dsa, dnu) + c.L0
        return float(np.linalg.eigvals(-K/c.Mdiag[:, None]).real.max())


@functools.lru_cache(maxsize=None)
def _mfb(cfg) -> _Manufactured:
    return _Manufactured(_ctx(cfg))


@pytest.mark.parametrize('cfg', MFB_CONFIGS, ids=cid)
def test_mfb0_fixture_validity(cfg, note):
    """M-FB-0: the fixture's scales and k_FV - 1 equal the card's (to its
    printed digits), and the frozen
    spectrum of the manufactured trajectory, assembled here with the loops
    at L_a(0), on the 0.02 s grid of [0, 4] s: S1 (D10) max_t alpha <= 0;
    S2 (every coefficient 0.0, the mode alone) integral of max(alpha, 0)
    <= 0.1 (trapezoid). Planner values (p6): S1 -5.583e-3 (tN), -5.562e-3
    (tZ); S2 max 4.69e-2 and 1.08e-2, integral 4.40e-2 and 1.60e-2."""
    mf = _mfb(cfg)
    ref = np.array(MFB_SCALES[cfg[0]][:-1] + (MFB_SCALES[cfg[0]][-1],)*2)
    # the card's values carry 4 or 5 significant digits
    assert np.all(np.abs(mf.scales - ref) <= 5e-4*ref), mf.scales
    k1 = {'tZ@32': 1.77e-5, 'tN_2g_l2@32': 6.1e-6}[cfg[0]]
    assert abs((mf.c.tds.k_fv - 1.0) - k1) <= 0.05*k1
    zc = _ctx(cfg, zero=True)
    grid = np.linspace(0.0, MFB_T, 201)
    a1 = np.array([mf.alpha(t) for t in grid])
    a2 = np.array([mf.alpha(t, zc) for t in grid])
    pos = np.maximum(a2, 0.0)
    s2 = float(np.sum(0.5*(pos[1:] + pos[:-1])*np.diff(grid)))
    note('M-FB-0', f'S1 {a1.max():.4e} at t = {grid[a1.argmax()]:.2f} s; S2 max '
                   f'{a2.max():.4e} at t = {grid[a2.argmax()]:.2f} s, integral {s2:.4e}')
    assert a1.max() <= 0.0, f'S1 {a1.max():.3e}: stop for the owner (M-FB-0)'
    assert s2 <= 0.1, f'S2 {s2:.3e}: stop for the owner (M-FB-0)'


@functools.lru_cache(maxsize=None)
def _mfb_error(cfg, scheme, m):
    """(E(m), E_b(m) per block, largest chord count) of one manufactured run."""
    mf = _mfb(cfg)
    c = mf.c
    dt = MFB_TAU/m
    run = td.integrate(c.tds, mf.mode, td.Sinusoid(MFB_OMEGA, MFB_AMP), dt=dt, t_end=MFB_T,
                       scheme=scheme, linear=False, extra_source=mf.source,
                       history=lambda t: np.zeros(c.C + 1), _step_residuals=True)
    assert run['steps'] == 2*m and run['t_all'].size == 2*m + 1
    rc = _rcfb(run['step_residuals'], run['record']['feedback']['chord'], 2*m,
               f'{cid(cfg)} {scheme} m = {m}')
    t = run['t_all'][1:]
    zs = np.concatenate([run['dx_all'][1:], run['theta_all'][1:]], axis=1)
    ref = np.array([mf.z(tk) for tk in t])
    Eb = {}
    for name, sl in mf.blocks:
        Eb[name] = float(np.abs(zs[:, sl] - ref[:, sl]).max()/np.abs(ref[:, sl]).max())
    return (max(Eb.values()), Eb, int(run['record']['feedback']['chord']['iterations_max']),
            rc)


@pytest.mark.parametrize('scheme', ('cn', 'be'))
@pytest.mark.parametrize('cfg', MFB_CONFIGS, ids=cid)
def test_mfb_manufactured_order(cfg, scheme, note):
    """M-FB (redesign): the nonlinear stepper with feedback driven by the
    manufactured extra source on tZ and the 2-G tN (32 cells, loop 2 s,
    r = 0.9, r_T = 0.5, 'cells', D10, base fv_critical; combined group-0
    absorption plus fission, Sinusoid(2, 0.01)); E(m) = max over the blocks
    of the scaled max error over (0, 4] s; the order log2(E(m)/E(2m)) on the
    card's judged pairs in [1.8, 2.2] (CN) and [0.9, 1.1] (BE); E below
    1e-9 at a judged finer step is the roundoff floor (stop); NW-1 and
    RC-FB (s_next <= 1e-10, the hook on) on every run, judged and reported
    m. Reported: E_b, per-block orders, the coarser pair, chord counts.
    Default leg: Crank-Nicolson (about 5 s); backward Euler (about 23 s)
    with MSRNOISE_FB_FULL=1."""
    if scheme == 'be' and not FULL:
        pytest.skip('opt-in: MSRNOISE_FB_FULL=1 (default-leg budget)')
    judged, reported = MFB_PAIRS[(cfg[0], scheme)]
    band = (1.8, 2.2) if scheme == 'cn' else (0.9, 1.1)
    ms = sorted({m for p in judged + (reported,) for m in p})
    res = {m: _mfb_error(cfg, scheme, m) for m in ms}
    fails = []
    for m in ms:
        note(f'E({m})', f'{res[m][0]:.4e} '
                        + ', '.join(f'{k} {v:.3e}' for k, v in res[m][1].items())
                        + f'; chord max {res[m][2]}; RC-FB max s_next {res[m][3][0]:.3e}')
        assert 1 <= res[m][2] <= 30
        fails += res[m][3][1]
    for pair in judged + (reported,):
        a, b = pair
        order = math.log2(res[a][0]/res[b][0])
        per = {k: math.log2(res[a][1][k]/res[b][1][k]) for k in res[a][1]}
        note(f'order {pair}', f'{order:.4f} ' + ('judged' if pair in judged else 'reported')
             + '; ' + ', '.join(f'{k} {v:.3f}' for k, v in per.items()))
        if pair in judged:
            assert res[b][0] >= 1e-9, f'{pair}: E = {res[b][0]:.3e}, roundoff floor (stop)'
            if not band[0] <= order <= band[1]:
                fails.append(f'{pair} order {order:.4f}')
    assert not fails, f'M-FB {cid(cfg)} {scheme}: ' + '; '.join(fails)


# ===========================================================================
# RC-FB's hook (d8123d4): refusals, hook on = hook off, hook off = 1504bc4
# ===========================================================================
IMPL = '1504bc4'            # P3's implementation before the RC-FB hook


def _same_tree(a, b, skip=('wall_time_s', 'environment')) -> bool:
    """Bitwise equality of nested results: arrays and floats by their bytes
    (NaN-safe), dicts key by key without ``skip``, sequences item by item."""
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - set(skip), set(b) - set(skip)
        return ka == kb and all(_same_tree(a[k], b[k], skip) for k in ka)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_tree(x, y, skip) for x, y in zip(a, b))
    if isinstance(a, (np.ndarray, np.generic, float, complex)) or isinstance(
            b, (np.ndarray, np.generic, float, complex)):
        return _same(a, b)
    return a == b


def _diff_keys(a, b, skip=('wall_time_s', 'environment')) -> list:
    keys = (set(a) | set(b)) - set(skip)
    return sorted(k for k in keys if k not in a or k not in b or not _same_tree(a[k], b[k], skip))


@pytest.fixture(scope='session')
def impl_td(tmp_path_factory):
    """msrnoise.time_domain at 1504bc4 (before the hook), read from git
    (skipped without it)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    root = os.environ.get('MSRNOISE_FB_GIT_ROOT', str(ROOT))
    try:
        p = subprocess.run(['git', '-C', root, 'show', f'{IMPL}:src/msrnoise/time_domain.py'],
                           env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git unavailable: {exc}')
    if p.returncode != 0:
        pytest.skip(f'{IMPL} is not in the repository (shallow checkout?)')
    path = tmp_path_factory.mktemp('impl')/'time_domain_impl.py'
    path.write_text(p.stdout)
    name = f'msrnoise._time_domain_impl_{IMPL}'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    assert '_step_residuals' not in mod.integrate.__code__.co_varnames
    return mod


def test_rcfb_hook_refusals():
    """RC-FB hook: _step_residuals=True is refused (ValueError naming the
    keyword) with feedback=None, with linear=True and on the zero
    short-circuit without _force_augmented, by integrate and gain; a value
    that is not a bool is refused; the zero model with _force_augmented and
    the D10 model accept it. Off, no step_residuals key."""
    c = _ctx(('tZ', 'cells', 0.5))
    mode = _mode('A_uniform', 1)
    sw = td.Sinusoid(1.0, 1e-3)
    plain = td.from_noise_system(c.system, base='fv_critical')
    zero = _tds(('tZ', 'cells', 0.5), True)
    kw = dict(dt=STEP_DT, t_end=4*STEP_DT)
    for call in (lambda: td.integrate(plain, mode, sw, linear=False, _step_residuals=True, **kw),
                 lambda: td.integrate(c.tds, mode, sw, linear=True, _step_residuals=True, **kw),
                 lambda: td.integrate(zero, mode, sw, linear=False, _step_residuals=True, **kw),
                 lambda: td.gain(plain, mode, [], 1.0, 1e-3, _step_residuals=True),
                 lambda: td.gain(c.tds, mode, [], 1.0, 1e-3, linear=True, _step_residuals=True),
                 lambda: td.gain(zero, mode, [], 1.0, 1e-3, _step_residuals=True)):
        with pytest.raises(ValueError, match='_step_residuals'):
            call()
    for bad in (1, 0, 'yes', None, 1.0):
        with pytest.raises(ValueError, match='_step_residuals'):
            td.integrate(c.tds, mode, sw, linear=False, _step_residuals=bad, **kw)
        with pytest.raises(ValueError, match='_step_residuals'):
            td.gain(c.tds, mode, [], 1.0, 1e-3, _step_residuals=bad)
    run = td.integrate(zero, mode, sw, linear=False, _force_augmented=True,
                       _step_residuals=True, **kw)
    assert run['step_residuals']['s_next'].shape == (4,)
    run = td.integrate(c.tds, mode, sw, linear=False, _step_residuals=np.True_, **kw)
    assert set(run['step_residuals']) == {'iterations', 's_last', 's_next'}
    assert 'step_residuals' not in td.integrate(c.tds, mode, sw, linear=False, **kw)
    assert 'step_residuals' not in run['record']


def _rcfb_short_cases():
    """(label, td system, mode, law, integrate keywords): N-FB's two runs at
    a = 0.32, 0.1 rad/s cut to 1500 steps of their dt; IT-1's nonlinear law
    run cut to 400 steps; M-FB's tZ CN run at m = 64 (whole)."""
    out = []
    cS = _ctx(NFB_CFG)
    for kind, name in (('absorption', 'A_uniform'), ('fission', 'F_uniform')):
        A = 0.32/_nfb_amplitude(kind, 0.1)
        dt = td.step_size(cS.tds, 0.1, 256)
        out.append((f'N-FB {kind}', NFB_CFG, name, td.Sinusoid(0.1, A),
                    dict(dt=dt, t_end=1500*dt, detectors=[_own()], window=(dt, 1500*dt))))
    cI = _ctx(IT_CONFIGS[0])
    dt = td.step_size(cI.tds, 1.0, 256)
    out.append(('IT-1 law', IT_CONFIGS[0], 'T_inlet', _cos_law(1.0, 1.0),
                dict(dt=dt, t_end=400*dt, detectors=_detectors(cI.system), window=(dt, 400*dt))))
    mf = _mfb(MFB_CONFIGS[0])
    out.append(('M-FB tZ cn 64', MFB_CONFIGS[0], None, td.Sinusoid(MFB_OMEGA, MFB_AMP),
                dict(dt=MFB_TAU/64, t_end=MFB_T, scheme='cn', extra_source=mf.source,
                     history=lambda t: np.zeros(mf.c.C + 1))))
    return out


def _rcfb_mode(cfg, name):
    return _mfb(cfg).mode if name is None else _mode(name, _ctx(cfg).G)


@pytest.mark.parametrize('case', range(4), ids=('nfb-abs', 'nfb-fis', 'it1', 'mfb'))
def test_rcfb_hook_on_equals_off(case):
    """RC-FB hook: with the hook on, every key of integrate's result other
    than step_residuals is bitwise equal to the hook-off run (the record
    without wall_time_s and environment): N-FB's runs (a = 0.32, 0.1 rad/s,
    1500 steps), IT-1's nonlinear law run (400 steps), M-FB tZ CN m = 64;
    RC-FB on each. The whole N-FB gains: test_rcfb_gain_bitwise (opt-in)."""
    label, cfg, name, law, kw = _rcfb_short_cases()[case]
    c = _ctx(cfg)
    mode = _rcfb_mode(cfg, name)
    off = td.integrate(c.tds, mode, law, linear=False, **kw)
    on = td.integrate(c.tds, mode, law, linear=False, _step_residuals=True, **kw)
    sr = on.pop('step_residuals')
    assert not _diff_keys(on, off), f'{label}: {_diff_keys(on, off)}'
    worst, fails = _rcfb(sr, on['record']['feedback']['chord'], on['steps'], label)
    assert not fails, fails


@pytest.mark.parametrize('case', range(4), ids=('nfb-abs', 'nfb-fis', 'it1', 'mfb'))
def test_rcfb_hook_off_equals_impl(case, impl_td):
    """RC-FB hook: with the hook off, integrate's result is bitwise equal to
    1504bc4's (the record without wall_time_s and environment) on the runs
    of test_rcfb_hook_on_equals_off; M-FB tZ CN m = 64 is the card's run
    whole; the whole N-FB gains and IT-1's whole nonlinear run are
    test_rcfb_gain_bitwise (opt-in)."""
    label, cfg, name, law, kw = _rcfb_short_cases()[case]
    c = _ctx(cfg)
    mode = _rcfb_mode(cfg, name)
    base = 'fv_critical' if c.system.kind == 'flowing' else 'system'
    old_td = impl_td.from_noise_system(_system(*_split(cfg[0])), base=base,
                                       feedback=c.tds.feedback)
    law_old = (impl_td.Sinusoid(law.omega, law.amplitude, law.start)
               if isinstance(law, td.Sinusoid) else law)
    new = td.integrate(c.tds, mode, law, linear=False, **kw)
    old = impl_td.integrate(old_td, mode, law_old, linear=False, **kw)
    assert not _diff_keys(new, old), f'{label}: {_diff_keys(new, old)}'


@full_only
@pytest.mark.parametrize('kind', ('absorption', 'fission'))
def test_rcfb_gain_bitwise(kind, impl_td):
    """RC-FB hook, as the card states it: N-FB's gain at a = 0.32, 0.1 rad/s,
    N = 256: hook off bitwise equal to 1504bc4's gain (every key, the
    record without wall_time_s and environment), and hook on equal to hook
    off on every key but step_residuals; IT-1's whole nonlinear run (P3's
    settle and window) likewise."""
    c = _ctx(NFB_CFG)
    name = 'F_uniform' if kind == 'fission' else 'A_uniform'
    mode = _mode(name, 1)
    A = 0.32/_nfb_amplitude(kind, 0.1)
    old_td = impl_td.from_noise_system(_system('tS'), feedback=c.tds.feedback)
    off = td.gain(c.tds, mode, [_own()], 0.1, A, N=256, linear=False)
    on = td.gain(c.tds, mode, [_own()], 0.1, A, N=256, linear=False, _step_residuals=True)
    old = impl_td.gain(old_td, mode, [_own()], 0.1, A, N=256, linear=False)
    on.pop('step_residuals')
    assert not _diff_keys(on, off), _diff_keys(on, off)
    assert not _diff_keys(off, old), _diff_keys(off, old)
    if kind == 'fission':
        cI = _ctx(IT_CONFIGS[0])
        inlet = _mode('T_inlet', 1)
        dt = td.step_size(cI.tds, 1.0, 256)
        t_s = td.settle_time(cI.tds, 1.0)
        kw = dict(dt=dt, t_end=t_s + 20.0*math.pi, linear=False,
                  detectors=_detectors(cI.system), window=(t_s, t_s + 20.0*math.pi))
        old_tdI = impl_td.from_noise_system(_system(IT_CONFIGS[0][0]), base='fv_critical',
                                            feedback=cI.tds.feedback)
        offI = td.integrate(cI.tds, inlet, _cos_law(1.0, 1.0), **kw)
        onI = td.integrate(cI.tds, inlet, _cos_law(1.0, 1.0), _step_residuals=True, **kw)
        oldI = impl_td.integrate(old_tdI, inlet, _cos_law(1.0, 1.0), **kw)
        srI = onI.pop('step_residuals')
        assert not _diff_keys(onI, offI), _diff_keys(onI, offI)
        assert not _diff_keys(offI, oldI), _diff_keys(offI, oldI)
        _, fails = _rcfb(srI, onI['record']['feedback']['chord'], onI['steps'], 'IT-1')
        assert not fails, fails


# ===========================================================================
# Window sample 0 (REV-1504bc4-01) and the tau = 0 loop's ComplexWarning
# (REV-1504bc4-02), test author, fix loop r1
# ===========================================================================
class _PoisonNumpy:
    """numpy for msrnoise.time_domain's globals with ``empty`` returning
    poisoned arrays (NaN for float and complex, the largest value for
    integers), so that a sample the solver never writes fails the test
    instead of passing on whatever memory np.empty hands back."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def empty(*args, **kwargs):
        out = np.empty(*args, **kwargs)
        kind = out.dtype.kind
        if kind in 'fc':
            out.fill(np.nan)
        elif kind in 'iu':
            out.fill(np.iinfo(out.dtype).max)
        return out


@pytest.fixture
def poisoned(monkeypatch):
    monkeypatch.setattr(td, 'np', _PoisonNumpy())


# (configuration on 16 cells, variant): the landed path (feedback=None), the
# zero short-circuit (an all-zero model) and the augmented path (the model);
# a tau = 0 loop, a delayed loop and the stagnant fixture
S0_CFGS = (('t0@16', 1, 0.5), ('tZ@16', 'cells', 0.5), ('tS@16', 'cells', 0.0))
S0_VARIANTS = ('landed', 'zero', 'feedback')
S0_DT = 0.25              # tau_L/dt = 8 on tZ
S0_STEPS = 24


def _s0_td(cfg, variant):
    system = _system(*_split(cfg[0]))
    if variant == 'landed':
        return td.from_noise_system(system, base='system')
    return _tds(cfg, zero=(variant == 'zero'))


def _s0_run(tdx, system, mode, window, linear, **kw):
    return td.integrate(tdx, mode, td.Sinusoid(1.0, 1e-3), dt=S0_DT, t_end=S0_STEPS*S0_DT,
                        linear=linear, detectors=_detectors(system), window=window, **kw)


@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('variant', S0_VARIANTS)
@pytest.mark.parametrize('cfg', S0_CFGS, ids=cid)
def test_window_sample0_zero_state(cfg, variant, linear, poisoned):
    """REV-1504bc4-01: a window starting at t = 0 stores sample 0 from the
    zero initial state (t 0.0, every detector 0.0, theta and T_outlet 0.0,
    exactly), on the landed path, the zero short-circuit and the augmented
    path, with time_domain's np.empty poisoned. The other samples, and the
    decimated record, equal those of the window starting at dt bitwise;
    that window's first sample is the step at dt (t = dt, not overwritten:
    its detectors and temperatures are not zero). A window holding sample
    0 alone, (0, dt/2), gives the same sample 0; no window, and a window
    holding no step time, store no window sample and the same decimated
    record."""
    system = _system(*_split(cfg[0]))
    tdx = _s0_td(cfg, variant)
    mode = _mode('F_uniform', system.G)
    t1 = S0_STEPS*S0_DT
    w0 = _s0_run(tdx, system, mode, (0.0, t1), linear)
    w1 = _s0_run(tdx, system, mode, (S0_DT, t1), linear)
    only = _s0_run(tdx, system, mode, (0.0, 0.5*S0_DT), linear)
    model = variant != 'landed'
    if model:
        assert w0['record']['feedback']['zero_short_circuit'] is (variant == 'zero')
    nd = len(_detectors(system))
    for run, n_win in ((w0, S0_STEPS + 1), (only, 1)):
        assert run['t'].shape == (n_win,) and run['y'].shape == (n_win, nd)
        assert run['t'][0] == 0.0
        assert np.all(run['y'][0] == 0.0), run['y'][0]
        if model:
            assert np.all(run['theta'][0] == 0.0), run['theta'][0]
            assert run['T_outlet'][0] == 0.0
    assert not np.isnan(w0['y']).any() and not np.isnan(w0['t']).any()
    assert w1['t'][0] == S0_DT
    assert np.all(w1['y'][0] != 0.0), w1['y'][0]
    keys = ['t', 'y'] + (['theta', 'T_outlet'] if model else [])
    for key in keys:
        assert _same(w0[key][1:], w1[key]), key
    for key in ('t_all', 'dx_all', 'y_all') + (('theta_all',) if model else ()):
        assert _same(w0[key], w1[key]), key
    if model:
        assert np.any(w1['theta'][0] != 0.0)
        assert not np.isnan(w0['theta']).any()
    # no window, and a window holding no step time: no window sample at all
    for window in (None, (0.25*S0_DT, 0.75*S0_DT)):
        none = _s0_run(tdx, system, mode, window, linear)
        assert none['t'].shape == (0,), window
        for key in ('t_all', 'dx_all', 'y_all') + (('theta_all',) if model else ()):
            assert _same(none[key], w1[key]), (window, key)


@pytest.mark.parametrize('variant', S0_VARIANTS)
def test_window_sample0_history(variant, poisoned):
    """REV-1504bc4-01 with the history hook on the delayed loop (tZ, 16
    cells): the history feeds the loop inflow only, so window sample 0 is
    still the zero state; the run is driven by the history alone (zero
    forcing), and its later samples are not zero."""
    cfg = ('tZ@16', 'cells', 0.5)
    system = _system('tZ', 16)
    tdx = _s0_td(cfg, variant)
    mode = _mode('A_uniform', system.G)
    C = system.C
    extra = [] if variant == 'landed' else [1.5]

    def history(t):
        return np.array([2e-4*math.cos(0.3*t)]*C + extra)

    run = td.integrate(tdx, mode, td.Sinusoid(1.0, 0.0), dt=S0_DT, t_end=S0_STEPS*S0_DT,
                       linear=False, detectors=_detectors(system),
                       window=(0.0, S0_STEPS*S0_DT), history=history)
    assert run['t'][0] == 0.0 and np.all(run['y'][0] == 0.0)
    assert np.abs(run['y'][1:]).max() > 0.0
    if variant != 'landed':
        assert np.all(run['theta'][0] == 0.0) and run['T_outlet'][0] == 0.0
        assert np.abs(run['theta'][1:]).max() > 0.0


@pytest.mark.parametrize('linear', (True, False), ids=('linear', 'nonlinear'))
@pytest.mark.parametrize('variant', S0_VARIANTS)
def test_tau0_loop_no_complex_warning(variant, linear):
    """REV-1504bc4-02: a run on the tau = 0 loop (t0, 16 cells) emits no
    ComplexWarning (made an error here) on any path, the windowed, decimated
    and loop-ring stores included; its stored outputs are real."""
    cfg = ('t0@16', 1, 0.5)
    system = _system('t0', 16)
    tdx = _s0_td(cfg, variant)
    mode = _mode('F_uniform', system.G)
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        run = _s0_run(tdx, system, mode, (S0_DT, S0_STEPS*S0_DT), linear)
    for key in ('t', 'y', 't_all', 'dx_all', 'y_all'):
        assert np.asarray(run[key]).dtype == np.float64, key


@pytest.mark.parametrize('imag', (1.0, 1e-9))
@pytest.mark.parametrize('name', ('t0', 'tN_1g'))
def test_complex_extra_source_still_warns(name, imag):
    """REV-1504bc4-02's limit: on the landed path a genuinely complex
    extra_source (nonzero imaginary part) still makes numpy's cast warn
    (ComplexWarning), as before the fix, also with an imaginary part 1e-9
    of the real one (no tolerance decides it); its real part is what is
    stored:
    the state equals the run on the source's real part bitwise, and the
    detectors within 1e-13 of their maximum (sums over a complex and a real
    state)."""
    system = _system(name, 16)
    tdx = td.from_noise_system(system, base='system')
    mode = _mode('A_uniform', system.G)
    n_state = tdx.n_state
    shape = np.linspace(0.5, 1.5, n_state)

    def cx(t):
        return 1e-6*shape*complex(math.cos(t), imag*math.sin(t))

    def re(t):
        return 1e-6*shape*math.cos(t) + 0j

    kw = dict(window=(S0_DT, 8*S0_DT))
    with pytest.warns(np.exceptions.ComplexWarning):
        run = td.integrate(tdx, mode, td.Sinusoid(1.0, 0.0), dt=S0_DT, t_end=8*S0_DT,
                           linear=True, detectors=_detectors(system), extra_source=cx, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        ref = td.integrate(tdx, mode, td.Sinusoid(1.0, 0.0), dt=S0_DT, t_end=8*S0_DT,
                           linear=True, detectors=_detectors(system), extra_source=re, **kw)
    assert np.abs(run['y']).max() > 0.0
    for key in ('t', 'y', 'dx_all', 'y_all'):
        assert np.asarray(run[key]).dtype == np.float64, key
    for key in ('t', 'dx_all'):
        assert _same(run[key], ref[key]), key
    for key in ('y', 'y_all'):         # detector sums of a complex vs a real state
        assert _relmax(run[key], ref[key]) <= 1e-13, key
