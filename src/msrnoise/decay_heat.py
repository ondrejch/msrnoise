"""Decay heat in the power-to-temperature path of :mod:`msrnoise.feedback`
and of the at-power state (card TASK-20261111-01 P4, D5).

A fraction of the fission energy is deposited with delay by emitter
families (lumped fission-product decay-heat groups at equilibrium with the
fission rate, card OQ-6), each fixed in place or carried by the salt
(decaying in the core and in the external loop). Harmonic convention
exp(+i omega t), s = i omega.

* **Families (D5).** Family k: ``decay_per_s`` lambda_k > 0,
  ``power_fraction`` f_k >= 0 (the equilibrium decay power over the fission
  power), ``carrier`` ``'fixed'`` or ``'salt'``, ``return_fraction`` r_k
  (salt only; None: the system's), ``salt_power_fraction`` gamma_k (None:
  the thermal model's gamma). f_d = sum_k f_k < 1.
* **Stored heat.** With pi(x) the fission-power density fraction (per cm;
  ``feedback`` D2: production with every fission, the feedback's direct
  term and the mode's direct term included) and h_k the family's stored
  heat per unit P0::

      salt:  (s + lambda_k) h_k + u dh_k/dx = f_k pi,
             h_k(0) = r_k exp(-(lambda_k + s) tau_L) h_k(L)  (open inlet: 0)
      fixed: (s + lambda_k) h_k = f_k pi

  Salt transport is ``emitter_transport._Block`` with ``'plug_linear'`` (the
  exact cell transfer of a linearly reconstructed production; never the
  precursors' upwind rows); a fixed family is the exact factor
  f_k lambda_k/(lambda_k + s) on the local fission power.
* **Deposition.** In node j: q_j = (1 - f_d) pi_j + sum_k lambda_k
  int_{N_j} h_k dx, the prompt part split to salt and graphite by gamma,
  each family's part by gamma_k. ``feedback.kernel``: the thermal rows take
  the deposited node power in place of the fission node power; ``power``
  stays the fission power dP/P0, ``deposited_power`` (dP_dep/P0 deposited
  in the core) is new.
* **Steady record (DC).** Core-deposited fraction c = sum_j q_j,
  loop-released l = sum_k u h_k(L) (1 - exp(-lambda_k tau_L)), discharged
  d = sum_k u h_k(L) exp(-lambda_k tau_L) (1 - r_k) (open inlet: l = 0,
  d = sum_k u h_k(L)); c + l + d = 1. Loop-released heat is recorded and
  not returned to the core inlet (card OQ-5).
* **Solve.** Route ``'augmented'`` (``Omega.solve_augmented``) and the zero
  short-circuit of ``feedback.kernel``: one splu per omega, every right side
  refined by ``REFINE_STEPS`` steps on the same factors with the residual
  b - Z z computed in double-double arithmetic (``residual_dd``; card
  P4-fix1, owner 2026-11-17). The paths without decay heat keep their single
  plain-double step.

A ``DecayHeat`` whose every ``power_fraction`` is exactly 0.0 changes
nothing: ``feedback.kernel``, ``at_power.solve`` and ``at_power.kernel``
take their paths without decay heat (bit for bit). ``msrnoise.time_domain``
refuses a model with decay heat (no emitter state there).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml

from . import emitter_transport as _et
from . import noise_sim

FORMAT = 'msrnoise-decay-heat/1'
CARRIERS = ('fixed', 'salt')
TRANSPORT = 'plug_linear'
DEFINITION = ('D5: salt (s + lambda) h + u dh/dx = f pi, h(0) = r exp(-(lambda + s) tau_L) h(L); '
              'fixed (s + lambda) h = f pi; node deposition q_j = (1 - f_d) pi_j + sum_k lambda_k '
              'int_{N_j} h_k dx, prompt part split by gamma, family k by gamma_k; pi the '
              'fission-power density fraction (every fission, the feedback and mode direct terms '
              'included)')
LOOP_HEAT = ('loop-released heat u h(L) (1 - exp(-lambda tau_L)) is recorded and not returned '
             'to the core inlet (card OQ-5); discharged u h(L) exp(-lambda tau_L) (1 - r)')
EQUILIBRIUM = 'every family at equilibrium with the fission rate (card OQ-6)'
# Decay-heat solves (Omega.solve_augmented, feedback's zero short-circuit): steps of
# iterative refinement on the same splu factors, residual in double-double (card P4-fix1).
REFINE_STEPS = 2
RESIDUAL = ('double-double residual b - Z z (Veltkamp-split TwoProduct, TwoSum accumulation '
            'per sparse row), correction on the same splu factors')

# ---------------------------------------------------------------------------
# double-double residual (error-free transformations, vectorized)
# ---------------------------------------------------------------------------
_VELTKAMP = 134217729.0          # 2^27 + 1


def _two_sum(a, b):
    s = a+b
    bb = s-a
    return s, (a-(s-bb))+(b-bb)


def _fast_two_sum(a, b):         # |a| >= |b| or a = 0
    s = a+b
    return s, b-(s-a)


def _split(a):
    t = _VELTKAMP*a
    hi = t-(t-a)
    return hi, a-hi


def _dd_add(ah, al, bh, bl):
    """(ah + al) + (bh + bl) in double-double (the accurate addition)."""
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    s, e = _fast_two_sum(s, e+t)
    return _fast_two_sum(s, e+f)


class DDResidual:
    """The residual b - Z z of one sparse complex Z in double-double
    arithmetic: every product exact (Veltkamp-split TwoProduct), the two
    products of each entry and the entries of each row summed by the
    accurate double-double addition (TwoSum) into an accumulator that
    starts at b and subtracts each entry in turn, the result rounded once
    to complex double (absolute error per row about 1e-30 of
    (|Z||z| + |b|)_i beyond that rounding).

    The layout is built once per Z: rows ordered by decreasing length, so
    the k-th entries of every row long enough are one contiguous slice and
    the accumulation is a sequence of max-row-length vectorized steps."""

    def __init__(self, Z):
        Zr = sp.csr_matrix(Z, dtype=complex)
        m = Zr.shape[0]
        lens = np.diff(Zr.indptr)
        perm = np.argsort(-lens, kind='stable')
        ls = lens[perm]
        kmax = int(ls[0]) if m else 0
        counts = [int(np.count_nonzero(ls > k)) for k in range(kmax)]
        pos = np.concatenate([Zr.indptr[perm[:c]]+k for k, c in enumerate(counts)]
                             or [np.zeros(0, dtype=np.int64)]).astype(np.intp)
        self.Z, self.m, self.perm, self.counts = Zr, m, perm, counts
        self.cols = Zr.indices[pos].astype(np.intp)
        a, b = Zr.data.real[pos].copy(), Zr.data.imag[pos].copy()
        self.a, self.b = a, b
        self.a_hl, self.b_hl = _split(a), _split(b)

    def __call__(self, z, rhs) -> np.ndarray:
        z = np.asarray(z, dtype=complex)
        c, d = z.real[self.cols], z.imag[self.cols]
        c_hl, d_hl = _split(c), _split(d)
        p1, e1 = _two_prod_s(self.a, self.a_hl, c, c_hl)
        p2, e2 = _two_prod_s(self.b, self.b_hl, d, d_hl)
        p3, e3 = _two_prod_s(self.a, self.a_hl, d, d_hl)
        p4, e4 = _two_prod_s(self.b, self.b_hl, c, c_hl)
        # per entry: a c - b d and a d + b c as hi (TwoSum of the products) + lo
        # (its error plus the products' errors; the lo sum is off by ~eps^2 |p|)
        s_re, t_re = _two_sum(p1, -p2)
        s_im, t_im = _two_sum(p3, p4)
        th = [(s_re, t_re+(e1-e2)), (s_im, t_im+(e3+e4))]
        rhs = np.asarray(rhs, dtype=complex)[self.perm]
        out = []
        for (h, lo), r0 in zip(th, (rhs.real.copy(), rhs.imag.copy())):
            sh, sl = r0, np.zeros(self.m)
            off = 0
            for cnt in self.counts:
                sh[:cnt], sl[:cnt] = _dd_add(sh[:cnt], sl[:cnt], -h[off:off+cnt], -lo[off:off+cnt])
                off += cnt
            out.append(sh+sl)
        res = np.empty(self.m, dtype=complex)
        res[self.perm] = out[0]+1j*out[1]
        return res


def _two_prod_s(a, a_hl, b, b_hl):
    """TwoProduct with both splits given."""
    p = a*b
    ah, al = a_hl
    bh, bl = b_hl
    return p, ((ah*bh-p)+ah*bl+al*bh)+al*bl


def residual_dd(Z, z, b) -> np.ndarray:
    """b - Z z in double-double (DDResidual of Z, built for this call)."""
    return DDResidual(Z)(z, b)


def refined_solve(lu, Z, r, residual: DDResidual | None = None) -> np.ndarray:
    """z = Z^-1 r on the factors lu (of Z), then REFINE_STEPS steps
    z <- z + lu.solve(b - Z z) on the same factors, the residual in
    double-double (residual: a DDResidual of Z, built here if None)."""
    if residual is None:
        residual = DDResidual(Z)
    z = lu.solve(r)
    for _ in range(REFINE_STEPS):
        z = z+lu.solve(residual(z, r))
    return z


# ---------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------

def _real(value, name: str) -> float:
    """A finite real number (bool, complex, str refused)."""
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
        raise ValueError(f'{name} must be a finite real number, got {value!r}')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number, got {value!r}') from None
    if not np.isfinite(v):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return v


def _fraction(value, name: str) -> float:
    v = _real(value, name)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f'{name} must lie in [0, 1], got {value!r}')
    return v


# ---------------------------------------------------------------------------
# model objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class HeatFamily:
    """One decay-heat family (D5): name; decay_per_s lambda (> 0, 1/s);
    power_fraction f (>= 0: equilibrium decay power over fission power);
    carrier 'fixed' (deposited where the fission happened) or 'salt'
    (carried by the salt through core and loop); return_fraction r in
    [0, 1] (salt only; None: the system's return fraction);
    salt_power_fraction gamma_k in [0, 1] (None: the thermal model's
    gamma). Every value finite; a negative or non-finite value, an unknown
    carrier, or a return fraction on a fixed family raises ValueError."""
    name: str
    decay_per_s: float
    power_fraction: float
    carrier: str
    return_fraction: float | None = None
    salt_power_fraction: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('decay-heat family name must be a nonempty string')
        lam = _real(self.decay_per_s, f'family {self.name!r} decay_per_s')
        if not lam > 0:
            raise ValueError(f'family {self.name!r} decay_per_s must be > 0, got '
                             f'{self.decay_per_s!r}')
        f = _real(self.power_fraction, f'family {self.name!r} power_fraction')
        if f < 0:
            raise ValueError(f'family {self.name!r} power_fraction must be >= 0, got '
                             f'{self.power_fraction!r}')
        if not isinstance(self.carrier, str) or self.carrier not in CARRIERS:
            raise ValueError(f'family {self.name!r} carrier must be one of {CARRIERS}, got '
                             f'{self.carrier!r}')
        r = self.return_fraction
        if r is not None:
            if self.carrier == 'fixed':
                raise ValueError(f'family {self.name!r}: a return fraction is set on a fixed '
                                 "family (only a salt-carried family returns through the loop)")
            r = _fraction(r, f'family {self.name!r} return_fraction')
        g = self.salt_power_fraction
        if g is not None:
            g = _fraction(g, f'family {self.name!r} salt_power_fraction')
        object.__setattr__(self, 'decay_per_s', lam)
        object.__setattr__(self, 'power_fraction', f)
        object.__setattr__(self, 'return_fraction', r)
        object.__setattr__(self, 'salt_power_fraction', g)

    @property
    def half_life_s(self) -> float:
        return math.log(2.0)/self.decay_per_s

    def describe(self) -> dict:
        return dict(name=self.name, decay_per_s=self.decay_per_s, half_life_s=self.half_life_s,
                    power_fraction=self.power_fraction, carrier=self.carrier,
                    return_fraction=self.return_fraction,
                    salt_power_fraction=self.salt_power_fraction)


@dataclass(frozen=True, eq=False)
class DecayHeat:
    """A set of decay-heat families (D5): families, a nonempty sequence of
    HeatFamily with unique names and total fraction f_d = sum f_k < 1;
    source: provenance (from_yaml), or None."""
    families: tuple
    source: dict | None = None

    def __post_init__(self):
        if isinstance(self.families, (str, bytes, dict)):
            raise ValueError('families must be a sequence of HeatFamily')
        try:
            fams = tuple(self.families)
        except TypeError:
            raise ValueError('families must be a sequence of HeatFamily') from None
        if not fams or not all(isinstance(f, HeatFamily) for f in fams):
            raise ValueError('families must be a nonempty sequence of HeatFamily')
        names = [f.name for f in fams]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f'decay-heat family names must be unique, duplicated: {dup}')
        fd = math.fsum(f.power_fraction for f in fams)
        if not fd < 1.0:
            raise ValueError(f'the total decay-heat fraction f_d = sum power_fraction = {fd!r} '
                             'must be < 1 (the prompt part 1 - f_d of the fission energy)')
        if self.source is not None and not isinstance(self.source, dict):
            raise ValueError('source must be a dict or None')
        object.__setattr__(self, 'families', fams)

    @property
    def total_fraction(self) -> float:
        """f_d = sum_k f_k (math.fsum)."""
        return math.fsum(f.power_fraction for f in self.families)

    @property
    def is_zero(self) -> bool:
        """True when every power_fraction is exactly 0.0 (no decay heat:
        the paths without decay heat are taken, bit for bit)."""
        return all(f.power_fraction == 0.0 for f in self.families)

    @property
    def has_salt(self) -> bool:
        return any(f.carrier == 'salt' for f in self.families)

    def describe(self) -> dict:
        return dict(families=[f.describe() for f in self.families],
                    total_fraction=self.total_fraction, is_zero=self.is_zero,
                    definition=DEFINITION, transport=TRANSPORT, loop_heat=LOOP_HEAT,
                    equilibrium=EQUILIBRIUM, source=self.source)


def from_yaml(path, *, carrier: str, return_fraction=None, salt_power_fraction=None) \
        -> DecayHeat:
    """A DecayHeat from a family file of format msrnoise-decay-heat/1
    (tools/decay_heat.py lump; configs/feedback/decay_heat_u235.yaml,
    decay_heat_u233.yaml): every family takes the given carrier ('fixed'
    or 'salt'), return_fraction and salt_power_fraction. ValueError on
    another format, a missing or non-numeric value, or a refused family."""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise ValueError(f'cannot read the decay-heat file {str(p)!r}: {exc}') from None
    try:
        d = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError(f'the decay-heat file {str(p)!r} is not valid YAML: {exc}') from None
    if not isinstance(d, dict):
        raise ValueError(f'the decay-heat file {str(p)!r} is not a mapping')
    if d.get('format') != FORMAT:
        raise ValueError(f'the decay-heat file {str(p)!r} has format {d.get("format")!r}; '
                         f'expected {FORMAT!r}')
    rows = d.get('families')
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'the decay-heat file {str(p)!r} has no families list')
    fams = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f'family entry {i} of {str(p)!r} is not a mapping')
        for key in ('name', 'decay_per_s', 'power_fraction'):
            if key not in row:
                raise ValueError(f'family entry {i} of {str(p)!r} has no {key!r}')
        fams.append(HeatFamily(str(row['name']), row['decay_per_s'], row['power_fraction'],
                               carrier, return_fraction=return_fraction,
                               salt_power_fraction=salt_power_fraction))
    chain = d.get('chain') if isinstance(d.get('chain'), dict) else {}
    ndata = d.get('neutron_data') if isinstance(d.get('neutron_data'), dict) else {}
    source = dict(file=p.name, sha256=hashlib.sha256(raw).hexdigest(), format=FORMAT,
                  parent=d.get('parent'), energy_ev=d.get('energy_ev'),
                  chain_sha256=chain.get('sha256'), neutron_data_sha256=ndata.get('sha256'),
                  power_fraction_total=d.get('power_fraction_total'),
                  recoverable_energy_ev=d.get('recoverable_energy_ev'), carrier=carrier)
    return DecayHeat(tuple(fams), source=source)


# ---------------------------------------------------------------------------
# family fields
# ---------------------------------------------------------------------------

def check_system(system, decay_heat: DecayHeat) -> None:
    """A salt-carried family needs a flowing system (ValueError)."""
    noise_sim.refuse_cell_system(system, 'decay_heat.check_system')
    if not isinstance(decay_heat, DecayHeat):
        raise ValueError('decay_heat must be a msrnoise.decay_heat.DecayHeat or None')
    if system.kind != 'flowing':
        salt = [f.name for f in decay_heat.families if f.carrier == 'salt']
        if salt:
            raise ValueError(f'salt-carried decay-heat families {salt} on a stagnant system: '
                             'a salt family needs the salt flow (flowing systems only)')


def _return_fraction(system, fam: HeatFamily) -> float:
    return system.return_fraction if fam.return_fraction is None else fam.return_fraction


def _emitter(fam: HeatFamily, r: float):
    """The emitter_transport emitter of the family's stored heat (one unit per
    unit production; the photon data unused)."""
    return _et.EmitterFamily(fam.name, fam.decay_per_s, 1.0, 0.0, np.array([1.0]),
                             return_fraction=r)


def family_field(system, family: HeatFamily, production, omega) -> dict:
    """The stored heat h of one family for a prescribed production f pi
    (per cm, one value per cell; real or complex) at omega >= 0 (rad/s):
    cell_average (n,), outlet (salt: the outlet-edge value h(L); fixed
    None), inlet (salt: h(0) = H h(L); fixed None), carrier. Salt:
    emitter_transport.emitter_response with 'plug_linear' (the family's return
    fraction, else the system's); fixed: production/(lambda + i omega)."""
    noise_sim.refuse_cell_system(system, 'decay_heat.family_field')
    if not isinstance(system, noise_sim.NoiseSystem):
        raise ValueError('system must be a msrnoise.noise_sim.NoiseSystem')
    if not isinstance(family, HeatFamily):
        raise ValueError('family must be a HeatFamily')
    w = _real(omega, 'omega')
    if w < 0:
        raise ValueError(f'omega must be >= 0, got {omega!r}')
    P = np.array(np.asarray(production), dtype=complex)
    if P.shape != (system.n,) or not np.all(np.isfinite(P)):
        raise ValueError(f'production must be finite with one value per cell ({system.n})')
    if family.carrier == 'fixed':
        return dict(carrier='fixed', cell_average=P/(family.decay_per_s+1j*w), outlet=None,
                    inlet=None)
    if system.kind != 'flowing':
        raise ValueError(f'salt-carried decay-heat family {family.name!r} on a stagnant system')
    r = _return_fraction(system, family)
    out = _et.emitter_response(system, _emitter(family, r), P, w, transport=TRANSPORT)
    return dict(carrier='salt', cell_average=out['cell_average'], outlet=out['outlet'],
                inlet=out['inlet'], return_fraction=r)


def _node_sum(node: np.ndarray, nT: int, v: np.ndarray) -> np.ndarray:
    return np.bincount(node, weights=v, minlength=nT)


def steady(system, decay_heat: DecayHeat, cell_fraction, node_of_cell, n_nodes: int,
           gamma: float) -> dict:
    """The steady (DC) deposition of a fission-power distribution (D5):
    cell_fraction p_i (n,), the fission-power fraction of each cell (sum
    1); node_of_cell (n,), n_nodes; gamma the thermal model's salt power
    fraction. Returns q (n_T,) the deposited fraction per node, q_salt,
    q_graphite (its split), prompt (n_T,), core c = sum q, loop l,
    discharged d, balance c + l + d - 1, and per family its core, loop and
    discharged fractions and outlet value u h(L)."""
    noise_sim.refuse_cell_system(system, 'decay_heat.steady')
    check_system(system, decay_heat)
    p = np.asarray(cell_fraction, dtype=float)
    n = system.n
    if p.shape != (n,) or not np.all(np.isfinite(p)):
        raise ValueError(f'cell_fraction must be finite with one value per cell ({n})')
    node = np.asarray(node_of_cell)
    nT = int(n_nodes)
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    dens = p/dx
    fd = decay_heat.total_fraction
    prompt = _node_sum(node, nT, (1.0-fd)*p)
    q_s = float(gamma)*prompt
    q_g = (1.0-float(gamma))*prompt
    q = prompt.copy()
    loop_t = system.loop_time_s if system.kind == 'flowing' else None
    u = float(system.u) if system.kind == 'flowing' else None
    fams, im_max = [], 0.0
    loop_sum, dis_sum = [], []
    for fam in decay_heat.families:
        f, lam = fam.power_fraction, fam.decay_per_s
        gk = float(gamma) if fam.salt_power_fraction is None else fam.salt_power_fraction
        if fam.carrier == 'fixed':
            dep_cells = f*p
            outlet = loop_f = dis_f = 0.0
        else:
            fld = family_field(system, fam, f*dens, 0.0)
            nb = fld['cell_average']
            e_out = complex(fld['outlet'])
            im_max = max(im_max, float(np.abs(nb.imag).max()), abs(e_out.imag))
            dep_cells = lam*nb.real*dx
            outlet = u*e_out.real
            if loop_t is None:
                loop_f, dis_f = 0.0, outlet
            else:
                r = fld['return_fraction']
                loop_f = outlet*(-math.expm1(-lam*loop_t))
                dis_f = outlet*math.exp(-lam*loop_t)*(1.0-r)
        dep = _node_sum(node, nT, dep_cells)
        q = q+dep
        q_s = q_s+gk*dep
        q_g = q_g+(1.0-gk)*dep
        loop_sum.append(loop_f)
        dis_sum.append(dis_f)
        fams.append(dict(name=fam.name, carrier=fam.carrier, decay_per_s=lam, power_fraction=f,
                         salt_power_fraction=gk, core=float(dep.sum()), loop=float(loop_f),
                         discharged=float(dis_f), outlet_u_h_L=float(outlet),
                         core_share=(float(dep.sum())/f if f > 0 else None)))
    c = float(q.sum())
    lf = math.fsum(loop_sum)
    df = math.fsum(dis_sum)
    return dict(q=q, q_salt=q_s, q_graphite=q_g, prompt=prompt, core=c, loop=lf,
                discharged=df, balance=c+lf+df-1.0, families=fams, total_fraction=fd,
                max_imag=im_max, loop_heat=LOOP_HEAT)


def steady_record(st: dict) -> dict:
    """JSON form of steady()."""
    return dict(q=np.asarray(st['q']).tolist(), q_salt=np.asarray(st['q_salt']).tolist(),
                q_graphite=np.asarray(st['q_graphite']).tolist(), core=st['core'],
                loop=st['loop'], discharged=st['discharged'], balance=st['balance'],
                families=st['families'], total_fraction=st['total_fraction'],
                max_imag=st['max_imag'], loop_heat=st['loop_heat'])


# ---------------------------------------------------------------------------
# the families in the closed-loop block
# ---------------------------------------------------------------------------

def kernel_setup(system, decay_heat: DecayHeat, *, nu, phi0, dnf, Pi0: float, partition: dict,
                 thermal) -> dict:
    """The omega-independent parts of the decay-heat block: Pc (n x N) and
    Ec (n x 2 n_T), the per-cell fission-power fraction per unit state and
    per K (nu (G, n) the production cross section of the steady state,
    phi0 (G, n), dnf (2, G) the channels' nu_sigma_f derivatives as the
    block uses them, Pi0 the steady production); the node sum; the rates
    gs = P0/(w_j M_f), gg = P0/(w_j M_g); the families."""
    noise_sim.refuse_cell_system(system, 'decay_heat.kernel_setup')
    check_system(system, decay_heat)
    G, n, C = system.G, system.n, system.C
    N = n*(G+C)
    node = np.asarray(partition['node_of_cell'])
    nT = int(partition['n_nodes'])
    w = np.asarray(partition['weights'], dtype=float)
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    nu = np.asarray(nu, dtype=float)
    phi0 = np.asarray(phi0, dtype=float)
    dnf = np.asarray(dnf, dtype=float)
    rows = np.tile(np.arange(n), G)
    cols = np.arange(G*n)
    vals = (nu*dx[None, :]/Pi0).ravel()
    keep = vals != 0
    Pc = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n, N))
    ec = [(dnf[c][:, None]*phi0*dx[None, :]).sum(axis=0)/Pi0 for c in range(2)]
    er = np.concatenate([np.arange(n), np.arange(n)])
    ecol = np.concatenate([node, nT+node])
    ev = np.concatenate(ec)
    keep = ev != 0
    Ec = sp.csr_matrix((ev[keep], (er[keep], ecol[keep])), shape=(n, 2*nT))
    Nsum = sp.csr_matrix((np.ones(n), (node, np.arange(n))), shape=(nT, n))
    P0 = float(thermal.power_W)
    gam = float(thermal.salt_power_fraction)
    fams = []
    for fam in decay_heat.families:
        gk = gam if fam.salt_power_fraction is None else fam.salt_power_fraction
        r = _return_fraction(system, fam) if fam.carrier == 'salt' else None
        fams.append(dict(family=fam, lam=fam.decay_per_s, f=fam.power_fraction, gk=gk, r=r))
    return dict(system=system, decay_heat=decay_heat, G=G, n=n, C=C, N=N, nT=nT, node=node,
                dx=dx, Pc=Pc, Ec=Ec, Nsum=Nsum, gs=P0/(w*thermal.salt_heat_capacity_J_per_K),
                gg=P0/(w*thermal.graphite_heat_capacity_J_per_K), gamma=gam,
                fd=decay_heat.total_fraction,
                fixed=[f for f in fams if f['family'].carrier == 'fixed'],
                salt=[f for f in fams if f['family'].carrier == 'salt'],
                n_emitter=n*sum(1 for f in fams if f['family'].carrier == 'salt'))


class Omega:
    """The decay-heat block at one omega: thermal and emitter rows of the
    augmented system z = (dx, theta, e_1..e_K) (e_k the outlet-edge
    unknowns of the k-th salt family, emitter_transport._Block 'plug_linear').

    A the open-loop block, B_T the feedback's state columns, Tb the
    thermal rows without any power term (the feedback's direct term
    included in neither)."""

    def __init__(self, ds: dict, w: float, A, B_T, Tb):
        self.ds = ds
        self.w = float(w)
        s = 1j*self.w
        n, nT = ds['n'], ds['nT']
        dx = ds['dx']
        self.Dinv = sp.diags(1.0/dx, 0, format='csr')
        Ds = sp.diags(dx, 0, format='csr')
        Nsum = ds['Nsum']
        gam, fd = ds['gamma'], ds['fd']
        # prompt part and fixed families: the exact local factor
        fx = [f['f']*f['lam']/(f['lam']+s) for f in ds['fixed']]
        self.a = (1.0-fd)+sum(fx)
        a_s = gam*(1.0-fd)+sum(f['gk']*v for f, v in zip(ds['fixed'], fx))
        a_g = (1.0-gam)*(1.0-fd)+sum((1.0-f['gk'])*v for f, v in zip(ds['fixed'], fx))
        top = a_s*Nsum
        bot = a_g*Nsum
        self.blocks, self.Y_P, self.Y_e, self.F, self.Dep_e = [], [], [], [], []
        for fam in ds['salt']:
            blk = _et._Block(ds['system'], fam['lam'], fam['r'], self.w, TRANSPORT)
            Ap = (sp.diags(blk.avg_p, 0)+sp.diags(blk.lin_q, 0)@blk.R).tocsr()
            sh = sp.csr_matrix((np.concatenate([np.ones(n-1, dtype=complex), [blk.H]]),
                                (np.concatenate([np.arange(1, n), [0]]),
                                 np.concatenate([np.arange(n-1), [n-1]]))), shape=(n, n))
            # deposition lambda Nsum (dx Nbar), Nbar = Ap P + p1 shift(e), P = f dp/dx
            yP = (fam['lam']*fam['f'])*(Nsum@Ds@Ap@self.Dinv)
            ye = fam['lam']*(Nsum@Ds@sp.diags(blk.p1, 0)@sh)
            top = top+fam['gk']*yP
            bot = bot+(1.0-fam['gk'])*yP
            self.blocks.append(blk)
            self.Y_P.append(yP.tocsr())
            self.Y_e.append(ye.tocsr())
            self.F.append((fam['f']*(blk.forcing_matrix()@self.Dinv)).tocsr())
            self.Dep_e.append(sp.vstack([sp.diags(ds['gs']*fam['gk'], 0)@ye,
                                         sp.diags(ds['gg']*(1.0-fam['gk']), 0)@ye],
                                        format='csr'))
        self.Dep0 = sp.vstack([sp.diags(ds['gs'], 0)@top, sp.diags(ds['gg'], 0)@bot],
                              format='csr')
        self.A, self.B_T, self.Tb = A, B_T, Tb
        self.T = sp.csc_matrix(Tb-self.Dep0@ds['Ec'], dtype=complex)
        self.coupling = sp.csc_matrix(-(self.Dep0@ds['Pc']), dtype=complex)
        self._Z = None
        self.n_state = ds['N']
        self.n_thermal = 2*nT

    @property
    def Z(self) -> sp.csc_matrix:
        """The augmented matrix [[A, B_T, 0], [-Dep0 Pc, Tb - Dep0 Ec, -Dep_e],
        [-F Pc, -F Ec, op]] (built on first use)."""
        if self._Z is None:
            if self.A is None or self.B_T is None:
                raise ValueError('internal: the decay-heat block was built without A and B_T')
            ds = self.ds
            K = len(self.blocks)
            row_th = [self.coupling, self.T]+[-d for d in self.Dep_e]
            rows = [[self.A, self.B_T]+[None]*K, row_th]
            for k, blk in enumerate(self.blocks):
                r = [-(self.F[k]@ds['Pc']), -(self.F[k]@ds['Ec'])]+[None]*K
                r[2+k] = blk.op
                rows.append(r)
            self._Z = sp.csc_matrix(sp.bmat(rows, format='csc'), dtype=complex)
        return self._Z

    def rhs(self, b, bT_inlet, dm_c) -> np.ndarray:
        """(b_m, Dep0 dm + inlet row, f F D^-1 dm per salt family)."""
        dm_c = np.asarray(dm_c, dtype=complex)
        parts = [np.asarray(b, dtype=complex),
                 self.Dep0@dm_c+np.asarray(bT_inlet, dtype=complex)]
        parts += [F@dm_c for F in self.F]
        return np.concatenate(parts)

    def split(self, z):
        N, nT2 = self.n_state, self.n_thermal
        n = self.ds['n']
        es = [z[N+nT2+k*n:N+nT2+(k+1)*n] for k in range(len(self.blocks))]
        return z[:N], z[N:N+nT2], es

    def cell_power(self, dx_state, theta, dm_c) -> np.ndarray:
        """dp (n,): the fission-power fraction of each cell."""
        return self.ds['Pc']@dx_state+self.ds['Ec']@theta+np.asarray(dm_c, dtype=complex)

    def deposited(self, z, dm_c) -> complex:
        """dP_dep/P0: the power deposited in the core (prompt part, fixed
        and salt families)."""
        dx_state, theta, es = self.split(z)
        dp = self.cell_power(dx_state, theta, dm_c)
        node = self.a*(self.ds['Nsum']@dp)
        for yP, ye, e in zip(self.Y_P, self.Y_e, es):
            node = node+yP@dp+ye@e
        return complex(node.sum())

    def solve_augmented(self, rhss) -> list:
        """Route 'augmented': one splu of Z, every right side refined by
        REFINE_STEPS steps on the same factors in residual-correction form
        z <- z + Z^-1 (r - Z z), the residual in double-double
        (refined_solve, residual_dd). A plain-double residual leaves
        componentwise backward errors of 1e-11 to 1e-9 in the emitter rows
        of fast salt families at the inlet cells (MSRE, M = 4096), however
        many steps (card P4-fix1, owner 2026-11-17). The path without decay
        heat keeps its single plain step."""
        from scipy.sparse.linalg import splu
        Z = self.Z
        lu = splu(Z)
        res = DDResidual(Z)
        return [refined_solve(lu, Z, r, res) for r in rhss]

    def loop_parts(self, lu_A) -> dict:
        """Route 'loop' pieces: X_T = A^-1 B_T, the dense deposition map Dep
        (2 n_T x n; each salt family's e = E_k dp by its cyclic recursion),
        S = Tb - Dep (Ec - Pc X_T)."""
        ds = self.ds
        X_T = lu_A.solve(self.B_T.toarray())
        Dep = self.Dep0.toarray().astype(complex)
        E = []
        for blk, F, De in zip(self.blocks, self.F, self.Dep_e):
            Ek = blk.solver().solve(F.toarray())
            E.append(Ek)
            Dep = Dep+De@Ek
        S = self.Tb.toarray()-Dep@(ds['Ec'].toarray()-ds['Pc']@X_T)
        return dict(X_T=X_T, Dep=Dep, E=E, S=S)

    def solve_loop(self, lu_A, parts_list, X_ms=None) -> list:
        """Route 'loop': parts_list of (b, bT_inlet, dm_c); X_m = A^-1 b,
        theta = S^-1 (Dep (Pc X_m + dm) + inlet), dx = X_m - X_T theta,
        e_k = E_k dp."""
        ds = self.ds
        lp = self.loop_parts(lu_A)
        out = []
        for j, (b, bT, dm_c) in enumerate(parts_list):
            X_m = lu_A.solve(np.asarray(b, dtype=complex)) if X_ms is None else X_ms[j]
            dm_c = np.asarray(dm_c, dtype=complex)
            th = np.linalg.solve(lp['S'], lp['Dep']@(ds['Pc']@X_m+dm_c)+np.asarray(bT))
            dxs = X_m-lp['X_T']@th
            dp = self.cell_power(dxs, th, dm_c)
            out.append(np.concatenate([dxs, th]+[Ek@dp for Ek in lp['E']]))
        return out

    def thermal_subsystem(self):
        """The thermal and emitter rows on (theta, e) alone (the feedback's
        zero short-circuit: the neutron state given)."""
        K = len(self.blocks)
        rows = [[self.T]+[-d for d in self.Dep_e]]
        for k, blk in enumerate(self.blocks):
            r = [-(self.F[k]@self.ds['Ec'])]+[None]*K
            r[1+k] = blk.op
            rows.append(r)
        return sp.csc_matrix(sp.bmat(rows, format='csc'), dtype=complex)

    def thermal_rhs(self, x_state, bT_inlet, dm_c) -> np.ndarray:
        dp = self.ds['Pc']@x_state+np.asarray(dm_c, dtype=complex)
        return np.concatenate([self.Dep0@dp+np.asarray(bT_inlet, dtype=complex)]
                              + [F@dp for F in self.F])


def kernel_record(ds: dict, steady_st: dict | None) -> dict:
    return dict(used=True, families=[f.describe() for f in ds['decay_heat'].families],
                total_fraction=ds['fd'], definition=DEFINITION, transport=TRANSPORT,
                loop_heat=LOOP_HEAT, equilibrium=EQUILIBRIUM, source=ds['decay_heat'].source,
                n_emitter_unknowns=ds['n_emitter'],
                layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                        'Gamma_0..Gamma_{n_T-1}, e_1..e_K per cell) (e_k the outlet-edge '
                        'stored heat of the k-th salt family, plug_linear rows)'),
                deposited_power=('dP_dep/P0: the power deposited in the core, (1 - f_d) dP + '
                                 'sum_fixed f lambda/(lambda + s) dP + sum_salt lambda int h dx; '
                                 'power stays the fission power'),
                steady=(None if steady_st is None else steady_record(steady_st)))


def zero_record(decay_heat: DecayHeat) -> dict:
    return dict(used=False, reason='every power_fraction is exactly 0.0: the path without decay '
                                   'heat (bit for bit)',
                families=[f.describe() for f in decay_heat.families],
                source=decay_heat.source)


__all__ = ['HeatFamily', 'DecayHeat', 'from_yaml', 'family_field', 'steady', 'check_system',
           'FORMAT', 'CARRIERS', 'TRANSPORT']
