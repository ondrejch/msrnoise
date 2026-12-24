"""Born-type TFM kinetics operator (TFM-C P2a).

States are ``(g, d)``: birth group ``g`` of a grouping of the born types
(``'family'``: the C + 1 types; ``'pooled'``: prompt-born and delayed-born;
``'blind'``: one group) and mesh bin ``d`` with births in that group
(``s_g[d] > 0``). States are ordered group-major, bins ascending, as
``tools/tfm_b_p3.grouped_operator``. Production types are ``i = 0``
(nu-fission minus the delayed production, clipped at 0) and ``i = 1..C``
(delayed family i). The operator is

    K(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F_i[d, b](s),

``G_i^(h)[d, b] = sum_{j in h} prod[i, j, d, b] / s_h[b]`` (production of
type i in d per birth of group h in b), ``H_0 = 1``,
``H_f = lambda_f/(lambda_f + s)`` and ``F_i`` the element kernel of
production type i (:mod:`msrnoise.tfm.kernels`). Normalization
``'critical'`` (default) divides by the computed Perron root k of
``K0 = sum_i G_i``; ``sum M`` is recorded beside it and never used (k
equals it only without status-3 columns). ``'none'`` divides by 1
(identity tests). ``x0`` is the right Perron vector at unit birth rate
(``sum x0 = 1``) and ``psi`` the left one with ``psi^T x0 = 1``. The
operator refines the eigensolver's right vector by one inverse-iteration
step in residual-correction form (:func:`perron`, ``refine=1``; x0 and,
with flow, x0_static; TASK-20261012-04 P8a): LAPACK's vector can carry a
componentwise null residual ``rho0 = max_i |(I - K0/k) x0|_i /
(|I - K0/k| |x0|)_i`` far above eps in components small against its
maximum (1.5e-12 on an MSRE replica, in a state at 1.6e-5 of the
maximum), and the near-DC deflated solve of :mod:`msrnoise.tfm.frequency`,
which assumes ``(I - K0/k) x0 = 0``, inherits it as its backward error,
so its fallback to the plain LU decided the low-omega path. After the
step rho0 is ~1e-15; x0 moves by ~5e-15 of its maximum and k by ~2e-16
relative. psi is renormalized, not refined.

K0 is accumulated exactly as ``tools/tfm_b_p3.grouped_operator`` sums it
(running sums in (i, j) order, then the division by ``s_h``; bitwise equal
on equal inputs), without the ``(C+1)^2 n^2`` production array.

Stated assumption (recorded, registered in P5): the production kernel
``F_i[d, b]`` does not depend on the born type h of the birth; no
born-type-resolved production moments exist (TFM_NORMALIZATION_ORIENTATION
section 11.4: delayed-born absorption mean times 7.9e-5 .. 1.44e-4 s against
1.372e-4 s prompt-born). It is the default, ``born_kernels='independent'``,
and recorded only there. TASK-20261121-03 P1c: ``born_kernels='resolved'``
removes it with the born-type moment tallies of the P1a/P1b tally sets
(``MomentSet.born_type``): F_i^(h)[d, b] per born group h
(:data:`BORN_KERNELS_DEFINITION`; elements keyed ``h n^2 + d n + b``); a
fixed-source kernel then applies to the prompt-born group only and must
declare ``born: 'prompt'`` (which, under 'independent', restricts it the
same way). Grouping 'blind' has one born group: 'resolved' equals
'independent' bit for bit.

Absorption (P2b, :class:`AbsorptionData`): with the born-type absorption
moments (``bt_absorption_mom``, TFM-B P3 mesh A, or ``from_arrays(...,
absorption=)``) the operator carries the absorption per birth
``Ab^(h)[d, b] = sum_{t in h} mom[t, 0, d, b] / s_h[b]`` on its states, for
the closure-B absorption mode and the absorption detector. It is not
divided by k: the critical normalization rescales production only.

Kinetics parameters in two conventions (both recorded with their
difference):

* ``'p3'``: ``tools/tfm_b_p3.resolved_parameters`` (beta over the active
  columns, birth-fraction weighted; Lambda_TFM from moment rows summed over
  all births, status-3 included), for identity with the TFM-B record;
* ``'operator'``: ``beta_f = psi^T G_f x0 / k``,
  ``Lambda_c = psi^T (sum_i G_i o T_i) x0 / k`` with ``T_i`` the declared
  means of the kernel actually used (``o`` elementwise). The low-frequency
  residue is ``psi^T K1 x0 = Lambda_c + sum_f beta_f/lambda_f``,
  ``K1 = -dK/ds(0)``. ``Lambda_c = k Lambda_TFM`` when x0 is proportional
  to the birth fraction.

Flowing fuel (TASK-20261012-04 P5, ``from_arrays(..., flow=)``,
``build_operator(..., flow=)``): with a :class:`~msrnoise.tfm.flow.
FlowNetwork` the precursors made in bin d emit in bin d' through the
emission operator ``E_f(s)[d', d]`` (:mod:`msrnoise.tfm.flow`) instead of
``H_f(s) delta(d', d)``:

    K_flow(s)[(g(f), d'), (h, b)] = (1/k) sum_d E_f(s)[d', d] G_f^(h)[d, b] F_f[d, b](s),

the prompt block unchanged. ``E_f`` is restricted to the active states of
the receiving group g(f) (rows and columns); emission into bins without a
state of g(f) is dropped and its share of the steady delayed emission is
recorded, and refused above :data:`msrnoise.tfm.flow.NO_COLUMN_SHARE_MAX`
(1e-3). k, x0 and psi are the Perron pair of ``K_flow(0)`` (``k_flow``);
``k_static``, ``x0_static``, ``psi_static`` are those of the static K0 of
the same columns, and ``1/k_flow - 1/k_static`` is the circulation
reactivity loss. ``dA(s) = (1/k)[G_0 o (1 - F_0) + sum_f E_f(0) (G_f o (1 -
F_f)) + (E_f(0) - E_f(s)) (G_f o F_f)]`` with the network's
cancellation-free difference; ``K1 = (1/k)[G_0 o T_0 + sum_f (E_f(0) (G_f
o T_f) - E_f'(0) G_f)]``; ``beta_f = psi^T E_f(0) G_f x0 / k`` and the delay
part ``psi^T (-E_f'(0)) G_f x0 / k`` (operator convention); the P3
convention is the static operator's. ``H(s)`` returns emission operators
for the delayed types (acting on state vectors, :meth:`TFMOperator.emit`),
and the per-entry ``entry_values(s, 'HF' | 'D')`` is refused. Flow needs a
dense operator (``n_states <= DENSE_MAX_STATES``). ``flow=None`` (the
default) is the static operator, bit for bit.

Replaced delayed-born columns (TASK-20261012-04 P7b, card W3;
``from_arrays(..., delayed_columns=)``, ``build_operator(...,
delayed_columns=)``): a :class:`DelayedColumns` (the per-birth production
of one delayed-born birth, per production type, from uniform-in-fuel
fixed-source runs, :func:`msrnoise.tfm.validate.bind_delayed_columns`)
replaces the delayed-born columns of the pooled grouping (owner Q35: pooled
only):

    G_i^(1)[d, b] = columns[i, d, b]     (not divided by eigen births)

for every production type i and every bin b with a column. The delayed-born
states are exactly the bins with a column (with or without eigen
delayed-born births there); a bin with eigen delayed-born births and no
column is refused. Prompt-born columns stay the eigen ones. A replaced
element (i, d, b) takes its own time kernel (owner Q34) of the kernel
policy's first form (two_moment, gamma or exponential; the policy must use
these forms only) from the columns' moments of that element (M1/M0, and
c2 = M0 M2/M1^2 - 1 from the same moments whatever ``shape_source`` says;
directly tallied, kappa = 1; the total moments where the type's own lack a
positive M0 and M1), so the born-type independence assumption holds for
the prompt-born columns only. The P3-convention production rows weight a
replaced column by the eigen birth fraction of its bin. ``delayed_columns
=None`` (the default) is the eigen operator, bit for bit. Refused with the
key: another grouping, a type-blind export, a fixed-source kernel, a
binned (or non-moment) kernel policy and ``delayed_kernel='instantaneous'``
(owner 2026-10-23); absorption data are not carried (the
columns replace production only), so the absorption mode and detector are
refused.

Pure numpy/scipy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kernels as kn
from .layout import TFMDataError

GROUPING_NAMES = ('family', 'pooled', 'blind')
NORMALIZATIONS = ('critical', 'none')
DELAYED_KERNELS = ('element', 'instantaneous')
SHAPE_SOURCES = ('own', 'pooled')
DEFAULT_POLICY = 'two_moment'
DEFAULT_BINNED_POLICY = 'binned_moment>two_moment'
EIGEN_FORMS = ('two_moment', 'gamma', 'exponential')
ABSORPTION_KERNELS = ('two_moment', 'gamma', 'exponential')    # absorption-detector kernel forms
# Dense LU (and dense assembly) up to DENSE_MAX_STATES states, scipy sparse
# LU (splu) above. Mesh A pooled: 52 states; R1 pooled: ~1254; R1 family:
# ~4400 (sparse).
DENSE_MAX_STATES = 3000
# Perron pair: dense LAPACK eig up to PERRON_DENSE_MAX states, ARPACK above
# (deterministic starts, verified, refined by the two-sided Rayleigh
# quotient; dense fallback while K0 is held dense).
PERRON_DENSE_MAX = 2500
K0_DENSE_MAX = 6000
PERRON_RESIDUAL_MAX = 1e-9
STATUS_CODES = {0: 'none', 1: 'sampled', 2: 'empty', 3: 'dropped'}
BORN_TYPE_ASSUMPTION = (
    'the production kernel F_i[d, b] does not depend on the born type h of the birth: no '
    'born-type-resolved production moments exist (TFM_NORMALIZATION_ORIENTATION 11.4: '
    'delayed-born absorption mean times 7.9e-5 .. 1.44e-4 s against 1.372e-4 s prompt-born)')
BORN_KERNELS = ('independent', 'resolved')     # TASK-20261121-03 P1c
BORN_SLICES = ('own', 'total')                 # 'total': the identity hook (card L-2)
FIXED_SOURCE_BORN = ('prompt',)
BORN_KERNELS_DEFINITION = (
    "born_kernels 'resolved' (TASK-20261121-03 P1c, card item 2): the element kernel "
    'F_i^(h)[d, b] of production type i in columns of born group h takes its moments (the '
    "mean and, per shape_source, the c2 shape: 'own' the replica's slice, 'pooled' the pooled "
    "replicas' slice) from the born-group-h slice of the born-type moment tallies (the sum of "
    "the group's born types: prompt production from bt_prompt_nu_fission_mom, delayed family "
    'f from bt_delayed_nu_fission_mom where tallied, else the family-summed clip(bt_nu - '
    'bt_prompt), shared by the families, with its cancellation factor); where the slice of an '
    'element has M0 <= 0 or M1 <= 0 the element takes the independent (born-type-summed) '
    'moments of that type (and their total-moment fallback). A fixed-source kernel applies to '
    'the prompt-born group only (born: prompt). Grouping blind: one born group, identical to '
    "'independent'.")
APPLICABILITY = 'solid_fuel_workflow_verification'
FLOW_APPLICABILITY = 'msr_flowing_fuel_model'    # card D9: flowing operators (a model)


def groupings(n_families: int = 6) -> dict:
    """The born-type groupings for C families (born types 0..C)."""
    c = int(n_families)
    return {'family': [[t] for t in range(c + 1)],
            'pooled': [[0], list(range(1, c + 1))],
            'blind': [list(range(c + 1))]}


# --------------------------------------------------------- tools reimplementation

def production_by_type(nu_bt, de_bt):
    """prod[i, j, d, b]: production of type-i births in d by type-j births in
    b (type 0 = nu-fission - sum_f delayed, clipped at 0; i >= 1 = delayed
    family i), the stationarity birth fractions s[i, d] and the most negative
    raw prompt element (clipped). nu_bt (T, n, n) = bt_nu_fission,
    de_bt (T, n, n, C) = bt_delayed_nu_fission (T = C + 1 born types). As
    ``tools/tfm_b_p3.production_by_type``; materializes prod (the operator
    itself never does)."""
    nu = np.asarray(nu_bt, dtype=float)
    de = np.asarray(de_bt, dtype=float)
    c = de.shape[3]
    n = nu.shape[1]
    prod = np.empty((c + 1, nu.shape[0], n, n))
    prompt = nu - de.sum(axis=3)
    prod[0] = np.clip(prompt, 0.0, None)
    for i in range(1, c + 1):
        prod[i] = de[..., i - 1]
    row = prod.sum(axis=(1, 3))
    if not row.sum() > 0:
        raise TFMDataError('total born-type production is not positive')
    return prod, row / row.sum(), float(min(prompt.min(), 0.0))


def grouped_operator(prod, s, groups) -> dict:
    """The grouped generation operator K0 = sum_i G_i on the active states,
    with the state structure, as ``tools/tfm_b_p3.grouped_operator``:
    K[g<-h][d, b] = sum_{j in h} sum_{i in g} prod[i, j, d, b] / s_h[b] on
    states with s_g[d] > 0. Column status per (h, b): 0 none, 1 sampled,
    2 empty, 3 dropped."""
    prod = np.asarray(prod, dtype=float)
    s = np.asarray(s, dtype=float)
    ng, n = len(groups), s.shape[1]
    pg = np.stack([np.stack([prod[np.ix_(gi, hj)].sum(axis=(0, 1)) for hj in groups])
                   for gi in groups])
    gmap = np.empty(prod.shape[0], dtype=int)
    for g, members in enumerate(groups):
        gmap[members] = g
    sg = np.stack([s[m].sum(axis=0) for m in groups])
    act = sg > 0
    colsum = pg.sum(axis=(0, 2))
    status = np.zeros((ng, n), dtype=np.int8)
    status[act & (colsum > 0)] = 1
    status[act & ~(colsum > 0)] = 2
    status[~act & (colsum > 0)] = 3
    idx = [np.flatnonzero(act[g]) for g in range(ng)]
    off = np.concatenate([[0], np.cumsum([len(i) for i in idx])]).astype(int)
    k = np.zeros((off[-1], off[-1]))
    for g in range(ng):
        for h in range(ng):
            k[off[g]:off[g + 1], off[h]:off[h + 1]] = (pg[g, h][np.ix_(idx[g], idx[h])]
                                                       / sg[h][idx[h]][None, :])
    return {'K': k, 'groups': [list(g) for g in groups], 'gmap': gmap, 'sg': sg, 'act': act,
            'idx': idx, 'off': off, 'status': status, 'n_states': int(off[-1])}


def moment_rows(total_mom, delayed_rows) -> np.ndarray:
    """rows[m, i, d]: time-moment m rows of type-i production in d summed
    over all births (status-3 columns included): type 0 = total - delayed,
    type f = delayed family f. total_mom (3, n, n) (dest, born);
    delayed_rows (3, n, C) (A: delayed_nu_fission_mom summed over born;
    R1: r1_delayed_nu_fission_rowmom). As ``tools/tfm_b_p3.moment_rows``."""
    tot = np.asarray(total_mom, dtype=float).sum(axis=2)
    dl = np.asarray(delayed_rows, dtype=float)
    rows = np.empty((tot.shape[0], dl.shape[2] + 1, tot.shape[1]))
    rows[:, 0] = tot - dl.sum(axis=2)
    rows[:, 1:] = dl.transpose(0, 2, 1)
    return rows


# ------------------------------------------------------------------ moments

@dataclass
class MomentSet:
    """Time moments M0..M2 of the production types on mesh elements
    (dest, born): the eigenvalue-moment kernel inputs.

    prompt: (3, n, n), type-0 production (the prompt-nu-fission score);
    delayed: (3, n, n, C) per family, or (3, n, n) shared by every family
    (R1: derived as total - prompt); total: (3, n, n) total production (used
    where a type's own moments are missing); delayed_origin 'tallied' or
    'derived'; delayed_kappa: (n, n) cancellation factor of derived delayed
    moments (largest total/derived moment ratio)."""
    prompt: np.ndarray
    delayed: np.ndarray
    total: np.ndarray | None = None
    delayed_origin: str = 'tallied'
    delayed_kappa: np.ndarray | None = None
    label: str = ''
    derived_rows_check: dict = field(default_factory=dict)
    # TASK-20261121-03 P1c: born-type moments {'prompt': (T, 3, n, n), 'total': (T, 3, n, n),
    # 'delayed': (T, 3, n, n, C) or None}; None without born_kernels 'resolved'
    born_type: dict | None = None
    # a fixed-source substitution of the prompt-born slice (verification.kernel_check under
    # born_kernels 'resolved'): {'ok': (n, n) mask, 'm': (3, n, n), 'types': born types}
    born_fixed_source: dict | None = None

    def for_type(self, i: int):
        """(moments (3, n, n), kappa or None) of production type i."""
        if i == 0:
            return self.prompt, None
        d = self.delayed
        m = d[..., i - 1] if d.ndim == 4 else d
        return m, (self.delayed_kappa if self.delayed_origin == 'derived' else None)

    def shared_delayed(self) -> bool:
        return self.delayed.ndim == 3

    def scaled(self, c: float) -> 'MomentSet':
        """Every moment times c (scale-invariance checks)."""
        bt = None if self.born_type is None else {
            k: (None if v is None else v * c) for k, v in self.born_type.items()}
        return MomentSet(self.prompt * c, self.delayed * c,
                         None if self.total is None else self.total * c, self.delayed_origin,
                         self.delayed_kappa, self.label, dict(self.derived_rows_check), bt)

    def born_group(self, members) -> 'MomentSet':
        """The born-group slice (TASK-20261121-03 P1c): the born-type moments summed over
        the group's born types ``members`` (running sums in member order) as a MomentSet of
        the type-level layout; delayed moments tallied per family where the born-type delayed
        moments exist, else derived from the slice's total and prompt moments
        (:func:`derive_delayed_moments`). ``total`` is the slice's total. A
        ``born_fixed_source`` substitution applies when ``members`` lie within its types."""
        bt = self.born_type
        if bt is None:
            raise TFMDataError('born-group slices need the born-type moment tallies')
        members = [int(t) for t in members]

        def ssum(a):
            acc = None
            for t in members:
                acc = np.array(a[t], dtype=float) if acc is None else acc + a[t]
            return acc
        prompt, total = ssum(bt['prompt']), ssum(bt['total'])
        if bt.get('delayed') is not None:
            delayed, origin, kappa = ssum(bt['delayed']), 'tallied', None
        else:
            delayed, kappa = derive_delayed_moments(total, prompt)
            origin = 'derived'
        out = MomentSet(prompt, delayed, total, origin, kappa,
                        label=f'{self.label}:born{members}')
        return _apply_born_fixed_source(out, members, self.born_fixed_source)

    def type_level_for_group(self, members) -> 'MomentSet':
        """The type-level moments as the slice of a born group (the identity hook
        ``born_slices='total'``), with the ``born_fixed_source`` substitution."""
        out = MomentSet(self.prompt, self.delayed, self.total, self.delayed_origin,
                        self.delayed_kappa, label=f'{self.label}:total-for-born{list(members)}')
        return _apply_born_fixed_source(out, members, self.born_fixed_source)


def _apply_born_fixed_source(ms: MomentSet, members, sub) -> MomentSet:
    """``ms`` with the fixed-source moments on the substitution's elements when the born
    group ``members`` lies within its types (else ``ms``)."""
    if sub is None or not set(int(t) for t in members) <= set(sub['types']):
        return ms
    ok, fm = sub['ok'], sub['m']
    d = ms.delayed
    delayed = np.where(ok[None, :, :, None], fm[..., None], d) if d.ndim == 4 \
        else np.where(ok[None], fm, d)
    kappa = None if ms.delayed_kappa is None else np.where(ok, 1.0, ms.delayed_kappa)
    return MomentSet(np.where(ok[None], fm, ms.prompt), delayed,
                     None if ms.total is None else np.where(ok[None], fm, ms.total),
                     ms.delayed_origin, kappa, label=f'fixed_source_slice({ms.label})')


def derive_delayed_moments(total, prompt):
    """Family-summed delayed element moments total - prompt (clipped at 0)
    and the per-element cancellation factor kappa = max_n M_total,n /
    M_derived,n over the moments with a positive derived value (>= 1)."""
    t = np.asarray(total, dtype=float)
    p = np.asarray(prompt, dtype=float)
    d = np.clip(t - p, 0.0, None)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(d > 0, t / np.where(d > 0, d, 1.0), 1.0)
    return d, np.maximum(np.max(ratio, axis=0), 1.0)


def born_type_moments(ds, mesh: str = 'A') -> dict:
    """The born-type moment tallies of an export on one mesh (TASK-20261121-03 P1a/P1b
    tally sets): {'prompt', 'total' (T, 3, n, n), 'delayed' (T, 3, n, n, C) or None (R1:
    not tallied)}. TFMDataError when the export has none."""
    if not (ds.has('bt_nu_fission_mom', mesh) and ds.has('bt_prompt_nu_fission_mom', mesh)):
        raise TFMDataError(f"{ds.label}: born_kernels 'resolved' needs the born-type moment "
                           f'tallies on mesh {mesh} (bt_nu_fission_mom, bt_prompt_nu_fission_mom; '
                           "tally sets 'p3bt' / 'full-bt'), which this export does not carry")
    return {'prompt': np.asarray(ds.load('bt_prompt_nu_fission_mom', mesh), dtype=float),
            'total': np.asarray(ds.load('bt_nu_fission_mom', mesh), dtype=float),
            'delayed': (np.asarray(ds.load('bt_delayed_nu_fission_mom', mesh), dtype=float)
                        if ds.has('bt_delayed_nu_fission_mom', mesh) else None)}


def moment_set(ds, mesh: str = 'A', *, born_types: bool = False) -> MomentSet:
    """The kernel moments of a TFM-B eigenvalue export on one mesh: prompt
    = prompt_nu_fission_mom, total = nu_fission_mom; delayed per family where
    the export tallies element moments (delayed_nu_fission_mom, mesh A), else
    family-summed total - prompt (clipped, difference-derived, shared by all
    families: R1). The derived rows are compared with
    r1_delayed_nu_fission_rowmom when present (recorded). born_types
    (TASK-20261121-03 P1c): also the born-type moments (:func:`born_type_moments`,
    ``MomentSet.born_type``) for born_kernels 'resolved'."""
    bt = born_type_moments(ds, mesh) if born_types else None
    out = _moment_set(ds, mesh)
    out.born_type = bt
    return out


def _moment_set(ds, mesh: str) -> MomentSet:
    prompt = np.asarray(ds.load('prompt_nu_fission_mom', mesh), dtype=float)
    total = np.asarray(ds.load('nu_fission_mom', mesh), dtype=float)
    if ds.has('delayed_nu_fission_mom', mesh):
        delayed = np.asarray(ds.load('delayed_nu_fission_mom', mesh), dtype=float)
        return MomentSet(prompt, delayed, total, 'tallied', None, label=f'{ds.label}:{mesh}')
    delayed, kappa = derive_delayed_moments(total, prompt)
    check = {}
    if ds.has('delayed_nu_fission_rowmom', mesh):
        rowmom = np.asarray(ds.load('delayed_nu_fission_rowmom', mesh), dtype=float)
        got = delayed.sum(axis=2)                     # (m, d)
        ref = rowmom.sum(axis=2)
        for m in range(3):
            check[f'M{m}_rows_max_rel_absmax'] = float(np.max(np.abs(got[m] - ref[m]))
                                                       / np.max(np.abs(ref[m])))
            check[f'M{m}_total_rel'] = float(abs(got[m].sum() / ref[m].sum() - 1.0))
        check['kappa_max'] = float(kappa.max())
        check['definition'] = ('derived delayed rows sum_b clip(M_total - M_prompt) against '
                               'the delayed_nu_fission_rowmom rows summed over families: max '
                               'row difference over the abs-max row, and the totals')
    return MomentSet(prompt, delayed, total, 'derived', kappa, label=f'{ds.label}:{mesh}',
                     derived_rows_check=check)


def pool_moment_sets(sets) -> MomentSet:
    """Pooled shape moments of a replica set: the sums of the replicas'
    moments (ratio-of-sums c2; the leave-one-out pool omits one replica).
    Derived delayed moments are re-derived from the pooled total and prompt
    moments."""
    sets = list(sets)
    if not sets:
        raise ValueError('no moment sets to pool')
    prompt = sum(m.prompt for m in sets)
    total = None if any(m.total is None for m in sets) else sum(m.total for m in sets)
    if any(m.born_type is not None for m in sets):     # TASK-20261121-03 P1c
        out = pool_moment_sets([MomentSet(m.prompt, m.delayed, m.total, m.delayed_origin,
                                          m.delayed_kappa, m.label) for m in sets])
        out.born_type = _pool_born_types(sets)
        return out
    if all(m.delayed_origin == 'derived' for m in sets) and total is not None:
        delayed, kappa = derive_delayed_moments(total, prompt)
        return MomentSet(prompt, delayed, total, 'derived', kappa,
                         label=f'pooled({len(sets)})')
    if any(m.delayed_origin == 'derived' for m in sets):
        raise ValueError('cannot pool tallied with derived delayed moments')
    return MomentSet(prompt, sum(m.delayed for m in sets), total, 'tallied', None,
                     label=f'pooled({len(sets)})')


def _pool_born_types(sets) -> dict | None:
    """Summed born-type moments of moment sets that all carry them (else None)."""
    if any(m.born_type is None for m in sets):
        return None
    out = {}
    for k in ('prompt', 'total', 'delayed'):
        vals = [m.born_type.get(k) for m in sets]
        out[k] = None if any(v is None for v in vals) else sum(vals)
    return out


# ------------------------------------------------- replaced delayed-born columns

DELAYED_COLUMNS_DEFINITION = (
    'replaced delayed-born columns (TASK-20261012-04 P7b, W3): G_i^(1)[d, b] = columns[i, d, b], '
    'the production of type i in dest d per delayed-born birth in born bin b (type 0: '
    'nu-fission minus the delayed families, clipped at 0; type f: delayed family f), from '
    'uniform-in-fuel fixed-source kernels (per-birth arrays = tally / source share); not '
    'divided by eigen births; the delayed-born states are the bins with a column; each '
    'replaced element has its own time kernel from the columns\' moments (owner Q34)')


@dataclass
class DelayedColumns:
    """Replaced delayed-born columns on one mesh (module docstring; card
    TASK-20261012-04 P7b W3), per birth.

    columns (C + 1, n, n): production of type i in dest d per delayed-born
    birth in born bin b (type 0 prompt production, types 1..C the delayed
    families); moments (C + 1, 3, n, n): their time moments M0..M2 (type 0
    from the prompt-nu-fission moments); total_moments (3, n, n): the
    nu-fission moments (the fallback of elements whose type moments lack a
    positive M0 and M1); bins: the born bins with a column (sorted, unique;
    every column outside them is zero). Arrays are finite and nonnegative
    and are kept as read-only copies. label and record describe the source
    (the binding's set, mesh and kernels)."""
    columns: np.ndarray
    moments: np.ndarray
    total_moments: np.ndarray
    bins: np.ndarray
    label: str = ''
    record: dict = field(default_factory=dict)

    def __post_init__(self):
        cols = np.array(self.columns, dtype=float)
        mom = np.array(self.moments, dtype=float)
        tot = np.array(self.total_moments, dtype=float)
        bins = np.array(self.bins, dtype=np.int64).ravel()
        if cols.ndim != 3 or cols.shape[1] != cols.shape[2] or cols.shape[0] < 2:
            raise ValueError('delayed columns must be (C + 1, n, n) with C >= 1')
        t, n = cols.shape[0], cols.shape[1]
        if mom.shape != (t, 3, n, n) or tot.shape != (3, n, n):
            raise ValueError(f'delayed-column moments must be {(t, 3, n, n)} and total moments '
                             f'{(3, n, n)}, got {mom.shape} and {tot.shape}')
        if not bins.size or np.any(np.diff(bins) <= 0) or bins[0] < 0 or bins[-1] >= n:
            raise ValueError('delayed-column bins must be sorted, unique and on the mesh')
        for name, arr in (('columns', cols), ('moments', mom), ('total moments', tot)):
            if not np.all(np.isfinite(arr)):
                raise TFMDataError(f'delayed columns: {name} are not finite')
            if arr.size and float(arr.min()) < 0.0:
                raise TFMDataError(f'delayed columns: {name} are negative (min '
                                   f'{float(arr.min()):.3e})')
        mask = np.zeros(n, dtype=bool)
        mask[bins] = True
        if np.any(cols[:, :, ~mask] != 0) or np.any(mom[..., ~mask] != 0):
            raise TFMDataError('delayed columns: nonzero entries in born bins without a column')
        for arr in (cols, mom, tot, bins, mask):
            arr.flags.writeable = False
        self.columns, self.moments, self.total_moments, self.bins = cols, mom, tot, bins
        self.mask = mask
        self.record = dict(self.record)

    @property
    def n_bins(self) -> int:
        return int(self.columns.shape[1])

    @property
    def n_families(self) -> int:
        return int(self.columns.shape[0] - 1)

    @classmethod
    def from_per_birth(cls, nu, delayed, prompt_moments, delayed_moments, total_moments, bins,
                       *, label: str = '', record: dict | None = None) -> 'DelayedColumns':
        """The columns of per-birth tallies on one mesh: nu (n, n) nu-fission
        (dest, born), delayed (n, n, C) delayed-nu-fission by family,
        prompt_moments (3, n, n), delayed_moments (3, n, n, C) and
        total_moments (3, n, n). Type 0 is ``nu - sum_f delayed`` clipped at
        0 (as the operator forms prompt production); type f is
        ``delayed[..., f - 1]``; the type-0 moments are the prompt moments.
        Born bins outside ``bins`` are set to zero."""
        nu = np.asarray(nu, dtype=float)
        de = np.asarray(delayed, dtype=float)
        pm = np.asarray(prompt_moments, dtype=float)
        dm = np.asarray(delayed_moments, dtype=float)
        if nu.ndim != 2 or de.ndim != 3 or de.shape[:2] != nu.shape or \
                pm.shape != (3,) + nu.shape or dm.shape != (3,) + de.shape:
            raise ValueError('per-birth arrays: nu (n, n), delayed (n, n, C), prompt moments '
                             '(3, n, n), delayed moments (3, n, n, C)')
        c = de.shape[2]
        n = nu.shape[0]
        cols = np.empty((c + 1, n, n))
        cols[0] = np.clip(nu - de.sum(axis=2), 0.0, None)
        for f in range(1, c + 1):
            cols[f] = de[..., f - 1]
        mom = np.empty((c + 1, 3, n, n))
        mom[0] = pm
        for f in range(1, c + 1):
            mom[f] = dm[..., f - 1]
        tot = np.array(total_moments, dtype=float)
        mask = np.zeros(n, dtype=bool)
        mask[np.asarray(bins, dtype=np.int64)] = True
        cols[:, :, ~mask] = 0.0
        mom[..., ~mask] = 0.0
        tot[..., ~mask] = 0.0
        return cls(cols, mom, tot, np.flatnonzero(mask), label=label, record=dict(record or {}))


# -------------------------------------------------------------- the operator

class _FilledMoments:
    """The moments of one production type i in one born group (resolved born kernels): the
    group's slice ``sl`` where it has a positive M0 and M1, the type-level moments ``ind``
    elsewhere (``missing``, (n, n)); ``total`` is the type-level total (the fallback of
    :meth:`TFMOperator._moment_kernel`). Duck-types the parts of :class:`MomentSet` the
    moment kernels read."""

    def __init__(self, sl: MomentSet, ind: MomentSet, i: int):
        ms, ks = sl.for_type(i)
        mi, ki = ind.for_type(i)
        miss = ~((ms[0] > 0) & (ms[1] > 0))
        self.missing = miss
        self.m = np.where(miss[None], mi, ms)
        if ks is None and ki is None:
            self.kappa = None
        else:
            one = np.ones(miss.shape)
            self.kappa = np.where(miss, one if ki is None else ki, one if ks is None else ks)
        self.total = ind.total
        self._shared = ind.shared_delayed()
        self.i = int(i)

    def for_type(self, i: int):
        if (i > 0) != (self.i > 0) or (i == 0 and self.i != 0) or \
                (i > 0 and not self._shared and i != self.i):
            raise ValueError(f'filled moments of type {self.i} asked for type {i}')
        return self.m, self.kappa

    def shared_delayed(self) -> bool:
        return self._shared


def parse_policy(policy) -> list:
    """'binned_moment>two_moment' -> ['binned_moment', 'two_moment']: each
    element takes the first form available to it (binned forms need the
    fixed-source tally of the element). The last form must be available on
    every element."""
    if isinstance(policy, str):
        forms = [p.strip() for p in policy.split('>') if p.strip()]
    else:
        forms = list(policy)
    bad = [f for f in forms if f not in kn.FORMS]
    if not forms or bad:
        raise ValueError(f'kernel policy {policy!r}: unknown forms {bad}; known {kn.FORMS}')
    if forms[-1] in kn.BINNED_FORMS:
        raise ValueError(f'kernel policy {policy!r} must end in a form available on every '
                         'element (an eigenvalue-moment form, instantaneous or exact)')
    return forms


@dataclass
class TypeBlock:
    """Production type i: the entries of G_i on the states (unique (row,
    col) pairs), their mesh elements ``elem = d*n + b`` and the kernel of the
    type over its unique elements ``uelem`` (``kidx`` maps entries to them)."""
    i: int
    group: int
    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    elem: np.ndarray
    uelem: np.ndarray
    kidx: np.ndarray
    flat: np.ndarray
    kernel: kn.ElementKernel | None = None
    form_of: np.ndarray | None = None          # form name per unique element
    moment_fallback: np.ndarray | None = None  # unique elements on total moments
    slice_fallback: np.ndarray | None = None   # born_kernels resolved: on independent moments


def _positive(v, what):
    v = np.real(np.asarray(v))
    if v.sum() < 0:
        v = -v
    vmax = float(np.max(np.abs(v)))
    if not vmax > 0:
        raise TFMDataError(f'{what} Perron vector is zero')
    if float(np.min(v)) < -1e-9 * vmax:
        raise TFMDataError(f'{what} Perron vector changes sign (min/max = '
                           f'{float(np.min(v)) / vmax:.3e})')
    return np.clip(v, 0.0, None)


def _null_residual(k0, k, v, left=False):
    """Componentwise null residual of v against I - k0/k: max_i |r_i| /
    (|I - k0/k| |v|)_i with r = (I - k0/k) v (the right vector), or the
    same for v^T (I - k0/k) (left); 0/0 counts as 0. inf for a
    non-finite entry of v, which a sparse matrix with an empty column would not see."""
    from scipy import sparse
    if not np.isfinite(v).all():
        return float('inf')
    n = v.size
    if sparse.issparse(k0):
        a = (sparse.identity(n, format='csr') - sparse.csr_matrix(k0) / k)
        if left:
            a = a.T.tocsr()
        r = a @ v
        den = abs(a) @ np.abs(v)
    else:
        a = np.eye(n) - np.asarray(k0) / k
        if left:
            a = a.T
        r = a @ v
        den = np.abs(a) @ np.abs(v)
    num = np.abs(r)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                     np.where((num == 0) & (den <= 0), 0.0, np.inf))
    return float(np.max(q))


def _newton_step(k0, k, x0):
    """One bordered Newton step on (k0 - k I) x = 0, 1^T x = 1:
    [[k0 - k I, -x0], [1^T, 0]] [d; delta] = [-(k0 x0 - k x0); 0], returns
    x0 + d. In exact arithmetic one inverse-iteration step with shift k
    ((k0 - k I) x1 = delta x0, sum x1 = 1); the correction d comes from the
    residual, so small components of x0 keep their relative accuracy (the
    plain form ((1 + tau) k I - k0)^-1 x0 lost 7.1e-10 of them on a test
    system), and the bordered matrix is nonsingular where k0 - k I is
    exactly singular. Dense LAPACK for a dense k0, splu for a sparse one."""
    from scipy import sparse
    n = x0.size
    r = k0 @ x0 - k * x0
    rhs = np.concatenate([-np.asarray(r, dtype=float).ravel(), [0.0]])
    if sparse.issparse(k0):
        from scipy.sparse.linalg import splu
        m = sparse.bmat([[sparse.csr_matrix(k0) - k * sparse.identity(n, format='csr'),
                          sparse.csr_matrix(-x0[:, None])],
                         [sparse.csr_matrix(np.ones((1, n))), None]], format='csc')
        z = splu(m).solve(rhs)
    else:
        import scipy.linalg
        m = np.zeros((n + 1, n + 1))
        m[:n, :n] = k0 - k * np.eye(n)
        m[:n, n] = -x0
        m[n, :n] = 1.0
        z = scipy.linalg.lu_solve(scipy.linalg.lu_factor(m), rhs)
    if not np.all(np.isfinite(z)):
        raise TFMDataError('Perron refinement: the bordered Newton step is not finite')
    return x0 + z[:n]


def perron(k0, v0=None, *, refine: int = 0):
    """Perron root k of a nonnegative matrix (dense ndarray or sparse) with
    its right and left vectors: x0 >= 0 with sum 1, psi >= 0 with
    psi^T x0 = 1, and the residuals. Dense LAPACK up to PERRON_DENSE_MAX
    states, ARPACK above (deterministic starts, verified), falling back to
    dense while k0 is dense. k is the two-sided Rayleigh quotient
    psi^T k0 x0 / psi^T x0 of the computed vectors, second-order accurate
    for the stored matrix: on the real R1 pooled operator (1254 states) the
    LAPACK eigenvalue is 5.4e-15 off it (the criticality defect
    psi^T (I - k0/k) x0 drops from 5.5e-15 to 7e-18), which a near-DC solve
    would amplify by 1/|sigma|. The eigensolver value is recorded.

    refine (keyword-only, default 0; TASK-20261012-04 P8a): the number of
    bordered Newton steps (:func:`_newton_step`: one inverse-iteration step
    each, residual-correction form) applied to x0 after the Rayleigh
    quotient; after each, x0 = _positive(x0 + d) with sum 1, psi
    renormalized to psi^T x0 = 1 (not refined) and k recomputed as the
    two-sided Rayleigh quotient; the residual and eigensolver-agreement
    checks then judge the refined pair. The eigensolver's vector can carry
    a componentwise null residual far above eps in small components
    (1.5e-12 on an MSRE replica), which the near-DC deflated solve of
    :mod:`msrnoise.tfm.frequency` inherits as its backward error;
    refining the solve instead (against the assembled near-singular
    I - K(s)) loses the exact-critical answer (P8a attempt 1). With
    refine > 0 the returned info holds 'refine' (steps, form,
    ``dx0_max_rel`` = max|x0_new - x0_old| / max x0_old, ``dk_rel``, and
    the componentwise null residuals of x0 and psi against I - k0/k before
    and after); with refine = 0 the info is as before."""
    if isinstance(refine, bool) or not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError(f'refine must be an integer >= 0, not {refine!r}')
    import scipy.linalg
    from scipy import sparse
    n = k0.shape[0]
    method = 'dense'

    def dense():
        a = k0.toarray() if sparse.issparse(k0) else k0
        w, vl, vr = scipy.linalg.eig(a, left=True, right=True)
        i = int(np.argmax(w.real))
        return w[i], vr[:, i], vl[:, i]

    if n <= PERRON_DENSE_MAX:
        lam, r, l = dense()
    else:
        try:
            from scipy.sparse.linalg import eigs
            start = np.ones(n) if v0 is None else np.asarray(v0, dtype=float)
            w, vr = eigs(k0, k=1, which='LM', v0=start, tol=1e-14, maxiter=20000)
            wl, vl = eigs(k0.T, k=1, which='LM', v0=np.ones(n), tol=1e-14, maxiter=20000)
            lam, r, l = w[0], vr[:, 0], vl[:, 0]
            if abs(wl[0] - lam) > 1e-9 * abs(lam):
                raise RuntimeError('ARPACK left and right roots differ')
            method = 'arpack'
        except Exception:                      # noqa: BLE001 - verified dense fallback
            if sparse.issparse(k0) and n > K0_DENSE_MAX:
                raise
            lam, r, l = dense()
            method = 'dense (ARPACK fallback)'
    if abs(lam.imag) > 1e-10 * abs(lam) or not lam.real > 0:
        raise TFMDataError(f'Perron root is not real positive: {lam}')
    x0 = _positive(r, 'right')
    psi = _positive(l, 'left')
    x0 = x0 / x0.sum()
    psi = psi / float(psi @ x0)
    k_solver = float(lam.real)
    k = float(psi @ (k0 @ x0)) / float(psi @ x0)          # two-sided Rayleigh quotient
    ref_info = None
    if refine:
        x_old, k_old = x0, k
        rho_before = _null_residual(k0, k, x0)
        rho_left_before = _null_residual(k0, k, psi, left=True)
        for _ in range(int(refine)):
            x0 = _positive(_newton_step(k0, k, x0), 'right (refined)')
            x0 = x0 / x0.sum()
            psi = psi / float(psi @ x0)
            k = float(psi @ (k0 @ x0)) / float(psi @ x0)
        ref_info = {'steps': int(refine),
                    'form': 'bordered Newton: one inverse-iteration step, residual correction',
                    'dx0_max_rel': float(np.max(np.abs(x0 - x_old)) / np.max(x_old)),
                    'dk_rel': float(k / k_old - 1.0),
                    'null_residual_componentwise_before': rho_before,
                    'null_residual_componentwise_after': _null_residual(k0, k, x0),
                    'left_null_residual_componentwise_before': rho_left_before,
                    'left_null_residual_componentwise_after': _null_residual(k0, k, psi,
                                                                             left=True)}
    res_r = float(np.linalg.norm(k0 @ x0 - k * x0) / (k * np.linalg.norm(x0)))
    res_l = float(np.linalg.norm(k0.T @ psi - k * psi) / (k * np.linalg.norm(psi)))
    if max(res_r, res_l) > PERRON_RESIDUAL_MAX or abs(k / k_solver - 1.0) > PERRON_RESIDUAL_MAX:
        raise TFMDataError(f'Perron pair not converged (residuals {res_r:.2e}, {res_l:.2e}; '
                           f'Rayleigh quotient vs eigensolver {k / k_solver - 1:.2e})')
    info = {'method': method, 'residual_right': res_r, 'residual_left': res_l,
            'k_eigensolver': k_solver, 'rayleigh_vs_eigensolver_rel': float(k / k_solver - 1.0),
            'n_states': int(n)}
    if ref_info is not None:
        info['refine'] = ref_info
    return k, x0, psi, info


class _EmissionOperator:
    """H_i(s) of a flowing operator: the emission operator E_i(s) on the
    states (:meth:`TFMOperator.emit`). It multiplies state vectors only:
    ``h[i] * vec`` (the nu mode's real-birth source); any scalar use raises
    TypeError (a flowing TFM has no scalar H_f)."""

    __array_ufunc__ = None                      # numpy defers to __rmul__

    def __init__(self, op, i: int, s):
        self.op, self.i, self.s = op, int(i), complex(s)

    def __mul__(self, vec):
        v = np.asarray(vec)
        if v.shape != (self.op.n_states,):
            raise TypeError(f'H_{self.i}(s) of a flowing TFM is the emission operator E_{self.i}(s) '
                            'on the states: it multiplies state vectors (n_states,) only, never a '
                            'scalar')
        return self.op.emit(self.i, self.s, v)

    __rmul__ = __mul__

    def __repr__(self) -> str:
        return f'<emission operator E_{self.i}(s = {self.s})>'


class _FlowType:
    """One delayed production type i of a flowing operator: its receiving
    group g, the state slice [lo, hi) of g, the bins of g's states and the
    emission data restricted to them: E0 = E_i(0), dE0 = E_i'(0) (rows and
    columns on the bins), E0_cols = E_i(0)[:, bins] (every receiving bin,
    for the no-column share) and L = L_i (out of model) on the bins."""

    def __init__(self, i, g, lo, hi, bins, lam, e0, de0, ell):
        self.i, self.g, self.lo, self.hi, self.lam = int(i), int(g), int(lo), int(hi), float(lam)
        self.bins = np.asarray(bins, dtype=np.int64)
        self.m = int(self.bins.size)
        ix = np.ix_(self.bins, self.bins)
        self.E0 = np.array(e0[ix])
        self.dE0 = np.array(de0[ix])
        self.E0_cols = np.array(e0[:, self.bins])
        self.L = np.array(ell[self.bins])
        mask = np.zeros(e0.shape[0], dtype=bool)
        mask[self.bins] = True
        self.state_mask = mask
        for arr in (self.E0, self.dE0, self.E0_cols, self.L, self.bins, self.state_mask):
            arr.flags.writeable = False

    def local_matrix(self, b, values, nst: int) -> np.ndarray:
        """The type's entries as an (m, n_states) matrix (rows: g's states)."""
        out = np.zeros((self.m, nst), dtype=np.result_type(values, float))
        out.ravel()[(b.rows - self.lo) * nst + b.cols] = values   # (row, col) unique
        return out

    def local_sum(self, b, w) -> np.ndarray:
        """Row sums of per-entry weights onto g's states (m,)."""
        w = np.asarray(w)
        r = b.rows - self.lo
        out = np.bincount(r, weights=w.real, minlength=self.m).astype(np.result_type(w, float))
        if np.iscomplexobj(w):
            out = out + 1j * np.bincount(r, weights=w.imag, minlength=self.m)
        return out


class _FlowBinding:
    """A :class:`~msrnoise.tfm.flow.FlowNetwork` bound to an operator's
    states (module docstring): per delayed production type the restricted
    emission data, the evaluation cache E_i(s), E_i(0) - E_i(s) of the last
    s, K_flow(0), and the steady records (no-column share, refusal)."""

    def __init__(self, op, network):
        self.network = network
        self.types = {}
        self.conservation = {}
        cov = network.covered
        for b in op.blocks:
            if b.i == 0:
                continue
            g = int(op.gmap[b.i])
            if b.vals.size:
                made = np.unique(op.state_bin[b.rows])
                miss = made[~cov[made]]
                if miss.size:
                    raise TFMDataError(f'production type {b.i}: precursor creation in bins outside '
                                       f'the flow network {miss.tolist()[:20]}'
                                       + (' ...' if miss.size > 20 else ''))
            lam = float(op.lam[b.i - 1])
            e0 = network.emission(lam, 0.0)
            de0 = network.emission_derivative(lam)
            ell = network.out_of_model(lam)
            self.types[b.i] = _FlowType(b.i, g, op.off[g], op.off[g + 1], op.idx[g], lam, e0,
                                        de0, ell)
            self.conservation[str(b.i)] = network.conservation(lam)
        self._cache = (None, None)
        self.records = {}

    def at(self, s) -> dict:
        """{i: (E_i(s), E_i(0) - E_i(s))} restricted to g(i)'s bins (cached
        for the last s)."""
        s = complex(s)
        if self._cache[0] != s:
            out = {}
            for i, t in self.types.items():
                if s == 0:
                    out[i] = (t.E0, np.zeros_like(t.E0))
                    continue
                e, d = self.network.emission_pair(t.lam, s)
                ix = np.ix_(t.bins, t.bins)
                out[i] = (e[ix], d[ix])
            self._cache = (s, out)
        return self._cache[1]

    def K0(self, op) -> np.ndarray:
        """K_flow(0) = G_0 + sum_f E_f(0) G_f (unnormalized, dense real)."""
        nst = op.n_states
        k0 = np.zeros((nst, nst))
        flat = k0.ravel()
        for b in op.blocks:
            if not b.vals.size:
                continue
            if b.i == 0:
                flat[b.flat] += b.vals
            else:
                t = self.types[b.i]
                k0[t.lo:t.hi] += t.E0 @ t.local_matrix(b, b.vals, nst)
        return k0

    def steady(self, op) -> None:
        """Steady records at the flowing Perron pair: per type the creation
        Y_i = G_i x0 / k on g's bins, the in-model emission E_i(0) Y_i, the
        part landing in bins without a state of g(i) (dropped from the
        operator) and the out-of-model part L_i . Y_i. Refused when the
        dropped share of the in-model steady delayed emission exceeds
        flow.NO_COLUMN_SHARE_MAX."""
        from .flow import NO_COLUMN_SHARE_MAX
        tot = dropped = oom = made = 0.0
        per = {}
        for b in op.blocks:
            if b.i == 0:
                continue
            t = self.types[b.i]
            y = t.local_sum(b, b.vals * op.x0[b.cols]) / op.k if b.vals.size else np.zeros(t.m)
            emis = t.E0_cols @ y
            e_tot = float(emis.sum())
            e_drop = float(emis[~t.state_mask].sum())
            e_oom = float(t.L @ y)
            per[str(b.i)] = {'created': float(y.sum()), 'emitted_in_model': e_tot,
                             'dropped_no_column': e_drop, 'out_of_model': e_oom}
            tot += e_tot
            dropped += e_drop
            oom += e_oom
            made += float(y.sum())
        share = dropped / tot if tot > 0 else 0.0
        self.records = {'no_column_share': share, 'no_column_share_max': NO_COLUMN_SHARE_MAX,
                        'out_of_model_share': oom / made if made > 0 else 0.0,
                        'steady_by_type': per,
                        'definition': 'no_column_share: steady delayed emission into bins without '
                                      'a state of the receiving group (dropped) over the in-model '
                                      'steady delayed emission (kept + dropped), at the flowing '
                                      'Perron pair; out_of_model_share: precursors decaying out of '
                                      'the model (loop, exits) over those created'}
        if share > NO_COLUMN_SHARE_MAX:
            raise TFMDataError(f'flow: {share:.3e} of the steady delayed emission lands in bins '
                               'without an active delayed-born state (above '
                               f'NO_COLUMN_SHARE_MAX = {NO_COLUMN_SHARE_MAX:g}); give those bins '
                               'delayed-born columns or change the network')

    def record(self, op) -> dict:
        from .flow import FLOW_APPROXIMATIONS
        return {'network': self.network.record(), 'k_static': op.k_static, 'k_flow': op.k,
                'drho_circ_pcm': float((1.0 / op.k - 1.0 / op.k_static) * 1e5),
                'drho_definition': '(1/k_flow - 1/k_static) x 1e5, both Perron roots of K(0) of '
                                   'the same columns; positive is a loss',
                'perron_static': op.perron_static,
                'conservation': self.conservation,
                'conservation_max_abs_defect': max([c['max_abs_defect']
                                                    for c in self.conservation.values()],
                                                   default=0.0),
                'min_E0': min([c['min_E0'] for c in self.conservation.values()], default=0.0),
                **self.records,
                'approximations': [dict(a) for a in FLOW_APPROXIMATIONS],
                'applicability': FLOW_APPLICABILITY}


class TFMOperator:
    """The born-type TFM kinetics operator of one mesh (module docstring).

    Build it with :func:`build_operator` (a validated TFM-B export) or
    :meth:`from_arrays` (synthetic and manufactured systems). Attributes:
    ``k`` (Perron root of K0), ``sum_M``, ``x0``, ``psi``, ``k_norm`` (k or
    1), ``normalization``, ``grouping``, ``groups``, ``gmap`` (production
    type -> birth group), ``lam``, ``n_states``, ``state_group``,
    ``state_bin``, ``blocks`` (one :class:`TypeBlock` per production type),
    ``kernel_policy``, ``delayed_kernel``, ``shape_source``,
    ``shape_moments`` (the supplied shape-source :class:`MomentSet`, None
    for own shapes), ``dense``."""

    def __init__(self):
        raise TypeError('use build_operator(...) or TFMOperator.from_arrays(...)')

    # ------------------------------------------------------------ construct
    @classmethod
    def from_arrays(cls, nu_bt, de_bt, lam, moments: MomentSet | None = None, *,
                    grouping: str = 'pooled', normalization: str = 'critical',
                    kernel_policy=None, delayed_kernel: str = 'element',
                    fixed_source: dict | None = None, shape_moments: MomentSet | None = None,
                    rows=None, exact_kernels=None, mesh_key: str | None = None,
                    typeblind: bool = False, provenance: dict | None = None,
                    absorption=None, absorption_kernel: str = 'two_moment',
                    flow=None, delayed_columns: DelayedColumns | None = None,
                    born_kernels: str = 'independent',
                    born_slices: str = 'own') -> 'TFMOperator':
        """Build the operator from born-type production arrays.

        nu_bt (T, n, n), de_bt (T, n, n, C): bt_nu_fission and
        bt_delayed_nu_fission (dest, born) per born type (T = C + 1; T = 1
        with ``typeblind`` for a type-blind export, grouping 'blind' only).
        lam (C,): decay constants [1/s]. moments: the eigenvalue-moment
        kernel inputs. fixed_source: ``{'a': (n, n, n_bins), 'edges':
        (n_bins + 1,), 'm': (3, n, n)}``, the fixed-source kernel on the same
        mesh, for the binned forms. kernel_policy: e.g. 'two_moment'
        (default) or 'binned_moment>two_moment' (default with fixed_source).
        shape_moments: shape source of the two-moment c2 (None: each run's
        own moments, ``shape_source='own'``). rows: (3, C + 1, n) P3 moment
        rows (:func:`moment_rows`); None derives them from ``moments`` when
        they hold per-family delayed element moments. exact_kernels: the
        'exact' form, one :class:`~msrnoise.tfm.kernels.ExactField` for every
        production type or ``{i: ExactField}``. absorption: optional (T, 3,
        n, n) born-type absorption moments (``bt_absorption_mom``: absorptions
        x s^m in dest per source neutron by the born type of the birth in
        born, the joint normalization of nu_bt), for the closure-B absorption
        mode and the absorption detector (:class:`AbsorptionData`);
        absorption_kernel: its time-kernel form, 'two_moment' (default),
        'gamma' or 'exponential'. flow: None (static fuel, default) or a
        :class:`~msrnoise.tfm.flow.FlowNetwork` on the same bins (module
        docstring: the flowing operator; every bin with delayed production
        must be a network bin, TFMDataError otherwise). delayed_columns:
        None (eigen columns, default) or a :class:`DelayedColumns` on the
        same mesh and families, which replaces the delayed-born columns
        (module docstring; grouping 'pooled' only). born_kernels
        (TASK-20261121-03 P1c): 'independent' (default, every born group's
        columns share the element kernel of their (dest, born) element) or
        'resolved' (:data:`BORN_KERNELS_DEFINITION`; needs
        ``moments.born_type`` and, with ``shape_moments``, its
        ``born_type``; a fixed source must declare ``born: 'prompt'``).
        born_slices: 'own' (default) or 'total', the identity hook that
        replaces every born-group slice by the type-level moments."""
        self = object.__new__(cls)
        nu = np.asarray(nu_bt, dtype=float)
        de = np.asarray(de_bt, dtype=float)
        lam = np.array(lam, dtype=float).ravel()
        if nu.ndim != 3 or de.ndim != 4 or nu.shape != de.shape[:3] \
                or nu.shape[1] != nu.shape[2]:
            raise ValueError('nu_bt must be (T, n, n) and de_bt (T, n, n, C)')
        c = de.shape[3]
        if lam.size != c or not np.all(np.isfinite(lam)) or not np.all(lam > 0):
            raise ValueError(f'lam must hold {c} positive finite decay constants')
        if not (np.all(np.isfinite(nu)) and np.all(np.isfinite(de))):
            raise TFMDataError('born-type production arrays are not finite')
        if grouping not in GROUPING_NAMES:
            raise ValueError(f'grouping {grouping!r} not in {GROUPING_NAMES}')
        if normalization not in NORMALIZATIONS:
            raise ValueError(f'normalization {normalization!r} not in {NORMALIZATIONS}')
        if delayed_kernel not in DELAYED_KERNELS:
            raise ValueError(f'delayed_kernel {delayed_kernel!r} not in {DELAYED_KERNELS}')
        if born_kernels not in BORN_KERNELS:
            raise ValueError(f'born_kernels {born_kernels!r} not in {BORN_KERNELS}')
        if born_slices not in BORN_SLICES:
            raise ValueError(f'born_slices {born_slices!r} not in {BORN_SLICES}')
        fs_born = None if fixed_source is None else fixed_source.get('born')
        if fs_born is not None and fs_born not in FIXED_SOURCE_BORN:
            raise TFMDataError(f'fixed-source born {fs_born!r} not in {FIXED_SOURCE_BORN}')
        if fs_born is not None and grouping == 'blind':
            raise TFMDataError("a fixed-source kernel declared born: 'prompt' needs a prompt-born "
                               "group: grouping 'blind' has none")
        resolved = born_kernels == 'resolved' and grouping != 'blind'
        if resolved:
            if fixed_source is not None and fs_born != 'prompt':
                raise TFMDataError("born_kernels 'resolved': a fixed-source kernel applies to the "
                                   "prompt-born group only and must declare born: 'prompt'")
            if moments is None or (moments.born_type is None and born_slices == 'own'):
                raise TFMDataError("born_kernels 'resolved' needs the born-type moment tallies "
                                   '(MomentSet.born_type)')
            if shape_moments is not None and shape_moments.born_type is None \
                    and born_slices == 'own':
                raise TFMDataError("born_kernels 'resolved' with pooled shapes needs the pooled "
                                   'born-type moments (shape_moments.born_type)')
        if resolved and born_slices == 'own':
            c_, n_ = de.shape[3], nu.shape[1]
            for what, ms in (('moments', moments), ('shape_moments', shape_moments)):
                bt = None if ms is None else ms.born_type
                if bt is None:
                    continue
                want = {'prompt': (c_ + 1, 3, n_, n_), 'total': (c_ + 1, 3, n_, n_),
                        'delayed': (c_ + 1, 3, n_, n_, c_)}
                bad = {k: np.shape(bt[k]) for k in want
                       if bt.get(k) is not None and np.shape(bt[k]) != want[k]}
                if bad or bt.get('prompt') is None or bt.get('total') is None:
                    raise TFMDataError(f'{what}.born_type: shapes {bad or "missing"} do not '
                                       f'match C + 1 = {c_ + 1} born types on {n_} bins')
                if not all(np.all(np.isfinite(bt[k])) for k in want if bt.get(k) is not None):
                    raise TFMDataError(f'{what}.born_type: non-finite born-type moments')
        self.born_kernels = born_kernels
        self.born_slices = born_slices
        self._resolved = resolved
        self._fs_born = fs_born
        # elements keyed (h, d, b): resolved kernels or a prompt-only fixed source
        self._elem_by_group = resolved or fs_born is not None
        nt = nu.shape[0]
        if typeblind:
            if nt != 1 or grouping != 'blind':
                raise TFMDataError("a type-blind export resolves no born types: only grouping "
                                   "'blind' is defined")
        elif nt != c + 1:
            raise ValueError(f'nu_bt has {nt} born types, expected C + 1 = {c + 1}')
        n = nu.shape[1]
        self.n_born_types = nt
        if absorption_kernel not in ABSORPTION_KERNELS:
            raise ValueError(f'absorption_kernel {absorption_kernel!r} not in '
                             f'{ABSORPTION_KERNELS}')
        self.absorption_kernel = absorption_kernel
        self._absorption_mom = None if absorption is None else \
            _absorption_moments(absorption, nt, n)
        self._absorption = None
        groups = groupings(c)[grouping]
        ng = len(groups)
        dcol = delayed_columns
        dg = None                                  # the replaced (delayed-born) group
        if dcol is not None:
            if not isinstance(dcol, DelayedColumns):
                raise TypeError('delayed_columns must be a msrnoise.tfm.operator.DelayedColumns '
                                '(or None)')
            if grouping != 'pooled' or typeblind:
                raise TFMDataError("delayed_columns replace the delayed-born columns of the "
                                   "pooled grouping only (owner Q35); grouping "
                                   f"{grouping!r}{' (type-blind export)' if typeblind else ''} "
                                   'is refused')
            if dcol.n_bins != n or dcol.n_families != c:
                raise TFMDataError(f'delayed columns on {dcol.n_bins} bins with '
                                   f'{dcol.n_families} families; the operator has {n} bins and '
                                   f'{c} families')
            if fixed_source is not None:
                raise TFMDataError('delayed_columns with a fixed-source kernel is not supported '
                                   '(eigenvalue-moment kernels)')
            if delayed_kernel != 'element':
                raise TFMDataError(f"delayed_kernel {delayed_kernel!r} is refused with "
                                   "delayed_columns (the replaced columns take their own moment "
                                   "kernels, owner Q34): use delayed_kernel='element'")
            # the columns replace production only: the delayed-born absorption per
            # birth would stay the eigen one, so no absorption data are carried
            # (the absorption mode and detector are refused)
            self._absorption_mom = None
            dg = 1
        self.delayed_columns = dcol
        self.mesh_key, self.n_bins, self.n_families = mesh_key, n, c
        self.grouping, self.groups = grouping, [list(g) for g in groups]
        self.typeblind = bool(typeblind)
        self.lam = lam
        self.normalization, self.delayed_kernel = normalization, delayed_kernel
        self.provenance = dict(provenance or {})
        gmap = np.empty(c + 1, dtype=int)
        for g, members in enumerate(groups):
            gmap[members] = g
        self.gmap = gmap
        born = [[j for j in grp if j < nt] for grp in groups]     # born-type slots present

        # ---- production by type (tools arithmetic, no (C+1) x T x n x n array)
        prompt = nu - de.sum(axis=3)                                # (j, d, b)
        self.most_negative_prompt = float(min(prompt.min(), 0.0))
        np.clip(prompt, 0.0, None, out=prompt)

        def p(i, j):
            return prompt[j] if i == 0 else de[j, :, :, i - 1]
        row = np.empty((c + 1, n))
        row[0] = prompt.sum(axis=(0, 2))
        for i in range(1, c + 1):
            row[i] = de[..., i - 1].sum(axis=(0, 2))
        tot = row.sum()
        if not tot > 0:
            raise TFMDataError('total born-type production is not positive')
        s = row / tot
        self.sum_M = float(tot)
        self.birth_fraction = s                                     # (i, d)
        sg = np.stack([s[grp].sum(axis=0) for grp in groups])       # (g, b)
        act = sg > 0
        if dcol is not None:
            # the delayed-born states are the bins with a column; eigen
            # delayed-born births without a column are refused
            lack = np.flatnonzero(act[dg] & ~dcol.mask)
            if lack.size:
                raise TFMDataError(f'delayed columns: {lack.size} bins with eigen delayed-born '
                                   f'births have no column {lack.tolist()[:20]}'
                                   + (' ...' if lack.size > 20 else ''))
            self._eigen_act_delayed = act[dg].copy()
            act = act.copy()
            act[dg] = dcol.mask
        idx = [np.flatnonzero(act[g]) for g in range(ng)]
        off = np.concatenate([[0], np.cumsum([len(i) for i in idx])]).astype(int)
        nst = int(off[-1])
        if nst == 0:
            raise TFMDataError('no active birth states')
        self.sg, self.act, self.idx, self.off, self.n_states = sg, act, idx, off, nst
        self.state_group = np.concatenate([np.full(len(idx[g]), g) for g in range(ng)])
        self.state_bin = np.concatenate(idx)
        self.dense = nst <= DENSE_MAX_STATES
        k0 = np.zeros((nst, nst)) if nst <= K0_DENSE_MAX else None
        colsum = np.zeros((ng, n))
        p_rows = np.zeros((c + 1, n))
        trip = [([], [], [], []) for _ in range(c + 1)]
        nn = n * n                         # replaced elements: d n + b + n^2
        self.replaced_eigen_production_share = None
        if dcol is not None:               # the eigen production the columns replace
            self.replaced_eigen_production_share = float(sum(
                p(i, j).sum() for i in range(c + 1) for j in born[dg]) / tot)
        for h in range(ng):
            cols_h = off[h] + np.arange(len(idx[h]))
            if h == dg:
                # replaced delayed-born columns (per birth: no division by s_h)
                for g in range(ng):
                    acc = None
                    for i in groups[g]:
                        acc = dcol.columns[i].copy() if acc is None else acc + dcol.columns[i]
                    if acc is not None and k0 is not None:
                        k0[off[g]:off[g + 1], off[h]:off[h + 1]] = acc[np.ix_(idx[g], idx[h])]
                w_h = sg[h][idx[h]][None, :]       # eigen birth weight (P3 rows)
                for i in range(c + 1):
                    bi = dcol.columns[i]
                    colsum[h] += bi.sum(axis=0)
                    p_rows[i] += (bi[:, idx[h]] * w_h).sum(axis=1)
                    g = gmap[i]
                    blk = bi[np.ix_(idx[g], idx[h])]
                    r_, c_ = np.nonzero(blk)
                    rr, cc, vv, ee = trip[i]
                    rr.append(off[g] + r_)
                    cc.append(cols_h[c_])
                    vv.append(blk[r_, c_])
                    ee.append(idx[g][r_] * n + idx[h][c_] + nn)
                continue
            den = sg[h][idx[h]][None, :]
            for g in range(ng):
                # K0 block (g <- h): running sum over (i in g, j in h) as numpy's
                # prod[np.ix_(g, h)].sum(axis=(0, 1)), then / s_h
                acc = None
                for i in groups[g]:
                    for j in born[h]:
                        acc = p(i, j).copy() if acc is None else acc + p(i, j)
                if acc is not None and k0 is not None:
                    k0[off[g]:off[g + 1], off[h]:off[h + 1]] = acc[np.ix_(idx[g], idx[h])] / den
            for i in range(c + 1):
                bi = None
                for j in born[h]:
                    bi = p(i, j).copy() if bi is None else bi + p(i, j)
                if bi is None:
                    continue
                colsum[h] += bi.sum(axis=0)
                p_rows[i] += bi[:, idx[h]].sum(axis=1)
                g = gmap[i]
                blk = bi[np.ix_(idx[g], idx[h])] / den
                r_, c_ = np.nonzero(blk)
                rr, cc, vv, ee = trip[i]
                rr.append(off[g] + r_)
                cc.append(cols_h[c_])
                vv.append(blk[r_, c_])
                if self._elem_by_group:        # (h, d, b): one kernel per born group
                    ee.append(idx[g][r_] * n + idx[h][c_] + h * nn)
                else:
                    ee.append(idx[g][r_] * n + idx[h][c_])
        del prompt
        status = np.zeros((ng, n), dtype=np.int8)
        status[act & (colsum > 0)] = 1
        status[act & ~(colsum > 0)] = 2
        status[~act & (colsum > 0)] = 3
        self.status = status
        self.dropped_production_share = float(sum(colsum[h][status[h] == 3].sum()
                                                  for h in range(ng)) / tot)
        self._p_rows = p_rows
        self.blocks = []
        for i in range(c + 1):
            rr, cc, vv, ee = trip[i]
            if rr:
                rows_i, cols_i = np.concatenate(rr), np.concatenate(cc)
                vals_i, elem_i = np.concatenate(vv), np.concatenate(ee)
            else:
                rows_i = cols_i = elem_i = np.zeros(0, dtype=np.int64)
                vals_i = np.zeros(0)
            uelem, kidx = np.unique(elem_i, return_inverse=True)
            rows_i, cols_i = rows_i.astype(np.int64), cols_i.astype(np.int64)
            self.blocks.append(TypeBlock(i, int(gmap[i]), rows_i, cols_i, vals_i,
                                         elem_i.astype(np.int64), uelem,
                                         kidx.astype(np.int64).ravel(), rows_i * nst + cols_i))
        del trip
        # ---- Perron pair of K0 ------------------------------------------------
        if k0 is None:
            k0 = self._assemble([b.vals for b in self.blocks], real=True, sparse_out=True)
        sv = np.concatenate([sg[g][idx[g]] for g in range(ng)])
        self.flow = flow
        self._flow = None
        if flow is not None:
            k0 = self._bind_flow(flow, k0, sv)            # K_flow(0); static pair kept
        self.k, self.x0, self.psi, self.perron = perron(k0, v0=sv, refine=1)
        self.k_norm = self.k if normalization == 'critical' else 1.0
        self.k_over_sum_M_minus_1 = float(self.k / self.sum_M - 1.0)
        self.right_vs_birth_fraction_max_abs = float(np.max(np.abs(self.x0 - sv / sv.sum())))
        self._sv = sv
        if self._flow is not None:
            self._flow.steady(self)                       # no-column share (refusal), records
        self._dc_record = None if dcol is None else self._delayed_columns_steady(dg)
        if self.dense:
            self._K0n = (k0 if isinstance(k0, np.ndarray) else k0.toarray()) / self.k_norm
            self._A0 = np.eye(nst) - self._K0n
        else:
            from scipy import sparse
            k0s = sparse.csr_matrix(k0)
            self._K0n = k0s / self.k_norm
            self._A0 = (sparse.identity(nst, format='csr') - self._K0n).tocsr()
        del k0
        # ---- kernels ------------------------------------------------------------
        if kernel_policy is None:
            kernel_policy = DEFAULT_BINNED_POLICY if fixed_source is not None else DEFAULT_POLICY
        forms = parse_policy(kernel_policy)
        if dcol is not None and any(f not in EIGEN_FORMS for f in forms):
            raise ValueError(f'kernel policy {kernel_policy!r}: replaced delayed-born columns take '
                             f'their kernels from their own moments, so the policy must use the '
                             f'eigenvalue-moment forms {EIGEN_FORMS} only (no binned, '
                             'instantaneous or exact form)')
        self.kernel_policy = '>'.join(forms)
        self.shape_source = 'own' if shape_moments is None else 'pooled'
        self.shape_label = None if shape_moments is None else (shape_moments.label or 'supplied')
        self.shape_moments = shape_moments          # the supplied shape source (None: own)
        self.moments = moments
        self.fixed_source_info = None
        self._build_kernels(forms, moments, fixed_source, shape_moments, exact_kernels)
        # ---- P3 moment rows ---------------------------------------------------
        if rows is None and moments is not None and moments.delayed.ndim == 4 \
                and moments.total is not None:
            rows = moment_rows(moments.total, moments.delayed.sum(axis=2))
        self._rows = None if rows is None else np.asarray(rows, dtype=float)
        self._Gx0 = None
        # the operator is immutable after construction (shared by K(s), the
        # parameters and the solver)
        for arr in (self.x0, self.psi, self.lam, self.birth_fraction, self.sg, self.state_group,
                    self.state_bin) + ((self._K0n, self._A0) if self.dense else ()):
            arr.flags.writeable = False
        return self

    def _bind_flow(self, flow, k0, sv):
        """Bind a flow network (module docstring): keep the static Perron
        pair of the same columns and return K_flow(0) (unnormalized)."""
        from .flow import FlowNetwork
        if not isinstance(flow, FlowNetwork):
            raise TypeError('flow must be a msrnoise.tfm.flow.FlowNetwork (or None)')
        if flow.n_bins != self.n_bins:
            raise TFMDataError(f'the flow network has {flow.n_bins} bins, the operator '
                               f'{self.n_bins}')
        if not self.dense or not isinstance(k0, np.ndarray):
            raise TFMDataError(f'flow needs a dense operator (n_states {self.n_states} > '
                               f'DENSE_MAX_STATES = {DENSE_MAX_STATES})')
        self.k_static, self.x0_static, self.psi_static, self.perron_static = perron(
            k0, v0=sv, refine=1)
        for arr in (self.x0_static, self.psi_static):
            arr.flags.writeable = False
        self._flow = _FlowBinding(self, flow)
        return self._flow.K0(self)

    def _delayed_columns_steady(self, dg) -> dict:
        """Steady records of the replaced delayed-born columns at the
        operator's Perron pair (sum x0 = 1): the share of steady births in
        the replaced (delayed-born) states, the share in states the eigen
        operator lacks (bins without eigen delayed-born births), and the
        share of the replaced columns' steady production that lands in bins
        without a state of its receiving group (dropped from the operator)."""
        dc = self.delayed_columns
        lo, hi = int(self.off[dg]), int(self.off[dg + 1])
        bins = self.idx[dg]
        x_d = np.asarray(self.x0[lo:hi], dtype=float)
        new = ~self._eigen_act_delayed[bins]
        made = dropped = 0.0
        for i in range(self.n_families + 1):
            y = dc.columns[i][:, bins] @ x_d
            made += float(y.sum())
            dropped += float(y[~self.act[self.gmap[i]]].sum())
        return {'replaced_state_birth_share': float(x_d.sum()),
                'new_state_birth_share': float(x_d[new].sum()),
                'n_replaced_states': int(bins.size), 'n_new_states': int(new.sum()),
                'new_state_bins': bins[new].tolist(),
                'replaced_eigen_production_share': self.replaced_eigen_production_share,
                'dropped_replaced_production_share': dropped / made if made > 0 else 0.0,
                'definition': 'at the Perron pair (sum x0 = 1): replaced_state_birth_share = '
                              'sum of x0 over the delayed-born states (every one replaced); '
                              'new_state_birth_share = the same over the states at bins without '
                              'eigen delayed-born births; replaced_eigen_production_share = the '
                              'eigen production by delayed-born births over the total (sum M), '
                              'which the columns replace; dropped_replaced_production_share = '
                              'the replaced columns\' steady production landing in bins without '
                              'a state of its receiving group (not in the operator) over their '
                              'steady production'}

    def _build_kernels(self, forms, moments, fixed_source, shape_moments, exact_kernels):
        n = self.n_bins
        fs_ok = fa2 = fm2 = edges = None
        if fixed_source is not None:
            fa = np.asarray(fixed_source['a'], dtype=float)
            fm = np.asarray(fixed_source['m'], dtype=float)
            if fa.ndim != 3 or fa.shape[:2] != (n, n) or fm.shape != (3, n, n):
                raise TFMDataError(f'fixed-source kernel shape {fa.shape} / {fm.shape} does not '
                                   f'match the {n}-bin mesh')
            fa2 = fa.reshape(n * n, fa.shape[2])
            fm2 = fm.reshape(3, n * n)
            fs_ok = (fa2.sum(axis=1) > 0) & (fm2[0] > 0) & (fm2[1] > 0)
            edges = np.asarray(fixed_source['edges'], dtype=float)
            self.fixed_source_info = {k: v for k, v in fixed_source.items()
                                      if k not in ('a', 'm', 'edges', 'support_mask')}
            self.fixed_source_info['n_time_bins'] = int(fa.shape[2])
            sup = fixed_source.get('support_mask')
            if sup is not None:          # TASK-20261121-03 P1c: support 'common' (SD-1)
                sup = np.asarray(sup, dtype=bool)
                if sup.shape != (n, n):
                    raise TFMDataError(f'fixed-source support mask shape {sup.shape} does not '
                                       f'match the {n}-bin mesh')
                n_own = int(fs_ok.sum())
                fs_ok = fs_ok & sup.ravel()
                self.fixed_source_info.update(
                    n_elements_own_support=n_own, n_elements_common_support=int(fs_ok.sum()))
        if any(f in kn.BINNED_FORMS for f in forms) and fs_ok is None:
            raise ValueError(f'kernel policy {self.kernel_policy!r} needs a fixed-source kernel')
        if any(f in EIGEN_FORMS for f in forms) and moments is None:
            raise ValueError(f'kernel policy {self.kernel_policy!r} needs the kernel moments')
        if 'exact' in forms and exact_kernels is None:
            raise ValueError("kernel form 'exact' needs exact_kernels")
        self._kernel_inputs = (forms, moments, (fs_ok, fa2, fm2, edges), shape_moments,
                               exact_kernels)
        self._flight = None
        cache = {}
        for b in self.blocks:
            if b.i > 0 and self.delayed_kernel == 'instantaneous':
                b.kernel = kn.Instantaneous(b.uelem.size)
                b.form_of = np.full(b.uelem.size, 'instantaneous', dtype=object)
                b.moment_fallback = np.zeros(b.uelem.size, dtype=bool)
                continue
            self._last_slice_fallback = None
            b.kernel, b.form_of, b.moment_fallback = self._element_kernel(b, cache)
            if self._resolved:
                b.slice_fallback = self._slice_fallback_of(b)

    def _slice_fallback_of(self, b):
        """The slice-fallback mask of block b's unique elements (resolved born kernels):
        the mask of the last policy-kernel evaluation, placed on the eigen (non-replaced)
        elements."""
        sfb = self._last_slice_fallback
        out = np.zeros(b.uelem.size, dtype=bool)
        if sfb is None:
            return out
        nn = self.n_bins * self.n_bins
        if self.delayed_columns is None or not np.any(b.uelem >= nn):
            out[:] = sfb
        else:
            out[np.flatnonzero(b.uelem < nn)] = sfb
        return out

    def _element_kernel(self, b, cache):
        """The element (flight) kernel of block b under the kernel policy:
        (kernel, form name per unique element, total-moment fallback mask).
        TFMDataError when an element has no kernel or is refused. With
        replaced delayed-born columns, their elements (``uelem >= n^2``)
        take :meth:`_replaced_kernel` and the others the policy."""
        nn = self.n_bins * self.n_bins
        if self.delayed_columns is None or not np.any(b.uelem >= nn):
            return self._policy_kernel(b.i, b.uelem, cache)
        ue = b.uelem
        e_pos = np.flatnonzero(ue < nn)
        r_pos = np.flatnonzero(ue >= nn)
        parts = []
        form_of = np.empty(ue.size, dtype=object)
        fallback = np.zeros(ue.size, dtype=bool)
        if e_pos.size:
            ker, fo, fb = self._policy_kernel(b.i, ue[e_pos], cache)
            parts.append((ker, e_pos))
            form_of[e_pos] = fo
            fallback[e_pos] = fb
        form = self._kernel_inputs[0][0]
        ker, fb = self._replaced_kernel(form, b.i, ue[r_pos] - nn, cache)
        bad = ~ker.valid
        if bad.any():
            raise TFMDataError(f'production type {b.i}: {int(bad.sum())} replaced delayed-born '
                               f'elements refused by the {ker.form} kernel (c2 below -tau; c2 '
                               f'min {float(np.min(getattr(ker, "c2", np.nan))):.3e})')
        parts.append((ker, r_pos))
        form_of[r_pos] = form
        fallback[r_pos] = fb
        kernel = kn.Composite(ue.size, parts) if len(parts) > 1 else parts[0][0]
        return kernel, form_of, fallback

    def _replaced_kernel(self, form, i, elems, cache):
        """The time kernel of replaced delayed-born elements ``elems``
        (``d n + b``) of production type i: the eigenvalue-moment ``form``
        from the delayed columns' own moments (M1/M0 and c2 from the same
        moments, whatever shape_source says; directly tallied, kappa = 1;
        the total moments where the type's own lack a positive M0 and M1,
        returned mask)."""
        dc = self.delayed_columns
        mm = dc.moments[i].reshape(3, -1)[:, elems]
        missing = ~((mm[0] > 0) & (mm[1] > 0))
        if missing.any():
            mm = np.where(missing[None, :], dc.total_moments.reshape(3, -1)[:, elems], mm)
        key = ('delayed_columns', form, i, elems.tobytes())
        if key not in cache:
            if form == 'exponential':
                cache[key] = kn.exponential(mm[0], mm[1])
            elif form == 'gamma':
                cache[key] = kn.gamma(mm[0], mm[1], mm[2])
            else:
                cache[key] = kn.two_moment(mm[0], mm[1], mm[2])
        return cache[key], missing

    def _policy_kernel(self, i, ue, cache):
        """(kernel, form per element, fallback mask) of production type i on
        the eigen mesh elements ``ue`` (``d n + b``; ``h n^2 + d n + b`` per
        born group h with resolved born kernels or a prompt-only fixed
        source) under the kernel policy."""
        forms, moments, fs, shape_moments, exact_kernels = self._kernel_inputs
        if not self._elem_by_group:
            return self._policy_core(i, ue, cache, moments, shape_moments, True, None)
        nn = self.n_bins * self.n_bins
        grp, e = np.divmod(ue, nn)
        pg = int(self.gmap[0])                       # the prompt-born group
        parts, form_of = [], np.empty(ue.size, dtype=object)
        fallback = np.zeros(ue.size, dtype=bool)
        slice_fb = np.zeros(ue.size, dtype=bool) if self._resolved else None
        for h in np.unique(grp):
            pos = np.flatnonzero(grp == h)
            h = int(h)
            if self._resolved:
                mom_h, shape_h, sfb = self._born_slice(i, h, e[pos])
                tag = h
            else:
                mom_h, shape_h, sfb, tag = moments, shape_moments, None, None
            ker, fo, fb = self._policy_core(i, e[pos], cache, mom_h, shape_h,
                                            self._fs_born is None or h == pg, tag)
            parts.append((ker, pos))
            form_of[pos] = fo
            fallback[pos] = fb
            if sfb is not None:
                slice_fb[pos] = sfb
        self._last_slice_fallback = slice_fb
        kernel = parts[0][0] if len(parts) == 1 else kn.Composite(ue.size, parts)
        return kernel, form_of, fallback

    def _born_slice(self, i, h, elems):
        """(moments, shape moments, slice-fallback mask) of born group h for production
        type i on the mesh elements ``elems`` (resolved born kernels): the group's slice of
        the born-type moments where it has a positive M0 and M1 for type i, the independent
        (type-level) moments of the type elsewhere; the same for the pooled shapes."""
        moments, shape_moments = self._kernel_inputs[1], self._kernel_inputs[3]
        filled = self._filled(moments, h, i, 'moments')
        shape = None
        if shape_moments is not None:
            shape = self._filled(shape_moments, h, i, 'shape')
        return filled, shape, filled.missing.ravel()[elems]

    def _filled(self, moments, h, i, what):
        """The filled born-group-h moments of production type i (cached per operator; the
        families share one entry when the delayed moments are shared)."""
        cache = self.__dict__.setdefault('_filled_cache', {})
        tkey = 'delayed' if (i > 0 and moments.shared_delayed()) else i
        key = (what, h, tkey)
        if key not in cache:
            cache[key] = _FilledMoments(self._slices(moments, h, what), moments, i)
        return cache[key]

    def _slices(self, moments, h, what):
        """The born-group slice of ``moments`` for group h (cached per operator)."""
        cache = self.__dict__.setdefault('_slice_cache', {})
        key = (what, h)
        if key not in cache:
            if self.born_slices == 'total':      # identity hook (card L-2)
                cache[key] = moments.type_level_for_group(self.groups[h])
            else:
                cache[key] = moments.born_group(self.groups[h])
        return cache[key]

    def _policy_core(self, i, ue, cache, moments, shape_moments, binned_ok, tag):
        """The policy body of :meth:`_policy_kernel` on mesh elements ``ue`` (``d n +
        b``) with the given moments; ``binned_ok`` False skips the binned forms (a
        prompt-only fixed source on another born group); ``tag`` keys the kernel cache
        per born group (None: the default keys)."""
        forms, _, (fs_ok, fa2, fm2, edges), _, exact_kernels = self._kernel_inputs
        n = self.n_bins
        remaining = np.ones(ue.size, dtype=bool)
        parts, form_of = [], np.empty(ue.size, dtype=object)
        fallback = np.zeros(ue.size, dtype=bool)
        for form in forms:
            if not remaining.any():
                break
            if form in kn.BINNED_FORMS:
                if not binned_ok:
                    continue
                pos = np.flatnonzero(remaining & fs_ok[ue])
                if not pos.size:
                    continue
                e = ue[pos]
                key = (form, e.tobytes())
                if key not in cache:
                    cache[key] = kn.Binned(fa2[e], edges, form, fm2[0, e], fm2[1, e]) \
                        if form != 'binned' else kn.binned(fa2[e], edges)
                ker = cache[key]
            elif form in EIGEN_FORMS:
                pos = np.flatnonzero(remaining)
                ker, fb = self._moment_kernel(form, i, ue[pos], moments, shape_moments, cache,
                                              tag=tag)
                fallback[pos] = fb
            elif form == 'instantaneous':
                pos = np.flatnonzero(remaining)
                ker = kn.Instantaneous(pos.size)
            else:                                                  # exact
                pos = np.flatnonzero(remaining)
                ex = exact_kernels.get(i) if isinstance(exact_kernels, dict) \
                    else exact_kernels
                if ex is None:
                    raise ValueError(f'no exact kernel for production type {i}')
                d_, b_ = np.divmod(ue[pos], n)
                ker = ex.restrict(d_, b_)
            parts.append((ker, pos))
            form_of[pos] = form
            remaining[pos] = False
        if remaining.any():
            raise TFMDataError(f'production type {i}: {int(remaining.sum())} elements '
                               f'have no kernel under policy {self.kernel_policy!r}')
        kernel = parts[0][0] if len(parts) == 1 else kn.Composite(ue.size, parts)
        bad = ~kernel.valid
        if bad.any():
            c2 = [getattr(k, 'c2', None) for k, _ in parts]
            c2 = [x for x in c2 if x is not None]
            worst = min(float(np.min(x)) for x in c2) if c2 else float('nan')
            raise TFMDataError(f'production type {i}: {int(bad.sum())} elements refused '
                               f'by the {kernel.form} kernel (c2 below -tau; c2 min '
                               f'{worst:.3e})')
        return kernel, form_of, fallback

    def flight_kernels(self) -> list:
        """Per production type, the element (flight) kernel under the kernel
        policy: the kinetics kernel itself, except for the delayed types under
        ``delayed_kernel='instantaneous'``, whose element kernel is built here
        on first use for the production detector (default
        ``delayed_production='fission'``, P2b). The kinetics operator never
        uses these."""
        if self._flight is None:
            if self.delayed_kernel == 'element':
                self._flight = [b.kernel for b in self.blocks]
            else:
                cache = {}
                self._flight = [self._element_kernel(b, cache)[0] if b.i > 0 else b.kernel
                                for b in self.blocks]
        return self._flight

    def _moment_kernel(self, form, i, elems, moments, shape_moments, cache, tag=None):
        """Eigenvalue-moment kernel of production type i on the mesh elements
        ``elems``; elements whose type moments lack a positive M0 and M1 use
        the total moments (returned mask). ``tag``: the born group of resolved
        born kernels (cache key; None: the default key)."""
        m, kappa = moments.for_type(i)
        mm = m.reshape(3, -1)[:, elems]
        missing = ~((mm[0] > 0) & (mm[1] > 0))
        # kappa per element (1 = directly tallied: tau = 64 eps)
        kap = np.ones(elems.size) if kappa is None else kappa.ravel()[elems].copy()
        if missing.any():
            if moments.total is None:
                raise TFMDataError(f'production type {i}: {int(missing.sum())} elements without '
                                   'moments and no total moments to fall back on')
            mm = np.where(missing[None, :], moments.total.reshape(3, -1)[:, elems], mm)
            kap[missing] = 1.0
        shape = None
        if shape_moments is not None and form != 'exponential':
            sm, skappa = shape_moments.for_type(i)
            sm2 = sm.reshape(3, -1)[:, elems]
            skap = np.ones(elems.size) if skappa is None else skappa.ravel()[elems].copy()
            if missing.any() and shape_moments.total is not None:
                sm2 = np.where(missing[None, :], shape_moments.total.reshape(3, -1)[:, elems],
                               sm2)
                skap[missing] = 1.0
            own = ~((sm2[0] > 0) & (sm2[1] > 0))           # no shape data: own moments
            shape = np.where(own[None, :], mm, sm2)
            kap = np.where(own, kap, skap)                  # tau follows the c2 source
        tkey = 'delayed' if (i > 0 and moments.shared_delayed()) else i
        key = (form, tkey, elems.tobytes(), shape is not None)
        if tag is not None:
            key = key + (('born_group', tag),)
        if key not in cache:
            if form == 'exponential':
                cache[key] = kn.exponential(mm[0], mm[1])
            elif form == 'gamma':
                cache[key] = kn.gamma(mm[0], mm[1], mm[2], shape=shape, kappa=kap)
            else:
                cache[key] = kn.two_moment(mm[0], mm[1], mm[2], shape=shape, kappa=kap)
        return cache[key], missing

    # ------------------------------------------------------------- assembly
    def H(self, s) -> np.ndarray:
        """(C + 1,) H_i(s): 1 for prompt production, lambda_f/(lambda_f + s).
        With flow: an object array, 1 and the emission operators E_f(s) on
        the states (:meth:`emit`), which multiply state vectors only."""
        s = complex(s)
        if self._flow is not None:
            out = np.empty(self.n_families + 1, dtype=object)
            out[0] = 1.0 + 0j
            for f in range(1, self.n_families + 1):
                out[f] = _EmissionOperator(self, f, s)
            return out
        return np.concatenate([[1.0 + 0j], self.lam / (self.lam + s)])

    def emit(self, i: int, s, vec) -> np.ndarray:
        """The births at s of a production of type i given on its receiving
        states (n_states,): ``H_i(s) vec`` for a static operator, and with
        flow ``E_i(s)`` on the states of group g(i) (the vector must vanish
        outside them; emission into bins without a state of g(i) is
        dropped). i = 0 (prompt): vec itself."""
        v = np.asarray(vec)
        if v.shape != (self.n_states,):
            raise ValueError(f'vec must have shape ({self.n_states},)')
        i = int(i)
        if i == 0:
            return v.astype(complex)
        if not 1 <= i <= self.n_families:
            raise ValueError(f'production type {i} not in 0..{self.n_families}')
        if self._flow is None:
            return complex(self.lam[i - 1] / (self.lam[i - 1] + complex(s))) * v.astype(complex)
        ft = self._flow.types[i]
        if np.any(v[:ft.lo] != 0) or np.any(v[ft.hi:] != 0):
            raise ValueError(f'type-{i} production lies outside the states of its receiving group')
        out = np.zeros(self.n_states, dtype=complex)
        out[ft.lo:ft.hi] = self._flow.at(s)[i][0] @ v[ft.lo:ft.hi]
        return out

    def entry_values(self, s, what: str = 'HF') -> list:
        """Per production type, the per-entry factor at s: 'HF' -> H_i F_i,
        'F' -> F_i, 'D' -> 1 - H_i F_i written cancellation-free as
        (1 - H_i) + H_i (1 - F_i), 1 - H_f = s/(lambda_f + s); 'F_flight' ->
        the element (flight) kernel values (:meth:`flight_kernels`; equal to
        'F' unless delayed_kernel='instantaneous')."""
        s = complex(s)
        if what not in ('HF', 'F', 'D', 'F_flight'):
            raise ValueError(what)
        if self._flow is not None and what in ('HF', 'D'):
            raise ValueError(f"entry_values(s, {what!r}) is not defined on a flowing operator: the "
                             'emission operator couples the bins; use K(s), dA(s), K_times or '
                             'dA_times')
        # kernel values of the last s (the solver asks for F and 1 - F at one s)
        if getattr(self, '_eval_s', None) != s:
            self._eval_s, self._eval_cache = s, {}
        cache = self._eval_cache
        hs = self.H(s)
        attr = 'one_minus_F' if what == 'D' else 'F'
        kernels = self.flight_kernels() if what == 'F_flight' else [b.kernel for b in self.blocks]
        out = []
        for b, ker in zip(self.blocks, kernels):
            key = (id(ker), attr)
            if key not in cache:
                cache[key] = getattr(ker, attr)(s)
            v = cache[key][b.kidx]
            if what == 'HF':
                v = hs[b.i] * v
            elif what == 'D' and b.i > 0:
                v = s / (self.lam[b.i - 1] + s) + hs[b.i] * v
            out.append(v)
        return out

    def _assemble(self, values, real=False, sparse_out=None):
        nst = self.n_states
        dtype = float if real else complex
        if sparse_out is None:
            sparse_out = not self.dense
        if not sparse_out:
            out = np.zeros((nst, nst), dtype=dtype)
            flat = out.ravel()
            for b, v in zip(self.blocks, values):
                flat[b.flat] += v                     # (row, col) unique within a type
            return out
        from scipy import sparse
        rows = np.concatenate([b.rows for b in self.blocks])
        cols = np.concatenate([b.cols for b in self.blocks])
        data = np.concatenate([np.broadcast_to(np.asarray(v, dtype=dtype), b.vals.shape)
                               for b, v in zip(self.blocks, values)])
        return sparse.coo_matrix((data, (rows, cols)), shape=(nst, nst)).tocsr()

    def K(self, s):
        """K(s) (normalized by k_norm) at any complex s (operator-level checks;
        the public solver rejects omega <= 0): dense ndarray, or scipy csr above
        DENSE_MAX_STATES."""
        if self._flow is not None:
            return self._flow_matrix(s, 'K')
        vals = self.entry_values(s, 'HF')
        return self._assemble([b.vals * v / self.k_norm for b, v in zip(self.blocks, vals)])

    K_hat = K

    def dA(self, s):
        """(1/k_norm) sum_i G_i o (1 - H_i F_i)(s) = I - K(s) - (I - K0), with
        the cancellation-free entries (O(s) near DC, no subtraction). With
        flow: (1/k)[G_0 o (1 - F_0) + sum_f E_f(0)(G_f o (1 - F_f)) +
        (E_f(0) - E_f(s))(G_f o F_f)], the network's difference
        cancellation-free."""
        if self._flow is not None:
            return self._flow_matrix(s, 'D')
        vals = self.entry_values(s, 'D')
        return self._assemble([b.vals * v / self.k_norm for b, v in zip(self.blocks, vals)])

    def I_minus_K(self, s):
        """I - K(s), assembled as (I - K0) + dA(s)."""
        return self._A0 + self.dA(s)

    def dA_times(self, s, x) -> np.ndarray:
        """dA(s) x from the per-type entries (no matrix)."""
        if self._flow is not None:
            return self._flow_times(s, x, 'D')
        vals = self.entry_values(s, 'D')
        x = np.asarray(x)
        out = np.zeros(self.n_states, dtype=complex)
        for b, v in zip(self.blocks, vals):
            w = b.vals * v * x[b.cols] / self.k_norm
            out += np.bincount(b.rows, weights=w.real, minlength=self.n_states)
            out += 1j * np.bincount(b.rows, weights=w.imag, minlength=self.n_states)
        return out

    def K_times(self, s, x) -> np.ndarray:
        """K(s) x from the per-type entries (no matrix): (1/k_norm) sum_i
        (G_i o H_i F_i)(s) x, each entry with the relative accuracy of its
        kernel value (no subtraction). With flow: the delayed types through
        E_f(s) on their receiving states."""
        if self._flow is not None:
            return self._flow_times(s, x, 'K')
        vals = self.entry_values(s, 'HF')
        x = np.asarray(x)
        out = np.zeros(self.n_states, dtype=complex)
        for b, v in zip(self.blocks, vals):
            w = b.vals * v * x[b.cols] / self.k_norm
            out += np.bincount(b.rows, weights=w.real, minlength=self.n_states)
            out += 1j * np.bincount(b.rows, weights=w.imag, minlength=self.n_states)
        return out

    @property
    def absorption(self) -> 'AbsorptionData | None':
        """The born-type absorption per birth on the states
        (:class:`AbsorptionData`), or None when the operator was built
        without absorption tallies (then the absorption mode and detector
        are refused)."""
        if self._absorption_mom is None:
            return None
        if self._absorption is None:
            self._absorption = AbsorptionData(self, self._absorption_mom, self.absorption_kernel)
        return self._absorption

    def A0(self):
        """I - K0 (real), the s = 0 part of I - K(s)."""
        return self._A0

    def K0(self):
        """K(0) = K0 / k_norm as accumulated for the Perron problem (real)."""
        return self._K0n

    def K1(self):
        """-dK/ds at s = 0 from the declared kernel means:
        (1/k_norm) [sum_i G_i o T_i + sum_f G_f / lambda_f]; with flow
        (1/k_norm) [G_0 o T_0 + sum_f (E_f(0)(G_f o T_f) - E_f'(0) G_f)]."""
        if self._flow is not None:
            return self._flow_K1()
        vals = []
        for b in self.blocks:
            v = b.vals * b.kernel.mean[b.kidx]
            if b.i > 0:
                v = v + b.vals / self.lam[b.i - 1]
            vals.append(v / self.k_norm)
        return self._assemble(vals, real=True)

    # ------------------------------------------------------------ flow parts
    def _entry_kernel(self, s, attr: str) -> list:
        """Per block, the kinetics kernel's per-entry F ('F') or 1 - F
        ('one_minus_F') at s (the entry_values evaluation cache)."""
        s = complex(s)
        if getattr(self, '_eval_s', None) != s:
            self._eval_s, self._eval_cache = s, {}
        cache = self._eval_cache
        out = []
        for b in self.blocks:
            key = (id(b.kernel), attr)
            if key not in cache:
                cache[key] = getattr(b.kernel, attr)(s)
            out.append(cache[key][b.kidx])
        return out

    def _flow_matrix(self, s, what: str) -> np.ndarray:
        """Dense K_flow(s) ('K') or dA(s) ('D') of a flowing operator."""
        fb, nst, kn_ = self._flow, self.n_states, self.k_norm
        out = np.zeros((nst, nst), dtype=complex)
        flat = out.ravel()
        fv = self._entry_kernel(s, 'F')
        om = self._entry_kernel(s, 'one_minus_F') if what == 'D' else None
        ems = fb.at(s)
        for k, b in enumerate(self.blocks):
            if not b.vals.size:
                continue
            if b.i == 0:
                flat[b.flat] += b.vals * (fv[k] if what == 'K' else om[k]) / kn_
                continue
            ft = fb.types[b.i]
            e_s, d_s = ems[b.i]
            upd = e_s @ ft.local_matrix(b, b.vals * fv[k] / kn_, nst) if what == 'K' else \
                ft.E0 @ ft.local_matrix(b, b.vals * om[k] / kn_, nst) \
                + d_s @ ft.local_matrix(b, b.vals * fv[k] / kn_, nst)
            out[ft.lo:ft.hi] += upd
        return out

    def _flow_times(self, s, x, what: str) -> np.ndarray:
        """K_flow(s) x ('K') or dA(s) x ('D') from the per-type entries."""
        fb, nst, kn_ = self._flow, self.n_states, self.k_norm
        x = np.asarray(x)
        out = np.zeros(nst, dtype=complex)
        fv = self._entry_kernel(s, 'F')
        om = self._entry_kernel(s, 'one_minus_F') if what == 'D' else None
        ems = fb.at(s)
        for k, b in enumerate(self.blocks):
            if not b.vals.size:
                continue
            if b.i == 0:
                w = b.vals * (fv[k] if what == 'K' else om[k]) * x[b.cols] / kn_
                out += np.bincount(b.rows, weights=w.real, minlength=nst)
                out += 1j * np.bincount(b.rows, weights=w.imag, minlength=nst)
                continue
            ft = fb.types[b.i]
            e_s, d_s = ems[b.i]
            y_f = ft.local_sum(b, b.vals * fv[k] * x[b.cols] / kn_)
            if what == 'K':
                out[ft.lo:ft.hi] += e_s @ y_f
            else:
                out[ft.lo:ft.hi] += ft.E0 @ ft.local_sum(b, b.vals * om[k] * x[b.cols] / kn_) \
                    + d_s @ y_f
        return out

    def _flow_K1(self) -> np.ndarray:
        fb, nst, kn_ = self._flow, self.n_states, self.k_norm
        out = np.zeros((nst, nst))
        flat = out.ravel()
        for b in self.blocks:
            if not b.vals.size:
                continue
            mean = b.kernel.mean[b.kidx]
            if b.i == 0:
                flat[b.flat] += b.vals * mean / kn_
                continue
            ft = fb.types[b.i]
            out[ft.lo:ft.hi] += ft.E0 @ ft.local_matrix(b, b.vals * mean / kn_, nst) \
                - ft.dE0 @ ft.local_matrix(b, b.vals / kn_, nst)
        return out

    def _flow_apply(self, i: int, mat: str, vec) -> np.ndarray:
        """E_i(0) ('E0') or -E_i'(0) ('mdE0') of the restricted network data
        applied to a type-i production state vector (real)."""
        ft = self._flow.types[i]
        out = np.zeros(self.n_states)
        m = ft.E0 if mat == 'E0' else -ft.dE0
        out[ft.lo:ft.hi] = m @ np.asarray(vec, dtype=float)[ft.lo:ft.hi]
        return out

    def _flow_parameters(self) -> dict:
        """parameters() of a flowing operator (card D8; module docstring)."""
        psi, x0, k, c = self.psi, self.x0, self.k, self.n_families
        nst = self.n_states
        gx = self.G_x0()
        beta = np.array([float(psi @ self._flow_apply(f, 'E0', gx[f])) / k
                         for f in range(1, c + 1)])
        delay_f = np.array([float(psi @ self._flow_apply(f, 'mdE0', gx[f])) / k
                            for f in range(1, c + 1)])
        flight = np.zeros(nst)
        for b in self.blocks:
            tx = np.bincount(b.rows, weights=b.vals * b.kernel.mean[b.kidx] * x0[b.cols],
                             minlength=nst)
            flight += tx if b.i == 0 else self._flow_apply(b.i, 'E0', tx)
        lam_c = float(psi @ flight) / k
        delay = float(delay_f.sum())
        # the static operator of the same columns (static Perron pair), operator convention
        ps, xs, ks = self.psi_static, self.x0_static, self.k_static
        gs = [np.bincount(b.rows, weights=b.vals * xs[b.cols], minlength=nst) for b in self.blocks]
        beta_s = np.array([float(ps @ gs[f]) / ks for f in range(1, c + 1)])
        lam_cs = float(ps @ self._G_times([b.kernel.mean[b.kidx] for b in self.blocks], xs)) / ks
        delay_s = float(np.sum(beta_s / self.lam))
        out = {'operator': {
            'beta_by_family': beta.tolist(), 'beta': float(beta.sum()),
            'beta_prompt_type': float(psi @ gx[0]) / k,
            'Lambda_c_s': lam_c, 'delay_part_s': delay, 'delay_part_by_family_s': delay_f.tolist(),
            'residue_s': lam_c + delay,
            'definition': "flowing operator (card D8): beta_f = psi^T E_f(0) G_f x0 / k, Lambda_c "
                          "= psi^T (G_0 o T_0 + sum_f E_f(0) (G_f o T_f)) x0 / k, delay part "
                          "psi^T (-E_f'(0)) G_f x0 / k (T_i: declared means of the kernel used; "
                          "psi, x0, k: the Perron pair of K_flow(0), psi^T x0 = 1)",
            'delayed_kernel': self.delayed_kernel, 'kernel_policy': self.kernel_policy}}
        out['static'] = {
            'k': ks, 'beta_by_family': beta_s.tolist(), 'beta': float(beta_s.sum()),
            'beta_prompt_type': float(ps @ gs[0]) / ks, 'Lambda_c_s': lam_cs,
            'delay_part_s': delay_s, 'residue_s': lam_cs + delay_s,
            'definition': 'the static operator of the same columns (no flow): beta_f = psi^T G_f '
                          'x0 / k, Lambda_c = psi^T (sum_i G_i o T_i) x0 / k on the static Perron '
                          'pair'}
        out['flow'] = {'k_flow': k, 'k_static': ks,
                       'drho_circ_pcm': float((1.0 / k - 1.0 / ks) * 1e5),
                       'beta_flow_over_static_minus_1': float(beta.sum() / beta_s.sum() - 1.0),
                       'definition': 'drho_circ = (1/k_flow - 1/k_static) x 1e5 (card D7, positive '
                                     'is a loss); beta flow/static from the operator convention'}
        p3 = self.p3_parameters()
        out['p3'] = p3
        diff = {'beta_op_over_p3_minus_1': float(beta_s.sum() / p3['beta'] - 1.0),
                'beta_by_family_op_over_p3_minus_1':
                    (beta_s / np.asarray(p3['beta_by_family']) - 1.0).tolist()}
        if p3['Lambda_TFM_s'] is not None:
            diff['Lambda_c_op_over_k_Lambda_TFM_minus_1'] = float(
                lam_cs / (ks * p3['Lambda_TFM_s']) - 1.0)
        diff['note'] = ('the static operator (operator convention) against the P3 convention, both '
                        'on the static Perron pair of the same columns')
        out['difference'] = diff
        return out

    def _G_times(self, values, x) -> np.ndarray:
        """(sum_i G_i o values_i) x for per-entry real values (None: G_i)."""
        out = np.zeros(self.n_states)
        x = np.asarray(x, dtype=float)
        for b, v in zip(self.blocks, values):
            w = b.vals if v is None else b.vals * v
            out += np.bincount(b.rows, weights=w * x[b.cols], minlength=self.n_states)
        return out

    def G_x0(self) -> list:
        """Per production type, G_i x0 (state vectors, not normalized)."""
        if self._Gx0 is None:
            self._Gx0 = [np.bincount(b.rows, weights=b.vals * self.x0[b.cols],
                                     minlength=self.n_states) for b in self.blocks]
        return self._Gx0

    # ----------------------------------------------------------- parameters
    def parameters(self) -> dict:
        """Kinetics parameters in both conventions and their differences.
        With flow: the flowing operator convention (card D8), the static
        operator of the same columns ('static'), the flow scalars ('flow':
        k_flow, k_static, drho_circ) and the static P3 convention."""
        if self._flow is not None:
            return self._flow_parameters()
        psi, k = self.psi, self.k
        gx = self.G_x0()
        beta_op = np.array([float(psi @ gx[f]) / k for f in range(1, self.n_families + 1)])
        lam_c = float(psi @ self._G_times([b.kernel.mean[b.kidx] for b in self.blocks],
                                          self.x0)) / k
        delay = float(np.sum(beta_op / self.lam))
        out = {'operator': {
            'beta_by_family': beta_op.tolist(), 'beta': float(beta_op.sum()),
            'beta_prompt_type': float(psi @ gx[0]) / k,
            'Lambda_c_s': lam_c, 'delay_part_s': delay, 'residue_s': lam_c + delay,
            'definition': 'beta_f = psi^T G_f x0 / k, Lambda_c = psi^T (sum_i G_i o T_i) x0 / k '
                          '(T_i: declared means of the kernel used; psi^T x0 = 1)',
            'delayed_kernel': self.delayed_kernel, 'kernel_policy': self.kernel_policy}}
        p3 = self.p3_parameters()
        out['p3'] = p3
        diff = {'beta_op_over_p3_minus_1': float(beta_op.sum() / p3['beta'] - 1.0),
                'beta_by_family_op_over_p3_minus_1':
                    (beta_op / np.asarray(p3['beta_by_family']) - 1.0).tolist()}
        if p3['Lambda_TFM_s'] is not None:
            diff['Lambda_c_op_over_k_Lambda_TFM_minus_1'] = float(
                lam_c / (k * p3['Lambda_TFM_s']) - 1.0)
        diff['note'] = ('Lambda_c = k Lambda_TFM and beta_op = beta_p3 when x0 is proportional '
                        'to the birth fraction and the kernel means are the eigenvalue element '
                        'means of the P3 rows')
        out['difference'] = diff
        return out

    def p3_parameters(self) -> dict:
        """The P3 convention (tools/tfm_b_p3.resolved_parameters): beta over the
        operator's active columns (birth-fraction weighted, importance psi of
        the receiving group), Lambda_TFM from the moment rows summed over all
        births (status-3 included; None without rows). With flow: on the
        static Perron pair (the static operator's P3 values)."""
        psi_v, k_v = (self.psi, self.k) if self._flow is None else \
            (self.psi_static, self.k_static)
        ng, n = self.sg.shape
        psi_m = np.zeros((ng, n))
        for g in range(ng):
            psi_m[g][self.idx[g]] = psi_v[self.off[g]:self.off[g + 1]]
        w = psi_m[self.gmap]                                     # (i, d)
        num = (w * self._p_rows).sum(axis=1)
        beta_i = num[1:] / num.sum()
        lam = None
        if self._rows is not None:
            lam = float((w * self._rows[1]).sum() / (k_v * (w * self._rows[0]).sum()))
        return {'beta_by_family': beta_i.tolist(), 'beta': float(beta_i.sum()), 'k': k_v,
                'Lambda_TFM_s': lam,
                'definition': 'tools/tfm_b_p3.resolved_parameters (P3 convention)'}

    def residue(self) -> dict:
        """Low-frequency residue psi^T K1 x0 (K1 = -dK/ds(0) from the declared
        kernel means, psi^T x0 = 1) and its two parts."""
        k1 = self.K1()
        val = float(self.psi @ (k1 @ self.x0))
        p = self.parameters()['operator']
        scale = self.k / self.k_norm
        return {'psi_K1_x0_s': val, 'delay_part_s': p['delay_part_s'] * scale,
                'flight_part_s': p['Lambda_c_s'] * scale, 'normalization': self.normalization}

    # ------------------------------------------------------- static products
    def bin_values(self, state_vector) -> np.ndarray:
        """Sum a state vector over the groups onto the mesh bins (n_bins,)."""
        v = np.asarray(state_vector)
        out = np.zeros(self.n_bins, dtype=np.result_type(v.dtype, float))
        np.add.at(out, self.state_bin, v)
        return out

    def production_by_type_rows(self) -> np.ndarray:
        """(C + 1, n_bins): steady production of each type per destination bin,
        Y_i0 = G_i x0 / k at unit birth rate."""
        return np.stack([self.bin_values(y / self.k) for y in self.G_x0()])

    def static_products(self) -> dict:
        """k, births (the fission source), delayed-born births, precursors
        C0_f = Y_f0/lambda_f and production per bin, all at unit steady birth
        rate. Production per bin is a local-power proxy: watts would need
        kappa-Sigma_f, which the exports do not carry."""
        if self._flow is not None:
            return self._flow_static_products()
        y = self.production_by_type_rows()
        prod = y.sum(axis=0)
        ng = len(self.groups)
        return {'k': self.k, 'sum_M': self.sum_M, 'k_over_sum_M_minus_1': self.k_over_sum_M_minus_1,
                'births_per_bin': self.bin_values(self.x0),
                'births_per_group_and_bin': np.stack([self.bin_values(
                    np.where(self.state_group == g, self.x0, 0.0)) for g in range(ng)]),
                'fission_source': prod / prod.sum(),
                'production_per_bin': prod,
                'production_by_type_per_bin': y,
                'delayed_born_births_per_bin': y[1:].sum(axis=0),
                'precursors_per_bin': y[1:] / self.lam[:, None],
                'units': {'births_per_bin': 'births/s per unit steady birth rate',
                          'production_per_bin': 'neutrons produced/s per unit steady birth rate '
                                                '(local-power proxy; watts need kappa-Sigma_f)',
                          'delayed_born_births_per_bin': 'delayed emission/s per unit steady '
                                                         'birth rate (= delayed production at '
                                                         'steady state)',
                          'precursors_per_bin': 's: precursor population per unit steady birth '
                                                'rate, C0_f = Y_f0 / lambda_f',
                          'fission_source': 'fraction of the steady production (sum 1)'}}

    def _flow_static_products(self) -> dict:
        """static_products() of a flowing operator: production by type per
        bin at the creation site; delayed emission per bin through E_f(0)
        (kept emissions: bins with a state of the receiving group); the
        in-model precursor population per bin emission_f / lambda_f."""
        y = self.production_by_type_rows()
        prod = y.sum(axis=0)
        ng = len(self.groups)
        gx = self.G_x0()
        em = np.stack([self.bin_values(self._flow_apply(f, 'E0', gx[f]) / self.k)
                       for f in range(1, self.n_families + 1)])
        return {'k': self.k, 'k_static': self.k_static, 'sum_M': self.sum_M,
                'k_over_sum_M_minus_1': self.k_over_sum_M_minus_1,
                'births_per_bin': self.bin_values(self.x0),
                'births_per_group_and_bin': np.stack([self.bin_values(
                    np.where(self.state_group == g, self.x0, 0.0)) for g in range(ng)]),
                'fission_source': prod / prod.sum(),
                'production_per_bin': prod,
                'production_by_type_per_bin': y,
                'delayed_emission_by_family_per_bin': em,
                'delayed_born_births_per_bin': em.sum(axis=0),
                'precursors_per_bin': em / self.lam[:, None],
                'no_column_share': self._flow.records['no_column_share'],
                'out_of_model_share': self._flow.records['out_of_model_share'],
                'units': {'births_per_bin': 'births/s per unit steady birth rate (flowing)',
                          'production_per_bin': 'neutrons produced/s per unit steady birth rate '
                                                '(at the fission site; local-power proxy)',
                          'delayed_emission_by_family_per_bin': 'delayed emission/s per unit '
                                                                'steady birth rate (E_f(0) of '
                                                                'the creation; kept emissions)',
                          'precursors_per_bin': 's: in-model precursor population per unit '
                                                'steady birth rate, emission_f / lambda_f',
                          'fission_source': 'fraction of the steady production (sum 1)'}}

    # --------------------------------------------------------------- records
    def form_shares(self) -> dict:
        """Share of the steady production (G_i x0 / k per element) carried by
        each kernel form, in total and per production type, with the element
        counts, and the share on total-moment fallbacks."""
        flows = [b.vals * self.x0[b.cols] for b in self.blocks]
        tot = float(sum(f.sum() for f in flows))
        per_form, per_type, counts = {}, {}, {}
        fb = 0.0
        for b, flow in zip(self.blocks, flows):
            t = {}
            if b.vals.size:
                fe = b.form_of[b.kidx]
                for form in sorted(set(b.form_of)):
                    sh = float(flow[fe == form].sum() / tot)
                    t[form] = sh
                    per_form[form] = per_form.get(form, 0.0) + sh
                    counts[form] = counts.get(form, 0) + int(np.count_nonzero(b.form_of == form))
                if b.moment_fallback is not None and b.moment_fallback.any():
                    fb += float(flow[b.moment_fallback[b.kidx]].sum() / tot)
            per_type[str(b.i)] = t
        out = {'share': per_form, 'share_by_type': per_type, 'n_elements': counts,
               'total_moment_fallback_share': fb,
               'definition': 'share of the steady production G_i x0 / k carried by the elements '
                             'of each form (sums to 1); n_elements counts (type, mesh element) '
                             'kernels'}
        if getattr(self, '_resolved', False):        # TASK-20261121-03 P1c
            sh, cnt = 0.0, {}
            for b, flow in zip(self.blocks, flows):
                if b.slice_fallback is not None and b.vals.size:
                    sh += float(flow[b.slice_fallback[b.kidx]].sum() / tot)
                    cnt[str(b.i)] = int(np.count_nonzero(b.slice_fallback))
            out.update(born_slice_fallback_share=sh, born_slice_fallback_elements=cnt,
                       born_slice_fallback_definition=(
                           'resolved born kernels: share of the steady production on (type, '
                           'born group, element) kernels whose born-group slice lacks a '
                           'positive M0 or M1 (they take the independent moments), and their '
                           'count per production type'))
        return out

    def kernel_info(self) -> dict:
        return {str(b.i): (b.kernel.info() if b.kernel is not None else None)
                for b in self.blocks}

    def record(self) -> dict:
        """Manifest-ready description (pass through validate._jsonable)."""
        ng = len(self.groups)
        mom = None
        if self.moments is not None:
            mom = {'label': self.moments.label, 'delayed_origin': self.moments.delayed_origin,
                   'delayed_shared_by_families': self.moments.shared_delayed(),
                   'derived_rows_check': self.moments.derived_rows_check}
        out = {
            'mesh': self.mesh_key, 'n_bins': self.n_bins, 'n_families': self.n_families,
            'grouping': self.grouping, 'groups': self.groups, 'n_states': self.n_states,
            'n_states_per_group': [int(len(self.idx[g])) for g in range(ng)],
            'typeblind': self.typeblind, 'normalization': self.normalization,
            'k': self.k, 'k_norm': self.k_norm, 'sum_M': self.sum_M,
            'k_over_sum_M_minus_1': self.k_over_sum_M_minus_1,
            'right_vs_birth_fraction_max_abs': self.right_vs_birth_fraction_max_abs,
            'perron': self.perron, 'most_negative_prompt_clipped': self.most_negative_prompt,
            'dropped_production_share': self.dropped_production_share,
            'column_status_counts': {STATUS_CODES[c]: int((self.status == c).sum())
                                     for c in range(4)},
            'kernel_policy': self.kernel_policy, 'delayed_kernel': self.delayed_kernel,
            'shape_source': self.shape_source, 'shape_moments': self.shape_label,
            'form_shares': self.form_shares(), 'kernels': self.kernel_info(),
            'moments': mom, 'fixed_source': self.fixed_source_info,
            'born_type_independence_assumption': (BORN_TYPE_ASSUMPTION
                                                  if not getattr(self, '_resolved', False)
                                                  else None),
            'absorption': None if self.absorption is None else self.absorption.record(),
            'parameters': self.parameters(), 'dense': self.dense,
            'dense_max_states': DENSE_MAX_STATES, 'provenance': self.provenance,
            'applicability': APPLICABILITY}
        if getattr(self, 'born_kernels', 'independent') != 'independent':    # P1c
            out['born_kernels'] = {
                'born_kernels': self.born_kernels, 'resolved': self._resolved,
                'born_slices': self.born_slices,
                'definition': (BORN_KERNELS_DEFINITION if self._resolved else
                               "grouping blind: one born group; identical to 'independent'")}
        if getattr(self, '_fs_born', None) is not None:
            out['fixed_source_born'] = self._fs_born
        if self._flow is not None:
            out['flow'] = self._flow.record(self)
            out['applicability'] = FLOW_APPLICABILITY
        if self.delayed_columns is not None:          # TASK-20261012-04 P7b (W3)
            dc = self.delayed_columns
            out['delayed_columns'] = dict(self._dc_record, label=dc.label, source=dc.record,
                                          n_bins_with_column=int(dc.bins.size),
                                          columns_definition=DELAYED_COLUMNS_DEFINITION,
                                          born_type_independence='prompt-born columns only '
                                          '(replaced elements have their own kernels, Q34)',
                                          absorption='not carried: the columns replace '
                                          'production only (absorption mode and detector '
                                          'refused)')
        return out


# ---------------------------------------------------------------- absorption

def _absorption_moments(absorption, nt: int, n: int) -> np.ndarray:
    """The (T, 3, n, n) born-type absorption moments, checked: finite and
    nonnegative to -1e-12 x max (the P1 tally rule; such roundoff is set to
    0). Read-only copy."""
    a = np.array(absorption, dtype=float)
    if a.shape != (nt, 3, n, n):
        raise ValueError(f'absorption moments must have shape (T, 3, n, n) = {(nt, 3, n, n)}, '
                         f'got {a.shape}')
    if not np.all(np.isfinite(a)):
        raise TFMDataError('born-type absorption moments are not finite')
    amax = float(np.max(np.abs(a))) if a.size else 0.0
    if a.size and float(a.min()) < -1e-12 * amax:
        raise TFMDataError(f'born-type absorption moments are negative (min {float(a.min()):.3e})')
    np.clip(a, 0.0, None, out=a)
    a.flags.writeable = False
    return a


class AbsorptionData:
    """Born-type absorption per birth on an operator's states (TFM-C P2b).

    Input ``mom`` (T, 3, n, n): absorptions x s^m in ``dest`` per source
    neutron, by the born type t of the birth in ``born``
    (``bt_absorption_mom``; the joint normalization of ``bt_nu_fission``).
    On the operator's grouping

        Ab^(h)[d, b] = sum_{t in h} mom[t, 0, d, b] / s_h[b]    (active columns (h, b))

    is the absorption in bin d per birth of group h in bin b. It is **not**
    divided by k: absorption per birth is a transport property, and the
    critical normalization rescales production only (a 1-G infinite medium
    absorbs one neutron per birth whatever its k). Rows are all mesh bins
    (absorption also happens where nothing is born); columns are states.

    * ``steady_by_group`` (n_groups, n_bins): ``A0^(h)[d] = sum_b Ab^(h)[d,
      b] x0[(h, b)]``, the steady absorption in d of group-h-born neutrons
      per unit steady birth rate; ``steady`` (n_bins,) their sum.
    * ``kernel``: the time kernel of every entry from its own moments M0..M2
      (form ``kernel_form``: 'two_moment' default, 'gamma' or 'exponential'
      as diagnostics), built on first use (the absorption detector) and
      refused (TFMDataError) if any entry is refused.
    * ``dropped_share``: share of the M0 tally on inactive columns (births of
      a group outside its stationarity birth fraction), dropped like the
      status-3 production columns.
    * ``bins_without_births``: bins with steady absorption and no birth
      state; closure B is refused there (``share_in_bins_without_births``).
    """

    def __init__(self, op, mom, kernel_form: str = 'two_moment'):
        if kernel_form not in ABSORPTION_KERNELS:
            raise ValueError(f'absorption kernel {kernel_form!r} not in {ABSORPTION_KERNELS}')
        mom = np.asarray(mom, dtype=float)
        nt, n = op.n_born_types, op.n_bins
        if mom.shape != (nt, 3, n, n):
            raise ValueError(f'absorption moments must have shape {(nt, 3, n, n)}')
        self.kernel_form = kernel_form
        self.n_bins, self.n_states = n, op.n_states
        ng = len(op.groups)
        total = float(mom[:, 0].sum())
        rows, cols, vals, moms, grp = [], [], [], [], []
        dropped = 0.0
        for h, members in enumerate(op.groups):
            born = [t for t in members if t < nt]
            if not born:
                continue
            m = mom[born[0]].copy()
            for t in born[1:]:
                m += mom[t]
            act = op.act[h]
            dropped += float(m[0][:, ~act].sum())
            ih = op.idx[h]
            blk = m[0][:, ih] / op.sg[h][ih][None, :]
            d_, j_ = np.nonzero(blk > 0)
            rows.append(d_)
            cols.append(op.off[h] + j_)
            vals.append(blk[d_, j_])
            moms.append(m[:, d_, ih[j_]])
            grp.append(np.full(d_.size, h))
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
        self.rows = cat(rows, np.int64)
        self.cols = cat(cols, np.int64)
        self.vals = cat(vals, float)
        self.group = cat(grp, np.int64)
        self.moments = np.concatenate(moms, axis=1) if moms else np.zeros((3, 0))
        self.dropped_share = dropped / total if total > 0 else 0.0
        a0 = np.zeros((ng, n))
        np.add.at(a0, (self.group, self.rows), self.vals * op.x0[self.cols])
        self.steady_by_group = a0
        self.steady = a0.sum(axis=0)
        has_state = np.zeros(n, dtype=bool)
        has_state[op.state_bin] = True
        self.has_births = has_state
        self.bins_without_births = np.flatnonzero((self.steady > 0) & ~has_state)
        tot = float(self.steady.sum())
        self.share_in_bins_without_births = (float(self.steady[self.bins_without_births].sum())
                                             / tot if tot > 0 else 0.0)
        for arr in (self.rows, self.cols, self.vals, self.group, self.moments,
                    self.steady_by_group, self.steady):
            arr.flags.writeable = False
        self._kernel = None
        self._eval = (None, None)

    @property
    def kernel(self) -> kn.ElementKernel:
        """The per-entry absorption time kernel (built on first use)."""
        if self._kernel is None:
            m0, m1, m2 = self.moments
            if self.kernel_form == 'exponential':
                k = kn.exponential(m0, m1)
            elif self.kernel_form == 'gamma':
                k = kn.gamma(m0, m1, m2)
            else:
                k = kn.two_moment(m0, m1, m2)
            if not k.valid.all():
                raise TFMDataError(f'absorption kernel: {int((~k.valid).sum())} entries refused '
                                   f'by the {k.form} kernel (c2 below -tau; c2 min '
                                   f'{float(np.min(k.c2)):.3e})')
            self._kernel = k
        return self._kernel

    def F(self, s) -> np.ndarray:
        """The kernel values of every entry at s (cached for the last s)."""
        s = complex(s)
        if self._eval[0] != s:
            self._eval = (s, self.kernel.F(s))
        return self._eval[1]

    def row(self, s, bin_mask) -> np.ndarray:
        """Absorption in the masked dest bins per birth of each state at s:
        ``sum_{d in mask} Ab^(h)[d, b] F_abs^(h)[d, b](s)`` (n_states,);
        s = 0 gives the steady absorption per birth (F(0) = 1)."""
        s = complex(s)
        f = np.ones(self.vals.size, dtype=complex) if s == 0 else self.F(s)
        w = self.vals * f * np.asarray(bin_mask, dtype=float)[self.rows]
        out = np.bincount(self.cols, weights=w.real, minlength=self.n_states).astype(complex)
        out += 1j * np.bincount(self.cols, weights=w.imag, minlength=self.n_states)
        return out

    def record(self) -> dict:
        out = {'source': 'born-type absorption moments (bt_absorption_mom)',
               'definition': 'Ab^(h)[d, b] = sum_{t in h} mom[t, 0, d, b] / s_h[b] on the active '
                             'columns: absorption in d per birth of group h in b, not divided by k '
                             '(the critical normalization rescales production only)',
               'n_entries': int(self.vals.size), 'kernel_form': self.kernel_form,
               'steady_absorption_per_birth': float(self.steady.sum()),
               'steady_by_group': self.steady_by_group.sum(axis=1).tolist(),
               'bins_without_births': self.bins_without_births.tolist(),
               'share_in_bins_without_births': self.share_in_bins_without_births,
               'dropped_share': self.dropped_share}
        if self._kernel is not None:
            out['kernel'] = self._kernel.info()
        return out


# ----------------------------------------------------------- from a dataset

def fixed_source_data(binding, ds, mesh: str = 'A') -> dict:
    """The binned-kernel inputs of a fixed-source binding for replica ds:
    the kernel's time histogram ``a`` (dest, born, time), its tallied
    moments ``m`` and the time edges. Refused unless the binding passed, is
    on this mesh and holds ds."""
    if binding.record.refused:
        raise TFMDataError('the fixed-source binding was refused')
    bmesh = binding.record.subject.get('mesh', 'A')
    if bmesh != mesh:
        raise TFMDataError(f'the fixed-source binding is on mesh {bmesh}, not {mesh}')
    if not any(r is ds or r.manifest_sha256 == ds.manifest_sha256 for r in binding.replicas):
        raise TFMDataError(f'{ds.label} is not one of the bound replicas')
    k = binding.kernel
    out = {'a': k.load('nu_fission_time', mesh), 'm': k.load('nu_fission_mom', mesh),
           'edges': k.time_edges['time'], 'kernel': k.label,
           'kernel_npz_sha256': (k.files.get('npz') or {}).get('sha256'),
           'no_kernel_share': binding.no_kernel_share.get(ds.label)}
    # TASK-20261121-03 P1c: a prompt-born-only kernel (born: prompt) and the common
    # support of a kernel set (support: common); keys only when set
    if getattr(binding, 'born', None) is not None:
        out['born'] = binding.born
    if getattr(binding, 'support_mask', None) is not None:
        out['support'] = 'common'
        out['support_mask'] = binding.support_mask
    return out


def operator_inputs(ds, mesh: str = 'A', *, binding=None,
                    allow_typeblind: bool = False, born_kernels: str = 'independent') -> dict:
    """The :meth:`TFMOperator.from_arrays` data inputs of one validated TFM-B
    eigenvalue export on one mesh (what :func:`build_operator` reads):
    ``nu_bt``, ``de_bt``, ``lam``, ``moments``, ``rows``, ``fixed_source``,
    ``typeblind``, ``absorption``, ``mesh_key`` and ``provenance``, plus the
    pooling tallies ``decay_rate`` and ``delayed_global`` (family vectors,
    None when the export has none). Refusals as :func:`build_operator`. born_kernels
    'resolved' (TASK-20261121-03 P1c) also reads the born-type moments
    (``moments.born_type``, :func:`born_type_moments`), except under grouping 'blind'
    (the caller passes 'independent' there)."""
    from .validate import require_kinetics
    require_kinetics(ds, allow_typeblind=allow_typeblind)
    if mesh not in ds.meshes:
        raise TFMDataError(f'{ds.label}: no mesh {mesh}')
    lam = np.asarray(ds.load('decay_constant', None, 'value'), dtype=float)
    fs = None if binding is None else fixed_source_data(binding, ds, mesh)
    moments = moment_set(ds, mesh, born_types=born_kernels == 'resolved')
    total = moments.total
    if ds.producer.born_type:
        nu = ds.load('bt_nu_fission', mesh)
        de = ds.load('bt_delayed_nu_fission', mesh)
        typeblind = False
    else:
        nu = total[0][None]
        de = (ds.load('delayed_nu_fission_mom', mesh)[0] if ds.has('delayed_nu_fission_mom', mesh)
              else ds.load('delayed_nu_fission', mesh))[None]
        typeblind = True
    if ds.has('delayed_nu_fission_rowmom', mesh):
        dl_rows = ds.load('delayed_nu_fission_rowmom', mesh)
    elif ds.has('delayed_nu_fission_mom', mesh):
        dl_rows = ds.load('delayed_nu_fission_mom', mesh).sum(axis=2)
    else:
        dl_rows = None
    if dl_rows is not None:
        rows = moment_rows(total, dl_rows)
    else:            # P2 R1: no delayed time-moment rows; total rows (exact for 'blind')
        rows = np.zeros((3, lam.size + 1, total.shape[1]))
        rows[:, 0] = total.sum(axis=2)
    # born-type absorption moments (TFM-B P3 mesh A): the closure-B absorption
    # mode and the absorption detector; other meshes and exports carry none
    absorption = (ds.load('bt_absorption_mom', mesh)
                  if (not typeblind and ds.has('bt_absorption_mom', mesh)) else None)
    prov = {'dataset': ds.label, 'manifest_sha256': ds.manifest_sha256,
            'npz_sha256': (ds.files.get('npz') or {}).get('sha256'), 'mesh': mesh,
            'seed': ds.seed, 'build': list(ds.build),
            'absorption': 'bt_absorption_mom' if absorption is not None else None}
    decay_rate = delayed_global = None
    if ds.has('decay_rate', None) and ds.has('delayed_nu_fission_global', None):
        decay_rate = np.asarray(ds.load('decay_rate', None), dtype=float)
        delayed_global = np.asarray(ds.load('delayed_nu_fission_global', None), dtype=float)
    return {'nu_bt': nu, 'de_bt': de, 'lam': lam, 'moments': moments, 'rows': rows,
            'fixed_source': fs, 'typeblind': typeblind, 'absorption': absorption,
            'mesh_key': mesh, 'provenance': prov, 'decay_rate': decay_rate,
            'delayed_global': delayed_global}


DATA_INPUTS = ('nu_bt', 'de_bt', 'lam', 'moments', 'rows', 'fixed_source', 'typeblind',
               'absorption', 'mesh_key', 'provenance')


def born_inputs(born_kernels: str, grouping: str) -> str:
    """The born_kernels value :func:`operator_inputs` reads the data for: 'resolved' only
    when the operator resolves born groups (grouping 'blind' has one: it reads nothing new,
    so its arrays are those of 'independent' bit for bit)."""
    return 'resolved' if (born_kernels == 'resolved' and grouping != 'blind') else 'independent'


def born_input_kw(born_in: str) -> dict:
    """The :func:`operator_inputs` keyword for a :func:`born_inputs` value: none for
    'independent', so the default call is the call it was (callers that substitute
    ``operator_inputs`` keep their signature)."""
    return {} if born_in == 'independent' else {'born_kernels': born_in}


def build_operator(ds, mesh: str = 'A', *, grouping: str = 'pooled',
                   normalization: str = 'critical', kernel_policy=None,
                   delayed_kernel: str = 'element', binding=None,
                   shape_moments: MomentSet | None = None,
                   allow_typeblind: bool = False,
                   absorption_kernel: str = 'two_moment', flow=None,
                   delayed_columns: DelayedColumns | None = None,
                   born_kernels: str = 'independent') -> TFMOperator:
    """The kinetics operator of one validated TFM-B eigenvalue export.

    ds: a :class:`~msrnoise.tfm.dataset.TFMDataset` (a P3 born-type export;
    a P2 type-blind one only with ``allow_typeblind`` and grouping 'blind').
    binding: a :class:`~msrnoise.tfm.validate.KernelBinding` holding ds;
    it enables the binned forms, and the default policy is then
    'binned_moment>two_moment' (elements without a fixed-source tally use
    two_moment from the eigenvalue moments). shape_moments: pooled shape
    moments (:func:`pool_moment_sets`; ``shape_source='pooled'``); None =
    ``'own'``. A born-type export that carries ``bt_absorption_mom`` on the
    mesh (TFM-B P3: mesh A) gives the operator its absorption data
    (:class:`AbsorptionData`, kernel form ``absorption_kernel``); without
    it the absorption mode and detector are refused. flow: None (static
    fuel) or a :class:`~msrnoise.tfm.flow.FlowNetwork` on the mesh's bins
    (:meth:`TFMOperator.from_arrays`). delayed_columns: None (eigen
    columns) or a :class:`DelayedColumns` on the mesh (replaced delayed-born
    columns, :meth:`TFMOperator.from_arrays`; the binding's
    ``DelayedColumnBinding.columns``). The data inputs are
    :func:`operator_inputs`."""
    inp = operator_inputs(ds, mesh, binding=binding, allow_typeblind=allow_typeblind,
                          **born_input_kw(born_inputs(born_kernels, grouping)))
    kw = {} if delayed_columns is None else {'delayed_columns': delayed_columns}
    if born_kernels != 'independent':
        kw['born_kernels'] = born_kernels
    return TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, grouping=grouping,
                                   normalization=normalization, kernel_policy=kernel_policy,
                                   delayed_kernel=delayed_kernel, shape_moments=shape_moments,
                                   absorption_kernel=absorption_kernel, flow=flow, **kw)
