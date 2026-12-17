"""Energy-resolved continuation (continuation E) of the born-type TFM (card
TASK-20261207-02 E2; ``docs/TFM_ENERGY_RESOLVED.md`` sections 2-3).

A perturbation that changes a removal in bin p and energy group g acts, to
first order, as a signed source of neutrons injected at the site
``j = (p, g)``: ``a_j = -delta Sigma_x(j) phi0_j`` neutrons per unit time
per unit steady birth rate (an absorber removes, a scattering change from
g to g'' removes at g and adds at g''). Its response needs the future of a
neutron injected at j, which the born-type TFM does not carry: closure B
(:class:`msrnoise.tfm.modes.AbsorptionMode`) replaces it by the future of
the bin's average birth, exact only in one group.

Injection columns (:class:`InjectionColumns`): ``P[t, d, j]``, the
production of type t (0 prompt, f delayed family f) in bin d per neutron
injected at site j, with its time moments ``moments[m, t, d, j]``
(m = 0, 1, 2; ``M0 == P``) and optionally the absorption columns
``absorption[m, d, j]`` (absorptions in d per injected neutron). They form a
rectangular space-energy Green's function of the fission production. Each
nonzero element (t, d, j) carries a time kernel ``F[t, d, j](s)``: the
eigenvalue-moment form of the operator's kernel policy built on these
moments (``two_moment`` by default, ``gamma`` or ``exponential``), or the
exact kernels of a manufactured system (``exact_kernels``, one
:class:`~msrnoise.tfm.kernels.ExactField` per type over ``(n_bins,
n_sites)``; :class:`msrnoise.tfm.manufactured_mg.ManufacturedMG`).

Continuation E (:class:`InjectionMode`), on a static-fuel operator of any
grouping, with ``k = op.k_norm``:

    q_E(s)[(g(t), d)] = (H_t(s)/k) sum_j a_j P[t, d, j] F[t, d, j](s)

is the source of real births (``g(t) = op.gmap[t]``, ``H_0 = 1``,
``H_f = lambda_f/(lambda_f + s)``); the solver returns
``R(s) (I - K(s))^-1 q_E + direct``, with the direct terms the response of
the injected neutrons themselves:

* production detector in region R (at the fission instant, no H):
  ``(1/k) sum_j a_j sum_t sum_{d in R} P[t, d, j] F[t, d, j](s)``;
* absorption detector: ``sum_j a_j sum_{d in R} A[d, j] F_abs[d, j](s)``
  (the injected neutrons' absorptions) plus the perturbation's own
  absorptions in R (``absorbed``: an absorber's removed neutrons, ``-a``);
* births detector: none (injected neutrons are not births).

The ``'own'`` normalization and the electronics factor of the detector
apply to the direct terms as to the row. Under
``delayed_kernel='instantaneous'`` the delayed types of ``q_E`` (and of a
``'kinetics'`` production detector's direct term) take ``F = 1``, as the
operator's K(s) does. In one group ``P[:, :, (p, 0)]`` is the born-type
column of bin p and continuation E equals closure B; in G-group FV
(no flow) it is exact (``docs/TFM_ENERGY_RESOLVED.md`` 3.3). At ``s = 0``,
``psi^T q_E(0)`` is first-order perturbation theory with the
energy-resolved adjoint (3.4): :func:`injection_importance`.

Energy groups: ``edges_eV`` holds G + 1 strictly increasing, finite,
nonnegative edges (OpenMC order); group g = 0 is the highest energy
(msrnoise convention, ``docs/CONVENTIONS.md``), so group g spans
``[edges_eV[G - 1 - g], edges_eV[G - g]]``.

Refusals (TFMDataError unless stated): a flowing operator (D4, deferred);
columns on another number of bins or production types than the operator;
a site bin outside the operator's bins; production of a type in a bin
without a state of that type's birth group (for any site with a nonzero
strength); an absorption detector without absorption columns or without
``absorbed``; a kernel refused by its form (``c2`` below ``-tau``); the
``exact`` form without exact kernels. Malformed arrays, sites, edges and
strengths raise ValueError (non-finite or negative ``P``, ``M0 != P``,
shapes, duplicate sites, edges not strictly increasing or not of length
G + 1, a site group >= G) or TFMDataError (a strength for a site without
a column). ``realization_input`` raises: the source carries the flight
kernel.

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import weakref

import numpy as np

from . import kernels as kn
from .layout import TFMDataError
from .modes import Mode, bin_mask

KERNEL_FORMS = ('two_moment', 'gamma', 'exponential', 'exact')
# InjectionMode(missing_states=): 'refuse' (default) or the opt-in 'drop' (owner 2026-12-10,
# TASK-20261207-02 E4b: production into bins with no birth state left out of q_E, its share
# recorded, refused above DROPPED_SHARE_MAX of the production)
MISSING_STATES = ('refuse', 'drop')
DROPPED_SHARE_MAX = 1e-3
CONTINUATION_E = ('energy-resolved continuation: each injected (or removed) neutron at (bin, '
                  'group) keeps its own future through the injection columns; the born-type '
                  'states carry the later generations')
CONTINUATION_E_EXACT = ('exact in G-group FV and the G-group infinite medium (no flow); in '
                        'continuous-energy transport the error is the within-group, within-bin '
                        'and direction averaging only')
M0_RTOL = 1e-12               # |moments[0] - P| <= M0_RTOL x max|P|


def _float_array(x, what, ndim):
    a = np.asarray(x)
    if a.dtype.kind not in 'fiu' or a.ndim != ndim:
        raise ValueError(f'{what} must be a real {ndim}-D array, got dtype {a.dtype} and shape '
                         f'{a.shape}')
    a = np.array(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{what} must be finite')
    return a


class InjectionColumns:
    """Injection columns of one mesh (module docstring).

    P (T, n, J): type-t production in bin d per neutron injected at site j;
    moments (3, T, n, J), ``moments[0] == P`` (within 1e-12 of max|P|);
    sites: J pairs (bin, group), unique; edges_eV (G + 1,) strictly
    increasing; absorption: optional (3, n, J) absorption columns with
    moments; exact_kernels: optional ExactField (every type) or ``{t:
    ExactField}`` over (n, J); absorption_exact: optional ExactField of the
    absorption columns; label: free text."""

    def __init__(self, P, moments, sites, edges_eV, *, absorption=None, exact_kernels=None,
                 absorption_exact=None, label=None):
        p = _float_array(P, 'P', 3)
        if np.any(p < 0):
            raise ValueError(f'P must be nonnegative (min {float(p.min()):.3e})')
        T, n, J = p.shape
        if T < 1 or n < 1 or J < 1:
            raise ValueError(f'P must have at least one type, bin and site, got {p.shape}')
        mom = _float_array(moments, 'moments', 4)
        if mom.shape != (3, T, n, J):
            raise ValueError(f'moments must have shape (3, T, n, J) = {(3, T, n, J)}, got '
                             f'{mom.shape}')
        pmax = float(p.max())
        if float(np.max(np.abs(mom[0] - p))) > M0_RTOL * pmax:
            raise ValueError('moments[0] must equal P (within 1e-12 of max P)')
        e = _float_array(edges_eV, 'edges_eV', 1)
        if e.size < 2 or not np.all(np.diff(e) > 0) or e[0] < 0:
            raise ValueError('edges_eV must hold G + 1 >= 2 nonnegative, strictly increasing '
                             'edges')
        G = e.size - 1
        st = list(sites)
        if len(st) != J:
            raise ValueError(f'{len(st)} sites for {J} columns')
        clean = []
        for s_ in st:
            try:
                b, g = s_
            except (TypeError, ValueError):
                raise ValueError(f'site {s_!r} is not a (bin, group) pair') from None
            for v in (b, g):
                if isinstance(v, (bool, np.bool_)) or not float(v).is_integer():
                    raise ValueError(f'site {s_!r}: bin and group must be integers')
            b, g = int(b), int(g)
            if b < 0 or b >= n:
                raise ValueError(f'site {s_!r}: bin outside 0..{n - 1}')
            if g < 0 or g >= G:
                raise ValueError(f'site {s_!r}: group outside 0..{G - 1} (G = {G} from edges_eV)')
            clean.append((b, g))
        if len(set(clean)) != J:
            raise ValueError('sites must be unique')
        if absorption is not None:
            ab = _float_array(absorption, 'absorption', 3)
            if ab.shape != (3, n, J):
                raise ValueError(f'absorption must have shape (3, n, J) = {(3, n, J)}, got '
                                 f'{ab.shape}')
            if np.any(ab[0] < 0):
                raise ValueError('absorption M0 must be nonnegative')
            ab.flags.writeable = False
        else:
            ab = None
        if exact_kernels is not None and not isinstance(exact_kernels, (dict, kn.ExactField)):
            raise ValueError('exact_kernels must be an ExactField or {type: ExactField}')
        if isinstance(exact_kernels, dict):
            bad = [t for t in exact_kernels if not (0 <= int(t) < T)
                   or not isinstance(exact_kernels[t], kn.ExactField)]
            if bad:
                raise ValueError(f'exact_kernels: invalid entries {bad}')
        if absorption_exact is not None and not isinstance(absorption_exact, kn.ExactField):
            raise ValueError('absorption_exact must be an ExactField')
        for a in (p, mom, e):
            a.flags.writeable = False
        self.P, self.moments, self.edges_eV, self.absorption = p, mom, e, ab
        self.sites = tuple(clean)
        self.n_types, self.n_bins, self.n_sites, self.n_groups = T, n, J, G
        self.site_index = {s_: i for i, s_ in enumerate(self.sites)}
        self.exact_kernels = exact_kernels
        self.absorption_exact = absorption_exact
        self.label = label
        self._kernels = {}
        self._abs_kernel = {}

    # ------------------------------------------------------------- kernels
    def elements(self, t):
        """(d, j, P values) of the nonzero type-t elements."""
        d, j = np.nonzero(self.P[t])
        return d, j, self.P[t][d, j]

    def kernel(self, t, form):
        """The time kernel of the nonzero type-t elements under ``form``."""
        key = (int(t), form)
        if key not in self._kernels:
            d, j, _ = self.elements(t)
            if form == 'exact':
                ex = self.exact_kernels
                ex = ex.get(t) if isinstance(ex, dict) else ex
                if ex is None:
                    raise TFMDataError(f'injection columns: no exact kernel for type {t}')
                ker = ex.restrict(d, j)
            else:
                mm = self.moments[:, t][:, d, j]
                if form == 'exponential':
                    ker = kn.exponential(mm[0], mm[1])
                elif form == 'gamma':
                    ker = kn.gamma(mm[0], mm[1], mm[2])
                elif form == 'two_moment':
                    ker = kn.two_moment(mm[0], mm[1], mm[2])
                else:
                    raise ValueError(f'kernel form {form!r} not in {KERNEL_FORMS}')
                if not ker.valid.all():
                    raise TFMDataError(f'injection columns: {int((~ker.valid).sum())} type-{t} '
                                       f'elements refused by the {form} kernel (c2 below -tau)')
            self._kernels[key] = ker
        return self._kernels[key]

    def absorption_kernel(self, form):
        """(d, j, A values, kernel) of the nonzero absorption elements."""
        if self.absorption is None:
            raise TFMDataError('injection columns carry no absorption columns')
        if form not in self._abs_kernel:
            d, j = np.nonzero(self.absorption[0])
            if form == 'exact':
                if self.absorption_exact is None:
                    raise TFMDataError('injection columns: no exact absorption kernel')
                ker = self.absorption_exact.restrict(d, j)
            else:
                mm = self.absorption[:, d, j]
                ker = {'exponential': lambda: kn.exponential(mm[0], mm[1]),
                       'gamma': lambda: kn.gamma(mm[0], mm[1], mm[2]),
                       'two_moment': lambda: kn.two_moment(mm[0], mm[1], mm[2])}[form]()
                if not ker.valid.all():
                    raise TFMDataError(f'injection absorption columns: {int((~ker.valid).sum())} '
                                       f'elements refused by the {form} kernel')
            self._abs_kernel[form] = (d, j, self.absorption[0][d, j], ker)
        return self._abs_kernel[form]

    def site_array(self, values, what='strengths'):
        """Per-site values (J,): an array aligned with ``sites``, a scalar, or a
        mapping {(bin, group): value} (unknown sites raise TFMDataError;
        sites not named get 0)."""
        if isinstance(values, dict):
            arr = np.zeros(self.n_sites, dtype=complex)
            for key, val in values.items():
                try:
                    st = (int(key[0]), int(key[1]))
                except (TypeError, ValueError, IndexError):
                    raise ValueError(f'{what}: key {key!r} is not a (bin, group) pair') from None
                if st not in self.site_index:
                    raise TFMDataError(f'{what}: no injection column for site {st}')
                arr[self.site_index[st]] += complex(val)
            if not np.any(arr.imag):
                arr = arr.real.copy()
        else:
            a = np.asarray(values)
            if a.ndim == 0:
                a = np.full(self.n_sites, a.item())
            if a.shape != (self.n_sites,):
                raise ValueError(f'{what} must have one value per site ({self.n_sites},), a '
                                 f'scalar, or a {{(bin, group): value}} mapping')
            arr = a.astype(complex if np.iscomplexobj(a) else float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f'{what} must be finite')
        return arr

    def describe(self) -> dict:
        return {'n_types': self.n_types, 'n_bins': self.n_bins, 'n_sites': self.n_sites,
                'n_groups': self.n_groups, 'edges_eV': self.edges_eV.tolist(),
                'absorption': self.absorption is not None,
                'exact_kernels': self.exact_kernels is not None, 'label': self.label}


# ------------------------------------------------------------------ helpers

def _signed(rates, eps, what):
    eps = float(eps)
    if not np.isfinite(eps):
        raise ValueError('eps must be finite')
    if isinstance(rates, dict):
        out = {}
        for key, r in rates.items():
            if not np.isfinite(complex(r)):
                raise ValueError(f'{what}: rate of {key!r} is not finite')
            out[key] = -eps * r
        return out
    r = np.asarray(rates)
    if not np.all(np.isfinite(r)):
        raise ValueError(f'{what}: rates must be finite')
    return -eps * r


def absorber_strengths(rates, eps):
    """Signed injection strengths of an absorber: ``a_j = -eps r_j``, r_j the
    steady absorber reaction rate per unit birth rate at site j (an array
    aligned with the columns' sites, or a {(bin, group): r} mapping; the
    same type is returned)."""
    return _signed(rates, eps, 'absorber_strengths')


def scatter_strengths(rates, eps, g_from, g_to) -> dict:
    """Signed injections of a scattering change ``Sigma_s(g_from -> g_to) ->
    (1 + eps) Sigma_s``: a removal ``-eps r`` at (bin, g_from) and an
    emission ``+eps r`` at (bin, g_to), r the steady g_from -> g_to
    scattering per unit birth rate per bin (an (n_bins,) array or a {bin: r}
    mapping; bins with r = 0 are left out). Returns {(bin, group): a}."""
    g_from, g_to = int(g_from), int(g_to)
    if g_from == g_to or g_from < 0 or g_to < 0:
        raise ValueError('scatter_strengths: g_from and g_to must be distinct groups >= 0')
    eps = float(eps)
    if not np.isfinite(eps):
        raise ValueError('eps must be finite')
    if isinstance(rates, dict):
        items = [(int(b), r) for b, r in rates.items()]
    else:
        r = np.asarray(rates)
        if r.ndim != 1:
            raise ValueError('scatter_strengths: rates must be (n_bins,) or a {bin: r} mapping')
        items = list(enumerate(r.tolist()))
    out = {}
    for b, r in items:
        if not np.isfinite(complex(r)):
            raise ValueError(f'scatter_strengths: rate of bin {b} is not finite')
        if r != 0:
            out[(b, g_from)] = out.get((b, g_from), 0.0) - eps * r
            out[(b, g_to)] = out.get((b, g_to), 0.0) + eps * r
    return out


def closure_b_shape(op, rates_by_bin) -> np.ndarray:
    """The per-bin shape w of :class:`~msrnoise.tfm.modes.AbsorptionMode` whose
    extra absorptions ``w A0`` equal ``rates_by_bin`` (n_bins,):
    ``w = r / A0`` where r != 0 (A0 = ``op.absorption.steady``); a bin with
    r != 0 and no steady absorption raises TFMDataError."""
    ab = op.absorption
    if ab is None:
        raise TFMDataError('closure_b_shape: the operator carries no absorption tallies')
    r = np.asarray(rates_by_bin, dtype=float)
    if r.shape != (op.n_bins,) or not np.all(np.isfinite(r)):
        raise ValueError(f'rates_by_bin must hold one finite value per bin ({op.n_bins},)')
    hit = r != 0
    if np.any(hit & ~(ab.steady > 0)):
        raise TFMDataError('closure_b_shape: rates in bins without steady absorption '
                           f'{np.flatnonzero(hit & ~(ab.steady > 0)).tolist()[:20]}')
    w = np.zeros(op.n_bins)
    w[hit] = r[hit] / ab.steady[hit]
    return w


def _state_positions(op) -> np.ndarray:
    pos = np.full((len(op.groups), op.n_bins), -1, dtype=np.int64)
    pos[op.state_group, op.state_bin] = np.arange(op.n_states)
    return pos


def injection_importance(op, columns: InjectionColumns) -> np.ndarray:
    """Importance of one neutron injected at each site (J,), ``I_j = psi^T
    q_E(0)`` of a unit injection at j: ``(1/k) sum_{t, d} psi[(g(t), d)]
    P[t, d, j]`` (production on states that do not exist counts 0; the
    mode refuses such columns). With ``psi^T x0 = 1`` it is the first-order
    relative change of k per neutron injected per unit steady birth rate."""
    pos = _state_positions(op)
    out = np.zeros(columns.n_sites)
    for t in range(columns.n_types):
        p = pos[op.gmap[t]]
        ok = p >= 0
        w = np.zeros(columns.n_bins)
        w[ok] = op.psi[p[ok]]
        out += w @ columns.P[t]
    return out / op.k_norm


# --------------------------------------------------------------------- mode

def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


class InjectionMode(Mode):
    """``injection`` (continuation E): signed injections ``a_j`` at the sites
    of ``columns`` (module docstring).

    columns: :class:`InjectionColumns`; strengths: per site (array aligned
    with ``columns.sites``, scalar, or {(bin, group): a} mapping), neutrons
    injected per unit time per unit steady birth rate, negative for a
    removal; label: name suffix; absorbed (keyword): the perturbation's own
    absorptions per site (same forms; an absorber's are ``-a``), needed by
    absorption detectors (None: absorption detectors refused); kernel
    (keyword): None (from the operator's kernel policy: ``exact`` if the
    policy names it, else its first eigenvalue-moment form, else
    ``two_moment``) or one of :data:`KERNEL_FORMS`. The absorption columns
    take ``exact`` when the production kernels are exact and the columns
    carry an exact absorption kernel, else the operator's
    ``absorption_kernel``. missing_states (keyword): ``'refuse'`` (default)
    refuses columns whose production of a type lands in a bin without a
    state of that type's birth group; ``'drop'`` (opt-in, owner 2026-12-10,
    TASK-20261207-02 E4b) leaves that production out of the source q_E (the
    next generation), records its share of the production in
    ``dropped_share`` (after :meth:`check`; also in :meth:`describe`) and
    refuses above :data:`DROPPED_SHARE_MAX`. The share is
    ``sum_t sum_(d without a state of g(t)) sum_j |a_j| P[t, d, j]`` over
    ``sum_t sum_d sum_j |a_j| P[t, d, j]`` (moment 0, the used sites). The
    direct production term still counts every bin."""

    kind = 'injection'
    unit = ('neutrons injected per unit time per unit steady birth rate (signed; '
            'energy-resolved continuation E)')

    def __init__(self, columns: InjectionColumns, strengths, label=None, *, absorbed=None,
                 kernel=None, missing_states='refuse'):
        if not isinstance(columns, InjectionColumns):
            raise ValueError('columns must be a msrnoise.tfm.energy.InjectionColumns')
        if kernel is not None and kernel not in KERNEL_FORMS:
            raise ValueError(f'kernel {kernel!r} not in {KERNEL_FORMS}')
        if missing_states not in MISSING_STATES:
            raise ValueError(f'missing_states {missing_states!r} not in {MISSING_STATES}')
        self.missing_states = missing_states
        self.dropped_share = None
        super().__init__(None, None, label)
        self.columns = columns
        # strengths and absorbed are read-only copies (site_array copies), bound once: _used and
        # the value cache of _type_values follow them (REV-445015c-01)
        self._strengths = _frozen(columns.site_array(strengths, 'strengths'))
        self._absorbed = (None if absorbed is None
                          else _frozen(columns.site_array(absorbed, 'absorbed')))
        self.kernel_choice = kernel
        self._used = np.flatnonzero(self._strengths != 0)
        self._vals = (None, None, None)

    @property
    def strengths(self) -> np.ndarray:
        """Per-site injections (read-only; a new strength set is a new mode)."""
        return self._strengths

    @property
    def absorbed(self):
        """Per-site own absorptions or None (read-only)."""
        return self._absorbed

    @classmethod
    def absorber(cls, columns: InjectionColumns, rates, eps, label=None, *, kernel=None,
                 missing_states='refuse'):
        """An absorber ``Sigma -> Sigma + eps Sigma`` at the sites of ``rates``
        (steady absorber rates per unit birth rate): strengths ``-eps r``,
        absorbed ``eps r``."""
        a = columns.site_array(absorber_strengths(rates, eps), 'strengths')
        return cls(columns, a, label, absorbed=-a, kernel=kernel, missing_states=missing_states)

    def absorbed_array(self) -> np.ndarray:
        """The perturbation's own absorptions per site (zeros when None)."""
        return np.zeros(self.columns.n_sites) if self.absorbed is None else self.absorbed

    # -------------------------------------------------------------- forms
    def kernel_form(self, op) -> str:
        if self.kernel_choice is not None:
            return self.kernel_choice
        from .operator import EIGEN_FORMS, parse_policy
        forms = parse_policy(op.kernel_policy)
        if 'exact' in forms:
            return 'exact'
        for f in forms:
            if f in EIGEN_FORMS:
                return f
        return 'two_moment'

    def absorption_form(self, op) -> str:
        if self.kernel_form(op) == 'exact' and self.columns.absorption_exact is not None:
            return 'exact'
        return op.absorption_kernel

    # ------------------------------------------------------------- checks
    def check(self, op) -> None:
        col = self.columns
        if getattr(op, 'flow', None) is not None:
            raise TFMDataError('injection mode: flowing operators are refused (precursor flow '
                               'with energy-resolved columns is deferred, card D4)')
        if col.n_bins != op.n_bins:
            raise TFMDataError(f'injection columns on {col.n_bins} bins; the operator has '
                               f'{op.n_bins}')
        if col.n_types != op.n_families + 1:
            raise TFMDataError(f'injection columns carry {col.n_types} production types; the '
                               f'operator has C + 1 = {op.n_families + 1}')
        bins = np.array([s_[0] for s_ in col.sites])
        if bins.size and bins.max() >= op.n_bins:
            raise TFMDataError(f'injection site bin {int(bins.max())} outside the operator\'s '
                               f'{op.n_bins} bins')
        pos = _state_positions(op)
        if self.missing_states == 'drop':
            self.dropped_share = self._dropped_share(op, pos)
            if not self.dropped_share <= DROPPED_SHARE_MAX:
                raise TFMDataError(
                    f'injection mode: {self.dropped_share:.3e} of the production lands in bins '
                    'without a state of its birth group (missing_states=\'drop\'), above '
                    f'{DROPPED_SHARE_MAX:.0e}; refused')
        for t in range(col.n_types):
            if self.missing_states == 'drop':
                break
            miss = pos[op.gmap[t]] < 0
            if not miss.any() or not self._used.size:
                continue
            lost = col.P[t][np.ix_(miss, self._used)]
            if np.any(lost > 0):
                d_, j_ = np.nonzero(lost > 0)
                bad = sorted({int(np.flatnonzero(miss)[x]) for x in d_})
                raise TFMDataError(
                    f'injection mode: type-{t} production of {len(set(j_.tolist()))} injection '
                    f'sites lands in bins without a state of birth group {int(op.gmap[t])} '
                    f'{bad[:20]} (it would be dropped); refused')
        form = self.kernel_form(op)
        for t in range(col.n_types):
            col.kernel(t, form)
        self.vector(op, 0.0)

    def _dropped_share(self, op, pos) -> float:
        """Share of the production (moment 0, |a_j| weights) in bins without a
        state of the type's birth group (class docstring)."""
        col = self.columns
        if not self._used.size:
            return 0.0
        w = np.abs(self.strengths[self._used])
        tot = lost = 0.0
        for t in range(col.n_types):
            p = np.asarray(col.P[t][:, self._used]) @ w
            tot += float(np.sum(np.abs(p)))
            lost += float(np.sum(np.abs(p[pos[op.gmap[t]] < 0])))
        return lost / tot if tot > 0 else 0.0

    # ------------------------------------------------------------- values
    def _type_values(self, op, s, flight: bool) -> list:
        """Per type: (d, sum over the type's elements of a_j P F(s)) as a
        dense (n_bins,) vector of a_j P F; F = 1 for delayed types under
        delayed_kernel='instantaneous' unless ``flight``."""
        s = complex(s)
        if op.delayed_kernel != 'instantaneous':
            flight = True                  # the kinetics and flight kernels are the same
        form = self.kernel_form(op)
        # the operator's kernel policy (through the form) and delayed kernel may change in place
        # on the same operator: both are in the key (REV-445015c-01)
        key = (s, bool(flight), form, op.delayed_kernel)
        ref = self._vals[2]
        if self._vals[0] == key and ref is not None and ref() is op:
            return self._vals[1]
        col = self.columns
        out = []
        for t in range(col.n_types):
            d, j, pv = col.elements(t)
            w = pv * self.strengths[j]
            if t > 0 and op.delayed_kernel == 'instantaneous' and not flight:
                f = np.ones(d.size)
            else:
                f = col.kernel(t, form).F(s) if s != 0 else np.ones(d.size)
            v = w * f
            out.append(np.bincount(d, weights=v.real, minlength=col.n_bins)
                       + 1j * np.bincount(d, weights=np.imag(v), minlength=col.n_bins))
        try:                               # a freed operator never hits
            ref = weakref.ref(op)
        except TypeError:                  # not weak-referenceable: no cache
            ref = None
        self._vals = (key, out, ref)
        return out

    def vector(self, op, s) -> np.ndarray:
        """q_E(s) on the operator's states."""
        if getattr(op, 'flow', None) is not None:
            raise TFMDataError('injection mode: flowing operators are refused (card D4)')
        vals = self._type_values(op, s, flight=False)
        h = op.H(s)
        pos = _state_positions(op)
        q = np.zeros(op.n_states, dtype=complex)
        for t, v in enumerate(vals):
            p = pos[op.gmap[t]]
            ok = p >= 0
            q[p[ok]] += h[t] * v[ok] / op.k_norm
        return q

    def direct(self, op, s, detector, row=None) -> complex:
        """The injected neutrons' own response on ``detector`` (module
        docstring), normalized and times the electronics factor."""
        kind = detector.kind
        if kind == 'births':
            return 0j
        mask = bin_mask(op, detector.region)
        if kind == 'production':
            flight = getattr(detector, 'delayed_production', 'fission') != 'kinetics'
            vals = self._type_values(op, s, flight=flight)
            val = complex(sum(mask @ v for v in vals)) / op.k_norm
        elif kind == 'absorption':
            if self.columns.absorption is None:
                raise TFMDataError(f'mode {self.name}: absorption detector needs absorption '
                                   'columns (InjectionColumns(absorption=...))')
            if self.absorbed is None:
                raise TFMDataError(f'mode {self.name}: absorption detector needs absorbed= (the '
                                   "perturbation's own absorptions; 0 for none)")
            d, j, av, ker = self.columns.absorption_kernel(self.absorption_form(op))
            f = ker.F(complex(s)) if complex(s) != 0 else np.ones(d.size)
            val = complex(np.sum(mask[d] * av * f * self.strengths[j]))
            bins = np.array([st[0] for st in self.columns.sites])
            val += complex(np.sum(self.absorbed * mask[bins]))
        else:
            raise TFMDataError(f'mode {self.name}: no direct term for detector kind {kind!r}')
        val *= detector.scale(op)
        if val != 0 and detector.electronics is not None:
            val *= detector.electronics_factor(s)
        return val

    def realization_input(self, op) -> dict:
        raise TFMDataError(f'mode {self.name}: no finite-dimensional input structure (the '
                           'injection source carries the flight kernel)')

    def describe(self) -> dict:
        out = super().describe()
        out.update({'closure': 'E', 'closure_definition': CONTINUATION_E,
                    'closure_status': CONTINUATION_E_EXACT,
                    'n_sites': self.columns.n_sites, 'n_sites_used': int(self._used.size),
                    'strength_sum': (float(np.sum(self.strengths))
                                     if not np.iscomplexobj(self.strengths)
                                     else str(complex(np.sum(self.strengths)))),
                    'kernel': self.kernel_choice or 'from the operator policy',
                    'absorbed': None if self.absorbed is None else 'supplied',
                    'columns': self.columns.describe(),
                    'source': 'q_E[(g(t), d)] = (H_t(s)/k) sum_j a_j P[t, d, j] F[t, d, j](s)',
                    'direct': 'production: (1/k) sum_j a_j sum_t sum_(d in R) P F(s); '
                              'absorption: sum_j a_j sum_(d in R) A F_abs(s) + absorbed in R; '
                              'births: none'})
        if self.missing_states != 'refuse':        # the default description is unchanged
            out.update({'missing_states': self.missing_states,
                        'dropped_share': self.dropped_share,
                        'dropped_share_max': DROPPED_SHARE_MAX})
        return out


__all__ = ['InjectionColumns', 'InjectionMode', 'absorber_strengths', 'scatter_strengths',
           'MISSING_STATES', 'DROPPED_SHARE_MAX',
           'closure_b_shape', 'injection_importance', 'KERNEL_FORMS', 'CONTINUATION_E',
           'CONTINUATION_E_EXACT']
