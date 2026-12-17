"""Perturbation modes of the TFM frequency-domain solver (TFM-C P2a, P2b).

A mode is a unit perturbation with a declared unit. For each omega the
solver returns, per detector,

    K[omega, det, mode] = R_det(s) z + direct(det, mode, s),   z = (I - K(s))^-1 q(s),

where ``q = mode.vector(op, s)`` is the source of **real** births, so z are
the real births the perturbation causes beyond any fictitious ones, and the
direct term is assembled by the detector from the mode's s-independent
parts (:meth:`Mode.fictitious`, :meth:`Mode.extra_production`,
:meth:`Mode.extra_absorption`; :meth:`msrnoise.tfm.detectors.Detector.
direct_term`).

Physical modes:

``source``              :class:`SourceMode` (P2a): an external prompt-born
                        birth source, births/s per unit steady birth rate.
                        No direct term.
``production_scaling``  :class:`ProductionScalingMode`, the nu mode: the
                        production of the scaled types multiplied by
                        ``1 + eps w[d]`` at the fission instant (fission in
                        bin d). Real births ``q = eps sum_i H_i(s) w o P_i``
                        with ``P_i = G_i x0 / k`` the steady type-i
                        production on the receiving states (``H_0 = 1``,
                        ``H_f = lambda_f/(lambda_f + s)``: the extra delayed
                        production is born through its precursors); direct
                        term ``eps sum_i w o P_i`` on production detectors
                        (the extra neutrons produced at the fission
                        instant). Variants: types 'all', 'prompt' (type 0),
                        'delayed' (types 1..C) or any list of production
                        types; a region and/or a per-bin shape w.
``absorption``          :class:`AbsorptionMode`, closure B only
                        (birth-equivalent continuation): an absorption
                        increase ``Sigma_a -> Sigma_a (1 + eps w[d])`` removes
                        ``eps w[d] A0[d]`` neutrons per unit time in bin d
                        (A0: steady absorption per unit birth rate,
                        :class:`~msrnoise.tfm.operator.AbsorptionData`), and
                        closure B replaces each removed neutron's future by
                        a fictitious negative birth at the absorption site,
                        carrying the bin's born-type absorption mix:
                        ``q_B[(h, d)] = -eps w[d] A0^(h)[d]``. The real births
                        solve ``z = (I - K)^-1 K(s) q_B`` (the first generation
                        of the fictitious births; at high omega no
                        subtraction of O(1) terms is formed), and the
                        fictitious births enter the production and
                        absorption detectors directly (``R(s) q_B``, their
                        removed future), never the births detector. Direct
                        term on absorption detectors: ``eps w o A0`` (the
                        extra absorptions themselves). Exact where a
                        neutron's future does not depend on its history
                        beyond the birth state: 1-G FV and the 1-G infinite
                        medium (``one_group=True`` labels a case as such);
                        approximate otherwise. Refused in bins that absorb
                        but have no birth state.

Flagged variants (regression and negative tests only; never defaults and
not physical modes; ``flagged = True``):

``births_scaling_tfmb_step``  :class:`BirthsScalingTFMBStep`: ``q = eps x0``,
                        the TFM-B step model (``tools/tfm_b.py integrate_tfm``
                        divides prompt arrivals and delayed emission alike by
                        ``k (1 - rho)``). It differs from the nu mode by
                        ``N(s) = 1 - sum_f beta_f s/(lambda_f + s)`` on births.
``kernel_scaled``       :class:`KernelScaledMode`: ``q = K(s) x0``; it carries
                        the flight kernel, so its births response goes to 0
                        at high omega instead of to ``eps (1 - beta)``.

Regions and shapes: ``region`` (bin mask or bin indices) multiplies the
weights by its mask without renormalizing, so the regional modes of a bin
partition sum to the uniform mode; ``shape`` (one real or complex value per
mesh bin) gives the weights w directly (for the source mode: the source
strengths on the prompt-born states). Every mode's source and direct parts
are linear in w.

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import numpy as np

from .layout import TFMDataError

TYPE_SETS = ('all', 'prompt', 'delayed')
CLOSURES = ('B',)
CLOSURE_B = ('birth-equivalent continuation: each extra absorption is replaced by a fictitious '
             'negative birth at the absorption site with the bin\'s born-type absorption mix; '
             'fictitious births are excluded from the births detector')
CLOSURE_B_EXACT = 'exact in 1-G (FV and the infinite medium); approximate otherwise'
FLAGGED_NOTE = ('flagged variant for regression and negative tests only: not a default and not '
                'a physical mode')


# ----------------------------------------------------------------- regions

def bin_mask(op, region) -> np.ndarray:
    """Bool mask over the mesh bins: None = all; a bool array (n_bins,); or
    an iterable of bin indices (integers, or floats with integral values;
    a non-integral or non-finite index raises ValueError)."""
    if region is None:
        return np.ones(op.n_bins, dtype=bool)
    r = np.asarray(region)
    if r.dtype == bool:
        if r.shape != (op.n_bins,):
            raise ValueError(f'region mask must have shape ({op.n_bins},)')
        return r.copy()
    if r.size and not np.issubdtype(r.dtype, np.integer):
        f = np.asarray(r, dtype=float)
        if not np.all(np.isfinite(f)) or np.any(f != np.floor(f)):
            raise ValueError('region bin indices must be integers')
    m = np.zeros(op.n_bins, dtype=bool)
    idx = np.asarray(r, dtype=int).ravel()
    if idx.size and (idx.min() < 0 or idx.max() >= op.n_bins):
        raise ValueError('region bin index out of range')
    m[idx] = True
    return m


def region_label(region, label):
    if label is not None:
        return label
    if region is None:
        return None
    r = np.asarray(region)
    if r.dtype == bool:
        r = np.flatnonzero(r)
    r = np.asarray(r, dtype=int).ravel()
    return ','.join(str(int(x)) for x in r) if r.size <= 4 else f'{r.size} bins'


def _shape_array(op, shape) -> np.ndarray:
    sh = np.asarray(shape)
    sh = sh.astype(complex if np.iscomplexobj(sh) else float)
    if sh.shape != (op.n_bins,) or not np.all(np.isfinite(sh)):
        raise ValueError(f'shape must hold one finite value per mesh bin ({op.n_bins},)')
    return sh


# -------------------------------------------------------------------- base

class Mode:
    """Base class of the modes (module docstring). Subclasses set ``kind``,
    ``unit`` and implement :meth:`vector`; the default parts are None (no
    fictitious births, no direct production or absorption)."""

    kind = 'mode'
    unit = ''
    flagged = False

    def __init__(self, region=None, shape=None, label=None):
        self.region, self.shape = region, shape
        lab = region_label(region, label)
        if shape is not None and lab is None:
            lab = 'shape'
        self.label = lab
        self.name = self.kind if lab is None else f'{self.kind}[{lab}]'
        self._cache = None

    # -- weights and caching -----------------------------------------------
    def weights(self, op) -> np.ndarray:
        """Per-bin weights w (n_bins,): the shape (default 1) times the
        region mask."""
        w = np.ones(op.n_bins) if self.shape is None else _shape_array(op, self.shape)
        if self.region is not None:
            w = w * bin_mask(op, self.region)
        return w

    def _cached(self, op, build):
        """s-independent parts, computed once per operator."""
        if self._cache is None or self._cache[0] is not op:
            self._cache = (op, build(op))
        return self._cache[1]

    # -- the solver interface ----------------------------------------------
    def check(self, op) -> None:
        """Refuse early (TFMDataError / ValueError) if the mode is undefined
        on op."""
        self.vector(op, 0.0)

    def vector(self, op, s) -> np.ndarray:
        """q(s): the source of real births on the states (n_states,)."""
        raise NotImplementedError

    def fictitious(self, op):
        """Fictitious births (state vector) whose own future enters the
        production and absorption detectors directly, or None."""
        return None

    def extra_production(self, op):
        """Direct production at the fission instant (state vector on the
        receiving states), or None."""
        return None

    def extra_absorption(self, op):
        """Direct extra absorption per bin (n_bins,), or None."""
        return None

    def direct(self, op, s, detector, row=None) -> complex:
        """The direct term of this mode on ``detector`` at s (assembled by
        the detector from the parts above)."""
        return detector.direct_term(op, s, self, row=row)

    def realization_input(self, op) -> dict:
        """s-independent input structure for the state-space realization:
        ``{'births': state vector entering the births directly (real or
        fictitious), 'precursors': {family f: state vector on the receiving
        states of type f}, 'fictitious': state vector or None}``, with
        ``vector(op, s) = births + sum_f H_f(s) precursors[f]`` for real-birth
        modes. Modes whose source carries the flight kernel have none."""
        raise TFMDataError(f'mode {self.name}: no finite-dimensional input structure '
                           '(its source carries the flight kernel)')

    def describe(self) -> dict:
        return {'name': self.name, 'kind': self.kind, 'unit': self.unit,
                'region': region_label(self.region, None),
                'shape': None if self.shape is None else 'supplied',
                'flagged': self.flagged}


# ------------------------------------------------------------------ source

class SourceMode(Mode):
    """``source``: an external prompt-born birth source, in births/s per unit
    steady birth rate. Default shape: the prompt-born component of x0 (the
    group holding born type 0) normalized to unit birth rate. ``region``
    (bins mask or indices) keeps that shape on the region only (no
    renormalization, so regional modes sum to the uniform mode); ``shape``
    gives source strengths per mesh bin instead (placed on the prompt-born
    states; a bin with no prompt-born birth state is refused);
    ``state_vector`` gives the source on the states directly. No direct
    term on any detector."""

    kind = 'source'
    unit = 'births/s per unit steady birth rate (prompt-born)'

    def __init__(self, region=None, shape=None, state_vector=None, label=None):
        if sum(x is not None for x in (shape, state_vector)) > 1:
            raise ValueError('give at most one of shape and state_vector')
        super().__init__(region, shape, label)
        self.state_vector = state_vector
        if state_vector is not None and self.label is None:
            self.label = 'states'
            self.name = f'source[{self.label}]'

    def vector(self, op, s) -> np.ndarray:
        prompt = op.state_group == op.gmap[0]
        if self.state_vector is not None:
            q = np.asarray(self.state_vector, dtype=complex)
            if q.shape != (op.n_states,):
                raise ValueError(f'state_vector must have shape ({op.n_states},)')
            q = q.copy()
        elif self.shape is not None:
            sh = np.asarray(self.shape, dtype=complex)
            if sh.shape != (op.n_bins,):
                raise ValueError(f'shape must have shape ({op.n_bins},)')
            have = np.zeros(op.n_bins, dtype=bool)
            have[op.state_bin[prompt]] = True
            if np.any((sh != 0) & ~have):
                raise TFMDataError('source shape on bins without a prompt-born birth state '
                                   f'{np.flatnonzero((sh != 0) & ~have).tolist()}')
            q = np.where(prompt, sh[op.state_bin], 0.0)
        else:
            x = np.where(prompt, op.x0, 0.0)
            tot = x.sum()
            if not (np.isfinite(tot) and tot > 0):
                raise TFMDataError('source mode: no prompt-born birth state carries steady '
                                   'births (the prompt-born component of x0 sums to '
                                   f'{float(tot)!r}), so the default shape is undefined; give '
                                   'shape= or state_vector=')
            q = (x / tot).astype(complex)
        if self.region is not None:
            q = q * bin_mask(op, self.region)[op.state_bin]
        return q

    def realization_input(self, op) -> dict:
        return {'births': self.vector(op, 0.0), 'precursors': {}, 'fictitious': None}

    def describe(self) -> dict:
        out = super().describe()
        out['shape'] = ('x0 prompt-born component, unit birth rate'
                        if self.shape is None and self.state_vector is None else 'supplied')
        return out


# ------------------------------------------------------ production scaling

class ProductionScalingMode(Mode):
    """``production_scaling`` (the nu mode): the operator-consistent nu
    perturbation, scaled at the fission instant. The production of the
    scaled types in bin d is multiplied by ``1 + eps w[d]``; the real-birth
    source is ``q(s) = sum_{i in types} H_i(s) w o P_i`` with ``P_i = G_i x0
    / k_norm`` on the receiving states, and production detectors get the
    direct term ``sum_{i in types} w o P_i``. types: 'all' (default),
    'prompt' (type 0), 'delayed' (types 1..C) or an iterable of production
    types."""

    kind = 'production_scaling'
    unit = ('relative production perturbation eps: the production of the scaled types '
            'multiplied by (1 + eps) at the fission instant (nu-fission scaling)')

    def __init__(self, types='all', region=None, shape=None, label=None):
        if isinstance(types, str):
            if types not in TYPE_SETS:
                raise ValueError(f'types {types!r} not in {TYPE_SETS} (or a list of types)')
            self.types = types
        else:
            t = sorted({int(x) for x in types})
            if not t or t[0] < 0:
                raise ValueError('types must be nonempty production-type indices >= 0')
            self.types = tuple(t)
        super().__init__(region, shape, label)
        tl = self.types if isinstance(self.types, str) else ','.join(map(str, self.types))
        if tl != 'all':
            self.name = (f'{self.kind}:{tl}' if self.label is None
                         else f'{self.kind}:{tl}[{self.label}]')

    def type_indices(self, op) -> list:
        c = op.n_families
        if self.types == 'all':
            return list(range(c + 1))
        if self.types == 'prompt':
            return [0]
        if self.types == 'delayed':
            return list(range(1, c + 1))
        if self.types[-1] > c:
            raise ValueError(f'production type {self.types[-1]} > C = {c}')
        return list(self.types)

    def _parts(self, op) -> dict:
        def build(op):
            w = self.weights(op)[op.state_bin]
            gx = op.G_x0()
            return {i: w * (gx[i] / op.k_norm) for i in self.type_indices(op)}
        return self._cached(op, build)

    def vector(self, op, s) -> np.ndarray:
        h = op.H(s)
        q = np.zeros(op.n_states, dtype=complex)
        for i, p in self._parts(op).items():
            q = q + h[i] * p
        return q

    def extra_production(self, op):
        q = np.zeros(op.n_states, dtype=complex)
        for p in self._parts(op).values():
            q = q + p
        return q

    def realization_input(self, op) -> dict:
        parts = self._parts(op)
        births = parts.get(0, np.zeros(op.n_states)).astype(complex)
        return {'births': births, 'precursors': {i: p.astype(complex)
                                                 for i, p in parts.items() if i > 0},
                'fictitious': None}

    def describe(self) -> dict:
        out = super().describe()
        out['types'] = self.types if isinstance(self.types, str) else list(self.types)
        out['source'] = 'eps sum_i H_i(s) w o P_i, P_i = G_i x0 / k (steady type-i production)'
        out['direct'] = 'production detectors: eps sum_i w o P_i (at the fission instant)'
        return out


# --------------------------------------------------------------- absorption

class AbsorptionMode(Mode):
    """``absorption`` with ``closure='B'`` (birth-equivalent continuation),
    the only closure (closure R is dropped). See the module docstring.
    Needs the operator's absorption data (born-type absorption tallies);
    refused without it and in weighted bins that absorb but have no birth
    state. A born-type group that absorbs in a bin without a birth state of
    that group has its share moved to the bin's other states in proportion
    to their own absorption shares (recorded as ``folded_share``).
    ``one_group=True`` labels the case as one where closure B is exact (1-G
    FV, 1-G infinite medium); otherwise it is labeled approximate."""

    kind = 'absorption'
    unit = ('relative absorption perturbation eps = delta Sigma_a / Sigma_a '
            '(closure B, birth-equivalent continuation)')

    def __init__(self, closure='B', region=None, shape=None, label=None, one_group=False):
        if closure != 'B':
            raise ValueError(f'absorption closure {closure!r}: only closure B is implemented '
                             '(closure R is dropped, card OD-2)')
        self.closure = closure
        self.one_group = bool(one_group)
        super().__init__(region, shape, label)
        self.folded_share = None

    def _parts(self, op) -> dict:
        def build(op):
            ab = op.absorption
            if ab is None:
                raise TFMDataError('absorption mode: the operator carries no born-type '
                                   'absorption tallies (bt_absorption_mom); refused')
            w = self.weights(op)
            a0 = ab.steady_by_group * w[None, :]                 # (g, d), complex or real
            hit = np.flatnonzero((np.abs(a0).sum(axis=0) > 0) & ~ab.has_births)
            if hit.size:
                raise TFMDataError(f'absorption mode (closure B) refused in bins with no births '
                                   f'{hit.tolist()} (they carry {float(ab.steady[hit].sum()):.3e} '
                                   'of the steady absorption per unit birth rate)')
            ng = a0.shape[0]
            present = np.zeros((ng, op.n_bins), dtype=bool)
            present[op.state_group, op.state_bin] = True
            q = np.zeros(op.n_states, dtype=complex)
            pos = np.full((ng, op.n_bins), -1)
            pos[op.state_group, op.state_bin] = np.arange(op.n_states)
            folded = 0.0
            for d in np.flatnonzero(np.abs(a0).sum(axis=0) > 0):
                col = a0[:, d]
                have = present[:, d]
                miss = (~have) & (col != 0)
                if miss.any():
                    moved = col[miss].sum()
                    folded += float(abs(moved))
                    base = np.where(have, ab.steady_by_group[:, d], 0.0)
                    if not base.sum() > 0:
                        # no absorption share on the present groups: the bin's birth mix
                        base = np.zeros(ng)
                        base[have] = op.x0[pos[have, d]]
                        if not base.sum() > 0:
                            base = have.astype(float)
                    col = np.where(have, col + moved * base / base.sum(), 0.0)
                for g in np.flatnonzero(have):
                    q[pos[g, d]] = -col[g]
            tot = float(np.abs(a0).sum())
            return {'q': q, 'extra': (w * ab.steady).astype(complex),
                    'folded_share': folded / tot if tot > 0 else 0.0}
        parts = self._cached(op, build)
        self.folded_share = parts['folded_share']
        return parts

    def check(self, op) -> None:
        self._parts(op)

    def vector(self, op, s) -> np.ndarray:
        """The first generation of real births of the fictitious ones,
        K(s) q_B."""
        return op.K_times(s, self._parts(op)['q'])

    def fictitious(self, op):
        return self._parts(op)['q']

    def extra_absorption(self, op):
        return self._parts(op)['extra']

    def realization_input(self, op) -> dict:
        q = self._parts(op)['q']
        return {'births': q, 'precursors': {}, 'fictitious': q}

    def describe(self) -> dict:
        out = super().describe()
        out.update({'closure': self.closure, 'closure_definition': CLOSURE_B,
                    'closure_status': ('exact (1-G case declared by the caller)' if self.one_group
                                       else 'approximate (exact only in 1-G: FV and the infinite '
                                            'medium)'),
                    'folded_share': self.folded_share,
                    'source': 'fictitious births q_B = -eps w A0^(h)[d] on (h, d); real births '
                              'z = (I - K)^-1 K(s) q_B',
                    'direct': 'production and absorption detectors: R(s) q_B; absorption '
                              'detectors also eps w o A0; births detector: none (fictitious '
                              'births excluded)'})
        return out


# --------------------------------------------------------- flagged variants

class BirthsScalingTFMBStep(Mode):
    """Flagged variant ``births_scaling_tfmb_step``: ``q = eps w o x0`` (the
    TFM-B step model scales births: ``tools/tfm_b.py integrate_tfm`` divides
    prompt arrivals and delayed emission alike by ``k (1 - rho)``). For
    regression and negative tests only."""

    kind = 'births_scaling_tfmb_step'
    unit = 'relative births scaling eps (q = eps x0, TFM-B step convention; flagged variant)'
    flagged = True

    def vector(self, op, s) -> np.ndarray:
        return (self.weights(op)[op.state_bin] * op.x0).astype(complex)

    def realization_input(self, op) -> dict:
        return {'births': self.vector(op, 0.0), 'precursors': {}, 'fictitious': None}

    def describe(self) -> dict:
        out = super().describe()
        out['note'] = FLAGGED_NOTE
        return out


class KernelScaledMode(Mode):
    """Flagged variant ``kernel_scaled``: ``q = w o (K(s) x0)`` (the region
    acts on the receiving rows). Its births response carries the flight
    kernel and goes to 0 at high omega. For regression and negative tests
    only; it has no finite-dimensional input structure."""

    kind = 'kernel_scaled'
    unit = 'relative kernel-scaled source eps (q = eps K(s) x0; flagged variant)'
    flagged = True

    def check(self, op) -> None:
        self.weights(op)

    def vector(self, op, s) -> np.ndarray:
        return self.weights(op)[op.state_bin] * op.K_times(s, op.x0)

    def describe(self) -> dict:
        out = super().describe()
        out['note'] = FLAGGED_NOTE
        return out


# ------------------------------------------------------------------ helpers

MODES = {'source': SourceMode, 'production_scaling': ProductionScalingMode,
         'absorption': AbsorptionMode, 'births_scaling_tfmb_step': BirthsScalingTFMBStep,
         'kernel_scaled': KernelScaledMode}
MODE_KINDS = ('source', 'production_scaling', 'absorption')
FLAGGED_MODE_KINDS = ('births_scaling_tfmb_step', 'kernel_scaled')


def make_mode(kind: str, **kwargs) -> Mode:
    """A mode by kind name (:data:`MODES`); kwargs go to its constructor."""
    if kind not in MODES:
        raise ValueError(f'unknown mode kind {kind!r}; known {sorted(MODES)}')
    return MODES[kind](**kwargs)


def per_bin_sources(op) -> list:
    """One x0-shaped prompt-born source per bin with a prompt-born state (the
    regional modes of a bin partition; they sum to the uniform source)."""
    bins = np.unique(op.state_bin[op.state_group == op.gmap[0]])
    return [SourceMode(region=[int(d)], label=str(int(d))) for d in bins]


def per_bin_modes(op, kind: str = 'production_scaling', **kwargs) -> list:
    """One regional mode per mesh bin that carries the mode (kwargs go to
    the constructor, e.g. ``types='delayed'``). Bins without support give a
    zero mode and are skipped, so the list sums to the uniform mode wherever
    the uniform mode is defined:

    * ``source``: bins with a prompt-born state (:func:`per_bin_sources`);
    * ``production_scaling``: bins with steady production of the scaled
      types;
    * ``absorption``: bins with steady absorption and a birth state (bins
      that absorb without births make the uniform mode refused);
    * the flagged variants: bins with a birth state.

    For ``production_scaling`` and ``absorption`` with a ``shape``, of
    the bins listed above only those where the shape is nonzero
    (``|weights| > 0``) are kept."""
    if kind == 'source':
        if kwargs:
            raise ValueError('per-bin source modes take no options')
        return per_bin_sources(op)
    if kind not in MODES:
        raise ValueError(f'unknown mode kind {kind!r}')
    if kind == 'production_scaling':
        probe = ProductionScalingMode(**kwargs)
        prod = np.zeros(op.n_bins)
        gx = op.G_x0()
        for i in probe.type_indices(op):
            np.add.at(prod, op.state_bin, np.abs(gx[i]))
        bins = np.flatnonzero(prod > 0)
        if kwargs.get('shape') is not None:
            bins = bins[np.abs(probe.weights(op))[bins] > 0]
    elif kind == 'absorption':
        ab = op.absorption
        if ab is None:
            raise TFMDataError('absorption modes need born-type absorption tallies')
        bins = np.flatnonzero((ab.steady > 0) & ab.has_births)
        if kwargs.get('shape') is not None:
            bins = bins[np.abs(AbsorptionMode(**kwargs).weights(op))[bins] > 0]
    else:
        bins = np.unique(op.state_bin)
    return [MODES[kind](region=[int(d)], label=str(int(d)), **kwargs) for d in bins]
