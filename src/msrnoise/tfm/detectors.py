"""Detectors of the TFM frequency-domain solver (TFM-C P2a, P2b).

A detector is a response row ``R(s)`` over the operator's states plus the
direct term it assembles from a mode's parts (:mod:`msrnoise.tfm.modes`):

``births``      real births in the region's bins (prompt and delayed
                emission plus any external source): ``R = 1`` on the
                region's states. Closure-B negative births are fictitious
                and excluded: the solver's z are real births, and this
                detector takes no direct term.
``production``  neutrons produced in the region's bins, at the physical
                fission instant (no H_i):
                ``R(s) = (1/k_norm) sum_i (G_i o F_i(s))`` over the rows in
                the region, with F_i every type's element (flight) kernel.
                Direct terms: the nu mode's extra production
                ``eps w o P_i`` (state rows in the region), and the
                production of a mode's fictitious births ``R(s) q_B``
                (closure B: the removed future production).
                ``delayed_production`` selects the F_i:

                * 'fission' (default): every type, delayed included, through
                  its element flight kernel (:meth:`TFMOperator.flight_kernels
                  <msrnoise.tfm.operator.TFMOperator.flight_kernels>`). The
                  observable is physical: the ``delayed_kernel`` switch
                  changes only the kinetics, never what is measured. Under
                  ``delayed_kernel='instantaneous'`` the delayed types'
                  element kernels are built on first use (and refused, with
                  the operator's kernel-policy refusals, where they cannot
                  be built).
                * 'kinetics' (explicit opt-in; TFM-B parity diagnostic, the
                  P2a definition): F_i from the kernels the kinetics
                  operator uses, so under ``delayed_kernel='instantaneous'``
                  the delayed production is counted at the birth instant.
                  Recorded in the name (``production_kinetics``).

                The two are identical under ``delayed_kernel='element'``
                (the default kernel switch).
``absorption``  absorptions in the region's bins: ``R(s)[(h, b)] =
                sum_{d in region} Ab^(h)[d, b] F_abs^(h)[d, b](s)`` with the
                two-moment kernel on the born-type absorption moments
                (:class:`~msrnoise.tfm.operator.AbsorptionData`). Only on
                operators whose export carries born-type absorption moment
                tallies (``bt_absorption_mom``, TFM-B P3 mesh A); otherwise
                refused. Direct terms: the absorption mode's extra
                absorptions ``eps w o A0`` in the region and the absorption
                of its fictitious births ``R(s) q_B``.

Normalization ``'absolute'`` (default): per unit steady total birth rate;
``'own'``: relative to the detector's own steady value (``R(0) x0``).

Electronics: optional, through :func:`msrnoise.detector.electronics_response`
(``gain``, ``time_constant_s``, ``delay_s``), never applied silently: only
with ``electronics={...}``, recorded in the detector's name, unit and
description, and applied as a factor ``E(omega)`` on the detector's whole
response (row and direct term). It needs ``s = i omega`` on the imaginary
axis (the public solver's s).

Pure numpy; no OpenMC, h5py or ``tools/`` imports (``msrnoise.detector``
imports numpy only).
"""
from __future__ import annotations

import numpy as np

from .layout import TFMDataError
from .modes import bin_mask, region_label

DETECTOR_KINDS = ('births', 'production', 'absorption')
NORMALIZE = ('absolute', 'own')
DELAYED_PRODUCTION = ('fission', 'kinetics')
DELAYED_PRODUCTION_DEFAULT = 'fission'      # production at the physical fission instant
ELECTRONICS_KEYS = ('gain', 'time_constant_s', 'delay_s')


def _electronics(params):
    if params is None:
        return None
    if not isinstance(params, dict) or not params or set(params) - set(ELECTRONICS_KEYS):
        raise ValueError(f'electronics must be a nonempty dict with keys from {ELECTRONICS_KEYS}')
    from ..detector import electronics_response
    p = {k: float(v) for k, v in params.items()}
    electronics_response(np.array([1.0]), **p)           # validates (ValueError)
    return p


class Detector:
    """A detector response row R(s) over the states and its direct terms
    (module docstring). kind 'births' | 'production' | 'absorption';
    region: bins mask or indices (None = all bins); normalize 'absolute'
    (default) | 'own'; electronics: None or a dict of
    :func:`msrnoise.detector.electronics_response` arguments;
    delayed_production (production detectors only; given for another kind
    it is refused): None (default) = 'fission', the production at the
    physical fission instant, or 'kinetics' (explicit opt-in, the TFM-B
    parity diagnostic; name ``production_kinetics``). The choice is recorded
    in :meth:`describe` (``delayed_production``) and in the unit."""

    def __init__(self, kind='births', region=None, normalize='absolute', label=None,
                 electronics=None, delayed_production=None):
        if kind not in DETECTOR_KINDS:
            raise ValueError(f'detector kind {kind!r} not in {DETECTOR_KINDS}')
        if normalize not in NORMALIZE:
            raise ValueError("normalize must be 'absolute' or 'own'")
        if kind == 'production':
            if delayed_production is None:
                delayed_production = DELAYED_PRODUCTION_DEFAULT
            if delayed_production not in DELAYED_PRODUCTION:
                raise ValueError(f'delayed_production must be one of {DELAYED_PRODUCTION}')
        elif delayed_production is not None:
            raise ValueError('delayed_production applies to production detectors only')
        self.kind, self.region, self.normalize = kind, region, normalize
        self.delayed_production = delayed_production
        self.electronics = _electronics(electronics)
        lab = region_label(region, label)
        base = f'{kind}_kinetics' if delayed_production == 'kinetics' else kind
        name = base if lab is None else f'{base}[{lab}]'
        self.name = name if self.electronics is None else f'{name}+electronics'
        self._row_cache = (None, None, None)
        self._steady_cache = (None, None)

    # ----------------------------------------------------------- units, info
    @property
    def unit(self) -> str:
        what = {'births': 'births/s', 'production': 'neutrons produced/s',
                'absorption': 'absorptions/s'}[self.kind]
        u = (f'{what} per unit steady total birth rate' if self.normalize == 'absolute'
             else f'{what} relative to the steady detector value')
        if self.kind == 'production':
            u += (', at the fission instant' if self.delayed_production == 'fission' else
                  ", kinetics kernels (under delayed_kernel='instantaneous' the delayed "
                  'production at the birth instant; TFM-B parity diagnostic)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self) -> dict:
        return {'name': self.name, 'kind': self.kind, 'unit': self.unit,
                'region': region_label(self.region, None), 'normalize': self.normalize,
                'delayed_production': self.delayed_production,
                'electronics': None if self.electronics is None else dict(self.electronics),
                'fictitious_births': ('excluded (closure B)' if self.kind == 'births'
                                      else 'included as their removed future (closure B)')}

    # ------------------------------------------------------------------ rows
    def check(self, op) -> None:
        """Refuse early: the absorption detector needs absorption tallies;
        the default production detector ('fission') needs every type's
        element flight kernel (built here under
        ``delayed_kernel='instantaneous'``)."""
        if self.kind == 'absorption':
            if op.absorption is None:
                raise TFMDataError('absorption detector: the operator carries no born-type '
                                   'absorption moment tallies (bt_absorption_mom; TFM-B P3 '
                                   'mesh A only); refused')
            op.absorption.kernel                          # builds; refuses invalid entries
        if self.kind == 'production' and self.delayed_production == 'fission':
            op.flight_kernels()                           # builds; refuses invalid elements
        bin_mask(op, self.region)

    def _raw_row(self, op, s) -> np.ndarray:
        mask = bin_mask(op, self.region)
        if self.kind == 'births':
            return mask[op.state_bin].astype(complex)
        if self.kind == 'absorption':
            if op.absorption is None:
                self.check(op)
            return op.absorption.row(s, mask)
        vals = op.entry_values(s, 'F' if self.delayed_production == 'kinetics' else 'F_flight')
        row = np.zeros(op.n_states, dtype=complex)
        rmask = mask[op.state_bin]
        for b, f in zip(op.blocks, vals):
            w = b.vals * f * rmask[b.rows] / op.k_norm
            row += np.bincount(b.cols, weights=w.real, minlength=op.n_states)
            row += 1j * np.bincount(b.cols, weights=w.imag, minlength=op.n_states)
        return row

    def steady(self, op) -> float:
        """The detector's steady value at unit birth rate (row(0) . x0,
        without electronics)."""
        if self._steady_cache[0] is not op:
            self._steady_cache = (op, float(np.real(self._raw_row(op, 0.0) @ op.x0)))
        return self._steady_cache[1]

    def scale(self, op) -> float:
        """1 ('absolute') or 1/steady ('own'); refused if the steady value is
        not positive."""
        if self.normalize == 'absolute':
            return 1.0
        st = self.steady(op)
        if not st > 0:
            raise TFMDataError(f'detector {self.name}: steady value {st} is not positive')
        return 1.0 / st

    def base_row(self, op, s) -> np.ndarray:
        """R(s) with the normalization, without electronics (cached for the
        last (op, s))."""
        s = complex(s)
        c_op, c_s, c_row = self._row_cache
        if c_op is op and c_s == s:
            return c_row
        r = self._raw_row(op, s) * self.scale(op)
        r.flags.writeable = False                   # the cached row is shared
        self._row_cache = (op, s, r)
        return r

    def electronics_factor(self, s) -> complex:
        """E(omega) of the electronics at s = i omega (1 without
        electronics)."""
        if self.electronics is None:
            return 1.0 + 0j
        s = complex(s)
        if s.real != 0.0:
            raise ValueError('detector electronics are defined on s = i omega only')
        from ..detector import electronics_response
        return complex(electronics_response(np.array([s.imag]), **self.electronics)[0])

    def row(self, op, s) -> np.ndarray:
        """R(s): normalized, times the electronics factor when requested."""
        r = self.base_row(op, s)
        return r if self.electronics is None else r * self.electronics_factor(s)

    # --------------------------------------------------------------- direct
    def direct_term(self, op, s, mode, row=None) -> complex:
        """The direct term of ``mode`` on this detector at s (module
        docstring), normalized and times the electronics factor. ``row``:
        this detector's base_row at s when already computed."""
        val = 0j
        if self.kind != 'births':
            f = mode.fictitious(op)
            if f is not None:
                r = self.base_row(op, s) if row is None else row
                val += complex(r @ f)
            extra = (mode.extra_production(op) if self.kind == 'production'
                     else mode.extra_absorption(op))
            if extra is not None:
                mask = bin_mask(op, self.region)
                if self.kind == 'production':
                    val += complex(mask[op.state_bin] @ extra) * self.scale(op)
                else:
                    val += complex(mask @ extra) * self.scale(op)
        if val != 0 and self.electronics is not None:
            val *= self.electronics_factor(s)
        return val


def per_bin_detectors(op, kind='births', normalize='absolute', delayed_production=None) -> list:
    """One detector per mesh bin (mpact-style r axis): bins with a birth
    state for births and production, bins with steady absorption for
    absorption. delayed_production: as :class:`Detector` (production
    only; None = 'fission')."""
    if kind == 'absorption':
        if op.absorption is None:
            raise TFMDataError('absorption detectors need born-type absorption tallies')
        bins = np.flatnonzero(op.absorption.steady > 0)
    else:
        bins = np.unique(op.state_bin)
    return [Detector(kind, [int(d)], normalize, label=str(int(d)),
                     delayed_production=delayed_production) for d in bins]
