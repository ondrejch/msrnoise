"""Manufactured deterministic TFM from the msrnoise stagnant 1-G FV operator
(``configs/tfm/v5_fv_manufactured_1g.yaml``).

The finite-volume noise problem of :mod:`msrnoise.operators` (one group,
uniform medium, reflecting slab, ``u = 0``) is a transient fission matrix
with exactly known kernels:

* birth states are the cells (every born type, in every grouping);
* a unit birth in cell b is the source density ``e_b / vol_b``; its flux is
  ``R(s) e_b / vol_b`` with the resolvent ``R(s) = (s V^-1 + A)^-1``,
  ``V^-1 = 1/v`` and ``A = Sigma_a - L`` (``L``: the FV ``div(D grad)``,
  :func:`msrnoise.mesh.laplacian_reflecting``);
* the exact per-birth production transfer, cell-integrated, is
  ``P(s)[d, b] = nu_Sigma_f vol_d R(s)[d, b] / vol_b`` (that is,
  ``diag(nu Sigma_f)(s V^-1 + A)^-1``; the volume factor ``vol_d/vol_b``
  is the per-birth normalization and equals 1 on a uniform mesh);
* its time moments are exact:
  ``M_n[d, b] = n! nu_Sigma_f vol_d [(A^-1 V^-1)^n A^-1]_db / vol_b``, the
  Taylor coefficients of ``P(s) = sum_n (-s)^n M_n / n!``;
* precursors are emitted in their own cell (stagnant fuel): delayed births of
  family f in cell d are ``lambda_f C_f[d]``, ``H_f = lambda_f/(lambda_f + s)``;
* the production kernel does not depend on the born type (one energy group),
  so prompt- and delayed-born neutrons share every element kernel and the
  ``pooled``, ``family`` and ``blind`` groupings describe one system.

The exact element kernel is ``F[d, b](s) = R(s)[d, b] / A^-1[d, b]`` with the
cancellation-free complement ``1 - F = [R(s) (s V^-1) A^-1]_db / A^-1[d, b]``
(``A^-1 - R(s) = R(s) s V^-1 A^-1``), the declared mean
``[A^-1 V^-1 A^-1]_db / A^-1[d, b]`` and the second moment
``2 [(A^-1 V^-1)^2 A^-1]_db / A^-1[d, b]``.

Criticality: on a uniform reflecting medium ``L 1 = 0`` exactly and every
column of ``vol A`` sums to ``Sigma_a vol_b``, so ``k = nu_Sigma_f/Sigma_a``
exactly, the steady births are ``x0 = vol/sum(vol)`` (unit total birth rate),
the left Perron vector is ``psi = 1`` (``psi^T x0 = 1``) and the steady flux
is ``phi0 = 1/(Sigma_a sum(vol))``. The FV reference
(:meth:`ManufacturedTFM.fv_response`) solves :func:`msrnoise.operators.
noise_block` with ``nu_Sigma_f/k`` (the TFM's critical normalization divides
production by k), with the stacked right-hand sides ``[b_n; b_C]`` of
:func:`msrnoise.perturbations.fission_forcing` (nu mode) and
:func:`msrnoise.perturbations.absorption_source` (closure B, exact in 1-G FV).

Element histograms (binned-kernel tests): the exact density integrated over
the time bins of the fixed-source runs (:data:`FIXED_SOURCE_TIME_EDGES`:
72 edges, 71 bins: the first bin
[0, 1e-8) s and 70 log bins of 10 per decade from 1e-8 s to 0.1 s) and one
overflow bin (72 bins with it) holding the tail beyond 0.1 s, so the
histogram contains ``M0`` exactly. The overflow bin is given the finite
upper edge ``0.1 x 10^0.1`` s (one more log bin) for the uniform-in-bin
kernels; on the slab of that case it carries 2.9e-96 of M0.

The flux observable is :class:`FluxDetector` (volume-integrated flux per
unit steady total birth rate, an exact row from the resolvent); the TFM
package has no flux detector of its own.

The flowing slab (``configs/tfm/v9_fv_manufactured_flow_1g.yaml``):
:class:`ManufacturedFlowTFM`,
the same neutronics with the salt moving at speed u and the precursors
carried by a flow network on the cells (``mixed_cells``: the upwind scheme
of ``flowing.coupled_block``, an exact identity; ``plug``: the exact
characteristic transfer, second order against the continuous problem),
closed by a loop or open.

The one-speed reflecting slab of the analytical cosine series (the exact
reference of the multigroup runs): :class:`SlabSeriesTFM` is the same
construction from
:func:`msrnoise.analytical.slab_element_transfer` and
:func:`~msrnoise.analytical.slab_element_moments` (transport or diffusion):
the exact-kernel and the moment-kernel (e.g. two_moment) mesh TFMs of the
slab and its mesh-free continuous response.

Numerics: dense matrices throughout (``np.asarray`` around every dense
conversion); comparisons use abs-max denominators. Pure numpy/scipy plus the
msrnoise FV modules; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import kernels as kn
from .detectors import Detector
from .layout import TFMDataError
from .modes import AbsorptionMode, ProductionScalingMode, SourceMode, bin_mask, region_label
from .operator import MomentSet, TFMOperator

# time bins of the fixed-source runs: [0, 1e-8, ..., 1e-1] s, 72 edges, 71 bins
FIXED_SOURCE_TIME_EDGES = np.concatenate([[0.0], np.logspace(-8.0, -1.0, 71)])
OVERFLOW_FACTOR = 10.0 ** 0.1          # finite upper edge of the overflow bin: last edge x this
KERNEL_FORMS = ('exponential', 'gamma', 'two_moment', 'binned', 'binned_moment')
REPORT_FORMS = KERNEL_FORMS + ('binned_shift',)
_FORM_POLICY = {'exponential': 'exponential', 'gamma': 'gamma', 'two_moment': 'two_moment',
                'binned': 'binned>two_moment', 'binned_moment': 'binned_moment>two_moment',
                'binned_shift': 'binned_shift>two_moment', 'exact': 'exact'}
APPLICABILITY = 'manufactured_code_verification'
MEDIUM_KEYS = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'u')
FLUX_UNIT = ('volume-integrated flux [n cm/s] per unit steady total birth rate [n/s] '
             '(unit transverse area)')


def _dense(m) -> np.ndarray:
    """A dense float/complex ndarray of a sparse or dense matrix."""
    return np.asarray(m.todense()) if hasattr(m, 'todense') else np.asarray(m)


def _check_omega(omega) -> np.ndarray:
    from .frequency import check_omega
    return check_omega(omega)


class ManufacturedTFM:
    """The exact TFM of the stagnant 1-G FV slab (module docstring).

    mesh: :class:`msrnoise.mesh.Mesh1D` (reflecting); medium: the 1-G scalar
    medium dict (``D``, ``v``, ``sigma_a``, ``nu_sigma_f``, ``u = 0``: the
    stagnant guard of :func:`msrnoise.operators.check_stagnant_medium`);
    precursors: at least one family with scalar ``beta`` and ``lambda``.

    Attributes: ``n_bins`` (cells), ``n_families``, ``lam``, ``beta``
    (per family), ``beta_total``, ``k`` (= nu_Sigma_f/Sigma_a), ``vol``,
    ``x0`` (steady births per cell, sum 1), ``psi`` (ones), ``phi0``
    (steady cell-average flux at unit birth rate), ``A``, ``Ainv``,
    ``moments`` (3, n, n) exact per-birth production moments, ``nu_bt``
    (T, n, n), ``de_bt`` (T, n, n, C), ``absorption_moments`` (T, 3, n, n)
    (joint normalization: per unit total steady birth rate, as the OpenMC
    exports), ``medium_critical`` (nu_Sigma_f/k)."""

    def __init__(self, mesh, medium: dict, precursors: list):
        from .. import operators
        from ..mesh import laplacian_reflecting
        operators.check_stagnant_medium(medium)
        operators.check_precursors(precursors)
        if not precursors:
            raise ValueError('the manufactured TFM needs at least one precursor family')
        for i, p in enumerate(precursors):
            if np.ndim(p['beta']) != 0:
                raise ValueError(f'precursors[{i}].beta must be a scalar (1-G)')
        for key in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            if np.ndim(medium[key]) != 0:
                raise ValueError(f'medium {key} must be a scalar (uniform 1-G medium)')
        self.mesh = mesh
        self.medium = {k: float(medium[k]) for k in MEDIUM_KEYS}
        self.precursors = [dict(p) for p in precursors]
        n = mesh.n_cells
        self.n_bins = self.n = n
        self.lam = np.array([float(p['lambda']) for p in precursors])
        self.beta = np.array([float(p['beta']) for p in precursors])
        self.n_families = self.lam.size
        self.beta_total = float(self.beta.sum())
        self.born_fraction = np.concatenate([[1.0 - self.beta_total], self.beta])  # (T,)
        D, v = float(medium['D']), float(medium['v'])
        sa, nsf = float(medium['sigma_a']), float(medium['nu_sigma_f'])
        self.v, self.sigma_a, self.nu_sigma_f = v, sa, nsf
        vol = np.asarray(mesh.cell_volumes, dtype=float)
        self.vol = vol
        lap = _dense(laplacian_reflecting(mesh, D)).astype(float)
        a = sa * np.eye(n) - lap
        self.A = a
        self.Ainv = np.linalg.solve(a, np.eye(n))
        if not np.all(self.Ainv > 0):
            raise TFMDataError('A^-1 is not entrywise positive: the FV operator is not an '
                               'irreducible M-matrix (every element needs a kernel)')
        # exact criticality of the uniform reflecting medium (L 1 = 0)
        self.k = nsf / sa
        self.medium_critical = dict(self.medium, nu_sigma_f=nsf / self.k)
        self.nu_sigma_f_critical = nsf / self.k
        self.x0 = vol / vol.sum()
        self.psi = np.ones(n)
        self.phi0 = self.Ainv @ (self.x0 / vol)           # A phi0 = births density
        # per-birth (cell-integrated) production moments, exact
        self._vfac = vol[:, None] / vol[None, :]           # vol_d / vol_b
        b = self.Ainv / v                                  # A^-1 V^-1
        self._ainv_m1 = b @ self.Ainv                      # A^-1 V^-1 A^-1
        self._ainv_m2 = b @ self._ainv_m1                  # (A^-1 V^-1)^2 A^-1
        scale = nsf * self._vfac
        self.moments = np.stack([scale * self.Ainv, scale * self._ainv_m1,
                                 2.0 * scale * self._ainv_m2])
        self.mean_time = self._ainv_m1 / self.Ainv          # declared element means [s]
        self.second_moment = 2.0 * self._ainv_m2 / self.Ainv
        # born types: steady birth fraction of type j in b is born_fraction[j] x0[b]
        s_jb = self.born_fraction[:, None] * self.x0[None, :]            # (T, n)
        m0 = self.moments[0]
        self.nu_bt = m0[None, :, :] * s_jb[:, None, :]                    # (T, n, n)
        self.de_bt = self.nu_bt[..., None] * self.beta[None, None, None, :]
        ab = np.stack([sa * self._vfac * self.Ainv, sa * self._vfac * self._ainv_m1,
                       2.0 * sa * self._vfac * self._ainv_m2])           # per birth
        self.absorption_moments = ab[None] * s_jb[:, None, None, :]      # (T, 3, n, n)
        self._res = (None, None)
        self._kcache = (None, None)
        self._hist = {}
        payload = json.dumps({'medium': self.medium, 'widths': vol.tolist(),
                              'precursors': [[float(p['beta']), float(p['lambda'])]
                                             for p in precursors]}, sort_keys=True)
        self.fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    # ----------------------------------------------------------- resolvent
    def resolvent(self, s) -> np.ndarray:
        """R(s) = (s/v + A)^-1 (dense, complex; cached for the last s)."""
        s = complex(s)
        if self._res[0] != s:
            r = np.linalg.solve(s / self.v * np.eye(self.n) + self.A, np.eye(self.n))
            self._res = (s, r)
        return self._res[1]

    def production_transfer(self, s) -> np.ndarray:
        """P(s)[d, b] = nu_Sigma_f vol_d R(s)[d, b] / vol_b, the exact per-birth
        (cell-integrated) production transfer (not divided by k)."""
        return self.nu_sigma_f * self._vfac * self.resolvent(s)

    def _kernel_values(self, s, which):
        s = complex(s)
        if self._kcache[0] != s:
            self._kcache = (s, {})
        cache = self._kcache[1]
        if which not in cache:
            if which == 'F':
                val = self.resolvent(s) / self.Ainv
            else:
                val = (self.resolvent(s) @ ((s / self.v) * self.Ainv)) / self.Ainv
            val.flags.writeable = False
            cache[which] = val
        return cache[which]

    def kernel_F(self, s) -> np.ndarray:
        """Exact element kernel F[d, b](s) = R(s)[d, b] / A^-1[d, b] (F(0) = 1)."""
        if complex(s) == 0:
            return np.ones((self.n, self.n), dtype=complex)
        return self._kernel_values(s, 'F')

    def kernel_one_minus_F(self, s) -> np.ndarray:
        """1 - F, cancellation-free: [R(s) (s/v) A^-1]_db / A^-1[d, b]."""
        if complex(s) == 0:
            return np.zeros((self.n, self.n), dtype=complex)
        return self._kernel_values(s, '1-F')

    def exact_field(self) -> kn.ExactField:
        """The ``exact`` kernel form: :class:`~msrnoise.tfm.kernels.ExactField`
        with the cancellation-free complement and the exact declared moments."""
        return kn.ExactField(self.kernel_F, one_minus=self.kernel_one_minus_F,
                             mean=self.mean_time, second=self.second_moment)

    def flux_row(self, s, mask) -> np.ndarray:
        """Volume-integrated flux in the masked cells per unit birth in each
        cell b: sum_{d in mask} vol_d R(s)[d, b] / vol_b (n,)."""
        w = np.asarray(mask, dtype=float) * self.vol
        r = self.Ainv if complex(s) == 0 else self.resolvent(s)
        return (w @ r) / self.vol

    # ------------------------------------------------------ TFM ingredients
    def moment_set(self) -> MomentSet:
        """Exact eigenvalue-moment kernel inputs in the joint normalization of
        the OpenMC exports (moments per unit total steady birth rate, summed
        over born types): prompt = (1 - beta) M x0, delayed per family
        beta_f M x0, total M x0 (columns weighted by x0[b])."""
        mj = self.moments * self.x0[None, None, :]
        return MomentSet(prompt=(1.0 - self.beta_total) * mj,
                         delayed=mj[..., None] * self.beta[None, None, None, :],
                         total=mj.copy(), delayed_origin='tallied', label='manufactured FV')

    def histogram(self, edges=None, overflow: bool = True) -> dict:
        """Exact element histograms of the production density on the time
        bins of ``edges`` (default :data:`FIXED_SOURCE_TIME_EDGES`) plus, with
        ``overflow``, one bin for the tail beyond the last edge (upper edge
        last x :data:`OVERFLOW_FACTOR`), so the bins sum to M0.

        Returns ``{'a': (n, n, n_bins) (dest, born, time), 'edges',
        'm': (3, n, n) exact moments, 'overflow_share', 'clipped_negative',
        'containment_max_rel'}``: the eigen-sum of a far element's early bin
        can come out at -1e-17 x max; such roundoff is clipped at 0 and its
        total recorded (``clipped_negative``, relative to sum M0)."""
        e = FIXED_SOURCE_TIME_EDGES if edges is None else np.asarray(edges, dtype=float)
        key = (e.tobytes(), bool(overflow))
        if key in self._hist:
            return self._hist[key]
        if e.ndim != 1 or e.size < 2 or e[0] != 0.0 or not np.all(np.diff(e) > 0) \
                or not np.all(np.isfinite(e)):
            raise ValueError('edges must be finite, increasing and start at 0')
        sq = np.sqrt(self.vol)
        sym = sq[:, None] * self.A / sq[None, :]          # vol^1/2 A vol^-1/2 (symmetric)
        lam, q = np.linalg.eigh(0.5 * (sym + sym.T))
        if not np.all(lam > 0):
            raise TFMDataError('A is not positive definite')
        rate = self.v * lam
        t = e
        # bin_j = C(t_j) - C(t_j+1), C(t) = A^-1 exp(-v A t): per mode
        # exp(-r t_j)(-expm1(-r dt_j))/lambda (no subtraction of O(1) terms)
        w = np.exp(-np.outer(t[:-1], rate)) * (-np.expm1(-np.outer(np.diff(t), rate)))
        cols = [w / lam[None, :]]
        edges_out = t.copy()
        if overflow:
            cols.append(np.exp(-t[-1] * rate)[None, :] / lam[None, :])
            edges_out = np.concatenate([t, [t[-1] * OVERFLOW_FACTOR]])
        coef = np.concatenate(cols)                        # (n_bins, modes)
        scale = self.nu_sigma_f * (sq[:, None] / sq[None, :])     # vol_d^1/2 / vol_b^1/2
        a = np.einsum('dk,jk,bk->dbj', q, coef, q) * scale[:, :, None]
        neg = a < 0
        clipped = float(-a[neg].sum())
        a[neg] = 0.0
        m0 = self.moments[0]
        cont = np.abs(a.sum(axis=2) - m0) / m0
        out = {'a': a, 'edges': edges_out, 'm': self.moments.copy(),
               'overflow_share': float(a[..., -1].sum() / m0.sum()) if overflow else 0.0,
               'clipped_negative': clipped / float(m0.sum()),
               'containment_max_rel': float(cont.max()),
               'n_time_bins': int(a.shape[2])}
        self._hist[key] = out
        return out

    def operator(self, grouping: str = 'pooled', kernel_policy='exact', *,
                 delayed_kernel: str = 'element', normalization: str = 'critical',
                 absorption_kernel: str = 'two_moment', edges=None) -> TFMOperator:
        """The TFM kinetics operator of the manufactured system: born-type
        production arrays, exact moments, the exact kernel field, the exact
        histograms (when the policy names a binned form) and the born-type
        absorption moments (closure-B absorption mode)."""
        from .operator import parse_policy
        forms = parse_policy(kernel_policy)
        fs = None
        if any(f in kn.BINNED_FORMS for f in forms):
            h = self.histogram(edges)
            fs = {'a': h['a'], 'edges': h['edges'], 'm': h['m'],
                  'kernel': 'manufactured exact histogram',
                  'overflow_share': h['overflow_share'],
                  'clipped_negative': h['clipped_negative']}
        prov = {'source': 'manufactured', 'fingerprint': self.fingerprint, 'mesh_cells': self.n,
                'length_cm': float(self.mesh.length), 'k_exact': self.k,
                'medium': dict(self.medium),
                'precursors': [{'beta': float(p['beta']), 'lambda': float(p['lambda'])}
                               for p in self.precursors]}
        prov.update(self._provenance_extra())
        return TFMOperator.from_arrays(
            self.nu_bt, self.de_bt, self.lam, self.moment_set(), grouping=grouping,
            normalization=normalization, kernel_policy=kernel_policy,
            delayed_kernel=delayed_kernel, fixed_source=fs,
            exact_kernels=self.exact_field() if 'exact' in forms else None,
            mesh_key='fv_cells', provenance=prov, absorption=self.absorption_moments,
            absorption_kernel=absorption_kernel, **self._operator_extra())

    def _provenance_extra(self) -> dict:
        """Extra provenance of a subclass (none here)."""
        return {}

    def _operator_extra(self) -> dict:
        """Extra TFMOperator.from_arrays arguments of a subclass (none here)."""
        return {}

    # ------------------------------------------------------------ records
    def record(self) -> dict:
        m0 = self.moments[0]
        c2 = m0 * self.moments[2] / self.moments[1] ** 2 - 1.0
        t_flight = float(self.psi @ self.moments[1] @ self.x0 / (self.psi @ m0 @ self.x0))
        return {'kind': 'manufactured 1-G FV TFM', 'n_cells': self.n,
                'length_cm': float(self.mesh.length), 'bc': 'reflecting',
                'k': self.k, 'k_definition': 'nu_sigma_f/sigma_a (exact: uniform reflecting FV)',
                'beta_by_family': self.beta.tolist(), 'lambda_per_s': self.lam.tolist(),
                'flight_time_mean_s': t_flight,
                'infinite_medium_generation_time_s': 1.0 / (self.v * self.sigma_a),
                'element_c2_min': float(c2.min()), 'element_c2_max': float(c2.max()),
                'production_share_c2_ge_1': float(m0[c2 >= 1].sum() / m0.sum()),
                'A_inverse_min_over_max': float(self.Ainv.min() / self.Ainv.max()),
                'per_birth_normalization': 'a unit birth in cell b is the source density '
                                           'e_b/vol_b; production and flux are integrated over '
                                           'the receiving cell (factor vol_d/vol_b, 1 on a '
                                           'uniform mesh)',
                'moments': 'M_n = n! nu_Sigma_f vol_d [(A^-1 V^-1)^n A^-1]_db / vol_b (exact)',
                'kernel': 'F = R(s)/A^-1 elementwise, R(s) = (s/v + A)^-1; '
                          '1 - F = [R(s)(s/v)A^-1]/A^-1',
                'precursor_emission': 'in-cell (stagnant)',
                'born_type_independence': 'exact (one energy group: the production kernel does '
                                          'not depend on the born type)',
                'closure_B': 'exact (1-G FV)', 'applicability': APPLICABILITY}

    # --------------------------------------------------------- FV reference
    def _mode_parts(self, mode) -> dict:
        """FV forcing of a TFM mode: the neutron and precursor rows (b_n
        density (n,), b_C (C, n)), the real births it adds directly (density),
        and the direct extra production and absorption (density), all per
        unit mode amplitude."""
        from .. import perturbations
        n, c = self.n, self.n_families
        zero = np.zeros(n, dtype=complex)
        if getattr(mode, 'flagged', False):
            raise ValueError(f'mode {mode.name}: a flagged variant has no FV counterpart')
        nsf = self.nu_sigma_f_critical
        if isinstance(mode, ProductionScalingMode):
            w = mode.weights(self)
            types = mode.type_indices(self)
            if types == list(range(c + 1)):
                bn, bc = perturbations.fission_forcing(self.phi0, w, nsf, self.precursors)
                bn, bc = np.asarray(bn[0], dtype=complex), np.asarray(bc, dtype=complex)
            else:                        # a subset of production types, same arithmetic
                pert = nsf * w * self.phi0
                bn = (self.born_fraction[0] * pert if 0 in types else zero).astype(complex)
                bc = np.array([self.beta[f - 1] * pert if f in types else zero
                               for f in range(1, c + 1)], dtype=complex)
            extra = sum(self.born_fraction[i] for i in types) * nsf * w * self.phi0
            return {'b_n': bn, 'b_c': bc, 'births': bn, 'production': extra.astype(complex),
                    'absorption': zero}
        if isinstance(mode, AbsorptionMode):
            w = mode.weights(self)
            bn = np.asarray(perturbations.absorption_source(self.phi0, w, self.sigma_a)[0],
                            dtype=complex)
            return {'b_n': bn, 'b_c': np.zeros((c, n), dtype=complex), 'births': zero,
                    'production': zero,
                    'absorption': (self.sigma_a * w * self.phi0).astype(complex)}
        if isinstance(mode, SourceMode):
            if mode.state_vector is not None:
                raise ValueError('source mode with a state_vector has no FV counterpart')
            q = (np.asarray(mode.shape, dtype=complex) if mode.shape is not None
                 else self.x0.astype(complex))
            if q.shape != (n,):
                raise ValueError(f'source shape must have shape ({n},)')
            if mode.region is not None:
                q = q * bin_mask(self, mode.region)
            bn = q / self.vol
            return {'b_n': bn, 'b_c': np.zeros((c, n), dtype=complex), 'births': bn,
                    'production': zero, 'absorption': zero}
        raise ValueError(f'mode {getattr(mode, "name", mode)!r} has no FV counterpart')

    def _fv_observable(self, det, phi, cc, parts, s) -> complex:
        mask = bin_mask(self, det.region).astype(float) * self.vol
        nsf = self.nu_sigma_f_critical
        kind = det.kind
        if kind == 'births':
            dens = (1.0 - self.beta_total) * nsf * phi + self.lam @ cc + parts['births']
            steady = mask @ (nsf * self.phi0)
        elif kind == 'production':
            if det.delayed_production not in ('fission', 'kinetics'):
                raise ValueError(det.delayed_production)
            dens = nsf * phi + parts['production']
            steady = mask @ (nsf * self.phi0)
        elif kind == 'flux':
            dens = phi
            steady = mask @ self.phi0
        elif kind == 'absorption':
            dens = self.sigma_a * phi + parts['absorption']
            steady = mask @ (self.sigma_a * self.phi0)
        else:
            raise ValueError(f'detector kind {kind!r} has no FV observable')
        val = complex(mask @ dens)
        if det.normalize == 'own':
            if not steady > 0:
                raise TFMDataError(f'detector {det.name}: steady value {steady} is not positive')
            val /= steady
        if det.electronics is not None:
            val *= det.electronics_factor(s)
        return val

    def fv_response(self, omega, modes, detectors) -> dict:
        """K_FV[omega, detector, mode] of the FV noise block
        (:func:`msrnoise.operators.noise_block` with nu_Sigma_f/k) for the
        TFM modes and detectors, with the componentwise backward error of
        each block solve. The production detector reads production at the
        fission instant (both of its readings under the element kernel)."""
        from scipy.sparse.linalg import splu
        from .. import operators
        w = _check_omega(omega)
        modes, detectors = list(modes), list(detectors)
        n, c = self.n, self.n_families
        parts = [self._mode_parts(m) for m in modes]
        rhs = np.column_stack([np.concatenate([p['b_n'], np.asarray(p['b_c']).ravel()])
                               for p in parts])
        out = np.empty((w.size, len(detectors), len(modes)), dtype=complex)
        be = np.empty(w.size)
        for wi, om in enumerate(w):
            blk = operators.noise_block(self.mesh, self.medium_critical, self.precursors,
                                        float(om)).tocsc()
            x = splu(blk).solve(rhs)
            res = np.abs(blk @ x - rhs)
            den = abs(blk) @ np.abs(x) + np.abs(rhs)
            be[wi] = float(np.max(np.divide(res, den, out=np.zeros_like(res), where=den != 0)))
            s = 1j * float(om)
            for mi, p in enumerate(parts):
                phi = x[:n, mi]
                cc = x[n:, mi].reshape(c, n)
                for di, det in enumerate(detectors):
                    out[wi, di, mi] = self._fv_observable(det, phi, cc, p, s)
        if not (np.all(np.isfinite(out)) and np.all(np.isfinite(be))):
            raise FloatingPointError('non-finite FV noise solve')
        return {'omega': w, 'K': out, 'backward_error': be,
                'detectors': [d.name for d in detectors], 'modes': [m.name for m in modes],
                'medium': dict(self.medium_critical),
                'definition': 'operators.noise_block (exp(+i omega t), prompt-only fission on '
                              'the neutron rows) with nu_sigma_f/k; RHS [b_n; b_C] from '
                              'perturbations.fission_forcing (nu mode, shape w, delta = '
                              'nu_sigma_f/k), perturbations.absorption_source (closure B, '
                              'delta = sigma_a) and the source births density'}


def from_config(material: dict, geometry: dict) -> ManufacturedTFM:
    """The manufactured TFM of a material set (1-G, scalar, u = 0) on a
    ``slab_1d`` reflecting geometry config."""
    from ..mesh import slab_1d
    if material.get('groups', 1) != 1:
        raise ValueError('the manufactured TFM is 1-group')
    if geometry.get('type') != 'slab_1d' or geometry.get('bc') != 'reflecting':
        raise ValueError('the manufactured TFM needs a reflecting slab_1d geometry')
    mesh = slab_1d(float(geometry['length_cm']), int(geometry['n_cells']))
    return ManufacturedTFM(mesh, material['medium'], material['precursors'])


manufactured_from_config = from_config


# ------------------------------------------- the flowing manufactured TFM

FLOW_TRANSPORTS = ('mixed_cells', 'plug')


class ManufacturedFlowTFM(ManufacturedTFM):
    """The TFM of the flowing 1-G FV slab.

    The neutronics are those of :class:`ManufacturedTFM` (the 1-G FV
    resolvent, exact kernels and moments, reflecting faces; neutrons do not
    advect: the neutron rows of ``flowing.coupled_block`` are the stagnant
    ones), and the born-type arrays are the stagnant system's, as a
    static-fuel eigenvalue export would tally them (columns per birth are
    born-type independent in one group). The salt moves at speed ``u`` (the
    medium's, > 0) through the cells in +x; the precursors are carried by a
    :class:`~msrnoise.tfm.flow.FlowNetwork` on the cells, residence ``dx/u``
    per cell:

    * ``transport='mixed_cells'`` (default): the first-order upwind chain,
      exactly the ``transport.precursor_operator`` scheme of
      :func:`msrnoise.flowing.coupled_block`, so the flowing TFM and the
      flowing FV block are the same system (:meth:`fv_response`);
    * ``transport='plug'``: exact characteristic transfer with creation
      uniform in residence time within a cell, second order in dx against
      the continuous problem (``flowing.harmonic_reference_cell_averages``;
      :meth:`absorption_flux_response`).

    The outlet at x = L returns through a loop (``loop_time_s``, pure delay,
    ``return_fraction``) to the inlet at x = 0, or leaves the model
    (``loop_time_s=None``: the open inlet of both flowing solvers).

    Steady state: births per cell ``x0`` (sum 1) and ``k`` are the Perron
    pair of ``[(1 - beta) I + sum_f beta_f E_f(0)] P`` (P: the per-birth
    production transfer ``moments[0]``), computed here independently of the
    TFM operator's assembly; ``phi0 = A^-1 (x0 / vol)``, ``nu_sigma_f_critical
    = nu_sigma_f / k``. The stagnant values are kept as ``k_static`` (=
    nu_sigma_f/sigma_a), ``x0_static``, ``psi_static``, ``phi0_static``.
    :meth:`operator` builds the flowing :class:`~msrnoise.tfm.operator.
    TFMOperator` (``flow=`` the network) from the stagnant export arrays."""

    def __init__(self, mesh, medium: dict, precursors: list, *, loop_time_s=None,
                 return_fraction: float = 1.0, transport: str = 'mixed_cells'):
        from .. import operators
        from .flow import channel_network
        from .operator import perron
        operators.check_medium(medium)
        u = float(medium['u'])
        if not (np.isfinite(u) and u > 0):
            raise ValueError('the flowing manufactured TFM needs a positive finite salt speed u')
        if transport not in FLOW_TRANSPORTS:
            raise ValueError(f'transport must be one of {FLOW_TRANSPORTS}')
        lt = None
        if loop_time_s is not None:
            lt = float(loop_time_s)
            if not (np.isfinite(lt) and lt >= 0):
                raise ValueError('loop_time_s must be finite and nonnegative (None: open inlet)')
        r = float(return_fraction)
        if not (np.isfinite(r) and 0.0 <= r <= 1.0):
            raise ValueError('return_fraction must be in [0, 1]')
        super().__init__(mesh, dict(medium, u=0.0), precursors)
        self.medium = {k: float(medium[k]) for k in MEDIUM_KEYS}
        self.u, self.loop_time_s, self.return_fraction = u, lt, r
        self.transport = transport
        self.cell_times = np.asarray(mesh.cell_widths, dtype=float) / u
        self.network = channel_network(self.cell_times, kind=transport, loop_time_s=lt,
                                       return_fraction=r, volumes=self.vol,
                                       label=f'manufactured {transport} slab')
        self.k_static, self.x0_static = self.k, self.x0
        self.psi_static, self.phi0_static = self.psi, self.phi0
        n = self.n
        p = self.moments[0]
        emit = (1.0 - self.beta_total) * np.eye(n)
        e0 = []
        for lam, beta in zip(self.lam, self.beta):
            e = self.network.emission(float(lam), 0.0)
            e0.append(e)
            emit = emit + beta * e
        self.emission0 = e0
        k, x0, psi, info = perron(emit @ p)
        self.k, self.x0, self.psi, self.perron_flow = k, x0, psi, info
        self.phi0 = self.Ainv @ (x0 / self.vol)
        self.nu_sigma_f_critical = self.nu_sigma_f / k
        self.medium_critical = dict(self.medium, nu_sigma_f=self.nu_sigma_f_critical)
        self.prompt_births = (1.0 - self.beta_total) * (p @ x0) / k
        payload = json.dumps({'medium': self.medium, 'widths': self.vol.tolist(),
                              'precursors': [[float(q['beta']), float(q['lambda'])]
                                             for q in self.precursors],
                              'flow': {'transport': transport, 'loop_time_s': lt,
                                       'return_fraction': r}}, sort_keys=True)
        self.fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    # ------------------------------------------------------- TFM pieces
    def moment_set(self) -> MomentSet:
        """The stagnant export's moments (columns weighted by x0_static)."""
        mj = self.moments * self.x0_static[None, None, :]
        return MomentSet(prompt=(1.0 - self.beta_total) * mj,
                         delayed=mj[..., None] * self.beta[None, None, None, :],
                         total=mj.copy(), delayed_origin='tallied',
                         label='manufactured FV (stagnant export)')

    def _provenance_extra(self) -> dict:
        return {'k_exact': self.k_static, 'k_flow_model': self.k,
                'flow': {'transport': self.transport, 'u_cm_s': self.u,
                         'loop_time_s': self.loop_time_s,
                         'return_fraction': self.return_fraction,
                         'network_fingerprint': self.network.fingerprint()}}

    def _operator_extra(self) -> dict:
        return {'flow': self.network}

    def record(self) -> dict:
        out = super().record()
        m0 = self.moments[0]
        xs = self.x0_static
        out.update({
            'kind': 'manufactured flowing 1-G FV TFM', 'k': self.k,
            'k_definition': 'Perron root of [(1 - beta) I + sum_f beta_f E_f(0)] P (flowing)',
            'k_static': self.k_static, 'drho_circ_pcm': float((1.0 / self.k - 1.0 / self.k_static)
                                                              * 1e5),
            'flight_time_mean_s': float(self.psi_static @ self.moments[1] @ xs
                                        / (self.psi_static @ m0 @ xs)),
            'precursor_emission': ('flow network: ' + self.transport + ' cells, residence dx/u; '
                                   + ('open inlet' if self.loop_time_s is None else
                                      f'loop {self.loop_time_s} s, return fraction '
                                      f'{self.return_fraction}')),
            'u_cm_s': self.u, 'loop_time_s': self.loop_time_s,
            'return_fraction': self.return_fraction, 'transport': self.transport,
            'network': self.network.record(),
            'fv_identity': ('exact (mixed_cells = the upwind precursor scheme of '
                            'flowing.coupled_block)' if self.transport == 'mixed_cells' else
                            'none (plug: second order against the continuous problem)'),
            'perron_flow': self.perron_flow})
        return out

    # --------------------------------------------------------- FV reference
    def default_source_shape(self, grouping: str = 'pooled') -> np.ndarray:
        """The cells of the TFM's default source mode: the prompt-born births
        per cell normalized to 1 (groupings 'pooled' and 'family'), or the
        total births x0 ('blind', whose single group holds born type 0).
        Under flow the two differ (delayed births are transported)."""
        if grouping == 'blind':
            return self.x0.astype(complex)
        if grouping not in ('pooled', 'family'):
            raise ValueError(f'grouping {grouping!r}')
        q = self.prompt_births
        return (q / q.sum()).astype(complex)

    def _fv_observable(self, det, phi, cc, parts, s) -> complex:
        if det.kind == 'births':
            mask = bin_mask(self, det.region).astype(float)
            dens = ((1.0 - self.beta_total) * self.nu_sigma_f_critical * phi + self.lam @ cc
                    + parts['births'])
            val = complex((mask * self.vol) @ dens)
            if det.normalize == 'own':
                steady = float(mask @ self.x0)          # births per cell (not the production)
                if not steady > 0:
                    raise TFMDataError(f'detector {det.name}: steady value {steady} is not '
                                       'positive')
                val /= steady
            if det.electronics is not None:
                val *= det.electronics_factor(s)
            return val
        return super()._fv_observable(det, phi, cc, parts, s)

    def fv_response(self, omega, modes, detectors, *, grouping: str = 'pooled') -> dict:
        """K_FV[omega, detector, mode] of the flowing FV block
        (:func:`msrnoise.flowing.coupled_block` with nu_sigma_f/k, the loop
        or open inlet) for the TFM modes and detectors, with the
        componentwise backward error of each solve. Right-hand sides as
        :meth:`ManufacturedTFM.fv_response` (perturbations.fission_forcing,
        perturbations.absorption_source, the source births density); the
        shapeless source mode takes :meth:`default_source_shape` of
        ``grouping`` (the grouping of the TFM compared). transport
        'mixed_cells' only (the identity); 'plug' raises ValueError."""
        from scipy.sparse.linalg import splu
        from .. import flowing
        if self.transport != 'mixed_cells':
            raise ValueError("the FV block is the upwind precursor scheme: an identity with "
                             "transport 'mixed_cells' only (compare 'plug' with "
                             "flowing.harmonic_reference_cell_averages)")
        w = _check_omega(omega)
        modes, detectors = list(modes), list(detectors)
        n, c = self.n, self.n_families
        parts = []
        for m in modes:
            if isinstance(m, SourceMode) and m.shape is None and m.state_vector is None \
                    and not getattr(m, 'flagged', False):
                q = self.default_source_shape(grouping)
                if m.region is not None:
                    q = q * bin_mask(self, m.region)
                zero = np.zeros(n, dtype=complex)
                parts.append({'b_n': q / self.vol, 'b_c': np.zeros((c, n), dtype=complex),
                              'births': q / self.vol, 'production': zero, 'absorption': zero})
            else:
                parts.append(self._mode_parts(m))
        rhs = np.column_stack([np.concatenate([p['b_n'], np.asarray(p['b_c']).ravel()])
                               for p in parts])
        out = np.empty((w.size, len(detectors), len(modes)), dtype=complex)
        be = np.empty(w.size)
        for wi, om in enumerate(w):
            blk = flowing.coupled_block(self.mesh, self.medium_critical, self.precursors,
                                        float(om), self.loop_time_s,
                                        self.return_fraction).tocsc()
            x = splu(blk).solve(rhs)
            res = np.abs(blk @ x - rhs)
            den = abs(blk) @ np.abs(x) + np.abs(rhs)
            be[wi] = float(np.max(np.divide(res, den, out=np.zeros_like(res), where=den != 0)))
            s = 1j * float(om)
            for mi, p in enumerate(parts):
                phi = x[:n, mi]
                cc = x[n:, mi].reshape(c, n)
                for di, det in enumerate(detectors):
                    out[wi, di, mi] = self._fv_observable(det, phi, cc, p, s)
        if not (np.all(np.isfinite(out)) and np.all(np.isfinite(be))):
            raise FloatingPointError('non-finite FV noise solve')
        return {'omega': w, 'K': out, 'backward_error': be,
                'detectors': [d.name for d in detectors], 'modes': [m.name for m in modes],
                'medium': dict(self.medium_critical), 'grouping_of_source_default': grouping,
                'definition': 'flowing.coupled_block (exp(+i omega t), prompt-only fission on '
                              'the neutron rows, upwind precursor transport with the loop or '
                              'open inlet) with nu_sigma_f/k; RHS [b_n; b_C] from '
                              'perturbations.fission_forcing (nu mode), '
                              'perturbations.absorption_source (closure B) and the source '
                              'births density'}

    def absorption_flux_response(self, omega, *, grouping: str = 'pooled',
                                 kernel_policy='exact') -> dict:
        """The TFM's flux response per cell to a uniform absorption
        perturbation: ``delta_phi[omega, d]`` (cell average) per unit delta
        sigma_a and unit steady production, from the closure-B absorption
        mode (relative eps: delta sigma_a = eps sigma_a) and one
        :class:`FluxDetector` per cell; the counterpart of
        ``flowing.harmonic_reference_cell_averages(..., delta_sigma_a=1)``,
        whose steady state carries unit production. The steady
        production is the TFM's production detector at s = 0, ``(1/k) sum_i
        G_i x0`` per unit birth rate: with delayed neutrons lost out of the
        model (loop decay, open inlet) it exceeds the birth rate (here
        nu_sigma_f/sigma_a per birth, every birth being absorbed in the
        reflecting slab), so the per-birth response is divided by it."""
        from .detectors import Detector
        from .frequency import solve
        op = self.operator(grouping, kernel_policy)
        dets = [FluxDetector(self, region=[d], label=str(d)) for d in range(self.n)]
        r = solve(op, omega, [AbsorptionMode('B', one_group=True)], dets)
        prod = Detector('production').steady(op)
        dphi = r.K[:, :, 0] / (self.sigma_a * self.vol[None, :] * prod)
        return {'omega': r.omega, 'delta_phi': dphi, 'k': op.k, 'k_static': op.k_static,
                'steady_production_per_birth': prod, 'backward_error': r.backward_error,
                'definition': 'closure-B absorption mode (eps = delta sigma_a / sigma_a) on '
                              'per-cell flux detectors / (sigma_a vol_d P0), P0 the steady '
                              'production per unit birth rate (production detector at s = 0): '
                              'cell-average flux response per unit delta sigma_a per unit '
                              'steady production'}


def flow_from_config(material: dict, geometry: dict, *, loop_time_s=None,
                     return_fraction: float = 1.0,
                     transport: str = 'mixed_cells') -> ManufacturedFlowTFM:
    """The flowing manufactured TFM of a 1-G scalar material set (u > 0) on
    a ``slab_1d`` reflecting geometry config."""
    from ..mesh import slab_1d
    if material.get('groups', 1) != 1:
        raise ValueError('the manufactured TFM is 1-group')
    if geometry.get('type') != 'slab_1d' or geometry.get('bc') != 'reflecting':
        raise ValueError('the manufactured TFM needs a reflecting slab_1d geometry')
    mesh = slab_1d(float(geometry['length_cm']), int(geometry['n_cells']))
    return ManufacturedFlowTFM(mesh, material['medium'], material['precursors'],
                               loop_time_s=loop_time_s, return_fraction=return_fraction,
                               transport=transport)


manufactured_flow_from_config = flow_from_config


# --------------------------------------------- the one-speed slab series TFM

SERIES_MODELS = ('transport', 'diffusion')


class SlabSeriesTFM:
    """The TFM of a homogeneous one-speed reflecting slab from the analytical
    cosine series (:mod:`msrnoise.analytical`; the exact reference of the
    multigroup runs), on the bins of ``edges`` (cm, the slab ``[0, edges[-1]]``,
    reflecting faces, flat in-bin births).

    * The exact per-birth production transfer ``P[d, b](s)`` (production in
      bin d per neutron born uniformly and isotropically in bin b at t = 0)
      is :func:`msrnoise.analytical.slab_element_transfer` (``n_terms``
      modes), its moments ``M_n = (-1)^n d^n P/ds^n (0)`` are
      :func:`~msrnoise.analytical.slab_element_moments` (``n_terms_moments``
      modes, default ``n_terms``); ``model`` 'transport' (the exact
      plane-wave kernel) or 'diffusion' (``D = 1/(3 Sigma_t)`` unless
      given).
    * Criticality: every column of ``M0`` sums to the infinite medium's
      ``k = nu_Sigma_f/Sigma_a`` (no leakage) and ``h_b M0[d, b] = h_d M0[b,
      d]`` (reciprocity), so the steady births are ``x0 = h/L`` (unit total
      birth rate) and ``psi = 1``; ``k`` is that exact value (the operator's
      Perron root equals it to the series tail).
    * Born types: one energy group and one speed, so the production per
      birth does not depend on the born type; production of family f is
      ``beta_f`` times the total (the MG library's split), the steady birth
      fraction of type j in b is ``(1 - beta, beta_f)_j x0[b]``, and the
      absorption moments are ``(Sigma_a/nu_Sigma_f)`` times the production
      moments (absorption and production both follow the flux).
      :meth:`operator` builds the :class:`~msrnoise.tfm.operator.TFMOperator`
      in the joint normalization of the exports (as
      :class:`ManufacturedTFM`), with any eigenvalue-moment kernel policy
      (e.g. 'two_moment': the series moments in the MC operator's kernel
      form) or 'exact' (the element kernel ``F = P(s)/P(0)``,
      :meth:`exact_field`; its complement ``1 - F = (P(0) - P(s))/P(0)`` is
      formed by subtraction, relative accuracy about eps/|s T|: 2e-11 at
      1e-2 rad/s on msr_1g_baseline).
    * :meth:`continuous_response` is the mesh-free response of the slab
      (:func:`msrnoise.analytical.slab_series_response`) for the msrnoise.tfm
      nu mode (``production_scaling``, every production type) and source
      mode, on births and production detectors of bin regions: the
      continuum the mesh TFM approximates (its TFM mesh term is the flat
      in-bin births).

    The modes and detectors of :mod:`msrnoise.tfm` take this object for
    their bin masks (``n_bins``). Pure numpy/scipy; no OpenMC, h5py or
    ``tools/`` imports."""

    def __init__(self, edges, *, sigma_t: float, sigma_a: float, nu_sigma_f: float, v: float,
                 precursors: list, model: str = 'transport', D: float | None = None,
                 n_terms: int | None = None, n_terms_moments: int | None = None):
        from .. import analytical as an
        from .. import operators
        if model not in SERIES_MODELS:
            raise ValueError(f'model must be one of {SERIES_MODELS}')
        operators.check_precursors(precursors)
        if not precursors:
            raise ValueError('the slab series TFM needs at least one precursor family')
        for i, p in enumerate(precursors):
            if np.ndim(p['beta']) != 0 or np.ndim(p['lambda']) != 0:
                raise ValueError(f'precursors[{i}]: scalar beta and lambda (one group)')
        if not nu_sigma_f > 0:
            raise ValueError('nu_sigma_f must be positive (critical normalization)')
        self._an = an
        self.edges = an._check_edges(edges)
        self.n_terms = an.SLAB_SERIES_TERMS if n_terms is None else an._check_terms(n_terms)
        self.n_terms_moments = self.n_terms if n_terms_moments is None else \
            an._check_terms(n_terms_moments)
        self.model = model
        self.material = {'sigma_t': float(sigma_t), 'sigma_a': float(sigma_a),
                         'nu_sigma_f': float(nu_sigma_f), 'v': float(v)}
        if D is not None:
            self.material['D'] = float(D)
        self.precursors = [{'beta': float(p['beta']), 'lambda': float(p['lambda'])}
                           for p in precursors]
        self.lam = np.array([p['lambda'] for p in self.precursors])
        self.beta = np.array([p['beta'] for p in self.precursors])
        self.beta_total = float(self.beta.sum())
        self.n_families = self.lam.size
        self.born_fraction = np.concatenate([[1.0 - self.beta_total], self.beta])
        self.h = np.diff(self.edges)
        self.length = float(self.edges[-1])
        n = self.h.size
        self.n_bins = self.n = n
        self.sigma_a, self.nu_sigma_f, self.v = float(sigma_a), float(nu_sigma_f), float(v)
        self.k = self.nu_sigma_f / self.sigma_a
        self.x0 = self.h / self.length
        self.psi = np.ones(n)
        self.moments = an.slab_element_moments(self.edges, model=model, D=D,
                                               n_terms=self.n_terms_moments, **self._mat())
        m0 = self.moments[0]
        if not np.all(m0 > 0):
            raise TFMDataError('slab series: a per-birth production moment M0 is not positive')
        self.mean_time = self.moments[1] / m0
        self.second_moment = self.moments[2] / m0
        s_jb = self.born_fraction[:, None] * self.x0[None, :]             # (T, n)
        self.nu_bt = m0[None, :, :] * s_jb[:, None, :]
        self.de_bt = self.nu_bt[..., None] * self.beta[None, None, None, :]
        self.absorption_moments = (self.sigma_a / self.nu_sigma_f) * \
            self.moments[None] * s_jb[:, None, None, :]
        self._cos = None
        self._pcache = (None, None)
        payload = json.dumps({'edges': self.edges.tolist(), 'model': model,
                              'material': self.material, 'precursors': self.precursors,
                              'n_terms': self.n_terms, 'n_terms_moments': self.n_terms_moments},
                             sort_keys=True)
        self.fingerprint = hashlib.sha256(payload.encode()).hexdigest()

    def _mat(self) -> dict:
        m = self.material
        return {'sigma_t': m['sigma_t'], 'sigma_a': m['sigma_a'],
                'nu_sigma_f': m['nu_sigma_f'], 'v': m['v']}

    # ------------------------------------------------------------ kernels
    def transfer(self, s) -> np.ndarray:
        """P[d, b](s), the exact per-birth production transfer (``n_terms``
        modes; cached for the last s)."""
        s = complex(s)
        if self._pcache[0] != s:
            if self._cos is None:
                self._cos = self._an.slab_bin_cosines(self.edges, self.n_terms)
            p = self._an.slab_element_transfer(s, self.edges, model=self.model,
                                               D=self.material.get('D'), n_terms=self.n_terms,
                                               _cos=self._cos, **self._mat())
            p.flags.writeable = False
            self._pcache = (s, p)
        return self._pcache[1]

    def kernel_F(self, s) -> np.ndarray:
        """Exact element kernel F[d, b](s) = P(s)/P(0) (F(0) = 1)."""
        if complex(s) == 0:
            return np.ones((self.n, self.n), dtype=complex)
        return self.transfer(s) / self.moments[0]

    def kernel_one_minus_F(self, s) -> np.ndarray:
        """1 - F = (P(0) - P(s))/P(0), by subtraction (class docstring)."""
        if complex(s) == 0:
            return np.zeros((self.n, self.n), dtype=complex)
        return (self.moments[0] - self.transfer(s)) / self.moments[0]

    def exact_field(self) -> kn.ExactField:
        """The ``exact`` kernel form with the series' declared moments."""
        return kn.ExactField(self.kernel_F, one_minus=self.kernel_one_minus_F,
                             mean=self.mean_time, second=self.second_moment)

    def moment_set(self) -> MomentSet:
        """Eigenvalue-moment kernel inputs in the joint normalization of the
        exports: prompt (1 - beta) M x0, delayed per family beta_f M x0, total
        M x0 (columns weighted by x0[b])."""
        mj = self.moments * self.x0[None, None, :]
        return MomentSet(prompt=(1.0 - self.beta_total) * mj,
                         delayed=mj[..., None] * self.beta[None, None, None, :],
                         total=mj.copy(), delayed_origin='tallied',
                         label=f'slab series ({self.model})')

    def operator(self, grouping: str = 'pooled', kernel_policy='two_moment', *,
                 delayed_kernel: str = 'element', normalization: str = 'critical',
                 absorption_kernel: str = 'two_moment') -> TFMOperator:
        """The TFM kinetics operator of the series slab: born-type production
        arrays, the series moments, the exact kernel field (policy 'exact')
        and the born-type absorption moments (closure-B absorption mode)."""
        from .operator import parse_policy
        forms = parse_policy(kernel_policy)
        if any(f in kn.BINNED_FORMS for f in forms):
            raise ValueError('the slab series TFM has no histogram (binned forms refused)')
        prov = {'source': 'slab_series', 'fingerprint': self.fingerprint, 'model': self.model,
                'n_bins': self.n, 'length_cm': self.length, 'k_exact': self.k,
                'n_terms': self.n_terms, 'n_terms_moments': self.n_terms_moments,
                'material': dict(self.material), 'precursors': list(self.precursors)}
        return TFMOperator.from_arrays(
            self.nu_bt, self.de_bt, self.lam, self.moment_set(), grouping=grouping,
            normalization=normalization, kernel_policy=kernel_policy,
            delayed_kernel=delayed_kernel,
            exact_kernels=self.exact_field() if 'exact' in forms else None,
            mesh_key=f'slab_series_{self.n}', provenance=prov,
            absorption=self.absorption_moments, absorption_kernel=absorption_kernel)

    # ---------------------------------------------------- the continuum
    def continuous_response(self, omega, modes, detectors) -> dict:
        """The mesh-free series response K[omega, detector, mode] of the slab
        (:func:`msrnoise.analytical.slab_series_response`, ``n_terms``
        modes) for the msrnoise.tfm nu mode (``production_scaling``, every
        production type; region and shape) and source mode (region and
        shape; no state vector) on births and production detectors of bin
        regions (absolute or 'own' normalization; no electronics), per unit
        steady total birth rate.

        Births are formed from the production series, ``births = N(s) x
        production + q`` per bin (q the source mode's external births, exact
        on the bins; the nu mode has none: its direct extra production is in
        the production): the identity of the continuous equations (the
        returns of production are the births beyond the source), used
        because the births series of
        :func:`~msrnoise.analytical.slab_series_response` carries the cosine
        series of the region's indicator itself, whose bin integrals converge
        only like 1/N (the production terms fall like 1/B^3: a 1/N^2
        tail)."""
        w = _check_omega(omega)
        modes, detectors = list(modes), list(detectors)
        out = np.empty((w.size, len(detectors), len(modes)), dtype=complex)
        nfac = self._an.emission_factor(1j * w, self.precursors)
        for mi, m in enumerate(modes):
            if isinstance(m, ProductionScalingMode):
                if m.type_indices(self) != list(range(self.n_families + 1)):
                    raise ValueError(f'mode {m.name}: the series nu mode scales every type')
                kind, wt = 'production_scaling', m.weights(self)
                q = np.zeros(self.n, dtype=complex)
            elif isinstance(m, SourceMode) and not getattr(m, 'flagged', False):
                if m.state_vector is not None:
                    raise ValueError('source mode with a state_vector has no series form')
                q = (np.asarray(m.shape, dtype=complex) if m.shape is not None
                     else self.x0.astype(complex))
                if m.region is not None:
                    q = q * bin_mask(self, m.region)
                kind, wt = 'source', q / self.x0          # births density w/L: w = q L / h
            else:
                raise ValueError(f'mode {getattr(m, "name", m)!r} has no series form')
            r = self._an.slab_series_response(w, self.edges, wt, precursors=self.precursors,
                                              model=self.model, D=self.material.get('D'),
                                              mode=kind, n_terms=self.n_terms, **self._mat())
            bins = {'production': r['production'],
                    'births': nfac[:, None] * r['production'] + q[None, :]}
            for di, det in enumerate(detectors):
                if det.kind not in ('births', 'production') or det.electronics is not None:
                    raise ValueError(f'detector {det.name}: births or production without '
                                     'electronics only')
                mask = bin_mask(self, det.region).astype(float)
                val = bins[det.kind] @ mask
                if det.normalize == 'own':
                    val = val / float(mask @ self.x0)     # steady births = production/k = h/L
                out[:, di, mi] = val
        return {'omega': w, 'K': out, 'detectors': [d.name for d in detectors],
                'modes': [m.name for m in modes], 'model': self.model,
                'n_terms': self.n_terms,
                'definition': 'analytical.slab_series_response: production bin integrals of '
                              'the continuous (mesh-free) critical slab per unit steady total '
                              'birth rate, summed over the detector region; births = N(s) x '
                              'production + the source births (exact on the bins)'}

    def record(self) -> dict:
        m0 = self.moments[0]
        c2 = m0 * self.moments[2] / self.moments[1] ** 2 - 1.0
        return {'kind': 'one-speed reflecting-slab series TFM', 'model': self.model,
                'n_bins': self.n, 'length_cm': self.length, 'edges_cm': self.edges.tolist(),
                'material': dict(self.material), 'precursors': list(self.precursors),
                'k': self.k, 'k_definition': 'nu_sigma_f/sigma_a (column sums of M0: no '
                                             'leakage from a reflecting slab)',
                'column_sum_M0_minus_k_max_abs': float(np.abs(m0.sum(axis=0) - self.k).max()),
                'n_terms': self.n_terms, 'n_terms_moments': self.n_terms_moments,
                'element_c2_min': float(c2.min()), 'element_c2_max': float(c2.max()),
                'infinite_medium_generation_time_s': 1.0 / (self.v * self.sigma_a),
                'fingerprint': self.fingerprint}


# ------------------------------------------------------------------- flux

class FluxDetector(Detector):
    """Flux observable of a manufactured TFM: the volume-integrated flux in the
    region's cells per unit steady total birth rate, ``R_phi(s)[(h, b)] =
    sum_{d in region} vol_d R(s)[d, b] / vol_b`` for every born-type group h
    (one energy group: born-type independent). It is a transport quantity
    and not divided by k. Direct term: the flux of a mode's fictitious
    births (closure B: ``R_phi(s) q_B``, the removed neutrons' future flux);
    the nu mode's extra production makes births, which are in z, so it has
    none. Normalization and electronics as :class:`Detector`."""

    def __init__(self, model: ManufacturedTFM, region=None, normalize='absolute', label=None,
                 electronics=None):
        super().__init__('births', region, normalize, label, electronics)
        self.kind = 'flux'
        self.model = model
        lab = region_label(region, label)
        name = 'flux' if lab is None else f'flux[{lab}]'
        self.name = name if self.electronics is None else f'{name}+electronics'

    @property
    def unit(self) -> str:
        u = FLUX_UNIT if self.normalize == 'absolute' else \
            'volume-integrated flux relative to its steady value'
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self) -> dict:
        out = super().describe()
        out.update({'kind': 'flux', 'unit': self.unit, 'delayed_production': None,
                    'fictitious_births': 'included as their removed future flux (closure B)',
                    'definition': 'sum_{d in region} vol_d R(s)[d, b]/vol_b, R(s) = (s/v + A)^-1 '
                                  '(exact; manufactured FV only)'})
        return out

    def check(self, op) -> None:
        """Refuse an operator not built by this detector's manufactured model
        (:meth:`ManufacturedTFM.operator` records the model fingerprint)."""
        if op.provenance.get('fingerprint') != self.model.fingerprint or \
                op.n_bins != self.model.n:
            raise TFMDataError('flux detector: the operator was not built from this '
                               'manufactured model (fingerprint or cell count differ)')
        bin_mask(op, self.region)

    def _raw_row(self, op, s) -> np.ndarray:
        self.check(op)
        mask = bin_mask(op, self.region)
        return self.model.flux_row(s, mask)[op.state_bin].astype(complex)

    def direct_term(self, op, s, mode, row=None) -> complex:
        f = mode.fictitious(op)
        if f is None:
            return 0j
        r = self.base_row(op, s) if row is None else row
        val = complex(r @ f)
        if val != 0 and self.electronics is not None:
            val *= self.electronics_factor(s)
        return val


# ----------------------------------------------------------- comparisons

def compare(k_got, k_ref) -> dict:
    """TFM against a reference ``[omega, detector, mode]``: per (detector,
    mode) the pointwise relative error ``|d|/|ref|`` (abs denominators) and
    the abs-max form ``max_omega |d| / max_omega |ref|`` (both 0/0 = 0, x/0 =
    inf); ``max_rel`` is the larger of the pointwise maxima (the gated
    value)."""
    k_got, k_ref = np.asarray(k_got), np.asarray(k_ref)
    d = np.abs(k_got - k_ref)
    den = np.abs(k_ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        point = np.where(den > 0, d / np.where(den > 0, den, 1.0),
                         np.where((d == 0) & (den <= 0), 0.0, np.inf))
        top, low = d.max(axis=0), den.max(axis=0)
        absmax = np.where(low > 0, top / np.where(low > 0, low, 1.0),
                          np.where((top == 0) & (low <= 0), 0.0, np.inf))
    return {'pointwise': point, 'pointwise_max': point.max(axis=0), 'absmax': absmax,
            'max_rel': float(point.max()), 'max_rel_absmax': float(absmax.max())}


# ------------------------------------------------------- kernel-form report

def _dominant(mat) -> complex:
    w = np.linalg.eigvals(_dense(mat))
    return complex(w[int(np.argmax(np.abs(w)))])


def kernel_form_report(model: ManufacturedTFM, omega, *, forms=KERNEL_FORMS,
                       grouping: str = 'pooled', mode=None, detector=None,
                       rule_omega_t_max: float = 0.1, rule_ratio=(0.5, 2.0),
                       two_moment_omega_t_max: float = 1.0,
                       binned_omega_t_max: float = 0.5, edges=None) -> dict:
    """Kernel-form report: the TFM response with each kernel form built
    from the exact element data (``exponential``, ``gamma`` and
    ``two_moment`` from the exact moments; raw ``binned``, ``binned_moment``
    and ``binned_shift`` from the exact histogram) against the exact-kernel
    TFM, on ``mode`` (default the uniform nu mode) and ``detector`` (default
    total births); errors are pointwise ``|K_form - K_exact| / |K_exact|``.

    The closed-loop rule ``(omega^2/2) |N(s) psi^T dM2 x0| / (psi^T M0 x0
    |1 - mu(i omega)|)`` with ``dM2 = M2 - 2 M0 o T^2`` (per-birth total
    production moments, ``T = M1/M0`` per element) and ``mu`` the dominant
    eigenvalue of ``K_hat(i omega)`` with the exact kernel predicts the
    exponential error near DC. Assertions (accuracy, not order), with
    ``T`` the production-weighted mean flight time ``psi^T M1 x0 / psi^T M0
    x0``:

    * ``closed_loop_rule``: for ``omega T <= rule_omega_t_max`` the
      exponential error / rule lies in ``rule_ratio``;
    * ``two_moment_gamma_below_exponential``: for ``omega T <=
      two_moment_omega_t_max`` the two_moment and gamma errors are below the
      exponential error;
    * ``binned_moment_at_or_below_binned``: for ``omega T <=
      binned_omega_t_max`` the binned_moment error is at or below the raw
      binned error.

    Above those bands the relations are reported only (``reversals``)."""
    from .frequency import solve
    if not isinstance(model, ManufacturedTFM) or getattr(model, 'network', None) is not None:
        raise ValueError('kernel_form_report is defined for the stagnant manufactured TFM only (its '
                         'closed-loop rule uses the stagnant N(s)); got '
                         f'{type(model).__name__}'
                         + (' with a flow network' if getattr(model, 'network', None) is not None
                            else ''))
    w = _check_omega(omega)
    forms = list(forms)
    bad = [f for f in forms if f not in REPORT_FORMS]
    if bad:
        raise ValueError(f'unknown kernel forms {bad}; known {REPORT_FORMS}')
    mode = ProductionScalingMode() if mode is None else mode
    detector = Detector('births') if detector is None else detector
    op_ex = model.operator(grouping, 'exact')
    k_ex = solve(op_ex, w, [mode], [detector])
    ref = k_ex.K[:, 0, 0]
    out = {'omega': w, 'K_exact': ref, 'K': {}, 'error': {}, 'form_shares': {},
           'backward_error_max': {'exact': float(k_ex.backward_error.max())}}
    for f in forms:
        op_f = model.operator(grouping, _FORM_POLICY[f], edges=edges)
        r = solve(op_f, w, [mode], [detector])
        kf = r.K[:, 0, 0]
        out['K'][f] = kf
        out['error'][f] = np.abs(kf - ref) / np.abs(ref)
        out['form_shares'][f] = op_f.form_shares()['share']
        out['backward_error_max'][f] = float(r.backward_error.max())
    # closed-loop rule (mesh level; born-type independent)
    m0, m1, m2 = model.moments
    tel = m1 / m0
    dm2 = m2 - 2.0 * m0 * tel * tel
    x0, psi = model.x0, model.psi
    t_ref = float(psi @ m1 @ x0 / (psi @ m0 @ x0))
    s = 1j * w
    nfac = 1.0 - np.sum(model.beta[None, :] * s[:, None] / (model.lam[None, :] + s[:, None]),
                        axis=1)
    mu = np.array([_dominant(op_ex.K(1j * om)) for om in w])
    rule = (w ** 2 / 2.0) * np.abs(nfac * (psi @ dm2 @ x0)) / (
        (psi @ m0 @ x0) * np.abs(1.0 - mu))
    wt = w * t_ref
    out.update({'rule': rule, 'mu': mu, 'N': nfac, 'omega_T': wt, 'T_s': t_ref})
    asserts, reversals = {}, {}
    err = out['error']
    if 'exponential' in err:
        sel = wt <= rule_omega_t_max
        ratio = err['exponential'] / rule
        lo, hi = float(rule_ratio[0]), float(rule_ratio[1])
        ok = bool(sel.any() and np.all((ratio[sel] >= lo) & (ratio[sel] <= hi)))
        asserts['closed_loop_rule'] = {
            'pass': ok, 'omega_T_max': rule_omega_t_max, 'ratio_band': [lo, hi],
            'n_points': int(sel.sum()),
            'ratio_min': float(ratio[sel].min()) if sel.any() else None,
            'ratio_max': float(ratio[sel].max()) if sel.any() else None,
            'definition': 'exponential error / closed-loop rule for omega T <= omega_T_max'}
        out['rule_ratio'] = ratio
    if all(f in err for f in ('exponential', 'two_moment', 'gamma')):
        sel = wt <= two_moment_omega_t_max
        below = (err['two_moment'] < err['exponential']) & (err['gamma'] < err['exponential'])
        ok = bool(sel.any() and np.all(below[sel]))
        asserts['two_moment_gamma_below_exponential'] = {
            'pass': ok, 'omega_T_max': two_moment_omega_t_max, 'n_points': int(sel.sum()),
            'max_two_moment_over_exponential': float(np.max(err['two_moment'][sel]
                                                            / err['exponential'][sel]))
            if sel.any() else None,
            'max_gamma_over_exponential': float(np.max(err['gamma'][sel]
                                                       / err['exponential'][sel]))
            if sel.any() else None}
        reversals['two_moment_above_exponential_rad_s'] = \
            w[err['two_moment'] >= err['exponential']].tolist()
        reversals['gamma_above_exponential_rad_s'] = w[err['gamma'] >= err['exponential']].tolist()
    if all(f in err for f in ('binned', 'binned_moment')):
        sel = wt <= binned_omega_t_max
        ok = bool(sel.any() and np.all(err['binned_moment'][sel] <= err['binned'][sel]))
        asserts['binned_moment_at_or_below_binned'] = {
            'pass': ok, 'omega_T_max': binned_omega_t_max, 'n_points': int(sel.sum()),
            'max_binned_moment_over_binned': float(np.max(err['binned_moment'][sel]
                                                          / err['binned'][sel]))
            if sel.any() else None}
        reversals['binned_moment_above_binned_rad_s'] = \
            w[err['binned_moment'] > err['binned']].tolist()
    out['assertions'] = asserts
    out['reversals'] = reversals
    out['passed'] = bool(all(a['pass'] for a in asserts.values()))
    if any(f.startswith('binned') for f in forms):
        h = model.histogram(edges)
        op_b = model.operator(grouping, 'binned_moment>two_moment', edges=edges) \
            if 'binned_moment' in forms else None
        info = {'n_time_bins': h['n_time_bins'], 'overflow_share': h['overflow_share'],
                'clipped_negative': h['clipped_negative'],
                'containment_max_rel': h['containment_max_rel'],
                'edges': 'edges of the fixed-source runs (FIXED_SOURCE_TIME_EDGES) plus an '
                         'overflow bin' if edges is None else 'supplied'}
        if op_b is not None:
            info['binned_moment'] = op_b.kernel_info()['0']
        out['histogram'] = info
    return out


def report_record(rep: dict) -> dict:
    """JSON-ready summary of :func:`kernel_form_report` (no arrays)."""
    return {'T_s': rep['T_s'], 'forms': list(rep['error']),
            'max_error': {f: float(e.max()) for f, e in rep['error'].items()},
            'max_error_omega_T_le_1': {f: float(e[rep['omega_T'] <= 1.0].max())
                                       if np.any(rep['omega_T'] <= 1.0) else None
                                       for f, e in rep['error'].items()},
            'assertions': rep['assertions'], 'reversals': rep['reversals'],
            'passed': rep['passed'], 'form_shares': rep['form_shares'],
            'backward_error_max': rep['backward_error_max'],
            'histogram': rep.get('histogram'),
            'definition': 'pointwise |K_form - K_exact| / |K_exact| on the report mode and '
                          'detector; rule = (omega^2/2)|N psi^T dM2 x0| / (psi^T M0 x0 |1 - mu|)'}
