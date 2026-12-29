"""Frequency-domain TFM kernels ``K[omega, detector, mode]``.

Convention ``exp(+i omega t)``, ``s = i omega``, omega in rad/s. For each
omega the solver factors one matrix and reuses it for every mode:

    K[omega, det, mode] = R_det(s) (I - K(s))^-1 q_mode(s) + direct(det, mode, s)

with ``q_mode`` the source of real births of the mode and the direct term
assembled by the detector (:mod:`msrnoise.tfm.modes`,
:mod:`msrnoise.tfm.detectors`; the source mode has none). The layout matches
``spectra.propagate_csd`` (``K[f, detector, source]``);
:func:`to_mpact_layout` returns the ``[omega, j, r]`` layout of
``mpact.noise_kernel`` (j = mode/perturbation, r = detector/response).

Numerics:

* The public API rejects omega <= 0 (and non-finite omega).
* ``I - K(s)`` is assembled as ``(I - K0) + dA(s)`` with the
  cancellation-free ``dA = (1/k) sum_i G_i o (1 - H_i F_i)``
  (:meth:`TFMOperator.I_minus_K`).
* Critical normalization (the default) makes ``I - K0`` singular with null
  vector x0 (k is the Rayleigh-quotient Perron root of the stored K0), so
  near DC the response is ``O(1/s)``. A plain LU carries the eps-level
  defect of the stored matrix along the Perron mode, and its own rounding
  there, amplified by ``1/|sigma|``, ``sigma(s) = psi^T dA(s) x0 ~ s *
  residue``: 7.5e-13 relative at 1e-3 rad/s on a one-bin system, up to
  2e-12 on random 5-bin systems near ``|sigma| = 1e-3``. That error is
  estimated per omega as ``defect/|sigma|``, ``defect = |psi^T (I - K0)
  x0| + eps psi^T |I - K0| x0`` (:func:`criticality_defect`). Where the
  estimate exceeds ``DEFLATE_ERR`` (1e-14) the solver imposes the exact
  criticality instead: it writes ``z = w + alpha x0`` with ``w_p = 0``
  (``p = argmax x0``) and replaces column p of ``I - K(s)`` by
  ``dA(s) x0 / sigma`` (``alpha = u_p / sigma``), a well-conditioned
  matrix that uses only the O(s) entries near DC.
* The deflated form computes components that are small at higher omega
  (delayed-born births ~ ``H_f(s)``) as ``w_i + alpha x0_i`` and loses
  ~eps/|H_f| of their relative accuracy (componentwise backward error
  2e-13 at 14 rad/s on the ``|sigma| ~ beta`` plateau and 1e-9 at
  1e3 rad/s, one bin, family grouping). Where the deflated backward error
  exceeds both ``DEFLATE_BE_MAX`` (1e-13) and the plain-LU estimate, the
  plain LU is used at that omega (an extra factorization, recorded as a
  fallback). ``deflate=True`` / ``False`` forces either form at every
  omega on a critical operator; ``normalization='none'`` never deflates,
  and ``deflate=True`` on it is refused (TFMDataError, before any
  factorization): its ``I - K0`` is regular, so there is no null vector
  to impose.
* One LU per omega, reused across modes: dense LAPACK up to
  ``operator.DENSE_MAX_STATES`` states, scipy ``splu`` above, each solve
  followed by ``REFINE_STEPS`` (1) step of iterative refinement. With fewer
  detectors than modes the adjoint ``(I - K)^H y = R^H`` is solved instead
  (explicit conjugation, ``trans='H'``) and ``K = y^H Q``.
* The componentwise (Oettli-Prager) backward error of every solve against
  the assembled ``I - K(s)`` is recorded per omega,
  ``max_i |b - A x|_i / (|A| |x| + |b|)_i``. In an adjoint solve a state
  that no path of couplings joins to the detector has the exact value 0, but
  the LU can leave about 1e-20 there, which reads as an error of 1. Where
  the error of an adjoint solve exceeds ``DEFLATE_BE_MAX``, these states
  (found from the nonzero pattern alone, :func:`_uncoupled`) are set to 0
  and ``K`` and the error are formed again, before the choice of the plain
  LU.

Modes (:mod:`msrnoise.tfm.modes`): ``source``, ``production_scaling``
(the nu mode) and ``absorption`` (closure B), plus the flagged variants
``births_scaling_tfmb_step`` and ``kernel_scaled`` (negative tests only).
Detectors (:mod:`msrnoise.tfm.detectors`): 'births' (real births: prompt
and delayed emission plus the external source; closure-B fictitious births
excluded), 'production' (neutrons produced at the physical fission instant,
``(1/k) sum_i G_i o F_i`` with every type's element flight kernel, so the
``delayed_kernel`` switch changes the kinetics only;
``delayed_production='kinetics'`` is the explicit opt-in for comparison with
step models) and
'absorption' (born-type absorption tallies only), with optional electronics.
They are re-exported here (``SourceMode``, ``Detector``,
``per_bin_sources``, ``per_bin_detectors``).

Pure numpy/scipy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detectors import DETECTOR_KINDS, Detector, per_bin_detectors          # noqa: F401
from .layout import TFMDataError
from .modes import (SourceMode, bin_mask as _bin_mask, per_bin_modes,        # noqa: F401
                    per_bin_sources, region_label as _region_label)

CONVENTION = 'exp(+i omega t), s = i omega, omega in rad/s'
REPORTING_OMEGA = np.logspace(-2.0, 4.0, 61)      # the reporting grid [rad/s]
DEFLATE_ERR = 1e-14           # deflate where defect/|sigma| (plain-LU error estimate) exceeds this
DEFLATE_BE_MAX = 1e-13        # ...unless the deflated backward error exceeds this (then plain)
REFINE_STEPS = 1              # iterative refinement steps of every LU solve


def check_omega(omega) -> np.ndarray:
    """omega as a 1-D float array; ValueError unless every value is finite
    and > 0 (the public API rejects omega <= 0)."""
    w = np.atleast_1d(np.asarray(omega, dtype=float))
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError('omega must be a nonempty 1-D array of finite values > 0 [rad/s]')
    return w


# ------------------------------------------------------------------ response

@dataclass
class Response:
    """``K[omega, detector, mode]`` with its axes, units and solve record."""
    omega: np.ndarray
    K: np.ndarray
    detectors: list
    modes: list
    backward_error: np.ndarray
    method: dict
    units: dict
    axes: tuple = ('omega', 'detector', 'mode')
    convention: str = CONVENTION
    extra: dict = field(default_factory=dict)

    def to_mpact_layout(self) -> dict:
        return to_mpact_layout(self)

    def record(self) -> dict:
        """JSON-ready summary (without the K array; per-omega solve records as
        lists, |sigma| for the complex sigma)."""
        ex = self.extra
        per = {'backward_error': self.backward_error.tolist()}
        if 'sigma' in ex:
            per['abs_sigma'] = np.abs(ex['sigma']).tolist()
        for key in ('deflated', 'fallback'):
            if key in ex:
                per[key] = [bool(v) for v in ex[key]]
        if 'plain_lu_defect_error' in ex:
            per['plain_lu_defect_error'] = np.asarray(ex['plain_lu_defect_error']).tolist()
        return {'axes': list(self.axes), 'convention': self.convention,
                'omega': {'n': int(self.omega.size), 'min': float(self.omega.min()),
                          'max': float(self.omega.max()), 'unit': 'rad/s'},
                'detectors': list(self.detectors), 'modes': list(self.modes),
                'units': self.units, 'method': self.method,
                'backward_error_max': float(self.backward_error.max()),
                'mode_info': ex.get('mode_info'), 'detector_info': ex.get('detector_info'),
                'per_omega': per}


def to_mpact_layout(resp: Response) -> dict:
    """``[omega, j, r]`` (``mpact.noise_kernel``): j = mode (perturbation),
    r = detector (response); an explicit transpose of ``K[omega, detector,
    mode]``, with the axis names carried along."""
    return {'kernel': np.ascontiguousarray(resp.K.transpose(0, 2, 1)), 'omega': resp.omega,
            'axes': ('omega', 'j', 'r'), 'axis_meaning': {'j': 'mode', 'r': 'detector'},
            'j': list(resp.modes), 'r': list(resp.detectors), 'convention': resp.convention,
            'units': dict(resp.units)}


# -------------------------------------------------------------------- solver

def _abs_matvec(a, x):
    """|A| |x| for dense or sparse A (x vector or matrix)."""
    if isinstance(a, np.ndarray):
        return np.abs(a) @ np.abs(x)
    return abs(a) @ np.abs(x)


def backward_error(a, x, b) -> float:
    """Componentwise (Oettli-Prager) backward error of A x = b over all
    columns: max_i |b - A x|_i / (|A||x| + |b|)_i (0/0 counts as 0,
    a row whose residual or scale is NaN never does); inf for a
    non-finite entry of x, which a sparse A with an empty column would not see."""
    if not np.isfinite(x).all():
        return float('inf')
    r = b - a @ x
    den = _abs_matvec(a, x) + np.abs(b)
    num = np.abs(r)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                     np.where((num == 0) & (den <= 0), 0.0, np.inf))
    return float(np.max(q)) if q.size else 0.0


def criticality_defect(op) -> float:
    """|psi^T (I - K0) x0| + eps psi^T |I - K0| x0 (psi^T x0 = 1): the
    distance of the stored I - K0 from exact singularity along the Perron
    mode (first-order vector errors cancel in psi^T A0 x0, evaluated in
    extended precision), plus the rounding a backward-stable LU may add to
    it. A plain LU carries it into the response amplified by
    1/|sigma(s)|."""
    a0 = op.A0()
    eps = np.finfo(float).eps
    xl = op.x0.astype(np.longdouble)
    pl = op.psi.astype(np.longdouble)
    if isinstance(a0, np.ndarray):
        ax = a0.astype(np.longdouble) @ xl
    else:
        c = a0.tocoo()
        ax = np.zeros(op.n_states, dtype=np.longdouble)
        np.add.at(ax, c.row, c.data.astype(np.longdouble) * xl[c.col])
    v = float(abs(pl @ ax))
    return v + eps * float(op.psi @ (abs(a0) @ op.x0))


class _LU:
    """One LU of a dense or sparse square matrix; solve(b, adjoint)."""

    def __init__(self, a):
        if isinstance(a, np.ndarray):
            import scipy.linalg
            self.kind = 'dense'
            self.lu = scipy.linalg.lu_factor(a, check_finite=True)
        else:
            from scipy.sparse.linalg import splu
            self.kind = 'sparse'
            self.lu = splu(a.tocsc())

    def solve(self, b, adjoint=False):
        if self.kind == 'dense':
            import scipy.linalg
            return scipy.linalg.lu_solve(self.lu, b, trans=2 if adjoint else 0)
        return self.lu.solve(np.asarray(b, dtype=complex), trans='H' if adjoint else 'N')


def _replace_column(a, p, col):
    """A copy of A with column p replaced by col (dense or sparse)."""
    if isinstance(a, np.ndarray):
        b = a.copy()
        b[:, p] = col
        return b
    from scipy import sparse
    b = a.tocsc(copy=True)
    b.data[b.indptr[p]:b.indptr[p + 1]] = 0.0
    n = b.shape[0]
    nz = np.flatnonzero(col)
    add = sparse.csc_matrix((col[nz], (nz, np.full(nz.size, p))), shape=(n, n))
    b = (b + add).tocsc()
    b.eliminate_zeros()
    return b


def _refined(lu, bmat, b, adjoint):
    """lu-solve of bmat x = b (bmat^H x = b with adjoint) plus REFINE_STEPS
    steps of iterative refinement in working precision (scipy's splu leaves
    componentwise backward errors up to 5e-7 in tiny components of the real
    R1 family operator; one step brings them to ~1e-15)."""
    x = lu.solve(b, adjoint=adjoint)
    for _ in range(REFINE_STEPS):
        ax = (bmat.T @ x.conj()).conj() if adjoint else bmat @ x
        x = x + lu.solve(b - ax, adjoint=adjoint)
    return x


def _uncoupled(a, rh) -> np.ndarray:
    """Per column of rh, the states whose value in the solution of
    ``A^H y = rh`` is exactly 0: rh is 0 there, and their rows of A^H have
    nonzero entries only at such states (the largest such set). Boolean,
    shape of rh; from the nonzero pattern alone, no size of y enters.

    On such a set Z the equations read ``A_ZZ^H y_Z = 0``, and A_ZZ is regular
    because A is block triangular and regular, so y_Z = 0. The deflated system
    (column p of A replaced, an entry of the right-hand side at p) has the
    same solution, also with p in Z: with ``(I - K0) x0 = 0`` its row p is the
    sum of the rows of ``A^H y = rh`` with the weights x0, over conj(sigma),
    and x0_p > 0.

    The other states are those reached from the nonzeros of rh along the
    entries of A (from row j to column i where A_ji is not 0); each row is
    read once per column of rh."""
    if isinstance(a, np.ndarray):
        nonzero = a != 0

        def reached(rows):
            return np.flatnonzero(nonzero[rows].any(axis=0))
    else:
        pattern = a.tocsr(copy=True)
        pattern.eliminate_zeros()

        def reached(rows):
            return np.unique(pattern[rows].indices)
    coupled = rh != 0
    for c in range(rh.shape[1]):
        new = np.flatnonzero(coupled[:, c])
        while new.size:
            i = reached(new)
            new = i[~coupled[i, c]]
            coupled[new, c] = True
    return ~coupled


def _solve_one(a, bmat, q, r, direct, x0, p, sigma, deflated, adjoint):
    """One factorization of bmat (a itself, or a with column p replaced) and
    the K block, with the componentwise backward error against a. An adjoint
    solve above DEFLATE_BE_MAX is judged again with its uncoupled states
    (:func:`_uncoupled`) at their exact value 0; a non-finite y is not."""
    lu = _LU(bmat)
    if not adjoint:
        u = _refined(lu, bmat, q, False)
        if deflated:
            alpha = u[p] / sigma
            u[p] = 0.0
            u = u + x0[:, None] * alpha[None, :]
        return r @ u + direct, backward_error(a, u, q), lu.kind
    rh = r.conj().T.copy()
    if deflated:
        rh[p] = np.conj(1.0 / sigma) * (x0 @ r.conj().T)
    y = _refined(lu, bmat, rh, True)
    be = backward_error(a.conj().T, y, r.conj().T)
    if be > DEFLATE_BE_MAX and np.isfinite(y).all():
        zero = _uncoupled(a, r.conj().T)
        if zero.any():
            y[zero] = 0.0
            be = backward_error(a.conj().T, y, r.conj().T)
    return y.conj().T @ q + direct, be, lu.kind


def solve(op, omega, modes=None, detectors=None, *, adjoint=None, deflate=None) -> Response:
    """``K[omega, detector, mode]`` of a :class:`~msrnoise.tfm.operator.TFMOperator`.

    omega: rad/s, every value finite and > 0. modes: default
    ``[SourceMode()]`` (:mod:`msrnoise.tfm.modes`). detectors: default
    births and production (absolute, production at the fission instant;
    :mod:`msrnoise.tfm.detectors`). Every
    mode and detector is checked on op before the first factorization
    (refusals raise TFMDataError). adjoint: None = automatic (adjoint when
    detectors are fewer than modes). deflate: None = automatic per omega
    (critical normalization only): deflated where the plain-LU defect error
    estimate defect/|sigma| exceeds DEFLATE_ERR, unless the deflated
    solve's backward error exceeds both DEFLATE_BE_MAX and that estimate
    (then the plain LU is used at that omega and the fallback recorded);
    True / False = deflated / plain at every omega; True is refused
    (TFMDataError) unless ``op.normalization == 'critical'``.

    Record (``extra``): ``sigma`` = psi^T dA(s) x0, ``deflated`` and
    ``fallback`` per omega, and ``plain_lu_defect_error`` = the plain-LU
    defect error estimate defect/|sigma| where the plain LU ran and 0 where
    the deflated form ran (the estimate is not recorded there; 0 everywhere
    off critical normalization)."""
    w = check_omega(omega)
    if deflate is not None and bool(deflate) and op.normalization != 'critical':
        raise TFMDataError(f"deflate=True needs normalization='critical'; this operator has "
                           f"normalization={op.normalization!r} (I - K0 is regular, no null "
                           "vector to impose): pass deflate=None or False")
    modes = list(modes) if modes is not None else [SourceMode()]
    detectors = list(detectors) if detectors is not None else \
        [Detector('births'), Detector('production')]
    if not modes or not detectors:
        raise ValueError('need at least one mode and one detector')
    for obj in modes + detectors:
        chk = getattr(obj, 'check', None)
        if chk is not None:
            chk(op)
    for d in detectors:
        if getattr(d, 'normalize', None) == 'own':
            d.scale(op)                    # steady value once, before the omega loop
    nd, nm, n = len(detectors), len(modes), op.n_states
    use_adj = (nd < nm) if adjoint is None else bool(adjoint)
    critical = op.normalization == 'critical'
    defect = criticality_defect(op) if critical else 0.0
    p = int(np.argmax(op.x0))
    out = np.empty((w.size, nd, nm), dtype=complex)
    be = np.empty(w.size)
    sig = np.empty(w.size, dtype=complex)
    e_plain = np.zeros(w.size)
    deflated = np.zeros(w.size, dtype=bool)
    fallback = np.zeros(w.size, dtype=bool)
    lu_kind = None
    for wi, om in enumerate(w):
        s = 1j * float(om)
        a = op.I_minus_K(s)
        q = np.column_stack([m.vector(op, s) for m in modes])
        r = np.vstack([d.row(op, s) for d in detectors])
        direct = np.array([[m.direct(op, s, d) for m in modes] for d in detectors],
                          dtype=complex)
        dax = op.dA_times(s, op.x0)
        sigma = complex(op.psi @ dax)
        sig[wi] = sigma
        e_plain[wi] = defect / abs(sigma) if (critical and sigma != 0) else \
            (np.inf if critical else 0.0)
        defl = (critical and e_plain[wi] > DEFLATE_ERR) if deflate is None else bool(deflate)
        if defl:
            if sigma == 0:
                raise TFMDataError(f'psi^T dA(s) x0 vanishes at omega = {om}')
            kw, bw, lu_kind = _solve_one(a, _replace_column(a, p, dax / sigma), q, r, direct,
                                         op.x0, p, sigma, True, use_adj)
            if deflate is None and bw > DEFLATE_BE_MAX and e_plain[wi] < bw:
                # the plain LU's defect error estimate is the smaller one here
                kp, bp, lu_kind = _solve_one(a, a, q, r, direct, op.x0, p, sigma, False, use_adj)
                fallback[wi] = True
                kw, bw, defl = kp, bp, False
        else:
            kw, bw, lu_kind = _solve_one(a, a, q, r, direct, op.x0, p, sigma, False, use_adj)
        out[wi], be[wi], deflated[wi] = kw, bw, defl
    units = {'K': 'detector unit per mode unit',
             'modes': {m.name: m.unit for m in modes},
             'detectors': {d.name: d.unit for d in detectors}}
    plain_err = np.where(deflated, 0.0, e_plain)
    method = {'solve': 'adjoint' if use_adj else 'forward', 'lu': lu_kind,
              'deflation': ('automatic: critical column replacement (p = argmax x0) where '
                            f'defect/|sigma| > {DEFLATE_ERR:g}; plain LU where the deflated '
                            f'backward error exceeds {DEFLATE_BE_MAX:g} and defect/|sigma|'
                            if deflate is None
                            else ('forced at every omega' if deflate else 'off')),
              'n_deflated': int(deflated.sum()), 'n_fallback_plain': int(fallback.sum()),
              'n_states': n, 'pivot_state': p,
              'flagged_modes': [m.name for m in modes if getattr(m, 'flagged', False)],
              'criticality_defect': defect if critical else None,
              'plain_lu_defect_error_max': float(plain_err.max()) if critical else None,
              'backward_error': 'componentwise (Oettli-Prager) against the assembled I - K(s), '
                                'max over the right-hand sides, per omega'}
    return Response(w, out, [d.name for d in detectors], [m.name for m in modes], be, method,
                    units, extra={'mode_info': [m.describe() for m in modes],
                                  'detector_info': [d.describe() for d in detectors],
                                  'sigma': sig, 'deflated': deflated, 'fallback': fallback,
                                  'plain_lu_defect_error': plain_err})


# ------------------------------------------------------- fallback sensitivity

def k_change(k_ref, k_new) -> dict:
    """How much K(omega) changes, relative, with abs-max denominators:
    ``max_rel``: per omega max|dK| / max|K_ref| over detectors and modes, then
    the max over the grid (the headline value); ``max_rel_grid_absmax``:
    max|dK| / max|K_ref| over the whole grid; per (detector, mode) the
    pointwise max |dK|/|K_ref| over omega."""
    k_ref = np.asarray(k_ref)
    d = np.abs(np.asarray(k_new) - k_ref)
    den = np.abs(k_ref).max(axis=(1, 2))
    per_w = d.max(axis=(1, 2)) / den
    i = int(np.argmax(per_w))
    with np.errstate(divide='ignore', invalid='ignore'):
        point = d / np.abs(k_ref)
    return {'max_rel': float(per_w[i]), 'argmax_omega_index': i,
            'max_rel_grid_absmax': float(d.max() / np.abs(k_ref).max()),
            'pointwise_max_rel': point.max(axis=0)}


def fallback_sensitivity(binding, omega=None, *, grouping='pooled', delayed_kernel='element',
                         policy='binned_moment', modes=None, detectors=None,
                         allow_typeblind=False, select=None) -> dict:
    """How much K(omega) of each bound replica changes when the
    ``two_moment`` kernel of the elements without a fixed-source tally
    (eigenvalue moments) is swapped for ``exponential`` (eigenvalue
    moments): policies ``f'{policy}>two_moment'`` (reference) and
    ``f'{policy}>exponential'``, default source mode, births and production
    detectors, over the reporting grid (:data:`REPORTING_OMEGA`). Returns the
    values recorded by :func:`record_fallback_sensitivity`. select (for runs split in
    replica chunks): indices of the bound replicas to evaluate (default all)."""
    from .operator import build_operator
    from .uncertainty import _worse, _worst_of
    w = REPORTING_OMEGA if omega is None else check_omega(omega)
    mesh = binding.record.subject.get('mesh', 'A')
    ref_policy, alt_policy = f'{policy}>two_moment', f'{policy}>exponential'
    per, worst = {}, 0.0
    for j, ds in enumerate(binding.replicas):
        if select is not None and j not in select:
            continue
        kw = dict(grouping=grouping, delayed_kernel=delayed_kernel, binding=binding,
                  allow_typeblind=allow_typeblind)
        op_ref = build_operator(ds, mesh, kernel_policy=ref_policy, **kw)
        op_alt = build_operator(ds, mesh, kernel_policy=alt_policy, **kw)
        r_ref = solve(op_ref, w, modes, detectors)
        r_alt = solve(op_alt, w, modes, detectors)
        ch = k_change(r_ref.K, r_alt.K)
        fs = op_ref.form_shares()
        fb_ref = fs['share'].get('two_moment', 0.0)
        per[ds.label] = {
            'max_rel': ch['max_rel'], 'omega_at_max_rad_s': float(w[ch['argmax_omega_index']]),
            'max_rel_grid_absmax': ch['max_rel_grid_absmax'],
            'pointwise_max_rel': {f'{dn}/{mn}': float(ch['pointwise_max_rel'][a, b])
                                  for a, dn in enumerate(r_ref.detectors)
                                  for b, mn in enumerate(r_ref.modes)},
            'fallback_production_share': fb_ref,
            'no_kernel_share_binding': binding.no_kernel_share.get(ds.label),
            'form_shares': fs['share'], 'n_states': op_ref.n_states,
            'backward_error_max': _worst_of([r_ref.backward_error.max(),
                                             r_alt.backward_error.max()])}
        worst = _worse(worst, ch['max_rel'])
    return {'policy': 'two_moment kernel from the eigenvalue moments; never a constant '
                      'default',
            'kernel_policy': ref_policy, 'swapped_policy': alt_policy,
            'k_omega_sensitivity_to_exponential': worst,
            'definition': 'K(omega) of the default source mode on the births and production '
                          'detectors; per omega max|K_alt - K_ref| / max|K_ref| over detectors '
                          'and modes (abs-max denominator), max over the grid and the replicas',
            'omega_grid': {'min': float(w.min()), 'max': float(w.max()), 'n': int(w.size),
                           'unit': 'rad/s'},
            'grouping': grouping, 'delayed_kernel': delayed_kernel, 'per_replica': per}


def record_fallback_sensitivity(binding, omega=None, **kw) -> dict:
    """Measure :func:`fallback_sensitivity` and record it in the binding
    record (replacing the ``no_kernel_fallback`` entry of the export checks, status
    'info'). Returns the recorded values."""
    vals = fallback_sensitivity(binding, omega, **kw)
    binding.record.info('no_kernel_fallback', vals,
                        'measured: K(omega) change when the two_moment fallback of elements '
                        'without a fixed-source tally is swapped for exponential')
    return vals
