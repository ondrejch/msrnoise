"""Verification primitives of the TFM-C TRIGA cases (TFM-C P5): the V6
identity gates and the rules of the reported diagnostics.

V6 identity gates (card TASK-20261002-02, P5; :mod:`msrnoise.workflows.
run_tfm` evaluates them per replica and operator, exit 1 on failure):

* **Parameters and k against the TFM-B record** (:func:`parameter_identity`):
  the P3-convention beta_f, beta and Lambda_TFM of an operator
  (:meth:`~msrnoise.tfm.operator.TFMOperator.p3_parameters`: beta over the
  operator's active columns, Lambda from the moment rows summed over all
  births, status-3 included) and its Perron root k and ``k/sum M - 1``,
  against the replica's ``resolved[mesh][grouping]`` entry of a verified
  ``gates_v2`` record's ``analysis/analysis.json``
  (:func:`gate_record_analysis`, sha256-checked against the record).
* **Low-frequency residue, split by part** (:func:`complex_step_residue`).
  The analytic residue ``psi^T K1 x0`` (``K1 = -dK/ds(0)`` assembled from the
  kernels' declared ``-F'(0)``, ``psi^T x0 = 1``) has two parts, the flight
  part ``Lambda_c^op`` and the delay part ``sum_f beta_f^op/lambda_f``. Each
  part is cross-checked by its own complex step at ``s = i h`` at operator
  level (never fitted from a response grid): the flight part from
  ``K_F(s) = (1/k_norm) sum_i G_i o F_i(s)`` (``H_i = 1``) and the delay part
  from ``K_H(s) = (1/k_norm) sum_f G_f H_f(s)`` (``F = 1``); ``-dK/ds(0)`` is
  their sum because both factors are 1 at s = 0. Taking the flight part as
  the complex-step total minus the analytic delay part would carry the delay
  factor's truncation ``(h/lambda_f)^2`` (-1.8e-13 of the residue at h =
  1e-8 rad/s, i.e. -2.6e-10 of the flight part on TRIGA: verifier note O2),
  so the parts are evaluated separately. The delay part's own truncation is
  recorded, and the analytically corrected value
  (``-Im H_f(i h)/h = lambda_f/(lambda_f^2 + h^2)``) beside it.
* **Lambda conventions** (:func:`is_eigenvalue_policy`): with
  eigenvalue-moment kernels ``Lambda_c^op = k Lambda_TFM`` up to the
  status-3 columns and the P3-row/element-moment mismatch
  (``TFMOperator.parameters()['difference']``).
* **Kernel check** (:func:`fixed_source_moments`,
  :func:`kernel_check_operator`): the ``two_moment`` operator built from the
  fixed-source run's own moments (type-blind on the elements the run
  tallies, as the binned kernels; the eigenvalue moments and the operator's
  shape source elsewhere), against the ``binned_moment`` operator.
* **TFM against PK and numerics** (:func:`relative_error`,
  :func:`additivity`): pointwise ``|K - ref|/|ref|`` (abs denominators;
  the abs-max form recorded beside it) and the regional-mode additivity.

Reported (not gated): the OD-3 claim rule (:func:`claim_band`): a K(omega)
value is claimed only where the spread between two kernels (mesh A
``binned_moment`` and R1 ``two_moment``) is below a gain and a phase bound
for every observable.

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .layout import TFMDataError

COMPLEX_STEP_H = 1e-8          # [rad/s] the card's complex step for the V6 residue
EIGEN_FORMS = ('two_moment', 'gamma', 'exponential')
GAIN_DEFINITION = 'gain spread | |K_a/K_b| - 1 | (relative magnitude difference)'
PHASE_DEFINITION = 'phase spread |angle(K_a/K_b)| [rad] (the phase of the ratio)'


# ------------------------------------------------------------------ residue

def complex_step_residue(op, h: float = COMPLEX_STEP_H) -> dict:
    """The low-frequency residue of ``op`` analytically and by a split
    complex step (module docstring): ``analytic`` (``psi_K1_x0_s`` from the
    assembled K1 of the declared kernel means, and its ``flight_part_s`` /
    ``delay_part_s``, :meth:`TFMOperator.residue`), ``complex_step``
    (``flight_part_s = -Im psi^T K_F(i h) x0 / h``, ``delay_part_s = -Im
    psi^T K_H(i h) x0 / h``, their sum ``total_s`` -- the sum of the split
    parts, kept under that name -- and ``assembled_total_s = -Im psi^T
    K_hat(i h) x0 / h`` of the assembled K_hat, :meth:`TFMOperator.K`: the
    card's complex-step evaluation of the assembled operator; at the card's
    h the two agree to rounding, at large h they differ by the cross terms of
    the products H_f F_f), the relative differences per part and of both
    totals against ``psi^T K1 x0``, the identity ``psi^T K1 x0 = flight +
    delay`` of the analytic values, the delay part's truncation estimate and
    its analytically corrected complex-step value, and the O2 diagnostic
    (a total minus the analytic delay part, against the flight part: from the
    sum of the parts, and from the assembled total). The gates use the split
    parts only."""
    h = float(h)
    if not (np.isfinite(h) and h > 0):
        raise ValueError('the complex step h must be finite and > 0')
    s = 1j * h
    x0, psi = op.x0, op.psi
    hs = op.H(s)
    flight = 0.0 + 0.0j
    delay = 0.0 + 0.0j
    delay_corr = 0.0
    trunc = 0.0
    for b in op.blocks:
        if not b.vals.size:
            continue
        w = b.vals * x0[b.cols] * psi[b.rows]            # >= 0 (Perron vectors)
        f = b.kernel.F(s)[b.kidx]
        flight += np.sum(w * f)
        if b.i > 0:
            lam = float(op.lam[b.i - 1])
            ws = float(np.sum(w))
            delay += ws * hs[b.i]
            # -Im H_f(i h)/h = lambda/(lambda^2 + h^2): corrected to 1/lambda exactly
            delay_corr += ws * (-hs[b.i].imag / h) * (1.0 + (h / lam) ** 2)
            trunc += ws / lam * (h / lam) ** 2
    kn = op.k_norm
    k_hat = op.K(s)                                   # assembled K_hat(i h) / k_norm
    assembled = float(-np.imag(op.psi @ (k_hat @ op.x0)) / h)
    del k_hat
    flight_cs = -flight.imag / h / kn
    delay_cs = -delay.imag / h / kn
    delay_corr /= kn
    trunc /= kn
    res = op.residue()
    an_total = res['psi_K1_x0_s']
    an_f, an_d = res['flight_part_s'], res['delay_part_s']

    def rel(a, b):
        return float(a / b - 1.0) if b != 0 else (0.0 if a == 0 else float('inf'))
    return {
        'h_rad_s': h,
        'analytic': {'psi_K1_x0_s': an_total, 'flight_part_s': an_f, 'delay_part_s': an_d,
                     'definition': 'psi^T K1 x0, K1 = -dK/ds(0) assembled from the kernels\' '
                                   'declared -F\'(0) (TFMOperator.K1); flight part Lambda_c^op, '
                                   'delay part sum_f beta_f^op/lambda_f (k/k_norm)'},
        'complex_step': {'flight_part_s': flight_cs, 'delay_part_s': delay_cs,
                         'total_s': flight_cs + delay_cs, 'assembled_total_s': assembled,
                         'definition': 'flight: -Im psi^T K_F(i h) x0/h, K_F = (1/k_norm) sum_i '
                                       'G_i o F_i (H = 1); delay: -Im psi^T K_H(i h) x0/h, K_H = '
                                       '(1/k_norm) sum_f G_f H_f (F = 1); split by part '
                                       '(verifier note O2); total_s = flight + delay (the sum '
                                       'of the split parts); assembled_total_s = -Im psi^T '
                                       'K_hat(i h) x0/h of the assembled K_hat (TFMOperator.K, '
                                       'products H_i F_i)'},
        'flight_rel': rel(flight_cs, an_f), 'delay_rel': rel(delay_cs, an_d),
        'total_rel': rel(flight_cs + delay_cs, an_total),
        'analytic_identity_rel': rel(an_f + an_d, an_total),
        'delay_truncation_rel_estimate': float(-trunc / an_d) if an_d else 0.0,
        'delay_corrected_rel': rel(delay_corr, an_d),
        'o2_flight_from_total_minus_analytic_delay_rel': rel(
            -(flight + delay).imag / h / kn - an_d, an_f),
        'assembled_total_rel': rel(assembled, an_total),
        'assembled_minus_sum_of_parts_rel': (float((assembled - (flight_cs + delay_cs))
                                                   / an_total) if an_total else 0.0),
        'o2_flight_from_assembled_total_minus_analytic_delay_rel': rel(assembled - an_d, an_f),
    }


# -------------------------------------------------------- TFM-B gate record

def gate_record_analysis(gate_record) -> dict:
    """The verified gate record's ``analysis/analysis.json``, re-checked
    against the record's manifest (its ``results`` sha256; the manifest
    sha256 is the record's pin)."""
    from .compare import _gate_analysis
    return _gate_analysis(gate_record)


IDENTITY_ANALYSIS_ROLE = ('identity reference only: no gate is judged from it and it links '
                          'no build')


def identity_analysis(path, sha256: str) -> dict:
    """TASK-20261121-03 P5t (owner OQ-54): the pinned ``tools/tfm_b_p3.py analyze``
    ``analysis.json`` of ``verification.identity.analysis``, hashed again at run time
    (TFMDataError when its sha256 is not the pin; its kind, phase and replicas list are
    checked at load, :func:`msrnoise.config.load_tfm_case`)."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise TFMDataError(f'identity analysis {p}: cannot read: {exc}') from exc
    got = hashlib.sha256(data).hexdigest()
    if got != str(sha256).lower():
        raise TFMDataError(f'identity analysis {p}: sha256 {got} is not the pinned {sha256} '
                           '(changed since the case was loaded)')
    return json.loads(data)


def check_analysis_replicas(analysis: dict, datasets) -> None:
    """TASK-20261121-03 P5t: every case replica is in the identity analysis exactly once
    (by its export manifest sha256) and the analysis lists no other replica
    (TFMDataError otherwise)."""
    listed = [r.get('export_manifest_sha256') for r in analysis.get('replicas') or []]
    case = [ds.manifest_sha256 for ds in datasets]
    bad = {ds.label: listed.count(ds.manifest_sha256) for ds in datasets
           if listed.count(ds.manifest_sha256) != 1}
    if bad:
        raise TFMDataError(f'identity analysis: case replicas found other than once (replica: '
                           f'count) {bad}')
    extra = [s for s in listed if s not in case]
    if extra:
        raise TFMDataError(f'identity analysis: {len(extra)} replicas not in the case '
                           f'(export manifest sha256 {extra})')


def record_replica(analysis: dict, ds) -> dict:
    """The replica entry of a TFM-B gate record analysis matching the
    dataset by its export manifest sha256 (exactly one)."""
    hit = [r for r in analysis.get('replicas') or []
           if r.get('export_manifest_sha256') == ds.manifest_sha256]
    if len(hit) != 1:
        raise TFMDataError(f'gate record analysis: replica {ds.label} (manifest '
                           f'{ds.manifest_sha256}) found {len(hit)} times, expected once')
    return hit[0]


def parameter_identity(op, resolved: dict) -> dict:
    """The operator's P3-convention parameters and Perron root against a
    TFM-B record entry ``resolved[mesh][grouping]`` (keys ``beta_by_family``,
    ``beta``, ``lambda_s``, ``k``, ``k_over_sum_production_minus_1``):
    relative differences of beta_f (max over families), beta and
    Lambda_TFM, the relative difference of k, and the absolute difference of
    ``k/sum M - 1``."""
    p3 = op.p3_parameters()
    bf = np.asarray(p3['beta_by_family'], dtype=float)
    rb = np.asarray(resolved['beta_by_family'], dtype=float)
    if bf.shape != rb.shape:
        raise TFMDataError(f'record has {rb.size} families, the operator {bf.size}')
    if p3['Lambda_TFM_s'] is None:
        raise TFMDataError('the operator has no P3 moment rows (Lambda_TFM undefined)')
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_f = np.abs(np.where(rb != 0, bf / np.where(rb != 0, rb, 1.0) - 1.0,
                                np.where(bf == 0, 0.0, np.inf)))
    return {'beta_by_family_rel_max': float(rel_f.max()),
            'beta_by_family_rel': rel_f.tolist(),
            'beta_rel': float(abs(p3['beta'] / float(resolved['beta']) - 1.0)),
            'Lambda_TFM_rel': float(abs(p3['Lambda_TFM_s'] / float(resolved['lambda_s']) - 1.0)),
            'k_rel': float(abs(op.k / float(resolved['k']) - 1.0)),
            'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1,
            'k_over_sum_M_minus_1_recorded': float(resolved['k_over_sum_production_minus_1']),
            'k_over_sum_M_minus_1_abs_diff': float(abs(
                op.k_over_sum_M_minus_1 - float(resolved['k_over_sum_production_minus_1']))),
            'values': {'beta_by_family': bf.tolist(), 'beta': p3['beta'],
                       'Lambda_TFM_s': p3['Lambda_TFM_s'], 'k': op.k},
            'recorded': {'beta_by_family': rb.tolist(), 'beta': float(resolved['beta']),
                         'Lambda_TFM_s': float(resolved['lambda_s']),
                         'k': float(resolved['k'])}}


def is_eigenvalue_policy(op) -> bool:
    """True when every form of the operator's kernel policy is an
    eigenvalue-moment form (two_moment, gamma, exponential) and the delayed
    production carries the element kernel."""
    forms = op.kernel_policy.split('>')
    return all(f in EIGEN_FORMS for f in forms) and op.delayed_kernel == 'element'


# ----------------------------------------------------------- kernel check

def fixed_source_moments(moments, fixed_source: dict):
    """A :class:`~msrnoise.tfm.operator.MomentSet` whose elements tallied by
    the fixed-source run (the binned kernels' elements: histogram mass and
    positive M0, M1) carry that run's own total moments M0..M2 for every
    production type (type-blind, as the binned kernels), and ``moments``
    elsewhere. Directly tallied there (kappa 1). Returns (MomentSet, mask
    (n, n) of the substituted elements)."""
    from .operator import MomentSet
    fa = np.asarray(fixed_source['a'], dtype=float)
    fm = np.asarray(fixed_source['m'], dtype=float)
    n = moments.prompt.shape[1]
    if fm.shape != (3, n, n) or fa.shape[:2] != (n, n):
        raise TFMDataError(f'fixed-source kernel shape {fa.shape} / {fm.shape} does not match '
                           f'the {n}-bin mesh')
    ok = (fa.sum(axis=2) > 0) & (fm[0] > 0) & (fm[1] > 0)
    if fixed_source.get('support_mask') is not None:     # TASK-20261121-03: support common
        ok = ok & np.asarray(fixed_source['support_mask'], dtype=bool)
    prompt = np.where(ok[None], fm, moments.prompt)
    d = moments.delayed
    delayed = np.where(ok[None, :, :, None], fm[..., None], d) if d.ndim == 4 \
        else np.where(ok[None], fm, d)
    total = None if moments.total is None else np.where(ok[None], fm, moments.total)
    kappa = None if moments.delayed_kappa is None else np.where(ok, 1.0, moments.delayed_kappa)
    out = MomentSet(prompt, delayed, total, moments.delayed_origin, kappa,
                    label=f'fixed_source_moments({moments.label})')
    return out, ok


def _born_fixed_source(moments, fixed_source: dict, types):
    """A copy of ``moments`` whose prompt-born slice (born ``types``) takes the
    fixed-source run's total moments on its tallied elements (resolved born kernels);
    returns (MomentSet, mask)."""
    from dataclasses import replace
    fa = np.asarray(fixed_source['a'], dtype=float)
    fm = np.asarray(fixed_source['m'], dtype=float)
    n = moments.prompt.shape[1]
    if fm.shape != (3, n, n) or fa.shape[:2] != (n, n):
        raise TFMDataError(f'fixed-source kernel shape {fa.shape} / {fm.shape} does not match '
                           f'the {n}-bin mesh')
    ok = (fa.sum(axis=2) > 0) & (fm[0] > 0) & (fm[1] > 0)
    sup = fixed_source.get('support_mask')
    if sup is not None:
        ok = ok & np.asarray(sup, dtype=bool)
    out = replace(moments, born_fixed_source={'ok': ok, 'm': fm, 'types': list(types)},
                  label=f'fixed_source_prompt_slice({moments.label})')
    return out, ok


def kernel_check_operator(ds, mesh: str, binding, *, grouping: str = 'pooled',
                          normalization: str = 'critical', delayed_kernel: str = 'element',
                          shape_moments=None, allow_typeblind: bool = False,
                          absorption_kernel: str = 'two_moment',
                          born_kernels: str = 'independent'):
    """The mesh-A kernel-check operator of one bound replica: kernel policy
    ``two_moment`` on :func:`fixed_source_moments` (the fixed-source run's
    own moments on its tallied elements, the replica's eigenvalue moments
    elsewhere). ``shape_moments``: the shape source of the operator it is
    compared with (pooled shapes); the fixed-source elements then still
    take their shapes from the fixed-source moments (own), the others from
    ``shape_moments``. Returns (operator, record).

    Against a ``binned_moment`` primary on the same fixed-source file, an
    unclipped element agrees with this reference through the mean by
    construction (its tilt sets the declared mean to M1/M0; F(0) = 1 on
    both), so the check sees the second-moment mismatch and the clipped
    elements (``Binned.info()['clipped_weight']``: histogram elements whose
    mean was not reached), not a wrong first moment.

    born_kernels 'resolved' (TASK-20261121-03 P1c; the fixed source is prompt-born only):
    the fixed-source moments replace the prompt-born group's slice on the fixed-source
    elements (``MomentSet.born_fixed_source``); the type-level moments and the other
    groups' slices stay the eigenvalue ones, as in the operator checked."""
    from .operator import (DATA_INPUTS, TFMOperator, born_input_kw, born_inputs, groupings,
                           operator_inputs)
    bk_in = born_inputs(born_kernels, grouping)
    inp = operator_inputs(ds, mesh, binding=binding, allow_typeblind=allow_typeblind,
                          **born_input_kw(bk_in))
    fs = inp['fixed_source']
    if fs is None:
        raise TFMDataError('the kernel check needs the fixed-source binding on this mesh')
    kw = {}
    prompt_only = fs.get('born') == 'prompt'
    if bk_in == 'resolved' or prompt_only:
        # resolved, or a prompt-only kernel under independent kernels (then every slice is
        # the type-level moments, born_slices 'total'): the fixed-source moments enter the
        # prompt-born group only
        types = groupings(inp['lam'].size)[grouping][0]
        moms, ok = _born_fixed_source(inp['moments'], fs, types)
        shapes = None if shape_moments is None else \
            _born_fixed_source(shape_moments, fs, types)[0]
        kw['born_kernels'] = 'resolved'
        if bk_in != 'resolved':
            kw['born_slices'] = 'total'
    else:
        moms, ok = fixed_source_moments(inp['moments'], fs)
        shapes = None if shape_moments is None else fixed_source_moments(shape_moments, fs)[0]
    inp = dict(inp, moments=moms, fixed_source=None)
    op = TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, grouping=grouping,
                                 normalization=normalization, kernel_policy='two_moment',
                                 delayed_kernel=delayed_kernel, shape_moments=shapes,
                                 absorption_kernel=absorption_kernel, **kw)
    m0 = np.asarray(ds.load('nu_fission_mom', mesh)[0], dtype=float)
    rec = {'kernel_policy': 'two_moment', 'moments': 'fixed-source run total moments M0..M2 on '
                                                     'its tallied elements (type-blind), the '
                                                     'eigenvalue moments elsewhere',
           'shape_source': 'own (fixed-source moments) on the fixed-source elements; '
                           + ('the pooled shapes' if shape_moments is not None else 'own')
                           + ' elsewhere',
           'n_fixed_source_elements': int(ok.sum()),
           'replica_production_share_on_fixed_source_elements':
               float(m0[ok].sum() / m0.sum()) if m0.sum() > 0 else None}
    return op, rec


# ------------------------------------------------------------ comparisons

def relative_error(k, ref, omega=None, omega_max: float | None = None) -> dict:
    """Pointwise ``|K - ref| / |ref|`` (0/0 = 0, x/0 = inf) over K[omega,
    ...] and ref of the same shape, restricted to ``omega <= omega_max``
    when given: ``max_rel`` (the gate value), its location, the per-omega
    abs-max form ``max |dK| / max |ref|`` over the trailing axes (the same
    0/0 and x/0 rule) and its maximum, and the pointwise array (restricted rows)."""
    k = np.asarray(k)
    r = np.asarray(ref)
    if k.shape != r.shape:
        raise ValueError(f'K shape {k.shape} != reference shape {r.shape}')
    sel = np.ones(k.shape[0], dtype=bool)
    if omega_max is not None:
        sel = np.asarray(omega, dtype=float) <= float(omega_max)
        if not sel.any():
            raise ValueError(f'no omega <= {omega_max}')
    k, r = k[sel], r[sel]
    d = np.abs(k - r)
    a = np.abs(r)
    with np.errstate(divide='ignore', invalid='ignore'):
        point = np.where(a > 0, d / np.where(a > 0, a, 1.0),
                         np.where((d == 0) & (a <= 0), 0.0, np.inf))
    num, den = (v.reshape(v.shape[0], -1).max(axis=1) for v in (d, a))
    with np.errstate(divide='ignore', invalid='ignore'):
        absmax = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                          np.where((num == 0) & (den <= 0), 0.0, np.inf))
    idx = np.unravel_index(int(np.argmax(point)), point.shape)
    out = {'max_rel': float(point.max()), 'argmax_index': [int(i) for i in idx],
           'max_rel_absmax': float(absmax.max()), 'per_omega_rel_absmax': absmax,
           'pointwise': point, 'n_omega': int(sel.sum())}
    if omega is not None:
        w = np.asarray(omega, dtype=float)[sel]
        out['omega_at_max_rad_s'] = float(w[idx[0]])
    return out


def additivity(k, total: int, parts) -> dict:
    """Regional-mode additivity on K[omega, detector, mode]: ``|sum_p
    K[..., p] - K[..., total]|`` over ``|K[..., total]|`` pointwise (the gate
    value ``max_rel``) and per omega with the abs-max denominator over the
    detectors."""
    k = np.asarray(k)
    parts = [int(p) for p in parts]
    tot = k[:, :, int(total)]
    s = k[:, :, parts].sum(axis=2)
    return relative_error(s, tot)


def claim_band(k_a, k_b, omega, *, gain_max: float, phase_max: float, detectors, modes,
               bands=None) -> dict:
    """The OD-3 claim rule on two kernels K[omega, detector, mode] (replica
    means; e.g. mesh A ``binned_moment`` and R1 ``two_moment``): per point
    the gain spread ``| |K_a/K_b| - 1 |`` and the phase spread
    ``|angle(K_a/K_b)|`` [rad]; an omega is claimed when both are strictly
    below their bounds for every observable. Returns the per-omega mask,
    the claimed omega intervals (contiguous runs of claimed grid points),
    the per-observable and per-band maxima of both spreads, and the
    spreads arrays."""
    a = np.asarray(k_a, dtype=complex)
    b = np.asarray(k_b, dtype=complex)
    w = np.asarray(omega, dtype=float)
    if a.shape != b.shape or a.ndim != 3 or a.shape[0] != w.size:
        raise ValueError('k_a and k_b must be K[omega, detector, mode] on omega')
    if np.any(b == 0):
        raise TFMDataError('claim_band: the reference kernel is zero at some point')
    q = a / b
    gain = np.abs(np.abs(q) - 1.0)
    phase = np.abs(np.angle(q))
    ok = (gain < gain_max) & (phase < phase_max)
    claimed = ok.reshape(w.size, -1).all(axis=1)
    runs, start = [], None
    for i, c in enumerate(claimed):
        if c and start is None:
            start = i
        if (not c or i == w.size - 1) and start is not None:
            end = i if c else i - 1
            runs.append([float(w[start]), float(w[end])])
            start = None
    per_obs = {}
    for j, dn in enumerate(detectors):
        for m, mn in enumerate(modes):
            g, p = gain[:, j, m], phase[:, j, m]
            per_obs[f'{dn}/{mn}'] = {
                'gain_spread_max': float(g.max()),
                'omega_at_gain_max': float(w[int(np.argmax(g))]),
                'phase_spread_max_rad': float(p.max()),
                'omega_at_phase_max': float(w[int(np.argmax(p))]),
                'n_claimed': int(ok[:, j, m].sum())}
    band_rec = None
    if bands is not None:
        band_rec = {}
        for lab, lo, hi in bands:
            m = (w >= lo) & (w <= hi)
            band_rec[lab] = None if not m.any() else {
                'gain_spread_max': float(gain[m].max()),
                'phase_spread_max_rad': float(phase[m].max()),
                'n_points': int(m.sum()), 'n_claimed': int(claimed[m].sum()),
                'all_claimed': bool(claimed[m].all())}
    return {'rule': f'claim where {GAIN_DEFINITION} < {gain_max:g} and {PHASE_DEFINITION} < '
                    f'{phase_max:g} for every observable',
            'gain_max': float(gain_max), 'phase_max_rad': float(phase_max),
            'claimed': claimed, 'n_claimed': int(claimed.sum()), 'n_omega': int(w.size),
            'claimed_intervals_rad_s': runs, 'per_observable': per_obs, 'bands': band_rec,
            'gain_spread': gain, 'phase_spread': phase}
