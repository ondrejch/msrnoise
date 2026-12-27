"""The evaluation of an exports case for ``run_tfm``: the identity gates
and the reported diagnostics.

:class:`ExportsEvaluation` is fed every replica operator of every operator
label while it is alive (:meth:`ExportsEvaluation.on_replica`, the
``on_operator`` callback of :func:`msrnoise.tfm.replica_kernels`) and then
assembles (:meth:`ExportsEvaluation.finish`) the gates, the records and the
npz arrays. Configuration: ``verification.identity`` and ``reporting`` of
the case (``schemas/tfm_case.schema.json``, resolved by
:func:`msrnoise.config.load_tfm_case`).

Identity gates (exit 1 on failure; every value per operator label and
replica in the manifest):

``identity_parameters``  beta_f (every family), beta, and Lambda_TFM over
                         the active columns against the gate record
                         (``resolved[mesh][grouping]``), relative.
``identity_k``           k against the recorded Perron root (relative) and
                         ``k/sum M - 1`` against the recorded value
                         (absolute).
``residue_delay``,       the split complex-step residue
``residue_flight``       (:func:`msrnoise.tfm.verification.
                         complex_step_residue`): the delay part against
                         ``sum_f beta_f^op/lambda_f`` and the flight part
                         against ``Lambda_c^op`` of the kernel used.
``lambda_conventions``   ``|Lambda_c^op/(k Lambda_TFM) - 1|`` on every
                         operator with eigenvalue-moment kernels; the
                         binned_moment ratio to the eigenvalue means is
                         recorded.
``pk_tfm_own``           the primary against PK with its own parameters and
                         the matched form, pointwise, omega <= omega_max.
``kernel_check``         the binned_moment primary against two_moment from
                         the fixed-source run's own moments, per band.
``additivity``           regional modes against their total: the uniform mode
                         (the parts partition the mesh) or a regional total
                         (the parts partition its region).
``no_kernel_share``      the fixed-source binding's no-kernel share (a kernel
                         set: on the pooled support, each kernel's share
                         reported; with a cross-mesh binding, max over both).
``discrepancy_register`` (with ``require_registered``) every candidate
                         registered.

Reported (never gated): TFM against PK(tfm_own) over the whole grid and
PK(IFP), unpaired and paired, per band; regional modes against the
worth-weighted PK; beta and Lambda against IFP; systematic spreads
(kernel form, tilt against shift, grouping, shape source, eigenvalue
against fixed-source moments); the cross-mesh comparison with the claim
band; replica statistics with the pooled-vs-mean bias and the jackknife,
and the uncertainty band of the replica mean (``reporting.statistics.band``:
half-width ``k_stat se`` plus, above a set omega, the systematic term
``|pooled - mean|`` added linearly; npz ``stats_band_*``);
spatial kernels with replica bands; static products; the discrepancy
candidates and their reconciliation with the pinned register.

A fixed-source binding may be a kernel replica set
(:func:`msrnoise.tfm.validate.bind_fixed_source_set`; the point kernel is the
pooled kernel) and the cross mesh may have its own binding
(``reporting.cross_mesh.fixed_source``, used by the cross-mesh operator
only). With a kernel set on the source mesh and a binned primary, the
primary is evaluated with each kernel alone (:meth:`ExportsEvaluation.
on_replica` with ``kernel``): per-kernel identity rows and kernel checks are
reported under ``kernel_set``, and the band's statistical half-width becomes
``k_stat sqrt(se_rep^2 + se_ker^2)`` (:data:`msrnoise.tfm.uncertainty.KERNEL_TERM`); the claim band still compares
replica means.

With ``reporting.wp5`` the primary of every replica is also evaluated by
:func:`msrnoise.tfm.wp5.evaluate_replica` (the RAPID-comparable scalars, the
three RAPID-slow flavors on the wp5 modes and detectors, their identities
W1-W5 and the overflow-bin sensitivity), and the pooled-matrix primary, when
the case computes it, by :func:`msrnoise.tfm.wp5.rapid_scalars`
(:meth:`ExportsEvaluation.on_pooled`). :meth:`ExportsEvaluation.finish`
records them under ``reporting.wp5`` and the npz arrays ``wp5_*``. Reported
only: no identity gate, discrepancy candidate, register entry or claim band uses
them, their solves stay out of the ``backward_error`` gate, and a broken
identity raises TFMDataError (run_tfm exit 2). These solves use their own
mode and detector objects and derived operators, so every other array and
record is bitwise that of the run without ``reporting.wp5``.

Flowing fuel (``operator.flow``): run_tfm evaluates a
flowing exports case twice. The identity gates are computed on the
case's static operators (the same configurations without flow, by an
identity-only :class:`ExportsEvaluation`; its rows equal those of the case
without the flow keys bit for bit), and the flowing operators feed an
:class:`ExportsEvaluation` with ``flow=True``, which computes per replica
the flow checks (no parameter identity: the flowing parameters are a
model's, with no record to equal) and the reported quantities:

``flow_residue_delay``,  the split complex-step residue of the flowing
``flow_residue_flight``  operator (:func:`flow_complex_step_residue`): the
                         delay part from ``E_f(i h)`` against the analytic
                         ``psi^T (-E_f'(0)) G_f x0 / k`` (``dE_f/ds(0)`` of
                         the network), the flight part with ``E_f(0)``
                         against ``Lambda_c^op`` (verification.identity.residue
                         settings, else :data:`msrnoise.config.
                         TFM_RESIDUE_DEFAULTS`).
``flow_additivity``      the regional modes against their total, as
                         ``additivity``, on the flowing kernels (with
                         verification.identity.additivity).

Replaced delayed-born columns (``operator.delayed_columns``): run_tfm evaluates a static case with the key
twice too. The identity gates are computed on the eigen-column operators
(the same configurations without the key, an identity-only
:class:`ExportsEvaluation`, rows bitwise those of the case without it), and
the operators with replaced columns feed an :class:`ExportsEvaluation`
with ``delayed_columns=True``, which computes per replica the split
complex-step residue and the additivity of every operator and gates those
of the operators with replaced columns (a variant with ``delayed_columns:
null`` has eigen columns; the static twin covers it):

``delayed_columns_residue_delay``,  the static complex-step residue
``delayed_columns_residue_flight``  (:func:`msrnoise.tfm.verification.
                                    complex_step_residue`) of the operators
                                    with replaced columns (verification.
                                    identity.residue settings, else
                                    :data:`msrnoise.config.TFM_RESIDUE_DEFAULTS`).
``delayed_columns_additivity``      the regional modes against their total
                                    on those operators (with verification.
                                    identity.additivity).

With a set of two or more kernels the primary is also evaluated with each
kernel alone (the kernel term of the band, :func:`dc_kernel_term`). A
flowing case with the key keeps the flow checks above (its flowing
operators carry the replaced columns).

Applicability: the records of a static
evaluation carry the label of the replicas' producer, :func:`applicability`
(``msr_static_fuel_workflow_verification`` on exports with fuel salt,
``solid_fuel_workflow_verification`` on every other producer, TRIGA
included); the records of a flowing evaluation carry
``msr_flowing_fuel_model``.
"""
from __future__ import annotations

import numpy as np

from .. import config
from .. import tfm
from ..tfm import compare as cmp
from ..tfm import verification as vf
from ..tfm import wp5
from ..tfm.layout import TFMDataError
from ..tfm.operator import FLOW_APPLICABILITY
from ..tfm.readers import TEXT, rules_of
from ..tfm.uncertainty import (KERNEL_TERM, KERNEL_TERM_JACKKNIFE, _is_worse, _worse, _worst_of,
                               kernel_jackknife_se, kernel_set_se)

APPLICABILITY = 'solid_fuel_workflow_verification'
MSR_STATIC_APPLICABILITY = 'msr_static_fuel_workflow_verification'   # static MSRE cases
PRIMARY = config.TFM_PRIMARY_LABEL
BANDS = cmp.DEFAULT_BANDS
ADDITIVITY_DEFINITION = ('pointwise |sum of the regional modes - uniform mode| / |uniform mode|, '
                         'every detector, omega, operator and replica')
ADDITIVITY_DEFINITION_REGIONAL = (
    'pointwise |sum of the regional modes - total mode| / |total mode|, every detector, omega, '
    'operator and replica; the total is the uniform mode (the parts partition the mesh) or a '
    'regional mode (the parts partition its region)')


def dc_kernel_term(datasets) -> dict:
    """The kernel term of a delayed-column set of two or more kernels, in the wording of the
    replicas' producer."""
    return dict(
        KERNEL_TERM, term='delayed-column kernel set (operator.delayed_columns, >= 2 kernels)',
        decision=_text(datasets)['column_kernel_term'] +
        ' for a delayed-column kernel set: the pooled kernel is the point kernel; se_ker in '
        'quadrature with se_rep',
        supersedes='nothing: the replica statistics exclude it (the band only)')


def _text(datasets) -> dict:
    """The wording of the replicas' producer (:attr:`msrnoise.tfm.readers.Rules.text`)."""
    return rules_of(getattr(datasets[0], 'producer', None)).text if datasets else TEXT


def applicability(datasets) -> str:
    """The applicability label of a static exports evaluation by the
    replicas' producer: ``msr_static_fuel_workflow_verification`` when
    every replica is an export with fuel salt
    (:meth:`msrnoise.tfm.readers.Rules.fuel_salt`),
    ``solid_fuel_workflow_verification`` when none is.
    A replica set mixing the two is refused (TFMDataError)."""
    rules = [rules_of(getattr(ds, 'producer', None)) for ds in datasets]
    salt = [r.fuel_salt(ds) for r, ds in zip(rules, datasets)]
    if not salt:
        raise TFMDataError('applicability: no replica')
    if all(salt):
        return MSR_STATIC_APPLICABILITY
    if not any(salt):
        return APPLICABILITY
    raise TFMDataError('applicability: the replica set mixes '
                       f'{rules[salt.index(True)].text["fuel_salt_exports"]} with other producers')


def _check_partition(part, modes, n_bins: int) -> None:
    """The parts' regions of an additivity partition partition the total's
    region: the whole ``n_bins`` mesh for a uniform total (no region), the
    total's own bins for a regional total, with at least two parts: one part
    that partitions the total's region is that region, a vacuous identity
    (the loader refuses a regional total's, the mesh is known here only).
    TFMDataError otherwise."""
    cells = np.concatenate([np.asarray(modes[p].region, dtype=int) for p in part['parts']])
    treg = modes[part['total']].region
    if treg is None:
        if cells.size != n_bins or np.unique(cells).size != n_bins:
            raise TFMDataError(f'additivity: the regions of the parts of {part["total"]} do not '
                               f'partition the {n_bins}-bin mesh')
    else:
        want = np.unique(np.asarray(treg, dtype=int))
        if cells.size != want.size or not np.array_equal(np.unique(cells), want):
            raise TFMDataError(f'additivity: the regions of the parts of {part["total"]} do not '
                               f'partition its region ({want.size} bins)')
    if len(part['parts']) < 2:
        raise TFMDataError(f'additivity: the partition of {part["total"]} has one part '
                           f'({part["parts"][0]}), which covers '
                           f'{"the whole mesh" if treg is None else "its region"}: a vacuous '
                           'identity; give at least two parts')


def _additivity_definition(partitions, modes) -> str:
    """The additivity gate's definition: the uniform-total text when every
    total is the uniform mode, else the regional form."""
    if all(modes[p['total']].region is None for p in partitions):
        return ADDITIVITY_DEFINITION
    return ADDITIVITY_DEFINITION_REGIONAL


def flow_complex_step_residue(op, h: float = vf.COMPLEX_STEP_H) -> dict:
    """The low-frequency residue of a flowing operator analytically and by a
    split complex step (the flowing counterpart of
    :func:`msrnoise.tfm.verification.complex_step_residue`, whose scalar
    ``H_f`` a flowing operator does not have). ``analytic``:
    :meth:`TFMOperator.residue` (``psi^T K1 x0`` with ``K1 = (1/k_norm)[G_0
    o T_0 + sum_f (E_f(0)(G_f o T_f) - E_f'(0) G_f)]``, the flight part
    ``Lambda_c^op`` and the delay part ``psi^T (-E_f'(0)) G_f x0 / k`` from
    the network's analytic ``dE_f/ds(0)``). ``complex_step``: the delay part
    ``-Im psi^T K_H(i h) x0 / h`` with ``K_H = (1/k_norm) sum_f E_f(i h) G_f``
    (F = 1; the prompt term is real), the flight part ``-Im psi^T K_F(i h) x0
    / h`` with ``K_F = (1/k_norm)[G_0 o F_0(i h) + sum_f E_f(0) (G_f o
    F_f(i h))]`` (the delay factors at s = 0), their sum, and the assembled
    ``-Im psi^T K(i h) x0 / h`` (:meth:`TFMOperator.K_times`). Both factors
    of a delayed product equal their s = 0 values at s = 0, so ``-dK/ds(0)``
    is the sum of the two parts. Reported beside the relative differences:
    the analytic identity, the delay part's truncation estimated from the
    steps h and 2h (``-(cs(h) - cs(2h))/3``, the h^2 term), and the ``o2_*``
    diagnostics as in the static function. The gates use the split parts."""
    h = float(h)
    if not (np.isfinite(h) and h > 0):
        raise ValueError('the complex step h must be finite and > 0')
    if getattr(op, '_flow', None) is None:
        raise ValueError('flow_complex_step_residue needs a flowing operator')
    s = 1j * h
    x0, psi, kn = op.x0, op.psi, op.k_norm
    gx = op.G_x0()

    def delay_cs(hh):
        acc = 0.0 + 0.0j
        for b in op.blocks:
            if b.i == 0 or not b.vals.size:
                continue
            acc += psi @ op.emit(b.i, 1j * hh, gx[b.i])
        return -acc.imag / hh / kn
    flight = 0.0 + 0.0j
    nst = op.n_states
    for b in op.blocks:
        if not b.vals.size:
            continue
        w = b.vals * b.kernel.F(s)[b.kidx] * x0[b.cols]
        y = np.bincount(b.rows, weights=w.real, minlength=nst) \
            + 1j * np.bincount(b.rows, weights=w.imag, minlength=nst)
        flight += psi @ (y if b.i == 0 else op.emit(b.i, 0.0, y))
    flight_cs = -flight.imag / h / kn
    delay_h = delay_cs(h)
    delay_2h = delay_cs(2.0 * h)
    assembled = float(-np.imag(psi @ op.K_times(s, x0)) / h)
    res = op.residue()
    an_total = res['psi_K1_x0_s']
    an_f, an_d = res['flight_part_s'], res['delay_part_s']

    def rel(a, b):
        return float(a / b - 1.0) if b != 0 else (0.0 if a == 0 else float('inf'))
    return {
        'h_rad_s': h,
        'analytic': {'psi_K1_x0_s': an_total, 'flight_part_s': an_f, 'delay_part_s': an_d,
                     'definition': "psi^T K1 x0 of the flowing operator, K1 = (1/k_norm)[G_0 o "
                                   "T_0 + sum_f (E_f(0)(G_f o T_f) - E_f'(0) G_f)] (TFMOperator."
                                   "K1); flight part Lambda_c^op, delay part psi^T (-E_f'(0)) "
                                   "G_f x0 / k (the network's analytic dE_f/ds(0); k/k_norm)"},
        'complex_step': {'flight_part_s': flight_cs, 'delay_part_s': delay_h,
                         'delay_part_2h_s': delay_2h, 'total_s': flight_cs + delay_h,
                         'assembled_total_s': assembled,
                         'definition': 'delay: -Im psi^T K_H(i h) x0/h, K_H = (1/k_norm) sum_f '
                                       'E_f(i h) G_f (F = 1); flight: -Im psi^T K_F(i h) x0/h, '
                                       'K_F = (1/k_norm)[G_0 o F_0(i h) + sum_f E_f(0) (G_f o '
                                       'F_f(i h))]; total_s = flight + delay (the sum of the '
                                       'split parts); assembled_total_s = -Im psi^T K(i h) '
                                       'x0/h of the assembled flowing K (TFMOperator.K_times)'},
        'flight_rel': rel(flight_cs, an_f), 'delay_rel': rel(delay_h, an_d),
        'total_rel': rel(flight_cs + delay_h, an_total),
        'analytic_identity_rel': rel(an_f + an_d, an_total),
        'delay_truncation_rel_estimate': (float(-(delay_h - delay_2h) / 3.0 / an_d)
                                          if an_d else 0.0),
        'delay_truncation_definition': '-(cs(h) - cs(2h))/3 over the analytic delay part: the '
                                       'h^2 term of the complex step at h',
        'o2_flight_from_total_minus_analytic_delay_rel': rel(flight_cs + delay_h - an_d, an_f),
        'assembled_total_rel': rel(assembled, an_total),
        'assembled_minus_sum_of_parts_rel': (float((assembled - (flight_cs + delay_h))
                                                   / an_total) if an_total else 0.0),
        'o2_flight_from_assembled_total_minus_analytic_delay_rel': rel(assembled - an_d, an_f),
    }


def _strip(rec):
    """A record without its numpy arrays and complex values (for the
    manifest; the arrays go to the npz)."""
    if isinstance(rec, dict):
        return {k: _strip(v) for k, v in rec.items()
                if not isinstance(v, np.ndarray) and not isinstance(v, complex)}
    if isinstance(rec, (list, tuple)):
        return [_strip(v) for v in rec]
    return rec


def _band_max(values, omega) -> dict:
    """{band: max of values over the band's omega} (values (omega, ...)); a NaN
    is an undefined point and left out, an infinite value is kept."""
    v = np.asarray(values, dtype=float)
    out = {}
    for lab, lo, hi in BANDS:
        m = cmp.band_mask(omega, lo, hi)
        x = v[m]
        x = x[~np.isnan(x)]
        out[lab] = float(x.max()) if x.size else None
    return out


def _per_observable_band_max(values, omega, det_ids, mode_ids) -> dict:
    """{'det/mode': {band: max}} of values (omega, det, mode)."""
    v = np.asarray(values, dtype=float)
    return {f'{d}/{m}': _band_max(v[:, j, i], omega)
            for j, d in enumerate(det_ids) for i, m in enumerate(mode_ids)}


class ExportsEvaluation:
    """Accumulates the per-replica identity checks and reported quantities of an
    exports case (module docstring)."""

    def __init__(self, case, omega, mode_pairs, det_pairs, datasets, gate_records, binding,
                 cross_binding=None, flow: bool = False, delayed_columns: bool = False):
        # flow: the evaluation of the flowing operators
        # (flow checks and reporting; the identity rows come from the
        # static operators' own identity-only evaluation)
        self.flow = bool(flow)
        # delayed_columns: the evaluation of a static case's
        # operators with replaced delayed-born columns (their residue and additivity
        # checks and the reporting; the identity rows come from the eigen-column twin)
        self.dc = bool(delayed_columns) and not self.flow
        self.case = case
        self.omega = np.asarray(omega, dtype=float)
        self.mesh = case['source']['mesh']
        self.ident = case['verification'].get('identity')
        self.rep = case.get('reporting') or {}
        self.mode_ids = [i for i, _ in mode_pairs]
        self.det_ids = [i for i, _ in det_pairs]
        self.modes = dict(mode_pairs)
        self.dets = dict(det_pairs)
        self.datasets = list(datasets)
        self.text = _text(self.datasets)
        # the static records' label by producer
        self.applicability = FLOW_APPLICABILITY if self.flow else applicability(self.datasets)
        self.binding = binding
        fs = case['source']['fixed_source']
        self.binding_mesh = None if fs is None else fs['mesh']
        # the cross-mesh binding (reporting.cross_mesh.fixed_source;
        # only the cross-mesh operator uses it) and, for a kernel set on the
        # source mesh, the per-kernel bindings and their reported identity rows
        self.cross_binding = cross_binding
        self.cross_mesh_name = (self.rep.get('cross_mesh') or {}).get('mesh')
        self.members = (dict(zip(binding.member_ids, binding.members))
                        if binding is not None and getattr(binding, 'is_kernel_set', False)
                        else {})
        self.kernel_rows = {}        # kernel id -> label -> replica -> identity record (reported)
        self.kernel_lambda_c = {}    # kernel id -> [Lambda_c^op per replica]
        self.kernel_kc = {}          # kernel id -> [kernel-check K per replica]
        self.kernel_kc_be = []       # backward errors of the per-kernel kernel-check solves
        self.analysis = None
        self.reference = None
        if self.ident is not None and not self.flow and not self.dc:
            if 'analysis' in self.ident:
                ia = case['identity_analysis']
                self.analysis = vf.identity_analysis(ia['resolved_path'], ia['sha256'])
                self.reference = (ia['path'], ia['sha256'], '')
            else:
                gid = self.ident['gate_record']
                ids = [g['id'] for g in case['source']['gate_records']]
                self.gate_record = gate_records[ids.index(gid)]
                self.analysis = vf.gate_record_analysis(self.gate_record)
                self.reference = (self.gate_record.path, self.gate_record.sha256,
                                  ' analysis.json')
        self.rows = {}               # label -> replica -> identity record
        self.lambda_c = {}           # label -> [Lambda_c^op per replica]
        self.prim = {'pk_own': [], 'pk_ifp': [], 'pk_worth': [], 'kc': [], 'spatial': [],
                     'static': [], 'scalars': [], 'pk_params': [], 'kc_records': []}
        # reporting.wp5 (per-replica evaluations, pooled scalars)
        self.wp5 = self.rep.get('wp5')
        self.wp5_rows, self.wp5_labels, self.wp5_pooled = [], [], None

    # ----------------------------------------- chunked runs
    STATE_KEYS = ('rows', 'lambda_c', 'prim', 'kernel_rows', 'kernel_lambda_c', 'kernel_kc',
                  'kernel_kc_be', 'wp5_rows', 'wp5_labels', 'wp5_pooled')

    def state(self) -> dict:
        """The per-replica state accumulated by :meth:`on_replica` and :meth:`on_pooled`
        (a chunk of a replica-chunked run; picklable)."""
        if self.flow or self.dc:
            raise TFMDataError('replica chunking supports static eigen-column cases only')
        return {k: getattr(self, k) for k in self.STATE_KEYS}

    def load_states(self, states) -> None:
        """Load the states of a run's chunks (chunk order = replica order), as if every
        replica had been evaluated here in order."""
        for st in states:
            if st is None:
                continue
            for lab, reps in st['rows'].items():
                self.rows.setdefault(lab, {}).update(reps)
            for lab, vals in st['lambda_c'].items():
                self.lambda_c.setdefault(lab, []).extend(vals)
            for key, vals in st['prim'].items():
                self.prim.setdefault(key, []).extend(vals)
            for kid, labs in st['kernel_rows'].items():
                dst = self.kernel_rows.setdefault(kid, {})
                for lab, reps in labs.items():
                    dst.setdefault(lab, {}).update(reps)
            for key in ('kernel_lambda_c', 'kernel_kc'):
                for kid, vals in st[key].items():
                    getattr(self, key).setdefault(kid, []).extend(vals)
            self.kernel_kc_be.extend(st['kernel_kc_be'])
            self.wp5_rows.extend(st['wp5_rows'])
            self.wp5_labels.extend(st['wp5_labels'])
            if st['wp5_pooled'] is not None:
                self.wp5_pooled = st['wp5_pooled']

    # ------------------------------------------------------------ helpers
    def _idx(self, ids, pool):
        return [pool.index(i) for i in ids]

    def _sel(self, k, det_ids, mode_ids):
        """K[..., omega, det, mode] restricted to the given ids (last two
        axes)."""
        k = np.asarray(k)
        k = np.take(k, self._idx(det_ids, self.det_ids), axis=-2)
        return np.take(k, self._idx(mode_ids, self.mode_ids), axis=-1)

    # ------------------------------------------------------- per replica
    def on_replica(self, label, oc, op, resp, ds, kernel=None) -> dict:
        """The identity checks of one replica operator (and, for the primary, the
        reported per-replica quantities). Returns the replica's identity record.

        kernel: the case id of one kernel of the source-mesh
        kernel set, for the per-kernel evaluation of the primary (the
        operator built with that kernel alone). The record then goes to the
        per-kernel rows (reported, never gated: the gates use the pooled
        kernel), the kernel check uses that kernel alone, and the primary's
        reported quantities (PK, spatial, static) are not collected."""
        if self.flow:
            return self._on_flow_replica(label, op, resp, ds)
        if self.dc:
            return self._on_dc_replica(label, op, resp, ds)
        rec = {}
        primary = label == PRIMARY
        ident = self.ident
        binding = self.binding if kernel is None else self.members[kernel]
        lam_store = self.lambda_c if kernel is None else self.kernel_lambda_c
        lam_store.setdefault(label if kernel is None else kernel, []).append(
            op.parameters()['operator']['Lambda_c_s'])
        if ident is not None:
            try:
                resolved = vf.record_replica(self.analysis, ds)['resolved'][self.mesh][
                    op.grouping]
            except (KeyError, TypeError) as exc:
                raise TFMDataError(f'gate record: no resolved parameters for {ds.label} on '
                                   f'mesh {self.mesh}, grouping {op.grouping}') from exc
            rec['parameters'] = vf.parameter_identity(op, resolved)
            rec['residue'] = vf.complex_step_residue(op, ident['residue']['h'])
            par = op.parameters()
            rec['lambda_conventions'] = {
                'eigenvalue_moment_kernels': vf.is_eigenvalue_policy(op),
                'Lambda_c_op_over_k_Lambda_TFM_minus_1':
                    par['difference']['Lambda_c_op_over_k_Lambda_TFM_minus_1'],
                'Lambda_c_op_s': par['operator']['Lambda_c_s'],
                'k_Lambda_TFM_s': op.k * par['p3']['Lambda_TFM_s']}
            add = ident.get('additivity')
            if add is not None:
                rec['additivity'] = {}
                for part in add['partitions']:
                    _check_partition(part, self.modes, op.n_bins)
                    a = vf.additivity(resp.K, self.mode_ids.index(part['total']),
                                      self._idx(part['parts'], self.mode_ids))
                    rec['additivity'][part['total']] = {
                        'max_rel': a['max_rel'], 'max_rel_absmax': a['max_rel_absmax'],
                        'omega_at_max_rad_s': self.omega[a['argmax_index'][0]]}
            pk = ident.get('pk')
            if pk is not None:
                params = tfm.pk_parameters_tfm_own(op)
                ref = tfm.pk_reference(params, self.omega, [self.modes[m] for m in pk['modes']],
                                       [self.dets[d] for d in pk['detectors']])
                ksel = self._sel(resp.K, pk['detectors'], pk['modes'])
                err = vf.relative_error(ksel, ref.K, self.omega, pk['omega_max'])
                full = vf.relative_error(ksel, ref.K)
                rec['pk_tfm_own'] = {
                    'max_rel': err['max_rel'], 'omega_at_max_rad_s': err['omega_at_max_rad_s'],
                    'max_rel_absmax': err['max_rel_absmax'], 'omega_max': pk['omega_max'],
                    'per_observable_max_rel': {
                        f'{d}/{m}': float(err['pointwise'][:, j, i].max())
                        for j, d in enumerate(pk['detectors'])
                        for i, m in enumerate(pk['modes'])},
                    'reported_full_grid_per_band': _per_observable_band_max(
                        full['pointwise'], self.omega, pk['detectors'], pk['modes'])}
            if primary and 'kernel_check' in ident:
                op_fs, krec = vf.kernel_check_operator(
                    ds, self.mesh, binding, grouping=op.grouping,
                    normalization=op.normalization, delayed_kernel=op.delayed_kernel,
                    shape_moments=op.shape_moments,
                    allow_typeblind=self.case['source']['allow_typeblind'],
                    absorption_kernel=op.absorption_kernel,
                    born_kernels=getattr(op, 'born_kernels', 'independent'))
                resp_fs = tfm.solve(op_fs, self.omega, [self.modes[m] for m in self.mode_ids],
                                    [self.dets[d] for d in self.det_ids])
                bands = []
                for b in ident['kernel_check']['bands']:
                    e = vf.relative_error(resp.K, resp_fs.K, self.omega, b['omega_max'])
                    bands.append({'omega_max': b['omega_max'], 'rtol': b['rtol'],
                                  'max_rel': e['max_rel'],
                                  'omega_at_max_rad_s': e['omega_at_max_rad_s'],
                                  'max_rel_absmax': e['max_rel_absmax'],
                                  'per_observable_max_rel': {
                                      f'{d}/{m}': float(e['pointwise'][:, j, i].max())
                                      for j, d in enumerate(self.det_ids)
                                      for i, m in enumerate(self.mode_ids)}})
                full = vf.relative_error(resp.K, resp_fs.K)
                krec.update(bands=bands, backward_error_max=float(resp_fs.backward_error.max()),
                            reference_Lambda_c_op_s=op_fs.parameters()['operator']['Lambda_c_s'],
                            form_shares=op_fs.form_shares()['share'],
                            reported_full_grid_per_band=_per_observable_band_max(
                                full['pointwise'], self.omega, self.det_ids, self.mode_ids))
                rec['kernel_check'] = krec
                if kernel is None:
                    self.prim['kc'].append(resp_fs.K)
                    self.prim['kc_records'].append(float(resp_fs.backward_error.max()))
                else:
                    self.kernel_kc.setdefault(kernel, []).append(resp_fs.K)
                    self.kernel_kc_be.append(float(resp_fs.backward_error.max()))
                del op_fs
        if primary and kernel is None:
            self._primary_reports(op, resp, ds)
            if self.wp5 is not None:
                self._wp5_replica(op, ds)
        rows = self.rows if kernel is None else self.kernel_rows.setdefault(kernel, {})
        rows.setdefault(label, {})[ds.label] = rec
        return rec

    # --------------------------------------------- flowing operators
    def _residue_settings(self) -> dict:
        """The residue step and tolerances: verification.identity.residue
        (resolved), else the defaults."""
        return dict((self.ident or {}).get('residue') or config.TFM_RESIDUE_DEFAULTS)

    def _on_flow_replica(self, label, op, resp, ds) -> dict:
        """The flow checks of one flowing replica operator (module
        docstring) and, for the primary, the reported per-replica quantities.
        Returns the replica's flow record (rows: ``flow_residue``,
        ``flow_additivity``, ``flow``)."""
        if getattr(op, '_flow', None) is None:
            raise RuntimeError(f'flowing evaluation of {label}: the operator has no flow network')
        rec = {'flow_residue': flow_complex_step_residue(op, self._residue_settings()['h'])}
        add = (self.ident or {}).get('additivity')
        if add is not None:
            rec['flow_additivity'] = {}
            for part in add['partitions']:
                _check_partition(part, self.modes, op.n_bins)
                a = vf.additivity(resp.K, self.mode_ids.index(part['total']),
                                  self._idx(part['parts'], self.mode_ids))
                rec['flow_additivity'][part['total']] = {
                    'max_rel': a['max_rel'], 'max_rel_absmax': a['max_rel_absmax'],
                    'omega_at_max_rad_s': self.omega[a['argmax_index'][0]]}
        if label == PRIMARY:
            self._primary_reports(op, resp, ds)
        self.rows.setdefault(label, {})[ds.label] = rec
        return rec

    def flow_gates(self) -> dict:
        """The gates of the flowing operators: the split complex-step residue
        (delay and flight parts, every operator label and replica) and, with
        verification.identity.additivity, the additivity of the flowing
        kernels."""
        res = self._residue_settings()
        rows = self.rows

        def per(key, fields):
            return {lab: {r: {f: row[key][f] for f in fields} for r, row in reps.items()
                          if key in row} for lab, reps in rows.items()}
        dl = self._worst('flow_residue', 'delay_rel')
        fl = self._worst('flow_residue', 'flight_rel')
        g = {'flow_residue_delay': {
            'pass': dl[0] is not None and dl[0] <= res['delay_rtol'], 'max': dl[0],
            'limit': res['delay_rtol'], 'h_rad_s': res['h'],
            'worst': {'operator': dl[1], 'replica': dl[2]},
            'definition': "flowing operators: complex step -Im psi^T K_H(i h) x0 / h (K_H = "
                          "(1/k_norm) sum_f E_f(i h) G_f, F = 1) against the analytic delay part "
                          "psi^T (-E_f'(0)) G_f x0 / k (dE_f/ds(0) of the network), relative, "
                          "every operator label and replica",
            'per_operator': per('flow_residue', ('delay_rel', 'delay_truncation_rel_estimate'))},
            'flow_residue_flight': {
            'pass': fl[0] is not None and fl[0] <= res['flight_rtol'], 'max': fl[0],
            'limit': res['flight_rtol'], 'h_rad_s': res['h'],
            'worst': {'operator': fl[1], 'replica': fl[2]},
            'definition': 'flowing operators: complex step -Im psi^T K_F(i h) x0 / h (K_F = '
                          '(1/k_norm)[G_0 o F_0 + sum_f E_f(0) (G_f o F_f)], delay factors at s '
                          '= 0) against Lambda_c^op of the kernel used, relative, every operator '
                          'label and replica',
            'per_operator': per('flow_residue', ('flight_rel', 'total_rel',
                                                 'analytic_identity_rel', 'assembled_total_rel',
                                                 'assembled_minus_sum_of_parts_rel'))}}
        add = (self.ident or {}).get('additivity')
        if add is not None:
            best = (0.0, None, None, None)
            perop = {}
            for lab, reps in rows.items():
                for r, row in reps.items():
                    for tot, v in row.get('flow_additivity', {}).items():
                        perop.setdefault(lab, {}).setdefault(r, {})[tot] = v['max_rel']
                        if _is_worse(best[0], v['max_rel']):
                            best = (v['max_rel'], lab, r, tot)
            g['flow_additivity'] = {'pass': best[0] <= add['rtol'], 'max': best[0],
                                    'limit': add['rtol'],
                                    'worst': {'operator': best[1], 'replica': best[2],
                                              'total': best[3]},
                                    'partitions': add['partitions'],
                                    'definition': 'flowing kernels: ' + _additivity_definition(
                                        add['partitions'], self.modes),
                                    'per_operator': perop}
        return g

    # ---------------------------------- replaced delayed-born columns
    def _on_dc_replica(self, label, op, resp, ds) -> dict:
        """The checks of one replica operator of a static case with
        replaced delayed-born columns (module docstring) and, for the
        primary, the reported per-replica quantities. Returns the replica's
        record (rows: ``dc_residue``, ``dc_additivity``, ``replaced``)."""
        rec = {'replaced': getattr(op, 'delayed_columns', None) is not None,
               'dc_residue': vf.complex_step_residue(op, self._residue_settings()['h'])}
        add = (self.ident or {}).get('additivity')
        if add is not None:
            rec['dc_additivity'] = {}
            for part in add['partitions']:
                _check_partition(part, self.modes, op.n_bins)
                a = vf.additivity(resp.K, self.mode_ids.index(part['total']),
                                  self._idx(part['parts'], self.mode_ids))
                rec['dc_additivity'][part['total']] = {
                    'max_rel': a['max_rel'], 'max_rel_absmax': a['max_rel_absmax'],
                    'omega_at_max_rad_s': self.omega[a['argmax_index'][0]]}
        if label == PRIMARY:
            self._primary_reports(op, resp, ds)
        self.rows.setdefault(label, {})[ds.label] = rec
        return rec

    def dc_gates(self) -> dict:
        """The gates of the operators with replaced delayed-born columns: the
        split complex-step residue (delay and flight parts) and, with
        verification.identity.additivity, the additivity, every operator
        label with replaced columns and every replica."""
        res = self._residue_settings()
        rep_labels = [lab for lab, reps in self.rows.items()
                      if reps and all(r.get('replaced') for r in reps.values())]
        rows = {lab: self.rows[lab] for lab in rep_labels}

        def per(key, fields):
            return {lab: {r: {f: row[key][f] for f in fields} for r, row in reps.items()
                          if key in row} for lab, reps in rows.items()}
        dl = self._worst('dc_residue', 'delay_rel', labels=rep_labels)
        fl = self._worst('dc_residue', 'flight_rel', labels=rep_labels)
        g = {'delayed_columns_residue_delay': {
            'pass': dl[0] is not None and dl[0] <= res['delay_rtol'], 'max': dl[0],
            'limit': res['delay_rtol'], 'h_rad_s': res['h'],
            'worst': {'operator': dl[1], 'replica': dl[2]}, 'operators': rep_labels,
            'definition': 'operators with replaced delayed-born columns: complex step -Im psi^T '
                          'K_H(i h) x0 / h (K_H: delay factors only, F = 1) against sum_f '
                          'beta_f^op/lambda_f, relative, every such operator label and replica',
            'per_operator': per('dc_residue', ('delay_rel', 'delay_truncation_rel_estimate',
                                               'delay_corrected_rel'))},
            'delayed_columns_residue_flight': {
            'pass': fl[0] is not None and fl[0] <= res['flight_rtol'], 'max': fl[0],
            'limit': res['flight_rtol'], 'h_rad_s': res['h'],
            'worst': {'operator': fl[1], 'replica': fl[2]}, 'operators': rep_labels,
            'definition': 'operators with replaced delayed-born columns: complex step -Im psi^T '
                          'K_F(i h) x0 / h (K_F: flight kernels only, H = 1; the replaced '
                          'elements\' own kernels) against Lambda_c^op of the kernels used, '
                          'relative, every such operator label and replica',
            'per_operator': per('dc_residue', ('flight_rel', 'total_rel',
                                               'analytic_identity_rel', 'assembled_total_rel',
                                               'assembled_minus_sum_of_parts_rel'))}}
        add = (self.ident or {}).get('additivity')
        if add is not None:
            best = (0.0, None, None, None)
            perop = {}
            for lab, reps in rows.items():
                for r, row in reps.items():
                    for tot, v in row.get('dc_additivity', {}).items():
                        perop.setdefault(lab, {}).setdefault(r, {})[tot] = v['max_rel']
                        if _is_worse(best[0], v['max_rel']):
                            best = (v['max_rel'], lab, r, tot)
            g['delayed_columns_additivity'] = {
                'pass': best[0] <= add['rtol'], 'max': best[0], 'limit': add['rtol'],
                'worst': {'operator': best[1], 'replica': best[2], 'total': best[3]},
                'partitions': add['partitions'], 'operators': rep_labels,
                'definition': 'operators with replaced delayed-born columns: ' +
                              _additivity_definition(add['partitions'], self.modes),
                'per_operator': perop}
        return g

    def _primary_reports(self, op, resp, ds) -> None:
        rep = self.rep
        pk = rep.get('pk')
        p_own = tfm.pk_parameters_tfm_own(op)
        sc = {'replica': ds.label, 'beta_op': p_own.beta, 'Lambda_c_op_s': p_own.Lambda,
              'k': op.k}
        if pk is not None:
            mobj = [self.modes[m] for m in pk['modes']]
            dobj = [self.dets[d] for d in pk['detectors']]
            self.prim['pk_own'].append(tfm.pk_reference(p_own, self.omega, mobj, dobj).K)
            prec = {'replica': ds.label, 'tfm_own': p_own.describe()}
            if pk['ifp']:
                p_ifp = tfm.pk_parameters_ifp(ds)
                self.prim['pk_ifp'].append(tfm.pk_reference(p_ifp, self.omega, mobj, dobj).K)
                sc.update(beta_ifp=p_ifp.beta, Lambda_c_ifp_s=p_ifp.Lambda)
                prec['ifp'] = p_ifp.describe()
            if pk.get('regional_modes'):
                rm = [self.modes[m] for m in pk['regional_modes']]
                ref = tfm.pk_reference(p_own, self.omega, rm, dobj, op=op, weights='worth')
                self.prim['pk_worth'].append(ref.K)
                prec['worth'] = ref.record['mode_weights']
            self.prim['pk_params'].append(prec)
        self.prim['scalars'].append(sc)
        sp = rep.get('spatial')
        if sp is not None:
            dets = [tfm.Detector('births', [d], label=str(d)) for d in range(op.n_bins)]
            r = tfm.solve(op, self.omega, [self.modes[m] for m in sp['modes']], dets)
            self.prim['spatial'].append(r.K)
            self.prim.setdefault('spatial_be', []).append(float(r.backward_error.max()))
        if rep.get('static_products'):
            self.prim['static'].append(op.static_products())

    # ------------------------------------------------------- reporting.wp5
    def _wp5_objects(self):
        """Fresh mode and detector objects of the wp5 ids (their caches follow
        the derived operators; the shared objects of the main solves are not
        touched)."""
        from .run_tfm import build_detectors, build_modes
        mp, dp = dict(build_modes(self.case)), dict(build_detectors(self.case))
        return [mp[m] for m in self.wp5['modes']], [dp[d] for d in self.wp5['detectors']]

    def _wp5_replica(self, op, ds) -> None:
        """The ``wp5`` evaluation of one replica's primary operator
        (:func:`msrnoise.tfm.wp5.evaluate_replica`; the overflow sensitivity
        on the operator's own fixed-source binding). A broken identity raises
        TFMDataError."""
        modes, dets = self._wp5_objects()
        res = wp5.evaluate_replica(
            op, self.omega, modes, dets, ds=ds,
            max_backward_error=self.case['verification']['max_backward_error'],
            overflow_bin_s=self.wp5.get('overflow_bin_s'), fixed_source=None)
        self.wp5_rows.append(res)
        self.wp5_labels.append(ds.label)

    def on_pooled(self, op) -> None:
        """The ``wp5`` scalars of the primary's pooled-matrix operator (run_tfm
        forwards it only with ``reporting.wp5``); W1 and W2 checked."""
        if self.wp5 is not None:
            self.wp5_pooled = wp5.rapid_scalars(op, None, check=True)

    def _wp5_finish(self, prim, claimed, labels):
        """(record, arrays) of :func:`msrnoise.tfm.wp5.summarize`."""
        wp = self.wp5
        if labels is not None and list(labels) != self.wp5_labels:
            raise TFMDataError(f'reporting.wp5: evaluated replicas {self.wp5_labels} differ from '
                               f'the replica set {list(labels)}')
        note = None
        if self.wp5_pooled is None:
            note = ('pooled scalars omitted: the case computes no pooled-matrix estimate '
                    '(reporting.statistics with pooled_estimate true and at least two replicas)')
        out = wp5.summarize(self.wp5_rows, self._sel(prim, wp['detectors'], wp['modes']),
                            self.omega, mode_ids=wp['modes'], detector_ids=wp['detectors'],
                            gain_max=wp['informative_rule']['gain_max'],
                            phase_max=wp['informative_rule']['phase_max_rad'],
                            labels=self.wp5_labels, pooled=self.wp5_pooled, pooled_note=note,
                            claimed=claimed, overflow_bin_s=wp.get('overflow_bin_s'),
                            bands=BANDS, applicability=self.applicability,
                            headline_case=('the MSRE C2 case of record'
                                           if self.applicability == MSR_STATIC_APPLICABILITY
                                           else wp5.HEADLINE_CASE))
        bad = [k for k in out['arrays'] if not k.startswith('wp5_')]
        if bad:
            raise RuntimeError(f'reporting.wp5 arrays must start with wp5_: {bad}')
        return out['record'], out['arrays']

    # ------------------------------------------------------------ gates
    def _worst(self, key, field, labels=None, absval=True):
        """(worst value, label, replica) of rows[label][replica][key][field]."""
        best = (None, None, None)
        for lab, reps in self.rows.items():
            if labels is not None and lab not in labels:
                continue
            for r, row in reps.items():
                if key not in row:
                    continue
                v = row[key][field]
                v = abs(v) if absval else v
                if best[0] is None or _is_worse(best[0], v):
                    best = (float(v), lab, r)
        return best

    def gates(self) -> dict:
        ident = self.ident
        g = {}
        if ident is None:
            return g
        rows = self.rows

        def per(key, fields):
            return {lab: {r: {f: row[key][f] for f in fields} for r, row in reps.items()
                          if key in row} for lab, reps in rows.items()}
        worst = []
        for f in ('beta_by_family_rel_max', 'beta_rel', 'Lambda_TFM_rel'):
            worst.append((f,) + self._worst('parameters', f))
        wv = _worst_of(w[1] for w in worst)
        g['identity_parameters'] = {
            'pass': wv <= ident['parameters_rtol'], 'max': wv,
            'limit': ident['parameters_rtol'],
            'worst': {w[0]: {'value': w[1], 'operator': w[2], 'replica': w[3]} for w in worst},
            'reference': f'{self.reference[0]}{self.reference[2]} replicas[].resolved'
                         f'[{self.mesh}][grouping] (sha256 {self.reference[1]})',
            'definition': self.text['parameter_convention'] +
                          ' (beta over the operator\'s active columns; Lambda from '
                          'the moment rows summed over all births, status-3 included): '
                          'relative difference of every beta_f, beta and Lambda_TFM, every '
                          'operator (primary and variants) and replica',
            'per_operator': per('parameters', ('beta_by_family_rel_max', 'beta_rel',
                                               'Lambda_TFM_rel'))}
        kr = self._worst('parameters', 'k_rel')
        ka = self._worst('parameters', 'k_over_sum_M_minus_1_abs_diff')
        g['identity_k'] = {
            'pass': kr[0] <= ident['k_rtol'] and ka[0] <= ident['k_over_sum_M_atol'],
            'max': kr[0], 'limit': ident['k_rtol'],
            'k_over_sum_M_minus_1_abs_diff_max': ka[0],
            'k_over_sum_M_minus_1_limit': ident['k_over_sum_M_atol'],
            'definition': 'k (two-sided Rayleigh quotient of the stored K0) against the '
                          'recorded Perron root, relative; k/sum M - 1 against the recorded '
                          'k_over_sum_production_minus_1, absolute',
            'per_operator': per('parameters', ('k_rel', 'k_over_sum_M_minus_1',
                                               'k_over_sum_M_minus_1_recorded',
                                               'k_over_sum_M_minus_1_abs_diff'))}
        res = ident['residue']
        dl = self._worst('residue', 'delay_rel')
        fl = self._worst('residue', 'flight_rel')
        g['residue_delay'] = {
            'pass': dl[0] <= res['delay_rtol'], 'max': dl[0], 'limit': res['delay_rtol'],
            'h_rad_s': res['h'], 'worst': {'operator': dl[1], 'replica': dl[2]},
            'definition': 'complex step -Im psi^T K_H(i h) x0 / h (K_H: delay factors only, '
                          'F = 1) against sum_f beta_f^op/lambda_f, relative ('
                          + self.text['residue_split'] + ')',
            'per_operator': per('residue', ('delay_rel', 'delay_truncation_rel_estimate',
                                            'delay_corrected_rel'))}
        g['residue_flight'] = {
            'pass': fl[0] <= res['flight_rtol'], 'max': fl[0], 'limit': res['flight_rtol'],
            'h_rad_s': res['h'], 'worst': {'operator': fl[1], 'replica': fl[2]},
            'definition': 'complex step -Im psi^T K_F(i h) x0 / h (K_F: flight kernels only, '
                          'H = 1) against Lambda_c^op of the kernel actually used (declared '
                          '-F\'(0)), relative',
            'per_operator': per('residue', ('flight_rel', 'total_rel', 'analytic_identity_rel',
                                            'o2_flight_from_total_minus_analytic_delay_rel',
                                            'assembled_total_rel',
                                            'assembled_minus_sum_of_parts_rel',
                                            'o2_flight_from_assembled_total_minus_analytic_delay_rel'
                                            ))}
        lc = ident.get('lambda_conventions')
        if lc is not None:
            eig = [lab for lab, reps in rows.items()
                   if all(r['lambda_conventions']['eigenvalue_moment_kernels']
                          for r in reps.values())]
            w = self._worst('lambda_conventions', 'Lambda_c_op_over_k_Lambda_TFM_minus_1',
                            labels=eig)
            rec = {'pass': bool(eig) and w[0] <= lc['rtol'], 'max': w[0], 'limit': lc['rtol'],
                   'eigenvalue_moment_operators': eig,
                   'worst': {'operator': w[1], 'replica': w[2]},
                   'definition': '|Lambda_c^op/(k Lambda_TFM) - 1| on every operator with '
                                 'eigenvalue-moment kernels (delayed_kernel element)',
                   'per_operator': per('lambda_conventions',
                                       ('eigenvalue_moment_kernels',
                                        'Lambda_c_op_over_k_Lambda_TFM_minus_1',
                                        'Lambda_c_op_s', 'k_Lambda_TFM_s'))}
            if not eig:
                rec['detail'] = 'no operator with eigenvalue-moment kernels'
            ev = lc.get('eigen_variant')
            if ev is not None:
                a, b = np.asarray(self.lambda_c[PRIMARY]), np.asarray(self.lambda_c[ev])
                rec['primary_over_eigen_variant_minus_1'] = {
                    'eigen_variant': ev, 'values': (a / b - 1.0).tolist(),
                    'definition': 'Lambda_c^op of the primary over Lambda_c^op of the '
                                  'eigenvalue-moment operator, per replica, minus 1 (reported)'}
            g['lambda_conventions'] = rec
        pk = ident.get('pk')
        if pk is not None:
            w = self._worst('pk_tfm_own', 'max_rel', labels=[PRIMARY])
            g['pk_tfm_own'] = {
                'pass': w[0] <= pk['rtol'], 'max': w[0], 'limit': pk['rtol'],
                'omega_max_rad_s': pk['omega_max'], 'modes': pk['modes'],
                'detectors': pk['detectors'], 'worst': {'replica': w[2]},
                'definition': 'pointwise |K/PK - 1| of the primary, every replica, omega <= '
                              'omega_max; PK with TFM-own parameters (beta_f^op, Lambda_c^op of '
                              'the kernel used) and the matched form',
                'per_operator': per('pk_tfm_own', ('max_rel', 'omega_at_max_rad_s',
                                                   'per_observable_max_rel'))}
        kc = ident.get('kernel_check')
        if kc is not None:
            bands = []
            ok = True
            for i, b in enumerate(kc['bands']):
                vals = {r: row['kernel_check']['bands'][i]['max_rel']
                        for r, row in rows.get(PRIMARY, {}).items()}
                m = _worst_of(vals.values())
                bands.append({'omega_max': b['omega_max'], 'rtol': b['rtol'], 'max_rel': m,
                              'pass': m <= b['rtol'], 'per_replica': vals})
                ok = ok and m <= b['rtol']
            g['kernel_check'] = {
                'pass': ok, 'max': _worst_of(b['max_rel'] / b['rtol'] for b in bands),
                'max_is': 'max over the bands of max_rel / rtol', 'bands': bands,
                'definition': 'binned_moment primary against two_moment built from the '
                              'fixed-source run\'s own moments (shape_source own on the '
                              'fixed-source elements; fallback elements as the primary), '
                              'pointwise |dK|/|K_ref| over every detector and mode, every '
                              'replica, omega <= omega_max',
                'per_replica': {r: row['kernel_check'] for r, row in rows.get(PRIMARY,
                                                                              {}).items()}}
        add = ident.get('additivity')
        if add is not None:
            best = (0.0, None, None, None)
            perop = {}
            for lab, reps in rows.items():
                for r, row in reps.items():
                    for tot, v in row.get('additivity', {}).items():
                        perop.setdefault(lab, {}).setdefault(r, {})[tot] = v['max_rel']
                        if _is_worse(best[0], v['max_rel']):
                            best = (v['max_rel'], lab, r, tot)
            g['additivity'] = {'pass': best[0] <= add['rtol'], 'max': best[0],
                               'limit': add['rtol'],
                               'worst': {'operator': best[1], 'replica': best[2],
                                         'total': best[3]},
                               'partitions': add['partitions'],
                               'definition': _additivity_definition(add['partitions'],
                                                                    self.modes),
                               'per_operator': perop}
        main, main_mesh = self.binding, self.binding_mesh
        if main is None and self.cross_binding is not None:     # only a cross binding
            main, main_mesh = self.cross_binding, self.cross_mesh_name
        if main is not None:
            shares = dict(main.no_kernel_share)
            m = _worst_of(shares.values())
            rec = {
                'pass': m <= ident['no_kernel_share_max'], 'max': m,
                'limit': ident['no_kernel_share_max'], 'per_replica': shares,
                'binding_mesh': main_mesh,
                'definition': self.text['no_kernel_share'] +
                              ' of the fixed-source binding: replica '
                              'production in elements without a fixed-source tally over the '
                              'total (those elements use two_moment from the eigenvalue '
                              'moments); the fallback sensitivity is recorded under '
                              'fallback_sensitivity'}
            extra = []
            if getattr(main, 'is_kernel_set', False):
                rec['per_kernel'] = {kid: dict(mb.no_kernel_share)
                                     for kid, mb in zip(main.member_ids, main.members)}
                extra.append('kernel set: the share on the pooled support (an element '
                             'tallied by any kernel) is gated; each kernel\'s own share is '
                             'reported under per_kernel')
            if main is self.binding and self.cross_binding is not None:
                cb = self.cross_binding
                cs = dict(cb.no_kernel_share)
                cmx = _worst_of(cs.values())
                rec['cross_mesh'] = {'binding_mesh': self.cross_mesh_name, 'max': cmx,
                                     'per_replica': cs}
                if getattr(cb, 'is_kernel_set', False):
                    rec['cross_mesh']['per_kernel'] = {
                        kid: dict(mb.no_kernel_share)
                        for kid, mb in zip(cb.member_ids, cb.members)}
                rec['max'] = _worse(m, cmx)
                rec['pass'] = rec['max'] <= ident['no_kernel_share_max']
                extra.append('the cross-mesh binding (reporting.cross_mesh.fixed_source) is '
                             'gated too: max over both bindings (cross_mesh)')
            elif main is self.cross_binding:
                rec['binding'] = 'reporting.cross_mesh.fixed_source (no source binding)'
            if extra:
                rec['definition'] += '; ' + '; '.join(extra)
            g['no_kernel_share'] = rec
        return g

    # -------------------------------------------------------- reporting
    def _paired_candidates(self, comparison, k_rep, ref_rep, omega, det_ids, mode_ids,
                           floor, shape_source):
        """Paired (same replicas) candidates of K_r against ref_r: Hotelling
        on the per-replica differences (band rule, reported only at R =
        5), the exact floor-disk rule from its QR factor (cov_factor) at
        the band's critical T2, the floor relative to the mean reference."""
        d = np.asarray(k_rep) - np.asarray(ref_rep)
        ref_mean = np.asarray(ref_rep).mean(axis=0)
        band = cmp.hotelling_band(d, np.zeros(d.shape[1:], dtype=complex), omega,
                                  shape_source=shape_source, detectors=det_ids, modes=mode_ids)
        cands = cmp.discrepancy_candidates(
            comparison, ref_mean + band['mean'], ref_mean, omega, detectors=det_ids,
            modes=mode_ids, floor=floor, cov_factor=band['cov_factor'],
            T2_critical=band['T2_critical'])
        brec = {k: band[k] for k in ('R', 'T2_critical', 'gated', 'reported_only_reasons',
                                     'gate_T2_max', 'T2_max_all', 'omega_at_T2_max_all',
                                     'family', 'n_degenerate', 't_gain_max_abs',
                                     't_phase_max_abs')}
        brec['statistic'] = ('paired: one-sample Hotelling T2 of the per-replica differences '
                             'against 0 (same runs)')
        return cands, brec, band

    def _mc_vs_ref(self, comparison, k_rep, ref_rep, det_ids, mode_ids, floor, shape_source,
                   labels):
        """Unpaired and paired comparison of replica kernels with
        replica-dependent references, per band, plus candidates."""
        k_rep, ref_rep = np.asarray(k_rep), np.asarray(ref_rep)
        mean_k, mean_r = k_rep.mean(axis=0), ref_rep.mean(axis=0)
        bs = cmp.band_summary(mean_k, mean_r, self.omega, floor=floor)
        mc = cmp.compare_mc_fields(k_rep, ref_rep, self.omega, labels_a=labels,
                                   labels_b=labels)
        un, pa = mc['unpaired'], mc['paired']
        cands, brec, _ = self._paired_candidates(comparison, k_rep, ref_rep, self.omega,
                                                 det_ids, mode_ids, floor, shape_source)
        ce = cmp.complex_error(mean_k, mean_r)
        out = {'band_summary_of_means': bs,
               'per_observable_per_band': {
                   'max_abs_rel': _per_observable_band_max(np.abs(ce['e']), self.omega,
                                                           det_ids, mode_ids),
                   'max_abs_gain_rel': _per_observable_band_max(
                       np.abs(ce['magnitude_ratio'] - 1.0), self.omega, det_ids, mode_ids),
                   'max_abs_phase_rad': _per_observable_band_max(
                       np.abs(ce['phase_rad']), self.omega, det_ids, mode_ids),
                   'unpaired_z_max': _per_observable_band_max(un['z'], self.omega, det_ids,
                                                              mode_ids),
                   'paired_z_max': (_per_observable_band_max(pa['z'], self.omega, det_ids,
                                                             mode_ids)
                                    if pa.get('defined') else None)},
               'unpaired': {'z_max': un['z_max'], 'n_beyond_k_sigma': un['n_beyond_k_sigma'],
                            'k': un['k'], 'definition': un['definition']},
               'paired': ({'z_max': pa['z_max'], 'definition': pa['definition']}
                          if pa.get('defined') else pa),
               'hotelling_paired': brec, 'floor': floor.record(), 'n_candidates': len(cands)}
        return out, cands

    def _band(self, a: dict, cfg: dict, kernel_term=None):
        """The uncertainty band of the replica mean (the point estimate) per
        point (omega, detector, mode): statistical half-width ``k_stat se``
        (se: the complex standard error of the replica mean,
        ``sqrt(trace(cov_mean))``) plus, at omega strictly above
        ``pooled_bias_above_rad_s``, the systematic term ``|pooled - mean|``
        (the pooled-matrix estimate's departure from the replica mean),
        added linearly. Reported only. Returns (npz arrays, record).

        kernel_term (a kernel set on the source mesh with a
        binned primary): ``{'se_ker', 'kbar', 'ids'}``; the statistical
        half-width is then ``k_stat sqrt(se_rep^2 + se_ker^2)``
        (:data:`msrnoise.tfm.uncertainty.KERNEL_TERM`), se_rep
        the replica se with the pooled kernel. Without it the band is the
        band of the replicas alone."""
        w = self.omega
        k_stat = float(cfg['k_stat'])
        w0 = float(cfg['pooled_bias_above_rad_s'])
        mean, se = a['K_mean'], a['K_se']
        on = w > w0
        if kernel_term is None:
            stat = k_stat * se
        else:
            se_ker = kernel_term['se_ker']
            stat = k_stat * np.sqrt(se ** 2 + se_ker ** 2)
        sys_ = np.where(on[:, None, None], np.abs(a['K_pooled'] - mean), 0.0)
        half = stat + sys_
        amean = np.abs(mean)
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_stat = np.where(amean > 0, stat / np.where(amean > 0, amean, 1.0), np.nan)
            rel_sys = np.where(amean > 0, sys_ / np.where(amean > 0, amean, 1.0), np.nan)
            rel = np.where(amean > 0, half / np.where(amean > 0, amean, 1.0), np.nan)
            ratio = np.where(stat > 0, sys_ / np.where(stat > 0, stat, 1.0), np.nan)
        arrays = {'stats_band_stat_half_width': stat, 'stats_band_sys_half_width': sys_,
                  'stats_band_half_width': half, 'stats_band_rel_half_width': rel,
                  'stats_band_sys_applied': on}
        per = {'rel_stat_half_width': _per_observable_band_max(rel_stat, w, self.det_ids,
                                                               self.mode_ids),
               'rel_sys_half_width': _per_observable_band_max(rel_sys, w, self.det_ids,
                                                              self.mode_ids),
               'rel_half_width': _per_observable_band_max(rel, w, self.det_ids, self.mode_ids),
               'sys_over_stat': _per_observable_band_max(ratio, w, self.det_ids, self.mode_ids)}
        rec = {'point_estimate': 'replica mean (preregistered; unchanged); the pooled-matrix '
                                 'estimate is reported beside it (K_pooled)',
               'definition': f'half-width = {k_stat:g} se + |pooled - mean| for omega > '
                             f'{w0:g} rad/s, {k_stat:g} se at and below; per point (omega, '
                             'detector, mode), in the complex plane (a disk about the replica '
                             'mean); se = complex standard error of the replica mean '
                             '(sqrt(trace(cov_mean))); the systematic term is added linearly '
                             '(not in quadrature: a bias of the replica-mean estimator, not a '
                             'random term)',
               'k_stat': k_stat, 'pooled_bias_above_rad_s': w0, 'combination': 'linear',
               'n_omega_with_systematic': int(on.sum()),
               'omega_with_systematic_rad_s': [float(w[on].min()), float(w[on].max())]
               if on.any() else None,
               'arrays': {'stats_band_stat_half_width': f'{k_stat:g} se',
                          'stats_band_sys_half_width': '|pooled - mean| where omega > '
                                                       f'{w0:g} rad/s, else 0',
                          'stats_band_half_width': 'stat + sys (the band half-width)',
                          'stats_band_rel_half_width': 'half-width / |mean|',
                          'stats_band_sys_applied': 'omega mask of the systematic term'},
               'per_observable_per_band_max': per,
               'per_band_max_over_observables': {
                   key: {lab: (max((v for v in (d[lab] for d in per[key].values())
                                    if v is not None), default=None))
                         for lab, _, _ in BANDS}
                   for key in ('rel_stat_half_width', 'rel_sys_half_width', 'rel_half_width')},
               'used_by': 'reported only: no identity gate, discrepancy candidate or the claim '
                          'band uses it (the claim band compares replica means)',
               'mesh': self.mesh}
        if kernel_term is not None:
            se_ker = kernel_term['se_ker']
            with np.errstate(divide='ignore', invalid='ignore'):
                ker_rep = np.where(se > 0, se_ker / np.where(se > 0, se, 1.0), np.nan)
                rel_ker = np.where(amean > 0, se_ker / np.where(amean > 0, amean, 1.0), np.nan)
            arrays.update(stats_band_se_ker=se_ker, stats_band_se_ker_over_se_rep=ker_rep,
                          stats_band_kernel_K_mean=kernel_term['kbar'],
                          stats_band_kernel_ids=np.array(kernel_term['ids']))
            kper = {'se_ker_over_se_rep': _per_observable_band_max(ker_rep, w, self.det_ids,
                                                                   self.mode_ids),
                    'rel_se_ker': _per_observable_band_max(rel_ker, w, self.det_ids,
                                                           self.mode_ids)}
            rec['definition'] = (
                f'half-width = {k_stat:g} sqrt(se_rep^2 + se_ker^2) + |pooled - mean| for '
                f'omega > {w0:g} rad/s, {k_stat:g} sqrt(se_rep^2 + se_ker^2) at and below; per '
                'point (omega, detector, mode), in the complex plane (a disk about the '
                'replica mean); se_rep = complex standard error of the replica mean with the '
                'pooled kernel (sqrt(trace(cov_mean))); se_ker = the kernel term (kernel '
                'replica set, in quadrature with se_rep); the systematic term is added '
                'linearly (not in quadrature: a bias of the replica-mean estimator, not a '
                'random term)')
            rec['arrays'] = dict(
                rec['arrays'],
                stats_band_stat_half_width=f'{k_stat:g} sqrt(se_rep^2 + se_ker^2)',
                stats_band_se_ker=('se_ker: ' + kernel_term['se_ker_definition']
                                   if 'se_ker_definition' in kernel_term else
                                   'se_ker: sqrt(sum_kappa |Kbar_kappa - mean Kbar|^2 / '
                                   '(n_kappa (n_kappa - 1)))'),
                stats_band_se_ker_over_se_rep='se_ker / se_rep',
                stats_band_kernel_K_mean='Kbar_kappa (kernel, omega, detector, mode): the '
                                         'replica mean of K with kernel kappa alone',
                stats_band_kernel_ids='the kernels (axis 0 of stats_band_kernel_K_mean)')
            rec['kernel_term'] = dict(
                kernel_term.get('term_record') or KERNEL_TERM, n_kernels=len(kernel_term['ids']),
                kernel_ids=kernel_term['ids'],
                set_id=kernel_term.get('set_id'), kernel_combination='quadrature',
                point_kernel='the pooled kernel (histories-weighted mean of the kernels; '
                             'K_mean, se_rep and the claim band use it)',
                per_observable_per_band_max=kper,
                per_band_max_over_observables={
                    key: {lab: (max((v for v in (d[lab] for d in kper[key].values())
                                     if v is not None), default=None))
                          for lab, _, _ in BANDS} for key in kper})
        return arrays, rec

    def _kt2(self, kernel_set: dict, se_ker) -> tuple:
        """The comparison of half pools for every split of the kernel set into
        halves (kernel_term jackknife): (record, npz arrays). A reported value and no test;
        the record gives the ceiling of the ratio and whether ``k`` lies below it."""
        w = self.omega
        ceiling = tfm.uncertainty.kt2_ratio_ceiling(len(kernel_set['ids']))
        ids = list(kernel_set['half_ids'])
        hbar = np.asarray(kernel_set['half_K']).mean(axis=1)
        rows, fracs, meets = [], [], []
        for h1, h2 in kernel_set['splits']:
            st = tfm.kt2_halves(hbar[ids.index(h1)], hbar[ids.index(h2)], se_ker, w)
            fracs.append(st['fraction'])
            meets.append(st['meets'])
            rows.append({'halves': [h1, h2], 'n_points_above': st['n_points'],
                         'fraction_per_observable': {
                             f'{d}/{m}': float(st['fraction'][j, i])
                             for j, d in enumerate(self.det_ids)
                             for i, m in enumerate(self.mode_ids)},
                         'meets_per_observable': {
                             f'{d}/{m}': bool(st['meets'][j, i])
                             for j, d in enumerate(self.det_ids)
                             for i, m in enumerate(self.mode_ids)},
                         'max_ratio_above_per_observable': {
                             f'{d}/{m}': float(st['max_ratio_above'][j, i])
                             for j, d in enumerate(self.det_ids)
                             for i, m in enumerate(self.mode_ids)},
                         'all_meet': bool(np.all(st['meets']))})
        rec = {'definition': (
                   'per split of the kernels into halves H1, H2 (every split, n/2 kernels '
                   'each) and per observable (detector, mode): the fraction of the grid points '
                   f'with omega > {tfm.uncertainty.KT2_OMEGA_MIN_RAD_S:g} rad/s where '
                   f'|K_H1 - K_H2| <= {tfm.uncertainty.KT2_K:g} se_ker, K_H the replica mean '
                   'with the pooled kernel of the half, se_ker the jackknife kernel term of '
                   f'the whole set; meets: fraction >= {tfm.uncertainty.KT2_FRACTION:g}'),
               'omega_min_rad_s': tfm.uncertainty.KT2_OMEGA_MIN_RAD_S,
               'k': tfm.uncertainty.KT2_K, 'fraction_min': tfm.uncertainty.KT2_FRACTION,
               'splits': rows, 'all_splits_meet': bool(all(r['all_meet'] for r in rows)),
               'ratio_ceiling': ceiling,
               'can_fail': bool(tfm.uncertainty.KT2_K < ceiling),
               'ratio_ceiling_definition': (
                   'the largest |K_H1 - K_H2| / se_ker that n kernels can give, 2 sqrt(n - 1), '
                   'where K of a pool is the mean of one term per kernel, up to an offset '
                   'common to the pools of one size; K is not linear in the kernels, so in a '
                   'run this holds approximately. can_fail: k < ratio_ceiling; where it is '
                   'false, meeting the fraction says nothing about the kernels'),
               'used_by': 'reported only: a value with its ceiling, no test'}
        arrays = {'kt2_fraction': np.array(fracs), 'kt2_meets': np.array(meets),
                  'kt2_splits': np.array([list(x) for x in kernel_set['splits']]),
                  'kernel_set_half_K_mean': hbar}
        return rec, arrays

    def _kernel_set_record(self, kernel_set: dict, prim, se_ker, kernel_term=None) -> dict:
        """The per-kernel record of a source-mesh kernel set:
        the per-kernel identity rows and kernel checks (reported; the gates use
        the pooled kernel), each kernel's replica mean against the pooled
        kernel's (the kernel spread) and se_ker relative to |mean|."""
        w = self.omega
        ids = list(kernel_set['ids'])
        kbar = np.asarray(kernel_set['K']).mean(axis=1)
        pmean = np.asarray(prim).mean(axis=0)
        spread = tfm.systematic_spread(dict({'pooled_kernel': pmean},
                                            **{f'kernel_{kid}': kbar[i]
                                               for i, kid in enumerate(ids)}),
                                       'pooled_kernel', omega=w, bands=BANDS)
        amean = np.abs(pmean)
        with np.errstate(divide='ignore', invalid='ignore'):
            rel_ker = np.where(amean > 0, se_ker / np.where(amean > 0, amean, 1.0), np.nan)
        out = {'set_id': kernel_set.get('set_id'), 'kernel_ids': ids,
               'kernels': kernel_set['records'],
               'definition': 'the primary operator with each kernel of the set alone (same '
                             'operator configuration, every replica): K_kernel[kappa, replica, '
                             'omega, detector, mode] (npz kernel_set_K); Kbar_kappa its replica '
                             'mean. The identity gates, the kernel check, the band\'s point estimate '
                             'and the claim band use the pooled kernel; these per-kernel values '
                             'are reported only',
               'kernel_mean_vs_pooled_kernel_mean': _strip(spread),
               'se_ker_definition': (kernel_term or {}).get('se_ker_definition',
                                                            KERNEL_TERM['treatment']),
               'rel_se_ker_per_observable_per_band': _per_observable_band_max(
                   rel_ker, w, self.det_ids, self.mode_ids),
               'backward_error_max': kernel_set['backward_error_max']}
        if self.kernel_rows:
            out['identity_per_kernel'] = self.kernel_rows
        kc = (self.ident or {}).get('kernel_check')
        if kc is not None and self.kernel_rows:
            per = {}
            for kid, rows in self.kernel_rows.items():
                reps = rows.get(PRIMARY, {})
                per[kid] = [{'omega_max': b['omega_max'], 'rtol': b['rtol'],
                             'max_rel': _worst_of(r['kernel_check']['bands'][i]['max_rel']
                                                  for r in reps.values()),
                             'per_replica': {lab: r['kernel_check']['bands'][i]['max_rel']
                                             for lab, r in reps.items()}}
                            for i, b in enumerate(kc['bands'])]
            out['kernel_check_per_kernel'] = per
        if self.kernel_lambda_c:
            out['Lambda_c_op_s_per_kernel'] = {kid: list(v)
                                               for kid, v in self.kernel_lambda_c.items()}
        if (kernel_term or {}).get('loo_ids') is not None:
            out['jackknife'] = {'loo_ids': kernel_term['loo_ids'],
                                'definition': KERNEL_TERM_JACKKNIFE['treatment']}
            if kernel_set.get('half_ids'):
                out['kt2_halves'], self._kt2_arrays = self._kt2(kernel_set, se_ker)
            else:
                out['kt2_halves'] = ('not defined: an odd number of kernels has no split into '
                                     'halves')
        return out

    def finish(self, k_by_label: dict, stats_rk=None, cross=None, labels=None,
               kernel_set=None) -> dict:
        """Gates, records and npz arrays. k_by_label: label -> K (R, omega,
        det, mode); stats_rk: the primary's ReplicaKernels with the pooled
        and leave-one-out estimates (or None); cross: the cross-mesh
        ReplicaKernels (or None); labels: replica labels; kernel_set:
        the per-kernel evaluation of the primary on a source-mesh
        kernel set, ``{'ids', 'set_id', 'K' (kernel, replica, omega, det,
        mode), 'records', 'backward_error_max'}`` (or None)."""
        rep = self.rep
        arrays = {}                    # the npz 'applicability' is written by run_tfm
        records = {'applicability': self.applicability}
        cands = []
        w = self.omega
        mesh = self.mesh
        prim = np.asarray(k_by_label[PRIMARY])
        shape_src = self.case['operator']['shape_source']
        kernel_term = None
        if kernel_set is not None:
            kbar = np.asarray(kernel_set['K']).mean(axis=1)
            kernel_term = {'se_ker': kernel_set_se(kbar), 'kbar': kbar,
                           'ids': list(kernel_set['ids']), 'set_id': kernel_set.get('set_id')}
            if kernel_set.get('term_record') is not None:      # a delayed-column set
                kernel_term['term_record'] = kernel_set['term_record']
            if kernel_set.get('term_record_name') == 'jackknife':
                loo_bar = np.asarray(kernel_set['loo_K']).mean(axis=1)
                kernel_term.update(se_ker=kernel_jackknife_se(loo_bar), loo_bar=loo_bar,
                                   loo_ids=list(kernel_set['loo_ids']),
                                   term_record=KERNEL_TERM_JACKKNIFE,
                                   se_ker_definition=KERNEL_TERM_JACKKNIFE['treatment'])
            records['kernel_set'] = self._kernel_set_record(kernel_set, prim,
                                                            kernel_term['se_ker'],
                                                            kernel_term)
            if getattr(self, '_kt2_arrays', None) is not None:
                arrays.update(self._kt2_arrays)
            if 'loo_bar' in kernel_term:
                arrays['kernel_set_loo_K_mean'] = kernel_term['loo_bar']
            if self.kernel_kc:
                arrays['kernel_set_kernel_check_K'] = np.array(
                    [self.kernel_kc[kid] for kid in kernel_term['ids']])
        if self.flow:              # the flowing operators' flow checks
            records['flow_checks'] = {lab: reps for lab, reps in self.rows.items()}
        elif self.dc:              # the replaced-column operators' checks
            records['delayed_columns_checks'] = {lab: reps for lab, reps in self.rows.items()}
        elif self.ident is not None:
            records['identity'] = {lab: reps for lab, reps in self.rows.items()}
            if self.prim['kc']:
                arrays['kernel_check_K'] = np.array(self.prim['kc'])
        # ---- PK -------------------------------------------------------------
        pk = rep.get('pk')
        if pk is not None and self.prim['pk_own']:
            fl = cmp.Floor(**pk['floor'])
            ksel = self._sel(prim, pk['detectors'], pk['modes'])
            own = np.array(self.prim['pk_own'])
            arrays['pk_own_K'] = own
            out = {'modes': pk['modes'], 'detectors': pk['detectors'],
                   'parameters': self.prim['pk_params']}
            out['tfm_own'], c = self._mc_vs_ref(f'{mesh}:pk_tfm_own', ksel, own,
                                                pk['detectors'], pk['modes'], fl, shape_src,
                                                labels)
            cands += c
            if self.prim['pk_ifp']:
                ifp = np.array(self.prim['pk_ifp'])
                arrays['pk_ifp_K'] = ifp
                out['ifp'], c = self._mc_vs_ref(f'{mesh}:pk_ifp', ksel, ifp, pk['detectors'],
                                                pk['modes'], fl, shape_src, labels)
                cands += c
            if self.prim['pk_worth']:
                worth = np.array(self.prim['pk_worth'])
                arrays['pk_worth_K'] = worth
                kreg = self._sel(prim, pk['detectors'], pk['regional_modes'])
                out['worth_weighted_regional'], c = self._mc_vs_ref(
                    f'{mesh}:pk_worth', kreg, worth, pk['detectors'], pk['regional_modes'], fl,
                    shape_src, labels)
                out['worth_weighted_regional']['modes'] = pk['regional_modes']
                cands += c
            # scalars against IFP: beta and Lambda_c (MC vs MC: unpaired 2 sigma, paired)
            scs = self.prim['scalars']
            if scs and 'beta_ifp' in scs[0]:
                out['scalars'] = {}
                for name, a_key, b_key in (('beta', 'beta_op', 'beta_ifp'),
                                           ('Lambda_c', 'Lambda_c_op_s', 'Lambda_c_ifp_s')):
                    a = np.array([s[a_key] for s in scs])
                    b = np.array([s[b_key] for s in scs])
                    st = cmp.scalar_mc_vs_mc(a, b, labels_a=labels, labels_b=labels,
                                             name=f'{name}_tfm_own_vs_ifp')
                    st['values_tfm_own'] = a.tolist()
                    st['values_ifp'] = b.tolist()
                    out['scalars'][name] = st
                    cands += cmp.scalar_candidate(f'{mesh}:pk_ifp', name, st['value'],
                                                  st['reference'], se=st['sigma'],
                                                  critical=cmp.TWO_SIGMA, floor=fl)
            records['pk'] = out
        # ---- systematics ----------------------------------------------------
        sysrec = {}
        for s in rep.get('systematics', []):
            ref_lab = s.get('reference', PRIMARY)
            means = {ref_lab: np.asarray(k_by_label[ref_lab]).mean(axis=0)}
            for v in s['variants']:
                means[v] = np.asarray(k_by_label[v]).mean(axis=0)
            spread = tfm.systematic_spread(means, ref_lab, omega=w, bands=BANDS)
            per = {}
            for v in s['variants']:
                ce = cmp.complex_error(means[v], means[ref_lab])
                per[v] = {'max_abs_gain_rel': _per_observable_band_max(
                    np.abs(ce['magnitude_ratio'] - 1.0), w, self.det_ids, self.mode_ids),
                    'max_abs_phase_rad': _per_observable_band_max(
                        np.abs(ce['phase_rad']), w, self.det_ids, self.mode_ids)}
            sysrec[s['id']] = {'reference': ref_lab, 'variants': s['variants'],
                               'spread': _strip(spread), 'per_observable': per,
                               'folded_into_sigma': False}
            arrays[f'systematic_{s["id"]}_per_omega_rel_absmax'] = np.array(
                [spread['variants'][v]['per_omega_rel_absmax'] for v in s['variants']])
        if self.prim['kc'] and self.ident is not None:
            ev = (self.ident.get('lambda_conventions') or {}).get('eigen_variant')
            if ev is not None and ev in k_by_label:
                kc_mean = np.mean(self.prim['kc'], axis=0)
                ev_mean = np.asarray(k_by_label[ev]).mean(axis=0)
                spread = tfm.systematic_spread({'fixed_source_two_moment': kc_mean, ev: ev_mean},
                                               'fixed_source_two_moment', omega=w, bands=BANDS)
                sysrec['eigen_vs_fixed_source_moments'] = {
                    'reference': 'fixed_source_two_moment (kernel check operator)',
                    'variant': ev, 'spread': _strip(spread),
                    'definition': 'two_moment from the eigenvalue moments against two_moment '
                                  'from the fixed-source run\'s moments (same operator '
                                  'otherwise), replica means', 'folded_into_sigma': False}
            pmean = prim.mean(axis=0)
            spread = tfm.systematic_spread({'binned_moment': pmean, 'fixed_source_two_moment':
                                            np.mean(self.prim['kc'], axis=0)}, 'binned_moment',
                                           omega=w, bands=BANDS)
            sysrec['binned_moment_vs_fixed_source_two_moment'] = {
                'spread': _strip(spread), 'folded_into_sigma': False,
                'definition': 'kernel form on the fixed-source elements: the gated kernel '
                              'check, replica means over the whole grid'}
        if sysrec:
            records['systematics'] = sysrec
        # ---- cross mesh and the claim band -----------------------------------
        cm = rep.get('cross_mesh')
        if cm is not None and cross is not None:
            kx = np.asarray(cross.K)
            ksel = self._sel(prim, cm['detectors'], cm['modes'])
            arrays['cross_mesh_K'] = kx
            fl = cmp.Floor(**cm['floor'])
            out, c = self._mc_vs_ref(f'{mesh}:cross_mesh_{cm["id"]}', kx, ksel, cm['detectors'],
                                     cm['modes'], fl, cm['operator']['shape_source'], labels)
            cands += c
            out.update(mesh=cm['mesh'], operator=cm['operator'], modes=cm['modes'],
                       detectors=cm['detectors'],
                       definition=f'theta = {cm["mesh"]} ({cm["operator"]["kernel_policy"]}), '
                                  f'reference = {mesh} primary '
                                  f'({self.case["operator"]["kernel_policy"]}); same replicas '
                                  '(paired)',
                       replicas=[dict(r, replica=lab) for lab, r in cross.records.get(
                           'replicas', {}).items()])
            if self.cross_binding is not None:      # the cross binding
                cb = self.cross_binding
                cfs = cm['fixed_source']
                out['fixed_source'] = {
                    'id': cfs['id'], 'mesh': cm['mesh'], 'kernel': cb.kernel.label,
                    'kernel_set': ([k['id'] for k in cfs['replicas']]
                                   if 'replicas' in cfs else None),
                    'used_by': 'the cross-mesh operator only (reporting.cross_mesh.'
                               'fixed_source); the primary, the variants and the '
                               'kernel check never see it',
                    'binding_record': 'manifest inputs.cross_mesh_fixed_source'}
            # scalars: Lambda_c^op and beta^op across meshes
            sc_x = cross.scalars
            sc_p = self.prim['scalars']
            out['scalars'] = {}
            for name, key, pkey in (('Lambda_c', 'Lambda_c_op_s', 'Lambda_c_op_s'),
                                    ('beta', 'beta_op', 'beta_op'), ('k', 'k', 'k')):
                a = np.asarray(sc_x[key]['replicas'], dtype=float)
                b = np.array([s[pkey] for s in sc_p])
                st = cmp.scalar_mc_vs_mc(a, b, labels_a=labels, labels_b=labels,
                                         name=f'{name}_{cm["mesh"]}_vs_{mesh}')
                st['values_cross'] = a.tolist()
                st['values_primary'] = b.tolist()
                out['scalars'][name] = st
                cands += cmp.scalar_candidate(f'{mesh}:cross_mesh_{cm["id"]}', name, st['value'],
                                              st['reference'], se=st['sigma'],
                                              critical=cmp.TWO_SIGMA, floor=fl)
            cr = rep.get('claim_rule')
            if cr is not None:
                cb = vf.claim_band(kx.mean(axis=0), ksel.mean(axis=0), w,
                                   gain_max=cr['gain_max'], phase_max=cr['phase_max_rad'],
                                   detectors=cm['detectors'], modes=cm['modes'], bands=BANDS)
                arrays['claim_claimed'] = cb['claimed']
                arrays['claim_gain_spread'] = cb['gain_spread']
                arrays['claim_phase_spread'] = cb['phase_spread']
                # per replica: the same rule replica by replica (how stable the band is)
                per_rep = [vf.claim_band(kx[r], ksel[r], w, gain_max=cr['gain_max'],
                                         phase_max=cr['phase_max_rad'],
                                         detectors=cm['detectors'], modes=cm['modes'])
                           for r in range(kx.shape[0])]
                out['claim_band'] = dict(
                    _strip(cb), operands=f'replica means: {cm["mesh"]} '
                                         f'{cm["operator"]["kernel_policy"]} against {mesh} '
                                         f'{self.case["operator"]["kernel_policy"]}',
                    per_replica_intervals_rad_s={labels[r]: p['claimed_intervals_rad_s']
                                                 for r, p in enumerate(per_rep)},
                    claimed_omega_rad_s=w[cb['claimed']].tolist())
            records['cross_mesh'] = out
        # ---- statistics -------------------------------------------------------
        if stats_rk is not None:
            unc = tfm.kernel_uncertainty(stats_rk)
            for k, v in unc['arrays'].items():
                arrays[f'stats_{k}'] = v
            srec = unc['record']
            a = unc['arrays']
            if 'K_pooled' in a:
                mean, se = a['K_mean'], a['K_se']
                with np.errstate(divide='ignore', invalid='ignore'):
                    rel = np.abs(a['K_pooled'] - mean) / np.abs(mean)
                srec['pooled_vs_mean_per_band'] = {
                    'over_se': _per_observable_band_max(a['K_pooled_minus_mean_over_se'], w,
                                                        self.det_ids, self.mode_ids),
                    'relative': _per_observable_band_max(rel, w, self.det_ids, self.mode_ids),
                    'n_flagged_per_band': {lab: int(a['K_bias_flag'][cmp.band_mask(w, lo, hi)]
                                                    .sum()) for lab, lo, hi in BANDS}}
                if 'K_jackknife_bias' in a:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        jrel = np.abs(a['K_jackknife_bias']) / np.abs(mean)
                        jse = a['K_jackknife_se'] / se
                    srec['jackknife_per_band'] = {
                        'abs_bias_relative': _per_observable_band_max(jrel, w, self.det_ids,
                                                                      self.mode_ids),
                        'se_ratio_jackknife_over_replica': _per_observable_band_max(
                            jse, w, self.det_ids, self.mode_ids)}
                band_cfg = rep['statistics'].get('band')
                if band_cfg is not None:
                    band_arrays, srec['band'] = self._band(a, band_cfg,
                                                           kernel_term=kernel_term)
                    arrays.update(band_arrays)
            records['statistics'] = srec
        # ---- spatial ----------------------------------------------------------
        if self.prim['spatial']:
            ks = np.array(self.prim['spatial'])           # (R, omega, bin, mode)
            fs_ = tfm.field_stats(ks)
            arrays['spatial_K'] = ks
            for k, v in fs_.arrays('spatial_').items():
                arrays[k] = v
            rs = fs_.record()
            records['spatial'] = {'detector': 'births per mesh bin (every bin; 0 where no '
                                              'birth state)', 'modes': rep['spatial']['modes'],
                                  'axes': ['replica', 'omega', 'bin', 'mode'],
                                  'n_bins': int(ks.shape[2]), 'field': _strip(rs),
                                  'backward_error_max': _worst_of(self.prim.get('spatial_be', [0.0]))}
        # ---- static products ---------------------------------------------------
        if self.prim['static']:
            st = self.prim['static']
            keys = ('births_per_bin', 'fission_source', 'production_per_bin',
                    'delayed_born_births_per_bin', 'precursors_per_bin',
                    'births_per_group_and_bin')
            srec = {'units': st[0]['units'],
                    'k': {'values': [s['k'] for s in st]},
                    'sum_M': {'values': [s['sum_M'] for s in st]},
                    'k_over_sum_M_minus_1': {'values': [s['k_over_sum_M_minus_1'] for s in st]}}
            for k in keys:
                v = np.array([s[k] for s in st])
                arrays[f'static_{k}'] = v
                m = v.mean(axis=0)
                sd = v.std(axis=0, ddof=1) if v.shape[0] > 1 else np.zeros_like(m)
                with np.errstate(divide='ignore', invalid='ignore'):
                    rel = np.where(m > 0, sd / np.where(m > 0, m, 1.0), np.nan)
                srec[k] = {'shape': list(v.shape), 'total_mean': float(m.sum()),
                           'rel_sd_production_weighted': float(np.nansum(rel * m) / m.sum())
                           if m.sum() > 0 else None}
            for k in ('k', 'sum_M', 'k_over_sum_M_minus_1'):
                vals = np.array(srec[k]['values'])
                srec[k].update(mean=float(vals.mean()),
                               sd=float(vals.std(ddof=1)) if vals.size > 1 else None)
            srec['note'] = ('production per bin is a local-power proxy: watts need kappa-'
                            'Sigma_f, which the exports do not carry')
            records['static_products'] = srec
        # ---- wp5: comparison with RAPID (reported only; no candidate) -------
        if self.wp5 is not None:
            records['wp5'], wp_arrays = self._wp5_finish(prim, arrays.get('claim_claimed'),
                                                         labels)
            arrays.update(wp_arrays)
        # ---- candidates and the register ---------------------------------------
        records['candidates'] = cands
        gates = self.flow_gates() if self.flow else self.dc_gates() if self.dc else self.gates()
        reg = rep.get('register')
        if reg is not None or cands:
            register = None
            if reg is not None:
                register = cmp.load_register(reg['resolved_path'], reg['sha256'])
            rc = cmp.reconcile(cands, register,
                               require_registered=bool(reg and reg['require_registered']))
            records['register'] = rc
            if reg is not None and reg['require_registered']:
                gates['discrepancy_register'] = {
                    'pass': rc['passed'], 'max': float(len(rc['unregistered'])),
                    'max_is': 'number of unregistered candidates', 'limit': 0.0,
                    'n_candidates': rc['n_candidates'], 'unregistered': rc['unregistered'],
                    'definition': 'every discrepancy candidate (floor plus the gate '
                                  'statistic) registered by an open or explained entry of '
                                  'the pinned register'}
        return {'gates': gates, 'records': records, 'arrays': arrays}
