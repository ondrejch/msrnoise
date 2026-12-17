"""WP5 comparability: RAPID-comparable scalars and the RAPID-slow variant
(TFM-C P8a; card TASK-20261002-02, P8 addendum 2026-10-10 and the owner's
OQ-P8 answers of 2026-10-11). Everything here is **reported only**: no V6
gate, discrepancy candidate, register entry or claim band uses it
(:data:`USED_BY`).

Blocks (:func:`operator_blocks`). On a pooled-grouping operator (states
group-major: prompt-born first, then delayed-born, ``op.off``) the
unnormalized ``K0 = sum_i G_i`` has four blocks, assembled from the
operator's per-type entries (type 0 gives K0's prompt rows bit for bit):

* ``A_pp = K0[p, p]``: prompt production by prompt-born births;
* ``A_pd = K0[p, d]``: prompt production by delayed-born births;
* ``A_dp = K0[d, p]``, ``A_dd = K0[d, d]``: the delayed production of every
  family.

They are tRAPID's ``A_xy`` (x produced, y the source) and Laureau's
``G_{chi_y nu_x}``, conditional per birth.

Scalars (:func:`rapid_scalars`; definitions and locators in
:data:`WP5_DEFINITIONS`). ``k`` is the operator's Perron root; P and P* are
the right and left Perron vectors of A_pp (``operator.perron``: sum P = 1,
P*^T P = 1) with root ``k_p``; D the Perron vector of A_pd with root ``k_d``
(defined only when the prompt-born and delayed-born active bin sets are
equal). ``beta_prompt_method = 1 - k_p/k`` (tRAPID Eq. (19)); ``l_eff`` the
importance- and production-weighted mean of the type-0 declared element
means T_0 over the pp entries, ``P*^T (A_pp o T_0) P / P*^T A_pp P``
(reading R-a, Laureau Eq. (1)); ``Lambda_eff = l_eff/k_p`` (tRAPID Eq. (21));
``alpha = -beta_prompt_method/Lambda_eff`` (tRAPID Eq. (22)). Each comes with
its counterpart in our conventions and in IFP's, and the k_d resolution
flag: ``k_d_resolved`` when the participation ratio ``(sum v)^2/sum v^2`` of
D is at least :data:`K_D_RESOLUTION_RATIO` (0.5) times that of P. The k_d of
record (owner OQ-P8-5, "pooled value of record") is the pooled-matrix k_d
where the pooled-matrix operator's own flag says resolved; the replica mean,
its localization flag and the per-replica values are reported beside it
(:func:`summarize`).

The RAPID-slow variant (:func:`rapid_slow_operator`, :class:`RapidSlowOperator`;
tRAPID Eqs. (41)-(44), PNE Eq. (5), Laureau Eqs. (2)-(3)):

    K_slow(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F^(h)(s),

``F^(prompt-born)(s) = 1/(1 + s l_eff)`` for every production type i and
``F^(delayed-born)(s) = 1``. It is a derived operator: the same G, k, x0,
psi, decay constants and H_i, modes and detectors as the primary, its type
blocks split by the column's born group, each sub-block with its own kernel
(:func:`kernels.exponential <msrnoise.tfm.kernels.exponential>` with mean
l_eff, :class:`~msrnoise.tfm.kernels.Instantaneous`, or the primary's
element kernel object with its subset of ``kidx`` for the partial flavors
of :data:`RAPID_SLOW_FLAVORS`). Production detectors count production at
the fission instant through F^(h) (RAPID's ``A S_p``). The primary is never
modified; the derived operator has its own evaluation caches, takes
``G_x0()`` per production type from the primary's blocks, and carries no
absorption data (absorption modes and detectors are refused on it).
:func:`msrnoise.tfm.solve` and
:func:`msrnoise.tfm.verification.complex_step_residue` take it unchanged.

Refusals. Every entry point that takes a primary operator (:func:`operator_blocks`,
:func:`rapid_scalars`, :func:`rapid_slow_operator`, :func:`overflow_sensitivity`,
:func:`evaluate_replica`) raises ValueError unless it is pooled, critical and
``delayed_kernel='element'`` (:data:`PRIMARY_RULE`), and :func:`evaluate_replica` also
refuses absorption modes and detectors and ``production_kinetics`` detectors: the
loader's ``reporting.wp5`` rules (``config._tfm_p5_blocks``), so a library call cannot
run outside the definitions. The loader's other rules are configuration-level (ids,
schema; a manufactured source refuses ``reporting`` altogether) and have no operator
counterpart.

Identities W1-W5 (:data:`IDENTITY_LIMITS`; a broken one raises TFMDataError
naming it with its value and limit) and the consistency bound C1 (recorded,
never raised) are evaluated by :func:`rapid_scalars` and
:func:`evaluate_replica`. The informative band (:func:`informative_band`)
is the OD-3 claim rule (:func:`msrnoise.tfm.verification.claim_band`) on
the replica means of a slow flavor against the primary, with its headline
the contiguous informative run containing 0.01 rad/s. The overflow-bin
sensitivity (:func:`overflow_sensitivity`) re-reads l_eff from the
fixed-source histograms with tRAPID Eq. (36) midpoint means in four
readings of the bins at and above RAPID's overflow edge.

Pure numpy/scipy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import numpy as np

from . import kernels as kn
from .compare import DEFAULT_BANDS, band_mask, pk_parameters_ifp, pk_parameters_tfm_own, \
    pk_reference
from .frequency import solve
from .layout import TFMDataError
from .operator import K0_DENSE_MAX, TFMOperator, TypeBlock, perron
from .verification import COMPLEX_STEP_H, claim_band, complex_step_residue

APPLICABILITY = 'solid_fuel_workflow_verification'
HEADLINE_CASE = 'the R1 case of record'   # the case the rapid_slow headline names (OQ-P8-4)
USED_BY = ('reported only: no V6 gate, discrepancy candidate, register entry or claim band '
           'uses it')
L_EFF_READING = 'R-a (Laureau Eq. (1))'
PROMPT_BORN_FORMS = ('exponential', 'element')
DELAYED_BORN_FORMS = ('instantaneous', 'element')
RAPID_SLOW_FLAVORS = {
    'rapid_slow': {'prompt_born': 'exponential', 'delayed_born': 'instantaneous'},
    'rapid_slow_prompt_only': {'prompt_born': 'exponential', 'delayed_born': 'element'},
    'rapid_slow_delayed_only': {'prompt_born': 'element', 'delayed_born': 'instantaneous'},
}
IDENTITY_LIMITS = {'W1': 1e-12, 'W2_bound_rtol': 1e-12, 'W3a': 1e-12, 'W3b': 1e-10,
                   'W3c': 1e-12, 'W4': 1e-12}
C1_LIMIT = 1e-3
K_D_RESOLUTION_RATIO = 0.5
INFORMATIVE_ANCHOR_RAD_S = 1e-2
EDGE_RTOL = 1e-12                # an omega or time edge "equal" to a declared value
_CHUNK = 65536                   # histogram rows gathered at a time (overflow sensitivity)

_LOC = {
    'tRAPID': 'Mascolino and Haghighat, NSE 198:592 (2024)',
    'PNE': 'Mascolino et al., PNE 176:105391 (2024)',
    'Laureau': 'Laureau et al., NED 316:112 (2017)',
}
WP5_DEFINITIONS = {
    'blocks': {
        'definition': 'unnormalized K0 = sum_i G_i in its state order (prompt-born states first, '
                      'then delayed-born): A_pp = K0[p, p], A_pd = K0[p, d], A_dp = K0[d, p], '
                      'A_dd = K0[d, d] (A_xy: x produced, y the source; Laureau G_{chi_y nu_x}), '
                      'assembled from the per-type entries',
        'locator': 'tRAPID Eq. (12), p. 596; Laureau section 2.2, p. 113'},
    'k': {'definition': 'Perron root of K0 (two-sided Rayleigh quotient, operator.perron)',
          'locator': 'tRAPID Eq. (12), p. 596', 'beside': ['k_combined_ifp']},
    'k_p': {'definition': 'rho(A_pp), with the right and left Perron vectors P, P* (sum P = 1, '
                          'P*^T P = 1)',
            'locator': 'tRAPID Eq. (13), p. 596; PNE Eq. (2), p. 3; Laureau section 2.3, p. 113'},
    'k_d': {'definition': 'rho(A_pd) with its Perron vector D, defined only when the prompt-born '
                          'and delayed-born active bin sets are equal; resolution flag: resolved '
                          'when the participation ratio (sum v)^2 / sum v^2 of D is >= '
                          f'{K_D_RESOLUTION_RATIO:g} x that of P',
            'locator': 'tRAPID Eq. (14), p. 596 (the text after it says A_pd; one sentence before '
                       'says A_dp)',
            'beside': ['k_d_prompt_shape'],
            'of_record': 'the pooled-matrix k_d where the pooled-matrix operator\'s own flag says '
                         'resolved (owner OQ-P8-5, 2026-10-11); otherwise no k_d of record; the '
                         'replica mean, its localization flag and the per-replica values '
                         'beside it'},
    'k_d_prompt_shape': {'definition': 'P*^T A_pd P / P*^T P (ours, not tRAPID\'s)',
                         'locator': 'card P8 addendum (ours)'},
    'beta_prompt_method': {'definition': '1 - k_p/k',
                           'locator': 'tRAPID Eq. (19), p. 597; PNE Eq. (4), p. 3',
                           'beside': ['beta_op', 'beta_p3', 'beta_ifp']},
    'beta_op': {'definition': 'psi^T G_d x0 / k (the importance-weighted form named after tRAPID '
                              'Eq. (19), with our pooled importance; tRAPID\'s S*, Eq. (35), is '
                              'type-blind)',
                'locator': 'operator convention (TFMOperator.parameters)'},
    'beta_p3': {'definition': 'tools/tfm_b_p3.resolved_parameters (P3 convention)',
                'locator': 'TFMOperator.p3_parameters'},
    'beta_ifp': {'definition': 'beta_IFP = ifp_beta_num / ifp_denom (OpenMC IFP)',
                 'locator': 'compare.pk_parameters_ifp'},
    'l_eff_s': {'definition': 'P*^T (A_pp o T_0) P / P*^T A_pp P (reading R-a): the importance- '
                              'and production-weighted mean of the type-0 declared element means '
                              'T_0 = -F_0\'(0) over the pp entries',
                'locator': 'Laureau Eq. (1), p. 113; tRAPID Eqs. (20), (37), pp. 598, 601, read '
                           'as normalized', 'reading': L_EFF_READING,
                'beside': ['Lambda_c_op_s']},
    'l_eff_eq20_production_weighted_s': {
        'definition': 'P*^T (A_pp o T_0) P / P*^T P = k_p l_eff (reading R-b)',
        'locator': 'tRAPID Eq. (20), p. 598, with T_pp = A_pp o tau'},
    'l_eff_eq37_as_printed_s': {
        'definition': 'P*^T T_0 P / P*^T P with T_0 = 0 where A_pp = 0 (reading R-c; not a mean)',
        'locator': 'tRAPID Eq. (37), p. 601; PNE Eq. (6), p. 4'},
    'Lambda_c_op_s': {'definition': 'psi^T (sum_i G_i o T_i) x0 / k (all types and born groups)',
                      'locator': 'operator convention (TFMOperator.parameters)'},
    'Lambda_eff_rapid_s': {'definition': 'l_eff / k_p',
                           'locator': 'tRAPID Eq. (21), p. 598; PNE Eq. (7), p. 4',
                           'beside': ['Lambda_c_op_over_k_s', 'Lambda_TFM_p3_s',
                                      'Lambda_c_op_over_k_p_s', 'Lambda_ifp_s']},
    'Lambda_c_op_over_k_s': {'definition': 'Lambda_c^op / k', 'locator': 'ours'},
    'Lambda_TFM_p3_s': {'definition': 'P3-convention Lambda_TFM',
                        'locator': 'TFMOperator.p3_parameters'},
    'Lambda_c_op_over_k_p_s': {'definition': 'Lambda_c^op / k_p', 'locator': 'ours'},
    'Lambda_ifp_s': {'definition': 'Lambda_IFP = ifp_time_num / (ifp_denom k_combined)',
                     'locator': 'compare.pk_parameters_ifp'},
    'alpha_rapid_per_s': {'definition': '-beta_prompt_method / Lambda_eff_rapid',
                          'locator': 'tRAPID Eq. (22), p. 598',
                          'beside': ['alpha_op_per_s', 'alpha_pk_per_s', 'alpha_ifp_per_s']},
    'alpha_op_per_s': {'definition': '-beta^op k / Lambda_c^op (k-divided, comparable)',
                       'locator': 'ours'},
    'alpha_pk_per_s': {'definition': '-beta^op / Lambda_c^op (the PK pole of our '
                                     'critical-normalized model)', 'locator': 'ours'},
    'alpha_ifp_per_s': {'definition': '-beta_IFP / Lambda_IFP', 'locator': 'IFP'},
    'ratios': {'definition': 'k/k_p; (k/k_p)(1 - beta^op) - 1; beta_prompt_method/beta^op - 1; '
                             'k_d/k_p; k_d_prompt_shape/k_p; l_eff/Lambda_c^op',
               'note': 'k/k_p = 1/(1 - beta_prompt_method) holds exactly by tRAPID Eq. (19); for '
                       'beta^op it holds to (k/k_p)(1 - beta^op) - 1, reported'},
    'rapid_slow': {
        'definition': 'K_slow(s)[(g(i), d), (h, b)] = (1/k) sum_i H_i(s) G_i^(h)[d, b] F^(h)(s), '
                      'F^(prompt-born) = 1/(1 + s l_eff) for every production type, '
                      'F^(delayed-born) = 1; in tRAPID\'s variables S_p = F B_p, S_d = B_d (B the '
                      'births): (1 + s l_eff) S_p = (A_pp S_p + A_pd S_d)/k + q_p, S_d = sum_f '
                      'H_f (G_f^(p) S_p + G_f^(d) S_d)/k + q_d (the pooled delayed-born births; '
                      'tRAPID keeps one S_d,f per family)',
        'locator': 'tRAPID Eqs. (41)-(44), pp. 602-603; PNE Eq. (5), p. 3; Laureau Eqs. (2)-(3), '
                   'p. 114', 'l_eff_reading': L_EFF_READING},
    'rapid_slow_prompt_only': {
        'definition': 'the exponential on the prompt-born columns, the primary\'s element kernels '
                      'on the delayed-born columns (separates RAPID\'s two simplifications)',
        'locator': 'card P8 addendum (OQ-P8-8)'},
    'rapid_slow_delayed_only': {
        'definition': 'the primary\'s element kernels on the prompt-born columns, F = 1 on the '
                      'delayed-born columns', 'locator': 'card P8 addendum (OQ-P8-8)'},
    'family_split': {
        'definition': 'our tallied, family-resolved delayed production is kept; tRAPID splits one '
                      'delayed production matrix by per-region fractions beta~_d,f (Eq. (42)), '
                      'not imposed here (owner OQ-P8-1, 2026-10-11); with one average delayed '
                      'spectrum (PNE p. 9) that split is a data simplification, not part of the '
                      'slow kinetics', 'locator': 'tRAPID Eq. (42), p. 602; PNE p. 9'},
    'normalization': {
        'definition': 'every K is divided by the Perron root k, as RAPID divides its coefficients '
                      'by its own k_eff', 'locator': 'PNE section 4.2, p. 9'},
    'informative_band': {
        'definition': 'claim_band(K_slow_mean, K_primary_mean, omega, gain_max, phase_max): a grid '
                      'point is informative when every wp5 observable has | |K_slow/K| - 1 | < '
                      'gain_max and |angle(K_slow/K)| < phase_max (strict); headline: the '
                      'contiguous informative run containing 0.01 rad/s (else "no informative '
                      'band at the low end")', 'locator': 'card P8 addendum (OQ-P8-4: OD-3\'s '
                                                          '2 % / 0.02 rad)'},
    'overflow_sensitivity': {
        'definition': 'per pp entry with a fixed-source histogram (the binned kernels\' support), '
                      'the tRAPID Eq. (36) midpoint mean on our time edges in four readings of '
                      'the bins at and above overflow_bin_s[0] (located by value): O0 as they '
                      'are, O1 their mass at overflow_bin_s[0], O2 their mass at the midpoint of '
                      'overflow_bin_s, O3 dropped and the rest renormalized; entries without a '
                      'histogram keep T_0; l_eff^(O) = sum w T^(O) / sum w, w = P*_d A_pp,db P_b',
        'locator': 'tRAPID Eq. (36), p. 600; PNE Table 4, p. 10 (bin 102 = [1e-3, 1] s)'},
    'sources': dict(_LOC),
}
# headline scalar -> the scalars beside it (paired per-replica ratios headline/beside)
PAIRED = {'k': ('k_combined_ifp',), 'k_d': ('k_d_prompt_shape',),
          'beta_prompt_method': ('beta_op', 'beta_p3', 'beta_ifp'),
          'l_eff_s': ('Lambda_c_op_s',),
          'Lambda_eff_rapid_s': ('Lambda_c_op_over_k_s', 'Lambda_TFM_p3_s',
                                 'Lambda_c_op_over_k_p_s', 'Lambda_ifp_s'),
          'alpha_rapid_per_s': ('alpha_op_per_s', 'alpha_pk_per_s', 'alpha_ifp_per_s')}


# ------------------------------------------------------------------ blocks

def _layout(op):
    """(prompt-born group, delayed-born group) of a pooled-grouping operator."""
    if getattr(op, 'grouping', None) != 'pooled' or len(getattr(op, 'groups', ())) != 2:
        raise ValueError('WP5 needs the pooled grouping (prompt-born and delayed-born states); '
                         f'got grouping {getattr(op, "grouping", None)!r}')
    gp = int(op.gmap[0])
    return gp, 1 - gp


def _primary_only(op, what):
    if isinstance(op, RapidSlowOperator):
        raise ValueError(f'{what} takes a primary operator, not a derived RAPID-slow operator')


# the loader's reporting.wp5 rule on the primary (config._tfm_p5_blocks), mirrored here
# so that a library call cannot run outside the definitions (REV-2deb7d1-01)
PRIMARY_RULE = (('grouping', 'pooled'), ('normalization', 'critical'),
                ('delayed_kernel', 'element'))


def _require_primary(op, what: str, *, derived_ok: bool = False) -> None:
    """ValueError unless op is a pooled, critical, ``delayed_kernel='element'``
    operator (:data:`PRIMARY_RULE`, the loader's ``reporting.wp5`` rule): the
    WP5 definitions hold only there (K divided by the Perron root k; the
    delayed production counted at fission through the element kernels). A
    derived RAPID-slow operator is refused as well unless ``derived_ok``. An
    operator built with a flow network (a stagnant one included) is refused
    first, TFMDataError: the WP5 definitions are static-fuel ones and read the
    static production blocks, not the emission operator E_f(s)."""
    if getattr(op, 'flow', None) is not None:
        raise TFMDataError(f'{what} is not defined on a flowing operator: the WP5 definitions '
                           '(the RAPID-comparable scalars and the RAPID-slow variant) are '
                           'static-fuel ones and read the static production blocks, not the '
                           'emission operator E_f(s) (TFM_NORMALIZATION_ORIENTATION 13.7); build '
                           'the primary with flow=None')
    if not derived_ok:
        _primary_only(op, what)
    bad = {k: getattr(op, k, None) for k, want in PRIMARY_RULE if getattr(op, k, None) != want}
    if bad:
        raise ValueError(f'{what}: WP5 needs a pooled, critical, delayed_kernel element primary '
                         f'(operator {bad}); build it with grouping=\'pooled\', '
                         "normalization='critical' and delayed_kernel='element' (the WP5 "
                         'definitions: K divided by the Perron root k, the delayed production '
                         'counted at fission through the element kernels)')
    _layout(op)


def _require_observables(modes, detectors, what: str) -> None:
    """The loader's ``reporting.wp5`` observable rule: ValueError on an
    absorption mode or detector and on a ``production_kinetics`` detector."""
    for m in modes:
        if getattr(m, 'kind', None) == 'absorption':
            raise ValueError(f'{what}: mode {getattr(m, "name", m)!r} is an absorption mode '
                             '(refused: closure B carries the absorption kernel, which the '
                             'RAPID-slow variant does not define)')
    for d in detectors:
        kind = getattr(d, 'kind', None)
        if kind == 'absorption':
            raise ValueError(f'{what}: detector {getattr(d, "name", d)!r} is an absorption '
                             'detector (refused)')
        if kind == 'production' and getattr(d, 'delayed_production', None) == 'kinetics':
            raise ValueError(f'{what}: detector {getattr(d, "name", d)!r} is a '
                             'production_kinetics detector (refused: the RAPID-slow production '
                             "is counted at the fission instant; use delayed_production='fission')")


def operator_blocks(op) -> dict:
    """The four blocks of the unnormalized K0 (dense, module docstring),
    assembled from the per-type entries in type order, with the state
    slices. TFMDataError above ``operator.K0_DENSE_MAX`` states; ValueError
    unless op is pooled, critical and ``delayed_kernel='element'``
    (:data:`PRIMARY_RULE`; a derived operator inherits its primary's)."""
    _require_primary(op, 'operator_blocks', derived_ok=True)
    gp, gd = _layout(op)
    n = int(op.n_states)
    if n > K0_DENSE_MAX:
        raise TFMDataError(f'WP5 blocks need a dense K0 (n_states {n} > {K0_DENSE_MAX})')
    k0 = np.zeros((n, n))
    flat = k0.ravel()
    for b in op.blocks:
        flat[b.flat] += b.vals                 # (row, col) unique within a type
    off = op.off
    p = slice(int(off[gp]), int(off[gp + 1]))
    d = slice(int(off[gd]), int(off[gd + 1]))
    return {'A_pp': k0[p, p].copy(), 'A_pd': k0[p, d].copy(), 'A_dp': k0[d, p].copy(),
            'A_dd': k0[d, d].copy(), 'prompt_born': p, 'delayed_born': d}


def _type0(op):
    b0 = [b for b in op.blocks if b.i == 0]
    if len(b0) != 1:
        raise ValueError('expected one type-0 block (a primary operator)')
    return b0[0]


def _pp_pair(op) -> dict:
    """The pp entries of the type-0 block, the Perron pair of A_pp and
    l_eff (R-a): w = P*_d A_pp,db P_b, l_eff = sum w T_0 / sum w."""
    gp, gd = _layout(op)
    off = op.off
    p0, p1 = int(off[gp]), int(off[gp + 1])
    b0 = _type0(op)
    sel = np.flatnonzero((b0.cols >= p0) & (b0.cols < p1))
    r, c, a = b0.rows[sel] - p0, b0.cols[sel] - p0, b0.vals[sel]
    t = np.asarray(b0.kernel.mean, dtype=float)[b0.kidx[sel]]
    n_p = p1 - p0
    if n_p == 0 or not sel.size:
        raise TFMDataError('WP5: no prompt-born states or no prompt-to-prompt production')
    app = np.zeros((n_p, n_p))
    app[r, c] = a
    k_p, pv, ps, info = perron(app)
    w = ps[r] * a * pv[c]
    den = float(w.sum())
    if not den > 0:
        raise TFMDataError('WP5: P*^T A_pp P is not positive')
    return {'gp': gp, 'gd': gd, 'p': (p0, p1), 'A_pp': app, 'k_p': float(k_p), 'P': pv,
            'P_star': ps, 'perron': info, 'r': r, 'c': c, 'a': a, 't': t,
            'elem': b0.elem[sel], 'w': w, 'l_eff': float((w * t).sum()) / den}


def participation_ratio(v) -> float:
    """(sum v)^2 / sum v^2 of a nonnegative vector (the number of entries
    it effectively spans)."""
    v = np.asarray(v, dtype=float)
    q = float((v * v).sum())
    return float(v.sum() ** 2 / q) if q > 0 else 0.0


# ------------------------------------------------------------------ scalars

def _div(a, b):
    if a is None or b is None:
        return None
    return float(a) / float(b) if b != 0 else (float('inf') if a else float('nan'))


def _identity(value, limit, definition, **extra) -> dict:
    holds = bool(value is not None and np.isfinite(value) and abs(value) <= limit)
    return dict({'value': value, 'limit': limit, 'holds': holds, 'definition': definition},
                **extra)


def broken_identities(identities: dict) -> list:
    """Names of the identities (W1-W5 records) that do not hold."""
    return [name for name, rec in identities.items() if not rec.get('holds', False)]


def check_identities(identities: dict, where: str = '') -> None:
    """TFMDataError naming every broken identity with its value and limit
    (the P6b precedent: a broken identity exits 2)."""
    bad = broken_identities(identities)
    if bad:
        parts = []
        for name in bad:
            rec = identities[name]
            v, lim = rec.get('value'), rec.get('limit')
            vs = f'{v:.3e}' if isinstance(v, float) else repr(v)
            ls = f'{lim:.1e}' if isinstance(lim, float) else repr(lim)
            parts.append(f'{name} (value {vs}, limit {ls}'
                         + (f'; {rec["detail"]}' if rec.get('detail') else '') + ')')
        raise TFMDataError(f'WP5 identity broken{(" on " + where) if where else ""}: '
                           + '; '.join(parts))


def rapid_scalars(op, ds=None, *, check: bool = True) -> dict:
    """The RAPID-comparable scalars of a pooled-grouping primary operator
    (module docstring, :data:`WP5_DEFINITIONS`), with the identities W1
    (blocks) and W2 (orderings), the consistency bound C1 and the k_d
    resolution record. ds: the replica's dataset for the IFP values (None:
    no IFP values, e.g. the pooled-matrix operator). check: raise
    TFMDataError when W1 or W2 is broken (otherwise only recorded).
    ValueError unless op is a pooled, critical, ``delayed_kernel='element'``
    primary (:data:`PRIMARY_RULE`)."""
    _require_primary(op, 'rapid_scalars')
    pp = _pp_pair(op)
    blk = operator_blocks(op)
    k = float(op.k)
    app, apd, adp, add = blk['A_pp'], blk['A_pd'], blk['A_dp'], blk['A_dd']
    n_d = add.shape[0]
    k_p, pv, ps = pp['k_p'], pp['P'], pp['P_star']
    # W1: the Schur complement of the delayed-born block reproduces k
    s_mat = app + apd @ np.linalg.solve(k * np.eye(n_d) - add, adp) if n_d else app.copy()
    k_schur = float(perron(s_mat)[0])
    del s_mat
    w1 = float(k_schur / k - 1.0)
    # k_d (tRAPID Eq. (14)): A_pd square on equal bin sets
    gp, gd = pp['gp'], pp['gd']
    equal = bool(n_d > 0 and np.array_equal(op.idx[gp], op.idx[gd]))
    k_d = kd_ps = None
    kd_rec = {'defined': equal, 'threshold_ratio': K_D_RESOLUTION_RATIO,
              'rule': 'resolved when PR(D) >= 0.5 PR(P), PR(v) = (sum v)^2 / sum v^2 (D: Perron '
                      'vector of A_pd, P: of A_pp)',
              'participation_ratio_P': participation_ratio(pv)}
    pd_info = None
    if not equal:
        kd_rec.update(resolved=None, note='not defined on this state set (the prompt-born and '
                                          'delayed-born active bin sets differ)')
    else:
        kd_ps = float(ps @ (apd @ pv)) / float(ps @ pv)
        try:
            k_d, dv, _, pd_info = perron(apd)
            k_d = float(k_d)
        except TFMDataError as exc:
            kd_rec.update(resolved=None, note=f'the Perron pair of A_pd was not computable: {exc}')
        if k_d is not None:
            prd = participation_ratio(dv)
            ratio = prd / kd_rec['participation_ratio_P']
            kd_rec.update(participation_ratio_D=prd, ratio=ratio,
                          resolved=bool(prd >= K_D_RESOLUTION_RATIO
                                        * kd_rec['participation_ratio_P']))
    # l_eff readings on the pp entries (type-0 declared means)
    w, t = pp['w'], pp['t']
    l_eff = pp['l_eff']
    ps_p = float(ps @ pv)
    num = float((w * t).sum())
    l_b = num / ps_p
    l_c = float((ps[pp['r']] * t * pv[pp['c']]).sum()) / ps_p
    pos = w > 0
    tmin, tmax = float(t[pos].min()), float(t[pos].max())
    par = op.parameters()
    po, p3 = par['operator'], par['p3']
    beta_op, beta_p3 = float(po['beta']), float(p3['beta'])
    lam_c, lam_tfm = float(po['Lambda_c_s']), p3['Lambda_TFM_s']
    beta_pm = 1.0 - k_p / k
    lam_r = l_eff / k_p
    ifp, ifp_note = None, 'no dataset given (no IFP values)'
    if ds is not None:
        try:
            pi = pk_parameters_ifp(ds)
            ifp = {'beta_IFP': float(pi.record['beta_IFP']),
                   'Lambda_IFP_s': float(pi.record['Lambda_IFP_s']),
                   'k_combined': float(pi.record['k_combined'])}
            ifp_note = None
        except TFMDataError as exc:
            ifp_note = f'no IFP values: {exc}'
    g = (lambda key: None if ifp is None else ifp[key])
    sc = {
        'k': k, 'k_combined_ifp': g('k_combined'), 'k_p': k_p, 'k_d': k_d,
        'k_d_prompt_shape': kd_ps,
        'beta_prompt_method': beta_pm, 'beta_op': beta_op, 'beta_p3': beta_p3,
        'beta_ifp': g('beta_IFP'),
        'l_eff_s': l_eff, 'Lambda_c_op_s': lam_c,
        'l_eff_eq20_production_weighted_s': l_b, 'l_eff_eq37_as_printed_s': l_c,
        'Lambda_eff_rapid_s': lam_r, 'Lambda_c_op_over_k_s': lam_c / k,
        'Lambda_TFM_p3_s': None if lam_tfm is None else float(lam_tfm),
        'Lambda_c_op_over_k_p_s': lam_c / k_p, 'Lambda_ifp_s': g('Lambda_IFP_s'),
        'alpha_rapid_per_s': -beta_pm / lam_r, 'alpha_op_per_s': -beta_op * k / lam_c,
        'alpha_pk_per_s': -beta_op / lam_c,
        'alpha_ifp_per_s': None if ifp is None else -ifp['beta_IFP'] / ifp['Lambda_IFP_s'],
        'k_over_k_p': k / k_p,
        'k_over_k_p_times_one_minus_beta_op_minus_1': (k / k_p) * (1.0 - beta_op) - 1.0,
        'beta_prompt_method_over_beta_op_minus_1': _div(beta_pm, beta_op) - 1.0
        if beta_op != 0 else None,
        'k_d_over_k_p': _div(k_d, k_p), 'k_d_prompt_shape_over_k_p': _div(kd_ps, k_p),
        'l_eff_over_Lambda_c_op': _div(l_eff, lam_c)}
    rt = IDENTITY_LIMITS['W2_bound_rtol']
    w2 = {'k_p_between_0_and_k': bool(0.0 < k_p < k),
          'beta_prompt_method_between_0_and_1': bool(0.0 < beta_pm < 1.0),
          'k_d_positive': None if k_d is None else bool(k_d > 0.0),
          'l_eff_within_T0_range': bool(tmin * (1.0 - rt) <= l_eff <= tmax * (1.0 + rt))}
    w2_bad = [name for name, ok in w2.items() if ok is False]
    identities = {
        'W1': _identity(w1, IDENTITY_LIMITS['W1'],
                        '|rho(A_pp + A_pd (k I - A_dd)^-1 A_dp)/k - 1|: the blocks k_p and k_d '
                        'use reproduce k', rho_schur=k_schur, k=k),
        'W2': {'holds': not w2_bad, 'checks': w2, 'value': len(w2_bad), 'limit': 0,
               'detail': ', '.join(w2_bad),
               'definition': '0 < k_p < k, 0 < beta_prompt_method < 1, k_d > 0 (where defined), '
                             f'min T_0 (1 - {rt:g}) <= l_eff <= max T_0 (1 + {rt:g}) over the pp '
                             'entries with positive weight P*_d A_pp,db P_b',
               'T0_range_s': [tmin, tmax], 'l_eff_s': l_eff}}
    c1v = sc['beta_prompt_method_over_beta_op_minus_1']
    consistency = {'C1': {'value': c1v, 'limit': C1_LIMIT,
                          'holds': bool(c1v is not None and abs(c1v) <= C1_LIMIT),
                          'definition': '|beta_prompt_method / beta^op - 1| (recorded; a violation '
                                        'in a run of record stops the phase for the owner)'}}
    out = {'scalars': sc, 'identities': identities, 'consistency': consistency,
           'k_d_resolution': kd_rec,
           'perron': {'A_pp': pp['perron'], 'A_pd': pd_info, 'schur_rho': k_schur},
           'state_sets': {'n_prompt_born': int(app.shape[0]), 'n_delayed_born': int(n_d),
                          'equal_bin_sets': equal},
           'n_pp_entries': int(w.size), 'T_pp_range_s': [tmin, tmax],
           'ifp': ifp if ifp is not None else ifp_note,
           'l_eff_reading': L_EFF_READING}
    if check:
        check_identities(identities, 'the scalars')
    return out


# ------------------------------------------------------- the derived operator

class RapidSlowOperator(TFMOperator):
    """A RAPID-slow flavor of a primary operator (module docstring; build it
    with :func:`rapid_slow_operator`). Attributes beyond the primary's:
    ``flavor``, ``prompt_born``, ``delayed_born``, ``l_eff``,
    ``base_kernel_policy``, ``block_born`` (born group of each sub-block)."""

    def __init__(self):
        raise TypeError('use rapid_slow_operator(op, ...)')

    @classmethod
    def _derive(cls, op, l_eff, prompt_born: str, delayed_born: str) -> 'RapidSlowOperator':
        self = object.__new__(cls)
        self.__dict__.update(op.__dict__)           # shared, read-only: K0, k, x0, psi, ...
        self._base_blocks = tuple(op.blocks)        # G_x0 per production type (modes)
        self._eval_s, self._eval_cache = None, {}   # own evaluation caches
        self._flight = None
        self._Gx0 = None
        self._absorption_mom, self._absorption = None, None   # absorption refused
        self._kernel_inputs = None                  # builds no element kernels
        self.provenance = dict(op.provenance)
        self.prompt_born, self.delayed_born = prompt_born, delayed_born
        self.l_eff = l_eff
        forms = {'prompt_born': prompt_born, 'delayed_born': delayed_born}
        self.flavor = next((n for n, f in RAPID_SLOW_FLAVORS.items() if f == forms), 'custom')
        self.base_kernel_policy = op.kernel_policy
        self.kernel_policy = (f'{self.flavor}(prompt_born={prompt_born}, delayed_born='
                              f'{delayed_born}; element kernels {op.kernel_policy})')
        gp = int(op.gmap[0])
        blocks, born = [], []
        for b in op.blocks:
            prompt = op.state_group[b.cols] == gp
            for label, form, sel in (('prompt_born', prompt_born, np.flatnonzero(prompt)),
                                     ('delayed_born', delayed_born, np.flatnonzero(~prompt))):
                if not sel.size:
                    continue
                if form == 'element':                # the primary's kernel object
                    kernel, uelem, kidx = b.kernel, b.uelem, b.kidx[sel]
                    form_of, fallback = b.form_of, b.moment_fallback
                else:
                    uelem, kidx = np.unique(b.elem[sel], return_inverse=True)
                    kidx = kidx.astype(np.int64).ravel()
                    m = int(uelem.size)
                    kernel = (kn.exponential(np.ones(m), np.full(m, float(l_eff)))
                              if form == 'exponential' else kn.Instantaneous(m))
                    form_of = np.full(m, kernel.form, dtype=object)
                    fallback = np.zeros(m, dtype=bool)
                blocks.append(TypeBlock(b.i, b.group, b.rows[sel], b.cols[sel], b.vals[sel],
                                        b.elem[sel], uelem, kidx, b.flat[sel], kernel, form_of,
                                        fallback))
                born.append(label)
        self.blocks = blocks
        self.block_born = born
        return self

    def flight_kernels(self) -> list:
        """The sub-blocks' own kernels: production is counted at the fission
        instant through F^(h) (RAPID's production rate A S_p)."""
        return [b.kernel for b in self.blocks]

    def G_x0(self) -> list:
        """Per production type, G_i x0 from the primary's type blocks (the
        primary's arithmetic: the modes' sources and direct terms are the
        primary's)."""
        if self._Gx0 is None:
            self._Gx0 = [np.bincount(b.rows, weights=b.vals * self.x0[b.cols],
                                     minlength=self.n_states) for b in self._base_blocks]
        return self._Gx0

    def form_shares(self) -> dict:
        flows = [b.vals * self.x0[b.cols] for b in self.blocks]
        tot = float(sum(f.sum() for f in flows))
        per_form, per_block = {}, {}
        for b, lab, flow in zip(self.blocks, self.block_born, flows):
            fe = b.form_of[b.kidx]
            t = {}
            for form in sorted(set(fe)):
                sh = float(flow[fe == form].sum() / tot)
                t[form] = sh
                per_form[form] = per_form.get(form, 0.0) + sh
            per_block[f'{b.i}/{lab}'] = t
        return {'share': per_form, 'share_by_type_and_born_group': per_block,
                'definition': 'share of the steady production G_i x0 / k carried by each kernel '
                              'form, per (production type, born group) sub-block'}

    def kernel_info(self) -> dict:
        return {f'{b.i}/{lab}': b.kernel.info() for b, lab in zip(self.blocks, self.block_born)}

    def describe_variant(self) -> dict:
        d = {'flavor': self.flavor, 'prompt_born': self.prompt_born,
             'delayed_born': self.delayed_born, 'l_eff_s': self.l_eff,
             'base_kernel_policy': self.base_kernel_policy,
             'definition': WP5_DEFINITIONS.get(self.flavor, {}).get('definition'),
             'shared_with_the_primary': 'K0 and its entries, k, x0, psi, the decay constants and '
                                        'H_i, G_x0 per production type (the modes\' sources and '
                                        'direct terms); only the time kernels differ'}
        if self.prompt_born == 'exponential':
            d['l_eff_reading'] = L_EFF_READING
        return d

    def record(self) -> dict:
        rec = super().record()
        rec['wp5'] = self.describe_variant()
        return rec


def rapid_slow_operator(op, l_eff=None, *, prompt_born: str = 'exponential',
                        delayed_born: str = 'instantaneous') -> RapidSlowOperator:
    """The RAPID-slow flavor of a pooled-grouping primary operator (module
    docstring): prompt-born columns with ``prompt_born`` ('exponential':
    1/(1 + s l_eff) for every production type; 'element': the primary's
    element kernels), delayed-born columns with ``delayed_born``
    ('instantaneous': F = 1; 'element'). l_eff [s]: default the operator's
    ``l_eff_s`` (reading R-a); needed only for the exponential. The primary
    is not modified. ValueError unless op is a pooled, critical,
    ``delayed_kernel='element'`` primary (:data:`PRIMARY_RULE`)."""
    _require_primary(op, 'rapid_slow_operator')
    if prompt_born not in PROMPT_BORN_FORMS:
        raise ValueError(f'prompt_born {prompt_born!r} not in {PROMPT_BORN_FORMS}')
    if delayed_born not in DELAYED_BORN_FORMS:
        raise ValueError(f'delayed_born {delayed_born!r} not in {DELAYED_BORN_FORMS}')
    if prompt_born == 'exponential':
        if l_eff is None:
            l_eff = _pp_pair(op)['l_eff']
        l_eff = float(l_eff)
        if not (np.isfinite(l_eff) and l_eff > 0):
            raise ValueError(f'l_eff must be finite and > 0 [s] (got {l_eff})')
    elif l_eff is not None:
        l_eff = float(l_eff)
    return RapidSlowOperator._derive(op, l_eff, prompt_born, delayed_born)


# ---------------------------------------------------------- informative band

def anchored_run(mask, omega, anchor_rad_s: float = INFORMATIVE_ANCHOR_RAD_S) -> dict:
    """The contiguous run of True grid points containing the grid point
    equal to ``anchor_rad_s`` (to EDGE_RTOL relative, located by value)."""
    m = np.asarray(mask, dtype=bool)
    w = np.asarray(omega, dtype=float)
    hit = np.flatnonzero(np.abs(w / float(anchor_rad_s) - 1.0) <= EDGE_RTOL)
    if hit.size != 1:
        return {'run_rad_s': None, 'n_points': 0, 'anchor_rad_s': float(anchor_rad_s),
                'status': f'{anchor_rad_s:g} rad/s is not a grid point'}
    i = int(hit[0])
    if not m[i]:
        return {'run_rad_s': None, 'n_points': 0, 'anchor_rad_s': float(anchor_rad_s),
                'status': 'no informative band at the low end'}
    lo = i
    while lo > 0 and m[lo - 1]:
        lo -= 1
    hi = i
    while hi < m.size - 1 and m[hi + 1]:
        hi += 1
    return {'run_rad_s': [float(w[lo]), float(w[hi])], 'n_points': int(hi - lo + 1),
            'index_range': [lo, hi], 'anchor_rad_s': float(anchor_rad_s),
            'status': 'informative run containing the anchor'}


def _band_obs_max(gain, phase, omega, detectors, modes, bands) -> dict:
    out = {}
    for j, dn in enumerate(detectors):
        for i, mn in enumerate(modes):
            per = {}
            for lab, lo, hi in bands:
                m = band_mask(omega, lo, hi)
                per[lab] = None if not m.any() else {
                    'gain_spread_max': float(gain[m, j, i].max()),
                    'phase_spread_max_rad': float(phase[m, j, i].max())}
            out[f'{dn}/{mn}'] = per
    return out


def informative_band(k_slow, k_ref, omega, *, gain_max: float, phase_max: float, detectors,
                     modes, anchor_rad_s: float = INFORMATIVE_ANCHOR_RAD_S,
                     bands=DEFAULT_BANDS) -> dict:
    """The informative band of a slow kernel against a reference
    K[omega, detector, mode] (the replica means of a RAPID-slow flavor and
    of the primary): :func:`msrnoise.tfm.verification.claim_band` with the
    OD-3 bounds (strict, every observable). Returns the mask
    (``informative``), the spreads, the headline (the contiguous informative
    run containing ``anchor_rad_s``, :func:`anchored_run`; else "no
    informative band at the low end"), every other run ("also within the
    rule at ..."), and the per-observable and per-band, per-observable
    maxima of both spreads. ValueError unless both bounds are finite and
    > 0 (the schema's ``informative_rule``)."""
    for name, v in (('gain_max', gain_max), ('phase_max', phase_max)):
        if not (np.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f'informative_band: {name} must be finite and > 0 (got {v})')
    w = np.asarray(omega, dtype=float)
    cb = claim_band(k_slow, k_ref, w, gain_max=gain_max, phase_max=phase_max,
                    detectors=detectors, modes=modes, bands=bands)
    mask = cb['claimed']
    head = anchored_run(mask, w, anchor_rad_s)
    runs = cb['claimed_intervals_rad_s']
    also = [r for r in runs if r != head['run_rad_s']]
    return {'rule': cb['rule'].replace('claim where', 'informative where'),
            'gain_max': float(gain_max), 'phase_max_rad': float(phase_max),
            'informative': mask, 'n_informative': int(mask.sum()), 'n_omega': int(w.size),
            'headline': head, 'also_within_rule_rad_s': also, 'runs_rad_s': runs,
            'informative_omega_rad_s': w[mask].tolist(),
            'per_observable': cb['per_observable'], 'per_band': cb['bands'],
            'per_observable_per_band': _band_obs_max(cb['gain_spread'], cb['phase_spread'], w,
                                                     detectors, modes, bands),
            'gain_spread': cb['gain_spread'], 'phase_spread': cb['phase_spread']}


# ------------------------------------------------------- overflow sensitivity

def overflow_sensitivity(op, fixed_source, overflow_bin_s) -> dict:
    """The overflow-bin sensitivity of l_eff (module docstring): per pp
    entry with a fixed-source histogram, the tRAPID Eq. (36) midpoint mean
    on our time edges in the readings O0-O3 of the bins at and above
    ``overflow_bin_s[0]`` (located by value, to 1e-12 relative), entries
    without one keeping T_0; l_eff^(O)/l_eff_s, and the share of the
    importance- and production-weighted histogram mass at and above the
    edge and of its O0 first moment. fixed_source: ``{'a': (n, n, n_bins),
    'm': (3, n, n), 'edges': (n_bins + 1,)}`` on the operator's mesh, or None
    for the operator's own fixed-source inputs (its binding). Never gated;
    'not computable' when no edge equals overflow_bin_s[0] or there is no
    fixed-source binding. Only ``overflow_bin_s[0]`` is located on an edge;
    ``overflow_bin_s[1]`` is not required to fall on one, so the O2 time
    ``0.5*(lo + hi)`` (``o2_time_s``) may lie past the last edge (the MSRE
    P10b bin [1e-3, 1] puts it at 0.5005 s against a last edge at 0.1 s).
    ValueError unless op is a pooled, critical,
    ``delayed_kernel='element'`` primary (:data:`PRIMARY_RULE`)."""
    _require_primary(op, 'overflow_sensitivity')
    lo_s, hi_s = (float(x) for x in overflow_bin_s)
    if not (np.isfinite(lo_s) and np.isfinite(hi_s) and 0.0 < lo_s < hi_s):
        raise ValueError('overflow_bin_s must be two increasing positive numbers [s]')
    n = int(op.n_bins)
    if fixed_source is None:
        ki = getattr(op, '_kernel_inputs', None)
        fs_ok, fa2, _, edges = ki[2] if ki is not None else (None, None, None, None)
        origin = 'the operator\'s fixed-source binding'
    else:
        fa = np.asarray(fixed_source['a'], dtype=float)
        fm = np.asarray(fixed_source['m'], dtype=float)
        if fa.ndim != 3 or fa.shape[:2] != (n, n) or fm.shape != (3, n, n):
            raise TFMDataError(f'fixed-source kernel shape {fa.shape} / {fm.shape} does not '
                               f'match the {n}-bin mesh')
        fa2 = fa.reshape(n * n, fa.shape[2])
        fm2 = fm.reshape(3, n * n)
        fs_ok = (fa2.sum(axis=1) > 0) & (fm2[0] > 0) & (fm2[1] > 0)
        edges = np.asarray(fixed_source['edges'], dtype=float)
        origin = 'the supplied fixed-source kernel'
    base = {'overflow_bin_s': [lo_s, hi_s], 'computable': False,
            'definition': WP5_DEFINITIONS['overflow_sensitivity']['definition'],
            'locator': WP5_DEFINITIONS['overflow_sensitivity']['locator'], 'used_by': USED_BY}
    if fa2 is None:
        return dict(base, status='not computable: no fixed-source binding on the operator mesh')
    edges = np.asarray(edges, dtype=float)
    hit = np.flatnonzero(np.abs(edges / lo_s - 1.0) <= EDGE_RTOL)
    nb = edges.size - 1
    if hit.size != 1 or int(hit[0]) >= nb:
        return dict(base, status=f'not computable: no time edge equals {lo_s:g} s to '
                                 f'{EDGE_RTOL:g} relative (or no bin above it)',
                    edges_s=[float(edges[0]), float(edges[-1])], n_time_bins=int(nb))
    jj = int(hit[0])
    pp = _pp_pair(op)
    w, t0, elem = pp['w'], pp['t'], pp['elem']
    has = np.asarray(fs_ok, dtype=bool)[elem]
    idx = np.flatnonzero(has)
    mid = 0.5 * (edges[:-1] + edges[1:])
    t_lo = np.empty(idx.size)
    t_hi = np.empty(idx.size)
    m_lo = np.empty(idx.size)
    m_hi = np.empty(idx.size)
    for c0 in range(0, idx.size, _CHUNK):
        sel = idx[c0:c0 + _CHUNK]
        h = fa2[elem[sel]]
        h = h / h.sum(axis=1)[:, None]
        sl = slice(c0, c0 + sel.size)
        m_lo[sl] = h[:, :jj].sum(axis=1)
        m_hi[sl] = h[:, jj:].sum(axis=1)
        t_lo[sl] = h[:, :jj] @ mid[:jj]
        t_hi[sl] = h[:, jj:] @ mid[jj:]
    mid_o2 = 0.5 * (lo_s + hi_s)
    readings = {'O0': t_lo + t_hi, 'O1': t_lo + m_hi * lo_s, 'O2': t_lo + m_hi * mid_o2}
    keep = m_lo > 0
    o3 = np.empty(idx.size)
    o3[keep] = t_lo[keep] / m_lo[keep]
    o3[~keep] = t0[idx][~keep]                 # no mass below the edge: T_0 kept
    readings['O3'] = o3
    den = float(w.sum())
    out_r = {}
    for name, tau in readings.items():
        tt = t0.copy()
        tt[idx] = tau
        le = float((w * tt).sum()) / den
        out_r[name] = {'l_eff_s': le, 'ratio_to_l_eff_s': le / pp['l_eff']}
    wh = w[idx]
    whs = float(wh.sum())
    tot_m1 = float((wh * (t_lo + t_hi)).sum())
    return dict(base, computable=True, status='computed', origin=origin,
                edge_index=jj, edge_s=float(edges[jj]), n_time_bins=int(nb),
                n_bins_at_and_above=int(nb - jj), last_edge_s=float(edges[-1]),
                o2_time_s=mid_o2, l_eff_s=pp['l_eff'], readings=out_r,
                readings_definition={
                    'O0': 'the bins as they are (midpoint means)',
                    'O1': f'the mass of the bins at and above {lo_s:g} s at {lo_s:g} s',
                    'O2': f'that mass at {mid_o2:g} s, the midpoint of [{lo_s:g}, {hi_s:g}] s',
                    'O3': 'those bins dropped and the rest renormalized (an entry without mass '
                          'below the edge keeps T_0)'},
                mass_share_at_and_above=(float((wh * m_hi).sum()) / whs if whs > 0 else None),
                first_moment_share_at_and_above=(float((wh * t_hi).sum()) / tot_m1
                                                 if tot_m1 > 0 else None),
                histogram_weight_share=whs / den, n_pp_entries=int(w.size),
                n_histogram_entries=int(idx.size),
                n_o3_without_mass_below=int((~keep).sum()),
                shares_definition='over the pp entries with a histogram, weights w = P*_d '
                                  'A_pp,db P_b: mass share sum w W[j >= J] / sum w; first-moment '
                                  'share sum w W[j >= J] t_mid / sum w W t_mid (O0)')


# --------------------------------------------------------- one replica, records

def _pk_form(obj) -> bool:
    """Whether a mode or detector has a matched PK form (compare.pk_reference)."""
    kind = getattr(obj, 'kind', None)
    if kind in ('births', 'production'):          # total, absolute, no electronics
        return (getattr(obj, 'region', None) is None
                and getattr(obj, 'normalize', 'absolute') == 'absolute'
                and getattr(obj, 'electronics', None) is None)
    if getattr(obj, 'flagged', False) or getattr(obj, 'region', None) is not None \
            or getattr(obj, 'shape', None) is not None:
        return False
    if kind == 'production_scaling':
        return getattr(obj, 'types', 'all') == 'all'
    return kind == 'source' and getattr(obj, 'state_vector', None) is None


def evaluate_replica(op, omega, modes, detectors, *, ds=None, h: float = COMPLEX_STEP_H,
                     max_backward_error: float = 1e-12, overflow_bin_s=None,
                     fixed_source=None, check: bool = True) -> dict:
    """The WP5 evaluation of one primary operator: :func:`rapid_scalars`,
    the three flavors of :data:`RAPID_SLOW_FLAVORS` solved on omega for the
    given modes and detectors (fresh objects: their caches follow the
    derived operators), their split complex-step residues at h, the
    identities W3 (per flavor: delay part <= 1e-12, flight part <= 1e-10;
    rapid_slow's declared Lambda_c against l_eff (1 - beta^op) <= 1e-12), W4
    (additivity of the flavors' Lambda_c) and W5 (every backward error <=
    max_backward_error), PK(tfm_own) on the same observables when every one
    has a PK form, and the overflow sensitivity (when overflow_bin_s is
    given). check: raise TFMDataError on a broken identity. ValueError,
    before any solve, unless op is a pooled, critical,
    ``delayed_kernel='element'`` primary (:data:`PRIMARY_RULE`) and no mode
    or detector is an absorption one or a ``production_kinetics`` detector
    (the loader's ``reporting.wp5`` rules)."""
    _require_primary(op, 'evaluate_replica')
    _require_observables(list(modes), list(detectors), 'evaluate_replica')
    where = getattr(ds, 'label', None) or 'operator'
    sc = rapid_scalars(op, ds, check=check)
    s = sc['scalars']
    l_eff, beta_op, lc_p = s['l_eff_s'], s['beta_op'], s['Lambda_c_op_s']
    flv = {}
    for name, forms in RAPID_SLOW_FLAVORS.items():
        slow = rapid_slow_operator(op, l_eff, **forms)
        r = solve(slow, omega, modes, detectors)
        res = complex_step_residue(slow, h)
        lc = float(slow.parameters()['operator']['Lambda_c_s'])
        flv[name] = {'K': r.K, 'backward_error': r.backward_error, 'Lambda_c_s': lc,
                     'residue': {k: res[k] for k in ('flight_rel', 'delay_rel', 'total_rel',
                                                     'analytic_identity_rel',
                                                     'delay_truncation_rel_estimate',
                                                     'delay_corrected_rel')},
                     'residue_values': {'analytic': res['analytic'],
                                        'complex_step': res['complex_step'], 'h_rad_s': h},
                     'solve': {'backward_error_max': float(r.backward_error.max()),
                               'n_deflated': r.method['n_deflated'],
                               'n_fallback_plain': r.method['n_fallback_plain'],
                               'lu': r.method['lu']},
                     'operator': slow.describe_variant()}
        del slow, r
    ids = {}
    for name, f in flv.items():
        ids[f'W3a:{name}'] = _identity(
            f['residue']['delay_rel'], IDENTITY_LIMITS['W3a'],
            'complex-step delay part against sum_f beta_f^op / lambda_f (relative)')
        ids[f'W3b:{name}'] = _identity(
            f['residue']['flight_rel'], IDENTITY_LIMITS['W3b'],
            'complex-step flight part against the flavor\'s declared Lambda_c (relative)')
    lc_s = flv['rapid_slow']['Lambda_c_s']
    ids['W3c'] = _identity(lc_s / (l_eff * (1.0 - beta_op)) - 1.0, IDENTITY_LIMITS['W3c'],
                           'rapid_slow declared Lambda_c against l_eff (1 - beta^op) (relative)',
                           Lambda_c_s=lc_s, l_eff_s=l_eff, beta_op=beta_op)
    w4 = (lc_p + lc_s - flv['rapid_slow_prompt_only']['Lambda_c_s']
          - flv['rapid_slow_delayed_only']['Lambda_c_s']) / lc_p
    ids['W4'] = _identity(w4, IDENTITY_LIMITS['W4'],
                          '|Lambda_c(primary) + Lambda_c(rapid_slow) - Lambda_c(prompt_only) - '
                          'Lambda_c(delayed_only)| / Lambda_c(primary)')
    be = max(f['solve']['backward_error_max'] for f in flv.values())
    ids['W5'] = {'value': be, 'limit': float(max_backward_error),
                 'holds': bool(np.isfinite(be) and be <= max_backward_error),
                 'definition': 'componentwise backward error of every WP5 solve <= the case\'s '
                               'max_backward_error (outside the backward_error gate)'}
    pk_k, pk_note = None, None
    if all(_pk_form(x) for x in list(modes) + list(detectors)):
        pk_k = pk_reference(pk_parameters_tfm_own(op), omega, modes, detectors).K
    else:
        pk_note = ('omitted: not every wp5 observable has a PK form (total births or production '
                   'detectors; the uniform nu mode or the default source mode)')
    ovf = None
    if overflow_bin_s is not None:
        ovf = overflow_sensitivity(op, fixed_source, overflow_bin_s)
    if check:
        check_identities(ids, where)
    return {'label': where, 'scalars': sc, 'flavors': flv, 'identities': ids, 'pk_own_K': pk_k,
            'pk_note': pk_note, 'overflow': ovf}


def _stats(values) -> dict:
    vals = [None if v is None else float(v) for v in values]
    out = {'per_replica': vals}
    if any(v is None or not np.isfinite(v) for v in vals):
        out.update(mean=None, sd=None, se=None, note='not defined (or not finite) on every replica')
        return out
    v = np.asarray(vals)
    r = int(v.size)
    sd = float(v.std(ddof=1)) if r > 1 else None
    out.update(mean=float(v.mean()), sd=sd, se=None if sd is None else sd / float(np.sqrt(r)),
               R=r)
    return out


def _strip_arrays(d: dict) -> dict:
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


def summarize(per_replica: list, k_primary, omega, *, mode_ids, detector_ids, gain_max: float,
              phase_max: float, labels=None, pooled: dict | None = None,
              pooled_note: str | None = None, claimed=None, overflow_bin_s=None,
              bands=DEFAULT_BANDS, applicability: str = APPLICABILITY,
              headline_case: str = HEADLINE_CASE) -> dict:
    """The WP5 record and npz arrays of a replica set: per_replica the
    :func:`evaluate_replica` results (replica order), k_primary (R, omega,
    detector, mode) the primary on the wp5 observables, pooled the
    :func:`rapid_scalars` of the pooled-matrix primary (or None, with
    pooled_note), claimed the case's claim-band mask (or None). Returns
    ``{'record', 'arrays'}``; every array name starts with ``wp5_``.
    applicability is the record's label and headline_case the case the
    ``rapid_slow`` headline names (card TASK-20261012-04 P9); the defaults
    are the TRIGA strings, and the owner decision OQ-P8-4 is cited only
    beside the default case."""
    if not per_replica:
        raise TFMDataError('WP5: no replica was evaluated')
    w = np.asarray(omega, dtype=float)
    labels = list(labels) if labels is not None else [r['label'] for r in per_replica]
    kp = np.asarray(k_primary)
    if kp.shape[0] != len(per_replica):
        raise ValueError('k_primary and per_replica differ in the number of replicas')
    R = len(per_replica)
    # ---- scalars --------------------------------------------------------------
    names = list(per_replica[0]['scalars']['scalars'])
    scal = {}
    for n in names:
        st = _stats([r['scalars']['scalars'][n] for r in per_replica])
        st['point_estimate'] = 'replica mean'
        if pooled is not None:
            st['pooled'] = pooled['scalars'][n]
        scal[n] = st
    for head, besides in PAIRED.items():
        hv = scal[head]['per_replica']
        scal[head]['paired_ratios'] = {
            b: _stats([None if (a is None or c is None or c == 0) else a / c
                       for a, c in zip(hv, scal[b]['per_replica'])]) for b in besides}
    kdr = [r['scalars']['k_d_resolution'] for r in per_replica]
    flags = [x.get('resolved') for x in kdr]
    kd = scal['k_d']
    pooled_kd = None if pooled is None else pooled['k_d_resolution']
    if pooled is None:
        of_record, basis = None, ('no k_d of record: no pooled-matrix estimate'
                                  + (f' ({pooled_note})' if pooled_note else ''))
    elif pooled['scalars']['k_d'] is None:
        of_record, basis = None, ('no k_d of record: the pooled-matrix k_d is not defined ('
                                  + str(pooled_kd.get('note')) + ')')
    elif pooled_kd.get('resolved'):
        of_record = pooled['scalars']['k_d']
        basis = ('the pooled-matrix k_d, resolved on the pooled-matrix operator (PR(D) >= '
                 f'{K_D_RESOLUTION_RATIO:g} PR(P); owner OQ-P8-5, 2026-10-11)')
    else:
        of_record, basis = None, ('no k_d of record: the pooled-matrix k_d is not resolved '
                                  f'(PR(D)/PR(P) = {pooled_kd.get("ratio")!r} < '
                                  f'{K_D_RESOLUTION_RATIO:g})')
    n_res = sum(1 for f in flags if f is True)
    kd.update(point_estimate='the pooled-matrix value where resolved (owner OQ-P8-5, '
                             '2026-10-11); the replica mean beside it',
              of_record=of_record, of_record_basis=basis, per_replica_resolved=flags,
              replica_mean_localization={
                  'n_resolved': n_res, 'n_replicas': R,
                  'all_resolved': bool(n_res == R),
                  'flag': 'resolved in every replica' if n_res == R
                          else f'localized in {R - n_res} of {R} replicas',
                  'note': 'the replica mean averages the per-replica values; an unresolved value '
                          'is not quoted as a k_d of the deck'})
    kd_record = {'rule': kdr[0]['rule'], 'threshold_ratio': K_D_RESOLUTION_RATIO,
                 'per_replica': {lab: x for lab, x in zip(labels, kdr)},
                 'pooled': pooled_kd if pooled is not None else pooled_note,
                 'of_record': of_record, 'of_record_basis': basis}
    # ---- the flavors and the informative bands -----------------------------------
    flavors = list(RAPID_SLOW_FLAVORS)
    fk = {n: np.array([r['flavors'][n]['K'] for r in per_replica]) for n in flavors}
    kp_mean = kp.mean(axis=0)
    ib = {n: informative_band(fk[n].mean(axis=0), kp_mean, w, gain_max=gain_max,
                              phase_max=phase_max, detectors=detector_ids, modes=mode_ids,
                              bands=bands) for n in flavors}
    main = ib['rapid_slow']
    per_rep = [informative_band(fk['rapid_slow'][r], kp[r], w, gain_max=gain_max,
                                phase_max=phase_max, detectors=detector_ids, modes=mode_ids,
                                bands=bands) for r in range(R)]
    count = np.sum([p['informative'] for p in per_rep], axis=0).astype(np.int64)
    masks = np.array([p['informative'] for p in per_rep])
    differs = w[(masks != main['informative'][None, :]).any(axis=0)].tolist()
    per_rec = {lab: {'headline': p['headline'], 'runs_rad_s': p['runs_rad_s'],
                     'n_informative': p['n_informative']} for lab, p in zip(labels, per_rep)}
    band_rec = dict(_strip_arrays(main),
                    operands='replica means: rapid_slow against the primary',
                    per_replica=per_rec, n_replicas_informative_per_point=count.tolist(),
                    note='where the replica-mean band and a per-replica band differ, the '
                         'replica-mean band stands and the difference is recorded',
                    omega_where_some_replica_differs_from_the_mean_band_rad_s=differs)
    partial = {n: dict(_strip_arrays(ib[n]),
                       operands=f'replica means: {n} against the primary')
               for n in flavors if n != 'rapid_slow'}
    # ---- against PK(tfm_own) --------------------------------------------------
    pks = [r['pk_own_K'] for r in per_replica]
    if all(p is not None for p in pks):
        pk_mean = np.mean(pks, axis=0)
        vs = informative_band(fk['rapid_slow'].mean(axis=0), pk_mean, w, gain_max=gain_max,
                              phase_max=phase_max, detectors=detector_ids, modes=mode_ids,
                              bands=bands)
        vs_pk = dict(_strip_arrays(vs), operands='replica means: rapid_slow against PK(tfm_own) '
                                                 '(beta_f^op, Lambda_c^op of the primary)',
                     reported='the spreads per band and observable; the same rule\'s mask is '
                              'reported, never the informative band')
    else:
        vs_pk = {'status': next(r['pk_note'] for r in per_replica if r['pk_own_K'] is None)}
        pk_mean = None
    # ---- the claim band ---------------------------------------------------------
    if claimed is None:
        inter = {'status': 'not applicable: the case has no claim band (reporting.claim_rule)'}
    else:
        cl = np.asarray(claimed, dtype=bool)
        both = main['informative'] & cl
        inter = {'n_points': int(both.sum()), 'n_claimed': int(cl.sum()),
                 'n_informative': int(main['informative'].sum()),
                 'run_from_anchor': anchored_run(both, w),
                 'omega_rad_s': w[both].tolist(),
                 'definition': 'informative (rapid_slow replica means) and claimed (the case\'s '
                               'OD-3 claim band) at the same grid point'}
    # ---- overflow ---------------------------------------------------------------
    if overflow_bin_s is None:
        ovf = {'status': 'not requested (no reporting.wp5.overflow_bin_s)'}
    else:
        ovs = [r['overflow'] for r in per_replica]
        ovf = {'per_replica': {lab: o for lab, o in zip(labels, ovs)}}
        if all(o is not None and o.get('computable') for o in ovs):
            ovf['ratio_to_l_eff_s'] = {
                key: _stats([o['readings'][key]['ratio_to_l_eff_s'] for o in ovs])
                for key in ('O0', 'O1', 'O2', 'O3')}
            ovf['mass_share_at_and_above'] = _stats([o['mass_share_at_and_above'] for o in ovs])
            ovf['first_moment_share_at_and_above'] = _stats(
                [o['first_moment_share_at_and_above'] for o in ovs])
        else:
            ovf['status'] = 'not computable on every replica (see per_replica)'
    # ---- identities and consistency ------------------------------------------------
    ident = {lab: dict(r['scalars']['identities'], **r['identities'])
             for lab, r in zip(labels, per_replica)}
    cons = {lab: r['scalars']['consistency'] for lab, r in zip(labels, per_replica)}
    if pooled is not None:
        ident['pooled'] = pooled['identities']
        cons['pooled'] = pooled['consistency']
    all_hold = all(not broken_identities(v) for v in ident.values())
    lam_c = {n: _stats([r['flavors'][n]['Lambda_c_s'] for r in per_replica]) for n in flavors}
    lam_c['primary'] = _stats([r['scalars']['scalars']['Lambda_c_op_s'] for r in per_replica])
    flv_rec = {n: {'definition': WP5_DEFINITIONS[n]['definition'],
                   'locator': WP5_DEFINITIONS[n]['locator'],
                   'forms': RAPID_SLOW_FLAVORS[n],
                   'per_replica': {lab: {k: r['flavors'][n][k] for k in ('Lambda_c_s', 'residue',
                                                                          'solve')}
                                   for lab, r in zip(labels, per_replica)}}
               for n in flavors}
    record = {
        'definitions': WP5_DEFINITIONS,
        'modes': list(mode_ids), 'detectors': list(detector_ids), 'labels': labels,
        'scalars': scal, 'k_d_resolution': kd_record,
        'pooled': ('computed' if pooled is not None else pooled_note),
        'rapid_slow': {
            'definition': WP5_DEFINITIONS['rapid_slow']['definition'],
            'locator': WP5_DEFINITIONS['rapid_slow']['locator'],
            'l_eff_reading': L_EFF_READING,
            'declared_Lambda_c_s': lam_c,
            'flavors': flv_rec,
            'informative_band': band_rec,
            'partial_flavors': partial,
            'vs_pk_own': vs_pk,
            'intersection_with_claim_band': inter,
            'headline': (f'{headline_case}\'s rapid_slow informative run from 0.01 rad/s'
                         + (' (OQ-P8-4)' if headline_case == HEADLINE_CASE else '')
                         + '; every other run is "also within the rule", never part of '
                         'the headline')},
        'overflow_sensitivity': ovf,
        'identities': {'per_replica': ident, 'all_hold': bool(all_hold),
                       'limits': dict(IDENTITY_LIMITS, W5='the case max_backward_error'),
                       'broken': 'TFMDataError: run_tfm exits 2 and publishes nothing'},
        'consistency': {'per_replica': cons, 'limit': C1_LIMIT,
                        'all_hold': bool(all(c['C1']['holds'] for c in cons.values()))},
        'used_by': USED_BY, 'applicability': applicability}
    be = np.array([[r['flavors'][n]['backward_error'] for r in per_replica] for n in flavors])
    arrays = {'wp5_rapid_slow_K': fk['rapid_slow'],
              'wp5_rapid_slow_prompt_only_K': fk['rapid_slow_prompt_only'],
              'wp5_rapid_slow_delayed_only_K': fk['rapid_slow_delayed_only'],
              'wp5_backward_error': be,
              'wp5_informative': main['informative'],
              'wp5_gain_spread': main['gain_spread'], 'wp5_phase_spread': main['phase_spread'],
              'wp5_mode_ids': np.array(list(mode_ids)),
              'wp5_detector_ids': np.array(list(detector_ids)),
              'wp5_flavors': np.array(flavors),
              'wp5_flavor_informative': np.array([ib[n]['informative'] for n in flavors]),
              'wp5_informative_n_replicas': count,
              'wp5_l_eff_s': np.array([r['scalars']['scalars']['l_eff_s'] for r in per_replica])}
    if pk_mean is not None:
        arrays['wp5_pk_own_K'] = np.array(pks)
    return {'record': record, 'arrays': arrays}
