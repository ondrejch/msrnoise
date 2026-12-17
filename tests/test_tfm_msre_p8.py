"""TASK-20261012-04 P8: flowing MSRE kernels and the circulation reactivity
loss (case of record), criteria F0-F4 of the card, with Q40 (the P8a records
``p8a-r2`` are the bitwise references of "Every phase" and of W2).

References are this module's own:

* **The network N0 (and N1) rebuilt from the P1 volume record** (card def. D6,
  def. D2 as amended, Q20): V_f = V_salt_eq = V_11 + phi_32 V_32 on the bins
  with V_f > 1e-9 V_bin, 0 elsewhere; core rings ``ir < n_core_rings`` of the
  core layers, the can ring, the downcomer ``ir = nr - 1`` (flow -z, so its
  bins run from the top layer down), the head layers; Q = V_core / tau_core,
  ring i carries V_ring,i / tau_core (per-bin time tau_core V_bin / V_ring,i),
  downcomer per-bin time V_bin / Q, each head one compartment of residence
  V_head / Q with emission weights V_bin / V_head, ring fractions V_ring,i /
  V_core, tau_L = tau_circuit - (tau_dc + tau_LH + tau_core + tau_UH).
* **E_f(s) of that network in closed form** (numpy, no msrnoise): a precursor
  entering a plug bin of time t decays there with weight (lambda/mu)(1 -
  e^{-mu t}) and leaves with e^{-mu t} (mu = lambda + s); created uniformly in
  residence time in a plug bin (card approximation ``in_bin_precursor_
  creation``) it decays there with (lambda/mu)(1 - (1 - e^{-mu t})/(mu t)) and
  leaves with (1 - e^{-mu t})/(mu t); a well-mixed head of mean residence tau:
  lambda tau/(1 + mu tau) and 1/(1 + mu tau) (memoryless, so the same for a
  precursor created in it); a plug compartment (N1) as one plug bin of time
  tau with emission by volume; the loop r e^{-mu tau_L}, no emission;
  recirculation summed as a geometric series 1/(1 - A) of the circuit
  transmission A. L(d), the share lost out of the model, likewise.
* **The F0-F4 readings** of record are pinned as the module's constants (F2_MEAN and
  the rest, re-derived at P8 from the pinned records with numpy) and checked against the
  record's own evaluation, ``eval/p8_eval.json``, by its digest.

CI (no ``00runs/``): the five committed cases (structure, pins, variants and
the loader's refusals), the product network builder (``run_tfm._flow_volumes``
and ``tflow.msre_network``) against the own rebuild on a synthetic C2 world,
and the product E_f(s), L and conservation against the closed form there.

Records of record (skip when absent or unreadable): ``tfm_msre/2026-11-06/p8-r2`` and the
P1 volume record ``2026-10-14/p1-r2``. Since TASK-20261130-01 P6 they are checked by three
kinds of test only: the record pin (the digest of every file read), the verdict pin
(``eval/p8_eval.json``: its words and values) and one reader smoke per format (run manifest
and kernel npz through ``msrnoise.tfm.readers``, the volume record through
``run_tfm._load_volume_record``). The element-by-element re-derivations of F0-F4, W2 against
``p8a-r2`` and the network rebuilt from the volume record are at ``refs/test-trim/pre-p6``.

Mutants: the implementer's C1-C17, R1-R20, N1-N5 and this module's M1-M7; the
kill matrix is in the test author's report. Equivalent on these records: R3
(flow_off's internal k equals C2_dc's to 2.2e-16), R5 (every label's
conservation defect is <= 4.4e-16), R18 (C2_eigen's backward error, 1.1e-13,
and the family variant's pass 1e-12 anyway), R19 (both additivity gates pass,
at 1.1e-14 and 1.5e-14). R1 (signed or global denominators also pass on the
records, 1.7e-15) and R11 are killed by the reading functions' unit tests. (That matrix is
the P8 one: the kills of the removed record tests stand at ``refs/test-trim/pre-p6``.)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config
from msrnoise.tfm import flow as tflow
from msrnoise.tfm import readers
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs' / 'tfm'

# ----------------------------------------------------------------- the cases
CASES = {'C2': 'msre_c2_flow_C2.yaml', 'C1': 'msre_c2_flow_C1.yaml',
         'C2_dc': 'msre_c2_dc_C2.yaml', 'C2_eigen': 'msre_c2_flow_C2_eigen.yaml',
         'C2_fine': 'msre_c2_flow_C2_fine.yaml'}
P4_CASES = {'C2': 'msre_c2_C2.yaml', 'C1': 'msre_c2_C1.yaml'}
CASE_MESH = {'C2': 'C2', 'C1': 'C1', 'C2_dc': 'C2', 'C2_eigen': 'C2', 'C2_fine': 'C2'}
VARIANTS = ('heads_plug', 'flow_off', 'family', 'n0_dulla', 'tau_loop_plus10',
            'tau_loop_minus10')

# pins (card P8 inputs: P1 volume record, P7a kernel set, the P3 exports of P4's cases)
VOLUME_RECORD_SHA = '42bc9860225fdc93c56be8477726eae4a50dbf58cca7b385d6263f526f1dd1f2'
VOLUMES_NPZ_SHA = 'ace9bbc0e3181c3ce532b1b066ce4001d8ec6b366ae1b1c6bab3f908693f27b5'
VOLUME_RECORD_PATH = '../../00runs/tfm_msre/2026-10-14/p1-r2/volumes'
P7A_SET_ID = 'p7a_c2'
P7A_KERNELS = (('seed801', '9a33fea5f843fb4640a650332205243dcd1ea6b2bfdfecf71c32cc0b0ab97519'),
               ('seed802', '385a0f225752fbef29877c3d8ed375e6cf58aa4f50c843e6cd63a55d0c62cc5b'))
REGISTER_REL = 'registers/msre_c2_flow.yaml'
STATIC_REGISTER_SHA_PREFIX = '72f1e547'      # registers/msre_c2.yaml (the P4 cases' pin)

# card def. D6 (ORNL-TM-728 Table 5.4, owner Q6) and K2 (Dulla 2004)
TAU_CORE_ORNL = 9.4
TAU_CORE_DULLA = 8.4
TAU_CIRCUIT = 25.2
#: N0's loop time on the P1 volume record (re-derived at P8 from the volume record;
#: the tau_L +- 10 % variants are 25.2 +- 0.1 of it)
TAU_L_N0 = 4.290394089543401
FUELED_TAU = 1e-9

# card K1 and F2/F3 bands
MEASURED_PCM = 212.0
K_STAT = 2.0

# ----------------------------------------------------------------- records
RECORD = Path('tfm_msre') / '2026-11-06' / 'p8-r2'
VOLUMES = Path('tfm_msre') / '2026-10-14' / 'p1-r2' / 'volumes'
RECORD_SHA = {
    'C1/manifest.json': '36d4c240d6ce26fcbf8e8c34bc7a1fa2313d6a9ef77544d2fc81bfe3c3d5bbd9',
    'C2_dc/manifest.json': '2197cc7b1e6c55ce37ec4378fe08fa970d3f78ffab8bd98916728dbfec5d2642',
    'C2_eigen/manifest.json': '1afa3df9ca0993f33945c343f306d970b83f08e15775af5bc9ffe8ed9b14e084',
    'C2_fine/manifest.json': '2ea89ad44bb860dd084ac549cdcd1359d408024847b58ed79cce973e9637097d',
    'C2/manifest.json': '0aa0ba26356beb0c4cdea9999cd470ce063c5999acf8b585e08f624b900d68ac',
    'C1/tfm_kernel.npz': 'e3b6e11d65c4c83b18d15e12646328a2bba1f2a8438b0eb5ef85f508c47aff9d',
    'C2_dc/tfm_kernel.npz': 'f879e9728ae7313bc4e3708282214a262686d3dfa9655bda1e92c6edf9529ba8',
    'C2_eigen/tfm_kernel.npz': '9122117f1f1fa04d756b322ef85bb891a8852ee0c6d28ff6b06eff3e76ebbb36',
    'C2_fine/tfm_kernel.npz': '6f5491525744e48a70285539f4c8929afb109a4a531207b66d7f890966672a89',
    'C2/tfm_kernel.npz': 'b24136c0628ac7cfa6b118a16c8de5b422c90fef18c5c5eb7da9e4b71c9f4d3e',
}
RECORD_HEAD = 'd8c1e65cc6ab37fb1977756681471a064948f9c7'   # msre-p8 at the run of record
SOURCE_SHA = '5ee056c9f41cb340110060dded3a90efdda6271722dd48446eca4fd46542e50c'

# The readings of record (re-derived by this module from the pinned records on owl,
# 2026-11-06; deterministic numpy on sha-bound inputs)
F2_MEAN = 216.08950800830138
F2_SE_REP = 0.16092209066253743
F2_SE_KER = 0.0022702344870850766
F2_HALF = 0.3218762074327848
F2_R = 0.019290132114629044
F2_DALTON_R = 0.06448033501626305
F2_KERNEL_MEANS = {'seed801': 216.09178210128204, 'seed802': 216.08724163230787}
F3_C1_MEAN = 210.2107427893474
F3_Q = 0.027966055116626976
F4_BETA_RATIO = 0.6894711073334397
F4_SENS = {'heads_plug': -1.1563776676615305, 'n0_dulla': 24.263450342725264,
           'tau_loop_plus10': 2.118890357061275, 'tau_loop_minus10': -2.2548820152401277,
           'eigen_columns': -0.05753832292842276, 'family_vs_eigen': -0.09226565115037033}
PIN_ABS_PCM = 1e-10


# =================================================================== own references
LAYOUTS = {'C2': {'nr': 12, 'nz': 28, 'nc': 10, 'nl': 4, 'nu': 4},
           'C1': {'nr': 7, 'nz': 14, 'nc': 5, 'nl': 2, 'nu': 2}}
C2_R = [0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.485, 71.12, 73.66]


def c2_z_edges():
    """Card def. D2's C2 z edges (the core edges 170.027 j/20)."""
    core = [170.027 * j / 20 for j in range(1, 20)]
    return np.array([-25.0, -18.75, -12.5, -6.25, 0.0] + core
                    + [170.027, 176.27025, 182.5135, 188.75675, 195.0])


def own_volumes(v_salt_eq, v_bin):
    """Card def. D2 as amended + Q20: V_f on the fueled bins (V_f > 1e-9 V_bin)."""
    v_salt_eq, v_bin = np.asarray(v_salt_eq, float), np.asarray(v_bin, float)
    return np.where(v_salt_eq > FUELED_TAU * v_bin, v_salt_eq, 0.0)


def own_network(vf, mesh, *, tau_core=TAU_CORE_ORNL, tau_circ=TAU_CIRCUIT, heads='mixed',
                r=1.0):
    """N0 (heads 'mixed') or N1 ('plug_compartment') of card def. D6 on the
    network volumes vf (flat d = ir + nr iz)."""
    lay = LAYOUTS[mesh]
    nr, nz, nc, nl, nu = lay['nr'], lay['nz'], lay['nc'], lay['nl'], lay['nu']
    v = np.asarray(vf, float).reshape(nz, nr)
    core = list(range(nl, nz - nu))
    rings = [[i + nr * iz for iz in core] for i in range(nc)]        # +z
    dc = [nr - 1 + nr * iz for iz in reversed(core)]                 # -z: top first
    lower = [ir + nr * iz for iz in range(nl) for ir in range(nr) if v[iz, ir] > 0]
    upper = [ir + nr * iz for iz in range(nz - nu, nz) for ir in range(nr) if v[iz, ir] > 0]
    vflat = v.ravel()
    v_ring = np.array([math.fsum(vflat[b] for b in rr) for rr in rings])
    v_core = math.fsum(v_ring)
    q = v_core / tau_core
    v_dc = math.fsum(vflat[b] for b in dc)
    v_lh = math.fsum(vflat[b] for b in lower)
    v_uh = math.fsum(vflat[b] for b in upper)
    tau = {'downcomer': v_dc / q, 'lower_head': v_lh / q, 'upper_head': v_uh / q}
    tau['loop'] = tau_circ - (tau['downcomer'] + tau['lower_head'] + tau_core
                              + tau['upper_head'])
    return {'mesh': mesh, 'n': nr * nz, 'vf': vflat, 'q': q, 'v_core': v_core, 'v_ring': v_ring,
            'v_dc': v_dc, 'v_lh': v_lh, 'v_uh': v_uh, 'frac': v_ring / v_core, 'rings': rings,
            'dc': dc, 'lower': lower, 'upper': upper, 'heads': heads, 'tau': tau,
            'tau_core': tau_core, 'r': r,
            't_dc': np.array([vflat[b] for b in dc]) / q,
            't_ring': [tau_core * np.array([vflat[b] for b in rr]) / v_ring[i]
                       for i, rr in enumerate(rings)],
            'w_lower': np.array([vflat[b] for b in lower]) / v_lh,
            'w_upper': np.array([vflat[b] for b in upper]) / v_uh}


def _g(x):
    """1 - (1 - exp(-x))/x without cancellation (series below |x| = 0.05)."""
    if abs(x) < 0.05:
        return sum((-1) ** (k + 1) * x ** k / math.factorial(k + 1) for k in range(1, 13))
    return (x + np.expm1(-x)) / x


def own_emission(net, lam, s=0.0):
    """(E(s) [d', d], L(d) at s = 0 (NaN off the network), covered bins) of
    the closed form in the module docstring."""
    n, tau = net['n'], net['tau']
    mu = lam + s
    dt = complex if s != 0 else float
    plug_head = net['heads'] == 'plug_compartment'

    def plug_pass(bins, times, w, e, col):
        for b, t in zip(bins, times):
            e[b, col] += w * (lam / mu) * (-np.expm1(-mu * t))
            w = w * np.exp(-mu * t)
        return w

    def head_pass(which, w, e, col):
        bins, wts, t = net[which], net['w_' + which], tau[which + '_head']
        if plug_head:
            dec, out = w * (lam / mu) * (-np.expm1(-mu * t)), w * np.exp(-mu * t)
        else:
            dec, out = w * lam * t / (1 + mu * t), w / (1 + mu * t)
        for b, wt in zip(bins, wts):
            e[b, col] += dec * wt
        return out

    def downstream(after, w, e, col):
        order = ('downcomer', 'lower', 'rings', 'upper')
        for reg in order[order.index(after) + 1:]:
            if reg in ('lower', 'upper'):
                w = head_pass(reg, w, e, col)
            else:
                w = sum(plug_pass(rr, net['t_ring'][i], w * net['frac'][i], e, col)
                        for i, rr in enumerate(net['rings']))
        return w                                     # at the loop inlet

    one = np.zeros((n, 1), dtype=dt)
    w = plug_pass(net['dc'], net['t_dc'], 1.0, one, 0)
    w_in = downstream('downcomer', w, one, 0)
    t_loop = net['r'] * np.exp(-mu * tau['loop'])
    a = w_in * t_loop                                # circuit transmission
    circ = one[:, 0]
    e = np.zeros((n, n), dtype=dt)
    ell = np.full(n, np.nan)
    covered = net['dc'] + net['lower'] + [b for rr in net['rings'] for b in rr] + net['upper']

    def created_plug(bins, times, k, col):
        t = times[k]
        e[bins[k], col] += (lam / mu) * _g(mu * t)
        return plug_pass(bins[k + 1:], times[k + 1:], -np.expm1(-mu * t) / (mu * t), e, col)

    for col in covered:
        if col in net['dc']:
            w = created_plug(net['dc'], net['t_dc'], net['dc'].index(col), col)
            wl = downstream('downcomer', w, e, col)
        elif col in net['lower'] or col in net['upper']:
            which = 'upper' if col in net['upper'] else 'lower'
            t = tau[which + '_head']
            if plug_head:
                out = -np.expm1(-mu * t) / (mu * t)
                dec = (lam / mu) * _g(mu * t)
            else:
                out, dec = 1 / (1 + mu * t), lam * t / (1 + mu * t)
            for b, wt in zip(net[which], net['w_' + which]):
                e[b, col] += dec * wt
            wl = out if which == 'upper' else downstream('lower', out, e, col)
        else:
            i = next(i for i, rr in enumerate(net['rings']) if col in rr)
            rr = net['rings'][i]
            w = created_plug(rr, net['t_ring'][i], rr.index(col), col)
            wl = downstream('rings', w, e, col)
        e[:, col] += wl * t_loop / (1 - a) * circ
        if s == 0:
            surv = np.exp(-lam * tau['loop'])
            ell[col] = wl * ((1 - surv) + surv * (1 - net['r'])) / (1 - a)
    return e, ell, covered


def own_network_record(net):
    """The product record's region list as this module expects it."""
    regs = [{'id': 'downcomer', 'kind': 'plug', 'bins': net['dc'], 'times_s': net['t_dc']},
            {'id': 'lower_head', 'kind': net['heads'], 'bins': net['lower'],
             'residence_s': net['tau']['lower_head'], 'emission_weights': net['w_lower']}]
    regs += [{'id': f'ring_{i}', 'kind': 'plug', 'bins': rr, 'times_s': net['t_ring'][i]}
             for i, rr in enumerate(net['rings'])]
    regs.append({'id': 'upper_head', 'kind': net['heads'], 'bins': net['upper'],
                 'residence_s': net['tau']['upper_head'], 'emission_weights': net['w_upper']})
    conn = {('loop', 'downcomer'): 1.0, ('downcomer', 'lower_head'): 1.0,
            ('upper_head', 'loop'): 1.0}
    for i in range(len(net['rings'])):
        conn[('lower_head', f'ring_{i}')] = float(net['frac'][i])
        conn[(f'ring_{i}', 'upper_head')] = 1.0
    return regs, conn


def assert_network_record(rec, net, rel=1e-13):
    """A product network record (``FlowNetwork.record()``) against the own N0/N1."""
    regs, conn = own_network_record(net)
    got = {r['id']: r for r in rec['regions']}
    assert [r['id'] for r in rec['regions']] == [r['id'] for r in regs]
    for want in regs:
        r = got[want['id']]
        assert r['kind'] == want['kind'], want['id']
        assert list(r['bins']) == list(want['bins']), want['id']
        for key in ('times_s', 'emission_weights'):
            if key in want:
                np.testing.assert_allclose(r[key], want[key], rtol=rel, atol=0,
                                           err_msg=f'{want["id"]} {key}')
        if 'residence_s' in want:
            assert r['residence_s'] == pytest.approx(want['residence_s'], rel=rel, abs=0)
    got_conn = {(c['from'], c['to']): c['fraction'] for c in rec['connections']}
    assert set(got_conn) == set(conn)
    for k, f in conn.items():
        assert got_conn[k] == pytest.approx(f, rel=rel, abs=0), k
    assert rec['loop']['return_fraction'] == net['r']
    assert rec['loop']['time_s'] == pytest.approx(net['tau']['loop'], rel=rel, abs=0)
    meta = rec['meta']
    assert meta['flow_rate_cm3_s'] == pytest.approx(net['q'], rel=rel, abs=0)
    assert meta['tau_core_s'] == net['tau_core']
    for key, t in (('tau_downcomer_s', 'downcomer'), ('tau_lower_head_s', 'lower_head'),
                   ('tau_upper_head_s', 'upper_head'), ('tau_loop_s', 'loop')):
        assert meta[key] == pytest.approx(net['tau'][t], rel=rel, abs=0), key
    np.testing.assert_allclose(meta['volume_ring_cm3'], net['v_ring'], rtol=rel, atol=0)
    assert meta['network'] == ('N0' if net['heads'] == 'mixed' else 'N1')


# ----------------------------------------------------------------- readings
def f2_verdict(r: float) -> str:
    """Card P8 F2: |r| <= 0.15 consistent; 0.15-0.30 a register entry; above, stop."""
    a = abs(r)
    return 'consistent' if a <= 0.15 else ('register' if a <= 0.30 else 'stop')


def f3_verdict(q: float) -> str:
    """Card P8 F3: |q| <= 0.05 consistent; 0.05-0.15 a register entry; above, stop."""
    a = abs(q)
    return 'consistent' if a <= 0.05 else ('register' if a <= 0.15 else 'stop')


def k_relative(k, ref):
    """max over (replica, detector, mode) of max_omega |K - K_ref| / max_omega |K_ref|
    (K[replica, omega, detector, mode]; abs-max denominators, AGENTS numerics rule)."""
    k, ref = np.asarray(k), np.asarray(ref)
    return float((np.abs(k - ref).max(axis=1) / np.abs(ref).max(axis=1)).max())


def drho_pcm(k_flow, k_static):
    """Card D7: (1/k_flow - 1/k_static) x 1e5, positive a loss."""
    return (1.0 / np.asarray(k_flow) - 1.0 / np.asarray(k_static)) * 1e5


def f2_band(drho, kernel_means):
    """(mean, se_rep, se_ker, half-width) of card F2 / D4 / P7b3."""
    d = np.asarray(drho, float)
    se_rep = float(d.std(ddof=1) / np.sqrt(d.size))
    a, b = kernel_means
    se_ker = abs(a - b) / 2.0
    return float(d.mean()), se_rep, se_ker, K_STAT * math.sqrt(se_rep ** 2 + se_ker ** 2)


# =================================================================== CI: the cases
@lru_cache(maxsize=None)
def _case(name):
    return config.load_tfm_case(CFG / name)


@lru_cache(maxsize=None)
def _raw(name):
    return yaml.safe_load((CFG / name).read_text())


def _n0(tau_core=TAU_CORE_ORNL, circuit=TAU_CIRCUIT, heads='mixed'):
    return {'volume_record': {'path': VOLUME_RECORD_PATH, 'sha256': VOLUME_RECORD_SHA},
            'network': {'kind': 'msre', 'heads': heads, 'tau_core_s': tau_core,
                        'tau_circuit_s': circuit, 'return_fraction': 1.0}}


def _flow(op):
    f = op.get('flow')
    if f is None:
        return None
    return {'volume_record': {k: f['volume_record'][k] for k in ('path', 'sha256')},
            'network': dict(f['network'])}


def _columns(op, mesh):
    dc = op.get('delayed_columns')
    if dc is None:
        return None
    assert dc['mesh'] == mesh
    return dc['id'], tuple((r['id'], r['sha256']) for r in dc['replicas'])


P7A = (P7A_SET_ID, P7A_KERNELS)
OPERATOR_P4 = {'grouping': 'pooled', 'normalization': 'critical', 'kernel_policy': 'two_moment',
               'delayed_kernel': 'element', 'shape_source': 'pooled'}


@pytest.mark.parametrize('case', list(CASES))
def test_cases_load_on_p4s_inputs_and_operator(case):
    """Every P8 case loads, at 12 threads (C15), on P4's exports, gate record,
    modes, detectors and regions (P4's case of the same mesh), with P4's
    operator (pooled, critical, two_moment, element, pooled shapes) and
    applicability by the loader."""
    c = _case(CASES[case])
    p4 = _case(P4_CASES[CASE_MESH[case]])
    assert c['threads'] == 12
    assert c['source']['kind'] == 'exports' and c['source']['mesh'] == CASE_MESH[case]
    rep = [(r['id'], r['sha256']) for r in c['source']['replicas']]
    assert rep == [(r['id'], r['sha256']) for r in p4['source']['replicas']]
    assert len(rep) == 5
    assert [(g['id'], g['sha256']) for g in c['source']['gate_records']] == \
        [(g['id'], g['sha256']) for g in p4['source']['gate_records']]
    for key in ('modes', 'detectors', 'regions'):
        assert c[key] == p4[key], key
    for key, val in OPERATOR_P4.items():
        assert c['operator'][key] == val, key
    if case != 'C2_fine':
        assert c['frequency'] == p4['frequency']
    assert c['verification']['max_backward_error'] == 1e-12


@pytest.mark.parametrize('case', ['C2', 'C1'])
def test_primary_is_n0_with_the_p7_columns(case):
    """C2 and C1 primaries: N0 of def. D6 with the ORNL core time (9.4 s, 25.2
    s circuit, r = 1, mixed heads; C1-C4) on the pinned P1 volume record, and
    the P7a set with both kernels in set order (C9) on the case's mesh."""
    c = _case(CASES[case])
    assert _flow(c['operator']) == _n0()
    assert _columns(c['operator'], CASE_MESH[case]) == P7A


@pytest.mark.parametrize('case', ['C2', 'C1'])
def test_variants_of_record(case):
    """The P8 variants: heads_plug (N1, C2), flow_off stagnant with the P7
    columns (C6, C7), family on eigen columns with N0 (Q35), n0_dulla (8.4 s,
    K2), tau_L +- 10 % as 25.2 s +- 0.1 tau_L (C5), all else the primary's."""
    c = _case(CASES[case])
    mesh = CASE_MESH[case]
    v = {x['id']: x for x in c['variants']}
    assert tuple(v) == VARIANTS
    for vid, var in v.items():
        for key, val in OPERATOR_P4.items():
            if not (vid == 'family' and key == 'grouping'):
                assert var[key] == val, (vid, key)
    assert v['family']['grouping'] == 'family'
    assert _flow(v['heads_plug']) == _n0(heads='plug_compartment')
    assert _columns(v['heads_plug'], mesh) == P7A
    assert v['flow_off']['flow']['network'] == {'kind': 'stagnant'}
    assert v['flow_off']['flow']['volume_record']['sha256'] == VOLUME_RECORD_SHA
    assert _columns(v['flow_off'], mesh) == P7A
    assert _flow(v['family']) == _n0() and v['family'].get('delayed_columns') is None
    assert _flow(v['n0_dulla']) == _n0(tau_core=TAU_CORE_DULLA)
    assert _columns(v['n0_dulla'], mesh) == P7A
    plus = v['tau_loop_plus10']['flow']['network']['tau_circuit_s']
    minus = v['tau_loop_minus10']['flow']['network']['tau_circuit_s']
    assert minus < TAU_CIRCUIT < plus
    assert plus - TAU_CIRCUIT == pytest.approx(0.1 * TAU_L_N0, rel=1e-12)
    assert TAU_CIRCUIT - minus == pytest.approx(0.1 * TAU_L_N0, rel=1e-12)
    for vid, circ in (('tau_loop_plus10', plus), ('tau_loop_minus10', minus)):
        assert _flow(v[vid]) == _n0(circuit=circ)
        assert _columns(v[vid], mesh) == P7A


def test_cross_mesh_is_c1_with_n0_and_the_set():
    """C2's cross mesh: mesh C1 (C11), N0, the P7a set aggregated on C1 (C10)."""
    cm = _case(CASES['C2'])['reporting']['cross_mesh']
    assert cm['id'] == 'C1' and cm['mesh'] == 'C1'
    assert _flow(cm['operator']) == _n0()
    assert _columns(cm['operator'], 'C1') == P7A
    for key, val in OPERATOR_P4.items():
        assert cm['operator'][key] == val


def test_companions_dc_eigen_fine():
    """C2_dc: P7 columns, no flow, no variants (F0's reference; C17). C2_eigen:
    N0 on eigen columns, no variants (C16). C2_fine: N0 with the P7 columns
    and flow_off over 1e-2..1e1 rad/s at >= 40 points per decade, log (C14)."""
    dc = _case(CASES['C2_dc'])
    assert dc['operator'].get('flow') is None and not dc['variants']
    assert _columns(dc['operator'], 'C2') == P7A
    eig = _case(CASES['C2_eigen'])
    assert _flow(eig['operator']) == _n0() and eig['operator'].get('delayed_columns') is None
    assert not eig['variants']
    fine = _case(CASES['C2_fine'])
    assert _flow(fine['operator']) == _n0() and _columns(fine['operator'], 'C2') == P7A
    fr = fine['frequency']
    assert fr['unit'] == 'rad/s' and fr['spacing'] == 'log'
    assert fr['min'] == 1e-2 and fr['max'] == 1e1
    decades = math.log10(fr['max'] / fr['min'])
    assert (fr['n_points'] - 1) / decades >= 40
    v = {x['id']: x for x in fine['variants']}
    assert tuple(v) == ('flow_off',)
    assert v['flow_off']['flow']['network'] == {'kind': 'stagnant'}
    assert _columns(v['flow_off'], 'C2') == P7A


@pytest.mark.parametrize('case', ['C2', 'C1'])
def test_register_and_gates_of_the_flowing_cases(case):
    """The flow register (not the static one, C13) pinned by its file's sha256,
    require_registered; P4's S1 identity thresholds and the additivity
    partitions; the D4 band (k_stat 2, pooled bias above 100 rad/s)."""
    c = _case(CASES[case])
    reg = c['reporting']['register']
    assert reg['path'] == REGISTER_REL and reg['require_registered'] is True
    assert reg['sha256'] == hashlib.sha256((CFG / REGISTER_REL).read_bytes()).hexdigest()
    assert not reg['sha256'].startswith(STATIC_REGISTER_SHA_PREFIX)
    ident = c['verification']['identity']
    assert ident['k_rtol'] == 1e-12 and ident['parameters_rtol'] == 1e-10
    assert ident['residue'] == {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}
    assert ident['additivity']['rtol'] == 1e-13
    assert ident['additivity']['partitions'] == [
        {'total': 'nu', 'parts': ['nu_core', 'nu_downcomer', 'nu_lower_head', 'nu_upper_head']},
        {'total': 'nu_core', 'parts': ['nu_core_lower', 'nu_core_upper']}]
    band = c['reporting']['statistics']['band']
    assert band['k_stat'] == K_STAT and band['pooled_bias_above_rad_s'] == 1e2


def _with_edit(tmp_path, name, edit):
    """The committed case rewritten by ``edit(dict)`` into tmp_path (its
    register copied beside it), loaded."""
    d = tmp_path / 'configs' / 'tfm'
    (d / 'registers').mkdir(parents=True)
    (d / REGISTER_REL).write_bytes((CFG / REGISTER_REL).read_bytes())
    raw = yaml.safe_load((CFG / name).read_text())
    edit(raw)
    p = d / name
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return config.load_tfm_case(p)


def _drop_family_null(raw):
    for v in raw['variants']:
        if v['id'] == 'family':
            del v['delayed_columns']


def _drop_cross_columns(raw):
    del raw['reporting']['cross_mesh']['operator']['delayed_columns']


def _drop_cross_flow(raw):
    del raw['reporting']['cross_mesh']['operator']['flow']


@pytest.mark.parametrize('edit', [_drop_family_null, _drop_cross_columns, _drop_cross_flow],
                         ids=['family_with_the_set', 'cross_mesh_no_columns',
                              'cross_mesh_no_flow'])
def test_loader_refusals_that_must_stay(tmp_path, edit):
    """C8 (family with the pooled set: Q35) and C10 (the cross mesh without
    the set or without flow) are refused by the loader (ConfigError)."""
    with pytest.raises(config.ConfigError):
        _with_edit(tmp_path, CASES['C2'], edit)


def test_an_unedited_rewrite_still_loads(tmp_path):
    """The rewrite of the refusal test alone is accepted (its refusals are the edits')."""
    c = _with_edit(tmp_path, CASES['C2'], lambda raw: None)
    assert tuple(x['id'] for x in c['variants']) == VARIANTS


# =================================================================== CI: synthetic N0
PHI32 = 0.1292957219416082


def synthetic_c2_world():
    """A C2-shaped volume record of this module: bin volumes from card D2's
    edges; core rings with salt fractions varying by ring and layer, a basket
    (material 32) in rings 0-1 of six layers, the can without salt, a full
    downcomer, heads with dry bins, one head bin with salt at 0.5e-9 of its
    volume (salt, not fueled) and one at 3e-9 (fueled)."""
    r, z = np.array(C2_R), c2_z_edges()
    nr, nz = 12, 28
    area = np.pi * np.diff(r ** 2)
    v_bin = (np.diff(z)[:, None] * area[None, :]).ravel()
    v11 = np.zeros((nz, nr))
    v32 = np.zeros((nz, nr))
    for iz in range(4, 24):
        for ir in range(10):
            v11[iz, ir] = 0.20 + 0.007 * ir + 0.002 * ((iz * 7) % 5)
        v11[iz, 11] = 1.0
    for iz in range(8, 14):
        v32[iz, 0] = 0.30
        v32[iz, 1] = 0.12
    for iz in list(range(4)) + list(range(24, 28)):
        for ir in range(nr):
            if (ir + iz) % 5 != 3:
                v11[iz, ir] = 0.45 + 0.03 * ((ir * 3 + iz) % 4)
    v11[1, 3] = 0.5e-9
    v11[26, 9] = 3e-9
    v11 = v11.ravel() * v_bin
    v32 = v32.ravel() * v_bin
    v_eq = v11 + PHI32 * v32
    return {'C2_V11': v11, 'C2_V32': v32, 'C2_V_salt_eq': v_eq, 'C2_bin_volume': v_bin,
            'C2_r_edges': r, 'C2_z_edges': z}


class _Mesh:
    def __init__(self, r, z):
        self.kind, self.r_edges, self.z_edges = 'cylindrical', r, z
        self.n_bins = (len(r) - 1) * (len(z) - 1)


class _DS:
    """The two things run_tfm._flow_volumes reads of an export."""
    def __init__(self, arrays, mesh):
        self.meshes = {mesh: _Mesh(arrays[f'{mesh}_r_edges'], arrays[f'{mesh}_z_edges'])}

    def has(self, *a):
        return False

    def load(self, *a):
        raise AssertionError('not reached')


def _product_volumes(arrays, mesh, fueled=None):
    vr = {'arrays': arrays, 'path': 'synthetic',
          'record': {'fueled_bins': {mesh: fueled or []}}}
    return run_tfm._flow_volumes(vr, _DS(arrays, mesh), mesh)


@pytest.fixture(scope='module')
def world():
    a = synthetic_c2_world()
    vol, fueled, info = _product_volumes(a, 'C2')
    return a, vol, fueled, info


def test_synthetic_volumes_follow_the_fueled_rule_and_q20(world):
    """run_tfm._flow_volumes: V_salt_eq (the basket counted, Q20) on the bins
    above 1e-9 V_bin, 0 elsewhere (N1: not V_11 > 0, not V_11)."""
    a, vol, fueled, info = world
    own = own_volumes(a['C2_V_salt_eq'], a['C2_bin_volume'])
    assert np.array_equal(vol, own)
    assert np.array_equal(fueled, own > 0)
    assert not fueled[1 * 12 + 3] and a['C2_V11'][1 * 12 + 3] > 0     # salt, not fueled
    assert fueled[26 * 12 + 9]
    assert info['basket_salt_share'] == pytest.approx(
        PHI32 * a['C2_V32'].sum() / own.sum(), rel=1e-12)


@pytest.mark.parametrize('heads', ['mixed', 'plug_compartment'])
@pytest.mark.parametrize('tau_core', [TAU_CORE_ORNL, TAU_CORE_DULLA])
def test_synthetic_network_against_the_own_rebuild(world, heads, tau_core):
    """tflow.msre_network on the product's volumes against the own N0/N1:
    bins and their order (downcomer -z: N4), per-bin times, head residence per
    head (N5), emission weights, ring fractions by salt volume (N3), Q =
    V_core/tau_core (N2), loop time."""
    a, vol, _, _ = world
    net = own_network(vol, 'C2', tau_core=tau_core, heads=heads)
    assert net['tau']['loop'] > 0
    pn = tflow.msre_network(vol, 'C2', heads=heads, tau_core_s=tau_core,
                            tau_circuit_s=TAU_CIRCUIT, return_fraction=1.0)
    assert_network_record(pn.record(), net)


LAMBDAS = (0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01)
S_VALUES = (0.0, 2j * np.pi / TAU_CIRCUIT, 1j, 0.3 + 5j, 40j)


@pytest.fixture(scope='module')
def synthetic_networks(world):
    _, vol, _, _ = world
    out = {}
    for heads in ('mixed', 'plug_compartment'):
        net = own_network(vol, 'C2', heads=heads)
        pn = tflow.msre_network(vol, 'C2', heads=heads, tau_core_s=TAU_CORE_ORNL,
                                tau_circuit_s=TAU_CIRCUIT)
        out[heads] = (net, pn)
    return out


@pytest.mark.parametrize('heads', ['mixed', 'plug_compartment'])
def test_synthetic_emission_against_the_closed_form(synthetic_networks, heads):
    """E_f(s) of the product network against the closed form, every family-like
    lambda and s (DC, the first circulation harmonic, 1 rad/s, a damped and a
    fast point): max |dE| <= 1e-13 max |E|."""
    net, pn = synthetic_networks[heads]
    for lam in LAMBDAS:
        for s in S_VALUES:
            e, _, _ = own_emission(net, lam, s)
            pe = pn.emission(lam, s)
            err = np.abs(e - pe).max() / np.abs(pe).max()
            assert err <= 1e-13, (lam, s, err)


@pytest.mark.parametrize('heads', ['mixed', 'plug_compartment'])
def test_synthetic_out_of_model_and_conservation(synthetic_networks, heads):
    """FL1 on the synthetic N0/N1: the product's L(d) against the closed form
    (1e-14), sum_d' E(0) + L - 1 <= 1e-13 on both, E(0) >= 0, zero columns off
    the network."""
    net, pn = synthetic_networks[heads]
    for lam in LAMBDAS:
        e, ell, cov = own_emission(net, lam, 0.0)
        pl = pn.out_of_model(lam)
        assert np.abs(ell[cov] - pl[cov]).max() <= 1e-14
        assert np.isnan(pl[np.setdiff1d(np.arange(net['n']), cov)]).all()
        assert np.abs(e[:, cov].sum(axis=0) + ell[cov] - 1).max() <= 1e-13
        c = pn.conservation(lam)
        assert c['max_abs_defect'] <= 1e-13 and c['min_E0'] >= 0
        pe = pn.emission(lam, 0.0)
        off = np.setdiff1d(np.arange(net['n']), cov)
        assert not pe[:, off].any()


def test_synthetic_loop_time_stop():
    """tau_L <= 0 is the card's stop (TFMDataError): a circuit shorter than the
    in-model times."""
    a = synthetic_c2_world()
    vol = own_volumes(a['C2_V_salt_eq'], a['C2_bin_volume'])
    net = own_network(vol, 'C2')
    in_model = TAU_CIRCUIT - net['tau']['loop']
    with pytest.raises(TFMDataError):
        tflow.msre_network(vol, 'C2', tau_core_s=TAU_CORE_ORNL, tau_circuit_s=in_model * 0.999)


def test_reading_functions():
    """F2/F3 bands are inclusive at 0.15/0.30 and 0.05/0.15 (R11); the K
    comparison is per (replica, detector, mode) over omega with abs-max
    denominators (R1: a small observable off by 1e-10 of itself fails although
    1e-15 of the global maximum)."""
    assert f2_verdict(0.15) == 'consistent' and f2_verdict(-0.15) == 'consistent'
    assert f2_verdict(np.nextafter(0.15, 1)) == 'register'
    assert f2_verdict(0.30) == 'register' and f2_verdict(np.nextafter(0.30, 1)) == 'stop'
    assert f3_verdict(0.05) == 'consistent' and f3_verdict(np.nextafter(0.05, 1)) == 'register'
    assert f3_verdict(0.15) == 'register' and f3_verdict(np.nextafter(0.15, 1)) == 'stop'
    ref = np.ones((2, 5, 2, 2), dtype=complex)
    ref[:, :, 1, 1] = -1e-5                       # small, all negative
    k = ref.copy()
    k[1, 2, 1, 1] *= 1 + 1e-10
    assert k_relative(k, ref) == pytest.approx(1e-10, rel=1e-5)
    assert np.abs(k - ref).max() / np.abs(ref).max() < 1e-13      # the global reading
    assert drho_pcm(0.99, 1.0) == pytest.approx(1e5 * (1 / 0.99 - 1), rel=1e-15)
    mean, se, sek, half = f2_band([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 2.5])
    assert (mean, sek) == (3.0, 0.25)
    assert se == pytest.approx(math.sqrt(2.5 / 5), rel=1e-15)
    assert half == pytest.approx(2 * math.sqrt(0.5 + 0.0625), rel=1e-15)


# =================================================================== records
def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _runs_root():
    """The directory holding 00runs/: this checkout's, or the main worktree's
    of a linked one (git rev-parse --git-common-dir)."""
    cands = [ROOT / '00runs']
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            common = common if common.is_absolute() else ROOT / common
            cands.append(common.resolve().parent / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_dir(c / RECORD) or readable_dir(c / VOLUMES):
            return c
    return None


RUNS = _runs_root()


def _need(*rels) -> Path:
    if RUNS is None or not all(readable_file(RUNS / r) for r in rels):
        pytest.skip('P8 records of record not present or unreadable (00runs)')
    return RUNS


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _rec(case):
    """(manifest, npz dict) of a P8 record, after checking both pinned sha256."""
    rels = [RECORD / case / 'manifest.json', RECORD / case / 'tfm_kernel.npz']
    root = _need(*rels)
    for rel in rels:
        key = f'{case}/{rel.name}'
        assert _sha(root / rel) == RECORD_SHA[key], key
    m = json.loads((root / rels[0]).read_text())
    with np.load(root / rels[1], allow_pickle=False) as z:
        return m, {k: np.array(z[k]) for k in z.files}


@lru_cache(maxsize=None)
def _volumes():
    root = _need(VOLUMES / 'volume_record.json', VOLUMES / 'volumes.npz')
    assert _sha(root / VOLUMES / 'volume_record.json') == VOLUME_RECORD_SHA
    assert _sha(root / VOLUMES / 'volumes.npz') == VOLUMES_NPZ_SHA
    with np.load(root / VOLUMES / 'volumes.npz', allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


# The record tests were collapsed by TASK-20261130-01 P6 into the record pin, the verdict pin
# and one reader smoke per record format; the element-by-element re-derivations (F0-F4 from
# the arrays, the network rebuilt from the volume record, W2 against p8a-r2) are at
# refs/test-trim/pre-p6.

EVAL_REL = RECORD / 'eval' / 'p8_eval.json'
EVAL_SHA = '9e2488ee9928e4f095039892c1268823a8b45c6095b2427432f542c7a3f9e84e'


def test_records_p6_record_pin():
    """The record pin: the record has no hash list of its own, so every file the verdict
    pin and the reader smokes read is pinned here (the ten run files of RECORD_SHA, the
    evaluation, the volume record); each run manifest's own artifact list
    (``artifacts_sha256``) names its npz by the pinned digest."""
    rels = [RECORD / k for k in RECORD_SHA] + [EVAL_REL, VOLUMES / 'volume_record.json',
                                               VOLUMES / 'volumes.npz']
    root = _need(*rels)
    for key, sha in RECORD_SHA.items():
        assert _sha(root / RECORD / key) == sha, key
    assert _sha(root / EVAL_REL) == EVAL_SHA
    assert _sha(root / VOLUMES / 'volume_record.json') == VOLUME_RECORD_SHA
    assert _sha(root / VOLUMES / 'volumes.npz') == VOLUMES_NPZ_SHA
    for case in CASES:
        m = json.loads((root / RECORD / case / 'manifest.json').read_text())
        assert m['artifacts_sha256']['tfm_kernel.npz'] == RECORD_SHA[f'{case}/tfm_kernel.npz']


def test_records_p6_verdict_pin():
    """The verdict pin: eval/p8_eval.json at its digest holds the judged words and values of
    record: no stop (F0-F3, additivity), F2 'consistent' with the readings pinned at P8
    (drho 216.0895 pcm, r = 0.0193 against 212 pcm, DALTON's 203 pcm reported), F3 'pass'
    (q = 0.028 <= 0.05), the beta^op ratio and the drho sensitivities; and every run's gates
    passed."""
    root = _need(EVAL_REL, *[RECORD / c / 'manifest.json' for c in CASES])
    assert _sha(root / EVAL_REL) == EVAL_SHA
    ev = json.loads((root / EVAL_REL).read_text())
    assert ev['stops'] == {'F0': False, 'F1': False, 'F2': False, 'F3': False,
                           'additivity': False}
    f2, f3, f4 = ev['F2'], ev['F3'], ev['F4']
    assert f2['reading'] == 'consistent' == f2_verdict(f2['ratio_minus_1_vs_212'])
    assert f2['drho_mean_pcm'] == F2_MEAN and f2['se_rep_pcm'] == F2_SE_REP
    assert f2['se_ker_pcm'] == F2_SE_KER and f2['per_kernel_mean_pcm'] == F2_KERNEL_MEANS
    assert f2['band_half_width_pcm'] == pytest.approx(F2_HALF, rel=1e-9, abs=0)
    assert f2['ratio_minus_1_vs_212'] == F2_R == F2_MEAN / MEASURED_PCM - 1
    assert f2['ratio_minus_1_vs_dalton_203'] == F2_DALTON_R
    assert f3['reading'] == 'pass' and f3['drho_C1_mean_pcm'] == F3_C1_MEAN
    assert f3['ratio_minus_1'] == F3_Q and f3_verdict(F3_Q) == 'consistent'
    assert f4['beta_op']['ratio_mean'] == F4_BETA_RATIO
    assert f4['additivity_pass'] is True and f4['backward_error_pass'] is True
    for lab, val in F4_SENS.items():         # the evaluation names family_vs_eigen 'family'
        key = 'family' if lab == 'family_vs_eigen' else lab
        assert f4['drho_sensitivity'][key]['delta_mean_pcm'] == pytest.approx(
            val, abs=PIN_ABS_PCM), lab
    for case in CASES:
        m = json.loads((root / RECORD / case / 'manifest.json').read_text())
        assert m['verification_passed'] is True, case
        assert all(g['pass'] is True for g in m['verification']['gates'].values()), case


def test_records_p6_reader_smoke_manifest_and_npz():
    """Reader smoke, run manifest (JSON) and kernel npz: ``msrnoise.tfm.readers`` reads C2's
    manifest and one npz array; the manifest's case, package and run heads are the pinned
    ones, and the npz's replica drho reproduce the evaluation's F2 values bit for bit (its
    mean is F2_MEAN)."""
    _rec('C2')                                       # both C2 files at their pinned digests
    root = _need(RECORD / 'C2' / 'manifest.json', RECORD / 'C2' / 'tfm_kernel.npz', EVAL_REL)
    _, m = readers.read_manifest(root / RECORD / 'C2')
    assert m['case_sha256'] == _case(CASES['C2'])['sha256']
    assert m['source_sha256'] == SOURCE_SHA and m['repo']['head'] == RECORD_HEAD
    d = readers.read_npz(root / RECORD / 'C2' / 'tfm_kernel.npz', 'flow_drho_circ_pcm')
    ev = json.loads((root / EVAL_REL).read_text())
    assert [float(x) for x in d] == ev['F2']['drho_per_replica_pcm']
    assert float(d.mean()) == F2_MEAN


def test_records_p6_reader_smoke_volume_record():
    """Reader smoke, volume record (JSON + npz): the product reader
    ``run_tfm._load_volume_record`` binds the pinned record, its arrays are the npz's bit for
    bit, and the fueled bins of the C2 network it builds are the 298 that the C2 run of record
    recorded."""
    root = _need(VOLUMES / 'volume_record.json', VOLUMES / 'volumes.npz',
                 RECORD / 'C2' / 'manifest.json')
    vr = run_tfm._load_volume_record(root / VOLUMES, VOLUME_RECORD_SHA)
    a = _volumes()
    assert a['C2_V_salt_eq'].tobytes() == np.asarray(vr['arrays']['C2_V_salt_eq']).tobytes()
    _, info = run_tfm._flow_network(_n0(), vr, _DS(vr['arrays'], 'C2'), 'C2', 'probe')
    m = json.loads((root / RECORD / 'C2' / 'manifest.json').read_text())
    assert info['volumes']['n_fueled'] == m['flow']['networks']['primary']['volumes'][
        'n_fueled'] == 298
