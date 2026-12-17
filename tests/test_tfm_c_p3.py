"""TFM-C P3: the manufactured deterministic TFM, the TFM case schema and
loader, the ``run_tfm`` CLI and the V5 CI case.

Card TASK-20261002-02, phase P3. Everything is derived here from the card
and the FV definitions, not taken from :mod:`msrnoise.tfm.manufactured`:

* **Structure.** An independent FV operator ``A = Sigma_a - L`` (own
  reflecting Laplacian on graded cells), the per-birth production transfer
  ``P(s)[d, b] = nu_Sigma_f vol_d (s/v + A)^-1[d, b] / vol_b`` and the
  moments ``M_n = n! nu_Sigma_f vol_d [(A^-1 V^-1)^n A^-1]_db / vol_b``
  (also as the Taylor coefficients of P), the criticality facts of the
  uniform reflecting medium (k = nu_Sigma_f/Sigma_a, x0 = vol/sum(vol),
  psi = 1, phi0 = 1/(Sigma_a sum(vol))), the born-type arrays in the joint
  normalization, in-cell precursor emission, the exact element kernel and
  its cancellation-free complement, and the element histograms against
  ``scipy.linalg.expm`` on the TFM-B P2 edges (``tools/tfm_b.time_edges(-8,
  -1, 10)``) plus the overflow bin, with containment. A graded mesh and a
  non-critical medium (k = 1.3) make the vol_d/vol_b factor and the
  critical normalization observable; the V5 slab is uniform with k = 1.
* **V5.** The FV reference is built here from ``operators.noise_block``
  (with nu_Sigma_f/k) and the stacked right-hand sides ``[b_n; b_C]`` of
  ``perturbations.fission_forcing`` (nu modes) and ``absorption_source``
  (closure B), solved dense, with the births / production / flux
  observables written out here. The exact-kernel TFM (every grouping)
  equals it to <= 1e-9 (abs-max denominators per detector and mode, and
  pointwise) over 1e-2..1e4 rad/s. The uniform modes on the total
  detectors also equal the point-kinetics closed forms
  ``N(1+sT)/D``, ``(1+sT)/D``, ``-N/D``, ``-1/D`` (D = 1+sT-N) and the
  dominant eigenvalue of the exact K_hat is ``mu = N/(1+sT)``.
* **Kernel-form report.** The exponential-form response is recomputed here
  on the cell space, the closed-loop rule from the independent moments and
  mu; the assertions are pinned with margin (closed-loop ratio in [0.95,
  1.01] for omega T <= 0.1 against the gate [0.5, 2]; two_moment and gamma
  at most 0.5 x exponential for omega T <= 1; binned_moment at most 0.75 x
  raw binned for omega T <= 0.5), never bitwise.
* **Loader.** Every rejection the card lists (duplicate keys, non-finite
  numbers, reversed bounds, unknown and duplicate ids) and the further
  load-time rules (the reserved variant id ``primary``; one file pinned
  twice); ``physics_sha256`` invariant under names, ids, paths, outputs,
  verification, the spelling of a region's cells (``x_range_cm``,
  ``bins``, ``bin_range``), the order and spelling of a production
  ``types`` list (and, on a manufactured source, its set written as a
  keyword), a manufactured full-mesh region, integer-vs-float frequency
  bounds, and repeated kernel-policy forms; and sensitive to the npz
  sha256 pins and the model choices (the exports' default kernel policy
  resolved at load); ``sha256`` the hash of the resolved config.
* **CLI.** The V5 CI case as CI runs it (``python -m``; exit 0, manifest
  contents), the ``.writing`` lock, an existing output refused, the
  manifest written last through a temporary file, exit 1 with
  ``verification_passed: false`` for each gate, exit 2 with nothing
  written (invalid config, thread mismatch, export pin mismatch, export
  region outside the mesh), the exports path on P1 synthetic exports (with
  the fixed-source binding, and without it: the no-binding fallback text,
  TASK-20261011-01 B85), and ``repo_state`` for an installed package. Operator labels: a repeated
  label (a variant ``primary``, two equal variant ids) is refused before
  anything is computed even with the loader bypassed, an npz array is
  never written twice, replica labels are unique, and the per-operator
  records are keyed by mode and detector id (names may repeat).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import yaml

import msrnoise
from msrnoise import config, noise, operators, perturbations, tfm
from msrnoise.mesh import Mesh1D
from msrnoise.tfm import manufactured as mf
from msrnoise.workflows import run_tfm

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
PYPATH = str(PKG.parent)
CASE_V5 = ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'
MATERIAL = ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml'
GEOMETRY = ROOT / 'configs' / 'geometries' / 'slab_1d_uniform.yaml'
OMEGA_V5 = np.logspace(-2.0, 4.0, 61)
T_V5 = 1.0 / (2.2e5 * 1.0e-2)          # msr_1g_baseline 1/(v Sigma_a) [s]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rel_absmax(got, ref, axis=0):
    """max |got - ref| / max |ref| along ``axis`` (abs-max denominators),
    worst over the remaining axes."""
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.max(np.abs(got - ref).max(axis=axis) / np.abs(ref).max(axis=axis)))


def _rel_point(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.max(np.abs(got - ref) / np.abs(ref)))


# ======================================================= independent model

def lap_reflecting(widths, D):
    """FV div(D grad) on contiguous cells with reflecting ends: the face
    between cells i and i+1 carries D (phi_i+1 - phi_i)/h_i (h_i: center
    distance), divided by each cell's own width."""
    w = np.asarray(widths, dtype=float)
    n = w.size
    lap = np.zeros((n, n))
    for i in range(n - 1):
        c = D / (0.5 * (w[i] + w[i + 1]))
        lap[i, i] -= c / w[i]
        lap[i, i + 1] += c / w[i]
        lap[i + 1, i + 1] -= c / w[i + 1]
        lap[i + 1, i] += c / w[i + 1]
    return lap


class Ref:
    """The manufactured system written out from the card (no package code)."""

    def __init__(self, widths, medium, precursors):
        self.vol = np.asarray(widths, dtype=float)
        n = self.n = self.vol.size
        self.D, self.v = float(medium['D']), float(medium['v'])
        self.sa, self.nsf = float(medium['sigma_a']), float(medium['nu_sigma_f'])
        self.beta = np.array([float(p['beta']) for p in precursors])
        self.lam = np.array([float(p['lambda']) for p in precursors])
        self.bt = float(self.beta.sum())
        self.frac = np.concatenate([[1.0 - self.bt], self.beta])       # born-type shares
        self.A = self.sa * np.eye(n) - lap_reflecting(self.vol, self.D)
        self.Ainv = np.linalg.inv(self.A)
        self.k = self.nsf / self.sa
        self.vf = self.vol[:, None] / self.vol[None, :]                # vol_d / vol_b
        self.x0 = self.vol / self.vol.sum()
        self.phi0 = 1.0 / (self.sa * self.vol.sum())
        b = self.Ainv / self.v
        self.M = np.stack([math.factorial(m) * self.nsf * self.vf
                           * (np.linalg.matrix_power(b, m) @ self.Ainv) for m in range(3)])
        self.T = 1.0 / (self.v * self.sa)

    def R(self, s):
        return np.linalg.inv(s / self.v * np.eye(self.n) + self.A)

    def P(self, s):
        return self.nsf * self.vf * self.R(s)

    def N(self, s):
        s = np.asarray(s, dtype=complex)
        return 1.0 - np.sum(self.beta * s[..., None] / (self.lam + s[..., None]), axis=-1)

    def tail(self, t):
        """C(t) = nu_Sigma_f vol_d [A^-1 exp(-v A t)]_db / vol_b: the
        production after time t per unit birth (scipy expm)."""
        return self.nsf * self.vf * (self.Ainv @ scipy.linalg.expm(-self.v * t * self.A))


def material(path=MATERIAL):
    return config.load_yaml(path)


V5_MAT = material()
V5_GEO = config.load_yaml(GEOMETRY)
GRADED = np.array([1.0, 2.5, 0.7, 4.0, 1.6, 3.2, 0.9, 2.2, 5.0])     # cm, 9 cells
MED_K13 = {'D': 1.3, 'v': 2.2e5, 'sigma_a': 1.2e-2, 'nu_sigma_f': 1.56e-2, 'u': 0.0}
PREC_2 = [{'beta': 0.0021, 'lambda': 0.0124}, {'beta': 0.0043, 'lambda': 0.305}]


def graded_mesh(widths=GRADED):
    w = np.asarray(widths, dtype=float)
    return Mesh1D(np.cumsum(w) - w / 2, w, float(w.sum()))


@pytest.fixture(scope='module')
def graded():
    """A non-critical (k = 1.3) graded 9-cell slab, two families."""
    return mf.ManufacturedTFM(graded_mesh(), MED_K13, PREC_2), Ref(GRADED, MED_K13, PREC_2)


@pytest.fixture(scope='module')
def v5():
    """The V5 slab: msr_1g_baseline on slab_1d_uniform (64 cells, k = 1)."""
    model = mf.from_config(V5_MAT, V5_GEO)
    n = V5_GEO['n_cells']
    ref = Ref(np.full(n, V5_GEO['length_cm'] / n), V5_MAT['medium'], V5_MAT['precursors'])
    return model, ref


# ================================================================ structure

@pytest.mark.parametrize('which', ['graded', 'v5'])
def test_operator_criticality_and_steady_state(which, graded, v5):
    """A, A^-1, k = nu_Sigma_f/Sigma_a (exact on a uniform reflecting medium),
    x0 = vol/sum(vol) with M0 x0 = k x0, psi = 1 with 1^T M0 = k 1^T,
    phi0 = 1/(Sigma_a sum(vol)) per cell, and the critical medium
    nu_Sigma_f/k; the TFM operator's Perron root is k and its x0 the
    steady births (the born-type groups summed)."""
    model, ref = graded if which == 'graded' else v5
    assert model.n_bins == ref.n and model.n_families == ref.lam.size
    assert np.allclose(model.A, ref.A, rtol=1e-13, atol=1e-13 * np.abs(ref.A).max())
    assert _rel_point(model.Ainv, ref.Ainv) <= 1e-11
    assert model.k == pytest.approx(ref.k, rel=1e-15, abs=0)
    assert np.array_equal(model.x0, ref.x0) and np.array_equal(model.psi, np.ones(ref.n))
    m0 = ref.M[0]
    assert _rel_point(m0 @ ref.x0, ref.k * ref.x0) <= 1e-12
    assert _rel_point(np.ones(ref.n) @ m0, np.full(ref.n, ref.k)) <= 1e-12
    assert _rel_point(model.phi0, np.full(ref.n, ref.phi0)) <= 1e-12
    assert model.medium_critical['nu_sigma_f'] == pytest.approx(ref.sa, rel=1e-15, abs=0)
    assert model.beta_total == pytest.approx(ref.bt, rel=1e-15, abs=0)
    for grouping in ('pooled', 'family', 'blind'):
        op = model.operator(grouping, 'exact')
        assert op.k == pytest.approx(ref.k, rel=1e-12, abs=0) and op.k_norm == op.k
        assert op.sum_M == pytest.approx(ref.k, rel=1e-12, abs=0)
        assert _rel_point(op.bin_values(op.x0), ref.x0) <= 1e-12
        assert op.provenance['fingerprint'] == model.fingerprint
        assert op.provenance['k_exact'] == model.k


@pytest.mark.parametrize('which', ['graded', 'v5'])
def test_exact_production_transfer_and_moments(which, graded, v5):
    """P(s) = nu_Sigma_f vol_d (s/v + A)^-1[d, b] / vol_b (not divided by k)
    and M_n = n! nu_Sigma_f vol_d [(A^-1 V^-1)^n A^-1]_db / vol_b (<= 1e-11
    elementwise); M_n are the Taylor coefficients of P (P(s) = M0 - s M1 +
    s^2 M2/2 + O(s^3)); the declared element mean and second moment are
    M1/M0 and M2/M0. On the graded mesh the vol_d/vol_b factor differs
    from 1 by up to 7x and the transposed normalization is far off."""
    model, ref = graded if which == 'graded' else v5
    for n in range(3):
        assert _rel_point(model.moments[n], ref.M[n]) <= 1e-11, n
    assert _rel_point(model.mean_time, ref.M[1] / ref.M[0]) <= 1e-11
    assert _rel_point(model.second_moment, ref.M[2] / ref.M[0]) <= 1e-11
    for s in (1j * 7.0, 25.0 + 300j, 1j * 1e4):
        assert _rel_point(model.production_transfer(s), ref.P(s)) <= 1e-11
    s = 1j * 1e-3 / (ref.M[1] / ref.M[0]).max()       # s max(mean) = 1e-3: cubic <= 5e-10
    first = ref.M[0] - s * ref.M[1]
    got = model.production_transfer(s)
    assert np.max(np.abs(got - first - s ** 2 * ref.M[2] / 2) / ref.M[0]) <= 2e-9
    assert np.max(np.abs(got - first) / ref.M[0]) > 1e-7          # M2 is resolved
    if which == 'graded':
        transposed = ref.nsf * ref.vf.T * ref.Ainv              # vol_b / vol_d instead
        assert ref.vf.max() > 7 and _rel_point(transposed, ref.M[0]) > 0.5


@pytest.mark.parametrize('which', ['graded', 'v5'])
def test_born_type_arrays_moment_set_and_in_cell_precursor_emission(which, graded, v5):
    """Joint normalization per unit total steady birth rate (the TFM-B
    exports): nu_bt[t, d, b] = M0[d, b] w_t x0[b] (w = [1 - beta, beta_f]);
    the delayed production of family f in d, de_bt[..., f] = beta_f nu_bt,
    stays in d (in-cell emission: no dest-axis mixing); the absorption
    moments are Sigma_a vol_d n! [(A^-1 V^-1)^n A^-1]_db / vol_b w_t x0[b];
    the moment set is prompt (1 - beta) M x0, delayed beta_f M x0, total M x0
    (columns weighted by x0[b])."""
    model, ref = graded if which == 'graded' else v5
    t = ref.lam.size + 1
    s_jb = ref.frac[:, None] * ref.x0[None, :]
    want_nu = ref.M[0][None] * s_jb[:, None, :]
    assert model.nu_bt.shape == (t, ref.n, ref.n)
    assert _rel_point(model.nu_bt, want_nu) <= 1e-11
    assert model.de_bt.shape == (t, ref.n, ref.n, ref.lam.size)
    assert _rel_point(model.de_bt, want_nu[..., None] * ref.beta) <= 1e-11
    assert _rel_point(model.de_bt.sum(axis=3), ref.bt * want_nu) <= 1e-11
    ab = ref.sa / ref.nsf * ref.M                                   # per birth
    assert _rel_point(model.absorption_moments, ab[None] * s_jb[:, None, None, :]) <= 1e-11
    ms = model.moment_set()
    mx = ref.M * ref.x0[None, None, :]
    assert _rel_point(ms.total, mx) <= 1e-11
    assert _rel_point(ms.prompt, (1 - ref.bt) * mx) <= 1e-11
    assert _rel_point(ms.delayed, mx[..., None] * ref.beta) <= 1e-11
    assert ms.delayed_origin == 'tallied'
    rec = model.record()
    assert rec['precursor_emission'].startswith('in-cell')
    assert rec['applicability'] == 'manufactured_code_verification'
    assert rec['k'] == model.k and rec['n_cells'] == ref.n
    json.dumps(rec)


@pytest.mark.parametrize('which', ['graded', 'v5'])
def test_exact_element_kernel_and_its_cancellation_free_complement(which, graded, v5):
    """F[d, b](s) = R(s)[d, b] / A^-1[d, b] (F(0) = 1, 1 - F(0) = 0); 1 - F
    is computed without cancellation: at omega = 1e-6 rad/s (s T ~ 5e-10)
    it equals s mean - s^2 second/2 to <= 1e-8 relative, where the naive
    1 - R/A^-1 is off by ~1e-6. The exact_field carries both and the exact
    declared moments."""
    model, ref = graded if which == 'graded' else v5
    for s in (1j * 3.0, 1j * 2e3, 40.0 + 9e3j):
        f = model.kernel_F(s)
        assert _rel_point(f, ref.R(s) / ref.Ainv) <= 1e-10
        assert np.max(np.abs(model.kernel_one_minus_F(s) - (1 - f))) <= 1e-12
    assert np.array_equal(model.kernel_F(0.0), np.ones((ref.n, ref.n)))
    assert np.array_equal(model.kernel_one_minus_F(0.0), np.zeros((ref.n, ref.n)))
    s = 1j * 1e-6
    mean, second = ref.M[1] / ref.M[0], ref.M[2] / ref.M[0]
    lin = s * mean - s ** 2 * second / 2
    assert _rel_point(model.kernel_one_minus_F(s), lin) <= 1e-8
    naive = 1 - ref.R(s) / ref.Ainv
    assert _rel_point(naive, lin) > 1e-8                     # the cancellation is real
    ex = model.exact_field()
    assert _rel_point(ex.mean, mean) <= 1e-11 and _rel_point(ex.second, second) <= 1e-11


def test_tfm_b_p2_time_edges():
    """The histogram edges are tools/tfm_b.time_edges(-8, -1, 10): 72 edges
    [0, 1e-8, ..., 0.1] s (71 bins, 10 per decade after the first [0,
    1e-8))."""
    tb = _load('_tfm_b_for_tfm_c_p3', ROOT / 'tools' / 'tfm_b.py')
    edges = tb.time_edges(-8, -1, 10)
    assert edges.size == 72 and np.array_equal(mf.P2_TIME_EDGES, edges)
    assert mf.P2_TIME_EDGES[0] == 0.0
    assert mf.P2_TIME_EDGES[-1] == pytest.approx(0.1, rel=1e-15, abs=0)


def _expm_histogram(ref, edges, overflow_edge=True):
    tails = [ref.tail(t) for t in edges]
    bins = [tails[j] - tails[j + 1] for j in range(len(edges) - 1)]
    if overflow_edge:
        bins.append(tails[-1])
    return np.stack(bins, axis=2)


def test_histogram_on_the_p2_edges_against_expm(v5):
    """V5 slab, default edges: the element histograms are the exact
    production density integrated over the 71 P2 bins plus the overflow bin
    (72 time bins; edges plus 0.1 x 10^0.1 s), equal to the expm reference
    C(t_j) - C(t_j+1), C(t) = nu_Sigma_f vol_d [A^-1 exp(-v A t)]_db / vol_b
    (<= 1e-9 per element, abs-max over its bins); they contain M0 (<= 1e-12
    per element), are nonnegative, and the overflow share is exp(-v
    Sigma_a 0.1) (the flat mode)."""
    model, ref = v5
    h = model.histogram()
    a = h['a']
    assert a.shape == (ref.n, ref.n, 72) and h['n_time_bins'] == 72
    assert h['edges'].size == 73
    assert np.array_equal(h['edges'][:-1], mf.P2_TIME_EDGES)
    assert h['edges'][-1] == pytest.approx(0.1 * 10 ** 0.1, rel=1e-14, abs=0)
    assert np.all(a >= 0)
    want = _expm_histogram(ref, mf.P2_TIME_EDGES)
    err = np.abs(a - want).max(axis=2) / np.abs(want).max(axis=2)
    assert err.max() <= 1e-9
    cont = np.abs(a.sum(axis=2) - ref.M[0]) / ref.M[0]
    assert cont.max() <= 1e-12 and h['containment_max_rel'] <= 1e-12
    assert h['overflow_share'] == pytest.approx(math.exp(-ref.v * ref.sa * 0.1), rel=1e-6, abs=0)
    assert 0 <= h['clipped_negative'] <= 1e-15
    assert np.array_equal(h['m'], model.moments)


def test_histogram_overflow_bin_carries_the_tail(graded):
    """Supplied short edges [0, 1e-5, 1e-4, 1e-3] s on the graded k = 1.3
    slab: the overflow bin (upper edge 1e-3 x 10^0.1 s) carries the tail
    C(1e-3) (~11 % of M0), every bin equals expm to <= 1e-10 (abs-max per
    element), the bins contain M0 and overflow=False drops exactly the
    tail."""
    model, ref = graded
    edges = np.array([0.0, 1e-5, 1e-4, 1e-3])
    h = model.histogram(edges)
    a = h['a']
    assert a.shape == (ref.n, ref.n, 4)
    assert h['edges'][-1] == pytest.approx(1e-3 * 10 ** 0.1, rel=1e-14, abs=0)
    want = _expm_histogram(ref, edges)
    assert _rel_absmax(a, want, axis=2) <= 1e-10
    assert _rel_point(a.sum(axis=2), ref.M[0]) <= 1e-12
    share = ref.tail(1e-3).sum() / ref.M[0].sum()
    assert 0.05 < share < 0.3
    assert h['overflow_share'] == pytest.approx(share, rel=1e-10, abs=0)
    h0 = model.histogram(edges, overflow=False)
    assert h0['a'].shape == (ref.n, ref.n, 3) and h0['overflow_share'] == 0.0
    assert np.allclose(h0['a'], a[..., :3], rtol=0, atol=1e-15 * a.max())
    for bad in ([1e-6, 1e-5], [0.0, 1e-4, 1e-5], [0.0, np.inf]):
        with pytest.raises(ValueError, match='edges'):
            model.histogram(np.array(bad))


def test_manufactured_inputs_are_refused_outside_its_scope():
    """1-G, uniform scalar medium, stagnant, at least one scalar-beta family;
    from_config wants a reflecting slab_1d geometry and a 1-group material."""
    mesh = graded_mesh()
    with pytest.raises(ValueError, match='precursor'):
        mf.ManufacturedTFM(mesh, MED_K13, [])
    with pytest.raises(ValueError, match='scalar'):
        mf.ManufacturedTFM(mesh, MED_K13, [{'beta': [0.001, 0.002], 'lambda': 0.1}])
    with pytest.raises(ValueError):
        mf.ManufacturedTFM(mesh, dict(MED_K13, u=1.0), PREC_2)
    with pytest.raises(ValueError):
        mf.ManufacturedTFM(mesh, dict(MED_K13, D=[1.0] * GRADED.size), PREC_2)
    with pytest.raises(ValueError, match='reflecting'):
        mf.from_config(V5_MAT, dict(V5_GEO, bc='vacuum'))
    with pytest.raises(ValueError, match='1-group'):
        mf.from_config(dict(V5_MAT, groups=2), V5_GEO)


# ======================================================== FV reference (V5)

def mode_spec(kind, region=None, types='all'):
    return {'kind': kind, 'region': region, 'types': types}


def det_spec(kind, region=None, normalize='absolute'):
    return {'kind': kind, 'region': region, 'normalize': normalize}


def _mask(n, region):
    m = np.zeros(n)
    m[np.arange(n) if region is None else np.asarray(region)] = 1.0
    return m


def tfm_objects(model, mspecs, dspecs):
    modes, dets = [], []
    for m in mspecs:
        if m['kind'] == 'nu':
            modes.append(tfm.ProductionScalingMode(m['types'], region=m['region']))
        elif m['kind'] == 'abs':
            modes.append(tfm.AbsorptionMode(region=m['region'], one_group=True))
        else:
            modes.append(tfm.SourceMode(region=m['region']))
    for d in dspecs:
        if d['kind'] == 'flux':
            dets.append(mf.FluxDetector(model, region=d['region'], normalize=d['normalize']))
        else:
            dets.append(tfm.Detector(d['kind'], region=d['region'], normalize=d['normalize']))
    return modes, dets


def fv_reference(ref, mesh, precursors, omega, mspecs, dspecs):
    """K_FV[omega, detector, mode] from operators.noise_block (nu_Sigma_f/k)
    with the stacked [b_n; b_C] of perturbations.fission_forcing (nu, every
    type) / absorption_source (closure B), a subset nu mode's rows written
    out (b_n = (1-beta) delta w phi0 if prompt, b_C,f = beta_f delta w phi0
    if family f), the source births density x0 w / vol; solved dense.
    Observables (per cell, times vol over the region): births = (1-beta)
    nu_Sigma_f phi + sum_f lambda_f C_f + the mode's own births; production
    = nu_Sigma_f phi + the mode's extra production; flux = phi. 'own'
    divides by the steady value."""
    n, c = ref.n, ref.lam.size
    nsf = ref.nsf / ref.k                                   # critical medium
    medium = {'D': ref.D, 'v': ref.v, 'sigma_a': ref.sa, 'nu_sigma_f': nsf, 'u': 0.0}
    phi0 = np.full(n, ref.phi0)
    zero = np.zeros(n, dtype=complex)
    rhs, own_births, own_prod = [], [], []
    for m in mspecs:
        w = _mask(n, m['region'])
        if m['kind'] == 'nu':
            if m['types'] == 'all':
                bn, bc = perturbations.fission_forcing(phi0, w, nsf, precursors)
                bn = bn[0]
                types = range(c + 1)
            else:
                types = [0] if m['types'] == 'prompt' else list(range(1, c + 1))
                pert = nsf * w * phi0
                bn = (1 - ref.bt) * pert if 0 in types else zero
                bc = np.array([ref.beta[f - 1] * pert if f in types else zero
                               for f in range(1, c + 1)])
            own_births.append(bn)
            own_prod.append(sum(ref.frac[i] for i in types) * nsf * w * phi0)
        elif m['kind'] == 'abs':
            bn = perturbations.absorption_source(phi0, w, ref.sa)[0]
            bc = np.zeros((c, n))
            own_births.append(zero)
            own_prod.append(zero)
        else:
            bn = ref.x0 * w / ref.vol
            bc = np.zeros((c, n))
            own_births.append(bn)
            own_prod.append(zero)
        rhs.append(np.concatenate([np.asarray(bn, dtype=complex),
                                   np.asarray(bc, dtype=complex).ravel()]))
    rhs = np.array(rhs).T
    out = np.empty((len(omega), len(dspecs), len(mspecs)), dtype=complex)
    for wi, om in enumerate(omega):
        blk = np.asarray(operators.noise_block(mesh, medium, precursors, float(om)).toarray())
        x = np.linalg.solve(blk, rhs)
        for mi in range(len(mspecs)):
            phi = x[:n, mi]
            cc = x[n:, mi].reshape(c, n)
            for di, d in enumerate(dspecs):
                wv = _mask(n, d['region']) * ref.vol
                if d['kind'] == 'births':
                    dens = (1 - ref.bt) * nsf * phi + ref.lam @ cc + own_births[mi]
                    steady = wv @ (nsf * phi0)
                elif d['kind'] == 'production':
                    dens = nsf * phi + own_prod[mi]
                    steady = wv @ (nsf * phi0)
                else:
                    dens = phi
                    steady = wv @ phi0
                val = wv @ dens
                out[wi, di, mi] = val / steady if d['normalize'] == 'own' else val
    return out


def closed_forms(ref, omega):
    """Uniform modes on the total detectors (point kinetics of the flat mode,
    exact on the uniform reflecting slab): D = 1 + sT - N(s);
    nu: births N(1+sT)/D, production (1+sT)/D, flux N/(Sigma_a D);
    closure B: births -N/D, production -1/D, flux -1/(Sigma_a D)."""
    s = 1j * np.asarray(omega)
    nn = ref.N(s)
    d = 1 + s * ref.T - nn
    return {('births', 'nu'): nn * (1 + s * ref.T) / d, ('production', 'nu'): (1 + s * ref.T) / d,
            ('flux', 'nu'): nn / (ref.sa * d), ('births', 'abs'): -nn / d,
            ('production', 'abs'): -1 / d, ('flux', 'abs'): -1 / (ref.sa * d)}


LEFT = list(range(16))                  # x_range_cm [0, 25): the V5 left quarter
RIGHT = list(range(48, 64))
V5_MODES = [mode_spec('nu'), mode_spec('nu', LEFT), mode_spec('abs'), mode_spec('abs', LEFT),
            mode_spec('src'), mode_spec('nu', RIGHT, 'delayed'), mode_spec('nu', None, 'prompt')]
V5_DETS = [det_spec('births'), det_spec('births', LEFT), det_spec('births', RIGHT),
           det_spec('production'), det_spec('production', LEFT), det_spec('flux'),
           det_spec('flux', LEFT), det_spec('flux', RIGHT, 'own'),
           det_spec('production', RIGHT, 'own')]


@pytest.fixture(scope='module')
def v5_fv(v5):
    model, ref = v5
    return fv_reference(ref, model.mesh, V5_MAT['precursors'], OMEGA_V5, V5_MODES, V5_DETS)


def test_v5_fv_reference_matches_the_point_kinetics_closed_forms(v5, v5_fv):
    """The FV reference written here is itself anchored: its uniform nu and
    closure-B modes on the total births, production and flux detectors
    equal the flat-mode closed forms to <= 1e-10 over 1e-2..1e4 rad/s, and
    regional modes and detectors are not degenerate (the left-quarter nu
    mode on the right-quarter births differs from a quarter of the uniform
    one by > 1 % at 1e4 rad/s)."""
    model, ref = v5
    cf = closed_forms(ref, OMEGA_V5)
    for (dk, mk), want in cf.items():
        di = {'births': 0, 'production': 3, 'flux': 5}[dk]
        mi = {'nu': 0, 'abs': 2}[mk]
        assert _rel_point(v5_fv[:, di, mi], want) <= 1e-10, (dk, mk)
    quarter = v5_fv[-1, 2, 1] / (v5_fv[-1, 0, 0] / 4)
    assert abs(quarter - 1) > 1e-2


@pytest.mark.parametrize('grouping', ['pooled', 'family', 'blind'])
def test_v5_exact_kernel_tfm_equals_the_fv_noise_block(grouping, v5, v5_fv):
    """V5: the exact-kernel TFM (critical normalization, delayed kernel
    element) equals the FV noise block to <= 1e-9 (abs-max denominators per
    detector and mode over the grid, and pointwise) for births, production
    and flux, every mode (nu uniform / regional / delayed-only /
    prompt-only, closure B uniform / regional, source); every TFM solve's
    backward error <= 1e-12. model.fv_response (the run_tfm gate's
    reference) equals the reference built here."""
    model, ref = v5
    modes, dets = tfm_objects(model, V5_MODES, V5_DETS)
    r = tfm.solve(model.operator(grouping, 'exact'), OMEGA_V5, modes, dets)
    assert r.K.shape == v5_fv.shape
    assert _rel_absmax(r.K, v5_fv) <= 1e-9
    assert _rel_point(r.K, v5_fv) <= 1e-9
    assert r.backward_error.max() <= 1e-12
    if grouping == 'pooled':
        fv = model.fv_response(OMEGA_V5, modes, dets)
        assert _rel_point(fv['K'], v5_fv) <= 1e-11
        assert fv['backward_error'].max() <= 1e-14
        assert fv['detectors'] == [d.name for d in dets]


def test_graded_noncritical_exact_tfm_equals_the_fv_noise_block(graded):
    """The same equality on the graded 9-cell slab with k = 1.3 and two
    families (the FV reference uses nu_Sigma_f/k), every grouping, over
    1e-3..1e5 rad/s: the per-birth vol_d/vol_b normalization, the critical
    normalization and the family-resolved precursors are all observable."""
    model, ref = graded
    omega = np.logspace(-3.0, 5.0, 17)
    ms = [mode_spec('nu'), mode_spec('nu', [1, 3]), mode_spec('abs'), mode_spec('abs', [4]),
          mode_spec('src'), mode_spec('src', [0, 8]), mode_spec('nu', [2, 7], 'delayed')]
    ds = [det_spec('births'), det_spec('births', [3, 4]), det_spec('production', [0]),
          det_spec('flux'), det_spec('flux', [6, 7, 8], 'own'), det_spec('births', [8], 'own')]
    want = fv_reference(ref, model.mesh, PREC_2, omega, ms, ds)
    modes, dets = tfm_objects(model, ms, ds)
    for grouping in ('pooled', 'family', 'blind'):
        r = tfm.solve(model.operator(grouping, 'exact'), omega, modes, dets)
        assert _rel_absmax(r.K, want) <= 1e-9, grouping
        assert _rel_point(r.K, want) <= 1e-9, grouping
    fv = model.fv_response(omega, modes, dets)
    assert _rel_point(fv['K'], want) <= 1e-10          # splu vs dense, 1e-3 rad/s near DC
    assert fv['medium']['nu_sigma_f'] == pytest.approx(ref.sa, rel=1e-15, abs=0)


def test_fv_response_refuses_modes_without_an_fv_counterpart(v5):
    model, _ = v5
    det = [tfm.Detector('births')]
    for mode in (tfm.BirthsScalingTFMBStep(), tfm.KernelScaledMode(),
                 tfm.SourceMode(state_vector=np.ones(128))):
        with pytest.raises(ValueError, match='FV counterpart'):
            model.fv_response([1.0], [mode], det)


def test_flux_detector_refuses_a_foreign_operator(v5, graded):
    """FluxDetector is a row of its own model's resolvent: an operator built
    from another manufactured model (fingerprint and cell count differ), an
    operator with the same cell count but another medium, and a synthetic
    operator without the fingerprint are refused (TFMDataError), in check()
    and in the solver; its own model's operator is accepted."""
    model, _ = v5
    other, _ = graded
    det = mf.FluxDetector(model)
    with pytest.raises(tfm.TFMDataError, match='manufactured model'):
        det.check(other.operator())
    twin = mf.from_config(dict(V5_MAT, medium=dict(V5_MAT['medium'], D=1.1)), V5_GEO)
    assert twin.n == model.n and twin.fingerprint != model.fingerprint
    with pytest.raises(tfm.TFMDataError, match='manufactured model'):
        tfm.solve(twin.operator(), [1.0], [tfm.ProductionScalingMode()], [det])
    syn = tfm.TFMOperator.from_arrays(model.nu_bt, model.de_bt, model.lam, model.moment_set())
    with pytest.raises(tfm.TFMDataError, match='manufactured model'):
        det.check(syn)
    det.check(model.operator('blind', 'exponential'))
    with pytest.raises(ValueError, match='out of range'):
        mf.FluxDetector(model, region=[64]).check(model.operator())
    assert det.describe()['kind'] == 'flux' and det.name == 'flux'
    assert mf.FluxDetector(model, region=[1, 2]).name == 'flux[1,2]'


# =============================================== kernel-form report (V5)

@pytest.fixture(scope='module')
def v5_report(v5):
    model, _ = v5
    return mf.kernel_form_report(model, OMEGA_V5)


def exponential_response(ref, omega):
    """Uniform nu mode, total births, with exponential element kernels F =
    1/(1 + s M1/M0) on the cell states: 1^T (I - N (M0/k) o F)^-1 N x0."""
    out = []
    g = ref.M[0] / ref.k
    tel = ref.M[1] / ref.M[0]
    for om in omega:
        s = 1j * om
        nn = ref.N(s)
        z = np.linalg.solve(np.eye(ref.n) - nn * g / (1 + s * tel), nn * ref.x0)
        out.append(z.sum())
    return np.array(out)


def test_v5_kernel_form_report_exact_reference_and_rule(v5, v5_report):
    """The report's exact-kernel response is the closed form N(1+sT)/D
    (<= 1e-10), mu equals N/(1+sT) (the dominant eigenvalue of the exact
    K_hat, flat mode; <= 1e-10), N is N(s), the exponential response
    equals the one computed here on the cell states (<= 1e-10 relative to
    |K|), and the closed-loop rule equals (omega^2/2)|N 1^T dM2 x0| /
    (1^T M0 x0 |1 - mu|) with dM2 = M2 - 2 M0 o (M1/M0)^2 from the
    independent moments (<= 1e-9)."""
    model, ref = v5
    rep = v5_report
    s = 1j * OMEGA_V5
    assert _rel_point(rep['K_exact'], closed_forms(ref, OMEGA_V5)[('births', 'nu')]) <= 1e-10
    mu = ref.N(s) / (1 + s * ref.T)
    assert _rel_point(rep['mu'], mu) <= 1e-10
    assert _rel_point(rep['N'], ref.N(s)) <= 1e-14
    assert rep['T_s'] == pytest.approx(ref.T, rel=1e-12, abs=0)
    assert np.allclose(rep['omega_T'], OMEGA_V5 * ref.T, rtol=1e-12)
    kexp = exponential_response(ref, OMEGA_V5)
    assert np.max(np.abs(rep['K']['exponential'] - kexp) / np.abs(kexp)) <= 1e-10
    m0, m1, m2 = ref.M
    dm2 = m2 - 2 * m0 * (m1 / m0) ** 2
    one, x0 = np.ones(ref.n), ref.x0
    rule = OMEGA_V5 ** 2 / 2 * np.abs(ref.N(s) * (one @ dm2 @ x0)) / (
        (one @ m0 @ x0) * np.abs(1 - mu))
    assert _rel_point(rep['rule'], rule) <= 1e-9
    err = np.abs(kexp - rep['K_exact']) / np.abs(rep['K_exact'])
    assert _rel_point(rep['error']['exponential'][err > 1e-6], err[err > 1e-6]) <= 1e-3
    for f in mf.KERNEL_FORMS:
        assert rep['form_shares'][f] == {f: 1.0}, f
        assert rep['backward_error_max'][f] <= 1e-12


def test_v5_kernel_form_assertions_hold_with_margin(v5_report):
    """The card's assertions, each pinned with margin over the gate:
    * omega T <= 0.1 (44 grid points): exponential error / rule in [0.95,
      1.01] (gate [0.5, 2]; probe 0.974-1.000);
    * omega T <= 1 (54 points): two_moment and gamma errors at most 0.5 x
      the exponential error (gate: below; probe 0.098 and 0.230);
    * omega T <= 0.5 (51 points): binned_moment at most 0.75 x raw binned
      (gate: at or below; probe 0.455).
    The relations beyond the bands are reported, not asserted: the
    reversals all lie beyond them (gamma above exponential near 1e4 rad/s,
    binned_moment above binned from a few 1e3 rad/s), and every form's
    error vanishes at DC faster than the exponential one."""
    rep = v5_report
    wt = OMEGA_V5 * T_V5
    err = rep['error']
    a = rep['assertions']
    assert rep['passed'] and set(a) == {'closed_loop_rule', 'two_moment_gamma_below_exponential',
                                        'binned_moment_at_or_below_binned'}
    sel = wt <= 0.1
    assert sel.sum() == a['closed_loop_rule']['n_points'] == 44
    ratio = err['exponential'][sel] / rep['rule'][sel]
    assert 0.95 <= ratio.min() and ratio.max() <= 1.01
    assert a['closed_loop_rule']['ratio_min'] == pytest.approx(ratio.min(), rel=1e-12, abs=0)
    sel = wt <= 1.0
    assert sel.sum() == a['two_moment_gamma_below_exponential']['n_points'] == 54
    for f in ('two_moment', 'gamma'):
        assert np.max(err[f][sel] / err['exponential'][sel]) <= 0.5, f
    sel = wt <= 0.5
    assert sel.sum() == a['binned_moment_at_or_below_binned']['n_points'] == 51
    assert np.max(err['binned_moment'][sel] / err['binned'][sel]) <= 0.75
    rev = rep['reversals']
    assert rev['gamma_above_exponential_rad_s'] and rev['binned_moment_above_binned_rad_s']
    assert min(rev['gamma_above_exponential_rad_s']) * T_V5 > 1.0
    assert min(rev['binned_moment_above_binned_rad_s']) * T_V5 > 0.5
    assert all(a[k]['pass'] for k in a)
    assert rep['histogram']['n_time_bins'] == 72
    assert rep['histogram']['containment_max_rel'] <= 1e-12


def test_kernel_form_report_fails_out_of_band_and_reports_only_its_forms(v5):
    """A band the data do not meet fails (ratio band [0.99, 1.0]: the rule
    ratio reaches 0.974; two_moment/gamma asserted to omega T = 10: gamma
    exceeds exponential near 1e4 rad/s), with passed False; with only the
    exponential form no other relation is asserted; an unknown form is
    refused."""
    model, _ = v5
    w = OMEGA_V5[30:]
    rep = mf.kernel_form_report(model, w, forms=('exponential', 'gamma', 'two_moment'),
                                rule_ratio=(0.99, 1.0), two_moment_omega_t_max=10.0)
    a = rep['assertions']
    assert not a['closed_loop_rule']['pass'] and not a['two_moment_gamma_below_exponential']['pass']
    assert rep['passed'] is False and 'binned_moment_at_or_below_binned' not in a
    rep = mf.kernel_form_report(model, w[:3], forms=('exponential',))
    assert set(rep['assertions']) == {'closed_loop_rule'} and rep['passed']
    with pytest.raises(ValueError, match='unknown kernel forms'):
        mf.kernel_form_report(model, w[:3], forms=('erlang',))


@pytest.mark.parametrize('empty', ['closed_loop_rule', 'two_moment_gamma_below_exponential',
                                   'binned_moment_at_or_below_binned'])
def test_kernel_form_relation_without_an_in_band_point_fails_closed(v5, empty):
    """REV-8fb5d86-02 (a). A relation whose omega T band holds no grid point
    fails (pass False, n_points 0) rather than passing vacuously, and the
    report fails; the other two relations, whose bands hold all three points
    (omega T = 4.5e-4..4.5e-2), still pass. The band is emptied by an
    omega_T_max below the smallest omega T on the grid."""
    model, _ = v5
    w = OMEGA_V5[[20, 30, 40]]                       # 1, 10, 100 rad/s
    assert np.all(w * T_V5 < 0.05) and np.all(w * T_V5 > 1e-4)
    bands = {'closed_loop_rule': 'rule_omega_t_max',
             'two_moment_gamma_below_exponential': 'two_moment_omega_t_max',
             'binned_moment_at_or_below_binned': 'binned_omega_t_max'}
    rep = mf.kernel_form_report(model, w, **{bands[empty]: 1e-4})
    a = rep['assertions']
    assert set(a) == set(bands)
    assert a[empty]['pass'] is False and a[empty]['n_points'] == 0, a[empty]
    assert rep['passed'] is False
    for k in set(bands) - {empty}:
        assert a[k]['pass'] is True and a[k]['n_points'] == 3, (k, a[k])


# ================================================================ loader

def v5_dict():
    d = config.load_yaml(CASE_V5)
    d['source']['material'] = str(MATERIAL)
    d['source']['geometry'] = str(GEOMETRY)
    return d


def write_case(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_v5_case_loads_with_resolved_regions_defaults_and_hashes():
    """The CI case loads: manufactured source with the material and geometry
    resolved relative to the case file (path, config hash, file sha256),
    x_range_cm regions resolved to the cells whose centers lie in [lo, hi),
    defaults (shape_source own, absorption_kernel two_moment; nu types
    all; closure B labeled one_group; production delayed_production
    fission; normalize absolute; FV rtol 1e-9), and sha256 is the hash of
    the resolved config written as sorted compact JSON."""
    case = config.load_tfm_case(CASE_V5)
    src = case['source']
    assert case['source_kind'] == 'manufactured' and src['n_cells'] == 64
    for key, path in (('material', MATERIAL), ('geometry', GEOMETRY)):
        assert Path(src[key]['path']) == path.resolve()
        assert src[key]['file_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert src[key]['sha256'] == config.config_hash(config.load_yaml(path))
    assert case['regions']['left_quarter']['cells'] == LEFT
    assert case['regions']['right_quarter']['cells'] == RIGHT
    assert case['operator'] == {'grouping': 'pooled', 'normalization': 'critical',
                                'kernel_policy': 'exact', 'delayed_kernel': 'element',
                                'shape_source': 'own', 'absorption_kernel': 'two_moment'}
    assert [v['grouping'] for v in case['variants']] == ['family', 'blind']
    assert all(v['kernel_policy'] == 'exact' for v in case['variants'])
    modes = {m['id']: m for m in case['modes']}
    assert modes['nu_uniform']['types'] == 'all'
    assert modes['absorption_uniform']['closure'] == 'B'
    assert modes['absorption_uniform']['one_group'] is True
    dets = {d['id']: d for d in case['detectors']}
    assert dets['production']['delayed_production'] == 'fission'
    assert all(d['normalize'] == 'absolute' for d in dets.values())
    ver = case['verification']
    assert ver['fv_reference']['rtol'] == 1e-9 and ver['max_backward_error'] == 1e-12
    assert ver['kernel_forms']['forms'] == list(mf.KERNEL_FORMS)
    payload = json.dumps(case['resolved_config'], sort_keys=True, separators=(',', ':'))
    assert case['sha256'] == hashlib.sha256(payload.encode()).hexdigest()
    rs = case['resolved_config']['source']
    assert rs['material'] == V5_MAT and rs['geometry'] == V5_GEO
    assert len(case['physics_sha256']) == 64 and case['physics_sha256'] != case['sha256']


@pytest.mark.parametrize('lo, hi, n_on_hi', [(2.0, 3.0, 0), (0.78125, 0.79, 0), (98.5, 100.0, 0),
                                             (10.0, 20.5, 0), (0.0, 2.34375, 1),
                                             (2.34375, 3.90625, 1)])
def test_x_range_regions_select_the_cells_whose_centers_lie_in_it(tmp_path, lo, hi, n_on_hi):
    """x_range_cm [lo, hi) resolves to the cells whose CENTERS (i + 1/2) dx lie
    in it (dx = 100/64 cm, centers exact in binary): ranges that hold a
    center but no cell edge, a center exactly at lo (included), the last
    center, and hi exactly on a center (excluded: the bound is half-open;
    [0, 2.34375) is cell 0 alone, [2.34375, 3.90625) cell 1 alone)."""
    centers = (np.arange(64) + 0.5) * (100.0 / 64)
    want = [i for i, x in enumerate(centers) if lo <= x < hi]
    assert want and int(np.sum(centers == hi)) == n_on_hi
    if n_on_hi:
        assert len(want) == 1 and centers[want[0]] < hi
        assert int(np.flatnonzero(centers == hi)[0]) not in want
    d = v5_dict()
    d['regions'][0]['x_range_cm'] = [lo, hi]
    case = config.load_tfm_case(write_case(tmp_path / 'x.yaml', d))
    assert case['regions']['left_quarter']['cells'] == want


def test_ci_case_file_uses_signed_exponents_and_documents_its_scope():
    text = CASE_V5.read_text()
    assert not re.search(r'\d[eE]\d', text), 'unsigned YAML exponent (parsed as a string)'
    assert re.search(r'\d[eE][+-]\d', text)
    assert 'manufactured_code_verification' in text


def _set(d, path, value):
    cur = d
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = value


def _exports_dict(tmp):
    return {'name': 'exports_case',
            'source': {'kind': 'exports', 'mesh': 'A',
                       'replicas': [{'id': 'r1', 'path': str(tmp / 'r1'), 'sha256': '1' * 64},
                                    {'id': 'r2', 'path': str(tmp / 'r2'), 'sha256': '2' * 64}]},
            'frequency': {'unit': 'rad/s', 'min': 1.0, 'max': 100.0, 'n_points': 3,
                          'spacing': 'log'},
            'operator': {'kernel_policy': 'two_moment'},
            'regions': [{'id': 'r', 'bins': [0, 1]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'}],
            'detectors': [{'id': 'b', 'kind': 'births'}],
            'outputs': {'format': 'npz', 'dir': 'unused'}}


def _mut(*edits):
    def fn(d):
        for path, value in edits:
            _set(d, path, value)
    return fn


def _append(path, item):
    def fn(d):
        cur = d
        for key in path:
            cur = cur[key]
        cur.append(item)
    return fn


# (id, base, edit, message regex): every load-time rejection, one each
REJECTIONS = [
    ('freq_reversed', 'v5', _mut((('frequency', 'min'), 1e5)), 'min must be less than max'),
    ('freq_equal', 'v5', _mut((('frequency', 'min'), 1e4)), 'min must be less than max'),
    ('x_range_reversed', 'v5', _mut((('regions', 0, 'x_range_cm'), [25.0, 0.0])),
     r'x_range_cm \[25.0, 0.0\) is reversed'),
    ('x_range_empty', 'v5', _mut((('regions', 0, 'x_range_cm'), [101.0, 200.0])),
     'selects no cell'),
    ('bin_range_reversed', 'v5', _mut((('regions', 0), {'id': 'left_quarter',
                                                       'bin_range': [5, 2]})),
     r'bin_range \[5, 2\) is reversed'),
    ('bin_range_empty', 'v5', _mut((('regions', 0), {'id': 'left_quarter',
                                                    'bin_range': [3, 3]})), 'reversed or empty'),
    ('bins_outside', 'v5', _mut((('regions', 0), {'id': 'left_quarter', 'bins': [0, 64]})),
     'bin 64 outside the 64-bin mesh'),
    ('ratio_reversed', 'v5', _mut((('verification', 'kernel_forms', 'closed_loop_rule',
                                    'ratio_min'), 2.0)), 'ratio_min must be less than ratio_max'),
    ('unknown_mode_region', 'v5', _mut((('modes', 1, 'region'), 'nowhere')),
     "mode nu_left: unknown region id 'nowhere'"),
    ('unknown_detector_region', 'v5', _mut((('detectors', 1, 'region'), 'nowhere')),
     "detector births_left: unknown region id 'nowhere'"),
    ('unknown_kf_mode', 'v5', _mut((('verification', 'kernel_forms', 'mode'), 'nope')),
     "unknown mode id 'nope'"),
    ('unknown_kf_detector', 'v5', _mut((('verification', 'kernel_forms', 'detector'), 'nope')),
     "unknown detector id 'nope'"),
    ('dup_region', 'v5', _append(('regions',), {'id': 'left_quarter', 'bins': [1]}),
     'duplicate region id: left_quarter'),
    ('dup_mode', 'v5', _append(('modes',), {'id': 'nu_uniform', 'kind': 'source'}),
     'duplicate mode id: nu_uniform'),
    ('dup_detector', 'v5', _append(('detectors',), {'id': 'flux', 'kind': 'births'}),
     'duplicate detector id: flux'),
    ('dup_variant', 'v5', _append(('variants',), {'id': 'blind', 'grouping': 'pooled'}),
     'duplicate variant id: blind'),
    # 'primary' labels the operator block in run_tfm's outputs (npz K, the
    # per-operator records): a variant may not take it (REV-a0853c3-01)
    ('variant_id_primary', 'v5', _mut((('variants', 0, 'id'), 'primary')),
     "variant id 'primary' is reserved"),
    ('variant_id_primary_exact', 'v5', _mut((('variants', 0), {'id': 'primary'})),
     "variant id 'primary' is reserved"),
    ('absorption_detector_manufactured', 'v5',
     _append(('detectors',), {'id': 'ab', 'kind': 'absorption'}), 'use kind flux'),
    ('pooled_shape_manufactured', 'v5', _mut((('operator', 'shape_source'), 'pooled')),
     'shape_source must be own'),
    ('pooled_shape_variant_manufactured', 'v5', _mut((('variants', 0, 'shape_source'), 'pooled')),
     'shape_source must be own'),
    ('kf_mode_regional', 'v5', _mut((('verification', 'kernel_forms', 'mode'), 'nu_left')),
     'must be the uniform nu mode'),
    ('kf_mode_not_nu', 'v5', _mut((('verification', 'kernel_forms', 'mode'), 'source')),
     'must be the uniform nu mode'),
    ('kf_mode_prompt_types', 'v5', _mut((('modes', 0, 'types'), 'prompt')),
     'must be the uniform nu mode'),
    ('kf_detector_regional', 'v5', _mut((('verification', 'kernel_forms', 'detector'),
                                         'births_left')), 'must be the total births detector'),
    ('kf_detector_production', 'v5', _mut((('verification', 'kernel_forms', 'detector'),
                                           'production')), 'must be the total births detector'),
    ('kf_detector_own', 'v5', _mut((('detectors', 0, 'normalize'), 'own')),
     'must be the total births detector'),
    ('kf_detector_electronics', 'v5', _mut((('detectors', 0, 'electronics'), {'gain': 2.0})),
     'must be the total births detector'),
    ('kf_rule_without_exponential', 'v5', _mut((('verification', 'kernel_forms', 'forms'),
                                                ['gamma', 'two_moment', 'binned',
                                                 'binned_moment'])),
     r'closed_loop_rule needs the forms \[.exponential.\]'),
    ('kf_two_moment_without_gamma', 'v5', _mut((('verification', 'kernel_forms', 'forms'),
                                                ['exponential', 'two_moment', 'binned',
                                                 'binned_moment'])),
     'two_moment_gamma_below_exponential needs the forms'),
    ('kf_binned_without_binned_moment', 'v5', _mut((('verification', 'kernel_forms', 'forms'),
                                                    ['exponential', 'gamma', 'two_moment',
                                                     'binned'])),
     'binned_moment_at_or_below_binned needs the forms'),
    ('moving_material', 'v5', None, 'stagnant material'),
    ('multigroup_material', 'v5', None, 'stagnant material|1-group'),
    ('no_precursors', 'v5', None, 'at least one precursor family'),
    ('unknown_key', 'v5', _mut((('bogus',), 1)), 'Additional properties'),
    ('bad_policy', 'v5', _mut((('operator', 'kernel_policy'), 'exact>erlang')), 'kernel_policy'),
    ('closure_R', 'v5', _mut((('modes', 2, 'closure'), 'R')), "'B' was expected"),
    ('types_on_source', 'v5', _mut((('modes', 4, 'types'), 'all')), 'False schema'),
    ('delayed_production_on_births', 'v5', _mut((('detectors', 0, 'delayed_production'),
                                                 'fission')), 'False schema'),
    ('frequency_hz', 'v5', _mut((('frequency', 'unit'), 'Hz')), 'rad/s'),
    ('outputs_csv', 'v5', _mut((('outputs', 'format'), 'csv')), 'npz'),
    ('exports_flux', 'exports', _append(('detectors',), {'id': 'f', 'kind': 'flux'}),
     'flux detector needs a manufactured source'),
    ('exports_fv_reference', 'exports', _mut((('verification',), {'fv_reference':
                                                                    {'rtol': 1e-9}})),
     'fv_reference applies to manufactured sources only'),
    ('exports_kernel_forms', 'exports', _mut((('verification',), {'kernel_forms': {
        'mode': 'nu', 'detector': 'b'}})), 'kernel_forms applies to manufactured sources only'),
    ('exports_x_range', 'exports', _mut((('regions', 0), {'id': 'r', 'x_range_cm': [0.0, 1.0]})),
     'x_range_cm needs a manufactured'),
    ('exports_bin_range_reversed', 'exports', _mut((('regions', 0), {'id': 'r',
                                                                     'bin_range': [4, 1]})),
     'reversed or empty'),
    ('exports_dup_input', 'exports', _mut((('source', 'replicas', 1, 'id'), 'r1')),
     'duplicate input id: r1'),
    ('exports_dup_input_fixed_source', 'exports',
     _mut((('source', 'fixed_source'), {'id': 'r2', 'path': 'fs', 'sha256': '3' * 64})),
     'duplicate input id: r2'),
    ('exports_pooled_one_replica', 'exports',
     _mut((('operator', 'shape_source'), 'pooled'), (('source', 'replicas'),
                                                     [{'id': 'r1', 'path': 'x',
                                                       'sha256': '1' * 64}])),
     'at least two replicas'),
    ('exports_bad_sha', 'exports', _mut((('source', 'replicas', 0, 'sha256'), 'xyz')),
     'is not valid'),
    ('exports_variant_id_primary', 'exports', _mut((('variants',), [{'id': 'primary'}])),
     "variant id 'primary' is reserved"),
    # one file pinned twice (any two pinned inputs with one sha256, in any case)
    ('exports_dup_pin_replicas', 'exports',
     _mut((('source', 'replicas', 1, 'sha256'), '1' * 64)),
     f'inputs r1 and r2 pin the same sha256 {"1" * 64}'),
    ('exports_dup_pin_case_differs', 'exports',
     _mut((('source', 'replicas', 0, 'sha256'), 'ab' * 32),
          (('source', 'replicas', 1, 'sha256'), 'AB' * 32)),
     f'inputs r1 and r2 pin the same sha256 {"ab" * 32}'),
    ('exports_dup_pin_fixed_source', 'exports',
     _mut((('source', 'fixed_source'), {'id': 'fs', 'path': 'fs', 'sha256': '1' * 64})),
     'inputs r1 and fs pin the same sha256'),
    ('exports_dup_pin_gate_record', 'exports',
     _mut((('source', 'gate_records'), [{'id': 'g', 'path': 'g.json',
                                         'sha256': '2' * 32 + 'F' * 32}]),
          (('source', 'replicas', 1, 'sha256'), '2' * 32 + 'f' * 32)),
     'inputs r2 and g pin the same sha256'),
]


@pytest.mark.parametrize('cid, base, edit, match', REJECTIONS, ids=[r[0] for r in REJECTIONS])
def test_load_tfm_case_rejections(tmp_path, cid, base, edit, match):
    """Each load-time rule raises ConfigError (CLI exit 2) with its message;
    the unedited base loads."""
    d = v5_dict() if base == 'v5' else _exports_dict(tmp_path)
    config.load_tfm_case(write_case(tmp_path / 'base.yaml', d))
    if cid in ('moving_material', 'multigroup_material', 'no_precursors'):
        name = {'moving_material': 'msr_1g_flowing.yaml',
                'multigroup_material': 'msr_2g_flowing.yaml'}.get(cid)
        if name is None:
            mat = copy.deepcopy(V5_MAT)
            mat['precursors'] = []
            d['source']['material'] = str(write_case(tmp_path / 'mat.yaml', mat))
        else:
            d['source']['material'] = str(ROOT / 'configs' / 'materials' / name)
    else:
        edit(d)
    with pytest.raises(config.ConfigError, match=match):
        config.load_tfm_case(write_case(tmp_path / f'{cid}.yaml', d))


def test_load_tfm_case_refuses_duplicate_keys_and_non_finite_numbers(tmp_path):
    """Duplicate YAML keys (top level and nested) and non-finite numbers
    (.nan, .inf, -.inf anywhere) are refused before the schema; unsigned
    exponents are strings and fail the schema."""
    text = yaml.safe_dump(v5_dict(), sort_keys=False)
    cases = {
        'dup_top': text + 'name: again\n',
        'dup_nested': text.replace('  n_points: 61\n', '  n_points: 61\n  n_points: 5\n'),
        'nan': text.replace('  rtol: 1.0e-09\n', '  rtol: .nan\n'),
        'inf': text.replace('  max: 10000.0\n', '  max: .inf\n'),
        'minus_inf': text.replace('    ratio_min: 0.5\n', '    ratio_min: -.inf\n'),
        'unsigned': text.replace('  max: 10000.0\n', '  max: 1.0e4\n'),
    }
    msgs = {'dup_top': 'duplicate YAML key: name', 'dup_nested': 'duplicate YAML key: n_points',
            'nan': 'non-finite', 'inf': 'non-finite', 'minus_inf': 'non-finite',
            'unsigned': "'1.0e4' is not of type 'number'"}
    for key, body in cases.items():
        assert body != text, key
        p = tmp_path / f'{key}.yaml'
        p.write_text(body)
        with pytest.raises(config.ConfigError, match=msgs[key]):
            config.load_tfm_case(p)


def _hashes(tmp_path, name, d):
    c = config.load_tfm_case(write_case(tmp_path / f'{name}.yaml', d))
    return c['physics_sha256'], c['sha256']


def test_physics_sha256_excludes_names_paths_and_outputs_keeps_physics(tmp_path):
    """Manufactured: renaming the case, the ids of regions, modes, detectors
    and variants, the description, the outputs, the verification block and
    the material/geometry file paths and names (a copy elsewhere with
    another name) leave physics_sha256 unchanged and change sha256; the
    grid, the operator choices, a variant's choices, a region's bounds, a
    mode's types or region, a detector's normalization or electronics, a
    material value and the geometry's cell count each change it (all
    distinct). The required thread count is not physics."""
    base = v5_dict()
    p0, c0 = _hashes(tmp_path, 'base', base)
    same = []
    d = copy.deepcopy(base)
    d['name'] = 'renamed'
    d['description'] = 'other words'
    d['outputs']['dir'] = 'elsewhere'
    same.append(('names+outputs', d))
    d = copy.deepcopy(base)
    d['regions'][0]['id'] = 'lq'
    for m in d['modes']:
        if m.get('region') == 'left_quarter':
            m['region'] = 'lq'
        m['id'] = 'm_' + m['id']
    for x in d['detectors']:
        if x.get('region') == 'left_quarter':
            x['region'] = 'lq'
        x['id'] = 'd_' + x['id']
    d['verification']['kernel_forms'].update(mode='m_nu_uniform', detector='d_births')
    d['variants'][0]['id'] = 'fam'
    same.append(('ids', d))
    d = copy.deepcopy(base)
    d['verification'] = {'max_backward_error': 1e-10}
    same.append(('verification', d))
    mat = copy.deepcopy(V5_MAT)
    mat['name'] = 'another_name'
    geo = copy.deepcopy(V5_GEO)
    geo['name'] = 'another_geometry'
    d = copy.deepcopy(base)
    d['source']['material'] = str(write_case(tmp_path / 'sub' / 'm.yaml', mat))
    d['source']['geometry'] = str(write_case(tmp_path / 'sub' / 'g.yaml', geo))
    same.append(('paths+subnames', d))
    d = copy.deepcopy(base)
    d['threads'] = 4
    same.append(('threads', d))
    for label, dd in same:
        p, c = _hashes(tmp_path, label, dd)
        assert p == p0, label
        assert c != c0, label
    differ = []

    def edit(label, fn):
        dd = copy.deepcopy(base)
        fn(dd)
        differ.append((label, dd))
    edit('n_points', lambda x: x['frequency'].update(n_points=31))
    edit('spacing', lambda x: x['frequency'].update(spacing='linear'))
    edit('grouping', lambda x: x['operator'].update(grouping='blind'))
    edit('policy', lambda x: x['operator'].update(kernel_policy='two_moment'))
    edit('delayed_kernel', lambda x: x['operator'].update(delayed_kernel='instantaneous'))
    edit('normalization', lambda x: x['operator'].update(normalization='none'))
    edit('absorption_kernel', lambda x: x['operator'].update(absorption_kernel='gamma'))
    edit('variant', lambda x: x['variants'][1].update(kernel_policy='exponential'))
    edit('region', lambda x: x['regions'][0].update(x_range_cm=[0.0, 50.0]))
    edit('types', lambda x: x['modes'][1].update(types='delayed'))
    edit('mode_region', lambda x: x['modes'][1].update(region='right_quarter'))
    edit('normalize', lambda x: x['detectors'][1].update(normalize='own'))
    edit('electronics', lambda x: x['detectors'][1].update(electronics={'gain': 2.0}))
    mat2 = copy.deepcopy(V5_MAT)
    mat2['medium']['D'] = 1.25
    edit('material', lambda x: x['source'].update(
        material=str(write_case(tmp_path / 'm2.yaml', mat2))))
    geo2 = copy.deepcopy(V5_GEO)
    geo2['n_cells'] = 32
    edit('geometry', lambda x: x['source'].update(
        geometry=str(write_case(tmp_path / 'g2.yaml', geo2))))
    seen = {p0}
    for label, dd in differ:
        p, c = _hashes(tmp_path, label, dd)
        assert p not in seen, label
        assert c != c0, label
        seen.add(p)


def test_physics_sha256_of_exports_keeps_the_npz_pins_drops_paths_and_ids(tmp_path):
    """Exports: replica ids and paths, gate-record ids and paths do not
    enter physics_sha256 (sha256 changes); a replica's npz sha256 (any
    case), the fixed-source sha256, a gate record's sha256, the mesh,
    allow_typeblind, shape_source and the replica order do."""
    base = _exports_dict(tmp_path)
    base['source']['fixed_source'] = {'id': 'fs', 'path': str(tmp_path / 'fs'),
                                      'sha256': '3' * 64}
    base['source']['gate_records'] = [{'id': 'g', 'path': str(tmp_path / 'g.json'),
                                       'sha256': '4' * 64}]
    p0, c0 = _hashes(tmp_path, 'base', base)
    for label, fn in (
            ('ids', lambda x: [x['source']['replicas'][0].update(id='q1'),
                               x['source']['gate_records'][0].update(id='q2')]),
            ('paths', lambda x: [x['source']['replicas'][1].update(path='elsewhere/r2'),
                                 x['source']['fixed_source'].update(path='fs2'),
                                 x['source']['gate_records'][0].update(path='g2.json')])):
        d = copy.deepcopy(base)
        fn(d)
        p, c = _hashes(tmp_path, label, d)
        assert p == p0 and c != c0, label
    d = copy.deepcopy(base)
    d['source']['replicas'][0]['sha256'] = 'ab' * 32
    p_lower, _ = _hashes(tmp_path, 'lower', d)
    d['source']['replicas'][0]['sha256'] = 'AB' * 32
    p_upper, _ = _hashes(tmp_path, 'upper', d)
    assert p_lower == p_upper != p0
    seen = {p0, p_lower}
    for label, fn in (
            ('fixed_source', lambda x: x['source']['fixed_source'].update(sha256='5' * 64)),
            ('gate_record', lambda x: x['source']['gate_records'][0].update(sha256='6' * 64)),
            ('mesh', lambda x: x['source'].update(mesh='R1')),
            ('typeblind', lambda x: x['source'].update(allow_typeblind=True)),
            ('shape_source', lambda x: x['operator'].update(shape_source='pooled')),
            ('order', lambda x: x['source'].update(replicas=x['source']['replicas'][::-1]))):
        d = copy.deepcopy(base)
        fn(d)
        p, _ = _hashes(tmp_path, label, d)
        assert p not in seen, label
        seen.add(p)


def test_physics_sha256_hashes_a_region_as_its_cells_not_its_spelling(tmp_path):
    """REV-a0853c3-02. A region enters physics_sha256 as the set of cells it
    selects: the V5 left quarter (cells 0..15, centers 0.78125..24.21875
    cm) spelled as x_range_cm [0, 25) or [0.5, 24.9), bins 0..15 in order or
    shuffled, or bin_range [0, 16) hashes alike (sha256, which covers the
    spelling, differs), and the loader resolves each to the same cells; one
    cell more or fewer, or the same count shifted by one, changes it."""
    def spelled(spec):
        d = v5_dict()
        d['regions'][0] = dict({'id': 'left_quarter'}, **spec)
        return d
    base = config.load_tfm_case(write_case(tmp_path / 'base.yaml', spelled(
        {'x_range_cm': [0.0, 25.0]})))
    assert base['regions']['left_quarter']['cells'] == LEFT
    shuffled = [15, 3, 0, 14, 7, 1, 12, 2, 9, 4, 11, 5, 13, 6, 10, 8]
    assert sorted(shuffled) == LEFT
    same = {'x_range_inner': {'x_range_cm': [0.5, 24.9]}, 'bins': {'bins': LEFT},
            'bins_shuffled': {'bins': shuffled}, 'bins_reversed': {'bins': LEFT[::-1]},
            'bin_range': {'bin_range': [0, 16]}}
    for label, spec in same.items():
        c = config.load_tfm_case(write_case(tmp_path / f'{label}.yaml', spelled(spec)))
        assert c['regions']['left_quarter']['cells'] == LEFT, label
        assert c['physics_sha256'] == base['physics_sha256'], label
        assert c['sha256'] != base['sha256'], label
    seen = {base['physics_sha256']}
    for label, spec in (('one_fewer', {'bin_range': [0, 15]}),
                        ('one_more', {'x_range_cm': [0.0, 25.8]}),
                        ('shifted', {'bins': list(range(1, 17))}),
                        ('gap', {'bins': list(range(15)) + [16]})):
        c = config.load_tfm_case(write_case(tmp_path / f'{label}.yaml', spelled(spec)))
        assert c['physics_sha256'] not in seen, label
        seen.add(c['physics_sha256'])


def test_physics_sha256_canonicalizes_equivalent_spellings(tmp_path):
    """REV-beed655-01. On a manufactured source (V5, C = 1) physics_sha256
    canonicalizes four spellings. (1) A production ``types`` list is
    sorted, and a set equal to a keyword's types is written as that
    keyword: ``[1, 0]``, ``[0, 1]`` and ``all`` hash alike, and
    ``[0]``/``prompt`` and ``[1]``/``delayed`` pair up. (2) A region
    covering the whole mesh hashes as no region. (3) Frequency bounds are
    floats: ``max: 10000`` hashes as ``10000.0``. (4) A repeated kernel
    policy form is dropped: ``exact>exact`` hashes as ``exact``, and
    ``two_moment>two_moment`` as ``two_moment``. ``case_sha256`` keeps
    the spelling. On exports the family count is unknown at load, so a
    keyword and the explicit list still differ there, though the list is
    sorted."""
    base = v5_dict()
    p0, c0 = _hashes(tmp_path, 'base', base)
    for label, types, changes_case in (('types_swap', [1, 0], True),
                                       ('types_sorted', [0, 1], True),
                                       ('types_keyword', 'all', False)):
        d = copy.deepcopy(base)
        d['modes'][1]['types'] = types
        p, c = _hashes(tmp_path, label, d)
        assert p == p0, label
        assert (c != c0) is changes_case, label
    pairs = ((('types_prompt_list', [0]), ('types_prompt_key', 'prompt')),
             (('types_delayed_list', [1]), ('types_delayed_key', 'delayed')))
    for (la, ta), (lb, tb) in pairs:
        da, db = copy.deepcopy(base), copy.deepcopy(base)
        da['modes'][1]['types'], db['modes'][1]['types'] = ta, tb
        pa, _ = _hashes(tmp_path, la, da)
        pb, _ = _hashes(tmp_path, lb, db)
        assert pa == pb, (la, lb)
        assert pa != p0, (la, lb)

    d = copy.deepcopy(base)
    d['regions'].append({'id': 'whole', 'bins': list(range(64))})
    d['modes'].append({'id': 'extra', 'kind': 'production_scaling', 'region': 'whole'})
    d['modes'].append({'id': 'extra_none', 'kind': 'production_scaling'})
    p, c = _hashes(tmp_path, 'whole_region', d)
    assert p != p0
    e = copy.deepcopy(d)
    del e['modes'][-2]['region']
    assert _hashes(tmp_path, 'whole_region_dropped', e)[0] == p
    assert _hashes(tmp_path, 'whole_region_case', e)[1] != c

    d = copy.deepcopy(base)
    d['frequency']['max'] = 10000
    assert _hashes(tmp_path, 'max_int', d)[0] == p0
    d = copy.deepcopy(base)
    d['frequency'].update(min=1, max=10000)
    d2 = copy.deepcopy(base)
    d2['frequency'].update(min=1.0, max=1.0e+4)
    assert _hashes(tmp_path, 'bounds_int', d)[0] == _hashes(tmp_path, 'bounds_float', d2)[0]
    assert _hashes(tmp_path, 'bounds_int_case', d)[1] != _hashes(tmp_path, 'bounds_float', d2)[1]

    for label, policy, same in (('policy_exact_dup', 'exact>exact', p0),
                                ('policy_two_dup', 'two_moment>two_moment',
                                 None)):
        d = copy.deepcopy(base)
        d['operator']['kernel_policy'] = policy
        p, _ = _hashes(tmp_path, label, d)
        if same is not None:
            assert p == same, label
        else:
            d2 = copy.deepcopy(base)
            d2['operator']['kernel_policy'] = 'two_moment'
            assert p == _hashes(tmp_path, 'policy_two', d2)[0], label
            assert p != p0, label

    ex = _exports_dict(tmp_path)
    ex['modes'].append({'id': 'm2', 'kind': 'production_scaling', 'types': [1, 0]})
    pe, ce = _hashes(tmp_path, 'exports_list', ex)
    ex2 = copy.deepcopy(ex)
    ex2['modes'][-1]['types'] = [0, 1]
    assert _hashes(tmp_path, 'exports_sorted', ex2)[0] == pe
    ex2['modes'][-1]['types'] = 'all'
    assert _hashes(tmp_path, 'exports_keyword', ex2)[0] != pe


def test_physics_sha256_of_exports_regions_and_the_resolved_default_policy(tmp_path):
    """REV-a0853c3-02, exports. (1) A region used by a detector hashes as its
    cells: bins [0, 1], [1, 0] and bin_range [0, 2) alike, bins [0, 2]
    not. (2) The default kernel policy is resolved by the loader as the
    card states (binned_moment>two_moment with a fixed-source binding, else
    two_moment): the resolved value is in case['operator'], in a variant
    that does not set its own, and in the resolved config, and the default
    and the explicit resolved value give one physics_sha256; another policy
    gives another."""
    base = _exports_dict(tmp_path)
    base['detectors'].append({'id': 'br', 'kind': 'births', 'region': 'r'})
    p0, c0 = _hashes(tmp_path, 'base', base)
    for label, spec in (('reordered', {'bins': [1, 0]}), ('bin_range', {'bin_range': [0, 2]})):
        d = copy.deepcopy(base)
        d['regions'][0] = dict({'id': 'r'}, **spec)
        p, c = _hashes(tmp_path, label, d)
        assert p == p0 and c != c0, label
    d = copy.deepcopy(base)
    d['regions'][0] = {'id': 'r', 'bins': [0, 2]}
    assert _hashes(tmp_path, 'other_cells', d)[0] != p0

    def policy_case(name, fixed_source, policy):
        d = copy.deepcopy(base)
        d['variants'] = [{'id': 'blind', 'grouping': 'blind'},
                         {'id': 'expo', 'kernel_policy': 'exponential'}]
        if fixed_source:
            d['source']['fixed_source'] = {'id': 'fs', 'path': 'fs', 'sha256': '3' * 64}
        if policy is None:
            del d['operator']['kernel_policy']
        else:
            d['operator']['kernel_policy'] = policy
        return config.load_tfm_case(write_case(tmp_path / f'{name}.yaml', d))
    # without a binding the other policy is a non-binned one: a binned policy
    # without the binding on the source mesh is refused at load since
    # TASK-20261007-03 (tests/test_tfm_loader_binned_binding.py)
    for fixed_source, want, other in ((True, 'binned_moment>two_moment', 'two_moment'),
                                      (False, 'two_moment', 'exponential')):
        default = policy_case(f'default_{fixed_source}', fixed_source, None)
        explicit = policy_case(f'explicit_{fixed_source}', fixed_source, want)
        for c in (default, explicit):
            assert c['operator']['kernel_policy'] == want, fixed_source
            assert [v['kernel_policy'] for v in c['variants']] == [want, 'exponential']
            rc = c['resolved_config']
            assert rc['operator']['kernel_policy'] == want
            assert [v['kernel_policy'] for v in rc['variants']] == [want, 'exponential']
        assert default['physics_sha256'] == explicit['physics_sha256'], fixed_source
        assert default['sha256'] == explicit['sha256'], fixed_source
        assert policy_case(f'other_{fixed_source}', fixed_source,
                           other)['physics_sha256'] != default['physics_sha256']


def test_tfm_case_schema_reuses_the_frequency_and_outputs_blocks():
    """tfm_case.schema.json is a Draft 2020-12 top-level schema whose
    frequency and outputs blocks are the noise_case / case blocks by $ref
    (the rejections above show both are enforced)."""
    s = json.loads((PKG / 'schemas' / 'tfm_case.schema.json').read_text())
    assert s['$schema'] == 'https://json-schema.org/draft/2020-12/schema'
    assert s['$id'] == 'tfm_case.schema.json'
    assert s['properties']['frequency'] == {'$ref': 'noise_case.schema.json#/properties/frequency'}
    assert s['properties']['outputs'] == {'$ref': 'case.schema.json#/properties/outputs'}
    assert set(s['required']) == {'name', 'source', 'frequency', 'modes', 'detectors', 'outputs'}


def test_ci_workflow_runs_the_v5_case_once():
    """One CI step runs the V5 case exactly as the card states, before the
    installed-wheel rerun. Retargeted at TASK-20261012-04 P6, which adds the
    V9 flowing case as a second run_tfm step after V5 (card W1): the
    workflow's run_tfm steps are exactly [V5, V9], in that order, V5's
    command once."""
    if not (ROOT / '.github' / 'workflows' / 'test.yml').is_file():          # the release tree ships no .github/
        pytest.skip('not part of this release')
    wf = (ROOT / '.github' / 'workflows' / 'test.yml').read_text()
    cmd = ('.venv/bin/python -m msrnoise.workflows.run_tfm '
           'configs/tfm/v5_fv_manufactured_1g.yaml --output-dir 00runs/ci_tfm_v5')
    v9 = ('.venv/bin/python -m msrnoise.workflows.run_tfm '
          'configs/tfm/v9_fv_manufactured_flow_1g.yaml --output-dir 00runs/ci_tfm_v9')
    steps = [ln.split('run:', 1)[1].strip() for ln in wf.splitlines()
             if 'run:' in ln and 'msrnoise.workflows.run_tfm' in ln]
    assert steps == [cmd, v9]
    assert wf.count('msrnoise.workflows.run_tfm') == 2 and wf.count(cmd) == 1
    assert wf.index(cmd) < wf.index(v9) < wf.index('Installed wheel')


# ==================================================================== CLI

OUTPUTS = {'manifest.json', 'resolved_config.json', 'tfm_kernel.npz'}


def _manifest(out):
    return json.loads((Path(out) / 'manifest.json').read_text())


def _names(out):
    return {p.name for p in Path(out).iterdir()}


def _git_env():
    """os.environ without any GIT_* key, for every git process and every
    child that runs git (run_tfm.repo_state) started here: an inherited
    GIT_DIR or GIT_WORK_TREE must not redirect them into another repository
    (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True,
                          timeout=60, env=_git_env())


def _from_checkout() -> bool:
    """True when the msrnoise under test is ROOT/src/msrnoise (not an
    installed wheel)."""
    return PKG == (ROOT / 'src' / 'msrnoise').resolve()


def _own_checkout() -> bool:
    """True when the msrnoise under test is ROOT/src/msrnoise and ROOT is the
    top level of its own git checkout (``run_tfm.repo_state``'s rule). A
    source tree exported (``git archive``) inside another repository is not:
    git walks up to the enclosing repository, and repo_state reports no
    HEAD there (REV-8fb5d86-01)."""
    if not _from_checkout():
        return False
    top = _git('rev-parse', '--show-toplevel')
    return top.returncode == 0 and Path(top.stdout.strip()).resolve() == ROOT.resolve()


def _dirty() -> bool:
    return bool(_git('status', '--porcelain', '--untracked-files=no').stdout.strip())


@pytest.fixture(scope='module')
def ci_run(tmp_path_factory):
    """The CI step: ``python -m msrnoise.workflows.run_tfm
    configs/tfm/v5_fv_manufactured_1g.yaml --output-dir <fresh>`` from the
    repository root (one run, reused below)."""
    out = tmp_path_factory.mktemp('ci') / 'ci_tfm_v5'
    env = dict(_git_env(), PYTHONPATH=PYPATH)
    dirty_before = _dirty() if _own_checkout() else None
    proc = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm',
                           'configs/tfm/v5_fv_manufactured_1g.yaml', '--output-dir', str(out)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    dirty_after = _dirty() if _own_checkout() else None
    return {'proc': proc, 'out': out, 'env': env, 'dirty': {dirty_before, dirty_after}}


CI_MODES = [mode_spec('nu'), mode_spec('nu', LEFT), mode_spec('abs'), mode_spec('abs', LEFT),
            mode_spec('src')]
CI_DETS = [det_spec('births'), det_spec('births', LEFT), det_spec('births', RIGHT),
           det_spec('production'), det_spec('production', LEFT), det_spec('flux'),
           det_spec('flux', LEFT), det_spec('flux', RIGHT)]


def test_ci_case_passes_every_gate(ci_run):
    """Exit 0; the three gates pass (FV reference <= 1e-9 for the primary
    and both variants, kernel forms with all three relations asserted,
    backward error <= 1e-12); exactly the three outputs remain (no lock, no
    temporary manifest)."""
    proc, out = ci_run['proc'], ci_run['out']
    assert proc.returncode == 0, proc.stderr
    assert 'gate fv_reference: pass' in proc.stdout and 'gate kernel_forms: pass' in proc.stdout
    assert _names(out) == OUTPUTS
    man = _manifest(out)
    assert man['verification_passed'] is True
    g = man['verification']['gates']
    assert set(g) == {'fv_reference', 'kernel_forms', 'backward_error'}
    assert all(x['pass'] for x in g.values())
    assert g['fv_reference']['rtol'] == 1e-9 and g['fv_reference']['max_rel'] <= 1e-9
    assert set(g['fv_reference']['per_operator']) == {'primary', 'family', 'blind'}
    assert g['kernel_forms']['asserted'] == ['closed_loop_rule',
                                             'two_moment_gamma_below_exponential',
                                             'binned_moment_at_or_below_binned']
    assert g['backward_error']['max'] <= 1e-12 and g['backward_error']['limit'] == 1e-12
    z = np.load(out / 'tfm_kernel.npz')
    point = {'primary': z['rel_err_fv'], 'family': z['rel_err_fv_variant_family'],
             'blind': z['rel_err_fv_variant_blind']}
    for label, arr in point.items():                 # the gate is the pointwise maximum
        assert g['fv_reference']['per_operator'][label] == pytest.approx(arr.max(), rel=1e-12,
                                                                         abs=0)
    assert g['fv_reference']['max_rel'] == max(g['fv_reference']['per_operator'].values())
    be = max(z[k].max() for k in ('backward_error', 'backward_error_variant_family',
                                  'backward_error_variant_blind', 'fv_backward_error'))
    assert g['backward_error']['max'] == pytest.approx(be, rel=1e-12, abs=0)


def test_ci_artifact_equals_the_independent_fv_reference(ci_run, v5):
    """tfm_kernel.npz: omega is the case grid (1e-2..1e4 rad/s, 61 log
    points); K (pooled) and both variants equal the FV reference built
    here to <= 1e-9 (abs-max per detector and mode, and pointwise), and so
    does K_fv; rel_err_fv is |K - K_fv|/|K_fv|; the report arrays agree
    with the closed form N(1+sT)/D and the rule computed here; the ids and
    names follow the case order."""
    model, ref = v5
    z = np.load(ci_run['out'] / 'tfm_kernel.npz')
    assert np.allclose(z['omega'], OMEGA_V5, rtol=1e-14, atol=0)
    want = fv_reference(ref, model.mesh, V5_MAT['precursors'], z['omega'], CI_MODES, CI_DETS)
    for key in ('K', 'K_variant_family', 'K_variant_blind', 'K_fv'):
        assert z[key].shape == (61, 8, 5)
        assert _rel_absmax(z[key], want) <= 1e-9, key
        assert _rel_point(z[key], want) <= 1e-9, key
    assert np.allclose(z['rel_err_fv'], np.abs(z['K'] - z['K_fv']) / np.abs(z['K_fv']),
                       rtol=1e-12, atol=0)
    assert list(z['axes']) == ['omega', 'detector', 'mode']
    assert list(z['mode_ids']) == ['nu_uniform', 'nu_left', 'absorption_uniform',
                                   'absorption_left', 'source']
    assert list(z['detector_ids']) == ['births', 'births_left', 'births_right', 'production',
                                       'production_left', 'flux', 'flux_left', 'flux_right']
    assert list(z['detector_names'])[5:] == ['flux', 'flux[left_quarter]', 'flux[right_quarter]']
    assert list(z['kf_forms']) == list(mf.KERNEL_FORMS)
    s = 1j * z['omega']
    assert _rel_point(z['kf_K_exact'], closed_forms(ref, z['omega'])[('births', 'nu')]) <= 1e-10
    assert _rel_point(z['kf_mu'], ref.N(s) / (1 + s * ref.T)) <= 1e-10
    sel = z['kf_omega_T'] <= 0.1
    ratio = z['kf_error'][0][sel] / z['kf_rule'][sel]
    assert 0.95 <= ratio.min() and ratio.max() <= 1.01
    assert np.allclose(z['kf_rule_ratio'], z['kf_error'][0] / z['kf_rule'], rtol=1e-12)


def _source_tree_sha(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            h.update(p.relative_to(root).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


def test_ci_manifest_contents(ci_run):
    """The manifest carries what the card lists: inputs with sha256 values
    (material and geometry: path, config hash, file sha256; P1 checks not
    applicable), k per replica with sum M, grouping, kernel policy with
    form shares per operator, the fallback sensitivity (not applicable),
    delayed_kernel, shape_source, the closure labels, the born-type
    independence assumption, both parameter conventions (operator and P3:
    beta = 0.0064, Lambda = T), the axis names with exp(+i omega t) and
    rad/s, the thread environment (OMP, OpenBLAS, MKL), repo HEAD and dirty
    flag, the applicability label; case/physics/source sha256 equal the
    loader's and the package's, embedded in the npz; artifacts_sha256 match
    the files; resolved_config.json is the loader's resolved config and
    hashes to case_sha256."""
    out, env = ci_run['out'], ci_run['env']
    man = _manifest(out)
    case = config.load_tfm_case(CASE_V5)
    assert man['kind'] == 'tfm-c kernel case' and man['artifact_schema_version'] == 1
    assert man['case_name'] == 'v5_fv_manufactured_1g' and man['source_kind'] == 'manufactured'
    assert man['case_sha256'] == case['sha256'] and man['physics_sha256'] == case['physics_sha256']
    assert man['source_sha256'] == _source_tree_sha(PKG)
    z = np.load(out / 'tfm_kernel.npz')
    for key in ('case_sha256', 'physics_sha256', 'source_sha256'):
        assert str(z[key]) == man[key], key
    for name in ('tfm_kernel.npz', 'resolved_config.json'):
        want = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert man['artifacts_sha256'][name] == want, name
    resolved = json.loads((out / 'resolved_config.json').read_text())
    assert resolved == json.loads(json.dumps(case['resolved_config']))
    assert config.config_hash(resolved) == man['case_sha256']
    # inputs
    inp = man['inputs']
    for key, path in (('material', MATERIAL), ('geometry', GEOMETRY)):
        assert Path(inp[key]['path']) == path.resolve()
        assert inp[key]['file_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert inp[key]['sha256'] == config.config_hash(config.load_yaml(path))
    assert 'not applicable' in inp['p1_checks']
    # k per replica, sum M
    (rep,) = man['replicas']
    assert rep['k'] == pytest.approx(1.0, abs=1e-12) and rep['sum_M'] == pytest.approx(1.0,
                                                                                      abs=1e-12)
    assert rep['k_exact'] == 1.0
    # grouping, kernel policy and form shares, fallback, kernels, closures
    assert man['grouping'] == 'pooled'
    assert man['delayed_kernel'] == 'element' and man['shape_source'] == 'own'
    assert set(man['kernel_policy']) == {'primary', 'family', 'blind'}
    for label, rows in man['kernel_policy'].items():
        assert rows[0]['kernel_policy'] == 'exact'
        assert rows[0]['form_shares']['share'] == {'exact': 1.0}, label
    assert 'not applicable' in man['fallback_sensitivity']
    assert [c['id'] for c in man['closures']] == ['absorption_uniform', 'absorption_left']
    assert all(c['closure'] == 'B' and c['closure_status'].startswith('exact')
               for c in man['closures'])
    assert man['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
    # both parameter conventions
    for label, rows in man['parameters'].items():
        par = rows[0]['parameters']
        assert par['operator']['beta'] == pytest.approx(0.0064, rel=1e-12, abs=0), label
        assert par['p3']['beta'] == pytest.approx(0.0064, rel=1e-12, abs=0), label
        assert par['operator']['Lambda_c_s'] == pytest.approx(T_V5, rel=1e-12, abs=0), label
        assert par['p3']['Lambda_TFM_s'] == pytest.approx(T_V5, rel=1e-12, abs=0), label
        assert rows[0]['residue']['psi_K1_x0_s'] == pytest.approx(T_V5 + 0.0064 / 0.0784,
                                                                  rel=1e-12, abs=0)
    # axes and conventions
    assert man['harmonic_convention'] == 'exp(+i*omega*t)' and man['frequency_unit'] == 'rad/s'
    ax = man['axes']
    assert ax['K'] == ['omega', 'detector', 'mode'] and ax['npz_K'] == ax['K']
    assert ax['convention'] == tfm.CONVENTION and ax['frequency_unit'] == 'rad/s'
    assert [m['id'] for m in ax['modes']] == list(z['mode_ids'])
    assert [d['id'] for d in ax['detectors']] == list(z['detector_ids'])
    assert ax['detectors'][5]['kind'] == 'flux' and 'flux' in ax['detectors'][5]['unit']
    assert man['frequency'] == case['frequency'] and man['n_omega'] == 61
    # threads, repo, applicability
    th = man['threads']
    assert th['environment'] == {k: env.get(k) for k in ('OMP_NUM_THREADS',
                                                         'OPENBLAS_NUM_THREADS',
                                                         'MKL_NUM_THREADS')}
    assert th['required'] is None
    repo = man['repo']
    if _own_checkout() and _git('rev-parse', 'HEAD').returncode == 0:
        assert repo['head'] == _git('rev-parse', 'HEAD').stdout.strip()
        assert repo['dirty'] in ci_run['dirty']
        assert Path(repo['toplevel']) == ROOT.resolve()
    else:            # an installed package, no git checkout, or a tree inside another repo
        assert repo['head'] is None and repo['dirty'] is None and repo['note']
        if _from_checkout() and _git('rev-parse', '--show-toplevel').returncode == 0:
            assert 'does not run from this checkout' in repo['note']
    assert man['applicability'] == 'manufactured_code_verification'
    assert man['model']['applicability'] == 'manufactured_code_verification'
    assert man['model']['n_cells'] == 64 and man['model']['k'] == 1.0
    assert man['kernel_form_report']['passed'] is True
    assert man['verification']['fv_reference'] == {'rtol': 1e-9}
    op = man['operators']['primary']
    assert op['fv_comparison']['gated'] is True and op['fv_comparison']['max_rel_absmax'] <= 1e-9
    assert man['peak_rss_bytes'] > 0 and man['wall_time_s'] > 0


# ------------------------------------------------- small manufactured case

def small_case(tmp, **edits):
    """A fast manufactured case: msr_1g_baseline on a 30 cm, 12-cell
    reflecting slab, 4 frequencies, nu / closure-B / source modes, births,
    regional production and flux detectors, an exact 'blind' variant and an
    ungated exponential variant. ``edits``: top-level replacements."""
    tmp = Path(tmp)
    geo = dict(V5_GEO, name='slab_small', length_cm=30.0, n_cells=12)
    case = {'name': 'p3_small',
            'source': {'kind': 'manufactured', 'material': str(MATERIAL),
                       'geometry': str(write_case(tmp / 'geo_small.yaml', geo))},
            'frequency': {'unit': 'rad/s', 'min': 1.0, 'max': 1.0e+3, 'n_points': 4,
                          'spacing': 'log'},
            'variants': [{'id': 'blind', 'grouping': 'blind'},
                         {'id': 'expo', 'kernel_policy': 'exponential'}],
            'regions': [{'id': 'left', 'bin_range': [0, 4]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                      {'id': 'ab', 'kind': 'absorption', 'region': 'left'},
                      {'id': 'src', 'kind': 'source'}],
            'detectors': [{'id': 'b', 'kind': 'births'},
                          {'id': 'p', 'kind': 'production', 'region': 'left'},
                          {'id': 'f', 'kind': 'flux'}],
            'verification': {'max_backward_error': 1.0e-12, 'fv_reference': {'rtol': 1.0e-9}},
            'outputs': {'format': 'npz', 'dir': 'small_default_out'}}
    case.update(edits)
    return write_case(tmp / 'small.yaml', case)


def cli(case, out=None):
    args = [str(case)] + ([] if out is None else ['--output-dir', str(out)])
    return run_tfm.main(args)


def test_small_case_passes_and_gates_only_exact_operators(tmp_path, capsys):
    """Exit 0. The exact primary and its blind variant are gated against the
    FV block; the exponential variant is computed and compared but not
    gated (its FV difference is far above the rtol), and the npz carries its
    K without a gated rel_err."""
    out = tmp_path / 'out'
    assert cli(small_case(tmp_path), out) == 0
    assert 'manifest:' in capsys.readouterr().out
    man = _manifest(out)
    assert man['verification_passed'] is True
    g = man['verification']['gates']['fv_reference']
    assert set(g['per_operator']) == {'primary', 'blind'} and g['max_rel'] <= 1e-9
    ex = man['operators']['expo']['fv_comparison']
    assert ex['gated'] is False and ex['max_rel_pointwise'] > 1e-6
    z = np.load(out / 'tfm_kernel.npz')
    assert {'K', 'K_variant_blind', 'K_variant_expo', 'rel_err_fv', 'rel_err_fv_variant_blind'} \
        <= set(z.files)
    assert 'rel_err_fv_variant_expo' not in z.files and z['K'].shape == (4, 3, 3)
    assert man['kernel_form_report'] is None and 'kernel_forms' not in man['verification']['gates']


def test_noncritical_case_gates_the_exact_operator_only(tmp_path):
    """A k = 1.3 material (nu_Sigma_f = 1.3 Sigma_a) loaded without a
    verification block (defaults: FV rtol 1e-9, backward error 1e-12): the
    exact critical operator passes the FV gate (the FV block runs with
    nu_Sigma_f/k); the variants with normalization 'none' and with
    delayed_kernel 'instantaneous' are computed, compared and not gated
    (both far from the FV response)."""
    mat = copy.deepcopy(V5_MAT)
    mat['name'] = 'k13'
    mat['medium']['nu_sigma_f'] = 1.3e-2
    case = config.load_yaml(small_case(tmp_path))
    case['source']['material'] = str(write_case(tmp_path / 'k13.yaml', mat))
    del case['verification']
    case['variants'] = [{'id': 'none', 'normalization': 'none'},
                        {'id': 'inst', 'delayed_kernel': 'instantaneous'}]
    path = write_case(tmp_path / 'k13_case.yaml', case)
    loaded = config.load_tfm_case(path)
    assert loaded['verification'] == {'max_backward_error': 1e-12, 'fv_reference': {'rtol': 1e-9}}
    out = tmp_path / 'out'
    assert cli(path, out) == 0
    man = _manifest(out)
    g = man['verification']['gates']['fv_reference']
    assert set(g['per_operator']) == {'primary'} and g['max_rel'] <= 1e-9
    for label in ('none', 'inst'):
        cmp_ = man['operators'][label]['fv_comparison']
        assert cmp_['gated'] is False and cmp_['max_rel_pointwise'] > 1e-6, label
    assert man['replicas'][0]['k_exact'] == pytest.approx(1.3, rel=1e-15, abs=0)
    assert man['replicas'][0]['k'] == pytest.approx(1.3, rel=1e-12, abs=0)


def test_manifest_is_written_last_through_a_temporary_file(tmp_path, monkeypatch):
    """When the manifest is assembled, the lock and both artifacts exist and
    the manifest does not; the manifest text goes to manifest.json.tmp and
    is renamed onto manifest.json; afterwards the lock is gone."""
    out = tmp_path / 'out'
    seen, writes, renames = [], [], []
    real_repo, real_write, real_replace = run_tfm.repo_state, Path.write_text, Path.replace

    def repo_spy():
        seen.append(_names(out))
        return real_repo()

    def write_spy(self, *a, **k):
        writes.append(self.name)
        return real_write(self, *a, **k)

    def replace_spy(self, target):
        renames.append((self.name, Path(target).name))
        return real_replace(self, target)
    monkeypatch.setattr(run_tfm, 'repo_state', repo_spy)
    monkeypatch.setattr(Path, 'write_text', write_spy)
    monkeypatch.setattr(Path, 'replace', replace_spy)
    assert cli(small_case(tmp_path), out) == 0
    assert seen == [{'.writing', 'resolved_config.json', 'tfm_kernel.npz'}]
    out_writes = [w for w in writes if w in OUTPUTS | {'manifest.json.tmp'}]
    assert out_writes == ['resolved_config.json', 'manifest.json.tmp']
    assert renames == [('manifest.json.tmp', 'manifest.json')]
    assert _names(out) == OUTPUTS


def test_failure_while_writing_publishes_no_manifest_and_releases_the_lock(tmp_path,
                                                                           monkeypatch):
    """An I/O error after the artifacts (here while the manifest is being
    assembled) exits 2: no manifest.json (the completion marker), no
    temporary manifest, and the lock is released."""
    out = tmp_path / 'out'

    def boom():
        raise OSError('disk went away')
    monkeypatch.setattr(run_tfm, 'repo_state', boom)
    assert cli(small_case(tmp_path), out) == 2
    names = _names(out)
    assert 'manifest.json' not in names and 'manifest.json.tmp' not in names
    assert '.writing' not in names


@pytest.mark.parametrize('name', sorted(OUTPUTS))
def test_existing_output_is_refused_and_left_untouched(tmp_path, name, capsys):
    out = tmp_path / 'out'
    out.mkdir()
    (out / name).write_bytes(b'earlier run')
    assert cli(small_case(tmp_path), out) == 2
    assert 'output exists' in capsys.readouterr().err
    assert _names(out) == {name} and (out / name).read_bytes() == b'earlier run'


def test_a_writing_lock_refuses_the_run(tmp_path):
    """Another run's .writing lock: exit 2, nothing written, the lock left
    for its owner."""
    out = tmp_path / 'out'
    out.mkdir()
    (out / '.writing').write_text('')
    assert cli(small_case(tmp_path), out) == 2
    assert _names(out) == {'.writing'}


def test_output_dir_defaults_to_the_case_outputs_dir_relative_to_cwd(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    assert cli(small_case(tmp_path)) == 0
    assert _names(work / 'small_default_out') == OUTPUTS
    man = _manifest(work / 'small_default_out')
    assert 'relative to invocation CWD' in man['output_path_convention']


@pytest.mark.parametrize('gate', ['fv_reference', 'backward_error', 'kernel_forms'])
def test_a_failed_gate_exits_1_with_outputs_and_verification_passed_false(tmp_path, gate,
                                                                          capsys):
    """Each gate alone: fv_reference with rtol 1e-16 (the agreement is
    ~1e-14 here, not exact), the backward error with a 1e-30 limit, the
    kernel forms with the closed-loop ratio band [1.5, 2] (the ratio is ~1
    for omega T <= 0.045). Exit 1, all three outputs written, the manifest
    records verification_passed false and that gate's failure, the others
    pass."""
    ver = {'max_backward_error': 1.0e-12, 'fv_reference': {'rtol': 1.0e-9}}
    edits = {}
    if gate == 'fv_reference':
        ver['fv_reference'] = {'rtol': 1.0e-16}
    elif gate == 'backward_error':
        ver['max_backward_error'] = 1.0e-30
    else:
        ver['kernel_forms'] = {'mode': 'nu', 'detector': 'b', 'forms': ['exponential'],
                               'closed_loop_rule': {'omega_T_max': 0.1, 'ratio_min': 1.5,
                                                    'ratio_max': 2.0}}
        edits['frequency'] = {'unit': 'rad/s', 'min': 1.0, 'max': 1.0e+2, 'n_points': 3,
                              'spacing': 'log'}
    out = tmp_path / 'out'
    assert cli(small_case(tmp_path, verification=ver, **edits), out) == 1
    assert 'FAIL' in capsys.readouterr().out
    assert _names(out) == OUTPUTS
    man = _manifest(out)
    assert man['verification_passed'] is False
    gates = man['verification']['gates']
    assert gates[gate]['pass'] is False
    assert all(g['pass'] for k, g in gates.items() if k != gate)
    if gate == 'fv_reference':
        assert 0 < gates[gate]['max_rel'] <= 1e-9
    if gate == 'kernel_forms':
        res = gates[gate]['results']['closed_loop_rule']
        assert 0.95 <= res['ratio_min'] and res['ratio_max'] <= 1.01
        ok = small_case(tmp_path, verification=dict(ver, kernel_forms=dict(
            ver['kernel_forms'], closed_loop_rule={'omega_T_max': 0.1, 'ratio_min': 0.5,
                                                   'ratio_max': 2.0})), **edits)
        assert cli(ok, tmp_path / 'out_ok') == 0


def test_the_backward_error_gate_covers_the_fv_block_solves(tmp_path, monkeypatch):
    """The backward-error gate covers every FV block solve as well as every
    TFM solve: an FV reference reporting a backward error of 1e-3 (the TFM
    solves unchanged) fails it (exit 1)."""
    real = mf.ManufacturedTFM.fv_response

    def bad_fv(self, *a, **k):
        out = real(self, *a, **k)
        out['backward_error'] = np.full_like(out['backward_error'], 1e-3)
        return out
    monkeypatch.setattr(mf.ManufacturedTFM, 'fv_response', bad_fv)
    out = tmp_path / 'out'
    assert cli(small_case(tmp_path), out) == 1
    g = _manifest(out)['verification']['gates']
    assert g['backward_error']['pass'] is False and g['backward_error']['max'] == 1e-3
    assert g['fv_reference']['pass'] is True


def test_build_detectors_refuses_a_flux_detector_without_a_manufactured_model():
    """Defence in depth behind the loader: a flux detector reaching
    build_detectors without a manufactured model is a ConfigError."""
    case = {'regions': {}, 'detectors': [{'id': 'f', 'kind': 'flux', 'normalize': 'absolute'}]}
    with pytest.raises(config.ConfigError, match='flux needs a manufactured source'):
        run_tfm.build_detectors(case)
    model = mf.from_config(V5_MAT, V5_GEO)
    ((fid, det),) = run_tfm.build_detectors(case, model)
    assert fid == 'f' and isinstance(det, mf.FluxDetector) and det.model is model


def test_invalid_configuration_exits_2_and_writes_nothing(tmp_path, capsys):
    """A schema error, a loader error, a missing case file and a missing
    material file: exit 2, the message on stderr, and the output directory
    is not even created."""
    bad = [write_case(tmp_path / 'schema.yaml', {'name': 'x'}),
           small_case(tmp_path / 'dup', modes=[{'id': 'nu', 'kind': 'production_scaling'},
                                               {'id': 'nu', 'kind': 'source'}]),
           tmp_path / 'missing.yaml']
    c = config.load_yaml(small_case(tmp_path / 'mat'))
    c['source']['material'] = str(tmp_path / 'no_such_material.yaml')
    bad.append(write_case(tmp_path / 'mat' / 'nomat.yaml', c))
    for i, case in enumerate(bad):
        out = tmp_path / f'out{i}'
        assert cli(case, out) == 2, case
        assert 'tfm case failed' in capsys.readouterr().err
        assert not out.exists(), case


# ------------------------------------- operator labels (REV-a0853c3-01)

def test_a_variant_id_primary_exits_2_and_writes_nothing(tmp_path, capsys):
    """'primary' labels the operator block (npz K, backward_error, rel_err_fv
    and the manifest's per-operator records). A variant with that id, exact
    or not, would take them over (the published K would be the variant's
    while the gate certified the primary): the CLI refuses it at load, exit 2,
    and the output directory is not created."""
    for i, variant in enumerate(({'id': 'primary', 'kernel_policy': 'two_moment'},
                                 {'id': 'primary'})):
        case = small_case(tmp_path / f'c{i}', variants=[{'id': 'blind', 'grouping': 'blind'},
                                                        variant])
        out = tmp_path / f'out{i}'
        assert cli(case, out) == 2, variant
        assert "variant id 'primary' is reserved" in capsys.readouterr().err
        assert not out.exists(), variant


def test_operator_configs_refuses_repeated_labels():
    """run_tfm._operator_configs (the labels that key the npz arrays and the
    per-operator records) refuses a variant labelled 'primary' and two
    variants with one id (ConfigError, exit 2), whatever the loader let
    through; distinct ids give 'primary' first, then the variants in order
    without their id."""
    op = {'grouping': 'pooled', 'kernel_policy': 'exact'}
    ok = {'operator': op, 'variants': [dict(op, id='a', grouping='blind'), dict(op, id='b')]}
    assert run_tfm._operator_configs(ok) == [('primary', op), ('a', dict(op, grouping='blind')),
                                             ('b', op)]
    for ids, dup in ((['primary'], 'primary'), (['a', 'primary'], 'primary'),
                     (['a', 'a'], 'a'), (['a', 'b', 'a'], 'a')):
        case = {'operator': op, 'variants': [dict(op, id=i) for i in ids]}
        with pytest.raises(config.ConfigError, match=re.escape(f'operator labels not unique: '
                                                                f"['{dup}']")):
            run_tfm._operator_configs(case)


def _bypass_loader(monkeypatch, edit):
    """config.load_tfm_case, as run_tfm calls it, with ``edit`` applied to the
    loaded case: what a loader without its id checks would hand run()."""
    real = config.load_tfm_case

    def load(path):
        case = real(path)
        edit(case)
        return case
    monkeypatch.setattr(config, 'load_tfm_case', load)


def _spy_computation(monkeypatch):
    """Record every call that starts the computation: the manufactured model
    and its FV block, the TFM solve, opening an export."""
    from msrnoise.tfm import validate
    calls = []

    def spy(owner, name):
        real = getattr(owner, name)

        def fn(*a, **k):
            calls.append(name)
            return real(*a, **k)
        monkeypatch.setattr(owner, name, fn)
    spy(mf, 'from_config')
    spy(mf.ManufacturedTFM, 'fv_response')
    spy(tfm, 'solve')
    spy(validate, 'open_artifact')
    return calls


@pytest.mark.parametrize('kind', ['manufactured', 'exports'])
@pytest.mark.parametrize('collision', ['variant_primary', 'variant_ids'])
def test_run_refuses_repeated_labels_before_computing(tmp_path, monkeypatch, capsys, exports,
                                                      kind, collision):
    """Behind the loader: with its id checks bypassed (a variant relabelled
    'primary', or the second variant given the first one's id), run()
    refuses the repeated operator label before anything is computed (no
    model, FV block, TFM solve or export opened): exit 2, no output
    directory."""
    if kind == 'manufactured':
        case = small_case(tmp_path)
    else:
        case = exports_case(tmp_path, exports, {('variants',): [
            {'id': 'v1', 'kernel_policy': 'two_moment'},
            {'id': 'v2', 'kernel_policy': 'exponential'}]})

    def edit(c):
        c['variants'][1]['id'] = 'primary' if collision == 'variant_primary' else \
            c['variants'][0]['id']
    _bypass_loader(monkeypatch, edit)
    calls = _spy_computation(monkeypatch)
    out = tmp_path / 'out'
    assert cli(case, out) == 2
    err = capsys.readouterr().err
    assert 'operator labels not unique' in err, err
    assert calls == [] and not out.exists()


def test_store_refuses_to_overwrite_an_npz_array():
    arrays = {}
    run_tfm._store(arrays, 'K', 1)
    with pytest.raises(RuntimeError, match="npz array 'K' written twice"):
        run_tfm._store(arrays, 'K', 2)
    assert arrays == {'K': 1}


@pytest.mark.parametrize('kind', ['manufactured', 'exports'])
def test_a_label_collision_past_every_label_check_publishes_nothing(tmp_path, monkeypatch,
                                                                    capsys, exports, kind):
    """Defence in depth: with _operator_configs itself bypassed (it hands the
    run two operators labelled 'primary', the second a two_moment one), the
    second write of the npz K raises instead of replacing the first: exit
    2, no output directory."""
    def configs(case):
        return [('primary', dict(case['operator'])),
                ('primary', dict(case['operator'], kernel_policy='two_moment'))]
    monkeypatch.setattr(run_tfm, '_operator_configs', configs)
    case = small_case(tmp_path) if kind == 'manufactured' else exports_case(tmp_path, exports)
    out = tmp_path / 'out'
    assert cli(case, out) == 2
    assert "npz array 'K' written twice" in capsys.readouterr().err
    assert not out.exists()


def test_manifest_records_are_keyed_by_id_when_names_collide(tmp_path):
    """Mode and detector NAMES need not be unique (births absolute and own
    are both 'births', flux absolute and own both 'flux', two uniform source
    modes both 'source'); the manifest's per-operator records are keyed by
    id. fv_comparison.pointwise_max ('detector id/mode id') has all n_det x
    n_mode entries, each the maximum over omega of |K - K_fv|/|K_fv| of that
    pair from the npz (gated and ungated operators); the solve record
    carries mode_ids and detector_ids in case order and its units keyed by
    id, both births units present."""
    det_ids = ['b', 'b_own', 'p', 'f', 'f_own']
    mode_ids = ['nu', 'ab', 'src', 'src2']
    case = small_case(tmp_path, detectors=[
        {'id': 'b', 'kind': 'births'}, {'id': 'b_own', 'kind': 'births', 'normalize': 'own'},
        {'id': 'p', 'kind': 'production', 'region': 'left'}, {'id': 'f', 'kind': 'flux'},
        {'id': 'f_own', 'kind': 'flux', 'normalize': 'own'}], modes=[
        {'id': 'nu', 'kind': 'production_scaling'},
        {'id': 'ab', 'kind': 'absorption', 'region': 'left'},
        {'id': 'src', 'kind': 'source'}, {'id': 'src2', 'kind': 'source'}])
    out = tmp_path / 'out'
    assert cli(case, out) == 0
    man = _manifest(out)
    z = np.load(out / 'tfm_kernel.npz')
    assert list(z['detector_ids']) == det_ids and list(z['mode_ids']) == mode_ids
    assert list(z['detector_names']) == ['births', 'births', 'production[left]', 'flux', 'flux']
    assert list(z['mode_names'])[2:] == ['source', 'source']
    units = {d['id']: d['unit'] for d in man['axes']['detectors']}
    assert units['b'] != units['b_own'] and 'relative to the steady' in units['b_own']
    mode_units = {m['id']: m['unit'] for m in man['axes']['modes']}
    assert set(man['operators']) == {'primary', 'blind', 'expo'}
    for label, op in man['operators'].items():
        fv = op['fv_comparison']
        assert fv['pointwise_max_keys'] == 'detector id/mode id'
        pm = fv['pointwise_max']
        assert set(pm) == {f'{d}/{m}' for d in det_ids for m in mode_ids}, label
        k = z['K'] if label == 'primary' else z[f'K_variant_{label}']
        rel = np.abs(k - z['K_fv']) / np.abs(z['K_fv'])
        for a, d in enumerate(det_ids):
            for b, m in enumerate(mode_ids):
                assert pm[f'{d}/{m}'] == pytest.approx(rel[:, a, b].max(), rel=1e-12, abs=0)
        assert max(pm.values()) == pytest.approx(fv['max_rel_pointwise'], rel=1e-12, abs=0)
        solve = op['solve']
        assert solve['detector_ids'] == det_ids and solve['mode_ids'] == mode_ids, label
        assert solve['units']['detectors'] == units, label
        assert solve['units']['modes'] == mode_units, label
        assert len(solve['detectors']) == 5 and len(solve['modes']) == 4
    assert man['verification_passed'] is True


def test_thread_requirement(tmp_path, monkeypatch):
    """threads: N needs OMP_NUM_THREADS or OPENBLAS_NUM_THREADS set and every
    set variable (MKL included) equal to N; otherwise the run is refused
    (exit 2, nothing written). A matching environment runs and records the
    requirement."""
    for k in run_tfm.THREAD_VARS:
        monkeypatch.delenv(k, raising=False)
    ok_envs = [{'OMP_NUM_THREADS': '3'}, {'OPENBLAS_NUM_THREADS': '3'},
               {'OMP_NUM_THREADS': '3', 'OPENBLAS_NUM_THREADS': ' 3 ', 'MKL_NUM_THREADS': '3'}]
    bad_envs = [{}, {'MKL_NUM_THREADS': '3'}, {'OMP_NUM_THREADS': '1'},
                {'OMP_NUM_THREADS': '3', 'OPENBLAS_NUM_THREADS': '2'},
                {'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '4'}]
    for env in ok_envs + bad_envs:
        with monkeypatch.context() as m:
            for k, v in env.items():
                m.setenv(k, v)
            if env in ok_envs:
                rec = run_tfm.thread_record(3)
                assert rec['match'] is True and rec['required'] == 3, env
            else:
                with pytest.raises(config.ConfigError, match='requires 3 threads'):
                    run_tfm.thread_record(3)
    assert 'match' not in run_tfm.thread_record(None)
    case = small_case(tmp_path, threads=3)
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    assert cli(case, tmp_path / 'refused') == 2 and not (tmp_path / 'refused').exists()
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '3')
    assert cli(case, tmp_path / 'ok') == 0
    th = _manifest(tmp_path / 'ok')['threads']
    assert th['required'] == 3 and th['match'] is True
    assert th['environment']['OMP_NUM_THREADS'] == '3'


def _fake_module(base):
    p = Path(base) / 'lib' / 'site-packages' / 'msrnoise' / 'workflows' / 'run_tfm.py'
    p.parent.mkdir(parents=True)
    p.write_text('# installed copy\n')
    return p


def _git_in(repo, *args):
    return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c',
                           'user.email=t@example.invalid', '-c', 'commit.gpgsign=false',
                           '-c', 'core.hooksPath=/dev/null', *args],
                          capture_output=True, text=True, timeout=60, check=True,
                          env=_git_env())


def test_repo_state_for_installed_packages_and_checkouts(tmp_path, monkeypatch):
    """repo_state reports HEAD and the dirty flag only for the checkout the
    module runs from: an installed copy outside any repository ('not a git
    checkout'), an installed copy inside an unrelated repository (e.g. a
    venv in a checkout: 'does not run from this checkout') both give head
    and dirty None; in its own checkout HEAD is that commit, a modified
    tracked file makes it dirty and an untracked file does not (counted
    separately)."""
    lone = tmp_path / 'lone'
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)            # a W node (tests/test_git_env_hygiene.py); repo_state
        # strips GIT_* itself since TASK-20261011-01 B95 (tests/test_backlog_20261011_run_tfm.py)
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    monkeypatch.setattr(run_tfm, '__file__', str(_fake_module(lone)))
    st = run_tfm.repo_state()
    assert st['head'] is None and st['dirty'] is None and 'not a git checkout' in st['note']
    other = tmp_path / 'other'
    other.mkdir()
    _git_in(other, 'init', '-q')
    monkeypatch.setattr(run_tfm, '__file__', str(_fake_module(other)))
    st = run_tfm.repo_state()
    assert st['head'] is None and st['dirty'] is None
    assert 'does not run from this checkout' in st['note']
    own = tmp_path / 'own'
    mod = own / 'src' / 'msrnoise' / 'workflows' / 'run_tfm.py'
    mod.parent.mkdir(parents=True)
    mod.write_text('# checkout copy\n')
    _git_in(own, 'init', '-q')
    _git_in(own, 'add', '.')
    _git_in(own, 'commit', '-q', '-m', 'c')
    head = _git_in(own, 'rev-parse', 'HEAD').stdout.strip()
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    st = run_tfm.repo_state()
    assert st['head'] == head and st['dirty'] is False and st['n_untracked'] == 0
    (own / 'notes.txt').write_text('untracked')
    st = run_tfm.repo_state()
    assert st['dirty'] is False and st['n_untracked'] == 1
    mod.write_text('# edited\n')
    st = run_tfm.repo_state()
    assert st['dirty'] is True and st['n_modified_tracked'] == 1 and st['head'] == head


# ------------------------------------------------------------ exports case

@pytest.fixture(scope='module')
def exports(tmp_path_factory):
    """P1 synthetic exports (helpers of tests/test_tfm_c_p1.py through the
    P2a module): two TFM-B P3 replicas (build 2, physical M2) with their
    gates_v2 record, a P2 fixed-source kernel (build 1, element (10, 10)
    without a tally) with its record."""
    p2a = _load('_tfm_c_p2a_helpers_for_p3', ROOT / 'tests' / 'test_tfm_c_p2a.py')
    p1 = p2a.P1
    tmp = tmp_path_factory.mktemp('exports')
    reps = [p1.make(tmp, 'p3', seed=s, build=p1.BUILD_2) for s in (1, 2)]
    for r in reps:
        r.rewrite(p2a._physical_m2())
    reps[1].rewrite(_time_scaled(1.3))      # replica 2: other flight times (same M0, c2)
    g3 = p1.write_gate_record(tmp, 'TFM-B P3', name='g3', exports=reps, builds=(p1.BUILD_2,))
    fs = p1.make_fs(tmp, name='fs', build=p1.BUILD_1, drop=[(10, 10)])
    g2 = p1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(p1.BUILD_1,))
    return {'tmp': tmp, 'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': p1.sha256}


def _time_scaled(f):
    """Scale replica time moments M1 by f and M2 by f^2 (mesh A eigenvalue
    moments; M0 and every c2 unchanged), so the replicas' own and pooled
    moment sets differ."""
    def fn(arr):
        for key in ('nu_fission_mom_mean', 'prompt_nu_fission_mom_mean',
                    'delayed_nu_fission_mom_mean'):
            m = arr[key].copy()
            m[1] = m[1] * f
            m[2] = m[2] * f * f
            arr[key] = m
            std = key.replace('_mean', '_std')
            s = arr[std].copy()
            s[1], s[2] = s[1] * f, s[2] * f * f
            arr[std] = s
    return fn


def exports_case(tmp, ex, edits=None):
    sha = ex['sha']
    case = {'name': 'p3_exports',
            'source': {'kind': 'exports', 'mesh': 'A',
                       'replicas': [{'id': f'r{i + 1}', 'path': str(r.root),
                                     'sha256': sha(r.npz)} for i, r in enumerate(ex['reps'])],
                       'fixed_source': {'id': 'fs', 'path': str(ex['fs'].root),
                                        'sha256': sha(ex['fs'].npz)},
                       'gate_records': [{'id': 'g2', 'path': str(ex['g2'][0]),
                                         'sha256': ex['g2'][1]},
                                        {'id': 'g3', 'path': str(ex['g3'][0]),
                                         'sha256': ex['g3'][1]}]},
            'frequency': {'unit': 'rad/s', 'min': 1.0e+1, 'max': 1.0e+5, 'n_points': 3,
                          'spacing': 'log'},
            'operator': {'grouping': 'pooled', 'kernel_policy': 'binned_moment>two_moment',
                         'absorption_kernel': 'exponential'},
            'variants': [{'id': 'pooled_shape', 'shape_source': 'pooled',
                          'kernel_policy': 'two_moment'}],
            'regions': [{'id': 'b0', 'bins': [0]}, {'id': 'front', 'bin_range': [0, 2]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                      {'id': 'src', 'kind': 'source'},
                      {'id': 'ab0', 'kind': 'absorption', 'region': 'b0'}],
            'detectors': [{'id': 'b', 'kind': 'births'},
                          {'id': 'p', 'kind': 'production', 'region': 'front'},
                          {'id': 'a', 'kind': 'absorption'}],
            'outputs': {'format': 'npz', 'dir': 'unused'}}
    for path, value in (edits or {}).items():
        _set(case, path, value)
    return write_case(Path(tmp) / 'exports.yaml', case)


def test_exports_case_runs_every_replica_with_the_binding(tmp_path, exports):
    """Exit 0 on the synthetic exports: K[replica, omega, detector, mode]
    per operator equals tfm.solve of build_operator on each pinned replica
    with the fixed-source binding (primary: binned_moment>two_moment on its
    own moments; variant: two_moment shaped by the pooled replica moments,
    which differ from its own by ~1e-4 here: replica 2's flight times are
    1.3x) to <= 1e-12; the manifest records each replica's npz
    pin, manifest sha256 and P1 checks, the replica-set check, the binding
    and gate records, k and sum M per replica (also in the npz), the
    measured fallback sensitivity, the solid-fuel applicability label and
    the replica axis; the only gate is the backward error."""
    ex = exports
    out = tmp_path / 'out'
    assert cli(exports_case(tmp_path, ex), out) == 0
    man = _manifest(out)
    assert man['verification_passed'] is True and set(man['verification']['gates']) == {
        'backward_error'}
    assert man['applicability'] == 'solid_fuel_workflow_verification'
    assert man['source_kind'] == 'exports' and man['model'] is None
    assert man['axes']['npz_K'] == ['replica', 'omega', 'detector', 'mode']
    inp = man['inputs']
    sha = ex['sha']
    assert [r['id'] for r in inp['replicas']] == ['r1', 'r2']
    for r, e in zip(inp['replicas'], ex['reps']):
        assert r['npz_sha256'] == sha(e.npz) and r['manifest_sha256'] == sha(e.manifest)
        assert r['p1_checks']['refused'] is False
    assert inp['replica_set']['refused'] is False
    assert inp['fixed_source']['npz_sha256'] == sha(ex['fs'].npz)
    assert inp['fixed_source']['binding']['refused'] is False
    assert [g['id'] for g in inp['gate_records']] == ['g2', 'g3']
    fb = man['fallback_sensitivity']
    assert isinstance(fb['k_omega_sensitivity_to_exponential'], float)
    assert fb['k_omega_sensitivity_to_exponential'] > 0                   # element (10, 10)
    z = np.load(out / 'tfm_kernel.npz')
    assert list(z['axes']) == ['replica', 'omega', 'detector', 'mode']
    assert z['K'].shape == z['K_variant_pooled_shape'].shape == (2, 3, 3, 3)
    dss = [tfm.open_artifact(e.root, pin=sha(e.npz)) for e in ex['reps']]
    gates = [tfm.load_gate_record(*ex[k]) for k in ('g2', 'g3')]
    binding = tfm.bind_fixed_source(tfm.open_artifact(ex['fs'].root), dss, gate_records=gates)
    pooled = tfm.pool_moment_sets([tfm.moment_set(ds, 'A') for ds in dss])
    modes = [tfm.ProductionScalingMode(), tfm.SourceMode(), tfm.AbsorptionMode(region=[0])]
    dets = [tfm.Detector('births'), tfm.Detector('production', region=[0, 1]),
            tfm.Detector('absorption')]
    w = noise.frequency_grid({'unit': 'rad/s', 'min': 1e1, 'max': 1e5, 'n_points': 3,
                              'spacing': 'log'})
    assert np.array_equal(z['omega'], w)
    for i, ds in enumerate(dss):
        kw = dict(grouping='pooled', kernel_policy='binned_moment>two_moment', binding=binding,
                  absorption_kernel='exponential')
        op = tfm.build_operator(ds, 'A', **kw)
        assert _rel_absmax(z['K'][i], tfm.solve(op, w, modes, dets).K) <= 1e-12
        kw2 = dict(kw, kernel_policy='two_moment')
        opp = tfm.build_operator(ds, 'A', shape_moments=pooled, **kw2)
        assert _rel_absmax(z['K_variant_pooled_shape'][i],
                           tfm.solve(opp, w, modes, dets).K) <= 1e-12
        own = tfm.solve(tfm.build_operator(ds, 'A', **kw2), w, modes, dets).K
        assert _rel_absmax(z['K_variant_pooled_shape'][i], own) > 1e-5        # pooled != own
        rep = man['replicas'][i]
        assert rep['label'] == ds.label and rep['k'] == pytest.approx(op.k, rel=1e-14, abs=0)
        assert rep['sum_M'] == pytest.approx(op.sum_M, rel=1e-14, abs=0)
        assert z['k'][i] == rep['k'] and z['sum_M'][i] == rep['sum_M']
    assert list(z['replica_labels']) == [ds.label for ds in dss]
    shares = man['kernel_policy']['primary']
    assert [s['replica'] for s in shares] == [ds.label for ds in dss]
    assert set(shares[0]['form_shares']['share']) == {'binned_moment', 'two_moment'}


def test_exports_case_without_a_binding_records_no_fallback(tmp_path, exports):
    """The same exports without source.fixed_source (and no cross binding;
    two_moment primary and variant): exit 0, no fixed-source input, and the
    fallback sensitivity is exactly the no-binding text (TASK-20261011-01
    H6, B85: REV-6d79609-02, mutant V19, the text changed); the primary uses
    two_moment alone (its share sums to 1 within rounding)."""
    d = yaml.safe_load(exports_case(tmp_path, exports, {
        ('operator', 'kernel_policy'): 'two_moment'}).read_text())
    del d['source']['fixed_source']
    out = tmp_path / 'out'
    assert cli(write_case(tmp_path / 'no_binding.yaml', d), out) == 0
    man = _manifest(out)
    assert man['verification_passed'] is True and man['source_kind'] == 'exports'
    assert man['inputs']['fixed_source'] is None
    assert 'cross_mesh_fixed_source' not in man['inputs']
    assert man['fallback_sensitivity'] == 'not applicable: no fixed-source binding'
    shares = man['kernel_policy']['primary']
    assert len(shares) == 2
    for s in shares:
        assert s['kernel_policy'] == 'two_moment' and set(s['form_shares']['share']) == {
            'two_moment'}
        assert s['form_shares']['share']['two_moment'] == pytest.approx(1.0, rel=0, abs=1e-12)


EXPORT_REFUSALS = {
    'replica_pin': 'p3_seed2/export refused .integrity.: .*differs from the pin 0{64}',
    'fixed_source_pin': 'fixed_source_check refused .integrity.*differs from the pin f{64}',
    'gate_record_pin': 'g2/manifest.json refused .gate_record_pinned.',
    'region_outside_mesh': 'region bin index out of range',
    'detector_region_outside_mesh': 'region bin index out of range'}


@pytest.mark.parametrize('what', sorted(EXPORT_REFUSALS))
def test_exports_runtime_refusals_exit_2_and_write_nothing(tmp_path, exports, what, capsys):
    """Refusals found only at run time (the loader cannot know them): an npz
    pin that does not match a replica or the fixed-source kernel, a gate
    record whose sha256 differs, a mode or detector region with a bin
    outside the 12-bin mesh A. Exit 2 and the output directory is never
    created."""
    edits = {
        'replica_pin': {('source', 'replicas', 1, 'sha256'): '0' * 64},
        'fixed_source_pin': {('source', 'fixed_source', 'sha256'): 'f' * 64},
        'gate_record_pin': {('source', 'gate_records', 0, 'sha256'): 'e' * 64},
        'region_outside_mesh': {('regions', 0, 'bins'): [0, 12]},
        'detector_region_outside_mesh': {('regions', 1, 'bin_range'): [10, 13]},
    }[what]
    case = exports_case(tmp_path, exports, edits)
    config.load_tfm_case(case)                        # a valid configuration
    out = tmp_path / 'out'
    assert cli(case, out) == 2
    err = capsys.readouterr().err
    assert 'tfm case failed' in err and re.search(EXPORT_REFUSALS[what], err), err
    assert not out.exists()


def test_exports_variant_id_primary_exits_2_and_writes_nothing(tmp_path, exports, capsys):
    """REV-a0853c3-01 on exports: a variant 'primary' (it would have doubled
    the per-replica rows and replaced the npz K) is refused at load: exit 2,
    no output directory."""
    case = exports_case(tmp_path, exports, {('variants', 0, 'id'): 'primary'})
    out = tmp_path / 'out'
    assert cli(case, out) == 2
    assert "variant id 'primary' is reserved" in capsys.readouterr().err
    assert not out.exists()


def test_exports_replica_labels_must_be_unique(tmp_path, exports, monkeypatch, capsys):
    """The per-replica rows (manifest replicas, npz k / sum_M /
    replica_labels, kernel-policy rows) are keyed by the replica label. With
    the loader's duplicate-pin check bypassed, one export listed twice (two
    ids, one path and pin, so one label) is refused for its repeated label
    before any solve: exit 2, no output directory."""
    def edit(c):
        r1 = c['source']['replicas'][0]
        c['source']['replicas'][1] = dict(r1, id='r1_again')
    _bypass_loader(monkeypatch, edit)
    calls = _spy_computation(monkeypatch)
    out = tmp_path / 'out'
    assert cli(exports_case(tmp_path, exports), out) == 2
    err = capsys.readouterr().err
    assert 'replica labels not unique' in err, err
    assert 'solve' not in calls and not out.exists()


def test_exports_default_policy_is_resolved_and_records_are_keyed_by_id(tmp_path, exports):
    """REV-a0853c3-02 / -01 on exports. Without operator.kernel_policy the
    loader resolves the default as build_operator does (kernel_policy None
    with the fixed-source binding): binned_moment>two_moment, recorded in
    the manifest's operator and in the variant that inherits it, and K
    equals tfm.solve of build_operator's own default on each replica. With
    births absolute and own (one name) and two source modes (one name), each
    replica's solve record carries mode_ids / detector_ids in case order and
    units keyed by id."""
    ex = exports
    path = exports_case(tmp_path, ex, {('variants',): [{'id': 'blind', 'grouping': 'blind'}]})
    d = config.load_yaml(path)
    del d['operator']['kernel_policy']
    d['detectors'].insert(1, {'id': 'b_own', 'kind': 'births', 'normalize': 'own'})
    d['modes'].append({'id': 'src2', 'kind': 'source'})
    path = write_case(tmp_path / 'default_policy.yaml', d)
    out = tmp_path / 'out'
    assert cli(path, out) == 0
    man = _manifest(out)
    z = np.load(out / 'tfm_kernel.npz')
    want = 'binned_moment>two_moment'
    assert man['operator']['kernel_policy'] == want
    assert [v['kernel_policy'] for v in man['variants']] == [want]
    for label in ('primary', 'blind'):
        assert {r['kernel_policy'] for r in man['kernel_policy'][label]} == {want}, label
    sha = ex['sha']
    dss = [tfm.open_artifact(e.root, pin=sha(e.npz)) for e in ex['reps']]
    gates = [tfm.load_gate_record(*ex[k]) for k in ('g2', 'g3')]
    binding = tfm.bind_fixed_source(tfm.open_artifact(ex['fs'].root), dss, gate_records=gates)
    modes = [tfm.ProductionScalingMode(), tfm.SourceMode(), tfm.AbsorptionMode(region=[0]),
             tfm.SourceMode()]
    dets = [tfm.Detector('births'), tfm.Detector('births', normalize='own'),
            tfm.Detector('production', region=[0, 1]), tfm.Detector('absorption')]
    for i, ds in enumerate(dss):
        op = tfm.build_operator(ds, 'A', grouping='pooled', binding=binding,
                                absorption_kernel='exponential')         # kernel_policy None
        assert op.kernel_policy == want
        assert _rel_absmax(z['K'][i], tfm.solve(op, z['omega'], modes, dets).K) <= 1e-12
    det_ids = ['b', 'b_own', 'p', 'a']
    mode_ids = ['nu', 'src', 'ab0', 'src2']
    assert list(z['detector_ids']) == det_ids and list(z['mode_ids']) == mode_ids
    assert list(z['detector_names'])[:2] == ['births', 'births']
    units = {x['id']: x['unit'] for x in man['axes']['detectors']}
    assert units['b'] != units['b_own']
    mode_units = {x['id']: x['unit'] for x in man['axes']['modes']}
    for label in ('primary', 'blind'):
        rows = man['operators'][label]['per_replica']
        assert len(rows) == 2
        for row in rows:
            s = row['solve']
            assert s['detector_ids'] == det_ids and s['mode_ids'] == mode_ids, label
            assert s['units']['detectors'] == units and s['units']['modes'] == mode_units
