"""TASK-20261121-03 P1c (paper-H limits): msrnoise.tfm born-group element
kernels (``born_kernels``), the jackknife kernel term with the KT-2 held-out
halves (``kernel_term``), the common support of a kernel set (``support``),
pooled eigenvalue exports (``pooled_from``, A1 item 6) and replica-chunked
``run_tfm`` (``--chunk``, ``--merge``).

Card criteria covered here (each test names its criterion):

* **L-2 identities.** ``born_kernels='resolved'`` with every born-group slice
  replaced by the type-level moments (the ``born_slices='total'`` hook)
  equals ``'independent'`` within 1e-14 of max|K| per observable (detector,
  mode), on random multi-bin systems, groupings pooled and family, forms
  exponential, two_moment and gamma, own and pooled shapes, tallied and
  derived delayed moments; grouping ``blind``: resolved = independent bit for
  bit (operator, solve, and run_tfm on exports without born-type tallies).
* **L-3 manufactured.** One bin, one family, grouping pooled (two born
  groups), exponential element kernels whose means differ by born group and
  production type: K(omega) by 2 x 2 algebra in mpmath (50 digits) from the
  double inputs, every quantity (production by type, birth fractions, G,
  Perron root, kernels, (I - K)^-1) derived here; the route within 1e-12 of
  max|K| on 0.01..1e4 rad/s, births and production detectors (measured
  below 1e-14); the same with the delayed slice derived (total - prompt) and
  with two_moment kernels (c2 per group, the closed forms of
  ``tests/test_tfm_c_p2a.py``). Power: independent kernels differ by > 1e-3.
* **Column identity (resolved, beyond the card).** The columns of born group
  h of the resolved K(s) equal those of the *independent* operator built on
  group h's slice (summed here over the group's born types; derived delayed
  slices clipped and kappa computed here), with the slice-fallback rule
  (M0 <= 0 or M1 <= 0: the type-level moments) applied here, own and pooled
  shapes; the fallback count and production share recorded.
* **born: prompt.** The binned forms act on the prompt-born group's columns
  only (column identity against an all-binned and an all-two_moment
  operator); refusals of an undeclared fixed source under resolved and of
  born prompt with grouping blind; the kernel-check operator substitutes the
  fixed-source moments into the prompt-born slice only.
* **L-4 jackknife.** n = 2 refused (library ValueError, loader ConfigError);
  on four synthetic kernels the leave-one-out jackknife equals the textbook
  standard error of the mean sqrt(sum |K_j - Kbar|^2 / (n (n - 1))) within
  1e-14 (closed form sqrt(5/12) for 1, 2, 3, 4); the run's
  ``kernel_set_loo_K`` equals library solves with the pooled kernel of the
  set without kernel j, its band uses the jackknife in quadrature; KT-2: the
  three splits of four kernels, the halves the library pools of each half,
  the statistic recomputed here (omega strictly above 100 rad/s, <= 4
  se_ker, fraction >= 0.9).
* **Support common (SD-1).** The common support is the AND of the kernels'
  supports (recomputed from the npz); a run with ``support: common`` equals,
  array for array, a run with ``support: own`` on kernels whose tallies
  outside the common support are removed.
* **L-5 chunking.** Synthetic exports case (4 replicas, kernel set with the
  jackknife, cross mesh) chunked N = 1, 2, 3, 4, 5 and merged: every npz array
  bitwise equal to the unchunked run, the manifests equal except the run
  record and ``chunks``, whatever the order of the chunk directories; V5 the
  same (N = 1, 2). Merge refusals (exit 2): a missing or repeated chunk, mixed
  N, a chunk of another case, a changed state file, altered replica indices.
  Flow and delayed-column cases refuse ``--chunk`` and ``--merge`` (owner
  2026-11-22: later, if P5 needs it).
* **L-7 pooled exports.** A pooled export of one run equals the run's export
  in every operator and run_tfm array; two pooled replicas sharing a run seed
  or a run statepoint are refused (also when their first seeds differ);
  malformed ``pooled_from`` lists are refused.
* **Readers and the new born-type moment sum check (1e-12).** Default P3
  exports declare no born-type moment fields; ``tally_set: p3bt`` exports
  declare and check them per mesh and moment order, refused above 1e-12 of
  the moment order's abs max (a 2e-12 perturbation refused, 5e-13 accepted).
  Margin table on simulated separately-accumulated tallies: the measured sums
  stay below 1e-15 of each order's abs max (margin > 1e3).
* **Loader and schema rules (exit 2).**
* **Records (opt-in, need 00runs/).** L-1 case A against the master run of
  record ``00runs/tfm_c/2026-11-05/p8a-r2/A`` (owner 2026-11-22) and L-5
  chunked case A; set ``MSRNOISE_P1C_CASE_A=1``. L-1 V5 and V9 against
  master ``ae377b7`` (git-backed, scratch export; skipped without the
  commit).

No OpenMC, no h5py. Synthetic exports and kernels are written by the P1, P5
and P7b3 test helpers into pytest's tmp_path.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import io
from pathlib import Path

import mpmath
import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.config import ConfigError
from msrnoise.tfm import operator as tfm_op
from msrnoise.tfm import readers, uncertainty, validate
from msrnoise.tfm import verification as vf
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
EPS = float(np.finfo(float).eps)
MASTER = 'ae377b7'                 # the base of paperh-limits-p1c (L-1, owner 2026-11-22)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P7B3 = _load('_tfm_c_p7b3_helpers_for_h_p1c', ROOT / 'tests' / 'test_tfm_c_p7b3.py')
P5 = P7B3.P5
P1 = P7B3.P1
P2A = _load('_tfm_c_p2a_helpers_for_h_p1c', ROOT / 'tests' / 'test_tfm_c_p2a.py')


def _dense(a):
    return a if isinstance(a, np.ndarray) else a.toarray()


def _relmax(a, b):
    """max |a - b| / max |b| (abs-max denominator)."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _per_observable(a, b):
    """max over observables (axes 1, 2) of max_omega |a - b| / max_omega |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b).max(axis=0) / np.abs(b).max(axis=0)))


# =========================================================== synthetic systems

def _mom(m0, tau, c2):
    """Moments (3, ...) of an element kernel with mean tau and c2."""
    m0 = np.asarray(m0, dtype=float)
    m1 = m0 * tau
    return np.stack([m0, m1, m1 * tau * (1.0 + c2)])


def bt_system(seed, n=4, nf=6, derived=False, c2=(0.3, 0.8, 1.0, 2.5)):
    """Random born-type arrays with every element producing (T = nf + 1 born
    types): nu (T, n, n), de (T, n, n, C), lam, and a MomentSet whose
    type-level moments are the born-type sums of born-type moments that
    differ by born type (means 1e-5 .. 1e-3 s, c2 from ``c2``). derived: no
    born-type delayed moments (the R1 layout: delayed slices derived)."""
    rng = np.random.default_rng(seed)
    t = nf + 1
    beta_f = 0.0065 * rng.dirichlet(np.ones(nf))
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = w[:, None, None] * rng.uniform(0.3, 1.0, (t, n, n))
    de = nu[..., None] * beta_f * rng.uniform(0.5, 1.5, (t, n, n, nf))
    f = 1.37 / nu.sum()
    nu, de = nu * f, de * f
    lam = np.sort(rng.uniform(0.01, 3.0, nf))

    def rand_mom(m0):
        tau = 10.0 ** rng.uniform(-5.0, -3.0, np.shape(m0))
        cc = rng.choice(np.asarray(c2, dtype=float), np.shape(m0))
        return _mom(m0, tau, cc)
    bt_p = np.stack([rand_mom(rng.uniform(0.5, 1.5, (n, n))) for _ in range(t)])
    bt_d = np.stack([np.stack([rand_mom(rng.uniform(0.5, 1.5, (n, n)) * 0.01)
                               for _ in range(nf)], axis=-1) for _ in range(t)])
    # total = prompt + delayed + a small positive rest (derived delayed slices positive)
    bt_t = bt_p + bt_d.sum(axis=-1) + np.stack([rand_mom(rng.uniform(0.5, 1.5, (n, n)) * 1e-3)
                                                for _ in range(t)])
    prompt, total = bt_p.sum(axis=0), bt_t.sum(axis=0)
    if derived:
        dd, kap = tfm.derive_delayed_moments(total, prompt)
        mom = tfm.MomentSet(prompt, dd, total, 'derived', kap)
        mom.born_type = {'prompt': bt_p, 'total': bt_t, 'delayed': None}
    else:
        mom = tfm.MomentSet(prompt, bt_d.sum(axis=0), total)
        mom.born_type = {'prompt': bt_p, 'total': bt_t, 'delayed': bt_d}
    return nu, de, lam, mom


def other_shapes(mom, seed):
    """A shape MomentSet like ``mom`` with other born-type c2 (same means)."""
    rng = np.random.default_rng(seed)
    bt = {}
    for k, v in mom.born_type.items():
        if v is None:
            bt[k] = None
            continue
        v = np.array(v, dtype=float)
        c2 = rng.uniform(0.2, 3.0, v[:, 0].shape)
        with np.errstate(divide='ignore', invalid='ignore'):
            v[:, 2] = np.where(v[:, 0] > 0, v[:, 1] ** 2 / np.where(v[:, 0] > 0, v[:, 0], 1.0)
                               * (1.0 + c2), 0.0)
        bt[k] = v
    if bt['delayed'] is None:      # derived: keep total - prompt (the delayed M2) unchanged
        old = mom.born_type
        bt['total'][:, 2] = bt['prompt'][:, 2] + (old['total'][:, 2] - old['prompt'][:, 2])
    prompt, total = bt['prompt'].sum(axis=0), bt['total'].sum(axis=0)
    if bt['delayed'] is None:
        dd, kap = tfm.derive_delayed_moments(total, prompt)
        out = tfm.MomentSet(prompt, dd, total, 'derived', kap)
    else:
        out = tfm.MomentSet(prompt, bt['delayed'].sum(axis=0), total)
    out.born_type = bt
    return out


def my_slice(mom, members):
    """Born-group slice computed here: sums over the group's born types, the
    delayed moments tallied per family or derived (clipped total - prompt,
    kappa = max_n total_n / derived_n over positive derived moments, >= 1)."""
    bt = mom.born_type
    members = list(members)
    p = sum(np.asarray(bt['prompt'][t], dtype=float) for t in members)
    tot = sum(np.asarray(bt['total'][t], dtype=float) for t in members)
    if bt.get('delayed') is not None:
        d = sum(np.asarray(bt['delayed'][t], dtype=float) for t in members)
        return {'prompt': p, 'delayed': d, 'total': tot, 'kappa': None, 'origin': 'tallied'}
    d = np.clip(tot - p, 0.0, None)
    kap = np.ones(d.shape[1:])
    for m in range(3):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.where(d[m] > 0, tot[m] / np.where(d[m] > 0, d[m], 1.0), 1.0)
        kap = np.maximum(kap, r)
    return {'prompt': p, 'delayed': d, 'total': tot, 'kappa': kap, 'origin': 'derived'}


def filled_set(mom, members):
    """The MomentSet an independent operator needs to reproduce born group
    ``members``' resolved columns: per production type the slice where its
    M0 > 0 and M1 > 0, the type-level moments elsewhere; total the type-level
    total (the type-level fallback)."""
    sl = my_slice(mom, members)

    def fill(ms, mi):
        miss = ~((ms[0] > 0) & (ms[1] > 0))
        return np.where(miss[None], mi, ms), miss
    p, miss_p = fill(sl['prompt'], mom.prompt)
    if sl['origin'] == 'tallied':
        d = np.empty_like(sl['delayed'])
        miss_d = []
        for f in range(d.shape[-1]):
            d[..., f], mf = fill(sl['delayed'][..., f], mom.delayed[..., f])
            miss_d.append(mf)
        out = tfm.MomentSet(p, d, mom.total)
        return out, miss_p, miss_d
    d, mf = fill(sl['delayed'], mom.delayed)
    ki = np.ones(mf.shape) if mom.delayed_kappa is None else mom.delayed_kappa
    kap = np.where(mf, ki, sl['kappa'])
    return tfm.MomentSet(p, d, mom.total, 'derived', kap), miss_p, [mf]


GROUPS = {'pooled': lambda c: [[0], list(range(1, c + 1))],
          'family': lambda c: [[t] for t in range(c + 1)]}


# ================================================================ L-3 (2 x 2)

MP = 50


def _mp(x):
    return mpmath.mpf(float(x))


def two_by_two_reference(nu, de, lam, T, omega, kernels=None):
    """Births and production of the source mode on the one-bin, one-family,
    two-born-group system, in mpmath: T[i][h] the mean of production type i
    (0 prompt, 1 delayed) in columns of born group h (born type h);
    ``kernels`` (optional) F[i][h](s) callables (default exponential)."""
    with mpmath.workdps(MP):
        nu_ = [_mp(nu[t, 0, 0]) for t in range(2)]
        de_ = [_mp(de[t, 0, 0, 0]) for t in range(2)]
        prod = [[max(nu_[t] - de_[t], mpmath.mpf(0)) for t in range(2)],
                [de_[t] for t in range(2)]]
        row = [prod[0][0] + prod[0][1], prod[1][0] + prod[1][1]]
        tot = row[0] + row[1]
        sg = [row[0] / tot, row[1] / tot]
        G = [[prod[i][h] / sg[h] for h in range(2)] for i in range(2)]
        a, b, c, d = G[0][0], G[0][1], G[1][0], G[1][1]
        k = (a + d) / 2 + mpmath.sqrt(((a - d) / 2) ** 2 + b * c)
        lam_ = _mp(lam[0])
        out_b, out_p = [], []
        for w in omega:
            s = mpmath.mpc(0, _mp(w))
            if kernels is None:
                F = [[1 / (1 + s * _mp(T[i][h])) for h in range(2)] for i in range(2)]
            else:
                F = [[kernels[i][h](s) for h in range(2)] for i in range(2)]
            H = lam_ / (lam_ + s)
            K = [[G[0][h] * F[0][h] / k for h in range(2)],
                 [H * G[1][h] * F[1][h] / k for h in range(2)]]
            A = mpmath.matrix([[1 - K[0][0], -K[0][1]], [-K[1][0], 1 - K[1][1]]])
            x = mpmath.lu_solve(A, mpmath.matrix([1, 0]))
            births = x[0] + x[1]
            prod_ = sum(G[i][h] * F[i][h] * x[h] for i in range(2) for h in range(2)) / k
            out_b.append(complex(births))
            out_p.append(complex(prod_))
    return np.array(out_b), np.array(out_p), float(k)


def l3_system(derived=False, form='exponential'):
    """One bin, one family (beta by born type 0.05 and 0.04), lambda 0.05/s;
    element means T[i][h] (s): prompt 4e-5 / 9e-5, delayed 6e-5 / 1.2e-4 for
    born groups 0 / 1; c2 0.5 / 2.0 (two_moment)."""
    nu = np.array([0.95, 0.07]).reshape(2, 1, 1)
    beta_t = np.array([0.05, 0.04])
    de = (nu[..., None] * beta_t[:, None, None, None]).reshape(2, 1, 1, 1)
    lam = np.array([0.05])
    T = [[4.0e-5, 9.0e-5], [6.0e-5, 1.2e-4]]
    c2 = [0.5, 2.0] if form == 'two_moment' else [1.0, 1.0]
    prod = [np.clip(nu[:, 0, 0] - de[:, 0, 0, 0], 0, None), de[:, 0, 0, 0]]
    bt_p = np.stack([_mom(np.full((1, 1), prod[0][h]), T[0][h], c2[h]) for h in range(2)])
    bt_d = np.stack([_mom(np.full((1, 1), prod[1][h]), T[1][h], c2[h])[..., None]
                     for h in range(2)])
    bt_t = bt_p + bt_d.sum(axis=-1)
    prompt, total = bt_p.sum(axis=0), bt_t.sum(axis=0)
    mom = tfm.MomentSet(prompt, bt_d.sum(axis=0), total)
    mom.born_type = {'prompt': bt_p, 'total': bt_t, 'delayed': None if derived else bt_d}
    if derived:      # the derived slice's delayed mean: (Mt1 - Mp1)/(Mt0 - Mp0) per group
        T = [[T[0][h] for h in range(2)],
             [float((bt_t[h, 1] - bt_p[h, 1])[0, 0] / (bt_t[h, 0] - bt_p[h, 0])[0, 0])
              for h in range(2)]]
    return nu, de, lam, mom, T, c2


OMEGA_L3 = np.logspace(-2.0, 4.0, 61)


@pytest.mark.parametrize('derived', [False, True], ids=['tallied', 'derived'])
def test_l3_two_born_groups_exponential_against_2x2_algebra(derived):
    """L-3: the resolved route (source mode; births and production at the
    fission instant) against the mpmath 2 x 2 solution within 1e-12 of
    max|K| on 0.01..1e4 rad/s (measured below 1e-14; the 2 x 2 reference
    differs from the independent-kernel route by more than 1e-3, so a route
    that ignores the born group fails by 9 orders); the Perron root and the
    record."""
    nu, de, lam, mom, T, _ = l3_system(derived)
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='pooled',
                                     kernel_policy='exponential', born_kernels='resolved')
    assert op.n_states == 2 and list(op.state_group) == [0, 1]
    eb, ep, k = two_by_two_reference(nu, de, lam, T, OMEGA_L3)
    assert abs(op.k / k - 1.0) <= 1e-14
    r = tfm.solve(op, OMEGA_L3)
    assert r.detectors == ['births', 'production'] and r.modes == ['source']
    for got, ref in ((r.K[:, 0, 0], eb), (r.K[:, 1, 0], ep)):
        assert np.max(np.abs(got - ref)) <= 1e-12 * np.max(np.abs(ref))
        assert np.max(np.abs(got - ref)) <= 1e-14 * np.max(np.abs(ref))   # measured margin
    assert r.backward_error.max() <= 1e-12
    # power: the independent kernels (type-level means) are another system
    ind = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='pooled',
                                      kernel_policy='exponential')
    ri = tfm.solve(ind, OMEGA_L3)
    assert _relmax(ri.K[:, 0, 0], eb) > 1e-3
    rec = op.record()
    assert rec['born_type_independence_assumption'] is None
    assert rec['born_kernels']['born_kernels'] == 'resolved'
    assert rec['born_kernels']['resolved'] is True
    assert rec['born_kernels']['definition'] == tfm.BORN_KERNELS_DEFINITION
    assert ind.record()['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
    assert 'born_kernels' not in ind.record()
    fs = rec['form_shares']
    assert fs['born_slice_fallback_share'] == 0.0
    assert fs['born_slice_fallback_elements'] == {'0': 0, '1': 0}


def test_l3_two_moment_kernels_per_born_group():
    """L-3 with two_moment kernels: c2 0.5 (gamma branch) in born group 0 and
    2.0 (balanced-means H2) in group 1, the kernel closed forms of
    tests/test_tfm_c_p2a.py; within 1e-12 of max|K| (measured below 1e-13)."""
    nu, de, lam, mom, T, c2 = l3_system(form='two_moment')
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping='pooled',
                                     kernel_policy='two_moment', born_kernels='resolved')
    bt = mom.born_type

    def kern(i, h):
        m = bt['prompt'][h] if i == 0 else bt['delayed'][h][..., 0]

        def f(s):
            v = P2A.ref_kernel(m[0], m[1], m[2], complex(s.real, s.imag), 'two_moment')
            return mpmath.mpc(complex(v.ravel()[0]))
        return f
    kernels = [[kern(i, h) for h in range(2)] for i in range(2)]
    eb, ep, _ = two_by_two_reference(nu, de, lam, T, OMEGA_L3, kernels=kernels)
    r = tfm.solve(op, OMEGA_L3)
    assert np.max(np.abs(r.K[:, 0, 0] - eb)) <= 1e-12 * np.max(np.abs(eb))
    assert np.max(np.abs(r.K[:, 1, 0] - ep)) <= 1e-12 * np.max(np.abs(ep))
    assert np.max(np.abs(r.K[:, 0, 0] - eb)) <= 1e-13 * np.max(np.abs(eb))


def test_l3_delayed_slice_is_clipped_and_kappa_is_the_slice_s():
    """Derived delayed slices (no born-type delayed tally): clip(total -
    prompt, 0) of the group's sums, kappa = max_n total_n/derived_n (>= 1) of
    the slice, not of the type level; computed here."""
    nu, de, lam, mom = bt_system(5, n=3, derived=True)
    bt = mom.born_type
    # one element whose group-1 slice has total < prompt in moment 1 (clipped there)
    for t in range(1, 7):
        bt['total'][t, 1, 0, 2] = 0.5 * bt['prompt'][t, 1, 0, 2]
    for members in ([0], list(range(1, 7)), [3]):
        got = mom.born_group(members)
        ref = my_slice(mom, members)
        assert np.array_equal(got.prompt, ref['prompt'])
        assert np.array_equal(got.total, ref['total'])
        assert np.array_equal(got.delayed, ref['delayed'])
        assert np.all(got.delayed >= 0.0)
        assert got.delayed_origin == 'derived'
        assert np.array_equal(got.delayed_kappa, ref['kappa'])
    g1 = mom.born_group(list(range(1, 7)))
    assert g1.delayed[1, 0, 2] == 0.0
    assert not np.array_equal(g1.delayed_kappa, mom.delayed_kappa)
    # tallied: per family sums, no kappa
    nu, de, lam, mt = bt_system(5, n=3)
    got = mt.born_group([1, 2])
    assert np.array_equal(got.delayed, mt.born_type['delayed'][1] + mt.born_type['delayed'][2])
    assert got.delayed_origin == 'tallied' and got.delayed_kappa is None


# ===================================================== L-2 and column identity

L2_FORMS = ['exponential', 'two_moment', 'gamma']
OMEGA_L2 = np.logspace(-2.0, 4.0, 25)


def _l2_dets_modes():
    return ([tfm.Detector('births'), tfm.Detector('production')],
            [tfm.SourceMode(), tfm.make_mode('production_scaling')])


@pytest.mark.parametrize('derived', [False, True], ids=['tallied', 'derived'])
@pytest.mark.parametrize('grouping', ['pooled', 'family'])
@pytest.mark.parametrize('form', L2_FORMS)
@pytest.mark.parametrize('pooled_shapes', [False, True], ids=['own', 'pooled'])
def test_l2_total_slices_equal_independent(derived, grouping, form, pooled_shapes):
    """L-2: resolved with born_slices='total' (every slice the type-level
    moments) equals independent within 1e-14 of max|K| per observable."""
    nu, de, lam, mom = bt_system(11, derived=derived)
    shapes = other_shapes(mom, 12) if pooled_shapes else None
    kw = dict(grouping=grouping, kernel_policy=form, shape_moments=shapes)
    ind = tfm.TFMOperator.from_arrays(nu, de, lam, mom, **kw)
    res = tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved',
                                      born_slices='total', **kw)
    dets, modes = _l2_dets_modes()
    ki = tfm.solve(ind, OMEGA_L2, modes, dets).K
    kr = tfm.solve(res, OMEGA_L2, modes, dets).K
    assert _per_observable(kr, ki) <= 1e-14
    # power: the born-group slices themselves differ from the type level here
    own = tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved', **kw)
    assert _per_observable(tfm.solve(own, OMEGA_L2, modes, dets).K, ki) > 1e-6


def _inconsistent(mom, seed=3):
    """Born-type moments whose sums are not the type-level moments (a slice
    read under blind would be seen)."""
    rng = np.random.default_rng(seed)
    out = copy.copy(mom)
    out.born_type = {k: (None if v is None else v * rng.uniform(0.5, 2.0, v.shape))
                     for k, v in mom.born_type.items()}
    return out


@pytest.mark.parametrize('form', L2_FORMS)
def test_l2_blind_resolved_is_independent_bit_for_bit(form):
    """L-2: grouping blind under resolved = independent bit for bit (K(s),
    solve and the record but the born_kernels key, which says blind), even
    with born-type moments inconsistent with the type level, and with no
    born-type moments at all; the stated assumption is recorded (a blind
    operator makes it)."""
    nu, de, lam, mom = bt_system(21)
    bad = _inconsistent(mom)
    ind = tfm.TFMOperator.from_arrays(nu, de, lam, bad, grouping='blind', kernel_policy=form)
    for m in (bad, tfm.MomentSet(mom.prompt, mom.delayed, mom.total)):
        res = tfm.TFMOperator.from_arrays(nu, de, lam, m, grouping='blind', kernel_policy=form,
                                          born_kernels='resolved')
        for s in (1e-3j, 10j, 3e3j):
            assert np.array_equal(_dense(res.K(s)), _dense(ind.K(s)))
        dets, modes = _l2_dets_modes()
        a = tfm.solve(res, OMEGA_L2, modes, dets)
        b = tfm.solve(ind, OMEGA_L2, modes, dets)
        assert np.array_equal(a.K, b.K) and np.array_equal(a.backward_error, b.backward_error)
        ra, rb = res.record(), ind.record()
        assert ra['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
        assert ra['born_kernels']['resolved'] is False
        assert 'blind' in ra['born_kernels']['definition']
        ra.pop('born_kernels')
        assert json.dumps(ra, sort_keys=True, default=str) == \
            json.dumps(rb, sort_keys=True, default=str)


def _cols(op, h):
    return np.flatnonzero(op.state_group == h)


@pytest.mark.parametrize('derived', [False, True], ids=['tallied', 'derived'])
@pytest.mark.parametrize('grouping', ['pooled', 'family'])
@pytest.mark.parametrize('form', L2_FORMS)
@pytest.mark.parametrize('pooled_shapes', [False, True], ids=['own', 'pooled'])
def test_resolved_columns_equal_independent_on_the_group_slice(derived, grouping, form,
                                                               pooled_shapes):
    """The columns of born group h of the resolved K(s) equal those of the
    independent operator on group h's slice (moments and, with pooled shapes,
    the shape moments' slice), within 1e-15 of max|K|; the Perron root is
    the independent one (born kernels change no production). The groups'
    columns differ from each other's slices (power)."""
    nu, de, lam, mom = bt_system(31, derived=derived)
    shapes = other_shapes(mom, 32) if pooled_shapes else None
    kw = dict(grouping=grouping, kernel_policy=form)
    res = tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved',
                                      shape_moments=shapes, **kw)
    ind = tfm.TFMOperator.from_arrays(nu, de, lam, mom, shape_moments=shapes, **kw)
    assert res.k == ind.k
    groups = GROUPS[grouping](6)
    for s in (2e-2j, 7.0j, 4e2j, 9e3j):
        kr = _dense(res.K(s))
        scale = np.max(np.abs(kr))
        for h, members in enumerate(groups):
            fm, _, _ = filled_set(mom, members)
            fsh = None if shapes is None else filled_set(shapes, members)[0]
            ref = tfm.TFMOperator.from_arrays(nu, de, lam, fm, shape_moments=fsh, **kw)
            assert ref.k == res.k
            c = _cols(res, h)
            assert np.max(np.abs(kr[:, c] - _dense(ref.K(s))[:, c])) <= 1e-15 * scale, (h, s)
        if s == 9e3j:
            # power: group 0's slice on group 1's columns is another operator
            fm0 = filled_set(mom, groups[0])[0]
            sh0 = None if shapes is None else filled_set(shapes, groups[0])[0]
            r0 = tfm.TFMOperator.from_arrays(nu, de, lam, fm0, shape_moments=sh0, **kw)
            c1 = _cols(res, 1)
            assert np.max(np.abs(kr[:, c1] - _dense(r0.K(s))[:, c1])) > 1e-6 * scale


def test_pooled_shapes_follow_the_pooled_slice_not_the_replica_s():
    """shape_source pooled under resolved: the c2 shapes of group h come from
    the shape moments' slice (changing the shape moments' born-type c2
    changes K; changing only their type-level c2 does not)."""
    nu, de, lam, mom = bt_system(41)
    sh = other_shapes(mom, 42)
    kw = dict(grouping='pooled', kernel_policy='two_moment', born_kernels='resolved')
    a = _dense(tfm.TFMOperator.from_arrays(nu, de, lam, mom, shape_moments=sh, **kw).K(3e3j))
    b = _dense(tfm.TFMOperator.from_arrays(nu, de, lam, mom, shape_moments=mom, **kw).K(3e3j))
    assert np.max(np.abs(a - b)) > 1e-6 * np.max(np.abs(b))
    sh2 = copy.copy(sh)
    sh2.prompt = sh.prompt.copy()
    sh2.prompt[2] = sh.prompt[2] * 1.7          # type-level c2 only
    c = _dense(tfm.TFMOperator.from_arrays(nu, de, lam, mom, shape_moments=sh2, **kw).K(3e3j))
    assert np.array_equal(a, c)


@pytest.mark.parametrize('what', ['m0_zero', 'm1_zero', 'm0_negative', 'delayed_family'])
def test_slice_fallback_takes_the_type_level_moments(what):
    """A slice element with M0 <= 0 or M1 <= 0 takes the type-level moments of
    that production type (not the total moments, not the slice); the
    fallback count per production type and its production share are
    recorded (the share recomputed here from G x0 / k)."""
    nu, de, lam, mom = bt_system(51)
    bt = mom.born_type
    grp = list(range(1, 7))                              # pooled delayed-born group
    elems = [(0, 1), (2, 3)]
    for d, b in elems:
        for t in grp:
            if what == 'm0_zero':
                bt['prompt'][t, 0, d, b] = 0.0
            elif what == 'm1_zero':
                bt['prompt'][t, 1, d, b] = 0.0
            elif what == 'm0_negative':
                bt['prompt'][t, 0, d, b] = -1e-3 if t == 1 else 0.0
            else:
                bt['delayed'][t, 0, d, b, 2] = 0.0
    kw = dict(grouping='pooled', kernel_policy='two_moment')
    res = tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved', **kw)
    fm, miss_p, miss_d = filled_set(mom, grp)
    ref = tfm.TFMOperator.from_arrays(nu, de, lam, fm, **kw)
    c = _cols(res, 1)
    for s in (5j, 4e3j):
        kr = _dense(res.K(s))
        assert np.max(np.abs(kr[:, c] - _dense(ref.K(s))[:, c])) <= 1e-15 * np.max(np.abs(kr))
    # power: the total moments (or the slice) in place of the type level differ
    wrong = tfm.MomentSet(np.where(miss_p[None], mom.total, fm.prompt), fm.delayed, mom.total)
    rw = tfm.TFMOperator.from_arrays(nu, de, lam, wrong, **kw)
    kr = _dense(res.K(4e3j))
    if what != 'delayed_family':
        assert np.max(np.abs(kr[:, c] - _dense(rw.K(4e3j))[:, c])) > 1e-6 * np.max(np.abs(kr))
    fs = res.record()['form_shares']
    want_type = '3' if what == 'delayed_family' else '0'
    counts = fs['born_slice_fallback_elements']
    assert counts[want_type] == len(elems)
    assert all(v == 0 for k, v in counts.items() if k != want_type)
    # share: production of the fallback elements (h = 1 columns, type i) at the Perron pair
    i = int(want_type)
    b = res.blocks[i]
    x0 = res.x0
    flow = b.vals * x0[b.cols] / res.k_norm
    tot = sum(float((bb.vals * x0[bb.cols]).sum()) / res.k_norm for bb in res.blocks)
    nn = res.n_bins ** 2
    mask = np.zeros(b.vals.size, dtype=bool)
    for d, bb_ in elems:
        mask |= b.elem == (1 * nn + d * res.n_bins + bb_)
    assert mask.sum() > 0
    assert fs['born_slice_fallback_share'] == pytest.approx(float(flow[mask].sum()) / tot,
                                                            rel=1e-12)


def test_resolved_refusals_and_born_type_shapes():
    """from_arrays refusals: unknown born_kernels / born_slices (ValueError);
    resolved without born-type moments, with pooled shapes lacking them, born
    types other than C + 1, wrong (dest, born) shape, non-finite values
    (TFMDataError); resolved with born_slices total needs no born-type
    moments; blind resolved needs none."""
    nu, de, lam, mom = bt_system(61, n=3)
    with pytest.raises(ValueError, match='born_kernels'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='pooled')
    with pytest.raises(ValueError, match='born_slices'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved', born_slices='x')
    plain = tfm.MomentSet(mom.prompt, mom.delayed, mom.total)
    with pytest.raises(TFMDataError, match='born-type moment'):
        tfm.TFMOperator.from_arrays(nu, de, lam, plain, born_kernels='resolved')
    with pytest.raises(TFMDataError, match='pooled'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved',
                                    shape_moments=plain)
    tfm.TFMOperator.from_arrays(nu, de, lam, plain, born_kernels='resolved', born_slices='total')
    tfm.TFMOperator.from_arrays(nu, de, lam, plain, born_kernels='resolved', grouping='blind')
    bt = mom.born_type
    for name, edit in (('types', lambda b: dict(b, prompt=b['prompt'][:-1],
                                                total=b['total'][:-1])),
                       ('types_prompt_only', lambda b: dict(b, prompt=b['prompt'][:-1])),
                       ('delayed_types', lambda b: dict(b, delayed=b['delayed'][:-1])),
                       ('bins', lambda b: dict(b, total=b['total'][:, :, :2])),
                       ('families', lambda b: dict(b, delayed=b['delayed'][..., :5])),
                       ('nan', lambda b: dict(b, total=np.where(np.arange(3)[None, None, :,
                                                                              None] == 1,
                                                                    np.nan, b['total']))),
                       ('missing_total', lambda b: dict(b, total=None))):
        m = copy.copy(mom)
        m.born_type = edit(dict(bt))
        with pytest.raises(TFMDataError, match='born_type'):
            tfm.TFMOperator.from_arrays(nu, de, lam, m, born_kernels='resolved'), name


# ============================================================== born: prompt

def fs_dict(n, rng, born=None, drop=(), support_mask=None):
    """A fixed-source kernel dict for from_arrays: 5 time bins, histogram A
    and its bin-midpoint moments; ``drop`` elements without a tally."""
    edges = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    mid = 0.5 * (edges[:-1] + edges[1:])
    w = rng.uniform(0.1, 1.0, (n, n, 5))
    a = w / w.sum(axis=2, keepdims=True) * rng.uniform(0.5, 1.5, (n, n))[..., None]
    for d, b in drop:
        a[d, b] = 0.0
    m = np.stack([a.sum(axis=2), (a * mid).sum(axis=2), (a * mid ** 2).sum(axis=2)])
    out = {'a': a, 'm': m, 'edges': edges, 'kernel': 'synthetic', 'kernel_npz_sha256': None,
           'no_kernel_share': None}
    if born is not None:
        out['born'] = born
    if support_mask is not None:
        out['support'] = 'common'
        out['support_mask'] = support_mask
    return out


def test_born_prompt_binned_forms_on_the_prompt_born_columns_only():
    """born: prompt (independent kernels): the prompt-born group's columns
    equal the all-binned operator's, the other groups' the next form's
    (two_moment); without the declaration every column is binned. The form
    per element is recorded so."""
    nu, de, lam, mom = bt_system(71)
    rng = np.random.default_rng(72)
    fs = fs_dict(4, rng, drop=[(1, 2)])
    pol = 'binned_moment>two_moment'
    for grouping in ('pooled', 'family'):
        kw = dict(grouping=grouping)
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=dict(fs, born='prompt'),
                                         kernel_policy=pol, **kw)
        allb = tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=fs, kernel_policy=pol,
                                           **kw)
        tm = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy='two_moment', **kw)
        assert op.record()['fixed_source_born'] == 'prompt'
        for s in (3j, 2e3j):
            k = _dense(op.K(s))
            scale = np.max(np.abs(k))
            c0 = _cols(op, 0)
            co = np.flatnonzero(op.state_group != 0)
            assert np.max(np.abs(k[:, c0] - _dense(allb.K(s))[:, c0])) <= 1e-15 * scale
            assert np.max(np.abs(k[:, co] - _dense(tm.K(s))[:, co])) <= 1e-15 * scale
            assert np.max(np.abs(_dense(allb.K(s))[:, co] - _dense(tm.K(s))[:, co])) > \
                1e-6 * scale
        shares = op.record()['form_shares']['share']
        assert shares.get('binned_moment', 0) > 0 and shares.get('two_moment', 0) > 0


def test_born_prompt_under_resolved_kernels():
    """Resolved born kernels with a prompt-born fixed source: group 0's
    columns equal the binned operator on group 0's slice (the fixed source
    where tallied, the slice's two_moment elsewhere); group h > 0's the
    two_moment operator on group h's slice. An undeclared fixed source is
    refused (TFMDataError); born prompt with grouping blind is refused."""
    nu, de, lam, mom = bt_system(81)
    rng = np.random.default_rng(82)
    fs = fs_dict(4, rng, drop=[(0, 3)])
    pol = 'binned_moment>two_moment'
    op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=dict(fs, born='prompt'),
                                     kernel_policy=pol, born_kernels='resolved')
    groups = GROUPS['pooled'](6)
    s = 1.5e3j
    k = _dense(op.K(s))
    for h, members in enumerate(groups):
        fm = filled_set(mom, members)[0]
        if h == 0:
            ref = tfm.TFMOperator.from_arrays(nu, de, lam, fm, fixed_source=fs, kernel_policy=pol)
        else:
            ref = tfm.TFMOperator.from_arrays(nu, de, lam, fm, kernel_policy='two_moment')
        c = _cols(op, h)
        assert np.max(np.abs(k[:, c] - _dense(ref.K(s))[:, c])) <= 1e-15 * np.max(np.abs(k))
    with pytest.raises(TFMDataError, match="born: 'prompt'"):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=fs, kernel_policy=pol,
                                    born_kernels='resolved')
    with pytest.raises(TFMDataError, match='blind'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=dict(fs, born='prompt'),
                                    kernel_policy=pol, grouping='blind')
    with pytest.raises(TFMDataError, match='born'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, fixed_source=dict(fs, born='delayed'),
                                    kernel_policy=pol)


def test_support_mask_restricts_the_binned_elements():
    """A fixed source with a support mask (support common) equals the same
    fixed source with its tallies removed outside the mask; the counts are
    recorded."""
    nu, de, lam, mom = bt_system(91)
    rng = np.random.default_rng(92)
    fs = fs_dict(4, rng)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, 0] = mask[2, 1] = mask[3, 3] = False
    pol = 'binned_moment>two_moment'
    a = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy=pol,
                                    fixed_source=dict(fs, support='common', support_mask=mask))
    cut = dict(fs, a=np.where(mask[..., None], fs['a'], 0.0))
    b = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy=pol, fixed_source=cut)
    for s in (2j, 5e3j):
        assert np.max(np.abs(_dense(a.K(s)) - _dense(b.K(s)))) <= \
            1e-15 * np.max(np.abs(_dense(b.K(s))))
    info = a.record()['fixed_source']
    assert info['n_elements_own_support'] == 16 and info['n_elements_common_support'] == 13
    full = tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy=pol, fixed_source=fs)
    assert np.max(np.abs(_dense(full.K(5e3j)) - _dense(b.K(5e3j)))) > 1e-8
    with pytest.raises(TFMDataError, match='support mask'):
        tfm.TFMOperator.from_arrays(nu, de, lam, mom, kernel_policy=pol,
                                    fixed_source=dict(fs, support_mask=np.ones((3, 3), bool)))


# ======================================================= L-4 jackknife, KT-2

def textbook_se(kj):
    """Standard error of the mean of kernels' values (n, ...) complex."""
    kj = np.asarray(kj)
    n = kj.shape[0]
    return np.sqrt((np.abs(kj - kj.mean(axis=0)) ** 2).sum(axis=0) / (n * (n - 1)))


def loo_means(kj):
    kj = np.asarray(kj)
    n = kj.shape[0]
    return np.array([np.delete(kj, j, axis=0).mean(axis=0) for j in range(n)])


def test_l4_jackknife_closed_form_and_textbook_value():
    """L-4: for the mean, the leave-one-out jackknife is the textbook se of
    the mean: 1, 2, 3, 4 give sqrt(5/12); four complex synthetic kernels
    (omega, detector, mode) within 1e-14; the wrong factors n/(n - 1),
    1/(n (n - 1)) and the plain spread of K_(-j) are far off."""
    got = uncertainty.kernel_jackknife_se(loo_means(np.array([1.0, 2.0, 3.0, 4.0])))
    assert abs(float(got) - np.sqrt(5.0 / 12.0)) <= 1e-15
    rng = np.random.default_rng(7)
    base = rng.normal(size=(9, 2, 3)) + 1j * rng.normal(size=(9, 2, 3))
    kj = base[None] * (1.0 + 0.03 * (rng.normal(size=(4, 9, 2, 3))
                                     + 1j * rng.normal(size=(4, 9, 2, 3))))
    loo = loo_means(kj)
    se = uncertainty.kernel_jackknife_se(loo)
    ref = textbook_se(kj)
    assert se.shape == (9, 2, 3)
    assert np.max(np.abs(se - ref) / ref) <= 1e-14
    d2 = (np.abs(loo - loo.mean(axis=0)) ** 2).sum(axis=0)
    for wrong in (np.sqrt(4 / 3 * d2), np.sqrt(d2 / 12), np.sqrt(d2 / 3)):
        assert np.min(np.abs(wrong - ref) / ref) > 0.3
    # n = 3 is the smallest set
    assert np.max(np.abs(uncertainty.kernel_jackknife_se(loo_means(kj[:3]))
                         - textbook_se(kj[:3])) / textbook_se(kj[:3])) <= 1e-14


def test_l4_jackknife_needs_three_kernels():
    """L-4: n = 2 (and fewer) refused by the library."""
    for n in (0, 1, 2):
        with pytest.raises(ValueError, match='at least 3'):
            uncertainty.kernel_jackknife_se(np.ones((n, 4), dtype=complex))
    with pytest.raises(ValueError):
        uncertainty.kernel_jackknife_se(np.complex128(1.0))
    assert uncertainty.JACKKNIFE_MIN_KERNELS == 3
    assert config.TFM_JACKKNIFE_MIN_KERNELS == 3


def test_half_splits_every_split_once():
    """Every split of n kernels into halves once, kernel 0 in the first half:
    n = 4 the three pairings; n = 6: C(5, 2) = 10; odd n and n < 2
    refused."""
    assert uncertainty.half_splits(4) == [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    assert uncertainty.half_splits(2) == [((0,), (1,))]
    six = uncertainty.half_splits(6)
    assert len(six) == 10
    want = set()
    for h1 in itertools.combinations(range(6), 3):
        h2 = tuple(j for j in range(6) if j not in h1)
        want.add(frozenset((h1, h2)))
    assert {frozenset(x) for x in six} == want
    for n in (0, 1, 3, 5):
        with pytest.raises(ValueError):
            uncertainty.half_splits(n)


def test_kt2_statistic_strict_threshold_equality_and_fraction():
    """KT-2: omega strictly above 100 rad/s (100.0 itself excluded); a
    difference of exactly 4 se_ker counts as within; the fraction 9/10 meets
    0.9; 8/10 does not; constants 100, 4, 0.9."""
    assert (uncertainty.KT2_OMEGA_MIN_RAD_S, uncertainty.KT2_K, uncertainty.KT2_FRACTION) == \
        (100.0, 4.0, 0.9)
    w = np.array([10.0, 100.0] + [200.0 + j for j in range(10)])
    se = np.ones((12, 1, 2))
    h2 = np.zeros((12, 1, 2), dtype=complex)
    h1 = np.zeros((12, 1, 2), dtype=complex)
    h1[:, 0, 0] = 4.0                      # exactly k se: within everywhere above
    h1[:2, 0, 0] = 1e9                     # 10 and 100 rad/s: excluded
    h1[:, 0, 1] = 4.0
    h1[2, 0, 1] = 4.0 + 1e-9               # one of ten beyond: 0.9 meets
    st = uncertainty.kt2_halves(h1, h2, se, w)
    assert st['n_points'] == 10
    assert st['fraction'][0, 0] == 1.0 and st['fraction'][0, 1] == 0.9
    assert bool(st['meets'][0, 0]) and bool(st['meets'][0, 1])
    h1[3, 0, 1] = 5.0                      # two of ten beyond: 0.8 does not
    st = uncertainty.kt2_halves(h1, h2, se, w)
    assert st['fraction'][0, 1] == 0.8 and not bool(st['meets'][0, 1])
    # 2 se instead of 4 would fail every point of observable 0
    h1b = h1.copy()
    h1b[:, 0, 0] = 3.0
    assert uncertainty.kt2_halves(h1b, h2, se, w)['fraction'][0, 0] == 1.0


# ============================================================ loader and schema

_DEL = P5._DEL
_set = P5._set
write_case = P5.write_case


def _ks_dict(tmp, n=3, **opts):
    """The P7b3 loader case (dummy pins, the loader opens no export) with a
    source-mesh kernel set of n kernels carrying ``opts`` (born, support,
    kernel_term) and the R1 cross binding."""
    d = P7B3.p7_dict(tmp)
    d['source']['fixed_source'] = P7B3._ks('ksA', n=n)
    d['source']['fixed_source'].update(opts)
    return d


def _single_dict(tmp, **opts):
    d = P5.p5_dict(tmp)
    d['source']['fixed_source'].update(opts)
    return d


def _load_case(tmp_path, d, name='case.yaml'):
    return config.load_tfm_case(write_case(tmp_path / name, d))


def _manufactured_dict():
    d = yaml.safe_load((ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml').read_text())
    for key in ('material', 'geometry'):
        d['source'][key] = str((ROOT / 'configs' / 'tfm' / d['source'][key]).resolve())
    return d


def _resolved_ops(d, where):
    if where == 'operator':
        d['operator']['born_kernels'] = 'resolved'
    elif where == 'variant':
        d['variants'][0]['born_kernels'] = 'resolved'
    else:
        d['reporting']['cross_mesh'].setdefault('operator', {})['born_kernels'] = 'resolved'


LOADER_REFUSALS = [
    ('manufactured_born_kernels', lambda t: (lambda d: (d['operator'].update(
        born_kernels='independent'), d)[1])(_manufactured_dict()), 'exports sources only'),
    ('manufactured_variant_resolved', lambda t: (lambda d: (d['variants'][0].update(
        born_kernels='resolved'), d)[1])(_manufactured_dict()), 'exports sources only'),
    ('resolved_undeclared_single', lambda t: (lambda d: (_resolved_ops(d, 'operator'), d)[1])(
        _single_dict(t)), 'does not declare born: prompt'),
    ('resolved_undeclared_set', lambda t: (lambda d: (_resolved_ops(d, 'operator'), d)[1])(
        _ks_dict(t)), 'does not declare born: prompt'),
    ('resolved_variant_undeclared', lambda t: (lambda d: (_resolved_ops(d, 'variant'), d)[1])(
        _single_dict(t)), 'variant tm: born_kernels resolved'),
    ('resolved_cross_undeclared', lambda t: (lambda d: (_resolved_ops(d, 'cross'), d)[1])(
        _ks_dict(t, born='prompt')), 'reporting.cross_mesh.operator'),
    ('born_prompt_blind_primary', lambda t: (lambda d: (d['operator'].update(grouping='blind'),
                                                         d)[1])(_single_dict(t, born='prompt')),
     'grouping blind'),
    ('born_prompt_blind_variant', lambda t: (lambda d: (d['variants'].append(
        {'id': 'bl', 'grouping': 'blind'}), d)[1])(_ks_dict(t, born='prompt')), 'variant bl'),
    ('jackknife_two_kernels', lambda t: _ks_dict(t, n=2, kernel_term='jackknife'),
     'at least 3 kernels'),
    ('kernel_term_on_cross', lambda t: (lambda d: (d['reporting']['cross_mesh']['fixed_source']
                                                   .update(kernel_term='spread'), d)[1])(
        _ks_dict(t)), 'source.fixed_source only'),
    ('schema_born_delayed', lambda t: _single_dict(t, born='delayed'), 'born'),
    ('schema_support_single', lambda t: _single_dict(t, support='common'), 'support'),
    ('schema_kernel_term_single', lambda t: _single_dict(t, kernel_term='jackknife'),
     'kernel_term'),
    ('schema_support_value', lambda t: _ks_dict(t, support='union'), 'support'),
    ('schema_kernel_term_value', lambda t: _ks_dict(t, kernel_term='bootstrap'), 'kernel_term'),
    ('schema_born_kernels_value', lambda t: (lambda d: (d['operator'].update(
        born_kernels='pooled'), d)[1])(_single_dict(t, born='prompt')), 'born_kernels'),
    ('schema_born_kernels_variant_value', lambda t: (lambda d: (d['variants'][0].update(
        born_kernels=True), d)[1])(_single_dict(t)), 'born_kernels'),
]


@pytest.mark.parametrize('cid,make,match', LOADER_REFUSALS, ids=[c[0] for c in LOADER_REFUSALS])
def test_loader_refusals(tmp_path, cid, make, match):
    """Every P1c rule the schema cannot state, and the schema's own enums,
    is a ConfigError naming the key."""
    with pytest.raises(ConfigError, match=match):
        _load_case(tmp_path, make(tmp_path))


def test_loader_accepts_the_declared_forms(tmp_path):
    """Accepted: resolved with born: prompt (single and set, primary, variant
    and cross mesh); born prompt under independent; jackknife with 3 kernels;
    support common and own; a resolved operator whose fixed source sits on
    another mesh (no binding on its mesh); blind resolved without a born
    declaration (blind reads no born-type tallies); the options reach the
    resolved fixed-source block as given."""
    d = _single_dict(tmp_path, born='prompt')
    _resolved_ops(d, 'operator')
    _resolved_ops(d, 'variant')
    c = _load_case(tmp_path, d, 'a.yaml')
    assert c['operator']['born_kernels'] == 'resolved'
    assert c['source']['fixed_source']['born'] == 'prompt'
    d = _ks_dict(tmp_path, n=3, born='prompt', support='common', kernel_term='jackknife')
    d['reporting']['cross_mesh']['fixed_source']['born'] = 'prompt'
    _resolved_ops(d, 'operator')
    _resolved_ops(d, 'cross')
    c = _load_case(tmp_path, d, 'b.yaml')
    fs = c['source']['fixed_source']
    assert (fs['born'], fs['support'], fs['kernel_term']) == ('prompt', 'common', 'jackknife')
    assert c['reporting']['cross_mesh']['fixed_source']['born'] == 'prompt'
    rc = c['resolved_config']['source']['fixed_source']
    assert (rc['born'], rc['support'], rc['kernel_term']) == ('prompt', 'common', 'jackknife')
    _load_case(tmp_path, _ks_dict(tmp_path, n=3, support='own', kernel_term='spread'), 'c.yaml')
    _load_case(tmp_path, _single_dict(tmp_path, born='prompt'), 'd.yaml')
    d = _single_dict(tmp_path)
    d['source']['fixed_source']['mesh'] = 'R1'
    del d['verification']['identity']['kernel_check']
    d['operator'] = {'grouping': 'pooled', 'kernel_policy': 'two_moment',
                     'shape_source': 'pooled', 'born_kernels': 'resolved'}
    d['variants'] = [{'id': 'tm', 'kernel_policy': 'two_moment'}]
    d['reporting']['systematics'] = [{'id': 'shape', 'variants': ['tm'],
                                      'reference': 'primary'}]
    d['reporting']['cross_mesh']['fixed_source'] = dict(d['source'].pop('fixed_source'),
                                                        born='prompt')
    d['reporting']['cross_mesh']['fixed_source'].pop('mesh')
    _load_case(tmp_path, d, 'e.yaml')
    d = _single_dict(tmp_path)
    d['operator']['grouping'] = 'blind'
    d['operator']['born_kernels'] = 'resolved'
    _load_case(tmp_path, d, 'f.yaml')


def _hash_pair(tmp_path, d, name):
    c = _load_case(tmp_path, d, name)
    return c['physics_sha256'], c['sha256']


def test_physics_hash_of_the_new_keys(tmp_path):
    """physics_sha256: born_kernels independent hashes as no key (case sha256
    differs: the file differs); resolved changes physics; born prompt and
    support common change physics, support own hashes as no key;
    kernel_term (the band, reporting) leaves physics unchanged and changes
    the case sha256."""
    base = _single_dict(tmp_path)
    ph0, sh0 = _hash_pair(tmp_path, base, 'base.yaml')
    d = copy.deepcopy(base)
    d['operator']['born_kernels'] = 'independent'
    ph, sh = _hash_pair(tmp_path, d, 'ind.yaml')
    assert ph == ph0 and sh != sh0
    d = copy.deepcopy(base)
    d['variants'][0]['born_kernels'] = 'independent'
    assert _hash_pair(tmp_path, d, 'ind_v.yaml')[0] == ph0
    d = copy.deepcopy(base)
    d['source']['fixed_source']['born'] = 'prompt'
    php = _hash_pair(tmp_path, d, 'prompt.yaml')[0]
    assert php != ph0
    d['operator']['born_kernels'] = 'resolved'
    assert _hash_pair(tmp_path, d, 'res.yaml')[0] not in (ph0, php)
    ks = _ks_dict(tmp_path, n=3)
    pk0, sk0 = _hash_pair(tmp_path, ks, 'ks.yaml')
    seen_sha = {sk0}
    for name, opts, same in (('own', {'support': 'own'}, True),
                             ('common', {'support': 'common'}, False),
                             ('spread', {'kernel_term': 'spread'}, True),
                             ('jk', {'kernel_term': 'jackknife'}, True)):
        d = copy.deepcopy(ks)
        d['source']['fixed_source'].update(opts)
        ph, sh = _hash_pair(tmp_path, d, f'ks_{name}.yaml')
        assert (ph == pk0) is same, name
        assert sh not in seen_sha, name
        seen_sha.add(sh)


def test_loader_refusal_exits_2_and_writes_nothing(tmp_path, capsys):
    """A P1c loader refusal is exit 2 with nothing written."""
    case = write_case(tmp_path / 'bad.yaml', _ks_dict(tmp_path, n=2, kernel_term='jackknife'))
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    assert not out.exists() or not any(out.iterdir())


# ================================================== synthetic p3bt exports

BT_TAU_BY_TYPE = np.array([1.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])   # mean time factor by born type
BT_STEMS = {'': ('bt_nu_fission_mom', 'bt_prompt_nu_fission_mom', 'bt_delayed_nu_fission_mom'),
            'r1_': ('bt_nu_fission_mom', 'bt_prompt_nu_fission_mom')}


def add_bt_moments(export, scale=1.0, c2=0.6):
    """Turn a synthetic TFM-B P3 export into a ``p3bt`` one (P1a layout): the
    born-type moment tallies (born type, moment, dest, born[, family]) on A
    and R1 (R1 without the delayed one), M0 the export's born-type production
    (bt_nu, bt_prompt, bt_delayed), mean time TM x scale x the born-type
    factor (x 0.9 prompt, x 1.1 delayed), c2 ``c2``; the type-level moment
    arrays replaced by their born-type sums (numpy sum over axis 0); the
    manifest's tally_set, orientation axes and mapping check extended."""
    def fn(arr):
        for p, stems in BT_STEMS.items():
            nu = arr[f'{p}bt_nu_fission_mean']
            pr = arr[f'{p}bt_prompt_nu_fission_mean']
            de = arr[f'{p}bt_delayed_nu_fission_mean']
            tau = P1.TM * scale * BT_TAU_BY_TYPE
            tot = np.stack([_mom(nu[t], tau[t], c2) for t in range(7)])
            prm = np.stack([_mom(pr[t], 0.9 * tau[t], c2) for t in range(7)])
            arrs = {'bt_nu_fission_mom': (tot, 'nu_fission_mom'),
                    'bt_prompt_nu_fission_mom': (prm, 'prompt_nu_fission_mom')}
            if 'bt_delayed_nu_fission_mom' in stems:
                dl = np.stack([np.stack([_mom(de[t][..., f], 1.1 * tau[t], c2)
                                         for f in range(de.shape[-1])], axis=-1)
                               for t in range(7)])
                arrs['bt_delayed_nu_fission_mom'] = (dl, 'delayed_nu_fission_mom')
            for stem, (a, ref) in arrs.items():
                arr[f'{p}{stem}_mean'] = a
                arr[f'{p}{stem}_std'] = P1.std_of(a)
                arr[f'{p}{ref}_mean'] = a.sum(axis=0)
                arr[f'{p}{ref}_std'] = P1.std_of(a.sum(axis=0))
    export.rewrite(fn)

    def man(m):
        m['tally_set'] = 'p3bt'
        ax = m['orientation']['axes']
        for p, stems in BT_STEMS.items():
            for stem in stems:
                ax[p + stem] = list(readers.BT_MOMENT_DIMS[stem])
        mc = m['statepoint_mapping_check']['max_abs_diff']
        for k in export.arrays:
            if any(k.startswith(p + s + '_') for p, ss in BT_STEMS.items() for s in ss):
                mc[k] = 0.0
    export.edit(man)
    return export


def strip_bt_moments(src, dst_root):
    """A copy of a p3bt export without the born-type moment tallies (a P3
    export with the same type-level arrays, byte for byte)."""
    run = Path(src.root).parent
    new_run = Path(dst_root) / run.name
    shutil.copytree(run, new_run)
    exp = new_run / Path(src.root).name
    arr = P1.load_npz(exp / src.npz.name)
    for k in list(arr):
        if any(k.startswith(p + s + '_') for p, ss in BT_STEMS.items() for s in ss):
            del arr[k]
    P1.save_npz(exp / src.npz.name, arr)
    m = P1.read_json(exp / 'manifest.json')
    m.pop('tally_set')
    for p, stems in BT_STEMS.items():
        for stem in stems:
            m['orientation']['axes'].pop(p + stem)
    mc = m['statepoint_mapping_check']['max_abs_diff']
    for k in list(mc):
        if any(k.startswith(p + s + '_') for p, ss in BT_STEMS.items() for s in ss):
            del mc[k]
    for key in ('run_info', 'spec'):          # the linked files moved with the copy
        m[key]['path'] = str(new_run / Path(m[key]['path']).name)
    m['artifacts_sha256'][src.npz.name] = P1.sha256(exp / src.npz.name)
    P1.write_json(exp / 'manifest.json', m)
    return P1.Export(exp, exp / 'manifest.json', 'p3', arr, src.npz.name)


def _replicas(tmp, bt=True):
    heavy = dict(P1.MESHES, A=dict(P1.MESHES['A'], u={**P1.MESHES['A']['u'], 10: 0.35}))
    reps = [P1.make(tmp, 'p3', seed=s, build=P1.BUILD_2, meshes=heavy if s == 4 else None)
            for s in range(1, 5)]
    for r, f in zip(reps, P5.TIME_SCALES):
        r.rewrite(P1._physical_m2())
        if f != 1.0:
            r.rewrite(P5._time_scaled(f))
        if bt:
            add_bt_moments(r, scale=f)
    return reps


@pytest.fixture(scope='module')
def hx(tmp_path_factory):
    """Four p3bt replicas (P5 synthetic models, build 2, time scales 1.0-1.3,
    replica 4 heavier in mesh-A bin 10, born-type mean times differing by
    born type), the same four without the born-type moment tallies
    ('plain', byte-equal type-level arrays), their gates_v2 records, the P2
    fixed-source kernel with its record, and the CE kernels of P7b3 (a1-a4
    on A, r1, r2 on R1)."""
    tmp = tmp_path_factory.mktemp('hx')
    reps = _replicas(tmp / 'bt')
    plain = [strip_bt_moments(r, tmp / 'plain') for r in reps]
    g3 = P5.gate_record_with(tmp, 'g3', reps, P5.tool_analysis(reps))
    g3p = P5.gate_record_with(tmp, 'g3p', plain, P5.tool_analysis(plain))
    fs = P1.make_fs(tmp, name='fs', build=P1.BUILD_1, drop=[(10, 10)])
    g2 = P1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(P1.BUILD_1,))
    ce = {'a1': P7B3.make_ce(tmp, key='A', seed=701),
          'a2': P7B3.make_ce(tmp, key='A', seed=702, wiggle=0.3, drop=[(10, 10)]),
          'a3': P7B3.make_ce(tmp, key='A', seed=703, wiggle=-0.2, phase=1.1),
          'a4': P7B3.make_ce(tmp, key='A', seed=704, wiggle=-0.1, phase=0.3, drop=[(10, 10)]),
          'r1': P7B3.make_ce(tmp, key='R1', seed=701),
          'r2': P7B3.make_ce(tmp, key='R1', seed=702, wiggle=0.3, phase=0.5)}
    common = {'tmp': tmp, 'fs': fs, 'g2': g2, 'sha': P1.sha256, 'ce': ce, 'runs': {}}
    return {'bt': dict(common, reps=reps, g3=g3), 'plain': dict(common, reps=plain, g3=g3p)}


@pytest.fixture(scope='module')
def hopen(hx):
    def opened(which):
        ex = hx[which]
        return {'reps': [tfm.open_artifact(r.root) for r in ex['reps']],
                'ce': {k: P7B3._open(v) for k, v in ex['ce'].items()},
                'gates': [validate.load_gate_record(*ex['g2']),
                          validate.load_gate_record(*ex['g3'])]}
    return {'bt': opened('bt'), 'plain': opened('plain')}


A4 = ('a1', 'a2', 'a3', 'a4')


def h_case(ex, tmp, name, *, kset=A4, opts=None, cross=False, identity=False, edits=None,
           fixed_source='set'):
    """The P5 synthetic mesh-A case: source.fixed_source the CE set ``kset``
    with ``opts`` (or none: kernel policy two_moment), variants tm and fam
    only, the R1 cross mesh with the CE set {r1, r2} when ``cross``."""
    e = {('variants',): [{'id': 'tm', 'kernel_policy': 'two_moment'},
                         {'id': 'fam', 'grouping': 'family'}],
         ('reporting', 'systematics'): [{'id': 'shape', 'variants': ['tm']}]}
    if fixed_source == 'set':
        blk = {'id': 'ksA', 'replicas': [P7B3._pin(ex, k) for k in kset]}
        blk.update(opts or {})
        e[('source', 'fixed_source')] = blk
    elif fixed_source is None:
        e[('source', 'fixed_source')] = _DEL
        e[('operator', 'kernel_policy')] = 'two_moment'
    if cross:
        e[('reporting', 'cross_mesh', 'operator')] = {'shape_source': 'pooled'}
        e[('reporting', 'cross_mesh', 'fixed_source')] = {
            'id': 'ksR1', 'replicas': [P7B3._pin(ex, k) for k in ('r1', 'r2')]}
    else:
        e[('reporting', 'cross_mesh')] = _DEL
        e[('reporting', 'claim_rule')] = _DEL
    if identity:      # the born-type mean times move Lambda off the synthetic P3 rows
        e[('verification', 'identity', 'lambda_conventions', 'rtol')] = 0.5
    e.update(edits or {})
    return P5.p5x_case(ex, tmp, name=name, edits=e, identity=identity)


def _runh(case, out, extra=()):
    rc = run_tfm.main([str(case), '--output-dir', str(out), *extra])
    man = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() \
        else None
    z = dict(np.load(out / 'tfm_kernel.npz')) if (out / 'tfm_kernel.npz').exists() else None
    return rc, man, z


def cached(ex, key, make):
    if key not in ex['runs']:
        tmp = ex['tmp'] / f'run_{key}'
        tmp.mkdir()
        case = make(tmp)
        ex['runs'][key] = _runh(case, tmp / 'out') + (case,)
    return ex['runs'][key]


RES = {('operator', 'born_kernels'): 'resolved'}
JK = {'born': 'prompt', 'kernel_term': 'jackknife'}
VOLATILE = ('timestamp_utc', 'wall_time_s', 'peak_rss_bytes', 'repo', 'artifacts_sha256',
            'chunks', 'platform', 'output_dir')


def run_res(hx):
    """Resolved primary (born prompt), the A set {a1..a4} with the jackknife,
    the R1 cross set, every identity block: exit 0."""
    return cached(hx['bt'], 'res', lambda t: h_case(hx['bt'], t, 'res', opts=JK, edits=RES,
                                                     identity=True, cross=True))


def _bind_set(op_, keys, *, born=None, support=None, share_refusal=True, mesh='A'):
    b = validate.bind_fixed_source_set([op_['ce'][k] for k in keys], op_['reps'],
                                       gate_records=op_['gates'], mesh=mesh,
                                       ids=[f'k{k}' for k in keys], share_refusal=share_refusal)
    if born is not None or support is not None:
        b.set_options(born=born, support_mask=support)
    return b


def _lib(op_, case, z, binding, oc=None, **kw):
    """K (replica, omega, det, mode) of the primary configuration with
    ``binding`` (library calls)."""
    oc = case['operator'] if oc is None else oc
    modes, dets = P7B3._modes_dets(case, list(z['mode_ids']), list(z['detector_ids']))
    bk = {} if oc.get('born_kernels', 'independent') == 'independent' else \
        {'born_kernels': oc['born_kernels']}
    rk = tfm.replica_kernels(op_['reps'], 'A', z['omega'], modes, dets, grouping=oc['grouping'],
                             normalization=oc['normalization'], kernel_policy=oc['kernel_policy'],
                             delayed_kernel=oc['delayed_kernel'], binding=binding,
                             shape_source=oc['shape_source'],
                             absorption_kernel=oc['absorption_kernel'], pooled_estimate=False,
                             loo=False, **bk, **kw)
    return np.asarray(rk.K)


def jackknife_se_here(loo_k):
    """se_ker = sqrt((n - 1)/n sum_j |Lbar_j - mean Lbar|^2), Lbar_j the replica
    mean of K_(-j) (loo_k: pool, replica, omega, det, mode)."""
    lb = np.asarray(loo_k).mean(axis=1)
    n = lb.shape[0]
    return np.sqrt((n - 1) / n * (np.abs(lb - lb.mean(axis=0)) ** 2).sum(axis=0))


HALVES4 = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def test_resolved_run_records_and_primary_equals_the_library(hx, hopen):
    """A resolved run (born prompt kernel set): exit 0; the primary K equals
    the library replica operators with the pooled prompt-born kernel and
    resolved born kernels; the variants keep the case's born_kernels; the
    manifest says the stated assumption is not made, names the definition,
    and records the binding's born and kernel_term; the resolved K differs
    from the independent one (power)."""
    rc, man, z, case_path = run_res(hx)
    assert rc == 0, man['verification']
    case = config.load_tfm_case(case_path)
    op_ = hopen['bt']
    b = _bind_set(op_, A4, born='prompt')
    lib = _lib(op_, case, z, b)
    assert _relmax(z['K'], lib) <= 1e-14
    tm = dict(case['operator'], kernel_policy='two_moment')
    assert _relmax(z['K_variant_tm'], _lib(op_, case, z, None, oc=tm)) <= 1e-14
    ind = dict(case['operator'], born_kernels='independent')
    # delayed-born births come from precursor decay (H_f -> lambda_f/s): their kernels move K
    # by ~1e-6 here, 8 orders above the tolerance
    assert _relmax(z['K'], _lib(op_, case, z, b, oc=ind)) > 1e-7
    assert man['born_type_independence_assumption'] is None
    assert man['born_kernels'] == {'primary': 'resolved',
                                   'definition': tfm.BORN_KERNELS_DEFINITION}
    fsr = man['inputs']['fixed_source']
    assert fsr['born'] == 'prompt' and fsr['kernel_term'] == 'jackknife'
    assert set(fsr['jackknife_pools']) == {f'without_ka{j}' for j in range(1, 5)} | {
        'half_ka1+ka2', 'half_ka3+ka4', 'half_ka1+ka3', 'half_ka2+ka4', 'half_ka1+ka4',
        'half_ka2+ka3'}
    assert fsr['jackknife_splits'] == [['half_ka1+ka2', 'half_ka3+ka4'],
                                       ['half_ka1+ka3', 'half_ka2+ka4'],
                                       ['half_ka1+ka4', 'half_ka2+ka3']]
    assert fsr['jackknife_pools']['half_ka2+ka4']['no_kernel_share_max'] > 0   # not refused


def test_l4_jackknife_pools_band_and_kt2_from_the_run(hx, hopen):
    """L-4 in a run: kernel_set_loo_K[j] is the library primary with the
    pooled kernel of the set without kernel j (not kernel j alone);
    se_ker the jackknife over their replica means (recomputed here); the band
    k_stat sqrt(se_rep^2 + se_ker^2) + the systematic term; kernel_set_half_K
    the library primary with the pooled kernel of each half; kt2_fraction
    recomputed here for the three splits."""
    rc, man, z, case_path = run_res(hx)
    case = config.load_tfm_case(case_path)
    op_ = hopen['bt']
    ids = [f'ka{j}' for j in range(1, 5)]
    assert list(z['kernel_set_loo_ids']) == [f'without_{k}' for k in ids]
    for j in range(4):
        pool = _bind_set(op_, [k for i, k in enumerate(A4) if i != j], born='prompt',
                         share_refusal=False)
        assert _relmax(z['kernel_set_loo_K'][j], _lib(op_, case, z, pool)) <= 1e-14, j
        assert _relmax(z['kernel_set_loo_K'][j], z['kernel_set_K'][j]) > 1e-8   # not solo
    se_ker = jackknife_se_here(z['kernel_set_loo_K'])
    assert np.all(se_ker > 0)
    assert np.max(np.abs(z['stats_band_se_ker'] - se_ker) / se_ker) <= 1e-14
    assert np.array_equal(z['kernel_set_loo_K_mean'], z['kernel_set_loo_K'].mean(axis=1))
    spread = P7B3.kernel_set_se(z['kernel_set_K'].mean(axis=1))
    assert np.max(np.abs(spread - se_ker) / se_ker) > 1e-6         # another term
    K = z['K']
    R = K.shape[0]
    se_rep = np.sqrt((np.abs(K - K.mean(axis=0)) ** 2).sum(axis=0) / (R - 1)) / np.sqrt(R)
    assert np.allclose(z['stats_K_se'], se_rep, rtol=1e-12, atol=0)
    stat = 2.0 * np.sqrt(se_rep ** 2 + se_ker ** 2)
    on = z['omega'] > 100.0
    sys_ = np.where(on[:, None, None], np.abs(z['stats_K_pooled'] - z['stats_K_mean']), 0.0)
    assert np.max(np.abs(z['stats_band_stat_half_width'] - stat) / stat) <= 1e-13
    assert np.max(np.abs(z['stats_band_half_width'] - (stat + sys_)) / (stat + sys_)) <= 1e-13
    linear = 2.0 * (se_rep + se_ker) + sys_
    assert np.max(np.abs(linear - stat - sys_) / (stat + sys_)) > 1e-3
    # halves and KT-2
    hid = list(z['kernel_set_half_ids'])
    assert hid == ['half_ka1+ka2', 'half_ka3+ka4', 'half_ka1+ka3', 'half_ka2+ka4',
                   'half_ka1+ka4', 'half_ka2+ka3']
    for p, name in enumerate(hid):
        keys = ['a' + x[2:] for x in name[5:].split('+')]
        pool = _bind_set(op_, keys, born='prompt', share_refusal=False)
        assert _relmax(z['kernel_set_half_K'][p], _lib(op_, case, z, pool)) <= 1e-14, name
    assert np.array_equal(z['kt2_splits'], np.array(
        [['half_ka1+ka2', 'half_ka3+ka4'], ['half_ka1+ka3', 'half_ka2+ka4'],
         ['half_ka1+ka4', 'half_ka2+ka3']]))
    hbar = z['kernel_set_half_K'].mean(axis=1)
    w = z['omega']
    frac = []
    for h1, h2 in z['kt2_splits']:
        d = np.abs(hbar[hid.index(h1)] - hbar[hid.index(h2)])
        frac.append((d[w > 100.0] <= 4.0 * se_ker[w > 100.0]).mean(axis=0))
    frac = np.array(frac)
    assert np.array_equal(z['kt2_fraction'], frac)
    assert np.array_equal(z['kernel_set_half_K_mean'], hbar)       # the half pools' means
    assert np.array_equal(z['kt2_meets'], frac >= 0.9)
    kt = man['reporting']['kernel_set']['kt2_halves']
    assert [s_['halves'] for s_ in kt['splits']] == [list(x) for x in z['kt2_splits']]
    on = w > 100.0
    for row, (h1, h2) in zip(kt['splits'], z['kt2_splits']):
        ratio = (np.abs(hbar[hid.index(h1)] - hbar[hid.index(h2)]) / se_ker)[on].max(axis=0)
        for j, d in enumerate(z['detector_ids']):
            for i, m in enumerate(z['mode_ids']):
                assert row['max_ratio_above_per_observable'][f'{d}/{m}'] == pytest.approx(
                    float(ratio[j, i]), rel=1e-12)
    assert kt['used_by'].startswith('reported only')
    assert man['reporting']['kernel_set']['jackknife']['loo_ids'] == list(
        z['kernel_set_loo_ids'])


def test_kernel_check_under_born_prompt_substitutes_the_prompt_born_slice_only(hx, hopen):
    """The kernel-check operator with a prompt-born fixed source: group 0's
    columns are two_moment on group 0's slice with the pooled kernel's
    moments on its tallied elements; group 1's are two_moment on group 1's
    own slice (resolved), or on the type-level moments (independent kernels
    with born prompt: there group 0 takes the type-level moments with the
    substitution). The run's kernel_check_K equals the library solve."""
    op_ = hopen['bt']
    b = _bind_set(op_, A4, born='prompt')
    ds = op_['reps'][1]
    pk = b.kernel
    fa = np.asarray(pk.load('nu_fission_time', 'A'), dtype=float)
    fm = np.asarray(pk.load('nu_fission_mom', 'A'), dtype=float)
    ok = (fa.sum(axis=2) > 0) & (fm[0] > 0) & (fm[1] > 0)
    assert 0 < ok.sum() < ok.size
    inp = tfm.operator_inputs(ds, 'A', binding=b, born_kernels='resolved')
    mom = inp['moments']
    for bk in ('resolved', 'independent'):
        op, rec = vf.kernel_check_operator(ds, 'A', b, born_kernels=bk)
        assert rec['n_fixed_source_elements'] == int(ok.sum())
        for h, members in enumerate(GROUPS['pooled'](6)):
            if bk == 'resolved':
                base, _, _ = filled_set(mom, members)
            else:
                base = tfm.MomentSet(mom.prompt, mom.delayed, mom.total)
            if h == 0:
                base = tfm.MomentSet(np.where(ok[None], fm, base.prompt),
                                     np.where(ok[None, :, :, None], fm[..., None], base.delayed),
                                     mom.total)
            ref = tfm.TFMOperator.from_arrays(
                **{k: inp[k] for k in tfm_op.DATA_INPUTS
                   if k not in ('moments', 'fixed_source')},
                moments=base, fixed_source=None, kernel_policy='two_moment')
            c = _cols(op, h)
            for s in (4.0j, 3e3j):
                k = _dense(op.K(s))
                assert np.max(np.abs(k[:, c] - _dense(ref.K(s))[:, c])) <= \
                    1e-15 * np.max(np.abs(k)), (bk, h)
    # the run's kernel check: the library solve per replica with the primary's shapes
    rc, man, z, case_path = run_res(hx)
    case = config.load_tfm_case(case_path)
    oc = case['operator']
    modes, dets = P7B3._modes_dets(case, list(z['mode_ids']), list(z['detector_ids']))
    shapes = {}

    def grab(kind, label, op, resp, ds_):
        if kind == 'replica':
            shapes[label] = op.shape_moments
    tfm.replica_kernels(op_['reps'], 'A', z['omega'], modes, dets, grouping=oc['grouping'],
                        kernel_policy=oc['kernel_policy'], binding=b,
                        shape_source=oc['shape_source'], pooled_estimate=False, loo=False,
                        born_kernels='resolved', on_operator=grab)
    for r, ds_ in enumerate(op_['reps']):
        op, _ = vf.kernel_check_operator(ds_, 'A', b, grouping=oc['grouping'],
                                         shape_moments=shapes[ds_.label],
                                         born_kernels='resolved')
        kc = tfm.solve(op, z['omega'], modes, dets).K
        assert _relmax(z['kernel_check_K'][r], kc) <= 1e-14, r


def run_spread(hx, which='bt', key=None, opts=None):
    key = key or f'spread_{which}'
    return cached(hx[which], key, lambda t: h_case(hx[which], t, key, opts=opts))


def _npz_diff(a, b, skip=('case_sha256', 'physics_sha256', 'source_sha256')):
    """Keys whose arrays differ (bytes, dtype, shape) or exist in one only."""
    out = sorted(set(a) ^ set(b))
    for k in set(a) & set(b):
        if k in skip:
            continue
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            out.append(k)
    return sorted(out)


def test_default_paths_ignore_the_born_type_moment_tallies(hx):
    """Independent kernels on p3bt exports equal the same case on the exports
    without the born-type moment tallies, array for array (item 1: the new
    arrays change nothing unless resolved); the record states the assumption
    and carries no born_kernels key; kernel_term spread given explicitly
    equals the default; no jackknife arrays."""
    a = run_spread(hx, 'bt')
    b = run_spread(hx, 'plain')
    c = run_spread(hx, 'bt', key='spread_explicit', opts={'kernel_term': 'spread',
                                                         'support': 'own'})
    for rc, man, z, _ in (a, b, c):
        assert rc == 0
        assert man['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
        assert 'born_kernels' not in man
        assert not any(k.startswith(('kernel_set_loo', 'kernel_set_half', 'kt2'))
                       for k in z)
    assert _npz_diff(a[2], b[2]) == []
    assert _npz_diff(a[2], c[2]) == []
    assert a[2]['physics_sha256'] == c[2]['physics_sha256']
    assert a[2]['physics_sha256'] != b[2]['physics_sha256']      # other replica pins


def test_resolved_on_exports_without_born_type_tallies_is_refused(hx, hopen):
    """born_kernels resolved on P3 exports without the p3bt tallies: the
    library refuses (TFMDataError naming the tallies), run_tfm exits 2;
    under grouping blind it reads none and equals independent bit for bit
    (library and run)."""
    op_ = hopen['plain']
    with pytest.raises(TFMDataError, match='born-type moment'):
        tfm.build_operator(op_['reps'][0], 'A', born_kernels='resolved')
    with pytest.raises(TFMDataError, match='born-type moment'):
        tfm.operator_inputs(op_['reps'][0], 'A', born_kernels='resolved')
    a = tfm.build_operator(op_['reps'][0], 'A', grouping='blind', born_kernels='resolved')
    b = tfm.build_operator(op_['reps'][0], 'A', grouping='blind')
    assert np.array_equal(_dense(a.K(30j)), _dense(b.K(30j)))
    ex = hx['plain']
    rc, man, z, _ = cached(ex, 'res_refused', lambda t: h_case(
        ex, t, 'res_refused', fixed_source=None, edits=RES))
    assert rc == 2 and man is None
    blind = {('operator', 'grouping'): 'blind', ('variants',): [
        {'id': 'tm', 'kernel_policy': 'two_moment'}]}
    r1 = cached(ex, 'blind_res', lambda t: h_case(ex, t, 'blind_res', fixed_source=None,
                                                  edits={**blind, **RES}))
    r0 = cached(ex, 'blind_ind', lambda t: h_case(ex, t, 'blind_ind', fixed_source=None,
                                                  edits=blind))
    assert r1[0] == 0 and r0[0] == 0
    assert _npz_diff(r1[2], r0[2]) == []
    # the manifest says what the blind operators record: the assumption stands
    assert r1[1]['born_type_independence_assumption'] == tfm.BORN_TYPE_ASSUMPTION
    assert r1[1]['born_kernels']['primary'] == 'resolved'
    assert 'blind' in r1[1]['born_kernels']['definition']
    assert r1[1]['born_kernels']['definition'] != tfm.BORN_KERNELS_DEFINITION


def test_p3bt_operator_inputs_and_pooling(hopen):
    """operator_inputs reads the born-type moments only under resolved (the
    export's arrays, shapes (7, 3, 12, 12); R1 without the delayed ones);
    the slice of all born types is the type-level moments."""
    op_ = hopen['bt']
    ds = op_['reps'][0]
    a = tfm.operator_inputs(ds, 'A')
    assert a['moments'].born_type is None
    b = tfm.operator_inputs(ds, 'A', born_kernels='resolved')
    bt = b['moments'].born_type
    assert bt['prompt'].shape == (7, 3, 12, 12) and bt['delayed'].shape == (7, 3, 12, 12, 6)
    assert np.array_equal(bt['total'], ds.load('bt_nu_fission_mom', 'A'))
    assert np.array_equal(bt['prompt'], ds.load('bt_prompt_nu_fission_mom', 'A'))
    assert np.array_equal(bt['delayed'], ds.load('bt_delayed_nu_fission_mom', 'A'))
    r1 = tfm.operator_inputs(ds, 'R1', born_kernels='resolved')['moments'].born_type
    assert r1['delayed'] is None and r1['total'].shape[0] == 7
    # the slice of every born type is the type-level moments (the export's sums)
    whole = b['moments'].born_group(range(7))
    for name in ('prompt', 'total', 'delayed'):
        ref = getattr(b['moments'], name)
        assert np.max(np.abs(getattr(whole, name) - ref)) <= 4 * EPS * np.max(np.abs(ref)), name


# ========================================================= support common (SD-1)

def _ce_support(k):
    """(dest, born) elements a CE kernel samples, from its raw npz: histogram
    mass, M0 > 0 and M1 > 0."""
    a = P1.load_npz(k.npz)
    return (a['A_mean'].sum(axis=2) > 0) & (a['M_mean'][0] > 0) & (a['M_mean'][1] > 0)


@pytest.fixture(scope='module')
def cut_kernels(hx):
    """a1 and a3 with their tallies removed outside the common support of
    {a1..a4} (element (10, 10), which a2 and a4 lack): same seeds, tilts and
    statepoints."""
    tmp = hx['bt']['tmp'] / 'cut'
    tmp.mkdir()
    return {'a1': P7B3.make_ce(tmp, key='A', seed=701, name='a1c', drop=[(10, 10)]),
            'a3': P7B3.make_ce(tmp, key='A', seed=703, wiggle=-0.2, phase=1.1, name='a3c',
                               drop=[(10, 10)])}


def test_support_common_equals_own_support_on_cut_kernels(hx, cut_kernels):
    """SD-1: support common restricts every kernel of the set (the pooled
    kernel, each member, the jackknife pools, the kernel check) to the
    elements all of them sample (the AND of their supports, recomputed
    here): its run equals, array for array, the run with support own on a set
    whose kernels' tallies outside the common support are removed; the
    support differs from the union (power: the run with support own on the
    original kernels differs)."""
    ex = hx['bt']
    sup = [_ce_support(ex['ce'][k]) for k in A4]
    common = sup[0] & sup[1] & sup[2] & sup[3]
    union = sup[0] | sup[1] | sup[2] | sup[3]
    assert common.sum() < union.sum()
    opts = {'support': 'common', 'kernel_term': 'jackknife'}
    rc, man, zc, _ = cached(ex, 'common', lambda t: h_case(ex, t, 'common', opts=opts,
                                                          identity=True))
    assert rc == 0
    cs = man['inputs']['fixed_source']['common_support']
    assert cs['n_elements'] == int(common.sum())
    assert cs['per_kernel_elements'] == {f'k{k}': int(s.sum()) for k, s in zip(A4, sup)}
    assert man['inputs']['fixed_source']['support'] == 'common'
    cut = dict(ex, ce=dict(ex['ce'], a1=cut_kernels['a1'], a3=cut_kernels['a3']))
    rc2, man2, zcut, _ = cached(ex, 'cut', lambda t: h_case(
        cut, t, 'cut', opts={'kernel_term': 'jackknife'}, identity=True))
    assert rc2 == 0
    assert _npz_diff(zc, zcut) == []
    rc3, _, zown, _ = cached(ex, 'own_jk', lambda t: h_case(
        ex, t, 'own_jk', opts={'kernel_term': 'jackknife'}, identity=True))
    assert rc3 == 0
    differ = _npz_diff(zc, zown)
    for key in ('K', 'kernel_set_K', 'kernel_set_loo_K', 'kernel_set_half_K', 'kernel_check_K'):
        assert key in differ, key


def test_common_support_function_is_the_and_of_the_kernels(hopen, hx):
    """validate.common_support / kernel_support on the opened kernels equal
    the AND (and each support) recomputed from the raw npz."""
    op_ = hopen['bt']
    ks = [op_['ce'][k] for k in A4]
    for k, name in zip(ks, A4):
        assert np.array_equal(validate.kernel_support(k, 'A'), _ce_support(hx['bt']['ce'][name]))
    want = np.logical_and.reduce([_ce_support(hx['bt']['ce'][k]) for k in A4])
    assert np.array_equal(validate.common_support(ks, 'A'), want)
    assert np.array_equal(validate.common_support(ks[:1], 'A'), _ce_support(hx['bt']['ce']['a1']))
    with pytest.raises(ValueError):
        validate.common_support([], 'A')


# ======================================================== L-7 pooled exports

def make_pooled(src, dst_root, runs):
    """A copy of export ``src`` whose manifest lists ``pooled_from`` = runs
    (dicts or (seed, statepoint_sha256) pairs, the export sha256 derived)."""
    run = Path(src.root).parent
    new_run = Path(dst_root) / run.name
    shutil.copytree(run, new_run)
    exp = new_run / Path(src.root).name
    m = P1.read_json(exp / 'manifest.json')
    for key in ('run_info', 'spec'):
        m[key]['path'] = str(new_run / Path(m[key]['path']).name)
    pf = []
    for r in runs:
        if isinstance(r, dict):
            pf.append(r)
        else:
            seed, sp = r
            pf.append({'seed': seed, 'statepoint_sha256': sp,
                       'export_sha256': hashlib.sha256(f'export-{seed}-{sp}'.encode())
                       .hexdigest()})
    m['pooled_from'] = pf
    P1.write_json(exp / 'manifest.json', m)
    return P1.Export(exp, exp / 'manifest.json', 'p3', P1.load_npz(exp / src.npz.name),
                     src.npz.name)


def _sp(seed):
    return P1.statepoint_sha('p3', seed)


def test_l7_pooled_export_of_one_run_equals_the_run(hx, hopen, tmp_path):
    """L-7: a pooled export of one run (its seed and statepoint) opens clean,
    provenance pooled with run seed 1 and the label of the run's export; its
    operators equal the run's bit for bit; a run_tfm case on it equals the
    case on the run's export array for array."""
    ex = hx['plain']
    e1 = ex['reps'][0]
    p = make_pooled(e1, tmp_path / 'pooled', [(1, _sp(1))])
    dp, d1 = tfm.open_artifact(p.root), hopen['plain']['reps'][0]
    assert not dp.checks.refused and not dp.checks.warnings
    assert dp.provenance['chain_verified'] is True
    assert dp.provenance['pooled'] is True and dp.provenance['run_seeds'] == [1]
    assert dp.provenance['run_statepoints_sha256'] == [_sp(1)]
    assert dp.seed == 1 and dp.label == d1.label
    for kw in ({}, {'grouping': 'family', 'kernel_policy': 'gamma'}):
        a, b = tfm.build_operator(dp, 'A', **kw), tfm.build_operator(d1, 'A', **kw)
        assert a.k == b.k and np.array_equal(_dense(a.K(40j)), _dense(b.K(40j)))
    tfm.check_replicas([dp] + hopen['plain']['reps'][1:])
    reps = [p] + ex['reps'][1:]
    g3 = P5.gate_record_with(tmp_path, 'g3pool', reps, P5.tool_analysis(reps))
    exp_ = dict(ex, reps=reps, g3=g3, tmp=tmp_path, runs={})
    rp = cached(exp_, 'pooled', lambda t: h_case(exp_, t, 'pooled', identity=True))
    r0 = cached(ex, 'unpooled', lambda t: h_case(ex, t, 'unpooled', identity=True))
    assert rp[0] == 0 and r0[0] == 0
    assert _npz_diff(rp[2], r0[2]) == []


def test_l7_pooled_replicas_sharing_a_run_are_refused(hx, hopen, tmp_path):
    """L-7: replica distinctness on the union of the runs: two pooled replicas
    sharing a run seed are refused also when their first seeds differ; a
    shared run statepoint with distinct seeds too; a pooled replica holding
    another replica's seed too; disjoint runs pass. run_tfm exits 2."""
    ex = hx['plain']
    e = ex['reps']
    pa = make_pooled(e[0], tmp_path / 'a', [(1, _sp(1)), (2, _sp(2))])
    pb = make_pooled(e[2], tmp_path / 'b', [(3, _sp(3)), (2, _sp(102))])
    pc = make_pooled(e[2], tmp_path / 'c', [(3, _sp(3)), (5, _sp(2))])
    pd = make_pooled(e[2], tmp_path / 'd', [(3, _sp(3)), (5, _sp(5))])
    o = [tfm.open_artifact(x.root) for x in (pa, pb, pc, pd)]
    assert o[0].seed == '1+2' and o[0].provenance['run_seeds'] == [1, 2]
    with pytest.raises(TFMDataError, match='run seeds not distinct'):
        tfm.check_replicas([o[0], o[1]])
    with pytest.raises(TFMDataError, match='run statepoint'):
        tfm.check_replicas([o[0], o[2]])
    with pytest.raises(TFMDataError, match='run seeds not distinct'):
        tfm.check_replicas([o[0], hopen['plain']['reps'][1]])
    rec = tfm.check_replicas([o[0], o[3], hopen['plain']['reps'][3]])
    v = rec.checks['replica_independence']['values']
    assert v['run_seeds'] == [[1, 2], [3, 5], [4]]
    reps = [pa, pb, e[3]]
    g3 = P5.gate_record_with(tmp_path, 'g3x', reps, P5.tool_analysis(reps))
    exx = dict(ex, reps=reps, g3=g3, tmp=tmp_path, runs={})
    rc, man, z, _ = cached(exx, 'overlap', lambda t: h_case(exx, t, 'overlap',
                                                            fixed_source=None))
    assert rc == 2 and man is None


BAD_POOLED = [
    ('empty', []),
    ('not_a_list', {'seed': 1}),
    ('entry_not_a_mapping', ['x']),
    ('seed_bool', [{'seed': True, 'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64}]),
    ('seed_str', [{'seed': '1', 'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64}]),
    ('seed_missing', [{'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64}]),
    ('sp_short', [{'seed': 1, 'statepoint_sha256': 'a' * 63, 'export_sha256': 'b' * 64}]),
    ('sp_upper', [{'seed': 1, 'statepoint_sha256': 'A' * 64, 'export_sha256': 'b' * 64}]),
    ('export_missing', [{'seed': 1, 'statepoint_sha256': 'a' * 64}]),
    ('seed_twice', [{'seed': 1, 'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64},
                    {'seed': 1, 'statepoint_sha256': 'c' * 64, 'export_sha256': 'd' * 64}]),
    ('statepoint_twice', [{'seed': 1, 'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64},
                          {'seed': 2, 'statepoint_sha256': 'a' * 64,
                           'export_sha256': 'd' * 64}]),
    ('export_twice', [{'seed': 1, 'statepoint_sha256': 'a' * 64, 'export_sha256': 'b' * 64},
                      {'seed': 2, 'statepoint_sha256': 'c' * 64, 'export_sha256': 'b' * 64}]),
]


@pytest.mark.parametrize('cid,runs', BAD_POOLED, ids=[c[0] for c in BAD_POOLED])
def test_l7_malformed_pooled_from_is_refused(hx, tmp_path, cid, runs):
    """A malformed pooled_from (empty, not a list of mappings, a non-integer
    or boolean seed, a sha256 that is not 64 lower-case hex, a seed,
    statepoint or export given twice) refuses the export (provenance
    chain)."""
    p = make_pooled(hx['plain']['reps'][0], tmp_path / 'p', [(1, _sp(1))])
    p.edit(lambda m: m.__setitem__('pooled_from', runs))
    with pytest.raises(TFMDataError):
        tfm.open_artifact(p.root)
    ds = tfm.open_artifact(p.root, strict=False)
    assert ds.checks.status('provenance_chain') == 'fail'
    with pytest.raises(TFMDataError):
        validate.pooled_runs(p.m())
    assert validate.pooled_runs({'x': 1}) is None


# =================================== readers and the born-type moment sum check

def test_default_p3_exports_declare_no_born_type_moments(hopen):
    """A P3 export without tally_set p3bt declares no born-type moment field
    and records no born-type moment sum (every check as before); a p3bt
    export declares bt_nu/prompt/delayed on A and bt_nu/prompt on R1, records
    each mesh, array and moment order (exact sums here: 0.0) and the limit
    1e-12."""
    dp = hopen['plain']['reps'][0]
    db = hopen['bt']['reps'][0]
    for stem in readers.BT_MOMENT_FIELDS:
        assert not dp.has(stem, 'A') and not dp.has(stem, 'R1')
        assert db.has(stem, 'A')
    assert db.has('bt_nu_fission_mom', 'R1') and db.has('bt_prompt_nu_fission_mom', 'R1')
    assert not db.has('bt_delayed_nu_fission_mom', 'R1')
    vp = dp.checks.checks['born_type_consistency']
    assert not any('_mom_sum_over_born_type' in k for k in vp['values'])
    assert 'bt_moment_sum_rel_absmax' not in vp['limits']
    vb = db.checks.checks['born_type_consistency']
    assert vb['limits']['bt_moment_sum_rel_absmax'] == 1e-12 == validate.BT_MOMENT_SUM_RTOL
    keys = sorted(k for k in vb['values'] if '_mom_sum_over_born_type' in k)
    want = sorted([f'A.{s}_sum_over_born_type_M{m}_rel' for s in readers.BT_MOMENT_FIELDS
                   for m in range(3)] + [f'R1.{s}_sum_over_born_type_M{m}_rel'
                                         for s in list(readers.BT_MOMENT_FIELDS)[:2]
                                         for m in range(3)])
    assert keys == want
    assert all(vb['values'][k] == 0.0 for k in keys)
    assert validate.BORN_TYPE_SUM_RTOL == 1e-9                     # unchanged


def test_readers_born_type_moment_declarations():
    """has_bt_moments: tally sets p3bt and full-bt only; bt_moment_fields per
    mesh with the delayed array only where asked; MSRE orientation gains the
    three stems under full-bt."""
    assert readers.has_bt_moments({'tally_set': 'p3bt'})
    assert readers.has_bt_moments({'tally_set': 'full-bt'})
    for m in ({'tally_set': 'p3'}, {'tally_set': 'full'}, {}, None, 'p3bt'):
        assert not readers.has_bt_moments(m)
    f = readers.bt_moment_fields('c2_', 'C2', '_std', delayed=True)
    assert [x.name for x in f] == list(readers.BT_MOMENT_FIELDS)
    assert [x.key('mean') for x in f] == ['c2_bt_nu_fission_mom_mean',
                                         'c2_bt_prompt_nu_fission_mom_mean',
                                         'c2_bt_delayed_nu_fission_mom_mean']
    assert [tuple(x.dims) for x in f] == [readers.BT_MOMENT_DIMS[n] for n in
                                          readers.BT_MOMENT_FIELDS]
    assert len(readers.bt_moment_fields('r1_', 'R1', '_std', delayed=False)) == 2


def _fresh_bt(tmp, name='x'):
    e = P1.make(tmp, 'p3', seed=1, build=P1.BUILD_2, name=name)
    e.rewrite(P1._physical_m2())
    return add_bt_moments(e)


@pytest.mark.parametrize('key,m,rel,refused', [
    ('bt_nu_fission_mom', 1, 2e-12, True),
    ('bt_nu_fission_mom', 1, 5e-13, False),
    ('bt_delayed_nu_fission_mom', 2, 2e-12, True),
    ('bt_delayed_nu_fission_mom', 2, 5e-13, False),
    ('r1_bt_prompt_nu_fission_mom', 0, 2e-12, True),
    ('r1_bt_prompt_nu_fission_mom', 0, 5e-13, False),
    ('bt_prompt_nu_fission_mom', 0, -2e-12, True),
])
def test_born_type_moment_sum_check_refuses_above_1e_12(tmp_path, key, m, rel, refused):
    """The new check per mesh, array and moment order: a born-type element
    moved by ``rel`` x the abs max of that order of the type-level array:
    2e-12 refused (born_type_consistency), 5e-13 accepted (the recorded value
    is |rel| within 1e-3 relative); both signs."""
    e = _fresh_bt(tmp_path)
    mesh = 'R1' if key.startswith('r1_') else 'A'
    ref_key = ('r1_' if mesh == 'R1' else '') + readers.BT_MOMENT_FIELDS[key.replace('r1_', '')]

    def fn(arr):
        a = arr[f'{key}_mean'].copy()
        ref = arr[f'{ref_key}_mean']
        big = np.abs(ref[m]).max()
        idx = np.unravel_index(np.argmax(np.abs(ref[m])), ref[m].shape)
        a[(3, m) + idx] += rel * big
        arr[f'{key}_mean'] = a
    e.rewrite(fn)
    ds = tfm.open_artifact(e.root, strict=False)
    c = ds.checks.checks['born_type_consistency']
    stem = key.replace('r1_', '')
    v = c['values'][f'{mesh}.{stem}_sum_over_born_type_M{m}_rel']
    assert v == pytest.approx(abs(rel), rel=1e-3)
    assert (c['status'] == 'fail') is refused
    assert bool(ds.checks.refused) is refused
    if refused:
        with pytest.raises(TFMDataError):
            tfm.open_artifact(e.root)


def test_p3bt_without_its_arrays_or_with_wrong_born_types_is_refused(tmp_path):
    """tally_set p3bt declares the arrays: one missing is refused; a
    born-type axis of 6 (not C + 1) is refused by the shape check."""
    e = _fresh_bt(tmp_path, 'a')
    e.rewrite(lambda arr: (arr.pop('bt_prompt_nu_fission_mom_mean'),
                           arr.pop('bt_prompt_nu_fission_mom_std')))
    with pytest.raises(TFMDataError):
        tfm.open_artifact(e.root)
    e = _fresh_bt(tmp_path, 'b')

    def short(arr):
        for s in ('mean', 'std'):
            arr[f'bt_nu_fission_mom_{s}'] = arr[f'bt_nu_fission_mom_{s}'][:6]
    e.rewrite(short)
    with pytest.raises(TFMDataError):
        tfm.open_artifact(e.root)


def simulated_tallies(rng, target_t, n_events, weights):
    """Separately accumulated tallies of the same events (OpenMC-like:
    scores added one by one in event order): per element, n_events scores
    s_e t_e^m (t exponential, mean 1e-4 s; s lognormal) with a born type
    drawn from ``weights`` (every born type scores at least once per element,
    the order of the events shuffled); the scores of born type k scaled per
    element so that the born-type M0 equals ``target_t[k]`` (the export's
    plain per-type array, which TASK-20261124-02 E1 judges the born-type M0
    against); returns (born-type tally (T, 3, ...), type-blind tally (3,
    ...)), both from the same scaled scores."""
    nt, shp = len(weights), target_t.shape[1:]
    t = rng.choice(nt, size=(n_events,) + shp, p=weights)
    t[:nt] = np.arange(nt).reshape((nt,) + (1,) * len(shp))
    t = rng.permuted(t, axis=0)
    tt = rng.exponential(1e-4, (n_events,) + shp)
    s = rng.lognormal(0.0, 0.5, (n_events,) + shp)
    raw0 = np.stack([np.where(t == k, s, 0.0).sum(axis=0) for k in range(nt)])
    s = s * np.take_along_axis(target_t / raw0, t, axis=0)
    blind = np.empty((3,) + shp)
    bt = np.empty((nt, 3) + shp)
    for m in range(3):
        sc = s * tt ** m
        blind[m] = np.cumsum(sc, axis=0)[-1]
        for k in range(nt):
            bt[k, m] = np.cumsum(np.where(t == k, sc, 0.0), axis=0)[-1]
    return bt, blind


# Margin table (owl, native; numpy sums only, no BLAS): the recorded
# max_m |sum_t bt[t, m] - X[m]| / max|X[m]| on mesh A, bt_nu_fission_mom,
# 4000 events per element in random born-type order. TASK-20261121-03 P1c
# test author, 2026-11-22, scores scaled to the type-blind M0:
#   M0 2.10e-16, M1 2.86e-16, M2 3.38e-16; limit 1e-12 (margin 2.9e3).
# A simulation over 1e3 .. 1e6 events per element (scratch) gave worst
# values 1.0e-15, 1.6e-15, 4.2e-15 and 9.5e-15 (median 2e-16 .. 8e-15):
# margin > 100 to 1e-12 at 1e6 scores per element and batch.
# TASK-20261124-02 P2 test author, 2026-11-24: the scores are scaled per born
# type to the plain per-type array, so the export is consistent with the E1
# check (born-type M0 against bt_nu_fission per type, 1e-9; a fixture whose
# born-type M0 is not that array is refused by design); same seed and events:
#   M0 5.99e-16, M1 5.99e-16, M2 2.77e-16 (limit 1e-12, margin 1.7e3; the
#   values are numpy elementwise sums, equal on the native and the Haswell
#   kernel); born-type M0 against bt_nu_fission per type: at most 2.29e-15
#   (type 0; types 1-6 below 1e-16), limit 1e-9.
MARGIN_EVENTS = 4000
MARGIN_MAX = 1e-15
MARGIN_M0_PER_TYPE_MAX = 1e-13


def test_born_type_moment_sum_margin_on_simulated_tallies(tmp_path):
    """Margin of the 1e-12 check on separately accumulated tallies of the
    same events (roundoff of reassociation, the only difference between the
    born-type and the type-blind tally): every recorded value <= 1e-15 (a
    margin of 1e3), the export accepted, and the value is not exactly 0 (the
    simulation exercises roundoff). The born-type M0 is the plain per-type
    array within roundoff (TASK-20261124-02 E1, recorded <= 1e-13 per type,
    limit 1e-9)."""
    e = _fresh_bt(tmp_path)
    rng = np.random.default_rng(20261122)

    def fn(arr):
        bt, blind = simulated_tallies(rng, arr['bt_nu_fission_mean'], MARGIN_EVENTS, P1.W_T)
        arr['bt_nu_fission_mom_mean'] = bt
        arr['bt_nu_fission_mom_std'] = P1.std_of(bt)
        arr['nu_fission_mom_mean'] = blind
        arr['nu_fission_mom_std'] = P1.std_of(blind)
    e.rewrite(fn)
    ds = tfm.open_artifact(e.root, strict=False)
    c = ds.checks.checks['born_type_consistency']
    vals = [c['values'][f'A.bt_nu_fission_mom_sum_over_born_type_M{m}_rel'] for m in range(3)]
    per_type = [c['values'][f'A.bt_nu_fission_mom_M0_vs_bt_nu_fission_type{t}_rel']
                for t in range(len(P1.W_T))]
    assert c['status'] == 'pass', c['detail']
    assert not ds.checks.refused
    assert max(vals) <= MARGIN_MAX
    assert max(vals) > 0.0
    assert max(per_type) <= MARGIN_M0_PER_TYPE_MAX
    assert c['limits']['bt_moment_m0_per_type_rel_absmax'] == 1e-9


# ================================================================ L-5 chunking

def _paths(x, pre=()):
    """Flatten a JSON object into {path: leaf}."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_paths(v, pre + (k,)))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(_paths(v, pre + (i,)))
        return out or {pre: '[]'}
    return {pre: x}


def man_diff(a, b, volatile=VOLATILE):
    pa = {k: v for k, v in _paths(a).items() if k[0] not in volatile}
    pb = {k: v for k, v in _paths(b).items() if k[0] not in volatile}
    return sorted((k for k in set(pa) | set(pb) if pa.get(k, object()) != pb.get(k, object())),
                  key=str)


def run_chunks(case, root, n, order=None):
    """Run chunks 0..n-1 of ``case`` into root/c<i> (CLI) and merge them (in
    ``order``, default 0..n-1) into root/merged; returns (rcs, merge rc,
    manifest, npz, chunk dirs)."""
    root = Path(root)
    dirs = [root / f'c{i}' for i in range(n)]
    rcs = [run_tfm.main([str(case), '--chunk', f'{i}/{n}', '--output-dir', str(d)])
           for i, d in enumerate(dirs)]
    use = dirs if order is None else [dirs[i] for i in order]
    out = root / 'merged'
    rc, man, z = _runh(case, out, ['--merge', *map(str, use)])
    return rcs, rc, man, z, dirs


def _chunked(ex, key, case, n, order=None):
    k = f'chunks_{key}_{n}'
    if k not in ex['runs']:
        root = ex['tmp'] / f'run_{k}'
        root.mkdir()
        ex['runs'][k] = run_chunks(case, root, n, order)
    return ex['runs'][k]


def _equal_to_unchunked(un, ch):
    rc0, man0, z0, _ = un
    rcs, rc, man, z, dirs = ch
    assert rcs == [0] * len(rcs)
    assert rc == rc0 == 0
    assert set(z) == set(z0)
    for k in z0:
        assert z[k].dtype == z0[k].dtype and z[k].shape == z0[k].shape, k
        assert z[k].tobytes() == z0[k].tobytes(), k
    assert man_diff(man, man0) == []
    assert man['chunks']['n_chunks'] == len(dirs) and 'chunks' not in man0
    return man


@pytest.mark.parametrize('n,order', [(1, None), (2, (1, 0)), (3, None), (5, (4, 2, 0, 1, 3))])
def test_l5_chunked_equals_unchunked_resolved_jackknife_cross(hx, n, order):
    """L-5: the resolved jackknife case with the cross mesh, chunked into N =
    1, 2, 3 and 5 (more chunks than the 4 replicas: an empty chunk) and
    merged (chunk directories in any order): every npz array bitwise equal
    to the unchunked run (key set, dtype, shape, bytes; source_sha256 too),
    the manifest equal except the run record and ``chunks``; chunk i holds
    the replicas numpy.array_split(range(4), N)[i], chunk 0 the pooled
    chunk."""
    un = run_res(hx)
    case = un[3]
    ch = _chunked(hx['bt'], 'res', case, n, order)
    man = _equal_to_unchunked(un, ch)
    dirs = ch[4]
    for i, d in enumerate(dirs):
        cm = json.loads((d / run_tfm.CHUNK_MANIFEST).read_text())
        assert cm['chunk'] == {'index': i, 'n_chunks': n}
        assert cm['replica_indices'] == [int(x) for x in np.array_split(np.arange(4), n)[i]]
        assert cm['pooled_chunk'] is (i == 0)
        assert cm['state_sha256'] == P1.sha256(d / run_tfm.CHUNK_STATE)
        assert not (d / 'tfm_kernel.npz').exists() and not (d / 'manifest.json').exists()
    assert [c['index'] for c in man['chunks']['chunks']] == list(range(n))


def test_l5_chunked_equals_unchunked_independent_spread_and_common(hx):
    """L-5 on the default (independent, spread) case and on the support-common
    jackknife case with every identity block (N = 2 and 4)."""
    un = run_spread(hx, 'bt')
    _equal_to_unchunked(un, _chunked(hx['bt'], 'spread', un[3], 4))
    ex = hx['bt']
    unc = ex['runs']['common'] if 'common' in ex['runs'] else cached(
        ex, 'common', lambda t: h_case(ex, t, 'common', opts={'support': 'common',
                                                              'kernel_term': 'jackknife'},
                                       identity=True))
    _equal_to_unchunked(unc, _chunked(ex, 'common', unc[3], 2))


@pytest.mark.parametrize('cfg', ['v5_fv_manufactured_1g.yaml', 'v9_fv_manufactured_flow_1g.yaml'])
def test_l5_manufactured_chunks(tmp_path, cfg):
    """L-5 on V5 (and V9): chunk 0 computes the case, chunk 1 of 2 nothing;
    merged (N = 1, 2) equals the unchunked run array for array and manifest
    for manifest."""
    case = ROOT / 'configs' / 'tfm' / cfg
    un = _runh(case, tmp_path / 'un') + (case,)
    for n in (1, 2):
        ch = run_chunks(case, tmp_path / f'n{n}', n)
        _equal_to_unchunked(un, ch)
        for i, d in enumerate(ch[4]):
            cm = json.loads((d / run_tfm.CHUNK_MANIFEST).read_text())
            assert cm['replica_indices'] is None
            st = pickle.loads((d / run_tfm.CHUNK_STATE).read_bytes())
            assert (st is None) is (i > 0)


def _copy_chunk(src, dst, edit=None, state=None):
    shutil.copytree(src, dst)
    if state is not None:
        (dst / run_tfm.CHUNK_STATE).write_bytes(state)
    if edit is not None:
        p = dst / run_tfm.CHUNK_MANIFEST
        m = json.loads(p.read_text())
        edit(m)
        p.write_text(json.dumps(m))
    return dst


def test_merge_refusals(hx, tmp_path):
    """--merge exits 2 and writes nothing when: a chunk is missing, one is
    given twice, two N are mixed, a chunk belongs to another case (case
    sha256 only: same physics, another name), a state file differs from its
    manifest's sha256 (also a valid re-pickled state), the replica indices
    or labels are altered, a directory holds no chunk manifest or another
    kind; mixed N is refused also when the indices happen to fit."""
    case = run_res(hx)[3]
    d2 = _chunked(hx['bt'], 'res', case, 2, (1, 0))[4]
    d3 = _chunked(hx['bt'], 'res', case, 3)[4]
    other = tmp_path / 'other.yaml'
    od = yaml.safe_load(Path(case).read_text())
    od['name'] = 'res_renamed'
    other.write_text(yaml.safe_dump(od, sort_keys=False))
    oc, cc = config.load_tfm_case(other), config.load_tfm_case(case)
    assert oc['physics_sha256'] == cc['physics_sha256'] and oc['sha256'] != cc['sha256']
    od1 = tmp_path / 'oc1'
    assert run_tfm.main([str(other), '--chunk', '1/2', '--output-dir', str(od1)]) == 0
    raw = (d2[1] / run_tfm.CHUNK_STATE).read_bytes()
    st = pickle.loads(raw)                       # a valid state that is not the recorded one
    st['replicas'] = list(reversed(st['replicas']))
    repickled = pickle.dumps(st, protocol=pickle.HIGHEST_PROTOCOL)
    bad = {
        'missing': [d2[0]],
        'twice': [d2[0], d2[0]],
        'mixed_n': [d2[0], d3[1], d3[2]],
        'other_case': [d2[0], od1],
        'state_changed': [d2[0], _copy_chunk(d2[1], tmp_path / 'st', state=raw[:-1] + bytes(
            [raw[-1] ^ 1]))],
        'indices': [d2[0], _copy_chunk(d2[1], tmp_path / 'ix', edit=lambda m: m.update(
            replica_indices=[3]))],
        'labels': [d2[0], _copy_chunk(d2[1], tmp_path / 'lb', edit=lambda m: m.update(
            replica_labels=list(reversed(m['replica_labels']))))],
        'mixed_n_consistent': [d3[0], d2[1]],
        'state_repickled': [d2[0], _copy_chunk(d2[1], tmp_path / 'rp', state=repickled)],
        'numerics_kernel': [d2[0], _copy_chunk(d2[1], tmp_path / 'nk', edit=lambda m: m[
            'numerics'].update(blas_kernel='OtherKernel'))],
        'numerics_threads': [d2[0], _copy_chunk(d2[1], tmp_path / 'nt', edit=lambda m: m[
            'numerics']['thread_environment'].update(OPENBLAS_NUM_THREADS='99'))],
        'numerics_missing': [d2[0], _copy_chunk(d2[1], tmp_path / 'nm', edit=lambda m: m.pop(
            'numerics'))],
        'physics': [d2[0], _copy_chunk(d2[1], tmp_path / 'ph', edit=lambda m: m.update(
            physics_sha256='0' * 64))],
        'source': [d2[0], _copy_chunk(d2[1], tmp_path / 'sr', edit=lambda m: m.update(
            source_sha256='0' * 64))],
        'kind': [d2[0], _copy_chunk(d2[1], tmp_path / 'kd', edit=lambda m: m.update(
            kind='other'))],
        'not_a_chunk': [d2[0], tmp_path],
    }
    for name, dirs in bad.items():
        out = tmp_path / f'out_{name}'
        assert run_tfm.main([str(case), '--merge', *map(str, dirs), '--output-dir', str(out)]) \
            == 2, name
        assert not (out / 'manifest.json').exists(), name


def test_chunk_cli_refusals(hx, tmp_path, capsys):
    """--chunk needs --output-dir and i/N with 0 <= i < N; --chunk and
    --merge exclude each other (argparse exit 2); an existing chunk output
    is refused; parse_chunk and chunk_indices."""
    case = run_res(hx)[3]
    assert run_tfm.main([str(case), '--chunk', '0/2']) == 2
    for bad in ('2/2', '-1/2', '0/0', 'a/b', '1', '1/2/3'):
        assert run_tfm.main([str(case), f'--chunk={bad}', '--output-dir',
                             str(tmp_path / 'x')]) == 2, bad
        with pytest.raises(ValueError):
            run_tfm.parse_chunk(bad)
    with pytest.raises(SystemExit) as e:
        run_tfm.main([str(case), '--chunk', '0/2', '--merge', str(tmp_path)])
    assert e.value.code == 2
    assert run_tfm.parse_chunk('3/7') == (3, 7)
    d = tmp_path / 'c'
    assert run_tfm.main([str(case), '--chunk', '1/3', '--output-dir', str(d)]) == 0
    assert run_tfm.main([str(case), '--chunk', '1/3', '--output-dir', str(d)]) == 2
    assert run_tfm.chunk_indices(4, None) is None
    assert run_tfm.chunk_indices(5, (1, 2)) == [3, 4]
    assert run_tfm.chunk_indices(2, (2, 3)) == []
    for r in (1, 4, 20):
        for n in (1, 2, 3, 7):
            allx = [j for i in range(n) for j in run_tfm.chunk_indices(r, (i, n))]
            assert allx == list(range(r))


def _p7b_dc_dict():
    return {'name': 'dc_chunk', 'source': {'kind': 'exports', 'mesh': 'C2', 'replicas': [
        {'id': 'r1', 'path': 'r1', 'sha256': '0' * 64},
        {'id': 'r2', 'path': 'r2', 'sha256': '1' * 64}]},
        'frequency': {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+3, 'n_points': 7,
                      'spacing': 'log'},
        'operator': {'grouping': 'pooled', 'delayed_columns': {
            'id': 'dcset', 'replicas': [{'id': 'k1', 'path': 'kern/k1', 'sha256': 'a' * 64},
                                        {'id': 'k2', 'path': 'kern/k2', 'sha256': 'b' * 64}]}},
        'regions': [{'id': 'low', 'bin_range': [0, 4]}],
        'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
        'detectors': [{'id': 'b', 'kind': 'births'}],
        'outputs': {'format': 'npz', 'dir': 'unused'}}


def _flow_dict():
    d = _p7b_dc_dict()
    d['name'] = 'flow_chunk'
    d['operator'] = {'grouping': 'pooled', 'flow': {
        'volume_record': {'path': 'vr.json', 'sha256': 'c' * 64},
        'network': {'kind': 'stagnant'}}}
    return d


@pytest.mark.parametrize('make', [_p7b_dc_dict, _flow_dict], ids=['delayed_columns', 'flow'])
def test_flow_and_delayed_column_cases_refuse_chunking(tmp_path, make):
    """Owner 2026-11-22 ('Later, if P5 needs it'): exports cases with
    operator.flow or operator.delayed_columns refuse --chunk and --merge
    (ConfigError, exit 2, nothing written), before any export is opened (the
    pins here are dummies); a well-formed chunk of such a case (forged here:
    case, physics and source sha256 as the run computes them) is refused at
    the merge too."""
    p = write_case(tmp_path / 'case.yaml', make())
    case = config.load_tfm_case(p)
    with pytest.raises(ConfigError, match='replica chunking'):
        run_tfm.run(p, chunk=(0, 2))
    out = tmp_path / 'c0'
    assert run_tfm.main([str(p), '--chunk', '0/2', '--output-dir', str(out)]) == 2
    assert not (out / run_tfm.CHUNK_MANIFEST).exists()
    d = tmp_path / 'forged'
    d.mkdir()
    (d / run_tfm.CHUNK_STATE).write_bytes(pickle.dumps({}))
    (d / run_tfm.CHUNK_MANIFEST).write_text(json.dumps({
        'kind': run_tfm.CHUNK_KIND, 'case_sha256': case['sha256'],
        'physics_sha256': case['physics_sha256'], 'source_sha256': run_tfm._source_hash(),
        'chunk': {'index': 0, 'n_chunks': 1}, 'replica_indices': [0, 1],
        'replica_labels': ['r1', 'r2'], 'state_file': run_tfm.CHUNK_STATE,
        'state_sha256': P1.sha256(d / run_tfm.CHUNK_STATE)}))
    with pytest.raises(ConfigError, match='replica chunking'):
        run_tfm.run(p, merge=[d])
    mo = tmp_path / 'merged'
    assert run_tfm.main([str(p), '--merge', str(d), '--output-dir', str(mo)]) == 2
    assert not (mo / 'manifest.json').exists()


# ============================================ L-1 default paths against master

def _no_git_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


def _master_src(tmp):
    """master's src/ exported into tmp (git archive), or skip without it."""
    env = _no_git_env()
    r = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{MASTER}^{{commit}}'],
                       env=env, capture_output=True)
    if r.returncode != 0:
        pytest.skip(f'commit {MASTER} not in this repository (shallow checkout)')
    data = subprocess.run(['git', '-C', str(ROOT), 'archive', MASTER, 'src'], env=env,
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(tmp, filter='data')
    return Path(tmp) / 'src'


def _run_with(src, module, cfg, out, extra=()):
    env = _no_git_env(PYTHONPATH=str(src), OPENBLAS_NUM_THREADS='6', OMP_NUM_THREADS='6',
                      MKL_NUM_THREADS='6', TMPDIR=str(Path(out).parent))
    r = subprocess.run([sys.executable, '-m', module, str(cfg), '--output-dir', str(out),
                        *extra], env=env, cwd=str(ROOT), capture_output=True, text=True)
    return r.returncode


def _npz_files_equal(a, b, skip=('source_sha256',)):
    fa = sorted(p.relative_to(a) for p in Path(a).rglob('*.npz'))
    fb = sorted(p.relative_to(b) for p in Path(b).rglob('*.npz'))
    assert fa == fb and fa, (fa, fb)
    for rel in fa:
        za, zb = P1.load_npz(Path(a) / rel), P1.load_npz(Path(b) / rel)
        assert _npz_diff(za, zb, skip=skip) == [], rel


@pytest.fixture(scope='module')
def master_src(tmp_path_factory):
    return _master_src(tmp_path_factory.mktemp('master'))


@pytest.mark.parametrize('cfg', ['v5_fv_manufactured_1g.yaml', 'v9_fv_manufactured_flow_1g.yaml'])
def test_l1_v5_v9_equal_master(tmp_path, master_src, cfg):
    """L-1: V5 and V9 by this tree equal master ae377b7's run array for array
    (every npz key but source_sha256), same interpreter and threads."""
    c = ROOT / 'configs' / 'tfm' / cfg
    assert _run_with(master_src, 'msrnoise.workflows.run_tfm', c, tmp_path / 'm') == 0
    assert _run_with(PKG.parent, 'msrnoise.workflows.run_tfm', c, tmp_path / 'b') == 0
    _npz_files_equal(tmp_path / 'm', tmp_path / 'b')


L1_FULL = os.environ.get('MSRNOISE_P1C_L1_FULL') == '1'
L1_CASES = ([('msrnoise.workflows.run_case', ROOT / 'configs' / 'cases' / p.name)
             for p in sorted((ROOT / 'configs' / 'cases').glob('*.yaml'))]
            + [('msrnoise.workflows.run_noise', ROOT / 'configs' / 'noise' / p.name)
               for p in sorted((ROOT / 'configs' / 'noise').glob('*.yaml'))])


@pytest.mark.skipif(not L1_FULL, reason='opt-in: MSRNOISE_P1C_L1_FULL=1 (L-1 run_case/run_noise)')
@pytest.mark.parametrize('module,cfg', L1_CASES, ids=[c.name for _, c in L1_CASES])
def test_l1_shipped_case_workflows_equal_master(tmp_path, master_src, module, cfg):
    """L-1 (opt-in, minutes): every shipped run_case and run_noise case by
    this tree equals master's array for array (every npz file, every key but
    source_sha256)."""
    rm = _run_with(master_src, module, cfg, tmp_path / 'm')
    rb = _run_with(PKG.parent, module, cfg, tmp_path / 'b')
    assert rm == rb
    _npz_files_equal(tmp_path / 'm', tmp_path / 'b')


# ======================================== records (opt-in; need 00runs on owl)

CASE_A = os.environ.get('MSRNOISE_P1C_CASE_A') == '1'
P8A_R2_A = ROOT / '00runs' / 'tfm_c' / '2026-11-05' / 'p8a-r2' / 'A'


@pytest.fixture(scope='module')
def case_a_run(tmp_path_factory):
    if not CASE_A:
        pytest.skip('opt-in: MSRNOISE_P1C_CASE_A=1 (case A, about 80 s at 12 threads, owl)')
    if not (P8A_R2_A / 'tfm_kernel.npz').is_file():
        pytest.skip('00runs/tfm_c/2026-11-05/p8a-r2/A absent')
    cfg = ROOT / 'configs' / 'tfm' / 'triga_p3_A.yaml'
    if not readable(cfg):
        pytest.skip('case A inputs not readable')
    tmp = tmp_path_factory.mktemp('case_a')
    env12 = dict(OPENBLAS_NUM_THREADS='12', OMP_NUM_THREADS='12', MKL_NUM_THREADS='12')
    out = tmp / 'un'
    env = _no_git_env(PYTHONPATH=str(PKG.parent), TMPDIR=str(tmp), **env12)
    r = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm', str(cfg),
                        '--output-dir', str(out)], env=env, cwd=str(ROOT), capture_output=True,
                       text=True)
    return {'cfg': cfg, 'tmp': tmp, 'out': out, 'rc': r.returncode, 'env': env}


def readable(path):
    try:
        config.load_tfm_case(path)
        return True
    except Exception:
        return False


def test_l1_case_a_equals_the_master_record(case_a_run):
    """L-1 (owner 2026-11-22: the reference is a master run and
    00runs/tfm_c/2026-11-05/p8a-r2/A): case A by this tree equals the record
    array for array, every key but source_sha256 (case_sha256 equal)."""
    assert case_a_run['rc'] == 0
    z = P1.load_npz(case_a_run['out'] / 'tfm_kernel.npz')
    ref = P1.load_npz(P8A_R2_A / 'tfm_kernel.npz')
    assert z['case_sha256'] == ref['case_sha256']
    assert _npz_diff(z, ref, skip=('source_sha256',)) == []


@pytest.mark.parametrize('n', [2, 5])
def test_l5_case_a_chunked_equals_unchunked(case_a_run, n):
    """L-5 on case A (5 replicas): N = 2 and 5 chunks merged equal the
    unchunked run of this tree array for array (source_sha256 included)."""
    tmp, cfg, env = case_a_run['tmp'], case_a_run['cfg'], case_a_run['env']
    dirs = []
    for i in range(n):
        d = tmp / f'n{n}_c{i}'
        r = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm', str(cfg),
                            '--chunk', f'{i}/{n}', '--output-dir', str(d)], env=env,
                           cwd=str(ROOT), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        dirs.append(d)
    out = tmp / f'n{n}_merged'
    r = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_tfm', str(cfg),
                        '--merge', *map(str, dirs), '--output-dir', str(out)], env=env,
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == case_a_run['rc'] == 0
    z = P1.load_npz(out / 'tfm_kernel.npz')
    z0 = P1.load_npz(case_a_run['out'] / 'tfm_kernel.npz')
    assert _npz_diff(z, z0, skip=()) == []
    m = json.loads((out / 'manifest.json').read_text())
    m0 = json.loads((case_a_run['out'] / 'manifest.json').read_text())
    assert man_diff(m, m0) == []


def test_support_common_under_resolved_born_prompt_kernels(hx, cut_kernels):
    """SD-1 with resolved born kernels and a prompt-born set: support common
    equals support own on the cut kernels array for array (the kernel check
    substitutes the prompt-born slice on the common support only)."""
    ex = hx['bt']
    opts = {'born': 'prompt', 'support': 'common', 'kernel_term': 'jackknife'}
    rc, _, zc, _ = cached(ex, 'common_res', lambda t: h_case(ex, t, 'common_res', opts=opts,
                                                              edits=RES, identity=True))
    cut = dict(ex, ce=dict(ex['ce'], a1=cut_kernels['a1'], a3=cut_kernels['a3']))
    rc2, _, zcut, _ = cached(ex, 'cut_res', lambda t: h_case(
        cut, t, 'cut_res', opts={'born': 'prompt', 'kernel_term': 'jackknife'}, edits=RES,
        identity=True))
    assert rc == rc2 == 0
    assert _npz_diff(zc, zcut) == []
    assert 'kernel_check_K' in _npz_diff(zc, run_res(hx)[2])


def test_replica_pool_carries_the_mean_born_type_moments(hopen):
    """The pooled replica moments (ReplicaPool, the pooled shapes and the
    pooled-matrix operator) carry the replicas' mean born-type moments
    (computed here); mixing replicas with and without them is refused."""
    reps = hopen['bt']['reps']
    pool = uncertainty.ReplicaPool()
    ins = [tfm.operator_inputs(ds, 'A', born_kernels='resolved') for ds in reps]
    for ds, inp in zip(reps, ins):
        pool.add(inp, ds.label)
    bt = pool.inputs()['moments'].born_type
    for k in ('prompt', 'total', 'delayed'):
        want = sum(i['moments'].born_type[k] for i in ins) / len(ins)
        assert np.max(np.abs(bt[k] - want)) <= 4 * EPS * np.max(np.abs(want)), k
    mixed = uncertainty.ReplicaPool()
    mixed.add(ins[0], 'a')
    with pytest.raises(TFMDataError, match='differ in kind'):
        mixed.add(tfm.operator_inputs(reps[1], 'A'), 'b')


# ======================================== born_kernels reaches the flow operators

def test_flow_case_passes_born_kernels_to_every_flowing_operator(tmp_path, monkeypatch):
    """A flowing exports case (synthetic MSRE C2 replicas of
    tests/test_tfm_flow_cases.py, network B, no identity block) hands each
    primary's born_kernels to the flowing replica kernels ('resolved'; spied,
    the spy stops the run before any solve)."""
    TFC = _load('_tfm_flow_cases_for_h_p1c', ROOT / 'tests' / 'test_tfm_flow_cases.py')
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)
    exps = [TFC.P2.make_export(tmp_path, seed=s) for s in (901, 902, 903)]
    vr = TFC.write_volume_record(tmp_path / 'volumes', exps[0])
    for e in exps:
        TFC.pin_volume_record(e, vr)
    xp = {'exps': exps, 'vr': vr, 'meshes': exps[0].meshes}
    spec = {'volume_record': TFC.vrec(vr), 'network': TFC.net_b(xp['meshes']['C2'])}
    case = TFC.xcase(xp, flow_spec=spec, identity=False,
                     variants=[{'id': 'ind', 'born_kernels': 'independent'}],
                     edits=[lambda c: c['operator'].update(born_kernels='resolved')])
    p = write_case(tmp_path / 'flow.yaml', case)
    seen = []

    class Stop(Exception):
        pass

    def spy(*args, **kw):
        seen.append(kw.get('born_kernels', 'independent'))
        if len(seen) == 2:
            raise Stop
        raise TFMDataError('spy: no born-type tallies here')
    monkeypatch.setattr(run_tfm, '_flow_replica_kernels', spy)
    with pytest.raises((Stop, TFMDataError)):
        run_tfm.run(p)
    assert seen[0] == 'resolved'


def test_jackknife_pools_record_a_no_kernel_share_they_do_not_refuse(hx):
    """The leave-one-out and half pools of the jackknife are judged as the
    members are: a half whose pooled kernel misses elements carrying more
    than the bind's no-kernel share limit (a2 and a4 without (9..10, 9..10),
    about 4e-3 of the replica production) is recorded, not refused; the set
    itself covers them (a1, a3) and binds; the run exits 0."""
    ex = hx['bt']
    tmp = ex['tmp'] / 'wide_drop'
    tmp.mkdir()
    drop = [(9, 9), (9, 10), (10, 9), (10, 10)]
    ce = dict(ex['ce'],
              a2x=P7B3.make_ce(tmp, key='A', seed=712, wiggle=0.3, drop=drop, name='a2x'),
              a4x=P7B3.make_ce(tmp, key='A', seed=714, wiggle=-0.1, phase=0.3, drop=drop,
                               name='a4x'))
    exw = dict(ex, ce=ce)
    rc, man, z, _ = cached(ex, 'wide_drop', lambda t: h_case(
        exw, t, 'wide_drop', kset=('a1', 'a2x', 'a3', 'a4x'),
        opts={'kernel_term': 'jackknife'}))
    assert rc == 0, man and man.get('verification')
    pools = man['inputs']['fixed_source']['jackknife_pools']
    assert pools['half_ka2x+ka4x']['no_kernel_share_max'] > validate.NO_KERNEL_SHARE_MAX
    assert 'kernel_set_half_K' in z


def test_derived_slice_kappa_sets_the_pure_delay_threshold():
    """Derived delayed slices carry their own kappa into the two_moment
    kernel's pure-delay threshold (64 eps kappa): an element of the
    delayed-born group whose derived slice has c2 about 1e-9 and kappa about
    1e6 (prompt 1e6 x the difference) takes the delay form, where the
    type-level kappa (about 1e2) would give the gamma form; the resolved
    columns equal the independent operator on the slice with the slice's
    kappa (column identity) and differ with the type-level kappa."""
    nu, de, lam, mom = bt_system(101, derived=True)
    bt = mom.born_type
    d_, b_ = 1, 2
    for t in range(1, 7):
        dd = _mom(np.float64(1e-6), 1e-2, 1e-9)            # the slice's own difference / 6
        p_ = 1e6 * dd
        bt['prompt'][t, :, d_, b_] = p_
        bt['total'][t, :, d_, b_] = p_ + dd
    prompt, total = bt['prompt'].sum(axis=0), bt['total'].sum(axis=0)
    dd, kap = tfm.derive_delayed_moments(total, prompt)
    mom = tfm.MomentSet(prompt, dd, total, 'derived', kap)
    mom.born_type = bt
    sl = my_slice(mom, range(1, 7))
    m = sl['delayed'][:, d_, b_]
    c2 = m[0] * m[2] / m[1] ** 2 - 1.0
    assert 64 * EPS * kap[d_, b_] < abs(c2) <= 64 * EPS * sl['kappa'][d_, b_]
    kw = dict(grouping='pooled', kernel_policy='two_moment')
    res = tfm.TFMOperator.from_arrays(nu, de, lam, mom, born_kernels='resolved', **kw)
    fm, _, _ = filled_set(mom, range(1, 7))
    ref = tfm.TFMOperator.from_arrays(nu, de, lam, fm, **kw)
    wrong = tfm.MomentSet(fm.prompt, fm.delayed, fm.total, 'derived', mom.delayed_kappa)
    rw = tfm.TFMOperator.from_arrays(nu, de, lam, wrong, **kw)
    c = _cols(res, 1)
    s = 4e3j
    k = _dense(res.K(s))
    assert np.max(np.abs(k[:, c] - _dense(ref.K(s))[:, c])) <= 1e-15 * np.max(np.abs(k))
    kw_ = _dense(rw.K(s))[:, c]
    nz = kw_ != 0
    # entrywise: the delayed production from delayed-born births is small in K
    assert np.max(np.abs(k[:, c][nz] - kw_[nz]) / np.abs(kw_[nz])) > 1e-8


def test_pool_moment_sets_sums_the_born_type_moments():
    """pool_moment_sets of moment sets with born-type moments: the pooled
    born-type moments are the sums of the sets' (prompt, total, delayed),
    computed here; a set without them makes the pooled set carry none."""
    sets = [bt_system(s, n=3)[3] for s in (111, 112, 113)]
    out = tfm.pool_moment_sets(sets)
    for k in ('prompt', 'total', 'delayed'):
        want = sets[0].born_type[k] + sets[1].born_type[k] + sets[2].born_type[k]
        assert np.max(np.abs(out.born_type[k] - want)) <= 4 * EPS * np.max(np.abs(want)), k
    plain = tfm.MomentSet(sets[2].prompt, sets[2].delayed, sets[2].total)
    assert tfm.pool_moment_sets(sets[:2] + [plain]).born_type is None
    der = [bt_system(s, n=3, derived=True)[3] for s in (114, 115)]
    pd = tfm.pool_moment_sets(der)
    assert pd.born_type['delayed'] is None
    assert np.array_equal(pd.born_type['prompt'], der[0].born_type['prompt']
                          + der[1].born_type['prompt'])


def test_chunk_numerics_record_the_running_kernel_and_are_required(tmp_path, monkeypatch):
    """REV-e1810a4-01: a chunk manifest records the OpenBLAS kernel numpy runs
    on (msrnoise.synthesis._blas_kernel, never None where it is readable) and
    the rest of chunk_numerics; chunks run under different kernels (one
    reported as another here) do not merge; a merge of chunks that all lack
    the numerics block (N = 1) is refused (exit 2, nothing written)."""
    from msrnoise import synthesis
    kernel, why = synthesis._blas_kernel()
    if kernel is None:
        pytest.skip(f'OpenBLAS kernel not readable here: {why}')
    case = ROOT / 'configs' / 'tfm' / 'v9_fv_manufactured_flow_1g.yaml'
    d0 = tmp_path / 'c0'
    assert run_tfm.main([str(case), '--chunk', '0/1', '--output-dir', str(d0)]) == 0
    num = json.loads((d0 / run_tfm.CHUNK_MANIFEST).read_text())['numerics']
    assert num['blas_kernel'] == kernel and num == json.loads(json.dumps(
        run_tfm.chunk_numerics()))
    nn = _copy_chunk(d0, tmp_path / 'nonum', edit=lambda m: m.pop('numerics'))
    with pytest.raises(TFMDataError, match='different numerics'):
        run_tfm.run(case, merge=[nn])
    out = tmp_path / 'm_nonum'
    assert run_tfm.main([str(case), '--merge', str(nn), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()
    a = tmp_path / 'a0'
    assert run_tfm.main([str(case), '--chunk', '0/2', '--output-dir', str(a)]) == 0
    other = 'Haswell' if kernel != 'Haswell' else 'SkylakeX'
    monkeypatch.setattr(synthesis, '_blas_kernel', lambda: (other, None))
    b = tmp_path / 'a1'
    assert run_tfm.main([str(case), '--chunk', '1/2', '--output-dir', str(b)]) == 0
    assert json.loads((b / run_tfm.CHUNK_MANIFEST).read_text())['numerics'][
        'blas_kernel'] == other
    monkeypatch.undo()
    with pytest.raises(TFMDataError, match='different numerics'):
        run_tfm.run(case, merge=[a, b])
    out = tmp_path / 'm_mixed'
    assert run_tfm.main([str(case), '--merge', str(a), str(b), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()
