#!/usr/bin/env python
"""Recompute the printed numbers of the paper on transient fission matrices and compare them with the values that our own
runs gave.

    tfm_paper_numbers.py --work WORK --out OUT [--jobs N] [--reuse DIR ...] [--only PART ...]
    tfm_paper_numbers.py --work WORK --out OUT --write-expected FILE

WORK is the work directory of tools/tfm_rerun.py: WORK/<group>/seedNNN/export, or WORK/<group>/<set>/seedNNN/export, and
WORK/evaluate/<case>-<n>-seeds/result. OUT is a new directory for table.json (every number: printed, expected, computed,
limit, verdict), table.txt (the same as text), and parts/ (what was read from each run; a later call takes it with --reuse
instead of reading the matrices again).

The list of numbers is configs/tfm/paper_numbers.json, the expected values are in configs/tfm/expected_values.json. Classes:

  exact        the computed value must give the printed digits
  statistical  inside if |computed - expected| <= max(limit, tol), where expected may be shifted, see below; not judged where
               the runs are not as long as ours, where their scatter is unknown on both sides, as for a value that rests on one
               run, or where the error is not from the scatter of runs
  full only    compared only if every run of its groups is there with the full number of histories: within a factor 1.5,
               and a number of frequencies within 3
  reported     printed beside the value of the paper, never judged
  not rerun    not compared

Only runs as long as ours are judged. How many there are matters only for the values of the next paragraph. Several values move
with the length of a run: counts, a mean over the matrix elements that neutrons reached, and whatever holds the noise of one
run. So a statistical number or a kernel that rests
on a set with a run of another length, as after generate --scale 0.1, stands in the table beside our value, with the difference
and the standard errors of both, and is marked "not judged: shorter runs than ours" (or longer). A note names these sets. What
rests on other sets, whose runs are as long as ours, is judged. All sets of a group count for a number of that group.

The MSRE kernels above 100 rad/s, on both meshes, and the gains and angles between the meshes that take in these frequencies
are judged only with as many runs as ours. The element kernels of the MSRE take their shape, the second moment, from all
eigenvalue runs together. An element with few counts gets too small a second moment, so these values depend slightly on how
many runs are combined, which the scatter between runs does not show. With fewer runs they stand in the table like those of
shorter runs, marked "not judged: fewer runs than ours", and one note says why. The same holds for more runs than ours: with
twice as many the gain above 1000 rad/s would move by four times its limit. The shapes of the TRIGA kernels come from the
fixed-source runs, see below.

The limit comes from the scatter between runs. For a number that rests on one set of runs, n in our own set and m here, s and s'
are the standard deviations for one run, found by leaving out one run after another. Together they give

  S^2 = ((n - 1) s^2 + (m - 1) s'^2) / nu,   nu = n + m - 2,   limit = t S sqrt(1 / n + 1 / m),

and t is the value that Student's t with nu degrees of freedom exceeds, on either side, with a probability of 0.27 %: 3.1 for
nu = 59, 3 for many runs. So the other numbers are judged from one run on, and the limit falls with the number of runs: with
our 60 runs and m = 1, 2, 3, 4, and 20 it is about 3.2, 2.2, 1.85, 1.6, and 0.8 standard deviations of one run. A number that
rests on several sets of runs (the TRIGA kernels, and what follows from their operator, also rest on the four fixed-source
runs) adds the variances of the sets, and nu follows from their shares (Satterthwaite). A few numbers rest on one replica in
our own set; they take the scatter of the five runs of the mesh series, and the table names them.

A statistical number is not judged, and the table gives the reason, if a set that it rests on is missing here (for the TRIGA
kernels the fixed-source runs), if the runs of a set are not as long as ours, if its value depends on how many runs are
combined and there are not as many as ours, if it rests on one run on both sides, or if its error comes from the statistics
within the runs. table.json has the standard error of every number, its runs by set, and the degrees of freedom.

The number of fixed-source runs shifts some values, whatever the seeds. Late, slow neutrons are rare and score heavily, so the
mean time of a matrix element comes out low where few are counted, and no seed changes that: on the finer TRIGA mesh (R1) the
generation time and what follows from it are too small by a part that falls as one over the number of histories. If n runs are
in use here in place of our n0 = 4, a value is compared with

  expected + s (n0 / n - 1),

where s is the shift that half of our runs leave. The file of expected values has s for every such number and kernel value
(few_histories), measured with each of our four runs of 2e7 histories alone. With one or two runs the evaluation uses the first
alone, and the shift is 3 s; with three it is s / 3. The table has our value, the shift, and their sum, which is compared. The
error of the shift adds to the variance above. With three runs the limit is also joined, as a root of a sum of squares, with
three times what the next term of the series, in 1 / n^2, would change.

Where the shift that a single run leaves is larger than 3 % of the limit with all of ours, it is known to 1 to 3 %, and to 7 to
9 % for three numbers (text.diffusion.matched.smallest, text.scalars.lifetime.triga, kernels.triga.angle.1000-10000). Smaller
shifts, all those of the coarser TRIGA mesh (A) among them, can be as uncertain as they are large, and do not matter. The shift
belongs to the source of our fixed-source runs: another one with as many histories gave a shift of the generation time that is
1.29 times smaller.

Some errors can pass. Edges of the time bins on R1 that are wrong by up to 2 % are mostly not found with any number of runs.

The default seeds are those of the paper. On a like machine with the same build and data the histories are then nearly ours, and
agreement shows that the setup is right, not that independent runs agree.

A few numbers are printed in the paper with a correction for the finite number of fixed-source histories. A rerun gives the
value without it, which is compared; the table adds what the paper prints.

The comparison passes if every exact number agrees, no more of the statistical ones are outside than one or 2 % of them,
whichever is more, and none of these lies beyond twice its limit; the kernels at 13 frequencies are held to the same rules by
themselves. A statistical number or a kernel that is not finite is far outside in every case, also where a finite one is not
judged. The line "judged" of the summary says how many of the statistical numbers were compared, so read it beside "passed".
If there was none, as with shorter runs only, that is not a pass: the last line is "nothing was judged", and the status is 1. A
full-only number outside is named but does not decide. Runs that are missing are named, and what they would give is left out. So
is a kernel result of the step evaluate that failed a check, or a number whose calculation ends with an error, and then the
comparison does not pass.

Exit status: 0 passed, 1 not passed or nothing judged (the table is written), 2 invalid input or an existing OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'src')]
NUMBERS = ROOT / 'configs' / 'tfm' / 'paper_numbers.json'
EXPECTED = ROOT / 'configs' / 'tfm' / 'expected_values.json'
NOT_JUDGED = 'not judged'
JUDGED = ('agrees', 'outside', 'far outside')
NUMBER_OUTSIDE, SHARE_OUTSIDE, FAR_OUTSIDE = 1, 0.02, 2.0         # the rule of the comparison
FACTOR_FULL, COUNT_FULL = 1.5, 3
TOL_K, TOL_REL = 2e-4, 1e-3
STATEPOINT = 'statepoint.150.h5'                  # kept by the runs that have no export
DAMAGED = (zipfile.BadZipFile, zlib.error, EOFError)       # what numpy raises for a damaged npz file


class InputError(Exception):
    """Invalid input; exit status 2."""


class Missing(Exception):
    """Runs that a number needs are not there."""


def need(ok, text):
    if not ok:
        raise InputError(text)


# A comparison that never crosses its line has no first frequency, and a selection can be empty. Then a function gives one of
# these texts in place of the number: the reason why these runs have none. It is printed, and nothing is judged.
NO_CROSSING = 'the difference of the meshes exceeds the band at no frequency'
NO_CROSSING_LOW = 'the difference of the meshes exceeds the band at no frequency up to 1000 rad/s'
NOT_TO_THE_END = 'there is no frequency from which it holds up to the highest one'
NO_CLAIM = 'the kernels are independent of the mesh, within the limits, not even at the lowest frequency'
NO_SLOW_BAND = 'the slow model is not within its limits at the lowest frequency'
NO_COLUMN = 'no bin has 200 delayed-born histories'
NO_ELEMENT = 'no element has a standard error below 10 %'


# ---------------------------------------------------------------- small statistics

STAND_IN = [math.nan, False]                       # what stands for an error that one run cannot give, and whether it was needed


def se(x):
    """Standard error of the mean. One run gives none: then STAND_IN takes its place, and evaluate_topic drops what depends on
    it, so that the values beside it are still computed."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        STAND_IN[1] = True
        return np.full(x.shape[1:], STAND_IN[0])[()]
    return x.std(axis=0, ddof=1) / math.sqrt(len(x))


def sd(x):
    return se(x) * math.sqrt(len(x))


def offset(a, b):
    """Relative difference of two means."""
    return np.mean(a) / np.mean(b) - 1.0


def offset_se(a, b):
    """Its uncertainty, the two standard errors taken as independent."""
    return math.hypot(se(a), se(b)) / np.mean(b)


def z_of(a, b):
    return (np.mean(a) - np.mean(b)) / math.hypot(se(a), se(b))


def paired_z(a, b):
    d = np.asarray(a) - np.asarray(b)
    return d.mean() / se(d)


def step(fine, coarse):
    """Relative change from one mesh to the other, run by run."""
    return np.asarray(fine) / np.asarray(coarse) - 1.0


def largest(x):
    return float(np.max(np.abs(x)))


def highest(values):
    """The highest of single values; NaN if one of them is NaN (`max` can drop it)."""
    return float(np.max(list(values)))


def lowest(values):
    """The lowest of single values; NaN if one of them is NaN (`min` can drop it)."""
    return float(np.min(list(values)))


# ---------------------------------------------------------------- fission matrices of one run

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def read_manifest(path):
    try:
        m = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
        (name, digest), = m['artifacts_sha256'].items()
        m['statepoint_metadata']['seed']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise InputError(f'{path}: no readable manifest.json of an export ({type(exc).__name__}: {exc})') from exc
    return m, path / name, digest


def run_facts(path, exported):
    """(seed, active histories, sha256 of the results) of one run: of its export, or of its statepoint without one."""
    if exported:
        m, _, digest = read_manifest(path)
        n = m.get('histories')
        need(isinstance(n, (int, float)) and n > 0, f'{path}: the manifest does not say how many active histories the run has')
        return m['statepoint_metadata']['seed'], n, digest
    file = path / STATEPOINT
    try:
        import h5py
    except ImportError as exc:
        raise InputError(f'the package h5py is not installed; it reads {file}') from exc
    try:
        with h5py.File(file, 'r') as f:
            seed, particles, batches, inactive = (int(f[k][()]) for k in ('seed', 'n_particles', 'n_batches', 'n_inactive'))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise InputError(f'{file} is not a statepoint that can be read ({type(exc).__name__}: {exc})') from exc
    return seed, particles * (batches - inactive), sha256(file)


def open_arrays(path):
    """The arrays of an export, after a check of the sha256 that its manifest names."""
    m, npz, digest = read_manifest(path)
    need(npz.is_file() and sha256(npz) == digest, f'{npz} is gone or not the file that its manifest names')
    return m, np.load(npz, allow_pickle=False)


def importance_curve(g, r1, r0, born=None):
    """Weights p = 1^T G^m for m = 0, 1, ... until they no longer change. Returns p, the eigenvalue k, and the generation time
    with the weights of 5 and 10 generations relative to the converged one; with ``born`` = (mask, w)
    also the fraction of w in the mask with the weights of 11 generations relative to the converged one."""
    p, seen, back = np.ones(g.shape[0]), {}, g.T.copy()
    late = {}
    for m in range(20000):
        seen[m] = p @ r1 / (p @ r0) if m <= 10 else None
        if born is not None and m == 11:
            late[m] = (p * born[1])[born[0]].sum() / (p @ born[1])
        q = back @ p
        k = q.sum() / p.sum()
        q = q / q.max()
        if m > 11 and np.abs(q - p).max() < 1e-14:
            p = q
            break
        p = q
    last = p @ r1 / (p @ r0)
    out = {'after_5': seen[5] / last - 1, 'after_10': seen[10] / last - 1}
    if born is not None:
        out['beta_after_10'] = late[11] / ((p * born[1])[born[0]].sum() / (p @ born[1])) - 1
    return p, float(k), last / k, out


def blind_time(m0, m1_rows):
    """Generation time of a matrix without birth types: m0[d, b] neutrons produced in d by those born in b, and the row sums
    of the first moment. G = m0/s with s the fraction born in b."""
    r0 = m0.sum(axis=1)
    on = r0 > 0
    g = m0[np.ix_(on, on)] / (r0[on] / r0.sum())
    p, k, lam, out = importance_curve(g, m1_rows[on], r0[on])
    return {'time': lam, 'k': k, **out}


def by_type(nu, late):
    """prod[i, j, d, b]: neutrons of type i (0 prompt, else a delayed family) produced in d by neutrons of type j born in b."""
    prod = np.empty((late.shape[3] + 1, *nu.shape))
    prod[0] = np.clip(nu - late.sum(axis=3), 0.0, None)
    prod[1:] = np.moveaxis(late, 3, 0)
    return prod


def grouped(prod, groups):
    """The matrix G over the states (group, bin) with births, its states, and the state fractions."""
    n = prod.shape[2]
    total = np.array([[prod[np.ix_(gi, gj)].sum(axis=(0, 1)) for gj in groups] for gi in groups])   # (G, G, d, b)
    m = total.transpose(0, 2, 1, 3).reshape(len(groups) * n, -1)
    made = m.sum(axis=1)
    on = made > 0
    births = made / made.sum()
    return m[np.ix_(on, on)] / births[on], on, births


def spread_over_bins(value, on, groups, n):
    """A vector over the states as [type, bin], every type with the value of its group, zero where a state is absent."""
    full = np.zeros(on.size)
    full[on] = value
    full = full.reshape(len(groups), n)
    out = np.zeros((sum(map(len, groups)), n))
    for g, members in enumerate(groups):
        out[members] = full[g]
    return out


def matrix_parameters(prod, rows, groups):
    """Delayed fractions and generation time of one run; ``rows`` = (2, type, bin), production and first moment by bin."""
    n = prod.shape[2]
    g, on, births = grouped(prod, groups)
    active = spread_over_bins(np.ones(on.sum()), on, groups, n) > 0
    made = np.einsum('ijdb,jb->id', prod, active.astype(float))                       # type, bin
    r0, r1 = (np.array([rows[m][gi].sum(axis=0) for gi in groups]).reshape(-1)[on] for m in (0, 1))
    family = np.zeros(on.size, dtype=bool)
    if len(groups) == 2:
        family[n:] = True
    born = np.array([made[gi].sum(axis=0) for gi in groups]).reshape(-1)[on]
    p, k, lam, out = importance_curve(g, r1, r0, (family[on], born) if len(groups) == 2 else None)
    w = spread_over_bins(p, on, groups, n)
    weighted = (w * made).sum(axis=1)
    out.update(k=k, time=lam, beta_f=(weighted[1:] / weighted.sum()).tolist(),
               beta=float(weighted[1:].sum() / weighted.sum()))
    return out, w, made, births.reshape(len(groups), n)


def importance_factors(w, made):
    """Mean importance of delayed-born over prompt-born births, and its two factors: where they are born, and how much more
    a delayed-born neutron counts in the same bin."""
    prompt, late = made[0], made[1:].sum(axis=0)
    base = (w[0] * prompt).sum() / prompt.sum()
    ratio = (w[1] * late).sum() / late.sum() / base
    place = (w[0] * late).sum() / late.sum() / base
    return {'ratio': ratio, 'location': place, 'same_bin': ratio / place, 'share': late.sum() / (prompt.sum() + late.sum())}


def variation(w, births, dims):
    """Mean relative change of the importance between adjacent bins, weighted by the births of the two; x (or r) runs
    fastest."""
    index = np.arange(int(np.prod(dims))).reshape(dims[::-1])
    top = bottom = 0.0
    for axis in range(len(dims)):
        a = np.moveaxis(index, axis, 0)
        i, j = a[:-1].ravel(), a[1:].ravel()
        on = (w[i] > 0) & (w[j] > 0)
        i, j = i[on], j[on]
        weight = 0.5 * (births[i] + births[j])
        top += (np.abs(w[i] - w[j]) / (0.5 * (w[i] + w[j])) * weight).sum()
        bottom += weight.sum()
    return top / bottom


def ifp(z):
    """Kinetics parameters by iterated fission probability of one run."""
    n, k = float(z['ifp_denom_mean']), float(z['k_combined_mean'])
    out = {'k': k, 'time': float(z['ifp_time_num_mean']) / (n * k), 'beta': float(z['ifp_beta_num_mean']) / n}
    if 'ifp_beta_num_by_family_mean' in z.files:
        f = z['ifp_beta_num_by_family_mean']
        out['beta_f'] = (out['beta'] * f / f.sum()).tolist()
        out['decay'] = [float(x) for x in z['decay_constant_per_s']]
    return out


def reference_root(rho, time, beta_f, decay):
    """Growth rate of point kinetics after a reactivity step rho below prompt critical."""
    from scipy.optimize import brentq
    beta_f, decay = np.asarray(beta_f), np.asarray(decay)

    def f(s):
        return s * time + float(np.sum(beta_f * s / (s + decay))) - rho
    return brentq(f, 0.0, 1e6, xtol=1e-15, rtol=1e-13, maxiter=500)


def growth_model(prod, mean_time, groups, decay):
    """The matrix model of a step: prompt production with exponential element times, delayed production by family."""
    n = prod.shape[2]
    total = grouped(prod, groups)
    on, births = total[1], total[2]
    s = births[on]
    size, blocks = len(groups) * n, []
    for i in range(prod.shape[0]):
        m = np.zeros((size, size))
        g = next(k for k, members in enumerate(groups) if i in members)
        for h, members in enumerate(groups):
            m[g * n:(g + 1) * n, h * n:(h + 1) * n] = prod[i, members].sum(axis=0)
        blocks.append(m[np.ix_(on, on)] / s)
    times = np.tile(mean_time, (len(groups), len(groups)))[np.ix_(on, on)]
    return {'prompt': blocks[0], 'late': np.array(blocks[1:]), 'times': times, 'decay': np.asarray(decay)}


def largest_eigenvalue(a, start=None):
    """Largest eigenvalue of a nonnegative matrix with its two vectors (power iteration)."""
    x = np.ones(a.shape[0]) if start is None else start[0]
    y = np.ones(a.shape[0]) if start is None else start[1]
    k_old = 0.0
    for _ in range(20000):
        x, y = a @ x, y @ a
        x, y = x / x.max(), y / y.max()
        k = y @ (a @ x) / (y @ x)
        if abs(k / k_old - 1 if k_old else 1) < 1e-15:
            break
        k_old = k
    return float(k), (x, y)


def growth_rate(model, rho, start):
    """Growth rate s at which the largest eigenvalue of K(s)/(k (1 - rho)) is one: Newton steps with the derivative from
    the two eigenvectors."""
    def matrix(s):
        h = model['decay'] / (model['decay'] + s)
        return model['prompt'] / (1 + s * model['times']) + np.tensordot(h, model['late'], axes=1)

    def slope(s):
        h = -model['decay'] / (model['decay'] + s) ** 2
        return (-model['prompt'] * model['times'] / (1 + s * model['times']) ** 2
                + np.tensordot(h, model['late'], axes=1))
    k0, vectors = largest_eigenvalue(matrix(0.0))
    s = start
    for _ in range(60):
        k, vectors = largest_eigenvalue(matrix(s), vectors)
        x, y = vectors
        new = s - (k / (k0 * (1 - rho)) - 1) * k0 * (1 - rho) * (y @ x) / (y @ (slope(s) @ x))
        if not new > 0:
            new = 0.5 * s
        if abs(new / s - 1) < 1e-12:
            return float(new)
        s = new
    raise InputError('the growth rate of a step did not converge')


# ---------------------------------------------------------------- what is kept of one run

MESHES = {'A': '', 'R1': 'r1_', 'R2': 'r2_', 'Ap': 'ap_', 'R3': 'r3_', 'C1': 'C1_', 'C2': 'C2_'}
GROUPS = {'blind': [list(range(7))], 'pooled': [[0], list(range(1, 7))], 'family': [[i] for i in range(7)]}


def mean_array(z, name):
    return np.asarray(z[name + '_mean'], dtype=float)


def type_rows(z, p):
    """Production and first moment by bin, prompt and by family: (2, 7, bins)."""
    prompt = mean_array(z, p + 'prompt_nu_fission_mom')[:2].sum(axis=2)
    late = (mean_array(z, p + 'delayed_nu_fission_mom')[:2].sum(axis=2) if p + 'delayed_nu_fission_mom_mean' in z.files
            else mean_array(z, p + 'delayed_nu_fission_rowmom')[:2])
    return np.concatenate([prompt[:, None], late.transpose(0, 2, 1)], axis=1)


def mesh_facts(m, z):
    """Bins and boxes of the meshes of an export, for the settings among the numbers."""
    out = {}
    for name, mesh in m['meshes'].items():
        p = MESHES[name]
        facts = {'bins': [int(x) for x in z[p + 'mesh_dims']] if p + 'mesh_dims' in z.files else [mesh['n_bins']]}
        if p + 'mesh_lower_left' in z.files:
            lo, up = z[p + 'mesh_lower_left'], z[p + 'mesh_upper_right']
            facts.update(lower=lo.tolist(), upper=up.tolist(),
                         size=float((np.prod(up - lo) / np.prod(facts['bins'])) ** (1 / 3)))
        out[name] = facts
    return out


def beta_with_columns(prod, columns):
    """Delayed fraction, prompt and delayed births apart, with the columns of the delayed-born neutrons from fixed-source
    runs on mesh C2, whose production is taken per birth and averaged."""
    n = prod.shape[2]
    births = np.array([prod[0].sum(axis=(0, 2)), prod[1:].sum(axis=(0, 1, 3))]) / prod.sum()
    born = np.array([prod[:, 0], prod[:, 1:].sum(axis=1)])                                      # group, type, d, b
    per_birth = np.divide(born, births[:, None, None], out=np.zeros_like(born), where=births[:, None, None] > 0)
    if columns:
        per_birth[1] = 0.0
        for path in columns:
            _, z = open_arrays(path)
            share = z['C2_source_share']
            on = share > 0
            of_type = np.concatenate([mean_array(z, 'C2_prompt_nu_fission')[None],
                                      np.moveaxis(mean_array(z, 'C2_delayed_nu_fission'), 2, 0)])
            per_birth[1][:, :, on] += of_type[:, :, on] / share[on] / len(columns)
    rows = np.array([per_birth[:, 0], per_birth[:, 1:].sum(axis=1)])                            # to, from, d, b
    _, (x, y) = largest_eigenvalue(rows.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n))
    x, y = x.reshape(2, n), y.reshape(2, n)
    made = [y[min(i, 1)] @ (per_birth[0, i] @ x[0] + per_birth[1, i] @ x[1]) for i in range(prod.shape[0])]
    return float(sum(made[1:]) / sum(made))


def reduce_production(path, extra):
    """One run with matrices by birth type: the replicas of the TRIGA (``extra``: the delayed fraction that turns dollars
    into a reactivity step) and of the MSRE (``extra``: the exports with columns of delayed-born neutrons, if there)."""
    m, z = open_arrays(path)
    out = {'ifp': ifp(z), 'meshes': mesh_facts(m, z), 'histories': m['histories']}
    for mesh in m['meshes']:
        p, rec = MESHES[mesh], {}
        prod = by_type(mean_array(z, p + 'bt_nu_fission'), mean_array(z, p + 'bt_delayed_nu_fission'))
        rows = type_rows(z, p)
        for name, groups in GROUPS.items():
            rec[name], w, made, births = matrix_parameters(prod, rows, groups)
            if name == 'pooled':
                rec['importance'] = importance_factors(w, made)
                rec['variation'] = variation(w[0], made.sum(axis=0), out['meshes'][mesh]['bins'])
        by_birth = prod.sum(axis=(0, 2, 3)) / (prod.sum(axis=(1, 2, 3)) / prod.sum())
        rec['production_per_birth'] = by_birth.tolist()
        family_births = prod[1:].sum(axis=(1, 3)) / prod.sum() * m['histories']                # family, bin
        rec['births_of_a_family_in_a_bin'] = float(np.median(family_births[family_births > 0]))
        if mesh == 'C2' and extra:
            rec['beta_own_columns'], rec['beta_fixed_columns'] = (beta_with_columns(prod, c) for c in ((), extra))
        if mesh == 'A':
            m0 = mean_array(z, 'nu_fission_mom')[0]
            on = m0.sum(axis=1) > 0
            m0 = m0[np.ix_(on, on)]
            rec['joint'] = largest_eigenvalue(m0)[0]
            rec['conditional'] = largest_eigenvalue(m0 / (m0.sum(axis=1) / m0.sum()))[0]
        if mesh == 'R1':
            t = mean_array(z, p + 'prompt_nu_fission_mom')
            times = np.divide(t[1], t[0], out=np.zeros_like(t[0]), where=t[0] > 0)
            ref = out['ifp']
            step_beta = out['step_beta'] = extra
            for name in ('blind', 'pooled'):
                model = growth_model(prod, times, GROUPS[name], ref['decay'])
                for dollars in ('0.5', '0.8'):
                    rho = float(dollars) * step_beta
                    root = reference_root(rho, ref['time'], ref['beta_f'], ref['decay'])
                    rec[name]['growth_' + dollars] = growth_rate(model, rho, root) / root - 1
        out[mesh] = rec
    if 'r1_nu_fission_mom_mean' in z.files:
        for name, a in (('all', mean_array(z, 'r1_nu_fission_mom')), ('prompt', z['r1_bt_nu_fission_mom_mean'][0])):
            out['moments_' + name] = [float(a[0].sum()), float(a[1].sum())]
    return out


def reduce_series(path, _):
    """One run of the mesh series, or of the single replica: generation times without birth types."""
    m, z = open_arrays(path)
    out = {'ifp': ifp(z), 'meshes': mesh_facts(m, z)}
    for mesh in m['meshes']:
        p = MESHES[mesh]
        if p + 'nu_fission_mom_mean' in z.files:
            a = mean_array(z, p + 'nu_fission_mom')
            m0, rows = a[0], a.sum(axis=2)
        else:
            m0, rows = mean_array(z, p + 'nu_fission'), mean_array(z, p + 'nu_fission_rowmom')
        out[mesh] = blind_time(m0, rows[1])
        if mesh == 'A':
            total = rows.sum(axis=1)
            out[mesh]['unweighted'] = total[1] / (out[mesh]['k'] * total[0])
            out[mesh]['second_moment'] = 2 * total[0] * total[2] / (2 * total[1] ** 2) - 1
            out[mesh]['flux_over_production'] = mean_array(z, 'inverse_velocity').sum() / total[0]
    return out


def reduce_birth_types(path, _):
    """One run of the mesh series with the absorption by birth type."""
    m, z = open_arrays(path)
    a = mean_array(z, 'bt_absorption_mom').sum(axis=(2, 3))
    prod = by_type(mean_array(z, 'r1_bt_nu_fission'), mean_array(z, 'r1_bt_delayed_nu_fission'))
    return {'ifp': ifp(z), 'meshes': mesh_facts(m, z), 'absorption_time': (a[:, 1] / a[:, 0]).tolist(),
            'R1': matrix_parameters(prod, type_rows(z, 'r1_'), GROUPS['pooled'])[0]}


def reduce_scalars(path, _):
    return {'ifp': ifp(open_arrays(path)[1])}


def reduce_histogram(path, _):
    """One fixed-source run with time bins: its mean time, over the whole model and on the mesh, and what comes 1 ms after
    the birth and later."""
    m, z = open_arrays(path)
    g, a = mean_array(z, 'global_moments'), mean_array(z, 'M')
    late = z['edges_B_s'][:-1] >= 1e-3 * (1 - 1e-9)
    by_bin = mean_array(z, 'time_bin_moments_B')
    return {'mean_time': float(g[1] / g[0]), 'matrix_mean_time': float(a[1].sum() / a[0].sum()), 'histories': m['histories'],
            'late_production': float(by_bin[0][late].sum() / by_bin[0].sum()),
            'late_first_moment': float(by_bin[1][late].sum() / by_bin[1].sum()),
            'time_bins': len(z['edges_A_s']) - 1, 'last_edge': float(z['edges_A_s'][-1])}


def beyond(w, limit):
    """Whether a frequency lies above a limit that is itself on the grid."""
    return w > limit * (1 + 1e-9)


class Case:
    """The result of one kernel case of the step `evaluate`: arrays by replica, cut to the replicas in use."""

    def __init__(self, path):
        import re
        try:
            self.m = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
            self.z = np.load(path / 'tfm_kernel.npz', allow_pickle=False)
            self.seeds = np.array([int(re.search(r'seed(\d+)', r['label'])[1]) for r in self.m['replicas']])
            self.modes, self.detectors = ([x['id'] for x in self.m['axes'][a]] for a in ('modes', 'detectors'))
            values = [*self.m['parameters'].values(), *(x['per_replica'] for x in self.m['reporting']['wp5']['scalars'].values())]
        except (OSError, ValueError, KeyError, TypeError, *DAMAGED) as exc:
            raise InputError(f'{path} does not hold the result of a kernel case ({type(exc).__name__}: {exc})') from exc
        self.keep, self.run_left_out, self.w, self.store = np.arange(len(self.seeds)), None, self.z['omega'], {'K': self.z['K']}
        need({len(x) for x in (*values, self.store['K'])} == {len(self.seeds)},
             f'{path} names {len(self.seeds)} replicas and does not hold as many values of each kind')
        self.blank_above = None                   # see without_kernels
        self.changes, self.coarse = {}, None      # for one fixed-source run left out: see fixed_source_changes, coarse_kernels

    def without_seed(self, seed):
        out = object.__new__(Case)
        out.__dict__.update(self.__dict__, keep=self.keep[self.seeds[self.keep] != seed])
        return out

    def without_run(self, index):
        """The kernels, and what follows from the operator, with the pooled element kernels of the other fixed-source runs."""
        out = object.__new__(Case)
        out.__dict__.update(self.__dict__, run_left_out=index)
        return out

    def without_kernels(self, above):
        """The case with no number in place of its kernels above a frequency, on both meshes."""
        out = object.__new__(Case)
        out.__dict__.update(self.__dict__, blank_above=above)
        return out

    @property
    def shapes_from_pooled_runs(self):
        """Whether the shape of the element kernels, their second moment, comes from the eigenvalue runs together."""
        return not self.fixed_source_runs and self.m.get('shape_source') != 'own'

    @property
    def fixed_source_runs(self):
        """Fixed-source runs whose element kernels are used: with one or two, the first alone."""
        if 'kernel_set_loo_K' in self.z.files:
            return self.z['kernel_set_loo_K'].shape[0]
        return int(bool((self.m.get('inputs') or {}).get('fixed_source')))

    def raw(self, name):
        if name not in self.z.files:
            raise Missing(f'three fixed-source runs or more (no {name})')
        if name not in self.store:
            self.store[name] = self.z[name]
        if self.blank_above is None or name not in ('K', 'cross_mesh_K'):
            return self.store[name]
        return np.where(beyond(self.w, self.blank_above)[:, None, None], math.nan, self.store[name])

    def by_run(self, name):
        return self.raw(name)[self.keep]

    def pairs(self, name):
        """[replica, frequency, births or production, nu or src] of an array with all modes and detectors."""
        if name == 'K' and self.run_left_out is not None:
            a = self.raw(name) * math.nan if self.fixed_source_runs == 1 else self.raw('kernel_set_loo_K')[self.run_left_out]
        else:
            a = self.raw(name)
        a = a[self.keep]
        return a[:, :, [self.detectors.index(d) for d in ('births', 'production')]][
            ..., [self.modes.index(x) for x in ('nu', 'src')]]

    def on_pairs(self, name):
        """The same of an array [frequency, detector, mode]."""
        return self.raw(name)[:, [self.detectors.index(d) for d in ('births', 'production')]][
            ..., [self.modes.index(x) for x in ('nu', 'src')]]

    def coarse_kernels(self):
        """The kernels on the coarser mesh that these are compared with, from the same fixed-source runs."""
        if self.run_left_out is None or self.coarse is None:
            return self.by_run('cross_mesh_K')
        other = object.__new__(Case)
        other.__dict__.update(self.coarse.__dict__, keep=self.keep, run_left_out=self.run_left_out)
        return other.pairs('K')

    def changed(self, name):
        """What a value of every replica changes by when the fixed-source run is left out; not a number where that is unknown,
        as for the only run."""
        if self.run_left_out is None or name not in (*OF_FIXED_SOURCE, *LAST_BIN):
            return 0.0
        return self.changes[name][self.run_left_out] if name in self.changes else math.nan

    def error_of_runs(self, name):
        """Standard error of the mean of a value of the operator, from the fixed-source runs alone."""
        change = np.array(self.changes.get(name, ()))
        return se(change) * (len(change) - 1) if self.fixed_source_runs else 0.0

    def scalar(self, name):
        return np.array(self.m['reporting']['wp5']['scalars'][name]['per_replica'])[self.keep] + self.changed(name)

    def operator(self, name, variant='primary'):
        return np.array([r['parameters']['operator'][name] for r in self.m['parameters'][variant]])[self.keep] + (
            self.changed('Lambda_c_op_s') if name == 'Lambda_c_s' else 0.0)

    def change_by_birth_types(self):
        """Of the generation time, by replica. A fixed-source run is taken to move the time with and without birth types alike,
        so its scatter does not matter here."""
        every = self.without_run(None)
        return every.operator('Lambda_c_s') - every.operator('Lambda_c_s', 'born_independent')

    def last_time_bin(self, name):
        """'mass_share_at_and_above', 'first_moment_share_at_and_above', or 'O3': the lifetime without that bin over the full
        one."""
        x = self.m['reporting']['wp5']['overflow_sensitivity']
        return np.array((x['ratio_to_l_eff_s'][name] if name == 'O3' else x[name])['per_replica'])[self.keep] + self.changed(name)

    def pooled(self, name):
        s = self.m['reporting']['statistics']['scalars'][name]
        return s['pooled'] / s['replicas']['mean'] - 1

    def between(self, low, high):
        return (self.w >= low * (1 - 1e-9)) & (self.w <= high * (1 + 1e-9))

    def at(self, w):
        i = int(np.argmin(np.abs(np.log(self.w / w))))
        need(abs(self.w[i] / w - 1) < 0.01, f'{w} rad/s is not in the grid')
        return i


class Runs:
    """What was read: values by set and seed, the kernel cases, and the parts made from several runs."""

    def __init__(self, records, cases, parts, histories=None):
        self.records, self.cases, self.parts, self.histories = records, cases, parts, histories or {}

    def seeds(self, name):
        if not self.records.get(name):
            raise Missing(name)
        return sorted(self.records[name])

    def col(self, name, *keys, seeds=None):
        out = []
        for seed in (seeds or self.seeds(name)):
            if seed not in self.records.get(name, {}):
                raise Missing(f'seed {seed} of {name}')
            x = self.records[name][seed]
            for key in keys:
                x = x[key]
            out.append(x)
        return np.array(out)

    def run(self, name, seed=1):
        if seed not in self.records.get(name, {}):
            raise Missing(f'seed {seed} of {name}')
        return self.records[name][seed]

    def both(self, a, b):
        """Seeds that two sets share: the same histories."""
        out = sorted(set(self.seeds(a)) & set(self.seeds(b)))
        if not out:
            raise Missing(f'a seed in both {a} and {b}')
        return out

    def case(self, name):
        if name not in self.cases:
            raise Missing(f'evaluate {name}')
        if not len(self.cases[name].keep):
            raise Missing(f'a replica of evaluate {name}')
        return self.cases[name]

    def part(self, name):
        if name not in self.parts:
            raise Missing(name)
        return self.parts[name]

    def without(self, names, seed):
        """The runs less one seed in each of the sets (and in the kernel cases made from the first set)."""
        records = {n: ({s: v for s, v in r.items() if s != seed} if n in names else r) for n, r in self.records.items()}
        cases = {n: c.without_seed(seed) if CASE_SET[n] in names else c for n, c in self.cases.items()}
        return Runs(records, cases, self.parts, self.histories)

    def without_fixed_source_run(self, index):
        return Runs(self.records, {k: c.without_run(index) if c.fixed_source_runs else c for k, c in self.cases.items()},
                    self.parts, self.histories)


CASE_SET = {'triga_A': 'triga', 'triga_R1': 'triga', 'msre_C1': 'msre', 'msre_C2': 'msre'}
# Sets whose runs with one seed have the same histories: they are left out together for the standard errors.
SAME_HISTORIES = [('triga', 'triga-five-generations'), ('msre',), ('triga-mesh-series/mesh-r2', 'triga-mesh-series/birth-types'),
                  ('triga-fixed-source',), ('triga-random-sites',), ('msre-second-salt',),
                  ('msre-columns-and-time-bins/time-bins',), ('one-speed/box',)]


# ---------------------------------------------------------------- the numbers, by topic

TOPICS = []


def topic(*groups, statistical=True):
    """Register a function that returns {id: value}. ``groups``: run groups that it needs."""
    def register(f):
        TOPICS.append((f, groups, statistical))
        return f
    return register


REACTORS = (('triga', 'triga_', ('R1', 'A')), ('msre', 'msre_', ('C2', 'C1')))


def both_offsets(d, name, mesh, grouping, q):
    a, b = d.col(name, mesh, grouping, q), d.col(name, 'ifp', q)
    return 100 * offset(a, b), 100 * offset_se(a, b), z_of(a, b)


def beta_table(d, name, prefix, meshes):
    out, tag = {}, name
    ref = d.col(name, 'ifp', 'beta')
    out[f'beta.ifp.{tag}'], out[f'beta.ifp.{tag}.standard_error'] = ref.mean(), se(ref)
    for mesh in meshes:
        where = prefix + mesh
        for kind in ('blind', 'pooled'):
            x, u, z = both_offsets(d, name, mesh, kind, 'beta')
            out.update({f'beta.{kind}.{where}': d.col(name, mesh, kind, 'beta').mean(),
                        f'beta.{kind}.difference.{where}': x, f'beta.{kind}.difference.uncertainty.{where}': u})
            if kind == 'pooled':
                out[f'beta.pooled.z.{where}'] = abs(z)
        out[f'beta.importance_ratio.{where}'] = d.col(name, mesh, 'importance', 'ratio').mean()
    fine = prefix + meshes[0]
    out[f'abstract.beta_blind_deficit.{tag}'] = -out[f'beta.blind.difference.{fine}']
    out[f'abstract.beta_pooled_bound.{tag}'] = abs(out[f'beta.pooled.difference.{fine}'])
    out[f'abstract.beta_pooled_uncertainty.{tag}'] = out[f'beta.pooled.difference.uncertainty.{fine}']
    out[f'text.beta.blind.z.{fine}'] = abs(both_offsets(d, name, meshes[0], 'blind', 'beta')[2])
    out[f'{tag}.k'], out[f'{tag}.k.standard_error'] = (f(d.col(name, 'ifp', 'k')) for f in (np.mean, se))
    out[f'{tag}.delayed_births'] = 100 * d.col(name, meshes[0], 'importance', 'share').mean()
    # the factors of the delayed fraction, on the fine mesh
    share, blind = (d.col(name, meshes[0], *k) for k in (('importance', 'share'), ('blind', 'beta')))
    r, place = (d.col(name, meshes[0], 'importance', k) for k in ('ratio', 'location'))
    same, f0 = d.col(name, meshes[0], 'importance', 'same_bin'), share.mean()
    at_sites = blind.mean() / f0
    out.update({f'text.importance.ratio.{fine}': r.mean(), f'text.importance.location.{fine}': place.mean(),
                f'text.importance.location.{fine}.standard_deviation': sd(place),
                f'text.importance.same_bin.{fine}': same.mean(),
                f'text.importance.same_bin.{fine}.standard_deviation': sd(same),
                f'text.importance.blind_at_delayed_sites.{fine}': at_sites,
                f'text.importance.beta_ratio.{fine}': r.mean() / ((1 + f0 * (r.mean() - 1)) * at_sites),
                f'text.source_importance.{fine}':
                    (1 - d.col(name, meshes[0], 'pooled', 'beta').mean()) / (1 - f0) - 1})
    for mesh in meshes:
        out[f'text.importance.variation.{prefix}{mesh}'] = d.col(name, mesh, 'variation').mean()
    x = d.col(name, meshes[0], 'family', 'beta').mean() / d.col(name, meshes[0], 'pooled', 'beta').mean() - 1
    out[f'text.beta.pooled_against_family.{fine}'] = abs(x)
    return out


# The delayed families (1 to 6) with the fewest and the most fission neutrons per birth in our own runs. They are taken in every
# set of runs: the lowest of six means that scatter would fall with fewer runs, and the highest rise.
EXTREME_FAMILY = {'lowest': 4, 'highest': 6}


@topic('triga')
def triga_beta(d):
    out = beta_table(d, 'triga', 'triga_', ('R1', 'A'))
    for k in ('beta_blind_deficit', 'beta_pooled_bound'):
        out[f'highlights.{k}.triga'] = out[f'abstract.{k}.triga']
    share = d.col('triga', 'R1', 'importance', 'share').mean()
    histories = d.col('triga', 'histories').mean()
    out.update({'triga.delayed_histories': share * histories, 'triga.prompt_histories': (1 - share) * histories,
                'triga.single_family.births': np.median(d.col('triga', 'R1', 'births_of_a_family_in_a_bin')),
                'text.beta.delayed_share': share,
                'text.beta.blind_over_share': 100 * abs(d.col('triga', 'R1', 'blind', 'beta').mean() / share - 1),
                'text.joint_matrix.eigenvalue': d.col('triga', 'A', 'joint').mean(),
                'text.conditional_matrix.eigenvalue': d.col('triga', 'A', 'conditional').mean()})
    s = 100 * step(d.col('triga', 'R1', 'pooled', 'beta'), d.col('triga', 'A', 'pooled', 'beta'))
    out['text.beta.step_A_to_R1'], out['text.beta.step_A_to_R1.standard_error'] = s.mean(), se(s)
    per_birth = d.col('triga', 'R1', 'production_per_birth').mean(axis=0)
    out['text.production_per_birth.prompt'] = per_birth[0]
    out.update({f'text.production_per_birth.delayed.{x}': per_birth[family] for x, family in EXTREME_FAMILY.items()})
    for dollars in ('0.5', '0.8'):
        for kind in ('blind', 'pooled'):
            x = 100 * d.col('triga', 'R1', kind, 'growth_' + dollars)
            out[f'text.inhour.{dollars}.{kind}'], out[f'text.inhour.{dollars}.{kind}.standard_error'] = x.mean(), se(x)
    return out


@topic('msre')
def msre_beta(d):
    return beta_table(d, 'msre', 'msre_', ('C2', 'C1'))


def family_values(d, name, mesh, grouping):
    """Relative differences, z, and the relative standard errors of the six families."""
    a, b = d.col(name, mesh, grouping, 'beta_f'), d.col(name, 'ifp', 'beta_f')
    ea, eb = se(a), se(b)
    a, b = a.mean(axis=0), b.mean(axis=0)
    return a / b - 1, (a - b) / np.hypot(ea, eb), ea / a, eb / b


@topic('triga')
def triga_families(d):
    x, z, _, _ = family_values(d, 'triga', 'R1', 'pooled')
    out = {f'text.beta.family_{i + 1}.z.triga_R1': z[i] for i in range(6)}
    out.update({'text.beta.family_3.difference.triga_R1': 100 * x[2], 'text.beta.families_within_two': int((abs(z) < 2).sum()),
                'text.beta.family.largest_z.triga_R1': largest(family_values(d, 'triga', 'R1', 'family')[1])})
    return out


@topic('msre')
def msre_families(d):
    x, z, _, _ = family_values(d, 'msre', 'C2', 'pooled')
    return {'text.beta.family_1.difference.msre_C2': 100 * x[0], 'text.beta.family_1.z.msre_C2': z[0],
            'text.beta.family.largest_z.msre_C2': largest(z)}


@topic('triga', 'msre', statistical=False)
def both_families(d):
    r1, c2 = (family_values(d, n, m, 'family') for n, m in (('triga', 'R1'), ('msre', 'C2')))
    u = [2 * both_offsets(d, n, m, 'pooled', 'beta')[1] for n, m in (('triga', 'R1'), ('msre', 'C2'))]
    return {'text.beta.family.standard_error.ifp': 100 * highest((r1[3].max(), c2[3].max())),
            'text.beta.family.standard_error.matrices': 100 * highest((r1[2].max(), c2[2].max())), 'text.beta.resolution': highest(u)}


@topic('triga')
def triga_time(d):
    ref, out = d.col('triga', 'ifp', 'time'), {}
    out['time.ifp.triga'] = out['text.generation_time.about'] = ref.mean()
    for mesh in ('A', 'R1'):
        x, u, z = both_offsets(d, 'triga', mesh, 'blind', 'time')
        out.update({f'time.offset.{mesh}': x, f'time.offset.{mesh}.uncertainty': u, f'text.time.offset.{mesh}.z': z})
    out['abstract.time_excess.triga_A'] = out['highlights.time_excess.triga_A'] = out['time.offset.A']
    out['highlights.time_excess.triga_R1'] = out['time.offset.R1']
    s = 100 * step(d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'A', 'blind', 'time'))
    out['time.step.R1_from_A'], out['time.step.R1_from_A.standard_error'] = s.mean(), se(s)
    out['time.pooled_over_blind'] = highest(abs(offset(d.col('triga', m, 'pooled', 'time'), d.col('triga', m, 'blind', 'time')))
                                            for m in ('A', 'R1'))
    # prompt decay constant
    k, beta, time = (d.col('triga', 'ifp', q) for q in ('k', 'beta', 'time'))
    rho = 1 - 1 / k
    base = (rho - beta) / time
    out['text.decay.ifp'] = base.mean()
    for tag, mesh, kind in (('R1', 'R1', 'pooled'), ('R1_blind', 'R1', 'blind'), ('A', 'A', 'pooled')):
        x = (rho - d.col('triga', mesh, kind, 'beta')) / d.col('triga', mesh, kind, 'time')
        out.update({f'text.decay.{tag}': x.mean(), f'text.decay.{tag}.difference': 100 * offset(x, base),
                    f'text.decay.{tag}.paired_z': paired_z(x, base)})
        if tag == 'R1':
            b, t = d.col('triga', 'R1', 'pooled', 'beta').mean(), d.col('triga', 'R1', 'pooled', 'time').mean()
            out.update({'text.decay.R1.standard_error': highest((se(x), se(base))), 'text.decay.R1.z': z_of(x, base),
                        'text.decay.R1.part.beta': 100 * abs((rho.mean() - b) / (rho.mean() - beta.mean()) - 1),
                        'text.decay.R1.part.generation_time': 100 * abs(time.mean() / t - 1)})
    return out


@topic('msre')
def msre_time(d):
    ref = d.col('msre', 'ifp', 'time')
    out = {'text.time.msre.ifp': ref.mean(), 'text.limits.msre.k': d.col('msre', 'ifp', 'k').mean(),
           'text.truncation.msre_C2': 100 * d.col('msre', 'C2', 'blind', 'after_10').mean()}
    for mesh in ('C1', 'C2'):
        x, u, z = both_offsets(d, 'msre', mesh, 'pooled', 'time')
        a, name = d.col('msre', mesh, 'pooled', 'time'), f'text.time.msre_{mesh}'
        out.update({name: a.mean(), f'{name}.difference': x, f'{name}.difference.uncertainty': u, f'{name}.z': z,
                    f'{name}.paired_z': paired_z(a, ref)})
    out['abstract.time_deficit.msre'] = -out['text.time.msre_C2.difference']
    out['text.discussion.time.msre_C2'] = out['text.time.msre_C2.difference']
    out['text.discussion.time.msre_C2.uncertainty'] = out['text.time.msre_C2.difference.uncertainty']
    out['text.conclusions.time.msre_C1'] = -out['text.time.msre_C1.difference']
    s = 100 * step(d.col('msre', 'C2', 'pooled', 'time'), d.col('msre', 'C1', 'pooled', 'time'))
    out['text.time.msre.step_C1_to_C2'], out['text.time.msre.step_C1_to_C2.standard_error'] = s.mean(), se(s)
    return out


SERIES, TYPES, SINGLE = 'triga-mesh-series/mesh-r2', 'triga-mesh-series/birth-types', 'triga-single-replica'


@topic('triga-mesh-series')
def series(d):
    t = {m: d.col(SERIES, m, 'time') for m in ('A', 'R1', 'R2')}
    fine, coarse = 100 * step(t['R2'], t['R1']), 100 * step(t['R1'], t['A'])
    ref = d.col(SERIES, 'ifp', 'time')
    a5, a10 = (d.col(SERIES, 'R2', k).mean() for k in ('after_5', 'after_10'))
    return {'time.step.R2_from_R1': fine.mean(), 'time.step.R2_from_R1.standard_error': se(fine),
            'time.step.R2_from_R1.standard_deviation': sd(fine),
            'text.time.step_R1_to_R2.over_standard_error': abs(fine.mean()) / se(fine),
            'text.time.step_A_to_R1.series': coarse.mean(), 'text.time.step_A_to_R1.series.standard_error': se(coarse),
            'text.time.ifp.replica_spread': 100 * sd(ref) / ref.mean(),
            'text.series.second_moment': d.col(SERIES, 'A', 'second_moment').mean(),
            'text.truncation.R2': 100 * a10, 'text.truncation.lower': 100 * a10,
            'text.truncation.step.matrices': 100 * ((1 + a5) / (1 + a10) - 1)}


@topic('triga-mesh-series')
def series_first_seed(d):
    one = d.run(SERIES)
    return {'text.truncation.R2.one_replica': 100 * one['R2']['after_10'],
            'text.time.unweighted': one['A']['unweighted'] / one['ifp']['time'],
            'text.time.inverse_velocity': one['A']['flux_over_production'] / one['ifp']['time']}


@topic('triga-mesh-series')
def absorption_times(d):
    t = 1e6 * d.col(TYPES, 'absorption_time', seeds=[1])[0]
    return {'text.absorption_time.prompt': t[0], 'text.absorption_time.delayed.lowest': t[1:].min(),
            'text.absorption_time.delayed.highest': t[1:].max()}


@topic('triga', 'triga-mesh-series')
def anchored(d):
    """Offsets of the mesh R2 and of the converged reference: the offset of R1 of the long runs times the paired step."""
    a, b = d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'ifp', 'time')
    s = step(d.col(SERIES, 'R2', 'time'), d.col(SERIES, 'R1', 'time'))
    x1, u1, c = offset(a, b), offset_se(a, b), d.col(SERIES, 'R2', 'after_10').mean()
    x2 = (1 + x1) * (1 + s.mean()) - 1
    out = {'time.offset.R2': 100 * x2, 'text.time.converged.R1.lower': 100 * ((1 + x1) * (1 + c) - 1),
           'text.time.converged.R2.lower': 100 * ((1 + x2) * (1 + c) - 1)}
    out['abstract.time_excess.triga_R2'] = out['highlights.time_excess.triga_R2'] = out['time.offset.R2']
    out['abstract.time_excess_converged.triga_R2'] = out['text.time.converged.R2.lower']
    s60 = 100 * step(d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'A', 'blind', 'time'))
    s5 = 100 * step(d.col(SERIES, 'R1', 'time'), d.col(SERIES, 'A', 'time'))
    out['text.time.step_A_to_R1.difference'] = s60.mean() - s5.mean()
    if len(s) > 1:
        from scipy.stats import t as student
        u2 = math.hypot(u1, se(s))
        z = abs(s60.mean() - s5.mean()) / math.hypot(se(s60), se(s5))
        out.update({'time.offset.R2.uncertainty': 100 * u2, 'abstract.time_excess.triga_R2.uncertainty': 100 * u2,
                    'text.time.offset.R2.z': x2 / u2, 'time.offset.A_prime.uncertainty': 100 * math.hypot(u1, sd(s)),
                    'time.offset.R3.uncertainty': 100 * math.hypot(u2, sd(s)),
                    'text.time.step_A_to_R1.z': z, 'text.time.step_A_to_R1.p': 2 * student.sf(z, len(s5) - 1)})
    return out


@topic('triga-single-replica')
def single(d):
    r = d.run(SINGLE)
    return {'time.step.A_prime_from_R1': 100 * (r['Ap']['time'] / r['R1']['time'] - 1),
            'text.truncation.R3': 100 * r['R3']['after_10']}


@topic('triga', 'triga-single-replica')
def anchored_single(d):
    r = d.run(SINGLE)
    x1 = offset(d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'ifp', 'time'))
    return {'time.offset.A_prime': 100 * ((1 + x1) * r['Ap']['time'] / r['R1']['time'] - 1)}


@topic('triga-mesh-series', 'triga-single-replica')
def last_step(d):
    r = d.run(SINGLE)
    return {'time.step.R3_from_R2': 100 * (r['R3']['time'] / d.col(SERIES, 'R2', 'time', seeds=[1])[0] - 1)}


def offset_r3(d):
    a, b = d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'ifp', 'time')
    s = step(d.col(SERIES, 'R2', 'time'), d.col(SERIES, 'R1', 'time')).mean()
    last = d.run(SINGLE)['R3']['time'] / d.col(SERIES, 'R2', 'time', seeds=[1])[0]
    return (1 + offset(a, b)) * (1 + s) * last - 1


@topic('triga', 'triga-mesh-series', 'triga-single-replica')
def anchored_last(d):
    x, c = offset_r3(d), d.col(SERIES, 'R2', 'after_10').mean()
    return {'time.offset.R3': 100 * x, 'text.time.remaining': 100 * x,
            'text.time.converged.R3.lower': 100 * ((1 + x) * (1 + c) - 1)}


def late(d, name='triga'):
    seeds = [s for s in d.seeds(name) if s > 20]
    if not seeds:
        raise Missing('seeds 21 to 60 of triga')
    return seeds


@topic('triga')
def truncation_long(d):
    late_ = late(d)
    first = [s for s in late_ if s <= 25]
    out = {'text.truncation.R1': 100 * d.col('triga', 'R1', 'blind', 'after_10', seeds=late_).mean()}
    if first:
        out['text.truncation.beta.R1'] = 100 * d.col('triga', 'R1', 'pooled', 'beta_after_10', seeds=first).mean()
    return out


def scaled_truncation(d):
    """The excess after ten generations by the matrices on R2, times the ratio of the measured step from ten to five
    generations over that of the matrices; and its standard error."""
    seeds = d.both('triga', 'triga-five-generations')
    x = step(d.col('triga-five-generations', 'ifp', 'time', seeds=seeds), d.col('triga', 'ifp', 'time', seeds=seeds))
    a5, a10 = (d.col(SERIES, 'R2', k).mean() for k in ('after_5', 'after_10'))
    return a10 / (a5 - a10) * x.mean(), a10 / (a5 - a10) * se(x) if len(x) > 1 else None, x


@topic('triga', 'triga-five-generations')
def truncation_step(d):
    seeds = d.both('triga', 'triga-five-generations')
    x = 100 * step(d.col('triga-five-generations', 'ifp', 'time', seeds=seeds), d.col('triga', 'ifp', 'time', seeds=seeds))
    return {'text.truncation.step.runs': x.mean(), 'text.truncation.step.runs.standard_error': se(x)}


@topic('triga', 'triga-five-generations', 'triga-mesh-series')
def truncation_scaled(d):
    t, u, _ = scaled_truncation(d)
    x1 = offset(d.col('triga', 'R1', 'blind', 'time'), d.col('triga', 'ifp', 'time'))
    x2 = (1 + x1) * (1 + step(d.col(SERIES, 'R2', 'time'), d.col(SERIES, 'R1', 'time')).mean()) - 1
    return {'text.truncation.scaled': 100 * t, 'text.truncation.scaled.standard_error': None if u is None else 100 * u,
            'text.truncation.upper': 100 * t, 'text.time.converged.R1.upper': 100 * ((1 + x1) * (1 + t) - 1),
            'text.time.converged.R2.upper': 100 * ((1 + x2) * (1 + t) - 1)}


@topic('triga', 'triga-five-generations', 'triga-mesh-series', 'triga-single-replica')
def truncation_last(d):
    return {'text.time.converged.R3.upper': 100 * ((1 + offset_r3(d)) * (1 + scaled_truncation(d)[0]) - 1)}


# ---------------------------------------------------------------- the kernels K(omega)

DECADES = [('0.01-0.1', 1e-2, 1e-1), ('0.1-1', 1e-1, 1), ('1-10', 1, 10), ('10-100', 10, 100), ('100-1000', 100, 1000),
           ('1000-10000', 1000, 1e4)]


def mesh_ratio(c):
    """Mean kernel on the coarser mesh over that on the finer mesh: [frequency, births or production, nu or src]."""
    return c.coarse_kernels().mean(axis=0) / c.pairs('K').mean(axis=0)


def kernel_table(c, tag, band):
    q, out = mesh_ratio(c), {}
    half = c.on_pairs('stats_band_rel_half_width')
    for name, low, high in DECADES:
        on = c.between(low, high)
        if band:
            out[f'kernels.{tag}.band.{name}'] = 100 * half[on].max()
            out[f'kernels.{tag}.ratio.{name}'] = (np.abs(q - 1) / half)[on].max()
        else:
            out[f'kernels.{tag}.gain.{name}'] = 100 * largest(np.abs(q[on]) - 1)
            out[f'kernels.{tag}.angle.{name}'] = largest(np.angle(q[on]))
    return out


@topic('triga', 'triga-fixed-source')
def triga_kernels(d):
    c = d.case('triga_R1')
    out, q = kernel_table(c, 'triga', False), mesh_ratio(c)
    fine, coarse = c.scalar('Lambda_c_op_s').mean(), d.case('triga_A').scalar('Lambda_c_op_s').mean()
    beta = c.scalar('beta_op').mean()
    out.update({'text.mesh.gain.triga': 100 * largest(np.abs(q[c.between(100, 1e4)]) - 1), 'text.mesh.corner': beta / fine,
                'text.mesh.generation_time': 100 * (coarse / fine - 1), 'text.mesh.generation_time.A': coarse,
                'text.mesh.generation_time.R1': fine})
    for tag, w in (('39.8', 39.81), ('50.1', 50.12)):
        i = c.at(w)
        w = c.w[i]
        out[f'text.mesh.phase.{tag}'] = largest(np.angle(q[i]))
        out[f'text.mesh.phase.{tag}.first_order'] = w / beta / (1 + (w * fine / beta) ** 2) * (coarse - fine)
    return out


@topic('msre')
def msre_kernels(d):
    c = d.case('msre_C2')
    q = mesh_ratio(c)
    return {**kernel_table(c, 'msre', False), 'text.claim.msre.gain': largest(np.abs(q) - 1),
            'text.claim.msre.phase': largest(np.angle(q))}


@topic('triga', 'triga-fixed-source', statistical=False)
def triga_band(d):
    c = d.case('triga_R1')
    q, half = mesh_ratio(c), c.on_pairs('stats_band_rel_half_width')
    ratio, out = np.abs(q - 1) / half, kernel_table(c, 'triga', True)
    column = [out[f'kernels.triga.ratio.{name}'] for name, _, _ in DECADES]
    low, high = c.between(0, 10), c.between(100, 1e4)
    by_frequency = ratio.max(axis=(1, 2))
    out.update({'abstract.mesh_over_band.triga': lowest(column), 'abstract.mesh_over_band.triga.every_frequency': by_frequency.min(),
                'text.mesh.ratio.triga.below_10.lowest': by_frequency[low].min(),
                'text.mesh.ratio.triga.below_10.highest': by_frequency[low].max(),
                'text.mesh.ratio.triga.above_100.lowest': by_frequency[high].min(),
                'text.mesh.ratio.triga.above_100.highest': by_frequency[high].max()})
    # the band of every detector and mode, and its parts
    rel, terms = c.raw('stats_band_rel_half_width'), c.raw('stats_band_se_ker_over_se_rep')
    k = np.abs(c.raw('stats_K_mean'))
    below, above = c.w < 100 * (1 - 1e-9), c.w > 1000 * (1 + 1e-9)
    for tag, on in (('low', c.w <= 100 * (1 + 1e-9)), ('middle', (c.w > 100 * (1 + 1e-9)) & ~above), ('high', above)):
        out[f'text.band.{tag}'] = 100 * rel[on].max()
    for tag, on in (('low', below), ('middle', c.between(100, 1000)), ('high', above)):
        out[f'text.band.kernel_term.{tag}'] = terms[on].max()
    pair = c.on_pairs('stats_K_mean')
    out['text.band.linear_term'] = (np.abs(c.on_pairs('stats_band_sys_half_width')) / np.abs(pair)).max()
    single_, loo = c.raw('stats_band_kernel_K_mean').mean(axis=0), c.raw('kernel_set_loo_K_mean')
    out['text.band.bias.pooled'] = (np.abs(c.raw('stats_K_mean') - single_) / k)[:, :2][..., pair_modes(c)].max()
    bias = (len(loo) - 1) * np.abs(loo.mean(axis=0) - c.raw('stats_K_mean')) / k
    bias, width = bias[:, :2][..., pair_modes(c)], rel[:, :2][..., pair_modes(c)]
    for tag, on in (('low', c.w <= 10 * (1 + 1e-9)), ('middle', c.between(10, 100)), ('high', c.between(100, 1e4))):
        out[f'text.band.bias.{tag}'], out[f'text.band.bias.{tag}.over_half_width'] = bias[on].max(), (bias / width)[on].max()
    claimed = c.raw('claim_claimed')
    run = int(np.argmin(claimed)) if not claimed.all() else len(claimed)              # the range from the lowest frequency
    out.update({'text.claim.triga.highest': c.w[run - 1] if run else NO_CLAIM, 'text.claim.triga.points': int(claimed.sum())})
    return out


def pair_modes(c):
    return [c.modes.index('nu'), c.modes.index('src')]


@topic('msre', statistical=False)
def msre_band(d):
    c = d.case('msre_C2')
    ratio = np.abs(mesh_ratio(c) - 1) / c.on_pairs('stats_band_rel_half_width')
    out = kernel_table(c, 'msre', True)
    each = (ratio > 1).any(axis=(1, 2))
    over, low = c.w[each], c.w <= 1000 * (1 + 1e-9)                       # the count belongs to what lies beyond
    out['text.mesh.msre.above.count'] = int((over >= 1000 * (1 - 1e-9)).sum())
    first = over[0] if len(over) else NO_CROSSING
    out['text.mesh.msre.frequencies.1'] = first
    out['text.mesh.msre.frequencies.2'] = first if not len(over) else NO_CROSSING_LOW
    if (each & low).any():
        i = int(np.argmax(each))
        while i + 1 < len(each) and (each & low)[i + 1]:
            i += 1
        out['text.mesh.msre.frequencies.2'] = c.w[i]
    return out


def from_there_up(w, on):
    """The frequency from which ``on`` holds for every one up to the highest, or a text."""
    off = np.flatnonzero(~on)
    first = off[-1] + 1 if len(off) else 0
    return w[first] if first < len(w) else NOT_TO_THE_END


@topic('msre', statistical=False)
def msre_without_bias(d):
    """The bias of the replica means, and how the meshes differ without it: by the kernels of the matrices pooled over the
    replicas, less the bias that leaving out one replica after another finds in these. The statistical part of the band is two
    standard errors of the replica mean."""
    c, coarse = d.case('msre_C2'), d.case('msre_C1')

    def free(x):
        return x.on_pairs('stats_K_pooled') - x.on_pairs('stats_K_jackknife_bias')

    def over_mean(x, y):
        return largest(y / x.on_pairs('stats_K_mean'))
    moved = {n: over_mean(x, x.on_pairs('stats_K_pooled') - x.on_pairs('stats_K_mean')) for n, x in (('C2', c), ('C1', coarse))}
    added, own = c.on_pairs('stats_band_sys_half_width'), c.on_pairs('stats_band_stat_half_width')
    q = free(coarse) / free(c)
    ratio = np.abs(q - 1) * np.abs(c.on_pairs('stats_K_mean')) / own
    out = {'text.msre_bias.mean.C2': moved['C2'], 'text.msre_bias.mean.C1': moved['C1'], 'text.limits.msre_bias': 100 * moved['C2'],
           'text.msre_bias.pooled': highest(over_mean(x, x.on_pairs('stats_K_jackknife_bias')) for x in (c, coarse)),
           'text.band.linear_term.msre.half_from': from_there_up(c.w, (added > own).all(axis=(1, 2))),
           'text.claim.msre.gain.without_bias': largest(np.abs(q) - 1), 'text.claim.msre.phase.without_bias': largest(np.angle(q)),
           'text.point_kinetics.ifp.msre_C2.without_bias':
               100 * largest(free(c)[:, 0, 1] / c.by_run('pk_ifp_K').mean(axis=0)[:, 0, 1] - 1),
           'text.time.mesh_msre_from': from_there_up(c.w, (ratio > 1).any(axis=(1, 2))),
           'text.conclusions.mesh.msre.gain': 100 * largest(np.abs(mesh_ratio(c)) - 1)}
    for name, low, high in DECADES[-2:]:
        on = c.between(low, high)
        out.update({f'text.mesh.msre.without_bias.gain.{name}': 100 * largest(np.abs(q[on]) - 1),
                    f'text.mesh.msre.without_bias.angle.{name}': largest(np.angle(q[on])),
                    f'text.mesh.msre.without_bias.ratio.{name}': ratio[on].max()})
    return out


def end_of_slow_model(c):
    """The highest frequency of the range, from the lowest on, in which the slow model is within its limits."""
    band = c.m['reporting']['wp5']['rapid_slow']['informative_band']['headline']['run_rad_s']
    return band[1] if band else NO_SLOW_BAND


def point_kinetics(c, weights=True):
    """The point-kinetics form of each replica with its own parameters, [replica, frequency, births or production,
    nu or src]. ``weights``: with the delayed share of the steady births apart from the delayed fraction."""
    decay = np.array(c.m['reporting']['pk']['parameters'][0]['tfm_own']['decay_constants_per_s'])
    beta, time = c.operator('beta_by_family'), c.operator('Lambda_c_s')
    s = 1j * c.w
    h = s[:, None] / (decay + s[:, None])                                                      # frequency, family
    slow = beta @ h.T
    low = s * time[:, None] + slow
    n0, f = 1 - slow, np.ones((len(time), 1))
    if weights:
        births = c.by_run('static_births_per_group_and_bin').sum(axis=(1, 2))
        share = c.by_run('static_precursors_per_bin').sum(axis=2) * decay / births[:, None]
        n0, f = 1 - share @ h.T, ((1 - beta.sum(axis=1)) / (1 - share.sum(axis=1)))[:, None]
    lag = 1 + s * time[:, None]
    return np.stack([np.stack([n0 * lag / low, 1 + f * n0 / low], axis=-1),
                     np.stack([lag / low, f / low], axis=-1)], axis=2)


def point_kinetics_values(c, tag):
    k, ref = c.pairs('K'), point_kinetics(c)
    low = c.w <= 10 * (1 + 1e-9)
    each, mean = np.abs(k / ref - 1), np.abs(k.mean(axis=0) / ref.mean(axis=0) - 1)
    plain = np.abs(k / point_kinetics(c, weights=False) - 1)
    other = c.by_run('pk_ifp_K').mean(axis=0)[:, 0, 1]
    return {f'text.point_kinetics.mean.{tag}': mean[low].max(), f'text.point_kinetics.worst.{tag}': each[:, low].max(),
            f'text.point_kinetics.lowest_frequency.{tag}': mean[0].max(), f'text.point_kinetics.one.{tag}': mean[c.at(1)].max(),
            f'text.point_kinetics.without_factors.{tag}': plain[:, low].max(),
            f'text.point_kinetics.ifp.{tag}': 100 * largest(k.mean(axis=0)[:, 0, 1] / other - 1)}


@topic('triga', 'triga-fixed-source', statistical=False)
def triga_point_kinetics(d):
    c = d.case('triga_R1')
    out = point_kinetics_values(c, 'triga_R1')
    s = c.m['reporting']['statistics']['scalars']
    decay = np.array(c.m['reporting']['pk']['parameters'][0]['tfm_own']['decay_constants_per_s'])
    i = c.at(1)
    w = 1j * c.w[i]
    beta, time = np.array([s[f'beta_op_family_{f}']['pooled'] for f in range(1, 7)]), s['Lambda_c_op_s']['pooled']
    ref = (1 + w * time) / (w * time + beta @ (w / (decay + w)))
    out['text.point_kinetics.pooled.triga_R1'] = abs(c.on_pairs('stats_K_pooled')[i, 1, 0] / ref - 1)
    out['text.slow_model.triga_R1'] = end_of_slow_model(c)
    return out


@topic('msre', statistical=False)
def msre_point_kinetics(d):
    c = d.case('msre_C2')
    return {**point_kinetics_values(c, 'msre_C2'),
            'text.slow_model.msre_C2': end_of_slow_model(c)}


@topic('triga', 'triga-fixed-source', 'msre', statistical=False)
def point_kinetics_limit(d):
    x = highest(np.abs(c.pairs('K') / point_kinetics(c) - 1)[:, c.w <= 10 * (1 + 1e-9)].max()
                for c in (d.case('triga_R1'), d.case('msre_C2')))
    return {'abstract.point_kinetics_limit': x, 'highlights.point_kinetics_limit': 100 * x}


SCALARS = {'k': 'k', 'k_prompt': 'k_p', 'beta_prompt_method': 'beta_prompt_method', 'beta': 'beta_op',
           'effective_lifetime': 'l_eff_s', 'generation_time_critical': 'Lambda_c_op_s', 'decay_prompt_method': 'alpha_rapid_per_s',
           'decay_matrices': 'alpha_pk_per_s'}
FIRST = {'k', 'k_prompt', 'beta_prompt_method', 'beta', 'decay_ifp'}              # no fixed-source run has a part in them


def scalar_table(c, tag, names):
    out = {f'scalars.{n}.{tag}': c.scalar(s).mean() for n, s in SCALARS.items() if n in names}
    if 'decay_ifp' in names:
        out[f'scalars.decay_ifp.{tag}'] = (c.scalar('alpha_ifp_per_s') / c.scalar('k')).mean()
    return out


def critical_ifp_time(d, c):
    """k times the generation time by iterated fission probability in every run of case c; k is the estimate of the run."""
    seeds = c.seeds[c.keep].tolist()
    return d.col('triga', 'ifp', 'k', seeds=seeds) * d.col('triga', 'ifp', 'time', seeds=seeds)


@topic('triga')
def triga_scalars(d):
    out = {}
    for mesh in ('A', 'R1'):
        c, tag = d.case('triga_' + mesh), 'triga_' + mesh
        out.update(scalar_table(c, tag, FIRST))
        out[f'text.scalars.k_over_k_prompt.{tag}'] = c.scalar('k_over_k_p').mean()
        # the low-frequency residue: the sum of beta_f/lambda_f and the generation time
        slow, time = c.operator('delay_part_s'), c.operator('Lambda_c_s')
        out[f'text.residue.over_generation_time.{mesh}'] = ((slow + time) / time).mean()
    out['text.residue.delayed_part'] = 100 * (slow / (slow + time)).mean()
    c = d.case('triga_R1')
    out['text.offset.ifp'] = critical_ifp_time(d, c).mean()
    return out


@topic('triga', statistical=False)
def pooled_against_mean(d):
    c = d.case('triga_R1')
    return {'triga.pooled_minus_mean.beta': abs(c.pooled('beta_p3')),
            'triga.pooled_minus_mean.generation_time': abs(c.pooled('Lambda_TFM_p3_s'))}


@topic('triga', 'triga-fixed-source')
def triga_lifetimes(d):
    out, ratio = {}, []
    for mesh in ('A', 'R1'):
        c, tag = d.case('triga_' + mesh), 'triga_' + mesh
        out.update(scalar_table(c, tag, set(SCALARS) - FIRST))
        ratio.append(abs(c.scalar('l_eff_over_Lambda_c_op').mean() - 1))
        out[f'text.scalars.lifetime_as_printed.{tag}'] = (c.scalar('l_eff_eq37_as_printed_s').mean() / c.scalar('l_eff_s').mean())
        change = c.change_by_birth_types()
        if c.fixed_source_runs:                                   # only its histograms have time bins, and depend on birth types
            out[f'text.born_type_kernels.{mesh}'], out[f'text.born_type_kernels.{mesh}.standard_error'] = change.mean(), se(change)
            for name, key in (('production', 'mass_share_at_and_above'), ('first_moment', 'first_moment_share_at_and_above')):
                out[f'time_bins.late.triga_{mesh}.{name}'] = 100 * c.last_time_bin(key).mean()
        ref = critical_ifp_time(d, c)
        time = c.scalar('Lambda_c_op_s')
        out[f'text.mesh.offset.{mesh}'] = 100 * offset(time, ref)
        if mesh == 'R1':
            own = c.scalar('Lambda_TFM_p3_s')
            u = c.error_of_runs('Lambda_c_op_s')
            out.update({'text.offset.binned': 100 * offset(time, ref),
                        'text.offset.z': (time.mean() - ref.mean()) / math.hypot(se(time), se(ref), u),
                        'text.offset.paired_z': (time - ref).mean() / math.hypot(se(time - ref), u),
                        'text.offset.shift': -100 * offset(c.scalar('Lambda_c_op_over_k_s'), own)})
            if c.fixed_source_runs:
                out['text.born_type_kernels.R1.relative'] = 100 * change.mean() / time.mean()
    out['text.scalars.lifetime.triga'] = 100 * highest(ratio)
    if 'time_bins.late.triga_R1.first_moment' in out:
        out['text.conclusions.first_moment.lowest'] = out['time_bins.late.triga_R1.first_moment']
    return out


def change_by_birth_type(c):
    """Largest change of the kernel by birth-type element kernels at any frequency, over the largest value of the kernel."""
    x, y = (c.pairs(name).mean(axis=0) for name in ('K', 'K_variant_born_independent'))
    return (np.abs(x - y).max(axis=0) / np.abs(x).max(axis=0)).max()


@topic('triga', 'triga-fixed-source', statistical=False)
def triga_birth_type_kernels(d):
    return {'text.born_type_kernels.R1.kernel': change_by_birth_type(d.case('triga_R1'))}


@topic('msre')
def msre_scalars(d):
    out, ratio = {}, []
    for mesh in ('C1', 'C2'):
        c, tag = d.case('msre_' + mesh), 'msre_' + mesh
        out.update(scalar_table(c, tag, set(SCALARS) | FIRST))
        ratio.append(abs(c.scalar('l_eff_over_Lambda_c_op').mean() - 1))
        out[f'text.scalars.lifetime_as_printed.{tag}'] = (c.scalar('l_eff_eq37_as_printed_s').mean() / c.scalar('l_eff_s').mean())
    out['text.scalars.k_over_k_prompt.msre'] = c.scalar('k_over_k_p').mean()
    out['text.scalars.lifetime.msre'] = 100 * highest(ratio)
    out['text.born_type_kernels.C2'] = c.change_by_birth_types().mean()
    out['text.born_type_kernels.C2.kernel'] = change_by_birth_type(c)
    return out


@topic('triga', 'msre')
def prompt_convention(d):
    return {'text.k_prompt_convention': 100 * highest(d.case(n).scalar('k_over_k_p').mean() - 1 for n in CASE_SET)}


@topic('triga', 'msre', statistical=False)
def prompt_method(d):
    a, b = (highest(largest(d.case(n).scalar(s)) for n in CASE_SET)
            for s in ('beta_prompt_method_over_beta_op_minus_1', 'k_over_k_p_times_one_minus_beta_op_minus_1'))
    return {'text.scalars.beta_agreement': a, 'text.conclusions.beta_prompt_method': 100 * a, 'text.scalars.k_identity': b}


# ---------------------------------------------------------------- fixed-source runs

@topic('msre', 'msre-columns-and-time-bins')
def first_salt_columns(d):
    """The delayed fraction of the MSRE runs with the columns of the fixed-source runs, mesh C2."""
    if 'beta_fixed_columns' not in next(iter(d.records.get('msre', {}).values()), {}).get('C2', {}):
        raise Missing(f'both runs of {COLUMNS}')
    own, fixed = (d.col('msre', 'C2', f'beta_{n}_columns') for n in ('own', 'fixed'))
    ref = d.col('msre', 'ifp', 'beta')
    lower = -100 * step(fixed, own)                 # the same histories: run by run
    return {'columns.first_salt.lowering': lower.mean(), 'columns.first_salt.lowering.standard_error': se(lower),
            'columns.first_salt.beta': fixed.mean(),
            'columns.first_salt.difference': -100 * offset(fixed, ref),
            'columns.first_salt.difference.uncertainty': 100 * offset_se(fixed, ref)}


@topic('msre-columns-and-time-bins')
def late_births_msre(d):
    a, b = (100 * d.col('msre-columns-and-time-bins/time-bins', f'late_{x}').mean() for x in ('production', 'first_moment'))
    return {'time_bins.late.msre.production': a, 'time_bins.late.msre.first_moment': b, 'text.conclusions.first_moment.highest': b}


@topic('triga', 'triga-fixed-source', 'msre-second-salt', 'msre-columns-and-time-bins')
def open_bins(d):
    """Effective lifetime without the content of the last time bin, over the full one: the range over the four meshes."""
    ratio = [d.part(f'_open_bin.{mesh}')[0] for mesh in ('C2', 'C1')]
    for name in ('triga_A', 'triga_R1'):
        ratio.append(d.case(name).last_time_bin('O3').mean())
    low, high = lowest(ratio), highest(ratio)
    return {'time_bins.open_bin.lowest': low, 'time_bins.open_bin.highest': high,
            'text.conclusions.open_bin.lowest': 100 * (1 - high), 'text.conclusions.open_bin.highest': 100 * (1 - low)}


@topic('triga', 'triga-fixed-source')
def source_offset(d):
    """Mean time of the prompt-born births: each fixed-source run against the five replicas that gave its sites."""
    x = []
    for seed in d.seeds('triga-fixed-source'):
        first = 5 * (seed - 801) + 1
        m0, m1 = d.col('triga', 'moments_prompt', seeds=list(range(first, first + 5))).sum(axis=0)
        x.append(d.records['triga-fixed-source'][seed]['mean_time'] / (m1 / m0) - 1)
    out = {'text.offset.runs': 100 * np.mean(x)}
    if len(x) > 1:
        from scipy.stats import t as student
        out.update({'text.offset.runs.t': np.mean(x) / se(x),
                    'text.offset.runs.limit': 100 * (abs(np.mean(x)) + student.ppf(0.975, len(x) - 1) * se(x))})
    return out


@topic('triga', 'triga-random-sites')
def random_sites(d):
    ref = d.col('triga', 'moments_all')
    ref = ref[:, 1] / ref[:, 0]
    x = d.col('triga-random-sites', 'matrix_mean_time') / ref.mean() - 1
    out = {'text.offset.random': -100 * x.mean()}
    if len(x) > 1:
        out['text.offset.random.t'] = x.mean() / math.hypot(se(x), se(ref) / ref.mean())
    return out


@topic('msre-second-salt')
def second_salt(d):
    k = d.col('msre-second-salt', 'ifp', 'k')
    return {'msre_second_salt.k': k.mean(), 'msre_second_salt.k.standard_error': se(k)}


# ---------------------------------------------------------------- settings and expected values

def first(d, name, *keys):
    """A value that every run of a set has alike."""
    x = d.records.get(name) or {}
    if not x:
        raise Missing(name)
    x = x[min(x)]
    for key in keys:
        x = x[key]
    return x


def mesh_settings(d):
    out = {}
    for name, tag, mesh in (('triga', 'A', 'A'), ('triga', 'R1', 'R1'), (SERIES, 'R2', 'R2'), (SINGLE, 'A_prime', 'Ap'),
                            (SINGLE, 'R3', 'R3')):
        try:
            f = first(d, name, 'meshes', mesh)
        except Missing:
            continue
        for axis, n in zip('xyz', f['bins']):
            out[f'time.mesh.{tag}.bins_{axis}'] = out[f'mesh.{tag}.bins.{"xyz".index(axis) + 1}'] = n
        out[f'time.mesh.{tag}.bin_size'] = f['size']
        lo, up = f['lower'], f['upper']
        out.update({f'mesh.{tag}.box.{i}': x for i, x in enumerate((lo[0], up[0], lo[2], up[2]), 1)})
        if tag == 'R2':
            out['abstract.bin_size.R2'] = f['size']
    return out


def plan_settings(sets):
    """What configs/tfm/rerun.yaml says about the runs."""
    out = {}
    for tag, name in (('triga', 'triga'), ('msre', 'msre'), ('mesh_series', SERIES), ('triga_fixed_source', 'triga-fixed-source'),
                      ('one_speed', 'one-speed/box')):
        s, seeds = sets[name].spec, sets[name].seeds
        out.update({f'{tag}.seeds.1': seeds[0], f'{tag}.seeds.2': seeds[-1], f'{tag}.particles': s['particles'],
                    f'{tag}.batches': s['batches'], f'{tag}.inactive': s.get('inactive', 0),
                    f'{tag}.active_histories': histories(sets[name]), f'{tag}.histories': histories(sets[name])})
    count = {n: len(s.seeds) for n, s in sets.items()}
    s = sets['msre-second-salt'].spec
    out.update({
        'abstract.replicas.many': count['triga'], 'abstract.replicas.series': count[SERIES], 'time.replicas.A': count['triga'],
        'time.replicas.R1': count['triga'], 'time.replicas.R2': count[SERIES], 'time.replicas.A_prime': count[SINGLE],
        'time.replicas.R3': count[SINGLE], 'mesh_series.replicas': count[SERIES],
        'triga_fixed_source.runs': count['triga-fixed-source'],
        'msre_second_salt.replicas': count['msre-second-salt'], 'text.truncation.replicas': count['triga-five-generations'],
        'text.offset.random.runs': count['triga-random-sites'], 'columns.seeds': count['msre-columns-and-time-bins/columns'],
        'time_bins.seeds': count['msre-columns-and-time-bins/time-bins'], 'msre_second_salt.particles': s['particles'],
        'msre_second_salt.batches.1': s['inactive'], 'msre_second_salt.batches.2': s['batches'] - s['inactive'],
        'columns.histories': histories(sets['msre-columns-and-time-bins/columns']),
        'time_bins.histories': histories(sets['msre-columns-and-time-bins/time-bins']),
        'one_speed_box.active_histories': histories(sets['one-speed/box']),
        'one_speed_slab.active_histories': histories(sets['one-speed/slab']), 'text.one_speed.replicas': count['one-speed/box'],
        'statistics.replicas.1': count['triga'], 'statistics.replicas.2': count[SERIES],
        'statistics.replicas.3': count['triga-five-generations'], 'text.degrees_of_freedom': count['triga'] - 1,
        'text.one_speed_box.degrees_of_freedom': count['one-speed/box'] - 1,
        'text.offset.runs.degrees_of_freedom': count['triga-fixed-source'] - 1,
        'text.offset.random.degrees_of_freedom': count['triga-random-sites'] - 1,
        'text.time.step_A_to_R1.degrees_of_freedom': count[SERIES] - 1})
    from scipy.stats import t as student
    out['text.band.coverage'] = 100 * (1 - 2 * student.sf(2, count['triga-fixed-source'] - 1))
    return out


def histories(s):
    return s.spec['particles'] * (s.spec['batches'] - s.spec.get('inactive', 0))


# ---------------------------------------------------------------- reading a work directory

READER = 1                                          # to be raised when a reduce_ function changes
REDUCE = {'triga': reduce_production, 'msre': reduce_production, SERIES: reduce_series, TYPES: reduce_birth_types,
          SINGLE: reduce_series, 'triga-five-generations': reduce_scalars, 'triga-fixed-source': reduce_histogram,
          'triga-random-sites': reduce_histogram, 'msre-second-salt': reduce_scalars,
          'msre-columns-and-time-bins/time-bins': reduce_histogram}
COLUMNS = 'msre-columns-and-time-bins/columns'
MESH_OF_EXPORT = {'triga-fixed-source': 'R1', 'triga-earlier-fixed-source': 'R1', 'triga-random-sites': 'R1',
                  'msre-columns-and-time-bins/time-bins': 'C2'}


def export_name(s):
    mesh = MESH_OF_EXPORT.get(s.path)
    return f'export_{mesh}' if mesh else 'export'


def plain(x):
    """Numbers and lists that JSON takes."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return float(x) if isinstance(x, np.floating) else x


def write_new(path, text):
    """Write under another name first: a file that is there is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'{path} exists')
    unfinished = path.with_name(path.name + '.unfinished')
    unfinished.write_text(text, encoding='utf-8')
    unfinished.replace(path)


def reduce_one(job):
    name, seed, path, extra = job
    try:
        return name, seed, plain(REDUCE[name](path, extra)), None
    except (InputError, KeyError, ValueError, OSError, *DAMAGED) as exc:
        return name, seed, None, f'{path}: {type(exc).__name__}: {exc}'


def earlier(reuse, file, key):
    for folder in reuse:
        path = folder / 'parts' / file
        if path.is_file():
            try:
                old = json.loads(path.read_text(encoding='utf-8'))
                its_key, values = old['key'], old['values']
            except (ValueError, KeyError, TypeError) as exc:
                raise InputError(f'{path} is not complete ({type(exc).__name__}: {exc}); remove it, and its numbers are '
                                 'computed again') from exc
            if its_key == key:
                return values
    return None


def read_runs(work, sets, out, reuse, only, jobs):
    """The values of every run that is there, and what is not there: {set: {seed: values}}, notes, whether every run of a
    group is there with all its histories, the active histories of a run of each set (None: not alike), and {set: how the
    length of its runs differs from ours}, as SHORTER."""
    from tfm_rerun import PARTIAL, run_dir
    records, todo, notes, complete, keys, each, lengths = {}, [], [], {}, {}, {}, {}
    beta_of_step = None
    s = sets[COLUMNS]
    columns = [run_dir(work, s, seed) / 'export' for seed in s.seeds]
    columns = columns if all((p / 'manifest.json').is_file() for p in columns) else []
    for name, s in sets.items():
        there, full, partial = [], True, []
        for seed in s.seeds:
            path = run_dir(work, s, seed) / export_name(s) if s.exports else run_dir(work, s, seed)
            if not (path / ('manifest.json' if s.exports else STATEPOINT)).is_file():
                full = False
                continue
            its_seed, its_histories, digest = run_facts(path, bool(s.exports))
            need(its_seed == seed, f'{path} is a run with the seed {its_seed}')
            there.append(seed)
            partial += [str(seed)] * (path / PARTIAL).is_file()
            each.setdefault(name, set()).add(its_histories)
            full = full and its_histories == histories(s)
            keys[name, seed] = [digest, READER]
            if name == 'triga' and beta_of_step is None and name in only:
                try:
                    beta_of_step = ifp(open_arrays(path)[1])['beta']
                except DAMAGED as exc:
                    raise InputError(f'{path}: the matrices are damaged ({exc})') from exc
            if name in REDUCE and name in only:
                extra = beta_of_step if name == 'triga' else columns if name == 'msre' else None
                keys[name, seed].append([read_manifest(p)[2] for p in columns] if extra is columns else extra)
                values = earlier(reuse, file_of(name, seed), keys[name, seed])
                if values is None:
                    todo.append((name, seed, path, extra))
                else:
                    records.setdefault(name, {})[seed] = values
        complete[name] = full
        if len(there) < len(s.seeds):
            notes.append(f'{name}: {len(there)} of {len(s.seeds)} runs')
        found = each.get(name, set()) - {histories(s)}
        if found:
            lengths[name] = SHORTER if any(x < histories(s) for x in found) else LONGER
        if partial:
            notes.append(f'{name}: seed {", ".join(partial)} {PARTIAL_SOURCE}')
    with ProcessPoolExecutor(jobs) as pool:
        for name, seed, values, error in pool.map(reduce_one, todo):
            need(error is None, error)
            records.setdefault(name, {})[seed] = values
            write_new(out / 'parts' / file_of(name, seed), json.dumps({'key': keys[name, seed], 'values': values}))
    return records, notes, complete, {n: x.pop() if len(x) == 1 else None for n, x in each.items()}, lengths


def file_of(name, seed):
    return f'{name.replace("/", "-")}-seed{seed:03d}.json'


def result_of(work, name):
    """The result with the most replicas of a kernel case, or None."""
    found = [(int(p.parent.name.rsplit('-', 2)[1]), p) for p in (work / 'evaluate').glob(f'{name}-*-seeds/result')
             if (p / 'manifest.json').is_file()]
    return max(found)[1] if found else None


def read_cases(work, sets):
    """The result with the most replicas of each kernel case, notes, which cases have every replica, and those whose result
    failed a check of msrnoise: they are left out, and no result with fewer replicas takes their place."""
    cases, notes, complete, failed = {}, [], {}, []
    for name, of in CASE_SET.items():
        path = result_of(work, name)
        complete[name] = False
        if path is None:
            notes.append(f'evaluate {name}: no result')
            continue
        case = Case(path)
        if case.m.get('verification_passed') is not True:
            failed.append(name)
            notes.append(f'evaluate {name}: a check failed when the kernels were computed')
            continue
        cases[name] = case
        full = len(cases[name].seeds) == len(sets[of].seeds)
        if of == 'triga':
            full = full and cases[name].fixed_source_runs in (0 if name == 'triga_A' else 4, 4)
        complete[name] = full
        if not full:
            notes.append(f'evaluate {name}: {len(cases[name].seeds)} of {len(sets[of].seeds)} replicas, '
                         f'{cases[name].fixed_source_runs} fixed-source runs')
    return cases, notes, complete, failed


# ---------------------------------------------------------------- values with their standard errors

def same(a, b):
    return a == b or (a is not None and b is not None and a != a and b != b)


BROKEN = 'could not be computed: '


def evaluate_topic(f, d):
    """({id: value or, as a text, why there is none}, what is missing). A value that depends on an error which one run cannot
    give is left out: it changes with what stands for that error. A function that fails gives nothing but a text with BROKEN."""
    STAND_IN[:] = [math.nan, False]
    try:
        out = f(d)
        if STAND_IN[1]:
            STAND_IN[0] = 1.0
            other = f(d)
            out = {k: v for k, v in out.items() if same(v, other.get(k))}
        return out, None
    except Missing as exc:
        return {}, str(exc)
    except (ArithmeticError, LookupError, TypeError, ValueError) as exc:
        return {}, f'{BROKEN}{type(exc).__name__}: {exc}'
    finally:
        STAND_IN[:] = [math.nan, False]


class Scatter(NamedTuple):
    """How a number scatters over one set of independent runs: standard deviation for one run (None: unknown), the runs that the
    number rests on, and the degrees of freedom of that standard deviation."""
    sd: float | None
    runs: int
    freedom: int

    @property
    def variance(self):
        """The part of the number's variance that this set makes."""
        return None if self.sd is None else self.sd ** 2 / self.runs


def scatter_of(value, rest):
    """Scatter from the values without one run after another (None, nan, or a text: no value without that run). Runs that do
    not matter are not counted. None where no run matters."""
    rest = np.array([math.nan if x is None or isinstance(x, str) else x for x in rest], dtype=float)
    matters = rest != value
    runs, x = int(matters.sum()), rest[matters & np.isfinite(rest)]
    if runs == 0:
        return None
    if len(x) < 2:
        return Scatter(None, runs, 0)
    return Scatter((runs - 1) * float(x.std(ddof=1)), runs, len(x) - 1)


def jackknife(f, d, value):
    """{id: {set: Scatter}} by leaving out one run after another; runs of two sets with one seed go together, under the name of
    the first set."""
    out = {k: {} for k in value}

    def add(name, rest):
        for k, v in value.items():                # None: an error that one run cannot give, and nothing to leave out
            got = None if v is None or isinstance(v, str) else scatter_of(v, [x.get(k) for x in rest])
            if got:
                need(name not in out[k], f'{k} takes {name} in two ways')
                out[k][name] = got
    for names in SAME_HISTORIES:
        there = [n for n in names if d.records.get(n)]
        if there:
            add(names[0], [evaluate_topic(f, d.without(there, seed))[0] for seed in d.seeds(there[0])])
    counts = {c.fixed_source_runs for c in d.cases.values()} - {0}
    if counts:                                    # and one fixed-source run after another in the element kernels
        with np.errstate(invalid='ignore'):       # without the only one there are no numbers
            rest = [evaluate_topic(f, d.without_fixed_source_run(j))[0] for j in range(min(counts))]
        add(FIXED, rest)
    return out


FIXED = 'triga-fixed-source'
# The values of the parts below come with a standard error from leaving out one run after another of this set (by the start of
# the id). That of columns.mean is from the tallies within the runs, so it has no scatter of runs.
RUNS_OF_PARTS = {'columns.': 'msre-second-salt', 'one_speed.': 'one-speed/box', 'text.time.step_R1_to_R2.': SERIES}
WITHIN_RUNS = ('columns.mean',)


def scatter_of_part(name, u, sets):
    found = [s for start, s in RUNS_OF_PARTS.items() if name.startswith(start)]
    if not found or u is None or name in WITHIN_RUNS:
        return {}
    n = len(sets[found[0]].seeds)                 # a part needs all of them
    return {found[0]: Scatter(u * math.sqrt(n), n, n - 1)}


# Values that rest on one replica of 1e6 histories, the single one or the first of the mesh series.
SINGLE_REPLICA = ('time.step.A_prime_from_R1', 'time.offset.A_prime', 'time.step.R3_from_R2', 'time.offset.R3',
                  'text.time.remaining', 'text.time.converged.R3.lower', 'text.time.converged.R3.upper',
                  'text.truncation.R3', 'text.truncation.R2.one_replica')


# The mean of four differences, each of a fixed-source run from its own five replicas: their scatter holds that of the replicas.
HELD_BY_OTHERS = {'text.offset.runs': 'triga'}
OF_FIRST_SEED = ('text.truncation.R2.one_replica', 'time.step.R3_from_R2')              # of the mesh series, and no other seed


def of_one_run(d):
    """{id: (set, Scatter)} of the values that rest on one replica: they have the standard deviation of the step from R1 to R2, or
    of the truncation, over the runs of the mesh series."""
    try:
        n, h = len(d.seeds(SERIES)), d.histories.get(SERIES)
        u = 100 * sd(step(d.col(SERIES, 'R2', 'time'), d.col(SERIES, 'R1', 'time')))
        a = 100 * sd(d.col(SERIES, 'R2', 'after_10'))
    except Missing:
        n, h, u, a = 1, None, None, None
    out = {}
    for k in SINGLE_REPLICA:
        name = SERIES if k == 'text.truncation.R2.one_replica' else SINGLE
        own = d.histories.get(name)
        x = None if n < 2 or not (h and own) else float(a if k.startswith('text.truncation') else u) * math.sqrt(h / own)
        out[k] = name, Scatter(x, 1, 0 if x is None else n - 1)
    return out


def compute(d, sets, wanted):
    """{id: (value or why there is none, {set: Scatter})} and a list of what is missing."""
    values, errors, lost = {}, {}, []
    for name, mesh in (('triga_A', 'A'), ('triga_R1', 'R1')):
        if name in d.cases:
            found = d.parts.get(f'_without_one_run.{mesh}', ({},))[0]          # of the same runs as in the result of evaluate
            d.cases[name].changes = {k: x for k, x in found.items() if len(x) == d.cases[name].fixed_source_runs}
    if {'triga_A', 'triga_R1'} <= set(d.cases) and d.cases['triga_A'].seeds.tolist() == d.cases['triga_R1'].seeds.tolist():
        d.cases['triga_R1'].coarse = d.cases['triga_A']
    for k, (v, u) in d.parts.items():
        if not k.startswith('_'):
            values[k], errors[k] = v, scatter_of_part(k, u, sets)
    for k, (v, spread) in diffusion(d.parts).items():
        values[k], errors[k] = v, spread
    values.update({k: v for k, v in {**plan_settings(sets), **mesh_settings(d)}.items() if k in wanted})
    for f, groups, statistical in TOPICS:
        out, missing = evaluate_topic(f, d)
        if missing:
            lost.append((f.__name__, groups, missing))
        unknown = set(out) - set(wanted)
        need(not unknown, f'{f.__name__} gives {sorted(unknown)}, which are not in the list of numbers')
        values.update(out)
        if statistical and out:
            errors.update(jackknife(f, d, out))
    for k, name in HELD_BY_OTHERS.items():
        errors.get(k, {}).pop(name, None)
    for k, (name, one) in of_one_run(d).items():
        if k in values:
            rest = {n: x for n, x in errors.get(k, {}).items() if n != SERIES or k not in OF_FIRST_SEED}
            errors[k] = {**rest, name: one}
    return {k: (v, errors.get(k, {})) for k, v in values.items() if v is not None}, lost


# ---------------------------------------------------------------- comparison

# The number of fixed-source histories shifts some values. On the finer TRIGA mesh the mean time of a matrix element is a ratio
# of two tallies, and few late, slow neutrons carry much of it, so the generation time and what follows from it come out low by
# a part that falls as one over the number of histories. Our values are moved by that before they are compared with those of
# fewer runs than our four. It was measured with whole runs, so it says nothing of shorter ones.
RUNS_UNLIKE = 'the kernel results rest on different numbers of fixed-source runs, or on none'
NO_SHIFT = (0.0, 0.0, 0.0)
NO_NUMBER = 'no value in these runs, so not judged: '
PARTIAL_SOURCE = 'from a partial source: compared, but the values and shifts of the paper belong to the full one'
# Several values move with the length of a run: counts, a mean over the elements that were reached, whatever holds the noise of
# one run. Only runs as long as ours are judged.
SHORTER, LONGER = 'shorter runs than ours', 'longer runs than ours'
LENGTH_NOTE = 'the values that rest on them stand beside ours and are not judged'

# The shapes of the element kernels of the MSRE come from the moments of all eigenvalue runs together. The second moment of an
# element with few counts is too small, so above 100 rad/s the kernels depend on how many runs are combined; leaving out one run
# does not show it. The band of the paper has a term for the pooled runs from the same frequency on.
SHAPES_MATTER_ABOVE = 100.0                    # rad/s
FEWER, MORE = 'fewer runs than ours', 'more runs than ours'
NUMBER_NOTE = 'depend slightly on how many runs are combined, so they stand beside ours and are not judged'


def other_number(cases, ours):
    """{case: FEWER or MORE} for the cases whose kernels have their shapes from the eigenvalue runs together, here and in our own
    result, and that have another number of these runs. ours: the kernels of the file of expected values."""
    out = {}
    for name, c in cases.items():
        runs = ours.get(name, {}).get('runs', {})
        if set(runs) == {CASE_SET[name]} and c.shapes_from_pooled_runs and len(c.keep) != runs[CASE_SET[name]]:
            out[name] = FEWER if len(c.keep) < runs[CASE_SET[name]] else MORE
    return out


def rest_on_shapes(d, unlike):
    """{id: FEWER or MORE} of the numbers that take in a kernel of these cases above SHAPES_MATTER_ABOVE: those with no value when
    there is no number in its place, wherever a largest value lies. unlike: the result of other_number."""
    def there(x):
        return x is not None and not isinstance(x, str) and math.isfinite(x)
    out = {}
    for text in dict.fromkeys(unlike.values()):
        blank = Runs(d.records, {n: c.without_kernels(SHAPES_MATTER_ABOVE) if unlike.get(n) == text else c
                                 for n, c in d.cases.items()}, d.parts, d.histories)
        for f, _, statistical in TOPICS:
            if statistical:
                with np.errstate(invalid='ignore'):
                    all_, rest = evaluate_topic(f, d)[0], evaluate_topic(f, blank)[0]
                out.update({k: text for k, x in all_.items() if there(x) and not there(rest.get(k))})
    return out


def fewer_runs(runs, ours):
    """x = n0 / n - 1 for n runs in place of our n0: the shift from ours, in units of that which half of our runs leave. None if
    n is not known."""
    return ours / runs - 1 if runs else None


def shifted(row, x):
    """(shift, its standard error, what its form may miss) for a row of few_histories: the shift for x = 1, real or as real and
    imaginary part, its error, and the coefficient of the next term of the series in 1 / N, which adds that times x (x - 3) to
    the shift: nothing for one of our runs, x = 3, where the shift was measured. None if x is not known."""
    if not x:
        return None if x is None else NO_SHIFT
    *s, u, q = row
    return (s[0] if len(s) == 1 else complex(*s)) * x, abs(u * x), abs(q * x * (x - 3))


def shifts(few, cases, sets):
    """{number, or case and detector/mode of a kernel (a list, by frequency): result of shifted}. few: few_histories of the file
    of expected values. The runs that the kernels use count, not those in the directory. The other set of the file, two earlier
    runs, moves nothing: the comparison with the diffusion model needs both."""
    used, rows, ours = {c.fixed_source_runs for c in cases.values()} - {0}, few[FIXED], len(sets[FIXED].seeds)
    x = fewer_runs(next(iter(used)) if len(used) == 1 else None, ours)
    out = {k: shifted(row, x) for k, row in rows['numbers'].items()}
    for case in set(rows['kernels']) & set(cases):
        x = fewer_runs(cases[case].fixed_source_runs, ours)
        out.update({f'{case} {pair}': [shifted(row, x) for row in v] for pair, v in rows['kernels'][case].items()})
    return out


def other_length(names, lengths):
    """How the runs of these sets, or groups of sets, differ in length from ours, or None. The first of the list counts."""
    found = {text for n, text in lengths.items() if n in names or n.split('/')[0] in names}
    return next((x for x in (SHORTER, LONGER) if x in found), None)


def number(text):
    """The value of a printed number."""
    if '^' in text:
        a, b = text.split('^')
        return float(a) ** float(b)
    return float(Fraction(text)) if '/' in text else float(Decimal(text))


def gives_printed(entry, x):
    """Whether a computed value gives the printed number by the rule of the list; None where nothing is judged."""
    if x is None or entry['rule'] == 'reported':
        return None
    printed, half = number(entry['printed']), 0.5 * float(entry['rounding_step'] or 0) * (1 + 1e-6)
    if 'limit' in entry:
        return bool(x <= float(entry['limit']))
    if entry['rule'] in ('exact', 'setting'):
        return bool(abs(x - printed) <= 1e-9 * abs(printed))
    return bool({'rounds': abs(x - printed) <= half, 'at_most': x <= printed + half,
                 'at_least': x >= printed - half}[entry['rule']])


EXPECTED_FORMAT = 'tfm-expected-values/2'


def tolerance(entry, value):
    """What a statistical value may differ by whatever its error: 2e-4 for k, 0.1 % for the delayed fractions, the times and
    the decay constants, and for the others half of the last printed digit."""
    name = entry['id']
    if '.k.' in f'.{name}.' or '.k_prompt.' in name or 'conditional_matrix' in name:
        return TOL_K if 'difference' not in name else 100 * TOL_K
    if entry['unit'] in ('s', 'us', '1/s') and 'born_type_kernels' not in name:
        return TOL_REL * abs(value)
    if 'beta' in name and entry['unit'] == '1' and 1e-3 < abs(value) < 1e-1:
        return TOL_REL * abs(value)
    return 0.5 * float(entry['rounding_step'] or 0)


def is_count(entry):
    return entry['rule'] == 'exact' and entry['unit'] == '1'


def pooled_limit(ours, theirs, shift=NO_SHIFT):
    """(limit, degrees of freedom, None) of the difference of two numbers from their {set: Scatter}, or (None, None, reason).
    The runs of both sides are of one length, and their scatter is that of both together; several sets are joined after Satterthwaite. The error of
    ``shift`` (see shifted) adds to the variance, and what its form may miss, no random error, counts three times. Both can only
    widen the limit."""
    from scipy.stats import norm, t
    if not ours:
        return None, None, 'its error is not from the scatter of runs'
    parts = []
    for name, a in ours.items():
        b = theirs.get(name)
        if b is None:
            return None, None, f'no runs of {name}'
        freedom = a.freedom + b.freedom
        if not freedom:
            return None, None, 'rests on one run, also in our own set'
        one = sum(x.freedom * x.sd ** 2 for x in (a, b) if x.freedom) / freedom          # variance of one run
        parts.append((one * (1 / a.runs + 1 / b.runs), freedom))
    extra = [n for n, x in theirs.items() if n not in ours and x.sd]
    if extra:
        return None, None, f'does not depend on {extra[0]} in our own set'
    total = sum(v for v, _ in parts)
    _, error, missed = shift
    if not total > 0:
        return 3 * math.hypot(error, missed), sum(n for _, n in parts), None
    freedom = 1 / sum((v / total) ** 2 / n for v, n in parts)          # the shares, so that small errors do not underflow
    limit = float(t.isf(norm.sf(3), freedom)) * math.sqrt(total + error * error)
    return math.hypot(limit, 3 * missed) if missed else limit, freedom, None


def standard_error(scatter):
    """Of a number, from its {set: Scatter}, or None."""
    parts = [x.variance for x in scatter.values()]
    return math.sqrt(sum(parts)) if parts and None not in parts else None


def verdict_of(off, limit):
    return 'agrees' if off <= limit else 'outside' if off <= FAR_OUTSIDE * limit else 'far outside'


def read_scatter(row):
    """{set: Scatter} of a row of the file of expected values."""
    return {n: Scatter(*x) for n, x in row.items()}


def compare(entry, got, want, complete, shift=NO_SHIFT, length=None, unlike=None):
    """(verdict, limit, degrees of freedom, reason) of one number. got: value and {set: Scatter}; want: expected {'value',
    'scatter', 'tol'}, 'scatter' as in got, or None; shift: the result of shifted, by which our value is moved; length: that of
    other_length; unlike: FEWER or MORE for a number of rest_on_shapes."""
    kind = entry['class']
    if kind == 'not rerun':
        return 'not compared', None, None, entry.get('no_group')
    if got is None:
        return ('setting' if entry['rule'] == 'setting' else 'not computed'), None, None, None
    x = got[0]
    if isinstance(x, str):
        return NOT_JUDGED, None, None, x
    if kind == 'reported':
        return 'reported', None, None, None
    if not math.isfinite(x):
        return ('far outside' if kind == 'statistical' else 'outside'), None, None, None
    if kind == 'statistical' and length and want is not None:
        return NOT_JUDGED, None, None, length
    if kind == 'exact':
        return ('agrees' if gives_printed(entry, x) else 'outside'), None, None, None
    if kind == 'full only' and not complete:
        return 'only for the full set', None, None, None
    if want is None:
        return 'no expected value', None, None, None
    if kind == 'full only':
        if is_count(entry):
            return ('agrees' if abs(x - want['value']) <= COUNT_FULL else 'outside'), COUNT_FULL, None, None
        inside = x == want['value'] or x * want['value'] > 0 and 1 / FACTOR_FULL <= x / want['value'] <= FACTOR_FULL
        return ('agrees' if inside else 'outside'), FACTOR_FULL, None, None
    limit, freedom, reason = pooled_limit(want['scatter'], got[1], shift or NO_SHIFT)
    if limit is None or shift is None:
        return NOT_JUDGED, None, None, reason or RUNS_UNLIKE
    if unlike:
        return NOT_JUDGED, None, None, unlike
    limit = max(limit, want['tol'])
    return verdict_of(abs(x - (want['value'] + shift[0])), limit), limit, freedom, None


def kernel_values(cases):
    """Kernels of the births and production detectors at 13 frequencies: real part, imaginary part, and the standard deviation
    for one run over the replicas and, for the TRIGA, over the fixed-source runs (None: only one); 'runs' has their numbers."""
    out = {}
    for name, c in cases.items():
        step_ = max(1, (len(c.w) - 1) // 12)
        k = c.pairs('K')[:, ::step_]
        if len(k) < 2:
            continue
        spread, runs = [np.sqrt(k.real.var(axis=0, ddof=1) + k.imag.var(axis=0, ddof=1))], {CASE_SET[name]: len(k)}
        n = c.fixed_source_runs
        if n:
            runs[FIXED] = n
            loo = np.array([c.without_run(j).pairs('K')[:, ::step_].mean(axis=0) for j in range(n)])
            spread.append((n - 1) * np.sqrt(loo.real.var(axis=0, ddof=1) + loo.imag.var(axis=0, ddof=1)) if n > 1 else None)
        k = k.mean(axis=0)
        out[name] = {'omega': c.w[::step_].tolist(), 'runs': runs}
        for i, det in enumerate(('births', 'production')):
            for j, mode in enumerate(('nu', 'src')):
                out[name][f'{det}/{mode}'] = [
                    [*(float(f'{x:.6g}') for x in (v.real, v.imag)),
                     *(None if x is None else float(f'{x[m, i, j]:.4g}') for x in spread)] for m, v in enumerate(k[:, i, j])]
    return out


def compare_kernels(got, want, moved=None, lengths=None, unlike=None):
    """Rows of the kernels. moved: the result of shifts; lengths: that of read_runs; unlike: that of other_number."""
    rows, moved = [], moved or {}

    def spread(x, runs):
        return {n: Scatter(u, r, 0 if u is None else r - 1) for (n, r), u in zip(runs.items(), x[2:])}
    for name, c in got.items():
        ours, none, length = want.get(name, {}), [NO_SHIFT] * len(c['omega']), other_length(c['runs'], lengths or {})
        for pair in [p for p in c if p not in ('omega', 'runs')]:
            by_frequency = none if length else moved.get(f'{name} {pair}', none)
            for w, x, y, shift in zip(c['omega'], c[pair], ours.get(pair, []), by_frequency):
                known, a = complex(*y[:2]), complex(*x[:2])
                by = complex((shift or NO_SHIFT)[0])
                b = known + by
                of_ours, here = spread(y, ours['runs']), spread(x, c['runs'])
                limit, freedom, reason = pooled_limit(of_ours, here, shift or NO_SHIFT)
                finite, other = bool(np.isfinite(a)), (unlike or {}).get(name) if beyond(w, SHAPES_MATTER_ABOVE) else None
                why = (length or reason or (RUNS_UNLIKE if shift is None else other)) if finite else None
                if why or not finite:                                      # what is not finite is far outside, whatever the runs
                    limit = freedom = None
                else:
                    limit = max(limit, TOL_REL * abs(known))
                rows.append({'kernel': f'{name} {pair}', 'omega': w, 'expected': y[:2],
                             'shift': None if shift is None else [by.real, by.imag], 'compared_with': [b.real, b.imag],
                             'computed': x[:2], 'limit': limit, 'difference': abs(a - b), 'degrees_of_freedom': freedom,
                             'standard_error': standard_error(here), 'expected_standard_error': standard_error(of_ours),
                             'length': length if finite else None, 'number_of_runs': why if why in (FEWER, MORE) else None,
                             'why': why,
                             'verdict': 'far outside' if not finite else NOT_JUDGED if limit is None else verdict_of(abs(a - b), limit)})
    return rows


def passes(verdicts):
    """No more outside than one or 2 %, whichever is more, and none beyond twice its limit."""
    judged = [v for v in verdicts if v in JUDGED]
    return 'far outside' not in judged and judged.count('outside') <= max(NUMBER_OUTSIDE, SHARE_OUTSIDE * len(judged))


def load_json(path, form):
    need(path.is_file(), f'{path} is missing')
    try:
        x = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise InputError(f'cannot read {path}: {exc}') from exc
    need(isinstance(x, dict) and x.get('format') == form, f'{path} is not a {form} file')
    return x


def digits(x, u):
    """A value with the digits that its error, or six digits, justify."""
    if isinstance(x, (int, np.integer)) or x == 0:
        return int(x)
    n = 6 if not u else max(6, int(math.floor(math.log10(abs(x))) - math.floor(math.log10(u)) + 3))
    return float(f'{x:.{min(n, 12)}g}')


FEW_TEXT = ('for each set of fixed-source runs what half of its N0 histories shift, for each number [shift, its standard error, '
            'coefficient q] and for the kernels at the same frequencies [real part, imaginary part, standard error of the shift, '
            'absolute value of q]. With N histories the shift is x = N0 / N - 1 times as large, since the bias falls as one over '
            'N; q x (x - 3) is what the next term of the series, in 1 / N^2, would add. All from the element kernels of our four '
            'runs of the set triga-fixed-source, each alone and in twos, in the operators of the TRIGA replicas 1 to 4: the shift '
            'is one third of the mean change of one run alone against all four, its error is from leaving out one run after '
            'another, and q from the mean change of two. The numbers of the set triga-earlier-fixed-source were calculated again '
            'with the change of the kernels and of the generation time that this gives for the histories of that set. Numbers '
            'that change by less than one part in 1e9 are left out. --write-expected copies these rows from the file so far')


def expected_text(entries, values, kernels, digest, before, histories, few=None):
    """The file of expected values, from the runs in WORK. ``before``: {id: value} of the file so far; a value that is the same
    to the digits written here stays as it is there, so that another error alone changes no value. few: few_histories of the
    file so far, which does not follow from these runs together, and stays."""
    rows, used = [], {n for c in kernels.values() for n in c['runs']}
    for e in entries:
        x, spread = values.get(e['id'], (None, None))
        if e['class'] in ('statistical', 'full only', 'reported') and x is not None and not isinstance(x, str):
            parts = [s.variance for s in spread.values()]
            u = math.sqrt(sum(parts)) if parts and None not in parts else None
            old = before.get(e['id'])
            row = {'id': e['id'], 'value': old if old is not None and digits(old, u) == digits(x, u) else digits(x, u)}
            if e['class'] == 'statistical':
                used |= set(spread)
                row.update(tol=float(f'{tolerance(e, x):.3g}'), scatter={
                    n: [None if s.sd is None else float(f'{s.sd:.4g}'), s.runs, s.freedom] for n, s in spread.items()})
            rows.append(json.dumps(row))
    head = {'format': EXPECTED_FORMAT,
            'text': 'values that the runs behind the paper gave, written by scripts/tfm_paper_numbers.py --write-expected; tol: '
                    'the least limit of a comparison; scatter: for each set of runs that the value rests on, the standard '
                    'deviation for one run (leaving out one run after another; null: one run gives none), the number of runs, and '
                    'the degrees of freedom of the standard deviation (empty: the error of the value is not from the scatter of '
                    'runs); histories: of one run of each set; kernels: at 13 frequencies in rad/s the real part, the imaginary '
                    'part, and the standard deviation for one run of each set in runs, which has the numbers of runs; '
                    'few_histories: ' + FEW_TEXT,
            'numbers_sha256': digest, 'n': len(rows), 'histories': {n: histories.get(n) for n in sorted(used)}}
    k = ',\n '.join(f'{json.dumps(n)}: {{' + ',\n  '.join(f'{json.dumps(p)}: {json.dumps(v)}' for p, v in c.items()) + '}'
                    for n, c in kernels.items())
    there, shifts = {json.loads(x)['id'] for x in rows}, []

    def block(name, rows, indent):
        return f'"{name}": {{\n{indent}' + f',\n{indent}'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in rows.items()) + '}'
    for name, x in (few or {}).items():
        parts = [block('numbers', {i: v for i, v in x['numbers'].items() if i in there}, '   ')]
        for case, pairs in x.get('kernels', {}).items():
            parts.append(block(case, pairs, '    '))
        shifts.append(f'{json.dumps(name)}: {{\n  ' + parts[0]
                      + (',\n  "kernels": {\n   ' + ',\n   '.join(parts[1:]) + '}' if parts[1:] else '') + '}')
    return (json.dumps(head, indent=1)[:-2] + ',\n "values": [\n  ' + ',\n  '.join(rows) + '\n ],\n "kernels": {\n ' + k
            + '\n },\n "few_histories": {\n  ' + ',\n  '.join(shifts) + '\n }\n}\n')


def show(x):
    return '-' if x is None else str(x) if isinstance(x, (int, str)) else f'{x:.7g}'


def errors_text(row):
    here, ours = ('not known' if row[x] is None else format(row[x], '.2g')
                  for x in ('standard_error', 'expected_standard_error'))
    return f'; standard error {here}, of ours {ours}'


def table_text(result):
    lines = [f'{"number":60s} {"class":11s} {"printed":>12s} {"expected":>13s} {"shift":>10s} {"compared with":>13s} '
             f'{"computed":>13s} {"difference":>10s} {"limit":>10s}  verdict']
    for r in result['numbers']:
        off, limit = ('-' if r[x] is None else format(r[x], '.3g') for x in ('difference', 'limit'))
        by, value = (format(r['shift'], '.3g'), show(r['compared_with'])) if r['shift'] else ('-', show(r['expected']))
        why = '' if not r.get('why') else f': {r["why"]}' if r['verdict'] == NOT_JUDGED else f' ({r["why"]})'
        why += errors_text(r) if r['length'] or r['number_of_runs'] else ''              # without a limit the reader needs the errors of both sides
        lines.append(f'{r["id"]:60s} {r["class"]:11s} {r["printed"]:>12s} {show(r["expected"]):>13s} {by:>10s} {value:>13s} '
                     f'{show(r["computed"]):>13s} {off:>10s} {limit:>10s}  {r["verdict"]}{why}')
    lines += ['', 'expected: the value of the runs behind the paper; shift: what fewer fixed-source runs than our four change '
              'it by; compared with: their sum', '',
              'Kernels outside their limits:' if any('outside' in r['verdict'] for r in result['kernels']) else
              f'Kernels: {sum(r["verdict"] in JUDGED for r in result["kernels"])} values compared, none outside.']
    lines += [f'  {r["kernel"]} at {r["omega"]:.4g} rad/s: '
              + ('not finite' if r['limit'] is None else f'{r["difference"]:.3g} against {r["limit"]:.3g}')
              for r in result['kernels'] if 'outside' in r['verdict']]
    reasons = [r['why'] for r in result['kernels'] if r['verdict'] == NOT_JUDGED]
    lines += [f'Kernels: {reasons.count(x)} values not judged: {x}' for x in dict.fromkeys(reasons)]
    beside = [r for r in result['kernels'] if r['length'] or r['number_of_runs']]
    lines += ['Kernels beside ours, [real, imaginary part]:'] * bool(beside)
    lines += [f'  {r["kernel"]} at {r["omega"]:.4g} rad/s: {r["computed"]}, ours {r["expected"]}, difference {r["difference"]:.3g}'
              + errors_text(r) for r in beside]
    return '\n'.join(lines + ['', *result['summary']]) + '\n'


# ---------------------------------------------------------------- parts made from several runs

PARTS = {}
W61 = np.logspace(-2.0, 4.0, 61)                # the frequencies of the kernels [rad/s]


def part(name, **sets):
    """Register a function of {set: [paths of its exports]} that returns {id: (value, standard error or None)}, or with an
    underscore in front of the name a value for the functions above. ``sets``: argument name = (path of the set, seeds or
    None for all, mesh of the export or None); a kernel case in place of the seeds stands for the replicas of its result."""
    def register(f):
        PARTS[name] = (f, sets)
        return f
    return register


def make_part(job):
    name, folders = job
    try:
        return name, plain(PARTS[name][0](**folders)), None
    except DAMAGED as exc:
        files = ', '.join(str(p) for p in dict.fromkeys(p for x in folders.values() for p in x))
        raise InputError(f'{name}: a file of matrices is damaged ({exc}); it is one of {files}') from exc
    except (ArithmeticError, LookupError, TypeError, ValueError, OSError) as exc:
        # an InputError ends the program; without the package of OpenMC there is no calculation that could fail
        return name, None, f'{name}{":" if isinstance(exc.__cause__, ImportError) else " " + BROKEN.strip()} {type(exc).__name__}: {exc}'


def make_parts(work, sets, out, reuse, only, jobs):
    """The parts whose runs are all there, and notes on the others, with BROKEN for a calculation that failed."""
    from tfm_rerun import run_dir
    values, todo, notes, keys = {}, [], [], {}
    for name, (_, needs) in PARTS.items():
        if name not in only:
            continue
        folders, digests, missing = {}, [], []
        for arg, (path, seeds, mesh) in needs.items():
            s = sets[path]
            if isinstance(seeds, str):
                result = result_of(work, seeds)
                if result is None:
                    missing.append(f'the result of evaluate {seeds}')
                    continue
                seeds = Case(result).seeds.tolist()
            export = f'export_{mesh}' if mesh else 'export' if s.exports else ''
            folders[arg] = [run_dir(work, s, seed) / export for seed in seeds or s.seeds]
            files = [p / ('manifest.json' if export else STATEPOINT) for p in folders[arg]]
            if all(f.is_file() for f in files):
                digests += [run_facts(p, bool(export))[2] for p in folders[arg]]
            else:
                missing.append(f'{sum(not f.is_file() for f in files)} of {len(files)} runs of {path}')
        if missing:
            notes.append(f'{name}: missing {", ".join(dict.fromkeys(missing))}')
            continue
        keys[name] = [READER, *digests]
        old = earlier(reuse, f'part-{name}.json', keys[name])
        if old is None:
            todo.append((name, folders))
        else:
            values.update(old)
    with ProcessPoolExecutor(jobs) as pool:
        for name, got, error in pool.map(make_part, todo):
            if error:
                notes.append(error)
                continue
            values.update(got)
            write_new(out / 'parts' / f'part-{name}.json', json.dumps({'key': keys[name], 'values': got}))
    return values, notes


def jackknife_of(f, n):
    """(f of all, standard error by leaving out one after another); f takes a list of indices and returns a number."""
    every = list(range(n))
    x = np.array([f(every[:i] + every[i + 1:]) for i in every])
    return float(f(every)), math.sqrt((n - 1) / n * ((x - x.mean()) ** 2).sum())


def mean_se(x):
    return float(np.mean(x)), float(se(x))


@part('pooled-mesh-step', runs=(SERIES, None, None))
def pooled_mesh_step(runs):
    """The step from R1 to R2 from matrices summed over 1, 2, and 5 runs, and its limit for many histories."""
    from itertools import combinations
    arrays = []
    for path in runs:
        _, z = open_arrays(path)
        a = mean_array(z, 'r1_nu_fission_mom') if 'r1_nu_fission_mom_mean' in z.files else None
        r1 = (mean_array(z, 'r1_nu_fission'), mean_array(z, 'r1_nu_fission_rowmom')[1]) if a is None else (a[0], a[1].sum(axis=1))
        arrays.append((r1, (mean_array(z, 'r2_nu_fission'), mean_array(z, 'r2_nu_fission_rowmom')[1])))

    def pooled_step(group):
        time = [blind_time(sum(arrays[i][m][0] for i in group), sum(arrays[i][m][1] for i in group))['time'] for m in (0, 1)]
        return 100 * (time[1] / time[0] - 1)
    by_size = {n: np.array([pooled_step(g) for g in combinations(range(5), n)]) for n in (1, 2, 5)}
    means = [by_size[n].mean() for n in (1, 2, 5)]
    slope, limit = np.polyfit([1, 1 / 2, 1 / 5], means, 1)
    u = se(by_size[1])
    return {'text.time.step_R1_to_R2.pairs': (means[1], u), 'text.time.step_R1_to_R2.five': (means[2], u),
            'text.time.step_R1_to_R2.limit': (limit, u), 'text.time.step_R1_to_R2.bias': (abs(means[0] - limit), None)}


def open_datasets(paths):
    from msrnoise.tfm import validate
    return [validate.open_artifact(p) for p in paths]


SALT_2 = dict(runs=('msre-second-salt', None, None), columns=('msre-columns-and-time-bins/columns-second-salt', None, None))


@part('salt-columns', **SALT_2)
def salt_columns(runs, columns):
    """Columns of delayed-born neutrons from their own fixed-source runs against those of the eigenvalue runs, per birth, and
    the operators with them; mesh C2, second salt."""
    from msrnoise.tfm import validate
    from msrnoise.tfm.operator import build_operator
    replicas, sources = open_datasets(runs), open_datasets(columns)
    bound = validate.bind_delayed_columns(sources, replicas, mesh='C2').columns
    own, fixed, produced, born, share = [], [], [], [], []
    for r in replicas:
        a, b = (build_operator(r, 'C2', kernel_policy='two_moment', delayed_columns=c) for c in (None, bound))
        own.append([a.k, a.parameters()['operator']['beta']])
        fixed.append([b.k, b.parameters()['operator']['beta']])
        births = np.asarray(r.load('bt_birth_fraction', 'C2', 'value'), dtype=float)              # type, bin
        produced.append(np.asarray(r.load('bt_nu_fission', 'C2'), dtype=float)[1:].sum(axis=(0, 1)))
        born.append(births[1:].sum(axis=0))
        share.append(100 * births[1:].sum() / births.sum())
    own, fixed, produced, born = map(np.array, (own, fixed, produced, born))
    strength = [np.asarray(c.load('source_share', 'C2', 'value'), dtype=float) for c in sources]
    fueled = np.asarray(replicas[0].load('fueled_bins', 'C2', 'value')) == 1
    # bins with 200 delayed-born histories or more in the eigenvalue runs together
    on = np.flatnonzero(fueled & (replicas[0].manifest['histories'] * born.sum(axis=0) >= 200))
    f = np.array([np.asarray(c.load('column_nu_fission', 'C2'), dtype=float)[on] / s[on] for c, s in zip(sources, strength)])
    f_se = np.array([np.asarray(c.load('column_nu_fission', 'C2', 'std'), dtype=float)[on] / s[on]
                     for c, s in zip(sources, strength)])
    column, column_se = f.mean(axis=0), np.sqrt((f_se ** 2).sum(axis=0)) / len(f)

    def median(i):
        return 100 * np.median(column / (produced[i][:, on].sum(axis=0) / born[i][:, on].sum(axis=0)) - 1)
    eigen = produced[:, on].sum(axis=0) / born[:, on].sum(axis=0)
    eigen_se = se(produced[:, on] / born[:, on])
    ratio = column / eigen
    weight = 1 / (ratio ** 2 * ((column_se / column) ** 2 + (eigen_se / eigen) ** 2))
    if not on.size:
        median, mean, mean_error = (NO_COLUMN, None), NO_COLUMN, NO_COLUMN
    else:
        median, mean = jackknife_of(median, len(replicas)), 100 * (weight * (ratio - 1)).sum() / weight.sum()
        mean_error = 100 / math.sqrt(weight.sum())
    error = highest(float(np.max(np.asarray(c.load('column_rel_error', 'C2', 'value'))[fueled])) for c in sources)
    dk = mean_se(fixed[:, 0] - own[:, 0])
    return {'columns.delayed_births': mean_se(share), 'columns.largest_error': (100 * error, None),
            'columns.sampled_bins': (on.size, None), 'columns.median': median,
            'columns.mean': (mean, mean_error if on.size else None), 'columns.mean.standard_error': (mean_error, None),
            'columns.k': dk, 'columns.k.standard_error': (dk[1], None),
            'columns.beta_spread.before': (100 * sd(own[:, 1]) / own[:, 1].mean(), None),
            'columns.beta_spread.after': (100 * sd(fixed[:, 1]) / fixed[:, 1].mean(), None)}


@part('open-bin', runs=('msre-second-salt', None, None), c2=('msre-columns-and-time-bins/time-bins', None, 'C2'),
      c1=('msre-columns-and-time-bins/time-bins', None, 'C1'))
def open_bin(runs, c2, c1):
    """MSRE: effective lifetime without what comes in the last time bin, over the full one, by mesh."""
    from msrnoise.tfm import validate
    from msrnoise.tfm.operator import build_operator
    from msrnoise.tfm.wp5 import overflow_sensitivity
    replicas, out = open_datasets(runs), {}
    for mesh, kernels in (('C2', c2), ('C1', c1)):
        opened = open_datasets(kernels)

        def ratios(k):
            bound = validate.bind_fixed_source_set(k, replicas, mesh=mesh) if len(k) > 1 else \
                validate.bind_fixed_source(k[0], replicas, mesh=mesh)
            return [overflow_sensitivity(build_operator(r, mesh, binding=bound), None, [1e-3, 1.0])
                    ['readings']['O3']['ratio_to_l_eff_s'] for r in replicas]
        value, u = mean_se(ratios(opened))
        each = [np.mean(ratios([k])) for k in opened]
        out[f'_open_bin.{mesh}'] = (value, math.hypot(u, se(each)))
    return out


def fixed_source_changes(mesh, runs, kernels):
    """TRIGA: what the scalars of the operator change by when one of the fixed-source runs is left out, {name: [run]}: the mean
    over the replicas in ``runs``, which are those of the evaluation. The mean change hardly depends on their number, but its
    scatter over the runs does. The evaluation pools the shapes of the element kernels over the replicas; these scalars rest on
    production and first moments, which the shapes leave alone."""
    from msrnoise.tfm import validate
    from msrnoise.tfm.operator import DATA_INPUTS, TFMOperator, fixed_source_data, operator_inputs
    from msrnoise.tfm.wp5 import overflow_sensitivity, rapid_scalars
    data, sources = open_datasets(runs), open_datasets(kernels)
    pins = {str(i): read_manifest(p)[0]['inputs_sha256']['source.h5'] for i, p in enumerate(kernels)}

    def bind(ids, replicas):
        bound = validate.bind_fixed_source_set([sources[int(i)] for i in ids], replicas, mesh=mesh, ids=ids,
                                               share_refusal=False, sources='independent', source_pins={i: pins[i] for i in ids})
        bound.set_options(born='prompt')
        return bound
    every = bind(list(pins), data)
    kept = [fixed_source_data(every, data[0], mesh)]                # and without one run after another, the same for all replicas
    kept += [fixed_source_data(bind([i for i in pins if i != left_out], data[:1]), data[0], mesh) for left_out in pins]
    change = {}
    for d in data:
        inputs = operator_inputs(d, mesh, binding=every, born_kernels='resolved')
        rows = []
        for source in kept:
            op = TFMOperator.from_arrays(**{**{k: inputs[k] for k in DATA_INPUTS}, 'fixed_source': source},
                                         kernel_policy='binned_moment>two_moment', born_kernels='resolved')
            x, bins = rapid_scalars(op, check=False)['scalars'], overflow_sensitivity(op, None, [1e-3, 1.0])
            x.update(bins, O3=bins['readings']['O3']['ratio_to_l_eff_s'])
            rows.append({k: x[k] for k in (*OF_FIXED_SOURCE, *LAST_BIN)})
        for k, x in rows[0].items():
            change.setdefault(k, []).append([row[k] - x for row in rows[1:]])
    return {k: np.mean(x, axis=0).tolist() for k, x in change.items()}


OF_FIXED_SOURCE = ('Lambda_c_op_s', 'l_eff_s', 'l_eff_eq37_as_printed_s', 'alpha_pk_per_s', 'alpha_rapid_per_s',
                   'l_eff_over_Lambda_c_op', 'Lambda_c_op_over_k_s')
LAST_BIN = ('O3', 'mass_share_at_and_above', 'first_moment_share_at_and_above')


@part('fixed-source-runs-A', runs=('triga', 'triga_A', None), kernels=('triga-fixed-source', None, 'A'))
def fixed_source_runs_a(runs, kernels):
    return {'_without_one_run.A': (fixed_source_changes('A', runs, kernels), None)}


@part('fixed-source-runs-R1', runs=('triga', 'triga_R1', None), kernels=('triga-fixed-source', None, 'R1'))
def fixed_source_runs_r1(runs, kernels):
    return {'_without_one_run.R1': (fixed_source_changes('R1', runs, kernels), None)}


FLOWS = {                                       # label: (kind of the heads, core transit time, circuit time) [s]
    'mixed heads': ('mixed', 9.4, 25.2), 'plug flow in the heads': ('plug_compartment', 9.4, 25.2),
    'shorter core transit': ('mixed', 8.4, 25.2),
    'loop time 10 % longer': ('mixed', 9.4, 25.62903940895434),
    'loop time 10 % shorter': ('mixed', 9.4, 24.770960591045657)}


def exact_kernel(op, modes, detectors):
    """K at the frequencies W61 with residuals in extended precision, and the condition number at the lowest one: the
    critical pair of the stored matrix by bordered Newton steps, then iterative refinement of the deflated solve."""
    from scipy.linalg import lu_factor, lu_solve
    long, clong = np.longdouble, np.clongdouble
    k0 = np.asarray(op._K0n)
    n = k0.shape[0]
    x, mu, k_long = np.asarray(op.x0).astype(long), long(1), k0.astype(long)
    for _ in range(4):
        m = np.zeros((n + 1, n + 1))
        m[:n, :n], m[:n, n], m[n, :n] = k0 - float(mu) * np.eye(n), -x.astype(float), 1.0
        d = lu_solve(lu_factor(m), np.append(-(k_long @ x - mu * x).astype(float), float(1 - x.sum())))
        x, mu = x + d[:n], mu + long(d[n])
    x0, critical = x.astype(float), np.eye(n).astype(long) - k_long / mu
    p, out, condition = int(np.argmax(x0)), [], None
    for w in W61:
        s = 1j * w
        a, da = (m if isinstance(m, np.ndarray) else m.toarray() for m in (op.I_minus_K(s), op.dA(s)))
        if condition is None:
            condition = float(np.linalg.cond(a, 1))
        q = np.column_stack([m.vector(op, s) for m in modes])
        r = np.vstack([d.row(op, s) for d in detectors])
        direct = np.array([[m.direct(op, s, d) for m in modes] for d in detectors], dtype=complex)
        exact, dax = critical.astype(clong) + da.astype(clong) / mu, da @ x0
        sigma = complex(op.psi @ dax)
        b = a.copy()
        b[:, p] = dax / sigma
        lu = lu_factor(b)

        def solve(v):
            u = lu_solve(lu, v)
            along = u[p] / sigma
            u[p] = 0.0
            return u + x0[:, None] * along
        z = solve(q).astype(clong)
        for _ in range(8):
            dz = solve((q - exact @ z).astype(complex))
            z = z + dz
            if np.abs(dz).max() < 1e-18 * np.abs(z).max():
                break
        out.append((r.astype(clong) @ z).astype(complex) + direct)
    return np.array(out), condition


def unrefined(build):
    """What ``build`` returns when the operator takes the critical pair of the eigensolver without a refinement."""
    from msrnoise.tfm import operator
    refined = operator.perron
    operator.perron = lambda k0, v0=None, *, refine=0: refined(k0, v0=v0)
    try:
        return build()
    finally:
        operator.perron = refined


def change(k, ref):
    """Largest |k - ref| over the frequencies over the largest |ref|, worst pair of detector and mode."""
    return float((np.abs(k - ref).max(axis=0) / np.abs(ref).max(axis=0)).max())


def msre_regions():
    """Modes and detectors of the kernel case on mesh C2, by region."""
    import yaml
    from msrnoise import tfm
    case = yaml.safe_load((ROOT / 'configs/tfm/rerun_msre_C2.yaml').read_text(encoding='utf-8'))
    cells = {r['id']: r['bins'] if 'bins' in r else list(range(*r['bin_range'])) for r in case['regions']}
    pick = [dict(region=cells.get(x.get('region')), label=x.get('region')) for x in case['modes']]
    modes = [(tfm.SourceMode if x['kind'] == 'source' else tfm.ProductionScalingMode)(**a) for x, a in zip(case['modes'], pick)]
    detectors = [tfm.Detector(x['kind'], region=cells.get(x.get('region')), label=x.get('region')) for x in case['detectors']]
    return modes, detectors


@part('near-critical', **SALT_2)
def near_critical(runs, columns):
    """The refinement of the critical pair of the MSRE operators: static fuel twice (as a solid and as salt at rest), and five
    prescribed flows, for each of the five runs. Only the accuracy of the solves is kept."""
    from msrnoise import tfm
    from msrnoise.tfm import flow, readers, validate
    from msrnoise.tfm.operator import build_operator, moment_set, pool_moment_sets
    replicas = open_datasets(runs)
    bound = validate.bind_delayed_columns(open_datasets(columns), replicas, mesh='C2').columns
    shapes = pool_moment_sets([moment_set(r, 'C2') for r in replicas])
    volumes = readers.rules_of(replicas[0].producer).flow_volumes(replicas[0], 'C2')['arrays']
    fueled = volumes['fueled_bins'] != 0
    salt = np.where(fueled, volumes['salt_eq_volume'], 0.0)
    flows = {'static': None, 'salt at rest': flow.stagnant_network(salt.size, np.flatnonzero(fueled), volumes=salt)}
    for label, (heads, core, circuit) in FLOWS.items():
        flows[label] = flow.msre_network(salt, 'C2', heads=heads, tau_core_s=core, tau_circuit_s=circuit, return_fraction=1.0)
    modes, detectors = msre_regions()
    rows = []
    for network in flows.values():
        for r in replicas:
            def build(r=r, network=network):
                return build_operator(r, 'C2', kernel_policy='two_moment', shape_moments=shapes, flow=network,
                                      delayed_columns=bound)
            op = build()
            exact, condition = exact_kernel(op, modes, detectors)
            info = op.perron['refine']
            rows.append([info['null_residual_componentwise_before'], info['null_residual_componentwise_after'],
                         info['dx0_max_rel'], abs(info['dk_rel']), change(tfm.solve(op, W61, modes, detectors).K, exact),
                         change(tfm.solve(unrefined(build), W61, modes, detectors).K, exact), condition])
    backward = highest(tfm.solve(build_operator(r, 'C2', kernel_policy='two_moment', shape_moments=shapes), W61, modes,
                                 detectors).backward_error.max() for r in replicas)
    x = np.array(rows)
    found = {'residual.before': x[:, 0].max(), 'residual.after.lowest': x[:, 1].min(), 'residual.after.highest': x[:, 1].max(),
             'vector': x[:, 2].max(), 'k': x[:, 3].max(), 'error.after': x[:, 4].max(), 'error.before': x[:, 5].max(),
             'backward_error': backward, 'operators': len(rows), 'operators.static': len(flows) - len(FLOWS),
             'operators.displaced': len(FLOWS)}
    out = {f'near_critical.{k}': (v, None) for k, v in found.items()}
    return {**out, 'text.condition_number.lowest': (x[:, 6].min(), None), 'text.condition_number.highest': (x[:, 6].max(), None)}


def medium():
    """The one-speed medium of rerun.yaml, with the total cross section and the precursors as msrnoise takes them."""
    from tfm_rerun import read_config
    m = read_config()['one_speed_medium']
    cross = {'sigma_t': 1 / (3 * m['D']), 'sigma_a': m['sigma_a'], 'nu_sigma_f': m['nu_sigma_f'], 'v': m['v']}
    return m, cross, [{'beta': m['beta'], 'lambda': m['lambda']}]


def box_exact():
    m, _, _ = medium()
    life = 1 / (m['v'] * m['sigma_a'])
    return {'k': m['nu_sigma_f'] / m['sigma_a'], 'beta': m['beta'], 'generation_time': 1 / (m['v'] * m['nu_sigma_f']),
            'mean_time': life, 'second_moment_ratio': 1.0}


@part('one-speed-exact')
def one_speed_exact():
    """Exact values of the one-speed media and the critical values of the tests; no run."""
    from msrnoise.tfm import hotelling_critical, sidak_t
    exact = box_exact()
    out = {f'one_speed.{k}.exact': v for k, v in exact.items()}
    out.update({'one_speed.generation_time': exact['generation_time'], 'one_speed_box.t_critical': sidak_t(10, 5, 0.99),
                'one_speed_box.t2_critical': hotelling_critical(10, 13, 0.99),
                'one_speed_slab.t2_critical': hotelling_critical(10, 13 * 20, 0.99)})
    top = {}
    for bins in (20, 50):
        s = slab(bins)
        top[bins] = np.abs(s['transport']).max()
        for term in TERMS:
            x = np.abs(s[term])
            out[f'one_speed_slab.{bins}_bins.{term}.largest'] = x.max()
            out[f'one_speed_slab.{bins}_bins.{term}.fraction'] = x.max() / top[bins]
    out.update({'one_speed_slab.max_response': top[50], 'one_speed_slab.mesh_term.width_ratio': (5 / 2) ** 2,
                'one_speed_slab.mesh_term.ratio': out['one_speed_slab.20_bins.mesh.largest']
                / out['one_speed_slab.50_bins.mesh.largest'],
                'one_speed_slab.kernel_form.frequency': W61[np.abs(s['kernel_form']).max(axis=(1, 2)).argmax()],
                'one_speed_slab.kernel_form.summary': out['one_speed_slab.50_bins.kernel_form.fraction'],
                'one_speed_slab.transport_minus_diffusion.highest': np.abs(s['transport_minus_diffusion'][-1]).max() / top[50]})
    return {k: (v, None) for k, v in out.items()}


@part('one-speed-box', runs=('one-speed/box', None, None))
def one_speed_box(runs):
    from msrnoise import analytical, tfm
    m, _, precursors = medium()
    exact, data, rows, beta_off, decay_off = box_exact(), open_datasets(runs), [], [], []
    for d in data:
        delayed = np.asarray(d.load('delayed_nu_fission_global', None), dtype=float)
        decays = np.asarray(d.load('decay_rate', None), dtype=float)
        beta_off += [largest(delayed / d.load('nu_fission_tl', mesh).sum() / m['beta'] - 1) for mesh in sorted(d.meshes)]
        decay_off.append(largest(decays / delayed / m['lambda'] - 1))

    def keep(kind, label, op, response, d):
        if kind == 'replica':
            m0, m1, m2 = np.asarray(d.load('nu_fission_mom', 'B1')).sum(axis=(1, 2))
            p = op.parameters()
            rows.append([op.k, p['operator']['beta'], p['p3']['Lambda_TFM_s'], m1 / m0, m0 * m2 / (2 * m1 ** 2)])
    kernels = tfm.replica_kernels(data, 'B1', W61, [tfm.AbsorptionMode(one_group=True, label='uniform')],
                                  [tfm.Detector('production')],
                                  shape_source='own', pooled_estimate=False, loo=False, on_operator=keep)
    reference = analytical.g_uniform_1g(W61, 1.0, m['v'], m['nu_sigma_f'], precursors) * m['sigma_a']
    out = {'one_speed_box.beta_identity': (highest(beta_off), None), 'one_speed_box.lambda_identity': (highest(decay_off), None),
           'one_speed_box.t2': (largest_t2(kernels.K, reference[:, None, None]), None)}
    for name, x in zip(exact, np.array(rows).T):
        u = se(x)
        out.update({f'one_speed.{name}.mean': (x.mean(), u), f'one_speed.{name}.t': ((x.mean() - exact[name]) / u, None),
                    f'one_speed.{name}.difference': (100 * (x.mean() / exact[name] - 1), 100 * u / exact[name])})
    return out


def highest_or_reason(values):
    values = list(values)
    return next((x for x in values if isinstance(x, str)), None) or highest(values)


def largest_t2(kernels, reference):
    """Largest Hotelling T^2 of the replica mean against a reference, at 13 of the 61 frequencies."""
    from msrnoise.tfm import hotelling_t2, locate_gate_omega
    at = locate_gate_omega(W61)['indices']
    return float(np.max(hotelling_t2(kernels[:, at], reference[at])['T2']))


TERMS = ('transport_minus_diffusion', 'mesh', 'kernel_form', 'finite_volume')
SLAB_CM, MODES, MODES_MOMENTS = 100.0, 2 ** 17, 2 ** 20            # width; cosine modes of the kernels and of the moments


def slab(bins):
    """The slab with a source modulated from 0 to 10 cm and ten detectors of 10 cm: exact transport response, series TFM on
    these bins, and the terms that lead from it to the finite-volume diffusion solution."""
    from msrnoise import tfm
    from msrnoise.mesh import slab_1d
    m, cross, precursors = medium()
    edges = np.linspace(0.0, SLAB_CM, bins + 1)

    def cells(j):
        return (np.arange(bins) * 10 // bins) == j
    modes = [tfm.ProductionScalingMode(region=cells(0), label='source')]
    detectors = [tfm.Detector('births', region=cells(j), label=str(j)) for j in range(10)]
    series = tfm.SlabSeriesTFM(edges, precursors=precursors, model='transport', n_terms=MODES,
                               n_terms_moments=MODES_MOMENTS, **cross)
    diffusion = tfm.SlabSeriesTFM(edges, precursors=precursors, model='diffusion', n_terms=MODES, **cross)
    two_moment, exact = (tfm.solve(series.operator('pooled', kind), W61, modes, detectors).K for kind in ('two_moment', 'exact'))
    xt, xd = (x.continuous_response(W61, modes, detectors)['K'] for x in (series, diffusion))
    volumes = tfm.ManufacturedTFM(slab_1d(SLAB_CM, bins), {k: m[k] for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')} | {'u': 0.0},
                                  precursors)
    return {'modes': modes, 'detectors': detectors, 'edges': edges, 'transport': xt, 'two_moment': two_moment,
            'transport_minus_diffusion': xt - xd, 'mesh': exact - xt, 'kernel_form': two_moment - exact,
            'finite_volume': xd - volumes.fv_response(W61, modes, detectors)['K']}


def slab_moments(data, mesh, edges):
    """Largest |z| of the element moments against the series, the largest share above 4.81, and the largest change by the
    truncation of the series in standard errors; elements with a relative standard error below 10 %."""
    from msrnoise import analytical
    _, cross, _ = medium()
    x = np.array([np.asarray(d.load('nu_fission_mom', mesh)) / np.asarray(d.load('birth_fraction', mesh)) for d in data])
    exact, shorter = (analytical.slab_element_moments(edges, model='transport', n_terms=n, **cross)
                      for n in (MODES_MOMENTS, 2 ** 18))
    u = se(x)
    on = u < 0.10 * np.abs(exact[:3])
    z = np.where(on, np.abs(x.mean(axis=0) - exact[:3]) / np.where(u > 0, u, np.inf), 0.0)
    tail = np.where(on, np.abs(exact - shorter)[:3] / np.where(u > 0, u, np.inf), 0.0)
    if not on.any(axis=(1, 2)).all():             # of one of the moments
        return NO_ELEMENT, NO_ELEMENT, NO_ELEMENT
    share = ((z > 4.81).sum(axis=(1, 2)) / on.sum(axis=(1, 2))).max()
    return z.max(), 100 * share, tail.max()


@part('one-speed-slab', runs=('one-speed/slab', None, None))
def one_speed_slab(runs):
    from msrnoise import tfm
    data, out, kernels, references, moments, largest_z = open_datasets(runs), {}, [], [], [], {}
    for bins in (20, 50):
        s, mesh = slab(bins), f'X{bins}'
        k = tfm.replica_kernels(data, mesh, W61, s['modes'], s['detectors'], shape_source='own', pooled_estimate=False, loo=False).K
        kernels.append(k)
        references.append(s['two_moment'])
        u = tfm.field_stats(k).se
        off, top = np.abs(k.mean(axis=0) - s['transport']), np.abs(s['transport']).max()
        i = np.unravel_index(off.argmax(), off.shape)
        largest_z[bins] = off[i] / u[i]
        out[f'one_speed_slab.against_transport.{mesh}'] = 100 * off.max() / top
        for term in TERMS:
            out[f'one_speed_slab.{bins}_bins.{term}.over_standard_error'] = (np.abs(s[term]) / u).max()
        out[f'text.one_speed_slab.kernel_form.{mesh}'] = out[f'one_speed_slab.{bins}_bins.kernel_form.over_standard_error']
        j = np.unravel_index((np.abs(s['kernel_form']) / u).argmax(), u.shape)
        out[f'one_speed_slab.mesh_term.at_highest.{mesh}'] = np.abs(s['mesh'][j]) / u[j]
        t = np.abs(s['transport_minus_diffusion'][0])
        out['one_speed_slab.transport_minus_diffusion.lowest'] = t.max() / u[0].ravel()[t.argmax()]
        moments.append(slab_moments(data, mesh, s['edges']))
        out[f'one_speed_slab.moments.largest.{mesh}'] = moments[-1][0]
    out.update({'one_speed_slab.moments.share': highest_or_reason(m[1] for m in moments),
                'one_speed_slab.series_tail': highest_or_reason(m[2] for m in moments),
                'one_speed_slab.t2': largest_t2(np.concatenate(kernels, axis=2), np.concatenate(references, axis=1)),
                'one_speed_slab.against_transport.standard_errors': highest(largest_z.values())})
    return {k: (v, None) for k, v in out.items()}




@part('kernel-form', runs=(TYPES, None, None))
def kernel_form(runs):
    """TRIGA, mesh R1: what the spread of the mean times of the elements, and the form of their kernels, change in the
    response, each beside the change of the point-kinetics form with the same parameters."""
    from msrnoise import tfm
    from msrnoise.tfm.compare import pk_parameters_tfm_own, pk_reference
    from msrnoise.tfm.operator import (DATA_INPUTS, MomentSet, TFMOperator, build_operator, moment_set, operator_inputs,
                                       pool_moment_sets)
    data, omega = open_datasets(runs), W61[W61 > 9.99]
    modes, detectors = [tfm.ProductionScalingMode(), tfm.SourceMode()], [tfm.Detector('births'), tfm.Detector('production')]
    shapes = pool_moment_sets([moment_set(d, 'R1') for d in data])

    def one_time(m, t):
        """The moments of exponential kernels with the mean time t in every element."""
        def same(a):
            return None if a is None else np.stack([a[0], t * a[0], 2 * t * t * a[0]])
        return MomentSet(same(np.asarray(m.prompt)), same(np.asarray(m.delayed)), same(m.total), m.delayed_origin, m.delayed_kappa)

    def responses(op):
        point = pk_reference(pk_parameters_tfm_own(op), omega, modes, detectors).K
        return tfm.solve(op, omega, modes, detectors).K - point, point
    rows, points = [], []
    for d in data:
        inputs = operator_inputs(d, 'R1')
        base = {k: inputs[k] for k in DATA_INPUTS}
        full, point = responses(build_operator(d, 'R1', kernel_policy='two_moment', shape_moments=shapes))
        exponential = TFMOperator.from_arrays(**base, kernel_policy='exponential')
        time = exponential.parameters()['operator']['Lambda_c_s']
        single, _ = responses(TFMOperator.from_arrays(**{**base, 'moments': one_time(inputs['moments'], time)},
                                                      kernel_policy='exponential'))
        spread, _ = responses(exponential)
        rows.append([spread - single, full - spread])
        points.append(point)
    rows, point, out = np.mean(rows, axis=0), np.mean(points, axis=0), {}
    for i, lowest in enumerate((1, 2, 3), 1):
        on = (omega >= 10.0 ** lowest * (1 - 1e-9)) & (omega <= 10.0 ** (lowest + 1) * (1 + 1e-9))
        for name, x in zip(('time_spread', 'kernel_form'), rows):
            out[f'text.series.{name}.{i}'] = (100 * change(x[on] + point[on], point[on]), None)
    return out


POOLED_SEEDS = (1, 2, 3, 16, 17, 18, 19, 20)


@part('pooled-point-kinetics', runs=('triga', POOLED_SEEDS, None))
def pooled_point_kinetics(runs):
    """TRIGA, mesh R1: the matrices of eight runs summed, every flight time zero, response of the production to a scaling of the
    production at 1 rad/s against point kinetics, with a detector that counts every neutron equally and one that weights them
    by their importance."""
    total, decay = None, None
    for path in runs:
        _, z = open_arrays(path)
        parts = [z['r1_bt_prompt_nu_fission_mean'], z['r1_bt_delayed_nu_fission_mean']]        # type, bin, bin(, family)
        parts = [np.stack([x[0], x[1:].sum(axis=0)]) for x in parts]
        total = parts if total is None else [a + b for a, b in zip(total, parts)]
        decay = np.asarray(ifp(z)['decay'])
    prompt, late = total
    births = np.stack([prompt.sum(axis=(0, 2)), late.sum(axis=(0, 2, 3))])                      # prompt-born, delayed-born
    scale = births.sum()
    births = births / scale
    on = births > 0
    x0, first = np.r_[births[0][on[0]], births[1][on[1]]], int(on[0].sum())

    def per_birth(m):
        return np.hstack([m[t][:, on[t]] / scale / births[t][on[t]] for t in (0, 1)])
    p = per_birth(prompt)[on[0]]
    f = np.stack([per_birth(late[..., i])[on[1]] for i in range(late.shape[-1])])
    a = np.vstack([p, f.sum(axis=0)])
    k = (a @ x0).sum() / x0.sum()
    weights = np.ones(x0.size)
    for _ in range(300):
        weights = weights @ a / k
    weights /= weights @ x0
    beta = np.array([weights[first:] @ g @ x0 for g in f]) / k
    late_part = decay / (decay + 1j)
    b = np.vstack([p, np.einsum('f,fij->ij', late_part, f)]) / k
    n = np.linalg.solve(np.eye(x0.size) - b, b @ x0) + x0
    point = (beta * (1 - late_part)).sum()
    return {f'text.point_kinetics.{name}.triga_R1': (abs(v @ (a / k) @ n * point - 1), None)
            for name, v in (('unweighted', np.ones(x0.size)), ('weighted', weights))}


EARLIER = dict(runs=(TYPES, None, None), kernels=('triga-earlier-fixed-source', None, 'R1'))


@part('diffusion-cross-sections', rates=('diffusion-cross-sections', None, None))
def diffusion_cross_sections(rates):
    """Coefficients of the two-group diffusion model of the TRIGA: from all runs, then without one after another."""
    import tfm_paper_diffusion as two_group
    cross = [two_group.read_rates(p / 'statepoint.150.h5') for p in rates]
    full = two_group.coefficients(cross)
    return {'_cross_sections': ([full, *(two_group.coefficients(cross[:i] + cross[i + 1:], full['kept'])
                                         for i in range(len(cross)))], None)}


@part('diffusion-matrices', **EARLIER)
def diffusion_matrices(runs, kernels):
    """TRIGA, mesh R1: response of the production in the core, and in each layer, to a relative change of the production in the
    same place, with the delayed fractions and the generation time: from all runs, then without one after another."""
    from msrnoise import tfm
    from msrnoise.tfm import validate
    data = open_datasets(runs)
    layers = [list(range(100 * i, 100 * i + 100)) for i in range(3, 10)] + [None]                 # the last is the core
    beta, time = [], []

    def note(kind, label, op, response, d):
        p = op.parameters()['operator']
        beta.append(p['beta_by_family'])
        time.append(p['Lambda_c_s'])
    k = tfm.replica_kernels(
        data, 'R1', W61, [tfm.ProductionScalingMode(region=x) for x in layers],
        [tfm.Detector('production', region=x, normalize='own', delayed_production='fission') for x in layers],
        kernel_policy='binned_moment>two_moment', binding=validate.bind_fixed_source_set(open_datasets(kernels), data, mesh='R1'),
        pooled_estimate=False, loo=False, on_operator=note).K
    k, beta, time, every = np.diagonal(k, axis1=2, axis2=3), np.array(beta), np.array(time), list(range(len(k)))
    return {'_matrices': ([{'modulus': np.abs(k[on].mean(axis=0)), 'beta': beta[on].mean(axis=0), 'time': time[on].mean()}
                           for on in [every, *(every[:i] + every[i + 1:] for i in every)]], None)}


def diffusion(parts):
    """TRIGA, mesh R1: the diffusion model against the matrices, {id: (value, {set: standard deviation for one run, runs, degrees
    of freedom})}, from leaving out one run of the cross sections, or one of the matrices, after another; the two fixed-source
    runs are used together."""
    if not {'_cross_sections', '_matrices'} <= set(parts):
        return {}
    import tfm_paper_diffusion as two_group
    cross, matrices = [two_group.model(x) for x in parts['_cross_sections'][0]], parts['_matrices'][0]

    def values(s, m):
        return two_group.compare(s, W61, np.array(m['modulus']), np.array(m['beta']), m['time'])
    found = values(cross[0], matrices[0])
    tables = [values(cross[0], m) for m in matrices[1:]], [values(s, matrices[0]) for s in cross[1:]]

    def spread(name, value):
        each = (scatter_of(value, [v[name] for v in table]) for table in tables)
        return {n: x for n, x in zip((TYPES, 'diffusion-cross-sections'), each) if x}
    return {f'text.diffusion.{name}': (float(v), spread(name, v)) for name, v in found.items()}


@part('near-critical-triga', **EARLIER)
def near_critical_triga(runs, kernels):
    """TRIGA, mesh R1: change of the response by the refinement of the critical pair."""
    from msrnoise import tfm
    from msrnoise.tfm import validate
    from msrnoise.tfm.operator import build_operator, moment_set, pool_moment_sets
    data = open_datasets(runs)
    bound = validate.bind_fixed_source_set(open_datasets(kernels), data, mesh='R1')
    shapes = pool_moment_sets([moment_set(d, 'R1') for d in data])
    modes, detectors = [tfm.ProductionScalingMode(), tfm.SourceMode()], [tfm.Detector('births'), tfm.Detector('production')]
    worst = 0.0
    for d in data:
        def build(d=d):
            return build_operator(d, 'R1', kernel_policy='binned_moment>two_moment', binding=bound, shape_moments=shapes)
        refined, plain = (tfm.solve(op, W61, modes, detectors).K for op in (build(), unrefined(build)))
        worst = highest((worst, change(plain, refined)))
    return {'near_critical.triga': (worst, None)}


# ---------------------------------------------------------------- the command

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog=__doc__.split('\n\n', 2)[2],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True, help='work directory of tools/tfm_rerun.py')
    ap.add_argument('--out', type=Path, required=True, help='new directory for the table')
    ap.add_argument('--jobs', type=int, default=4, help='runs read at the same time (default 4; each takes about 2 GB)')
    ap.add_argument('--reuse', type=Path, action='append', default=[], help='OUT of an earlier call: take its parts/')
    ap.add_argument('--only', nargs='+', metavar='PART', help='read these sets or make these parts only, without a comparison')
    ap.add_argument('--numbers', type=Path, default=NUMBERS, help='list of the printed numbers')
    ap.add_argument('--expected', type=Path, default=EXPECTED, help='expected values')
    ap.add_argument('--write-expected', type=Path, metavar='FILE',
                    help='write the computed values to a new file of expected values')
    a = ap.parse_args(argv)
    try:
        return run(a)
    except (InputError, OSError) as exc:
        print(f'tfm_paper_numbers: {exc}', file=sys.stderr)
        return 2
    except DAMAGED as exc:
        print(f'tfm_paper_numbers: a file of kernels in {a.work / "evaluate"} is damaged ({exc})', file=sys.stderr)
        return 2
    except Exception:                       # 1 is kept for a comparison that did not pass
        import traceback
        traceback.print_exc()
        return 2


def run(a):
    from tfm_rerun import read_config, run_sets
    need(a.work.is_dir(), f'{a.work} is not a directory')
    need(not a.out.exists(), f'{a.out} exists; results are not overwritten')
    need(a.jobs > 0, '--jobs must be positive')
    need(a.write_expected is None or not a.write_expected.exists(), f'{a.write_expected} exists')
    listed = load_json(a.numbers, 'tfm-paper-numbers/3')
    entries, digest = listed['numbers'], sha256(a.numbers)
    wanted = {e['id']: e for e in entries}
    expected = None if a.write_expected or a.only else load_json(a.expected, EXPECTED_FORMAT)
    if expected:
        need('few_histories' in expected, f'{a.expected} has no few_histories')
        need(expected.get('numbers_sha256') == digest, f'{a.expected} belongs to another list of numbers than {a.numbers}')
    sets = run_sets(read_config())
    unknown = sorted(set(a.only or ()) - set(REDUCE) - set(PARTS))
    need(not unknown, f'unknown part {", ".join(unknown)}; there are {", ".join([*REDUCE, *PARTS])}')
    a.out.mkdir(parents=True)
    only = set(a.only) if a.only else set(REDUCE) | set(PARTS)
    records, notes, complete, each, lengths = read_runs(a.work, sets, a.out, a.reuse, only, a.jobs)
    parts, lost_parts = make_parts(a.work, sets, a.out, a.reuse, only, a.jobs)
    if a.only:
        print(f'written: {a.out / "parts"}')
        return 0
    cases, case_notes, case_complete, failed = read_cases(a.work, sets)
    need(not (failed and a.write_expected), f'no expected values from results that failed a check: {", ".join(failed)}')
    d = Runs(records, cases, parts, each)
    values, lost = compute(d, sets, wanted)
    broken = [x for x in lost_parts if BROKEN in x] + [f'{name} {text}' for name, _, text in lost if text.startswith(BROKEN)]
    lost_parts = [x for x in lost_parts if BROKEN not in x]
    need(not (broken and a.write_expected), f'no expected values: {"; ".join(broken)}')
    none = {}
    for k, (x, _) in values.items():
        if isinstance(x, str):
            none.setdefault(x, []).append(k)
    kernels = kernel_values(cases)
    if a.write_expected:
        before = load_json(a.expected, EXPECTED_FORMAT) if a.expected.is_file() else {}
        write_new(a.write_expected, expected_text(entries, values, kernels, digest, {
            x['id']: x['value'] for x in before.get('values', ())}, each, before.get('few_histories')))
    want = {} if expected is None else {
        x['id']: {**x, 'scatter': read_scatter(x.get('scatter', {}))} for x in expected['values']}
    groups = {g: all(v for n, v in complete.items() if n.split('/')[0] == g) and all(
        case_complete[c] for c, of in CASE_SET.items() if of == g) for g in listed['run_groups']}
    unlike = other_number(cases, expected['kernels']) if expected else {}
    resting = rest_on_shapes(d, unlike)
    rows, moved = [], shifts(expected['few_histories'], cases, sets) if expected else {}
    # A value of ours that scatters over the eigenvalue runs can be the same here without one run after another, as a difference
    # that is exactly zero. It has no scatter then, and is judged by ours.
    still = {n: Scatter(0.0 if len(records[n]) > 1 else None, len(records[n]), len(records[n]) - 1)
             for n in set(CASE_SET.values()) if records.get(n)}
    for e in entries:
        got, known, shift = values.get(e['id']), want.get(e['id'], {}).get('value'), moved.get(e['id'], NO_SHIFT)
        length = other_length(e['run_groups'] or (), lengths) if e['class'] == 'statistical' else None
        shift = NO_SHIFT if length else shift
        if got and not isinstance(got[0], str):
            got = got[0], {**{n: x for n, x in still.items() if n in want.get(e['id'], {}).get('scatter', ())}, **got[1]}
        verdict, limit, freedom, why = compare(e, got, want.get(e['id']), all(groups[g] for g in e['run_groups'] or ()), shift,
                                                length, resting.get(e['id']))
        other = resting.get(e['id']) if verdict == NOT_JUDGED and why in (FEWER, MORE) else None
        by = shift[0] if shift else None
        aim = None if known is None else known + (by or 0.0)
        errors = [standard_error(x) for x in (got[1] if got else {}, want.get(e['id'], {}).get('scatter', {}))]
        found = got[0] if got and not isinstance(got[0], str) else None
        reasons = (why, f'{e["side"]} {e.get("critical_value", "")}'.strip() if e.get('side') else None,
                   f'the paper: {e["corrected"]}' if e.get('corrected') else None,
                   'one run, its scatter from others' if verdict in JUDGED and e['id'] in SINGLE_REPLICA else None)
        rows.append({'id': e['id'], 'class': e['class'], 'printed': e['printed'], 'corrected': e.get('corrected'),
                     'unit': e['unit'], 'expected': known, 'shift': None if known is None else by, 'compared_with': aim,
                     'computed': None if found is None else plain(found),
                     'difference': None if found is None or aim is None else float(found - aim),
                     'standard_error': errors[0], 'expected_standard_error': errors[1],
                     'runs': {n: x.runs for n, x in got[1].items()} if got else {}, 'limit': limit,
                     'degrees_of_freedom': freedom, 'verdict': verdict,
                     'gives_printed': None if verdict == NOT_JUDGED and (length or other) else gives_printed(e, found),
                     'length': length if verdict == NOT_JUDGED and found is not None else None,
                     'number_of_runs': other,
                     'why': '; '.join(x for x in reasons if x) or None})
    kernel_rows = [] if expected is None else compare_kernels(kernels, expected['kernels'], moved, lengths, unlike)
    judged = [r['verdict'] for r in rows if r['class'] == 'statistical']
    good = (passes(judged) and passes([r['verdict'] for r in kernel_rows])
            and not any(r['class'] == 'exact' and r['verdict'] == 'outside' for r in rows))
    compared = [v for v in judged if v in JUDGED]
    good = good and not failed and not broken
    nothing = good and not compared and expected is not None
    good = good and not nothing
    notes += [f'{", ".join(n for n in lengths if lengths[n] == x)}: {x}, so {LENGTH_NOTE}'
              for x in dict.fromkeys(lengths.values())]
    beside = {r['kernel'].split()[0]: r['number_of_runs'] for r in kernel_rows if r['number_of_runs']}
    notes += [f'{", ".join(n for n in beside if beside[n] == x)}: {x}; the values above {SHAPES_MATTER_ABOVE:g} rad/s {NUMBER_NOTE}'
              for x in dict.fromkeys(beside.values())]
    notes += case_notes + lost_parts + broken + [f'{", ".join(k)}: {NO_NUMBER}{x}' for x, k in none.items()]
    result = {'passed': good, 'numbers': rows, 'kernels': kernel_rows, 'notes': notes,
              'summary': summary(rows, kernel_rows, notes, good, expected is None, nothing)}
    write_new(a.out / 'table.json', json.dumps(plain(result), indent=1) + '\n')
    write_new(a.out / 'table.txt', table_text(result))
    print('\n'.join(result['summary']))
    print(f'table: {a.out / "table.txt"}')
    return 0 if good else 1


def counted(n, thing):
    return f'{n} {thing}' + 's' * (n != 1)


def summary(rows, kernels, notes, good, writing, nothing=False):
    out = []
    for kind in ('exact', 'statistical', 'full only', 'reported', 'not rerun'):
        verdicts = [r['verdict'] for r in rows if r['class'] == kind]
        out.append(f'{kind}: ' + ', '.join(f'{verdicts.count(v)} {v}' for v in dict.fromkeys(verdicts)))
    if kernels:
        verdicts = [r['verdict'] for r in kernels]
        out.append('kernels: ' + ', '.join(f'{verdicts.count(v)} {v}' for v in dict.fromkeys(verdicts)))
    out += [f'outside: {r["id"]}: {show(r["computed"])}, expected {show(r["compared_with"])}'
            for r in rows if 'outside' in r['verdict']]
    out += [f'{"note" if any(x in n for x in (PARTIAL_SOURCE, NO_NUMBER, LENGTH_NOTE, NUMBER_NOTE)) else "left out"}: {n}' for n in notes]
    if not writing:
        computed = [r for r in rows if r['class'] == 'statistical'
                    and (r['computed'] is not None or r['verdict'] == NOT_JUDGED)]
        judged = sum(r['verdict'] in JUDGED for r in computed)
        out.append(f'judged: {judged} of the {len(computed)} statistical numbers that these runs give, of '
                   f'{sum(r["class"] == "statistical" for r in rows)} in the paper')
        other = [sum(bool(np.any(r['shift'])) for r in x if r['shift'] is not None) for x in (computed, kernels)]
        if any(other):
            out.append(f'fewer fixed-source runs than behind the paper: {counted(other[0], "number")} and '
                       f'{counted(other[1], "kernel value")} are compared with our values moved by the shift that this gives '
                       '(column "shift")')
    return out + ['expected values written, nothing compared' if writing else 'passed' if good else
                  'nothing was judged' if nothing else 'NOT PASSED']


if __name__ == '__main__':
    sys.exit(main())
