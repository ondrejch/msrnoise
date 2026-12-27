"""A made-up work directory for ``scripts/tfm_paper_numbers.py`` whose answers are known in closed form.

Every matrix of a run with birth types is of rank one: a neutron of type j born in bin b leads to ``w[j, b] q[i, d]``
neutrons of type i in bin d, where the ``q`` add up to one and ``w`` is the importance. Then the births of the critical
state are ``q``, the eigenvalue is ``k = sum(w q)``, the importance is ``w`` (or its mean over the types that a grouping
puts together), and every parameter is a short sum (:func:`exact`). The matrices of the mesh series have a second, small
eigenvalue as well, so that the importance after n generations is known too (:class:`TwoModes`).

The runs of a set differ by random factors from a generator that is seeded with the name of the set and the seed.
"""
from __future__ import annotations

import functools
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

SERIES, TYPES, SINGLE = 'triga-mesh-series/mesh-r2', 'triga-mesh-series/birth-types', 'triga-single-replica'
BINS = 'msre-columns-and-time-bins/time-bins'
SEEDS = {'triga': range(1, 61), 'msre': range(1, 61), SERIES: range(1, 6), TYPES: range(1, 6), SINGLE: range(1, 2),
         'triga-five-generations': range(21, 33), 'triga-fixed-source': range(801, 805),
         'triga-random-sites': range(831, 839), 'msre-second-salt': range(1, 6), BINS: range(901, 903)}
HISTORIES = {'triga': 10_000_000, 'msre': 10_000_000, SERIES: 1_000_000, TYPES: 1_000_000, SINGLE: 1_000_000,
             'triga-five-generations': 10_000_000, 'triga-fixed-source': 20_000_000, 'triga-random-sites': 10_000_000,
             'msre-second-salt': 10_000_000, BINS: 10_000_000}
DECAY = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])
FAMILY = np.array([0.035, 0.18, 0.175, 0.385, 0.16, 0.065])            # of the delayed neutrons
PREFIX = {'A': '', 'R1': 'r1_', 'R2': 'r2_', 'Ap': 'ap_', 'R3': 'r3_', 'C1': 'C1_', 'C2': 'C2_'}
DIMS = {'A': (2, 1, 2), 'R1': (3, 2, 2), 'R2': (2, 3, 2), 'Ap': (2, 2, 1), 'R3': (2, 2, 3), 'C1': (2, 1, 2),
        'C2': (3, 1, 4)}
SIZE = {name: 2.0 + i for i, name in enumerate(DIMS)}                  # edge of the cubic bins [cm]
OMEGA = np.logspace(-2, 4, 61)
CASES = {'triga_A': 'triga', 'triga_R1': 'triga', 'msre_C1': 'msre', 'msre_C2': 'msre'}


def rng(*names):
    return np.random.default_rng(zlib.crc32('/'.join(map(str, names)).encode()))


def corner(mesh):
    return -SIZE[mesh] * np.array(DIMS[mesh]) / 2


# ------------------------------------------------------------ runs with birth types

def born_types(name, mesh, seed):
    """(w, q, times) of a run: importance and births by type and bin, and the time from birth to fission by type and bin
    of the new neutron; the prompt one is the same in every bin."""
    n = int(np.prod(DIMS[mesh]))
    fixed, g = rng(name, mesh), rng(name, mesh, seed)

    def noise(size, *shape):
        return 1 + size * g.standard_normal(shape)
    share = 0.0065 * noise(3e-4)
    q = np.empty((7, n))
    q[0] = fixed.uniform(0.5, 1.5, n) * noise(3e-3, n)
    q[1:] = fixed.uniform(0.5, 1.5, (6, n)) * noise(1e-2, 6, n)
    q[0] *= (1 - share) / q[0].sum()
    q[1:] *= (share * FAMILY / q[1:].sum(axis=1))[:, None]
    w = np.empty((7, n))
    w[0] = fixed.uniform(0.6, 1.4, n) * noise(3e-3, n)
    w[1:] = w[0] * (1.08 + 0.02 * np.arange(6))[:, None] * noise(1e-2, 6, n)
    w *= {'triga': 1.02, 'msre': 0.99}[name.split('-')[0]] / (w * q).sum() * noise(4e-4)
    base = {'A': 5.6e-5, 'R1': 5.2e-5, 'C1': 2.746e-4, 'C2': 2.75e-4}[mesh] * noise(5e-4)
    return w, q, base * np.concatenate([np.ones((1, n)), 1 + 0.1 * fixed.uniform(size=(6, n))])


GROUPS = {'blind': [range(7)], 'pooled': [range(1), range(1, 7)], 'family': [range(i, i + 1) for i in range(7)]}


def exact(w, q, times, grouping):
    """Eigenvalue, delayed fractions, and generation time when the types of a group are not told apart."""
    k = (w * q).sum()
    p = np.empty_like(w)
    for members in GROUPS[grouping]:
        i = list(members)
        p[i] = (w[i] * q[i]).sum(axis=0) / q[i].sum(axis=0)
    beta = (p * q).sum(axis=1)[1:] / k
    return {'k': k, 'beta_f': beta, 'beta': beta.sum(), 'time': (p * times * q).sum() / k ** 2, 'importance': p}


def probability(name, seed, time=5.13e-5, k=1.02):
    """What the iterated-fission-probability tallies of a run hold, and the values that follow from them."""
    g = rng(name, seed, 'ifp')
    k, time = k * (1 + 4e-4 * g.standard_normal()), time * (1 + 3e-3 * g.standard_normal())
    beta = 0.0071 * FAMILY * (1 + 2e-2 * g.standard_normal(6))
    n = 0.8 + 0.01 * g.standard_normal()
    values = {'k': k, 'time': time, 'beta': beta.sum(), 'beta_f': beta}
    return values, {'ifp_denom_mean': n, 'k_combined_mean': k, 'ifp_time_num_mean': n * k * time,
                    'ifp_beta_num_mean': n * beta.sum(), 'ifp_beta_num_by_family_mean': 3.0 * beta,
                    'decay_constant_per_s': DECAY}


def ifp_of(name, seed):
    if name == 'triga-five-generations':              # the histories of the run of the group triga with the same seed
        values, _ = probability('triga', seed)
        time = values['time'] * (0.997 + 1e-3 * rng(name, seed).standard_normal())
        n = 0.7
        return ({**values, 'time': time},
                {'ifp_denom_mean': n, 'k_combined_mean': values['k'], 'ifp_time_num_mean': n * values['k'] * time,
                 'ifp_beta_num_mean': n * values['beta'], 'ifp_beta_num_by_family_mean': values['beta_f'],
                 'decay_constant_per_s': DECAY})
    return probability(name, seed, *((2.75e-4, 0.99) if name.startswith('msre') else ()))


def box(mesh):
    dims = np.array(DIMS[mesh])
    p = PREFIX[mesh]
    return {p + 'mesh_dims': dims, p + 'mesh_lower_left': corner(mesh), p + 'mesh_upper_right': -corner(mesh)}


def with_birth_types(name, mesh, seed):
    """Arrays of a mesh of the replicas: production by type of the new and of the old neutron, and its moments."""
    w, q, times = born_types(name, mesh, seed)
    made = np.einsum('id,jb->ijdb', q, w * q)                                # new type, old type, new bin, old bin
    rows = made.sum(axis=1)                                                   # new type, new bin, old bin
    moments = np.stack([rows, times[:, :, None] * rows, 2 * times[:, :, None] ** 2 * rows])
    out = {'bt_nu_fission_mean': made.sum(axis=0), 'bt_delayed_nu_fission_mean': np.moveaxis(made[1:], 0, 3),
           'prompt_nu_fission_mom_mean': moments[:, 0]}
    if mesh in ('A', 'C1'):                                                   # the two forms of the delayed moments
        out['delayed_nu_fission_rowmom_mean'] = np.moveaxis(moments[:, 1:].sum(axis=3), 1, 2)
    else:
        out['delayed_nu_fission_mom_mean'] = np.moveaxis(moments[:, 1:], 1, 3)
    if mesh == 'A':
        out['nu_fission_mom_mean'] = moments.sum(axis=1)
    if mesh == 'R1':
        by_old = np.stack([made.sum(axis=0), np.einsum('id,ijdb->jdb', times, made)], axis=1)
        out.update({'nu_fission_mom_mean': moments.sum(axis=1), 'bt_nu_fission_mom_mean': by_old,
                    'bt_prompt_nu_fission_mean': made[0]})
    return {**{PREFIX[mesh] + k: v for k, v in out.items()}, **box(mesh)}


# ------------------------------------------------------------ runs of the mesh series

class TwoModes:
    """Production per birth ``k s v^T/(v.s) + mu u z^T/(z.u)`` with ``v.u = z.s = 0``: births s, importance v, and the
    importance after m generations ``k^m v/(v.s) + mu^m (1.u) z/(z.u)``."""

    def __init__(self, name, mesh, seed, k=1.02, mu=0.55, time=5e-5):
        n = int(np.prod(DIMS[mesh]))
        fixed, g = rng(name, mesh), rng(name, mesh, seed)
        self.s = fixed.uniform(0.8, 1.2, n) * (1 + 3e-3 * g.standard_normal(n))
        self.s /= self.s.sum()
        self.v = fixed.uniform(0.8, 1.2, n) * (1 + 3e-3 * g.standard_normal(n))
        u, z = np.where(np.arange(n) % 2, -1.0, 1.4), np.where(np.arange(n) % 2, -1.0, 1.0)
        self.u, self.z = u - self.v * (u @ self.v) / (self.v @ self.v), z - self.s * (z @ self.s) / (self.s @ self.s)
        self.k, self.mu = k * (1 + 4e-4 * g.standard_normal()), mu
        self.matrix = (self.k * np.outer(self.s, self.v) / (self.v @ self.s)
                       + mu * np.outer(self.u, self.z) / (self.z @ self.u))
        assert self.matrix.min() > 0
        self.times = time * fixed.uniform(0.7, 1.3, n) * (1 + 5e-4 * g.standard_normal())
        self.mean_square = self.times ** 2 * fixed.uniform(1.1, 1.3, n)       # half the second moment

    def importance(self, generations):
        return (self.v / (self.v @ self.s)
                + (self.mu / self.k) ** generations * self.u.sum() * self.z / (self.z @ self.u))

    def weighted_time(self, p):
        return (p * self.times * self.s).sum() / (p @ self.s)

    def truth(self):
        last = self.weighted_time(self.v)
        return {'k': self.k, 'time': last / self.k,
                **{f'after_{m}': self.weighted_time(self.importance(m)) / last - 1 for m in (5, 10)}}

    def arrays(self, mesh, whole=True):
        joint = self.matrix * self.s                                          # new bin, old bin
        t = np.stack([np.ones_like(self.times), self.times, 2 * self.mean_square])
        moments = t[:, :, None] * joint
        p = PREFIX[mesh]
        out = ({p + 'nu_fission_mom_mean': moments} if whole else
               {p + 'nu_fission_mean': joint, p + 'nu_fission_rowmom_mean': moments.sum(axis=2)})
        return {**out, **box(mesh)}


def series_time(name, mesh, seed):
    """Two sets on the same histories have the same matrices, and the runs of one seed go up and down together."""
    base = {'A': 5.6e-5, 'R1': 5.2e-5, 'R2': 5.16e-5, 'Ap': 5.22e-5, 'R3': 5.14e-5}[mesh]
    return base * (1 + 3e-3 * rng('series', seed).standard_normal())


def series_run(name, mesh, seed):
    return TwoModes(name, mesh, seed, time=series_time(name, mesh, seed))


def absorption_times(seed):
    """By birth type [s]."""
    return np.array([137.0, 79.0, 90.0, 100.0, 120.0, 130.0, 144.0]) * 1e-6 * (1 + 0.01 * rng('absorbed', seed).standard_normal())


# ------------------------------------------------------------ fixed-source runs

EDGES_A = np.concatenate([[0.0], np.logspace(-7, 1, 9)])
EDGES_B = np.array([0.0, 1e-4, 1e-3, 1e-2, 1.0])


def time_binned(name, seed):
    """(values, arrays): mean time in the whole model and on the mesh, and the shares after 1 ms."""
    g = rng(name, seed)
    n, mean, on_mesh = 0.9, 5.1e-5 * (1 + 1e-3 * g.standard_normal()), 5.05e-5 * (1 + 1e-3 * g.standard_normal())
    late = np.array([0.004, 0.0004]) * (1 + 1e-2 * g.standard_normal(2))
    slow = np.array([0.12, 0.02]) * (1 + 1e-2 * g.standard_normal(2))
    bins = np.array([[0.7 - late.sum(), 0.3, *late], [0.4 - slow.sum(), 0.6, *slow], np.ones(4)])
    m = np.outer([0.25, 0.75], [0.5, 0.5]) * 0.8
    return ({'mean_time': mean, 'matrix_mean_time': on_mesh, 'late_production': late.sum(), 'late_first_moment': slow.sum()},
            {'global_moments_mean': np.array([n, n * mean, 3 * n * mean ** 2]), 'M_mean': np.stack([m, on_mesh * m, m]),
             'edges_A_s': EDGES_A, 'edges_B_s': EDGES_B, 'time_bin_moments_B_mean': bins * np.array([[n], [n * mean], [1.0]])})


# ------------------------------------------------------------ files

def arrays_of(name, seed):
    if name in ('triga', 'msre'):
        out = {}
        for mesh in {'triga': ('A', 'R1'), 'msre': ('C2', 'C1')}[name]:
            out.update(with_birth_types(name, mesh, seed))
        return {**out, **ifp_of(name, seed)[1]}
    if name == SERIES:
        out = {'inverse_velocity_mean': np.full(3, 4e-5) * (1 + 0.01 * rng('flux', seed).standard_normal())}
        for mesh in ('A', 'R1', 'R2'):
            out.update(series_run(name, mesh, seed).arrays(mesh, whole=mesh == 'A'))
        return {**out, **ifp_of(name, seed)[1]}
    if name == SINGLE:
        out = {}
        for mesh in ('Ap', 'R1', 'R3'):
            out.update(series_run(name, mesh, seed).arrays(mesh, whole=mesh == 'R1'))
        return {**out, **ifp_of(name, seed)[1]}
    if name == TYPES:
        t = absorption_times(seed)
        share = np.outer([0.6, 0.4], [0.3, 0.7])
        absorbed = np.stack([np.ones(7), t, 2 * t ** 2], axis=1)[:, :, None, None] * share
        return {**with_birth_types('triga', 'R1', seed), 'bt_absorption_mom_mean': absorbed, **ifp_of(SERIES, seed)[1]}
    if name in ('triga-five-generations', 'msre-second-salt'):
        return ifp_of(name, seed)[1]
    return time_binned(name, seed)[1]


MESHES = {'triga': ('A', 'R1'), 'msre': ('C2', 'C1'), SERIES: ('A', 'R1', 'R2'), SINGLE: ('Ap', 'R1', 'R3'), TYPES: ('R1',)}
EXPORT = {'triga-fixed-source': 'export_R1', 'triga-random-sites': 'export_R1', BINS: 'export_C2'}


def folder(work, name, seed, export=None):
    return Path(work) / name / f'seed{seed:03d}' / (export or EXPORT.get(name, 'export'))


def write_export(path, seed, arrays, meshes=(), histories=1):
    """The arrays of a run and a manifest with their sha256."""
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / 'matrices.npz', **arrays)
    manifest = {'statepoint_metadata': {'seed': seed}, 'histories': histories,
                'meshes': {m: {'n_bins': int(np.prod(DIMS[m]))} for m in meshes},
                'artifacts_sha256': {'matrices.npz': hashlib.sha256((path / 'matrices.npz').read_bytes()).hexdigest()}}
    (path / 'manifest.json').write_text(json.dumps(manifest))
    return path


def write_run(work, name, seed, change=lambda arrays: None, **manifest):
    arrays = arrays_of(name, seed)
    change(arrays)
    return write_export(folder(work, name, seed), seed, arrays, MESHES.get(name, ()),
                        **{'histories': HISTORIES[name], **manifest})


# ------------------------------------------------------------ results of the kernel cases

MODES, DETECTORS = ('nu', 'lower', 'src'), ('births', 'production', 'middle')
PAIR = np.ix_((0, 1), (0, 2))                                                 # births, production; nu, src


def two_births(omega, beta, share, time):
    """Point model with two kinds of births, prompt and delayed, solved as linear equations at each frequency.

    ``share``: of the steady births by family; ``beta``: the same weighted by importance. A neutron leads to production
    after a time with the mean ``time``. The modes are a change of the production and a source of prompt-born neutrons
    of the steady shape; the detectors count the births and the production. Returns [frequency, detector, mode]."""
    prompt, late = (1 - beta.sum()) / (1 - share.sum()), beta / share          # importance of a birth
    n = len(beta)
    out = np.empty((len(omega), 2, 2), dtype=complex)
    for i, w in enumerate(omega):
        s = 1j * w
        delay = DECAY / (DECAY + s)
        births = np.concatenate([[1 - share.sum()], share * delay])            # of one neutron produced, by kind
        a = np.zeros((n + 2, n + 2), dtype=complex)                           # unknown: births by kind, production
        a[:n + 1, :n + 1] = np.eye(n + 1)
        a[:n + 1, -1] = -births
        a[-1, -1] = 1 + s * time
        a[-1, :n + 1] = -np.concatenate([[prompt], late])
        for j, forcing in enumerate((np.append(births, 0), np.eye(n + 2)[0])):
            x = np.linalg.solve(a, forcing)
            out[i, 0, j], out[i, 1, j] = x[:n + 1].sum(), x[-1] + (j == 0)
    return out


SHIFT = {'triga_R1': 1e-3 * np.array([1.0, -2.0, 3.0, -1.0]), 'triga_A': 1e-3 * np.array([-2.0, 1.0, 1.0, 2.5])}
OF_THE_OPERATOR = ('Lambda_c_op_s', 'l_eff_s', 'l_eff_eq37_as_printed_s', 'alpha_pk_per_s', 'alpha_rapid_per_s',
                   'l_eff_over_Lambda_c_op', 'Lambda_c_op_over_k_s')
LAST_BIN = {'mass_share_at_and_above': 'mass', 'first_moment_share_at_and_above': 'first', 'O3': 'ratio'}


def without_one_run(name):
    """What the values of a TRIGA case change by when one of the four fixed-source runs is left out, {name: [run]}."""
    x = case_values(name)
    value = {**{k: x['scalars'][k] for k in OF_THE_OPERATOR}, **{k: x['late'][v] for k, v in LAST_BIN.items()}}
    return {k: v.mean() * (1e-4 if k == 'l_eff_over_Lambda_c_op' else 2e-3) * rng('left out', name, k).standard_normal(4)
            for k, v in value.items()}


@functools.lru_cache
def case_values(name):
    """Made-up scalars of a kernel case by replica, and its arrays."""
    seeds, g = list(SEEDS[CASES[name]]), rng('case', name)
    fixed = 4 if name.startswith('triga') else 0
    n = len(seeds)

    def by_run(value, noise):
        return value * (1 + noise * g.standard_normal(n))
    time = by_run({'triga_A': 5.49e-5, 'triga_R1': 5.16e-5, 'msre_C1': 2.809e-4, 'msre_C2': 2.813e-4}[name], 1e-3)
    share = 0.0065 * FAMILY * (1 + 1e-3 * g.standard_normal((n, 6)))
    beta = 1.09 * share * (1 + 1e-3 * g.standard_normal((n, 6)))
    k = by_run(1.02, 4e-4)
    exact_k = np.array([two_births(OMEGA, *x) for x in zip(beta, share, time)])
    full = np.empty((n, 61, 3, 3), dtype=complex)
    full[:] = 100.0                                                           # not to be used by anything
    wiggle = 1 + 1e-3 * (g.standard_normal((n, 1, 2, 2)) + 1j * g.standard_normal((n, 1, 2, 2)))
    full[:, :, *PAIR] = exact_k * wiggle
    if name == 'triga_A':                                                     # what the case R1 is compared with
        full[:, :, *PAIR] = case_values('triga_R1')['coarse_K']
    ratio = 1 + (0.02 + 0.05j) * (OMEGA / 1e4)[:, None, None] ** 0.3 * np.array([[1.0, 0.9], [0.8, 0.7]])
    half = np.full((61, 3, 3), 9.0)
    half[:, *PAIR] = 1e-3 * (1 + OMEGA[:, None, None] ** 0.25) * np.array([[1.0, 1.2], [1.3, 1.1]])
    middle = np.full((61, 3, 3), 1.0)
    coarse = full[:, :, *PAIR] * ratio * (1 + 1e-3 * (g.standard_normal((n, 1, 2, 2)) + 1j * g.standard_normal((n, 1, 2, 2))))
    arrays = {'omega': OMEGA, 'K': full, 'cross_mesh_K': coarse, 'stats_band_rel_half_width': half,
              'stats_band_se_ker_over_se_rep': middle * np.linspace(0.1, 1.0, 61)[:, None, None],
              'stats_K_mean': full.mean(axis=0), 'stats_K_pooled': full.mean(axis=0) * 1.001,
              'stats_band_sys_half_width': np.abs(full.mean(axis=0)) * 1e-4, 'claim_claimed': OMEGA < 500.0,
              'K_variant_born_independent': full * (1 + 1e-4), 'pk_ifp_K': exact_k * 1.002,
              'static_births_per_group_and_bin': np.tile(np.array([[0.4, 0.3], [0.2, 0.1]]), (n, 1, 1)),
              'static_precursors_per_bin': (share / DECAY)[:, :, None] * np.array([0.25, 0.75])}
    if not fixed:                                                             # the replica means have a bias here
        g2, mean, up = rng('bias', name), full.mean(axis=0), ((OMEGA / 1e4) ** 0.3)[:, None, None]
        pooled, bias, own, added = (np.full((61, 3, 3), 9.0, dtype=kind) for kind in (complex, complex, float, float))
        a, b = (g2.standard_normal((2, 2)) + 1j * g2.standard_normal((2, 2)) for _ in range(2))
        size, factor = np.abs(mean[:, *PAIR]), np.array([[1.0, 1.3], [0.9, 1.1]])
        pooled[:, *PAIR] = mean[:, *PAIR] * (1 + 2e-3 * up * a)
        bias[:, *PAIR] = mean[:, *PAIR] * 5e-4 * up * b
        own[:, *PAIR] = 1e-3 * size * factor
        added[:, *PAIR] = 1e-3 * size * (OMEGA[:, None, None] / 300) ** 0.5
        arrays.update({'stats_K_pooled': pooled, 'stats_K_jackknife_bias': bias,
                       'stats_band_stat_half_width': own, 'stats_band_sys_half_width': added, 'stats_K_jackknife_se': own * 0.7})
    if fixed:
        shift = 1 + SHIFT[name][:, None, None, None, None]
        arrays.update({'kernel_set_loo_K': full * shift, 'kernel_set_loo_K_mean': (full * shift).mean(axis=1),
                       'stats_band_kernel_K_mean': full.mean(axis=0) * shift[:, 0] * 1.0005})
    beta_total, k_prompt = beta.sum(axis=1), by_run(1.0128, 4e-4)
    scalars = {'k': k, 'k_p': k_prompt, 'beta_op': beta_total, 'beta_prompt_method': beta_total * (1 + 1e-9),
               'l_eff_s': time * 1.0005, 'Lambda_c_op_s': time, 'alpha_rapid_per_s': by_run(-138.0, 3e-3),
               'alpha_pk_per_s': by_run(-137.0, 3e-3), 'alpha_ifp_per_s': by_run(-140.0, 3e-3), 'k_over_k_p': k / k_prompt,
               'l_eff_over_Lambda_c_op': by_run(1.0005, 1e-5), 'l_eff_eq37_as_printed_s': by_run(70.0, 1e-3) * time,
               'Lambda_TFM_p3_s': by_run(5.2e-5, 1e-3), 'Lambda_c_op_over_k_s': time / k,
               'beta_prompt_method_over_beta_op_minus_1': np.full(n, -2e-14),
               'k_over_k_p_times_one_minus_beta_op_minus_1': np.full(n, 3e-14)}
    delay = (beta / DECAY).sum(axis=1)
    return {'seeds': seeds, 'time': time, 'share': share, 'beta_f': beta, 'scalars': scalars, 'arrays': arrays,
            'half': half[:, *PAIR], 'K': full[:, :, *PAIR], 'coarse_K': coarse, 'exact_K': exact_k, 'delay': delay,
            'shift': SHIFT.get(name),
            'independent': time * (1 - 1e-3 * (1 + 0.1 * g.standard_normal(n))),
            'late': {k: by_run(v, 1e-3) for k, v in (('mass', 4e-3), ('first', 0.143), ('ratio', 0.86))}}


def write_case(work, name, seeds=None, verification_passed=True, change=lambda manifest, arrays: None):
    """The result of the step ``evaluate`` for the runs with these seeds."""
    x = case_values(name)
    use = [x['seeds'].index(s) for s in (seeds or x['seeds'])]
    arrays = {k: (v[use] if k in ('K', 'cross_mesh_K', 'K_variant_born_independent', 'pk_ifp_K') or k.startswith('static_')
                  else v[:, use] if k == 'kernel_set_loo_K' else v) for k, v in x['arrays'].items()}

    def listed(v):
        return np.asarray(v)[use].tolist()
    operator = [{'parameters': {'operator': {'delay_part_s': x['delay'][i], 'Lambda_c_s': x['time'][i],
                                             'beta_by_family': x['beta_f'][i].tolist()}}} for i in use]
    independent = [{'parameters': {'operator': {'Lambda_c_s': x['independent'][i]}}} for i in use]
    pooled = {'beta_p3': (1.0003, 1.0), 'Lambda_TFM_p3_s': (5.21e-5, 5.2e-5), 'Lambda_c_op_s': (x['time'].mean(), 1.0),
              **{f'beta_op_family_{f + 1}': (x['beta_f'][:, f].mean(), 1.0) for f in range(6)}}
    manifest = {
        'replicas': [{'label': f'seed{x["seeds"][i]}'} for i in use],
        'axes': {'modes': [{'id': m} for m in MODES], 'detectors': [{'id': d} for d in DETECTORS]},
        'parameters': {'primary': operator, 'born_independent': independent},
        'reporting': {
            'wp5': {'scalars': {k: {'per_replica': listed(v)} for k, v in x['scalars'].items()},
                    'rapid_slow': {'informative_band': {'headline': {'run_rad_s': [0.01, 25.0]}}},
                    'overflow_sensitivity': {
                        'mass_share_at_and_above': {'per_replica': listed(x['late']['mass'])},
                        'first_moment_share_at_and_above': {'per_replica': listed(x['late']['first'])},
                        'ratio_to_l_eff_s': {'O3': {'per_replica': listed(x['late']['ratio'])}}}},
            'statistics': {'scalars': {k: {'pooled': a, 'replicas': {'mean': b}} for k, (a, b) in pooled.items()}},
            'pk': {'parameters': [{'tfm_own': {'decay_constants_per_s': DECAY.tolist()}}]}}}
    if verification_passed is not None:
        manifest['verification_passed'] = verification_passed
    change(manifest, arrays)
    path = Path(work) / 'evaluate' / f'{name}-{len(use)}-seeds' / 'result'
    path.mkdir(parents=True)
    np.savez(path / 'tfm_kernel.npz', **arrays)
    (path / 'manifest.json').write_text(json.dumps(manifest))
    return path


def write_work(work):
    """Every run that the program reads itself. The runs that need a real export (the one-speed medium, the columns, the
    cross sections, the earlier fixed-source runs) are not there."""
    for name, seeds in SEEDS.items():
        for seed in seeds:
            write_run(work, name, seed)
    for seed in SEEDS['triga-fixed-source']:                                  # on the coarser mesh; only its sha256 is read
        write_export(folder(work, 'triga-fixed-source', seed, 'export_A'), seed, {'seed': seed})
    for name in CASES:
        write_case(work, name)
    return Path(work)
