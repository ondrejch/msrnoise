"""TASK-20261004-01 P1 acceptance: the standard multigroup prompt fission
spectrum. Every multigroup solver emits prompt fission as

    P_g = chi_p,g sum_h (1 - beta_h) nu_sigma_f,h phi_h,   beta_h = sum_i beta_ih,

with chi_p = medium chi_prompt (required for G >= 2, exactly [1.0] or
omitted for one group) and delayed neutrons born with each family's chi.

References (tests/exact_flowing.py; no msrnoise code):
* exact rational infinite-medium algebra for the flat mode of a reflecting
  uniform slab with tau = 0, r = 1 (R1): critical scale (2-G quadratic, 3-G
  cubic), flat spectrum, infinite-medium transfer function;
* a 60-digit decimal transfer-matrix solve of the finite slab (R3);
* the documented system matrix for the conditioning bound.

Gates (card, preregistered, with the post-results rule of 2026-10-04):
every original threshold on short slabs (L <= 30 cm); at L >= 100 cm the
same quantity against 1e3*eps*exp(sum_r kappa_r L_r) (eps = 2**-52, kappa_r
= max |Re eig A_r(omega)| over the tested omegas, exact_flowing.kappa). FV
convergence order >= 0.9 on meshes resolving the advected precursor wave,
k**2 dx L/2 <= 0.1 with k = omega/u, i.e. n >= 5 (omega L/u)**2 cells: the
meshes are (n0, 2 n0, 4 n0) with n0 the smallest multiple of 40 cells at or
above max(40, 5 (omega L/u)**2) (stated in _resolving_mesh before any run);
on the shipped 100 cm slab that applies at 0 (steady), 0.1, 1 and 10 rad/s
(100 and 1e3 rad/s need over 1e6 cells: reported, not gated).
Comparison metrics: per group, np.abs(ref).max() denominators, worst group.
"""
from __future__ import annotations

import decimal
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, flowing, mesh, mpact, perturbations, shooting
from msrnoise.workflows import run_case

import exact_flowing as exact

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
# P4 conversion 1 retired it from the harness kernel set (short-slab gate pinned
# in test_chi_prompt_margins.py); the kernel tier still resolves positionally
# via scripts/kernel_set.py, so the retirement stands. The module-level
# kernel_sensitive mark is removed with the retirement (REV-32a80b9-01):
# the mark now selects exactly KERNEL_SENSITIVE_MODULES, which excludes
# this module.

REPO_ROOT = Path(__file__).parents[1]
U, TAU = 20., 8.
OMEGAS = (.1, 1., 10., 100., 1e3)
ALL_OMEGAS = (0.,)+OMEGAS
SHORT, LONG = 30., 100.


def _shipped() -> tuple[dict, list[dict]]:
    d = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
    return d['medium'], d['precursors']


SHIP, SHIP_PRE = _shipped()

# A 3-group medium: prompt spectrum (0.7, 0.3, 0), delayed spectrum (0.5,
# 0.5, 0), upscatter 1 -> 0 and 2 -> 1, a different beta in every group (so
# (1 - beta_g) and (1 - beta_h) differ). Positive fundamental in every group
# (flat: phi = 1, 0.780, 0.446; critical scale 1.0558 flat, 1.0514 on the
# 100 cm slab with the 8 s loop).
MED3 = dict(D=[2.0, 1.2, .8], v=[2e7, 5e6, 4e5], sigma_a=[1e-3, 3e-3, 1.5e-2],
            nu_sigma_f=[1e-3, 2e-3, 1.8e-2], u=U,
            scatter=[[0., 2e-4, 0.], [6e-3, 0., 1e-3], [5e-4, 9e-3, 0.]],
            chi_prompt=[.7, .3, 0.])
PRE3 = [{'beta': [5e-3, 6.5e-3, 8e-3], 'chi': [.5, .5, 0.], 'lambda': .08}]

# Graphite-like reflector for the shipped fuel (no fission, no fast
# absorption, the fuel's scattering and speeds); a non-fissile region
# carries a prompt spectrum too.
REFL = dict(D=[1.3, .9], v=[1.8e7, 4e5], sigma_a=[0., 4e-4], nu_sigma_f=[0., 0.],
            u=U, scatter=SHIP['scatter'], chi_prompt=[1., 0.])


def _scaled(med: dict, f: float) -> dict:
    return dict(med, sigma_a=[f*x for x in med['sigma_a']])


def _rel(a, ref) -> float:
    """Worst group of max|a_g - ref_g| / max|ref_g|."""
    a, ref = np.atleast_2d(np.asarray(a)), np.atleast_2d(np.asarray(ref))
    return float(max(np.abs(a[g]-ref[g]).max()/np.abs(ref[g]).max()
                     for g in range(ref.shape[0])))


# ==========================================================================
# API: chi_prompt is required for G >= 2, validated, per group or per cell
# ==========================================================================

_BAD_CHI_2G = [
    pytest.param('missing', id='missing'),
    pytest.param([1.], id='length-1'),
    pytest.param([1., 0., 0.], id='length-3'),
    pytest.param(1., id='scalar'),
    pytest.param([1.1, -.1], id='negative'),
    pytest.param([float('nan'), 1.], id='nan'),
    pytest.param([float('inf'), 0.], id='inf'),
    pytest.param([1., 3e-12], id='sum-off-3e-12'),
    pytest.param([1., 1e-9], id='sum-off-1e-9'),
    pytest.param([.5, .4], id='sum-off-0.1'),
]


def _with_chi(med: dict, chi) -> dict:
    out = {k: v for k, v in med.items() if k != 'chi_prompt'}
    if not (isinstance(chi, str) and chi == 'missing'):
        out['chi_prompt'] = chi
    return out


def _medium_entries(med: dict, pre: list[dict], regions=None) -> dict:
    """Every public entry that takes a medium dict (30 cm, 6 cells)."""
    m = mesh.slab_1d(SHORT, 6)
    sa = med['sigma_a']
    q = [1.]*len(sa) if np.ndim(sa) else 1.
    entries = {
        'critical_sigma_a': lambda: flowing.critical_sigma_a(med, pre, SHORT, TAU, 1.,
                                                             regions=regions),
        'static_reference': lambda: flowing.static_reference_cell_averages(
            med, pre, SHORT, TAU, 1., m, sigma_a=sa, regions=regions),
        'harmonic_reference': lambda: flowing.harmonic_reference_cell_averages(
            med, pre, m, .5, TAU, 1., 1e-6, sigma_a=sa, regions=regions),
        'steady_source': lambda: flowing.steady_source_cell_averages(
            med, pre, SHORT, TAU, 1., m, source_n=q, omega=.5, regions=regions),
        'shooting': lambda: shooting.harmonic_source_cell_averages(
            med, pre, SHORT, m, .5, TAU, 1., q, regions=regions),
    }
    if regions is None:
        entries.update({
            'coupled_block': lambda: flowing.coupled_block(m, med, pre, .5, TAU, 1.),
            'solve_coupled': lambda: flowing.solve_coupled(m, med, pre, .5, TAU, 1.,
                                                           source_n=q),
            'eliminated': lambda: flowing.eliminated_neutron_operator(m, med, pre, .5,
                                                                      TAU, 1.),
        })
    return entries


_ENTRY_NAMES = ['coupled_block', 'solve_coupled', 'eliminated', 'critical_sigma_a',
                'static_reference', 'harmonic_reference', 'steady_source', 'shooting']


@pytest.mark.parametrize('entry', _ENTRY_NAMES)
@pytest.mark.parametrize('chi', _BAD_CHI_2G)
def test_medium_dict_refuses_invalid_chi_prompt(entry, chi):
    med = _with_chi(SHIP, chi)
    with pytest.raises(ValueError, match='chi_prompt'):
        _medium_entries(med, SHIP_PRE)[entry]()


@pytest.mark.parametrize('entry', _ENTRY_NAMES)
def test_medium_dict_accepts_valid_spectra(entry):
    # Within 1e-12 of a unit sum, nonnegative, finite: accepted; the
    # spectrum is a material property, not normalized by the solvers. (The
    # references may still refuse a non-critical sigma_a: not a chi error.)
    for chi in ([1., 0.], [1., 4e-13], [.25, .75], np.array([0., 1.])):
        try:
            _medium_entries(_with_chi(SHIP, chi), SHIP_PRE)[entry]()
        except ValueError as exc:
            assert 'chi_prompt' not in str(exc), str(exc)


@pytest.mark.parametrize('entry', [e for e in _ENTRY_NAMES
                                   if e not in ('coupled_block', 'solve_coupled',
                                                'eliminated')])
def test_region_without_chi_prompt_refused(entry):
    # Each region medium carries its own spectrum (a non-fissile one too):
    # no per-region default.
    refl = _with_chi(REFL, 'missing')
    regions = [dict(x0=0., x1=18., medium=SHIP), dict(x0=18., x1=SHORT, medium=refl)]
    with pytest.raises(ValueError, match='chi_prompt'):
        _medium_entries(SHIP, SHIP_PRE, regions)[entry]()
    bad = _with_chi(REFL, [.5, .4])
    regions[1]['medium'] = bad
    with pytest.raises(ValueError, match='chi_prompt'):
        _medium_entries(SHIP, SHIP_PRE, regions)[entry]()


def _arrays(med: dict, n: int) -> dict:
    return {k: np.repeat(np.asarray(med[k], dtype=float)[:, None], n, axis=1)
            for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}


def _arrays_block(n: int, chi, med=SHIP, pre=SHIP_PRE, **kw):
    m = mesh.slab_1d(5.*n, n)
    a = _arrays(med, n)
    return flowing.coupled_block_arrays(m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'],
                                        U, pre, .5, TAU, 1., med['scatter'],
                                        chi_prompt=chi, **kw)


@pytest.mark.parametrize('chi', _BAD_CHI_2G)
def test_arrays_apis_refuse_invalid_chi_prompt(chi):
    chi = None if isinstance(chi, str) else chi
    n = 5
    m = mesh.slab_1d(25., n)
    a = _arrays(SHIP, n)
    with pytest.raises(ValueError, match='chi_prompt'):
        _arrays_block(n, chi)
    with pytest.raises(ValueError, match='chi_prompt'):
        flowing.solve_coupled_arrays(m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], U,
                                     SHIP_PRE, .5, TAU, 1., SHIP['scatter'], source_n=1.,
                                     chi_prompt=chi)
    phi0 = np.ones((2, n))
    with pytest.raises(ValueError, match='chi_prompt'):
        mpact.BasisState(m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], U,
                         np.asarray(SHIP['scatter']), phi0, SHIP_PRE, chi_prompt=chi)
    shape = perturbations.uniform_shape(m)
    with pytest.raises(ValueError, match='chi_prompt'):
        perturbations.fission_forcing(phi0, shape, 1e-4, SHIP_PRE, group=0, chi_prompt=chi)
    with pytest.raises(ValueError, match='chi_prompt'):
        perturbations.fission_source(phi0, shape, 1e-4, 0, chi_prompt=chi)


def test_per_cell_chi_prompt_shapes():
    n = 5
    base = _arrays_block(n, [1., 0.]).toarray()
    # (G,) is one spectrum for every cell; (G, n) per cell.
    np.testing.assert_array_equal(
        _arrays_block(n, np.repeat([[1.], [0.]], n, axis=1)).toarray(), base)
    np.testing.assert_array_equal(_arrays_block(n, (1., 0.)).toarray(), base)
    for bad in (np.full((n, 2), .5),                 # transposed (n, G)
                np.full((2, n+1), .5),               # wrong cell count
                np.full((2, n, 1), .5),              # 3-D
                np.vstack([np.full(n, .6), np.full(n, .6)])):   # sums 1.2
        with pytest.raises(ValueError, match='chi_prompt'):
            _arrays_block(n, bad)
    one_bad_cell = np.repeat([[1.], [0.]], n, axis=1)
    one_bad_cell[:, 3] = [.7, .2]
    with pytest.raises(ValueError, match='chi_prompt'):
        _arrays_block(n, one_bad_cell)


def test_one_dimensional_chi_prompt_is_per_group_when_groups_equal_cells():
    # G == n == 2: a 1-D chi_prompt is always one value per group (a
    # spectrum), never one per cell; the per-cell reading of [.3, .7] would
    # be two invalid spectra ([.3, .3], [.7, .7]).
    n = 2
    got = _arrays_block(n, [.3, .7]).toarray()
    want = _arrays_block(n, np.array([[.3, .3], [.7, .7]])).toarray()
    np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError, match='chi_prompt'):
        _arrays_block(n, np.array([[.3, .7], [.3, .7]]))
    # A 1-D D of length n is one group per cell, unless a chi_prompt for n
    # groups stands next to it: then it reads both ways and is ambiguous.
    m = mesh.slab_1d(10., n)
    args = (m, [1.45, .85], 1e6, 1e-2, 1e-2, U, [], .5, TAU, 1.)
    assert flowing.coupled_block_arrays(*args).shape == (2, 2)
    with pytest.raises(ValueError, match='ambiguous'):
        flowing.coupled_block_arrays(*args, chi_prompt=[1., 0.])
    with pytest.raises(ValueError, match='ambiguous'):
        flowing.coupled_block_arrays(*args, chi_prompt=np.array([[1., 1.], [0., 0.]]))


_ONE_G = dict(D=1.3, v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=U)
_ONE_G_PRE = [{'beta': .0064, 'lambda': .0784}, {'beta': .001, 'lambda': .3}]


def test_one_group_chi_prompt_optional_and_exactly_one():
    # Omitted or exactly [1.0] (scalar, list, array, per cell): the same
    # 1-group arithmetic bit for bit; anything else is refused.
    m = mesh.slab_1d(SHORT, 6)
    ref = _medium_entries(_ONE_G, _ONE_G_PRE)
    want = {k: ref[k]() for k in ('coupled_block', 'solve_coupled', 'steady_source',
                                  'shooting', 'critical_sigma_a')}
    for chi in (1., [1.], np.array([1.])):
        got = _medium_entries(dict(_ONE_G, chi_prompt=chi), _ONE_G_PRE)
        np.testing.assert_array_equal(got['coupled_block']().toarray(),
                                      want['coupled_block'].toarray())
        np.testing.assert_array_equal(got['solve_coupled']()[0], want['solve_coupled'][0])
        np.testing.assert_array_equal(np.asarray(got['steady_source']()[0]),
                                      np.asarray(want['steady_source'][0]))
        np.testing.assert_array_equal(np.asarray(got['shooting']()),
                                      np.asarray(want['shooting']))
        assert got['critical_sigma_a']() == want['critical_sigma_a']
    for bad in ([.5], [1.+2.**-52], [1., 0.], 0.):
        with pytest.raises(ValueError, match='chi_prompt'):
            _medium_entries(dict(_ONE_G, chi_prompt=bad), _ONE_G_PRE)['coupled_block']()
    d = np.linspace(.8, 2.5, 6)
    blk = flowing.coupled_block_arrays(m, d, 2.2e5, .011, .01, U, _ONE_G_PRE, .5, TAU, 1.)
    for chi in ([1.], np.ones((1, 6))):
        np.testing.assert_array_equal(flowing.coupled_block_arrays(
            m, d, 2.2e5, .011, .01, U, _ONE_G_PRE, .5, TAU, 1., chi_prompt=chi).toarray(),
            blk.toarray())
    with pytest.raises(ValueError, match='chi_prompt'):
        flowing.coupled_block_arrays(m, d, 2.2e5, .011, .01, U, _ONE_G_PRE, .5, TAU, 1.,
                                     chi_prompt=np.full((1, 6), .9))


# --------------------------------------------------------------------------
# YAML: schema + config.validate (ConfigError), CLI exit 2
# --------------------------------------------------------------------------

def _material_data(chi='keep', groups: int = 2) -> dict:
    if groups == 2:
        data = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
    else:
        data = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_1g_flowing.yaml')
    if chi == 'missing':
        data['medium'].pop('chi_prompt', None)
    elif chi != 'keep':
        data['medium']['chi_prompt'] = chi
    return data


@pytest.mark.parametrize('chi', [c for c in _BAD_CHI_2G])
def test_yaml_material_refuses_invalid_chi_prompt(chi):
    with pytest.raises(config.ConfigError, match='chi_prompt|non-finite|minimum|type'):
        config.validate(_material_data(chi), 'material_set')


def test_yaml_material_spectrum_rules():
    config.validate(_material_data(), 'material_set')                    # shipped
    config.validate(_material_data([1., 4e-13]), 'material_set')         # within 1e-12
    config.validate(_material_data([.25, .75]), 'material_set')
    with pytest.raises(config.ConfigError, match='required'):
        config.validate(_material_data('missing'), 'material_set')
    # One group: optional, and exactly [1.0] when given.
    config.validate(_material_data('missing', 1), 'material_set')
    config.validate(_material_data([1.], 1), 'material_set')
    for bad in ([.5], [1.+2.**-52], [1., 0.]):
        with pytest.raises(config.ConfigError, match='chi_prompt'):
            config.validate(_material_data(bad, 1), 'material_set')


def _write_case(tmp_path: Path, material: dict) -> Path:
    mat = tmp_path/'mat.yaml'
    mat.write_text(yaml.safe_dump(material))
    case = config.load_yaml(REPO_ROOT/'configs'/'cases'/'t1_flowing_slab_2g.yaml')
    cfg = REPO_ROOT/'configs'
    case['material'] = str(mat)
    case['geometry'] = str(cfg/'geometries'/'slab_1d_flowing.yaml')
    case['detector'] = str(cfg/'detectors'/'uniform.yaml')
    case['outputs']['dir'] = str(tmp_path/'unused')
    path = tmp_path/'case.yaml'
    path.write_text(yaml.safe_dump(case))
    return path


@pytest.mark.parametrize('chi', ['missing', [1., 1e-9], [1.1, -.1], [1., 0., 0.]],
                         ids=['missing', 'sum-off-1e-9', 'negative', 'length-3'])
def test_case_cli_exit_2_on_invalid_chi_prompt(tmp_path, chi):
    case = _write_case(tmp_path, _material_data(chi))
    with pytest.raises(config.ConfigError, match='chi_prompt'):
        config.load_case(case)
    assert run_case.main([str(case), '--output-dir', str(tmp_path/'out')]) == 2
    assert not (tmp_path/'out'/'manifest.json').exists()


def test_case_with_chi_prompt_loads(tmp_path):
    case = config.load_case(_write_case(tmp_path, _material_data([.9, .1])))
    assert case['material']['config']['medium']['chi_prompt'] == [.9, .1]


# --------------------------------------------------------------------------
# mpact basis files: format_version 2 carries chi_prompt
# --------------------------------------------------------------------------

try:  # h5py is only in the optional 'io' extra (CI installs '.[test]')
    import h5py  # noqa: F401
    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False


def _basis(med=SHIP, pre=SHIP_PRE, n: int = 6, chi='medium') -> mpact.BasisState:
    m = mesh.slab_1d(SHORT, n)
    a = _arrays(med, n)
    G = a['D'].shape[0]
    phi0 = np.vstack([np.full(n, 1.-.2*g) for g in range(G)])
    chi = med.get('chi_prompt') if isinstance(chi, str) else chi
    return mpact.BasisState(m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], U,
                            np.asarray(med['scatter']), phi0, pre, chi_prompt=chi)


def _npz_dict(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_mpact_basis_requires_chi_prompt_for_multigroup():
    with pytest.raises(ValueError, match='chi_prompt'):
        _basis(chi=None)
    b = _basis(chi=[.8, .2])
    np.testing.assert_array_equal(b.chi_prompt, np.repeat([[.8], [.2]], 6, axis=1))


def test_mpact_npz_format_versions(tmp_path):
    b = _basis(chi=np.vstack([np.linspace(1., .5, 6), np.linspace(0., .5, 6)]))
    p = tmp_path/'b.npz'
    b.to_npz(p)
    z = _npz_dict(p)
    assert int(z['format_version']) == 2
    b2 = mpact.BasisState.from_npz(p)
    np.testing.assert_array_equal(b2.chi_prompt, b.chi_prompt)
    k1 = mpact.noise_kernel(b, [1.], TAU, 1.)['kernel']
    np.testing.assert_array_equal(mpact.noise_kernel(b2, [1.], TAU, 1.)['kernel'], k1)
    # version 1 (no chi_prompt) with G = 2: refused (its producer assumed
    # in-group prompt fission)
    v1 = {k: v for k, v in z.items() if k != 'chi_prompt'}
    v1['format_version'] = np.array(1)
    np.savez(tmp_path/'v1.npz', **v1)
    with pytest.raises(ValueError, match='format_version 1'):
        mpact.BasisState.from_npz(tmp_path/'v1.npz')
    # version 2 without chi_prompt, and an unknown version: refused
    v2 = dict(v1, format_version=np.array(2))
    np.savez(tmp_path/'v2-nochi.npz', **v2)
    with pytest.raises(ValueError, match='chi_prompt'):
        mpact.BasisState.from_npz(tmp_path/'v2-nochi.npz')
    np.savez(tmp_path/'v3.npz', **dict(z, format_version=np.array(3)))
    with pytest.raises(ValueError, match='format_version'):
        mpact.BasisState.from_npz(tmp_path/'v3.npz')


def test_mpact_npz_version_1_one_group_reads_as_unit_spectrum(tmp_path):
    one = dict(_ONE_G, D=[1.3], v=[2.2e5], sigma_a=[.011], nu_sigma_f=[.01],
               scatter=[[0.]])
    b = _basis(one, _ONE_G_PRE, chi=None)
    b.to_npz(tmp_path/'b.npz')
    z = _npz_dict(tmp_path/'b.npz')
    v1 = {k: v for k, v in z.items() if k != 'chi_prompt'}
    v1['format_version'] = np.array(1)
    np.savez(tmp_path/'v1.npz', **v1)
    b1 = mpact.BasisState.from_npz(tmp_path/'v1.npz')
    np.testing.assert_array_equal(b1.chi_prompt, np.ones((1, 6)))
    np.testing.assert_array_equal(mpact.noise_kernel(b1, [1., 10.], TAU, 1.)['kernel'],
                                  mpact.noise_kernel(b, [1., 10.], TAU, 1.)['kernel'])


@pytest.mark.skipif(not HAVE_H5PY, reason='h5py not installed (optional io extra)')
def test_mpact_hdf5_format_versions(tmp_path):
    import h5py
    b = _basis(chi=[.9, .1])
    p = tmp_path/'b.h5'
    b.to_hdf5(p)
    with h5py.File(p, 'r') as f:
        assert int(f.attrs['format_version']) == 2
    np.testing.assert_array_equal(mpact.BasisState.from_hdf5(p).chi_prompt, b.chi_prompt)
    with h5py.File(p, 'a') as f:
        f.attrs['format_version'] = 1
        del f['medium/chi_prompt']
    with pytest.raises(ValueError, match='format_version 1'):
        mpact.BasisState.from_hdf5(p)


# ==========================================================================
# The FV block carries the formula, per cell (independent structure check)
# ==========================================================================

@pytest.mark.parametrize('med, pre', [(SHIP, SHIP_PRE), (MED3, PRE3)], ids=['2g', '3g'])
def test_fv_block_fission_entries_per_cell(med, pre):
    # A(nu_sigma_f) - A(0): the neutron block (g, h) holds
    # -chi_p,g(x) (1 - beta_h) nu_sigma_f,h(x) on its diagonal (prompt
    # fission born in g from fission in h), the precursor row of family i
    # -beta_ih nu_sigma_f,h(x) (birth); nothing else depends on
    # nu_sigma_f. Per-cell spectra and nu_sigma_f vary from cell to cell.
    n = 7
    G, C = len(med['D']), len(pre)
    m = mesh.slab_1d(35., n)
    a = _arrays(med, n)
    rng = np.random.default_rng(20261004)
    nsf = a['nu_sigma_f']*rng.uniform(.5, 1.5, (G, n))
    chi = rng.uniform(0., 1., (G, n))
    chi /= chi.sum(axis=0)
    beta = np.array([np.broadcast_to(p['beta'], (G,)) for p in pre], dtype=float)
    btot = beta.sum(axis=0)
    for w in (0., 3.):
        def blk(ns):
            return flowing.coupled_block_arrays(
                m, a['D'], a['v'], a['sigma_a'], ns, U, pre, w, TAU, 1., med['scatter'],
                chi_prompt=chi).toarray()
        diff = blk(nsf)-blk(0.*nsf)
        want = np.zeros(((G+C)*n, (G+C)*n))
        for g in range(G):
            for h in range(G):
                want[g*n:(g+1)*n, h*n:(h+1)*n] = np.diag(-chi[g]*(1.-btot[h])*nsf[h])
        for i in range(C):
            for h in range(G):
                want[(G+i)*n:(G+i+1)*n, h*n:(h+1)*n] = np.diag(-beta[i, h]*nsf[h])
        np.testing.assert_allclose(diff, want, rtol=0, atol=1e-14*np.abs(want).max())


# ==========================================================================
# One formula, three solvers: FV, expm, shooting
# ==========================================================================
#
# Problems (8 s loop, r = 1, uniform per-group source (1, .5, .25)),
# subcritical: (i) the shipped medium, sigma_a x 1.1 (critical 1.031 at
# 100 cm); (ii) MED3, x 1.15 (critical 1.051); (iii) shipped fuel on the
# first 60 % of the slab, the reflector REFL after it, both x 1.1; (iv) two
# fissile zones with different prompt spectra ((1, 0) then (0.8, 0.2)),
# x 1.1. Lengths 30 cm (exact gate) and 100 cm (conditioning bound).

PROBLEMS = ['shipped', '3g', 'fuel-refl', 'two-chi']
ZONE_CHI = [.8, .2]


def _problem(name: str, L: float):
    """(root medium, regions or None, precursors, region tuples)."""
    if name == 'shipped':
        med, pre = _scaled(SHIP, 1.1), SHIP_PRE
        return med, None, pre, [(0., L, med)]
    if name == '3g':
        med = _scaled(MED3, 1.15)
        return med, None, PRE3, [(0., L, med)]
    xb = 3.*L/5.                    # exact: 18 and 60 cm
    a = _scaled(SHIP, 1.1)
    b = _scaled(REFL, 1.1) if name == 'fuel-refl' else dict(a, chi_prompt=ZONE_CHI)
    tuples = [(0., xb, a), (xb, L, b)]
    return a, [dict(x0=x0, x1=x1, medium=md) for x0, x1, md in tuples], SHIP_PRE, tuples


def _q(G: int) -> list:
    return [1., .5, .25][:G]


def _expm(name, L, m, w):
    med, regions, pre, _ = _problem(name, L)
    out = flowing.steady_source_cell_averages(med, pre, L, TAU, 1., m,
                                              source_n=_q(len(med['D'])), omega=w,
                                              regions=regions)[0]
    return np.array([np.asarray(x) for x in out])


def _shoot(name, L, m, w):
    med, regions, pre, _ = _problem(name, L)
    # shooting segments must not straddle a region boundary: 10 segments
    # (the boundary at 3/5 of the slab is a segment edge)
    return np.asarray(shooting.harmonic_source_cell_averages(
        med, pre, L, m, w, TAU, 1., _q(len(med['D'])), regions=regions,
        n_segments=None if regions is None else 10))


def _fv(name, L, n, w):
    med, regions, pre, tuples = _problem(name, L)
    G = len(med['D'])
    m, cells = _fv_cells(name, L, n, w)
    phi, C = flowing.solve_coupled_arrays(m, cells['D'], cells['v'], cells['sigma_a'],
                                          cells['nu_sigma_f'], U, pre, w, TAU, 1.,
                                          med['scatter'], source_n=_q(G),
                                          chi_prompt=cells['chi_prompt'])
    return np.array([np.asarray(p) for p in phi])


def _bound(name: str, L: float, omegas=ALL_OMEGAS) -> float:
    _, _, pre, tuples = _problem(name, L)
    return exact.conditioning_bound(tuples, pre, omegas)


# Short-slab length per omega. 1e3 rad/s is gated on 20 cm: a post-results
# length change by owner decision (TASK-20261004-01, 2026-10-04, REV-b861a6a-01;
# it replaces the earlier 3-G-only known limit). On 30 cm at 1e3 rad/s
# shooting vs expm is a roundoff sample of 37-50 x eps exp(kappa L)
# (kappa*L 4.8-5.1) that crosses 1e-12 depending on the OpenBLAS kernel:
# max over 1 and 4 threads, OPENBLAS_CORETYPE SkylakeX / Haswell / Zen /
# SandyBridge: shipped 9.5e-13 / 1.25e-12 / 1.25e-12 / 8.8e-13, 3-G 1.01e-12
# / 6.9e-13 / 6.9e-13 / 1.44e-12, fuel-reflector 2.1e-13 / 9.8e-14 / 9.8e-14
# / 2.7e-13, two-chi 6.5e-13 / 1.1e-13 / 1.1e-13 / 8.2e-13. On 20 cm, the
# same table (the condition of the decision: every value <= 1e-12/3):
#   shipped        9.7e-14 / 2.9e-14 / 2.9e-14 / 7.6e-14
#   3-G            2.2e-13 / 1.9e-13 / 1.9e-13 / 2.4e-13
#   fuel-reflector 9.9e-14 / 1.3e-13 / 1.3e-13 / 1.1e-13
#   two-chi        2.0e-13 / 2.6e-13 / 2.6e-13 / 2.2e-13
# (largest 2.63e-13: 3.8x margin). The lower omegas keep 30 cm: at most
# 1.61e-13 (shipped, 1 rad/s, SandyBridge) on every kernel, >= 6.2x margin.
SHORT_HIGH_W = 20.


def _short(w: float) -> float:
    return SHORT_HIGH_W if w >= 1e3 else SHORT


_TRIANGLE_CASES = [pytest.param(name, L, w, id=f'{name}-L{L:g}-w{w:g}')
                   for name in PROBLEMS for w in ALL_OMEGAS for L in (_short(w), LONG)]


@pytest.mark.parametrize('name, L, w', _TRIANGLE_CASES)
def test_shooting_matches_expm(name, L, w):
    # Two exact solvers of the same boundary-value problem in different
    # conventions (J = -D phi' vs J = +D phi'): 1e-12 on the short slab
    # (30 cm; 20 cm at 1e3 rad/s, above); on 100 cm the conditioning bound
    # (1.4e-7 to 4.8e-6 for these problems; measured 2.6e-9 to 5.1e-8,
    # worst at 1e3 rad/s).
    m = mesh.slab_1d(L, 20)
    gate = 1e-12 if L <= 30. else _bound(name, L)
    e = _rel(_shoot(name, L, m, w), _expm(name, L, m, w))
    assert e <= gate, (name, L, w, e, gate)


def _resolving_mesh(w: float, L: float) -> int:
    """Smallest multiple of 40 cells with k**2 dx L/2 <= 0.1, k = w/u
    (n >= 5 (w L/u)**2), and at least 40."""
    need = max(40., 5.*(w*L/U)**2)
    return int(40*np.ceil(need/40.))


def _coarse(phi: np.ndarray, n: int, nc: int = 40) -> np.ndarray:
    """Average a (G, n) FV solution onto nc equal coarse cells."""
    return phi.reshape(phi.shape[0], nc, n//nc).mean(axis=2)


# FV convergence order, gated only above the roundoff floor (owner decision,
# TASK-20261004-01, 2026-10-04, stated here before the run). Meshes (n0,
# 2 n0, 4 n0), n0 = _resolving_mesh (40, 40, 160, 12520 cells at 0, 0.1, 1,
# 10 rad/s on 100 cm). On each mesh n:
#   err(n)   = worst-group error of the FV solution averaged onto 40 coarse
#              cells, against the expm and against the shooting reference;
#   floor(n) = the larger of (a) the FV solve's roundoff: the largest
#              worst-group difference (coarse cells, the same denominators)
#              between the FV solution and three solves of the same discrete
#              system that differ from it only in roundoff: SuperLU with the
#              column orderings MMD_AT_PLUS_A and MMD_ATA instead of the
#              solver's COLAMD (same matrix, same right-hand side), and the
#              solve with D, v, sigma_a and nu_sigma_f each perturbed by one
#              ulp per cell (random sign: the assembly's own rounding level);
#              and (b) the references' own disagreement, shooting vs expm on
#              the coarse cells (the error is measured against them).
# A pair (n, 2n) is gated, order log2(err(n)/err(2n)) >= 0.9 against both
# references, when the finer mesh's error is well above its floor:
# err(2n) >= 10 x floor(2n) for both references. Every case must gate at
# least one pair; the other pair is reported (in the failure message and
# below). The same rule for every case (0, 0.1, 1, 10 rad/s; shipped, 3-G,
# fuel-reflector, two-chi). The floor reproduces the shipped 10 rad/s
# behaviour: at 50080 cells err 4.5e-7 against a floor of 5.8e-8 (the
# MMD_AT_PLUS_A solve; MMD_ATA 9.1e-9, one-ulp 1.6e-8, references 4.3e-9),
# 7.7x: that pair (order 0.876) is reported, not gated, while 12520 ->
# 25040 (err 8.3e-7, floor 4.6e-9, 180x) is gated: 0.98. Measured per case
# (orders vs expm / vs shooting; 1 and 4 OpenBLAS threads agree): at 0, 0.1
# and 1 rad/s (40/80/160 and 160/320/640 cells) both pairs are gated, the
# floors 5e-11 to 6e-9 (the references' disagreement) and err/floor >= 7e3:
# shipped 0.99, 1.00 | 0.99, 1.00 | 0.95, 0.98; 3-G 0.99, 1.00 | 0.99, 1.00
# | 0.95, 0.98; fuel-reflector 1.99, 2.01 | 1.99, 2.01 | 1.11, 0.93;
# two-chi 1.86, 1.80 | 1.86, 1.79 | 0.96, 0.98. At 10 rad/s (12520 / 25040
# / 50080 cells) the first pair is gated and the second reported: shipped
# 0.98 / 0.98 gated (err/floor 178), 0.876 / 0.870 reported (7.7x); 3-G
# 0.97 / 0.97 (177x), 1.13 / 1.13 reported (5.8x); fuel-reflector 1.01 /
# 1.01 (53x), 1.06 / 1.06 reported (5.0x); two-chi 0.97 / 0.97 (149x),
# 0.92 / 0.92 reported (9.5x). The 50080-cell floors are 4.1e-8 to 5.8e-8,
# each the MMD_AT_PLUS_A solve.
# Not gated, reported: 100 and 1e3 rad/s (n0 1.25e6 and 1.25e8 cells); on
# 40 / 80 / 160 cells their errors are mesh-independent plateaus (shipped
# 3.7e-7 and 4.6e-8).
_FLOOR_FACTOR = 10.
_ORDER_CASES = [pytest.param(name, w, id=f'{name}-w{w:g}')
                for name in ('shipped', '3g', 'fuel-refl', 'two-chi')
                for w in (0., .1, 1., 10.)]


def _fv_cells(name: str, L: float, n: int, w: float, perturb: bool = False):
    """(mesh, per-cell coefficient arrays) of _fv's problem; perturb: D, v,
    sigma_a, nu_sigma_f times (1 +- 2**-52), a random sign per entry."""
    med, regions, pre, tuples = _problem(name, L)
    G = len(med['D'])
    m = mesh.slab_1d(L, n)
    x = m.cell_centers
    cells = {}
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        cells[k] = np.empty((G, n))
        for x0, x1, md in tuples:
            inside = (x > x0) & (x < x1)
            cells[k][:, inside] = np.asarray(md[k], dtype=float)[:, None]
    if perturb:
        rng = np.random.default_rng(20261004)
        for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            cells[k] = cells[k]*(1.+2.**-52*rng.choice([-1., 1.], cells[k].shape))
    return m, cells


def _fv_roundoff_samples(name: str, L: float, n: int, w: float) -> list:
    """The three roundoff-only variants of _fv's solution (floor (a)),
    each (G, n)."""
    from scipy.sparse.linalg import splu, spsolve
    med, regions, pre, tuples = _problem(name, L)
    G = len(med['D'])

    def system(perturb):
        m, c = _fv_cells(name, L, n, w, perturb)
        A = flowing.coupled_block_arrays(m, c['D'], c['v'], c['sigma_a'], c['nu_sigma_f'],
                                         U, pre, w, TAU, 1., med['scatter'],
                                         chi_prompt=c['chi_prompt']).tocsc()
        b = np.zeros(A.shape[0], dtype=complex)
        for g, qg in enumerate(_q(G)):
            b[g*n:(g+1)*n] = qg
        return A, b
    A, b = system(False)
    xs = [splu(A, permc_spec=pc).solve(b) for pc in ('MMD_AT_PLUS_A', 'MMD_ATA')]
    xs.append(spsolve(*system(True)))
    return [np.array([x[g*n:(g+1)*n] for g in range(G)]) for x in xs]


def _diff(a, b, ref) -> float:
    """Worst group of max|a_g - b_g| / max|ref_g|."""
    return float(max(np.abs(a[g]-b[g]).max()/np.abs(ref[g]).max()
                     for g in range(ref.shape[0])))


def _order_record(name: str, w: float, L: float = LONG) -> dict:
    mc = mesh.slab_1d(L, 40)
    refs = (_expm(name, L, mc, w), _shoot(name, L, mc, w))
    ref_floor = _rel(refs[1], refs[0])
    n0 = _resolving_mesh(w, L)
    meshes = (n0, 2*n0, 4*n0)
    errs, floors = [], []
    for n in meshes:
        av = _coarse(_fv(name, L, n, w), n)
        errs.append([_rel(av, r) for r in refs])
        alt = [_diff(_coarse(x, n), av, refs[0]) for x in _fv_roundoff_samples(name, L, n, w)]
        floors.append(max(alt+[ref_floor]))
    errs, floors = np.array(errs), np.array(floors)
    orders = np.log2(errs[:-1]/errs[1:])
    gated = [bool(errs[k+1].min() >= _FLOOR_FACTOR*floors[k+1]) for k in range(2)]
    return dict(meshes=meshes, errs=errs, floors=floors, orders=orders, gated=gated)


@pytest.mark.parametrize('name, w', _ORDER_CASES)
def test_fv_converges_to_both_references_on_wave_resolving_meshes(name, w):
    rec = _order_record(name, w)
    assert any(rec['gated']), rec               # the gate is never vacuous
    for k, gated in enumerate(rec['gated']):
        if gated:
            assert np.all(rec['orders'][k] >= .9), rec


# ==========================================================================
# R1: exact flat mode (reflecting uniform slab, tau = 0, r = 1)
# ==========================================================================

FLAT = {'2g': (SHIP, SHIP_PRE), '3g': (MED3, PRE3)}
_FLAT_CACHE: dict = {}


def _flat(name: str):
    """(exact critical scale (Decimal), exact spectrum (Fractions))."""
    if name not in _FLAT_CACHE:
        med, pre = FLAT[name]
        d = exact.medium_data(med, pre)
        f = exact.flat_critical_scale(d)
        _FLAT_CACHE[name] = (f, exact.flat_spectrum(d, Fraction(f)))
    return _FLAT_CACHE[name]


def test_r1_closed_forms():
    # Sanity of the references: the 2-G quadratic (prompt and delayed
    # neutrons born fast, no upscatter) has the explicit form
    # sa0 sa1 f**2 + (S10 - nsf0) sa1 f - nsf1 S10 = 0 and the spectrum
    # phi1/phi0 = S10/(sa1 f).
    f, spec = _flat('2g')
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        Dd = decimal.Decimal
        sa0, sa1 = (Dd(x) for x in SHIP['sigma_a'])
        n0, n1 = (Dd(x) for x in SHIP['nu_sigma_f'])
        s10 = Dd(SHIP['scatter'][1][0])
        a, b, c = sa0*sa1, (s10-n0)*sa1, -n1*s10
        fq = (-b+(b*b-4*a*c).sqrt())/(2*a)
        assert abs(fq-f) <= Dd(10)**-50
        r = s10/(sa1*f)
        assert abs(Dd(spec[1].numerator)/Dd(spec[1].denominator)-r) <= Dd(10)**-50
    assert str(f).startswith('1.0344212246334734')
    f3, spec3 = _flat('3g')
    assert str(f3).startswith('1.0557729981260107')
    assert all(x > 0 for x in spec3)


@pytest.mark.parametrize('name', ['2g', '3g'])
@pytest.mark.parametrize('L', [SHORT, LONG])
def test_r1_critical_scale_and_flat_spectrum(name, L):
    med, pre = FLAT[name]
    f_ex, spec = _flat(name)
    gate_f = 1e-9 if L <= 30. else exact.conditioning_bound([(0., L, med)], pre, (0.,),
                                                            float(f_ex))
    gate_s = 1e-10 if L <= 30. else gate_f
    f, sa = flowing.critical_sigma_a(med, pre, L, 0., 1.)
    assert abs(decimal.Decimal(f)/f_ex-1) <= gate_f, (f, f_ex)
    np.testing.assert_allclose(sa, np.asarray(med['sigma_a'])*f, rtol=1e-15)
    sa_ex = float(f_ex)*np.asarray(med['sigma_a'])
    st = flowing.static_reference_cell_averages(med, pre, L, 0., 1., mesh.slab_1d(L, 10),
                                                sigma_a=sa_ex)
    phi = np.real(np.array([np.asarray(p) for p in st['phi0']]))
    for g in range(1, len(spec)):
        want = float(spec[g])
        assert np.abs(phi[g]/phi[0]-want).max()/want <= gate_s, (g, phi[g]/phi[0], want)
    # unit production, sum_g int nu_sigma_f,g phi_g dx = 1 (chi-independent)
    prod = sum(med['nu_sigma_f'][g]*phi[g].sum()*(L/10) for g in range(len(spec)))
    assert abs(prod-1.) <= 1e-12


_R1_OMEGAS = np.geomspace(1e-2, 1e3, 11)


def _r1_case(name: str):
    """Medium at the exact critical scale rounded to doubles, its exact
    data, and the source."""
    med, pre = FLAT[name]
    f_ex, spec = _flat(name)
    med_c = dict(med, sigma_a=list(float(f_ex)*np.asarray(med['sigma_a'])))
    return med_c, pre, exact.medium_data(med_c, pre), _q(len(med['D'])), spec


@pytest.mark.parametrize('solver', ['fv', 'expm', 'shooting'])
@pytest.mark.parametrize('name', ['2g', '3g'])
@pytest.mark.parametrize('L', [SHORT, LONG])
def test_r1_transfer_function(solver, name, L):
    # The response to a uniform source is flat and equals the exact
    # infinite-medium transfer function M(i omega)^-1 q (at the doubles
    # the solvers get), over [1e-2, 1e3] rad/s: 1e-8 on 30 cm, the
    # conditioning bound on 100 cm (measured: FV <= 1.4e-10, shooting
    # <= 1.2e-9, expm <= 2.9e-7 at 100 cm).
    med, pre, d, q, _ = _r1_case(name)
    m = mesh.slab_1d(L, 8)
    gate = 1e-8 if L <= 30. else exact.conditioning_bound(
        [(0., L, med)], pre, tuple(_R1_OMEGAS))
    for w in _R1_OMEGAS:
        want = np.array(exact.flat_response(d, 1, w, q))[:, None]*np.ones(8)
        if solver == 'fv':
            got = np.array([np.asarray(p) for p in
                            flowing.solve_coupled(m, med, pre, w, 0., 1., source_n=q)[0]])
        elif solver == 'expm':
            got = np.array([np.asarray(p) for p in flowing.steady_source_cell_averages(
                med, pre, L, 0., 1., m, source_n=q, omega=w)[0]])
        else:
            got = np.asarray(shooting.harmonic_source_cell_averages(
                med, pre, L, m, w, 0., 1., q))
        assert _rel(got, want) <= gate, (solver, name, L, w, _rel(got, want), gate)


@pytest.mark.parametrize('name', ['2g', '3g'])
@pytest.mark.parametrize('L', [SHORT, LONG])
def test_r1_mpact_kernel_summed_over_source_cells(name, L):
    # K[w, j, r] summed over the source cells j is the response to the
    # absorption source -phi0_pg in every cell of group pg: flat, equal to
    # -phi0_pg (M(i w)^-1 e_pg)_rg exactly.
    med, pre, d, _, spec = _r1_case(name)
    G, n = len(med['D']), 8
    m = mesh.slab_1d(L, n)
    a = _arrays(med, n)
    phi0 = np.array([np.full(n, float(s)) for s in spec])
    basis = mpact.BasisState(m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], U,
                             np.asarray(med['scatter']), phi0, pre,
                             chi_prompt=med['chi_prompt'])
    gate = 1e-8 if L <= 30. else exact.conditioning_bound(
        [(0., L, med)], pre, tuple(_R1_OMEGAS))
    for pg in range(G):
        e_pg = [0.]*G
        e_pg[pg] = -float(spec[pg])
        want = np.array([exact.flat_response(d, 1, w, e_pg) for w in _R1_OMEGAS])
        for rg in range(G):
            K = mpact.noise_kernel(basis, _R1_OMEGAS, 0., 1., pert_group=pg,
                                   response_group=rg)['kernel']
            got = K.sum(axis=1)                         # (omega, response cell)
            for wi in range(len(_R1_OMEGAS)):
                err = np.abs(got[wi]-want[wi, rg]).max()/np.abs(want[wi, rg])
                assert err <= gate, (pg, rg, _R1_OMEGAS[wi], err)


# ==========================================================================
# R3: decimal transfer-matrix criticality truth of the shipped slab
# ==========================================================================
#
# exact_flowing.slab_critical_scale walks down from the flat (no-loss) scale
# 1.0344212246334735 (an upper bound: the loop and the open inlet only lose
# precursors), so the first sign change it brackets is the fundamental;
# 60 digits (90 agree to 1e-51). Truths: 100 cm open 1.02945237265468532,
# 8 s 1.03079969659438695, 20 s r = 0.9 1.02979883122872677; 25 cm open
# 1.02870161614343930, 8 s 1.02925473967337227, 20 s r = 0.9
# 1.02882237771906695.

_FLAT_UPPER = 1.0344212246334735


@pytest.mark.parametrize('tau, r', [(None, 1.), (8., 1.), (20., .9)],
                         ids=['open', 'loop8', 'loop20r.9'])
@pytest.mark.parametrize('L', [25., LONG])
def test_r3_scan_root_matches_decimal_truth(L, tau, r):
    truth = exact.slab_critical_scale([(0., L, SHIP)], SHIP_PRE, tau, r, _FLAT_UPPER,
                                      downward=True)
    f, _ = flowing.critical_sigma_a(SHIP, SHIP_PRE, L, tau, r)
    gate = 1e-12 if L <= 30. else exact.conditioning_bound([(0., L, SHIP)], SHIP_PRE,
                                                           (0.,), float(truth))
    # measured: 100 cm 5.3e-11 (open), 2.3e-11 (8 s), 1.5e-11 (20 s r 0.9)
    assert abs(decimal.Decimal(f)/truth-1) <= gate, (f, truth)


def test_shipped_case_critical_scale():
    # The shipped case's critical scale (t1_flowing_slab_2g: 100 cm, 8 s,
    # r = 1) is the planner pre-check 1.0307997 to 1e-8, and the decimal
    # truth (the arbiter) to the conditioning bound; the case gate itself
    # runs in test_workflow_flowing.
    truth = exact.slab_critical_scale([(0., LONG, SHIP)], SHIP_PRE, TAU, 1., _FLAT_UPPER,
                                      downward=True)
    assert abs(truth/decimal.Decimal('1.0307997')-1) <= decimal.Decimal('1e-8')
    st = flowing.static_reference_cell_averages(SHIP, SHIP_PRE, LONG, TAU, 1.,
                                                mesh.slab_1d(LONG, 40))
    f = st['sigma_a'][0]/SHIP['sigma_a'][0]
    assert abs(f/1.0307997-1.) <= 1e-8
    assert abs(decimal.Decimal(f)/truth-1) <= exact.conditioning_bound(
        [(0., LONG, SHIP)], SHIP_PRE, (0.,), f)
    phi = np.real(np.array([np.asarray(p) for p in st['phi0']]))
    assert np.all(phi > 0)
    prod = sum(SHIP['nu_sigma_f'][g]*phi[g].sum()*2.5 for g in range(2))
    assert abs(prod-1.) <= 1e-12


# ==========================================================================
# Forcing consistency: fission_forcing is the derivative of the FV solution
# ==========================================================================

@pytest.mark.parametrize('name', ['2g', '3g'])
@pytest.mark.parametrize('w', [0., 1.])
def test_fission_forcing_is_derivative_of_fv_solution(name, w):
    # x(nsf) = A(w, nsf)^-1 q for a fixed source q: since A is linear in
    # nu_sigma_f, dx = A^-1 (-dA x) and fission_forcing(phi(x)) is -dA x.
    # The FV response to (b_n, b_C) must equal the central difference
    # [x(nsf + d shape) - x(nsf - d shape)]/2 (O(d**2) = 1e-8) within 1e-6.
    med, pre = (_scaled(SHIP, 1.1), SHIP_PRE) if name == '2g' else (_scaled(MED3, 1.15), PRE3)
    G, C, n, L = len(med['D']), len(pre), 40, LONG
    m = mesh.slab_1d(L, n)
    a = _arrays(med, n)
    chi = np.repeat(np.asarray(med['chi_prompt'], dtype=float)[:, None], n, axis=1)
    q = _q(G)

    def solve(nsf, source_n, source_c=None):
        phi, Cs = flowing.solve_coupled_arrays(m, a['D'], a['v'], a['sigma_a'], nsf, U,
                                               pre, w, TAU, 1., med['scatter'],
                                               source_n=source_n, source_c=source_c,
                                               chi_prompt=chi)
        return np.array([np.asarray(p) for p in phi]), np.array([np.asarray(c) for c in Cs])
    phi, _ = solve(a['nu_sigma_f'], q)
    shape = perturbations.gaussian_bump(m, .4*L, 12.)
    for group, rel_d in ((0, 1e-4), (G-1, -1e-4), (None, 1e-4)):
        d = rel_d*np.asarray(med['nu_sigma_f'], dtype=float)
        delta = d if group is None else float(d[group])
        dn = np.zeros((G, n))
        for h in range(G):
            if group is None or h == group:
                dn[h] = d[h]*shape
        b_n, b_C = perturbations.fission_forcing(phi, shape, delta, pre, group=group,
                                                 chi_prompt=chi)
        lin_phi, lin_C = solve(a['nu_sigma_f'], b_n, b_C)
        p_plus, c_plus = solve(a['nu_sigma_f']+dn, q)
        p_minus, c_minus = solve(a['nu_sigma_f']-dn, q)
        fd_phi, fd_C = (p_plus-p_minus)/2, (c_plus-c_minus)/2
        assert _rel(lin_phi, fd_phi) <= 1e-6, (group, _rel(lin_phi, fd_phi))
        assert _rel(lin_C, fd_C) <= 1e-6, (group, _rel(lin_C, fd_C))
        assert C == lin_C.shape[0]


def test_fission_source_emits_total_production_with_the_spectrum():
    # v1 fission_source: the total extra production of the perturbed group,
    # born with chi_prompt (in every group g with chi_p,g > 0).
    n = 6
    m = mesh.slab_1d(30., n)
    phi0 = np.vstack([np.linspace(1., 2., n), np.linspace(.3, .6, n)])
    shape = perturbations.gaussian_bump(m, 15., 5.)
    for group in (0, 1):
        b = perturbations.fission_source(phi0, shape, 1e-5, group, chi_prompt=[.75, .25])
        for g, c in enumerate((.75, .25)):
            np.testing.assert_allclose(b[g], c*1e-5*shape*phi0[group], rtol=1e-15)


# ==========================================================================
# 1-G invariance: bitwise equal to the base commit 4dcec36
# ==========================================================================
#
# With chi_prompt = [1] the formula is the in-group one, and the implementer
# kept the 1-G arithmetic order. Checked against a run of the base commit's
# source exported from git (`git archive 4dcec36 src configs`; skipped where
# the commit is not available, e.g. CI's shallow checkout): the three 1-G
# cases' transfer_function.npz arrays (all but source_sha256), the
# arrays verify_review's numerical_evidence.npz is computed from
# (noise.solve_noise_sweep of its stagnant medium, transport precursor
# convergence), and the 1-G public API paths below, compared bitwise.

_BASE = '4dcec36'
_DUMP = r'''
import sys
from pathlib import Path
import numpy as np
from msrnoise import (analytical, flowing, mesh, mpact, noise, perturbations,
                      reference, shooting, transport)
from msrnoise.workflows import run_case
root, dest = Path(sys.argv[1]), Path(sys.argv[2])
out = {}
for c in ('t1_infinite_medium_1g', 't1_flowing_slab_1g', 't1_loop_delay_1g'):
    r = run_case.run(root/'configs'/'cases'/(c+'.yaml'))
    run_case.write_outputs(r, dest/c)
    with np.load(dest/c/'transfer_function.npz') as z:
        for k in z.files:
            if k != 'source_sha256':
                out[c+'/'+k] = z[k]
med = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=0.)
prec = [{'beta': .0064, 'lambda': .0784}]
m = mesh.slab_1d(100., 64)
nc = {'frequency': dict(unit='rad/s', min=1e-4, max=1e3, n_points=61, spacing='log'),
      'perturbation': dict(type='sigma_a_modulation', delta_sigma_a=1e-10)}
r = noise.solve_noise_sweep(m, med, prec, nc, reference.static_flux(m, med))
out['vr/transfer'] = r['transfer_phi'].mean(axis=1)
out['vr/backward'] = r['backward_error']
for tau in (None, 0., 8.):
    for w in (0., .7):
        mm = mesh.slab_1d(100., 40)
        out['vr/precursor/%s/%s' % (tau, w)] = transport.solve_precursor(
            mm, 20., .08, w, 1.+.3j, tau)
MED = dict(D=1.3, v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=20.)
PRE = [{'beta': .0064, 'lambda': .0784}, {'beta': .001, 'lambda': .3}]
m = mesh.slab_1d(60., 12)
d = np.linspace(.8, 2.5, 12)
for w in (0., .7):
    out['cb/%s' % w] = flowing.coupled_block(m, MED, PRE, w, 8., 1.).toarray()
    out['cba/%s' % w] = flowing.coupled_block_arrays(m, d, 2.2e5, .011, .01, 20., PRE, w,
                                                     8., .9).toarray()
    out['sc/%s' % w] = flowing.solve_coupled(m, MED, PRE, w, 8., 1., source_n=1.)[0]
    out['sca/%s' % w] = flowing.solve_coupled_arrays(m, d, 2.2e5, .011, .01, 20., PRE, w,
                                                     None, 1., source_n=1.)[0]
    out['el/%s' % w] = flowing.eliminated_neutron_operator(m, MED, PRE, w, 8., 1.).toarray()
    out['ss/%s' % w] = flowing.steady_source_cell_averages(MED, PRE, 60., 8., 1., m,
                                                           source_n=1., omega=w)[0]
    out['sh/%s' % w] = np.asarray(shooting.harmonic_source_cell_averages(
        MED, PRE, 60., m, w, 8., 1., 1.))
crit = dict(MED, sigma_a=.01)
for tau in (None, 8.):
    sa = flowing.critical_sigma_a(crit, PRE, 60., tau, 1.)
    out['crit/%s' % tau] = np.array(sa)
    st = flowing.static_reference_cell_averages(crit, PRE, 60., tau, 1., m)
    out['st/%s' % tau] = np.asarray(st['phi0'])
    out['hr/%s' % tau] = np.asarray(flowing.harmonic_reference_cell_averages(
        crit, PRE, m, .7, tau, 1., 1e-6))
b = mpact.BasisState(m, np.full((1, 12), 1.3), np.full((1, 12), 2.2e5),
                     np.full((1, 12), out['crit/8.0'].item()), np.full((1, 12), .01), 20.,
                     np.zeros((1, 1)), np.real(np.atleast_2d(out['st/8.0'])), PRE)
out['kernel'] = mpact.noise_kernel(b, [.5, 5.], 8., 1.)['kernel']
shape = perturbations.cosine_mode(m, np.pi/60.)
phi0 = np.real(out['st/8.0'])
bn, bc = perturbations.fission_forcing(phi0, shape, 1e-4, PRE)
out['ff/n'], out['ff/c'] = bn, bc
out['fs'] = perturbations.fission_source(phi0, shape, 1e-4)
bn, bc = perturbations.fission_forcing(phi0*(1.+.5j), np.exp(-.3j*m.cell_centers), -2e-4, PRE)
out['ffc/n'], out['ffc/c'] = bn, bc
np.savez(dest/'dump.npz', **out)
# control (not compared): a 2-G critical scale, in-group on the base
med2 = dict(D=[1.45, .85], v=[1.8e7, 4e5], sigma_a=[2e-3, 1.73e-2],
            nu_sigma_f=[1e-3, 2.02e-2], u=20., scatter=[[0., 0.], [8.3e-3, 0.]],
            chi_prompt=[1., 0.])
pre2 = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': .0784}]
np.save(dest/'control.npy', flowing.critical_sigma_a(med2, pre2, 30., 8., 1.)[0])
print(flowing.__file__)
'''


def _git_env():
    """os.environ without any GIT_* key, for the git processes started here:
    an inherited GIT_DIR must not make them read another repository
    (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _base_archive() -> bytes | None:
    """The base commit's src/ and configs/ as a tar stream, or None when it
    cannot be had: no git, the test tree not in a git work tree, the
    commit absent (CI's shallow checkout), or any git failure. git runs at
    the work tree's top level (found from this file's directory), so the
    pathspecs are the repository's src and configs wherever pytest runs
    and whatever tree holds these tests (an export inside a clone too)."""
    if shutil.which('git') is None:
        return None
    try:
        top = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, check=True, text=True,
                             timeout=60, env=_git_env()).stdout.strip()
        subprocess.run(['git', '-C', top, 'cat-file', '-e', f'{_BASE}^{{commit}}'],
                       capture_output=True, check=True, timeout=60, env=_git_env())
        return subprocess.run(['git', '-C', top, 'archive', _BASE, 'src', 'configs'],
                              capture_output=True, check=True, timeout=300,
                              env=_git_env()).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@pytest.mark.skipif(shutil.which('git') is None, reason='git not available')
def test_one_group_bitwise_equal_to_base_commit(tmp_path):
    arch = _base_archive()
    if arch is None:
        pytest.skip(f'base commit {_BASE} not available (no git work tree, shallow '
                    'checkout, or a git failure)')
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arch, check=True)
    src_now = Path(flowing.__file__).parents[1]
    procs = {}
    for tag, src, root in (('base', base/'src', base), ('now', src_now, REPO_ROOT)):
        dest = tmp_path/f'out-{tag}'
        dest.mkdir()
        # one BLAS thread in both runs (the same environment, so bitwise
        # comparable; a loaded host does not oversubscribe)
        env = dict(os.environ, PYTHONPATH=str(src), TMPDIR=str(tmp_path),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        procs[tag] = subprocess.Popen([sys.executable, '-c', _DUMP, str(root), str(dest)],
                                      env=env, cwd=str(tmp_path),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for tag, p in procs.items():
        out, err = p.communicate(timeout=600)
        assert p.returncode == 0, (tag, err.decode()[-2000:])
        src = base/'src' if tag == 'base' else src_now
        assert Path(out.decode().split()[-1]).resolve().is_relative_to(src.resolve()), tag
    # control: the base export is the in-group code (2-G results differ)
    assert np.load(tmp_path/'out-base'/'control.npy') != \
        np.load(tmp_path/'out-now'/'control.npy')
    with np.load(tmp_path/'out-base'/'dump.npz') as zb, \
            np.load(tmp_path/'out-now'/'dump.npz') as zn:
        assert sorted(zb.files) == sorted(zn.files)
        assert len(zb.files) > 80
        for k in zb.files:
            a, b = zb[k], zn[k]
            assert a.dtype == b.dtype and a.shape == b.shape, k
            assert a.tobytes() == b.tobytes(), k
