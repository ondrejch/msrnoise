"""TASK-20261015-01 P4c2: the transverse-leakage member of
msrnoise.surrogate, with_plane_homogenization and the FV axial currents of
static_comparison (card criteria H1-H5).

References are the test author's, written from the card (P4c addendum,
"#### P4c2") and the module's documented rules, not from the
implementation:

* H3 (fold equivalence) compares every solver input and output of a set
  with the member against the set with sigma_a := sigma_a +
  transverse_leakage (one float64 addition, made here) and no member, bit
  for bit (dtype, shape and bytes): regions, cell_arrays, the material_set
  dict and the material_yaml text (only the sha256 header line differs),
  the basis_state arrays, static_state (k, phi0, C0, psi0, psi0_C, the
  eigenvalues and the problem arrays), every key of static_comparison but
  the labels, the sha256 and balance.removal_rule, and P4b's noise_kernel
  K and R0 (both routes). Sets: three synthetic 'z' sets (G = 1, 2, 4;
  numpy.random.default_rng(20261021); unequal slices, z_lo != 0, a
  reflector slice, an upscatter for G >= 2, two families, k far from 1)
  and, when the record is present, the P3 record CASMO-2 set with a
  synthetic Sigma_L from the same generator.
* H1 (unchanged): a set without the member gives the pre-P4c2 adapter
  outputs (transcribed here: the raw sigma_a; no 'transverse_leakage' key
  of cell_arrays); static_comparison keeps its pre-P4c2 keys and the
  balance note's text (the note pinned from 8645cec) and adds only
  states[m].axial_current_fv and balance.removal_rule. Records (skipped
  when absent): static_comparison of the three P3 record sets equals the
  P4a run of record's s4.json, and noise_kernel the P4b kernels of record,
  bit for bit on the record's own kernel (SkylakeX: native/, Haswell:
  haswell/) at its OpenBLAS thread count 6, else within 1e-12 relative.
  static_comparison is given the record's CE production per kept slice
  (ce_reference.npz z_fission_production_unit_total[k0:k1+1]), so
  F_ce_unit_total, e_F and the CE production outside the kept slices are
  compared too; only state_records is not (its positivity rule text changed
  after the P4a record, at the base 8645cec already). All six P4b kernels
  of record are read.
* H2 (member): refused on the 'xz' layout, in a wrong shape, negative,
  NaN, infinite, with a bad std (negative, NaN, infinite, wrong shape) and
  as a std without the member; zero accepted; the std defaults to zeros;
  write/read round trip bit for bit, with the two npz members only when
  the member is present.
* H4 (with_plane_homogenization) on plane.npz files written here in the
  import tool's layout (P4c1's plane/plane.npz: '<structure>__<name>'
  arrays, z_edges_cm and a JSON 'metadata' member with kind, structures,
  z_set_sha256, k0, k1, group_edges_ev_msrnoise, n_replicas, seeds, rules
  and thresholds; the layout read off the P4c1 pilot's file): D = D_plane
  and D_std = D_plane_std (the set's D at the unresolved slices, D_J
  elsewhere), transverse_leakage = Sigma_L with Sigma_L_std, every other
  array the base set's, approximations PLANE_APPROXIMATIONS (pinned from
  the card's text), provenance 'plane' (the file's sha256, the base
  sha256, the structure, k0 and k1, the unresolved slices per group by set
  index and by mesh index); its refusals (another set's sha256, each part
  of the kept-range check alone, z_edges_cm 1e-12 off (compared bit for
  bit), a float k0 or k1, another group-edge set, a structure
  missing or taken by position, a shape that broadcasts, a missing member,
  a non-bool mask, NaN standard errors of a one-replica file, a negative
  Sigma_L, a non-positive D_plane, a D_plane off the OQ-43 rule, a set
  already carrying the member, an 'xz' set, not an npz, the wrong kind).
  Record (skipped when absent): the P4c1 pilot's plane file (one replica,
  NaN standard errors) is refused for its own CASMO-2 set, and for the P3
  record set as another set's file.
* H5: e_J_fv by the test author's transcription of the card's rule, J_FV
  = -D_f (phi_b - phi_a)/c on the R - 1 interior slice faces (a the last
  cell of a slice, b the first of the next; harmonic D_f; c the centre
  distance), phi = phi0 / sum_g int nu_sigma_f,g phi0_g dx with the set's
  nu_sigma_f, against axial_current / sum_{r,g} nu_sigma_f flux, per group
  with abs-max denominators, within 1e-12 relative; unequal slices, m >= 2,
  D jumping at every face, k far from 1, a CE production != 1 and a group
  whose CE currents are all negative make each factor visible. Record
  (skipped when absent): CASMO-2 at m = 8, e_J_fv = 0.18008 and 0.20525
  (the planner's probe, card H5; to the 5 digits quoted).
* The _balance removal with the member, (sigma_a + transverse_leakage +
  out-scatter) flux, against the test author's transcription.

Records are read through MSRNOISE_WP2_P4A_RUNS (a 00runs root) or the
00runs of this checkout or of its main checkout (git rev-parse
--git-common-dir, no GIT_* variable); tests that need them skip when they
are absent or unreadable. Every mutant of the card's minimum and of the
implementer's list is killed by the default suite (no record needed).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import surrogate as sg
from msrnoise import synthesis
from msrnoise.mesh import Mesh1D
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
RNG_SEED = 20261021                     # card H3
WIDTHS = (3.0, 5.0, 4.0, 6.5, 2.5)      # unequal slices (cm)
Z_LO = -13.0
K0 = 7                                  # the synthetic kept range k0 .. k0 + R - 1
STRUCTURES = {1: 'SYN-1', 2: 'CASMO-2', 4: 'CASMO-4'}
EDGES = {1: [2.0e+7, 1.0e-5], 2: [2.0e+7, 0.625, 1.0e-5],
         4: [2.0e+7, 8.21e+5, 5.53e+3, 0.625, 1.0e-5]}
OMEGAS = [0.1, 3.0, 100.0]

# card P4c2, PLANE_APPROXIMATIONS: items (1), (2) and (8) as the card reads
CARD_ITEM_1 = ('(1) flux-weighted homogenization over each slice (the radial structure '
               'averaged), except D (item 2)')
CARD_ITEM_2 = ("(2) Fick's law with D = 1/(3 sigma_tr,J), the current-weighted transport "
               'cross section of the slice from the CE z-current moments (P1 in-scatter of '
               'the z-current, P_zz = phi/3); the flux-weighted D of the record on the '
               'slices listed as unresolved')
CARD_ITEM_8 = ('(8) a transverse-leakage removal Sigma_L = L_rad / phi per slice and group '
               'from the CE leakage through the r = 90 cm vacuum cylinder, the same in the '
               'static and dynamic operators')
# the balance note of static_comparison at 8645cec (pre-P4c2), unchanged by P4c2
OLD_BALANCE_NOTE = ('the residual of the surrogate balance with the CE flux, CE axial '
                    'currents and k_ce, over the removal rate (sigma_a + out-scatter) '
                    'flux; it holds each slice\'s transverse leakage (the surrogate has '
                    'no transverse-leakage term, D13 item 8), so the sum over slices and '
                    'groups is about -L_rad, plus the conservation error of the map')
OLD_TOP_KEYS = {'kind', 'static_note', 'labels', 'surrogate_sha256', 'group_structure', 'k_ce',
                'm', 'states', 'richardson', 'F_ce_unit_total', 'definitions',
                'axial_current', 'balance'}
OLD_STATE_KEYS = {'k_fv', 'inv_k_fv', 'delta_rho_pcm', 'second_to_first_ratio',
                  'F_unit_total', 'e_F', 'e_phi', 'e_phi_shape', 'flux_unit_production'}
OLD_AXIAL_KEYS = {'e_J', 'J_fick', 'J_ce', 'rule'}
OLD_BALANCE_KEYS = {'max_abs_relative_per_group', 'relative', 'residual', 'sum_residual',
                    'ce_production_over_k_ce', 'note'}
K_CE = 0.9876


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _prov(domain=None) -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-8',
            'condensation': 'synthetic', 'truncation': {}, 'host': 'synthetic',
            'domain': {'kept_regions_of_mesh': [K0, K0+len(WIDTHS)-1]} if domain is None
            else domain}


def _spectrum(rng, R, G, *, lead=40.0):
    if G == 1:
        return np.ones((R, 1))
    x = rng.uniform(0.5, 1.5, (R, G))
    x[:, 0] *= lead
    return x/x.sum(axis=1, keepdims=True)


def syn(G: int, *, member: bool = True, domain=None, **edit) -> sg.SurrogateSet:
    """A synthetic 'z' set: five unequal slices on z = [-13, 8] cm, slice 0
    a reflector (no fission), G groups (downscatter chain, an upscatter
    G-1 -> G-2 and an in-group term), C = 2 families (beta by fissioning
    group), D != 1 jumping at every face, CE flux, production (total
    != 1) and axial currents arbitrary (the last group's negative on every
    face); with the member a Sigma_L of the size of sigma_a, one entry
    exactly 0. numpy.random.default_rng(20261021)."""
    rng = np.random.default_rng(RNG_SEED)
    R, C = len(WIDTHS), 2
    fuel = np.array([False, True, True, True, True])
    D = rng.uniform(0.3, 1.6, (R, G))
    v = np.geomspace(2.0e+7, 2.2e+5, G)[None, :]*rng.uniform(0.95, 1.05, (R, 1))
    sa = rng.uniform(1.0e-3, 2.0e-2, (R, G))*np.linspace(1.0, 3.0, G)
    ns = np.where(fuel[:, None], rng.uniform(2.0e-3, 4.0e-2, (R, G))*np.linspace(1.0, 4.0, G),
                  0.0)
    sc = np.zeros((R, G, G))                                 # [r, to, from]
    for g in range(G-1):
        sc[:, g+1, g] = rng.uniform(5.0e-3, 3.0e-2, R)
    if G >= 2:
        sc[:, G-2, G-1] = rng.uniform(1.0e-5, 3.0e-4, R)
    sc[:, 0, 0] = rng.uniform(0.0, 1.0e-3, R)
    flux = rng.uniform(0.5, 3.0, (R, G))
    J = rng.uniform(-0.1, 0.1, (R+1, G))
    J[:, G-1] = -rng.uniform(0.01, 0.05, R+1)
    tl = rng.uniform(0.2, 1.0, (R, G))*sa
    tl[2, 0] = 0.0
    arrays = dict(
        D=D, D_std=0.01*D*rng.uniform(0.5, 1.5, (R, G)), v=v, sigma_a=sa,
        sigma_t=sa+sc.sum(axis=1), nu_sigma_f=ns, chi_prompt=_spectrum(rng, R, G),
        scatter=sc, flux=flux, fission_production=0.83*(ns*flux).sum(axis=1),
        beta=rng.uniform(1.0e-3, 5.0e-3, (C, G)), chi_delayed=_spectrum(rng, C, G, lead=5.0),
        lambda_=np.array([0.08, 1.2]), beta_region=np.zeros((R, C, G)),
        lambda_region=np.zeros((R, C)), chi_fallback=~fuel,
        group_edges_ev=np.array(EDGES[G]),
        z_edges_cm=Z_LO+np.concatenate([[0.0], np.cumsum(WIDTHS)]), axial_current=J)
    if member:
        arrays.update(transverse_leakage=tl, transverse_leakage_std=0.05*tl)
    arrays.update(edit)
    return sg.SurrogateSet(group_structure=STRUCTURES[G], layout='z',
                           provenance=_prov(domain), **arrays)


def fold(s: sg.SurrogateSet) -> sg.SurrogateSet:
    """The set with sigma_a := sigma_a + transverse_leakage and no member."""
    return dataclasses.replace(s, sigma_a=s.sigma_a+s.transverse_leakage,
                               transverse_leakage=None, transverse_leakage_std=None)


def assert_item8_only(ls, lf):
    """Label lists of a member set (ls) and its fold (lf): equal but at
    index 7, where the member set states MEMBER_TRANSVERSE_ITEM and the fold
    the record's '(8) no transverse-leakage term' (REV-f7bc1a3-01)."""
    ls, lf = list(ls), list(lf)
    assert len(ls) == len(lf) == 9
    assert [i for i, (a, b) in enumerate(zip(ls, lf)) if a != b] == [7]
    assert ls[7] == sg.MEMBER_TRANSVERSE_ITEM and lf[7] == sg.NO_TRANSVERSE_ITEM


def assert_yaml_diff(ys, yf, s, f):
    """material_yaml lines of a member set and its fold: they differ only
    in the sha256 header line and in the approximation line of item (8)."""
    assert len(ys) == len(yf)
    diff = [i for i, (a, b) in enumerate(zip(ys, yf)) if a != b]
    assert len(diff) == 2, diff
    sha, item = diff
    assert ys[sha].startswith('# surrogate sha256') and yf[sha].startswith('# surrogate sha256')
    assert s.sha256.upper() in ys[sha] and f.sha256.upper() in yf[sha]
    assert ys[item] == f'#   {sg.MEMBER_TRANSVERSE_ITEM}'
    assert yf[item] == f'#   {sg.NO_TRANSVERSE_ITEM}'


@lru_cache(maxsize=None)
def SYN(G: int):
    s = syn(G)
    return s, fold(s)


# ---------------------------------------------------------------- bitwise comparison
def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def same_tree(a, b, where='$'):
    """Recursive bitwise equality (dicts by keys, sequences by item, floats
    by their bytes, arrays by dtype, shape and bytes, meshes by their
    arrays); AssertionError naming the first difference."""
    if isinstance(a, Mesh1D) or isinstance(b, Mesh1D):
        assert isinstance(a, Mesh1D) and isinstance(b, Mesh1D), where
        for k in ('cell_centers', 'cell_widths'):
            assert same(getattr(a, k), getattr(b, k)), f'{where}.{k}'
        assert float(a.length).hex() == float(b.length).hex(), f'{where}.length'
        return
    if isinstance(a, dict) or hasattr(a, 'keys'):
        assert set(a.keys()) == set(b.keys()), f'{where}: keys {set(a) ^ set(b)}'
        for k in a.keys():
            same_tree(a[k], b[k], f'{where}.{k}')
        return
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert same(a, b), where
        return
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same_tree(x, y, f'{where}[{i}]')
        return
    if isinstance(a, float) or isinstance(b, float):
        assert type(a) is type(b) and np.float64(a).tobytes() == np.float64(b).tobytes(), \
            f'{where}: {a!r} != {b!r}'
        return
    assert type(a) is type(b) and a == b, f'{where}: {a!r} != {b!r}'


def windows(s):
    z = s.z_edges_cm
    return [sg.slab_window(s), (float(z[1]), float(z[3]))]


def _modes(s):
    return sg.default_modes(s, windows(s)) + [sg.source_mode(0, windows(s)[1])]


# ================================================================ H3 fold equivalence
GS = [1, 2, 4]


@pytest.mark.parametrize('G', GS)
def test_h3_member_differs_from_raw(G):
    """Guard: the synthetic Sigma_L moves the removal far beyond roundoff
    (so a fold left out, doubled or misplaced is visible), it has an exact
    zero, and the k of the folded and the raw set differ."""
    s, f = SYN(G)
    assert np.all(s.transverse_leakage >= 0) and s.transverse_leakage[2, 0] == 0.0
    assert np.all(s.transverse_leakage[s.transverse_leakage > 0]
                  >= 0.2*s.sigma_a[s.transverse_leakage > 0])
    raw = syn(G, member=False)
    assert abs(sg.static_state(f, 2).k-sg.static_state(raw, 2).k) > 1e-3


@pytest.mark.parametrize('G', GS)
@pytest.mark.parametrize('u', [sg.STAGNANT_U, 0.5])
def test_h3_regions(G, u):
    s, f = SYN(G)
    same_tree(s.regions(u), f.regions(u))
    for r, reg in enumerate(s.regions(u)):
        assert reg['medium']['sigma_a'] == (s.sigma_a[r]+s.transverse_leakage[r]).tolist()
        assert reg['medium']['D'] == s.D[r].tolist()


@pytest.mark.parametrize('G', GS)
@pytest.mark.parametrize('m', [1, 3])
def test_h3_cell_arrays(G, m):
    """Every key bitwise; the set with the member also gives the field
    itself, (G, n), the region rows repeated m times; the folded set gives
    no such key."""
    s, f = SYN(G)
    cs, cf = s.cell_arrays(m, 0.5), f.cell_arrays(m, 0.5)
    tl = cs.pop('transverse_leakage')
    assert 'transverse_leakage' not in cf
    same_tree(cs, cf)
    want = np.ascontiguousarray(np.repeat(s.transverse_leakage, m, axis=0).T)
    assert same(tl, want) and tl.shape == (G, m*s.n_regions)
    assert same(cs['sigma_a'], np.ascontiguousarray(
        np.repeat(s.sigma_a+s.transverse_leakage, m, axis=0).T))
    assert same(cs['D'], np.ascontiguousarray(np.repeat(s.D, m, axis=0).T))


@pytest.mark.parametrize('G', GS)
def test_h3_material_set_and_yaml(G):
    """material_set dicts bitwise and the material_yaml texts equal line
    for line but the sha256 header line; the reflector slice (no fission)
    refused by both."""
    s, f = SYN(G)
    for r in range(s.n_regions):
        if r == 0:
            for x in (s, f):
                with pytest.raises(ValueError, match='nu_sigma_f'):
                    x.material_set(r)
            continue
        for u in (0.0, 0.5):
            same_tree(s.material_set(r, u), f.material_set(r, u))
        assert_yaml_diff(s.material_yaml(r).splitlines(), f.material_yaml(r).splitlines(),
                         s, f)
        assert s.material_set(r)['medium']['sigma_a'] == \
            (s.sigma_a[r]+s.transverse_leakage[r]).tolist()


def test_h3_material_set_positivity_on_the_folded_sigma_a():
    """The schema's positivity is judged on sigma_a + transverse_leakage: a
    slice with sigma_a 0 and Sigma_L > 0 in one group is accepted, the same
    slice without the member refused."""
    s0 = syn(2)
    sa = s0.sigma_a.copy()
    sa[3, 1] = 0.0
    s = syn(2, sigma_a=sa)
    assert s.transverse_leakage[3, 1] > 0
    m = s.material_set(3)
    assert m['medium']['sigma_a'][1] == s.transverse_leakage[3, 1]
    with pytest.raises(ValueError, match='sigma_a'):
        syn(2, member=False, sigma_a=sa).material_set(3)


@pytest.mark.parametrize('G', GS)
def test_h3_basis_state(G):
    """basis_state (a uniform-scatter copy of each set: BasisState takes one
    (G, G) scatter) gives bitwise the arrays of the folded set."""
    s0, _ = SYN(G)
    s = dataclasses.replace(s0, scatter=np.repeat(s0.scatter[:1], s0.n_regions, axis=0))
    f = fold(s)
    st = sg.static_state(s, 2, u=0.5)
    bs, bf = s.basis_state(st.mesh, st.phi0, 0.5), f.basis_state(st.mesh, st.phi0, 0.5)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'phi0', 'chi_prompt'):
        assert same(getattr(bs, k), getattr(bf, k)), k
    assert bs.u == bf.u
    same_tree(bs.precursors, bf.precursors)
    assert same(bs.sigma_a, np.ascontiguousarray(
        np.repeat(s.sigma_a+s.transverse_leakage, 2, axis=0).T))


@lru_cache(maxsize=None)
def states(G: int, which: str, ms=(2, 4, 8)):
    s, f = SYN(G)
    x = s if which == 's' else f
    return tuple(sg.static_state(x, m) for m in ms)


def _state_tree(st):
    return dict(k=st.k, phi0=st.phi0, C0=st.C0, psi0=st.psi0, psi0_C=st.psi0_C,
                eigenvalues=st.eigenvalues, mesh=st.mesh, region=st.region,
                problem={k: v for k, v in st.problem.items()})


@pytest.mark.parametrize('G', GS)
def test_h3_static_state(G):
    s, f = SYN(G)
    for a, b in zip(states(G, 's'), states(G, 'f')):
        same_tree(_state_tree(a), _state_tree(b))
        assert a.record['surrogate_sha256'] == s.sha256 != f.sha256 == b.record['surrogate_sha256']
    # k far from 1 (H5's normalization visible). TASK-20261201-01 R4b2-1: judged on the
    # finest state (m = 8), was the m = 2 state: these five unequal slices with D jumping
    # at every face take the series face conductance, and the G = 2 m = 2 k moved from
    # 1.0150649321051213 to 0.9948287668195606 (m = 8: 0.9820534995777053 under the old
    # rule, 0.9767951905425623 now; G = 1, 4 stay beyond 0.17)
    assert abs(states(G, 's')[-1].k-1.0) > 1e-2


def _without_ids(c: dict) -> dict:
    c = json.loads(json.dumps(c))
    c.pop('labels')
    c.pop('surrogate_sha256')
    c['balance'].pop('removal_rule')
    return c


@pytest.mark.parametrize('G', GS)
def test_h3_static_comparison(G):
    """Every key of static_comparison but the labels, the sha256 and the
    balance's removal_rule text bitwise (axial_current_fv included)."""
    s, f = SYN(G)
    cs = sg.static_comparison(s, list(states(G, 's')), K_CE)
    cf = sg.static_comparison(f, list(states(G, 'f')), K_CE)
    same_tree(_without_ids(cs), _without_ids(cf))
    assert_item8_only(cs['labels']['approximations'], cf['labels']['approximations'])
    rs, rf = cs['balance']['removal_rule'], cf['balance']['removal_rule']
    assert '(sigma_a + transverse_leakage)' in rs and 'no transverse_leakage member' not in rs
    assert 'no transverse_leakage member' in rf and '(sigma_a + transverse_leakage)' not in rf


@pytest.mark.parametrize('G', GS)
@pytest.mark.parametrize('route', ['forward', 'adjoint'])
def test_h3_noise_kernel(G, route):
    s, f = SYN(G)
    ks = sg.noise_kernel(s, states(G, 's')[0], _modes(s), sg.default_detectors(s, windows(s)),
                         OMEGAS, route=route)
    kf = sg.noise_kernel(f, states(G, 'f')[0], _modes(f), sg.default_detectors(f, windows(f)),
                         OMEGAS, route=route)
    assert same(ks.K, kf.K) and same(ks.R0, kf.R0)
    assert ks.labels['surrogate_sha256'] == s.sha256 and kf.labels['surrogate_sha256'] == f.sha256
    raw = syn(G, member=False)
    kr = sg.noise_kernel(raw, sg.static_state(raw, 2), _modes(raw),
                         sg.default_detectors(raw, windows(raw)), OMEGAS, route=route)
    assert np.abs(kr.K-ks.K).max() > 1e-6*np.abs(ks.K).max()      # the member is visible


# ================================================================ H1 unchanged
@pytest.mark.parametrize('G', GS)
def test_h1_adapters_without_the_member(G):
    """A set without the member: the pre-P4c2 adapters (transcribed: every
    coefficient the set's own, the raw sigma_a), no 'transverse_leakage'
    key, both members None."""
    raw = syn(G, member=False)
    assert raw.transverse_leakage is None and raw.transverse_leakage_std is None
    m = 2
    ca = raw.cell_arrays(m, 0.5)
    assert 'transverse_leakage' not in ca
    cell = np.repeat(np.arange(raw.n_regions), m)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        assert same(ca[k], np.ascontiguousarray(getattr(raw, k)[cell].T)), k
    assert same(ca['scatter'], np.ascontiguousarray(raw.scatter[cell].transpose(1, 2, 0)))
    for r, reg in enumerate(raw.regions(0.5)):
        assert reg['medium']['sigma_a'] == raw.sigma_a[r].tolist()
    assert raw.material_set(1)['medium']['sigma_a'] == raw.sigma_a[1].tolist()
    u = dataclasses.replace(raw, scatter=np.repeat(raw.scatter[:1], raw.n_regions, axis=0))
    st = sg.static_state(u, 2, u=0.5)
    assert same(u.basis_state(st.mesh, st.phi0, 0.5).sigma_a,
                np.ascontiguousarray(u.sigma_a[cell].T))


def _fick(s):
    dz = np.diff(s.z_edges_cm)
    ph = s.flux/dz[:, None]
    Df = 2*s.D[:-1]*s.D[1:]/(s.D[:-1]+s.D[1:])
    return -Df*(ph[1:]-ph[:-1])/(0.5*(dz[1:]+dz[:-1]))[:, None]


@pytest.mark.parametrize('G', [2, 4])
def test_h1_static_comparison_keys_and_note(G):
    """The pre-P4c2 keys stay (P4c2 adds only states[m].axial_current_fv
    and balance.removal_rule); the balance note is 8645cec's text; e_J is
    Fick's law on the CE slice fluxes, not the FV currents."""
    raw = syn(G, member=False)
    c = sg.static_comparison(raw, [sg.static_state(raw, m) for m in (2, 4)], K_CE)
    assert set(c) == OLD_TOP_KEYS
    for st in c['states'].values():
        assert set(st) == OLD_STATE_KEYS | {'axial_current_fv'}
    assert set(c['axial_current']) == OLD_AXIAL_KEYS
    assert set(c['balance']) == OLD_BALANCE_KEYS | {'removal_rule'}
    assert c['balance']['note'] == OLD_BALANCE_NOTE
    Jf, Jce = _fick(raw), raw.axial_current[1:-1]
    e = [float(np.abs(Jf[:, g]-Jce[:, g]).max()/np.abs(Jce[:, g]).max()) for g in range(G)]
    np.testing.assert_allclose(c['axial_current']['e_J'], e, rtol=1e-12)
    fv = c['states']['4']['axial_current_fv']['e_J_fv']
    assert all(abs(a-b) > 1e-6*b for a, b in zip(fv, e))     # e_J and e_J_fv distinct


# ================================================================ D13 item (8) of a member set
def test_item8_constants():
    """NO_TRANSVERSE_ITEM is APPROXIMATIONS' item (8); the member's item is
    an item (8) stating a transverse-leakage removal, and neither is in
    PLANE_APPROXIMATIONS."""
    assert sg.NO_TRANSVERSE_ITEM == sg.APPROXIMATIONS[7] == '(8) no transverse-leakage term'
    m = sg.MEMBER_TRANSVERSE_ITEM
    assert m.startswith('(8) ') and 'transverse-leakage removal' in m and 'no transverse' not in m
    assert sg.NO_TRANSVERSE_ITEM not in sg.PLANE_APPROXIMATIONS
    assert m not in sg.PLANE_APPROXIMATIONS


@pytest.mark.parametrize('G', GS)
def test_item8_labels_of_member_and_plain_sets(G):
    """labels(): a member set states MEMBER_TRANSVERSE_ITEM in place of item
    (8), every other item its own; a set without the member (raw, or the
    fold) keeps APPROXIMATIONS as is; the labels' sha256 is the set's."""
    s, f = SYN(G)
    assert_item8_only(s.labels()['approximations'], f.labels()['approximations'])
    for x in (f, syn(G, member=False)):
        assert x.labels()['approximations'] == list(sg.APPROXIMATIONS)
    for norm in (None, 'a normalization'):
        assert s.labels(norm)['approximations'][7] == sg.MEMBER_TRANSVERSE_ITEM
    assert s.labels()['surrogate_sha256'] == s.sha256
    st = states(G, 's')[0]
    assert list(st.record['labels']['approximations']) == s.labels()['approximations']


@pytest.mark.parametrize('G', GS)
def test_item8_approximations_metadata_and_sha_unchanged(G, tmp_path):
    """The member set's approximations attribute, its metadata and the npz
    metadata member keep APPROXIMATIONS: the item (8) restatement lives in
    labels() only, so the sha256 is that of the stored list."""
    s, _ = SYN(G)
    assert tuple(s.approximations) == sg.APPROXIMATIONS
    assert s.metadata()['approximations'] == list(sg.APPROXIMATIONS)
    s.write(tmp_path/'a')
    with np.load(tmp_path/'a'/'surrogate.npz', allow_pickle=False) as z:
        meta = json.loads(str(z['metadata'][()]))
    assert meta['approximations'] == list(sg.APPROXIMATIONS)
    alt = dataclasses.replace(s, approximations=s.labels()['approximations'])
    assert alt.sha256 != s.sha256           # the stored list is part of the sha256


@pytest.mark.parametrize('G', GS)
def test_item8_write_read_round_trip(G, tmp_path):
    """A member set written and read back: the manifest labels state
    MEMBER_TRANSVERSE_ITEM, read() accepts its own artifact, and the read
    set's labels, approximations and sha256 are the written set's; a
    manifest whose labels keep '(8) no transverse-leakage term' (a member
    artifact as written before REV-f7bc1a3-01) is refused."""
    s, _ = SYN(G)
    man = s.write(tmp_path/'a')
    assert man['labels']['approximations'] == s.labels()['approximations']
    assert man['labels']['approximations'][7] == sg.MEMBER_TRANSVERSE_ITEM
    disk = json.loads((tmp_path/'a'/'manifest.json').read_text())
    assert disk['labels']['approximations'][7] == sg.MEMBER_TRANSVERSE_ITEM
    back = sg.read(tmp_path/'a')
    assert back.sha256 == s.sha256 and tuple(back.approximations) == sg.APPROXIMATIONS
    assert back.labels() == s.labels()
    old = tmp_path/'old'
    shutil.copytree(tmp_path/'a', old)
    disk['labels']['approximations'][7] = sg.NO_TRANSVERSE_ITEM
    (old/'manifest.json').write_text(json.dumps(disk, indent=2, sort_keys=True) + '\n')
    with pytest.raises(ValueError, match='labels'):
        sg.read(old)


def test_item8_replaced_by_value_not_position():
    """A member set whose list holds item (8) elsewhere (reversed order)
    gets it restated where it stands; a member set whose list lacks it
    (custom items) is stated as is."""
    rev = tuple(reversed(sg.APPROXIMATIONS))
    s = syn(2, approximations=rev)
    lab = s.labels()['approximations']
    want = [sg.MEMBER_TRANSVERSE_ITEM if a == sg.NO_TRANSVERSE_ITEM else a for a in rev]
    assert lab == want and lab[1] == sg.MEMBER_TRANSVERSE_ITEM
    assert lab[7] == rev[7]
    custom = ('(1) one', '(2) two', '(3) three', '(4) four', '(5) five', '(6) six', '(7) seven',
              '(8) eight', '(9) nine')
    assert syn(2, approximations=custom).labels()['approximations'] == list(custom)


# ================================================================ H2 the member
def _xz(**edit):
    s = syn(2, member=False, axial_current=None)
    return dataclasses.replace(s, layout='xz', x_edges_cm=np.array([0.0, 5.0]), **edit)


def test_h2_xz_set_valid_without_the_member():
    assert _xz().layout == 'xz'


def test_h2_refuses_the_xz_layout():
    tl = syn(2).transverse_leakage
    with pytest.raises(ValueError, match='transverse_leakage'):
        _xz(transverse_leakage=tl)


R5, G2 = len(WIDTHS), 2


def _tl():
    return np.array(syn(2).transverse_leakage)


def _neg():
    a = _tl()
    a[1, 1] = -1e-300
    return a


def _put(v):
    def f():
        a = _tl()
        a[4, 0] = v
        return a
    return f


BAD_MEMBER = {
    'shape-R+1': lambda: np.zeros((R5+1, G2)),
    'shape-G,R': lambda: np.zeros((G2, R5)),
    'shape-R': lambda: np.zeros(R5),
    'shape-R,G,1': lambda: np.zeros((R5, G2, 1)),
    'negative': _neg,
    'nan': _put(np.nan),
    '+inf': _put(np.inf),
    'complex': lambda: _tl()+0j,
}


@pytest.mark.parametrize('case', list(BAD_MEMBER))
def test_h2_refuses_a_bad_member(case):
    with pytest.raises(ValueError):
        syn(2, transverse_leakage=BAD_MEMBER[case](), transverse_leakage_std=None)


BAD_STD = {
    'negative': lambda: -0.1*_tl(),
    'nan': lambda: np.full((R5, G2), np.nan),
    'inf': lambda: np.full((R5, G2), np.inf),
    'shape': lambda: np.zeros((R5+1, G2)),
    'shape-transposed': lambda: np.zeros((G2, R5)),
}


@pytest.mark.parametrize('case', list(BAD_STD))
def test_h2_refuses_a_bad_std(case):
    with pytest.raises(ValueError):
        syn(2, transverse_leakage_std=BAD_STD[case]())


def test_h2_refuses_a_std_without_the_member():
    with pytest.raises(ValueError, match='transverse_leakage_std'):
        syn(2, member=False, transverse_leakage_std=np.zeros((R5, G2)))


def test_h2_accepts_zero_and_defaults_the_std():
    s = syn(2, transverse_leakage=np.zeros((R5, G2)), transverse_leakage_std=None)
    assert same(s.transverse_leakage_std, np.zeros((R5, G2)))
    assert same(s.transverse_leakage, np.zeros((R5, G2)))
    assert not s.transverse_leakage.flags.writeable


@pytest.mark.parametrize('G', GS)
def test_h2_write_read_round_trip(G, tmp_path):
    s, _ = SYN(G)
    s.write(tmp_path/'with')
    back = sg.read(tmp_path/'with')
    assert back.sha256 == s.sha256
    assert same(back.transverse_leakage, s.transverse_leakage)
    assert same(back.transverse_leakage_std, s.transverse_leakage_std)
    assert set(back.arrays()) == set(s.arrays())
    for k, v in s.arrays().items():
        assert same(back.arrays()[k], v), k
    same_tree(back.cell_arrays(2, 0.5), s.cell_arrays(2, 0.5))
    man = json.loads((tmp_path/'with'/'manifest.json').read_text())
    assert {'transverse_leakage', 'transverse_leakage_std'} <= set(man['arrays'])
    raw = syn(G, member=False)
    raw.write(tmp_path/'without')
    man = json.loads((tmp_path/'without'/'manifest.json').read_text())
    assert not {'transverse_leakage', 'transverse_leakage_std'} & set(man['arrays'])
    assert sg.read(tmp_path/'without').transverse_leakage is None


# ================================================================ _balance with the member
def my_balance(s, k_ce):
    R, G = s.n_regions, s.groups
    tl = np.zeros((R, G)) if s.transverse_leakage is None else s.transverse_leakage
    bh = s.beta.sum(axis=0)
    res = np.zeros((R, G))
    rem = np.zeros((R, G))
    for r in range(R):
        for g in range(G):
            out = sum(s.scatter[r, h, g] for h in range(G) if h != g)
            inn = sum(s.scatter[r, g, h]*s.flux[r, h] for h in range(G) if h != g)
            births = sum((s.chi_prompt[r, g]*(1-bh[h])
                          + sum(s.chi_delayed[i, g]*s.beta[i, h] for i in range(s.families)))
                         * s.nu_sigma_f[r, h]*s.flux[r, h] for h in range(G))
            rem[r, g] = (s.sigma_a[r, g]+tl[r, g]+out)*s.flux[r, g]
            res[r, g] = (s.axial_current[r+1, g]-s.axial_current[r, g]) + rem[r, g] - inn \
                - births/k_ce
    return res, rem


@pytest.mark.parametrize('G', GS)
def test_balance_counts_the_member_in_the_removal(G):
    s, _ = SYN(G)
    c = sg.static_comparison(s, states(G, 's')[0], K_CE)
    res, rem = my_balance(s, K_CE)
    scale = np.abs(rem).max()
    np.testing.assert_allclose(c['balance']['residual'], res, rtol=0, atol=1e-13*scale)
    np.testing.assert_allclose(np.array(c['balance']['relative'], dtype=float), res/rem,
                               rtol=1e-11, atol=1e-13)
    tl_rate = s.transverse_leakage*s.flux
    assert tl_rate.max() > 1e6*1e-13*scale           # the member's term is visible


# ================================================================ H5 e_J_fv
def my_fv_currents(s: sg.SurrogateSet, st, m: int):
    """The card's rule, from the set's own arrays and the state's phi0."""
    R, G = s.n_regions, s.groups
    dx = np.repeat(np.diff(s.z_edges_cm)/m, m)
    ns = np.repeat(s.nu_sigma_f, m, axis=0).T
    phi = np.asarray(st.phi0)
    phi = phi/float((ns*phi*dx[None, :]).sum())
    J = np.zeros((R-1, G))
    for f in range(1, R):
        a, b = f*m-1, f*m
        Df = 2*s.D[f-1]*s.D[f]/(s.D[f-1]+s.D[f])
        J[f-1] = -Df*(phi[:, b]-phi[:, a])/(0.5*(dx[a]+dx[b]))
    Jce = s.axial_current[1:-1]/float((s.nu_sigma_f*s.flux).sum())
    e = [float(np.abs(J[:, g]-Jce[:, g]).max()/np.abs(Jce[:, g]).max()) for g in range(G)]
    ratio = [float(np.abs(J[:, g]).sum()/np.abs(Jce[:, g]).sum()) for g in range(G)]
    return J, Jce, e, ratio


@pytest.mark.parametrize('G', GS)
def test_h5_e_J_fv_equals_the_transcription(G):
    s, _ = SYN(G)
    sts = states(G, 's')
    c = sg.static_comparison(s, list(sts), K_CE)
    assert abs((s.nu_sigma_f*s.flux).sum()-1.0) > 1e-2             # CE production != 1
    for st in sts:
        m = st.n_cells//s.n_regions
        acf = c['states'][str(m)]['axial_current_fv']
        J, Jce, e, ratio = my_fv_currents(s, st, m)
        assert acf['n_faces'] == s.n_regions-1
        assert np.array(acf['J_fv']).shape == (s.n_regions-1, G)
        np.testing.assert_allclose(acf['J_fv'], J, rtol=1e-12, atol=1e-12*np.abs(J).max())
        np.testing.assert_allclose(acf['J_ce_unit_production'], Jce, rtol=1e-14)
        np.testing.assert_allclose(acf['e_J_fv'], e, rtol=1e-12)
        np.testing.assert_allclose(acf['sum_abs_ratio_fv_over_ce'], ratio, rtol=1e-12)


def test_h5_guards_make_each_factor_visible():
    """Each alternative reading of the rule moves e_J_fv far beyond 1e-12:
    phi0 as stored (production with nu_sigma_f/k), J_CE per source neutron,
    the arithmetic face D, one cell width for c, the faces inside the
    slices, the sign, a signed max denominator (the last group's CE
    currents are all negative)."""
    s, _ = SYN(4)
    st = states(4, 's')[0]
    m = 2
    J, Jce, e, _ = my_fv_currents(s, st, m)
    k = st.k
    dx = np.repeat(np.diff(s.z_edges_cm)/m, m)
    alt = {}
    alt['phi0-as-stored'] = (J/k, Jce)
    alt['J_CE-per-source'] = (J, s.axial_current[1:-1])
    phi = st.phi0/float((np.repeat(s.nu_sigma_f, m, axis=0).T*st.phi0*dx).sum())
    Ja = np.zeros_like(J)
    Jw = np.zeros_like(J)
    Jin = np.zeros_like(J)
    for f in range(1, s.n_regions):
        a, b = f*m-1, f*m
        Df = 2*s.D[f-1]*s.D[f]/(s.D[f-1]+s.D[f])
        Ja[f-1] = -0.5*(s.D[f-1]+s.D[f])*(phi[:, b]-phi[:, a])/(0.5*(dx[a]+dx[b]))
        Jw[f-1] = -Df*(phi[:, b]-phi[:, a])/dx[a]
        Jin[f-1] = -Df*(phi[:, b+1]-phi[:, a+1])/(0.5*(dx[a+1]+dx[b+1]))
    alt['arithmetic-D'] = (Ja, Jce)
    alt['one-width'] = (Jw, Jce)
    alt['inside-cells'] = (Jin, Jce)
    alt['sign'] = (-J, Jce)
    for name, (Jx, Jy) in alt.items():
        ex = [float(np.abs(Jx[:, g]-Jy[:, g]).max()/np.abs(Jy[:, g]).max()) for g in range(4)]
        assert max(abs(a-b)/b for a, b in zip(ex, e)) > 1e-6, name
    g = 3
    assert np.all(Jce[:, g] < 0)
    signed = float(np.abs(J[:, g]-Jce[:, g]).max()/Jce[:, g].max())
    assert signed < 0 < e[g]


def test_h5_none_without_ce_axial_currents_and_present_with_them():
    raw = syn(2, axial_current=None)
    c = sg.static_comparison(raw, sg.static_state(raw, 2), K_CE)
    assert c['states']['2']['axial_current_fv'] is None
    s, _ = SYN(2)
    c = sg.static_comparison(s, states(2, 's')[0], K_CE)
    assert c['states']['2']['axial_current_fv'] is not None


# ================================================================ H4 with_plane_homogenization
def plane_parts(s: sg.SurrogateSet, *, seed: int = 7, mask=None) -> dict:
    """The per-structure arrays of a plane file for set s: D_J near s.D,
    D_J_std, an unresolved mask (slice 0 in every group, the last slice in
    the last group, slice 2 in group 0, none for G = 1 but slice 0),
    D_plane by the OQ-43 rule (s.D and s.D_std at the unresolved slices),
    Sigma_L of the size of sigma_a with its std, and extras the reader
    ignores."""
    rng = np.random.default_rng(seed)
    R, G = s.n_regions, s.groups
    D_J = s.D*rng.uniform(0.85, 1.15, (R, G))
    D_J_std = 0.02*D_J*rng.uniform(0.5, 1.5, (R, G))
    if mask is None:
        mask = np.zeros((R, G), bool)
        mask[0, :] = True
        mask[R-1, G-1] = True
        mask[2, 0] = True
    L = rng.uniform(0.3, 1.0, (R, G))*s.sigma_a
    return dict(D_J=D_J, D_J_std=D_J_std, D_plane=np.where(mask, s.D, D_J),
                D_plane_std=np.where(mask, s.D_std, D_J_std), unresolved=mask,
                Sigma_L=L, Sigma_L_std=0.03*L, Sigma_tr_J=1.0/(3.0*D_J),
                J_z=rng.uniform(0.1, 1.0, (R, G)), f=np.full((R, G), 1/3))


def write_plane(path: Path, members, *, k0: int = K0, k1=None, z_edges=None,
                meta_edit=None, arr_edit=None, drop=()) -> Path:
    """A plane.npz in the import tool's layout. members: [(set, parts)], in
    the file's structure order."""
    first = members[0][0]
    R = first.n_regions
    arrays = {}
    for s, parts in members:
        for name, a in parts.items():
            arrays[f'{s.group_structure}__{name}'] = np.asarray(a)
    arrays['z_edges_cm'] = np.array(first.z_edges_cm if z_edges is None else z_edges)
    meta = dict(kind='mgxs_surrogate plane moments',
                structures=[s.group_structure for s, _ in members],
                z_set_sha256={s.group_structure: s.sha256 for s, _ in members},
                k0=k0, k1=k0+R-1 if k1 is None else k1,
                group_edges_ev_msrnoise={s.group_structure: s.group_edges_ev.tolist()
                                         for s, _ in members},
                n_replicas=5, seeds=[2101, 2102, 2103, 2104, 2105],
                rules={'unresolved': 'synthetic rule text'},
                thresholds={'j_frac': 0.05, 'rse_max': 0.05},
                task='TASK-20261015-01', tool='tools/mgxs_surrogate.py')
    if meta_edit:
        meta_edit(meta)
    if arr_edit:
        arr_edit(arrays)
    arrays['metadata'] = np.array(json.dumps(meta))
    for k in drop:
        arrays.pop(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as fh:
        np.savez(fh, **arrays)
    return path


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def base2():
    """A CASMO-2 record-like set without the member, its parts, and a G = 4
    set of the same slices (another structure of the same file)."""
    s = syn(2, member=False)
    s4 = syn(4, member=False)
    return s, plane_parts(s), s4, plane_parts(s4, seed=11)


def test_h4_places_D_and_sigma_L(base2, tmp_path):
    s, parts, s4, parts4 = base2
    p = write_plane(tmp_path/'plane'/'plane.npz', [(s4, parts4), (s, parts)])
    out = sg.with_plane_homogenization(s, p)
    assert same(out.D, parts['D_plane']) and same(out.D_std, parts['D_plane_std'])
    assert same(out.transverse_leakage, parts['Sigma_L'])
    assert same(out.transverse_leakage_std, parts['Sigma_L_std'])
    mask = parts['unresolved']
    assert same(out.D[mask], s.D[mask]) and same(out.D_std[mask], s.D_std[mask])
    assert same(out.D[~mask], parts['D_J'][~mask])
    assert same(out.D_std[~mask], parts['D_J_std'][~mask])
    assert not np.array_equal(out.D_std, s.D_std)
    # every other array the base set's (the raw sigma_a included)
    for k in ('v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'chi_prompt', 'scatter', 'flux',
              'fission_production', 'beta', 'chi_delayed', 'lambda_', 'axial_current',
              'z_edges_cm', 'group_edges_ev', 'sigma_a_std'):
        assert same(getattr(out, k), getattr(s, k)), k
    assert out.group_structure == s.group_structure and out.layout == 'z'
    # the solvers see sigma_a + Sigma_L
    assert same(out.cell_arrays(1, 0.5)['sigma_a'],
                np.ascontiguousarray((s.sigma_a+parts['Sigma_L']).T))
    # a directory holding plane.npz reads the same
    same_tree(sg.with_plane_homogenization(s, tmp_path/'plane').arrays(), out.arrays())
    assert sg.with_plane_homogenization(s, tmp_path/'plane').sha256 == out.sha256


def test_h4_structure_chosen_by_name(base2, tmp_path):
    """The set's own structure is read whatever the file's order: CASMO-2
    second in the file, CASMO-4 first and CASMO-2 present for the G = 4
    set."""
    s, parts, s4, parts4 = base2
    p = write_plane(tmp_path/'plane.npz', [(s4, parts4), (s, parts)])
    out4 = sg.with_plane_homogenization(s4, p)
    assert same(out4.D, parts4['D_plane']) and same(out4.transverse_leakage, parts4['Sigma_L'])
    q = write_plane(tmp_path/'q'/'plane.npz', [(s, parts), (s4, parts4)])
    assert same(sg.with_plane_homogenization(s4, q).D, parts4['D_plane'])
    assert same(sg.with_plane_homogenization(s, q).D, parts['D_plane'])


def test_h4_labels_and_provenance(base2, tmp_path):
    s, parts, s4, parts4 = base2
    p = write_plane(tmp_path/'plane.npz', [(s4, parts4), (s, parts)])
    out = sg.with_plane_homogenization(s, p)
    assert tuple(out.approximations) == sg.PLANE_APPROXIMATIONS
    assert out.labels()['approximations'] == list(sg.PLANE_APPROXIMATIONS)
    pl = sg._thaw(out.provenance)['plane']
    assert pl['plane_npz_sha256'] == _file_sha(p)
    assert pl['base_surrogate_sha256'] == s.sha256
    assert pl['structure'] == 'CASMO-2' and pl['k0'] == K0 and pl['k1'] == K0+s.n_regions-1
    mask = parts['unresolved']
    want = [np.flatnonzero(mask[:, g]).tolist() for g in range(s.groups)]
    assert pl['unresolved_regions'] == want == [[0, 2], [0, 4]]
    assert pl['unresolved_mesh_slices'] == [[K0+r for r in u] for u in want]
    assert pl['unresolved_counts'] == [2, 2]
    base = sg._thaw(s.provenance)
    prov = sg._thaw(out.provenance)
    assert {k: v for k, v in prov.items() if k != 'plane'} == base
    assert out.sha256 != s.sha256


def test_plane_approximations_are_the_cards():
    pa, a = sg.PLANE_APPROXIMATIONS, sg.APPROXIMATIONS
    assert len(pa) == 9 and isinstance(pa, tuple)
    assert pa[0] == CARD_ITEM_1 and pa[1] == CARD_ITEM_2 and pa[7] == CARD_ITEM_8
    for i in (2, 3, 4, 5, 6, 8):
        assert pa[i] == a[i], i
    assert sg.STAGNANT_ITEM in pa and sg.ZERO_FLUX_ITEM in pa


def test_h4_plane_set_kernel_is_written(base2, tmp_path):
    """A plane set's kernel carries items (6) and (7) and is written and
    read back (write_kernel's label rule)."""
    s, parts, s4, parts4 = base2
    out = sg.with_plane_homogenization(s, write_plane(tmp_path/'plane.npz', [(s, parts)]))
    st = sg.static_state(out, 2)
    k = sg.noise_kernel(out, st, sg.default_modes(out, windows(out)),
                        sg.default_detectors(out, windows(out)), OMEGAS)
    assert list(k.labels['approximations']) == list(sg.PLANE_APPROXIMATIONS)
    sg.write_kernel(k, tmp_path/'kernel')
    back = sg.read_kernel(tmp_path/'kernel')
    assert same(back.K, k.K)


def _other_set_sha(meta, s_other):
    meta['z_set_sha256']['CASMO-2'] = s_other.sha256


def _mask_shape_1G(arrays):
    """A (1, G) all-False mask (it broadcasts against (R, G)) with D_plane
    and D_plane_std the D_J arrays, consistent with it: only the shape
    check refuses the file."""
    arrays['CASMO-2__unresolved'] = np.zeros((1, 2), bool)
    arrays['CASMO-2__D_plane'] = arrays['CASMO-2__D_J']
    arrays['CASMO-2__D_plane_std'] = arrays['CASMO-2__D_J_std']


def _with_nan_std(arrays):
    arrays['CASMO-2__Sigma_L_std'] = np.full((R5, G2), np.nan)


def _bad(key, fn):
    def edit(arrays):
        arrays[f'CASMO-2__{key}'] = fn(np.array(arrays[f'CASMO-2__{key}']))
    return edit


def _neg_entry(a):
    a[1, 1] = -1e-9
    return a


PLANE_REFUSALS = {
    # (meta_edit, arr_edit, drop, write kwargs, match)
    'kind': (lambda m: m.update(kind='something else'), None, (), {}, 'plane-moment'),
    'no-metadata': (None, None, ('metadata',), {}, 'metadata'),
    'structure-missing': (lambda m: m.update(structures=['CASMO-4']), None, (), {},
                          'structure'),
    'group-edges': (lambda m: m['group_edges_ev_msrnoise'].update(
        {'CASMO-2': [2.0e+7, 0.5, 1.0e-5]}), None, (), {}, 'group edges'),
    'count': (None, None, (), dict(k1=K0+R5), 'kept range'),
    'domain': (None, None, (), dict(k0=K0+1), 'kept'),
    'z-edges': (None, None, (), dict(z_edges=Z_LO+2.0+np.concatenate(
        [[0.0], np.cumsum(WIDTHS)])), 'z_edges'),
    'member-missing': (None, None, ('CASMO-2__Sigma_L_std',), {}, 'Sigma_L_std'),
    'shape-broadcast': (None, _mask_shape_1G, (), {}, 'shape'),
    'shape-row': (None, _bad('Sigma_L', lambda a: a[:1]), (), {}, 'shape'),
    'mask-not-bool': (None, _bad('unresolved', lambda a: a.astype(float)), (), {}, 'bool'),
    'nan-std': (None, _with_nan_std, (), {}, 'NaN'),
    'sigma-L-negative': (None, _bad('Sigma_L', _neg_entry), (), {}, 'Sigma_L'),
    'D-plane-zero': (None, _bad('D_plane', lambda a: a*0.0), (), {}, 'D_plane'),
    'D-plane-int': (None, _bad('D_plane', lambda a: a.astype(np.int64)), (), {}, 'float'),
}


@pytest.mark.parametrize('case', list(PLANE_REFUSALS))
def test_h4_refusals(case, base2, tmp_path):
    s, parts, s4, parts4 = base2
    meta_edit, arr_edit, drop, kw, match = PLANE_REFUSALS[case]
    p = write_plane(tmp_path/'plane.npz', [(s4, parts4), (s, parts)], meta_edit=meta_edit,
                    arr_edit=arr_edit, drop=drop, **kw)
    with pytest.raises(ValueError, match=match):
        sg.with_plane_homogenization(s, p)


def test_h4_count_check_alone(tmp_path):
    """The kept range's slice count is refused on a set whose provenance
    has no kept_regions_of_mesh (so that check alone decides)."""
    s = syn(2, member=False, domain={})
    for k1 in (K0+R5, K0+R5-2):
        p = write_plane(tmp_path/f'{k1}'/'plane.npz', [(s, plane_parts(s))], k1=k1)
        with pytest.raises(ValueError, match='kept range'):
            sg.with_plane_homogenization(s, p)
    p = write_plane(tmp_path/'shift'/'plane.npz', [(s, plane_parts(s))], k0=K0+3)
    assert sg._thaw(sg.with_plane_homogenization(s, p).provenance)['plane']['k0'] == K0+3


def test_h4_z_edges_compared_bit_for_bit(base2, tmp_path):
    """z_edges_cm 1e-12 relative off the set's at one interior edge (within
    any allclose tolerance) is refused: the kept range is compared bit for
    bit."""
    s, parts, _, _ = base2
    z = np.array(s.z_edges_cm)
    z[2] *= 1.0+1e-12
    assert z[2] != s.z_edges_cm[2] and np.allclose(z, s.z_edges_cm, rtol=1e-11, atol=0)
    p = write_plane(tmp_path/'plane.npz', [(s, parts)], z_edges=z)
    with pytest.raises(ValueError, match='z_edges'):
        sg.with_plane_homogenization(s, p)


@pytest.mark.parametrize('which', ['k0', 'k1', 'both'])
def test_h4_float_kept_range_refused(base2, tmp_path, which):
    """A float k0 or k1 (equal in value to the set's integers, so the count
    and the kept_regions_of_mesh comparison alone would pass) is refused."""
    s, parts, _, _ = base2
    k1 = K0+s.n_regions-1

    def edit(meta):
        if which in ('k0', 'both'):
            meta['k0'] = float(K0)
        if which in ('k1', 'both'):
            meta['k1'] = float(k1)
    p = write_plane(tmp_path/'plane.npz', [(s, parts)], meta_edit=edit)
    meta = json.loads(str(np.load(p)['metadata'][()]))
    assert meta['k0'] == K0 and meta['k1'] == k1
    assert (type(meta['k0']) is float) == (which != 'k1')
    with pytest.raises(ValueError, match='kept range'):
        sg.with_plane_homogenization(s, p)


def test_h4_another_sets_file(base2, tmp_path):
    """A plane file made from another set (its D, D_std and arrays equal,
    only its flux, hence its sha256, differs) is refused."""
    s, parts, _, _ = base2
    other = syn(2, member=False, flux=np.array(s.flux)*1.01)
    assert other.sha256 != s.sha256 and same(other.D, s.D)
    p = write_plane(tmp_path/'plane.npz', [(other, plane_parts(other))])
    with pytest.raises(ValueError, match='another set'):
        sg.with_plane_homogenization(s, p)
    assert same(sg.with_plane_homogenization(other, p).D, plane_parts(other)['D_plane'])


def test_h4_D_plane_off_the_rule(base2, tmp_path):
    """D_plane (or D_plane_std) that is D_J at an unresolved slice, or not
    D_J at a resolved one, is refused."""
    s, parts, _, _ = base2
    mask = parts['unresolved']
    for key, alt in (('D_plane', parts['D_J']), ('D_plane_std', parts['D_J_std'])):
        bad = np.where(mask, alt, parts[key])
        p = write_plane(tmp_path/key/'plane.npz', [(s, dict(parts, **{key: bad}))])
        with pytest.raises(ValueError, match='OQ-43'):
            sg.with_plane_homogenization(s, p)
    bad = np.array(parts['D_plane'])
    bad[1, 0] *= 1.0+2**-40
    p = write_plane(tmp_path/'resolved'/'plane.npz', [(s, dict(parts, D_plane=bad))])
    with pytest.raises(ValueError, match='OQ-43'):
        sg.with_plane_homogenization(s, p)


def test_h4_other_set_sha256_in_meta(base2, tmp_path):
    s, parts, s4, parts4 = base2
    p = write_plane(tmp_path/'plane.npz', [(s, parts)],
                    meta_edit=lambda m: _other_set_sha(m, s4))
    with pytest.raises(ValueError, match='another set'):
        sg.with_plane_homogenization(s, p)


def test_h4_refuses_the_set(base2, tmp_path):
    s, parts, _, _ = base2
    p = write_plane(tmp_path/'plane.npz', [(s, parts)])
    with pytest.raises(ValueError, match='already carries'):
        sg.with_plane_homogenization(syn(2), p)
    with pytest.raises(ValueError, match="'z' layout"):
        sg.with_plane_homogenization(_xz(), p)
    with pytest.raises(ValueError):
        sg.with_plane_homogenization('not a set', p)
    with pytest.raises(ValueError, match='not a file'):
        sg.with_plane_homogenization(s, tmp_path/'absent.npz')
    junk = tmp_path/'junk'/'plane.npz'
    junk.parent.mkdir()
    junk.write_bytes(b'not an npz')
    with pytest.raises(ValueError, match='npz'):
        sg.with_plane_homogenization(s, junk)


# ================================================================ runs of record (00runs)
RUNS_ENV = 'MSRNOISE_WP2_P4A_RUNS'
P3_REL = Path('wp2_surrogate')/'2026-10-20'/'p3'
P4A_REL = Path('wp2_surrogate')/'2026-10-20'/'p4a'
P4B_REL = Path('wp2_surrogate')/'2026-10-22'/'p4b'
P4C1_REL = Path('wp2_surrogate')/'2026-10-23'/'p4c1-verifier'/'export'
RECORD_SETS = {'casmo-2': 'c483c2f8d2c8a6005f30821b448f78a8d2d62cbee02000fd02864968438ea7ee',
               'casmo-4': '93f7ec5e517877d4d8d9ac4266168be9e82882339e0afd7b6347b3e513906108',
               'casmo-8': '7c042dcd73868c3fd92a186f8bf7b36e9b560710e846f564f9a18e6e976abc0a'}
P4C1_PLANE_SHA256 = 'ad9395798ff7cd2dc76445730b3cafe204ae38ce80dfb9b619ef72e046587c32'
P4C1_Z2_SHA256 = 'cff162cd3f5b6179ef21a4e70a64597e866ec87b71d2e54ea2c15a32e8d402d1'
P4B_KERNELS = ('casmo-2_m2_forward', 'casmo-2_m4_forward', 'casmo-2_m8_adjoint',
               'casmo-2_m8_forward', 'casmo-4_m8_forward', 'casmo-8_m8_forward')
H5_PROBE = (0.18008, 0.20525)          # card H5 (planner probe, not of record)
RECORD_KERNEL_DIR = {'SkylakeX': 'native', 'Haswell': 'haswell'}
RECORD_THREADS = '6'                   # the P4a and P4b records' OpenBLAS threads


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _runs_root():
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT/'00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                cands.append((common if common.is_absolute() else ROOT/common).resolve().parent
                             / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_dir(c/P3_REL/'export_record'):
            return c
    return None


@pytest.fixture(scope='module')
def runs():
    root = _runs_root()
    if root is None:
        pytest.skip('the P3 run of record (00runs/wp2_surrogate/2026-10-20/p3/) is absent or '
                    'unreadable')
    return root


def _need(path: Path) -> Path:
    if not readable_file(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


def _record_set(runs, st):
    d = runs/P3_REL/'export_record'/f'surrogate_z_{st}'
    _need(d/'surrogate.npz')
    s = sg.read(d)
    assert s.sha256 == RECORD_SETS[st]
    return s


def _bitwise_leg():
    """The record directory of the running kernel when this run can claim
    bitwise equality with it (its kernel and thread count), else None."""
    name = synthesis._blas_kernel()[0]
    if os.environ.get('OPENBLAS_NUM_THREADS') != RECORD_THREADS:
        return None
    return RECORD_KERNEL_DIR.get(name)


def _close(a, b, where='$', rtol=1e-12):
    if isinstance(b, dict):
        for k in b:
            _close(a[k], b[k], f'{where}.{k}', rtol)
    elif isinstance(b, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f'{where}[{i}]', rtol)
    elif isinstance(b, float):
        assert a == pytest.approx(b, rel=rtol, abs=1e-300) or (np.isnan(a) and np.isnan(b)), \
            where
    else:
        assert a == b, where


CE_REFERENCE_SHA256 = '67d7f34e97c419da4794ae42c130edcf099b07a48e0c381c1432a68a68b912a0'
# keys of s4.json not compared: state_records (the lambda-mode records; their positivity rule
# text changed after the P4a record, at the base 8645cec already, not by P4c2)
S4_NOT_COMPARED = ('state_records',)


def _strip(rec: dict) -> dict:
    """The record or result without S4_NOT_COMPARED and the two keys P4c2
    adds (states[m].axial_current_fv, balance.removal_rule)."""
    rec = json.loads(json.dumps(rec))
    for k in S4_NOT_COMPARED:
        rec.pop(k, None)
    for st in rec['states'].values():
        st.pop('axial_current_fv', None)
    if rec.get('balance'):
        rec['balance'].pop('removal_rule', None)
    return rec


def test_record_h1_s4_reproduced(runs):
    """H1: static_comparison of the three P3 record sets (m = 2, 4, 8),
    given the CE production per kept slice of the P3 CE reference
    (ce_reference.npz z_fission_production_unit_total[k0:k1+1], k0 and k1
    the set's kept_regions_of_mesh), equals the P4a run of record's
    s4.json, bitwise on the record's own kernel at its thread count (else
    within 1e-12): every key (F_ce_unit_total, e_F and the CE production
    outside the kept slices included) but state_records and the two keys
    P4c2 adds."""
    leg = _bitwise_leg()
    s4 = json.loads(_need(runs/P4A_REL/(leg or 'native')/'s4.json').read_text())
    k_ce = s4['k_ce']
    ref = _need(runs/P3_REL/'export_record'/'ce_reference.npz')
    assert sha256(ref) == CE_REFERENCE_SHA256
    zf = np.load(ref)['z_fission_production_unit_total']
    for st in RECORD_SETS:
        s = _record_set(runs, st)
        k0, k1 = s.provenance['domain']['kept_regions_of_mesh']
        assert k1-k0+1 == s.n_regions
        c = sg.static_comparison(s, [sg.static_state(s, m) for m in (2, 4, 8)], k_ce,
                                 ce_fission_production=zf[k0:k1+1])
        c['ce_fission_outside_kept_unit_total'] = float(zf[:k0].sum()+zf[k1+1:].sum())
        got, rec = _strip(c), _strip(s4['structures'][st])
        assert 'e_F' in rec['states']['8'] and 'F_ce_unit_total' in rec
        assert set(got) == set(rec)
        if leg:
            same_tree(got, rec, st)
        else:
            _close(got, rec, st)


def test_record_h1_p4b_kernels_reproduced(runs):
    """H1: noise_kernel on the P3 record sets reproduces the P4b kernels of
    record (their modes, detectors, frequencies and route), bitwise on the
    record's own kernel at its thread count, else within 1e-12."""
    leg = _bitwise_leg()
    for name in P4B_KERNELS:
        d = runs/P4B_REL/(leg or 'native')/'kernels'/name
        _need(d/'kernel.npz')
        k = sg.read_kernel(d)
        st, m, route = name.split('_')
        s = _record_set(runs, st)
        mk = [sg.KernelMode(x['kind'], tuple(x['window_z_cm']), x['group'], x['name'])
              for x in k.modes]
        dk = [sg.KernelDetector(x['kind'], tuple(x['window_z_cm']), x['group'], x['name'])
              for x in k.detectors]
        K = sg.noise_kernel(s, sg.static_state(s, int(m[1:])), mk, dk, k.omega_rad_s,
                            route=route)
        if leg:
            assert same(K.K, k.K) and same(K.R0, k.R0), name
        else:
            assert np.abs(K.K-k.K).max() <= 1e-12*np.abs(k.K).max(), name


def _record_member(s):
    rng = np.random.default_rng(RNG_SEED)
    tl = rng.uniform(0.2, 1.0, s.sigma_a.shape)*s.sigma_a
    return dataclasses.replace(s, transverse_leakage=tl, transverse_leakage_std=0.05*tl)


@pytest.fixture(scope='module')
def record_h3(runs):
    s = _record_member(_record_set(runs, 'casmo-2'))
    return s, fold(s)


def test_record_h3_fold_equivalence(record_h3):
    """H3 on the P3 record CASMO-2 set with a synthetic Sigma_L: regions,
    cell_arrays, material_set / material_yaml, basis_state (a uniform-
    scatter copy), static_state, static_comparison and noise_kernel
    bitwise."""
    s, f = record_h3
    same_tree(s.regions(sg.STAGNANT_U), f.regions(sg.STAGNANT_U))
    cs, cf = s.cell_arrays(8, sg.STAGNANT_U), f.cell_arrays(8, sg.STAGNANT_U)
    cs.pop('transverse_leakage')
    same_tree(cs, cf)
    for r in range(s.n_regions):
        try:
            ms = s.material_set(r)
        except ValueError:
            with pytest.raises(ValueError):
                f.material_set(r)
            continue
        same_tree(ms, f.material_set(r))
        assert_yaml_diff(s.material_yaml(r).splitlines(), f.material_yaml(r).splitlines(),
                         s, f)
    ss = [sg.static_state(s, m) for m in (2, 4, 8)]
    sf = [sg.static_state(f, m) for m in (2, 4, 8)]
    for a, b in zip(ss, sf):
        same_tree(_state_tree(a), _state_tree(b))
    same_tree(_without_ids(sg.static_comparison(s, ss, K_CE)),
              _without_ids(sg.static_comparison(f, sf, K_CE)))
    us = dataclasses.replace(s, scatter=np.repeat(s.scatter[:1], s.n_regions, axis=0))
    uf = fold(us)
    st = ss[0]
    bs, bf = us.basis_state(st.mesh, st.phi0, 1.0), uf.basis_state(st.mesh, st.phi0, 1.0)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt'):
        assert same(getattr(bs, k), getattr(bf, k)), k
    w = [sg.slab_window(s), (float(s.z_edges_cm[10]), float(s.z_edges_cm[30]))]
    ks = sg.noise_kernel(s, ss[0], sg.default_modes(s, w), sg.default_detectors(s, w), OMEGAS)
    kf = sg.noise_kernel(f, sf[0], sg.default_modes(f, w), sg.default_detectors(f, w), OMEGAS)
    assert same(ks.K, kf.K) and same(ks.R0, kf.R0)


def test_record_h5_casmo2_m8(runs):
    """H5 on the record CASMO-2 set at m = 8: the transcription within
    1e-12 and the planner's probe values to their five digits."""
    s = _record_set(runs, 'casmo-2')
    sts = [sg.static_state(s, m) for m in (2, 4, 8)]
    c = sg.static_comparison(s, sts, 0.9944825753093116)
    acf = c['states']['8']['axial_current_fv']
    J, Jce, e, ratio = my_fv_currents(s, sts[2], 8)
    np.testing.assert_allclose(acf['e_J_fv'], e, rtol=1e-12)
    np.testing.assert_allclose(acf['J_fv'], J, rtol=1e-12, atol=1e-12*np.abs(J).max())
    for got, probe in zip(acf['e_J_fv'], H5_PROBE):
        assert abs(got-probe) <= 5e-6, (got, probe)


def test_record_p4c1_pilot_plane_file_refused(runs):
    """The P4c1 pilot's plane file (one replica: NaN replica standard
    errors) is refused for its own CASMO-2 set, and refused for the P3
    record set as another set's file."""
    d = runs/P4C1_REL
    p = _need(d/'plane'/'plane.npz')
    _need(d/'surrogate_z_casmo-2'/'surrogate.npz')
    assert sha256(p) == P4C1_PLANE_SHA256
    pilot = sg.read(d/'surrogate_z_casmo-2')
    assert pilot.sha256 == P4C1_Z2_SHA256
    with pytest.raises(ValueError, match='NaN'):
        sg.with_plane_homogenization(pilot, p)
    with pytest.raises(ValueError, match='another set'):
        sg.with_plane_homogenization(_record_set(runs, 'casmo-2'), p)
