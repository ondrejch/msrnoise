"""TASK-20261015-01 P9c1: ``tools/surrogate_tfm.py counterfactual``, the
beta_eff- and Lambda-matched CASMO-2 surrogate kernels against the P9 TFM
whole-core pair, as fixed by the card's "Addendum 2026-11-30: P9c"
(definitions, V-c0 to V-c5, C-0a, C-i, C-ii, the exit codes, mutants MC1 to
MC15) and the owner's acceptance of OQ-82 to OQ-89 (2026-11-30).

Written from the card and the committed tool; the implementer's drivers,
evidence and transcript were not read (only its mutant list). The references
are this module's own:

* the adjoint reduction re-derived with ``numpy.einsum`` on cells built here
  from the set's regions (never ``cell_arrays``): N, beta_eff by family in the
  operator form (precursor adjoint) and the chi_delayed cross-form, Lambda by
  group, the production-weighted beta;
* the targets, IFP parameters, scale factors f and g, the point-kinetics form
  (1 + s Lambda)/D, the whole-core and core-diagonal ratios and phases, and
  the table located on the grid by value, all computed here;
* two synthetic 2-group sets on a 12-region slab (D != 1, k_FV about 1.75):
  world A with chi_delayed = chi_prompt (as CASMO-2; a beta scale leaves the
  statics unchanged to roundoff) and world B with chi_delayed != chi_prompt
  (cross-form visible; a beta scale moves k, so V-c3 and V-c4 fail);
* a synthetic P9 record (sub-record manifests, ``tfm_layers`` with five
  replicas' operator parameters, ``case.yaml`` pinning five stand-in exports,
  the P9 CASMO-2 kernel and ``compare.npz`` per leg) with the tool's pins
  patched to it, and stand-in export datasets for ``pk_parameters_ifp``;
* a TFM reference whose whole-core pair is DESIGNED from this module's own
  (ii) kernel, ref = theta_ii exp(-(g + i p)), so r_ii = exp(g) is known: g
  is small to 316.2 rad/s and 0.08 above (a C-ii range ending at 1e3 fails),
  and a second world sets g = 2e-2 at 316.2 rad/s alone (a range ending at
  100 passes there).

Default suite (no ``00runs/`` input; about 25 s on owl): every item above, the
V-c0 refusals (exit 2, nothing written), validity failures (exit 1, the
record and kernels written, no readings, no npz) by injection (V-c1, V-c4),
by the world-B set (V-c3, V-c4) and by a changed native record (V-c5), C-0a by
a one-ulp change of each P9 compare array (theta own, theta absolute, ref), the
Haswell leg's own record refused as ``--native``, C-ii failing on the native leg (exit
1 with every reading) and not judged on the Haswell leg (exit 0), and
``surrogate`` (the default path) bitwise unchanged after a counterfactual run
in the same process.

Opt-in (``MSRNOISE_WP2_P9C_RECORD=1``; owl only: bitwise against owl records;
six BLAS threads as ``make test``): on the P9 record of the main checkout
(``$MSRNOISE_WP2_P9_RUNS``, else ``00runs/`` of this tree, of the main checkout
of its git common dir, or of ``~/git/noisedt-sim``; opted in, a record not
found FAILS), V-c0 to V-c4 and C-0a on the native leg, V-c5 on the Haswell leg
(a child process with ``OPENBLAS_CORETYPE=Haswell``), this module's own
reduction, targets and scale factors on CASMO-2, and C-0b: ``surrogate`` per
leg bitwise against P9 (kernels, ``surrogate.npz``; ``surrogate.json`` but
``seconds``), ``compare`` per leg (``compare.npz`` bitwise; ``compare.json``
but ``surrogate`` and ``validity.V0.surrogate_manifest``), and ``case``
(the document generated for the p9/case location byte-equal to P9's
case.yaml; the CLI into a fresh directory compared line by line with the
relative input paths resolved, all a directory elsewhere allows; the bytes of
a file written at the record path stay with P9c2's default-check).

Kill map: at the end of this module.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from msrnoise import surrogate as sg
from msrnoise.tfm import validate as TV
from msrnoise.tfm.frequency import REPORTING_OMEGA
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'surrogate_tfm.py'
RECORD = os.environ.get('MSRNOISE_WP2_P9C_RECORD') == '1'
record_only = pytest.mark.skipif(not RECORD, reason='opt-in: MSRNOISE_WP2_P9C_RECORD=1 (owl)')

_spec = importlib.util.spec_from_file_location('surrogate_tfm_cf_under_test', TOOL)
T = importlib.util.module_from_spec(_spec)
sys.modules['surrogate_tfm_cf_under_test'] = T
_spec.loader.exec_module(T)

OM = np.asarray(REPORTING_OMEGA, dtype=float)
F = OM.size
LAYER_WINDOWS = [(-40.0 + 6.0*i, -34.0 + 6.0*i) for i in range(10)]
SLAB = 10
CORE = [3, 4, 5, 6, 7, 8, 9]
NAMES = ('base', 'beta', 'beta_lambda')
ME = {'delta_rho_pcm': 1234.5, 'reading': 'synthetic stated model error (P9c tests)'}
TOL = 1.3e-2
TABLE_X = (-2.0, -1.0, 0.0, 0.5, 1.0, 1.4, 1.5, 2.0, 2.5, 3.0, 3.4, 4.0)


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ======================================================================== the card's constants
def test_constants_are_the_cards():
    assert T.CF_N_TOL == 1e-12 and T.CF_FORM_RTOL == 1e-8 and T.CF_TARGET_RTOL == 1e-10
    assert T.CF_STATIC_I_K_RTOL == 1e-10 and T.CF_STATIC_I_P_RTOL == 1e-9
    assert T.CF_STATIC_II_RTOL == 1e-14
    assert T.CF_LEG_RTOL == 1e-9 and T.CF_LEG_PHASE_ABS == 1e-9
    assert T.CF_TOL == TOL
    assert T.CF_RANGE_I == (1e-2, 1.0) and T.CF_N_I == 21
    assert T.CF_RANGE_II[0] == 1e-2 and T.CF_RANGE_II[1] == pytest.approx(316.2, rel=2e-4)
    assert T.CF_RANGE_II[1] == 10**2.5 and T.CF_N_II == 46
    assert T.CF_OMEGA_RTOL == 1e-12
    assert tuple(T.TABLE_EXPONENTS) == TABLE_X
    assert T.PK_FORM == ('production_scaling', 'production')
    assert T.N_REPLICAS == 5 and T.CF_NAMES == NAMES
    assert T.CF_REPORTED_SETS == ('casmo-4', 'casmo-8', 'p4b_record_casmo-2')
    assert T.P9_RECORD == '00runs/wp2_surrogate/2026-11-12/p9'


def test_p9_pins_are_the_addendum_fact_1():
    assert T.P9_MANIFEST_SHA256 == \
        '1f73f3dde96ee187354ff325d56a50d193648324f9666a5d208cba0b6f5c17c4'
    assert T.P9_TFM_MANIFEST_SHA256 == \
        'bdfb97947224e9203bcb874ba5ad558638a1d48b2ae9b1dbd70ef7bd355169b2'
    assert T.P9_TFM_NPZ_SHA256 == \
        'f33a88d227f41e8285d9a5b765da9e61e5cf50132d6c156e48895ad381e5b60a'
    assert T.P9_CASE_YAML_SHA256 == \
        '72403bfb27c70f73de2d550de954716dcc919e07341d539ba59d9ddc2c26663e'
    assert T.P9_CASMO2_KERNEL_SHA256 == {
        'native': '18021b88d6890da56b94ecbd9ed6131e5e5c04a70df80bbddf878671fe300469',
        'haswell': '450525903fddf758f14d89ef0946732a76fc5bf687c4456fae74b113f10d80ed'}
    assert T.P9_COMPARE_NPZ_SHA256 == {
        'native': '09877efcbbac7d201ee7a3053bde3c3526dff0bf2a7ff4e0e1973900b0f00818',
        'haswell': '10c23cd63e0b4d48bbef5f48649e9bd2beff4740d17a236f247b7f287264ae6d'}


def test_grid_counts_on_the_reporting_grid_by_value():
    """[0.01, 1] holds k 0-20 and [0.01, 316.2] k 0-45 (fact 7), found by value."""
    assert F == 61
    assert np.array_equal(np.flatnonzero(T.range_mask(OM, *T.CF_RANGE_I)), np.arange(21))
    assert np.array_equal(np.flatnonzero(T.range_mask(OM, *T.CF_RANGE_II)), np.arange(46))
    want = [int(round((x + 2.0)*10)) for x in TABLE_X]
    assert want == [0, 10, 20, 25, 30, 34, 35, 40, 45, 50, 54, 60]
    assert T.locate(OM, [10.0**x for x in TABLE_X]) == want


# ======================================================================== locate, range, criterion
def test_locate_is_by_value_never_by_position():
    rng = np.random.default_rng(5)
    perm = rng.permutation(F)
    w = OM[perm]
    got = T.locate(w, [10.0**x for x in TABLE_X])
    assert [float(w[i]) for i in got] == [float(OM[int(round((x + 2)*10))]) for x in TABLE_X]
    # within 1e-12 relative found, beyond refused; absent and repeated refused
    assert T.locate(np.array([0.5, 1.0*(1 + 5e-13), 2.0]), [1.0]) == [1]
    with pytest.raises(T.Refusal):
        T.locate(np.array([0.5, 1.0*(1 + 5e-12), 2.0]), [1.0])
    with pytest.raises(T.Refusal):
        T.locate(np.array([1.0, 1.0, 2.0]), [1.0])


def test_range_mask_edges_inclusive_by_value():
    w = np.array([1e-2*(1 - 5e-13), 1e-2*(1 - 5e-12), 0.5, 1.0*(1 + 5e-13), 1.0*(1 + 5e-12)])
    assert T.range_mask(w, 1e-2, 1.0).tolist() == [True, False, True, True, False]
    # an unsorted grid: the mask follows the values
    w2 = np.array([316.2277660168379, 3.0, 1e3, 1e-2, 100.0])
    assert T.range_mask(w2, *T.CF_RANGE_II).tolist() == [True, True, False, True, True]


def _crit_grid():
    return OM[:21]


def test_criterion_at_the_cards_tolerance():
    r = np.ones(21)
    r[7] = 1 + 1.29e-2
    r[13] = 1 - 1.29e-2
    c = T.criterion(r, _crit_grid(), T.CF_RANGE_I, 21, 'C-i')
    assert c['passed'] is True and c['n_points'] == 21
    assert c['max_abs_dev'] == float(np.abs(r - 1).max())
    r[20] = 1 - 1.31e-2                                    # the last point, 1 rad/s
    c = T.criterion(r, _crit_grid(), T.CF_RANGE_I, 21, 'C-i')
    assert c['passed'] is False and c['omega_at_max'] == float(OM[20])
    r[20] = 1.0
    r[0] = 1 + 1.31e-2                                     # the first point, 0.01 rad/s
    assert T.criterion(r, _crit_grid(), T.CF_RANGE_I, 21, 'C-i')['passed'] is False


def test_criterion_edge_is_inclusive_with_a_representable_tolerance(monkeypatch):
    """|r - 1| = 1.3e-2 is not reachable in doubles for r in [0.5, 2] (r - 1 is exact
    there, on a 2^-53 grid that 1.3e-2 is not on), so '<=' is checked at a tolerance
    that is: 2^-7, with r = 1 + 2^-7 and 1 - 2^-7 exactly."""
    monkeypatch.setattr(T, 'CF_TOL', 2.0**-7)
    r = np.ones(21)
    r[3] = 1 + 2.0**-7
    r[9] = 1 - 2.0**-7
    assert float(np.abs(r - 1).max()) == 2.0**-7
    assert T.criterion(r, _crit_grid(), T.CF_RANGE_I, 21, 'C-i')['passed'] is True
    r[3] = np.nextafter(1 + 2.0**-7, 2.0)
    assert T.criterion(r, _crit_grid(), T.CF_RANGE_I, 21, 'C-i')['passed'] is False


def test_criterion_judges_only_the_range_and_refuses_a_count_mismatch():
    r = np.ones(F)
    r[46:] = 1.5                                           # above 316.2 rad/s: not judged
    c = T.criterion(r, OM, T.CF_RANGE_II, 46, 'C-ii')
    assert c['passed'] is True and c['n_points'] == 46
    assert np.array_equal(c['omega'], OM[:46])
    r[45] = 1.02                                           # 316.2 rad/s itself: judged
    assert T.criterion(r, OM, T.CF_RANGE_II, 46, 'C-ii')['passed'] is False
    with pytest.raises(T.Refusal):
        T.criterion(np.ones(F), OM, T.CF_RANGE_II, 45, 'C-ii')
    with pytest.raises(T.Refusal):
        T.criterion(np.ones(F - 1), OM[1:], T.CF_RANGE_I, 21, 'C-i')


def test_ratio_phase_sign_and_modulus():
    ref = np.array([1 + 2j, -3 + 0.5j, 0.2 - 4j])
    g, p = np.array([0.01, -0.2, 0.3]), np.array([0.05, -0.4, 1.1])
    th = ref*np.exp(g + 1j*p)
    r, phi = T.ratio_phase(th, ref)
    assert np.allclose(r, np.exp(g), rtol=1e-14, atol=0)
    assert np.allclose(phi, p, rtol=0, atol=1e-14)


# ======================================================================== point kinetics
def my_pk(beta_f, lam, Lam, omega):
    """(1 + s Lambda)/D, D = s Lambda + sum_f beta_f s/(lambda_f + s), s = i omega (OQ-84)."""
    out = np.empty(len(omega), dtype=complex)
    for k, w in enumerate(omega):
        s = 1j*float(w)
        D = s*Lam
        for b, l in zip(beta_f, lam):
            D += b*s/(l + s)
        out[k] = (1 + s*Lam)/D
    return out


def test_pk_of_is_the_production_scaling_form():
    b, lam, L = np.array([4.1e-3, 2.9e-3]), np.array([0.0791, 1.31]), 3.7e-5
    got = T.pk_of(b, lam, L, OM, 'test')
    want = my_pk(b, lam, L, OM)
    assert np.allclose(got, want, rtol=1e-13, atol=0)
    # the finding's 1 + 1/D differs visibly at every grid omega (relative > 1e-4)
    alt = np.array([1 + 1/(1j*w*L + sum(bb*1j*w/(ll + 1j*w) for bb, ll in zip(b, lam)))
                    for w in OM])
    assert np.all(np.abs(alt - want)/np.abs(want) > 1e-4)


# ======================================================================== synthetic sets
N_REG, M = 12, 8
CHI_P = [0.975, 0.025]
PROFILE = np.array([0.55, 0.8, 1.0, 1.2, 1.3, 1.3, 1.2, 1.05, 0.9, 0.6])


def _prov(tag) -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck' + tag),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp' + tag)], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


def make_set(chi_delayed=(CHI_P, CHI_P), scale=1.0, tag='A') -> sg.SurrogateSet:
    """Reflector [-60, -40] | ten fuel layers of 6 cm | reflector [20, 62]; G = 2, C = 2,
    D != 1, beta per fissioning group differing by group."""
    w = np.array([20.0] + [6.0]*10 + [42.0])
    fuel = np.array([0] + [1]*10 + [0], bool)
    D = np.tile([1.37, 0.41], (N_REG, 1))
    D[~fuel] = [1.12, 0.26]
    D[:, 0] *= np.linspace(0.96, 1.04, N_REG)
    v = np.tile([1.7e+7, 2.9e+5], (N_REG, 1))
    v[:, 1] *= np.linspace(1.05, 0.95, N_REG)              # 1/v not uniform: Lambda by cell
    sa = np.tile([2.5e-3, 6.1e-2], (N_REG, 1))
    sa[~fuel] = [4.2e-4, 1.8e-2]
    ns = np.zeros((N_REG, 2))
    ns[1:11, 0] = 3.3e-3*PROFILE*scale
    ns[1:11, 1] = 1.04e-1*PROFILE*scale
    sc = np.zeros((N_REG, 2, 2))
    sc[:, 1, 0] = 1.85e-2
    sc[~fuel, 1, 0] = 4.4e-2
    sc[:, 0, 1] = 2.2e-5
    arrays = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns,
        chi_prompt=np.tile(CHI_P, (N_REG, 1)), scatter=sc, flux=np.ones((N_REG, 2)),
        fission_production=ns.sum(axis=1),
        beta=np.array([[3.9e-3, 8.7e-3], [6.2e-3, 2.1e-3]]),
        chi_delayed=np.array(chi_delayed, dtype=float),
        lambda_=np.array([0.08, 1.2]),
        beta_region=np.zeros((N_REG, 2, 2)), lambda_region=np.zeros((N_REG, 2)),
        chi_fallback=~fuel, group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=-60.0 + np.concatenate([[0.0], np.cumsum(w)]))
    return sg.SurrogateSet(group_structure='CASMO-2', layout='z', provenance=_prov(tag),
                           **arrays)


CHI_B = ([0.80, 0.20], [0.92, 0.08])


def my_cells(s, st):
    """Per-cell region index and widths from the set's own edges (m cells a region)."""
    widths = np.diff(np.asarray(s.z_edges_cm, dtype=float))
    reg = np.repeat(np.arange(len(widths)), M)
    dx = np.repeat(widths/M, M)
    assert np.allclose(dx, np.asarray(st.mesh.cell_widths), rtol=1e-14, atol=0)
    return reg, dx


def my_reduction(s, st) -> dict:
    """The addendum's reduction, by einsum on cells built here."""
    reg, dx = my_cells(s, st)
    ns = np.asarray(s.nu_sigma_f, dtype=float)[reg].T/float(st.k)            # (G, n)
    assert np.allclose(ns, st.nu_sigma_f_critical(), rtol=1e-14, atol=0)
    inv_v = 1.0/np.asarray(s.v, dtype=float)[reg].T                          # (G, n)
    chi = np.asarray(s.chi_prompt, dtype=float)[reg].T                       # (G, n)
    beta = np.asarray(s.beta, dtype=float)                                   # (C, G)
    chd = np.asarray(s.chi_delayed, dtype=float)                             # (C, G)
    phi, psi, psic = (np.asarray(x, dtype=float) for x in (st.phi0, st.psi0, st.psi0_C))
    prompt_births = np.einsum('h,hn,hn->n', 1.0 - beta.sum(axis=0), ns, phi)
    P = np.einsum('gn,gn,n,n->', psi, chi, prompt_births, dx)
    Dl = np.einsum('in,ih,hn,hn,n->i', psic, beta, ns, phi, dx)
    N = P + Dl.sum()
    chi_form = np.einsum('gn,ig,ih,hn,hn,n->i', psi, chd, beta, ns, phi, dx)
    lam_g = np.einsum('gn,gn,gn,n->g', psi, phi, inv_v, dx)
    prod_g = np.einsum('hn,hn,n->h', ns, phi, dx)
    return dict(P=P, Dl=Dl, N=N, beff=Dl/N, beff_chi=chi_form/N, Lam=lam_g.sum()/N,
                share=lam_g/lam_g.sum(), beta_pw=beta@prod_g/prod_g.sum(),
                form=float(np.abs(Dl - chi_form).max()/np.abs(Dl).max()))


def _close(a, b, rtol):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.all(np.abs(a - b) <= rtol*np.abs(b).max()), (a, b)


def _check_reduction(got, mine, rtol=1e-12):
    assert got['N'] == pytest.approx(mine['N'], rel=rtol, abs=0)
    _close(got['beta_eff_by_family'], mine['beff'], rtol)
    _close(got['beta_eff_chi_by_family'], mine['beff_chi'], rtol)
    assert got['Lambda_s'] == pytest.approx(mine['Lam'], rel=rtol, abs=0)
    _close(got['Lambda_share_by_group'], mine['share'], rtol)
    _close(got['beta_production_weighted_by_family'], mine['beta_pw'], rtol)
    assert got['beta_eff'] == pytest.approx(float(mine['beff'].sum()), rel=rtol, abs=0)


@pytest.fixture(scope='module')
def sets_ab():
    a = make_set()
    b = make_set(CHI_B, tag='B')
    return SimpleNamespace(a=a, b=b, sta=sg.static_state(a, M), stb=sg.static_state(b, M))


def test_reduction_world_a_against_the_independent_one(sets_ab):
    s, st = sets_ab.a, sets_ab.sta
    got = T.reduction(s, st)
    mine = my_reduction(s, st)
    _check_reduction(got, mine)
    assert abs(got['N'] - 1.0) <= 1e-13                    # a state of record: N = 1 computed
    assert got['form_rel'] <= 1e-9                         # chi_d = chi_p: the forms agree
    assert np.array_equal(got['chi_delayed'], np.asarray(s.chi_delayed))
    assert np.array_equal(got['lambda_per_s'], np.asarray(s.lambda_))
    assert np.array_equal(got['chi_prompt_distinct_columns'], np.array([CHI_P]))
    assert got['set_sha256'] == s.sha256 and got['k_fv'] == float(st.k)


def test_reduction_is_importance_weighted_not_flux_weighted(sets_ab):
    """Preconditions that make MC2/MC3 visible: the flux, a unit weight or the flux
    in place of psi0 and psi0_C move beta_eff and Lambda by far more than the 1e-12 of the
    comparisons (chi_d = chi_p here, so beta_eff moves least: about 5e-4 relative)."""
    s, st = sets_ab.a, sets_ab.sta
    got = T.reduction(s, st)
    reg, dx = my_cells(s, st)
    ns = np.asarray(st.nu_sigma_f_critical())
    phi = np.asarray(st.phi0)
    beta = np.asarray(s.beta)
    for wf, wc in ((phi, np.tile(phi.sum(axis=0), (2, 1))),
                   (np.ones_like(phi), np.ones((2, phi.shape[1])))):
        dl = np.einsum('in,ih,hn,hn,n->i', wc, beta, ns, phi, dx)
        assert np.all(np.abs(dl/got['N'] - got['beta_eff_by_family'])
                      > 1e-5*got['beta_eff_by_family'])     # 1e7 x the 1e-12 comparisons
        lam = np.einsum('gn,gn,gn,n->', wf, phi, 1/np.asarray(s.v)[reg].T, dx)/got['N']
        assert abs(lam - got['Lambda_s']) > 1e-5*got['Lambda_s']


def test_reduction_world_b_cross_form_uses_chi_delayed(sets_ab):
    s, st = sets_ab.b, sets_ab.stb
    got = T.reduction(s, st)
    mine = my_reduction(s, st)
    _check_reduction(got, mine)
    assert got['form_rel'] <= 1e-8                          # V-c2 holds on world B
    assert got['form_rel'] == pytest.approx(mine['form'], rel=1e-3)
    # chi_prompt in place of chi_delayed: the cross-form moves by > 1e-3 relative
    reg, dx = my_cells(s, st)
    ns = np.asarray(st.nu_sigma_f_critical())
    wrong = np.einsum('gn,g,ih,hn,hn,n->i', np.asarray(st.psi0), np.array(CHI_P),
                      np.asarray(s.beta), ns, np.asarray(st.phi0), dx)/got['N']
    assert np.all(np.abs(wrong - got['beta_eff_chi_by_family'])
                  > 1e-3*got['beta_eff_chi_by_family'])     # 3 % and 1 %
    assert np.array_equal(got['chi_delayed'], np.array(CHI_B))


def test_reduction_divides_by_the_computed_n(sets_ab):
    """A state with N != 1 (psi0 and psi0_C scaled apart): N = a P + b D, every
    quantity divided by it."""
    s, st = sets_ab.b, sets_ab.stb
    a, b = 2.5, 0.4
    st2 = dataclasses.replace(st, psi0=np.asarray(st.psi0)*a, psi0_C=np.asarray(st.psi0_C)*b)
    got = T.reduction(s, st2)
    mine = my_reduction(s, st2)
    base = my_reduction(s, st)
    assert mine['N'] == pytest.approx(a*base['P'] + b*base['Dl'].sum(), rel=1e-13)
    assert abs(got['N'] - 1.0) > 1.0
    _check_reduction(got, mine)
    assert got['N_minus_1'] == got['N'] - 1.0
    # and the numerator alone would be off by N
    assert np.all(np.abs(got['beta_eff_by_family']*got['N'] - got['beta_eff_by_family'])
                  > 0.5*got['beta_eff_by_family'])


def test_reduction_refuses_a_state_of_another_mesh(sets_ab):
    with pytest.raises(T.Refusal):
        T.reduction(sets_ab.a, sg.static_state(sets_ab.a, 4))


def test_beta_scale_moves_the_statics_only_with_chi_delayed_unequal(sets_ab):
    """OQ-86's premise, on the synthetic sets: a family scale leaves world A's statics
    within V-c4 and moves world B's k by orders of magnitude more."""
    f = np.array([1.12, 1.07])
    for s, st, inside in ((sets_ab.a, sets_ab.sta, True), (sets_ab.b, sets_ab.stb, False)):
        st2 = sg.static_state(dataclasses.replace(s, beta=np.asarray(s.beta)*f[:, None]), M)
        k_rel = abs(st2.k - st.k)/st.k
        assert (k_rel <= 1e-11) is inside and (k_rel >= 1e-6) is (not inside)


# ======================================================================== the synthetic P9 record
def my_kernel(s, omega, st=None):
    st = sg.static_state(s, M) if st is None else st
    wins = list(LAYER_WINDOWS) + [sg.slab_window(s)]
    return st, sg.noise_kernel(s, st, sg.default_modes(s, wins), sg.default_detectors(s, wins),
                               omega, 'forward', model_error=ME)


def my_direct(s, st) -> np.ndarray:
    reg, dx = my_cells(s, st)
    dens = (np.asarray(s.nu_sigma_f)[reg].T/st.k*np.asarray(st.phi0)).sum(axis=0)*dx
    lay = [dens[reg == i + 1].sum() for i in range(10)]
    D = np.zeros((11, 11))
    for i in range(10):
        D[i, i] = D[i, SLAB] = D[SLAB, i] = lay[i]
    D[SLAB, SLAB] = dens.sum()
    return D


def my_theta(K, R0, D) -> dict:
    blk = np.asarray(K)[:, 11:22, 22:33]
    ab = blk + D[None]
    return dict(absolute=ab, own=ab/np.asarray(R0)[11:22][None, :, None])


def _ids(rng):
    dets = list(T.DET_OWN) + list(T.DET_ABS) + ['births']
    modes = list(T.MODE_IDS) + ['src']
    return [dets[i] for i in rng.permutation(len(dets))], [modes[i] for i in
                                                          rng.permutation(len(modes))]


def _own_index(dets, modes):
    di = [dets.index(T.DET_OWN[1 + d] if d < 10 else T.DET_OWN[0]) for d in range(11)]
    mi = [modes.index(T.MODE_IDS[1 + j] if j < 10 else T.MODE_IDS[0]) for j in range(11)]
    return di, mi


def g_design(variant='pass'):
    k = np.arange(F)
    g = 3e-3*np.cos(0.7*k)
    g[46:] = 0.08                                          # above 316.2: reported only
    if variant == 'cii_fail':
        g[45] = 2e-2                                       # 316.2 rad/s itself
    return g


P_DESIGN = 0.02*np.sin(0.3*np.arange(F))


def build_z(th_base, th_ii, variant, seed=11):
    """The TFM layer run's npz: own block designed against theta_ii (whole core and
    the 7 core diagonals) and theta_base (the rest); absolute block, replicas and
    other ids random; replica 0 is not the mean."""
    rng = np.random.default_rng(seed)
    dets, modes = _ids(rng)
    Dn, Mn = len(dets), len(modes)
    mean = rng.normal(size=(F, Dn, Mn)) + 1j*rng.normal(size=(F, Dn, Mn))
    hw = rng.uniform(0.1, 1.0, size=(F, Dn, Mn))
    se = rng.uniform(0.1, 1.0, size=(F, Dn, Mn))
    ref = th_base['own']*np.exp(-(0.05 + 0.02j))
    g = g_design(variant)
    ref[:, SLAB, SLAB] = th_ii['own'][:, SLAB, SLAB]*np.exp(-(g + 1j*P_DESIGN))
    for c, d in enumerate(CORE):
        ref[:, d, d] = th_ii['own'][:, d, d]*np.exp(-(0.004*(c - 3) + 0.01j*c))
    di, mi = _own_index(dets, modes)
    for d in range(11):
        for j in range(11):
            mean[:, di[d], mi[j]] = ref[:, d, j]
            hw[:, di[d], mi[j]] = 0.013*np.abs(ref[:, d, j])*(1 + 0.1*np.cos(np.arange(F)))
    K = mean[None]*(1 + 0.03*(rng.normal(size=(5, F, Dn, Mn))
                              + 1j*rng.normal(size=(5, F, Dn, Mn))))
    z = dict(omega=OM.copy(), K=K, detector_ids=np.array(dets), mode_ids=np.array(modes),
             stats_K_mean=mean, stats_band_half_width=hw, stats_K_se=se,
             replica_labels=np.array([f'syn:seed{r + 1}' for r in range(5)]))
    return z, ref


def my_block(z, key):
    dets = [str(x) for x in z['detector_ids']]
    modes = [str(x) for x in z['mode_ids']]
    di, mi = _own_index(dets, modes)
    a = np.asarray(z[key])
    return a[:, di][:, :, mi]


LABELS = [f'tfm_b_p3_eigen_v1:seed{r + 1}:eig_seed{r + 1}/export' for r in range(5)]


def replica_params(red_base):
    """Operator beta by family (target mean about [1.11, 1.07] x the base beta_eff),
    Lambda_c (about 1/2.3 of the base Lambda), the exports' decay constants (not the
    set's) and the IFP tallies, with replica 0 off the mean in every quantity."""
    d1 = [0.04, -0.03, 0.02, -0.05, 0.03]
    d2 = [-0.02, 0.05, -0.04, 0.01, 0.02]
    bt = np.asarray(red_base['beta_eff_by_family'])*np.array([1.11, 1.07])
    beta = [[bt[0]*(1 + d1[r]), bt[1]*(1 + d2[r])] for r in range(5)]
    Lc = [red_base['Lambda_s']/2.3*(1 + 0.6*d2[r]) for r in range(5)]
    lam = [[0.0795*(1 + 0.5*d1[r]), 1.27*(1 + 0.5*d2[r])] for r in range(5)]
    ifp = []
    for r in range(5):
        dn = 1.0e+4*(1 + 0.01*r)
        k = 1.0 + 0.002*r
        bI = 0.95*float(bt.sum())*(1 + 0.5*d1[r])
        fam = [bI*dn*0.74*(1 + 0.02*r), bI*dn*0.26*(1 - 0.03*r)]
        LI = 1.2*float(np.mean(Lc))*(1 + 0.5*d2[r])
        ifp.append(dict(ifp_time_num=LI*dn, ifp_beta_num=bI*dn, ifp_denom=dn,
                        ifp_beta_num_by_family=np.array(fam), k_combined=k))
    return beta, Lc, lam, ifp


class FakeDS:
    """A stand-in TFM-B export: the keys pk_parameters_ifp and the tool read."""

    def __init__(self, label, arrays, sha):
        self.label = label
        self._a = arrays
        self.files = {'npz': {'sha256': sha, 'path': 'synthetic'}}

    def has(self, name, mesh=None):
        return name in self._a

    def load(self, name, mesh=None, stat=None):
        return self._a[name]

    def load_key(self, key, source='npz'):
        return self._a[key]


@dataclasses.dataclass
class Rec:
    root: Path              # repository root stand-in (sets/, rec/)
    p9: Path
    pins: dict
    sets: dict
    datasets: dict          # resolved export path -> FakeDS


def write_p9(root: Path, p9name: str, sets: dict, k9, rk, st_base, z, params,
             lam_break=False) -> Rec:
    """A P9 record under root/p9name; sets: name -> set (casmo-2 the primary)."""
    p9 = root/p9name
    s = sets['casmo-2']
    # sets and the record kernel (P4c4 stand-in), written once per root
    if not (root/'sets').exists():
        for name, ss in sets.items():
            ss.write(root/'sets'/name)
        for leg in T.LEGS:
            sg.write_kernel(rk, root/'rec'/leg/'casmo-2')
    rk_sha = sg.read_kernel(root/'rec'/'native'/'casmo-2').sha256
    set_pins = {name: (f'sets/{name}', ss.sha256, f'rec/{{leg}}/{name}',
                       {'native': rk_sha if name == 'casmo-2' else _hx('x'),
                        'haswell': rk_sha if name == 'casmo-2' else _hx('x')})
                for name, ss in sets.items()}
    p9.mkdir(parents=True)
    (p9/'manifest.json').write_text(json.dumps({'artifacts_sha256': {}, 'kind': 'synthetic'}))
    # tfm_layers
    tl = p9/'tfm_layers'
    tl.mkdir()
    np.savez(tl/'tfm_kernel.npz', **z)
    beta, Lc, lam, ifp = params
    per = [dict(replica=LABELS[r], parameters=dict(operator=dict(
        beta_by_family=beta[r], Lambda_c_s=Lc[r], definition='synthetic')))
        for r in (3, 0, 4, 1, 2)]                         # listed out of order
    (tl/'manifest.json').write_text(json.dumps(dict(
        artifacts_sha256={'tfm_kernel.npz': _sha(tl/'tfm_kernel.npz')},
        operators={'primary': {'per_replica': per}})))
    # case and exports
    reps, dsets = [], {}
    for r in range(5):
        e = root/'exports'/p9name/f'e{r + 1}'
        e.mkdir(parents=True)
        np.savez(e/'tfm_b_matrices.npz', tag=np.array([r, 7]))
        sha = _sha(e/'tfm_b_matrices.npz')
        reps.append(dict(id=f'seed{r + 1}', path=str(e.resolve()), sha256=sha))   # copies keep it
        arr = dict(ifp[r])
        arr['decay_constant_per_s'] = np.array(lam[r])
        arr['decay_constant'] = np.array(lam[r])*(1 + 1e-9 if lam_break and r == 2 else 1.0)
        dsets[str(e.resolve())] = FakeDS(LABELS[r], arr, sha)
    (p9/'case').mkdir()
    (p9/'case'/'case.yaml').write_text(yaml.safe_dump({'source': {'replicas': reps}}))
    (p9/'case'/'manifest.json').write_text(json.dumps(
        {'artifacts_sha256': {'case.yaml': _sha(p9/'case'/'case.yaml')}}))
    # surrogate (the P9 CASMO-2 kernel per leg) and compare per leg
    thp = T.map_surrogate(k9.K, k9.R0, T.direct_term(st_base, float(s.z_edges_cm[0]),
                                                     T.windows(s)))
    ref = my_block(z, 'stats_K_mean')
    cmp_sha, k9_sha = {}, {}
    for leg in T.LEGS:
        sd = p9/'surrogate'/leg
        man = sg.write_kernel(k9, sd/'kernels'/'casmo-2')
        k9_sha[leg] = man['kernel_sha256']
        (sd/'surrogate.json').write_text(json.dumps(
            {'leg': leg, 'sets': {'casmo-2': {'kernel_sha256': man['kernel_sha256']}}}))
        (sd/'manifest.json').write_text(json.dumps(
            {'artifacts_sha256': {'surrogate.json': _sha(sd/'surrogate.json')}}))
        cd = p9/'compare'/leg
        cd.mkdir(parents=True)
        np.savez(cd/'compare.npz', **{'casmo-2__theta_own': thp['own'],
                                      'casmo-2__theta_absolute': thp['absolute'],
                                      'tfm_mean_own': ref})
        cmp_sha[leg] = _sha(cd/'compare.npz')
        (cd/'manifest.json').write_text(json.dumps(
            {'artifacts_sha256': {'compare.npz': cmp_sha[leg]}}))
    pins = dict(SETS=set_pins, P9_MANIFEST_SHA256=_sha(p9/'manifest.json'),
                P9_TFM_MANIFEST_SHA256=_sha(tl/'manifest.json'),
                P9_TFM_NPZ_SHA256=_sha(tl/'tfm_kernel.npz'),
                P9_CASE_YAML_SHA256=_sha(p9/'case'/'case.yaml'),
                P9_CASMO2_KERNEL_SHA256=k9_sha, P9_COMPARE_NPZ_SHA256=cmp_sha)
    return Rec(root=root, p9=p9, pins=pins, sets=sets, datasets=dsets)


def apply(mp, rec: Rec, capture=None):
    for k, v in rec.pins.items():
        mp.setattr(T, k, v)
    reg = rec.datasets

    def fake_open(path, *, pin=None, **kw):
        ds = reg[str(Path(path).resolve())]
        if pin != ds.files['npz']['sha256']:
            raise TV.TFMDataError('synthetic: pin differs')
        return ds
    mp.setattr(TV, 'open_artifact', fake_open)
    mp.delenv('OPENBLAS_CORETYPE', raising=False)
    if capture is not None:
        orig = sg.static_state

        def cap(s, m, *a, **k):
            st = orig(s, m, *a, **k)
            capture.append((s, st))
            return st
        mp.setattr(sg, 'static_state', cap)


def run_cf(rec: Rec, out: Path, leg='native', native=None, extra=()):
    argv = ['counterfactual', '--output-dir', str(out), '--leg', leg,
            '--p9-record', str(rec.p9), '--root', str(rec.root)]
    if native is not None:
        argv += ['--native', str(native)]
    return T.main(argv + list(extra))


def my_targets(params):
    beta, Lc, lam, ifp = params
    bT = np.array([math.fsum(b[i] for b in beta)/5 for i in range(2)])
    LT = math.fsum(Lc)/5
    lT = np.array([math.fsum(x[i] for x in lam)/5 for i in range(2)])
    bf, LI = [], []
    for d in ifp:
        b = d['ifp_beta_num']/d['ifp_denom']
        fam = np.asarray(d['ifp_beta_num_by_family'])
        bf.append(b*fam/fam.sum())
        LI.append(d['k_combined']*(d['ifp_time_num']/(d['ifp_denom']*d['k_combined'])))
    bf = np.array(bf)
    return SimpleNamespace(beta_T=bT, Lambda_T=LT, lambda_T=lT, ifp_beta=bf.mean(axis=0),
                           ifp_beta_se=bf.std(axis=0, ddof=1)/math.sqrt(5),
                           ifp_Lambda=float(np.mean(LI)),
                           ifp_Lambda_se=float(np.std(LI, ddof=1)/math.sqrt(5)))


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    """World A: the primary set, its P9 record (pass design and the C-ii-fail design),
    the tool's native run (with the static states it built, captured), and this
    module's own (i) and (ii) sets and kernels."""
    root = tmp_path_factory.mktemp('cfworld')
    s = make_set()
    sets = {'casmo-2': s, 'casmo-4': make_set(CHI_B, tag='B'),
            'casmo-8': make_set(([0.9, 0.1], [0.97, 0.03]), scale=1.03, tag='C'),
            'p4b_record_casmo-2': make_set(scale=0.98, tag='D')}
    st, k9 = my_kernel(s, OM)
    _, rk = my_kernel(s, OM[[0, 10, 20, 30, 40, 50]], st)
    red0 = my_reduction(s, st)
    params = replica_params(dict(beta_eff_by_family=red0['beff'], Lambda_s=red0['Lam']))
    tg = my_targets(params)
    # this module's counterfactuals (for the design of the reference)
    f = tg.beta_T/red0['beff']
    s_i = dataclasses.replace(s, beta=np.asarray(s.beta)*f[:, None])
    st_i = sg.static_state(s_i, M)
    g = my_reduction(s_i, st_i)['Lam']/tg.Lambda_T
    s_ii = dataclasses.replace(s_i, v=np.asarray(s.v)*g)
    st_ii, k_ii = my_kernel(s_ii, OM)
    th_base = my_theta(k9.K, k9.R0, my_direct(s, st))
    th_ii = my_theta(k_ii.K, k_ii.R0, my_direct(s_ii, st_ii))
    z, ref = build_z(th_base, th_ii, 'pass')
    rec = write_p9(root, 'p9', sets, k9, rk, st, z, params)
    z2, ref2 = build_z(th_base, th_ii, 'cii_fail')
    rec2 = write_p9(root, 'p9_cii', sets, k9, rk, st, z2, params)
    mp = pytest.MonkeyPatch()
    cap = []
    apply(mp, rec, capture=cap)
    out = root/'out_native'
    code = run_cf(rec, out)
    mp.undo()
    return SimpleNamespace(root=root, s=s, st=st, k9=k9, rk=rk, sets=sets, params=params,
                           tg=tg, z=z, ref=ref, rec=rec, rec2=rec2, out=out, code=code,
                           cap=cap, f_mine=f, g_mine=g, th_base=th_base, th_ii=th_ii,
                           red0=red0)


def _load(out: Path):
    rec = json.loads((out/'counterfactual.json').read_text())
    man = json.loads((out/'manifest.json').read_text())
    npz = None
    if (out/'counterfactual.npz').is_file():
        with np.load(out/'counterfactual.npz') as zf:
            npz = {k: np.array(zf[k]) for k in zf.files}
    return rec, man, npz


def test_world_preconditions(world):
    """The design is what the tests below rely on: R0 of a core layer is far from 1
    (R0 of the slab is 1 by the state normalization, so own and absolute agree there to
    roundoff; world S below separates them), replica 0 differs from the mean, the IFP
    and export constants differ from the operator targets and the set, and f, g are far
    from 1."""
    r0 = np.asarray(world.k9.R0)
    assert abs(r0[11 + SLAB] - 1.0) < 1e-13
    assert np.all(np.abs(r0[11:21] - 1.0) > 0.5)
    tg = world.tg
    assert np.all(np.abs(np.asarray(world.params[0][0]) - tg.beta_T) > 1e-3*tg.beta_T)
    assert np.all(np.abs(tg.ifp_beta - tg.beta_T) > 1e-3*tg.beta_T)
    assert abs(tg.ifp_Lambda/tg.Lambda_T - 1) > 0.1
    assert np.all(np.abs(tg.lambda_T/np.asarray(world.s.lambda_) - 1) > 1e-3)
    assert np.all(np.abs(world.f_mine - 1) > 0.05) and world.g_mine > 1.5
    dets = [str(x) for x in world.z['detector_ids']]
    modes = [str(x) for x in world.z['mode_ids']]
    di, mi = _own_index(dets, modes)
    k0 = np.asarray(world.z['K'])[0][:, di[SLAB], mi[SLAB]]
    assert np.abs(k0/world.ref[:, SLAB, SLAB] - 1).min() > 1e-3


# ---- the native leg of world A ------------------------------------------------------------
def test_native_run_exit_and_files(world):
    assert world.code == 0
    rec, man, npz = _load(world.out)
    assert rec['valid'] is True and rec['passed'] is True and rec['leg'] == 'native'
    assert man['subcommand'] == 'counterfactual' and man['card'] == T.CARD_P9C
    assert man['verdict'] == {'passed': True, 'exit_code': 0}
    files = sorted(str(p.relative_to(world.out)) for p in world.out.rglob('*')
                   if p.is_file() and p.name != 'manifest.json')
    assert sorted(man['artifacts_sha256']) == files
    assert 'counterfactual.npz' in files and 'counterfactual.json' in files
    for n in NAMES:
        assert (world.out/'kernels'/n/'manifest.json').is_file()
    for k, v in rec['validity'].items():
        assert v['passed'] is True, k
    assert set(rec['validity']) == {'V-c0', 'V-c1', 'V-c2', 'V-c3', 'V-c4', 'C-0a'}


def _tool_states(world):
    cap = world.cap
    assert len(cap) >= 3
    return {n: cap[i] for i, n in enumerate(NAMES)}


def test_native_reductions_targets_and_scales(world):
    rec, _, _ = _load(world.out)
    ts = _tool_states(world)
    assert ts['base'][0] is not None and ts['base'][0].sha256 == world.s.sha256
    mine = {n: my_reduction(*ts[n]) for n in NAMES}
    for n in NAMES:
        _check_reduction(rec['reductions'][n], mine[n])
        assert rec['reductions'][n]['N'] == pytest.approx(1.0, abs=1e-13)
    for name in T.CF_REPORTED_SETS:
        s = world.sets[name]
        _check_reduction(rec['reported_sets'][name], my_reduction(s, sg.static_state(s, M)))
    tg = world.tg
    t = rec['targets']
    _close(t['beta_T_by_family'], tg.beta_T, 1e-15)
    assert t['Lambda_T_s'] == pytest.approx(tg.Lambda_T, rel=1e-15)
    _close(t['lambda_T_per_s'], tg.lambda_T, 1e-15)
    i = rec['ifp']
    _close(i['beta_f_mean'], tg.ifp_beta, 1e-14)
    _close(i['beta_f_se'], tg.ifp_beta_se, 1e-10)
    assert i['Lambda_c_s_mean'] == pytest.approx(tg.ifp_Lambda, rel=1e-14)
    assert i['Lambda_c_s_se'] == pytest.approx(tg.ifp_Lambda_se, rel=1e-10)
    # f from the base reduction and the 5-replica mean; g from (i)'s Lambda over Lambda_T
    f = tg.beta_T/mine['base']['beff']
    _close(rec['scale']['f_by_family'], f, 1e-13)
    g = mine['beta']['Lam']/tg.Lambda_T
    assert rec['scale']['g'] == pytest.approx(g, rel=1e-13)
    # V-c3 met: beta_eff of (i), (ii) is the target, Lambda of (ii) is Lambda_T
    for n in ('beta', 'beta_lambda'):
        _close(mine[n]['beff'], tg.beta_T, 1e-11)
    assert mine['beta_lambda']['Lam'] == pytest.approx(tg.Lambda_T, rel=1e-11)
    assert mine['beta']['Lam'] == pytest.approx(mine['base']['Lam'], rel=1e-11)


def _fields(s):
    return {f.name: getattr(s, f.name) for f in dataclasses.fields(s)}


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def test_native_counterfactual_sets_change_beta_then_v_only(world):
    """(i) scales each family's beta in every fissioning group by f_i, (ii) scales every
    v by g; nothing else (nu_sigma_f, chi, lambda, D, ...) moves."""
    rec, _, _ = _load(world.out)
    ts = _tool_states(world)
    base, s_i, s_ii = ts['base'][0], ts['beta'][0], ts['beta_lambda'][0]
    mine_base = my_reduction(*ts['base'])
    f = world.tg.beta_T/mine_base['beff']
    _close(np.asarray(s_i.beta), np.asarray(world.s.beta)*f[:, None], 1e-13)
    g = my_reduction(*ts['beta'])['Lam']/world.tg.Lambda_T
    _close(np.asarray(s_ii.v), np.asarray(world.s.v)*g, 1e-13)
    assert np.array_equal(np.asarray(s_ii.beta), np.asarray(s_i.beta))
    fb, fi, fii = _fields(base), _fields(s_i), _fields(s_ii)
    for k in fb:
        if k != 'beta':
            assert _same(fi[k], fb[k]), k
        if k not in ('beta', 'v'):
            assert _same(fii[k], fb[k]), k
    for k, x in _fields(world.s).items():                  # the loaded set is the pinned one
        if isinstance(x, np.ndarray):
            assert np.array_equal(np.asarray(fb[k]), x), k
    for n, (ss, st) in ts.items():
        assert rec['sets'][n]['set_sha256'] == ss.sha256
        assert rec['sets'][n]['k_fv'] == float(st.k)


def test_native_v_c_values_are_the_states(world):
    rec, _, _ = _load(world.out)
    ts = _tool_states(world)
    v = rec['validity']
    for n in NAMES:
        mine = my_reduction(*ts[n])
        assert v['V-c1']['per'][n]['abs_N_minus_1'] == pytest.approx(abs(mine['N'] - 1),
                                                                    abs=1e-15)
        assert v['V-c2']['per'][n]['form_rel'] <= 1e-9
    (sb, stb), (si, sti), (sii, stii) = ts['base'], ts['beta'], ts['beta_lambda']
    d_i, d_ii = v['V-c4']['beta_vs_base'], v['V-c4']['beta_lambda_vs_beta']
    assert d_ii == {'k_rel': 0.0, 'phi0_rel': 0.0, 'psi0_rel': 0.0, 'psi0_C_rel': 0.0,
                    'C0_rel': 0.0}                       # v never enters the steady block
    assert d_i['k_rel'] == abs(float(sti.k) - float(stb.k))/abs(float(stb.k))
    assert d_i['k_rel'] <= 1e-11 and d_i['phi0_rel'] <= 1e-9 and d_i['psi0_rel'] <= 1e-9


def test_native_c0a_base_kernel_is_the_p9_kernel(world):
    rec, _, npz = _load(world.out)
    c = rec['validity']['C-0a']
    for k in ('K_bitwise', 'R0_bitwise', 'omega_bitwise', 'kernel_sha256_equal',
              'theta_own_bitwise', 'theta_absolute_bitwise', 'ref_bitwise'):
        assert c[k] is True, k
    kb = sg.read_kernel(world.out/'kernels'/'base')
    assert kb.sha256 == world.k9.sha256 == c['p9_kernel_sha256']
    assert np.array_equal(kb.K, world.k9.K)
    assert rec['sets']['base']['kernel_sha256'] == world.k9.sha256


def test_native_kernels_of_the_counterfactual_sets(world):
    """kernels/{beta,beta_lambda} are the forward m = 8 kernels of the sets (i), (ii)
    with the record kernel's model_error, on the TFM run's omega."""
    ts = _tool_states(world)
    for n in ('beta', 'beta_lambda'):
        k = sg.read_kernel(world.out/'kernels'/n)
        s, st = ts[n]
        _, mine = my_kernel(s, OM, st)
        assert np.allclose(k.K, mine.K, rtol=0, atol=1e-12*np.abs(mine.K).max())
        assert np.array_equal(k.omega_rad_s, OM) and k.route == 'forward'
        assert k.labels['surrogate_sha256'] == s.sha256
        assert dict(k.labels['model_error']) == ME


def test_native_arrays_theta_ref_ratio_phase(world):
    rec, _, a = _load(world.out)
    ts = _tool_states(world)
    ref = my_block(world.z, 'stats_K_mean')
    assert np.array_equal(a['ref_own'], ref)
    assert np.array_equal(a['h_own'], my_block(world.z, 'stats_band_half_width'))
    assert np.array_equal(a['omega'], OM)
    assert np.array_equal(a['core_layers'], np.array(CORE))
    for n in NAMES:
        k = sg.read_kernel(world.out/'kernels'/n)
        s, st = ts[n]
        th = my_theta(k.K, k.R0, my_direct(s, st))
        for norm in ('own', 'absolute'):
            x = a[f'theta_{norm}_{n}']
            assert np.allclose(x, th[norm], rtol=0, atol=1e-13*np.abs(th[norm]).max())
        th_own = a[f'theta_own_{n}']
        assert np.array_equal(a[f'r_{n}'],
                              np.abs(th_own[:, SLAB, SLAB])/np.abs(ref[:, SLAB, SLAB]))
        assert np.array_equal(a[f'phi_{n}'], np.angle(th_own[:, SLAB, SLAB]/ref[:, SLAB, SLAB]))
        rc = np.stack([np.abs(th_own[:, d, d])/np.abs(ref[:, d, d]) for d in CORE], axis=1)
        pc = np.stack([np.angle(th_own[:, d, d]/ref[:, d, d]) for d in CORE], axis=1)
        assert np.allclose(a[f'r_core_{n}'], rc, rtol=1e-15, atol=0)
        assert np.allclose(a[f'phi_core_{n}'], pc, rtol=0, atol=1e-15)
    # the absolute normalization differs from own on the core pairs by R0 (MC11)
    th = a['theta_absolute_beta_lambda']
    alt = np.stack([np.abs(th[:, d, d])/np.abs(ref[:, d, d]) for d in CORE], axis=1)
    assert np.abs(alt/a['r_core_beta_lambda'] - 1).min() > 0.5
    # the design: r_ii = exp(g), phi_ii = p on the whole core (this module's (ii) kernel)
    assert np.allclose(a['r_beta_lambda'], np.exp(g_design()), rtol=1e-9, atol=0)
    assert np.allclose(a['phi_beta_lambda'], P_DESIGN, rtol=0, atol=1e-9)


def test_native_acceptance_c_i_and_c_ii(world):
    rec, _, a = _load(world.out)
    ci, cii = rec['acceptance']['C-i'], rec['acceptance']['C-ii']
    for c, key, n in ((ci, 'r_beta', 21), (cii, 'r_beta_lambda', 46)):
        dev = np.abs(a[key][:n] - 1)
        assert c['n_points'] == n and c['judged'] is True
        assert np.array_equal(np.asarray(c['omega']), OM[:n])
        assert np.array_equal(np.asarray(c['r']), a[key][:n])
        assert c['max_abs_dev'] == float(dev.max())
        assert c['omega_at_max'] == float(OM[int(np.argmax(dev))])
        assert c['passed'] is True and float(dev.max()) < TOL/2
    # above 316.2 rad/s: designed 0.08 off, reported only
    ab = rec['above_316']
    assert np.array_equal(np.asarray(ab['omega']), OM[46:])
    assert np.array_equal(np.asarray(ab['r_beta_lambda']), a['r_beta_lambda'][46:])
    assert np.all(np.abs(a['r_beta_lambda'][46:] - 1) > 5e-2)
    assert np.array_equal(np.asarray(ab['self_err_tfm']), a['self_err_tfm'][46:])


def test_native_point_kinetics(world):
    rec, _, a = _load(world.out)
    tg = world.tg
    red = {n: rec['reductions'][n] for n in NAMES}
    lam_s = np.asarray(world.s.lambda_)
    want = {n: my_pk(red[n]['beta_eff_by_family'], lam_s, red[n]['Lambda_s'], OM)
            for n in NAMES}
    want['tfm'] = my_pk(tg.beta_T, tg.lambda_T, tg.Lambda_T, OM)
    want['ifp'] = my_pk(tg.ifp_beta, tg.lambda_T, tg.ifp_Lambda, OM)
    want['beta_ifp'] = my_pk(tg.ifp_beta, lam_s, red['base']['Lambda_s'], OM)
    want['beta_lambda_ifp'] = my_pk(tg.ifp_beta, lam_s, tg.ifp_Lambda, OM)
    assert {k[3:] for k in a if k.startswith('pk_') and not k.startswith('pk_ratio')} \
        == set(want)
    for n, w in want.items():
        assert np.allclose(a[f'pk_{n}'], w, rtol=1e-12, atol=0), n
    slab = lambda x: x[:, SLAB, SLAB]                      # noqa: E731
    for n in NAMES:
        se = np.abs(slab(a[f'theta_own_{n}']))/np.abs(want[n]) - 1
        assert np.allclose(a[f'self_err_{n}'], se, rtol=0, atol=1e-12)
    assert np.allclose(a['self_err_tfm'], np.abs(slab(a['ref_own']))/np.abs(want['tfm']) - 1,
                       rtol=0, atol=1e-12)
    assert np.allclose(a['self_err_tfm_vs_ifp'],
                       np.abs(slab(a['ref_own']))/np.abs(want['ifp']) - 1, rtol=0, atol=1e-12)
    for n in want:
        if n != 'tfm':
            assert np.allclose(a[f'pk_ratio_{n}_over_tfm'],
                               np.abs(want[n])/np.abs(want['tfm']), rtol=1e-12, atol=0)
    for n in ('beta_ifp', 'beta_lambda_ifp'):
        assert np.allclose(a[f'pk_ratio_{n}_over_ifp'],
                           np.abs(want[n])/np.abs(want['ifp']), rtol=1e-12, atol=0)
    pp = rec['readings']['pk_parameters']
    _close(pp['tfm']['lambda_per_s'], tg.lambda_T, 1e-15)
    assert pp['tfm']['Lambda_s'] == pytest.approx(tg.Lambda_T, rel=1e-15)
    assert '(1 + s Lambda)/D' in rec['readings']['pk_form']


def test_native_table_located_by_value(world):
    rec, _, a = _load(world.out)
    tab = rec['table']
    assert [r['log10_omega'] for r in tab] == list(TABLE_X)
    for row, x in zip(tab, TABLE_X):
        i = int(np.flatnonzero(np.abs(OM - 10.0**x) <= 1e-12*10.0**x)[0])
        assert row['omega'] == float(OM[i])
        ref = a['ref_own'][i, SLAB, SLAB]
        assert row['h_rel'] == pytest.approx(a['h_own'][i, SLAB, SLAB]/abs(ref), rel=1e-15)
        rb = a['r_base'][i]
        for n in NAMES:
            assert row[f'r_{n}'] == float(a[f'r_{n}'][i])
            assert row[f'phi_{n}'] == float(a[f'phi_{n}'][i])
            assert row[f'r_core_{n}'] == {f'{d}/{d}': float(a[f'r_core_{n}'][i, j])
                                          for j, d in enumerate(CORE)}
        for n in ('beta', 'beta_lambda'):
            assert row[f'fraction_removed_{n}'] == pytest.approx(
                (rb - a[f'r_{n}'][i])/(rb - 1), rel=1e-12)
        assert row['pk_self_error']['tfm'] == float(a['self_err_tfm'][i])
        assert row['pk_ratio_over_tfm']['ifp'] == float(a['pk_ratio_ifp_over_tfm'][i])


# ---- the default path ----------------------------------------------------------------------
def test_surrogate_default_path_is_unchanged_after_a_counterfactual_run(world, tmp_path,
                                                                       monkeypatch):
    """C-0b in the small (MC1): in the same process after the native counterfactual run,
    `surrogate` writes the unmodified set's kernel bit for bit, sha256 included."""
    assert world.code == 0                                 # the counterfactual ran first
    apply(monkeypatch, world.rec)
    monkeypatch.setattr(T, 'SETS', {'casmo-2': world.rec.pins['SETS']['casmo-2']})
    run = tmp_path/'run'
    run.mkdir()
    np.savez(run/'tfm_kernel.npz', omega=OM)
    out = tmp_path/'surr'
    code = T.main(['surrogate', '--output-dir', str(out), '--tfm-run', str(run), '--leg',
                   'native', '--root', str(world.root)])
    assert code in (0, 1)                                 # V1 is not the point here
    k = sg.read_kernel(out/'kernels'/'casmo-2')
    assert np.array_equal(k.K, world.k9.K) and np.array_equal(k.R0, world.k9.R0)
    assert k.sha256 == world.k9.sha256
    srec = json.loads((out/'surrogate.json').read_text())
    assert srec['sets']['casmo-2']['kernel_sha256'] == world.k9.sha256
    assert srec['sets']['casmo-2']['k_fv'] == float(world.st.k)


def test_counterfactual_subcommand_leaves_the_other_parsers_alone():
    p = T.parser()
    sub = [a for a in p._actions if a.__class__.__name__ == '_SubParsersAction'][0]
    # retargeted at P9d1 (TASK-20261015-01, addendum 2026-12-01): `attribution` joined the
    # subcommands; the intent (counterfactual adds no option to the default three) is kept
    assert set(sub.choices) == {'case', 'surrogate', 'compare', 'counterfactual', 'attribution'}
    for name in ('case', 'surrogate', 'compare'):
        opts = {o for a in sub.choices[name]._actions for o in a.option_strings}
        assert not opts & {'--native', '--p9-record'}, name
    cf = {o for a in sub.choices['counterfactual']._actions for o in a.option_strings}
    assert {'--output-dir', '--leg', '--p9-record', '--native', '--root'} <= cf


# ---- the Haswell leg (V-c5) and the judged leg --------------------------------------------
def _native_copy(world, dst: Path, key: str, factor: float, add: float = 0.0) -> Path:
    shutil.copytree(world.out, dst)
    with np.load(dst/'counterfactual.npz') as zf:
        arr = {k: np.array(zf[k]) for k in zf.files}
    arr[key] = arr[key]*factor + add
    (dst/'counterfactual.npz').unlink()
    np.savez(dst/'counterfactual.npz', **arr)
    man = json.loads((dst/'manifest.json').read_text())
    man['artifacts_sha256']['counterfactual.npz'] = _sha(dst/'counterfactual.npz')
    (dst/'manifest.json').write_text(json.dumps(man))
    return dst


def test_haswell_leg_v_c5_within_and_beyond_the_tolerance(world, tmp_path, monkeypatch):
    apply(monkeypatch, world.rec)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')       # check_leg only (in process)
    near = _native_copy(world, tmp_path/'nat_near', 'r_beta', 1 + 1e-11)
    out = tmp_path/'has'
    assert run_cf(world.rec, out, leg='haswell', native=near) == 0
    rec, man, npz = _load(out)
    v5 = rec['validity']['V-c5']
    assert v5['passed'] is True and rec['native'] is not None
    assert v5['per']['beta']['r_rel_max'] == pytest.approx(1e-11, rel=1e-3)
    assert v5['per']['base']['r_rel_max'] == 0.0 and v5['per']['base']['phi_abs_max_rad'] == 0.0
    assert rec['acceptance']['C-i']['judged'] is False and npz is not None
    far = _native_copy(world, tmp_path/'nat_far', 'r_beta_lambda', 1 + 1e-7)
    out2 = tmp_path/'has2'
    assert run_cf(world.rec, out2, leg='haswell', native=far) == 1
    rec2, man2, npz2 = _load(out2)
    v5 = rec2['validity']['V-c5']
    assert v5['passed'] is False and v5['per']['beta_lambda']['passed'] is False
    assert v5['per']['base']['passed'] is True and v5['per']['beta']['passed'] is True
    assert v5['per']['beta_lambda']['r_rel_max'] == pytest.approx(1e-7, rel=1e-6)
    assert rec2['readings'] is None and npz2 is None and rec2['valid'] is False
    assert man2['verdict'] == {'passed': False, 'exit_code': 1}
    # the phase alone: 1e-7 rad on the base pair (100 x the 1e-9 rad tolerance)
    ph = _native_copy(world, tmp_path/'nat_phase', 'phi_base', 1.0, add=1e-7)
    out3 = tmp_path/'has3'
    assert run_cf(world.rec, out3, leg='haswell', native=ph) == 1
    v5 = _load(out3)[0]['validity']['V-c5']
    assert v5['per']['base']['passed'] is False and v5['per']['base']['r_rel_max'] == 0.0
    assert v5['per']['base']['phi_abs_max_rad'] == pytest.approx(1e-7, rel=1e-6)


def test_c_ii_failure_on_native_exit_one_with_readings_and_haswell_not_judged(
        world, tmp_path, monkeypatch):
    """g = 2e-2 at 316.2 rad/s alone: C-ii fails on the native leg (exit 1, every reading
    written, C-i passes); the Haswell leg reports it, not judged (exit 0)."""
    apply(monkeypatch, world.rec2)
    out = tmp_path/'nat'
    assert run_cf(world.rec2, out) == 1
    rec, man, a = _load(out)
    assert rec['valid'] is True and rec['passed'] is False and a is not None
    cii = rec['acceptance']['C-ii']
    assert cii['passed'] is False and cii['omega_at_max'] == float(OM[45])
    assert cii['max_abs_dev'] == pytest.approx(math.expm1(2e-2), rel=1e-8)
    dev = np.abs(a['r_beta_lambda'][:45] - 1)
    assert dev.max() < TOL/2                               # every other point passes
    assert rec['acceptance']['C-i']['passed'] is True
    assert man['verdict'] == {'passed': False, 'exit_code': 1}
    assert rec['table'] and rec['readings'] is not None
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    out2 = tmp_path/'has'
    assert run_cf(world.rec2, out2, leg='haswell', native=out) == 0
    rec2, man2, _ = _load(out2)
    assert rec2['acceptance']['C-ii']['passed'] is False
    assert rec2['acceptance']['C-ii']['judged'] is False and rec2['passed'] is True
    assert rec2['validity']['V-c5']['passed'] is True


# ---- validity failures by injection --------------------------------------------------------
def _assert_stopped(out: Path, failed: set):
    rec, man, npz = _load(out)
    assert rec['valid'] is False and rec['readings'] is None and rec['passed'] is False
    assert npz is None and 'acceptance' not in rec and 'table' not in rec
    assert {k for k, v in rec['validity'].items() if not v['passed']} == failed
    assert man['verdict'] == {'passed': False, 'exit_code': 1}
    for n in NAMES:
        assert (out/'kernels'/n/'kernel.npz').is_file()
    return rec


def test_v_c4_sees_counterfactual_sets_that_move_the_statics(world, tmp_path, monkeypatch):
    """An injected change of D with each replace (as a beta scale that adds births or a
    v scale that changes the steady block would): (i) against base and (ii) against (i)
    are measured on the states themselves, not on one state against itself."""
    cap = []
    apply(monkeypatch, world.rec, capture=cap)

    def inj(obj, **kw):
        out = dataclasses.replace(obj, **kw)
        return dataclasses.replace(out, D=np.asarray(out.D)*(1 + 1e-6))
    monkeypatch.setattr(T, 'dataclasses', SimpleNamespace(replace=inj))
    out = tmp_path/'o'
    assert run_cf(world.rec, out) == 1
    rec = _assert_stopped(out, {'V-c3', 'V-c4'})
    st = {n: cap[i][1] for i, n in enumerate(NAMES)}
    d_i = rec['validity']['V-c4']['beta_vs_base']
    d_ii = rec['validity']['V-c4']['beta_lambda_vs_beta']
    for d, x, y in ((d_i, st['beta'], st['base']), (d_ii, st['beta_lambda'], st['beta'])):
        k_rel = abs(float(x.k) - float(y.k))/abs(float(y.k))
        assert k_rel > 1e-8
        assert d['k_rel'] == pytest.approx(k_rel, rel=1e-12)
        ph = np.abs(np.asarray(x.phi0) - np.asarray(y.phi0)).max()/np.abs(y.phi0).max()
        assert d['phi0_rel'] == pytest.approx(ph, rel=1e-12)


def test_v_c1_stops_on_a_state_with_n_not_one(world, tmp_path, monkeypatch):
    apply(monkeypatch, world.rec)
    orig = sg.static_state

    def scaled(s, m, *a, **k):
        st = orig(s, m, *a, **k)
        return dataclasses.replace(st, psi0=np.asarray(st.psi0)*(1 + 1e-9),
                                   psi0_C=np.asarray(st.psi0_C)*(1 + 1e-9))
    monkeypatch.setattr(sg, 'static_state', scaled)
    out = tmp_path/'o'
    assert run_cf(world.rec, out) == 1
    rec = _assert_stopped(out, {'V-c1'})
    for n in NAMES:
        p = rec['validity']['V-c1']['per'][n]
        assert p['passed'] is False and p['abs_N_minus_1'] == pytest.approx(1e-9, rel=1e-4)


@pytest.mark.parametrize('key,flag', [('casmo-2__theta_own', 'theta_own_bitwise'),
                                      ('casmo-2__theta_absolute', 'theta_absolute_bitwise'),
                                      ('tfm_mean_own', 'ref_bitwise')])
def test_c0a_stops_on_a_one_ulp_change_of_the_p9_compare_array(world, tmp_path, monkeypatch,
                                                              key, flag):
    """One ulp in one entry of each array C-0a compares: C-0a alone fails, on that item
    alone (exit 1, record and kernels written, no readings)."""
    rec0 = world.rec
    p9 = tmp_path/'p9'
    shutil.copytree(rec0.p9, p9)
    cnpz = p9/'compare'/'native'/'compare.npz'
    with np.load(cnpz) as zf:
        arr = {k: np.array(zf[k]) for k in zf.files}
    x = arr[key]
    x[17, 4, 6] = complex(np.nextafter(x[17, 4, 6].real, np.inf), x[17, 4, 6].imag)
    cnpz.unlink()
    np.savez(cnpz, **arr)
    (cnpz.parent/'manifest.json').write_text(json.dumps(
        {'artifacts_sha256': {'compare.npz': _sha(cnpz)}}))
    rec = dataclasses.replace(rec0, p9=p9, pins=dict(
        rec0.pins, P9_COMPARE_NPZ_SHA256=dict(rec0.pins['P9_COMPARE_NPZ_SHA256'],
                                              native=_sha(cnpz))))
    apply(monkeypatch, rec)
    out = tmp_path/'o'
    assert run_cf(rec, out) == 1
    r = _assert_stopped(out, {'C-0a'})
    c = r['validity']['C-0a']
    flags = ('K_bitwise', 'R0_bitwise', 'omega_bitwise', 'kernel_sha256_equal',
             'theta_own_bitwise', 'theta_absolute_bitwise', 'ref_bitwise')
    assert {f: c[f] for f in flags} == {f: f != flag for f in flags}


@pytest.fixture(scope='module')
def world_b(tmp_path_factory):
    """World B as the primary (chi_delayed != chi_prompt): its own P9 record."""
    root = tmp_path_factory.mktemp('cfworld_b')
    s = make_set(CHI_B, tag='B')
    sets = {'casmo-2': s, 'casmo-4': make_set(tag='A'),
            'casmo-8': make_set(scale=1.02, tag='C'), 'p4b_record_casmo-2': make_set(tag='D')}
    st, k9 = my_kernel(s, OM)
    _, rk = my_kernel(s, OM[[0, 30, 60]], st)
    red0 = my_reduction(s, st)
    params = replica_params(dict(beta_eff_by_family=red0['beff'], Lambda_s=red0['Lam']))
    th = my_theta(k9.K, k9.R0, my_direct(s, st))
    z, _ = build_z(th, th, 'pass', seed=12)
    rec = write_p9(root, 'p9', sets, k9, rk, st, z, params)
    return SimpleNamespace(root=root, s=s, st=st, rec=rec, params=params, red0=red0)


def test_world_b_beta_scale_fails_v_c3_and_v_c4(world_b, tmp_path, monkeypatch):
    """A beta scale on a set whose delayed spectrum is not the prompt one moves k and
    the statics, so one step misses the target (OQ-86): exit 1, V-c3 and V-c4 fail with
    the values of the states, V-c2 holds (the cross-form with chi_delayed)."""
    cap = []
    apply(monkeypatch, world_b.rec, capture=cap)
    out = tmp_path/'o'
    assert run_cf(world_b.rec, out) == 1
    rec = _assert_stopped(out, {'V-c3', 'V-c4'})
    st = {n: cap[i] for i, n in enumerate(NAMES)}
    v = rec['validity']
    assert v['V-c2']['passed'] is True
    for n in NAMES:
        mine = my_reduction(*st[n])
        _check_reduction(rec['reductions'][n], mine)
        assert v['V-c2']['per'][n]['form_rel'] <= 1e-8
    k_rel = abs(float(st['beta'][1].k) - float(st['base'][1].k))/float(st['base'][1].k)
    assert k_rel > 1e-6
    assert v['V-c4']['beta_vs_base']['k_rel'] == pytest.approx(k_rel, rel=1e-9)
    tg = my_targets(world_b.params)
    e = float(np.max(np.abs(my_reduction(*st['beta'])['beff'] - tg.beta_T)/tg.beta_T))
    assert e > 1e-6 and v['V-c3']['beta_beta_eff_rel_max'] == pytest.approx(e, rel=1e-6)


def _doubled(orig):
    def ws(s, m, *a, **k):
        st = orig(s, m, *a, **k)
        return dataclasses.replace(st, phi0=np.asarray(st.phi0)*2, C0=np.asarray(st.C0)*2,
                                   psi0=np.asarray(st.psi0)/2, psi0_C=np.asarray(st.psi0_C)/2)
    return ws


def test_world_s_ratio_is_the_own_normalization_of_the_whole_core(tmp_path, monkeypatch):
    """World S: every static state at production 2 (phi0, C0 doubled; psi0, psi0_C
    halved, so N = 1), the P9 stand-in built from the same states: R0 of the slab is 2,
    and r, phi of the whole core are the own normalization's (K / R_d0), not the
    absolute one's, which differs by the factor 2."""
    monkeypatch.setattr(sg, 'static_state', _doubled(sg.static_state))
    s = make_set()
    sets = {'casmo-2': s, 'casmo-4': make_set(tag='E'), 'casmo-8': make_set(tag='F'),
            'p4b_record_casmo-2': make_set(tag='G')}
    st, k9 = my_kernel(s, OM)
    _, rk = my_kernel(s, OM[[0, 60]], st)
    assert np.asarray(k9.R0)[11 + SLAB] == pytest.approx(2.0, rel=1e-13)
    red0 = my_reduction(s, st)
    assert red0['N'] == pytest.approx(1.0, rel=1e-13)
    params = replica_params(dict(beta_eff_by_family=red0['beff'], Lambda_s=red0['Lam']))
    th = my_theta(k9.K, k9.R0, my_direct(s, st))
    z, _ = build_z(th, th, 'pass', seed=13)
    rec = write_p9(tmp_path/'r', 'p9', sets, k9, rk, st, z, params)
    apply(monkeypatch, rec)
    out = tmp_path/'o'
    assert run_cf(rec, out) in (0, 1)
    r, _, a = _load(out)
    assert r['valid'] is True and a is not None
    ref = my_block(z, 'stats_K_mean')[:, SLAB, SLAB]
    for n in NAMES:
        own, ab = a[f'theta_own_{n}'][:, SLAB, SLAB], a[f'theta_absolute_{n}'][:, SLAB, SLAB]
        assert np.allclose(np.abs(ab/own), 2.0, rtol=1e-12, atol=0)
        assert np.array_equal(a[f'r_{n}'], np.abs(own)/np.abs(ref))
        assert np.array_equal(a[f'phi_{n}'], np.angle(own/ref))


# ---- V-c0 and the other refusals (exit 2, nothing written) ---------------------------------
def _refused(rec: Rec, out: Path, capsys, needle: str, **kw):
    code = run_cf(rec, out, **kw)
    err = capsys.readouterr().err
    assert code == 2, err
    assert not out.exists()
    assert needle in err, err


@pytest.mark.parametrize('pin', ['P9_MANIFEST_SHA256', 'P9_TFM_MANIFEST_SHA256',
                                 'P9_TFM_NPZ_SHA256', 'P9_CASE_YAML_SHA256'])
def test_v_c0_pin_mismatch(world, tmp_path, monkeypatch, capsys, pin):
    apply(monkeypatch, world.rec)
    monkeypatch.setattr(T, pin, '0'*64)
    _refused(world.rec, tmp_path/'o', capsys, 'V-c0')


@pytest.mark.parametrize('pin', ['P9_CASMO2_KERNEL_SHA256', 'P9_COMPARE_NPZ_SHA256'])
def test_v_c0_leg_pin_mismatch(world, tmp_path, monkeypatch, capsys, pin):
    apply(monkeypatch, world.rec)
    monkeypatch.setattr(T, pin, dict(world.rec.pins[pin], native='0'*64))
    _refused(world.rec, tmp_path/'o', capsys, 'V-c0')


def _copy_rec(world, tmp_path) -> Rec:
    p9 = tmp_path/'p9'
    shutil.copytree(world.rec.p9, p9)
    return dataclasses.replace(world.rec, p9=p9)


def _edit(p: Path, fn):
    p.write_text(fn(p.read_text()))


@pytest.mark.parametrize('what', ['sub_manifest', 'tfm_npz', 'export', 'per_replica',
                                  'replicas', 'surrogate_json', 'k9_file'])
def test_v_c0_chain_mismatch(world, tmp_path, monkeypatch, capsys, what):
    rec = _copy_rec(world, tmp_path)
    p9 = rec.p9
    pins = dict(rec.pins)
    if what == 'sub_manifest':                             # a sub-record file changed
        _edit(p9/'compare'/'native'/'manifest.json',
              lambda t: t.replace(pins['P9_COMPARE_NPZ_SHA256']['native'], '1'*64))
        needle = 'manifest sha256'
    elif what == 'tfm_npz':                                # npz differs from its manifest
        man = json.loads((p9/'tfm_layers'/'manifest.json').read_text())
        man['artifacts_sha256']['tfm_kernel.npz'] = '2'*64
        (p9/'tfm_layers'/'manifest.json').write_text(json.dumps(man))
        pins['P9_TFM_MANIFEST_SHA256'] = _sha(p9/'tfm_layers'/'manifest.json')
        needle = 'tfm_kernel.npz'
    elif what == 'export':                                 # an export is not the case pin
        cy = yaml.safe_load((p9/'case'/'case.yaml').read_text())
        e = tmp_path/'export3'
        e.mkdir()
        np.savez(e/'tfm_b_matrices.npz', tag=np.array([9, 9]))
        cy['source']['replicas'][2]['path'] = str(e)
        (p9/'case'/'case.yaml').write_text(yaml.safe_dump(cy))
        (p9/'case'/'manifest.json').write_text(json.dumps(
            {'artifacts_sha256': {'case.yaml': _sha(p9/'case'/'case.yaml')}}))
        pins['P9_CASE_YAML_SHA256'] = _sha(p9/'case'/'case.yaml')
        needle = 'case.yaml pin'
    elif what in ('per_replica', 'replicas'):
        if what == 'per_replica':
            man = json.loads((p9/'tfm_layers'/'manifest.json').read_text())
            man['operators']['primary']['per_replica'][1]['replica'] = 'another:seed9'
            (p9/'tfm_layers'/'manifest.json').write_text(json.dumps(man))
            pins['P9_TFM_MANIFEST_SHA256'] = _sha(p9/'tfm_layers'/'manifest.json')
            needle = 'per-replica'
        else:
            cy = yaml.safe_load((p9/'case'/'case.yaml').read_text())
            cy['source']['replicas'] = cy['source']['replicas'][:4]
            (p9/'case'/'case.yaml').write_text(yaml.safe_dump(cy))
            man = {'artifacts_sha256': {'case.yaml': _sha(p9/'case'/'case.yaml')}}
            (p9/'case'/'manifest.json').write_text(json.dumps(man))
            pins['P9_CASE_YAML_SHA256'] = _sha(p9/'case'/'case.yaml')
            needle = '4 replicas'
    elif what == 'surrogate_json':                         # the leg's recorded kernel sha256
        sd = p9/'surrogate'/'native'
        j = json.loads((sd/'surrogate.json').read_text())
        j['sets']['casmo-2']['kernel_sha256'] = '3'*64
        (sd/'surrogate.json').write_text(json.dumps(j))
        (sd/'manifest.json').write_text(json.dumps(
            {'artifacts_sha256': {'surrogate.json': _sha(sd/'surrogate.json')}}))
        needle = 'kernel_sha256 is not the pinned'
    else:                                                  # the kernel directory itself
        kd = p9/'surrogate'/'native'/'kernels'/'casmo-2'
        shutil.rmtree(kd)
        _, other = my_kernel(world.s, OM[:-1])
        sg.write_kernel(other, kd)
        needle = 'sha256 is not the pinned'
    rec = dataclasses.replace(rec, pins=pins)
    apply(monkeypatch, rec)
    _refused(rec, tmp_path/'o', capsys, needle)


def test_v_c0_set_and_record_kernel_pins(world, tmp_path, monkeypatch, capsys):
    apply(monkeypatch, world.rec)
    sets = dict(world.rec.pins['SETS'])
    p, sha, kp, kpins = sets['casmo-8']
    monkeypatch.setattr(T, 'SETS', dict(sets, **{'casmo-8': (p, '4'*64, kp, kpins)}))
    _refused(world.rec, tmp_path/'o1', capsys, 'surrogate set casmo-8')
    p, sha, kp, kpins = sets['casmo-2']
    monkeypatch.setattr(T, 'SETS', dict(sets, **{'casmo-2': (p, sha, kp,
                                                             dict(kpins, native='5'*64))}))
    _refused(world.rec, tmp_path/'o2', capsys, 'record kernel casmo-2')


def test_ifp_decay_constants_must_be_the_exports(world, tmp_path, monkeypatch, capsys):
    rec0 = world.rec
    root = tmp_path/'r'
    shutil.copytree(rec0.root/'sets', root/'sets')
    shutil.copytree(rec0.root/'rec', root/'rec')
    rec = write_p9(root, 'p9', rec0.sets, world.k9, world.rk, world.st, world.z, world.params,
                   lam_break=True)
    apply(monkeypatch, rec)
    _refused(rec, tmp_path/'o', capsys, 'decay_constant_per_s')


def test_leg_and_directory_refusals(world, tmp_path, monkeypatch, capsys):
    apply(monkeypatch, world.rec)
    _refused(world.rec, tmp_path/'o1', capsys, '--native is for the haswell leg only',
             native=world.out)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    _refused(world.rec, tmp_path/'o2', capsys, 'needs --native', leg='haswell')
    _refused(world.rec, tmp_path/'o3', capsys, 'OPENBLAS_CORETYPE unset')
    monkeypatch.delenv('OPENBLAS_CORETYPE')
    _refused(world.rec, tmp_path/'o4', capsys, 'needs OPENBLAS_CORETYPE=Haswell', leg='haswell',
             native=world.out)
    out = tmp_path/'exists'
    out.mkdir()
    (out/'keep').write_text('x')
    code = run_cf(world.rec, out)
    assert code == 2 and sorted(p.name for p in out.iterdir()) == ['keep']
    # a --native that is not a native counterfactual record
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    _refused(world.rec, tmp_path/'o5', capsys, 'not a native-leg counterfactual record',
             leg='haswell', native=world.rec.p9/'compare'/'native')


def test_haswell_refuses_a_haswell_record_as_native(world, tmp_path, monkeypatch, capsys):
    """--native must be the native leg's record: the Haswell leg's own output (a complete
    counterfactual record of the pinned P9 record, with readings) is refused, exit 2,
    nothing written; V-c5 against it would compare Haswell with Haswell."""
    apply(monkeypatch, world.rec)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    has = tmp_path/'has'
    assert run_cf(world.rec, has, leg='haswell', native=world.out) == 0
    hrec, hman, hnpz = _load(has)
    assert hrec['leg'] == 'haswell' and hman['subcommand'] == 'counterfactual'
    assert hrec['p9_manifest_sha256'] == T.P9_MANIFEST_SHA256 and hnpz is not None
    _refused(world.rec, tmp_path/'o', capsys, 'not a native-leg counterfactual record',
             leg='haswell', native=has)


def test_haswell_refuses_a_native_record_without_readings(world, tmp_path, monkeypatch, capsys):
    nat = tmp_path/'nat'
    shutil.copytree(world.out, nat)
    (nat/'counterfactual.npz').unlink()
    man = json.loads((nat/'manifest.json').read_text())
    del man['artifacts_sha256']['counterfactual.npz']
    (nat/'manifest.json').write_text(json.dumps(man))
    apply(monkeypatch, world.rec)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    _refused(world.rec, tmp_path/'o', capsys, 'without readings', leg='haswell', native=nat)


def test_help_and_usage(capsys):
    assert T.main(['counterfactual', '--help']) == 0
    out = capsys.readouterr().out
    assert '1.3e-2' in out and 'V-c0' in out
    assert T.main(['counterfactual', '--leg', 'native']) == 2
    assert T.main(['counterfactual', '--output-dir', 'x', '--leg', 'avx']) == 2


# ======================================================================== the P9 record (opt-in)
@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    if os.environ.get('MSRNOISE_WP2_P9_RUNS'):
        cands = [Path(os.environ['MSRNOISE_WP2_P9_RUNS'])]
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
        # the main checkout AGENTS.md names (~/git/noisedt-sim), for a standalone clone
        cands.append(Path.home()/'git'/'noisedt-sim'/'00runs')
    for c in cands:
        if readable_file(c/'wp2_surrogate'/'2026-11-12'/'p9'/'manifest.json') and readable_dir(
                c/'wp2_surrogate'/'2026-11-10'/'p4c4'):
            return c
    return None


def _need_p9() -> tuple[Path, Path]:
    r = _runs_root()
    if r is None:
        msg = ('00runs/wp2_surrogate/2026-11-12/p9 (and 00runs/wp2_surrogate/2026-11-10/p4c4) '
               'absent or unreadable under $MSRNOISE_WP2_P9_RUNS, this tree, the main checkout '
               'of its git common dir, and ~/git/noisedt-sim')
        if RECORD:
            pytest.fail('MSRNOISE_WP2_P9C_RECORD=1 but ' + msg)
        pytest.skip(msg)
    return r.parent, r/'wp2_surrogate'/'2026-11-12'/'p9'


def _child(argv, env_extra, cwd):
    env = _clean_env()
    env.pop('OPENBLAS_CORETYPE', None)
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, '6')
    env.update(env_extra)
    env['PYTHONPATH'] = str(ROOT/'src') + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run([sys.executable, str(TOOL)] + argv, capture_output=True, text=True,
                          env=env, cwd=str(cwd), timeout=900)


@pytest.fixture(scope='module')
def p9_native(tmp_path_factory):
    if not RECORD:
        pytest.skip('opt-in: MSRNOISE_WP2_P9C_RECORD=1 (owl)')
    main, p9 = _need_p9()
    out = tmp_path_factory.mktemp('p9c')/'native'
    r = _child(['counterfactual', '--output-dir', str(out), '--leg', 'native', '--p9-record',
                str(p9), '--root', str(main)], {}, ROOT)
    return SimpleNamespace(main=main, p9=p9, out=out, proc=r)


@record_only
def test_record_native_validity_and_own_reduction(p9_native):
    r = p9_native.proc
    assert r.returncode in (0, 1), r.stderr
    rec, man, a = _load(p9_native.out)
    for k in ('V-c0', 'V-c1', 'V-c2', 'V-c3', 'V-c4', 'C-0a'):
        assert rec['validity'][k]['passed'] is True, k
    assert a is not None and man['verdict']['exit_code'] == r.returncode
    # this module's reduction on the CASMO-2 set of record and its counterfactuals
    main, p9 = p9_native.main, p9_native.p9
    s = sg.read(main/T.SETS['casmo-2'][0])
    assert s.sha256 == T.SETS['casmo-2'][1]
    tman = json.loads((p9/'tfm_layers'/'manifest.json').read_text())
    per = tman['operators']['primary']['per_replica']
    bT = np.array([math.fsum(p['parameters']['operator']['beta_by_family'][i] for p in per)/5
                   for i in range(len(per[0]['parameters']['operator']['beta_by_family']))])
    LT = math.fsum(p['parameters']['operator']['Lambda_c_s'] for p in per)/5
    st = sg.static_state(s, M)
    red = my_reduction(s, st)
    _check_reduction(rec['reductions']['base'], red)
    f = bT/red['beff']
    _close(rec['scale']['f_by_family'], f, 1e-13)
    s_i = dataclasses.replace(s, beta=np.asarray(s.beta)*f[:, None])
    red_i = my_reduction(s_i, sg.static_state(s_i, M))
    _check_reduction(rec['reductions']['beta'], red_i, rtol=1e-10)
    assert rec['scale']['g'] == pytest.approx(red_i['Lam']/LT, rel=1e-10)
    _close(rec['targets']['beta_T_by_family'], bT, 1e-15)
    assert rec['targets']['Lambda_T_s'] == pytest.approx(LT, rel=1e-15)
    # the whole-core ratio from the P9 compare arrays, independently
    with np.load(p9/'compare'/'native'/'compare.npz') as zf:
        th, ref = zf['casmo-2__theta_own'], zf['tfm_mean_own']
    assert np.array_equal(a['r_base'], np.abs(th[:, SLAB, SLAB])/np.abs(ref[:, SLAB, SLAB]))
    for x, row in zip(TABLE_X, rec['table']):
        assert row['omega'] == pytest.approx(10.0**x, rel=1e-12)


@record_only
def test_record_haswell_leg_v_c5(p9_native, tmp_path):
    out = tmp_path/'haswell'
    r = _child(['counterfactual', '--output-dir', str(out), '--leg', 'haswell', '--p9-record',
                str(p9_native.p9), '--native', str(p9_native.out), '--root',
                str(p9_native.main)], {'OPENBLAS_CORETYPE': 'Haswell'}, ROOT)
    assert r.returncode == 0, r.stderr
    rec, _, _ = _load(out)
    for k in ('V-c0', 'V-c1', 'V-c2', 'V-c3', 'V-c4', 'V-c5', 'C-0a'):
        assert rec['validity'][k]['passed'] is True, k


def _json_minus(d: dict, drop) -> dict:
    d = json.loads(json.dumps(d))
    for path in drop:
        x = d
        for k in path[:-1]:
            x = x[k]
        x.pop(path[-1], None)
    return d


@record_only
@pytest.mark.parametrize('leg', ['native', 'haswell'])
def test_record_c0b_surrogate_and_compare_bitwise(tmp_path, leg):
    main, p9 = _need_p9()
    env = {'OPENBLAS_CORETYPE': 'Haswell'} if leg == 'haswell' else {}
    sd = tmp_path/'surrogate'
    r = _child(['surrogate', '--output-dir', str(sd), '--tfm-run', str(p9/'tfm_layers'),
                '--leg', leg, '--root', str(main)], env, ROOT)
    assert r.returncode == 0, r.stderr
    old = p9/'surrogate'/leg
    for name in T.SETS:
        for f in ('kernel.npz',):
            assert (sd/'kernels'/name/f).read_bytes() == (old/'kernels'/name/f).read_bytes()
    assert (sd/'surrogate.npz').read_bytes() == (old/'surrogate.npz').read_bytes()
    a = json.loads((sd/'surrogate.json').read_text())
    b = json.loads((old/'surrogate.json').read_text())
    drop = [('sets', n, 'seconds') for n in T.SETS]
    assert _json_minus(a, drop) == _json_minus(b, drop)
    cd = tmp_path/'compare'
    r = _child(['compare', '--output-dir', str(cd), '--tfm-run', str(p9/'tfm_layers'),
                '--surrogate', str(sd), '--case', str(p9/'case'), '--root', str(main)], env, ROOT)
    assert r.returncode == 0, r.stderr
    assert (cd/'compare.npz').read_bytes() == (p9/'compare'/leg/'compare.npz').read_bytes()
    a = json.loads((cd/'compare.json').read_text())
    b = json.loads((p9/'compare'/leg/'compare.json').read_text())
    drop = [('surrogate',), ('validity', 'V0', 'surrogate_manifest')]
    assert _json_minus(a, drop) == _json_minus(b, drop)


@record_only
def test_record_c0b_case_yaml(tmp_path):
    """C-0b for `case`. (1) Bytes: the document the head generates for the p9/case
    location (case_document, case_yaml; nothing written there) equals P9's case.yaml byte for
    byte. (2) The CLI into a fresh directory: the paths in case.yaml are relative to the file,
    so a fresh directory elsewhere allows only a line-by-line comparison in which each
    differing line is a relative input path resolving to the same file as P9's; the bytes of
    a written file at the record path stay with P9c2's default-check."""
    main, p9 = _need_p9()
    r1_path = main/T.R1_CONFIG
    assert _sha(r1_path) == T.R1_CONFIG_SHA256
    from msrnoise import config
    text = T.case_yaml(T.case_document(config.load_yaml(r1_path), r1_path.parent, p9/'case'))
    assert text.encode() == (p9/'case'/'case.yaml').read_bytes()
    assert hashlib.sha256(text.encode()).hexdigest() == T.P9_CASE_YAML_SHA256
    out = tmp_path/'a'/'b'/'c'/'case'
    r = _child(['case', '--output-dir', str(out), '--root', str(main)], {}, ROOT)
    assert r.returncode == 0, r.stderr
    new = (out/'case.yaml').read_text().splitlines()
    old = (p9/'case'/'case.yaml').read_text().splitlines()
    assert len(new) == len(old)
    nd = 0
    for x, y in zip(new, old):
        if x == y:
            continue
        nd += 1
        kx, _, vx = x.partition('path:')
        ky, _, vy = y.partition('path:')
        assert kx == ky and vx and vy, (x, y)
        assert os.path.normpath(out/vx.strip()) == os.path.normpath(p9/'case'/vy.strip())
    assert nd > 0


# ======================================================================== kill map
# Mutants of the card (MC1-MC15; the implementer's locations in tools/surrogate_tfm.py at
# 405bd327) and their killing tests (default suite unless marked):
#   MC1  cmd_surrogate from a scaled set / a module-level scale: test_surrogate_default_path_
#        is_unchanged_after_a_counterfactual_run
#   MC2  phi0 or unit weight for psi0_C (:1143): test_reduction_world_a_against_the_
#        independent_one, ..._world_b_..., ..._divides_by_the_computed_n,
#        test_native_reductions_targets_and_scales
#   MC3  flux weight in Lambda (:1149): the same four
#   MC4  prompt term (:1141) / prompt scaled with beta (:1370): the reduction tests;
#        test_native_counterfactual_sets_change_beta_then_v_only, test_native_run_exit_and_files
#   MC5  f inverted (:1369): test_native_reductions_targets_and_scales, ..._sets_change_...
#   MC6  v scaled by 1/g (:1374): the same two
#   MC7  target from replica 0 or the IFP beta (:1338, :1369): the same two, test_world_
#        preconditions guarding the design
#   MC8  no division by N (:1147, :1150): test_reduction_divides_by_the_computed_n
#   MC9  chi_prompt in the cross-form (:1144): test_reduction_world_b_cross_form_uses_chi_
#        delayed, test_world_b_beta_scale_fails_v_c3_and_v_c4, test_native_reductions_...
#        (reported sets)
#   MC10 1 + 1/D (:1084, :1306): test_constants_are_the_cards, test_pk_of_is_the_production_
#        scaling_form, test_native_point_kinetics
#   MC11 ref from replica 0 (:1332) / absolute normalization (:1425 and the core pairs):
#        test_native_arrays_theta_ref_ratio_phase, test_native_c0a_...
#   MC12 omega by index (:1185, :1196): test_grid_counts_..., test_locate_..., test_range_
#        mask_..., test_native_table_located_by_value, test_native_acceptance_c_i_and_c_ii
#   MC13 '<' for '<=' (:1212) / C-ii range end (:1079-1080): test_criterion_edge_is_
#        inclusive_with_a_representable_tolerance, test_constants_are_the_cards,
#        test_native_acceptance_c_i_and_c_ii (0.08 above 316.2),
#        test_c_ii_failure_on_native_exit_one_with_readings_and_haswell_not_judged
#   MC14 Lambda_c,IFP in (ii) (:1373) / surrogate lambda in the TFM PK (:1481):
#        test_native_reductions_targets_and_scales, ..._sets_change_..., test_native_point_
#        kinetics
#   MC15 V-c4 against itself (:1408-1409): test_v_c4_sees_counterfactual_sets_that_move_the_
#        statics, test_world_b_beta_scale_fails_v_c3_and_v_c4
# Verifier r01 (REV-3f9f4e5-01): V9 (--native of any leg accepted): test_haswell_refuses_a_
#   haswell_record_as_native; V13 (C-0a ignores theta_absolute): test_c0a_stops_on_a_one_ulp_
#   change_of_the_p9_compare_array[casmo-2__theta_absolute-theta_absolute_bitwise].
