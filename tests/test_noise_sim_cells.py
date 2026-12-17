"""Card TASK-20261201-01 R4a1: per-cell flowing systems in noise_sim and
feedback (``noise_sim.CellSystem``, ``noise_sim.cell_system``; D1).

References are the test author's, never msrnoise.feedback's or flowing's
block builders: the dense FV block of ``tests/fv_percell_ref.py`` and the
closed-loop system, node map, channels, power and thermal rows of
``tests/cell_feedback_ref.py`` (written from FEEDBACK D1-D6 and the card's
D1), solved in extended precision.

* CA1-0  default bit for bit: the digests of
         ``tests/fixtures/make_noise_sim_cells_ca10.py`` (the P1/P6b/P7a1
         feedback fixtures on both routes, the P7a1 two-speed fixture,
         noise_sim.kernel, mode_responses and Term.forcing on tS, tN1, tN2,
         tZ, tO, run_noise on every configs/noise case) of the msrnoise
         under test equal those of an export of the base 6527d2ca, both
         computed by the test in children of the same interpreter and
         environment (any OpenBLAS kernel and NumPy dispatch; skips when git
         or the base commit is absent). The case workflows and the P5c/P6c/RC records
         of CA1-0 are run checks of the verifier, not tests here.
* CA1-1  uniform identity: a CellSystem of a flowing NoiseSystem's medium
         broadcast per cell and its own phi0 gives noise_sim.kernel,
         feedback.kernel (routes A and B, P > 0 and P = 0),
         augmented_block, thermal_omega_res and reactivity_coefficients
         within 1e-13 relative abs-max on tN2 (2-G, reflecting, loop), tZ
         (1-G, zero-flux/reflecting, loop r = 0.9) and tO (1-G, open inlet);
         bitwise equality is printed (pytest -rP), not required.
* CA1-2  TS-1-F (reflector 0-20 | core 20-60 | reflector 60-80 cm, u =
         170.027/9.4 cm/s, loop 10 s, P3F, zero-flux faces) at n = 40, and
         TS-1-Fc (the core split at 40 cm with chi_prompt (1, 0) and (0.96,
         0.04), P1F's delayed chi (0.9, 0.1), return fraction 0.5, right
         face reflecting), and TS-1-Fb (the halves swapped, three families
         whose beta differs between the fissioning groups, one with a
         delayed chi (0.9, 0.1); REV-ca9fd00-03): feedback.kernel route A against the dense
         closed-loop solve within 10 kappa_1 eps (NRH 41, states, kernel,
         temperatures, power) at omega 1e-3 .. 1e2 rad/s, nodes two per
         region, every coefficient nonzero; route B within 1e-10 of A.
* CA1-3  every alpha 0.0: noise_sim.kernel on cell_system(flowing_state(
         TS-1-F set, m)) against surrogate.noise_kernel of the same state
         within 1e-10 relative abs-max, after the normalization map: the
         surrogate's absorption mode is noise_sim's '1/cm' window mode; a
         relative window mode is sum over the window's regions of sigma_a
         (critical, of that region) times the surrogate's absolute mode;
         the relative fission mode over every group is the surrogate's
         fission mode; the surrogate's unit-strength source on W is
         noise_sim's source of density 1/|W|; a flux detector is the window
         detector; the fission-rate detector is the window detector with
         group weights nu_sigma_f,g/k |W| of a uniform region (a sum over
         regions otherwise).
* CA1-4  reactivity_coefficients (production channels) on cell_system: each
         alpha within 1e-8 relative of the input (the card), and within
         1e-11 of the central difference's exact value alpha/(1 - alpha^2)
         (k scales by 1 +- alpha exactly); k0 within 1e-12 of 1 (the
         system is critical). TS-1-F, TS-1-Fc, TS-1-Fb and the P6d CASMO-2 set at m
         = 2 (skips without the gitignored record).
* CA1-5  refusals: every consumer of D1's list refuses a CellSystem with a
         ValueError naming the card and the consumer
         ("<consumer> does not support a per-cell system"); medium,
         group_values, item access; DerivativeChannels, density_channels,
         decay heat; modal and fv2d (medium dicts) refuse it too.
* CA1-6  cell_system refuses a state with nu_sigma_f x (1 + 1e-6) and x (1
         + 1e-8) (critical residual > 1e-9), accepts x (1 + 1e-11), and
         refuses phi0 with a zero or a negative entry; the state's faces,
         loop and return fraction are carried.

* CA0-5  (R4a0, owner ruling OQ-12 (b): the second criticality arm)
         CELL_CRIT_RTOL 1e-9 and CELL_BACKWARD_RTOL 2e-15; the
         componentwise backward error of a hand fixture of six unknowns (1-G,
         three cells, one family, return fraction 0, every entry dyadic, a
         0/0 precursor row) equals its exact value (fractions.Fraction, the
         block derived here) within 1e-15 relative, as cell_system records
         it and as surrogate._critical_measures gives it, and so does the
         ratio; the arms: 'both' (a refined TS-1-F state), 'ratio' (CA1-6's
         1 + 1e-11 state, cw over 2e-15), 'backward_error' (the refined
         TS-1-F state at n = 24000, where the ratio's roundoff floor is
         above 1e-9: ratio >= 3e-9, cw <= 5e-16 by the test's own measures),
         refused (that state with one flux entry x (1 + 1e-14): cw in
         [3e-15, 1e-14], between the bound and 2e-14);
         both bounds inclusive (a measure equal to its bound passes, one ulp
         less refuses); describe() carries the three new keys; the refusal
         names both measures. The P6d S10 arms (CR0-5 (2), (3)) are in
         tests/test_surrogate_refine.py.

Mutants (implementer MA1-MA21 and the test author's) are killed in the
default suite; CA1-4's P6d leg and nothing else reads 00runs/.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import subprocess
from fractions import Fraction
import sys
from pathlib import Path

import numpy as np
import pytest

import cell_feedback_ref as X
import lambda_refine_ref as LR
import feedback_exact as fx
from path_probe import readable_dir, readable_file
from msrnoise import feedback as fb
from msrnoise import noise_sim as ns
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CARD = 'TASK-20261201-01'
EPS = X.EPS
OMEGAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2)

# ===================================================================== TS-1-F
CORE = dict(D=[1.4, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 6.0e-2],
            nu_sigma_f=[3.0e-3, 9.0e-2], scatter=[[0.0, 0.0], [2.0e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
CORE_B = dict(CORE, chi_prompt=[0.96, 0.04])          # TS-1-Fc's upper core half
REFL = dict(D=[1.3, 0.16], v=[1.8e7, 3.0e5], sigma_a=[5.0e-4, 2.0e-2],
            nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 1.0e-4], [3.2e-2, 0.0]],
            chi_prompt=[1.0, 0.0])
P1F = (dict(beta=[6.5e-3, 6.5e-3], chi=[0.9, 0.1], **{'lambda': 0.08}),)
P3F = (dict(beta=[2.5e-4, 2.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
       dict(beta=[2.0e-3, 2.0e-3], chi=[1.0, 0.0], **{'lambda': 0.3}),
       dict(beta=[3.0e-3, 3.0e-3], chi=[1.0, 0.0], **{'lambda': 3.0}))
# REV-ca9fd00-03: delayed fractions that differ between the fissioning groups
# (beta_i0 != beta_i1) and a delayed spectrum with a thermal part
PBF = (dict(beta=[2.5e-4, 3.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
       dict(beta=[2.0e-3, 1.2e-3], chi=[0.9, 0.1], **{'lambda': 0.3}),
       dict(beta=[3.0e-3, 4.4e-3], chi=[1.0, 0.0], **{'lambda': 3.0}))
U = 170.027/9.4
TAU = 10.0
L_SLAB = 80.0
# fixture key: (layers, families, return fraction, faces)
FIXTURES = {
    'TS-1-F': (((0.0, 20.0, REFL), (20.0, 60.0, CORE), (60.0, 80.0, REFL)), P3F, 1.0,
               ('zero_flux', 'zero_flux')),
    'TS-1-Fc': (((0.0, 20.0, REFL), (20.0, 40.0, CORE), (40.0, 60.0, CORE_B),
                 (60.0, 80.0, REFL)), P1F, 0.5, ('zero_flux', 'reflecting')),
    'TS-1-Fb': (((0.0, 20.0, REFL), (20.0, 40.0, CORE_B), (40.0, 60.0, CORE),
                 (60.0, 80.0, REFL)), PBF, 1.0, ('zero_flux', 'zero_flux')),
}
# the synthetic thermal model of CA1-2: two nodes per region, every value nonzero
EDGES = (0.0, 10.0, 20.0, 40.0, 60.0, 70.0, 80.0)
TH = dict(P0=8.0e+6, Mf=2.0e+6, Mg=6.444e+6, hA=3.6e+4, gamma=0.934, r_T=0.9,
          alpha_s=-8.712e-5, alpha_g=-6.66e-5)


def arrays(key: str, n: int = 40) -> dict:
    """Per-cell arrays (G, n), scatter (G, G, n), of a fixture on n uniform
    cells (every layer edge is a face for n a multiple of 40)."""
    layers = FIXTURES[key][0]
    w = np.full(n, L_SLAB/n)
    x = X.R.centres(w)
    out = {}
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        a = np.empty((2, n))
        for lo, hi, mat in layers:
            sel = (x > lo) & (x < hi)
            a[:, sel] = np.asarray(mat[k], dtype=float)[:, None]
        out[k] = a
    S = np.empty((2, 2, n))
    for lo, hi, mat in layers:
        sel = (x > lo) & (x < hi)
        S[:, :, sel] = np.asarray(mat['scatter'], dtype=float)[:, :, None]
    out['scatter'] = S
    out['w'] = w
    return out


def mesh_of(w) -> Mesh1D:
    w = np.asarray(w, dtype=float)
    return Mesh1D(X.R.centres(w), w, float(w.sum()))


@functools.lru_cache(maxsize=None)
def state(key: str, n: int = 40, nu_factor: float = 1.0):
    """surrogate.lambda_mode of a fixture with its loop (nu_sigma_f times
    nu_factor)."""
    a = arrays(key, n)
    fam, r, faces = FIXTURES[key][1:]
    return sg.lambda_mode(mesh_of(a['w']), a['D'], a['v'], a['sigma_a'], a['nu_sigma_f']*nu_factor,
                          [dict(p) for p in fam], u=U, scatter=a['scatter'],
                          chi_prompt=a['chi_prompt'], groups=2, left=faces[0], right=faces[1],
                          loop_time_s=TAU, return_fraction=r)


@functools.lru_cache(maxsize=None)
def csys(key: str, n: int = 40):
    return ns.cell_system(state(key, n), verified_band_rad_s=(1e-3, 1e2), name=key)


def ref_system(key: str, n: int = 40) -> dict:
    """The test author's system dict for cell_feedback_ref: own arrays, the
    state's k, phi0 and C0 (the linearization point)."""
    a = arrays(key, n)
    st = state(key, n)
    fam, r, faces = FIXTURES[key][1:]
    return dict(w=a['w'], D=a['D'], v=a['v'], sa=a['sigma_a'], ns=a['nu_sigma_f']/st.k,
                chi=a['chi_prompt'], S=a['scatter'], prec=[dict(p) for p in fam], u=U,
                left=faces[0], right=faces[1], loop=TAU, r=r, phi0=np.asarray(st.phi0),
                C0=np.asarray(st.C0))


def thermal_model(P0=TH['P0'], *, nodes=EDGES, alpha=(TH['alpha_s'], TH['alpha_g']), **kw):
    th = fb.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=TH['Mf'],
                         graphite_heat_capacity_J_per_K=TH['Mg'], conductance_W_per_K=TH['hA'],
                         salt_power_fraction=TH['gamma'], loop_return_fraction_T=TH['r_T'],
                         nodes=nodes, **kw)
    return fb.FeedbackModel(th, fb.ProductionChannels(*alpha))


def ref_thermal(P0=TH['P0'], *, edges=EDGES, u_h=U, tau=TAU, window=None,
                alpha=(TH['alpha_s'], TH['alpha_g'])) -> dict:
    return dict(P0=P0, Mf=TH['Mf'], Mg=TH['Mg'], hA=TH['hA'], gamma=TH['gamma'],
                r_T=TH['r_T'], u_h=u_h, tau=tau, edges=edges, window=window,
                alpha_s=alpha[0], alpha_g=alpha[1])


def ca12_modes(sd: dict):
    """(noise_sim modes, the reference's specs): relative absorption of group
    1 (uniform), relative fission of every group on [10, 50] cm (reflector
    and core), relative fission of group 0 uniform, absolute absorption of
    group 0 on [30, 70], a uniform source in group 0, the inlet
    temperature."""
    w = sd['w']
    n = w.size
    win1 = X.overlap_fraction(w, 10.0, 50.0)
    win2 = X.overlap_fraction(w, 30.0, 70.0)
    nsf = np.asarray(sd['ns'])
    modes = [ns.absorption_mode('abs_rel', groups=1),
             ns.fission_mode('fis_win', ns.window(10.0, 50.0), groups=(1.0, 1.0)),
             ns.fission_mode('fis_g0', groups=0),
             ns.absorption_mode('abs_win', ns.window(30.0, 70.0), groups=0, unit='1/cm'),
             ns.source_mode('src', groups=0),
             fb.inlet_temperature_mode('T_in')]
    specs = [('abs', 1, np.ones(n), sd['sa'][1]),
             ('fis', win1, nsf),
             ('fis', np.ones(n), nsf*np.array([[1.0], [0.0]])),
             ('abs', 0, win2, np.ones(n)),
             ('src', 0, np.ones(n)),
             ('inlet',)]
    return modes, specs


def ca12_detectors():
    dets = [ns.Detector('u0', groups=0), ns.Detector('u1', groups=1),
            ns.Detector('w_own', 'window', x_lo_cm=20.0, x_hi_cm=60.0, groups=(1.0, 1.0),
                        normalization='own'),
            ns.Detector('p_own', 'point', x_cm=30.0, groups=(1.0, 1.0), normalization='own')]
    specs = [('uniform', (1.0, 0.0)), ('uniform', (0.0, 1.0)),
             ('own', ('window', 20.0, 60.0, (1.0, 1.0))), ('own', ('point', 30.0, (1.0, 1.0)))]
    return dets, specs


def rel(a, b) -> float:
    """max|a - b| / max|b| (NRH 3: abs-max denominator)."""
    a, b = np.asarray(a), np.asarray(b)
    d = float(np.abs(b).max())
    return float(np.abs(a-b).max())/d if d > 0 else float(np.abs(a).max())


# ===========================================================================
# CA1-0: default paths bit for bit against the base 6527d2ca
# ===========================================================================

BASE_COMMIT = '6527d2ca'
GENERATOR = HERE/'fixtures'/'make_noise_sim_cells_ca10.py'
DIGEST_PARTS = dict(cr0a=155, cr0a_heat=92, noise=45, run_noise=5)


def _base_export(dest: Path) -> Path:
    """``git archive <base> src`` of this checkout, extracted under dest
    (no GIT_* variable in git's environment); skips when git or the base
    commit is not available (an export without history)."""
    import tarfile
    env = _clean_env()
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git is not available: {exc}')
    if p.returncode != 0:
        pytest.skip(f'the base commit {BASE_COMMIT} is not in this checkout')
    tar = dest/'base.tar'
    with open(tar, 'wb') as fh:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', BASE_COMMIT, 'src'],
                           stdout=fh, stderr=subprocess.PIPE, timeout=300, env=env)
    assert p.returncode == 0, p.stderr
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'/'src'


def _digest_child(out: Path, pythonpath: str | None) -> subprocess.Popen:
    """The generator in a child of this interpreter and environment (no
    GIT_*); pythonpath, when given, is put first on PYTHONPATH."""
    env = _clean_env()
    if pythonpath is not None:
        env['PYTHONPATH'] = pythonpath+(os.pathsep+env['PYTHONPATH']
                                        if env.get('PYTHONPATH') else '')
    return subprocess.Popen([sys.executable, str(GENERATOR), '--out', str(out)], cwd=str(ROOT),
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_ca10_default_paths_bitwise_against_base(tmp_path):
    """CA1-0 (and CA2-0 at the R4a2 head): the generator's digests of the
    msrnoise under test equal those of an export of the base 6527d2ca,
    both computed here, in two children of this interpreter with the same
    environment (REV-ca9fd00-01: no record pinned across machines, so the
    check holds on any OpenBLAS kernel and NumPy dispatch)."""
    base_src = _base_export(tmp_path)
    procs = {'base': _digest_child(tmp_path/'base.json', str(base_src)),
             'head': _digest_child(tmp_path/'head.json', None)}
    rec = {}
    for name, p in procs.items():
        _, err = p.communicate(timeout=600)
        assert p.returncode == 0, (name, err[-2000:])
        rec[name] = json.loads((tmp_path/f'{name}.json').read_text())
    assert Path(rec['base']['msrnoise']) == (base_src/'msrnoise').resolve()
    assert tmp_path.resolve() not in Path(rec['head']['msrnoise']).parents
    base, head = rec['base']['digests'], rec['head']['digests']
    assert {p: len(v) for p, v in base.items()} == DIGEST_PARTS
    assert sorted(head) == sorted(base)
    bad = []
    for part in base:
        assert sorted(head[part]) == sorted(base[part]), part
        for key, d in base[part].items():
            if head[part][key] != d:
                bad.append(f'{part}/{key}: ' + ', '.join(
                    f for f in d if head[part][key].get(f) != d[f]))
    assert not bad, f'{len(bad)} default paths differ from the base: {bad[:20]}'


# ===========================================================================
# CA1-1: uniform identity
# ===========================================================================

UNIFORM_KEYS = (('tN2', 16), ('tZ', 16), ('tO', 16))


def broadcast_cells(s) -> ns.CellSystem:
    """The CellSystem of a flowing NoiseSystem: its medium per group,
    broadcast to every cell, its own phi0, loop, faces and precursors."""
    G, n = s.G, s.n
    med = s.medium

    def pc(key):
        a = np.atleast_1d(np.asarray(med[key], dtype=float)).reshape(G)
        return np.repeat(a[:, None], n, axis=1)
    scatter = med.get('scatter')
    chi = med.get('chi_prompt')
    return ns.CellSystem(
        s.mesh, pc('D'), pc('v'), pc('sigma_a'), pc('nu_sigma_f'), float(med['u']),
        [dict(p) for p in s.precursors], np.asarray(s.phi0), s.verified_band_rad_s,
        s.loop_time_s, s.return_fraction,
        None if scatter is None else np.repeat(np.asarray(scatter, float)[:, :, None], n, 2),
        None if chi is None else np.repeat(np.asarray(chi, float).reshape(G, 1), n, 1),
        G, s.faces, f'cells-{s.name}')


def _modes(s):
    return list(fx.fixture_modes(s))+[fb.inlet_temperature_mode('T_inlet')]


def _uniform_model(s, P0):
    th = fx.thermal_params(s, 0.9)
    tm = fb.ThermalModel(power_W=P0, salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                         salt_power_fraction=th['gamma'], loop_return_fraction_T=0.9,
                         nodes='cells')
    return fb.FeedbackModel(tm, fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G))


@pytest.mark.parametrize('key', UNIFORM_KEYS, ids=lambda k: k[0])
def test_ca11_noise_sim_kernel_uniform_identity(key):
    s = fx.system_by_key(key)
    c = broadcast_cells(s)
    assert c.kind == 'flowing' and c.G == s.G and c.n == s.n
    modes, dets = fx.fixture_modes(s), fx.fixture_detectors(s)
    kn = ns.kernel(s, modes, dets, fx_omegas())
    kc = ns.kernel(c, modes, dets, fx_omegas())
    for f in ('K', 'y0'):
        assert rel(kc[f], kn[f]) <= 1e-13, f
    assert np.array_equal(kc['advected_above_omega_res'], kn['advected_above_omega_res'])
    assert ns.advected_omega_res(c) == ns.advected_omega_res(s)
    for w in fx_omegas():
        rn, rc = ns.mode_responses(s, modes, w), ns.mode_responses(c, modes, w)
        for f in ('delta_phi', 'delta_c', 'forcing_n'):
            assert rel(rc[f], rn[f]) <= 1e-13, (f, w)
    print(f'CA1-1 {key[0]} noise_sim K bitwise: {np.array_equal(kc["K"], kn["K"])}')


def fx_omegas():
    return (1e-2, 0.5, 1.0, 1e2)


@pytest.mark.parametrize('P0', [fx.P0, 0.0], ids=['P', 'P0'])
@pytest.mark.parametrize('route', ['augmented', 'loop'])
@pytest.mark.parametrize('key', UNIFORM_KEYS, ids=lambda k: k[0])
def test_ca11_feedback_kernel_uniform_identity(key, route, P0):
    s = fx.system_by_key(key)
    c = broadcast_cells(s)
    fm = _uniform_model(s, P0)
    modes, dets = _modes(s), fx.fixture_detectors(s)
    kn = fb.kernel(s, fm, modes, dets, fx_omegas(), route=route, return_states=True)
    kc = fb.kernel(c, fm, modes, dets, fx_omegas(), route=route, return_states=True)
    for f in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power', 'states', 'y0'):
        assert rel(kc[f], kn[f]) <= 1e-13, f
    assert np.array_equal(kc['thermal_above_omega_res'], kn['thermal_above_omega_res'])
    assert kc['record']['open_loop_block'] == 'flowing.coupled_block_arrays'
    assert kn['record']['open_loop_block'] == 'flowing.coupled_block'
    print(f'CA1-1 {key[0]} {route} P0={P0} feedback K bitwise: '
          f'{np.array_equal(kc["K"], kn["K"])}')


@pytest.mark.parametrize('key', UNIFORM_KEYS, ids=lambda k: k[0])
def test_ca11_blocks_res_and_reactivity_uniform_identity(key):
    s = fx.system_by_key(key)
    c = broadcast_cells(s)
    fm = _uniform_model(s, fx.P0)
    modes = _modes(s)
    an, ac = fb.augmented_block(s, fm, 0.5, modes), fb.augmented_block(c, fm, 0.5, modes)
    for f in ('matrix', 'A', 'B_T', 'coupling', 'T', 'power_map'):
        assert rel(ac[f].toarray(), an[f].toarray()) <= 1e-13, f
    assert rel(ac['rhs'], an['rhs']) <= 1e-13
    tn, tc = fb.thermal_block(s, fm, 0.5), fb.thermal_block(c, fm, 0.5)
    assert rel(tc['matrix'].toarray(), tn['matrix'].toarray()) <= 1e-13
    assert np.array_equal(tc['node_of_cell'], tn['node_of_cell'])
    assert fb.thermal_omega_res(c, fm) == fb.thermal_omega_res(s, fm)
    rn, rc = fb.reactivity_coefficients(s, fm), fb.reactivity_coefficients(c, fm)
    for f in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
        assert abs(rc[f]-rn[f]) <= 1e-12*abs(rn[f]), f


# ===========================================================================
# CA1-2: the heterogeneous closed loop against the dense reference
# ===========================================================================

@pytest.mark.parametrize('key', sorted(FIXTURES))
def test_ca12_route_a_against_dense_closed_loop(key):
    """route A within 10 kappa_1 eps of the extended-precision dense solve
    of the test author's closed-loop system: states, detector kernel,
    temperatures and power, every mode and omega; route B within 1e-10."""
    c = csys(key)
    sd = ref_system(key)
    th = ref_thermal()
    modes, mspecs = ca12_modes(sd)
    dets, dspecs = ca12_detectors()
    fm = thermal_model()
    kA = fb.kernel(c, fm, modes, dets, OMEGAS, return_states=True)
    kB = fb.kernel(c, fm, modes, dets, OMEGAS, route='loop', return_states=True)
    worst = 0.0
    for f, om in enumerate(OMEGAS):
        aug = X.augmented(sd, th, om)
        bound = X.C_KAPPA*X.kappa_1(aug['Z'])*EPS
        assert bound < 1e-6, (om, bound)              # a meaningful bound
        for m, spec in enumerate(mspecs):
            r, dmj = X.augmented_rhs(sd, th, aug, spec)
            z = X.solve_hp(aug['Z'], r)
            o = X.outputs(sd, th, aug, z, dmj, dspecs)
            errs = dict(state=rel(kA['states'][f, m], z), K=rel(kA['K'][f, :, m], o['K']),
                        T=rel(kA['dT_salt'][f, m], o['dT_salt']),
                        Gamma=rel(kA['dT_graphite'][f, m], o['dT_graphite']),
                        outlet=rel(kA['dT_outlet'][f, m], o['dT_outlet']),
                        power=rel(kA['power'][f, m], o['power']))
            for name, e in errs.items():
                assert e <= bound, (key, om, modes[m].name, name, e, bound)
                worst = max(worst, e/bound)
            for fld in ('K', 'dT_salt', 'dT_graphite', 'power'):
                a = kA[fld][f, ..., m] if fld == 'K' else kA[fld][f, m]
                b = kB[fld][f, ..., m] if fld == 'K' else kB[fld][f, m]
                assert rel(b, a) <= 1e-10, (key, om, modes[m].name, fld)
    assert worst < 1e-2         # far inside the bound (measured about 1e-4 at most)


def test_ca12_reference_is_not_vacuous():
    """The same reference without the feedback (every alpha 0) or with the
    node power from the group-mean nu_sigma_f is far outside the bound:
    the check sees the channels and the per-cell power map."""
    key = 'TS-1-F'
    c = csys(key)
    sd = ref_system(key)
    modes, mspecs = ca12_modes(sd)
    dets, _ = ca12_detectors()
    kA = fb.kernel(c, thermal_model(), modes, dets, (1e-2,), return_states=True)
    th0 = ref_thermal(alpha=(0.0, 0.0))
    aug = X.augmented(sd, th0, 1e-2)
    bound = X.C_KAPPA*X.kappa_1(aug['Z'])*EPS
    r, _ = X.augmented_rhs(sd, th0, aug, mspecs[0])
    assert rel(kA['states'][0, 0], X.solve_hp(aug['Z'], r)) > 1e3*bound
    sd_mean = dict(sd, ns=np.repeat(np.asarray(sd['ns']).mean(axis=1, keepdims=True), 40, 1))
    th = ref_thermal()
    aug = X.augmented(sd, th, 1e-2)
    aug_m = X.augmented(sd_mean, th, 1e-2)
    aug['Z'][aug['N']:, :aug['N']] = aug_m['Z'][aug['N']:, :aug['N']]   # mean-nu power rows
    r, _ = X.augmented_rhs(sd, th, aug, mspecs[0])
    assert rel(kA['states'][0, 0], X.solve_hp(aug['Z'], r)) > 1e3*bound


def test_ca12_reference_state_matches_own_lambda_mode():
    """The linearization point is the FV critical state of the reference's
    own block: the dense lambda mode of fv_percell_ref gives the same k and
    phi0 shape (the CellSystem's phi0 at unit production)."""
    for key in FIXTURES:
        a = arrays(key)
        fam, r, faces = FIXTURES[key][1:]
        A0, B = X.R.blocks(a['w'], a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'],
                           a['chi_prompt'], a['scatter'], [dict(p) for p in fam], u=U,
                           left=faces[0], right=faces[1], loop_time_s=TAU, return_fraction=r)
        w, x, _, _ = X.R.dense_lambda_mode(A0.real, B.real, 2*40)
        k = float(w[0].real)
        c = csys(key)
        assert abs(k/state(key).k-1.0) <= 1e-12
        phi = x[:80].reshape(2, 40)
        phi = phi/float((a['nu_sigma_f']/k*phi*a['w']).sum())
        assert rel(c.phi0, phi) <= 1e-10
        assert rel(c.cell_values('nu_sigma_f'), a['nu_sigma_f']/state(key).k) <= 2*EPS
        for f in ('D', 'v', 'sigma_a', 'chi_prompt', 'scatter'):
            assert np.array_equal(c.cell_values(f), a[f]), (key, f)
        assert c.faces == faces and c.loop_time_s == TAU and c.return_fraction == r
        assert c.critical_residual <= 1e-12


def test_ca12_records_of_a_cell_system():
    """The derived record holds the per-cell channel derivatives as bounded
    records (shape, sha256 of the little-endian float64 bytes, min, max)
    from the per-cell critical nu_sigma_f; the open block is named."""
    c = csys('TS-1-F')
    fm = thermal_model()
    rec = fb.thermal_block(c, fm, 0.5)['record']['derived']
    ch = rec['channel_derivatives_per_cm_K']
    nu = np.asarray(ref_system('TS-1-F')['ns'])
    for name, alpha in (('salt', TH['alpha_s']), ('graphite', TH['alpha_g'])):
        a = np.ascontiguousarray(nu*alpha, dtype='<f8')
        assert ch['nu_sigma_f'][name]['shape'] == [2, 40]
        assert ch['nu_sigma_f'][name]['sha256'] == hashlib.sha256(a.tobytes()).hexdigest()
        assert ch['nu_sigma_f'][name]['min'] == float(a.min())
        z = np.zeros((2, 40), dtype='<f8')
        assert ch['sigma_a'][name]['sha256'] == hashlib.sha256(z.tobytes()).hexdigest()
    assert rec['Pi0'] == pytest.approx(1.0, rel=1e-13)
    sd = ref_system('TS-1-F')
    prod = (np.asarray(sd['ns'])*sd['phi0']*sd['w']).sum(axis=0)
    nm = X.node_map(sd['w'], EDGES)
    want = [prod[nm['node'] == j].sum()/prod.sum() for j in range(6)]
    assert np.allclose(rec['node_power_fraction'], want, rtol=1e-13, atol=1e-16)
    k = fb.kernel(c, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)], (1.0,))
    assert k['record']['open_loop_block'] == 'flowing.coupled_block_arrays'
    d = c.describe()
    assert d['per_cell'] is True and CARD in d['card'] and d['n_cells'] == 40


# ===========================================================================
# CA1-3: the open loop against surrogate.noise_kernel
# ===========================================================================

def _prov() -> dict:
    def hx(tag):
        return hashlib.sha256(tag.encode()).hexdigest()
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': hx('exe'), 'libopenmc_sha256': hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': hx('xs'),
            'statepoint_sha256': [hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


# the (6m) item: a set holding it has a flowing state with a loop
APPROX = tuple(sg.APPROXIMATIONS[:5]) + (
    "(6m) flowing fuel: one salt speed u for the whole slab, the core channel speed, so the "
    "downcomer's downflow and the slower head flow are not represented and precursors also "
    'move through the salt-free end slices; the rest of the circulation time is a pure loop '
    'delay with return fraction 1 and no emission (MSRE)',) + tuple(sg.APPROXIMATIONS[6:])


@functools.lru_cache(maxsize=None)
def ts1f_set() -> sg.SurrogateSet:
    """TS-1-F as forty 2 cm 'z' slices on [0, 80] cm (P3F)."""
    nR = 40
    z = np.arange(nR+1)*2.0
    xc = 0.5*(z[:-1]+z[1:])
    core = (xc > 20.0) & (xc < 60.0)

    def pick(k):
        return np.where(core[:, None], np.array(CORE[k], float)[None],
                        np.array(REFL[k], float)[None])
    S = np.where(core[:, None, None], np.array(CORE['scatter'])[None],
                 np.array(REFL['scatter'])[None])
    sa, nsf = pick('sigma_a'), pick('nu_sigma_f')
    return sg.SurrogateSet(
        D=pick('D'), v=pick('v'), sigma_a=sa, sigma_t=sa+S.sum(axis=1), nu_sigma_f=nsf,
        chi_prompt=pick('chi_prompt'), scatter=S, flux=np.ones((nR, 2)),
        fission_production=nsf.sum(axis=1), beta=np.array([f['beta'] for f in P3F]),
        chi_delayed=np.array([f['chi'] for f in P3F]),
        lambda_=np.array([f['lambda'] for f in P3F]), beta_region=np.zeros((nR, 3, 2)),
        lambda_region=np.zeros((nR, 3)), chi_fallback=~core,
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]), group_structure='CASMO-2',
        layout='z', z_edges_cm=z, provenance=_prov(), approximations=APPROX)


@pytest.mark.parametrize('m', [1, 2])
def test_ca13_open_loop_against_surrogate_noise_kernel(m):
    st = sg.flowing_state(ts1f_set(), m, u=U, loop_time_s=TAU)
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    k = st.k
    sa_core, sa_refl = np.array(CORE['sigma_a']), np.array(REFL['sigma_a'])
    nu_core = np.array(CORE['nu_sigma_f'])/k
    smodes = [sg.absorption_mode(1, (24.0, 50.0), 'a1'), sg.absorption_mode(0, (10.0, 20.0), 'a0r'),
              sg.absorption_mode(0, (20.0, 30.0), 'a0c'), sg.fission_mode((10.0, 50.0), 'f'),
              sg.source_mode(0, (30.0, 36.0), 's')]
    sdets = [sg.fission_rate_detector((22.0, 58.0), 'fr'), sg.flux_detector(1, (0.0, 80.0), 'u1'),
             sg.flux_detector(0, (50.0, 70.0), 'w0')]
    om = (1e-3, 0.1, 1.0, 1e2)
    ks = sg.noise_kernel(ts1f_set(), st, smodes, sdets, om).K
    nmodes = [ns.absorption_mode('a1', ns.window(24.0, 50.0), groups=1, unit='1/cm'),
              ns.absorption_mode('a0rel', ns.window(10.0, 30.0), groups=0),
              ns.fission_mode('f', ns.window(10.0, 50.0), groups=(1.0, 1.0)),
              ns.source_mode('s', ns.window(30.0, 36.0), groups=0, coefficient=1.0/6.0)]
    ndets = [ns.Detector('fr', 'window', x_lo_cm=22.0, x_hi_cm=58.0,
                         groups=tuple(nu_core*36.0)),
             ns.Detector('u1', groups=1), ns.Detector('w0', 'window', x_lo_cm=50.0,
                                                     x_hi_cm=70.0, groups=0)]
    kn = ns.kernel(c, nmodes, ndets, om)['K']
    # the normalization map: noise_sim mode j, detector d against the surrogate's
    want = np.stack([ks[:, :, 0],
                     sa_refl[0]*ks[:, :, 1]+sa_core[0]*ks[:, :, 2],
                     ks[:, :, 3], ks[:, :, 4]], axis=2)
    for f in range(len(om)):
        for j in range(4):
            assert rel(kn[f, :, j], want[f, :, j]) <= 1e-10, (om[f], nmodes[j].name)
    # the relative mode is not the surrogate's absolute one scaled by one value
    alt = (sa_core[0]*(ks[:, :, 1]+ks[:, :, 2]))
    assert rel(kn[:, :, 1], alt) > 1e-3


def test_ca13_feedback_zero_short_circuit_is_noise_sim():
    """Every alpha 0.0 on a CellSystem: feedback.kernel's K is noise_sim's
    bit for bit (the zero short-circuit)."""
    c = csys('TS-1-F')
    sd = ref_system('TS-1-F')
    modes, _ = ca12_modes(sd)
    dets, _ = ca12_detectors()
    fm = thermal_model(alpha=(0.0, 0.0))
    k = fb.kernel(c, fm, modes, dets, (0.1, 1.0))
    kn = ns.kernel(c, modes[:-1], dets, (0.1, 1.0))
    assert np.array_equal(k['K'][:, :, :-1], kn['K'])
    assert np.array_equal(k['K'][:, :, -1], np.zeros((2, 4)))


# ===========================================================================
# CA1-4: uniform-dT reactivity
# ===========================================================================

def _check_alphas(c, alpha=(TH['alpha_s'], TH['alpha_g']), nodes=EDGES):
    rc = fb.reactivity_coefficients(c, thermal_model(alpha=alpha, nodes=nodes))
    for name, a in zip(('alpha_salt_per_K', 'alpha_graphite_per_K'), alpha):
        got = rc[name]
        assert abs(got-a) <= 1e-8*abs(a), (name, got, a)               # the card
        # the central difference's exact value: its bias a^2 (7.6e-9 for the salt) is
        # resolved, the roundoff of k (about 1e-11 relative) is not
        assert abs(got-a/(1.0-a*a)) <= 1e-9*abs(a), (name, got)
        assert abs(got-a) >= 0.5*a*a*abs(a)
    assert abs(rc['k0']-1.0) <= 1e-12                                  # critical
    for name, a in zip(fb.CHANNEL_NAMES, alpha):
        t = rc['k_table'][name]
        assert abs(t['k_plus_1K']/rc['k0']-(1.0+a)) <= 1e-12
        assert abs(t['k_minus_1K']/rc['k0']-(1.0-a)) <= 1e-12
    return rc


@pytest.mark.parametrize('key', sorted(FIXTURES))
def test_ca14_uniform_dT_reactivity(key):
    rc = _check_alphas(csys(key))
    assert 'noise_sim.CellSystem' in rc['method']
    assert rc['record']['channel_derivatives_per_cm_K']['per_cell'] is True


RUNS_ENV = 'MSRNOISE_R4A_RUNS'
P6D_SET = Path('wp2_surrogate/2026-11-12/p6d/plane_sets/z_casmo-2')
P6D_SHA = '7f6f500556321837'          # F1: surrogate.npz sha256 prefix


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@functools.lru_cache(maxsize=None)
def _runs_root():
    """00runs holding the P6d set: MSRNOISE_R4A_RUNS, else this checkout's or
    the main checkout's (git rev-parse --git-common-dir, no GIT_* variable).
    Called inside tests only (P6 of test_path_probe)."""
    cands = []
    if os.environ.get(RUNS_ENV):
        cands.append(Path(os.environ[RUNS_ENV]))
    else:
        cands.append(ROOT/'00runs')
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT/common).resolve().parent
                cands.append(main/'00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_dir(c/P6D_SET) and readable_file(c/P6D_SET/'surrogate.npz'):
            return c
    return None


def p6d_set() -> sg.SurrogateSet:
    root = _runs_root()
    if root is None:
        pytest.skip('the P6d CASMO-2 plane set (00runs/wp2_surrogate/2026-11-12/p6d) is absent')
    d = root/P6D_SET
    sha = hashlib.sha256((d/'surrogate.npz').read_bytes()).hexdigest()
    assert sha.startswith(P6D_SHA), sha
    return sg.read(d)


@functools.lru_cache(maxsize=None)
def p6d_cells(m: int = 2):
    s = p6d_set()
    L = float(s.z_edges_cm[-1]-s.z_edges_cm[0])
    u = 170.027/9.4
    st = sg.flowing_state(s, m, u=u, loop_time_s=25.2-L/u)
    return ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name='p6d-m2')


def test_ca14_uniform_dT_reactivity_p6d_set():
    """The P6d CASMO-2 set at m = 2 with its primary flow map (u =
    170.027/9.4 cm/s, loop 25.2 s - L/u, r = 1): alphas within 1e-8 (and
    the exact central difference), k0 = 1. Needs the gitignored record."""
    c = p6d_cells(2)
    assert c.n == 376 and c.G == 2 and c.C == 6
    assert np.any(c.cell_values('nu_sigma_f') == 0)          # salt-free end slices
    assert c.critical_residual <= 1e-10
    _check_alphas(c, nodes=1)


# ===========================================================================
# CA1-5: refusals
# ===========================================================================

def _no_medium(fn, *args, **kw):
    with pytest.raises(ValueError) as e:
        fn(*args, **kw)
    msg = str(e.value)
    assert 'per-cell system' in msg and CARD in msg, msg
    return msg


def test_ca15_no_uniform_medium():
    c = csys('TS-1-F')
    for fn in (lambda: c.medium, lambda: c.group_values('nu_sigma_f'),
               lambda: c.group_values('sigma_a'), lambda: c['D']):
        msg = _no_medium(fn)
        assert 'no uniform medium' in msg
    with pytest.raises(ValueError):
        c.cell_values('u')
    assert not isinstance(c, ns.NoiseSystem)


def _refused(what: str, fn, *args, **kw):
    msg = _no_medium(fn, *args, **kw)
    assert f'{what} does not support a per-cell system' in msg, msg


def _ks_extra() -> dict:
    """The remaining keyword-only arguments of decay_heat.kernel_setup (None:
    the refusal comes first)."""
    import inspect
    from msrnoise import decay_heat as dh
    sig = inspect.signature(dh.kernel_setup)
    return {k: None for k, p in sig.parameters.items()
            if p.kind is p.KEYWORD_ONLY and p.default is p.empty
            and k not in ('nu', 'phi0', 'dnf', 'Pi0', 'partition')}


def test_ca15_static_state_and_noise_system_still_accepted():
    """The refusals act on a CellSystem only: time_domain.from_static_state
    of the same per-cell state, and from_noise_system of a NoiseSystem, are
    not refused for being per-cell."""
    from msrnoise import time_domain as td
    td.from_static_state(state('TS-1-F'))
    td.from_noise_system(fx.system_by_key(('tN1', 16)), base='fv_critical')


def test_ca15_decay_heat_refused_on_a_cell_system():
    from msrnoise import decay_heat as dh
    c = csys('TS-1-F')
    dec = dh.DecayHeat((dh.HeatFamily('f1', 0.0053, 0.041, 'fixed'),))
    th = thermal_model().thermal
    fm = fb.FeedbackModel(th, fb.ProductionChannels(TH['alpha_s'], TH['alpha_g']),
                          decay_heat=dec)
    for fn in (lambda: fb.kernel(c, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)],
                                 (1.0,)),
               lambda: fb.augmented_block(c, fm, 1.0), lambda: fb.thermal_block(c, fm, 1.0)):
        msg = _no_medium(fn)
        assert 'decay heat (FeedbackModel.decay_heat) on a per-cell system' in msg, msg


def test_ca15_derivative_channels_refused_in_feedback_paths():
    c = csys('TS-1-F')
    th = thermal_model().thermal
    fm = fb.FeedbackModel(th, fb.DerivativeChannels(sigma_a_salt_per_cm_K=1e-6))
    for fn in (lambda: fb.kernel(c, fm, [ns.absorption_mode('a')], [ns.Detector('d', groups=0)],
                                 (1.0,)),
               lambda: fb.reactivity_coefficients(c, fm), lambda: fb.thermal_block(c, fm, 1.0)):
        _refused('feedback.DerivativeChannels', fn)


def test_ca15_modal_and_fv2d_take_no_cell_system():
    """modal and fv2d take medium dicts: a CellSystem passed as one is
    refused (modal through the raising item access, naming the card; fv2d
    by its own medium check, which does not name the card: fv2d.py is
    bound to records and was not edited, reported)."""
    from msrnoise import fv2d, modal
    c = csys('TS-1-F')
    _no_medium(modal.modal_system, 10.0, c.mesh, c, [dict(p) for p in P3F], TAU,
               verified_band_rad_s=(0.1, 1.0))
    grid = fv2d.grid_xz(10.0, nx=2, z_mesh=c.mesh)
    with pytest.raises(ValueError, match='medium must be a flowing medium dict'):
        fv2d.system_2d(grid, None, 'loop', c, [dict(p) for p in P3F],
                       verified_band_rad_s=(0.1, 1.0))


def test_ca15_relative_unit_zero_in_every_cell_is_refused():
    """A relative amplitude of a group whose coefficient is 0 in every cell
    is refused; 0 in some cells (the reflector) is not."""
    a = arrays('TS-1-F', 40)
    st = state('TS-1-F')
    nu = st.nu_sigma_f_critical().copy()
    c = csys('TS-1-F')
    c0 = dataclasses.replace(c, nu_sigma_f=np.vstack([np.zeros(40), nu[1]]),
                             critical_residual=None)
    with pytest.raises(ValueError, match='every cell'):
        ns.fission_mode('f0', groups=0).terms[0].forcing(c0, 1.0)
    ns.fission_mode('f0', groups=0).terms[0].forcing(c, 1.0)          # zero in the reflector
    ns.fission_mode('f1', groups=(0.0, 1.0)).terms[0].forcing(c0, 1.0)
    with pytest.raises(ValueError, match='every cell'):
        ns.fission_mode('f01', groups=(1.0, 1.0)).terms[0].forcing(c0, 1.0)
    assert np.any(a['nu_sigma_f'][0] == 0)


def test_ca15_dataclass_checks():
    c = csys('TS-1-F')
    with pytest.raises(ValueError):
        dataclasses.replace(c, u=0.0)
    with pytest.raises(ValueError):
        dataclasses.replace(c, phi0=np.ones((2, 39)))
    with pytest.raises(ValueError):
        dataclasses.replace(c, phi0=np.ones((2, 40))*1j)
    with pytest.raises(ValueError):
        dataclasses.replace(c, faces=('vacuum', 'zero_flux'))
    with pytest.raises(ValueError):
        dataclasses.replace(c, scatter=np.ones((40, 2, 2)))
    with pytest.raises(ValueError):
        dataclasses.replace(c, return_fraction=1.5)
    with pytest.raises(ValueError):
        dataclasses.replace(c, loop_time_s=0.0)
    with pytest.raises(ValueError):
        dataclasses.replace(c, D=-c.cell_values('D'))
    with pytest.raises(ValueError):
        dataclasses.replace(c, nu_sigma_f=np.zeros((2, 40)))
    bad = c.cell_values('chi_prompt')
    bad[:, 5] = (0.5, 0.4)
    with pytest.raises(ValueError):
        dataclasses.replace(c, chi_prompt=bad)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.u = 1.0
    assert not c.phi0.flags.writeable and not c.cell_values('D').base is c.D


# ===========================================================================
# CA1-6: criticality and positivity
# ===========================================================================

def _off_state(key: str, eps: float):
    """The lambda-mode state of a fixture with its problem's nu_sigma_f
    multiplied by 1 + eps after the solve (the state no longer critical
    for its own block)."""
    st = state(key)
    prob = dict(st.problem)
    prob['nu_sigma_f'] = np.asarray(prob['nu_sigma_f'])*(1.0+eps)
    return dataclasses.replace(st, problem=prob)


@pytest.mark.parametrize('key', sorted(FIXTURES))
@pytest.mark.parametrize('eps', [1e-6, 1e-8])
def test_ca16_off_critical_state_refused(key, eps):
    with pytest.raises(ValueError, match='not critical') as e:
        ns.cell_system(_off_state(key, eps), verified_band_rad_s=(1e-3, 1e2))
    assert CARD in str(e.value)


@pytest.mark.parametrize('key', sorted(FIXTURES))
def test_ca16_near_critical_state_accepted(key):
    c = ns.cell_system(_off_state(key, 1e-11), verified_band_rad_s=(1e-3, 1e2))
    assert c.critical_residual <= 1e-10


@pytest.mark.parametrize('bad', [0.0, -1e-30, -0.5])
def test_ca16_nonpositive_phi0_refused(bad):
    st = state('TS-1-F')
    phi = np.array(st.phi0)
    phi[1, 7] = bad
    with pytest.raises(ValueError, match='not positive') as e:
        ns.cell_system(dataclasses.replace(st, phi0=phi), verified_band_rad_s=(1e-3, 1e2))
    assert CARD in str(e.value)


def test_ca16_state_inlet_and_faces_carried():
    """The loop time, return fraction and faces are the state's (a state
    with return fraction 0.5 and a reflecting right face): the system is
    critical for its own block, and the open block equals the test
    author's dense block."""
    c = csys('TS-1-Fc')
    assert (c.loop_time_s, c.return_fraction, c.faces) == (TAU, 0.5, ('zero_flux',
                                                                       'reflecting'))
    sd = ref_system('TS-1-Fc')
    for om in (0.0, 1.0):
        assert rel(c.block(om).toarray(), X.open_block(sd, om)) <= 4*EPS
    with pytest.raises(ValueError):
        ns.cell_system(dataclasses.replace(state('TS-1-F'), problem=dict(
            state('TS-1-F').problem, loop_time_s=None)), verified_band_rad_s=(1e-3, 1e2))
    with pytest.raises(ValueError, match='StaticState'):
        ns.cell_system(c, verified_band_rad_s=(1e-3, 1e2))


# ===========================================================================
# CA0-5 (R4a0): the backward-error arm of cell_system (OQ-12 (b))
# ===========================================================================

def test_ca05_bounds():
    assert ns.CELL_CRIT_RTOL == 1e-9
    assert ns.CELL_BACKWARD_RTOL == 2e-15


# the hand fixture: 1 group, cells [0, 1], [1, 2], [2, 3] cm (reflector,
# fuel, reflector), D 1/2, sigma_a 1/4, nu_sigma_f (0, 1/2, 0), zero-flux
# faces; one family beta 1/8, lambda 1/2, chi 1; u 1/4 cm/s, loop 1 s with
# return fraction 0 (no loop term); the state replaced by k = 2,
# phi0 = (1/2, 1, 3/4), C0 = (0, 3/8, 1/4): row C_0 is 0/0.
HAND_PHI = (0.5, 1.0, 0.75)
HAND_C = (0.0, 0.375, 0.25)
HAND_K = 2.0


def _hand_state():
    w = np.ones(3)
    st = sg.lambda_mode(Mesh1D(np.array([0.5, 1.5, 2.5]), w, 3.0), [[0.5]*3], [[1.0e5]*3],
                        [[0.25]*3], [[0.0, 0.5, 0.0]],
                        [dict(beta=[0.125], chi=[1.0], **{'lambda': 0.5})], u=0.25, groups=1,
                        left='zero_flux', right='zero_flux', loop_time_s=1.0,
                        return_fraction=0.0)
    return dataclasses.replace(st, k=HAND_K, phi0=np.array([HAND_PHI]),
                               C0=np.array([HAND_C]))


def _hand_rows():
    """A(0) of the hand fixture in exact arithmetic, from the FV equations
    (tests/fv_percell_ref.py docstring): neutron row i: (sigma_a + Lk) phi
    - lambda C_i - (1 - beta) nu_i/k phi_i; precursor row i: (lambda +
    u/dx) C_i - (u/dx) C_i-1 - beta nu_i/k phi_i (C_-1 = 0)."""
    F = Fraction
    D, sa, lam, beta, rate, k = F(1, 2), F(1, 4), F(1, 2), F(1, 8), F(1, 4), F(2)
    nu = (F(0), F(1, 2), F(0))
    cond = 2*D*D/(D+D)/1/1                     # interior faces: Dh / distance / width
    face = 2*D/1/1                             # zero-flux faces
    A = [[F(0)]*6 for _ in range(6)]
    Bk = [[F(0)]*6 for _ in range(6)]          # the fission part over k
    for i in range(3):
        A[i][i] = sa + (face if i in (0, 2) else 0) + cond*(2 if i == 1 else 1)
        if i > 0:
            A[i][i-1] = -cond
        if i < 2:
            A[i][i+1] = -cond
        A[i][3+i] = -lam
        Bk[i][i] = -(1-beta)*nu[i]/k
        A[3+i][3+i] = lam+rate
        if i > 0:
            A[3+i][3+i-1] = -rate
        Bk[3+i][i] = -beta*nu[i]/k
    return [[A[r][c]+Bk[r][c] for c in range(6)] for r in range(6)], Bk


def test_ca05_hand_fixture_exact(monkeypatch):
    """cw and the ratio of the hand fixture: the block is the exact one (so
    every entry is a dyadic double), and both measures equal their exact
    values within 1e-15 relative (cw 4/5 from row C_1; row C_0 is 0/0 and
    counts as 0), recorded by cell_system (the cw bound lifted to inf for
    the recording) and returned by surrogate._critical_measures."""
    rows, Bk = _hand_rows()
    x = [Fraction(v) for v in HAND_PHI+HAND_C]
    st = _hand_state()
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', float('inf'))
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    blk = c.block(0.0).toarray()
    assert np.all(blk.imag == 0)
    assert [[Fraction(float(v)) for v in r] for r in blk.real] == rows
    # exact values; the 0/0 row
    num = [abs(sum(a*b for a, b in zip(r, x))) for r in rows]
    den = [sum(abs(a)*abs(b) for a, b in zip(r, x)) for r in rows]
    assert num[3] == 0 and den[3] == 0
    cw = LR.cw_exact(rows, [float(v) for v in x])
    assert cw == Fraction(4, 5)
    fis = [abs(sum(-a*b for a, b in zip(r, x))) for r in Bk]
    ratio = max(num)/max(fis)
    assert c.critical_arm == 'backward_error'
    for got in (c.critical_backward_error,
                sg._critical_measures(c.block(0.0), c.block(0.0)-c.block(0.0), 1.0,
                                      np.array([float(v) for v in x]))[1]):
        assert abs(Fraction(got)/cw-1) <= Fraction(1, 10**15)
    assert abs(Fraction(c.critical_residual)/ratio-1) <= Fraction(1, 10**15)
    r_sg, cw_sg = LR.measures(c.block(0.0), np.zeros((6, 6)), HAND_K,
                              np.array([float(v) for v in x]))
    assert cw_sg == c.critical_backward_error


def _arm(st):
    return ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2)).critical_arm


FINE_N = 24000          # the ratio's floor at this mesh is about 5e-9 (n^2 growth)


@functools.lru_cache(maxsize=None)
def _fine_refined():
    case = LR.ts_case('TS-1-F', FINE_N)
    st = sg.lambda_mode(mesh_of(case['widths']), case['D'], case['v'], case['sigma_a'],
                        case['nu_sigma_f'], [dict(p) for p in case['precursors']],
                        **case['kwargs'], refine=1)
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    A0, B = LR.pencil(case['widths'], case['D'], case['sigma_a'], case['nu_sigma_f'],
                      case['kwargs']['chi_prompt'], case['kwargs']['scatter'],
                      case['precursors'], u=case['kwargs']['u'], left='zero_flux',
                      right='zero_flux', loop_time_s=TAU, return_fraction=1.0,
                      centers=case['centers'])
    return st, c, B


def _bumped(rel_bump: float):
    """The refined TS-1-F state at n = FINE_N with its largest fast flux
    entry multiplied by 1 + rel_bump; (state, ratio, cw) by the test's own
    measures (cell_system's block of the unbumped state, the same matrix,
    and the test author's B)."""
    st, c, B = _fine_refined()
    phi = np.array(st.phi0)
    i = int(np.argmax(phi[0]))
    phi[0, i] *= 1.0+rel_bump
    bumped = dataclasses.replace(st, phi0=phi)
    x = np.concatenate([phi.ravel(), np.asarray(st.C0).ravel()])
    ratio, cw = LR.measures(c.block(0.0), B, st.k, x)
    return bumped, ratio, cw


def test_ca05_arm_both_and_ratio():
    st = sg.lambda_mode(mesh_of(LR.ts_case('TS-1-F', 40)['widths']),
                        *[LR.ts_case('TS-1-F', 40)[k] for k in ('D', 'v', 'sigma_a',
                                                               'nu_sigma_f')],
                        [dict(p) for p in LR.ts_case('TS-1-F', 40)['precursors']],
                        **LR.ts_case('TS-1-F', 40)['kwargs'], refine=1)
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    assert c.critical_arm == 'both' and c.critical_backward_error <= 1e-15
    off = _off_state('TS-1-F', 1e-11)
    c = ns.cell_system(off, verified_band_rad_s=(1e-3, 1e2))
    assert c.critical_backward_error >= 1e-12 and c.critical_residual <= 1e-10
    assert c.critical_arm == 'ratio'


def test_ca05_arm_backward_error_alone():
    """The refined TS-1-F state at n = 24000 (ratio >= 3e-9, cw <= 5e-16 by
    the test's own measures) is accepted by the second arm alone."""
    _, c, _ = _fine_refined()
    _, ratio, cw = _bumped(0.0)
    assert ratio >= 3e-9 and cw <= 5e-16, (ratio, cw)
    assert c.critical_arm == 'backward_error'
    assert c.critical_residual > 1e-9 and c.critical_backward_error == cw


def test_ca05_backward_error_bound_is_2e15():
    """cw between 3e-15 and 1e-14 with the ratio >= 3e-9 is refused: the
    bound is 2e-15, not 2e-14."""
    bumped, ratio, cw = _bumped(1e-14)
    assert ratio >= 3e-9 and 3e-15 <= cw <= 1e-14, (ratio, cw)
    with pytest.raises(ValueError, match='not critical') as e:
        ns.cell_system(bumped, verified_band_rad_s=(1e-3, 1e2))
    msg = str(e.value)
    assert 'componentwise backward error' in msg and '2e-15' in msg and '1e-09' in msg
    assert CARD in msg


def test_ca05_describe_keys():
    c = csys('TS-1-F')
    d = c.describe()
    assert d['critical_backward_error'] == c.critical_backward_error
    assert d['critical_backward_error_rtol'] == 2e-15
    assert d['critical_arm'] == c.critical_arm
    assert d['critical_residual'] == c.critical_residual
    json.dumps(d, allow_nan=False)
    blank = dataclasses.replace(c, critical_residual=None, critical_backward_error=None,
                                critical_arm=None)
    assert blank.describe()['critical_arm'] is None


def test_ca05_bounds_are_inclusive(monkeypatch):
    """Both arms accept a measure equal to its bound (edges inclusive): the
    hand fixture with CELL_BACKWARD_RTOL set to its own cw (0.8), then with
    CELL_CRIT_RTOL set to its own ratio; one ulp below refuses."""
    st = _hand_state()
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', float('inf'))
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    cw, ratio = c.critical_backward_error, c.critical_residual
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', cw)
    assert ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2)).critical_arm == 'backward_error'
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', float(np.nextafter(cw, 0.0)))
    with pytest.raises(ValueError, match='not critical'):
        ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    monkeypatch.setattr(ns, 'CELL_CRIT_RTOL', ratio)
    assert ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2)).critical_arm == 'ratio'


def test_ca05_cw_denominator_takes_abs_x(monkeypatch):
    """REV-bffc4b6-02: the cw denominator is |A(0)| |x0| with |x0|, pinned on
    the hand fixture with a negative precursor entry C0_2 = -1/4 (cell_system
    checks only phi0 > 0) and, through surrogate._critical_measures, with a
    negative flux entry too; both equal their exact values within 1e-15."""
    rows, _ = _hand_rows()
    st = dataclasses.replace(_hand_state(), C0=np.array([[0.0, 0.375, -0.25]]))
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', float('inf'))
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    for x in ((0.5, 1.0, 0.75, 0.0, 0.375, -0.25), (0.5, -1.0, 0.75, 0.0, 0.375, -0.25)):
        exact = LR.cw_exact(rows, x)
        # x0 >= 0 would make |A| x and |A| |x| agree: the case is not vacuous
        signed = max((abs(sum(a*Fraction(v) for a, v in zip(r, x))) /
                      sum(abs(a)*Fraction(v) for a, v in zip(r, x)))
                     for r in rows if sum(abs(a)*Fraction(v) for a, v in zip(r, x)) > 0)
        assert signed != exact
        got = sg._critical_measures(c.block(0.0), c.block(0.0), HAND_K, np.array(x))[1]
        assert abs(Fraction(got)/exact-1) <= Fraction(1, 10**15), (x, got, exact)
        if x[1] > 0:
            assert abs(Fraction(c.critical_backward_error)/exact-1) <= Fraction(1, 10**15)
