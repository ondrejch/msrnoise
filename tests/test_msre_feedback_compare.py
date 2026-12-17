"""TASK-20261027-03 P5c: the comparison of the 1-D MSRE model with the
published MSRE frequency responses (``scripts/msre_feedback_compare.py``,
``configs/feedback/msre_235u.yaml``, ``msre_233u.yaml``).

Covers, from the card (P5 addendum "The 1-D MSRE model", "Readings"; P5c
"Tests"):

* config refusals (unknown and missing keys, unsigned exponents, the fixed
  model choices) and the shipped configs against the card's values (E1
  Table I, PF6, PF9, PF13);
* the derived model: u, v = 1/(Lambda nu_sigma_f), beta_i = beta_T y_i/sum y,
  Wc, M_f, M_g, hA, the per-K coefficients (x 1.8), re-derived here; lambda_i
  and y_i re-read from the ENDF/B-VII.1 h5 files when present (skip
  otherwise);
* the reading functions on synthetic curves with known answers: a
  second-order resonance (R2 peak, parabola refinement, window, ties; R4's
  T_d), a notch (R3 dip and ratio), power laws (R5, R4's slope term), the
  phase wrap at +-180 deg, the bands, R1 consistency and its exclusions, E3's
  source value and uncertainty, the no-substitution rule (an interval walk
  or interpolation that needs an ambiguous node is unavailable);
* the reactivity input rho_A (central differences of k, with a stand-in k);
* physics at 64 cells, in-process on a few frequencies: the static
  zero-power system against the point-kinetics transfer function in closed
  form, the flowing system's rho_A, beta_circ, Delta rho_circ, omega_T, the
  power transfer and the S4 direct term, V4 and V6 judging;
* exit codes, a 64-cell smoke of ``run --only`` (child process) with its
  record keys and pins, and ``summary`` on smoke records with a V6
  exclusion;
* the records of record (gitignored ``00runs/``, skipped when absent):
  ``summary`` of the M = 4096 run equal to the stored one (bit for bit on
  the native kernel; floats within 1e-10 relative under a forced
  ``OPENBLAS_CORETYPE``, where ``numpy.polyfit`` differs in the last bits),
  R6 against the closed form, beta_circ and the R2/R3 model readings
  re-derived from the npz arrays.

Record root: ``MSRNOISE_MSRE_P5C_RUNS`` (a directory holding
``feedback/2026-11-09/...``), else ``00runs`` of this checkout or of the
main worktree of a linked one.  No path probe runs at import.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_feedback_compare.py'
CFG_DIR = ROOT / 'configs' / 'feedback'
DIG_DIR = CFG_DIR / 'msre_digitized'
CFG = {'235U': CFG_DIR / 'msre_235u.yaml', '233U': CFG_DIR / 'msre_233u.yaml'}
RUNS_ENV = 'MSRNOISE_MSRE_P5C_RUNS'
RECORD_DATE = Path('feedback') / '2026-11-09'
RECORD_COMMIT = '216773081434bd99fbce07f0c7eeaedfc0a86047'
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')

# --- the card's values (P5 addendum; E1 Table I; PF6, PF9, PF10, PF13) -------
L_CM = 170.027
TRANSIT_S = 8.46
LOOP_S = 16.73
NSF = 1.0e-2
LAMBDA_GEN = {'235U': 2.4e-4, '233U': 4.0e-4}
BETA_T = {'235U': 0.00666, '233U': 0.0029}
PF9_LAMBDA = {'235U': (0.013336, 0.032739, 0.12078, 0.30278, 0.84949, 2.853),
              '233U': (0.012911, 0.034738, 0.11928, 0.28617, 0.7877, 2.4417)}
PF9_YIELDS = {'235U': (5.548697507304625e-4, 2.864066899610035e-3, 2.7342870801430616e-3,
                       6.130497204574581e-3, 2.513417297012594e-3, 1.052861767929265e-3),
              '233U': (6.359000137950007e-4, 1.6963272448163621e-3, 1.3182397659119883e-3,
                       2.6014982500749124e-3, 8.454256222712812e-4, 3.0260910313045515e-4)}
PF9_SHA = {'235U': 'c2f071a2cf180c5f73bb4f054eb30a6e29b1fc963d69720e7560e32eee91b4eb',
           '233U': '6f0f13c83916f3dddef9ffa3c51ba9c0aa84daf6311eb3b88b12e30e33a129d0'}
ALPHA_PER_K = {'235U': (-8.712e-5, -6.66e-5), '233U': (-1.1034e-4, -5.814e-5)}
ALPHA_S3_PER_K = (-7.38e-5, -7.2e-5)
PDF_SHA = {'NAT_MSREdynamicsAnalysis.pdf':
           '9fddba9dd713481bcd1541b1d2410ea86e7c1570a6acec90b9155bf302d7a471',
           'NAT_MSREdynamicsTesting.pdf':
           'bce9fb798f4283f7239685a0d49529e9f8e7c8f0a23e331cd54a31c9ad75fff2',
           'ORNL-TM-2823.pdf':
           '058b16ababca2b1773be851ac00e7b291e1e3df354f4c0430d04dbdea48f392a'}
PERIOD_SET = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 8.0, 10.0, 20.0)


def _load_script():
    name = 'msre_feedback_compare_p5c_under_test'
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


MC = _load_script()


def _clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


@contextlib.contextmanager
def _env_guard():
    """In-process ``run`` sets the six thread variables to 1 in os.environ
    (its worker initializer): restore them afterwards."""
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _main(argv) -> int:
    with _env_guard():
        return MC.main([str(a) for a in argv])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def _cfg(fuel: str) -> dict:
    return MC.load_config(CFG[fuel])


# =============================================================================
# configs: the card's values and the refusals
# =============================================================================
@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_shipped_configs_carry_the_card_values(fuel):
    cfg = _cfg(fuel)['cfg']
    assert cfg['fuel'] == fuel and cfg['format'] == 'msrnoise-msre-model/1'
    g, f, n, d, t = (cfg['geometry'], cfg['flow'], cfg['neutronics'], cfg['delayed'],
                     cfg['thermal'])
    assert (g['length_cm'], g['left'], g['right'], g['cells']) == (L_CM, 'zero_flux',
                                                                     'zero_flux', 1024)
    assert (f['core_transit_s'], f['loop_time_s'], f['return_fraction']) == (TRANSIT_S, LOOP_S,
                                                                              1.0)
    assert (n['D_cm'], n['nu_sigma_f_per_cm'], n['generation_time_s']) == (1.0, NSF,
                                                                           LAMBDA_GEN[fuel])
    assert d['beta_total'] == BETA_T[fuel] and d['h5_sha256'] == PF9_SHA[fuel]
    assert tuple(d['yields']) == PF9_YIELDS[fuel]
    np.testing.assert_allclose(d['decay_constants_per_s'], PF9_LAMBDA[fuel], rtol=1e-12)
    assert (t['core_rise_F'], t['core_rise_power_MW']) == (40.0, 8.0)
    assert (t['graphite_heat_capacity_MW_s_per_F'], t['conductance_MW_per_F'],
            t['salt_power_fraction'], t['salt_heat_capacity_literal_MW_s_per_F']) == (
        3.58, 2.0e-2, 0.934, 4.19)
    assert t['loop_return_fractions_T'] == [0.0, 0.5, 1.0] and t['nodes'] == 'cells'
    per_f = (cfg['channels']['alpha_salt_per_F'], cfg['channels']['alpha_graphite_per_F'])
    np.testing.assert_allclose(np.array(per_f)*1.8, ALPHA_PER_K[fuel], rtol=1e-12)
    assert cfg['powers_MW'] == [0.0, 1.0, 5.0, 8.0] and cfg['stagnant']['cells'] == 64
    if fuel == '235U':
        assert tuple(cfg['period_powers_MW']) == PERIOD_SET
        s3 = cfg['sensitivities']['s3_channels']
        np.testing.assert_allclose(np.array([s3['alpha_salt_per_F'],
                                             s3['alpha_graphite_per_F']])*1.8, ALPHA_S3_PER_K,
                                   rtol=1e-12)
        assert cfg['sensitivities']['s5_D_cm'] == [0.5, 2.0]
    else:
        assert cfg['period_powers_MW'] is None
        assert cfg['sensitivities'] == {'s3_channels': None, 's5_D_cm': None}
    assert _cfg(fuel)['sha256'] == _sha(CFG[fuel])
    assert _cfg(fuel)['path'] == f'configs/feedback/msre_{fuel[:3]}u.yaml'


def _raw(fuel='235U') -> dict:
    return yaml.safe_load(CFG[fuel].read_text(encoding='utf-8'))


def _write(tmp_path, d, name='c.yaml') -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    return p


REFUSALS = {
    'unknown top key': (lambda d: d.update(extra=1), 'unknown keys'),
    'missing top key': (lambda d: d.pop('stagnant'), 'missing keys'),
    'unknown nested key': (lambda d: d['geometry'].update(width_cm=1.0), 'unknown keys'),
    'missing nested key': (lambda d: d['delayed'].pop('beta_total'), 'missing keys'),
    'format': (lambda d: d.update(format='msrnoise-msre-model/2'), 'format'),
    'fuel': (lambda d: d.update(fuel='239Pu'), 'fuel'),
    'reflecting face': (lambda d: d['geometry'].update(left='reflecting'), 'zero_flux'),
    'cells not the V5 start': (lambda d: d['geometry'].update(cells=2048), 'cells'),
    'cells a bool': (lambda d: d['geometry'].update(cells=True), 'cells'),
    'return fraction > 1': (lambda d: d['flow'].update(return_fraction=1.5), 'return_fraction'),
    'negative transit': (lambda d: d['flow'].update(core_transit_s=-8.46), '> 0'),
    'yields length': (lambda d: d['delayed']['yields'].pop(), 'one yield per decay'),
    'beta_total >= 1': (lambda d: d['delayed'].update(beta_total=1.0), 'beta_total'),
    'negative lambda': (lambda d: d['delayed']['decay_constants_per_s'].__setitem__(0, -0.01),
                        '> 0'),
    'h5 sha256 upper case': (lambda d: d['delayed'].update(h5_sha256=PF9_SHA['235U'].upper()),
                             'h5_sha256'),
    'r_T set': (lambda d: d['thermal'].update(loop_return_fractions_T=[0.0, 0.5]),
                'loop_return_fractions_T'),
    'nodes': (lambda d: d['thermal'].update(nodes=1), 'nodes'),
    'gamma > 1': (lambda d: d['thermal'].update(salt_power_fraction=1.2), 'salt_power_fraction'),
    'powers': (lambda d: d.update(powers_MW=[0.0, 1.0, 8.0]), 'powers_MW'),
    'period powers order': (lambda d: d.update(period_powers_MW=[1.0, 0.5]), 'increasing'),
    'digitized path': (lambda d: d.update(digitized=['../e1_fig08.yaml']), 'digitized'),
    'r0 source key': (lambda d: d['r0_sources'][0].pop('locator'), 'missing keys'),
    's3 key': (lambda d: d['sensitivities']['s3_channels'].update(alpha_x_per_F=1.0),
               'unknown keys'),
    'number as text': (lambda d: d['neutronics'].update(D_cm='1.0'), 'a number is required'),
    'stagnant cells': (lambda d: d['stagnant'].update(cells=1), 'stagnant.cells'),
}


def test_a_rewritten_shipped_config_loads(tmp_path):
    """Control for the refusals below: the shipped dict, dumped again, loads."""
    lc = MC.load_config(_write(tmp_path, _raw()))
    assert lc['cfg']['fuel'] == '235U'


@pytest.mark.parametrize('case', sorted(REFUSALS))
def test_config_refusals(case, tmp_path):
    fn, msg = REFUSALS[case]
    d = _raw()
    fn(d)
    with pytest.raises(MC.UsageError, match=msg):
        MC.load_config(_write(tmp_path, d))


def test_unsigned_exponent_is_refused(tmp_path):
    """PyYAML reads ``6.66e3`` as a string: the config must write signed
    exponents and the loader names the rule."""
    text = CFG['235U'].read_text(encoding='utf-8')
    assert 'beta_total: 6.66e-3' in text
    p = tmp_path / 'u.yaml'
    p.write_text(text.replace('beta_total: 6.66e-3', 'beta_total: 6.66e3'), encoding='utf-8')
    with pytest.raises(MC.UsageError, match='signed'):
        MC.load_config(p)


def test_unreadable_and_non_yaml_configs_are_refused(tmp_path):
    with pytest.raises(MC.UsageError, match='unreadable'):
        MC.load_config(tmp_path / 'missing.yaml')
    p = tmp_path / 'bad.yaml'
    p.write_text('a: [1, 2\n', encoding='utf-8')
    with pytest.raises(MC.UsageError, match='not YAML'):
        MC.load_config(p)


# =============================================================================
# the derived model (V7 values) and the ENDF data
# =============================================================================
@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_derived_model_values(fuel):
    dm = MC.derived_model(_cfg(fuel)['cfg'])
    assert dm['u_cm_s'] == pytest.approx(20.0977541, rel=1e-8)            # PF13
    assert dm['u_cm_s'] == pytest.approx(L_CM/TRANSIT_S, rel=1e-15)
    assert dm['v_cm_s'] == pytest.approx(1.0/(LAMBDA_GEN[fuel]*NSF), rel=1e-14)
    y = PF9_YIELDS[fuel]
    beta = [BETA_T[fuel]*yi/math.fsum(y) for yi in y]
    np.testing.assert_allclose(dm['beta'], beta, rtol=1e-14)
    np.testing.assert_allclose(dm['relative_yields'], [yi/math.fsum(y) for yi in y], rtol=1e-14)
    assert dm['beta_total'] == pytest.approx(BETA_T[fuel], rel=1e-14)
    np.testing.assert_allclose(dm['decay_constants_per_s'], PF9_LAMBDA[fuel], rtol=1e-12)
    assert dm['core_rise_K'] == pytest.approx(22.2222222222, rel=1e-10)
    assert dm['Wc_W_per_K'] == pytest.approx(3.6e5, rel=1e-12)
    assert dm['salt_heat_capacity_J_per_K'] == pytest.approx(3.0456e6, rel=1e-12)
    assert dm['salt_heat_capacity_literal_J_per_K'] == pytest.approx(7.542e6, rel=1e-12)
    assert dm['Wc_literal_W_per_K'] == pytest.approx(8.915e5, rel=1e-4)
    assert dm['core_rise_literal_K_at_8MW'] == pytest.approx(8.97, rel=1e-3)
    assert dm['graphite_heat_capacity_J_per_K'] == pytest.approx(6.444e6, rel=1e-12)
    assert dm['conductance_W_per_K'] == pytest.approx(3.6e4, rel=1e-12)
    assert dm['thermal_time_constant_s'] == pytest.approx(179.0, rel=1e-12)
    assert dm['salt_power_fraction'] == 0.934
    a = dm['alpha_per_K']
    assert (a['salt'], a['graphite']) == pytest.approx(ALPHA_PER_K[fuel], rel=1e-12)
    if fuel == '235U':
        s3 = dm['alpha_s3_per_K']
        assert (s3['salt'], s3['graphite']) == pytest.approx(ALPHA_S3_PER_K, rel=1e-12)
    else:
        assert dm['alpha_s3_per_K'] is None
    assert dm['loop_dip_reference_rad_s'] == pytest.approx(0.2494, abs=1e-4)
    assert MC.derived_model(_cfg(fuel)['cfg'], D_cm=2.0)['D_cm'] == 2.0


def test_thermal_model_and_channels_primary_and_sensitivities():
    dm = MC.derived_model(_cfg('235U')['cfg'])
    tm = MC.thermal_model(dm, 8.0, 0.5)
    assert tm.power_W == 8.0e6 and tm.loop_return_fraction_T == 0.5 and tm.nodes == 'cells'
    assert tm.salt_heat_capacity_J_per_K == pytest.approx(3.0456e6, rel=1e-12)
    assert tm.graphite_heat_capacity_J_per_K == pytest.approx(6.444e6, rel=1e-12)
    assert tm.conductance_W_per_K == pytest.approx(3.6e4, rel=1e-12)
    assert tm.salt_power_fraction == 0.934
    lit = MC.thermal_model(dm, 8.0, 0.5, literal_mf=True, nodes=1)
    assert lit.salt_heat_capacity_J_per_K == pytest.approx(7.542e6, rel=1e-12)
    assert lit.nodes == 1
    for which, want in (('primary', ALPHA_PER_K['235U']), ('s3', ALPHA_S3_PER_K)):
        ch = MC.channels(dm, which)
        assert (ch.alpha_salt_per_K, ch.alpha_graphite_per_K) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_delayed_data_re_read_from_the_endf_h5(fuel):
    """lambda_i (attribute decay_rate) and y_i (dataset yield, first energy
    point) of product_1..6 of reaction 018 equal the config; the file's
    sha256 equals the pin (skips without the file or h5py)."""
    d = _cfg(fuel)['cfg']['delayed']
    path = Path(d['h5_path'])
    if not readable_file(path):
        pytest.skip(f'{path} absent')
    h5py = pytest.importorskip('h5py')
    assert _sha(path) == PF9_SHA[fuel]
    nuc = 'U235' if fuel == '235U' else 'U233'
    lam, yld = [], []
    with h5py.File(path, 'r') as f:
        for i in range(1, 7):
            g = f[f'/{nuc}/reactions/reaction_018/product_{i}']
            assert g.attrs['emission_mode'] == b'delayed'
            lam.append(float(g.attrs['decay_rate']))
            y = g['yield']
            assert y.attrs['type'] == b'Tabulated1D'
            assert y[0, 0] == pytest.approx(1.0e-5, rel=1e-12)
            yld.append(float(y[1, 0]))
    assert lam == list(d['decay_constants_per_s'])
    assert yld == list(d['yields'])
    status = MC._h5_status(_cfg(fuel)['cfg'])
    assert status['status'] == 'match' and status['sha256'] == PF9_SHA[fuel]


def test_h5_status_absent_and_mismatch(tmp_path):
    cfg = json.loads(json.dumps(_cfg('235U')['cfg']))
    cfg['delayed']['h5_path'] = str(tmp_path / 'none.h5')
    assert MC._h5_status(cfg)['status'] == 'absent'
    p = tmp_path / 'x.h5'
    p.write_bytes(b'not the file')
    cfg['delayed']['h5_path'] = str(p)
    assert MC._h5_status(cfg)['status'] == 'mismatch'


def _h5_cfg(path, sha):
    cfg = json.loads(json.dumps(_cfg('235U')['cfg']))
    cfg['delayed']['h5_path'] = str(path)
    cfg['delayed']['h5_sha256'] = sha
    return cfg


def _restoring_chmod(request, path, mode):
    """chmod now; the finalizer restores 0o755 (directory) or 0o644 (file)."""
    path = Path(path)
    restore = 0o755 if path.is_dir() else 0o644
    request.addfinalizer(lambda: os.chmod(path, restore))
    os.chmod(path, mode)


def test_h5_status_match_mismatch_absent_records(tmp_path):
    """A readable file is 'match' or 'mismatch' with its own sha256 in the
    record, never 'unreadable' (the OSError catch covers stat and read only);
    a missing file is 'absent' with no errno."""
    p = tmp_path / 'x.h5'
    p.write_bytes(b'some bytes')
    sha = hashlib.sha256(b'some bytes').hexdigest()
    r = MC._h5_status(_h5_cfg(p, sha))
    assert r == dict(path=str(p), status='match', expected_sha256=sha, sha256=sha)
    other = '0' * 64
    r = MC._h5_status(_h5_cfg(p, other))
    assert r == dict(path=str(p), status='mismatch', expected_sha256=other, sha256=sha)
    r = MC._h5_status(_h5_cfg(tmp_path / 'none.h5', other))
    assert r == dict(path=str(tmp_path / 'none.h5'), status='absent', expected_sha256=other)


@pytest.mark.skipif(os.geteuid() == 0, reason='chmod has no effect for root')
@pytest.mark.parametrize('where', ['file', 'parent_dir'])
def test_h5_status_unreadable_records_errno(tmp_path, request, where):
    """A file the running user cannot read (mode 000 on the file: the stat
    works, the open raises; mode 000 on its directory: the stat raises) is
    'unreadable' with errno EACCES and its strerror, not 'absent', and not
    an exception that ends the run with exit 2."""
    import errno
    d = tmp_path / 'data'
    d.mkdir()
    p = d / 'U235.h5'
    p.write_bytes(b'payload')
    sha = hashlib.sha256(b'payload').hexdigest()
    cfg = _h5_cfg(p, sha)
    assert MC._h5_status(cfg)['status'] == 'match'
    _restoring_chmod(request, p if where == 'file' else d, 0o000)
    r = MC._h5_status(cfg)
    if where == 'parent_dir' and sys.version_info >= (3, 14):
        # Python 3.14's Path.exists is os.path.exists: any OSError reads as "not there", so
        # the stat that fails with EACCES gives 'absent' where 3.12 raises it (owner ruling
        # 2026-12-04, TASK-20261204-04 F4: the pinned script stays; V1 accepts both words).
        assert r == dict(path=str(p), status='absent', expected_sha256=sha)
        return
    assert r['status'] == 'unreadable'
    assert r['errno'] == errno.EACCES
    assert r['strerror'] == os.strerror(errno.EACCES) and r['strerror']
    assert r['path'] == str(p) and r['expected_sha256'] == sha
    assert 'sha256' not in r
    json.dumps(r)                                   # a manifest-ready record


@pytest.mark.parametrize('how', ['enotdir', 'eloop'])
def test_h5_status_enotdir_and_eloop_read_as_absent(tmp_path, how):
    """3.12's Path.exists ignores ENOENT, ENOTDIR, EBADF and ELOOP, and 3.14's ignores every
    OSError: on both, a path through a regular file or a symlink loop is 'absent' with no
    errno, never 'unreadable' and never an exception."""
    other = '0' * 64
    if how == 'enotdir':
        f = tmp_path / 'file'
        f.write_bytes(b'x')
        p = f / 'U235.h5'
    else:
        a, b = tmp_path / 'a', tmp_path / 'b'
        a.symlink_to(b)
        b.symlink_to(a)
        p = a / 'U235.h5'
    r = MC._h5_status(_h5_cfg(p, other))
    assert r == dict(path=str(p), status='absent', expected_sha256=other)


def test_h5_status_directory_is_unreadable_not_mismatch(tmp_path):
    """Any OSError other than "not found" reads as unreadable: a directory at
    the pin's path (it exists and cannot be hashed)."""
    import errno
    d = tmp_path / 'U235.h5'
    d.mkdir()
    r = MC._h5_status(_h5_cfg(d, '0' * 64))
    assert r['status'] == 'unreadable' and r['errno'] == errno.EISDIR
    assert isinstance(r['strerror'], str) and r['strerror']


def test_h5_accepted_statuses_constant():
    assert set(MC.H5_ACCEPTED_STATUSES) == {'match', 'absent', 'unreadable'}
    assert 'mismatch' not in MC.H5_ACCEPTED_STATUSES


# =============================================================================
# the plan (run matrix) and the grids
# =============================================================================
def _yaml(name):
    return yaml.safe_load((DIG_DIR / name).read_text(encoding='utf-8'))


def _curves(fuel):
    return [c for n in _cfg(fuel)['cfg']['digitized']
            for c in MC.source_curves(MC.load_digitized(n))]


def test_plan_is_the_card_matrix():
    cfgs = {f: _cfg(f) for f in ('235U', '233U')}
    units = MC.plan(cfgs, {f: _curves(f) for f in cfgs}, 4096)
    fig12 = sorted({float(p['power']) for ps in _yaml('e2_fig12.yaml')['panels'][0]['point_sets']
                    for p in ps['points']})
    m2_powers = sorted(set(PERIOD_SET) | set(fig12))
    assert len(m2_powers) == 18
    by = {}
    for u in units:
        by.setdefault((u.series, u.fuel), []).append(u)
    count = {k: len(v) for k, v in by.items()}
    for fuel in ('235U', '233U'):
        assert count[('sys', fuel)] == 2 + (2 if fuel == '235U' else 0)
        assert count[('v6', fuel)] == 2
        assert count[('m1', fuel)] == 2*(1 + 3*3)              # P = 0 once, 3 P x 3 r_T
        assert count[('r6', fuel)] == 1
        assert count[('s1', fuel)] == count[('s2', fuel)] == 9
        assert count[('s4', fuel)] == 4
    assert count[('m2', '235U')] == 2*3*len(m2_powers) and ('m2', '233U') not in count
    assert count[('s3', '235U')] == 9 and ('s3', '233U') not in count
    assert count[('s5', '235U')] == 4 and ('s5', '233U') not in count
    assert len(units) == 217
    for u in units:
        assert u.literal_mf == (u.series == 's2')
        assert u.nodes == (1 if u.series == 's1' else 'cells')
        assert u.channels == ('s3' if u.series == 's3' else 'primary')
        assert u.mode == ('fission' if u.series == 's4' else 'absorption')
        assert u.grid == ('G2' if u.series == 'm2' else 'G1')
        if u.series in ('s4', 's5'):
            assert u.r_T == 0.5
        if u.series == 's5':
            assert u.D_cm in (0.5, 2.0)
        if u.series in ('m1', 'm2', 'sys', 'v6'):
            assert u.n in (4096, 2048)
        elif u.series == 'r6':
            assert u.n == 64
        else:
            assert u.n == 4096
    m2 = sorted({u.power_MW for u in by[('m2', '235U')]})
    assert m2 == pytest.approx(m2_powers, rel=0, abs=0)


def test_grid_merges_only_roundoff_level_duplicates():
    base = np.logspace(-3, 1, 401)
    w_new = 0.0123
    w_dup_base = base[100]*(1 + 5e-10)
    w_far = base[100]*(1 + 1e-6)
    omega, is_base = MC.grid(MC.G1_SPEC, [w_new, w_dup_base, w_far, w_new*(1 + 3e-10)])
    assert omega.size == 403 and int(is_base.sum()) == 401
    assert np.all(np.diff(omega) > 0)
    assert np.array_equal(omega[is_base], base)
    assert set(omega[~is_base]) == {w_new, w_far}
    assert MC._match(omega, w_dup_base) == int(np.flatnonzero(omega == base[100])[0])
    with pytest.raises(KeyError):
        MC._match(omega, 0.5*(base[3] + base[4]))


@pytest.mark.parametrize('fuel,power,figs', [
    ('235U', 8.0, ('e1_fig08.yaml', 'e2_fig13.yaml')),
    ('235U', 0.0, ('e1_fig08.yaml',)),
    ('233U', 8.0, ('e1_fig14.yaml', 'e2_fig14.yaml')),
    ('233U', 5.0, ('e1_fig14.yaml',)),
])
def test_g1_holds_every_digitized_frequency_of_the_run(fuel, power, figs):
    """MI22: R1 and R2/R3 never interpolate the model, so every digitized
    frequency (nodes, points, extremum reads; E3 at 233U 8 MW) of the run's
    curves is a grid point within 1e-9 relative (read from the YAML here)."""
    want = []
    for name in figs:
        d = _yaml(name)
        for p in d['panels']:
            for c in p.get('curves', []):
                if c['fuel'] == fuel and c['power_MW'] == power:
                    want += [n['omega'] for n in c['reading']['nodes']]
                    want += [e['omega'] for e in c['reading'].get('extrema', [])]
            for s in p.get('point_sets', []):
                if s['fuel'] == fuel and s['power_MW'] == power:
                    want += [q['omega'] for q in s['points']]
    if fuel == '233U' and power == 8.0:
        want += [0.016491, 0.49474, 0.98947]
    assert len(want) > 20
    u = MC.Unit('x', 'ker', 'm1', fuel, 64, 'M', power_MW=power, r_T=0.5)
    cfgfuel = _cfg(fuel)['cfg']
    digs = [MC.load_digitized(n) for n in cfgfuel['digitized']]
    curves = [c for d in digs for c in MC.source_curves(d)]
    e3 = [t for d in digs for t in MC.e3_source(d)]
    omega, is_base = MC.unit_grid(u, curves, e3)
    assert int(is_base.sum()) == 401
    for w in want:
        assert np.min(np.abs(omega - w))/w <= 1e-9, w
    if fuel == '233U' and power == 5.0:
        assert np.min(np.abs(omega - 0.016491))/0.016491 > 1e-6      # E3 is 8 MW only
    g2, b2 = MC.unit_grid(MC.Unit('y', 'ker', 'm2', fuel, 64, 'M', power_MW=1.0, r_T=0.5,
                                  grid='G2'), curves, e3)
    np.testing.assert_array_equal(g2, np.logspace(-4, math.log10(0.15), 201))


# =============================================================================
# phase, bands
# =============================================================================
def test_phase_wrap_is_minus_180_exclusive_plus_180_inclusive():
    """MI3, MR1."""
    w = MC.wrap_deg(np.array([-180.0, 180.0, 540.0, -540.0, 190.0, -190.0, 0.0, 359.0]))
    np.testing.assert_array_equal(w, [180.0, 180.0, 180.0, 180.0, -170.0, 170.0, 0.0, -1.0])
    z = np.array([-1 + 0j, complex(-1.0, -0.0), 1j, -1j, 1 + 1j, np.exp(1j*np.radians(-120.0))])
    p = MC.phase_deg(z)
    np.testing.assert_allclose(p, [180.0, 180.0, 90.0, -90.0, 45.0, -120.0], atol=1e-12)
    assert p[0] == 180.0 and p[1] == 180.0       # exp(+i omega t): arg z, never arg conj(z)


@pytest.mark.parametrize('w,band', [
    (1.0e-3, 'B1'), (1.9999e-2, 'B1'), (2.0e-2, 'B2'), (0.1499999, 'B2'), (0.15, 'B3'),
    (0.40, 'B3'), (0.4000001, 'B4'), (10.0, 'B4'), (0.9999e-3, None), (10.0001, None)])
def test_band_edges(w, band):
    """MI1: B1 [1e-3, 2e-2), B2 [2e-2, 0.15), B3 [0.15, 0.40], B4 (0.40, 10]."""
    assert MC.band_of(w) == band


# =============================================================================
# R2 / R4: second-order resonance
# =============================================================================
def _second_order(omega, wn, zeta, gain=1.0):
    r = omega/wn
    return gain/np.abs(1 - r**2 + 2j*zeta*r)


def _true_peak(fun, lo, hi):
    """Arg max of fun on [lo, hi] by a dense log scan refined twice."""
    x = np.logspace(math.log10(lo), math.log10(hi), 20001)
    for _ in range(3):
        i = int(np.argmax(fun(x)))
        a, b = x[max(i - 2, 0)], x[min(i + 2, x.size - 1)]
        x = np.logspace(math.log10(a), math.log10(b), 20001)
    return float(x[int(np.argmax(fun(x)))])


def test_r2_peak_second_order_resonance_refined_and_windowed():
    """MR6 (window), MI4 (parabola): a resonance whose true peak lies half
    way between G1 points, beside a higher resonance at 1 rad/s outside the
    R2 window [1e-3, 0.15]."""
    zeta = 0.2
    wpk_true = 10**-1.315                          # between G1 points -1.32 and -1.31
    wn = wpk_true/math.sqrt(1 - 2*zeta**2)

    def mag_fn(w):
        return _second_order(w, wn, zeta, 100.0) + _second_order(w, 1.0, 1.0e-3, 1.0)

    omega = np.logspace(-3, 1, 401)
    mag = mag_fn(omega)
    assert omega[np.argmax(mag)] > 0.15            # the global maximum is outside the window
    pk = MC.model_peak(omega, mag)
    assert pk['status'] == 'peak'
    truth = _true_peak(mag_fn, 0.02, 0.1)
    assert abs(math.log10(truth/wpk_true)) < 1e-4  # the added resonance barely moves it
    assert abs(math.log10(pk['omega']/truth)) < 2e-4
    assert abs(math.log10(pk['omega_grid']/truth)) > 4e-3   # the raw arg max is off
    i = pk['index']
    c = np.polyfit(np.log10(omega[i - 1:i + 2]), np.log10(mag[i - 1:i + 2]), 2)
    assert pk['omega'] == pytest.approx(10**(-c[1]/(2*c[0])), rel=1e-9)
    assert MC.period_minutes(pk['omega']) == pytest.approx(2*math.pi/pk['omega']/60.0, rel=1e-15)


def test_period_minutes_known_values():
    """MI7: T = 2 pi/omega in minutes."""
    assert MC.period_minutes(2*math.pi/60.0) == pytest.approx(1.0, rel=1e-15)
    assert MC.period_minutes(2*math.pi/600.0) == pytest.approx(10.0, rel=1e-15)


def test_r2_ties_take_the_lower_frequency_and_window_ends_are_no_peak():
    """MI5: a maximum within 1e-6 relative of the top at a lower omega wins;
    an arg max at a window end is 'no peak'."""
    omega = np.logspace(-2.5, -1.5, 7)
    for top2 in (5.0, 5.0*(1 + 5e-7)):
        mag = np.array([1.0, 2.0, 5.0, 3.0, top2, 2.0, 1.0])
        pk = MC.model_peak(omega, mag)
        assert pk['status'] == 'peak' and pk['index'] == 2 and pk['omega_grid'] == omega[2]
    mag = np.array([1.0, 2.0, 5.0, 3.0, 5.0*(1 + 2e-6), 2.0, 1.0])
    assert MC.model_peak(omega, mag)['index'] == 4                 # not a tie
    down = np.linspace(9.0, 1.0, 7)
    pk = MC.model_peak(omega, down)
    assert pk['status'] == 'no peak' and pk['omega_argmax'] == omega[0]
    pk = MC.model_peak(omega, down[::-1])
    assert pk['status'] == 'no peak' and pk['omega_argmax'] == omega[-1]


def test_r4_damped_period_of_a_second_order_resonance():
    """MR9: T_d = T_pk sqrt(1 - 2 zeta^2)/sqrt(1 - zeta^2), zeta = (omega_+ -
    omega_-)/(2 omega_pk), omega_-+ the half-power frequencies. For |H| =
    1/|1 - r^2 + 2 i zeta0 r| they are omega_n sqrt(1 - 2 zeta0^2 +- 2 zeta0
    sqrt(1 - zeta0^2)) exactly; T_d then lies within 0.5% of the damped
    period 2 pi/(omega_n sqrt(1 - zeta0^2))."""
    zeta0, wn = 0.2, 0.02
    omega = np.logspace(-4, math.log10(0.15), 2001)
    mag = _second_order(omega, wn, zeta0, 50.0)
    pk = MC.model_peak(omega, mag, window=MC.PERIOD_WINDOW)
    wpk = wn*math.sqrt(1 - 2*zeta0**2)
    assert pk['omega'] == pytest.approx(wpk, rel=5e-5)
    wp = wn*math.sqrt(1 - 2*zeta0**2 + 2*zeta0*math.sqrt(1 - zeta0**2))
    wm = wn*math.sqrt(1 - 2*zeta0**2 - 2*zeta0*math.sqrt(1 - zeta0**2))
    td = MC.damped_period(omega, mag, pk)
    assert td['status'] == 'ok'
    assert td['omega_plus'] == pytest.approx(wp, rel=1e-4)
    assert td['omega_minus'] == pytest.approx(wm, rel=1e-4)
    z = (wp - wm)/(2*wpk)
    assert td['zeta'] == pytest.approx(z, rel=5e-4)
    T_pk = 2*math.pi/wpk/60.0
    expect = T_pk*math.sqrt(1 - 2*z**2)/math.sqrt(1 - z**2)
    assert td['T_d_min'] == pytest.approx(expect, rel=1e-4)
    damped = 2*math.pi/(wn*math.sqrt(1 - zeta0**2))/60.0
    assert td['T_d_min'] == pytest.approx(damped, rel=5e-3)
    assert abs(td['T_d_min']/damped - 1) > 1e-3      # the half-power zeta is not zeta0


def test_r4_damped_period_refusals_log_gaussian():
    """A peak exactly parabolic in (log omega, log |K|): omega_-+ = omega_0
    10^-+d, d = s sqrt(ln 2); zeta = sinh(d ln 10). s = 0.1: T_d known; s =
    0.5: zeta > 1/sqrt(2), no T_d; a half-power point outside the grid: none."""
    w0 = 10**-2.2
    omega = np.logspace(-4, math.log10(0.15), 2001)
    for s in (0.1, 0.5):
        mag = np.exp(-np.log10(omega/w0)**2/(2*s*s))
        pk = MC.model_peak(omega, mag, window=MC.PERIOD_WINDOW)
        assert pk['omega'] == pytest.approx(w0, rel=1e-9)
        td = MC.damped_period(omega, mag, pk)
        d = s*math.sqrt(math.log(2.0))
        z = math.sinh(d*math.log(10.0))
        if s == 0.1:
            assert td['status'] == 'ok' and td['zeta'] == pytest.approx(z, rel=1e-4)
            assert td['T_d_min'] == pytest.approx(
                2*math.pi/w0/60*math.sqrt(1 - 2*z*z)/math.sqrt(1 - z*z), rel=1e-4)
        else:
            assert z > 1/math.sqrt(2)
            assert td['status'] == 'none' and 'zeta' in td['reason']
    mag = np.exp(-np.log10(omega/2e-4)**2/(2*0.5**2))
    pk = MC.model_peak(omega, mag, window=MC.PERIOD_WINDOW)
    assert pk['status'] == 'peak'
    td = MC.damped_period(omega, mag, pk)
    assert td['status'] == 'none' and 'does not fall' in td['reason']
    assert MC.damped_period(omega, mag, {'status': 'no peak'})['status'] == 'none'


# =============================================================================
# R3: a notch
# =============================================================================
def _piecewise_loglog(omega, verts):
    vx, vy = zip(*verts)
    return 10**np.interp(np.log10(omega), vx, vy)


def test_r3_notch_dip_and_ratio():
    """MR7, MI6: a log-log piecewise-linear |K| with its vertices on G1
    points: a higher level just below 0.08 (outside the left window), the
    left maximum at 0.1, the dip at 10^-0.6 = 0.251, the right maximum at
    10^-0.3 = 0.501 (in (0.40, 0.6]) and a higher level at 0.79 (> 0.6)."""
    omega = np.logspace(-3, 1, 401)
    verts = [(-3.0, 2.0), (-1.12, 3.4), (-1.10, 2.6), (-1.0, 3.0), (-0.6, 2.2), (-0.3, 2.9),
             (-0.2, 2.5), (-0.1, 3.5), (1.0, 1.0)]
    mag = _piecewise_loglog(omega, verts)
    dp = MC.model_dip(omega, mag)
    at = lambda e: int(round((e + 3.0)*100))     # noqa: E731  the G1 index of 10^e
    assert dp['status'] == 'dip' and dp['candidates'] == [omega[at(-0.6)]]
    assert dp['omega'] == omega[at(-0.6)]
    assert dp['omega_l'] == omega[at(-1.0)] and dp['omega_r'] == omega[at(-0.3)]
    R = 10**2.2/math.sqrt(10**3.0*10**2.9)
    assert dp['R'] == pytest.approx(R, rel=1e-12)
    assert dp['vs_loop'] == pytest.approx(omega[at(-0.6)]/(2*math.pi/25.19), rel=1e-12)
    assert MC.dip_ratio(1.0, 4.0, 1.0) == pytest.approx(0.5, rel=1e-15)
    flat = _piecewise_loglog(omega, [(-3.0, 3.0), (1.0, 1.0)])
    assert MC.model_dip(omega, flat)['status'] == 'no dip'


def test_r3_smallest_of_several_local_minima():
    omega = np.logspace(-3, 1, 401)
    verts = [(-3.0, 2.0), (-1.0, 3.0), (-0.75, 2.6), (-0.7, 2.7), (-0.5, 2.3), (-0.3, 2.9),
             (1.0, 1.0)]
    dp = MC.model_dip(omega, _piecewise_loglog(omega, verts))
    assert len(dp['candidates']) == 2 and dp['omega'] == pytest.approx(10**-0.5, rel=1e-12)


# =============================================================================
# R5: power laws
# =============================================================================
def test_r5_model_slope_power_law_and_curvature():
    """MR8, MI9: the least-squares log-log slope over the grid points nearest
    (in log omega) to 1, 1.5, 2, 2.5, 3 e-3 rad/s."""
    omega = np.logspace(-3, 1, 401)
    sl = MC.model_slope(omega, 3.0*omega**-0.7)
    assert sl['slope'] == pytest.approx(-0.7, rel=1e-12) and len(sl['omegas']) == 5
    x = np.log10(omega)
    curved = 10**(1.0 - 1.0*x + 5.0*(x + 2.5)**2)
    sl = MC.model_slope(omega, curved)
    idx = [int(np.argmin(np.abs(x - math.log10(t)))) for t in (1e-3, 1.5e-3, 2e-3, 2.5e-3, 3e-3)]
    A = np.vstack([x[idx], np.ones(5)]).T
    ls = np.linalg.lstsq(A, np.log10(curved[idx]), rcond=None)[0][0]
    ends = (math.log10(curved[idx[-1]]) - math.log10(curved[idx[0]]))/(x[idx[-1]] - x[idx[0]])
    assert sl['slope'] == pytest.approx(ls, rel=1e-10)
    assert abs(ends - ls) > 1e-2
    # a grid where log- and linear-nearest differ at 1.5e-3, not starting at 1e-3
    g = np.array([1e-4, 5e-4, 1.0e-3, 1.2e-3, 1.85e-3, 2.0e-3, 2.5e-3, 3.0e-3, 1e-2, 0.1])
    gx = np.log10(g)
    gm = 10**(1.0 - gx + 5.0*(gx + 2.5)**2)
    sl = MC.model_slope(g, gm)
    assert sl['omegas'] == [1.0e-3, 1.85e-3, 2.0e-3, 2.5e-3, 3.0e-3]
    k = [2, 4, 5, 6, 7]
    assert sl['slope'] == pytest.approx(np.polyfit(gx[k], np.log10(gm[k]), 1)[0], rel=1e-10)
    assert MC.lsq_slope([0.0, 1.0, 2.0], [0.0, 1.0, 1.0]) == pytest.approx(0.5, rel=1e-12)


def _curve(entries, *, quantity='gain', set_kind='curve', extrema=(), u_x=0.01, u_y=0.015,
           key='fx/p/c', figure='fx', abscissa='omega', fuel='235U', power=8.0, static=False):
    ents = [dict(x=float(x), value=float(v), ambiguous=bool(a), reason=('amb' if a else None),
                 label=i) for i, (x, v, a) in enumerate(entries)]
    ext = [dict(kind=k, x=float(x), value=float(v), ambiguous=bool(a),
                reason=('amb' if a else None), note=n) for k, x, v, a, n in extrema]
    return dict(key=key, figure=figure, panel='p', quantity=quantity, abscissa=abscissa,
                set_kind=set_kind, kind='theory', fuel=fuel, power=power, static=static,
                entries=ents, extrema=ext, u_x=u_x, u_y=u_y)


def test_r5_source_slope_and_band():
    """The source slope from the curve at 1, 2, 3 e-3 rad/s (log-log
    interpolation between nodes); consistent iff the difference is within
    2 sqrt(2) u_G/log10(3) (0.089 at the floor)."""
    xs = [1e-3, 1.5e-3, 2.5e-3, 3e-3, 5e-3]
    c = _curve([(x, 5.0*x**-0.8, False) for x in xs])
    band = 2*math.sqrt(2)*0.015/math.log10(3.0)
    assert band == pytest.approx(0.0889, abs=1e-4)
    for dslope, ok in ((0.9*band, True), (1.1*band, False), (-0.9*band, True)):
        r = MC.r5_curve(c, {'slope': -0.8 + dslope}, allow_ambiguous=False)
        assert r['status'] == 'ok' and r['source_slope'] == pytest.approx(-0.8, rel=1e-12)
        assert r['band'] == pytest.approx(band, rel=1e-15) and r['consistent'] is ok
    amb = _curve([(x, 5.0*x**-0.8, x == 2.5e-3) for x in xs])
    assert MC.r5_curve(amb, {'slope': -0.8}, allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.r5_curve(amb, {'slope': -0.8}, allow_ambiguous=True)['status'] == 'ok'
    # a curved source: the slope is the least-squares one over the three values
    xq = np.log10(xs)
    cv = _curve([(x, 10**(-0.8*q + 4.0*(q + 2.5)**2), False) for x, q in zip(xs, xq)])
    t = np.log10([1e-3, 2e-3, 3e-3])
    sv = [MC.source_value(cv, w, allow_ambiguous=False)['value'] for w in (1e-3, 2e-3, 3e-3)]
    want = np.linalg.lstsq(np.vstack([t, np.ones(3)]).T, np.log10(sv), rcond=None)[0][0]
    ends = (math.log10(sv[2]) - math.log10(sv[0]))/(t[2] - t[0])
    assert abs(want - ends) > 5e-3
    r = MC.r5_curve(cv, {'slope': want}, allow_ambiguous=False)
    assert r['source_slope'] == pytest.approx(want, rel=1e-10) and abs(r['difference']) < 1e-10
    late = _curve([(x, 5.0*x**-0.8, False) for x in xs[1:]])
    r = MC.r5_curve(late, {'slope': -0.8}, allow_ambiguous=True)
    assert r['status'] == 'unavailable' and 'span' in r['reason']


# =============================================================================
# the source side: values, slopes, intervals, no substitution
# =============================================================================
def test_source_value_nodes_interpolation_and_no_substitution():
    c = _curve([(1e-2, 100.0, False), (1e-1, 1000.0, False), (1.0, 10.0, True)])
    assert MC.source_value(c, 1e-2, allow_ambiguous=False) == dict(status='ok', value=100.0,
                                                                   interpolated=False)
    v = MC.source_value(c, 10**-1.5, allow_ambiguous=False)
    assert v['status'] == 'ok' and v['value'] == pytest.approx(10**2.5, rel=1e-12)
    assert MC.source_value(c, 10**-0.5, allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.source_value(c, 1.0, allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.source_value(c, 10**-0.5, allow_ambiguous=True)['value'] == pytest.approx(100.0)
    assert MC.source_value(c, 2.0, allow_ambiguous=True)['status'] == 'unavailable'
    ph = _curve([(1e-2, -30.0, False), (1e-1, 10.0, False)], quantity='phase')
    v = MC.source_value(ph, 10**-1.5, allow_ambiguous=False)
    assert v['value'] == pytest.approx(-10.0, abs=1e-12)            # linear in log omega


def test_source_slope_segments_and_ambiguity():
    c = _curve([(0.1, 10*0.1**-0.5, False), (1.0, 10.0, False), (10.0, 10*10**-0.25, False),
                (100.0, 1.0, True)], quantity='period', abscissa='power')
    assert MC.source_slope(c, 1.0, allow_ambiguous=False)['slope'] == pytest.approx(-0.375)
    assert MC.source_slope(c, 0.5, allow_ambiguous=False)['slope'] == pytest.approx(-0.5)
    assert MC.source_slope(c, 0.1, allow_ambiguous=False)['slope'] == pytest.approx(-0.5)
    assert MC.source_slope(c, 30.0, allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.source_slope(c, 10.0, allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.source_slope(c, 30.0, allow_ambiguous=True)['status'] == 'ok'
    assert MC.source_slope(c, 0.05, allow_ambiguous=True)['status'] == 'unavailable'


def _peak_curve(amb_inner=False, amb_outer=False, u_x=0.01):
    """A gain peak read at 10^-1.6 (10^2.3) with nodes at 10^-2.0 (10^2.0),
    10^-1.8 (10^2.25), 10^-1.4 (10^2.25), 10^-1.2 (10^2.0): the 2 u_G = 0.03
    level (10^2.27) is crossed at log omega -1.72 and -1.48."""
    nodes = [(10**-2.0, 10**2.0, amb_outer), (10**-1.8, 10**2.25, amb_inner),
             (10**-1.4, 10**2.25, False), (10**-1.2, 10**2.0, False)]
    ext = [('peak_r2_window', 10**-1.6, 10**2.3, False, None)]
    return _curve(nodes, extrema=ext, u_x=u_x)


def test_source_interval_known_geometry_and_the_no_substitution_rule():
    c = _peak_curve()
    I = MC.source_interval(c, c['extrema'][0], 'max', allow_ambiguous=False)
    assert I['status'] == 'ok' and I['open_ends'] == [False, False]
    assert math.log10(I['lo']) == pytest.approx(-1.72 - 0.02, abs=1e-12)
    assert math.log10(I['hi']) == pytest.approx(-1.48 + 0.02, abs=1e-12)
    assert math.log10(I['center']) == pytest.approx(-1.6, abs=1e-12)
    # an ambiguous node the walk crosses: unavailable (never substituted)
    c = _peak_curve(amb_inner=True)
    I = MC.source_interval(c, c['extrema'][0], 'max', allow_ambiguous=False)
    assert I['status'] == 'unavailable' and 'ambiguous' in I['reason']
    assert MC.source_interval(c, c['extrema'][0], 'max', allow_ambiguous=True)['status'] == 'ok'
    # an ambiguous node beyond the crossing is not needed
    c = _peak_curve(amb_outer=True)
    assert MC.source_interval(c, c['extrema'][0], 'max', allow_ambiguous=False)['status'] == 'ok'
    # a minimum, open on the right
    d = _curve([(0.1, 1000.0, False), (0.2, 300.0, False), (0.3, 305.0, False)],
               extrema=[('dip_r3_window', 0.2, 300.0, False, None)])
    I = MC.source_interval(d, d['extrema'][0], 'min', allow_ambiguous=False)
    assert I['open_ends'] == [False, True]
    assert math.log10(I['hi']) == pytest.approx(math.log10(0.3) + 0.02, abs=1e-12)


def test_r2_curve_consistency_words_and_ambiguity():
    c = _peak_curve()
    omega = np.sort(np.concatenate([np.logspace(-3, 1, 401), [10**-1.6]]))
    Krho = np.full(omega.size, 400.0 + 0j)
    for w_model, ok in ((10**-1.5, True), (10**-1.3, False)):
        r = MC.r2_curve(omega, Krho, c, {'status': 'peak', 'omega': w_model},
                        allow_ambiguous=False)
        assert r['status'] == 'ok' and r['consistent'] is ok
        assert r['factor'] == pytest.approx(w_model/10**-1.6, rel=1e-12)
        assert r['peak_height_ratio'] == pytest.approx(400.0/10**2.3, rel=1e-12)
        assert r['words'] == ('consistent' if ok else 'differs by a factor of 2')
    r = MC.r2_curve(omega, Krho, c, {'status': 'no peak'}, allow_ambiguous=False)
    assert r['words'] == 'peak in the source only'
    amb = _curve([(e['x'], e['value'], False) for e in c['entries']],
                 extrema=[('peak_r2_window', 10**-1.6, 10**2.3, True, None)])
    assert MC.r2_curve(omega, Krho, amb, {'status': 'peak', 'omega': 10**-1.6},
                       allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.r2_curve(omega, Krho, amb, {'status': 'peak', 'omega': 10**-1.6},
                       allow_ambiguous=True)['status'] == 'ok'
    end = _curve([(e['x'], e['value'], False) for e in c['entries']],
                 extrema=[('peak_r2_window', 10**-1.6, 10**2.3, False, MC.NO_PEAK_NOTE)])
    assert MC.r2_curve(omega, Krho, end, {'status': 'peak', 'omega': 0.03},
                       allow_ambiguous=False)['words'] == 'peak in msrnoise only'


def _dip_curve(amb_side=False):
    nodes = [(0.1, 1000.0, False), (0.15, 900.0, False), (0.3, 450.0, False),
             (0.4, 700.0, False)]
    ext = [('dip_left_max', 0.1, 1000.0, False, None), ('dip_r3_window', 0.22, 400.0, False, None),
           ('dip_right_max', 0.5, 250.0, amb_side, None)]
    return _curve(nodes, extrema=ext)


def test_r3_curve_ratio_and_frequency():
    """R_src = |dip|/sqrt(|left| |right|) (geometric); consistent iff omega_dip
    in I_dip and |log10(R/R_src)| <= 2 sqrt(3) u_G."""
    c = _dip_curve()
    R_src = 400.0/math.sqrt(1000.0*250.0)
    lim = 2*math.sqrt(3)*0.015
    for f, ok in ((10**(0.9*lim), True), (10**(1.1*lim), False), (10**(-0.9*lim), True)):
        r = MC.r3_curve(c, {'status': 'dip', 'omega': 0.22, 'R': R_src*f}, allow_ambiguous=False)
        assert r['status'] == 'ok' and r['R_src'] == pytest.approx(R_src, rel=1e-14)
        assert r['R_consistent'] is ok and r['consistent'] is ok and r['omega_consistent']
    r = MC.r3_curve(c, {'status': 'dip', 'omega': 0.39, 'R': R_src}, allow_ambiguous=False)
    assert not r['omega_consistent'] and r['words'].startswith('dip frequency differs')
    assert MC.r3_curve(c, {'status': 'no dip'}, allow_ambiguous=False)['words'] == \
        'dip in the source only'
    amb = _dip_curve(amb_side=True)
    assert MC.r3_curve(amb, {'status': 'dip', 'omega': 0.22, 'R': R_src},
                       allow_ambiguous=False)['status'] == 'unavailable'
    assert MC.r3_curve(amb, {'status': 'dip', 'omega': 0.22, 'R': R_src},
                       allow_ambiguous=True)['status'] == 'ok'


# =============================================================================
# R1 and E3
# =============================================================================
def test_r1_consistency_bands_and_exclusions():
    """MI2 (2u, inclusive), MI14 (ambiguous out of the primary summaries),
    MR10 (a V6-excluded point has no verdict and no band entry)."""
    pts = [(1e-3, 100.0, False), (2e-3, 100.0, False), (5e-3, 100.0, False),
           (0.05, 100.0, False), (0.40, 100.0, True)]
    c = _curve(pts)
    omega = np.array([p[0] for p in pts])
    u = 0.015
    ratios = [10**(0.9*2*u), 10.0, 10**(1.5*u), 10**(2.2*u), 50.0]
    Krho = np.array([100.0*r for r in ratios])*np.exp(1j*0.3)
    r = MC.r1_curve(omega, Krho, c, {2e-3})
    rows = r['points']
    assert [p['consistent'] for p in rows] == [True, None, True, False, False]
    assert rows[1]['excluded_v6'] and 'excluded' in rows[1]['words']
    assert rows[3]['words'] == 'differs by a factor of 1.1'
    assert [p['band'] for p in rows] == ['B1', 'B1', 'B1', 'B2', 'B3']
    b1 = r['bands']['unambiguous']['B1']
    assert b1['n'] == 2 and b1['log10_g_med'] == pytest.approx(0.5*(0.9*2*u + 1.5*u), rel=1e-12)
    assert b1['consistent'] and b1['n_consistent'] == 2
    assert r['bands']['unambiguous']['B3'] == dict(n=0, status='unavailable')
    b3 = r['bands']['with_ambiguous']['B3']
    assert b3['n'] == 1 and b3['g_med'] == pytest.approx(50.0, rel=1e-12)
    assert r['bands']['with_ambiguous']['B1']['n'] == 2
    assert {e['omega'] for e in r['excluded']} == {2e-3, 0.40}
    # phase: exactly 2 u_phi is consistent (inclusive), wrapped through 180
    ph = _curve([(1e-2, 176.0, False), (2e-2, -176.0, False), (3e-2, 170.0, False)],
                quantity='phase', u_y=2.0)
    om = np.array([1e-2, 2e-2, 3e-2])
    r = MC.r1_curve(om, np.array([-1.0 + 0j, -1.0 + 0j, -1.0 + 0j]), ph, set())
    assert [p['dphi'] for p in r['points']] == [4.0, -4.0, 10.0]
    assert [p['consistent'] for p in r['points']] == [True, True, False]
    assert r['points'][0]['model'] == 180.0
    above = np.array([False, True, True])
    r = MC.r1_curve(om, np.array([-1.0 + 0j]*3), ph, set(), above)
    assert [p['above_omega_T'] for p in r['points']] == [False, True, True]


def test_e3_value_and_the_committed_tables():
    """MR11 (the CABS-FOURCO term), MI15 (mean of CABS and FOURCO), MI16
    (sd_1 from the FOURCO one-period standard deviation, / sqrt(8)). The
    printed numbers of E3 Tables III-V (P5b DG-4 transcription)."""
    v = MC.e3_value(100.0, 120.0, 8.0, 8)
    assert v['value'] == 110.0 and v['s'] == 10.0
    v = MC.e3_value(-26.0, -24.0, 9.0, 8)
    assert v['value'] == -25.0 and v['s'] == pytest.approx(9.0/math.sqrt(8.0), rel=1e-15)
    tabs = MC.e3_source(MC.load_digitized('e3_tables_3_5.yaml'))
    want = {  # table: omega, (CABS, FOURCO, FOURCO 1-period sd) for magnitude and phase
        'III': (0.016491, (356, 360, 98), (69, 70, 15)),
        'IV': (0.49474, (671, 670, 80), (-26, -26, 9)),
        'V': (0.98947, (509, 536, 49), (-46, -46, 4)),
    }
    assert [t['table'] for t in tabs] == ['III', 'IV', 'V']
    for t in tabs:
        w, mag, ph = want[t['table']]
        assert t['omega'] == w and t['fuel'] == '233U' and t['power'] == 8.0
        for q, (cabs, four, sd) in (('magnitude', mag), ('phase', ph)):
            assert t[q]['value'] == pytest.approx(0.5*(cabs + four), rel=1e-15)
            assert t[q]['s'] == pytest.approx(max(sd/math.sqrt(8), abs(cabs - four)/2),
                                              rel=1e-15)


def test_e3_readings_phase_only():
    e3 = [dict(key='e3/T', omega=0.5, fuel='233U', power=8.0,
               magnitude=dict(value=600.0, s=10.0), phase=dict(value=85.0, s=2.5))]
    r = MC.e3_readings(np.array([0.1, 0.5]), np.array([1.0 + 0j, 3j]), e3)[0]
    assert r['model_phase'] == 90.0 and r['dphi'] == 5.0 and r['consistent'] is True
    assert r['model_magnitude'] == 3.0 and 'not compared' in r['magnitude']
    r = MC.e3_readings(np.array([0.5]), np.array([3j*np.exp(1j*np.radians(0.5))]), e3)[0]
    assert r['consistent'] is False


# =============================================================================
# R4 against a period curve and points
# =============================================================================
def test_r4_readings_band_with_the_power_term():
    """MI7, MI8: T_pk = 2 pi/omega_pk in minutes against T_src; consistent iff
    |log10(T/T_src)| <= 2 (u_T + |s_src| u_P), s_src the local log-log slope
    (theory curve T = 10 P^-0.5 at P = 1 MW: s = -0.5, band 0.04)."""
    theory = _curve([(0.1, 10*0.1**-0.5, False), (1.0, 10.0, False), (10.0, 10*10**-0.5, False)],
                    quantity='period', abscissa='power', key='fx/p/theory', power='abscissa',
                    u_x=0.01, u_y=0.015)
    points = _curve([(1.0, 10.0, False), (2.0, 7.0, True)], quantity='period',
                    abscissa='power', set_kind='points', key='fx/p/exp', power='abscissa')
    omega = np.logspace(-4, math.log10(0.15), 201)
    for dl, ok in ((0.035, True), (0.045, False)):
        T = 10.0*10**dl
        w0 = 2*math.pi/(T*60.0)
        mag = np.exp(-np.log10(omega/w0)**2/(2*0.1**2))
        r = MC.r4_readings({'omega': omega, 'K_rho': mag + 0j}, 1.0, [theory, points])
        assert r['model']['T_pk_min'] == pytest.approx(T, rel=1e-9)
        rows = [x for x in r['comparisons'] if x['variant'] == 'unambiguous']
        assert len(rows) == 2
        for row in rows:
            assert row['status'] == 'ok' and row['T_src_min'] == 10.0
            assert row['s_src'] == pytest.approx(-0.5, rel=1e-12)
            assert row['band_log10'] == pytest.approx(0.04, rel=1e-12)
            assert row['T_pk']['consistent'] is ok
    r = MC.r4_readings({'omega': omega, 'K_rho': mag + 0j}, 2.0, [theory, points])
    prow = [x for x in r['comparisons'] if x['source_kind'] == 'point']
    assert {x['variant']: x['status'] for x in prow} == {'unambiguous': 'unavailable',
                                                         'with_ambiguous': 'ok'}


def test_consistent_r_T_brackets():
    d = {0.0: dict(consistent=False, d=-0.1, phase=False), 0.5: dict(consistent=True, d=0.01,
                                                                    phase=False),
         1.0: dict(consistent=False, d=0.2, phase=False)}
    out = MC._consistent_rT(d)
    assert out['consistent_at_r_T'] == [0.5]
    assert out['brackets'] == ['bracketed by r_T = 0 and 0.5']
    ph = {0.0: dict(consistent=False, d=-170.0, phase=True),
          0.5: dict(consistent=False, d=175.0, phase=True), 1.0: None}
    assert MC._consistent_rT(ph) == dict(consistent_at_r_T=[], brackets=[])


# =============================================================================
# rho_A with a stand-in k
# =============================================================================
class _FakeSystem:
    def __init__(self, sa):
        self.sa = sa

    def group_values(self, name):
        assert name == 'sigma_a'
        return np.array([self.sa])


def test_rho_absorption_formula(monkeypatch):
    """MR2, MI10: rho(d) = 1 - k(0)/k(d), rho_A = k0 (1/k(-d) - 1/k(+d))/(2 d).
    With k(s) = c/s (an infinite medium), rho_A = -1/sigma_a exactly whatever
    c, so k0 != 1 is visible."""
    sa = 0.0096
    monkeypatch.setattr(MC, 'k_fv', lambda system, s, **kw: 1.37/s)
    r = MC.rho_absorption(_FakeSystem(sa), 1.0e-4*sa)
    assert r['k0'] == pytest.approx(1.37/sa, rel=1e-15)
    assert r['rho_A'] == pytest.approx(-1.0/sa, rel=1e-9)
    monkeypatch.setattr(MC, 'k_fv', lambda system, s, **kw: 0.8/s + 0.25*(s - sa))
    r = MC.rho_absorption(_FakeSystem(sa), 2.0e-6)
    k = lambda s: 0.8/s + 0.25*(s - sa)                     # noqa: E731
    rho = lambda d: 1 - k(sa)/k(sa + d)                     # noqa: E731
    assert r['rho_A'] == pytest.approx((rho(2e-6) - rho(-2e-6))/4e-6, rel=1e-12)


# =============================================================================
# physics at 64 cells (in-process, few frequencies)
# =============================================================================
def _pk_transfer(omega, Lam, beta, lam):
    """Zero-power point kinetics, exp(+i omega t): dn/(n0 drho) =
    1/(i omega (Lambda + sum_i beta_i/(i omega + lambda_i)))."""
    s = 1j*np.asarray(omega)
    return 1.0/(s*(Lam + (np.asarray(beta)[None, :]/(s[:, None] + np.asarray(lam)[None, :]))
                   .sum(axis=1)))


@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_r6_static_system_is_point_kinetics(fuel):
    """MR5, MI11, MI21, MR1: the reflecting uniform static system with a
    uniform absorption input is exactly point kinetics with Lambda =
    1/(v nu_sigma_f), beta_i = beta_T y_i/sum y and rho_A = -1/nu_sigma_f."""
    cfg = _cfg(fuel)['cfg']
    st = {'stagnant': {fuel: MC.build_stagnant(cfg)}}
    om = np.array([1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0])
    st['grids'] = {'r6': (om, np.ones(om.size, dtype=bool))}
    a, rec = MC.run_r6(MC.Unit('r6', 'r6', 'r6', fuel, 64, 'static', power_MW=0.0), st)
    y = np.array(PF9_YIELDS[fuel])
    H = _pk_transfer(om, LAMBDA_GEN[fuel], BETA_T[fuel]*y/y.sum(), PF9_LAMBDA[fuel])
    np.testing.assert_allclose(a['K_rho'], H, rtol=1e-8)
    assert a['rho_A'] == pytest.approx(-1.0/NSF, rel=1e-15)
    assert a['V4_pass'] and np.all(a['backward_error'] <= 1e-10)


@pytest.fixture(scope='module')
def flow64():
    cfg = _cfg('235U')['cfg']
    built = MC.build_flowing(cfg, 64)
    sys_ = built['system']
    sa = float(sys_.group_values('sigma_a')[0])
    rho = MC.rho_absorption(sys_, 1.0e-4*sa)['rho_A']
    key = ('235U', 64, None)
    return dict(cfg=cfg, built=built, sa=sa, rho=rho,
                st={'systems': {key: built}, 'rho': {key: rho}, 'grids': {}})


def test_flowing_system_rho_A_beta_circ_and_circulation_loss(flow64):
    """MR2, MI20: rho_A < 0 near -1/nu_sigma_f; beta_circ re-derived here from
    the steady state (sum_i lambda_i int C_i / int nu_sigma_f phi0,
    unweighted), between 0.5 and 0.75 of beta_T; Delta rho_circ = 1/k_static
    - 1/k_flow < 0."""
    st = flow64['st']
    a, rec = MC.run_sys(MC.Unit('sys', 'sys', 'sys', '235U', 64, 'M'), st)
    assert -1.02/NSF < a['rho_A'] < -0.995/NSF
    assert a['rho_A'] == flow64['rho']
    assert a['critical_sigma_a'] == flow64['sa'] and a['sigma_a_equal']
    dx = L_CM/64
    lam = np.array(PF9_LAMBDA['235U'])
    C0 = np.asarray(a['C0']).reshape(6, 64)
    phi0 = np.asarray(a['phi0']).reshape(64)
    beta_circ = float(np.sum(lam[:, None]*C0*dx))/float(np.sum(NSF*phi0*dx))
    assert a['beta_circ'] == pytest.approx(beta_circ, rel=1e-12)
    assert 0.5*BETA_T['235U'] < a['beta_circ'] < 0.75*BETA_T['235U']
    assert a['delta_rho_circ'] == pytest.approx(1.0/a['k_static'] - 1.0/a['k_flow'], rel=1e-12)
    assert -0.6*BETA_T['235U'] < a['delta_rho_circ'] < -0.3*BETA_T['235U']
    assert a['k_static'] > a['k_flow']
    assert a['V2_pass'] and a['V3_pass'] and a['V3_judged']
    assert max(a['alpha_rel_salt'], a['alpha_rel_graphite']) < 1e-7
    assert a['rho_A_rel_diff'] < 1e-7
    assert rec['V3']['tol'] == 1e-6


K_OMEGA = (1e-3, 1e-2, 0.1, 0.25, 1.0, 10.0)


def _fv_static_k(D, sigma_a, n=64):
    """k of the FV slab with zero-flux faces and every precursor decaying
    where it was born: nu_sigma_f/(sigma_a + lambda_min(-D d2/dx2)), the
    face current the half-cell 2 D phi_b/dx."""
    dx = L_CM/n
    A = np.zeros((n, n))
    for i in range(n):
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                A[i, i] += D/dx**2
                A[i, j] -= D/dx**2
    A[0, 0] += 2*D/dx**2
    A[-1, -1] += 2*D/dx**2
    return NSF/(sigma_a + np.linalg.eigvalsh(A)[0])


@pytest.mark.parametrize('D', [1.0, 2.0])
def test_k_static_is_the_discrete_static_slab(flow64, D):
    """R0's k_static (u = 1.0e-9 cm/s, open inlet) is the static FV slab's k,
    built here from the discrete diffusion operator (D != 1 too)."""
    if D == 1.0:
        built = flow64['built']
    else:
        built = MC.build_flowing(flow64['cfg'], 64, D_cm=D)
    sys_ = built['system']
    sa = float(sys_.group_values('sigma_a')[0])
    ks = MC.k_fv(sys_, sa, u=MC.STATIC_U, open_inlet=True)
    assert ks == pytest.approx(_fv_static_k(D, sa), rel=1e-11)
    assert MC.STATIC_U == 1.0e-9


def test_v3_judges_the_coefficients_and_the_two_deltas(flow64, monkeypatch):
    """V3: |alpha_FV/alpha - 1| <= 1e-6 per channel on a primary system
    (not judged with an S5 D), and rho_A at delta and delta/2 within 1e-6."""
    real = MC.feedback.reactivity_coefficients
    state = {}

    def fake(*args, **kw):
        r = dict(real(*args, **kw))
        r['alpha_graphite_per_K'] = r['alpha_graphite_per_K']*(1 + state['f'])
        return r
    monkeypatch.setattr(MC.feedback, 'reactivity_coefficients', fake)
    for f, ok in ((5e-7, True), (2e-6, False)):
        state['f'] = f
        a, rec = MC.run_sys(MC.Unit('sys', 'sys', 'sys', '235U', 64, 'M'), flow64['st'])
        assert a['V3_pass'] is ok and a['V3_judged']
    key = ('235U', 64, 2.0)
    flow64['st']['systems'][key] = MC.build_flowing(flow64['cfg'], 64, D_cm=2.0)
    a, rec = MC.run_sys(MC.Unit('sysD', 'sys', 'sys', '235U', 64, 'M', D_cm=2.0), flow64['st'])
    assert a['V3_pass'] is True and a['V3_judged'] is False


def test_thread_variables_are_1_before_numpy_is_imported(tmp_path):
    """Card P5c: every process with the six thread variables at 1; the
    script's own process sets them before numpy is imported (an import hook
    in a child records them at the first numpy import; --help exits)."""
    code = (
        'import json, os, runpy, sys\n'
        f'VARS = {THREAD_VARS!r}\n'
        'seen = {}\n'
        'class Hook:\n'
        '    def find_spec(self, name, path, target=None):\n'
        "        if name == 'numpy' and not seen:\n"
        '            seen.update({k: os.environ.get(k) for k in VARS})\n'
        '        return None\n'
        'sys.meta_path.insert(0, Hook())\n'
        f'sys.argv = [{str(SCRIPT)!r}, "--help"]\n'
        'try:\n'
        f'    runpy.run_path({str(SCRIPT)!r}, run_name="__main__")\n'
        'except SystemExit:\n'
        '    pass\n'
        'print(json.dumps(seen))\n')
    env = _clean_env(**{k: '6' for k in THREAD_VARS})
    p = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True,
                       timeout=300, cwd=tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    seen = json.loads(p.stdout.strip().splitlines()[-1])
    assert seen == {k: '1' for k in THREAD_VARS}


def _ker(flow64, P, rT, mode='absorption', omega=K_OMEGA):
    om = np.asarray(omega, dtype=float)
    flow64['st']['grids']['k'] = (om, np.ones(om.size, dtype=bool))
    u = MC.Unit('k', 'ker', 'm1', '235U', 64, 'M', power_MW=P, r_T=rT, mode=mode)
    return MC.run_ker(u, flow64['st'])


def test_flowing_transfer_power_over_rho_and_high_frequency_plateau(flow64):
    """MR1, MR2, MI19: K_rho = power/rho_A; at 10 rad/s the zero-power
    transfer sits near the prompt plateau 1/(beta_circ + i omega Lambda)
    (phase -30 to -40 deg, gain ~ 200); at 8 MW power differs from the
    flux detector K (the production change of the feedback)."""
    a, rec = _ker(flow64, 0.0, None)
    assert np.array_equal(a['K_rho'], a['power']/flow64['rho'])
    ph = MC.phase_deg(a['K_rho'])
    assert -60.0 < ph[-1] < -15.0 and 150.0 < abs(a['K_rho'][-1]) < 300.0
    assert a['V4_pass'] and np.all(a['backward_error'] <= 1e-10)
    a8, rec8 = _ker(flow64, 8.0, 0.5)
    assert np.array_equal(a8['K_rho'], a8['power']/flow64['rho'])
    assert np.max(np.abs(a8['power'] - a8['K'])) > 10.0
    dx = L_CM/64
    u = L_CM/TRANSIT_S
    wT = math.sqrt(2*2e-2*u*u/(dx*L_CM))
    assert float(a8['omega_T']) == pytest.approx(wT, rel=1e-12)
    np.testing.assert_array_equal(a8['thermal_above_omega_res'], np.asarray(K_OMEGA) > wT)
    assert bool(a8['thermal_flag_defined'])
    # the closed loop flattens the low-frequency gain (feedback): far below zero power
    assert abs(a8['K_rho'][0]) < 0.05*abs(a['K_rho'][0])


def test_s4_fission_mode_direct_term(flow64):
    """MI19: for the uniform relative fission mode (rho = 1, D4) the power is
    the flux response plus the direct term 1: power - K = 1."""
    a, rec = _ker(flow64, 0.0, 0.5, mode='fission')
    assert a['rho_A'] == 1.0 and np.array_equal(a['K_rho'], a['power'])
    np.testing.assert_allclose(a['power'] - a['K'], 1.0, rtol=0, atol=1e-8)


def test_v4_judges_the_kernel_backward_error(flow64, monkeypatch):
    """MI18: V4 is backward_error <= 1e-10 over every row (the thermal
    rows' own figure is recorded, not the judged one)."""
    real = MC.feedback.kernel
    state = {}

    def fake(*args, **kw):
        r = real(*args, **kw)
        r['backward_error'] = np.full_like(np.asarray(r['backward_error'], dtype=float),
                                           state['be'])
        r['thermal_backward_error'] = np.full_like(
            np.asarray(r['thermal_backward_error'], dtype=float), state['th'])
        return r
    monkeypatch.setattr(MC.feedback, 'kernel', fake)
    assert MC.V4_TOL == 1e-10
    for be, th, ok in ((5e-11, 0.0, True), (2e-10, 0.0, False), (0.0, 1.0, True)):
        state.update(be=be, th=th)
        a, rec = _ker(flow64, 8.0, 0.5, omega=(0.1,))
        assert a['V4_pass'] is ok, (be, th)


def test_v6_relative_error_against_the_exact_reference(flow64):
    """MI17: V6 = max|dphi_FV - dphi_ex|/max|dphi_ex| (abs denominators),
    recomputed here; judged from 1e-2 rad/s, excluded below it when above
    2e-2 (at 64 cells the near-DC FV sits far off: 1.5e-3 rad/s excluded)."""
    from msrnoise import flowing, noise_sim
    built = flow64['built']
    sys_ = built['system']
    om = np.array([1.5e-3, 0.3, 1.0])
    flow64['st']['grids']['v'] = (om, np.ones(3, dtype=bool))
    a, rec = MC.run_v6(MC.Unit('v', 'v6', 'v6', '235U', 64, 'M', power_MW=0.0), flow64['st'])
    mode = noise_sim.absorption_mode('rod', groups=0, unit=noise_sim.CROSS_SECTION_UNIT,
                                     coefficient=1.0)
    for k, w in enumerate(om):
        fv = noise_sim.mode_responses(sys_, [mode], float(w))['delta_phi'][0, 0]
        ex = np.asarray(flowing.harmonic_reference_cell_averages(
            sys_.medium, sys_.precursors, sys_.mesh, float(w), sys_.loop_time_s,
            sys_.return_fraction, 1.0, sigma_a=built['static']['sigma_a'],
            root_bracket=built['static']['root_bracket'], left='zero_flux',
            right='zero_flux')).reshape(-1)
        assert a['rel_err'][k] == pytest.approx(np.abs(fv - ex).max()/np.abs(ex).max(), rel=1e-12)
    assert list(a['judged']) == [False, True, True]
    assert a['rel_err'][0] > 0.1 and list(a['excluded']) == [True, False, False]
    assert a['rel_err'][1] < 1.5e-2 and a['rel_err'][2] < 1.5e-2 and a['V6_pass']
    assert rec['V6']['n_excluded_below'] == 1 and rec['V6']['tol'] == 2e-2


# =============================================================================
# host label, exit codes
# =============================================================================
def test_host_label_rule():
    assert MC.check_host_label('owl') == 'owl'
    assert MC.check_host_label('a quiet workstation', node='box7') == 'a quiet workstation'
    for bad in ('', None, 'on box7 today', 'node.example.org', '10.0.0.2', '/home/x',
                'user@box', '~x', 'two\nlines'):
        with pytest.raises(MC.UsageError):
            MC.check_host_label(bad, node='box7')


def _runs_dir(tmp_path) -> Path:
    d = tmp_path / '00runs'
    d.mkdir(exist_ok=True)
    return d


def test_run_exit_2_on_invalid_input(tmp_path, capsys):
    base = _runs_dir(tmp_path)
    bad_cfg = _write(tmp_path, {**_raw(), 'extra': 1})
    (base / 'exists').mkdir()
    outside = Path(os.path.abspath(os.sep)) / 'p5c-test-author-not-under-runs'
    cases = [
        ['run', '--output-dir', base / 'a'],                                   # no host label
        ['run', '--output-dir', base / 'a', '--host-label', 'node.example.org'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--config', bad_cfg],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--config', CFG['235U'],
         '--config', CFG['235U']],
        ['run', '--output-dir', outside, '--host-label', 'owl', '--cells', '64'],
        ['run', '--output-dir', base / 'exists', '--host-label', 'owl', '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '15'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '66', '--mesh',
         '1024'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--mesh', '512'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '64', '--jobs',
         '0'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '64', '--only',
         'nothing__*'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '64', '--only',
         ' '],
        ['summary', '--runs', base / 'missing', '--output-dir', base / 's'],
        ['summary', '--runs', base / 'exists', '--output-dir', base / 's'],
        ['summary', '--runs', base / 'exists', '--output-dir', base / 'exists'],
    ]
    for argv in cases:
        assert _main(argv) == 2, argv
    assert not (base / 'a').exists() and not (base / 's').exists()
    assert not outside.exists()
    with pytest.raises(SystemExit) as e:
        _main(['run'])
    assert e.value.code == 2


def test_run_exit_0_and_1_with_records_written(tmp_path, monkeypatch):
    """The static unit at 64 cells: exit 0; with the V4 bound forced to 0,
    exit 1 with the unit's manifest and the driver record written."""
    base = _runs_dir(tmp_path)
    args = ['run', '--config', CFG['235U'], '--cells', '64', '--only', 'r6__235U__N64',
            '--host-label', 'test author']
    assert _main(args + ['--output-dir', base / 'ok']) == 0
    monkeypatch.setattr(MC, 'V4_TOL', 0.0)
    assert _main(args + ['--output-dir', base / 'fail']) == 1
    m = json.loads((base / 'fail' / 'r6__235U__N64' / 'manifest.json').read_text())
    assert m['status'] == 'ok' and m['criteria']['V4_tol'] == 0.0
    drv = [json.loads(p.read_text()) for p in (base / 'fail').glob('driver-*.json')]
    assert len(drv) == 1 and drv[0]['exit_code'] == 1
    assert drv[0]['runs'][0]['failed'] == ['V4']


# =============================================================================
# 64-cell smoke of run --only (child process) and summary
# =============================================================================
@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('p5c_smoke') / '00runs'
    base.mkdir()
    a = base / 'm1'
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), 'run', '--config', str(CFG['235U']), '--cells', '64',
         '--only', 'm1__235U__P0__N64', '--output-dir', str(a), '--host-label',
         'test author smoke'],
        env=_clean_env(TMPDIR=str(base)), capture_output=True, text=True, timeout=900)
    b = base / 'sys'
    code_b = _main(['run', '--config', CFG['235U'], '--cells', '64', '--only', 'sys__235U__N64',
                    '--output-dir', b, '--host-label', 'test author smoke'])
    # a V6 unit on a few G1 points of the zero-power grid (64 cells: the
    # near-DC point is excluded)
    real = MC.unit_grid

    def small(u, curves, e3):
        omega, is_base = real(u, curves, e3)
        if u.kind != 'v6':
            return omega, is_base
        k1 = int(np.argmin(np.abs(omega - 1.5e-3)))
        k2 = int(np.argmin(np.abs(omega - 0.3)))
        sel = np.array([k1, k2])
        return omega[sel], is_base[sel]
    v = base / 'v6'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', small)
        code_v = _main(['run', '--config', CFG['235U'], '--cells', '64', '--only',
                        'v6__235U__N64', '--output-dir', v, '--host-label', 'test author smoke'])
    s = base / 'summary'
    code_s = _main(['summary', '--runs', a, b, v, '--output-dir', s])
    return dict(base=base, a=a, b=b, v=v, s=s, proc=proc, code_b=code_b, code_v=code_v,
                code_s=code_s)


NPZ_KER = {'omega', 'is_base', 'power', 'K', 'K_open', 'K_rho', 'rho_A', 'backward_error',
           'thermal_backward_error', 'dT_outlet', 'thermal_above_omega_res',
           'thermal_flag_defined', 'omega_T', 'advected_above_omega_res', 'below_verified_band',
           'above_verified_band', 'V4_pass'}
NPZ_SYS = {'rho_A', 'rho_A_half', 'rho_A_rel_diff', 'k0', 'k_plus', 'k_minus', 'k_plus_half',
           'k_minus_half', 'critical_sigma_a', 'static_sigma_a', 'sigma_a_equal',
           'alpha_salt_FV', 'alpha_graphite_FV', 'alpha_salt', 'alpha_graphite',
           'alpha_rel_salt', 'alpha_rel_graphite', 'k_flow', 'k_static', 'delta_rho_circ',
           'beta_circ', 'phi0', 'C0', 'root_bracket', 'static_imag_rel', 'V2_pass', 'V3_pass',
           'V3_judged'}
MANIFEST = {'record', 'schema', 'run_id', 'unit', 'case_sha256', 'pins', 'commit', 'tree',
            'tree_dirty', 'script_sha256', 'smoke', 'mesh_M', 'npz_keys', 'criteria', 'status',
            'record_body'}


def _git_head() -> str:
    p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                       text=True, env=_clean_env(), check=True)
    return p.stdout.strip()


def test_smoke_run_only_child_process_records(smoke):
    p = smoke['proc']
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.startswith('m1__235U__P0__N64 pass')
    a = smoke['a']
    assert sorted(x.name for x in a.iterdir() if x.is_dir()) == ['m1__235U__P0__N64']
    unit = a / 'm1__235U__P0__N64'
    with np.load(unit / 'result.npz', allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    assert set(arr) == NPZ_KER
    assert int(arr['is_base'].sum()) == 401
    assert np.array_equal(arr['omega'][arr['is_base']], np.logspace(-3, 1, 401))
    assert np.array_equal(arr['K_rho'], arr['power']/arr['rho_A'])
    assert bool(arr['V4_pass']) and arr['backward_error'].max() <= 1e-10
    m = json.loads((unit / 'manifest.json').read_text())
    assert set(m) == MANIFEST and m['status'] == 'ok' and sorted(m['npz_keys']) == sorted(NPZ_KER)
    assert m['smoke'] is True and m['mesh_M'] == 64 and m['run_id'] == 'm1__235U__P0__N64'
    assert m['commit'] == _git_head() and m['script_sha256'] == _sha(SCRIPT)
    assert m['unit']['n'] == 64 and m['unit']['power_MW'] == 0.0 and m['unit']['r_T'] is None
    pins = m['pins']
    assert pins['config'] == 'configs/feedback/msre_235u.yaml'
    assert pins['config_sha256'] == _sha(CFG['235U'])
    assert pins['digitized'] == {n: _sha(DIG_DIR / n) for n in _cfg('235U')['cfg']['digitized']}
    assert pins['pdf_sha256'] == {k: PDF_SHA[k] for k in ('NAT_MSREdynamicsAnalysis.pdf',
                                                         'NAT_MSREdynamicsTesting.pdf')}
    # 'unreadable': a user without read access to /opt/OpenMC_DATA (GitHub CI)
    assert pins['endf_h5']['status'] in ('match', 'absent', 'unreadable')
    assert m['criteria'] == dict(V3_tol=1e-6, V4_tol=1e-10, V6_tol=2e-2,
                                 V6_judged_from_rad_s=1e-2)
    body = m['record_body']
    assert body['derived']['u_cm_s'] == pytest.approx(L_CM/TRANSIT_S, rel=1e-15)
    assert body['V4']['tol'] == 1e-10
    drv = [json.loads(x.read_text()) for x in a.glob('driver-*.json')]
    assert len(drv) == 1
    d = drv[0]
    assert d['host_label'] == 'test author smoke' and d['threads'] == 1 and d['procs'] == 1
    assert d['thread_vars'] == {k: '1' for k in THREAD_VARS}
    assert d['exit_code'] == 0 and d['smoke'] is True and d['mesh_M'] == 64
    assert d['only'] == 'm1__235U__P0__N64' and d['commit'] == _git_head()
    assert [r['run_id'] for r in d['runs']] == ['m1__235U__P0__N64']
    assert d['environment'] and d['configs']['235U']['sha256'] == _sha(CFG['235U'])
    assert not any(x.name.startswith('.') for x in a.iterdir())       # no partial left


def test_smoke_sys_and_v6_records(smoke):
    assert smoke['code_b'] == 0 and smoke['code_v'] == 0
    unit = smoke['b'] / 'sys__235U__N64'
    with np.load(unit / 'result.npz', allow_pickle=False) as z:
        assert set(z.files) == NPZ_SYS
        assert z['rho_A'] < 0 and bool(z['V3_pass'])
    m = json.loads((unit / 'manifest.json').read_text())
    assert set(m) == MANIFEST
    assert set(m['record_body']) >= {'r0', 'rho', 'reactivity_coefficients', 'V2', 'V3',
                                     'system', 'derived'}
    with np.load(smoke['v'] / 'v6__235U__N64' / 'result.npz', allow_pickle=False) as z:
        assert list(z['excluded']) == [True, False] and bool(z['V6_pass'])


@pytest.mark.parametrize('status,passes', [('match', True), ('absent', True),
                                           ('unreadable', True), ('mismatch', False),
                                           ('bogus', False), (None, False)])
def test_summary_v1_h5_status(smoke, tmp_path, status, passes):
    """V1 accepts the pin statuses match, absent and unreadable (a CI user
    without read access to the ENDF h5 file) and refuses mismatch, an
    unknown status and a missing endf_h5 pin, naming 'endf_h5'."""
    import shutil
    base = tmp_path / '00runs'
    base.mkdir()
    run = base / 'm1'
    shutil.copytree(smoke['a'], run)
    for mf in run.glob('*/manifest.json'):
        m = json.loads(mf.read_text())
        h5 = m['pins']['endf_h5']
        if status is None:
            del m['pins']['endf_h5']
        elif status == 'unreadable':
            m['pins']['endf_h5'] = dict(path=h5['path'], status=status,
                                        expected_sha256=h5['expected_sha256'],
                                        errno=13, strerror='Permission denied')
        else:
            h5['status'] = status
        mf.write_text(json.dumps(m))
    out = base / 'summary'
    _main(['summary', '--runs', run, '--output-dir', out])
    v1 = json.loads((out / 'summary.json').read_text())['checks']['V1']
    assert v1['passed'] is passes
    if passes:
        assert v1['failures'] == []
    else:
        assert [f['mismatched'] for f in v1['failures']] == [['endf_h5']]


def test_summary_of_smoke_records(smoke):
    """A partial set: V7 names the missing planned run ids (exit 1); the V6
    exclusion reaches R1 of the zero-power run (MR10): no verdict, no band
    entry."""
    assert smoke['code_s'] == 1
    s = json.loads((smoke['s'] / 'summary.json').read_text())
    c = s['checks']
    assert c['V1']['passed'] and c['V2']['passed'] and c['V3']['passed'] and c['V4']['passed']
    assert c['V6']['passed'] and not c['V7']['passed'] and not s['passed']
    assert 'm1__235U__P0__N32' in c['V7']['missing_run_ids']
    assert not any('233U' in r for r in c['V7']['missing_run_ids'])    # the drivers' configs
    assert s['smoke'] is True and s['of_record'] is False and s['mesh_M'] == 64
    assert s['host_labels'] == ['test author smoke']
    w_ex = c['V6']['values']['v6__235U__N64']['excluded_below']
    assert len(w_ex) == 1 and w_ex[0] == pytest.approx(1.5e-3, rel=1e-6)
    rd = s['readings']['m1__235U__P0__N64']
    hit = [(cv['key'], p) for cv in rd['r1'] for p in cv['points']
           if p['omega_model'] == w_ex[0]]
    assert hit, 'the excluded frequency is a digitized point of the zero-power run'
    for key, p in hit:
        assert p['excluded_v6'] is True and p['consistent'] is None
    others = [p for cv in rd['r1'] for p in cv['points'] if p['omega_model'] != w_ex[0]]
    assert others and not any(p['excluded_v6'] for p in others)
    for cv in rd['r1']:
        n_b1 = sum(1 for p in cv['points'] if p['band'] == 'B1' and not p['excluded_v6']
                   and not p['ambiguous'])
        assert cv['bands']['unambiguous']['B1'].get('n', 0) == n_b1
    assert set(rd) == {'r1', 'r2', 'r3', 'r5', 'e3', 'model'}
    r0 = s['r0']['sys__235U__N64']
    assert [x['id'] for x in r0['comparisons']] == ['e1_table1', 'e3_table2', 'robinson_fry_1969']
    assert r0['facts']['beta_circ'] == pytest.approx(0.00414, rel=0.02)


# =============================================================================
# the records of record (gitignored 00runs/; skipped when absent)
# =============================================================================
_MARKER = RECORD_DATE / 'p5c-summary-M4096' / 'summary.json'


@functools.lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT / common).resolve().parent
                cands.append(main / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c / _MARKER):
            return c
    return None


@pytest.fixture(scope='module')
def record():
    root = _runs_root()
    if root is None or not readable_dir(root / RECORD_DATE / 'p5c-run-M4096'):
        pytest.skip('P5c records of record absent (gitignored 00runs/)')
    return dict(run=root / RECORD_DATE / 'p5c-run-M4096',
                summary=root / _MARKER)


def _compare(a, b, path, exact, out):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append((path, 'keys', sorted(set(a) ^ set(b))))
            return
        for k in a:
            _compare(a[k], b[k], f'{path}/{k}', exact, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, 'length'))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f'{path}[{i}]', exact, out)
    elif isinstance(a, float) and isinstance(b, float) and not exact:
        if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-13):
            out.append((path, a, b))
    elif a != b or type(a) is not type(b):
        out.append((path, a, b))


def test_record_summary_reproduces(record, tmp_path):
    """summary of the M = 4096 run of record equals the stored summary
    (script_sha256 aside); exact on the native kernel (the record's), floats
    within 1e-10 relative under a forced OPENBLAS_CORETYPE."""
    out = _runs_dir(tmp_path) / 'sum'
    assert _main(['summary', '--runs', record['run'], '--output-dir', out]) == 0
    new = json.loads((out / 'summary.json').read_text())
    old = json.loads(record['summary'].read_text())
    for d in (new, old):
        d.pop('script_sha256')
    exact = not os.environ.get('OPENBLAS_CORETYPE')
    diffs = []
    _compare(new, old, '', exact, diffs)
    assert diffs == [], diffs[:10]
    if exact:
        assert json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)


def test_record_summary_facts(record):
    s = json.loads(record['summary'].read_text())
    assert s['passed'] and s['of_record'] and not s['smoke'] and s['mesh_M'] == 4096
    assert s['commits'] == [RECORD_COMMIT] and s['tree_dirty'] == [False]
    assert s['n_runs'] == 217 and s['checks']['V7']['missing_run_ids'] == []
    assert s['checks']['V7']['n_planned'] == 217
    assert all(c['passed'] for c in s['checks'].values())
    assert s['configs'] == {f: dict(path=f'configs/feedback/msre_{f[:3]}u.yaml', sha256=_sha(CFG[f]))
                            for f in ('233U', '235U')}


def _record_unit(record, rid):
    d = record['run'] / rid
    with np.load(d / 'result.npz', allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    return arr, json.loads((d / 'manifest.json').read_text())


@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_record_r6_is_point_kinetics(record, fuel):
    a, m = _record_unit(record, f'r6__{fuel}__N64')
    y = np.array(PF9_YIELDS[fuel])
    H = _pk_transfer(a['omega'], LAMBDA_GEN[fuel], BETA_T[fuel]*y/y.sum(), PF9_LAMBDA[fuel])
    np.testing.assert_allclose(a['K_rho'], H, rtol=1e-8)
    assert m['commit'] == RECORD_COMMIT and m['pins']['config_sha256'] == _sha(CFG[fuel])


def test_record_readings_re_derived_from_the_arrays(record):
    """R0 beta_circ and the R2/R3 model readings of one run at mesh M,
    re-derived here from the npz arrays (own arg max, parabola, dip)."""
    s = json.loads(record['summary'].read_text())
    a, m = _record_unit(record, 'sys__235U__N4096')
    n = 4096
    lam = np.array(PF9_LAMBDA['235U'])
    dx = L_CM/n
    bc = float(np.sum(lam[:, None]*np.asarray(a['C0']).reshape(6, n)*dx)) / \
        float(np.sum(NSF*np.asarray(a['phi0']).reshape(n)*dx))
    assert s['r0']['sys__235U__N4096']['facts']['beta_circ'] == pytest.approx(bc, rel=1e-12)
    k, mk = _record_unit(record, 'm1__235U__P8__rT0p5__N4096')
    assert float(k['rho_A']) == float(a['rho_A'])
    assert np.array_equal(k['K_rho'], k['power']/k['rho_A'])
    om, mag = k['omega'], np.abs(k['K_rho'])
    win = np.flatnonzero((om >= 1e-3) & (om <= 0.15))
    i = int(win[np.argmax(mag[win])])
    assert win[0] < i < win[-1]
    c = np.polyfit(np.log10(om[i - 1:i + 2]), np.log10(mag[i - 1:i + 2]), 2)
    model = s['readings']['m1__235U__P8__rT0p5__N4096']['model']
    assert model['peak']['omega'] == pytest.approx(10**(-c[1]/(2*c[0])), rel=1e-9)
    dwin = [j for j in range(1, om.size - 1) if 0.15 <= om[j] <= 0.40
            and mag[j] < mag[j - 1] and mag[j] < mag[j + 1]]
    j = min(dwin, key=lambda q: mag[q])
    left = np.flatnonzero((om >= 0.08) & (om < om[j]))
    right = np.flatnonzero((om > om[j]) & (om <= 0.6))
    R = mag[j]/math.sqrt(mag[left].max()*mag[right].max())
    assert model['dip']['omega'] == om[j] and model['dip']['R'] == pytest.approx(R, rel=1e-12)


# =============================================================================
# the P5c module stays as pinned (void replication RC/RD) and plans P5c's 217
# units; the P6c plant script (scripts/msre_feedback_plant.py) has its own
# tests in tests/test_msre_feedback_plant.py
# =============================================================================
VOID_CONFIGS = ('configs/void/msre_void_model.yaml', 'configs/void/msre_void_closed_loop.yaml')
# sha256 of the sorted run ids, one per line, of the P5c run directories of
# record (00runs/feedback/2026-11-09/p5c-run-M<M>/, 217 each)
P5C_PLAN_SHA = {1024: 'c0adbb6ccbad9c4cd17834751737eb57de1f43945af19b1110bdc2412b87997f',
                2048: '7d52a025a47e1a2ca18629e487531d84cd1625899166865abdaaefad76fe2a5f',
                4096: '0b06e5f242defc4ad340cb5f257fb545ac4ff625216b1f25e39843b9d0e68c04'}


@pytest.mark.parametrize('cfg', VOID_CONFIGS)
def test_script_is_the_void_configs_pin(cfg):
    """scripts/msre_feedback_compare.py is byte-identical to what the void
    replication configs pin (model.script, model.script_sha256): a change
    to the P5c script breaks RC/RD's records, so it fails here first."""
    d = yaml.safe_load((ROOT / cfg).read_text(encoding='utf-8'))['model']
    assert d['script'] == 'scripts/msre_feedback_compare.py'
    assert _sha(SCRIPT) == d['script_sha256']


@pytest.mark.parametrize('M', [1024, 2048, 4096])
def test_plan_ids_are_the_p5c_record_list(M):
    """plan() at each mesh of the ladder: the 217 ids of the P5c run of
    record (hash of its directory list)."""
    cfgs = {f: _cfg(f) for f in ('235U', '233U')}
    ids = sorted(u.run_id for u in MC.plan(cfgs, {f: _curves(f) for f in cfgs}, M))
    assert len(ids) == 217
    assert hashlib.sha256('\n'.join(ids).encode()).hexdigest() == P5C_PLAN_SHA[M]


@pytest.mark.parametrize('M', [1024, 2048, 4096])
def test_record_plan_is_the_record_dirs(record, M):
    d = record['run'].parent / f'p5c-run-M{M}'
    if not readable_dir(d):
        pytest.skip(f'P5c run directory M = {M} absent')
    cfgs = {f: _cfg(f) for f in ('235U', '233U')}
    ids = {u.run_id for u in MC.plan(cfgs, {f: _curves(f) for f in cfgs}, M)}
    assert ids == {x.name for x in d.iterdir() if x.is_dir() and not x.name.startswith('.')}
