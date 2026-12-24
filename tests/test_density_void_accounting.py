"""msrnoise.density_void and msrnoise.feedback, card TASK-20261211-02 phase
DV2: one accounting of each physical effect (registry, ChannelSet,
attributed modes, rules A-D and F, the accounting record).

Criteria of the card (AC-0 to AC-6), written from the card (D6, D7), never
from the implementation's own probes:

* AC-0 without a ChannelSet, SaltExpansion, attributed mode or driver other
       than the inlet mode, every kernel array and record is byte for byte
       that of the base tree (master 02ea746b, before DV2), run in a child
       process on an export of that commit's src (skipped when the
       repository or the commit is not at hand); no record gains
       'accounting'; ProductionChannels(..., salt_effect='salt_temperature')
       describes as the default (no new key);
* AC-1 ChannelSet((p,)) byte for byte p alone (channel arrays, augmented
       block, every kernel array on both routes) for p the D10 production
       channels, DERIV_ABS and SaltExpansion(2.0e-4, S-mix) on tZ 64 and
       tN2 32; ChannelSet((P_s, E-mix)): B_T within 4 ulp (4 x 2^-52) of the
       largest entry of the parts' B_T sum, the salt reactivity within 1e-6
       relative of the parts' sum, RT-1's three rules on tZ and tN2 at 16
       cells (route B assembled here as the sum of the two parts' columns);
* AC-2 the card's table, rows 1-5, 7-9, 11-13 (rows 7-13 on route
       'augmented', route 'loop' and augmented_block(..., modes=)); rows 6
       and 10 with DV3's VoidChannels (they skipped until DV3; since DV3
       they run unconditionally, and tests/test_density_void_void.py adds
       row 6's record and row 10 on every kernel entry); rule B and rule F
       on duck-typed void stubs as far as the card defines them;
* AC-3 the accounting record of rows 2, 9, 11, 13 (row 13 through
       density_void.accounting, since D7 gives its kernel record no key);
* AC-4 an attributed column byte for byte its wrapped mode's (both routes,
       tZ 64; also at_power.kernel on AP-M 32);
* AC-5 at_power.kernel on the AP-M state with P: rows 8 and 13; the
       ChannelSet((P_s, Dv)) refusal (A); at_power.solve accepts a set
       holding E (DV4; refused until then) and a set of production and
       derivative parts;
* AC-6 time_domain.from_noise_system refuses a ChannelSet, integrate and
       discrete_kernel an attributed mode.

Mutants of the card (MA1-MA7) and of the implementer (MA8-MA18) are named
in the docstrings of the tests that kill them.

Additions of the test author (each named in its docstring): the registry
names exactly the card's; overlaps() symmetric on a pair table (with
'void_x' and 'salt_temperature_x'); the reverse orders of rows 1 and 8
(rule A and B in both directions); the effects of each channel class at
zero and nonzero coefficients; salt_effect refusals; the one-part identity
on a part whose arrays hold -0.0 (S-leak; a set summed from zeros gives
+0.0); a set of production salt and derivative graphite parts at power.
Rule B extends to drivers (owner ruling 2026-12-14, REV-a35f62c-01): an
attributed mode whose effect overlaps a driver mode's (the inlet mode,
DV3's PressureMode, any mode with role 'driver') is refused, in either
mode order, on every kernel entry; drivers stay free of each other (rule
C). Mutants of the implementer's round 2 (MB1-MB11) are named in the
docstrings of the tests that kill them, as are the verifier's V1, V2, V9.

AC-0 runs both sides, base and head, in child processes launched with one
explicit environment (the six thread variables at AC0_THREADS, GIT_*
stripped; REV-79727a0-05): loop-route K depends on the OpenBLAS thread
count (NRH 18), so a side computed in the pytest process would follow
whatever thread variables an earlier module left behind.
"""
from __future__ import annotations

import dataclasses
import functools
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from msrnoise import density_void as dv, feedback as fb, noise_sim as ns

import density_void_exact as dx
import feedback_exact as fx

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
BASE_COMMIT = '02ea746b'    # master before DV2 (the card's AC-0 base)

BV = 2.0e-4                 # card: beta_V of every check
EPS = fx.EPS
OMEGAS = (1e-4, 1e-2, 1.0, 1e2)     # RT-1's omega
ULP4 = 4.0*2.0**-52                 # AC-1: 4 ulp of the largest entry
REACT_RTOL = 1e-6                   # AC-1: salt reactivity of the set

CARD_EFFECTS = {'salt_temperature', 'salt_temperature.density', 'salt_temperature.spectral',
                'graphite_temperature', 'void', 'void.temperature', 'void.pressure',
                'void.gas_mass', 'inlet_temperature'}


# ===========================================================================
# helpers
# ===========================================================================

def same_bits(a, b) -> bool:
    if sp.issparse(a):
        a = a.toarray()
    if sp.issparse(b):
        b = b.toarray()
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def thermal(system, r_T=0.5, nodes=1):
    th = fx.thermal_params(system, r_T)
    return fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                           graphite_heat_capacity_J_per_K=th['Mg'],
                           conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                           loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                           nodes=nodes)


def model(system, channels, r_T=0.5, nodes=1):
    return fb.FeedbackModel(thermal(system, r_T, nodes), channels)


# the card's AC-2 objects
def P():
    return fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G)


def P_s():
    return fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G, salt_effect='salt_temperature.spectral')


def P_0():
    return fb.ProductionChannels(0.0, 0.0)


def Dv():
    return fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S, sigma_a_graphite_per_cm_K=fx.A_G)


def Dn(system):
    return fb.density_channels(BV, {'sigma_a': 1.0}, system)


def E(shares=None, bv=BV):
    return dv.SaltExpansion(bv, dict(dx.S_ONE if shares is None else shares))


def E_prime():
    return E(bv=1.0e-4)


def m_mode(name='m'):
    return ns.absorption_mode(name)


def dets(system):
    return [ns.Detector(f'g{g}', groups=g) for g in range(system.G)]


def all_modes(system):
    modes = list(fx.fixture_modes(system))
    if system.kind == 'flowing':
        modes.append(fb.inlet_temperature_mode('T_in'))
    return modes


def kernel_arrays(out) -> dict:
    return {k: v for k, v in out.items() if isinstance(v, np.ndarray)}


def assert_kernels_bitwise(a, b):
    ka, kb = kernel_arrays(a), kernel_arrays(b)
    assert set(ka) == set(kb)
    for k in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'power', 'states'):
        assert k in ka, k
    for k in ka:
        assert same_bits(ka[k], kb[k]), k


def tz(n=16):
    return fx.system_by_key(('tZ', n))


# ===========================================================================
# the registry and overlaps (D6)
# ===========================================================================

def test_registry_names_are_the_cards():
    """D6, addition: EFFECTS names exactly the card's registry (salt
    temperature with .density and .spectral, graphite temperature, void with
    .temperature, .pressure and .gas_mass, inlet temperature)."""
    assert set(dv.EFFECTS) == CARD_EFFECTS


OVERLAP_TABLE = (
    ('salt_temperature', 'salt_temperature', True),
    ('salt_temperature', 'salt_temperature.density', True),
    ('salt_temperature', 'salt_temperature.spectral', True),
    ('salt_temperature.density', 'salt_temperature.spectral', False),
    ('salt_temperature', 'graphite_temperature', False),
    ('void', 'void.pressure', True),
    ('void', 'void.gas_mass', True),
    ('void.temperature', 'void.pressure', False),
    ('void', 'void_x', False),
    ('salt_temperature', 'salt_temperature_x', False),
    ('salt_temperature', 'salt_temperatures', False),
    ('void', 'inlet_temperature', False),
)


@pytest.mark.parametrize('a, b, want', OVERLAP_TABLE)
def test_overlaps_pair_table_both_orders(a, b, want):
    """D6: two names overlap when equal or one is the other followed by '.'.
    Both argument orders give the same answer. Kills MA1 (equality only:
    the parent-child pairs), MA2 (plain-string prefix: 'void_x',
    'salt_temperature_x') and MA8 (one-directional overlap)."""
    assert dv.overlaps(a, b) is want
    assert dv.overlaps(b, a) is want


# ===========================================================================
# effects of the channel classes (D6) and salt_effect
# ===========================================================================

def test_effects_of_channel_classes():
    """D6, addition: a production or derivative salt coefficient carries
    salt_effect, its graphite coefficient graphite_temperature, a
    SaltExpansion salt_temperature.density; a part with every coefficient
    exactly 0.0 carries no effect. Kills MA3 (zero parts carry effects)
    and MA7 (salt_effect ignored)."""
    assert set(P().effects) == {'salt_temperature', 'graphite_temperature'}
    assert set(P_s().effects) == {'salt_temperature.spectral', 'graphite_temperature'}
    assert set(fb.ProductionChannels(fx.ALPHA_S, 0.0).effects) == {'salt_temperature'}
    assert set(fb.ProductionChannels(0.0, fx.ALPHA_G).effects) == {'graphite_temperature'}
    assert tuple(P_0().effects) == ()
    assert set(Dv().effects) == {'salt_temperature', 'graphite_temperature'}
    assert set(fb.DerivativeChannels(nu_sigma_f_salt_per_cm_K=-1e-6).effects) == {
        'salt_temperature'}
    assert set(fb.DerivativeChannels(sigma_a_graphite_per_cm_K=fx.A_G,
                                     salt_effect='salt_temperature.spectral').effects) == {
        'graphite_temperature'}
    assert set(fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S,
                                     salt_effect='salt_temperature.spectral').effects) == {
        'salt_temperature.spectral'}
    assert tuple(fb.DerivativeChannels().effects) == ()
    assert set(Dn(tz()).effects) == {'salt_temperature'}
    assert set(E().effects) == {'salt_temperature.density'}
    assert tuple(E(dx.S_MIX, 0.0).effects) == ()
    cs = dv.ChannelSet((P_s(), E()))
    assert set(cs.effects) == {'salt_temperature.spectral', 'graphite_temperature',
                               'salt_temperature.density'}
    assert dv.ChannelSet((P_0(), E(dx.S_MIX, 0.0))).is_zero
    assert not dv.ChannelSet((P_0(), E())).is_zero


A_PER_GROUP = 8.712e-7      # 1/(cm K), the size of fx.A_S
PER_GROUP_ROWS = (
    ('sigma_a_salt_per_cm_K', 'salt_temperature'),
    ('nu_sigma_f_salt_per_cm_K', 'salt_temperature'),
    ('sigma_a_graphite_per_cm_K', 'graphite_temperature'),
    ('nu_sigma_f_graphite_per_cm_K', 'graphite_temperature'),
)


@pytest.mark.parametrize('key, effect', PER_GROUP_ROWS)
def test_effects_per_group_row(key, effect):
    """D6, REV-79727a0-01: a two-group derivative row that is 0.0 in group
    0 and nonzero only in group 1 carries its effect (salt rows the salt
    effect, graphite rows graphite_temperature); a salt row of that kind
    meets rule A beside SaltExpansion (ChannelSet((Dv_2G, E)) refused, both
    orders) and rule B against an attributed salt_temperature.density mode
    on tN2 16. Kills the verifier's V9 (group 0 only)."""
    d = fb.DerivativeChannels(**{key: [0.0, -A_PER_GROUP]})
    assert set(d.effects) == {effect}
    assert not d.is_zero
    if effect != 'salt_temperature':
        dv.ChannelSet((d, E()))
        return
    for parts in ((d, E()), (E(), d)):
        _refused_set(parts, 'salt_temperature', 'salt_temperature.density', 'derivative',
                     'expansion')
    s = fx.system_by_key(('tN2', 16))
    with pytest.raises(ValueError, match='rule B'):
        fb.kernel(s, model(s, d), [dv.attributed(m_mode(), 'salt_temperature.density')],
                  dets(s), [1.0])


@pytest.mark.parametrize('bad', ['salt', 'salt_temperature.density', 'graphite_temperature',
                                 'void', '', None])
def test_salt_effect_refusals(bad):
    """D6, addition: salt_effect is 'salt_temperature' (the total) or
    'salt_temperature.spectral'; any other value is a ValueError, on both
    channel classes."""
    with pytest.raises(ValueError, match='salt_effect'):
        fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G, salt_effect=bad)
    with pytest.raises(ValueError, match='salt_effect'):
        fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S, salt_effect=bad)


def test_salt_effect_is_keyword_only():
    """D6: salt_effect is keyword-only (a third positional argument of
    ProductionChannels is refused)."""
    with pytest.raises(TypeError):
        fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G, 'salt_temperature.spectral')


# ===========================================================================
# AC-0 records unchanged without the new types
# ===========================================================================

PROD_DEFINITION = ('dnu_sigma_f,g = nu_sigma_f,g (alpha_salt T + alpha_graphite Gamma) in '
                   'every group and cell of a node; dsigma_a = 0')


def test_ac0_describe_without_salt_effect_key():
    """AC-0: ProductionChannels(..., salt_effect='salt_temperature')
    describes as the default, which is today's dict (no salt_effect key);
    DerivativeChannels the same; the spectral value adds the key (D6).
    Kills MA18 (salt_effect always written)."""
    want = dict(form='production', alpha_salt_per_K=fx.ALPHA_S,
                alpha_graphite_per_K=fx.ALPHA_G, definition=PROD_DEFINITION)
    assert P().describe() == want
    assert fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G,
                                 salt_effect='salt_temperature').describe() == want
    assert P_s().describe() == dict(want, salt_effect='salt_temperature.spectral')
    d0 = Dv().describe()
    assert 'salt_effect' not in d0
    assert fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S, sigma_a_graphite_per_cm_K=fx.A_G,
                                 salt_effect='salt_temperature').describe() == d0
    ds = fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S, sigma_a_graphite_per_cm_K=fx.A_G,
                               salt_effect='salt_temperature.spectral').describe()
    assert ds == dict(d0, salt_effect='salt_temperature.spectral')


@pytest.mark.parametrize('chan', ['P', 'Dv', 'Dn'])
def test_ac0_no_accounting_key_without_new_types(chan):
    """AC-0, D7: with production, derivative or density channels, untagged
    modes and the inlet mode (a driver but not a PressureMode), neither
    kernel route nor augmented_block (with and without modes) records
    'accounting'. Kills MA11 (the record always emitted)."""
    s = tz(16)
    ch = {'P': P(), 'Dv': Dv(), 'Dn': Dn(s)}[chan]
    fm = model(s, ch)
    modes = all_modes(s)
    for route in ('augmented', 'loop'):
        k = fb.kernel(s, fm, modes, dets(s), [1.0], route=route)
        assert 'accounting' not in k['record'], route
    assert 'accounting' not in fb.augmented_block(s, fm, 1.0)['record']
    assert 'accounting' not in fb.augmented_block(s, fm, 1.0, modes)['record']


# --- AC-0 byte identity against the base tree --------------------------------

_AC0_CHILD = r'''
import json, sys
import numpy as np
import scipy.sparse as sp
from msrnoise import feedback as fb, noise_sim as ns, at_power
import feedback_exact as fx
import at_power_exact as apx


def canon(x):
    if sp.issparse(x):
        x = x.toarray()
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return ['objarray', list(x.shape), [canon(v) for v in x.ravel().tolist()]]
        x = np.ascontiguousarray(x)
        return ['ndarray', x.dtype.str, list(x.shape), x.tobytes().hex()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        return ['f', x.hex()]
    if isinstance(x, complex):
        return ['c', x.real.hex(), x.imag.hex()]
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    return ['repr', repr(x)]


def thermal(s, r_T, nodes):
    th = fx.thermal_params(s, r_T)
    return fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                           graphite_heat_capacity_J_per_K=th['Mg'],
                           conductance_W_per_K=th['hA'], salt_power_fraction=th['gamma'],
                           loop_return_fraction_T=r_T, sink_conductance_W_per_K=th['Ks'],
                           nodes=nodes)


def modes_of(s):
    m = list(fx.fixture_modes(s))
    if s.kind == 'flowing':
        m.append(fb.inlet_temperature_mode('T_in'))
    return m


def compute():
    out = {}
    W = (1e-2, 1.0, 1e2)
    chans = {'P': lambda s: fb.ProductionChannels(fx.ALPHA_S, fx.ALPHA_G),
             'Dv': lambda s: fb.DerivativeChannels(sigma_a_salt_per_cm_K=fx.A_S,
                                                   sigma_a_graphite_per_cm_K=fx.A_G),
             'Dn': lambda s: fb.density_channels(2.0e-4, {'sigma_a': 1.0}, s)}
    cases = ((('tZ', 32), 'P', 1), (('tZ', 32), 'Dv', 'cells'), (('tZ', 32), 'Dn', 1),
             (('tN2', 16), 'P', 1), (('tN2', 16), 'Dn', 'cells'), (('tS', 16), 'P', 1))
    for key, cname, nodes in cases:
        s = fx.system_by_key(key)
        ch = chans[cname](s)
        fm = fb.FeedbackModel(thermal(s, 0.5, nodes), ch)
        modes, ds = modes_of(s), fx.fixture_detectors(s)
        tag = f'{key[0]}{key[1]}-{cname}-{nodes}'
        out[f'{tag}-describe'] = canon(dict(ch=ch.describe(), model=fm.describe()))
        for route in ('augmented', 'loop'):
            out[f'{tag}-kernel-{route}'] = canon(fb.kernel(s, fm, modes, ds, W, route=route,
                                                           return_states=True))
        out[f'{tag}-ab'] = canon(fb.augmented_block(s, fm, 1.0, modes))
        out[f'{tag}-ab0'] = canon(fb.augmented_block(s, fm, 1.0))
        if key[0] == 'tZ' and cname == 'P':
            out[f'{tag}-reactivity'] = canon(fb.reactivity_coefficients(s, fm))
    s = apx.ap_m(32)
    th = fb.ThermalModel(power_W=apx.P0_W, salt_heat_capacity_J_per_K=apx.MF,
                         graphite_heat_capacity_J_per_K=apx.MG, conductance_W_per_K=apx.HA,
                         salt_power_fraction=apx.GAMMA, loop_return_fraction_T=0.0, nodes=1)
    st = at_power.solve(s, fb.FeedbackModel(th, fb.ProductionChannels(apx.ALPHA_S, apx.ALPHA_G)))
    modes = [ns.absorption_mode('abs'), ns.fission_mode('fis'), fb.inlet_temperature_mode('T_in')]
    ds = [ns.Detector('d0', groups=0)]
    for route in ('augmented', 'loop'):
        out[f'APM-kernel-{route}'] = canon(at_power.kernel(st, modes, ds, W, route=route,
                                                           return_states=True))
    out['APM-ab'] = canon(at_power.augmented_block(st, 1.0, modes))
    return out


if __name__ == '__main__':
    with open(sys.argv[1], 'w') as f:
        json.dump(compute(), f)
'''


THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
AC0_THREADS = '1'           # one pinned value for both AC-0 children


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _ac0_env(src_dir) -> dict:
    """The one environment of an AC-0 child (REV-79727a0-05): the parent's
    without GIT_* (the kernel choice, OPENBLAS_CORETYPE, and numpy's
    dispatch variable pass through), the six thread variables pinned to
    AC0_THREADS whatever the parent holds, PYTHONPATH the side's src and
    the tests directory (feedback_exact, at_power_exact)."""
    env = _clean_env()
    env.update({k: AC0_THREADS for k in THREAD_VARS})
    env.update(PYTHONPATH=os.pathsep.join([str(src_dir), str(TESTS_DIR)]),
               PYTHONDONTWRITEBYTECODE='1')
    return env


def _first_difference(a, b, path='') -> str | None:
    if type(a) is not type(b):
        return f'{path}: type {type(a).__name__} != {type(b).__name__}'
    if isinstance(a, dict):
        if set(a) != set(b):
            return f'{path}: keys {sorted(set(a) ^ set(b))}'
        for k in a:
            d = _first_difference(a[k], b[k], f'{path}/{k}')
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path}: length {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_difference(x, y, f'{path}[{i}]')
            if d:
                return d
        return None
    if path.endswith('/record/environment/msrnoise'):   # each tree records its own package version
        import msrnoise
        return None if b == msrnoise.__version__ and a.count('.') == 2 else f'{path}: {a} and {b}'
    return None if a == b else f'{path}: {str(a)[:80]} != {str(b)[:80]}'


def test_ac0_bitwise_against_the_base_tree(tmp_path):
    """AC-0: with no ChannelSet, SaltExpansion, attributed mode or
    PressureMode, every array and record of feedback.kernel (both routes,
    return_states), augmented_block (with and without modes),
    reactivity_coefficients, and at_power.kernel and augmented_block on the
    AP-M state is byte for byte the base tree's (BASE_COMMIT, master before
    DV2): production, derivative and density channels on tZ 32, tN2 16 and
    tS 16, nodes 1 and 'cells'. Both sides run as child processes of one
    script with one pinned environment (_ac0_env; REV-79727a0-05): the base
    on `git archive BASE_COMMIT src` (GIT_* stripped), the head on the src
    of the msrnoise this process imported; each child's msrnoise is probed.
    Skipped when git, the repository or the commit is not at hand (e.g. a
    cluster job tree). Kills MA11 (an extra record key) and MA18 (an extra
    describe key) as well."""
    env = _clean_env()
    try:
        p = subprocess.run(['git', '-C', str(REPO_DIR), 'archive', '--format=tar', BASE_COMMIT,
                            'src'], capture_output=True, env=env, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        pytest.skip(f'git not usable here: {e}')
    if p.returncode != 0:
        pytest.skip(f'base commit {BASE_COMMIT} not at hand: '
                    f'{p.stderr.decode(errors="replace")[:200]}')
    base = tmp_path/'base'
    base.mkdir()
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        tf.extractall(base, filter='data')
    script = tmp_path/'ac0_child.py'
    script.write_text(_AC0_CHILD)
    sides = {'base': base/'src', 'head': Path(dv.__file__).resolve().parents[1]}
    assert sides['base'] != sides['head']
    procs, envs = {}, {}
    for name, src in sides.items():
        envs[name] = _ac0_env(src)
        procs[name] = subprocess.Popen([sys.executable, '-B', str(script),
                                        str(tmp_path/f'{name}.json')],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, env=envs[name], cwd=str(tmp_path))
    res = {}
    for name, pr in procs.items():
        try:
            _, err = pr.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            pr.kill()
            pr.communicate()
            raise
        assert pr.returncode == 0, (name, err[-3000:])
        probe = subprocess.run(
            [sys.executable, '-B', '-c',
             'import os, msrnoise.feedback as m; print(m.__file__); '
             f'print(",".join(os.environ[k] for k in {THREAD_VARS!r}))'],
            capture_output=True, text=True, env=envs[name], cwd=str(tmp_path), timeout=120)
        lines = probe.stdout.split()
        assert lines and Path(lines[0]).resolve().is_relative_to(sides[name].resolve()), \
            (name, probe.stdout, probe.stderr[-500:])
        assert lines[1] == ','.join([AC0_THREADS]*len(THREAD_VARS)), (name, probe.stdout)
        res[name] = json.loads((tmp_path/f'{name}.json').read_text())
    assert set(res['base']) == set(res['head'])
    for k in res['base']:
        d = _first_difference(res['base'][k], res['head'][k], k)
        assert d is None, d


def test_ac0_child_environment_is_pinned(monkeypatch):
    """REV-79727a0-05: the AC-0 child environment does not follow the
    parent's thread variables (an earlier module, scripts/inverse_study.py,
    sets all six to '1' at import) nor carry GIT_*: unset, '1' and '6' in
    the parent give the same child values, AC0_THREADS on all six."""
    seen = []
    for val in (None, '1', '6'):
        for k in THREAD_VARS:
            if val is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, val)
        monkeypatch.setenv('GIT_DIR', '/nonexistent')
        e = _ac0_env(TESTS_DIR)
        assert not any(k.startswith('GIT_') for k in e)
        seen.append(tuple(e[k] for k in THREAD_VARS))
    assert seen == [(AC0_THREADS,)*len(THREAD_VARS)]*3


# ===========================================================================
# AC-1 ChannelSet: one part bitwise; two parts summed
# ===========================================================================

AC1_SYSTEMS = (('tZ', 64), ('tN2', 32))


def _ac1_part(name, s):
    return {'P_D10': P(), 'DERIV_ABS': Dv(), 'E_mix': E(dx.S_MIX), 'E_leak': E(dx.S_LEAK),
            'E_xs': E(dx.S_XS_ONLY)}[name]


@pytest.mark.parametrize('key', AC1_SYSTEMS, ids=lambda k: f'{k[0]}{k[1]}')
@pytest.mark.parametrize('pname', ['P_D10', 'DERIV_ABS', 'E_mix', 'E_leak'])
def test_ac1_one_part_bitwise(key, pname):
    """AC-1: ChannelSet((p,)) is p alone byte for byte: the channel arrays
    (derivatives; with salt expansion leakage_derivatives' and
    removal_derivatives' effect through B_T), augmented_block (matrix, B_T,
    coupling, rhs), every kernel array on both routes (return_states), and
    reactivity_coefficients; nodes 1, r_T 0.5, the fixture modes (inlet on
    flowing) and detectors. Addition: E_leak (S-leak: sigma_a and nu_sigma_f
    shares 0) has -0.0 channel entries, so a set summed from zeros (+0.0)
    differs. Kills MA6 (first part only: not here, see the sum test) and
    MA9 (a set summed from zeros)."""
    s = fx.system_by_key(key)
    p = _ac1_part(pname, s)
    cs = dv.ChannelSet((p,))
    for a, b in zip(cs.derivatives(s), p.derivatives(s)):
        assert same_bits(a, b)
    if pname == 'E_leak':
        assert np.signbit(p.derivatives(s)[0]).any()      # the premise: -0.0 entries
    ma, mb = model(s, cs), model(s, p)
    modes, ds = all_modes(s), fx.fixture_detectors(s)
    aa = fb.augmented_block(s, ma, 1.0, modes)
    ab = fb.augmented_block(s, mb, 1.0, modes)
    for k in ('matrix', 'A', 'B_T', 'coupling', 'rhs'):
        if k in ab:
            assert same_bits(aa[k], ab[k]), k
    for route in ('augmented', 'loop'):
        assert_kernels_bitwise(fb.kernel(s, ma, modes, ds, OMEGAS, route=route,
                                         return_states=True),
                               fb.kernel(s, mb, modes, ds, OMEGAS, route=route,
                                         return_states=True))
    ra, rb = fb.reactivity_coefficients(s, ma), fb.reactivity_coefficients(s, mb)
    for k in ('alpha_salt_per_K', 'alpha_graphite_per_K', 'k0'):
        assert same_bits(ra[k], rb[k]), k


@pytest.mark.parametrize('key', [('tN2', 32)], ids=lambda k: f'{k[0]}{k[1]}')
def test_ac1_one_part_expansion_arrays_signed_zero(key):
    """AC-1, addition: a one-part set of SaltExpansion(2.0e-4, S-xs-only)
    on tN2 32 (removal share 0, so dscatter holds -0.0 off the diagonal):
    the set's channel arrays are the part's byte for byte, B_T too. Kills
    MA9 (a set summed from zeros)."""
    s = fx.system_by_key(key)
    p = E(dx.S_XS_ONLY)
    assert np.signbit(p.removal_derivatives(s)).any()   # the premise
    cs = dv.ChannelSet((p,))
    for a, b in zip(cs.derivatives(s), p.derivatives(s)):
        assert same_bits(a, b)
    for nodes in (1, 'cells'):
        a = fb.augmented_block(s, model(s, cs, nodes=nodes), 1.0)['B_T']
        b = fb.augmented_block(s, model(s, p, nodes=nodes), 1.0)['B_T']
        assert same_bits(a, b), nodes


@pytest.mark.parametrize('key', AC1_SYSTEMS, ids=lambda k: f'{k[0]}{k[1]}')
@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_ac1_two_parts_bt_sum(key, nodes, record_property):
    """AC-1: ChannelSet((P_s, SaltExpansion(2.0e-4, S-mix))): B_T within 4
    ulp (4 x 2^-52) of the largest entry of the sum of the parts' B_T, at
    omega 1 rad/s; the set's (dsigma_a, dnu_sigma_f) are the parts' sum in
    part order byte for byte; P_s's B_T is P's byte for byte (salt_effect is
    a label only). Kills MA6 (the first part only) and a salt_effect that
    changes the arithmetic."""
    s = fx.system_by_key(key)
    ps, e = P_s(), E(dx.S_MIX)
    cs = dv.ChannelSet((ps, e))
    (a1, f1), (a2, f2) = ps.derivatives(s), e.derivatives(s)
    a, f = cs.derivatives(s)
    assert same_bits(a, a1+a2) and same_bits(f, f1+f2)
    bt = fb.augmented_block(s, model(s, cs, nodes=nodes), 1.0)['B_T'].toarray()
    b1 = fb.augmented_block(s, model(s, ps, nodes=nodes), 1.0)['B_T']
    b2 = fb.augmented_block(s, model(s, e, nodes=nodes), 1.0)['B_T'].toarray()
    assert same_bits(b1, fb.augmented_block(s, model(s, P(), nodes=nodes), 1.0)['B_T'])
    want = b1.toarray()+b2
    scale = float(np.abs(want).max())
    assert scale > 0
    err = float(np.abs(bt-want).max())
    record_property('bt_err_over_max', err/scale)
    assert err <= ULP4*scale, err/scale
    # the expansion part must be visible next to the production part
    assert float(np.abs(b2).max()) > 1e-3*scale


@pytest.mark.parametrize('key', AC1_SYSTEMS, ids=lambda k: f'{k[0]}{k[1]}')
def test_ac1_two_parts_reactivity_sum(key, record_property):
    """AC-1: the set's reactivity_coefficients salt value within 1e-6
    relative of the sum of the parts' (the graphite value is P_s's alone,
    the same rule). Kills MA6."""
    s = fx.system_by_key(key)
    ps, e = P_s(), E(dx.S_MIX)
    r = fb.reactivity_coefficients(s, model(s, dv.ChannelSet((ps, e))))
    r1 = fb.reactivity_coefficients(s, model(s, ps))
    r2 = fb.reactivity_coefficients(s, model(s, e))
    for k in ('alpha_salt_per_K', 'alpha_graphite_per_K'):
        want = r1[k]+r2[k]
        rel = abs(r[k]-want)/abs(want)
        record_property(f'{k}_rel', rel)
        assert rel <= REACT_RTOL, (k, rel)
    # the two salt parts are of comparable size (the sum is not one part)
    assert abs(r2['alpha_salt_per_K']) > 1e-2*abs(r1['alpha_salt_per_K'])


def _route_b_set(s, th, nodes, modes, w):
    """Route B of ChannelSet((P_s, E-mix)) assembled here: the channel
    columns and the direct feedback power are linear in the channels, so
    R = R_P + R_E and S = T0 - Gp (E_P + E_E) - Gp P (R_P + R_E) = S_P + S_E
    - T0, with each part's route B from feedback_exact.route_b (D10
    production) and density_void_exact.route_b_expansion (S-mix)."""
    rp = fx.route_b(s, th, fx.PROD_D10, nodes, modes, w)
    re_ = dx.route_b_expansion(s, th, BV, dx.S_MIX, nodes, modes, w)
    part = fx.partition(s.mesh, nodes)
    T0, Gp, inlet = fx.thermal_matrix_rate(s, th, part, w)
    S = rp['S']+re_['S']-T0
    R = rp['R']+re_['R']
    Pm, _ = fx.node_power_rows(s, part)
    N = s.n*(s.G+s.C)
    noise_modes = [m for m in modes if isinstance(m, ns.Mode)]
    mr = ns.mode_responses(s, noise_modes, w)
    dxs, XT, Xms = [], [], []
    k = 0
    for m in modes:
        if isinstance(m, ns.Mode):
            Xm = np.concatenate([mr['delta_phi'][k].ravel(), mr['delta_c'][k].ravel()])
            k += 1
            rhs = Gp@(Pm@Xm+fx.mode_direct_power(s, part, m, w))
        else:
            Xm = np.zeros(N, dtype=complex)
            rhs = inlet.copy()
        theta = np.linalg.solve(S, rhs)
        dxs.append(Xm+R@theta)
        Xms.append(Xm)
        XT.append(np.abs(R)@np.abs(theta))
    return dict(dx=np.array(dxs), X_m=np.array(Xms), XT_theta=np.array(XT), S=S)


@functools.lru_cache(maxsize=None)
def _rt_case(name):
    import mpmath
    s = fx.system_by_key((name, 16))
    th = fx.thermal_params(s, 0.5)
    fm = model(s, dv.ChannelSet((P_s(), E(dx.S_MIX))), 0.5, 1)
    modes = tuple(all_modes(s))
    ds = fx.fixture_detectors(s)
    rows = [fx.detector_row(s, d) for d in ds]
    kA = fb.kernel(s, fm, modes, ds, OMEGAS, return_states=True)
    kL = fb.kernel(s, fm, modes, ds, OMEGAS, route='loop', return_states=True)
    N = s.n*(s.G+s.C)
    Gn = s.n*s.G
    per = []
    for w in OMEGAS:
        ab = fb.augmented_block(s, fm, w, modes)
        zC, sols, _ = fx.mp_solve(ab['matrix'], ab['rhs'])
        with mpmath.workdps(fx.DPS):
            KC = np.array([[complex(mpmath.fdot([mpmath.mpf(float(v)) for v in row],
                                                sols[m][:Gn]))
                            for m in range(len(modes))] for row in rows])
        rb = _route_b_set(s, th, 1, modes, w)
        per.append(dict(zC=zC, KC=KC, kap_aug=fx.kappa_1(ab['matrix']),
                        kap_A=fx.kappa_1(fx.open_matrix(s, w)), kap_S=fx.kappa_1_dense(rb['S']),
                        rb=rb))
    return dict(N=N, rows=rows, kA=kA, kL=kL, per=per, modes=modes)


@pytest.mark.parametrize('name', ['tZ', 'tN2'])
def test_ac1_rt1_three_rules_on_a_set(name, record_property):
    """AC-1: RT-1's three rules (tests/test_feedback_routes.py) for
    ChannelSet((P_s, SaltExpansion(2.0e-4, S-mix))) on tZ and tN2 at 16
    cells, nodes 1, r_T 0.5, RT-1's omega, the fixture modes (inlet
    included) and detectors: route A against the 50-digit route C (state
    and kernel forms, 10 kappa_1 eps); route B assembled here from both
    parts (_route_b_set) and the module's route 'loop' under route B's
    bound. Kills MA6 (route B holds both parts)."""
    c = _rt_case(name)
    N = c['N']
    wa = wb = wl = 0.0
    for k, w in enumerate(OMEGAS):
        p = c['per'][k]
        bound = fx.C_KAPPA*p['kap_aug']*EPS
        for m in range(len(c['modes'])):
            dC = p['zC'][m, :N]
            dA = c['kA']['states'][k, m, :N]
            r = float(np.abs(dA-dC).max()/(bound*np.abs(dC).max()))
            wa = max(wa, r)
            assert r <= 1.0, ('A', w, m, r)
            for j, row in enumerate(c['rows']):
                lim = bound*float(np.abs(row)@np.abs(dC[:row.size]))
                assert abs(c['kA']['K'][k, j, m]-p['KC'][j, m]) <= lim, ('A-K', w, m, j)
            rb = p['rb']
            xt = float(rb['XT_theta'][m].max())
            rbb = fx.C_KAPPA*EPS*(p['kap_A']*(float(np.abs(rb['X_m'][m]).max())+xt)
                                  + p['kap_S']*xt)
            r = float(np.abs(rb['dx'][m]-dC).max()/rbb)
            wb = max(wb, r)
            assert r <= 1.0, ('B', w, m, r)
            r = float(np.abs(c['kL']['states'][k, m, :N]-dC).max()/rbb)
            wl = max(wl, r)
            assert r <= 1.0, ('loop', w, m, r)
    record_property('rt_a_worst', wa)
    record_property('rt_b_worst', wb)
    record_property('rt_loop_worst', wl)


# ===========================================================================
# AC-2 the table; AC-3 the records
# ===========================================================================

def _refused_set(parts, *words):
    with pytest.raises(ValueError) as ei:
        dv.ChannelSet(tuple(parts))
    msg = str(ei.value)
    for w in words:
        assert w in msg, (w, msg)
    return msg


def test_ac2_row1_production_total_over_expansion():
    """AC-2 row 1: ChannelSet((P, E)) refused (rule A: salt_temperature over
    salt_temperature.density), the message naming the effect and both parts;
    addition: the reverse order (E, P) too. Kills MA1 (equality only) and
    MA8 (one-directional overlap)."""
    for parts in ((P(), E()), (E(), P())):
        _refused_set(parts, 'salt_temperature', 'salt_temperature.density', 'production',
                     'expansion')


def test_ac2_row2_spectral_beside_expansion_accepted():
    """AC-2 row 2: ChannelSet((P_s, E)) accepted, also in a FeedbackModel.
    Kills MA7 (salt_effect ignored)."""
    s = tz()
    cs = dv.ChannelSet((P_s(), E()))
    fb.FeedbackModel(thermal(s), cs)


def test_ac2_row3_two_expansions_refused():
    """AC-2 row 3: ChannelSet((E, E')) refused (rule A), naming
    salt_temperature.density and both parts (two expansion parts)."""
    msg = _refused_set((E(), E_prime()), 'salt_temperature.density')
    assert msg.count('expansion') >= 2, msg


@pytest.mark.parametrize('which', ['Dv', 'Dn'])
def test_ac2_row4_derivative_total_over_expansion(which):
    """AC-2 row 4: ChannelSet((Dv, E)) and ChannelSet((Dn, E)) refused
    (rule A), naming the effect and both parts; addition: the reverse
    order. Kills MA1, MA8."""
    d = Dv() if which == 'Dv' else Dn(tz())
    for parts in ((d, E()), (E(), d)):
        _refused_set(parts, 'salt_temperature', 'salt_temperature.density', 'derivative',
                     'expansion')


def test_ac2_row5_zero_part_carries_no_effect():
    """AC-2 row 5: ChannelSet((P_0, E)) accepted (a zero part has no
    effect); its record lists salt_temperature.density as feedback of part
    1 and nothing of part 0. Kills MA3 (zero parts carry effects)."""
    s = tz()
    cs = dv.ChannelSet((P_0(), E()))
    k = fb.kernel(s, model(s, cs), [m_mode()], dets(s), [1.0])
    eff = k['record']['accounting']['effects']
    assert set(eff) == {'salt_temperature.density'}
    assert eff['salt_temperature.density']['role'] == 'feedback'
    assert eff['salt_temperature.density']['part'] == 1


ROUTES = ('augmented', 'loop', 'augmented_block')


def _call(route, s, fm, modes):
    """One kernel call on a route: feedback.kernel 'augmented' or 'loop', or
    augmented_block(..., modes=) at 1 rad/s; returns its record."""
    if route == 'augmented_block':
        return fb.augmented_block(s, fm, 1.0, modes)['record']
    return fb.kernel(s, fm, modes, dets(s), [1.0], route=route)['record']


ROUTE_STATE_WORDS = ('InletTemperatureMode',)


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_row7_expansion_with_density_mode_refused(route):
    """AC-2 row 7: E with attributed(m, 'salt_temperature.density')
    refused (rule B) on route 'augmented', route 'loop' and
    augmented_block(..., modes=); the message names the mode, the effect,
    the part and the state-variable route (the inlet-temperature mode).
    Kills MA4 (rule B skipped on route 'loop') and MA12 (rule B skipped in
    augmented_block)."""
    s = tz()
    with pytest.raises(ValueError) as ei:
        _call(route, s, model(s, E()), [dv.attributed(m_mode('m_dens'),
                                                      'salt_temperature.density')])
    msg = str(ei.value)
    for w in ("'m_dens'", 'salt_temperature.density', 'expansion', *ROUTE_STATE_WORDS):
        assert w in msg, (w, msg)


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_row8_total_covers_spectral(route):
    """AC-2 row 8: P with attributed(m, 'salt_temperature.spectral')
    refused (rule B: the parent covers it), naming the mode, the effect, the
    part and the state-variable route. Kills MA1 and MA4, MA12."""
    s = tz()
    with pytest.raises(ValueError) as ei:
        _call(route, s, model(s, P()), [dv.attributed(m_mode('m_spec'),
                                                      'salt_temperature.spectral')])
    msg = str(ei.value)
    for w in ("'m_spec'", 'salt_temperature.spectral', 'production', *ROUTE_STATE_WORDS):
        assert w in msg, (w, msg)


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_row8_reverse_child_part_parent_mode(route):
    """AC-2 row 8, addition (the other direction of rule B): P_s (part
    effect salt_temperature.spectral) with attributed(m,
    'salt_temperature') refused; so is E with attributed(m,
    'salt_temperature'). Kills MA8 (one-directional overlap)."""
    s = tz()
    for ch in (P_s(), E()):
        with pytest.raises(ValueError, match='salt_temperature'):
            _call(route, s, model(s, ch), [dv.attributed(m_mode(), 'salt_temperature')])


@pytest.mark.parametrize('route', ROUTES)
def test_set_attributed_rule_b_on_every_part(route):
    """Rule B on a ChannelSet, addition: with ChannelSet((P_s, E)) an
    attributed mode on salt_temperature.density (part 1's effect),
    salt_temperature.spectral (part 0's) or salt_temperature (both) is
    refused, naming the part that carries it; on inlet_temperature it is
    accepted. Kills a rule B that checks the first part only."""
    s = tz()
    fm = model(s, dv.ChannelSet((P_s(), E())))
    for eff, form in (('salt_temperature.density', 'expansion'),
                      ('salt_temperature.spectral', 'production'),
                      ('salt_temperature', 'production')):
        with pytest.raises(ValueError) as ei:
            _call(route, s, fm, [dv.attributed(m_mode(), eff)])
        assert eff in str(ei.value) and form in str(ei.value), (eff, str(ei.value))
    _call(route, s, fm, [dv.attributed(m_mode(), 'inlet_temperature')])


def _row9(route):
    s = tz()
    return _call(route, s, model(s, P_s()),
                 [dv.attributed(m_mode(), 'salt_temperature.density')])


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_ac3_row9_spectral_with_density_mode(route):
    """AC-2 row 9: P_s with attributed(m, 'salt_temperature.density')
    accepted; AC-3: the record lists salt_temperature.spectral and
    graphite_temperature as feedback of part 0 and
    salt_temperature.density as prescribed by m, each once, nothing
    unattributed. Kills MA7."""
    acc = _row9(route)['accounting']
    eff = acc['effects']
    assert set(eff) == {'salt_temperature.spectral', 'graphite_temperature',
                        'salt_temperature.density'}
    for e in ('salt_temperature.spectral', 'graphite_temperature'):
        assert eff[e]['role'] == 'feedback' and eff[e]['part'] == 0, e
    assert eff['salt_temperature.density']['role'] == 'prescribed'
    assert list(eff['salt_temperature.density']['modes']) == ['m']
    assert list(acc['unattributed']) == []


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_ac3_row11_zero_production_with_total_mode(route):
    """AC-2 row 11: P_0 with attributed(m, 'salt_temperature') accepted;
    AC-3: the record lists salt_temperature as prescribed by m and no
    feedback effect. Kills MA3 (zero parts carry effects)."""
    s = tz()
    acc = _call(route, s, model(s, P_0()),
                [dv.attributed(m_mode(), 'salt_temperature')])['accounting']
    assert set(acc['effects']) == {'salt_temperature'}
    assert acc['effects']['salt_temperature']['role'] == 'prescribed'
    assert list(acc['effects']['salt_temperature']['modes']) == ['m']


@pytest.mark.parametrize('bad', ['salt', 'salt_temperature.', 'void_x', 'Salt_temperature',
                                 'salt_temperature.density.x', '', None, 3])
def test_ac2_row12_unknown_effect_refused(bad):
    """AC-2 row 12: attributed(m, 'salt') and attributed(m,
    'salt_temperature.') refused (unknown effect, ValueError naming it);
    additions 'void_x', a case change, a grandchild, '' and non-strings.
    Kills MA10 (any string accepted) and MA2."""
    with pytest.raises(ValueError, match='effect'):
        dv.attributed(m_mode(), bad)


def test_ac2_row12_every_registry_name_accepted():
    """AC-2 row 12, addition: attributed(m, e) is accepted for every
    registry name e and keeps e and the mode's name."""
    for e in sorted(CARD_EFFECTS):
        a = dv.attributed(m_mode('x'), e)
        assert a.effect == e and a.name == 'x'


def _row13_modes():
    return [fb.inlet_temperature_mode('T_in'), m_mode()]


@pytest.mark.parametrize('route', ROUTES)
def test_ac2_ac3_row13_inlet_and_untagged(route):
    """AC-2 row 13: P with the inlet mode and an untagged m accepted, and
    (D7) the kernel record has no 'accounting' key; AC-3: the record of
    density_void.accounting(P, modes) lists salt_temperature and
    graphite_temperature as feedback of part 0, inlet_temperature as a
    driver of T_in, and m unattributed. Kills MA11 and MA16 (untagged modes
    dropped from the list)."""
    s = tz()
    rec = _call(route, s, model(s, P()), _row13_modes())
    assert 'accounting' not in rec
    acc = dv.accounting(P(), _row13_modes())
    eff = acc['effects']
    assert set(eff) == {'salt_temperature', 'graphite_temperature', 'inlet_temperature'}
    for e in ('salt_temperature', 'graphite_temperature'):
        assert eff[e]['role'] == 'feedback' and eff[e]['part'] == 0, e
    assert eff['inlet_temperature']['role'] == 'driver'
    assert list(eff['inlet_temperature']['modes']) == ['T_in']
    assert list(acc['unattributed']) == ['m']


@pytest.mark.parametrize('route', ROUTES)
def test_ac3_row2_record(route):
    """AC-3 row 2: ChannelSet((P_s, E)) with the inlet mode and an untagged
    m: salt_temperature.spectral and graphite_temperature feedback of part
    0, salt_temperature.density feedback of part 1, inlet_temperature a
    driver of T_in, m unattributed; the same record on every route. Kills
    MA16, MA7."""
    s = tz()
    acc = _call(route, s, model(s, dv.ChannelSet((P_s(), E()))), _row13_modes())['accounting']
    eff = acc['effects']
    assert set(eff) == {'salt_temperature.spectral', 'graphite_temperature',
                        'salt_temperature.density', 'inlet_temperature'}
    assert (eff['salt_temperature.spectral']['role'], eff['salt_temperature.spectral']['part']) \
        == ('feedback', 0)
    assert (eff['graphite_temperature']['role'], eff['graphite_temperature']['part']) \
        == ('feedback', 0)
    assert (eff['salt_temperature.density']['role'], eff['salt_temperature.density']['part']) \
        == ('feedback', 1)
    assert eff['inlet_temperature']['role'] == 'driver'
    assert list(eff['inlet_temperature']['modes']) == ['T_in']
    assert list(acc['unattributed']) == ['m']


def test_ac3_records_equal_across_routes():
    """AC-3, addition: the accounting record of row 9 is the same dict on
    route 'augmented', route 'loop' and augmented_block, and equals
    density_void.accounting of the same channels and modes."""
    recs = [_row9(r)['accounting'] for r in ROUTES]
    assert recs[0] == recs[1] == recs[2]
    assert recs[0] == dv.accounting(P_s(), [dv.attributed(m_mode(),
                                                          'salt_temperature.density')])


def test_record_only_with_attributed_or_set_or_expansion():
    """D7: the kernel record gains 'accounting' with a ChannelSet (even of
    one production part), a SaltExpansion, or an attributed mode, and not
    otherwise. Kills MA11 (the converse) and a record that is never
    emitted."""
    s = tz()
    w, d = [1.0], dets(s)
    assert 'accounting' in fb.kernel(s, model(s, dv.ChannelSet((P(),))), [m_mode()], d,
                                     w)['record']
    assert 'accounting' in fb.kernel(s, model(s, E()), [m_mode()], d, w)['record']
    assert 'accounting' in fb.kernel(s, model(s, P_s()), [dv.attributed(
        m_mode(), 'salt_temperature.density')], d, w)['record']
    assert 'accounting' in fb.augmented_block(s, model(s, E()), 1.0)['record']
    assert 'accounting' not in fb.kernel(s, model(s, P_s()), [m_mode()], d, w)['record']


# --- rule B against drivers (owner ruling 2026-12-14, REV-a35f62c-01) -------

def _driver_refusal(msg, mode, effect, driver, driver_effect):
    for w in (repr(mode), repr(effect), repr(driver), repr(driver_effect), 'driver',
              'rule B'):
        assert w in msg, (w, msg)


INLET_ORDERS = ('attributed_first', 'driver_first')


def _inlet_pair(order, name='m_in'):
    a = dv.attributed(m_mode(name), 'inlet_temperature')
    t = fb.inlet_temperature_mode('T_in')
    return [a, t] if order == 'attributed_first' else [t, a]


@pytest.mark.parametrize('order', INLET_ORDERS)
@pytest.mark.parametrize('route', ROUTES)
def test_rule_b_attributed_beside_inlet_driver_refused(route, order):
    """Rule B with drivers (owner ruling 2026-12-14; replaces the round-1
    test that pinned acceptance): attributed(m, 'inlet_temperature')
    beside the inlet-temperature mode is refused on route 'augmented',
    route 'loop' and augmented_block(..., modes=), in either mode order;
    the message names the attributed mode, the driver mode and both
    effects. Kills MB5 (one mode or the effect missing from the message),
    MB6 (order-dependent check), MB7 (augmented_block unchecked), MB9 (the
    'prescribed and driver' role kept)."""
    s = tz()
    with pytest.raises(ValueError) as ei:
        _call(route, s, model(s, P()), _inlet_pair(order))
    _driver_refusal(str(ei.value), 'm_in', 'inlet_temperature', 'T_in', 'inlet_temperature')


@pytest.mark.parametrize('order', INLET_ORDERS)
@pytest.mark.parametrize('route', ROUTES)      # AP_ROUTES, defined below
def test_rule_b_inlet_driver_refused_at_power(route, order):
    """Rule B with drivers at power: at_power.kernel (both routes) and
    at_power.augmented_block(..., modes) on the AP-M state with P refuse
    attributed(m, 'inlet_temperature') beside the inlet mode, either order,
    naming both modes. Kills MB7 (the check in feedback.kernel only)."""
    with pytest.raises(ValueError) as ei:
        _ap_call(route, _ap_state('P'), _inlet_pair(order))
    _driver_refusal(str(ei.value), 'm_in', 'inlet_temperature', 'T_in', 'inlet_temperature')


@pytest.mark.parametrize('order', INLET_ORDERS)
def test_rule_b_driver_refusal_before_any_solve(order, monkeypatch):
    """Rule B with drivers is applied before the kernels' work: with the
    open-loop solve of feedback.kernel and the closed-loop block of
    at_power.kernel replaced by a sentinel that raises, the refusal is still
    the ValueError of rule B (and an accepted call reaches the sentinel,
    the premise). Kills MB4 (the check after the solves)."""
    from msrnoise import at_power

    class Sentinel(RuntimeError):
        pass

    def boom(*a, **k):
        raise Sentinel('kernel work reached')

    s = tz()
    fm = model(s, P())
    st = _ap_state('P')
    monkeypatch.setattr(fb, '_open_loop', boom)
    monkeypatch.setattr(at_power, '_augmented_state', boom)
    with pytest.raises(Sentinel):
        fb.kernel(s, fm, [fb.inlet_temperature_mode('T_in')], dets(s), [1.0])
    with pytest.raises(Sentinel):
        at_power.kernel(st, [fb.inlet_temperature_mode('T_in')],
                        [ns.Detector('d0', groups=0)], [1.0])
    for route in ('augmented', 'loop'):
        with pytest.raises(ValueError, match='rule B'):
            fb.kernel(s, fm, _inlet_pair(order), dets(s), [1.0], route=route)
        with pytest.raises(ValueError, match='rule B'):
            at_power.kernel(st, _inlet_pair(order), [ns.Detector('d0', groups=0)], [1.0],
                            route=route)


class _DriverStub:
    """A driver mode with no law (card D6 rule C: any mode with role
    'driver', matched by its effect; DV3's PressureMode is one), so that
    rule F does not enter."""
    role = 'driver'
    records_accounting = True

    def __init__(self, name, effect):
        self.name = name
        self.effect = effect


DRIVER_OVERLAPS = (
    ('void.pressure', 'void.pressure'),     # equal
    ('void', 'void.pressure'),              # attributed parent of the driver's effect
    ('void.pressure', 'void'),              # attributed child of the driver's effect
    ('salt_temperature', 'salt_temperature.density'),
    ('inlet_temperature', 'inlet_temperature'),
)


@pytest.mark.parametrize('order', INLET_ORDERS)
@pytest.mark.parametrize('a_eff, d_eff', DRIVER_OVERLAPS)
def test_rule_b_stub_driver_overlap_refused(a_eff, d_eff, order):
    """Rule B with drivers on a duck-typed driver (density_void.accounting
    with P_0, no feedback effect): an attributed mode whose effect equals,
    contains or lies under a driver's is refused in either order, naming
    both modes and both effects. Kills MB1 (only InletTemperatureMode
    checked), MB2 (equality only), MB3 (one direction), MB5, MB6."""
    a = dv.attributed(m_mode('m_a'), a_eff)
    d = _DriverStub('drv', d_eff)
    modes = [a, d] if order == 'attributed_first' else [d, a]
    with pytest.raises(ValueError) as ei:
        dv.accounting(P_0(), modes)
    _driver_refusal(str(ei.value), 'm_a', a_eff, 'drv', d_eff)


def test_rule_b_every_driver_checked():
    """Rule B with drivers, addition: the overlapping driver need not be
    the first driver of the call: with the inlet mode first and a
    void.pressure driver second, attributed(m, 'void.pressure') is refused
    naming the second driver, in any position of the attributed mode.
    Kills the test author's TB1 (only the first driver checked)."""
    a = dv.attributed(m_mode('m_a'), 'void.pressure')
    t, d = fb.inlet_temperature_mode('T_in'), _DriverStub('drv', 'void.pressure')
    for modes in ([t, d, a], [t, a, d], [a, t, d]):
        with pytest.raises(ValueError) as ei:
            dv.accounting(P_0(), modes)
        _driver_refusal(str(ei.value), 'm_a', 'void.pressure', 'drv', 'void.pressure')


def test_rule_b_stub_driver_siblings_accepted():
    """Rule B with drivers, the converse: an attributed mode on a sibling
    effect (void.gas_mass beside a void.pressure driver; salt_temperature.
    density beside the inlet mode) is accepted, and the record keeps one
    role per effect: prescribed for the attributed mode, driver for the
    driver. Kills an over-broad check (any attributed mode beside any
    driver refused)."""
    acc = dv.accounting(P_0(), [_DriverStub('drv', 'void.pressure'),
                                dv.attributed(m_mode('m_g'), 'void.gas_mass')])
    eff = acc['effects']
    assert eff['void.pressure'] == dict(role='driver', modes=['drv'])
    assert eff['void.gas_mass'] == dict(role='prescribed', modes=['m_g'])
    acc = dv.accounting(P_s(), [fb.inlet_temperature_mode('T_in'),
                                dv.attributed(m_mode('m_d'), 'salt_temperature.density')])
    assert acc['effects']['inlet_temperature'] == dict(role='driver', modes=['T_in'])
    assert acc['effects']['salt_temperature.density'] == dict(role='prescribed',
                                                              modes=['m_d'])
    roles = {v['role'] for v in acc['effects'].values()}
    assert roles <= {'feedback', 'prescribed', 'driver'}, roles


@pytest.mark.parametrize('route', ROUTES)
def test_rule_c_drivers_beside_each_other_accepted(route):
    """Rule C (owner ruling 2026-12-14 keeps it): drivers never conflict
    with each other. Two driver stubs on void.pressure, and a void driver
    beside a void.pressure driver, are accepted by density_void.accounting
    and listed as drivers in call order; two inlet modes are accepted on
    route 'augmented', route 'loop' and augmented_block, and in the record
    of density_void.accounting. Kills MB8 (drivers checked against each
    other)."""
    acc = dv.accounting(P_0(), [_DriverStub('p', 'void.pressure'),
                                _DriverStub('q', 'void.pressure')])
    assert acc['effects']['void.pressure'] == dict(role='driver', modes=['p', 'q'])
    acc = dv.accounting(P_0(), [_DriverStub('p', 'void'), _DriverStub('q', 'void.pressure')])
    assert acc['effects']['void'] == dict(role='driver', modes=['p'])
    assert acc['effects']['void.pressure'] == dict(role='driver', modes=['q'])
    s = tz()
    two = [fb.inlet_temperature_mode('T_a'), fb.inlet_temperature_mode('T_b')]
    _call(route, s, model(s, P()), two)
    acc = dv.accounting(P(), two)
    assert acc['effects']['inlet_temperature'] == dict(role='driver', modes=['T_a', 'T_b'])


def test_rule_b_graphite_route():
    """Rule B's message for an attributed graphite_temperature mode beside a
    part carrying graphite_temperature gives the graphite route (the part's
    graphite coefficient), not the salt-temperature route alone: the text
    after 'rule B' names the graphite (REV-a35f62c-02). Kills MB10."""
    s = tz()
    for ch in (P(), Dv()):
        with pytest.raises(ValueError) as ei:
            _call('augmented', s, model(s, ch),
                  [dv.attributed(m_mode('m_g'), 'graphite_temperature')])
        tail = str(ei.value).split('rule B', 1)[1]
        assert 'graphite' in tail, str(ei.value)
    with pytest.raises(ValueError) as ei:
        dv.accounting(P(), [dv.attributed(m_mode('m_s'), 'salt_temperature')])
    assert 'graphite' not in str(ei.value).split('rule B', 1)[1], str(ei.value)


# --- rows 6 and 10 with DV3's classes; rules B, C, F on duck-typed stubs ----

# rows 6 and 10 skipped until DV3 (needs_dv3 on hasattr(dv, 'VoidChannels'));
# since DV3 they run unconditionally (card: 'rows 6, 10 run in DV3')


def test_ac2_row6_void_channels_beside_expansion():
    """AC-2 row 6 (DV3): ChannelSet((E, V)) and ChannelSet((P_s, E, V))
    accepted (VoidLaw(alpha0, c_T, c_P), VoidChannels(law, shares) as the
    card's D4, D5 write them)."""
    law = dv.VoidLaw(0.01, 1.0e-5, -0.0099)
    V = dv.VoidChannels(law, dict(dx.S_ONE))
    dv.ChannelSet((E(), V))
    dv.ChannelSet((P_s(), E(), V))


def test_ac2_row10_void_temperature_mode():
    """AC-2 row 10 (DV3): V with attributed(m, 'void.temperature') refused
    (rule B), with 'void.pressure' accepted, on both routes and
    augmented_block."""
    s = tz()
    law = dv.VoidLaw(0.01, 1.0e-5, -0.0099)
    V = dv.VoidChannels(law, dict(dx.S_ONE))
    for route in ROUTES:
        with pytest.raises(ValueError, match='void.temperature'):
            _call(route, s, model(s, V), [dv.attributed(m_mode(), 'void.temperature')])
        _call(route, s, model(s, V), [dv.attributed(m_mode(), 'void.pressure')])


@dataclasses.dataclass(frozen=True)
class _LawStub:
    """A void law stand-in compared by value (card D6 rule F: 'by value')."""
    alpha0: float
    c_T: float
    c_P: float


class _VoidPartStub:
    """A feedback part carrying void effects (DV3's VoidChannels as far as
    the card's D5-D7 define it: effects, is_zero, form, law,
    records_accounting)."""
    form = 'void'
    records_accounting = True

    def __init__(self, law, effects=('void.temperature',)):
        self.law = law
        self.effects = tuple(effects)
        self.is_zero = False

    def describe(self):
        return dict(form='void')


class _PressureStub:
    """A PressureMode stand-in (card D5: a driver of void.pressure with a
    law)."""
    role = 'driver'
    effect = 'void.pressure'
    records_accounting = True

    def __init__(self, name, law):
        self.name = name
        self.law = law


LAW1 = _LawStub(0.01, 1.0e-5, -0.0099)


def test_rule_f_same_law_by_value_accepted():
    """Rule F (stubs): a void part and a pressure driver whose laws are equal
    by value (two objects) are accepted; the record lists void.temperature
    as feedback of part 0 and void.pressure as a driver."""
    acc = dv.accounting(_VoidPartStub(LAW1), [_PressureStub('p', _LawStub(0.01, 1.0e-5,
                                                                          -0.0099))])
    assert acc['effects']['void.temperature']['role'] == 'feedback'
    assert acc['effects']['void.pressure']['role'] == 'driver'
    assert list(acc['effects']['void.pressure']['modes']) == ['p']


@pytest.mark.parametrize('law2', [_LawStub(0.02, 1.0e-5, -0.0099),
                                  _LawStub(0.01, 2.0e-5, -0.0099)])
def test_rule_f_different_laws_refused(law2):
    """Rule F (stubs): one void law per kernel call: a void part and a
    pressure driver with different laws are refused, and so are two
    pressure drivers with different laws and no void part."""
    with pytest.raises(ValueError, match='void law'):
        dv.accounting(_VoidPartStub(LAW1), [_PressureStub('p', law2)])
    with pytest.raises(ValueError, match='void law'):
        dv.accounting(P(), [_PressureStub('p', LAW1), _PressureStub('q', law2)])


def test_rule_c_driver_never_conflicts_with_a_part():
    """Rule C (stubs): a pressure driver (void.pressure) beside a part
    carrying the parent effect 'void' is accepted, where an attributed
    mode on void.pressure is refused (rule B). Kills MA17 (drivers put
    through rule B)."""
    part = _VoidPartStub(LAW1, effects=('void',))
    acc = dv.accounting(part, [_PressureStub('p', LAW1)])
    assert acc['effects']['void.pressure']['role'] == 'driver'
    with pytest.raises(ValueError, match='void.pressure'):
        dv.accounting(part, [dv.attributed(m_mode(), 'void.pressure')])


def test_row10_on_stubs():
    """AC-2 row 10 on a stub void part (rule B as the card defines it): an
    attributed mode on void.temperature or void is refused, naming the
    mode, the effect and the part; on void.pressure it is accepted and
    listed prescribed."""
    part = _VoidPartStub(LAW1)
    for eff in ('void.temperature', 'void'):
        with pytest.raises(ValueError) as ei:
            dv.accounting(part, [dv.attributed(m_mode('mv'), eff)])
        msg = str(ei.value)
        assert "'mv'" in msg and eff in msg and 'void.temperature' in msg, msg
    acc = dv.accounting(part, [dv.attributed(m_mode('mv'), 'void.pressure')])
    assert acc['effects']['void.pressure']['role'] == 'prescribed'
    assert list(acc['effects']['void.pressure']['modes']) == ['mv']


def test_rule_d_untagged_modes_listed_in_order():
    """Rule D: every untagged noise_sim.Mode is accepted and listed
    unattributed in call order; attributed and driver modes are not in that
    list. Kills MA16."""
    modes = [m_mode('a'), dv.attributed(m_mode('b'), 'salt_temperature.density'),
             fb.inlet_temperature_mode('T_in'), ns.fission_mode('c')]
    acc = dv.accounting(P_s(), modes)
    assert list(acc['unattributed']) == ['a', 'c']


# ===========================================================================
# AC-4 attributed columns
# ===========================================================================

def test_ac4_attributed_column_bitwise(record_property):
    """AC-4: on tZ 64 (r_T 0.5, nodes 1, the fixture detectors) with P_s,
    the kernel of [abs_rel, attributed(fis_rel, 'salt_temperature.density'),
    abs_win, attributed(src, 'void.gas_mass'), T_in] is byte for byte that
    of the wrapped modes (every array, states included) on both routes, and
    augmented_block's rhs is too; mode names are the wrapped modes'. Kills
    MA15 (an attributed column scaled)."""
    s = fx.system_by_key(('tZ', 64))
    fm = model(s, P_s())
    G = s.G
    plain = [ns.absorption_mode('abs_rel'), ns.fission_mode('fis_rel', groups=fx.all_groups(G)),
             ns.absorption_mode('abs_win', ns.window(40.0, 60.0), unit='1/cm'),
             ns.source_mode('src'), fb.inlet_temperature_mode('T_in')]
    tagged = [plain[0], dv.attributed(plain[1], 'salt_temperature.density'), plain[2],
              dv.attributed(plain[3], 'void.gas_mass'), plain[4]]
    ds = fx.fixture_detectors(s)
    for route in ('augmented', 'loop'):
        a = fb.kernel(s, fm, tagged, ds, OMEGAS, route=route, return_states=True)
        b = fb.kernel(s, fm, plain, ds, OMEGAS, route=route, return_states=True)
        assert_kernels_bitwise(a, b)
        assert [d['name'] for d in a['modes']] == [d['name'] for d in b['modes']]
        assert float(np.abs(a['K'][:, :, 1]).max()) > 0
    ra = fb.augmented_block(s, fm, 1.0, tagged)
    rb = fb.augmented_block(s, fm, 1.0, plain)
    assert same_bits(ra['rhs'], rb['rhs'])
    assert list(ra['mode_names']) == list(rb['mode_names'])


# ===========================================================================
# AC-5 at_power
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _ap_state(chan):
    from msrnoise import at_power
    import at_power_exact as apx
    s = apx.ap_m(32)
    th = fb.ThermalModel(power_W=apx.P0_W, salt_heat_capacity_J_per_K=apx.MF,
                         graphite_heat_capacity_J_per_K=apx.MG, conductance_W_per_K=apx.HA,
                         salt_power_fraction=apx.GAMMA, loop_return_fraction_T=0.0, nodes=1)
    ch = {'P': fb.ProductionChannels(apx.ALPHA_S, apx.ALPHA_G),
          'set_P': dv.ChannelSet((fb.ProductionChannels(apx.ALPHA_S, apx.ALPHA_G),)),
          'set_mix': dv.ChannelSet((fb.ProductionChannels(apx.ALPHA_S, 0.0),
                                    fb.DerivativeChannels(sigma_a_graphite_per_cm_K=fx.A_G)))
          }[chan]
    return at_power.solve(s, fb.FeedbackModel(th, ch))


AP_ROUTES = ('augmented', 'loop', 'augmented_block')


def _ap_call(route, st, modes):
    from msrnoise import at_power
    if route == 'augmented_block':
        return at_power.augmented_block(st, 1.0, modes)['record']
    return at_power.kernel(st, modes, [ns.Detector('d0', groups=0)], [1.0],
                           route=route)['record']


@pytest.mark.parametrize('route', AP_ROUTES)
def test_ac5_at_power_row8_refused(route):
    """AC-5: at_power.kernel (both routes) and at_power.augmented_block on
    the AP-M state with P: row 8 (attributed(m,
    'salt_temperature.spectral')) refused (rule B), naming the mode and the
    effect. Kills MA5 (accounting not called in at_power.kernel)."""
    st = _ap_state('P')
    with pytest.raises(ValueError) as ei:
        _ap_call(route, st, [dv.attributed(m_mode('m8'), 'salt_temperature.spectral')])
    msg = str(ei.value)
    assert "'m8'" in msg and 'salt_temperature.spectral' in msg, msg


@pytest.mark.parametrize('route', AP_ROUTES)
def test_ac5_at_power_row13_accepted(route):
    """AC-5: row 13 holds at power: P with the inlet mode and an untagged m
    accepted, and no 'accounting' key in the record (D7)."""
    rec = _ap_call(route, _ap_state('P'), _row13_modes())
    assert 'accounting' not in rec


def test_ac5_set_with_salt_overlap_refused():
    """AC-5: ChannelSet((P_s, Dv)) refused (rule A: Dv's salt rows carry
    salt_temperature over P_s's salt_temperature.spectral, and both carry
    graphite_temperature)."""
    _refused_set((P_s(), Dv()), 'salt_temperature', 'production', 'derivative')


def test_ac5_at_power_solve_accepts_a_set_with_expansion():
    """AC-5, retargeted at DV4 (card TASK-20261211-02 DV4 lifts the DV2
    refusal of a set holding E; the intent, at_power's handling of such a
    set, is kept): at_power.solve accepts ChannelSet((P_s, E)) and
    ChannelSet((E,)); the one-part set's state is E's own bit for bit (AC-1
    at power), and the kernel record of the two-part set lists each effect
    once (salt_temperature.spectral to part 0, salt_temperature.density
    to part 1, graphite_temperature to part 0)."""
    from msrnoise import at_power
    import at_power_exact as apx
    s = apx.ap_m(32)
    th = fb.ThermalModel(power_W=apx.P0_W, salt_heat_capacity_J_per_K=apx.MF,
                         graphite_heat_capacity_J_per_K=apx.MG, conductance_W_per_K=apx.HA,
                         salt_power_fraction=apx.GAMMA, nodes=1)
    one = at_power.solve(s, fb.FeedbackModel(th, dv.ChannelSet((E(),))))
    alone = at_power.solve(s, fb.FeedbackModel(th, E()))
    assert one.k_hot == alone.k_hot
    for f in ('phi0', 'salt_K', 'graphite_K', 'sigma_a', 'nu_crit', 'D', 'scatter'):
        assert same_bits(getattr(one, f), getattr(alone, f)), f
    two = at_power.solve(s, fb.FeedbackModel(th, dv.ChannelSet((P_s(), E()))))
    assert two.D is not None
    rec = at_power.kernel(two, [m_mode()], [ns.Detector('d0', groups=0)],
                          [1.0])['record']['accounting']['effects']
    assert rec['salt_temperature.spectral'] == dict(role='feedback', part=0, form='production')
    assert rec['salt_temperature.density'] == dict(role='feedback', part=1, form='expansion')
    assert rec['graphite_temperature']['part'] == 0


def test_ac5_at_power_accepts_production_and_derivative_sets():
    """AC-5 (the card's DV2 Paths: solve and kernel accept a set of
    production or derivative parts): ChannelSet((P,)) gives P's at-power
    state and kernel byte for byte, with 'accounting' in its kernel record;
    a set of production salt and derivative graphite parts solves, and its
    record lists salt_temperature (part 0) and graphite_temperature (part
    1). Addition."""
    from msrnoise import at_power
    a, b = _ap_state('set_P'), _ap_state('P')
    assert same_bits(a.phi0, b.phi0) and a.k_hot == b.k_hot
    modes = [ns.absorption_mode('abs'), fb.inlet_temperature_mode('T_in')]
    d = [ns.Detector('d0', groups=0)]
    for route in ('augmented', 'loop'):
        ka = at_power.kernel(a, modes, d, OMEGAS, route=route, return_states=True)
        kb = at_power.kernel(b, modes, d, OMEGAS, route=route, return_states=True)
        for k in ('K', 'states'):
            assert same_bits(ka[k], kb[k]), (route, k)
        assert 'accounting' in ka['record'] and 'accounting' not in kb['record']
    rec = at_power.kernel(_ap_state('set_mix'), modes, d, [1.0])['record']['accounting']
    assert (rec['effects']['salt_temperature']['part'],
            rec['effects']['graphite_temperature']['part']) == (0, 1)


def test_ac5_at_power_augmented_block_record_without_modes():
    """D7 at power: at_power.augmented_block without modes keeps
    record['accounting'] for a ChannelSet state (one production part), with
    the part's effects, and has no key for P alone; with modes the same.
    Kills the verifier's V2 (the record dropped without modes)."""
    from msrnoise import at_power
    rec = at_power.augmented_block(_ap_state('set_P'), 1.0)['record']
    assert set(rec['accounting']['effects']) == {'salt_temperature', 'graphite_temperature'}
    assert list(rec['accounting']['unattributed']) == []
    withm = at_power.augmented_block(_ap_state('set_P'), 1.0, [m_mode()])['record']
    assert withm['accounting']['effects'] == rec['accounting']['effects']
    assert list(withm['accounting']['unattributed']) == ['m']
    assert 'accounting' not in at_power.augmented_block(_ap_state('P'), 1.0)['record']
    s = tz()
    assert 'accounting' in fb.augmented_block(s, model(s, dv.ChannelSet((P(),))),
                                              1.0)['record']


def test_ac4_at_power_attributed_column_bitwise():
    """AC-4 at power, addition: at_power.kernel on the AP-M state with P: an
    attributed column (attributed(fis, 'void.gas_mass')) is its wrapped
    mode's byte for byte, both routes. Kills MA15 at power."""
    from msrnoise import at_power
    st = _ap_state('P')
    fis = ns.fission_mode('fis')
    d = [ns.Detector('d0', groups=0)]
    for route in ('augmented', 'loop'):
        a = at_power.kernel(st, [ns.absorption_mode('abs'), dv.attributed(fis, 'void.gas_mass')],
                            d, OMEGAS, route=route, return_states=True)
        b = at_power.kernel(st, [ns.absorption_mode('abs'), fis], d, OMEGAS, route=route,
                            return_states=True)
        for k in ('K', 'states'):
            assert same_bits(a[k], b[k]), (route, k)


# ===========================================================================
# AC-6 time domain
# ===========================================================================

def test_ac6_time_domain_refuses_set_and_attributed_mode():
    """AC-6: time_domain.from_noise_system refuses a model holding a
    ChannelSet (even of one production part; with P alone it builds);
    integrate and discrete_kernel refuse an attributed mode, naming it.
    Kills MA14 (ChannelSet accepted)."""
    from msrnoise import time_domain
    s = fx.system_by_key(('tZ', 32))
    with pytest.raises(ValueError, match='ChannelSet'):
        time_domain.from_noise_system(s, feedback=model(s, dv.ChannelSet((P(),))))
    td = time_domain.from_noise_system(s, feedback=model(s, P()))
    am = dv.attributed(m_mode('m_td'), 'salt_temperature')
    with pytest.raises(ValueError, match='attributed'):
        time_domain.integrate(td, am, time_domain.Sinusoid(1.0, 1.0), dt=0.01, t_end=0.02,
                              linear=True)
    with pytest.raises(ValueError, match='attributed'):
        time_domain.discrete_kernel(td, am, [ns.Detector('d', groups=0)], 1.0, 0.01)


@pytest.mark.parametrize('with_feedback', [False, True])
def test_ac6_forcing_at_refuses_attributed_mode(with_feedback):
    """AC-6 (FEEDBACK 20.2: every plan refuses): time_domain.forcing_at
    refuses an attributed mode, without and with a feedback model, naming
    it as attributed; the wrapped mode is accepted. Kills the verifier's V1
    (the refusal removed from time_domain._plan)."""
    from msrnoise import time_domain
    s = fx.system_by_key(('tZ', 32))
    td = time_domain.from_noise_system(s, feedback=model(s, P()) if with_feedback else None)
    m = m_mode('m_fa')
    with pytest.raises(ValueError, match='attributed') as ei:
        time_domain.forcing_at(td, dv.attributed(m, 'salt_temperature'),
                               time_domain.Sinusoid(1.0, 1.0), 0.0)
    assert "'m_fa'" in str(ei.value)
    f = time_domain.forcing_at(td, m, time_domain.Sinusoid(1.0, 1.0), 0.0)
    assert np.isfinite(f).all()


def _decay_model(s):
    from msrnoise import decay_heat as dh
    return fb.FeedbackModel(thermal(s), P(), decay_heat=dh.DecayHeat(
        (dh.HeatFamily('tF', 0.0053, 0.066, 'fixed'),)))


@pytest.mark.parametrize('which, word', [('set', 'ChannelSet'), ('expansion', 'SaltExpansion'),
                                         ('decay', 'decay heat')])
def test_ac6_time_domain_refuses_frequency_domain_models(which, word):
    """AC-6 (and DV1, TASK-20261111-01 P4): time_domain refuses a model
    holding a ChannelSet, a SaltExpansion or decay heat at construction
    (from_noise_system) and at call time (augmented_system with the model
    as keyword on a system built without one); a production model passes
    both. Kills MB11 (one refusal dropped from the renamed function)."""
    from msrnoise import time_domain
    s = fx.system_by_key(('tZ', 32))
    m = {'set': lambda: model(s, dv.ChannelSet((P(),))), 'expansion': lambda: model(s, E()),
         'decay': lambda: _decay_model(s)}[which]()
    with pytest.raises(ValueError, match=word):
        time_domain.from_noise_system(s, feedback=m)
    td = time_domain.from_noise_system(s)
    with pytest.raises(ValueError, match=word):
        time_domain.augmented_system(td, feedback=m)
    assert time_domain.augmented_system(td, feedback=model(s, P())) is not None
