"""run_noise with density and void feedback (card TASK-20261211-02, phase DV5).

Written from the card (DV5, RN-0 to RN-3; AC-2's table; D2-D7) and the
committed loader, schema and workflow; the references are built here from
``msrnoise.density_void`` and ``msrnoise.feedback`` directly.

* RN-1: ``configs/noise/flowing_slab_1g_feedback_density_void.yaml`` exits 0
  with every gate passing; K, K_open, the temperatures and the power are
  bitwise ``feedback.kernel`` called here with objects built from the YAML's
  meaning (a ChannelSet of production with ``salt_effect``, SaltExpansion
  and VoidChannels, the inlet and pressure modes and an attributed
  absorption mode). The manifest records the accounting (each effect once,
  with its role), the mode effects and roles, the void law, and the
  density-and-void applicability text.
* Variants on a small grid (5 frequencies, the 1-G flowing slab): pressure
  shares that differ from the void part's (the pressure mode takes its own),
  distinct void-law values (argument order of ``ideal_gas_void_law``), share
  defaults (1.0, ``salt_share_sigma_a`` required), part order of a set, a
  bare ``expansion`` and a bare ``void`` form, ``density`` as a set part,
  and a pressure mode on a stagnant base: each equals a direct kernel call
  bit for bit.
* RN-2: AC-2's rows 1, 3, 4, 7, 8, 10 (refused part), 12 and ``pressure``
  without ``void_law`` raise ``ConfigError`` at ``config.load_noise_sim``
  (and exit 2 through ``run_noise.main``); rows 2, 5, 6, 9, 10 (pressure),
  11, 13 load; an unknown effect, an ``effect`` without a feedback block, a
  void part without a void law, a bad void law, a bad ``salt_effect`` and
  schema refusals.
* Hashes: ``salt_effect``, ``void_law`` and ``effect`` are resolved and
  hashed only when given (absent: the resolved block has no such key, and
  the shipped configs keep their hashes), and given they change both
  hashes.
* The implementer's judgment calls, tested as implemented: ``density`` is
  accepted as a set part; ``void`` is a top-level channel form; a pressure
  mode carries its own ``salt_share_*`` keys and is accepted on a stagnant
  base; the new keys are hashed only when given.
* ``build_modes`` wraps an effect-tagged mode as ``AttributedMode`` and the
  forcing record unwraps it.
* PL2-D6 DV-a (REV-70f9a37-53): with an accounting record the
  applicability keeps APPLICABILITY_DENSITY_VOID's keys and values but its
  summary names only "salt expansion" (a role-feedback effect of form
  ``expansion``) and "void" (form ``void``) held by the feedback channels:
  the example names both (the constant's text, byte for byte); a bare
  ``expansion`` names salt expansion, a bare ``void`` names void; a set of
  one production part, a production channel with only an attributed mode
  (``void.gas_mass``, ``salt_temperature.density``) or only a pressure mode
  (a driver), and a zero void part (alpha0 = 0, no effect) give
  APPLICABILITY_FEEDBACK's summary; ``feedback_limits`` and ``accounting``
  stay the constant's in every case. ``test_bare_expansion_form`` pinned
  the superseded state (the constant whole) and is retargeted to the
  salt-expansion summary. The summary texts are written here as literals.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, density_void as dv, noise_sim as ns
from msrnoise import feedback as fb
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
NOISE_DIR = ROOT/'configs'/'noise'
FLOW_1G = CASE_DIR/'t1_flowing_slab_1g.yaml'
STAG_1G = CASE_DIR/'t1_infinite_medium_1g.yaml'
EXAMPLE = NOISE_DIR/'flowing_slab_1g_feedback_density_void.yaml'

P0, MF, MG, HA, GAMMA = 8.0e+6, 1.8e+6, 6.444e+6, 3.6e+4, 0.934
KS = 3.6e+5
BETA_V = 2.0e-4
SH = dict(sigma_a=0.8, nu_sigma_f=1.0, D=0.9, scatter=0.7)
SH_KEYS = {f'salt_share_{k}': v for k, v in SH.items()}
LAW = dict(mean_void_fraction=6.0e-3, gas_temperature_K=922.0, beta_V_per_K=BETA_V)


# ------------------------------------------------------------- helpers

def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _read(out: Path) -> dict:
    with np.load(out/'spectra.npz') as z:
        arrays = {k: z[k] for k in z.files}
    return dict(z=arrays, man=json.loads((out/'manifest.json').read_text()),
                cfg=json.loads((out/'resolved_config.json').read_text()))


def _thermal(stagnant=False) -> dict:
    t = dict(power_W=P0, salt_heat_capacity_J_per_K=MF, graphite_heat_capacity_J_per_K=MG,
             conductance_W_per_K=HA, salt_power_fraction=GAMMA, nodes='cells')
    if stagnant:
        t.update(sink_conductance_W_per_K=KS, nodes=1)
    return t


def _prod(effect=None, a_s=-4.712e-5, a_g=-6.66e-5) -> dict:
    d = dict(form='production', alpha_salt_per_K=a_s, alpha_graphite_per_K=a_g)
    if effect:
        d['salt_effect'] = effect
    return d


def _exp(beta=BETA_V, **shares) -> dict:
    return dict(form='expansion', beta_V_per_K=beta, **(shares or SH_KEYS))


def _void(**shares) -> dict:
    return dict(form='void', **(shares or SH_KEYS))


def _set(*parts) -> dict:
    return dict(form='set', parts=list(parts))


A_MODE = dict(name='A', terms=[dict(kind='absorption')])
INLET = dict(name='T_in', kind='inlet_temperature')


def _doc(channels, modes=None, law=LAW, base=FLOW_1G, n=5, feedback_extra=None,
         detectors=None) -> dict:
    stag = base == STAG_1G
    fbk = dict(thermal=_thermal(stag), channels=channels)
    if law is not None:
        fbk['void_law'] = dict(law)
    if feedback_extra:
        fbk.update(feedback_extra)
    modes = copy.deepcopy(modes if modes is not None else [A_MODE])
    return dict(name='dvsmall', base_case=str(base),
                frequency=dict(unit='rad/s', min=1.0e-1, max=1.0e+1, n_points=n, spacing='log'),
                modes=modes,
                detectors=detectors or [dict(name='w', kind='window', x_lo_cm=75.0,
                                             x_hi_cm=100.0, normalization='own')],
                source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'),
                                level=[1.0e-8]*len(modes)),
                output_convention=dict(per='Hz', sides='one'),
                outputs=dict(format='npz', dir='00runs/noise/dvsmall'),
                feedback=fbk)


def _write(tmp_path, d, name='case.yaml') -> Path:
    p = tmp_path/name
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return p


def _load(tmp_path, d) -> dict:
    return config.load_noise_sim(_write(tmp_path, d))


def _run(tmp_path, d, name='run'):
    out = tmp_path/name
    rc = run_noise.main([str(_write(tmp_path, d, name+'.yaml')), '--output-dir', str(out)])
    return rc, out


def _model(channels, stagnant=False) -> fb.FeedbackModel:
    return fb.FeedbackModel(fb.ThermalModel(
        P0, MF, MG, HA, GAMMA, loop_return_fraction_T=0.0,
        **({'nodes': 1, 'sink_conductance_W_per_K': KS} if stagnant else {'nodes': 'cells'})),
        channels)


def _lib_law(a0=6.0e-3, T=922.0, bv=BETA_V):
    return dv.ideal_gas_void_law(a0, T, bv)


def _direct(channels, modes, dets, omega, base=FLOW_1G, stagnant=False):
    system = ns.system_from_case(config.load_case(base))
    return fb.kernel(system, _model(channels, stagnant), modes, dets, omega)


def _win():
    return [ns.Detector('w', 'window', x_lo_cm=75.0, x_hi_cm=100.0, normalization='own')]


def _a_mode():
    return ns.absorption_mode('A', ns.uniform(), 0, 'relative')


def _omega(d):
    f = d['frequency']
    return np.geomspace(f['min'], f['max'], f['n_points'])


KEYS = ('K', 'K_open', 'dT_salt', 'dT_graphite', 'power')

# PL2-D6 DV-a: the applicability summaries, written here (card criteria (1)-(4))
_TAIL = ' (closed loop); ideal in-core detectors; not watts'
SUM_FEEDBACK = 'temperature reactivity feedback' + _TAIL
SUM_EXPANSION = 'temperature reactivity feedback with salt expansion' + _TAIL
SUM_VOID = 'temperature reactivity feedback with void' + _TAIL
SUM_BOTH = 'temperature reactivity feedback with salt expansion and void' + _TAIL


def _check_applicability(app, summary):
    """DV-a: the applicability of a run with an accounting record is
    APPLICABILITY_DENSITY_VOID with `summary` (criterion (5): feedback_limits
    and accounting are the constant's)."""
    want = dict(run_noise.APPLICABILITY_DENSITY_VOID, summary=summary)
    assert app['summary'] == summary, app['summary']
    assert app == want
    assert app['feedback_limits'] == run_noise.APPLICABILITY_DENSITY_VOID['feedback_limits']
    assert app['accounting'] == run_noise.APPLICABILITY_DENSITY_VOID['accounting']
    assert app['feedback_limits'] != run_noise.APPLICABILITY_FEEDBACK['feedback_limits']


def _check_equal(z, kr):
    for key in KEYS:
        assert _same(z[key], kr[key]), key


# --------------------------------------------------- RN-1: the example

@pytest.fixture(scope='module')
def example(tmp_path_factory):
    out = tmp_path_factory.mktemp('example')/'out'
    rc = run_noise.main([str(EXAMPLE), '--output-dir', str(out)])
    return dict(rc=rc, **_read(out))


def _example_direct():
    law = _lib_law()
    channels = dv.ChannelSet((
        fb.ProductionChannels(-4.712e-5, -6.66e-5, salt_effect='salt_temperature.spectral'),
        dv.SaltExpansion(BETA_V, dict(SH)),
        dv.VoidChannels(law, dict(SH))))
    modes = [fb.inlet_temperature_mode('T_inlet'),
             dv.PressureMode('P_core', law, dict(SH)),
             dv.attributed(ns.absorption_mode('A_gas', ns.advected(), 0, 'relative'),
                           'void.gas_mass')]
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    return _direct(channels, modes, dets, np.geomspace(1.0e-2, 1.0e+3, 51))


def test_rn1_example_exit_0_all_gates_pass(example):
    assert example['rc'] == 0
    assert example['man']['verification_passed'] is True
    assert not example['z']['solve_failed'].any()


def test_rn1_example_kernel_is_a_direct_feedback_kernel_call(example):
    kr = _example_direct()
    z = example['z']
    assert _same(z['omega_rad_s'], kr['omega_rad_s'])
    _check_equal(z, kr)
    for key in ('dT_outlet', 'thermal_backward_error', 'backward_error', 'y0'):
        assert _same(z[key], kr[key]), key
    assert z['K'].shape[1:] == (2, 3)
    # the closed loop is not the open loop
    assert not _same(z['K'], z['K_open'])


def test_rn1_example_manifest_accounting_modes_law_applicability(example):
    man = example['man']
    acc = man['feedback']['kernel_record']['accounting']['effects']
    assert acc['graphite_temperature'] == dict(role='feedback', part=0, form='production')
    assert acc['salt_temperature.spectral'] == dict(role='feedback', part=0, form='production')
    assert acc['salt_temperature.density'] == dict(role='feedback', part=1, form='expansion')
    assert acc['void.temperature'] == dict(role='feedback', part=2, form='void')
    assert acc['void.pressure'] == dict(role='driver', modes=['P_core'])
    assert acc['inlet_temperature'] == dict(role='driver', modes=['T_inlet'])
    assert acc['void.gas_mass'] == dict(role='prescribed', modes=['A_gas'])
    assert len(acc) == 7
    assert man['feedback']['kernel_record']['accounting']['unattributed'] == []
    by_name = {m['name']: m for m in man['modes']}
    assert by_name['A_gas']['effect'] == 'void.gas_mass'
    assert by_name['A_gas']['role'] == 'prescribed'
    assert by_name['P_core']['kind'] == 'pressure'
    assert by_name['P_core']['role'] == 'driver'
    assert by_name['P_core']['effect'] == 'void.pressure'
    assert by_name['P_core']['shares'] == SH
    assert by_name['P_core']['law']['mean_void_fraction'] == 6.0e-3
    assert by_name['T_inlet']['kind'] == 'inlet_temperature' and 'role' not in by_name['T_inlet']
    assert man['feedback']['config']['void_law'] == LAW
    assert man['applicability'] == run_noise.APPLICABILITY_DENSITY_VOID
    assert man['applicability'] != run_noise.APPLICABILITY_FEEDBACK
    # PL2-D6 DV-a criterion (1): the example names both, the constant's text byte for byte
    assert man['applicability']['summary'] == SUM_BOTH
    assert run_noise.APPLICABILITY_DENSITY_VOID['summary'] == SUM_BOTH
    assert run_noise.APPLICABILITY_FEEDBACK['summary'] == SUM_FEEDBACK
    _check_applicability(man['applicability'], SUM_BOTH)
    assert man['applicability']['feedback_limits'] != \
        run_noise.APPLICABILITY_FEEDBACK['feedback_limits']


def test_rn1_example_resolved_config(example):
    ch = example['cfg']['feedback']['channels']
    assert ch['form'] == 'set' and [p['form'] for p in ch['parts']] == \
        ['production', 'expansion', 'void']
    assert ch['parts'][0]['salt_effect'] == 'salt_temperature.spectral'
    assert example['cfg']['feedback']['void_law'] == LAW
    modes = {m['name']: m for m in example['cfg']['modes']}
    assert modes['A_gas']['effect'] == 'void.gas_mass'
    assert modes['P_core']['kind'] == 'pressure'


def test_rn1_pressure_unit_text_in_the_arrays(example):
    text = dv.PRESSURE_UNIT_TEXT
    arrays = example['man']['arrays']
    sq = arrays['S_q']['unit']
    assert sq[1][1] == f'({text}) x ({text}) per Hz (one-sided)'
    assert sq[1][2].startswith(f'({text}) x (delta X/X')
    assert arrays['dT_salt']['unit'][1].endswith(f'per unit mode amplitude ({text})')
    assert example['man']['modes'][1]['amplitude_unit_text'] == text
    assert example['man']['modes'][1]['amplitude_unit'] == dv.PRESSURE_UNIT


def test_fallback_solves_an_attributed_mode_omega_by_omega(tmp_path, monkeypatch):
    """MR13b: compute_kernel's fallback reads .advected of the wrapped mode."""
    d = _doc(_prod('salt_temperature.spectral'),
             modes=[dict(name='G', effect='void.gas_mass',
                         terms=[dict(kind='absorption', shape=dict(kind='advected'))])],
             law=None, n=4)
    p = _write(tmp_path, d)
    bad = float(_omega(d)[1])
    orig = fb._augmented

    def wrapped(st, w):
        if float(w) == bad:
            raise FloatingPointError('injected closed-loop failure')
        return orig(st, w)
    monkeypatch.setattr(fb, '_augmented', wrapped)
    out = tmp_path/'out'
    assert run_noise.main([str(p), '--output-dir', str(out)]) == 1
    z = _read(out)['z']
    assert list(z['solve_failed']) == [False, True, False, False]
    assert bool(z['advected_above_omega_res'][1, 0]) is True    # the failed row's flag: adv
    assert np.all(np.isnan(z['K'][1])) and not np.any(np.isnan(z['K'][0]))


# --------------------------------------------- small-grid direct identities

def test_pressure_shares_are_the_modes_own_not_the_void_parts(tmp_path):
    """MR11: the pressure mode's shares differ from the void part's."""
    p_sh = dict(sigma_a=0.3, nu_sigma_f=0.6, D=0.5, scatter=0.2)
    d = _doc(_set(_prod('salt_temperature.spectral'), _exp(), _void()),
             modes=[INLET, dict(name='P', kind='pressure',
                                **{f'salt_share_{k}': v for k, v in p_sh.items()}), A_MODE])
    rc, out = _run(tmp_path, d)
    assert rc == 0
    r = _read(out)
    law = _lib_law()
    channels = dv.ChannelSet((fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.SaltExpansion(BETA_V, dict(SH)), dv.VoidChannels(law, dict(SH))))
    modes = [fb.inlet_temperature_mode('T_in'), dv.PressureMode('P', law, p_sh), _a_mode()]
    _check_equal(r['z'], _direct(channels, modes, _win(), _omega(d)))
    wrong = [fb.inlet_temperature_mode('T_in'), dv.PressureMode('P', law, dict(SH)), _a_mode()]
    assert not _same(r['z']['K'], _direct(channels, wrong, _win(), _omega(d))['K'])
    pm = {m['name']: m for m in r['man']['modes']}['P']
    assert pm['shares'] == p_sh


def test_void_law_argument_order(tmp_path):
    """MR9: distinct alpha0, T and beta_V reach ideal_gas_void_law in order."""
    law_cfg = dict(mean_void_fraction=2.0e-2, gas_temperature_K=700.0, beta_V_per_K=3.0e-4)
    d = _doc(_set(_prod('salt_temperature.spectral'), _void()), law=law_cfg,
             modes=[INLET, dict(name='P', kind='pressure', **SH_KEYS), A_MODE])
    rc, out = _run(tmp_path, d)
    assert rc == 0
    r = _read(out)
    law = dv.ideal_gas_void_law(2.0e-2, 700.0, 3.0e-4)
    channels = dv.ChannelSet((fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.VoidChannels(law, dict(SH))))
    modes = [fb.inlet_temperature_mode('T_in'), dv.PressureMode('P', law, dict(SH)), _a_mode()]
    _check_equal(r['z'], _direct(channels, modes, _win(), _omega(d)))
    pm = {m['name']: m for m in r['man']['modes']}['P']
    assert pm['law']['mean_void_fraction'] == 2.0e-2
    assert pm['law']['pressure_coefficient'] == -(2.0e-2*(1.0-2.0e-2))
    assert pm['law']['temperature_coefficient_per_K'] == law.c_T


def test_share_defaults_are_one_and_sigma_a_alone_suffices(tmp_path):
    """MR10: expansion and void with only salt_share_sigma_a resolve the rest to 1.0."""
    d = _doc(_set(_prod('salt_temperature.spectral'),
                  dict(form='expansion', beta_V_per_K=BETA_V, salt_share_sigma_a=0.8),
                  dict(form='void', salt_share_sigma_a=0.8)),
             modes=[dict(name='P', kind='pressure', salt_share_sigma_a=0.8)])
    case = _load(tmp_path, d)
    for part in case['feedback']['channels']['parts'][1:]:
        assert part['salt_share_nu_sigma_f'] == 1.0
        assert part['salt_share_D'] == 1.0
        assert part['salt_share_scatter'] == 1.0
        assert part['salt_share_sigma_a'] == 0.8
    pm = case['modes'][0]
    assert (pm['salt_share_nu_sigma_f'], pm['salt_share_D'], pm['salt_share_scatter']) == \
        (1.0, 1.0, 1.0)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    law = _lib_law()
    sh = dict(sigma_a=0.8)          # the library defaults the rest to 1.0
    channels = dv.ChannelSet((fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.SaltExpansion(BETA_V, dict(sh)),
                              dv.VoidChannels(law, dict(sh))))
    _check_equal(_read(out)['z'],
                 _direct(channels, [dv.PressureMode('A', law, dict(sh))], _win(), _omega(d)))


def test_set_part_order_is_kept(tmp_path):
    """MR8: parts in YAML order, in the resolved config, the built object and the record."""
    parts = [_void(), _prod('salt_temperature.spectral'), _exp()]
    d = _doc(_set(*parts))
    case = _load(tmp_path, d)
    assert [p['form'] for p in case['feedback']['channels']['parts']] == \
        ['void', 'production', 'expansion']
    system = ns.system_from_case(config.load_case(FLOW_1G))
    model = run_noise.build_feedback(case, system)
    assert [p.form for p in model.channels.parts] == ['void', 'production', 'expansion']
    rc, out = _run(tmp_path, d)
    assert rc == 0
    acc = _read(out)['man']['feedback']['kernel_record']['accounting']['effects']
    assert acc['void.temperature']['part'] == 0
    assert acc['salt_temperature.spectral']['part'] == 1
    assert acc['salt_temperature.density']['part'] == 2
    law = _lib_law()
    channels = dv.ChannelSet((dv.VoidChannels(law, dict(SH)),
                              fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.SaltExpansion(BETA_V, dict(SH))))
    _check_equal(_read(out)['z'], _direct(channels, [_a_mode()], _win(), _omega(d)))


def test_bare_expansion_form(tmp_path):
    d = _doc(_exp(), law=None)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    r = _read(out)
    _check_equal(r['z'], _direct(dv.SaltExpansion(BETA_V, dict(SH)), [_a_mode()], _win(),
                                 _omega(d)))
    acc = r['man']['feedback']['kernel_record']['accounting']['effects']
    assert acc['salt_temperature.density']['form'] == 'expansion'
    # retargeted (PL2-D6 DV-a criterion (2)): the summary names salt expansion only,
    # the other keys stay APPLICABILITY_DENSITY_VOID's (was: the constant whole)
    _check_applicability(r['man']['applicability'], SUM_EXPANSION)
    assert r['man']['applicability'] != run_noise.APPLICABILITY_DENSITY_VOID


def test_top_level_void_form_judgment_call(tmp_path):
    """The implementer's call: 'void' is accepted as a top-level channel form."""
    d = _doc(_void())
    rc, out = _run(tmp_path, d)
    assert rc == 0
    r = _read(out)
    _check_equal(r['z'], _direct(dv.VoidChannels(_lib_law(), dict(SH)), [_a_mode()], _win(),
                                 _omega(d)))
    assert r['man']['feedback']['kernel_record']['accounting']['effects'][
        'void.temperature'] == dict(role='feedback', part=0, form='void')
    # PL2-D6 DV-a criterion (3): a bare void names void only
    _check_applicability(r['man']['applicability'], SUM_VOID)


def test_density_as_a_set_part_judgment_call(tmp_path):
    """The implementer's call: 'density' (feedback.density_channels on the critical
    system, a DerivativeChannels of effect salt_temperature) is accepted as a set part.
    Beside a void part it runs and equals the direct kernel; beside a spectral
    production part it is refused (rule A: the density form carries the total)."""
    dens = dict(form='density', beta_V_per_K=BETA_V, salt_share_sigma_a=0.8)
    d = _doc(_set(dens, _void()))
    rc, out = _run(tmp_path, d)
    assert rc == 0
    system = ns.system_from_case(config.load_case(FLOW_1G))
    dch = fb.density_channels(BETA_V, {'sigma_a': 0.8, 'nu_sigma_f': 1.0}, system)
    channels = dv.ChannelSet((dch, dv.VoidChannels(_lib_law(), dict(SH))))
    _check_equal(_read(out)['z'], _direct(channels, [_a_mode()], _win(), _omega(d)))
    _refused(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), dens), law=None))


def test_density_part_beside_total_production_is_refused(tmp_path):
    """Rule A with a density part (AC-2 row 4, Dn form)."""
    dens = dict(form='density', beta_V_per_K=BETA_V, salt_share_sigma_a=1.0)
    with pytest.raises(config.ConfigError):
        _load(tmp_path, _doc(_set(_prod(), dens), law=None))


def test_pressure_mode_with_own_shares_on_a_stagnant_base(tmp_path):
    """The implementer's call: a pressure mode (own salt_share_* keys) is accepted on a
    stagnant base with a sink; its column equals the direct kernel's."""
    p_sh = dict(sigma_a=0.6, nu_sigma_f=0.9, D=0.4, scatter=1.0)
    d = _doc(_set(_prod('salt_temperature.spectral'), _exp()),
             modes=[dict(name='P', kind='pressure',
                         **{f'salt_share_{k}': v for k, v in p_sh.items()}), A_MODE],
             base=STAG_1G,
             detectors=[dict(name='u', kind='uniform', normalization='absolute')])
    case = _load(tmp_path, d)
    assert case['modes'][0]['kind'] == 'pressure'
    rc, out = _run(tmp_path, d)
    assert rc == 0
    law = _lib_law()
    channels = dv.ChannelSet((fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.SaltExpansion(BETA_V, dict(SH))))
    kr = _direct(channels, [dv.PressureMode('P', law, p_sh), _a_mode()],
                 [ns.Detector('u', 'uniform', normalization='absolute')], _omega(d),
                 base=STAG_1G, stagnant=True)
    _check_equal(_read(out)['z'], kr)


# --------------------------------------- PL2-D6 DV-a: the applicability summary

LAW_ZERO = dict(LAW, mean_void_fraction=0.0)     # c_T = 0.0: the void part carries no effect
P_MODE = dict(name='P', kind='pressure', **SH_KEYS)

# (id, channels, modes, law, the summary, the role-feedback forms of the accounting)
DVA_CASES = [
    ('set1-production', _set(_prod()), None, None, SUM_FEEDBACK, {'production'}),
    ('production-attributed-gas-mass', _prod(),
     [A_MODE, dict(name='G', effect='void.gas_mass', terms=[dict(kind='absorption')])],
     None, SUM_FEEDBACK, {'production'}),
    ('spectral-attributed-density', _prod('salt_temperature.spectral'),
     [dict(name='Dn', effect='salt_temperature.density', terms=[dict(kind='absorption')])],
     None, SUM_FEEDBACK, {'production'}),
    ('production-pressure-driver', _prod(), [P_MODE, A_MODE], LAW, SUM_FEEDBACK,
     {'production'}),
    ('set-spectral-zero-void', _set(_prod('salt_temperature.spectral'), _void()), None,
     LAW_ZERO, SUM_FEEDBACK, {'production'}),
    ('set-spectral-expansion', _set(_prod('salt_temperature.spectral'), _exp()), None, None,
     SUM_EXPANSION, {'production', 'expansion'}),
    ('set-zero-production-void-pressure', _set(_prod(a_s=0.0, a_g=0.0), _void()),
     [P_MODE, A_MODE], LAW, SUM_VOID, {'void'}),
    ('set-expansion-void', _set(_exp(), _void()), None, LAW, SUM_BOTH, {'expansion', 'void'}),
    # REV-47f0472-01: more than four effects (VM10) with a summary naming expansion only
    ('set-spectral-expansion-pressure-gas-mass',
     _set(_prod('salt_temperature.spectral'), _exp()),
     [P_MODE, A_MODE, dict(name='G', effect='void.gas_mass', terms=[dict(kind='absorption')])],
     LAW, SUM_EXPANSION, {'production', 'expansion'}),
]


@pytest.mark.parametrize('channels,modes,law,summary,forms',
                         [c[1:] for c in DVA_CASES], ids=[c[0] for c in DVA_CASES])
def test_dva_summary_names_only_the_held_expansion_and_void(tmp_path, channels, modes, law,
                                                           summary, forms):
    """PL2-D6 DV-a criteria (2)-(5) (REV-70f9a37-53): every case writes an
    accounting record, and its applicability is APPLICABILITY_DENSITY_VOID
    with the summary naming only the salt expansion and void that a
    role-feedback effect carries. A prescribed mode (attributed to
    void.gas_mass or salt_temperature.density) or a pressure driver names
    nothing, nor does a void part with c_T = 0.0. Kills MD6-1 (the constant
    summary), MD6-2 (form void counted as expansion), MD6-3 (roles driver
    or prescribed name void), MD6-7 (keyed on the effect-name prefix), and
    the test author's TM-3 (the empty case falls back to the density-void
    summary), TM-4 (only the summary of APPLICABILITY_FEEDBACK kept) and
    TM-6 (the summary from the channel classes, holds_expansion/holds_void,
    blind to a zero part). The last case holds five effects (graphite and
    spectral production, the expansion, a pressure driver and a void.gas_mass
    prescribed mode) and names expansion only: kills the verifier's VM10
    (the constant whole above four effects; REV-47f0472-01)."""
    d = _doc(channels, modes=modes, law=law)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    man = _read(out)['man']
    acc = man['feedback']['kernel_record']['accounting']['effects']
    assert {e['form'] for e in acc.values() if e['role'] == 'feedback'} == forms
    _check_applicability(man['applicability'], summary)
    if summary == SUM_FEEDBACK:
        assert man['applicability']['summary'] == run_noise.APPLICABILITY_FEEDBACK['summary']


def test_dva_applicability_without_accounting_is_unchanged(tmp_path):
    """PL2-D6 DV-a: a production channel alone (no accounting record) keeps
    APPLICABILITY_FEEDBACK whole."""
    d = _doc(_prod(), law=None)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    man = _read(out)['man']
    assert 'accounting' not in man['feedback']['kernel_record']
    assert man['applicability'] == run_noise.APPLICABILITY_FEEDBACK


# ------------------------------------------------- build_modes, forcing record

def test_build_modes_attributes_and_builds_pressure(tmp_path):
    """MR14 and the kind pressure branch."""
    d = _doc(_set(_prod('salt_temperature.spectral'), _exp(), _void()),
             modes=[INLET, dict(name='P', kind='pressure', **SH_KEYS),
                    dict(name='G', effect='void.gas_mass', terms=[dict(kind='absorption')]),
                    dict(name='U', terms=[dict(kind='absorption')])])
    case = _load(tmp_path, d)
    modes = run_noise.build_modes(case)
    assert isinstance(modes[0], fb.InletTemperatureMode)
    assert isinstance(modes[1], dv.PressureMode) and modes[1].law == _lib_law()
    assert modes[1].shares == dv.PressureMode('P', _lib_law(), dict(SH)).shares
    assert isinstance(modes[2], dv.AttributedMode)
    assert modes[2].effect == 'void.gas_mass' and modes[2].name == 'G'
    assert isinstance(modes[3], ns.Mode)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    man = _read(out)['man']
    acc = man['feedback']['kernel_record']['accounting']
    assert acc['unattributed'] == ['U']
    by = {m['name']: m for m in man['modes']}
    assert by['G']['effect'] == 'void.gas_mass' and by['G']['role'] == 'prescribed'
    assert 'effect' not in by['U'] and 'role' not in by['U']


def test_forcing_record_unwraps_an_attributed_mode(tmp_path):
    """MR13: mode_forcing_record and compute_kernel take an AttributedMode."""
    d = _doc(_prod('salt_temperature.spectral'),
             modes=[dict(name='G', effect='void.gas_mass', terms=[dict(kind='absorption')])],
             law=None)
    # a lone production channel with a salt_effect is a feedback part: no set needed
    case = _load(tmp_path, d)
    system = ns.system_from_case(config.load_case(FLOW_1G))
    omega = _omega(d)
    plain = [ns.absorption_mode('G', ns.uniform(), 0, 'relative')]
    att = run_noise.build_modes(case)
    assert isinstance(att[0], dv.AttributedMode)
    a = run_noise.mode_forcing_record(system, att, omega)
    b = run_noise.mode_forcing_record(system, plain, omega)
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True,
                                                                     default=float)
    rc, out = _run(tmp_path, d)
    assert rc == 0
    z = _read(out)['z']
    adv = _read(out)['man']['modes'][0]['advected']
    assert adv is False
    kr = _direct(fb.ProductionChannels(-4.712e-5, -6.66e-5,
                                       salt_effect='salt_temperature.spectral'),
                 plain, _win(), omega)
    _check_equal(z, kr)


# ------------------------------------------------------------ RN-2 refusals

def _refused(tmp_path, d, match=None):
    with pytest.raises(config.ConfigError, match=match):
        _load(tmp_path, d)
    rc, out = _run(tmp_path, d, name='refused')
    assert rc == 2 and not out.exists()


def _m(effect=None, name='m'):
    d = dict(name=name, terms=[dict(kind='absorption')])
    if effect:
        d['effect'] = effect
    return d


def test_row1_total_production_beside_expansion_refused_rule_a(tmp_path):      # MR1
    _refused(tmp_path, _doc(_set(_prod(), _exp()), law=None), 'salt_temperature')


def test_row2_spectral_production_beside_expansion_accepted(tmp_path):         # MR2
    case = _load(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _exp()), law=None))
    assert case['feedback']['channels']['parts'][0]['salt_effect'] == 'salt_temperature.spectral'


def test_row3_two_expansions_refused(tmp_path):
    _refused(tmp_path, _doc(_set(_exp(), _exp(1.0e-4)), law=None))


def test_row4_derivative_or_density_beside_expansion_refused(tmp_path):
    deriv = dict(form='derivative', sigma_a_salt_per_cm_K=1.0e-6)
    _refused(tmp_path, _doc(_set(deriv, _exp()), law=None))
    dens = dict(form='density', beta_V_per_K=BETA_V, salt_share_sigma_a=1.0)
    _refused(tmp_path, _doc(_set(dens, _exp()), law=None))


def test_row5_zero_production_beside_expansion_accepted(tmp_path):
    _load(tmp_path, _doc(_set(_prod(a_s=0.0, a_g=0.0), _exp()), law=None))


def test_row6_expansion_and_void_accepted(tmp_path):
    _load(tmp_path, _doc(_set(_exp(), _void())))
    _load(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _exp(), _void())))


def test_row7_mode_attributed_to_a_carried_effect_refused_rule_b(tmp_path):    # MR3
    _refused(tmp_path, _doc(_exp(), modes=[_m('salt_temperature.density')], law=None),
             'twice|already')


def test_row8_mode_under_a_parents_coverage_refused(tmp_path):
    _refused(tmp_path, _doc(_prod(), modes=[_m('salt_temperature.spectral')], law=None))


def test_row9_spectral_production_with_density_mode_accepted(tmp_path):
    case = _load(tmp_path, _doc(_prod('salt_temperature.spectral'),
                                modes=[_m('salt_temperature.density')], law=None))
    assert case['modes'][0]['effect'] == 'salt_temperature.density'


def test_row10_void_part_with_a_void_temperature_mode_refused(tmp_path):
    _refused(tmp_path, _doc(_void(), modes=[_m('void.temperature')]))
    _load(tmp_path, _doc(_void(), modes=[_m('void.pressure')]))


def test_row10_pressure_driver_and_a_void_pressure_mode_refused(tmp_path):
    """Rule B for drivers (owner 2026-12-14): a pressure mode and a mode attributed to
    void.pressure."""
    _refused(tmp_path, _doc(_void(), modes=[dict(name='P', kind='pressure', **SH_KEYS),
                                             _m('void.pressure')]))


def test_row11_zero_production_with_any_effect_mode_accepted(tmp_path):
    _load(tmp_path, _doc(_prod(a_s=0.0, a_g=0.0), modes=[_m('salt_temperature')], law=None))


@pytest.mark.parametrize('bad', ['salt', 'salt_temperature.', 'Void', 'void.pressure.x'])
def test_row12_unknown_effect_refused(tmp_path, bad):                          # MR6
    _refused(tmp_path, _doc(_prod(), modes=[_m(bad)], law=None), 'unknown effect|effect')


def test_row13_inlet_mode_and_untagged_mode_accepted(tmp_path):
    case = _load(tmp_path, _doc(_prod(), modes=[INLET, _m()], law=None))
    assert [m['name'] for m in case['modes']] == ['T_in', 'm']
    assert 'effect' not in case['modes'][1]


def test_effect_without_a_feedback_block_refused(tmp_path):                    # MR7
    d = _doc(_prod(), modes=[_m('void.gas_mass')], law=None)
    del d['feedback']
    _refused(tmp_path, d, 'feedback')


def test_pressure_without_void_law_refused(tmp_path):                          # MR4
    d = _doc(_set(_prod('salt_temperature.spectral'), _exp()), law=None,
             modes=[dict(name='P', kind='pressure', **SH_KEYS)])
    _refused(tmp_path, d, 'void_law')
    d2 = _doc(_prod(), law=None, modes=[dict(name='P', kind='pressure', **SH_KEYS)])
    _refused(tmp_path, d2, 'void_law')


def test_pressure_without_a_feedback_block_refused(tmp_path):                  # MR4
    d = _doc(_prod(), modes=[dict(name='P', kind='pressure', **SH_KEYS)])
    del d['feedback']
    _refused(tmp_path, d, 'feedback')


def test_void_part_without_void_law_refused(tmp_path):                         # MR5
    _refused(tmp_path, _doc(_void(), law=None), 'void_law')
    _refused(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _void()), law=None),
             'void_law')


def test_invalid_void_law_refused(tmp_path):
    for law in (dict(LAW, mean_void_fraction=1.0), dict(LAW, mean_void_fraction=-0.1),
                dict(LAW, gas_temperature_K=0.0)):
        _refused(tmp_path, _doc(_prod(), law=law,
                                modes=[dict(name='P', kind='pressure', **SH_KEYS)]))


@pytest.mark.parametrize('mutate', [
    lambda d: d['feedback'].update(channels=_prod('salt_temperature.bogus')),
    lambda d: d['feedback']['void_law'].pop('gas_temperature_K'),
    lambda d: d['feedback']['void_law'].update(extra=1.0),
    lambda d: d['modes'][0].update(kind='pressure'),                       # terms and kind
    lambda d: d['modes'][0].update(salt_share_sigma_a=0.5),                # share on a term mode
    lambda d: d['feedback'].update(channels=dict(form='expansion', beta_V_per_K=BETA_V)),
    lambda d: d['feedback'].update(channels=dict(form='set', parts=[])),
    lambda d: d['feedback'].update(channels=_exp(salt_share_sigma_a=1.5)),
])
def test_schema_refusals(tmp_path, mutate):
    d = _doc(_prod(), law=LAW)
    mutate(d)
    _refused(tmp_path, d)


def test_pressure_mode_with_effect_or_without_sigma_a_share_refused(tmp_path):
    d = _doc(_exp(), modes=[dict(name='P', kind='pressure', effect='void.pressure', **SH_KEYS)])
    _refused(tmp_path, d)
    d = _doc(_exp(), modes=[dict(name='P', kind='pressure', salt_share_D=0.5)])
    _refused(tmp_path, d)       # salt_share_sigma_a is required on a pressure mode


def test_inlet_driver_and_a_mode_attributed_to_it_refused_rule_b(tmp_path):    # V3
    _refused(tmp_path, _doc(_prod(), law=None, modes=[INLET, _m('inlet_temperature')]),
             'twice|already|drives')


def test_derivative_part_with_salt_effect_beside_expansion(tmp_path):          # V4, V5
    deriv = dict(form='derivative', sigma_a_salt_per_cm_K=1.0e-6,
                 salt_effect='salt_temperature.spectral')
    d = _doc(_set(deriv, _exp()), law=None)
    case = _load(tmp_path, d)
    assert case['feedback']['channels']['parts'][0]['salt_effect'] == 'salt_temperature.spectral'
    rc, out = _run(tmp_path, d)
    assert rc == 0
    channels = dv.ChannelSet((fb.DerivativeChannels(sigma_a_salt_per_cm_K=1.0e-6,
                                                    salt_effect='salt_temperature.spectral'),
                              dv.SaltExpansion(BETA_V, dict(SH))))
    _check_equal(_read(out)['z'], _direct(channels, [_a_mode()], _win(), _omega(d)))


# ------------------------------------------------------------ hashing

def test_new_keys_are_hashed_only_when_given(tmp_path):                        # MR12
    base = _doc(_prod(), law=None)
    case = _load(tmp_path, base)
    ch = case['feedback']['channels']
    assert 'salt_effect' not in ch and 'void_law' not in case['feedback']
    assert not any('effect' in m for m in case['modes'])
    with_eff = _doc(_prod('salt_temperature'), law=None)
    c2 = _load(tmp_path, with_eff)
    assert c2['feedback']['channels']['salt_effect'] == 'salt_temperature'
    assert c2['physics_sha256'] != case['physics_sha256']
    assert c2['sha256'] != case['sha256']
    with_law = _doc(_prod(), law=LAW)
    c3 = _load(tmp_path, with_law)
    assert c3['feedback']['void_law'] == LAW
    assert c3['physics_sha256'] != case['physics_sha256']
    with_mode = _doc(_prod(), law=None, modes=[_m('void.gas_mass')])
    c4 = _load(tmp_path, with_mode)
    assert c4['physics_sha256'] != _load(tmp_path, _doc(_prod(), law=None,
                                                        modes=[_m()]))['physics_sha256']


def test_hash_changes_with_shares_and_law_values(tmp_path):
    a = _load(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _exp(), _void())))
    b = _load(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _exp(),
                                  _void(**dict(SH_KEYS, salt_share_D=0.5)))))
    c = _load(tmp_path, _doc(_set(_prod('salt_temperature.spectral'), _exp(), _void()),
                             law=dict(LAW, gas_temperature_K=900.0)))
    assert len({a['physics_sha256'], b['physics_sha256'], c['physics_sha256']}) == 3
    ch = _set(_prod('salt_temperature.spectral'), _exp(), _void())
    p1 = _load(tmp_path, _doc(ch, modes=[dict(name='P', kind='pressure', **SH_KEYS)]))
    p2 = _load(tmp_path, _doc(ch, modes=[dict(name='P', kind='pressure',
                                              **dict(SH_KEYS, salt_share_D=0.5))]))
    p3 = _load(tmp_path, _doc(ch, modes=[dict(name='P', kind='pressure',
                                              **dict(SH_KEYS, salt_share_sigma_a=0.5))]))
    assert len({p1['physics_sha256'], p2['physics_sha256'], p3['physics_sha256']}) == 3
    assert len({p1['sha256'], p2['sha256'], p3['sha256']}) == 3


def test_shipped_configs_validate_and_hash_without_the_new_keys():
    for p in sorted(NOISE_DIR.glob('*.yaml')):
        case = config.load_noise_sim(p)
        fbk = case.get('feedback')
        if p.name == EXAMPLE.name:
            assert fbk['void_law'] == LAW
            continue
        if fbk is not None:
            assert 'void_law' not in fbk
            ch = fbk['channels']
            assert 'salt_effect' not in ch
        assert not any('effect' in m for m in case['modes'])


def test_main_exit_2_and_no_output_on_a_refusal(tmp_path):
    d = _doc(_set(_prod(), _exp()), law=None)
    rc, out = _run(tmp_path, d)
    assert rc == 2 and not out.exists()
