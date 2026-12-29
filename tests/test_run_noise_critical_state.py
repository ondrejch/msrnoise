"""``critical_state: own`` of ``run_noise``: the loader key, the outputs, the
feedback route, the refusals, and the example
``configs/noise/flowing_slab_1g_own_critical.yaml``.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from msrnoise import config, critical_state as cs, noise_sim as ns, spectra
from msrnoise import feedback as fb
from msrnoise.workflows import run_noise

import test_run_noise_feedback as FB
from test_noise_sim_loader import FLOW_1G as FLOW_1G_YAML, SEED as SEED_YAML
from test_noise_sim_loader import _canonical_sha, doc, load, refused
from test_noise_sim_run_noise import (FLOW_1G, FLOW_2G, GATES, NOISE_DIR, OUTPUTS, PKG, SEED,
                                      _base_path, _main, _names, _read, _small_doc, _write)

EX4 = 'flowing_slab_1g_own_critical'


@pytest.fixture(scope='module')
def systems():
    return {c: ns.system_from_case(config.load_case(_base_path(c))) for c in (FLOW_1G, FLOW_2G)}


@pytest.fixture(scope='module')
def examples(tmp_path_factory):
    d = tmp_path_factory.mktemp(EX4)/'out'
    rc = _main(NOISE_DIR/f'{EX4}.yaml', d)
    return {EX4: dict(rc=rc, out=d, **_read(d))}


@pytest.fixture(scope='module')
def library(systems):
    """The example's kernel from hand-built library calls."""
    system = cs.own_critical_system(systems[FLOW_1G])
    modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, 'relative')]
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    kr = ns.kernel(system, modes, dets, np.geomspace(1.0e-6, 1.0e-2, 17))
    return {EX4: dict(system=system, kr=kr)}


def test_the_example_loads_and_writes_signed_exponents_only():
    path = NOISE_DIR/f'{EX4}.yaml'
    values = '\n'.join(line.split('#', 1)[0] for line in path.read_text().splitlines())
    assert re.search(r'\d[eE][+-]\d', values) and not re.search(r'\d[eE]\d', values)
    case = config.load_noise_sim(path)
    assert case['name'] == EX4 and case['critical_state'] == 'own'
    assert case['output_convention'] == {'per': 'Hz', 'sides': 'one'}


def test_the_example_exits_0_and_equals_the_library_route(examples, library):
    r, lib = examples[EX4], library[EX4]
    assert r['rc'] == 0 and _names(r['out']) == OUTPUTS
    gates = r['man']['verification']['gates']
    assert set(gates) == set(GATES) and all(g['pass'] for g in gates.values())
    for k in ('omega_rad_s', 'f_hz', 'K', 'y0', 'backward_error', 'below_verified_band',
              'above_verified_band', 'advected_above_omega_res'):
        assert np.array_equal(r['z'][k], lib['kr'][k]), k
    assert np.array_equal(r['z']['phi0'], lib['system'].phi0)
    # the spectra, from the library kernel and the input densities of the YAML
    z, f = r['z'], lib['kr']['f_hz']
    s_q = spectra.white_csd(f, np.diag([1.0e-6]), 'Hz', 'one')
    s_y = spectra.propagate_csd(lib['kr']['K'], s_q, None)
    assert np.array_equal(z['S_q'], s_q) and not z['S_e'].any()
    for key, want in (('S_y', s_y), ('apsd', spectra.apsd(s_y)),
                      ('coherence', spectra.coherence(s_y)), ('phase', spectra.phase(s_y))):
        assert np.array_equal(z[key], want, equal_nan=True), key
    K = lib['kr']['K']
    own_sy = 1.0e-6*np.einsum('fdm,fem->fde', K, K.conj())
    assert np.allclose(z['S_y'], own_sy, rtol=1e-13, atol=0)
    assert r['man']['case_sha256'] == _canonical_sha(r['cfg'])


# ================================================================ the loader

# (case_sha256, physics_sha256) of every configs/noise/ case that existed
# before the key critical_state, computed from the code as it was before the key
HASHES_WITHOUT_THE_KEY = {
    'flowing_slab_1g_feedback': ('55b54a9b9f75dc2c88c5b78ee93db22ed9b8cd4556198bd0726c41795e07ef3c',
                                 '37b07f7de0d14b8899c721281b99c6d751f1f083b496bc404e1b5682825c761d'),
    'flowing_slab_1g_feedback_density_void':
        ('edd9c655fe607d3ce0992ecd5b835ae2a234cdccf7063c6770e76f5901736b64',
         '7acc7051fad5b7f301125ff7e7fe3ea3a5cd229b66f4429766150a69b57a5364'),
    'flowing_slab_1g_feedback_inlet':
        ('0b8e3d028a5f61e8eaa8a99a3a86091a9f1d36c12ddd91ea85545d6288aed360',
         'e4dbe86d21280266c5cf165a4d63cd202d5f0acae2e9d0c0417de9bda440c6ea'),
    'flowing_slab_1g_windows': ('c0d770eae910d144645b5043c4f52df6e55b044c345d4e2bdcfa04672052f20f',
                                'b5beb7719a811377b4e89476eb5a64383188fb0232a8ef855bddeba21926f863'),
    'flowing_slab_2g_groups': ('23aadf522204f8c4ac3e1a683e69f0cc48c7a1895f7c8de3b5950629a27f870e',
                               'bd3ac904db6335b100945c6782561beba33d74d247a6c01c2c8a92b30043344d'),
    'n1_stagnant_seed_1g': ('e258a5f5862e120561a261710e2d6ab335c6f5f8bfbbe3407b77cbcf4ce1a8bf',
                            '0083b9611ce632e8fe69f9437853faec207d722b714dac081aad02c0c6bd0953'),
}


@pytest.mark.parametrize('name', sorted(HASHES_WITHOUT_THE_KEY))
def test_without_critical_state_nothing_is_resolved_or_hashed(name):
    """The key absent: not in the resolved config, the returned value None,
    both hashes those of the tree before the key."""
    case = config.load_noise_sim(NOISE_DIR/f'{name}.yaml')
    assert case['critical_state'] is None
    assert 'critical_state' not in case['resolved_config']
    assert (case['sha256'], case['physics_sha256']) == HASHES_WITHOUT_THE_KEY[name]


def test_a_given_critical_state_is_resolved_and_in_both_hashes(tmp_path):
    """own and continuous are each kept, resolved, and hashed; the three
    forms (absent, continuous, own) have three case and three physics
    hashes."""
    seen = []
    for value in (None, 'continuous', 'own'):
        d = doc(FLOW_1G_YAML, **({} if value is None else {'critical_state': value}))
        case = load(tmp_path, d)
        assert case['critical_state'] == value
        assert case['resolved_config'].get('critical_state') == value
        assert case['sha256'] == _canonical_sha(case['resolved_config'])
        seen.append((case['sha256'], case['physics_sha256']))
    assert len({s for s, _ in seen}) == 3 and len({p for _, p in seen}) == 3
    # the physics hash carries the key itself, not only through the case hash
    named = doc(FLOW_1G_YAML, critical_state='own', name='another')
    assert load(tmp_path, named)['physics_sha256'] == seen[2][1]


@pytest.mark.parametrize('value', ['own', 'continuous'])
def test_critical_state_is_refused_on_a_stagnant_base(tmp_path, value):
    refused(tmp_path, doc(SEED_YAML, critical_state=value), 'critical_state: needs a flowing base case')


@pytest.mark.parametrize('value', ['Own', 'fv', '', True, False, None, 1, ['own'], {'own': True}],
                         ids=repr)
def test_an_unknown_critical_state_is_refused(tmp_path, value):
    """Only the two strings; a bool is not own."""
    refused(tmp_path, doc(FLOW_1G_YAML, critical_state=value), 'noise_sim validation failed')


# ======================================================= outputs

def _flow_doc(base=FLOW_1G, fmin=1.0e-6, fmax=1.0e-4, n=3, **over) -> dict:
    """One relative uniform absorption mode and the two window detectors on
    a flowing base case; white source."""
    groups = {'groups': 0} if base == FLOW_2G else {}
    d = dict(name='crit', base_case=str(_base_path(base)),
             frequency=dict(unit='rad/s', min=fmin, max=fmax, n_points=n, spacing='log'),
             modes=[dict(name='A', terms=[dict(kind='absorption', **groups)])],
             detectors=[dict(name='up', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                             normalization='own', **groups),
                        dict(name='down', kind='window', x_lo_cm=75.0, x_hi_cm=100.0,
                             normalization='own', **groups)],
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-6),
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/crit'))
    d.update(over)
    return d


def _run_doc(tmp_path, d, tag) -> dict:
    out = tmp_path/tag
    assert _main(_write(tmp_path, d, f'{tag}.yaml'), out) == 0
    return _read(out)


def test_own_record_is_that_of_the_replaced_system(examples, library, systems):
    """The manifest's critical_record is critical_record of the library's
    own-state system (at its own state, |k - 1| <= 1e-10), not of the given
    one (k - 1 = 8.85e-7); the verified band says at which state the base
    case was checked."""
    man = examples[EX4]['man']
    rec = man['critical_record']
    assert rec == json.loads(json.dumps(cs.critical_record(library[EX4]['system'])))
    assert rec['at_own_state'] is True and abs(rec['k_fv_minus_1']) <= 1e-10
    given = cs.critical_record(systems[FLOW_1G])
    assert given['k_fv_minus_1'] == pytest.approx(8.85e-7, rel=1e-2)
    assert 'critical state of the continuous model' in man['verified_band']['basis']
    assert 'critical_record' in man['verified_band']['basis']
    assert examples[EX4]['cfg']['critical_state'] == 'own'
    # other state, other numbers
    assert not np.array_equal(examples[EX4]['z']['phi0'], systems[FLOW_1G].phi0)


def test_without_own_there_is_no_record_and_continuous_is_the_default(tmp_path, systems):
    """Absent and continuous: the same arrays bit for bit, the given system's
    flux, no critical_record and no note in the verified band; continuous is
    in the resolved config, absent is not."""
    runs = {tag: _run_doc(tmp_path, _flow_doc(**over), tag)
            for tag, over in (('absent', {}), ('continuous', {'critical_state': 'continuous'}))}
    for r in runs.values():
        assert 'critical_record' not in r['man']
        assert 'critical_record' not in r['man']['verified_band']['basis']
        assert np.array_equal(r['z']['phi0'], systems[FLOW_1G].phi0)
    assert 'critical_state' not in runs['absent']['cfg']
    assert runs['continuous']['cfg']['critical_state'] == 'continuous'
    za, zc = runs['absent']['z'], runs['continuous']['z']
    assert set(za) == set(zc)
    for k in set(za) - {'case_sha256', 'physics_sha256'}:
        assert za[k].dtype == zc[k].dtype and za[k].shape == zc[k].shape, k
        assert za[k].tobytes() == zc[k].tobytes(), k


def test_own_two_groups_equals_the_library_route(tmp_path, systems):
    """2-G (D = 1.45, 0.85): K, y0, the backward error, and phi0 are those of
    noise_sim.kernel on own_critical_system, bit for bit."""
    r = _run_doc(tmp_path, _flow_doc(FLOW_2G, 1.0e-4, 1.0e+1, 6, critical_state='own'), 'g2')
    own = cs.own_critical_system(systems[FLOW_2G])
    modes = [ns.absorption_mode('A', ns.uniform(), 0, 'relative')]
    dets = [ns.Detector('up', 'window', x_lo_cm=0.0, x_hi_cm=25.0, groups=0, normalization='own'),
            ns.Detector('down', 'window', x_lo_cm=75.0, x_hi_cm=100.0, groups=0,
                        normalization='own')]
    kr = ns.kernel(own, modes, dets, r['z']['omega_rad_s'])
    for k in ('K', 'y0', 'backward_error'):
        assert np.array_equal(r['z'][k], kr[k]), k
    assert np.array_equal(r['z']['phi0'], own.phi0)
    assert r['man']['critical_record']['at_own_state'] is True


def test_own_response_grows_as_one_over_omega(tmp_path):
    """Without feedback |K| omega at 1e-6 and 1e-5 rad/s is that at 1e-4
    within 1e-3 with own; in the default state the response levels off and
    the product at 1e-6 is below a tenth."""
    for tag, over in (('own', {'critical_state': 'own'}), ('default', {})):
        z = _run_doc(tmp_path, _flow_doc(**over), tag)['z']
        assert np.allclose(z['omega_rad_s'], [1.0e-6, 1.0e-5, 1.0e-4], rtol=1e-12, atol=0)
        flat = np.abs(z['K'])*z['omega_rad_s'][:, None, None]
        if tag == 'own':
            assert np.max(np.abs(flat[:2]/flat[2] - 1.0)) <= 1e-3
        else:
            assert np.max(flat[0]/flat[2]) < 0.1


@pytest.mark.parametrize('doc_, message', [
    (dict(base=SEED, critical_state='own'), 'needs a flowing base case'),
    (dict(critical_state='exact'), 'noise_sim validation failed'),
    (dict(critical_state=True), 'noise_sim validation failed')], ids=['stagnant', 'unknown', 'bool'])
def test_a_bad_critical_state_exits_2_without_output(tmp_path, capsys, doc_, message):
    d = _flow_doc(**doc_)
    if doc_.get('base') == SEED:                 # a stagnant base has no window in groups
        d = _small_doc(critical_state='own')
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 2
    err = capsys.readouterr().err
    assert 'noise case failed' in err and message in err
    assert not out.exists()


def test_a_refusal_of_own_critical_system_exits_2_with_its_message(tmp_path, capsys,
                                                                   monkeypatch):
    """No fallback to the default state: with acceptance bounds that nothing
    passes, own_critical_system refuses, run_noise exits 2 with that message
    and writes nothing; the same case without the key still runs."""
    monkeypatch.setattr(ns, 'CELL_CRIT_RTOL', -1.0)
    monkeypatch.setattr(ns, 'CELL_BACKWARD_RTOL', -1.0)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _flow_doc(critical_state='own')), out) == 2
    err = capsys.readouterr().err
    assert 'own_critical_system: the state is not critical' in err
    assert not out.exists()
    assert _main(_write(tmp_path, _flow_doc(), 'plain.yaml'), tmp_path/'plain') == 0


def test_help_names_the_option_and_low_power(capsys):
    """With feedback the option matters at low power, so the help says so."""
    with pytest.raises(SystemExit) as exc:
        run_noise.main(['--help'])
    assert exc.value.code == 0
    text = ' '.join(capsys.readouterr().out.split())
    assert 'critical_state: own' in text and 'low power' in text


def test_the_schema_description_names_low_power():
    schema = json.loads((PKG/'schemas'/'noise_sim.schema.json').read_text())
    assert 'low power' in ' '.join(schema['properties']['critical_state']['description'].split())


# ================================================ with feedback

OWN = dict(critical_state='own')


def test_own_with_feedback_is_the_library_route_and_near_the_default(tmp_path, systems):
    """The feedback example with critical_state: own on 29 frequencies from
    1e-6 to 10 rad/s: every kernel array bit for bit feedback.kernel on
    own_critical_system; within 2e-3 of the default state's kernel at every
    frequency, detector, and mode."""
    doc = FB._yaml(FB.NOISE_DIR/f'{FB.FBCASE}.yaml')
    doc['base_case'] = str(FB.FLOW_1G)
    doc['frequency'] = dict(unit='rad/s', min=1.0e-6, max=1.0e+1, n_points=29, spacing='log')
    doc.pop('band_variances')
    runs = {}
    for tag, over in (('own', OWN), ('default', {})):
        out = tmp_path/tag
        assert _main(_write(tmp_path, dict(doc, **over), f'{tag}.yaml'), out) == 0
        runs[tag] = _read(out)
    z = runs['own']['z']
    own = cs.own_critical_system(systems[FLOW_1G])
    model = fb.FeedbackModel(
        fb.ThermalModel(FB.P0, FB.MF, FB.MG, FB.HA, FB.GAMMA, loop_return_fraction_T=0.0, nodes='cells'),
        fb.ProductionChannels(FB.ALPHA_S, FB.ALPHA_G))
    modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, 'relative'),
             ns.absorption_mode('A_advected', ns.advected(), 0, 'relative')]
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    kr = fb.kernel(own, model, modes, dets, z['omega_rad_s'])
    for k in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power', 'y0',
              'backward_error', 'thermal_backward_error'):
        assert np.array_equal(z[k], kr[k]), k
    assert np.array_equal(z['phi0'], own.phi0)
    assert runs['own']['man']['critical_record']['at_own_state'] is True
    assert 'critical_record' not in runs['default']['man']
    default = runs['default']['z']['K']
    assert not np.array_equal(z['K'], default)
    assert np.max(np.abs(z['K'] - default)/np.abs(default)) <= 2e-3


def test_own_replaces_the_system_before_a_density_channel_is_built(tmp_path, systems):
    """A density channel takes its derivatives from the system's nu_sigma_f,
    so it must be built on the own-state system: K is feedback.kernel with
    fb.density_channels of that system, bit for bit, and not the one with
    the channel of the given system."""
    d = FB._doc(FB.FLOW_1G, FB._block(dict(FB.DENS), nodes='cells'), fmin=1.0e-4)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, dict(d, **OWN)), out) == 0
    z = _read(out)['z']
    given = systems[FLOW_1G]
    own = cs.own_critical_system(given)
    modes, dets = FB._lib_modes(FB.FLOW_1G)

    def direct(channel_system):
        model = fb.FeedbackModel(
            fb.ThermalModel(FB.P0, FB.MF, FB.MG, FB.HA, FB.GAMMA, nodes='cells'),
            fb.density_channels(2.0e-4, {'sigma_a': 0.5, 'nu_sigma_f': 1.0}, channel_system))
        return fb.kernel(own, model, modes, dets, z['omega_rad_s'])['K']
    assert np.array_equal(z['K'], direct(own))
    assert not np.array_equal(z['K'], direct(given))


def test_own_with_the_density_and_void_set_runs_at_the_own_state(tmp_path, systems):
    """The density and void example with critical_state: own: exit 0, every
    check, the state recorded as the system's own, the own flux stored."""
    doc = FB._yaml(FB.NOISE_DIR/'flowing_slab_1g_feedback_density_void.yaml')
    doc['base_case'] = str(FB.FLOW_1G)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, dict(doc, **OWN)), out) == 0
    r = _read(out)
    assert FB._failing(r['man']['verification']['gates']) == set()
    assert r['man']['critical_record']['at_own_state'] is True
    assert np.array_equal(r['z']['phi0'],
                          cs.own_critical_system(systems[FLOW_1G]).phi0)
