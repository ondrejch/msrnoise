"""CR-0a base record of the separate heat transport (tests/test_feedback_heat_transport.py).

Digests (sha256 of dtype, shape and bytes; records as sorted JSON with
``environment`` and ``wall_time_s`` removed and every ``msrnoise_version``
value masked) of the msrnoise.feedback paths
with the thermal model's heat_speed_cm_s and heat_loop_time_s unset (the
default), on the first-kernel and plant-return fixtures of tests/feedback_exact.py at 16 cells:

* feedback.kernel on tS, tN1, tN2, tZ, tO and tU (r_T = 0.9, not a power of 2;
  nodes 1 and 'cells'; the AP-toy production channels and the absorption-only
  derivative form; routes 'augmented' and 'loop'; the fixture modes plus the
  inlet mode on flowing systems; the fixture detectors; omega 1e-4, 1e-2, 1,
  1e2 rad/s; states returned): every array and the record;
* the zero short-circuit (every coefficient 0.0) on tS, tN1, tZ, tU;
* the plant-return plant (tP at the system's loop time) on tN1, tZ and tU, both routes;
* decay heat (a salt and a fixed family) on tN1 and a fixed family on tS;
* feedback.thermal_block and feedback.augmented_block at 0.5 rad/s, the
  latter with decay heat too; feedback.thermal_omega_res (eps 2e-2 and
  1e-3); feedback.reactivity_coefficients;
* the time_domain augmented system (fv_critical base on tN1, tZ and tU,
  system base on tS) and time_domain.discrete_kernel with feedback on tZ;
* at_power.solve on tN1, tZ and tU (the state's arrays and record) and
  at_power.kernel on both routes;
* run_noise.loop_return on every flowing fixture;
* feedback.kernel on C2 (the shipped case, r_T = 1, nodes 1).

tU (added here; built by tu_system): msr_1g_flowing at u = 17.3 cm/s,
loop 6.1 s, return fraction 0.95, faces reflecting and zero_flux, 16 cells
of 100 cm: L/u is not a binary fraction, so M_f u/L and M_f/(L/u) differ in
their last bits (the default Wc of the separate heat transport is M_f u/L).

The values are bitwise only on one OpenBLAS kernel, so the record is keyed
by the OpenBLAS core name of the process (as feedback_plant_return_base.json).

Regenerate from an export of the base commit (never the tree under test):

    git archive <base commit> src | tar -x -C <scratch>/base
    PYTHONPATH=<scratch>/base/src .venv/bin/python tests/fixtures/make_feedback_heat_transport_base.py \
        --base-commit 'before the separate heat transport' --out tests/fixtures/feedback_heat_transport_base.json
    OPENBLAS_CORETYPE=Haswell PYTHONPATH=<scratch>/base/src .venv/bin/python \
        tests/fixtures/make_feedback_heat_transport_base.py --base-commit 'before the separate heat transport' \
        --out tests/fixtures/feedback_heat_transport_base.json

Each call adds (or replaces) the record of its own core; the module file
of msrnoise must lie outside the tree (checked).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parents[1]
CORE_SYMBOLS = ('scipy_openblas_get_corename64_', 'scipy_openblas_get_corename',
                'openblas_get_corename64_', 'openblas_get_corename')
OMEGA = (1e-4, 1e-2, 1.0, 1e2)
R_T = 0.9
#: Keys left out of every record digest. 'answer_error' (the estimated error of the
#: answers) came after the stored base records; every other key is compared, so a record
#: that differs in anything else still fails.
DROP = frozenset({'environment', 'wall_time_s', 'answer_error'})
#: The package version is masked in every record: each ``msrnoise_version``
#: value is digested as VERSION_MASK, the value that every stored base record
#: carries, so the stored digests stand and the digests do not depend on the
#: version; every other byte is compared.
VERSION_KEY = 'msrnoise_version'
VERSION_MASK = '0.3.0'
KERNEL_ARRAYS = ('K', 'states', 'backward_error', 'thermal_backward_error', 'dT_salt',
                 'dT_graphite', 'dT_outlet', 'power', 'K_open', 'y0', 'omega_rad_s',
                 'thermal_above_omega_res', 'deposited_power')
KERNEL_RECORDS = ('record', 'feedback', 'thermal_omega_res')


def blas_cores() -> set:
    """The OpenBLAS core names of every OpenBLAS library mapped into this
    process (empty when none can be asked)."""
    maps = Path('/proc/self/maps')
    if not maps.is_file():
        return set()
    paths = sorted({ln.split()[-1] for ln in maps.read_text().splitlines()
                    if len(ln.split()) >= 6 and ln.split()[-1].startswith('/')
                    and 'openblas' in ln.split()[-1].rsplit('/', 1)[-1].lower()})
    out = set()
    for path in paths:
        lib = ctypes.CDLL(path)
        for symbol in CORE_SYMBOLS:
            fn = getattr(lib, symbol, None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                core = fn()
                out.add(None if core is None else core.decode())
                break
    return out


def digest(a) -> str:
    if hasattr(a, 'toarray'):
        a = a.toarray()
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def _plain(obj):
    """obj as JSON data: numpy values as Python ones, complex as [re, im],
    the DROP keys removed and the VERSION_KEY values masked at every depth
    (exact float reprs kept)."""
    if isinstance(obj, dict):
        return {str(k): (VERSION_MASK if k == VERSION_KEY else _plain(v)) for k, v in obj.items()
                if k not in DROP}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return _plain(obj.item())
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


def record_digest(rec) -> str:
    return hashlib.sha256(json.dumps(_plain(rec), sort_keys=True).encode()).hexdigest()


def thermal_model(fb, fx, system, r_T, nodes, *, plant=None, heat=False):
    """The AP-toy values's thermal model; heat=True sets heat_speed_cm_s = system.u and
    heat_loop_time_s = system.loop_time_s (the CR-0a identity)."""
    th = fx.thermal_params(system, r_T)
    kw = {}
    if heat:
        kw = dict(heat_speed_cm_s=system.u, heat_loop_time_s=system.loop_time_s)
    return fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                           graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                           salt_power_fraction=th['gamma'], loop_return_fraction_T=r_T,
                           sink_conductance_W_per_K=th['Ks'], nodes=nodes, plant=plant, **kw)


def model(fb, fx, system, channel, r_T, nodes, *, plant=None, decay=None, heat=False):
    form, cs, cg = channel
    ch = (fb.ProductionChannels(cs, cg) if form == 'production' else
          fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))
    return fb.FeedbackModel(thermal_model(fb, fx, system, r_T, nodes, plant=plant, heat=heat),
                            ch, decay_heat=decay)


def kernel_digests(k) -> dict:
    out = {f: digest(k[f]) for f in KERNEL_ARRAYS if k.get(f) is not None}
    out.update({f: record_digest(k[f]) for f in KERNEL_RECORDS})
    return out


def block_digests(ab) -> dict:
    out = {f: digest(v) for f, v in sorted(ab.items())
           if isinstance(v, np.ndarray) or hasattr(v, 'toarray')}
    out['record'] = record_digest(ab['record'])
    return out


def decay_models(dh):
    """A salt and a fixed family (flowing), a fixed family alone (stagnant)."""
    both = dh.DecayHeat((dh.HeatFamily('s1', 0.7, 0.03, 'salt'),
                         dh.HeatFamily('f1', 0.0053, 0.041, 'fixed')))
    fixed = dh.DecayHeat((dh.HeatFamily('f1', 0.0053, 0.066, 'fixed'),))
    return both, fixed


def flowing_loop_keys():
    """The fixtures with a loop (where the separate heat transport is
    allowed): the identity of CR-0a runs on these."""
    return ('tN1', 'tN2', 'tZ', 'tU')


_TU = {}


def tu_system(n: int = 16):
    """tU: msr_1g_flowing at u = 17.3 cm/s (L/u not a binary fraction),
    loop 6.1 s, return fraction 0.95, faces reflecting and zero_flux, n
    cells of 100 cm."""
    if n not in _TU:
        if str(TESTS) not in sys.path:
            sys.path.insert(0, str(TESTS))
        import feedback_exact as fx
        from msrnoise import noise_sim as ns
        from msrnoise.mesh import slab_1d
        med, pre = fx.material('msr_1g_flowing')
        med = dict(med, u=17.3)
        _TU[n] = ns.flowing_system(slab_1d(fx.L_CM, n), med, pre, 6.1, 0.95,
                                   verified_band_rad_s=(0.1, 1e3), name=f'tU-{n}',
                                   left='reflecting', right='zero_flux')
    return _TU[n]


def system(fx, name):
    return tu_system(16) if name == 'tU' else fx.system_by_key((name, 16))


def digests(heat: bool = False) -> dict:
    """The CR-0a digests of the msrnoise first on sys.path. heat=True sets
    the option to the system's u and loop_time_s on every system with a
    loop (the identity; other systems and the refusing paths are left
    out) and returns the arrays only (records differ by the added keys)."""
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    import feedback_exact as fx
    from msrnoise import (at_power, decay_heat as dh, feedback as fb, noise_sim as ns,
                          time_domain as td)
    from msrnoise.workflows import run_noise
    names = flowing_loop_keys() if heat else ('tS', 'tN1', 'tN2', 'tZ', 'tO', 'tU')
    out = {}

    def put(key, d):
        if heat:
            d = {f: v for f, v in d.items() if f not in ('record', 'feedback')}
        out[key] = d

    both, fixed = decay_models(dh)
    for name in names:
        s = system(fx, name)
        modes = list(fx.fixture_modes(s))
        if s.kind == 'flowing':
            modes.append(fb.inlet_temperature_mode('T_inlet'))
        dets = fx.fixture_detectors(s)
        for nodes in (1, 'cells'):
            for ck, ch in (('prod', fx.PROD_APTOY), ('deriv', fx.DERIV_ABS)):
                fm = model(fb, fx, s, ch, R_T, nodes, heat=heat)
                for route in ('augmented', 'loop'):
                    k = fb.kernel(s, fm, modes, dets, OMEGA, route=route, return_states=True)
                    put(f'{name}-{nodes}-{ck}-{route}', kernel_digests(k))
            fm = model(fb, fx, s, fx.PROD_APTOY, R_T, nodes, heat=heat)
            tb = fb.thermal_block(s, fm, 0.5)
            put(f'{name}-{nodes}-tb', block_digests(tb))
            ab = fb.augmented_block(s, fm, 0.5, modes)
            put(f'{name}-{nodes}-ab', block_digests(ab))
            for eps in (2e-2, 1e-3):
                res = fb.thermal_omega_res(s, fm, eps)
                out[f'{name}-{nodes}-res-{eps}'] = dict(res=record_digest(res))
        # the zero short-circuit
        if name in ('tS', 'tN1', 'tZ', 'tU'):
            fm = model(fb, fx, s, ('production', 0.0, 0.0), R_T, 'cells', heat=heat)
            k = fb.kernel(s, fm, modes, dets, OMEGA, return_states=True)
            put(f'{name}-zero', kernel_digests(k))
        # reactivity coefficients (nodes 1)
        if name in ('tS', 'tN1', 'tZ', 'tO', 'tU'):
            for ck, ch in (('prod', fx.PROD_APTOY), ('deriv', fx.DERIV_ABS)):
                rc = fb.reactivity_coefficients(s, model(fb, fx, s, ch, R_T, 1, heat=heat))
                d = dict(values=digest(np.array([rc['alpha_salt_per_K'],
                                                 rc['alpha_graphite_per_K'], rc['k0']])),
                         table=record_digest(rc['k_table']), record=record_digest(rc['record']))
                put(f'{name}-rc-{ck}', d)
        # run_noise.loop_return (the pure-delay H_T of run_noise)
        if s.kind == 'flowing' and not heat:
            fm = model(fb, fx, s, fx.PROD_APTOY, R_T, 1)
            out[f'{name}-loop_return'] = dict(H=digest(run_noise.loop_return(s, fm, OMEGA)))
    # the plant-return plant at the system's loop time
    for name in ('tN1', 'tZ', 'tU'):
        s = system(fx, name)
        modes = list(fx.fixture_modes(s))+[fb.inlet_temperature_mode('T_inlet')]
        dets = fx.fixture_detectors(s)
        plant = fb.PlantReturn(**fx.plant_tP(float(s.loop_time_s), fx.WC))
        for nodes in (1, 'cells'):
            fm = model(fb, fx, s, fx.PROD_APTOY, 0.0, nodes, plant=plant, heat=heat)
            for route in ('augmented', 'loop'):
                k = fb.kernel(s, fm, modes, dets, OMEGA, route=route, return_states=True)
                put(f'{name}-{nodes}-plant-{route}', kernel_digests(k))
            put(f'{name}-{nodes}-plant-tb', block_digests(fb.thermal_block(s, fm, 0.5)))
    # C2 (the shipped case)
    s = fx.system_by_key('C2')
    fm = model(fb, fx, s, fx.PROD_APTOY, 1.0, 1, heat=heat)
    modes = (ns.absorption_mode('abs', unit='1/cm'), ns.fission_mode('fis', groups=fx.all_groups(1)),
             fb.inlet_temperature_mode('inlet'))
    put('C2', kernel_digests(fb.kernel(s, fm, modes, [ns.Detector('g0', groups=0)], OMEGA)))
    if heat:
        return out
    # decay heat (refused with the option: default path only)
    for name, dec in (('tN1', both), ('tS', fixed)):
        s = fx.system_by_key((name, 16))
        modes = list(fx.fixture_modes(s))
        if s.kind == 'flowing':
            modes.append(fb.inlet_temperature_mode('T_inlet'))
        dets = fx.fixture_detectors(s)
        fm = model(fb, fx, s, fx.PROD_APTOY, R_T, 'cells', decay=dec)
        for route in ('augmented', 'loop'):
            k = fb.kernel(s, fm, modes, dets, OMEGA, route=route, return_states=True)
            out[f'{name}-dh-{route}'] = kernel_digests(k)
        out[f'{name}-dh-ab'] = block_digests(fb.augmented_block(s, fm, 0.5, modes))
    # time domain (refused with the option: default path only)
    for name, base in (('tN1', 'fv_critical'), ('tZ', 'fv_critical'), ('tU', 'fv_critical'),
                       ('tS', 'system')):
        s = system(fx, name)
        fm = model(fb, fx, s, fx.PROD_APTOY, R_T, 'cells')
        tds = td.from_noise_system(s, base=base, feedback=fm)
        aug = td.augmented_system(tds)
        out[f'{name}-td'] = {f: digest(v) for f, v in sorted(vars(aug).items())
                             if isinstance(v, np.ndarray) or hasattr(v, 'toarray')}
        if name == 'tZ':
            dets = fx.fixture_detectors(s)
            for mode in (ns.absorption_mode('abs_rel'), fb.inlet_temperature_mode('T_inlet')):
                dt = td.step_size(tds, 0.1, 256)
                dk = td.discrete_kernel(tds, mode, dets, 0.1, dt)
                out[f'tZ-td-dk-{mode.name}'] = dict(
                    K=digest(dk['K']), theta=digest(dk['theta']),
                    K_T_outlet=digest(np.array([dk['K_T_outlet']])),
                    record=record_digest(dk['record']))
    # at power (refused with the option: default path only)
    for name in ('tN1', 'tZ', 'tU'):
        s = system(fx, name)
        modes = list(fx.fixture_modes(s))+[fb.inlet_temperature_mode('T_inlet')]
        dets = fx.fixture_detectors(s)
        fm = model(fb, fx, s, fx.PROD_APTOY, R_T, 'cells')
        st = at_power.solve(s, fm)
        d = {f: digest(getattr(st, f)) for f in ('sigma_a', 'nu_sigma_f', 'nu_crit', 'phi0', 'C0',
                                                  'phi0_iso', 'salt_K', 'graphite_K',
                                                  'node_power_fraction')}
        d['scalars'] = digest(np.array([st.k_hot, st.k_iso, st.inlet_K, st.power_W]))
        d['record'] = record_digest(st.record)
        out[f'{name}-ap-state'] = d
        for route in ('augmented', 'loop'):
            k = at_power.kernel(st, modes, dets, OMEGA, route=route, return_states=True)
            out[f'{name}-ap-{route}'] = kernel_digests(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-commit', required=True)
    a = ap.parse_args()
    import msrnoise
    tree = Path(__file__).resolve().parents[2]
    mod = Path(msrnoise.__file__).resolve()
    if tree in mod.parents:
        print(f'msrnoise is the tree\'s own ({mod}): put the base export first on PYTHONPATH',
              file=sys.stderr)
        return 2
    cores = blas_cores()
    if len(cores) != 1 or None in cores:
        print(f'OpenBLAS cores {cores}: need exactly one', file=sys.stderr)
        return 2
    core = cores.pop()
    path = Path(a.out)
    rec = json.loads(path.read_text()) if path.is_file() else dict(
        label='separate heat transport, CR-0a', base_commit=a.base_commit, records={})
    if rec['base_commit'] != a.base_commit:
        print(f'record is of base {rec["base_commit"]}, not {a.base_commit}', file=sys.stderr)
        return 2
    rec['records'][core] = digests()
    path.write_text(json.dumps(rec, indent=1, sort_keys=True)+'\n')
    print(core, len(rec['records'][core]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
