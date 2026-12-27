"""PL-0 base record of the plant return (tests/test_feedback_plant.py).

Digests (sha256 of dtype, shape and bytes) of msrnoise.feedback results
without a plant: feedback.kernel on the fixtures tS, tN1, tN2, tZ and tO of tests/test_feedback_routes.py
at 16 cells (r_T = 0.5, nodes 1 and 'cells', the AP-toy production channels and
the absorption-only derivative form, routes 'augmented' and 'loop', the
fixture modes plus the inlet mode on flowing systems, the fixture detectors,
omega 1e-4, 1e-2, 1, 1e2 rad/s), their records' inputs and derived parts,
the same kernels on tN1 and tZ with r_T = 0.9 (production channels),
feedback.augmented_block at 0.5 rad/s, feedback.kernel on C2 (512 cells,
r_T = 1) and the time_domain augmented system of tZ at 16 cells. The values
are bitwise only on one OpenBLAS kernel, so the record is keyed by the
OpenBLAS core name of the process.

Regenerate from an export of the base commit (never the tree under test):

    git archive <base commit> src | tar -x -C <scratch>/base
    PYTHONPATH=<scratch>/base/src .venv/bin/python tests/fixtures/make_feedback_plant_return_base.py \
        --base-commit 'before the plant return' --out tests/fixtures/feedback_plant_return_base.json
    OPENBLAS_CORETYPE=Haswell PYTHONPATH=<scratch>/base/src .venv/bin/python \
        tests/fixtures/make_feedback_plant_return_base.py --base-commit 'before the plant return' \
        --out tests/fixtures/feedback_plant_return_base.json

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
RT_OMEGA = (1e-4, 1e-2, 1.0, 1e2)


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
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def _model(fb, fx, system, channel, r_T, nodes):
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                         salt_power_fraction=th['gamma'], loop_return_fraction_T=r_T,
                         sink_conductance_W_per_K=th['Ks'], nodes=nodes)
    form, cs, cg = channel
    ch = (fb.ProductionChannels(cs, cg) if form == 'production' else
          fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))
    return fb.FeedbackModel(tm, ch)


def digests() -> dict:
    """The PL-0 digests of the msrnoise first on sys.path."""
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    import feedback_exact as fx
    from msrnoise import feedback as fb, noise_sim as ns, time_domain as td
    out = {}
    for name in ('tS', 'tN1', 'tN2', 'tZ', 'tO'):
        s = fx.system_by_key((name, 16))
        modes = list(fx.fixture_modes(s))
        if s.kind == 'flowing':
            modes.append(fb.inlet_temperature_mode('T_inlet'))
        dets = fx.fixture_detectors(s)
        for nodes in (1, 'cells'):
            for ck, ch in (('prod', fx.PROD_APTOY), ('deriv', fx.DERIV_ABS)):
                fm = _model(fb, fx, s, ch, 0.5, nodes)
                for route in ('augmented', 'loop'):
                    k = fb.kernel(s, fm, modes, dets, RT_OMEGA, route=route, return_states=True)
                    key = f'{name}-{nodes}-{ck}-{route}'
                    out[key] = {f: digest(k[f]) for f in ('K', 'states', 'backward_error')}
                    rec = {kk: k['record'][kk] for kk in ('inputs', 'derived')}
                    out[key]['record'] = hashlib.sha256(
                        json.dumps(rec, sort_keys=True).encode()).hexdigest()
                ab = fb.augmented_block(s, fm, 0.5, modes)
                out[f'{name}-{nodes}-{ck}-ab'] = dict(matrix=digest(ab['matrix'].toarray()),
                                                      rhs=digest(ab['rhs']))
    # a return fraction that is not a power of 2 (a reassociated loop entry
    # changes its last bits; 0.5 and 1 hide that)
    for name in ('tN1', 'tZ'):
        s = fx.system_by_key((name, 16))
        modes = list(fx.fixture_modes(s))+[fb.inlet_temperature_mode('T_inlet')]
        dets = fx.fixture_detectors(s)
        for nodes in (1, 'cells'):
            fm = _model(fb, fx, s, fx.PROD_APTOY, 0.9, nodes)
            for route in ('augmented', 'loop'):
                k = fb.kernel(s, fm, modes, dets, RT_OMEGA, route=route, return_states=True)
                out[f'{name}-{nodes}-prod-{route}-rT0.9'] = {
                    f: digest(k[f]) for f in ('K', 'states', 'backward_error')}
    s = fx.system_by_key('C2')
    fm = _model(fb, fx, s, fx.PROD_APTOY, 1.0, 1)
    modes = (ns.absorption_mode('abs', unit='1/cm'), ns.fission_mode('fis', groups=fx.all_groups(1)),
             fb.inlet_temperature_mode('inlet'))
    k = fb.kernel(s, fm, modes, [ns.Detector('g0', groups=0)], RT_OMEGA)
    out['C2-K'] = digest(k['K'])
    s = fx.system_by_key(('tZ', 16))
    aug = td.augmented_system(td.from_noise_system(s, feedback=_model(fb, fx, s, fx.PROD_APTOY, 0.5,
                                                                      'cells')))
    out['td-tZ16'] = {f: digest(v.toarray() if hasattr(v, 'toarray') else v)
                      for f, v in sorted(vars(aug).items())
                      if isinstance(v, np.ndarray) or hasattr(v, 'toarray')}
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
        label='plant return, PL-0', base_commit=a.base_commit, records={})
    if rec['base_commit'] != a.base_commit:
        print(f'record is of base {rec["base_commit"]}, not {a.base_commit}', file=sys.stderr)
        return 2
    rec['records'][core] = digests()
    path.write_text(json.dumps(rec, indent=1, sort_keys=True)+'\n')
    print(core, len(rec['records'][core]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
