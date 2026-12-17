"""CA1-0 / CA2-0 default-path digests of card TASK-20261201-01 R4a1 and R4a2
(tests/test_noise_sim_cells.py, tests/test_feedback_window.py).

Digests (sha256 of dtype, shape and bytes; records as sorted JSON with
``environment`` and ``wall_time_s`` removed, as
tests/fixtures/make_feedback_p7_cr0a.py) of the default paths that R4a1
(``noise_sim.CellSystem``) and R4a2 (``ThermalModel.window_cm``) must
leave bit for bit:

* ``cr0a``: every key of make_feedback_p7_cr0a.digests() (the P1, P6b and
  P7a1 feedback fixtures tS, tN1, tN2, tZ, tO, tU and C2: feedback.kernel
  on both routes, the zero short-circuit, the D12 plant, decay heat,
  thermal_block, augmented_block, thermal_omega_res,
  reactivity_coefficients, time_domain, at_power, run_noise.loop_return);
* ``cr0a-heat``: make_feedback_p7_cr0a.digests(heat=True) (the P7a1
  two-speed fixture: the heat option at the system's speed and loop);
* ``noise``: noise_sim.kernel and noise_sim.mode_responses (delta_phi,
  delta_c, backward_error, forcing_n) on tS, tN1, tN2, tZ and tO (16 cells)
  with the fixture modes and detectors of tests/feedback_exact.py at
  omega 1e-4, 1e-2, 1, 1e2 rad/s, and noise_sim.Term.forcing of every
  fixture mode;
* ``run_noise``: every array of run_noise.run on each configs/noise/ case
  (noise_sim.kernel on the shipped cases, with and without feedback) and
  the system's description.

The digests are bitwise only on one machine and environment (the
OpenBLAS kernel and NumPy's SIMD dispatch both enter; REV-ca9fd00-01, -02),
so no digest is stored: tests/test_noise_sim_cells.py runs this script
twice in child processes of the same interpreter and environment, once on
an export of the base commit (``git archive 6527d2ca src``, first on
PYTHONPATH) and once on the msrnoise under test, and compares the two.
By hand:

    PYTHONPATH=<export>/src .venv/bin/python tests/fixtures/make_noise_sim_cells_ca10.py \
        --out <scratch>/base.json
    .venv/bin/python tests/fixtures/make_noise_sim_cells_ca10.py --out <scratch>/head.json

``--out`` writes {msrnoise: the imported package's path, digests: ...} as
JSON (an existing file is refused).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parents[1]
ROOT = TESTS.parent
OMEGA = (1e-4, 1e-2, 1.0, 1e2)
NOISE_CASES = ('flowing_slab_1g_feedback', 'flowing_slab_1g_feedback_inlet',
               'flowing_slab_1g_windows', 'flowing_slab_2g_groups', 'n1_stagnant_seed_1g')
CARD = 'TASK-20261201-01 R4a1 CA1-0'


def p7_generator():
    spec = importlib.util.spec_from_file_location(
        'make_feedback_p7_cr0a', TESTS/'fixtures'/'make_feedback_p7_cr0a.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def noise_digests(g) -> dict:
    """noise_sim.kernel, mode_responses and Term.forcing on the P1 fixtures."""
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    import feedback_exact as fx
    from msrnoise import noise_sim as ns
    out = {}
    for key in (('tS', 16), ('tN1', 16), ('tN2', 16), ('tZ', 16), ('tO', 16)):
        s = fx.system_by_key(key)
        modes = fx.fixture_modes(s)
        dets = fx.fixture_detectors(s)
        k = ns.kernel(s, modes, dets, OMEGA)
        d = {f: g.digest(k[f]) for f in ('K', 'y0', 'backward_error', 'omega_rad_s',
                                         'advected_above_omega_res')}
        d['describe'] = g.record_digest(dict(system=k['system'], modes=k['modes'],
                                             detectors=k['detectors'], units=k['units'],
                                             res=k['advected_omega_res']))
        out[f'{key[0]}-kernel'] = d
        for w in OMEGA:
            r = ns.mode_responses(s, modes, w)
            out[f'{key[0]}-responses-{w!r}'] = {f: g.digest(r[f]) for f in (
                'delta_phi', 'delta_c', 'backward_error', 'forcing_n')}
            fo = {}
            for m in modes:
                b_n, b_c = m.forcing(s, w)
                fo[m.name] = g.digest(np.asarray(b_n))
                fo[m.name+'-c'] = 'None' if b_c is None else g.digest(np.asarray(b_c))
            out[f'{key[0]}-forcing-{w!r}'] = fo
    return out


def run_noise_digests(g) -> dict:
    from msrnoise.workflows import run_noise
    out = {}
    for name in NOISE_CASES:
        r = run_noise.run(ROOT/'configs'/'noise'/f'{name}.yaml')
        d = {f: g.digest(v) for f, v in sorted(r['arrays'].items())
             if isinstance(v, np.ndarray)}
        d['system'] = g.record_digest(r['system'].describe())
        d['gates'] = g.record_digest(r['gates'])
        out[name] = d
    return out


def digests() -> dict:
    g = p7_generator()
    return dict(cr0a=g.digests(), cr0a_heat=g.digests(heat=True), noise=noise_digests(g),
                run_noise=run_noise_digests(g))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    path = Path(a.out)
    if path.exists():
        print(f'{path} exists', file=sys.stderr)
        return 2
    import msrnoise
    rec = dict(card=CARD, msrnoise=str(Path(msrnoise.__file__).resolve().parent),
               digests=digests())
    path.write_text(json.dumps(rec, indent=1, sort_keys=True)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
