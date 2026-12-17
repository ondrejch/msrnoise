"""CF-0 / CF-7 of card TASK-20261201-01 R4a2f
(tests/test_feedback_window_mesh.py::test_cf0_cf7_against_base).

Writes, for the msrnoise first on sys.path, into a fresh directory --out:

* ``digests.json``: {msrnoise: the imported package's path, digests: {case:
  {field: sha256}}} of the heat option (heat_speed_cm_s, heat_loop_time_s)
  with no window (arrays and records) and with the window (0, L) (arrays
  only: the records gain the window's keys) on tN1 (64 cells), its
  broadcast CellSystem and TS-1-F (40 cells), production channels
  (-8.712e-5, -6.66e-5), r_T 0.5, nodes 'cells' and edges; feedback.kernel
  routes 'augmented' and 'loop' (rod, whole-slab fission and inlet modes,
  return_states), thermal_block, augmented_block (with the modes'
  right-hand sides), thermal_omega_res and reactivity_coefficients. Array
  digests are sha256 of dtype, shape and bytes; records sorted JSON with
  ``environment`` and ``wall_time_s`` removed (make_feedback_p7_cr0a.py).
* ``blocks.npz``: with a window strictly inside ((12.5, 75) cm on tN1, (22,
  50) cm on TS-1-F), nodes 'cells' and edges, omega 1e-3 and 0.5 rad/s,
  augmented_block's coupling, B_T and T as dense arrays, with the node of
  every cell, the cells inside the window (centres in (a, b)) and G + C,
  under keys '<case>|<part>'.

The digests are bitwise only on one machine and environment, so nothing
is stored: the test runs this script in two children of one interpreter,
on an export of the base (``git archive 667c0b74 src`` first on
PYTHONPATH) and on the msrnoise under test, and compares. By hand:

    PYTHONPATH=<export>/src .venv/bin/python tests/fixtures/make_feedback_window_cf0.py \\
        --out <scratch>/base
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
CARD = 'TASK-20261201-01 R4a2f CF-0, CF-7'
OMEGA = (1e-3, 1e-1, 1.0)
ALPHA = (-8.712e-5, -6.66e-5)


def _p7():
    spec = importlib.util.spec_from_file_location(
        'make_feedback_p7_cr0a', TESTS/'fixtures'/'make_feedback_p7_cr0a.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def systems():
    """{name: (system, window strictly inside, heat speed, heat loop time,
    node edges inside that window)}."""
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    import feedback_exact as fx
    import test_noise_sim_cells as C
    s = fx.flowing_fixture('tN1', 64)
    return {'tN1-64': (s, (12.5, 75.0), 25.0, 3.25, (12.5, 25.0, 37.5, 50.0, 75.0)),
            'tN1-64-cells': (C.broadcast_cells(s), (12.5, 75.0), 25.0, 3.25,
                             (12.5, 25.0, 37.5, 50.0, 75.0)),
            'TS-1-F': (C.csys('TS-1-F'), (22.0, 50.0), 3.5, 16.73, (22.0, 30.0, 40.0, 50.0))}


def model(fb, *, nodes, window, u_h, tau_h):
    kw = dict(heat_speed_cm_s=u_h, heat_loop_time_s=tau_h)
    if window is not None:
        kw['window_cm'] = window
    th = fb.ThermalModel(power_W=8.0e+6, salt_heat_capacity_J_per_K=2.0e+6,
                         graphite_heat_capacity_J_per_K=6.444e+6, conductance_W_per_K=3.6e+4,
                         salt_power_fraction=0.934, loop_return_fraction_T=0.5, nodes=nodes, **kw)
    return fb.FeedbackModel(th, fb.ProductionChannels(*ALPHA))


def digests() -> dict:
    g = _p7()
    from msrnoise import feedback as fb
    from msrnoise import noise_sim as ns
    out = {}
    for name, (s, win, u_h, tau_h, edges) in systems().items():
        L = float(s.mesh.length)
        modes = [ns.absorption_mode('rod', shape=ns.window(*win)),
                 ns.fission_mode('fis', groups=tuple([1.0]*s.G)),
                 fb.inlet_temperature_mode('T_in')]
        dets = [ns.Detector('d0', groups=0),
                ns.Detector('own', 'window', x_lo_cm=win[0], x_hi_cm=win[1],
                            groups=tuple([1.0]*s.G), normalization='own')]
        full_edges = (0.0,)+tuple(edges)+(L,)
        for label, window, nodes in (('none-cells', None, 'cells'),
                                     ('none-edges', None, full_edges),
                                     ('full-cells', (0.0, L), 'cells'),
                                     ('full-edges', (0.0, L), full_edges)):
            fm = model(fb, nodes=nodes, window=window, u_h=u_h, tau_h=tau_h)
            records = window is None
            d = {}
            for route in ('augmented', 'loop'):
                k = fb.kernel(s, fm, modes, dets, OMEGA, route=route, return_states=True)
                for f, v in sorted(k.items()):
                    if isinstance(v, np.ndarray):
                        d[f'{route}/{f}'] = g.digest(v)
                if records:
                    d[f'{route}/record'] = g.record_digest(k['record'])
            tb = fb.thermal_block(s, fm, 0.5)
            for f in ('matrix', 'power_input', 'inlet_input', 'node_of_cell'):
                d[f'thermal/{f}'] = g.digest(tb[f])
            ab = fb.augmented_block(s, fm, 0.5, modes)
            for f in ('matrix', 'A', 'B_T', 'coupling', 'T', 'power_map', 'rhs'):
                d[f'augmented/{f}'] = g.digest(ab[f])
            rc = fb.reactivity_coefficients(s, fm)
            d['reactivity'] = g.record_digest(dict(a=rc['alpha_salt_per_K'],
                                                   b=rc['alpha_graphite_per_K'], k0=rc['k0'],
                                                   table=rc['k_table']))
            d['omega_res'] = g.record_digest(fb.thermal_omega_res(s, fm))
            if records:
                d['thermal/record'] = g.record_digest(tb['record'])
                d['augmented/record'] = g.record_digest(ab['record'])
                d['reactivity/record'] = g.record_digest(rc['record'])
            out[f'{name}/{label}'] = d
    return out


def blocks() -> dict:
    from msrnoise import feedback as fb
    out = {}
    for name, (s, win, u_h, tau_h, edges) in systems().items():
        dx = np.asarray(s.mesh.cell_widths, dtype=float)
        x = np.cumsum(dx)-dx/2
        inside = (x > win[0]) & (x < win[1])
        for label, nodes in (('cells', 'cells'), ('edges', edges)):
            fm = model(fb, nodes=nodes, window=win, u_h=u_h, tau_h=tau_h)
            for om in (1e-3, 0.5):
                ab = fb.augmented_block(s, fm, om)
                key = f'{name}-{label}-{om!r}'
                for part in ('coupling', 'B_T', 'T'):
                    out[f'{key}|{part}'] = np.asarray(ab[part].toarray())
                out[f'{key}|node'] = np.asarray(fb.thermal_block(s, fm, om)['node_of_cell'])
                out[f'{key}|inside'] = inside
                out[f'{key}|G1'] = np.array(s.G+s.C)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True, help='a fresh directory')
    a = ap.parse_args()
    path = Path(a.out)
    if path.exists():
        print(f'{path} exists', file=sys.stderr)
        return 2
    path.mkdir(parents=True)
    import msrnoise
    rec = dict(card=CARD, msrnoise=str(Path(msrnoise.__file__).resolve().parent),
               digests=digests())
    (path/'digests.json').write_text(json.dumps(rec, indent=1, sort_keys=True)+'\n')
    np.savez(path/'blocks.npz', **blocks())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
