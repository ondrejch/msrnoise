"""CR0-0 default-path digests of card TASK-20261201-01 R4a0
(tests/test_surrogate_refine.py).

With ``refine`` omitted (and, where the msrnoise under test has the
keyword, with ``refine=0``) every field of the ``surrogate.StaticState``
(k, phi0, C0, psi0, psi0_C, eigenvalues, region, the problem's arrays; the
record as canonical JSON) and, for the loop states, every field of
``noise_sim.cell_system``'s ``CellSystem`` (arrays, ``critical_residual``)
and its ``describe()`` must equal the base's bit for bit, every
``msrnoise_version`` value masked (the package version, owner
2026-12-04). The R4a0 fields ``critical_backward_error``, ``critical_arm`` and the describe keys
``critical_backward_error``, ``critical_backward_error_rtol``,
``critical_arm`` are new; they are left out of the digests and listed
under ``new_fields`` instead.

States: TS-1-F (``docs/DIFFUSION_SURROGATE.md`` 13.3; lambda_mode with its
loop) at n = 40; a uniform 1-G and a uniform 2-G slab with reflecting,
zero-flux and mixed faces, with a loop and with an open inlet; and, with
``--p6d DIR`` (the gitignored P6d CASMO-2 plane set), static_state and
flowing_state (u = 170.027/9.4 cm/s, loop 25.2 s - L/u) at m = 2 and 8.

The digests are bitwise only on one machine and environment, so none is
stored: the test runs this script in two children of one interpreter, once
on ``git archive 9a9acf0e src`` (first on PYTHONPATH) and once on the
msrnoise under test, and compares. By hand:

    PYTHONPATH=<export>/src .venv/bin/python tests/fixtures/make_surrogate_refine_cr00.py \
        --out <scratch>/base.json [--p6d DIR]
    .venv/bin/python tests/fixtures/make_surrogate_refine_cr00.py --out <scratch>/head.json

``--out`` writes {msrnoise, has_refine, digests, new_fields} as JSON (an
existing file is refused).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parents[1]
CARD = 'TASK-20261201-01 R4a0 CR0-0'
NEW_CELL_FIELDS = ('critical_backward_error', 'critical_arm')
NEW_DESCRIBE_KEYS = ('critical_backward_error', 'critical_backward_error_rtol', 'critical_arm')


def _arr(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


#: The package version is masked in every record (owner 2026-12-04, "Mask
#: msrnoise_version"): each ``msrnoise_version`` value is digested as this
#: constant; the key itself and every other byte are compared.
VERSION_KEY = 'msrnoise_version'
VERSION_MASK = '<msrnoise_version masked>'


def _plain(v):
    if isinstance(v, np.ndarray):
        return {'__array__': _arr(v)}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict) or hasattr(v, 'items'):
        return {str(k): (VERSION_MASK if k == VERSION_KEY else _plain(x)) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, float):
        return {'__float__': v.hex()}
    return v


def _json(v) -> str:
    return hashlib.sha256(json.dumps(_plain(v), sort_keys=True, allow_nan=True)
                          .encode()).hexdigest()


def state_digest(st) -> dict:
    d = {'k': float(st.k).hex()}
    for f in ('phi0', 'C0', 'psi0', 'psi0_C', 'eigenvalues'):
        d[f] = _arr(getattr(st, f))
    d['region'] = None if st.region is None else _arr(st.region)
    d['mesh'] = _arr(np.concatenate([np.asarray(st.mesh.cell_centers, float),
                                     np.asarray(st.mesh.cell_widths, float),
                                     [float(st.mesh.length)]]))
    d['problem'] = _json(dict(st.problem))
    d['record'] = _json(dict(st.record))
    return d


def cell_digest(c, new: list) -> dict:
    d = {}
    for f in dataclasses.fields(c):
        if f.name in NEW_CELL_FIELDS:
            new.append(f.name)
            continue
        v = getattr(c, f.name)
        if f.name == 'mesh':
            v = np.concatenate([np.asarray(v.cell_centers, float),
                                np.asarray(v.cell_widths, float), [float(v.length)]])
        d[f.name] = _arr(v) if isinstance(v, np.ndarray) else _json(v)
    desc = dict(c.describe())
    for key in NEW_DESCRIBE_KEYS:
        if key in desc:
            new.append('describe.'+key)
            desc.pop(key)
    d['describe'] = _json(desc)
    blk = c.block(0.0).tocsc()
    d['block0'] = _arr(np.concatenate([blk.data.real, blk.data.imag,
                                       blk.indices.astype(float), blk.indptr.astype(float)]))
    return d


def digests(p6d: Path | None) -> tuple[dict, bool, list]:
    sys.path.insert(0, str(TESTS))
    import lambda_refine_ref as R
    from msrnoise import noise_sim as ns
    from msrnoise import surrogate as sg
    from msrnoise.mesh import Mesh1D
    has_refine = 'refine' in inspect.signature(sg.lambda_mode).parameters
    out, new = {}, []

    def add(name, fn, loop: bool):
        variants = {'omitted': fn({})}
        if has_refine:
            variants['refine0'] = fn({'refine': 0})
        out[name] = {}
        for v, st in variants.items():
            rec = state_digest(st)
            if loop:
                try:
                    rec['cell_system'] = cell_digest(
                        ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name=name), new)
                except ValueError as exc:
                    rec['cell_system'] = 'refused: '+str(exc).split(' (card')[0]
            out[name][v] = rec

    for name, case in R.fixture_cases().items():
        mesh = Mesh1D(case['centers'], case['widths'], float(np.sum(case['widths'])))
        kw = {k: v for k, v in case['kwargs'].items()}

        def run(extra, mesh=mesh, kw=kw, case=case):
            return sg.lambda_mode(mesh, case['D'], case['v'], case['sigma_a'],
                                  case['nu_sigma_f'], [dict(p) for p in case['precursors']],
                                  **kw, **extra)
        add(name, run, kw.get('loop_time_s') is not None)
    if p6d is not None:
        s = sg.read(p6d)
        L = float(s.z_edges_cm[-1]-s.z_edges_cm[0])
        u = 170.027/9.4
        for m in (2, 8):
            add(f'p6d-static-m{m}', lambda extra, m=m: sg.static_state(s, m), False)
            add(f'p6d-flow-m{m}', lambda extra, m=m: sg.flowing_state(
                s, m, u=u, loop_time_s=25.2-L/u), True)
            # static_state/flowing_state gain no keyword: their refine0
            # variant is the call itself (design item 1)
    return out, has_refine, sorted(set(new))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--p6d', type=Path, default=None,
                    help='the P6d CASMO-2 plane set directory (optional)')
    a = ap.parse_args(argv)
    import msrnoise
    d, has_refine, new = digests(a.p6d)
    rec = dict(card=CARD, msrnoise=str(Path(msrnoise.__file__).resolve().parent),
               has_refine=has_refine, digests=d, new_fields=new)
    with open(a.out, 'x') as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
