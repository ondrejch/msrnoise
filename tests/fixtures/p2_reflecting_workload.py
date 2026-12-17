"""Reflecting-face workload of TASK-20261003-01 P2's bitwise check
(tests/test_literature_p2.py::test_reflecting_results_bitwise_equal_to_base).

Run as a script by that test, once against the base tree (git archive of
35c3eaa, the TASK-20261004-01 merge; 252fe9e before the 2026-10-06 history rewrite) and once against the tree under test,
each in its own interpreter with PYTHONPATH set to that tree's src:

    python p2_reflecting_workload.py OUT.npz [--old-face-rule]

--old-face-rule (TASK-20261201-01 R4b2-1; tree under test only): patch
``tests/face_rule_ref.old_leakage`` (the base's harmonic-mean face rule,
transcribed) in for ``flowing.leakage`` first, so that P2's comparison with
the base stays bitwise on the graded leakage operators, whose faces all
take the series conductance at the R4b2-1 head.

Every call uses the base's API only (no left/right keyword of the
matrix-exponential entries, no zero_flux), i.e. the reflecting defaults and
the finite-volume vacuum / robin faces that existed before P2. The arrays
are written with np.savez; the test compares them bit for bit. No msrnoise
code is reproduced here.
"""
from __future__ import annotations

import sys

import numpy as np

from msrnoise import flowing, mesh, shooting

U, TAU = 20., 8.
MED1 = dict(D=1.0, v=2.2e5, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, u=U)
PRE1 = [{'beta': 0.0064, 'lambda': 0.0784}]
MED2 = dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[2.0e-3, 1.73e-2],
            nu_sigma_f=[1.0e-3, 2.02e-2], u=U, scatter=[[0., 0.], [8.3e-3, 0.]],
            chi_prompt=[1., 0.])
PRE2 = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': 0.0784}]
REFL1 = dict(D=0.9, v=2.2e5, sigma_a=2.0e-3, nu_sigma_f=0.0, u=U)


def _arr(x):
    if isinstance(x, (list, tuple)):
        return np.array([np.asarray(v) for v in x])
    return np.asarray(x)


def main(path: str) -> None:
    out = {}
    m = mesh.slab_1d(60., 24)
    graded = mesh.Mesh1D(np.cumsum([1., 2., 3., 2., 1.])-np.array([1., 2., 3., 2., 1.])/2,
                         np.array([1., 2., 3., 2., 1.]), 9.)
    D = np.array([1.0, 1.3, 0.7, 2.0, 1.1])
    for name, kw in (('refl', {}), ('vac', dict(left='vacuum', right='vacuum')),
                     ('robin', dict(left='robin', right='robin', gamma_left=.3,
                                    gamma_right=.7)),
                     ('mixed', dict(left='vacuum', right='robin', gamma_right=.2))):
        out[f'leakage_{name}'] = flowing.leakage(graded, D, **kw).toarray()
        out[f'block1_{name}'] = flowing.coupled_block(m, MED1, PRE1, .5, TAU, 1., **kw).toarray()
        out[f'block2_{name}'] = flowing.coupled_block(m, MED2, PRE2, .5, TAU, 1., **kw).toarray()
        phi, C = flowing.solve_coupled(m, MED2, PRE2, 2., TAU, 1., source_n=[1., .5], **kw)
        out[f'solve2_{name}_phi'], out[f'solve2_{name}_C'] = _arr(phi), _arr(C)
    phi, C = flowing.solve_coupled(m, MED1, PRE1, 1., None, 1., source_n=1.,
                                   source_c=[np.linspace(0., 1., 24)])
    out['solve1_open_phi'], out['solve1_open_C'] = _arr(phi), _arr(C)
    out['elim1'] = flowing.eliminated_neutron_operator(m, MED1, PRE1, .3, TAU, 1.).toarray()
    for tau in (TAU, None):
        key = 'loop' if tau else 'open'
        out[f'crit1_{key}'] = np.asarray(flowing.critical_sigma_a(MED1, PRE1, 60., tau, 1.))
        c2 = flowing.critical_sigma_a(MED2, PRE2, 60., tau, 1.)
        out[f'crit2_{key}_f'], out[f'crit2_{key}_sa'] = np.asarray(c2[0]), np.asarray(c2[1])
        for g, (med, pre) in (('1', (MED1, PRE1)), ('2', (MED2, PRE2))):
            st = flowing.static_reference_cell_averages(med, pre, 60., tau, 1., m)
            out[f'static{g}_{key}_phi0'] = _arr(st['phi0'])
            out[f'static{g}_{key}_C0'] = _arr(st['C0'])
            out[f'static{g}_{key}_sigma_a'] = np.asarray(st['sigma_a'])
            out[f'static{g}_{key}_bracket'] = np.asarray(st['root_bracket'])
            for w in (.1, 10., 1e3):
                out[f'harm{g}_{key}_{w:g}'] = _arr(flowing.harmonic_reference_cell_averages(
                    med, pre, m, w, tau, 1., 1.0, sigma_a=st['sigma_a'],
                    root_bracket=st['root_bracket']))
            q = 1. if g == '1' else [1., .5]
            for w in (0., 3.):
                ss = flowing.steady_source_cell_averages(med, pre, 60., tau, 1., m,
                                                         source_n=q, omega=w)
                out[f'source{g}_{key}_{w:g}_phi'] = _arr(ss[0])
                out[f'source{g}_{key}_{w:g}_C'] = _arr(ss[1])
                out[f'shoot{g}_{key}_{w:g}'] = _arr(shooting.harmonic_source_cell_averages(
                    med, pre, 60., m, w, tau, 1., q))
    # regions: fuel | reflector (1-G), the scan and the static reference
    regions = [dict(x0=0., x1=40., medium=MED1), dict(x0=40., x1=60., medium=REFL1)]
    out['crit1_regions'] = np.asarray(flowing.critical_sigma_a(MED1, PRE1, 60., TAU, 1.,
                                                               regions=regions))
    st = flowing.static_reference_cell_averages(MED1, PRE1, 60., TAU, 1., m, regions=regions)
    out['static1_regions_phi0'] = _arr(st['phi0'])
    np.savez(path, **out)


if __name__ == '__main__':
    if sys.argv[2:] == ['--old-face-rule']:
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import face_rule_ref
        flowing.leakage = face_rule_ref.old_leakage
    elif sys.argv[2:]:
        raise SystemExit(f'unknown arguments {sys.argv[2:]}')
    main(sys.argv[1])
