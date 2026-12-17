"""Workload of TASK-20261003-01 P3's bitwise check
(tests/test_literature_p3.py::test_existing_numerics_bitwise_equal_to_base).

Run as a script by that test, once against the base tree (git archive of
3df0bb7, the master that P3 started from) and once against the tree under
test, each in its own interpreter with PYTHONPATH set to that tree's src:

    python p3_base_workload.py OUT.npz

Every call uses the base's API only (no source_c of
steady_source_cell_averages, no propagating forcing, no state_at_points,
no velocity_forcing): the computations P3's changes pass through
(flowing._region_full_matrix, _composite and _cell_matrices gained a
precursor-source argument; perturbations and literature gained functions),
on reflecting and zero_flux faces, one and two groups. The arrays are
written with np.savez; the test compares them bit for bit. No msrnoise
code is reproduced here.
"""
from __future__ import annotations

import sys

import numpy as np

from msrnoise import flowing, literature as lit, mesh, perturbations, shooting

U, TAU = 30., 5.
MED1 = dict(D=1.3, v=2.0e5, sigma_a=1.0e-2, nu_sigma_f=1.25e-2, u=U)
PRE1 = [{'beta': 0.0065, 'lambda': 0.08}]
MED2 = dict(D=[1.4, 0.9], v=[1.5e7, 3.0e5], sigma_a=[2.0e-3, 1.2e-2],
            nu_sigma_f=[1.5e-3, 1.9e-2], u=U, scatter=[[0., 0.], [1.1e-2, 0.]],
            chi_prompt=[0.97, 0.03])
PRE2 = [{'beta': [3.0e-3, 2.5e-3], 'lambda': 0.05, 'chi': [0.9, 0.1]},
        {'beta': [1.0e-3, 1.5e-3], 'lambda': 0.6, 'chi': [1.0, 0.0]}]
L = 60.
FACES = {'refl': {}, 'zf': dict(left='zero_flux', right='zero_flux'),
         'mixed': dict(left='zero_flux', right='reflecting')}


def _arr(x):
    if isinstance(x, (list, tuple)):
        return np.array([np.asarray(v) for v in x])
    return np.asarray(x)


def main(path: str) -> None:
    out = {}
    m = mesh.slab_1d(L, 24)
    for fname, kw in FACES.items():
        for g, (med, pre) in (('1', (MED1, PRE1)), ('2', (MED2, PRE2))):
            key = f'{g}_{fname}'
            q = 1. if g == '1' else [1., .5]
            for tau in (TAU, None):
                tk = f'{key}_{"loop" if tau else "open"}'
                st = flowing.static_reference_cell_averages(med, pre, L, tau, .9, m, **kw)
                out[f'static_{tk}_phi0'] = _arr(st['phi0'])
                out[f'static_{tk}_C0'] = _arr(st['C0'])
                out[f'static_{tk}_sa'] = np.asarray(st['sigma_a'])
                out[f'static_{tk}_coef'] = np.asarray(st['coefficient'])
                for w in (.2, 7.):
                    out[f'harm_{tk}_{w:g}'] = _arr(flowing.harmonic_reference_cell_averages(
                        med, pre, m, w, tau, .9, 1.0, sigma_a=st['sigma_a'],
                        root_bracket=st['root_bracket'], **kw))
            for w in (0., 3.):
                ss = flowing.steady_source_cell_averages(med, pre, L, TAU, .9, m, source_n=q,
                                                         omega=w, **kw)
                out[f'src_{key}_{w:g}_phi'], out[f'src_{key}_{w:g}_C'] = _arr(ss[0]), _arr(ss[1])
                G = 1 if g == '1' else 2
                cell = np.vstack([np.linspace(.2, 1.4, 24)*(h+1) for h in range(G)])
                ss = flowing.steady_source_cell_averages(med, pre, L, TAU, .9, m,
                                                         source_n=cell if G == 2 else cell[0],
                                                         omega=w, **kw)
                out[f'srccell_{key}_{w:g}_phi'] = _arr(ss[0])
                out[f'srccell_{key}_{w:g}_C'] = _arr(ss[1])
                ss = flowing.steady_source_cell_averages(med, pre, L, TAU, .9, m, source_n=q,
                                                         omega=w, source_sin={0: (.3, .1)}, **kw)
                out[f'srcsin_{key}_{w:g}_phi'] = _arr(ss[0])
            phi, C = flowing.solve_coupled(m, med, pre, 2., TAU, .9, source_n=q,
                                           source_c=[np.linspace(0., 1., 24)]*len(pre), **kw)
            out[f'fv_{key}_phi'], out[f'fv_{key}_C'] = _arr(phi), _arr(C)
            out[f'block_{key}'] = flowing.coupled_block(m, med, pre, .5, TAU, .9, **kw).toarray()
            crit = flowing.critical_sigma_a(med, pre, L, TAU, .9, **kw)
            out[f'crit_{key}'] = np.asarray(crit[1] if isinstance(crit, tuple) else crit)
            if g == '1':
                out[f'critnsf_{key}'] = np.asarray(flowing.critical_nu_sigma_f(
                    med, pre, L, TAU, .9, **kw))
                out[f'shoot_{key}'] = _arr(shooting.harmonic_source_cell_averages(
                    med, pre, L, m, 3., TAU, .9, 1., **kw))
        r = flowing.point_source_response(MED1, PRE1, L, TAU, .9, [5., 20., 40.], 20., 2.,
                                          group=0, **kw)
        out[f'point_n_{fname}_phi'], out[f'point_n_{fname}_C'] = _arr(r['phi']), _arr(r['C'])
        r = flowing.point_source_response(MED1, PRE1, L, TAU, .9, [5., 20., 40.], 20., 2.,
                                          family=0, **kw)
        out[f'point_c_{fname}_phi'], out[f'point_c_{fname}_C'] = _arr(r['phi']), _arr(r['C'])
        for form in ('grad2', 'D'):
            r = flowing.green_function(MED2, PRE2, L, TAU, .9, [7., 30.], 30., 1., form=form,
                                       group=1, **kw)
            out[f'green2_{fname}_{form}'] = _arr(r['phi'])
            r = flowing.fv_green_function(m, MED1, PRE1, 1., TAU, .9, 12, form=form, group=0,
                                          **kw)
            out[f'fvgreen_{fname}_{form}'] = _arr(r['phi'])
    phi0 = np.linspace(1., 2., 24)
    shape = perturbations.advected_wave_shape(m, .1, U, .1*U)
    out['pert_abs'] = perturbations.absorption_source(phi0, shape, 1e-3)
    bn, bc = perturbations.fission_forcing(phi0, shape, 2e-3, PRE1)
    out['pert_fis_n'], out['pert_fis_c'] = bn, bc
    bn, bc = perturbations.fission_forcing(np.vstack([phi0, .5*phi0]), shape, [1e-3, 2e-3], PRE2,
                                           group=None, chi_prompt=MED2['chi_prompt'])
    out['pert_fis2_n'], out['pert_fis2_c'] = bn, bc
    out['pert_temp'] = perturbations.temperature_density_source(phi0, shape, 2., 1e-4)
    kw = dict(H=300., D=0.33, sigma_a=0.01, beta=0.0065, lam=0.1)
    nsf2 = lit.b2_critical_nu_sigma_f(L=400., **kw)
    out['lit_b2_nsf'] = np.asarray(nsf2)
    out['lit_b1'] = lit.b1_green(np.linspace(-150., 150., 7), 0., 1., nu_sigma_f=0.0100363,
                                 v=1e5, form='grad2', **kw)
    out['lit_b2'] = lit.b2_green(np.linspace(-150., 150., 7), 0., 1., L=400., nu_sigma_f=nsf2,
                                 v=1e5, form='D', **kw)
    out['lit_b4'] = np.asarray(lit.msr_critical_nu_sigma_f(H=300., u=50., loop_time_s=8.,
                                                           D=0.33, sigma_a=0.01, beta=0.0065,
                                                           lam=0.1))
    out['lit_tc'] = np.array([lit.tc_check(1.02, 1.0, 0.001, scale='linear')['deviation'],
                              lit.tc_allowance(3.0, 0.01, scale='log')])
    np.savez(path, **out)


if __name__ == '__main__':
    main(sys.argv[1])
