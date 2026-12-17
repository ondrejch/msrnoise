"""Generate tests/fixtures/ms_2g_references.json: the independent
extended-precision truths of the TASK-20261003-01 P4b tests
(tests/test_ms_steady.py), written by the P4b test author.

Nothing here imports msrnoise or numpy. Needs mpmath (not a dependency of
the test environment; the suite only reads the JSON). Regenerate with

    python3 tests/fixtures/make_ms_2g_references.py \
        tests/fixtures/ms_2g_references.json

(about 15 minutes, one core; the output is deterministic for a given
mpmath version: the test MSRNOISE_P4B_FULL=1 regenerates it when mpmath is
importable and compares).

Contents (methods in tests/exact_ms_2g.py; S021 = Jonsson & Pazsit, ANE
38:1238 (2011), Table 1 p. 1240):
* finite u (S021 loop L = 400 cm, return fraction 1, zero-flux faces) at
  u in U_FINITE: the fundamental's critical nu_sigma_f F (f = 1), its
  state at unit fission production at the 31 points k H/30 (phi1, J1,
  phi2, J2, C) and its exact cell averages on 60 uniform cells (phi1,
  phi2, C), positivity, the null-vector residual;
* u = infinity: the critical F of S021 Eqs. (12)-(18) (re-derived), the
  same state outputs, and the card's derived Eq. (19) at that root;
* the det roots in the common sigma_a factor f in [0.25, 4] at F = the
  double nearest the finite-u critical F, u in U_ROOTS, with the lobes of
  the two largest roots' states (B4);
* point sources (B6): the response to a unit point source density in each
  group at x0 = H/2, omega in OMEGAS, u in U_POINT, at the exact critical
  F (phi1, phi2, C at the 31 points);
* B2: the shipped 2-G medium (configs/materials/msr_2g_flowing.yaml, the
  values restated below) on 100 cm, reflecting and zero-flux faces, open
  inlet and loop 8 s (r = 1), and the S021 thorium medium on H = 100 cm
  (zero flux, u = 50, its loop), each at the given nu_sigma_f: the
  largest det root in f (60-digit decimal transfer matrix of
  tests/exact_flowing.py, the TASK-20261004-01 test author's code) and the
  state at unit production at 101 points k L/100 (phi1, phi2, C);
  thorium also from the mpmath model (cross-check).
"""
from __future__ import annotations

import decimal
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import exact_flowing as EF          # noqa: E402  (stdlib only)
import exact_ms_2g as E             # noqa: E402

mp = E.mp

U_B3 = (0.1, 1.0, 50.0)
U_LADDER = (1e5, 2e5, 4e5, 1e6, 2e6, 4e6, 1e7, 2e7)
U_FINITE = U_B3+U_LADDER
U_ROOTS = (0.1, 1.0, 50.0, 1e7)
U_POINT = (1.0, 50.0, 1e7)
OMEGAS = (1e-3, 1.0, 1e2, 1e4)
N_CELLS, N_POINTS = 60, 31
ROOT_GRID = 750
COMPS = ('phi1', 'J1', 'phi2', 'J2', 'C')

# configs/materials/msr_2g_flowing.yaml (TASK-20261004-01), restated
SHIPPED = dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[2.0e-3, 1.73e-2],
               nu_sigma_f=[1.0e-3, 2.02e-2], u=20.0, scatter=[[0.0, 0.0], [8.3e-3, 0.0]],
               chi_prompt=[1.0, 0.0])
SHIPPED_PRE = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]
B2_L = 100.0
B2_SHIPPED = [(bc, tau) for bc in ('reflecting', 'zero_flux') for tau in (None, 8.0)]


def ukey(u: float) -> str:
    return repr(float(u))


def _state_record(st, name: str, cells_idx=(0, 2, 4)) -> dict:
    H = E.doubles(name)['H']
    xs = E.points(name, N_POINTS)
    pts = [st.at(x) for x in xs]
    edges = [k*H/N_CELLS for k in range(N_CELLS+1)]
    cl = [st.cell(a, b) for a, b in zip(edges[:-1], edges[1:])]
    return dict(x=xs,
                points={c: [float(y[i]) for y in pts] for i, c in enumerate(COMPS)},
                cells={c: [float(v[k]) for v in cl]
                       for c, k in zip(('phi1', 'phi2', 'C'), cells_idx)},
                production=float(mp.re(st.production())))


def finite_record(name: str, u: float) -> dict:
    p = E.params(name, u)
    cr = E.critical_F(p)
    st = E.Steady(p, cr['F'])
    with mp.workdps(E.DPS):
        res = E.check_modes(p, cr['F'], 1, 0)
    rec = dict(F=mp.nstr(cr['F'], 40), F_double=float(cr['F']),
               mode_residual=float(res), null_residual=float(st.residual),
               positive=st.positive(1200),
               imag=float(max(st.imag_at(x) for x in E.points(name, N_POINTS))))
    rec.update(_state_record(st, name))
    return rec, cr['F']


def uinf_record(name: str) -> dict:
    p = E.params(name, None)
    F = E.uinf_critical_F(p)
    st = E.UinfSteady(p, F)
    with mp.workdps(E.DPS+20):
        e19 = E.eq19_derived(p, F)
        e19_off = E.eq19_derived(p, F*(1+mp.mpf('1e-6')))
    rec = dict(F=mp.nstr(F, 40), F_double=float(F),
               eq19_derived_rel=float(abs(e19/e19_off)))
    rec.update(_state_record(st, name, cells_idx=(0, 1, 2)))
    return rec


def roots_record(name: str, u: float, F) -> dict:
    p = E.params(name, u)
    Fd = float(F)
    roots = E.roots_in_f(p, mp.mpf(Fd), 0.25, 4.0, n_grid=ROOT_GRID)
    out = dict(F_double=Fd, roots=[mp.nstr(r, 30) for r in roots], top=[])
    for r in roots[:2]:
        st = E.Steady(p, mp.mpf(Fd), r)
        lob = st.lobes(1200)
        out['top'].append(dict(f=mp.nstr(r, 30), positive=st.positive(1200),
                               null_residual=float(st.residual),
                               min_rel=[float(lob[g]['min_rel']) for g in range(2)],
                               slope0=[float(lob[g]['slope0']) for g in range(2)],
                               slopeH=[float(lob[g]['slopeH']) for g in range(2)]))
    return out


def point_record(name: str, u: float, F) -> dict:
    p = E.params(name, u)
    H = E.doubles(name)['H']
    xs = E.points(name, N_POINTS)
    out = {}
    for w in OMEGAS:
        out[ukey(w)] = {}
        for g in range(2):
            ys = E.point_source(p, F, 1, w, H/2, g, xs)
            out[ukey(w)][str(g)] = {
                c: [[float(mp.re(y[i])), float(mp.im(y[i]))] for y in ys]
                for c, i in (('phi1', 0), ('phi2', 2), ('C', 4))}
    return out


# ------------------------------------------------------------------ B2 (decimal)

def _dec_points(fund: dict, xs) -> list:
    """(phi1, J1, phi2, J2, C) of a one-region exact_flowing fundamental at xs."""
    (x0, x1, med), = fund['regions']
    with decimal.localcontext() as ctx:
        ctx.prec = fund['prec']
        d = EF.medium_data(med, fund['pre'])
        A = EF._steady_matrix(d, fund['f'])
        out = []
        for x in xs:
            T = EF._expm(A, EF._dec(Fraction(float(x))))
            out.append([float(v) for v in EF._matvec(T, fund['y0'])])
        return out


def b2_shipped() -> dict:
    out = {}
    xs = [k*B2_L/100 for k in range(101)]
    for bc, tau in B2_SHIPPED:
        regs = [(0., B2_L, SHIPPED)]
        f_top = EF.slab_critical_scale(regs, SHIPPED_PRE, tau, 1.0, 4.0, prec=60,
                                       rel=1e-3, downward=True, bc=(bc, bc))
        fund = EF.slab_fundamental(regs, SHIPPED_PRE, tau, 1.0, float(f_top), prec=60,
                                   bc=(bc, bc), rel=1e-6)
        pts = _dec_points(fund, xs)
        out[f'{bc}-{tau}'] = dict(f=str(fund['f']), f_double=float(fund['f']),
                                  positive=bool(fund['positive']), x=xs,
                                  phi1=[y[0] for y in pts], phi2=[y[2] for y in pts],
                                  C=[y[4] for y in pts])
    return out


def b2_thorium(F50) -> dict:
    """S021 thorium on H = 100 cm, zero flux, u = 50 (loop 8 s), nu_sigma_f =
    the double nearest the H = 300 cm critical F at u = 50."""
    Fd = float(F50)
    p = E.params('thorium', 50.0, H=B2_L)
    roots = E.roots_in_f(p, mp.mpf(Fd), 0.25, 4.0, n_grid=300)
    st = E.Steady(p, mp.mpf(Fd), roots[0])
    xs = [k*B2_L/100 for k in range(101)]
    pts = [st.at(x) for x in xs]
    # cross-check: the decimal transfer matrix of tests/exact_flowing.py
    t = E.doubles('thorium')
    med = dict(D=[t['D1'], t['D2']], v=[t['v1'], t['v2']], sigma_a=[t['sa1'], t['sa2']],
               nu_sigma_f=[0., Fd], u=50.0, scatter=[[0., 0.], [t['SR'], 0.]],
               chi_prompt=[1., 0.])
    pre = [{'beta': [t['beta'], t['beta']], 'chi': [1., 0.], 'lambda': t['lam']}]
    fund = EF.slab_fundamental([(0., B2_L, med)], pre, t['L']/50.0, 1.0, float(roots[0]),
                               prec=60, bc=('zero_flux', 'zero_flux'), rel=1e-6)
    dec = _dec_points(fund, xs)
    dev = max(abs(a[i]-float(b[i]))/max(abs(float(q[i])) for q in pts)
              for a, b in zip(dec, pts) for i in (0, 2, 4))
    return dict(nsf=Fd, f=mp.nstr(roots[0], 30), f_double=float(roots[0]),
                f_decimal=str(fund['f']), positive=st.positive(1200),
                decimal_state_dev=dev, x=xs,
                phi1=[float(y[0]) for y in pts], phi2=[float(y[2]) for y in pts],
                C=[float(y[4]) for y in pts])


def main(path: str) -> None:
    t0 = time.time()
    out = dict(meta=dict(generator='tests/fixtures/make_ms_2g_references.py',
                         mpmath=mp.__version__, hi_dps=E.HI_DPS, dps=E.DPS,
                         n_cells=N_CELLS, n_points=N_POINTS, root_grid=ROOT_GRID,
                         omegas=list(OMEGAS), u_finite=list(U_FINITE),
                         u_roots=list(U_ROOTS), u_point=list(U_POINT),
                         table=E.S021),
               systems={})
    for name in E.SYSTEMS:
        rec = dict(finite={}, roots={}, point={})
        Fs = {}
        for u in U_FINITE:
            r, Fs[u] = finite_record(name, u)
            rec['finite'][ukey(u)] = r
            print(name, 'finite', u, r['F'][:22], round(time.time()-t0), flush=True)
        rec['uinf'] = uinf_record(name)
        print(name, 'uinf', rec['uinf']['F'][:22], flush=True)
        for u in U_ROOTS:
            rec['roots'][ukey(u)] = roots_record(name, u, Fs[u])
            print(name, 'roots', u, rec['roots'][ukey(u)]['roots'][:3], round(time.time()-t0),
                  flush=True)
        for u in U_POINT:
            rec['point'][ukey(u)] = point_record(name, u, Fs[u])
        print(name, 'point sources', round(time.time()-t0), flush=True)
        if name == 'thorium':
            out['b2_thorium'] = b2_thorium(Fs[50.0])
        out['systems'][name] = rec
    out['b2_shipped'] = b2_shipped()
    print('seconds', round(time.time()-t0), flush=True)
    with open(path, 'w') as fh:
        json.dump(out, fh, separators=(',', ':'))
        fh.write('\n')


if __name__ == '__main__':
    main(sys.argv[1])
