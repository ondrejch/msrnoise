"""Generate tests/fixtures/uinf_references.json: the independent
extended-precision u = infinity truths of the tests in
tests/test_uinf.py, written independently of msrnoise.

Nothing here imports msrnoise or numpy. Needs mpmath (not a dependency of
the test environment; the suite only reads the JSON). Regenerate with

    python3 tests/fixtures/make_uinf_references.py \
        tests/fixtures/uinf_references.json

(about 2 minutes, one core; deterministic for a given mpmath version: the
test MSRNOISE_UINF_FULL=1 regenerates it with a python that has mpmath and
compares).

Contents (methods in tests/exact_uinf.py):
* s021 (Jonsson & Pazsit, ANE 38:1238 (2011), Table 1 p. 1240, the
  transcription tests/exact_ms_2g.py; loop 400 cm, return fraction 1,
  zero-flux faces; base nu_sigma_f (0, BASE[name])): the first two det
  roots in the nu_sigma_f factor on [0.25, 4] with their lobes; the
  fundamental's critical F, its state at unit production at the 31 points
  k H/30 (phi, J per group), 60 cell averages, C0; point sources (unit
  density, each group, x0 = H/2, omega in PS_OMEGAS) at nu_sigma_f = the
  double of F: phi, J, C at the 31 points; the propagating Sigma_a2
  forcing [0, 1] (k = omega/u_p in double, u_p = H/2 per s) at PROP_OMEGAS
  and one nu_sigma_f forcing [0, 1e-4] at 1 rad/s: phi at the 31 points,
  the 60 cells, C; the open inlet (loop None): its critical factor and the
  group-1 point source at 1 rad/s; the cross-check against the
  u = infinity closed form of the multiple-shooting tests (ms_2g_references.json, uinf/F).
* lecture (B2, one group; H = 300, L = 400, D = 0.33, Sigma_a = 0.01,
  beta = 0.0065, lambda = 0.1, v = 100/(beta nu_sigma_f)): critical F
  (closed and open), against the 40-digit root of the literature closed forms.
* r2: a two-group medium with fission in both groups, upscatter,
  chi_prompt != every family's chi, two families of different beta per
  group and lambda, D != 1, faces zero_flux | reflecting (120 cm, loop
  80 cm): roots, state (25 points, 24 cells, C0), point sources (both
  groups, x0 = 37.5, omega 0.5 and 50), the mixed propagating forcing;
  the open inlet's critical factor and a point source.
* e2: a reflecting 2-G slab whose second flat (energy) mode is critical
  at the factor 12 with a fast flux of one sign and a thermal flux of the
  other: its roots and lobes.
* self-checks: ODE and current residuals by numerical differentiation,
  closures by quadrature, and the 200-digit recomputation.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import exact_ms_2g as E             # noqa: E402  (the S021 table; stdlib part)
import exact_uinf as X             # noqa: E402

mp = X.mp

BASE = {'thorium': 0.01, 'bwr': 0.1, 'fast': 1.0}
LOOP = 400.0
PS_OMEGAS = (1e-3, 1e-2, 1.0, 1e2, 1e3, 1e4)
PROP_OMEGAS = (0.1, 1.0, 7.0, 10.0, 20.0, 50.0)
N_POINTS, N_CELLS = 31, 60

LECTURE = dict(H=300.0, L=400.0, D=0.33, sigma_a=0.01, beta=0.0065, lam=0.1, base=0.01)

R2 = dict(D=[1.4, 0.6], v=[1.5e7, 3.0e5], sigma_a=[0.004, 0.02], nu_sigma_f=[0.003, 0.03],
          scatter=[[0.0, 0.0015], [0.012, 0.0]], chi_prompt=[0.75, 0.25],
          families=[dict(beta=[0.002, 0.003], chi=[0.5, 0.5], lam=0.08),
                    dict(beta=[0.004, 0.001], chi=[0.25, 0.75], lam=1.5)])
R2_L, R2_LOOP, R2_FACES = 120.0, 80.0, ('zero_flux', 'reflecting')
R2_X0, R2_OMEGAS = 37.5, (0.5, 50.0)
R2_FORCING = dict(omega=2.0, k=0.02, sigma_a=[1e-3, 2e-3], nu_sigma_f=[1e-4, 5e-4])

E2 = dict(D=[1.5, 0.5], v=[1e7, 2e5], sigma_a=[0.01, 0.05], nu_sigma_f=[0.02, 0.05],
          scatter=[[0.0, 0.0], [0.02, 0.0]], chi_prompt=[1.0, 0.0],
          families=[dict(beta=[0.0, 0.3], chi=[0.0, 1.0], lam=0.1)])
E2_L, E2_LOOP = 50.0, 50.0


def s(x, n=40) -> str:
    return mp.nstr(x, n, min_fixed=-mp.inf, max_fixed=mp.inf)


def f(x) -> float:
    return float(mp.re(x))


def c(x) -> list:
    return [float(mp.re(x)), float(mp.im(x))]


def s021_slab(name: str, nsf: float, loop=LOOP) -> X.Slab:
    t = E.doubles(name)
    return X.Slab(D=[t['D1'], t['D2']], v=[t['v1'], t['v2']], sigma_a=[t['sa1'], t['sa2']],
                  nu_sigma_f=[0.0, nsf], scatter=[[0., 0.], [t['SR'], 0.]],
                  chi_prompt=[1., 0.],
                  families=[dict(beta=[t['beta'], t['beta']], chi=[1., 0.], lam=t['lam'])],
                  L=t['H'], loop=loop, left='zero_flux', right='zero_flux')


def lecture_slab(loop) -> X.Slab:
    p = LECTURE
    return X.Slab(D=[p['D']], v=[1.0], sigma_a=[p['sigma_a']], nu_sigma_f=[p['base']],
                  scatter=[[0.0]], chi_prompt=[1.0],
                  families=[dict(beta=[p['beta']], chi=[1.0], lam=p['lam'])],
                  L=p['H'], loop=loop, left='zero_flux', right='zero_flux')


def r2_slab(loop=R2_LOOP, nsf=None) -> X.Slab:
    kw = dict(R2)
    if nsf is not None:
        kw['nu_sigma_f'] = nsf
    return X.Slab(**kw, L=R2_L, loop=loop, left=R2_FACES[0], right=R2_FACES[1])


def e2_slab() -> X.Slab:
    return X.Slab(**E2, L=E2_L, loop=E2_LOOP, left='reflecting', right='reflecting')


def state_record(st: X.Steady, xs, n_cells) -> dict:
    L = st.slab.L
    G = st.slab.G
    pts = [st.at(x) for x in xs]
    edges = [L*k/n_cells for k in range(n_cells+1)]
    cells = [st.cell(edges[i], edges[i+1]) for i in range(n_cells)]
    return dict(phi=[[f(p[0][g]) for p in pts] for g in range(G)],
                J=[[f(p[1][g]) for p in pts] for g in range(G)],
                cells=[[f(cl[g]) for cl in cells] for g in range(G)],
                C0=[f(v) for v in st.C()],
                production=f(st.production()))


def roots_record(slab: X.Slab, roots: list, base) -> list:
    out = []
    for r in roots:
        st = slab.state(r)
        lob = st.lobes(1200)
        out.append(dict(factor=s(r), factor_double=f(r), nu_sigma_f=s(r*base) if base else None,
                        lobes=[[f(a), f(b)] for a, b in lob],
                        positive=all(a > 0 for a, _ in lob)))
    return out


def ps_record(ps: X.PointSource, xs) -> dict:
    G = ps.slab.G
    vals = [ps.at(x) for x in xs]
    return dict(phi=[[c(v[0][g]) for v in vals] for g in range(G)],
                J=[[c(v[1][g]) for v in vals] for g in range(G)],
                C=[c(v) for v in ps.C()])


def prop_record(pr: X.Propagating, xs, n_cells) -> dict:
    G = pr.slab.G
    L = pr.slab.L
    vals = [pr.at(x) for x in xs]
    edges = [L*k/n_cells for k in range(n_cells+1)]
    cells = [pr.cell(edges[i], edges[i+1]) for i in range(n_cells)]
    return dict(phi=[[c(v[0][g]) for v in vals] for g in range(G)],
                cells=[[c(cl[g]) for cl in cells] for g in range(G)],
                C=[c(v) for v in pr.C()])


def checks(slab: X.Slab, st: X.Steady, ps: X.PointSource, pr: X.Propagating,
           xs) -> dict:
    """Self-checks of the formulas (independent numerical differentiation
    and quadrature)."""
    G = slab.G
    out = {}
    Q0 = [sum(fam['chi'][g]*fam['lam']*cc for fam, cc in zip(slab.fams, st.C()))
          for g in range(G)]
    out['steady_ode'] = f(X.ode_residual(slab, st.o, st.at, xs, Q0))
    out['steady_current'] = f(X.current_residual(slab, st.at, xs))
    Qd = [sum(fam['chi'][g]*fam['lam']*cc for fam, cc in zip(slab.fams, ps.C()))
          for g in range(G)]
    pts = [x for x in xs if abs(mp.mpf(x)-ps.x0) > 1]
    out['point_ode'] = f(X.ode_residual(slab, ps.o, ps.at, pts, Qd))
    out['point_current'] = f(X.current_residual(slab, ps.at, pts))
    # the jump [J_group] = -1 and continuity of phi
    eps = mp.mpf('1e-40')
    lo, hi = ps.at(ps.x0-eps), ps.at(ps.x0+eps)
    out['point_jump'] = [c(hi[1][g]-lo[1][g]) for g in range(G)]
    out['point_phi_continuity'] = f(max(abs(hi[0][g]-lo[0][g]) for g in range(G)))
    # closures by quadrature
    L = slab.L
    s_ = ps.o['s']
    worst = mp.mpf(0)
    for i, fam in enumerate(slab.fams):
        with mp.workdps(60):
            integ = [mp.quad(lambda t, g=g: ps.at(t)[0][g], [0, ps.x0, L])
                     for g in range(G)]
        lhs = (fam['lam']+s_)*slab.T*ps.C()[i]
        rhs = sum(fam['beta'][h]*ps.o['F'][h]*integ[h] for h in range(G))
        worst = max(worst, abs(lhs-rhs)/abs(lhs))
    out['point_closure_quad'] = f(worst)
    # the propagating ODE with its forcing
    Qp = [sum(fam['chi'][g]*fam['lam']*cc for fam, cc in zip(slab.fams, pr.C()))
          for g in range(G)]

    def src(x):
        ph0 = st.at(x)[0]
        e = mp.exp(-mp.mpc(0, 1)*pr.k*x)
        return [sum(pr.Bf[g, h]*ph0[h] for h in range(G))*e for g in range(G)]
    out['prop_ode'] = f(X.ode_residual(slab, pr.o, pr.at, xs, Qp, source=src))
    out['prop_current'] = f(X.current_residual(slab, pr.at, xs))
    return out


def main(path: str) -> None:
    t0 = time.time()
    mp.mp.dps = X.DPS
    out = dict(meta=dict(generator='tests/fixtures/make_uinf_references.py',
                         truths='tests/exact_uinf.py', mpmath=mp.__version__,
                         dps=X.DPS, scan_dps=X.SCAN_DPS, base=BASE, loop=LOOP,
                         ps_omegas=list(PS_OMEGAS), prop_omegas=list(PROP_OMEGAS),
                         n_points=N_POINTS, n_cells=N_CELLS))
    ms2g_ref = json.loads((HERE/'ms_2g_references.json').read_text())
    systems = {}
    for name in E.SYSTEMS:
        t1 = time.time()
        base = BASE[name]
        H = E.doubles(name)['H']
        up = H/2
        xs = E.points(name, N_POINTS)
        sl = s021_slab(name, base)
        roots = sl.roots('0.25', '4', 2800, 2)
        rec = dict(roots=roots_record(sl, roots, mp.mpf(base)))
        F = roots[0]*base
        rec['F'] = s(F)
        rec['F_double'] = float(F)
        rec['closed_form_F_rel'] = f(abs(F-mp.mpf(ms2g_ref['systems'][name]['uinf']['F']))/F)
        st = sl.state(roots[0])
        rec['static'] = state_record(st, xs, N_CELLS)
        rec['static']['x'] = xs
        # point sources at nu_sigma_f = the double of F
        slc = s021_slab(name, float(F))
        ps = {}
        for g in (0, 1):
            for w in PS_OMEGAS:
                ps[f'{g}/{w!r}'] = ps_record(X.PointSource(slc, 1, w, H/2, g), xs)
        rec['point'] = ps
        prop = {}
        for w in PROP_OMEGAS:
            k = w/up
            pr = X.Propagating(st, w, k, [0.0, 1.0], [0.0, 0.0])
            prop[repr(w)] = dict(k=k, **prop_record(pr, xs, N_CELLS))
        rec['propagating'] = prop
        k = 1.0/up
        pr = X.Propagating(st, 1.0, k, [0.0, 0.0], [0.0, 1e-4])
        rec['propagating_nsf'] = dict(omega=1.0, k=k, **prop_record(pr, xs, N_CELLS))
        # the open inlet
        slo = s021_slab(name, base, loop=None)
        ro = slo.roots('0.25', '4', 2800, 1)
        Fo = ro[0]*base
        rec['open'] = dict(factor=s(ro[0]), F=s(Fo), F_double=float(Fo),
                           lobes=[[f(a), f(b)] for a, b in slo.state(ro[0]).lobes(600)])
        slo1 = s021_slab(name, float(Fo), loop=None)
        rec['open']['point_1/1.0'] = ps_record(X.PointSource(slo1, 1, 1.0, H/2, 1), xs)
        if name == 'thorium':
            ps_chk = X.PointSource(slc, 1, 1.0, H/2, 0)
            pr_chk = X.Propagating(st, 7.0, 7.0/up, [0.0, 1.0], [0.0, 0.0])
            rec['checks'] = checks(sl, st, ps_chk, pr_chk, [37.5, 150.3, 260.0])
            # 200 digits
            a1 = st.at(150.3)[0][1]
            v1 = X.PointSource(slc, 1, 1e-3, H/2, 0).at(50.0)[0][1]
            q1 = pr_chk.at(100.0)[0][1]
            with mp.workdps(200):
                sl2 = s021_slab(name, base)
                r2 = sl2.roots(roots[0]*(1-mp.mpf('1e-6')), roots[0]*(1+mp.mpf('1e-6')), 4, 1)
                st2 = sl2.state(r2[0])
                d_root = abs(r2[0]-roots[0])/roots[0]
                a2 = st2.at(150.3)[0][1]
                v2 = X.PointSource(s021_slab(name, float(F)), 1, 1e-3, H/2, 0).at(50.0)[0][1]
                q2 = X.Propagating(st2, 7.0, 7.0/up, [0.0, 1.0], [0.0, 0.0]).at(100.0)[0][1]
                rec['dps200'] = dict(root=f(d_root), static=f(abs(a1-a2)/abs(a2)),
                                     point=f(abs(v1-v2)/abs(v2)), prop=f(abs(q1-q2)/abs(q2)))
        systems[name] = rec
        print(name, f'{time.time()-t1:.1f} s', flush=True)
    out['s021'] = systems

    # B2 lecture slab (one group)
    t1 = time.time()
    lec = {}
    sl = lecture_slab(LECTURE['L'])
    r = sl.roots('0.25', '4', 1400, 1)
    lec['F'] = s(r[0]*LECTURE['base'])
    lec['F_double'] = float(r[0]*LECTURE['base'])
    lecture_ref = json.loads((HERE/'literature_closed_form_references.json').read_text())
    lec['closed_form_root_rel'] = f(abs(r[0]*LECTURE['base']-mp.mpf(lecture_ref['b2_critical_nu_sigma_f_large']))
                      / (r[0]*LECTURE['base']))
    slo = lecture_slab(None)
    ro = slo.roots('0.25', '4', 1400, 1)
    lec['open_F'] = s(ro[0]*LECTURE['base'])
    a = mp.mpf(LECTURE['H'])
    exact_open = (mp.mpf(LECTURE['sigma_a'])+mp.mpf(LECTURE['D'])*(mp.pi/a)**2) \
        / (1-mp.mpf(LECTURE['beta']))
    lec['open_closed_form_rel'] = f(abs(ro[0]*LECTURE['base']-exact_open)/exact_open)
    out['lecture'] = lec
    print('lecture', f'{time.time()-t1:.1f} s', flush=True)

    # r2
    t1 = time.time()
    sl = r2_slab()
    roots = sl.roots('0.25', '4', 2800, 2)
    rec = dict(roots=roots_record(sl, roots, None))
    xs = [k*R2_L/24 for k in range(25)]
    st = sl.state(roots[0])
    rec['static'] = state_record(st, xs, 24)
    rec['static']['x'] = xs
    nsf_d = [float(roots[0]*mp.mpf(v)) for v in R2['nu_sigma_f']]
    rec['nsf_double'] = nsf_d
    slc = r2_slab(nsf=nsf_d)
    ps = {}
    for g in (0, 1):
        for w in R2_OMEGAS:
            ps[f'{g}/{w!r}'] = ps_record(X.PointSource(slc, 1, w, R2_X0, g), xs)
    rec['point'] = ps
    fo = R2_FORCING
    pr = X.Propagating(st, fo['omega'], fo['k'], fo['sigma_a'], fo['nu_sigma_f'])
    rec['propagating'] = prop_record(pr, xs, 24)
    ps_chk = X.PointSource(slc, 1, 50.0, R2_X0, 1)
    rec['checks'] = checks(sl, st, ps_chk, pr, [12.5, 61.0, 101.0])
    slo = r2_slab(loop=None)
    ro = slo.roots('0.25', '4', 2800, 1)
    rec['open'] = dict(factor=s(ro[0]), factor_double=f(ro[0]),
                       lobes=[[f(a), f(b)] for a, b in slo.state(ro[0]).lobes(600)])
    nsf_o = [float(ro[0]*mp.mpf(v)) for v in R2['nu_sigma_f']]
    rec['open']['nsf_double'] = nsf_o
    rec['open']['point_1/0.5'] = ps_record(
        X.PointSource(r2_slab(loop=None, nsf=nsf_o), 1, 0.5, R2_X0, 1), xs)
    out['r2'] = rec
    print('r2', f'{time.time()-t1:.1f} s', flush=True)

    # e2
    t1 = time.time()
    sl = e2_slab()
    roots = sl.roots('0.5', '20', 3000, 10)
    rec = dict(roots=roots_record(sl, roots, None))
    # isolation of the energy mode: det signs at 12 (1 -+ 1e-5)
    er = [r for r in roots if abs(r-12) < 1e-3][0]
    rec['energy_root'] = s(er)
    rec['energy_root_double'] = f(er)
    rec['energy_sign_change_1e-5'] = bool(
        sl.det(er*(1-mp.mpf('1e-5')))*sl.det(er*(1+mp.mpf('1e-5'))) < 0)
    out['e2'] = rec
    print('e2', f'{time.time()-t1:.1f} s', flush=True)
    out['meta']['seconds'] = round(time.time()-t0, 1)
    Path(path).write_text(json.dumps(out, indent=1, sort_keys=True)+'\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE/'uinf_references.json'))
