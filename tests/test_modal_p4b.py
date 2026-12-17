"""Gates G4b.1-G4b.6 of card TASK-20261012-03 P4b (the separable 3-D
cylinder by disk modes and the memo's 8 x 6 ex-core array, msrnoise.modal;
spec M5), at the settings fixed before evaluation (card execution record,
2026-10-20, "P4b gate settings, fixed before evaluation"), with the owner's
decisions:

* G4b.5 (pre-results, "Mirror OQ-19 (a)"): the void (c_r = 0) is gated at
  e <= 2e-2 per pair on {0.1, 0.3, 0.8} rad/s, the absorption-only void on
  all of Omega_P = {0.1, 0.3, 0.8, 3, 30} rad/s; the void at 3 and 30
  rad/s is reported (recorded, not asserted).
* G4b.1 part 2 (pre-results, "Rectangular, off the circle"): the
  off-axis image formula against its own rectangular Bessel series (m_max
  = 200, n_max = 1e6), 48 points >= 5 cm from the source and with |r -
  r0| >= 5 cm, e <= 1e-9.
* G4b.6 (post-results, "Record failed, state the limit"): the gate FAILS
  for the window sources. The box source converges; the window sources
  on [45, 55] cm do not converge by the 8192-pair cap at the z3 and z4
  patches (the window ends 0.83 cm from those patches). The tests here pin
  that state; none of them claims convergence of the window sources by
  the cap. None runs past 16353 pairs or claims non-convergence beyond
  them: the P4b review's probe (the 1-G loop configuration, n = 256,
  steps to 130975 pairs; not of record here) meets the strict rule from
  32726 pairs at every z3/z4 patch at 31.6 and 1000 rad/s.

References, derived here from the card and M5 and not read from the code
under test or from the implementer's drivers:

* disk modes: (m, n) pairs from scipy.special.jn_zeros per order, sorted
  by j here; N_mn from int_0^R J_m(j r/R)^2 r dr = (R^2/2) J_m'(j)^2
  (scipy jvp), checked by a 2-D quadrature of the Gram matrix; the zeros
  beyond the 1000-zero jn_zeros cap against scipy where it returns and
  against mpmath (tests/fixtures/make_modal_p4b_references.py, 40
  digits, run with the system python3 + mpmath 1.2.1, outside the venv;
  this module imports no mpmath);
* transverse weights int psi f dA and int psi psi_01 f dA by a 32 x 96
  polar rule on the channel section (no Graf theorem); the patch factors
  from -d_r psi = -N (j/R) J_m'(j) {cos, sin}(m theta) (jvp, not the
  J_{m+1} identity) integrated over the arc by antiderivatives; the
  Kummer factor S(d, t) from the harmonic measure of the arc, the Poisson
  kernel integrated in closed form by its arctan antiderivative (not the
  complex-angle formula of the code);
* the critical cylinder (M5): flowing.critical_nu_sigma_f on the 1-D
  problem with sigma_a + D (j01/R)^2, checked by flowing.critical_sigma_a;
  the axial system of every pair built here (sigma_a,g + D_g (j/R)^2);
* the FV kernel as the modal sum of forward solves of each pair's block
  (noise_field.system_block of the system built here), the Kummer local
  terms from the neutron forcing; the exact route as the plain pair sum of
  flowing.point_source_response at the box cell's centre, patch intervals
  by 48-node Gauss-Legendre; the element kernel by per-cell forward
  solves;
* disk forms: the image formula in real arithmetic (no complex conj); the
  centred Helmholtz form with unscaled scipy kv/iv; the Helmholtz
  Green's function off axis by Graf's addition theorem (free-space K_0
  plus the regular image part, a series in (r r0/R^2)^m), not the
  per-order radial Green's function of the code;
* G4b.2: this file's closed forms of both routes (the transverse route
  with this file's psi and 1-D Green's matrix sinh(k z<) sinh(k (H -
  z>))/(k sinh(k H)) after the 2 x 2 eigen-decomposition of D^-1 A, the
  axial route with the Graf form per sine mode), and the mpmath values of
  the fixture (four points, two omegas, 30 digits).

Metrics: e(x, ref) = max|x - ref| / max|ref| (abs-max denominators); per
detector over the sources at each omega (kernels), per (config, source,
detector, omega) where the card says so (G4b.4, G4b.6). Geometry: the toy R
= 75 cm, H = 100 cm (OQ-8); D != 1 (1-G D = 1.7, the 2-G medium as
shipped) where a missing D_g would be invisible at D = 1.

Default suite: G4b.1 (1), G4b.3 at their full settings; G4b.1 (2), G4b.2,
G4b.4 and G4b.5 on subsets (stated per test); G4b.6 by a qualitative
check at one patch to 2037 pairs (about 10 s); the pair loop and its
Kummer subtraction past the 8192-pair cap on an 8-cell slab (8250 pairs,
about 20 s; REV-8349c55-01, REV-16db15b-01); the construction tests that
kill the mutants. MSRNOISE_ST_P4B_FULL=1 runs the full settings of G4b.1
(2), G4b.2, G4b.4, G4b.5 and G4b.6, the 16353-pair G4b.6 pin of one
configuration (about 3 min; default tier until REV-923f47b-01) and the
fixture regeneration (hours on owl at six threads:
G4b.4's exact route is about 3 h serial, G4b.6 about 1 h per
configuration).

Mutants: the implementer's MB1-MB31 (descriptions only; replacements and
drivers written here, 44 variants) and this file's MC1-MC17 and MD1-MD12,
run against an export of bde59e7 (MD1-MD6: of 3162d4a, whose modal.py
differs only in comments; MD7-MD8: of bc72796, the same modal.py; MD9-MD12:
of 9404d36, the same modal.py as bc72796; kill matrix in the test author's
reports).
"""
from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import splu
from scipy.special import iv, ive, jn_zeros, jv, jvp, kv, kve

from msrnoise import flowing, modal, noise_field as nf, noise_sim as ns
from msrnoise.mesh import slab_1d

import test_modal_p4a as p4a
import test_noise_field_p1 as p1

FULL = os.environ.get('MSRNOISE_ST_P4B_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P4B_FULL=1')

R = 75.0                       # cylinder radius (cm), the toy geometry (OQ-8)
H = 100.0                      # height
BAND = (0.1, 1e3)
OMEGA_A3 = p1.OMEGA_A3         # 10^(-1 + k/4), k = 0..16
OMEGA_P = (0.1, 0.3, 0.8, 3.0, 30.0)
OMEGA_5 = (0.1, 1.0, 10.0, 100.0, 1000.0)
MATS = p1.MATS
C4 = tuple((m, loop) for m in MATS for loop in (8.0, None))
ZF = ('zero_flux', 'zero_flux')
J01 = float(jn_zeros(0, 1)[0])
LABELS = ('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE')
FIXTURE = Path(__file__).parent/'fixtures'/'modal_p4b_references.json'
_e = p1._e


def _tid(c):
    return '-'.join(str(t) for t in c)


def _gl(a, b, n):
    x, w = leggauss(n)
    return 0.5*(b-a)*x+0.5*(a+b), 0.5*(b-a)*w


# ===========================================================================
# A. disk basis, written here (not read from msrnoise.modal)
# ===========================================================================

@functools.lru_cache(maxsize=None)
def my_pairs(M):
    """The first M pairs (m, n) in ascending j_mn: every zero of every order
    below a cut from scipy.special.jn_zeros, sorted here; the cut grows
    until more than M pairs lie below it. Returns dict m, n, j (M,) and
    j_next (the next zero)."""
    c = math.sqrt(8.0*M)+10.0
    while True:
        ms, nn, js = [], [], []
        m = 0
        while m < c:
            z = jn_zeros(m, int(c/math.pi)+3)
            assert z[-1] > c
            z = z[z < c]
            ms += [m]*z.size
            nn += list(range(1, z.size+1))
            js += list(z)
            m += 1
        j = np.array(js)
        if j.size > M:
            o = np.argsort(j)
            return dict(m=np.array(ms)[o][:M], n=np.array(nn)[o][:M], j=j[o][:M],
                        j_next=float(j[o][M]))
        c *= 1.3


def my_norm(m, j):
    """N_mn with int_0^R J_m(j r/R)^2 r dr = (R^2/2) J_m'(j)^2 at a zero and
    int cos^2 = 2 pi (m = 0) or pi."""
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    ang = np.where(m == 0, 2.0*math.pi, math.pi)
    return 1.0/np.sqrt(ang*0.5*R*R*jvp(m, j)**2)


def my_psi(m, j, r, th_deg, kind='cos'):
    m = np.asarray(m)
    a = m*np.radians(np.asarray(th_deg, dtype=float))
    f = np.cos(a) if kind == 'cos' else np.sin(a)
    return my_norm(m, j)*jv(m, np.asarray(j, dtype=float)*np.asarray(r, dtype=float)/R)*f


def my_psi01(r):
    return my_psi(0, J01, r, 0.0)


def shape_spec(s):
    """(kind, r0, theta0, a) of a modal.DiskShape (its inputs)."""
    return (s.kind, float(s.r_cm), float(s.theta_deg),
            None if s.radius_cm is None else float(s.radius_cm))


def my_rule(r0, th0, a, nr=32, na=96):
    """Polar rule on the section of radius a about (r0, theta0 degrees):
    Gauss-Legendre in rho (weight rho), trapezoid in the angle (periodic,
    spectral). Returns (r, theta degrees, weights)."""
    rho, wr = _gl(0.0, a, nr)
    al = 2.0*math.pi*np.arange(na)/na
    P, A = np.meshgrid(rho, al, indexing='ij')
    W = (wr*rho)[:, None]*np.full(na, 2.0*math.pi/na)[None, :]
    t0 = math.radians(th0)
    x = r0*math.cos(t0)+(P*np.cos(A)).ravel()
    y = r0*math.sin(t0)+(P*np.sin(A)).ravel()
    return np.hypot(x, y), np.degrees(np.arctan2(y, x)), W.ravel()


def my_c(spec, m, j, cross):
    """(c_cos, c_sin) per pair: int psi_mn f dA (external) or int psi_mn
    psi_01 f dA (cross section); a point: psi(r0, theta0) (times
    psi_01(r0)), a channel: the polar rule."""
    kind, r0, t0, a = spec
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    if kind == 'point':
        g = float(my_psi01(r0)) if cross else 1.0
        cc = my_psi(m, j, r0, t0)*g
        cs = np.where(m == 0, 0.0, my_psi(m, j, r0, t0, 'sin')*g)
        return cc, cs
    r, t, w = my_rule(r0, t0, a)
    g = w*(my_psi01(r) if cross else 1.0)
    cc = np.array([np.sum(g*my_psi(mm, jj, r, t)) for mm, jj in zip(m, j)])
    cs = np.array([0.0 if mm == 0 else np.sum(g*my_psi(mm, jj, r, t, 'sin'))
                   for mm, jj in zip(m, j)])
    return cc, cs


@functools.lru_cache(maxsize=None)
def my_c_pairs(spec, M, cross):
    """my_c over the first M pairs (cached: the polar rule is costly)."""
    pr = my_pairs(M)
    return my_c(spec, pr['m'], pr['j'], cross)


def my_T(det, m, j):
    """(T_cos, T_sin) per pair: int_arc (-d_r psi)(R, theta) R d theta, with
    -d_r psi = -N (j/R) J_m'(j) {cos, sin}(m theta) and the arc integrals
    by antiderivatives (radians)."""
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    t1 = math.radians(det.theta_deg-0.5*det.width_deg)
    t2 = math.radians(det.theta_deg+0.5*det.width_deg)
    amp = -my_norm(m, j)*j*jvp(m, j)
    mm = np.where(m == 0, 1, m)
    ic = np.where(m == 0, t2-t1, (np.sin(m*t2)-np.sin(m*t1))/mm)
    is_ = np.where(m == 0, 0.0, (np.cos(m*t1)-np.cos(m*t2))/mm)
    return amp*ic, amp*is_


def my_hm(r, th_deg, t1_deg, t2_deg):
    """Harmonic measure of the arc [t1, t2] (degrees) of r = R at interior
    points: (1/2 pi) int_arc P d theta, P the Poisson kernel (R^2 -
    rho^2)/(R^2 - 2 R rho cos(theta - phi) + rho^2), by its antiderivative
    2 arctan((R + rho)/(R - rho) tan((theta - phi)/2)) on (-pi, pi)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    phi = np.radians(np.atleast_1d(np.asarray(th_deg, dtype=float)))
    k = (R+r)/(R-r)
    d1 = np.radians(t1_deg)-phi
    d1 = d1-2.0*math.pi*np.floor((d1+math.pi)/(2.0*math.pi))      # [-pi, pi)
    d2 = d1+math.radians(t2_deg-t1_deg)

    def F(d):
        return 2.0*np.arctan(k*np.tan(0.5*d))

    out = np.where(d2 < math.pi, F(np.minimum(d2, math.pi-1e-300))-F(d1),
                   (math.pi-F(d1))+(F(d2-2.0*math.pi)+math.pi))
    return out/(2.0*math.pi)


def my_S(det, spec, cross):
    """Kummer factor S(d, t) = int g(r') omega_arc(r') dA' (g = f psi_01 or
    f; a point: g(r0) omega_arc(r0))."""
    t1, t2 = det.theta_deg-0.5*det.width_deg, det.theta_deg+0.5*det.width_deg
    kind, r0, th0, a = spec
    if kind == 'point':
        g = float(my_psi01(r0)) if cross else 1.0
        return g*float(my_hm(r0, th0, t1, t2)[0])
    r, t, w = my_rule(r0, th0, a)
    g = w*(my_psi01(r) if cross else 1.0)
    return float(np.sum(g*my_hm(r, t, t1, t2)))


def is_cross(t):
    return isinstance(t, nf.RemovalTerm) or t.kind in ('absorption', 'fission')


# ===========================================================================
# B. the critical cylinder and its pair systems, written here
# ===========================================================================

@functools.lru_cache(maxsize=None)
def _crit(name, loop, D, r, faces):
    """flowing.critical_nu_sigma_f on the 1-D problem with sigma_a + D
    (j01/R)^2 (mesh-independent)."""
    med, pre = p4a.material(name, D)
    G, Dg, sa, nsf, _ = p4a.groups_of(med)
    med1 = dict(med, sigma_a=p4a._value(sa+Dg*(J01/R)**2))
    return flowing.critical_nu_sigma_f(med1, pre, H, loop, r, left=faces[0], right=faces[1])


@functools.lru_cache(maxsize=None)
def my_fundamental(name, loop, n, D=None, r=1.0, faces=ZF):
    """M5: nu_sigma_f scaled by flowing.critical_nu_sigma_f on the 1-D problem
    with sigma_a + D (j01/R)^2 (sigma_a held), then the fundamental axial
    system noise_sim.flowing_system with that sigma_a. Returns (system,
    3-D medium (physical sigma_a, scaled nu_sigma_f), scale s)."""
    med, pre = p4a.material(name, D)
    G, Dg, sa, nsf, _ = p4a.groups_of(med)
    sa1 = sa+Dg*(J01/R)**2
    med1 = dict(med, sigma_a=p4a._value(sa1))
    crit = _crit(name, loop, D, r, faces)
    if G == 1:
        nsf_c = np.array([float(crit)])
        s = float(crit)/float(nsf[0])
    else:
        s, nsf_c = float(crit[0]), np.asarray(crit[1], dtype=float)
    med1 = dict(med1, nu_sigma_f=p4a._value(nsf_c))
    fund = ns.flowing_system(slab_1d(H, n), med1, pre, loop, r, verified_band_rad_s=BAND,
                             sigma_a=p4a._value(sa1), left=faces[0], right=faces[1])
    return fund, dict(med, nu_sigma_f=p4a._value(nsf_c)), s


@functools.lru_cache(maxsize=None)
def disk_sys(name, loop, n, D=None, r=1.0, faces=ZF):
    med, pre = p4a.material(name, D)
    return modal.disk_system(R, slab_1d(H, n), med, pre, loop, r, verified_band_rad_s=BAND,
                             left=faces[0], right=faces[1], name=f'{name}-{loop}-{n}')


def my_pair_system(fund, med3d, j):
    """Axial problem of a pair with zero j: sigma_a,g + D_g (j/R)^2 (physical
    sigma_a), the scaled nu_sigma_f, phi0_z, loop, return fraction, faces."""
    G, Dg, sa, _, _ = p4a.groups_of(med3d)
    med = dict(fund.medium, sigma_a=p4a._value(sa+Dg*(float(j)/R)**2))
    return ns.NoiseSystem('flowing', fund.mesh, med, list(fund.precursors), fund.phi0,
                          fund.verified_band_rad_s, fund.loop_time_s, fund.return_fraction,
                          faces=fund.faces)


def my_row(fund, med3d, d):
    """w_g D_g times each cell's overlap with [z_lo, z_hi]: the patch's
    axial integral of D_g phi_g."""
    G, n = fund.G, fund.n
    Dg = p4a.groups_of(med3d)[1]
    w = p4a.my_weights(d.groups, G)
    f = p4a.my_overlap(fund.mesh, d.z_lo_cm, d.z_hi_cm)
    row = np.zeros(G*n)
    for g in range(G):
        row[g*n:(g+1)*n] = w[g]*Dg[g]*f
    return row


def my_y0(fund, med3d, d):
    """The static outward current through the patch: T_cos,01 r phi0_z."""
    return float(my_T(d, 0, J01)[0])*float(my_row(fund, med3d, d)@fund.phi0.ravel())


def my_flat(sources):
    return [(i, t, s.z0_cm, shape_spec(s.shape)) for i, s in enumerate(sources)
            for t in s.terms]


def my_kernel(fund, med3d, sources, detectors, omegas, M, *, kummer=True, per_pair=False):
    """The reference K[f, d, s] = N_d E_d sum_pairs sum_t (T_cos c_cos +
    T_sin c_sin)_{d,t} r_d^T A_mn^{-1} b_t (forward solves of each pair's FV
    block built here), minus the Kummer local terms F L/B^2 and plus S L, L
    = sum_g r_d,g . b_n,t,g/D_g; with per_pair the per-pair K_mn and
    K_mn^(0)."""
    G, n = fund.G, fund.n
    Dg = p4a.groups_of(med3d)[1]
    rows = np.array([my_row(fund, med3d, d) for d in detectors])
    y0 = np.array([my_y0(fund, med3d, d) for d in detectors])
    flat = my_flat(sources)
    cross = [is_cross(f[1]) for f in flat]
    pr = my_pairs(M)
    Tc, Ts = (np.array(v) for v in zip(*[my_T(d, pr['m'], pr['j']) for d in detectors]))
    cw = [my_c_pairs(f[3], M, x) for f, x in zip(flat, cross)]
    cc = np.array([c[0] for c in cw])                                    # (T, M)
    cs = np.array([c[1] for c in cw])
    Sl = np.array([[my_S(d, f[3], x) for f, x in zip(flat, cross)] for d in detectors])
    B2 = (pr['j']/R)**2
    F_, D_, S_ = len(omegas), len(detectors), len(sources)
    K = np.zeros((F_, D_, S_), dtype=complex)
    K0 = np.zeros((F_, D_, S_), dtype=complex)
    Kp = np.zeros((F_, M, D_, S_), dtype=complex)
    K0p = np.zeros((F_, M, D_, S_), dtype=complex)
    systems = [fund if (m, nn) == (0, 1) else my_pair_system(fund, med3d, j)
               for m, nn, j in zip(pr['m'], pr['n'], pr['j'])]
    for k, w in enumerate(omegas):
        B = np.column_stack([p4a.my_forcing(fund, med3d, f[1], f[2], w) for f in flat])
        L = np.zeros((D_, len(flat)), dtype=complex)
        for g in range(G):
            L += rows[:, g*n:(g+1)*n]@B[g*n:(g+1)*n]/Dg[g]
        for p in range(M):
            X = splu(nf.system_block(systems[p], w).tocsc()).solve(B)[:G*n]
            Q = rows@X
            for t, f in enumerate(flat):
                Fdt = Tc[:, p]*cc[t, p]+Ts[:, p]*cs[t, p]
                Kp[k, p, :, f[0]] += Fdt*Q[:, t]
                if kummer:
                    K0p[k, p, :, f[0]] += Fdt*L[:, t]/B2[p]
        if kummer:
            for t, f in enumerate(flat):
                K0[k, :, f[0]] += Sl[:, t]*L[:, t]
        K[k] = Kp[k].sum(axis=0)-K0p[k].sum(axis=0)+K0[k]
        fac = np.array([p4a.my_factor(d, v, w) for d, v in zip(detectors, y0)])[:, None]
        K[k] *= fac
        K0[k] *= fac
        Kp[k] *= fac[None]
        K0p[k] *= fac[None]
    out = dict(K=K, K0=K0, y0=y0, pairs=pr)
    if per_pair:
        out.update(Kp=Kp, K0p=K0p)
    return out


def per_detector(x, ref):
    return np.abs(x-ref).max(axis=2)/np.abs(ref).max(axis=2)


def array_for(G, prefix=''):
    """The memo array with the card's weight sets: (1) for 1-G; (1, 0) and
    (1, 1) for 2-G (each patch twice)."""
    if G == 1:
        return modal.memo_array(H, prefix=prefix)
    return (modal.memo_array(H, groups=(1.0, 0.0), prefix=prefix+'f_')
            + modal.memo_array(H, groups=(1.0, 1.0), prefix=prefix+'t_'))


# ===========================================================================
# C. Bessel zeros and the jn_zeros cap
# ===========================================================================

def _fixture():
    with open(FIXTURE) as f:
        return json.load(f)


@full_only
def test_fixture_regenerates(tmp_path):
    """Opt-in (about 20 min, 8 processes): the generator, run by a python
    with mpmath (python3 on PATH; skipped without one), reproduces the
    stored fixture exactly (every input and every 30-digit value)."""
    import subprocess
    exe, env = p4a._mpmath_python()
    if exe is None:
        pytest.skip('no python with mpmath found')
    out = tmp_path/'ref.json'
    gen = FIXTURE.parent/'make_modal_p4b_references.py'
    subprocess.run([exe, '-I', str(gen), str(out)], check=True, env=env)
    new, old = json.loads(out.read_text()), _fixture()
    assert new['zeros'] == old['zeros'] and new['static_green'] == old['static_green']


def test_bessel_zeros_inside_the_cap_are_scipys():
    """Up to DISK_ZERO_JN_MAX = 1000 zeros the module returns scipy's
    jn_zeros exactly (one call, no refinement)."""
    assert modal.DISK_ZERO_JN_MAX == 1000
    for m in (0, 1, 7, 56, 200, 450):
        for cnt in (1, 37, 1000):
            assert np.array_equal(modal.bessel_zeros(m, cnt), jn_zeros(m, cnt)), (m, cnt)


ZERO_ORDERS = (0, 1, 2, 3, 5, 7, 10, 30, 56, 90, 100, 140, 200, 220, 260, 280, 340, 390)
ZERO_TOL = 4e-15


def test_bessel_zeros_beyond_the_cap(record_property):
    """McMahon plus two Newton steps beyond the 1000th zero: against scipy's
    jn_zeros (which returns at 1500 zeros for these orders) within ZERO_TOL
    = 4e-15 relative, about 18 ulp, and the 1000th/1001st boundary in
    order (gaps near pi, increasing). The card records 1.3e-15; on these
    orders the worst is 1.35e-15 (m = 90, n = 1137, recorded), so 1.3e-15
    is the implementer's sample, not a bound."""
    worst = (0.0, None)
    for m in ZERO_ORDERS:
        z = modal.bessel_zeros(m, 1500)
        ref = jn_zeros(m, 1500)
        e = np.abs(z-ref)/ref
        assert np.array_equal(z[:1000], ref[:1000])
        assert e.max() <= ZERO_TOL, (m, int(np.argmax(e))+1, e.max())
        g = np.diff(z)
        assert np.all(np.abs(g[995:]-math.pi) < 0.05), m
        if e.max() > worst[0]:
            worst = (float(e.max()), (m, int(np.argmax(e))+1))
    record_property('worst_rel_vs_scipy', worst[0])
    record_property('worst_at', str(worst[1]))


def test_bessel_zeros_against_mpmath(record_property):
    """The zeros of the fixture (mpmath besseljzero, 30 digits) within
    ZERO_TOL relative, from n = 1 to n = 10^6 (m = 0 and 200, the largest
    index of G4b.1's series) and n = 40000 at m = 56, whose jn_zeros call
    never returns."""
    fx = _fixture()
    worst = 0.0
    for z in fx['zeros']:
        v = float(modal.bessel_zeros(z['m'], z['n'])[-1])
        e = abs(v-float(z['j']))/float(z['j'])
        assert e <= ZERO_TOL, (z, v, e)
        worst = max(worst, e)
    record_property('worst_rel_vs_mpmath', worst)


def test_bessel_zeros_never_ask_jn_zeros_beyond_the_cap(monkeypatch):
    """The cap: no jn_zeros call with more than 1000 zeros, whatever the
    count (bessel_zeros(56, 40000) returns; scipy's jn_zeros(56, 40000)
    does not)."""
    calls = []

    def capped(m, k):
        calls.append((m, k))
        assert k <= modal.DISK_ZERO_JN_MAX, (m, k)
        return jn_zeros(m, k)

    monkeypatch.setattr(modal, 'jn_zeros', capped)
    z = modal.bessel_zeros(56, 40000)
    assert z.size == 40000 and calls == [(56, 1000)]
    assert np.all(np.diff(z) > 0)
    assert abs(z[-1]-(40000+28-0.25)*math.pi) < 1.0


def test_bessel_zeros_refusals():
    """Integer m >= 0 and count >= 1; McMahon's four terms do not reach a
    high order just beyond the cap, and the first Newton step's 1e-6 check
    refuses it (RuntimeError, as documented) instead of returning a zero:
    m = 450, 1001 zeros (the step is 1.1e-6 at m = 430, 1500 zeros)."""
    for m, c in ((-1, 3), (1.0, 3), (True, 3), (0, 0), (0, 2.0)):
        with pytest.raises(ValueError):
            modal.bessel_zeros(m, c)
    with pytest.raises(RuntimeError, match='Newton step'):
        modal.bessel_zeros(450, 1001)


DISK_COUNTS = {60.0: (445, 871), 120.0: (1790, 3542), 15.0001: (28, 51)}


def test_disk_modes_are_every_pair_below_the_cut_in_order():
    """disk_modes(c): every (m, n) with j_mn < c, ascending in j, against
    this file's enumeration; the card's pair counts M(60) = 445, M(120) =
    1790, M(15+) = 28 (and the function counts, cos and sin apart); the
    first-M pairs of a kernel equal this file's first M."""
    for c, (npairs, nfun) in DISK_COUNTS.items():
        d = modal.disk_modes(c)
        assert (d['n_pairs'], d['n_functions']) == (npairs, nfun), c
        mine = my_pairs(npairs)
        assert mine['j'][-1] < c < mine['j_next']
        assert np.array_equal(d['m'], mine['m']) and np.array_equal(d['n'], mine['n'])
        assert np.array_equal(d['j'], mine['j'])
        assert np.all(np.diff(d['j']) > 0)
        assert d['j'].max() < c
    assert np.sum(np.where(my_pairs(28)['j'] <= 15.0, 1, 0)) == 28
    with pytest.raises(ValueError):
        modal.disk_modes(2.0)


@full_only
def test_disk_modes_m450_count():
    """Opt-in (2 s): M(450) = 25273 pairs (G4b.2's transverse truncation)."""
    d = modal.disk_modes(450.0)
    assert d['n_pairs'] == 25273
    mine = my_pairs(25273)
    assert np.array_equal(d['j'], mine['j'])


# ===========================================================================
# D. basis, weights, factors
# ===========================================================================

def _gram(fns, nr=160, na=512):
    """Gram matrix of functions on the disk by a radial Gauss-Legendre rule
    (weight r) and the periodic trapezoid in theta."""
    r, wr = _gl(0.0, R, nr)
    th = 360.0*np.arange(na)/na
    Rg, Tg = np.meshgrid(r, th, indexing='ij')
    W = ((wr*r)[:, None]*np.full(na, 2.0*math.pi/na)[None, :]).ravel()
    V = np.array([f(Rg.ravel(), Tg.ravel()) for f in fns])
    return (V*W[None, :])@V.T


def test_disk_basis_is_orthonormal_and_positive():
    """psi_mn,cos and psi_mn,sin of the first 40 pairs (m up to 12): the Gram
    matrix by quadrature is I within 1e-12; each psi is a positive multiple
    of J_m(j r/R) {cos, sin}(m theta) with theta in degrees (the multiple
    is disk_norm, equal to this file's N)."""
    pr = my_pairs(40)
    fns = []
    for m, j in zip(pr['m'], pr['j']):
        fns.append(lambda r, t, m=m, j=j: modal.disk_psi(m, j, r, t, R))
        if m > 0:
            fns.append(lambda r, t, m=m, j=j: modal.disk_psi(m, j, r, t, R, 'sin'))
    Gm = _gram(fns)
    assert np.abs(Gm-np.eye(len(fns))).max() <= 1e-12
    r = np.array([3.0, 17.0, 41.0, 66.0])
    t = np.array([-170.0, -37.0, 15.0, 123.0])
    for m, j in zip(pr['m'], pr['j']):
        N = modal.disk_norm(m, j, R)
        assert N > 0 and abs(N/my_norm(m, j)-1.0) <= 1e-13
        for kind in ('cos', 'sin') if m else ('cos',):
            got = modal.disk_psi(m, j, r, t, R, kind)
            assert np.abs(got-my_psi(m, j, r, t, kind)).max() <= 1e-13*np.abs(got).max()+1e-16


SHAPES = (('chan_37.5_30_1', modal.disk_channel(37.5, 30.0, 1.0)),
          ('chan_67.5_-60_2', modal.disk_channel(67.5, -60.0, 2.0)),
          ('chan_axis_1', modal.disk_channel(0.0, 0.0, 1.0)),
          ('chan_10_200_4', modal.disk_channel(10.0, 200.0, 4.0)),
          ('point_40_30', modal.disk_point(40.0, 30.0)),
          ('point_0', modal.disk_point(0.0, 0.0)))


@pytest.mark.parametrize('cross', (True, False), ids=('cross_section', 'external'))
@pytest.mark.parametrize('name,shape', SHAPES, ids=[s[0] for s in SHAPES])
def test_disk_source_weights(name, shape, cross, record_property):
    """disk_source_weights against this file's polar-rule integrals of
    psi_mn f (external) and psi_mn psi_01 f (cross section) over the first
    120 pairs (j < 33) and a block of high pairs (m = 41, 87, 150): within
    1e-12 of max|c| per shape; c_sin = 0 exactly for m = 0."""
    pr = my_pairs(120)
    m = np.concatenate([pr['m'], [41, 41, 87, 150]])
    j = np.concatenate([pr['j'], jn_zeros(41, 2), jn_zeros(87, 1), jn_zeros(150, 1)])
    cc, cs = modal.disk_source_weights(R, shape, m, j, cross_section=cross)
    rc, rs = my_c(shape_spec(shape), m, j, cross)
    scale = max(np.abs(rc).max(), np.abs(rs).max())
    e = max(np.abs(cc-rc).max(), np.abs(cs-rs).max())/scale
    record_property('e', float(e))
    assert e <= 1e-12, e
    assert np.all(cs[m == 0] == 0.0)


G4B6_CUT9 = 16.0*2.0**4.5     # the G4b.6 cut of M_9 = 16353 pairs (j_mn below it)
HIGH_ORDERS = (0, 1, 5, 30, 100, 200, 300, 340)
HIGH_TOL = 1e-10


def test_disk_source_weights_to_the_g4b6_cut(record_property):
    """disk_source_weights at the last zero j_mn below the G4b.6 cut 16
    2^(9/2) = 362.04 (16353 pairs) for m in HIGH_ORDERS, every shape, both
    kinds, against this file's polar rule: within HIGH_TOL = 1e-10 of
    max|c| per shape (6.2e-14 at worst, chan_10_200_4 cross section). The
    channel cross-section rule is what the G4b.6 window absorption source
    uses at every pair; with half its azimuthal or radial nodes it misses
    by 0.24 or 3.7e-7 here (MD4, MD5), not at the pairs of
    test_disk_source_weights."""
    m, j = [], []
    for mm in HIGH_ORDERS:
        z = jn_zeros(mm, 130)
        m.append(mm)
        j.append(float(z[z < G4B6_CUT9][-1]))
    m, j = np.array(m), np.array(j)
    assert 353.0 < j.min() and j.max() < G4B6_CUT9
    worst = 0.0
    for name, shape in SHAPES:
        for cross in (True, False):
            cc, cs = modal.disk_source_weights(R, shape, m, j, cross_section=cross)
            rc, rs = my_c(shape_spec(shape), m, j, cross)
            scale = max(np.abs(rc).max(), np.abs(rs).max())
            e = max(np.abs(cc-rc).max(), np.abs(cs-rs).max())/scale
            assert e <= HIGH_TOL, (name, cross, e)
            worst = max(worst, float(e))
    record_property('e_worst', worst)


def test_tiny_channel_uses_the_jinc_series():
    """A channel of radius 0.01 cm (j a/R < 1e-3 for the first pairs: the
    series branch of 2 J_1(x)/x): the external weight is pi a^2 psi(r0,
    theta0) (1 - x^2/8 + x^4/192), x = j a/R, within 1e-15 relative."""
    pr = my_pairs(6)
    a = 0.01
    sh = modal.disk_channel(20.0, 50.0, a)
    cc, cs = modal.disk_source_weights(R, sh, pr['m'], pr['j'], cross_section=False)
    x = pr['j']*a/R
    assert np.all(x < 1e-3)
    fac = math.pi*a*a*(1.0-x*x/8.0+x**4/192.0)
    rc = my_psi(pr['m'], pr['j'], 20.0, 50.0)*fac
    rs = np.where(pr['m'] == 0, 0.0, my_psi(pr['m'], pr['j'], 20.0, 50.0, 'sin')*fac)
    assert np.abs(cc-rc).max() <= 1e-15*np.abs(rc).max()
    assert np.abs(cs-rs).max() <= 1e-15*np.abs(rc).max()


def test_memo_array_geometry():
    """memo_array(H): 48 patches ordered by azimuth (E, NE, ..., SE at 45 a
    degrees, theta = 0 East, counterclockwise), then k = 1..6, windows of 5
    cm centred at H (2k - 1)/12, 15 degrees wide; names f'{label}_z{k}';
    the group weights and prefix passed through."""
    arr = modal.memo_array(H)
    assert len(arr) == 48
    for i, d in enumerate(arr):
        a, k = divmod(i, 6)
        k += 1
        assert d.name == f'{LABELS[a]}_z{k}'
        assert d.theta_deg == 45.0*a and d.width_deg == 15.0
        zc = H*(2*k-1)/12.0
        assert abs(d.z_lo_cm-(zc-2.5)) < 1e-12 and abs(d.z_hi_cm-(zc+2.5)) < 1e-12
        assert d.groups is None and d.normalization == 'absolute'
    a2 = modal.memo_array(80.0, groups=(1.0, 0.0), prefix='f_', width_deg=10.0,
                          window_cm=4.0, normalization='own')
    assert a2[7].name == 'f_NE_z2' and a2[7].groups == (1.0, 0.0)
    assert abs(a2[7].z_lo_cm-(80.0*3/12-2.0)) < 1e-12 and a2[7].width_deg == 10.0
    assert a2[0].normalization == 'own'


PATCHES = (modal.memo_array(H)[::5]
           + (modal.DiskPatchDetector('odd', -37.0, 22.0, 10.0, 35.0),
              modal.DiskPatchDetector('wide', 400.0, 200.0, 0.0, 100.0)))


def test_disk_patch_factors(record_property):
    """disk_patch_factors against this file's -d_r psi (jvp) times the arc
    integrals by antiderivatives, over the first 200 pairs and some high
    orders, for memo patches, a patch at -37 degrees (22 wide) and one at
    400 degrees, 200 wide: within 1e-12 of max|T| per patch."""
    pr = my_pairs(200)
    m = np.concatenate([pr['m'], [41, 87, 150, 333]])
    j = np.concatenate([pr['j'], jn_zeros(41, 1), jn_zeros(87, 1), jn_zeros(150, 1),
                        jn_zeros(333, 1)])
    w = 0.0
    for d in PATCHES:
        tc, ts = modal.disk_patch_factors(R, d, m, j)
        rc, rs = my_T(d, m, j)
        scale = max(np.abs(rc).max(), np.abs(rs).max())
        e = max(np.abs(tc-rc).max(), np.abs(ts-rs).max())/scale
        w = max(w, e)
        assert e <= 1e-12, (d.name, e)
        assert np.all(ts[m == 0] == 0.0)
    record_property('e', w)


def test_mirror_angles_are_bitwise_mirrored():
    """Angles are reduced to [-180, 180] before any trigonometric call, odd
    bit for bit: a patch at -theta has T_cos equal and T_sin negated bit
    for bit, the same holds for a source shape at -theta0 (external and
    cross section, point and channel), and psi_sin(-theta) = -psi_sin."""
    pr = my_pairs(300)
    m, j = pr['m'], pr['j']
    for th in (45.0, 90.0, 135.0, 22.5, 170.0):
        a = modal.DiskPatchDetector('a', th, 15.0, 10.0, 20.0)
        b = modal.DiskPatchDetector('b', -th, 15.0, 10.0, 20.0)
        ta, tb = modal.disk_patch_factors(R, a, m, j), modal.disk_patch_factors(R, b, m, j)
        assert np.array_equal(ta[0], tb[0]) and np.array_equal(ta[1], -tb[1]), th
        for cross in (True, False):
            for mk in (lambda t: modal.disk_channel(37.5, t, 1.0),
                       lambda t: modal.disk_point(51.0, t)):
                ca = modal.disk_source_weights(R, mk(th), m, j, cross_section=cross)
                cb = modal.disk_source_weights(R, mk(-th), m, j, cross_section=cross)
                assert np.array_equal(ca[0], cb[0]) and np.array_equal(ca[1], -cb[1])
        assert np.array_equal(modal.disk_psi(m[m > 0], j[m > 0], 30.0, th, R, 'sin'),
                              -modal.disk_psi(m[m > 0], j[m > 0], 30.0, -th, R, 'sin'))
    on = modal.disk_source_weights(R, modal.disk_channel(37.5, 0.0, 1.0), m, j,
                                   cross_section=True)
    assert np.all(on[1] == 0.0)


LOCAL_SHAPES = SHAPES+(('point_seg_74.9_3', modal.disk_point(74.9, 3.0)),
                       ('point_74.5_-176', modal.disk_point(74.5, -176.0)))


def test_disk_local_factor_closed_form(record_property):
    """disk_local_factor (closed form) against this file's harmonic measure
    of the arc (the Poisson kernel's arctan antiderivative), integrated
    over the shape, for every patch of PATCHES and every shape, external
    and cross section: within 1e-12 absolute (S <= 1). The points at r =
    74.9 cm, 3 degrees and 74.5 cm, -176 degrees lie in the circular
    segment between the E (and W) patch's arc and its chord, where the arc
    subtends more than pi."""
    w = 0.0
    for d in PATCHES:
        for _, sh in LOCAL_SHAPES:
            for cross in (True, False):
                got = modal.disk_local_factor(R, d, sh, cross_section=cross)
                ref = my_S(d, shape_spec(sh), cross)
                w = max(w, abs(got-ref))
                assert abs(got-ref) <= 1e-12, (d.name, sh, cross, got, ref)
    e = modal.memo_array(H)[0]
    seg = modal.disk_local_factor(R, e, modal.disk_point(74.9, 3.0), cross_section=False)
    assert 0.5 < seg < 1.0
    record_property('e', w)


def test_disk_local_factor_series_is_the_pair_sum():
    """disk_local_factor(n_modes=M) is the pair sum of (T_cos c_cos + T_sin
    c_sin)/B^2 over the first M pairs (this file's T and c), within 1e-12
    of the sum of the terms' moduli. The series converges slowly (2000
    pairs: 0.356 against the closed form 0.388 for the channel at 37.5 cm
    and the E patch), so it is no check of the closed form."""
    pr = my_pairs(150)
    for d in PATCHES[:4]:
        for _, sh in SHAPES[:3]:
            for cross in (True, False):
                got = modal.disk_local_factor(R, d, sh, cross_section=cross, n_modes=150)
                tc, ts = my_T(d, pr['m'], pr['j'])
                cc, cs = my_c_pairs(shape_spec(sh), 150, cross)
                terms = (tc*cc+ts*cs)/(pr['j']/R)**2
                ref = float(np.sum(terms))
                assert abs(got-ref) <= 1e-12*float(np.abs(terms).sum()), (d.name, sh, cross)


# ===========================================================================
# E. the critical cylinder
# ===========================================================================

CONS = (('msr_1g_flowing', 8.0, 1.7, 1.0, ZF),
        ('msr_2g_flowing', None, None, 1.0, ZF),
        ('msr_1g_flowing', 20.0, 1.7, 0.9, ('zero_flux', 'reflecting')))


def _cid(c):
    return f'{c[0][4:6]}-{c[1]}-D{c[2]}-r{c[3]}-{c[4][1][:4]}'


@pytest.mark.parametrize('c', CONS, ids=_cid)
def test_disk_system_is_critical_with_j01(c, record_property):
    """disk_system: nu_sigma_f scaled by critical_nu_sigma_f on the 1-D
    problem with sigma_a + D (j01/R)^2 (this file's construction, D != 1),
    the fundamental equal to this file's (medium, phi0, loop, faces); the
    1-D problem critical by flowing.critical_sigma_a (sigma_a + D (j01/R)^2
    within 1e-9); the 3-D medium physical sigma_a with the scaled
    nu_sigma_f; mode_medium(j) and mode_system(m, n) with sigma_a,g + D_g
    (j/R)^2."""
    name, loop, D, r, faces = c
    n = 24
    ds = disk_sys(name, loop, n, D, r, faces)
    fund, med3d, s = my_fundamental(name, loop, n, D, r, faces)
    assert abs(ds.nu_scale/s-1.0) <= 1e-13
    assert ds.radius_cm == R and ds.height_cm == H and ds.G == fund.G
    G, Dg, sa, nsf, _ = p4a.groups_of(med3d)
    np.testing.assert_allclose(ds.physical('sigma_a'), sa, rtol=0, atol=0)
    np.testing.assert_allclose(ds.physical('nu_sigma_f'), nsf, rtol=1e-13)
    np.testing.assert_allclose(ds.physical('D'), Dg, rtol=0)
    np.testing.assert_allclose(np.atleast_1d(ds.fundamental.medium['sigma_a']),
                               sa+Dg*(J01/R)**2, rtol=1e-15)
    np.testing.assert_allclose(ds.fundamental.phi0, fund.phi0, rtol=1e-12,
                               atol=1e-12*np.abs(fund.phi0).max())
    assert ds.fundamental.loop_time_s == loop and ds.fundamental.return_fraction == r
    assert tuple(ds.faces) == faces
    if G == 1:
        sc = flowing.critical_sigma_a(dict(med3d), p4a.material(name, D)[1], H, loop, r,
                                      left=faces[0], right=faces[1])
        assert abs(float(sc)-float(sa[0]+Dg[0]*(J01/R)**2)) <= 1e-9*float(sc)
    for (m, nn) in ((1, 1), (0, 2), (5, 3)):
        j = float(jn_zeros(m, nn)[-1])
        mm = ds.mode_medium(j)
        np.testing.assert_allclose(np.atleast_1d(mm['sigma_a']), sa+Dg*(j/R)**2, rtol=1e-15)
        sp = ds.mode_system(m, nn)
        np.testing.assert_allclose(np.atleast_1d(sp.medium['sigma_a']), sa+Dg*(j/R)**2,
                                   rtol=1e-15)
        assert np.array_equal(sp.phi0, ds.fundamental.phi0)
        assert sp.loop_time_s == loop and sp.return_fraction == r and tuple(sp.faces) == faces
    assert ds.mode_system(0, 1) is ds.fundamental
    record_property('nu_scale', ds.nu_scale)


def test_static_readings_are_the_outward_current():
    """y0 of a patch: D_g w_g N_01 j01 J_1(j01) w_rad int phi0_z over the
    window (the outward current of phi0 = psi_01 phi0_z), this file's T
    and row; 'own' normalization divides by it."""
    for c in CONS[:2]:
        ds = disk_sys(*c[:2], 24, *c[2:])
        fund, med3d, _ = my_fundamental(c[0], c[1], 24, *c[2:])
        dets = array_for(ds.G)[::7]
        y0 = modal.disk_static_readings(ds, dets)
        ref = np.array([my_y0(fund, med3d, d) for d in dets])
        assert np.abs(y0-ref).max() <= 1e-13*np.abs(ref).max()
        assert np.all(y0 > 0)


# ===========================================================================
# F. the FV kernel, its local term, checkpoints, exact route
# ===========================================================================

def cons_sources(ds):
    """Sources with theta0 != 0 (sin modes visible): an external channel
    box at z0 = 50 cm, the void on a channel section (absorption, fission
    and, for 2-G, removal), an external point source with a window in z."""
    G = ds.G
    return [modal.disk_external_source('chan_box', modal.disk_channel(37.5, 30.0, 1.0),
                                       groups=0 if G == 1 else (1.0, 0.5), z0_cm=50.0),
            modal.DiskSource('void_chan', modal.disk_channel(50.0, -70.0, 2.0),
                             modal.void_terms(ds)),
            modal.disk_external_source('pt_win', modal.disk_point(20.0, 100.0),
                                       groups=G-1, shape_z=ns.window(30.0, 70.0))]


def cons_detectors(G):
    """Memo patches out of order (the rows repeat: the unique-row map is
    used), one 'own', one with electronics, one odd patch."""
    gw = None if G == 1 else (1.0, 0.0)
    gt = None if G == 1 else (0.3, 1.0)
    arr = modal.memo_array(H, groups=gw)
    pick = [arr[i] for i in (40, 3, 17, 0, 29, 46, 11, 22)]
    return pick+[
        modal.DiskPatchDetector('own_N', 90.0, 15.0, 55.0, 60.0, groups=gt,
                                normalization='own'),
        modal.DiskPatchDetector('el_SW', 225.0, 15.0, 5.0, 10.0, groups=gt,
                                electronics=dict(gain=2.0, time_constant_s=0.01,
                                                 delay_s=0.003)),
        modal.DiskPatchDetector('odd', -37.0, 22.0, 64.0, 81.0, groups=gt)]


CONS_M = 60
CONS_OMEGA = (0.3, 30.0)


@functools.lru_cache(maxsize=None)
def _cons_ref(c, M=CONS_M, kummer=True):
    name, loop, D, r, faces = c
    ds = disk_sys(name, loop, 24, D, r, faces)
    fund, med3d, _ = my_fundamental(name, loop, 24, D, r, faces)
    return my_kernel(fund, med3d, cons_sources(ds), cons_detectors(ds.G), CONS_OMEGA, M,
                     kummer=kummer, per_pair=True)


@pytest.mark.parametrize('method', ('adjoint', 'forward'))
@pytest.mark.parametrize('c', CONS, ids=_cid)
def test_disk_kernel_is_the_modal_sum(c, method, record_property):
    """disk_kernel (Kummer) equals this file's modal sum within 1e-10 per
    detector (n = 24, 60 pairs, 0.3 and 30 rad/s); K_local, y0, the pairs
    (m, n, j), the pair and function counts and the cut's bracket
    (j_last, j_next) as here."""
    name, loop, D, r, faces = c
    ds = disk_sys(name, loop, 24, D, r, faces)
    out = modal.disk_kernel(ds, cons_sources(ds), cons_detectors(ds.G), CONS_OMEGA,
                            n_modes=CONS_M, method=method)
    ref = _cons_ref(c)
    e = per_detector(out['K'], ref['K'])
    record_property('max_e', float(e.max()))
    assert e.max() <= 1e-10, e.max()
    assert per_detector(out['K_local'], ref['K0']).max() <= 1e-10
    assert np.abs(out['y0']-ref['y0']).max() <= 1e-13*np.abs(ref['y0']).max()
    pr = ref['pairs']
    assert np.array_equal(out['modes']['m'], pr['m']) and np.array_equal(out['modes']['n'],
                                                                          pr['n'])
    assert out['n_modes'] == CONS_M
    assert out['n_functions'] == int(np.sum(np.where(pr['m'] == 0, 1, 2)))
    assert out['j_last'] == pr['j'][-1] and out['j_next'] == pr['j_next']
    assert out['backward_error'].shape == (2, CONS_M)
    assert np.all(out['backward_error'] < 1e-12)


def test_disk_kernel_plain_sum():
    """kummer=False: the plain pair sum, this file's, within 1e-10 (2-G, open
    inlet)."""
    c = CONS[1]
    ds = disk_sys(c[0], c[1], 24, *c[2:])
    out = modal.disk_kernel(ds, cons_sources(ds), cons_detectors(ds.G), CONS_OMEGA,
                            n_modes=CONS_M, kummer=False)
    ref = _cons_ref(c, kummer=False)
    assert per_detector(out['K'], ref['K']).max() <= 1e-10
    assert not np.any(out['K_local'])


def test_disk_kernel_checkpoints_and_pair_terms():
    """K_checkpoints at 10 and 35 pairs are the Kummer sums truncated there
    (this file's, within 1e-10); keep_modes: K_modes and K_local_modes are
    this file's per-pair K_mn and K_mn^(0) (within 1e-10 of each pair's
    max), and sum_p (K_mn - K_mn^(0)) + K_local = K."""
    c = CONS[0]
    ds = disk_sys(c[0], c[1], 24, *c[2:])
    src, dets = cons_sources(ds), cons_detectors(ds.G)
    out = modal.disk_kernel(ds, src, dets, CONS_OMEGA, n_modes=CONS_M,
                            checkpoints=[35, 10], keep_modes=True)
    assert out['checkpoints'] == [10, 35]
    for i, cp in enumerate((10, 35)):
        ref = _cons_ref(c, M=cp)
        assert per_detector(out['K_checkpoints'][i], ref['K']).max() <= 1e-10, cp
    ref = _cons_ref(c)
    for p in range(CONS_M):
        for key, rkey in (('K_modes', 'Kp'), ('K_local_modes', 'K0p')):
            a, b = out[key][:, p], ref[rkey][:, p]
            assert np.abs(a-b).max() <= 1e-10*max(np.abs(b).max(), 1e-300), (key, p)
    tot = out['K_modes'].sum(axis=1)-out['K_local_modes'].sum(axis=1)+out['K_local']
    assert per_detector(tot, out['K']).max() <= 1e-12


def test_point_in_z_own_cell_flag():
    """disk_kernel flags (detector, source) where a point-in-z source is
    read in its own axial cell only (n = 24: z0 = 49 cm lies in cell 11,
    [45.83, 50]): a patch inside that cell is flagged, a patch over two
    cells, a memo patch and a source with an axial shape are not."""
    c = CONS[0]
    ds = disk_sys(c[0], c[1], 24, *c[2:])
    dets = [modal.DiskPatchDetector('in', 10.0, 15.0, 46.5, 49.5),
            modal.DiskPatchDetector('two', 10.0, 15.0, 44.0, 49.5),
            modal.memo_array(H)[3]]
    src = [modal.disk_external_source('pz', modal.disk_point(30.0, 20.0), z0_cm=49.0),
           modal.disk_external_source('win', modal.disk_point(30.0, 20.0),
                                      shape_z=ns.window(46.0, 49.0))]
    out = modal.disk_kernel(ds, src, dets, [1.0], n_modes=3)
    assert out['point_in_z_own_cell'].tolist() == [[True, False], [False, False],
                                                   [False, False]]


def test_disk_local_kernel():
    """disk_local_kernel: the closed-form K^(0) of disk_kernel, and with
    n_modes its pair series (this file's sum of F L/B^2), within 1e-10."""
    c = CONS[1]
    ds = disk_sys(c[0], c[1], 24, *c[2:])
    src, dets = cons_sources(ds), cons_detectors(ds.G)
    ref = _cons_ref(c)
    K0 = modal.disk_local_kernel(ds, src, dets, CONS_OMEGA)
    assert per_detector(K0, ref['K0']).max() <= 1e-10
    K0s = modal.disk_local_kernel(ds, src, dets, CONS_OMEGA, n_modes=CONS_M)
    assert per_detector(K0s, ref['K0p'].sum(axis=1)).max() <= 1e-10


def my_exact(fund, med3d, sources, detectors, omegas, M, nq=48):
    """Plain pair sum of flowing.point_source_response (pair medium built
    here) at the box cell's centre, the patch intervals by nq-node
    Gauss-Legendre split at the source, D_g w_g weighted."""
    G = fund.G
    Dg, sa = p4a.groups_of(med3d)[1], p4a.groups_of(med3d)[2]
    pr = my_pairs(M)
    y0 = np.array([my_y0(fund, med3d, d) for d in detectors])
    out = np.zeros((len(omegas), len(detectors), len(sources)), dtype=complex)
    for s_i, s in enumerate(sources):
        zc = float(fund.mesh.cell_centers[flowing.cell_index(fund.mesh, s.z0_cm)])
        strength = np.zeros(G)
        for t in s.terms:
            strength += t.coefficient*p4a.my_weights(t.groups, G)
        cc, cs = my_c_pairs(shape_spec(s.shape), M, False)
        xs, ws, own = [], [], []
        for d_i, d in enumerate(detectors):
            a, b = d.z_lo_cm, d.z_hi_cm
            if a < zc < b:
                x1, w1 = _gl(a, zc, nq)
                x2, w2 = _gl(zc, b, nq)
                x, wq = np.concatenate([x1, x2]), np.concatenate([w1, w2])
            else:
                x, wq = _gl(a, b, nq)
            xs.append(x)
            ws.append(wq)
            own.append(np.full(x.size, d_i))
        x, wq, own = np.concatenate(xs), np.concatenate(ws), np.concatenate(own)
        wg = np.array([p4a.my_weights(d.groups, G)*Dg for d in detectors])     # (D, G)
        tcs = [my_T(d, pr['m'], pr['j']) for d in detectors]
        for k, w in enumerate(omegas):
            for p in range(M):
                med = dict(fund.medium, sigma_a=p4a._value(sa+Dg*(pr['j'][p]/R)**2))
                for h in np.flatnonzero(strength):
                    res = flowing.point_source_response(
                        med, list(fund.precursors), H, fund.loop_time_s, fund.return_fraction,
                        x, zc, float(w), group=int(h), left=fund.faces[0], right=fund.faces[1])
                    phi = np.atleast_2d(res['phi'])                              # (G, X)
                    for d_i in range(len(detectors)):
                        sel = own == d_i
                        F = tcs[d_i][0][p]*cc[p]+tcs[d_i][1][p]*cs[p]
                        out[k, d_i, s_i] += F*strength[h]*np.sum(wq[sel]*(wg[d_i]@phi[:, sel]))
        for k, w in enumerate(omegas):
            out[k, :, s_i] *= np.array([p4a.my_factor(d, v, w) for d, v in zip(detectors, y0)])
    return out


@pytest.mark.parametrize('c', CONS[:2], ids=_cid)
def test_disk_exact_kernel_is_the_point_source_sum(c, record_property):
    """disk_exact_kernel equals this file's plain pair sum of
    point_source_response at the box cell's centre (n = 24, so z0 = 50 cm
    is a cell face and the centre lies 2.08 cm off it; a second source at
    z0 = 23.3 cm), within 1e-10 per detector; 14 pairs, 0.3 and 30 rad/s;
    the source centres reported."""
    name, loop, D, r, faces = c
    ds = disk_sys(name, loop, 24, D, r, faces)
    fund, med3d, _ = my_fundamental(name, loop, 24, D, r, faces)
    G = ds.G
    src = [modal.disk_external_source('chan', modal.disk_channel(37.5, 30.0, 1.0),
                                      groups=0 if G == 1 else (1.0, 0.5), z0_cm=50.0),
           modal.disk_external_source('pt', modal.disk_point(60.0, -120.0), groups=G-1,
                                      z0_cm=23.3, coefficient=-1.5)]
    dets = cons_detectors(G)[::2]
    out = modal.disk_exact_kernel(ds, src, dets, CONS_OMEGA, n_modes=14)
    ref = my_exact(fund, med3d, src, dets, CONS_OMEGA, 14)
    e = per_detector(out['K'], ref)
    record_property('max_e', float(e.max()))
    assert e.max() <= 1e-10, e.max()
    zc = [float(fund.mesh.cell_centers[flowing.cell_index(fund.mesh, z)]) for z in (50.0, 23.3)]
    assert out['source_centres_cm'] == zc and abs(zc[0]-50.0) > 2.0


# ===========================================================================
# G. element kernel, propagating source, field CSD
# ===========================================================================

EL_N, EL_M = 24, 25


def my_element(fund, med3d, dets, terms, spec, w, M, kummer):
    """K_T[d, k] (D, n): per pair, forward solves of each term's forcing
    restricted to axial cell k (neutron and precursor rows of that cell),
    times F; Kummer per cell; normalization and electronics."""
    G, n, C = fund.G, fund.n, fund.C
    Dg = p4a.groups_of(med3d)[1]
    rows = np.array([my_row(fund, med3d, d) for d in dets])
    y0 = np.array([my_y0(fund, med3d, d) for d in dets])
    pr = my_pairs(M)
    Bt = [p4a.my_forcing(fund, med3d, t, None, w) for t in terms]
    cr = [is_cross(t) for t in terms]
    cw = [my_c_pairs(spec, M, x) for x in cr]
    K = np.zeros((len(dets), n), dtype=complex)
    for p in range(M):
        sysp = fund if (pr['m'][p], pr['n'][p]) == (0, 1) else \
            my_pair_system(fund, med3d, pr['j'][p])
        lu = splu(nf.system_block(sysp, w).tocsc())
        for t_i, b in enumerate(Bt):
            cols = np.zeros((b.size, n), dtype=complex)
            for k in range(n):
                idx = np.arange(G+C)*n+k
                cols[idx, k] = b[idx]
            X = lu.solve(cols)[:G*n]
            for d_i, d in enumerate(dets):
                tc, ts = my_T(d, pr['m'][p], pr['j'][p])
                F = float(tc*cw[t_i][0][p]+ts*cw[t_i][1][p])
                K[d_i] += F*(rows[d_i]@X)
                if kummer:
                    L = sum(rows[d_i, g*n:(g+1)*n]*b[g*n:(g+1)*n]/Dg[g] for g in range(G))
                    K[d_i] -= F*L/(pr['j'][p]/R)**2
    if kummer:
        for t_i, b in enumerate(Bt):
            for d_i, d in enumerate(dets):
                L = sum(rows[d_i, g*n:(g+1)*n]*b[g*n:(g+1)*n]/Dg[g] for g in range(G))
                K[d_i] += my_S(d, spec, cr[t_i])*L
    for d_i, d in enumerate(dets):
        K[d_i] *= p4a.my_factor(d, y0[d_i], w)
    return K


@pytest.mark.parametrize('kummer', (True, False))
@pytest.mark.parametrize('c', CONS[:2], ids=_cid)
def test_disk_element_kernel_is_the_pair_sum(c, kummer, record_property):
    """disk_element_kernel equals this file's per-cell forward-solve sum
    (n = 24, 25 pairs, 3 rad/s, the void on a channel at (50 cm, -70
    degrees, 2 cm)) within 1e-10 per detector over the cells."""
    name, loop, D, r, faces = c
    ds = disk_sys(name, loop, EL_N, D, r, faces)
    fund, med3d, _ = my_fundamental(name, loop, EL_N, D, r, faces)
    terms = modal.void_terms(ds)
    sh = modal.disk_channel(50.0, -70.0, 2.0)
    dets = cons_detectors(ds.G)[::2]
    got = modal.disk_element_kernel(ds, dets, terms, sh, 3.0, n_modes=EL_M, kummer=kummer)
    ref = my_element(fund, med3d, dets, terms, shape_spec(sh), 3.0, EL_M, kummer)
    e = float((np.abs(got-ref).max(axis=1)/np.abs(ref).max(axis=1)).max())
    record_property('max_e', e)
    assert e <= 1e-10, e


def my_factor_w(mesh, k):
    """Rank-1 factor of a full-window propagating field: the cell average of
    exp(-i k x), exp(-i k x_c) sin(k dx/2)/(k dx/2)."""
    xc, dx = mesh.cell_centers, mesh.cell_widths
    a = 0.5*k*dx
    return np.exp(-1j*k*xc)*np.where(a == 0, 1.0, np.sin(a)/np.where(a == 0, 1.0, a))


def test_disk_propagating_source():
    """disk_propagating_source: the summed per-cell forcing of the void terms
    on phi0_z times the cell average of exp(-i k x), k = omega/u (built
    here), within 1e-14; refuses a finite-l covariance."""
    for c in CONS[:2]:
        ds = disk_sys(c[0], c[1], EL_N, *c[2:])
        fund, med3d, _ = my_fundamental(c[0], c[1], EL_N, *c[2:])
        terms = modal.void_terms(ds)
        cov = nf.propagating(ds.fundamental, 1.0)
        for w in (0.3, 30.0):
            bn, bc = modal.disk_propagating_source(ds, terms, cov, w)
            b = sum(p4a.my_forcing(fund, med3d, t, None, w) for t in terms)
            G, n = ds.G, ds.n
            f = my_factor_w(fund.mesh, w/float(fund.u))
            ref = b.reshape(-1, n)*f[None, :]
            assert np.abs(bn-ref[:G]).max() <= 1e-14*np.abs(ref).max()
            assert np.abs(bc-ref[G:]).max() <= 1e-14*np.abs(ref).max()
        with pytest.raises(ValueError, match='rank-1'):
            modal.disk_propagating_source(ds, terms, nf.propagating(ds.fundamental, 1.0,
                                                                    ell=20.0), 1.0)


@pytest.mark.parametrize('c', CONS[:2], ids=_cid)
def test_disk_field_csd(c, record_property):
    """disk_field_csd: rank 1 (l = inf) S_y = S_in m m^H, m = K_T w (this
    file's K_T and w), S_ij = E[Y_i conj(Y_j)]; l = 20 cm: K_T Sigma_p K_T^H
    (Sigma_p of noise_field.propagating); the checkpoint at 10 pairs is
    the 10-pair CSD; within 1e-10 of max|S|."""
    name, loop, D, r, faces = c
    ds = disk_sys(name, loop, EL_N, D, r, faces)
    fund, med3d, _ = my_fundamental(name, loop, EL_N, D, r, faces)
    terms = modal.void_terms(ds)
    sh = modal.disk_channel(50.0, -70.0, 2.0)
    dets = cons_detectors(ds.G)[::2]
    w = 3.0
    KT = my_element(fund, med3d, dets, terms, shape_spec(sh), w, EL_M, True)
    KT10 = my_element(fund, med3d, dets, terms, shape_spec(sh), w, 10, True)
    fac = my_factor_w(fund.mesh, w/float(fund.u))
    out = modal.disk_field_csd(ds, dets, terms, sh, nf.propagating(ds.fundamental, 2.5), [w],
                               n_modes=EL_M, checkpoints=[10])
    mv = KT@fac
    ref = 2.5*np.outer(mv, mv.conj())
    e = _e(out['S_y'][0], ref)
    assert e <= 1e-10, e
    assert np.abs(out['rank1_factor'][0]-mv).max() <= 1e-10*np.abs(mv).max()
    m10 = KT10@fac
    assert _e(out['S_y_checkpoints'][0, 0], 2.5*np.outer(m10, m10.conj())) <= 1e-10
    assert out['n_modes'] == EL_M and out['rank1_level'] == 2.5
    cov = nf.propagating(ds.fundamental, 1.0, ell=20.0)
    out2 = modal.disk_field_csd(ds, dets, terms, sh, cov, [w], n_modes=EL_M)
    ref2 = KT@cov.matrix(w)@KT.conj().T
    e2 = _e(out2['S_y'][0], ref2)
    record_property('max_e', max(e, e2))
    assert e2 <= 1e-10, e2
    assert out2['rank1_factor'] is None


# ===========================================================================
# H. disk forms (G4b.1 and its references)
# ===========================================================================

G4B1_KAPPA = (0.05, 0.2, 0.2*(1+1j))
G4B1_R = np.array([5.0, 25.0, 50.0, 70.0])
G4B1_TOL = 1e-9
OFF_R = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 70.0])
OFF_T = np.array([0.0, 30.0, 75.0, 120.0, 210.0, 300.0])
OFF_SRC = (40.0, 30.0)


def off_points():
    r, t = np.meshgrid(OFF_R, OFF_T, indexing='ij')
    return r.ravel(), t.ravel()


def my_image(r, t, r0, t0):
    """(1/4 pi) ln[(R^4 - 2 R^2 r r0 cos d + r^2 r0^2)/(R^2 (r^2 + r0^2 - 2 r
    r0 cos d))], d = theta - theta0: the image formula in real arithmetic."""
    d = np.radians(np.asarray(t, dtype=float)-t0)
    r = np.asarray(r, dtype=float)
    num = R**4-2.0*R*R*r*r0*np.cos(d)+(r*r0)**2
    den = R*R*(r*r+r0*r0-2.0*r*r0*np.cos(d))
    return np.log(num/den)/(4.0*math.pi)


def test_laplace_green_is_the_image_formula():
    """disk_laplace_green against the image formula in real arithmetic at
    G4b.1's 48 points (source (40 cm, 30 degrees): a conj slip is visible)
    and at a source on the axis, within 1e-13 relative; zero on r = R; a
    point on the source refused."""
    r, t = off_points()
    g = modal.disk_laplace_green(r, t, *OFF_SRC, radius_cm=R)
    ref = my_image(r, t, *OFF_SRC)
    assert _e(g, ref) <= 1e-13
    g0 = modal.disk_laplace_green(r, t, 0.0, 0.0, radius_cm=R)
    assert _e(g0, np.log(R/r)/(2.0*math.pi)) <= 1e-13
    edge = modal.disk_laplace_green(np.full(5, R), np.linspace(0, 300, 5), *OFF_SRC,
                                    radius_cm=R)
    assert np.abs(edge).max() <= 1e-15
    with pytest.raises(ValueError):
        modal.disk_laplace_green(40.0, 30.0, *OFF_SRC, radius_cm=R)
    with pytest.raises(ValueError):
        modal.disk_laplace_green(80.0, 30.0, *OFF_SRC, radius_cm=R)


def my_centred(r, kappa):
    """(1/2 pi)[K0(k r) - K0(k R) I0(k r)/I0(k R)], unscaled scipy kv/iv."""
    k = complex(kappa)
    k = complex(np.sqrt(k*k))
    return (kv(0, k*r)-kv(0, k*R)*iv(0, k*r)/iv(0, k*R))/(2.0*math.pi)


def test_helmholtz_centred_closed_form():
    """disk_helmholtz_centred against the unscaled scipy closed form, within
    1e-13 relative, for G4b.1's kappa and radii and two more kappa (a
    near-resonant i j01/R + 1e-4 and -0.2 (same kappa^2)); r = 0 refused."""
    for kap in G4B1_KAPPA+(1j*J01/R+1e-4, -0.2):
        got = modal.disk_helmholtz_centred(G4B1_R, kap, radius_cm=R)
        ref = my_centred(G4B1_R, kap)
        assert _e(got, ref) <= 1e-13, kap
    with pytest.raises(ValueError):
        modal.disk_helmholtz_centred(np.array([0.0, 5.0]), 0.2, radius_cm=R)


def test_g4b1_centred_series(record_property):
    """G4b.1 (1), the gate at its settings: disk_helmholtz_series(r, 0, 0, 0,
    kappa, m_max = 0, n_max = 1e5) against disk_helmholtz_centred, e per
    kappa = max_r |s - c|/max_r |c| <= 1e-9 (tail bound 1.6e-12 absolute,
    restated here from the card's formula); also within 1e-9 of this
    file's closed form."""
    tail = 0.08*R*R*math.sqrt(2.0*R/(math.pi*5.0))*math.pi**-3.5*1e5**-2.5/5.0
    assert 1.5e-12 < tail < 1.7e-12
    w = 0.0
    for kap in G4B1_KAPPA:
        s = modal.disk_helmholtz_series(G4B1_R, 0.0, 0.0, 0.0, kap, radius_cm=R, m_max=0,
                                        n_max=100000)
        c = modal.disk_helmholtz_centred(G4B1_R, kap, radius_cm=R)
        e = _e(s, c)
        w = max(w, e)
        assert e <= G4B1_TOL, (kap, e)
        assert _e(s, my_centred(G4B1_R, kap)) <= G4B1_TOL
    record_property('max_e', w)


def off_axis_bound(n_max, m_max=200):
    """The card's tail bound of G4b.1 (2) at n_max (relative): m-tail (1/2
    pi) q^(m_max+1)/((m_max + 1)(1 - q)), q = 40/45, plus the n-tail per m
    [1/sin(pi |rho - rho0|/2) + 1/sin(pi (rho + rho0)/2)]/(pi^3 sqrt(rho
    rho0) n_max^2) at the worst point, coherent over m_max + 1 orders, over
    max|g|."""
    q = 40.0/45.0
    mt = q**(m_max+1)/((m_max+1)*(1.0-q))/(2.0*math.pi)
    r, t = off_points()
    rho, rho0 = r/R, OFF_SRC[0]/R
    nt = ((1.0/np.sin(math.pi*np.abs(rho-rho0)/2.0)+1.0/np.sin(math.pi*(rho+rho0)/2.0))
          / (math.pi**3*np.sqrt(rho*rho0)*n_max**2)).max()
    g = np.abs(my_image(r, t, *OFF_SRC)).max()
    return (mt+(m_max+1)*nt)/g, mt, nt


def test_off_axis_bound_restates_the_card():
    """The card's numbers: m-tail 3.8e-13, n-tail 6.8e-13 at the worst point
    (r = 35 cm), coherent 1.4e-10 absolute, 3.6e-10 relative (max|g| ~
    0.385), at n_max = 1e6."""
    rel, mt, nt = off_axis_bound(1e6)
    assert 3.7e-13 < mt < 3.9e-13
    assert 6.7e-13 < nt < 6.9e-13
    assert 1.3e-10 < 201*nt < 1.45e-10
    assert 3.5e-10 < rel < 3.7e-10


G4B1_NRED = 3000


def test_g4b1_off_axis_series_default(record_property):
    """G4b.1 (2), default subset: the gate's 48 points and m_max = 200 at
    n_max = 3000 (the gate's 1e6 is opt-in), e <= the card's tail bound
    scaled to that n_max (3.96e-5 relative; off_axis_bound)."""
    r, t = off_points()
    s = modal.disk_laplace_series(r, t, *OFF_SRC, radius_cm=R, m_max=200, n_max=G4B1_NRED)
    g = modal.disk_laplace_green(r, t, *OFF_SRC, radius_cm=R)
    e = _e(s, g)
    tol = off_axis_bound(G4B1_NRED)[0]
    record_property('e', e)
    record_property('bound', tol)
    assert 3.9e-5 < tol < 4.0e-5
    assert e <= tol, (e, tol)


@full_only
@pytest.mark.parametrize('n_max', (1000000, 500000), ids=('gate', 'reported'))
def test_g4b1_off_axis_series_full(n_max, record_property):
    """G4b.1 (2) at its settings (opt-in, about 30 min): m_max = 200, n_max =
    1e6, e <= 1e-9 (the bound 3.6e-10); reported: the same at n_max = 5e5
    (recorded; the bound is checked, not the gate)."""
    r, t = off_points()
    s = modal.disk_laplace_series(r, t, *OFF_SRC, radius_cm=R, m_max=200, n_max=n_max)
    g = modal.disk_laplace_green(r, t, *OFF_SRC, radius_cm=R)
    e = _e(s, g)
    record_property('e', e)
    assert e <= off_axis_bound(n_max)[0]
    if n_max == 1000000:
        assert e <= G4B1_TOL, e


def my_graf(r, t, r0, t0, kappa, m_cap=170, floor=0.0):
    """Dirichlet Green's function of -lap + kappa^2 on the disk by Graf's
    addition theorem: (1/2 pi)[K0(kappa rho) - sum_m eps_m cos(m (theta -
    theta0)) K_m(kappa R) I_m(kappa r) I_m(kappa r0)/I_m(kappa R)], the
    m sum (in scaled functions) until the radial factor (without the
    cosine, which vanishes at single orders) is below 1e-17 of the sum, or
    below the absolute floor, for 3 orders; Re kappa >= 0."""
    k = complex(kappa)
    k = complex(np.sqrt(k*k))
    r = np.asarray(r, dtype=float)
    d = np.radians(np.asarray(t, dtype=float)-t0)
    rho = np.sqrt(np.maximum(r*r+r0*r0-2.0*r*r0*np.cos(d), 0.0))
    free = kv(0, k*rho)
    reg = np.zeros(r.shape, dtype=complex)
    small = 0
    for m in range(m_cap+1):
        ex = np.exp(-k*R+abs(k.real)*(r+r0-R))
        rad = (kve(m, k*R)*ive(m, k*r)*ive(m, k*r0)/ive(m, k*R))*ex*(1.0 if m == 0 else 2.0)
        assert np.all(np.isfinite(rad)), m
        reg += rad*np.cos(m*d)
        if np.abs(rad).max() <= max(1e-17*np.abs(reg).max(), floor):
            small += 1
            if small >= 3:
                break
        else:
            small = 0
    else:
        raise AssertionError('Graf series did not converge')
    return (free-reg)/(2.0*math.pi)


GRAF_KAPPA = (0.05, 0.2*(1+1j), 1j*J01/R+1e-3, 0.7)


def test_my_graf_reduces_to_the_centred_form():
    """This file's Graf form at r0 = 0 is the centred closed form (1e-13)."""
    for kap in GRAF_KAPPA:
        ref = my_centred(G4B1_R, kap)
        got = my_graf(G4B1_R, np.zeros(4), 0.0, 0.0, kap)
        assert _e(got, ref) <= 1e-13, kap


def test_helmholtz_green_off_axis_vs_graf(record_property):
    """disk_helmholtz_green (azimuthal series of the per-order radial
    Green's function, m_max = 400) against this file's Graf form at G4b.1's
    48 points and the source (40 cm, 30 degrees), real, complex and
    near-resonant kappa: within 1e-12 relative."""
    r, t = off_points()
    w = 0.0
    for kap in GRAF_KAPPA:
        got = modal.disk_helmholtz_green(r, t, *OFF_SRC, kap, radius_cm=R, m_max=400)
        ref = my_graf(r, t, *OFF_SRC, kap)
        e = _e(got, ref)
        w = max(w, e)
        assert e <= 1e-12, (kap, e)
    record_property('max_e', w)


def test_disk_radial_green_per_order():
    """disk_radial_green (log-domain recurrences) against scaled scipy
    ive/kve per order m <= 60 (all finite there): I_m(k r<)[K_m(k r>) -
    K_m(k R) I_m(k r>)/I_m(k R)], r< and r> of (r, r0), within 1e-11 of
    each order's max."""
    r = np.array([3.0, 22.0, 39.0, 41.0, 58.0, 74.0])
    r0 = 40.0
    for kap in GRAF_KAPPA:
        k = complex(np.sqrt(complex(kap)**2))
        got = modal.disk_radial_green(60, r, r0, kap, radius_cm=R)
        rl, rg = np.minimum(r, r0), np.maximum(r, r0)
        for m in range(61):
            a = ive(m, k*rl)*kve(m, k*rg)*np.exp(abs(k.real)*rl-k*rg)
            b = (kve(m, k*R)*ive(m, k*rl)*ive(m, k*rg)/ive(m, k*R)
                 * np.exp(-k*R+abs(k.real)*(rl+rg-R)))
            ref = a-b
            assert np.abs(got[m]-ref).max() <= 1e-11*np.abs(ref).max(), (kap, m)


# ===========================================================================
# I. G4b.2: static-fuel swap identity
# ===========================================================================

G4B2_SRC = ((20.0, 0.0, 40.0), (60.0, 0.0, 65.0))
G4B2_OMEGA = (0.1, 10.0)
G4B2_TOL = 1e-6
G4B2_M = 25273


def gate_medium_1g(D=None):
    """msr_1g_flowing with sigma_a = nu_sigma_f - D ((j01/R)^2 + (pi/H)^2)
    (the card's family); D overridden for the D != 1 variant."""
    med, pre = p4a.material('msr_1g_flowing', D)
    Dv = float(med['D'])
    return dict(med, sigma_a=float(med['nu_sigma_f'])-Dv*((J01/R)**2+(math.pi/H)**2)), pre


def g4b2_points(src, reduced=False):
    r = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0])
    th = np.array([0.0, 45.0, 90.0, 135.0, 180.0])
    z = np.arange(10.0, 91.0, 10.0)
    Rg, Tg, Zg = np.meshgrid(r, th, z, indexing='ij')
    sel = np.abs(Zg-src[2]) >= 5.0
    pts = Rg[sel], Tg[sel], Zg[sel]
    assert np.all(np.abs(pts[0]-src[0]) >= 5.0)
    if reduced:
        return tuple(p[::13] for p in pts)
    return pts


def local_operator(med, pre, omega):
    """(G, G) A(omega) of the static fuel: -D lap phi + A phi = s; one group
    sigma_a + s/v - nu_sigma_f (1 - beta s/(lambda + s)); two groups
    [[sigma_a1 + sigma_r + s/v1 - f nsf1, -f nsf2], [-sigma_r, sigma_a2 +
    s/v2]], f = 1 - beta s/(lambda + s) (prompt and delayed born fast)."""
    G, Dg, sa, nsf, sc = p4a.groups_of(med)
    v = np.atleast_1d(np.asarray(med['v'], dtype=float))
    s = 1j*omega
    beta = float(np.atleast_1d(pre[0]['beta'])[0])
    lam = float(pre[0]['lambda'])
    f = 1.0-beta*s/(lam+s)
    if G == 1:
        return np.array([[sa[0]+s/v[0]-nsf[0]*f]])
    sr = sc[1, 0]
    return np.array([[sa[0]+sr+s/v[0]-f*nsf[0], -f*nsf[1]], [-sr, sa[1]+s/v[1]]])


def my_axial_route(med, pre, pts, src, omega):
    """R[i, g, h] = sum_q (2/H) sin sin V diag(g_k) V^-1 D^-1, D^-1 A + (q pi
    /H)^2 = V diag(kappa_k^2) V^-1, g_k this file's Graf form; q up to
    ceil(40 H/(pi rho_min)) (tail ~ e^-40)."""
    r, t, z = pts
    r0, t0, z0 = src
    Dg = p4a.groups_of(med)[1]
    A = local_operator(med, pre, omega)
    G = A.shape[0]
    d = np.radians(t-t0)
    rho = np.sqrt(r*r+r0*r0-2.0*r*r0*np.cos(d)).min()
    qmax = int(math.ceil(40.0*H/(math.pi*rho)))
    out = np.zeros((r.size, G, G), dtype=complex)
    Dinv = np.diag(1.0/Dg)
    floor = 0.0
    for q in range(1, qmax+1):
        chi = (2.0/H)*np.sin(q*math.pi*z/H)*math.sin(q*math.pi*z0/H)
        lam, V = np.linalg.eig(Dinv@A+(q*math.pi/H)**2*np.eye(G))
        Vi = np.linalg.inv(V)
        gk = np.array([my_graf(r, t, r0, t0, np.sqrt(complex(l)), floor=floor) for l in lam])
        if q == 1:
            floor = 1e-18*float(np.abs(gk).max())       # absolute: the q = 1 scale
        out += chi[:, None, None]*np.einsum('gk,kp,kh->pgh', V, gk, Vi@Dinv)
    return out


def my_g1(k, z, z0):
    """sinh(k z<) sinh(k (H - z>))/(k sinh(k H)) (unit D), overflow-free,
    Re k >= 0; k (M, 1), z (P,)."""
    a, b = np.minimum(z, z0)[None, :], (H-np.maximum(z, z0))[None, :]
    return (np.exp(k*(a+b-H))*(1.0-np.exp(-2.0*k*a))*(1.0-np.exp(-2.0*k*b))
            / (2.0*k*(1.0-np.exp(-2.0*k*H))))


def my_transverse_route(med, pre, pts, src, omega, M):
    """R = sum over the first M pairs of (psi_c psi_c + psi_s psi_s)(r, r0)
    times the pair's 1-D Green's matrix V diag(g1(sqrt(lam_k + B^2))) V^-1
    D^-1, D^-1 A = V diag(lam) V^-1 (the same V for every pair)."""
    r, t, z = pts
    r0, t0, z0 = src
    Dg = p4a.groups_of(med)[1]
    A = local_operator(med, pre, omega)
    G = A.shape[0]
    lam, V = np.linalg.eig(np.diag(1.0/Dg)@A)
    Vi = np.linalg.inv(V)@np.diag(1.0/Dg)
    pr = my_pairs(M)
    out = np.zeros((r.size, G, G), dtype=complex)
    for lo in range(0, M, 2000):
        m, j = pr['m'][lo:lo+2000], pr['j'][lo:lo+2000]
        pc = (my_psi(m[:, None], j[:, None], r[None, :], t[None, :])
              * my_psi(m, j, r0, t0)[:, None])
        ps = np.where((m > 0)[:, None],
                      my_psi(m[:, None], j[:, None], r[None, :], t[None, :], 'sin')
                      * my_psi(m, j, r0, t0, 'sin')[:, None], 0.0)
        tr = pc+ps                                                      # (m, P)
        B2 = (j/R)**2
        for kk in range(G):
            kq = np.sqrt(lam[kk]+B2+0j)[:, None]
            kq = np.where(kq.real < 0, -kq, kq)
            gz = my_g1(kq, z, z0)                                       # (m, P)
            s = np.sum(tr*gz, axis=0)
            out += s[:, None, None]*np.outer(V[:, kk], Vi[kk])[None]
    return out


def _sfg(med, pre, pts, src, w, route, **kw):
    return modal.disk_static_fuel_green(*pts, *src, w, radius_cm=R, height_cm=H,
                                        medium=med, precursors=pre, route=route, **kw)


def test_g4b2_static_green_vs_mpmath(record_property):
    """The fixture's mpmath values (1-G gate medium, source (20, 0, 40), four
    points, 0.1 and 10 rad/s, 30 digits) against this file's axial route
    (1e-12) and both module routes (1e-9: the transverse route at M(450)
    is opt-in in G4b.2's full test; here M(253) = 7979 pairs, whose tail
    bound at these points' |z - z0| >= 10 cm, e^(-253 x 10/75) (15 x 253 +
    225)/600, is 1.5e-14 absolute)."""
    fx = _fixture()['static_green']
    med, pre = gate_medium_1g()
    assert repr(med['sigma_a']) == fx['sigma_a_repr'] and fx['j01_double'] == J01
    src = tuple(fx['source'])
    assert modal.disk_modes(253.0)['n_pairs'] == 7979
    assert math.exp(-253.0*10.0/75.0)*(15*253.0+225.0)/600.0 < 2e-14
    wm = 0.0
    for w in G4B2_OMEGA:
        vals = [v for v in fx['values'] if v['omega'] == w]
        pts = tuple(np.array([v['point'][i] for v in vals]) for i in range(3))
        ref = np.array([complex(float(v['re']), float(v['im'])) for v in vals])
        mine = my_axial_route(med, pre, pts, src, w)[:, 0, 0]
        assert _e(mine, ref) <= 1e-12, (w, _e(mine, ref))
        ax = _sfg(med, pre, pts, src, w, 'axial', q_max=250, m_max=400)[:, 0, 0]
        tr = _sfg(med, pre, pts, src, w, 'transverse', n_modes=7979)[:, 0, 0]
        for x in (ax, tr):
            wm = max(wm, _e(x, ref))
            assert _e(x, ref) <= 1e-9, (w, _e(x, ref))
    record_property('max_e_module_vs_mpmath', wm)


G4B2_CASES = (('1G_gate', None), ('1G_D1.7', 1.7), ('2G', None))
G4B2_DEFAULT = (('1G_gate', None, G4B2_SRC[1], 0.1), ('1G_gate', None, G4B2_SRC[0], 10.0),
                ('1G_D1.7', 1.7, G4B2_SRC[0], 0.1), ('2G', None, G4B2_SRC[1], 10.0))
G4B2_DEFAULT_PAIRS, G4B2_DEFAULT_Q, G4B2_DEFAULT_MM = 2000, 80, 120


def _g4b2_medium(case, D):
    if case.startswith('1G'):
        return gate_medium_1g(D)
    return p4a.material('msr_2g_flowing')


def g4b2_far_points(src):
    """The gate's points with |r - r0| >= 15 cm and |z - z0| >= 15 cm, every
    4th: the axial route converges there at q_max = 80 (e^(-80 pi 15/100) =
    4e-17) and m_max = 120 ((45/60)^120 = 1e-15)."""
    r, t, z = g4b2_points(src)
    sel = (np.abs(r-src[0]) >= 15.0) & (np.abs(z-src[2]) >= 15.0)
    return r[sel][::4], t[sel][::4], z[sel][::4]


@pytest.mark.parametrize('case,D,src,w', G4B2_DEFAULT,
                         ids=[f'{c[0]}-r{c[2][0]:g}-{c[3]:g}' for c in G4B2_DEFAULT])
def test_g4b2_routes_vs_mine_default(case, D, src, w, record_property):
    """G4b.2, default subset (the gate's points >= 15 cm from the source in
    r and z, every 4th; one source and omega per case; every group pair):
    the module's axial route at q_max = 80, m_max = 120 (converged there)
    against this file's converged axial route within 1e-10, and the
    module's transverse route against this file's transverse route at the
    same 2000 pairs within 1e-11. The 1-G gate medium has D = 1, where a
    missing D^-1 is invisible: the D = 1.7 variant (its own critical
    family) and the 2-G medium see it. The gate itself (25273 pairs, q_max
    = 250, m_max = 400, every point) is opt-in."""
    med, pre = _g4b2_medium(case, D)
    pts = g4b2_far_points(src)
    assert 15 <= pts[0].size <= 60
    ax = _sfg(med, pre, pts, src, w, 'axial', q_max=G4B2_DEFAULT_Q, m_max=G4B2_DEFAULT_MM)
    mine = my_axial_route(med, pre, pts, src, w)
    tr = _sfg(med, pre, pts, src, w, 'transverse', n_modes=G4B2_DEFAULT_PAIRS)
    mt = my_transverse_route(med, pre, pts, src, w, G4B2_DEFAULT_PAIRS)
    G = ax.shape[1]
    wa = max(_e(ax[:, g, h], mine[:, g, h]) for g in range(G) for h in range(G))
    wt = max(_e(tr[:, g, h], mt[:, g, h]) for g in range(G) for h in range(G))
    record_property('max_e_axial_vs_mine', wa)
    record_property('max_e_transverse_vs_mine', wt)
    assert wa <= 1e-10, wa
    assert wt <= 1e-11, wt


@pytest.mark.parametrize('case,D', (('1G_D1.7', 1.7), ('2G', None)), ids=('1G_D1.7', '2G'))
def test_static_fuel_green_off_the_meridian(case, D):
    """A source off theta = 0 ((30 cm, 40 degrees, 55 cm); G4b.2's sources
    sit on it, where every sin mode vanishes at the source): the module's
    transverse route (600 pairs) against this file's at the same pairs
    within 1e-11, its axial route (q_max = 80, m_max = 120) against this
    file's converged Graf route within 1e-10, at points >= 15 cm away in r
    and z."""
    med, pre = _g4b2_medium(case, D)
    src = (30.0, 40.0, 55.0)
    r = np.array([5.0, 50.0, 60.0, 70.0])
    t = np.array([-100.0, 10.0, 75.0, 160.0])
    z = np.array([10.0, 25.0, 80.0, 90.0])
    pts = tuple(v.ravel() for v in np.meshgrid(r, t, z, indexing='ij'))
    tr = _sfg(med, pre, pts, src, 3.0, 'transverse', n_modes=600)
    mt = my_transverse_route(med, pre, pts, src, 3.0, 600)
    ax = _sfg(med, pre, pts, src, 3.0, 'axial', q_max=80, m_max=120)
    ma = my_axial_route(med, pre, pts, src, 3.0)
    G = tr.shape[1]
    for g in range(G):
        for h in range(G):
            assert _e(tr[:, g, h], mt[:, g, h]) <= 1e-11, (g, h)
            assert _e(ax[:, g, h], ma[:, g, h]) <= 1e-10, (g, h)


@full_only
@pytest.mark.parametrize('case', ('1G_gate', '2G'))
def test_g4b2_swap_identity_full(case, record_property):
    """G4b.2 at its settings (opt-in): transverse (M(450) = 25273 pairs)
    against axial (q_max = 250, m_max = 400) on the gate's points, e per
    (source, omega[, g, h]) = max_pts |T - A|/max_pts |A| <= 1e-6 for 1-G
    (the gate); 2-G reported (recorded) and checked against this file's
    axial route within 1e-6 (not a gate)."""
    med, pre = _g4b2_medium(case, None)
    worst = 0.0
    for src in G4B2_SRC:
        pts = g4b2_points(src)
        for w in G4B2_OMEGA:
            ax = _sfg(med, pre, pts, src, w, 'axial', q_max=250, m_max=400)
            tr = _sfg(med, pre, pts, src, w, 'transverse', n_modes=G4B2_M)
            mine = my_axial_route(med, pre, pts, src, w)
            G = ax.shape[1]
            for g in range(G):
                for h in range(G):
                    e = _e(tr[:, g, h], ax[:, g, h])
                    worst = max(worst, e)
                    if case == '1G_gate':
                        assert e <= G4B2_TOL, (src, w, e)
                    assert _e(ax[:, g, h], mine[:, g, h]) <= 1e-6
                    assert _e(tr[:, g, h], mine[:, g, h]) <= 1e-6
    record_property('max_e_swap', worst)


# ===========================================================================
# J. G4b.3: symmetry (both kernels)
# ===========================================================================

G4B3_N, G4B3_M = 128, 445
G4B3_TOL = 1e-12
MIRRORS = ((45.0, 315.0), (90.0, 270.0), (135.0, 225.0))


@functools.lru_cache(maxsize=None)
def _g4b3(name, loop):
    ds = disk_sys(name, loop, G4B3_N)
    srcs = []
    for tag, r0 in (('', 37.5), ('ax_', 0.0)):
        ch = modal.disk_channel(r0, 0.0, 1.0)
        srcs += [modal.disk_external_source(tag+'S1', ch, groups=0, z0_cm=50.0),
                 modal.DiskSource(tag+'S2', ch, modal.void_terms(ds))]
    dets = array_for(ds.G)
    out = modal.disk_kernel(ds, srcs, dets, OMEGA_5, n_modes=G4B3_M)
    assert out['n_modes'] == 445
    return out['K'], dets


def g4b3_e(name, loop):
    K, dets = _g4b3(name, loop)
    idx = {(d.groups, d.theta_deg, d.z_lo_cm): i for i, d in enumerate(dets)}
    keys = sorted({(d.groups, d.z_lo_cm) for d in dets}, key=str)
    em = ea = 0.0
    for gw, zl in keys:
        for f in range(K.shape[0]):
            for a, b in MIRRORS:
                ka, kb = K[f, idx[(gw, a, zl)], :2], K[f, idx[(gw, b, zl)], :2]
                em = max(em, float(np.abs(ka-kb).max()/np.abs(ka).max()))
            kE = K[f, idx[(gw, 0.0, zl)], 2:]
            for a in range(1, 8):
                ka = K[f, idx[(gw, 45.0*a, zl)], 2:]
                ea = max(ea, float(np.abs(ka-kE).max()/np.abs(kE).max()))
    return em, ea


@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g4b3_mirror_and_axis_symmetry(c, record_property):
    """G4b.3 at its settings (the gate; both kernels): n = 128, M(60) = 445
    pairs, Omega_5, Kummer, adjoint; sources on the channel (1 cm, theta0
    = 0) at r0 = 37.5 cm (S1 the external box at z0 = 50, S2 the void
    element, uniform in z) and on the axis (r0 = 0); the array. Mirror
    pairs (45, 315), (90, 270), (135, 225) per (z_k, weights, omega): e =
    max_s |K(t) - K(-t)|/max_s |K(t)| <= 1e-12; axis: the 8 azimuths
    against E, <= 1e-12."""
    em, ea = g4b3_e(*c)
    record_property('max_e_mirror', em)
    record_property('max_e_axis', ea)
    assert em <= G4B3_TOL, em
    assert ea <= G4B3_TOL, ea


# ===========================================================================
# K. G4b.4: FV per pair against the exact point-source routes
# ===========================================================================

G4B4_N, G4B4_M, G4B4_TOL = 1024, 1790, 2e-2
G4B4_DEFAULT = ((('msr_1g_flowing', 8.0), 0.1), (('msr_1g_flowing', None), 1000.0),
                (('msr_2g_flowing', 8.0), 1000.0), (('msr_2g_flowing', None), 0.1))
G4B4_DEFAULT_M = 30


def g4b4_e(name, loop, omega, M):
    ds = disk_sys(name, loop, G4B4_N)
    ch = modal.disk_channel(37.5, 0.0, 1.0)
    srcs = [modal.disk_external_source(f'h{h}', ch, groups=h, z0_cm=50.0)
            for h in range(ds.G)]
    dets = array_for(ds.G)
    fv = modal.disk_kernel(ds, srcs, dets, [omega], n_modes=M)['K']
    ex = modal.disk_exact_kernel(ds, srcs, dets, [omega], n_modes=M, n_quad=32)['K']
    return float((np.abs(fv-ex)/np.abs(ex)).max())


@pytest.mark.parametrize('c,omega', G4B4_DEFAULT, ids=[f'{_tid(c)}-{w:g}'
                                                      for c, w in G4B4_DEFAULT])
def test_g4b4_fv_vs_exact_default(c, omega, record_property):
    """G4b.4, default subset: n = 1024 (the gate's mesh), the four
    configurations each at one end of Omega_A3, 30 pairs in both routes
    (M(16); the gate's 1790 opt-in), the channel source at (37.5 cm, 0, 1 cm), box
    at z0 = 50 (cell centre for the exact route); 2-G h = 0 and 1. e per
    (source, detector) = |K_FV - K_ex|/|K_ex| <= 2e-2."""
    e = g4b4_e(*c, omega, G4B4_DEFAULT_M)
    record_property('max_e', e)
    assert e <= G4B4_TOL, e


@full_only
@pytest.mark.parametrize('omega', OMEGA_A3, ids=[f'{w:.4g}' for w in OMEGA_A3])
@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g4b4_fv_vs_exact_full(c, omega, record_property):
    """G4b.4 at its settings (opt-in; about 3 h serial on owl): C4 x Omega_A3,
    1790 pairs in both routes, e <= 2e-2 per (config, source, detector,
    omega)."""
    e = g4b4_e(*c, omega, G4B4_M)
    record_property('max_e', e)
    assert e <= G4B4_TOL, e


# ===========================================================================
# L. G4b.5: per-pair checks of the channel void at l = inf
# ===========================================================================

G4B5_N, G4B5_TOL = 1024, 2e-2
G4B5_VOID0_GATED = (0.1, 0.3, 0.8)


def g4b5_terms(ds, kind):
    if kind == 'void0':
        return modal.void_terms(ds, c_a=1.0, c_f=1.0, c_r=0.0)
    return modal.void_terms(ds, c_a=1.0, c_f=0.0, c_r=0.0)


def g4b5_rows(ds):
    """The 6 axial rows x weight sets (the transverse factor cancels in e)."""
    arr = array_for(ds.G)
    rows = modal.disk_axial_rows(ds, arr)
    u = np.unique(rows, axis=0)
    assert u.shape[0] == 6*(1 if ds.G == 1 else 2)
    return u


def physical_terms(ds, terms):
    """Relative absorption as 1/cm of the PHYSICAL sigma_a (weights w_g
    sigma_a,g); relative fission on the scaled nu_sigma_f unchanged."""
    sa = ds.physical('sigma_a')
    out = []
    for t in terms:
        if t.kind == 'absorption' and t.unit == ns.RELATIVE:
            w = p4a.my_weights(t.groups, ds.G)*sa
            out.append(ns.Term('absorption', ns.uniform(), tuple(float(v) for v in w),
                               ns.CROSS_SECTION_UNIT, t.coefficient))
        else:
            out.append(t)
    return out


def g4b5_e(name, loop, kind, omega, pairs):
    """e per (row, pair) for the pairs given ((m, n) list): (0, 1) against
    propagating_reference_cell_averages of the physical forcing, k =
    omega/u; others against steady_source_cell_averages driven by the FV
    route's own per-cell source. Returns {pair: e (rows,)}."""
    ds = disk_sys(name, loop, G4B5_N)
    fund = ds.fundamental
    terms = g4b5_terms(ds, kind)
    cov = nf.propagating(fund, 1.0)
    bn, bc = modal.disk_propagating_source(ds, terms, cov, omega)
    rows = g4b5_rows(ds)
    G, n = ds.G, ds.n
    b = np.concatenate([bn.ravel(), bc.ravel()])
    out = {}
    for m, nn in pairs:
        sysp = ds.mode_system(m, nn)
        x = splu(nf.system_block(sysp, omega).tocsc()).solve(b)
        y_fv = rows@x[:G*n]
        if (m, nn) == (0, 1):
            ref = flowing.propagating_reference_cell_averages(
                fund.medium, list(fund.precursors), fund.mesh, omega, fund.loop_time_s,
                fund.return_fraction, nf._exact_forcing(fund, physical_terms(ds, terms)),
                k=omega/float(fund.u), sigma_a=fund.medium['sigma_a'],
                left=fund.faces[0], right=fund.faces[1])
            phi = np.atleast_2d(ref['phi'])
        else:
            phi, _ = flowing.steady_source_cell_averages(
                sysp.medium, list(fund.precursors), H, fund.loop_time_s,
                fund.return_fraction, fund.mesh, source_n=bn, omega=omega,
                left=fund.faces[0], right=fund.faces[1], source_c=list(bc))
            phi = np.atleast_2d(phi)
        y_ref = rows@phi.ravel()
        out[(m, nn)] = np.abs(y_fv-y_ref)/np.abs(y_ref)
    return out


def g4b5_pairs():
    pr = my_pairs(28)
    assert pr['j'][-1] <= 15.0 < pr['j_next']
    return [(int(m), int(n)) for m, n in zip(pr['m'], pr['n'])]


G4B5_DEFAULT = ((('msr_1g_flowing', 8.0), 'void0', 0.8), (('msr_1g_flowing', 8.0), 'abs', 30.0),
                (('msr_2g_flowing', None), 'void0', 0.1), (('msr_2g_flowing', None), 'abs', 3.0))


@pytest.mark.parametrize('c,kind,omega', G4B5_DEFAULT,
                         ids=[f'{_tid(c)}-{k}-{w:g}' for c, k, w in G4B5_DEFAULT])
def test_g4b5_per_pair_default(c, kind, omega, record_property):
    """G4b.5, default subset (gated parts only): n = 1024, the fundamental
    (0, 1) against the exact propagating reference and five pairs with
    j_mn <= 15 ((1, 1), (2, 1), (0, 2), (4, 2) and the 28th, the last below
    15) against steady_source_cell_averages on their own per-cell source;
    e <= 2e-2 per (pair, row)."""
    pairs = g4b5_pairs()
    sel = [(0, 1), (1, 1), (2, 1), (0, 2), (4, 2), pairs[-1]]
    assert set(sel) <= set(pairs)
    res = g4b5_e(*c, kind, omega, sel)
    w = max(float(v.max()) for v in res.values())
    record_property('max_e', w)
    assert w <= G4B5_TOL, {k: float(v.max()) for k, v in res.items()}


@full_only
@pytest.mark.parametrize('omega', OMEGA_P, ids=[f'{w:g}' for w in OMEGA_P])
@pytest.mark.parametrize('kind', ('void0', 'abs'))
@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g4b5_per_pair_full(c, kind, omega, record_property):
    """G4b.5 at its settings (opt-in): C4, the 28 pairs with j_mn <= 15, the
    6 axial rows x weight sets; void0 gated on {0.1, 0.3, 0.8} rad/s, abs on
    Omega_P; void0 at 3 and 30 rad/s reported (recorded, not asserted;
    owner, 2026-10-20)."""
    res = g4b5_e(*c, kind, omega, g4b5_pairs())
    w = max(float(v.max()) for v in res.values())
    record_property('max_e', w)
    if kind == 'abs' or omega in G4B5_VOID0_GATED:
        assert w <= G4B5_TOL, {k: float(v.max()) for k, v in res.items()}


# ===========================================================================
# M. G4b.6: convergence in pairs (recorded FAILED for the window sources)
# ===========================================================================

G4B6_N, G4B6_TOL = 256, 1e-5
G4B6_CUTS = tuple(16.0*2.0**(k/2.0) for k in range(10))
G4B6_M = (30, 62, 125, 252, 506, 1017, 2037, 4079, 8164, 16353)


def g4b6_sources(ds):
    ch = modal.disk_channel(37.5, 0.0, 1.0)
    G = ds.G
    out = [modal.disk_external_source(f'box{h}', ch, groups=h, z0_cm=50.0) for h in range(G)]
    out.append(modal.DiskSource('abs', ch, (ns.Term('absorption', ns.window(45.0, 55.0),
                                                     tuple([1.0]*G), ns.RELATIVE, 1.0),)))
    out.append(modal.disk_external_source('src', ch, groups=0, shape_z=ns.window(45.0, 55.0)))
    return out


def g4b6_run(name, loop, omegas, patches=None, n_modes=G4B6_M[-1]):
    """K at M_0..M_k = n_modes and the steps e between them (k, F, D, S);
    the defaults (every patch, n_modes = M_9) give e_0..e_8 (9, F, D, S)."""
    ds = disk_sys(name, loop, G4B6_N)
    srcs, dets = g4b6_sources(ds), array_for(ds.G)
    if patches is not None:
        dets = tuple(d for d in dets if d.name in patches)
        assert len(dets) == len(patches), patches
    ms = [m for m in G4B6_M if m <= n_modes]
    assert ms[-1] == n_modes, n_modes
    out = modal.disk_kernel(ds, srcs, dets, omegas, n_modes=n_modes, checkpoints=ms[:-1])
    Kc = np.concatenate([out['K_checkpoints'], out['K'][None]], axis=0)
    e = np.abs(Kc[1:]-Kc[:-1])/np.abs(Kc[1:])
    return e, [s.name for s in srcs], [d.name for d in dets]


def m_req(e):
    """M_req per (detector, source) from e (9, F, D, S): the smallest M_k (k
    <= 8) with e_k' <= 1e-5 for every k' in [k, 8] and every omega; None
    where none exists (the strict rule of G4a.6)."""
    ok = np.all(e <= G4B6_TOL, axis=1)                                 # (9, D, S)
    out = np.full(ok.shape[1:], None, dtype=object)
    for d in range(ok.shape[1]):
        for s in range(ok.shape[2]):
            for k in range(9):
                if np.all(ok[k:, d, s]):
                    out[d, s] = G4B6_M[k]
                    break
    return out


def test_g4b6_cuts_give_the_card_counts():
    """The cuts c_k = 16 2^(k/2) give M_k = 30, 62, ..., 8164 (k <= 8, <=
    8192), M_9 = 16353 pairs."""
    assert tuple(modal.disk_modes(c)['n_pairs'] for c in G4B6_CUTS) == G4B6_M
    assert G4B6_M[8] <= 8192 < G4B6_M[9]


def test_m_req_is_strict():
    """M_req takes the first k from which every later e stays within 1e-5 at
    every omega; a single excursion at k = 8 leaves none."""
    e = np.full((9, 2, 1, 1), 1e-6)
    e[2, 1, 0, 0] = 1e-4
    assert m_req(e)[0, 0] == G4B6_M[3]
    e[8, 0, 0, 0] = 2e-5
    assert m_req(e)[0, 0] is None
    e = np.full((9, 1, 1, 1), 1e-6)
    assert m_req(e)[0, 0] == G4B6_M[0]


G4B6_SUBSET = ('msr_1g_flowing', 8.0, 1000.0)
G4B6_QUICK_PATCH, G4B6_QUICK_M = 'W_z3', G4B6_M[6]


def test_g4b6_window_lags_the_box_default(record_property):
    """G4b.6, the default tier's qualitative check (about 10 s): the 1-G
    loop configuration at 1000 rad/s, the W_z3 patch alone, the steps
    e_0..e_5 to M_6 = 2037 pairs. The last step (1017 -> 2037) of both
    window sources (relative absorption and external, on [45, 55] cm,
    0.83 cm from the patch) is above 1e3 x the 1e-5 tolerance (0.4180,
    0.4191), and 10 x or more (35 x) that of the box source at z0 = 50 cm,
    5.83 cm from the patch (0.01196). This is the picture of the recorded
    failure at a small pair count, not the failure itself: that the window
    sources still miss 1e-5 at the 8192-pair cap is pinned in the opt-in
    tier (test_g4b6_recorded_failure_one_config, 16353 pairs, and
    test_g4b6_recorded_failure_full)."""
    name, loop, w = G4B6_SUBSET
    e, srcs, dets = g4b6_run(name, loop, [w], patches=(G4B6_QUICK_PATCH,),
                             n_modes=G4B6_QUICK_M)
    assert e.shape == (6, 1, 1, len(srcs)) and dets == [G4B6_QUICK_PATCH]
    last = {s: float(e[-1, 0, 0, i]) for i, s in enumerate(srcs)}
    for k, v in last.items():
        record_property(f'e5_{k}', v)
    assert set(last) == {'box0', 'abs', 'src'}
    for s in ('abs', 'src'):
        assert last[s] >= 1e3*G4B6_TOL, (s, last)
        assert last['box0']*10.0 <= last[s], (s, last)


def my_pair_terms(fund, med3d, sources, detectors, w, M, idx):
    """This file's per-pair K_mn and K_mn^(0) (P, D, S) at one omega for the
    pair indices idx of the first M pairs (forward solves of the pair
    blocks built here; the factors of my_kernel, which loops over all M)."""
    G, n = fund.G, fund.n
    Dg = p4a.groups_of(med3d)[1]
    rows = np.array([my_row(fund, med3d, d) for d in detectors])
    y0 = np.array([my_y0(fund, med3d, d) for d in detectors])
    flat = my_flat(sources)
    cross = [is_cross(f[1]) for f in flat]
    pr = my_pairs(M)
    idx = np.asarray(idx)
    m, nn, j = pr['m'][idx], pr['n'][idx], pr['j'][idx]
    Tc, Ts = (np.array(v) for v in zip(*[my_T(d, m, j) for d in detectors]))   # (D, P)
    cw = [my_c(f[3], m, j, x) for f, x in zip(flat, cross)]
    B = np.column_stack([p4a.my_forcing(fund, med3d, f[1], f[2], w) for f in flat])
    L = np.zeros((len(detectors), len(flat)), dtype=complex)
    for g in range(G):
        L += rows[:, g*n:(g+1)*n]@B[g*n:(g+1)*n]/Dg[g]
    fac = np.array([p4a.my_factor(d, v, w) for d, v in zip(detectors, y0)])[:, None]
    Kp = np.zeros((idx.size, len(detectors), len(sources)), dtype=complex)
    K0p = np.zeros_like(Kp)
    for i in range(idx.size):
        sysp = fund if (m[i], nn[i]) == (0, 1) else my_pair_system(fund, med3d, j[i])
        Q = rows@splu(nf.system_block(sysp, w).tocsc()).solve(B)[:G*n]
        for t, f in enumerate(flat):
            Fdt = Tc[:, i]*cw[t][0][i]+Ts[:, i]*cw[t][1][i]
            Kp[i, :, f[0]] += Fdt*Q[:, t]
            K0p[i, :, f[0]] += Fdt*L[:, t]/(j[i]/R)**2
    return Kp*fac[None], K0p*fac[None]


PAST_CAP_N, PAST_CAP_M, PAST_CAP_CPS = 8, 8250, (8192, 2000)
PAST_CAP_Z_OWN = 40.0


def test_disk_kernel_sums_every_pair_past_the_cap(record_property):
    """REV-8349c55-01 and REV-16db15b-01: the pair loop of disk_kernel runs
    over every pair past the 8192-pair cap of G4b.6, the Kummer subtraction
    included (default tier, about 20 s; the opt-in pin
    test_g4b6_recorded_failure_one_config sees the loop too, in about 3
    min). The 1-G loop configuration with D = 1.7 (CONS[0]) at n = 8 cells,
    the W_z3 patch, 1000 rad/s, M = 8250 pairs (j_last = 257.27),
    checkpoints at 2000 and 8192 (given unsorted), and two external box
    sources on the channel (37.5 cm, 0) in one call:

    * box0, the box source of G4b.6 (z0 = 50 cm, cell [50, 62.5] cm). It
      shares no cell with the patch window [39.17, 44.17] cm, so its Kummer
      local term is exactly 0 and its sums are plain pair sums;
    * box_own (z0 = 40 cm), in the patch's own cell [37.5, 50] cm
      (point_in_z_own_cell). Its local term K_local is at least |K| (computed
      8.95 x), and past 8192 pairs the pair terms and their local parts each
      sum to at least 100 x the tail (computed 1053 and 1054 x), so the
      tail is their difference.

    Per source, box0 first:

    * |K - K_2000| / max|K| lies in [1e-4, 1e-1] (computed 2.24e-3, box_own
      3.91e-3) and |K - K_8192| / max|K| in [1e-6, 1e-2] (computed 1.13e-4,
      box_own 1.97e-4): a pair loop stopped at 2000 pairs (the verifier's
      VN05) gives exactly 0 for the first, one stopped at 8192 (MD3)
      exactly 0 for the second, both at box0. These come first and read
      only K and the checkpoints such a loop still stores, so those kills
      do not depend on unset memory. A Kummer subtraction skipped past 2037
      pairs (the verifier's VN10) leaves box0 unchanged and puts box_own's
      |K - K_2000| at 0.62 (bound 1e-1) and its tail at 0.12 (bound 1e-2);
    * the tail K - K_8192 equals this file's sum of the 58 pair terms
      K_mn - K_mn^(0) past 8192 (forward solves and local parts built here)
      within 1e-9 of its max (computed 3.0e-12, box_own 1.45e-11; a loop
      stopped at 8220 gives 0.30 at box0, a subtraction skipped past 2037
      pairs 1054 at box_own);
    * K - K_8192 and K_8192 - K_2000 are the sums of the kept pair terms
      (keep_modes) over the same pairs within 1e-12 of max(|K|, |K_local|)
      (computed 3.4e-16 and 3.2e-15 of max|K| at box0, 3.2e-16 and 6.2e-15
      of |K_local| at box_own), and every pair's backward error is below
      1e-12 (computed at most 5.9e-16)."""
    c = CONS[0]
    ds = disk_sys(c[0], c[1], PAST_CAP_N, *c[2:])
    fund, med3d, _ = my_fundamental(c[0], c[1], PAST_CAP_N, *c[2:])
    src = g4b6_sources(ds)[:1]
    src.append(modal.disk_external_source('box_own', src[0].shape, groups=0,
                                          z0_cm=PAST_CAP_Z_OWN))
    dets = tuple(d for d in array_for(1) if d.name == G4B6_QUICK_PATCH)
    assert [s.name for s in src] == ['box0', 'box_own'] and len(dets) == 1
    w = G4B6_SUBSET[2]
    M = PAST_CAP_M
    out = modal.disk_kernel(ds, src, dets, [w], n_modes=M, checkpoints=list(PAST_CAP_CPS),
                            keep_modes=True)
    assert out['n_modes'] == M and out['checkpoints'] == [2000, 8192]
    assert out['point_in_z_own_cell'].tolist() == [[False, True]]
    K, K0 = out['K'][0], out['K_local'][0]
    assert not np.any(K0[:, 0])
    K2, K8 = out['K_checkpoints'][:, 0]
    sc = np.abs(K).max(axis=0)
    loc = float(np.abs(K0[:, 1]).max()/sc[1])
    record_property('local_over_K_own', loc)
    assert loc >= 1.0, loc
    tag = ('', '_own')
    for s in range(2):
        e_from2 = float(np.abs(K[:, s]-K2[:, s]).max()/sc[s])
        record_property(f'e_from2000{tag[s]}', e_from2)
        assert 1e-4 <= e_from2 <= 1e-1, (src[s].name, e_from2)
        e_tail = float(np.abs(K[:, s]-K8[:, s]).max()/sc[s])
        record_property(f'e_tail{tag[s]}', e_tail)
        assert 1e-6 <= e_tail <= 1e-2, (src[s].name, e_tail)
    tail = K-K8
    kp, k0p = my_pair_terms(fund, med3d, src, dets, w, M, np.arange(8192, M))
    assert not np.any(k0p[..., 0])
    ref = (kp-k0p).sum(axis=0)
    canc = float(np.abs(k0p[..., 1].sum(axis=0)).max()/np.abs(ref[:, 1]).max())
    record_property('tail_local_over_tail_own', canc)
    assert canc >= 100.0, canc
    for s in range(2):
        e_ref = float(np.abs(tail[:, s]-ref[:, s]).max()/np.abs(ref[:, s]).max())
        record_property(f'e_tail_vs_mine{tag[s]}', e_ref)
        assert e_ref <= 1e-9, (src[s].name, e_ref)
    P = out['K_modes'][0]-out['K_local_modes'][0]
    for s in range(2):
        sl = max(float(sc[s]), float(np.abs(K0[:, s]).max()))
        id_tail = float(np.abs(tail[:, s]-P[8192:, :, s].sum(axis=0)).max()/sl)
        id_mid = float(np.abs(K8[:, s]-K2[:, s]-P[2000:8192, :, s].sum(axis=0)).max()/sl)
        record_property(f'id_tail{tag[s]}', id_tail)
        record_property(f'id_mid{tag[s]}', id_mid)
        assert id_tail <= 1e-12 and id_mid <= 1e-12, (src[s].name, id_tail, id_mid)
    be = out['backward_error']
    record_property('backward_error_max', float(np.max(be)))
    assert be.shape == (1, M) and np.all(be < 1e-12), float(np.max(be))


@full_only
def test_g4b6_recorded_failure_one_config(record_property):
    """G4b.6, one configuration (opt-in, about 3 min; in the default tier
    until REV-923f47b-01): the 1-G loop configuration at 1000 rad/s alone
    (the gate is all 4 x 17: test_g4b6_recorded_failure_full), the run to
    M_9 = 16353 pairs. The box source converges at every patch (M_req
    exists); the window sources (relative absorption and external, on
    [45, 55] cm) do NOT converge by the cap at some z3/z4 patch (e_8 above
    1e-5 by a factor >= 10 here), and every non-converged (source, patch)
    is a window source at a z3 or z4 patch. The worst window e_8 is the
    recorded 1.74e-3 (1.7405e-3), held within [1.2e-3, 2.5e-3]: a pair sum
    stopped at 8192 pairs gives 5.6e-4 (MD3; the default tier kills it in
    test_disk_kernel_sums_every_pair_past_the_cap). This pins the recorded
    failure; it does not claim convergence of the window sources by the
    cap, nor anything beyond 16353 pairs."""
    name, loop, w = G4B6_SUBSET
    e, srcs, dets = g4b6_run(name, loop, [w])
    mr = m_req(e)
    box = [i for i, s in enumerate(srcs) if s.startswith('box')]
    win = [i for i, s in enumerate(srcs) if not s.startswith('box')]
    assert all(mr[d, s] is not None for d in range(len(dets)) for s in box)
    bad = {(srcs[s], dets[d]) for d in range(len(dets)) for s in range(len(srcs))
           if mr[d, s] is None}
    assert bad, 'G4b.6 is recorded failed: some window source must stay unconverged'
    assert all(s in ('abs', 'src') and d.endswith(('_z3', '_z4')) for s, d in bad), bad
    for s in win:
        assert any((srcs[s], d) in bad for d in dets), srcs[s]
    worst = float(e[8][:, :, win].max())
    record_property('e8_worst_window', worst)
    record_property('e8_worst_box', float(e[8][:, :, box].max()))
    record_property('n_unconverged', len(bad))
    assert worst >= 10*G4B6_TOL, worst
    assert 1.2e-3 <= worst <= 2.5e-3, worst


@full_only
@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g4b6_recorded_failure_full(c, record_property):
    """G4b.6 at its settings (opt-in, about 1 h per configuration): n = 256,
    Omega_A3, the run to 16353 pairs. Pinned as recorded (owner,
    post-results): the box source converges at every patch; in every
    configuration some window source at a z3/z4 patch has no M_req (the
    gate fails), and only window sources at z3/z4 patches fail. M_req of
    the box recorded. Nothing is claimed beyond 16353 pairs."""
    e, srcs, dets = g4b6_run(*c, list(OMEGA_A3))
    mr = m_req(e)
    box = [i for i, s in enumerate(srcs) if s.startswith('box')]
    assert all(mr[d, s] is not None for d in range(len(dets)) for s in box)
    bad = {(srcs[s], dets[d]) for d in range(len(dets)) for s in range(len(srcs))
           if mr[d, s] is None}
    assert bad
    assert all(s in ('abs', 'src') and d.endswith(('_z3', '_z4')) for s, d in bad), bad
    record_property('box_m_req_max', max(mr[d, s] for d in range(len(dets)) for s in box))
    record_property('n_unconverged', len(bad))
    record_property('e8_worst_window', float(e[8][..., [i for i in range(len(srcs))
                                                       if i not in box]].max()))


# ===========================================================================
# N. refusals
# ===========================================================================

def test_refusals():
    """Input checks of the disk API (ValueError)."""
    ds = disk_sys('msr_1g_flowing', 8.0, 24, 1.7)
    with pytest.raises(ValueError):
        modal.DiskShape('ring', 1.0)
    with pytest.raises(ValueError):
        modal.disk_point(-1.0)
    with pytest.raises(ValueError):
        modal.DiskShape('point', 1.0, 0.0, 2.0)
    with pytest.raises(ValueError):
        modal.DiskShape('channel', 1.0, 0.0, None)
    with pytest.raises(ValueError):
        modal.disk_source_weights(R, modal.disk_channel(74.5, 0.0, 1.0), [0], [J01],
                                  cross_section=False)
    with pytest.raises(ValueError):
        modal.DiskPatchDetector('x', 0.0, 361.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        modal.DiskPatchDetector('x', 0.0, 10.0, 5.0, 5.0)
    with pytest.raises(ValueError):
        modal.DiskPatchDetector('x', 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match='required'):
        modal.DiskPatchDetector('x', 0.0, 10.0, 0.0, 1.0).group_weights(2)
    with pytest.raises(ValueError):
        modal.disk_psi(0, J01, 1.0, 0.0, R, 'sin')
    with pytest.raises(ValueError):
        modal.disk_psi(0, J01, 1.0, 0.0, R, 'tan')
    with pytest.raises(ValueError):
        modal.disk_external_source('s', modal.disk_point(1.0), shape_z=ns.window(1.0, 2.0),
                                   z0_cm=1.0)
    arr = modal.memo_array(H)[:2]
    src = [modal.disk_external_source('s', modal.disk_point(10.0))]
    with pytest.raises(ValueError, match='z0_cm'):
        modal.disk_exact_kernel(ds, src, arr, [1.0], n_modes=2)
    with pytest.raises(ValueError):
        modal.disk_kernel(ds, src, arr, [1.0], n_modes=3, method='lu')
    with pytest.raises(ValueError):
        modal.disk_kernel(ds, src, [arr[0], arr[0]], [1.0], n_modes=3)
    with pytest.raises(ValueError):
        modal.disk_kernel(ds, src+src, arr, [1.0], n_modes=3)
    with pytest.raises(ValueError):
        modal.disk_kernel(ds, src, arr, [1.0], n_modes=3, checkpoints=[4])
    med, pre = gate_medium_1g()
    with pytest.raises(ValueError):
        modal.disk_static_fuel_green(10.0, 0.0, 50.0, 20.0, 0.0, 40.0, 1.0, radius_cm=R,
                                     height_cm=H, medium=med, precursors=pre, route='radial')
    with pytest.raises(ValueError):
        modal.disk_static_fuel_green(10.0, 0.0, 50.0, 20.0, 0.0, 40.0, 1.0, radius_cm=R,
                                     height_cm=H, medium=med, precursors=pre)
    with pytest.raises(ValueError):
        modal.disk_static_fuel_green(10.0, 0.0, 50.0, 20.0, 0.0, 40.0, 1.0, radius_cm=R,
                                     height_cm=H, medium=med, precursors=pre, route='axial',
                                     q_max=10)
    with pytest.raises(ValueError):
        modal.disk_system(R, slab_1d(H, 8), *p4a.material('msr_1g_flowing'), 8.0,
                          verified_band_rad_s=BAND, left='vacuum')
