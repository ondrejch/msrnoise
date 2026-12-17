"""Gates G4a.1-G4a.7 of card TASK-20261012-03 P4a (separable 2-D x-z
rectangle by transverse modes, msrnoise.modal; spec M5), with the owner's
post-results decisions of 2026-10-18 (card execution record, "P4a
implemented"):

* G4a.1: patches under the adjoint method are gated against a
  high-precision solve of the same FV system within C kappa_1 eps, C = 10
  (the AGENTS.md near-pole rule); every other detector, and the forward
  route, keeps e <= 1e-13 against the 1-D noise_field result. Original:
  every route and detector within 1e-13 of the 1-D result (recorded, not
  asserted: the adjoint patches miss it, 1.7e-13 at n = 256 here, 1.5e-12
  in the implementer's record).
* G4a.6: point-in-z sources read on their own axial line leave the set (M5's
  domain statement: point sources only away from their coordinate lines).
  Original: the full fixed set (an in-core reading of the box source in its
  own cell needs M = 2048).

References, derived here from the card and M5 and not read from the code
under test or from the implementer's drivers:

* the transverse basis, weights and factors: psi_p, B_p^2, c_p by
  antiderivatives (product to sum), T_p (point, window average, -d_n psi_p
  at each face), the Kummer factor S(d, t) from the Dirichlet Green's
  function x_<(W - x_>)/W integrated by antiderivatives, and its series;
* the critical rectangle (M5): flowing.critical_nu_sigma_f on the 1-D
  problem with sigma_a + D B_1^2, checked independently by
  flowing.critical_sigma_a; the axial systems of every mode built here
  (noise_sim.NoiseSystem with sigma_a,g + D_g B_p^2 and phi0_z);
* the FV kernel as the modal sum of forward solves of each mode's block,
  the Kummer local terms built from the neutron forcing, the
  normalization y0 = T_1 r phi0_z and the electronics written here; the
  fundamental's solve also at 50 digits (tests/test_noise_field_p1.py's
  decimal solver) for the near-pole rule, kappa_1 from the dense inverse
  (p1.kappa_1);
* G4a.1: noise_field.kernel of the fundamental with the 1-D detectors (a
  patch: the window with weights w_g D_g, times its length) and the
  50-digit solution with the patch rows in decimal;
* G4a.2: this file's static-fuel closed forms (1-G: sinh(k z<) sinh(k (L
  - z>))/(D k sinh(k L)) in an overflow-free form; 2-G: the
  eigen-decomposition of D^-1 A, A the local 2 x 2 operator) and the test
  author's own mpmath series (tests/fixtures/make_modal_p4a_references.py,
  40 digits, run with the system python3 + mpmath 1.2.1, outside the venv;
  this module imports no mpmath):
  case A the toy W = H = 100 cm, D = 1, source (30, 40), 1 rad/s; case B
  W = 70 cm, D = 1.7, source (21, 40), 10 rad/s;
* the exact route: flowing.point_source_response per mode at the box
  cell's centre, the detector intervals by 48-node Gauss-Legendre split at
  the source; fv_green: noise_field.green_map per mode; the element kernel
  by per-cell forward solves (fundamental at 50 digits).

Metrics: e(x, ref) = max|x - ref| / max|ref| (abs-max denominators), per
detector over the sources at each omega (kernels), per group pair over the
points (Green's matrices), per detector over the cells (element kernels).
Geometry: the toy W = H = 100 cm (OQ-8) for the gates; W = 70 cm and D !=
1 (1-G D = 1.7; 2-G D = (1.45, 0.85)) where a W/H exchange or a missing
D_g would be invisible at W = H or D = 1.

Round-1 review (2026-10-19): G4a.6 judges the point-in-z source at every
in-core point off its axial line and takes M by the strict rule
(REV-1eb7a7f-01, -02); G4a.3 gates the preregistered M = 256 on a case
whose plain sum fails (REV-1eb7a7f-03, -07); a return fraction r = 0.9
in the construction, kernel, exact-route and fv_green tests
(REV-1eb7a7f-04); G4a.5's mesh is stated (owner, "State the mesh"); the
flag point_in_z_own_cell (REV-45f86d9-01) is tested and is G4a.6's mask;
the roundoff-level checks record their values (junit properties) and the
pinned margin table is section O (owner, "Pin the margins").

Default suite: every gate on a subset (listed per test) and the
construction tests that kill the mutants, about 3 min on a loaded owl
(six threads). MSRNOISE_ST_P4A_FULL=1 runs the opt-in grids: G4a.1 on
n in {256, 512, 1024} at Omega_A (the 50-digit check at Omega_A[::2]),
G4a.2 at W = 70 on every source and omega, G4a.3 (n = 256 at 0.1, 10 and
1e3 rad/s) and G4a.5 on the four toy configurations, G4a.4 on G4a.2's
grid (400 modes) and on Omega_A3 (128 modes), G4a.6 up to 2048 modes on
Omega_A3[::2], G4a.7 at every u, the construction test on seven
configurations (two with r = 0.9), the element kernel with r = 0.9, and
the fixture regeneration (61 min on owl at six threads under a load
of about 50; the first version's grid took 36 min).

Mutants: the implementer's MA1-MA36 and MF1-MF10 (descriptions only;
replacements and drivers written here), this file's MB1-MB14 and MC1-MC7
(MC1 the verifier's V2), all killed by the default suite except MF10's
literal example, which is equivalent (kill matrix in the test author's
report).
"""
from __future__ import annotations

import functools
import json
import math
import os
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from msrnoise import flowing, modal, noise_field as nf, noise_sim as ns
from msrnoise.mesh import slab_1d

import test_noise_field_p1 as p1

FULL = os.environ.get('MSRNOISE_ST_P4A_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P4A_FULL=1')

H = 100.0                      # axial height (cm), the toy geometry (OQ-8)
W_TOY = 100.0                  # transverse width of the toy geometry
W_ALT = 70.0                   # W != H: sees a W/H swap
BAND = (0.1, 1e3)
EPS = float(np.finfo(float).eps)
OMEGA_A = p1.OMEGA_A
OMEGA_A3 = p1.OMEGA_A3
MATS = p1.MATS
TOY4 = tuple((m, loop) for m in MATS for loop in (8.0, None))     # zero flux on z = 0, H
_e = p1._e


def _tid(c):
    return '-'.join(str(t) for t in c)


# ===========================================================================
# transverse basis, written here (not read from msrnoise.modal)
# ===========================================================================

def my_psi(p, x, W):
    """sqrt(2/W) sin(p pi x/W)."""
    return math.sqrt(2.0/W)*np.sin(np.asarray(p, dtype=float)*math.pi*np.asarray(x, dtype=float)/W)


def my_b2(p, W):
    return (np.asarray(p, dtype=float)*math.pi/W)**2


def _cos_diff(k, a, b):
    """(cos(k a) - cos(k b))/k = int_a^b sin(k x) dx."""
    return (np.cos(k*a)-np.cos(k*b))/k


def my_c(p, shape, W, cross):
    """c_p: int psi_p psi_1 f dx (cross-section term) or int psi_p f dx
    (external source), f the indicator of [a, b], a point (delta) or the
    whole width; by antiderivatives (product-to-sum)."""
    p = np.asarray(p, dtype=float)
    k1, k = math.pi/W, p*math.pi/W
    if shape[0] == 'point':
        x0 = shape[1]
        v = my_psi(p, x0, W)
        return v*my_psi(1, x0, W) if cross else v
    a, b = (0.0, W) if shape[0] == 'uniform' else shape[1:]
    if not cross:
        return math.sqrt(2.0/W)*_cos_diff(k, a, b)
    # (2/W) sin(k x) sin(k1 x) = (1/W)[cos((k - k1) x) - cos((k + k1) x)]
    km, kp = k-k1, k+k1
    with np.errstate(invalid='ignore', divide='ignore'):
        lo = np.where(p == 1, b-a, (np.sin(km*b)-np.sin(km*a))/np.where(p == 1, 1.0, km))
    hi = (np.sin(kp*b)-np.sin(kp*a))/kp
    return (lo-hi)/W


def my_t(p, det, W):
    """T_p: in-core point psi_p(x), window average (1/(b - a)) int psi_p;
    patch: -d_n psi_p at the face (outward normal +x at x = W, -x at x =
    0): -psi_p'(W) = sqrt(2/W) k_p (-1)^(p + 1), +psi_p'(0) = sqrt(2/W) k_p."""
    p = np.asarray(p, dtype=float)
    k = p*math.pi/W
    kind = det[0]
    if kind == 'right':
        return -math.sqrt(2.0/W)*k*np.cos(p*math.pi)
    if kind == 'left':
        return math.sqrt(2.0/W)*k*np.cos(0.0*p)
    if kind == 'point':
        return my_psi(p, det[1], W)
    a, b = (0.0, W) if kind == 'uniform' else det[1:]
    return math.sqrt(2.0/W)*_cos_diff(k, a, b)/(b-a)


def my_phi_perp(x, shape, W, cross):
    """Phi(x) = int G(x, x') g(x') dx' (G = x_<(W - x_>)/W, g = f psi_1 or f)
    in closed form: (W - x)/W int_{x' < x} x' g + x/W int_{x' > x} (W - x') g."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    c, k1 = math.sqrt(2.0/W), math.pi/W
    if shape[0] == 'point':
        x0 = shape[1]
        w0 = float(my_psi(1, x0, W)) if cross else 1.0
        return np.minimum(x, x0)*(W-np.maximum(x, x0))/W*w0
    a, b = (0.0, W) if shape[0] == 'uniform' else shape[1:]

    def i1(lo, hi):                     # int_lo^hi x' g(x') dx'
        if cross:
            F = (lambda t: np.sin(k1*t)/k1**2-t*np.cos(k1*t)/k1)
            return np.where(hi > lo, c*(F(hi)-F(lo)), 0.0)
        return np.where(hi > lo, 0.5*(hi**2-lo**2), 0.0)

    def i0(lo, hi):                     # int_lo^hi g(x') dx'
        if cross:
            return np.where(hi > lo, c*(np.cos(k1*lo)-np.cos(k1*hi))/k1, 0.0)
        return np.where(hi > lo, hi-lo, 0.0)

    lo1, hi1 = a, np.minimum(x, b)
    lo2, hi2 = np.maximum(x, a), b
    left = (W-x)/W*i1(lo1, hi1)
    right = x/W*(W*i0(lo2, hi2)-i1(lo2, hi2))
    return left+right


_GL40 = leggauss(40)


def my_s(det, shape, W, cross):
    """S(d, t) = sum_p T_p c_p/B_p^2 in closed form: in-core point Phi(x_d),
    window the average of Phi (Gauss-Legendre, 40 nodes on each piece
    between the kinks of g), patches int (x'/W) g (x = W) or int ((W -
    x')/W) g (x = 0)."""
    kind = det[0]
    if kind in ('left', 'right'):
        h = (lambda t: t/W) if kind == 'right' else (lambda t: (W-t)/W)
        if shape[0] == 'point':
            x0 = shape[1]
            return float(h(x0)*(my_psi(1, x0, W) if cross else 1.0))
        a, b = (0.0, W) if shape[0] == 'uniform' else shape[1:]
        # int h g: Phi-free closed forms through the same antiderivatives
        t, v = _GL40
        xs, ws = 0.5*(b-a)*t+0.5*(a+b), 0.5*(b-a)*v
        g = my_psi(1, xs, W) if cross else np.ones_like(xs)
        return float(np.sum(ws*h(xs)*g))
    if kind == 'point':
        return float(my_phi_perp([det[1]], shape, W, cross)[0])
    c, e = (0.0, W) if kind == 'uniform' else det[1:]
    brk = [shape[1]] if shape[0] == 'point' else ([] if shape[0] == 'uniform' else list(shape[1:]))
    edges = [c]+sorted(v for v in brk if c < v < e)+[e]
    t, v = _GL40
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs, ws = 0.5*(hi-lo)*t+0.5*(lo+hi), 0.5*(hi-lo)*v
        tot += float(np.sum(ws*my_phi_perp(xs, shape, W, cross)))
    return tot/(e-c)


def my_s_series(det, shape, W, cross, n_terms):
    p = np.arange(1, n_terms+1, dtype=float)
    return float(np.sum(my_t(p, det, W)*my_c(p, shape, W, cross)/my_b2(p, W)))


# ===========================================================================
# modal objects from the specs above (the reference never reads them back)
# ===========================================================================

def to_transverse(shape):
    if shape[0] == 'point':
        return modal.transverse_point(shape[1])
    if shape[0] == 'window':
        return modal.transverse_window(*shape[1:])
    return modal.transverse_uniform()


def incore(name, tshape, kind, *, z=None, z_lo=None, z_hi=None, groups=None,
           normalization='absolute', electronics=None):
    return modal.InCoreDetector(name, to_transverse(tshape), kind, z_cm=z, z_lo_cm=z_lo,
                                z_hi_cm=z_hi, groups=groups, normalization=normalization,
                                electronics=electronics)


def det_spec(d):
    """(transverse spec, axial spec) of a detector built by this file."""
    if isinstance(d, modal.PatchDetector):
        return (d.face,), ('patch', d.z_lo_cm, d.z_hi_cm)
    t = d.transverse
    ts = (('point', t.x_cm) if t.kind == 'point' else
          ('window', t.x_lo_cm, t.x_hi_cm) if t.kind == 'window' else ('uniform',))
    return ts, ('incore', d.kind, d.z_cm, d.z_lo_cm, d.z_hi_cm)


def src_spec(s):
    t = s.transverse
    return (('point', t.x_cm) if t.kind == 'point' else
            ('window', t.x_lo_cm, t.x_hi_cm) if t.kind == 'window' else ('uniform',))


# ===========================================================================
# the critical rectangle and the axial problems per mode, written here
# ===========================================================================

@functools.lru_cache(maxsize=None)
def material(name, D=None):
    med, pre = p1._material(name)
    med = dict(med)
    if D is not None:
        med['D'] = D if isinstance(D, float) else list(D)
    return med, pre


def groups_of(med):
    """(G, D, sigma_a, nu_sigma_f, scatter) as arrays, read from the dict."""
    D = np.atleast_1d(np.asarray(med['D'], dtype=float))
    G = D.size
    sa = np.atleast_1d(np.asarray(med['sigma_a'], dtype=float))
    nsf = np.atleast_1d(np.asarray(med['nu_sigma_f'], dtype=float))
    sc = np.asarray(med.get('scatter', np.zeros((G, G))), dtype=float).reshape(G, G)
    return G, D, sa, nsf, sc


def _value(v):
    v = np.asarray(v, dtype=float)
    return float(v[0]) if v.size == 1 else [float(t) for t in v]


@functools.lru_cache(maxsize=None)
def my_fundamental(name, loop, n, W, faces=('zero_flux', 'zero_flux'), D=None, r=1.0):
    """M5: nu_sigma_f scaled by flowing.critical_nu_sigma_f on the 1-D problem
    with sigma_a + D B_1^2 (sigma_a held), then the fundamental axial system
    noise_sim.flowing_system with that sigma_a supplied; loop time and
    return fraction r as given. Returns (system, 2-D medium, scale s)."""
    med, pre = material(name, D)
    G, Dg, sa, nsf, _ = groups_of(med)
    sa1 = sa+Dg*(math.pi/W)**2
    med1 = dict(med, sigma_a=_value(sa1))
    crit = flowing.critical_nu_sigma_f(med1, pre, H, loop, r, left=faces[0], right=faces[1])
    if G == 1:
        nsf_c = np.array([float(crit)])
        s = float(crit)/float(nsf[0])
    else:
        s, nsf_c = float(crit[0]), np.asarray(crit[1], dtype=float)
    med1 = dict(med1, nu_sigma_f=_value(nsf_c))
    fund = ns.flowing_system(slab_1d(H, n), med1, pre, loop, r, verified_band_rad_s=BAND,
                             sigma_a=_value(sa1), left=faces[0], right=faces[1])
    return fund, dict(med, nu_sigma_f=_value(nsf_c)), s


@functools.lru_cache(maxsize=None)
def modal_sys(name, loop, n, W, faces=('zero_flux', 'zero_flux'), D=None, r=1.0):
    med, pre = material(name, D)
    return modal.modal_system(W, slab_1d(H, n), med, pre, loop, return_fraction=r,
                              verified_band_rad_s=BAND, left=faces[0], right=faces[1],
                              name=f'{name}-{loop}-{n}')


def my_mode_system(fund, med2d, p, W):
    """Axial problem of mode p: sigma_a,g + D_g B_p^2 (physical sigma_a), the
    scaled nu_sigma_f, the fundamental's phi0_z, loop, return fraction and
    faces."""
    G, Dg, sa, _, _ = groups_of(med2d)
    med = dict(fund.medium, sigma_a=_value(sa+Dg*float(my_b2(p, W))))
    return ns.NoiseSystem('flowing', fund.mesh, med, list(fund.precursors), fund.phi0,
                          fund.verified_band_rad_s, fund.loop_time_s, fund.return_fraction,
                          faces=fund.faces)


def my_box(mesh, z0):
    k = flowing.cell_index(mesh, z0)
    v = np.zeros(mesh.n_cells)
    v[k] = 1.0/float(mesh.cell_widths[k])
    return v


def my_forcing(fund, med2d, term, z0, w):
    """Full-block forcing [b_n; b_C] of one term on phi0_z: relative absorption
    by the PHYSICAL sigma_a, relative fission by the scaled nu_sigma_f
    (noise_sim's Term on the fundamental), the removal element as -delta
    phi0_h in h and +delta phi0_h in g (card M2), a point in z the box
    1/dz in the cell containing z0 (rule K1)."""
    G, n, C = fund.G, fund.n, fund.C
    _, _, sa, _, sc = groups_of(med2d)
    box = None if z0 is None else my_box(fund.mesh, z0)
    b = np.zeros(n*(G+C), dtype=complex)
    if isinstance(term, nf.RemovalTerm):
        g, h = term.to_group, term.from_group
        d = term.coefficient*(sc[g, h] if term.unit == ns.RELATIVE else 1.0)
        f = d*fund.phi0[h]*(1.0 if box is None else box)
        b[h*n:(h+1)*n] -= f
        b[g*n:(g+1)*n] += f
        return b
    t = term
    shape = t.shape if box is None else ns.explicit(box)
    if t.kind == 'absorption' and t.unit == ns.RELATIVE:
        wts = np.zeros(G)
        if isinstance(t.groups, int):
            wts[t.groups] = 1.0
        else:
            wts[:] = t.groups
        t = ns.Term('absorption', shape, tuple(wts*sa), ns.CROSS_SECTION_UNIT, t.coefficient)
    else:
        t = ns.Term(t.kind, shape, t.groups, t.unit, t.coefficient)
    b_n, b_c = t.forcing(fund, w)
    b[:n*G] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[n*G:] = np.asarray(b_c).ravel()
    return b


def my_overlap(mesh, lo, hi):
    e = np.concatenate([[0.0], np.cumsum(mesh.cell_widths)])
    return np.clip(np.minimum(e[1:], hi)-np.maximum(e[:-1], lo), 0.0, None)


def my_weights(groups, G):
    if groups is None:
        return np.ones(1)
    if isinstance(groups, int):
        w = np.zeros(G)
        w[groups] = 1.0
        return w
    return np.asarray(groups, dtype=float)


def my_row(fund, med2d, d):
    """Axial row: in-core the noise_sim functional (window overlap average,
    the cell of a point, the volume average) times w_g; patch w_g D_g times
    each cell's overlap with [z_lo, z_hi] (the patch integral of D_g phi)."""
    G, n, m = fund.G, fund.n, fund.mesh
    Dg = groups_of(med2d)[1]
    w = my_weights(d.groups, G)
    if isinstance(d, modal.PatchDetector):
        f = my_overlap(m, d.z_lo_cm, d.z_hi_cm)
        a = Dg
    else:
        a = np.ones(G)
        if d.kind == 'uniform':
            f = m.cell_widths/m.cell_widths.sum()
        elif d.kind == 'window':
            ov = my_overlap(m, d.z_lo_cm, d.z_hi_cm)
            f = ov/ov.sum()
        else:
            f = np.zeros(n)
            f[ns.Detector('q', 'point', x_cm=d.z_cm).cell(m)] = 1.0
    row = np.zeros(G*n)
    for g in range(G):
        row[g*n:(g+1)*n] = w[g]*a[g]*f
    return row


def my_factor(d, y0, w):
    f = 1.0+0j
    if d.normalization == 'own':
        f /= y0
    if d.electronics is not None:
        el = d.electronics
        f *= el.get('gain', 1.0)*np.exp(-1j*w*el.get('delay_s', 0.0)) \
            / (1.0+1j*w*el.get('time_constant_s', 0.0))
    return f


def my_y0(fund, med2d, d, W):
    ts, _ = det_spec(d)
    return float(my_t(1, ts, W))*float(my_row(fund, med2d, d)@fund.phi0.ravel())


def exact_q(system, rows, B, omega):
    """Q = rows A^{-1} B at the 50-digit exact solution of the system's FV
    block (tests/test_noise_field_p1.py's decimal solver; every double of
    the block, the rows and the forcing columns B (N, k) read exactly):
    (Q (D, k), backward error)."""
    spec = p1.fv_spec(system)
    G, n, C = system.G, system.n, system.C
    cols = [[[p1._cd(B[r*n+i, j]) for r in range(G+C)] for i in range(n)]
            for j in range(B.shape[1])]
    x, be = p1.exact_solve(spec, omega, cols)
    Q = np.empty((rows.shape[0], B.shape[1]), dtype=complex)
    with localcontext() as ctx:
        ctx.prec = p1.PREC
        R = [[Decimal(float(v)) for v in r] for r in rows]
        for d in range(rows.shape[0]):
            for j in range(B.shape[1]):
                re = im = Decimal(0)
                for g in range(G):
                    for i in range(n):
                        c = R[d][g*n+i]
                        if c:
                            re += c*x[i][g][j][0]
                            im += c*x[i][g][j][1]
                Q[d, j] = complex(float(re), float(im))
    return Q, float(be)


def mode_block(fund, med2d, p, W, w):
    return nf.system_block(fund if p == 1 else my_mode_system(fund, med2d, p, W), w)


def my_kernel(fund, med2d, sources, detectors, omegas, n_modes, W, *, kummer=True,
              per_mode=False, exact_fundamental=False):
    """The reference K[f, d, s] = N_d E_d sum_p T_p,d sum_t c_p,t r_d^T
    A_p^{-1} b_t (forward solves of each mode's FV block,
    noise_field.system_block of the system built here; with
    exact_fundamental the p = 1 solve at 50 digits, exact_q), minus the
    Kummer local terms T_p c_p/B_p^2 L[d, t] and plus S(d, t) L[d, t], L =
    sum_g r_d,g . b_n,t,g/D_g; with per_mode also K_p and K_p^(0) per mode."""
    from scipy.sparse.linalg import splu
    G, n = fund.G, fund.n
    Dg = groups_of(med2d)[1]
    rows = np.array([my_row(fund, med2d, d) for d in detectors])
    y0 = np.array([my_y0(fund, med2d, d, W) for d in detectors])
    flat = [(i, t, s.z0_cm, src_spec(s)) for i, s in enumerate(sources) for t in s.terms]
    cross = [isinstance(t, nf.RemovalTerm) or t.kind in ('absorption', 'fission')
             for _, t, _, _ in flat]
    P = np.arange(1, n_modes+1)
    T = np.array([my_t(P, det_spec(d)[0], W) for d in detectors])          # (D, M)
    c = np.array([my_c(P, f[3], W, x) for f, x in zip(flat, cross)])       # (T, M)
    Sl = np.array([[my_s(det_spec(d)[0], f[3], W, x) for f, x in zip(flat, cross)]
                   for d in detectors])                                     # (D, T)
    F, D, S = len(omegas), len(detectors), len(sources)
    K = np.zeros((F, D, S), dtype=complex)
    Kp = np.zeros((F, n_modes, D, S), dtype=complex)
    K0p = np.zeros((F, n_modes, D, S), dtype=complex)
    K0 = np.zeros((F, D, S), dtype=complex)
    for k, w in enumerate(omegas):
        B = np.column_stack([my_forcing(fund, med2d, f[1], f[2], w) for f in flat])
        L = np.zeros((D, len(flat)), dtype=complex)
        for g in range(G):
            L += rows[:, g*n:(g+1)*n]@B[g*n:(g+1)*n]/Dg[g]
        for j, p in enumerate(P):
            if p == 1 and exact_fundamental:
                Q, be = exact_q(fund, rows, B, w)
                assert be <= 1e-40
            else:
                X = splu(mode_block(fund, med2d, p, W, w).tocsc()).solve(B)[:G*n]
                Q = rows@X                                                  # (D, T)
            for t, f in enumerate(flat):
                Kp[k, j, :, f[0]] += T[:, j]*c[t, j]*Q[:, t]
                if kummer:
                    K0p[k, j, :, f[0]] += T[:, j]*c[t, j]*L[:, t]/my_b2(p, W)
        if kummer:
            for t, f in enumerate(flat):
                K0[k, :, f[0]] += Sl[:, t]*L[:, t]
        K[k] = Kp[k].sum(axis=0)-K0p[k].sum(axis=0)+K0[k]
        fac = np.array([my_factor(d, v, w) for d, v in zip(detectors, y0)])[:, None]
        K[k] *= fac
        Kp[k] *= fac[None]
        K0p[k] *= fac[None]
        K0[k] *= fac
    out = dict(K=K, K0=K0, y0=y0)
    if per_mode:
        out.update(Kp=Kp, K0p=K0p)
    return out


# ===========================================================================
# G4a.1: the 1-D noise_field problem of the fundamental
# ===========================================================================

def axial_detector(d, med2d):
    """The 1-D detector of the m = 1 term and its factor: in-core, the axial
    noise_sim.Detector itself (factor 1); a patch, the window [z_lo, z_hi]
    with group weights w_g D_g (factor z_hi - z_lo: the window average times
    the patch length is the patch integral)."""
    G = groups_of(med2d)[0]
    if isinstance(d, modal.PatchDetector):
        w = my_weights(d.groups, G)*groups_of(med2d)[1]
        return (ns.Detector(d.name, 'window', x_lo_cm=d.z_lo_cm, x_hi_cm=d.z_hi_cm,
                            groups=tuple(float(v) for v in w)), d.z_hi_cm-d.z_lo_cm)
    return ns.Detector(d.name, d.kind, x_lo_cm=d.z_lo_cm, x_hi_cm=d.z_hi_cm, x_cm=d.z_cm,
                       groups=d.groups), 1.0


def axial_modes(fund, med2d, source):
    """The 1-D noise_sim modes of a source's terms on the fundamental (relative
    absorption by the physical sigma_a; a point in z the explicit box; the
    removal element as an absorption on h plus a source in g of shape delta
    phi0_h), each with its transverse class (True: cross section)."""
    G = fund.G
    _, _, sa, _, sc = groups_of(med2d)
    box = None if source.z0_cm is None else my_box(fund.mesh, source.z0_cm)
    out = []
    for j, t in enumerate(source.terms):
        if isinstance(t, nf.RemovalTerm):
            g, h = t.to_group, t.from_group
            d = t.coefficient*(sc[g, h] if t.unit == ns.RELATIVE else 1.0)
            prof = fund.phi0[h]*(1.0 if box is None else box)
            shape = ns.uniform() if box is None else ns.explicit(box)
            out.append((ns.Mode(f'{j}a', (ns.Term('absorption', shape, h, ns.CROSS_SECTION_UNIT,
                                                  d),)), True))
            out.append((ns.Mode(f'{j}s', (ns.Term('source', ns.explicit(d*prof), g,
                                                  ns.SOURCE_UNIT, 1.0),)), True))
            continue
        shape = t.shape if box is None else ns.explicit(box)
        if t.kind == 'absorption' and t.unit == ns.RELATIVE:
            w = my_weights(t.groups, G)*sa
            t2 = ns.Term('absorption', shape, tuple(float(v) for v in w),
                         ns.CROSS_SECTION_UNIT, t.coefficient)
        else:
            t2 = ns.Term(t.kind, shape, t.groups, t.unit, t.coefficient)
        out.append((ns.Mode(str(j), (t2,)), t.kind != 'source'))
    return out


def g4a1_reference(fund, med2d, sources, detectors, omegas, W, method):
    """T_1,d c_1,t times the 1-D noise_field.kernel (method as given) of the
    fundamental (absolute, no electronics), then N_d E_d: (F, D, S)."""
    ax = [axial_detector(d, med2d) for d in detectors]
    out = np.zeros((len(omegas), len(detectors), len(sources)), dtype=complex)
    y0 = np.array([my_y0(fund, med2d, d, W) for d in detectors])
    t1 = np.array([float(my_t(1, det_spec(d)[0], W)) for d in detectors])
    for s_i, s in enumerate(sources):
        mm = axial_modes(fund, med2d, s)
        K = nf.kernel(fund, [m for m, _ in mm], [a for a, _ in ax], omegas, method=method)['K']
        c1 = np.array([float(my_c(1, src_spec(s), W, x)) for _, x in mm])
        out[:, :, s_i] = (K*c1[None, None, :]).sum(axis=2)*(t1*np.array([f for _, f in ax]))[None]
    for k, w in enumerate(omegas):
        out[k] *= np.array([my_factor(d, v, w) for d, v in zip(detectors, y0)])[:, None]
    return out


def per_detector(x, ref):
    """e per (omega, detector): max over sources |x - ref| / max over sources |ref|."""
    return np.abs(x-ref).max(axis=2)/np.abs(ref).max(axis=2)


def exact_patch_kernel(fund, med2d, sources, patches, omega, W):
    """(K (D, S) of the m = 1 term at the 50-digit exact solution of the
    fundamental's FV system (tests/test_noise_field_p1.py's decimal solver,
    every double entry read exactly), backward error): each patch row w_g
    D_g overlap in decimal, times T_1 c_1 and N_d (y0 = T_1 r phi0)."""
    spec = p1.fv_spec(fund)
    G, n = spec['G'], len(spec['dx'])
    cols, owner = [], []
    with localcontext() as ctx:
        ctx.prec = p1.PREC
        for s_i, s in enumerate(sources):
            for m, x in axial_modes(fund, med2d, s):
                cols.append(p1.exact_forcing(spec, fund, m, omega))
                owner.append((s_i, float(my_c(1, src_spec(s), W, x))))
    xsol, be = p1.exact_solve(spec, omega, cols)
    K = np.zeros((len(patches), len(sources)), dtype=complex)
    Dg = [Decimal(float(v)) for v in groups_of(med2d)[1]]
    with localcontext() as ctx:
        ctx.prec = p1.PREC
        edges = p1._edges(spec)
        for d_i, d in enumerate(patches):
            w = [Decimal(float(v)) for v in my_weights(d.groups, G)]
            lo, hi = Decimal(float(d.z_lo_cm)), Decimal(float(d.z_hi_cm))
            ov = [max(Decimal(0), min(edges[i+1], hi)-max(edges[i], lo)) for i in range(n)]
            row = [[w[g]*Dg[g]*ov[i] for i in range(n)] for g in range(G)]
            t1 = Decimal(float(my_t(1, (d.face,), W)))
            y0 = t1*sum((row[g][i]*Decimal(float(fund.phi0[g, i])) for g in range(G)
                         for i in range(n)), Decimal(0))
            fac = Decimal(1) if d.normalization == 'absolute' else 1/y0
            for j, (s_i, c1) in enumerate(owner):
                acc = p1.ZERO
                for g in range(G):
                    for i in range(n):
                        if row[g][i] != 0:
                            xg = xsol[i][g][j]
                            acc = (acc[0]+row[g][i]*xg[0], acc[1]+row[g][i]*xg[1])
                f = fac*t1*Decimal(c1)
                K[d_i, s_i] += complex(float(f*acc[0]), float(f*acc[1]))
    return K, float(be)


# ===========================================================================
# static-fuel closed forms (G4a.2, G4a.4), written here
# ===========================================================================

def _g_line(mu, s, s0, L):
    """sinh(mu s<) sinh(mu (L - s>))/(mu sinh(mu L)), the solution of -g'' +
    mu^2 g = delta(s - s0) on [0, L] with g = 0 at both ends, in the form
    exp(mu (s< - s> ))(1 - e^{-2 mu s<})(1 - e^{-2 mu (L - s>)})/(2 mu (1 -
    e^{-2 mu L})) (Re mu >= 0: no overflow for the high modes)."""
    mu = np.asarray(mu, dtype=complex)
    lo, hi = np.minimum(s, s0), np.maximum(s, s0)
    num = np.exp(mu*(lo-hi))*(-np.expm1(-2*mu*lo))*(-np.expm1(-2*mu*(L-hi)))
    return num/(2*mu*(-np.expm1(-2*mu*L)))


def static_medium_2d(name, W, Hh=H):
    """The static-fuel medium of G4a.2/G4a.4 ("as in G1.8", supplied, no
    search): msr_1g_flowing with sigma_a = nu_sigma_f - D ((pi/W)^2 +
    (pi/H)^2) (the critical rectangle at u = 0); msr_2g_flowing with every
    sigma_a scaled by the one factor f that makes k = [nsf_1 + nsf_2
    Sigma_R/(f sa_2 + D_2 B^2)]/(f sa_1 + Sigma_R + D_1 B^2) = 1, B^2 = (pi/
    W)^2 + (pi/H)^2 (the positive root of the quadratic in f); u = 1e-8 cm/s."""
    med, pre = material(name)
    G, Dg, sa, nsf, sc = groups_of(med)
    B2 = (math.pi/W)**2+(math.pi/Hh)**2
    if G == 1:
        sa_c = nsf-Dg*B2
    else:
        sr = sc[1, 0]
        a1, a2 = Dg[0]*B2+sr, Dg[1]*B2
        # (f sa1 + a1)(f sa2 + a2) = nsf1 (f sa2 + a2) + nsf2 sr
        qa = sa[0]*sa[1]
        qb = sa[0]*a2+a1*sa[1]-nsf[0]*sa[1]
        qc = a1*a2-nsf[0]*a2-nsf[1]*sr
        f = (-qb+math.sqrt(qb*qb-4*qa*qc))/(2*qa)
        sa_c = f*sa
    return dict(med, sigma_a=_value(sa_c), u=1e-8), pre


def my_static_line(med, pre, s, s0, w, L, shift):
    """(npts, G, G): the msrnoise response (-G_D) of the static-fuel 1-D slab
    [0, L] to a unit point source at s0 in group h, read at s, the medium's
    sigma_a,g raised by shift_g. One group: g(kappa)/D, D kappa^2 = Sigma(s).
    Two groups (chi = (1, 0) prompt and delayed, one family): -D Phi'' + A
    Phi = delta e_h with A = [[sa1 + Sigma_R + s/v1 - f nsf1, -f nsf2],
    [-Sigma_R, sa2 + s/v2]] + diag(shift), f = 1 - beta s/(lambda + s);
    M = D^-1 A = V diag(lam) V^-1 and Phi = V diag(g(sqrt(lam_j))) V^-1 D^-1."""
    G, Dg, sa, nsf, sc = groups_of(med)
    beta = float(np.atleast_1d(pre[0]['beta'])[0]) if pre else 0.0
    lam = float(pre[0]['lambda']) if pre else 1.0
    v = np.atleast_1d(np.asarray(med['v'], dtype=float))
    sv = 1j*w
    f = 1.0-beta*sv/(lam+sv)
    s = np.atleast_1d(np.asarray(s, dtype=float))
    if G == 1:
        sig = sa[0]+shift[0]+sv/v[0]-f*nsf[0]
        mu = np.sqrt(sig/Dg[0]+0j)
        return (_g_line(mu, s, s0, L)/Dg[0])[:, None, None]
    sr = sc[1, 0]
    A = np.array([[sa[0]+sr+sv/v[0]-f*nsf[0]+shift[0], -f*nsf[1]],
                  [-sr, sa[1]+sv/v[1]+shift[1]]], dtype=complex)
    M = A/Dg[:, None]
    lamj, V = np.linalg.eig(M)
    Vi = np.linalg.inv(V)
    mu = np.sqrt(lamj)
    gs = np.stack([_g_line(m, s, s0, L) for m in mu], axis=-1)        # (npts, 2)
    return np.einsum('ij,nj,jk->nik', V, gs, Vi/Dg[None, :])


def my_static_green(med, pre, x, z, x0, z0, w, W, n_modes, route, Hh=H):
    """R[i, g, h] by the transverse-mode or the axial-mode sum of
    my_static_line."""
    G, Dg = groups_of(med)[:2]
    x, z = np.atleast_1d(x).astype(float), np.atleast_1d(z).astype(float)
    out = np.zeros((x.size, G, G), dtype=complex)
    for p in range(1, n_modes+1):
        if route == 'transverse':
            wt = my_psi(p, x, W)*float(my_psi(p, x0, W))
            out += wt[:, None, None]*my_static_line(med, pre, z, z0, w, Hh, Dg*float(my_b2(p, W)))
        else:
            wt = my_psi(p, z, Hh)*float(my_psi(p, z0, Hh))
            out += wt[:, None, None]*my_static_line(med, pre, x, x0, w, W, Dg*float(my_b2(p, Hh)))
    return out


def grid_points(W, x0, z0, Hh=H):
    pts = [(i*W/10.0, j*Hh/10.0) for i in range(1, 10) for j in range(1, 10)]
    pts = [(x, z) for x, z in pts if abs(x-x0) >= 5.0 and abs(z-z0) >= 5.0]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def e_pairs(x, ref):
    """e per group pair (g, h): max over points |x - ref| / max |ref|."""
    return np.abs(x-ref).max(axis=0)/np.abs(ref).max(axis=0)


def mirror(W, shape):
    if shape[0] == 'point':
        return ('point', W-shape[1])
    if shape[0] == 'window':
        return ('window', W-shape[2], W-shape[1])
    return shape


Z_D1D = (15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
Z_PATCH = tuple(100.0*(2*k-1)/12.0 for k in range(1, 7))


def group_sets(G):
    return [None] if G == 1 else [(1.0, 1.0), (1.0, 0.0)]


def d1d_detectors(G, *, x_t=(50.0,), faces=('right',), norms=('absolute', 'own'), groups=None):
    """In-core windows [z - 1, z + 1] at the D_1D heights on the transverse
    points x_t, and the ex-core patches of 5 cm at z_k = 100(2k - 1)/12 on
    the faces, per group weight set and normalization."""
    out = []
    for gi, grp in enumerate(group_sets(G) if groups is None else groups):
        for norm in norms:
            for x in x_t:
                for z in Z_D1D:
                    out.append(incore(f'w{x:g}-{z:g}-{norm[0]}{gi}', ('point', x), 'window',
                                      z_lo=z-1.0, z_hi=z+1.0, groups=grp, normalization=norm))
            for face in faces:
                for k, zc in enumerate(Z_PATCH, 1):
                    out.append(modal.PatchDetector(f'{face}{k}-{norm[0]}{gi}', face, zc-2.5,
                                                   zc+2.5, groups=grp, normalization=norm))
    return out


def is_patch(dets):
    return np.array([isinstance(d, modal.PatchDetector) for d in dets])


# ===========================================================================
# A. transverse basis, weights, factors (W != H)
# ===========================================================================

def orthonormal_e():
    """max |int psi_p psi_q dx - delta_pq|, p, q = 1..8, W = 70 cm
    (Gauss-Legendre, 400 nodes): the check of the basis test, also the
    tightest entry of the pinned margin table (section O)."""
    W, p = W_ALT, np.arange(1, 9)
    t, v = leggauss(400)
    xs, ws = 0.5*W*(t+1), 0.5*W*v
    Psi = modal.psi(p[:, None], xs[None, :], W)
    return float(np.abs((Psi*ws)@Psi.T-np.eye(p.size)).max())


def test_basis_is_orthonormal_with_its_buckling(record_property):
    """psi_p = sqrt(2/W) sin(p pi x/W) and B_p^2 = (p pi/W)^2 at W = 70 cm:
    equal to this file's forms, orthonormal on [0, W] (Gauss-Legendre, 400
    nodes), and -psi_p'' = B_p^2 psi_p (second difference, h = 1e-3 cm)."""
    W = W_ALT
    p = np.arange(1, 9)
    x = np.linspace(0.0, W, 57)
    assert np.allclose(modal.psi(p[:, None], x[None, :], W), my_psi(p[:, None], x[None, :], W),
                       rtol=0, atol=1e-15)
    assert np.allclose(modal.buckling2(p, W), my_b2(p, W), rtol=1e-15, atol=0)
    e_orth = orthonormal_e()
    record_property('max_e_orthonormal', e_orth)
    assert e_orth <= 1e-13
    h, xc = 1e-3, np.array([3.1, 17.0, 40.2, 66.0])
    d2 = (modal.psi(p[:, None], xc+h, W)-2*modal.psi(p[:, None], xc, W)
          + modal.psi(p[:, None], xc-h, W))/h**2
    lhs = -d2
    rhs = modal.buckling2(p, W)[:, None]*modal.psi(p[:, None], xc, W)
    assert np.abs(lhs-rhs).max() <= 1e-6*np.abs(rhs).max()


SHAPES = (('point', 12.3), ('window', 20.0, 31.0), ('window', 0.0, 5.0), ('window', 64.0, 70.0),
          ('uniform',))


@pytest.mark.parametrize('cross', (True, False), ids=('cross_section', 'external'))
def test_source_weights_are_the_overlap_integrals(cross, record_property):
    """c_p = int psi_p psi_1 f dx (cross-section terms, forcing ~ phi0 =
    psi_1 phi0_z) or int psi_p f dx (external source), p = 1..80, W = 70:
    source_weights against this file's antiderivative forms (<= 1e-13 of
    max|c|) and those against a 400-node Gauss-Legendre quadrature of the
    products (the reference's own check). The uniform cross-section weight
    is delta_p1 (orthonormality)."""
    W, p = W_ALT, np.arange(1, 81)
    t, v = leggauss(400)
    worst = 0.0
    for shape in SHAPES:
        c = modal.source_weights(W, to_transverse(shape), p, cross_section=cross)
        mine = my_c(p, shape, W, cross)
        worst = max(worst, _rel(c, mine))
        assert np.abs(c-mine).max() <= 1e-13*np.abs(mine).max(), shape
        if shape[0] != 'point':
            a, b = (0.0, W) if shape[0] == 'uniform' else shape[1:]
            xs, ws = 0.5*(b-a)*t+0.5*(a+b), 0.5*(b-a)*v
            g = my_psi(p[:, None], xs[None, :], W)*(my_psi(1, xs, W) if cross else 1.0)
            assert np.abs(g@ws-mine).max() <= 1e-13*np.abs(mine).max(), shape
    record_property('max_e_weights', worst)
    cu = modal.source_weights(W, modal.transverse_uniform(), p, cross_section=True)
    assert abs(cu[0]-1.0) <= 1e-14 and np.abs(cu[1:]).max() <= 1e-14


def test_detector_factors(record_property):
    """T_p: in-core psi_p at a point, the average of psi_p over a window
    (not its centre value), the whole-width average; patches -d_n psi_p:
    sqrt(2/W) (p pi/W) (-1)^(p + 1) at x = W, sqrt(2/W) p pi/W at x = 0
    (outward current of a positive flux > 0 on both faces). W = 70."""
    W, p = W_ALT, np.arange(1, 81)
    dets = [(incore('a', ('point', 12.3), 'uniform'), ('point', 12.3)),
            (incore('b', ('window', 40.0, 60.0), 'uniform'), ('window', 40.0, 60.0)),
            (incore('c', ('uniform',), 'uniform'), ('uniform',)),
            (modal.PatchDetector('r', 'right', 10.0, 20.0), ('right',)),
            (modal.PatchDetector('l', 'left', 10.0, 20.0), ('left',))]
    worst = 0.0
    for d, spec in dets:
        T = modal.detector_factors(W, d, p)
        mine = my_t(p, spec, W)
        worst = max(worst, _rel(T, mine))
        assert np.abs(T-mine).max() <= 1e-13*np.abs(mine).max(), spec
    record_property('max_e_factors', worst)
    r = modal.detector_factors(W, dets[3][0], p)
    lft = modal.detector_factors(W, dets[4][0], p)
    assert r[0] > 0 and lft[0] > 0
    assert np.all(np.sign(r) == np.where(p % 2 == 1, 1.0, -1.0)) and np.all(lft > 0)


LOCAL_DETS = (('point', 12.0), ('point', 50.0), ('window', 40.0, 60.0), ('window', 79.0, 81.0),
              ('uniform',), ('right',), ('left',))
LOCAL_SHAPES = (('window', 79.0, 81.0), ('window', 20.0, 31.0), ('point', 47.3), ('uniform',))


def _series_resolved(det, shape, cross):
    """The 1e5-term series resolves S to 1e-9 except where its terms decay
    like 1/p^2 without cancelling or slower: a patch with a point source
    (1/p, conditionally convergent) or with the uniform external source
    (4 W/(pi^2 p^2) on odd p, tail 2e-6 at 1e5)."""
    if det[0] in ('left', 'right'):
        return shape[0] != 'point' and not (shape[0] == 'uniform' and not cross)
    return not (det[0] == 'point' and shape[0] == 'point')


@pytest.mark.parametrize('W', (W_TOY, W_ALT))
def test_g4a3_local_factor_closed_form_vs_series(W, record_property):
    """Gate G4a.3 (first part): S(d, t) = sum_p T_p c_p/B_p^2, the
    transverse factor of K^(0), in closed form (local_factor) against its
    series with 1e5 terms written here (this file's T_p and c_p): e <=
    1e-8 for every detector/shape pair the series resolves (above); every
    pair against this file's closed form (the Dirichlet Green's function
    x_<(W - x_>)/W integrated by antiderivatives) within 1e-12; the
    module's own truncated series (n_terms = 1000) against this file's,
    within 1e-12. Shapes scaled by W/100."""
    f = W/100.0
    worst = w_closed = w_1k = 0.0
    for det in LOCAL_DETS:
        dspec = det if det[0] in ('left', 'right', 'uniform') else \
            (det[0],)+tuple(f*v for v in det[1:])
        d = (modal.PatchDetector('d', dspec[0], 10.0, 20.0) if dspec[0] in ('left', 'right')
             else incore('d', dspec, 'uniform'))
        for sh in LOCAL_SHAPES:
            shape = sh if sh[0] == 'uniform' else (sh[0],)+tuple(f*v for v in sh[1:])
            for cross in (True, False):
                S = modal.local_factor(W, d, to_transverse(shape), cross_section=cross)
                closed = my_s(dspec, shape, W, cross)
                w_closed = max(w_closed, abs(S-closed)/abs(closed))
                assert abs(S-closed) <= 1e-12*abs(closed), (dspec, shape, cross, S, closed)
                s1k = modal.local_factor(W, d, to_transverse(shape), cross_section=cross,
                                         n_terms=1000)
                m1k = my_s_series(dspec, shape, W, cross, 1000)
                w_1k = max(w_1k, abs(s1k-m1k)/abs(m1k))
                assert abs(s1k-m1k) <= 1e-12*abs(m1k), (dspec, shape, cross)
                if _series_resolved(dspec, shape, cross):
                    ser = my_s_series(dspec, shape, W, cross, 100000)
                    e = abs(S-ser)/abs(ser)
                    worst = max(worst, e)
                    assert e <= 1e-8, (dspec, shape, cross, e)
    record_property('max_e_closed_vs_mine', w_closed)
    record_property('max_e_series1000', w_1k)
    record_property('max_e_series1e5', worst)
    assert worst > 0


# ===========================================================================
# B. the critical rectangle and its axial systems (W != H, D != 1)
# ===========================================================================

D_1G, D_2G = 1.7, (1.45, 0.85)          # D != 1: sees a missing D_g
ZF = ('zero_flux', 'zero_flux')
ALT = (('msr_2g_flowing', 8.0, ZF, D_2G, 1.0),
       ('msr_1g_flowing', None, ZF, D_1G, 1.0))
# a return fraction r != 1 (REV-1eb7a7f-04): every mode's axial system must
# carry the system's r, not 1 (the verifier's V2 moves modes 2-6 by 3.7e-4
# to 5.8e-4 relative at r = 0.9)
ALT_R = (('msr_2g_flowing', 8.0, ZF, D_2G, 0.9),)
ALT_FULL = ALT+(('msr_2g_flowing', None, ZF, D_2G, 1.0),
                ('msr_1g_flowing', 8.0, ZF, D_1G, 1.0),
                ('msr_2g_flowing', 8.0, ('reflecting', 'reflecting'), D_2G, 1.0))+ALT_R \
    + (('msr_1g_flowing', 8.0, ZF, D_1G, 0.9),)
N_ALT = 64


def _alt_id(c):
    return f"{c[0][4:6]}-{'loop' if c[1] else 'open'}-{c[2][0][:4]}" \
        + ('' if c[4] == 1.0 else f'-r{c[4]:g}')


@pytest.mark.parametrize('c', ALT+ALT_R, ids=_alt_id)
def test_modal_system_is_critical_with_b1(c, record_property):
    """modal_system at W = 70 cm, H = 100 cm, D != 1 (M5), the return
    fraction r = 1 or 0.9 (2-G loop): nu_sigma_f scaled
    by one factor s (every group) so that the 1-D problem with sigma_a +
    D B_1^2, B_1 = pi/W, is critical; the 2-D medium keeps the physical
    sigma_a; phi0 = psi_1(x) phi0_z with phi0_z the 1-D critical state.
    Checked against this file's construction (same 1-D library calls) and
    independently by flowing.critical_sigma_a on the 1-D medium with the
    scaled nu_sigma_f, whose root must be sigma_a + D B_1^2 (1e-9). The
    axial system of mode p >= 2 carries sigma_a + D B_p^2, the
    fundamental's phi0_z, loop, return fraction r (not 1) and faces."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_ALT, W, faces, D, rf)
    fund, med2d, s = my_fundamental(name, loop, N_ALT, W, faces, D, rf)
    G, Dg, sa, nsf, _ = groups_of(med2d)
    med0 = material(name, D)[0]
    assert ms.width_cm == W and ms.height_cm == H and ms.G == G
    record_property('e_nu_scale', abs(ms.nu_scale-s)/s)
    record_property('e_phi0', _rel(ms.fundamental.phi0, fund.phi0))
    assert abs(ms.nu_scale-s) <= 1e-13*s
    assert np.allclose(groups_of(ms.medium)[3], nsf, rtol=1e-14, atol=0)
    assert np.allclose(groups_of(ms.medium)[3], s*groups_of(med0)[3], rtol=1e-12, atol=0)
    assert np.array_equal(groups_of(ms.medium)[2], groups_of(med0)[2])     # physical sigma_a
    b1 = (math.pi/W)**2
    sa1 = sa+Dg*b1
    assert np.allclose(groups_of(ms.fundamental.medium)[2], sa1, rtol=1e-15, atol=0)
    assert np.abs(ms.fundamental.phi0-fund.phi0).max() <= 1e-14*np.abs(fund.phi0).max()
    med1 = dict(material(name, D)[0], sigma_a=_value(sa1), nu_sigma_f=_value(nsf))
    root = flowing.critical_sigma_a(med1, material(name, D)[1], H, loop, rf,
                                    left=faces[0], right=faces[1])
    root = np.atleast_1d(root if G == 1 else root[1])
    record_property('e_root', _rel(root, sa1))
    assert np.abs(root-sa1).max() <= 1e-9*np.abs(sa1).max(), (root, sa1)
    assert ms.fundamental.return_fraction == rf and fund.return_fraction == rf
    for p in (2, 5):
        ax = ms.axial_system(p)
        assert np.allclose(groups_of(ax.medium)[2], sa+Dg*(p*math.pi/W)**2, rtol=1e-15, atol=0)
        assert np.allclose(groups_of(ax.medium)[3], nsf, rtol=1e-15, atol=0)
        assert np.array_equal(ax.phi0, ms.fundamental.phi0)
        assert ax.loop_time_s == loop and ax.return_fraction == rf and ax.faces == faces
        assert np.allclose(ms.mode_sigma_a(p), sa+Dg*(p*math.pi/W)**2, rtol=1e-15, atol=0)
    assert ms.axial_system(1) is ms.fundamental
    x = np.array([0.0, 7.5, 35.0, 69.0])
    sf = ms.static_flux(x)
    assert sf.shape == (G, x.size, ms.n)
    assert np.abs(sf-my_psi(1, x, W)[None, :, None]*fund.phi0[:, None, :]).max() \
        <= 1e-14*np.abs(fund.phi0).max()


def alt_sources(G):
    allg = 0 if G == 1 else (1.0, 1.0)
    out = [modal.Source('abs', to_transverse(('window', 20.0, 31.0)),
                        (ns.Term('absorption', ns.window(30.0, 55.0), allg, ns.RELATIVE, 1.0),)),
           modal.Source('fis', to_transverse(('point', 47.3)),
                        (ns.Term('fission', ns.gaussian(60.0, 8.0), 0 if G == 1 else (0.0, 1.0),
                                 ns.RELATIVE, -0.7),)),
           modal.Source('ext', to_transverse(('window', 50.0, 52.0)),
                        (ns.Term('source', ns.window(10.0, 20.0), G-1, ns.SOURCE_UNIT, 1.0),)),
           modal.Source('box', to_transverse(('window', 55.0, 57.5)),
                        (ns.Term('source', ns.uniform(), 0, ns.SOURCE_UNIT, 2.0),), z0_cm=50.0),
           modal.Source('adv', to_transverse(('window', 5.0, 66.0)),
                        (ns.Term('absorption', ns.advected(), 0, ns.CROSS_SECTION_UNIT, 0.01),))]
    if G == 2:
        out.append(modal.Source('rem', to_transverse(('uniform',)),
                                (nf.RemovalTerm(1, 0, ns.RELATIVE, -1.0),
                                 ns.Term('absorption', ns.uniform(), 1, ns.RELATIVE, -1.0))))
        out.append(modal.Source('rembox', to_transverse(('window', 30.0, 33.0)),
                                (nf.RemovalTerm(1, 0, ns.CROSS_SECTION_UNIT, 4e-3),), z0_cm=20.0))
    return out


def alt_detectors(G):
    grp = None if G == 1 else (1.0, 0.5)
    el = dict(gain=2.0, time_constant_s=0.01, delay_s=0.003)
    return [incore('pt', ('point', 12.0), 'point', z=33.3, groups=grp),
            incore('win', ('window', 40.0, 60.0), 'window', z_lo=60.0, z_hi=80.0, groups=grp,
                   normalization='own'),
            incore('uni', ('uniform',), 'uniform', groups=grp, electronics=el),
            modal.PatchDetector('pr', 'right', 20.0, 37.0, groups=grp),
            modal.PatchDetector('pl', 'left', 41.0, 52.5, groups=grp, normalization='own'),
            modal.PatchDetector('pall', 'right', 0.0, 100.0, groups=grp, electronics=el)]


ALT_OMEGA = (0.1, 3.0, 300.0)
ALT_M = 6


def _rel(x, ref):
    return float(np.abs(x-ref).max()/np.abs(ref).max())


C_KAPPA = 10.0                   # the AGENTS.md near-pole rule: C kappa_1 eps, C = 10


@functools.lru_cache(maxsize=None)
def kappa_fundamental(c, n, w, transpose):
    """kappa_1 of the fundamental's FV block (transpose: of A^T, the matrix
    the adjoint route solves), from the dense inverse."""
    name, loop, faces, D, rf = c
    fund = my_fundamental(name, loop, n, W_ALT, faces, D, rf)[0]
    return p1.kappa_1(nf.system_block(fund, w), transpose=transpose)


@pytest.mark.parametrize('method', ('forward', 'adjoint'))
@pytest.mark.parametrize('c', ALT_FULL if FULL else ALT+ALT_R, ids=_alt_id)
def test_kernel_is_the_modal_sum(c, method, record_property):
    """The FV kernel at W = 70 cm, H = 100 cm, D != 1, n = 64 axial cells,
    six modes, omega in {0.1, 3, 300} rad/s, against this file's sum (M5):
    K = sum_p (K_p - K_p^(0)) + K^(0), K_p = N E T_p sum_t c_p,t r^T
    A_p^{-1} b_t from forward solves of each mode's FV block built here
    (sigma_a,g + D_g B_p^2; relative absorption by the physical sigma_a;
    the box 1/dz of a point in z; the removal element), K_p^(0) = N E T_p
    c_p L/B_p^2 and K^(0) = N E S L, L = sum_g r_g . b_n,g/D_g (neutron rows
    only), y0 = T_1 r phi0_z, E = gain exp(-i omega delay)/(1 + i omega
    tau). Sources: relative absorption (transverse window, axial window),
    relative fission (transverse point, gaussian), an external source
    (window, window), a point in z (z0 = 50 cm), an advected 1/cm
    absorption; 2-G also the void-like removal pair and a removal point in
    z. Detectors: in-core point, window ('own'), uniform (electronics),
    right and left patches ('own' on the left) and a whole-height patch.

    The reference's fundamental solve is the 50-digit exact solution
    (exact_q), the subcritical modes forward solves in double. Both methods:
    every e (whole K per detector, K_modes and K_local_modes per mode,
    K_local) <= C kappa_1 eps (C = 10, kappa_1 of the matrix the method
    solves: A_1 forward, A_1^T adjoint; the near-pole rule). The forward
    method also equals the all-double forward reference (the same splu
    solves of the same blocks) within 1e-12. kummer=False gives the plain
    sum sum_p K_p. Configurations: 2-G loop and 1-G open, and the 2-G loop
    with return fraction r = 0.9 (every mode's axial system carries r;
    REV-1eb7a7f-04); opt-in seven (also 2-G open, 1-G loop, 2-G loop with
    reflecting faces, 1-G loop with r = 0.9). Measured (owl): forward
    against the double reference <= 5.2e-16, adjoint against it <= 1.7e-14;
    against the exact reference e/(kappa_1 eps) <= 0.0074 on the seven
    configurations (1-G open, forward; 0.0018 and 0.0029 with r = 0.9),
    recorded."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_ALT, W, faces, D, rf)
    fund, med2d, _ = my_fundamental(name, loop, N_ALT, W, faces, D, rf)
    srcs, dets = alt_sources(ms.G), alt_detectors(ms.G)
    r = modal.kernel(ms, srcs, dets, ALT_OMEGA, n_modes=ALT_M, method=method, keep_modes=True)
    ref = my_kernel(fund, med2d, srcs, dets, ALT_OMEGA, ALT_M, W, per_mode=True,
                    exact_fundamental=True)
    kap = np.array([kappa_fundamental(c, N_ALT, w, method == 'adjoint') for w in ALT_OMEGA])
    tol = C_KAPPA*kap*EPS                                               # (F,)
    e = per_detector(r['K'], ref['K'])
    record_property('max_e_over_kappa_eps', float((e/(kap[:, None]*EPS)).max()))
    assert np.all(e <= tol[:, None]), (e.max(), dets[int(np.argmax(e.max(axis=0)))].name)
    e_kp = e_k0p = 0.0
    for k in range(len(ALT_OMEGA)):
        for j in range(ALT_M):
            e_kp = max(e_kp, _rel(r['K_modes'][k, j], ref['Kp'][k, j])/(kap[k]*EPS))
            e_k0p = max(e_k0p, _rel(r['K_local_modes'][k, j], ref['K0p'][k, j]))
            assert _rel(r['K_modes'][k, j], ref['Kp'][k, j]) <= tol[k], ('K_p', j+1)
            assert _rel(r['K_local_modes'][k, j], ref['K0p'][k, j]) <= 1e-12, ('K_p^(0)', j+1)
    record_property('max_e_modes_over_kappa_eps', e_kp)
    record_property('max_e_local_modes', e_k0p)
    record_property('e_local', _rel(r['K_local'], ref['K0']))
    assert _rel(r['K_local'], ref['K0']) <= 1e-12
    if method == 'forward':
        dbl = my_kernel(fund, med2d, srcs, dets, ALT_OMEGA, ALT_M, W, per_mode=True)
        record_property('max_e_vs_double', float(per_detector(r['K'], dbl['K']).max()))
        record_property('max_e_modes_vs_double',
                        max(_rel(r['K_modes'][:, j], dbl['Kp'][:, j]) for j in range(ALT_M)))
        assert per_detector(r['K'], dbl['K']).max() <= 1e-12
        for j in range(ALT_M):
            assert _rel(r['K_modes'][:, j], dbl['Kp'][:, j]) <= 1e-12, ('K_p', j+1)
    record_property('e_y0', _rel(r['y0'], ref['y0']))
    assert np.abs(r['y0']-ref['y0']).max() <= 1e-13*np.abs(ref['y0']).max()
    assert r['K'].shape == (len(ALT_OMEGA), len(dets), len(srcs)) and r['n_modes'] == ALT_M
    assert np.allclose(r['f_hz'], np.array(ALT_OMEGA)/(2*math.pi), rtol=1e-15, atol=0)
    assert np.all(r['backward_error'] <= 1e-12)
    # the advected source is flagged above omega_res = sqrt(2 lambda u eps/dx), eps = 2e-2
    lam, u, dx = ms.precursors[0]['lambda'], ms.u, H/N_ALT
    res = math.sqrt(2*lam*u*2e-2/dx)
    names = [s.name for s in srcs]
    adv = names.index('adv')
    assert list(r['advected_above_omega_res'][:, adv]) == [w > res for w in ALT_OMEGA]
    assert not np.delete(r['advected_above_omega_res'], adv, axis=1).any()
    plain = modal.kernel(ms, srcs, dets, ALT_OMEGA, n_modes=ALT_M, method=method, kummer=False)
    e = per_detector(plain['K'], ref['Kp'].sum(axis=1))
    record_property('max_e_plain_over_kappa_eps', float((e/(kap[:, None]*EPS)).max()))
    assert np.all(e <= tol[:, None])
    assert not np.any(plain['K_local'])


@pytest.mark.parametrize('c', ALT, ids=_alt_id)
def test_local_kernel(c, record_property):
    """local_kernel: K^(0) with S in closed form equals this file's N E S L
    (<= 1e-12), and with n_terms = 40 equals the truncated series
    sum_{p <= 40} T_p c_p/B_p^2 times N E L built here."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_ALT, W, faces, D, rf)
    fund, med2d, _ = my_fundamental(name, loop, N_ALT, W, faces, D, rf)
    srcs, dets = alt_sources(ms.G), alt_detectors(ms.G)
    ref = my_kernel(fund, med2d, srcs, dets, ALT_OMEGA, 1, W)
    record_property('e_closed', _rel(modal.local_kernel(ms, srcs, dets, ALT_OMEGA), ref['K0']))
    assert _rel(modal.local_kernel(ms, srcs, dets, ALT_OMEGA), ref['K0']) <= 1e-12
    K40 = modal.local_kernel(ms, srcs, dets, ALT_OMEGA, n_terms=40)
    # rescale this file's K^(0) term by term: S -> the 40-term series
    G, n = fund.G, fund.n
    Dg = groups_of(med2d)[1]
    rows = np.array([my_row(fund, med2d, d) for d in dets])
    y0 = np.array([my_y0(fund, med2d, d, W) for d in dets])
    flat = [(i, t, s.z0_cm, src_spec(s)) for i, s in enumerate(srcs) for t in s.terms]
    out = np.zeros_like(K40)
    for k, w in enumerate(ALT_OMEGA):
        fac = np.array([my_factor(d, v, w) for d, v in zip(dets, y0)])
        for i, t, z0, sh in flat:
            cross = isinstance(t, nf.RemovalTerm) or t.kind != 'source'
            b = my_forcing(fund, med2d, t, z0, w)
            L = sum(rows[:, g*n:(g+1)*n]@b[g*n:(g+1)*n]/Dg[g] for g in range(G))
            S = np.array([my_s_series(det_spec(d)[0], sh, W, cross, 40) for d in dets])
            out[k, :, i] += fac*S*L
    record_property('e_series40', _rel(K40, out))
    assert _rel(K40, out) <= 1e-12


@pytest.mark.parametrize('c', ALT[:1], ids=_alt_id)
def test_checkpoints_are_the_truncated_sums(c, record_property):
    """K_checkpoints at M' in {1, 3, 5} (of six modes) equal kernel with
    n_modes = M' (Kummer term included), to 1e-14."""
    name, loop, faces, D, rf = c
    ms = modal_sys(name, loop, N_ALT, W_ALT, faces, D, rf)
    srcs, dets = alt_sources(ms.G)[:3], alt_detectors(ms.G)
    r = modal.kernel(ms, srcs, dets, ALT_OMEGA, n_modes=ALT_M, checkpoints=[5, 1, 3])
    assert r['checkpoints'] == [1, 3, 5]
    worst = 0.0
    for i, m in enumerate((1, 3, 5)):
        ref = modal.kernel(ms, srcs, dets, ALT_OMEGA, n_modes=m)['K']
        worst = max(worst, _rel(r['K_checkpoints'][i], ref))
        assert _rel(r['K_checkpoints'][i], ref) <= 1e-14, m
    record_property('max_e', worst)


# ===========================================================================
# C2. the flag point_in_z_own_cell (REV-45f86d9-01)
# ===========================================================================

def own_cell_detectors():
    """2-G detectors around the box cells of OWN_CELL_SOURCES (n = 64, dz =
    1.5625 cm: z0 = 40.3 in cell 25 = [39.0625, 40.625], z0 = 70 in cell 44
    = [68.75, 70.3125]), each with its expected reading of the rule (True:
    the detector reads the box cell of source 'box' or 'box2' only)."""
    g = (1.0, 0.5)
    return [(incore('p_z0', ('point', 12.0), 'point', z=40.3, groups=g), 'box'),
            (incore('p_same', ('point', 30.0), 'point', z=39.5, groups=g), 'box'),
            (incore('w_in', ('window', 40.0, 60.0), 'window', z_lo=39.2, z_hi=40.5, groups=g),
             'box'),
            (incore('w_straddle', ('point', 20.0), 'window', z_lo=39.3, z_hi=41.3, groups=g),
             None),
            (incore('p_g1', ('point', 50.0), 'point', z=40.0, groups=(0.0, 1.0)), 'box'),
            (incore('p_up', ('point', 12.0), 'point', z=41.0, groups=g), None),
            (incore('p_dn', ('point', 12.0), 'point', z=38.5, groups=g), None),
            (incore('p_cell0', ('point', 12.0), 'point', z=0.5, groups=g), None),
            (modal.PatchDetector('patch_in', 'right', 39.2, 40.5, groups=g), 'box'),
            (modal.PatchDetector('patch_wide', 'left', 30.0, 50.0, groups=g), None),
            (incore('uni', ('uniform',), 'uniform', groups=g), None),
            (incore('p_z0_own', ('point', 12.0), 'point', z=40.3, groups=g,
                    normalization='own', electronics=dict(gain=2.0, delay_s=0.01)), 'box'),
            (incore('p_70', ('point', 33.0), 'point', z=69.0, groups=g), 'box2')]


def own_cell_sources():
    return [modal.external_source('box', modal.transverse_window(10.0, 12.0), z0_cm=40.3),
            modal.external_source('win', modal.transverse_window(10.0, 12.0),
                                  shape=ns.window(0.0, 2.0)),
            modal.Source('box2', modal.transverse_window(30.0, 33.0),
                         (ns.Term('absorption', ns.uniform(), (1.0, 1.0), ns.RELATIVE, 1.0),),
                         z0_cm=70.0)]


def my_own_cell(fund, med2d, dets, sources):
    """The rule written here: (D, S) True where source s has a point in z
    and detector d's axial row (my_row, any group) is nonzero in the box
    cell flowing.cell_index(mesh, z0) and zero in every other cell."""
    G, n = fund.G, fund.n
    out = np.zeros((len(dets), len(sources)), dtype=bool)
    for j, src in enumerate(sources):
        if src.z0_cm is None:
            continue
        box = my_box(fund.mesh, src.z0_cm) != 0
        for i, d in enumerate(dets):
            sup = (my_row(fund, med2d, d).reshape(G, n) != 0).any(axis=0)
            out[i, j] = bool(np.array_equal(sup, box))
    return out


def test_point_in_z_own_cell_flag(record_property):
    """kernel's point_in_z_own_cell (D, S), bool: True exactly where a
    point-in-z source is read in its own axial cell only (the domain limit
    behind G4a.5 and G4a.6; REV-45f86d9-01), 2-G loop, W = 70, n = 64, D =
    13 detectors, S = 3 sources: a point in its box cell at z0 and at
    another z of the same cell, a window inside the cell, a group-1-only
    point there (weights (0, 1)), a patch inside the cell and an 'own' point
    with electronics are flagged; a window straddling into the next cell,
    points in the cells above and below and in cell 0, a wide patch and the
    uniform detector are not, and nothing is for the windowed source
    without z0. The flags equal this file's rule and the hand list, and do
    not depend on omega, kummer, method, n_modes or normalization. No
    computed value changes: K is the forward reference sum (1e-12) and
    bitwise the checkpoint at n_modes."""
    ms = modal_sys('msr_2g_flowing', 8.0, N_ALT, W_ALT, ZF, D_2G, 1.0)
    fund, med2d, _ = my_fundamental('msr_2g_flowing', 8.0, N_ALT, W_ALT, ZF, D_2G, 1.0)
    pairs = own_cell_detectors()
    dets = [d for d, _ in pairs]
    srcs = own_cell_sources()
    names = [s_.name for s_ in srcs]
    hand = np.zeros((len(dets), len(srcs)), dtype=bool)
    for i, (_, sname) in enumerate(pairs):
        if sname is not None:
            hand[i, names.index(sname)] = True
    mine = my_own_cell(fund, med2d, dets, srcs)
    assert np.array_equal(mine, hand), (mine, hand)
    om = (0.3, 30.0)
    r = modal.kernel(ms, srcs, dets, om, n_modes=3, method='forward', checkpoints=[1, 3])
    f = r['point_in_z_own_cell']
    assert isinstance(f, np.ndarray) and f.dtype == np.bool_ and f.shape == (len(dets), len(srcs))
    assert np.array_equal(f, hand), [(d.name, names[j]) for d, row in zip(dets, f ^ hand)
                                     for j, v in enumerate(row) if v]
    for kw in (dict(kummer=False), dict(method='adjoint'), dict(n_modes=1),
               dict(omega=(5.0,)), dict(kummer=False, method='adjoint', n_modes=2)):
        kw = dict(dict(n_modes=3, method='forward', omega=om), **kw)
        o = kw.pop('omega')
        g = modal.kernel(ms, srcs, dets, o, **kw)['point_in_z_own_cell']
        assert np.array_equal(g, hand), kw
    # the flag changes no value
    assert np.array_equal(r['K'], r['K_checkpoints'][-1])
    ref = my_kernel(fund, med2d, srcs, dets, om, 3, W_ALT)
    e = per_detector(r['K'], ref['K'])
    record_property('max_e_vs_double', float(e.max()))
    assert e.max() <= 1e-12, e.max()


# ===========================================================================
# D. G4a.1: the fundamental term is the 1-D noise_field problem
# ===========================================================================

N_G4A1 = (256, 512, 1024) if FULL else (256,)
G4A1 = tuple((m, loop, n) for m, loop in TOY4 for n in N_G4A1)
OMEGA_G4A1 = OMEGA_A if FULL else OMEGA_A[::4]
OMEGA_G4A1_EXACT = OMEGA_A[::2] if FULL else (0.1, 1.0, 1e3)
G4A1_C = 10.0                    # owner 2026-10-18: C kappa_1 eps, C = 10 (AGENTS.md)
G4A1_TOL = 1e-13                 # in-core detectors (both methods), patches (forward)


def g4a1_sources(ms):
    """Relative absorption (transverse window [79, 81], uniform in z),
    relative fission (transverse point x = 30, axial window [40, 60]), a
    point in z (z0 = 50 cm, window [79, 81]) and, 2-G, the void element on
    a 1 cm channel [49.5, 50.5]."""
    G = ms.G
    allg = 0 if G == 1 else (1.0, 1.0)
    out = [modal.Source('abs', modal.transverse_window(79.0, 81.0),
                        (ns.Term('absorption', ns.uniform(), allg, ns.RELATIVE, 1.0),)),
           modal.Source('fis', modal.transverse_point(30.0),
                        (ns.Term('fission', ns.window(40.0, 60.0), allg, ns.RELATIVE, 1.0),)),
           modal.external_source('box', modal.transverse_window(79.0, 81.0), z0_cm=50.0)]
    if G == 2:
        out.append(modal.Source('void', modal.transverse_window(49.5, 50.5),
                                modal.void_terms(ms)))
    return out


def g4a1_detectors(G):
    d = d1d_detectors(G, x_t=(50.0, 80.0), faces=('right', 'left'))
    d.append(incore('elec', ('window', 70.0, 90.0), 'window', z_lo=40.0, z_hi=60.0,
                    groups=None if G == 1 else (1.0, 1.0),
                    electronics=dict(gain=3.0, time_constant_s=0.02, delay_s=0.01)))
    return d


@functools.lru_cache(maxsize=None)
def _g4a1(name, loop, n, method):
    ms = modal_sys(name, loop, n, W_TOY)
    fund, med2d, _ = my_fundamental(name, loop, n, W_TOY)
    srcs, dets = g4a1_sources(ms), g4a1_detectors(ms.G)
    r = modal.kernel(ms, srcs, dets, OMEGA_G4A1, n_modes=1, method=method, keep_modes=True)
    ref = g4a1_reference(fund, med2d, srcs, dets, OMEGA_G4A1, W_TOY, method)
    return r['K_modes'][:, 0], ref, is_patch(dets)


@pytest.mark.parametrize('method', ('forward', 'adjoint'))
@pytest.mark.parametrize('c', G4A1, ids=_tid)
def test_g4a1_fundamental_term_equals_1d(c, method, record_property):
    """Gate G4a.1 (owner decision 2026-10-18, post-results): the m = 1 term
    K_1 (K_modes[:, 0]) equals T_1 c_1 times the 1-D noise_field.kernel of
    the fundamental axial system (sigma_a + D B_1^2, the same method) with
    the 1-D detectors (in-core: the axial functional; patch: the window
    [z_lo, z_hi] with weights w_g D_g, times z_hi - z_lo), then N E: e <=
    1e-13 per detector for every in-core detector under both methods and
    for the patches under method='forward'. Patches under 'adjoint' are
    gated against the exact FV solution instead (next test); the original
    rule, every route and detector within 1e-13 of the 1-D result, is
    reported there. Toy geometry W = H = 100 cm, zero flux on z = 0, H;
    D_1D windows at x in {50, 80} and the patches on both faces; default
    n = 256 at Omega_A[::4], opt-in n in {256, 512, 1024} at Omega_A.
    Measured (owl, opt-in grid): in-core <= 2.6e-15 (adjoint) and <= 9.1e-15
    (forward, 2-G, n = 1024), patches (forward) <= 9.1e-15, a factor of 11
    below the gate; the adjoint patches, judged by the next test, reach
    1.38e-12 against the 1-D result (1-G open, n = 1024)."""
    name, loop, n = c
    K1, ref, patch = _g4a1(name, loop, n, method)
    e = per_detector(K1, ref)
    record_property('max_e_incore', float(e[:, ~patch].max()))
    record_property('max_e_patch', float(e[:, patch].max()))
    assert e[:, ~patch].max() <= G4A1_TOL, e[:, ~patch].max()
    if method == 'forward':
        assert e[:, patch].max() <= G4A1_TOL, e[:, patch].max()


@functools.lru_cache(maxsize=None)
def _exact_patch(name, loop, n, w):
    ms = modal_sys(name, loop, n, W_TOY)
    fund, med2d, _ = my_fundamental(name, loop, n, W_TOY)
    srcs = g4a1_sources(ms)
    pats = [d for d in g4a1_detectors(ms.G) if isinstance(d, modal.PatchDetector)]
    K, be = exact_patch_kernel(fund, med2d, srcs, pats, w, W_TOY)
    kap = p1.kappa_1(nf.system_block(fund, w), transpose=True)
    return K, be, kap


@pytest.mark.parametrize('c', G4A1, ids=_tid)
def test_g4a1_adjoint_patches_vs_exact_fv(c, record_property):
    """Gate G4a.1, patches under the adjoint method (owner decision
    2026-10-18, post-results; the AGENTS.md near-pole rule): K_1 of every
    patch against the 50-digit exact solution of the fundamental's FV
    system (tests/test_noise_field_p1.py's decimal solver: block Thomas,
    the loop corner by Sherman-Morrison-Woodbury, every double entry read
    exactly; backward error <= 1e-40), the patch rows w_g D_g overlap and
    T_1 c_1 applied in decimal: e <= C kappa_1 eps per detector, C = 10,
    eps = 2^-52, kappa_1 the condition number of the transposed block the
    adjoint route solves (A^T: ||A||_inf ||A^-1||_inf, the norm of A^-1
    from its dense inverse). The original rule (1e-13 against the 1-D
    noise_field result) is recorded, not asserted (it fails: 1.7e-13 at n =
    256, 1-G loop). Default n = 256 at 0.1, 1 and 1e3 rad/s; opt-in every
    n of the test above at Omega_A[::2]. Measured (owl): e/(kappa_1 eps)
    <= 0.0181 at n = 256 (default) and <= 0.084 on the opt-in grid (1-G
    loop, n = 1024), a factor of 119 below C; the original rule's e up to
    1.38e-12 (1-G open, n = 1024; 1.7e-13 at n = 256, 1-G loop)."""
    name, loop, n = c
    ms = modal_sys(name, loop, n, W_TOY)
    srcs = g4a1_sources(ms)
    dets = g4a1_detectors(ms.G)
    pats = [d for d in dets if isinstance(d, modal.PatchDetector)]
    r = modal.kernel(ms, srcs, pats, OMEGA_G4A1_EXACT, n_modes=1, method='adjoint',
                     keep_modes=True)
    worst = 0.0
    for k, w in enumerate(OMEGA_G4A1_EXACT):
        Kx, be, kap = _exact_patch(name, loop, n, float(w))
        assert be <= 1e-40 and kap >= 1
        e = per_detector(r['K_modes'][k:k+1, 0], Kx[None])
        worst = max(worst, float(e.max()/(kap*EPS)))
        assert np.all(e <= G4A1_C*kap*EPS), (w, e.max(), kap)
    record_property('max_e_over_kappa_eps', worst)
    # the original rule (reported): adjoint patches against the 1-D result
    K1, ref, patch = _g4a1(name, loop, n, 'adjoint')
    e = per_detector(K1, ref)
    record_property('original_rule_max_e_patch_adjoint', float(e[:, patch].max()))
    assert np.all(np.isfinite(e))


# ===========================================================================
# E. G4a.2: the swap identity of the static-fuel closed forms
# ===========================================================================

FIXTURE = Path(__file__).resolve().parent/'fixtures'/'modal_p4a_references.json'
G4A2_SOURCES = ((30.0, 40.0), (80.0, 65.0))
G4A2_OMEGA = (0.1, 1.0, 10.0, 100.0)
G4A2_M = 400


def _sfg(med, pre, x, z, x0, z0, w, W, route, M=G4A2_M):
    return modal.static_fuel_green(x, z, x0, z0, w, width_cm=W, height_cm=H, medium=med,
                                   precursors=pre, n_modes=M, route=route)


@pytest.mark.parametrize('name', MATS)
def test_g4a2_swap_identity(name, record_property):
    """Gate G4a.2: the transverse-mode sum (400 modes, axial closed form per
    mode with sigma_a,g + D_g B_p^2) against the axial-mode sum (400 modes,
    the transverse closed form per mode with sigma_a,g + D_g (q pi/H)^2),
    static_fuel_green, W = H = 100 cm: sources (30, 40) and (80, 65) cm,
    the 9 x 9 interior grid points with |x - x0| >= 5 and |z - z0| >= 5 cm,
    omega in {0.1, 1, 10, 100} rad/s: e <= 1e-6 per group pair. The medium
    is supplied (static_medium_2d: the critical rectangle at u = 0). Each
    route also equals this file's closed forms (1-G: g(kappa)/D; 2-G: the
    eigen-decomposition of D^-1 A) within 1e-11 per pair. Measured (owl):
    swap <= 1.5e-15, routes against this file <= 2.2e-14."""
    med, pre = static_medium_2d(name, W_TOY)
    worst = w_mine = 0.0
    for x0, z0 in G4A2_SOURCES:
        x, z = grid_points(W_TOY, x0, z0)
        for w in G4A2_OMEGA:
            Rt = _sfg(med, pre, x, z, x0, z0, w, W_TOY, 'transverse')
            Ra = _sfg(med, pre, x, z, x0, z0, w, W_TOY, 'axial')
            e = e_pairs(Rt, Ra)
            worst = max(worst, float(e.max()))
            assert e.max() <= 1e-6, (x0, z0, w, e)
            if w in (0.1, 100.0):
                mt = my_static_green(med, pre, x, z, x0, z0, w, W_TOY, G4A2_M, 'transverse')
                ma = my_static_green(med, pre, x, z, x0, z0, w, W_TOY, G4A2_M, 'axial')
                w_mine = max(w_mine, float(e_pairs(Rt, mt).max()), float(e_pairs(Ra, ma).max()))
                assert e_pairs(Rt, mt).max() <= 1e-11, (x0, z0, w)
                assert e_pairs(Ra, ma).max() <= 1e-11, (x0, z0, w)
    record_property('max_e_swap', worst)
    record_property('max_e_routes_vs_mine', w_mine)


@pytest.mark.parametrize('name', MATS)
def test_g4a2_swap_identity_w_ne_h(name, record_property):
    """The swap identity and this file's closed forms at W = 70 cm, H = 100
    cm (a width/height exchange in either route is invisible at W = H):
    sources (21, 40), (56, 65) cm on the scaled grid, e <= 1e-6 (swap) and
    <= 1e-11 (routes against this file). Default: the first source at 0.1
    and 10 rad/s; opt-in both sources at every G4a.2 omega."""
    W = W_ALT
    med, pre = static_medium_2d(name, W)
    srcs = ((21.0, 40.0), (56.0, 65.0)) if FULL else ((21.0, 40.0),)
    w_swap = w_mine = 0.0
    for x0, z0 in srcs:
        x, z = grid_points(W, x0, z0)
        for w in (G4A2_OMEGA if FULL else (0.1, 10.0)):
            Rt = _sfg(med, pre, x, z, x0, z0, w, W, 'transverse')
            Ra = _sfg(med, pre, x, z, x0, z0, w, W, 'axial')
            assert e_pairs(Rt, Ra).max() <= 1e-6, (x0, z0, w)
            mt = my_static_green(med, pre, x, z, x0, z0, w, W, G4A2_M, 'transverse')
            ma = my_static_green(med, pre, x, z, x0, z0, w, W, G4A2_M, 'axial')
            w_swap = max(w_swap, float(e_pairs(Rt, Ra).max()))
            w_mine = max(w_mine, float(e_pairs(Rt, mt).max()), float(e_pairs(Ra, ma).max()))
            assert e_pairs(Rt, mt).max() <= 1e-11 and e_pairs(Ra, ma).max() <= 1e-11
    record_property('max_e_swap', w_swap)
    record_property('max_e_routes_vs_mine', w_mine)


def _fixture():
    with open(FIXTURE) as f:
        return json.load(f)


def test_g4a2_mpmath_series_fixture(record_property):
    """G4a.2 against the test author's own mpmath series (tests/fixtures/
    make_modal_p4a_references.py, 40 digits, 400 modes per route; case A
    the card's toy W = H = 100 cm, D = 1, source (30, 40), 1 rad/s; case B
    W = 70 cm, D = 1.7, source (21, 40), 10 rad/s; sigma_a = nu_sigma_f -
    D ((pi/W)^2 + (pi/H)^2)): each static_fuel_green route and this file's
    closed forms within 1e-12 of the mpmath sum of the same route; the
    mpmath routes agree with each other within 1e-20 (both converged)."""
    fx = _fixture()
    assert fx['n_modes'] == G4A2_M and len(fx['cases']) == 2
    base, pre = material('msr_1g_flowing')
    w_mod = w_mine = 0.0
    for c in fx['cases']:
        med = dict(base, D=c['D'], sigma_a=float(c['sigma_a_repr']))
        assert float(c['sigma_a_repr']) == \
            c['nu_sigma_f']-c['D']*((math.pi/c['W'])**2+(math.pi/c['H'])**2)
        assert (c['v'], c['nu_sigma_f'], c['beta'], c['lam']) == \
            (float(base['v']), float(base['nu_sigma_f']), float(pre[0]['beta']),
             float(pre[0]['lambda']))
        pts = np.array(c['points'])
        refs = {}
        for route in ('transverse', 'axial'):
            ref = np.array([complex(float(a), float(b)) for a, b in c[route]])
            refs[route] = ref
            mod = modal.static_fuel_green(pts[:, 0], pts[:, 1], c['x0'], c['z0'], c['omega'],
                                          width_cm=c['W'], height_cm=c['H'], medium=med,
                                          precursors=pre, n_modes=G4A2_M,
                                          route=route)[:, 0, 0]
            mine = my_static_green(med, pre, pts[:, 0], pts[:, 1], c['x0'], c['z0'],
                                   c['omega'], c['W'], G4A2_M, route)[:, 0, 0]
            w_mod, w_mine = max(w_mod, float(_e(mod, ref))), max(w_mine, float(_e(mine, ref)))
            assert _e(mod, ref) <= 1e-12, (c['name'], route, _e(mod, ref))
            assert _e(mine, ref) <= 1e-12, (c['name'], route)
        with localcontext() as ctx:
            ctx.prec = 40
            t = [(Decimal(a), Decimal(b)) for a, b in c['transverse']]
            a = [(Decimal(u), Decimal(v)) for u, v in c['axial']]
            num = max(((x[0]-y[0])**2+(x[1]-y[1])**2).sqrt() for x, y in zip(t, a))
            den = max((y[0]**2+y[1]**2).sqrt() for y in a)
            assert num/den <= Decimal('1e-20'), (c['name'], num/den)
    record_property('max_e_module_vs_mpmath', w_mod)
    record_property('max_e_mine_vs_mpmath', w_mine)


def _mpmath_python():
    import shutil
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')
           and k != 'PYTHONPATH'}
    for cand in ('python3',):
        exe = shutil.which(cand)
        if exe and subprocess.run([exe, '-I', '-c', 'import mpmath'], capture_output=True,
                                  env=env).returncode == 0:
            return exe, env
    return None, env


@full_only
def test_g4a2_fixture_regenerates(tmp_path):
    """Opt-in: the generator, run by a python with mpmath (python3 on PATH;
    skipped without one), reproduces the stored fixture's cases exactly
    (every input and every 30-digit value)."""
    import subprocess
    exe, env = _mpmath_python()
    if exe is None:
        pytest.skip('no python with mpmath found')
    out = tmp_path/'ref.json'
    gen = FIXTURE.parent/'make_modal_p4a_references.py'
    subprocess.run([exe, '-I', str(gen), str(out)], check=True, env=env)
    new, old = json.loads(out.read_text()), _fixture()
    assert new['cases'] == old['cases']


# ===========================================================================
# F. G4a.3: the Kummer-accelerated sum against the plain sum
# ===========================================================================

G4A3 = (tuple((m, loop, 256, w) for m, loop in TOY4 for w in (0.1, 10.0, 1e3)) if FULL
        else (('msr_1g_flowing', 8.0, 64, 1e3),))
G4A3_M = 256                     # the implementer's preregistered M (the card leaves M unstated)
G4A3_PLAIN = 4000
G4A3_TOL = 1e-5
G4A3_FACTOR = 5.0                # the accelerated sum beats the plain sum at the same M by >= 5


def g4a3_points(G):
    grp = None if G == 1 else (1.0, 1.0)
    return [incore(f'x{x:g}z{z:g}', ('point', x), 'point', z=z, groups=grp)
            for x in (20.0, 50.0, 80.0) for z in (15.0, 30.0, 45.0, 50.0, 60.0, 75.0, 90.0)]


@pytest.mark.parametrize('c', G4A3, ids=_tid)
def test_g4a3_kummer_vs_plain_4000(c, record_property):
    """Gate G4a.3 (second part): a source on a 2 cm transverse window [79,
    81] with a 10 cm axial window [45, 55] (an external source and a
    relative absorption), in-core point detectors x in {20, 50, 80}, z in
    {15, 30, 45, 50, 60, 75, 90} (the source region included): the
    Kummer-accelerated sum at M = 256 against the plain sum with 4000
    modes, e <= 1e-5 per detector. The check must tell an accelerated sum
    from a plain one (REV-1eb7a7f-03), so two more assertions: the plain
    sum truncated at the same M misses the 4000-mode sum by at least 5
    times the accelerated sum's error, in every case; and at 1e3 rad/s
    (the default case, and every opt-in configuration) the plain sum at M
    fails the 1e-5 bound itself. The smallest power of 2 at which the
    accelerated sum passes is recorded. Default: 1-G loop, n = 64, 1e3
    rad/s; opt-in the four toy configurations at n = 256 and 0.1, 10, 1e3
    rad/s.

    The choice of M (the card leaves it unstated): the implementer's
    preregistered M = 256. The first version of this test gated M = 512,
    chosen by the test author after the opt-in measurement at M = 256 had
    given 4.6e-6 (1-G loop, n = 256, 1e3 rad/s, the point x = 20, z = 45:
    a factor of 2.2 below the tolerance; a truncation error, the same on
    both kernels), and its default case (1-G loop, n = 64, 1 rad/s) could
    not tell the sums apart (the plain sum alone was within 1.3e-6 at M =
    256). The round-1 review restored M = 256 with a discriminating case.

    Measured (owl, own driver, 1eb7a7f): opt-in, accelerated at M = 256 at
    most 4.61e-6 (1-G loop, 1e3 rad/s; 4.59e-6 open; 2-G 1.72e-6), at M =
    512 3.09e-7, at M = 1024 5.5e-8; the plain sum at M = 256 9.75e-5
    (1-G) and 1.64e-5 (2-G) at 1e3 rad/s, and <= 3.0e-6 at 0.1 and 10
    rad/s; the plain-to-accelerated ratio at M = 256 is 9.5 (2-G, 1e3
    rad/s) to 21 (1-G, 1e3 rad/s), 11 at 0.1 and 10 rad/s, so the factor
    5 holds with a margin of 1.9; the plain sum at 4000 modes is within
    3.9e-8 of 8000. Default: accelerated 3.68e-7 at M = 256 (a factor of
    27 below the gate; 1.6e-5 at M = 128), plain 9.75e-5 at M = 256 (a
    factor of 9.8 above it; ratio 265), plain 4000 within 3.8e-8 of
    8000."""
    name, loop, n, w = c
    ms = modal_sys(name, loop, n, W_TOY)
    srcs = [modal.external_source('ext', modal.transverse_window(79.0, 81.0),
                                  shape=ns.window(45.0, 55.0)),
            modal.Source('abs', modal.transverse_window(79.0, 81.0),
                         (ns.Term('absorption', ns.window(45.0, 55.0),
                                  0 if ms.G == 1 else (1.0, 1.0), ns.RELATIVE, 1.0),))]
    dets = g4a3_points(ms.G)
    pl = modal.kernel(ms, srcs, dets, [w], n_modes=G4A3_PLAIN, kummer=False,
                      checkpoints=[G4A3_M])
    plain = pl['K']
    cps = [8, 16, 32, 64, 128]
    acc = modal.kernel(ms, srcs, dets, [w], n_modes=G4A3_M, checkpoints=cps)
    e = float(per_detector(acc['K'], plain).max())
    e_plain = float(per_detector(pl['K_checkpoints'][0], plain).max())
    record_property('max_e_at_M', e)
    record_property('max_e_plain_at_M', e_plain)
    passing = [m for m, Kc in zip(cps, acc['K_checkpoints'])
               if per_detector(Kc, plain).max() <= G4A3_TOL]
    record_property('smallest_passing_M', passing[0] if passing else G4A3_M)
    assert e <= G4A3_TOL, e
    assert e_plain >= G4A3_FACTOR*e, (e_plain, e)
    if w == 1e3:
        assert e_plain > G4A3_TOL, e_plain


# ===========================================================================
# G. G4a.4: the FV route per mode
# ===========================================================================

N_G4A4 = 1024
G4A4A = (tuple((m, s, w) for m in MATS for s in G4A2_SOURCES for w in G4A2_OMEGA) if FULL
         else tuple((m, G4A2_SOURCES[0], w) for m in MATS for w in (0.1, 100.0)))
G4A4A_M = G4A2_M if FULL else 96


@pytest.mark.parametrize('c', G4A4A, ids=_tid)
def test_g4a4_static_fuel_fv_vs_closed_form(c, record_property):
    """Gate G4a.4 (first part): fv_green (noise_field.green_map per mode, the
    unit-strength box in the cell of z0) at u = 1e-8 cm/s, n = 1024 axial,
    open inlet, the static medium supplied (static_medium_2d; no
    criticality search), against the closed-form route static_fuel_green at
    the cell centres of the cells holding the points and z0 (rule K1), and
    against this file's closed form: e <= 2e-3 per group pair, G4a.2's
    points. Both routes use the same modes (default 96, opt-in 400: the
    points are >= 5 cm from the source, so both series are converged far
    below the gate). Default: source (30, 40) at 0.1 and 100 rad/s;
    opt-in G4a.2's grid. Measured (owl): 1-G 1.5e-5, 2-G 2.6e-5."""
    name, (x0, z0), w = c
    med, pre = static_medium_2d(name, W_TOY)
    m = slab_1d(H, N_G4A4)
    x, z = grid_points(W_TOY, x0, z0)
    fv = modal.fv_green(W_TOY, m, med, pre, w, None, 1.0, x=x, z=z, x0=x0, z0=z0,
                        n_modes=G4A4A_M)
    cells = [flowing.cell_index(m, v) for v in z]
    zc, z0c = m.cell_centers[cells], float(m.cell_centers[flowing.cell_index(m, z0)])
    assert np.array_equal(fv['cells'], cells) and fv['z0_cell_cm'] == z0c
    cf = _sfg(med, pre, x, zc, x0, z0c, w, W_TOY, 'transverse', G4A4A_M)
    mine = my_static_green(med, pre, x, zc, x0, z0c, w, W_TOY, G4A4A_M, 'transverse')
    e1, e2 = e_pairs(fv['response'], cf).max(), e_pairs(fv['response'], mine).max()
    record_property('max_e', float(max(e1, e2)))
    assert e1 <= 2e-3 and e2 <= 2e-3, (e1, e2)


G4A4B = TOY4 if FULL else (('msr_1g_flowing', 8.0), ('msr_2g_flowing', None))
G4A4B_OMEGA = OMEGA_A3 if FULL else (0.1, 10.0, 1e3)
G4A4B_M = 128 if FULL else 32


def g4a4_detectors(G):
    """In-core D_1D windows at x in {20, 50, 80} and the six patches on x = W
    (absolute), per group weight set."""
    return d1d_detectors(G, x_t=(20.0, 50.0, 80.0), faces=('right',), norms=('absolute',))


@pytest.mark.parametrize('c', G4A4B, ids=_tid)
def test_g4a4_flowing_fv_vs_exact(c, record_property):
    """Gate G4a.4 (second part): u = 20 cm/s, critical toy system (W = H =
    100 cm, zero flux, loop 8 s or open), an external source on the 2 cm
    transverse window [79, 81] at a point in z, z0 = 50 cm (a box in FV):
    kernel (FV, n = 1024 axial) against exact_kernel (point_source_response
    per mode at the box cell's centre) with the same modes: e <= 2e-2 per
    detector for the in-core windows and the six patches (5 cm at z =
    100(2k - 1)/12 on x = W; z0 lies in none). Default: 1-G loop and 2-G
    open at 0.1, 10, 1e3 rad/s with 32 modes; opt-in the four
    configurations on Omega_A3 with 128 modes. Measured (owl): default 8.25e-3
    (2-G open, 0.1 rad/s; the FV sits O(dx) off its own criticality) and
    4.7e-4 (1-G loop); opt-in 3.3e-3, 6.5e-3, 3.5e-3 and 8.25e-3 (1-G loop,
    1-G open, 2-G loop, 2-G open), a factor of 2.4 below the gate at worst
    (a discretization error, not roundoff)."""
    name, loop = c
    ms = modal_sys(name, loop, N_G4A4, W_TOY)
    src = modal.external_source('box', modal.transverse_window(79.0, 81.0), z0_cm=50.0)
    dets = g4a4_detectors(ms.G)
    fv = modal.kernel(ms, [src], dets, G4A4B_OMEGA, n_modes=G4A4B_M)['K']
    ex = modal.exact_kernel(ms, [src], dets, G4A4B_OMEGA, n_modes=G4A4B_M)
    k0 = flowing.cell_index(ms.mesh, 50.0)
    assert ex['source_centres_cm'] == [float(ms.mesh.cell_centers[k0])]
    e = per_detector(fv, ex['K'])
    patch = is_patch(dets)
    record_property('max_e_incore', float(e[:, ~patch].max()))
    record_property('max_e_patch', float(e[:, patch].max()))
    assert e.max() <= 2e-2, (e.max(), dets[int(np.argmax(e.max(axis=0)))].name)


# ===========================================================================
# H. G4a.5: symmetry; mirror pairs at W != H
# ===========================================================================

G4A5 = TOY4 if FULL else (('msr_1g_flowing', 8.0), ('msr_2g_flowing', None))
G4A5_OMEGA = OMEGA_A3 if FULL else (0.1, 10.0, 1e3)


def _pairs_e(K, pairs):
    """max over pairs of max_s |K_a - K_b| / max_s |K_b| (per omega)."""
    return max(float((np.abs(K[:, a]-K[:, b]).max(axis=1)/np.abs(K[:, b]).max(axis=1)).max())
               for a, b in pairs)


G4A5_N, G4A5_M = 128, 64        # the stated setting (owner 2026-10-18: "State the mesh")
G4A5_TOL = 1e-12


def g4a5_setting(G):
    """G4a.5's sources and mirror pairs: (sources, detectors, pairs)."""
    allg = 0 if G == 1 else (1.0, 1.0)
    grp = None if G == 1 else (1.0, 1.0)
    srcs = [modal.Source('abs', modal.transverse_window(49.0, 51.0),
                         (ns.Term('absorption', ns.window(40.0, 60.0), allg, ns.RELATIVE, 1.0),)),
            modal.external_source('box', modal.transverse_window(49.0, 51.0), z0_cm=50.0)]
    dets, pairs = [], []
    for x in (20.0, 35.0):
        for z in (30.0, 50.0, 70.0):
            pairs.append((len(dets), len(dets)+1))
            dets += [incore(f'a{x:g}-{z:g}', ('point', x), 'point', z=z, groups=grp),
                     incore(f'b{x:g}-{z:g}', ('point', W_TOY-x), 'point', z=z, groups=grp)]
    pairs.append((len(dets), len(dets)+1))
    dets += [incore('wa', ('window', 10.0, 20.0), 'window', z_lo=40.0, z_hi=60.0, groups=grp),
             incore('wb', ('window', 80.0, 90.0), 'window', z_lo=40.0, z_hi=60.0, groups=grp)]
    for k, zc in enumerate(Z_PATCH):
        pairs.append((len(dets), len(dets)+1))
        dets += [modal.PatchDetector(f'l{k}', 'left', zc-2.5, zc+2.5, groups=grp),
                 modal.PatchDetector(f'r{k}', 'right', zc-2.5, zc+2.5, groups=grp)]
    return srcs, dets, pairs


def g4a5_e(name, loop, n=G4A5_N, n_modes=G4A5_M, omegas=None):
    """G4a.5's e (max over the mirror pairs, sources and omegas) and the
    worst pair's first detector name."""
    return _g4a5(name, loop, n, n_modes,
                 tuple(float(w) for w in (G4A5_OMEGA if omegas is None else omegas)))


@functools.lru_cache(maxsize=None)
def _g4a5(name, loop, n, n_modes, omegas):
    ms = modal_sys(name, loop, n, W_TOY)
    srcs, dets, pairs = g4a5_setting(ms.G)
    K = modal.kernel(ms, srcs, dets, omegas, n_modes=n_modes)['K']
    es = [_pairs_e(K, [pr]) for pr in pairs]
    i = int(np.argmax(es))
    return float(es[i]), dets[pairs[i][0]].name


@pytest.mark.parametrize('c', G4A5, ids=_tid)
def test_g4a5_symmetric_source_mirrored_detectors(c, record_property):
    """Gate G4a.5: sources on x0 = W/2 (a relative absorption on the window
    [49, 51] with the axial window [40, 60], and an external point in z at
    z0 = 50 cm on the same window), toy system, n = 128 axial cells and 64
    modes with the Kummer term (the stated setting): mirrored detectors
    (in-core points x and W - x at z in {30, 50, 70}, windows [10, 20] and
    [80, 90], the left and right patches of each axial window) equal
    within 1e-12. Default: 1-G loop and 2-G open at 0.1, 10 and 1e3 rad/s;
    opt-in the four configurations on Omega_A3. Measured (owl, both grids,
    both kernels): 1.139e-13 (1-G), 4.4e-14 (2-G), a factor of 8.8 below
    the gate.

    The setting is part of the check (owner decision 2026-10-18, "State
    the mesh"; the rule is unchanged): the pairs on the box source's axial
    line z = 50 cm grow with n, about linearly, because an on-line box
    read's Kummer local term cancels against the remainder (|K^(0)| 204.8
    against |K| 0.0941 at the point (20, 50), 1e3 rad/s, n = 1024). 1-G 8
    s loop, the default omegas (Omega_A3 gives the same maxima), own
    driver on 1eb7a7f: n = 128 with 64 modes 1.139e-13 (the pair at x = 20,
    z = 50); n = 512 with 128 modes 4.18e-13 (x = 35, z = 50); n = 1024
    with 256 modes 1.51e-12 (x = 20, z = 50), above the 1e-12 of the rule,
    which is not changed: G4a.5 is stated at n = 128 with 64 modes, and
    finer meshes are outside it (the verifier's measurement, reproduced)."""
    name, loop = c
    e, worst = g4a5_e(name, loop)
    record_property('max_e', e)
    record_property('worst_pair', worst)
    assert e <= G4A5_TOL, (e, worst)


@pytest.mark.parametrize('c', ALT, ids=_alt_id)
def test_mirror_pairs_at_w_ne_h(c, record_property):
    """Off-centre sources (W = 70 cm): the reading of a detector for a source
    equals the reading of the mirrored detector (x -> W - x, left <-> right
    face) for the mirrored source, within 1e-12, with the Kummer term (24
    modes): sources a relative absorption on [12, 19] (axial window [30,
    55]) and an external point in z (z0 = 30 cm) on [12, 19], and their
    mirrors on [51, 58]; detectors in-core points 20 <-> 50, windows [5, 15]
    <-> [55, 65], and patches left <-> right. The static readings of a
    left and a right patch are equal and positive."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_ALT, W, faces, D, rf)
    G = ms.G
    allg = 0 if G == 1 else (1.0, 1.0)
    grp = None if G == 1 else (1.0, 0.5)

    def srcs(shape):
        return [modal.Source('abs', to_transverse(shape),
                             (ns.Term('absorption', ns.window(30.0, 55.0), allg, ns.RELATIVE, 1.0),)),
                modal.external_source('box', to_transverse(shape), z0_cm=30.0)]

    def dets(m):
        f = (lambda s: mirror(W, s)) if m else (lambda s: s)
        lr = ('right', 'left') if m else ('left', 'right')
        return [incore('p', f(('point', 20.0)), 'point', z=45.0, groups=grp),
                incore('w', f(('window', 5.0, 15.0)), 'window', z_lo=10.0, z_hi=40.0, groups=grp),
                modal.PatchDetector('pa', lr[0], 20.0, 37.0, groups=grp),
                modal.PatchDetector('pb', lr[1], 60.0, 75.0, groups=grp)]

    sh = ('window', 12.0, 19.0)
    K = modal.kernel(ms, srcs(sh), dets(False), ALT_OMEGA, n_modes=24)['K']
    Km = modal.kernel(ms, srcs(mirror(W, sh)), dets(True), ALT_OMEGA, n_modes=24)['K']
    record_property('max_e', float(per_detector(K, Km).max()))
    assert per_detector(K, Km).max() <= 1e-12, per_detector(K, Km).max()
    y = modal.static_readings(ms, [modal.PatchDetector('l', 'left', 20.0, 37.0, groups=grp),
                                   modal.PatchDetector('r', 'right', 20.0, 37.0, groups=grp)])
    record_property('e_static', abs(y[0]-y[1])/y[0])
    assert y[0] > 0 and abs(y[0]-y[1]) <= 1e-15*y[0]


# ===========================================================================
# I. G4a.6: convergence in the number of modes
# ===========================================================================

G4A6 = (tuple((m, loop) for m, loop in TOY4) if FULL
        else (('msr_1g_flowing', 8.0), ('msr_2g_flowing', None)))
G4A6_N = 256 if FULL else 128
G4A6_OMEGA = tuple(OMEGA_A3[::2]) if FULL else (0.1, 10.0, 1e3)
G4A6_MAX = 2048 if FULL else 256
G4A6_TOL = {'patch': 1e-5, 'incore': 1e-6}


def doubling_ratios(Kc, cps):
    """[max over detectors and sources of max_f |K(2M) - K(M)| / max_f
    |K(2M)|] for M = cps[0], ..., cps[-2] (Kc (C, F, D, S) at checkpoints
    that double)."""
    out = []
    for i in range(len(cps)-1):
        assert cps[i+1] == 2*cps[i]
        d = np.abs(Kc[i+1]-Kc[i]).max(axis=0)
        ref = np.abs(Kc[i+1]).max(axis=0)
        out.append(float((d/ref).max()))
    return out


def converged_m(Kc, cps, tol):
    """The strict rule (REV-1eb7a7f-02): the smallest checkpoint M whose
    M-vs-2M ratio and every later one (up to the last pair, cps[-2] vs
    cps[-1]) are <= tol; (None, ratios) when the last pair fails. A first
    passing pair followed by a failing one does not count (a non-monotone
    series). Returns (M, the list of doubling_ratios)."""
    ratios = doubling_ratios(Kc, cps)
    M = None
    for i in range(len(ratios)-1, -1, -1):
        if ratios[i] > tol:
            break
        M = cps[i]
    return M, ratios


def test_converged_m_is_strict():
    """converged_m on synthetic series with prescribed doubling ratios:
    the verifier's non-monotone example (1-G 8 s loop, n = 1024, a box
    source read at (90, 50): ratios 9.5e-3, 4.2e-7, 9.5e-5, 1.5e-6, 3.4e-7
    at M = 64, ..., 1024, tol 1e-6) converges at M = 1024, not at the first
    passing M = 128; a monotone series at its first passing M; a series
    whose last pair fails at None; ratios measured relative to max_f
    |K(2M)| per detector and source, worst over them."""
    cps = [64, 128, 256, 512, 1024, 2048]

    def series(ratios, extra=None):
        v = [1.0]
        for r in reversed(ratios):
            v.insert(0, v[0]*(1.0-r))          # |v_{i+1} - v_i|/|v_{i+1}| = r
        Kc = np.array(v, dtype=complex)[:, None, None, None]*np.ones((1, 2, 1, 1))
        if extra is not None:                  # a second detector, ratios `extra`
            w = [3.0]
            for r in reversed(extra):
                w.insert(0, w[0]*(1.0+r))
            Kc = np.concatenate([Kc, np.array(w, dtype=complex)[:, None, None, None]
                                 * np.ones((1, 2, 1, 1))], axis=2)
        return Kc

    nonmono = [9.5e-3, 4.2e-7, 9.5e-5, 1.5e-6, 3.4e-7]
    M, rat = converged_m(series(nonmono), cps, 1e-6)
    assert M == 1024 and np.allclose(rat, nonmono, rtol=1e-6, atol=0), (M, rat)
    assert converged_m(series([1e-2, 1e-4, 1e-6, 1e-8, 1e-9]), cps, 1e-5)[0] == 256
    assert converged_m(series([1e-2, 1e-7, 1e-8, 1e-9, 2e-6]), cps, 1e-6)[0] is None
    assert converged_m(series([1e-7]*5), cps, 1e-6)[0] == 64
    # the worst detector decides: the second detector fails at M = 512
    M, rat = converged_m(series([1e-2, 1e-8, 1e-8, 1e-8, 1e-8],
                                extra=[1e-2, 1e-8, 1e-8, 5e-5, 1e-8]), cps, 1e-6)
    assert M == 1024 and rat[3] > 1e-6


def on_axial_line(d, z0):
    """True when detector d reads on the axial line z = z0 of a point-in-z
    source: an in-core point at z0, or an in-core window or a patch whose
    axial window holds z0."""
    if isinstance(d, modal.PatchDetector):
        return d.z_lo_cm <= z0 <= d.z_hi_cm
    if d.kind == 'point':
        return d.z_cm == z0
    if d.kind == 'window':
        return d.z_lo_cm <= z0 <= d.z_hi_cm
    return True                                    # uniform: every line


@pytest.mark.parametrize('c', G4A6, ids=_tid)
def test_g4a6_convergence_in_modes(c, record_property):
    """Gate G4a.6 (owner decision 2026-10-18, post-results: point-in-z
    sources read on their own axial line leave the set, per M5's domain
    statement; original: the full fixed set): M against 2M modes, <= 1e-5
    relative to max|K| (per detector and source, over the frequencies) for
    the ex-core patches and <= 1e-6 for the in-core detectors, with M <=
    1024; the M is recorded per case (configuration, source, class) with
    the strict rule (converged_m: that pair and every later one up to the
    last, 1024 vs 2048 on the opt-in grid). Set: G4a.4's point-in-z source
    (z0 = 50 cm on [79, 81]) and G4a.3's windowed source ([79, 81] x [45,
    55]); detectors the D_1D windows at x in {20, 50, 80} and the patches
    on both faces (none holds z = 50), and G4a.3's 21 in-core points. Only
    the 3 points at z = 50 cm lie on the point source's axial line: that
    source is not judged there and is judged at the other 18 (z = 15, 30,
    45, 60, 75, 90); the windowed source is judged everywhere
    (REV-1eb7a7f-01: the first version dropped all 21 points for the point
    source). The mask is the module's point_in_z_own_cell flag, asserted
    equal to this file's geometric reading (detectors on the line z = 50). Default: 1-G loop and 2-G open, n = 128, 0.1, 10 and 1e3
    rad/s, up to 256 modes (M <= 128 resolvable); opt-in the four
    configurations, n = 256, Omega_A3[::2], up to 2048 modes. Measured
    (owl, own runs on 1eb7a7f), M for (point in z: patches, in-core;
    window: patches, in-core): default 1-G loop 32, 64, 128, 128 and 2-G
    open 32, 32, 32, 64; opt-in 32, 64, 128, 256 with the loop and 32, 64,
    32, 128 open, both media (at most 256, a factor of 4 below the limit
    1024; the windowed source's in-core ratio at M = 256 is 1.08e-7 with
    the 1-G loop, a factor of 9 below 1e-6, and every later ratio is
    smaller). The verifier's non-monotone series (REV-1eb7a7f-02) is a
    unit test above (test_converged_m_is_strict)."""
    name, loop = c
    ms = modal_sys(name, loop, G4A6_N, W_TOY)
    G = ms.G
    box = modal.external_source('box', modal.transverse_window(79.0, 81.0), z0_cm=50.0)
    win = modal.external_source('win', modal.transverse_window(79.0, 81.0),
                                shape=ns.window(45.0, 55.0))
    lines = d1d_detectors(G, x_t=(20.0, 50.0, 80.0), faces=('right', 'left'),
                          norms=('absolute',))
    dets = lines+g4a3_points(G)
    online = np.array([on_axial_line(d, box.z0_cm) for d in dets])
    assert [d.name for d, o in zip(dets, online) if o] == ['x20z50', 'x50z50', 'x80z50']
    cps = [2**k for k in range(3, 12) if 2**k <= G4A6_MAX]
    r = modal.kernel(ms, [box, win], dets, G4A6_OMEGA, n_modes=G4A6_MAX, checkpoints=cps)
    # the module's flag of the domain limit marks exactly these on-line reads
    flag = r['point_in_z_own_cell']
    assert np.array_equal(flag[:, 0], online) and not flag[:, 1].any()
    online = flag[:, 0]
    patch = is_patch(dets)
    got = {}
    for s_i, src in enumerate((box, win)):
        for cls, sel in (('patch', patch), ('incore', ~patch)):
            if src is box:
                sel = sel & ~online
            Kc = r['K_checkpoints'][:, :, sel, s_i:s_i+1]
            M, ratios = converged_m(Kc, cps, G4A6_TOL[cls])
            got[(src.name, cls)] = M
            record_property(f'M[{src.name},{cls}]', M)
            record_property(f'ratios[{src.name},{cls}]',
                            ' '.join(f'{m}:{v:.3e}' for m, v in zip(cps, ratios)))
            assert M is not None and M <= 1024, (src.name, cls, ratios)
    assert set(got) == {('box', 'patch'), ('box', 'incore'), ('win', 'patch'), ('win', 'incore')}


# ===========================================================================
# J. G4a.7: the static flux shift (reported)
# ===========================================================================

G4A7_U = (1.0, 5.0, 10.0, 20.0, 40.0) if FULL else (1.0, 20.0)


@pytest.mark.parametrize('name', MATS)
def test_g4a7_static_readings_and_centroid(name, record_property):
    """G4a.7 (reported): the ex-core static readings of the six patches on x
    = W (static_readings, the static outward current integrated over each
    patch), for u in {1, 5, 10, 20, 40} cm/s (default 1 and 20), loop 8 s,
    n = 256: each reading equals T_1 sum_g w_g D_g int_patch phi0_g dz
    written here (<= 1e-13) and is positive; their axial centroid
    sum z_k y_k/sum y_k and its shift from the static-fuel closed form
    (u = 0: phi0 ~ sin(pi z/H), whose centroid over the six patches,
    symmetric about H/2, is 50 cm) are recorded. Measured (owl): 1-G
    centroid 50.156, 50.121, 50.082, 50.052, 50.031 cm; 2-G 50.088, 50.068,
    50.046, 50.029, 50.017 cm (downstream, shrinking with u)."""
    med, pre = material(name)
    G = groups_of(med)[0]
    grp = None if G == 1 else (1.0, 1.0)
    pats = [modal.PatchDetector(f'p{k}', 'right', zc-2.5, zc+2.5, groups=grp)
            for k, zc in enumerate(Z_PATCH, 1)]
    zc = np.array(Z_PATCH)
    t, v = leggauss(40)
    sine = np.array([np.sum(2.5*v*np.sin(math.pi*(z+2.5*t)/H)) for z in zc])
    c0 = float(np.sum(zc*sine)/np.sum(sine))
    assert abs(c0-50.0) <= 1e-12
    record_property('centroid_u0_closed_form', c0)
    for u in G4A7_U:
        mu = dict(med, u=u)
        ms = modal.modal_system(W_TOY, slab_1d(H, 256), mu, pre, 8.0, verified_band_rad_s=BAND)
        y = modal.static_readings(ms, pats)
        fund = ms.fundamental
        Dg = groups_of(mu)[1]
        mine = np.array([float(my_t(1, ('right',), W_TOY))*sum(
            my_weights(grp, G)[g]*Dg[g]*float(my_overlap(fund.mesh, d.z_lo_cm, d.z_hi_cm)
                                              @ fund.phi0[g]) for g in range(G)) for d in pats])
        record_property(f'e_readings_u{u:g}', _rel(y, mine))
        assert np.abs(y-mine).max() <= 1e-13*np.abs(mine).max()
        assert np.all(y > 0)
        cen = float(np.sum(zc*y)/np.sum(y))
        record_property(f'centroid_u{u:g}', cen)
        record_property(f'shift_u{u:g}', cen-c0)
        assert np.isfinite(cen)


# ===========================================================================
# K. the exact route
# ===========================================================================

def my_exact(fund, med2d, sources, detectors, omegas, M, W, nq=48):
    """Plain modal sum of flowing.point_source_response per mode (the mode's
    medium: sigma_a,g + D_g B_p^2, loop, faces), the point source at the
    box cell's centre in each emitting group h with strength coefficient
    w_h; each detector's interval (window, patch, the FV cell of a point,
    [0, H]) by Gauss-Legendre with nq nodes per panel, split at the source
    centre; in-core: the average of sum_g w_g phi_g, patch: the integral of
    sum_g w_g D_g phi_g; then T_p c_p (external weights) and N E."""
    G, m = fund.G, fund.mesh
    _, Dg, sa, _, _ = groups_of(med2d)
    y0 = np.array([my_y0(fund, med2d, d, W) for d in detectors])
    t, v = leggauss(nq)
    out = np.zeros((len(omegas), len(detectors), len(sources)), dtype=complex)
    for s_i, s in enumerate(sources):
        k0 = flowing.cell_index(m, s.z0_cm)
        zc = float(m.cell_centers[k0])
        strength = np.zeros(G)
        for term in s.terms:
            strength += term.coefficient*my_weights(term.groups, G)
        nodes, wq, own = [], [], []
        for j, d in enumerate(detectors):
            if isinstance(d, modal.PatchDetector):
                a, b, avg = d.z_lo_cm, d.z_hi_cm, False
            elif d.kind == 'window':
                a, b, avg = d.z_lo_cm, d.z_hi_cm, True
            elif d.kind == 'uniform':
                a, b, avg = 0.0, H, True
            else:
                k = ns.Detector('q', 'point', x_cm=d.z_cm).cell(m)
                a = float(np.sum(m.cell_widths[:k]))
                b, avg = a+float(m.cell_widths[k]), True
            pan = [(a, zc), (zc, b)] if a < zc < b else [(a, b)]
            for lo, hi in pan:
                nodes.append(0.5*(hi-lo)*t+0.5*(hi+lo))
                wq.append(0.5*(hi-lo)*v/((b-a) if avg else 1.0))
                own.append(np.full(nq, j))
        nodes, wq, own = np.concatenate(nodes), np.concatenate(wq), np.concatenate(own)
        for k, w in enumerate(omegas):
            for p in range(1, M+1):
                med = fund.medium if p == 1 else dict(fund.medium,
                                                      sigma_a=_value(sa+Dg*float(my_b2(p, W))))
                cp = float(my_c(p, src_spec(s), W, False))
                for h in np.flatnonzero(strength):
                    phi = np.atleast_2d(flowing.point_source_response(
                        med, fund.precursors, H, fund.loop_time_s, fund.return_fraction, nodes,
                        zc, float(w), group=int(h), left=fund.faces[0],
                        right=fund.faces[1])['phi'])
                    for j, d in enumerate(detectors):
                        a_g = Dg if isinstance(d, modal.PatchDetector) else np.ones(G)
                        val = (my_weights(d.groups, G)*a_g)@phi[:, own == j]
                        Tp = float(my_t(p, det_spec(d)[0], W))
                        out[k, j, s_i] += Tp*cp*strength[h]*np.sum(wq[own == j]*val)
            out[k, :, s_i] *= np.array([my_factor(d, y, w) for d, y in zip(detectors, y0)])
    return out


@pytest.mark.parametrize('c', ALT[:1]+ALT_R, ids=_alt_id)
def test_exact_kernel_is_the_point_source_sum(c, record_property):
    """exact_kernel at W = 70, n = 64, three modes, 2-G with D != 1: equal to
    this file's sum of flowing.point_source_response (<= 1e-11 per
    detector). z0 = 50 cm lies on a cell face, so the source sits at the
    centre of the right-hand cell (50.78125 cm, rule K1), not at z0; the
    point detector (z = 50.3 cm) reads the exact average over its FV cell,
    which holds the source, and the window [44, 56] holds it too, so their
    integrals must be split there; a source emitting in both groups
    (strengths 1 and 0.5); 'own' and electronics. Also with return fraction
    r = 0.9 (the exact route takes the system's r)."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_ALT, W, faces, D, rf)
    fund, med2d, _ = my_fundamental(name, loop, N_ALT, W, faces, D, rf)
    grp = (1.0, 0.5)
    el = dict(gain=0.7, time_constant_s=0.05, delay_s=0.02)
    src = [modal.Source('s', modal.transverse_window(12.0, 19.0),
                        (ns.Term('source', ns.uniform(), 0, ns.SOURCE_UNIT, 1.0),
                         ns.Term('source', ns.uniform(), 1, ns.SOURCE_UNIT, 0.5)), z0_cm=50.0)]
    dets = [incore('pt', ('point', 15.0), 'point', z=50.3, groups=grp),
            incore('win', ('window', 30.0, 40.0), 'window', z_lo=44.0, z_hi=56.0, groups=grp,
                   normalization='own'),
            incore('far', ('point', 60.0), 'window', z_lo=60.0, z_hi=80.0, groups=0),
            incore('uni', ('uniform',), 'uniform', groups=grp, electronics=el),
            modal.PatchDetector('pr', 'right', 20.0, 37.0, groups=grp),
            modal.PatchDetector('pl', 'left', 55.0, 61.0, groups=grp, normalization='own')]
    om = (0.3, 30.0)
    r = modal.exact_kernel(ms, src, dets, om, n_modes=3, keep_modes=True)
    ref = my_exact(fund, med2d, src, dets, om, 3, W)
    assert r['source_centres_cm'] == [50.78125]
    e = per_detector(r['K'], ref)
    record_property('max_e', float(e.max()))
    record_property('e_mode_sum', _rel(r['K_modes'].sum(axis=1), r['K']))
    assert e.max() <= 1e-11, (e.max(), dets[int(np.argmax(e.max(axis=0)))].name)
    assert np.abs(r['K_modes'].sum(axis=1)-r['K']).max() <= 1e-14*np.abs(r['K']).max()


# ===========================================================================
# L. fv_green on a flowing medium
# ===========================================================================

@pytest.mark.parametrize('rf', (1.0, 0.9))
def test_fv_green_is_the_mode_sum_of_green_maps(rf, record_property):
    """fv_green with a flowing medium (u = 20 cm/s, loop 8 s with return
    fraction 1 or 0.9, W = 70 cm, the 2-G medium with D != 1 as given, n =
    64, five modes): R[i, g, h] = sum_p psi_p(x_i) psi_p(x0) M_p[g, k_i, h,
    k0], M_p this file's
    noise_field.green_map of the medium with sigma_a,g + D_g B_p^2, the box
    in the cell of z0 and the response read in the cells of z_i (<= 1e-13;
    the salt makes the map non-symmetric, so a z <-> z0 exchange is
    visible)."""
    W, n, M = W_ALT, 64, 5
    med, pre = material('msr_2g_flowing', D_2G)
    G, Dg, sa = groups_of(med)[:3]
    m = slab_1d(H, n)
    x, z = np.array([10.0, 33.0, 50.0]), np.array([20.0, 47.0, 81.0])
    x0, z0, w = 25.0, 60.0, 2.0
    r = modal.fv_green(W, m, med, pre, w, 8.0, rf, x=x, z=z, x0=x0, z0=z0, n_modes=M)
    k0 = flowing.cell_index(m, z0)
    cells = [flowing.cell_index(m, v) for v in z]
    ref = np.zeros((x.size, G, G), dtype=complex)
    for p in range(1, M+1):
        mp_ = dict(med, sigma_a=_value(sa+Dg*float(my_b2(p, W))))
        Mp = nf.green_map(m, mp_, pre, w, 8.0, rf, left='zero_flux', right='zero_flux',
                          source_cells=[k0])
        for i in range(x.size):
            ref[i] += float(my_psi(p, x[i], W)*my_psi(p, x0, W))*Mp[:, cells[i], :, 0]
    record_property('e', _rel(r['response'], ref))
    assert _rel(r['response'], ref) <= 1e-13
    assert r['source_cell'] == k0 and list(r['cells']) == cells
    assert np.array_equal(r['z_cells_cm'], m.cell_centers[cells])
    sym = np.abs(ref-np.transpose(ref, (0, 2, 1))).max()/np.abs(ref).max()
    assert sym > 1e-3                      # the 2-G map is not symmetric in (g, h)


# ===========================================================================
# M. the channel void: element kernel and space-resolved CSD
# ===========================================================================

N_EL = 32
EL_OMEGA = (0.3, 3.0)
CHANNEL = ('window', 30.0, 31.0)        # a 1 cm channel at x0 = 30.5 cm (W = 70)


def el_detectors(G):
    grp = None if G == 1 else (1.0, 0.5)
    return [incore('pt', ('point', 12.0), 'point', z=40.0, groups=grp),
            incore('win', ('window', 40.0, 60.0), 'window', z_lo=60.0, z_hi=80.0, groups=grp,
                   normalization='own'),
            modal.PatchDetector('pr', 'right', 20.0, 37.0, groups=grp,
                                electronics=dict(gain=1.5, delay_s=0.01)),
            modal.PatchDetector('pl', 'left', 41.0, 52.5, groups=grp)]


def my_element_kernel(fund, med2d, dets, terms, shape, w, M, W, kummer,
                      exact_fundamental=True):
    """K_T[d, k] = N E sum_p T_p sum_t c_p,t r_d^T A_p^{-1} b_t,k (b_t,k the
    term's forcing in cell k alone; forward solves, the fundamental at 50
    digits by exact_q, the subcritical modes dense in double), with the
    Kummer local term per cell: - T_p c_p L_t[d, k]/B_p^2 and + S_t
    L_t[d, k], L_t[d, k] = sum_g r_d,g[k] b_t,g[k]/D_g."""
    G, n, C = fund.G, fund.n, fund.C
    Dg = groups_of(med2d)[1]
    rows = np.array([my_row(fund, med2d, d) for d in dets])
    D = len(dets)
    y0 = np.array([my_y0(fund, med2d, d, W) for d in dets])
    K = np.zeros((D, n), dtype=complex)
    for t in terms:
        cross = isinstance(t, nf.RemovalTerm) or t.kind != 'source'
        b = my_forcing(fund, med2d, t, None, w)
        L = sum(rows[:, g*n:(g+1)*n]*b[None, g*n:(g+1)*n]/Dg[g] for g in range(G))
        # the forcing of cell k alone: column k holds b's entries of cell k
        Bk = np.zeros((n*(G+C), n), dtype=complex)
        for r in range(G+C):
            Bk[r*n+np.arange(n), np.arange(n)] = b[r*n:(r+1)*n]
        for p in range(1, M+1):
            if p == 1 and exact_fundamental:
                e, be = exact_q(fund, rows, Bk, w)                  # (D, n)
                assert be <= 1e-40
            else:
                A = np.asarray(mode_block(fund, med2d, p, W, w).todense())
                e = rows@np.linalg.solve(A, Bk)[:G*n]
            Tp = np.array([float(my_t(p, det_spec(d)[0], W)) for d in dets])
            cp = float(my_c(p, shape, W, cross))
            K += Tp[:, None]*cp*e
            if kummer:
                K -= Tp[:, None]*cp*L/float(my_b2(p, W))
        if kummer:
            S = np.array([my_s(det_spec(d)[0], shape, W, cross) for d in dets])
            K += S[:, None]*L
    fac = np.array([my_factor(d, y, w) for d, y in zip(dets, y0)])
    return K*fac[:, None]


@pytest.mark.parametrize('kummer', (True, False))
@pytest.mark.parametrize('c', ALT+ALT_R if FULL else ALT, ids=_alt_id)
def test_element_kernel_is_the_mode_sum(c, kummer, record_property):
    """element_kernel of the void element (modal.void_terms) on a 1 cm
    channel (W = 70 cm, n = 32 axial cells, five modes) against this file's
    per-cell mode sum (the weights int_channel psi_p psi_1 dx, the Kummer
    term per cell; the fundamental's solves at 50 digits): e <= C kappa_1
    eps per detector (C = 10, kappa_1 of the fundamental's A^T, which the
    adjoint route solves; the near-pole rule: the adjoint route and a
    dense double solve differ by up to 9.1e-13 here); the cell sum of K_T
    is the kernel of the same terms with the uniform axial shape (1e-12).
    Measured (owl): e/(kappa_1 eps) <= 0.0016."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_EL, W, faces, D, rf)
    fund, med2d, _ = my_fundamental(name, loop, N_EL, W, faces, D, rf)
    dets, terms = el_detectors(ms.G), modal.void_terms(ms)
    worst = w_sum = 0.0
    for w in EL_OMEGA:
        K = modal.element_kernel(ms, dets, terms, to_transverse(CHANNEL), w, n_modes=5,
                                 kummer=kummer)
        ref = my_element_kernel(fund, med2d, dets, terms, CHANNEL, w, 5, W, kummer)
        kap = p1.kappa_1(nf.system_block(fund, w), transpose=True)
        e = (np.abs(K-ref).max(axis=1)/np.abs(ref).max(axis=1)).max()
        worst = max(worst, e/(kap*EPS))
        assert e <= C_KAPPA*kap*EPS, (w, e, kap)
        Ks = modal.kernel(ms, [modal.Source('v', to_transverse(CHANNEL), terms)], dets, [w],
                          n_modes=5, kummer=kummer)['K'][0, :, 0]
        w_sum = max(w_sum, _rel(K.sum(axis=1), Ks))
        assert np.abs(K.sum(axis=1)-Ks).max() <= 1e-12*np.abs(Ks).max()
    record_property('max_e_over_kappa_eps', float(worst))
    record_property('max_e_cell_sum', w_sum)


@pytest.mark.parametrize('c', ALT, ids=_alt_id)
def test_field_csd(c, record_property):
    """field_csd of the channel void, from the modal element kernel K_T
    (gated above): (a) a local white field (C1, sigma^2 = 0.3 one-sided per
    Hz): S_y = the Hermitian part of K_T diag(sigma^2/dx) K_T^H (1e-14 of
    max|S|), exactly Hermitian; (b) a rank-1 propagating field (C2, l =
    inf, S_in = 2): S_y is built from its factor, S_in m m^H with m the
    returned rank1_factor, bit for bit (never K_T (w w^H) K_T^H), and m =
    K_T w with w_k = exp(-i k z_k) sinc(k dz/2), k = omega/u, written here
    (1e-14)."""
    name, loop, faces, D, rf = c
    W = W_ALT
    ms = modal_sys(name, loop, N_EL, W, faces, D, rf)
    dets, terms = el_detectors(ms.G), modal.void_terms(ms)
    m = ms.mesh
    tr = to_transverse(CHANNEL)
    lw = modal.field_csd(ms, dets, terms, tr, nf.local_white(ms.fundamental, 0.3), EL_OMEGA,
                         n_modes=5)
    pr = modal.field_csd(ms, dets, terms, tr, nf.propagating(ms.fundamental, 2.0), EL_OMEGA,
                         n_modes=5)
    w_lw = w_pr = 0.0
    for i, w in enumerate(EL_OMEGA):
        KT = modal.element_kernel(ms, dets, terms, tr, w, n_modes=5)
        P = KT@np.diag(0.3/m.cell_widths)@KT.conj().T
        w_lw = max(w_lw, _rel(lw['S_y'][i], 0.5*(P+P.conj().T)))
        assert _rel(lw['S_y'][i], 0.5*(P+P.conj().T)) <= 1e-14
        assert np.array_equal(lw['S_y'][i], lw['S_y'][i].conj().T)
        k = w/ms.u
        wv = np.exp(-1j*k*m.cell_centers)*np.sinc(k*m.cell_widths/(2*math.pi))
        mv = pr['rank1_factor'][i]
        w_pr = max(w_pr, _rel(mv, KT@wv))
        assert _rel(mv, KT@wv) <= 1e-14
        assert np.array_equal(pr['S_y'][i], 2.0*np.outer(mv, mv.conj()))
    record_property('max_e_local_white', w_lw)
    record_property('max_e_rank1_factor', w_pr)
    assert pr['rank1_level'] == 2.0 and lw['rank1_factor'] is None
    assert lw['n_modes'] == 5 and lw['kummer'] is True


def test_void_terms_on_the_physical_medium():
    """void_terms: relative absorption -c_a on every group with physical
    sigma_a > 0, relative fission -c_f on every fissile group, the removal
    scatter[1, 0] with -c_r (2-G), uniform shape; zero coefficients omit
    their terms."""
    ms = modal_sys('msr_2g_flowing', 8.0, N_ALT, W_ALT, ('zero_flux', 'zero_flux'), D_2G)
    t = modal.void_terms(ms, c_a=0.5, c_f=2.0, c_r=3.0)
    assert [x.kind for x in t] == ['absorption', 'fission', 'removal']
    assert t[0].groups == (1.0, 1.0) and t[0].coefficient == -0.5 and t[0].unit == ns.RELATIVE
    assert t[1].groups == (1.0, 1.0) and t[1].coefficient == -2.0
    assert (t[2].to_group, t[2].from_group, t[2].coefficient) == (1, 0, -3.0)
    assert all(x.shape.kind == 'uniform' for x in t[:2])
    assert [x.kind for x in modal.void_terms(ms, c_f=0.0, c_r=0.0)] == ['absorption']
    m1 = modal_sys('msr_1g_flowing', None, N_ALT, W_ALT, ('zero_flux', 'zero_flux'), D_1G)
    assert [x.kind for x in modal.void_terms(m1)] == ['absorption', 'fission']
    with pytest.raises(ValueError):
        modal.void_terms(m1, c_a=0.0, c_f=0.0)


# ===========================================================================
# N. refusals
# ===========================================================================

def test_refusals():
    """ValueError for: bad transverse shapes, a transverse shape outside [0,
    W], a point-in-z source with a non-uniform axial shape, exact_kernel
    without z0 or with a non-source term, 'own' with y0 <= 0 (an in-core
    point on x = 0), an unknown patch face, a patch window outside [0, H],
    a 2-G patch without group weights, n_modes < 1, an unknown method,
    checkpoints outside [1, n_modes], a static closed form outside its model
    (two precursor families; chi_prompt != (1, 0)) and an unknown route."""
    ms = modal_sys('msr_2g_flowing', 8.0, N_ALT, W_ALT, ('zero_flux', 'zero_flux'), D_2G)
    ok_src = modal.external_source('s', modal.transverse_window(10.0, 12.0), z0_cm=40.0)
    ok_det = incore('d', ('point', 20.0), 'point', z=30.0, groups=(1.0, 1.0))
    bad = [lambda: modal.transverse_window(5.0, 3.0),
           lambda: modal.transverse_point(-1.0),
           lambda: modal.Transverse('point'),
           lambda: modal.Source('s', modal.transverse_point(3.0),
                                (ns.Term('source', ns.window(1.0, 2.0), 0, ns.SOURCE_UNIT),),
                                z0_cm=5.0),
           lambda: modal.kernel(ms, [modal.external_source('x', modal.transverse_point(80.0))],
                                [ok_det], [1.0], n_modes=2),
           lambda: modal.exact_kernel(ms, [modal.external_source('x', modal.transverse_point(3.0))],
                                      [ok_det], [1.0], n_modes=2),
           lambda: modal.exact_kernel(ms, [modal.Source('x', modal.transverse_point(3.0),
                                                        (ns.Term('absorption', ns.uniform(), 0,
                                                                 ns.RELATIVE),), z0_cm=5.0)],
                                      [ok_det], [1.0], n_modes=2),
           lambda: modal.kernel(ms, [ok_src], [incore('o', ('point', 0.0), 'point', z=30.0,
                                                      groups=(1.0, 1.0), normalization='own')],
                                [1.0], n_modes=2),
           lambda: modal.PatchDetector('p', 'top', 1.0, 2.0),
           lambda: modal.PatchDetector('p', 'right', 2.0, 2.0),
           lambda: modal.kernel(ms, [ok_src], [modal.PatchDetector('p', 'right', 90.0, 120.0,
                                                                   groups=(1.0, 1.0))],
                                [1.0], n_modes=2),
           lambda: modal.kernel(ms, [ok_src], [modal.PatchDetector('p', 'right', 1.0, 2.0)],
                                [1.0], n_modes=2),
           lambda: modal.kernel(ms, [ok_src], [ok_det], [1.0], n_modes=0),
           lambda: modal.kernel(ms, [ok_src], [ok_det], [1.0], n_modes=True),
           lambda: modal.kernel(ms, [ok_src], [ok_det], [1.0], n_modes=2, method='bogus'),
           lambda: modal.kernel(ms, [ok_src], [ok_det], [1.0], n_modes=2, checkpoints=[3]),
           lambda: ms.axial_system(0)]
    for i, f in enumerate(bad):
        with pytest.raises(ValueError):
            f()
            pytest.fail(f'case {i} did not raise')
    med, pre = static_medium_2d('msr_2g_flowing', W_TOY)
    kw = dict(width_cm=W_TOY, height_cm=H, n_modes=2)
    with pytest.raises(ValueError):
        modal.static_fuel_green(30.0, 30.0, 50.0, 50.0, 1.0, medium=med, precursors=pre+pre,
                                **kw)
    with pytest.raises(ValueError):
        modal.static_fuel_green(30.0, 30.0, 50.0, 50.0, 1.0,
                                medium=dict(med, chi_prompt=[0.9, 0.1]), precursors=pre, **kw)
    with pytest.raises(ValueError):
        modal.static_fuel_green(30.0, 30.0, 50.0, 50.0, 1.0, medium=med, precursors=pre,
                                route='diagonal', **kw)


# ===========================================================================
# O. the pinned margin table (owner 2026-10-18, "Pin the margins")
# ===========================================================================

#: The repository's pinning factor (tests/test_record_2g.py,
#: tests/test_chi_prompt_margins.py): a pinned check sits at least 3x
#: inside its limit on every pinned kernel.
PIN_MARGIN = 3.0

#: The module's roundoff-level checks in the default suite, (test, recorded
#: junit property) -> the check's limit, restated from the tests above and
#: never widened (C kappa_1 eps checks as e/(kappa_1 eps) <= C = 10).
PIN_LIMITS: dict[tuple[str, str], float] = {
    ('test_g4a1_fundamental_term_equals_1d',
     'max_e_incore'): 1e-13,
    ('test_g4a1_fundamental_term_equals_1d',
     'max_e_patch[forward]'): 1e-13,
    ('test_g4a1_adjoint_patches_vs_exact_fv',
     'max_e_over_kappa_eps'): 10.0,
    ('test_g4a5_symmetric_source_mirrored_detectors',
     'max_e'): 1e-12,
    ('test_kernel_is_the_modal_sum',
     'max_e_over_kappa_eps'): 10.0,
    ('test_kernel_is_the_modal_sum',
     'max_e_modes_over_kappa_eps'): 10.0,
    ('test_kernel_is_the_modal_sum',
     'max_e_plain_over_kappa_eps'): 10.0,
    ('test_kernel_is_the_modal_sum',
     'max_e_local_modes'): 1e-12,
    ('test_kernel_is_the_modal_sum',
     'e_local'): 1e-12,
    ('test_kernel_is_the_modal_sum',
     'max_e_vs_double'): 1e-12,
    ('test_kernel_is_the_modal_sum',
     'max_e_modes_vs_double'): 1e-12,
    ('test_kernel_is_the_modal_sum',
     'e_y0'): 1e-13,
    ('test_element_kernel_is_the_mode_sum',
     'max_e_over_kappa_eps'): 10.0,
    ('test_element_kernel_is_the_mode_sum',
     'max_e_cell_sum'): 1e-12,
    ('test_local_kernel',
     'e_closed'): 1e-12,
    ('test_local_kernel',
     'e_series40'): 1e-12,
    ('test_checkpoints_are_the_truncated_sums',
     'max_e'): 1e-14,
    ('test_mirror_pairs_at_w_ne_h',
     'max_e'): 1e-12,
    ('test_mirror_pairs_at_w_ne_h',
     'e_static'): 1e-15,
    ('test_fv_green_is_the_mode_sum_of_green_maps',
     'e'): 1e-13,
    ('test_field_csd',
     'max_e_local_white'): 1e-14,
    ('test_field_csd',
     'max_e_rank1_factor'): 1e-14,
    ('test_modal_system_is_critical_with_b1',
     'e_nu_scale'): 1e-13,
    ('test_modal_system_is_critical_with_b1',
     'e_phi0'): 1e-14,
    ('test_basis_is_orthonormal_with_its_buckling',
     'max_e_orthonormal'): 1e-13,
    ('test_source_weights_are_the_overlap_integrals',
     'max_e_weights'): 1e-13,
    ('test_detector_factors',
     'max_e_factors'): 1e-13,
    ('test_g4a3_local_factor_closed_form_vs_series',
     'max_e_closed_vs_mine'): 1e-12,
    ('test_g4a3_local_factor_closed_form_vs_series',
     'max_e_series1000'): 1e-12,
    ('test_g4a2_swap_identity',
     'max_e_swap'): 1e-06,
    ('test_g4a2_swap_identity',
     'max_e_routes_vs_mine'): 1e-11,
    ('test_g4a2_swap_identity_w_ne_h',
     'max_e_swap'): 1e-06,
    ('test_g4a2_swap_identity_w_ne_h',
     'max_e_routes_vs_mine'): 1e-11,
    ('test_g4a2_mpmath_series_fixture',
     'max_e_module_vs_mpmath'): 1e-12,
    ('test_g4a2_mpmath_series_fixture',
     'max_e_mine_vs_mpmath'): 1e-12,
    ('test_g4a7_static_readings_and_centroid',
     'e_readings'): 1e-13,
    ('test_exact_kernel_is_the_point_source_sum',
     'max_e'): 1e-11,
    ('test_exact_kernel_is_the_point_source_sum',
     'e_mode_sum'): 1e-14,
    ('test_point_in_z_own_cell_flag',
     'max_e_vs_double'): 1e-12,
}

#: The worst recorded value per check over the default-suite nodes, per
#: OpenBLAS kernel: owl, six threads, run_cross.py --trigger
#: new-roundoff-check (label p4a-ta-r1-x1) on 9ce1d64 with this file's
#: round-1 checks, legs native (SkylakeX) and OPENBLAS_CORETYPE=Haswell;
#: test_modal_p4a 64 passed and 1 skipped on each leg (581 nodes, 0
#: failures, 70 skipped on each).
PINNED: dict[str, dict[tuple[str, str], float]] = {
    'native': {
        ('test_g4a1_fundamental_term_equals_1d',
         'max_e_incore'): 2.4572672975031025e-15,
        ('test_g4a1_fundamental_term_equals_1d',
         'max_e_patch[forward]'): 2.3323473707627605e-15,
        ('test_g4a1_adjoint_patches_vs_exact_fv',
         'max_e_over_kappa_eps'): 0.018090488044056014,
        ('test_g4a5_symmetric_source_mirrored_detectors',
         'max_e'): 1.1389506162418446e-13,
        ('test_kernel_is_the_modal_sum',
         'max_e_over_kappa_eps'): 0.007405015316807831,
        ('test_kernel_is_the_modal_sum',
         'max_e_modes_over_kappa_eps'): 0.007402907515329111,
        ('test_kernel_is_the_modal_sum',
         'max_e_plain_over_kappa_eps'): 0.0074049804812009725,
        ('test_kernel_is_the_modal_sum',
         'max_e_local_modes'): 5.593959332093128e-15,
        ('test_kernel_is_the_modal_sum',
         'e_local'): 7.319992500378332e-16,
        ('test_kernel_is_the_modal_sum',
         'max_e_vs_double'): 5.389978531921571e-16,
        ('test_kernel_is_the_modal_sum',
         'max_e_modes_vs_double'): 6.890769685895416e-16,
        ('test_kernel_is_the_modal_sum',
         'e_y0'): 1.3232304990380755e-16,
        ('test_element_kernel_is_the_mode_sum',
         'max_e_over_kappa_eps'): 0.0016017826717435698,
        ('test_element_kernel_is_the_mode_sum',
         'max_e_cell_sum'): 2.10285246842304e-15,
        ('test_local_kernel',
         'e_closed'): 6.87586272803281e-16,
        ('test_local_kernel',
         'e_series40'): 6.016358825282109e-16,
        ('test_checkpoints_are_the_truncated_sums',
         'max_e'): 0.0,
        ('test_mirror_pairs_at_w_ne_h',
         'max_e'): 4.474638788264686e-16,
        ('test_mirror_pairs_at_w_ne_h',
         'e_static'): 0.0,
        ('test_fv_green_is_the_mode_sum_of_green_maps',
         'e'): 0.0,
        ('test_field_csd',
         'max_e_local_white'): 0.0,
        ('test_field_csd',
         'max_e_rank1_factor'): 0.0,
        ('test_modal_system_is_critical_with_b1',
         'e_nu_scale'): 0.0,
        ('test_modal_system_is_critical_with_b1',
         'e_phi0'): 0.0,
        ('test_basis_is_orthonormal_with_its_buckling',
         'max_e_orthonormal'): 2.708944180085382e-14,
        ('test_source_weights_are_the_overlap_integrals',
         'max_e_weights'): 1.5044027339066022e-14,
        ('test_detector_factors',
         'max_e_factors'): 6.888668773518724e-16,
        ('test_g4a3_local_factor_closed_form_vs_series',
         'max_e_closed_vs_mine'): 2.4335522107117487e-14,
        ('test_g4a3_local_factor_closed_form_vs_series',
         'max_e_series1000'): 6.938893907875781e-15,
        ('test_g4a2_swap_identity',
         'max_e_swap'): 1.4454484649138652e-15,
        ('test_g4a2_swap_identity',
         'max_e_routes_vs_mine'): 2.1686992042472444e-14,
        ('test_g4a2_swap_identity_w_ne_h',
         'max_e_swap'): 3.3439262243241506e-14,
        ('test_g4a2_swap_identity_w_ne_h',
         'max_e_routes_vs_mine'): 1.1170438863262492e-13,
        ('test_g4a2_mpmath_series_fixture',
         'max_e_module_vs_mpmath'): 1.1675995172362358e-14,
        ('test_g4a2_mpmath_series_fixture',
         'max_e_mine_vs_mpmath'): 5.159342812720263e-15,
        ('test_g4a7_static_readings_and_centroid',
         'e_readings'): 1.4955280798246905e-16,
        ('test_exact_kernel_is_the_point_source_sum',
         'max_e'): 1.0244320966944864e-15,
        ('test_exact_kernel_is_the_point_source_sum',
         'e_mode_sum'): 2.2162357634322922e-16,
        ('test_point_in_z_own_cell_flag',
         'max_e_vs_double'): 2.4399905870378115e-15,
    },
    'Haswell': {
        ('test_g4a1_fundamental_term_equals_1d',
         'max_e_incore'): 2.4572672975031025e-15,
        ('test_g4a1_fundamental_term_equals_1d',
         'max_e_patch[forward]'): 2.3865427298643745e-15,
        ('test_g4a1_adjoint_patches_vs_exact_fv',
         'max_e_over_kappa_eps'): 0.018090477612313093,
        ('test_g4a5_symmetric_source_mirrored_detectors',
         'max_e'): 1.1389506162418446e-13,
        ('test_kernel_is_the_modal_sum',
         'max_e_over_kappa_eps'): 0.007405015316807831,
        ('test_kernel_is_the_modal_sum',
         'max_e_modes_over_kappa_eps'): 0.007402907515329111,
        ('test_kernel_is_the_modal_sum',
         'max_e_plain_over_kappa_eps'): 0.0074049804812009725,
        ('test_kernel_is_the_modal_sum',
         'max_e_local_modes'): 5.593959332093128e-15,
        ('test_kernel_is_the_modal_sum',
         'e_local'): 7.319992500378332e-16,
        ('test_kernel_is_the_modal_sum',
         'max_e_vs_double'): 5.389978531921571e-16,
        ('test_kernel_is_the_modal_sum',
         'max_e_modes_vs_double'): 6.890769685895416e-16,
        ('test_kernel_is_the_modal_sum',
         'e_y0'): 2.645990898322076e-16,
        ('test_element_kernel_is_the_mode_sum',
         'max_e_over_kappa_eps'): 0.001601775010321558,
        ('test_element_kernel_is_the_mode_sum',
         'max_e_cell_sum'): 2.102681959958754e-15,
        ('test_local_kernel',
         'e_closed'): 6.87586272803281e-16,
        ('test_local_kernel',
         'e_series40'): 6.016358825282109e-16,
        ('test_checkpoints_are_the_truncated_sums',
         'max_e'): 0.0,
        ('test_mirror_pairs_at_w_ne_h',
         'max_e'): 4.474638788264686e-16,
        ('test_mirror_pairs_at_w_ne_h',
         'e_static'): 0.0,
        ('test_fv_green_is_the_mode_sum_of_green_maps',
         'e'): 0.0,
        ('test_field_csd',
         'max_e_local_white'): 0.0,
        ('test_field_csd',
         'max_e_rank1_factor'): 0.0,
        ('test_modal_system_is_critical_with_b1',
         'e_nu_scale'): 0.0,
        ('test_modal_system_is_critical_with_b1',
         'e_phi0'): 0.0,
        ('test_basis_is_orthonormal_with_its_buckling',
         'max_e_orthonormal'): 2.708944180085382e-14,
        ('test_source_weights_are_the_overlap_integrals',
         'max_e_weights'): 1.5044027339066022e-14,
        ('test_detector_factors',
         'max_e_factors'): 6.888668773518724e-16,
        ('test_g4a3_local_factor_closed_form_vs_series',
         'max_e_closed_vs_mine'): 2.4335522107117487e-14,
        ('test_g4a3_local_factor_closed_form_vs_series',
         'max_e_series1000'): 6.938893907875781e-15,
        ('test_g4a2_swap_identity',
         'max_e_swap'): 1.4454484649138652e-15,
        ('test_g4a2_swap_identity',
         'max_e_routes_vs_mine'): 2.1686992042472444e-14,
        ('test_g4a2_swap_identity_w_ne_h',
         'max_e_swap'): 3.3439262243241506e-14,
        ('test_g4a2_swap_identity_w_ne_h',
         'max_e_routes_vs_mine'): 1.1194119576004445e-13,
        ('test_g4a2_mpmath_series_fixture',
         'max_e_module_vs_mpmath'): 1.1675995172362358e-14,
        ('test_g4a2_mpmath_series_fixture',
         'max_e_mine_vs_mpmath'): 5.159342812720263e-15,
        ('test_g4a7_static_readings_and_centroid',
         'e_readings'): 1.4880515576680187e-16,
        ('test_exact_kernel_is_the_point_source_sum',
         'max_e'): 1.0469879201215911e-15,
        ('test_exact_kernel_is_the_point_source_sum',
         'e_mode_sum'): 2.431926761638585e-17,
        ('test_point_in_z_own_cell_flag',
         'max_e_vs_double'): 2.4399894235624384e-15,
    },
}


def test_pinned_margin_table():
    """The pin (owner 2026-10-18, "Pin the margins"; REV-1eb7a7f-06): the
    table holds both kernels on the same checks, every pinned worst sits
    at least 3x inside its limit (the tightest: the basis orthonormality,
    2.709e-14 against 1e-13, 3.7x on both kernels; then the source weights
    6.6x and G4a.5 8.8x; every other check >= 40.7x), the limits restate the
    gates' constants, and every pinned check belongs to a test of this
    module. A check added to this module without a pinned entry, or a
    re-measurement within 3x, is not pinned: the module then needs the
    kernel-aware set (scripts/kernel_set.py) instead."""
    assert set(PINNED) == {'native', 'Haswell'}
    for kern, row in PINNED.items():
        assert set(row) == set(PIN_LIMITS), kern
        for key, v in row.items():
            assert 0.0 <= v <= PIN_LIMITS[key]/PIN_MARGIN, (kern, key, v)
    lim = PIN_LIMITS
    assert lim[('test_g4a1_fundamental_term_equals_1d', 'max_e_incore')] == G4A1_TOL == 1e-13
    assert lim[('test_g4a1_fundamental_term_equals_1d', 'max_e_patch[forward]')] == G4A1_TOL
    assert lim[('test_g4a5_symmetric_source_mirrored_detectors', 'max_e')] == G4A5_TOL == 1e-12
    assert lim[('test_g4a1_adjoint_patches_vs_exact_fv', 'max_e_over_kappa_eps')] == G4A1_C == 10.0
    assert lim[('test_kernel_is_the_modal_sum', 'max_e_over_kappa_eps')] == C_KAPPA == 10.0
    assert (G4A5_N, G4A5_M) == (128, 64)
    for test, _ in PIN_LIMITS:
        assert callable(globals().get(test)), test


def test_pinned_decision_live(record_property):
    """The pinned decision on the running kernel and thread count: G4a.1
    (n = 256, every default configuration: in-core under both methods,
    patches under 'forward'), G4a.5 at its stated setting (n = 128, 64
    modes; 1-G loop and 2-G open at 0.1, 10, 1e3 rad/s) and the basis
    orthonormality sit at least 3x inside their limits. Pinned (owl,
    native and Haswell, equal to 3 digits): 2.457e-15 (G4a.1), 1.139e-13
    (G4a.5), 2.709e-14 (orthonormality)."""
    e1 = 0.0
    for name, loop in TOY4:
        for method in ('forward', 'adjoint'):
            K1, ref, patch = _g4a1(name, loop, 256, method)
            e = per_detector(K1, ref)
            e1 = max(e1, float(e[:, ~patch].max()))
            if method == 'forward':
                e1 = max(e1, float(e[:, patch].max()))
    e5 = max(g4a5_e(name, loop, omegas=(0.1, 10.0, 1e3))[0]
             for name, loop in (('msr_1g_flowing', 8.0), ('msr_2g_flowing', None)))
    eo = orthonormal_e()
    record_property('live_g4a1', e1)
    record_property('live_g4a5', e5)
    record_property('live_orthonormal', eo)
    assert e1 <= G4A1_TOL/PIN_MARGIN, e1
    assert e5 <= G4A5_TOL/PIN_MARGIN, e5
    assert eo <= 1e-13/PIN_MARGIN, eo
