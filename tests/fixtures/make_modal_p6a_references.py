"""Generator of tests/fixtures/modal_p6a_references.json (card TASK-20261012-03
P6a and its addendum): the test author's own references, computed with
mpmath only (no msrnoise, numpy or scipy import). Geometry R = 75 cm, H =
100 cm. Every input is a Python float (an IEEE double) stored by repr;
mpmath works at 40 significant digits and the values are stored with 30.

1. ``mean_green``: the mean over a disk section |x - c| < a of the disk's
   Dirichlet Green's function of -Laplacian (the image formula)

       G(x, x0) = (1/2 pi) [-ln|x - x0| + ln(|R^2 - x conj(x0)|/R)],

   at a point x0 inside the section (G6a.6 (b): a section detector of
   radius a = 1 cm about the in-core points of G6a.5, a point source at
   |x0 - c|/a in {0, 0.25, 0.5, 0.75, 0.99}; and, since G is symmetric,
   a point detector x0 inside an external channel source of radius 1 cm
   about the sources of G6a.6, whose local factor is pi a^2 times this
   mean; and sections of radius 2.5 cm about two of the in-core points,
   |x0 - c|/a in {0.25, 0.75}, where a factor a, invisible at a = 1, shows).
   In polar coordinates (rho, phi) centred on x0 the section is
   rho < rho_max(phi) = -d cos(phi - beta) + sqrt(a^2 - d^2 sin^2(phi -
   beta)), x0 - c = d e^(i beta); the logarithm is integrated in rho in
   closed form, int_0^P -rho ln rho drho = P^2/4 - (P^2/2) ln P, the image
   term by a nested tanh-sinh quadrature (no mean-value property used).
2. ``cross_channel``: int over a channel section of psi_01(x') G(x_d, x')
   dA' at a point detector x_d inside it (psi_01 = J_0(j01 r/R)/(sqrt(pi) R
   |J_1(j01)|), j01 by mpmath.besseljzero), the same polar coordinates
   about x_d, nested tanh-sinh (the rho ln rho endpoint included).
3. ``solid_angle``: the solid angle of the visible lateral wall r = R, 0 <=
   z <= H, from the point P at the standoff h outside the wall at height
   z_d: Omega = 2 int_0^gamma [(H - z_d)/sqrt(s^2 + (H - z_d)^2) + z_d/
   sqrt(s^2 + z_d^2)] dphi, gamma = arcsin(R/(R + h)), s(phi) = h (2R + h)/
   ((R + h) cos phi + sqrt(R^2 - (R + h)^2 sin^2 phi)) the horizontal
   distance to the wall along the horizontal direction phi off the inward
   normal (the rationalized form of (R + h) cos phi - sqrt(...)).
4. ``moments``: C_m,k = int_(-Delta)^Delta W_k(alpha) cos(m alpha) dalpha,
   Delta = arccos(R/(R + h)), W_k the Lambertian kernel n.(P - x)/(pi |P -
   x|^3) integrated over cell k's zeta = z' - z_d in [z_lo - z_d, z_hi -
   z_d]: with A = (R + h) cos alpha - R and B^2 = (R + h)^2 + R^2 - 2 R (R +
   h) cos alpha (fine at 40 digits), W = A/(pi B^2) [zeta/sqrt(B^2 +
   zeta^2)]; the alpha integral on panels of at most 0.01 rad (Gauss-
   Legendre, mpmath.quad), split at 0 and at (h/R) 10^i.
5. ``poisson_local``: S_k = int_(-Delta)^Delta W_k(alpha) P(rho, theta_d +
   alpha - theta_x)/(2 pi) dalpha, P = (1 - rho^2)/(1 - 2 rho cos phi +
   rho^2) the disk's Poisson kernel, rho = r_x/R (r_x the stored double),
   for points close to the wall (rho near 1), split at the point alpha* =
   theta_x - theta_d (when visible), at 0 and at the scales h/R and 1 -
   rho around them.
6. ``solid_angle_end`` (repair round 1, REV-0dbf0d1-02): item 3's solid
   angle at detector heights in or on the end cells of slab_1d(H, 120):
   z_d = 0 and H, 1e-9 and H - 1e-9, the first and last cell centres and
   the inner faces of the end cells (0.8333 and 99.1667 cm), every height
   the double the mesh holds (Python float arithmetic as slab_1d does it)
   and given to mpmath exactly (mp.mpf of the double, never of its decimal
   repr: at H - 1e-9 the repr 99.999999999 lies 3.6e-15 cm off the double,
   which moves Omega by 2.3e-10 relative at h = 1e-5). The wall the
   detector sees is the core's, 0 <= z <= H exactly, whatever the mesh's
   end faces.

Run with a python that has mpmath (system python3 wrote the stored fixture;
the repository venv has mpmath too since it joined the ``test`` extra on
2026-10-31):

    python3 tests/fixtures/make_modal_p6a_references.py OUT.json [PROCESSES]
"""
from __future__ import annotations

import json
import math
import multiprocessing
import sys

import mpmath as mp

DIGITS = 40
OUT_DIGITS = 30
R, H = 75.0, 100.0
A_DET = 1.0                                    # section radius of detectors and channels
A_WIDE = 2.5                                   # a section radius != 1 (a missing a is visible)
INCORE = [(0.0, 0.0), (20.0, 45.0), (37.5, 135.0), (60.0, 270.0)]
CHANNELS = [(67.5, 0.0), (37.5, 135.0), (10.0, 300.0)]
DELTAS = [0.0, 0.25, 0.5, 0.75, 0.99]
OFFSET_DEG = 40.0                              # direction of the offset, relative to theta_c
STANDOFFS = [1e-5, 1e-4, 1e-3, 5.0, 30.0]
HEIGHTS = [H*(2*k-1)/(2.0*6) for k in range(1, 7)]
Z_CELL60 = 50.41666666666667                   # slab_1d(100, 120).cell_centers[60]
N_CELLS = 120
_DZ = H/N_CELLS                                # slab_1d(H, 120): centres (k + 0.5) dz,
END_HEIGHTS = [('0', 0.0), ('1e-9', 1e-9), ('c0', 0.5*_DZ), ('f1', 0.5*_DZ+_DZ/2),
               ('f119', 118.5*_DZ+_DZ/2), ('c119', 119.5*_DZ), ('H-1e-9', H-1e-9),
               ('H', H)]                       # faces centre + dz/2 (the module's faces)
END_STANDOFFS = [1e-5, 1e-3, 5.0, 30.0]


def _s(x):
    return mp.nstr(mp.mpf(x), OUT_DIGITS, strip_zeros=False)


def _cplx(r, th):
    t = mp.radians(mp.mpf(th))
    return mp.mpc(mp.mpf(r)*mp.cos(t), mp.mpf(r)*mp.sin(t))


def _offset_point(rc, thc, delta, a):
    """The double polar coordinates (r0, theta0) of c + delta a e^(i (theta_c
    + OFFSET_DEG)) (Python float arithmetic)."""
    xc, yc = rc*math.cos(math.radians(thc)), rc*math.sin(math.radians(thc))
    ps = math.radians(thc+OFFSET_DEG)
    x, y = xc+delta*a*math.cos(ps), yc+delta*a*math.sin(ps)
    if delta == 0.0:
        return rc, thc
    return math.hypot(x, y), math.degrees(math.atan2(y, x))


def _rho_max(d, beta, a):
    def f(phi):
        c = mp.cos(phi-beta)
        s = mp.sin(phi-beta)
        return -d*c+mp.sqrt(a*a-d*d*s*s)
    return f


def mean_green(c, a, x0):
    """(1/(pi a^2)) int_{|x - c| < a} G(x, x0) dA."""
    Rm = mp.mpf(R)
    u = x0-c
    d, beta = abs(u), mp.arg(u) if abs(u) > 0 else mp.mpf(0)
    pm = _rho_max(d, beta, mp.mpf(a))

    def log_part(phi):
        P = pm(phi)
        return P*P/4-P*P/2*mp.log(P)

    def img_part(phi):
        e = mp.expj(phi)
        P = pm(phi)
        return mp.quad(lambda rho: rho*mp.log(abs(Rm*Rm-(x0+rho*e)*mp.conj(x0))/Rm), [0, P])

    tot = mp.quad(lambda phi: log_part(phi)+img_part(phi), mp.linspace(0, 2*mp.pi, 9))
    return tot/(2*mp.pi)/(mp.pi*mp.mpf(a)**2)


def cross_channel(c, b, xd, j01, N01):
    """int_{|x' - c| < b} psi_01(x') G(xd, x') dA'."""
    Rm = mp.mpf(R)
    u = xd-c
    d, beta = abs(u), mp.arg(u) if abs(u) > 0 else mp.mpf(0)
    pm = _rho_max(d, beta, mp.mpf(b))

    def inner(phi):
        e = mp.expj(phi)

        def f(rho):
            x = xd+rho*e
            psi = N01*mp.besselj(0, j01*abs(x)/Rm)
            return rho*psi*(-mp.log(rho)+mp.log(abs(Rm*Rm-x*mp.conj(xd))/Rm))
        return mp.quad(f, [0, pm(phi)])

    return mp.quad(inner, mp.linspace(0, 2*mp.pi, 9))/(2*mp.pi)


def solid_angle(h, zd):
    Rm, hm, Hm, z = mp.mpf(R), mp.mpf(h), mp.mpf(H), mp.mpf(zd)
    gam = mp.asin(Rm/(Rm+hm))

    def s(phi):
        return hm*(2*Rm+hm)/((Rm+hm)*mp.cos(phi)+mp.sqrt(Rm*Rm-(Rm+hm)**2*mp.sin(phi)**2))

    def f(phi):
        sv = s(phi)
        return (Hm-z)/mp.sqrt(sv*sv+(Hm-z)**2)+z/mp.sqrt(sv*sv+z*z)

    pts = [mp.mpf(0)]+[v for v in (hm/Rm*mp.mpf(10)**i for i in range(-1, 4)) if v < gam]+[gam]
    return 2*mp.quad(f, sorted(set(pts)))


def _W(h, alpha, zlo, zhi):
    Rm, hm = mp.mpf(R), mp.mpf(h)
    A = (Rm+hm)*mp.cos(alpha)-Rm
    B2 = (Rm+hm)**2+Rm*Rm-2*Rm*(Rm+hm)*mp.cos(alpha)
    return A/(mp.pi*B2)*(zhi/mp.sqrt(B2+zhi*zhi)-zlo/mp.sqrt(B2+zlo*zlo))


def _cell(k):
    dz = mp.mpf(H)/N_CELLS
    return k*dz, (k+1)*dz


def _panels(points, width):
    out = []
    for a, b in zip(points[:-1], points[1:]):
        k = max(1, int(mp.ceil((b-a)/width)))
        out += [a+(b-a)*i/k for i in range(k)]
    out.append(points[-1])
    return out


def moment(h, zd, m, k):
    Rm, hm = mp.mpf(R), mp.mpf(h)
    delta = mp.acos(Rm/(Rm+hm))
    zl, zh = _cell(k)
    zlo, zhi = zl-mp.mpf(zd), zh-mp.mpf(zd)
    cuts = [mp.mpf(0)]+[v for v in (hm/Rm*mp.mpf(10)**i for i in range(-2, 5)) if v < delta]
    pts = _panels(sorted(set(cuts+[delta])), mp.mpf('0.01'))
    half = mp.quad(lambda al: _W(h, al, zlo, zhi)*mp.cos(m*al), pts, method='gauss-legendre')
    return 2*half


def poisson_local(h, zd, theta_d, r_x, theta_x, k):
    Rm, hm = mp.mpf(R), mp.mpf(h)
    rh = mp.mpf(r_x)/Rm
    delta = mp.acos(Rm/(Rm+hm))
    zl, zh = _cell(k)
    zlo, zhi = zl-mp.mpf(zd), zh-mp.mpf(zd)
    ast = mp.radians(mp.mpf(theta_x)-mp.mpf(theta_d))
    ast = ast-2*mp.pi*mp.nint(ast/(2*mp.pi))

    def P(phi):
        return (1-rh*rh)/(1-2*rh*mp.cos(phi)+rh*rh)

    cuts = {-delta, delta, mp.mpf(0)}
    for c0, sc in ((mp.mpf(0), hm/Rm), (min(max(ast, -delta), delta), 1-rh)):
        cuts.add(c0)
        for i in range(-2, 12):
            for v in (c0-sc*mp.mpf(2)**i, c0+sc*mp.mpf(2)**i):
                if -delta < v < delta:
                    cuts.add(v)
    pts = _panels(sorted(cuts), mp.mpf('0.01'))
    val = mp.quad(lambda al: _W(h, al, zlo, zhi)*P(mp.radians(mp.mpf(theta_d))+al
                                                   - mp.radians(mp.mpf(theta_x))),
                  pts, method='gauss-legendre')
    return val/(2*mp.pi)


def _init():
    mp.mp.dps = DIGITS


def _job(task):
    kind, args = task
    mp.mp.dps = DIGITS
    if kind == 'mean_green':
        rc, thc, r0, t0, a = args
        return _s(mean_green(_cplx(rc, thc), a, _cplx(r0, t0)))
    if kind == 'cross_channel':
        rc, thc, r0, t0 = args
        j01 = mp.besseljzero(0, 1)
        N01 = 1/(mp.sqrt(mp.pi)*R*abs(mp.besselj(1, j01)))
        return _s(cross_channel(_cplx(rc, thc), A_DET, _cplx(r0, t0), j01, N01))
    if kind == 'solid_angle':
        return _s(solid_angle(*args))
    if kind == 'moments':
        return _s(moment(*args))
    return _s(poisson_local(*args))


def main(path, processes=8):
    mp.mp.dps = DIGITS
    out = dict(R=R, H=H, digits=OUT_DIGITS, offset_deg=OFFSET_DEG)
    rec, tasks = [], []
    for kind, centres, a, deltas in (('section_detector', INCORE, A_DET, DELTAS),
                                     ('channel_source', CHANNELS, A_DET, DELTAS),
                                     ('section_detector', INCORE[1::2], A_WIDE, DELTAS[1::2])):
        for rc, thc in centres:
            for dl in deltas:
                r0, t0 = _offset_point(rc, thc, dl, a)
                rec.append(('mean_green', dict(kind=kind, centre=[repr(rc), repr(thc)],
                                               a=repr(a), delta=repr(dl),
                                               point=[repr(r0), repr(t0)])))
                tasks.append(('mean_green', (rc, thc, r0, t0, a)))
    for rc, thc in CHANNELS:
        for dl in DELTAS:
            r0, t0 = _offset_point(rc, thc, dl, A_DET)
            rec.append(('cross_channel', dict(centre=[repr(rc), repr(thc)], b=repr(A_DET),
                                              delta=repr(dl), point=[repr(r0), repr(t0)])))
            tasks.append(('cross_channel', (rc, thc, r0, t0)))
    for h in STANDOFFS:
        for zd in HEIGHTS+[Z_CELL60]:
            rec.append(('solid_angle', dict(h=repr(h), z_d=repr(zd))))
            tasks.append(('solid_angle', (h, zd)))
    for h in END_STANDOFFS:
        for label, zd in END_HEIGHTS:
            rec.append(('solid_angle_end', dict(h=repr(h), z_d=repr(zd), label=label)))
            tasks.append(('solid_angle', (h, zd)))
    for h in (1e-5, 5.0, 30.0):
        for k in (60, 55, 0, 119):
            for m in (0, 1, 7, 50, 300):
                rec.append(('moments', dict(h=repr(h), z_d=repr(Z_CELL60), n_cells=N_CELLS,
                                            k=k, m=m)))
                tasks.append(('moments', (h, Z_CELL60, m, k)))
    for h in (1e-3, 5.0):
        dd = float(mp.degrees(mp.acos(mp.mpf(R)/(R+mp.mpf(h)))))
        for rho in (0.99, 0.9999):
            for off in (0.0, dd-0.5):
                for k in (60, 70):
                    th_d, th_x, r_x = 22.5, 22.5+off, rho*R
                    rec.append(('poisson_local', dict(h=repr(h), z_d=repr(Z_CELL60),
                                                      n_cells=N_CELLS, k=k,
                                                      theta_d=repr(th_d), r_x=repr(r_x),
                                                      theta_x=repr(th_x))))
                    tasks.append(('poisson_local', (h, Z_CELL60, th_d, r_x, th_x, k)))
    with multiprocessing.Pool(processes, initializer=_init) as pool:
        vals = pool.map(_job, tasks, chunksize=1)
    for key in ('mean_green', 'cross_channel', 'solid_angle', 'moments', 'poisson_local',
                'solid_angle_end'):
        out[key] = []
    for (key, d), v in zip(rec, vals):
        d = dict(d)
        d['omega' if key.startswith('solid_angle') else 'value'] = v
        out[key].append(d)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
