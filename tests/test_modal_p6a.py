"""Gates G6a.1-G6a.14 of card TASK-20261012-03 P6a (the tomography forward
model on the cylinder, msrnoise.modal) and its addendum of 2026-10-23
(the standoff point detector, D3; G6a.10-G6a.14, G6a.3', G6a.4', G6a.4-L),
with the owner's decisions recorded on the card:

* G6a.1 (after the results, "Term-scale bound"): e <= 1e-13 relative to
  the summed |terms| of the modal sum (here: per shape and detector, max
  over cells of |dK| over max over cells of sum_p sum_t |F_p,t| |e_p,t,k
  - local_t,k/B_p^2| + sum_t |S_t| |local_t,k|, times the detector's
  normalization and electronics factor), not relative to |K|.
* G6a.7 (a) and G6a.13 (a) (after the results, "Max-normalized"): a
  pair's harmonic l off its orders m = +-l (mod N_az) is judged against
  the largest per-pair contribution over all pairs (per omega and
  source), not against that pair's own maximum.
* D3 (after the results): DISK_ZONE_NODES = 8, DISK_ZONE_PANEL_MAX_CM =
  7.5 (2Q = 16 nodes on the same panels); the foot-point split
  DISK_ZONE_FOOT_GRADING = 1.0 (after the results, third stop): wall zones
  also split at each standoff detector's foot point theta_d, graded at
  theta_d -+ w_d 2^i below Delta, w_d = h/sqrt(R (R + h)) rad (the module's
  stated rule; RA zone rules unchanged by it).

References, derived here from the card and not read from the code under
test or from the implementer's drivers:

* in-core detectors: the transverse factor psi_mn at the point and, for a
  section, the section mean of psi_mn by a 32 x 96 polar rule (no Graf
  theorem); the axial row w_g x overlap/length (no D); the Kummer factor
  from the image formula in real arithmetic (test_modal_p4b.my_image), the
  mean over a section of -ln|x - x'| written here (rho >= a: -ln rho;
  inside -ln a + (a^2 - rho^2)/(2 a^2)) and checked against the fixture's
  mpmath means of the image formula (tests/fixtures/
  make_modal_p6a_references.py, 40 digits, system python3 + mpmath, polar
  coordinates centred on the source point); its pair series at 32726
  pairs from this file's factors;
* the element kernel by this file's transposed solves of each pair's FV
  block (noise_field.system_block of test_modal_p4b's pair systems), the
  rows, factors, weights and Kummer terms built here;
* standoff detectors: the Lambertian kernel's zeta integral in the
  arctangent form 2 cos((t_b + t_a)/2) sin((t_b - t_a)/2), t = atan(zeta/B)
  (not the module's rationalized difference), this file's graded alpha
  rule with 20 Gauss-Legendre nodes per panel (self-converged against 40),
  anchored on the fixture's mpmath moments; the solid angle of the visible
  wall and the Poisson-kernel local factor near the wall by mpmath
  (fixture), the solid angle also at heights in and on the end cells
  (z_d = 0, H, H - 1e-9, ...: fixture solid_angle_end, mpmath on the exact
  doubles, cross-checked in the wall's alpha coordinates to 3e-30); the
  wall is r = R, 0 <= z <= H, so the standoff references take the mesh's
  interior faces and the core's ends exactly (my_core_faces; slab_1d(100,
  120)'s last face is 100.00000000000001, REV-0dbf0d1-02); the m-series of
  the local factor with this file's moments;
  G6a.10's reference as the card states it (the per-pair wall current per
  cell from disk_axial_responses on one-cell window patches, times this
  file's amp_mn, c_mn and alpha quadrature of W_u(alpha) {cos,
  sin}(m (theta_d + alpha)), summed over pairs and cells);
* ring arrays and harmonics: the card's names, order and azimuths, and U =
  F kron I with F[l, a] = N^(-1/2) exp(-2 pi i a l/N) built here.

Metrics: e(x, ref) = max|x - ref|/max|ref| (abs-max denominators), per
detector where the card says so. Geometry R = 75 cm, H = 100 cm; media
msr_1g_flowing (D = 1) and msr_2g_flowing (D = 1.45, 0.85) as shipped, u =
20 cm/s; D != 1 checks use the 2-G medium or the 1-G medium with D = 1.7.

Default suite (about 12 min on owl at four threads, each test under
about 45 s): the construction tests, the fixture checks, G6a.6, G6a.7
(c), G6a.10 (b)-(c), G6a.11 and G6a.12 at their settings or on stated
subsets, G6a.1, G6a.2, G6a.5, G6a.7 (a)-(b), G6a.8, G6a.10 (a), G6a.13
and G6a.14 on subsets (stated per test), a five-zone check of the D3
rule, and the end-cell rule of the standoff faces (REV-0dbf0d1-02: the
solid angle, the local factor and meshes whose end face lies 1e-13 cm off
the core, and the face arrays bit for bit). MSRNOISE_ST_P6A_FULL=1 runs the full settings of those gates,
G6a.3', G6a.4' and G6a.4-L (hours per kernel: 2037- and 8164-pair zone
kernels on all 72 zones) and the fixture regeneration.

Not covered here: G6a.14's bitwise comparison with the pre-addendum
modal.py (sha256 5ce096b2..., an untracked copy) and the SE guards'
comparison with the implementer's D3 run records; the opt-in tests pin
the recorded values of the final-file runs instead (G6a.3' worst e_Q per
array and medium, G6a.4-L's steps per ring and M_req, G6a.4' M_req =
1017).

Mutants: the implementer's MA1-MA9, MB1-MB35, MS1-MS12 and MT1-MT11
(descriptions only; replacements written here, 79 variants) and this
file's MP1-MP19, run against an export of 0dbf0d1; the end-cell fix's
MR1-MR8 (descriptions only) and this file's MP20-MP26, run against an
export of 6761338 (kill matrices in the test author's reports). MR3 (the
end faces set for every detector) and MR8 (a detector on the last cell's
lower face left out of that cell) change the results by at most 2e-14
relative and are killed only by test_standoff_faces_end_cells_only's
bitwise comparison.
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
from scipy.special import jn_zeros, jv, jvp

from msrnoise import flowing, modal, noise_field as nf, noise_sim as ns, spectra
from msrnoise.mesh import Mesh1D, slab_1d

import test_modal_p4a as p4a
import test_modal_p4b as p4b

FULL = os.environ.get('MSRNOISE_ST_P6A_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P6A_FULL=1')

R, H = p4b.R, p4b.H
BAND = p4b.BAND
OMEGA_5 = (0.1, 1.0, 10.0, 100.0, 1000.0)
MATS = p4b.MATS
C4 = tuple((m, loop) for m in MATS for loop in (8.0, None))
C2L = tuple((m, 8.0) for m in MATS)
J01 = p4b.J01
FIXTURE = Path(__file__).parent/'fixtures'/'modal_p6a_references.json'
_e = p4b._e

# G6a.1's shapes S7 (points and 1 cm channels)
S7 = (('p72.5_0', ('point', 72.5, 0.0, None)), ('p67.5_22.5', ('point', 67.5, 22.5, None)),
      ('p37.5_10', ('point', 37.5, 10.0, None)), ('p12.5_0', ('point', 12.5, 0.0, None)),
      ('p0_0', ('point', 0.0, 0.0, None)), ('c67.5_0', ('channel', 67.5, 0.0, 1.0)),
      ('c37.5_135', ('channel', 37.5, 135.0, 1.0)))
ZK6 = tuple(H*(2*k-1)/12.0 for k in range(1, 7))        # the z_k of N_ax = 6


def _tid(c):
    return '-'.join(str(t) for t in c)


def shape_of(spec):
    kind, r0, t0, a = spec
    return modal.disk_point(r0, t0) if kind == 'point' else modal.disk_channel(r0, t0, a)


def s7_shapes():
    return [shape_of(s) for _, s in S7]


def t_abs(G):
    """T_abs: relative absorption, coefficient 1 in every group (both groups
    of the shipped 2-G medium have sigma_a > 0)."""
    return ns.Term('absorption', ns.uniform(), 0 if G == 1 else (1.0, 1.0), ns.RELATIVE, 1.0)


def is_cross(t):
    return p4b.is_cross(t)


@functools.lru_cache(maxsize=None)
def _fixture():
    with open(FIXTURE) as f:
        return json.load(f)


def _gl(a, b, n):
    x, w = leggauss(n)
    return 0.5*(b-a)*x+0.5*(a+b), 0.5*(b-a)*w


def my_jinc(x):
    x = np.asarray(x, dtype=float)
    xs = np.where(x == 0.0, 1.0, x)
    return np.where(x == 0.0, 1.0, 2.0*jv(1, xs)/xs)


def my_mesh_faces(mesh):
    """Cell faces of a Mesh1D as the mesh places them: the first cell's left
    edge, then every centre plus half its width (a detector exactly on a
    face at a small standoff splits its kernel between the two cells, so
    the faces must be the mesh's to the last bit)."""
    c, w = np.asarray(mesh.cell_centers), np.asarray(mesh.cell_widths)
    return np.concatenate([[c[0]-0.5*w[0]], c+0.5*w])


def my_faces(n):
    """Cell faces of slab_1d(H, n) as the mesh places them (my_mesh_faces);
    the end faces can lie an ulp outside [0, H] (n = 120: the last face is
    100.00000000000001)."""
    return my_mesh_faces(slab_1d(H, n))


def my_core_faces(n):
    """The faces of the wall a standoff detector sees on slab_1d(H, n): the
    mesh's interior faces (my_faces, bit for bit) and the core's ends, z = 0
    and z = H exactly. The lateral wall is r = R, 0 <= z <= H whatever the
    mesh's end faces, so no reference integrates a sliver beyond the core
    (n = 120: 1.4e-14 cm above H; at a detector at z = H it lies at the
    kernel's peak, REV-0dbf0d1-02)."""
    f = my_faces(n).copy()
    f[0], f[-1] = 0.0, H
    return f


# ===========================================================================
# A. detectors written here
# ===========================================================================

def ring(n_az, n_ax, groups=None, **kw):
    return modal.ring_array(H, n_az, n_ax, groups=groups, **kw)


def ex_weights(G):
    return None if G == 1 else (1.0, 0.0)


def in_weights(G):
    return None if G == 1 else (1.0, 1.0)


def incore_set(G, *, axis_section=1.0, prefix='i'):
    """IC5 with windows of 5 cm at the six z_k: the axis (a section of radius
    axis_section, or a point with None) and the points (37.5, 45 + 90 i)."""
    out = []
    pts = [(0.0, 0.0, axis_section)]+[(37.5, 45.0+90.0*i, None) for i in range(4)]
    for q, (r, t, a) in enumerate(pts):
        for k, z in enumerate(ZK6):
            out.append(modal.DiskInCoreDetector(f'{prefix}{q}_z{k+1}', r, t, z-2.5, z+2.5,
                                                section_radius_cm=a, groups=in_weights(G)))
    return out


def extra_set(G):
    """Normalization and electronics variants: an 'own' patch, an in-core
    section with electronics, an 'own' in-core point."""
    el = dict(gain=2.0, time_constant_s=0.01, delay_s=0.003)
    return [modal.DiskPatchDetector('x_own', 45.0, 15.0, 40.0, 45.0, groups=ex_weights(G),
                                    normalization='own'),
            modal.DiskInCoreDetector('x_el', 20.0, 45.0, 30.0, 40.0, section_radius_cm=2.0,
                                     groups=in_weights(G), electronics=el),
            modal.DiskInCoreDetector('x_ownp', 60.0, 270.0, 55.0, 60.0, groups=in_weights(G),
                                     normalization='own')]


def det1(G):
    """G6a.1's detectors: RA(8, 6) (2-G (1, 0)), IC5 (2-G (1, 1)), extras."""
    return list(ring(8, 6, ex_weights(G)))+incore_set(G)+extra_set(G)


def my_T_incore(d, m, j):
    """(T_cos, T_sin): psi_mn at the point, times the section mean factor
    2 J_1(j a/R)/(j a/R) for a section (the identity is checked against a
    polar rule in test_incore_factors)."""
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    f = 1.0 if d.section_radius_cm is None else my_jinc(j*d.section_radius_cm/R)
    tc = p4b.my_psi(m, j, d.r_cm, d.theta_deg)*f
    ts = np.where(m == 0, 0.0, p4b.my_psi(m, j, d.r_cm, d.theta_deg, 'sin')*f)
    return tc, ts


def my_amp(m, j):
    """-d_r psi_mn(R) R / {cos, sin}: -N_mn j_mn J_m'(j_mn) (jvp)."""
    return -p4b.my_norm(m, j)*np.asarray(j, dtype=float)*jvp(np.asarray(m), j)


def my_T_standoff(d, m, j):
    m = np.asarray(m)
    a = m*math.radians(d.theta_deg)
    amp = my_amp(m, j)
    return amp*np.cos(a), np.where(m == 0, 0.0, amp*np.sin(a))


def my_T_any(d, m, j):
    if isinstance(d, modal.DiskInCoreDetector):
        return my_T_incore(d, m, j)
    if isinstance(d, modal.DiskStandoffDetector):
        return my_T_standoff(d, m, j)
    return p4b.my_T(d, m, j)


def my_row_any(fund, med3d, d):
    """Patch: w_g D_g overlap; in-core: w_g overlap/length (no D)."""
    if isinstance(d, modal.DiskPatchDetector):
        return p4b.my_row(fund, med3d, d)
    G, n = fund.G, fund.n
    w = p4a.my_weights(d.groups, G)
    f = p4a.my_overlap(fund.mesh, d.z_lo_cm, d.z_hi_cm)/(d.z_hi_cm-d.z_lo_cm)
    row = np.zeros(G*n)
    for g in range(G):
        row[g*n:(g+1)*n] = w[g]*f
    return row


def my_y0_any(fund, med3d, d):
    tc, _ = my_T_any(d, np.array([0]), np.array([J01]))
    return float(tc[0])*float(my_row_any(fund, med3d, d)@fund.phi0.ravel())


# ===========================================================================
# B. ring arrays and harmonics (G6a.1 part 2, G6a.7 (c))
# ===========================================================================

def test_ring_array_geometry():
    """ring_array(H, N_az, N_ax): DiskPatchDetector named f'{prefix}a{a}_z{k}',
    ordered by azimuth a, then k; theta_a = theta0 + 360 a/N_az degrees,
    windows window_cm long centred at H (2k - 1)/(2 N_ax); width, groups,
    normalization, electronics passed through."""
    for na, nx, t0 in ((8, 6, 0.0), (16, 6, 0.0), (4, 12, 10.0), (2, 3, -30.0)):
        arr = modal.ring_array(H, na, nx, theta0_deg=t0)
        assert len(arr) == na*nx
        for i, d in enumerate(arr):
            a, k = divmod(i, nx)
            k += 1
            assert isinstance(d, modal.DiskPatchDetector)
            assert d.name == f'a{a}_z{k}'
            assert d.theta_deg == t0+360.0*a/na
            assert d.width_deg == 15.0
            zc = H*(2*k-1)/(2.0*nx)
            assert abs(d.z_lo_cm-(zc-2.5)) <= 1e-12 and abs(d.z_hi_cm-(zc+2.5)) <= 1e-12
            assert d.groups is None and d.normalization == 'absolute' and d.electronics is None
    el = dict(gain=3.0)
    a2 = modal.ring_array(80.0, 4, 3, width_deg=20.0, window_cm=4.0, groups=(1.0, 0.0),
                          normalization='own', electronics=el, prefix='x_')
    d = a2[4]
    assert d.name == 'x_a1_z2' and d.theta_deg == 90.0 and d.width_deg == 20.0
    assert abs(d.z_lo_cm-(40.0-2.0)) <= 1e-12 and abs(d.z_hi_cm-42.0) <= 1e-12
    assert d.groups == (1.0, 0.0) and d.normalization == 'own' and d.electronics == el


def test_ring_array_is_the_memo_array_but_for_the_names():
    """G6a.1, part 2: ring_array(100, 8, 6) equals memo_array(100) in every
    field but the names, exactly."""
    ra, mo = modal.ring_array(100.0, 8, 6), modal.memo_array(100.0)
    assert len(ra) == len(mo) == 48
    for a, b in zip(ra, mo):
        for f in ('theta_deg', 'width_deg', 'z_lo_cm', 'z_hi_cm', 'groups', 'normalization',
                  'electronics'):
            assert getattr(a, f) == getattr(b, f), f
        assert type(a) is type(b) and a.name != b.name


def test_ring_array_refusals():
    """Overlapping patches (width > 360/N_az) or windows (window > H/N_ax)
    are refused; touching ones (equality) are accepted."""
    assert len(modal.ring_array(H, 8, 6, width_deg=45.0)) == 48
    assert len(modal.ring_array(H, 8, 5, window_cm=20.0)) == 40
    assert len(modal.ring_array(H, 24, 1, width_deg=15.0)) == 24
    with pytest.raises(ValueError, match='overlap'):
        modal.ring_array(H, 8, 6, width_deg=45.0+1e-9)
    with pytest.raises(ValueError, match='overlap'):
        modal.ring_array(H, 25, 1)
    with pytest.raises(ValueError, match='overlap'):
        modal.ring_array(H, 8, 5, window_cm=20.0+1e-9)
    for bad in (0, -1, 2.0, True):
        with pytest.raises(ValueError):
            modal.ring_array(H, bad, 6)
        with pytest.raises(ValueError):
            modal.ring_array(H, 8, bad)


def test_standoff_array_geometry():
    """standoff_array(H, N_az, N_ax, h): DiskStandoffDetector named
    f'{prefix}a{a}_z{k}', azimuth then k, theta_a = theta0 + 360 a/N_az, z_k
    = H (2k - 1)/(2 N_ax), the standoff h; Delta = arccos(R/(R + h)) (20.364
    deg at h = 5, 44.415 deg at h = 30, card SB.1)."""
    arr = modal.standoff_array(H, 8, 6, 5.0, theta0_deg=7.0, prefix='s')
    assert len(arr) == 48
    for i, d in enumerate(arr):
        a, k = divmod(i, 6)
        assert isinstance(d, modal.DiskStandoffDetector)
        assert d.name == f'sa{a}_z{k+1}' and d.theta_deg == 7.0+45.0*a
        assert abs(d.z_cm-H*(2*k+1)/12.0) <= 1e-12 and d.standoff_cm == 5.0
    for h, ref in ((5.0, 20.364), (30.0, 44.415)):
        d = modal.DiskStandoffDetector('s', 0.0, 50.0, h)
        assert abs(d.half_angle_deg(R)-math.degrees(math.acos(R/(R+h)))) <= 1e-12
        assert abs(d.half_angle_deg(R)-ref) <= 5e-4
    for h in (1e-5, 1e-4, 1e-3):
        d = modal.DiskStandoffDetector('s', 0.0, 50.0, h)
        # arccos loses half the digits at small h: atan(sqrt(h (2R + h))/R)
        ref = math.atan(math.sqrt(h*(2.0*R+h))/R)
        assert abs(d.half_angle_rad(R)-ref) <= 1e-14*ref


def my_U(na, nx):
    a = np.arange(na)
    F = np.exp(-2j*math.pi*np.mod(np.outer(a, a), na)/na)/math.sqrt(na)
    return np.kron(F, np.eye(nx))


@pytest.mark.parametrize('na,nx', ((8, 6), (16, 6), (4, 12), (2, 3), (5, 2)))
def test_ring_harmonic_matrix(na, nx):
    """U = F kron I, F[l, a] = N^(-1/2) exp(-2 pi i a l/N) (C3; built here)
    within 1e-15; unitary, ||U^H U - I||_max <= 1e-15 x N_az (G6a.7 (c))."""
    U = modal.ring_harmonic_matrix(na, nx)
    assert U.shape == (na*nx, na*nx)
    assert np.abs(U-my_U(na, nx)).max() <= 1e-15
    assert np.abs(U.conj().T@U-np.eye(na*nx)).max() <= 1e-15*na


def test_ring_harmonics_kernel_and_csd():
    """ring_harmonics: a kernel along any axis is U applied there; a CSD on
    axes (i, j) is U S U^H; inverse=True applies U^H (U^H S U); U S U^H then
    U^H . U returns S within 1e-14 relative (G6a.7 (c)); refusals."""
    rng = np.random.default_rng(20261024)
    na, nx = 8, 6
    D = na*nx
    U = my_U(na, nx)
    K = rng.normal(size=(3, D, 5))+1j*rng.normal(size=(3, D, 5))
    got = modal.ring_harmonics(K, na, nx, axis=1)
    assert _e(got, np.einsum('hd,fds->fhs', U, K)) <= 1e-14
    got2 = modal.ring_harmonics(np.moveaxis(K, 1, -1), na, nx, axis=-1)
    assert _e(np.moveaxis(got2, -1, 1), got) <= 1e-15
    assert _e(modal.ring_harmonics(got, na, nx, axis=1, inverse=True), K) <= 1e-14
    X = rng.normal(size=(4, D, D))+1j*rng.normal(size=(4, D, D))
    S = X@np.conj(np.swapaxes(X, 1, 2))
    Sh = modal.ring_harmonics(S, na, nx, axis=(1, 2))
    assert _e(Sh, U[None]@S@U.conj().T[None]) <= 1e-14
    back = modal.ring_harmonics(Sh, na, nx, axis=(1, 2), inverse=True)
    assert _e(back, S) <= 1e-14
    assert _e(modal.ring_harmonics(S, na, nx, axis=(1, 2), inverse=True),
              U.conj().T[None]@S@U[None]) <= 1e-14
    # an azimuthally uniform CSD (a block circulant) is block diagonal in l
    C = rng.normal(size=(na, nx, nx))+1j*rng.normal(size=(na, nx, nx))
    Sc = np.zeros((D, D), dtype=complex)
    for a in range(na):
        for b in range(na):
            Sc[a*nx:(a+1)*nx, b*nx:(b+1)*nx] = C[(b-a) % na]
    Sch = modal.ring_harmonics(Sc, na, nx, axis=(0, 1))
    off = Sch.copy()
    for l in range(na):
        off[l*nx:(l+1)*nx, l*nx:(l+1)*nx] = 0.0
    assert np.abs(off).max() <= 1e-13*np.abs(Sch).max()
    for bad in (dict(axis=0), dict(axis=(1, 1)), dict(axis=(1, 2, 0)), dict(axis=5),
                dict(axis=True)):
        with pytest.raises(ValueError):
            modal.ring_harmonics(K, na, nx, **bad)
    with pytest.raises(ValueError):
        modal.ring_harmonics(np.full((D,), np.nan), na, nx, axis=0)


# ===========================================================================
# C. in-core detectors: factors, rows, static readings, refusals
# ===========================================================================

INCORE_PROBES = ((0.0, 0.0, None), (20.0, 45.0, None), (37.5, 135.0, 1.0), (60.0, 270.0, 1.0),
                 (10.0, -100.0, 4.0), (70.0, 200.0, 5.0), (0.0, 0.0, 3.0))


def test_incore_factors():
    """disk_incore_factors: a point gives psi_mn,{cos,sin}(r_d, theta_d); a
    section of radius a the section mean of psi_mn by this file's 32 x 96
    polar rule (no Graf theorem): within 1e-12 of max|T| over the first 300
    pairs and the orders 41, 87, 150 (first zeros); T_sin = 0 at m = 0."""
    pr = p4b.my_pairs(300)
    m = np.concatenate([pr['m'], [41, 87, 150]])
    j = np.concatenate([pr['j'], jn_zeros(41, 1), jn_zeros(87, 1), jn_zeros(150, 1)])
    for r0, t0, a in INCORE_PROBES:
        d = modal.DiskInCoreDetector('d', r0, t0, 10.0, 20.0, section_radius_cm=a)
        tc, ts = modal.disk_incore_factors(R, d, m, j)
        if a is None:
            rc = p4b.my_psi(m, j, r0, t0)
            rs = np.where(m == 0, 0.0, p4b.my_psi(m, j, r0, t0, 'sin'))
        else:
            r, t, w = p4b.my_rule(r0, t0, a)
            area = math.pi*a*a
            rc = np.array([np.sum(w*p4b.my_psi(mm, jj, r, t)) for mm, jj in zip(m, j)])/area
            rs = np.array([0.0 if mm == 0 else np.sum(w*p4b.my_psi(mm, jj, r, t, 'sin'))
                           for mm, jj in zip(m, j)])/area
        scale = max(np.abs(rc).max(), np.abs(rs).max())
        assert max(np.abs(tc-rc).max(), np.abs(ts-rs).max()) <= 1e-12*scale, (r0, t0, a)
        assert np.all(ts[m == 0] == 0.0)
        e2 = np.abs(np.asarray(my_T_incore(d, m, j))-np.array([tc, ts])).max()
        assert e2 <= 1e-12*scale
    with pytest.raises(ValueError, match='outside the disk'):
        modal.disk_incore_factors(R, modal.DiskInCoreDetector('o', 74.5, 0.0, 1.0, 2.0,
                                                              section_radius_cm=1.0), m, j)
    with pytest.raises(ValueError):
        modal.disk_incore_factors(R, modal.memo_array(H)[0], m, j)


def test_incore_detector_refusals():
    """DiskInCoreDetector: r >= 0, 0 <= z_lo < z_hi, a section radius > 0,
    a known normalization; G >= 2 needs group weights."""
    for kw in (dict(r_cm=-1.0), dict(z_lo_cm=5.0, z_hi_cm=5.0), dict(z_lo_cm=-1.0),
               dict(section_radius_cm=0.0), dict(section_radius_cm=-1.0),
               dict(normalization='relative'), dict(name='')):
        base = dict(name='d', r_cm=10.0, theta_deg=0.0, z_lo_cm=1.0, z_hi_cm=2.0)
        base.update(kw)
        with pytest.raises(ValueError):
            modal.DiskInCoreDetector(**base)
    d = modal.DiskInCoreDetector('d', 10.0, 0.0, 1.0, 2.0)
    with pytest.raises(ValueError, match='required'):
        d.group_weights(2)


@pytest.mark.parametrize('name,D', (('msr_2g_flowing', None), ('msr_1g_flowing', 1.7)),
                         ids=('2G', '1G_D1.7'))
def test_incore_axial_rows_have_no_D(name, D):
    """disk_axial_rows: an in-core detector's row is w_g x the overlap of
    each cell with the window over the window length (the window mean of
    the flux, no D_g); a patch's stays w_g D_g x overlap (D != 1)."""
    ds = p4b.disk_sys(name, 8.0, 40, D)
    fund, med3d, _ = p4b.my_fundamental(name, 8.0, 40, D)
    G = ds.G
    dets = [modal.DiskInCoreDetector('i', 20.0, 45.0, 12.3, 31.7, groups=in_weights(G)),
            modal.DiskInCoreDetector('j', 0.0, 0.0, 50.0, 52.5, section_radius_cm=1.0,
                                     groups=(0.3, 1.7) if G == 2 else None),
            modal.DiskPatchDetector('p', 0.0, 15.0, 12.3, 31.7, groups=ex_weights(G))]
    got = modal.disk_axial_rows(ds, dets)
    ref = np.array([my_row_any(fund, med3d, d) for d in dets])
    assert np.abs(got-ref).max() <= 1e-15*np.abs(ref).max()
    # the in-core row sums to sum_g w_g (a mean), whatever D_g
    w = p4a.my_weights(dets[0].groups, G)
    assert abs(got[0].sum()-w.sum()) <= 1e-13


@pytest.mark.parametrize('name', MATS)
def test_incore_static_readings_and_own(name):
    """disk_static_readings of in-core detectors: psi_01(r_d) (times 2
    J_1(j01 a/R)/(j01 a/R) for a section) times sum_g w_g mean_window
    phi0_g, within 1e-13; disk_kernel with 'own' is 'absolute' over y0."""
    ds = p4b.disk_sys(name, 8.0, 64)
    fund, med3d, _ = p4b.my_fundamental(name, 8.0, 64)
    G = ds.G
    dets = [modal.DiskInCoreDetector(f'i{q}', r, t, 30.0, 45.0, section_radius_cm=a,
                                     groups=in_weights(G))
            for q, (r, t, a) in enumerate(INCORE_PROBES)]
    y0 = modal.disk_static_readings(ds, dets)
    ref = np.array([my_y0_any(fund, med3d, d) for d in dets])
    assert np.abs(y0-ref).max() <= 1e-13*np.abs(ref).max()
    assert np.all(y0 > 0)
    own = [modal.DiskInCoreDetector(d.name+'o', d.r_cm, d.theta_deg, d.z_lo_cm, d.z_hi_cm,
                                    section_radius_cm=d.section_radius_cm, groups=d.groups,
                                    normalization='own') for d in dets]
    src = [modal.disk_external_source('s', modal.disk_point(50.0, 10.0), z0_cm=70.0)]
    ka = modal.disk_kernel(ds, src, dets, [3.0], n_modes=30)['K'][0, :, 0]
    ko = modal.disk_kernel(ds, src, own, [3.0], n_modes=30)['K'][0, :, 0]
    assert np.abs(ko-ka/ref).max() <= 1e-13*np.abs(ka/ref).max()
    for d in dets:
        assert d.describe(ds)['y0'] == pytest.approx(float(modal.disk_static_readings(ds,
                                                                                     [d])[0]))


def my_mean_log(rho, a):
    """Mean over the disk |x - c| < a of -ln|x - x'| at |x' - c| = rho."""
    rho = np.asarray(rho, dtype=float)
    return np.where(rho >= a, -np.log(np.where(rho > 0, rho, 1.0)),
                    -math.log(a)+(a*a-rho*rho)/(2.0*a*a))


def _xy(r, t):
    return r*math.cos(math.radians(t)), r*math.sin(math.radians(t))


def my_gbar(det, x, y):
    """The detector's mean of G(., x') at x' = (x, y): a point, G(x_d, x');
    a section, (1/2 pi)[mean -ln + ln(|R^2 - c conj(x')|/R)] (image term
    harmonic in x: its centre value), in real arithmetic."""
    a = det.section_radius_cm
    if a is None:
        r, t = np.hypot(x, y), np.degrees(np.arctan2(y, x))
        return p4b.my_image(det.r_cm, det.theta_deg, r, t) if np.ndim(x) == 0 else \
            p4b.my_image(r, t, det.r_cm, det.theta_deg)
    cx, cy = _xy(det.r_cm, det.theta_deg)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho = np.hypot(x-cx, y-cy)
    # |R^2 - c conj(x')|^2 = R^4 - 2 R^2 (c . x') + |c|^2 |x'|^2
    img = 0.5*np.log((R**4-2.0*R*R*(cx*x+cy*y)+(cx*cx+cy*cy)*(x*x+y*y))/(R*R))
    return (my_mean_log(rho, a)+img)/(2.0*math.pi)


def my_S_incore(det, spec, cross):
    """S(d, t) of an in-core detector: g(x0) Gbar(x0) for a point source;
    a channel by this file's 32 x 96 polar rule of g Gbar (sources disjoint
    from the detector), or the fixture's mpmath value for a point detector
    at a channel's centre."""
    kind, r0, t0, a = spec
    if kind == 'point':
        g = float(p4b.my_psi01(r0)) if cross else 1.0
        x, y = _xy(r0, t0)
        return g*float(my_gbar(det, x, y))
    if det.section_radius_cm is None:
        xd, yd = _xy(det.r_cm, det.theta_deg)
        xc, yc = _xy(r0, t0)
        if math.hypot(xd-xc, yd-yc) < a:
            return fixture_inside_channel(spec, det, cross)
    else:
        xd, yd = _xy(det.r_cm, det.theta_deg)
        xc, yc = _xy(r0, t0)
        assert math.hypot(xd-xc, yd-yc) >= a+det.section_radius_cm
    r, t, w = p4b.my_rule(r0, t0, a)
    g = w*(p4b.my_psi01(r) if cross else 1.0)
    x, y = r*np.cos(np.radians(t)), r*np.sin(np.radians(t))
    return float(np.sum(g*my_gbar(det, x, y)))


def fixture_inside_channel(spec, det, cross):
    kind, r0, t0, a = spec
    fx = _fixture()
    for v in (fx['cross_channel'] if cross else fx['mean_green']):
        if (not cross and v['kind'] != 'channel_source'):
            continue
        if [float(c) for c in v['centre']] == [r0, t0] and \
                [float(c) for c in v['point']] == [det.r_cm, det.theta_deg]:
            val = float(v['value'])
            return val if cross else math.pi*a*a*val
    raise KeyError((spec, det.name, cross))


def my_S_any(det, spec, cross):
    if isinstance(det, modal.DiskInCoreDetector):
        return my_S_incore(det, spec, cross)
    return p4b.my_S(det, spec, cross)


def test_mean_log_formula_against_the_fixture():
    """This file's section mean of G (my_gbar: the mean-value formula) against
    the fixture's mpmath quadrature of the image formula (polar coordinates
    centred on the source point), every case: within 1e-14 relative."""
    for v in _fixture()['mean_green']:
        rc, tc = (float(c) for c in v['centre'])
        r0, t0 = (float(c) for c in v['point'])
        a = float(v['a'])
        det = modal.DiskInCoreDetector('d', rc, tc, 1.0, 2.0, section_radius_cm=a)
        x, y = _xy(r0, t0)
        got = float(my_gbar(det, x, y))
        assert abs(got-float(v['value'])) <= 1e-14*abs(float(v['value'])), v


@pytest.mark.parametrize('cross', (False, True), ids=('external', 'cross_section'))
def test_g6a6b_overlapping_point_source(cross, record_property):
    """G6a.6 (b): a section detector (a = 1 cm) at the in-core points of
    G6a.5 and a point source inside it, |x' - x_d|/a in {0, 0.25, 0.5,
    0.75, 0.99}: disk_local_factor and the shape-kernel path's vectorized
    factor against the fixture's mpmath mean of the image formula over the
    section (times psi_01(x') for a cross-section term): e <= 1e-12; also
    sections of a = 2.5 cm (two points, 0.25 and 0.75: a factor a in the
    inside formula, invisible at a = 1)."""
    worst = 0.0
    cases = [v for v in _fixture()['mean_green'] if v['kind'] == 'section_detector']
    assert len(cases) == 24 and sum(float(v['a']) == 1.0 for v in cases) == 20
    for v in cases:
        rc, tc = (float(c) for c in v['centre'])
        r0, t0 = (float(c) for c in v['point'])
        det = modal.DiskInCoreDetector('d', rc, tc, 1.0, 2.0,
                                       section_radius_cm=float(v['a']))
        g = float(p4b.my_psi01(r0)) if cross else 1.0
        ref = g*float(v['value'])
        sh = modal.disk_point(r0, t0)
        got = modal.disk_local_factor(R, det, sh, cross_section=cross)
        vec = float(modal._shape_local_factors(R, [det], [sh], cross)[0, 0])
        e = max(abs(got-ref), abs(vec-ref))/abs(ref)
        worst = max(worst, e)
        assert e <= 1e-12, (v, got, vec, ref)
    record_property('e_max', worst)


@pytest.mark.parametrize('cross', (False, True), ids=('external', 'cross_section'))
def test_point_detector_inside_a_channel(cross, record_property):
    """A point detector inside a channel source (1 cm) at the sources of
    G6a.6, |x_d - c|/b in {0, ..., 0.99}: external, pi b^2 x the fixture's
    mpmath mean of G over the channel (e <= 1e-12, MB7); cross section, the
    fixture's mpmath int psi_01 G dA': at the centre e <= 1e-13 (the split
    psi_01(x_d) part is exact there), off the centre e <= 1e-5 (reported;
    the remainder (psi_01(x') - psi_01(x_d)) G is not smooth at x_d and the
    section rule is centred on the channel: 1.5e-6 at worst, |x_d - c| =
    0.99 b at (67.5, 0), owl)."""
    fx = _fixture()
    cases = (fx['cross_channel'] if cross else
             [v for v in fx['mean_green'] if v['kind'] == 'channel_source'])
    assert len(cases) == 15
    worst = 0.0
    for v in cases:
        rc, tc = (float(c) for c in v['centre'])
        r0, t0 = (float(c) for c in v['point'])
        det = modal.DiskInCoreDetector('d', r0, t0, 1.0, 2.0)
        ref = float(v['value'])*(1.0 if cross else math.pi)
        got = modal.disk_local_factor(R, det, modal.disk_channel(rc, tc, 1.0),
                                      cross_section=cross)
        e = abs(got-ref)/abs(ref)
        worst = max(worst, e)
        tol = 1e-12 if not cross else (1e-13 if float(v['delta']) == 0.0 else 1e-5)
        assert e <= tol, (v, got, ref)
    record_property('e_max', worst)


G6A6_DETS = ((0.0, 0.0), (20.0, 45.0), (37.5, 135.0), (60.0, 270.0))
G6A6_SRCS = ((67.5, 0.0), (37.5, 135.0), (10.0, 300.0))
G6A6_M = 32726


@functools.lru_cache(maxsize=None)
def _pairs_big(M):
    return p4b.my_pairs(M)


@functools.lru_cache(maxsize=None)
def _psi_big(M, r0, t0):
    """(psi_cos, psi_sin) of the first M pairs at (r0, theta0) (cached)."""
    pr = _pairs_big(M)
    m, j = pr['m'], pr['j']
    return p4b.my_psi(m, j, r0, t0), np.where(m == 0, 0.0, p4b.my_psi(m, j, r0, t0, 'sin'))


def my_series_incore(det, spec, M, cross):
    """sum over the first M pairs of (T_cos c_cos + T_sin c_sin)/B^2, this
    file's factors: in-core T (psi x jinc), external channel c = pi b^2
    psi(c) jinc(j b/R) (Graf; its polar-rule check is test_modal_p4b's),
    a point c = psi(x0) (times psi_01(x0) for a cross-section term)."""
    pr = _pairs_big(M)
    m, j = pr['m'], pr['j']
    pc, ps = _psi_big(M, det.r_cm, det.theta_deg)
    if det.section_radius_cm is not None:
        f = my_jinc(j*det.section_radius_cm/R)
        pc, ps = pc*f, ps*f
    kind, r0, t0, a = spec
    cc, cs = _psi_big(M, r0, t0)
    if kind == 'channel':
        f = math.pi*a*a*my_jinc(j*a/R)
        cc, cs = cc*f, cs*f
    elif cross:
        g = float(p4b.my_psi01(r0))
        cc, cs = cc*g, cs*g
    return float(np.sum((pc*cc+ps*cs)/(j/R)**2))


def test_g6a6a_closed_form_vs_pair_series(record_property):
    """G6a.6 (a): the in-core Kummer factor in closed form (disk_local_factor)
    against this file's pair series at 32726 pairs, a section detector (a =
    1 cm) at the points of G6a.5 and external channel sources (1 cm) at
    (67.5, 0), (37.5, 135), (10, 300) cm/deg >= 5 cm away: e <= 1e-5 (the
    jinc^2 tail bound (R/a)^3/(4 j^4) = 1.5e-6 at the set's largest zero
    j = 511.998; the card's 1.4e-6 took j = 520); also point sources
    (external and cross section) at the same positions with a point and a
    section detector (series tail of a point pair ~ 1/(B rho): reported,
    sanity bound 1e-2; 9.3e-4 at worst on owl)."""
    worst, worst_pt = 0.0, 0.0
    for rd, td in G6A6_DETS:
        for rs, ts_ in G6A6_SRCS:
            xd, yd = _xy(rd, td)
            xs, ys = _xy(rs, ts_)
            if math.hypot(xd-xs, yd-ys) < 5.0:
                continue
            det = modal.DiskInCoreDetector('d', rd, td, 1.0, 2.0, section_radius_cm=1.0)
            spec = ('channel', rs, ts_, 1.0)
            got = modal.disk_local_factor(R, det, shape_of(spec), cross_section=False)
            ser = my_series_incore(det, spec, G6A6_M, False)
            cf = my_S_incore(det, spec, False)
            e = abs(got-ser)/abs(ser)
            worst = max(worst, e)
            assert e <= 1e-5, (rd, td, rs, ts_, e)
            assert abs(got-cf) <= 1e-12*abs(cf)
            for a in (None, 1.0):
                dp = modal.DiskInCoreDetector('d', rd, td, 1.0, 2.0, section_radius_cm=a)
                for cross in (False, True):
                    spec = ('point', rs, ts_, None)
                    got = modal.disk_local_factor(R, dp, shape_of(spec), cross_section=cross)
                    cf = my_S_incore(dp, spec, cross)
                    assert abs(got-cf) <= 1e-12*abs(cf), (rd, td, rs, ts_, a, cross)
                    ser = my_series_incore(dp, spec, G6A6_M, cross)
                    worst_pt = max(worst_pt, abs(got-ser)/abs(ser))
    record_property('e_channel', worst)
    record_property('e_point_series', worst_pt)
    assert worst_pt <= 1e-2, worst_pt


def test_incore_local_factor_series_is_the_pair_sum():
    """disk_local_factor(..., n_modes=M) of an in-core detector is this
    file's pair series at the same M (60 and 2000 pairs), within 1e-12."""
    det = modal.DiskInCoreDetector('d', 37.5, 135.0, 1.0, 2.0, section_radius_cm=1.0)
    for spec in (('channel', 67.5, 0.0, 1.0), ('point', 10.0, 300.0, None)):
        for M in (60, 2000):
            got = modal.disk_local_factor(R, det, shape_of(spec), cross_section=False,
                                          n_modes=M)
            ref = my_series_incore(det, spec, M, False)
            assert abs(got-ref) <= 1e-12*abs(ref)


def test_incore_point_detector_refuses_its_own_point():
    """A point detector and a point source at the same transverse position:
    the local term is singular and refused (ValueError) by disk_local_factor,
    the shape-kernel path and disk_kernel; a section detector accepts it."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 24)
    dp = modal.DiskInCoreDetector('dp', 20.0, 45.0, 10.0, 15.0)
    sh = modal.disk_point(20.0, 45.0)
    for cross in (False, True):
        with pytest.raises(ValueError, match='own transverse position'):
            modal.disk_local_factor(R, dp, sh, cross_section=cross)
    terms = [t_abs(1)]
    with pytest.raises(ValueError, match='own transverse position'):
        modal.disk_element_kernels(ds, [dp], terms, [modal.disk_point(5.0, 0.0), sh], 1.0,
                                   n_modes=10)
    with pytest.raises(ValueError, match='own transverse position'):
        modal.disk_element_kernel(ds, [dp], terms, sh, 1.0, n_modes=10)
    src = [modal.disk_external_source('s', sh, z0_cm=50.0)]
    with pytest.raises(ValueError, match='own transverse position'):
        modal.disk_kernel(ds, src, [dp], [1.0], n_modes=10)
    # without the Kummer term there is nothing singular
    out = modal.disk_kernel(ds, src, [dp], [1.0], n_modes=10, kummer=False)
    assert np.all(np.isfinite(out['K']))
    ds_ = modal.DiskInCoreDetector('ds', 20.0, 45.0, 10.0, 15.0, section_radius_cm=1.0)
    v = modal.disk_local_factor(R, ds_, sh, cross_section=False)
    assert math.isfinite(v) and v > 0


def test_incore_accepted_everywhere():
    """In-core detectors are accepted by disk_kernel, disk_local_kernel,
    disk_element_kernel(s), disk_axial_responses, disk_field_csd,
    disk_static_readings, disk_zone_kernels and disk_exact_kernel."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 24)
    d = [modal.DiskInCoreDetector('d', 20.0, 45.0, 40.0, 60.0)]
    sh = modal.disk_point(50.0, 0.0)
    src = [modal.disk_external_source('s', sh, z0_cm=30.0)]
    terms = [t_abs(1)]
    assert np.all(np.isfinite(modal.disk_kernel(ds, src, d, [1.0], n_modes=6)['K']))
    assert np.all(np.isfinite(modal.disk_local_kernel(ds, src, d, [1.0])))
    assert np.all(np.isfinite(modal.disk_element_kernel(ds, d, terms, sh, 1.0, n_modes=6)))
    assert np.all(np.isfinite(modal.disk_element_kernels(ds, d, terms, [sh], 1.0, n_modes=6)))
    assert modal.disk_axial_responses(ds, d, terms, 1.0, n_modes=6)['e'].shape == (6, 1, 1, 24)
    cov = nf.local_white(ds.fundamental, 1.0)
    assert np.all(np.isfinite(modal.disk_field_csd(ds, d, terms, sh, cov, [1.0],
                                                   n_modes=6)['S_y']))
    assert modal.disk_static_readings(ds, d)[0] > 0
    z = [modal.DiskZone(40.0, 60.0, -10.0, 10.0, 0.0, 50.0)]
    assert modal.disk_zone_kernels(ds, d, terms, z, [1.0], n_modes=6)['A'].shape == (1, 1, 1, 1)
    assert np.all(np.isfinite(modal.disk_exact_kernel(ds, src, d, [1.0], n_modes=3)['K']))


# ===========================================================================
# D. the standoff detector: kernel moments, solid angle, y0, local factor
# ===========================================================================

Z60 = 50.41666666666667            # slab_1d(100, 120).cell_centers[60]
SO_H = (1e-5, 1e-4, 1e-3, 5.0, 30.0)
SO_Z = ZK6+(Z60,)


def my_delta(h):
    """Delta = arccos(R/(R + h)) as atan(sqrt(h (2R + h))/R) (no cancellation)."""
    return math.atan(math.sqrt(h*(2.0*R+h))/R)


def my_W(h, alpha, zlo, zhi):
    """W_u(alpha) (len(alpha), n): the Lambertian kernel n.(P - x)/(pi |P -
    x|^3) integrated over zeta in [zlo_u, zhi_u], A/(pi B^2) [zeta/sqrt(B^2 +
    zeta^2)], A = h - 2 (R + h) s, B^2 = h^2 + 4 R (R + h) s, s = sin^2(alpha/
    2), written as A/(pi B^2) 2 cos((t_b + t_a)/2) sin((t_b - t_a)/2), t =
    atan(zeta/B), with t_b - t_a = atan2(B (zhi - zlo), B^2 + zlo zhi) and,
    for a cell above (below) the detector, cos((t_b + t_a)/2) = sin((u_a +
    u_b)/2), u = atan(B/|zeta|) (no cancellation)."""
    al = np.atleast_1d(np.asarray(alpha, dtype=float))[:, None]
    s = np.sin(0.5*al)**2
    A = h-2.0*(R+h)*s
    B2 = h*h+4.0*R*(R+h)*s
    B = np.sqrt(B2)
    lo = np.asarray(zlo, dtype=float)[None, :]
    hi = np.asarray(zhi, dtype=float)[None, :]
    dif = np.arctan2(B*(hi-lo), B2+lo*hi)
    above, below = lo >= 0.0, hi <= 0.0
    ua = np.arctan2(B, np.abs(np.where(above, lo, hi)))
    ub = np.arctan2(B, np.abs(np.where(above, hi, lo)))
    c_side = np.sin(0.5*(ua+ub))
    c_mix = np.cos(0.5*(np.arctan2(hi, B)+np.arctan2(lo, B)))
    c = np.where(above | below, c_side, c_mix)
    return A/(math.pi*B2)*2.0*c*np.sin(0.5*dif)


def my_alpha_rule(h, *, extra=(), g=20, cap=0.03):
    """Nodes and weights on [-Delta, Delta]: breakpoints 0 and -+ (h/R) 3^i
    (i >= -3) below Delta, each (centre, scale) of extra with centre -+ scale
    3^i (i >= -3), panels wider than cap split equally, g Gauss-Legendre
    nodes per panel."""
    d = my_delta(h)
    pts = {-d, d, 0.0}
    for c0, sc in ((0.0, h/R),)+tuple(extra):
        c0 = min(max(c0, -d), d)
        pts.add(c0)
        v = sc/27.0
        while v < 2.0*d:
            for x in (c0-v, c0+v):
                if -d < x < d:
                    pts.add(x)
            v *= 3.0
    e = sorted(pts)
    xs, ws = [], []
    for a, b in zip(e[:-1], e[1:]):
        k = max(1, int(math.ceil((b-a)/cap)))
        for i in range(k):
            x, w = _gl(a+(b-a)*i/k, a+(b-a)*(i+1)/k, g)
            xs.append(x)
            ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


@functools.lru_cache(maxsize=None)
def my_moments(h, z_d, n, m_max, g=20):
    """C[m, u] = int W_u(alpha) cos(m alpha) dalpha (m <= m_max) on every cell
    u of slab_1d(H, n), this file's rule (the whole interval, no mirror), on
    the core's faces (my_core_faces)."""
    f = my_core_faces(n)-z_d
    x, w = my_alpha_rule(h, g=g)
    W = my_W(h, x, f[:-1], f[1:])
    ms = np.arange(m_max+1)
    return (np.cos(ms[:, None]*x[None, :])*w[None, :])@W


@functools.lru_cache(maxsize=None)
def so_sys(name, loop=8.0, n=120):
    return p4b.disk_sys(name, loop, n)


def test_my_moments_against_the_fixture():
    """This file's moments (20 nodes per panel) against the fixture's mpmath
    values and against 40 nodes: within 1e-14 of max_k|C_0,k| (the
    reference used below is converged)."""
    fx = _fixture()['moments']
    for v in fx:
        h, zd = float(v['h']), float(v['z_d'])
        assert zd == float(slab_1d(H, 120).cell_centers[60])
        C = my_moments(h, zd, 120, 300)
        scale = np.abs(C[0]).max()
        assert abs(C[v['m'], v['k']]-float(v['value'])) <= 1e-14*scale, v
    for h in SO_H:
        C20, C40 = my_moments(h, Z60, 120, 300), my_moments(h, Z60, 120, 300, 40)
        assert np.abs(C20-C40).max() <= 1e-14*np.abs(C40[0]).max(), h


@pytest.mark.parametrize('h', SO_H)
def test_g6a10b_moments(h, record_property):
    """G6a.10 (b): disk_standoff_moments (16 nodes per panel) against the
    module's own 32-node rule (the card's test) and against this file's
    converged moments, m <= 300, the six heights and z_d = 50.4167 cm:
    each <= 1e-13 max_k|C_0,k|; the kernel is even in alpha, so the moment
    is real; m given in any order."""
    ds = so_sys('msr_1g_flowing')
    worst = 0.0
    for zd in SO_Z:
        det = modal.DiskStandoffDetector('s', 30.0, zd, h)
        C = modal.disk_standoff_moments(ds, det, np.arange(301))
        assert C.shape == (301, 120) and C.dtype == float
        C32 = modal._so_moments(ds, h, zd, 300, nodes=32)
        mine = my_moments(h, zd, 120, 300)
        scale = np.abs(mine[0]).max()
        e = max(np.abs(C-C32).max(), np.abs(C-mine).max())/scale
        worst = max(worst, e)
        assert e <= 1e-13, (zd, e)
        sub = modal.disk_standoff_moments(ds, det, [7, 0, 300])
        assert np.array_equal(sub, C[[7, 0, 300]])
    record_property('e_max', worst)


def test_standoff_moments_refusals():
    ds = so_sys('msr_1g_flowing')
    det = modal.DiskStandoffDetector('s', 0.0, 50.0, 5.0)
    for bad in ([-1], [1.5], [], np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            modal.disk_standoff_moments(ds, det, bad)
    with pytest.raises(ValueError):
        modal.disk_standoff_moments(ds, modal.memo_array(H)[0], [0])


@pytest.mark.parametrize('h', SO_H)
def test_g6a10c_solid_angle(h, record_property):
    """G6a.10 (c): R sum_k C_0,k = Omega/pi, Omega the solid angle of the
    visible wall from P (the fixture's mpmath 1-D quadrature): <= 1e-12
    relative, the six heights and z_d = 50.4167 cm."""
    ds = so_sys('msr_1g_flowing')
    worst = 0.0
    for v in _fixture()['solid_angle']:
        if float(v['h']) != h:
            continue
        zd = float(v['z_d'])
        det = modal.DiskStandoffDetector('s', -60.0, zd, h)
        C0 = modal.disk_standoff_moments(ds, det, [0])[0]
        ref = float(v['omega'])/math.pi
        e = abs(R*C0.sum()-ref)/ref
        worst = max(worst, e)
        assert e <= 1e-12, (zd, e)
    record_property('e_max', worst)


@pytest.mark.parametrize('name', MATS)
def test_standoff_static_readings(name, record_property):
    """G6a.10 (a), y0: disk_static_readings of standoff detectors against the
    direct quadrature of the static wall current, y0 = sum_g w_g D_g amp_01
    sum_u phi0_g,u C_0,u (this file's amp and moments): <= 1e-12 relative;
    SA(8, 6, 5), SA(8, 6, 30), detectors at z = 0 and z = H, 2-G weights
    (1, 0) and (0.3, 1.2); 'own' kernels are 'absolute' over y0. The
    moments are taken on the core's faces (my_core_faces): the wall ends
    at z = H exactly, and the detector eH (z = H, h = 1e-3) would see the
    mesh's 1.4e-14 cm sliver beyond it (9.07e-12 on both media,
    REV-0dbf0d1-02)."""
    ds = so_sys(name)
    fund, med3d, _ = p4b.my_fundamental(name, 8.0, 120)
    G = ds.G
    Dg = p4a.groups_of(med3d)[1]
    phi0 = fund.phi0.reshape(G, -1)
    dets = (list(modal.standoff_array(H, 8, 6, 5.0, groups=ex_weights(G)))
            + list(modal.standoff_array(H, 8, 6, 30.0, groups=ex_weights(G), prefix='b'))
            + [modal.DiskStandoffDetector('e0', 10.0, 0.0, 5.0, groups=ex_weights(G)),
               modal.DiskStandoffDetector('eH', 10.0, H, 1e-3,
                                          groups=None if G == 1 else (0.3, 1.2))])
    y0 = modal.disk_static_readings(ds, dets)
    amp = float(my_amp(0, J01))
    worst = 0.0
    for d, v in zip(dets, y0):
        w = p4a.my_weights(d.groups, G)
        C0 = my_moments(d.standoff_cm, d.z_cm, 120, 0)[0]
        ref = amp*sum(w[g]*Dg[g]*(C0@phi0[g]) for g in range(G))
        e = abs(v-ref)/abs(ref)
        worst = max(worst, e)
        assert e <= 1e-12, (d.name, e)
        assert v > 0
    record_property('e_max', worst)
    assert dets[0].describe(ds)['y0'] == pytest.approx(float(y0[0]), rel=1e-15)
    src = [modal.disk_external_source('s', modal.disk_point(50.0, 10.0), z0_cm=70.0)]
    own = [modal.DiskStandoffDetector(d.name, d.theta_deg, d.z_cm, d.standoff_cm,
                                      groups=d.groups, normalization='own') for d in dets[:6]]
    ka = modal.disk_kernel(ds, src, dets[:6], [3.0], n_modes=30)['K'][0, :, 0]
    ko = modal.disk_kernel(ds, src, own, [3.0], n_modes=30)['K'][0, :, 0]
    assert np.abs(ko-ka/y0[:6]).max() <= 1e-13*np.abs(ka/y0[:6]).max()


# ---------------------------------------------------------------------------
# D2. the end cells (REV-0dbf0d1-02): the wall ends at the core's ends exactly
# ---------------------------------------------------------------------------

END_SHIFTS = ((0, -1e-13), (0, 1e-13), (1, -1e-13), (1, 1e-13))


def end_heights():
    """{label: z_d} of the fixture's solid_angle_end entries (doubles)."""
    return {v['label']: float(v['z_d']) for v in _fixture()['solid_angle_end']}


def shifted_mesh(end, shift, n=120):
    """slab_1d(H, n) with its first (end 0) or last (end 1) cell centre moved
    by shift (1e-13 cm, inside Mesh1D's 1e-12 check): that end face then
    lies 1e-13 cm outside the core (overlap) or inside it (gap)."""
    m = slab_1d(H, n)
    c = np.array(m.cell_centers)
    c[0 if end == 0 else -1] += shift
    return Mesh1D(c, np.array(m.cell_widths), H)


@functools.lru_cache(maxsize=None)
def shifted_sys(end, shift, n=120):
    med, pre = p4a.material('msr_1g_flowing', None)
    return modal.disk_system(R, shifted_mesh(end, shift, n), med, pre, 8.0, 1.0,
                             verified_band_rad_s=BAND, left=p4b.ZF[0], right=p4b.ZF[1],
                             name=f'shifted-{end}-{shift}-{n}')


def my_end_faces(mesh, z_d):
    """The face array of the end-cell rule (the fix's statement): the mesh's
    faces, with the end face set to the core's end, 0 or H, for a detector in
    that end cell (z_d at or beyond the cell's inner face)."""
    f = my_mesh_faces(mesh)
    if z_d <= f[1]:
        f[0] = 0.0
    if z_d >= f[-2]:
        f[-1] = H
    return f


def test_end_heights_are_the_meshs():
    """The fixture's end-cell heights are the doubles slab_1d(H, 120) holds
    (0, 1e-9, the end cells' centres and inner faces, H - 1e-9, H), and the
    mesh's last face lies outside the core (the sliver of REV-0dbf0d1-02)."""
    m, f = slab_1d(H, 120), my_faces(120)
    assert end_heights() == {'0': 0.0, '1e-9': 1e-9, 'c0': float(m.cell_centers[0]),
                             'f1': float(f[1]), 'f119': float(f[-2]),
                             'c119': float(m.cell_centers[-1]), 'H-1e-9': H-1e-9, 'H': H}
    assert f[0] == 0.0 and f[-1] > H and f[-1]-H < 2e-14
    assert np.all(my_faces(128) == np.arange(129)*(H/128))


@pytest.mark.parametrize('n', (120, 128))
def test_standoff_end_cell_solid_angle(n, record_property):
    """G6a.10 (c) in the end cells (REV-0dbf0d1-02): R sum_k C_0,k =
    Omega/pi, Omega the solid angle of the visible wall 0 <= z <= H from P
    (the fixture's solid_angle_end, mpmath on the exact doubles), at z_d =
    0, 1e-9, the centres and inner faces of slab_1d(H, 120)'s end cells, H -
    1e-9 and H; h in {1e-5, 1e-3, 5, 30}: <= 1e-12 relative, on n = 120
    (last face 100.00000000000001: the sliver above H at the kernel's peak
    was 9.05e-10 at z_d = H, h = 1e-5) and n = 128 (exact faces)."""
    ds = so_sys('msr_1g_flowing', 8.0, n)
    worst = 0.0
    for v in _fixture()['solid_angle_end']:
        h, zd = float(v['h']), float(v['z_d'])
        det = modal.DiskStandoffDetector('s', -60.0, zd, h)
        C0 = modal.disk_standoff_moments(ds, det, [0])[0]
        ref = float(v['omega'])/math.pi
        e = abs(R*C0.sum()-ref)/ref
        worst = max(worst, e)
        assert e <= 1e-12, (v['label'], h, e)
    record_property('e_max', worst)


@pytest.mark.parametrize('end,shift', END_SHIFTS)
def test_standoff_end_face_off_the_core(end, shift, record_property):
    """A mesh whose end face lies 1e-13 cm outside the core (overlap) or
    inside it (gap) (shifted_mesh): a detector in that end cell still sees
    the wall 0 <= z <= H, R sum_k C_0,k = Omega/pi within 1e-12 relative
    (fixture solid_angle_end) at z_d = 0 and 1e-9 (end 0) or H - 1e-9 and H
    (end 1), h = 1e-5 and 1e-3 (1e-13 cm at the kernel's peak at h = 1e-5:
    about 6e-9 relative)."""
    ds = shifted_sys(end, shift)
    f = my_mesh_faces(ds.mesh)
    off = f[0] if end == 0 else f[-1]-H
    assert abs(off) > 5e-14 and (off < 0) == (shift < 0)
    labels = ('0', '1e-9') if end == 0 else ('H-1e-9', 'H')
    worst = 0.0
    for v in _fixture()['solid_angle_end']:
        if v['label'] not in labels or float(v['h']) > 1e-3:
            continue
        h, zd = float(v['h']), float(v['z_d'])
        det = modal.DiskStandoffDetector('s', 40.0, zd, h)
        C0 = modal.disk_standoff_moments(ds, det, [0])[0]
        ref = float(v['omega'])/math.pi
        e = abs(R*C0.sum()-ref)/ref
        worst = max(worst, e)
        assert e <= 1e-12, (v['label'], h, e)
    record_property('e_max', worst)


def test_standoff_end_cell_local_factor(record_property):
    """The local factor of a detector in an end cell (REV-0dbf0d1-02):
    disk_standoff_local_factor against this file's graded quadrature on the
    core's faces (my_local_quad; itself within 1e-12 of 40 nodes here), the
    detector at theta_d = 22.5 deg and z_d = 0, H - 1e-9 and H, h = 1e-5 and
    1e-3, points at rho in {0.99, 0.9999} (the module's graded quadrature)
    and rho = 1 (g W_k(alpha*)), theta_x - theta_d = 0 and Delta/2, both term
    kinds (at rho = 1 the external one only: psi_01 vanishes on the wall):
    <= 1e-11 of max_k|S_k| (G6a.12 (b)'s bound; the sliver above H is
    about 1e-9 at h = 1e-5)."""
    ds = so_sys('msr_1g_flowing')
    td = 22.5
    worst = 0.0
    for zd in (0.0, H-1e-9, H):
        for h in (1e-5, 1e-3):
            det = modal.DiskStandoffDetector('s', td, zd, h)
            for off in (0.0, 0.5*math.degrees(my_delta(h))):
                for rho in (0.99, 0.9999, 1.0):
                    r = rho*R
                    sh = modal.disk_point(r, td+off)
                    ref1 = my_local_quad(h, zd, td, r, td+off, 1.0)
                    scale = np.abs(ref1).max()
                    if rho < 1.0:
                        ref40 = my_local_quad(h, zd, td, r, td+off, 1.0, nodes=40)
                        assert np.abs(ref1-ref40).max() <= 1e-12*scale, (zd, h, off, rho)
                    for cross in ((False, True) if rho < 1.0 else (False,)):
                        g = float(p4b.my_psi01(r)) if cross else 1.0
                        got = modal.disk_standoff_local_factor(ds, det, sh, cross_section=cross)
                        e = np.abs(got-g*ref1).max()/(abs(g)*scale)
                        worst = max(worst, e)
                        assert e <= 1e-11, (zd, h, off, rho, cross, e)
    record_property('e_max', worst)


def test_standoff_faces_end_cells_only(monkeypatch):
    """The end-cell rule, bitwise (REV-0dbf0d1-02): the zeta arrays of
    modal._standoff_faces are those of my_end_faces minus z_d, every element
    (array_equal), on slab_1d(H, n), n in {120, 128, 48}, and the four
    shifted meshes, at z_d = 0, 1e-9, the first cell's centre, its upper
    face and the next double above it, ZK6, Z60, the double below the last
    cell's lower face, that face, the last centre, H - 1e-9 and H: a
    detector outside the end cells keeps the mesh's faces bit for bit, so
    the recorded arrays are unchanged (MR3), and one on an inner face of an
    end cell is in that cell (MR8). Then the public results, the moments
    (m <= 300) and y0 of SA(8, 6, 5), SA(8, 6, 30) and end-cell detectors
    (2-G, D = 1.45, 0.85), equal bit for bit those with _standoff_faces
    replaced by my_end_faces."""
    meshes = [slab_1d(H, n) for n in (120, 128, 48)]+[shifted_mesh(*a) for a in END_SHIFTS]
    for mesh in meshes:
        f = my_mesh_faces(mesh)
        c = np.asarray(mesh.cell_centers)
        zs = ((0.0, 1e-9, c[0], f[1], np.nextafter(f[1], H))+ZK6
              + (Z60, np.nextafter(f[-2], 0.0), f[-2], c[-1], H-1e-9, H))
        for z in map(float, zs):
            g = my_end_faces(mesh, z)
            assert np.array_equal(g[1:-1], f[1:-1])
            if f[1] < z < f[-2]:
                assert np.array_equal(g, f)
            lo, hi = modal._standoff_faces(mesh, z)
            assert np.array_equal(lo, g[:-1]-z) and np.array_equal(hi, g[1:]-z), (mesh.n_cells, z)
    ds = so_sys('msr_2g_flowing')
    G = ds.G
    f1, f119 = float(my_faces(120)[1]), float(my_faces(120)[-2])
    dets = (list(modal.standoff_array(H, 8, 6, 5.0, groups=ex_weights(G)))
            + list(modal.standoff_array(H, 8, 6, 30.0, groups=ex_weights(G), prefix='b'))
            + [modal.DiskStandoffDetector(f'e{i}', 10.0, z, h, groups=(0.3, 1.2))
               for i, (z, h) in enumerate(((0.0, 5.0), (H, 1e-3), (H, 1e-5), (H-1e-9, 1e-5),
                                           (f119, 1e-5), (f119, 30.0), (f1, 30.0)))])
    m = np.arange(301)
    got = [modal.disk_standoff_moments(ds, d, m) for d in dets]
    y0 = modal.disk_static_readings(ds, dets)

    def spec(mesh, z_d):
        g = my_end_faces(mesh, z_d)-z_d
        return g[:-1], g[1:]

    monkeypatch.setattr(modal, '_standoff_faces', spec)
    for d, C in zip(dets, got):
        assert np.array_equal(modal.disk_standoff_moments(ds, d, m), C), d.name
    assert np.array_equal(modal.disk_static_readings(ds, dets), y0)


def test_standoff_refusals():
    """z outside [0, H] is refused when used (MS12); disk_exact_kernel,
    disk_local_factor and disk_axial_rows refuse standoff detectors (MT11);
    a nonpositive standoff, a negative z or an unknown normalization are
    refused at construction."""
    ds = so_sys('msr_1g_flowing', 8.0, 24)
    sh = modal.disk_point(30.0, 0.0)
    src = [modal.disk_external_source('s', sh, z0_cm=50.0)]
    terms = [t_abs(1)]
    out = modal.DiskStandoffDetector('o', 0.0, H+1e-9, 5.0)
    for call in (lambda d: modal.disk_static_readings(ds, [d]),
                 lambda d: modal.disk_standoff_moments(ds, d, [0]),
                 lambda d: modal.disk_kernel(ds, src, [d], [1.0], n_modes=4),
                 lambda d: modal.disk_element_kernels(ds, [d], terms, [sh], 1.0, n_modes=4),
                 lambda d: modal.disk_standoff_local_factor(ds, d, sh, cross_section=False)):
        with pytest.raises(ValueError, match='outside'):
            call(out)
    for z in (0.0, H):
        ok = modal.DiskStandoffDetector('k', 0.0, z, 5.0)
        assert modal.disk_static_readings(ds, [ok])[0] > 0
    so = modal.DiskStandoffDetector('s', 0.0, 50.0, 5.0)
    with pytest.raises(ValueError, match='exact'):
        modal.disk_exact_kernel(ds, src, [so], [1.0], n_modes=3)
    with pytest.raises(ValueError, match='exact'):
        modal.disk_exact_kernel(ds, src, [modal.memo_array(H)[0], so], [1.0], n_modes=3)
    with pytest.raises(ValueError, match='standoff'):
        modal.disk_local_factor(R, so, sh, cross_section=False)
    with pytest.raises(ValueError, match='standoff'):
        modal.disk_axial_rows(ds, [so])
    for kw in (dict(standoff_cm=0.0), dict(standoff_cm=-1.0), dict(z_cm=-1e-9),
               dict(normalization='x'), dict(name='')):
        base = dict(name='s', theta_deg=0.0, z_cm=50.0, standoff_cm=5.0)
        base.update(kw)
        with pytest.raises(ValueError):
            modal.DiskStandoffDetector(**base)


G6A12_M = (0, 1, 2, 5, 13, 21)
G6A12_RHO = (0.1, 0.5, 0.9)


def test_g6a12a_poisson_identity_per_order(record_property):
    """G6a.12 (a): the mean of the partial sums S_N, N = 10001..20000, of
    sum_n amp_mn N_mn J_m(j_mn rho)/(j_mn/R)^2 (modal.bessel_zeros,
    modal.disk_norm; amp = -N j J_m'(j), jvp) against 1/(2 pi) (m = 0),
    rho^m/pi: <= 1e-6/(2 pi), m in {0, 1, 2, 5, 13, 21}, rho in {0.1, 0.5,
    0.9}."""
    worst = 0.0
    for m in G6A12_M:
        j = modal.bessel_zeros(m, 20000)
        N = modal.disk_norm(m, j, R)
        amp = -N*j*jvp(m, j)
        for rho in G6A12_RHO:
            S = np.cumsum(amp*N*jv(m, j*rho)/(j/R)**2)
            mean = S[10000:20000].mean()
            ref = 1.0/(2.0*math.pi) if m == 0 else rho**m/math.pi
            e = abs(mean-ref)
            worst = max(worst, e)
            assert e <= 1e-6/(2.0*math.pi), (m, rho, e)
    record_property('e_max', worst)


def my_local_series(h, z_d, theta_d, r, t, g, n=120, m_max=600):
    """S_k by the m-series sum_m eps'_m rho^m cos(m (theta_d - theta_x)) C_m,k
    (eps'_0 = 1/(2 pi), else 1/pi) with this file's moments (rho <= 0.92:
    rho^600 < 1e-21)."""
    C = my_moments(h, z_d, n, m_max)
    rho = r/R
    assert rho <= 0.92
    ms = np.arange(m_max+1)
    eps = np.where(ms == 0, 0.5, 1.0)/math.pi
    return g*((eps*rho**ms*np.cos(ms*math.radians(theta_d-t)))@C)


def my_local_quad(h, z_d, theta_d, r, t, g, n=120, nodes=20):
    """S_k = g int W_k(alpha) P(rho, theta_d + alpha - theta_x)/(2 pi) dalpha
    by this file's rule graded at 0 (scale h/R) and at alpha* (scale 1 -
    rho), panels <= 0.01 rad; rho = 1: g W_k(alpha*) (0 off the arc); the
    core's faces (my_core_faces)."""
    f = my_core_faces(n)-z_d
    om = (R-r)/R
    rho = 1.0-om
    ast = math.radians(t-theta_d)
    ast = ast-2.0*math.pi*round(ast/(2.0*math.pi))
    d = my_delta(h)
    if om == 0.0:
        if abs(ast) >= d:
            return np.zeros(n)
        return g*my_W(h, [ast], f[:-1], f[1:])[0]
    x, w = my_alpha_rule(h, extra=((ast, om),), g=nodes, cap=0.01)
    P = om*(2.0-om)/(om*om+4.0*rho*np.sin(0.5*(x-ast))**2)
    return g*((w*P/(2.0*math.pi))@my_W(h, x, f[:-1], f[1:]))


def test_my_local_quadrature_against_the_fixture():
    """This file's local-factor quadrature against the fixture's mpmath
    values (rho in {0.99, 0.9999}, h in {1e-3, 5}) and against 40 nodes:
    within 1e-12 of max_k|S_k| (1.6e-13 at worst on owl; G6a.12 (b) asks
    1e-11)."""
    for v in _fixture()['poisson_local']:
        h, zd = float(v['h']), float(v['z_d'])
        td, rx, tx = float(v['theta_d']), float(v['r_x']), float(v['theta_x'])
        S = my_local_quad(h, zd, td, rx, tx, 1.0)
        S40 = my_local_quad(h, zd, td, rx, tx, 1.0, nodes=40)
        scale = np.abs(S).max()
        assert abs(S[v['k']]-float(v['value'])) <= 1e-12*scale, v
        assert np.abs(S-S40).max() <= 1e-12*scale


def g6a12_angles(h):
    dd = math.degrees(my_delta(h))
    return (0.0, 10.0, dd-0.5, dd+0.5, 90.0, 180.0)


G6A12_H = (1e-3, 5.0, 30.0)
G6A12_Z = SO_Z[:6] if FULL else (ZK6[0], ZK6[3])
G6A12_SER = (0.0, 0.1, 0.5, 0.9)
G6A12_QUAD = (0.99, 0.999, 0.9999, 1.0)


@pytest.mark.parametrize('h', G6A12_H)
def test_g6a12b_local_factor(h, record_property):
    """G6a.12 (b): disk_standoff_local_factor against this file's m-series
    (rho in {0, 0.1, 0.5, 0.9}: <= 1e-12 max_k|S_k|) and its graded
    quadrature (rho in {0.99, 0.999, 0.9999, 1}: <= 1e-11), theta_x -
    theta_d in {0, 10, Delta -+ 0.5, 90, 180} deg, both term kinds (g =
    psi_01(r_x) or 1), the detector at theta_d = 22.5 deg; heights z_1 and
    z_4 (opt-in: all six); the channel (67.5, 0, 1 cm) by this file's 32 x
    96 polar rule of the m-series (<= 1e-12)."""
    ds = so_sys('msr_1g_flowing')
    td = 22.5
    w_ser, w_quad = 0.0, 0.0
    for zd in G6A12_Z:
        det = modal.DiskStandoffDetector('s', td, zd, h)
        for off in g6a12_angles(h):
            for rho in G6A12_SER+G6A12_QUAD:
                r = rho*R
                sh = modal.disk_point(r, td+off)
                for cross in (False, True):
                    g = float(p4b.my_psi01(r)) if cross else 1.0
                    got = modal.disk_standoff_local_factor(ds, det, sh, cross_section=cross)
                    if rho <= 0.9:
                        ref = my_local_series(h, zd, td, r, td+off, g)
                    else:
                        ref = my_local_quad(h, zd, td, r, td+off, g)
                    scale = np.abs(ref).max()
                    if scale == 0.0:
                        assert np.all(got == 0.0), (zd, off, rho, cross)
                        continue
                    e = np.abs(got-ref).max()/scale
                    if rho <= 0.9:
                        w_ser = max(w_ser, e)
                        assert e <= 1e-12, (zd, off, rho, cross, e)
                    else:
                        w_quad = max(w_quad, e)
                        assert e <= 1e-11, (zd, off, rho, cross, e)
    record_property('e_series', w_ser)
    record_property('e_quadrature', w_quad)
    # the channel (67.5, 0, 1 cm), both kinds
    zd = G6A12_Z[0]
    for td_ in (0.0, 22.5, 180.0):
        det = modal.DiskStandoffDetector('s', td_, zd, h)
        r, t, w = p4b.my_rule(67.5, 0.0, 1.0)
        for cross in (False, True):
            got = modal.disk_standoff_local_factor(ds, det, modal.disk_channel(67.5, 0.0, 1.0),
                                                   cross_section=cross)
            g = w*(p4b.my_psi01(r) if cross else 1.0)
            ref = sum(gi*my_local_series(h, zd, td_, ri, ti, 1.0)
                      for gi, ri, ti in zip(g, r, t))
            assert np.abs(got-ref).max() <= 1e-12*np.abs(ref).max(), (td_, cross)


def test_standoff_local_factor_series_is_the_pair_sum():
    """disk_standoff_local_factor(..., n_modes=M): this file's pair series
    sum_p (T_cos c_cos + T_sin c_sin) C_(m_p),k/B_p^2 (amp from jvp, this
    file's moments) at M = 200, within 1e-12 of max_k|S_k| (the closed
    form itself is checked in test_g6a12b_local_factor; the point series
    converges like 1/M with oscillation)."""
    ds = so_sys('msr_1g_flowing')
    det = modal.DiskStandoffDetector('s', 22.5, ZK6[2], 5.0)
    for spec in (('point', 37.5, 10.0, None), ('channel', 67.5, 0.0, 1.0)):
        sh = shape_of(spec)
        for cross in (False, True):
            got = modal.disk_standoff_local_factor(ds, det, sh, cross_section=cross,
                                                   n_modes=200)
            pr = p4b.my_pairs(200)
            tc, ts = my_T_standoff(det, pr['m'], pr['j'])
            cc, cs = p4b.my_c_pairs(spec, 200, cross)
            C = my_moments(5.0, ZK6[2], 120, int(pr['m'].max()))
            ref = ((tc*cc+ts*cs)/(pr['j']/R)**2)@C[pr['m']]
            assert np.abs(got-ref).max() <= 1e-12*np.abs(ref).max(), (spec, cross)


# ===========================================================================
# E. many-shape element kernels: G6a.1 and this file's reference
# ===========================================================================

def spec_of(shape):
    return p4b.shape_spec(shape)


def my_factor(d, y0, w):
    return complex(p4a.my_factor(d, y0, w))


@functools.lru_cache(maxsize=None)
def _systems(name, loop, n, M):
    """test_modal_p4b's fundamental and pair systems (built there, not by
    modal) for the first M pairs."""
    fund, med3d, _ = p4b.my_fundamental(name, loop, n)
    pr = p4b.my_pairs(M)
    sy = [fund if (m, nn) == (0, 1) else p4b.my_pair_system(fund, med3d, j)
          for m, nn, j in zip(pr['m'], pr['n'], pr['j'])]
    return fund, med3d, sy


def my_elements(name, loop, n, dets, terms, specs, w, M, kummer):
    """K_T (S, D, n): per pair, transposed solves y = A^{-T} r of this file's
    rows (patch and in-core) on each pair's FV block, e_t[d, k] = sum over
    the cell's components of y b_t, times F = T_cos c_cos + T_sin c_sin, the
    Kummer local reading L_t = sum_g r_g b_t,g/D_g subtracted per pair
    (/B^2) and added with this file's S; normalization and electronics."""
    fund, med3d, sy = _systems(name, loop, n, M)
    G, C = fund.G, fund.C
    Dg = p4a.groups_of(med3d)[1]
    pr = p4b.my_pairs(M)
    rows = np.array([my_row_any(fund, med3d, d) for d in dets])
    y0 = np.array([my_y0_any(fund, med3d, d) for d in dets])
    N = (G+C)*n
    Rp = np.zeros((N, len(dets)))
    Rp[:G*n] = rows.T
    Bt = [p4a.my_forcing(fund, med3d, t, None, w) for t in terms]
    cr = [is_cross(t) for t in terms]
    TT = [my_T_any(d, pr['m'], pr['j']) for d in dets]
    Tc = np.array([t[0] for t in TT]).T                                  # (M, D)
    Ts = np.array([t[1] for t in TT]).T
    cw = [[p4b.my_c_pairs(sp, M, x) for x in cr] for sp in specs]
    L = [sum(rows[:, g*n:(g+1)*n]*b[None, g*n:(g+1)*n]/Dg[g] for g in range(G)) for b in Bt]
    B2 = (pr['j']/R)**2
    K = np.zeros((len(specs), len(dets), n), dtype=complex)
    for p in range(M):
        lu = splu(nf.system_block(sy[p], w).tocsc())
        Y = lu.solve(Rp.astype(complex), trans='T')
        for t_i, b in enumerate(Bt):
            e = (Y*b[:, None]).reshape(G+C, n, len(dets)).sum(axis=0).T     # (D, n)
            if kummer:
                e = e-L[t_i]/B2[p]
            for s_i in range(len(specs)):
                cc, cs = cw[s_i][t_i]
                F = Tc[p]*cc[p]+Ts[p]*cs[p]
                K[s_i] += F[:, None]*e
    if kummer:
        for t_i in range(len(terms)):
            for s_i, sp in enumerate(specs):
                S = np.array([my_S_any(d, sp, cr[t_i]) for d in dets])
                K[s_i] += S[:, None]*L[t_i]
    fac = np.array([my_factor(d, v, w) for d, v in zip(dets, y0)])
    return K*fac[None, :, None]


def term_scale(resp, dets, terms, specs, w, kummer):
    """(S, D) the summed |terms| of the modal sum per shape and detector: max
    over cells of sum_p sum_t |F_p,s,d,t| |e_p,t,u(d),k - local_t,u(d),k/B_p^2|
    + sum_t |S_t(d, s)| |local_t,u(d),k| (F, S this file's), times |the
    detector's normalization and electronics factor| (G6a.1, owner)."""
    e, loc, inv = resp['e'], resp['local'], resp['row_index']
    M = e.shape[0]
    pr = p4b.my_pairs(M)
    B2 = (pr['j']/R)**2
    cr = [is_cross(t) for t in terms]
    TT = [my_T_any(d, pr['m'], pr['j']) for d in dets]
    Tc = np.array([t[0] for t in TT]).T
    Ts = np.array([t[1] for t in TT]).T
    out = np.zeros((len(specs), len(dets), e.shape[-1]))
    for t_i in range(len(terms)):
        E = e[:, t_i]-(loc[t_i][None]/B2[:, None, None] if kummer else 0.0)
        E = np.abs(E[:, inv])                                            # (M, D, n)
        for s_i, sp in enumerate(specs):
            cc, cs = p4b.my_c_pairs(sp, M, cr[t_i])
            F = np.abs(Tc*cc[:, None]+Ts*cs[:, None])                    # (M, D)
            out[s_i] += np.einsum('pd,pdk->dk', F, E)
            if kummer:
                S = np.array([my_S_any(d, sp, cr[t_i]) for d in dets])
                out[s_i] += np.abs(S)[:, None]*np.abs(loc[t_i][inv])
    fac = np.abs(np.array([my_factor(d, v, w) for d, v in zip(dets, resp['y0'])]))
    return out.max(axis=2)*fac[None, :]


G6A1_N, G6A1_M = 128, 252


def g6a1_omegas(c):
    """Omega_5 opt-in; default 1000 rad/s (where the unscaled metric failed,
    cancelling sums) and also 0.1 rad/s on the 1-G loop."""
    if FULL:
        return OMEGA_5
    return (0.1, 1000.0) if c == ('msr_1g_flowing', 8.0) else (1000.0,)


@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g6a1_identity(c, record_property):
    """G6a.1: disk_element_kernels (item 2) and disk_axial_responses +
    disk_shape_kernels (item 3) against disk_element_kernel shape by shape,
    S7, T_abs, Kummer, n = 128, 252 pairs, RA(8, 6) (2-G (1, 0)), IC5 (the
    axis a 1 cm section; 2-G (1, 1)) and 'own' and electronics variants:
    e <= 1e-13 under the owner's term-scale metric (per shape and detector,
    max over cells of |dK| over the summed |terms|); 1000 rad/s, also 0.1
    rad/s on the 1-G loop (opt-in: Omega_5); kummer=False at 10 rad/s.
    Measured (owl): 3.6e-15 at worst."""
    name, loop = c
    ds = p4b.disk_sys(name, loop, G6A1_N)
    G = ds.G
    dets = det1(G)
    terms = [t_abs(G)]
    shapes = s7_shapes()
    specs = [spec_of(s) for s in shapes]
    worst = 0.0
    for w, kummer in [(w, True) for w in g6a1_omegas(c)]+[(10.0, False)]:
        K2 = modal.disk_element_kernels(ds, dets, terms, shapes, w, n_modes=G6A1_M,
                                        kummer=kummer)
        resp = modal.disk_axial_responses(ds, dets, terms, w, n_modes=G6A1_M)
        K3 = modal.disk_shape_kernels(resp, shapes, kummer=kummer)
        assert K2.shape == K3.shape == (7, len(dets), G6A1_N)
        scale = term_scale(resp, dets, terms, specs, w, kummer)
        for s_i, sh in enumerate(shapes):
            K1 = modal.disk_element_kernel(ds, dets, terms, sh, w, n_modes=G6A1_M,
                                           kummer=kummer)
            for K in (K2[s_i], K3[s_i]):
                e = np.abs(K-K1).max(axis=1)/scale[s_i]
                worst = max(worst, float(e.max()))
                assert e.max() <= 1e-13, (w, kummer, S7[s_i][0], dets[int(e.argmax())].name,
                                          e.max())
    record_property('e_term_scale_max', worst)


ME_N, ME_M = 48, 60


@pytest.mark.parametrize('kummer', (True, False))
@pytest.mark.parametrize('name', MATS)
def test_element_kernels_against_mine(name, kummer, record_property):
    """disk_element_kernels against this file's transposed-solve pair sum
    (n = 48, 60 pairs, 10 rad/s, 1-G and 2-G loop; T_abs and the void terms
    (2-G: absorption, fission, removal); S7; G6a.1's detectors): within
    1e-12 per shape and detector (max over cells over that detector's
    max|K|; 2.5e-14 at worst on owl)."""
    ds = p4b.disk_sys(name, 8.0, ME_N)
    G = ds.G
    dets = det1(G)
    shapes = s7_shapes()
    specs = [spec_of(s) for s in shapes]
    worst = 0.0
    for terms in ([t_abs(G)], list(modal.void_terms(ds))):
        got = modal.disk_element_kernels(ds, dets, terms, shapes, 10.0, n_modes=ME_M,
                                         kummer=kummer)
        ref = my_elements(name, 8.0, ME_N, dets, terms, specs, 10.0, ME_M, kummer)
        e = np.abs(got-ref).max(axis=2)/np.abs(ref).max(axis=2)
        worst = max(worst, float(e.max()))
        assert e.max() <= 1e-12, (np.unravel_index(e.argmax(), e.shape), e.max())
    record_property('e_max', worst)


def test_shape_kernels_external_source_terms(record_property):
    """An external source term (2-G, groups (1, 0.5)): items 2 and 3 against
    disk_element_kernel (term-scale, 1e-13) and this file's reference
    (1e-12), S7, G6a.1's detectors, n = 48, 60 pairs, 1 rad/s."""
    name = 'msr_2g_flowing'
    ds = p4b.disk_sys(name, None, ME_N)
    dets = det1(2)
    terms = [ns.Term('source', ns.uniform(), (1.0, 0.5), ns.SOURCE_UNIT, 1.0)]
    shapes = s7_shapes()
    specs = [spec_of(s) for s in shapes]
    K2 = modal.disk_element_kernels(ds, dets, terms, shapes, 1.0, n_modes=ME_M)
    resp = modal.disk_axial_responses(ds, dets, terms, 1.0, n_modes=ME_M)
    scale = term_scale(resp, dets, terms, specs, 1.0, True)
    for s_i, sh in enumerate(shapes):
        K1 = modal.disk_element_kernel(ds, dets, terms, sh, 1.0, n_modes=ME_M)
        assert (np.abs(K2[s_i]-K1).max(axis=1)/scale[s_i]).max() <= 1e-13
    ref = my_elements(name, None, ME_N, dets, terms, specs, 1.0, ME_M, True)
    e = np.abs(K2-ref).max(axis=2)/np.abs(ref).max(axis=2)
    record_property('e_max', float(e.max()))
    assert e.max() <= 1e-12, e.max()


def test_shape_contract_chunks_and_checkpoints(monkeypatch):
    """The pair blocks are memory only: DISK_SHAPE_CHUNK = 7 or 1 gives the
    default result within 1e-14 of max|K| (MB24); checkpoints (30, 62, 125)
    of disk_shape_kernels and disk_element_kernels equal separate runs with
    n_modes = 30, 62, 125 (term-scale 1e-13; MB25), in checkpoint order."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 48)
    dets = det1(1)[::5]
    terms = [t_abs(1)]
    shapes = s7_shapes()
    resp = modal.disk_axial_responses(ds, dets, terms, 100.0, n_modes=125)
    base = modal.disk_shape_kernels(resp, shapes)
    for chunk in (7, 1):
        monkeypatch.setattr(modal, 'DISK_SHAPE_CHUNK', chunk)
        assert _e(modal.disk_shape_kernels(resp, shapes), base) <= 1e-14
    monkeypatch.undo()
    cps = modal.disk_shape_kernels(resp, shapes, checkpoints=[62, 30, 125])
    cps2 = modal.disk_element_kernels(ds, dets, terms, shapes, 100.0, n_modes=125,
                                      checkpoints=[30, 62])
    assert cps.shape == (3, 7, len(dets), 48) and cps2.shape == (2, 7, len(dets), 48)
    specs = [spec_of(s) for s in shapes]
    for i, M in enumerate((30, 62, 125)):
        one = modal.disk_element_kernels(ds, dets, terms, shapes, 100.0, n_modes=M)
        rM = modal.disk_axial_responses(ds, dets, terms, 100.0, n_modes=M)
        scale = term_scale(rM, dets, terms, specs, 100.0, True)
        assert (np.abs(cps[i]-one).max(axis=2)/scale).max() <= 1e-13, M
        if i < 2:
            assert (np.abs(cps2[i]-one).max(axis=2)/scale).max() <= 1e-13, M
    assert _e(cps[2], base) <= 1e-14


def test_shape_kernels_refusals():
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 24)
    dets = det1(1)[:3]
    resp = modal.disk_axial_responses(ds, dets, [t_abs(1)], 1.0, n_modes=10)
    for bad in ([], [modal.disk_point(75.5, 0.0)], [modal.disk_channel(74.5, 0.0, 1.0)],
                ['x']):
        with pytest.raises(ValueError):
            modal.disk_shape_kernels(resp, bad)
    with pytest.raises(ValueError):
        modal.disk_shape_kernels(dict(resp, kind='other'), [modal.disk_point(1.0)])
    for cp in ([11], [0], [5, 5], [2.0]):
        with pytest.raises(ValueError):
            modal.disk_shape_kernels(resp, [modal.disk_point(1.0)], checkpoints=cp)
        with pytest.raises(ValueError):
            modal.disk_element_kernels(ds, dets, [t_abs(1)], [modal.disk_point(1.0)], 1.0,
                                       n_modes=10, checkpoints=cp)
    with pytest.raises(ValueError):
        modal.disk_axial_responses(ds, dets, [ns.Term('absorption', ns.gaussian(50.0, 5.0),
                                                      0, ns.RELATIVE, 1.0)], 1.0, n_modes=4)


# ===========================================================================
# F. standoff kernels: G6a.10 (a) and G6a.11
# ===========================================================================

def cell_patches(n, groups):
    """One patch per axial cell (the window one cell), the given group
    weights: their axial responses e[p, t, u, k]/dz_u = sum_g w_g D_g
    phi_p,g,u for forcing in cell k (card G6a.10)."""
    f = np.minimum(my_faces(n), H)
    return [modal.DiskPatchDetector(f'c{u}', 0.0, 1.0, float(f[u]), float(f[u+1]),
                                    groups=groups) for u in range(n)]


@functools.lru_cache(maxsize=None)
def my_I(h, z_d, theta_d, n, m_max, g=20):
    """(I_cos, I_sin) (m_max + 1, n): int W_u(alpha) {cos, sin}(m (theta_d +
    alpha)) dalpha over the visible wall, this file's rule (the whole
    interval), on the core's faces (my_core_faces)."""
    f = my_core_faces(n)-z_d
    x, w = my_alpha_rule(h, g=g)
    W = my_W(h, x, f[:-1], f[1:])
    ms = np.arange(m_max+1)[:, None]
    a = ms*(math.radians(theta_d)+x[None, :])
    return (np.cos(a)*w)@W, (np.sin(a)*w)@W


@functools.lru_cache(maxsize=None)
def my_so_local(h, z_d, theta_d, spec, cross, n):
    """S_k (n,) of a standoff detector and a shape: points by this file's
    m-series (rho <= 0.92) or graded quadrature (rho > 0.92); a channel by
    the 32 x 96 polar rule of the m-series (its nodes have rho <= 0.92)."""
    kind, r0, t0, a = spec
    if kind == 'point':
        g = float(p4b.my_psi01(r0)) if cross else 1.0
        if r0/R <= 0.92:
            return my_local_series(h, z_d, theta_d, r0, t0, g, n)
        return my_local_quad(h, z_d, theta_d, r0, t0, g, n)
    r, t, w = p4b.my_rule(r0, t0, a)
    assert (r/R).max() <= 0.92
    g = w*(p4b.my_psi01(r) if cross else 1.0)
    C = my_moments(h, z_d, n, 600)
    ms = np.arange(601)
    eps = np.where(ms == 0, 0.5, 1.0)/math.pi
    coef = g[:, None]*eps[None, :]*(r/R)[:, None]**ms[None, :] \
        * np.cos(ms[None, :]*np.radians(theta_d-t)[:, None])
    return coef.sum(axis=0)@C


def my_so_y0(fund, med3d, d):
    G = fund.G
    Dg = p4a.groups_of(med3d)[1]
    w = p4a.my_weights(d.groups, G)
    C0 = my_moments(d.standoff_cm, d.z_cm, fund.n, 0)[0]
    phi0 = fund.phi0.reshape(G, -1)
    return float(my_amp(0, J01))*sum(w[g]*Dg[g]*(C0@phi0[g]) for g in range(G))


def my_so_elements(name, loop, n, dets, terms, specs, w, M, kummer, resp_cells):
    """G6a.10's reference K_T (S, D, n) of standoff detectors: the cell
    patches' responses e/dz_u times this file's amp_mn, c_mn and I_cos/sin,
    summed over pairs and cells; Kummer: minus the per-pair local readings
    (I_k beta_k/B^2) and plus this file's S_k beta_k; normalization and
    electronics with this file's y0."""
    fund, med3d, _ = _systems(name, loop, n, 1)
    G = fund.G
    pr = p4b.my_pairs(M)
    m, j = pr['m'], pr['j']
    amp = my_amp(m, j)
    B2 = (j/R)**2
    dz = np.diff(my_faces(n))
    e, inv = resp_cells['e'], resp_cells['row_index']
    E = e[:, :, inv]/dz[None, None, :, None]                            # (M, T, u, k)
    cr = [is_cross(t) for t in terms]
    K = np.zeros((len(specs), len(dets), n), dtype=complex)
    mmax = int(m.max())
    for d_i, d in enumerate(dets):
        Ic, Is = my_I(d.standoff_cm, d.z_cm, d.theta_deg, n, mmax)
        Icp, Isp = Ic[m], Is[m]                                           # (M, u)
        wts = p4a.my_weights(d.groups, G)
        for t_i, t in enumerate(terms):
            b = p4a.my_forcing(fund, med3d, t, None, w)
            beta = sum(wts[g]*b[g*n:(g+1)*n] for g in range(G))
            Ac = np.einsum('pu,puk->pk', Icp, E[:, t_i])
            As = np.einsum('pu,puk->pk', Isp, E[:, t_i])
            if kummer:
                Ac = Ac-Icp*beta[None, :]/B2[:, None]
                As = As-Isp*beta[None, :]/B2[:, None]
            for s_i, sp in enumerate(specs):
                cc, cs = p4b.my_c_pairs(sp, M, cr[t_i])
                K[s_i, d_i] += (amp*cc)@Ac+(amp*cs)@As
                if kummer:
                    K[s_i, d_i] += my_so_local(d.standoff_cm, d.z_cm, d.theta_deg, sp, cr[t_i],
                                               n)*beta
        K[:, d_i] *= my_factor(d, my_so_y0(fund, med3d, d), w)
    return K


@functools.lru_cache(maxsize=None)
def kappa_1(name, loop, n, M, w):
    """The largest 1-norm condition number of the first M pairs' FV blocks
    at omega (dense inverse; AGENTS near-pole rule)."""
    _, _, sy = _systems(name, loop, n, M)
    out = 0.0
    for s in sy:
        A = np.asarray(nf.system_block(s, w).todense())
        out = max(out, float(np.linalg.norm(A, 1)*np.linalg.norm(np.linalg.inv(A), 1)))
    return out


def so_term_scale(resp, terms, specs, w, kummer):
    """(S, D_so) summed |terms| of the standoff contraction: sum_p sum_t |F|
    |e_so - C_m beta/B^2| + |S_k beta| (this file's F and S_k), max over
    cells, times |factor|."""
    so = resp['so_index']
    dets = [resp['detector_objects'][i] for i in so]
    e, mom, beta, fam = resp['so_e'], resp['so_moments'], resp['so_beta'], resp['so_family']
    M = e.shape[0]
    pr = p4b.my_pairs(M)
    B2 = (pr['j']/R)**2
    cr = [is_cross(t) for t in terms]
    TT = [my_T_standoff(d, pr['m'], pr['j']) for d in dets]
    Tc = np.array([t[0] for t in TT]).T
    Ts = np.array([t[1] for t in TT]).T
    out = np.zeros((len(specs), len(dets), e.shape[-1]))
    for t_i in range(len(terms)):
        lam = np.transpose(mom[:, pr['m'], :], (1, 0, 2))*beta[t_i][None]
        E = np.abs(e[:, t_i]-(lam/B2[:, None, None] if kummer else 0.0))[:, fam]
        for s_i, sp in enumerate(specs):
            cc, cs = p4b.my_c_pairs(sp, M, cr[t_i])
            F = np.abs(Tc*cc[:, None]+Ts*cs[:, None])
            out[s_i] += np.einsum('pd,pdk->dk', F, E)
            if kummer:
                for d_i, d in enumerate(dets):
                    Sk = my_so_local(d.standoff_cm, d.z_cm, d.theta_deg, sp, cr[t_i],
                                     e.shape[-1])
                    out[s_i, d_i] += np.abs(Sk*beta[t_i][fam[d_i]])
    fac = np.abs(np.array([my_factor(d, v, w) for d, v in zip(dets, resp['y0'][so])]))
    return out.max(axis=2)*fac[None, :]


G6A10_N, G6A10_M = 120, 252
G6A10_SRC = ((37.5, 10.0, 50.0), (67.5, 22.5, 50.0))
# default: one omega per (medium, h); opt-in: Omega_5 everywhere
G6A10_DEFAULT = {('msr_1g_flowing', 5.0): (0.1,), ('msr_1g_flowing', 30.0): (1000.0,),
                 ('msr_2g_flowing', 5.0): (1000.0,), ('msr_2g_flowing', 30.0): (0.1,)}


def g6a10_dets(G, h):
    """SA(8, 6, h) (opt-in), by default its azimuths 0, 45 and 135 deg (every
    height: six row families), plus an 'own' and an electronics variant."""
    sa = modal.standoff_array(H, 8, 6, h, groups=ex_weights(G))
    pick = sa if FULL else [d for d in sa if d.theta_deg in (0.0, 45.0, 135.0)]
    el = dict(gain=0.5, time_constant_s=0.02, delay_s=0.001)
    return list(pick)+[
        modal.DiskStandoffDetector('so_own', 200.0, 30.0, h, groups=ex_weights(G),
                                   normalization='own'),
        modal.DiskStandoffDetector('so_el', -22.5, 77.0, h, groups=ex_weights(G),
                                   electronics=el)]


@pytest.mark.parametrize('h', (5.0, 30.0))
@pytest.mark.parametrize('c', C2L, ids=_tid)
def test_g6a10a_standoff_identity(c, h, record_property):
    """G6a.10 (a): the standoff element kernels by disk_element_kernels and by
    disk_axial_responses + disk_shape_kernels, kummer True and False,
    against the card's reference (the per-pair wall current per cell from
    disk_axial_responses on one-cell window patches, times this file's
    amp_mn, c_mn and alpha quadrature; Kummer: minus the per-pair local
    readings, plus this file's S_k): e = max_k|K - K_ref|/max_k|K_ref| per
    detector <= max(1e-9, 10 kappa_1 eps); the two entry points, one
    implementation, equal bit for bit (TASK-20261123-02 T1.2); disk_kernel with external point-in-z
    sources at (37.5, 10, 50) and (67.5, 22.5, 50) cm/deg/cm against the
    source-term element kernel's box cell (/dz) (1e-13 term-scale) and, on
    the 1-G h = 5 cm case (opt-in: every case), against its reference (the
    same bound). S7, T_abs, n = 120, 252 pairs; one omega per case by
    default (opt-in: Omega_5 and the whole SA(8, 6, h)). Measured (owl):
    reference 2.1e-12, entry points 0, disk_kernel 2.3e-15."""
    name, loop = c
    ds = so_sys(name, loop, G6A10_N)
    G = ds.G
    dets = g6a10_dets(G, h)
    terms = [t_abs(G)]
    src_t = [ns.Term('source', ns.uniform(), 0, ns.SOURCE_UNIT, 1.0)]
    shapes = s7_shapes()
    specs = [spec_of(s) for s in shapes]
    pshapes = [modal.disk_point(r, t) for r, t, _ in G6A10_SRC]
    psp = [spec_of(s) for s in pshapes]
    sources = [modal.disk_external_source(f's{i}', s, z0_cm=z)
               for i, (s, (_, _, z)) in enumerate(zip(pshapes, G6A10_SRC))]
    cells = cell_patches(G6A10_N, ex_weights(G))
    k0 = flowing.cell_index(ds.mesh, 50.0)
    dz0 = float(ds.mesh.cell_widths[k0])
    kref = FULL or (name, h) == ('msr_1g_flowing', 5.0)
    w_ref, w_ent, w_ker = 0.0, 0.0, 0.0
    for w in (OMEGA_5 if FULL else G6A10_DEFAULT[(name, h)]):
        bound = max(1e-9, 10.0*kappa_1(name, loop, G6A10_N, G6A10_M, w)*np.finfo(float).eps)
        rc = modal.disk_axial_responses(ds, cells, terms, w, n_modes=G6A10_M)
        resp = modal.disk_axial_responses(ds, dets, terms, w, n_modes=G6A10_M)
        rs = modal.disk_axial_responses(ds, dets, src_t, w, n_modes=G6A10_M)
        for kummer in (True, False):
            K3 = modal.disk_shape_kernels(resp, shapes, kummer=kummer)
            if kummer:
                # The two entry points share one implementation
                # (disk_element_kernels is disk_axial_responses, then
                # disk_shape_kernels): equal bit for bit (TASK-20261123-02
                # P1, T1.2; owner OQ-6). The independent check is w_ref below.
                K2 = modal.disk_element_kernels(ds, dets, terms, shapes, w,
                                                n_modes=G6A10_M)
                scale = so_term_scale(resp, terms, specs, w, kummer)
                ee = np.abs(K2-K3).max(axis=2)/scale
                w_ent = max(w_ent, float(ee.max()))
                assert np.array_equal(K2, K3), (w, ee.max())
            ref = my_so_elements(name, loop, G6A10_N, dets, terms, specs, w, G6A10_M, kummer,
                                 rc)
            e = np.abs(K3-ref).max(axis=2)/np.abs(ref).max(axis=2)
            w_ref = max(w_ref, float(e.max()))
            assert e.max() <= bound, (w, kummer, e.max(), bound)
            # disk_kernel: point-in-z sources = the source term's box cell / dz
            Kk = modal.disk_kernel(ds, sources, dets, [w], n_modes=G6A10_M,
                                   kummer=kummer)['K'][0]
            KT = modal.disk_shape_kernels(rs, pshapes, kummer=kummer)
            sc = so_term_scale(rs, src_t, psp, w, kummer)
            ek = np.abs(Kk-KT[:, :, k0].T/dz0)/(sc.T/dz0)
            w_ker = max(w_ker, float(ek.max()))
            assert ek.max() <= 1e-13, (w, kummer, ek.max())
            if kref:
                rcs = modal.disk_axial_responses(ds, cells, src_t, w, n_modes=G6A10_M)
                refk = my_so_elements(name, loop, G6A10_N, dets, src_t, psp, w, G6A10_M,
                                      kummer, rcs)[:, :, k0].T/dz0
                e2 = np.abs(Kk-refk)/np.abs(refk)
                assert e2.max() <= bound, (w, kummer, e2.max())
                w_ref = max(w_ref, float(e2.max()))
    record_property('e_ref_max', w_ref)
    record_property('e_entry_points_term_scale', w_ent)
    record_property('e_disk_kernel_term_scale', w_ker)


G6A11_H = (1e-3, 1e-4, 1e-5)
G6A11_TH = (0.0, 22.5)
G6A11_Z = (8.75, Z60)
G6A11_PTS = ((37.5, 10.0), (67.5, 22.5), (72.5, 22.5), (12.5, 0.0))
G6A11_OMEGA = OMEGA_5 if FULL else (0.1, 1000.0)


@pytest.mark.parametrize('c', C2L, ids=_tid)
def test_g6a11_small_standoff_limit(c, record_property):
    """G6a.11: at fixed pairs (252, n = 120) the standoff reading over twice
    the visible fraction tends to the wall-point current: e_lim(h) =
    max_k'|K_SO/(2 Omega_hat) - J_pt|/max_k'|J_pt| <= h/(1 cm), Omega_hat
    = (2/pi) arcsin(R/(R + h)), J_pt a patch 1e-4 deg wide at theta_d over
    the cell holding z_d, divided by R radians(1e-4) dz; h in {1e-3, 1e-4,
    1e-5} cm, theta_d in {0, 22.5} deg, z_d the centres of cells 10 and 60,
    the points (37.5, 10), (67.5, 22.5), (72.5, 22.5), (12.5, 0), kummer
    False and True; 0.1 and 1000 rad/s (opt-in: Omega_5). Reported:
    |K_SO/2 - J_pt|/max|J_pt| over (2/pi) sqrt(2h/R) (the curvature
    deficit; the card's probe: within 6 %)."""
    name, loop = c
    ds = so_sys(name, loop, 120)
    G = ds.G
    mesh = ds.mesh
    assert [float(mesh.cell_centers[k]) for k in (10, 60)] == list(G6A11_Z)
    dets, pairs = [], []
    for td in G6A11_TH:
        for zd in G6A11_Z:
            k = flowing.cell_index(mesh, zd)
            f = my_faces(120)
            p = modal.DiskPatchDetector(f'p{td}_{zd}', td, 1e-4, float(f[k]), float(f[k+1]),
                                        groups=ex_weights(G))
            dets.append(p)
            for h in G6A11_H:
                s = modal.DiskStandoffDetector(f's{td}_{zd}_{h}', td, zd, h,
                                               groups=ex_weights(G))
                dets.append(s)
                pairs.append((len(dets)-1, dets.index(p), h, float(mesh.cell_widths[k])))
    shapes = [modal.disk_point(r, t) for r, t in G6A11_PTS]
    worst = {h: 0.0 for h in G6A11_H}
    ratio = []
    for w in G6A11_OMEGA:
        for kummer in (False, True):
            K = modal.disk_element_kernels(ds, dets, [t_abs(G)], shapes, w, n_modes=252,
                                           kummer=kummer)
            for i_s, i_p, h, dz in pairs:
                J = K[:, i_p]/(R*math.radians(1e-4)*dz)
                om = 1.0-2.0*my_delta(h)/math.pi
                for s_i in range(len(shapes)):
                    ref = np.abs(J[s_i]).max()
                    e = np.abs(K[s_i, i_s]/(2.0*om)-J[s_i]).max()/ref
                    worst[h] = max(worst[h], float(e))
                    assert e <= h/1.0, (w, kummer, dets[i_s].name, G6A11_PTS[s_i], e)
                    e0 = np.abs(K[s_i, i_s]/2.0-J[s_i]).max()/ref
                    ratio.append(e0/((2.0/math.pi)*math.sqrt(2.0*h/R)))
    for h in G6A11_H:
        record_property(f'e_lim_{h:g}', worst[h])
    record_property('deficit_ratio_min', float(min(ratio)))
    record_property('deficit_ratio_max', float(max(ratio)))


# ===========================================================================
# G. harmonics and rotation: G6a.7 (a)-(b), G6a.13
# ===========================================================================

def rotated(spec, dth):
    kind, r0, t0, a = spec
    return (kind, r0, t0+dth, a)


def harmonic_sources(G, dth, z0=50.0):
    """S7 and S7 rotated by dth degrees as point-in-z sources of T_abs at z0."""
    out = []
    for tag, sp in S7:
        for k, s in ((tag, sp), (tag+'_rot', rotated(sp, dth))):
            out.append(modal.DiskSource(k, shape_of(s), (t_abs(G),), z0_cm=z0))
    return out


def selection_errors(res, na, nx):
    """(e_sel, e_fund): the largest |harmonic l| of any pair's contribution
    (and of its local part) with m_p != +-l (mod na), over the largest
    per-pair contribution (per omega and source; the owner's max-normalized
    metric); the l != 0 harmonics of the (0, 1) pair over its own max."""
    m = res['modes']['m']
    l = np.arange(na)
    e_sel, e_fund = 0.0, 0.0
    for key in ('K_modes', 'K_local_modes'):
        Km = res[key]                                                    # (F, M, D, S)
        Hm = modal.ring_harmonics(Km, na, nx, axis=2).reshape(Km.shape[0], Km.shape[1], na,
                                                                 nx, Km.shape[3])
        scale = np.abs(res['K_modes']).max(axis=(1, 2))                   # (F, S)
        allowed = (np.mod(m[:, None]-l[None, :], na) == 0) | \
            (np.mod(m[:, None]+l[None, :], na) == 0)                      # (M, na)
        bad = np.where(allowed[None, :, :, None, None], 0.0, np.abs(Hm))
        e_sel = max(e_sel, float((bad.max(axis=(1, 2, 3))/scale).max()))
        p01 = int(np.flatnonzero((m == 0) & (res['modes']['n'] == 1))[0])
        h01 = np.abs(Hm[:, p01])                                          # (F, na, nx, S)
        own = np.abs(Km[:, p01]).max(axis=1)                              # (F, S)
        if key == 'K_modes':
            e_fund = max(e_fund, float((h01[:, 1:].max(axis=(1, 2))/own).max()))
    return e_sel, e_fund


def rotation_error(K, na, nx):
    """K (F, D, 2 S7) with sources (s, s rotated by 360/na): max over sources
    of max|K_rot - P K|/max|K_rot|, P the cyclic shift a -> a + 1."""
    F, D, S2 = K.shape
    Kr = K.reshape(F, na, nx, S2)
    worst = 0.0
    for s in range(0, S2, 2):
        shifted = np.roll(Kr[..., s], 1, axis=1)
        ref = Kr[..., s+1]
        worst = max(worst, float(np.abs(ref-shifted).max()/np.abs(ref).max()))
    return worst


G6A7_N, G6A7_M = 128, 252
G6A7_CASES = (tuple((c, na) for c in C4 for na in (8, 16)) if FULL else
              tuple((c, 8) for c in C4)+((C4[0], 16),))
G6A7_OMEGA = OMEGA_5 if FULL else (0.1, 1000.0)


@pytest.mark.parametrize('c,na', G6A7_CASES, ids=[f'{_tid(c)}-RA{na}' for c, na in G6A7_CASES])
def test_g6a7ab_harmonics_and_rotation(c, na, record_property):
    """G6a.7 (a): with disk_kernel(..., keep_modes=True) on RA(N_az, 6), every
    pair's contribution and its local part has harmonic l <= 1e-13 of the
    largest per-pair contribution unless m = +-l (mod N_az) (max-normalized,
    owner); the l != 0 harmonics of the (0, 1) pair <= 1e-13 of its max.
    (b): S7 rotated by 360/N_az gives K cyclically permuted in a, <= 1e-12
    relative. n = 128, 252 pairs, T_abs point-in-z sources at 50 cm; RA(8,
    6) on C4 and RA(16, 6) on the 1-G loop, 0.1 and 1000 rad/s (opt-in:
    both arrays on C4, Omega_5)."""
    name, loop = c
    ds = p4b.disk_sys(name, loop, G6A7_N)
    G = ds.G
    dets = modal.ring_array(H, na, 6, groups=ex_weights(G))
    res = modal.disk_kernel(ds, harmonic_sources(G, 360.0/na), dets, G6A7_OMEGA,
                            n_modes=G6A7_M, keep_modes=True)
    e_sel, e_fund = selection_errors(res, na, 6)
    e_rot = rotation_error(res['K'], na, 6)
    record_property('e_selection', e_sel)
    record_property('e_fundamental', e_fund)
    record_property('e_rotation', e_rot)
    assert e_sel <= 1e-13 and e_fund <= 1e-13 and e_rot <= 1e-12, (e_sel, e_fund, e_rot)


G6A13_CASES = (tuple((c, na, h) for c in C4 for na in (8, 16) for h in (5.0, 30.0)) if FULL
               else ((C4[0], 8, 5.0), (C4[2], 8, 5.0), (C4[1], 16, 5.0), (C4[3], 8, 30.0)))


@pytest.mark.parametrize('c,na,h', G6A13_CASES,
                         ids=[f'{_tid(c)}-SA{na}-{h:g}' for c, na, h in G6A13_CASES])
def test_g6a13_standoff_harmonics_and_rotation(c, na, h, record_property):
    """G6a.13: G6a.7 (a) (max-normalized, <= 1e-13) and (b) (<= 1e-12) on
    SA(N_az, 6, h), C4, n = 128, 252 pairs, S7; default SA(8, 6, 5) on the
    1-G and 2-G loops, SA(16, 6, 5) on the 1-G open inlet and SA(8, 6, 30)
    on the 2-G open inlet at 0.1 and 1000 rad/s (opt-in: N_az in {8, 16} x
    h in {5, 30} on C4, Omega_5). Measured (owl): 5.4e-16 at worst."""
    name, loop = c
    ds = p4b.disk_sys(name, loop, G6A7_N)
    G = ds.G
    dets = modal.standoff_array(H, na, 6, h, groups=ex_weights(G))
    res = modal.disk_kernel(ds, harmonic_sources(G, 360.0/na), dets, G6A7_OMEGA,
                            n_modes=G6A7_M, keep_modes=True)
    e_sel, e_fund = selection_errors(res, na, 6)
    e_rot = rotation_error(res['K'], na, 6)
    record_property('e_selection', e_sel)
    record_property('e_fundamental', e_fund)
    record_property('e_rotation', e_rot)
    assert e_sel <= 1e-13 and e_fund <= 1e-13 and e_rot <= 1e-12, (e_sel, e_fund, e_rot)


# ===========================================================================
# H. zones: the default rule, refusals, G6a.2, assembly, the map CSD
# ===========================================================================

def _red(x):
    return x-360.0*round(x/360.0)


def my_zone_rule(zone, dets, g=8, cap=7.5, grade_min=1.0, foot=1.0):
    """The card's default zone rule (B.2, D3, the foot-point setting), built
    here: radial edges r_lo, then (a wall zone, r_hi = R) each edge halving
    the distance to R while it exceeds grade_min, then R; a cut at every
    in-core point strictly inside; panels wider than cap split equally.
    Azimuthal cuts strictly inside the zone at every patch arc edge,
    standoff theta_d -+ Delta, in-core theta_d and (wall zones) every
    standoff foot point theta_d and theta_d -+ foot w_d 2^i < Delta, w_d =
    h/sqrt(R (R + h)) rad. g x g Gauss-Legendre per panel, weights r dr
    dtheta (radians). Returns (r edges, theta edges, r, theta, w)."""
    lo, hi = zone.r_lo_cm, zone.r_hi_cm
    tl, width = zone.theta_lo_deg, zone.theta_hi_deg-zone.theta_lo_deg
    re = [lo]
    if hi >= R:
        e = lo
        while R-e > grade_min:
            e = R-0.5*(R-e)
            re.append(e)
        re.append(R)
    else:
        re.append(hi)
    cuts = []
    for d in dets:
        if isinstance(d, modal.DiskPatchDetector):
            c = _red(d.theta_deg)
            cand = [c-0.5*d.width_deg, c+0.5*d.width_deg]
        elif isinstance(d, modal.DiskStandoffDetector):
            c, dl = _red(d.theta_deg), math.degrees(my_delta(d.standoff_cm))
            cand = [c-dl, c+dl]
            if foot is not None and hi >= R:
                cand.append(c)
                v = foot*math.degrees(d.standoff_cm/math.sqrt(R*(R+d.standoff_cm)))
                while v < dl:
                    cand += [c-v, c+v]
                    v *= 2.0
        else:
            rel = (d.theta_deg-tl) % 360.0
            if not (d.r_cm > 0 and lo < d.r_cm < hi and rel <= width):
                continue
            re.append(d.r_cm)
            cand = [d.theta_deg]
        for c in cand:
            rel = (c-tl) % 360.0
            if 1e-9 < rel < width-1e-9:
                cuts.append(tl+rel)
    re = sorted(set(re))
    rr = [re[0]]
    for a, b in zip(re[:-1], re[1:]):
        k = max(1, int(math.ceil((b-a)/cap-1e-12)))
        rr += [a+(b-a)*i/k for i in range(1, k)]+[b]
    uc = []
    for c in sorted(cuts):
        if not uc or c-uc[-1] > 1e-9:
            uc.append(c)
    te = [tl]+uc+[zone.theta_hi_deg]
    R_, W_ = [], []
    for a, b in zip(rr[:-1], rr[1:]):
        x, v = _gl(a, b, g)
        R_.append(x)
        W_.append(v*x)
    T_, V_ = [], []
    for a, b in zip(te[:-1], te[1:]):
        x, v = _gl(a, b, g)
        T_.append(x)
        V_.append(v*math.pi/180.0)
    r, wr, t, wt = (np.concatenate(v) for v in (R_, W_, T_, V_))
    Rg, Tg = np.meshgrid(r, t, indexing='ij')
    return np.array(rr), np.array(te), Rg.ravel(), Tg.ravel(), (wr[:, None]*wt[None, :]).ravel()


GZ_RINGS = ((0.0, 37.5), (37.5, 60.0), (60.0, 75.0))
GZ_THIRDS = ((0.0, 100.0/3.0), (100.0/3.0, 200.0/3.0), (200.0/3.0, 100.0))


def g_z(n=120):
    """G_Z (Z = 72): rings x 8 sectors centred on the memo azimuths x axial
    thirds (edges on cell faces of n = 120 cells)."""
    f = my_faces(n)
    out = []
    for r0, r1 in GZ_RINGS:
        for a in range(8):
            for z0, z1 in GZ_THIRDS:
                k0, k1 = int(round(z0/H*n)), int(round(z1/H*n))
                out.append(modal.DiskZone(r0, r1, 45.0*a-22.5, 45.0*a+22.5, float(f[k0]),
                                          float(min(f[k1], H))))
    return out


def test_zone_rule_record():
    """The default rule's record (panels, nodes, weights) of G_Z's zones and of
    odd zones, for RA(8, 6), SA(8, 6, 5), SA(8, 6, 30), IC5 and a mixed set,
    against this file's rule (edges within 1e-12, nodes and weights within
    1e-13 relative); the weights sum to the zone area within 1e-13 (MA1,
    MB13); 8 nodes per panel and direction (D3)."""
    ds = so_sys('msr_1g_flowing')
    zones = g_z()[::5]+[modal.DiskZone(50.0, 75.0, 330.0, 400.0, 0.0, 50.0),
                        modal.DiskZone(70.0, 75.0, -170.0, -100.0, 50.0, 100.0),
                        modal.DiskZone(0.0, 75.0, -180.0, 180.0, 25.0, 75.0),
                        modal.DiskZone(30.0, 50.0, 100.0, 170.0, 0.0, 100.0)]
    sets = [list(ring(8, 6)), list(modal.standoff_array(H, 8, 6, 5.0)),
            list(modal.standoff_array(H, 8, 6, 30.0)), incore_set(1),
            [modal.DiskPatchDetector('p', 10.0, 22.0, 0.0, 5.0),
             modal.DiskStandoffDetector('s', 350.0, 10.0, 2.0),
             modal.DiskInCoreDetector('i', 40.0, 140.0, 1.0, 2.0)]]
    for i_set, dets in enumerate(sets):
        recs = modal._zone_rules(zones, R, dets, None)
        pub = modal.disk_zone_kernels(ds, dets, [t_abs(1)], [zones[i_set]], [1.0],
                                      n_modes=6)['quadrature'][0]
        for k in ('r_cm', 'theta_deg', 'weight_cm2', 'r_edges_cm', 'theta_edges_deg'):
            assert np.array_equal(pub[k], recs[i_set][k])
        for z, rec in zip(zones, recs):
            re, te, r, t, w = my_zone_rule(z, dets)
            assert rec['rule'] == 'default' and rec['nodes_per_panel'] == 8
            assert np.allclose(rec['r_edges_cm'], re, rtol=0, atol=1e-12), (z, rec['r_edges_cm'], re)
            assert np.allclose(rec['theta_edges_deg'], te, rtol=0, atol=1e-9), \
                (z, rec['theta_edges_deg'], te)
            assert rec['n_nodes'] == r.size == 64*(re.size-1)*(te.size-1)
            assert np.allclose(rec['r_cm'], r, rtol=1e-13, atol=1e-12)
            assert np.allclose(rec['theta_deg'], t, rtol=1e-13, atol=1e-9)
            assert np.allclose(rec['weight_cm2'], w, rtol=1e-11, atol=0)
            assert abs(rec['weight_sum_cm2']-z.area_cm2) <= 1e-13*z.area_cm2
            assert abs(np.sum(rec['weight_cm2'])-z.area_cm2) <= 1e-13*z.area_cm2
            assert rec['area_cm2'] == pytest.approx(z.area_cm2, rel=1e-15)
    # a node count g for the same rule; the wall grading of the card's B.2
    zk = modal.disk_zone_kernels(ds, sets[0], [t_abs(1)], [g_z()[49]], [1.0], n_modes=6,
                                 quadrature=16)
    rec = zk['quadrature'][0]
    assert rec['nodes_per_panel'] == 16 and rec['n_nodes'] == 256*(rec['r_edges_cm'].size-1) \
        * (rec['theta_edges_deg'].size-1)
    assert np.allclose(rec['r_edges_cm'], [60.0, 67.5, 71.25, 73.125, 74.0625, 75.0])
    assert np.allclose(rec['theta_edges_deg'], [-22.5, -7.5, 7.5, 22.5])


def test_zone_rule_foot_point_setting(monkeypatch):
    """DISK_ZONE_FOOT_GRADING = 1.0 (the owner's post-results setting): a wall
    zone's azimuthal panels split at each standoff foot point and at theta_d
    -+ w_d 2^i below Delta (this file's rule); off (None) they are not; RA
    and interior zones do not change (array_equal)."""
    ds = so_sys('msr_1g_flowing')
    assert modal.DISK_ZONE_FOOT_GRADING == 1.0
    assert modal.DISK_ZONE_NODES == 8 and modal.DISK_ZONE_PANEL_MAX_CM == 7.5
    zones = [g_z()[49], g_z()[1]]                       # an outer and an inner zone
    sa = list(modal.standoff_array(H, 8, 6, 5.0))[::6]
    on = modal.disk_zone_kernels(ds, sa, [t_abs(1)], zones, [1.0], n_modes=6)['quadrature']
    ra_on = modal._zone_rules(zones, R, list(ring(8, 6)), None)
    monkeypatch.setattr(modal, 'DISK_ZONE_FOOT_GRADING', None)
    off = modal._zone_rules(zones, R, sa, None)
    ra_off = modal._zone_rules(zones, R, list(ring(8, 6)), None)
    for a, b in zip(ra_on, ra_off):
        assert np.array_equal(a['theta_edges_deg'], b['theta_edges_deg'])
        assert np.array_equal(a['weight_cm2'], b['weight_cm2'])
    te_on = my_zone_rule(zones[0], sa)[1]
    te_off = my_zone_rule(zones[0], sa, foot=None)[1]
    assert np.allclose(on[0]['theta_edges_deg'], te_on, atol=1e-9)
    assert np.allclose(off[0]['theta_edges_deg'], te_off, atol=1e-9)
    assert te_on.size > te_off.size+4 and 0.0 in list(np.round(te_on, 9))
    assert np.array_equal(on[1]['theta_edges_deg'], off[1]['theta_edges_deg'])


def test_zone_refusals():
    """DiskZone and disk_zone_kernels refuse: reversed or empty bounds, more
    than one turn, r_hi > R, z edges off the cell faces, overlapping zones
    (also across 360 degrees; touching zones accepted), quadrature nodes
    outside the zone, nonpositive weights, mismatched lengths, a wrong
    number of node sets."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 24)
    d = list(ring(8, 1))
    t = [t_abs(1)]
    for args in ((10.0, 10.0, 0.0, 10.0, 0.0, 50.0), (-1.0, 10.0, 0.0, 10.0, 0.0, 50.0),
                 (0.0, 10.0, 10.0, 10.0, 0.0, 50.0), (0.0, 10.0, 0.0, 360.5, 0.0, 50.0),
                 (0.0, 10.0, 0.0, 10.0, 50.0, 50.0), (0.0, 10.0, 0.0, 10.0, -1.0, 50.0)):
        with pytest.raises(ValueError):
            modal.DiskZone(*args)
    f = my_faces(24)
    ok = modal.DiskZone(0.0, 10.0, 0.0, 30.0, float(f[2]), float(f[10]))
    assert ok.cells(R, ds.mesh) == (2, 10)
    for bad in ([modal.DiskZone(0.0, 75.5, 0.0, 30.0, 0.0, 50.0)],
                [modal.DiskZone(0.0, 10.0, 0.0, 30.0, 0.0, float(f[3])+0.01)],
                [ok, modal.DiskZone(5.0, 20.0, 29.0, 60.0, 0.0, 100.0)],
                [modal.DiskZone(10.0, 20.0, 350.0, 370.0, 0.0, 50.0),
                 modal.DiskZone(10.0, 20.0, 5.0, 30.0, 25.0, 75.0)],
                [modal.DiskZone(10.0, 20.0, -10.0, 10.0, 0.0, 50.0),
                 modal.DiskZone(15.0, 30.0, 300.0, 355.0, 0.0, 50.0),
                 modal.DiskZone(15.0, 30.0, 349.0, 351.0, 10.0, 20.0)],
                [], ['zone']):
        with pytest.raises(ValueError):
            modal.disk_zone_kernels(ds, d, t, bad, [1.0], n_modes=4)
    touching = [modal.DiskZone(0.0, 10.0, 0.0, 30.0, 0.0, 50.0),
                modal.DiskZone(0.0, 10.0, 30.0, 60.0, 0.0, 50.0),
                modal.DiskZone(10.0, 20.0, 0.0, 30.0, 0.0, 50.0),
                modal.DiskZone(0.0, 10.0, 0.0, 30.0, 50.0, 100.0),
                modal.DiskZone(0.0, 10.0, 330.0, 360.0, 0.0, 50.0)]
    assert modal.disk_zone_kernels(ds, d, t, touching, [1.0], n_modes=4)['A'].shape[1] == 5
    z = [ok]
    for q in ([(5.0, 15.0, 1.0)], [(10.0+1e-6, 15.0, 1.0)], [(5.0, -0.5, 1.0)],
              [(5.0, 30.5, 1.0)], [(5.0, 15.0, 0.0)], [(5.0, 15.0, -1.0)],
              [([5.0, 6.0], [15.0], [1.0])], [(5.0, 15.0, 1.0), (5.0, 15.0, 1.0)],
              [dict(r_cm=5.0, theta_deg=15.0)], [(5.0, np.nan, 1.0)]):
        if q == [(5.0, 15.0, 1.0)]:
            assert modal.disk_zone_kernels(ds, d, t, z, [1.0], n_modes=4,
                                           quadrature=q)['A'].shape == (1, 1, 8, 8)
            continue
        with pytest.raises(ValueError):
            modal.disk_zone_kernels(ds, d, t, z, [1.0], n_modes=4, quadrature=q)
    # the axis lies in every sector that reaches it; edges within 1e-12
    assert modal.disk_zone_kernels(ds, d, t, z, [1.0], n_modes=4,
                                   quadrature=[(0.0, 100.0, 2.0)])['A'].shape == (1, 1, 8, 8)
    assert modal.disk_zone_kernels(ds, d, t, z, [1.0], n_modes=4,
                                   quadrature=[(10.0, 30.0, 2.0)])['A'].shape == (1, 1, 8, 8)


G6A2_N, G6A2_M = 128, 252
G6A2_OMEGA = OMEGA_5 if FULL else (0.1, 1000.0)


def g6a2_zones(n=G6A2_N):
    """One disjoint zone around each of S7's points, with different axial
    cells: (zone, node (r, theta), weight)."""
    f = my_faces(n)
    spec = (((70.0, 75.0, -10.0, 10.0), (0, 32), (72.5, 0.0)),
            ((60.0, 70.0, 15.0, 30.0), (32, 64), (67.5, 22.5)),
            ((30.0, 45.0, 5.0, 15.0), (40, 100), (37.5, 10.0)),
            ((10.0, 15.0, -5.0, 5.0), (100, 128), (12.5, 0.0)),
            ((0.0, 5.0, -180.0, 180.0), (10, 20), (0.0, 0.0)))
    out = []
    for (r0, r1, t0, t1), (k0, k1), node in spec:
        out.append((modal.DiskZone(r0, r1, t0, t1, float(f[k0]), float(min(f[k1], H))),
                    (k0, k1), node))
    return out


@pytest.mark.parametrize('c', C4, ids=_tid)
def test_g6a2_zone_identity(c, record_property):
    """G6a.2: a one-node quadrature (node (r_q, theta_q), weight w_q) gives
    A_z = w_q x disk_field_csd(point, local_white with sigma^2 = 1 on the
    zone's cells, 0 elsewhere): max|dA|/max|A| <= 1e-13; five disjoint
    zones around S7's points (different axial cells, MB11), G6a.1's
    detectors, n = 128, 252 pairs; 0.1 and 1000 rad/s (opt-in: Omega_5)."""
    name, loop = c
    ds = p4b.disk_sys(name, loop, G6A2_N)
    G = ds.G
    dets = det1(G)
    terms = [t_abs(G)]
    zs = g6a2_zones()
    wq = (0.37, 1.9, 0.05, 2.0, 0.6)
    quad = [(node[0], node[1], w) for (_, _, node), w in zip(zs, wq)]
    zk = modal.disk_zone_kernels(ds, dets, terms, [z for z, _, _ in zs], G6A2_OMEGA,
                                 n_modes=G6A2_M, quadrature=quad)
    assert [tuple(v) for v in zk['zone_cells']] == [kk for _, kk, _ in zs]
    worst = 0.0
    for i, ((z, (k0, k1), node), w) in enumerate(zip(zs, wq)):
        s2 = np.zeros(G6A2_N)
        s2[k0:k1] = 1.0
        cov = nf.local_white(ds.fundamental, s2)
        ref = w*modal.disk_field_csd(ds, dets, terms, modal.disk_point(*node), cov, G6A2_OMEGA,
                                     n_modes=G6A2_M)['S_y']
        e = _e(zk['A'][:, i], ref)
        worst = max(worst, e)
        assert e <= 1e-13, (i, e)
    record_property('e_max', worst)


def test_zone_kernels_assembly_blocks_and_checkpoints(monkeypatch):
    """disk_zone_kernels with the default rule: A_z = sum_q w_q sum_{k in
    zone} K_q[:, k] K_q[:, k]^H/dz_k assembled here from disk_shape_kernels
    of the record's nodes (within 1e-13 of max|A|); Hermitian and PSD by
    eigvalsh; DISK_NODE_BLOCK = 5 changes nothing (within 1e-14); zones
    with the same nodes but other cells share their kernels; checkpoints
    equal separate runs (1e-13)."""
    ds = p4b.disk_sys('msr_2g_flowing', 8.0, 48)
    dets = det1(2)[::4]
    terms = [t_abs(2)]
    f = my_faces(48)
    zones = [modal.DiskZone(60.0, 75.0, -22.5, 22.5, 0.0, float(f[16])),
             modal.DiskZone(60.0, 75.0, -22.5, 22.5, float(f[16]), float(f[40])),
             modal.DiskZone(0.0, 37.5, 22.5, 67.5, float(f[5]), float(f[30]))]
    w = 30.0
    zk = modal.disk_zone_kernels(ds, dets, terms, zones, [w], n_modes=40, checkpoints=[12])
    resp = modal.disk_axial_responses(ds, dets, terms, w, n_modes=40)
    dz = np.diff(f)
    for i, (z, rec) in enumerate(zip(zones, zk['quadrature'])):
        shapes = [modal.disk_point(r, t) for r, t in zip(rec['r_cm'], rec['theta_deg'])]
        K = modal.disk_shape_kernels(resp, shapes)
        k0, k1 = zk['zone_cells'][i]
        A = np.einsum('q,qdk,qek->de', rec['weight_cm2'], K[:, :, k0:k1]/dz[None, None, k0:k1],
                      K[:, :, k0:k1].conj())
        assert _e(zk['A'][0, i], A) <= 1e-13, i
        Ai = zk['A'][0, i]
        assert np.array_equal(Ai, Ai.conj().T)
        ev = np.linalg.eigvalsh(Ai)
        assert ev[0] >= -1e-12*ev[-1] and ev[-1] > 0
    assert np.array_equal(zk['quadrature'][0]['r_cm'], zk['quadrature'][1]['r_cm'])
    monkeypatch.setattr(modal, 'DISK_NODE_BLOCK', 5)
    zb = modal.disk_zone_kernels(ds, dets, terms, zones, [w], n_modes=40, checkpoints=[12])
    assert _e(zb['A'], zk['A']) <= 1e-14
    assert _e(zb['A_checkpoints'], zk['A_checkpoints']) <= 1e-14
    monkeypatch.undo()
    z12 = modal.disk_zone_kernels(ds, dets, terms, zones, [w], n_modes=12)
    assert _e(zk['A_checkpoints'][0], z12['A']) <= 1e-13
    single = modal.disk_zone_kernels(ds, dets, terms, zones[1:2], [w], n_modes=40)
    assert _e(single['A'][0, 0], zk['A'][0, 1]) <= 1e-14


def test_disk_map_csd():
    """disk_map_csd = sum_z s_z A_z + S_e (the A of disk_zone_kernels, within
    1e-14 of max|S|), checked by spectra.check_csd; s refused unless real,
    finite, >= 0 and one value per zone; S_e's shape checked."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 24)
    dets = list(ring(4, 2))+[modal.DiskStandoffDetector('s', 10.0, 40.0, 5.0)]
    terms = [t_abs(1)]
    f = my_faces(24)
    zones = [modal.DiskZone(0.0, 37.5, -45.0, 45.0, 0.0, float(f[12])),
             modal.DiskZone(37.5, 75.0, -45.0, 45.0, 0.0, float(f[12])),
             modal.DiskZone(37.5, 75.0, 45.0, 135.0, float(f[12]), float(min(f[24], H)))]
    om = [0.3, 30.0]
    zk = modal.disk_zone_kernels(ds, dets, terms, zones, om, n_modes=20)
    s = np.array([0.5, 2.0, 0.0])
    D = len(dets)
    Se = np.zeros((2, D, D), dtype=complex)
    Se[:, np.arange(D), np.arange(D)] = np.array([1e-3, 2e-3])[:, None]*np.abs(zk['y0'])
    out = modal.disk_map_csd(ds, dets, terms, zones, s, om, n_modes=20, noise_csd=Se)
    ref = np.einsum('z,fzde->fde', s, zk['A'])+Se
    assert _e(out['S_y'], ref) <= 1e-14
    assert np.array_equal(out['S_e'], Se) and out['detector_noise']
    assert _e(out['A'], zk['A']) == 0.0
    out0 = modal.disk_map_csd(ds, dets, terms, zones, s, om, n_modes=20)
    assert _e(out0['S_y'], ref-Se) <= 1e-14 and not out0['detector_noise']
    for bad in ([1.0, 2.0], [1.0, -1e-9, 0.0], [1.0, np.inf, 0.0], [1j, 0.0, 0.0],
                [True, False, True]):
        with pytest.raises(ValueError):
            modal.disk_map_csd(ds, dets, terms, zones, bad, om, n_modes=20)
    with pytest.raises(ValueError):
        modal.disk_map_csd(ds, dets, terms, zones, s, om, n_modes=20, noise_csd=Se[:1])


# ===========================================================================
# I. in-core detectors against closed forms and the exact route (G6a.5, G6a.8)
# ===========================================================================

G6A5_PTS = ((0.0, 0.0), (20.0, 45.0), (37.5, 135.0), (60.0, 270.0))
G6A5A_SRC = ((20.0, 0.0, 40.0), (60.0, 0.0, 65.0))
G6A5_N = 1024


def static_disk(case, n=G6A5_N):
    """G6a.5 (a)'s DiskSystem built directly (G4a.4's construction, no
    criticality search): G4b.2's medium (1-G: sigma_a = nu_sigma_f - D
    ((j01/R)^2 + (pi/H)^2); 1G_D1.7 the same family at D = 1.7; 2-G as
    shipped) at u = 1e-8 cm/s, open inlet, zero-flux faces, the fundamental
    axial medium sigma_a + D (j01/R)^2; phi0 a positive placeholder (no
    reading here depends on it: external sources, 'absolute')."""
    if case == '2G':
        med, pre = p4a.material('msr_2g_flowing')
    else:
        med, pre = p4b.gate_medium_1g(1.7 if case == '1G_D1.7' else None)
    med = dict(med, u=1e-8)
    G, Dg, sa, _, _ = p4a.groups_of(med)
    med1 = dict(med, sigma_a=p4a._value(sa+Dg*(J01/R)**2))
    mesh = slab_1d(H, n)
    phi0 = np.tile(np.sin(math.pi*np.asarray(mesh.cell_centers)/H), (G, 1))
    fund = ns.NoiseSystem('flowing', mesh, med1, list(pre), phi0, BAND, None, 1.0,
                          faces=('zero_flux', 'zero_flux'))
    return modal.DiskSystem(R, fund, med, 1.0), med, pre


def g6a5_detectors(G, z0, prefix='i'):
    out = []
    for q, (r, t) in enumerate(G6A5_PTS):
        for k, z in enumerate(ZK6):
            if abs(z-z0) >= 5.0:
                out.append(modal.DiskInCoreDetector(f'{prefix}{q}_z{k+1}', r, t, z-2.5, z+2.5,
                                                    groups=in_weights(G)))
    return out


G6A5A_CASES = ('1G_gate', '1G_D1.7', '2G')
G6A5A_M = 445 if FULL else 252


@pytest.mark.parametrize('case', G6A5A_CASES)
def test_g6a5a_static_limit(case, record_property):
    """G6a.5 (a): the FV route (disk_kernel, kummer=False; 252 pairs, opt-in
    445) at u = 1e-8 cm/s, n = 1024, on the directly built static system,
    against disk_static_fuel_green (transverse route, the same pairs: the
    same truncation) at the box cell's centre, integrated over each window by
    32-node Gauss-Legendre; in-core points (0, 0), (20, 45), (37.5, 135),
    (60, 270), external point sources (20, 0, 40) and (60, 0, 65), the
    windows at the six z_k with |z_k - z0| >= 5 cm, 0.1 and 10 rad/s: e <=
    2e-3 per (detector, source, omega) for 1-G (also at D = 1.7); 2-G
    reported (weights (1, 1); asserted <= 2e-2 only)."""
    ds, med, pre = static_disk(case)
    G = ds.G
    worst = 0.0
    for r0, t0, z0 in G6A5A_SRC:
        dets = g6a5_detectors(G, z0)
        src = [modal.disk_external_source('s', modal.disk_point(r0, t0), z0_cm=z0)]
        K = modal.disk_kernel(ds, src, dets, (0.1, 10.0), n_modes=G6A5A_M, kummer=False)
        z0c = float(ds.mesh.cell_centers[flowing.cell_index(ds.mesh, z0)])
        for i_w, w in enumerate((0.1, 10.0)):
            for i_d, d in enumerate(dets):
                zq, wq = _gl(d.z_lo_cm, d.z_hi_cm, 32)
                g = modal.disk_static_fuel_green(np.full(32, d.r_cm), np.full(32, d.theta_deg),
                                                 zq, r0, t0, z0c, w, radius_cm=R, height_cm=H,
                                                 medium=med, precursors=pre,
                                                 route='transverse', n_modes=G6A5A_M)
                wg = p4a.my_weights(d.groups, G)
                ref = np.sum(wq[:, None]*g[:, :, 0], axis=0)@wg/(d.z_hi_cm-d.z_lo_cm)
                e = abs(K['K'][i_w, i_d, 0]-ref)/abs(ref)
                worst = max(worst, float(e))
                assert e <= (2e-2 if case == '2G' else 2e-3), (r0, z0, w, d.name, e)
    record_property('e_max', worst)


G6A5B_M = 445 if FULL else 30
G6A5B_OMEGA = OMEGA_5 if FULL else (0.1, 100.0)
G6A5B_SRC = ((20.0, 0.0, 50.0), (60.0, 0.0, 50.0))


def test_g6a5b_flowing_fv_vs_exact(record_property):
    """G6a.5 (b): FV (kummer=False) against disk_exact_kernel with in-core
    detectors, 1-G loop, n = 1024, the same pairs in both routes, the points
    of (a) and sources at (20, 0, 50) and (60, 0, 50): e <= 2e-2 per
    (detector, source, omega) (G4b.4's bound). Default 30 pairs at 0.1 and
    100 rad/s; opt-in 445 pairs on Omega_5 (about 5 min)."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, G6A5_N)
    dets = g6a5_detectors(1, 50.0)
    src = [modal.disk_external_source(f's{i}', modal.disk_point(r, t), z0_cm=z)
           for i, (r, t, z) in enumerate(G6A5B_SRC)]
    fv = modal.disk_kernel(ds, src, dets, G6A5B_OMEGA, n_modes=G6A5B_M, kummer=False)['K']
    ex = modal.disk_exact_kernel(ds, src, dets, G6A5B_OMEGA, n_modes=G6A5B_M)['K']
    e = np.abs(fv-ex)/np.abs(ex)
    record_property('e_max', float(e.max()))
    assert e.max() <= 2e-2, e.max()


def my_exact_incore(name, loop, n, dets, sources, omegas, M, nq=40):
    """The exact route written here: per pair flowing.point_source_response
    of the pair's medium at the box cell's centre (strength c w_h per group
    h), each in-core window's mean by nq-node Gauss-Legendre split at the
    source (no D), times this file's T and c (psi at the source)."""
    fund, med3d, _ = p4b.my_fundamental(name, loop, n)
    G = fund.G
    Gm, Dg, sa, _, _ = p4a.groups_of(med3d)
    pr = p4b.my_pairs(M)
    mesh = fund.mesh
    K = np.zeros((len(omegas), len(dets), len(sources)), dtype=complex)
    for s_i, s in enumerate(sources):
        zc = float(mesh.cell_centers[flowing.cell_index(mesh, s.z0_cm)])
        t = s.terms[0]
        wh = p4a.my_weights(t.groups, G)*t.coefficient
        cc = p4b.my_psi(pr['m'], pr['j'], s.shape.r_cm, s.shape.theta_deg)
        cs = np.where(pr['m'] == 0, 0.0, p4b.my_psi(pr['m'], pr['j'], s.shape.r_cm,
                                                    s.shape.theta_deg, 'sin'))
        for d_i, d in enumerate(dets):
            pts = sorted({d.z_lo_cm, d.z_hi_cm}
                         | ({zc} if d.z_lo_cm < zc < d.z_hi_cm else set()))
            xs, ws = [], []
            for a, b in zip(pts[:-1], pts[1:]):
                x, v = _gl(a, b, nq)
                xs.append(x)
                ws.append(v)
            x, v = np.concatenate(xs), np.concatenate(ws)/(d.z_hi_cm-d.z_lo_cm)
            wd = p4a.my_weights(d.groups, G)
            tc, ts = my_T_incore(d, pr['m'], pr['j'])
            for k, w in enumerate(omegas):
                for p in range(M):
                    med = dict(fund.medium, sigma_a=p4a._value(sa+Dg*(pr['j'][p]/R)**2))
                    y = 0.0
                    for h in np.flatnonzero(wh):
                        phi = np.atleast_2d(flowing.point_source_response(
                            med, fund.precursors, H, fund.loop_time_s, fund.return_fraction,
                            x, zc, float(w), group=int(h), left='zero_flux',
                            right='zero_flux')['phi'])
                        y += wh[h]*np.sum(v*(wd@phi))
                    K[k, d_i, s_i] += (tc[p]*cc[p]+ts[p]*cs[p])*y
    return K


def test_exact_kernel_incore_against_mine(record_property):
    """disk_exact_kernel with in-core detectors (a point, a section, 2-G
    weights (1, 0.4): D != 1) and two sources at different box cells
    (z0 = 30 and 70 cm, one of them a channel) against this file's exact
    route (12 pairs, n = 64, 2-G loop, 0.3 and 30 rad/s): within 1e-12 of
    each detector's max over the sources (1.7e-15 on owl); FV
    (kummer=False, n = 512) agrees within 2e-2."""
    name, loop = 'msr_2g_flowing', 8.0
    ds = p4b.disk_sys(name, loop, 64)
    dets = [modal.DiskInCoreDetector('i1', 20.0, 45.0, 25.0, 40.0, groups=(1.0, 0.4)),
            modal.DiskInCoreDetector('i2', 37.5, 135.0, 60.0, 72.0, section_radius_cm=2.0,
                                     groups=(1.0, 0.4)),
            modal.DiskInCoreDetector('i3', 0.0, 0.0, 5.0, 95.0, groups=(0.0, 1.0))]
    src = [modal.disk_external_source('a', modal.disk_point(50.0, 30.0), z0_cm=30.0,
                                      groups=(1.0, 0.5)),
           modal.disk_external_source('b', modal.disk_point(10.0, 200.0), z0_cm=70.0)]
    om = (0.3, 30.0)
    got = modal.disk_exact_kernel(ds, src, dets, om, n_modes=12)['K']
    ref = my_exact_incore(name, loop, 64, dets, src, om, 12)
    e = (np.abs(got-ref).max(axis=2)/np.abs(ref).max(axis=2)).max()
    record_property('e_mine', float(e))
    assert e <= 1e-12, e
    ds5 = p4b.disk_sys(name, loop, 512)
    fv = modal.disk_kernel(ds5, src, dets, om, n_modes=12, kummer=False)['K']
    ex5 = modal.disk_exact_kernel(ds5, src, dets, om, n_modes=12)['K']
    e2 = (np.abs(fv-ex5)/np.abs(ex5)).max()
    record_property('e_fv', float(e2))
    assert e2 <= 2e-2, e2


G6A8_M = 1017 if FULL else 62
G6A8_OMEGA = OMEGA_5 if FULL else (0.1, 1000.0)
G6A8_SRC = ((72.5, 0.0), (67.5, 22.5), (37.5, 0.0))


def test_g6a8_wall_point_sources_fv_vs_exact(record_property):
    """G6a.8: external point-in-z sources at (72.5, 0), (67.5, 22.5), (37.5,
    0) cm/deg, z0 = 50 cm, RA(8, 6), 1-G loop, n = 1024, the same pairs in
    both routes (kummer=False in FV: the same truncation): e <= 2e-2 per
    (detector, omega) (max over the sources over that detector's max over
    the sources). Default 62 pairs at 0.1 and 1000 rad/s; opt-in 1017 pairs
    on Omega_5 (about 40 min)."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, G6A5_N)
    dets = modal.ring_array(H, 8, 6)
    src = [modal.disk_external_source(f's{i}', modal.disk_point(r, t), z0_cm=50.0)
           for i, (r, t) in enumerate(G6A8_SRC)]
    fv = modal.disk_kernel(ds, src, dets, G6A8_OMEGA, n_modes=G6A8_M, kummer=False)['K']
    ex = modal.disk_exact_kernel(ds, src, dets, G6A8_OMEGA, n_modes=G6A8_M)['K']
    e = np.abs(fv-ex).max(axis=2)/np.abs(ex).max(axis=2)
    record_property('e_max', float(e.max()))
    assert e.max() <= 2e-2, e.max()


# ===========================================================================
# J. existing detectors unchanged by the standoff detector (G6a.14, part)
# ===========================================================================

def _rel_per_det(a, b, axis):
    """max over the other axes of |a - b| per detector over that detector's
    max|b| (axis: the detector axis)."""
    a, b = np.moveaxis(a, axis, 0), np.moveaxis(b, axis, 0)
    D = a.shape[0]
    a, b = a.reshape(D, -1), b.reshape(D, -1)
    num, den = np.abs(a-b).max(axis=1), np.abs(b).max(axis=1)
    zero = den == 0.0                    # e.g. a local term off the source cell
    if np.any(num[zero] != 0.0):
        return math.inf
    return float((num[~zero]/den[~zero]).max()) if np.any(~zero) else 0.0


def test_g6a14_mixed_sets(record_property):
    """G6a.14 (mixed sets): RA(8, 6) + IC5 + a third of SA(8, 6, 5) in one call
    against the patch/in-core-only and the standoff-only calls, <= 1e-13
    (|K|-relative per detector): disk_kernel (S7 x T_abs point-in-z sources
    at 50 cm and G6a.5 (b)'s external sources), disk_element_kernel(s),
    disk_axial_responses + disk_shape_kernels, disk_field_csd (local
    white; the mixed CSD's blocks), disk_static_readings, disk_local_kernel
    and disk_zone_kernels with an explicit quadrature. n = 64, 60 pairs, 10
    rad/s. (The bitwise comparison with the pre-addendum modal.py is the
    implementer's and verifier's: that file is not tracked.)"""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 64)
    std = list(ring(8, 6))+incore_set(1)
    so = list(modal.standoff_array(H, 8, 6, 5.0, prefix='s'))[::3]
    mix = std[:20]+so+std[20:]
    i_std = list(range(20))+list(range(20+len(so), len(mix)))
    i_so = list(range(20, 20+len(so)))
    terms = [t_abs(1)]
    shapes = s7_shapes()
    srcs = [modal.DiskSource(f't{i}', sh, (t_abs(1),), z0_cm=50.0) for i, sh in enumerate(shapes)]
    srcs += [modal.disk_external_source(f'e{i}', modal.disk_point(r, t), z0_cm=z)
             for i, (r, t, z) in enumerate(G6A5B_SRC)]
    worst = 0.0

    def chk(a_mix, a_std, a_so, axis):
        nonlocal worst
        idx = [slice(None)]*a_mix.ndim
        idx[axis] = i_std
        e1 = _rel_per_det(a_mix[tuple(idx)], a_std, axis)
        idx[axis] = i_so
        e2 = _rel_per_det(a_mix[tuple(idx)], a_so, axis)
        worst = max(worst, e1, e2)
        assert e1 <= 1e-13 and e2 <= 1e-13, (e1, e2)

    for kummer in (True, False):
        k = [modal.disk_kernel(ds, srcs, d, [10.0], n_modes=60, kummer=kummer)['K']
             for d in (mix, std, so)]
        chk(*k, 1)
    k = [modal.disk_element_kernels(ds, d, terms, shapes, 10.0, n_modes=60) for d in (mix, std, so)]
    chk(*k, 1)
    k = [modal.disk_element_kernel(ds, d, terms, shapes[2], 10.0, n_modes=60)
         for d in (mix, std, so)]
    chk(*k, 0)
    k = [modal.disk_shape_kernels(modal.disk_axial_responses(ds, d, terms, 10.0, n_modes=60),
                                  shapes, kummer=False) for d in (mix, std, so)]
    chk(*k, 1)
    k = [modal.disk_static_readings(ds, d)[:, None] for d in (mix, std, so)]
    chk(*k, 0)
    k = [modal.disk_local_kernel(ds, srcs, d, [10.0]) for d in (mix, std, so)]
    chk(*k, 1)
    cov = nf.local_white(ds.fundamental, 1.0)
    S = [modal.disk_field_csd(ds, d, terms, shapes[1], cov, [10.0], n_modes=60)['S_y'][0]
         for d in (mix, std, so)]
    assert _e(S[0][np.ix_(i_std, i_std)], S[1]) <= 1e-13
    assert _e(S[0][np.ix_(i_so, i_so)], S[2]) <= 1e-13
    f = my_faces(64)
    z = [modal.DiskZone(30.0, 45.0, 0.0, 20.0, float(f[8]), float(f[40]))]
    q = [([35.0, 40.0], [5.0, 15.0], [1.5, 2.5])]
    A = [modal.disk_zone_kernels(ds, d, terms, z, [10.0], n_modes=60, quadrature=q)['A'][0, 0]
         for d in (mix, std, so)]
    assert _e(A[0][np.ix_(i_std, i_std)], A[1]) <= 1e-13
    assert _e(A[0][np.ix_(i_so, i_so)], A[2]) <= 1e-13
    record_property('e_max', worst)


def test_g6a14_default_zone_rule_is_d3(monkeypatch):
    """G6a.14: default-rule zone kernels under the new constants equal the
    explicit node count 8 with DISK_ZONE_PANEL_MAX_CM = 7.5 set by hand
    (array_equal), RA(8, 6), two G_Z zones."""
    ds = p4b.disk_sys('msr_1g_flowing', 8.0, 120)
    dets = list(ring(8, 6))
    zones = [g_z()[49], g_z()[30]]
    a = modal.disk_zone_kernels(ds, dets, [t_abs(1)], zones, [10.0], n_modes=30)
    monkeypatch.setattr(modal, 'DISK_ZONE_PANEL_MAX_CM', 7.5)
    b = modal.disk_zone_kernels(ds, dets, [t_abs(1)], zones, [10.0], n_modes=30, quadrature=8)
    assert np.array_equal(a['A'], b['A'])
    for x, y in zip(a['quadrature'], b['quadrature']):
        assert np.array_equal(x['weight_cm2'], y['weight_cm2'])


# ===========================================================================
# K. zone quadrature and pair convergence: G6a.3', G6a.4', G6a.4-L
# ===========================================================================

def ring_of(z_index):
    """G_Z's ring (0 inner, 1 middle, 2 outer) of a zone index (24 per ring)."""
    return z_index//24


def e_q(Aq, A2q):
    """(F, Z) max|A_z(Q) - A_z(2Q)|/max|A_z(2Q)| per (omega, zone)."""
    return np.abs(Aq-A2q).max(axis=(2, 3))/np.abs(A2q).max(axis=(2, 3))


def e_q_own(zq, z2q):
    """e_Q of the 'own'-normalized kernels A_z/(y0 y0^T) (E: 'own' units; the
    metric is not invariant under the detectors' scaling: on RA(8, 6), 1-G
    loop, 2037 pairs, 'absolute' gives 5.83e-4 and 'own' 4.06e-4, the
    card's record)."""
    s = 1.0/zq['y0']
    S = s[:, None]*s[None, :]
    return e_q(zq['A']*S, z2q['A']*S)


def g6a_array(kind, G):
    if kind == 'RA':
        return list(ring(8, 6, ex_weights(G)))
    h = 5.0 if kind == 'SA5' else 30.0
    return list(modal.standoff_array(H, 8, 6, h, groups=ex_weights(G)))


@pytest.mark.parametrize('kind', ('RA', 'SA5'))
def test_g6a3_quadrature_default_subset(kind, record_property):
    """A default-tier check of the D3 rule (not the gate): Q (8 nodes)
    against 2Q (16), 1-G loop, n = 120, 252 pairs, 1 and 1000 rad/s: RA(8,
    6) on five G_Z zones (inner, middle and the outer sector 0's three
    thirds); SA(8, 6, 5) on the inner and middle sector-0 zones (opt-in also
    the outer sector-0 zone, its foot-point rule, with the six detectors at
    theta = 0, the only ones whose cuts fall in that sector, so its rule is
    SA(8, 6, 5)'s): e_Q <= 1e-3 per (zone, omega) (the gate's bound; the
    gate itself, G6a.3' at 2037 pairs on all 72 zones, is opt-in);
    'absolute' and 'own' units. Measured (owl): RA 5.5e-7, SA5 3.6e-5
    (inner and middle; the outer zone 1.1e-11)."""
    ds = so_sys('msr_1g_flowing')
    dets = g6a_array(kind, 1)
    om = [1.0, 1000.0]
    zones = [g_z()[i] for i in ((1, 25, 48, 49, 50) if kind == 'RA' else (1, 25))]
    if kind == 'SA5' and FULL:
        z49 = [g_z()[49]]
        d0 = [d for d in dets if d.theta_deg == 0.0]
        assert np.array_equal(modal._zone_rules(z49, R, d0, None)[0]['weight_cm2'],
                              modal._zone_rules(z49, R, dets, None)[0]['weight_cm2'])
        a = modal.disk_zone_kernels(ds, d0, [t_abs(1)], z49, om, n_modes=252)
        b = modal.disk_zone_kernels(ds, d0, [t_abs(1)], z49, om, n_modes=252, quadrature=16)
        assert e_q(a['A'], b['A']).max() <= 1e-3 and e_q_own(a, b).max() <= 1e-3
    a = modal.disk_zone_kernels(ds, dets, [t_abs(1)], zones, om, n_modes=252)
    b = modal.disk_zone_kernels(ds, dets, [t_abs(1)], zones, om, n_modes=252,
                                quadrature=16)
    e, eo = e_q(a['A'], b['A']), e_q_own(a, b)
    record_property('e_Q_max_absolute', float(e.max()))
    record_property('e_Q_max_own', float(eo.max()))
    assert e.max() <= 1e-3 and eo.max() <= 1e-3, (e, eo)


G6A3P_CASES = tuple((k, c) for k in ('RA', 'SA5', 'SA30') for c in C2L)
# the recorded worst 'own' e_Q of the implementer's G6a.3' runs with the
# foot-point setting (DISK_ZONE_FOOT_GRADING = 1.0; modal.py 1c94f085 on
# Haswell, 3bc48c9b with the setting from the environment natively, the same
# node sets), three digits; 1-G and 2-G loop: RA 4.0603e-4 and 4.1933e-6
# (bitwise unchanged by the split), SA5 3.6524e-5 and 5.4059e-6, SA30
# 6.8383e-9 (unchanged by the split) and 6.6115e-9 (8.5224e-9 before it, the
# value of the card's third stop)
G6A3P_CARD = {('RA', 'msr_1g_flowing'): 4.06e-4, ('RA', 'msr_2g_flowing'): 4.19e-6,
              ('SA30', 'msr_1g_flowing'): 6.84e-9, ('SA30', 'msr_2g_flowing'): 6.61e-9,
              ('SA5', 'msr_1g_flowing'): 3.65e-5, ('SA5', 'msr_2g_flowing'): 5.41e-6}


@full_only
@pytest.mark.parametrize('kind,c', G6A3P_CASES, ids=[f'{k}-{_tid(c)}' for k, c in G6A3P_CASES])
def test_g6a3p_zone_quadrature(kind, c, record_property):
    """G6a.3' (opt-in): every zone of G_Z, n = 120, M = 2037, Omega_5, T_abs,
    Kummer: e_Q = max|A_z(Q) - A_z(2Q)|/max|A_z(2Q)| <= 1e-3 per (zone,
    omega) in 'own' units (E; the card does not state the units, its record
    is 'own') and in 'absolute' units, Q = D3 (8 nodes, 7.5 cm cap, the
    foot-point setting), 2Q = 16 nodes on the same panels; RA(8, 6), SA(8,
    6, 5), SA(8, 6, 30), 1-G and 2-G loop. The worst 'own' e_Q is checked
    against the recorded value of the final-file runs (G6A3P_CARD, three
    digits; within 2 %)."""
    name, loop = c
    ds = so_sys(name, loop)
    dets = g6a_array(kind, ds.G)
    zones = g_z()
    a = modal.disk_zone_kernels(ds, dets, [t_abs(ds.G)], zones, OMEGA_5, n_modes=2037)
    b = modal.disk_zone_kernels(ds, dets, [t_abs(ds.G)], zones, OMEGA_5, n_modes=2037,
                                quadrature=16)
    e, eo = e_q(a['A'], b['A']), e_q_own(a, b)
    for rg in range(3):
        record_property(f'e_Q_ring{rg}_own', float(eo[:, rg*24:(rg+1)*24].max()))
        record_property(f'e_Q_ring{rg}_absolute', float(e[:, rg*24:(rg+1)*24].max()))
    record_property('e_Q_max_own', float(eo.max()))
    record_property('e_Q_max_absolute', float(e.max()))
    assert eo.max() <= 1e-3 and e.max() <= 1e-3, (float(eo.max()), float(e.max()))
    ref = G6A3P_CARD[(kind, name)]
    assert abs(eo.max()-ref) <= 0.02*ref, (float(eo.max()), ref)


M_STEPS = (1017, 2037, 4079, 8164)


def noise_rule(A_ref100, y0, eps=1e-2):
    """E's noise rule in absolute units: S_e,d = kappa |y0_d| (= kappa/|y0_d|
    in 'own' units), kappa such that the median over the detectors of S_e,d/
    S_ref,dd(100 rad/s) is eps (S_ref = sum_z A_z at the reference map)."""
    ratio = np.abs(y0)/np.real(np.diag(A_ref100))
    kappa = eps/np.median(ratio)
    return kappa*np.abs(y0)


def g6a4_steps(zk):
    """(e (3, F, Z), M_req per zone): the whitened relative steps M_k ->
    M_(k+1) and the smallest M_k with e <= 2e-3 at it and every larger step
    for every omega (None: no such M_k)."""
    A = {M_STEPS[i]: zk['A_checkpoints'][i] for i in range(3)}
    A[M_STEPS[3]] = zk['A']
    om = list(zk['omega_rad_s'])
    top = A[M_STEPS[3]]
    Sref = top.sum(axis=1)                                              # (F, D, D)
    se = noise_rule(Sref[om.index(100.0)], zk['y0'])
    Sref = Sref+np.diag(se)[None]
    F, Z = top.shape[:2]
    e = np.empty((3, F, Z))
    for f in range(F):
        lam, V = np.linalg.eigh(0.5*(Sref[f]+Sref[f].conj().T))
        W = (V/np.sqrt(lam))@V.conj().T
        for k in range(3):
            num = W@(A[M_STEPS[k]][f]-A[M_STEPS[k+1]][f])@W
            den = W@A[M_STEPS[k+1]][f]@W
            e[k, f] = np.linalg.norm(num, axis=(1, 2))/np.linalg.norm(den, axis=(1, 2))
    ok = e.max(axis=1) <= 2e-3                                          # (3, Z)
    mreq = []
    for z in range(Z):
        m = None
        for k in range(3):
            if np.all(ok[k:, z]):
                m = M_STEPS[k]
                break
        mreq.append(m)
    return e, mreq


@functools.lru_cache(maxsize=None)
def _g6a4_zk(kind, name, loop):
    ds = so_sys(name, loop)
    dets = g6a_array(kind, ds.G)
    return modal.disk_zone_kernels(ds, dets, [t_abs(ds.G)], g_z(), OMEGA_5, n_modes=8164,
                                   checkpoints=list(M_STEPS[:3]))


G6A4P_CASES = tuple((k, c) for k in ('SA5', 'SA30') for c in C2L)


@full_only
@pytest.mark.parametrize('kind,c', G6A4P_CASES, ids=[f'{k}-{_tid(c)}' for k, c in G6A4P_CASES])
def test_g6a4p_pairs(kind, c, record_property):
    """G6a.4' (opt-in): A_z at M_k in {1017, 2037, 4079, 8164}, Q = D3, n =
    120, Omega_5; e_k,z = ||S^-1/2 (A_z(M_k) - A_z(M_(k+1))) S^-1/2||_F /
    ||S^-1/2 A_z(M_(k+1)) S^-1/2||_F, S = sum_z A_z(8164) + S_e (E's noise
    rule over the array, eps = 1e-2); M_req per zone the smallest M_k with
    e <= 2e-3 at it and at every larger step for every omega. Gate: M_req <=
    4079 for every zone; the card's record: M_req = 1017 in every zone (so
    the fit's M is 2037)."""
    name, loop = c
    e, mreq = g6a4_steps(_g6a4_zk(kind, name, loop))
    for k in range(3):
        for rg in range(3):
            record_property(f'e_step{k}_ring{rg}', float(e[k, :, rg*24:(rg+1)*24].max()))
    record_property('M_req', [m for m in mreq])
    assert all(m is not None and m <= 4079 for m in mreq), mreq
    assert all(m == 1017 for m in mreq), mreq
    assert max(2037, max(mreq)) == 2037


# fact 4 of the addendum (SA.4): RA(8, 6), 1-G loop, D3, the steps (1017 ->
# 2037, -> 4079, -> 8164) per ring (max over zones and omega) and M_req
G6A4L_CARD = {0: (9.31e-2, 2.69e-2, 8.36e-3), 1: (1.21e-2, 3.31e-3, 6.92e-4),
              2: (3.51e-3, 1.00e-3, 3.75e-4)}
G6A4L_MREQ = {0: None, 1: 4079, 2: 2037}


@full_only
@pytest.mark.parametrize('c', C2L, ids=_tid)
def test_g6a4l_patch_limit(c, record_property):
    """G6a.4-L (opt-in; stated, not a gate): RA(8, 6), D3. 1-G loop: the steps
    per ring reproduce the card's fact-4 values within 1 % (three digits)
    and the inner ring has no M_req at 8164 pairs (last step 8.36e-3 against
    2e-3), the middle ring 4079, the outer ring 2037 (per ring, the largest
    over its zones). 2-G loop: reported."""
    name, loop = c
    e, mreq = g6a4_steps(_g6a4_zk('RA', name, loop))
    for k in range(3):
        for rg in range(3):
            record_property(f'e_step{k}_ring{rg}', float(e[k, :, rg*24:(rg+1)*24].max()))
    record_property('M_req', [m for m in mreq])
    if name != 'msr_1g_flowing':
        return
    order = [None, 1017, 2037, 4079]
    for rg in range(3):
        for k in range(3):
            got = float(e[k, :, rg*24:(rg+1)*24].max())
            ref = G6A4L_CARD[rg][k]
            assert abs(got-ref) <= 0.01*ref, (rg, k, got, ref)
        ms = [mreq[z] for z in range(rg*24, (rg+1)*24)]
        worst = None if None in ms else max(ms)
        assert worst == G6A4L_MREQ[rg], (rg, ms)
        assert worst in order


@full_only
def test_fixture_regenerates(tmp_path):
    """Opt-in (about 80 s with 8 processes): the generator, run by a python
    with mpmath (python3 on PATH; skipped without one), reproduces the
    stored fixture exactly (every input and every 30-digit value)."""
    import subprocess
    exe, env = p4a._mpmath_python()
    if exe is None:
        pytest.skip('no python with mpmath found')
    out = tmp_path/'ref.json'
    gen = FIXTURE.parent/'make_modal_p6a_references.py'
    subprocess.run([exe, '-I', str(gen), str(out), '8'], check=True, env=env)
    assert json.loads(out.read_text()) == _fixture()


# ===========================================================================
# L. further construction checks (this file's mutants)
# ===========================================================================

def test_incore_section_overlapping_a_channel(record_property):
    """A section detector (a = 1 cm) and an external channel (b = 1 cm) that
    overlap or touch, centre distances 0, 0.7, 1.5, 1.99 and 2.5 cm: the
    module's factor (the section rule over the channel of the detector's
    closed-form mean) against this file's 128 x 384 polar rule of my_gbar
    (converged to 1e-10; the integrand is only C^1 at |x' - c_d| = a): within
    1e-5 relative (4.0e-7 at worst on owl, 1.5 cm); disjoint (2.5 cm) and
    concentric within 1e-13."""
    det = modal.DiskInCoreDetector('d', 37.5, 135.0, 1.0, 2.0, section_radius_cm=1.0)
    cx, cy = _xy(37.5, 135.0)
    worst = 0.0
    for sep in (0.0, 0.7, 1.5, 1.99, 2.5):
        x, y = cx+sep*math.cos(0.3), cy+sep*math.sin(0.3)
        r0, t0 = math.hypot(x, y), math.degrees(math.atan2(y, x))
        got = modal.disk_local_factor(R, det, modal.disk_channel(r0, t0, 1.0),
                                      cross_section=False)
        r, tt, w = p4b.my_rule(r0, t0, 1.0, 128, 384)
        ref = float(np.sum(w*my_gbar(det, r*np.cos(np.radians(tt)), r*np.sin(np.radians(tt)))))
        e = abs(got-ref)/abs(ref)
        worst = max(worst, e)
        assert e <= (1e-13 if sep in (0.0, 2.5) else 1e-5), (sep, e)
    record_property('e_max', worst)


def test_standoff_families_share_height_not_weights():
    """Standoff detectors with one standoff and height but other group
    weights (2-G: (1, 0), (0, 1), (1, 1), (2, 3)) are separate row families:
    the readings are linear in the weights (K(1, 1) = K(1, 0) + K(0, 1),
    K(2, 3) = 2 K(1, 0) + 3 K(0, 1)) and each equals its single-detector
    call, within 1e-13 of max|K| (element kernels, disk_kernel, y0)."""
    ds = p4b.disk_sys('msr_2g_flowing', 8.0, 48)
    ws = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 3.0))
    dets = [modal.DiskStandoffDetector(f's{i}', 30.0, 40.0, 5.0, groups=w)
            for i, w in enumerate(ws)]
    terms = [t_abs(2)]
    shapes = [modal.disk_point(50.0, 20.0), modal.disk_point(70.0, 35.0)]
    src = [modal.disk_external_source('e', shapes[0], z0_cm=60.0, groups=(1.0, 0.0))]
    K = modal.disk_element_kernels(ds, dets, terms, shapes, 3.0, n_modes=40)
    Kk = modal.disk_kernel(ds, src, dets, [3.0], n_modes=40)['K'][0]
    y0 = modal.disk_static_readings(ds, dets)
    for X, ax in ((K, 1), (Kk, 0), (y0, 0)):
        X = np.moveaxis(np.asarray(X), ax, 0)
        assert _e(X[2], X[0]+X[1]) <= 1e-13
        assert _e(X[3], 2.0*X[0]+3.0*X[1]) <= 1e-13
    for i, d in enumerate(dets):
        assert _e(K[:, i], modal.disk_element_kernels(ds, [d], terms, shapes, 3.0,
                                                      n_modes=40)[:, 0]) <= 1e-13
        assert _e(Kk[i], modal.disk_kernel(ds, src, [d], [3.0], n_modes=40)['K'][0, 0]) <= 1e-13
