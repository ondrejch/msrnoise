"""Separable 2-D noise responses on an x-z rectangle by transverse modes.

Geometry. A rectangle [0, W] x [0, H]: x transverse, z axial (the salt
flows along +z at the plug speed u of the medium). Zero flux on x = 0 and
x = W in every group; the axial faces (z = 0, H) and the loop are those of
the 1-D flowing system (``left``/``right``: 'zero_flux' by default, or
'reflecting'; ``loop_time_s`` None = open inlet, else a channel-preserving
loop: each streamline x returns to itself after the loop time, with the
return fraction). The medium is uniform.

Transverse modes (orthonormal on [0, W]):

    psi_p(x) = sqrt(2/W) sin(p pi x/W),   -psi_p'' = B_p^2 psi_p,
    B_p^2 = (p pi/W)^2,   p = 1, 2, ...

Since the transverse Laplacian acts on the flux only and the precursors move
along z, every field separates, delta phi_g(x, z) = sum_p psi_p(x) delta
phi_g,p(z), and delta phi_p solves the 1-D flowing noise problem of the
medium with sigma_a,g + D_g B_p^2 (and the same loop) driven by the
projected forcing b_p(z) = int psi_p b dx. Critical state: phi0(x, z) =
psi_1(x) phi0_z(z), phi0_z the critical state of the 1-D problem with
sigma_a + D B_1^2, critical by scaling nu_sigma_f with one common factor s
(``flowing.critical_nu_sigma_f``: sigma_a held, the literature's rule; the
2-D medium carries the scaled nu_sigma_f). phi0_z has unit production per
unit transverse area of the 1-D problem, so the 2-D production per unit
length in y is int psi_1 dx = 2 sqrt(2W)/pi. Only the fundamental (p = 1)
carries the critical 1/omega pole; p >= 2 are subcritical source problems.

Per mode the axial problem is solved by ``noise_field`` (the FV block
``flowing.coupled_block`` through ``noise_field.system_block``, one splu per
mode and omega; ``method`` 'adjoint' or 'forward' as noise_field.kernel),
on the axial system ``ModalSystem.axial_system(p)``: p = 1 is exactly
``noise_sim.flowing_system`` with sigma_a + D B_1^2 supplied, p >= 2 the
same phi0_z with sigma_a,g + D_g B_p^2.

Sources (``Source``): a transverse shape f(x) (``Transverse``: point,
window or uniform) times the axial terms of noise_sim (absorption, fission,
external source; any axial shape) and noise_field.RemovalTerm, or a point in
z (``z0_cm``: the FV box of unit strength in the cell containing z0,
the discrete point source). Amplitude units as noise_sim; a relative absorption refers to the
PHYSICAL sigma_a of the 2-D medium (not sigma_a + D B_p^2), a relative
fission to the scaled nu_sigma_f, a relative removal to scatter. Transverse
weights per term:

    cross-section terms (absorption, fission, removal; forcing ~ phi0):
        c_p = int psi_p psi_1 f dx,
    external source:  c_p = int psi_p f dx,

in closed form. Detectors: ``InCoreDetector`` (a transverse point, window
average or uniform average of psi_p, times an axial noise_sim functional:
point = the cell containing z, window = average, uniform) and
``PatchDetector`` (ex-core: the outward current through a lateral patch of
the face x = 0 ('left') or x = W ('right') over [z_lo, z_hi], integrated
over the patch per unit length in y, y = sum_g w_g int (-D_g d_n delta
phi_g) dz, with -d_n psi_p = sqrt(2/W) (p pi/W) (-1)^(p+1) at x = W and
+sqrt(2/W) (p pi/W) at x = 0). Normalization 'absolute' or 'own' (y0 the
same reading of phi0) and electronics as noise_sim. The kernel per mode is
K_p[d, s] = E_d N_d T_p,d sum_t c_p,t r_d^T A_p^{-1} b_t, T_p,d the
detector's transverse factor, r_d its axial row, b_t the axial forcing of
term t on phi0_z.

Kummer acceleration. For large B_p the mode response becomes local,
delta phi_g,p^(0)(z) = b_n,g,p(z)/(D_g B_p^2) (b_n the NEUTRON forcing;
the precursor-row forcing is not in the local term), so

    K = sum_{p <= M} (K_p - K_p^(0)) + K^(0),
    K^(0)[d, s] = sum_t S(d, t) sum_g r_d,g . b_n,t,g / D_g,
    S(d, t) = sum_{p >= 1} T_p,d c_p,t / B_p^2,

S in closed form through the transverse Dirichlet Green's function of
-d^2/dx^2, G(x, x') = x_<(W - x_>)/W: S = int h_d(x) int G(x, x') g_t(x')
dx' dx (h_d the detector's transverse functional, g_t = f psi_1 or f), the
face patches S = int (x'/W) g dx' (x = W) or int ((W - x')/W) g dx'
(x = 0), by Gauss-Legendre on smooth panels (split at the kinks; 32 nodes
each). It holds for sources with a bounded axial density; a transverse
point source's ex-core series converges only like 1/M. A point-in-z source
read in its own axial cell is outside that domain (the local term and the
remainder cancel); kernel flags such (detector, source) pairs in
point_in_z_own_cell and refuses nothing.

Exact route (``exact_kernel``): per mode ``flowing.point_source_response``
(multiple shooting, any criticality) of a point-in-z external source at the
box cell's centre, the detectors' axial intervals integrated by
Gauss-Legendre (split at the source): a plain modal sum (no Kummer term).
Static-fuel closed forms (``static_fuel_green``): the 2-D Green's function
by the transverse-mode sum of ``literature.b1_green`` / ``b5_green_matrix``
in z with sigma_a,g + D_g B_p^2, or by the axial-mode sum of the same
functions in x with sigma_a,g + D_g (q pi/H)^2. ``fv_green``: the FV route
of the same Green's function (``noise_field.green_map`` per mode, no
criticality needed). The channel void (``void_terms``, ``element_kernel``,
``field_csd``): per mode the 1-D element kernel of noise_field with the weight
int_channel psi_p psi_1 dx; S_y = K_T Sigma_p K_T^H with the noise_field
covariances built on the fundamental axial system.

Conventions as noise_sim and spectra: exp(+i omega t), kernels K[f,
detector, source] at omega_rad_s = 2 pi f_hz, densities one-sided per Hz,
S_ij = E[Y_i conj(Y_j)].

The 3-D cylinder (the "disk" functions below). A cylinder of
radius R and height H: the transverse section is the disk r <= R (zero
flux on r = R in every group), z axial as above (the salt flows along +z,
plug flow, a channel-preserving loop or an open inlet). Disk modes, for
each azimuthal order m >= 0 and radial index n >= 1, j_mn the n-th
positive zero of J_m:

    psi_mn,cos = N_mn J_m(j_mn r/R) cos(m theta),
    psi_mn,sin = N_mn J_m(j_mn r/R) sin(m theta)   (m >= 1),
    B_mn^2 = (j_mn/R)^2,   N_0n = 1/(sqrt(pi) R |J_1(j_0n)|),
    N_mn = sqrt(2/pi)/(R |J_{m+1}(j_mn)|)   (m >= 1),

orthonormal on the disk. A pair (m, n) is one axial problem (sigma_a,g +
D_g B_mn^2; the cos and sin functions of m >= 1 share it); the modes are
taken in ascending j_mn, so n_modes pairs are all pairs below a cut.
Critical state phi0 = psi_01 phi0_z (B_01 = j_01/R). Angles are in
degrees in every argument (theta = 0 is the array's East, the
down-comer side) and reduced to [-180, 180] before any trigonometric
call, so that mirror-image readings use the same arithmetic. Shapes
(DiskShape): a point (r, theta) or a channel section (a disk of radius a
about (r0, theta0)); an external source's weight int psi f dA is closed
by Graf's addition theorem (the section's mean of psi is psi(r0, theta0)
2 J_1(j a/R)/(j a/R)), a cross-section term's int psi psi_01 f dA by a
mirror-symmetric polar rule on the section. Detectors
(DiskPatchDetector): the outward current through a lateral patch of r =
R (azimuth theta_a, width w, z in [z_lo, z_hi]), integrated over the
patch, y = sum_g w_g int int (-D_g d_r delta phi_g) R dtheta dz, with
-d_r psi_mn,cos(R) R integrated over the arc = N_mn j_mn J_{m+1}(j_mn)
int cos(m theta) dtheta. memo_array builds an array of 8 azimuths x 6 axial windows.
Kummer local term as above with the disk's Dirichlet Green's function,
the image formula G(z, z0) = (1/2 pi) ln(|R^2 - z conj(z0)|/(R |z -
z0|)) (complex z = x + i y): for a patch S = int g(r') omega_arc(r') dA',
omega_arc the harmonic measure of the patch's arc (the image formula's
Poisson kernel integrated over the arc, in closed form). Routes:
disk_kernel (FV per pair, Kummer), disk_exact_kernel (point-in-z
external sources, flowing.point_source_response per pair, plain sum),
disk_element_kernel and disk_field_csd (the channel void),
disk_static_fuel_green (closed forms by both routes) and the disk forms
disk_laplace_green, disk_laplace_series, disk_helmholtz_centred,
disk_helmholtz_series and disk_helmholtz_green.

The tomography forward model. Ring arrays (ring_array:
patches at 360 a/N degrees, N_ax windows; ring_array(H, 8, 6) is
memo_array's array but for the names) and their azimuthal harmonics (ring_harmonics,
U = F kron I, F[l, a] = N^(-1/2) exp(-2 pi i a l/N): harmonic l holds
only the pairs of order m = +-l mod N). In-core detectors on the cylinder
(DiskInCoreDetector: the window mean of the flux at a point or over a
section of radius a; factor psi_mn, times 2 J_1(j a/R)/(j a/R) for a
section; Kummer factor the detector's mean of the image formula, with the
mean of -ln|x - x'| over a section in closed form), accepted wherever a
patch is. Many shapes at once: disk_axial_responses keeps every pair's
axial responses r_u^T A_mn^{-1} b_t,k for the distinct detector rows u,
disk_shape_kernels contracts them with any shapes' transverse weights
(no new solve; disk_element_kernels = both). Zones (DiskZone) and their
kernels A_z = sum_q w_q sum_k K_q[:, k] K_q[:, k]^H/dz_k
(disk_zone_kernels; default quadrature graded toward r = R and split at
the patch arc edges, Gauss-Legendre per panel), and the map CSD S_y =
sum_z s_z A_z + S_e (disk_map_csd). The default zone rule (8 nodes
per panel, radial panels capped at 7.5 cm) trades cost for quadrature
accuracy: more nodes and narrower panels resolve the zone integrals
better and take more time. It was set after the results; the comments at
DISK_ZONE_NODES give the earlier rule and its errors.

The standoff point detector (DiskStandoffDetector, standoff_array):
the scalar flux at a point P a
standoff h outside r = R from the wall's outward current leaving as a
Lambertian partial current into vacuum, y = sum_g w_g int_vis n.(P -
x)/(pi |P - x|^3) J_g dA over the visible wall |alpha| < Delta =
arccos(R/(R + h)) (cancellation-free forms in s = sin^2(alpha/2)). Its
pair factor is amp {cos, sin}(m theta_d) and its axial row is of the
pair's order m, w_g D_g C_m,k (C_m,k the order-m alpha moment of the
kernel integrated over cell k, disk_standoff_moments); its Kummer local
term per cell S_k is the kernel's moment against the disk's Poisson
kernel (disk_standoff_local_factor). Accepted by disk_kernel,
disk_local_kernel, disk_static_readings, the response contraction,
disk_element_kernel(s), disk_field_csd, disk_zone_kernels and
disk_map_csd; refused by disk_local_factor, disk_axial_rows and
disk_exact_kernel (no exact route of the standoff read-out).
"""
from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass, replace

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import splu
from scipy.special import ive, jn_zeros, jv, kve

from . import flowing, literature, noise_field, noise_sim, spectra
from .mesh import Mesh1D

FACES = ('left', 'right')                 # x = 0, x = W
TRANSVERSE_KINDS = ('point', 'window', 'uniform')
METHODS = noise_field.METHODS
ROUTES = ('transverse', 'axial')
PATCH_KIND = 'patch'
INCORE_KIND = 'incore'
GL_NODES = 32                              # Gauss-Legendre nodes per smooth panel
_GL_X, _GL_W = leggauss(GL_NODES)


def _gl(a: float, b: float, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [a, b] (GL_NODES or n nodes)."""
    x, w = (_GL_X, _GL_W) if n is None or n == GL_NODES else leggauss(int(n))
    h = 0.5*(b-a)
    return h*x+0.5*(a+b), h*w


def _positive(v, what: str) -> float:
    if isinstance(v, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f'{what} must be a finite positive number, got {v!r}')
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a finite positive number, got {v!r}') from None
    if not (np.isfinite(x) and x > 0):
        raise ValueError(f'{what} must be a finite positive number, got {v!r}')
    return x


def _real(v, what: str) -> float:
    if isinstance(v, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f'{what} must be a finite real number, got {v!r}')
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a finite real number, got {v!r}') from None
    if not np.isfinite(x):
        raise ValueError(f'{what} must be a finite real number, got {v!r}')
    return x


def _mode_numbers(n_modes) -> np.ndarray:
    if isinstance(n_modes, (bool, np.bool_)) or not isinstance(n_modes, (int, np.integer)) \
            or n_modes < 1:
        raise ValueError(f'n_modes must be a positive integer, got {n_modes!r}')
    return np.arange(1, int(n_modes)+1)


# ---------------------------------------------------------------------------
# transverse basis
# ---------------------------------------------------------------------------

def buckling2(p, width_cm: float) -> np.ndarray:
    """B_p^2 = (p pi/W)^2 (1/cm^2) of transverse mode p."""
    W = _positive(width_cm, 'width_cm')
    return (np.asarray(p, dtype=float)*math.pi/W)**2


def psi(p, x, width_cm: float) -> np.ndarray:
    """psi_p(x) = sqrt(2/W) sin(p pi x/W); p and x broadcast."""
    W = _positive(width_cm, 'width_cm')
    p = np.asarray(p, dtype=float)
    x = np.asarray(x, dtype=float)
    return math.sqrt(2.0/W)*np.sin(p*math.pi*x/W)


def _sinc(z) -> np.ndarray:
    return noise_field._sinc(z)


@dataclass(frozen=True, eq=False)
class Transverse:
    """Transverse shape on [0, W]: kind 'point' (x_cm), 'window' [x_lo_cm,
    x_hi_cm] (the indicator of the window; for a detector its average) or
    'uniform' (the whole width). Build with transverse_point,
    transverse_window or transverse_uniform; checked against W when
    used."""
    kind: str
    x_cm: float | None = None
    x_lo_cm: float | None = None
    x_hi_cm: float | None = None

    def __post_init__(self):
        if self.kind not in TRANSVERSE_KINDS:
            raise ValueError(f'transverse kind must be one of {TRANSVERSE_KINDS}, '
                             f'got {self.kind!r}')
        given = {k for k in ('x_cm', 'x_lo_cm', 'x_hi_cm') if getattr(self, k) is not None}
        need = {'point': {'x_cm'}, 'window': {'x_lo_cm', 'x_hi_cm'},
                'uniform': set()}[self.kind]
        if given != need:
            raise ValueError(f'transverse {self.kind!r} takes exactly {sorted(need)}')
        for k in given:
            object.__setattr__(self, k, _real(getattr(self, k), f'transverse {k}'))
        if self.kind == 'point' and self.x_cm < 0:
            raise ValueError(f'transverse point x = {self.x_cm} cm must be >= 0')
        if self.kind == 'window' and not 0 <= self.x_lo_cm < self.x_hi_cm:
            raise ValueError('transverse window needs 0 <= x_lo < x_hi')

    def check(self, width_cm: float) -> None:
        """ValueError unless the shape lies in [0, W]."""
        W = float(width_cm)
        if self.kind == 'point' and not 0 <= self.x_cm <= W:
            raise ValueError(f'transverse point x = {self.x_cm} cm outside [0, {W:g}]')
        if self.kind == 'window' and not self.x_hi_cm <= W:
            raise ValueError(f'transverse window [{self.x_lo_cm}, {self.x_hi_cm}] cm '
                             f'outside [0, {W:g}]')

    def interval(self, width_cm: float) -> tuple[float, float]:
        """(a, b) of a window ([0, W] for uniform)."""
        if self.kind == 'uniform':
            return 0.0, float(width_cm)
        if self.kind == 'window':
            return self.x_lo_cm, self.x_hi_cm
        raise ValueError('a transverse point has no interval')

    def describe(self) -> dict:
        d = dict(kind=self.kind)
        if self.kind == 'point':
            d['x_cm'] = self.x_cm
        elif self.kind == 'window':
            d.update(x_lo_cm=self.x_lo_cm, x_hi_cm=self.x_hi_cm)
        return d


def transverse_point(x_cm: float) -> Transverse:
    return Transverse('point', x_cm=x_cm)


def transverse_window(x_lo_cm: float, x_hi_cm: float) -> Transverse:
    return Transverse('window', x_lo_cm=x_lo_cm, x_hi_cm=x_hi_cm)


def transverse_uniform() -> Transverse:
    return Transverse('uniform')


def _check_transverse(t, what: str) -> Transverse:
    if not isinstance(t, Transverse):
        raise ValueError(f'{what} must be a modal.Transverse (transverse_point, '
                         'transverse_window, transverse_uniform)')
    return t


def source_weights(width_cm: float, transverse: Transverse, p, *,
                   cross_section: bool) -> np.ndarray:
    """c_p (real) of a transverse shape f: int psi_p psi_1 f dx for a
    cross-section term (forcing ~ phi0 = psi_1 phi0_z) or int psi_p f dx
    for an external source, in closed form (window: the sinc form of the
    cosine/sine integrals; point: point values; uniform: the window [0,
    W])."""
    W = _positive(width_cm, 'width_cm')
    transverse = _check_transverse(transverse, 'transverse')
    transverse.check(W)
    p = np.asarray(p, dtype=float)
    k1 = math.pi/W
    if transverse.kind == 'point':
        v = psi(p, transverse.x_cm, W)
        return v*float(psi(1, transverse.x_cm, W)) if cross_section else v
    a, b = transverse.interval(W)
    m, h = 0.5*(a+b), 0.5*(b-a)
    if not cross_section:
        k = p*k1
        return math.sqrt(2.0/W)*2.0*h*np.sin(k*m)*_sinc(k*h)
    qm, qp = (p-1.0)*k1, (p+1.0)*k1
    # (2/W) int sin(k x) sin(k1 x) dx = (1/W) int [cos(qm x) - cos(qp x)] dx
    return (2.0*h/W)*(np.cos(qm*m)*_sinc(qm*h)-np.cos(qp*m)*_sinc(qp*h))


def _detector_transverse(detector) -> tuple[str, Transverse | None]:
    if isinstance(detector, PatchDetector):
        return detector.face, None
    return 'incore', detector.transverse


def detector_factors(width_cm: float, detector, p) -> np.ndarray:
    """T_p (real) of a detector: in-core psi_p(x_d), or the average of psi_p
    over its transverse window (sqrt(2/W) sin(k m) sinc(k h), k = p pi/W);
    patch: the outward derivative -d_n psi_p at its face, sqrt(2/W) (p
    pi/W) (-1)^(p+1) at x = W ('right') and sqrt(2/W) (p pi/W) at x = 0
    ('left') (D_g and the patch integral are in the axial row)."""
    W = _positive(width_cm, 'width_cm')
    p = np.asarray(p, dtype=float)
    k = p*math.pi/W
    kind, t = _detector_transverse(_check_detector(detector))
    if kind == 'right':
        sign = np.where(np.mod(p, 2.0) == 1.0, 1.0, -1.0)
        return math.sqrt(2.0/W)*k*sign
    if kind == 'left':
        return math.sqrt(2.0/W)*k
    t.check(W)
    if t.kind == 'point':
        return psi(p, t.x_cm, W)
    a, b = t.interval(W)
    m, h = 0.5*(a+b), 0.5*(b-a)
    return math.sqrt(2.0/W)*np.sin(k*m)*_sinc(k*h)


def _G(x, xp, W: float) -> np.ndarray:
    """Dirichlet Green's function of -d^2/dx^2 on [0, W]: x_<(W - x_>)/W."""
    x, xp = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(xp, dtype=float))
    return np.minimum(x, xp)*(W-np.maximum(x, xp))/W


def _weight_fn(cross_section: bool, W: float):
    if cross_section:
        return lambda xx: psi(1, xx, W)
    return lambda xx: np.ones(np.shape(xx))


def _phi_perp(x: np.ndarray, transverse: Transverse, cross_section: bool,
              W: float) -> np.ndarray:
    """Phi(x) = int G(x, x') g(x') dx' (g = f psi_1 or f) at the points x:
    -Phi'' = g, Phi(0) = Phi(W) = 0; point sources in closed form, windows by
    Gauss-Legendre on each side of x (no kink inside a panel)."""
    wf = _weight_fn(cross_section, W)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if transverse.kind == 'point':
        x0 = transverse.x_cm
        return _G(x, x0, W)*float(wf(np.array(x0)))
    a, b = transverse.interval(W)
    out = np.zeros(x.shape)
    for i, xi in enumerate(x):
        acc = 0.0
        hi = min(xi, b)
        if hi > a:                                    # x' < x: G = x' (W - x)/W
            xs, ws = _gl(a, hi)
            acc += (W-xi)/W*float(np.sum(ws*xs*wf(xs)))
        lo = max(xi, a)
        if b > lo:                                    # x' > x: G = x (W - x')/W
            xs, ws = _gl(lo, b)
            acc += xi/W*float(np.sum(ws*(W-xs)*wf(xs)))
        out[i] = acc
    return out


def local_factor(width_cm: float, detector, transverse: Transverse, *,
                 cross_section: bool, n_terms=None) -> float:
    """S(d, t) = sum_p T_p,d c_p,t / B_p^2: the transverse factor of the
    Kummer local term, in closed form (n_terms None: through the Dirichlet
    Green's function x_<(W - x_>)/W, Gauss-Legendre over the source and the
    detector, 32 nodes per smooth panel) or as its series truncated at
    n_terms modes (a check of the closed form)."""
    W = _positive(width_cm, 'width_cm')
    detector = _check_detector(detector)
    transverse = _check_transverse(transverse, 'source transverse shape')
    transverse.check(W)
    if n_terms is not None:
        p = _mode_numbers(n_terms).astype(float)
        T = detector_factors(W, detector, p)
        c = source_weights(W, transverse, p, cross_section=cross_section)
        return float(np.sum(T*c/buckling2(p, W)))
    kind, t = _detector_transverse(detector)
    wf = _weight_fn(cross_section, W)
    if kind in FACES:
        h = (lambda xx: xx/W) if kind == 'right' else (lambda xx: (W-xx)/W)
        if transverse.kind == 'point':
            x0 = np.array(transverse.x_cm)
            return float(h(x0)*wf(x0))
        a, b = transverse.interval(W)
        xs, ws = _gl(a, b)
        return float(np.sum(ws*h(xs)*wf(xs)))
    t.check(W)
    if t.kind == 'point':
        return float(_phi_perp(np.array([t.x_cm]), transverse, cross_section, W)[0])
    c, e = t.interval(W)
    brk = ([transverse.x_cm] if transverse.kind == 'point'
           else list(transverse.interval(W)))
    edges = [c]+sorted(v for v in brk if c < v < e)+[e]
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs, ws = _gl(lo, hi)
        total += float(np.sum(ws*_phi_perp(xs, transverse, cross_section, W)))
    return total/(e-c)


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------

def _medium_value(v: np.ndarray, G: int):
    return float(v[0]) if G == 1 else [float(x) for x in v]


@dataclass(frozen=True, eq=False)
class ModalSystem:
    """The critical 2-D rectangle [0, W] x [0, H] (zero flux on x = 0, W)
    and its per-mode axial systems. Build with modal_system. width_cm: W;
    fundamental: the mode-1 axial noise_sim.NoiseSystem (flowing, critical
    with sigma_a + D B_1^2; its phi0 is phi0_z); medium: the 2-D medium
    (physical sigma_a, nu_sigma_f scaled to criticality by nu_scale)."""
    width_cm: float
    fundamental: noise_sim.NoiseSystem
    medium: dict
    nu_scale: float
    name: str | None = None

    @property
    def mesh(self) -> Mesh1D:
        return self.fundamental.mesh

    @property
    def height_cm(self) -> float:
        return float(self.fundamental.mesh.length)

    @property
    def G(self) -> int:
        return self.fundamental.G

    @property
    def n(self) -> int:
        return self.fundamental.n

    @property
    def C(self) -> int:
        return self.fundamental.C

    @property
    def u(self) -> float:
        return self.fundamental.u

    @property
    def faces(self) -> tuple:
        return self.fundamental.faces

    @property
    def precursors(self) -> list:
        return self.fundamental.precursors

    @property
    def verified_band_rad_s(self) -> tuple:
        return self.fundamental.verified_band_rad_s

    def physical(self, key: str) -> np.ndarray:
        """(G,) physical sigma_a, the scaled nu_sigma_f, D (2-D medium)."""
        return flowing._group_arrays(self.medium)[key].copy()

    def buckling2(self, p) -> np.ndarray:
        return buckling2(p, self.width_cm)

    def mode_sigma_a(self, p: int) -> np.ndarray:
        """(G,) sigma_a,g + D_g B_p^2 of axial problem p."""
        g = flowing._group_arrays(self.medium)
        return g['sigma_a']+g['D']*float(self.buckling2(p))

    def mode_medium(self, p: int) -> dict:
        """The axial medium of mode p (sigma_a,g + D_g B_p^2; the scaled
        nu_sigma_f); for p = 1 the fundamental's medium."""
        p = _mode_index(p)
        if p == 1:
            return dict(self.fundamental.medium)
        return dict(self.fundamental.medium,
                    sigma_a=_medium_value(self.mode_sigma_a(p), self.G))

    def axial_system(self, p: int) -> noise_sim.NoiseSystem:
        """The 1-D axial noise system of transverse mode p: p = 1 the
        fundamental; p >= 2 a flowing NoiseSystem with the mode medium and
        the fundamental's phi0_z, loop, return fraction, faces and steady
        path (subcritical: no criticality check)."""
        p = _mode_index(p)
        f = self.fundamental
        if p == 1:
            return f
        return noise_sim.NoiseSystem('flowing', f.mesh, self.mode_medium(p),
                                     list(f.precursors), f.phi0, f.verified_band_rad_s,
                                     f.loop_time_s, f.return_fraction, name=f.name,
                                     faces=f.faces, steady=f.steady)

    def static_flux(self, x) -> np.ndarray:
        """phi0(x, z) = psi_1(x) phi0_z(z): (G, nx, n) at the points x and
        the axial cells."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return psi(1, x, self.width_cm)[None, :, None]*self.fundamental.phi0[:, None, :]

    def describe(self) -> dict:
        med = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
               for k, v in self.medium.items()}
        return dict(name=self.name, geometry='x-z rectangle [0, W] x [0, H]',
                    width_cm=self.width_cm, height_cm=self.height_cm,
                    transverse_faces='zero_flux (x = 0 and x = W, every group)',
                    axial=self.fundamental.describe(), medium_2d=med,
                    nu_sigma_f_scale=self.nu_scale,
                    criticality=('flowing.critical_nu_sigma_f on the 1-D problem with '
                                 'sigma_a + D B_1^2 (sigma_a held, nu_sigma_f scaled)'),
                    transverse_modes='psi_p = sqrt(2/W) sin(p pi x/W), B_p^2 = (p pi/W)^2',
                    phi0='psi_1(x) phi0_z(z), phi0_z unit production per unit transverse '
                         'area of the 1-D problem')


def _mode_index(p) -> int:
    if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p < 1:
        raise ValueError(f'mode index p must be a positive integer, got {p!r}')
    return int(p)


def modal_system(width_cm: float, mesh: Mesh1D, medium: dict, precursors: list[dict],
                 loop_time_s: float | None, return_fraction: float = 1.0, *,
                 verified_band_rad_s, left: str = 'zero_flux', right: str = 'zero_flux',
                 name: str | None = None) -> ModalSystem:
    """The critical modal system of the rectangle [0, W] x [0, mesh.length]:
    nu_sigma_f scaled by s = flowing.critical_nu_sigma_f on the 1-D problem
    with sigma_a + D B_1^2 (B_1 = pi/W; sigma_a held), then the fundamental
    axial system noise_sim.flowing_system(mesh, medium_1, precursors,
    loop_time_s, return_fraction, sigma_a=sigma_a + D B_1^2, left, right)
    (its static reference checks the criticality). left / right: the axial
    faces z = 0, H ('zero_flux' default, or 'reflecting'); the transverse
    faces are zero flux."""
    W = _positive(width_cm, 'width_cm')
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a Mesh1D (the axial mesh on [0, H])')
    faces = noise_sim._check_faces((left, right), 'flowing')
    g = flowing._group_arrays(medium)
    G = g['G']
    sa_eff = g['sigma_a']+g['D']*float(buckling2(1, W))
    med1 = dict(medium, sigma_a=_medium_value(sa_eff, G))
    crit = flowing.critical_nu_sigma_f(med1, precursors, mesh.length, loop_time_s,
                                       return_fraction, left=faces[0], right=faces[1])
    if G == 1:
        nsf = np.array([float(crit)])
        s = float(crit)/float(g['nu_sigma_f'][0])
    else:
        s, nsf = float(crit[0]), np.asarray(crit[1], dtype=float)
    med1 = dict(med1, nu_sigma_f=_medium_value(nsf, G))
    fundamental = noise_sim.flowing_system(
        mesh, med1, precursors, loop_time_s, return_fraction,
        verified_band_rad_s=verified_band_rad_s,
        sigma_a=(float(sa_eff[0]) if G == 1 else sa_eff), name=name,
        left=faces[0], right=faces[1])
    medium2d = dict(medium, nu_sigma_f=_medium_value(nsf, G))
    return ModalSystem(W, fundamental, medium2d, s, name)


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

def _is_cross_section(term) -> bool:
    return isinstance(term, noise_field.RemovalTerm) or term.kind in ('absorption', 'fission')


@dataclass(frozen=True, eq=False)
class Source:
    """A 2-D noise source per unit amplitude: transverse shape f(x) times
    its terms (noise_sim.Term with any axial shape, noise_field.RemovalTerm
    (uniform in z); one amplitude unit), or, with z0_cm, a point in z: the
    FV box of unit strength (density 1/dz) in the cell containing z0;
    every Term then needs the uniform axial shape, which the box
    replaces)."""
    name: str
    transverse: Transverse
    terms: tuple
    z0_cm: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('source name must be a nonempty string')
        _check_transverse(self.transverse, f'source {self.name!r} transverse shape')
        try:
            terms = tuple(self.terms)
        except TypeError:
            raise ValueError(f'source {self.name!r}: terms must be a sequence') from None
        if not terms or not all(isinstance(t, (noise_sim.Term, noise_field.RemovalTerm))
                                for t in terms):
            raise ValueError(f'source {self.name!r}: terms must be a nonempty sequence of '
                             'noise_sim.Term or noise_field.RemovalTerm')
        if len({t.unit for t in terms}) != 1:
            raise ValueError(f'source {self.name!r}: the terms must share one amplitude unit')
        object.__setattr__(self, 'terms', terms)
        if self.z0_cm is not None:
            z0 = _real(self.z0_cm, f'source {self.name!r} z0_cm')
            if z0 < 0:
                raise ValueError(f'source {self.name!r}: z0 = {z0} cm must be >= 0')
            for t in terms:
                if isinstance(t, noise_sim.Term) and t.shape.kind != 'uniform':
                    raise ValueError(f'source {self.name!r}: a point in z (z0_cm) takes '
                                     f'terms with the uniform axial shape, got '
                                     f'{t.shape.kind!r}')
            object.__setattr__(self, 'z0_cm', z0)

    @property
    def unit(self) -> str:
        return self.terms[0].unit

    @property
    def advected(self) -> bool:
        return any(isinstance(t, noise_sim.Term) and t.shape.kind == 'advected'
                   for t in self.terms)

    def describe(self) -> dict:
        return dict(name=self.name, transverse=self.transverse.describe(),
                    terms=[t.describe() for t in self.terms],
                    axial=('point (FV box of unit strength in the cell containing z0)'
                           if self.z0_cm is not None else "the terms' axial shapes"),
                    z0_cm=self.z0_cm, amplitude_unit=self.unit,
                    amplitude_unit_text=noise_sim.UNIT_TEXT[self.unit],
                    transverse_weight=('c_p = int psi_p psi_1 f dx (cross-section terms), '
                                       'int psi_p f dx (external source)'))


def external_source(name: str, transverse: Transverse, *, groups=0, shape=None,
                    z0_cm: float | None = None, coefficient: float = 1.0) -> Source:
    """An external neutron source (n/(cm^3 s) per unit amplitude) with the
    transverse shape and an axial noise_sim shape (default uniform) or a
    point in z (z0_cm)."""
    t = noise_sim.Term('source', shape or noise_sim.uniform(), groups,
                       noise_sim.SOURCE_UNIT, coefficient)
    return Source(name, transverse, (t,), z0_cm)


def void_terms(msys: ModalSystem, *, c_a: float = 1.0, c_f: float = 1.0,
               c_r: float = 1.0) -> tuple:
    """The void element per unit void-fraction fluctuation
    on the 2-D medium: relative absorption -c_a on every group with
    PHYSICAL sigma_a > 0, relative fission -c_f on every group with
    nu_sigma_f > 0, RemovalTerm(g, h, 'relative', -c_r) for every
    scatter[g, h] > 0 (noise_field.void_terms' rule on the physical medium;
    uniform axial shape)."""
    c_a = noise_field._real_coefficient(c_a, 'c_a', nonzero=False)
    c_f = noise_field._real_coefficient(c_f, 'c_f', nonzero=False)
    c_r = noise_field._real_coefficient(c_r, 'c_r', nonzero=False)
    g = flowing._group_arrays(msys.medium)
    sa, nsf, S = g['sigma_a'], g['nu_sigma_f'], g['scatter']
    terms = []
    if c_a != 0 and np.any(sa > 0):
        terms.append(noise_sim.Term('absorption', noise_sim.uniform(),
                                    tuple(1.0 if v > 0 else 0.0 for v in sa),
                                    noise_sim.RELATIVE, -c_a))
    if c_f != 0 and np.any(nsf > 0):
        terms.append(noise_sim.Term('fission', noise_sim.uniform(),
                                    tuple(1.0 if v > 0 else 0.0 for v in nsf),
                                    noise_sim.RELATIVE, -c_f))
    if c_r != 0:
        for a in range(msys.G):
            for b in range(msys.G):
                if a != b and S[a, b] > 0:
                    terms.append(noise_field.RemovalTerm(a, b, noise_sim.RELATIVE, -c_r))
    if not terms:
        raise ValueError('void_terms: no term (every coefficient is zero, or the '
                         'medium has no cross section to perturb)')
    return tuple(terms)


def _axial_box(mesh: Mesh1D, z0: float) -> np.ndarray:
    if not 0 <= z0 <= mesh.length:
        raise ValueError(f'z0 = {z0} cm outside [0, {mesh.length:g}]')
    k = flowing.cell_index(mesh, z0)
    v = np.zeros(mesh.n_cells)
    v[k] = 1.0/float(mesh.cell_widths[k])
    return v


def _physical_term(msys: ModalSystem, term):
    """The term with a relative absorption converted to 1/cm amplitudes of
    the PHYSICAL sigma_a (weights w_g sigma_a,g); other terms unchanged
    (relative fission refers to the scaled nu_sigma_f and relative removal
    to scatter, the same in the fundamental axial system)."""
    if not (isinstance(term, noise_sim.Term) and term.kind == 'absorption'
            and term.unit == noise_sim.RELATIVE):
        return term
    G = msys.G
    w = noise_sim._weights(term.groups, G, 'absorption term')
    sa = msys.physical('sigma_a')
    zero = [int(g) for g in np.flatnonzero(w) if sa[g] == 0]
    if zero:
        raise ValueError(f'relative absorption amplitude of group(s) {zero}: the '
                         'physical sigma_a is 0 there (use 1/cm)')
    return noise_sim.Term('absorption', term.shape, tuple(float(v) for v in w*sa),
                          noise_sim.CROSS_SECTION_UNIT, term.coefficient)


def _term_forcing(msys: ModalSystem, term, z0, w: float) -> np.ndarray:
    """The full-block forcing [b_n; b_C] (N,) of one term on the fundamental
    axial system (phi0_z) at omega w; z0: the axial box replaces the
    uniform shape."""
    ax = msys.fundamental
    G, n, C = ax.G, ax.n, ax.C
    box = None if z0 is None else _axial_box(ax.mesh, z0)
    t = _physical_term(msys, term)
    if isinstance(t, noise_field.RemovalTerm):
        b_n, b_c = t.forcing(ax, w)
        if box is not None:
            b_n = b_n*box[None, :]
    else:
        if box is not None:
            t = replace(t, shape=noise_sim.explicit(box))
        b_n, b_c = t.forcing(ax, w)
    b = np.zeros(n*(G+C), dtype=complex)
    b[:n*G] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[n*G:] = np.asarray(b_c).ravel()
    return b


def _check_sources(sources) -> tuple:
    try:
        sources = tuple(sources)
    except TypeError:
        raise ValueError('sources must be a sequence of modal.Source') from None
    if not sources or not all(isinstance(s, Source) for s in sources):
        raise ValueError('sources must be a nonempty sequence of modal.Source')
    if len({s.name for s in sources}) != len(sources):
        raise ValueError('source names must be unique')
    return sources


def _flat_terms(msys: ModalSystem, sources) -> list:
    """[(source index, term, z0)] over every term of every source, the
    transverse shapes checked against W."""
    out = []
    for i, s in enumerate(sources):
        s.transverse.check(msys.width_cm)
        for t in s.terms:
            out.append((i, t, s.z0_cm))
    return out


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class InCoreDetector:
    """In-core detector: a transverse functional (Transverse: the point
    value of the flux, its average over a window, or over the whole width)
    times an axial noise_sim functional, kind 'point' (z_cm: the cell
    containing z), 'window' (z_lo_cm, z_hi_cm: the average) or 'uniform';
    group weights, normalization ('absolute' | 'own') and electronics as
    noise_sim.Detector."""
    name: str
    transverse: Transverse
    kind: str = 'point'
    z_cm: float | None = None
    z_lo_cm: float | None = None
    z_hi_cm: float | None = None
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        _check_transverse(self.transverse, f'detector {self.name!r} transverse shape')
        ax = noise_sim.Detector(self.name, self.kind, x_lo_cm=self.z_lo_cm,
                                x_hi_cm=self.z_hi_cm, x_cm=self.z_cm, groups=self.groups,
                                normalization=self.normalization,
                                electronics=self.electronics)
        object.__setattr__(self, 'electronics', ax.electronics)
        object.__setattr__(self, 'groups', ax.groups)
        object.__setattr__(self, '_axial', replace(ax, normalization='absolute',
                                                   electronics=None))

    @property
    def axial(self) -> noise_sim.Detector:
        """The axial functional as a noise_sim.Detector (absolute, no
        electronics)."""
        return self._axial

    def group_weights(self, G: int) -> np.ndarray:
        return self._axial.group_weights(G)

    def electronics_factor(self, omega) -> np.ndarray:
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return noise_sim.detector_mod.electronics_response(w, **self.electronics)

    def unit(self) -> str:
        u = ('flux functional (transverse x axial) per unit production normalization '
             'of phi0_z' if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same functional of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, msys: ModalSystem | None = None) -> dict:
        d = dict(name=self.name, kind=INCORE_KIND, transverse=self.transverse.describe(),
                 axial=self._axial.describe(), normalization=self.normalization,
                 electronics=None if self.electronics is None else dict(self.electronics),
                 unit=self.unit())
        if msys is not None:
            d['y0'] = float(static_readings(msys, [self])[0])
        return d


@dataclass(frozen=True, eq=False)
class PatchDetector:
    """Ex-core detector: the outward neutron current through the lateral
    patch [z_lo_cm, z_hi_cm] of the face x = 0 (face 'left') or x = W
    ('right'), integrated over the patch per unit length in y: y = sum_g w_g
    int (-D_g d_n delta phi_g) dz. Group weights (None: group 0 for one
    group, required for G >= 2), normalization ('absolute' | 'own'),
    electronics as noise_sim.Detector."""
    name: str
    face: str
    z_lo_cm: float
    z_hi_cm: float
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        if self.face not in FACES:
            raise ValueError(f'patch {self.name!r}: face must be one of {FACES} '
                             f'(x = 0, x = W), got {self.face!r}')
        lo = _real(self.z_lo_cm, f'patch {self.name!r} z_lo_cm')
        hi = _real(self.z_hi_cm, f'patch {self.name!r} z_hi_cm')
        if not 0 <= lo < hi:
            raise ValueError(f'patch {self.name!r}: needs 0 <= z_lo < z_hi')
        object.__setattr__(self, 'z_lo_cm', lo)
        object.__setattr__(self, 'z_hi_cm', hi)
        if self.normalization not in noise_sim.NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {noise_sim.NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', noise_sim._electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups', noise_sim._groups_spec(
                self.groups, f'detector {self.name!r}'))

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return noise_sim._weights(self.groups, G, f'detector {self.name!r}')

    def electronics_factor(self, omega) -> np.ndarray:
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return noise_sim.detector_mod.electronics_response(w, **self.electronics)

    def unit(self) -> str:
        u = ('outward current integrated over the patch (per unit length in y), per '
             'unit production normalization of phi0_z' if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same current of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, msys: ModalSystem | None = None) -> dict:
        d = dict(name=self.name, kind=PATCH_KIND, face=self.face,
                 x_cm=('0' if self.face == 'left' else 'W'),
                 z_lo_cm=self.z_lo_cm, z_hi_cm=self.z_hi_cm,
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int) else list(self.groups)),
                 normalization=self.normalization,
                 electronics=None if self.electronics is None else dict(self.electronics),
                 functional=('sum_g w_g int_patch (-D_g d_n delta phi_g) dz (outward '
                             'current through the lateral face, integrated over the patch)'),
                 unit=self.unit())
        if msys is not None:
            d['y0'] = float(static_readings(msys, [self])[0])
        return d


DETECTOR_TYPES = (InCoreDetector, PatchDetector)


def _check_detector(d):
    if not isinstance(d, DETECTOR_TYPES):
        raise ValueError('a detector is a modal.InCoreDetector or a modal.PatchDetector')
    return d


def _check_detectors(detectors) -> tuple:
    try:
        detectors = tuple(detectors)
    except TypeError:
        raise ValueError('detectors must be a sequence of modal detectors') from None
    if not detectors or not all(isinstance(d, DETECTOR_TYPES) for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of modal.InCoreDetector '
                         'or modal.PatchDetector')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    return detectors


def _axial_row(msys: ModalSystem, detector) -> np.ndarray:
    """r_d (G n,) real: in-core, the axial noise_sim functional times w_g
    (noise_field.detector_row); patch, w_g D_g times the overlap of each
    cell with [z_lo, z_hi] (the patch integral of D_g phi)."""
    ax = msys.fundamental
    if isinstance(detector, InCoreDetector):
        return noise_field.detector_row(ax, detector.axial)
    m, G, n = ax.mesh, ax.G, ax.n
    noise_sim._check_window(detector.z_lo_cm, detector.z_hi_cm, m.length, 'patch')
    ov = noise_sim._overlap(m, detector.z_lo_cm, detector.z_hi_cm)
    w = detector.group_weights(G)
    D = flowing._group_arrays(ax.medium)['D']
    row = np.zeros(G*n)
    for g in np.flatnonzero(w):
        row[g*n:(g+1)*n] = w[g]*D[g]*ov
    return row


def _rows(msys: ModalSystem, detectors) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows (D, G n), y0 (D,), T_1 (D,)): y0_d = T_1,d r_d^T phi0_z; 'own'
    needs y0 > 0."""
    rows = np.array([_axial_row(msys, d) for d in detectors])
    t1 = np.array([float(detector_factors(msys.width_cm, d, 1)) for d in detectors])
    y0 = t1*(rows@msys.fundamental.phi0.ravel())
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                             "positive ('own' normalization)")
    return rows, y0, t1


def static_readings(msys: ModalSystem, detectors) -> np.ndarray:
    """y0 (D,): each detector's reading of the static flux phi0 = psi_1
    phi0_z (absolute, no electronics): T_1,d r_d^T phi0_z (the ex-core
    patches: the static outward current integrated over the patch)."""
    detectors = _check_detectors(detectors)
    rows = np.array([_axial_row(msys, d) for d in detectors])
    t1 = np.array([float(detector_factors(msys.width_cm, d, 1)) for d in detectors])
    return t1*(rows@msys.fundamental.phi0.ravel())


# ---------------------------------------------------------------------------
# kernel (FV route, Kummer)
# ---------------------------------------------------------------------------

def _local_reading(msys: ModalSystem, rows: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(D, T): sum_g r_d,g . b_n,t,g / D_g (the axial reading of the local
    term delta phi^(0) = b_n/(D B^2), times B^2)."""
    G, n = msys.G, msys.n
    D = flowing._group_arrays(msys.fundamental.medium)['D']
    out = np.zeros((rows.shape[0], b.shape[1]), dtype=complex)
    for g in range(G):
        out += (rows[:, g*n:(g+1)*n]@b[g*n:(g+1)*n])/D[g]
    return out


def _local_factors(msys: ModalSystem, detectors, flat) -> np.ndarray:
    """(D, T) closed-form S(d, t) (one per detector, source and term
    category)."""
    S = np.empty((len(detectors), len(flat)))
    cache = {}
    for j, (i, t, _, shape) in enumerate(flat):
        cs = _is_cross_section(t)
        for k, d in enumerate(detectors):
            key = (k, i, cs)
            if key not in cache:
                cache[key] = local_factor(msys.width_cm, d, shape, cross_section=cs)
            S[k, j] = cache[key]
    return S


def _flat_with_shapes(msys: ModalSystem, sources) -> list:
    """[(source index, term, z0, transverse shape)]."""
    return [(i, t, z0, sources[i].transverse) for i, t, z0 in _flat_terms(msys, sources)]


def _finish(K, y0, own, detectors, w):
    """Normalization and electronics on (..., D, S) arrays at omega w."""
    K = K.copy()
    K[..., own, :] = K[..., own, :]/y0[own, None]
    for j, d in enumerate(detectors):
        if d.electronics is not None:
            K[..., j, :] = K[..., j, :]*d.electronics_factor(w)
    return K


def _checkpoints(checkpoints, M: int) -> list:
    if checkpoints is None:
        return []
    out = []
    for c in checkpoints:
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) \
                or not 1 <= c <= M:
            raise ValueError(f'checkpoints must be integers in [1, n_modes = {M}], got {c!r}')
        out.append(int(c))
    if len(set(out)) != len(out):
        raise ValueError('checkpoints must be distinct')
    return sorted(out)


def _worst(a: float, b: float) -> float:
    """The larger of two backward errors, NaN when either is NaN (max(a, b)
    would drop a NaN b)."""
    return float(np.maximum(a, b))


def _mode_solve(msys: ModalSystem, p: int, rows: np.ndarray, B: np.ndarray, w: float,
                method: str) -> tuple[np.ndarray, float]:
    """(Q (D, T) = r_d^T A_p^{-1} b_t, the largest backward error) for the
    axial system of mode p: 'adjoint' by noise_field._adjoint (one splu,
    transposed solves of the rows), 'forward' one solve per forcing column
    (as noise_sim's flowing solve)."""
    sys_p = msys.axial_system(p)
    if method == 'adjoint':
        Y, be, _ = noise_field._adjoint(sys_p, rows, w)
        return Y.T@B, float(np.max(be))
    a = noise_field.system_block(sys_p, w)
    lu = splu(a)
    Gn = msys.G*msys.n
    X = np.empty((Gn, B.shape[1]), dtype=complex)
    be = 0.0
    for t in range(B.shape[1]):
        x = lu.solve(B[:, t])
        be = _worst(be, noise_sim._backward_error(a, x, B[:, t]))
        X[:, t] = x[:Gn]
    return rows@X, be


def _source_matrix(n_terms: int, flat, S: int) -> np.ndarray:
    """(T, S) 0/1: term t belongs to source s."""
    E = np.zeros((n_terms, S))
    for j, f in enumerate(flat):
        E[j, f[0]] = 1.0
    return E


def _point_in_z_own_cell(msys: ModalSystem, rows: np.ndarray, sources) -> np.ndarray:
    """(D, S) bool: True where source s is a point in z (z0_cm, the FV box
    of unit strength) and detector d reads that box's own axial cell only: its
    axial row r_d (any group) is nonzero in the box cell and zero in every
    other cell (an in-core point detector in the cell, or a window or
    patch inside it). Outside the Kummer term's domain: there the
    local term and the remainder cancel (docs/METHODS.md,
    "Modal sums on a rectangle and a cylinder"). Flagged only; no value changes."""
    n = msys.n
    support = (rows.reshape(rows.shape[0], msys.G, n) != 0).any(axis=1)      # (D, n)
    out = np.zeros((rows.shape[0], len(sources)), dtype=bool)
    for s, src in enumerate(sources):
        if src.z0_cm is None:
            continue
        box = _axial_box(msys.mesh, src.z0_cm) != 0                            # (n,)
        out[:, s] = np.all(support == box[None, :], axis=1)
    return out


def kernel(msys: ModalSystem, sources, detectors, omega_rad_s, *, n_modes,
           kummer: bool = True, method: str = 'adjoint', checkpoints=None,
           keep_modes: bool = False) -> dict:
    """K[omega, detector, source] per unit source amplitude by the FV route:
    the transverse modes p = 1..n_modes, each axial problem solved by
    noise_field (one splu of the mode's FV block per omega; method
    'adjoint' (default) or 'forward', as noise_field.kernel), with the
    Kummer local term (kummer=True, default):

        K = sum_{p <= M} (K_p - K_p^(0)) + K^(0)

    (kummer=False: the plain sum). Returns omega_rad_s, f_hz, K (F, D, S),
    K_local (F, D, S) (K^(0), zeros without Kummer), n_modes, kummer,
    method, y0 (D,) (static readings), backward_error (F, n_modes) (the
    largest of each mode's solves), K_checkpoints (C, F, D, S) at the
    sorted checkpoints (truncations M' <= n_modes of the same sum, Kummer
    term included; None without checkpoints), with keep_modes K_modes and
    K_local_modes (F, n_modes, D, S) (each mode's K_p and K_p^(0), after
    normalization and electronics, so that K = sum (K_modes -
    K_local_modes) + K_local, or sum K_modes without Kummer), the band
    flags, advected_above_omega_res (F, S) with advected_omega_res (as
    noise_sim.kernel), point_in_z_own_cell (D, S) (True where a point-in-z
    source is read in its own axial cell only: outside the Kummer term's
    domain, where the local term and the remainder cancel; flagged,
    not refused, whatever kummer), orientation, units and the
    descriptions."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_sources(sources)
    detectors = _check_detectors(detectors)
    P = _mode_numbers(n_modes)
    M = P.size
    cps = _checkpoints(checkpoints, M)
    rows, y0, _ = _rows(msys, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    flat = _flat_with_shapes(msys, sources)
    nT, S, D = len(flat), len(sources), len(detectors)
    E = _source_matrix(nT, flat, S)
    W = msys.width_cm
    T = np.array([detector_factors(W, d, P) for d in detectors]).T            # (M, D)
    c = np.array([source_weights(W, f[3], P, cross_section=_is_cross_section(f[1]))
                  for f in flat]).T                                            # (M, nT)
    B2 = buckling2(P, W)
    Sloc = _local_factors(msys, detectors, flat) if kummer else None
    K = np.empty((omega.size, D, S), dtype=complex)
    K0 = np.zeros((omega.size, D, S), dtype=complex)
    be = np.empty((omega.size, M))
    Kc = np.empty((len(cps), omega.size, D, S), dtype=complex) if cps else None
    Km = np.empty((omega.size, M, D, S), dtype=complex) if keep_modes else None
    K0m = np.zeros((omega.size, M, D, S), dtype=complex) if keep_modes else None
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(msys, f[1], f[2], w) for f in flat])
        Qloc = _local_reading(msys, rows, B) if kummer else None
        acc = np.zeros((D, S), dtype=complex)
        ci = 0
        for j, p in enumerate(P):
            Q, be[k, j] = _mode_solve(msys, int(p), rows, B, w, method)
            Kp = (T[j][:, None]*(Q*c[j][None, :]))@E
            if keep_modes:
                Km[k, j] = Kp
            if kummer:
                K0p = (T[j][:, None]*(Qloc*c[j][None, :]))@E/B2[j]
                acc += Kp-K0p
                if keep_modes:
                    K0m[k, j] = K0p
            else:
                acc += Kp
            if ci < len(cps) and cps[ci] == p:
                Kc[ci, k] = acc
                ci += 1
        if kummer:
            K0[k] = (Sloc*Qloc)@E
            if Kc is not None:
                Kc[:, k] += K0[k][None]
        K[k] = acc+K0[k]
        K[k] = _finish(K[k], y0, own, detectors, w)
        K0[k] = _finish(K0[k], y0, own, detectors, w)
        if Kc is not None:
            Kc[:, k] = _finish(Kc[:, k], y0, own, detectors, w)
        if keep_modes:
            Km[k] = _finish(Km[k], y0, own, detectors, w)
            K0m[k] = _finish(K0m[k], y0, own, detectors, w)
        if not np.all(np.isfinite(K[k])):
            raise FloatingPointError(f'non-finite modal kernel at omega = {w}')
    flags = spectra.band_flags(omega, msys.verified_band_rad_s)
    res = noise_sim.advected_omega_res(msys.fundamental)
    adv = np.array([s.advected for s in sources])
    above = np.zeros((omega.size, S), dtype=bool)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if res is not None:
        res = dict(res, sources=[s.name for s in sources if s.advected])
    own_cell = _point_in_z_own_cell(msys, rows, sources)
    units = [[f'({d.unit()}) per unit source amplitude ({noise_sim.UNIT_TEXT[s.unit]})'
              for s in sources] for d in detectors]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, K_local=K0, n_modes=M, kummer=bool(kummer),
                method=method, y0=y0, backward_error=be,
                backward_error_axes=('f', 'mode'), checkpoints=cps or None,
                K_checkpoints=Kc, K_modes=Km, K_local_modes=K0m,
                verified_band_rad_s=msys.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                point_in_z_own_cell=own_cell,
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in detectors], system=msys.describe(),
                definition=('K = sum_{p <= M} (K_p - K_p^(0)) + K^(0) (Kummer; plain: sum '
                            'K_p); K_p = E N T_p sum_t c_p,t r^T A_p^{-1} b_t'),
                conventions=spectra.conventions())


def local_kernel(msys: ModalSystem, sources, detectors, omega_rad_s, *,
                 n_terms=None) -> np.ndarray:
    """K^(0) (F, D, S): the Kummer local term of kernel (normalization and
    electronics included), with S(d, t) in closed form (n_terms None) or as
    its series truncated at n_terms modes (a check of the closed form)."""
    _, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_sources(sources)
    detectors = _check_detectors(detectors)
    rows, y0, _ = _rows(msys, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    flat = _flat_with_shapes(msys, sources)
    E = _source_matrix(len(flat), flat, len(sources))
    if n_terms is None:
        Sloc = _local_factors(msys, detectors, flat)
    else:
        Sloc = np.array([[local_factor(msys.width_cm, d, f[3],
                                       cross_section=_is_cross_section(f[1]),
                                       n_terms=n_terms) for f in flat] for d in detectors])
    out = np.empty((omega.size, len(detectors), len(sources)), dtype=complex)
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(msys, f[1], f[2], w) for f in flat])
        out[k] = _finish((Sloc*_local_reading(msys, rows, B))@E, y0, own, detectors, w)
    return out


# ---------------------------------------------------------------------------
# exact route (point sources in z)
# ---------------------------------------------------------------------------

def _axial_interval(msys: ModalSystem, detector) -> tuple[float, float, bool]:
    """(z_a, z_b, average): the detector's axial interval and whether its
    reading is the average (in-core) or the integral (patch). An in-core
    point detector: the FV cell containing z (the FV functional)."""
    m = msys.mesh
    if isinstance(detector, PatchDetector):
        noise_sim._check_window(detector.z_lo_cm, detector.z_hi_cm, m.length, 'patch')
        return detector.z_lo_cm, detector.z_hi_cm, False
    ax = detector.axial
    if ax.kind == 'uniform':
        return 0.0, float(m.length), True
    if ax.kind == 'window':
        noise_sim._check_window(ax.x_lo_cm, ax.x_hi_cm, m.length, 'detector')
        return ax.x_lo_cm, ax.x_hi_cm, True
    k = ax.cell(m)
    left = float(m.cell_centers[k]-0.5*m.cell_widths[k])
    return left, left+float(m.cell_widths[k]), True


def _interval_rule(a: float, b: float, zc: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre on [a, b], split at zc when a < zc < b."""
    if a < zc < b:
        x1, w1 = _gl(a, zc, n)
        x2, w2 = _gl(zc, b, n)
        return np.concatenate([x1, x2]), np.concatenate([w1, w2])
    return _gl(a, b, n)


def exact_kernel(msys: ModalSystem, sources, detectors, omega_rad_s, *, n_modes,
                 n_quad: int = GL_NODES, keep_modes: bool = False) -> dict:
    """The exact route of kernel for point-in-z external sources (Source
    with z0_cm and 'source' terms only): per transverse mode p the exact
    1-D response of flowing.point_source_response (medium of mode p, the
    system's loop, return fraction and faces; multiple shooting, any
    criticality) to a point source at the centre of the box cell
    of strength c_p coefficient w_h in each group h; each detector's axial
    interval (window, patch, the FV cell of a point, [0, H]) integrated by
    Gauss-Legendre (n_quad nodes per panel, split at the source), the
    average for in-core detectors, the D_g-weighted integral for patches;
    a plain modal sum p = 1..n_modes (no Kummer term). Normalization (the
    system's y0) and electronics as kernel. Returns omega_rad_s, f_hz, K
    (F, D, S), n_modes, y0, K_modes (F, n_modes, D, S) with keep_modes, the
    source and detector descriptions."""
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_sources(sources)
    detectors = _check_detectors(detectors)
    if isinstance(n_quad, (bool, np.bool_)) or not isinstance(n_quad, (int, np.integer)) \
            or n_quad < 1:
        raise ValueError(f'n_quad must be a positive integer, got {n_quad!r}')
    P = _mode_numbers(n_modes)
    M = P.size
    _, y0, _ = _rows(msys, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    m, G, H = msys.mesh, msys.G, msys.height_cm
    W = msys.width_cm
    T = np.array([detector_factors(W, d, P) for d in detectors]).T            # (M, D)
    Dg = flowing._group_arrays(msys.medium)['D']
    wts = np.array([d.group_weights(G) for d in detectors])                    # (D, G)
    a_g = np.array([Dg if isinstance(d, PatchDetector) else np.ones(G)
                    for d in detectors])
    intervals = [_axial_interval(msys, d) for d in detectors]
    specs = []
    for s in sources:
        if s.z0_cm is None:
            raise ValueError(f'exact_kernel: source {s.name!r} has no axial point '
                             '(z0_cm); the exact route takes point-in-z sources')
        s.transverse.check(W)
        if not 0 <= s.z0_cm <= H:
            raise ValueError(f'source {s.name!r}: z0 = {s.z0_cm} cm outside [0, {H:g}]')
        k0 = flowing.cell_index(m, s.z0_cm)
        zc = float(m.cell_centers[k0])
        strength = np.zeros(G)
        for t in s.terms:
            if not (isinstance(t, noise_sim.Term) and t.kind == 'source'):
                raise ValueError(f'exact_kernel: source {s.name!r} holds a '
                                 f'{t.kind} term; the exact route takes external '
                                 'source terms only')
            strength = strength+t.coefficient*noise_sim._weights(t.groups, G, 'source term')
        nodes, weights, owner = [], [], []
        for j, (za, zb, avg) in enumerate(intervals):
            x, v = _interval_rule(za, zb, zc, int(n_quad))
            nodes.append(x)
            weights.append(v/(zb-za) if avg else v)
            owner.append(np.full(x.size, j))
        specs.append(dict(zc=zc, strength=strength, x=np.concatenate(nodes),
                          wq=np.concatenate(weights), owner=np.concatenate(owner),
                          c=source_weights(W, s.transverse, P, cross_section=False)))
    K = np.zeros((omega.size, len(detectors), len(sources)), dtype=complex)
    Km = np.empty((omega.size, M, len(detectors), len(sources)), dtype=complex) \
        if keep_modes else None
    lt, rf = msys.fundamental.loop_time_s, msys.fundamental.return_fraction
    left, right = msys.faces
    for k, w in enumerate(omega):
        for j, p in enumerate(P):
            med = msys.mode_medium(int(p))
            for si, sp in enumerate(specs):
                y = np.zeros(len(detectors), dtype=complex)
                for h in np.flatnonzero(sp['strength']):
                    r = flowing.point_source_response(
                        med, msys.precursors, H, lt, rf, sp['x'], sp['zc'], float(w),
                        group=int(h), left=left, right=right)
                    phi = np.atleast_2d(np.asarray(r['phi']))                  # (G, nx)
                    vals = (wts*a_g)@phi                                       # (D, nx)
                    for d_i in range(len(detectors)):
                        sel = sp['owner'] == d_i
                        y[d_i] += sp['strength'][h]*np.sum(sp['wq'][sel]*vals[d_i, sel])
                contrib = T[j]*sp['c'][j]*y
                if keep_modes:
                    Km[k, j, :, si] = contrib
                K[k, :, si] += contrib
        K[k] = _finish(K[k], y0, own, detectors, w)
        if keep_modes:
            Km[k] = _finish(Km[k], y0, own, detectors, w)
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, n_modes=M, y0=y0, K_modes=Km,
                n_quad=int(n_quad), source_centres_cm=[sp['zc'] for sp in specs],
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in detectors],
                definition=('plain modal sum of flowing.point_source_response per mode '
                            '(point source at the box cell centre), detector intervals by '
                            'Gauss-Legendre'),
                conventions=spectra.conventions())


# ---------------------------------------------------------------------------
# Green's functions: static-fuel closed forms and the FV route
# ---------------------------------------------------------------------------

def _static_params(medium: dict, precursors: list[dict]) -> dict:
    """The b1 (1-G) or b5 (2-G) parameters of a medium, ValueError when the
    medium lies outside their model (b5: chi_prompt (1, 0), one precursor
    family with chi (1, 0) and one beta, no upscatter)."""
    g = flowing._group_arrays(medium)
    G = g['G']
    if len(precursors) > 1:
        raise ValueError('static_fuel_green: the closed forms take at most one precursor '
                         'family')
    if precursors:
        betas, chis = flowing._precursor_arrays(precursors, G)
        beta_g, lam = betas[0], float(precursors[0]['lambda'])
    else:
        beta_g, lam, chis = np.zeros(G), 1.0, np.zeros((1, G))
    if G == 1:
        return dict(G=1, D=float(g['D'][0]), sigma_a=float(g['sigma_a'][0]),
                    nu_sigma_f=float(g['nu_sigma_f'][0]), beta=float(beta_g[0]), lam=lam,
                    v=float(g['v'][0]))
    if G != 2:
        raise ValueError(f'static_fuel_green: one or two groups, got G = {G}')
    S = g['scatter']
    if not (np.array_equal(g['chi_prompt'], [1.0, 0.0]) and S[0, 1] == 0
            and beta_g[0] == beta_g[1]
            and (not precursors or np.array_equal(chis[0], [1.0, 0.0]))):
        raise ValueError('static_fuel_green: the 2-G closed form (literature.b5_green_matrix) '
                         'needs chi_prompt = (1, 0), precursor chi = (1, 0), one beta for '
                         'both groups and no upscatter')
    return dict(G=2, D=g['D'].copy(), sigma_a=g['sigma_a'].copy(),
                nu_sigma_f=g['nu_sigma_f'].copy(), sigma_r=float(S[1, 0]),
                beta=float(beta_g[0]), lam=lam, v=g['v'].copy())


def _green_1d(q: dict, s, s0, omega: float, L: float, shift: np.ndarray) -> np.ndarray:
    """The D-form static-fuel 1-D Green's matrix (npts, G, G) on [0, L] with
    sigma_a,g + shift_g (b1_green centred, b5_green_matrix on [0, L])."""
    if q['G'] == 1:
        G = literature.b1_green(s-0.5*L, s0-0.5*L, omega, H=L, D=q['D'],
                                sigma_a=q['sigma_a']+float(shift[0]),
                                nu_sigma_f=q['nu_sigma_f'], beta=q['beta'], lam=q['lam'],
                                v=q['v'], form='D')
        return np.asarray(G, dtype=complex)[:, None, None]
    sa = q['sigma_a']+shift
    return np.asarray(literature.b5_green_matrix(
        s, s0, omega, H=L, D1=float(q['D'][0]), D2=float(q['D'][1]),
        nu_sigma_f1=float(q['nu_sigma_f'][0]), nu_sigma_f2=float(q['nu_sigma_f'][1]),
        sigma_a1=float(sa[0]), sigma_a2=float(sa[1]), sigma_r=q['sigma_r'], beta=q['beta'],
        lam=q['lam'], v1=float(q['v'][0]), v2=float(q['v'][1]), form='D'), dtype=complex)


def static_fuel_green(x, z, x0: float, z0: float, omega: float, *, width_cm: float,
                      height_cm: float, medium: dict, precursors: list[dict], n_modes,
                      route: str = 'transverse') -> np.ndarray:
    """The static-fuel (u = 0) 2-D Green's matrix of the rectangle [0, W] x
    [0, H], zero flux on every side, as the msrnoise response R[i, g, h] in
    group g at the point (x_i, z_i) to a unit point source in group h at
    (x0, z0) (R = -G_D, the D form of msrnoise.literature), by closed forms
    only: route 'transverse' sums n_modes transverse modes psi_p(x)
    psi_p(x0) G_z(z, z0) with the axial closed form in sigma_a,g + D_g
    B_p^2; route 'axial' sums n_modes axial modes chi_q(z) chi_q(z0) G_x(x,
    x0) (chi_q = sqrt(2/H) sin(q pi z/H)) with the same closed form in x
    and sigma_a,g + D_g (q pi/H)^2. G_z, G_x: literature.b1_green (1-G) or
    b5_green_matrix (2-G; its model: every fission neutron born fast, one
    family). The medium's u is not used (static fuel); x, z broadcast to
    the points; omega finite."""
    if route not in ROUTES:
        raise ValueError(f'route must be one of {ROUTES}, got {route!r}')
    W = _positive(width_cm, 'width_cm')
    H = _positive(height_cm, 'height_cm')
    q = _static_params(medium, precursors)
    x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, dtype=float)),
                               np.atleast_1d(np.asarray(z, dtype=float)))
    x, z = x.ravel(), z.ravel()
    x0, z0 = float(x0), float(z0)
    if np.any((x < 0) | (x > W)) or np.any((z < 0) | (z > H)) or not (0 <= x0 <= W) \
            or not (0 <= z0 <= H):
        raise ValueError('points and source must lie in the rectangle [0, W] x [0, H]')
    w = float(omega)
    if not np.isfinite(w):
        raise ValueError('omega must be finite')
    D = np.atleast_1d(q['D'])
    out = np.zeros((x.size, q['G'], q['G']), dtype=complex)
    for p in _mode_numbers(n_modes):
        if route == 'transverse':
            weight = psi(p, x, W)*float(psi(p, x0, W))
            Gm = _green_1d(q, z, z0, w, H, D*float(buckling2(p, W)))
        else:
            weight = (2.0/H)*np.sin(p*math.pi*z/H)*math.sin(p*math.pi*z0/H)
            Gm = _green_1d(q, x, x0, w, W, D*float(buckling2(p, H)))
        out += weight[:, None, None]*Gm
    return -out


def fv_green(width_cm: float, mesh: Mesh1D, medium: dict, precursors: list[dict],
             omega: float, loop_time_s: float | None, return_fraction: float, *, x, z,
             x0: float, z0: float, n_modes, left: str = 'zero_flux',
             right: str = 'zero_flux') -> dict:
    """The FV route of the 2-D Green's matrix: R[i, g, h] = sum_p psi_p(x_i)
    psi_p(x0) M_p[g, k_i, h, k0], M_p the noise_field.green_map of mode p
    (the medium with sigma_a,g + D_g B_p^2, as given: no criticality
    search; u > 0) for the unit-strength box in the cell k0 containing z0
    (the box is the 3-point point source at that cell's centre), read in the
    cells k_i containing z_i (flowing.cell_index). Returns response (npts,
    G, G), z_cells_cm (the cell centres of k_i), z0_cell_cm (the box cell
    centre), cells, source_cell."""
    W = _positive(width_cm, 'width_cm')
    x = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
    z = np.atleast_1d(np.asarray(z, dtype=float)).ravel()
    if x.shape != z.shape:
        raise ValueError('x and z must have the same number of points')
    if np.any((x < 0) | (x > W)) or not 0 <= float(x0) <= W:
        raise ValueError(f'x and x0 must lie in [0, {W:g}]')
    cells = np.array([flowing.cell_index(mesh, zi) for zi in z], dtype=int)
    k0 = flowing.cell_index(mesh, float(z0))
    g = flowing._group_arrays(medium)
    G = g['G']
    out = np.zeros((x.size, G, G), dtype=complex)
    for p in _mode_numbers(n_modes):
        sa = g['sigma_a']+g['D']*float(buckling2(p, W))
        med = dict(medium, sigma_a=_medium_value(sa, G))
        Mp = noise_field.green_map(mesh, med, precursors, float(omega), loop_time_s,
                                   return_fraction, left=left, right=right,
                                   source_cells=[k0])
        weight = psi(p, x, W)*float(psi(p, float(x0), W))
        out += weight[:, None, None]*np.transpose(Mp[..., 0][:, cells, :], (1, 0, 2))
    return dict(response=out, z_cells_cm=mesh.cell_centers[cells].copy(),
                z0_cell_cm=float(mesh.cell_centers[k0]), cells=cells, source_cell=int(k0))


# ---------------------------------------------------------------------------
# channel void: element kernel and space-resolved CSD
# ---------------------------------------------------------------------------

def _check_terms(terms) -> tuple:
    return noise_field._check_terms(terms)


def element_kernel(msys: ModalSystem, detectors, terms, transverse: Transverse,
                   omega: float, *, n_modes, kummer: bool = True) -> np.ndarray:
    """K_T (D, n) complex at omega: the response of each detector to the
    term set (noise_sim.Term with the uniform shape, noise_field.RemovalTerm;
    one unit) forcing in axial cell k alone, with the transverse shape
    (e.g. a channel window), per unit amplitude of the field p in that
    cell: K_T[d, k] = E_d N_d sum_p T_p,d sum_t c_p,t y_p,d^T b_t,k (the
    noise_field element kernel of each mode's axial system), with the
    Kummer local term per cell (kummer=True)."""
    return _element_kernel(msys, _check_detectors(detectors), _check_terms(terms),
                           _check_transverse(transverse, 'transverse'),
                           noise_sim._check_omega(omega), _mode_numbers(n_modes),
                           bool(kummer))[0]


def _element_kernel(msys, detectors, terms, transverse, w, P, kummer):
    G, n, C = msys.G, msys.n, msys.C
    W = msys.width_cm
    transverse.check(W)
    rows, y0, _ = _rows(msys, detectors)
    D = len(detectors)
    T = np.array([detector_factors(W, d, P) for d in detectors]).T            # (M, D)
    cs = [_is_cross_section(t) for t in terms]
    c = np.array([source_weights(W, transverse, P, cross_section=x) for x in cs]).T
    B = [_term_forcing(msys, t, None, w) for t in terms]
    Dg = flowing._group_arrays(msys.fundamental.medium)['D']
    B2 = buckling2(P, W)
    loc = []
    if kummer:
        for b in B:
            L = np.zeros((D, n), dtype=complex)
            for g in range(G):
                L += rows[:, g*n:(g+1)*n]*b[None, g*n:(g+1)*n]/Dg[g]
            loc.append(L)
    K = np.zeros((D, n), dtype=complex)
    be = 0.0
    for j, p in enumerate(P):
        Y, bej, _ = noise_field._adjoint(msys.axial_system(int(p)), rows, w)
        be = _worst(be, float(np.max(bej)))
        Kp = np.zeros((D, n), dtype=complex)
        for t_i, b in enumerate(B):
            e = (Y*b[:, None]).T.reshape(D, G+C, n).sum(axis=1)
            Kp += c[j, t_i]*e
            if kummer:
                Kp -= c[j, t_i]*loc[t_i]/B2[j]
        K += T[j][:, None]*Kp
    if kummer:
        for t_i, x in enumerate(cs):
            Sl = np.array([local_factor(W, d, transverse, cross_section=x) for d in detectors])
            K += Sl[:, None]*loc[t_i]
    for j, d in enumerate(detectors):
        if d.normalization == 'own':
            K[j] = K[j]/y0[j]
        if d.electronics is not None:
            K[j] = K[j]*d.electronics_factor(w)
    if not np.all(np.isfinite(K)):
        raise FloatingPointError(f'non-finite modal element kernel at omega = {w}')
    return K, be


def field_csd(msys: ModalSystem, detectors, terms, transverse: Transverse, covariance,
              omega_rad_s, *, n_modes, kummer: bool = True, noise_csd=None) -> dict:
    """Space-resolved detector CSD S_y[f, i, j] = E[Y_i conj(Y_j)] (one-sided
    per Hz) of a field p(z) on the transverse shape (the channel void:
    void_terms on a transverse window), of axial cell covariance Sigma_p
    (covariance: noise_field.local_white / propagating / explicit_covariance
    built on msys.fundamental):

        S_y = K_T Sigma_p K_T^H + S_e,

    K_T the modal element kernel (element_kernel). A rank-1 propagating
    covariance (l = inf) takes S_y = S_in m m^H, m = K_T w (rank1_factor;
    never K_T (w w^H) K_T^H); otherwise the Hermitian part of K_T Sigma_p
    K_T^H. noise_csd: optional (F, D, D) S_e (spectra.check_csd). The
    result passes spectra.check_csd (no clipping). Returns the
    noise_field.field_csd keys (f_hz, omega_rad_s, S_y, S_e, apsd,
    coherence, phase, the band flags, covariance, rank1_factor,
    rank1_level, propagating_unverified with propagating_verification (the
    rule of noise_field on the axial mesh), backward_error (F,), the
    definitions) and n_modes, kummer, transverse. Not returned:
    exact_route_checked (noise_field: (F,) bool, True where an exact-route
    check covers the call) and its record exact_route_verification
    (exact_route_record); no exact-route row covers a modal
    system."""
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_detectors(detectors)
    terms = _check_terms(terms)
    transverse = _check_transverse(transverse, 'transverse')
    P = _mode_numbers(n_modes)
    ax = msys.fundamental
    noise_field._check_covariance(covariance, ax)
    D, n = len(detectors), msys.n
    rank1 = isinstance(covariance, noise_field.PropagatingCovariance) and covariance.rank_one
    S = np.empty((omega.size, D, D), dtype=complex)
    m_all = np.empty((omega.size, D), dtype=complex) if rank1 else None
    be = np.empty(omega.size)
    for i, w in enumerate(omega):
        K, be[i] = _element_kernel(msys, detectors, terms, transverse, float(w), P,
                                   bool(kummer))
        if rank1:
            mvec = K@covariance.factor(w)
            m_all[i] = mvec
            S[i] = covariance.level*np.outer(mvec, mvec.conj())
        else:
            sig = covariance.matrix(w)
            if sig.shape != (n, n):
                raise ValueError(f'the covariance at omega = {w:g} is {sig.shape}, '
                                 f'not ({n}, {n})')
            Pm = (K@sig)@K.conj().T
            S[i] = 0.5*(Pm+Pm.conj().T)
    if noise_csd is not None:
        e = spectra.check_csd(noise_csd, 'detector noise CSD S_e')
        if e.shape != S.shape:
            raise ValueError(f'detector noise CSD must be {S.shape}, got {e.shape}')
        S = S+e
    S = spectra.check_csd(S, 'detector CSD S_y')
    s_e = np.zeros(S.shape, dtype=complex) if noise_csd is None else e.copy()
    flag, record = noise_field._propagating_flags(ax, terms, covariance, omega)
    lo, hi = msys.verified_band_rad_s
    unit = terms[0].unit
    return dict(f_hz=f_hz, omega_rad_s=omega, S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(),
                **spectra.band_flags(omega, msys.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                covariance=covariance.describe(), rank1_factor=m_all,
                rank1_level=(covariance.level if rank1 else None),
                propagating_unverified=flag, propagating_verification=record,
                backward_error=be, n_modes=int(P.size), kummer=bool(kummer),
                transverse=transverse.describe(), amplitude_unit=unit,
                amplitude_unit_text=noise_sim.UNIT_TEXT[unit],
                definition=('S_y = K_T Sigma_p K_T^H + S_e (rank 1: S_in m m^H + S_e, '
                            'm = K_T w); K_T[d, k] = E N sum_p T_p,d sum_t c_p,t '
                            'y_p,d^T b_t,k (Kummer local term per cell)'),
                terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=msys.describe())


# ---------------------------------------------------------------------------
# the 3-D cylinder (disk transverse section)
# ---------------------------------------------------------------------------

DISK_ZERO_JN_MAX = 1000           # zeros from scipy.special.jn_zeros; beyond: McMahon + Newton
                                  # (jn_zeros hangs sporadically at large counts: (56, 35000)
                                  # and (56, 40000) never return, (0, 400000) returns in
                                  # 1.4-3.9 s; beyond 1000 zeros McMahon + Newton reaches
                                  # order m = 424 and raises RuntimeError from m = 425)
DISK_SECTION_NR = 24              # radial Gauss-Legendre nodes of a channel-section rule
DISK_SECTION_NA = 48              # azimuthal nodes (24 mirror pairs; trapezoid in alpha)
DISK_SHAPE_KINDS = ('point', 'channel')
ARRAY_LABELS = ('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE')   # theta = 45 a degrees
_LOG_IK_CHECK = 1e-10             # recurrence log I_m, log K_m against scipy where finite


def _count(v, what: str, minimum: int = 1) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < minimum:
        raise ValueError(f'{what} must be an integer >= {minimum}, got {v!r}')
    return int(v)


def _reduce_deg(x) -> np.ndarray:
    """x - 360 round(x/360) (degrees, in [-180, 180]); odd in x bit for bit."""
    x = np.asarray(x, dtype=float)
    return x-360.0*np.round(x/360.0)


def _cos_sin_deg(x) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin of the angle x degrees, reduced first (mirror angles give
    the same cosine and the negated sine bit for bit)."""
    r = np.radians(_reduce_deg(x))
    return np.cos(r), np.sin(r)


def bessel_zeros(m, count) -> np.ndarray:
    """The first count positive zeros j_m,1 < j_m,2 < ... of J_m (integer
    m >= 0): scipy.special.jn_zeros for the first DISK_ZERO_JN_MAX (larger
    counts of jn_zeros can fail to return, sporadically), beyond them
    McMahon's expansion (four terms) refined by two Newton steps
    (RuntimeError when the first step exceeds 1e-6, the second 1e-9, or a
    gap between consecutive zeros is not positive or one of the last three
    gaps is not above 2.0; a gap near 2 pi, a skipped zero, passes the
    gap test; beyond DISK_ZERO_JN_MAX zeros this reaches m <= 424 and
    raises from m = 425)."""
    m = _count(m, 'Bessel order m', 0)
    count = _count(count, 'count')
    k1 = min(count, DISK_ZERO_JN_MAX)
    z = np.asarray(jn_zeros(m, k1), dtype=float)
    if count > k1:
        n = np.arange(k1+1, count+1, dtype=float)
        beta = (n+0.5*m-0.25)*math.pi
        mu = 4.0*m*m
        e = 8.0*beta
        x = (beta-(mu-1.0)/e-4.0*(mu-1.0)*(7.0*mu-31.0)/(3.0*e**3)
             - 32.0*(mu-1.0)*(83.0*mu**2-982.0*mu+3779.0)/(15.0*e**5)
             - 64.0*(mu-1.0)*(6949.0*mu**3-153855.0*mu**2+1585743.0*mu-6277237.0)
             / (105.0*e**7))
        for limit in (1e-6, 1e-9):
            jm = jv(m, x)
            step = jm/((m/x)*jm-jv(m+1, x))            # J_m/J_m'
            if not (np.all(np.isfinite(step)) and np.max(np.abs(step)) < limit):
                raise RuntimeError(f'bessel_zeros: Newton step {np.max(np.abs(step))!r} above '
                                   f'{limit} (m = {m})')
            x = x-step
        z = np.concatenate([z, x])
    gaps = np.diff(z)
    if z.size > 1 and not (np.all(gaps > 0) and np.all(gaps[-min(gaps.size, 3):] > 2.0)):
        raise RuntimeError(f'bessel_zeros: zeros of J_{m} not increasing as expected')
    return z


def disk_norm(m, j, radius_cm: float) -> np.ndarray:
    """N_mn: 1/(sqrt(pi) R |J_1(j)|) for m = 0, sqrt(2/pi)/(R |J_{m+1}(j)|)
    for m >= 1 (m and j broadcast; j zeros of J_m)."""
    R = _positive(radius_cm, 'radius_cm')
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    a = np.abs(jv(m+1, j))
    return np.where(m == 0, 1.0/(math.sqrt(math.pi)*R*a), math.sqrt(2.0/math.pi)/(R*a))


def disk_modes(j_cut: float) -> dict:
    """Every pair (m, n) with j_mn < j_cut, in ascending j (no two equal:
    J_m and J_m' share no positive zero): m, n (int arrays), j, the pair
    count n_pairs and the function count n_functions (cos and sin of m >= 1
    counted apart)."""
    c = _positive(j_cut, 'j_cut')
    ms, ns, js = [], [], []
    m = 0
    while True:
        nt = max(2, int((c-0.5*m)/math.pi)+3)
        z = np.asarray(jn_zeros(m, nt), dtype=float)
        while z[-1] < c:
            nt *= 2
            z = np.asarray(jn_zeros(m, nt), dtype=float)
        z = z[z < c]
        if not z.size:
            break
        ms.append(np.full(z.size, m))
        ns.append(np.arange(1, z.size+1))
        js.append(z)
        m += 1
    if not js:
        raise ValueError(f'no disk mode below j_cut = {c} (j_01 = 2.405)')
    m_a, n_a, j_a = (np.concatenate(v) for v in (ms, ns, js))
    order = np.argsort(j_a, kind='stable')
    m_a, n_a, j_a = m_a[order], n_a[order], j_a[order]
    return dict(m=m_a.astype(int), n=n_a.astype(int), j=j_a, j_cut=c, n_pairs=int(j_a.size),
                n_functions=int(np.sum(np.where(m_a == 0, 1, 2))))


def _disk_pairs(n_modes) -> dict:
    """The first n_modes pairs in ascending j (= every pair below a cut in
    (j_last, j_next]), with j_next the next zero."""
    M = _mode_numbers(n_modes).size
    c = math.sqrt(8.0*M)+8.0
    tab = disk_modes(c)
    while tab['n_pairs'] <= M:
        c *= 1.25
        tab = disk_modes(c)
    m, n, j = tab['m'][:M], tab['n'][:M], tab['j'][:M]
    return dict(m=m, n=n, j=j, n_pairs=M, n_functions=int(np.sum(np.where(m == 0, 1, 2))),
                j_last=float(j[-1]), j_next=float(tab['j'][M]))


def disk_psi(m, j, r_cm, theta_deg, radius_cm: float, kind: str = 'cos') -> np.ndarray:
    """psi_mn,cos or psi_mn,sin at (r, theta) (m, j, r and theta broadcast;
    kind 'sin' needs m >= 1)."""
    R = _positive(radius_cm, 'radius_cm')
    if kind not in ('cos', 'sin'):
        raise ValueError(f"kind must be 'cos' or 'sin', got {kind!r}")
    m = np.asarray(m)
    if kind == 'sin' and np.any(m == 0):
        raise ValueError('psi_mn,sin needs m >= 1')
    j = np.asarray(j, dtype=float)
    r = np.asarray(r_cm, dtype=float)
    c, s = _cos_sin_deg(m*np.asarray(theta_deg, dtype=float))
    return disk_norm(m, j, R)*jv(m, j*r/R)*(c if kind == 'cos' else s)


@dataclass(frozen=True, eq=False)
class DiskShape:
    """Transverse shape on the disk: kind 'point' (r_cm, theta_deg) or
    'channel' (a disk section of radius radius_cm about (r_cm, theta_deg);
    the indicator of the section; for a source its density 1 inside).
    Build with disk_point or disk_channel; checked against R when used."""
    kind: str
    r_cm: float
    theta_deg: float = 0.0
    radius_cm: float | None = None

    def __post_init__(self):
        if self.kind not in DISK_SHAPE_KINDS:
            raise ValueError(f'disk shape kind must be one of {DISK_SHAPE_KINDS}, '
                             f'got {self.kind!r}')
        r = _real(self.r_cm, 'disk shape r_cm')
        if r < 0:
            raise ValueError(f'disk shape r = {r} cm must be >= 0')
        object.__setattr__(self, 'r_cm', r)
        object.__setattr__(self, 'theta_deg', _real(self.theta_deg, 'disk shape theta_deg'))
        if self.kind == 'channel':
            object.__setattr__(self, 'radius_cm',
                               _positive(self.radius_cm, 'channel radius_cm'))
        elif self.radius_cm is not None:
            raise ValueError('a disk point takes no radius_cm')

    def check(self, radius_cm: float) -> None:
        """ValueError unless the shape lies in the disk r <= R."""
        R = float(radius_cm)
        extent = self.r_cm+(self.radius_cm or 0.0)
        if extent > R:
            raise ValueError(f'disk {self.kind} at r = {self.r_cm} cm (extent {extent} cm) '
                             f'outside the disk R = {R:g} cm')

    @property
    def z0(self) -> complex:
        c, s = _cos_sin_deg(self.theta_deg)
        return complex(self.r_cm*float(c), self.r_cm*float(s))

    def describe(self) -> dict:
        d = dict(kind=self.kind, r_cm=self.r_cm, theta_deg=self.theta_deg)
        if self.kind == 'channel':
            d['radius_cm'] = self.radius_cm
        return d


def disk_point(r_cm: float, theta_deg: float = 0.0) -> DiskShape:
    return DiskShape('point', r_cm, theta_deg)


def disk_channel(r_cm: float, theta_deg: float, radius_cm: float) -> DiskShape:
    return DiskShape('channel', r_cm, theta_deg, radius_cm)


def _check_disk_shape(s, what: str) -> DiskShape:
    if not isinstance(s, DiskShape):
        raise ValueError(f'{what} must be a modal.DiskShape (disk_point, disk_channel)')
    return s


def _section_rule(shape: DiskShape):
    """The channel section's polar rule in two mirror halves about the line
    theta = theta0: (x_plus, y_plus, x_minus, y_minus, weights), every
    array (NR*NA/2,); int f dA = sum w (f(+) + f(-)). Radial Gauss-Legendre
    (DISK_SECTION_NR nodes, weight rho), azimuthal trapezoid at alpha =
    pi(2k + 1)/NA (DISK_SECTION_NA nodes)."""
    a = shape.radius_cm
    rho, wr = _gl(0.0, a, DISK_SECTION_NR)
    half = DISK_SECTION_NA//2
    al = math.pi*(2.0*np.arange(half)+1.0)/DISK_SECTION_NA
    R_, A_ = np.meshgrid(rho, al, indexing='ij')
    W = (wr*rho)[:, None]*np.full(half, 2.0*math.pi/DISK_SECTION_NA)[None, :]
    dx, dy = (R_*np.cos(A_)).ravel(), (R_*np.sin(A_)).ravel()
    c0, s0 = (float(v) for v in _cos_sin_deg(shape.theta_deg))
    xc, yc = shape.r_cm*c0, shape.r_cm*s0
    xp, yp = xc+c0*dx-s0*dy, yc+s0*dx+c0*dy
    xm, ym = xc+c0*dx+s0*dy, yc+s0*dx-c0*dy
    return xp, yp, xm, ym, W.ravel()


def _polar(x, y) -> tuple[np.ndarray, np.ndarray]:
    """(r, theta degrees) of the points (x, y); theta odd in y bit for bit."""
    return np.hypot(x, y), np.degrees(np.arctan2(y, x))


def _jinc(x) -> np.ndarray:
    """2 J_1(x)/x, 1 at x = 0 (series for |x| < 1e-3)."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-3
    xs = np.where(small, 1.0, x)
    x2 = x*x
    return np.where(small, 1.0-x2/8.0+x2*x2/192.0, 2.0*jv(1, xs)/xs)


def _psi01(r, radius_cm: float, j01: float) -> np.ndarray:
    return disk_norm(0, j01, radius_cm)*jv(0, j01*np.asarray(r, dtype=float)/radius_cm)


J01 = float(jn_zeros(0, 1)[0])


def disk_source_weights(radius_cm: float, shape: DiskShape, m, j, *,
                        cross_section: bool) -> tuple[np.ndarray, np.ndarray]:
    """(c_cos, c_sin) (real, per pair) of a transverse disk shape f: int
    psi_mn psi_01 f dA for a cross-section term (forcing ~ phi0 = psi_01
    phi0_z) or int psi_mn f dA for an external source. External: a point
    gives psi_mn(r0, theta0); a channel section pi a^2 psi_mn(r0, theta0)
    2 J_1(j a/R)/(j a/R) (Graf's addition theorem, exact). Cross-section:
    a point psi_mn(r0) psi_01(r0); a channel section by the mirror-
    symmetric polar rule (_section_rule). c_sin = 0 for m = 0."""
    R = _positive(radius_cm, 'radius_cm')
    shape = _check_disk_shape(shape, 'disk shape')
    shape.check(R)
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    N = disk_norm(m, j, R)
    if shape.kind == 'point' or not cross_section:
        c, s = _cos_sin_deg(m*shape.theta_deg)
        v = N*jv(m, j*shape.r_cm/R)
        if cross_section:
            v = v*float(_psi01(shape.r_cm, R, J01))
        elif shape.kind == 'channel':
            a = shape.radius_cm
            v = v*(math.pi*a*a)*_jinc(j*a/R)
        return v*c, np.where(m == 0, 0.0, v*s)
    xp, yp, xm, ym, w = _section_rule(shape)
    rp, tp = _polar(xp, yp)
    rm, tm = _polar(xm, ym)
    gp, gm = w*_psi01(rp, R, J01), w*_psi01(rm, R, J01)
    m, j = np.broadcast_arrays(m, j)
    N = np.broadcast_to(N, m.shape)
    cc = np.empty(m.shape)
    cs = np.empty(m.shape)
    mf, jf = m.ravel(), j.ravel()
    ccf, csf, Nf = cc.reshape(-1), cs.reshape(-1), N.ravel()
    for mm in np.unique(mf):
        sel = np.flatnonzero(mf == mm)
        mm = int(mm)
        cp_, sp_ = _cos_sin_deg(mm*tp)
        cm_, sm_ = _cos_sin_deg(mm*tm)
        js = jf[sel][:, None]
        ap, am = jv(mm, js*rp[None, :]/R), jv(mm, js*rm[None, :]/R)
        ccf[sel] = Nf[sel]*np.sum(gp*ap*cp_+gm*am*cm_, axis=1)
        csf[sel] = 0.0 if mm == 0 else Nf[sel]*np.sum(gp*ap*sp_+gm*am*sm_, axis=1)
    return cc, cs


@dataclass(frozen=True, eq=False)
class DiskPatchDetector:
    """Ex-core detector on the cylinder: the outward neutron current through
    the lateral patch of r = R at azimuth theta_deg (centre; theta = 0 is
    East), width_deg wide, z in [z_lo_cm, z_hi_cm], integrated over the
    patch: y = sum_g w_g int int (-D_g d_r delta phi_g) R dtheta dz. Group
    weights (None: group 0 for one group, required for G >= 2),
    normalization ('absolute' | 'own'), electronics as noise_sim.Detector."""
    name: str
    theta_deg: float
    width_deg: float
    z_lo_cm: float
    z_hi_cm: float
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        object.__setattr__(self, 'theta_deg', _real(self.theta_deg,
                                                    f'patch {self.name!r} theta_deg'))
        w = _positive(self.width_deg, f'patch {self.name!r} width_deg')
        if w > 360.0:
            raise ValueError(f'patch {self.name!r}: width_deg = {w} exceeds 360')
        object.__setattr__(self, 'width_deg', w)
        lo = _real(self.z_lo_cm, f'patch {self.name!r} z_lo_cm')
        hi = _real(self.z_hi_cm, f'patch {self.name!r} z_hi_cm')
        if not 0 <= lo < hi:
            raise ValueError(f'patch {self.name!r}: needs 0 <= z_lo < z_hi')
        object.__setattr__(self, 'z_lo_cm', lo)
        object.__setattr__(self, 'z_hi_cm', hi)
        if self.normalization not in noise_sim.NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {noise_sim.NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', noise_sim._electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups', noise_sim._groups_spec(
                self.groups, f'detector {self.name!r}'))

    def arc_deg(self) -> tuple[float, float]:
        """(theta_1, theta_2) = theta -+ width/2 (degrees, centre reduced)."""
        c = float(_reduce_deg(self.theta_deg))
        return c-0.5*self.width_deg, c+0.5*self.width_deg

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return noise_sim._weights(self.groups, G, f'detector {self.name!r}')

    def electronics_factor(self, omega) -> np.ndarray:
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return noise_sim.detector_mod.electronics_response(w, **self.electronics)

    def unit(self) -> str:
        u = ('outward current through the lateral patch (integrated over the patch), per '
             'unit production normalization of phi0_z' if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same current of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, dsys=None) -> dict:
        d = dict(name=self.name, kind='disk_patch', theta_deg=self.theta_deg,
                 width_deg=self.width_deg, z_lo_cm=self.z_lo_cm, z_hi_cm=self.z_hi_cm,
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int) else list(self.groups)),
                 normalization=self.normalization,
                 electronics=None if self.electronics is None else dict(self.electronics),
                 functional=('sum_g w_g int int (-D_g d_r delta phi_g) R dtheta dz over '
                             'the patch of r = R'),
                 unit=self.unit())
        if dsys is not None:
            d['y0'] = float(disk_static_readings(dsys, [self])[0])
        return d


@dataclass(frozen=True, eq=False)
class DiskInCoreDetector:
    """In-core detector on the cylinder: the mean of the flux
    over the axial window [z_lo_cm, z_hi_cm] at the transverse point (r_cm,
    theta_deg), or over the section of radius section_radius_cm about it,
    y = sum_g w_g mean_window mean_section delta phi_g (no D). Transverse
    factor psi_mn(r_d, theta_d), times 2 J_1(j a/R)/(j a/R) for a section
    (Graf, exact); axial row w_g x overlap/length. Group weights (None:
    group 0 for one group, required for G >= 2), normalization ('absolute'
    | 'own'), electronics as noise_sim.Detector. The point (or section)
    must lie in the disk (checked when used)."""
    name: str
    r_cm: float
    theta_deg: float
    z_lo_cm: float
    z_hi_cm: float
    _: KW_ONLY
    section_radius_cm: float | None = None
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        r = _real(self.r_cm, f'in-core detector {self.name!r} r_cm')
        if r < 0:
            raise ValueError(f'in-core detector {self.name!r}: r = {r} cm must be >= 0')
        object.__setattr__(self, 'r_cm', r)
        object.__setattr__(self, 'theta_deg', _real(self.theta_deg,
                                                    f'in-core detector {self.name!r} theta_deg'))
        lo = _real(self.z_lo_cm, f'in-core detector {self.name!r} z_lo_cm')
        hi = _real(self.z_hi_cm, f'in-core detector {self.name!r} z_hi_cm')
        if not 0 <= lo < hi:
            raise ValueError(f'in-core detector {self.name!r}: needs 0 <= z_lo < z_hi')
        object.__setattr__(self, 'z_lo_cm', lo)
        object.__setattr__(self, 'z_hi_cm', hi)
        if self.section_radius_cm is not None:
            object.__setattr__(self, 'section_radius_cm', _positive(
                self.section_radius_cm, f'in-core detector {self.name!r} section_radius_cm'))
        if self.normalization not in noise_sim.NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {noise_sim.NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', noise_sim._electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups', noise_sim._groups_spec(
                self.groups, f'detector {self.name!r}'))

    @property
    def z0(self) -> complex:
        """The transverse position x + i y (cm)."""
        c, s = _cos_sin_deg(self.theta_deg)
        return complex(self.r_cm*float(c), self.r_cm*float(s))

    @property
    def shape(self) -> DiskShape:
        """The transverse support as a DiskShape (point or channel section)."""
        if self.section_radius_cm is None:
            return disk_point(self.r_cm, self.theta_deg)
        return disk_channel(self.r_cm, self.theta_deg, self.section_radius_cm)

    def check(self, radius_cm: float) -> None:
        """ValueError unless the point (or section) lies in the disk r <= R."""
        R = float(radius_cm)
        extent = self.r_cm+(self.section_radius_cm or 0.0)
        if extent > R:
            raise ValueError(f'in-core detector {self.name!r} at r = {self.r_cm} cm (extent '
                             f'{extent} cm) outside the disk R = {R:g} cm')

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return noise_sim._weights(self.groups, G, f'detector {self.name!r}')

    def electronics_factor(self, omega) -> np.ndarray:
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return noise_sim.detector_mod.electronics_response(w, **self.electronics)

    def unit(self) -> str:
        u = ('mean flux over the window and the point (or section), per unit production '
             'normalization of phi0_z' if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same mean of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, dsys=None) -> dict:
        d = dict(name=self.name, kind='disk_incore', r_cm=self.r_cm, theta_deg=self.theta_deg,
                 section_radius_cm=self.section_radius_cm, z_lo_cm=self.z_lo_cm,
                 z_hi_cm=self.z_hi_cm,
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int) else list(self.groups)),
                 normalization=self.normalization,
                 electronics=None if self.electronics is None else dict(self.electronics),
                 functional=('sum_g w_g mean over [z_lo, z_hi] and the point (or section) of '
                             'delta phi_g'),
                 unit=self.unit())
        if dsys is not None:
            d['y0'] = float(disk_static_readings(dsys, [self])[0])
        return d


@dataclass(frozen=True, eq=False)
class DiskStandoffDetector:
    """Ex-core point detector at a standoff:
    the scalar flux at P = ((R + h) cos theta_d, (R + h) sin theta_d, z_d) in
    vacuum from the outward current of the zero-flux wall leaving as a
    Lambertian partial current (angular flux J/pi; no return current, no
    structure): y = sum_g w_g int_vis K J_g dA, K = n.(P - x)/(pi |P - x|^3),
    J_g = -D_g d_r delta phi_g at r = R, dA = R dalpha dzeta, the visible wall
    |alpha| < Delta = arccos(R/(R + h)), every z in [0, H]. Group weights
    (None: group 0 for one group, required for G >= 2), normalization
    ('absolute' | 'own'), electronics as noise_sim.Detector; 0 <= z_cm <= H
    checked when used."""
    name: str
    theta_deg: float
    z_cm: float
    standoff_cm: float
    _: KW_ONLY
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        object.__setattr__(self, 'theta_deg', _real(self.theta_deg,
                                                    f'standoff detector {self.name!r} theta_deg'))
        z = _real(self.z_cm, f'standoff detector {self.name!r} z_cm')
        if z < 0:
            raise ValueError(f'standoff detector {self.name!r}: z = {z} cm must be >= 0')
        object.__setattr__(self, 'z_cm', z)
        object.__setattr__(self, 'standoff_cm', _positive(
            self.standoff_cm, f'standoff detector {self.name!r} standoff_cm'))
        if self.normalization not in noise_sim.NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {noise_sim.NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', noise_sim._electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups', noise_sim._groups_spec(
                self.groups, f'detector {self.name!r}'))

    def half_angle_rad(self, radius_cm: float) -> float:
        """Delta = arccos(R/(R + h)) in radians, as 2 arcsin(sqrt(h/(2 (R + h))))
        (no cancellation for small h)."""
        R = _positive(radius_cm, 'radius_cm')
        h = self.standoff_cm
        return 2.0*math.asin(math.sqrt(h/(2.0*(R+h))))

    def half_angle_deg(self, radius_cm: float) -> float:
        """Delta = arccos(R/(R + h)) in degrees: the half-angle of the visible wall."""
        return math.degrees(self.half_angle_rad(radius_cm))

    def check(self, height_cm: float) -> None:
        """ValueError unless 0 <= z_cm <= H."""
        if not 0.0 <= self.z_cm <= float(height_cm):
            raise ValueError(f'standoff detector {self.name!r}: z = {self.z_cm} cm outside '
                             f'[0, {float(height_cm):g}]')

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return noise_sim._weights(self.groups, G, f'detector {self.name!r}')

    def electronics_factor(self, omega) -> np.ndarray:
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return noise_sim.detector_mod.electronics_response(w, **self.electronics)

    def unit(self) -> str:
        u = ('scalar flux at the standoff point P per unit production normalization of phi0_z'
             if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same flux of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, dsys=None) -> dict:
        d = dict(name=self.name, kind='disk_standoff', theta_deg=self.theta_deg, z_cm=self.z_cm,
                 standoff_cm=self.standoff_cm,
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int) else list(self.groups)),
                 normalization=self.normalization,
                 electronics=None if self.electronics is None else dict(self.electronics),
                 functional=('sum_g w_g int_vis n.(P - x)/(pi |P - x|^3) J_g dA, J_g = -D_g d_r '
                             'delta phi_g at r = R (Lambertian partial current into vacuum)'),
                 unit=self.unit())
        if dsys is not None:
            d['half_angle_deg'] = self.half_angle_deg(dsys.radius_cm)
            d['y0'] = float(disk_static_readings(dsys, [self])[0])
        return d


DISK_DETECTOR_TYPES = (DiskPatchDetector, DiskInCoreDetector, DiskStandoffDetector)


def memo_array(height_cm: float, *, groups=None, normalization: str = 'absolute',
               electronics: dict | None = None, width_deg: float = 15.0,
               window_cm: float = 5.0, prefix: str = '') -> tuple:
    """An ex-core array of 48 patches: 8 azimuths theta_a = 45 a
    degrees, a = 0..7 (labels E, NE, N, NW, W, SW, S, SE; theta = 0 East,
    the down-comer side, increasing counterclockwise), patches width_deg
    wide, and 6 axial windows window_cm long centred at z_k = H(2k - 1)/12,
    k = 1..6: 48 DiskPatchDetector named f'{prefix}{label}_z{k}', ordered
    by azimuth, then k."""
    H = _positive(height_cm, 'height_cm')
    h = 0.5*_positive(window_cm, 'window_cm')
    out = []
    for a, label in enumerate(ARRAY_LABELS):
        for k in range(1, 7):
            zc = H*(2*k-1)/12.0
            out.append(DiskPatchDetector(f'{prefix}{label}_z{k}', 45.0*a, width_deg,
                                         zc-h, zc+h, groups=groups,
                                         normalization=normalization,
                                         electronics=electronics))
    return tuple(out)


def ring_array(height_cm: float, n_azimuth: int, n_axial: int, *, theta0_deg: float = 0.0,
               width_deg: float = 15.0, window_cm: float = 5.0, groups=None,
               normalization: str = 'absolute', electronics: dict | None = None,
               prefix: str = '') -> tuple:
    """The ring array RA(n_azimuth, n_axial): patches at theta_a
    = theta0_deg + 360 a/n_azimuth degrees (a = 0..n_azimuth - 1; theta = 0
    East), width_deg wide, and n_axial axial windows window_cm long centred
    at z_k = H(2k - 1)/(2 n_axial), k = 1..n_axial: DiskPatchDetector named
    f'{prefix}a{a}_z{k}', ordered by azimuth, then k (the order of
    ring_harmonics). ring_array(H, 8, 6) is memo_array(H) but for the
    names. ValueError when patches overlap (width_deg > 360/n_azimuth) or
    windows do (window_cm > H/n_axial); touching ones are accepted."""
    H = _positive(height_cm, 'height_cm')
    na = _count(n_azimuth, 'n_azimuth')
    nx = _count(n_axial, 'n_axial')
    t0 = _real(theta0_deg, 'theta0_deg')
    w = _positive(width_deg, 'width_deg')
    win = _positive(window_cm, 'window_cm')
    if w > 360.0/na:
        raise ValueError(f'ring_array: patches {w:g} deg wide overlap at {na} azimuths '
                         f'(at most 360/n_azimuth = {360.0/na:g} deg)')
    if win > H/nx:
        raise ValueError(f'ring_array: windows {win:g} cm long overlap at {nx} heights '
                         f'(at most H/n_axial = {H/nx:g} cm)')
    h = 0.5*win
    out = []
    for a in range(na):
        th = t0+360.0*a/na
        for k in range(1, nx+1):
            zc = H*(2*k-1)/(2.0*nx)
            out.append(DiskPatchDetector(f'{prefix}a{a}_z{k}', th, w, zc-h, zc+h,
                                         groups=groups, normalization=normalization,
                                         electronics=electronics))
    return tuple(out)


def standoff_array(height_cm: float, n_azimuth: int, n_axial: int, standoff_cm: float, *,
                   theta0_deg: float = 0.0, groups=None, normalization: str = 'absolute',
                   electronics: dict | None = None, prefix: str = '') -> tuple:
    """The standoff array SA(n_azimuth, n_axial, h):
    point detectors at theta_a = theta0_deg + 360 a/n_azimuth degrees and
    z_k = H(2k - 1)/(2 n_axial), at the standoff h = standoff_cm outside r =
    R: DiskStandoffDetector named f'{prefix}a{a}_z{k}', ordered by azimuth,
    then k (ring_harmonics' order)."""
    H = _positive(height_cm, 'height_cm')
    na = _count(n_azimuth, 'n_azimuth')
    nx = _count(n_axial, 'n_axial')
    t0 = _real(theta0_deg, 'theta0_deg')
    h = _positive(standoff_cm, 'standoff_cm')
    out = []
    for a in range(na):
        th = t0+360.0*a/na
        for k in range(1, nx+1):
            out.append(DiskStandoffDetector(f'{prefix}a{a}_z{k}', th, H*(2*k-1)/(2.0*nx), h,
                                            groups=groups, normalization=normalization,
                                            electronics=electronics))
    return tuple(out)


def ring_harmonic_matrix(n_azimuth: int, n_axial: int) -> np.ndarray:
    """U = F kron I_{n_axial} (D x D, D = n_azimuth n_axial, unitary): the
    azimuthal DFT of a ring array in ring_array's order (azimuth a, then k),
    F[l, a] = n_azimuth^(-1/2) exp(-2 pi i a l/n_azimuth), so that the
    harmonic Y_(l,k) = sum_a F[l, a] Y_(a,k); rows in the order
    (l, k), l = 0..n_azimuth - 1. Angles 360 (a l mod N)/N degrees through
    the reduced cosine and sine."""
    na = _count(n_azimuth, 'n_azimuth')
    nx = _count(n_axial, 'n_axial')
    a = np.arange(na)
    k = np.mod(np.outer(a, a), na)
    c, s = _cos_sin_deg(360.0*k/na)
    F = (c-1j*s)/math.sqrt(na)
    return np.kron(F, np.eye(nx))


def ring_harmonics(values, n_azimuth: int, n_axial: int, *, axis, inverse: bool = False):
    """The azimuthal harmonics of ring-array data, detectors in
    ring_array's order: axis an int, U applied along that axis of a kernel
    (Y_h = sum_d U[h, d] Y_d, e.g. K[f, detector, source] with axis=1);
    axis a pair (i, j), U S U^H on those two axes of a CSD (e.g. S[f, i,
    j] with axis=(1, 2)). inverse=True applies U^H (and U^H S U). U:
    ring_harmonic_matrix(n_azimuth, n_axial)."""
    v = np.asarray(values)
    if not np.all(np.isfinite(v)):
        raise ValueError('ring_harmonics: values must be finite')
    U = ring_harmonic_matrix(n_azimuth, n_axial)
    D = U.shape[0]
    M = U.conj().T if inverse else U

    def norm_axis(ax) -> int:
        if not (isinstance(ax, (int, np.integer)) and not isinstance(ax, (bool, np.bool_))
                and -v.ndim <= ax < v.ndim):
            raise ValueError(f'ring_harmonics: axis {ax!r} is not an axis of the values')
        ax = int(ax) % v.ndim
        if v.shape[ax] != D:
            raise ValueError(f'ring_harmonics: axis {ax} has length {v.shape[ax]}, not '
                             f'n_azimuth n_axial = {D}')
        return ax

    def along(x, ax, mat):
        return np.moveaxis(np.moveaxis(x, ax, -1)@mat.T, -1, ax)

    if isinstance(axis, (tuple, list)):
        if len(axis) != 2:
            raise ValueError('ring_harmonics: a CSD takes axis=(i, j), two axes')
        i, j = norm_axis(axis[0]), norm_axis(axis[1])
        if i == j:
            raise ValueError('ring_harmonics: the two CSD axes must differ')
        return along(along(v, j, M.conj()), i, M)
    return along(v, norm_axis(axis), M)


def _check_disk_detectors(detectors) -> tuple:
    try:
        detectors = tuple(detectors)
    except TypeError:
        raise ValueError('detectors must be a sequence of modal.DiskPatchDetector, '
                         'modal.DiskInCoreDetector or modal.DiskStandoffDetector') from None
    if not detectors or not all(isinstance(d, DISK_DETECTOR_TYPES) for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of modal.DiskPatchDetector, '
                         'modal.DiskInCoreDetector or modal.DiskStandoffDetector')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    return detectors


def disk_patch_factors(radius_cm: float, detector: DiskPatchDetector, m,
                       j) -> tuple[np.ndarray, np.ndarray]:
    """(T_cos, T_sin) of a patch: -d_r psi_mn(R) R integrated over the arc,
    N_mn j_mn J_{m+1}(j_mn) int {cos, sin}(m theta) dtheta, the arc
    integrals 2 {cos, sin}(m theta_a) sin(m w/2)/m (w for m = 0, cos); D_g
    and the axial integral are in the axial row."""
    R = _positive(radius_cm, 'radius_cm')
    if not isinstance(detector, DiskPatchDetector):
        raise ValueError('detector must be a modal.DiskPatchDetector')
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    amp = disk_norm(m, j, R)*j*jv(m+1, j)
    ca, sa = _cos_sin_deg(m*detector.theta_deg)
    _, sh = _cos_sin_deg(0.5*m*detector.width_deg)
    mm = np.where(m == 0, 1, m)
    w = math.radians(detector.width_deg)
    ic = np.where(m == 0, w, 2.0*ca*sh/mm)
    is_ = np.where(m == 0, 0.0, 2.0*sa*sh/mm)
    return amp*ic, amp*is_


def disk_incore_factors(radius_cm: float, detector: DiskInCoreDetector, m,
                        j) -> tuple[np.ndarray, np.ndarray]:
    """(T_cos, T_sin) of an in-core detector: its transverse mean of
    psi_mn,cos and psi_mn,sin, N_mn J_m(j r_d/R) {cos, sin}(m theta_d) at a
    point, times 2 J_1(j a/R)/(j a/R) over a section of radius a (Graf's
    addition theorem, exact); T_sin = 0 for m = 0. The window mean is in
    the axial row."""
    R = _positive(radius_cm, 'radius_cm')
    if not isinstance(detector, DiskInCoreDetector):
        raise ValueError('detector must be a modal.DiskInCoreDetector')
    detector.check(R)
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    c, s = _cos_sin_deg(m*detector.theta_deg)
    v = disk_norm(m, j, R)*jv(m, j*detector.r_cm/R)
    if detector.section_radius_cm is not None:
        v = v*_jinc(j*detector.section_radius_cm/R)
    return v*c, np.where(m == 0, 0.0, v*s)


def _disk_detector_factors(radius_cm: float, detector, m, j) -> tuple[np.ndarray, np.ndarray]:
    """(T_cos, T_sin) of a patch (disk_patch_factors), an in-core
    detector (disk_incore_factors) or a standoff detector
    (disk_standoff_factors)."""
    if isinstance(detector, DiskInCoreDetector):
        return disk_incore_factors(radius_cm, detector, m, j)
    if isinstance(detector, DiskStandoffDetector):
        return disk_standoff_factors(radius_cm, detector, m, j)
    return disk_patch_factors(radius_cm, detector, m, j)


def _mlog(rho, a: float) -> np.ndarray:
    """The mean of -ln|x - x'| over x in the disk |x - c| < a, at rho = |x' -
    c| (the logarithmic potential of a uniform disk, mean-value property):
    -ln rho for rho >= a, -(ln a - (a^2 - rho^2)/(2 a^2)) inside; a = 0:
    -ln rho (rho > 0)."""
    rho = np.asarray(rho, dtype=float)
    if a == 0.0:
        return -np.log(rho)
    inside = rho < a
    out = -np.log(np.where(inside, a, rho))
    return np.where(inside, -(math.log(a)-(a*a-rho*rho)/(2.0*a*a)), out)


def _gbar(radius_cm: float, centre: complex, a: float, x, y) -> np.ndarray:
    """The mean over the section |x - centre| < a (a = 0: the point) of the
    disk's Dirichlet Green's function of -Laplacian, G(x, x') = (1/2 pi)
    ln(|R^2 - x conj(x')|/(R |x - x'|)), at the points x' = x + i y: (1/2
    pi)[_mlog(|x' - centre|, a) + ln(|R^2 - centre conj(x')|/R)] (the image
    term is harmonic in x on the disk: its mean is its centre value)."""
    R = float(radius_cm)
    zp = np.asarray(x, dtype=float)+1j*np.asarray(y, dtype=float)
    img = np.log(np.abs(R*R-centre*np.conj(zp))/R)
    return (_mlog(np.abs(zp-centre), a)+img)/(2.0*math.pi)


def _disk_local_factor_incore(R: float, detector: DiskInCoreDetector, shape: DiskShape,
                              cross_section: bool) -> float:
    """S(d, t) of an in-core detector in closed form: the detector's mean
    of int G(x, x') g(x') dA' (g = f psi_01 or f), _gbar per source point:
    a point source g(x0) Gbar(x0) (a point detector refuses its own
    transverse position); an external channel section pi b^2 Gbar at its
    centre (mean-value property; exact when the detector is a point or the
    two sections are disjoint), else the section rule; a cross-section
    channel term by the section rule, with psi_01 at the detector point
    split off (exactly) when a point detector lies inside the section."""
    a = detector.section_radius_cm or 0.0
    cd = detector.z0
    if shape.kind == 'point':
        zs = shape.z0
        if a == 0.0 and abs(zs-cd) == 0.0:
            raise ValueError(f'in-core point detector {detector.name!r}: the source point '
                             'lies at its own transverse position (the local term is singular)')
        g = float(_psi01(shape.r_cm, R, J01)) if cross_section else 1.0
        return g*float(_gbar(R, cd, a, zs.real, zs.imag))
    b = shape.radius_cm
    cs_ = shape.z0
    sep = abs(cs_-cd)
    xp, yp, xm, ym, w = _section_rule(shape)
    if not cross_section:
        if a == 0.0 or sep >= a+b:
            img = math.log(abs(R*R-cd*cs_.conjugate())/R)
            return 0.5*b*b*(float(_mlog(sep, b))+img)
        return float(np.sum(w*(_gbar(R, cd, a, xp, yp)+_gbar(R, cd, a, xm, ym))))
    gp, gm = w*_psi01(np.hypot(xp, yp), R, J01), w*_psi01(np.hypot(xm, ym), R, J01)
    if a == 0.0 and sep < b:
        p0 = float(_psi01(detector.r_cm, R, J01))
        img = math.log(abs(R*R-cd*cs_.conjugate())/R)
        exact = p0*0.5*b*b*(float(_mlog(sep, b))+img)
        rest = float(np.sum((gp-w*p0)*_gbar(R, cd, a, xp, yp)+(gm-w*p0)*_gbar(R, cd, a, xm, ym)))
        out = exact+rest
    else:
        out = float(np.sum(gp*_gbar(R, cd, a, xp, yp)+gm*_gbar(R, cd, a, xm, ym)))
    if not math.isfinite(out):
        raise ValueError(f'in-core detector {detector.name!r}: non-finite local factor '
                         '(a section-rule node at the detector point)')
    return out


def _arc_measure(x, y, detector: DiskPatchDetector, radius_cm: float) -> np.ndarray:
    """Harmonic measure of the patch's arc at the interior points (x, y):
    (1/pi) angle((e^{i t2} - u)/(e^{i t1} - u)) (taken in (0, 2 pi)) - (t2 -
    t1)/(2 pi), u = (x + i y)/R: the Poisson kernel of the disk integrated
    over the arc, i.e. int_arc (-d_n G) R dtheta of the image formula."""
    t1, t2 = detector.arc_deg()
    c1, s1 = (float(v) for v in _cos_sin_deg(t1))
    c2, s2 = (float(v) for v in _cos_sin_deg(t2))
    u = (np.asarray(x, dtype=float)+1j*np.asarray(y, dtype=float))/radius_cm
    ang = np.angle((complex(c2, s2)-u)/(complex(c1, s1)-u))
    ang = np.where(ang <= 0.0, ang+2.0*math.pi, ang)
    return ang/math.pi-math.radians(t2-t1)/(2.0*math.pi)


def disk_local_factor(radius_cm: float, detector: DiskPatchDetector, shape: DiskShape, *,
                      cross_section: bool, n_modes=None) -> float:
    """S(d, t) = sum over every pair of (T_cos c_cos + T_sin c_sin)/B^2:
    the Kummer local term's transverse factor of a patch or an in-core
    detector, in closed form (n_modes None) or as its series over the
    first n_modes pairs (a check of the closed form). Patch: int g(r')
    omega_arc(r') dA', g = f psi_01 or f, the harmonic measure of the
    patch's arc (a point: g(r0) omega_arc(r0); a channel: the section
    rule). In-core detector: the detector's mean of int G(x,
    x') g(x') dA', G the image formula, the mean of -ln|x - x'| over a
    detector section by the mean-value formula (_mlog; the image term at
    the detector point), _disk_local_factor_incore; a point detector
    refuses a point source at its own transverse position."""
    R = _positive(radius_cm, 'radius_cm')
    if isinstance(detector, DiskStandoffDetector):
        raise ValueError(f'disk_local_factor: standoff detector {detector.name!r} has a '
                         'per-cell local factor; use modal.disk_standoff_local_factor')
    if not isinstance(detector, DISK_DETECTOR_TYPES):
        raise ValueError('detector must be a modal.DiskPatchDetector or a '
                         'modal.DiskInCoreDetector')
    shape = _check_disk_shape(shape, 'disk shape')
    shape.check(R)
    if n_modes is not None:
        pr = _disk_pairs(n_modes)
        Tc, Ts = _disk_detector_factors(R, detector, pr['m'], pr['j'])
        cc, cs = disk_source_weights(R, shape, pr['m'], pr['j'], cross_section=cross_section)
        return float(np.sum((Tc*cc+Ts*cs)/(pr['j']/R)**2))
    if isinstance(detector, DiskInCoreDetector):
        detector.check(R)
        return _disk_local_factor_incore(R, detector, shape, bool(cross_section))
    if shape.kind == 'point':
        z = shape.z0
        g = float(_psi01(shape.r_cm, R, J01)) if cross_section else 1.0
        return g*float(_arc_measure(z.real, z.imag, detector, R))
    xp, yp, xm, ym, w = _section_rule(shape)
    if cross_section:
        gp, gm = w*_psi01(np.hypot(xp, yp), R, J01), w*_psi01(np.hypot(xm, ym), R, J01)
    else:
        gp = gm = w
    return float(np.sum(gp*_arc_measure(xp, yp, detector, R)
                        + gm*_arc_measure(xm, ym, detector, R)))


@dataclass(frozen=True, eq=False)
class DiskSystem:
    """The critical cylinder r <= R, 0 <= z <= H (zero flux on r = R) and
    its per-pair axial systems. Build with disk_system. radius_cm: R;
    fundamental: the (0, 1) axial noise_sim.NoiseSystem (flowing, critical
    with sigma_a + D (j_01/R)^2; its phi0 is phi0_z); medium: the 3-D
    medium (physical sigma_a, nu_sigma_f scaled by nu_scale)."""
    radius_cm: float
    fundamental: noise_sim.NoiseSystem
    medium: dict
    nu_scale: float
    name: str | None = None

    @property
    def mesh(self) -> Mesh1D:
        return self.fundamental.mesh

    @property
    def height_cm(self) -> float:
        return float(self.fundamental.mesh.length)

    @property
    def G(self) -> int:
        return self.fundamental.G

    @property
    def n(self) -> int:
        return self.fundamental.n

    @property
    def C(self) -> int:
        return self.fundamental.C

    @property
    def u(self) -> float:
        return self.fundamental.u

    @property
    def faces(self) -> tuple:
        return self.fundamental.faces

    @property
    def precursors(self) -> list:
        return self.fundamental.precursors

    @property
    def verified_band_rad_s(self) -> tuple:
        return self.fundamental.verified_band_rad_s

    @property
    def steady(self) -> str:
        """The 1-D steady path of the criticality and phi0_z (disk_system's
        steady)."""
        return self.fundamental.steady

    def physical(self, key: str) -> np.ndarray:
        """(G,) physical sigma_a, the scaled nu_sigma_f, D (3-D medium)."""
        return flowing._group_arrays(self.medium)[key].copy()

    def mode_medium(self, j: float) -> dict:
        """The axial medium of a pair with zero j (sigma_a,g + D_g (j/R)^2;
        the scaled nu_sigma_f)."""
        g = flowing._group_arrays(self.medium)
        sa = g['sigma_a']+g['D']*(float(j)/self.radius_cm)**2
        return dict(self.fundamental.medium, sigma_a=_medium_value(sa, self.G))

    def mode_system(self, m: int, n: int, j: float | None = None) -> noise_sim.NoiseSystem:
        """The axial noise system of pair (m, n): (0, 1) the fundamental;
        else a flowing NoiseSystem with the mode medium and the
        fundamental's phi0_z, loop, return fraction and faces (subcritical:
        no criticality check). j: j_mn (computed when None)."""
        m, n = _count(m, 'm', 0), _count(n, 'n')
        f = self.fundamental
        if (m, n) == (0, 1):
            return f
        if j is None:
            j = float(bessel_zeros(m, n)[-1])
        return noise_sim.NoiseSystem('flowing', f.mesh, self.mode_medium(j),
                                     list(f.precursors), f.phi0, f.verified_band_rad_s,
                                     f.loop_time_s, f.return_fraction, name=f.name,
                                     faces=f.faces, steady=f.steady)

    def describe(self) -> dict:
        med = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
               for k, v in self.medium.items()}
        return dict(name=self.name, geometry='cylinder r <= R, 0 <= z <= H',
                    radius_cm=self.radius_cm, height_cm=self.height_cm,
                    transverse_faces='zero_flux (r = R, every group)',
                    axial=self.fundamental.describe(), medium_3d=med,
                    nu_sigma_f_scale=self.nu_scale,
                    criticality=('flowing.critical_nu_sigma_f on the 1-D problem with '
                                 'sigma_a + D (j_01/R)^2 (sigma_a held, nu_sigma_f scaled)'),
                    transverse_modes=('psi_mn = N_mn J_m(j_mn r/R) {cos, sin}(m theta), '
                                      'B^2 = (j_mn/R)^2, pairs in ascending j_mn'),
                    phi0='psi_01(r) phi0_z(z), phi0_z unit production per unit transverse '
                         'area of the 1-D problem', angles='degrees, theta = 0 East')


def disk_system(radius_cm: float, mesh: Mesh1D, medium: dict, precursors: list[dict],
                loop_time_s: float | None, return_fraction: float = 1.0, *,
                verified_band_rad_s, left: str = 'zero_flux', right: str = 'zero_flux',
                name: str | None = None, steady: str = 'single_shooting') -> DiskSystem:
    """The critical cylinder of radius R and height mesh.length:
    nu_sigma_f scaled by s = flowing.critical_nu_sigma_f on the 1-D problem
    with sigma_a + D (j_01/R)^2 (sigma_a held), then the fundamental axial
    system noise_sim.flowing_system(..., sigma_a=sigma_a + D (j_01/R)^2,
    left, right) (its static reference checks the criticality). left /
    right: the axial faces ('zero_flux' default, or 'reflecting'); r = R is
    zero flux. steady: the 1-D steady path, 'single_shooting' (default,
    unchanged) or 'multiple_shooting' (opt-in, multigroup only, for axial
    lengths whose single-shooting state is refused as undetermined),
    passed to critical_nu_sigma_f and to noise_sim.flowing_system (their
    reach refusals included); one group raises ValueError under it (the
    1-group scan is the default path's), never a fallback."""
    R = _positive(radius_cm, 'radius_cm')
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a Mesh1D (the axial mesh on [0, H])')
    faces = noise_sim._check_faces((left, right), 'flowing')
    steady = flowing._steady_arg(steady)
    g = flowing._group_arrays(medium)
    G = g['G']
    skw = {}
    if steady != 'single_shooting':
        flowing._ms_multigroup_only(G, 'modal.disk_system')
        skw['steady'] = steady
    sa_eff = g['sigma_a']+g['D']*(J01/R)**2
    med1 = dict(medium, sigma_a=_medium_value(sa_eff, G))
    crit = flowing.critical_nu_sigma_f(med1, precursors, mesh.length, loop_time_s,
                                       return_fraction, left=faces[0], right=faces[1],
                                       **skw)
    if G == 1:
        nsf = np.array([float(crit)])
        s = float(crit)/float(g['nu_sigma_f'][0])
    else:
        s, nsf = float(crit[0]), np.asarray(crit[1], dtype=float)
    med1 = dict(med1, nu_sigma_f=_medium_value(nsf, G))
    fundamental = noise_sim.flowing_system(
        mesh, med1, precursors, loop_time_s, return_fraction,
        verified_band_rad_s=verified_band_rad_s,
        sigma_a=(float(sa_eff[0]) if G == 1 else sa_eff), name=name,
        left=faces[0], right=faces[1], **skw)
    medium3d = dict(medium, nu_sigma_f=_medium_value(nsf, G))
    return DiskSystem(R, fundamental, medium3d, s, name)


def _check_disk_system(dsys) -> DiskSystem:
    if not isinstance(dsys, DiskSystem):
        raise ValueError('the system must be a modal.DiskSystem (disk_system)')
    return dsys


@dataclass(frozen=True, eq=False)
class DiskSource:
    """A 3-D noise source per unit amplitude: a disk shape (point or channel
    section) times its terms (noise_sim.Term with any axial shape,
    noise_field.RemovalTerm; one amplitude unit), or, with z0_cm, a point
    in z (the FV box of unit strength in the cell containing z0;
    every Term then needs the uniform axial shape)."""
    name: str
    shape: DiskShape
    terms: tuple
    z0_cm: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('source name must be a nonempty string')
        _check_disk_shape(self.shape, f'source {self.name!r} shape')
        try:
            terms = tuple(self.terms)
        except TypeError:
            raise ValueError(f'source {self.name!r}: terms must be a sequence') from None
        if not terms or not all(isinstance(t, (noise_sim.Term, noise_field.RemovalTerm))
                                for t in terms):
            raise ValueError(f'source {self.name!r}: terms must be a nonempty sequence of '
                             'noise_sim.Term or noise_field.RemovalTerm')
        if len({t.unit for t in terms}) != 1:
            raise ValueError(f'source {self.name!r}: the terms must share one amplitude unit')
        object.__setattr__(self, 'terms', terms)
        if self.z0_cm is not None:
            z0 = _real(self.z0_cm, f'source {self.name!r} z0_cm')
            if z0 < 0:
                raise ValueError(f'source {self.name!r}: z0 = {z0} cm must be >= 0')
            for t in terms:
                if isinstance(t, noise_sim.Term) and t.shape.kind != 'uniform':
                    raise ValueError(f'source {self.name!r}: a point in z (z0_cm) takes '
                                     f'terms with the uniform axial shape, got '
                                     f'{t.shape.kind!r}')
            object.__setattr__(self, 'z0_cm', z0)

    @property
    def unit(self) -> str:
        return self.terms[0].unit

    @property
    def advected(self) -> bool:
        return any(isinstance(t, noise_sim.Term) and t.shape.kind == 'advected'
                   for t in self.terms)

    def describe(self) -> dict:
        return dict(name=self.name, shape=self.shape.describe(),
                    terms=[t.describe() for t in self.terms],
                    axial=('point (FV box of unit strength in the cell containing z0)'
                           if self.z0_cm is not None else "the terms' axial shapes"),
                    z0_cm=self.z0_cm, amplitude_unit=self.unit,
                    amplitude_unit_text=noise_sim.UNIT_TEXT[self.unit],
                    transverse_weight=('c = int psi_mn psi_01 f dA (cross-section terms), '
                                       'int psi_mn f dA (external source)'))


def disk_external_source(name: str, shape: DiskShape, *, groups=0, shape_z=None,
                         z0_cm: float | None = None, coefficient: float = 1.0) -> DiskSource:
    """An external neutron source (n/(cm^3 s) per unit amplitude) on the disk
    shape with an axial noise_sim shape (shape_z, default uniform) or a
    point in z (z0_cm)."""
    t = noise_sim.Term('source', shape_z or noise_sim.uniform(), groups,
                       noise_sim.SOURCE_UNIT, coefficient)
    return DiskSource(name, shape, (t,), z0_cm)


def _check_disk_sources(sources) -> tuple:
    try:
        sources = tuple(sources)
    except TypeError:
        raise ValueError('sources must be a sequence of modal.DiskSource') from None
    if not sources or not all(isinstance(s, DiskSource) for s in sources):
        raise ValueError('sources must be a nonempty sequence of modal.DiskSource')
    if len({s.name for s in sources}) != len(sources):
        raise ValueError('source names must be unique')
    return sources


def _disk_axial_row(dsys: DiskSystem, detector) -> np.ndarray:
    """r_d (G n,): a patch, w_g D_g times the overlap of each cell with
    [z_lo, z_hi]; an in-core detector, w_g times the overlap over the window
    length (the window mean of the flux, no D)."""
    if isinstance(detector, DiskStandoffDetector):
        raise ValueError(f'standoff detector {detector.name!r}: its axial row depends on the '
                         'azimuthal order m; use modal.disk_standoff_moments')
    ax = dsys.fundamental
    m, G, n = ax.mesh, ax.G, ax.n
    incore = isinstance(detector, DiskInCoreDetector)
    noise_sim._check_window(detector.z_lo_cm, detector.z_hi_cm, m.length,
                            'in-core detector' if incore else 'patch')
    ov = noise_sim._overlap(m, detector.z_lo_cm, detector.z_hi_cm)
    w = detector.group_weights(G)
    row = np.zeros(G*n)
    if incore:
        mean = ov/(detector.z_hi_cm-detector.z_lo_cm)
        for g in np.flatnonzero(w):
            row[g*n:(g+1)*n] = w[g]*mean
        return row
    D = flowing._group_arrays(ax.medium)['D']
    for g in np.flatnonzero(w):
        row[g*n:(g+1)*n] = w[g]*D[g]*ov
    return row


def disk_axial_rows(dsys: DiskSystem, detectors) -> np.ndarray:
    """(D, G n) real axial rows: patches w_g D_g times each cell's overlap
    with the patch's axial interval, in-core detectors w_g times the overlap
    over the window length."""
    dsys = _check_disk_system(dsys)
    detectors = _check_disk_detectors(detectors)
    for d in detectors:
        if isinstance(d, DiskStandoffDetector):
            raise ValueError(f'disk_axial_rows: standoff detector {d.name!r} has one row per '
                             'azimuthal order; use modal.disk_standoff_moments')
    return np.array([_disk_axial_row(dsys, d) for d in detectors])


def _disk_rows(dsys: DiskSystem, detectors) -> tuple[np.ndarray, np.ndarray]:
    """(rows (D, G n), y0 (D,)), y0_d = T_cos,01,d r_d^T phi0_z; 'own' needs
    y0 > 0."""
    rows = np.array([_disk_axial_row(dsys, d) for d in detectors])
    j01 = np.array([J01])
    t1 = np.array([float(_disk_detector_factors(dsys.radius_cm, d, np.array([0]), j01)[0][0])
                   for d in detectors])
    y0 = t1*(rows@dsys.fundamental.phi0.ravel())
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                             "positive ('own' normalization)")
    return rows, y0


def _disk_static_readings_std(dsys: DiskSystem, detectors) -> np.ndarray:
    """y0 (D,): each detector's reading of phi0 = psi_01 phi0_z (absolute,
    no electronics): the static outward current through a patch, the mean
    static flux of an in-core detector."""
    dsys = _check_disk_system(dsys)
    detectors = _check_disk_detectors(detectors)
    rows = np.array([_disk_axial_row(dsys, d) for d in detectors])
    j01 = np.array([J01])
    t1 = np.array([float(_disk_detector_factors(dsys.radius_cm, d, np.array([0]), j01)[0][0])
                   for d in detectors])
    return t1*(rows@dsys.fundamental.phi0.ravel())


def _disk_flat(dsys: DiskSystem, sources) -> list:
    """[(source index, term, z0, shape)] with the shapes checked against R."""
    out = []
    for i, s in enumerate(sources):
        s.shape.check(dsys.radius_cm)
        for t in s.terms:
            out.append((i, t, s.z0_cm, s.shape))
    return out


def _disk_factors(dsys: DiskSystem, detectors, flat, pr: dict):
    """(Tc, Ts (M, D), cc, cs (M, T)) for the pairs pr."""
    R = dsys.radius_cm
    Tc = np.empty((pr['n_pairs'], len(detectors)))
    Ts = np.empty_like(Tc)
    for k, d in enumerate(detectors):
        Tc[:, k], Ts[:, k] = _disk_detector_factors(R, d, pr['m'], pr['j'])
    cc = np.empty((pr['n_pairs'], len(flat)))
    cs = np.empty_like(cc)
    cache = {}
    for t_i, f in enumerate(flat):
        key = (id(f[3]), _is_cross_section(f[1]))
        if key not in cache:
            cache[key] = disk_source_weights(R, f[3], pr['m'], pr['j'],
                                             cross_section=_is_cross_section(f[1]))
        cc[:, t_i], cs[:, t_i] = cache[key]
    return Tc, Ts, cc, cs


def _disk_local_factors(dsys: DiskSystem, detectors, flat) -> np.ndarray:
    """(D, T) closed-form S(d, t)."""
    S = np.empty((len(detectors), len(flat)))
    cache = {}
    for t_i, (i, t, _, shape) in enumerate(flat):
        cs_ = _is_cross_section(t)
        for k, d in enumerate(detectors):
            key = (k, i, cs_)
            if key not in cache:
                cache[key] = disk_local_factor(dsys.radius_cm, d, shape, cross_section=cs_)
            S[k, t_i] = cache[key]
    return S


def _disk_systems(dsys: DiskSystem, pr: dict) -> list:
    return [dsys.mode_system(int(m), int(n), float(j))
            for m, n, j in zip(pr['m'], pr['n'], pr['j'])]


def _unique_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, inv = np.unique(rows, axis=0, return_inverse=True)
    return u, np.asarray(inv).ravel()


def _disk_mode_solve(sys_p, urows: np.ndarray, inv: np.ndarray, rows: np.ndarray,
                     B: np.ndarray, w: float, method: str) -> tuple[np.ndarray, float]:
    """(Q (D, T) = r_d^T A^{-1} b_t, largest backward error) on one pair's
    axial system: 'adjoint' one splu and transposed solves of the distinct
    rows; 'forward' one solve per forcing column."""
    if method == 'adjoint':
        Y, be, _ = noise_field._adjoint(sys_p, urows, w)
        return (Y.T@B)[inv], float(np.max(be))
    a = noise_field.system_block(sys_p, w)
    lu = splu(a)
    Gn = rows.shape[1]
    X = np.empty((Gn, B.shape[1]), dtype=complex)
    be = 0.0
    for t in range(B.shape[1]):
        x = lu.solve(B[:, t])
        be = _worst(be, noise_sim._backward_error(a, x, B[:, t]))
        X[:, t] = x[:Gn]
    return rows@X, be


def _disk_kernel_std(dsys: DiskSystem, sources, detectors, omega_rad_s, *, n_modes,
                kummer: bool = True, method: str = 'adjoint', checkpoints=None,
                keep_modes: bool = False) -> dict:
    """K[omega, detector, source] per unit source amplitude on the cylinder
    by the FV route: the first n_modes pairs (m, n) in ascending j_mn (all
    pairs below a cut), each axial problem solved by noise_field (one splu
    of the pair's FV block per omega; method 'adjoint' (default) or
    'forward'), with the Kummer local term (kummer=True):

        K = sum_{pairs <= M} (K_mn - K_mn^(0)) + K^(0),
        K_mn[d, s] = E N sum_t (T_cos c_cos + T_sin c_sin) r_d^T A_mn^{-1} b_t.

    Returns the keys of kernel (omega_rad_s, f_hz, K, K_local, backward_error
    (F, n_modes), K_checkpoints (C, F, D, S) at the sorted pair-count
    checkpoints, K_modes / K_local_modes with keep_modes, the band and
    advected flags, point_in_z_own_cell, y0, units, descriptions) and modes
    (m, n, j of the pairs), n_modes (pairs), n_functions (cos and sin
    apart), j_last and j_next (the cut lies between them)."""
    dsys = _check_disk_system(dsys)
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_disk_sources(sources)
    detectors = _check_disk_detectors(detectors)
    pr = _disk_pairs(n_modes)
    M = pr['n_pairs']
    cps = _checkpoints(checkpoints, M)
    rows, y0 = _disk_rows(dsys, detectors)
    urows, inv = _unique_rows(rows)
    own = np.array([d.normalization == 'own' for d in detectors])
    flat = _disk_flat(dsys, sources)
    nT, S, D = len(flat), len(sources), len(detectors)
    E = _source_matrix(nT, flat, S)
    Tc, Ts, cc, cs = _disk_factors(dsys, detectors, flat, pr)
    B2 = (pr['j']/dsys.radius_cm)**2
    Sloc = _disk_local_factors(dsys, detectors, flat) if kummer else None
    systems = _disk_systems(dsys, pr)
    K = np.empty((omega.size, D, S), dtype=complex)
    K0 = np.zeros((omega.size, D, S), dtype=complex)
    be = np.empty((omega.size, M))
    Kc = np.empty((len(cps), omega.size, D, S), dtype=complex) if cps else None
    Km = np.empty((omega.size, M, D, S), dtype=complex) if keep_modes else None
    K0m = np.zeros((omega.size, M, D, S), dtype=complex) if keep_modes else None
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(dsys, f[1], f[2], w) for f in flat])
        Qloc = _local_reading(dsys, rows, B) if kummer else None
        acc = np.zeros((D, S), dtype=complex)
        ci = 0
        for p in range(M):
            Q, be[k, p] = _disk_mode_solve(systems[p], urows, inv, rows, B, w, method)
            F = Tc[p][:, None]*cc[p][None, :]+Ts[p][:, None]*cs[p][None, :]
            Kp = (F*Q)@E
            if keep_modes:
                Km[k, p] = Kp
            if kummer:
                K0p = (F*Qloc)@E/B2[p]
                acc += Kp-K0p
                if keep_modes:
                    K0m[k, p] = K0p
            else:
                acc += Kp
            if ci < len(cps) and cps[ci] == p+1:
                Kc[ci, k] = acc
                ci += 1
        if kummer:
            K0[k] = (Sloc*Qloc)@E
            if Kc is not None:
                Kc[:, k] += K0[k][None]
        K[k] = acc+K0[k]
        K[k] = _finish(K[k], y0, own, detectors, w)
        K0[k] = _finish(K0[k], y0, own, detectors, w)
        if Kc is not None:
            Kc[:, k] = _finish(Kc[:, k], y0, own, detectors, w)
        if keep_modes:
            Km[k] = _finish(Km[k], y0, own, detectors, w)
            K0m[k] = _finish(K0m[k], y0, own, detectors, w)
        if not np.all(np.isfinite(K[k])):
            raise FloatingPointError(f'non-finite disk kernel at omega = {w}')
    flags = spectra.band_flags(omega, dsys.verified_band_rad_s)
    res = noise_sim.advected_omega_res(dsys.fundamental)
    adv = np.array([s.advected for s in sources])
    above = np.zeros((omega.size, S), dtype=bool)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if res is not None:
        res = dict(res, sources=[s.name for s in sources if s.advected])
    own_cell = _point_in_z_own_cell(dsys, rows, sources)
    units = [[f'({d.unit()}) per unit source amplitude ({noise_sim.UNIT_TEXT[s.unit]})'
              for s in sources] for d in detectors]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, K_local=K0, n_modes=M,
                n_functions=pr['n_functions'], j_last=pr['j_last'], j_next=pr['j_next'],
                modes=dict(m=pr['m'].copy(), n=pr['n'].copy(), j=pr['j'].copy()),
                kummer=bool(kummer), method=method, y0=y0, backward_error=be,
                backward_error_axes=('f', 'pair'), checkpoints=cps or None,
                K_checkpoints=Kc, K_modes=Km, K_local_modes=K0m,
                verified_band_rad_s=dsys.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                point_in_z_own_cell=own_cell,
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in detectors], system=dsys.describe(),
                definition=('K = sum_{pairs <= M} (K_mn - K_mn^(0)) + K^(0) (Kummer; plain: '
                            'sum K_mn); K_mn = E N sum_t (T_cos c_cos + T_sin c_sin) '
                            'r^T A_mn^{-1} b_t; pairs in ascending j_mn'),
                conventions=spectra.conventions())


def _disk_local_kernel_std(dsys: DiskSystem, sources, detectors, omega_rad_s, *,
                      n_modes=None) -> np.ndarray:
    """K^(0) (F, D, S) of disk_kernel (normalization and electronics
    included), with S(d, t) in closed form (n_modes None) or as its series
    over the first n_modes pairs."""
    dsys = _check_disk_system(dsys)
    _, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_disk_sources(sources)
    detectors = _check_disk_detectors(detectors)
    rows, y0 = _disk_rows(dsys, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    flat = _disk_flat(dsys, sources)
    E = _source_matrix(len(flat), flat, len(sources))
    if n_modes is None:
        Sloc = _disk_local_factors(dsys, detectors, flat)
    else:
        Sloc = np.array([[disk_local_factor(dsys.radius_cm, d, f[3],
                                            cross_section=_is_cross_section(f[1]),
                                            n_modes=n_modes) for f in flat]
                         for d in detectors])
    out = np.empty((omega.size, len(detectors), len(sources)), dtype=complex)
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(dsys, f[1], f[2], w) for f in flat])
        out[k] = _finish((Sloc*_local_reading(dsys, rows, B))@E, y0, own, detectors, w)
    return out


def disk_exact_kernel(dsys: DiskSystem, sources, detectors, omega_rad_s, *, n_modes,
                      n_quad: int = GL_NODES, keep_modes: bool = False) -> dict:
    """The exact route of disk_kernel for point-in-z external sources
    (DiskSource with z0_cm and 'source' terms only): per pair the exact
    1-D response of flowing.point_source_response (the pair's medium, the
    system's loop, return fraction and faces; multiple shooting) to a point
    source at the centre of the box cell of strength c coefficient
    w_h in each group h; each patch's axial interval integrated by
    Gauss-Legendre (n_quad nodes per panel, split at the source), D_g
    weighted (an in-core detector: its window mean, no D); a plain sum over
    the first n_modes pairs (no Kummer term). Sources at the same box cell
    share each pair's response (one point_source_response per pair, box
    cell and group). Normalization and electronics as disk_kernel. Returns
    omega_rad_s, f_hz, K (F, D, S), n_modes, n_functions, modes, y0,
    K_modes (F, n_modes, D, S) with keep_modes, source_centres_cm,
    descriptions."""
    dsys = _check_disk_system(dsys)
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_disk_sources(sources)
    detectors = _check_disk_detectors(detectors)
    for d in detectors:
        if isinstance(d, DiskStandoffDetector):
            raise ValueError(f'disk_exact_kernel: standoff detector {d.name!r} has no exact '
                             'route (a stated limit); use disk_kernel')
    n_quad = _count(n_quad, 'n_quad')
    pr = _disk_pairs(n_modes)
    M = pr['n_pairs']
    _, y0 = _disk_rows(dsys, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    m_, G, H, R = dsys.mesh, dsys.G, dsys.height_cm, dsys.radius_cm
    Tc = np.empty((M, len(detectors)))
    Ts = np.empty_like(Tc)
    for k, d in enumerate(detectors):
        Tc[:, k], Ts[:, k] = _disk_detector_factors(R, d, pr['m'], pr['j'])
    Dg = flowing._group_arrays(dsys.medium)['D']
    wts = np.array([d.group_weights(G)*(np.ones(G) if isinstance(d, DiskInCoreDetector)
                                        else Dg) for d in detectors])
    specs = []
    for s in sources:
        if s.z0_cm is None:
            raise ValueError(f'disk_exact_kernel: source {s.name!r} has no axial point '
                             '(z0_cm); the exact route takes point-in-z sources')
        s.shape.check(R)
        if not 0 <= s.z0_cm <= H:
            raise ValueError(f'source {s.name!r}: z0 = {s.z0_cm} cm outside [0, {H:g}]')
        zc = float(m_.cell_centers[flowing.cell_index(m_, s.z0_cm)])
        strength = np.zeros(G)
        for t in s.terms:
            if not (isinstance(t, noise_sim.Term) and t.kind == 'source'):
                raise ValueError(f'disk_exact_kernel: source {s.name!r} holds a '
                                 f'{t.kind} term; the exact route takes external '
                                 'source terms only')
            strength = strength+t.coefficient*noise_sim._weights(t.groups, G, 'source term')
        nodes, weights, owner = [], [], []
        for j_d, d in enumerate(detectors):
            incore = isinstance(d, DiskInCoreDetector)
            noise_sim._check_window(d.z_lo_cm, d.z_hi_cm, H,
                                    'in-core detector' if incore else 'patch')
            x, v = _interval_rule(d.z_lo_cm, d.z_hi_cm, zc, n_quad)
            nodes.append(x)
            weights.append(v/(d.z_hi_cm-d.z_lo_cm) if incore else v)
            owner.append(np.full(x.size, j_d))
        cc, cs = disk_source_weights(R, s.shape, pr['m'], pr['j'], cross_section=False)
        specs.append(dict(zc=zc, strength=strength, x=np.concatenate(nodes),
                          wq=np.concatenate(weights), owner=np.concatenate(owner),
                          F=Tc*cc[:, None]+Ts*cs[:, None]))
    K = np.zeros((omega.size, len(detectors), len(sources)), dtype=complex)
    Km = np.empty((omega.size, M, len(detectors), len(sources)), dtype=complex) \
        if keep_modes else None
    lt, rf = dsys.fundamental.loop_time_s, dsys.fundamental.return_fraction
    left, right = dsys.faces
    for k, w in enumerate(omega):
        for p in range(M):
            med = dsys.mode_medium(float(pr['j'][p]))
            shared = {}
            for si, sp in enumerate(specs):
                y = np.zeros(len(detectors), dtype=complex)
                for h in np.flatnonzero(sp['strength']):
                    key = (sp['zc'], int(h))
                    if key not in shared:
                        r = flowing.point_source_response(
                            med, dsys.precursors, H, lt, rf, sp['x'], sp['zc'], float(w),
                            group=int(h), left=left, right=right)
                        shared[key] = np.atleast_2d(np.asarray(r['phi']))
                    phi = shared[key]
                    vals = wts@phi
                    for d_i in range(len(detectors)):
                        sel = sp['owner'] == d_i
                        y[d_i] += sp['strength'][h]*np.sum(sp['wq'][sel]*vals[d_i, sel])
                contrib = sp['F'][p]*y
                if keep_modes:
                    Km[k, p, :, si] = contrib
                K[k, :, si] += contrib
        K[k] = _finish(K[k], y0, own, detectors, w)
        if keep_modes:
            Km[k] = _finish(Km[k], y0, own, detectors, w)
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, n_modes=M,
                n_functions=pr['n_functions'], j_last=pr['j_last'], j_next=pr['j_next'],
                modes=dict(m=pr['m'].copy(), n=pr['n'].copy(), j=pr['j'].copy()),
                y0=y0, K_modes=Km, n_quad=n_quad,
                source_centres_cm=[sp['zc'] for sp in specs],
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in detectors],
                definition=('plain sum over pairs of flowing.point_source_response (point '
                            'source at the box cell centre), detector intervals by '
                            'Gauss-Legendre'),
                conventions=spectra.conventions())


def _disk_element_kernels_std(dsys: DiskSystem, detectors, terms, shapes, w: float,
                          pr: dict, systems: list, kummer: bool, checkpoints=()):
    """([K_T (D, n)] per shape at the full pair count, {checkpoint: [K_T per
    shape]}, largest backward error): the element kernel of the term set
    with each disk shape, the Kummer local term per cell."""
    G, n, C = dsys.G, dsys.n, dsys.C
    R = dsys.radius_cm
    rows, y0 = _disk_rows(dsys, detectors)
    urows, inv = _unique_rows(rows)
    D = len(detectors)
    M = pr['n_pairs']
    Tc = np.empty((M, D))
    Ts = np.empty_like(Tc)
    for k, d in enumerate(detectors):
        Tc[:, k], Ts[:, k] = _disk_detector_factors(R, d, pr['m'], pr['j'])
    cs_flags = [_is_cross_section(t) for t in terms]
    weights = []
    for sh in shapes:
        sh.check(R)
        cw = {}
        for x in set(cs_flags):
            cw[x] = disk_source_weights(R, sh, pr['m'], pr['j'], cross_section=x)
        weights.append([cw[x] for x in cs_flags])
    Bt = [_term_forcing(dsys, t, None, w) for t in terms]
    Dg = flowing._group_arrays(dsys.fundamental.medium)['D']
    B2 = (pr['j']/R)**2
    loc = []
    if kummer:
        for b in Bt:
            L = np.zeros((D, n), dtype=complex)
            for g in range(G):
                L += rows[:, g*n:(g+1)*n]*b[None, g*n:(g+1)*n]/Dg[g]
            loc.append(L)
    Ks = [np.zeros((D, n), dtype=complex) for _ in shapes]
    cps = {}
    be = 0.0
    for p in range(M):
        Y, bej, _ = noise_field._adjoint(systems[p], urows, w)
        be = _worst(be, float(np.max(bej)))
        Y = Y[:, inv]
        es = [(Y*b[:, None]).T.reshape(D, G+C, n).sum(axis=1) for b in Bt]
        for s_i in range(len(shapes)):
            Kp = np.zeros((D, n), dtype=complex)
            for t_i in range(len(terms)):
                cc, cs = weights[s_i][t_i]
                F = Tc[p]*cc[p]+Ts[p]*cs[p]
                Kp += F[:, None]*es[t_i]
                if kummer:
                    Kp -= F[:, None]*loc[t_i]/B2[p]
            Ks[s_i] += Kp
        if p+1 in checkpoints:
            cps[p+1] = [K.copy() for K in Ks]
    out = []
    locf = {}
    for s_i, sh in enumerate(shapes):
        K = Ks[s_i].copy()
        if kummer:
            for t_i, x in enumerate(cs_flags):
                key = (s_i, x)
                if key not in locf:
                    locf[key] = np.array([disk_local_factor(R, d, sh, cross_section=x)
                                          for d in detectors])
                K += locf[key][:, None]*loc[t_i]
                for c in cps:
                    cps[c][s_i] = cps[c][s_i]+locf[key][:, None]*loc[t_i]
        out.append(K)
    def norm(K):
        K = K.copy()
        for j_d, d in enumerate(detectors):
            if d.normalization == 'own':
                K[j_d] = K[j_d]/y0[j_d]
            if d.electronics is not None:
                K[j_d] = K[j_d]*d.electronics_factor(w)
        if not np.all(np.isfinite(K)):
            raise FloatingPointError(f'non-finite disk element kernel at omega = {w}')
        return K
    return ([norm(K) for K in out], {c: [norm(K) for K in v] for c, v in cps.items()}, be)


def disk_element_kernel(dsys: DiskSystem, detectors, terms, shape: DiskShape,
                        omega: float, *, n_modes, kummer: bool = True) -> np.ndarray:
    """K_T (D, n) complex at omega on the cylinder: the response of each
    patch to the term set (noise_sim.Term with the uniform shape,
    noise_field.RemovalTerm; one unit) forcing in axial cell k alone on the
    disk shape (e.g. a channel section), per unit amplitude of the field in
    that cell, summed over the first n_modes pairs with the Kummer local
    term per cell (kummer=True)."""
    dsys = _check_disk_system(dsys)
    detectors = _check_disk_detectors(detectors)
    terms = _check_terms(terms)
    shape = _check_disk_shape(shape, 'disk shape')
    w = noise_sim._check_omega(omega)
    pr = _disk_pairs(n_modes)
    return _disk_element_kernels(dsys, detectors, terms, [shape], w, pr,
                                 _disk_systems(dsys, pr), bool(kummer))[0][0]


def disk_propagating_source(dsys: DiskSystem, terms, covariance, omega: float) -> tuple:
    """(b_n (G, n), b_c (C, n)) complex: the FV per-cell forcing of the term
    set (uniform axial shape, one unit, on phi0_z) times the rank-1
    propagating factor w (covariance.factor(omega)) of each cell; the same
    for every pair (the pair enters through its transverse weight only).
    A pair's FV axial response is r^T A_mn^{-1} [b_n; b_c]."""
    dsys = _check_disk_system(dsys)
    terms = _check_terms(terms)
    w = noise_sim._check_omega(omega)
    if not (isinstance(covariance, noise_field.PropagatingCovariance)
            and covariance.rank_one):
        raise ValueError('disk_propagating_source needs a rank-1 propagating covariance')
    noise_field._check_covariance(covariance, dsys.fundamental)
    G, n, C = dsys.G, dsys.n, dsys.C
    fac = covariance.factor(w)
    b = sum(_term_forcing(dsys, t, None, w) for t in terms)
    b = b.reshape(G+C, n)*fac[None, :]
    return b[:G].copy(), b[G:].copy()


def disk_field_csd(dsys: DiskSystem, detectors, terms, shape: DiskShape, covariance,
                   omega_rad_s, *, n_modes, kummer: bool = True, noise_csd=None,
                   checkpoints=None) -> dict:
    """Space-resolved CSD S_y[f, i, j] = E[Y_i conj(Y_j)] (one-sided per Hz)
    on the patches of a field p(z) on the disk shape (the channel void:
    void_terms on a channel section), of axial cell covariance Sigma_p
    (noise_field.local_white / propagating / explicit_covariance on
    dsys.fundamental): S_y = K_T Sigma_p K_T^H + S_e, K_T the disk element
    kernel over the first n_modes pairs; rank 1 (l = inf): S_in m m^H, m =
    K_T w. Returns the keys of modal.field_csd and n_modes, n_functions,
    shape, and with checkpoints (pair counts) S_y_checkpoints (C, F, D, D)
    and rank1_factor_checkpoints (C, F, D) (rank 1 only)."""
    dsys = _check_disk_system(dsys)
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_disk_detectors(detectors)
    terms = _check_terms(terms)
    shape = _check_disk_shape(shape, 'disk shape')
    pr = _disk_pairs(n_modes)
    cps = _checkpoints(checkpoints, pr['n_pairs'])
    ax = dsys.fundamental
    noise_field._check_covariance(covariance, ax)
    D, n = len(detectors), dsys.n
    rank1 = isinstance(covariance, noise_field.PropagatingCovariance) and covariance.rank_one
    systems = _disk_systems(dsys, pr)
    S = np.empty((omega.size, D, D), dtype=complex)
    Sc = np.empty((len(cps), omega.size, D, D), dtype=complex) if cps else None
    m_all = np.empty((omega.size, D), dtype=complex) if rank1 else None
    mc = np.empty((len(cps), omega.size, D), dtype=complex) if (cps and rank1) else None
    be = np.empty(omega.size)

    def csd(K, w):
        if rank1:
            mvec = K@covariance.factor(w)
            return covariance.level*np.outer(mvec, mvec.conj()), mvec
        sig = covariance.matrix(w)
        if sig.shape != (n, n):
            raise ValueError(f'the covariance at omega = {w:g} is {sig.shape}, '
                             f'not ({n}, {n})')
        Pm = (K@sig)@K.conj().T
        return 0.5*(Pm+Pm.conj().T), None

    for i, w in enumerate(omega):
        Ks, Kcp, be[i] = _disk_element_kernels(dsys, detectors, terms, [shape], float(w),
                                               pr, systems, bool(kummer), tuple(cps))
        S[i], mv = csd(Ks[0], float(w))
        if rank1:
            m_all[i] = mv
        for c_i, c in enumerate(cps):
            Sc[c_i, i], mv = csd(Kcp[c][0], float(w))
            if mc is not None:
                mc[c_i, i] = mv
    if noise_csd is not None:
        e = spectra.check_csd(noise_csd, 'detector noise CSD S_e')
        if e.shape != S.shape:
            raise ValueError(f'detector noise CSD must be {S.shape}, got {e.shape}')
        S = S+e
        if Sc is not None:
            Sc = Sc+e[None]
    S = spectra.check_csd(S, 'detector CSD S_y')
    s_e = np.zeros(S.shape, dtype=complex) if noise_csd is None else e.copy()
    flag, record = noise_field._propagating_flags(ax, terms, covariance, omega)
    lo, hi = dsys.verified_band_rad_s
    unit = terms[0].unit
    return dict(f_hz=f_hz, omega_rad_s=omega, S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(),
                **spectra.band_flags(omega, dsys.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                covariance=covariance.describe(), rank1_factor=m_all,
                rank1_level=(covariance.level if rank1 else None),
                propagating_unverified=flag, propagating_verification=record,
                backward_error=be, n_modes=pr['n_pairs'], n_functions=pr['n_functions'],
                j_last=pr['j_last'], j_next=pr['j_next'], kummer=bool(kummer),
                checkpoints=cps or None, S_y_checkpoints=Sc, rank1_factor_checkpoints=mc,
                shape=shape.describe(), amplitude_unit=unit,
                amplitude_unit_text=noise_sim.UNIT_TEXT[unit],
                definition=('S_y = K_T Sigma_p K_T^H + S_e (rank 1: S_in m m^H + S_e, '
                            'm = K_T w); K_T[d, k] = E N sum_pairs sum_t (T_cos c_cos + '
                            'T_sin c_sin) y_mn,d^T b_t,k (Kummer local term per cell)'),
                terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=dsys.describe())


# ---------------------------------------------------------------------------
# many-shape element kernels, zone kernels and the map CSD
# ---------------------------------------------------------------------------

DISK_SHAPE_CHUNK = 512            # pairs per contraction block (memory only)
DISK_NODE_BLOCK = 2048            # transverse nodes per zone-kernel block (memory only)
# The default zone rule was set after the results. The earlier rule had 4 nodes, no cap on
# the radial panels, and no cuts at a detector's foot point. Its error, Q against 2Q nodes with
# the bound 1e-3, was 9.14e-3 (one group) and 9.38e-4 (two groups) for a ring array on the
# wall; 8 nodes and the 7.5 cm cap, chosen from four variants, give 4.06e-4 and 4.19e-6. With
# those two and no foot-point cuts, detectors 5 cm off the wall had 2.63e-2 and 4.95e-3; with
# DISK_ZONE_FOOT_GRADING = 1.0 they have 3.65e-5 and 5.41e-6.
DISK_ZONE_NODES = 8               # default Gauss-Legendre nodes per panel and direction
DISK_ZONE_GRADE_MIN_CM = 1.0      # wall grading: halve the distance to r = R down to this
DISK_ZONE_FOOT_GRADING = 1.0      # standoff foot-point grading of wall zones (None: off; g_f:
                                  # cuts at theta_d and theta_d -+ g_f w_d 2^i < Delta, w_d =
                                  # h/sqrt(R (R + h)) rad, the kernel's half-width at the wall);
                                  # smaller g_f: finer panels at the foot point, more nodes
DISK_ZONE_PANEL_MAX_CM = 7.5      # radial panels wider than this are split equally
                                  # (None: no cap); a smaller cap: more accurate, more nodes
_ZONE_TOL = 1e-12                 # zone edges and nodes (relative to R, H, or 360 degrees)


def _check_shapes(shapes, radius_cm: float) -> tuple:
    try:
        shapes = tuple(shapes)
    except TypeError:
        raise ValueError('shapes must be a sequence of modal.DiskShape') from None
    if not shapes:
        raise ValueError('shapes must be a nonempty sequence of modal.DiskShape')
    for i, s in enumerate(shapes):
        _check_disk_shape(s, f'shape {i}')
        s.check(radius_cm)
    return shapes


def _detector_table(radius_cm: float, detectors, m, j) -> tuple[np.ndarray, np.ndarray]:
    """(T_cos, T_sin) (M, D) of the detectors for the pairs (m, j)."""
    Tc = np.empty((np.size(m), len(detectors)))
    Ts = np.empty_like(Tc)
    for k, d in enumerate(detectors):
        Tc[:, k], Ts[:, k] = _disk_detector_factors(radius_cm, d, m, j)
    return Tc, Ts


def _axial_responses_std(dsys: DiskSystem, detectors, terms, w: float, pr: dict,
                     systems: list) -> dict:
    """The per-pair axial responses e[p, t, u, k] = r_u^T A_p^{-1} b_t,k of
    every distinct axial row u (one splu and transposed solves per pair,
    noise_field._adjoint, as _disk_element_kernels) and the Kummer local
    reading local[t, u, k] = sum_g r_u,g,k b_t,g,k/D_g."""
    G, n, C = dsys.G, dsys.n, dsys.C
    rows, y0 = _disk_rows(dsys, detectors)
    urows, inv = _unique_rows(rows)
    U, T, M = urows.shape[0], len(terms), pr['n_pairs']
    Bt = [_term_forcing(dsys, t, None, w) for t in terms]
    Dg = flowing._group_arrays(dsys.fundamental.medium)['D']
    loc = np.zeros((T, U, n), dtype=complex)
    for t_i, b in enumerate(Bt):
        for g in range(G):
            loc[t_i] += urows[:, g*n:(g+1)*n]*b[None, g*n:(g+1)*n]/Dg[g]
    e = np.empty((M, T, U, n), dtype=complex)
    be = np.empty(M)
    for p in range(M):
        Y, bej, _ = noise_field._adjoint(systems[p], urows, w)
        be[p] = float(np.max(bej))
        for t_i, b in enumerate(Bt):
            e[p, t_i] = (Y*b[:, None]).T.reshape(U, G+C, n).sum(axis=1)
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(be))):
        raise FloatingPointError(f'non-finite disk axial responses at omega = {w}')
    return dict(kind='disk_axial_responses', omega=w, e=e, local=loc, rows=urows,
                row_index=inv, y0=y0, backward_error=be, n_modes=M,
                n_functions=pr['n_functions'], j_last=pr['j_last'], j_next=pr['j_next'],
                modes=dict(m=pr['m'].copy(), n=pr['n'].copy(), j=pr['j'].copy()),
                system=dsys, detector_objects=detectors, term_objects=terms,
                axes=dict(e=('pair', 'term', 'row', 'cell'), local=('term', 'row', 'cell')),
                definition=('e[p, t, u, k] = r_u^T A_p^{-1} b_t,k (the forcing of term t '
                            'in axial cell k alone, on phi0_z); local[t, u, k] = sum_g '
                            'r_u,g,k b_t,g,k/D_g; rows r_u the distinct detector axial '
                            'rows, row_index maps detectors to them'))


def disk_axial_responses(dsys: DiskSystem, detectors, terms, omega: float, *,
                         n_modes) -> dict:
    """The per-pair axial responses on the cylinder at one omega,
    kept for contraction with any transverse shapes
    (disk_shape_kernels): e[p, t, u, k] = r_u^T A_p^{-1} b_t,k for the first
    n_modes pairs p (ascending j_mn), each term t (noise_sim.Term with the
    uniform shape, noise_field.RemovalTerm; one unit) forcing axial cell k
    alone, every distinct axial row u of the detectors (patches or in-core;
    one splu and transposed solves per pair); local[t, u, k] the Kummer
    local reading (sum_g r_u,g,k b_t,g,k/D_g). Returns a dict with e
    (n_modes, T, U, n), local (T, U, n), rows (U, G n), row_index (D,), y0
    (D,), backward_error (n_modes,), modes, n_modes, n_functions, j_last,
    j_next, omega and the system, detectors and terms (objects) that
    disk_shape_kernels needs."""
    dsys = _check_disk_system(dsys)
    detectors = _check_disk_detectors(detectors)
    terms = _check_terms(terms)
    w = noise_sim._check_omega(omega)
    pr = _disk_pairs(n_modes)
    return _axial_responses(dsys, detectors, terms, w, pr, _disk_systems(dsys, pr))


def _check_responses(responses) -> dict:
    keys = ('e', 'local', 'row_index', 'y0', 'omega', 'modes', 'system', 'detector_objects',
            'term_objects')
    if not (isinstance(responses, dict) and responses.get('kind') == 'disk_axial_responses'
            and all(k in responses for k in keys)):
        raise ValueError('responses must be the dict of modal.disk_axial_responses')
    return responses


def _shape_weights(radius_cm: float, shapes, m, j,
                   cross_section: bool) -> tuple[np.ndarray, np.ndarray]:
    """(c_cos, c_sin) (M, S) of the shapes, disk_source_weights' values;
    points through tables of distinct radii and angles (the same
    arithmetic per entry)."""
    R = radius_cm
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    M, S = m.size, len(shapes)
    cc = np.empty((M, S))
    cs = np.empty((M, S))
    pts = [i for i, s in enumerate(shapes) if s.kind == 'point']
    if pts:
        r = np.array([shapes[i].r_cm for i in pts])
        t = np.array([shapes[i].theta_deg for i in pts])
        ur, ir = np.unique(r, return_inverse=True)
        ut, it = np.unique(t, return_inverse=True)
        V = disk_norm(m, j, R)[:, None]*jv(m[:, None], j[:, None]*ur[None, :]/R)
        if cross_section:
            V = V*_psi01(ur, R, J01)[None, :]
        c, s = _cos_sin_deg(m[:, None]*ut[None, :])
        Vp = V[:, np.asarray(ir).ravel()]
        it = np.asarray(it).ravel()
        cc[:, pts] = Vp*c[:, it]
        cs[:, pts] = np.where(m[:, None] == 0, 0.0, Vp*s[:, it])
    for i, sh in enumerate(shapes):
        if sh.kind != 'point':
            cc[:, i], cs[:, i] = disk_source_weights(R, sh, m, j, cross_section=cross_section)
    return cc, cs


def _shape_local_factors(radius_cm: float, detectors, shapes,
                         cross_section: bool) -> np.ndarray:
    """(D, S) closed-form S(d, shape) of disk_local_factor; points
    vectorized (the same arithmetic per entry)."""
    R = radius_cm
    out = np.empty((len(detectors), len(shapes)))
    pts = [i for i, s in enumerate(shapes) if s.kind == 'point']
    if pts:
        r = np.array([shapes[i].r_cm for i in pts])
        c, s = _cos_sin_deg(np.array([shapes[i].theta_deg for i in pts]))
        x, y = r*c, r*s
        g = _psi01(r, R, J01) if cross_section else np.ones(r.size)
        for k, d in enumerate(detectors):
            if isinstance(d, DiskInCoreDetector):
                d.check(R)
                a = d.section_radius_cm or 0.0
                cd = d.z0
                if a == 0.0 and np.any(np.abs(x+1j*y-cd) == 0.0):
                    raise ValueError(f'in-core point detector {d.name!r}: a source point lies '
                                     'at its own transverse position (the local term is '
                                     'singular)')
                out[k, pts] = g*_gbar(R, cd, a, x, y)
            else:
                out[k, pts] = g*_arc_measure(x, y, d, R)
    for i, sh in enumerate(shapes):
        if sh.kind != 'point':
            for k, d in enumerate(detectors):
                out[k, i] = disk_local_factor(R, d, sh, cross_section=cross_section)
    return out


def _real_left(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """A @ Z for real A (S, P) and complex Z (P, ...), by one real GEMM on
    the interleaved parts: (S, ...) complex."""
    P = Z.shape[0]
    Zv = np.ascontiguousarray(Z).reshape(P, -1).view(np.float64)
    return (A@Zv).view(np.complex128).reshape((A.shape[0],)+Z.shape[1:])


def _shape_contract_std(resp: dict, wts: list, Sl, Tc: np.ndarray, Ts: np.ndarray, kummer: bool,
                    stops: list) -> dict:
    """{stop: K (S, D, n)} for the pair counts in stops (sorted, the last
    n_modes): K[s, d, k] = sum_t [sum_{p < stop} (T_cos c_cos + T_sin
    c_sin)_p,s,d,t (e_p,t,u(d),k - local_t,u(d),k/B_p^2) + S_t(d, s)
    local_t,u(d),k] (Kummer; plain: e only), then 'own' normalization and
    electronics. Pairs in blocks of DISK_SHAPE_CHUNK, products by real
    GEMM."""
    e, loc, inv = resp['e'], resp['local'], resp['row_index']
    y0, w, detectors = resp['y0'], resp['omega'], resp['detector_objects']
    R = resp['system'].radius_cm
    M, T, U, n = e.shape
    D, S = inv.size, wts[0][0].shape[1]
    B2 = (resp['modes']['j']/R)**2
    acc = np.zeros((S, D, n), dtype=complex)
    raw = {}
    p0 = 0
    for stop in stops:
        for c0 in range(p0, stop, DISK_SHAPE_CHUNK):
            c1 = min(c0+DISK_SHAPE_CHUNK, stop)
            for t in range(T):
                E = e[c0:c1, t]
                if kummer:
                    E = E-loc[t][None, :, :]/B2[c0:c1, None, None]
                E = E[:, inv]
                cc, cs = wts[t]
                acc += _real_left(cc[c0:c1].T, Tc[c0:c1, :, None]*E)
                acc += _real_left(cs[c0:c1].T, Ts[c0:c1, :, None]*E)
        raw[stop] = acc.copy()
        p0 = stop
    own = np.array([d.normalization == 'own' for d in detectors])
    out = {}
    for stop, K in raw.items():
        if kummer:
            for t in range(T):
                K += Sl[t].T[:, :, None]*loc[t][inv][None, :, :]
        if own.any():
            K[:, own, :] = K[:, own, :]/y0[own][None, :, None]
        for k, d in enumerate(detectors):
            if d.electronics is not None:
                K[:, k, :] = K[:, k, :]*d.electronics_factor(w)
        if not np.all(np.isfinite(K)):
            raise FloatingPointError(f'non-finite disk shape kernel at omega = {w}')
        out[stop] = K
    return out


def _shape_tables(dsys: DiskSystem, detectors, terms, shapes, m, j, kummer: bool):
    """(wts per term, local factors per term or None): omega independent."""
    R = dsys.radius_cm
    flags = [_is_cross_section(t) for t in terms]
    wc = {x: _shape_weights(R, shapes, m, j, x) for x in set(flags)}
    Sl = None
    if kummer:
        std, so = _split_standoff(detectors)
        if not so:
            lc = {x: _shape_local_factors(R, detectors, shapes, x) for x in set(flags)}
            Sl = [lc[x] for x in flags]
        else:
            sd = [detectors[i] for i in std]
            od = [detectors[i] for i in so]
            lc = ({x: _shape_local_factors(R, sd, shapes, x) for x in set(flags)} if sd
                  else None)
            lo = {x: _so_shape_profiles(dsys, od, shapes, x) for x in set(flags)}
            Sl = dict(std=None if lc is None else [lc[x] for x in flags],
                      so=[lo[x] for x in flags])
    return [wc[x] for x in flags], Sl


def disk_shape_kernels(responses: dict, shapes, *, kummer: bool = True,
                       checkpoints=None) -> np.ndarray:
    """Element kernels K_T (S, D, n) of any disk shapes (points, channel
    sections) by contraction of the stored per-pair axial responses
    (disk_axial_responses) with the shapes' transverse weights:
    K_T[s, d, k] = E N sum_t sum_pairs (T_cos c_cos + T_sin
    c_sin) (e - local/B^2) + S(d, s) local (the Kummer local term,
    kummer=True; plain sum: kummer=False), no new solve; equal to
    disk_element_kernels. With checkpoints (pair counts <= n_modes,
    distinct), (C, S, D, n) at the sorted checkpoints instead."""
    resp = _check_responses(responses)
    dsys, detectors, terms = resp['system'], resp['detector_objects'], resp['term_objects']
    shapes = _check_shapes(shapes, dsys.radius_cm)
    m, j = resp['modes']['m'], resp['modes']['j']
    M = int(m.size)
    cps = _checkpoints(checkpoints, M)
    Tc, Ts = _detector_table(dsys.radius_cm, detectors, m, j)
    wts, Sl = _shape_tables(dsys, detectors, terms, shapes, m, j, bool(kummer))
    out = _shape_contract(resp, wts, Sl, Tc, Ts, bool(kummer), sorted(set(cps) | {M}))
    if cps:
        return np.stack([out[c] for c in cps])
    return out[M]


def disk_element_kernels(dsys: DiskSystem, detectors, terms, shapes, omega: float, *,
                         n_modes, kummer: bool = True, checkpoints=None) -> np.ndarray:
    """K_T (S, D, n) complex at omega for many disk shapes:
    disk_element_kernel of each shape, with one adjoint per pair and
    omega shared by every shape (disk_axial_responses, then
    disk_shape_kernels: the pairs in blocks, products by real GEMM). With
    checkpoints (pair counts), (C, S, D, n) at the sorted checkpoints."""
    dsys = _check_disk_system(dsys)
    _check_shapes(shapes, dsys.radius_cm)
    _checkpoints(checkpoints, _mode_numbers(n_modes).size)
    resp = disk_axial_responses(dsys, detectors, terms, omega, n_modes=n_modes)
    return disk_shape_kernels(resp, shapes, kummer=kummer, checkpoints=checkpoints)


@dataclass(frozen=True, eq=False)
class DiskZone:
    """A zone of the cylinder: r in [r_lo_cm, r_hi_cm], theta in
    [theta_lo_deg, theta_hi_deg] (degrees, at most one turn), z in
    [z_lo_cm, z_hi_cm]; checked when used: r_hi <= R, the z edges on cell
    faces of the axial mesh (within 1e-12 H), zones disjoint (no overlap of
    positive volume)."""
    r_lo_cm: float
    r_hi_cm: float
    theta_lo_deg: float
    theta_hi_deg: float
    z_lo_cm: float
    z_hi_cm: float

    def __post_init__(self):
        for k in ('r_lo_cm', 'r_hi_cm', 'theta_lo_deg', 'theta_hi_deg', 'z_lo_cm', 'z_hi_cm'):
            object.__setattr__(self, k, _real(getattr(self, k), f'zone {k}'))
        if not 0 <= self.r_lo_cm < self.r_hi_cm:
            raise ValueError(f'zone: needs 0 <= r_lo < r_hi, got [{self.r_lo_cm}, '
                             f'{self.r_hi_cm}] cm')
        if not self.theta_lo_deg < self.theta_hi_deg <= self.theta_lo_deg+360.0:
            raise ValueError(f'zone: needs theta_lo < theta_hi <= theta_lo + 360, got '
                             f'[{self.theta_lo_deg}, {self.theta_hi_deg}] deg')
        if not 0 <= self.z_lo_cm < self.z_hi_cm:
            raise ValueError(f'zone: needs 0 <= z_lo < z_hi, got [{self.z_lo_cm}, '
                             f'{self.z_hi_cm}] cm')

    @property
    def width_deg(self) -> float:
        return self.theta_hi_deg-self.theta_lo_deg

    @property
    def area_cm2(self) -> float:
        """The section's area 0.5 (r_hi^2 - r_lo^2) (theta_hi - theta_lo) (rad)."""
        return 0.5*(self.r_hi_cm**2-self.r_lo_cm**2)*math.radians(self.width_deg)

    def cells(self, radius_cm: float, mesh: Mesh1D) -> tuple[int, int]:
        """(k0, k1): the zone's axial cells k0 <= k < k1; ValueError unless
        r_hi <= R and both z edges lie on cell faces (within 1e-12 H)."""
        if self.r_hi_cm > radius_cm:
            raise ValueError(f'zone r_hi = {self.r_hi_cm} cm outside the disk R = '
                             f'{radius_cm:g} cm')
        left, right = noise_sim._cell_edges(mesh)
        faces = np.concatenate([left[:1], right])
        tol = _ZONE_TOL*mesh.length
        out = []
        for z in (self.z_lo_cm, self.z_hi_cm):
            k = int(np.argmin(np.abs(faces-z)))
            if abs(faces[k]-z) > tol:
                raise ValueError(f'zone edge z = {z} cm is not on a cell face of the axial '
                                 f'mesh (nearest {faces[k]!r})')
            out.append(k)
        return out[0], out[1]

    def contains(self, r_cm, theta_deg) -> np.ndarray:
        """Whether the transverse points lie in the zone's section (edges
        included within 1e-12; the axis r = 0 lies in every sector that
        reaches it)."""
        r = np.asarray(r_cm, dtype=float)
        rel = np.mod(np.asarray(theta_deg, dtype=float)-self.theta_lo_deg, 360.0)
        tt = _ZONE_TOL*360.0
        in_t = (rel <= self.width_deg+tt) | (rel >= 360.0-tt) | (r == 0.0)
        tr = _ZONE_TOL*max(self.r_hi_cm, 1.0)
        return (r >= self.r_lo_cm-tr) & (r <= self.r_hi_cm+tr) & in_t

    def describe(self) -> dict:
        return dict(r_lo_cm=self.r_lo_cm, r_hi_cm=self.r_hi_cm, theta_lo_deg=self.theta_lo_deg,
                    theta_hi_deg=self.theta_hi_deg, z_lo_cm=self.z_lo_cm, z_hi_cm=self.z_hi_cm,
                    area_cm2=self.area_cm2)


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1)-max(a0, b0)


def _zones_overlap(p: DiskZone, q: DiskZone) -> bool:
    if _overlap_len(p.r_lo_cm, p.r_hi_cm, q.r_lo_cm, q.r_hi_cm) <= 0:
        return False
    if _overlap_len(p.z_lo_cm, p.z_hi_cm, q.z_lo_cm, q.z_hi_cm) <= 0:
        return False
    a0 = math.fmod(p.theta_lo_deg, 360.0) % 360.0
    b0 = math.fmod(q.theta_lo_deg, 360.0) % 360.0
    tol = _ZONE_TOL*360.0
    for k in (-1, 0, 1):
        if _overlap_len(a0, a0+p.width_deg, b0+360.0*k, b0+360.0*k+q.width_deg) > tol:
            return True
    return False


def _check_zones(zones, dsys: DiskSystem) -> tuple[tuple, list]:
    try:
        zones = tuple(zones)
    except TypeError:
        raise ValueError('zones must be a sequence of modal.DiskZone') from None
    if not zones or not all(isinstance(z, DiskZone) for z in zones):
        raise ValueError('zones must be a nonempty sequence of modal.DiskZone')
    cells = [z.cells(dsys.radius_cm, dsys.mesh) for z in zones]
    for a in range(len(zones)):
        for b in range(a+1, len(zones)):
            if _zones_overlap(zones[a], zones[b]):
                raise ValueError(f'zones {a} and {b} overlap')
    return zones, cells


def _unique_sorted(v: list, tol: float) -> list:
    out = []
    for x in sorted(v):
        if not out or x-out[-1] > tol:
            out.append(x)
    return out


def _zone_rule(zone: DiskZone, radius_cm: float, detectors, g: int) -> dict:
    """The default transverse rule of a zone: radial panels
    graded toward r = R when the zone reaches the wall (each edge halves
    the distance to R, down to DISK_ZONE_GRADE_MIN_CM, then R), azimuthal
    panels split at every patch arc edge inside the zone, both also split
    at an in-core detector point inside it and at theta_d -+ Delta of a
    standoff detector (with DISK_ZONE_FOOT_GRADING set, a wall zone also
    at each standoff foot point theta_d, graded at theta_d -+ g_f w_d 2^i
    below Delta, w_d = h/sqrt(R (R + h))); radial panels wider than DISK_ZONE_PANEL_MAX_CM
    (when set) split into equal panels; g x g
    Gauss-Legendre nodes per panel, weights r dr dtheta (theta in
    radians)."""
    R = radius_cm
    lo, hi = zone.r_lo_cm, zone.r_hi_cm
    tr = _ZONE_TOL*R
    redges = [lo]
    if hi >= R:
        e = lo
        while R-e > DISK_ZONE_GRADE_MIN_CM:
            e = R-0.5*(R-e)
            redges.append(e)
        redges.append(R)
    else:
        redges.append(hi)
    width = zone.width_deg
    tt = _ZONE_TOL*360.0
    cuts = []
    rcuts = []
    for d in detectors:
        if isinstance(d, DiskPatchDetector):
            cand = d.arc_deg()
        elif isinstance(d, DiskStandoffDetector):
            c = float(_reduce_deg(d.theta_deg))
            dl = d.half_angle_deg(R)
            cand = (c-dl, c+dl)
        else:
            if not (d.r_cm > 0.0 and lo+tr < d.r_cm < hi-tr
                    and bool(zone.contains(d.r_cm, d.theta_deg))):
                continue
            cand = (d.theta_deg,)
            rcuts.append(d.r_cm)
        for c in cand:
            rel = (c-zone.theta_lo_deg) % 360.0
            if tt < rel < width-tt:
                cuts.append(zone.theta_lo_deg+rel)
    if DISK_ZONE_FOOT_GRADING is not None and hi >= R:
        for d in detectors:
            if isinstance(d, DiskStandoffDetector):
                c = float(_reduce_deg(d.theta_deg))
                wd = DISK_ZONE_FOOT_GRADING*math.degrees(
                    d.standoff_cm/math.sqrt(R*(R+d.standoff_cm)))
                dl = d.half_angle_deg(R)
                cand = [c]
                v = wd
                while v < dl:
                    cand += [c-v, c+v]
                    v *= 2.0
                for cv in cand:
                    rel = (cv-zone.theta_lo_deg) % 360.0
                    if tt < rel < width-tt:
                        cuts.append(zone.theta_lo_deg+rel)
    redges = _unique_sorted(redges+rcuts, tr)
    cap = DISK_ZONE_PANEL_MAX_CM
    if cap is not None:
        split = [redges[0]]
        for a, b in zip(redges[:-1], redges[1:]):
            k = max(1, int(math.ceil((b-a)/cap-1e-12)))
            split.extend(a+(b-a)*np.arange(1, k)/k)
            split.append(b)
        redges = [float(v) for v in split]
    tedges = [zone.theta_lo_deg]+_unique_sorted(cuts, tt)+[zone.theta_hi_deg]
    rr, wr = [], []
    for a, b in zip(redges[:-1], redges[1:]):
        x, v = _gl(a, b, g)
        rr.append(x)
        wr.append(v*x)
    tq, wt = [], []
    for a, b in zip(tedges[:-1], tedges[1:]):
        x, v = _gl(a, b, g)
        tq.append(x)
        wt.append(v*(math.pi/180.0))
    rr, wr, tq, wt = (np.concatenate(v) for v in (rr, wr, tq, wt))
    Rg, Tg = np.meshgrid(rr, tq, indexing='ij')
    W = wr[:, None]*wt[None, :]
    return dict(rule='default', nodes_per_panel=int(g), r_edges_cm=np.array(redges),
                theta_edges_deg=np.array(tedges), r_cm=Rg.ravel(), theta_deg=Tg.ravel(),
                weight_cm2=W.ravel(), n_nodes=int(W.size), area_cm2=zone.area_cm2,
                weight_sum_cm2=float(W.sum()))


def _explicit_rule(zone: DiskZone, spec, i: int) -> dict:
    if isinstance(spec, dict):
        try:
            r, t, w = spec['r_cm'], spec['theta_deg'], spec['weight_cm2']
        except KeyError:
            raise ValueError(f'quadrature of zone {i}: a dict needs r_cm, theta_deg and '
                             'weight_cm2') from None
    else:
        try:
            r, t, w = spec
        except (TypeError, ValueError):
            raise ValueError(f'quadrature of zone {i}: (r_cm, theta_deg, weight_cm2) or a '
                             'dict with these keys') from None
    r, t, w = (np.atleast_1d(np.asarray(v, dtype=float)).ravel() for v in (r, t, w))
    if not (r.size == t.size == w.size >= 1):
        raise ValueError(f'quadrature of zone {i}: r_cm, theta_deg and weight_cm2 must have '
                         'one common nonzero length')
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t)) and np.all(np.isfinite(w))
            and np.all(w > 0)):
        raise ValueError(f'quadrature of zone {i}: nodes must be finite and weights positive')
    if not np.all(zone.contains(r, t)):
        raise ValueError(f'quadrature of zone {i}: a node lies outside the zone')
    return dict(rule='explicit', nodes_per_panel=None, r_edges_cm=None, theta_edges_deg=None,
                r_cm=r, theta_deg=t, weight_cm2=w, n_nodes=int(r.size), area_cm2=zone.area_cm2,
                weight_sum_cm2=float(w.sum()))


def _zone_rules(zones, radius_cm: float, detectors, quadrature) -> list:
    if quadrature is None or isinstance(quadrature, (int, np.integer)) \
            and not isinstance(quadrature, (bool, np.bool_)):
        g = DISK_ZONE_NODES if quadrature is None else _count(quadrature, 'quadrature '
                                                                          '(nodes per panel)')
        return [_zone_rule(z, radius_cm, detectors, g) for z in zones]
    try:
        specs = list(quadrature)
    except TypeError:
        raise ValueError('quadrature must be None, a node count per panel, or one node set '
                         'per zone') from None
    if len(specs) != len(zones):
        raise ValueError(f'quadrature: {len(specs)} node sets for {len(zones)} zones')
    return [_explicit_rule(z, q, i) for i, (z, q) in enumerate(zip(zones, specs))]


def disk_zone_kernels(dsys: DiskSystem, detectors, terms, zones, omega_rad_s, *, n_modes,
                      quadrature=None, kummer: bool = True, checkpoints=None) -> dict:
    """Zone kernels of the local-white map on the cylinder:
    A_z(omega) = int_zone k k^H dV, discretized as

        A_z = sum_q w_q sum_{k in zone} K_q[:, k] K_q[:, k]^H/dz_k,

    K_q the element kernel (disk_shape_kernels) of the transverse point
    (r_q, theta_q) of the zone's quadrature (weights w_q of dA = r dr
    dtheta) and the zone's axial cells k, with the detectors' normalization
    and electronics. Hermitian part; PSD by
    noise_field.check_cell_covariance's rule (ValueError otherwise).
    quadrature: None (the default rule with DISK_ZONE_NODES nodes per panel
    and direction: radial panels graded toward r = R where the zone reaches
    the wall, azimuthal panels split at every patch arc edge inside it,
    Gauss-Legendre per panel), a node count g for that rule, or one node
    set per zone ((r_cm, theta_deg, weight_cm2) or a dict with these keys;
    nodes inside the zone, weights > 0). One set of per-pair axial
    responses per omega serves every node; zones with the same nodes share
    their kernels. Returns f_hz, omega_rad_s, A (F, Z, D, D), with
    checkpoints A_checkpoints (C, F, Z, D, D), quadrature (one record per
    zone: rule, panels, nodes, weights, area_cm2, weight_sum_cm2), zone
    cells (k0, k1), y0, backward_error (F, n_modes), n_modes, the band
    flags and descriptions."""
    dsys = _check_disk_system(dsys)
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_disk_detectors(detectors)
    terms = _check_terms(terms)
    zones, cells = _check_zones(zones, dsys)
    pr = _disk_pairs(n_modes)
    M = pr['n_pairs']
    cps = _checkpoints(checkpoints, M)
    stops = sorted(set(cps) | {M})
    R = dsys.radius_cm
    rules = _zone_rules(zones, R, detectors, quadrature)
    # distinct node sets (zones with the same nodes share kernels), concatenated
    sets, owner = {}, []
    for rule in rules:
        key = (rule['r_cm'].tobytes(), rule['theta_deg'].tobytes())
        if key not in sets:
            sets[key] = len(sets)
        owner.append(sets[key])
    order = sorted(sets, key=sets.get)
    starts = np.cumsum([0]+[np.frombuffer(k[0]).size for k in order])
    r_all = np.concatenate([np.frombuffer(k[0]) for k in order])
    t_all = np.concatenate([np.frombuffer(k[1]) for k in order])
    shapes = [disk_point(float(r), float(t)) for r, t in zip(r_all, t_all)]
    Nn = len(shapes)
    m, j = pr['m'], pr['j']
    Tc, Ts = _detector_table(R, detectors, m, j)
    blocks = []
    for b0 in range(0, Nn, DISK_NODE_BLOCK):
        b1 = min(b0+DISK_NODE_BLOCK, Nn)
        blocks.append((b0, b1, _shape_tables(dsys, detectors, terms, shapes[b0:b1], m, j,
                                             bool(kummer))))
    systems = _disk_systems(dsys, pr)
    dz = np.asarray(dsys.mesh.cell_widths, dtype=float)
    D, Z, F = len(detectors), len(zones), omega.size
    A = {s: np.zeros((F, Z, D, D), dtype=complex) for s in stops}
    be = np.empty((F, M))
    for i, w in enumerate(omega):
        resp = _axial_responses(dsys, detectors, terms, float(w), pr, systems)
        be[i] = resp['backward_error']
        for b0, b1, (wts, Sl) in blocks:
            Kd = _shape_contract(resp, wts, Sl, Tc, Ts, bool(kummer), stops)
            for z in range(Z):
                s0 = int(starts[owner[z]])
                q0, q1 = max(s0, b0), min(s0+rules[z]['n_nodes'], b1)
                if q0 >= q1:
                    continue
                k0, k1 = cells[z]
                wq = rules[z]['weight_cm2'][q0-s0:q1-s0]
                scale = np.sqrt(wq[:, None]/dz[None, k0:k1])
                for s, K in Kd.items():
                    X = K[q0-b0:q1-b0, :, k0:k1]*scale[:, None, :]
                    X = np.moveaxis(X, 1, 0).reshape(D, -1)
                    A[s][i, z] += X@X.conj().T
    for s in stops:
        A[s] = 0.5*(A[s]+np.conj(np.swapaxes(A[s], -1, -2)))
        for z in range(Z):
            noise_field.check_cell_covariance(A[s][:, z], f'zone {z} kernel A_z')
    flags = spectra.band_flags(omega, dsys.verified_band_rad_s)
    y0 = _disk_y0(dsys, detectors)
    return dict(f_hz=f_hz, omega_rad_s=omega, A=A[M],
                A_checkpoints=(np.stack([A[c] for c in cps]) if cps else None),
                checkpoints=cps or None, quadrature=rules, zone_cells=cells, y0=y0,
                backward_error=be, backward_error_axes=('f', 'pair'), n_modes=M,
                n_functions=pr['n_functions'], j_last=pr['j_last'], j_next=pr['j_next'],
                kummer=bool(kummer), verified_band_rad_s=dsys.verified_band_rad_s, **flags,
                zones=[z.describe() for z in zones], terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=dsys.describe(),
                orientation='A[f, zone, detector i, detector j], at omega_rad_s = 2 pi f_hz',
                definition=('A_z = sum_q w_q sum_{k in zone} K_q[:, k] K_q[:, k]^H/dz_k '
                            '(Hermitian part), K_q the element kernel of the transverse '
                            'point q (Kummer local term per cell); S_y = sum_z s_z A_z + S_e '
                            'for a local-white map s(x) delta(x1 - x2) piecewise constant '
                            'on the zones'),
                conventions=spectra.conventions())


def disk_map_csd(dsys: DiskSystem, detectors, terms, zones, s, omega_rad_s, *, n_modes,
                 quadrature=None, noise_csd=None) -> dict:
    """The detector CSD of a local-white map piecewise constant on the
    zones: S_y = sum_z s_z A_z + S_e (one-sided per Hz,
    S_ij = E[Y_i conj(Y_j)]), A_z of disk_zone_kernels (Kummer, the given
    quadrature), s (Z,) finite and >= 0, noise_csd an optional (F, D, D)
    S_e; the result passes spectra.check_csd. Returns f_hz, omega_rad_s,
    S_y, S_e, detector_noise, apsd, coherence, phase, s, A (F, Z, D, D),
    quadrature, the band flags and descriptions."""
    zk = disk_zone_kernels(dsys, detectors, terms, zones, omega_rad_s, n_modes=n_modes,
                           quadrature=quadrature)
    v = np.asarray(s)
    if v.dtype == bool or np.iscomplexobj(v) or v.shape != (len(zk['zones']),):
        raise ValueError(f"s must be real with one value per zone ({len(zk['zones'])})")
    v = np.asarray(v, dtype=float)
    if not (np.all(np.isfinite(v)) and np.all(v >= 0)):
        raise ValueError('s must be finite and nonnegative')
    S = np.einsum('z,fzde->fde', v, zk['A'])
    if noise_csd is not None:
        e = spectra.check_csd(noise_csd, 'detector noise CSD S_e')
        if e.shape != S.shape:
            raise ValueError(f'detector noise CSD must be {S.shape}, got {e.shape}')
        S = S+e
    S = spectra.check_csd(S, 'detector CSD S_y')
    s_e = np.zeros(S.shape, dtype=complex) if noise_csd is None else e.copy()
    lo, hi = dsys.verified_band_rad_s
    return dict(f_hz=zk['f_hz'], omega_rad_s=zk['omega_rad_s'], S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(), s=v.copy(), A=zk['A'],
                quadrature=zk['quadrature'], zone_cells=zk['zone_cells'], y0=zk['y0'],
                **spectra.band_flags(zk['omega_rad_s'], dsys.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                n_modes=zk['n_modes'], zones=zk['zones'], terms=zk['terms'],
                detectors=zk['detectors'], system=zk['system'],
                definition='S_y = sum_z s_z A_z + S_e (A_z: disk_zone_kernels)')


# ---------------------------------------------------------------------------
# the standoff point detector
# ---------------------------------------------------------------------------

DISK_STANDOFF_NODES = 16          # Gauss-Legendre nodes per alpha panel
DISK_STANDOFF_PANEL_MAX_RAD = 0.05  # alpha panels wider than this are split equally
DISK_STANDOFF_M_SERIES = 400      # orders of the m-series local factor (rho <= 0.9)
DISK_STANDOFF_RHO_SERIES = 0.9    # the m-series replaces the quadrature up to this rho


def _split_standoff(detectors) -> tuple[list, list]:
    """(indices of patch and in-core detectors, indices of standoff detectors)."""
    std = [i for i, d in enumerate(detectors) if not isinstance(d, DiskStandoffDetector)]
    so = [i for i, d in enumerate(detectors) if isinstance(d, DiskStandoffDetector)]
    return std, so


def disk_standoff_factors(radius_cm: float, detector: DiskStandoffDetector, m,
                          j) -> tuple[np.ndarray, np.ndarray]:
    """(T_cos, T_sin) of a standoff detector: amp cos(m theta_d), amp sin(m
    theta_d) (0 at m = 0), amp = N_mn j_mn J_{m+1}(j_mn) (the pair's wall
    current is (amp/R) {cos, sin}(m theta') D_g phi_mn,g(z')); the order-m
    alpha moment of the Lambertian kernel is in the row (disk_standoff_moments)."""
    R = _positive(radius_cm, 'radius_cm')
    if not isinstance(detector, DiskStandoffDetector):
        raise ValueError('detector must be a modal.DiskStandoffDetector')
    m = np.asarray(m)
    j = np.asarray(j, dtype=float)
    amp = disk_norm(m, j, R)*j*jv(m+1, j)
    c, s = _cos_sin_deg(m*detector.theta_deg)
    return amp*c, np.where(m == 0, 0.0, amp*s)


def _standoff_half_rule(R: float, h: float, delta: float, nodes: int | None = None):
    """(alpha nodes, weights) on [0, Delta]: edges 0, (h/R) 2^i (i = -2, -1,
    ...) below Delta, Delta; panels wider than DISK_STANDOFF_PANEL_MAX_RAD
    split equally; DISK_STANDOFF_NODES Gauss-Legendre nodes per panel."""
    g = DISK_STANDOFF_NODES if nodes is None else int(nodes)
    edges = [0.0]
    e = (h/R)*0.25
    while e < delta:
        edges.append(e)
        e *= 2.0
    edges.append(delta)
    return _alpha_rule(edges, g)


def _alpha_rule(edges, g: int):
    xs, ws = [], []
    cap = DISK_STANDOFF_PANEL_MAX_RAD
    for a, b in zip(edges[:-1], edges[1:]):
        if not b > a:
            continue
        k = max(1, int(math.ceil((b-a)/cap-1e-12)))
        for i in range(k):
            x, w = _gl(a+(b-a)*i/k, a+(b-a)*(i+1)/k, g)
            xs.append(x)
            ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


def _standoff_w(R: float, h: float, alpha, zlo, zhi) -> np.ndarray:
    """W_k(alpha) (len(alpha), ..., n): the Lambertian kernel K = A/(pi (B^2 +
    zeta^2)^(3/2)) integrated over each cell's zeta = z' - z_d in [zlo, zhi]
    (zlo, zhi broadcast as (..., n)), A = h - 2 (R + h) s, B^2 = h^2 + 4 R (R +
    h) s, s = sin^2(alpha/2) (no cancellation); the zeta integral A/(pi B^2)
    [zeta/sqrt(B^2 + zeta^2)], for a cell on one side of the detector as
    A (b - a)(b + a)/(pi s_a s_b (b s_a + a s_b)), s_x = sqrt(B^2 + x^2)."""
    al = np.asarray(alpha, dtype=float)
    sn = np.sin(0.5*al)**2
    A = h-2.0*(R+h)*sn
    B2 = h*h+4.0*R*(R+h)*sn
    shp = al.shape+(1,)*np.ndim(zlo)
    A, B2 = A.reshape(shp), B2.reshape(shp)
    a = np.asarray(zlo, dtype=float)
    b = np.asarray(zhi, dtype=float)
    sa = np.sqrt(B2+a*a)
    sb = np.sqrt(B2+b*b)
    same = (a*b) > 0.0
    den = np.where(same, b*sa+a*sb, 1.0)
    w_same = A*(b-a)*(b+a)/(math.pi*sa*sb*den)
    w_diff = A/(math.pi*B2)*(b/sb-a/sa)
    return np.where(same, w_same, w_diff)


def _standoff_faces(mesh: Mesh1D, z_d: float) -> tuple[np.ndarray, np.ndarray]:
    """(zeta_lo, zeta_hi) (n,) of every cell relative to z_d on ONE face array
    (the first cell's left edge, then every cell's right edge), so that
    neighbouring cells share their face exactly and the cell integrals tile
    [0, H] (the per-cell centre -+ width/2 edges differ by an ulp, a gap or
    overlap the kernel's peak at a small standoff resolves). For a detector
    in an end cell (z_d at or beyond that cell's inner face) the end face is
    the core end exactly, 0 or H: the mesh's own end face can lie an ulp
    outside [0, H] (slab_1d(100, 120): 100.00000000000001), and a detector
    at z_d = H would integrate that sliver at the kernel's peak. Every other
    detector keeps the mesh's faces bit for bit (the sliver's share there is
    below 1e-14 relative)."""
    left, right = noise_sim._cell_edges(mesh)
    faces = np.concatenate([left[:1], right])
    if z_d <= faces[1]:
        faces[0] = 0.0
    if z_d >= faces[-2]:
        faces[-1] = float(mesh.length)
    faces = faces-z_d
    return faces[:-1], faces[1:]


def _so_moments_rm(R: float, mesh: Mesh1D, h: float, z_d: float, m_max: int,
                   nodes: int | None = None) -> np.ndarray:
    """C_m,k (m_max + 1, n) = int_(-Delta)^Delta W_k(alpha) cos(m alpha) dalpha
    on the axial mesh for the wall radius R (the kernel is even in alpha:
    twice the half rule)."""
    delta = 2.0*math.asin(math.sqrt(h/(2.0*(R+h))))
    x, w = _standoff_half_rule(R, h, delta, nodes)
    lo, hi = _standoff_faces(mesh, z_d)
    W = _standoff_w(R, h, x, lo, hi)                                  # (nx, n)
    ms = np.arange(int(m_max)+1)
    c = np.cos(ms[:, None]*x[None, :])                                 # (m, nx)
    out = 2.0*(c*w[None, :])@W
    if not np.all(np.isfinite(out)):
        raise FloatingPointError(f'non-finite standoff moments (standoff h = {h!r} cm, '
                                 f'z_d = {z_d!r} cm, wall radius {R!r} cm): the kernel '
                                 'is not representable in double precision there')
    return out


def _so_moments(dsys: DiskSystem, h: float, z_d: float, m_max: int,
                nodes: int | None = None) -> np.ndarray:
    """C_m,k (m_max + 1, n) = int_(-Delta)^Delta W_k(alpha) cos(m alpha) dalpha
    (the kernel is even in alpha: twice the half rule). FloatingPointError
    on non-finite moments, as _so_moments_rm."""
    out = _so_moments_rm(dsys.radius_cm, dsys.mesh, h, z_d, m_max, nodes)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError(f'non-finite standoff moments (standoff h = {h!r} cm, '
                                 f'z_d = {z_d!r} cm)')
    return out


def standoff_moments(radius_cm: float, mesh: Mesh1D, standoff_cm: float, z_cm: float,
                     m) -> np.ndarray:
    """(len(m), n): the order-m alpha moments of the Lambertian kernel of a
    standoff point at (R + h, z_d) per axial cell of mesh, C_m,k =
    int_(-Delta)^Delta W_k(alpha) cos(m alpha) dalpha, Delta = arccos(R/(R +
    h)) (the arithmetic of disk_standoff_moments, which calls the same
    code; used by fv2d's r-z geometry). R > 0,
    h > 0, 0 <= z_d <= H, m nonnegative integers in any order."""
    R = _positive(radius_cm, 'radius_cm')
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a Mesh1D (the axial mesh on [0, H])')
    h = _positive(standoff_cm, 'standoff_cm')
    z = _real(z_cm, 'z_cm')
    if not 0.0 <= z <= float(mesh.length):
        raise ValueError(f'standoff point z = {z} cm outside [0, {float(mesh.length):g}]')
    m = np.atleast_1d(np.asarray(m))
    if m.size == 0 or not np.issubdtype(m.dtype, np.integer) or np.any(m < 0):
        raise ValueError('m must be nonnegative integers')
    C = _so_moments_rm(R, mesh, h, z, int(m.max()))
    return C[m.ravel()].copy()


def disk_standoff_moments(dsys: DiskSystem, detector: DiskStandoffDetector, m) -> np.ndarray:
    """(len(m), n): the detector's order-m alpha moments of the Lambertian
    kernel per axial cell, C_m,k = int_(-Delta)^Delta W_k(alpha) cos(m alpha)
    dalpha (its axial row of order m is w_g D_g C_m,k)."""
    dsys = _check_disk_system(dsys)
    if not isinstance(detector, DiskStandoffDetector):
        raise ValueError('detector must be a modal.DiskStandoffDetector')
    detector.check(dsys.height_cm)
    m = np.atleast_1d(np.asarray(m))
    if m.size == 0 or not np.issubdtype(m.dtype, np.integer) or np.any(m < 0):
        raise ValueError('m must be nonnegative integers')
    C = _so_moments(dsys, detector.standoff_cm, detector.z_cm, int(m.max()))
    return C[m.ravel()].copy()


def _poisson(rho: float, one_minus: float, phi) -> np.ndarray:
    """P(rho, phi) = (1 - rho^2)/(1 - 2 rho cos phi + rho^2), with 1 - 2 rho
    cos phi + rho^2 = (1 - rho)^2 + 4 rho sin^2(phi/2) (no cancellation)."""
    return one_minus*(1.0+rho)/(one_minus*one_minus+4.0*rho*np.sin(0.5*np.asarray(phi))**2)


def _so_point_quadrature(dsys: DiskSystem, h: float, z_ds, theta_d: float, r,
                         t) -> np.ndarray:
    """(len(z_ds), P, n): int W_k(alpha) P(rho, theta_d + alpha - theta_x)/(2 pi)
    dalpha over [-Delta, Delta] for points at rho = r/R in (0.9, 1): per point
    the mirrored half-rule edges, plus a split at the point alpha_c of
    [-Delta, Delta] nearest alpha* = reduce(theta_x - theta_d), graded at
    alpha_c -+ (1 - rho) 2^i (i >= -2); panels capped at
    DISK_STANDOFF_PANEL_MAX_RAD, DISK_STANDOFF_NODES Gauss-Legendre nodes
    each; the zeta integral per face (the cell value the difference of the
    face values)."""
    R = dsys.radius_cm
    r = np.atleast_1d(np.asarray(r, dtype=float))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    delta = 2.0*math.asin(math.sqrt(h/(2.0*(R+h))))
    half = [0.0]
    e = (h/R)*0.25
    while e < delta:
        half.append(e)
        e *= 2.0
    base = set([-v for v in half]+half+[-delta, delta])
    cap = DISK_STANDOFF_PANEL_MAX_RAD
    g = DISK_STANDOFF_NODES
    X, Wg = leggauss(g)
    faces = []
    for z in z_ds:
        lo, hi = _standoff_faces(dsys.mesh, z)
        faces.append(np.concatenate([lo[:1], hi]))
    zf = np.array(faces)                                               # (Z, n + 1)
    out = np.empty((len(z_ds), r.size, dsys.n))
    panels, asts, oms = [], [], []
    for p in range(r.size):
        om = (R-r[p])/R
        ast = math.radians(float(_reduce_deg(t[p]-theta_d)))
        ac = min(max(ast, -delta), delta)
        edges = set(base)
        edges.add(ac)
        e = om*0.25
        while e < 2.0*delta:
            for v in (ac-e, ac+e):
                if -delta < v < delta:
                    edges.add(v)
            e *= 2.0
        ed = sorted(edges)
        pp = []
        for a, b in zip(ed[:-1], ed[1:]):
            if not b > a:
                continue
            k = max(1, int(math.ceil((b-a)/cap-1e-12)))
            for i in range(k):
                pp.append((a+(b-a)*i/k, a+(b-a)*(i+1)/k))
        panels.append(pp)
        asts.append(ast)
        oms.append(om)
    chunk = 16
    for c0 in range(0, r.size, chunk):
        idx = range(c0, min(c0+chunk, r.size))
        npan = max(len(panels[p]) for p in idx)
        A_ = np.zeros((len(idx), npan))
        B_ = np.zeros((len(idx), npan))
        for i, p in enumerate(idx):
            pa = np.array(panels[p])
            A_[i, :len(pa)] = pa[:, 0]
            B_[i, :len(pa)] = pa[:, 1]
        hw = 0.5*(B_-A_)
        x = (hw[..., None]*X+0.5*(A_+B_)[..., None]).reshape(len(idx), -1)   # (P, Na)
        w = (hw[..., None]*Wg).reshape(len(idx), -1)
        ast = np.array([asts[p] for p in idx])[:, None]
        om = np.array([oms[p] for p in idx])[:, None]
        rho = 1.0-om
        P = om*(1.0+rho)/(om*om+4.0*rho*np.sin(0.5*(x-ast))**2)/(2.0*math.pi)
        sn = np.sin(0.5*x)**2
        Aa = h-2.0*(R+h)*sn
        B2 = h*h+4.0*R*(R+h)*sn
        c = w*P*Aa/(math.pi*B2)                                         # (P, Na)
        F = zf[None, None]/np.sqrt(B2[..., None, None]+zf[None, None]**2)   # (P, Na, Z, nf)
        Gf = np.einsum('pa,pazf->pzf', c, F)
        out[:, c0:c0+len(idx)] = np.transpose(Gf[..., 1:]-Gf[..., :-1], (1, 0, 2))
    return out


def _so_point_profiles(dsys: DiskSystem, h: float, z_ds, theta_d: float, r, t, g,
                       moments: list) -> np.ndarray:
    """(len(z_ds), P, n): S_k of points (r, t) (g the transverse weight per
    point) for the detectors at (h, z_d, theta_d): the m-series sum_(m <=
    DISK_STANDOFF_M_SERIES) eps'_m rho^m cos(m (theta_d - theta_x)) C_m,k for
    rho <= 0.9 (eps'_0 = 1/(2 pi), else 1/pi), the graded quadrature for 0.9 <
    rho < 1, g W_k(alpha*) at rho = 1 (0 off the visible arc)."""
    R = dsys.radius_cm
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    g = np.asarray(g, dtype=float)
    out = np.zeros((len(z_ds), r.size, dsys.n))
    rho = r/R
    ser = rho <= DISK_STANDOFF_RHO_SERIES
    if ser.any():
        ms = np.arange(DISK_STANDOFF_M_SERIES+1)
        eps = np.where(ms == 0, 1.0/(2.0*math.pi), 1.0/math.pi)
        c, _ = _cos_sin_deg(ms[None, :]*(theta_d-t[ser])[:, None])      # (Ps, m)
        coef = g[ser][:, None]*eps[None, :]*rho[ser][:, None]**ms[None, :]*c
        for i in range(len(z_ds)):
            out[i, ser] = coef@moments[i][:ms.size]
    delta = 2.0*math.asin(math.sqrt(h/(2.0*(R+h))))
    edge = ~ser & (r >= R)
    for p in np.flatnonzero(edge):
        ast = math.radians(float(_reduce_deg(t[p]-theta_d)))
        if abs(ast) < delta:
            for i, z in enumerate(z_ds):
                lo, hi = _standoff_faces(dsys.mesh, z)
                out[i, p] = g[p]*_standoff_w(R, h, np.array([ast]), lo, hi)[0]
    quad = np.flatnonzero(~ser & ~edge)
    if quad.size:
        out[:, quad] = g[quad][None, :, None]*_so_point_quadrature(dsys, h, z_ds, theta_d,
                                                                   r[quad], t[quad])
    return out


def _so_shape_profile(dsys: DiskSystem, det: DiskStandoffDetector, shape: DiskShape,
                      cross_section: bool, moments: np.ndarray) -> np.ndarray:
    """(n,) closed-form S_k of one shape (a channel by the section rule)."""
    R = dsys.radius_cm
    if shape.kind == 'point':
        g = float(_psi01(shape.r_cm, R, J01)) if cross_section else 1.0
        return _so_point_profiles(dsys, det.standoff_cm, [det.z_cm], det.theta_deg,
                                  [shape.r_cm], [shape.theta_deg], [g], [moments])[0, 0]
    xp, yp, xm, ym, w = _section_rule(shape)
    x, y = np.concatenate([xp, xm]), np.concatenate([yp, ym])
    rr, tt = _polar(x, y)
    ww = np.concatenate([w, w])
    g = ww*(_psi01(rr, R, J01) if cross_section else 1.0)
    prof = _so_point_profiles(dsys, det.standoff_cm, [det.z_cm], det.theta_deg, rr, tt, g,
                              [moments])[0]
    return prof.sum(axis=0)


def disk_standoff_local_factor(dsys: DiskSystem, detector: DiskStandoffDetector,
                               shape: DiskShape, *, cross_section: bool,
                               n_modes=None) -> np.ndarray:
    """S_k (n,) of a standoff detector and a disk shape: the Kummer local
    term's per-cell factor, K^(0)[d, t, k] = S_k sum_g w_g b_t,g,k. Closed
    form (n_modes None): S_k = g int_(-Delta)^Delta W_k(alpha) P(rho, theta_d +
    alpha - theta_x)/(2 pi) dalpha, P the disk's Poisson kernel, g = psi_01(r_x)
    (cross-section term) or 1, by the m-series for rho <= 0.9, the graded
    quadrature above, g W_k(alpha*) at rho = 1; a channel by the section rule.
    With n_modes, its pair series sum_p (T_cos c_cos + T_sin c_sin) C_(m_p),k/B_p^2."""
    dsys = _check_disk_system(dsys)
    if not isinstance(detector, DiskStandoffDetector):
        raise ValueError('detector must be a modal.DiskStandoffDetector')
    detector.check(dsys.height_cm)
    shape = _check_disk_shape(shape, 'disk shape')
    R = dsys.radius_cm
    shape.check(R)
    if n_modes is not None:
        pr = _disk_pairs(n_modes)
        Tc, Ts = disk_standoff_factors(R, detector, pr['m'], pr['j'])
        cc, cs = disk_source_weights(R, shape, pr['m'], pr['j'], cross_section=cross_section)
        C = _so_moments(dsys, detector.standoff_cm, detector.z_cm, int(pr['m'].max()))
        f = (Tc*cc+Ts*cs)/(pr['j']/R)**2
        return f@C[pr['m']]
    C = _so_moments(dsys, detector.standoff_cm, detector.z_cm, DISK_STANDOFF_M_SERIES)
    return _so_shape_profile(dsys, detector, shape, bool(cross_section), C)


def _so_shape_profiles(dsys: DiskSystem, detectors, shapes, cross_section: bool) -> np.ndarray:
    """(D_so, S, n) closed-form S_k of every (standoff detector, shape);
    points grouped by detector azimuth and standoff (the heights at once)."""
    R = dsys.radius_cm
    out = np.empty((len(detectors), len(shapes), dsys.n))
    pts = [i for i, s in enumerate(shapes) if s.kind == 'point']
    groups = {}
    for k, d in enumerate(detectors):
        d.check(dsys.height_cm)
        groups.setdefault((d.standoff_cm, float(_reduce_deg(d.theta_deg))), []).append(k)
    mom = {}
    for d in detectors:
        key = (d.standoff_cm, d.z_cm)
        if key not in mom:
            mom[key] = _so_moments(dsys, d.standoff_cm, d.z_cm, DISK_STANDOFF_M_SERIES)
    if pts:
        r = np.array([shapes[i].r_cm for i in pts])
        t = np.array([shapes[i].theta_deg for i in pts])
        g = _psi01(r, R, J01) if cross_section else np.ones(r.size)
        for (h, _), ks in groups.items():
            zs = [detectors[k].z_cm for k in ks]
            prof = _so_point_profiles(dsys, h, zs, detectors[ks[0]].theta_deg, r, t, g,
                                      [mom[(h, z)] for z in zs])
            for i, k in enumerate(ks):
                out[k][pts] = prof[i]
    for i, sh in enumerate(shapes):
        if sh.kind != 'point':
            for k, d in enumerate(detectors):
                out[k, i] = _so_shape_profile(dsys, d, sh, cross_section,
                                              mom[(d.standoff_cm, d.z_cm)])
    return out


def _so_families(dsys: DiskSystem, detectors) -> tuple[list, np.ndarray, np.ndarray]:
    """([(h, z_d)] per family, family index per detector, group weights (V,
    G)): a family shares the standoff, the height and the group weights."""
    keys, fam = [], []
    W = []
    for d in detectors:
        d.check(dsys.height_cm)
        w = tuple(float(v) for v in d.group_weights(dsys.G))
        key = (d.standoff_cm, d.z_cm, w)
        if key not in keys:
            keys.append(key)
            W.append(w)
        fam.append(keys.index(key))
    return [(k[0], k[1]) for k in keys], np.array(fam, dtype=int), np.array(W, dtype=float)


def _so_y0(dsys: DiskSystem, detectors) -> np.ndarray:
    """y0 (D_so,): T_cos,01 r_d,0^T phi0_z, r_d,0[g, k] = w_g D_g C_0,k."""
    R = dsys.radius_cm
    G, n = dsys.G, dsys.n
    Dg = flowing._group_arrays(dsys.fundamental.medium)['D']
    phi0 = dsys.fundamental.phi0.reshape(G, n)
    out = np.empty(len(detectors))
    for i, d in enumerate(detectors):
        d.check(dsys.height_cm)
        C0 = _so_moments(dsys, d.standoff_cm, d.z_cm, 0)[0]
        w = d.group_weights(G)
        t1 = float(disk_standoff_factors(R, d, np.array([0]), np.array([J01]))[0][0])
        out[i] = t1*float(sum(w[g]*Dg[g]*(C0@phi0[g]) for g in range(G)))
    return out


def _disk_y0(dsys: DiskSystem, detectors) -> np.ndarray:
    """y0 (D,) of any detectors ('own' needs y0 > 0)."""
    std, so = _split_standoff(detectors)
    if not so:
        return _disk_rows(dsys, detectors)[1]
    y0 = np.empty(len(detectors))
    if std:
        y0[std] = _disk_rows(dsys, [detectors[i] for i in std])[1]
    y0[so] = _so_y0(dsys, [detectors[i] for i in so])
    for i in so:
        d = detectors[i]
        if d.normalization == 'own' and not y0[i] > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {y0[i]} is not '
                             "positive ('own' normalization)")
    return y0


def disk_static_readings(dsys: DiskSystem, detectors) -> np.ndarray:
    """y0 (D,): each detector's reading of phi0 = psi_01 phi0_z (absolute,
    no electronics): the static outward current through a patch, the mean
    static flux of an in-core detector, the static scalar flux at a
    standoff point."""
    dsys = _check_disk_system(dsys)
    detectors = _check_disk_detectors(detectors)
    std, so = _split_standoff(detectors)
    if not so:
        return _disk_static_readings_std(dsys, detectors)
    y0 = np.empty(len(detectors))
    if std:
        y0[std] = _disk_static_readings_std(dsys, [detectors[i] for i in std])
    y0[so] = _so_y0(dsys, [detectors[i] for i in so])
    return y0


def _so_forcing_beta(dsys: DiskSystem, Bt, W: np.ndarray) -> np.ndarray:
    """beta (T, V, n): sum_g w_g,v b_t,g,k (the neutron part of each forcing)."""
    G, n = dsys.G, dsys.n
    out = np.zeros((len(Bt), W.shape[0], n), dtype=complex)
    for t, b in enumerate(Bt):
        for g in range(G):
            out[t] += W[:, g][:, None]*b[None, g*n:(g+1)*n]
    return out


def _so_rows(dsys: DiskSystem, W: np.ndarray, mom: np.ndarray, m: int) -> np.ndarray:
    """(V, G n) the families' axial rows of order m: w_g D_g C_m,k."""
    G, n = dsys.G, dsys.n
    Dg = flowing._group_arrays(dsys.fundamental.medium)['D']
    rows = np.zeros((W.shape[0], G*n))
    for g in range(G):
        rows[:, g*n:(g+1)*n] = (W[:, g]*Dg[g])[:, None]*mom[:, m, :]
    return rows


def _so_family_tables(dsys: DiskSystem, so_dets, m_max: int):
    fams, fam, W = _so_families(dsys, so_dets)
    mtot = max(int(m_max), DISK_STANDOFF_M_SERIES)
    mom = np.array([_so_moments(dsys, h, z, mtot) for h, z in fams])     # (V, mtot + 1, n)
    return fams, fam, W, mom


def _axial_responses(dsys: DiskSystem, detectors, terms, w: float, pr: dict,
                     systems: list) -> dict:
    """_axial_responses_std; with standoff detectors also their per-pair
    responses of the order-m rows (keys so_e (M, T, V, n), so_moments (V,
    m + 1, n), so_beta (T, V, n), so_family, so_index, std_index); e, local,
    rows and row_index then refer to the other detectors."""
    std, so = _split_standoff(detectors)
    if not so:
        return _axial_responses_std(dsys, detectors, terms, w, pr, systems)
    G, n, C = dsys.G, dsys.n, dsys.C
    M, T = pr['n_pairs'], len(terms)
    if std:
        base = _axial_responses_std(dsys, [detectors[i] for i in std], terms, w, pr, systems)
    else:
        base = dict(kind='disk_axial_responses', omega=w, e=np.zeros((M, T, 0, n), complex),
                    local=np.zeros((T, 0, n), complex), rows=np.zeros((0, G*n)),
                    row_index=np.zeros(0, dtype=int), backward_error=np.zeros(M),
                    n_modes=M, n_functions=pr['n_functions'], j_last=pr['j_last'],
                    j_next=pr['j_next'],
                    modes=dict(m=pr['m'].copy(), n=pr['n'].copy(), j=pr['j'].copy()))
    od = [detectors[i] for i in so]
    fams, fam, W, mom = _so_family_tables(dsys, od, int(pr['m'].max()))
    Bt = [_term_forcing(dsys, t, None, w) for t in terms]
    beta = _so_forcing_beta(dsys, Bt, W)
    V = len(fams)
    e = np.empty((M, T, V, n), dtype=complex)
    be = np.array(base['backward_error'], dtype=float)
    for p in range(M):
        rows_p = _so_rows(dsys, W, mom, int(pr['m'][p]))
        Y, bej, _ = noise_field._adjoint(systems[p], rows_p, w)
        be[p] = _worst(be[p], float(np.max(bej)))
        for t_i, b in enumerate(Bt):
            e[p, t_i] = (Y*b[:, None]).T.reshape(V, G+C, n).sum(axis=1)
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(be))):
        raise FloatingPointError(f'non-finite standoff axial responses at omega = {w}')
    out = dict(base)
    out.update(y0=_disk_y0(dsys, detectors), backward_error=be, system=dsys,
               detector_objects=tuple(detectors), term_objects=terms, std_index=std,
               so_index=so, so_family=fam, so_families=fams, so_weights=W, so_e=e,
               so_moments=mom, so_beta=beta,
               axes=dict(e=('pair', 'term', 'row', 'cell'), local=('term', 'row', 'cell'),
                         so_e=('pair', 'term', 'family', 'cell'),
                         so_moments=('family', 'order m', 'cell'),
                         so_beta=('term', 'family', 'cell')),
               definition=('e, local: the patch and in-core rows (row_index over std_index); '
                           'so_e[p, t, v, k] = r_v,m_p^T A_p^{-1} b_t,k, r_v,m[g, k] = w_g D_g '
                           'C_m,k (the standoff family v, order m_p of pair p); Kummer local '
                           'reading of the standoff rows C_m,k so_beta[t, v, k], so_beta = '
                           'sum_g w_g b_t,g,k'))
    return out


def _shape_contract_so(resp: dict, wts: list, Slso, Tc: np.ndarray, Ts: np.ndarray,
                       kummer: bool, stops: list) -> dict:
    """{stop: K (S, D_so, n)} of the standoff detectors (as _shape_contract_std
    with the order-m rows: the pair part F (e_so - C_m,k beta/B^2), the
    closed-form S_k beta)."""
    e, mom, beta, fam = resp['so_e'], resp['so_moments'], resp['so_beta'], resp['so_family']
    so = resp['so_index']
    dets = [resp['detector_objects'][i] for i in so]
    y0 = resp['y0'][so]
    w = resp['omega']
    R = resp['system'].radius_cm
    mvec = resp['modes']['m']
    M, T, V, n = e.shape
    D, S = len(so), wts[0][0].shape[1]
    B2 = (resp['modes']['j']/R)**2
    acc = np.zeros((S, D, n), dtype=complex)
    raw = {}
    p0 = 0
    for stop in stops:
        for c0 in range(p0, stop, DISK_SHAPE_CHUNK):
            c1 = min(c0+DISK_SHAPE_CHUNK, stop)
            for t in range(T):
                E = e[c0:c1, t]
                if kummer:
                    lam = np.transpose(mom[:, mvec[c0:c1], :], (1, 0, 2))*beta[t][None]
                    E = E-lam/B2[c0:c1, None, None]
                E = E[:, fam]
                cc, cs = wts[t]
                acc += _real_left(cc[c0:c1].T, Tc[c0:c1, :, None]*E)
                acc += _real_left(cs[c0:c1].T, Ts[c0:c1, :, None]*E)
        raw[stop] = acc.copy()
        p0 = stop
    own = np.array([d.normalization == 'own' for d in dets])
    out = {}
    for stop, K in raw.items():
        if kummer:
            for t in range(T):
                K += np.transpose(Slso[t], (1, 0, 2))*beta[t][fam][None, :, :]
        if own.any():
            K[:, own, :] = K[:, own, :]/y0[own][None, :, None]
        for k, d in enumerate(dets):
            if d.electronics is not None:
                K[:, k, :] = K[:, k, :]*d.electronics_factor(w)
        if not np.all(np.isfinite(K)):
            raise FloatingPointError(f'non-finite standoff shape kernel at omega = {w}')
        out[stop] = K
    return out


def _shape_contract(resp: dict, wts: list, Sl, Tc: np.ndarray, Ts: np.ndarray, kummer: bool,
                    stops: list) -> dict:
    """_shape_contract_std, with the standoff detectors (if any) by
    _shape_contract_so; Sl then {'std': ..., 'so': ...}."""
    if 'so_index' not in resp:
        return _shape_contract_std(resp, wts, Sl, Tc, Ts, kummer, stops)
    std, so = resp['std_index'], resp['so_index']
    dets = resp['detector_objects']
    S, n = wts[0][0].shape[1], resp['system'].n
    out = {s: np.empty((S, len(dets), n), dtype=complex) for s in stops}
    if std:
        sub = dict(resp, y0=resp['y0'][std], detector_objects=tuple(dets[i] for i in std))
        Ks = _shape_contract_std(sub, wts, None if Sl is None else Sl['std'], Tc[:, std],
                                 Ts[:, std], kummer, stops)
        for s in stops:
            out[s][:, std] = Ks[s]
    Ko = _shape_contract_so(resp, wts, None if Sl is None else Sl['so'], Tc[:, so],
                            Ts[:, so], kummer, stops)
    for s in stops:
        out[s][:, so] = Ko[s]
    return out


def _disk_element_kernels(dsys: DiskSystem, detectors, terms, shapes, w: float,
                          pr: dict, systems: list, kummer: bool, checkpoints=()):
    """_disk_element_kernels_std; standoff detectors (if any) by the
    response contraction (disk_axial_responses, _shape_contract)."""
    std, so = _split_standoff(detectors)
    if not so:
        return _disk_element_kernels_std(dsys, detectors, terms, shapes, w, pr, systems,
                                         kummer, checkpoints)
    M = pr['n_pairs']
    D, n = len(detectors), dsys.n
    cps = sorted(set(int(c) for c in checkpoints))
    Ks = [np.empty((D, n), dtype=complex) for _ in shapes]
    Kc = {c: [np.empty((D, n), dtype=complex) for _ in shapes] for c in cps}
    be = 0.0
    if std:
        sd = [detectors[i] for i in std]
        a, b, be = _disk_element_kernels_std(dsys, sd, terms, shapes, w, pr, systems, kummer,
                                             checkpoints)
        for s_i in range(len(shapes)):
            Ks[s_i][std] = a[s_i]
            for c in cps:
                Kc[c][s_i][std] = b[c][s_i]
    od = [detectors[i] for i in so]
    resp = _axial_responses(dsys, od, terms, w, pr, systems)
    for sh in shapes:
        sh.check(dsys.radius_cm)
    Tc, Ts = _detector_table(dsys.radius_cm, od, pr['m'], pr['j'])
    wts, Sl = _shape_tables(dsys, od, terms, list(shapes), pr['m'], pr['j'], bool(kummer))
    out = _shape_contract(resp, wts, Sl, Tc, Ts, bool(kummer), sorted(set(cps) | {M}))
    for s_i in range(len(shapes)):
        Ks[s_i][so] = out[M][s_i]
        for c in cps:
            Kc[c][s_i][so] = out[c][s_i]
    be = _worst(be, float(np.max(resp['backward_error'])))
    return Ks, Kc, be


def _so_kernel(dsys: DiskSystem, sources, od, omega, pr: dict, cps: list, kummer: bool,
               method: str, keep_modes: bool, systems: list):
    """(K, K0, Kc, Km, K0m, be) of standoff detectors od for disk_kernel
    (normalization and electronics included)."""
    R = dsys.radius_cm
    M = pr['n_pairs']
    flat = _disk_flat(dsys, sources)
    nT, S, D = len(flat), len(sources), len(od)
    E = _source_matrix(nT, flat, S)
    fams, fam, W, mom = _so_family_tables(dsys, od, int(pr['m'].max()))
    Tc, Ts = _detector_table(R, od, pr['m'], pr['j'])
    cc = np.empty((M, nT))
    cs = np.empty((M, nT))
    cache = {}
    for t_i, f in enumerate(flat):
        key = (id(f[3]), _is_cross_section(f[1]))
        if key not in cache:
            cache[key] = disk_source_weights(R, f[3], pr['m'], pr['j'],
                                             cross_section=_is_cross_section(f[1]))
        cc[:, t_i], cs[:, t_i] = cache[key]
    B2 = (pr['j']/R)**2
    Sk = None
    if kummer:
        Sk = np.empty((D, nT, dsys.n))
        lc = {}
        for t_i, f in enumerate(flat):
            for k, d in enumerate(od):
                key = (k, f[0], _is_cross_section(f[1]))
                if key not in lc:
                    lc[key] = _so_shape_profile(dsys, d, f[3], _is_cross_section(f[1]),
                                                mom[fam[k]])
                Sk[k, t_i] = lc[key]
    y0 = _so_y0(dsys, od)
    own = np.array([d.normalization == 'own' for d in od])
    for k, d in enumerate(od):
        if own[k] and not y0[k] > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {y0[k]} is not '
                             "positive ('own' normalization)")
    F_ = len(omega)
    K = np.empty((F_, D, S), dtype=complex)
    K0 = np.zeros((F_, D, S), dtype=complex)
    be = np.empty((F_, M))
    Kc = np.empty((len(cps), F_, D, S), dtype=complex) if cps else None
    Km = np.empty((F_, M, D, S), dtype=complex) if keep_modes else None
    K0m = np.zeros((F_, M, D, S), dtype=complex) if keep_modes else None
    V = len(fams)
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(dsys, f[1], f[2], w) for f in flat])
        beta = _so_forcing_beta(dsys, [B[:, t] for t in range(nT)], W)        # (T, V, n)
        acc = np.zeros((D, S), dtype=complex)
        ci = 0
        for p in range(M):
            mp = int(pr['m'][p])
            rows_p = _so_rows(dsys, W, mom, mp)
            Q, be[k, p] = _disk_mode_solve(systems[p], rows_p, np.arange(V), rows_p, B, w,
                                           method)
            F = Tc[p][:, None]*cc[p][None, :]+Ts[p][:, None]*cs[p][None, :]
            Kp = (F*Q[fam])@E
            if keep_modes:
                Km[k, p] = Kp
            if kummer:
                Qloc = np.einsum('vk,tvk->vt', mom[:, mp, :], beta)[fam]
                K0p = (F*Qloc)@E/B2[p]
                acc += Kp-K0p
                if keep_modes:
                    K0m[k, p] = K0p
            else:
                acc += Kp
            if ci < len(cps) and cps[ci] == p+1:
                Kc[ci, k] = acc
                ci += 1
        if kummer:
            K0[k] = np.einsum('dtk,tdk->dt', Sk, beta[:, fam, :])@E
            if Kc is not None:
                Kc[:, k] += K0[k][None]
        K[k] = acc+K0[k]
        K[k] = _finish(K[k], y0, own, od, w)
        K0[k] = _finish(K0[k], y0, own, od, w)
        if Kc is not None:
            Kc[:, k] = _finish(Kc[:, k], y0, own, od, w)
        if keep_modes:
            Km[k] = _finish(Km[k], y0, own, od, w)
            K0m[k] = _finish(K0m[k], y0, own, od, w)
        if not np.all(np.isfinite(K[k])):
            raise FloatingPointError(f'non-finite standoff kernel at omega = {w}')
    return K, K0, Kc, Km, K0m, be, y0


def disk_kernel(dsys: DiskSystem, sources, detectors, omega_rad_s, *, n_modes,
                kummer: bool = True, method: str = 'adjoint', checkpoints=None,
                keep_modes: bool = False) -> dict:
    """K[omega, detector, source] per unit source amplitude on the cylinder
    by the FV route: the first n_modes pairs (m, n) in ascending j_mn (all
    pairs below a cut), each axial problem solved by noise_field (one splu
    of the pair's FV block per omega; method 'adjoint' (default) or
    'forward'), with the Kummer local term (kummer=True):

        K = sum_{pairs <= M} (K_mn - K_mn^(0)) + K^(0),
        K_mn[d, s] = E N sum_t (T_cos c_cos + T_sin c_sin) r_d^T A_mn^{-1} b_t.

    Detectors: patches, in-core and standoff detectors (a standoff
    detector's row is of the pair's order m, r_d,m = w_g D_g C_m,k, and its
    local term sum_k S_k sum_g w_g b_t,g,k). Returns the keys of kernel
    (omega_rad_s, f_hz, K, K_local, backward_error (F, n_modes),
    K_checkpoints (C, F, D, S) at the sorted pair-count checkpoints, K_modes
    / K_local_modes with keep_modes, the band and advected flags,
    point_in_z_own_cell, y0, units, descriptions) and modes (m, n, j of the
    pairs), n_modes (pairs), n_functions (cos and sin apart), j_last and
    j_next (the cut lies between them)."""
    dsys = _check_disk_system(dsys)
    det = _check_disk_detectors(detectors)
    std, so = _split_standoff(det)
    if not so:
        return _disk_kernel_std(dsys, sources, detectors, omega_rad_s, n_modes=n_modes,
                                kummer=kummer, method=method, checkpoints=checkpoints,
                                keep_modes=keep_modes)
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_disk_sources(sources)
    pr = _disk_pairs(n_modes)
    M = pr['n_pairs']
    cps = _checkpoints(checkpoints, M)
    od = [det[i] for i in so]
    res = None
    if std:
        res = _disk_kernel_std(dsys, sources, [det[i] for i in std], omega_rad_s,
                               n_modes=n_modes, kummer=kummer, method=method,
                               checkpoints=checkpoints, keep_modes=keep_modes)
    K_, K0_, Kc_, Km_, K0m_, be_, y0_ = _so_kernel(dsys, sources, od, omega, pr, cps,
                                                   bool(kummer), method, bool(keep_modes),
                                                   _disk_systems(dsys, pr))
    D, S = len(det), len(sources)

    def merge(a_std, a_so, axis):
        shape = list(a_so.shape)
        shape[axis] = D
        out = np.empty(shape, dtype=a_so.dtype)
        idx = [slice(None)]*len(shape)
        idx[axis] = so
        out[tuple(idx)] = a_so
        if std:
            idx[axis] = std
            out[tuple(idx)] = a_std
        return out

    g = (lambda k: None) if res is None else (lambda k: res[k])
    K = merge(g('K'), K_, 1)
    K0 = merge(g('K_local'), K0_, 1)
    Kc = merge(g('K_checkpoints'), Kc_, 2) if cps else None
    Km = merge(g('K_modes'), Km_, 2) if keep_modes else None
    K0m = merge(g('K_local_modes'), K0m_, 2) if keep_modes else None
    y0 = merge(g('y0'), y0_, 0)
    be = be_ if res is None else np.maximum(res['backward_error'], be_)
    own_cell = np.zeros((D, S), dtype=bool)
    if res is not None:
        own_cell[std] = res['point_in_z_own_cell']
    flags = spectra.band_flags(omega, dsys.verified_band_rad_s)
    adv_res = noise_sim.advected_omega_res(dsys.fundamental)
    adv = np.array([s.advected for s in sources])
    above = np.zeros((omega.size, S), dtype=bool)
    if adv.any():
        bound = adv_res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if adv_res is not None:
        adv_res = dict(adv_res, sources=[s.name for s in sources if s.advected])
    units = [[f'({d.unit()}) per unit source amplitude ({noise_sim.UNIT_TEXT[s.unit]})'
              for s in sources] for d in det]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, K_local=K0, n_modes=M,
                n_functions=pr['n_functions'], j_last=pr['j_last'], j_next=pr['j_next'],
                modes=dict(m=pr['m'].copy(), n=pr['n'].copy(), j=pr['j'].copy()),
                kummer=bool(kummer), method=method, y0=y0, backward_error=be,
                backward_error_axes=('f', 'pair'), checkpoints=cps or None,
                K_checkpoints=Kc, K_modes=Km, K_local_modes=K0m,
                verified_band_rad_s=dsys.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=adv_res,
                point_in_z_own_cell=own_cell,
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in det], system=dsys.describe(),
                definition=('K = sum_{pairs <= M} (K_mn - K_mn^(0)) + K^(0) (Kummer; plain: '
                            'sum K_mn); K_mn = E N sum_t (T_cos c_cos + T_sin c_sin) '
                            'r^T A_mn^{-1} b_t (standoff rows of order m); pairs in '
                            'ascending j_mn'),
                conventions=spectra.conventions())


def disk_local_kernel(dsys: DiskSystem, sources, detectors, omega_rad_s, *,
                      n_modes=None) -> np.ndarray:
    """K^(0) (F, D, S) of disk_kernel (normalization and electronics
    included), with S(d, t) in closed form (n_modes None) or as its series
    over the first n_modes pairs (standoff detectors: the per-cell S_k,
    disk_standoff_local_factor)."""
    dsys = _check_disk_system(dsys)
    det = _check_disk_detectors(detectors)
    std, so = _split_standoff(det)
    if not so:
        return _disk_local_kernel_std(dsys, sources, detectors, omega_rad_s, n_modes=n_modes)
    _, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_disk_sources(sources)
    D, S = len(det), len(sources)
    out = np.empty((omega.size, D, S), dtype=complex)
    if std:
        out[:, std] = _disk_local_kernel_std(dsys, sources, [det[i] for i in std],
                                             omega_rad_s, n_modes=n_modes)
    od = [det[i] for i in so]
    flat = _disk_flat(dsys, sources)
    nT = len(flat)
    E = _source_matrix(nT, flat, S)
    fams, fam, W, mom = _so_family_tables(dsys, od, 0)
    Sk = np.empty((len(od), nT, dsys.n))
    for t_i, f in enumerate(flat):
        for k, d in enumerate(od):
            Sk[k, t_i] = (disk_standoff_local_factor(dsys, d, f[3],
                                                     cross_section=_is_cross_section(f[1]),
                                                     n_modes=n_modes) if n_modes is not None
                          else _so_shape_profile(dsys, d, f[3], _is_cross_section(f[1]),
                                                 mom[fam[k]]))
    y0 = _so_y0(dsys, od)
    own = np.array([d.normalization == 'own' for d in od])
    for k, w in enumerate(omega):
        B = np.column_stack([_term_forcing(dsys, f[1], f[2], w) for f in flat])
        beta = _so_forcing_beta(dsys, [B[:, t] for t in range(nT)], W)
        K0 = np.einsum('dtk,tdk->dt', Sk, beta[:, fam, :])@E
        out[k][so] = _finish(K0, y0, own, od, w)
    return out


# ---------------------------------------------------------------------------
# disk forms: image formula, Bessel series, Helmholtz Green's functions
# ---------------------------------------------------------------------------

def _disk_points(r_cm, theta_deg, R: float) -> tuple[np.ndarray, np.ndarray]:
    r, t = np.broadcast_arrays(np.atleast_1d(np.asarray(r_cm, dtype=float)),
                               np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    r, t = r.ravel(), t.ravel()
    if np.any(~np.isfinite(r)) or np.any(~np.isfinite(t)) or np.any(r < 0) or np.any(r > R):
        raise ValueError(f'points must lie in the disk 0 <= r <= R = {R:g} cm')
    return r, t


def disk_laplace_green(r_cm, theta_deg, r0_cm: float, theta0_deg: float, *,
                       radius_cm: float) -> np.ndarray:
    """The Dirichlet Green's function of -Laplacian on the disk (the image
    formula), G = (1/2 pi) ln(|R^2 - z conj(z0)|/(R |z - z0|)), z = r
    e^{i theta}, at the points (r, theta broadcast); the source point
    excluded (ValueError)."""
    R = _positive(radius_cm, 'radius_cm')
    r, t = _disk_points(r_cm, theta_deg, R)
    r0, t0 = _disk_points(r0_cm, theta0_deg, R)
    if r0[0] >= R:
        raise ValueError('the source must lie inside the disk (r0 < R)')
    c, s = _cos_sin_deg(t)
    c0, s0 = _cos_sin_deg(t0)
    z = r*c+1j*r*s
    z0 = complex(r0[0]*float(c0[0]), r0[0]*float(s0[0]))
    dist = np.abs(z-z0)
    if np.any(dist == 0):
        raise ValueError('disk_laplace_green: a point coincides with the source')
    return np.log(np.abs(R*R-z*np.conj(z0))/(R*dist))/(2.0*math.pi)


def _disk_series(r, t, r0: float, t0: float, R: float, m_max: int, n_max: int,
                 weight) -> np.ndarray:
    """sum over m <= m_max, n <= n_max of (psi_cos psi_cos + psi_sin psi_sin)
    (r, r0) weight(j); weight(j) per zero (array)."""
    ur, inv = np.unique(r, return_inverse=True)
    out = np.zeros(r.size, dtype=complex)
    for m in range(m_max+1):
        z = bessel_zeros(m, n_max)
        N2 = disk_norm(m, z, R)**2
        a0 = jv(m, z*r0/R)
        base = N2*a0*weight(z)
        Sm = np.array([np.sum(base*jv(m, z*rv/R)) for rv in ur])[inv]
        if m == 0:
            out += Sm
        else:
            c, s = _cos_sin_deg(m*t)
            c0, s0 = (float(v) for v in _cos_sin_deg(m*t0))
            out += Sm*(c*c0+s*s0)
    return out


def disk_laplace_series(r_cm, theta_deg, r0_cm: float, theta0_deg: float, *,
                        radius_cm: float, m_max: int, n_max: int) -> np.ndarray:
    """The Bessel series of the disk's Laplacian Green's function, sum over
    m = 0..m_max and n = 1..n_max of (psi_mn,cos(r) psi_mn,cos(r0) +
    psi_mn,sin(r) psi_mn,sin(r0))/B_mn^2 (a rectangular truncation; the
    check of disk_laplace_green)."""
    R = _positive(radius_cm, 'radius_cm')
    r, t = _disk_points(r_cm, theta_deg, R)
    r0, t0 = _disk_points(r0_cm, theta0_deg, R)
    m_max, n_max = _count(m_max, 'm_max', 0), _count(n_max, 'n_max')
    return _disk_series(r, t, float(r0[0]), float(t0[0]), R, m_max, n_max,
                        lambda z: (R/z)**2).real


def disk_helmholtz_centred(r_cm, kappa, *, radius_cm: float) -> np.ndarray:
    """The Dirichlet Green's function of -Laplacian + kappa^2 on the disk for
    a source on the axis: (1/2 pi)[K0(kappa r) - K0(kappa R) I0(kappa r)/
    I0(kappa R)] (kappa complex, Re kappa >= 0 after the principal root of
    kappa^2; r > 0)."""
    R = _positive(radius_cm, 'radius_cm')
    r = np.atleast_1d(np.asarray(r_cm, dtype=float)).ravel()
    if np.any(~(r > 0)) or np.any(r > R):
        raise ValueError(f'points must satisfy 0 < r <= R = {R:g} cm')
    k = complex(kappa)
    k = np.sqrt(k*k)
    a, c = k*r, k*R
    # K0(a) - K0(c) I0(a)/I0(c), with the scaled functions (no overflow)
    t1 = kve(0, a)*np.exp(-a)
    t2 = kve(0, c)*np.exp(-c)*(ive(0, a)/ive(0, c))*np.exp(abs(a.real)-abs(c.real))
    return (t1-t2)/(2.0*math.pi)


def disk_helmholtz_series(r_cm, theta_deg, r0_cm: float, theta0_deg: float, kappa, *,
                          radius_cm: float, m_max: int, n_max: int) -> np.ndarray:
    """The Kummer-accelerated Bessel series of the disk's Helmholtz
    (-Laplacian + kappa^2) Green's function: the image formula
    (disk_laplace_green) plus sum over m <= m_max, n <= n_max of psi psi
    [1/(B^2 + kappa^2) - 1/B^2] (a rectangular truncation; on the axis only
    m = 0 contributes)."""
    R = _positive(radius_cm, 'radius_cm')
    r, t = _disk_points(r_cm, theta_deg, R)
    r0, t0 = _disk_points(r0_cm, theta0_deg, R)
    m_max, n_max = _count(m_max, 'm_max', 0), _count(n_max, 'n_max')
    k2 = complex(kappa)**2
    lap = disk_laplace_green(r, t, float(r0[0]), float(t0[0]), radius_cm=R)

    def wfun(z):
        b2 = (z/R)**2
        return -k2/(b2*(b2+k2))

    return lap+_disk_series(r, t, float(r0[0]), float(t0[0]), R, m_max, n_max, wfun)


def _log_ik(m_max: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(log I_m(x), log K_m(x)), m = 0..m_max, for complex x (Re x >= 0, x !=
    0), (m_max + 1, x.size): I_0, I_1, K_0, K_1 from the scaled scipy
    functions; I_{m+1}/I_m by the backward (Miller) recurrence of the ratio,
    K_{m+1}/K_m by the forward one, accumulated as logarithms (no overflow
    at large m). Checked against scipy's ive/kve wherever those are finite
    and normal (relative 1e-10; RuntimeError otherwise)."""
    x = np.asarray(x, dtype=complex).ravel()
    if np.any(x == 0) or np.any(x.real < 0):
        raise ValueError('_log_ik needs x != 0 with Re x >= 0')
    sc = np.abs(x.real)
    lI = np.empty((m_max+1, x.size), dtype=complex)
    lK = np.empty((m_max+1, x.size), dtype=complex)
    lI[0] = np.log(ive(0, x))+sc
    lK[0] = np.log(kve(0, x))-x
    if m_max >= 1:
        lI[1] = np.log(ive(1, x))+sc
        lK[1] = np.log(kve(1, x))-x
    if m_max >= 2:
        top = m_max+64+int(2*np.max(np.abs(x)))
        rho = x/(2.0*(top+1))
        ratios = np.empty((m_max, x.size), dtype=complex)    # ratios[m] = I_{m+1}/I_m
        for m in range(top, 0, -1):
            rho = 1.0/(2.0*m/x+rho)                          # now I_m/I_{m-1}
            if m-1 < m_max:
                ratios[m-1] = rho
        lI[2:] = lI[1][None, :]+np.cumsum(np.log(ratios[1:m_max]), axis=0)
        sig = np.exp(lK[1]-lK[0])                            # K_1/K_0
        for m in range(1, m_max):
            sig = 1.0/sig+2.0*m/x                            # K_{m+1}/K_m
            lK[m+1] = lK[m]+np.log(sig)
    with np.errstate(all='ignore'):
        for m in range(m_max+1):
            di, dk = ive(m, x), kve(m, x)
            for d, l, s in ((di, lI[m], sc), (dk, lK[m], -x)):
                ok = np.isfinite(d) & (np.abs(d) > 1e-280) & (np.abs(d) < 1e280)
                if np.any(ok):
                    ref = np.log(d[ok])+(s[ok] if np.ndim(s) else s)
                    if np.max(np.abs(np.exp(l[ok]-ref)-1.0)) > _LOG_IK_CHECK:
                        raise RuntimeError(f'_log_ik: recurrence off scipy at m = {m}')
    return lI, lK


def disk_radial_green(m_max: int, r_cm, r0_cm: float, kappa, *,
                      radius_cm: float) -> np.ndarray:
    """(m_max + 1, npts) the radial Green's function of azimuthal order m of
    -Laplacian + kappa^2 on the disk, I_m(kappa r_<)[K_m(kappa r_>) -
    K_m(kappa R) I_m(kappa r_>)/I_m(kappa R)] (0 <= r <= R, 0 < r0 < R;
    log-domain Bessel recurrences, _log_ik). On the axis r = 0 the limit:
    order 0 gives K_0(kappa r0) - K_0(kappa R) I_0(kappa r0)/I_0(kappa R),
    every higher order exactly 0."""
    R = _positive(radius_cm, 'radius_cm')
    m_max = _count(m_max, 'm_max', 0)
    r = np.atleast_1d(np.asarray(r_cm, dtype=float)).ravel()
    r0 = float(r0_cm)
    axis = r == 0                       # I_0(0) = 1, I_m(0) = 0 for m >= 1
    if np.any(~(r >= 0)) or np.any(r > R) or not 0 < r0 < R:
        raise ValueError(f'disk_radial_green needs 0 <= r <= R and 0 < r0 < R = {R:g} cm')
    k = complex(kappa)
    k = complex(np.sqrt(k*k))
    if np.any(axis):
        out = np.zeros((m_max+1, r.size), dtype=complex)
        lI, lK = _log_ik(0, k*np.array([r0, R]))
        out[0, axis] = np.exp(lK[0, 0])-np.exp(lK[0, 1]+lI[0, 0]-lI[0, 1])
        if not np.all(axis):
            out[:, ~axis] = disk_radial_green(m_max, r[~axis], r0, kappa, radius_cm=R)
        return out
    rl, rg = np.minimum(r, r0), np.maximum(r, r0)
    vals, inv = np.unique(np.concatenate([rl, rg, [R]]), return_inverse=True)
    lI, lK = _log_ik(m_max, k*vals)
    inv = np.asarray(inv).ravel()
    nr = r.size
    ia, ib, ic = inv[:nr], inv[nr:2*nr], inv[2*nr]
    Ia, Ib, Ic = lI[:, ia], lI[:, ib], lI[:, ic][:, None]
    Kb, Kc = lK[:, ib], lK[:, ic][:, None]
    return np.exp(Ia+Kb)-np.exp(Kc+Ia+Ib-Ic)


def disk_helmholtz_green(r_cm, theta_deg, r0_cm: float, theta0_deg: float, kappa, *,
                         radius_cm: float, m_max: int) -> np.ndarray:
    """The Dirichlet Green's function of -Laplacian + kappa^2 on the disk by
    its azimuthal series, (1/2 pi) sum_{m <= m_max} eps_m (cos m theta cos m
    theta0 + sin m theta sin m theta0) g_m(r, r0), eps_0 = 1, eps_m = 2, g_m
    of disk_radial_green."""
    R = _positive(radius_cm, 'radius_cm')
    m_max = _count(m_max, 'm_max', 0)
    r, t = _disk_points(r_cm, theta_deg, R)
    g = disk_radial_green(m_max, r, r0_cm, kappa, radius_cm=R)
    out = g[0].astype(complex)
    for m in range(1, m_max+1):
        c, s = _cos_sin_deg(m*t)
        c0, s0 = (float(v) for v in _cos_sin_deg(m*float(theta0_deg)))
        out = out+2.0*g[m]*(c*c0+s*s0)
    return out/(2.0*math.pi)


def _static_local_operator(q: dict, omega: float) -> np.ndarray:
    """(G, G) A(omega) of the static-fuel closed forms, -D Lap phi + A phi =
    s: one group A = -D b1_buckling2 (literature, precursors eliminated); two
    groups [[Sigma_1, -nu_sigma_f2(omega)], [-Sigma_R, Sigma_2]]
    (literature.b5_cross_sections)."""
    if q['G'] == 1:
        b2 = literature.b1_buckling2(omega, D=q['D'], sigma_a=q['sigma_a'],
                                     nu_sigma_f=q['nu_sigma_f'], beta=q['beta'],
                                     lam=q['lam'], v=q['v'])
        return np.array([[-q['D']*complex(b2)]])
    S1, S2, nsf2 = literature.b5_cross_sections(
        omega, D1=float(q['D'][0]), D2=float(q['D'][1]),
        nu_sigma_f1=float(q['nu_sigma_f'][0]), nu_sigma_f2=float(q['nu_sigma_f'][1]),
        sigma_a1=float(q['sigma_a'][0]), sigma_a2=float(q['sigma_a'][1]),
        sigma_r=q['sigma_r'], beta=q['beta'], lam=q['lam'], v1=float(q['v'][0]),
        v2=float(q['v'][1]))
    return np.array([[complex(S1), -complex(nsf2)], [-q['sigma_r'], complex(S2)]])


def disk_static_fuel_green(r_cm, theta_deg, z_cm, r0_cm: float, theta0_deg: float,
                           z0_cm: float, omega: float, *, radius_cm: float,
                           height_cm: float, medium: dict, precursors: list[dict],
                           route: str = 'transverse', n_modes=None, q_max=None,
                           m_max=None) -> np.ndarray:
    """The static-fuel (u = 0) 3-D Green's matrix of the cylinder r <= R, 0
    <= z <= H (zero flux on every boundary) as the msrnoise response R[i,
    g, h] in group g at (r_i, theta_i, z_i) to a unit point source in group
    h at (r0, theta0, z0) (R = -G_D), by closed forms only. route
    'transverse': the first n_modes pairs (ascending j_mn), (psi_cos psi_cos
    + psi_sin psi_sin) times the axial closed form (literature.b1_green /
    b5_green_matrix, D form) in sigma_a,g + D_g B_mn^2; route 'axial':
    sine modes q = 1..q_max in z, (2/H) sin(q pi z/H) sin(q pi z0/H) times
    the disk's transverse Green's matrix of -D Lap + A + D (q pi/H)^2,
    V diag(g_kappa_k) V^{-1} D^{-1} with D^{-1}(A + D (q pi/H)^2) = V
    diag(kappa_k^2) V^{-1} (one group: g_kappa/D), g_kappa the azimuthal
    series disk_helmholtz_green with m_max orders. A: _static_local_operator.
    Model limits as static_fuel_green (one family; 2-G chi (1, 0))."""
    if route not in ROUTES:
        raise ValueError(f'route must be one of {ROUTES}, got {route!r}')
    R = _positive(radius_cm, 'radius_cm')
    H = _positive(height_cm, 'height_cm')
    q = _static_params(medium, precursors)
    r, t, z = (np.ravel(v) for v in np.broadcast_arrays(
        np.atleast_1d(np.asarray(r_cm, dtype=float)),
        np.atleast_1d(np.asarray(theta_deg, dtype=float)),
        np.atleast_1d(np.asarray(z_cm, dtype=float))))
    r, t = _disk_points(r, t, R)
    r0, t0, z0 = float(r0_cm), float(theta0_deg), float(z0_cm)
    if np.any((z < 0) | (z > H)) or not 0 <= z0 <= H or not 0 < r0 < R:
        raise ValueError('points and source must lie in the cylinder (0 < r0 < R)')
    w = float(omega)
    if not np.isfinite(w):
        raise ValueError('omega must be finite')
    G = q['G']
    Dv = np.atleast_1d(np.asarray(q['D'], dtype=float))
    out = np.zeros((r.size, G, G), dtype=complex)
    if route == 'transverse':
        if n_modes is None:
            raise ValueError("route 'transverse' needs n_modes")
        pr = _disk_pairs(n_modes)
        for m, j in zip(pr['m'], pr['j']):
            pc = disk_psi(m, j, r, t, R)*float(disk_psi(m, j, r0, t0, R))
            if m > 0:
                pc = pc+disk_psi(m, j, r, t, R, 'sin')*float(disk_psi(m, j, r0, t0, R, 'sin'))
            Gm = _green_1d(q, z, z0, w, H, Dv*(float(j)/R)**2)
            out += pc[:, None, None]*Gm
        return -out
    if q_max is None or m_max is None:
        raise ValueError("route 'axial' needs q_max and m_max")
    q_max, m_max = _count(q_max, 'q_max'), _count(m_max, 'm_max', 0)
    A = _static_local_operator(q, w)
    Dinv = np.diag(1.0/Dv)
    for qq in range(1, q_max+1):
        chi = (2.0/H)*np.sin(qq*math.pi*z/H)*math.sin(qq*math.pi*z0/H)
        Mq = Dinv@A+(qq*math.pi/H)**2*np.eye(G)
        lam, V = np.linalg.eig(Mq)
        Vi = np.linalg.inv(V)
        gk = np.array([disk_helmholtz_green(r, t, r0, t0, np.sqrt(complex(lk)), radius_cm=R,
                                            m_max=m_max) for lk in lam])      # (G, npts)
        T = np.einsum('gk,kp,kh->pgh', V, gk, Vi@Dinv)
        out += chi[:, None, None]*T
    return out
