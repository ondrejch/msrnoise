"""Space-resolved noise responses on 1-D slabs:
detector rows, the importance (transposed) solve, the kernel by the adjoint
or the forward route, the ex-core face-current detector and the batched
finite-volume Green's map.

Conventions (those of :mod:`msrnoise.noise_sim` and :mod:`msrnoise.spectra`):
harmonic exp(+i omega t), s = i omega; kernels ``K[f, detector, mode]``
evaluated at omega_rad_s = 2 pi f_hz; the state layout of
``flowing.coupled_block`` (phi_1..phi_G, C_1..C_C, each one value per
cell; a stagnant system's ``operators.noise_block`` is the same layout for
one group); phi0 in the unit-production normalization of the references,
integral nu_sigma_f phi0 dx = 1 per unit transverse area (not watts).

Linear response. ``A(omega) x = b`` is the system's full FV block
(``system_block``: ``flowing.coupled_block`` with the system's faces, or
``operators.noise_block`` for a stagnant system), x the cell averages of
(delta phi_g, delta C_i). A detector d is a real row r_d over the neutron
unknowns (``detector_row``; zero on the precursor unknowns) with group
weights w_dg, and

    y_d(omega) = E_d(omega) N_d r_d^T x,

E_d the electronics (only when given, ``detector.electronics_response``:
gain exp(-i omega delay)/(1 + i omega tau)), N_d = 1 (``absolute``) or
1/y0_d (``own``, y0_d = r_d^T x0 > 0, x0 = phi0). For a mode s with forcing
b_s (``noise_sim.Mode.forcing``, the full-block right-hand side [b_n; b_C])

    K[d, s] = E_d N_d r_d^T A^{-1} b_s = E_d N_d y_d^T b_s,

with the importance y_d = A(omega)^{-T} r_d: the TRANSPOSE, not the
conjugate transpose (the bilinear adjoint; the Hermitian form of
``tfm.frequency`` is y = conj(Psi)). The adjoint route factors A once per
omega and makes one transposed solve per detector (``splu(A).solve(r,
trans='T')``); the forward route is ``noise_sim.mode_responses`` (one
solve per mode, the reduced precursor-eliminated operator for a stagnant
system) with the same rows.

Detector rows: ``noise_sim.Detector`` functionals written as rows (uniform:
dx_i/L; window: overlap_i/sum overlap; point: 1 in the cell containing x),
times w_g in group g's block; and the ex-core ``FaceCurrent`` (zero-flux
faces only): the outward current J_out,g = 2 D_g phi_b,g/dx_b at the face
cell b (the FV half-cell current of ``flowing.leakage``; exact counterpart
J(0) on the left face and -J(L) on the right one, J = +D phi'), weighted by
w_g. Group weights carry any detector response and frequency-independent
attenuation (for example w_g = d_sens sigma_f,g/584.3 b, user
supplied); under ``own`` only their ratios matter.

Green's map (``green_map``): M[g, i, h, k](omega), the FV response in cell
i, group g to a unit-strength box source in group h, cell k (density
1/dx_k; ``flowing.box_source``), i.e. -``flowing.fv_green_function(...,
form='D')``. The box is the 3-point point source at the cell
centre x_c,k, so its exact counterpart is ``flowing.point_source_response
(..., x=x_i, x0=x_c,k, group=h)``. Any medium (no critical state needed),
any omega.

Source covariances and space-resolved CSDs.
A perturbation field p(x, omega), piecewise constant on cells,
forces ``b = sum_k p_k b_{T,k}``, b_{T,k} the forcing of a term set T with
the shape e_k (1 in cell k). Terms: ``noise_sim.Term`` (absorption, fission,
source) with the uniform shape, and ``RemovalTerm`` (a change delta of
scatter[g, h], from h into g, g != h: b_h = -delta phi0_h, b_g = +delta
phi0_h), one shared amplitude unit. ``void_terms`` is the void element per
unit void-fraction fluctuation: relative absorption -c_a, fission -c_f and
removal -c_r (defaults 1: the salt's cross sections scale with its density;
delta D, a velocity change and slip are not modelled). The element kernel
(``element_kernel``) is K_T[d, k] = E_d N_d y_d^T b_{T,k} (D x n; one LU,
the importance of each detector). With Sigma_p[k, l] = (1/(dx_k dx_l))
int_k int_l S_p(x1, x2, omega) dx2 dx1, the cell-averaged covariance of p
(one-sided per Hz),

    S_y(omega) = K_T Sigma_p K_T^H + S_e         (``field_csd``)

with the covariance builders ``local_white`` (C1: S_p = sigma^2 delta(x1 -
x2), Sigma_p = diag(sigma_k^2/dx_k)), ``propagating`` (C2: S_p = S_in
exp(-i k (x1 - x2)) exp(-|x1 - x2|/l) on a window W, k = omega/u_p, l in
(0, inf]; exact cell averages in edge-referenced closed forms whose factors
all have modulus <= 1; at l = inf the rank-1 factor w_k = exp(-i k x_m)
(l_k/dx_k) sinc(k l_k/2) of each cell's part in W, and S_y = S_in m m^H, m
= K_T w) and ``explicit_covariance`` (C3: Hermitian PSD matrices, checked
by ``check_cell_covariance``: Hermitian as ``spectra.check_csd``, PSD by
the scale-invariant smallest eigenvalue >= -1e-12 x the largest).
``exact_propagating_csd`` is the independent exact route of C2 on the
full window: S_y = (S_in/pi) int_{-pi/2}^{pi/2} y(k - tan(theta)/l)
y(.)^H d theta by Gauss-Legendre in theta (S_in y(k) y(k)^H at l = inf), y
the detector responses (rows of the exact cell averages) to the exact
forcing exp(-i k' x) of ``flowing.propagating_reference_cell_averages``.
A propagating covariance is flagged ``propagating_unverified`` per omega
on a mesh coarser than 1024 cells of 100/1024 cm, above 30 rad/s, and,
for a term set holding a fission term, above ``noise_sim.advected_omega_res``
(the delayed-neutron source carried in the void's own pattern; every omega
when that bound is undefined). Nothing is removed.

Exact-route checks. ``exact_local_white_csd``
is the independent exact route of a local-white covariance, S_y = int
sigma^2(x0) Y(x0) Y(x0)^H dx0 by Gauss-Legendre in x0, Y_d(x0) the exact
response of detector d (exact functionals of ``flowing.point_source_response``)
to the term set's forcing concentrated at x0 (point values of the exact
critical state). ``field_csd`` also returns ``exact_route_checked`` (F,),
True where the call lies in a domain that an exact-route check covers (a row
of ``EXACT_ROUTE_DOMAINS``: the eight common configurations C8 by value, the
detector set D_1D, a covariance class, a term class, a mesh and an omega
interval), with its record ``exact_route_verification``
(``exact_route_record``); ``propagating_unverified`` is unchanged. The
limits of four rows (R3, R4, R5, and R8) were set after the results; the
comment above ``FISSION_VOID_CLASSES`` gives the earlier rows and what failed.

Both exact routes carry the supplied system's normalization:
they reconstruct the exact critical state
at unit production and scale it by ``phi0_scale`` c = P(phi0)/P(exact) (P
the production integral), so for ``system.scaled(c)`` their APSDs scale as
``field_csd``'s; a phi0 that is not a positive multiple of the exact state
(per-group shape discrepancy above ``PHI0_SHAPE_RTOL``) is refused.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import nnls
from scipy.sparse.linalg import splu

from . import detector as detector_mod
from . import flowing, noise_sim, operators, spectra
from .mesh import Mesh1D

FACE_SIDES = ('left', 'right')
METHODS = ('adjoint', 'forward')
FACE_CURRENT_KIND = 'face_current'


# ---------------------------------------------------------------------------
# ex-core face-current detector
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FaceCurrent:
    """Ex-core detector of a 1-D slab: the outward neutron current through a
    zero-flux face, sum_g w_g J_out,g, J_out,g = 2 D_g phi_b,g/dx_b (b the
    face cell; FV half-cell current). face: 'left' (x = 0) or 'right'
    (x = L); groups: a group index or one weight per group (None: group 0
    for one group, required for G >= 2); normalization 'absolute' | 'own'
    (delta J/J0); electronics: None or a dict of
    detector.electronics_response arguments, applied only when given.
    Refused (ValueError, when used) on a face that is not zero_flux."""
    name: str
    face: str
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        if self.face not in FACE_SIDES:
            raise ValueError(f'face current {self.name!r}: face must be one of '
                             f'{FACE_SIDES}, got {self.face!r}')
        if self.normalization not in noise_sim.NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {noise_sim.NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', noise_sim._electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups', noise_sim._groups_spec(
                self.groups, f'detector {self.name!r}'))

    @property
    def kind(self) -> str:
        return FACE_CURRENT_KIND

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return noise_sim._weights(self.groups, G, f'detector {self.name!r}')

    def cell(self, mesh: Mesh1D) -> int:
        """The face cell b: 0 on the left face, n - 1 on the right one."""
        return 0 if self.face == 'left' else mesh.n_cells-1

    def check_face(self, system: noise_sim.NoiseSystem) -> None:
        """ValueError unless the system's face is zero_flux (on a
        reflecting face the current is zero by construction)."""
        noise_sim.refuse_cell_system(system, 'noise_field.FaceCurrent.check_face')
        f = system.faces[FACE_SIDES.index(self.face)]
        if f != 'zero_flux':
            raise ValueError(f'face current {self.name!r}: the {self.face} face '
                             f'is {f!r}; a face current needs a zero_flux face')

    def electronics_factor(self, omega) -> np.ndarray:
        """E(omega) = gain exp(-i omega delay)/(1 + i omega tau); 1 without
        electronics."""
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return detector_mod.electronics_response(w, **self.electronics)

    @property
    def display_name(self) -> str:
        return self.name if self.electronics is None else f'{self.name}+electronics'

    def unit(self) -> str:
        u = ('outward face current sum_g w_g J_out,g (the flux unit, per unit '
             'transverse area) per unit production normalization ('
             + noise_sim.PHI0_NORMALIZATION + ')' if self.normalization == 'absolute'
             else 'delta J / J0 (dimensionless; J0 the same current of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, system: noise_sim.NoiseSystem | None = None) -> dict:
        d = dict(name=self.name, display_name=self.display_name, kind=self.kind,
                 face=self.face, normalization=self.normalization, unit=self.unit(),
                 electronics=None if self.electronics is None else dict(self.electronics),
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int)
                         else list(self.groups)),
                 functional=('outward current J_out,g = 2 D_g phi_b,g/dx_b at the '
                             'face cell b (FV half-cell current of a zero_flux '
                             "face; exact counterpart J(0) on the left face, -J(L) "
                             "on the right, J = +D phi')"),
                 model=('ex-core detector: the neutron current leaving the slab '
                        'through a zero_flux face; group weights carry the detector '
                        'response and any frequency-independent attenuation (user '
                        'supplied); no transport through the vessel or shield, no '
                        'counting statistics'))
        if system is not None:
            d['group_weights'] = self.group_weights(system.G).tolist()
            d['y0'] = float(detector_row(system, self)@system.phi0.ravel())
            d['cell'] = self.cell(system.mesh)
        return d


# ---------------------------------------------------------------------------
# detector rows and the full block
# ---------------------------------------------------------------------------

def _spatial_weights(detector: noise_sim.Detector, mesh: Mesh1D) -> np.ndarray:
    """The noise_sim functional of an in-core detector as one weight per
    cell (n,)."""
    if detector.kind == 'uniform':
        v = mesh.cell_volumes
        return v/v.sum()
    if detector.kind == 'window':
        noise_sim._check_window(detector.x_lo_cm, detector.x_hi_cm, mesh.length, 'detector')
        ov = noise_sim._overlap(mesh, detector.x_lo_cm, detector.x_hi_cm)
        return ov/ov.sum()
    e = np.zeros(mesh.n_cells)
    e[detector.cell(mesh)] = 1.0
    return e


def _group_d(system: noise_sim.NoiseSystem) -> np.ndarray:
    """(G,) diffusion coefficients of the system's medium."""
    if system.kind == 'stagnant':
        return np.array([float(system.medium['D'])])
    return flowing._group_arrays(system.medium)['D']


def detector_row(system: noise_sim.NoiseSystem, detector) -> np.ndarray:
    """r_d (G n,) real: the detector's functional over the neutron unknowns
    in the full-block order (group g at [g n, (g + 1) n)), with its group
    weights and without normalization or electronics, so that y = r_d^T x
    for the neutron part of a state x. noise_sim.Detector: its spatial
    functional (uniform, window, point); FaceCurrent: 2 D_g/dx_b at the
    face cell b (zero_flux face only, ValueError otherwise)."""
    noise_sim.refuse_cell_system(system, 'noise_field.detector_row')
    G, n, m = system.G, system.n, system.mesh
    if isinstance(detector, FaceCurrent):
        detector.check_face(system)
        w = detector.group_weights(G)
        b = detector.cell(m)
        D = _group_d(system)
        row = np.zeros(G*n)
        for g in np.flatnonzero(w):
            row[g*n+b] = w[g]*2.0*D[g]/float(m.cell_widths[b])
        return row
    if not isinstance(detector, noise_sim.Detector):
        raise ValueError('a detector is a noise_sim.Detector or a noise_field.FaceCurrent')
    w = detector.group_weights(G)
    spatial = _spatial_weights(detector, m)
    row = np.zeros(G*n)
    for g in np.flatnonzero(w):
        row[g*n:(g+1)*n] = w[g]*spatial
    return row


def _check_detectors(detectors) -> tuple:
    detectors = tuple(detectors)
    if not detectors or not all(isinstance(d, (noise_sim.Detector, FaceCurrent))
                                for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of noise_sim.Detector '
                         'or noise_field.FaceCurrent')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    return detectors


def _rows(system: noise_sim.NoiseSystem, detectors) -> tuple[np.ndarray, np.ndarray]:
    """(rows (D, G n), y0 (D,)), y0_d = r_d^T phi0; 'own' needs y0 > 0."""
    rows = np.array([detector_row(system, d) for d in detectors])
    y0 = rows@system.phi0.ravel()
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is '
                             "not positive ('own' normalization)")
    return rows, y0


def system_block(system: noise_sim.NoiseSystem, omega: float):
    """The system's full FV block A(omega), n (G + C) square (sparse csc):
    flowing.coupled_block with the system's loop and faces, or, for a
    stagnant system, operators.noise_block (reflecting)."""
    noise_sim.refuse_cell_system(system, 'noise_field.system_block')
    w = float(omega)
    if not np.isfinite(w):
        raise ValueError('omega must be finite')
    if system.kind == 'stagnant':
        return operators.noise_block(system.mesh, system.medium, system.precursors, w)
    return flowing.coupled_block(system.mesh, system.medium, system.precursors, w,
                                 system.loop_time_s, system.return_fraction,
                                 left=system.faces[0], right=system.faces[1])


def _forcing_matrix(system: noise_sim.NoiseSystem, modes, w: float) -> np.ndarray:
    """(N, M) full-block right-hand sides [b_n; b_C] of the modes."""
    G, n, C = system.G, system.n, system.C
    B = np.zeros((n*(G+C), len(modes)), dtype=complex)
    for j, mode in enumerate(modes):
        b_n, b_c = mode.forcing(system, w)
        B[:n*G, j] = np.asarray(b_n).ravel()
        if b_c is not None:
            B[n*G:, j] = np.asarray(b_c).ravel()
    return B


def _adjoint(system: noise_sim.NoiseSystem, rows: np.ndarray, w: float):
    """(Y (N, D), backward errors (D,), A): y_d = A^{-T} r_d by one splu of
    A and transposed solves; the componentwise backward error of each
    transposed solve against A^T."""
    a = system_block(system, w)
    lu = splu(a)
    N = a.shape[0]
    R = np.zeros((N, rows.shape[0]), dtype=complex)
    R[:rows.shape[1]] = rows.T
    Y = lu.solve(R, trans='T')
    Y = Y.reshape(N, rows.shape[0])
    at = a.T.tocsr()
    be = np.array([noise_sim._backward_error(at, Y[:, j], R[:, j])
                   for j in range(rows.shape[0])])
    return Y, be, a


def importance(system: noise_sim.NoiseSystem, detectors, omega: float) -> dict:
    """The importance of each detector at omega: y_d = A(omega)^{-T} r_d
    (transpose, no conjugate), A = system_block(system, omega), r_d =
    detector_row (no normalization or electronics; the kernel of a forcing
    b is K = E_d N_d y_d^T b). One splu per call, one transposed solve per
    detector. Returns omega, importance (D, N) in the full-block layout,
    neutron (D, G, n), precursor (D, C, n), rows (D, G n), y0 (D,),
    backward_error (D,) (componentwise, against A^T) and the layout and
    definition texts."""
    noise_sim.refuse_cell_system(system, 'noise_field.importance')
    w = noise_sim._check_omega(omega)
    detectors = _check_detectors(detectors)
    rows, y0 = _rows(system, detectors)
    Y, be, _ = _adjoint(system, rows, w)
    if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(be)):
        raise FloatingPointError(f'non-finite importance solve at omega = {w}')
    G, n, C = system.G, system.n, system.C
    imp = Y.T.copy()
    nd = imp.shape[0]
    return dict(omega=w, importance=imp, neutron=imp[:, :G*n].reshape(nd, G, n),
                precursor=imp[:, G*n:].reshape(nd, C, n), rows=rows, y0=y0,
                backward_error=be, detectors=[d.name for d in detectors],
                layout='(phi_1..phi_G, C_1..C_C), each one value per cell',
                definition=('y_d = A(omega)^{-T} r_d (bilinear adjoint: transpose, '
                            'not conjugate transpose); K[d, s] = E_d N_d y_d^T b_s'))


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------

def kernel(system: noise_sim.NoiseSystem, modes, detectors, omega_rad_s, *,
           method: str = 'adjoint') -> dict:
    """K[omega, detector, mode] per unit mode amplitude on omega_rad_s
    (finite, > 0) with noise_sim.Detector and FaceCurrent detectors, in the
    noise_sim.kernel layout: omega_rad_s, f_hz, K (F, D, M), y0 (D,) (r_d^T
    phi0, before normalization), backward_error with backward_error_axes
    (('f', 'mode') for method='forward': each mode solve; ('f',
    'detector') for 'adjoint': each transposed solve, against A^T), the
    band flags, advected_above_omega_res / advected_omega_res (as
    noise_sim.kernel), orientation, units, the mode, detector and system
    descriptions, the conventions, and method.

    method 'adjoint' (default): one splu of the full block per omega and
    K[d, s] = E_d N_d (A^{-T} r_d)^T b_s; 'forward':
    noise_sim.mode_responses (one solve per mode; the reduced operator of a
    stagnant system), K[d, s] = E_d N_d r_d^T x_s."""
    noise_sim.refuse_cell_system(system, 'noise_field.kernel')
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    modes = noise_sim._check_modes(modes)
    detectors = _check_detectors(detectors)
    rows, y0 = _rows(system, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    G, n = system.G, system.n
    K = np.empty((omega.size, len(detectors), len(modes)), dtype=complex)
    be = np.empty((omega.size, len(modes) if method == 'forward' else len(detectors)))
    for k, w in enumerate(omega):
        if method == 'forward':
            r = noise_sim.mode_responses(system, modes, w)
            y = rows@r['delta_phi'].reshape(len(modes), G*n).T
            be[k] = r['backward_error']
        else:
            Y, be[k], _ = _adjoint(system, rows, w)
            y = Y.T@_forcing_matrix(system, modes, w)
        y[own] = y[own]/y0[own, None]
        for j, d in enumerate(detectors):
            if d.electronics is not None:
                y[j] = y[j]*d.electronics_factor(w)
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(be[k])):
            raise FloatingPointError(f'non-finite noise solve at omega = {w}')
        K[k] = y
    flags = spectra.band_flags(omega, system.verified_band_rad_s)
    res = noise_sim.advected_omega_res(system)
    adv = np.array([m.advected for m in modes])
    above = np.zeros((omega.size, len(modes)), dtype=bool)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if res is not None:
        res = dict(res, modes=[m.name for m in modes if m.advected])
    units = [[f'({d.unit()}) per unit mode amplitude ({noise_sim.UNIT_TEXT[m.unit]})'
              for m in modes] for d in detectors]
    solver = ('adjoint: one splu of the full block per omega (system_block), '
              'transposed solves y_d = A^{-T} r_d, K = E N y_d^T b'
              if method == 'adjoint' else
              'forward: noise_sim.mode_responses (one solve per mode), K = E N r_d^T x')
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, y0=y0, backward_error=be,
                backward_error_axes=(('f', 'mode') if method == 'forward'
                                     else ('f', 'detector')),
                method=method, solver=solver,
                verified_band_rad_s=system.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                orientation='K[f, detector, mode], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, modes=[m.describe() for m in modes],
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(), conventions=spectra.conventions())


# ---------------------------------------------------------------------------
# Green's map
# ---------------------------------------------------------------------------

def _source_cells(source_cells, n: int) -> np.ndarray:
    if source_cells is None:
        return np.arange(n)
    cells = list(np.atleast_1d(np.asarray(source_cells, dtype=object)).ravel())
    if not cells:
        raise ValueError('source_cells must be nonempty')
    out = []
    for c in cells:
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) \
                or not 0 <= int(c) < n:
            raise ValueError(f'source cell {c!r} must be an integer in [0, {n})')
        out.append(int(c))
    return np.array(out, dtype=int)


def green_map(mesh: Mesh1D, medium: dict, precursors: list[dict], omega: float,
              loop_time_s: float | None, return_fraction: float, *, left: str,
              right: str, source_cells=None, chunk: int = 256) -> np.ndarray:
    """M[g, i, h, k] (G, n, G, K) complex: the FV response (cell averages of
    delta phi_g in cell i) to a unit-strength box source in group h, cell
    source_cells[k] (density 1/dx in that cell; flowing.box_source), i.e.
    -flowing.fv_green_function(..., form='D') column by column, from one
    splu of flowing.coupled_block (faces left / right: 'reflecting' or
    'zero_flux', both required; vacuum and robin refused) and batched solves
    (chunk right-hand sides at a time). The box is the 3-point
    point source at the cell centre x_c,k; the exact counterpart is
    flowing.point_source_response(..., x=x_i, x0=x_c,k, group=h). The
    medium is used as given (no criticality needed; u > 0); omega finite.
    source_cells: cell indices (default every cell, in order)."""
    faces = noise_sim._check_faces((left, right), 'flowing')
    w = float(omega)
    if not np.isfinite(w):
        raise ValueError('omega must be finite')
    if isinstance(chunk, bool) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    p = flowing._group_arrays(medium)
    G, C, n = p['G'], len(precursors), mesh.n_cells
    cells = _source_cells(source_cells, n)
    a = flowing.coupled_block(mesh, medium, precursors, w, loop_time_s, return_fraction,
                              left=faces[0], right=faces[1])
    try:
        lu = splu(a)
    except RuntimeError as exc:
        raise ValueError(f'green_map: the FV block is singular at omega = {w:g} '
                         f'({exc})') from None
    N = n*(G+C)
    dens = 1.0/mesh.cell_widths[cells]
    out = np.empty((G, n, G, cells.size), dtype=complex)
    for h in range(G):
        for lo in range(0, cells.size, int(chunk)):
            sel = np.arange(lo, min(lo+int(chunk), cells.size))
            B = np.zeros((N, sel.size), dtype=complex)
            B[h*n+cells[sel], np.arange(sel.size)] = dens[sel]
            X = lu.solve(B).reshape(N, sel.size)
            out[:, :, h, sel] = X[:G*n].reshape(G, n, sel.size)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError(f'non-finite Green map at omega = {w}')
    return out


# ---------------------------------------------------------------------------
# the removal term and the void element
# ---------------------------------------------------------------------------

REMOVAL_KIND = 'removal'
REMOVAL_UNITS = (noise_sim.RELATIVE, noise_sim.CROSS_SECTION_UNIT)
EXACT_TERM_KINDS = ('absorption', 'fission')


def _group_index(g, what: str) -> int:
    if isinstance(g, (bool, np.bool_)) or not isinstance(g, (int, np.integer)) or g < 0:
        raise ValueError(f'{what} must be a nonnegative integer group index, got {g!r}')
    return int(g)


def _real_coefficient(c, what: str, nonzero: bool) -> float:
    if isinstance(c, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f'{what} must be a real number, got {c!r}')
    try:
        v = float(c)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be a real number, got {c!r}') from None
    if not np.isfinite(v) or (nonzero and v == 0):
        raise ValueError(f'{what} must be finite' + (' and nonzero' if nonzero else '')
                         + f', got {c!r}')
    return v


def _float_or_nan(v) -> float:
    """float(v), NaN for a bool, a complex or a non-number (refused by the
    callers' > 0 tests)."""
    if isinstance(v, (bool, np.bool_, complex, np.complexfloating)):
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _holds_complex(value) -> bool:
    """True for a complex number, an array of complex dtype, or a sequence or
    object array holding a complex element, a zero imaginary part included."""
    a = np.asarray(value)
    if a.dtype != object:
        return np.iscomplexobj(a)
    return any(np.iscomplexobj(v) for v in a.flat)


def _scatter(system: noise_sim.NoiseSystem) -> np.ndarray:
    """(G, G) scatter matrix of the system's medium, scatter[g, h] the rate
    from group h into group g (zeros without one; a stagnant system has
    one group and none)."""
    if system.kind == 'stagnant':
        return np.zeros((1, 1))
    return flowing._group_arrays(system.medium)['scatter']


@dataclass(frozen=True, eq=False)
class RemovalTerm:
    """A change delta of scatter[g, h] (from group h = from_group into g =
    to_group, g != h) per unit amplitude, uniform in space: the operator's
    out-scatter of h grows by delta and its in-scatter into g by delta
    (flowing._neutron_block), so the forcing b = -(dA) x0 is

        b_h = -delta phi0_h,    b_g = +delta phi0_h,

    an absorption term on h (1/cm) plus a source in g of the shape delta
    phi0_h. unit 'relative' (delta = coefficient scatter[g, h]; ValueError
    where scatter[g, h] = 0) or '1/cm' (delta = coefficient); coefficient
    real, finite and nonzero. The Term interface forcing(system, omega) ->
    (b_n, None); used by element_kernel, field_csd and the covariance
    route, not by noise_sim.kernel or noise_field.kernel (their modes take
    noise_sim.Term only)."""
    to_group: int
    from_group: int
    unit: str = noise_sim.RELATIVE
    coefficient: float = 1.0

    def __post_init__(self):
        g = _group_index(self.to_group, 'removal term to_group')
        h = _group_index(self.from_group, 'removal term from_group')
        if g == h:
            raise ValueError(f'removal term: to_group and from_group must differ, got {g}')
        if self.unit not in REMOVAL_UNITS:
            raise ValueError(f'removal amplitude unit must be one of {REMOVAL_UNITS}')
        object.__setattr__(self, 'to_group', g)
        object.__setattr__(self, 'from_group', h)
        object.__setattr__(self, 'coefficient', _real_coefficient(
            self.coefficient, 'removal term coefficient', nonzero=True))

    @property
    def kind(self) -> str:
        return REMOVAL_KIND

    def delta(self, system: noise_sim.NoiseSystem) -> float:
        """delta of scatter[g, h] per unit amplitude (1/cm)."""
        G, g, h = system.G, self.to_group, self.from_group
        if g >= G or h >= G:
            raise ValueError(f'removal term ({g} <- {h}): group out of range for G = {G}')
        if self.unit == noise_sim.RELATIVE:
            s = float(_scatter(system)[g, h])
            if s == 0:
                raise ValueError(f'relative removal amplitude ({g} <- {h}): scatter[{g}, '
                                 f'{h}] is 0 (use 1/cm)')
            return self.coefficient*s
        return self.coefficient

    def forcing(self, system: noise_sim.NoiseSystem, omega: float):
        """(b_n (G, n) complex, None) per unit amplitude (omega unused)."""
        d = self.delta(system)
        g, h = self.to_group, self.from_group
        b = np.zeros((system.G, system.n), dtype=complex)
        ph = system.phi0[h]
        b[h] = -d*ph
        b[g] = d*ph
        return b, None

    def describe(self) -> dict:
        return dict(kind=REMOVAL_KIND, perturbed='scatter[to_group, from_group]',
                    to_group=self.to_group, from_group=self.from_group,
                    shape=dict(kind='uniform'), unit=self.unit,
                    unit_text=noise_sim.UNIT_TEXT[self.unit],
                    coefficient=self.coefficient,
                    forcing='b_h = -delta phi0_h, b_g = +delta phi0_h (h = from_group, '
                            'g = to_group)')


def void_terms(system: noise_sim.NoiseSystem, *, c_a: float = 1.0, c_f: float = 1.0,
               c_r: float = 1.0) -> tuple:
    """The void element per unit void-fraction fluctuation delta alpha:
    relative terms, uniform shape,

    * absorption, weight 1 on every group with sigma_a > 0, coefficient -c_a;
    * fission, weight 1 on every group with nu_sigma_f > 0, coefficient -c_f;
    * RemovalTerm(g, h, 'relative', -c_r) for every g != h with
      scatter[g, h] > 0;

    defaults c_a = c_f = c_r = 1 (the salt's cross sections scale with its
    density). A zero coefficient omits its terms. Not modelled: delta D, a
    velocity change, slip."""
    noise_sim.refuse_cell_system(system, 'noise_field.void_terms')
    c_a = _real_coefficient(c_a, 'c_a', nonzero=False)
    c_f = _real_coefficient(c_f, 'c_f', nonzero=False)
    c_r = _real_coefficient(c_r, 'c_r', nonzero=False)
    sa, nsf = system.group_values('sigma_a'), system.group_values('nu_sigma_f')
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
        S = _scatter(system)
        for g in range(system.G):
            for h in range(system.G):
                if g != h and S[g, h] > 0:
                    terms.append(RemovalTerm(g, h, noise_sim.RELATIVE, -c_r))
    if not terms:
        raise ValueError('void_terms: no term (every coefficient is zero, or the '
                         'medium has no cross section to perturb)')
    return tuple(terms)


# ---------------------------------------------------------------------------
# element kernel
# ---------------------------------------------------------------------------

def _check_terms(terms) -> tuple:
    """A nonempty sequence of noise_sim.Term (uniform shape) and RemovalTerm
    sharing one amplitude unit."""
    try:
        terms = tuple(terms)
    except TypeError:
        raise ValueError('terms must be a sequence of noise_sim.Term or '
                         'noise_field.RemovalTerm') from None
    if not terms or not all(isinstance(t, (noise_sim.Term, RemovalTerm)) for t in terms):
        raise ValueError('terms must be a nonempty sequence of noise_sim.Term or '
                         'noise_field.RemovalTerm')
    for t in terms:
        if isinstance(t, noise_sim.Term) and t.shape.kind != 'uniform':
            raise ValueError(f'{t.kind} term with a {t.shape.kind!r} shape: element '
                             'terms take the uniform shape (the cell field p carries '
                             'the space dependence)')
    if len({t.unit for t in terms}) != 1:
        raise ValueError('the terms must share one amplitude unit (one field p), got '
                         f'{sorted({t.unit for t in terms})}')
    return terms


def _term_forcing(system: noise_sim.NoiseSystem, terms, w: float) -> np.ndarray:
    """b_T (N,): the full-block forcing [b_n; b_C] of the term set with the
    uniform shape (every term forcing is local to its cell)."""
    G, n, C = system.G, system.n, system.C
    b = np.zeros(n*(G+C), dtype=complex)
    for t in terms:
        b_n, b_c = t.forcing(system, w)
        b[:n*G] += np.asarray(b_n).ravel()
        if b_c is not None:
            b[n*G:] += np.asarray(b_c).ravel()
    return b


def _element_kernel(system: noise_sim.NoiseSystem, detectors, rows: np.ndarray,
                    y0: np.ndarray, terms, w: float) -> tuple[np.ndarray, np.ndarray]:
    """(K_T (D, n), backward errors (D,)) at omega w: K_T[d, k] = E_d N_d
    sum_c y_d[c n + k] b_T[c n + k] (c over the G groups and C families)."""
    G, n, C = system.G, system.n, system.C
    Y, be, _ = _adjoint(system, rows, w)
    b = _term_forcing(system, terms, w)
    K = (Y*b[:, None]).T.reshape(len(detectors), G+C, n).sum(axis=1)
    for j, d in enumerate(detectors):
        if d.normalization == 'own':
            K[j] = K[j]/y0[j]
        if d.electronics is not None:
            K[j] = K[j]*d.electronics_factor(w)
    if not np.all(np.isfinite(K)) or not np.all(np.isfinite(be)):
        raise FloatingPointError(f'non-finite element kernel at omega = {w}')
    return K, be


def element_kernel(system: noise_sim.NoiseSystem, detectors, terms,
                   omega: float) -> np.ndarray:
    """K_T (D, n) complex at omega (finite, > 0): the response of detector
    d (noise_sim.Detector or FaceCurrent; normalization and electronics as
    in kernel) to the term set's forcing in cell k alone, per unit
    amplitude of p in that cell, K_T[d, k] = E_d N_d y_d^T b_{T,k} (one
    splu of system_block, one transposed solve per detector). terms:
    noise_sim.Term (uniform shape) and RemovalTerm, one amplitude unit; a
    stagnant system included."""
    noise_sim.refuse_cell_system(system, 'noise_field.element_kernel')
    w = noise_sim._check_omega(omega)
    detectors = _check_detectors(detectors)
    terms = _check_terms(terms)
    rows, y0 = _rows(system, detectors)
    return _element_kernel(system, detectors, rows, y0, terms, w)[0]


# ---------------------------------------------------------------------------
# source covariances
# ---------------------------------------------------------------------------

_SERIES_RADIUS = 1.0       # |z| below which E1 and F2 use their series
_SERIES_TERMS = 24         # |z|^24/26! < 3e-27 on |z| < 1


def _series(z: np.ndarray, first: int) -> np.ndarray:
    """sum_{j >= 0} (-z)^j/(j + first)! by Horner (first = 1: E1, 2: F2)."""
    c = [1.0/math.factorial(j+first) for j in range(_SERIES_TERMS+1)]
    t = -z
    acc = np.full(z.shape, c[-1], dtype=complex)
    for cj in reversed(c[:-1]):
        acc = acc*t+cj
    return acc


def _e1(z) -> np.ndarray:
    """E1(z) = (1 - exp(-z))/z (Re z >= 0; modulus <= 1), by its series
    where |z| < 1."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < _SERIES_RADIUS
    out[small] = _series(z[small], 1)
    zb = z[~small]
    out[~small] = -np.expm1(-zb)/zb
    return out


def _f2(z) -> np.ndarray:
    """F2(z) = (z - 1 + exp(-z))/z^2 = (z + expm1(-z))/z^2 (Re z >= 0), by
    its series where |z| < 1 (the direct form cancels there: relative error
    about 2 eps/|z|)."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < _SERIES_RADIUS
    out[small] = _series(z[small], 2)
    zb = z[~small]
    out[~small] = (zb+np.expm1(-zb))/(zb*zb)
    return out


def _sinc(z: np.ndarray) -> np.ndarray:
    """sin(z)/z, 1 at z = 0 (real z)."""
    z = np.asarray(z, dtype=float)
    safe = np.where(z == 0, 1.0, z)
    return np.where(z == 0, 1.0, np.sin(safe)/safe)


def _level(value, what: str, per: str, sides: str) -> float:
    """A nonnegative finite real density level, converted to one-sided per
    Hz."""
    if isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) or np.ndim(value) != 0:
        raise ValueError(f'{what} must be a real scalar, got {value!r}')
    v = float(value)
    if not np.isfinite(v) or v < 0:
        raise ValueError(f'{what} must be finite and nonnegative, got {value!r}')
    return float(spectra.to_one_sided_per_hz(v, per, sides))


class LocalWhiteCovariance:
    """C1, local white: S_p(x1, x2, omega) = sigma^2(x1) delta(x1 - x2), so
    Sigma_p = diag(sigma_k^2/dx_k) (sigma_k^2 the cell mean, one-sided per
    Hz, constant in omega); the 1/dx makes S_y converge with the mesh.
    Built by local_white."""
    kind = 'local_white'

    def __init__(self, system: noise_sim.NoiseSystem, sigma2, per: str = 'Hz',
                 sides: str = 'one'):
        n = system.n
        a = np.asarray(sigma2)
        if np.iscomplexobj(a) or a.dtype == bool or a.ndim > 1 or (a.ndim == 1 and a.shape != (n,)):
            raise ValueError(f'sigma2 must be a real scalar or one value per cell (n = {n})')
        a = np.array(np.broadcast_to(np.asarray(a, dtype=float), (n,)))
        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('sigma2 must be finite and nonnegative')
        self.sigma2 = np.asarray(spectra.to_one_sided_per_hz(a, per, sides), dtype=float)
        self.sigma2.setflags(write=False)
        self.widths = np.array(system.mesh.cell_widths)
        self.per, self.sides = per, sides

    @property
    def n_cells(self) -> int:
        return self.widths.size

    def matrix(self, omega: float) -> np.ndarray:
        """Sigma_p (n, n) complex at omega (independent of omega)."""
        noise_sim._check_omega(omega)
        return np.diag(self.sigma2/self.widths).astype(complex)

    def describe(self) -> dict:
        return dict(kind=self.kind, model='S_p = sigma^2(x1) delta(x1 - x2) (white in '
                    'space, constant in omega)', cell_covariance='diag(sigma_k^2/dx_k)',
                    n_cells=self.n_cells, sigma2_min=float(self.sigma2.min()),
                    sigma2_max=float(self.sigma2.max()),
                    input_density=dict(per=self.per, sides=self.sides),
                    stored='one-sided per Hz')


def local_white(system: noise_sim.NoiseSystem, sigma2, *, per: str = 'Hz',
                sides: str = 'one') -> LocalWhiteCovariance:
    """C1 builder: sigma2 a real nonnegative scalar or one cell mean per
    cell (n,), in the density convention (per, sides), stored one-sided per
    Hz (spectra.to_one_sided_per_hz)."""
    noise_sim.refuse_cell_system(system, 'noise_field.local_white')
    return LocalWhiteCovariance(system, sigma2, per, sides)


class PropagatingCovariance:
    """C2, a propagating (salt-carried) field with loss of coherence:
    S_p(x1, x2, omega) = S_in exp(-i k (x1 - x2)) rho_l(|x1 - x2|) 1_W(x1)
    1_W(x2), k = omega/u_p (u_p = inf: k = 0), rho_l(D) = exp(-D/l), l in
    (0, inf] (inf: rank 1), W = [x_a, x_b]. Model: an inlet void-fraction
    signal of one-sided PSD S_in (constant in omega), frozen-convected at
    u_p and losing coherence over l.

    Exact cell averages (Sigma_p[k, m] = (1/(dx_k dx_m)) int int over the
    parts [alpha, beta] of cells k and m inside W, length l_k; a cut cell
    keeps its 1/dx_k), every factor of modulus <= 1: for cell k left of
    cell m, with a = 1/l - i k,

        S_in (l_k/dx_k) E1(a l_k) (l_m/dx_m) E1(a l_m) exp(-a (alpha_m - beta_k)),

    E1(z) = (1 - exp(-z))/z, and its Hermitian mirror (b = conj(a) = 1/l +
    i k) for k right of m; the diagonal S_in 2 Re J(b)/dx_k^2, J(b) = l_k^2
    F2(b l_k), F2(z) = (z - 1 + exp(-z))/z^2; E1 and F2 by their series
    where |z| < 1. At l = inf, Sigma_p = S_in w w^H with the rank-1 factor
    w_k = exp(-i k x_m,k) (l_k/dx_k) sinc(k l_k/2), x_m,k the midpoint of
    the cell's part in W (factor()). Built by propagating."""
    kind = 'propagating'

    def __init__(self, system: noise_sim.NoiseSystem, S_in, u_p=None, ell=None,
                 window=None, per: str = 'Hz', sides: str = 'one'):
        m = system.mesh
        if u_p is None:
            if system.kind != 'flowing':
                raise ValueError('propagating on a stagnant system needs u_p (the '
                                 'speed of the carried pattern)')
            u_p = system.u
        u_p = _float_or_nan(u_p)
        if not u_p > 0:
            raise ValueError(f'u_p must be > 0 (math.inf: k = 0), got {u_p!r}')
        if ell is None:
            ell = math.inf
        ell = _float_or_nan(ell)
        if not ell > 0:
            raise ValueError(f'ell must be > 0 (None or math.inf: rank 1), got {ell!r}')
        self.u_p, self.ell = float(u_p), float(ell)
        self.level = _level(S_in, 'S_in', per, sides)
        self.per, self.sides = per, sides
        if window is None:
            xa, xb = 0.0, float(m.length)
        else:
            try:
                xa, xb = (float(v) for v in window)
            except (TypeError, ValueError):
                raise ValueError('window must be (x_a, x_b) in cm') from None
            noise_sim._check_window(xa, xb, m.length, 'propagating')
        self.window = (xa, xb)
        self.full_window = window is None or (xa == 0.0 and xb == float(m.length))
        left, right = noise_sim._cell_edges(m)
        ov = noise_sim._overlap(m, xa, xb)
        inside = ov == m.cell_widths
        alpha = np.where(inside, left, np.maximum(left, xa))
        beta = np.where(inside, right, np.minimum(right, xb))
        self.widths = np.array(m.cell_widths)
        self.cell_length = np.array(ov)
        self.alpha = np.array(alpha)
        self.beta = np.array(beta)
        self.cells = np.flatnonzero(ov > 0)
        if not self.cells.size:
            raise ValueError('the window holds no part of any cell')

    @property
    def n_cells(self) -> int:
        return self.widths.size

    @property
    def rank_one(self) -> bool:
        return math.isinf(self.ell)

    def k(self, omega: float) -> float:
        """k = omega/u_p (rad/cm); 0 for u_p = inf."""
        w = noise_sim._check_omega(omega)
        return 0.0 if math.isinf(self.u_p) else w/self.u_p

    def factor(self, omega: float) -> np.ndarray:
        """w (n,) complex at l = inf: the exact cell average of exp(-i k x)
        over each cell's part in W (times l_k/dx_k), so Sigma_p = S_in w
        w^H (ValueError at finite l)."""
        if not self.rank_one:
            raise ValueError('the rank-1 factor exists only at ell = inf')
        k = self.k(omega)
        w = np.zeros(self.n_cells, dtype=complex)
        i = self.cells
        ln, dx = self.cell_length[i], self.widths[i]
        xm = 0.5*(self.alpha[i]+self.beta[i])
        w[i] = np.exp(-1j*k*xm)*(ln/dx)*_sinc(0.5*k*ln)
        return w

    def matrix(self, omega: float) -> np.ndarray:
        """Sigma_p (n, n) complex, Hermitian, at omega."""
        if self.rank_one:
            w = self.factor(omega)
            return self.level*np.outer(w, w.conj())
        k = self.k(omega)
        a = 1.0/self.ell-1j*k              # rate of x1 < x2
        b = 1.0/self.ell+1j*k              # conj(a): x1 > x2 and the diagonal
        i = self.cells
        ln, dx = self.cell_length[i], self.widths[i]
        p = (ln/dx)*_e1(a*ln)
        gap = np.triu(np.maximum(self.alpha[i][None, :]-self.beta[i][:, None], 0.0), 1)
        upper = np.triu((p[:, None]*p[None, :])*np.exp(-a*gap), 1)
        sub = upper+upper.conj().T
        sub[np.diag_indices(i.size)] = 2.0*(ln/dx)**2*np.real(_f2(b*ln))
        out = np.zeros((self.n_cells, self.n_cells), dtype=complex)
        out[np.ix_(i, i)] = self.level*sub
        return out

    def describe(self) -> dict:
        return dict(kind=self.kind,
                    model=('S_p = S_in exp(-i k (x1 - x2)) exp(-|x1 - x2|/l) 1_W(x1) '
                           '1_W(x2), k = omega/u_p'),
                    S_in=self.level, u_p_cm_s=self.u_p,
                    ell_cm=(None if self.rank_one else self.ell), rank_one=self.rank_one,
                    window_cm=list(self.window), full_window=self.full_window,
                    n_cells=self.n_cells, cells_in_window=int(self.cells.size),
                    cell_averages=('exact, edge-referenced closed forms (every factor of '
                                   'modulus <= 1; series where |z| < 1)'
                                   if not self.rank_one else
                                   'rank 1: w_k = exp(-i k x_m) (l_k/dx_k) sinc(k l_k/2)'),
                    input_density=dict(per=self.per, sides=self.sides),
                    stored='one-sided per Hz')


def propagating(system: noise_sim.NoiseSystem, S_in, *, u_p=None, ell=None,
                window=None, per: str = 'Hz', sides: str = 'one') -> PropagatingCovariance:
    """C2 builder: S_in (real, finite, >= 0; one-sided per Hz unless (per,
    sides) say otherwise); u_p (cm/s, > 0; default the system's salt
    speed, required for a stagnant system; math.inf gives k = 0); ell (cm,
    > 0; None or math.inf: rank 1); window (x_a, x_b) with 0 <= x_a < x_b
    <= L (default the whole slab)."""
    noise_sim.refuse_cell_system(system, 'noise_field.propagating')
    return PropagatingCovariance(system, S_in, u_p, ell, window, per, sides)


COVARIANCE_PSD_RTOL = 1e-12      # smallest eigenvalue >= -1e-12 x the largest


def check_cell_covariance(values, name: str = 'cell covariance') -> np.ndarray:
    """A finite, nonempty (F, n, n) array of cell covariances Sigma_p,
    Hermitian at every frequency to the spectra.check_csd tolerance (rtol
    1e-12, atol 1e-12 x max|S| of that frequency) and positive semidefinite
    by the scale-invariant test eigvalsh(S).min() >= -1e-12 x
    eigvalsh(S).max(); returns it as complex, ValueError otherwise (no clipping).
    spectra.check_csd's PSD test (against -1e-12 max|S|), kept for detector
    CSDs S_y, refuses exactly PSD n x n matrices of low rank: eigvalsh's
    rounding grows with ||S||_2, up to n max|S| (a rank-1 S_q s s^H at n =
    512, or a rank-1 Sigma_p at n = 1024). Before the Hermitian test, an
    entry whose modulus exceeds b_n = DBL_MAX/(4n) is refused at the
    smallest such frequency index (spectra._check_bounded, as
    spectra.check_csd), so the tolerances and eigenvalues cannot overflow."""
    s = np.asarray(values, dtype=complex)
    if s.ndim != 3 or s.shape[1] != s.shape[2] or not all(s.shape):
        raise ValueError(f'{name} must be a nonempty (F, n, n) array')
    if not np.all(np.isfinite(s)):
        raise ValueError(f'{name} must be finite')
    spectra._check_bounded(s, name)
    for k, a in enumerate(s):
        tol = spectra.CSD_RTOL*max(float(np.abs(a).max()), np.finfo(float).tiny)
        if not np.allclose(a, a.conj().T, rtol=spectra.CSD_RTOL, atol=tol):
            raise ValueError(f'{name} must be Hermitian (frequency index {k})')
        ev = np.linalg.eigvalsh(a)
        if ev[0] < -COVARIANCE_PSD_RTOL*ev[-1]:
            raise ValueError(f'{name} must be positive semidefinite (frequency index '
                             f'{k}: smallest eigenvalue {ev[0]:.3e}, largest {ev[-1]:.3e})')
    return s


class ExplicitCovariance:
    """C3, explicit: Sigma_p given as Hermitian PSD (n, n) matrices (checked
    by check_cell_covariance): one constant matrix, one per omega of a grid,
    or a callable omega -> (n, n) (checked at each call). Built by
    explicit_covariance."""
    kind = 'explicit'

    def __init__(self, values, omega_rad_s=None, per: str = 'Hz', sides: str = 'one'):
        self.per, self.sides = per, sides
        spectra.to_one_sided_per_hz(0.0, per, sides)            # validates per, sides
        self._fn, self._grid, self._values = None, None, None
        if callable(values):
            if omega_rad_s is not None:
                raise ValueError('a callable covariance takes no omega grid')
            self._fn = values
            self.form = 'callable'
            return
        a = np.asarray(values)
        if a.ndim == 2:
            if omega_rad_s is not None:
                raise ValueError('a constant (n, n) covariance takes no omega grid')
            self._values = check_cell_covariance(
                spectra.to_one_sided_per_hz(a[None], per, sides), 'explicit covariance')
            self.form = 'constant'
        elif a.ndim == 3:
            if omega_rad_s is None:
                raise ValueError('an (F, n, n) covariance needs its omega grid omega_rad_s')
            _, grid = spectra.frequency_axes(omega_rad_s)
            if grid.size != a.shape[0]:
                raise ValueError(f'explicit covariance: {a.shape[0]} matrices for '
                                 f'{grid.size} omega values')
            self._values = check_cell_covariance(spectra.to_one_sided_per_hz(a, per, sides),
                                                 'explicit covariance')
            self._grid = grid
            self.form = 'grid'
        else:
            raise ValueError('explicit covariance: an (n, n) matrix, an (F, n, n) array '
                             'with its omega grid, or a callable omega -> (n, n)')
        self._values.setflags(write=False)

    @property
    def n_cells(self) -> int | None:
        return None if self._values is None else self._values.shape[1]

    def matrix(self, omega: float) -> np.ndarray:
        """Sigma_p (n, n) complex at omega (one-sided per Hz)."""
        w = noise_sim._check_omega(omega)
        if self.form == 'callable':
            a = np.asarray(self._fn(w))
            if a.ndim != 2:
                raise ValueError('the covariance callable must return an (n, n) matrix')
            return check_cell_covariance(spectra.to_one_sided_per_hz(a[None], self.per,
                                                                     self.sides),
                                         f'explicit covariance at omega = {w:g}')[0]
        if self.form == 'constant':
            return self._values[0].copy()
        hit = np.flatnonzero(self._grid == w)
        if not hit.size:
            raise ValueError(f'omega = {w!r} rad/s is not on the explicit covariance grid')
        return self._values[hit[0]].copy()

    def describe(self) -> dict:
        return dict(kind=self.kind, form=self.form, n_cells=self.n_cells,
                    n_omega=(None if self._grid is None else int(self._grid.size)),
                    model=('explicit cell covariance Sigma_p (Hermitian PSD, '
                           'check_cell_covariance)'),
                    input_density=dict(per=self.per, sides=self.sides),
                    stored='one-sided per Hz')


def explicit_covariance(values, omega_rad_s=None, *, per: str = 'Hz',
                        sides: str = 'one') -> ExplicitCovariance:
    """C3 builder: values an (n, n) Hermitian PSD matrix (constant in
    omega), an (F, n, n) array with its omega grid omega_rad_s (F,), or a
    callable omega -> (n, n); in the density convention (per, sides),
    stored one-sided per Hz."""
    return ExplicitCovariance(values, omega_rad_s, per, sides)


COVARIANCE_TYPES = (LocalWhiteCovariance, PropagatingCovariance, ExplicitCovariance)


def _check_covariance(covariance, system: noise_sim.NoiseSystem) -> None:
    if not isinstance(covariance, COVARIANCE_TYPES):
        raise ValueError('covariance must be built by local_white, propagating or '
                         'explicit_covariance')
    widths = getattr(covariance, 'widths', None)
    if widths is not None and (widths.shape != system.mesh.cell_widths.shape
                               or not np.array_equal(widths, system.mesh.cell_widths)):
        raise ValueError("the covariance was built on another mesh than the system's")
    if covariance.n_cells is not None and covariance.n_cells != system.n:
        raise ValueError(f'the covariance has {covariance.n_cells} cells, the system '
                         f'{system.n}')


# ---------------------------------------------------------------------------
# space-resolved CSD and its flags
# ---------------------------------------------------------------------------

PROPAGATING_OMEGA_MAX = 30.0           # rad/s, the top of Omega_P (EXACT_ROUTE_BASIS)
PROPAGATING_MIN_CELLS = 1024
PROPAGATING_MAX_DX_CM = 100.0/1024.0


def _propagating_flags(system: noise_sim.NoiseSystem, terms, covariance,
                       omega: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """(propagating_unverified (F,), record): for a propagating covariance
    True where n_cells < 1024, or max dx > (100/1024)(1 + 1e-12) cm, or
    omega > 30 rad/s, or the term set holds a fission term and omega >
    noise_sim.advected_omega_res(system) (every omega when that bound is
    None); all False for other covariances (record None)."""
    if not isinstance(covariance, PropagatingCovariance):
        return np.zeros(omega.size, dtype=bool), None
    n = system.n
    dx = float(system.mesh.cell_widths.max())
    mesh_coarse = bool(n < PROPAGATING_MIN_CELLS
                       or dx > PROPAGATING_MAX_DX_CM*(1.0+1e-12))
    fission = any(isinstance(t, noise_sim.Term) and t.kind == 'fission' for t in terms)
    res = noise_sim.advected_omega_res(system)
    bound = None if res is None else res['omega_res_rad_s']
    flag = np.full(omega.size, mesh_coarse) | (omega > PROPAGATING_OMEGA_MAX)
    if fission:
        flag = flag | (np.ones(omega.size, dtype=bool) if bound is None
                       else omega > bound)
    record = dict(rule=('propagating_unverified: n_cells < 1024, or max dx > '
                        '(100/1024)(1 + 1e-12) cm, or omega > 30 rad/s, or (a fission '
                        'term and omega > advected_omega_res; every omega when that '
                        'bound is undefined)'),
                  n_cells=n, max_dx_cm=dx, mesh_coarse=mesh_coarse,
                  omega_max_rad_s=PROPAGATING_OMEGA_MAX, fission_term=fission,
                  advected_omega_res=res,
                  basis=('the FV route against the exact route: '
                         'verified at 1024 uniform cells of 100 cm on '
                         '[0.1, 30] rad/s for absorption, and within omega_res for '
                         'a void with fission (the delayed-neutron source carried in '
                         'its own pattern); exact_route_checked says which calls '
                         'were checked'))
    return flag, record


def field_csd(system: noise_sim.NoiseSystem, detectors, terms, covariance,
              omega_rad_s, noise_csd=None) -> dict:
    """Space-resolved detector CSD S_y[f, i, j] = E[Y_i conj(Y_j)] (one-sided
    per Hz) of a perturbation field p of cell covariance Sigma_p
    (covariance) forcing the term set terms (noise_sim.Term with the
    uniform shape and RemovalTerm, one unit):

        S_y = K_T Sigma_p K_T^H + S_e,

    K_T the element kernel at omega (element_kernel). A rank-1 propagating
    covariance (l = inf) takes S_y = S_in m m^H, m = K_T w (rank1_factor,
    never K_T (w w^H) K_T^H: the cancelling sum misses Hermitian symmetry);
    otherwise S_y is the Hermitian part of K_T Sigma_p K_T^H. noise_csd:
    optional (F, D, D) detector noise S_e (check_csd). The result passes
    spectra.check_csd (refused otherwise; no clipping).

    Returns the spectra.detector_spectra keys (f_hz, omega_rad_s, S_y, S_e,
    detector_noise, apsd, coherence, phase, conventions, the band flags,
    verified_band_rad_s and verified_band_hz of the system), with
    covariance (its description) in place of S_q; rank1_factor (F, D) or
    None and rank1_level (S_in) or None; propagating_unverified (F,) with
    its record propagating_verification (None for other covariances);
    backward_error (F, D) of the transposed solves; the term, detector and
    system descriptions; exact_route_checked (F,) bool with its record
    exact_route_verification (exact_route_record: True where an
    exact-route check covers the call)."""
    noise_sim.refuse_cell_system(system, 'noise_field.field_csd')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_detectors(detectors)
    terms = _check_terms(terms)
    _check_covariance(covariance, system)
    rows, y0 = _rows(system, detectors)
    D, n = len(detectors), system.n
    rank1 = isinstance(covariance, PropagatingCovariance) and covariance.rank_one
    S = np.empty((omega.size, D, D), dtype=complex)
    m_all = np.empty((omega.size, D), dtype=complex) if rank1 else None
    be = np.empty((omega.size, D))
    for i, w in enumerate(omega):
        K, be[i] = _element_kernel(system, detectors, rows, y0, terms, w)
        if rank1:
            m = K@covariance.factor(w)
            m_all[i] = m
            S[i] = covariance.level*np.outer(m, m.conj())
        else:
            sig = covariance.matrix(w)
            if sig.shape != (n, n):
                raise ValueError(f'the covariance at omega = {w:g} is {sig.shape}, '
                                 f'not ({n}, {n})')
            P = (K@sig)@K.conj().T
            S[i] = 0.5*(P+P.conj().T)
    if noise_csd is not None:
        e = spectra.check_csd(noise_csd, 'detector noise CSD S_e')
        if e.shape != S.shape:
            raise ValueError(f'detector noise CSD must be {S.shape}, got {e.shape}')
        S = S+e
    S = spectra.check_csd(S, 'detector CSD S_y')
    s_e = np.zeros(S.shape, dtype=complex) if noise_csd is None else e.copy()
    flag, record = _propagating_flags(system, terms, covariance, omega)
    lo, hi = system.verified_band_rad_s
    unit = terms[0].unit
    checked, exact_record = exact_route_record(system, detectors, terms, covariance, omega)
    return dict(f_hz=f_hz, omega_rad_s=omega, S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(),
                **spectra.band_flags(omega, system.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                covariance=covariance.describe(), rank1_factor=m_all,
                rank1_level=(covariance.level if rank1 else None),
                propagating_unverified=flag, propagating_verification=record,
                backward_error=be, backward_error_axes=('f', 'detector'),
                amplitude_unit=unit, amplitude_unit_text=noise_sim.UNIT_TEXT[unit],
                definition=('S_y = K_T Sigma_p K_T^H + S_e (rank 1: S_in m m^H + S_e, '
                            'm = K_T w); K_T[d, k] = E_d N_d y_d^T b_{T,k}'),
                terms=[t.describe() for t in terms],
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(),
                exact_route_checked=checked, exact_route_verification=exact_record)


# ---------------------------------------------------------------------------
# the exact route of a propagating covariance (full window)
# ---------------------------------------------------------------------------

PANELS = (1, 2)


def _theta_rule(n_theta: int, panels: int, k: float, ell: float):
    """(theta, weights) of the Gauss-Legendre rule on [-pi/2, pi/2]:
    panels=1 n_theta nodes; panels=2 n_theta/2 nodes on each of [-pi/2,
    theta_p] and [theta_p, pi/2], theta_p = atan(k ell) (the image of
    k' = 0)."""
    if panels == 1:
        x, v = leggauss(n_theta)
        return x*(np.pi/2), v*(np.pi/2)
    tp = math.atan(k*ell)
    x, v = leggauss(n_theta//2)
    th, wt = [], []
    for a, b in ((-np.pi/2, tp), (tp, np.pi/2)):
        th.append(0.5*(b-a)*x+0.5*(a+b))
        wt.append(0.5*(b-a)*v)
    return np.concatenate(th), np.concatenate(wt)


def _exact_forcing(system: noise_sim.NoiseSystem, terms) -> dict:
    """The propagating_reference forcing dict of absorption and fission
    terms: absolute amplitudes per group, coefficient x group weight x the
    critical cross section (relative) or x 1 (1/cm), summed per kind."""
    G = system.G
    amp = {'sigma_a': np.zeros(G), 'nu_sigma_f': np.zeros(G)}
    for t in terms:
        if not isinstance(t, noise_sim.Term) or t.kind not in EXACT_TERM_KINDS:
            raise ValueError(f'exact_propagating_csd takes absorption and fission terms '
                             f'only, got a {t.kind} term')
        key = 'sigma_a' if t.kind == 'absorption' else 'nu_sigma_f'
        w = noise_sim._weights(t.groups, G, f'{t.kind} term')
        if t.unit == noise_sim.RELATIVE:
            scale = system.group_values(key)
            zero = [int(g) for g in np.flatnonzero(w) if scale[g] == 0]
            if zero:
                raise ValueError(f'relative {t.kind} amplitude of group(s) {zero}: '
                                 f'{key} is 0 there (use 1/cm)')
        else:
            scale = np.ones(G)
        amp[key] = amp[key]+t.coefficient*w*scale
    return {key: a for key, a in amp.items() if np.any(a != 0)}


# A supplied phi0 must be a positive multiple c of the exact critical state
# to this per-group relative shape discrepancy, or the exact routes refuse it.
PHI0_SHAPE_RTOL = 1e-12


def _production(system: noise_sim.NoiseSystem, phi: np.ndarray) -> float:
    """P(phi) = sum_g nu_sigma_f,g sum_i phi_g,i dx_i of (G, n) cell
    averages, with the system's critical nu_sigma_f (the production integral
    of noise_sim.PHI0_NORMALIZATION per unit transverse area)."""
    nsf = system.group_values('nu_sigma_f')
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    return float(np.sum(nsf[:, None]*phi*dx[None, :]))


def _exact_steady(system: noise_sim.NoiseSystem, root_bracket, route: str) -> dict:
    """The exact critical state of a flowing system and the normalization
    of its phi0 (the exact routes).

    st: flowing.static_reference_cell_averages with the system's medium,
    precursors, length, loop, return fraction, mesh, faces and critical
    sigma_a, root_bracket passed through (unit production); phi0 (G, n): its
    cell averages (real parts); phi0_scale c = P(system.phi0)/P(phi0) (P the
    production integral, _production, the same expression on both arrays, so
    a phi0 bitwise equal to the reconstruction gives c = 1.0 exactly);
    phi0_shape_discrepancy = max_g max_i |system.phi0_g,i - c phi0_g,i| /
    max_i |c phi0_g,i| (per group, worst group). Raises ValueError, naming
    phi0, the scale and the discrepancy, unless c is finite and positive and
    the discrepancy is <= PHI0_SHAPE_RTOL: a phi0 that is not a positive
    multiple of the exact critical state has no exact counterpart."""
    G = system.G
    sa = system.group_values('sigma_a')
    st = flowing.static_reference_cell_averages(
        system.medium, system.precursors, float(system.mesh.length), system.loop_time_s,
        system.return_fraction, system.mesh, sigma_a=(float(sa[0]) if G == 1 else sa),
        root_bracket=root_bracket, left=system.faces[0], right=system.faces[1])
    rec = np.array(np.atleast_2d(np.real(np.asarray(st['phi0']))), dtype=float)
    if rec.shape != system.phi0.shape:
        raise ValueError(f'{route}: the exact critical state has shape {rec.shape}, '
                         f'phi0 {system.phi0.shape}')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        c = float(np.float64(_production(system, system.phi0))/
                  np.float64(_production(system, rec)))
        ref = c*rec
        disc = float(np.max(np.abs(system.phi0-ref).max(axis=1)/np.abs(ref).max(axis=1)))
    if not (np.isfinite(c) and c > 0 and disc <= PHI0_SHAPE_RTOL):
        raise ValueError(f'{route}: phi0 is not a positive multiple of the exact critical '
                         f'state (phi0 scale c = P(phi0)/P(exact) = {c!r}, per-group shape '
                         f'discrepancy {disc:.3e}; accepted only for a finite c > 0 and a '
                         f'discrepancy <= PHI0_SHAPE_RTOL = {PHI0_SHAPE_RTOL:.0e})')
    return dict(st=st, phi0=rec, phi0_scale=c, phi0_shape_discrepancy=disc)


def exact_propagating_csd(system: noise_sim.NoiseSystem, detectors, terms, omega, *,
                          S_in, ell=None, u_p=None, n_theta: int = 128, panels: int = 1,
                          root_bracket=None) -> dict:
    """The exact route of a propagating covariance on the full window:
    with p_l(kappa) = l/(pi (1 + kappa^2 l^2)) and kappa = tan(theta)/l,

        S_y = (S_in/pi) int_{-pi/2}^{pi/2} y(k - tan(theta)/l) y(.)^H d theta,

    Gauss-Legendre in theta (n_theta nodes; panels=2: n_theta/2 on each of
    [-pi/2, theta_p] and [theta_p, pi/2], theta_p = atan(k l)), each outer
    product accumulated (S_y Hermitian by construction); l = inf: S_y = S_in
    y(k) y(k)^H. k = omega/u_p (u_p default the system's speed; math.inf:
    k = 0). y(k') (D,): the detector rows (normalization and electronics as
    in field_csd; face currents through the FV row) applied to the exact
    cell averages of flowing.propagating_reference_cell_averages driven by
    the terms' amplitudes (coefficient x group weight x the critical cross
    section for relative terms) modulated by exp(-i k' x), with the
    system's critical sigma_a, faces, loop and return fraction, and
    root_bracket passed through. Flowing systems only; terms: absorption
    and fission (uniform shape, one unit), removal and source refused. A
    refusal of the reference at a node is re-raised as ValueError naming
    the node. omega: real, > 0 (bool and complex values refused).

    Normalization: the reference
    linearizes about its own unit-production critical state, so the route
    carries the system's: c = phi0_scale (_exact_steady: the production
    integral of system.phi0 over that of the exact state, reconstructed by
    flowing.static_reference_cell_averages with the same data and
    root_bracket), y_d = c r_d^T phi (r_d the detector row, phi the exact
    response) and, for 'own', y0_d = c r_d^T phi0 (phi0 the exact steady
    cell averages), the same steady field as the response. Hence for
    system.scaled(c) the absolute responses scale by c and 'own' ones not
    (absorption and fission forcing is proportional to phi0). A phi0 that
    is not a positive
    multiple of the exact state (per-group shape discrepancy above
    PHI0_SHAPE_RTOL = 1e-12) is refused (ValueError naming phi0 and the
    discrepancy), after the input checks and before any noise-response
    solve; every flowing_system system has c = 1.0 and discrepancy 0.0.

    Returns omega_rad_s, f_hz, S_y (F, D, D), S_in, ell_cm, u_p_cm_s, k
    (F,), n_theta, panels, theta (F, nodes) (None at l = inf), k_prime
    (F, nodes), weights (F, nodes) (the theta weights over pi; 1 at
    l = inf), responses (F, nodes, D), error_estimate (F, nodes) (the
    reference's), phi0_scale, phi0_shape_discrepancy, forcing (the
    amplitudes), sigma_a, root_bracket, detectors, terms and the
    conventions."""
    noise_sim.refuse_cell_system(system, 'noise_field.exact_propagating_csd')
    if system.kind != 'flowing':
        raise ValueError('exact_propagating_csd needs a flowing system (the exact '
                         'route is flowing.propagating_reference_cell_averages)')
    if spectra._holds_bool(omega) or _holds_complex(omega):
        raise ValueError('omega must hold real frequencies (rad/s), not bool or complex values')
    f_hz, om = spectra.frequency_axes(np.atleast_1d(np.asarray(omega, dtype=float)))
    detectors = _check_detectors(detectors)
    terms = _check_terms(terms)
    forcing = _exact_forcing(system, terms)
    if not forcing:
        raise ValueError('exact_propagating_csd: every amplitude is zero')
    level = _level(S_in, 'S_in', 'Hz', 'one')
    if u_p is None:
        u_p = system.u
    u_p = _float_or_nan(u_p)
    if not u_p > 0:
        raise ValueError(f'u_p must be > 0 (math.inf: k = 0), got {u_p!r}')
    ell = math.inf if ell is None else _float_or_nan(ell)
    if not ell > 0:
        raise ValueError(f'ell must be > 0 (None or math.inf: rank 1), got {ell!r}')
    if isinstance(n_theta, (bool, np.bool_)) or not isinstance(n_theta, (int, np.integer)) \
            or n_theta < 1:
        raise ValueError(f'n_theta must be a positive integer, got {n_theta!r}')
    if panels not in PANELS or isinstance(panels, (bool, np.bool_)):
        raise ValueError(f'panels must be one of {PANELS}, got {panels!r}')
    if panels == 2 and n_theta % 2:
        raise ValueError(f'panels=2 needs an even n_theta, got {n_theta}')
    rows, y0 = _rows(system, detectors)
    steady = _exact_steady(system, root_bracket, 'exact_propagating_csd')
    scale = steady['phi0_scale']
    y0 = scale*(rows@steady['phi0'].ravel())
    G, D = system.G, len(detectors)
    sa = system.group_values('sigma_a')
    sigma_a = float(sa[0]) if G == 1 else sa
    rank1 = math.isinf(ell)
    nodes = 1 if rank1 else int(n_theta)
    S = np.zeros((om.size, D, D), dtype=complex)
    theta = None if rank1 else np.empty((om.size, nodes))
    kp_all = np.empty((om.size, nodes))
    wt_all = np.empty((om.size, nodes))
    Y = np.empty((om.size, nodes, D), dtype=complex)
    est = np.empty((om.size, nodes))
    ks = np.empty(om.size)
    for i, w in enumerate(om):
        k = 0.0 if math.isinf(u_p) else w/u_p
        ks[i] = k
        if rank1:
            kp, wt = np.array([k]), np.array([1.0])
        else:
            th, v = _theta_rule(nodes, int(panels), k, ell)
            theta[i] = th
            kp, wt = k-np.tan(th)/ell, v/np.pi
        kp_all[i], wt_all[i] = kp, wt
        acc = np.zeros((D, D), dtype=complex)
        for j, kj in enumerate(kp):
            try:
                r = flowing.propagating_reference_cell_averages(
                    system.medium, system.precursors, system.mesh, float(w),
                    system.loop_time_s, system.return_fraction, forcing, k=float(kj),
                    sigma_a=sigma_a, root_bracket=root_bracket,
                    left=system.faces[0], right=system.faces[1])
            except ValueError as exc:
                where = ('' if rank1 else f'node {j} of {nodes} (theta = '
                         f'{theta[i, j]!r}), ')
                raise ValueError(f'exact_propagating_csd: the exact route refused at '
                                 f'omega = {w!r} rad/s, {where}k\' = {float(kj)!r} rad/cm: '
                                 f'{exc}') from exc
            y = scale*(rows@np.atleast_2d(np.asarray(r['phi'])).ravel())
            for d_i, d in enumerate(detectors):
                if d.normalization == 'own':
                    y[d_i] = y[d_i]/y0[d_i]
                if d.electronics is not None:
                    y[d_i] = y[d_i]*d.electronics_factor(w)
            Y[i, j], est[i, j] = y, r['error_estimate']
            acc = acc+wt[j]*np.outer(y, y.conj())
        S[i] = level*acc
    if not np.all(np.isfinite(S)):
        raise FloatingPointError('non-finite exact propagating CSD')
    return dict(omega_rad_s=om, f_hz=f_hz, S_y=S, S_in=level,
                ell_cm=(None if rank1 else ell), u_p_cm_s=u_p, k=ks,
                n_theta=(None if rank1 else int(n_theta)),
                panels=(None if rank1 else int(panels)), theta=theta, k_prime=kp_all,
                weights=wt_all, responses=Y, error_estimate=est,
                phi0_scale=scale, phi0_shape_discrepancy=steady['phi0_shape_discrepancy'],
                forcing={key: a.tolist() for key, a in forcing.items()},
                sigma_a=sa.tolist(),
                root_bracket=(None if root_bracket is None else list(root_bracket)),
                detectors=[d.describe(system) for d in detectors],
                terms=[t.describe() for t in terms],
                definition=('S_y = (S_in/pi) int y(k - tan(theta)/l) y^H d theta (Gauss-'
                            'Legendre in theta); l = inf: S_in y(k) y(k)^H; y the rows of '
                            'the exact cell averages of propagating_reference_cell_averages'),
                conventions=spectra.conventions())


# ---------------------------------------------------------------------------
# the exact route of a local-white covariance
# ---------------------------------------------------------------------------

def _positive_int(value, what: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) \
            or value < 1:
        raise ValueError(f'{what} must be a positive integer, got {value!r}')
    return int(value)


def _gauss_pieces(a: float, b: float, piece_cm: float, nodes: int) -> tuple:
    """(x, w) of Gauss-Legendre with `nodes` nodes on each of the equal
    pieces of [a, b] of at most piece_cm (1 + 1e-12) cm."""
    count = max(1, math.ceil((b-a)/piece_cm*(1.0-1e-12)))
    t, v = leggauss(nodes)
    edges = [a+(b-a)*j/count for j in range(count)]+[b]
    xs = [0.5*(hi-lo)*t+0.5*(hi+lo) for lo, hi in zip(edges[:-1], edges[1:])]
    ws = [0.5*(hi-lo)*v for lo, hi in zip(edges[:-1], edges[1:])]
    return np.concatenate(xs), np.concatenate(ws)


def _exact_functional(detector, length: float, x0, piece_cm: float, x_nodes: int):
    """(points, weights) of the exact functional of a uniform or window
    detector, (1/(b - a)) int_a^b dx, the interval cut at x0 when it lies
    inside (x0 None: no cut)."""
    a, b = (0.0, float(length)) if detector.kind == 'uniform' else \
        (float(detector.x_lo_cm), float(detector.x_hi_cm))
    cuts = [a, float(x0), b] if x0 is not None and a < x0 < b else [a, b]
    xs, ws = [], []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        x, w = _gauss_pieces(lo, hi, piece_cm, x_nodes)
        xs.append(x)
        ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)/(b-a)


def _exact_detectors(system: noise_sim.NoiseSystem, detectors) -> tuple:
    """The detectors of the exact local-white route: uniform and window
    noise_sim.Detector (window inside the slab) and FaceCurrent (zero_flux
    face); a point detector has no exact functional (ValueError). Returns
    the group weights (D, G)."""
    G, L = system.G, float(system.mesh.length)
    weights = []
    for d in detectors:
        if isinstance(d, FaceCurrent):
            d.check_face(system)
        elif d.kind == 'point':
            raise ValueError(f'detector {d.name!r}: a point detector has no exact '
                             'functional (exact_local_white_csd takes uniform, window '
                             'and face-current detectors)')
        elif d.kind == 'window':
            noise_sim._check_window(d.x_lo_cm, d.x_hi_cm, L, 'detector')
        weights.append(d.group_weights(G))
    return np.array(weights)


def _detector_values(system, detectors, weights, phi, J, layout) -> np.ndarray:
    """(D,) the exact functionals of the state (phi, J) at the points of
    layout (one (slice, weights) per in-core detector, the face indices of
    x = 0 and x = L): sum_g w_g (1/(b - a)) int phi_g; a face current sum_g
    w_g J_out,g, J_out = J(0) (left) and -J(L) (right)."""
    out = np.empty(len(detectors), dtype=complex)
    i0, iL = layout['faces']
    for j, d in enumerate(detectors):
        w = weights[j]
        if isinstance(d, FaceCurrent):
            out[j] = w@(J[:, i0] if d.face == 'left' else -J[:, iL])
        else:
            sl, qw = layout['detectors'][j]
            out[j] = w@(phi[:, sl]@qw)
    return out


def _point_layout(detectors, length: float, x0, piece_cm: float, x_nodes: int) -> tuple:
    """(points, layout) of every exact functional at once (x0 the cut point
    or None)."""
    pts, det = [], []
    start = 0
    for d in detectors:
        if isinstance(d, FaceCurrent):
            det.append(None)
            continue
        x, w = _exact_functional(d, length, x0, piece_cm, x_nodes)
        pts.append(x)
        det.append((slice(start, start+x.size), w))
        start += x.size
    pts.append(np.array([0.0, float(length)]))
    return np.concatenate(pts), dict(detectors=det, faces=(start, start+1))


def _point_strengths(system: noise_sim.NoiseSystem, terms, phi0_x: np.ndarray,
                     chi_p: np.ndarray, betas: np.ndarray) -> tuple:
    """(s_n (G,), s_c (C,)): the point forcing of the term set at x0 per
    unit amplitude, the continuous counterpart of each term's FV forcing:
    absorption -delta_g phi0_g(x0) in group g; fission chi_p,g sum_h (1 -
    sum_i beta_ih) delta_h phi0_h(x0) in group g and sum_h beta_ih delta_h
    phi0_h(x0) on the conservative row of family i; source coefficient x
    w_g in group g; removal (g <- h) -delta phi0_h(x0) in h, +delta
    phi0_h(x0) in g. delta: coefficient x group weight x the critical cross
    section (relative) or x 1 (1/cm)."""
    G, C = system.G, system.C
    s_n, s_c = np.zeros(G), np.zeros(C)
    for t in terms:
        if isinstance(t, RemovalTerm):
            d = t.delta(system)
            g, h = t.to_group, t.from_group
            s_n[h] -= d*phi0_x[h]
            s_n[g] += d*phi0_x[h]
            continue
        w = noise_sim._weights(t.groups, G, f'{t.kind} term')
        if t.kind == 'source':
            s_n += t.coefficient*w
            continue
        key = 'sigma_a' if t.kind == 'absorption' else 'nu_sigma_f'
        if t.unit == noise_sim.RELATIVE:
            scale = system.group_values(key)
            zero = [int(g) for g in np.flatnonzero(w) if scale[g] == 0]
            if zero:
                raise ValueError(f'relative {t.kind} amplitude of group(s) {zero}: '
                                 f'{key} is 0 there (use 1/cm)')
        else:
            scale = np.ones(G)
        delta = t.coefficient*w*scale
        if t.kind == 'absorption':
            s_n -= delta*phi0_x
        else:
            pert = delta*phi0_x
            s_n += chi_p*float(np.sum((1.0-betas.sum(axis=0))*pert))
            s_c += betas@pert
    return s_n, s_c


def _x0_rule(system: noise_sim.NoiseSystem, detectors, sigma2: np.ndarray,
             nodes: int, piece_cm: float) -> tuple:
    """(x0 (Q,), weights (Q,) = Gauss-Legendre weight x sigma^2(x0), cells
    (Q,)): breakpoints 0, L, both ends of every window detector and every
    cell edge across which sigma^2 changes; each interval cut into equal
    pieces of at most piece_cm, nodes Gauss-Legendre nodes per piece;
    sigma^2 the value of the cell holding the interval (constant on it);
    intervals with sigma^2 = 0 skipped."""
    m = system.mesh
    L = float(m.length)
    left, right = noise_sim._cell_edges(m)
    bps = [0.0, L]
    for d in detectors:
        if isinstance(d, noise_sim.Detector) and d.kind == 'window':
            bps += [float(d.x_lo_cm), float(d.x_hi_cm)]
    change = np.flatnonzero(sigma2[1:] != sigma2[:-1])
    bps += [float(v) for v in right[change]]
    bps = np.unique(np.clip(np.array(bps), 0.0, L))
    xs, ws, cells = [], [], []
    for a, b in zip(bps[:-1], bps[1:]):
        if not b > a:
            continue
        cell = int(np.clip(np.searchsorted(left, 0.5*(a+b), side='right')-1, 0, m.n_cells-1))
        s2 = float(sigma2[cell])
        if s2 == 0:
            continue
        x, w = _gauss_pieces(float(a), float(b), piece_cm, nodes)
        xs.append(x)
        ws.append(w*s2)
        cells.append(np.full(x.size, cell))
    if not xs:
        raise ValueError('exact_local_white_csd: sigma^2 is zero in every cell')
    return np.concatenate(xs), np.concatenate(ws), np.concatenate(cells)


def exact_local_white_csd(system: noise_sim.NoiseSystem, detectors, terms, covariance,
                          omega, *, nodes: int = 8, piece_cm: float = 2.0,
                          x_nodes: int = 12, root_bracket=None) -> dict:
    """The independent exact route of a local-white covariance (C1):

        S_y = int sigma^2(x0) Y(x0) Y(x0)^H dx0,

    Y_d(x0) the exact response of detector d to the term set's forcing
    concentrated at x0 (per unit amplitude of p). Flowing systems only
    (ValueError otherwise); covariance a LocalWhiteCovariance on the
    system's mesh; terms as field_csd's (noise_sim.Term absorption,
    fission or source with the uniform shape, and RemovalTerm, one unit);
    detectors uniform, window or FaceCurrent (a point detector: ValueError).

    The critical state: flowing.static_reference_cell_averages with the
    system's medium, precursors, length, loop, return fraction, mesh, faces
    and sigma_a, root_bracket passed through; point values phi0_g(x) and
    J0_g(x) by flowing.state_at_points from its coefficient (real parts),
    times the system's normalization c = phi0_scale (_exact_steady: the
    production integral of system.phi0 over that of the exact state). Both the
    point forcing of absorption, fission and removal terms and the steady
    functionals y0 carry c, a source term's strength does not; so for
    system.scaled(c) absolute responses scale by c and 'own' ones not for
    cross-section terms, and a source term's absolute responses stay and its
    'own' ones scale by 1/c. A phi0 that is not a positive multiple of the
    exact state (per-group shape discrepancy above PHI0_SHAPE_RTOL = 1e-12) is
    refused (ValueError naming phi0 and the discrepancy) after the argument
    checks and before any noise-response solve; every flowing_system system has
    c = 1.0 and discrepancy 0.0.
    The point forcing at x0 (_point_strengths) is applied by
    flowing.point_source_response(..., group=g or family=i) with unit
    strength, one call per x0 and per source of nonzero strength, combined
    linearly. Exact functionals: uniform (1/L) int_0^L sum_g w_g phi_g dx,
    window (1/(b - a)) int_a^b, by Gauss-Legendre with x_nodes nodes on
    each equal piece of at most piece_cm, the interval cut at x0 when it
    lies inside; FaceCurrent sum_g w_g J_out,g, J_out = J(0) (left) and
    -J(L) (right), J = +D phi'. 'own': divided by the same functional of
    (phi0, J0); electronics as field_csd. x0 quadrature (_x0_rule):
    breakpoints 0, L, both ends of every window detector and every cell
    edge across which sigma^2 changes, equal pieces of at most piece_cm,
    nodes Gauss-Legendre nodes each, sigma^2 of the cell holding x0, pieces
    with sigma^2 = 0 skipped; S_y = sum_q v_q sigma^2(x_q) Y_q Y_q^H
    (Hermitian by construction), then spectra.check_csd. A refusal of the
    reference at a node is raised again as ValueError naming x0 and omega.

    Returns omega_rad_s, f_hz, S_y (F, D, D), x0 (Q,), weights (Q,) (v_q
    sigma^2(x_q)), responses (F, Q, D), y0 (D,) (exact functionals of the
    steady state, normalization c included), phi0_scale,
    phi0_shape_discrepancy, point_solves, nodes, piece_cm, x_nodes, root_bracket,
    sigma_a, the definition, the detector, term and covariance descriptions
    and the conventions."""
    noise_sim.refuse_cell_system(system, 'noise_field.exact_local_white_csd')
    if system.kind != 'flowing':
        raise ValueError('exact_local_white_csd needs a flowing system (the exact route '
                         'is flowing.point_source_response)')
    f_hz, om = spectra.frequency_axes(np.atleast_1d(np.asarray(omega)))
    detectors = _check_detectors(detectors)
    terms = _check_terms(terms)
    if not isinstance(covariance, LocalWhiteCovariance):
        raise ValueError('exact_local_white_csd takes a local_white covariance, got '
                         f'{type(covariance).__name__}')
    _check_covariance(covariance, system)
    nodes = _positive_int(nodes, 'nodes')
    x_nodes = _positive_int(x_nodes, 'x_nodes')
    piece = (float(piece_cm) if isinstance(piece_cm, numbers.Real)
             and not isinstance(piece_cm, (bool, np.bool_)) else math.nan)
    if not (np.isfinite(piece) and piece > 0):
        raise ValueError(f'piece_cm must be finite and positive, got {piece_cm!r}')
    weights_g = _exact_detectors(system, detectors)
    G, C, D, n = system.G, system.C, len(detectors), system.n
    m = system.mesh
    L = float(m.length)
    exact = _exact_steady(system, root_bracket, 'exact_local_white_csd')
    st, scale = exact['st'], exact['phi0_scale']
    medium = dict(system.medium, sigma_a=st['sigma_a'])

    def steady(x):
        r = flowing.state_at_points(medium, system.precursors, L, st['coefficient'], x)
        return (np.real(np.atleast_2d(np.asarray(r['phi']))),
                np.real(np.atleast_2d(np.asarray(r['J']))))

    pts, layout = _point_layout(detectors, L, None, piece, x_nodes)
    phi0_d, J0_d = steady(pts)
    # c applied to the functionals, not to (phi0_d, J0_d): a scaled copy is
    # contiguous where steady()'s real parts are strided views, and the
    # functionals' matrix products would then round differently at c = 1
    y0 = scale*np.real(_detector_values(system, detectors, weights_g, phi0_d, J0_d, layout))
    own = np.array([d.normalization == 'own' for d in detectors])
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: exact steady value y0 = {v} is not '
                             "positive ('own' normalization)")
    x0, wq, cells = _x0_rule(system, detectors, np.asarray(covariance.sigma2, dtype=float),
                             nodes, piece)
    phi0_x0 = scale*steady(x0)[0]
    betas, _ = flowing._precursor_arrays(system.precursors, G)
    chi_cells = flowing._chi_prompt_cells(system.chi_prompt, G, n)
    strengths = [_point_strengths(system, terms, phi0_x0[:, q], chi_cells[:, cells[q]], betas)
                 for q in range(x0.size)]
    layouts = [_point_layout(detectors, L, xq, piece, x_nodes) for xq in x0]
    S = np.zeros((om.size, D, D), dtype=complex)
    Y = np.empty((om.size, x0.size, D), dtype=complex)
    solves = 0
    for i, w in enumerate(om):
        elec = [None if d.electronics is None else d.electronics_factor(w) for d in detectors]
        acc = np.zeros((D, D), dtype=complex)
        for q, xq in enumerate(x0):
            s_n, s_c = strengths[q]
            pts, layout = layouts[q]
            phi = np.zeros((G, pts.size), dtype=complex)
            J = np.zeros((G, pts.size), dtype=complex)
            sources = [(dict(group=g), s_n[g]) for g in range(G) if s_n[g] != 0] + \
                      [(dict(family=c), s_c[c]) for c in range(C) if s_c[c] != 0]
            for kw, s in sources:
                try:
                    r = flowing.point_source_response(
                        medium, system.precursors, L, system.loop_time_s,
                        system.return_fraction, pts, float(xq), float(w),
                        left=system.faces[0], right=system.faces[1], **kw)
                except ValueError as exc:
                    raise ValueError(f'exact_local_white_csd: the exact route refused at '
                                     f'omega = {float(w)!r} rad/s, x0 = {float(xq)!r} cm '
                                     f'({kw}): {exc}') from exc
                solves += 1
                phi += s*np.atleast_2d(np.asarray(r['phi']))
                J += s*np.atleast_2d(np.asarray(r['J']))
            y = _detector_values(system, detectors, weights_g, phi, J, layout)
            y[own] = y[own]/y0[own]
            for j, e in enumerate(elec):
                if e is not None:
                    y[j] = y[j]*e
            Y[i, q] = y
            acc = acc+wq[q]*np.outer(y, y.conj())
        S[i] = acc
    if not np.all(np.isfinite(S)):
        raise FloatingPointError('non-finite exact local-white CSD')
    S = spectra.check_csd(S, 'exact local-white CSD S_y')
    return dict(omega_rad_s=om, f_hz=f_hz, S_y=S, x0=x0, weights=wq, responses=Y,
                y0=y0, phi0_scale=scale,
                phi0_shape_discrepancy=exact['phi0_shape_discrepancy'],
                point_solves=solves, nodes=nodes, piece_cm=piece, x_nodes=x_nodes,
                root_bracket=(None if root_bracket is None else list(root_bracket)),
                sigma_a=np.atleast_1d(st['sigma_a']).tolist(),
                definition=('S_y = int sigma^2(x0) Y(x0) Y(x0)^H dx0 (Gauss-Legendre in '
                            'x0); Y_d(x0) the exact functional of the exact response '
                            '(flowing.point_source_response) to the term set forcing '
                            'concentrated at x0, with point values of the exact critical '
                            'state'),
                detectors=[d.describe(system) for d in detectors],
                terms=[t.describe() for t in terms], covariance=covariance.describe(),
                conventions=spectra.conventions())


# ---------------------------------------------------------------------------
# the exact-route record
# ---------------------------------------------------------------------------

# The two shipped media of the common sets, by value (configs/materials/);
# the system class compares a system's medium and precursors with
# these by exact float equality (the sigma_a here is the YAML's, not the
# critical value, and is not compared).
C8_MEDIA = {
    'msr_1g_flowing': dict(
        path='configs/materials/msr_1g_flowing.yaml',
        sha256='e728652dcca940f97c35b0b95837925ae0fb7917543e2196ed364e50353c5ed0',
        medium={'D': 1.0, 'v': 2.2e+5, 'sigma_a': 1.0e-2, 'nu_sigma_f': 1.0e-2, 'u': 20.0},
        precursors=[{'beta': 0.0064, 'lambda': 0.0784}]),
    'msr_2g_flowing': dict(
        path='configs/materials/msr_2g_flowing.yaml',
        sha256='817d7c981f8dff2819872b6faeed73b91f04bec104131d9bae05adf7febd3ed2',
        medium={'D': [1.45, 0.85], 'v': [1.8e+7, 4.0e+5], 'sigma_a': [2.0e-3, 1.73e-2],
                'nu_sigma_f': [1.0e-3, 2.02e-2], 'u': 20.0,
                'scatter': [[0.0, 0.0], [8.3e-3, 0.0]], 'chi_prompt': [1.0, 0.0]},
        precursors=[{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]),
}
C8_LENGTH_CM = 100.0
C8_LOOP_TIME_S = 8.0
C8_RETURN_FRACTION = 1.0
C8_SIGMA_A_RTOL = 1e-5
# The default scan's critical sigma_a (per group) of each configuration
# (flowing.static_reference_cell_averages without sigma_a).
C8_CRITICAL_SIGMA_A = {
    '1g-reflecting-loop': (0.009961383758325103,),
    '1g-reflecting-open': (0.0099470184139513,),
    '1g-zero_flux-loop': (0.008969846030344635,),
    '1g-zero_flux-open': (0.00895826974908341,),
    '2g-reflecting-loop': (0.0020615993932361736, 0.0178328347514929),
    '2g-reflecting-open': (0.002058904745200925, 0.017809526045988),
    '2g-zero_flux-loop': (0.001744527779183045, 0.015090165289933339),
    '2g-zero_flux-open': (0.0017425344806072096, 0.015072923257252362),
}
C8_IDS = tuple(C8_CRITICAL_SIGMA_A)
SYSTEM_SETS = {'C8': C8_IDS,
               'ZF4': tuple(c for c in C8_IDS if '-zero_flux-' in c),
               'ZF-loop': tuple(c for c in C8_IDS if c.endswith('-zero_flux-loop'))}
D1D_WINDOW_CENTERS_CM = (15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
D1D_HALF_WIDTH_CM = 1.0
D1D_GROUP_WEIGHTS = {1: ((1.0,),), 2: ((1.0, 1.0), (1.0, 0.0))}
CARRIER_SPEEDS_CM_S = (10.0, 40.0)
DECORRELATION_LENGTHS_CM = (5.0, 20.0, 100.0)
ZONE_EDGES_CM = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
EXACT_ROUTE_RTOL = 1e-12
TERM_CLASSES = ('abs', 'void0', 'void', 'fissile0.6')
FISSILE_ROUTE_SHARE = 0.6     # the absorption share of term class fissile0.6 (row R9 of EXACT_ROUTE_DOMAINS)

# Two limits of the rows, which narrow four of them (R8, and R3-R5). Both were set
# after the results, where the checks failed on part of the rows as first written;
# the checks and their bounds did not change.
# (1) R8 claims the fission-void term classes (void0, void) on the zero-flux slabs
# only: fission_void_systems = 'ZF4' on R8, None elsewhere. Earlier: R8 on all of C8
# for abs, void0, and void. On the reflecting slabs e_pair was 2.29e-2 and 2.35e-2
# at 512 cells against the bound 2e-2 (open inlet, zone [20, 40] cm, 3 rad/s), and
# e_pair(2048) >= e_pair(512) at 6 of 840 values (loop slabs, 10 and 30 rad/s).
# (2) R3-R5 claim the interval between two consecutive frequencies of their check
# (gated_omega_rad_s, OMEGA_Q_RAD_S) only when the check holds at both for every
# detector; a point where it does not (failed_points) and the intervals that touch
# it are not claimed. Earlier: every row's whole closed interval. e_d(1024) <
# e_d(256) failed at 56 of 5712 values (10, 10^1.25, and 30 rad/s); the bound
# e_d(1024) <= 2e-2 held at every value (at most 8.52e-3).
# backed_by holds the label of the check that supports a row; EXACT_ROUTE_BASIS
# says under the row's name what that check compares, at which frequencies, and
# its limit.
FISSION_VOID_CLASSES = ('void0', 'void')
OMEGA_Q_RAD_S = tuple(sorted({0.1, 0.3, 0.8, 3.0, 30.0} | {10.0**(-1+k/4) for k in range(10)}))
_W10, _W17, _W30 = 10.0, 10.0**1.25, 30.0

EXACT_ROUTE_DOMAINS = (
    dict(row='R1', backed_by='G2.7 (a1); G2b.6', systems='C8', n_cells=(1024,),
         covariance=('rank1(u)',), terms=('void0',), omega_rad_s=(0.1, 0.8),
         fission_void_systems=None, gated_omega_rad_s=None, failed_points=()),
    dict(row='R2', backed_by='G2.7 (a2); G2b.6', systems='C8', n_cells=(1024,),
         covariance=('rank1(u)',), terms=('abs',), omega_rad_s=(0.1, 30.0),
         fission_void_systems=None, gated_omega_rad_s=None, failed_points=()),
    dict(row='R3', backed_by='G2b.5 (a)', systems='C8', n_cells=(1024,),
         covariance=('rank1(40)',), terms=('abs',), omega_rad_s=(0.1, 30.0),
         fission_void_systems=None, gated_omega_rad_s=OMEGA_Q_RAD_S,
         failed_points=(('1g-reflecting-loop', _W10), ('1g-reflecting-loop', _W17),
                        ('1g-reflecting-open', _W10), ('2g-reflecting-loop', _W10),
                        ('2g-reflecting-loop', _W17), ('2g-reflecting-loop', _W30),
                        ('2g-reflecting-open', _W17), ('2g-reflecting-open', _W30))),
    dict(row='R4', backed_by='G2b.5 (a)', systems='C8', n_cells=(1024,),
         covariance=('rank1(10)',), terms=('abs',), omega_rad_s=(0.1, 10.0),
         fission_void_systems=None, gated_omega_rad_s=OMEGA_Q_RAD_S,
         failed_points=(('1g-reflecting-loop', _W10), ('1g-reflecting-open', _W10))),
    dict(row='R5', backed_by='G2b.5 (a)', systems='ZF4', n_cells=(1024,),
         covariance=('rank1(40)',), terms=('void0',), omega_rad_s=(0.1, 30.0),
         fission_void_systems=None, gated_omega_rad_s=OMEGA_Q_RAD_S,
         failed_points=(('2g-zero_flux-open', _W10),)),
    dict(row='R6', backed_by='G2b.4', systems='ZF4', n_cells=(1024,),
         covariance=('decorrelated(5, u)', 'decorrelated(20, u)', 'decorrelated(100, u)'),
         terms=('abs', 'void0'), omega_rad_s=(0.1, 30.0),
         fission_void_systems=None, gated_omega_rad_s=None, failed_points=()),
    dict(row='R7', backed_by='G2b.5 (b)', systems='ZF-loop', n_cells=(1024,),
         covariance=('decorrelated(20, 10)', 'decorrelated(20, 40)'),
         terms=('abs', 'void0'), omega_rad_s=(0.1, 30.0),
         fission_void_systems=None, gated_omega_rad_s=None, failed_points=()),
    dict(row='R8', backed_by='G2b.3', systems='C8', n_cells=(512, 1024, 2048),
         covariance=('local_white',), terms=('abs', 'void0', 'void'),
         omega_rad_s=(0.1, 30.0), fission_void_systems='ZF4', gated_omega_rad_s=None,
         failed_points=()),
    dict(row='R9', backed_by='C1.4', systems='C8', n_cells=(1024,),
         covariance=('rank1(u)',), terms=('fissile0.6',), omega_rad_s=(0.1, 0.8),
         fission_void_systems=None, gated_omega_rad_s=None, failed_points=()),
)

EXACT_ROUTE_RULE = (
    'exact_route_checked[f] is True iff the call matches one row of '
    'EXACT_ROUTE_DOMAINS: the system is the C8 configuration of the row\'s set '
    '(flowing; equal cell widths, L = 100 cm within 1e-12 relative; D, v, '
    'nu_sigma_f, u (and for 2-G scatter and chi_prompt) and the precursors\' beta, '
    'lambda and chi equal to msr_1g_flowing or msr_2g_flowing; faces both reflecting '
    'or both zero_flux; loop 8 s with return fraction 1 or open inlet; every '
    'sigma_a within 1e-5 relative of that configuration\'s default-scan critical '
    'value) on n cells of the row; every detector in D_1D (windows [z - 1, z + 1] '
    'cm, z in {15, 30, 45, 60, 75, 90}, or face currents; group weights a positive '
    'multiple of (1), (1, 1) or (1, 0)); the covariance class (rank1(u_p), '
    'decorrelated(l, u_p) on the full window, u_p in {u, 10, 40} cm/s and l in {5, '
    '20, 100} cm within 1e-12 relative, or local_white with sigma^2 a nonnegative '
    'nonzero combination of the five 20-cm zone indicators within 1e-12 x max '
    'sigma^2) and the term class (abs, void0 or void: c times the absolute '
    'amplitudes of void_terms(c_f=0, c_r=0), void_terms(c_r=0) or void_terms(), '
    'within 1e-12 relative) are the row\'s; and lo (1 - 1e-12) <= omega <= hi (1 + '
    '1e-12). Two limits: (1) R8 claims the '
    'fission-void term classes (void0, void) only on the zero-flux slabs '
    '(fission_void_systems); (2) in R3-R5, for a '
    'configuration with failed points (failed_points), a checked frequency of '
    'gated_omega_rad_s is claimed only when it passed and an omega between '
    'two consecutive checked frequencies only when both passed (a point within 1e-12 '
    'relative of a checked frequency is that frequency). Any detector noise S_e is added '
    'as given and is not part of the '
    'check. propagating_unverified is a separate flag and unchanged. '
    'R9 adds the term class fissile0.6, '
    'a nonzero real multiple, within 1e-12 relative, of the absolute amplitudes of a '
    'relative absorption of weight 0.6 on every group with sigma_a > 0 plus a relative '
    'fission of weight 1 on every group with nu_sigma_f > 0 (a change of the '
    'fissile concentration), at rank1(u) on the C8 configurations at '
    '1024 cells, 0.1 to 0.8 rad/s (the closed interval over the three checked frequencies, as '
    'R1).')

EXACT_ROUTE_BASIS = {
    'narrowing': ('two limits of the rows: (1) R8 claims the fission-void term classes on the '
                  'zero-flux slabs only; on the reflecting slabs its check does not hold at every '
                  'point (e_pair <= 2e-2 at 512 cells, e_pair(2048) < e_pair(512)). (2) R3-R5 '
                  'claim neither their failed points, where e_d(1024) < e_d(256) does not hold '
                  'for every detector although e_d(1024) <= 2e-2 does, nor the intervals between '
                  'checked frequencies that touch them. Frequencies below, in rad/s: Omega_P = '
                  '{0.1, 0.3, 0.8, 3, 30}; Omega_P+ = Omega_P and {1, 10}; Omega_Q = Omega_P '
                  'and 10^(-1 + k/4), k = 0..9'),
    'R1': ('G2.7 (a1) on Omega_P and G2b.6 on Omega_Q: rank 1, the FV rank1_factor '
           'against flowing.propagating_reference_cell_averages at k = omega/u through '
           'the FV rows, e_d = |y_FV,d - y_ex,d|/|y_ex,d| <= 2e-2 per (configuration, '
           'detector, omega)'),
    'R2': 'G2.7 (a2) on Omega_P and G2b.6 on Omega_Q: as R1, absorption, e_d <= 2e-2',
    'R3': ('G2b.5 (a): rank 1 at u_p = 40 cm/s on Omega_Q, e_d(1024) <= 2e-2 and '
           'e_d(1024) < e_d(256) per (configuration, detector, omega)'),
    'R4': 'G2b.5 (a): as R3 at u_p = 10 cm/s, omega <= 10 rad/s',
    'R5': 'G2b.5 (a): as R3, the fission void (void0) on the zero-flux slabs',
    'R6': ('G2b.4: l in {5, 20, 100} cm, u_p = u, Omega_P: field_csd against an exact '
           'quadrature in k\' over the reference responses (resolved: m and m + 4 nodes '
           'per panel within 1e-3), e_pair <= 2e-2 per (configuration, l, term, omega)'),
    'R7': 'G2b.5 (b): as R6 at l = 20 cm, u_p in {10, 40} cm/s, the loop slabs',
    'R8': ('G2b.3: field_csd against exact_local_white_csd on Omega_P+, sigma^2 = 1 and '
           'the five zone indicators, e_pair <= 2e-2 at 512, 1024 and 2048 cells and '
           'e_pair(2048) < e_pair(512) per (configuration, terms, sigma^2, omega)'),
    'R9': ('C1.4: rank 1 at u_p = u on {0.1, 0.3, 0.8} rad/s, e = '
           '||m_FV - y_ex||/||y_ex|| (the FV rank1_factor against '
           'exact_propagating_csd responses) <= 2e-2 and e(1024) < e(256) per '
           '(configuration, detector, omega) on the eight C8 configurations; '
           'e(1024) at most 0.008215497428378583'),
    'metrics': ('e_pair(S, R) = max_ij |S_ij - R_ij|/sqrt(R_ii R_jj) over the D x D '
                'matrix at one omega (unchanged by a detector\'s scaling, normalization, '
                'electronics or weights, or by dropping a detector)'),
}

EXACT_ROUTE_NOT_CHECKED = (
    'partial windows (their cell averages only, G2.3)',
    'l other than 5, 20 and 100 cm, and u_p other than u, 10 and 40 cm/s',
    'finite l on the reflecting slabs, and with u_p != u on open inlets',
    'local white with a fission-void term set (void0, void) on the reflecting slabs, '
    'at every mesh and inlet',
    'rank 1 at u_p = 40 and 10 cm/s at the failed (configuration, omega) points of '
    'R3-R5 and on the intervals between checked frequencies that touch them',
    'the fission void at rank 1 above 0.8 rad/s at u_p = u, at every omega at '
    'u_p = 10 cm/s, and on the reflecting slabs at u_p != u',
    'rank 1 at u_p = 10 cm/s above 10 rad/s',
    'propagating covariances on meshes other than 1024 uniform cells of 100 cm '
    '(512 cells included)',
    'local white other than 512, 1024 and 2048 cells, or with sigma^2 outside the '
    'zone cone',
    'media other than the two shipped ones (every modal or directly built system)',
    'the removal term in propagating covariances',
    'source terms and other term sets',
    'explicit covariances',
    'stagnant systems',
    'detectors outside D_1D (uniform, point, other windows)',
)


def _rel_equal(a: float, b: float, rtol: float) -> bool:
    return bool(abs(a-b) <= rtol*abs(b))


def _c8_system_class(system) -> tuple:
    """(C8 id or None, the first failed test or None)."""
    if not isinstance(system, noise_sim.NoiseSystem) or system.kind != 'flowing':
        return None, 'not a flowing noise_sim.NoiseSystem'
    widths = np.asarray(system.mesh.cell_widths, dtype=float)
    if not np.all(widths == widths[0]):
        return None, 'cell widths are not all equal'
    length = float(system.mesh.length)
    if not _rel_equal(length, C8_LENGTH_CM, 1e-12):
        return None, f'length {length!r} cm is not 100 cm'
    p = flowing._group_arrays(system.medium)
    G = p['G']
    name = {1: 'msr_1g_flowing', 2: 'msr_2g_flowing'}.get(G)
    if name is None:
        return None, f'{G} groups (the shipped media have 1 and 2)'
    ref = flowing._group_arrays(C8_MEDIA[name]['medium'])
    for key in ('D', 'v', 'nu_sigma_f', 'u') + (('scatter', 'chi_prompt') if G == 2 else ()):
        if not np.array_equal(np.asarray(p[key]), np.asarray(ref[key])):
            return None, f'medium {key} differs from {name}'
    pre, rpre = list(system.precursors), C8_MEDIA[name]['precursors']
    if len(pre) != len(rpre):
        return None, f'{len(pre)} precursor families ({name} has {len(rpre)})'
    betas, chis = flowing._precursor_arrays(pre, G)
    rbetas, rchis = flowing._precursor_arrays(rpre, G)
    if not np.array_equal(betas, rbetas):
        return None, f'precursor beta differs from {name}'
    if not np.array_equal(chis, rchis):
        return None, f'precursor chi differs from {name}'
    if [float(q['lambda']) for q in pre] != [float(q['lambda']) for q in rpre]:
        return None, f'precursor lambda differs from {name}'
    faces = tuple(system.faces)
    if faces not in (('reflecting', 'reflecting'), ('zero_flux', 'zero_flux')):
        return None, f'faces {faces} (both reflecting or both zero_flux)'
    if system.loop_time_s is None:
        inlet = 'open'
    elif float(system.loop_time_s) == C8_LOOP_TIME_S \
            and float(system.return_fraction) == C8_RETURN_FRACTION:
        inlet = 'loop'
    else:
        return None, (f'loop_time_s {system.loop_time_s!r} with return_fraction '
                      f'{system.return_fraction!r} (8 s with 1.0, or an open inlet)')
    cid = f'{name[4:6]}-{faces[0]}-{inlet}'
    crit = np.array(C8_CRITICAL_SIGMA_A[cid])
    sa = np.asarray(p['sigma_a'], dtype=float)
    if not np.all(np.abs(sa-crit) <= C8_SIGMA_A_RTOL*np.abs(crit)):
        return None, (f'sigma_a {sa.tolist()} is not within 1e-5 relative of the critical '
                      f'value of {cid} {crit.tolist()}')
    return cid, None


def _d1d_class(system, detectors) -> tuple:
    """(every detector in D_1D, the first detector outside with the
    reason, or None)."""
    G = system.G
    refs = D1D_GROUP_WEIGHTS.get(G)
    if refs is None:
        return False, f'{G} groups (D_1D weights are defined for 1 and 2)'
    h = D1D_HALF_WIDTH_CM
    for d in detectors:
        if isinstance(d, FaceCurrent):
            pass
        elif isinstance(d, noise_sim.Detector) and d.kind == 'window':
            if not any(d.x_lo_cm == z-h and d.x_hi_cm == z+h for z in D1D_WINDOW_CENTERS_CM):
                return False, (f'detector {d.name!r}: window [{d.x_lo_cm!r}, {d.x_hi_cm!r}] '
                               'cm is not a D_1D window')
        else:
            return False, f'detector {d.name!r}: kind {d.kind!r} is not in D_1D'
        w = np.asarray(d.group_weights(G), dtype=float)
        if not (w[0] > 0 and any(np.array_equal(w, w[0]*np.array(r)) for r in refs)):
            return False, (f'detector {d.name!r}: group weights {w.tolist()} are not a '
                           f'positive multiple of {[list(r) for r in refs]}')
    return True, None


def _speed_class(system, u_p: float) -> str | None:
    if system.u > 0 and _rel_equal(u_p, system.u, EXACT_ROUTE_RTOL):
        return 'u'
    for v in CARRIER_SPEEDS_CM_S:
        if _rel_equal(u_p, v, EXACT_ROUTE_RTOL):
            return f'{v:g}'
    return None


def _zone_cone(system, sigma2) -> tuple:
    """(sigma^2 a nonnegative nonzero combination of the cell means of the
    five zone indicators within 1e-12 x max sigma^2 per cell, the reason
    when not)."""
    s = np.asarray(sigma2, dtype=float)
    top = float(s.max())
    if not top > 0:
        return False, 'sigma^2 is zero'
    m = system.mesh
    Z = np.stack([noise_sim._overlap(m, a, b)/m.cell_widths
                  for a, b in zip(ZONE_EDGES_CM[:-1], ZONE_EDGES_CM[1:])], axis=1)
    c, _ = nnls(Z, s/top)                   # scaled: nnls's tolerances are absolute
    if not np.any(c > 0):
        return False, 'sigma^2 has no positive zone coefficient'
    if not float(np.abs(Z@c-s/top).max()) <= EXACT_ROUTE_RTOL:
        return False, ('sigma^2 is not a nonnegative combination of the zone indicators '
                       '1[20 j, 20 (j + 1)] cm (cell means)')
    return True, None


def _covariance_class(system, covariance) -> tuple:
    """(class label or None, reason or None)."""
    if isinstance(covariance, PropagatingCovariance):
        if not covariance.full_window:
            return None, f'propagating on the partial window {list(covariance.window)}'
        up = _speed_class(system, covariance.u_p)
        if up is None:
            return None, f'u_p = {covariance.u_p!r} cm/s is not u, 10 or 40 cm/s'
        if covariance.rank_one:
            return f'rank1({up})', None
        ell = next((v for v in DECORRELATION_LENGTHS_CM
                    if _rel_equal(covariance.ell, v, EXACT_ROUTE_RTOL)), None)
        if ell is None:
            return None, f'ell = {covariance.ell!r} cm is not 5, 20 or 100 cm'
        return f'decorrelated({ell:g}, {up})', None
    if isinstance(covariance, LocalWhiteCovariance):
        ok, why = _zone_cone(system, covariance.sigma2)
        return ('local_white', None) if ok else (None, why)
    return None, f'{getattr(covariance, "kind", type(covariance).__name__)} covariance'


def _amplitude_vector(system, terms) -> np.ndarray | None:
    """[absorption (G), fission (G), removal (G x G)] absolute amplitudes,
    None when a term is a source."""
    G = system.G
    a = np.zeros(2*G+G*G)
    for t in terms:
        if isinstance(t, RemovalTerm):
            a[2*G+t.to_group*G+t.from_group] += t.delta(system)
            continue
        if t.kind not in EXACT_TERM_KINDS:
            return None
        key = 'sigma_a' if t.kind == 'absorption' else 'nu_sigma_f'
        w = noise_sim._weights(t.groups, G, f'{t.kind} term')
        scale = system.group_values(key) if t.unit == noise_sim.RELATIVE else np.ones(G)
        off = 0 if t.kind == 'absorption' else G
        a[off:off+G] += t.coefficient*w*scale
    return a


def _fissile_reference(system) -> np.ndarray:
    """The absolute amplitudes of term class fissile0.6 (row R9 of EXACT_ROUTE_DOMAINS):
    relative absorption of weight FISSILE_ROUTE_SHARE
    on every group with sigma_a > 0, relative fission of weight 1 on every
    group with nu_sigma_f > 0, no removal."""
    G = system.G
    sa = np.asarray(system.group_values('sigma_a'), dtype=float)
    nsf = np.asarray(system.group_values('nu_sigma_f'), dtype=float)
    a = np.zeros(2*G+G*G)
    a[:G] = np.where(sa > 0, FISSILE_ROUTE_SHARE, 0.0)*sa
    a[G:2*G] = np.where(nsf > 0, 1.0, 0.0)*nsf
    return a


def _term_class(system, terms) -> tuple:
    a = _amplitude_vector(system, terms)
    if a is None:
        return None, 'a source term'
    refs = [lambda kw=kw: _amplitude_vector(system, void_terms(system, **kw))
            for kw in (dict(c_f=0.0, c_r=0.0), dict(c_r=0.0), {})]
    refs.append(lambda: _fissile_reference(system))
    for name, build in zip(TERM_CLASSES, refs):      # lazily, in order, as before R9
        ref = build()
        c = float(a@ref)/float(ref@ref)
        if c != 0 and np.isfinite(c) and \
                float(np.abs(a-c*ref).max()) <= EXACT_ROUTE_RTOL*float(np.abs(c*ref).max()):
            return name, None
    return None, 'not a multiple of abs, void0, void or fissile0.6'


def _gated_claims(grid, failed, om: np.ndarray) -> np.ndarray:
    """(F,) bool: an omega within 1e-12 relative of a frequency of the grid is
    claimed iff that frequency did not fail; an omega between two consecutive
    grid frequencies iff neither failed (outside the grid: not claimed)."""
    g = np.asarray(grid, dtype=float)
    bad = np.array([any(abs(v-w) <= EXACT_ROUTE_RTOL*w for w in failed) for v in g])
    out = np.zeros(om.size, dtype=bool)
    for j, w in enumerate(om):
        near = np.flatnonzero(np.abs(g-w) <= EXACT_ROUTE_RTOL*g)
        if near.size:
            out[j] = not bad[near[0]]
            continue
        i = int(np.searchsorted(g, w))
        out[j] = 0 < i < g.size and not bad[i-1] and not bad[i]
    return out


def _classify(fn, *args) -> tuple:
    try:
        return fn(*args)
    except Exception as exc:                # the record never raises
        return None, f'not classified ({type(exc).__name__}: {exc})'


def exact_route_record(system, detectors, terms, covariance, omega) -> tuple:
    """(checked (F,) bool, record): whether each omega of a field_csd call
    lies in a domain that an exact-route check covers
    (rule EXACT_ROUTE_RULE, rows EXACT_ROUTE_DOMAINS). Never raises
    on an input field_csd accepts: a failed or impossible test is "no class"
    (False). The record holds rule, domains, system_class (a C8 id or None)
    with system_class_failed (the first failed test), n_cells,
    detectors_in_class with detector_outside, covariance_class with
    covariance_class_failed, term_class with term_class_failed, row (the
    row whose classes match, before omega), domain (F,) (the row id per
    omega or None), basis (the checks and their metrics) and not_checked."""
    noise_sim.refuse_cell_system(system, 'noise_field.exact_route_record')
    _, om = spectra.frequency_axes(np.atleast_1d(np.asarray(omega)))
    cid, cid_why = _classify(_c8_system_class, system)
    in_d1d, det_why = _classify(_d1d_class, system, tuple(detectors))
    cov, cov_why = _classify(_covariance_class, system, covariance)
    term, term_why = _classify(_term_class, system, tuple(terms))
    n = getattr(getattr(system, 'mesh', None), 'n_cells', None)
    row = None
    if cid is not None and in_d1d and cov is not None and term is not None:
        row = next((r for r in EXACT_ROUTE_DOMAINS
                    if cid in SYSTEM_SETS[r['systems']] and n in r['n_cells']
                    and cov in r['covariance'] and term in r['terms']
                    and (term not in FISSION_VOID_CLASSES or r['fission_void_systems'] is None
                         or cid in SYSTEM_SETS[r['fission_void_systems']])), None)
    if row is None:
        checked = np.zeros(om.size, dtype=bool)
    else:
        lo, hi = row['omega_rad_s']
        checked = (om >= lo*(1.0-EXACT_ROUTE_RTOL)) & (om <= hi*(1.0+EXACT_ROUTE_RTOL))
        failed = [w for c, w in row['failed_points'] if c == cid]
        if failed:
            checked &= _gated_claims(row['gated_omega_rad_s'], failed, om)
    record = dict(rule=EXACT_ROUTE_RULE,
                  domains=[dict(r) for r in EXACT_ROUTE_DOMAINS],
                  system_class=cid, system_class_failed=cid_why, n_cells=n,
                  detectors_in_class=bool(in_d1d), detector_outside=det_why,
                  covariance_class=cov, covariance_class_failed=cov_why,
                  term_class=term, term_class_failed=term_why,
                  row=(None if row is None else row['row']),
                  domain=[row['row'] if c else None for c in checked],
                  basis=dict(EXACT_ROUTE_BASIS), not_checked=list(EXACT_ROUTE_NOT_CHECKED))
    return checked, record
