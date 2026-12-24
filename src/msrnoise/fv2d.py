"""Two-dimensional finite-volume flowing-fuel systems with a non-uniform
salt speed (card TASK-20261012-03 P7a, design 7D of the P7 addendum).

Geometry ``xz`` (``Grid2D``, ``grid_xz``). A rectangle [0, W] x [0, H]:
x transverse with edges x_0 = 0 < ... < x_nx = W (uniform by default, any
monotone edges accepted), z axial with one ``Mesh1D`` shared by every
column. Each column i carries its own salt speed u_i > 0 along +z (the
velocity profile; a scalar is a uniform profile). The medium is uniform
(one ``flowing`` medium dict: D, v, sigma_a, nu_sigma_f, chi_prompt,
scatter; its ``u`` is NOT used, the profile is) with the precursor families
of ``flowing``. Faces: x = 0 and x = W ``zero_flux`` (default) or
``reflecting``; z = 0 and z = H ``zero_flux`` (default) or ``reflecting``.

Assembly. Each column's block is ``flowing.coupled_block_arrays`` with that
column's u_i, bit for bit (state order phi_1..phi_G, C_1..C_C, each over
the n_z axial cells). The unknown of field f (f < G: group f; f >= G:
family f - G) in column i and axial cell k sits at index
``i (G + C) n_z + f n_z + k``. The transverse coupling acts on the flux
rows only, per unit volume V_i (x-z: V_i = dx_i per unit length in y and z):
between cells i and i + 1 the conductance D_f A_f/(c_(i+1) - c_i)
(harmonic-mean D_f; x-z: A_f = 1), divided by V_i on row i and by V_(i+1)
on row i + 1, except where both the widths and D differ (exact float !=;
card TASK-20261201-01 R4b2-1): there the conductance is K A_f with
K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i), the two half-cell
resistances in series (in r-z the planar two-half-cell form), K A_f/V_i
and K A_f/V_(i+1); V L stays symmetric (upper_i V_i = lower_i V_(i+1) =
the conductance). With equal widths, or equal D, at every face the
operator is the harmonic-mean one bit for bit; widths equal only
physically (edges from ``linspace``, last bits differ) take K at a D
jump, where the two forms differ at the 1e-16 level. A zero-flux face x_b
adds the half-cell term 2 D_b A_b/(dx_b V_b) (x-z: 2 D/dx^2) to its
cell's diagonal; a reflecting face adds nothing. In x-z this is exactly
``flowing.leakage`` on the transverse mesh (bit for bit; ``K*1.0/dx`` is
``K/dx``), whose axial faces follow the same rule. The face areas, volumes
and the order term are explicit so that an r-z geometry can be added
without changing the x-z arithmetic.

Inlets (``inlet``). ``'open'`` (no return); ``'channel'`` (each column
returns to itself: loop time tau_i, a scalar or one per column, return
fraction r; ``coupled_block_arrays`` with that loop); ``'mixed'`` (one tau
and r: the inlet of every column is h_c times the flow-weighted outlet
average sum_j w_j C_(j,c,out), w_j = u_j A_j/sum_k u_k A_k, A_j = dx_j in
x-z, h_c = r exp(-(lambda_c + i omega) tau); each column is assembled with
the open inlet and the rank-1 coupling -(u_i/dz_0) h_c w_j is added on its
inlet rows, the same entry ``transport.precursor_operator`` writes for a
channel loop, so one column with the mixed loop is the channel loop).

Criticality (7D.4). nu_sigma_f of every group is scaled by one factor s
(sigma_a held, the modal rule). With A0 the steady block without fission
(``coupled_block_arrays`` with nu_sigma_f = 0, plus the transverse and
inlet couplings) and F >= 0 the fission block (prompt births
chi_prompt,g (1 - beta_h) nu_sigma_f,h on the flux rows, beta_ig
nu_sigma_f,g on the precursor rows; physical nu_sigma_f), the steady block
at scale f is A(f) = A0 - f F. s = 1/k1, k1 the dominant eigenvalue of
A0^-1 F (A0 a nonsingular M-matrix, so k1 is the Perron root), computed by
``scipy.sparse.linalg.eigs`` on x -> A0^-1 F x (k = 4, which 'LM', tol
1e-14, maxiter 5000, v0 the all-ones vector: deterministic; A0 factored once
by ``splu`` with COLAMD). Refused (ValueError) unless |Im k1| <= 1e-12 k1
and every flux cell of the normalized eigenvector is > 0 (the precursors
are reported, not sign-tested). ``nu_scale`` supplies s instead (no
eigen-solve, no phi0). An fv2d system is critical at its own eigenvalue,
unlike ``noise_sim``'s flowing systems (exact critical sigma_a with an FV
block) and ``modal`` (exact critical scale of the axial problem).

Static state (7D.5). phi0 (G, n_x, n_z) is the Perron vector normalized to
unit total production sum_g sum_cells s nu_sigma_f,g phi_g dx dz = 1 (per
unit length in y), the precursors c0 (C, n_x, n_z) from the same vector.

Static readings (``static_readings``) take ``modal``'s detectors:
``InCoreDetector`` (transverse point: the column holding x; window: the
overlap-weighted mean over the columns; uniform: the width average; times
the axial ``noise_sim`` functional) and ``PatchDetector`` (the outward
current 2 D_g phi_b/dx_b of the face column on x = 0 or x = W, zero-flux
face only, integrated over the patch by cell overlap, per unit length in
y).

Noise (card P7b, design 7D.6). A(omega) is the 2-D block at omega
(``System2D.block``: per-column ``coupled_block_arrays`` at s nu_sigma_f,
complex), factored once per omega by ``splu`` (COLAMD). Detectors are
``modal``'s InCoreDetector and PatchDetector as real rows r_d over the
state (``detector_rows``: the static_readings functionals); y0_d = r_d^T x0.
Sources are ``modal.Source`` (a transverse shape times noise_sim.Term /
noise_field.RemovalTerm axial terms, or a point in z: the axial box 1/dz of
rule K1); the forcing in column i is f_i times the term's 1-D forcing on the
column (``forcing``: f_i the exact overlap fraction of a window, 1 for the
uniform shape, the transverse box 1/dx_b for a point; the column's phi0 and
salt speed; a relative absorption refers to the physical sigma_a, a
relative fission to s nu_sigma_f). ``kernel`` returns K[omega, detector,
source] in noise_sim.kernel's layout: method 'adjoint' (default; the
importance y_d = A^{-T} r_d by ``splu(A).solve(r, trans='T')``, the
transpose, not A^H; K = E_d N_d y_d^T b_s) or 'forward' (K = E_d N_d
r_d^T A^{-1} b_s); normalization 'absolute' or 'own' (1/y0_d) and the
detectors' electronics E_d(omega). An advected source is flagged above the
N5 bound of the slowest column. ``element_kernels`` (T, D, n_x, n_z): the
response to term t forcing in cell (i, k) alone; ``void_terms`` the void
element of the 2-D medium. ``field_csd``: S_y = K_T Sigma_P K_T^H + S_e for a
field P (cell averages over whole cells) on the cells of a transverse set
(``field_cells``: window or uniform, every axial cell; ordered column by
column), with ``local_white`` (Sigma_P = diag(sigma^2 f_i/V_ik)),
``propagating`` (each column of the set carries the inlet pattern at its
carrier speed u_p,i, default the column's u_i, the columns coherent; ell =
inf rank 1 w_(i,k) = f_i w1_k(u_p,i), S_y = S_in m m^H, m = K_T w; finite ell
with one carrier speed over the set) or ``noise_field.explicit_covariance``
over the set's cells; other products made Hermitian, never clipped.
Manufactured-solution hooks (``solve``): source_n (G, n_x, n_z),
source_c (C, n_x, n_z) (conservative, not divided by u), source_inlet (C,
n_x) added as (u_i/dz_0) q_in on the inlet row (flowing's convention).
``inlet_gain`` (a test keyword of G7b.3/G7c.7) replaces the gain h_c of a
'mixed' inlet in the noise block. Noise systems are critical at their own
eigenvalue (OQ-50).

Geometry ``rz`` (card P7c, design 7D.7; ``grid_rz``). The cylinder r <= R,
0 <= z <= H with u = u(r) (one speed per radial column; ``ring_profile``
for piecewise-constant rings) separates exactly in azimuthal orders m
(cos m theta, sin m theta): each order is one (r, z) block shared by cos
and sin. Radial cells [r_i, r_(i+1)], centres the midpoints c_i, volumes
per radian V_i = dr_i c_i, face areas r_f (the axis 0, nothing added
there), the wall r = R zero flux (half-cell current 2 D phi_b/dr_b) or
reflecting; order m adds D_g m^2/c_i^2 on the flux diagonal
(``transverse_operator(order=m)``, ``System2D.block(order=m)``). A 'mixed'
inlet couples order 0 only (the azimuthal mean of cos m theta vanishes for
m >= 1, so those orders are the open inlet, exactly); 'channel' is per
radial column at every order. The static state is order 0, at unit total
production sum 2 pi V_i dz_k s nu_sigma_f phi0. ``rz_kernel`` takes
modal.DiskSource (point or channel section; projected per order onto the
annular cells, ``rz_source_weights``) and modal.DiskInCoreDetector (point,
the radial cell holding r_d), DiskPatchDetector and DiskStandoffDetector
(the wall column's current; standoff rows R C_m,k of
``modal.standoff_moments``) and sums K = sum_(m=0)^(m_max) K_m with
partial-sum checkpoints; ``rz_propagating_kernel`` gives the rank-1
factors K_T w of fields carried along z on disk shapes (P8's tracers;
flagged ``propagating_unverified`` above ``advected_omega_res`` when the
term set holds a fission term);
``rz_static_readings`` the static readings.

Public r-z building blocks (card P8 addendum 2, 2H; wrappers over the
private helpers, which are unchanged): ``rz_detector_rows`` (the order-m
detector rows, their azimuth factors, y0 and the 'own' flags),
``rz_shape_forcing`` (the order-m cos and sin forcings of a term set on a
disk shape, with an optional factor per axial cell), ``rz_element_kernels``
(E[f, d, s, k], the response to the term set on shape s forced in axial
cell k alone, summed over the orders by the adjoint route; E @ w is
``rz_propagating_kernel``'s m), ``block_velocity_derivative`` (the exact
sum of dA/du_i over a set of columns, both geometries) and ``column_view``
(the 1-D view of one column, e.g. for ``inverse.flow.void_speed_model``).
A ``DiskInCoreDetector`` on the axis (r_d = 0) has the azimuth factor 1 at
m = 0 and 0 for m >= 1.

Per-cell media (card TASK-20261201-01 R4b1; opt-in). ``system_2d`` takes
exactly one of ``medium`` (the uniform dict, every path above unchanged
bit for bit) and ``cells``, a dict of per-cell arrays: D, v, sigma_a,
nu_sigma_f (G, n_x, n_z), chi_prompt (G, n_x, n_z) (required for G >= 2,
each cell a spectrum; optional, exactly 1, for one group) and scatter
(G, G, n_x, n_z) scatter[to, from, column, axial cell] (optional, zero);
no other key (the salt speed is the profile, one per column). Column i is
``coupled_block_arrays`` on its own (G, n_z) arrays and (G, G, n_z)
scatter; the transverse coupling of group g in axial row k is
``transverse_operator`` with that row's D_g over the columns (the same
face rule: harmonic mean, or K where both the column widths and D differ,
card TASK-20261201-01 R4b2-1; the zero-flux face takes the face column's
D);
the order term is D_g,i,k m^2/c_i^2; the fission block has one local
block per cell; the criticality scale s multiplies nu_sigma_f in every
cell; the static production is sum_g sum_cells s nu_sigma_f,g,i,k phi0 V.
Wall and patch currents read the face column's D_g,b,k. A relative term
scales each cell by its own sigma_a, s nu_sigma_f or scatter[g, h] and is
refused only when that coefficient is 0 in every cell of the system (a
column where it is 0 gets no forcing). ``column_view`` of a per-cell
system is a ``noise_sim.CellSystem`` (open inlet, the column's arrays at
s nu_sigma_f; refused for a column without fission), ``group_values``
raises and ``cell_values`` returns the arrays. Refused on a per-cell system
(ValueError naming the card): ``void_terms``, ``field_csd``,
``local_white``, ``propagating`` (and their classes) and
``rz_propagating_kernel``. ``block_velocity_derivative`` reads no medium
value and takes both. A ``noise_sim.CellSystem`` passed as ``medium`` is
refused naming the card.

Anisotropic D (card TASK-20261201-01 R4b2-0; opt-in, per-cell media only).
``cells`` may hold ``D_z`` (G, n_x, n_z), the axial diffusion coefficient
(finite and positive, D's checks; ``None`` is absent). With ``D_z`` given,
``D`` is the transverse coefficient (x; or r and the azimuth, the
horizontal plane taken as isotropic, D_theta = D_r) and ``D_z`` the axial
one: column i's axial block ``coupled_block_arrays`` takes D_z[:, i, :]
(``flowing.leakage``'s face rule, harmonic mean or K where both the axial
widths and D_z differ, and its zero-flux half-cell term), and so do
the column views and ``column_view`` (a ``noise_sim.CellSystem`` whose D is
D_z[:, i, :]); the transverse coupling, the order term D_g,i,k m^2/c_i^2
and the wall and patch currents 2 D_g,b,k phi/dx_b keep ``D``. Without
``D_z`` every array is the isotropic per-cell path's, bit for bit.
``System2D.anisotropic`` is True when ``D_z`` was given;
``cell_values('D_z')`` returns it (ValueError on an isotropic system); the
summary record lists ``D_z`` only when given. The summary record gains the
key ``axial`` (``AXIAL_K_CLAUSE``) only when some axial face of a per-cell
system takes K (axial widths and the axial D, D_z or else D, both differ;
REV-5daa296-02); otherwise the record is unchanged. A uniform ``medium`` dict
holding a ``D_z`` key is refused naming ``cells=`` (a uniform anisotropic
medium is passed as broadcast ``cells``).

Stagnant columns and ring media (card TASK-20261202-07 F2; opt-in, per-cell
media only). With ``cells=``, a profile entry exactly 0.0 marks a stagnant
column (a solid reflector, or salt that does not circulate through the
core); with ``medium=`` a zero speed stays refused, and negative or
non-finite speeds are refused in both. If every column is stagnant the
inlet must be 'open'. A stagnant column's block has the neutron rows of a
flowing column (``flowing._neutron_block`` on its arrays, the delayed
emission -chi_cg lambda_c C_c) and the precursor rows (lambda_c + i omega)
C_c - sum_h beta_ch s nu_sigma_f,h phi_h (``uzero.coupled_block``'s rows):
no advection, no inlet, no loop (a 'channel' loop time given for it is
ignored and recorded in ``describe()``'s ``profile_note``). The 'mixed'
weights u_j A_j/sum_k u_k A_k are 0 there, and its rows get no inlet
coupling. ``System2D.stagnant_columns`` lists them; ``describe()`` gains
the key ``stagnant_columns`` only when it is nonempty. ``advected_omega_res``
is the minimum over the flowing columns (None per stagnant column in
``per_column_rad_s``; ``u_min_cm_s`` the slowest flowing speed). Refused on
a stagnant column (ValueError naming the card): ``column_view``,
``block_velocity_derivative`` with the column in its set, a term with the
advected axial shape forcing it, and a nonzero ``solve(source_inlet=...)``
entry. ``ring_profile`` takes a speed exactly 0.0 for a ring, and
``ring_cells`` builds the ``cells`` dict of ring media (one medium dict per
ring, broadcast along z).

Plenum inlet and column fields (card TASK-20261202-07 C2a; opt-in). Inlet
``'plenum'`` (keyword-only ``plenum=dict(f_b=, tau_b=, tau_m=)``, required
for that inlet and refused for the others; f_b in [0, 1], tau_b >= 0 and
tau_m >= 0 s, tau_m = 0 the plug limit; one ``loop_time_s`` tau and the
return fraction r). Per family c at omega, with a_c = lambda_c + i omega,
the inlet of flowing column i is

    C_in,i = r exp(-a_c tau) [f_b exp(-a_c tau_b) C_out,i
                              + (1 - f_b) T_c sum_j w_j C_out,j],

T_c = 1/(1 + a_c tau_m), w_j the 'mixed' weights (0 on stagnant columns):
a bypass of fraction f_b returns to its own column after tau_b, the rest
passes a well-mixed tank of residence time tau_m. Each flowing column is
assembled with the open inlet and -(u_i/dz_0) times the gain is written on
its inlet rows (the 'mixed' convention): the bypass part per column at every
azimuthal order, the mixed part on order 0 only (the three order-block
builders: ``_assemble``, ``_rz_core``, ``rz_element_kernels``). With f_b = 0
and tau_m = 0 the entries are the 'mixed' inlet's, operation for operation;
with f_b = 1 and tau_b = 0 they are the 'channel' loop's. The precursors
decay in the tank, so tau_m > 0 changes the static state (s, phi0). Refused
with 'plenum' (ValueError naming the card): ``inlet_gain`` and
``block_velocity_derivative``. ``describe()`` gains the key ``plenum`` only
for that inlet.

``rz_column_element_kernels`` (r-z): E[f, d, a, k], the response of
detector d to the term set forced in ring cell (columns[a], k) alone (the
full annulus, axisymmetric, so order 0 only; adjoint A_0^{-T} by the
transposed solve; the detector's order-0 azimuth factor, 'own'
normalization and electronics as ``rz_kernel``). ``column_field_csd`` (both
geometries): a field carried along z in each listed flowing column at that
column's salt speed over [0, H], with column amplitudes a(omega) = F(omega)
xi, xi white with unit one-sided per-Hz identity CSD; per column q of F the
factor m_q = K_T (F[:, q] (x) w1), w1_k(u_i) the exact rank-1 cell factor of
``noise_field.PropagatingCovariance`` at ell = inf, K_T the element kernel
on whole columns; S_y = sum_q m_q m_q^H + S_e. Both take per-cell systems;
a stagnant column in ``columns`` is refused.

Recirculating salt flow and precursor dispersion (card TASK-20261202-07 F3b1;
opt-in, r-z only). The salt velocity carries the precursors only. ``system_2d``
takes keyword-only ``recirculation``, a Stokes stream function per radian
psi_rec (cm^3/s) at the cell corners, (n_r + 1, n_z + 1), index [i, k] at (r_i,
z_k), exactly 0.0 on every boundary corner and on every corner of a stagnant
column, and ``precursor_diffusion``, a dispersion D_C (cm^2/s) of every family (a
scalar or one value per cell (n_r, n_z), >= 0, exactly 0.0 in stagnant
columns, so a nonzero scalar needs every column flowing). The flow is the
column profile plus u_r = -(1/r) dpsi_rec/dz, u_z = (1/r) dpsi_rec/dr. Face
flows per radian are differences of corner values: across r_(i+1) in axial
cell k Q_r = -(psi[i+1, k+1] - psi[i+1, k]) (outward), across z_k in column i
q_z = psi[i+1, k] - psi[i, k] (upward); the axial face speed is w = u_i +
q_z/V_i, so every cell's net outflow vanishes to roundoff and the inlet, the
outlet and the loop are the column profile's. The precursor rows of every
family gain Delta A = Delta A_adv + Delta A_disp at every azimuthal order:
Delta A_adv turns the first-order upwind rows of the columns into upwind rows
of the total face flows (each difference max(w, 0) - max(u_i, 0), min(w, 0) -
min(u_i, 0) formed before the division, so an unchanged face adds exactly
nothing); Delta A_disp is -div(D_C grad C) through interior faces with
``transverse_operator``'s face rule (harmonic mean, or the series form where
both widths and D_C differ), 0.0 where either cell's D_C is 0.0, and no
dispersive flux through the axis, wall, inlet or outlet face; order m adds
D_C m^2/c_i^2 on the precursor diagonal. The flux rows are unchanged. Every
order block carries Delta A (``System2D.block``, ``removal_block``,
``rz_kernel``, ``rz_element_kernels`` and ``fv3d``); with both options None the
blocks are the ones without them, bit for bit. ``face_flows`` and
``recirculation_block`` return the flows and Delta A;
``System2D.recirculation`` and ``System2D.precursor_diffusion`` the inputs.
Upwind advection alone has a cross-stream numerical diffusion of about
|u| h/2 on closed streamlines. Refused with either option (ValueError naming
the card), since they carry a pattern along a column at its salt speed:
``column_view``, ``block_velocity_derivative``, a term with the advected
axial shape, ``propagating``, ``PropagatingCovariance2D``, ``field_csd`` with
a propagating covariance, ``rz_propagating_kernel``, ``column_field_csd`` and
``composition.column_transfer``. ``advected_omega_res`` stays the column
profile's bound; it does not bound the recirculating field.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import flowing, modal, noise_field, noise_sim, spectra, transport
from .mesh import Mesh1D, slab_1d
from .operators import check_precursors

GEOMETRIES = ('xz', 'rz')
FACE_KINDS = ('zero_flux', 'reflecting')
INLETS = ('open', 'channel', 'mixed', 'plenum')

EIGS_K = 4
EIGS_TOL = 1e-14
EIGS_MAXITER = 5000
IMAG_RTOL = 1e-12          # |Im k1| <= IMAG_RTOL k1
PERMC_SPEC = 'COLAMD'

PHI0_NORMALIZATION = ('sum_g sum_cells (s nu_sigma_f,g) phi0_g dx dz = 1 per unit length '
                      'in y (unit total production of the critical system); not watts')

CELLS_CARD = 'card TASK-20261201-01 R4b1'
CELL_MEDIA_KEYS = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt', 'scatter', 'D_z')
ANISO_CARD = 'card TASK-20261201-01 R4b2-0'
FACE_K_CLAUSE = ('; where both the column widths and D differ (exact float !=) the face '
                 'conductance is K A_f, K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i) '
                 '(half-cell resistances in series; card TASK-20261201-01 R4b2-1)')
AXIAL_K_CLAUSE = ('column blocks flowing.coupled_block_arrays on the z mesh (flowing.leakage) '
                  'with the axial D (D_z when given, else D); where both the axial widths and '
                  'the axial D differ (exact float !=) the face conductance is K, K = 2 D_k '
                  'D_(k+1)/(dz_k D_(k+1) + dz_(k+1) D_k) (half-cell resistances in series; '
                  'card TASK-20261201-01 R4b2-1, REV-5daa296-02)')
CELL_MEDIA_REQUIRED = ('D', 'v', 'sigma_a', 'nu_sigma_f')
STAGNANT_CARD = 'card TASK-20261202-07 F2'
RING_MEDIA_KEYS = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt', 'scatter', 'u')
PLENUM_CARD = 'card TASK-20261202-07 C2a'
PLENUM_KEYS = ('f_b', 'tau_b', 'tau_m')
RECIRC_CARD = 'card TASK-20261202-07 F3b1'


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------

def _mesh_from_edges(edges, what: str) -> Mesh1D:
    e = np.asarray(edges, dtype=float)
    if spectra._holds_bool(edges):
        raise ValueError(f'{what} must hold real numbers, not bool values')
    if e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e)) or e[0] != 0.0 \
            or np.any(np.diff(e) <= 0):
        raise ValueError(f'{what} must be finite, increasing, start at 0 and hold at '
                         'least two edges')
    w = np.diff(e)
    return Mesh1D(0.5*(e[:-1]+e[1:]), w, float(e[-1]))


@dataclass(frozen=True, eq=False)
class Grid2D:
    """A 2-D grid: geometry 'xz' (the rectangle [0, W] x [0, H]; build with
    ``grid_xz``) or 'rz' (the cylinder r <= R, 0 <= z <= H by azimuthal
    orders; build with ``grid_rz``), the transverse mesh ``x_mesh`` (n_x
    columns; in r-z the radial mesh, cell centres the midpoints) and the
    axial mesh ``z_mesh`` (n_z cells, shared by every column)."""
    x_mesh: Mesh1D
    z_mesh: Mesh1D
    geometry: str = 'xz'

    def __post_init__(self):
        if self.geometry not in GEOMETRIES:
            raise ValueError(f'geometry must be one of {GEOMETRIES}, got {self.geometry!r}')
        if not isinstance(self.x_mesh, Mesh1D) or not isinstance(self.z_mesh, Mesh1D):
            raise ValueError('x_mesh and z_mesh must be Mesh1D')

    @property
    def nx(self) -> int:
        return self.x_mesh.n_cells

    @property
    def nz(self) -> int:
        return self.z_mesh.n_cells

    @property
    def width_cm(self) -> float:
        """W (x-z) or R (r-z)."""
        return float(self.x_mesh.length)

    @property
    def radius_cm(self) -> float:
        """R of an r-z grid."""
        if self.geometry != 'rz':
            raise ValueError('radius_cm: the grid is not r-z')
        return float(self.x_mesh.length)

    @property
    def height_cm(self) -> float:
        return float(self.z_mesh.length)

    @property
    def x_edges(self) -> np.ndarray:
        """(n_x + 1,) transverse edges (the left edges and W)."""
        left, _ = noise_sim._cell_edges(self.x_mesh)
        return np.append(left, self.width_cm)

    @property
    def z_edges(self) -> np.ndarray:
        left, _ = noise_sim._cell_edges(self.z_mesh)
        return np.append(left, self.height_cm)

    def transverse_volumes(self) -> np.ndarray:
        """(n_x,) V_i of the transverse metric (x-z: dx_i; r-z: the annulus
        per radian, (r_(i+1)^2 - r_i^2)/2 = dr_i c_i, c_i the midpoint)."""
        dx = np.array(self.x_mesh.cell_widths, dtype=float)
        if self.geometry == 'rz':
            return dx*np.asarray(self.x_mesh.cell_centers, dtype=float)
        return dx

    def transverse_face_areas(self) -> np.ndarray:
        """(n_x + 1,) A_f of the transverse faces (x-z: 1; r-z: r_f per
        radian, the axis 0, the interior faces c_i + dr_i/2, the wall R)."""
        if self.geometry == 'rz':
            m = self.x_mesh
            a = np.empty(self.nx+1)
            a[0] = 0.0
            a[1:-1] = np.asarray(m.cell_centers[:-1])+0.5*np.asarray(m.cell_widths[:-1])
            a[-1] = self.width_cm
            return a
        return np.ones(self.nx+1)

    def column_areas(self) -> np.ndarray:
        """(n_x,) A_j, the cross-section of column j that the salt crosses
        (x-z: dx_j per unit length in y; r-z: the annulus pi (r_(j+1)^2 -
        r_j^2) = 2 pi V_j); the mixed-inlet weights."""
        if self.geometry == 'rz':
            return 2.0*math.pi*self.transverse_volumes()
        return np.array(self.x_mesh.cell_widths, dtype=float)

    def volumes(self) -> np.ndarray:
        """(n_x, n_z) cell volumes (x-z: dx_i dz_k per unit length in y; r-z:
        the annular cells 2 pi V_i dz_k)."""
        if self.geometry == 'rz':
            return np.outer(2.0*math.pi*self.transverse_volumes(), self.z_mesh.cell_widths)
        return np.outer(self.x_mesh.cell_widths, self.z_mesh.cell_widths)

    def describe(self) -> dict:
        ux = bool(np.all(self.x_mesh.cell_widths == self.x_mesh.cell_widths[0]))
        uz = bool(np.all(self.z_mesh.cell_widths == self.z_mesh.cell_widths[0]))
        if self.geometry == 'rz':
            return dict(geometry='rz', radius_cm=self.width_cm, height_cm=self.height_cm,
                        n_r=self.nx, n_z=self.nz, r_mesh='uniform' if ux else 'graded',
                        z_mesh='uniform' if uz else 'graded',
                        r_edges_cm=None if ux else self.x_edges.tolist(),
                        unit=('cylinder r <= R by azimuthal orders: per radian V_i = dr_i c_i '
                              '(c_i the midpoint), face areas r_f (axis 0), volumes 2 pi V_i '
                              'dz_k, column cross-sections 2 pi V_i'))
        return dict(geometry=self.geometry, width_cm=self.width_cm,
                    height_cm=self.height_cm, n_x=self.nx, n_z=self.nz,
                    x_mesh='uniform' if ux else 'graded',
                    z_mesh='uniform' if uz else 'graded',
                    x_edges_cm=None if ux else self.x_edges.tolist(),
                    unit=('per unit length in y (x-z): volumes dx dz, transverse face '
                          'areas 1, column cross-sections dx'))


def grid_xz(width_cm: float, height_cm: float | None = None, nx: int | None = None,
            nz: int | None = None, *, x_edges=None, z_mesh: Mesh1D | None = None) -> Grid2D:
    """The x-z grid of [0, W] x [0, H]: transverse mesh uniform with nx
    cells (``slab_1d(W, nx)``) or from ``x_edges`` (0 = x_0 < ... < x_nx =
    W); axial mesh ``slab_1d(H, nz)`` or ``z_mesh``."""
    W = modal._positive(width_cm, 'width_cm')
    if x_edges is None:
        if nx is None:
            raise ValueError('give nx or x_edges')
        xm = slab_1d(W, nx)
    else:
        if nx is not None:
            raise ValueError('give nx or x_edges, not both')
        xm = _mesh_from_edges(x_edges, 'x_edges')
        if not np.isclose(xm.length, W, rtol=1e-12, atol=0.0):
            raise ValueError(f'x_edges end at {xm.length}, not at W = {W}')
    if z_mesh is None:
        if height_cm is None or nz is None:
            raise ValueError('give height_cm and nz, or z_mesh')
        zm = slab_1d(modal._positive(height_cm, 'height_cm'), nz)
    else:
        if nz is not None:
            raise ValueError('give nz or z_mesh, not both')
        if not isinstance(z_mesh, Mesh1D):
            raise ValueError('z_mesh must be a Mesh1D')
        if height_cm is not None and not np.isclose(z_mesh.length, float(height_cm),
                                                     rtol=1e-12, atol=0.0):
            raise ValueError(f'z_mesh has length {z_mesh.length}, not H = {height_cm}')
        zm = z_mesh
    return Grid2D(xm, zm, 'xz')


def _axial_mesh(height_cm, nz, z_mesh) -> Mesh1D:
    if z_mesh is None:
        if height_cm is None or nz is None:
            raise ValueError('give height_cm and nz, or z_mesh')
        return slab_1d(modal._positive(height_cm, 'height_cm'), nz)
    if nz is not None:
        raise ValueError('give nz or z_mesh, not both')
    if not isinstance(z_mesh, Mesh1D):
        raise ValueError('z_mesh must be a Mesh1D')
    if height_cm is not None and not np.isclose(z_mesh.length, float(height_cm),
                                                 rtol=1e-12, atol=0.0):
        raise ValueError(f'z_mesh has length {z_mesh.length}, not H = {height_cm}')
    return z_mesh


def grid_rz(radius_cm: float, height_cm: float | None = None, nr: int | None = None,
            nz: int | None = None, *, r_edges=None, z_mesh: Mesh1D | None = None) -> Grid2D:
    """The r-z grid of the cylinder r <= R, 0 <= z <= H (card P7c, 7D.7):
    radial mesh uniform with nr cells (``slab_1d(R, nr)``: cell centres the
    midpoints) or from ``r_edges`` (0 = r_0 < ... < r_nr = R); axial mesh
    ``slab_1d(H, nz)`` or ``z_mesh``. The face r = 0 is the axis (area 0)."""
    R = modal._positive(radius_cm, 'radius_cm')
    if r_edges is None:
        if nr is None:
            raise ValueError('give nr or r_edges')
        rm = slab_1d(R, nr)
    else:
        if nr is not None:
            raise ValueError('give nr or r_edges, not both')
        rm = _mesh_from_edges(r_edges, 'r_edges')
        if not np.isclose(rm.length, R, rtol=1e-12, atol=0.0):
            raise ValueError(f'r_edges end at {rm.length}, not at R = {R}')
    return Grid2D(rm, _axial_mesh(height_cm, nz, z_mesh), 'rz')


# ---------------------------------------------------------------------------
# transverse operator
# ---------------------------------------------------------------------------

def _order(grid: Grid2D, order) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) \
            or order < 0:
        raise ValueError(f'order must be a nonnegative integer, got {order!r}')
    order = int(order)
    if order and grid.geometry != 'rz':
        raise ValueError('an azimuthal order m >= 1 needs the r-z geometry')
    return order


def transverse_operator(grid: Grid2D, D, left: str = 'zero_flux',
                        right: str = 'zero_flux', order: int = 0) -> sp.csc_matrix:
    """(n_x, n_x) transverse div(D grad) per unit volume (the sign of
    ``flowing.leakage``: negative diagonal) for one group with a uniform
    D (a scalar) or one D per column ((n_x,) array; card TASK-20261201-01
    R4b1): between cells i and i + 1 the conductance D_f A_f/(c_(i+1) -
    c_i) (harmonic-mean D_f = 2 D_i D_(i+1)/(D_i + D_(i+1))) over V_i on
    row i and V_(i+1) on row i + 1, except where both the widths and D
    differ (exact float !=; card TASK-20261201-01 R4b2-1): there K A_f,
    K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i) (two half-cell
    resistances in series), over V_i and V_(i+1) (V L symmetric); a
    zero-flux face the half-cell term 2 D_b A_b/(dx_b V_b) (D_b of the face
    column); a reflecting face nothing. In x-z (A_f = 1, V_i = dx_i) it
    equals ``flowing.leakage(x_mesh, D, left, right)`` bit for bit. In r-z
    (card P7c, 7D.7; A_f = r_f, V_i = dr_i c_i per radian) the low face is
    the axis (area 0: nothing, whatever ``left`` says), and the azimuthal
    order m adds -D_i m^2/c_i^2 to the diagonal (c_i the cell midpoint). An
    array D equal to a scalar in every column gives the scalar's operator
    bit for bit."""
    for b in (left, right):
        if b not in FACE_KINDS:
            raise ValueError(f'transverse face must be one of {FACE_KINDS}, got {b!r}')
    order = _order(grid, order)
    n = grid.x_mesh.n_cells
    if spectra._holds_bool(D):
        raise ValueError('D must be real')
    if np.ndim(D) == 0:
        D = float(D)
        if not (np.isfinite(D) and D > 0):
            raise ValueError('D must be finite and positive')
        Dc = np.full(n, D)
    else:
        if isinstance(D, np.ndarray) and np.iscomplexobj(D):
            raise ValueError('D must be real')
        Dc = np.array(D, dtype=float)
        if Dc.shape != (n,) or not np.all(np.isfinite(Dc)) or np.any(Dc <= 0):
            raise ValueError(f'D must be one finite positive value or one per column ({n})')
    lower, diag, upper = _transverse_bands(grid, Dc, left, right, order)
    return sp.diags([lower, diag, upper], [-1, 0, 1], shape=(n, n), format='csc')


def _transverse_bands(grid: Grid2D, Dc: np.ndarray, left: str, right: str,
                      order: int) -> tuple:
    """(lower (n-1,), diag (n,), upper (n-1,)) of transverse_operator for the
    per-column D_c (n,) (faces and order already checked)."""
    m = grid.x_mesh
    n = m.n_cells
    dx = m.cell_widths
    c = np.diff(m.cell_centers)
    V = grid.transverse_volumes()
    A = grid.transverse_face_areas()
    upper = np.zeros(n-1)
    lower = np.zeros(n-1)
    diag = np.zeros(n)
    for i in range(n-1):
        if dx[i] != dx[i+1] and Dc[i] != Dc[i+1]:
            # card TASK-20261201-01 R4b2-1: both widths and D differ, the two
            # half-cell resistances in series (flowing.leakage's rule)
            K = 2.0*Dc[i]*Dc[i+1]/(dx[i]*Dc[i+1]+dx[i+1]*Dc[i])
            upper[i] = K*A[i+1]/V[i]
            lower[i] = K*A[i+1]/V[i+1]
            continue
        D_if = 2.0*Dc[i]*Dc[i+1]/(Dc[i]+Dc[i+1])
        upper[i] = D_if*A[i+1]/c[i]/V[i]
        lower[i] = D_if*A[i+1]/c[i]/V[i+1]
    diag[:-1] -= upper
    diag[1:] -= lower
    if left == 'zero_flux' and grid.geometry != 'rz':
        diag[0] -= 2.0*Dc[0]*A[0]/dx[0]/V[0]
    if right == 'zero_flux':
        diag[-1] -= 2.0*Dc[-1]*A[-1]/dx[-1]/V[-1]
    if order:
        cc = np.asarray(m.cell_centers, dtype=float)
        diag -= Dc*float(order*order)/(cc*cc)
    return lower, diag, upper


# ---------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------

def _faces(pair, what: str) -> tuple:
    try:
        p = tuple(pair)
    except TypeError:
        p = ()
    if len(p) != 2 or not all(isinstance(f, str) for f in p):
        raise ValueError(f'{what} must be a (low, high) pair of face names, got {pair!r}')
    for f in p:
        if f not in FACE_KINDS:
            raise ValueError(f'{what}: face {f!r} is not one of {FACE_KINDS}')
    return p


def _profile(profile, nx: int, stagnant: bool = False) -> np.ndarray:
    """(n_x,) the salt speeds. stagnant (per-cell media only; card
    TASK-20261202-07 F2): an entry exactly 0.0 is accepted and marks a
    stagnant column; negative and non-finite speeds stay refused, with the
    message below."""
    if isinstance(profile, (bool, np.bool_)):
        raise ValueError('profile must be a positive speed or one per column')
    try:
        a = np.asarray(profile)
        if np.iscomplexobj(a) or spectra._holds_bool(profile):
            raise ValueError
        u = a.astype(float)
    except (TypeError, ValueError):
        raise ValueError('profile must be one finite positive real speed (cm/s) or one '
                         'per column') from None
    if u.ndim == 0:
        u = np.full(nx, float(u))
    bad = np.any(u < 0) if stagnant else np.any(u <= 0)
    if u.shape != (nx,) or not np.all(np.isfinite(u)) or bad:
        if stagnant:
            raise ValueError(f'profile must be one finite speed (cm/s) or one per column '
                             f'({nx}), each positive or exactly 0.0 (a stagnant column, '
                             f'{STAGNANT_CARD}), got shape {u.shape}')
        raise ValueError(f'profile must be one finite positive speed (cm/s) or one per '
                         f'column ({nx}), got shape {u.shape}')
    return u


def _loop(inlet: str, loop_time_s, return_fraction, nx: int):
    if inlet not in INLETS:
        raise ValueError(f'inlet must be one of {INLETS}, got {inlet!r}')
    try:
        if isinstance(return_fraction, (complex, np.complexfloating)) \
                or spectra._holds_bool(return_fraction):
            raise ValueError
        r = float(return_fraction)
    except (TypeError, ValueError):
        raise ValueError('return_fraction must be a real number in [0, 1]') from None
    if not (np.isfinite(r) and 0.0 <= r <= 1.0):
        raise ValueError('return_fraction must be in [0, 1]')
    if inlet == 'open':
        if loop_time_s is not None:
            raise ValueError("an 'open' inlet takes no loop_time_s")
        return None, r
    if loop_time_s is None:
        raise ValueError(f'a {inlet!r} inlet needs loop_time_s')
    try:
        a = np.asarray(loop_time_s)
        if np.iscomplexobj(a) or spectra._holds_bool(loop_time_s):
            raise ValueError
        tau = a.astype(float)
    except (TypeError, ValueError):
        raise ValueError('loop_time_s must be a finite nonnegative real time (s), or one '
                         'per column for a channel inlet') from None
    if inlet in ('mixed', 'plenum'):
        if tau.ndim != 0:
            raise ValueError(f"a {inlet!r} inlet takes one loop_time_s")
        tau = float(tau)
        if not (np.isfinite(tau) and tau >= 0):
            raise ValueError('loop_time_s must be finite and nonnegative')
        return tau, r
    if tau.ndim == 0:
        tau = np.full(nx, float(tau))
    if tau.shape != (nx,) or not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError(f'loop_time_s must be one finite nonnegative time or one per '
                         f'column ({nx})')
    return tau, r


def _plenum(inlet: str, plenum) -> dict | None:
    """The validated plenum parameters (card TASK-20261202-07 C2a): None for
    another inlet (plenum must be None there), else dict(f_b, tau_b, tau_m)
    of floats, f_b in [0, 1], tau_b >= 0, tau_m >= 0 (s), all finite."""
    if inlet != 'plenum':
        if plenum is not None:
            raise ValueError(f"plenum= is the parameter set of a 'plenum' inlet "
                             f'({PLENUM_CARD}); this inlet is {inlet!r}')
        return None
    if plenum is None:
        raise ValueError(f"a 'plenum' inlet needs plenum=dict(f_b=, tau_b=, tau_m=) "
                         f'({PLENUM_CARD})')
    if not isinstance(plenum, dict) or set(plenum) != set(PLENUM_KEYS):
        got = sorted(plenum) if isinstance(plenum, dict) else type(plenum).__name__
        raise ValueError(f'plenum must be a dict with exactly the keys {PLENUM_KEYS} '
                         f'({PLENUM_CARD}), got {got}')
    out = {}
    for k in PLENUM_KEYS:
        v = plenum[k]
        if isinstance(v, (complex, np.complexfloating)) or spectra._holds_bool(v):
            raise ValueError(f'plenum {k} must be a finite real number ({PLENUM_CARD})')
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f'plenum {k} must be a finite real number '
                             f'({PLENUM_CARD})') from None
        if not np.isfinite(x):
            raise ValueError(f'plenum {k} must be a finite real number ({PLENUM_CARD})')
        out[k] = x
    if not 0.0 <= out['f_b'] <= 1.0:
        raise ValueError(f"plenum f_b (the bypass fraction) must be in [0, 1], got "
                         f"{out['f_b']!r} ({PLENUM_CARD})")
    for k in ('tau_b', 'tau_m'):
        if out[k] < 0.0:
            raise ValueError(f'plenum {k} must be >= 0 s, got {out[k]!r} ({PLENUM_CARD})')
    return out


def _cell_media(cells, grid: Grid2D) -> dict:
    """The per-cell media of ``system_2d(cells=...)`` (card TASK-20261201-01
    R4b1) as the internal dict: D, v, sigma_a, nu_sigma_f, chi_prompt (G,
    n_x, n_z), scatter (G, G, n_x, n_z), G, and cells=True; read-only
    copies. D and v finite and positive, sigma_a and nu_sigma_f finite and
    nonnegative, scatter finite and nonnegative (default zero), chi_prompt
    required for G >= 2 (each cell's spectrum by flowing's rule:
    nonnegative, |sum - 1| <= 1e-12; one group: exactly 1, default 1).
    Optional D_z (G, n_x, n_z), the axial D (card TASK-20261201-01 R4b2-0),
    finite and positive as D; stored only when given (None is absent).
    Exact shapes only (no broadcast, no transposed layout); unknown keys
    are refused."""
    if not isinstance(cells, dict):
        raise ValueError(f'cells must be a dict of per-cell arrays ({CELLS_CARD})')
    unknown = sorted(str(k) for k in cells if k not in CELL_MEDIA_KEYS)
    if unknown:
        raise ValueError(f'cells: unknown key(s) {unknown}; the keys are {CELL_MEDIA_KEYS} '
                         '(the salt speed is the profile, one per column)')
    missing = [k for k in CELL_MEDIA_REQUIRED if k not in cells]
    if missing:
        raise ValueError(f'cells: missing key(s) {missing} ({CELLS_CARD})')
    nx, nz = grid.nx, grid.nz

    def arr(key: str) -> np.ndarray:
        val = cells[key]
        if spectra._holds_bool(val):
            raise ValueError(f'cells {key} must be a real array')
        a = np.asarray(val)
        if np.iscomplexobj(a) or a.dtype == object:
            raise ValueError(f'cells {key} must be a real array')
        try:
            return np.array(a, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f'cells {key} must be a real array') from None

    D = arr('D')
    if D.ndim != 3 or D.shape[1:] != (nx, nz) or D.shape[0] < 1:
        raise ValueError(f'cells D must have shape (G, n_x, n_z) = (G, {nx}, {nz}), got '
                         f'{D.shape}')
    G = D.shape[0]
    out = dict(G=G, cells=True)
    for key, positive in (('D', True), ('v', True), ('sigma_a', False), ('nu_sigma_f', False)):
        a = D if key == 'D' else arr(key)
        if a.shape != (G, nx, nz):
            raise ValueError(f'cells {key} must have shape (G, n_x, n_z) = ({G}, {nx}, {nz}), '
                             f'got {a.shape}')
        if not np.all(np.isfinite(a)) or np.any(a <= 0 if positive else a < 0):
            raise ValueError(f'cells {key} must be finite and '
                             + ('positive' if positive else 'nonnegative'))
        out[key] = a
    if cells.get('chi_prompt') is None:
        if G != 1:
            raise ValueError(f'cells chi_prompt is required for G = {G} groups (one prompt '
                             'spectrum per cell, (G, n_x, n_z))')
        chi = np.ones((1, nx, nz))
    else:
        chi = arr('chi_prompt')
        if chi.shape != (G, nx, nz):
            raise ValueError(f'cells chi_prompt must have shape (G, n_x, n_z) = ({G}, {nx}, '
                             f'{nz}), got {chi.shape}')
        for col in np.unique(chi.reshape(G, -1), axis=1).T:     # each distinct cell spectrum
            flowing._chi_prompt_spectrum(col, G, 'cells chi_prompt of a cell')
    out['chi_prompt'] = chi
    if cells.get('scatter') is None:
        S = np.zeros((G, G, nx, nz))
    else:
        S = arr('scatter')
        if S.shape != (G, G, nx, nz):
            raise ValueError(f'cells scatter must have shape (G, G, n_x, n_z) = ({G}, {G}, '
                             f'{nx}, {nz}) (scatter[to, from, column, axial cell]), got '
                             f'{S.shape}')
        if not np.all(np.isfinite(S)) or np.any(S < 0):
            raise ValueError('cells scatter must be finite and nonnegative')
    out['scatter'] = S
    if cells.get('D_z') is not None:        # card TASK-20261201-01 R4b2-0: the axial D
        Dz = arr('D_z')
        if Dz.shape != (G, nx, nz):
            raise ValueError(f'cells D_z must have shape (G, n_x, n_z) = ({G}, {nx}, {nz}), '
                             f'got {Dz.shape}')
        if not np.all(np.isfinite(Dz)) or np.any(Dz <= 0):
            raise ValueError('cells D_z must be finite and positive')
        out['D_z'] = Dz
    for key in CELL_MEDIA_KEYS:
        if key in out:
            out[key].setflags(write=False)
    return out


def _per_cell(p: dict) -> bool:
    return bool(p.get('cells', False))


def _series_face_count(grid: Grid2D, p: dict) -> int:
    """Number of (group, transverse face, axial row) where both the column
    widths and the transverse D differ (exact float !=), the faces that take
    the series conductance K (card TASK-20261201-01 R4b2-1); 0 for a uniform
    medium (one D per group)."""
    if not _per_cell(p):
        return 0
    dx = np.asarray(grid.x_mesh.cell_widths, dtype=float)
    D = p['D']
    fire = (dx[:-1] != dx[1:])[None, :, None] & (D[:, :-1, :] != D[:, 1:, :])
    return int(np.count_nonzero(fire))


def _axial_series_face_count(grid: Grid2D, p: dict) -> int:
    """Number of (group, column, interior axial face) where both the axial
    widths dz and the axial D differ (exact float !=), the axial faces whose
    column block (flowing.leakage on the z mesh) takes the series conductance
    K (card TASK-20261201-01 R4b2-1; REV-5daa296-02). The axial D is D_z when
    the media are anisotropic, else D; 0 for a uniform medium (one D per
    group)."""
    if not _per_cell(p):
        return 0
    dz = np.asarray(grid.z_mesh.cell_widths, dtype=float)
    D = p['D_z'] if 'D_z' in p else p['D']
    fire = (dz[:-1] != dz[1:])[None, None, :] & (D[:, :, :-1] != D[:, :, 1:])
    return int(np.count_nonzero(fire))


def mixed_weights(grid: Grid2D, u: np.ndarray) -> np.ndarray:
    """(n_x,) w_j = u_j A_j/sum_k u_k A_k (A_j the column cross-section)."""
    q = np.asarray(u, dtype=float)*grid.column_areas()
    return q/q.sum()


def _real_input(a, what: str) -> np.ndarray:
    """A new float array of a real input; bool, complex, object and
    non-numeric inputs are refused (ValueError naming F3b1)."""
    try:
        v = np.asarray(a)
    except ValueError:
        v = np.empty(0, dtype=object)
    if v.dtype.kind not in 'iuf' or spectra._holds_bool(a):
        raise ValueError(f'{what} must be a real array, without bool values (got dtype '
                         f'{v.dtype}; {RECIRC_CARD})')
    return np.array(v, dtype=float)


def _recirculation(recirculation, grid: Grid2D, u: np.ndarray) -> np.ndarray:
    """The checked corner stream function psi_rec (n_r + 1, n_z + 1), a
    read-only copy (card TASK-20261202-07 F3b1): finite, exactly 0.0 on every
    boundary corner and on every corner of a stagnant column's cells."""
    psi = _real_input(recirculation, 'recirculation')
    shape = (grid.nx+1, grid.nz+1)
    if psi.shape != shape:
        raise ValueError(f'recirculation must have shape (n_r + 1, n_z + 1) = {shape} (the cell '
                         f'corners), got {psi.shape} ({RECIRC_CARD})')
    if not np.all(np.isfinite(psi)):
        raise ValueError(f'recirculation must be finite ({RECIRC_CARD})')
    if np.any(psi[0] != 0) or np.any(psi[-1] != 0) or np.any(psi[:, 0] != 0) \
            or np.any(psi[:, -1] != 0):
        raise ValueError('recirculation must be exactly 0.0 on every boundary corner (axis, '
                         f'wall, z = 0, z = H): the inlet, outlet and loop flows are the '
                         f"profile's ({RECIRC_CARD})")
    hit = [int(i) for i in np.flatnonzero(u == 0.0)
           if np.any(psi[i] != 0) or np.any(psi[i+1] != 0)]
    if hit:
        raise ValueError(f'recirculation must be exactly 0.0 on every corner of the stagnant '
                         f'column(s) {hit} ({RECIRC_CARD}): a stagnant column is solid or does '
                         'not circulate')
    psi.setflags(write=False)
    return psi


def _precursor_diffusion(precursor_diffusion, grid: Grid2D, u: np.ndarray) -> np.ndarray:
    """The checked dispersion D_C (n_r, n_z), a read-only copy (card
    TASK-20261202-07 F3b1): a scalar (every cell) or one value per cell,
    finite, >= 0, exactly 0.0 in stagnant columns."""
    d = _real_input(precursor_diffusion, 'precursor_diffusion')
    shape = (grid.nx, grid.nz)
    if d.ndim == 0:
        d = np.full(shape, float(d))
    if d.shape != shape:
        raise ValueError(f'precursor_diffusion must be a scalar or have shape (n_r, n_z) = '
                         f'{shape}, got {d.shape} ({RECIRC_CARD})')
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError(f'precursor_diffusion must be finite and >= 0 cm^2/s ({RECIRC_CARD})')
    hit = [int(i) for i in np.flatnonzero(u == 0.0) if np.any(d[i] != 0)]
    if hit:
        raise ValueError(f'precursor_diffusion must be exactly 0.0 in the stagnant column(s) '
                         f'{hit} ({RECIRC_CARD}); give one value per cell (a nonzero scalar '
                         'needs every column flowing)')
    d.setflags(write=False)
    return d


def _recirculating(p: dict) -> bool:
    """True when the system was given recirculation or precursor_diffusion
    (all-zero values included)."""
    return 'recirculation' in p or 'precursor_diffusion' in p


def _refuse_recirculating(sys2, what: str) -> None:
    """ValueError naming F3b1 on a system with recirculation or precursor
    dispersion: the path carries a pattern along a column at its salt speed."""
    if isinstance(sys2, System2D) and _recirculating(sys2._p):
        raise ValueError(f'{what} is refused on a system with recirculation= or '
                         f'precursor_diffusion= ({RECIRC_CARD}): it assumes plug flow of the '
                         'precursors along each column')


def _face_flow_arrays(grid: Grid2D, u: np.ndarray, psi) -> tuple:
    """(q_r (n_r - 1, n_z), w_z, w0_z (n_r, n_z + 1)): the radial face flows
    per radian (outward) and the axial face speeds with and without psi_rec
    (None: no recirculation). w = u_i + q_z/V_i, so q_z = 0 gives u_i
    exactly."""
    nx, nz = grid.nx, grid.nz
    w0 = np.repeat(np.asarray(u, dtype=float)[:, None], nz+1, axis=1)
    if psi is None:
        return np.zeros((nx-1, nz)), w0.copy(), w0
    q_r = -(psi[1:-1, 1:]-psi[1:-1, :-1])
    q_z = psi[1:, :]-psi[:-1, :]
    return q_r, w0+q_z/grid.transverse_volumes()[:, None], w0


def _face_conductance(Da: np.ndarray, Db: np.ndarray, ha: np.ndarray, hb: np.ndarray,
                      c: np.ndarray) -> np.ndarray:
    """The conductance per unit face area between cells a and b (widths ha,
    hb, centre distance c) by _transverse_bands' rule: 2 D_a D_b/(h_a D_b +
    h_b D_a) where both the widths and D differ (exact float !=), else the
    harmonic mean over c; exactly 0.0 where either D is 0.0."""
    on = (Da > 0) & (Db > 0)
    a, b = np.where(on, Da, 1.0), np.where(on, Db, 1.0)
    series = (ha != hb) & (a != b)
    K = np.where(series, 2.0*a*b/(ha*b+hb*a), 2.0*a*b/(a+b)/c)
    return np.where(on, K, 0.0)


def _precursor_increment(grid: Grid2D, u: np.ndarray, psi, Dc, G: int, C: int) -> sp.csc_matrix:
    """(N, N) real csc: Delta A = Delta A_adv + Delta A_disp of the module
    docstring ("Recirculating salt flow and precursor dispersion") on the
    rows and columns of every precursor family at order 0, zero entries
    dropped."""
    nx, nz = grid.nx, grid.nz
    F = G+C
    N = nx*F*nz
    V = grid.transverse_volumes()
    dz = np.asarray(grid.z_mesh.cell_widths, dtype=float)
    cell = np.arange(nx*nz).reshape(nx, nz)
    rows, cols, vals = [], [], []

    def face(a, b, aa, ab, ba, bb):
        """Entries at (a, a), (a, b), (b, a), (b, b) of the faces a | b."""
        for r_, c_, v_ in ((a, a, aa), (a, b, ab), (b, a, ba), (b, b, bb)):
            rows.append(r_.ravel())
            cols.append(c_.ravel())
            vals.append(np.broadcast_to(v_, r_.shape).ravel())

    lo, hi = cell[:, :-1], cell[:, 1:]                  # interior axial faces k | k + 1
    inn, out = cell[:-1, :], cell[1:, :]                # interior radial faces i | i + 1
    if psi is not None:
        q_r, w, w0 = _face_flow_arrays(grid, u, psi)
        wi, w0i = w[:, 1:-1], w0[:, 1:-1]
        dp = np.maximum(wi, 0.0)-np.maximum(w0i, 0.0)
        dm = np.minimum(wi, 0.0)-np.minimum(w0i, 0.0)
        face(lo, hi, dp/dz[:-1], dm/dz[:-1], -dp/dz[1:], -dm/dz[1:])
        qp, qm = np.maximum(q_r, 0.0), np.minimum(q_r, 0.0)
        va, vb = V[:-1, None]*dz[None, :], V[1:, None]*dz[None, :]
        face(inn, out, qp/va, qm/va, -qp/vb, -qm/vb)
    if Dc is not None:
        Kz = _face_conductance(Dc[:, :-1], Dc[:, 1:], dz[None, :-1], dz[None, 1:],
                               np.diff(grid.z_mesh.cell_centers)[None, :])
        face(lo, hi, Kz/dz[:-1], -Kz/dz[:-1], -Kz/dz[1:], Kz/dz[1:])
        dr = np.asarray(grid.x_mesh.cell_widths, dtype=float)
        Kr = _face_conductance(Dc[:-1, :], Dc[1:, :], dr[:-1, None], dr[1:, None],
                               np.diff(grid.x_mesh.cell_centers)[:, None])
        Kr = Kr*grid.transverse_face_areas()[1:-1, None]
        face(inn, out, Kr/V[:-1, None], -Kr/V[:-1, None], -Kr/V[1:, None], Kr/V[1:, None])
    if not rows or not C:
        return sp.csc_matrix((N, N))
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    ri, rk = np.divmod(r, nz)
    ci, ck = np.divmod(c, nz)
    dA = sp.csc_matrix((np.tile(v, C),
                        (np.concatenate([(ri*F+G+f)*nz+rk for f in range(C)]),
                         np.concatenate([(ci*F+G+f)*nz+ck for f in range(C)]))), shape=(N, N))
    dA.sum_duplicates()
    dA.eliminate_zeros()
    dA.sort_indices()
    return dA


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def _column_arrays(p: dict, nz: int, nsf: np.ndarray) -> dict:
    cells = {k: np.repeat(p[k][:, None], nz, axis=1)
             for k in ('D', 'v', 'sigma_a', 'chi_prompt')}
    cells['nu_sigma_f'] = np.repeat(np.asarray(nsf, dtype=float)[:, None], nz, axis=1)
    return cells


def _cell_column(p: dict, nsf: np.ndarray, i: int) -> dict:
    """Per-cell media: column i's (G, n_z) D, v, sigma_a, chi_prompt and
    nu_sigma_f (from nsf (G, n_x, n_z)) and its (G, G, n_z) scatter. D is
    the axial D: D_z[:, i, :] when the media are anisotropic (card
    TASK-20261201-01 R4b2-0), else D[:, i, :]."""
    nsf = np.asarray(nsf, dtype=float)
    if nsf.shape != p['nu_sigma_f'].shape:
        raise ValueError(f'per-cell nu_sigma_f must have shape {p["nu_sigma_f"].shape}, got '
                         f'{nsf.shape}')
    out = {k: np.ascontiguousarray(p[k][:, i, :]) for k in ('D', 'v', 'sigma_a', 'chi_prompt')}
    if 'D_z' in p:            # card TASK-20261201-01 R4b2-0: the column's axial D
        out['D'] = np.ascontiguousarray(p['D_z'][:, i, :])
    out['nu_sigma_f'] = np.ascontiguousarray(nsf[:, i, :])
    out['scatter'] = np.ascontiguousarray(p['scatter'][:, :, i, :])
    return out


def _transverse_cells(grid: Grid2D, D: np.ndarray, faces_x: tuple, F: int, g: int,
                      nz: int) -> sp.csc_matrix:
    """Per-cell media: the transverse coupling of group g over the full state,
    (N, N) csc: in axial row k the operator of _transverse_bands with that
    row's D_g (n_x,) at rows and columns (i (G + C) + g) n_z + k, the
    entries kron(kron(T, P_g), I_z) puts there for a uniform D."""
    nx = grid.nx
    N = nx*F*nz
    ii = np.arange(nx)
    rows, cols, vals = [], [], []
    for k in range(nz):
        lower, diag, upper = _transverse_bands(grid, np.ascontiguousarray(D[:, k]),
                                               faces_x[0], faces_x[1], 0)
        idx = (ii*F+g)*nz+k
        rows += [idx, idx[:-1], idx[1:]]
        cols += [idx, idx[1:], idx[:-1]]
        vals += [diag, upper, lower]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


def _stagnant_block(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, precursors: list,
                    omega: float, scatter, left: str, right: str, G: int,
                    chi_prompt) -> sp.csc_matrix:
    """The block of a stagnant column (card TASK-20261202-07 F2), (G, n) arrays
    and (G, G, n) scatter: the neutron rows of flowing.coupled_block_arrays on
    the same arrays (flowing._neutron_block, the delayed emission -chi_cg
    lambda_c C_c), and the precursor rows (lambda_c + i omega) C_c -
    sum_h beta_ch nu_sigma_f,h phi_h (uzero.coupled_block's rows: no
    advection, no inlet, no loop). The state order of one column."""
    n = mesh.n_cells
    Da = flowing._per_cell(D, G, n, 'D')
    va = flowing._per_cell(v, G, n, 'v')
    sa = flowing._per_cell(sigma_a, G, n, 'sigma_a')
    ns = flowing._per_cell(nu_sigma_f, G, n, 'nu_sigma_f')
    chi_p = flowing._chi_prompt_cells(chi_prompt, G, n)
    C = len(precursors)
    betas, chis = flowing._precursor_arrays(precursors, G)
    S = flowing._scatter_arg(scatter, G, n)
    nb = flowing._neutron_block(mesh, Da, va, sa, ns, chi_p, S, betas, G, omega,
                                left, right, None, None)
    blocks = []
    for g in range(G):
        blocks.append([nb[g*n:(g+1)*n, h*n:(h+1)*n] for h in range(G)]
                      +[sp.csc_matrix(
                          -chis[i, g]*precursors[i]['lambda']*sp.eye(n, format='csc'))
                        for i in range(C)])
    for i in range(C):
        row = []
        for g in range(G):
            row.append(sp.csc_matrix(sp.diags(-betas[i, g]*ns[g], 0, format='csc')))
        for j in range(C):
            if j == i:
                d = float(precursors[i]['lambda'])+1j*float(omega)
                row.append(sp.diags([np.full(n, d)], [0], shape=(n, n), format='csc'))
            else:
                row.append(sp.csc_matrix((n, n)))
        blocks.append(row)
    return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def _assemble(grid: Grid2D, p: dict, precursors: list, u: np.ndarray, inlet: str,
              tau, r: float, faces_x: tuple, faces_z: tuple, nsf: np.ndarray,
              omega: float, inlet_gain=None, order: int = 0,
              plenum: dict | None = None) -> sp.csc_matrix:
    """The 2-D block at omega with the per-group nu_sigma_f nsf (G,):
    per-column coupled_block_arrays, the transverse coupling on the flux
    rows and the mixed inlet's rank-1 coupling (inlet_gain: None, or (C,)
    complex gains replacing h_c of the mixed inlet). order: the azimuthal
    order m of an r-z grid (0 in x-z); a mixed inlet couples order 0 only
    (the azimuthal mean of cos m theta vanishes for m >= 1: those orders
    are the open inlet, exactly), and m >= 1 adds D_g m^2/c_i^2 on the flux
    diagonal (_add_order) to the order-0 block without the mixed coupling.
    plenum: the parameters of a 'plenum' inlet (card TASK-20261202-07 C2a;
    the bypass part at every order, the mixed part on order 0 only)."""
    A = _assemble_base(grid, p, precursors, u, inlet, tau, r, faces_x, faces_z, nsf, omega,
                       inlet_gain, mixed=(order == 0), plenum=plenum)
    if order:
        A = _add_order(grid, p, len(precursors), A, order)
    return A


def _order_diagonal(grid: Grid2D, p: dict, C: int, order: int) -> np.ndarray:
    """(N,) the order term on the flux rows, D_g m^2/c_i^2 (c_i the radial
    midpoint), zero on the precursor rows (the sign of the block: the
    transverse operator's -D m^2/c_i^2 enters as minus that); with precursor
    dispersion (card TASK-20261202-07 F3b1) D_C,ik m^2/c_i^2 on the precursor
    rows of every family."""
    G = p['G']
    nx, nz = grid.nx, grid.nz
    cc = np.asarray(grid.x_mesh.cell_centers, dtype=float)
    q = np.zeros((nx, G+C, nz))
    if 'precursor_diffusion' in p:
        q[:, G:, :] = (p['precursor_diffusion']*float(order*order)
                       / (cc*cc)[:, None])[:, None, :]
    if _per_cell(p):          # card TASK-20261201-01 R4b1: D_g,i,k m^2/c_i^2
        for g in range(G):
            q[:, g, :] = p['D'][g]*float(order*order)/(cc*cc)[:, None]
        return q.ravel()
    for g in range(G):
        q[:, g, :] = (float(p['D'][g])*float(order*order)/(cc*cc))[:, None]
    return q.ravel()


def _add_order(grid: Grid2D, p: dict, C: int, A: sp.csc_matrix, order: int) -> sp.csc_matrix:
    """A + diag(_order_diagonal) (csc, duplicates summed, indices sorted)."""
    A = sp.csc_matrix(A+sp.diags(_order_diagonal(grid, p, C, order), 0, shape=A.shape,
                                 format='csc'))
    A.sum_duplicates()
    A.sort_indices()
    return A


def _assemble_base(grid: Grid2D, p: dict, precursors: list, u: np.ndarray, inlet: str,
                   tau, r: float, faces_x: tuple, faces_z: tuple, nsf: np.ndarray,
                   omega: float, inlet_gain=None, mixed: bool = True,
                   plenum: dict | None = None) -> sp.csc_matrix:
    """The order-0 block (x-z: the block): the per-column blocks, the
    transverse coupling and, when mixed is True, the mixed inlet's rank-1
    coupling. A 'plenum' inlet (card TASK-20261202-07 C2a; plenum its
    parameters) adds its bypass entries always and its mixed part when
    mixed is True. The recirculation and dispersion increment Delta A of the
    precursor rows (card TASK-20261202-07 F3b1; p['precursor_increment'],
    only when given) is added after the transverse coupling, whatever
    mixed is."""
    G, C = p['G'], len(precursors)
    nx, nz = grid.nx, grid.nz
    F = G+C
    per_cell = _per_cell(p)
    cells = None if per_cell else _column_arrays(p, nz, nsf)
    blocks = []
    for i in range(nx):
        loop = None
        if inlet == 'channel':
            loop = float(tau[i])
        if per_cell:          # card TASK-20261201-01 R4b1: column i's own arrays
            ci = _cell_column(p, nsf, i)
            if u[i] == 0.0:   # card TASK-20261202-07 F2: a stagnant column, no loop
                blocks.append(_stagnant_block(
                    grid.z_mesh, ci['D'], ci['v'], ci['sigma_a'], ci['nu_sigma_f'],
                    precursors, omega, ci['scatter'], faces_z[0], faces_z[1], G,
                    ci['chi_prompt']))
                continue
            blocks.append(flowing.coupled_block_arrays(
                grid.z_mesh, ci['D'], ci['v'], ci['sigma_a'], ci['nu_sigma_f'],
                float(u[i]), precursors, omega, loop, r, ci['scatter'],
                faces_z[0], faces_z[1], groups=G, chi_prompt=ci['chi_prompt']))
            continue
        blocks.append(flowing.coupled_block_arrays(
            grid.z_mesh, cells['D'], cells['v'], cells['sigma_a'], cells['nu_sigma_f'],
            float(u[i]), precursors, omega, loop, r, p['scatter'],
            faces_z[0], faces_z[1], groups=G, chi_prompt=cells['chi_prompt']))
    A = sp.block_diag(blocks, format='csc')
    if per_cell:
        for g in range(G):
            A = A-_transverse_cells(grid, p['D'][g], faces_x, F, g, nz)
    else:
        Iz = sp.identity(nz, format='csc')
        for g in range(G):
            T = transverse_operator(grid, float(p['D'][g]), faces_x[0], faces_x[1])
            P = sp.csc_matrix(([1.0], ([g], [g])), shape=(F, F))
            A = A-sp.kron(sp.kron(T, P, format='csc'), Iz, format='csc')
    dA = p.get('precursor_increment')
    if dA is not None and dA.nnz:       # card TASK-20261202-07 F3b1
        A = A+dA
    if inlet == 'mixed' and C and mixed:
        w = mixed_weights(grid, u)
        rate0 = u/float(grid.z_mesh.cell_widths[0])
        rows, cols, vals = [], [], []
        for c, pre in enumerate(precursors):
            h = (transport.loop_transfer(omega, float(pre['lambda']), tau, r)
                 if inlet_gain is None else complex(inlet_gain[c]))
            for i in range(nx):
                if u[i] == 0.0:       # F2: a stagnant column's rows get no inlet coupling
                    continue
                e = -rate0[i]*h
                for j in range(nx):
                    if u[j] == 0.0:   # F2: weight 0 (u_j A_j), no entry
                        continue
                    rows.append(i*F*nz+(G+c)*nz)
                    cols.append(j*F*nz+(G+c)*nz+nz-1)
                    vals.append(e*w[j])
        N = nx*F*nz
        A = A+sp.csc_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(N, N))
    if inlet == 'plenum' and C:
        A = A+_plenum_coupling(grid, precursors, u, tau, r, G, omega, plenum, mixed)
    A = sp.csc_matrix(A)
    A.sum_duplicates()
    A.sort_indices()
    return A


def _plenum_coupling(grid: Grid2D, precursors: list, u: np.ndarray, tau: float, r: float,
                     G: int, omega: float, plenum: dict, mixed: bool) -> sp.csc_matrix:
    """The inlet coupling of a 'plenum' inlet (card TASK-20261202-07 C2a),
    (N, N) complex csc: per family c, a_c = lambda_c + i omega, h_c = r
    exp(-a_c tau) (transport.loop_transfer); the bypass entry -(u_i/dz_0)
    h_c f_b exp(-a_c tau_b) at (inlet row of column i, outlet of column i)
    of every flowing column i (none when f_b = 0), and, when mixed is True
    (order 0), the mixed entries -(u_i/dz_0) h_c (1 - f_b) T_c w_j, T_c =
    1/(1 + a_c tau_m), at (inlet row of i, outlet of j) over the flowing
    columns i, j (none when f_b = 1). With f_b = 0 and tau_m = 0 the mixed
    gain is h_c itself, so the entries are the 'mixed' inlet's operation for
    operation."""
    nx, nz = grid.nx, grid.nz
    F = G+len(precursors)
    N = nx*F*nz
    fb, tb, tm = plenum['f_b'], plenum['tau_b'], plenum['tau_m']
    rate0 = u/float(grid.z_mesh.cell_widths[0])
    flow = [i for i in range(nx) if u[i] != 0.0]      # F2: stagnant columns take no inlet
    w = mixed_weights(grid, u)
    rows, cols, vals = [], [], []
    for c, pre in enumerate(precursors):
        lam = float(pre['lambda'])
        h = transport.loop_transfer(omega, lam, tau, r)
        a = lam+1j*float(omega)
        if fb != 0.0:
            hb = h*(fb*np.exp(-a*tb))
            for i in flow:
                rows.append(i*F*nz+(G+c)*nz)
                cols.append(i*F*nz+(G+c)*nz+nz-1)
                vals.append(-rate0[i]*hb)
        if mixed and fb != 1.0:
            hm = h if (fb == 0.0 and tm == 0.0) else h*((1.0-fb)/(1.0+a*tm))
            for i in flow:
                e = -rate0[i]*hm
                for j in flow:
                    rows.append(i*F*nz+(G+c)*nz)
                    cols.append(j*F*nz+(G+c)*nz+nz-1)
                    vals.append(e*w[j])
    return sp.csc_matrix((np.asarray(vals, dtype=complex), (rows, cols)), shape=(N, N))


def _fission(grid: Grid2D, p: dict, precursors: list, nsf: np.ndarray) -> sp.csc_matrix:
    """F >= 0 with the per-group nu_sigma_f nsf: prompt births chi_g
    nsf_h - chi_g beta_h nsf_h (beta_h = sum_i beta_ih) at (g, h) of each
    cell, beta_ig nsf_g at (precursor i, group g); A(f) = A0 - f F."""
    G, C = p['G'], len(precursors)
    nx, nz = grid.nx, grid.nz
    F = G+C
    betas, _ = flowing._precursor_arrays(precursors, G)
    births = [float(betas[:, h].sum()) for h in range(G)]
    if _per_cell(p):
        return _fission_cells(grid, p, betas, births, nsf, C)
    chi = p['chi_prompt']
    local = np.zeros((F, F))
    for g in range(G):
        for h in range(G):
            local[g, h] = chi[g]*nsf[h]-chi[g]*births[h]*nsf[h]
    for i in range(C):
        for g in range(G):
            local[G+i, g] = betas[i, g]*nsf[g]
    blk = sp.kron(sp.csc_matrix(local), sp.identity(nz, format='csc'), format='csc')
    Fm = sp.block_diag([blk]*nx, format='csc')
    Fm.eliminate_zeros()
    Fm.sort_indices()
    return Fm


def _fission_cells(grid: Grid2D, p: dict, betas: np.ndarray, births: list,
                   nsf: np.ndarray, C: int) -> sp.csc_matrix:
    """Per-cell media (card TASK-20261201-01 R4b1): F with one local block
    per cell (i, k): chi_g,i,k nsf_h,i,k - chi_g,i,k beta_h nsf_h,i,k at
    (g, h), beta_cg nsf_g,i,k at (precursor c, group g); nsf (G, n_x, n_z)."""
    G = p['G']
    nx, nz = grid.nx, grid.nz
    F = G+C
    N = nx*F*nz
    nsf = np.asarray(nsf, dtype=float)
    if nsf.shape != p['nu_sigma_f'].shape:
        raise ValueError(f'per-cell nu_sigma_f must have shape {p["nu_sigma_f"].shape}, got '
                         f'{nsf.shape}')
    chi = p['chi_prompt']
    kk = np.arange(nz)
    rows, cols, vals = [], [], []
    for i in range(nx):
        for g in range(G):
            for h in range(G):
                rows.append((i*F+g)*nz+kk)
                cols.append((i*F+h)*nz+kk)
                vals.append(chi[g, i, :]*nsf[h, i, :]-chi[g, i, :]*births[h]*nsf[h, i, :])
        for c in range(C):
            for g in range(G):
                rows.append((i*F+G+c)*nz+kk)
                cols.append((i*F+g)*nz+kk)
                vals.append(betas[c, g]*nsf[g, i, :])
    Fm = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(N, N))
    Fm.eliminate_zeros()
    Fm.sort_indices()
    return Fm


def _real_block(A: sp.csc_matrix, what: str) -> sp.csc_matrix:
    if np.iscomplexobj(A.data):
        if np.any(A.data.imag != 0):
            raise ValueError(f'{what}: the steady block has an imaginary part')
        A = sp.csc_matrix((np.ascontiguousarray(A.data.real), A.indices, A.indptr),
                          shape=A.shape)
    return A


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class System2D:
    """A static 2-D flowing system (build with ``system_2d``). phi0 (G,
    n_x, n_z) and c0 (C, n_x, n_z): the critical state at unit total
    production (None with a supplied nu_scale); nu_scale: s, the common
    factor on nu_sigma_f; k1 and eigenvalues: the dominant eigenvalue of
    A0^-1 F and the EIGS_K computed ones (by modulus, descending);
    k_ratio: |k2|/k1. medium: the uniform medium dict, or None for per-cell
    media (``per_cell`` True; the arrays by ``cell_values``; card
    TASK-20261201-01 R4b1). plenum: dict(f_b, tau_b, tau_m) of a 'plenum'
    inlet (card TASK-20261202-07 C2a), else None."""
    grid: Grid2D
    medium: dict | None
    precursors: list
    profile: np.ndarray
    inlet: str
    loop_time_s: object
    return_fraction: float
    faces_x: tuple
    faces_z: tuple
    nu_scale: float
    verified_band_rad_s: tuple
    phi0: np.ndarray | None = None
    c0: np.ndarray | None = None
    k1: complex | None = None
    eigenvalues: np.ndarray | None = None
    eigvec_imag_rel: float | None = None
    lu_fill: int | None = None
    timing_s: dict = field(default_factory=dict)
    name: str | None = None
    plenum: dict | None = None
    _p: dict = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def G(self) -> int:
        return self._p['G']

    @property
    def C(self) -> int:
        return len(self.precursors)

    @property
    def nx(self) -> int:
        return self.grid.nx

    @property
    def nz(self) -> int:
        return self.grid.nz

    @property
    def n_unknowns(self) -> int:
        return self.nx*(self.G+self.C)*self.nz

    @property
    def k_ratio(self) -> float | None:
        if self.eigenvalues is None:
            return None
        ev = np.asarray(self.eigenvalues)
        return float(abs(ev[1])/abs(ev[0]))

    @property
    def per_cell(self) -> bool:
        """True for per-cell media (system_2d(cells=...); card
        TASK-20261201-01 R4b1)."""
        return _per_cell(self._p)

    @property
    def stagnant_columns(self) -> tuple:
        """The indices of the stagnant columns (profile exactly 0.0; per-cell
        media only, card TASK-20261202-07 F2); empty without them."""
        return tuple(int(i) for i in np.flatnonzero(self.profile == 0.0))

    @property
    def anisotropic(self) -> bool:
        """True when per-cell media carry the axial D_z (card
        TASK-20261201-01 R4b2-0): D transverse, D_z axial."""
        return 'D_z' in self._p

    @property
    def recirculation(self) -> np.ndarray | None:
        """A read-only copy of the corner stream function psi_rec (n_r + 1,
        n_z + 1), cm^3/s per radian, or None (card TASK-20261202-07 F3b1)."""
        return self._option('recirculation')

    @property
    def precursor_diffusion(self) -> np.ndarray | None:
        """A read-only copy of the precursor dispersion D_C (n_r, n_z), cm^2/s,
        or None (card TASK-20261202-07 F3b1)."""
        return self._option('precursor_diffusion')

    def _option(self, key: str) -> np.ndarray | None:
        if key not in self._p:
            return None
        a = self._p[key].copy()
        a.setflags(write=False)
        return a

    @property
    def physical_nu_sigma_f(self) -> np.ndarray:
        """(G,) nu_sigma_f of the medium as given (scale 1); (G, n_x, n_z)
        for per-cell media."""
        return self._p['nu_sigma_f'].copy()

    @property
    def critical_nu_sigma_f(self) -> np.ndarray:
        """(G,) s nu_sigma_f; (G, n_x, n_z) for per-cell media."""
        return self.nu_scale*self._p['nu_sigma_f']

    def group_values(self, key: str) -> np.ndarray:
        """(G,) D, v, sigma_a (physical), nu_sigma_f (physical), chi_prompt.
        ValueError for per-cell media (no uniform medium; cell_values)."""
        if self.per_cell:
            raise ValueError(f'System2D.group_values({key!r}): per-cell media have no uniform '
                             f'medium ({CELLS_CARD}); read the arrays with cell_values(key)')
        return np.array(self._p[key], dtype=float)

    def cell_values(self, key: str) -> np.ndarray:
        """A copy of a per-cell array (card TASK-20261201-01 R4b1): (G, n_x,
        n_z) for D, v, sigma_a, nu_sigma_f (physical, scale 1) and
        chi_prompt; (G, G, n_x, n_z) for scatter; (G, n_x, n_z) for D_z, the
        axial D of anisotropic media (card TASK-20261201-01 R4b2-0; D is then
        the transverse D). ValueError for a uniform medium (group_values),
        another key, or D_z on an isotropic system."""
        if not self.per_cell:
            raise ValueError('System2D.cell_values: the system has a uniform medium (read it '
                             'with group_values)')
        if key not in CELL_MEDIA_KEYS:
            raise ValueError(f'cell_values: key must be one of {CELL_MEDIA_KEYS}, got {key!r}')
        if key not in self._p:
            raise ValueError(f"cell_values('{key}'): the per-cell media are isotropic (no D_z "
                             f'given; {ANISO_CARD}); D is the diffusion coefficient in every '
                             'direction')
        return np.array(self._p[key], dtype=float)

    def index(self, f: int, i: int, k: int) -> int:
        """Global index of field f (group f, or family f - G), column i,
        axial cell k."""
        return (i*(self.G+self.C)+f)*self.nz+k

    def unpack(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(phi (G, n_x, n_z), C (C, n_x, n_z)) of a state vector."""
        x = np.asarray(x)
        X = x.reshape(self.nx, self.G+self.C, self.nz)
        return (np.ascontiguousarray(X[:, :self.G, :].transpose(1, 0, 2)),
                np.ascontiguousarray(X[:, self.G:, :].transpose(1, 0, 2)))

    def pack(self, phi, c=None) -> np.ndarray:
        """The state vector of phi (G, n_x, n_z) and c (C, n_x, n_z) (zero
        when None)."""
        phi = np.asarray(phi)
        dt = np.result_type(phi.dtype, float) if c is None else \
            np.result_type(phi.dtype, np.asarray(c).dtype, float)
        X = np.zeros((self.nx, self.G+self.C, self.nz), dtype=dt)
        X[:, :self.G, :] = phi.transpose(1, 0, 2)
        if c is not None:
            X[:, self.G:, :] = np.asarray(c).transpose(1, 0, 2)
        return X.ravel()

    def removal_block(self, *, order: int = 0) -> sp.csc_matrix:
        """A0: the real steady block without fission (nu_sigma_f = 0).
        order (keyword-only; card TASK-20261202-07 F3a): the azimuthal order
        m >= 0 of an r-z system, as block: m >= 1 adds D_g m^2/c_i^2 on the
        flux diagonal, and a 'mixed' inlet (the mixed part of a 'plenum' one)
        couples order 0 only; order 0 returns the cached matrix as before."""
        m = _order(self.grid, order)
        if m:
            key = ('A0', m)
            if key not in self._cache:
                zero = (np.zeros(self._p['nu_sigma_f'].shape) if self.per_cell
                        else np.zeros(self.G))
                A = _assemble(self.grid, self._p, self.precursors, self.profile, self.inlet,
                              self.loop_time_s, self.return_fraction, self.faces_x,
                              self.faces_z, zero, 0.0, order=m, plenum=self.plenum)
                self._cache[key] = _real_block(A, 'A0')
            return self._cache[key]
        if 'A0' not in self._cache:
            zero = np.zeros(self._p['nu_sigma_f'].shape) if self.per_cell else np.zeros(self.G)
            A = _assemble(self.grid, self._p, self.precursors, self.profile, self.inlet,
                          self.loop_time_s, self.return_fraction, self.faces_x,
                          self.faces_z, zero, 0.0, plenum=self.plenum)
            self._cache['A0'] = _real_block(A, 'A0')
        return self._cache['A0']

    def fission_block(self) -> sp.csc_matrix:
        """F >= 0 at the physical nu_sigma_f (scale 1)."""
        if 'F' not in self._cache:
            self._cache['F'] = _fission(self.grid, self._p, self.precursors,
                                        self._p['nu_sigma_f'])
        return self._cache['F']

    def steady_block(self, scale: float | None = None) -> sp.csc_matrix:
        """A(f) = A0 - f F (default f = nu_scale)."""
        f = self.nu_scale if scale is None else float(scale)
        return sp.csc_matrix(self.removal_block()-f*self.fission_block())

    def block(self, omega: float = 0.0, *, inlet_gain=None, order: int = 0) -> sp.csc_matrix:
        """The 2-D block at omega with nu_sigma_f = s nu_sigma_f, assembled
        from per-column ``coupled_block_arrays`` (complex). inlet_gain (P7b,
        test keyword of G7b.3/G7c.7): None (default: h_c = r exp(-(lambda_c
        + i omega) tau)) or a complex gain, one for every family or one per
        family, replacing h_c of a 'mixed' inlet (ValueError for another
        inlet). order (P7c): the azimuthal order m >= 0 of an r-z system
        (the term -D m^2/c_i^2; a mixed inlet couples m = 0 only, so
        inlet_gain acts on m = 0 only); 0 in x-z. A 'plenum' inlet (card
        TASK-20261202-07 C2a): the bypass part at every order, the mixed part
        on m = 0 only; inlet_gain refused."""
        return _assemble(self.grid, self._p, self.precursors, self.profile, self.inlet,
                         self.loop_time_s, self.return_fraction, self.faces_x,
                         self.faces_z, self.critical_nu_sigma_f, float(omega),
                         _inlet_gain(self, inlet_gain), _order(self.grid, order),
                         plenum=self.plenum)

    def production(self, phi) -> float:
        """sum_g sum_cells s nu_sigma_f,g phi_g V (per unit length in y; per
        cell for per-cell media: sum_g sum(s nu_sigma_f,g,i,k phi_g V))."""
        phi = np.asarray(phi)
        V = self.grid.volumes()
        nsf = self.critical_nu_sigma_f
        if self.per_cell:
            return float(sum(np.sum(nsf[g]*phi[g]*V) for g in range(self.G)))
        return float(sum(nsf[g]*np.sum(phi[g]*V) for g in range(self.G)))

    def mixed_weights(self) -> np.ndarray:
        return mixed_weights(self.grid, self.profile)

    def describe(self) -> dict:
        med = None if self.medium is None else {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.medium.items()}
        ev = None if self.eigenvalues is None else [
            dict(re=float(np.real(v)), im=float(np.imag(v))) for v in self.eigenvalues]
        loop = self.loop_time_s
        if isinstance(loop, np.ndarray):
            loop = loop.tolist()
        out = dict(
            name=self.name, grid=self.grid.describe(), groups=self.G,
            precursor_families=self.C, unknowns=self.n_unknowns,
            unknown_order='(column i, field f, axial cell k) -> (i (G + C) + f) n_z + k',
            faces=dict(x=list(self.faces_x), z=list(self.faces_z)),
            profile_cm_s=self.profile.tolist(),
            profile_note="one salt speed per column; the medium's u is not used",
            inlet=self.inlet, loop_time_s=loop,
            return_fraction=None if self.inlet == 'open' else self.return_fraction,
            mixed_weights=(self.mixed_weights().tolist() if self.inlet in ('mixed', 'plenum')
                           else None),
            medium=med, precursors=[dict(p) for p in self.precursors],
            nu_sigma_f_scale=self.nu_scale,
            criticality=('supplied nu_scale (no eigen-solve)' if self.k1 is None else
                         's = 1/k1, k1 the dominant eigenvalue of A0^-1 F '
                         f'(scipy.sparse.linalg.eigs, k = {EIGS_K}, which LM, tol '
                         f'{EIGS_TOL:g}, maxiter {EIGS_MAXITER}, v0 ones; splu '
                         f'{PERMC_SPEC}); sigma_a held, nu_sigma_f scaled'),
            k1=None if self.k1 is None else dict(re=float(np.real(self.k1)),
                                                  im=float(np.imag(self.k1))),
            eigenvalues=ev, k_ratio=self.k_ratio,
            eigvec_imag_rel=self.eigvec_imag_rel, lu_fill_A0=self.lu_fill,
            phi0_normalization=None if self.phi0 is None else PHI0_NORMALIZATION,
            min_flux_over_max=(None if self.phi0 is None else
                               float(self.phi0.min()/self.phi0.max())),
            verified_band_rad_s=list(self.verified_band_rad_s),
            transverse=('flowing.leakage form per unit volume: harmonic-mean D_f A_f/'
                        '(c_(i+1) - c_i)/V_i, zero flux 2 D_b A_b/(dx_b V_b); flux rows only' +
                        ('; r-z: axis face area 0, order m adds D m^2/c_i^2 (c_i the midpoint), '
                         "a 'mixed' inlet couples order 0 only" if self.grid.geometry == 'rz' else '') +
                        (FACE_K_CLAUSE if _series_face_count(self.grid, self._p) else '')),
            **({'axial': AXIAL_K_CLAUSE} if _axial_series_face_count(self.grid, self._p)
               else {}),
            response='static; no feedback')
        if self.per_cell:
            out['per_cell'] = True
            out['cells'] = {k: dict(shape=list(self._p[k].shape),
                                    sha256=noise_sim._sha256_array(self._p[k]),
                                    min=float(self._p[k].min()), max=float(self._p[k].max()))
                            for k in CELL_MEDIA_KEYS if k in self._p}
            out['cells_note'] = ('per-cell media (G, n_x, n_z), scatter (G, G, n_x, n_z); '
                                 'nu_sigma_f physical (scale 1); sha256 of the little-endian '
                                 'float64 C-order bytes; transverse coupling per axial row '
                                 'with that row\'s D_g over the columns, the face column\'s D '
                                 'at a zero-flux face; order term D_g,i,k m^2/c_i^2')
            out['card'] = CELLS_CARD
        if self.inlet == 'plenum':    # card TASK-20261202-07 C2a; other records unchanged
            out['plenum'] = dict(
                self.plenum, card=PLENUM_CARD,
                model=('C_in,i = r exp(-a tau) [f_b exp(-a tau_b) C_out,i + (1 - f_b) T sum_j '
                       'w_j C_out,j], a = lambda + i omega, T = 1/(1 + a tau_m), w_j the mixed '
                       'weights; bypass per column at every order, mixed part on order 0 '
                       'only; the precursors decay in the tank (static state included)'))
        stag = self.stagnant_columns
        if stag:              # card TASK-20261202-07 F2; records of other systems unchanged
            out['stagnant_columns'] = list(stag)
            out['profile_note'] = (
                "one salt speed per column; the medium's u is not used; columns "
                f'{list(stag)} are stagnant (speed 0.0: precursor rows (lambda + i omega) C '
                '- sum_h beta_h s nu_sigma_f,h phi_h, no advection, no inlet, no loop; a '
                "channel loop time given there is ignored; 'mixed' weights u_j A_j are 0 "
                f'there; {STAGNANT_CARD})')
        if _recirculating(self._p):     # card TASK-20261202-07 F3b1; other records unchanged
            out.update(_recirculation_record(self))
        return out


RECIRC_RES_NOTE = ('advected_omega_res reads the column profile only: it does not bound the '
                   'recirculating or dispersed field (advected sources are refused on this '
                   'system)')


def _recirculation_record(sys2: System2D) -> dict:
    """The describe() entries 'recirculation' and 'precursor_diffusion', each
    only when given (card TASK-20261202-07 F3b1)."""
    out = {}
    psi, Dc = sys2._p.get('recirculation'), sys2._p.get('precursor_diffusion')
    if psi is not None:
        through = float(np.sum(sys2.profile*sys2.grid.transverse_volumes()))
        top = float(np.abs(psi).max())
        _, w, _ = _face_flow_arrays(sys2.grid, sys2.profile, psi)
        inner = w[:, 1:-1]
        out['recirculation'] = dict(
            card=RECIRC_CARD, sha256=noise_sim._sha256_array(psi), shape=list(psi.shape),
            max_abs_cm3_s_per_radian=top, through_flow_cm3_s_per_radian=through,
            kappa=(top/through if through > 0 else None),
            kappa_definition='max|psi_rec|/sum_i u_i V_i (both per radian)',
            reversed_axial_faces=int(np.count_nonzero(inner < 0)),
            interior_axial_faces=int(inner.size),
            formulas=('psi_rec at the corners (r_i, z_k); Q_r(i, k) = -(psi[i+1, k+1] - '
                      'psi[i+1, k]) outward through r_(i+1); w(i, k) = u_i + (psi[i+1, k] - '
                      'psi[i, k])/V_i upward through z_k, V_i = dr_i c_i; first-order upwind '
                      'on every interior face, boundary faces the profile\'s; precursor rows '
                      'of every family only'),
            advected_omega_res_note=RECIRC_RES_NOTE)
    if Dc is not None:
        out['precursor_diffusion'] = dict(
            card=RECIRC_CARD, sha256=noise_sim._sha256_array(Dc), shape=list(Dc.shape),
            min_cm2_s=float(Dc.min()), max_cm2_s=float(Dc.max()),
            rule=('-div(D_C grad C) on the precursor rows of every family; face conductance by '
                  'the transverse rule (harmonic mean over the centre distance; the series form '
                  'where both widths and D_C differ), 0 where either D_C is 0; order m adds '
                  'D_C m^2/c_i^2'),
            boundary='no dispersive flux through the axis, wall, inlet or outlet face',
            advected_omega_res_note=RECIRC_RES_NOTE)
    return out


def _criticality(sys2: System2D) -> dict:
    """The eigen-solve of 7D.4: (s, k1, eigenvalues, phi0, c0, imag, fill)."""
    t0 = time.perf_counter()
    A0 = sys2.removal_block()
    Fm = sys2.fission_block()
    N = A0.shape[0]
    if N <= EIGS_K+1:
        raise ValueError(f'fv2d criticality: the grid has {N} unknowns (n_x (G + C) '
                         f'n_z); the eigen-solve (ARPACK, k = {EIGS_K}) needs at least '
                         f'{EIGS_K+2}: refine the grid')
    t1 = time.perf_counter()
    lu = spla.splu(sp.csc_matrix(A0), permc_spec=PERMC_SPEC)
    t2 = time.perf_counter()
    op = spla.LinearOperator((N, N), matvec=lambda x: lu.solve(Fm@x), dtype=float)
    try:
        vals, vecs = spla.eigs(op, k=EIGS_K, which='LM', tol=EIGS_TOL,
                               maxiter=EIGS_MAXITER, v0=np.ones(N))
    except spla.ArpackNoConvergence as exc:
        raise ValueError(f'fv2d criticality: ARPACK did not converge ({exc})') from None
    t3 = time.perf_counter()
    order = np.argsort(-np.abs(vals), kind='stable')
    vals = vals[order]
    k1 = complex(vals[0])
    if not (np.isfinite(k1.real) and k1.real > 0):
        raise ValueError(f'fv2d criticality: dominant eigenvalue {k1} is not positive')
    if abs(k1.imag) > IMAG_RTOL*k1.real:
        raise ValueError(f'fv2d criticality: dominant eigenvalue {k1} has |Im k1| > '
                         f'{IMAG_RTOL:g} k1')
    x = np.asarray(vecs[:, order[0]])
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    flux_idx = (np.arange(nx)[:, None, None]*(G+C)*nz+np.arange(G)[None, :, None]*nz
                + np.arange(nz)[None, None, :]).ravel()
    j = int(flux_idx[np.argmax(np.abs(x[flux_idx]))])
    x = x/x[j]
    imag_rel = float(np.abs(x.imag).max()/np.abs(x.real).max())
    xr = np.ascontiguousarray(x.real)
    s = 1.0/k1.real
    if not np.all(xr[flux_idx] > 0):
        raise ValueError('fv2d criticality: the dominant eigenvector is not positive in '
                         f'every flux cell (min/max {xr[flux_idx].min()/xr[flux_idx].max():.3e})')
    return dict(s=s, k1=k1, vals=vals, x=xr, imag_rel=imag_rel,
                fill=int(lu.L.nnz+lu.U.nnz),
                timing=dict(assemble_s=t1-t0, lu_s=t2-t1, eigs_s=t3-t2))


def system_2d(grid: Grid2D, profile, inlet: str, medium: dict | None = None,
              precursors: list[dict] | None = None, *, cells: dict | None = None,
              loop_time_s=None, return_fraction: float = 1.0,
              faces_x=('zero_flux', 'zero_flux'), faces_z=('zero_flux', 'zero_flux'),
              nu_scale: float | None = None, verified_band_rad_s,
              name: str | None = None, plenum: dict | None = None, recirculation=None,
              precursor_diffusion=None) -> System2D:
    """The static critical 2-D system (7D.1-7D.5).

    grid: ``Grid2D`` ('xz'); profile: the salt speed u_i > 0 (cm/s), one
    per column or a scalar (uniform; with cells=, exactly 0.0 marks a
    stagnant column, card TASK-20261202-07 F2, "Stagnant columns and ring
    media" of the module docstring); inlet: 'open' | 'channel' (loop_time_s
    a scalar or one per column, return_fraction r) | 'mixed' (one
    loop_time_s and r; flow-weighted outlet average); medium: a uniform
    ``flowing`` medium dict (its u unused; a D_z key refused), or cells:
    per-cell media (card TASK-20261201-01 R4b1; exactly one of the two; the
    keys and rules of the module docstring, "Per-cell media"; an optional
    axial D_z, "Anisotropic D", R4b2-0); precursors: ``flowing``
    families (required); faces_x: (x = 0, x = W), faces_z: (z = 0, z = H), each
    'zero_flux' (default) or 'reflecting'; nu_scale: None (eigen-solve) or a
    supplied s (no eigen-solve, phi0 None); verified_band_rad_s: (lo, hi)
    rad/s, carried for the noise solves. inlet 'plenum' (card
    TASK-20261202-07 C2a): one loop_time_s and r with plenum=dict(f_b=,
    tau_b=, tau_m=) (required for that inlet, refused for the others; the
    model of the module docstring, "Plenum inlet and column fields").
    recirculation: None or the corner stream function psi_rec (n_r + 1, n_z +
    1), cm^3/s per radian; precursor_diffusion: None, a scalar or (n_r, n_z)
    D_C, cm^2/s (card TASK-20261202-07 F3b1; r-z only; the rules of the module
    docstring, "Recirculating salt flow and precursor dispersion")."""
    if not isinstance(grid, Grid2D):
        raise ValueError('grid must be a Grid2D (grid_xz, grid_rz)')
    if isinstance(medium, noise_sim.CellSystem) or isinstance(cells, noise_sim.CellSystem):
        raise ValueError('medium must be a flowing medium dict, not a noise_sim.CellSystem (a '
                         f'1-D per-cell system; {CELLS_CARD}): give 2-D per-cell media as '
                         'cells=')
    if (medium is None) == (cells is None):
        raise ValueError('system_2d takes exactly one of medium (a uniform flowing medium '
                         f'dict) and cells (per-cell media; {CELLS_CARD}); got '
                         + ('neither' if medium is None else 'both'))
    if medium is not None:
        if not isinstance(medium, dict):
            raise ValueError('medium must be a flowing medium dict')
        if 'D_z' in medium:
            raise ValueError(f'medium: the key D_z (an axial D) is offered for per-cell media '
                             f'only ({ANISO_CARD}); pass the anisotropic medium as cells= '
                             '(broadcast per-cell arrays with D the transverse and D_z the '
                             'axial D)')
        p = flowing._group_arrays(medium)
    else:
        p = _cell_media(cells, grid)
    if precursors is None:
        raise ValueError('precursors must be a list of flowing precursor families (an empty '
                         'list for none)')
    precursors = [dict(q) for q in precursors]
    check_precursors(precursors)
    u = _profile(profile, grid.nx, stagnant=cells is not None)
    tau, r = _loop(inlet, loop_time_s, return_fraction, grid.nx)
    pl = _plenum(inlet, plenum)
    if inlet != 'open' and not np.any(u > 0):
        raise ValueError(f'every column is stagnant (profile 0.0; {STAGNANT_CARD}): the inlet '
                         f"must be 'open', a {inlet!r} inlet needs at least one flowing "
                         'column')
    fx = _faces(faces_x, 'faces_x')
    fz = _faces(faces_z, 'faces_z')
    if grid.geometry == 'rz' and fx[0] != 'zero_flux':
        raise ValueError("r-z: the low transverse face is the axis (area 0); faces_x[0] "
                         "must be the default 'zero_flux' (it has no effect)")
    if recirculation is not None or precursor_diffusion is not None:
        if grid.geometry != 'rz':
            raise ValueError('recirculation and precursor_diffusion take an r-z system '
                             f'(grid_rz), not {grid.geometry!r} ({RECIRC_CARD})')
        opt = {}
        if recirculation is not None:
            opt['recirculation'] = _recirculation(recirculation, grid, u)
        if precursor_diffusion is not None:
            opt['precursor_diffusion'] = _precursor_diffusion(precursor_diffusion, grid, u)
        opt['precursor_increment'] = _precursor_increment(
            grid, u, opt.get('recirculation'), opt.get('precursor_diffusion'), p['G'],
            len(precursors))
        p = dict(p, **opt)
    band = spectra._band(verified_band_rad_s, 'verified_band_rad_s')
    if nu_scale is not None:
        s = modal._positive(nu_scale, 'nu_scale')
    else:
        s = 1.0
    sys2 = System2D(grid, None if medium is None else dict(medium), precursors, u, inlet, tau,
                    r, fx, fz, s, band, name=name, plenum=pl, _p=p)
    if nu_scale is not None:
        return sys2
    if not np.any(p['nu_sigma_f'] > 0):
        raise ValueError('fv2d criticality: nu_sigma_f is zero in every group')
    crit = _criticality(sys2)
    s = crit['s']
    object.__setattr__(sys2, 'nu_scale', s)
    phi, c = sys2.unpack(crit['x'])
    P = sys2.production(phi)
    phi = phi/P
    c = c/P
    phi.setflags(write=False)
    c.setflags(write=False)
    object.__setattr__(sys2, 'phi0', phi)
    object.__setattr__(sys2, 'c0', c)
    object.__setattr__(sys2, 'k1', crit['k1'])
    vals = np.asarray(crit['vals'])
    vals.setflags(write=False)
    object.__setattr__(sys2, 'eigenvalues', vals)
    object.__setattr__(sys2, 'eigvec_imag_rel', crit['imag_rel'])
    object.__setattr__(sys2, 'lu_fill', crit['fill'])
    object.__setattr__(sys2, 'timing_s', crit['timing'])
    return sys2


def eigen_residual(sys2: System2D) -> float:
    """||(A0 - s F) x||_inf/(||A0||_inf ||x||_inf), x the normalized
    critical state (phi0 and c0)."""
    if sys2.phi0 is None:
        raise ValueError('the system has no critical state (supplied nu_scale)')
    x = sys2.pack(sys2.phi0, sys2.c0)
    A0 = sys2.removal_block()
    res = A0@x-sys2.nu_scale*(sys2.fission_block()@x)
    return float(np.abs(res).max()/(spla.norm(A0, np.inf)*np.abs(x).max()))


def _require_rz_system(sys2, what: str) -> None:
    if not isinstance(sys2, System2D):
        raise ValueError(f'{what}: the system must be an fv2d System2D')
    if sys2.grid.geometry != 'rz':
        raise ValueError(f'{what} takes an r-z system (grid_rz; {RECIRC_CARD})')


def face_flows(sys2: System2D) -> dict:
    """The salt flows through the cell faces of an r-z system per radian (card
    TASK-20261202-07 F3b1): q_r (n_r - 1, n_z), the outward flow (cm^3/s)
    through the interior radial faces r_(i+1); w_z and w0_z (n_r, n_z + 1),
    the axial face speeds (cm/s, upward) with and without the recirculation;
    divergence (n_r, n_z), the net outflow of each cell V_i (w_z[i, k+1] -
    w_z[i, k]) + q_r[i, k] - q_r[i-1, k] (0 to roundoff). Without
    recirculation q_r is 0 and w_z = w0_z."""
    _require_rz_system(sys2, 'face_flows')
    q_r, w, w0 = _face_flow_arrays(sys2.grid, sys2.profile, sys2._p.get('recirculation'))
    V = sys2.grid.transverse_volumes()[:, None]
    div = V*(w[:, 1:]-w[:, :-1])
    div[:-1] += q_r
    div[1:] -= q_r
    return dict(q_r=q_r, w_z=w, w0_z=w0, divergence=div)


def recirculation_block(sys2: System2D, *, order: int = 0) -> sp.csc_matrix:
    """Delta A at azimuthal order m (real (N, N) csc; card TASK-20261202-07
    F3b1): what recirculation and precursor_diffusion add to the precursor
    rows of System2D.block and removal_block, the dispersion's D_C m^2/c_i^2
    included for m >= 1 (the flux rows' order term is not part of it). Empty
    on a system without the options."""
    _require_rz_system(sys2, 'recirculation_block')
    m = _order(sys2.grid, order)
    N = sys2.n_unknowns
    dA = sys2._p.get('precursor_increment')
    out = sp.csc_matrix((N, N)) if dA is None else dA.copy()
    if m and 'precursor_diffusion' in sys2._p:
        q = _order_diagonal(sys2.grid, sys2._p, sys2.C, m).reshape(sys2.nx, sys2.G+sys2.C, sys2.nz)
        q[:, :sys2.G, :] = 0.0
        out = sp.csc_matrix(out+sp.diags(q.ravel(), 0, shape=(N, N), format='csc'))
        out.sum_duplicates()
        out.sort_indices()
    return out


# ---------------------------------------------------------------------------
# static readings
# ---------------------------------------------------------------------------

INCREMENT_KEYS = ('sigma_a', 'nu_sigma_f', 'scatter')
F3A_CARD = 'card TASK-20261202-07 F3a'


def increment_blocks(sys2: System2D, increment: dict) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """(dA0, dF): the change of removal_block() and of fission_block()
    (scale 1) for a per-cell increment of the media (card TASK-20261202-07
    F3a), real sparse (N, N) csc matrices, both geometries. increment: a
    dict with keys among sigma_a, nu_sigma_f (G, n_x, n_z) and scatter (G,
    G, n_x, n_z) scatter[to, from] (finite real values of either sign;
    exact shapes; any other key refused: D, D_z, v and chi_prompt are not
    increments here). dA0 holds +d sigma_a,g + d out-scatter_g on the flux
    diagonal (flowing._cell_outscatter, the blocks' out-scatter) and
    -d scatter[g, h] at (g, h) of each cell; dF is _fission_cells (the
    blocks' prompt-fission formula, NRH 2) at d nu_sigma_f with each cell's
    own chi_prompt and the families' beta of the fissioning group. Zero
    entries are dropped. Both are linear in the increment, so dA0 =
    removal_block(ref + inc) - removal_block(ref) and dF = fission_block(ref
    + inc) - fission_block(ref) up to roundoff."""
    if not isinstance(sys2, System2D):
        raise ValueError('increment_blocks: the system must be an fv2d System2D')
    if not isinstance(increment, dict):
        raise ValueError(f'increment must be a dict with keys among {INCREMENT_KEYS} '
                         f'({F3A_CARD})')
    unknown = sorted(str(k) for k in increment if k not in INCREMENT_KEYS)
    if unknown:
        raise ValueError(f'increment: unknown key(s) {unknown}; the keys are {INCREMENT_KEYS} '
                         f'(D, D_z, v and chi_prompt are not increments; {F3A_CARD})')
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    F = G+C
    N = nx*F*nz

    def arr(key: str, shape: tuple):
        if increment.get(key) is None:
            return None
        val = increment[key]
        if spectra._holds_bool(val):
            raise ValueError(f'increment {key} must be a real array ({F3A_CARD})')
        a = np.asarray(val)
        if np.iscomplexobj(a) or a.dtype == object:
            raise ValueError(f'increment {key} must be a real array ({F3A_CARD})')
        try:
            a = np.array(a, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f'increment {key} must be a real array ({F3A_CARD})') from None
        if a.shape != shape:
            raise ValueError(f'increment {key} must have shape {shape}, got {a.shape} '
                             f'({F3A_CARD})')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'increment {key} must be finite ({F3A_CARD})')
        return a

    dsa = arr('sigma_a', (G, nx, nz))
    dnsf = arr('nu_sigma_f', (G, nx, nz))
    dS = arr('scatter', (G, G, nx, nz))
    kk = np.arange(nz)
    rows, cols, vals = [], [], []
    outsc = None
    if dS is not None:
        outsc = flowing._cell_outscatter(dS.reshape(G, G, nx*nz), G, nx*nz).reshape(G, nx, nz)
    if dsa is not None or dS is not None:
        for i in range(nx):
            for g in range(G):
                idx = (i*F+g)*nz+kk
                d = np.zeros(nz)
                if dsa is not None:
                    d = d+dsa[g, i, :]
                if outsc is not None:
                    d = d+outsc[g, i, :]
                rows.append(idx)
                cols.append(idx)
                vals.append(d)
                if dS is None:
                    continue
                for h in range(G):
                    if h != g:
                        rows.append(idx)
                        cols.append((i*F+h)*nz+kk)
                        vals.append(-dS[g, h, i, :])
    if rows:
        dA0 = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(N, N))
    else:
        dA0 = sp.csc_matrix((N, N))
    dA0.sum_duplicates()
    dA0.eliminate_zeros()
    dA0.sort_indices()
    if dnsf is None:
        return dA0, sp.csc_matrix((N, N))
    betas, _ = flowing._precursor_arrays(sys2.precursors, G)
    births = [float(betas[:, h].sum()) for h in range(G)]
    chi = sys2._p['chi_prompt']
    if not sys2.per_cell:
        chi = np.broadcast_to(np.asarray(chi, dtype=float)[:, None, None], (G, nx, nz))
    q = dict(G=G, chi_prompt=chi, nu_sigma_f=dnsf)
    return dA0, _fission_cells(sys2.grid, q, betas, births, dnsf, C)


def _require_xz(sys2: System2D, what: str) -> None:
    if sys2.grid.geometry != 'xz':
        raise ValueError(f'{what} takes an x-z system (modal Sources and detectors); for the '
                         'r-z geometry use rz_static_readings, rz_kernel, rz_propagating_kernel')


def _refuse_per_cell(sys2: System2D, what: str) -> None:
    """ValueError naming CELLS_CARD for a per-cell system (the paths that
    read a uniform medium or a uniform column view)."""
    if isinstance(sys2, System2D) and sys2.per_cell:
        raise ValueError(f'{what} does not support per-cell media (fv2d.system_2d(cells=...); '
                         f'{CELLS_CARD}): it reads a uniform medium. Per-cell systems take '
                         'system_2d, solve, kernel, element_kernels, rz_kernel, '
                         'rz_detector_rows, rz_shape_forcing, rz_element_kernels, '
                         'static_readings, rz_static_readings, importance, '
                         'block_velocity_derivative and column_view')


def _require_state(sys2: System2D) -> None:
    if sys2.phi0 is None:
        raise ValueError('the system has no critical state (supplied nu_scale)')


def face_current(sys2: System2D, face: str) -> np.ndarray:
    """(G, n_z) static outward current density 2 D_g phi0_g,b/dx_b of the
    face column b on x = 0 ('left') or x = W ('right'); zero-flux face
    only."""
    _require_state(sys2)
    if face not in modal.FACES:
        raise ValueError(f'face must be one of {modal.FACES}, got {face!r}')
    if sys2.grid.geometry == 'rz' and face == 'left':
        raise ValueError("r-z: the low face is the axis; the wall current is face 'right'")
    side = 0 if face == 'left' else 1
    if sys2.faces_x[side] != 'zero_flux':
        raise ValueError(f'face {face!r} is {sys2.faces_x[side]!r}: the outward current '
                         'is read on a zero_flux face only')
    b = 0 if face == 'left' else sys2.nx-1
    dx = float(sys2.grid.x_mesh.cell_widths[b])
    D = sys2._p['D'][:, b, :] if sys2.per_cell else sys2._p['D']     # R4b1: D_g,b,k
    return np.array([2.0*D[g]*sys2.phi0[g, b, :]/dx for g in range(sys2.G)])


def _column_weights(sys2: System2D, transverse: modal.Transverse) -> np.ndarray:
    """(n_x,) transverse functional over the columns: point = the column
    holding x (noise_sim's containing-cell rule), window = overlap-weighted
    mean, uniform = width average."""
    xm = sys2.grid.x_mesh
    transverse.check(sys2.grid.width_cm)
    if transverse.kind == 'point':
        d = noise_sim.Detector('transverse', 'point', x_cm=transverse.x_cm)
        e = np.zeros(sys2.nx)
        e[d.cell(xm)] = 1.0
        return e
    if transverse.kind == 'window':
        ov = noise_sim._overlap(xm, transverse.x_lo_cm, transverse.x_hi_cm)
        if not ov.sum() > 0:
            raise ValueError('transverse window covers no column')
        return ov/ov.sum()
    v = xm.cell_widths
    return v/v.sum()


def static_readings(sys2: System2D, detectors) -> np.ndarray:
    """y0 (D,): each modal detector's reading of phi0 (absolute, no
    electronics). InCoreDetector: sum_g w_g sum_(i,k) t_i a_k phi0_g[i, k]
    (t the column weights, a the axial noise_sim functional); PatchDetector:
    sum_g w_g sum_k ov_k 2 D_g phi0_g[b, k]/dx_b (ov the cell overlap with
    [z_lo, z_hi]; per unit length in y)."""
    _require_state(sys2)
    if sys2.grid.geometry == 'rz':
        return rz_static_readings(sys2, detectors)
    detectors = modal._check_detectors(detectors)
    zm = sys2.grid.z_mesh
    out = np.empty(len(detectors))
    for n, d in enumerate(detectors):
        w = d.group_weights(sys2.G)
        if isinstance(d, modal.PatchDetector):
            J = face_current(sys2, d.face)
            noise_sim._check_window(d.z_lo_cm, d.z_hi_cm, zm.length, 'patch')
            ov = noise_sim._overlap(zm, d.z_lo_cm, d.z_hi_cm)
            out[n] = float(sum(w[g]*np.sum(ov*J[g]) for g in np.flatnonzero(w)))
        else:
            t = _column_weights(sys2, d.transverse)
            a = noise_field._spatial_weights(d.axial, zm)
            out[n] = float(sum(w[g]*(t@sys2.phi0[g]@a) for g in np.flatnonzero(w)))
    return out


def describe(sys2: System2D) -> dict:
    """``System2D.describe``."""
    return sys2.describe()


# ---------------------------------------------------------------------------
# P7b: noise responses (7D.6)
# ---------------------------------------------------------------------------

def _inlet_gain(sys2: System2D, inlet_gain):
    """None, or (C,) complex gains replacing h_c of a 'mixed' inlet."""
    if inlet_gain is None:
        return None
    if sys2.inlet == 'plenum':
        raise ValueError(f"inlet_gain is refused with a 'plenum' inlet ({PLENUM_CARD}): it "
                         "replaces the gain of a 'mixed' inlet only")
    if sys2.inlet != 'mixed':
        raise ValueError(f"inlet_gain replaces the gain of a 'mixed' inlet; this system's "
                         f"inlet is {sys2.inlet!r}")
    C = sys2.C
    if C == 0:
        raise ValueError('inlet_gain: the system has no precursor family')
    if spectra._holds_bool(inlet_gain):
        raise ValueError('inlet_gain must be a finite complex number or one per family')
    try:
        a = np.asarray(inlet_gain, dtype=complex)
    except (TypeError, ValueError):
        raise ValueError('inlet_gain must be a finite complex number or one per '
                         'family') from None
    if a.ndim == 0:
        a = np.full(C, complex(a))
    if a.shape != (C,) or not np.all(np.isfinite(a)):
        raise ValueError(f'inlet_gain must be one finite complex gain or one per family '
                         f'({C}), got shape {a.shape}')
    return a


def _check_noise_omega(omega) -> float:
    return noise_sim._check_omega(omega)


def _views(sys2: System2D) -> list:
    """Per-column 1-D views (noise_sim.NoiseSystem, flowing): the column's
    salt speed u_i, the physical sigma_a, s nu_sigma_f, the column's phi0
    (zeros without a critical state); used only for the local term
    forcings (noise_sim.Term.forcing, noise_field.RemovalTerm.forcing) and
    the 1-D covariance factors. Their loop is never used. Per-cell media
    (card TASK-20261201-01 R4b1): _CellColumn views (the column's arrays at
    s nu_sigma_f, its salt speed and phi0), for the term forcings
    (_cell_forcing) and advected_omega_res only."""
    if 'views' not in sys2._cache and sys2.per_cell:
        nsf = sys2.critical_nu_sigma_f
        out = []
        for i in range(sys2.nx):
            arrays = _cell_column(sys2._p, nsf, i)
            for a in arrays.values():
                a.setflags(write=False)
            phi = (np.zeros((sys2.G, sys2.nz)) if sys2.phi0 is None
                   else np.ascontiguousarray(sys2.phi0[:, i, :]))
            out.append(_CellColumn(sys2.grid.z_mesh, float(sys2.profile[i]),
                                   list(sys2.precursors), phi, arrays))
        sys2._cache['views'] = out
    if 'views' not in sys2._cache:
        G = sys2.G
        nsf = modal._medium_value(sys2.critical_nu_sigma_f, G)
        out = []
        for i in range(sys2.nx):
            med = dict(sys2.medium, u=float(sys2.profile[i]), nu_sigma_f=nsf)
            phi = (np.zeros((G, sys2.nz)) if sys2.phi0 is None
                   else np.ascontiguousarray(sys2.phi0[:, i, :]))
            out.append(noise_sim.NoiseSystem('flowing', sys2.grid.z_mesh, med,
                                             list(sys2.precursors), phi,
                                             sys2.verified_band_rad_s, None, 1.0,
                                             name=sys2.name, faces=sys2.faces_z))
        sys2._cache['views'] = out
    return sys2._cache['views']


@dataclass(frozen=True, eq=False)
class _CellColumn:
    """Column i of a per-cell system (card TASK-20261201-01 R4b1), the
    internal view of the term forcings: mesh (the axial mesh), u (the
    column's salt speed), precursors, phi0 (G, n_z) and arrays (D, v,
    sigma_a, nu_sigma_f = s nu_sigma_f, chi_prompt (G, n_z), scatter
    (G, G, n_z)). Unlike noise_sim.CellSystem it accepts a column without
    fission (a reflector column)."""
    mesh: Mesh1D
    u: float
    precursors: list
    phi0: np.ndarray
    arrays: dict
    kind = 'flowing'

    @property
    def G(self) -> int:
        return self.phi0.shape[0]

    @property
    def n(self) -> int:
        return self.mesh.n_cells

    @property
    def C(self) -> int:
        return len(self.precursors)

    @property
    def chi_prompt(self) -> np.ndarray:
        return self.arrays['chi_prompt']


def _check_relative_cells(sys2: System2D, term) -> None:
    """Per-cell media: a relative amplitude of a group whose coefficient
    (sigma_a, nu_sigma_f; scatter[g, h] of a removal term) is 0 in every
    cell of the system is a ValueError (use 1/cm); a column where it is 0
    gets no forcing."""
    p = sys2._p
    if isinstance(term, noise_field.RemovalTerm):
        g, h = term.to_group, term.from_group
        if g >= sys2.G or h >= sys2.G:
            raise ValueError(f'removal term ({g} <- {h}): group out of range for G = {sys2.G}')
        if term.unit == noise_sim.RELATIVE and not np.any(p['scatter'][g, h] != 0):
            raise ValueError(f'relative removal amplitude ({g} <- {h}): scatter[{g}, {h}] is 0 '
                             'in every cell of the system (use 1/cm)')
        return
    if term.kind == 'source' or term.unit != noise_sim.RELATIVE:
        return
    key = 'sigma_a' if term.kind == 'absorption' else 'nu_sigma_f'
    w = noise_sim._weights(term.groups, sys2.G, f'{term.kind} term')
    zero = [int(g) for g in np.flatnonzero(w) if not np.any(p[key][g] != 0)]
    if zero:
        raise ValueError(f'relative {term.kind} amplitude of group(s) {zero}: {key} is 0 in '
                         'every cell of the system there (use 1/cm)')


def _cell_forcing(term, view: _CellColumn, omega: float):
    """(b_n (G, n_z), b_C (C, n_z) or None) of one term on a per-cell
    column view (card TASK-20261201-01 R4b1): noise_sim.Term as
    Term._forcing_cells (a relative amplitude scales each cell by its own
    sigma_a or s nu_sigma_f; noise_sim._absorption_cells,
    _fission_forcing_cells with the column's chi_prompt), without that
    method's per-column zero test (_check_relative_cells judges the whole
    system); noise_field.RemovalTerm with delta_i = coefficient
    scatter[g, h, i] (relative) or coefficient (1/cm): b_h = -delta phi0_h,
    b_g = +delta phi0_h."""
    G, n = view.G, view.n
    if isinstance(term, noise_field.RemovalTerm):
        g, h = term.to_group, term.from_group
        if term.unit == noise_sim.RELATIVE:
            d = term.coefficient*view.arrays['scatter'][g, h]
        else:
            d = term.coefficient
        b = np.zeros((G, n), dtype=complex)
        ph = view.phi0[h]
        b[h] = -d*ph
        b[g] = d*ph
        return b, None
    w = noise_sim._weights(term.groups, G, f'{term.kind} term')
    shape = term.shape.cell_values(view, omega)
    if term.kind == 'source':
        b = np.zeros((G, n), dtype=complex)
        for g in np.flatnonzero(w):
            b[g] = term.coefficient*w[g]*shape
        return b, None
    key = 'sigma_a' if term.kind == 'absorption' else 'nu_sigma_f'
    scale = view.arrays[key] if term.unit == noise_sim.RELATIVE else np.ones((G, n))
    if term.kind == 'absorption':
        b = None
        for g in np.flatnonzero(w):
            t = noise_sim._absorption_cells(view.phi0, shape, term.coefficient*w[g]*scale[g],
                                            int(g))
            b = t if b is None else b+t
        return b, None
    delta = term.coefficient*w[:, None]*scale
    b_n, b_c = noise_sim._fission_forcing_cells(view.phi0, shape, delta, view.precursors,
                                                view.chi_prompt)
    return b_n, (b_c if view.C else None)


def transverse_weights(sys2: System2D, transverse: modal.Transverse) -> np.ndarray:
    """(n_x,) f_i, the cell mean over column i of a source's transverse
    shape f(x): window, the overlap fraction ov_i/dx_i (exact overlaps; 1
    for a column inside the window); uniform, 1; point, the transverse box
    1/dx_b in the column b = flowing.cell_index(x_mesh, x) (rule K1)."""
    _require_xz(sys2, 'transverse_weights')
    transverse = modal._check_transverse(transverse, 'transverse')
    xm = sys2.grid.x_mesh
    transverse.check(sys2.grid.width_cm)
    if transverse.kind == 'uniform':
        return np.ones(sys2.nx)
    if transverse.kind == 'point':
        f = np.zeros(sys2.nx)
        b = flowing.cell_index(xm, transverse.x_cm)
        f[b] = 1.0/float(xm.cell_widths[b])
        return f
    a, b = transverse.interval(sys2.grid.width_cm)
    return noise_sim._overlap(xm, a, b)/xm.cell_widths


def _refuse_advected_stagnant(sys2: System2D, term, f: np.ndarray) -> None:
    """ValueError (card TASK-20261202-07 F2) for a term with the advected
    axial shape that forces a stagnant column (f_i != 0 there): the pattern
    exp(-i omega z/u) is carried by the salt, and a stagnant column carries
    none."""
    stag = sys2.stagnant_columns
    if not stag or not (isinstance(term, noise_sim.Term) and term.shape.kind == 'advected'):
        return
    hit = [i for i in stag if f[i] != 0]
    if hit:
        raise ValueError(f'a term with the advected axial shape forces the stagnant column(s) '
                         f'{hit} ({STAGNANT_CARD}): an advected pattern is carried by the '
                         'salt, and a stagnant column carries none')


def _needs_state(term) -> bool:
    return not (isinstance(term, noise_sim.Term) and term.kind == 'source')


def _term_vector(sys2: System2D, term, z0, f: np.ndarray, w: float) -> np.ndarray:
    """(N,) the full-block forcing [b_n; b_C] of one term with the column
    weights f (n_x,) at omega w; z0: the axial box 1/dz_k in the cell
    containing z0 (rule K1) replaces the term's uniform shape."""
    if _needs_state(term) and sys2.phi0 is None:
        raise ValueError(f'a {term.kind} term needs the critical state phi0 (this system '
                         'has a supplied nu_scale and no phi0)')
    G, C, nz = sys2.G, sys2.C, sys2.nz
    F = G+C
    box = None if z0 is None else modal._axial_box(sys2.grid.z_mesh, z0)
    t = term
    if box is not None and isinstance(t, noise_sim.Term):
        t = replace(t, shape=noise_sim.explicit(box))
    if isinstance(t, noise_sim.Term) and t.shape.kind == 'advected':
        _refuse_recirculating(sys2, 'a term with the advected axial shape')
    views = _views(sys2)
    per_cell = sys2.per_cell
    if per_cell:
        _check_relative_cells(sys2, t)
        _refuse_advected_stagnant(sys2, t, f)
    X = np.zeros((sys2.nx, F, nz), dtype=complex)
    for i in np.flatnonzero(f):
        b_n, b_c = _cell_forcing(t, views[i], w) if per_cell else t.forcing(views[i], w)
        b_n = np.asarray(b_n)
        if box is not None and isinstance(t, noise_field.RemovalTerm):
            b_n = b_n*box[None, :]
        X[i, :G, :] = f[i]*b_n
        if b_c is not None and C:
            X[i, G:, :] = f[i]*np.asarray(b_c)
    return X.ravel()


def forcing(sys2: System2D, sources, omega: float) -> np.ndarray:
    """(N, S) the full-block right-hand sides of modal Sources at omega: per
    term, the column weights f_i (transverse_weights) times the term's 1-D
    forcing on column i's view (the column's phi0 and salt speed; a
    relative absorption refers to the physical sigma_a, a relative fission
    to s nu_sigma_f, a relative removal to scatter), summed over the
    source's terms; a point in z (z0_cm) is the axial box of unit strength
    (density 1/dz) in the cell containing z0."""
    _require_xz(sys2, 'forcing')
    w = float(omega)
    sources = modal._check_sources(sources)
    B = np.zeros((sys2.n_unknowns, len(sources)), dtype=complex)
    for j, s in enumerate(sources):
        f = transverse_weights(sys2, s.transverse)
        for t in s.terms:
            B[:, j] += _term_vector(sys2, t, s.z0_cm, f, w)
    return B


def _detector_row(sys2: System2D, d) -> np.ndarray:
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    w = d.group_weights(G)
    zm = sys2.grid.z_mesh
    R = np.zeros((nx, G+C, nz))
    if isinstance(d, modal.PatchDetector):
        side = 0 if d.face == 'left' else 1
        if sys2.faces_x[side] != 'zero_flux':
            raise ValueError(f'patch {d.name!r}: face {d.face!r} is {sys2.faces_x[side]!r}; '
                             'the outward current is read on a zero_flux face only')
        b = 0 if d.face == 'left' else nx-1
        dx = float(sys2.grid.x_mesh.cell_widths[b])
        noise_sim._check_window(d.z_lo_cm, d.z_hi_cm, zm.length, 'patch')
        ov = noise_sim._overlap(zm, d.z_lo_cm, d.z_hi_cm)
        D = sys2._p['D'][:, b, :] if sys2.per_cell else sys2._p['D']     # R4b1: D_g,b,k
        for g in np.flatnonzero(w):
            R[b, g, :] = w[g]*(2.0*D[g]/dx)*ov
        return R.ravel()
    t = _column_weights(sys2, d.transverse)
    a = noise_field._spatial_weights(d.axial, zm)
    for g in np.flatnonzero(w):
        R[:, g, :] = w[g]*np.outer(t, a)
    return R.ravel()


def detector_rows(sys2: System2D, detectors) -> np.ndarray:
    """(D, N) real rows r_d over the full state (zero on the precursor
    unknowns), y = r_d^T x: InCoreDetector, w_g t_i a_k (t the column
    weights of static_readings, a the axial noise_sim functional);
    PatchDetector, w_g (2 D_g/dx_b) ov_k on the face column b (outward
    current integrated over the patch per unit length in y; zero-flux face
    only)."""
    _require_xz(sys2, 'detector_rows')
    detectors = modal._check_detectors(detectors)
    return np.array([_detector_row(sys2, d) for d in detectors])


def _rows_y0(sys2: System2D, detectors) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    rows = detector_rows(sys2, detectors)
    own = np.array([d.normalization == 'own' for d in detectors])
    if sys2.phi0 is None:
        if own.any():
            raise ValueError("'own' normalization needs the critical state phi0 (this "
                             'system has a supplied nu_scale)')
        return rows, None, own
    y0 = rows@sys2.pack(sys2.phi0, sys2.c0)
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                             "positive ('own' normalization)")
    return rows, y0, own


def _finish(K: np.ndarray, y0, own: np.ndarray, detectors, w: float) -> np.ndarray:
    """Normalization ('own': 1/y0_d) and electronics E_d(omega) on the
    detector axis (axis 0) of K."""
    K = np.array(K, dtype=complex)
    for j, d in enumerate(detectors):
        if own[j]:
            K[j] = K[j]/y0[j]
        if d.electronics is not None:
            K[j] = K[j]*d.electronics_factor(w)
    return K


def _factor(sys2: System2D, w: float, inlet_gain) -> tuple:
    A = sys2.block(w, inlet_gain=inlet_gain)
    return A, spla.splu(A, permc_spec=PERMC_SPEC)


def _adjoint_solve(A, lu, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Y (N, D), backward errors (D,)): y_d = A^{-T} r_d (transpose, not
    conjugate transpose), componentwise backward error against A^T."""
    R = np.ascontiguousarray(rows.T.astype(complex))
    Y = lu.solve(R, trans='T').reshape(R.shape)
    at = A.T.tocsr()
    be = np.array([noise_sim._backward_error(at, Y[:, j], R[:, j])
                   for j in range(R.shape[1])])
    return Y, be


def importance(sys2: System2D, detectors, omega: float, *, inlet_gain=None) -> dict:
    """The importance of each detector at omega: y_d = A(omega)^{-T} r_d
    (``splu(A).solve(r, trans='T')``, COLAMD; transpose, not conjugate
    transpose), r_d = detector_rows (no normalization or electronics), so
    that K[d, s] = E_d N_d y_d^T b_s. Returns omega, importance (D, N),
    neutron (D, G, n_x, n_z), precursor (D, C, n_x, n_z), rows (D, N), y0
    (D,) (None without a critical state), backward_error (D,)
    (componentwise, against A^T), layout and definition."""
    _require_xz(sys2, 'importance')
    w = _check_noise_omega(omega)
    detectors = modal._check_detectors(detectors)
    rows, y0, _ = _rows_y0(sys2, detectors)
    A, lu = _factor(sys2, w, inlet_gain)
    Y, be = _adjoint_solve(A, lu, rows)
    if not np.all(np.isfinite(Y)):
        raise FloatingPointError(f'non-finite importance solve at omega = {w}')
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    imp = np.ascontiguousarray(Y.T)
    X = imp.reshape(len(detectors), nx, G+C, nz)
    return dict(omega=w, importance=imp,
                neutron=np.ascontiguousarray(X[:, :, :G, :].transpose(0, 2, 1, 3)),
                precursor=np.ascontiguousarray(X[:, :, G:, :].transpose(0, 2, 1, 3)),
                rows=rows, y0=y0, backward_error=be, detectors=[d.name for d in detectors],
                layout='(column i, field f, axial cell k) -> (i (G + C) + f) n_z + k',
                definition=('y_d = A(omega)^{-T} r_d (bilinear adjoint: transpose, not '
                            'conjugate transpose); K[d, s] = E_d N_d y_d^T b_s'))


def advected_omega_res(sys2: System2D, eps: float = noise_sim.ADVECTED_EPS) -> dict:
    """The N5 bound of noise_sim.advected_omega_res per column (u_i, the
    largest axial cell width) and its minimum over the columns (the
    slowest column), which flags an advected source. With stagnant columns
    (card TASK-20261202-07 F2) the minimum is over the flowing columns:
    per_column_rad_s holds None for a stagnant column, u_min_cm_s is the
    slowest flowing speed (the bound is None, undefined, when every column
    is stagnant or there is no precursor family)."""
    stag = sys2.stagnant_columns
    if stag:
        return _advected_omega_res_stagnant(sys2, eps, stag)
    per = [noise_sim.advected_omega_res(v, eps) for v in _views(sys2)]
    b = [p['omega_res_rad_s'] for p in per]
    bound = None if any(v is None for v in b) else float(min(b))
    return dict(omega_res_rad_s=bound, per_column_rad_s=(None if bound is None else b),
                eps=float(eps), lambda_per_s=per[0]['lambda_per_s'],
                u_min_cm_s=float(sys2.profile.min()), dx_cm=per[0]['dx_cm'],
                formula='omega_res = min_i sqrt(2 lambda u_i eps/dz_max) (the slowest column)',
                basis=per[0]['basis'])


def _advected_omega_res_stagnant(sys2: System2D, eps: float, stag: tuple) -> dict:
    """advected_omega_res over the flowing columns of a system with stagnant
    columns (card TASK-20261202-07 F2)."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    views = _views(sys2)
    per = [None if i in stag else noise_sim.advected_omega_res(v, eps)
           for i, v in enumerate(views)]
    flow = [p for p in per if p is not None]
    fb = [p['omega_res_rad_s'] for p in flow]
    bound = None if (not flow or any(v is None for v in fb)) else float(min(fb))
    lam = (float(min(q['lambda'] for q in sys2.precursors)) if sys2.precursors else None)
    u = np.asarray(sys2.profile, dtype=float)
    return dict(omega_res_rad_s=bound,
                per_column_rad_s=(None if bound is None else
                                  [None if p is None else p['omega_res_rad_s'] for p in per]),
                eps=float(eps), lambda_per_s=lam,
                u_min_cm_s=(float(u[u > 0].min()) if np.any(u > 0) else None),
                dx_cm=float(sys2.grid.z_mesh.cell_widths.max()),
                formula=('omega_res = min over the flowing columns i of sqrt(2 lambda u_i '
                         'eps/dz_max) (the slowest flowing column)'),
                stagnant_columns=list(stag),
                basis=(flow[0]['basis'] if flow else
                       f'every column is stagnant ({STAGNANT_CARD}): the bound is undefined'))


def kernel(sys2: System2D, sources, detectors, omega_rad_s, *, method: str = 'adjoint',
           inlet_gain=None) -> dict:
    """K[omega, detector, source] per unit source amplitude (modal Sources,
    modal InCoreDetector and PatchDetector) in the noise_sim.kernel layout:
    one splu of the 2-D block per omega (COLAMD); method 'adjoint'
    (default): K[d, s] = E_d N_d (A^{-T} r_d)^T b_s, one transposed solve
    per detector; 'forward': one solve per source, K = E_d N_d r_d^T x_s.
    inlet_gain: the mixed inlet's gain (block). Returns omega_rad_s, f_hz,
    K (F, D, S), y0 (D,) (None without a critical state), backward_error
    with backward_error_axes (('f', 'detector') adjoint, against A^T;
    ('f', 'source') forward), method, the band flags,
    advected_above_omega_res (F, S) with advected_omega_res (the slowest
    column's bound), lu_fill (F,), orientation, units, the source,
    detector and system descriptions and the conventions."""
    _require_xz(sys2, 'kernel')
    if method not in modal.METHODS:
        raise ValueError(f'method must be one of {modal.METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    sources = modal._check_sources(sources)
    detectors = modal._check_detectors(detectors)
    ig = _inlet_gain(sys2, inlet_gain)
    rows, y0, own = _rows_y0(sys2, detectors)
    D, S = len(detectors), len(sources)
    K = np.empty((omega.size, D, S), dtype=complex)
    be = np.empty((omega.size, D if method == 'adjoint' else S))
    fill = np.empty(omega.size, dtype=np.int64)
    for k, w in enumerate(omega):
        w = float(w)
        A, lu = _factor(sys2, w, ig)
        fill[k] = int(lu.L.nnz+lu.U.nnz)
        B = forcing(sys2, sources, w)
        if method == 'adjoint':
            Y, be[k] = _adjoint_solve(A, lu, rows)
            Kw = Y.T@B
        else:
            X = lu.solve(B).reshape(B.shape)
            be[k] = [noise_sim._backward_error(A, X[:, j], B[:, j]) for j in range(S)]
            Kw = rows@X
        K[k] = _finish(Kw, y0, own, detectors, w)
        if not np.all(np.isfinite(K[k])) or not np.all(np.isfinite(be[k])):
            raise FloatingPointError(f'non-finite fv2d kernel at omega = {w}')
    flags = spectra.band_flags(omega, sys2.verified_band_rad_s)
    adv = np.array([s.advected for s in sources])
    above = np.zeros((omega.size, S), dtype=bool)
    res = advected_omega_res(sys2)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    res = dict(res, sources=[s.name for s in sources if s.advected])
    units = [[f'({d.unit()}) per unit source amplitude ({noise_sim.UNIT_TEXT[s.unit]})'
              for s in sources] for d in detectors]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, y0=y0, backward_error=be,
                backward_error_axes=(('f', 'detector') if method == 'adjoint'
                                     else ('f', 'source')),
                method=method, inlet_gain=(None if ig is None else ig.tolist()),
                solver=('splu (COLAMD) of the 2-D block per omega; ' +
                        ('adjoint: y_d = A^{-T} r_d, K = E N y_d^T b' if method == 'adjoint'
                         else 'forward: x_s = A^{-1} b_s, K = E N r_d^T x_s')),
                lu_fill=fill, verified_band_rad_s=sys2.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, sources=[s.describe() for s in sources],
                detectors=[d.describe() for d in detectors], system=sys2.describe(),
                conventions=spectra.conventions())


# ---------------------------------------------------------------------------
# P7b: element kernels, the void and space-resolved CSDs
# ---------------------------------------------------------------------------

def void_terms(sys2: System2D, *, c_a: float = 1.0, c_f: float = 1.0,
               c_r: float = 1.0) -> tuple:
    """The void element per unit void-fraction fluctuation (card M2) on the
    2-D medium: relative absorption -c_a on every group with physical
    sigma_a > 0, relative fission -c_f on every group with nu_sigma_f > 0
    (refers to s nu_sigma_f), RemovalTerm(g, h, 'relative', -c_r) for every
    scatter[g, h] > 0 (modal.void_terms' rule; uniform axial shape)."""
    _refuse_per_cell(sys2, 'fv2d.void_terms')
    c_a = noise_field._real_coefficient(c_a, 'c_a', nonzero=False)
    c_f = noise_field._real_coefficient(c_f, 'c_f', nonzero=False)
    c_r = noise_field._real_coefficient(c_r, 'c_r', nonzero=False)
    p = sys2._p
    sa, nsf, S = p['sigma_a'], p['nu_sigma_f'], p['scatter']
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
        for a in range(sys2.G):
            for b in range(sys2.G):
                if a != b and S[a, b] > 0:
                    terms.append(noise_field.RemovalTerm(a, b, noise_sim.RELATIVE, -c_r))
    if not terms:
        raise ValueError('void_terms: no term (every coefficient is zero, or the '
                         'medium has no cross section to perturb)')
    return tuple(terms)


def _element(sys2: System2D, detectors, terms, w: float, inlet_gain):
    """((T, D, n_x, n_z) per-term element kernels, backward errors (D,))."""
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    rows, y0, own = _rows_y0(sys2, detectors)
    A, lu = _factor(sys2, w, inlet_gain)
    Y, be = _adjoint_solve(A, lu, rows)
    ones = np.ones(nx)
    D = len(detectors)
    out = np.empty((len(terms), D, nx, nz), dtype=complex)
    for t_i, t in enumerate(terms):
        b = _term_vector(sys2, t, None, ones, w)
        E = (Y*b[:, None]).T.reshape(D, nx, G+C, nz).sum(axis=2)
        out[t_i] = _finish(E, y0, own, detectors, w)
    if not np.all(np.isfinite(out)) or not np.all(np.isfinite(be)):
        raise FloatingPointError(f'non-finite fv2d element kernel at omega = {w}')
    return out, be


def element_kernels(sys2: System2D, detectors, terms, omega: float, *,
                    inlet_gain=None) -> np.ndarray:
    """(T, D, n_x, n_z) complex at omega: per term t (noise_sim.Term with
    the uniform shape, noise_field.RemovalTerm; one amplitude unit) the
    response of detector d to the term's forcing in cell (i, k) alone per
    unit amplitude of the field there, K_t[d, i, k] = E_d N_d y_d^T
    b_(t,(i,k)) (one splu, the importance of each detector)."""
    _require_xz(sys2, 'element_kernels')
    w = _check_noise_omega(omega)
    detectors = modal._check_detectors(detectors)
    terms = noise_field._check_terms(terms)
    return _element(sys2, detectors, terms, w, _inlet_gain(sys2, inlet_gain))[0]


def element_kernel(sys2: System2D, detectors, terms, omega: float, *,
                   inlet_gain=None) -> np.ndarray:
    """(D, n_x, n_z): the term set's element kernel (the sum over the terms
    of element_kernels)."""
    return element_kernels(sys2, detectors, terms, omega, inlet_gain=inlet_gain).sum(axis=0)


def field_cells(sys2: System2D, transverse: modal.Transverse) -> tuple[np.ndarray, np.ndarray]:
    """(columns, f): the columns of a field's transverse set (window or
    uniform; f_i > 0) and their overlap fractions f_i. The field's cells
    are ordered column by column (ascending), each column's axial cells
    ascending: cell (columns[a], k) has index a n_z + k."""
    transverse = modal._check_transverse(transverse, 'field transverse set')
    if transverse.kind == 'point':
        raise ValueError('a field needs a transverse window or the uniform set, not a point')
    f = transverse_weights(sys2, transverse)
    cols = np.flatnonzero(f > 0)
    if not cols.size:
        raise ValueError('the field transverse set covers no column')
    return cols, f[cols]


class LocalWhiteCovariance2D:
    """C1 on the 2-D field: S_p = sigma^2 delta(x1 - x2) delta(z1 - z2) on the
    transverse set T x [0, H]; the cell average P_ik over the whole cell has
    Sigma_P = diag(sigma_ik^2 f_i/V_ik) (V = dx dz per unit length in y, f_i
    the overlap fraction). Built by local_white."""
    kind = 'local_white'

    def __init__(self, sys2: System2D, transverse, sigma2, per: str = 'Hz',
                 sides: str = 'one'):
        _refuse_per_cell(sys2, 'fv2d.LocalWhiteCovariance2D (local_white)')
        self.columns, self.f = field_cells(sys2, transverse)
        self.transverse = transverse
        nx, nz = sys2.nx, sys2.nz
        a = np.asarray(sigma2)
        if np.iscomplexobj(a) or spectra._holds_bool(sigma2) \
                or not (a.ndim == 0 or a.shape == (nx, nz)):
            raise ValueError(f'sigma2 must be a real scalar or one value per cell '
                             f'({nx}, {nz})')
        a = np.array(np.broadcast_to(np.asarray(a, dtype=float), (nx, nz)))
        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('sigma2 must be finite and nonnegative')
        a = np.asarray(spectra.to_one_sided_per_hz(a, per, sides), dtype=float)
        V = sys2.grid.volumes()[self.columns]
        self.diagonal = ((a[self.columns]*self.f[:, None])/V).ravel()
        self.diagonal.setflags(write=False)
        self.per, self.sides = per, sides

    @property
    def n_cells(self) -> int:
        return self.diagonal.size

    def matrix(self, omega: float) -> np.ndarray:
        """Sigma_P (n, n) complex (diagonal, independent of omega)."""
        noise_sim._check_omega(omega)
        return np.diag(self.diagonal).astype(complex)

    def describe(self) -> dict:
        return dict(kind=self.kind, model=('S_p = sigma^2 delta(x1 - x2) delta(z1 - z2) on the '
                                           'transverse set x [0, H]'),
                    cell_covariance='diag(sigma_ik^2 f_i/V_ik), V = dx dz',
                    transverse=self.transverse.describe(), columns=self.columns.tolist(),
                    n_cells=self.n_cells, input_density=dict(per=self.per, sides=self.sides),
                    stored='one-sided per Hz')


def local_white(sys2: System2D, transverse, sigma2, *, per: str = 'Hz',
                sides: str = 'one') -> LocalWhiteCovariance2D:
    """C1 builder on the 2-D field of the transverse set (window or
    uniform): sigma2 a real nonnegative scalar or one cell mean per cell
    (n_x, n_z) (only the set's columns are used), stored one-sided per Hz."""
    return LocalWhiteCovariance2D(sys2, transverse, sigma2, per, sides)


class PropagatingCovariance2D:
    """C2 on the 2-D field: column i of the transverse set carries the
    inlet pattern at its carrier speed u_p,i (default the column's salt
    speed), S_p = S_in exp(-i (k_i z1 - k_j z2)) rho_l(|z1 - z2|) 1_T 1_W,
    k_i = omega/u_p,i, the columns mutually coherent. l = inf: rank 1,
    Sigma_P = S_in w w^H with w_(i,k) = f_i w1_i,k, w1_i the 1-D factor of
    noise_field.PropagatingCovariance (exact cell averages over the axial
    window W) at u_p,i. Finite l: one carrier speed over the set (Sigma_P =
    (f f^T) kron Sigma_1d, the 1-D exact cell averages); per-column speeds
    at finite l are refused. Built by propagating."""
    kind = 'propagating'

    def __init__(self, sys2: System2D, transverse, S_in, u_p=None, ell=None, window=None,
                 per: str = 'Hz', sides: str = 'one'):
        _refuse_recirculating(sys2, 'fv2d.PropagatingCovariance2D (propagating)')
        _refuse_per_cell(sys2, 'fv2d.PropagatingCovariance2D (propagating)')
        self.columns, self.f = field_cells(sys2, transverse)
        self.transverse = transverse
        self.nz = sys2.nz
        if u_p is None:
            u = np.asarray(sys2.profile, dtype=float)
        else:
            if spectra._holds_bool(u_p) or np.iscomplexobj(u_p):
                raise ValueError('u_p must be a positive speed (cm/s), math.inf, or one per '
                                 'column')
            u = np.asarray(u_p, dtype=float)
            if u.ndim == 0:
                u = np.full(sys2.nx, float(u))
            if u.shape != (sys2.nx,):
                raise ValueError(f'u_p must be a scalar or one per column ({sys2.nx})')
        u = u[self.columns]
        views = _views(sys2)
        self._cov = {}
        for c, ui in zip(self.columns, u):
            key = float(ui)
            if key not in self._cov:
                self._cov[key] = noise_field.PropagatingCovariance(
                    views[c], S_in, key, ell, window, per, sides)
        self.u_p = u
        first = self._cov[float(u[0])]
        self.level, self.ell, self.window = first.level, first.ell, first.window
        if not self.rank_one and len(self._cov) != 1:
            raise ValueError('a propagating field at finite ell takes one carrier speed over '
                             'the transverse set (pass a scalar u_p); per-column speeds are '
                             'accepted at ell = inf only')
        self.slowest = self._cov[float(u.min())]
        self.per, self.sides = per, sides

    @property
    def n_cells(self) -> int:
        return self.columns.size*self.nz

    @property
    def rank_one(self) -> bool:
        return math.isinf(self.ell)

    def factor(self, omega: float) -> np.ndarray:
        """w (n,) complex at ell = inf: w_(i,k) = f_i w1_k(u_p,i)."""
        if not self.rank_one:
            raise ValueError('the rank-1 factor exists only at ell = inf')
        return np.concatenate([fi*self._cov[float(ui)].factor(omega)
                               for fi, ui in zip(self.f, self.u_p)])

    def matrix(self, omega: float) -> np.ndarray:
        """Sigma_P (n, n) complex, Hermitian."""
        if self.rank_one:
            w = self.factor(omega)
            return self.level*np.outer(w, w.conj())
        M = self._cov[float(self.u_p[0])].matrix(omega)
        return np.kron(np.outer(self.f, self.f), M)

    def describe(self) -> dict:
        return dict(kind=self.kind,
                    model=('S_p = S_in exp(-i (k_i z1 - k_j z2)) exp(-|z1 - z2|/l) on the '
                           'transverse set x W, k_i = omega/u_p,i, columns coherent'),
                    S_in=self.level, u_p_cm_s=self.u_p.tolist(),
                    ell_cm=(None if self.rank_one else self.ell), rank_one=self.rank_one,
                    window_cm=list(self.window), transverse=self.transverse.describe(),
                    columns=self.columns.tolist(), n_cells=self.n_cells,
                    cell_averages=('rank 1: w_(i,k) = f_i exp(-i k_i z_m) (l_k/dz_k) '
                                   'sinc(k_i l_k/2)' if self.rank_one else
                                   '(f f^T) kron the 1-D exact cell averages'),
                    input_density=dict(per=self.per, sides=self.sides),
                    stored='one-sided per Hz')


def propagating(sys2: System2D, transverse, S_in, *, u_p=None, ell=None, window=None,
                per: str = 'Hz', sides: str = 'one') -> PropagatingCovariance2D:
    """C2 builder on the 2-D field of the transverse set: S_in (real,
    >= 0); u_p None (each column's salt speed), a scalar or one per column
    (cm/s, > 0; math.inf: k = 0); ell None or math.inf (rank 1) or > 0 (one
    carrier speed over the set); window (z_a, z_b) axial (default [0, H])."""
    return PropagatingCovariance2D(sys2, transverse, S_in, u_p, ell, window, per, sides)


def field_csd(sys2: System2D, detectors, terms, transverse, covariance, omega_rad_s, *,
              noise_csd=None, inlet_gain=None) -> dict:
    """Space-resolved detector CSD S_y[f, i, j] = E[Y_i conj(Y_j)] (one-sided
    per Hz) of a field P on the cells of the transverse set (field_cells)
    forcing the term set:

        S_y = K_T Sigma_P K_T^H + S_e,

    K_T (D, n) the element kernel on the set's cells. covariance:
    local_white (S_y from the diagonal), propagating (rank 1 at ell = inf:
    S_y = S_in m m^H, m = K_T w, never K_T (w w^H) K_T^H), or
    noise_field.explicit_covariance over the set's cells; other products
    made Hermitian (no clipping). noise_csd: optional (F, D, D) S_e. The
    result passes spectra.check_csd."""
    if isinstance(covariance, PropagatingCovariance2D):
        _refuse_recirculating(sys2, 'fv2d.field_csd with a propagating covariance')
    _require_xz(sys2, 'field_csd')
    _refuse_per_cell(sys2, 'fv2d.field_csd')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = modal._check_detectors(detectors)
    terms = noise_field._check_terms(terms)
    ig = _inlet_gain(sys2, inlet_gain)
    cols, fr = field_cells(sys2, transverse)
    if isinstance(covariance, (LocalWhiteCovariance2D, PropagatingCovariance2D)):
        if not (np.array_equal(covariance.columns, cols) and np.array_equal(covariance.f, fr)):
            raise ValueError("the covariance was built on another transverse set than the "
                             "field's")
    elif not isinstance(covariance, noise_field.ExplicitCovariance):
        raise ValueError('covariance must be built by fv2d.local_white, fv2d.propagating or '
                         'noise_field.explicit_covariance')
    n = cols.size*sys2.nz
    if covariance.n_cells is not None and covariance.n_cells != n:
        raise ValueError(f'the covariance has {covariance.n_cells} cells, the field {n}')
    D = len(detectors)
    rank1 = isinstance(covariance, PropagatingCovariance2D) and covariance.rank_one
    S = np.empty((omega.size, D, D), dtype=complex)
    m_all = np.empty((omega.size, D), dtype=complex) if rank1 else None
    be = np.empty((omega.size, D))
    for i, w in enumerate(omega):
        w = float(w)
        E, be[i] = _element(sys2, detectors, terms, w, ig)
        K = E.sum(axis=0)[:, cols, :].reshape(D, n)
        if rank1:
            m = K@covariance.factor(w)
            m_all[i] = m
            S[i] = covariance.level*np.outer(m, m.conj())
        elif isinstance(covariance, LocalWhiteCovariance2D):
            P = (K*covariance.diagonal[None, :])@K.conj().T
            S[i] = 0.5*(P+P.conj().T)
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
    if isinstance(covariance, PropagatingCovariance2D):
        view = _views(sys2)[int(cols[np.argmin(np.asarray(sys2.profile)[cols])])]
        flag, record = noise_field._propagating_flags(view, terms, covariance.slowest, omega)
    else:
        flag, record = np.zeros(omega.size, dtype=bool), None
    lo, hi = sys2.verified_band_rad_s
    unit = terms[0].unit
    return dict(f_hz=f_hz, omega_rad_s=omega, S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(),
                **spectra.band_flags(omega, sys2.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                covariance=covariance.describe(), rank1_factor=m_all,
                rank1_level=(covariance.level if rank1 else None),
                propagating_unverified=flag, propagating_verification=record,
                backward_error=be, backward_error_axes=('f', 'detector'),
                field_columns=cols.tolist(), field_fractions=fr.tolist(),
                transverse=transverse.describe(), amplitude_unit=unit,
                amplitude_unit_text=noise_sim.UNIT_TEXT[unit],
                definition=('S_y = K_T Sigma_P K_T^H + S_e (rank 1: S_in m m^H + S_e, m = '
                            'K_T w); K_T[d, (i, k)] = E_d N_d y_d^T b_(T,(i,k)) on the set'),
                terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=sys2.describe())


# ---------------------------------------------------------------------------
# P7b: manufactured-solution hooks
# ---------------------------------------------------------------------------

def _cell_array(a, shape: tuple, what: str) -> np.ndarray:
    v = np.asarray(a)
    if v.shape != shape:
        raise ValueError(f'{what} must have shape {shape}, got {v.shape}')
    v = np.asarray(v, dtype=complex)
    if not np.all(np.isfinite(v)):
        raise ValueError(f'{what} must be finite')
    return v


def solve(sys2: System2D, omega: float = 0.0, *, source_n=None, source_c=None,
          source_inlet=None, inlet_gain=None, order: int = 0) -> dict:
    """Direct solve A(omega) x = b of the 2-D block (omega >= 0; omega = 0
    the steady block at s) with the manufactured-solution hooks:
    source_n (G, n_x, n_z) neutron volume sources per cell, source_c (C,
    n_x, n_z) conservative precursor volume sources (not divided by u),
    source_inlet (C, n_x) the inlet addition q_in per family and column,
    added as (u_i/dz_0) q_in on the inlet row k = 0 (flowing's
    convention). order (P7c): the azimuthal order m of an r-z system (its
    block; a mixed inlet couples m = 0 only). Returns phi (G, n_x, n_z), c
    (C, n_x, n_z), x (N,), backward_error (componentwise) and lu_fill.
    omega = 0 is refused where the block is singular: a system at its own
    critical eigenvalue (phi0 present, no supplied nu_scale) at order 0,
    which is every x-z solve; a supplied subcritical nu_scale, and orders
    m >= 1 of an r-z system, keep omega = 0."""
    w = float(omega)
    if not (np.isfinite(w) and w >= 0):
        raise ValueError('omega must be finite and >= 0')
    if w == 0.0 and sys2.phi0 is not None and order == 0:
        raise ValueError('fv2d.solve: omega = 0 at order 0 on a system at its own '
                         'critical eigenvalue (phi0 present) is a singular block: '
                         'solve at omega > 0, or build the system with a supplied '
                         'subcritical nu_scale for a steady source problem')
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    X = np.zeros((nx, G+C, nz), dtype=complex)
    if source_n is not None:
        X[:, :G, :] = _cell_array(source_n, (G, nx, nz), 'source_n').transpose(1, 0, 2)
    if source_c is not None:
        X[:, G:, :] = _cell_array(source_c, (C, nx, nz), 'source_c').transpose(1, 0, 2)
    if source_inlet is not None:
        q = _cell_array(source_inlet, (C, nx), 'source_inlet')
        hit = [i for i in sys2.stagnant_columns if np.any(q[:, i] != 0)]
        if hit:
            raise ValueError(f'source_inlet: a nonzero inlet addition on the stagnant '
                             f'column(s) {hit} ({STAGNANT_CARD}): a stagnant column has no '
                             'inlet')
        rate0 = np.asarray(sys2.profile, dtype=float)/float(sys2.grid.z_mesh.cell_widths[0])
        X[:, G:, 0] += (rate0[None, :]*q).T
    b = X.ravel()
    A = sys2.block(w, inlet_gain=inlet_gain, order=order)
    lu = spla.splu(A, permc_spec=PERMC_SPEC)
    x = lu.solve(b)
    if not np.all(np.isfinite(x)):
        raise FloatingPointError(f'non-finite fv2d solve at omega = {w}')
    phi, c = sys2.unpack(x)
    return dict(omega=w, phi=phi, c=c, x=x,
                backward_error=noise_sim._backward_error(A, x, b),
                lu_fill=int(lu.L.nnz+lu.U.nnz))


# ---------------------------------------------------------------------------
# P7c: the cylinder by azimuthal orders (r-z), design 7D.7
# ---------------------------------------------------------------------------

RZ_SECTION_NODES = 16           # Gauss-Legendre nodes per radial piece, first pass
RZ_SECTION_NODES_MAX = 1024     # doubling stops here (RuntimeError)
RZ_SECTION_RTOL = 1e-12         # self-convergence of the section integrals per order


def _require_rz(sys2: System2D, what: str) -> None:
    if not isinstance(sys2, System2D):
        raise ValueError(f'{what}: the system must be an fv2d System2D')
    if sys2.grid.geometry != 'rz':
        raise ValueError(f'{what} takes an r-z system (grid_rz)')


def _m_max(m_max) -> int:
    if isinstance(m_max, (bool, np.bool_)) or not isinstance(m_max, (int, np.integer)) \
            or m_max < 0:
        raise ValueError(f'm_max must be a nonnegative integer, got {m_max!r}')
    return int(m_max)


def ring_profile(grid: Grid2D, ring_edges_cm, speeds_cm_s) -> np.ndarray:
    """(n_r,) a piecewise-constant radial profile u(r) per radial column of
    an r-z grid: rings [e_0, e_1], ..., [e_(q-1), e_q] (e_0 = 0, e_q = R,
    increasing) with the speeds u_1..u_q (finite, > 0, or exactly 0.0 for a
    stagnant ring, card TASK-20261202-07 F2, which system_2d takes with
    per-cell media only); every interior edge must be a cell face (within
    1e-9 R), and a column takes the speed of the ring holding its
    midpoint."""
    if not isinstance(grid, Grid2D) or grid.geometry != 'rz':
        raise ValueError('ring_profile takes an r-z grid (grid_rz)')
    R = grid.radius_cm
    if spectra._holds_bool(ring_edges_cm):
        raise ValueError('ring_edges_cm must increase from 0 to R (real numbers, not bool values)')
    e = np.asarray(ring_edges_cm, dtype=float)
    _refuse_bool_speeds(speeds_cm_s)
    u = np.asarray(speeds_cm_s, dtype=float)
    if e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0) \
            or e[0] != 0.0 or not np.isclose(e[-1], R, rtol=1e-12, atol=0.0):
        raise ValueError('ring_edges_cm must increase from 0 to R')
    if u.shape != (e.size-1,) or not np.all(np.isfinite(u)) or np.any(u < 0):
        raise ValueError(f'speeds_cm_s must hold one finite positive speed (or exactly 0.0, a '
                         f'stagnant ring) per ring ({e.size-1})')
    k = _ring_index(grid, e)
    return u[k].astype(float)


def _refuse_bool_speeds(speeds_cm_s) -> None:
    """ValueError naming speeds_cm_s for a bool or np.bool_ scalar, an array
    of dtype bool, or a list, tuple or object array holding any bool or
    np.bool_ element (``spectra._holds_bool``; card TASK-20261202-07 F3a, N10
    of TASK-20261201-01 PL3-D1, REV-cf481c3-51, REV-76bb37e-60):
    np.asarray(..., dtype=float) would read False as a stagnant ring and True
    as 1 cm/s. Every other input is left to the cast and the checks after it,
    bit for bit as before."""
    if spectra._holds_bool(speeds_cm_s):
        raise ValueError('speeds_cm_s must hold real speeds (cm/s), not bool values (False '
                         'would read as a stagnant ring, True as 1 cm/s; card TASK-20261202-07 '
                         'F3a)')


def _ring_index(grid: Grid2D, e: np.ndarray) -> np.ndarray:
    """(n_r,) the ring of each radial column (ring_profile's rule): every
    interior edge of e a cell face within 1e-9 R, the ring holding the
    column's midpoint."""
    R = grid.radius_cm
    faces = grid.x_edges
    for v in e[1:-1]:
        if np.min(np.abs(faces-v)) > 1e-9*R:
            raise ValueError(f'ring edge {v} cm is not a cell face of the radial mesh')
    k = np.searchsorted(e, np.asarray(grid.x_mesh.cell_centers, dtype=float), side='right')-1
    return np.clip(k, 0, e.size-2)


def ring_cells(grid: Grid2D, ring_edges_cm, media) -> dict:
    """The per-cell media of rings on an r-z grid (card TASK-20261202-07 F2),
    the ``cells`` dict of ``system_2d``: rings as ``ring_profile`` (edges
    increasing from 0 to R, every interior edge a cell face within 1e-9 R, a
    column takes the ring holding its midpoint); media one dict per ring
    with D, v, sigma_a, nu_sigma_f (a scalar for one group, else one value
    per group, length G, the same G in every ring), chi_prompt (required for
    G >= 2, one spectrum of length G; optional, exactly 1, for one group)
    and optional scatter (G, G) scatter[to, from] (zero when absent); a
    ring medium's ``u``, if present, is ignored (the salt speed is the
    profile, ``ring_profile``); no other key. Returns D, v, sigma_a,
    nu_sigma_f, chi_prompt (G, n_r, n_z) and scatter (G, G, n_r, n_z),
    broadcast along z (new writable arrays), checked by system_2d's
    per-cell rules."""
    if not isinstance(grid, Grid2D) or grid.geometry != 'rz':
        raise ValueError('ring_cells takes an r-z grid (grid_rz)')
    R = grid.radius_cm
    if spectra._holds_bool(ring_edges_cm):
        raise ValueError('ring_edges_cm must increase from 0 to R (real numbers, not bool values)')
    try:
        e = np.asarray(ring_edges_cm, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('ring_edges_cm must increase from 0 to R') from None
    if e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0) \
            or e[0] != 0.0 or not np.isclose(e[-1], R, rtol=1e-12, atol=0.0):
        raise ValueError('ring_edges_cm must increase from 0 to R')
    if isinstance(media, dict):
        raise ValueError('media must be a sequence of medium dicts, one per ring')
    try:
        media = list(media)
    except TypeError:
        raise ValueError('media must be a sequence of medium dicts, one per ring') from None
    q = e.size-1
    if len(media) != q or not all(isinstance(m, dict) for m in media):
        raise ValueError(f'media must hold one medium dict per ring ({q}), got '
                         f'{len(media)}')
    k = _ring_index(grid, e)

    def vec(m: dict, key: str, j: int) -> np.ndarray:
        val = m[key]
        if spectra._holds_bool(val):
            raise ValueError(f'ring {j} {key} must be real')
        a = np.asarray(val)
        if np.iscomplexobj(a) or a.dtype == object:
            raise ValueError(f'ring {j} {key} must be real')
        try:
            a = np.array(a, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f'ring {j} {key} must be real') from None
        return a

    G = None
    rows = []
    for j, m in enumerate(media):
        unknown = sorted(str(x) for x in m if x not in RING_MEDIA_KEYS)
        if unknown:
            raise ValueError(f'ring {j}: unknown key(s) {unknown}; the keys are '
                             f'{RING_MEDIA_KEYS} (u ignored)')
        missing = [x for x in CELL_MEDIA_REQUIRED if x not in m]
        if missing:
            raise ValueError(f'ring {j}: missing key(s) {missing}')
        D = vec(m, 'D', j)
        if D.ndim > 1:
            raise ValueError(f'ring {j} D must be a scalar (one group) or one value per group')
        Gj = 1 if D.ndim == 0 else D.size
        if Gj < 1:
            raise ValueError(f'ring {j} D is empty')
        if G is None:
            G = Gj
        elif Gj != G:
            raise ValueError(f'ring {j} has {Gj} groups, ring 0 has {G}')
        row = {}
        for key in CELL_MEDIA_REQUIRED:
            a = vec(m, key, j)
            if a.ndim == 0 and G == 1:
                a = a.reshape(1)
            if a.shape != (G,):
                raise ValueError(f'ring {j} {key} must be ' +
                                 ('a scalar (or one value)' if G == 1 else
                                  f'one value per group ({G})') + f', got shape {a.shape}')
            row[key] = a
        if m.get('chi_prompt') is None:
            if G != 1:
                raise ValueError(f'ring {j}: chi_prompt is required for G = {G} groups (one '
                                 'prompt spectrum of length G)')
            row['chi_prompt'] = np.ones(1)
        else:
            a = vec(m, 'chi_prompt', j)
            if a.ndim == 0 and G == 1:
                a = a.reshape(1)
            if a.shape != (G,):
                raise ValueError(f'ring {j} chi_prompt must have length G = {G}, got shape '
                                 f'{a.shape}')
            row['chi_prompt'] = a
        if m.get('scatter') is None:
            row['scatter'] = np.zeros((G, G))
        else:
            a = vec(m, 'scatter', j)
            if a.shape != (G, G):
                raise ValueError(f'ring {j} scatter must have shape (G, G) = ({G}, {G}) '
                                 f'(scatter[to, from]), got {a.shape}')
            row['scatter'] = a
        rows.append(row)
    nx, nz = grid.nx, grid.nz
    out = {}
    for key in CELL_MEDIA_REQUIRED+('chi_prompt',):
        tab = np.stack([r[key] for r in rows], axis=1)          # (G, q)
        out[key] = np.ascontiguousarray(np.repeat(tab[:, k][:, :, None], nz, axis=2))
    sc = np.stack([r['scatter'] for r in rows], axis=2)         # (G, G, q)
    out['scatter'] = np.ascontiguousarray(np.repeat(sc[:, :, k][:, :, :, None], nz, axis=3))
    _cell_media(out, grid)          # system_2d's per-cell rules (values)
    return out


def _arc_amplitudes(m: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """(M, Q): int_(-beta)^beta cos(m t) dt = 2 sin(m beta)/m (2 beta at m = 0)."""
    mb = np.outer(m, beta)
    mm = np.where(m == 0, 1, m).astype(float)[:, None]
    return np.where((m == 0)[:, None], 2.0*beta[None, :], 2.0*np.sin(mb)/mm)


def _section_piece(kind: str, r0: float, a: float, p0: float, p1: float, nodes: int,
                   m: np.ndarray) -> np.ndarray:
    """(M,) int r A_m(beta(r)) dr over the psi-interval [p0, p1] by
    Gauss-Legendre with nodes nodes. kind 'out' (r0 >= a): r = r0 - a cos
    psi, beta = 2 arcsin(a sin psi/(2 sqrt(r r0))); kind 'in' (0 < r0 < a):
    r = a - r0 cos psi, beta = 2 atan2(cos(psi/2) sqrt(2 a - r0 (1 + cos
    psi)), sin(psi/2) sqrt(2 a + r0 (1 - cos psi))). Both substitutions
    remove the square-root ends of beta(r) (the integrand is smooth in psi)."""
    x, w = modal._gl(p0, p1, nodes)
    cp, sp_ = np.cos(x), np.sin(x)
    if kind == 'out':
        r = r0-a*cp
        beta = 2.0*np.arcsin(a*sp_/(2.0*np.sqrt(r*r0)))
        jac = a*sp_
    else:
        r = a-r0*cp
        beta = 2.0*np.arctan2(np.cos(0.5*x)*np.sqrt(2.0*a-r0*(1.0+cp)),
                              np.sin(0.5*x)*np.sqrt(2.0*a+r0*(1.0-cp)))
        jac = r0*sp_
    return _arc_amplitudes(m, beta)@(w*r*jac)


def _section_integrals(grid: Grid2D, shape, m_max: int) -> dict:
    """I (m_max + 1, n_r): I_m,i = int over annulus i of f cos(m (theta -
    theta0)) dA for a disk shape f (point: 1 in its radial cell (flowing.
    cell_index; m >= 1 zero for a point on the axis); channel section of
    radius a about (r0, theta0): int r A_m(beta(r)) dr over the cell, A_m
    the arc integral of cos(m t) over |t| < beta(r), the half-angle of the
    circle r inside the section). The section is split at the annulus edges
    and at r = a - r0 (a section over the axis: the full circles inside,
    A_m = 2 pi delta_m0); each piece by Gauss-Legendre in the substitution
    of _section_piece, the node count doubled from RZ_SECTION_NODES until
    every order changes by at most RZ_SECTION_RTOL of its largest |I_m,i|.
    Only if that doubling reaches RZ_SECTION_NODES_MAX unconverged is it
    redone from RZ_SECTION_NODES with every order judged against max_i
    I_0,i, the largest order-0 integral (|I_m,i| <= I_0,i; the even orders
    m >= 4 of a section over the axis vanish and cannot be judged against
    their own maximum; REV-bad5d50-01, owner ruling alt-c: every section
    the first rule accepts keeps its integrals bit for bit). RuntimeError
    when the second doubling also reaches RZ_SECTION_NODES_MAX. rel_change
    and method describe the rule that converged."""
    R = grid.radius_cm
    shape.check(R)
    m = np.arange(m_max+1)
    n = grid.nx
    I = np.zeros((m.size, n))
    if shape.kind == 'point':
        b = flowing.cell_index(grid.x_mesh, shape.r_cm)
        I[:, b] = 1.0
        if shape.r_cm == 0.0:
            I[1:, b] = 0.0
        return dict(I=I, nodes=0, rel_change=0.0, method='point: 1 in its radial cell')
    r0, a = float(shape.r_cm), float(shape.radius_cm)
    faces = grid.x_edges
    full_hi = max(a-r0, 0.0) if r0 > 0 else a
    pieces = []                                    # (cell, kind, p0, p1)
    for i in range(n):
        lo, hi = float(faces[i]), float(faces[i+1])
        if r0 == 0.0 or r0 < a:
            fl, fh = lo, min(hi, full_hi)
            if fh > fl:
                I[0, i] += math.pi*(fh-fl)*(fh+fl)
        if r0 == 0.0:
            continue
        if r0 >= a:
            kind, ra, rb = 'out', r0-a, r0+a
            to_psi = (lambda v: math.acos(min(1.0, max(-1.0, (r0-v)/a))))
        else:
            kind, ra, rb = 'in', a-r0, a+r0
            to_psi = (lambda v: math.acos(min(1.0, max(-1.0, (a-v)/r0))))
        plo, phi_ = max(lo, ra), min(hi, rb)
        if phi_ > plo:
            pieces.append((i, kind, to_psi(plo), to_psi(phi_)))
    nodes = RZ_SECTION_NODES
    if not pieces:
        return dict(I=I, nodes=0, rel_change=0.0, method='exact (full circles only)')

    def evaluate(q: int) -> np.ndarray:
        out = I.copy()
        for i, kind, p0, p1 in pieces:
            out[:, i] += _section_piece(kind, r0, a, p0, p1, q, m)
        return out

    prev = evaluate(nodes)
    while 2*nodes <= RZ_SECTION_NODES_MAX:
        cur = evaluate(2*nodes)
        scale = np.abs(cur).max(axis=1)
        diff = np.abs(cur-prev).max(axis=1)
        rel = np.where(scale > 0, diff/np.where(scale > 0, scale, 1.0), 0.0)
        nodes *= 2
        if np.all(rel <= RZ_SECTION_RTOL):
            return dict(I=cur, nodes=nodes, rel_change=float(rel.max()),
                        method=('Gauss-Legendre per piece in psi, doubled to '
                                f'{RZ_SECTION_RTOL:g} relative per order'))
        prev = cur
    # fallback (REV-bad5d50-01): every order against max_i I_0,i
    nodes = RZ_SECTION_NODES
    prev = evaluate(nodes)
    while 2*nodes <= RZ_SECTION_NODES_MAX:
        cur = evaluate(2*nodes)
        scale0 = float(np.abs(cur[0]).max())
        diff = np.abs(cur-prev).max(axis=1)
        rel = diff/scale0 if scale0 > 0 else np.zeros_like(diff)
        nodes *= 2
        if np.all(rel <= RZ_SECTION_RTOL):
            return dict(I=cur, nodes=nodes, rel_change=float(rel.max()),
                        method=('Gauss-Legendre per piece in psi; the per-order relative '
                                f'doubling reached {RZ_SECTION_NODES_MAX} nodes unconverged, '
                                f'so redone to {RZ_SECTION_RTOL:g} of max_i I_0,i (the '
                                'largest order-0 integral) for every order'))
        prev = cur
    raise RuntimeError(f'fv2d: section integrals of {shape.describe()} not converged to '
                       f'{RZ_SECTION_RTOL:g} with {RZ_SECTION_NODES_MAX} nodes per piece, '
                       'per order nor against max_i I_0,i')


def rz_source_weights(sys2: System2D, shape, m_max: int) -> dict:
    """The order projections of a disk shape onto the annular cells (7D.7):
    cos (m_max + 1, n_r) and sin (m_max + 1, n_r), the cell means (weight r)
    of f_0 = (1/2 pi) int f dtheta and f_m = (1/pi) int f {cos, sin}(m
    theta) dtheta: f_c,m,i = cos(m theta0) I_m,i/(pi V_i), f_s,m,i = sin(m
    theta0) I_m,i/(pi V_i), f_0,i = I_0,i/(2 pi V_i) (V_i = dr_i c_i per
    radian; I_m,i of _section_integrals; a point is the 2-D delta, 1/(2 pi
    V_b) in its cell at m = 0). Also nodes and rel_change of the section
    quadrature (recorded)."""
    _require_rz(sys2, 'rz_source_weights')
    shape = modal._check_disk_shape(shape, 'disk shape')
    m_max = _m_max(m_max)
    key = ('rz_section', shape.kind, shape.r_cm, shape.theta_deg, shape.radius_cm, m_max)
    if key not in sys2._cache:
        sec = _section_integrals(sys2.grid, shape, m_max)
        V = sys2.grid.transverse_volumes()
        m = np.arange(m_max+1)
        c, s = modal._cos_sin_deg(m*shape.theta_deg)
        den = np.where(m == 0, 2.0, 1.0)[:, None]*math.pi*V[None, :]
        fc = c[:, None]*sec['I']/den
        fs = np.where((m == 0)[:, None], 0.0, s[:, None]*sec['I']/den)
        fc.setflags(write=False)
        fs.setflags(write=False)
        sys2._cache[key] = dict(cos=fc, sin=fs, nodes=sec['nodes'],
                                rel_change=sec['rel_change'], method=sec['method'])
    return dict(sys2._cache[key])


def _check_rz_detectors(sys2: System2D, detectors) -> tuple:
    detectors = modal._check_disk_detectors(detectors)
    R, H = sys2.grid.radius_cm, sys2.grid.height_cm
    for d in detectors:
        if isinstance(d, modal.DiskInCoreDetector):
            if d.section_radius_cm is not None:
                raise ValueError(f'in-core detector {d.name!r}: section detectors are not '
                                 'read in r-z (a point detector only)')
            d.check(R)
            noise_sim._check_window(d.z_lo_cm, d.z_hi_cm, H, 'in-core detector')
        else:
            if sys2.faces_x[1] != 'zero_flux':
                raise ValueError(f'detector {d.name!r}: the wall r = R is '
                                 f'{sys2.faces_x[1]!r}; the outward current is read on a '
                                 'zero_flux wall only')
            if isinstance(d, modal.DiskStandoffDetector):
                d.check(H)
            else:
                noise_sim._check_window(d.z_lo_cm, d.z_hi_cm, H, 'patch')
    return detectors


def _rz_tables(sys2: System2D, detectors, m_max: int) -> dict:
    """Per detector the column b, the group coefficients (in-core w_g; wall
    w_g 2 D_g/dr_b), the axial vector (in-core: overlap/window length; patch:
    overlap; standoff: R C_m,k per order) and the azimuth factors c (M+1, D),
    s (M+1, D): in-core cos, sin(m theta_d) (a point on the axis, r_d = 0:
    1 at m = 0 and 0 for m >= 1, every azimuth being the same point;
    REV-bad5d50-03); patch R int_arc {cos, sin}(m theta) dtheta (R w at
    m = 0); standoff cos, sin(m theta_d)."""
    G, nx, nz = sys2.G, sys2.nx, sys2.nz
    zm, xm = sys2.grid.z_mesh, sys2.grid.x_mesh
    R = sys2.grid.radius_cm
    Dg = sys2._p['D']
    m = np.arange(m_max+1)
    D = len(detectors)
    c = np.zeros((m.size, D))
    s = np.zeros((m.size, D))
    cols, coef, axial = [], [], []
    for j, d in enumerate(detectors):
        w = d.group_weights(G)
        if isinstance(d, modal.DiskInCoreDetector):
            b = flowing.cell_index(xm, d.r_cm)
            cols.append(b)
            coef.append(np.asarray(w, dtype=float))
            ov = noise_sim._overlap(zm, d.z_lo_cm, d.z_hi_cm)
            axial.append(ov/(d.z_hi_cm-d.z_lo_cm))
            cc, ss = modal._cos_sin_deg(m*d.theta_deg)
            c[:, j], s[:, j] = cc, np.where(m == 0, 0.0, ss)
            if d.r_cm == 0.0:
                c[:, j] = np.where(m == 0, 1.0, 0.0)
                s[:, j] = 0.0
            continue
        b = nx-1
        dr = float(xm.cell_widths[b])
        cols.append(b)
        if sys2.per_cell:     # R4b1: the wall column's D_g,b,k, coefficients (G, n_z)
            coef.append(np.asarray(w, dtype=float)[:, None]*(2.0*Dg[:, b, :]/dr))
        else:
            coef.append(np.asarray(w, dtype=float)*(2.0*Dg/dr))
        if isinstance(d, modal.DiskStandoffDetector):
            Cm = modal.standoff_moments(R, zm, d.standoff_cm, d.z_cm, m)
            axial.append(R*Cm)
            cc, ss = modal._cos_sin_deg(m*d.theta_deg)
            c[:, j], s[:, j] = cc, np.where(m == 0, 0.0, ss)
        else:
            axial.append(noise_sim._overlap(zm, d.z_lo_cm, d.z_hi_cm))
            ca, sa = modal._cos_sin_deg(m*d.theta_deg)
            _, sh = modal._cos_sin_deg(0.5*m*d.width_deg)
            mm = np.where(m == 0, 1, m)
            wr = math.radians(d.width_deg)
            c[:, j] = R*np.where(m == 0, wr, 2.0*ca*sh/mm)
            s[:, j] = R*np.where(m == 0, 0.0, 2.0*sa*sh/mm)
    return dict(cols=cols, coef=coef, axial=axial, c=c, s=s, G=G, nx=nx, nz=nz,
                F=G+sys2.C)


def _rz_rows(tab: dict, m: int) -> np.ndarray:
    """(D, N) real rows of order m over the full state (zero on the precursor
    unknowns), without the azimuth factor."""
    nx, F, nz, G = tab['nx'], tab['F'], tab['nz'], tab['G']
    out = np.zeros((len(tab['cols']), nx, F, nz))
    for j, (b, cf, ax) in enumerate(zip(tab['cols'], tab['coef'], tab['axial'])):
        a = ax[m] if np.ndim(ax) == 2 else ax
        gs = np.flatnonzero(cf) if np.ndim(cf) == 1 else np.flatnonzero(np.any(cf != 0, axis=1))
        for g in gs:
            out[j, b, g, :] = cf[g]*a
    return out.reshape(len(tab['cols']), -1)


def rz_static_readings(sys2: System2D, detectors) -> np.ndarray:
    """y0 (D,): each disk detector's reading of the critical state (order 0,
    absolute, no electronics; 7D.7): DiskInCoreDetector (point) the window
    mean of phi0 in the radial cell holding r_d; DiskPatchDetector the wall
    current 2 D_g phi0_g,b/dr_b times R w (the arc) integrated over the
    window; DiskStandoffDetector R sum_k C_0,k w_g 2 D_g phi0_g,b,k/dr_b
    (modal.standoff_moments). Units: phi0 at unit total production."""
    _require_rz(sys2, 'rz_static_readings')
    _require_state(sys2)
    detectors = _check_rz_detectors(sys2, detectors)
    tab = _rz_tables(sys2, detectors, 0)
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    return tab['c'][0]*(_rz_rows(tab, 0)@x0)


def _rz_forcing_fn(sys2: System2D, items: list, m_max: int):
    """items: [(terms, z0, shape, axial_factor or None)] per source column;
    returns f(w, m) -> (Bc, Bs) (N, S) complex."""
    weights = [rz_source_weights(sys2, sh, m_max) for _, _, sh, _ in items]
    S = len(items)
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    N = sys2.n_unknowns
    cache = {}

    def base(w: float, j: int, t_i: int) -> np.ndarray:
        key = (w, j, t_i)
        if key not in cache:
            terms, z0, _, fac = items[j]
            ones = np.ones(nx)
            t = terms[t_i]
            if sys2.stagnant_columns and isinstance(t, noise_sim.Term) \
                    and t.shape.kind == 'advected':
                # F2: an advected term on a shape that does not reach a stagnant
                # column (every order's projection 0 there) leaves it unforced;
                # one that reaches it is refused (_refuse_advected_stagnant)
                reach = np.any(weights[j]['cos'] != 0, axis=0) \
                    | np.any(weights[j]['sin'] != 0, axis=0)
                for i in sys2.stagnant_columns:
                    if not reach[i]:
                        ones[i] = 0.0
            v = _term_vector(sys2, t, z0, ones, w).reshape(nx, G+C, nz)
            if fac is not None:
                v = v*np.asarray(fac(w))[None, None, :]
            cache[key] = v
        return cache[key]

    def f(w: float, m: int):
        Bc = np.zeros((N, S), dtype=complex)
        Bs = np.zeros((N, S), dtype=complex)
        for j, (terms, _, _, _) in enumerate(items):
            fc, fs = weights[j]['cos'][m], weights[j]['sin'][m]
            for t_i in range(len(terms)):
                v = base(w, t_i=t_i, j=j)
                if np.any(fc):
                    Bc[:, j] += (fc[:, None, None]*v).ravel()
                if np.any(fs):
                    Bs[:, j] += (fs[:, None, None]*v).ravel()
        return Bc, Bs

    def clear():
        cache.clear()
    return f, clear, weights


def _checkpoint_list(checkpoints, m_max: int) -> list:
    if checkpoints is None:
        return []
    out = sorted({_m_max(c) for c in checkpoints})
    if out and out[-1] > m_max:
        raise ValueError(f'checkpoints must not exceed m_max = {m_max}')
    return out


def _rz_core(sys2: System2D, detectors, items: list, omega: np.ndarray, m_max: int,
             checkpoints: list, keep_orders: bool, method: str, ig) -> dict:
    tab = _rz_tables(sys2, detectors, m_max)
    own = np.array([d.normalization == 'own' for d in detectors])
    y0 = None
    if sys2.phi0 is not None:
        y0 = tab['c'][0]*(_rz_rows(tab, 0)@sys2.pack(sys2.phi0, sys2.c0))
    elif own.any():
        raise ValueError("'own' normalization needs the critical state phi0 (this system "
                         'has a supplied nu_scale)')
    if own.any():
        for d, v in zip(detectors, y0):
            if d.normalization == 'own' and not v > 0:
                raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                                 "positive ('own' normalization)")
    forcing, clear, weights = _rz_forcing_fn(sys2, items, m_max)
    D, S, M1 = len(detectors), len(items), m_max+1
    K = np.empty((omega.size, D, S), dtype=complex)
    Kcp = np.empty((len(checkpoints), omega.size, D, S), dtype=complex)
    Km = np.empty((omega.size, M1, D, S), dtype=complex) if keep_orders else None
    be = np.zeros((omega.size, M1, D if method == 'adjoint' else S))
    fill = np.zeros((omega.size, M1), dtype=np.int64)
    p = sys2._p
    for k, w in enumerate(omega):
        w = float(w)
        args = (sys2.grid, p, sys2.precursors, sys2.profile, sys2.inlet, sys2.loop_time_s,
                sys2.return_fraction, sys2.faces_x, sys2.faces_z, sys2.critical_nu_sigma_f, w)
        base_open = _assemble_base(*args, ig, mixed=False, plenum=sys2.plenum)
        acc = np.zeros((D, S), dtype=complex)
        for m in range(M1):
            if m == 0:
                A = (_assemble_base(*args, ig, mixed=True, plenum=sys2.plenum)
                     if sys2.inlet in ('mixed', 'plenum') else base_open)
            else:
                A = _add_order(sys2.grid, p, sys2.C, base_open, m)
            lu = spla.splu(A, permc_spec=PERMC_SPEC)
            fill[k, m] = int(lu.L.nnz+lu.U.nnz)
            Bc, Bs = forcing(w, m)
            rows = _rz_rows(tab, m)
            if method == 'adjoint':
                Y, be[k, m] = _adjoint_solve(A, lu, rows)
                Kc, Ks = Y.T@Bc, Y.T@Bs
            else:
                B = np.concatenate([Bc, Bs], axis=1)
                X = lu.solve(B).reshape(B.shape)
                e = [noise_sim._backward_error(A, X[:, j], B[:, j]) for j in range(2*S)]
                be[k, m] = np.maximum(e[:S], e[S:])
                Kc, Ks = rows@X[:, :S], rows@X[:, S:]
            Kord = tab['c'][m][:, None]*Kc+tab['s'][m][:, None]*Ks
            acc = acc+Kord
            if keep_orders:
                Km[k, m] = _finish(Kord, y0, own, detectors, w)
            if m in checkpoints:
                Kcp[checkpoints.index(m), k] = _finish(acc, y0, own, detectors, w)
            del lu
        K[k] = _finish(acc, y0, own, detectors, w)
        clear()
        if not np.all(np.isfinite(K[k])) or not np.all(np.isfinite(be[k])):
            raise FloatingPointError(f'non-finite fv2d r-z kernel at omega = {w}')
    return dict(K=K, K_checkpoints=Kcp, K_orders=Km, y0=y0, backward_error=be, lu_fill=fill,
                weights=weights)


def _rz_common(sys2: System2D, detectors, omega_rad_s, m_max, checkpoints, method,
               inlet_gain):
    _require_rz(sys2, 'rz_kernel')
    if method not in modal.METHODS:
        raise ValueError(f'method must be one of {modal.METHODS}, got {method!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_rz_detectors(sys2, detectors)
    m_max = _m_max(m_max)
    cps = _checkpoint_list(checkpoints, m_max)
    return f_hz, omega, detectors, m_max, cps, _inlet_gain(sys2, inlet_gain)


def _rz_result(sys2, res, f_hz, omega, detectors, m_max, cps, method, ig, sources_desc,
               adv, units) -> dict:
    flags = spectra.band_flags(omega, sys2.verified_band_rad_s)
    above = np.zeros((omega.size, len(adv)), dtype=bool)
    ores = advected_omega_res(sys2)
    if np.any(adv):
        bound = ores['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=res['K'], m_max=m_max,
                orders=list(range(m_max+1)), checkpoints=cps,
                K_checkpoints=res['K_checkpoints'], K_orders=res['K_orders'], y0=res['y0'],
                backward_error=res['backward_error'],
                backward_error_axes=(('f', 'order', 'detector') if method == 'adjoint'
                                     else ('f', 'order', 'source')),
                method=method, inlet_gain=(None if ig is None else ig.tolist()),
                solver=('splu (COLAMD) of the order-m r-z block per (omega, m); ' +
                        ('adjoint: y_d = A_m^{-T} r_d,m' if method == 'adjoint'
                         else 'forward: x = A_m^{-1} b')),
                lu_fill=res['lu_fill'], verified_band_rad_s=sys2.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=ores,
                source_weights=[dict(nodes=v['nodes'], rel_change=v['rel_change'],
                                     method=v['method']) for v in res['weights']],
                orientation='K[f, detector, source], evaluated at omega_rad_s = 2 pi f_hz',
                definition=('K = sum_(m=0)^(m_max) K_m, K_m[d, s] = E_d N_d (c_d,m r_d,m^T '
                            'A_m^{-1} b_c,m,s + s_d,m r_d,m^T A_m^{-1} b_s,m,s); b_c, b_s the '
                            "source's cos and sin order projections, c_d, s_d the detector's "
                            'azimuth factors'),
                units=units, sources=sources_desc,
                detectors=[d.describe() for d in detectors], system=sys2.describe(),
                conventions=spectra.conventions())


def rz_kernel(sys2: System2D, sources, detectors, omega_rad_s, *, m_max, checkpoints=None,
              keep_orders: bool = False, method: str = 'adjoint', inlet_gain=None) -> dict:
    """K[omega, detector, source] on the cylinder by azimuthal orders (card
    P7c, 7D.7) per unit source amplitude: sources modal.DiskSource (a
    DiskShape, point or channel section, times noise_sim.Term /
    noise_field.RemovalTerm axial terms, or a point in z: the axial box,
    rule K1), detectors modal.DiskInCoreDetector (point; the radial cell
    holding r_d), DiskPatchDetector and DiskStandoffDetector (the wall
    current 2 D_g phi_b/dr_b of the wall column; standoff rows R C_m,k of
    modal.standoff_moments). K = sum_(m=0)^(m_max) K_m: per order m one
    splu of the order-m block (shared by cos and sin; a mixed inlet couples
    m = 0 only, a channel loop is per column at every m), the source's order
    projections (rz_source_weights) times each term's forcing on the column
    (its phi0, its salt speed), the detector's azimuth factors. checkpoints:
    orders M at which the partial sums sum_(m <= M) K_m are kept
    (K_checkpoints (C, F, D, S)); keep_orders: the per-order kernels
    K_orders (F, m_max + 1, D, S). Normalization ('own': 1/y0) and
    electronics as kernel. inlet_gain (test keyword of G7c.7): the mixed
    inlet's gain on order 0."""
    f_hz, omega, detectors, m_max, cps, ig = _rz_common(sys2, detectors, omega_rad_s, m_max,
                                                         checkpoints, method, inlet_gain)
    sources = modal._check_disk_sources(sources)
    H = sys2.grid.height_cm
    items = []
    for s in sources:
        s.shape.check(sys2.grid.radius_cm)
        if s.z0_cm is not None and not 0 <= s.z0_cm <= H:
            raise ValueError(f'source {s.name!r}: z0 = {s.z0_cm} cm outside [0, {H:g}]')
        items.append((s.terms, s.z0_cm, s.shape, None))
    res = _rz_core(sys2, detectors, items, omega, m_max, cps, bool(keep_orders), method, ig)
    adv = np.array([s.advected for s in sources])
    units = [[f'({d.unit()}) per unit source amplitude ({noise_sim.UNIT_TEXT[s.unit]})'
              for s in sources] for d in detectors]
    return _rz_result(sys2, res, f_hz, omega, detectors, m_max, cps, method, ig,
                      [s.describe() for s in sources], adv, units)


def rz_propagating_kernel(sys2: System2D, detectors, terms, shapes, omega_rad_s, *, m_max,
                          u_p, window=None, checkpoints=None, keep_orders: bool = False,
                          method: str = 'adjoint', inlet_gain=None) -> dict:
    """The rank-1 factors m[f, d, c] = K_T,c w_c (card P8 8C.4; G7c.9) of
    fields carried along z on disk shapes (e.g. tracer channel sections):
    the term set (noise_sim.Term with the uniform axial shape,
    noise_field.RemovalTerm; one unit, on the column's phi0) on shape c,
    times per axial cell the exact rank-1 propagating factor w_c of
    noise_field.PropagatingCovariance (ell = inf, S_in = 1) at the carrier
    speed u_p[c] (cm/s, > 0, or math.inf) over the axial window (default
    [0, H]), summed over the orders as rz_kernel. The rank-1 detector CSD is
    S_in m m^H. Returns rz_kernel's keys with K (F, D, S) the factors,
    and propagating_unverified (F,) with its record
    propagating_verification (a fission term above advected_omega_res of
    the slowest column, every omega when that bound is undefined; NRH 34)."""
    _refuse_recirculating(sys2, 'fv2d.rz_propagating_kernel')
    _refuse_per_cell(sys2, 'fv2d.rz_propagating_kernel')     # before any argument check (REV-28b9f4c-01)
    f_hz, omega, detectors, m_max, cps, ig = _rz_common(sys2, detectors, omega_rad_s, m_max,
                                                         checkpoints, method, inlet_gain)
    terms = noise_field._check_terms(terms)
    try:
        shapes = tuple(shapes)
    except TypeError:
        raise ValueError('shapes must be a sequence of modal.DiskShape') from None
    if not shapes:
        raise ValueError('shapes must be a nonempty sequence of modal.DiskShape')
    shapes = tuple(modal._check_disk_shape(sh, 'disk shape') for sh in shapes)
    for t in terms:
        if isinstance(t, noise_sim.Term) and t.shape.kind != 'uniform':
            raise ValueError('rz_propagating_kernel takes terms with the uniform axial shape')
    up = np.asarray(u_p, dtype=float)
    if spectra._holds_bool(u_p):
        raise ValueError('u_p must hold real carrier speeds (cm/s), not bool values')
    if up.ndim == 0:
        up = np.full(len(shapes), float(up))
    if up.shape != (len(shapes),) or np.any(np.isnan(up)) or np.any(up <= 0):
        raise ValueError(f'u_p must be one positive carrier speed or one per shape '
                         f'({len(shapes)})')
    view = _views(sys2)[0]
    covs = [noise_field.PropagatingCovariance(view, 1.0, float(v), None, window)
            for v in up]
    items = [(terms, None, sh, cv.factor) for sh, cv in zip(shapes, covs)]
    res = _rz_core(sys2, detectors, items, omega, m_max, cps, bool(keep_orders), method, ig)
    unit = terms[0].unit
    units = [[f'({d.unit()}) per unit field amplitude ({noise_sim.UNIT_TEXT[unit]}), rank-1 '
              'factor' for _ in shapes] for d in detectors]
    out = _rz_result(sys2, res, f_hz, omega, detectors, m_max, cps, method, ig,
                     [dict(shape=sh.describe(), u_p_cm_s=float(v), window_cm=list(cv.window),
                           terms=[t.describe() for t in terms]) for sh, v, cv
                      in zip(shapes, up, covs)], np.zeros(len(shapes), dtype=bool), units)
    out['definition'] = ('m[d, c] = K_T,c w_c summed over the orders: per order the forcing '
                         'of the term set on shape c times w_c,k per axial cell (rank-1 '
                         'propagating factor at u_p[c]); rank-1 CSD S_in m m^H')
    flag, record = _rz_propagating_flags(sys2, terms, omega)
    out['propagating_unverified'] = flag
    out['propagating_verification'] = record
    return out


def _rz_propagating_flags(sys2: System2D, terms, omega: np.ndarray) -> tuple:
    """(propagating_unverified (F,), record) of an r-z propagating field
    (REV-bad5d50-04; NRH 34): True where the term set holds a fission term
    and omega > advected_omega_res of the slowest column (every omega when
    that bound is undefined): the delayed-neutron source carried in the
    void's own pattern rides the upwind precursor rows. The 1-D mesh and
    30 rad/s parts of noise_field._propagating_flags (the 1-D exact-route
    scope) are not applied."""
    fission = any(isinstance(t, noise_sim.Term) and t.kind == 'fission' for t in terms)
    res = advected_omega_res(sys2)
    bound = res['omega_res_rad_s']
    flag = np.zeros(omega.size, dtype=bool)
    if fission:
        flag = np.ones(omega.size, dtype=bool) if bound is None else omega > bound
    record = dict(rule=('propagating_unverified (r-z): a fission term and omega > '
                        'advected_omega_res of the slowest column (every omega when that '
                        'bound is undefined)'),
                  fission_term=fission, advected_omega_res=res,
                  basis=('noise_field._propagating_flags, fission part (NRH 34); the 1-D '
                         'mesh and 30 rad/s parts are the 1-D exact-route scope'))
    return flag, record


# ---------------------------------------------------------------------------
# P8-api: public r-z building blocks (card P8 addendum 2, 2H; wrappers over
# the private helpers above, which are unchanged)
# ---------------------------------------------------------------------------

def _order_index(order, m_max: int) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) \
            or not 0 <= order <= m_max:
        raise ValueError(f'order must be an integer in [0, m_max = {m_max}], got {order!r}')
    return int(order)


def _rz_y0(sys2: System2D, detectors, tab: dict) -> tuple:
    """(y0 (D,) or None, own (D,) bool): _rz_core's static readings and its
    'own' refusals."""
    own = np.array([d.normalization == 'own' for d in detectors])
    y0 = None
    if sys2.phi0 is not None:
        y0 = tab['c'][0]*(_rz_rows(tab, 0)@sys2.pack(sys2.phi0, sys2.c0))
    elif own.any():
        raise ValueError("'own' normalization needs the critical state phi0 (this system "
                         'has a supplied nu_scale)')
    if own.any():
        for d, v in zip(detectors, y0):
            if d.normalization == 'own' and not v > 0:
                raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                                 "positive ('own' normalization)")
    return y0, own


def rz_detector_rows(sys2: System2D, detectors, order: int, *, m_max: int) -> dict:
    """The order-m detector rows of disk detectors on an r-z system (the
    rows rz_kernel uses): rows (D, N) real over the full state (zero on the
    precursor unknowns) without the azimuth factor, cos (D,) and sin (D,)
    the azimuth factors c_d,m and s_d,m (in-core and standoff cos, sin(m
    theta_d); patch R int_arc {cos, sin}(m theta) dtheta), y0 (D,) the
    static readings (None without a critical state) and own (D,) bool (the
    'own' normalization). The order-m response of detector d to a state pair
    (x_c, x_s) of the cos and sin forcings is c_d,m r_d^T x_c + s_d,m r_d^T
    x_s; m_max fixes the standoff moments (as rz_kernel at that m_max);
    0 <= order <= m_max. The rows and y0 carry neither the 'own'
    normalization (1/y0_d) nor the electronics factor E_d(omega): rz_kernel
    applies both to the summed response, and a caller of these rows applies
    them itself."""
    _require_rz(sys2, 'rz_detector_rows')
    detectors = _check_rz_detectors(sys2, detectors)
    m_max = _m_max(m_max)
    m = _order_index(order, m_max)
    tab = _rz_tables(sys2, detectors, m_max)
    y0, own = _rz_y0(sys2, detectors, tab)
    return dict(order=m, m_max=m_max, rows=_rz_rows(tab, m), cos=tab['c'][m].copy(),
                sin=tab['s'][m].copy(), y0=y0, own=own,
                detectors=[d.name for d in detectors],
                layout='(column i, field f, axial cell k) -> (i (G + C) + f) n_z + k')


def _rz_terms(terms) -> tuple:
    try:
        terms = tuple(terms)
    except TypeError:
        raise ValueError('terms must be a sequence of noise_sim.Term or '
                         'noise_field.RemovalTerm') from None
    if not terms or not all(isinstance(t, (noise_sim.Term, noise_field.RemovalTerm))
                            for t in terms):
        raise ValueError('terms must be a nonempty sequence of noise_sim.Term or '
                         'noise_field.RemovalTerm')
    return terms


def rz_shape_forcing(sys2: System2D, terms, shape, omega: float, order: int, *, m_max: int,
                     axial_factor=None) -> dict:
    """The order-m right-hand sides of a term set on a disk shape (the
    forcing rz_kernel uses): cos (N,) and sin (N,) complex, the shape's
    order projections (rz_source_weights at m_max) times each term's forcing
    on the column (its phi0, its salt speed), summed over the terms;
    axial_factor (n_z,) complex (default None: 1) multiplies every axial
    cell k of every column (e.g. the rank-1 propagating factor w of P8).
    Also omega, order, m_max and source_weights (nodes, rel_change,
    method). A modal.DiskSource with z0_cm is not covered: rz_kernel
    replaces the term's axial shape by the box 1/dz_k of the cell holding
    z0 (rule K1), which this function does not do; pass that box as
    axial_factor only if the term's own shape is uniform."""
    _require_rz(sys2, 'rz_shape_forcing')
    terms = _rz_terms(terms)
    shape = modal._check_disk_shape(shape, 'disk shape')
    shape.check(sys2.grid.radius_cm)
    m_max = _m_max(m_max)
    m = _order_index(order, m_max)
    w = _check_noise_omega(omega)
    fac = None
    if axial_factor is not None:
        a = np.asarray(axial_factor, dtype=complex)
        if a.shape != (sys2.nz,) or not np.all(np.isfinite(a)):
            raise ValueError(f'axial_factor must be a finite ({sys2.nz},) array (one value '
                             'per axial cell)')
        fac = (lambda _w, a=a: a)
    forcing, _, weights = _rz_forcing_fn(sys2, [(terms, None, shape, fac)], m_max)
    Bc, Bs = forcing(w, m)
    return dict(omega=w, order=m, m_max=m_max, cos=Bc[:, 0], sin=Bs[:, 0],
                source_weights=dict(nodes=weights[0]['nodes'],
                                    rel_change=weights[0]['rel_change'],
                                    method=weights[0]['method']),
                layout='(column i, field f, axial cell k) -> (i (G + C) + f) n_z + k')


def rz_element_kernels(sys2: System2D, detectors, terms, shapes, omega_rad_s, *, m_max,
                       checkpoints=None, inlet_gain=None) -> dict:
    """Element kernels of term sets on disk shapes (card P8 addendum 2,
    2H.1): E[f, d, s, k], the response of detector d to the term set (one
    amplitude unit; noise_sim.Term with the uniform axial shape,
    noise_field.RemovalTerm) on shape s forced in axial cell k alone, per
    unit field amplitude, summed over the orders m = 0..m_max (adjoint
    route: per omega and order one splu of the order-m block, y_d = A_m^{-T}
    r_d,m by the transposed solve; E_m[d, s, k] = c_d,m sum_(i, f) y_d b_c +
    s_d,m sum_(i, f) y_d b_s over the unknowns of axial cell k), with 'own'
    normalization and electronics as rz_kernel. For a field carried along z
    with the rank-1 factor w_s (n_z,), E[f, :, s] @ w_s is
    rz_propagating_kernel's m[f, :, s] (to roundoff: the sum over k is taken
    last). checkpoints: orders M at which the partial sums are kept
    (E_checkpoints (C, F, D, S, n_z)). Returns E, E_checkpoints, y0,
    backward_error (F, m_max + 1, D) (componentwise, against A_m^T), lu_fill
    (F, m_max + 1) and rz_kernel's metadata keys."""
    _require_rz(sys2, 'rz_element_kernels')
    f_hz, omega, detectors, m_max, cps, ig = _rz_common(sys2, detectors, omega_rad_s, m_max,
                                                         checkpoints, 'adjoint', inlet_gain)
    terms = noise_field._check_terms(terms)
    try:
        shapes = tuple(shapes)
    except TypeError:
        raise ValueError('shapes must be a sequence of modal.DiskShape') from None
    if not shapes:
        raise ValueError('shapes must be a nonempty sequence of modal.DiskShape')
    shapes = tuple(modal._check_disk_shape(sh, 'disk shape') for sh in shapes)
    for sh in shapes:
        sh.check(sys2.grid.radius_cm)
    tab = _rz_tables(sys2, detectors, m_max)
    y0, own = _rz_y0(sys2, detectors, tab)
    items = [(terms, None, sh, None) for sh in shapes]
    forcing, clear, weights = _rz_forcing_fn(sys2, items, m_max)
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    P = nx*(G+C)
    D, S, M1 = len(detectors), len(shapes), m_max+1
    E = np.empty((omega.size, D, S, nz), dtype=complex)
    Ecp = np.empty((len(cps), omega.size, D, S, nz), dtype=complex)
    be = np.zeros((omega.size, M1, D))
    fill = np.zeros((omega.size, M1), dtype=np.int64)
    p = sys2._p
    for k, w in enumerate(omega):
        w = float(w)
        args = (sys2.grid, p, sys2.precursors, sys2.profile, sys2.inlet, sys2.loop_time_s,
                sys2.return_fraction, sys2.faces_x, sys2.faces_z, sys2.critical_nu_sigma_f, w)
        base_open = _assemble_base(*args, ig, mixed=False, plenum=sys2.plenum)
        acc = np.zeros((D, S, nz), dtype=complex)
        for m in range(M1):
            if m == 0:
                A = (_assemble_base(*args, ig, mixed=True, plenum=sys2.plenum)
                     if sys2.inlet in ('mixed', 'plenum') else base_open)
            else:
                A = _add_order(sys2.grid, p, sys2.C, base_open, m)
            lu = spla.splu(A, permc_spec=PERMC_SPEC)
            fill[k, m] = int(lu.L.nnz+lu.U.nnz)
            Bc, Bs = forcing(w, m)
            Y, be[k, m] = _adjoint_solve(A, lu, _rz_rows(tab, m))
            Yr = Y.reshape(P, nz, D)
            Em = tab['c'][m][:, None, None]*np.einsum('pkd,pks->dsk', Yr, Bc.reshape(P, nz, S))
            if np.any(Bs):
                Em = Em+tab['s'][m][:, None, None]*np.einsum('pkd,pks->dsk', Yr,
                                                             Bs.reshape(P, nz, S))
            acc = acc+Em
            if m in cps:
                Ecp[cps.index(m), k] = _finish(acc, y0, own, detectors, w)
            del lu
        E[k] = _finish(acc, y0, own, detectors, w)
        clear()
        if not np.all(np.isfinite(E[k])) or not np.all(np.isfinite(be[k])):
            raise FloatingPointError(f'non-finite fv2d r-z element kernel at omega = {w}')
    res = dict(K=E, K_checkpoints=Ecp, K_orders=None, y0=y0, backward_error=be, lu_fill=fill,
               weights=weights)
    unit = terms[0].unit
    units = [[f'({d.unit()}) per unit field amplitude ({noise_sim.UNIT_TEXT[unit]}) in axial '
              'cell k' for _ in shapes] for d in detectors]
    out = _rz_result(sys2, res, f_hz, omega, detectors, m_max, cps, 'adjoint', ig,
                     [dict(shape=sh.describe(), terms=[t.describe() for t in terms])
                      for sh in shapes], np.zeros(len(shapes), dtype=bool), units)
    out['E'] = out.pop('K')
    out['E_checkpoints'] = out.pop('K_checkpoints')
    out.pop('K_orders')
    out['orientation'] = ('E[f, detector, shape, axial cell k], evaluated at omega_rad_s = '
                          '2 pi f_hz')
    out['definition'] = ('E[d, s, k] = sum_(m=0)^(m_max) E_d N_d (c_d,m y_d,m^T b_c,m,s,k + '
                         's_d,m y_d,m^T b_s,m,s,k), y_d,m = A_m^{-T} r_d,m, b_.,m,s,k the order-m '
                         'forcing of the term set on shape s restricted to axial cell k; '
                         "E[f, :, s] @ w_s = rz_propagating_kernel's m")
    return out


def _column_set(columns, nx: int) -> np.ndarray:
    if isinstance(columns, (bool, np.bool_)):
        raise ValueError('columns must be a sequence of column indices')
    a = np.atleast_1d(np.asarray(columns))
    if a.ndim != 1 or a.size == 0 or spectra._holds_bool(columns) \
            or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('columns must be a nonempty sequence of integer column indices')
    if np.any(a < 0) or np.any(a >= nx) or np.unique(a).size != a.size:
        raise ValueError(f'columns must be distinct indices in [0, {nx})')
    return np.sort(a.astype(np.int64))


def block_velocity_derivative(sys2: System2D, omega: float, columns, *, order: int = 0,
                              inlet_gain=None) -> sp.csc_matrix:
    """sum_(i in columns) dA/du_i (N, N) complex csc, exact: the derivative
    of System2D.block(omega, order=order, inlet_gain=inlet_gain) when the
    salt speed of every listed column moves by the same amount (e.g. a
    ring of ring_profile). The upwind precursor rows of
    coupled_block_arrays are linear in u_i (diagonal 1/dz_k, subdiagonal
    -1/dz_k, a channel inlet -h_i/dz_0 with the loop time held); a 'mixed'
    inlet (order 0 only) adds the derivative of -(u_i/dz_0) h_c w_j, w_j =
    u_j A_j/sum_k u_k A_k: -(h_c/dz_0) ([i in set] w_j + u_i ([j in set]
    A_j - w_j sum_(l in set) A_l)/sum_k u_k A_k). Fission, the neutron rows
    and the transverse coupling do not depend on u, so at omega = 0 this is
    also the derivative of removal_block and steady_block. Both geometries
    (x-z: order 0)."""
    if not isinstance(sys2, System2D):
        raise ValueError('block_velocity_derivative: the system must be an fv2d System2D')
    _refuse_recirculating(sys2, 'block_velocity_derivative')
    if sys2.inlet == 'plenum':
        raise ValueError(f"block_velocity_derivative is refused with a 'plenum' inlet "
                         f'({PLENUM_CARD}): its bypass and tank gains are not differentiated')
    w = float(omega)
    if not (np.isfinite(w) and w >= 0):
        raise ValueError('omega must be finite and >= 0')
    order = _order(sys2.grid, order)
    ig = _inlet_gain(sys2, inlet_gain)
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    F = G+C
    N = nx*F*nz
    cols = _column_set(columns, nx)
    hit = [int(i) for i in cols if int(i) in sys2.stagnant_columns]
    if hit:
        raise ValueError(f'block_velocity_derivative: the stagnant column(s) {hit} '
                         f'({STAGNANT_CARD}) are in the set; a stagnant column is assembled '
                         'without advection, and dA/du there is not the flowing block\'s')
    dz = np.asarray(sys2.grid.z_mesh.cell_widths, dtype=float)
    rows, cc, vals = [], [], []
    kk = np.arange(nz)
    for i in cols:
        for c, pre in enumerate(sys2.precursors):
            base = int(i)*F*nz+(G+c)*nz
            rows.append(base+kk)
            cc.append(base+kk)
            vals.append((1.0/dz).astype(complex))
            if nz > 1:
                rows.append(base+kk[1:])
                cc.append(base+kk[:-1])
                vals.append((-1.0/dz[1:]).astype(complex))
            if sys2.inlet == 'channel':
                h = transport.loop_transfer(w, float(pre['lambda']), float(sys2.loop_time_s[i]),
                                            sys2.return_fraction)
                rows.append(np.array([base]))
                cc.append(np.array([base+nz-1]))
                vals.append(np.array([-complex(h)/dz[0]]))
    if sys2.inlet == 'mixed' and C and order == 0:
        u = np.asarray(sys2.profile, dtype=float)
        A = sys2.grid.column_areas()
        Q = float(np.sum(u*A))
        wts = mixed_weights(sys2.grid, u)
        ins = np.zeros(nx)
        ins[cols] = 1.0
        AS = float(np.sum(A[cols]))
        # d w_j/d(set) and the per-(i, j) derivative of rate0_i w_j
        dwj = (ins*A-wts*AS)/Q
        dE = ins[:, None]*wts[None, :]+u[:, None]*dwj[None, :]
        ii, jj = np.meshgrid(np.arange(nx), np.arange(nx), indexing='ij')
        for c, pre in enumerate(sys2.precursors):
            h = (transport.loop_transfer(w, float(pre['lambda']), sys2.loop_time_s,
                                         sys2.return_fraction)
                 if ig is None else complex(ig[c]))
            rows.append((ii*F*nz+(G+c)*nz).ravel())
            cc.append((jj*F*nz+(G+c)*nz+nz-1).ravel())
            vals.append((-(complex(h)/dz[0])*dE).ravel())
    if rows:
        out = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cc))),
                            shape=(N, N), dtype=complex)
    else:
        out = sp.csc_matrix((N, N), dtype=complex)
    out.sum_duplicates()
    out.sort_indices()
    return out


def column_view(sys2: System2D, i: int):
    """The 1-D view of column i (noise_sim.NoiseSystem, flowing: the column's
    salt speed u_i, the physical sigma_a, s nu_sigma_f, the column's phi0;
    the same cached object the term forcings use), e.g. the system of
    inverse.flow.void_speed_model for element kernels on the axial cells of
    a column. Its loop is never used. Both geometries. Per-cell media (card
    TASK-20261201-01 R4b1): a noise_sim.CellSystem (the column's per-cell
    arrays at s nu_sigma_f, scatter (G, G, n_z), chi_prompt (G, n_z), its
    salt speed, its phi0 (zero without a critical state), open inlet, the
    faces faces_z; cached; its D is the axial D, D_z[:, i, :] for
    anisotropic media, card TASK-20261201-01 R4b2-0); ValueError for a
    column without fission (a CellSystem needs fission)."""
    if not isinstance(sys2, System2D):
        raise ValueError('column_view: the system must be an fv2d System2D')
    _refuse_recirculating(sys2, 'column_view')
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) \
            or not 0 <= i < sys2.nx:
        raise ValueError(f'i must be a column index in [0, {sys2.nx}), got {i!r}')
    if int(i) in sys2.stagnant_columns:
        raise ValueError(f'column_view: column {int(i)} is stagnant ({STAGNANT_CARD}); a 1-D '
                         'view is a flowing system (u > 0)')
    if not sys2.per_cell:
        return _views(sys2)[int(i)]
    i = int(i)
    cache = sys2._cache.setdefault('cell_systems', {})
    if i not in cache:
        v = _views(sys2)[i]
        if not np.any(v.arrays['nu_sigma_f'] > 0):
            raise ValueError(f'column_view: column {i} has no fission (nu_sigma_f = 0 in every '
                             f'cell); a noise_sim.CellSystem needs fission ({CELLS_CARD})')
        a = v.arrays
        cache[i] = noise_sim.CellSystem(
            sys2.grid.z_mesh, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], v.u,
            list(sys2.precursors), v.phi0, sys2.verified_band_rad_s, None, 1.0, a['scatter'],
            a['chi_prompt'], sys2.G, sys2.faces_z, sys2.name)
    return cache[i]


# ---------------------------------------------------------------------------
# C2a: column element kernels and column fields with partial coherence (card
# TASK-20261202-07 C2a)
# ---------------------------------------------------------------------------

def _flowing_columns(sys2: System2D, columns, what: str, *, carried: bool = True) -> np.ndarray:
    """The sorted column indices of a column field: None, every flowing
    column; else distinct indices in [0, n_x), a stagnant one refused
    (ValueError naming the card). carried: the caller carries a pattern along
    the columns at their salt speeds (column_field_csd, composition's column
    transfer), refused on a recirculating system (card TASK-20261202-07
    F3b1); False for the ring-cell element kernels, which do not."""
    if carried:
        _refuse_recirculating(sys2, what)
    if columns is None:
        cols = np.flatnonzero(np.asarray(sys2.profile) > 0).astype(np.int64)
        if not cols.size:
            raise ValueError(f'{what}: every column is stagnant ({STAGNANT_CARD}); a column '
                             'field is carried by the salt')
        return cols
    cols = _column_set(columns, sys2.nx)
    hit = [int(i) for i in cols if int(i) in sys2.stagnant_columns]
    if hit:
        raise ValueError(f'{what}: the stagnant column(s) {hit} ({STAGNANT_CARD}) are in '
                         f'columns; a column field is carried by the salt of flowing columns '
                         f'only ({PLENUM_CARD})')
    return cols


def _element_columns(sys2: System2D, detectors, terms, w: float, cols: np.ndarray,
                     rz_tab=None) -> tuple:
    """((D, n_c, n_z) element kernel of the term set (summed over the terms) on
    the cells of the listed whole columns, backward errors (D,)) at omega w:
    the adjoint y_d = A_0^{-T} r_d (order 0, the system's inlet), the forcing
    of each term with weight 1 on the listed columns and 0 elsewhere, 'own'
    normalization and electronics. x-z: the detector rows of kernel; r-z
    (rz_tab, the order-0 tables): the order-0 rows times the azimuth factor
    c_d,0 (a full annulus projects onto order 0 alone, weight 1)."""
    G, C, nx, nz = sys2.G, sys2.C, sys2.nx, sys2.nz
    if rz_tab is None:
        rows, y0, own = _rows_y0(sys2, detectors)
        az = None
    else:
        rows = _rz_rows(rz_tab, 0)
        y0, own = _rz_y0(sys2, detectors, rz_tab)
        az = rz_tab['c'][0]
    A = sys2.block(w)
    lu = spla.splu(A, permc_spec=PERMC_SPEC)
    Y, be = _adjoint_solve(A, lu, rows)
    f = np.zeros(nx)
    f[cols] = 1.0
    b = np.zeros(sys2.n_unknowns, dtype=complex)
    for t in terms:
        b = b+_term_vector(sys2, t, None, f, w)
    D = len(detectors)
    E = (Y*b[:, None]).T.reshape(D, nx, G+C, nz).sum(axis=2)[:, cols, :]
    if az is not None:
        E = az[:, None, None]*E
    E = _finish(E, y0, own, detectors, w)
    if not np.all(np.isfinite(E)) or not np.all(np.isfinite(be)):
        raise FloatingPointError(f'non-finite fv2d column element kernel at omega = {w}')
    return E, be, int(lu.L.nnz+lu.U.nnz), y0


def rz_column_element_kernels(sys2: System2D, detectors, terms, omega_rad_s, *,
                              columns=None) -> dict:
    """Ring-cell element kernels on an r-z system (card TASK-20261202-07 C2a):
    E[f, d, a, k], the response of detector d (modal.DiskInCoreDetector
    point, DiskPatchDetector, DiskStandoffDetector) to the term set
    (noise_sim.Term with the uniform axial shape, noise_field.RemovalTerm; one
    amplitude unit, on the column's phi0) forced in ring cell (columns[a], k)
    alone, per unit field amplitude. A full annulus is axisymmetric, so only
    order 0 enters: one splu of the order-0 block per omega (the system's
    inlet: a 'mixed' or 'plenum' coupling included), y_d = A_0^{-T} r_d,0 by
    the transposed solve, E[d, a, k] = E_d N_d c_d,0 sum_f y_d b over the
    unknowns of cell (columns[a], k); c_d,0 the order-0 azimuth factor (1
    in-core and standoff, R w for a patch), 'own' normalization (1/y0_d) and
    electronics as rz_kernel. sum_a E[f, :, a, :] over the columns of a
    centered disk is rz_element_kernels on that disk (whose orders >= 1 are
    exactly 0). columns: None (every flowing column) or column indices; a
    stagnant column is refused. Per-cell systems are taken. Returns E,
    columns (sorted increasing, whatever the order given; axis a of E
    follows the returned columns), y0, backward_error (F, D)
    (componentwise, against A_0^T), lu_fill (F,), the band flags and the
    descriptions."""
    _require_rz(sys2, 'rz_column_element_kernels')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    detectors = _check_rz_detectors(sys2, detectors)
    terms = noise_field._check_terms(terms)
    cols = _flowing_columns(sys2, columns, 'rz_column_element_kernels', carried=False)
    tab = _rz_tables(sys2, detectors, 0)
    D = len(detectors)
    E = np.empty((omega.size, D, cols.size, sys2.nz), dtype=complex)
    be = np.empty((omega.size, D))
    fill = np.empty(omega.size, dtype=np.int64)
    y0 = None
    for k, w in enumerate(omega):
        E[k], be[k], fill[k], y0 = _element_columns(sys2, detectors, terms, float(w), cols, tab)
    unit = terms[0].unit
    return dict(omega_rad_s=omega, f_hz=f_hz, E=E, columns=cols.tolist(), y0=y0,
                azimuth_factor=tab['c'][0].copy(), backward_error=be,
                backward_error_axes=('f', 'detector'), lu_fill=fill,
                verified_band_rad_s=sys2.verified_band_rad_s,
                **spectra.band_flags(omega, sys2.verified_band_rad_s),
                orientation=('E[f, detector, a, axial cell k] (ring cell (columns[a], k)), '
                             'evaluated at omega_rad_s = 2 pi f_hz'),
                definition=('E[d, a, k] = E_d N_d c_d,0 y_d,0^T b_(a,k), y_d,0 = A_0^{-T} r_d,0, '
                            'b_(a,k) the forcing of the term set on the full annulus of column '
                            'columns[a] restricted to axial cell k (order 0 only)'),
                units=[f'({d.unit()}) per unit field amplitude ({noise_sim.UNIT_TEXT[unit]}) '
                       'in ring cell (a, k)' for d in detectors],
                amplitude_unit=unit, terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=sys2.describe(),
                card=PLENUM_CARD, conventions=spectra.conventions())


def _column_factor(factor, n_c: int):
    """factor -> a function omega -> (n_c, q) complex, finite (q >= 1): a
    callable omega -> (n_c, q) or a fixed (n_c, q) array."""
    def check(a, what):
        if spectra._holds_bool(a):
            raise ValueError(f'{what} must be a finite complex ({n_c}, q) array')
        try:
            v = np.array(a, dtype=complex)
        except (TypeError, ValueError):
            raise ValueError(f'{what} must be a finite complex ({n_c}, q) array') from None
        if v.ndim != 2 or v.shape[0] != n_c or v.shape[1] < 1 or not np.all(np.isfinite(v)):
            raise ValueError(f'{what} must be a finite complex ({n_c}, q) array, q >= 1 (one '
                             f'row per listed column), got shape {v.shape}')
        return v
    if callable(factor):
        return (lambda w: check(factor(w), f'factor({w:g})')), 'callable'
    fixed = check(factor, 'factor')
    fixed.setflags(write=False)
    return (lambda w: fixed), 'fixed'


def column_field_csd(sys2: System2D, detectors, terms, columns, factor, omega_rad_s, *,
                     noise_csd=None) -> dict:
    """Detector CSD S_y[f, i, j] = E[Y_i conj(Y_j)] (one-sided per Hz) of
    fields carried along z in the listed flowing columns with partially
    coherent column amplitudes (card TASK-20261202-07 C2a; both geometries):
    column columns[a] carries over [0, H] at its own salt speed u_a the
    amplitude a_a(omega) = (F(omega) xi)_a, xi white with unit one-sided
    per-Hz identity CSD, so the column CSD is S_col = F F^H. factor: a
    callable omega -> (n_c, q) complex or a fixed (n_c, q) array (n_c =
    len(columns)); row a of F belongs to column columns[a]. Per column q
    of F the factor is

        m_q = K_T (F[:, q] (x) w1),   S_y = sum_q m_q m_q^H + S_e,

    w1_k(u_a) the exact rank-1 cell factor of
    noise_field.PropagatingCovariance (ell = inf, S_in = 1, window [0, H]) at
    u_a, K_T (D, n_c n_z) the element kernel of the term set (noise_sim.Term
    with the uniform axial shape, noise_field.RemovalTerm) on the cells of
    the listed whole columns (x-z: the element kernel of element_kernels on
    whole columns, modal InCoreDetector and PatchDetector; r-z:
    rz_column_element_kernels, disk detectors), never the product
    K_T (w w^H) K_T^H. noise_csd: optional (F, D, D) S_e. The result passes
    spectra.check_csd. columns: None (every flowing column, increasing)
    or strictly increasing column indices (an unsorted or repeated list is
    refused, ValueError, so the rows of F cannot be paired with other
    columns than the caller's); a stagnant column is refused. Per-cell
    systems are taken. No finite ell and no carrier override.

    Returns f_hz, omega_rad_s, S_y, S_e, detector_noise, apsd, coherence,
    phase, the band flags, factors m (F, D, q), S_col (F, n_c, n_c),
    column_coherence (F, n_c, n_c) |S_col,ij|^2/(S_col,ii S_col,jj) (NaN where
    a diagonal is 0), propagating_unverified (F,) with its record
    propagating_verification (x-z: noise_field._propagating_flags on the
    slowest listed column, field_csd's rule; r-z: _rz_propagating_flags),
    backward_error (F, D), field_columns, column_speeds_cm_s, the term,
    detector and system descriptions."""
    if not isinstance(sys2, System2D):
        raise ValueError('column_field_csd: the system must be an fv2d System2D')
    _refuse_recirculating(sys2, 'column_field_csd')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    rz = sys2.grid.geometry == 'rz'
    detectors = (_check_rz_detectors(sys2, detectors) if rz
                 else modal._check_detectors(detectors))
    terms = noise_field._check_terms(terms)
    cols = _flowing_columns(sys2, columns, 'column_field_csd')
    if columns is not None and not np.array_equal(
            np.atleast_1d(np.asarray(columns)).astype(np.int64), cols):
        raise ValueError('column_field_csd: columns must be strictly increasing (row a of '
                         f'factor belongs to columns[a]), got {np.asarray(columns).tolist()} '
                         f'({PLENUM_CARD})')
    n_c, nz = cols.size, sys2.nz
    fac, fac_kind = _column_factor(factor, n_c)
    views = _views(sys2)
    speeds = np.asarray(sys2.profile, dtype=float)[cols]
    covs = {}
    for c, u in zip(cols, speeds):
        if float(u) not in covs:
            covs[float(u)] = noise_field.PropagatingCovariance(views[int(c)], 1.0, float(u))
    tab = _rz_tables(sys2, detectors, 0) if rz else None
    D = len(detectors)
    S = np.empty((omega.size, D, D), dtype=complex)
    Scol = np.empty((omega.size, n_c, n_c), dtype=complex)
    m_all = []
    be = np.empty((omega.size, D))
    for i, w in enumerate(omega):
        w = float(w)
        Fw = fac(w)
        if i and Fw.shape[1] != m_all[0].shape[1]:
            raise ValueError('factor: the number of columns q must not change with omega')
        E, be[i], _, _ = _element_columns(sys2, detectors, terms, w, cols, tab)
        K = E.reshape(D, n_c*nz)
        W1 = np.array([covs[float(u)].factor(w) for u in speeds])         # (n_c, n_z)
        q = Fw.shape[1]
        m = np.empty((D, q), dtype=complex)
        Sw = np.zeros((D, D), dtype=complex)
        Sc = np.zeros((n_c, n_c), dtype=complex)
        for j in range(q):
            m[:, j] = K@(Fw[:, j][:, None]*W1).ravel()
            Sw = Sw+np.outer(m[:, j], m[:, j].conj())
            Sc = Sc+np.outer(Fw[:, j], Fw[:, j].conj())
        m_all.append(m)
        S[i] = Sw
        Scol[i] = Sc
    m_all = np.array(m_all)
    if noise_csd is not None:
        e = spectra.check_csd(noise_csd, 'detector noise CSD S_e')
        if e.shape != S.shape:
            raise ValueError(f'detector noise CSD must be {S.shape}, got {e.shape}')
        S = S+e
    S = spectra.check_csd(S, 'detector CSD S_y')
    s_e = np.zeros(S.shape, dtype=complex) if noise_csd is None else e.copy()
    dg = np.real(np.diagonal(Scol, axis1=1, axis2=2))
    den = dg[:, :, None]*dg[:, None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        coh = np.where(den > 0, np.abs(Scol)**2/np.where(den > 0, den, 1.0), np.nan)
    if rz:
        flag, record = _rz_propagating_flags(sys2, terms, omega)
    else:
        slow = int(cols[np.argmin(speeds)])
        flag, record = noise_field._propagating_flags(
            views[slow], terms, covs[float(sys2.profile[slow])], omega)
        record = dict(record, slowest_column=slow)
    lo, hi = sys2.verified_band_rad_s
    unit = terms[0].unit
    return dict(f_hz=f_hz, omega_rad_s=omega, S_y=S, S_e=s_e,
                detector_noise=noise_csd is not None, apsd=spectra.apsd(S),
                coherence=spectra.coherence(S), phase=spectra.phase(S),
                conventions=spectra.conventions(),
                **spectra.band_flags(omega, sys2.verified_band_rad_s),
                verified_band_rad_s=(lo, hi),
                verified_band_hz=(lo/spectra.TWO_PI, hi/spectra.TWO_PI),
                factors=m_all, S_col=Scol, column_coherence=coh,
                propagating_unverified=flag, propagating_verification=record,
                backward_error=be, backward_error_axes=('f', 'detector'),
                field_columns=cols.tolist(), column_speeds_cm_s=speeds.tolist(),
                factor_kind=fac_kind, amplitude_unit=unit,
                amplitude_unit_text=noise_sim.UNIT_TEXT[unit],
                column_field=dict(
                    model=('column a carries the amplitude (F xi)_a along z at its salt speed '
                           'u_a over [0, H] (ell = inf per column); xi white, unit one-sided '
                           'per-Hz identity CSD; S_col = F F^H'),
                    cell_factor=('w1_k(u_a) = exp(-i k x_m,k) sinc(k dz_k/2), k = omega/u_a '
                                 '(noise_field.PropagatingCovariance, ell = inf, S_in = 1)'),
                    stored='one-sided per Hz', card=PLENUM_CARD),
                definition=('S_y = sum_q m_q m_q^H + S_e, m_q = K_T (F[:, q] (x) w1); '
                            'K_T[d, (a, k)] the element kernel on cell (columns[a], k)'),
                terms=[t.describe() for t in terms],
                detectors=[d.describe() for d in detectors], system=sys2.describe())
