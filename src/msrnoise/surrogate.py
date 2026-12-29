"""Diffusion-surrogate data sets: the labeled artifact and its adapters.

A surrogate set is multigroup diffusion data condensed and homogenized
from a continuous-energy (CE) OpenMC run with ``openmc.mgxs`` over the
axial slices of a 1-D slab (layout ``'z'``), the cells of an x-z grid
(layout ``'xz'``, y integrated) or the ring-slice cells of an r-z grid
(layout ``'rz'``, azimuth integrated). It is a
MODEL: CE neutronics condensed
and homogenized into diffusion theory, labeled ``model_fidelity =
'diffusion_surrogate'`` (the only value accepted) and carrying the list
of its approximations (``APPROXIMATIONS``). The rule that every record states
that label, its generator, its sha256, its normalization, and those
approximations is cited as D13 below and in the messages. It is not an
MPACT result. Agreement of a surrogate with the CE run in a static
quantity (k, fission source) is static agreement only and verifies no
frequency response.

Artifact: a directory holding ``surrogate.npz`` and ``manifest.json``,
the manifest written last (the completion marker). The npz is written
deterministically (fixed zip member times, stored members), so its
sha256 is a function of the content for a given numpy ``.npy`` writer and
Python ``zipfile``: ``SurrogateSet.sha256`` of a set in memory equals the
sha256 of the file ``write`` writes. The manifest holds that sha256, every
npz member's sha256 (of its ``.npy`` bytes), shape and dtype, the metadata
and ``labels()``. ``read`` verifies every sha256, shape and dtype, the
metadata and the labels against the set, and re-validates the set; it
refuses every malformed artifact with a ValueError (a zip, .npy or JSON
error chained as its cause), within the limits below. It accepts only the
values and types ``write`` writes and converts nothing: format_version,
the counts regions, groups and families, and the seeds are JSON integers,
not booleans or floats; the manifest's metadata equals the npz metadata
as JSON text (keys sorted), so 1, 1.0 and true differ; float members, the
group and spatial edges included, are ``<f8``, ``chi_fallback`` is
``|b1`` with bytes 0 and 1, the metadata a 0-d ``<U`` string. It does not
require ``write``'s bytes. These encodings carry the same values and are
read as they are: a ``.npy`` format 2.0 header (``write`` writes 1.0;
every other version is refused); a member in Fortran order
(``fortran_order: True`` with Fortran-layout bytes, read into an
F-contiguous array of the same values; ``write`` writes C order); another
header dict text that numpy parses to the same shape and dtype (key
order, padding, ``'f8'`` or ``'<d'`` for ``'<f8'``); a wider ``<U``
metadata dtype padded with NULs; the manifest and the metadata member as
other JSON text of the same data; another zip container that Python's
``zipfile`` reads (e.g. other member order and times, a comment, or
deflate, bzip2, or lzma members). Keys that ``write`` does not write are
ignored: in the manifest, in an arrays entry, and in the metadata (the
npz metadata member and its manifest copy, once the two agree as JSON
text). A set read from such a file keeps that file's sha256
(``SurrogateSet.sha256`` and ``labels()``); ``write`` writes the set in
its own encoding, under another sha256. Each ``.npy`` header is checked
against the manifest entry and the member's data length before any array
is made, so no declared shape allocates more than the member holds;
every header dimension must be a Python int, not a bool, from 0 to
numpy's largest (2**63 - 1 on a 64-bit host). JSON data in the
provenance nest at most 64 levels, in memory too (an ignored metadata
key is not held to that bound). Limits: the npz file is read into memory
whole, and a member is inflated to its zip-declared size before its
sha256 is checked (``write`` stores members uncompressed, so only a
hand-made compressed member costs more than the file); a JSON key given
twice keeps its last value (Python ``json``); provenance values other
than those V7 checks are untyped JSON (e.g. ``particles: 1000.0`` stays
a float); ``write`` writes native float64, so on a big-endian host
``read`` refuses ``write``'s own files. ``write`` refuses a directory
that is not empty (append-only).

Arrays (each float array with a ``<name>_std`` partner of the same
shape, the standard deviation of the mean, >= 0; zeros when not given).
R regions, G groups, C precursor families:

* per region and group (R, G): ``D``, ``v``, ``sigma_a`` (reduced
  absorption), ``sigma_t`` (diagnostic), ``nu_sigma_f``, ``chi_prompt``
  (each row a spectrum), ``flux`` (CE, per source neutron);
  ``scatter`` (R, G, G) as ``scatter[r, to, from]``;
  ``fission_production`` (R,) (CE, per source neutron);
* global precursors: ``beta`` (C, G) by FISSIONING group h,
  ``beta[i, h]`` (flowing's convention), ``chi_delayed`` (C, G) by birth
  group, ``lambda`` (C,) (attribute ``lambda_``) strictly increasing;
* diagnostics: ``beta_region`` (R, C, G), ``lambda_region`` (R, C) (0
  where a region has no fission), ``chi_fallback`` (R,) bool (a region
  without fission given the global chi-prompt), and for the 'z' layout
  optionally ``axial_current`` (R + 1, G), the CE axial net currents on
  the slice faces;
* optional, 'z' layout only:
  ``transverse_leakage`` (R, G), finite and >= 0 (1/cm), a removal
  Sigma_L per slice and group (the CE leakage through the lateral surface
  over the slice flux). The field stays separate from ``sigma_a`` (the
  reduced absorption); every solver adapter gives the solvers
  ``sigma_a + transverse_leakage`` (below);
* optional, 'rz' layout only: ``D_z`` (R,
  G), finite and > 0, the axial diffusion coefficient (a diagonal
  diffusion tensor per cell: ``D`` radial and azimuthal, ``D_z`` axial). A
  set without it is isotropic. Written only when present, so a 'z' or
  'xz' set keeps its npz members and bytes.

Metadata: ``group_edges_ev`` (G + 1, strictly decreasing: group 0 is
the highest energy), ``group_structure``,
``layout`` with ``z_edges_cm`` (R + 1, 'z'; Nz + 1, 'xz') and
``x_edges_cm`` (Nx + 1, 'xz' only; region r = iz * Nx + ix, x fastest,
the OpenMC mesh-bin order), ``r_edges_cm`` (N_r + 1, 'rz' only, required
there; r_edges_cm[0] exactly 0.0, finite, strictly increasing; region r =
iz * N_r + ir, r fastest, the OpenMC cylindrical-mesh bin order with one
azimuthal bin; N_r * N_z = R; written only when present), ``model_fidelity``, ``approximations`` and
``provenance`` (every key of ``PROVENANCE_KEYS``; the sha256 keys of
``PROVENANCE_SHA256_KEYS`` and every ``statepoint_sha256`` entry 64
lowercase hex digits; ``seeds`` one integer per state point).

Validation (``SurrogateSet`` construction and ``read``), each a
ValueError: V1 shapes; V2 D, v > 0 and finite, sigma_a, nu_sigma_f,
scatter >= 0 and finite; V3 every chi_prompt row and chi_delayed row
>= 0 with |sum - 1| <= 1e-12, never renormalized (one group: chi_prompt
exactly 1.0, flowing's rule); V4 beta >= 0 with sum_i beta_ig < 1 in
every group g (operators.check_precursors), lambda > 0 and strictly
increasing; V5 group_edges_ev G + 1 finite, >= 0 and strictly
decreasing; V6 model_fidelity other than 'diffusion_surrogate'; V7 a
missing provenance key or a malformed sha256; V8 a std array negative,
non-finite or of another shape; V9 no region with nu_sigma_f > 0; V10 any
NaN. Also refused: non-finite or negative sigma_t, flux,
fission_production, beta_region and lambda_region, a non-finite
axial_current, a non-finite or negative transverse_leakage or one on the
'xz' layout, spatial edges not strictly increasing; on 'rz':
x_edges_cm, axial_current or transverse_leakage given, r_edges_cm missing,
r_edges_cm[0] other than 0.0 or N_r N_z != R; r_edges_cm or D_z on a 'z'
or 'xz' set.

The 'rz' layout: ``cell_arrays_rz(m_r, m_z)`` gives the
per-cell media of ``fv2d.system_2d(..., cells=...)`` (D, D_z when
present, and the other keys; its docstring has the index map); every
'z'-only adapter refuses an 'rz' set as it refuses an 'xz' one
(``cell_arrays`` naming ``cell_arrays_rz``); ``material_set`` and
``material_yaml`` take an 'rz' region (the comment names its ring and
slice with their r and z bounds) and refuse a set with ``D_z`` (the
material schema has one D). The module imports no ``fv2d``.

Adapters ('z' layout; slab coordinate x = z - z_lo, z_lo = z_edges_cm[0]):

* ``regions(u)``: flowing region dicts ``dict(x0, x1, medium)``, one
  medium dict per region (D, v, sigma_a, nu_sigma_f, u, scatter, chi_prompt
  as plain Python lists and floats, the material YAML's keys) with its own
  (G, G) scatter and chi_prompt; ``precursors()``: the flowing precursor
  list (beta per fissioning group, chi, lambda).
* ``cell_arrays(m, u)``: each region cut into m equal cells; a
  ``Mesh1D``, (G, n) D, v, sigma_a, nu_sigma_f, chi_prompt and the
  per-cell scatter (G, G, n) as ``[to, from, cell]``; ``uniform_scatter()``
  the (G, G) scatter when every region's is bitwise equal, else
  ValueError.
* ``material_set(r, u=0.0)`` and ``material_yaml(r, u=0.0)``: one region
  as a ``material_set`` YAML (G <= 12, at most 12 families, D, v,
  sigma_a, nu_sigma_f > 0, else ValueError naming the schema rule;
  exponents written signed with a mantissa dot, e.g. ``1.8e+16``; a header
  comment with the D13 labels: the label, the generator, the surrogate
  sha256 in upper-case hex so that no hex digest reads as an unsigned
  exponent, the normalization and the approximation list). The set
  carries no salt speed: u defaults to 0.0.
* ``basis_state(mesh, phi0, u)``: an ``mpact.BasisState`` on a mesh whose
  cells each lie in one region (uniform scatter only).
* ``labels(normalization=None)``: generator, model_fidelity, the
  surrogate sha256, the normalization and the approximation list (D13).

With the ``transverse_leakage`` member, ``regions``,
``cell_arrays``, ``material_set`` / ``material_yaml`` and ``basis_state``
give ``sigma_a + transverse_leakage`` as the solvers' sigma_a (formed as
that one float64 addition, so every solver input equals that of the set
with sigma_a := sigma_a + transverse_leakage and no member, bit for bit);
``cell_arrays`` also returns the field itself (G, n) under the key
``transverse_leakage`` (only for a set with the member). A set without the
member gives every adapter output as before. ``_balance`` (the
static-comparison balance) counts the field in the removal.

``with_plane_homogenization(surrogate, plane)``: a 'z' set with the
plane-homogenized D and the tallied transverse leakage of the import
tool's ``plane/plane.npz`` for the set's structure (D = D_plane,
transverse_leakage = Sigma_L, approximations ``PLANE_APPROXIMATIONS``,
provenance 'plane'); it refuses a plane file of another set (sha256),
kept range or shape. The plane approximations
follow the set's deck, read off its approximations:
``MSRE_PLANE_APPROXIMATIONS`` for a set holding a ``(6m)`` item (the MSRE
sets, ``MSRE_APPROXIMATIONS``), ``PLANE_APPROXIMATIONS`` for a set holding
TRIGA's item (6) and no MSRE fuel item; any other set is refused (a set of an
unknown deck).

Static state and static comparison:

* ``lambda_mode(mesh, D, v, sigma_a, nu_sigma_f, precursors, u=...)``: the
  FV lambda-mode of a per-cell system (flowing's per-cell arrays API, a
  (G, G) or per-cell (G, G, n) scatter): every nu_sigma_f, and with it
  the precursor production, divided by k_FV, the dominant eigenvalue of
  -A0^-1 B, where A(f) = A0 + f B is the steady (omega = 0) coupled block
  with nu_sigma_f scaled by f (A0: no fission; B: the prompt fission
  -chi_p,g (1 - beta_h) nu_sigma_f,h and the precursor production
  -beta_ih nu_sigma_f,h). Returns a ``StaticState``: k_FV, phi0 (G, n)
  and C0 (C, n) at unit production of the critical system
  (sum_g int (nu_sigma_f,g / k_FV) phi0_g dx = 1), the left eigenvector
  psi0 (flux (G, n) and precursor (C, n) parts) by the transposed solve
  (``splu(A0).solve(r, trans='T')``) as a density of the dx-weighted
  adjoint (y / dx), normalized <psi0, F x0> = 1 with F = -B / k_FV, and
  a record. ValueError when the dominant mode is not real, its flux is
  not positive in every group and cell (hence, D > 0, the zero-flux face
  currents J(0) > 0, J(L) < 0, recorded; None on a reflecting face), the
  adjoint flux is not positive,
  or the adjoint eigenvalue differs from k_FV by more than 1e-10
  relative.
* ``static_state(surrogate, m=8, u=STAGNANT_U)``: ``lambda_mode`` of a
  'z' set on ``cell_arrays(m, u)`` with zero-flux faces and an open inlet
  (the stagnant limit u = 1e-8 cm/s), the record carrying the D13
  labels and the statement that static agreement verifies no frequency
  response (``STATIC_NOTE``).
* ``static_comparison(surrogate, states, k_ce)``: the static quantities
  of the FV states against the CE run of the set (``static_comparison``
  docstring lists them): Delta rho, the Richardson k, the per-slice
  fission production, the per-group flux, the axial current from Fick's
  law, and the per-slice balance residual of the CE quantities;
  also, per state, the FV's own net current on the
  interior slice faces against the CE axial current (``axial_current_fv``,
  e_J_fv per group). Static agreement only: no frequency response is verified
  by it.

Noise kernels:

* ``noise_kernel(surrogate, state, modes, detectors, omegas,
  route='forward'|'adjoint')``: ``K[omega, detector, mode]``, the change
  of each detector reading per unit mode
  amplitude, of the FV operator of a 'z' set: the flowing block
  (``flowing.coupled_block_arrays``) built from ``cell_arrays(m, u)`` of
  the set with every nu_sigma_f divided by the state's k_FV (the critical
  system), the state's faces and an open inlet. The state is a
  ``StaticState`` of that set (``static_state``, or ``lambda_mode`` on
  ``cell_arrays(m, u)`` with any face pair): its mesh and per-cell arrays
  must equal ``cell_arrays(m, u)`` bit for bit, and its x0 = (phi0, C0)
  must be critical (``||A(0) x0|| <= 1e-9 ||F x0||``, F the fission part);
  phi0 is used as given. A state scaled by c > 0 scales every R_d0 by c;
  it scales K by c for the absorption and fission modes, whose right-hand
  sides are linear in phi0 (K_relative unchanged), while a source mode's K
  does not depend on phi0 (its K_relative scales by 1/c). Modes
  (``absorption_mode``, ``fission_mode``, ``source_mode``) and detectors
  (``flux_detector``, ``fission_rate_detector``) act over z windows whose
  edges are cell faces. One splu of A(omega) per omega: 'forward' solves
  every mode's right-hand side, K = r_d^T x; 'adjoint' solves every
  detector's importance y_d = A^{-T} r_d (``trans='T'``, never 'H'),
  K = y_d^T b. ``SurrogateKernel.K_relative`` is K / R_d0, R_d0 = r_d^T
  phi0 the detector's static reading. The labels are those of D13 (the set's
  ``labels()`` with ``KERNEL_NORMALIZATION``, less each approximation
  false of the operator: (6) off the stagnant limit, u != 1e-8 cm/s, and
  (7) unless both faces are zero-flux) plus the operator (u, inlet,
  faces, m, k_FV), ``KERNEL_NOTE`` and an optional stated model error.
* ``write_kernel(kernel, directory)`` / ``read_kernel(directory)``:
  ``kernel.npz`` + ``manifest.json`` (written last; append-only), every
  sha256 verified on read. Only a kernel of the stagnant limit (u = 1e-8
  cm/s, open inlet) whose labels are those ``noise_kernel`` gives for its
  faces and u (faces 'zero_flux' or 'reflecting', the record's u, faces
  and inlet those of the labels, approximation (6) present, (7) exactly
  on two zero-flux faces) is written or read; a kernel without labels is
  refused. A kernel is a model result of
  the diffusion surrogate: static agreement with the CE run is not
  dynamic agreement.

Flowing fuel with a loop (MSRE sets only):

* ``flowing_state(surrogate, m=8, *, u, loop_time_s, return_fraction=1.0)``:
  ``lambda_mode`` of a 'z' set on ``cell_arrays(m, u)`` with zero-flux
  faces and the external loop (delay loop_time_s, return fraction r), for
  a set whose approximations hold a ``(6m)`` item; u > 0, loop_time_s > 0
  finite, 0 < r <= 1. ``static_state`` is unchanged.
* ``noise_kernel`` accepts a state with a loop for such a set; its operator
  is ``coupled_block_arrays`` with that loop, and the labels state the
  fuel item true of the operator: with a loop every ``(6s)`` item and
  TRIGA's item (6) are dropped, with an open inlet every ``(6m)`` item
  (and, off u = 1e-8 cm/s, item (6) and every ``(6s)`` item). The labels
  operator and the record of a loop kernel name inlet 'loop',
  loop_time_s and return_fraction (an open-inlet kernel's are as before).
* ``write_kernel`` / ``read_kernel`` also take a flowing kernel with a
  loop whose labels and operator agree (a ``(6m)`` item, no ``(6s)`` item
  or TRIGA item (6), inlet 'loop', u, loop_time_s and return_fraction
  valid and equal in the record); every other kernel off the stagnant
  limit is refused as before.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import json
import math
import os
import re
import tokenize
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs, splu

from . import __version__ as _MSRNOISE_VERSION
from . import config, flowing, mpact, perturbations
from .mesh import Mesh1D
from .operators import check_precursors

MODEL_FIDELITY = 'diffusion_surrogate'
FORMAT = 'msrnoise.surrogate'
FORMAT_VERSION = 1
NPZ_NAME = 'surrogate.npz'
MANIFEST_NAME = 'manifest.json'
LAYOUTS = ('z', 'xz', 'rz')

# The spectrum rule of flowing._chi_prompt_spectrum and of the delayed chi
# (|sum - 1| <= 1e-12, no renormalization).
_SUM_TOL = 1e-12

# The approximations of the TRIGA surrogate.
APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged)',
    '(2) Fick\'s law with D = 1/(3 sigma_tr), in-scatter P1 transport approximation',
    '(3) P0 isotropic scattering with multiplicity, reduced absorption',
    '(4) one precursor set for the whole slab',
    '(5) condensation with the static CE spectrum, held fixed under perturbation',
    '(6) the stagnant limit u = 1e-8 cm/s with an open inlet (TRIGA)',
    '(7) the slab truncated with zero-flux faces',
    '(8) no transverse-leakage term',
    '(9) zero power, no feedback',
)

# The approximations of the plane sets (with_plane_homogenization). Items
# (3)-(7) and (9) are those of APPROXIMATIONS; (1), (2) and (8) differ.
PLANE_APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged), '
    'except D (item 2)',
    '(2) Fick\'s law with D = 1/(3 sigma_tr,J), the current-weighted transport cross '
    'section of the slice from the CE z-current moments (P1 in-scatter of the z-current, '
    'P_zz = phi/3); the flux-weighted D of the record on the slices listed as unresolved',
    APPROXIMATIONS[2],
    APPROXIMATIONS[3],
    APPROXIMATIONS[4],
    APPROXIMATIONS[5],
    APPROXIMATIONS[6],
    '(8) a transverse-leakage removal Sigma_L = L_rad / phi per slice and group from the CE '
    'leakage through the r = 90 cm vacuum cylinder, the same in the static and dynamic '
    'operators',
    APPROXIMATIONS[8],
)

# The approximations of the MSRE sets. An MSRE set holds both fuel items:
# (6s), true of its static companion (static_state at the stagnant limit), and (6m),
# true of a state with a loop (flowing_state); a kernel states the one true of its
# operator (the label rules read the prefixes).
MSRE_APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged: core, '
    'downcomer, vessel, cavity and thermal shield)',
    APPROXIMATIONS[1],
    APPROXIMATIONS[2],
    APPROXIMATIONS[3],
    APPROXIMATIONS[4],
    '(6s) static fuel: the stagnant limit u = 1e-8 cm/s with an open inlet (MSRE static '
    'companion)',
    '(6m) flowing fuel: one salt speed u for the whole slab, the core channel speed, so the '
    'downcomer\'s downflow and the slower head flow are not represented and precursors also '
    'move through the salt-free end slices; the rest of the circulation time is a pure loop '
    'delay with return fraction 1 and no emission (MSRE)',
    APPROXIMATIONS[6],
    APPROXIMATIONS[7],
    APPROXIMATIONS[8],
    '(10) the CE run has static fuel: precursor drift enters through msrnoise only',
)

# The approximations of the MSRE plane sets
# (with_plane_homogenization of a set holding a (6m) item). Items (1), (2) and (8)
# read as PLANE_APPROXIMATIONS' with the MSRE vacuum cylinder and the MSRE
# parenthesis of (1); the other items are MSRE_APPROXIMATIONS'.
MSRE_PLANE_APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged: core, '
    'downcomer, vessel, cavity and thermal shield), except D (item 2)',
    PLANE_APPROXIMATIONS[1],
    MSRE_APPROXIMATIONS[2],
    MSRE_APPROXIMATIONS[3],
    MSRE_APPROXIMATIONS[4],
    MSRE_APPROXIMATIONS[5],
    MSRE_APPROXIMATIONS[6],
    MSRE_APPROXIMATIONS[7],
    '(8) a transverse-leakage removal Sigma_L = L_rad / phi per slice and group from the CE '
    'leakage through the r = 156.21 cm vacuum cylinder, the same in the static and dynamic '
    'operators',
    MSRE_APPROXIMATIONS[9],
    MSRE_APPROXIMATIONS[10],
)

# The prefixes of the two MSRE fuel items.
STATIC_FUEL_PREFIX = '(6s)'
FLOWING_FUEL_PREFIX = '(6m)'


def _has_prefix(approximations, prefix: str) -> bool:
    return any(isinstance(a, str) and a.startswith(prefix) for a in approximations)


# A loop state or kernel states its own return fraction r in its (6m) item. The
# set keeps the r = 1 text (MSRE_APPROXIMATIONS).
RETURN_FRACTION_ANCHOR = 'with return fraction '
_RETURN_FRACTION_TAIL = ' and no emission'


def _return_fraction_text(r) -> str:
    """repr(float(r)) with a trailing '.0' removed (1.0 -> '1', 0.5 -> '0.5');
    float of it is r."""
    t = repr(float(r))
    return t[:-2] if t.endswith('.0') else t


def _states_return_fraction(item: str, t: str) -> bool:
    """item holds RETURN_FRACTION_ANCHOR exactly once, followed by
    t + ' and no emission'."""
    if item.count(RETURN_FRACTION_ANCHOR) != 1:
        return False
    after = item[item.index(RETURN_FRACTION_ANCHOR) + len(RETURN_FRACTION_ANCHOR):]
    return after.startswith(t + _RETURN_FRACTION_TAIL)


# Approximation (8) of the plain surrogate, false of a set with the transverse_leakage
# member, and the item labels() states in its place for such a set.
NO_TRANSVERSE_ITEM = APPROXIMATIONS[7]
MEMBER_TRANSVERSE_ITEM = (
    '(8) a transverse-leakage removal per slice and group (the set\'s transverse_leakage '
    'member, added to sigma_a), the same in the static and dynamic operators')

DEFAULT_NORMALIZATION = (
    'coefficients are flux-weighted ratios of CE tallies (independent of the '
    'source normalization); flux and fission_production per source neutron '
    'of the CE run')

PROVENANCE_KEYS = (
    'generator',              # 'openmc.mgxs' for the import tool
    'openmc_version',         # the OpenMC python package version
    'executable_sha256',
    'libopenmc_sha256',
    'openmc_commit',          # the commit the executable prints
    'build_record_sha256',
    'deck_path',
    'deck_sha256',
    'cross_sections',
    'cross_sections_sha256',
    'statepoint_sha256',      # one per replica
    'seeds',                  # one per replica
    'particles',
    'batches',
    'inactive',
    'mgxs',                   # the MGXS types and options
    'tallied_structure',
    'condensation',
    'domain',
    'truncation',
    'host',
)
PROVENANCE_SHA256_KEYS = ('executable_sha256', 'libopenmc_sha256',
                          'build_record_sha256', 'deck_sha256',
                          'cross_sections_sha256')
_SHA256 = re.compile(r'[0-9a-f]{64}')

# (npz key, shape template, rule). R regions, G groups, C families.
_STAT_ARRAYS = (
    ('D', 'RG', 'positive'),
    ('v', 'RG', 'positive'),
    ('sigma_a', 'RG', 'nonnegative'),
    ('sigma_t', 'RG', 'nonnegative'),
    ('nu_sigma_f', 'RG', 'nonnegative'),
    ('chi_prompt', 'RG', 'spectrum'),
    ('scatter', 'RGG', 'nonnegative'),
    ('flux', 'RG', 'nonnegative'),
    ('fission_production', 'R', 'nonnegative'),
    ('beta', 'CG', 'nonnegative'),
    ('chi_delayed', 'CG', 'spectrum'),
    ('lambda', 'C', 'positive'),
    ('beta_region', 'RCG', 'nonnegative'),
    ('lambda_region', 'RC', 'nonnegative'),
    ('axial_current', 'FG', 'finite'),       # 'z' only, optional; F = R + 1
    ('transverse_leakage', 'RG', 'nonnegative'),   # 'z' only, optional
    ('D_z', 'RG', 'positive'),               # 'rz' only, optional
)
_OPTIONAL = ('axial_current', 'transverse_leakage', 'D_z')
# r_edges_cm ('rz' only) is written only when not None,
# like x_edges_cm, so a 'z' or 'xz' set keeps its members and bytes
_META_ARRAYS = ('chi_fallback', 'group_edges_ev', 'z_edges_cm', 'x_edges_cm', 'r_edges_cm')
_EDGE_KEYS = ('group_edges_ev', 'z_edges_cm', 'x_edges_cm', 'r_edges_cm')
_METADATA_KEY = 'metadata'
# What zipfile raises on a malformed archive or member (read() refuses each
# as a ValueError, the error chained as its cause).
try:
    import lzma
    _LZMA_ERRORS = (lzma.LZMAError,)
except ImportError:          # a Python built without lzma cannot read such members
    _LZMA_ERRORS = ()
_ZIP_ERRORS = (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError,
               RuntimeError, EOFError, OSError, zlib.error) + _LZMA_ERRORS
# Every npz member key a set can have (besides the metadata member).
_MEMBER_KEYS = frozenset({k for k, _, _ in _STAT_ARRAYS}
                         | {k + '_std' for k, _, _ in _STAT_ARRAYS} | set(_META_ARRAYS))
# The .npy header readers read() accepts (format versions 1.0 and 2.0) and what
# numpy's header parser raises on a malformed header (tokenize.TokenError for
# nesting too deep, for one).
_NPY_HEADERS = {(1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0}
_NPY_HEADER_ERRORS = (ValueError, TypeError, SyntaxError, OverflowError, RecursionError,
                      EOFError, OSError, tokenize.TokenError)
# The largest .npy header dimension read() accepts: numpy's dimension type
# (npy_intp; 2**63 - 1 on a 64-bit host). numpy's header parser admits any
# Python int and bools; read_array then raises TypeError on a bool and
# OverflowError from 2**64 up, so read() refuses both before it.
_NPY_MAX_DIM = int(np.iinfo(np.intp).max)
# JSON data (the provenance) nest at most this many levels, the provenance
# mapping itself level 1 (deeper is a ValueError, never a RecursionError).
_MAX_DEPTH = 64


class ArtifactExistsError(FileExistsError, ValueError):
    """write() into a directory that already holds files (append-only)."""


def _attr(key: str) -> str:
    """Attribute of an npz key ('lambda' is a Python keyword)."""
    return 'lambda_' if key == 'lambda' else key


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    # C order, the shape kept (np.ascontiguousarray would make a 0-d array 1-d)
    np.lib.format.write_array(buf, np.asarray(arr, order='C'), allow_pickle=False)
    return buf.getvalue()


def _npy_member(key: str, entry: dict, data: bytes, npz_path: Path,
                man_path: Path) -> np.ndarray:
    """The array of npz member key (.npy bytes data), its header checked
    before any array is made: format version 1.0 or 2.0, shape (every
    dimension a Python int, not a bool, from 0 to _NPY_MAX_DIM, 2**63 - 1 on
    a 64-bit host) and dtype equal to the manifest entry, the dtype write()
    writes ('<f8', '|b1' for chi_fallback, a 0-d '<U' string for the
    metadata; nothing is converted), and the data bytes after the header
    exactly shape x itemsize, so no header can declare more than the member
    holds. A bool byte must be 0 or 1 and a metadata code point at most
    U+10FFFF. fortran_order is read, not checked: a Fortran-order member
    gives an F-contiguous array of the values its bytes hold (write() writes
    C order)."""
    bio = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(bio)
        read_header = _NPY_HEADERS.get(version)
        if read_header is None:
            raise ValueError(f'.npy format version {version} (1.0 or 2.0 expected)')
        shape, _, dtype = read_header(bio)
    except _NPY_HEADER_ERRORS as exc:
        raise ValueError(f'{npz_path}: member {key} is not a .npy array: {exc}') from exc
    if any(type(n) is not int for n in shape):
        raise ValueError(f'{npz_path}: member {key} is not a .npy array: shape {shape} has '
                         'a dimension that is not an integer (a bool, for one)')
    if any(n < 0 for n in shape):
        raise ValueError(f'{npz_path}: member {key} is not a .npy array: negative shape '
                         f'{shape}')
    if any(n > _NPY_MAX_DIM for n in shape):
        raise ValueError(f'{npz_path}: member {key} is not a .npy array: shape {shape} has '
                         f'a dimension above {_NPY_MAX_DIM} (numpy\'s largest)')
    want_shape = entry.get('shape')
    if not isinstance(want_shape, list) or any(type(n) is not int for n in want_shape) \
            or want_shape != list(shape):
        raise ValueError(f'{man_path}: arrays entry {key} shape {want_shape!r} differs '
                         f'from the member shape {list(shape)}')
    if entry.get('dtype') != dtype.str:
        raise ValueError(f'{man_path}: arrays entry {key} dtype {entry.get("dtype")!r} '
                         f'differs from the member dtype {dtype.str!r}')
    if key == _METADATA_KEY:
        if shape != () or not dtype.str.startswith('<U'):
            raise ValueError(f'{npz_path}: the metadata member must be a 0-d string array '
                             f'(<U), got shape {shape} dtype {dtype.str}')
    else:
        want, kind = ('|b1', 'bool') if key == 'chi_fallback' else ('<f8', 'real float64')
        if dtype.str != want:
            raise ValueError(f'{npz_path}: member {key} dtype {dtype.str!r} is not {want!r} '
                             f'({kind}; read() converts nothing)')
    payload = data[bio.tell():]
    n_bytes = math.prod(shape)*dtype.itemsize
    if len(payload) != n_bytes:
        raise ValueError(f'{npz_path}: member {key} holds {len(payload)} data bytes; its '
                         f'header declares {n_bytes} (shape {shape}, dtype {dtype.str})')
    if dtype.str == '|b1' and np.frombuffer(payload, np.uint8).max(initial=0) > 1:
        raise ValueError(f'{npz_path}: member {key} holds a bool byte other than 0 or 1')
    if key == _METADATA_KEY and np.frombuffer(payload, '<u4').max(initial=0) > 0x10FFFF:
        raise ValueError(f'{npz_path}: the metadata member holds a code point above U+10FFFF')
    try:
        return np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError(f'{npz_path}: member {key} is not a .npy array: {exc}') from exc


def _canonical_json(obj) -> str:
    """JSON data as one text, keys sorted: equal texts are equal data in
    value AND type (1, 1.0 and true differ, unlike ==)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'))


def _freeze(obj, where: str = 'provenance', level: int = 1):
    """Deep-frozen copy of JSON-like data (mappings -> read-only mappings,
    sequences -> tuples); anything else but str, int, float, bool and None
    is refused, and so is a NaN or infinite float (V10), and nesting deeper
    than _MAX_DEPTH levels (obj itself is level 1)."""
    if isinstance(obj, (Mapping, list, tuple)) and level > _MAX_DEPTH:
        raise ValueError(f'{where}: nested deeper than {_MAX_DEPTH} levels')
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f'{where}: keys must be strings, got {k!r}')
            out[k] = _freeze(v, f'{where}.{k}', level+1)
        return MappingProxyType(out)
    if isinstance(obj, (list, tuple)):
        return tuple([_freeze(v, f'{where}[{i}]', level+1) for i, v in enumerate(obj)])
    if isinstance(obj, np.generic) and obj.dtype.kind in 'biuf':
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj):
            raise ValueError(f'{where}: NaN')
        if not math.isfinite(obj):
            raise ValueError(f'{where}: non-finite number {obj}')
        return obj
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    raise ValueError(f'{where}: {type(obj).__name__} is not JSON data '
                     '(str, int, float, bool, None, lists and mappings only)')


def _thaw(obj):
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_thaw(v) for v in obj]
    return obj


def _as_float(name: str, val) -> np.ndarray:
    if np.iscomplexobj(val):
        raise ValueError(f'{name} must be real (got a complex array)')
    try:
        arr = np.array(val, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a real numeric array: {exc}') from exc
    return arr


def _yaml_float(x) -> str:
    """A float as YAML 1.1 (PyYAML) reads it back bitwise: the shortest
    round-trip repr with a mantissa dot and a signed exponent (1.8e+16,
    1.0e-05; PyYAML reads 1e-05 and 1.0e5 as strings)."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f'non-finite value {x} cannot be written to YAML')
    s = repr(x)
    if 'e' in s:
        mant, exp = s.split('e')
        if '.' not in mant:
            mant += '.0'
        if exp[0] not in '+-':
            exp = '+' + exp
        s = f'{mant}e{exp}'
    elif '.' not in s:
        s += '.0'
    return s


_UNSIGNED_EXP = re.compile(r'([0-9.][eE])([0-9])')


def _comment_text(text) -> str:
    """Free text for a YAML comment line: whitespace (newlines included)
    collapsed to single spaces, so no text can start a YAML line, and an
    unsigned exponent written signed (1e5 -> 1e+5)."""
    return _UNSIGNED_EXP.sub(r'\1+\2', ' '.join(str(text).split()))


def _yaml_list(vals) -> str:
    return '[' + ', '.join(_yaml_float(v) for v in vals) + ']'


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name('.' + path.name + '.partial')
    with open(tmp, 'xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class SurrogateSet:
    """Immutable diffusion-surrogate data set (module docstring: arrays,
    metadata, validation). Arrays are stored as read-only float64 copies
    (``chi_fallback`` bool); ``provenance`` as a read-only mapping. Use
    ``dataclasses.replace`` for a modified copy (validated again)."""

    D: np.ndarray
    v: np.ndarray
    sigma_a: np.ndarray
    sigma_t: np.ndarray
    nu_sigma_f: np.ndarray
    chi_prompt: np.ndarray
    scatter: np.ndarray
    flux: np.ndarray
    fission_production: np.ndarray
    beta: np.ndarray
    chi_delayed: np.ndarray
    lambda_: np.ndarray
    beta_region: np.ndarray
    lambda_region: np.ndarray
    chi_fallback: np.ndarray
    group_edges_ev: np.ndarray
    group_structure: str
    layout: str
    z_edges_cm: np.ndarray
    provenance: Mapping
    approximations: Sequence[str] = APPROXIMATIONS
    model_fidelity: str = MODEL_FIDELITY
    x_edges_cm: np.ndarray | None = None
    axial_current: np.ndarray | None = None
    D_std: np.ndarray | None = None
    v_std: np.ndarray | None = None
    sigma_a_std: np.ndarray | None = None
    sigma_t_std: np.ndarray | None = None
    nu_sigma_f_std: np.ndarray | None = None
    chi_prompt_std: np.ndarray | None = None
    scatter_std: np.ndarray | None = None
    flux_std: np.ndarray | None = None
    fission_production_std: np.ndarray | None = None
    beta_std: np.ndarray | None = None
    chi_delayed_std: np.ndarray | None = None
    lambda_std: np.ndarray | None = None
    beta_region_std: np.ndarray | None = None
    lambda_region_std: np.ndarray | None = None
    axial_current_std: np.ndarray | None = None
    transverse_leakage: np.ndarray | None = None        # 'z' only
    transverse_leakage_std: np.ndarray | None = None
    r_edges_cm: np.ndarray | None = None                # 'rz' only
    D_z: np.ndarray | None = None                       # 'rz' only (axial D)
    D_z_std: np.ndarray | None = None

    # -- validation -------------------------------------------------------
    def __post_init__(self):
        put = functools.partial(object.__setattr__, self)
        # coercion: float64 copies (complex and non-numeric refused)
        for key, _, _ in _STAT_ARRAYS:
            mean = getattr(self, _attr(key))
            std = getattr(self, key + '_std')
            if mean is None:
                if key not in _OPTIONAL:
                    raise ValueError(f'{key} is required')
                if std is not None:
                    raise ValueError(f'{key}_std given without {key}')
                continue
            put(_attr(key), _as_float(key, mean))
            if std is not None:
                put(key + '_std', _as_float(key + '_std', std))
        for key in _EDGE_KEYS:
            val = getattr(self, key)
            if val is not None:
                put(key, _as_float(key, val))
        if self.group_edges_ev is None or self.z_edges_cm is None:
            raise ValueError('group_edges_ev and z_edges_cm are required')
        mask = np.array(self.chi_fallback, copy=True)
        if mask.dtype != np.bool_:
            raise ValueError(f'chi_fallback must be a bool array, got dtype {mask.dtype}')
        put('chi_fallback', mask)
        # V10: no NaN anywhere
        for name, arr in self._float_items():
            if np.isnan(arr).any():
                raise ValueError(f'{name} holds NaN (V10)')
        # V1: shapes
        if self.layout not in LAYOUTS:
            raise ValueError(f'layout must be one of {LAYOUTS}, got {self.layout!r}')
        if self.D.ndim != 2 or self.D.shape[0] < 1 or self.D.shape[1] < 1:
            raise ValueError(f'D must be (R, G) with R, G >= 1, got shape {self.D.shape} (V1)')
        if self.lambda_.ndim != 1:
            raise ValueError(f'lambda must be (C,), got shape {self.lambda_.shape} (V1)')
        R, G = self.D.shape
        C = self.lambda_.shape[0]
        dims = dict(R=R, G=G, C=C, F=R+1)
        for key, tmpl, _ in _STAT_ARRAYS:
            arr = getattr(self, _attr(key))
            if arr is None:
                continue
            want = tuple(dims[c] for c in tmpl)
            if arr.shape != want:
                raise ValueError(f'{key} must have shape {tmpl} = {want}, got '
                                 f'{arr.shape} (V1)')
        if self.chi_fallback.shape != (R,):
            raise ValueError(f'chi_fallback must have shape (R,) = ({R},), got '
                             f'{self.chi_fallback.shape} (V1)')
        if self.group_edges_ev.shape != (G+1,):
            raise ValueError(f'group_edges_ev must have G + 1 = {G+1} entries, got '
                             f'shape {self.group_edges_ev.shape} (V1, V5)')
        if self.layout != 'rz':
            if self.r_edges_cm is not None:
                raise ValueError("r_edges_cm belongs to the 'rz' layout only (V1)")
            if self.D_z is not None:
                raise ValueError("D_z (the axial diffusion coefficient) belongs to the 'rz' "
                                 'layout only (V1)')
        if self.layout == 'z':
            if self.x_edges_cm is not None:
                raise ValueError("x_edges_cm belongs to the 'xz' layout only (V1)")
            if self.z_edges_cm.shape != (R+1,):
                raise ValueError(f"z_edges_cm of the 'z' layout must have R + 1 = {R+1} "
                                 f'entries, got shape {self.z_edges_cm.shape} (V1)')
        elif self.layout == 'rz':
            for key in ('x_edges_cm', 'axial_current', 'transverse_leakage'):
                if getattr(self, key) is not None:
                    raise ValueError(f"{key} is refused on the 'rz' layout (V1)")
            if self.r_edges_cm is None:
                raise ValueError("the 'rz' layout needs r_edges_cm (V1)")
            if self.r_edges_cm.ndim != 1 or self.z_edges_cm.ndim != 1 \
                    or self.r_edges_cm.size < 2 or self.z_edges_cm.size < 2:
                raise ValueError("the 'rz' layout needs 1-D r_edges_cm and z_edges_cm "
                                 'with at least 2 entries each (V1)')
            if not self.r_edges_cm[0] == 0.0:
                raise ValueError(f"r_edges_cm[0] of the 'rz' layout must be exactly 0.0 (the "
                                 f'axis), got {float(self.r_edges_cm[0])!r} (V1)')
            nr, nz = self.r_edges_cm.size-1, self.z_edges_cm.size-1
            if nr*nz != R:
                raise ValueError(f"'rz' layout: N_r * N_z = {nr} * {nz} = {nr*nz} must "
                                 f'equal the region count R = {R} (region r = iz * N_r + ir) '
                                 '(V1)')
        else:
            if self.axial_current is not None:
                raise ValueError("axial_current belongs to the 'z' layout only (V1)")
            if self.transverse_leakage is not None:
                raise ValueError("transverse_leakage belongs to the 'z' layout only (V1)")
            if self.x_edges_cm is None or self.x_edges_cm.ndim != 1 \
                    or self.z_edges_cm.ndim != 1 or self.x_edges_cm.size < 2 \
                    or self.z_edges_cm.size < 2:
                raise ValueError("the 'xz' layout needs 1-D x_edges_cm and z_edges_cm "
                                 'with at least 2 entries each (V1)')
            nx, nz = self.x_edges_cm.size-1, self.z_edges_cm.size-1
            if nx*nz != R:
                raise ValueError(f"'xz' layout: Nx * Nz = {nx} * {nz} = {nx*nz} must "
                                 f'equal the region count R = {R} (V1)')
        # V8: std arrays
        for key, _, _ in _STAT_ARRAYS:
            mean = getattr(self, _attr(key))
            if mean is None:
                continue
            std = getattr(self, key + '_std')
            if std is None:
                std = np.zeros_like(mean)
                put(key + '_std', std)
            if std.shape != mean.shape:
                raise ValueError(f'{key}_std must have the shape of {key}, '
                                 f'{mean.shape}, got {std.shape} (V8)')
            if not np.all(np.isfinite(std)) or np.any(std < 0):
                raise ValueError(f'{key}_std must be finite and nonnegative (V8)')
        # V2 and the diagnostics' rules
        for key, _, rule in _STAT_ARRAYS:
            arr = getattr(self, _attr(key))
            if arr is None:
                continue
            if not np.all(np.isfinite(arr)):
                raise ValueError(f'{key} must be finite (V2)')
            if rule == 'positive' and np.any(arr <= 0):
                raise ValueError(f'{key} must be positive (V2, V4)')
            if rule in ('nonnegative', 'spectrum') and np.any(arr < 0):
                raise ValueError(f'{key} must be nonnegative (V2, V3, V4)')
        # V3: spectra, never renormalized
        for key, arr in (('chi_prompt', self.chi_prompt), ('chi_delayed', self.chi_delayed)):
            for i, row in enumerate(arr):
                if abs(row.sum()-1.) > _SUM_TOL:
                    raise ValueError(f'{key}[{i}] sums to {float(row.sum())!r}: a spectrum '
                                     f'sums to 1 within {_SUM_TOL:.0e} (V3)')
        if G == 1 and np.any(self.chi_prompt != 1.):
            raise ValueError('a one-group chi_prompt is exactly 1.0 in every region '
                             '(flowing._chi_prompt_spectrum) (V3)')
        # V4: precursors
        check_precursors([{'beta': self.beta[i], 'lambda': float(self.lambda_[i])}
                          for i in range(C)])
        if C > 1 and not np.all(np.diff(self.lambda_) > 0):
            raise ValueError(f'lambda must be strictly increasing, got '
                             f'{self.lambda_.tolist()} (V4)')
        # V5: group edges, group 0 the highest energy
        e = self.group_edges_ev
        if not np.all(np.isfinite(e)) or np.any(e < 0) or not np.all(np.diff(e) < 0):
            raise ValueError(f'group_edges_ev must be finite, >= 0 and strictly '
                             f'decreasing (group 0 is the highest energy), got '
                             f'{e.tolist()} (V5)')
        for key in ('z_edges_cm', 'x_edges_cm', 'r_edges_cm'):
            edges = getattr(self, key)
            if edges is not None and (not np.all(np.isfinite(edges))
                                      or not np.all(np.diff(edges) > 0)):
                raise ValueError(f'{key} must be finite and strictly increasing')
        # V6: the label
        if not isinstance(self.model_fidelity, str) or self.model_fidelity != MODEL_FIDELITY:
            raise ValueError(f'model_fidelity must be {MODEL_FIDELITY!r}, got '
                             f'{self.model_fidelity!r} (V6)')
        # metadata strings
        if not isinstance(self.group_structure, str) or not self.group_structure:
            raise ValueError('group_structure must be a non-empty string')
        if isinstance(self.approximations, str) or not isinstance(self.approximations, Sequence) \
                or not self.approximations or not all(isinstance(a, str) and a
                                                      for a in self.approximations):
            raise ValueError('approximations must be a non-empty list of non-empty strings')
        put('approximations', tuple(self.approximations))
        # V7: provenance
        if not isinstance(self.provenance, Mapping):
            raise ValueError('provenance must be a mapping (V7)')
        prov = _freeze(self.provenance)
        missing = [k for k in PROVENANCE_KEYS if k not in prov]
        if missing:
            raise ValueError(f'provenance is missing {missing} (V7)')
        for k in PROVENANCE_SHA256_KEYS:
            if not isinstance(prov[k], str) or not _SHA256.fullmatch(prov[k]):
                raise ValueError(f'provenance {k} = {prov[k]!r} is not a sha256 '
                                 '(64 lowercase hex digits) (V7)')
        sps = prov['statepoint_sha256']
        if not isinstance(sps, tuple) or not sps or not all(
                isinstance(h, str) and _SHA256.fullmatch(h) for h in sps):
            raise ValueError('provenance statepoint_sha256 must be a non-empty list of '
                             'sha256 values (64 lowercase hex digits), one per replica (V7)')
        seeds = prov['seeds']
        if not isinstance(seeds, tuple) or len(seeds) != len(sps) or not all(
                type(s) is int for s in seeds):
            raise ValueError('provenance seeds must be a list of integers (not bools or '
                             'floats), one per state point (V7)')
        if not isinstance(prov['generator'], str) or not prov['generator']:
            raise ValueError('provenance generator must be a non-empty string (V7)')
        put('provenance', prov)
        # V9: fission somewhere
        if not np.any(self.nu_sigma_f > 0):
            raise ValueError('no region has nu_sigma_f > 0: a surrogate needs fission '
                             'somewhere (V9)')
        # read-only storage
        for _, arr in self._float_items():
            arr.setflags(write=False)
        self.chi_fallback.setflags(write=False)

    def _float_items(self):
        for key, _, _ in _STAT_ARRAYS:
            for name in (key, key + '_std'):
                arr = getattr(self, _attr(name) if name == key else name)
                if arr is not None:
                    yield name, arr
        for key in _EDGE_KEYS:
            arr = getattr(self, key)
            if arr is not None:
                yield key, arr

    def __repr__(self) -> str:
        return (f'SurrogateSet(layout={self.layout!r}, regions={self.n_regions}, '
                f'groups={self.groups}, families={self.families}, '
                f'group_structure={self.group_structure!r}, '
                f'model_fidelity={self.model_fidelity!r})')

    # -- sizes ------------------------------------------------------------
    @property
    def n_regions(self) -> int:
        return int(self.D.shape[0])

    @property
    def groups(self) -> int:
        return int(self.D.shape[1])

    @property
    def families(self) -> int:
        return int(self.lambda_.shape[0])

    @property
    def slab_length(self) -> float:
        """z_hi - z_lo (cm), the slab length of the 'z' layout."""
        return float(self.z_edges_cm[-1]-self.z_edges_cm[0])

    # -- serialization ----------------------------------------------------
    def metadata(self) -> dict:
        """The non-array metadata as JSON data (stored in the npz member
        'metadata' and repeated in the manifest)."""
        return dict(format=FORMAT, format_version=FORMAT_VERSION,
                    model_fidelity=self.model_fidelity,
                    group_structure=self.group_structure, layout=self.layout,
                    approximations=list(self.approximations),
                    provenance=_thaw(self.provenance),
                    regions=self.n_regions, groups=self.groups,
                    families=self.families)

    def arrays(self) -> dict:
        """npz key -> array (read-only), every array of the set."""
        out = {}
        for key, _, _ in _STAT_ARRAYS:
            mean = getattr(self, _attr(key))
            if mean is not None:
                out[key] = mean
                out[key + '_std'] = getattr(self, key + '_std')
        for key in _META_ARRAYS:
            arr = getattr(self, key)
            if arr is not None:
                out[key] = arr
        return out

    def _members(self) -> dict:
        """npz member key -> array: arrays() plus the metadata JSON (0-d str)."""
        out = dict(self.arrays())
        out[_METADATA_KEY] = np.array(json.dumps(self.metadata(), sort_keys=True,
                                                 separators=(',', ':'), allow_nan=False))
        return out

    def _npz_bytes(self) -> tuple[bytes, dict]:
        """The deterministic npz (stored members, fixed member times) and
        each member's manifest entry (sha256 of its .npy bytes, shape, dtype)."""
        buf = io.BytesIO()
        table = {}
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
            for key, arr in self._members().items():
                data = _npy_bytes(arr)
                info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                zf.writestr(info, data)
                table[key] = dict(sha256=_sha256_bytes(data), shape=list(arr.shape),
                                  dtype=arr.dtype.str)
        return buf.getvalue(), table

    @functools.cached_property
    def sha256(self) -> str:
        """sha256 of the surrogate npz: of the deterministic npz write()
        writes for a set in memory, of the verified file for a set read()."""
        return _sha256_bytes(self._npz_bytes()[0])

    def write(self, directory) -> dict:
        """Write surrogate.npz, then manifest.json (last), into directory
        (created if absent; refused, ArtifactExistsError, if it holds any
        file). Returns the manifest."""
        d = Path(directory)
        if d.exists():
            if not d.is_dir():
                raise ArtifactExistsError(f'{d} exists and is not a directory')
            if any(d.iterdir()):
                raise ArtifactExistsError(f'{d} is not empty; surrogate artifacts are '
                                          'append-only, choose a fresh directory')
        d.mkdir(parents=True, exist_ok=True)
        raw, table = self._npz_bytes()
        sha = _sha256_bytes(raw)
        labels = self.labels()
        labels['surrogate_sha256'] = sha
        manifest = dict(
            format=FORMAT, format_version=FORMAT_VERSION,
            model_fidelity=self.model_fidelity,
            npz=NPZ_NAME, surrogate_sha256=sha, arrays=table,
            metadata=self.metadata(), labels=labels)
        text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n'
        _write_bytes_atomic(d / NPZ_NAME, raw)
        _write_bytes_atomic(d / MANIFEST_NAME, text.encode())
        return manifest

    @classmethod
    def read(cls, directory) -> 'SurrogateSet':
        """Read and verify an artifact: the manifest (completion marker),
        the npz name and sha256, the member set (no unknown member), every
        member's sha256, then its .npy header (shape, dtype and data
        length, against its arrays entry and the dtype write() writes)
        before its array is read, the npz metadata against the manifest's
        as JSON text, the integer fields by type, the validation of the
        set, then the manifest labels against labels(). Every refusal is a
        ValueError (a zip, .npy or JSON error is chained as its cause);
        the encodings accepted and the limits in the module docstring."""
        d = Path(directory)
        man_path = d / MANIFEST_NAME
        if not man_path.is_file():
            raise ValueError(f'{d} has no {MANIFEST_NAME}: not a complete surrogate artifact')
        try:
            man = json.loads(man_path.read_text())
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError(f'{man_path}: unreadable manifest: {exc}') from exc
        if not isinstance(man, dict) or man.get('format') != FORMAT \
                or type(man.get('format_version')) is not int \
                or man['format_version'] != FORMAT_VERSION:
            raise ValueError(f'{man_path}: not a {FORMAT} manifest of format_version '
                             f'{FORMAT_VERSION} (an integer)')
        if man.get('model_fidelity') != MODEL_FIDELITY:
            raise ValueError(f'{man_path}: model_fidelity {man.get("model_fidelity")!r} is '
                             f'not {MODEL_FIDELITY!r} (V6)')
        if man.get('npz') != NPZ_NAME:
            raise ValueError(f'{man_path}: npz {man.get("npz")!r} is not {NPZ_NAME!r}')
        npz_path = d / NPZ_NAME
        if not npz_path.is_file():
            raise ValueError(f'{d}: {NPZ_NAME} missing')
        try:
            raw = npz_path.read_bytes()
        except OSError as exc:
            raise ValueError(f'{npz_path}: unreadable: {exc}') from exc
        file_sha = _sha256_bytes(raw)
        if file_sha != man.get('surrogate_sha256'):
            raise ValueError(f'{npz_path}: sha256 {file_sha} differs from the manifest '
                             f'{man.get("surrogate_sha256")}')
        listed = man.get('arrays')
        if not isinstance(listed, dict):
            raise ValueError(f'{man_path}: no arrays table')
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw))
            names = zf.namelist()
        except _ZIP_ERRORS as exc:
            raise ValueError(f'{npz_path}: not an npz: {exc}') from exc
        if len(set(names)) != len(names) or not all(n.endswith('.npy') for n in names):
            raise ValueError(f'{npz_path}: duplicate or non-.npy members')
        keys = [n[:-4] for n in names]
        if set(keys) != set(listed):
            raise ValueError(f'{npz_path}: members {sorted(set(keys) ^ set(listed))} '
                             'are not both in the npz and in the manifest')
        unknown = sorted(set(keys) - _MEMBER_KEYS - {_METADATA_KEY})
        if unknown:
            raise ValueError(f'{npz_path}: unknown npz members {unknown}')
        members = {}
        for key in keys:
            entry = listed[key]
            if not isinstance(entry, dict):
                raise ValueError(f'{man_path}: arrays entry {key} is not a mapping')
            try:
                data = zf.read(key + '.npy')
            except _ZIP_ERRORS as exc:
                raise ValueError(f'{npz_path}: member {key} unreadable: {exc}') from exc
            if _sha256_bytes(data) != entry.get('sha256'):
                raise ValueError(f'{npz_path}: member {key} sha256 differs from the manifest')
            members[key] = _npy_member(key, entry, data, npz_path, man_path)
        if _METADATA_KEY not in members:
            raise ValueError(f'{npz_path}: no metadata member')
        mm = members.pop(_METADATA_KEY)
        try:
            meta = json.loads(str(mm[()]))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f'{npz_path}: the metadata member is not JSON: {exc}') from exc
        try:
            same = _canonical_json(meta) == _canonical_json(man.get('metadata'))
        except RecursionError as exc:
            raise ValueError(f'{man_path}: metadata nested too deep to compare: {exc}') from exc
        if not same:
            raise ValueError(f'{man_path}: metadata differs from the npz metadata (compared '
                             'as JSON text: 1, 1.0 and true differ)')
        s = cls._from_parts(members, meta)
        if set(s.arrays()) != set(members):
            raise ValueError(f'{npz_path}: members {sorted(set(s.arrays()) ^ set(members))} '
                             'missing or unexpected')
        s.__dict__['sha256'] = file_sha
        labels, want = man.get('labels'), s.labels()
        if not isinstance(labels, dict):
            raise ValueError(f'{man_path}: no labels block (D13)')
        missing = object()
        bad = sorted(k for k in set(labels) | set(want)
                     if labels.get(k, missing) != want.get(k, missing))
        if bad:
            raise ValueError(f'{man_path}: labels {bad} differ from the set\'s labels() '
                             '(D13)')
        return s

    @classmethod
    def _from_parts(cls, members: dict, meta: dict) -> 'SurrogateSet':
        if not isinstance(meta, dict) or meta.get('format') != FORMAT \
                or type(meta.get('format_version')) is not int \
                or meta['format_version'] != FORMAT_VERSION:
            raise ValueError(f'metadata is not {FORMAT} format_version {FORMAT_VERSION} '
                             '(an integer)')
        unknown = sorted(set(members) - _MEMBER_KEYS)
        if unknown:
            raise ValueError(f'unknown npz members {unknown}')
        kw = {_attr(k): v for k, v in members.items()}
        for k in ('group_structure', 'layout', 'approximations', 'provenance',
                  'model_fidelity'):
            if k not in meta:
                raise ValueError(f'metadata without {k}')
            kw[k] = meta[k]
        try:
            s = cls(**kw)
        except TypeError as exc:
            raise ValueError(f'incomplete surrogate arrays: {exc}') from exc
        for k, want in (('regions', s.n_regions), ('groups', s.groups),
                        ('families', s.families)):
            got = meta.get(k)
            if type(got) is not int or got != want:
                raise ValueError(f'metadata {k} = {got!r} differs from the arrays ({want}, '
                                 'an integer)')
        return s

    # -- labels -----------------------------------------------------------
    def labels(self, normalization: str | None = None) -> dict:
        """D13 labels: generator, model_fidelity, the surrogate sha256, the
        normalization (default: the set's own, DEFAULT_NORMALIZATION) and
        the approximation list. The list is the set's approximations, except
        that for a set with the transverse_leakage member an item equal to
        NO_TRANSVERSE_ITEM ("(8) no transverse-leakage term", false of its
        operator) is stated as MEMBER_TRANSVERSE_ITEM; the
        set's approximations attribute and metadata, hence its sha256, are
        unchanged. A set without the member, and a plane set
        (PLANE_APPROXIMATIONS holds no such item), get their list as is."""
        if normalization is not None and (not isinstance(normalization, str)
                                          or not normalization):
            raise ValueError('normalization must be a non-empty string')
        approx = list(self.approximations)
        if self.transverse_leakage is not None:
            approx = [MEMBER_TRANSVERSE_ITEM if a == NO_TRANSVERSE_ITEM else a for a in approx]
        return dict(generator=self.provenance['generator'],
                    model_fidelity=self.model_fidelity,
                    surrogate_sha256=self.sha256,
                    normalization=DEFAULT_NORMALIZATION if normalization is None
                    else normalization,
                    approximations=approx)

    # -- adapters ---------------------------------------------------------
    def _require_z(self, what: str) -> None:
        if self.layout != 'z':
            raise ValueError(f"{what} is defined for the 'z' layout only "
                             f'(this set is {self.layout!r})')

    def _region_index(self, r) -> int:
        if isinstance(r, bool) or not isinstance(r, (int, np.integer)) \
                or not 0 <= r < self.n_regions:
            raise ValueError(f'region index must be an integer in [0, {self.n_regions}), '
                             f'got {r!r}')
        return int(r)

    @staticmethod
    def _check_u(u) -> float:
        u = float(u)
        if not math.isfinite(u) or u < 0:
            raise ValueError(f'u must be finite and nonnegative, got {u}')
        return u

    def _x_edges(self) -> np.ndarray:
        """Slab coordinates x = z - z_lo of the region edges."""
        return self.z_edges_cm - self.z_edges_cm[0]

    def _solver_sigma_a(self) -> np.ndarray:
        """The sigma_a the solver adapters give (R, G): the reduced
        absorption itself for a set without transverse_leakage (the same
        array), else sigma_a + transverse_leakage, that one float64 addition
        (the removal by transverse leakage enters the solvers'
        removal; the field itself stays separate)."""
        if self.transverse_leakage is None:
            return self.sigma_a
        return self.sigma_a + self.transverse_leakage

    def _medium(self, r: int, u: float) -> dict:
        return dict(D=self.D[r].tolist(), v=self.v[r].tolist(),
                    sigma_a=self._solver_sigma_a()[r].tolist(),
                    nu_sigma_f=self.nu_sigma_f[r].tolist(), u=u,
                    scatter=self.scatter[r].tolist(),
                    chi_prompt=self.chi_prompt[r].tolist())

    def precursors(self) -> list[dict]:
        """The flowing precursor list: per family beta (per fissioning
        group), chi (chi_delayed, per birth group) and lambda."""
        return [{'beta': self.beta[i].tolist(), 'chi': self.chi_delayed[i].tolist(),
                 'lambda': float(self.lambda_[i])} for i in range(self.families)]

    def regions(self, u) -> list[dict]:
        """flowing region dicts dict(x0, x1, medium) on x = z - z_lo, one
        medium per region (its own (G, G) scatter[to, from] and
        chi_prompt; salt speed u). The medium's sigma_a is sigma_a +
        transverse_leakage for a set with that member."""
        self._require_z('regions()')
        u = self._check_u(u)
        x = self._x_edges()
        return [dict(x0=float(x[r]), x1=float(x[r+1]), medium=self._medium(r, u))
                for r in range(self.n_regions)]

    def cell_arrays(self, m, u) -> dict:
        """Each region cut into m equal cells: dict(mesh, D, v, sigma_a,
        nu_sigma_f, chi_prompt (G, n), scatter (G, G, n) [to, from, cell],
        u, groups, region (n,), the region of each cell). For a set with
        the transverse_leakage member sigma_a is sigma_a +
        transverse_leakage (the solvers' removal) and the dict also holds
        transverse_leakage (G, n), the field itself; a set without the
        member gives no such key. An 'rz' set is refused, naming
        cell_arrays_rz."""
        if self.layout == 'rz':
            raise ValueError("cell_arrays() is defined for the 'z' layout only; an 'rz' set "
                             'gives its fv2d inputs by cell_arrays_rz(m_r, m_z)')
        self._require_z('cell_arrays()')
        m = _positive_int(m, 'm')
        u = self._check_u(u)
        x = self._x_edges()
        w_r = np.diff(x)/m
        widths = np.repeat(w_r, m)
        centers = np.concatenate([x[r]+(np.arange(m)+0.5)*w_r[r]
                                  for r in range(self.n_regions)])
        mesh = Mesh1D(centers, widths, length=float(x[-1]))
        cell = np.repeat(np.arange(self.n_regions), m)
        src = dict(D=self.D, v=self.v, sigma_a=self._solver_sigma_a(),
                   nu_sigma_f=self.nu_sigma_f, chi_prompt=self.chi_prompt)
        out = {k: np.ascontiguousarray(src[k][cell].T)
               for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
        out['scatter'] = np.ascontiguousarray(self.scatter[cell].transpose(1, 2, 0))
        if self.transverse_leakage is not None:
            out['transverse_leakage'] = np.ascontiguousarray(self.transverse_leakage[cell].T)
        out.update(mesh=mesh, u=u, groups=self.groups, region=cell)
        return out

    def cell_arrays_rz(self, m_r, m_z) -> dict:
        """The fv2d inputs of an 'rz' set:
        each ring cut into m_r equal widths and each slice into m_z
        equal cells (positive integers). Returns dict(r_edges (n_r + 1,), the
        ring sub-edges, first 0.0 and last exactly r_edges_cm[-1] (the ring
        edges themselves exact); z_mesh, a Mesh1D on z - z_lo cut as
        cell_arrays cuts it; cells: D, v, sigma_a, nu_sigma_f, chi_prompt (G,
        n_r, n_z), D_z (G, n_r, n_z) only for a set with D_z, and scatter (G,
        G, n_r, n_z) as [to, from, column, axial cell], with cells[k][g, ir
        m_r + a, iz m_z + b] = k[iz N_r + ir, g] bitwise; region (n_r, n_z),
        the region of each cell; groups), for fv2d.system_2d(
        fv2d.grid_rz(r_edges[-1], r_edges=..., z_mesh=...), ...,
        cells=out['cells'], precursors=set.precursors()). D is the radial
        (and azimuthal) diffusion coefficient, D_z the axial one. Refused
        (ValueError) on a 'z' or 'xz' set."""
        if self.layout != 'rz':
            raise ValueError(f"cell_arrays_rz() is defined for the 'rz' layout only (this set "
                             f'is {self.layout!r}; a \'z\' set gives cell_arrays(m, u))')
        m_r = _positive_int(m_r, 'm_r')
        m_z = _positive_int(m_z, 'm_z')
        re = self.r_edges_cm
        nr = re.size-1
        w_r = np.diff(re)/m_r
        r_edges = np.concatenate([re[i]+np.arange(m_r)*w_r[i] for i in range(nr)]
                                 + [re[-1:]])
        x = self._x_edges()
        nz = x.size-1
        w_z = np.diff(x)/m_z
        widths = np.repeat(w_z, m_z)
        centers = np.concatenate([x[k]+(np.arange(m_z)+0.5)*w_z[k] for k in range(nz)])
        z_mesh = Mesh1D(centers, widths, length=float(x[-1]))
        ir = np.repeat(np.arange(nr), m_r)
        iz = np.repeat(np.arange(nz), m_z)
        region = iz[None, :]*nr+ir[:, None]          # (n_r, n_z), region r = iz N_r + ir
        src = dict(D=self.D, v=self.v, sigma_a=self._solver_sigma_a(),
                   nu_sigma_f=self.nu_sigma_f, chi_prompt=self.chi_prompt)
        keys = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')
        if self.D_z is not None:
            src['D_z'] = self.D_z
            keys += ('D_z',)
        cells = {k: np.ascontiguousarray(src[k][region].transpose(2, 0, 1)) for k in keys}
        cells['scatter'] = np.ascontiguousarray(self.scatter[region].transpose(2, 3, 0, 1))
        return dict(r_edges=r_edges, z_mesh=z_mesh, cells=cells, region=region,
                    groups=self.groups)

    def uniform_scatter(self) -> np.ndarray:
        """The (G, G) scatter[to, from] when every region's is bitwise
        equal; ValueError otherwise."""
        S0 = self.scatter[0]
        for r in range(1, self.n_regions):
            if not np.array_equal(self.scatter[r], S0):
                raise ValueError(f'the scatter matrix differs between regions 0 and {r}: '
                                 'no uniform (G, G) scatter')
        return np.array(S0, copy=True)

    def material_set(self, r, u=0.0, name: str | None = None) -> dict:
        """Region r as a material_set dict (config.validate passes), with
        salt speed u (default 0.0: the set carries none). Its sigma_a is
        sigma_a + transverse_leakage for a set with that member, and
        the schema's positivity is judged on that value. ValueError when
        the material_set schema cannot hold it, and on a set with D_z (the
        schema holds one D)."""
        if self.D_z is not None:
            raise ValueError('material_set.schema.json holds one diffusion coefficient; this '
                             "'rz' set carries the axial D_z beside the radial D: use "
                             'cell_arrays_rz(m_r, m_z) for its fv2d inputs')
        r = self._region_index(r)
        u = self._check_u(u)
        G, C = self.groups, self.families
        if G > 12:
            raise ValueError(f'material_set.schema.json: groups maximum 12; this set has '
                             f'G = {G} groups')
        if C > 12:
            raise ValueError(f'material_set.schema.json: precursors maxItems 12; this set '
                             f'has C = {C} families')
        for key in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            vals = (self._solver_sigma_a() if key == 'sigma_a' else getattr(self, key))[r]
            if np.any(vals <= 0):
                raise ValueError(
                    f'material_set.schema.json $defs/group_value: exclusiveMinimum 0 '
                    f'(every D, v, sigma_a and nu_sigma_f > 0); region {r} has {key} = '
                    f'{vals.tolist()}')
        if name is None:
            name = f'surrogate_r{r}'
        data = dict(name=name, groups=G,
                    units=dict(D='cm', v='cm/s', sigma_a='1/cm', nu_sigma_f='1/cm',
                               u='cm/s', beta='dimensionless', **{'lambda': '1/s'}),
                    medium=self._medium(r, u), precursors=self.precursors())
        config.validate(data, 'material_set')
        return data

    def material_yaml(self, r, u=0.0, name: str | None = None) -> str:
        """material_set(r, u, name) as YAML text: signed exponents with a
        mantissa dot (bitwise round trip through PyYAML), a header comment
        with the D13 labels: the label, generator, surrogate sha256
        (upper-case hex), normalization and approximation list (free text
        on one line each, unsigned exponents written signed)."""
        data = self.material_set(r, u, name)
        r = int(r)
        z = self.z_edges_cm
        if self.layout == 'z':
            where = f"z = [{_yaml_float(z[r])}, {_yaml_float(z[r+1])}] cm"
        elif self.layout == 'rz':
            nr = self.r_edges_cm.size-1
            iz, ir = divmod(r, nr)
            re = self.r_edges_cm
            where = (f"'rz' ring {ir} r = [{_yaml_float(re[ir])}, {_yaml_float(re[ir+1])}] cm, "
                     f"slice {iz} z = [{_yaml_float(z[iz])}, {_yaml_float(z[iz+1])}] cm")
        else:
            where = f"'xz' cell {r}"
        lab = self.labels()
        lines = [
            f'# Diffusion surrogate (model_fidelity: {lab["model_fidelity"]}): region {r} '
            f'of {self.n_regions}, {where},',
            f'# group structure {_comment_text(self.group_structure)}, '
            'group 0 the highest energy.',
            '# Condensed and homogenized multigroup diffusion data, a model (diffusion '
            'surrogate).',
            f'# generator: {_comment_text(lab["generator"])}',
            f'# surrogate sha256 (upper-case hex): {lab["surrogate_sha256"].upper()}',
            f'# normalization: {_comment_text(lab["normalization"])}',
            '# approximations:',
        ]
        lines += [f'#   {_comment_text(a)}' for a in lab['approximations']]
        lines += [
            f'name: {json.dumps(data["name"])}',
            f'groups: {data["groups"]}',
            'units:',
        ]
        lines += [f'  {k}: {json.dumps(v)}' for k, v in data['units'].items()]
        med = data['medium']
        lines.append('medium:')
        for k in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
            lines.append(f'  {k}: {_yaml_list(med[k])}')
        lines.append(f'  u: {_yaml_float(med["u"])}')
        lines.append('  scatter:')
        lines += [f'    - {_yaml_list(row)}' for row in med['scatter']]
        lines.append(f'  chi_prompt: {_yaml_list(med["chi_prompt"])}')
        if data['precursors']:
            lines.append('precursors:')
            for p in data['precursors']:
                lines.append(f'  - beta: {_yaml_list(p["beta"])}')
                lines.append(f'    chi: {_yaml_list(p["chi"])}')
                lines.append(f'    lambda: {_yaml_float(p["lambda"])}')
        else:
            lines.append('precursors: []')
        return '\n'.join(lines) + '\n'

    def _cell_regions(self, mesh: Mesh1D) -> np.ndarray:
        """Region of each cell of mesh (slab coordinates); every cell must
        lie in one region (faces within 1e-9 L of a region edge count as on
        it) and the mesh must span the slab."""
        if not isinstance(mesh, Mesh1D):
            raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
        L = self.slab_length
        if not np.isclose(mesh.length, L, rtol=1e-12, atol=0.0):
            raise ValueError(f'mesh length {mesh.length} differs from the slab length {L}')
        x = self._x_edges()
        faces = np.concatenate([[0.0], np.cumsum(mesh.cell_widths)])
        idx = np.clip(np.searchsorted(x, mesh.cell_centers, side='right')-1,
                      0, self.n_regions-1)
        tol = 1e-9*L
        bad = np.nonzero((faces[:-1] < x[idx]-tol) | (faces[1:] > x[idx+1]+tol))[0]
        if bad.size:
            raise ValueError(f'mesh cell {int(bad[0])} straddles a region edge: every '
                             'cell must lie in one region')
        return idx

    def basis_state(self, mesh: Mesh1D, phi0, u) -> mpact.BasisState:
        """An mpact.BasisState on mesh (every cell inside one region) with
        the set's per-cell coefficients (sigma_a + transverse_leakage for a
        set with that member), its uniform (G, G) scatter (else
        ValueError), chi_prompt (G, n), precursors(), phi0 (G, n) and salt
        speed u (> 0, BasisState's rule)."""
        self._require_z('basis_state()')
        S = self.uniform_scatter()
        cell = self._cell_regions(mesh)
        src = dict(D=self.D, v=self.v, sigma_a=self._solver_sigma_a(),
                   nu_sigma_f=self.nu_sigma_f, chi_prompt=self.chi_prompt)
        a = {k: np.ascontiguousarray(src[k][cell].T)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
        return mpact.BasisState(mesh, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'],
                                u=u, scatter=S, phi0=phi0,
                                precursors=self.precursors(), chi_prompt=a['chi_prompt'])


def _positive_int(m, name: str) -> int:
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError(f'{name} must be a positive integer, got {m!r}')
    return int(m)


def read(directory) -> SurrogateSet:
    """SurrogateSet.read(directory)."""
    return SurrogateSet.read(directory)


# ---------------------------------------------------------------------------
# plane homogenization
# ---------------------------------------------------------------------------

PLANE_NPZ_NAME = 'plane.npz'
PLANE_KIND = 'mgxs_surrogate plane moments'
# per-structure members of plane.npz read here ('<structure>__<name>', (R, G))
_PLANE_READ = ('D_plane', 'D_plane_std', 'D_J', 'D_J_std', 'Sigma_L', 'Sigma_L_std',
               'unresolved')


def _plane_file(plane) -> tuple[Path, bytes]:
    try:
        p = Path(plane)
    except TypeError as exc:
        raise ValueError(f'with_plane_homogenization: plane must be a path to '
                         f'{PLANE_NPZ_NAME} or to a directory holding it, got {plane!r}') from exc
    if p.is_dir():
        p = p/PLANE_NPZ_NAME
    if not p.is_file():
        raise ValueError(f'with_plane_homogenization: {p} is not a file (the import tool\'s '
                         f'plane/{PLANE_NPZ_NAME})')
    try:
        return p, p.read_bytes()
    except OSError as exc:
        raise ValueError(f'with_plane_homogenization: {p} unreadable: {exc}') from exc


def _plane_deck(approximations, what: str) -> tuple[tuple, str]:
    """The plane approximations and vacuum cylinder of a set's deck, read
    off its approximations: a set holding a (6m) item is an MSRE set
    (MSRE_PLANE_APPROXIMATIONS, r = 156.21 cm); a set holding TRIGA's item
    (6) and neither MSRE fuel item a TRIGA set (PLANE_APPROXIMATIONS, r =
    90 cm); ValueError for any other set (a set of an unknown deck, one
    holding both decks' items included)."""
    triga = APPROXIMATIONS[5] in approximations
    msre_m = _has_prefix(approximations, FLOWING_FUEL_PREFIX)
    msre_s = _has_prefix(approximations, STATIC_FUEL_PREFIX)
    if msre_m and not triga:
        return MSRE_PLANE_APPROXIMATIONS, 'r = 156.21 cm'
    if triga and not (msre_m or msre_s):
        return PLANE_APPROXIMATIONS, 'r = 90 cm'
    raise ValueError(f'{what}: a set of an unknown deck: its approximations hold neither '
                     f'TRIGA\'s item (6) {APPROXIMATIONS[5]!r} alone nor an MSRE '
                     f'{FLOWING_FUEL_PREFIX} item (no plane approximations are fixed for it)')


def with_plane_homogenization(surrogate: SurrogateSet, plane) -> SurrogateSet:
    """The plane set of a 'z' surrogate set:
    the set with D = D_plane (D_std = D_plane_std) and transverse_leakage =
    Sigma_L (transverse_leakage_std = Sigma_L_std) of the import tool's
    plane file for the set's structure (``plane/plane.npz`` of an export
    with plane moments: '<structure>__<name>'
    arrays over the kept Z slices and a JSON 'metadata' member),
    approximations = PLANE_APPROXIMATIONS for a TRIGA set (one holding
    TRIGA's item (6) and no MSRE fuel item) or MSRE_PLANE_APPROXIMATIONS for
    an MSRE set (one holding a (6m) item), and the
    provenance gaining 'plane': the plane.npz sha256, the base set's sha256,
    the structure, the kept range, the replicas, the file's rules and
    thresholds, and the unresolved slices per group (set region index and
    Z-mesh slice index). Every other array and the metadata stay the set's.

    plane: a path to plane.npz or to a directory holding it. ValueError
    (each before any set is made): a set that is not a 'z' SurrogateSet or
    already carries transverse_leakage; a set of an unknown deck (neither
    of the two above, _plane_deck); a file that is not the tool's
    plane npz (kind, metadata); the set's group_structure not among the
    file's structures; the file's Z set sha256 for that structure not the
    set's (a plane file of another set); its kept range k0..k1 not the
    set's (R = k1 - k0 + 1, the set's provenance domain
    kept_regions_of_mesh when it has one, and z_edges_cm equal bit for
    bit); its group edges not the set's (a non-numeric or bool entry, or
    one too large for a double, is this ValueError, not a TypeError); a
    plane array not (R, G) (the unresolved mask bool); D_plane not
    finite and > 0, D_plane_std,
    Sigma_L or Sigma_L_std not finite and >= 0 (a plane file of one
    replica has NaN replica standard errors and is refused); D_plane or
    D_plane_std not the file's own rule (the set's D and D_std at
    the unresolved slices, D_J and D_J_std elsewhere, bit for bit). The
    returned set is validated as any SurrogateSet."""
    what = 'with_plane_homogenization'
    if not isinstance(surrogate, SurrogateSet):
        raise ValueError(f'{what}: surrogate must be a SurrogateSet')
    surrogate._require_z(f'{what}()')
    if surrogate.transverse_leakage is not None:
        raise ValueError(f'{what}: the set already carries transverse_leakage (a plane set?); '
                         'give the record set the plane file was made from')
    approx, cylinder = _plane_deck(surrogate.approximations, what)
    path, raw = _plane_file(plane)
    sha = _sha256_bytes(raw)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
    except (ValueError, OSError, EOFError) + _ZIP_ERRORS as exc:
        raise ValueError(f'{what}: {path} is not an npz: {exc}') from exc
    try:
        meta = json.loads(str(arrays['metadata'][()]))
    except (KeyError, ValueError, IndexError, RecursionError) as exc:
        raise ValueError(f'{what}: {path} has no JSON metadata member') from exc
    if not isinstance(meta, dict) or meta.get('kind') != PLANE_KIND:
        raise ValueError(f'{what}: {path} is not a plane-moment file (metadata kind '
                         f'{PLANE_KIND!r})')
    s = surrogate.group_structure
    structures = meta.get('structures')
    if not isinstance(structures, list) or s not in structures:
        raise ValueError(f'{what}: the set\'s structure {s!r} is not among the plane file\'s '
                         f'structures {structures!r}')
    zsha = meta.get('z_set_sha256')
    if not isinstance(zsha, dict) or zsha.get(s) != surrogate.sha256:
        got = zsha.get(s) if isinstance(zsha, dict) else None
        raise ValueError(f'{what}: the plane file was made from the {s} set {got!r}, not this '
                         f'set {surrogate.sha256} (a plane file of another set)')
    R, G = surrogate.n_regions, surrogate.groups
    k0, k1 = meta.get('k0'), meta.get('k1')
    if type(k0) is not int or type(k1) is not int or k1-k0+1 != R:
        raise ValueError(f'{what}: the plane file\'s kept range k0..k1 = {k0!r}..{k1!r} does '
                         f'not hold the set\'s R = {R} slices')
    dom = surrogate.provenance.get('domain')
    if isinstance(dom, Mapping) and 'kept_regions_of_mesh' in dom:
        kept = dom['kept_regions_of_mesh']
        if not isinstance(kept, tuple) or list(kept) != [k0, k1]:
            raise ValueError(f'{what}: the plane file\'s kept range [{k0}, {k1}] is not the '
                             f'set\'s kept_regions_of_mesh {_thaw(kept)!r}')
    ze = arrays.get('z_edges_cm')
    if ze is None or ze.shape != surrogate.z_edges_cm.shape \
            or not np.array_equal(ze, surrogate.z_edges_cm):
        raise ValueError(f'{what}: the plane file\'s z_edges_cm are not the set\'s (another '
                         'kept range)')
    ge = meta.get('group_edges_ev_msrnoise')
    ge = ge.get(s) if isinstance(ge, dict) else None
    # The only metadata list this function casts. A non-numeric or bool
    # entry is refused by the documented ValueError, not by numpy's TypeError
    # (and True would read as 1.0 eV).
    numeric = (isinstance(ge, list) and len(ge) == G+1
               and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ge))
    edges = None
    if numeric:
        try:
            edges = np.asarray(ge, dtype=float)
        except OverflowError:
            raise ValueError(
                f'{what}: the plane file\'s {s} group edges are not the set\'s') from None
    if not numeric or not np.array_equal(edges, surrogate.group_edges_ev):
        raise ValueError(f'{what}: the plane file\'s {s} group edges are not the set\'s')
    a = {}
    for name in _PLANE_READ:
        key = f'{s}__{name}'
        if key not in arrays:
            raise ValueError(f'{what}: {path} has no member {key}')
        arr = arrays[key]
        if arr.shape != (R, G):
            raise ValueError(f'{what}: {key} has shape {arr.shape}, not the set\'s (R, G) = '
                             f'({R}, {G})')
        if name == 'unresolved':
            if arr.dtype != np.bool_:
                raise ValueError(f'{what}: {key} must be a bool mask, got dtype {arr.dtype}')
        elif arr.dtype.kind != 'f':
            raise ValueError(f'{what}: {key} must be real floats, got dtype {arr.dtype}')
        a[name] = np.array(arr, copy=True)
    D, D_std, L, L_std, mask = (a['D_plane'], a['D_plane_std'], a['Sigma_L'],
                                a['Sigma_L_std'], a['unresolved'])
    if not np.all(np.isfinite(D)) or np.any(D <= 0):
        raise ValueError(f'{what}: {s}__D_plane must be finite and positive')
    for name, arr in (('D_plane_std', D_std), ('Sigma_L', L), ('Sigma_L_std', L_std)):
        if np.any(np.isnan(arr)):
            raise ValueError(f'{what}: {s}__{name} holds NaN (a plane file of one replica has '
                             'NaN replica standard errors: refused, V8)')
        if not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError(f'{what}: {s}__{name} must be finite and nonnegative')
    rule_D = np.where(mask, surrogate.D, a['D_J'])
    rule_std = np.where(mask, surrogate.D_std, a['D_J_std'])
    if not (np.array_equal(D, rule_D) and np.array_equal(D_std, rule_std)):
        raise ValueError(f'{what}: {s}__D_plane / D_plane_std are not by the rule of this '
                         'set (its D and D_std at the unresolved slices, D_J and D_J_std '
                         'elsewhere)')
    unresolved = [np.flatnonzero(mask[:, g]).tolist() for g in range(G)]
    prov = _thaw(surrogate.provenance)
    prov['plane'] = dict(
        plane_npz_sha256=sha, base_surrogate_sha256=surrogate.sha256, structure=s,
        k0=k0, k1=k1, n_replicas=meta.get('n_replicas'), seeds=meta.get('seeds'),
        rules=meta.get('rules'), thresholds=meta.get('thresholds'),
        unresolved_regions=unresolved,
        unresolved_mesh_slices=[[k0+r for r in u] for u in unresolved],
        unresolved_counts=[len(u) for u in unresolved],
        D=('D_plane: D_J = 1/(3 Sigma_tr,J), the current-weighted transport cross section, on '
           'the resolved slices; the base set\'s D and D_std on the unresolved slices'),
        transverse_leakage=f'Sigma_L = L / phi_TL (the tallied CE leakage through the {cylinder} '
                           'vacuum cylinder per slice and group over the tracklength flux)')
    return dataclasses.replace(surrogate, D=D, D_std=D_std, transverse_leakage=L,
                               transverse_leakage_std=L_std,
                               approximations=approx, provenance=prov)


# ---------------------------------------------------------------------------
# static state: the FV lambda-mode
# ---------------------------------------------------------------------------

# The stagnant limit of flowing, salt speed u = 1e-8 cm/s, open inlet.
STAGNANT_U = 1e-8
# Every static record says what it does not verify.
STATIC_NOTE = ('static agreement with the CE run verifies no frequency response '
               '(a static state and static comparison, not a noise kernel)')
STATE_NORMALIZATION = (
    'phi0 and C0 at unit production of the critical system, '
    'sum_g int (nu_sigma_f,g / k_FV) phi0_g dx = 1 (the production with the '
    "set's own nu_sigma_f is then k_FV); psi0 the density of the dx-weighted "
    'adjoint, normalized <psi0, F x0> = 1, F = -B / k_FV (prompt fission and '
    'precursor production)')
# faces of the lambda-mode: the slab's extrapolated boundary or a mirror
_LAMBDA_FACES = ('zero_flux', 'reflecting')
_EIG_NEV = 3                # eigenvalues computed (dominant, second, third)
_EIG_DENSE_MAX = 16         # below this size the eigenproblem is solved dense
_IMAG_RTOL = 1e-12          # a real dominant eigenvalue / eigenvector
_ADJOINT_RTOL = 1e-10       # |k_adj - k| / k of the transposed problem


@dataclasses.dataclass(frozen=True, eq=False)
class StaticState:
    """The FV lambda-mode of a per-cell system (lambda_mode, static_state).

    k: k_FV, the dominant eigenvalue of -A0^-1 B. phi0 (G, n), C0 (C, n):
    the critical state at unit production of the critical system
    (STATE_NORMALIZATION). psi0 (G, n), psi0_C (C, n): the adjoint (left
    eigenvector by the transposed solve) as a density, normalized
    <psi0, F x0> = 1. eigenvalues: the computed eigenvalues of -A0^-1 B,
    largest modulus first. problem: the per-cell system solved (mesh,
    D, v, sigma_a, nu_sigma_f (unscaled), chi_prompt, scatter, groups, u,
    precursors, faces, loop). region (n,): the set region of each cell
    (static_state only). record: JSON data (values, checks, labels)."""

    k: float
    phi0: np.ndarray
    C0: np.ndarray
    psi0: np.ndarray
    psi0_C: np.ndarray
    eigenvalues: np.ndarray
    mesh: Mesh1D
    problem: Mapping
    record: Mapping
    region: np.ndarray | None = None

    @property
    def groups(self) -> int:
        return int(self.phi0.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.phi0.shape[1])

    @property
    def families(self) -> int:
        return int(self.C0.shape[0])

    def nu_sigma_f_critical(self) -> np.ndarray:
        """The critical system's nu_sigma_f (G, n): the unscaled one / k."""
        return np.asarray(self.problem['nu_sigma_f'])/self.k


def _readonly(a) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _fission_block(n: int, G: int, ns: np.ndarray, chi_p: np.ndarray,
                   betas: np.ndarray) -> sp.csc_matrix:
    """B of A(f) = A0 + f B: the part of the steady coupled block linear in
    nu_sigma_f, in the coupled block's state order (phi_1..phi_G,
    C_1..C_C). Neutron rows (g, h): -chi_p,g ns_h + chi_p,g beta_h ns_h
    (flowing._neutron_block's prompt term, beta_h = sum_i beta_ih);
    precursor rows (i, h): -beta_ih ns_h (coupled_block_arrays)."""
    C = betas.shape[0]
    births = [float(betas[:, h].sum()) for h in range(G)]
    blocks = [[None]*(G+C) for _ in range(G+C)]
    for g in range(G):
        chi = chi_p[g]
        for h in range(G):
            blocks[g][h] = sp.diags(-chi*ns[h]+chi*births[h]*ns[h], 0, shape=(n, n),
                                    format='csc')
    for i in range(C):
        for h in range(G):
            blocks[G+i][h] = sp.diags(-betas[i, h]*ns[h], 0, shape=(n, n), format='csc')
    for j in range(G, G+C):     # the precursor columns are zero: give bmat their width
        blocks[0][j] = sp.csc_matrix((n, n))
    return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def _dominant(apply, dense, N: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    """The eigenvalues (largest modulus first) and eigenvectors of the
    operator x -> apply(x): ARPACK (eigs, nev = 3, 'LM', tol = 0, v0 =
    ones) or, below _EIG_DENSE_MAX unknowns, the dense matrix dense()."""
    if N <= _EIG_DENSE_MAX:
        w, V = np.linalg.eig(dense())
    else:
        op = LinearOperator((N, N), matvec=apply, dtype=float)
        try:
            w, V = eigs(op, k=min(_EIG_NEV, N-2), which='LM', tol=0, v0=np.ones(N))
        except Exception as exc:            # ARPACK no convergence and the like
            raise ValueError(f'lambda_mode: the {what} eigenproblem did not converge '
                             f'({type(exc).__name__}: {exc})') from exc
    order = np.argsort(-np.abs(w), kind='stable')
    return np.asarray(w)[order], np.asarray(V)[:, order]


def _real_mode(w0, v0, nG: int, what: str) -> tuple[float, np.ndarray]:
    """The dominant eigenpair as real numbers: the eigenvalue real and
    positive, the vector scaled by its flux component of largest modulus
    (so the flux is positive where the mode is), its imaginary part zero
    within _IMAG_RTOL."""
    w0 = complex(w0)
    if not (np.isfinite(w0.real) and w0.real > 0
            and abs(w0.imag) <= _IMAG_RTOL*abs(w0)):
        raise ValueError(f'lambda_mode: the dominant {what} eigenvalue {w0!r} is not '
                         'real and positive')
    v = np.asarray(v0, dtype=complex)
    j = int(np.argmax(np.abs(v[:nG])))
    v = v/v[j]
    if np.abs(v.imag).max() > _IMAG_RTOL*np.abs(v).max():
        raise ValueError(f'lambda_mode: the dominant {what} eigenvector is not real')
    return w0.real, v.real.copy()


REFINE_FORM = 'bordered Newton on (x, 1/k), residual correction'


def _critical_measures(A_crit, B, k: float, x0: np.ndarray) -> tuple[float, float]:
    """The two criticality measures of a state x0 = (phi0, C0) for the
    critical steady block A_crit (nu_sigma_f / k; noise_sim.CellSystem.block
    (0.0) or the same flowing.coupled_block_arrays call), B the part linear
    in the unscaled nu_sigma_f (_fission_block):
    ratio = ||A_crit x0|| / ||F x0||, F x0 = -B x0 / k (max norms; inf when
    F x0 = 0), and the componentwise backward error
    cw = max_i |A_crit x0|_i / (|A_crit| |x0|)_i with 0/0 counted as 0 and
    x/0 as inf (the rule of tfm.operator._null_residual). Both are inf when
    x0, the residual A_crit x0, F x0, or |A_crit| |x0| is not finite."""
    r = A_crit@x0
    if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(r))):
        return float('inf'), float('inf')
    fis = -(B@x0)/k
    if not np.all(np.isfinite(fis)):
        return float('inf'), float('inf')
    den = float(np.abs(fis).max())
    ratio = float(np.abs(r).max())/den if den > 0 else float('inf')
    num = np.abs(r)
    cden = abs(A_crit)@np.abs(x0)
    if not np.all(np.isfinite(cden)):
        return float('inf'), float('inf')
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(cden > 0, num/np.where(cden > 0, cden, 1.0),
                     np.where(num > 0, np.inf, 0.0))
    return ratio, float(np.max(q))


def _bordered_step(A0, B, c: np.ndarray, x: np.ndarray, f: float) -> tuple[np.ndarray, float]:
    """One bordered Newton step (residual-correction form) on the pencil
    A0 x + f B x = 0 with the production row c^T x fixed:
    [[A0 + f B, B x], [c^T, 0]] [d; df] = [-(A0 x + f B x); 0], solved by
    splu of the (N + 1) csc matrix; returns (x + d, f + df). The bordered
    matrix is nonsingular where A0 + f B is singular (the critical f), and
    the correction comes from the residual, so small components keep
    their relative accuracy (the precedent tfm.operator._newton_step).
    ValueError when the step is not finite."""
    N = x.size
    Bx = B@x
    r = A0@x+f*Bx
    J = sp.bmat([[A0+f*B, sp.csc_matrix(Bx[:, None])],
                 [sp.csr_matrix(np.asarray(c, dtype=float)[None, :]), None]], format='csc')
    z = splu(J).solve(np.concatenate([-np.asarray(r, dtype=float), [0.0]]))
    if not np.all(np.isfinite(z)):
        raise ValueError('lambda_mode: the refinement step (bordered Newton) is not finite')
    return x+z[:N], float(f+z[N])


def lambda_mode(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, precursors: list[dict], *,
                u: float, scatter=None, chi_prompt=None, groups: int | None = None,
                left: str = 'zero_flux', right: str = 'zero_flux',
                loop_time_s: float | None = None,
                return_fraction: float = 1.0, refine: int = 0) -> StaticState:
    """The FV lambda-mode of the per-cell system of
    flowing.coupled_block_arrays (coefficients, groups, chi_prompt and the
    (G, G) or per-cell (G, G, n) scatter under its layout rules; u > 0;
    faces 'zero_flux' or 'reflecting'; loop_time_s None is the open inlet).

    k_FV is the dominant eigenvalue of -A0^-1 B, A(f) = A0 + f B the steady
    block with every nu_sigma_f multiplied by f (_fission_block: the prompt
    fission and the precursor production both scale), so that A(1/k_FV) is
    singular: the system with nu_sigma_f / k_FV is critical. A0 has no
    fission: a nonsingular M-matrix, so -A0^-1 B >= 0 and its dominant
    eigenvalue is real with a nonnegative eigenvector (Perron); the
    eigenpairs come from ARPACK (nev = 3, tol = 0, v0 = ones) on the
    operator x -> -splu(A0).solve(B x). The adjoint psi0 comes from the
    transposed operator y -> -splu(A0).solve(B^T y, trans='T') (the left
    eigenvector of the pencil; never trans='H'), as the density y / dx.
    ValueError: no fission; the dominant eigenvalue or vector not real; a
    flux component not positive (computed sign, every group and cell;
    the zero-flux face currents 2 D phi_b/dx_b then have the right sign,
    D > 0); the adjoint flux not positive; |k_adj - k_FV| > 1e-10 k_FV.
    The record's positivity holds face_current_left/right, per group over
    the production: +2 D phi_0/dx_0 and -2 D phi_n/dx_n on a zero-flux
    face, None on a reflecting face (its FV face current is 0).
    Normalization: STATE_NORMALIZATION.

    refine (keyword-only, default 0): the
    number of bordered Newton steps (_bordered_step, REFINE_FORM) on the
    forward pair (x0, f = 1/k_FV) after the eigensolver, the production
    row c (the unscaled nu_sigma_f dx on the flux rows, 0 on the
    precursor rows) held fixed; after the steps k_FV = 1/f, x0 is
    renormalized to unit critical production with the new k_FV, phi0 > 0
    is checked again (ValueError naming the refinement), and the adjoint
    (not refined) is renormalized to <psi0, F x0> = 1 with the new pair and
    checked |k_adj - k_FV| <= 1e-10 k_FV against the new k_FV. The step
    brings the componentwise backward error of the critical block to
    roundoff (the eigensolver's leaves O(1e-14) on the MSRE
    meshes), the precedent being tfm.operator.perron(refine=). With refine >= 1
    the record holds 'refine' (steps, form, k_eigensolver, dk_rel,
    dx0_max_rel, critical_ratio_before/after, the ratio of
    noise_sim.cell_system, and backward_error_componentwise_before/after,
    _critical_measures) and the method names the refinement; k_fv, the
    residuals, production_critical and positivity describe the refined
    pair. refine = 0 runs none of this: every field and the record are as
    before. bool, negative and non-integer values raise ValueError."""
    if isinstance(refine, bool) or not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError(f'lambda_mode: refine must be an integer >= 0, not {refine!r}')
    for name, face in (('left', left), ('right', right)):
        if face not in _LAMBDA_FACES:
            raise ValueError(f'lambda_mode: {name} face must be one of {_LAMBDA_FACES}, '
                             f'got {face!r}')
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
    u = float(u)
    if not math.isfinite(u) or u <= 0:
        raise ValueError(f'lambda_mode: u must be finite and positive, got {u}')
    n = mesh.n_cells
    G = flowing._group_count(D, n, groups, scatter, precursors, chi_prompt)
    ns = flowing._per_cell(nu_sigma_f, G, n, 'nu_sigma_f')
    if not np.all(np.isfinite(ns)) or np.any(ns < 0):
        raise ValueError('nu_sigma_f must be finite and nonnegative')
    if not np.any(ns > 0):
        raise ValueError('lambda_mode: nu_sigma_f is zero in every group and cell: '
                         'no fission, no lambda mode')
    chi_p = flowing._chi_prompt_cells(chi_prompt, G, n)
    check_precursors(precursors)
    betas, _ = flowing._precursor_arrays(precursors, G)
    S = flowing._scatter_arg(scatter, G, n)
    C = len(precursors)
    A = flowing.coupled_block_arrays(mesh, D, v, sigma_a, np.zeros((G, n)), u, precursors,
                                     0.0, loop_time_s, return_fraction, S, left, right,
                                     groups=G, chi_prompt=chi_p).tocsc()
    if np.any(A.data.imag != 0):
        raise ValueError('lambda_mode: the steady block is not real')
    A0 = sp.csc_matrix((np.ascontiguousarray(A.data.real), A.indices.copy(), A.indptr.copy()),
                       shape=A.shape)
    B = _fission_block(n, G, ns, chi_p, betas)
    BT = sp.csc_matrix(B.T)
    try:
        lu = splu(A0)
    except RuntimeError as exc:
        raise ValueError('lambda_mode: the block without fission is singular '
                         '(no absorption and no leakage?)') from exc
    N = n*(G+C)
    nG = n*G
    w, V = _dominant(lambda x: -lu.solve(B@x), lambda: -lu.solve(B.toarray()), N, 'forward')
    k, x = _real_mode(w[0], V[:, 0], nG, 'forward')
    phi = x[:nG].reshape(G, n)
    dx = np.asarray(mesh.cell_widths, dtype=float)
    D_cells = flowing._per_cell(D, G, n, 'D')
    if not np.all(phi > 0):
        bad = np.argwhere(~(phi > 0))[0]
        raise ValueError('lambda_mode: the dominant FV mode is not positive: '
                         f'phi[{bad[0]}, {bad[1]}] = {phi[bad[0], bad[1]]!r} (a flux '
                         'that is not positive in every group and cell)')
    # FV face currents (J = +D phi'): the half-cell form on a zero-flux face;
    # a reflecting face carries none (recorded as None)
    J0 = 2.0*D_cells[:, 0]*phi[:, 0]/dx[0] if left == 'zero_flux' else None
    JL = -2.0*D_cells[:, -1]*phi[:, -1]/dx[-1] if right == 'zero_flux' else None
    prod = float(np.sum((ns/k*phi)*dx[None, :]))
    x0 = x/prod
    refine_info = None
    if refine:
        k_eig, x_eig = k, x0
        S_cells = S if S.ndim == 3 else np.repeat(S[:, :, None], n, axis=2)

        def a_crit(kk):         # the critical block as noise_sim.CellSystem.block(0.0)
            return flowing.coupled_block_arrays(
                mesh, D_cells, flowing._per_cell(v, G, n, 'v'),
                flowing._per_cell(sigma_a, G, n, 'sigma_a'), ns/kk, u, precursors, 0.0,
                None if loop_time_s is None else float(loop_time_s), float(return_fraction),
                S_cells, left, right, groups=G, chi_prompt=chi_p)

        ratio_b, cw_b = _critical_measures(a_crit(k), B, k, x0)
        c = np.zeros(N)
        c[:nG] = (ns*dx[None, :]).ravel()
        f = 1.0/k
        for _ in range(int(refine)):
            x0, f = _bordered_step(A0, B, c, x0, f)
            if not (np.all(np.isfinite(x0)) and math.isfinite(f) and f > 0):
                raise ValueError('lambda_mode: the refinement step (bordered Newton) is not '
                                 'finite or gives 1/k <= 0')
        k = 1.0/f
        x0 = x0/float(np.sum((ns/k*x0[:nG].reshape(G, n))*dx[None, :]))
        phi = x0[:nG].reshape(G, n)
        if not np.all(phi > 0):
            bad = np.argwhere(~(phi > 0))[0]
            raise ValueError('lambda_mode: the refined FV mode (bordered Newton, refine = '
                             f'{int(refine)}) is not positive: phi[{bad[0]}, {bad[1]}] = '
                             f'{phi[bad[0], bad[1]]!r}')
        # face currents of the refined state, already at unit production
        J0 = 2.0*D_cells[:, 0]*phi[:, 0]/dx[0] if left == 'zero_flux' else None
        JL = -2.0*D_cells[:, -1]*phi[:, -1]/dx[-1] if right == 'zero_flux' else None
        prod = 1.0
        ratio_a, cw_a = _critical_measures(a_crit(k), B, k, x0)
        refine_info = {
            'steps': int(refine), 'form': REFINE_FORM, 'k_eigensolver': k_eig,
            'dk_rel': float(k/k_eig-1.0),
            'dx0_max_rel': float(np.abs(x0-x_eig).max()/np.abs(x_eig).max()),
            'critical_ratio_before': ratio_b, 'critical_ratio_after': ratio_a,
            'backward_error_componentwise_before': cw_b,
            'backward_error_componentwise_after': cw_a,
            'measures': ('critical_ratio = ||A(0) x0|| / ||F x0|| (max norms, '
                         'noise_sim.cell_system); backward_error_componentwise = max_i '
                         '|A(0) x0|_i / (|A(0)| |x0|)_i, 0/0 as 0, x/0 as inf; A(0) the steady '
                         'block with nu_sigma_f / k_FV'),
        }
    phi0 = x0[:nG].reshape(G, n)
    C0 = x0[nG:].reshape(C, n)
    # adjoint: left eigenvector of the pencil by the transposed solve
    wa, Va = _dominant(lambda y: -lu.solve(BT@y, trans='T'),
                       lambda: -lu.solve(BT.toarray(), trans='T'), N, 'adjoint')
    k_adj, y = _real_mode(wa[0], Va[:, 0], nG, 'adjoint')
    if abs(k_adj-k) > _ADJOINT_RTOL*k:
        raise ValueError(f'lambda_mode: the adjoint eigenvalue {k_adj!r} differs from '
                         f'k_FV = {k!r} by more than {_ADJOINT_RTOL:g} relative')
    if refine_info is not None and abs(k_adj-k_eig) > _ADJOINT_RTOL*k_eig:
        raise ValueError(f'lambda_mode: the adjoint eigenvalue {k_adj!r} differs from the '
                         f'eigensolver k_FV = {k_eig!r} by more than {_ADJOINT_RTOL:g} '
                         'relative')
    psi = y.reshape(G+C, n)/dx[None, :]
    if not np.all(psi[:G] > 0):
        raise ValueError('lambda_mode: the dominant adjoint flux is not positive in '
                         'every group and cell')
    Fx0 = -(B@x0)/k
    norm = float(y@Fx0)
    psi = psi/norm
    # residuals of the two eigenpairs (relative to the no-fission terms)
    r_f = A0@x0+(B@x0)/k
    r_a = A0.T@(y/norm)+(BT@(y/norm))/k
    res_f = float(np.abs(r_f).max()/max(np.abs(A0@x0).max(), 1e-300))
    res_a = float(np.abs(r_a).max()/max(np.abs(A0.T@(y/norm)).max(), 1e-300))
    ratio = float(abs(w[1])/abs(w[0])) if w.size > 1 else None
    record = {
        'kind': 'msrnoise FV lambda-mode',
        'msrnoise_version': _MSRNOISE_VERSION,
        'method': ('k_FV = dominant eigenvalue of -A0^-1 B, A(f) = A0 + f B the steady '
                   '(omega = 0) coupled block with nu_sigma_f scaled by f (prompt fission '
                   'and precursor production); ARPACK eigs nev = 3, which LM, tol 0, '
                   'v0 ones (dense eig below 17 unknowns); adjoint from the transposed '
                   "solve splu(A0).solve(., trans='T')"),
        'k_fv': k,
        'k_adjoint': k_adj,
        'adjoint_relative_difference': abs(k_adj-k)/k,
        'eigenvalues': [[float(z.real), float(z.imag)] for z in w],
        'second_to_first_ratio': ratio,
        'residual_forward': res_f,
        'residual_adjoint': res_a,
        'groups': G, 'n_cells': n, 'families': C, 'unknowns': N,
        'u_cm_s': u, 'left': left, 'right': right,
        'loop_time_s': loop_time_s, 'return_fraction': float(return_fraction),
        'normalization': STATE_NORMALIZATION,
        'production_critical': float(np.sum((ns/k*phi0)*dx[None, :])),
        'production_unscaled': float(np.sum((ns*phi0)*dx[None, :])),
        'positivity': {
            'flux_min_over_max_per_group': [float(phi0[g].min()/phi0[g].max())
                                            for g in range(G)],
            'adjoint_min_over_max_per_group': [float(psi[g].min()/psi[g].max())
                                               for g in range(G)],
            'face_current_left': None if J0 is None else (J0/prod).tolist(),
            'face_current_right': None if JL is None else (JL/prod).tolist(),
            'rule': ('phi0 > 0 in every group and cell (computed sign), which with D > 0 '
                     'implies on zero_flux faces J(0) = 2 D phi_0/dx_0 > 0, '
                     'J(L) = -2 D phi_n/dx_n < 0 (J = +D phi\'; recorded per group over '
                     'production, no separate test; None on a reflecting face, whose FV '
                     'face current is 0); psi0 flux > 0'),
            'holds': True,
        },
    }
    if refine_info is not None:
        record['method'] = (record['method']+f'; then {refine_info["steps"]} {REFINE_FORM} '
                            'step(s) on the forward pair (the adjoint not refined, '
                            'renormalized)')
        record['refine'] = refine_info
    problem = MappingProxyType(dict(
        D=_readonly(D_cells), v=_readonly(flowing._per_cell(v, G, n, 'v')),
        sigma_a=_readonly(flowing._per_cell(sigma_a, G, n, 'sigma_a')),
        nu_sigma_f=_readonly(ns), chi_prompt=_readonly(chi_p), scatter=_readonly(S),
        groups=G, u=u, precursors=tuple(MappingProxyType(dict(p)) for p in precursors),
        left=left, right=right, loop_time_s=loop_time_s,
        return_fraction=float(return_fraction)))
    return StaticState(k=k, phi0=_readonly(phi0), C0=_readonly(C0), psi0=_readonly(psi[:G]),
                       psi0_C=_readonly(psi[G:]), eigenvalues=_readonly(w), mesh=mesh,
                       problem=problem, record=MappingProxyType(record))


def static_state(surrogate: SurrogateSet, m: int = 8, *, u: float = STAGNANT_U) -> StaticState:
    """The FV lambda-mode of a 'z' surrogate set: lambda_mode on
    surrogate.cell_arrays(m, u) (each region cut into m equal cells, the
    set's per-cell (G, G, n) scatter and chi_prompt, its precursors()),
    zero-flux faces and an open inlet; u the stagnant limit 1e-8 cm/s by
    default. The record adds the D13 labels (normalization
    STATE_NORMALIZATION; for another u the fuel items of the stagnant limit
    and of a loop are dropped, _state_labels), the surrogate sha256, m, u and
    STATIC_NOTE; the state's region (n,) maps each cell to its set region."""
    if not isinstance(surrogate, SurrogateSet):
        raise ValueError('static_state: surrogate must be a SurrogateSet')
    surrogate._require_z('static_state()')
    u = SurrogateSet._check_u(u)
    if u <= 0:
        raise ValueError('static_state: u must be positive (the stagnant limit is '
                         f'u = {STAGNANT_U:g} cm/s)')
    ca = surrogate.cell_arrays(m, u)
    st = lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                     surrogate.precursors(), u=ca['u'], scatter=ca['scatter'],
                     chi_prompt=ca['chi_prompt'], groups=ca['groups'],
                     left='zero_flux', right='zero_flux', loop_time_s=None)
    record = dict(st.record)
    record.update({
        'kind': 'msrnoise.surrogate static state (FV lambda-mode)',
        'labels': _state_labels(surrogate, STATE_NORMALIZATION, u),
        'static_note': STATIC_NOTE,
        'surrogate_sha256': surrogate.sha256,
        'group_structure': surrogate.group_structure,
        'm': int(m),
        'regions': surrogate.n_regions,
        'inlet': 'open (loop_time_s None)',
    })
    return dataclasses.replace(st, record=MappingProxyType(record),
                               region=_readonly(ca['region']))


def _real_arg(name: str, val, what: str) -> float:
    """A real number (not bool, not complex) as a float; ValueError otherwise."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer,
                                                                   np.floating)):
        raise ValueError(f'{what}: {name} must be a real number, got {val!r}')
    return float(val)


def _loop_args(u, loop_time_s, return_fraction, what: str) -> tuple[float, float, float]:
    """u > 0 finite (cm/s), loop_time_s > 0 finite (s), 0 < return_fraction
    <= 1 (each a real number, NaN refused); ValueError otherwise."""
    u = _real_arg('u', u, what)
    if not (math.isfinite(u) and u > 0):
        raise ValueError(f'{what}: u must be finite and positive, got {u!r}')
    tau = _real_arg('loop_time_s', loop_time_s, what)
    if not (math.isfinite(tau) and tau > 0):
        raise ValueError(f'{what}: loop_time_s must be finite and positive (a loop), got '
                         f'{tau!r}')
    r = _real_arg('return_fraction', return_fraction, what)
    if not (0.0 < r <= 1.0):
        raise ValueError(f'{what}: return_fraction must lie in (0, 1], got {r!r}')
    return u, tau, r


def _fuel_labels(approximations, loop: bool, u: float, return_fraction=None) -> list:
    """The approximation list of a state or kernel with its fuel items
    stated as true of the operator: with a loop every (6s) item and
    TRIGA's item (6) (STAGNANT_ITEM) are dropped, and every kept (6m) item
    states the loop's return_fraction r: it must hold
    RETURN_FRACTION_ANCHOR exactly once, followed by '1 and no emission'
    (the set's text; ValueError naming the item otherwise), and that
    phrase becomes RETURN_FRACTION_ANCHOR + t + ' and no emission', t =
    _return_fraction_text(r) (at r = 1 the set's text bit for bit). With an
    open inlet every (6m) item is dropped, and also STAGNANT_ITEM and every
    (6s) item when u is not STAGNANT_U (not the stagnant limit). The input
    sequence is not changed (a new list is returned)."""
    if loop:
        if return_fraction is None:
            raise ValueError('_fuel_labels: a loop needs its return_fraction')
        t = _return_fraction_text(return_fraction)
    out = []
    for a in approximations:
        if loop:
            drop = a == STAGNANT_ITEM or a.startswith(STATIC_FUEL_PREFIX)
            if not drop and a.startswith(FLOWING_FUEL_PREFIX):
                if not _states_return_fraction(a, '1'):
                    raise ValueError(f'the {FLOWING_FUEL_PREFIX} item {a!r} does not hold '
                                     f'{RETURN_FRACTION_ANCHOR!r} exactly once, followed by '
                                     f"'1{_RETURN_FRACTION_TAIL}' (the set's text, r = 1)")
                a = a.replace(RETURN_FRACTION_ANCHOR + '1' + _RETURN_FRACTION_TAIL,
                              RETURN_FRACTION_ANCHOR + t + _RETURN_FRACTION_TAIL)
        else:
            drop = a.startswith(FLOWING_FUEL_PREFIX) or (
                u != STAGNANT_U and (a == STAGNANT_ITEM or a.startswith(STATIC_FUEL_PREFIX)))
        if not drop:
            out.append(a)
    return out


def _state_labels(surrogate: SurrogateSet, normalization: str, u: float,
                  loop_time_s=None, return_fraction=None) -> dict:
    """surrogate.labels(normalization) for a state of salt speed u: at the
    stagnant limit (u = STAGNANT_U, open inlet) the set's list as is; with
    moving salt (another u, or a loop) less the fuel items false of the
    state (_fuel_labels)."""
    labels = surrogate.labels(normalization=normalization)
    if u != STAGNANT_U or loop_time_s is not None:
        labels['approximations'] = _fuel_labels(labels['approximations'],
                                                loop_time_s is not None, u, return_fraction)
    return labels


def flowing_state(surrogate: SurrogateSet, m: int = 8, *, u, loop_time_s,
                  return_fraction=1.0) -> StaticState:
    """The FV lambda-mode of a 'z' surrogate set with flowing fuel and
    a loop: lambda_mode on
    surrogate.cell_arrays(m, u) (each region cut into m equal cells, the
    set's per-cell scatter and chi_prompt, its precursors()), zero-flux
    faces, and the external loop of delay loop_time_s returning the
    fraction return_fraction of the outlet precursors (decaying on the way,
    flowing.coupled_block_arrays: C_in,i = r exp(-lambda_i loop_time_s)
    C_out,i at omega = 0).

    Only a set whose approximations hold a (6m) item (FLOWING_FUEL_PREFIX,
    the MSRE sets) has a flowing state; ValueError for any other set (a
    TRIGA set is stagnant, approximation (6)) and for u not finite and > 0,
    loop_time_s not finite and > 0, return_fraction outside (0, 1] (each a
    real number; NaN and bool refused). The record is static_state's with
    inlet 'loop', loop_time_s and return_fraction, and the D13 labels with
    the fuel items of a loop (every (6s) item and TRIGA's item (6)
    dropped, the (6m) item stating return_fraction, _fuel_labels; a set
    whose (6m) item does not hold RETURN_FRACTION_ANCHOR exactly once,
    followed by '1 and no emission', is refused before the solve).
    static_state is unchanged (open inlet)."""
    what = 'flowing_state'
    if not isinstance(surrogate, SurrogateSet):
        raise ValueError(f'{what}: surrogate must be a SurrogateSet')
    surrogate._require_z(f'{what}()')
    if not _has_prefix(surrogate.approximations, FLOWING_FUEL_PREFIX):
        raise ValueError(f'{what}: the set\'s approximations hold no {FLOWING_FUEL_PREFIX} item '
                         '(flowing fuel with a loop): only such a set (MSRE) has a flowing '
                         'state; a TRIGA set is stagnant (approximation (6), static_state)')
    u, tau, r = _loop_args(u, loop_time_s, return_fraction, what)
    # The labels first: a set whose (6m) item lacks the anchor is refused before the solve.
    labels = surrogate.labels(normalization=STATE_NORMALIZATION)
    try:
        labels['approximations'] = _fuel_labels(labels['approximations'], True, u, r)
    except ValueError as exc:
        raise ValueError(f'{what}: {exc}') from None
    ca = surrogate.cell_arrays(m, u)
    st = lambda_mode(ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], ca['nu_sigma_f'],
                     surrogate.precursors(), u=ca['u'], scatter=ca['scatter'],
                     chi_prompt=ca['chi_prompt'], groups=ca['groups'],
                     left='zero_flux', right='zero_flux', loop_time_s=tau,
                     return_fraction=r)
    record = dict(st.record)
    record.update({
        'kind': 'msrnoise.surrogate flowing state (FV lambda-mode with a loop)',
        'labels': labels,
        'static_note': STATIC_NOTE,
        'surrogate_sha256': surrogate.sha256,
        'group_structure': surrogate.group_structure,
        'm': int(m),
        'regions': surrogate.n_regions,
        'inlet': 'loop',
        'loop_time_s': tau,
        'return_fraction': r,
    })
    return dataclasses.replace(st, record=MappingProxyType(record),
                               region=_readonly(ca['region']))


# ---------------------------------------------------------------------------
# static comparison with the CE run
# ---------------------------------------------------------------------------

COMPARISON_NORMALIZATION = (
    'F per slice at unit total (FV and CE); flux per slice at unit total '
    "production with the set's nu_sigma_f (FV: slice integral of phi0 over "
    'sum_g int nu_sigma_f phi0; CE: flux / sum_{r,g} nu_sigma_f flux); axial '
    'currents and balance terms per source neutron of the CE run')


def _abs_max_error(x: np.ndarray, ref: np.ndarray) -> float:
    """max|x - ref| / max|ref| (abs-max denominator)."""
    den = float(np.abs(ref).max())
    if not den > 0:
        raise ValueError('static_comparison: a reference quantity is zero everywhere')
    return float(np.abs(x-ref).max()/den)


def _fick_currents(surrogate: SurrogateSet) -> np.ndarray:
    """Net +z currents (R - 1, G) on the interior slice faces from Fick's
    law with the CE slice fluxes and the FV's face D:
    J_f = -D_f (flux_f / dz_f - flux_{f-1} / dz_{f-1}) / c_f, flux the CE
    slice integral per source neutron (so flux / dz is the transverse
    integral of the slice-average flux, the same transverse integral as
    the face current), D_f = 2 D_{f-1} D_f / (D_{f-1} + D_f) (the harmonic
    mean), c_f the slice-centre distance. This is flowing.leakage's face
    conductance where the slices have one width or one D; where both differ
    leakage puts the two half cells in series, which this estimate does
    not."""
    dz = np.diff(surrogate.z_edges_cm)
    phi = surrogate.flux/dz[:, None]
    Dr = surrogate.D
    Df = 2.0*Dr[:-1]*Dr[1:]/(Dr[:-1]+Dr[1:])
    c = 0.5*(dz[:-1]+dz[1:])
    return -Df*(phi[1:]-phi[:-1])/c[:, None]


def _balance(surrogate: SurrogateSet, k_ce: float) -> dict:
    """Per-slice per-group balance residual of the CE quantities (the
    surrogate's diffusion balance evaluated with the CE flux, the CE axial
    currents and k_CE): res = (J_{r+1} - J_r) + (sigma_a + out-scatter) flux
    - in-scatter - births / k_CE, births_g = sum_h [chi_p,g (1 - beta_h)
    + sum_i chi_d,ig beta_ih] nu_sigma_f,h flux_h; rel = res / removal,
    removal = (sigma_a + out-scatter) flux. The residual holds each slice's
    transverse leakage (the surrogate has no transverse-leakage term,
    approximation (8): res ~ -radial leakage) and the map's conservation error. A set
    with the transverse_leakage member counts it in the removal,
    removal = ((sigma_a + transverse_leakage) + out-scatter) flux (the
    solvers' sigma_a), so the residual then holds what that term leaves."""
    J = surrogate.axial_current
    phi = surrogate.flux
    S = surrogate.scatter
    G = surrogate.groups
    eye = np.eye(G, dtype=bool)
    out = np.stack([S[:, :, g][:, ~eye[g]].sum(axis=1) for g in range(G)], axis=1)
    inn = np.stack([(S[:, g, :][:, ~eye[g]]*phi[:, ~eye[g]]).sum(axis=1) for g in range(G)],
                   axis=1)
    beta_h = surrogate.beta.sum(axis=0)                       # (G,) by fissioning group
    prod = surrogate.nu_sigma_f*phi                           # (R, G) by fissioning group
    prompt = surrogate.chi_prompt*((1.0-beta_h)[None, :]*prod).sum(axis=1)[:, None]
    delayed = ((surrogate.beta[None, :, :]*prod[:, None, :]).sum(axis=2)
               @ surrogate.chi_delayed)                       # (R, G)
    births = prompt+delayed
    removal = (surrogate._solver_sigma_a()+out)*phi
    leak = J[1:]-J[:-1]
    res = leak+removal-inn-births/k_ce
    rel = np.divide(res, removal, out=np.full_like(res, np.nan), where=removal > 0)
    return dict(residual=res, relative=rel, removal=removal, leakage=leak,
                births=births/k_ce, total_production=float(prod.sum()))


def _fv_axial_currents(surrogate: SurrogateSet, state: StaticState, P: float,
                       prod_ce: float) -> dict:
    """axial_current_fv of static_comparison: the FV's own net +z
    current on the interior slice faces of one state (static_comparison
    docstring), with the face conductance of flowing.leakage, at unit
    production with the set's nu_sigma_f, against the CE axial current at
    unit production."""
    R, G = surrogate.n_regions, surrogate.groups
    region = np.asarray(state.region)
    il = np.flatnonzero(region[1:] != region[:-1])        # last cell of each slice
    if il.size != R-1:
        raise ValueError('static_comparison: the state\'s cells do not follow the set\'s '
                         'regions in order')
    ir = il+1
    dx = np.asarray(state.mesh.cell_widths, dtype=float)
    Dc = np.asarray(state.problem['D'], dtype=float)
    phi = np.asarray(state.phi0)/P
    num, den = flowing._face_conductance(dx[il], dx[ir], Dc[:, il], Dc[:, ir],
                                         0.5*(dx[il]+dx[ir]))
    Jfv = (-num*(phi[:, ir]-phi[:, il])/den).T                      # (R - 1, G)
    Jce = surrogate.axial_current[1:-1]/prod_ce
    return dict(
        e_J_fv=[_abs_max_error(Jfv[:, g], Jce[:, g]) for g in range(G)],
        sum_abs_ratio_fv_over_ce=[float(np.abs(Jfv[:, g]).sum()/np.abs(Jce[:, g]).sum())
                                  for g in range(G)],
        J_fv=Jfv.tolist(), J_ce_unit_production=Jce.tolist(), n_faces=int(R-1),
        rule=('the R - 1 interior slice faces; J_FV = -K (phi_b - phi_a), a the last cell of a '
              'slice, b the first of the next, K the face conductance of flowing.leakage: '
              '2 D_a D_b/(dx_a D_b + dx_b D_a) where both the widths and D differ, else D_f/c, '
              'D_f = 2 D_a D_b/(D_a + D_b), c = (dx_a + dx_b)/2, '
              'phi = phi0 / sum_g int nu_sigma_f,g phi0_g dx (unit production with '
              'the set\'s nu_sigma_f); J_CE = axial_current / sum_{r,g} nu_sigma_f flux (unit '
              'production); e_J_fv = max|J_FV - J_CE| / max|J_CE| per group; net +z'))


def static_comparison(surrogate: SurrogateSet, states, k_ce: float, *,
                      ce_fission_production=None) -> dict:
    """Static quantities of FV states of a 'z' set against the CE run it
    was condensed from (the static comparison). Static agreement
    only: it verifies no frequency response (STATIC_NOTE).

    states: one StaticState of static_state(surrogate, m) or a sequence of
    them with distinct m (a state of another set, u, face set or loop is
    refused). k_ce: the CE eigenvalue (k_combined of its state points). ce_fission_production:
    the CE fission production per slice (R,) (default the set's own
    fission_production), taken at unit total.

    Per state (key 'states', by m): k_FV, 1/k_FV, delta_rho_pcm = 1e5
    (1/k_ce - 1/k_FV); F (R,) the FV fission production per slice at unit
    total and e_F = max|F - F_CE| / max|F_CE|; e_phi (G,) of the slice
    fluxes at unit production (COMPARISON_NORMALIZATION) and, beside it,
    e_phi_shape (G,) with each group at unit total. Richardson (the two
    finest states, m_f = 2 m_c, order 2 assumed): (1/k)_inf =
    (4/k_f - 1/k_c)/3, k_inf, delta_rho_inf_pcm; with three states m, 2m,
    4m also the observed order log2(|1/k_m - 1/k_2m| / |1/k_2m - 1/k_4m|).
    Mesh independent (the set's CE quantities): e_J (G,) of Fick's law
    against the CE axial current on the interior faces (_fick_currents)
    and the per-slice balance residual over the removal rate (_balance),
    max |rel| per group, the sum of the residuals (about -L_rad without a
    transverse_leakage member) and the CE production over k_ce,
    and per state also axial_current_fv (None for a
    set without CE axial currents): the FV's own net +z current on the R - 1
    interior slice faces, J_FV = -K (phi_b - phi_a) between the last cell a
    of a slice and the first cell b of the next, K the face conductance of
    flowing.leakage: 2 D_a D_b / (dx_a D_b + dx_b D_a) where both the
    widths and D differ, else D_f / c, D_f = 2 D_a D_b / (D_a + D_b)
    (harmonic), c = (dx_a + dx_b)/2; phi = phi0 / P at unit
    production with the set's nu_sigma_f (P = sum_g int nu_sigma_f,g phi0_g
    dx), against J_CE / sum_{r,g} nu_sigma_f flux (the CE axial current at
    unit production, COMPARISON_NORMALIZATION): e_J_fv (G,) = max|J_FV -
    J_CE| / max|J_CE| per group, and sum |J_FV| / sum |J_CE| per group;
    and balance.removal_rule. The labels' fuel items are those true of the
    states (_state_labels).
    Returns JSON data (arrays as lists)."""
    if not isinstance(surrogate, SurrogateSet):
        raise ValueError('static_comparison: surrogate must be a SurrogateSet')
    surrogate._require_z('static_comparison()')
    if isinstance(states, StaticState):
        states = [states]
    states = list(states)
    if not states or not all(isinstance(s, StaticState) for s in states):
        raise ValueError('static_comparison: states must be StaticState objects '
                         '(static_state)')
    k_ce = float(k_ce)
    if not math.isfinite(k_ce) or k_ce <= 0:
        raise ValueError(f'static_comparison: k_ce must be finite and positive, got {k_ce}')
    sha = surrogate.sha256
    ms = []
    for s in states:
        rec = s.record
        if rec.get('surrogate_sha256') != sha or s.region is None:
            raise ValueError('static_comparison: a state of another surrogate set (its '
                             'record names another surrogate sha256)')
        ms.append(int(rec['m']))
    if len(set(ms)) != len(ms):
        raise ValueError(f'static_comparison: two states with the same m ({ms})')
    keys = {(s.record['u_cm_s'], s.record['left'], s.record['right'],
             s.record['loop_time_s'], s.record['return_fraction']) for s in states}
    if len(keys) != 1:
        raise ValueError('static_comparison: the states differ in u, faces or loop')
    R, G = surrogate.n_regions, surrogate.groups
    if ce_fission_production is None:
        fce = np.array(surrogate.fission_production, dtype=float)
    else:
        fce = np.array(ce_fission_production, dtype=float)
        if fce.shape != (R,) or not np.all(np.isfinite(fce)) or np.any(fce < 0):
            raise ValueError(f'static_comparison: ce_fission_production must be (R,) = '
                             f'({R},), finite and nonnegative')
    if not fce.sum() > 0:
        raise ValueError('static_comparison: the CE fission production is zero')
    fce = fce/fce.sum()
    ns_r, phi_ce = surrogate.nu_sigma_f, surrogate.flux
    prod_ce = float((ns_r*phi_ce).sum())
    Phi_ce = phi_ce/prod_ce
    shape_ce = phi_ce/phi_ce.sum(axis=0)[None, :]
    per_m = {}
    order = np.argsort(ms, kind='stable')
    for idx in order:
        s = states[idx]
        dx = np.asarray(s.mesh.cell_widths, dtype=float)
        ns = np.asarray(s.problem['nu_sigma_f'])
        F = np.bincount(s.region, weights=(ns*s.phi0).sum(axis=0)*dx, minlength=R)
        Phi = np.stack([np.bincount(s.region, weights=s.phi0[g]*dx, minlength=R)
                        for g in range(G)], axis=1)                     # (R, G)
        P = float(F.sum())
        acf = None
        if surrogate.axial_current is not None:
            acf = _fv_axial_currents(surrogate, s, P, prod_ce)
        per_m[str(ms[idx])] = dict(
            k_fv=s.k, inv_k_fv=1.0/s.k, delta_rho_pcm=1e5*(1.0/k_ce-1.0/s.k),
            second_to_first_ratio=s.record.get('second_to_first_ratio'),
            F_unit_total=(F/P).tolist(), e_F=_abs_max_error(F/P, fce),
            e_phi=[_abs_max_error(Phi[:, g]/P, Phi_ce[:, g]) for g in range(G)],
            e_phi_shape=[_abs_max_error(Phi[:, g]/Phi[:, g].sum(), shape_ce[:, g])
                         for g in range(G)],
            flux_unit_production=(Phi/P).tolist(),
            axial_current_fv=acf)
    rich = None
    srt = sorted(ms)
    if len(srt) >= 2 and srt[-1] == 2*srt[-2]:
        mc, mf = srt[-2], srt[-1]
        ic, i_f = per_m[str(mc)]['inv_k_fv'], per_m[str(mf)]['inv_k_fv']
        inv_inf = (4.0*i_f-ic)/3.0
        rich = dict(pair=[mc, mf], order_assumed=2, inv_k_inf=inv_inf, k_inf=1.0/inv_inf,
                    delta_rho_inf_pcm=1e5*(1.0/k_ce-inv_inf), observed_order=None)
        if len(srt) >= 3 and srt[-2] == 2*srt[-3]:
            i3 = per_m[str(srt[-3])]['inv_k_fv']
            d1, d2 = abs(i3-ic), abs(ic-i_f)
            rich['observed_order'] = float(math.log2(d1/d2)) if d1 > 0 and d2 > 0 else None
            rich['observed_order_meshes'] = srt[-3:]
    out = dict(
        kind='msrnoise.surrogate static comparison',
        static_note=STATIC_NOTE,
        labels=_state_labels(surrogate, COMPARISON_NORMALIZATION,
                             states[0].record['u_cm_s'], states[0].record['loop_time_s'],
                             states[0].record['return_fraction']),
        surrogate_sha256=sha, group_structure=surrogate.group_structure,
        k_ce=k_ce, m=srt, states=per_m, richardson=rich,
        F_ce_unit_total=fce.tolist(),
        definitions=dict(
            delta_rho='1e5 (1/k_ce - 1/k_FV) pcm',
            e='max|x - ref| / max|ref| per quantity (and per group)',
            F='sum_g int over the slice of nu_sigma_f,g phi0_g dx, at unit total',
            flux=COMPARISON_NORMALIZATION,
            richardson='(1/k)_inf = (4/k(m_f) - 1/k(m_c))/3, m_f = 2 m_c, order 2'))
    if surrogate.axial_current is not None:
        Jf = _fick_currents(surrogate)
        Jce = surrogate.axial_current[1:-1]
        bal = _balance(surrogate, k_ce)
        out['axial_current'] = dict(
            e_J=[_abs_max_error(Jf[:, g], Jce[:, g]) for g in range(G)],
            J_fick=Jf.tolist(), J_ce=Jce.tolist(),
            rule=('interior faces; J_Fick = -D_f (flux_r/dz_r - flux_{r-1}/dz_{r-1})/c, '
                  'D_f = 2 D D/(D + D) (flowing.leakage), CE slice fluxes; net +z'))
        out['balance'] = dict(
            max_abs_relative_per_group=[float(np.nanmax(np.abs(bal['relative'][:, g])))
                                        for g in range(G)],
            relative=bal['relative'].tolist(), residual=bal['residual'].tolist(),
            sum_residual=float(bal['residual'].sum()),
            ce_production_over_k_ce=bal['total_production']/k_ce,
            note=('the residual of the surrogate balance with the CE flux, CE axial '
                  'currents and k_ce, over the removal rate (sigma_a + out-scatter) '
                  'flux; it holds each slice\'s transverse leakage (the surrogate has '
                  'no transverse-leakage term, approximation (8)), so the sum over slices and '
                  'groups is about -L_rad, plus the conservation error of the map'),
            removal_rule=('removal = ((sigma_a + transverse_leakage) + out-scatter) flux: the '
                          'set\'s transverse_leakage counted in the removal, so the '
                          'residual holds what that term leaves of the transverse leakage'
                          if surrogate.transverse_leakage is not None else
                          'removal = (sigma_a + out-scatter) flux (no transverse_leakage '
                          'member)'))
    else:
        out['axial_current'] = None
        out['balance'] = None
    return out


# ---------------------------------------------------------------------------
# noise kernels K[omega, detector, mode]
# ---------------------------------------------------------------------------

KERNEL_FORMAT = 'msrnoise.surrogate_kernel'
KERNEL_FORMAT_VERSION = 1
KERNEL_NPZ_NAME = 'kernel.npz'
KERNEL_ROUTES = ('forward', 'adjoint')
MODE_KINDS = ('absorption', 'fission', 'source')
DETECTOR_KINDS = ('flux', 'fission_rate')
# Approximation (6): every written kernel is of the stagnant limit and says so.
STAGNANT_ITEM = APPROXIMATIONS[5]
# Approximation (7): true of a kernel only on two zero-flux faces.
ZERO_FLUX_ITEM = APPROXIMATIONS[6]
# The faces a kernel's operator takes, each face (left, right) one of these.
KERNEL_FACES = ('zero_flux', 'reflecting')
KERNEL_NORMALIZATION = (
    'K[omega, detector, mode]: the change of the detector reading per unit mode '
    'amplitude (absorption: delta sigma_a = 1 /cm in one group over the window; '
    'fission: delta nu_sigma_f / nu_sigma_f = 1 in every group over the window; '
    'source: unit total neutron source strength over the window) about the '
    'state x0 = (phi0, C0) as given (static_state: unit production of the '
    'critical system, sum_g int (nu_sigma_f,g / k_FV) phi0_g dx = 1); flux '
    'detector: window average of one group\'s flux; fission-rate detector: '
    'window integral of sum_g (nu_sigma_f,g / k_FV) phi_g; K_relative = K / R_d0, '
    'R_d0 the detector reading of phi0')
KERNEL_NOTE = (
    'diffusion surrogate noise kernel: a model result (OpenMC CE data condensed '
    'and homogenized into 1-D diffusion), not a continuous-energy kernel; static '
    'agreement with the CE run is not dynamic agreement')
_KERNEL_CRIT_RTOL = 1e-9    # ||A(0) x0|| / ||F x0||: a critical state of the operator
_KERNEL_LABEL_KEYS = ('generator', 'model_fidelity', 'surrogate_sha256', 'normalization',
                      'approximations')
_KERNEL_MEMBERS = (('omega_rad_s', '<f8'), ('K', '<c16'), ('R0', '<f8'),
                   (_METADATA_KEY, '<U'))


def _window_arg(window, what: str) -> tuple[float, float]:
    try:
        z0, z1 = window
        z0, z1 = float(z0), float(z1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{what}: window must be a pair (z0, z1) of numbers (cm), '
                         f'got {window!r}') from exc
    if not (math.isfinite(z0) and math.isfinite(z1) and z0 < z1):
        raise ValueError(f'{what}: window (z0, z1) must be finite with z0 < z1, got '
                         f'({z0!r}, {z1!r})')
    return z0, z1


def _group_arg(group, what: str) -> int:
    if isinstance(group, bool) or not isinstance(group, (int, np.integer)) or group < 0:
        raise ValueError(f'{what}: group must be a nonnegative integer, got {group!r}')
    return int(group)


@dataclasses.dataclass(frozen=True)
class KernelMode:
    """One noise mode of noise_kernel per unit amplitude over a z window
    (z0, z1) in the set's z coordinates (cm), edges on cell faces.
    kind 'absorption': delta sigma_a = 1 /cm in `group`, source
    b_group = -phi0_group on the window; 'fission': the relative fission
    perturbation delta nu_sigma_f,h / nu_sigma_f,h = 1 in every group h on
    the window (perturbations.fission_forcing with the critical
    nu_sigma_f / k_FV: prompt part chi_p,g sum_h (1 - beta_h) and the
    precursor births beta_ih); 'source': an external neutron source of
    unit total strength in `group`, density 1/|W| on the window (one cell:
    flowing.box_source). name: default from kind, group and window."""

    kind: str
    window: tuple
    group: int | None = None
    name: str | None = None

    def __post_init__(self):
        if self.kind not in MODE_KINDS:
            raise ValueError(f'mode kind must be one of {MODE_KINDS}, got {self.kind!r}')
        w = _window_arg(self.window, f'{self.kind} mode')
        object.__setattr__(self, 'window', w)
        if self.kind == 'fission':
            if self.group is not None:
                raise ValueError('a fission mode perturbs every group: group must be None')
            label = f'fission z[{w[0]:g}, {w[1]:g}]'
        else:
            object.__setattr__(self, 'group', _group_arg(self.group, f'{self.kind} mode'))
            label = f'{self.kind} g{self.group} z[{w[0]:g}, {w[1]:g}]'
        if self.name is None:
            object.__setattr__(self, 'name', label)
        elif not isinstance(self.name, str) or not self.name:
            raise ValueError('mode name must be a non-empty string')

    def describe(self) -> dict:
        unit = dict(absorption='delta sigma_a 1/cm', fission='delta nu_sigma_f / nu_sigma_f',
                    source='neutrons per unit total strength')[self.kind]
        return dict(name=self.name, kind=self.kind, group=self.group,
                    window_z_cm=list(self.window), unit=unit)


@dataclasses.dataclass(frozen=True)
class KernelDetector:
    """One detector of noise_kernel over a z window (z0, z1) (cm, edges on
    cell faces): kind 'flux', the window average of `group`'s flux,
    r = dx / |W| on the window's cells; 'fission_rate', the window integral
    of sum_g (nu_sigma_f,g / k_FV) phi_g (the critical production rate),
    r = (nu_sigma_f / k_FV) dx. name: default from kind, group and window."""

    kind: str
    window: tuple
    group: int | None = None
    name: str | None = None

    def __post_init__(self):
        if self.kind not in DETECTOR_KINDS:
            raise ValueError(f'detector kind must be one of {DETECTOR_KINDS}, got '
                             f'{self.kind!r}')
        w = _window_arg(self.window, f'{self.kind} detector')
        object.__setattr__(self, 'window', w)
        if self.kind == 'fission_rate':
            if self.group is not None:
                raise ValueError('a fission-rate detector sums every group: group must be None')
            label = f'fission_rate z[{w[0]:g}, {w[1]:g}]'
        else:
            object.__setattr__(self, 'group', _group_arg(self.group, 'flux detector'))
            label = f'flux g{self.group} z[{w[0]:g}, {w[1]:g}]'
        if self.name is None:
            object.__setattr__(self, 'name', label)
        elif not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a non-empty string')

    def describe(self) -> dict:
        unit = dict(flux='window-average flux per (unit) production',
                    fission_rate='window production rate per (unit) production')[self.kind]
        return dict(name=self.name, kind=self.kind, group=self.group,
                    window_z_cm=list(self.window), unit=unit)


def absorption_mode(group, window, name: str | None = None) -> KernelMode:
    """delta sigma_a = 1 /cm in group over window (KernelMode)."""
    return KernelMode('absorption', window, group, name)


def fission_mode(window, name: str | None = None) -> KernelMode:
    """delta nu_sigma_f / nu_sigma_f = 1 in every group over window."""
    return KernelMode('fission', window, None, name)


def source_mode(group, window, name: str | None = None) -> KernelMode:
    """Unit total neutron source strength in group over window."""
    return KernelMode('source', window, group, name)


def flux_detector(group, window, name: str | None = None) -> KernelDetector:
    """Window average of group's flux (KernelDetector)."""
    return KernelDetector('flux', window, group, name)


def fission_rate_detector(window, name: str | None = None) -> KernelDetector:
    """Window integral of the critical production sum_g (nu_sigma_f,g / k) phi_g."""
    return KernelDetector('fission_rate', window, None, name)


def slab_window(surrogate: SurrogateSet) -> tuple[float, float]:
    """(z_lo, z_hi) of a 'z' set: the whole slab as a window."""
    surrogate._require_z('slab_window()')
    return float(surrogate.z_edges_cm[0]), float(surrogate.z_edges_cm[-1])


def default_modes(surrogate: SurrogateSet, windows) -> list[KernelMode]:
    """The default modes over the given z windows: absorption in group 0
    (every window), absorption in group G - 1 (every window; omitted for
    G = 1, where it is group 0), then the relative fission mode (every
    window)."""
    surrogate._require_z('default_modes()')
    windows = [_window_arg(w, 'default_modes') for w in windows]
    if not windows:
        raise ValueError('default_modes: give at least one window')
    G = surrogate.groups
    groups = [0] if G == 1 else [0, G-1]
    return ([absorption_mode(g, w) for g in groups for w in windows]
            + [fission_mode(w) for w in windows])


def default_detectors(surrogate: SurrogateSet, windows) -> list[KernelDetector]:
    """The default detectors over the given z windows: the window average
    of the lowest group's (G - 1) flux, then the window fission rate."""
    surrogate._require_z('default_detectors()')
    windows = [_window_arg(w, 'default_detectors') for w in windows]
    if not windows:
        raise ValueError('default_detectors: give at least one window')
    G = surrogate.groups
    return ([flux_detector(G-1, w) for w in windows]
            + [fission_rate_detector(w) for w in windows])


def _window_cells(mesh: Mesh1D, z_lo: float, window: tuple[float, float],
                  what: str) -> np.ndarray:
    """Indices of the cells inside a z window; ValueError when the window
    leaves the slab, holds no cell, or an edge lies inside a cell (faces
    within 1e-9 L of an edge count as on it)."""
    L = float(mesh.length)
    tol = 1e-9*L
    x0, x1 = window[0]-z_lo, window[1]-z_lo
    if x0 < -tol or x1 > L+tol:
        raise ValueError(f'{what}: window z [{window[0]:g}, {window[1]:g}] leaves the slab '
                         f'z [{z_lo:g}, {z_lo+L:g}]')
    faces = np.concatenate([[0.0], np.cumsum(mesh.cell_widths)])
    left, right = faces[:-1], faces[1:]
    inside = (left >= x0-tol) & (right <= x1+tol)
    overlap = (right > x0+tol) & (left < x1-tol)
    if np.any(overlap & ~inside):
        raise ValueError(f'{what}: window z [{window[0]:g}, {window[1]:g}] has an edge inside '
                         'a cell: window edges must be cell faces')
    cells = np.flatnonzero(inside)
    if cells.size == 0:
        raise ValueError(f'{what}: window z [{window[0]:g}, {window[1]:g}] holds no cell')
    return cells


def _kernel_operator(surrogate: SurrogateSet, state: StaticState) -> dict:
    """The kernel operator's data: cell_arrays(m, u) of the set (m = cells
    per region, u the state's), nu_sigma_f / k_FV, the state's faces;
    ValueError for a state of another set, mesh, speed or inlet, a state
    that is not positive, or not critical for that operator."""
    if not isinstance(state, StaticState):
        raise ValueError('noise_kernel: state must be a StaticState (static_state or '
                         'lambda_mode)')
    prob = state.problem
    G, R, C = surrogate.groups, surrogate.n_regions, surrogate.families
    phi0 = np.asarray(state.phi0, dtype=float)
    C0 = np.asarray(state.C0, dtype=float)
    if phi0.ndim != 2 or phi0.shape[0] != G or phi0.shape[1] % R or phi0.shape[1] == 0:
        raise ValueError(f'noise_kernel: the state has phi0 of shape {phi0.shape}; this set '
                         f'has G = {G} groups and R = {R} regions (n = m R cells): a state '
                         'of another set or mesh')
    n = phi0.shape[1]
    m = n//R
    u = float(prob['u'])
    if not math.isfinite(u) or u <= 0:
        raise ValueError(f'noise_kernel: the state\'s u = {u!r} must be finite and positive')
    ca = surrogate.cell_arrays(m, u)
    mesh = ca['mesh']
    if not (np.array_equal(np.asarray(state.mesh.cell_centers), mesh.cell_centers)
            and np.array_equal(np.asarray(state.mesh.cell_widths), mesh.cell_widths)):
        raise ValueError('noise_kernel: the state\'s mesh is not cell_arrays(m, u) of this set '
                         f'(m = {m}): a state of another set or mesh')
    for key in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt', 'scatter'):
        a = np.asarray(prob[key])
        if a.shape != ca[key].shape or not np.array_equal(a, ca[key]):
            raise ValueError(f'noise_kernel: the state\'s {key} differs from this set\'s '
                             f'cell_arrays(m = {m}, u = {u:g}): a state of another set, mesh '
                             'or speed')
    prec = surrogate.precursors()
    sp_ = prob['precursors']
    try:
        same = prob['groups'] == G and len(sp_) == C and all(
            np.array_equal(np.asarray(a['beta'], dtype=float), np.asarray(b['beta']))
            and np.array_equal(np.asarray(a['chi'], dtype=float), np.asarray(b['chi']))
            and float(a['lambda']) == b['lambda'] for a, b in zip(sp_, prec))
    except (KeyError, TypeError, ValueError):
        same = False
    if not same:
        raise ValueError('noise_kernel: the state\'s precursors differ from this set\'s: a '
                         'state of another set')
    left, right = prob['left'], prob['right']
    if left not in _LAMBDA_FACES or right not in _LAMBDA_FACES:
        raise ValueError(f'noise_kernel: faces must be among {_LAMBDA_FACES}, got '
                         f'({left!r}, {right!r})')
    loop = prob['loop_time_s']
    if loop is None:
        rf = 1.0
    else:
        if not _has_prefix(surrogate.approximations, FLOWING_FUEL_PREFIX):
            raise ValueError('noise_kernel: the diffusion surrogate is stagnant (approximation '
                             '(6), an open inlet): a state with a loop is refused for a set whose '
                             f'approximations hold no {FLOWING_FUEL_PREFIX} item (flowing fuel '
                             'with a loop, MSRE)')
        _, loop, rf = _loop_args(u, loop, prob['return_fraction'], 'noise_kernel (the state\'s loop)')
    k = float(state.k)
    if not math.isfinite(k) or k <= 0:
        raise ValueError(f'noise_kernel: the state\'s k = {k!r} is not finite and positive')
    if C0.shape != (C, n) or not np.all(np.isfinite(phi0)) or not np.all(np.isfinite(C0)):
        raise ValueError('noise_kernel: the state\'s phi0 and C0 must be finite with shapes '
                         f'(G, n) = ({G}, {n}) and (C, n) = ({C}, {n})')
    if not np.all(phi0 > 0):
        raise ValueError('noise_kernel: the state\'s phi0 is not positive in every group and '
                         'cell: not the fundamental mode')
    ns = ca['nu_sigma_f']/k
    chi_p = flowing._chi_prompt_cells(ca['chi_prompt'], G, n)
    betas, _ = flowing._precursor_arrays(prec, G)
    x0 = np.concatenate([phi0.ravel(), C0.ravel()])
    A0 = flowing.coupled_block_arrays(mesh, ca['D'], ca['v'], ca['sigma_a'], ns, u, prec,
                                      0.0, loop, rf, ca['scatter'], left, right,
                                      groups=G, chi_prompt=ca['chi_prompt'])
    fis = -(_fission_block(n, G, ca['nu_sigma_f'], chi_p, betas)@x0)/k
    den = float(np.abs(fis).max())
    res = float(np.abs(A0@x0).max())/den if den > 0 else math.inf
    if not res <= _KERNEL_CRIT_RTOL:
        raise ValueError(f'noise_kernel: the state is not critical for its operator: '
                         f'||A(0) x0|| / ||F x0|| = {res:.3e} > {_KERNEL_CRIT_RTOL:g} (the '
                         'steady block with nu_sigma_f / k_FV must annihilate x0)')
    return dict(ca=ca, mesh=mesh, ns=ns, chi_p=chi_p, betas=betas, prec=prec, phi0=phi0,
                k=k, u=u, m=m, n=n, G=G, C=C, left=left, right=right,
                loop_time_s=loop, return_fraction=rf, critical_residual=res)


def _mode_rhs(op: dict, mode: KernelMode, z_lo: float) -> np.ndarray:
    """The full-block right-hand side (N,) of a mode per unit amplitude."""
    n, G, C = op['n'], op['G'], op['C']
    what = f'mode {mode.name!r}'
    cells = _window_cells(op['mesh'], z_lo, mode.window, what)
    b = np.zeros(n*(G+C), dtype=complex)
    if mode.kind != 'fission' and not mode.group < G:
        raise ValueError(f'{what}: group {mode.group} out of range (G = {G})')
    if mode.kind == 'absorption':
        g = mode.group
        b[g*n+cells] = -op['phi0'][g, cells]
    elif mode.kind == 'source':
        width = float(np.sum(np.asarray(op['mesh'].cell_widths)[cells]))
        b[mode.group*n+cells] = 1.0/width
    else:
        if not np.any(op['ns'][:, cells] > 0):
            raise ValueError(f'{what}: nu_sigma_f is zero in every group and cell of the '
                             'window: no relative fission perturbation there')
        shape = np.zeros(n)
        shape[cells] = 1.0
        b_n, b_c = perturbations.fission_forcing(op['ns']*op['phi0'], shape, 1.0, op['prec'],
                                                 group=None, chi_prompt=op['chi_p'])
        b[:n*G] = b_n.ravel()
        b[n*G:] = b_c.ravel()
    return b


def _detector_row(op: dict, det: KernelDetector, z_lo: float) -> np.ndarray:
    """The detector row r (N,), real, on the neutron rows of the full block."""
    n, G, C = op['n'], op['G'], op['C']
    what = f'detector {det.name!r}'
    cells = _window_cells(op['mesh'], z_lo, det.window, what)
    dx = np.asarray(op['mesh'].cell_widths, dtype=float)
    r = np.zeros(n*(G+C))
    if det.kind == 'flux':
        if not det.group < G:
            raise ValueError(f'{what}: group {det.group} out of range (G = {G})')
        width = float(np.sum(dx[cells]))
        r[det.group*n+cells] = dx[cells]/width
    else:
        if not np.any(op['ns'][:, cells] > 0):
            raise ValueError(f'{what}: nu_sigma_f is zero in every group and cell of the '
                             'window: no fission rate there')
        for h in range(G):
            r[h*n+cells] = op['ns'][h, cells]*dx[cells]
    return r


def _check_names(items, cls, what: str) -> tuple:
    items = tuple(items)
    if not items or not all(isinstance(x, cls) for x in items):
        raise ValueError(f'{what} must be a non-empty sequence of {cls.__name__}')
    names = [x.name for x in items]
    if len(set(names)) != len(names):
        raise ValueError(f'{what} names must be unique')
    return items


def _omegas_arg(omegas) -> np.ndarray:
    try:
        w = np.array(omegas, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'omegas must be real numbers: {exc}') from exc
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError('omegas must be a non-empty 1-D array of finite omega > 0 (rad/s): '
                         'the critical kernel has a 1/omega pole at DC')
    return w


def _backward_error(a, x: np.ndarray, b: np.ndarray) -> float:
    """Componentwise (Oettli-Prager) backward error of a x = b, a diagnostic:
    max_i |a x - b|_i / max(den_i, eps**2 max den), den = |a| |x| + |b|. The
    floor leaves out rows whose terms lie below eps**2 of the largest (the
    precursor tail downstream of the fuel at u = 1e-8 cm/s underflows to
    subnormal numbers, whose residuals carry no information). NaN stays NaN."""
    den = abs(a)@abs(x)+abs(b)
    res = abs(a@x-b)
    top = float(den.max()) if den.size else 0.0
    if top == 0:
        return 0.0
    return float(np.max(res/np.maximum(den, np.finfo(float).eps**2*top)))


def _check_kernel_labels(labels, what: str) -> None:
    """D13 labels of a kernel: generator, model_fidelity, surrogate sha256,
    normalization, approximations (non-empty strings), the operator."""
    if not isinstance(labels, Mapping):
        raise ValueError(f'{what}: no labels (D13)')
    missing = [k for k in _KERNEL_LABEL_KEYS + ('operator',) if k not in labels]
    if missing:
        raise ValueError(f'{what}: labels without {missing} (D13)')
    if labels['model_fidelity'] != MODEL_FIDELITY:
        raise ValueError(f'{what}: labels model_fidelity {labels["model_fidelity"]!r} is not '
                         f'{MODEL_FIDELITY!r} (D13)')
    for k in ('generator', 'normalization'):
        if not isinstance(labels[k], str) or not labels[k]:
            raise ValueError(f'{what}: labels {k} must be a non-empty string (D13)')
    sha = labels['surrogate_sha256']
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise ValueError(f'{what}: labels surrogate_sha256 {sha!r} is not a sha256 (D13)')
    ap = labels['approximations']
    if isinstance(ap, str) or not isinstance(ap, Sequence) or not ap \
            or not all(isinstance(a, str) and a for a in ap):
        raise ValueError(f'{what}: labels approximations must be a non-empty list of '
                         'non-empty strings (D13)')
    if not isinstance(labels['operator'], Mapping):
        raise ValueError(f'{what}: labels operator must be a mapping')


@dataclasses.dataclass(frozen=True, eq=False)
class SurrogateKernel:
    """K[omega, detector, mode] of a diffusion surrogate (noise_kernel,
    read_kernel). omega_rad_s (F,) finite > 0; K (F, D, M) complex, finite;
    R0 (D,) the detectors' static readings r_d^T phi0, > 0; modes and
    detectors: their describe() data (one per axis entry); route 'forward'
    or 'adjoint'; labels: D13 (generator, model_fidelity, surrogate_sha256,
    normalization, approximations) plus operator, note and an optional
    model_error; record: JSON data. Arrays read-only."""

    omega_rad_s: np.ndarray
    K: np.ndarray
    R0: np.ndarray
    modes: Sequence
    detectors: Sequence
    route: str
    labels: Mapping
    record: Mapping

    def __post_init__(self):
        put = functools.partial(object.__setattr__, self)
        w = _omegas_arg(self.omega_rad_s)
        if np.iscomplexobj(self.R0):
            raise ValueError('R0 must be real')
        K = np.array(self.K, dtype=complex, copy=True)
        R0 = np.array(self.R0, dtype=float, copy=True)
        modes = _freeze(list(self.modes), 'modes')
        dets = _freeze(list(self.detectors), 'detectors')
        for what, items in (('modes', modes), ('detectors', dets)):
            if not items or not all(isinstance(x, Mapping) and isinstance(x.get('name'), str)
                                    and x['name'] for x in items):
                raise ValueError(f'{what} must be a non-empty list of descriptions with a '
                                 'non-empty name')
            if len({x['name'] for x in items}) != len(items):
                raise ValueError(f'{what} names must be unique')
        F, D, M = w.size, len(dets), len(modes)
        if K.shape != (F, D, M):
            raise ValueError(f'K must have shape (F, D, M) = ({F}, {D}, {M}), got {K.shape}')
        if R0.shape != (D,):
            raise ValueError(f'R0 must have shape (D,) = ({D},), got {R0.shape}')
        if not np.all(np.isfinite(K)) or not np.all(np.isfinite(R0)) or np.any(R0 <= 0):
            raise ValueError('K must be finite and R0 finite and positive')
        if self.route not in KERNEL_ROUTES:
            raise ValueError(f'route must be one of {KERNEL_ROUTES}, got {self.route!r}')
        labels = _freeze(self.labels, 'labels')
        _check_kernel_labels(labels, 'SurrogateKernel')
        record = _freeze(self.record, 'record')
        for arr in (w, K, R0):
            arr.setflags(write=False)
        put('omega_rad_s', w)
        put('K', K)
        put('R0', R0)
        put('modes', modes)
        put('detectors', dets)
        put('labels', labels)
        put('record', record)

    @property
    def f_hz(self) -> np.ndarray:
        return self.omega_rad_s/(2.0*math.pi)

    @property
    def K_relative(self) -> np.ndarray:
        """K / R_d0 (each detector over its static reading)."""
        return self.K/self.R0[None, :, None]

    @property
    def mode_names(self) -> list[str]:
        return [m['name'] for m in self.modes]

    @property
    def detector_names(self) -> list[str]:
        return [d['name'] for d in self.detectors]

    def metadata(self) -> dict:
        return dict(format=KERNEL_FORMAT, format_version=KERNEL_FORMAT_VERSION,
                    model_fidelity=MODEL_FIDELITY, route=self.route,
                    orientation='K[omega, detector, mode]',
                    shape=dict(omegas=int(self.K.shape[0]), detectors=int(self.K.shape[1]),
                               modes=int(self.K.shape[2])),
                    modes=_thaw(self.modes), detectors=_thaw(self.detectors),
                    labels=_thaw(self.labels), record=_thaw(self.record))

    def _members(self) -> dict:
        return {'omega_rad_s': self.omega_rad_s, 'K': self.K, 'R0': self.R0,
                _METADATA_KEY: np.array(json.dumps(self.metadata(), sort_keys=True,
                                                   separators=(',', ':'), allow_nan=False))}

    def _npz_bytes(self) -> tuple[bytes, dict]:
        buf = io.BytesIO()
        table = {}
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
            for key, arr in self._members().items():
                data = _npy_bytes(arr)
                info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                zf.writestr(info, data)
                table[key] = dict(sha256=_sha256_bytes(data), shape=list(arr.shape),
                                  dtype=arr.dtype.str)
        return buf.getvalue(), table

    @functools.cached_property
    def sha256(self) -> str:
        """sha256 of kernel.npz (the deterministic bytes write_kernel writes;
        for a kernel read_kernel read, of the verified file)."""
        return _sha256_bytes(self._npz_bytes()[0])


def noise_kernel(surrogate: SurrogateSet, state: StaticState, modes, detectors, omegas,
                 route: str = 'forward', *, model_error=None) -> SurrogateKernel:
    """K[omega, detector, mode] of a 'z' diffusion-surrogate set,
    per unit mode amplitude.

    Operator: flowing.coupled_block_arrays from surrogate.cell_arrays(m, u)
    (m = the state's cells per region, u the state's salt speed) with
    every nu_sigma_f divided by the state's k_FV, the state's faces
    and the state's inlet (open, or the state's
    loop, loop_time_s and return_fraction, for a set whose approximations hold
    a (6m) item: flowing_state); the set's precursors(). state: a StaticState of
    this set (static_state(surrogate, m, u=...), or lambda_mode on
    cell_arrays(m, u) with any faces among 'zero_flux' and 'reflecting');
    ValueError when its mesh or per-cell arrays differ from cell_arrays(m,
    u) bit for bit, its inlet has a loop and the set holds no (6m) item
    (or the loop's loop_time_s is not finite and > 0 or its
    return_fraction outside (0, 1]), phi0 is not positive, or x0 =
    (phi0, C0) is not critical (||A(0) x0||_inf > 1e-9 ||F x0||_inf, F x0
    the fission part). phi0 and C0 are used as given. A state scaled by
    c > 0 gives c R0 for every detector; for the absorption and fission
    modes (right-hand sides linear in phi0) it gives c K and the same
    K_relative, while a source mode's K does not depend on phi0 (the same
    K, K_relative scaled by 1/c).

    modes: KernelMode (absorption_mode, fission_mode, source_mode);
    detectors: KernelDetector (flux_detector, fission_rate_detector); names
    unique, windows on cell faces (default_modes / default_detectors give
    the default set). omegas: finite, > 0 (rad/s). route 'forward': one splu of
    A(omega) per omega and one solve per mode, K[d, j] = r_d^T x_j;
    'adjoint': the same splu and one transposed solve per detector,
    y_d = A^{-T} r_d (splu(A).solve(r, trans='T'); trans='H' would give
    conj(y)), K[d, j] = y_d^T b_j. model_error: optional JSON mapping (the
    set's stated static model error, e.g. Delta rho and its decomposition),
    carried in the labels as given; name its source files by
    repo-relative paths (a kernel is shared beyond the host that made it).
    Returns a SurrogateKernel (labels: D13 with KERNEL_NORMALIZATION, the
    operator, KERNEL_NOTE). The labels' approximations are the set's in
    its order, less each item false of the operator: approximation (6)
    (STAGNANT_ITEM) when its u is not STAGNANT_U (not the stagnant limit;
    write_kernel refuses such a kernel) or it has a loop; every (6s) item
    likewise; every (6m) item for an open inlet (_fuel_labels); and
    approximation (7) (ZERO_FLUX_ITEM) unless both faces are 'zero_flux'
    (a reflecting face, one or both). The operator records u, the inlet
    and the faces, with a loop also loop_time_s and return_fraction."""
    if not isinstance(surrogate, SurrogateSet):
        raise ValueError('noise_kernel: surrogate must be a SurrogateSet')
    surrogate._require_z('noise_kernel()')
    if route not in KERNEL_ROUTES:
        raise ValueError(f'noise_kernel: route must be one of {KERNEL_ROUTES}, got {route!r}')
    w = _omegas_arg(omegas)
    modes = _check_names(modes, KernelMode, 'noise_kernel: modes')
    detectors = _check_names(detectors, KernelDetector, 'noise_kernel: detectors')
    if model_error is not None:
        if not isinstance(model_error, Mapping) or not model_error:
            raise ValueError('noise_kernel: model_error must be a non-empty mapping')
        model_error = _thaw(_freeze(model_error, 'model_error'))
    op = _kernel_operator(surrogate, state)
    n, G, C, ca = op['n'], op['G'], op['C'], op['ca']
    N, nG = n*(G+C), n*G
    z_lo = float(surrogate.z_edges_cm[0])
    B = np.stack([_mode_rhs(op, md, z_lo) for md in modes], axis=1)            # (N, M)
    Rm = np.stack([_detector_row(op, d, z_lo) for d in detectors], axis=0)    # (D, N)
    R0 = Rm[:, :nG]@op['phi0'].ravel()
    K = np.empty((w.size, len(detectors), len(modes)), dtype=complex)
    be = np.empty((w.size, len(modes) if route == 'forward' else len(detectors)))
    for f, omega in enumerate(w):
        A = flowing.coupled_block_arrays(op['mesh'], ca['D'], ca['v'], ca['sigma_a'], op['ns'],
                                         op['u'], op['prec'], float(omega), op['loop_time_s'],
                                         op['return_fraction'], ca['scatter'], op['left'],
                                         op['right'], groups=G,
                                         chi_prompt=ca['chi_prompt']).tocsc()
        try:
            lu = splu(A)
        except RuntimeError as exc:
            raise ValueError(f'noise_kernel: the block at omega = {omega:g} rad/s is '
                             'singular') from exc
        if route == 'forward':
            X = np.empty((N, len(modes)), dtype=complex)
            for j in range(len(modes)):
                X[:, j] = lu.solve(B[:, j])
                be[f, j] = _backward_error(A, X[:, j], B[:, j])
            K[f] = Rm@X
        else:
            Y = np.empty((N, len(detectors)), dtype=complex)
            AT = A.T.tocsr()
            for d in range(len(detectors)):
                r = Rm[d].astype(complex)
                Y[:, d] = lu.solve(r, trans='T')
                be[f, d] = _backward_error(AT, Y[:, d], r)
            K[f] = Y.T@B
        if not np.all(np.isfinite(K[f])):
            raise ValueError(f'noise_kernel: non-finite kernel at omega = {omega:g} rad/s')
    labels = surrogate.labels(normalization=KERNEL_NORMALIZATION)
    loop = op['loop_time_s'] is not None
    # Approximations (6) (TRIGA's, or the MSRE fuel items (6s) and (6m)) and
    # (7) state the operator; each is kept only when true of it.
    try:
        labels['approximations'] = _fuel_labels(labels['approximations'], loop, op['u'],
                                                op['return_fraction'] if loop else None)
    except ValueError as exc:
        raise ValueError(f'noise_kernel: {exc}') from None
    if (op['left'], op['right']) != ('zero_flux', 'zero_flux'):
        labels['approximations'] = [a for a in labels['approximations'] if a != ZERO_FLUX_ITEM]
    if loop:
        labels['operator'] = dict(
            u_cm_s=op['u'], inlet='loop', loop_time_s=op['loop_time_s'],
            return_fraction=op['return_fraction'], faces=[op['left'], op['right']], m=op['m'],
            n_cells=n, k_fv=op['k'], group_structure=surrogate.group_structure,
            rule=('flowing.coupled_block_arrays on cell_arrays(m, u) with nu_sigma_f / k_FV, '
                  'the state\'s faces and its loop (loop_time_s, return_fraction: '
                  'C_in,i = r exp(-(lambda_i + i omega) loop_time_s) C_out,i)'))
    else:
        labels['operator'] = dict(
            u_cm_s=op['u'], inlet='open', faces=[op['left'], op['right']], m=op['m'],
            n_cells=n, k_fv=op['k'], group_structure=surrogate.group_structure,
            rule=('flowing.coupled_block_arrays on cell_arrays(m, u) with nu_sigma_f / k_FV, '
                  'the state\'s faces, open inlet (loop_time_s None)'))
    labels['note'] = KERNEL_NOTE
    if model_error is not None:
        labels['model_error'] = model_error
    srec = state.record
    record = dict(
        kind='msrnoise.surrogate noise kernel',
        msrnoise_version=_MSRNOISE_VERSION, route=route,
        method=('one splu of the full FV block A(omega) per omega; forward: one solve per '
                'mode, K = r_d^T x; adjoint: one transposed solve per detector, '
                "y_d = A^{-T} r_d (trans='T'), K = y_d^T b"),
        surrogate_sha256=surrogate.sha256, group_structure=surrogate.group_structure,
        groups=G, families=C, n_cells=n, m=op['m'], unknowns=N,
        u_cm_s=op['u'], faces=[op['left'], op['right']], inlet='loop' if loop else 'open',
        **(dict(loop_time_s=op['loop_time_s'], return_fraction=op['return_fraction'])
           if loop else {}),
        k_fv=op['k'],
        state=dict(kind=srec.get('kind'), m=srec.get('m'),
                   surrogate_sha256=srec.get('surrogate_sha256'),
                   residual_forward=srec.get('residual_forward'),
                   second_to_first_ratio=srec.get('second_to_first_ratio')),
        critical_residual=op['critical_residual'], critical_rtol=_KERNEL_CRIT_RTOL,
        R0=R0.tolist(),
        backward_error_axes=['omega', 'mode' if route == 'forward' else 'detector'],
        backward_error_max_per_omega=[float(x) for x in be.max(axis=1)],
        static_note=STATIC_NOTE, note=KERNEL_NOTE)
    return SurrogateKernel(omega_rad_s=w, K=K, R0=R0, modes=[md.describe() for md in modes],
                           detectors=[d.describe() for d in detectors], route=route,
                           labels=labels, record=record)


def _require_kernel_labels(kernel: SurrogateKernel, what: str) -> None:
    """The labels of a written kernel are those noise_kernel gives for its
    operator, and that operator is of the stagnant limit or a
    flowing operator with a loop (write_kernel and read_kernel; ValueError
    otherwise). A kernel whose labels operator has inlet 'loop' and whose
    labels hold a (6m) item is checked by _require_flowing_kernel_labels.
    Every other kernel, in this order: the labels operator
    has u = STAGNANT_U and an open inlet (the message names the u found);
    its faces are a pair (left, right) from KERNEL_FACES; the record states
    the same u_cm_s, faces and inlet; approximation (6) (STAGNANT_ITEM, or
    an MSRE (6s) item) is present; no (6m) item is present; approximation
    (7) (ZERO_FLUX_ITEM) is present exactly when both faces are
    'zero_flux'. The other items and their order are the set's and are
    not checked here."""
    lab = kernel.labels
    op = lab['operator']
    u, inlet, faces = op.get('u_cm_s'), op.get('inlet'), op.get('faces')
    if inlet == 'loop' and _has_prefix(lab['approximations'], FLOWING_FUEL_PREFIX):
        _require_flowing_kernel_labels(kernel, what)
        return
    if u != STAGNANT_U or inlet != 'open':
        raise ValueError(f'{what}: only a kernel of the stagnant limit (u = {STAGNANT_U:g} '
                         f'cm/s, open inlet, approximation (6)) is written; this one has u = '
                         f'{u!r}, inlet {inlet!r}')
    if not isinstance(faces, tuple) or len(faces) != 2 \
            or not all(isinstance(f, str) and f in KERNEL_FACES for f in faces):
        raise ValueError(f'{what}: the labels operator faces {_thaw(faces)!r} are not a pair '
                         f'(left, right) from {list(KERNEL_FACES)}')
    rec = kernel.record
    if not isinstance(rec, Mapping) or any(k not in rec for k in ('u_cm_s', 'faces', 'inlet')) \
            or rec['u_cm_s'] != u or rec['faces'] != faces or rec['inlet'] != inlet:
        got = ({k: _thaw(rec.get(k)) for k in ('u_cm_s', 'faces', 'inlet')}
               if isinstance(rec, Mapping) else type(rec).__name__)
        raise ValueError(f'{what}: the record operator {got!r} is not the labels operator '
                         f'(u_cm_s {u!r}, faces {list(faces)}, inlet {inlet!r})')
    ap = lab['approximations']
    if STAGNANT_ITEM not in ap and not _has_prefix(ap, STATIC_FUEL_PREFIX):
        raise ValueError(f'{what}: the labels do not hold approximation (6), '
                         f'{STAGNANT_ITEM!r} (D13)')
    if _has_prefix(ap, FLOWING_FUEL_PREFIX):
        raise ValueError(f'{what}: the labels hold a {FLOWING_FUEL_PREFIX} item (flowing fuel '
                         'with a loop) on an open-inlet operator (D13: (6m) only with a loop)')
    _require_item7(ap, faces, what)


def _require_item7(ap, faces, what: str) -> None:
    zero_flux = faces == ('zero_flux', 'zero_flux')
    if (ZERO_FLUX_ITEM in ap) != zero_flux:
        if zero_flux:
            raise ValueError(f'{what}: the labels do not hold approximation (7), '
                             f'{ZERO_FLUX_ITEM!r}, on two zero-flux faces (D13)')
        raise ValueError(f'{what}: the labels hold approximation (7), {ZERO_FLUX_ITEM!r}, '
                         f'on the faces {list(faces)} (D13: only on two zero-flux faces)')


def _require_flowing_kernel_labels(kernel: SurrogateKernel, what: str) -> None:
    """The labels of a flowing kernel with a loop;
    (_require_kernel_labels sends a kernel here when its labels operator has
    inlet 'loop' and its labels hold a (6m) item), in this order: the labels
    operator has u finite and > 0, loop_time_s finite and > 0 and 0 <
    return_fraction <= 1 (real numbers); its faces are a pair from
    KERNEL_FACES; the record states the same u_cm_s, faces, inlet, loop_time_s
    and return_fraction; every (6m) item holds RETURN_FRACTION_ANCHOR exactly
    once, followed by t + ' and no emission', t = _return_fraction_text(r) of
    the labels operator's return_fraction r; the labels hold no (6s) item and not TRIGA's item
    (6) (STAGNANT_ITEM); approximation (7) is present exactly when both faces
    are 'zero_flux'."""
    lab = kernel.labels
    op = lab['operator']
    u, faces = op.get('u_cm_s'), op.get('faces')
    tau, r = op.get('loop_time_s'), op.get('return_fraction')
    try:
        _loop_args(u, tau, r, f'{what}: the labels operator')
    except ValueError as exc:
        raise ValueError(f'{exc} (a flowing kernel with a loop)') from None
    if not isinstance(faces, tuple) or len(faces) != 2 \
            or not all(isinstance(f, str) and f in KERNEL_FACES for f in faces):
        raise ValueError(f'{what}: the labels operator faces {_thaw(faces)!r} are not a pair '
                         f'(left, right) from {list(KERNEL_FACES)}')
    keys = ('u_cm_s', 'faces', 'inlet', 'loop_time_s', 'return_fraction')
    rec = kernel.record
    want = dict(u_cm_s=u, faces=faces, inlet='loop', loop_time_s=tau, return_fraction=r)
    if not isinstance(rec, Mapping) or any(k not in rec for k in keys) \
            or any(type(rec[k]) is not type(want[k]) or rec[k] != want[k] for k in keys):
        got = ({k: _thaw(rec.get(k)) for k in keys}
               if isinstance(rec, Mapping) else type(rec).__name__)
        raise ValueError(f'{what}: the record operator {got!r} is not the labels operator '
                         f'(u_cm_s {u!r}, faces {list(faces)}, inlet \'loop\', loop_time_s '
                         f'{tau!r}, return_fraction {r!r})')
    ap = lab['approximations']
    t = _return_fraction_text(r)
    for a in ap:
        if isinstance(a, str) and a.startswith(FLOWING_FUEL_PREFIX) \
                and not _states_return_fraction(a, t):
            raise ValueError(f'{what}: the {FLOWING_FUEL_PREFIX} item {a!r} does not state the '
                             f'labels operator\'s return_fraction {r!r}: it must hold '
                             f'{RETURN_FRACTION_ANCHOR!r} exactly once, followed by '
                             f"'{t}{_RETURN_FRACTION_TAIL}' (D13)")
    if STAGNANT_ITEM in ap or _has_prefix(ap, STATIC_FUEL_PREFIX):
        raise ValueError(f'{what}: the labels of a flowing kernel with a loop hold a stagnant '
                         f'fuel item ({STATIC_FUEL_PREFIX} or TRIGA\'s (6), '
                         f'{STAGNANT_ITEM!r}) (D13)')
    _require_item7(ap, faces, what)


def write_kernel(kernel: SurrogateKernel, directory) -> dict:
    """Write kernel.npz, then manifest.json (last), into directory (created
    if absent; ArtifactExistsError if it holds any file). Only a kernel of
    the stagnant limit (u = 1e-8 cm/s, open inlet) whose labels are those
    noise_kernel gives for its faces and u is written (ValueError
    otherwise; _require_kernel_labels: faces from KERNEL_FACES, the
    record's u, faces and inlet those of the labels, approximation (6)
    present, (7) exactly on two zero-flux faces), or
    a flowing kernel with a loop whose labels and operator agree
    (_require_flowing_kernel_labels). The manifest holds the
    npz sha256, every member's sha256, shape and dtype, the metadata and
    the labels (D13). Returns the manifest."""
    if not isinstance(kernel, SurrogateKernel):
        raise ValueError('write_kernel: kernel must be a SurrogateKernel (noise_kernel)')
    _require_kernel_labels(kernel, 'write_kernel')
    d = Path(directory)
    if d.exists():
        if not d.is_dir():
            raise ArtifactExistsError(f'{d} exists and is not a directory')
        if any(d.iterdir()):
            raise ArtifactExistsError(f'{d} is not empty; kernel artifacts are append-only, '
                                      'choose a fresh directory')
    d.mkdir(parents=True, exist_ok=True)
    raw, table = kernel._npz_bytes()
    sha = _sha256_bytes(raw)
    manifest = dict(format=KERNEL_FORMAT, format_version=KERNEL_FORMAT_VERSION,
                    model_fidelity=MODEL_FIDELITY, npz=KERNEL_NPZ_NAME, kernel_sha256=sha,
                    arrays=table, metadata=kernel.metadata(), labels=_thaw(kernel.labels))
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n'
    _write_bytes_atomic(d/KERNEL_NPZ_NAME, raw)
    _write_bytes_atomic(d/MANIFEST_NAME, text.encode())
    return manifest


def _kernel_member(key: str, want: str, entry, data: bytes, where: str) -> np.ndarray:
    """A kernel npz member, its .npy header checked before any array is
    made: version 1.0 or 2.0, shape and dtype equal to the manifest entry,
    dtype `want` ('<U' a 0-d string), data length shape x itemsize."""
    if not isinstance(entry, dict):
        raise ValueError(f'{where}: arrays entry {key} is not a mapping')
    bio = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(bio)
        read_header = _NPY_HEADERS.get(version)
        if read_header is None:
            raise ValueError(f'.npy format version {version} (1.0 or 2.0 expected)')
        shape, _, dtype = read_header(bio)
    except _NPY_HEADER_ERRORS as exc:
        raise ValueError(f'{where}: member {key} is not a .npy array: {exc}') from exc
    if any(type(s) is not int or s < 0 or s > _NPY_MAX_DIM for s in shape):
        raise ValueError(f'{where}: member {key} has an invalid shape {shape}')
    want_shape = entry.get('shape')
    if not isinstance(want_shape, list) or any(type(s) is not int for s in want_shape) \
            or want_shape != list(shape) or entry.get('dtype') != dtype.str:
        raise ValueError(f'{where}: member {key} shape/dtype {list(shape)} {dtype.str} differ '
                         'from its arrays entry')
    if want == '<U':
        bad = shape != () or not dtype.str.startswith('<U')
    else:
        bad = dtype.str != want
    if bad:
        raise ValueError(f'{where}: member {key} dtype {dtype.str} shape {shape} is not the '
                         f'written {want} (read_kernel converts nothing)')
    payload = data[bio.tell():]
    if len(payload) != math.prod(shape)*dtype.itemsize:
        raise ValueError(f'{where}: member {key} data length differs from its header')
    if want == '<U' and np.frombuffer(payload, '<u4').max(initial=0) > 0x10FFFF:
        raise ValueError(f'{where}: the metadata member holds a code point above U+10FFFF')
    try:
        return np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError(f'{where}: member {key} is not a .npy array: {exc}') from exc


def read_kernel(directory) -> SurrogateKernel:
    """Read and verify a kernel artifact written by write_kernel: the
    manifest (completion marker; format, version, model_fidelity), the npz
    name and sha256, the member set, every member's sha256, header, shape
    and dtype, the npz metadata against the manifest's (as JSON text), the
    labels (present, equal to the metadata's, D13 complete), the kernel
    itself (K finite, R0 > 0, omega > 0, shapes), then the labels against
    its operator as write_kernel checks them (the stagnant operator, faces,
    the record's u, faces and inlet, approximations (6) and (7); or the
    flowing operator with a loop). Every
    refusal is a ValueError (a zip, .npy or JSON error chained as its
    cause)."""
    d = Path(directory)
    man_path = d/MANIFEST_NAME
    if not man_path.is_file():
        raise ValueError(f'{d} has no {MANIFEST_NAME}: not a complete kernel artifact')
    try:
        man = json.loads(man_path.read_text())
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f'{man_path}: unreadable manifest: {exc}') from exc
    if not isinstance(man, dict) or man.get('format') != KERNEL_FORMAT \
            or type(man.get('format_version')) is not int \
            or man['format_version'] != KERNEL_FORMAT_VERSION:
        raise ValueError(f'{man_path}: not a {KERNEL_FORMAT} manifest of format_version '
                         f'{KERNEL_FORMAT_VERSION}')
    if man.get('model_fidelity') != MODEL_FIDELITY:
        raise ValueError(f'{man_path}: model_fidelity {man.get("model_fidelity")!r} is not '
                         f'{MODEL_FIDELITY!r}')
    if 'labels' not in man or not isinstance(man['labels'], dict):
        raise ValueError(f'{man_path}: no labels block (D13): a kernel without labels is '
                         'refused')
    if man.get('npz') != KERNEL_NPZ_NAME:
        raise ValueError(f'{man_path}: npz {man.get("npz")!r} is not {KERNEL_NPZ_NAME!r}')
    npz_path = d/KERNEL_NPZ_NAME
    try:
        raw = npz_path.read_bytes()
    except OSError as exc:
        raise ValueError(f'{npz_path}: missing or unreadable: {exc}') from exc
    file_sha = _sha256_bytes(raw)
    if file_sha != man.get('kernel_sha256'):
        raise ValueError(f'{npz_path}: sha256 {file_sha} differs from the manifest '
                         f'{man.get("kernel_sha256")}')
    listed = man.get('arrays')
    if not isinstance(listed, dict):
        raise ValueError(f'{man_path}: no arrays table')
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
        names = zf.namelist()
    except _ZIP_ERRORS as exc:
        raise ValueError(f'{npz_path}: not an npz: {exc}') from exc
    want = dict(_KERNEL_MEMBERS)
    if len(set(names)) != len(names) or set(names) != {k+'.npy' for k in want} \
            or set(listed) != set(want):
        raise ValueError(f'{npz_path}: members {sorted(names)} / arrays {sorted(listed)} are '
                         f'not {sorted(want)}')
    members = {}
    for key, dt in _KERNEL_MEMBERS:
        try:
            data = zf.read(key+'.npy')
        except _ZIP_ERRORS as exc:
            raise ValueError(f'{npz_path}: member {key} unreadable: {exc}') from exc
        entry = listed[key]
        if not isinstance(entry, dict) or _sha256_bytes(data) != entry.get('sha256'):
            raise ValueError(f'{npz_path}: member {key} sha256 differs from the manifest')
        members[key] = _kernel_member(key, dt, entry, data, str(npz_path))
    try:
        meta = json.loads(str(members.pop(_METADATA_KEY)[()]))
        same = _canonical_json(meta) == _canonical_json(man.get('metadata'))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'{npz_path}: the metadata member is not comparable JSON: {exc}') \
            from exc
    if not same:
        raise ValueError(f'{man_path}: metadata differs from the npz metadata')
    if not isinstance(meta, dict) or meta.get('format') != KERNEL_FORMAT \
            or type(meta.get('format_version')) is not int \
            or meta['format_version'] != KERNEL_FORMAT_VERSION \
            or meta.get('model_fidelity') != MODEL_FIDELITY:
        raise ValueError(f'{npz_path}: metadata is not {KERNEL_FORMAT} format_version '
                         f'{KERNEL_FORMAT_VERSION} with model_fidelity {MODEL_FIDELITY!r}')
    if 'labels' not in meta or _canonical_json(meta['labels']) != _canonical_json(man['labels']):
        raise ValueError(f'{man_path}: the manifest labels differ from the npz metadata labels')
    for k in ('modes', 'detectors', 'route', 'record'):
        if k not in meta:
            raise ValueError(f'{npz_path}: metadata without {k}')
    try:
        kern = SurrogateKernel(omega_rad_s=members['omega_rad_s'], K=members['K'],
                               R0=members['R0'], modes=meta['modes'],
                               detectors=meta['detectors'], route=meta['route'],
                               labels=meta['labels'], record=meta['record'])
    except TypeError as exc:
        raise ValueError(f'{npz_path}: malformed kernel: {exc}') from exc
    _require_kernel_labels(kern, f'read_kernel {d}')
    kern.__dict__['sha256'] = file_sha
    return kern
