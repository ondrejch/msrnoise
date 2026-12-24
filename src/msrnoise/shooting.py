"""Semi-analytical coupled noise reference via segmented multiple shooting.

Independent implementation of the REVIEW.md section 5.3 spec (2-G 1-D slab
semi-analytical benchmark; relevance anchored by Jonsson & Pazsit, Ann. Nucl.
Energy 38 (2011) 1238, and Pazsit/Jonsson/Pal, Ann. Nucl. Energy 50 (2012)
206; the published benchmark parameters are not yet transcribed, so this
module is the independent-method rung, not a reproduction of their figures).

Model (exp(+i omega t), prompt-only fission in the noise operator; the
delayed part is carried by the precursor coupling; static full fission
enters only through the criticality machinery in flowing.py):

    dphi_g/dx = -J_g/D_g,                J_g = -D_g dphi_g/dx  (signed current)
    dJ_g/dx   = b_g - sum_h K_gh phi_h + sum_i lambda_i chi_ig C_i
    dC_i/dx   = (sum_g beta_ig nu_sigma_f_g phi_g - (lambda_i+s) C_i)/u
    s = i*omega, beta_h = sum_i beta_ih,
    K_gg = s/v_g + sigma_a,g + out-scatter_g - chi_p,g (1 - beta_g) nu_sigma_f_g,
    K_gh = -scatter[g,h] - chi_p,g (1 - beta_h) nu_sigma_f_h  (h != g),
    scatter[g,h] = rate from h into g (columns are source groups;
    out-scatter_g = column sum minus diagonal), chi_p the medium's prompt
    fission spectrum chi_prompt (flowing._group_arrays: required for
    G >= 2, exactly [1.0] for one group): prompt fission neutrons from
    fission in any group h are born in group g with probability chi_p,g.

State per segment: (phi_1, J_1, ..., phi_G, J_G, C_1..C_C). Blocks of mesh
cells (one block per shooting segment, blocks never split a cell) are
propagated exactly with scipy.linalg.expm; the segment-interface states are
the unknowns of ONE sparse linear system carrying
  - the transition equations y_{j+1} = expm(A dx) y_j + f_j per segment,
  - reflecting currents J_g(0) = J_g(L) = 0, or zero flux phi_g = 0 on a
    'zero_flux' face (left / right, per face; TASK-20261003-01),
  - the loop condition C_i(0) = H_i C_i(L), H_i = r exp(-(lambda_i+s) tau).
Segmented unknowns keep the growing-mode conditioning of one long transfer
matrix out of the solve (REVIEW.md: scaled multiple shooting). Cell averages
use the augmented-state integral of the exact within-segment solution.

Per-cell sources require one segment per cell (n_segments=None with a per-cell
source_n); region-uniform sources work for any n_segments. With regions, every
segment must lie inside one region: the default segment count does not look at
the regions, so a segment may cross a region boundary that the mesh cells
respect. That raises ValueError; pass n_segments (mesh.n_cells always works
when every cell lies inside one region). Faces:
reflecting and zero_flux, like flowing's expm machinery; vacuum/Robin
boundaries are NOT implemented here (finite-volume side only).
"""
from __future__ import annotations
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .mesh import Mesh1D
from .flowing import (_expm_bc, _group_arrays, _precursor_arrays, _region_tables,
                      _source_layout)
from .operators import check_precursors
from .transport import loop_transfer


def _shoot_matrix(p: dict, precursors: list[dict], omega: float,
                  betas: np.ndarray, chis: np.ndarray) -> np.ndarray:
    """Constant-coefficient system matrix for (phi_g, J_g, C_i), REVIEW 5.3
    conventions (J = -D phi', so a[J_g, phi_h] = -K_gh: the prompt fission
    born in g from h enters as +chi_p,g (1 - beta_h) nu_sigma_f_h)."""
    G = p['G']
    C = len(precursors)
    n = 2*G+C
    if p['u'] <= 0:
        raise ValueError('shooting reference requires positive velocity')
    s = 1j*omega
    a = np.zeros((n, n), dtype=complex)
    chi_p = p['chi_prompt']
    for g in range(G):
        outsc = float(p['scatter'][:, g].sum()-p['scatter'][g, g])
        birth = float(betas[:, g].sum())
        k_gg = s/p['v'][g]+p['sigma_a'][g]+outsc \
            -chi_p[g]*((1.-birth)*p['nu_sigma_f'][g])
        a[2*g, 2*g+1] = -1.0/p['D'][g]
        a[2*g+1, 2*g] = -k_gg
        for h in range(G):
            if h != g:
                prompt_h = (1.-float(betas[:, h].sum()))*p['nu_sigma_f'][h]
                a[2*g+1, 2*h] = p['scatter'][g, h]+chi_p[g]*prompt_h
        for i in range(C):
            a[2*g+1, 2*G+i] = precursors[i]['lambda']*chis[i, g]
            a[2*G+i, 2*g] = betas[i, g]*p['nu_sigma_f'][g]/p['u']
            a[2*G+i, 2*G+i] = -(precursors[i]['lambda']+s)/p['u']
    return a


def _augmented(m: np.ndarray, q: np.ndarray, n: int, G: int) -> np.ndarray:
    """[[A, e], [0, 0]] with the constant per-group source q in the J_g rows
    (state indices 2g+1) of the affine column."""
    M = np.zeros((n+1, n+1), dtype=complex)
    M[:n, :n] = m
    for g in range(G):
        M[2*g+1, n] = q[g]
    return M


def _source_q(G: int, n_cells: int, n_regions: int,
              source_n) -> tuple[list | None, np.ndarray | None]:
    """Normalize source_n to (per-region list, per-cell (G, n) array) by
    flowing._source_layout, the rule the FV solves and the expm reference
    share: a scalar or one-element array, one value per group (1-D, length
    G), one per cell (1-D, length n_cells, 1-group only) or a (G, n)
    array; anything else raises ValueError (a 1-D length G == n_cells >= 2
    reads both ways; a 1-D length-n source with G >= 2, which this
    reference used to apply to every group, and a flat or transposed
    array: pass (G, n))."""
    q_group, q_cell = _source_layout(source_n, G, n_cells)
    return (None if q_group is None else [q_group]*n_regions), q_cell


def _segment_bounds(mesh: Mesh1D, n_segments: int) -> list[tuple[int, int]]:
    """Cell-index ranges per segment (segments never split a cell)."""
    if not 1 <= n_segments <= mesh.n_cells:
        raise ValueError('1 <= n_segments <= n_cells required')
    base = mesh.n_cells//n_segments
    rem = mesh.n_cells % n_segments
    bounds, start = [], 0
    for j in range(n_segments):
        k = base+(1 if j < rem else 0)
        bounds.append((start, start+k))
        start += k
    return bounds


def _cells_inside_regions(mesh: Mesh1D, reg) -> bool:
    """True if every mesh cell lies inside one region (the segment rule of
    harmonic_source_cell_averages with one segment per cell)."""
    x_l = mesh.cell_centers-mesh.cell_widths/2
    x_r = mesh.cell_centers+mesh.cell_widths/2
    return all(any(a >= x0-1e-9 and b <= x1+1e-9 for x0, x1, _ in reg)
               for a, b in zip(x_l, x_r))


def harmonic_source_cell_averages(medium: dict, precursors: list[dict],
                                  length: float, mesh: Mesh1D, omega: float,
                                  loop_time_s, return_fraction: float,
                                  source_n, regions=None,
                                  n_segments: int | None = None,
                                  left: str = 'reflecting',
                                  right: str = 'reflecting'
                                  ) -> list[np.ndarray]:
    """Cell averages of the harmonic response phi_g to a prescribed neutron
    source (constant per group per region, or per cell as (G, n_cells)), via
    segmented multiple shooting. Independent of flowing's single composite
    transition: REVIEW.md 5.3 conventions, J = -D phi'. left / right:
    'reflecting' (J_g = 0, default) or 'zero_flux' (phi_g = 0) faces.
    ValueError for a non-finite omega and for precursors that
    operators.check_precursors refuses (as the FV and expm paths do)."""
    if not np.isfinite(omega):
        raise ValueError('omega must be finite')
    check_precursors(precursors)
    bc = _expm_bc(left, right)
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, length, G, medium)
    n = 2*G+C
    q_list, q_cell = _source_q(G, mesh.n_cells, len(reg), source_n)
    if q_cell is not None and n_segments not in (None, mesh.n_cells):
        raise ValueError('per-cell sources require n_segments = n_cells')
    if n_segments is None:
        n_segments = mesh.n_cells if q_cell is not None else \
            min(mesh.n_cells, max(4, int(np.ceil(length/12.5))))
    bounds = _segment_bounds(mesh, n_segments)
    ns = n_segments+1

    # per-segment (matrix, source, width); a segment must lie in one region
    seg = []
    for i0, i1 in bounds:
        x_a = mesh.cell_centers[i0]-mesh.cell_widths[i0]/2
        x_b = mesh.cell_centers[i1-1]+mesh.cell_widths[i1-1]/2
        m_seg = q_seg = None
        for k in range(i0, i1):
            xL = mesh.cell_centers[k]-mesh.cell_widths[k]/2
            for idx, (x0, x1, pp) in enumerate(reg):
                if xL >= x0-1e-9 and x_a >= x0-1e-9 and x_b <= x1+1e-9:
                    mm = _shoot_matrix(pp, precursors, omega, betas, chis)
                    qk = q_cell[:, k] if q_cell is not None else \
                        (None if q_list is None else q_list[idx])
                    break
            else:
                if _cells_inside_regions(mesh, reg):
                    raise ValueError(
                        'a shooting segment crosses a region boundary with '
                        f'n_segments = {n_segments}; pass n_segments so that every '
                        'segment lies inside one region (n_segments = '
                        f'mesh.n_cells = {mesh.n_cells} always works)')
                raise ValueError('mesh cells must align with region boundaries')
            if m_seg is None:
                m_seg, q_seg = mm, (None if qk is None
                                    else np.broadcast_to(qk, (G,)).copy())
            elif not np.allclose(m_seg, mm):
                raise ValueError('a shooting segment must lie inside one region')
        seg.append((m_seg, q_seg if q_seg is not None else np.zeros(G, dtype=complex),
                    x_b-x_a))

    big = sp.lil_matrix((n*ns, n*ns), dtype=complex)
    b = np.zeros(n*ns, dtype=complex)
    for j in range(ns-1):
        m_seg, q_seg, dx = seg[j]
        Ta = la.expm(_augmented(m_seg, q_seg, n, G)*dx)
        blk = sp.lil_matrix((n, n*ns), dtype=complex)
        blk[:, (j+1)*n:(j+2)*n] = sp.identity(n, format='lil')
        blk[:, j*n:(j+1)*n] = -sp.csc_matrix(Ta[:n, :n])
        big[(j+1)*n:(j+2)*n, :] = blk
        b[(j+1)*n:(j+2)*n] = Ta[:n, n]
    for g in range(G):  # J_g(0) = 0 (reflecting) or phi_g(0) = 0 (zero_flux)
        big[g, 2*g+(1 if bc[0] == 'reflecting' else 0)] = 1.
    for g in range(G):  # J_g(L) = 0 or phi_g(L) = 0
        big[G+g, 2*g+(1 if bc[1] == 'reflecting' else 0)+(ns-1)*n] = 1.
    for i, pr in enumerate(precursors):  # C_i(0) - H_i C_i(L) = 0
        h = 0. if loop_time_s is None else loop_transfer(
            omega, pr['lambda'], loop_time_s, return_fraction)
        big[2*G+i, 2*G+i] = 1.
        big[2*G+i, 2*G+i+(ns-1)*n] = -h
    y = spsolve(sp.csc_matrix(big), b)

    # within-segment exact march for cell averages of phi_g. The average
    # integral must ride the SOURCED trajectory: carry the constant
    # companion (index n) that drives the source column of the augmented
    # matrix, and integrate phi_g through the extra row n+1.
    comps = [2*g for g in range(G)]
    out = [[] for _ in comps]
    for j, (i0, i1) in enumerate(bounds):
        m_seg, q_seg, _ = seg[j]
        Aug = _augmented(m_seg, q_seg, n, G)
        z = y[j*n:(j+1)*n]
        for k in range(i0, i1):
            dx = mesh.cell_widths[k]
            Ta_k = la.expm(Aug*dx)
            for kk, gi in enumerate(comps):
                F = np.zeros((n+2, n+2), dtype=complex)
                F[:n+1, :n+1] = Aug
                F[n+1, gi] = 1.
                zi = np.zeros(n+2, dtype=complex)
                zi[:n] = z
                zi[n] = 1.
                out[kk].append((la.expm(F*dx)@zi)[n+1]/dx)
            z = Ta_k[:n, :n]@z+Ta_k[:n, n]
    return [np.asarray(v) for v in out]
