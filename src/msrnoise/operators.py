from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from .mesh import Mesh1D, laplacian_reflecting


def check_stagnant_medium(medium: dict) -> None:
    check_medium(medium)
    if not np.isfinite(medium['u']) or medium['u'] != 0:
        raise ValueError('coupled reactor solver supports u=0 only; use flowing.py for the coupled flowing-fuel reference')


def check_medium(medium: dict) -> None:
    for key in ('D', 'v', 'sigma_a', 'nu_sigma_f'):
        if not np.isfinite(medium[key]) or medium[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if not np.isfinite(medium['u']) or medium['u'] < 0:
        raise ValueError('medium u must be finite and nonnegative')


def check_precursors(precursors: list[dict]) -> None:
    """Finite nonnegative beta, positive lambda, and a per-group delayed
    fraction below one: each family's beta (a scalar applies to every group,
    or one value per group) is broadcast to (C, G) and sum_i beta_ig < 1 is
    required for EVERY group g. Summing over groups as well would reject
    valid per-group data (one family with beta = [0.4, 0.4])."""
    rows = []
    for p in precursors:
        beta = np.atleast_1d(np.asarray(p['beta'], dtype=float)).ravel()
        if (not np.all(np.isfinite(beta)) or np.any(beta < 0)
                or not np.isfinite(p['lambda']) or p['lambda'] <= 0):
            raise ValueError('finite nonnegative beta and positive lambda required')
        rows.append(beta)
    if not rows:
        return
    G = max(b.size for b in rows)
    if any(b.size not in (1, G) for b in rows):
        raise ValueError('precursor beta must be a scalar or one value per group '
                         '(the same group count for every family)')
    betas = np.array([np.broadcast_to(b, (G,)) for b in rows])  # (C, G)
    if not np.all(betas.sum(axis=0) < 1):
        raise ValueError('sum of precursor beta over families must be less '
                         'than one in every group')


def _one_group_betas(precursors: list[dict]) -> list[float]:
    """Each family's beta on the 1-group path, as a float: a scalar or a
    one-element array is taken as float(np.ravel(beta)[0]); a family with
    more than one beta (per group, which check_precursors accepts for the
    multigroup paths) raises ValueError."""
    out = []
    for p in precursors:
        b = np.ravel(p['beta'])
        if b.size != 1:
            raise ValueError('one beta per family on the 1-group path (a family '
                             f'has {b.size} values)')
        out.append(float(b[0]))
    return out


def static_operator(mesh: Mesh1D, medium: dict) -> sp.csc_matrix:
    check_stagnant_medium(medium)
    return (laplacian_reflecting(mesh, medium['D'])
            + (medium['nu_sigma_f']-medium['sigma_a'])*sp.eye(mesh.n_cells, format='csc'))


def noise_block(mesh: Mesh1D, medium: dict, precursors: list[dict], omega: float) -> sp.csc_matrix:
    """Full neutron/precursor block, exp(+i omega t) convention."""
    check_stagnant_medium(medium)
    check_precursors(precursors)
    if not np.isfinite(omega):
        raise ValueError('omega must be finite')
    betas = _one_group_betas(precursors)
    n = mesh.n_cells
    beta_total = sum(betas)
    deficit = medium['sigma_a']-(1-beta_total)*medium['nu_sigma_f']
    eye = sp.eye(n, format='csc')
    a11 = (1j*omega/medium['v']+deficit)*eye-laplacian_reflecting(mesh, medium['D'])
    blocks = [[a11]+[-p['lambda']*eye for p in precursors]]
    for i, p in enumerate(precursors):
        row = [-betas[i]*medium['nu_sigma_f']*eye]
        row += [(p['lambda']+1j*omega)*eye if i == j else None
                for j in range(len(precursors))]
        blocks.append(row)
    return sp.bmat(blocks, format='csc')


def noise_operator_reduced(mesh: Mesh1D, medium: dict, precursors: list[dict], omega: float) -> sp.csc_matrix:
    """Stagnant-precursor Schur complement without delayed-source cancellation."""
    check_stagnant_medium(medium)
    check_precursors(precursors)
    if not np.isfinite(omega):
        raise ValueError('omega must be finite')
    betas = _one_group_betas(precursors)
    s = 1j*omega
    effective_time = 1/medium['v']+medium['nu_sigma_f']*sum(
        b/(p['lambda']+s) for b, p in zip(betas, precursors))
    diagonal = medium['sigma_a']-medium['nu_sigma_f']+s*effective_time
    return -laplacian_reflecting(mesh, medium['D'])+diagonal*sp.eye(mesh.n_cells, format='csc')
