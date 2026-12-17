"""T2 (msrnoise side): noise kernels from a multigroup basis state.

MPACT (or any static solver) provides the BASIS STATE — group fluxes and
cross sections on the common FV mesh; msrnoise provides the frequency
response (BLUEPRINT T2). This module:

* `BasisState` — multigroup static basis: per-group D, v, sigma_a,
  nu_sigma_f, phi0 cell arrays (D, v, phi0 positive; sigma_a, nu_sigma_f
  nonnegative, so reflector cells with nu_sigma_f = 0 are allowed, with
  fission somewhere), the prompt fission spectrum chi_prompt ((G,) or
  (G, n); required for G >= 2, optional and exactly 1.0 for one group;
  flowing._chi_prompt_cells), u, scatter, precursors. Serialization:
  HDF5 (`from_hdf5`/`to_hdf5`, h5py via the [io] extra) and .npz
  (`from_npz`/`to_npz`), format_version 2 (version 1, without
  chi_prompt, is read for one group only, as chi_prompt = [1.0]; a
  version-1 file with G >= 2 is refused: its kernels assumed in-group
  prompt fission). The HDF5 layout is:
      /format_version (int attribute)
      /u (scalar attribute), /groups (int)
      /mesh/cell_centers_cm, /mesh/cell_widths_cm
      /medium/D, /medium/v, /medium/sigma_a, /medium/nu_sigma_f  (G, n)
      /medium/chi_prompt  (G, n)
      /medium/scatter  (G, G)
      /phi0  (G, n)
      /precursors/beta (C, G), /precursors/chi (C, G),
      /precursors/lambda (C,)
  and the .npz keys are format_version, groups, u, cell_centers_cm,
  cell_widths_cm, D, v, sigma_a, nu_sigma_f, chi_prompt, scatter, phi0,
  precursor_beta, precursor_chi, precursor_lambda.
* `noise_kernel` — K(omega, j, r): harmonic fast-group flux response at
  cell r to a UNIT absorption perturbation (1/cm) acting in cell j only,
  source b = -phi0*delta_j in the perturbed group. The basis is assumed
  CRITICAL for the given loop parameters (MPACT eigenstates are); the
  response is source-driven and near-singular at omega -> 0 (same
  critical-pole caveat as the case workflow: keep omega above the
  off-criticality band edge).
"""
from __future__ import annotations
import numpy as np
from scipy.sparse.linalg import splu
from . import flowing
from .operators import check_precursors
from .mesh import Mesh1D
from .transport import loop_transfer  # noqa: F401  (re-exported convention)


FORMAT_VERSION = 2


def _check_format_version(version: int, G: int) -> None:
    """Accept format_version 2, and 1 for one group only (chi_prompt is
    then [1.0]); a version-1 basis with G >= 2 carries no prompt fission
    spectrum (its producer assumed in-group prompt fission) and is refused."""
    if version == FORMAT_VERSION:
        return
    if version == 1:
        if G == 1:
            return
        raise ValueError(
            f'BasisState format_version 1 with G = {G} groups is refused: '
            'version 1 has no chi_prompt (its producer assumed in-group '
            'prompt fission); regenerate the basis with its prompt fission '
            f'spectrum chi_prompt as format_version {FORMAT_VERSION}')
    raise ValueError(f'unsupported BasisState format_version {version} '
                     f'(supported: {FORMAT_VERSION}, and 1 for one group)')


class BasisState:
    """Multigroup static basis on a 1-D FV mesh. chi_prompt: the prompt
    fission spectrum, (G,) or (G, n) (each cell's column a spectrum);
    required for G >= 2, optional (exactly 1.0) for one group; stored as
    (G, n)."""

    def __init__(self, mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, u: float,
                 scatter, phi0, precursors: list[dict], chi_prompt=None):
        self.mesh = mesh
        n = mesh.n_cells
        self.D = np.asarray(D, dtype=float)
        self.v = np.asarray(v, dtype=float)
        self.sigma_a = np.asarray(sigma_a, dtype=float)
        self.nu_sigma_f = np.asarray(nu_sigma_f, dtype=float)
        self.u = float(u)
        self.scatter = np.asarray(scatter, dtype=float)
        self.phi0 = np.asarray(phi0, dtype=float)
        self.precursors = precursors
        G = self.D.shape[0] if self.D.ndim == 2 else 1
        # D and v positive; sigma_a and nu_sigma_f nonnegative (a reflector
        # cell has nu_sigma_f = 0, a pure scatterer sigma_a = 0).
        for name, arr, positive in (('D', self.D, True), ('v', self.v, True),
                                    ('sigma_a', self.sigma_a, False),
                                    ('nu_sigma_f', self.nu_sigma_f, False)):
            arr = np.atleast_2d(arr)
            if arr.shape != (G, n) or not np.all(np.isfinite(arr)) \
                    or np.any(arr <= 0 if positive else arr < 0):
                raise ValueError(f'{name} must be '
                                 + ('positive' if positive else 'nonnegative')
                                 + ' and finite with shape (G, n)')
        if not np.any(self.nu_sigma_f > 0):
            raise ValueError('nu_sigma_f is zero in every cell and group: a '
                             'basis state is a critical eigenstate and needs '
                             'fission somewhere')
        if self.scatter.shape != (G, G) or np.any(self.scatter < 0) \
                or not np.all(np.isfinite(self.scatter)):
            raise ValueError('scatter must be a nonnegative (G, G) matrix')
        if self.phi0.shape != (G, n) or np.any(self.phi0 <= 0) \
                or not np.all(np.isfinite(self.phi0)):
            raise ValueError('phi0 must be positive with shape (G, n)')
        if not np.isfinite(self.u) or self.u <= 0:
            raise ValueError('basis state requires positive velocity')
        check_precursors(precursors)
        for p in precursors:
            beta = np.atleast_1d(np.asarray(p['beta'], dtype=float))
            chi = np.atleast_1d(np.asarray(p.get('chi', 1.0), dtype=float))
            if beta.shape not in ((1,), (G,)) or chi.shape != (G,):
                raise ValueError('precursor beta/chi must match the group count')
            if abs(chi.sum()-1.) > 1e-12:
                raise ValueError('precursor chi must sum to 1')
        self.chi_prompt = flowing._chi_prompt_cells(chi_prompt, G, n)
        self.G = G

    # -- serialization ----------------------------------------------------
    _ARRAYS = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'phi0')

    def to_npz(self, path: str) -> None:
        C = len(self.precursors)
        G = self.G
        beta = np.zeros((C, G))
        chi = np.zeros((C, G))
        lam = np.zeros(C)
        for i, p in enumerate(self.precursors):
            beta[i] = np.atleast_1d(p['beta'])
            chi[i] = np.atleast_1d(p.get('chi', 1.0))
            lam[i] = p['lambda']
        np.savez(path, format_version=np.array(FORMAT_VERSION), groups=np.array(G),
                 u=np.array(self.u),
                 cell_centers_cm=self.mesh.cell_centers,
                 cell_widths_cm=self.mesh.cell_widths,
                 **{name: np.atleast_2d(getattr(self, name)) for name in self._ARRAYS},
                 chi_prompt=self.chi_prompt,
                 precursor_beta=beta, precursor_chi=chi, precursor_lambda=lam)

    @classmethod
    def from_npz(cls, path: str) -> 'BasisState':
        with np.load(path, allow_pickle=False) as d:
            if 'format_version' not in d:
                raise ValueError('BasisState .npz without format_version')
            G = int(np.atleast_2d(d['D']).shape[0])
            if 'groups' in d:
                stored_groups = int(d['groups'])
                if stored_groups != G:
                    raise ValueError(
                        f"BasisState .npz stored 'groups' {stored_groups} "
                        f"does not match the {G} groups of 'D'")
            version = int(d['format_version'])
            _check_format_version(version, G)
            if version == FORMAT_VERSION and 'chi_prompt' not in d:
                raise ValueError(f'BasisState format_version {version} .npz '
                                 'without chi_prompt')
            chi_prompt = d['chi_prompt'] if version == FORMAT_VERSION else None
            mesh = Mesh1D(d['cell_centers_cm'], d['cell_widths_cm'],
                          length=float(np.sum(d['cell_widths_cm'])))
            precursors = []
            for i in range(d['precursor_beta'].shape[0]):
                beta = d['precursor_beta'][i]
                precursors.append(dict(
                    beta=beta if beta.size > 1 else float(beta[0]),
                    chi=d['precursor_chi'][i],
                    **{'lambda': float(d['precursor_lambda'][i])}))
            return cls(mesh, d['D'], d['v'], d['sigma_a'], d['nu_sigma_f'],
                       u=float(d['u']), scatter=d['scatter'], phi0=d['phi0'],
                       precursors=precursors, chi_prompt=chi_prompt)

    def to_hdf5(self, path: str) -> None:
        import h5py
        C = len(self.precursors)
        G = self.G
        beta = np.zeros((C, G))
        chi = np.zeros((C, G))
        lam = np.zeros(C)
        for i, p in enumerate(self.precursors):
            beta[i] = np.atleast_1d(p['beta'])
            chi[i] = np.atleast_1d(p.get('chi', 1.0))
            lam[i] = p['lambda']
        with h5py.File(path, 'w') as f:
            f.attrs['format_version'] = FORMAT_VERSION
            f.attrs['u'] = self.u
            f['groups'] = G
            f['mesh/cell_centers_cm'] = self.mesh.cell_centers
            f['mesh/cell_widths_cm'] = self.mesh.cell_widths
            for name in self._ARRAYS:
                f[f'medium/{name}' if name != 'phi0' else 'phi0'] = \
                    np.atleast_2d(getattr(self, name))
            f['medium/chi_prompt'] = self.chi_prompt
            f['precursors/beta'] = beta
            f['precursors/chi'] = chi
            f['precursors/lambda'] = lam

    @classmethod
    def from_hdf5(cls, path: str) -> 'BasisState':
        import h5py
        with h5py.File(path, 'r') as f:
            if 'format_version' not in f.attrs:
                raise ValueError('BasisState HDF5 without format_version')
            G = int(np.atleast_2d(f['medium/D'][()]).shape[0])
            if 'groups' in f:
                stored_groups = int(f['groups'][()])
                if stored_groups != G:
                    raise ValueError(
                        f"BasisState HDF5 stored 'groups' {stored_groups} "
                        f"does not match the {G} groups of 'D'")
            version = int(f.attrs['format_version'])
            _check_format_version(version, G)
            if version == FORMAT_VERSION and 'medium/chi_prompt' not in f:
                raise ValueError(f'BasisState format_version {version} HDF5 '
                                 'without medium/chi_prompt')
            chi_prompt = f['medium/chi_prompt'][()] \
                if version == FORMAT_VERSION else None
            mesh = Mesh1D(f['mesh/cell_centers_cm'][()],
                          f['mesh/cell_widths_cm'][()],
                          length=float(np.sum(f['mesh/cell_widths_cm'][()])))
            precursors = []
            for i in range(f['precursors/beta'].shape[0]):
                beta = f['precursors/beta'][i]
                precursors.append(dict(
                    beta=beta if beta.size > 1 else float(beta[0]),
                    chi=f['precursors/chi'][i],
                    **{'lambda': float(f['precursors/lambda'][i])}))
            arrays = {name: f[f'medium/{name}'][()] if name != 'phi0'
                      else f['phi0'][()] for name in cls._ARRAYS}
            return cls(mesh, arrays['D'], arrays['v'], arrays['sigma_a'],
                       arrays['nu_sigma_f'], u=float(f.attrs['u']),
                       scatter=arrays['scatter'], phi0=arrays['phi0'],
                       precursors=precursors, chi_prompt=chi_prompt)


def noise_kernel(basis: BasisState, omegas, loop_time_s=None,
                 return_fraction: float = 1.0, pert_group: int = 0,
                 response_group: int = 0) -> dict:
    """K(omega, j, r): fast-group (or response_group) flux response at cell
    r per unit absorption perturbation (1/cm) in cell j, from the FV sweep
    (flowing.coupled_block_arrays with the basis's chi_prompt, the prompt
    fission spectrum). The basis must be critical for the given loop
    parameters."""
    n = basis.mesh.n_cells
    omega = np.asarray(omegas, dtype=float)
    if omega.ndim != 1 or not np.all(np.isfinite(omega)) or np.any(omega <= 0):
        raise ValueError('positive finite omega array required')
    G = basis.G
    if not 0 <= pert_group < G or not 0 <= response_group < G:
        raise ValueError('group index out of range')
    # K[omega, j, r]: response at cell r to a unit perturbation in cell j.
    # One LU factorization per omega is reused for all n source-cell RHS.
    kernel = np.empty((omega.size, n, n), dtype=complex)
    C = len(basis.precursors)
    for wi, w in enumerate(omega):
        A = flowing.coupled_block_arrays(
            basis.mesh, basis.D, basis.v, basis.sigma_a,
            basis.nu_sigma_f, basis.u, basis.precursors,
            float(w), loop_time_s, return_fraction, scatter=basis.scatter,
            groups=basis.G, chi_prompt=basis.chi_prompt)
        lu = splu(A.tocsc())
        for j in range(n):
            b = np.zeros(n*(G+C), dtype=complex)
            b[pert_group*n+j] = -basis.phi0[pert_group, j]
            x = lu.solve(b)
            kernel[wi, j, :] = x[response_group*n:(response_group+1)*n]
    return dict(omega=omega, kernel=kernel, pert_group=pert_group,
                response_group=response_group)
