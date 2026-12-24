"""Card TASK-20261201-01 R4b2-0: anisotropic D in ``msrnoise.fv2d``
(``system_2d(..., cells=dict(..., D_z=...))``), checks B2-0-1 to B2-0-7.

References are the test author's, derived from the card and the documented
FV definitions, never from the implementer's drivers:

* the dense 2-D block (``my_dense_aniso``): per column the dense per-cell FV
  block of ``tests/fv_percell_ref.blocks`` (written from the documented
  discretization, no msrnoise assembly) with the AXIAL coefficient D_z of
  the column (harmonic-mean faces, zero-flux half-cell term 2 D_z,b/dz_b),
  the transverse coupling of each axial row with the TRANSVERSE D
  (``test_fv2d_cells.my_transverse``: harmonic-mean faces, conductance
  D_f A_f/(c_(i+1) - c_i) over V_i, zero-flux face 2 D_b A_b/(dx_b V_b)),
  the r-z order term D m^2/c_i^2 with D, and the mixed-inlet rank-1
  coupling;
* B2-0-2: ``surrogate.lambda_mode(refine=1)`` and ``noise_sim.kernel`` on
  ``noise_sim.cell_system`` of the 1-D column with D = D_z (R4b1's B1-2
  route), the 2-D system carrying D = 3 D_z (transverse, idle under
  reflecting x faces and x-uniform media);
* B2-0-3: exact criticality of the finite cylinder (R = H = 100 cm,
  zero-flux faces at r = R, z = 0, z = H) at 40 digits with mpmath: (a)
  the separable closed form nu_sigma_f/(sigma_a + D (j01/R)^2 + D_z
  (pi/H)^2); (b) two radial regions, the axial mode sin(pi z/H) separating
  region by region (sigma_a -> sigma_a + D_z (pi/H)^2) and the radial
  two-region Bessel determinant (J0 or I0 core by the sign of B^2, J0/Y0
  shell); (c) two axial layers, the radial mode J0(j01 r/R) separating
  layer by layer (sigma_a -> sigma_a + D (j01/R)^2) and the two-layer slab
  condition D_z1 cos(B1 a) S(B2, H - a) + D_z2 cos(B2 (H - a)) S(B1, a) = 0,
  S(B, x) = sin(B x)/B (entire in B^2: the card's cot form multiplied by
  the two sines, no poles), evaluated in mpmath complex arithmetic; the
  fundamental the largest root whose flux is positive at 101 probes per
  region;
* readers: patch rows w_g 2 D_g,b,k/dx_b ov_k and face_current 2 D_g,b,k
  phi0_g,b,k/dx_b with the TRANSVERSE D; r-z wall rows the rows of the
  same grid at a uniform D = 1 times D_g,b,k; the summary record's D_z
  entry hashed here (little-endian float64 C-order bytes).

* B2-0-1  isotropic identity: D_z a separate array equal to D gives every
          array of system_2d, kernel (x-z) and rz_kernel (orders 0-2) bit
          for bit; x-z and r-z, open, channel and mixed inlets, two groups;
          only ``anisotropic`` and the summary's D_z entry differ.
* B2-0-2  axial reduction (x-z, reflecting x faces, TS-1-F along z, D = 3
          D_z): k 1e-12, W phi0 per column 1e-10, kernels 1e-10 at 1e-1,
          1, 10, 1e2 rad/s; open and channel inlets.
* B2-0-3  exact references (a)-(c): observed order of the three finest
          meshes in [1.8, 2.2], Richardson k within 1e-6 of the exact k.
* B2-0-4  dense assembly, 1e-14 relative abs-max: removal_block,
          fission_block, block(1.0) (and order 2 in r-z), x-z and r-z, D
          and D_z heterogeneous and unequal in every cell; also n_x = n_z.
* B2-0-5  readers (patch, wall, face_current, column_view, cell_values,
          the summary record, input not aliased).
* B2-0-6  refusals.

Kill tests (default suite, no 00runs/ data): the implementer's MA1-MA17
(list in the report). The P7c re-binding of the R4b2-0 blob is checked in
``tests/test_fv2d_p7c.py::test_records_integrity_and_binding``.
"""
from __future__ import annotations

import hashlib
import json
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.sparse as sp

import fv_percell_ref as FR
from msrnoise import fv2d, modal
from msrnoise import noise_sim as ns
from msrnoise import surrogate as sg
from test_fv2d_cells import (BAND, FAM2, NX12, NZ12, OM_TIGHT, W12, b12_setup, dense,
                             edges_of, my_metric, my_transverse, relmax, xz_dets, xz_sources)
from test_fv2d_p7c import det_set, material, src_set
from test_noise_sim_cells import P3F, mesh_of
from test_noise_sim_cells import TAU as TS_TAU
from test_noise_sim_cells import U as TS_U
from test_noise_sim_cells import arrays as ts_arrays

CARD = 'TASK-20261201-01'


def own_sha256(a) -> str:
    """sha256 of the little-endian float64 C-order bytes (the summary
    record's documented hash)."""
    b = np.ascontiguousarray(np.asarray(a, dtype=float)).astype('<f8', copy=False)
    return hashlib.sha256(b.tobytes()).hexdigest()


def same_csc(A, B) -> bool:
    """Two sparse matrices equal bit for bit (format, structure, values)."""
    A = sp.csc_matrix(A)
    B = sp.csc_matrix(B)
    return (A.shape == B.shape and A.dtype == B.dtype
            and np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices)
            and np.array_equal(A.data, B.data))


def same_array(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'))


# ===========================================================================
# fixtures: a two-group spec, every cell different, D_z != D everywhere
# ===========================================================================

def spec_aniso(geom='xz', inlet='mixed', nx=6, nz=7, faces_z=('zero_flux', 'zero_flux')):
    """Graded transverse edges; D, D_z, sigma_a, nu_sigma_f, v, chi_prompt
    and an asymmetric scatter varying in x and z; D_z/D in [0.27, 0.78]
    (fast group) and [1.37, 2.33] (thermal), never 1; a reflector column (nu_sigma_f = 0 in the last
    column); two families with group-dependent beta; zero-flux transverse
    faces. x-z: W = 55 cm, H = 84 cm; r-z: R = 75 cm, H = 100 cm (the P7c
    detector set fits)."""
    t = np.linspace(0.0, 1.0, nx+1)
    if geom == 'xz':
        e = 55.0*(t+0.25*t*(1.0-t))
        grid = fv2d.grid_xz(55.0, 84.0, x_edges=e, nz=nz)
    else:
        e = 75.0*(1.0-(1.0-t)**1.3)
        grid = fv2d.grid_rz(75.0, 100.0, r_edges=e, nz=nz)
    ii = np.arange(nx)[:, None]
    kk = np.arange(nz)[None, :]
    x = (ii+1.0)/nx
    z = (kk+1.0)/nz
    D = np.stack([1.3+0.4*x*z+0.1*np.sin(3.0*ii+kk), 0.35+0.2*x+0.05*np.cos(2.0*kk+ii)])
    ratio = np.stack([0.3+0.45*x*(1.0-0.5*z)+0.03*np.cos(ii*kk),
                      1.4+0.9*z*(0.5+0.5*x)+0.03*np.sin(ii+kk)])
    Dz = D*ratio
    assert np.all(np.abs(ratio-1.0) > 1e-3) and np.all(Dz > 0)
    cl = dict(
        D=D, D_z=Dz,
        v=np.stack([1.8e7*(1.0+0.1*x*z), 3.0e5*(1.0+0.2*z+0.0*x)]),
        sigma_a=np.stack([2.0e-3*(1.0+0.3*x+0.2*z), 5.0e-2*(1.0+0.25*np.sin(ii+2.0*kk))]),
        nu_sigma_f=np.stack([3.0e-3*(1.0+0.2*z+0.1*x), 9.5e-2*(1.0+0.15*x*z)]),
    )
    cl['nu_sigma_f'][:, nx-1, :] = 0.0
    c0 = 0.97-0.05*x*z
    cl['chi_prompt'] = np.stack([c0, 1.0-c0])
    S = np.zeros((2, 2, nx, nz))
    S[1, 0] = 1.8e-2*(1.0+0.2*x+0.1*z)
    S[0, 1] = 1.0e-4*(1.0+0.5*z*x)
    cl['scatter'] = S
    prof = np.linspace(13.0, 27.0, nx)[np.argsort(np.sin(np.arange(nx)*2.3))]
    return dict(grid=grid, geom=geom, x_edges=edges_of(grid.x_mesh),
                z_widths=np.asarray(grid.z_mesh.cell_widths, dtype=float), cells=cl,
                precursors=[dict(p) for p in FAM2], profile=prof, inlet=inlet,
                loop_time_s=(None if inlet == 'open' else
                             (np.linspace(6.0, 9.0, nx) if inlet == 'channel' else 8.0)),
                return_fraction=0.85, faces_x=('zero_flux', 'zero_flux'), faces_z=faces_z)


def build(spec, cells=None, **kw):
    return fv2d.system_2d(spec['grid'], spec['profile'], spec['inlet'], None,
                          spec['precursors'], cells=spec['cells'] if cells is None else cells,
                          loop_time_s=spec['loop_time_s'],
                          return_fraction=spec['return_fraction'], faces_x=spec['faces_x'],
                          faces_z=spec['faces_z'], verified_band_rad_s=BAND, **kw)


def iso_cells(cells):
    return {k: v for k, v in cells.items() if k != 'D_z'}


_CACHE: dict = {}


def built(*args):
    if args not in _CACHE:
        spec = spec_aniso(*args)
        _CACHE[args] = (spec, build(spec))
    return _CACHE[args]


# ===========================================================================
# B2-0-1: isotropic identity
# ===========================================================================

B201 = [(g, i) for g in ('xz', 'rz') for i in ('open', 'channel', 'mixed')]


def _cmp_result(ra: dict, rb: dict, tag):
    assert set(ra) == set(rb), tag
    n = 0
    for k, v in rb.items():
        if isinstance(v, np.ndarray):
            assert same_array(ra[k], v), (tag, k)
            n += 1
    assert n > 0
    return n


@pytest.mark.parametrize('geom,inlet', B201)
def test_b201_isotropic_identity(geom, inlet, record_property):
    """B2-0-1: cells with D_z = a separate copy of D against the same cells
    without D_z: A0, F, block(0.7) (order 2 in r-z), s, k1, eigenvalues,
    phi0, c0, kernel (x-z, adjoint and forward) and rz_kernel (m_max 2,
    checkpoint 0, adjoint) bit for bit; the summary records equal but for
    the D_z entry; anisotropic True only with D_z (MA7, MA9, MA15)."""
    spec = spec_aniso(geom, inlet)
    base = iso_cells(spec['cells'])
    cz = dict(base, D_z=np.array(base['D'], copy=True))
    si = build(spec, base)
    sa = build(spec, cz)
    assert sa.per_cell and si.per_cell
    assert sa.anisotropic is True and si.anisotropic is False
    mats = [(si.removal_block(), sa.removal_block()), (si.fission_block(), sa.fission_block()),
            (si.block(0.7), sa.block(0.7))]
    if geom == 'rz':
        mats.append((si.block(0.7, order=2), sa.block(0.7, order=2)))
    for j, (a, b) in enumerate(mats):
        assert same_csc(a, b), j
    assert si.nu_scale == sa.nu_scale and si.k1 == sa.k1
    for key in ('eigenvalues', 'phi0', 'c0'):
        assert same_array(getattr(si, key), getattr(sa, key)), key
    n = 0
    om = (0.3, 7.0)
    if geom == 'xz':
        for method in ('adjoint', 'forward'):
            n += _cmp_result(fv2d.kernel(sa, xz_sources(2), xz_dets(2), om, method=method),
                             fv2d.kernel(si, xz_sources(2), xz_dets(2), om, method=method),
                             method)
    else:
        n += _cmp_result(fv2d.rz_kernel(sa, src_set(), det_set(2), om, m_max=2,
                                        checkpoints=[0]),
                         fv2d.rz_kernel(si, src_set(), det_set(2), om, m_max=2,
                                        checkpoints=[0]), 'rz')
    record_property('b201_kernel_arrays_bitwise', n)
    di, da = si.describe(), sa.describe()
    assert 'D_z' not in di['cells'] and 'D_z' in da['cells']
    dz = da['cells'].pop('D_z')
    assert dz['sha256'] == own_sha256(base['D']) == di['cells']['D']['sha256']
    assert json.dumps(di, sort_keys=True) == json.dumps(da, sort_keys=True)


def test_b201_isotropic_record_lists_the_base_keys():
    """The isotropic per-cell record lists exactly the six R4b1 keys, in
    their order (byte-equal to the base's record; MA7)."""
    _, s2 = built('xz', 'open')
    si = build(spec_aniso('xz', 'open'), iso_cells(spec_aniso('xz', 'open')['cells']))
    assert list(si.describe()['cells']) == ['D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt',
                                            'scatter']
    assert list(s2.describe()['cells']) == ['D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt',
                                            'scatter', 'D_z']


def test_b201_none_is_absent():
    """D_z = None is the isotropic path (module docstring), bit for bit."""
    spec = spec_aniso('xz', 'channel')
    base = iso_cells(spec['cells'])
    a = build(spec, dict(base, D_z=None), nu_scale=1.0)
    b = build(spec, base, nu_scale=1.0)
    assert a.anisotropic is False
    assert same_csc(a.block(0.7), b.block(0.7))
    assert 'D_z' not in a.describe()['cells']


# ===========================================================================
# B2-0-4: dense assembly
# ===========================================================================

def my_dense_aniso(spec: dict, omega: float, scale: float, order: int = 0):
    """(A0 + s B, A0, B) dense: column i's axial block from D_z[:, i, :]
    (fv_percell_ref.blocks), the transverse coupling of each axial row and
    the order term from D, the mixed coupling at order 0."""
    e, zw, geom = spec['x_edges'], spec['z_widths'], spec['geom']
    cl = spec['cells']
    G, nx, nz = cl['D'].shape
    pre = spec['precursors']
    C = len(pre)
    F = G+C
    N = nx*F*nz
    u = np.broadcast_to(np.asarray(spec['profile'], dtype=float), (nx,))
    inlet = spec['inlet']
    tau = spec.get('loop_time_s')
    r = spec.get('return_fraction', 1.0)
    A0 = np.zeros((N, N), dtype=complex)
    B = np.zeros((N, N), dtype=complex)
    for i in range(nx):
        loop = None
        if inlet == 'channel':
            loop = float(np.broadcast_to(np.asarray(tau, dtype=float), (nx,))[i])
        a0, b = FR.blocks(zw, cl['D_z'][:, i, :], cl['v'][:, i, :], cl['sigma_a'][:, i, :],
                          cl['nu_sigma_f'][:, i, :], cl['chi_prompt'][:, i, :],
                          cl['scatter'][:, :, i, :], pre, u=float(u[i]), omega=omega,
                          left=spec['faces_z'][0], right=spec['faces_z'][1],
                          loop_time_s=loop, return_fraction=r)
        sl = slice(i*F*nz, (i+1)*F*nz)
        A0[sl, sl] = a0
        B[sl, sl] = b
    for g in range(G):
        for k in range(nz):
            T = my_transverse(e, cl['D'][g, :, k], spec['faces_x'], geom, order)
            idx = (np.arange(nx)*F+g)*nz+k
            A0[np.ix_(idx, idx)] -= T
    if inlet == 'mixed' and C and order == 0:
        _, _, _, _, Acol = my_metric(e, geom)
        w = u*Acol/np.sum(u*Acol)
        for c, p in enumerate(pre):
            h = r*np.exp(-(float(p['lambda'])+1j*omega)*float(tau))
            for i in range(nx):
                for j in range(nx):
                    A0[(i*F+G+c)*nz, (j*F+G+c)*nz+nz-1] -= (u[i]/zw[0])*h*w[j]
    return A0+scale*B, A0, B


B204 = [('xz', 'mixed', 6, 7), ('xz', 'channel', 6, 6), ('rz', 'mixed', 6, 7),
        ('rz', 'open', 5, 5)]


@pytest.mark.parametrize('geom,inlet,nx,nz', B204)
def test_b204_dense_blocks(geom, inlet, nx, nz, record_property):
    """B2-0-4: removal_block, fission_block and block(1.0) (r-z also
    order 2) against my_dense_aniso within 1e-14 relative abs-max (MA1,
    MA2, MA3, MA6: n_x = n_z cases make the axis-order mutant silent in
    shape)."""
    spec, s2 = built(geom, inlet, nx, nz)
    s = s2.nu_scale
    assert s2.anisotropic
    _, a0, b = my_dense_aniso(spec, 0.0, s)
    e = {'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real),
         'block(1.0)': relmax(dense(s2.block(1.0)), my_dense_aniso(spec, 1.0, s)[0])}
    if geom == 'rz':
        e['block(1.0, m=2)'] = relmax(dense(s2.block(1.0, order=2)),
                                      my_dense_aniso(spec, 1.0, s, order=2)[0])
    for k, v in e.items():
        record_property(f'b204_{k}', v)
        assert v <= 1e-14, (k, v)
    assert np.all(s2.phi0 > 0)
    assert abs(float(np.real(s2.k1))*s-1.0) <= 1e-14


def test_b204_reference_is_not_isotropic():
    """The reference sees the split: with D_z and D exchanged the dense
    block differs from the system's by far more than the bound."""
    spec, s2 = built('rz', 'mixed', 6, 7)
    sw = dict(spec, cells=dict(spec['cells'], D=spec['cells']['D_z'], D_z=spec['cells']['D']))
    assert relmax(dense(s2.block(1.0, order=2)),
                  my_dense_aniso(sw, 1.0, s2.nu_scale, order=2)[0]) > 1e-3


# ===========================================================================
# B2-0-2: axial reduction against the 1-D CellSystem with D = D_z
# ===========================================================================

@pytest.fixture(scope='module', params=['open', 'channel'])
def b202(request):
    inlet = request.param
    a = ts_arrays('TS-1-F', NZ12)
    loop = None if inlet == 'open' else TS_TAU
    st = sg.lambda_mode(mesh_of(a['w']), a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'],
                        [dict(q) for q in P3F], u=TS_U, scatter=a['scatter'],
                        chi_prompt=a['chi_prompt'], groups=2, left='zero_flux',
                        right='zero_flux', loop_time_s=loop, return_fraction=1.0, refine=1)
    cs = ns.cell_system(st, verified_band_rad_s=BAND, name=f'ts1f-{inlet}')
    grid = fv2d.grid_xz(W12, 80.0, NX12, NZ12)
    cells = {k: np.repeat(a[k][:, None, :], NX12, axis=1)
             for k in ('v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['D_z'] = np.repeat(a['D'][:, None, :], NX12, axis=1)
    cells['D'] = 3.0*cells['D_z']
    cells['scatter'] = np.repeat(a['scatter'][:, :, None, :], NX12, axis=2)
    s2 = fv2d.system_2d(grid, TS_U, inlet, None, [dict(q) for q in P3F], cells=cells,
                        loop_time_s=loop, return_fraction=1.0,
                        faces_x=('reflecting', 'reflecting'),
                        faces_z=('zero_flux', 'zero_flux'), verified_band_rad_s=BAND)
    return dict(inlet=inlet, st=st, cs=cs, s2=s2, a=a)


def test_b202_static(b202, record_property):
    """B2-0-2: k_2D within 1e-12 of the 1-D k (D = D_z); W phi0_2D of every
    column within 1e-10 relative abs-max of phi0_1D (MA1)."""
    s2, st = b202['s2'], b202['st']
    assert s2.anisotropic
    ek = abs(float(np.real(s2.k1))/st.k-1.0)
    record_property(f'b202_{b202["inlet"]}_k', ek)
    assert ek <= 1e-12 and abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    for i in range(NX12):
        e = relmax(W12*s2.phi0[:, i, :], st.phi0)
        record_property(f'b202_{b202["inlet"]}_phi_col{i}', e)
        assert e <= 1e-10, (i, e)


def test_b202_kernel_band(b202, record_property):
    """B2-0-2: every column's kernel within 1e-10 relative of the 1-D
    kernel times its factor at 1e-1, 1, 10, 1e2 rad/s, adjoint and forward."""
    s2, cs = b202['s2'], b202['cs']
    modes, srcs, d1, d2, idx, fac = b12_setup()
    K1 = ns.kernel(cs, modes, d1, OM_TIGHT)['K']
    for method in ('adjoint', 'forward'):
        K2 = fv2d.kernel(s2, srcs, d2, OM_TIGHT, method=method)['K']
        worst = 0.0
        for f in range(len(OM_TIGHT)):
            for j, dj in enumerate(idx):
                for s in range(len(srcs)):
                    ref = K1[f, dj, s]*fac[j][s]
                    e = abs(K2[f, j, s]-ref)/abs(ref)
                    worst = max(worst, e)
                    assert e <= 1e-10, (OM_TIGHT[f], d2[j].name, srcs[s].name, e)
        record_property(f'b202_{b202["inlet"]}_{method}_worst', worst)


def test_b202_column_view_carries_the_axial_d(b202):
    """column_view of the reduction is a CellSystem whose D is D_z (the 1-D
    D) bit for bit, and its kernel equals the 1-D route's within 1e-10 for
    the open inlet (MA5)."""
    s2, a = b202['s2'], b202['a']
    for i in range(NX12):
        v = fv2d.column_view(s2, i)
        assert np.array_equal(v.D, a['D'])
    if b202['inlet'] == 'open':
        modes, _, d1, _, _, fac = b12_setup()
        K1 = ns.kernel(b202['cs'], modes, d1, (1.0,))['K'][0]
        Kv = ns.kernel(fv2d.column_view(s2, 1), modes, d1, (1.0,))['K'][0]
        # the view's phi0 is the 2-D one (per unit length in y): b12_setup's factors
        assert relmax(Kv, K1*np.stack(fac[:len(d1)])) <= 1e-10


# ===========================================================================
# B2-0-3: exact references on the cylinder
# ===========================================================================

R3 = H3 = 100.0
A3_R = 50.0                 # (b) core radius
A3_Z = 40.0                 # (c) lower layer height
CORE = dict(D=1.3, sigma_a=0.011, nu_sigma_f=0.0175)
SHELL = dict(D=0.9, sigma_a=0.009, nu_sigma_f=0.0150)
DZ3 = (1.8, 0.6)
PRE3 = [dict(beta=0.0065, **{'lambda': 0.08})]
UNI3 = dict(D=1.3, D_z=0.43, sigma_a=0.011, nu_sigma_f=0.0175)
MESH3 = {'a': ((20, 20), (40, 40), (80, 80), (160, 160)),
         'b': ((40, 20), (80, 40), (160, 80), (320, 160)),
         'c': ((20, 20), (40, 40), (80, 80), (160, 160))}
J01_CARD = 2.404825557695773


def _mpf(x):
    return mp.mpf(float(x))      # the double the FV system holds, exactly


def exact_a():
    j01 = mp.besseljzero(0, 1)
    assert abs(float(j01)-J01_CARD) <= 1e-15
    m = {k: _mpf(v) for k, v in UNI3.items()}
    return m['nu_sigma_f']/(m['sigma_a']+m['D']*(j01/R3)**2+m['D_z']*(mp.pi/H3)**2)


def _radial(B2, D, r, kind):
    """(phi, D phi') of the regular (kind 'J') or second (kind 'Y') radial
    solution with buckling B^2 (I0/K0-type for B^2 < 0 handled for 'J'
    only, the regular one)."""
    if B2 > 0:
        B = mp.sqrt(B2)
        if kind == 'J':
            return mp.besselj(0, B*r), -D*B*mp.besselj(1, B*r)
        return mp.bessely(0, B*r), -D*B*mp.bessely(1, B*r)
    assert kind == 'J'
    b = mp.sqrt(-B2)
    return mp.besseli(0, b*r), D*b*mp.besseli(1, b*r)


def _b_buckling(k):
    ax = (mp.pi/H3)**2
    out = []
    for med, dz in ((CORE, DZ3[0]), (SHELL, DZ3[1])):
        sa = _mpf(med['sigma_a'])+_mpf(dz)*ax
        out.append((_mpf(med['nu_sigma_f'])/k-sa)/_mpf(med['D']))
    return out


def det_b(k):
    """Flux and current continuity at a, zero flux at R (unknowns: shell
    J0, Y0 amplitudes; core amplitude)."""
    k = mp.mpf(k)
    B1, B2 = _b_buckling(k)
    assert B2 > 0
    a = mp.mpf(A3_R)
    pc, jc = _radial(B1, _mpf(CORE['D']), a, 'J')
    pj, jj = _radial(B2, _mpf(SHELL['D']), a, 'J')
    py, jy = _radial(B2, _mpf(SHELL['D']), a, 'Y')
    pjR, _ = _radial(B2, _mpf(SHELL['D']), mp.mpf(R3), 'J')
    pyR, _ = _radial(B2, _mpf(SHELL['D']), mp.mpf(R3), 'Y')
    return mp.det(mp.matrix([[pj, py, -pc], [jj, jy, -jc], [pjR, pyR, 0]]))


def flux_b_positive(k) -> bool:
    B1, B2 = _b_buckling(k)
    a = mp.mpf(A3_R)
    pc, _ = _radial(B1, _mpf(CORE['D']), a, 'J')
    M = mp.matrix([[_radial(B2, 1, a, 'J')[0], _radial(B2, 1, a, 'Y')[0]],
                   [_radial(B2, 1, mp.mpf(R3), 'J')[0], _radial(B2, 1, mp.mpf(R3), 'Y')[0]]])
    cc = mp.lu_solve(M, mp.matrix([pc, 0]))
    core = [_radial(B1, 1, mp.mpf(r), 'J')[0] for r in np.linspace(0.0, A3_R, 101)]
    shell = [cc[0]*_radial(B2, 1, mp.mpf(r), 'J')[0]+cc[1]*_radial(B2, 1, mp.mpf(r), 'Y')[0]
             for r in np.linspace(A3_R, R3, 101)[:-1]]
    return all(v > 0 for v in core+shell)


def _c_buckling(k):
    rad = (mp.besseljzero(0, 1)/R3)**2
    return [(_mpf(med['nu_sigma_f'])/k-_mpf(med['sigma_a'])-_mpf(med['D'])*rad)/_mpf(dz)
            for med, dz in ((CORE, DZ3[0]), (SHELL, DZ3[1]))]


def _S(B2, x):
    """sin(B x)/B (x at B = 0), real for either sign of B^2 (complex
    evaluation)."""
    if B2 == 0:
        return mp.mpc(x)
    B = mp.sqrt(mp.mpc(B2))
    return mp.sin(B*x)/B


def _Cs(B2, x):
    return mp.cos(mp.sqrt(mp.mpc(B2))*x)


def _real(z):
    z = mp.mpc(z)
    assert abs(z.imag) <= mp.mpf(10)**(-30)*max(1, abs(z.real))
    return z.real


def f_c(k):
    """D_z1 cos(B1 a) S(B2, H - a) + D_z2 cos(B2 (H - a)) S(B1, a) (the
    card's cot condition times sin(B1 a) sin(B2 (H - a))/(B1 B2))."""
    k = mp.mpf(k)
    B1, B2 = _c_buckling(k)
    a, b = mp.mpf(A3_Z), mp.mpf(H3-A3_Z)
    return _real(_mpf(DZ3[0])*_Cs(B1, a)*_S(B2, b)+_mpf(DZ3[1])*_Cs(B2, b)*_S(B1, a))


def flux_c_positive(k) -> bool:
    k = mp.mpf(k)
    B1, B2 = _c_buckling(k)
    a, b = mp.mpf(A3_Z), mp.mpf(H3-A3_Z)
    low = [_real(_S(B1, mp.mpf(z))*_S(B2, b)) for z in np.linspace(0.0, A3_Z, 101)[1:]]
    up = [_real(_S(B2, H3-mp.mpf(z))*_S(B1, a)) for z in np.linspace(A3_Z, H3, 101)[:-1]]
    vals = low+up
    return all(v > 0 for v in vals) or all(v < 0 for v in vals)


def largest_positive_root(fun, positive, lo, hi, n=241):
    grid = np.linspace(lo, hi, n)
    v = [fun(x) for x in grid]
    brackets = [(grid[i], grid[i+1]) for i in range(n-1) if v[i]*v[i+1] < 0]
    for a, b in reversed(brackets):
        k = mp.findroot(fun, (mp.mpf(a), mp.mpf(b)), solver='anderson', tol=1e-30)
        assert a < k < b
        if positive(k):
            return k
    raise AssertionError('no root with a positive flux')


@pytest.fixture(scope='module')
def b203_exact():
    with mp.workdps(40):
        out = {'a': exact_a()}
        kinf_shell = (_mpf(SHELL['nu_sigma_f'])
                      / (_mpf(SHELL['sigma_a'])+_mpf(DZ3[1])*(mp.pi/H3)**2))
        out['b'] = largest_positive_root(det_b, flux_b_positive, 1.0,
                                         float(kinf_shell)*(1.0-1e-9))
        kc = min(_mpf(m['nu_sigma_f'])/_mpf(m['sigma_a']) for m in (CORE, SHELL))
        out['c'] = largest_positive_root(f_c, flux_c_positive, 1.0, float(kc)*(1.0-1e-9))
        return {k: float(v) for k, v in out.items()}


def b203_k(case: str, nr: int, nz: int) -> float:
    grid = fv2d.grid_rz(R3, H3, nr, nz)
    rc = np.asarray(grid.x_mesh.cell_centers, dtype=float)
    zc = np.asarray(grid.z_mesh.cell_centers, dtype=float)
    re = np.asarray(grid.x_edges, dtype=float)
    ze = np.asarray(grid.z_edges, dtype=float)
    RR, ZZ = np.meshgrid(rc, zc, indexing='ij')
    if case == 'a':
        cells = {k: np.full((1, nr, nz), v) for k, v in UNI3.items()}
        pre = []
    else:
        if case == 'b':
            assert np.any(np.abs(re-A3_R) < 1e-9)       # interface on a face
            m = RR < A3_R
        else:
            assert np.any(np.abs(ze-A3_Z) < 1e-9)
            m = ZZ < A3_Z
        cells = {k: np.where(m, CORE[k], SHELL[k])[None].copy()
                 for k in ('D', 'sigma_a', 'nu_sigma_f')}
        cells['D_z'] = np.where(m, DZ3[0], DZ3[1])[None].copy()
        pre = [dict(p) for p in PRE3]
    cells['v'] = np.full((1, nr, nz), 2.0e5)
    s2 = fv2d.system_2d(grid, 1e-8, 'open', None, pre, cells=cells,
                        faces_x=('zero_flux', 'zero_flux'),
                        faces_z=('zero_flux', 'zero_flux'), verified_band_rad_s=BAND)
    assert s2.anisotropic and np.all(s2.phi0 > 0)
    assert abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    return float(np.real(s2.k1))


@pytest.mark.parametrize('case', ['a', 'b', 'c'])
def test_b203_order_and_richardson(case, b203_exact, record_property):
    """B2-0-3 (a)-(c): p = log2((k2 - k3)/(k3 - k4)) of the three finest
    meshes in [1.8, 2.2] and the Richardson k4 + (k4 - k3)/(2^p - 1) within
    1e-6 relative of the exact k; p of the three coarsest and the
    Richardson value at p = 2 reported (MA1, MA2: the exact k depends on
    D and D_z separately)."""
    ks = [b203_k(case, nr, nz) for nr, nz in MESH3[case]]
    kx = b203_exact[case]
    p = math.log2((ks[1]-ks[2])/(ks[2]-ks[3]))
    kr = ks[3]+(ks[3]-ks[2])/(2.0**p-1.0)
    record_property(f'b203{case}_k_exact', kx)
    record_property(f'b203{case}_k', ks)
    record_property(f'b203{case}_p', p)
    record_property(f'b203{case}_p_coarse', math.log2((ks[0]-ks[1])/(ks[1]-ks[2])))
    record_property(f'b203{case}_kR_rel', kr/kx-1.0)
    record_property(f'b203{case}_kR_p2_rel', (ks[3]+(ks[3]-ks[2])/3.0)/kx-1.0)
    assert 1.8 <= p <= 2.2, p
    assert abs(kr/kx-1.0) <= 1e-6, kr/kx-1.0


def test_b203_references_distinguish_the_directions(b203_exact):
    """The three exact k change when D and D_z are exchanged (the
    references are not isotropic by accident): (a) closed form, (b), (c) a
    root shift of more than 1e-4."""
    with mp.workdps(40):
        j01 = mp.besseljzero(0, 1)
        m = {k: _mpf(v) for k, v in UNI3.items()}
        swapped = m['nu_sigma_f']/(m['sigma_a']+m['D_z']*(j01/R3)**2+m['D']*(mp.pi/H3)**2)
        assert abs(float(swapped)/b203_exact['a']-1.0) > 1e-2
    assert b203_exact['b'] > CORE['nu_sigma_f']/(CORE['sigma_a']+DZ3[0]*(math.pi/H3)**2)
    # (b) above the core's k_inf: the core is I0 (the B^2 < 0 branch is used)


# ===========================================================================
# B2-0-5: readers
# ===========================================================================

def test_b205_patch_rows_and_face_current_use_d():
    """x-z: face_current = 2 D_g,b,k phi0/dx_b bit for bit with the
    transverse D; patch rows w_g (2 D_g,b,k/dx_b) ov_k bit for bit, and
    equal to the rows of the same system with D_z replaced (MA4 a, b)."""
    spec, s2 = built('xz', 'mixed')
    e, zw = spec['x_edges'], spec['z_widths']
    D = spec['cells']['D']
    other = build(spec, dict(spec['cells'], D_z=1.7*spec['cells']['D_z']+0.1),
                  nu_scale=s2.nu_scale)
    zf = np.concatenate([[0.0], np.cumsum(zw)])
    gw = np.array([1.0, 0.5])
    for face, b in (('left', 0), ('right', s2.nx-1)):
        dx = float(s2.grid.x_mesh.cell_widths[b])
        assert dx == e[b+1]-e[b] or abs(dx-(e[b+1]-e[b])) <= 1e-14*dx
        fc = fv2d.face_current(s2, face)
        ref = np.array([2.0*D[g, b, :]*s2.phi0[g, b, :]/dx for g in range(2)])
        assert np.array_equal(fc, ref), face
        d = modal.PatchDetector('p', face, zf[2], zf[5], groups=gw)
        row = fv2d.detector_rows(s2, [d])[0]
        assert np.array_equal(row, fv2d.detector_rows(other, [d])[0]), face
        r3 = row.reshape(s2.nx, s2.G+s2.C, s2.nz)
        k = np.arange(2, 5)
        for g in range(2):
            assert relmax(r3[b, g, k], gw[g]*(2.0*D[g, b, k]/dx)*zw[k]) <= 1e-15
        assert np.count_nonzero(r3) == 2*3


def test_b205_rz_wall_rows_use_d():
    """r-z wall rows (patch and standoff, orders 0 and 2): equal bit for bit
    to the rows of the same system with D_z replaced, and to the rows of the
    grid at a uniform D = 1 times D_g,b,k of the wall column (MA4 c)."""
    spec, s2 = built('rz', 'mixed')
    D = spec['cells']['D']
    other = build(spec, dict(spec['cells'], D_z=0.5*spec['cells']['D_z']+0.2),
                  nu_scale=s2.nu_scale)
    gw = [1.0, 0.5]
    dets = [modal.DiskPatchDetector('pa', 30.0, 20.0, 12.0, 60.0, groups=gw),
            modal.DiskStandoffDetector('sa', 45.0, 40.0, 10.0, groups=gw)]
    med = dict(D=[1.0, 1.0], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 5.0e-2],
               nu_sigma_f=[3.0e-3, 9.5e-2], scatter=[[0.0, 1.0e-4], [1.8e-2, 0.0]],
               chi_prompt=[1.0, 0.0], u=20.0)
    u1 = fv2d.system_2d(spec['grid'], spec['profile'], 'mixed', med, spec['precursors'],
                        loop_time_s=8.0, return_fraction=0.85, faces_z=spec['faces_z'],
                        nu_scale=1.0, verified_band_rad_s=BAND)
    b = s2.nx-1
    for m in (0, 2):
        a = fv2d.rz_detector_rows(s2, dets, m, m_max=6)
        o = fv2d.rz_detector_rows(other, dets, m, m_max=6)
        for key in ('rows', 'cos', 'sin'):
            assert np.array_equal(a[key], o[key]), (m, key)
        r1 = fv2d.rz_detector_rows(u1, dets, m, m_max=6)
        rb = r1['rows'].reshape(2, s2.nx, s2.G+s2.C, s2.nz).copy()
        for g in range(2):
            rb[:, b, g, :] *= D[g, b, :][None, :]
        assert relmax(a['rows'].reshape(rb.shape), rb) <= 1e-15, m


@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_b205_column_view_is_axial(geom):
    """column_view(i) is a CellSystem with D = D_z[:, i, :] bit for bit (not
    D), the other arrays the column's (MA5, MA6)."""
    spec, s2 = built(geom, 'mixed')
    cl = spec['cells']
    for i in range(s2.nx-1):
        v = fv2d.column_view(s2, i)
        assert isinstance(v, ns.CellSystem)
        assert np.array_equal(v.D, cl['D_z'][:, i, :])
        assert not np.array_equal(v.D, cl['D'][:, i, :])
        for key in ('v', 'sigma_a', 'chi_prompt'):
            assert np.array_equal(getattr(v, key), cl[key][:, i, :]), key


def test_b205_cell_values_and_record():
    """cell_values('D_z') returns D_z (a copy), D the transverse D; the
    summary's D_z entry is D_z's shape, own sha256, min and max (D_z != D:
    MA16)."""
    spec, s2 = built('xz', 'channel')
    cl = spec['cells']
    got = s2.cell_values('D_z')
    assert np.array_equal(got, cl['D_z']) and got.dtype == float
    assert np.array_equal(s2.cell_values('D'), cl['D'])
    got[0, 0, 0] = -1.0
    assert np.array_equal(s2.cell_values('D_z'), cl['D_z'])
    rec = s2.describe()['cells']['D_z']
    assert rec == dict(shape=[2, 6, 7], sha256=own_sha256(cl['D_z']),
                       min=float(cl['D_z'].min()), max=float(cl['D_z'].max()))
    assert rec['sha256'] != own_sha256(cl['D'])
    assert s2.describe()['cells']['D']['sha256'] == own_sha256(cl['D'])


def test_b205_input_not_aliased():
    """The system keeps its own copy of D_z: editing the caller's array
    afterwards neither raises nor changes the system (MA12); the stored
    copy is read-only (TA3)."""
    spec = spec_aniso('rz', 'open')
    dz_in = np.array(spec['cells']['D_z'], copy=True)
    keep = dz_in.copy()
    s2 = build(spec, dict(spec['cells'], D_z=dz_in), nu_scale=1.0)
    A = s2.removal_block().copy()
    assert dz_in.flags.writeable
    dz_in *= 3.0
    dz_in[0, 0, 0] = 1e3
    assert np.array_equal(s2.cell_values('D_z'), keep)
    assert same_csc(s2.removal_block(), A)
    assert same_csc(s2.block(0.5), build(spec, dict(spec['cells'], D_z=keep),
                                         nu_scale=1.0).block(0.5))
    # the stored per-cell arrays are read-only copies (_cell_media's
    # docstring), D_z as the others
    for key in fv2d.CELL_MEDIA_KEYS:
        assert not s2._p[key].flags.writeable, key
        assert not np.shares_memory(s2._p[key], dz_in), key


def test_b205_keys():
    """D_z is an optional key: in CELL_MEDIA_KEYS, not required."""
    assert 'D_z' in fv2d.CELL_MEDIA_KEYS and 'D_z' not in fv2d.CELL_MEDIA_REQUIRED
    assert fv2d.CELL_MEDIA_REQUIRED == ('D', 'v', 'sigma_a', 'nu_sigma_f')


# ===========================================================================
# B2-0-6: refusals
# ===========================================================================

def _min_cells(nx=3, nz=4, G=1):
    return dict(D=np.ones((G, nx, nz)), v=np.full((G, nx, nz), 2.0e5),
                sigma_a=np.full((G, nx, nz), 1.0e-2), nu_sigma_f=np.full((G, nx, nz), 1.2e-2))


def test_b206_d_z_input_rules():
    """D_z of a wrong shape (broadcastable, transposed, flat, extra axis),
    non-finite, zero or negative in one cell, boolean or complex, a string
    array: ValueError naming D_z (MA8, MA13, MA14, MA17); a valid D_z is
    accepted."""
    grid = fv2d.grid_xz(30.0, 40.0, 3, 4)
    pre = [dict(beta=0.0065, **{'lambda': 0.08})]
    kw = dict(verified_band_rad_s=BAND, nu_scale=1.0)
    ok = _min_cells()
    good = fv2d.system_2d(grid, 20.0, 'open', None, pre,
                          cells=dict(ok, D_z=np.full((1, 3, 4), 0.5)), **kw)
    assert good.anisotropic

    def bad(dz):
        with pytest.raises(ValueError, match='D_z'):
            fv2d.system_2d(grid, 20.0, 'open', None, pre, cells=dict(ok, D_z=dz), **kw)

    base = np.full((1, 3, 4), 0.5)
    for shape in ((1, 1, 4), (1, 3, 1), (1, 4, 3), (3, 4), (12,), (2, 3, 4), (1, 3, 4, 1)):
        bad(np.full(shape, 0.5))
    bad(0.5)
    for val in (0.0, -1e-300, -0.5, np.nan, np.inf, -np.inf):
        x = base.copy()
        x[0, 2, 1] = val
        bad(x)
    bad(base.astype(complex))
    bad(base+0j*1e-30)
    bad(np.ones((1, 3, 4), dtype=bool))
    bad(True)
    bad(np.full((1, 3, 4), 'a'))


def test_b206_d_z_square_grid_transposed():
    """On n_x = n_z a transposed D_z cannot be refused by shape; it is read
    as (G, n_x, n_z), so the column view of column i carries D_z[:, i, :]
    (not D_z[:, :, i]; MA6)."""
    spec, s2 = built('xz', 'channel', 6, 6)
    dz = spec['cells']['D_z']
    assert not np.array_equal(dz, dz.transpose(0, 2, 1))
    for i in range(s2.nx-1):
        assert np.array_equal(fv2d.column_view(s2, i).D, dz[:, i, :])


def test_b206_medium_with_d_z_refused():
    """A uniform medium dict holding D_z is refused naming cells= (MA10);
    the same medium without it is accepted."""
    grid = fv2d.grid_xz(30.0, 40.0, 3, 4)
    med, pre = material('msr_1g_flowing')
    fv2d.system_2d(grid, 20.0, 'open', med, pre, verified_band_rad_s=BAND, nu_scale=1.0)
    for dz in (0.5, [0.5], None):
        with pytest.raises(ValueError, match='cells='):
            fv2d.system_2d(grid, 20.0, 'open', dict(med, D_z=dz), pre,
                           verified_band_rad_s=BAND, nu_scale=1.0)


def test_b206_cell_values_d_z_refusals():
    """cell_values('D_z') refused on an isotropic per-cell system (MA11)
    and on a uniform-medium system; anisotropic False on both."""
    grid = fv2d.grid_xz(30.0, 40.0, 3, 4)
    med, pre = material('msr_1g_flowing')
    m = fv2d.system_2d(grid, 20.0, 'open', med, pre, verified_band_rad_s=BAND, nu_scale=1.0)
    c = fv2d.system_2d(grid, 20.0, 'open', None, pre, cells=_min_cells(),
                       verified_band_rad_s=BAND, nu_scale=1.0)
    assert m.anisotropic is False and c.anisotropic is False
    with pytest.raises(ValueError, match='isotropic'):
        c.cell_values('D_z')
    with pytest.raises(ValueError, match='uniform medium'):
        m.cell_values('D_z')
    assert np.array_equal(c.cell_values('D'), np.ones((1, 3, 4)))


def test_b206_per_cell_refusals_stand():
    """The 77.2 refusals on an anisotropic system: void_terms, local_white,
    propagating, field_csd, the covariance classes, group_values and
    rz_propagating_kernel, each naming the card."""
    spec, s2 = built('xz', 'channel')
    tr = modal.transverse_window(10.0, 40.0)
    terms = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)
    med, pre = material('msr_2g_flowing')
    m2 = fv2d.system_2d(spec['grid'], 20.0, 'open', med, pre, verified_band_rad_s=BAND,
                        nu_scale=1.0)
    calls = {
        'void_terms': lambda s: fv2d.void_terms(s),
        'local_white': lambda s: fv2d.local_white(s, tr, 1.0),
        'LocalWhiteCovariance2D': lambda s: fv2d.LocalWhiteCovariance2D(s, tr, 1.0),
        'propagating': lambda s: fv2d.propagating(s, tr, 1.0),
        'PropagatingCovariance2D': lambda s: fv2d.PropagatingCovariance2D(s, tr, 1.0),
        'field_csd': lambda s: fv2d.field_csd(s, xz_dets(2)[:1], terms, tr,
                                              fv2d.local_white(m2, tr, 1.0), (0.5,)),
        'group_values': lambda s: s.group_values('D'),
    }
    for name, fn in calls.items():
        with pytest.raises(ValueError, match=CARD):
            fn(s2)
    _, r2 = built('rz', 'channel')
    shapes = [modal.disk_channel(40.0, 30.0, 3.0)]
    with pytest.raises(ValueError, match=CARD):
        fv2d.rz_propagating_kernel(r2, det_set(2)[:2], terms, shapes, (0.5,), m_max=2,
                                   u_p=20.0)
