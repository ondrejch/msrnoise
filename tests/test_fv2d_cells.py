"""Card TASK-20261201-01 R4b1: per-cell media in ``msrnoise.fv2d``
(``system_2d(..., cells=...)``), checks B1-1 to B1-5.

References are the test author's, derived from the card and the documented
FV definitions (fv2d's module docstring), never from the implementer's
drivers:

* the dense 2-D block (``my_dense``): per column the dense per-cell FV
  block of ``tests/fv_percell_ref.blocks`` (TASK-20261015-01 P4a; written
  from the documented discretization, no msrnoise assembly), the
  transverse coupling of group g in axial row k from that row's D_g,i,k
  (harmonic-mean faces D_f = 2 D_i D_(i+1)/(D_i + D_(i+1)), conductance
  D_f A_f/(c_(i+1) - c_i) over V_i, a zero-flux face 2 D_b A_b/(dx_b V_b)
  with the face column's D, a reflecting face nothing; x-z A_f = 1, V_i =
  dx_i; r-z A_f = r_f (the axis 0), V_i = dr_i c_i, the order term D_g,i,k
  m^2/c_i^2), the mixed-inlet rank-1 coupling -(u_i/dz_0) h_c w_j, w_j =
  u_j A_j/sum_k u_k A_k (x-z A_j = dx_j, r-z pi (r_(j+1)^2 - r_j^2);
  order 0 only);
* the forcings (``my_forcing``): b = -(dA) x0 per cell, a relative
  absorption -c w_g sigma_a,g,i,k s_k phi0_g, a relative fission
  chi_g,i,k sum_h (1 - B_h) dnu_h phi0_h on the flux rows and sum_h
  beta_ch dnu_h phi0_h on the precursor rows (dnu = c w_h s nu_sigma_f,h,i,k
  s_k, B_h the delayed fraction of the fissioning group h), a relative
  removal -/+ c scatter[g, h, i, k] phi0_h, a source c w_g s_k; times the
  column weight f_i; first checked on the uniform-medium path;
* detector rows (patch: w_g 2 D_g,b,k/dx_b ov_k; face current 2 D_g,b,k
  phi0_b/dx_b; r-z wall rows the uniform rows at D = 1 times D_g,b,k), the
  production normalization sum s nu_sigma_f phi0 V = 1;
* B1-2: ``surrogate.lambda_mode(refine=1)`` (NRH 54) and
  ``noise_sim.kernel`` on ``noise_sim.cell_system`` of the same column (R4a1);
  at omega = 1e-3 and 1e-2 (owner 2026-12-08, 'NRH 41 at 1e-3' and 'NRH 41
  at 1e-2 too'; original: 1e-10 at every band frequency): each route against a
  high-precision solve of the matrix it solves (LAPACK LU, clongdouble
  residual and iterate, ``tests/cell_feedback_ref.solve_hp``) within
  10 kappa_1 eps (kappa_1 from the dense double inverse);
* B1-4: the two-region Bessel criticality of an infinite cylinder by
  mpmath (J0 core, J0/Y0 shell, flux and current continuity at a, zero
  flux at R), parameters chosen here (both bucklings positive, flux
  positive, checked first).

* B1-1  uniform identity: cells = the medium broadcast gives every array of
        system_2d (A0, F, the block at omega and order m, s, k1, eigenvalues)
        bit for bit; phi0, c0 and every kernel array within 1e-14 relative
        abs-max (the production sum order differs by construction:
        sum(s nu phi V) per cell against s nu sum(phi V); bitwise counts as
        junit properties); kernel, element_kernels, importance,
        static_readings, face_current (x-z) and rz_kernel, rz_static_readings,
        rz_detector_rows, rz_shape_forcing, rz_element_kernels,
        block_velocity_derivative (r-z); x-z and r-z, 1-G and 2-G, open,
        channel and mixed inlets, a non-uniform profile.
* B1-2  axial reduction: TS-1-F along z (40 cells), x-z W = 30 cm with 3
        columns, reflecting x faces, uniform u, open inlet and channel
        inlet with the 10 s loop: k within 1e-12, W phi0 of every column
        within 1e-10 of phi0_1D, every column's kernel within 1e-10
        relative of the 1-D kernel (times 1/W, 1 or W by the
        normalization) at omega 1e-1..1e2; at 1e-3 and 1e-2 the ruled NRH 41
        check (the 2-D/1-D difference there a junit property).
* B1-3  transverse heterogeneity: the 2-D blocks (A0, F, block(omega)) of
        two column groups with different D and sigma_a, and of a system
        whose every cell differs (graded x edges, a reflector column,
        z-varying D, per-cell chi, scatter, two families with
        group-dependent beta, mixed inlet), against my_dense within 1e-14
        relative abs-max; r-z at orders 0 and 3.
* B1-4  r-z, 1-G, stagnant (u = 1e-8 cm/s, open inlet), two radial
        regions, reflecting z faces: k on n_r 40, 80, 160, 320, observed
        order in [1.8, 2.2], Richardson k within 1e-6 of the analytic k.
* B1-5  refusals naming the card: medium and cells together or neither, a
        CellSystem as medium, void_terms, field_csd, local_white,
        propagating (and the classes), rz_propagating_kernel, group_values;
        the cell-media input rules.

Kill tests (default suite, no 00runs/ data): the implementer's MB1-MB6 and
M7-M22 and the test author's TA1-TA6 (list in the report). The P7c
re-binding (B1-0's record) is checked in
``tests/test_fv2d_p7c.py::test_records_integrity_and_binding``.
"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
import scipy.sparse as sp

import cell_feedback_ref as X
import fv_percell_ref as R
from msrnoise import fv2d, modal, noise_field
from msrnoise import noise_sim as ns
from msrnoise import surrogate as sg
from test_fv2d_p7c import H as H_CYL
from test_fv2d_p7c import R as R_CYL
from test_fv2d_p7c import det_set, groups, material, src_set
from test_noise_sim_cells import P3F, mesh_of
from test_noise_sim_cells import TAU as TS_TAU
from test_noise_sim_cells import U as TS_U
from test_noise_sim_cells import arrays as ts_arrays

CARD = 'TASK-20261201-01'
EPS = 2.0**-52
C_KAPPA = 10.0
BAND = (1e-3, 1e2)


def relmax(a, ref) -> float:
    """max|a - ref| / max|ref| (abs-max denominator)."""
    a = np.asarray(a)
    ref = np.asarray(ref)
    den = np.abs(ref).max()
    assert den > 0
    return float(np.abs(a-ref).max()/den)


def dense(A) -> np.ndarray:
    return np.asarray(A.toarray() if sp.issparse(A) else A)


# ===========================================================================
# own geometry and dense assembly
# ===========================================================================

def edges_of(mesh) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.asarray(mesh.cell_widths, dtype=float))])


def my_metric(e, geom):
    """(centres c, widths dx, volumes V, face areas A_f (n+1,), column areas)
    of the transverse mesh with edges e."""
    e = np.asarray(e, dtype=float)
    dx = np.diff(e)
    c = 0.5*(e[1:]+e[:-1])
    if geom == 'xz':
        return c, dx, dx.copy(), np.ones(e.size), dx.copy()
    return c, dx, dx*c, e.copy(), math.pi*(e[1:]**2-e[:-1]**2)


def my_transverse(e, Drow, faces, geom, order=0) -> np.ndarray:
    """(n, n) div(D grad) per unit volume of one group in one axial row
    (negative diagonal), D one value per column. Face conductance (card
    TASK-20261201-01 R4b2-1): the harmonic mean over the centre distance,
    D_f A_f/(c_(i+1) - c_i), or, where both the widths and D differ (exact
    float !=), K A_f, K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i)."""
    c, dx, V, Af, _ = my_metric(e, geom)
    n = c.size
    D = np.asarray(Drow, dtype=float)
    T = np.zeros((n, n))
    for i in range(n-1):
        if dx[i] != dx[i+1] and D[i] != D[i+1]:
            g = 2.0*D[i]*D[i+1]/(dx[i]*D[i+1]+dx[i+1]*D[i])*Af[i+1]
        else:
            Df = 2.0*D[i]*D[i+1]/(D[i]+D[i+1])
            g = Df*Af[i+1]/(c[i+1]-c[i])
        T[i, i] -= g/V[i]
        T[i, i+1] += g/V[i]
        T[i+1, i+1] -= g/V[i+1]
        T[i+1, i] += g/V[i+1]
    if geom == 'xz' and faces[0] == 'zero_flux':
        T[0, 0] -= 2.0*D[0]*Af[0]/(dx[0]*V[0])
    if faces[1] == 'zero_flux':
        T[-1, -1] -= 2.0*D[-1]*Af[-1]/(dx[-1]*V[-1])
    if order:
        T[np.arange(n), np.arange(n)] -= D*float(order*order)/c**2
    return T


def my_dense(spec: dict, omega: float, scale: float, order: int = 0):
    """(A0 + s B, A0, B) dense of a per-cell system spec (A(f) = A0 + f B,
    B = -F): fv_percell_ref.blocks per column, the transverse coupling,
    the order term and the mixed coupling."""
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
    chi = cl.get('chi_prompt', np.ones((G, nx, nz)))
    S = cl.get('scatter', np.zeros((G, G, nx, nz)))
    A0 = np.zeros((N, N), dtype=complex)
    B = np.zeros((N, N), dtype=complex)
    for i in range(nx):
        loop = None
        if inlet == 'channel':
            loop = float(np.broadcast_to(np.asarray(tau, dtype=float), (nx,))[i])
        a0, b = R.blocks(zw, cl['D'][:, i, :], cl['v'][:, i, :], cl['sigma_a'][:, i, :],
                         cl['nu_sigma_f'][:, i, :], chi[:, i, :], S[:, :, i, :], pre,
                         u=float(u[i]), omega=omega, left=spec['faces_z'][0],
                         right=spec['faces_z'][1], loop_time_s=loop, return_fraction=r)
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


def spec_system(spec: dict, **kw):
    grid = spec['grid']
    return fv2d.system_2d(grid, spec['profile'], spec['inlet'], None, spec['precursors'],
                          cells=spec['cells'], loop_time_s=spec.get('loop_time_s'),
                          return_fraction=spec.get('return_fraction', 1.0),
                          faces_x=spec['faces_x'], faces_z=spec['faces_z'],
                          verified_band_rad_s=BAND, **kw)


# ===========================================================================
# fixtures
# ===========================================================================

FAM2 = [dict(beta=[2.0e-3, 3.0e-3], chi=[0.9, 0.1], **{'lambda': 0.08}),
        dict(beta=[4.0e-3, 2.5e-3], chi=[1.0, 0.0], **{'lambda': 1.0})]


def spec_groups(geom='xz', inlet='channel'):
    """B1-3 of the card: two column groups (3 + 3) with different D and
    sigma_a, 2-G, nz = 5, zero-flux faces, a non-uniform profile."""
    nx, nz = 6, 5
    if geom == 'xz':
        grid = fv2d.grid_xz(60.0, 90.0, nx, nz)
    else:
        grid = fv2d.grid_rz(60.0, 90.0, nx, nz)
    a = dict(D=[1.4, 0.4], sigma_a=[2.0e-3, 6.0e-2])
    b = dict(D=[1.1, 0.3], sigma_a=[3.0e-3, 4.5e-2])
    cl = {}
    for key in ('D', 'sigma_a'):
        arr = np.empty((2, nx, nz))
        arr[:, :3, :] = np.asarray(a[key])[:, None, None]
        arr[:, 3:, :] = np.asarray(b[key])[:, None, None]
        cl[key] = arr
    cl['v'] = np.broadcast_to(np.array([1.8e7, 3.0e5])[:, None, None], (2, nx, nz)).copy()
    cl['nu_sigma_f'] = np.broadcast_to(np.array([3.0e-3, 9.0e-2])[:, None, None],
                                       (2, nx, nz)).copy()
    cl['chi_prompt'] = np.broadcast_to(np.array([1.0, 0.0])[:, None, None], (2, nx, nz)).copy()
    cl['scatter'] = np.broadcast_to(np.array([[0.0, 1.0e-4], [2.0e-2, 0.0]])[:, :, None, None],
                                    (2, 2, nx, nz)).copy()
    return dict(grid=grid, geom=geom, x_edges=edges_of(grid.x_mesh),
                z_widths=np.asarray(grid.z_mesh.cell_widths, dtype=float), cells=cl,
                precursors=[dict(p) for p in FAM2], profile=np.linspace(15.0, 25.0, nx),
                inlet=inlet, loop_time_s=(np.linspace(6.0, 9.0, nx) if inlet == 'channel'
                                          else (8.0 if inlet == 'mixed' else None)),
                return_fraction=0.9, faces_x=('zero_flux', 'zero_flux'),
                faces_z=('zero_flux', 'zero_flux'))


def spec_graded(geom='xz', inlet='mixed', faces_z=('zero_flux', 'reflecting')):
    """Every cell differs: graded transverse edges, D, sigma_a, nu_sigma_f,
    v, chi_prompt and an asymmetric scatter varying in x and z, a reflector
    column (nu_sigma_f = 0 in column 5), two families with group-dependent
    beta and a delayed thermal part; zero-flux transverse faces."""
    nx, nz = 6, 7
    t = np.linspace(0.0, 1.0, nx+1)
    if geom == 'xz':
        e = 55.0*(t+0.25*t*(1.0-t))
        grid = fv2d.grid_xz(55.0, 84.0, x_edges=e, nz=nz)
    else:
        e = 55.0*(1.0-(1.0-t)**1.3)
        grid = fv2d.grid_rz(55.0, 84.0, r_edges=e, nz=nz)
    ii = np.arange(nx)[:, None]
    kk = np.arange(nz)[None, :]
    x = (ii+1.0)/nx
    z = (kk+1.0)/nz
    cl = dict(
        D=np.stack([1.3+0.4*x*z+0.1*np.sin(3.0*ii+kk), 0.35+0.2*x+0.05*np.cos(2.0*kk+ii)]),
        v=np.stack([1.8e7*(1.0+0.1*x*z), 3.0e5*(1.0+0.2*z+0.0*x)]),
        sigma_a=np.stack([2.0e-3*(1.0+0.3*x+0.2*z), 5.0e-2*(1.0+0.25*np.sin(ii+2.0*kk))]),
        nu_sigma_f=np.stack([3.0e-3*(1.0+0.2*z+0.1*x), 9.5e-2*(1.0+0.15*x*z)]),
    )
    cl['nu_sigma_f'][:, nx-1, :] = 0.0                      # reflector column
    c0 = 0.97-0.05*x*z
    cl['chi_prompt'] = np.stack([c0, 1.0-c0])
    S = np.zeros((2, 2, nx, nz))
    S[1, 0] = 1.8e-2*(1.0+0.2*x+0.1*z)
    S[0, 1] = 1.0e-4*(1.0+0.5*z*x)
    cl['scatter'] = S
    return dict(grid=grid, geom=geom, x_edges=edges_of(grid.x_mesh),
                z_widths=np.asarray(grid.z_mesh.cell_widths, dtype=float), cells=cl,
                precursors=[dict(p) for p in FAM2],
                profile=np.array([24.0, 17.0, 21.0, 13.0, 19.0, 27.0]),
                inlet=inlet, loop_time_s=(8.0 if inlet != 'open' else None),
                return_fraction=0.85, faces_x=('zero_flux', 'zero_flux'), faces_z=faces_z)


_CACHE: dict = {}


def built(name: str, *args):
    key = (name,)+args
    if key not in _CACHE:
        spec = {'groups': spec_groups, 'graded': spec_graded}[name](*args)
        _CACHE[key] = (spec, spec_system(spec))
    return _CACHE[key]


# ===========================================================================
# B1-3: transverse heterogeneity against the own dense block
# ===========================================================================

B13_CASES = [('groups', 'xz', 'channel'), ('groups', 'xz', 'open'),
             ('graded', 'xz', 'mixed'), ('graded', 'xz', 'channel'),
             ('groups', 'rz', 'mixed'), ('graded', 'rz', 'mixed')]


@pytest.mark.parametrize('name,geom,inlet', B13_CASES)
def test_b13_dense_blocks(name, geom, inlet, record_property):
    """B1-3: A0, F and the block at omega 0 and 0.7 rad/s (r-z also order 3)
    against my_dense, 1e-14 relative abs-max; s, k1 > 0; phi0 > 0."""
    spec, s2 = built(name, geom, inlet)
    s = s2.nu_scale
    assert s2.per_cell and s2.medium is None
    _, a0, b = my_dense(spec, 0.0, s)
    e = {'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real)}
    for w in (0.0, 0.7):
        e[f'block({w})'] = relmax(dense(s2.block(w)), my_dense(spec, w, s)[0])
    if geom == 'rz':
        e['block(0.7, m=3)'] = relmax(dense(s2.block(0.7, order=3)),
                                      my_dense(spec, 0.7, s, order=3)[0])
    for k, v in e.items():
        record_property(f'b13_{k}', v)
        assert v <= 1e-14, (k, v)
    assert np.all(s2.phi0 > 0)
    assert abs(float(np.real(s2.k1))*s-1.0) <= 1e-14


@pytest.mark.parametrize('name,geom,inlet', [('groups', 'xz', 'channel'),
                                             ('graded', 'xz', 'mixed'),
                                             ('graded', 'rz', 'mixed')])
def test_b13_static_state_and_normalization(name, geom, inlet):
    """k1 the dominant eigenvalue of -A0^-1 B (own dense power iteration
    agrees within 1e-11), phi0 the Perron vector at unit production sum_g
    sum_cells s nu_sigma_f phi0 V = 1 (own volumes; M10)."""
    spec, s2 = built(name, geom, inlet)
    _, a0, b = my_dense(spec, 0.0, 1.0)
    M = -np.linalg.solve(a0.real, b.real)
    ev = np.linalg.eigvals(M)
    kmax = ev[np.argmax(np.abs(ev))]
    assert abs(float(np.real(s2.k1))/kmax.real-1.0) <= 1e-11
    c, dx, V, _, _ = my_metric(spec['x_edges'], geom)
    vol = np.outer(V*(2.0*math.pi if geom == 'rz' else 1.0), spec['z_widths'])
    prod = sum(np.sum(s2.nu_scale*spec['cells']['nu_sigma_f'][g]*s2.phi0[g]*vol)
               for g in range(2))
    assert abs(prod-1.0) <= 1e-13
    assert abs(s2.production(s2.phi0)-1.0) <= 1e-13
    x0 = s2.pack(s2.phi0, s2.c0)
    res = my_dense(spec, 0.0, s2.nu_scale)[0].real@x0
    assert np.abs(res).max() <= 1e-12*np.abs(my_dense(spec, 0.0, s2.nu_scale)[0].real).max() \
        * np.abs(x0).max()


def test_b13_transverse_operator_per_column():
    """transverse_operator with one D per column equals my_transverse
    (x-z and r-z, both faces kinds, order 2) and a constant array the
    scalar's operator bit for bit."""
    for geom in ('xz', 'rz'):
        spec = spec_graded(geom)
        g = spec['grid']
        Drow = spec['cells']['D'][0, :, 3]
        for faces in (('zero_flux', 'zero_flux'), ('reflecting', 'zero_flux'),
                      ('zero_flux', 'reflecting')):
            for m in ((0, 2) if geom == 'rz' else (0,)):
                T = dense(fv2d.transverse_operator(g, Drow, faces[0], faces[1], order=m))
                assert relmax(T, my_transverse(spec['x_edges'], Drow, faces, geom, m)) <= 1e-14
            a = dense(fv2d.transverse_operator(g, np.full(g.nx, 1.3), faces[0], faces[1]))
            assert np.array_equal(a, dense(fv2d.transverse_operator(g, 1.3, faces[0], faces[1])))


# ===========================================================================
# own forcings and detector rows on per-cell systems (M8, M11-M14, M20)
# ===========================================================================

def my_term_vector(s2, spec, term, f):
    """(N,) the full-state forcing of one term with column weights f (n_x,)
    and an axial window shape aligned on cell faces (or uniform)."""
    G, C, nx, nz = s2.G, s2.C, s2.nx, s2.nz
    cl = spec['cells']
    phi0 = s2.phi0
    zc = np.cumsum(spec['z_widths'])-0.5*np.asarray(spec['z_widths'])
    X_ = np.zeros((nx, G+C, nz), dtype=complex)
    pre = spec['precursors']
    beta = np.array([np.broadcast_to(np.asarray(p['beta'], float), (G,)) for p in pre])
    Bh = beta.sum(axis=0)
    if isinstance(term, noise_field.RemovalTerm):
        g, h = term.to_group, term.from_group
        d = term.coefficient*cl['scatter'][g, h]
        X_[:, h, :] -= f[:, None]*d*phi0[h]
        X_[:, g, :] += f[:, None]*d*phi0[h]
        return X_.ravel()
    sh = term.shape
    if sh.kind == 'uniform':
        sk = np.ones(nz)
    else:
        sk = ((zc > sh.x_lo_cm) & (zc < sh.x_hi_cm)).astype(float)
    w = ns._weights(term.groups, G, 'term')
    c = term.coefficient
    rel = term.unit == ns.RELATIVE
    if term.kind == 'source':
        for g in range(G):
            X_[:, g, :] += f[:, None]*c*w[g]*sk
    elif term.kind == 'absorption':
        for g in range(G):
            sa = cl['sigma_a'][g] if rel else 1.0
            X_[:, g, :] -= f[:, None]*c*w[g]*sa*sk*phi0[g]
    else:
        nsf = s2.nu_scale*cl['nu_sigma_f']
        dnu = np.stack([c*w[h]*(nsf[h] if rel else 1.0)*sk for h in range(G)])
        chi = cl['chi_prompt']
        for g in range(G):
            X_[:, g, :] += f[:, None]*chi[g]*sum((1.0-Bh[h])*dnu[h]*phi0[h] for h in range(G))
        for q in range(C):
            X_[:, G+q, :] += f[:, None]*sum(beta[q, h]*dnu[h]*phi0[h] for h in range(G))
    return X_.ravel()


def terms_2g():
    zlo, zhi = 24.0, 60.0           # faces of the 7-cell axial mesh on [0, 84]
    return [ns.Term('absorption', ns.window(zlo, zhi), 1, 'relative', 0.7),
            ns.Term('absorption', ns.uniform(), (1.0, 0.5), 'relative', -1.3),
            ns.Term('fission', ns.window(zlo, zhi), (1.0, 1.0), 'relative', 0.9),
            ns.Term('fission', ns.uniform(), 1, '1/cm', 2.0e-3),
            ns.Term('absorption', ns.uniform(), 0, '1/cm', 1.0e-3),
            ns.Term('source', ns.window(zlo, zhi), 0, 'n/(cm^3 s)', 1.0),
            noise_field.RemovalTerm(1, 0, 'relative', 0.4),
            noise_field.RemovalTerm(0, 1, 'relative', -0.6)]


@pytest.mark.parametrize('geom', ['xz'])
def test_forcing_per_cell_against_own(geom):
    """forcing of each term (uniform transverse shape, f_i = 1, and a
    window over columns 1-3) equals my_term_vector within 1e-14 on the
    graded system: per-cell sigma_a, s nu_sigma_f, chi_prompt, scatter
    and each column's phi0; the reflector column gets no relative
    fission forcing and is not refused (M14)."""
    spec, s2 = built('graded', geom, 'mixed')
    e = spec['x_edges']
    for tr, f in ((modal.transverse_uniform(), np.ones(s2.nx)),
                  (modal.transverse_window(e[1], e[4]),
                   np.array([0, 1, 1, 1, 0, 0], dtype=float))):
        for t in terms_2g():
            src = modal.Source('s', tr, (t,))
            b = fv2d.forcing(s2, [src], 0.3)[:, 0]
            ref = my_term_vector(s2, spec, t, f)
            assert relmax(b, ref) <= 1e-14, t
    t = ns.Term('fission', ns.uniform(), (1.0, 1.0), 'relative', 1.0)
    b = fv2d.forcing(s2, [modal.Source('f', modal.transverse_uniform(), (t,))], 0.3)
    Xb = b[:, 0].reshape(s2.nx, s2.G+s2.C, s2.nz)
    assert np.all(Xb[-1] == 0) and np.abs(Xb[:-1]).max() > 0


def test_forcing_convention_on_uniform_medium():
    """my_term_vector is the medium path's forcing on a uniform medium (the
    sign and scale conventions of the own formula, D != 1, 2-G)."""
    spec = spec_graded('xz', 'channel')
    G, nx, nz = 2, spec['grid'].nx, spec['grid'].nz
    med = dict(D=[1.3, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 5.0e-2],
               nu_sigma_f=[3.0e-3, 9.5e-2], scatter=[[0.0, 1.0e-4], [1.8e-2, 0.0]],
               chi_prompt=[0.96, 0.04], u=20.0)
    s2 = fv2d.system_2d(spec['grid'], spec['profile'], 'channel', med, spec['precursors'],
                        loop_time_s=8.0, return_fraction=0.85, verified_band_rad_s=BAND)
    cl = {k: np.broadcast_to(np.asarray(med[k], float)[:, None, None], (G, nx, nz)).copy()
          for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cl['scatter'] = np.broadcast_to(np.asarray(med['scatter'])[:, :, None, None],
                                    (G, G, nx, nz)).copy()
    sp_ = dict(spec, cells=cl)
    for t in terms_2g():
        b = fv2d.forcing(s2, [modal.Source('s', modal.transverse_uniform(), (t,))], 0.3)[:, 0]
        assert relmax(b, my_term_vector(s2, sp_, t, np.ones(nx))) <= 1e-14, t


def test_patch_rows_and_face_current_per_cell():
    """x-z patch rows w_g (2 D_g,b,k/dx_b) ov_k and face_current 2 D_g,b,k
    phi0_g,b,k/dx_b on both faces (M8), the face column's own D."""
    spec, s2 = built('graded', 'xz', 'mixed')
    e, zw = spec['x_edges'], spec['z_widths']
    D = spec['cells']['D']
    zf = np.concatenate([[0.0], np.cumsum(zw)])
    gw = np.array([1.0, 0.5])
    for face, b in (('left', 0), ('right', s2.nx-1)):
        dx = e[b+1]-e[b]
        fc = fv2d.face_current(s2, face)
        assert relmax(fc, 2.0*D[:, b, :]*s2.phi0[:, b, :]/dx) <= 1e-15
        d = modal.PatchDetector('p', face, zf[2], zf[5], groups=gw)
        row = fv2d.detector_rows(s2, [d])[0].reshape(s2.nx, s2.G+s2.C, s2.nz)
        ref = np.zeros_like(row)
        ov = np.where((np.arange(s2.nz) >= 2) & (np.arange(s2.nz) < 5), zw, 0.0)
        for g in range(2):
            ref[b, g, :] = gw[g]*(2.0*D[g, b, :]/dx)*ov
        assert relmax(row, ref) <= 1e-15
        y = fv2d.static_readings(s2, [d])[0]
        assert abs(y-ref.ravel()@s2.pack(s2.phi0, s2.c0)) <= 1e-13*abs(y)


def test_rz_wall_rows_per_cell():
    """r-z wall rows (patch and standoff, every order): the per-cell rows
    are the rows of the same grid with a uniform D = 1 times D_g,b,k of the
    wall column (z-varying; M9, TA3); the azimuth factors are equal."""
    spec, s2 = built('graded', 'rz', 'mixed')
    D = spec['cells']['D']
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
    for m in (0, 1, 4):
        a = fv2d.rz_detector_rows(s2, dets, m, m_max=6)
        r1 = fv2d.rz_detector_rows(u1, dets, m, m_max=6)
        assert np.array_equal(a['cos'], r1['cos']) and np.array_equal(a['sin'], r1['sin'])
        ra = a['rows'].reshape(2, s2.nx, s2.G+s2.C, s2.nz)
        rb = r1['rows'].reshape(2, s2.nx, s2.G+s2.C, s2.nz).copy()
        for g in range(2):
            rb[:, b, g, :] *= D[g, b, :][None, :]
        assert relmax(ra, rb) <= 1e-15
    y = fv2d.rz_static_readings(s2, dets)
    a0 = fv2d.rz_detector_rows(s2, dets, 0, m_max=6)
    assert relmax(y, a0['cos']*(a0['rows']@s2.pack(s2.phi0, s2.c0))) <= 1e-13
    assert relmax(y, a0['y0']) <= 1e-13


# ===========================================================================
# column_view, views, group_values (MB5, M18, M20, M21)
# ===========================================================================

def test_column_view_is_a_cell_system():
    """column_view of a per-cell system is a noise_sim.CellSystem of the
    column's arrays at s nu_sigma_f (bit for bit), its phi0, salt speed,
    precursors, faces and the open inlet; cached; refused for the
    reflector column (no fission), naming the card."""
    spec, s2 = built('graded', 'xz', 'mixed')
    cl = spec['cells']
    for i in range(s2.nx-1):
        v = fv2d.column_view(s2, i)
        assert isinstance(v, ns.CellSystem) and not isinstance(v, ns.NoiseSystem)
        assert v is fv2d.column_view(s2, i)
        assert np.array_equal(v.nu_sigma_f, s2.nu_scale*cl['nu_sigma_f'][:, i, :])
        for key in ('D', 'v', 'sigma_a', 'chi_prompt'):
            assert np.array_equal(getattr(v, key), cl[key][:, i, :]), key
        assert np.array_equal(v.scatter, cl['scatter'][:, :, i, :])
        assert np.array_equal(v.phi0, s2.phi0[:, i, :])
        assert v.u == spec['profile'][i] and v.loop_time_s is None
        assert tuple(v.faces) == tuple(spec['faces_z'])
    with pytest.raises(ValueError, match=CARD):
        fv2d.column_view(s2, s2.nx-1)


def test_group_values_and_cell_values():
    spec, s2 = built('groups', 'xz', 'channel')
    for key in ('D', 'sigma_a', 'nu_sigma_f', 'v', 'chi_prompt'):
        with pytest.raises(ValueError, match=CARD):
            s2.group_values(key)
        assert np.array_equal(s2.cell_values(key), spec['cells'][key])
    assert np.array_equal(s2.cell_values('scatter'), spec['cells']['scatter'])
    assert np.array_equal(s2.physical_nu_sigma_f, spec['cells']['nu_sigma_f'])
    assert np.array_equal(s2.critical_nu_sigma_f, s2.nu_scale*spec['cells']['nu_sigma_f'])
    with pytest.raises(ValueError):
        s2.cell_values('u')


def test_kernel_against_own_dense_solve():
    """x-z kernel (adjoint and forward) of the graded system = rows^T
    A^-1 b with A = my_dense, b = my_term_vector, own patch rows, within
    1e-11 relative (omega 0.5, far from the pole)."""
    spec, s2 = built('graded', 'xz', 'mixed')
    w = 0.5
    A = my_dense(spec, w, s2.nu_scale)[0]
    tr = modal.transverse_uniform()
    terms = terms_2g()
    srcs = [modal.Source(f's{j}', tr, (t,)) for j, t in enumerate(terms)]
    Bm = np.stack([my_term_vector(s2, spec, t, np.ones(s2.nx)) for t in terms], axis=1)
    zf = np.concatenate([[0.0], np.cumsum(spec['z_widths'])])
    dets = [modal.PatchDetector('pr', 'right', zf[1], zf[6], groups=[1.0, 0.5]),
            modal.PatchDetector('pl', 'left', zf[2], zf[4], groups=[0.0, 1.0])]
    rows = fv2d.detector_rows(s2, dets)
    Kref = rows@np.linalg.solve(A, Bm)
    for method in ('adjoint', 'forward'):
        K = fv2d.kernel(s2, srcs, dets, (w,), method=method)['K'][0]
        assert relmax(K, Kref) <= 1e-11, method


# ===========================================================================
# B1-1: uniform identity
# ===========================================================================

def broadcast_cells(med, nx, nz):
    g = groups(med)
    G = g['G']
    out = {k: np.broadcast_to(g[k][:, None, None], (G, nx, nz)).copy()
           for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')}
    out['chi_prompt'] = np.broadcast_to(g['chi'][:, None, None], (G, nx, nz)).copy()
    out['scatter'] = np.broadcast_to(g['scatter'][:, :, None, None], (G, G, nx, nz)).copy()
    return out


class _Pair:
    def __init__(self, geom, mname, inlet):
        nx, nz = 7, 12
        med, pre = material(mname)
        self.G = groups(med)['G']
        self.grid = (fv2d.grid_xz(60.0, H_CYL, nx, nz) if geom == 'xz'
                     else fv2d.grid_rz(R_CYL, H_CYL, nx, nz))
        prof = np.linspace(20.0, 35.0, nx)
        kw = dict(loop_time_s=(None if inlet == 'open' else 8.0),
                  return_fraction=(0.9 if inlet == 'mixed' else 1.0),
                  verified_band_rad_s=(0.1, 1e3))
        self.m = fv2d.system_2d(self.grid, prof, inlet, med, pre, **kw)
        self.c = fv2d.system_2d(self.grid, prof, inlet, None, pre,
                                cells=broadcast_cells(med, nx, nz), **kw)
        self.geom = geom


_PAIRS: dict = {}


def pair(geom, mname, inlet) -> _Pair:
    key = (geom, mname, inlet)
    if key not in _PAIRS:
        _PAIRS[key] = _Pair(geom, mname, inlet)
    return _PAIRS[key]


B11 = [(g, m, i) for g in ('xz', 'rz') for m in ('msr_1g_flowing', 'msr_2g_flowing')
       for i in ('open', 'channel', 'mixed')]


def _close(a, b, tol, tag, stats):
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, tag
    if np.array_equal(a, b):
        stats['bitwise'] += 1
        return
    stats['close'] += 1
    e = relmax(a, b)
    stats['max'] = max(stats['max'], e)
    assert e <= tol, (tag, e)


def _close_dict(ra, rb, tag, stats):
    for k, v in rb.items():
        if not isinstance(v, np.ndarray):
            continue
        if k == 'backward_error':          # roundoff measures: equal at roundoff
            assert ra[k].shape == v.shape and np.abs(ra[k]-v).max() <= 1e-13, (tag, k)
            continue
        if v.dtype.kind in 'fc':
            _close(ra[k], v, 1e-14, f'{tag}.{k}', stats)
        else:
            assert np.array_equal(ra[k], v), (tag, k)


@pytest.mark.parametrize('geom,mname,inlet', B11)
def test_b11_system_arrays(geom, mname, inlet):
    """System arrays: A0, F, block(omega) (and order 3 in r-z), the velocity
    derivative, s, k1 and the eigenvalues bit for bit; phi0, c0 within
    1e-14 (production sum order)."""
    p = pair(geom, mname, inlet)
    m, c = p.m, p.c
    assert c.per_cell and not m.per_cell
    for A, B in ((m.removal_block(), c.removal_block()), (m.fission_block(), c.fission_block()),
                 (m.block(0.7), c.block(0.7))):
        assert (dense(A) == dense(B)).all()
    if geom == 'rz':
        assert (dense(m.block(0.7, order=3)) == dense(c.block(0.7, order=3))).all()
    for cols in ([0], [2, 3, 4]):
        assert (dense(fv2d.block_velocity_derivative(m, 0.7, cols))
                == dense(fv2d.block_velocity_derivative(c, 0.7, cols))).all()
    assert m.nu_scale == c.nu_scale and m.k1 == c.k1
    assert np.array_equal(m.eigenvalues, c.eigenvalues)
    st = dict(bitwise=0, close=0, max=0.0)
    _close(c.phi0, m.phi0, 1e-14, 'phi0', st)
    _close(c.c0, m.c0, 1e-14, 'c0', st)


# The medium (uniform) path itself, record-free (REV-5c11e87-01): sha256 of the dense removal and
# fission blocks, block(0.7) (r-z also at order 3) and block_velocity_derivative(0.7, [2, 3, 4]) of
# the twelve B11 systems at a supplied nu_scale 1.0 (no eigen-solve), computed with fv2d.py of the
# R4b1 base b811cc77 (git archive, owl); the same at the R4b2-0 head 7be6bc20, native and with
# OPENBLAS_CORETYPE=Haswell and numpy's AVX-512 loops disabled (the assembly is elementwise
# arithmetic; no BLAS, no reduction).
UNIFORM_BASE_SHA256 = {
    'xz/msr_1g_flowing/open':
        '574efa887467bd28314eeb9afcb2a41ddae74ce404a70315cba48c16d54136d6',
    'xz/msr_1g_flowing/channel':
        '330a3d9fe7a67609b96b0109ad22ec955b0b126acb6582c6094f5ff5ad12ddfd',
    'xz/msr_1g_flowing/mixed':
        '3bb895b8a331ad5f968bb1f63aad98bb41528b8f918dfee3905324283863229b',
    'xz/msr_2g_flowing/open':
        'dfd1b4086b86365f80d6a91eb514b8cebaaa4fece8e0cc0ecf0740d3e22a5d91',
    'xz/msr_2g_flowing/channel':
        '50960f3439b9b8293a92117eeaae2f241150418e3e9e6cac28684a29310bb91b',
    'xz/msr_2g_flowing/mixed':
        '3ef26e7d8c2efa8f8dde1f8b037e09d731457bfe23ffb87d19c3712584627d14',
    'rz/msr_1g_flowing/open':
        '83263c91c92fccc1a31e7a5feb3bfb9b18d3909169b25d391d7a6f0e6e3318c5',
    'rz/msr_1g_flowing/channel':
        '0b97108251b7c7557fa455d76170dfb6a4a74ca0aff7ab0c103df8309c58e2df',
    'rz/msr_1g_flowing/mixed':
        'c1de7922bebe2642bc3fb098a5c725d1f2a17d6ac4792deeb3b805852462f8a0',
    'rz/msr_2g_flowing/open':
        '53b6816f100c7d77f27ad406b59c07938b2842b9a824d29556cce5f263015bae',
    'rz/msr_2g_flowing/channel':
        'cec125f9ffb325d644a95f15b28763d77f5e9894acaed93851a9a4bdf5257023',
    'rz/msr_2g_flowing/mixed':
        '073d196440cb6a16fbfb6130b66853bbcd79d874a66eacf174ed42a816ed2f2f',
}


def _uniform_hash(geom, mname, inlet):
    import hashlib
    nx, nz = 7, 12
    med, pre = material(mname)
    grid = (fv2d.grid_xz(60.0, H_CYL, nx, nz) if geom == 'xz'
            else fv2d.grid_rz(R_CYL, H_CYL, nx, nz))
    m = fv2d.system_2d(grid, np.linspace(20.0, 35.0, nx), inlet, med, pre,
                       loop_time_s=(None if inlet == 'open' else 8.0),
                       return_fraction=(0.9 if inlet == 'mixed' else 1.0),
                       verified_band_rad_s=(0.1, 1e3), nu_scale=1.0)
    mats = [m.removal_block(), m.fission_block(), m.block(0.7)]
    if geom == 'rz':
        mats.append(m.block(0.7, order=3))
    mats.append(fv2d.block_velocity_derivative(m, 0.7, [2, 3, 4]))
    h = hashlib.sha256()
    for a in mats:
        d = np.ascontiguousarray(dense(a))
        h.update(str(d.shape).encode())
        h.update(d.tobytes())
    return h.hexdigest()


@pytest.mark.parametrize('geom,mname,inlet', B11)
def test_b11_uniform_path_equals_the_r4b1_base(geom, mname, inlet):
    """The medium path's operator blocks equal those of fv2d.py before the
    per-cell media (b811cc77) bit for bit, without the P7c records."""
    assert len(UNIFORM_BASE_SHA256) == len(B11) == 12
    assert _uniform_hash(geom, mname, inlet) == UNIFORM_BASE_SHA256[f'{geom}/{mname}/{inlet}']


def xz_sources(G):
    gw = 0 if G == 1 else (1.0, 0.5)
    tr = modal.transverse_window(10.0, 40.0)
    out = [modal.Source('ab', tr, (ns.Term('absorption', ns.window(30.0, 60.0), gw,
                                           'relative', 1.0),)),
           modal.Source('fi', modal.transverse_uniform(),
                        (ns.Term('fission', ns.uniform(), gw, 'relative', 0.5),)),
           modal.external_source('pt', modal.transverse_point(25.0), groups=0, z0_cm=50.1)]
    if G == 2:
        out.append(modal.Source('rm', modal.transverse_uniform(),
                                (noise_field.RemovalTerm(1, 0, 'relative', 1.0),)))
    return out


def xz_dets(G):
    gw = None if G == 1 else [1.0, 0.5]
    return [modal.InCoreDetector('iw', modal.transverse_window(20.0, 45.0), 'window',
                                 z_lo_cm=40.0, z_hi_cm=60.0, groups=gw),
            modal.InCoreDetector('ip', modal.transverse_point(33.0), 'point', z_cm=55.0,
                                 groups=gw, normalization='own'),
            modal.InCoreDetector('iu', modal.transverse_uniform(), 'uniform', groups=gw),
            modal.PatchDetector('pr', 'right', 30.0, 70.0, groups=gw),
            modal.PatchDetector('pl', 'left', 20.0, 50.0, groups=gw, normalization='own')]


@pytest.mark.parametrize('geom,mname,inlet', B11)
def test_b11_kernels(geom, mname, inlet, record_property):
    """Every array of the kernels within 1e-14 relative abs-max of the
    medium path (bitwise counted): x-z kernel (adjoint, forward),
    element_kernels, importance, static_readings, face_current, forcing;
    r-z rz_kernel (adjoint, forward), rz_static_readings, rz_detector_rows,
    rz_shape_forcing, rz_element_kernels."""
    p = pair(geom, mname, inlet)
    m, c, G = p.m, p.c, p.G
    st = dict(bitwise=0, close=0, max=0.0)
    om = (0.3, 7.0)
    if geom == 'xz':
        srcs, dets = xz_sources(G), xz_dets(G)
        for method in ('adjoint', 'forward'):
            _close_dict(fv2d.kernel(c, srcs, dets, om, method=method),
                        fv2d.kernel(m, srcs, dets, om, method=method), method, st)
        terms = [ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),
                 ns.Term('fission', ns.uniform(), 0, 'relative', 1.0)]
        _close(fv2d.element_kernels(c, dets, terms, 0.3),
               fv2d.element_kernels(m, dets, terms, 0.3), 1e-14, 'element', st)
        _close_dict(fv2d.importance(c, dets, 0.3), fv2d.importance(m, dets, 0.3), 'imp', st)
        _close(fv2d.static_readings(c, dets), fv2d.static_readings(m, dets), 1e-14, 'static', st)
        for face in ('left', 'right'):
            _close(fv2d.face_current(c, face), fv2d.face_current(m, face), 1e-14, 'fc', st)
        _close(fv2d.forcing(c, srcs, 0.3), fv2d.forcing(m, srcs, 0.3), 1e-14, 'forcing', st)
    else:
        srcs, dets = src_set(), det_set(G)
        for method in ('adjoint', 'forward'):
            _close_dict(fv2d.rz_kernel(c, srcs, dets, om, m_max=6, checkpoints=[2],
                                       method=method),
                        fv2d.rz_kernel(m, srcs, dets, om, m_max=6, checkpoints=[2],
                                       method=method), method, st)
        _close(fv2d.rz_static_readings(c, dets), fv2d.rz_static_readings(m, dets), 1e-14,
               'rzstatic', st)
        for order in (0, 2):
            _close_dict(fv2d.rz_detector_rows(c, dets, order, m_max=6),
                        fv2d.rz_detector_rows(m, dets, order, m_max=6), 'rows', st)
            terms = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)
            sh = modal.disk_channel(40.0, 30.0, 3.0)
            _close_dict(fv2d.rz_shape_forcing(c, terms, sh, 0.3, order, m_max=6),
                        fv2d.rz_shape_forcing(m, terms, sh, 0.3, order, m_max=6), 'shf', st)
        terms = (ns.Term('fission', ns.uniform(), 0, 'relative', 1.0),)
        shapes = [modal.disk_channel(40.0, 30.0, 3.0), modal.disk_point(20.0, 100.0)]
        _close_dict(fv2d.rz_element_kernels(c, dets, terms, shapes, (0.3,), m_max=4),
                    fv2d.rz_element_kernels(m, dets, terms, shapes, (0.3,), m_max=4), 'el', st)
    record_property('b11_bitwise_arrays', st['bitwise'])
    record_property('b11_close_arrays', st['close'])
    record_property('b11_max_rel', st['max'])


def test_b11_column_view_kernel_open():
    """noise_sim.kernel on column_view of the broadcast per-cell system (a
    CellSystem) equals that on the medium path's view (a NoiseSystem) within
    1e-12 relative (open inlet: both views are open)."""
    p = pair('xz', 'msr_2g_flowing', 'open')
    modes = [ns.absorption_mode('a', ns.window(30.0, 60.0), 1),
             ns.fission_mode('f', ns.uniform(), (1.0, 1.0))]
    dets = [ns.Detector('w', 'window', x_lo_cm=40.0, x_hi_cm=60.0, groups=(1.0, 1.0))]
    for i in (0, 3):
        a = ns.kernel(fv2d.column_view(p.c, i), modes, dets, (0.3, 7.0))['K']
        b = ns.kernel(fv2d.column_view(p.m, i), modes, dets, (0.3, 7.0))['K']
        assert relmax(a, b) <= 1e-12


# ===========================================================================
# B1-2: axial reduction against the 1-D CellSystem
# ===========================================================================

W12, NX12, NZ12 = 30.0, 3, 40
OM_TIGHT = (1e-1, 1.0, 10.0, 1e2)
OM_LOW = (1e-3, 1e-2)      # owner 2026-12-08: NRH 41 at 1e-3, and at 1e-2 too


@pytest.fixture(scope='module', params=['open', 'channel'])
def b12(request):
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
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['scatter'] = np.repeat(a['scatter'][:, :, None, :], NX12, axis=2)
    s2 = fv2d.system_2d(grid, TS_U, inlet, None, [dict(q) for q in P3F], cells=cells,
                        loop_time_s=loop, return_fraction=1.0,
                        faces_x=('reflecting', 'reflecting'),
                        faces_z=('zero_flux', 'zero_flux'), verified_band_rad_s=BAND)
    return dict(inlet=inlet, st=st, cs=cs, s2=s2, a=a)


# 1-D modes and 2-D sources (same terms); per-column 2-D detectors and the
# 1-D detector; scale K_2D = K_1D * factor[d, s]
TERMS12 = (('a', ns.Term('absorption', ns.window(20.0, 60.0), 1, 'relative', 1.0)),
           ('f', ns.Term('fission', ns.uniform(), (1.0, 1.0), 'relative', 1.0)),
           ('q', ns.Term('source', ns.window(30.0, 50.0), 0, 'n/(cm^3 s)', 1.0)))


def b12_setup():
    modes = [ns.Mode(n, (t,)) for n, t in TERMS12]
    srcs = [modal.Source(n, modal.transverse_uniform(), (t,)) for n, t in TERMS12]
    d1 = [ns.Detector('w', 'window', x_lo_cm=30.0, x_hi_cm=50.0, groups=(1.0, 1.0)),
          ns.Detector('p', 'point', x_cm=45.0, groups=1),
          ns.Detector('o', 'window', x_lo_cm=25.0, x_hi_cm=35.0, groups=(1.0, 0.0),
                      normalization='own')]
    e = W12*np.arange(NX12+1)/NX12
    d2, idx, fac = [], [], []
    rel = np.array([1.0, 1.0, 0.0])            # relative terms scale with phi0
    for i in range(NX12):
        tr = modal.transverse_window(e[i], e[i+1])
        d2 += [modal.InCoreDetector(f'w{i}', tr, 'window', z_lo_cm=30.0, z_hi_cm=50.0,
                                    groups=(1.0, 1.0)),
               modal.InCoreDetector(f'p{i}', tr, 'point', z_cm=45.0, groups=1),
               modal.InCoreDetector(f'o{i}', tr, 'window', z_lo_cm=25.0, z_hi_cm=35.0,
                                    groups=(1.0, 0.0), normalization='own')]
        idx += [0, 1, 2]
        fac += [np.where(rel > 0, 1.0/W12, 1.0), np.where(rel > 0, 1.0/W12, 1.0),
                np.where(rel > 0, 1.0, W12)]
    return modes, srcs, d1, d2, np.array(idx), np.array(fac)


def test_b12_static(b12, record_property):
    """B1-2: k_2D within 1e-12 of k_FV; W phi0_2D of every column within
    1e-10 relative abs-max of phi0_1D (unit production per unit length in
    y against unit production)."""
    s2, st = b12['s2'], b12['st']
    ek = abs(float(np.real(s2.k1))/st.k-1.0)
    record_property(f'b12_{b12["inlet"]}_k', ek)
    assert ek <= 1e-12 and abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    for i in range(NX12):
        e = relmax(W12*s2.phi0[:, i, :], st.phi0)
        record_property(f'b12_{b12["inlet"]}_phi_col{i}', e)
        assert e <= 1e-10, (i, e)


def test_b12_kernel_band(b12, record_property):
    """B1-2: every column's kernel within 1e-10 relative (per detector and
    source, abs-max over the band frequencies 1e-1..1e2 taken one omega at
    a time) of the 1-D CellSystem kernel times its factor."""
    s2, cs = b12['s2'], b12['cs']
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
        record_property(f'b12_{b12["inlet"]}_{method}_worst', worst)


def _hp_kernel(A, B, rows):
    """rows^T A^-1 B by the high-precision solve, kappa_1(A)."""
    A = dense(A)
    Xs = np.stack([X.solve_hp(A, B[:, j]) for j in range(B.shape[1])], axis=1)
    return rows@Xs, X.kappa_1(A)


@pytest.mark.parametrize('w', OM_LOW)
def test_b12_low_omega_nrh41(b12, w, record_property):
    """B1-2 at omega = 1e-3 and 1e-2 (owner 2026-12-08, 'NRH 41 at 1e-3',
    'NRH 41 at 1e-2 too'; original 1e-10 against the 1-D kernel): the fv2d
    kernel (adjoint and forward) against the high-precision solve of
    System2D.block(omega) with fv2d.forcing and detector_rows, and the 1-D
    noise_sim.kernel against that of CellSystem.block(omega) with the modes'
    forcing and the detector functionals, each within 10 kappa_1 eps
    relative abs-max per source; the 2-D/1-D difference is a property."""
    s2, cs = b12['s2'], b12['cs']
    modes, srcs, d1, d2, idx, fac = b12_setup()
    tag = f"{b12['inlet']}_w{w:g}"
    # 2-D route
    B2 = fv2d.forcing(s2, srcs, w)
    rows2 = fv2d.detector_rows(s2, d2)
    Kh2, kap2 = _hp_kernel(s2.block(w), B2, rows2)
    y02 = rows2@s2.pack(s2.phi0, s2.c0)
    own2 = np.array([d.normalization == 'own' for d in d2])
    Kh2 = np.where(own2[:, None], Kh2/y02[:, None], Kh2)
    bound2 = C_KAPPA*kap2*EPS
    record_property(f'b12_{tag}_2d_kappa1', kap2)
    for method in ('adjoint', 'forward'):
        K2 = fv2d.kernel(s2, srcs, d2, (w,), method=method)['K'][0]
        for s in range(len(srcs)):
            e = relmax(K2[:, s], Kh2[:, s])
            record_property(f'b12_{tag}_2d_{method}_{srcs[s].name}_over_bound', e/bound2)
            assert e <= bound2, (method, srcs[s].name, e, bound2)
    # 1-D route
    G, n = cs.phi0.shape
    B1 = []
    for md in modes:
        bn, bc = md.forcing(cs, w)
        bc = np.zeros((cs.C, n)) if bc is None else bc
        B1.append(np.concatenate([np.asarray(bn).ravel(), np.asarray(bc).ravel()]))
    B1 = np.stack(B1, axis=1)
    rows1 = []
    for d in d1:
        r = np.zeros((G+cs.C, n))
        gw = d.group_weights(G)
        a = noise_field._spatial_weights(d, cs.mesh)
        for g in range(G):
            r[g] = gw[g]*a
        rows1.append(r.ravel())
    rows1 = np.array(rows1)
    x0 = np.concatenate([cs.phi0.ravel(), b12['st'].C0.ravel()])
    Kh1, kap1 = _hp_kernel(cs.block(w), B1, rows1)
    y01 = rows1@x0
    own1 = np.array([d.normalization == 'own' for d in d1])
    Kh1 = np.where(own1[:, None], Kh1/y01[:, None], Kh1)
    bound1 = C_KAPPA*kap1*EPS
    record_property(f'b12_{tag}_1d_kappa1', kap1)
    K1 = ns.kernel(cs, modes, d1, (w,))['K'][0]
    for s in range(len(modes)):
        e = relmax(K1[:, s], Kh1[:, s])
        record_property(f'b12_{tag}_1d_{modes[s].name}_over_bound', e/bound1)
        assert e <= bound1, (modes[s].name, e, bound1)
    # reported: the 2-D against the 1-D kernel (original 1e-10)
    K2 = fv2d.kernel(s2, srcs, d2, (w,))['K'][0]
    worst = max(abs(K2[j, s]-K1[dj, s]*fac[j][s])/abs(K1[dj, s]*fac[j][s])
                for j, dj in enumerate(idx) for s in range(len(srcs)))
    record_property(f'b12_{tag}_2d_vs_1d', worst)


def test_b12_hp_reference_sees_a_change(b12):
    """The 1e-3 check is not vacuous: a forcing changed by 1e-3 relative
    in one cell moves the high-precision kernel by more than the bound (the
    bound, 10 kappa_1 eps, is a few 1e-6 here; 1e-6 in one cell moves it by
    about 2e-8)."""
    s2 = b12['s2']
    modes, srcs, d1, d2, idx, fac = b12_setup()
    w = OM_LOW[0]
    B2 = fv2d.forcing(s2, srcs[:1], w)
    rows2 = fv2d.detector_rows(s2, d2[:1])
    Kh, kap = _hp_kernel(s2.block(w), B2, rows2)
    k = int(np.argmax(np.abs(B2[:, 0])))
    B2b = B2.copy()
    B2b[k, 0] *= 1.0+1e-3
    Khb, _ = _hp_kernel(s2.block(w), B2b, rows2)
    assert relmax(Khb, Kh) > C_KAPPA*kap*EPS


# ===========================================================================
# B1-4: r-z two-region criticality, order of convergence
# ===========================================================================

B14_R, B14_A, B14_H = 100.0, 50.0, 100.0
B14_CORE = dict(D=1.3, sigma_a=0.011, nu_sigma_f=0.0175)
B14_SHELL = dict(D=0.9, sigma_a=0.009, nu_sigma_f=0.0150)
B14_PRE = [dict(beta=0.0065, **{'lambda': 0.08})]
B14_NR = (40, 80, 160, 320)


def _b14_det(k):
    """The 3 x 3 determinant of flux and current continuity at a and zero
    flux at R (unknowns: shell c1, c2 of J0, Y0; core amplitude of J0)."""
    k = mp.mpf(k)
    c, s = B14_CORE, B14_SHELL
    B1 = mp.sqrt((c['nu_sigma_f']/k-c['sigma_a'])/c['D'])
    B2 = mp.sqrt((s['nu_sigma_f']/k-s['sigma_a'])/s['D'])
    a, R_ = B14_A, B14_R
    M = mp.matrix([[mp.besselj(0, B2*a), mp.bessely(0, B2*a), -mp.besselj(0, B1*a)],
                   [-s['D']*B2*mp.besselj(1, B2*a), -s['D']*B2*mp.bessely(1, B2*a),
                    c['D']*B1*mp.besselj(1, B1*a)],
                   [mp.besselj(0, B2*R_), mp.bessely(0, B2*R_), 0]])
    return mp.det(M)


@pytest.fixture(scope='module')
def b14_analytic():
    """The largest root of the determinant below min(k_inf) (both
    bucklings positive) whose flux is positive on (0, R)."""
    with mp.workdps(40):
        kmax = min(B14_CORE['nu_sigma_f']/B14_CORE['sigma_a'],
                   B14_SHELL['nu_sigma_f']/B14_SHELL['sigma_a'])
        grid = np.linspace(1.0, kmax*(1.0-1e-9), 241)
        v = [_b14_det(x) for x in grid]
        br = [(grid[i], grid[i+1]) for i in range(len(grid)-1) if v[i]*v[i+1] < 0]
        lo, hi = br[-1]
        k = mp.findroot(_b14_det, (mp.mpf(lo), mp.mpf(hi)), solver='anderson', tol=1e-30)
        assert lo < k < hi
        B1 = mp.sqrt((B14_CORE['nu_sigma_f']/k-B14_CORE['sigma_a'])/B14_CORE['D'])
        B2 = mp.sqrt((B14_SHELL['nu_sigma_f']/k-B14_SHELL['sigma_a'])/B14_SHELL['D'])
        assert B1*B14_A < mp.besseljzero(0, 1)
        M = mp.matrix([[mp.besselj(0, B2*B14_A), mp.bessely(0, B2*B14_A)],
                       [mp.besselj(0, B2*B14_R), mp.bessely(0, B2*B14_R)]])
        cc = mp.lu_solve(M, mp.matrix([mp.besselj(0, B1*B14_A), 0]))
        for r in np.linspace(B14_A, B14_R, 101)[:-1]:
            assert cc[0]*mp.besselj(0, B2*r)+cc[1]*mp.bessely(0, B2*r) > 0
        return float(k)


def b14_k(nr: int) -> float:
    grid = fv2d.grid_rz(B14_R, B14_H, nr, 2)
    cen = np.asarray(grid.x_mesh.cell_centers, dtype=float)
    core = cen < B14_A

    def field(key):
        x = np.where(core, B14_CORE[key], B14_SHELL[key])
        return np.broadcast_to(x[None, :, None], (1, nr, 2)).copy()

    cells = dict(D=field('D'), sigma_a=field('sigma_a'), nu_sigma_f=field('nu_sigma_f'),
                 v=np.full((1, nr, 2), 2.0e5))
    s2 = fv2d.system_2d(grid, 1e-8, 'open', None, [dict(p) for p in B14_PRE], cells=cells,
                        faces_x=('zero_flux', 'zero_flux'),
                        faces_z=('reflecting', 'reflecting'), verified_band_rad_s=BAND)
    assert np.all(s2.phi0 > 0) and abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    return float(np.real(s2.k1))


def test_b14_order_and_richardson(b14_analytic, record_property):
    """B1-4: p = log2((k80 - k160)/(k160 - k320)) in [1.8, 2.2] and the
    Richardson k320 + (k320 - k160)/(2^p - 1) within 1e-6 relative of the
    analytic k; p(40, 80, 160) and k_R with p = 2 reported."""
    k = {nr: b14_k(nr) for nr in B14_NR}
    p = math.log2((k[80]-k[160])/(k[160]-k[320]))
    kr = k[320]+(k[320]-k[160])/(2.0**p-1.0)
    record_property('b14_k_analytic', b14_analytic)
    record_property('b14_p', p)
    record_property('b14_p_40_80_160', math.log2((k[40]-k[80])/(k[80]-k[160])))
    record_property('b14_kR_rel', kr/b14_analytic-1.0)
    record_property('b14_kR_p2_rel', (k[320]+(k[320]-k[160])/3.0)/b14_analytic-1.0)
    assert 1.8 <= p <= 2.2
    assert abs(kr/b14_analytic-1.0) <= 1e-6


# ===========================================================================
# B1-5: refusals
# ===========================================================================

def _min_cells(nx=3, nz=4, G=1):
    return dict(D=np.ones((G, nx, nz)), v=np.full((G, nx, nz), 2.0e5),
                sigma_a=np.full((G, nx, nz), 1.0e-2), nu_sigma_f=np.full((G, nx, nz), 1.2e-2))


def test_b15_medium_and_cells():
    """Exactly one of medium and cells (the refusal says so, M17: without
    the check, neither would still be refused downstream by the cells
    reader); a CellSystem as medium or cells; each ValueError names the
    card."""
    grid = fv2d.grid_xz(30.0, 40.0, 3, 4)
    med, pre = material('msr_1g_flowing')
    kw = dict(verified_band_rad_s=BAND)
    one = f'exactly one of medium .*{CARD}'
    with pytest.raises(ValueError, match=one):
        fv2d.system_2d(grid, 20.0, 'open', med, pre, cells=_min_cells(), **kw)
    with pytest.raises(ValueError, match=one):
        fv2d.system_2d(grid, 20.0, 'open', None, pre, **kw)
    with pytest.raises(ValueError, match=one):
        fv2d.system_2d(grid, 20.0, 'open', medium=None, precursors=pre, cells=None, **kw)
    p = pair('xz', 'msr_2g_flowing', 'open')
    cs = fv2d.column_view(p.c, 0)
    with pytest.raises(ValueError, match=CARD):
        fv2d.system_2d(p.grid, 20.0, 'open', cs, pre, **kw)
    with pytest.raises(ValueError, match=CARD):
        fv2d.system_2d(p.grid, 20.0, 'open', None, pre, cells=cs, **kw)


def test_b15_unsupported_paths():
    """void_terms, field_csd, local_white, propagating, the covariance
    classes and rz_propagating_kernel refuse a per-cell system naming the
    card (and the medium path still accepts each)."""
    pc = pair('xz', 'msr_2g_flowing', 'channel')
    s2, m2 = pc.c, pc.m
    tr = modal.transverse_window(10.0, 40.0)
    dets = xz_dets(2)[:1]
    terms = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)
    calls = {
        'void_terms': lambda s: fv2d.void_terms(s),
        'local_white': lambda s: fv2d.local_white(s, tr, 1.0),
        'LocalWhiteCovariance2D': lambda s: fv2d.LocalWhiteCovariance2D(s, tr, 1.0),
        'propagating': lambda s: fv2d.propagating(s, tr, 1.0),
        'PropagatingCovariance2D': lambda s: fv2d.PropagatingCovariance2D(s, tr, 1.0),
        'field_csd': lambda s: fv2d.field_csd(s, dets, terms, tr,
                                              fv2d.local_white(m2, tr, 1.0), (0.5,)),
    }
    for name, fn in calls.items():
        with pytest.raises(ValueError, match=CARD):
            fn(s2)
        fn(m2)
    pr = pair('rz', 'msr_2g_flowing', 'channel')
    rd = det_set(2)[:2]
    shapes = [modal.disk_channel(40.0, 30.0, 3.0)]
    with pytest.raises(ValueError, match=CARD):
        fv2d.rz_propagating_kernel(pr.c, rd, terms, shapes, (0.5,), m_max=2, u_p=20.0)
    fv2d.rz_propagating_kernel(pr.m, rd, terms, shapes, (0.5,), m_max=2, u_p=20.0)


def test_b15_rz_propagating_refuses_before_argument_checks():
    """REV-28b9f4c-01 (M23): rz_propagating_kernel refuses a per-cell system
    before it checks its arguments, so bad detectors, omega and m_max still
    give the refusal naming the card."""
    pr = pair('rz', 'msr_2g_flowing', 'channel')
    terms = (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),)
    shapes = [modal.disk_channel(40.0, 30.0, 3.0)]
    for dets, om, mm in (('bad', (0.5,), 2), (det_set(2)[:2], (-1.0,), 2),
                         (det_set(2)[:2], (0.5,), -3), ('bad', (-1.0,), -3)):
        with pytest.raises(ValueError, match=f'{CARD} R4b1'):
            fv2d.rz_propagating_kernel(pr.c, dets, terms, shapes, om, m_max=mm, u_p=20.0)


def test_b15_cell_media_rules():
    """The cell-media input rules: unknown and missing keys, shapes (no
    broadcast, no transposed scatter), signs, real values, chi_prompt
    required for G >= 2 and a spectrum per cell (|sum - 1| <= 1e-12,
    nonnegative), G = 1 chi exactly 1; precursors required."""
    grid = fv2d.grid_xz(30.0, 40.0, 3, 4)
    pre = [dict(beta=0.0065, **{'lambda': 0.08})]
    pre2 = [dict(beta=[0.0065, 0.0065], chi=[1.0, 0.0], **{'lambda': 0.08})]
    kw = dict(verified_band_rad_s=BAND, nu_scale=1.0)

    def bad(cells, match, p=pre):
        # each refusal for its own reason (REV-5c11e87-02)
        with pytest.raises(ValueError, match=match):
            fv2d.system_2d(grid, 20.0, 'open', None, p, cells=cells, **kw)

    ok = _min_cells()
    fv2d.system_2d(grid, 20.0, 'open', None, pre, cells=ok, **kw)
    bad(dict(ok, u=np.ones((1, 3, 4))), r"unknown key\(s\) \['u'\].*salt speed is the profile")
    bad({k: v for k, v in ok.items() if k != 'v'}, r"missing key\(s\) \['v'\]")
    bad(dict(ok, D=np.ones((1, 4, 3))), r'cells D must have shape .*got \(1, 4, 3\)')
    bad(dict(ok, D=np.ones((3, 4))), r'cells D must have shape .*got \(3, 4\)')
    bad(dict(ok, sigma_a=np.full((1, 3, 4), -1e-3)), 'cells sigma_a must be finite and nonnegative')
    bad(dict(ok, D=np.zeros((1, 3, 4))), 'cells D must be finite and positive')
    bad(dict(ok, v=np.full((1, 3, 4), np.nan)), 'cells v must be finite and positive')
    bad(dict(ok, sigma_a=np.full((1, 3, 4), 1e-2+0j)), 'cells sigma_a must be a real array')
    bad(dict(ok, chi_prompt=np.full((1, 3, 4), 0.5)), r'chi_prompt of a cell = \[0\.5\] is invalid')
    bad(dict(ok, scatter=np.zeros((1, 1, 4, 3))),
        r'cells scatter must have shape .*got \(1, 1, 4, 3\)')
    bad([1, 2, 3], 'cells must be a dict of per-cell arrays')
    with pytest.raises(ValueError, match='precursors must be a list'):
        fv2d.system_2d(grid, 20.0, 'open', None, None, cells=ok, **kw)
    two = {k: np.concatenate([v, v]) for k, v in ok.items()}
    bad(two, 'chi_prompt is required for G = 2', pre2)  # no chi_prompt for G = 2
    chi = np.zeros((2, 3, 4))
    chi[0] = 1.0
    fv2d.system_2d(grid, 20.0, 'open', None, pre2, cells=dict(two, chi_prompt=chi), **kw)
    c1 = chi.copy()
    c1[0, 1, 2] = 1.0+1e-9                               # one cell not a spectrum
    bad(dict(two, chi_prompt=c1), r'chi_prompt of a cell = \[1\.000000001, 0\.0\] is invalid', pre2)
    c2 = chi.copy()
    c2[0, 2, 3], c2[1, 2, 3] = 1.2, -0.2                 # negative entry
    bad(dict(two, chi_prompt=c2), r'chi_prompt of a cell = \[1\.2, -0\.2\] is invalid', pre2)
    bad(dict(two, chi_prompt=chi, scatter=np.zeros((2, 2, 4, 3))),
        r'cells scatter must have shape .*got \(2, 2, 4, 3\)', pre2)
    bad(dict(two, chi_prompt=chi, scatter=np.full((2, 2, 3, 4), -1e-3)),
        'cells scatter must be finite and nonnegative', pre2)
    with pytest.raises(ValueError, match=r"unknown key\(s\) \['extra'\]"):
        fv2d.system_2d(grid, 20.0, 'open', None, pre2,
                       cells=dict(two, chi_prompt=chi, scatter=np.zeros((2, 2, 3, 4)),
                                  extra=np.zeros((2, 3, 4))), **kw)


def test_b15_relative_term_rules():
    """A relative term is refused only when its coefficient is 0 in every
    cell of the system (M14): relative fission of a group without
    fission anywhere, relative removal of a zero scatter entry."""
    spec = spec_graded('xz', 'open')
    cl = {k: v.copy() for k, v in spec['cells'].items()}
    cl['nu_sigma_f'][0] = 0.0
    cl['scatter'][0, 1] = 0.0
    s2 = spec_system(dict(spec, cells=cl))
    tr = modal.transverse_uniform()
    for t in (ns.Term('fission', ns.uniform(), 0, 'relative', 1.0),
              noise_field.RemovalTerm(0, 1, 'relative', 1.0)):
        with pytest.raises(ValueError):
            fv2d.forcing(s2, [modal.Source('x', tr, (t,))], 0.3)
    fv2d.forcing(s2, [modal.Source('x', tr, (ns.Term('fission', ns.uniform(), 1,
                                                     'relative', 1.0),))], 0.3)
    fv2d.forcing(s2, [modal.Source('x', tr, (ns.Term('fission', ns.uniform(), 0,
                                                     '1/cm', 1.0),))], 0.3)
