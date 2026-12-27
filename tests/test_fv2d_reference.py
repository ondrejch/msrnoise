"""The two-dimensional solver against one-dimensional limits.

On a uniform rectangle the discrete transverse operator has exact sine modes,
so the whole two-dimensional problem is a finite sum of the dense axial
problems of ``dense_slab``: equality to roundoff, here 1e-9 of the largest
value because a critical system near its pole amplifies it. On the cylinder the
radial modes are Bessel functions and the error is second order in the ring
width. Columns with different speeds are compared with a dense matrix written
here.
"""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import eigvals
from scipy.special import jn_zeros, jnp_zeros, jv

import dense_slab as ds
from msrnoise import fv2d, modal, noise_field, noise_sim

RTOL = 1e-9
W, H, NX, NZ = 40.0, 50.0, 6, 9
LOOP, BACK = 5.0, 0.7
BAND = dict(verified_band_rad_s=(0.1, 1e3))
FZ = ('zero_flux', 'reflecting')
DZ = np.full(NZ, H/NZ)
X = (np.arange(NX)+0.5)*W/NX


def fission_scale(data, matrix):
    """The factor on production that makes a dense steady matrix singular
    (the inverse of the largest eigenvalue)."""
    loss = matrix(replace(data, nsf=0*data.nsf)).real
    births = loss-matrix(data).real
    val = eigvals(births, loss)
    return 1/np.max(val[np.isfinite(val)].real)


def sine_mode(p):
    """Mode p of the discrete Laplacian with half-cell zero-flux faces, unit
    norm over the width, and its buckling."""
    h = W/NX
    shape = np.sin(p*np.pi*X/W)
    return shape/np.sqrt(h*np.sum(shape**2)), 4/h**2*np.sin(p*np.pi*h/W/2)**2


def axial(data, p, omega):
    buckling = sine_mode(p)[1]
    return ds.fv_matrix(replace(data, sa=data.sa+data.D*buckling), DZ, omega, LOOP, BACK, FZ)


@pytest.fixture(scope='module', params=[1, 2])
def plane(request):
    """A uniform rectangle with channel return, and its critical data."""
    base = ds.one_group() if request.param == 1 else ds.two_groups()
    system = fv2d.system_2d(fv2d.grid_xz(W, H, NX, NZ), base.u, 'channel', base.medium(),
                            base.precursors(), loop_time_s=LOOP, return_fraction=BACK, faces_z=FZ,
                            **BAND)
    s = fission_scale(base, lambda d: axial(d, 1, 0.0))
    return system, replace(base, nsf=s*base.nsf), s


def static_axial(data, p=1):
    vec = np.linalg.svd(axial(data, p, 0.0))[2][-1].conj().real
    return vec*np.sign(vec[0])


def test_uniform_rectangle_is_a_sum_of_axial_problems(plane):
    system, d, s = plane
    G, C = d.G, d.C
    assert system.nu_scale == pytest.approx(s, rel=1e-10)
    vec = static_axial(d).reshape(G+C, NZ)
    shape = sine_mode(1)[0]
    vec = vec/(np.sum(d.nsf[:, None]*vec[:G])*DZ[0]*np.sum(shape)*W/NX)
    phi0, c0 = shape[None, :, None]*vec[:G, None], shape[None, :, None]*vec[G:, None]
    assert ds.relative_difference(system.phi0, phi0) < RTOL
    assert ds.relative_difference(system.c0, c0) < RTOL
    assert fv2d.eigen_residual(system) < 1e-13
    # kernel: a window absorber and a point source of neutrons
    g = G-1
    sources = [modal.Source('a', modal.transverse_window(0.0, 10.0),
                            (noise_sim.Term('absorption', groups=g),)),
               modal.external_source('q', modal.transverse_point(X[4]), groups=0, z0_cm=30.0)]
    weight = 0 if G == 1 else (0.5, 1.0)
    detectors = [modal.InCoreDetector('p', modal.transverse_point(X[2]), 'point', z_cm=20.0,
                                      groups=weight),
                 modal.InCoreDetector('mean', modal.transverse_uniform(), 'uniform',
                                      groups=weight, normalization='own'),
                 modal.PatchDetector('wall', 'right', 0.0, 25.0, groups=weight,
                                     electronics=dict(gain=2.0, delay_s=0.1))]
    group = np.array([1.0] if G == 1 else [0.5, 1.0])
    cover = np.clip(10.0-np.arange(NX)*W/NX, 0, W/NX)/(W/NX)
    ov = np.clip(25.0-np.arange(NZ)*DZ[0], 0, DZ[0])
    f0 = np.zeros((G, NX, NZ))
    f0[g] = -d.sa[g]*cover[:, None]*phi0[g]
    f1 = np.zeros((G, NX, NZ))
    f1[0, 4, 5] = NX/W*NZ/H
    w = 1.7
    field = np.zeros((2, G, NX, NZ), dtype=complex)
    for p in range(1, NX+1):
        shape = sine_mode(p)[0]
        A = axial(d, p, w)
        for i, f in enumerate((f0, f1)):
            b = np.concatenate([(np.einsum('i,gik->gk', shape, f)*W/NX).ravel(), np.zeros(C*NZ)])
            field[i] += shape[None, :, None]*np.linalg.solve(A, b)[:G*NZ].reshape(G, 1, NZ)
    want = np.empty((3, 2), dtype=complex)
    want[0] = np.einsum('g,sg->s', group, field[:, :, 2, 3])
    want[1] = np.einsum('g,sgik->s', group, field)/np.einsum('g,gik->', group, phi0)
    want[2] = 2*np.exp(-0.1j*w)*np.einsum('g,sgk,k->s', group*2*d.D/(W/NX), field[:, :, -1], ov)
    for method in ('adjoint', 'forward'):
        got = fv2d.kernel(system, sources, detectors, [w], method=method)['K'][0]
        for j in range(3):
            assert ds.relative_difference(got[j], want[j]) < RTOL
    assert np.allclose(fv2d.static_readings(system, detectors[2:]),
                       np.einsum('g,gk,k->', group*2*d.D/(W/NX), phi0[:, -1], ov), rtol=RTOL)
    assert ds.relative_difference(fv2d.face_current(system, 'left'),
                                  2*d.D[:, None]*phi0[:, 0]*NX/W) < RTOL


def test_reflected_width_is_the_slab_itself():
    """Mirror faces and an x-independent source: every column is the slab."""
    d = ds.two_groups()
    grid = fv2d.grid_xz(W, x_edges=[0.0, 7.0, 25.0, W], z_mesh=fv2d.slab_1d(H, NZ))
    system = fv2d.system_2d(grid, d.u, 'mixed', d.medium(), d.precursors(), loop_time_s=LOOP,
                            return_fraction=BACK, faces_x=('reflecting', 'reflecting'),
                            faces_z=FZ, **BAND)
    s = fission_scale(d, lambda e: ds.fv_matrix(e, DZ, 0.0, LOOP, BACK, FZ))
    assert system.nu_scale == pytest.approx(s, rel=1e-10)
    A = ds.fv_matrix(replace(d, nsf=s*d.nsf), DZ, 0.8, LOOP, BACK, FZ)
    b = np.random.default_rng(2).normal(size=4*NZ)
    b[2*NZ] += 0.3*d.u/DZ[0]        # an inlet concentration of family 1
    src = b.copy()
    src[2*NZ] -= 0.3*d.u/DZ[0]
    src = np.repeat(src.reshape(4, 1, NZ), 3, axis=1)
    inlet = np.array([[0.3]*3, [0.0]*3])
    out = fv2d.solve(system, 0.8, source_n=src[:2], source_c=src[2:], source_inlet=inlet)
    want = np.linalg.solve(A, b).reshape(4, 1, NZ)
    assert ds.relative_difference(out['phi'], np.repeat(want[:2], 3, axis=1)) < RTOL
    assert ds.relative_difference(out['c'], np.repeat(want[2:], 3, axis=1)) < RTOL


# ------------------------------------------------------- columns of different speed

SPEED = np.array([12.0, 30.0, 21.0])
EDGES = np.array([0.0, 8.0, 21.0, 30.0])


def inlet_gain(kind, d, omega, plenum=None):
    """(own share, mixed share) of the outlet that reaches the inlet."""
    a = d.lam+1j*omega
    if kind == 'mixed':
        return 0*a, BACK*np.exp(-a*LOOP)
    f, tb, tm = plenum['f_b'], plenum['tau_b'], plenum['tau_m']
    return BACK*np.exp(-a*LOOP)*f*np.exp(-a*tb), BACK*np.exp(-a*LOOP)*(1-f)/(1+a*tm)


def columns_matrix(d, omega, speeds, own, mixed):
    """Dense matrix over (field, column, axial cell): the axial matrix of each
    column with an open inlet, transverse leakage, and the returned salt."""
    nx, F = 3, d.G+d.C
    dx = np.diff(EDGES)
    A = np.zeros((F, nx, NZ, F, nx, NZ), dtype=complex)
    share = speeds*dx/np.sum(speeds*dx)
    for i in range(nx):
        A[:, i, :, :, i, :] = ds.fv_matrix(replace(d, u=speeds[i]), DZ, omega, None, 1.0,
                                           FZ).reshape(F, NZ, F, NZ)
        for k in range(NZ):
            for g in range(d.G):
                for j in (i-1, i+1):
                    if 0 <= j < nx:
                        c = 2*d.D[g]/(dx[i]+dx[j])/dx[i]
                        A[g, i, k, g, i, k] += c
                        A[g, i, k, g, j, k] -= c
                    else:
                        A[g, i, k, g, i, k] += 2*d.D[g]/dx[i]**2
        for f in range(d.C):
            for j in range(nx):
                gain = mixed[f]*share[j]+(own[f] if i == j else 0)
                A[d.G+f, i, 0, d.G+f, j, NZ-1] -= speeds[i]/DZ[0]*gain
    n = F*nx*NZ
    return A.reshape(n, n)


@pytest.mark.parametrize('kind', ['mixed', 'plenum'])
def test_columns_of_different_speed(kind):
    d = ds.two_groups()
    plenum = dict(f_b=0.3, tau_b=1.5, tau_m=2.5) if kind == 'plenum' else None
    grid = fv2d.grid_xz(EDGES[-1], x_edges=EDGES, z_mesh=fv2d.slab_1d(H, NZ))
    kw = dict(loop_time_s=LOOP, return_fraction=BACK, faces_z=FZ, plenum=plenum, **BAND)
    system = fv2d.system_2d(grid, SPEED, kind, d.medium(), d.precursors(), **kw)
    s = fission_scale(d, lambda e: columns_matrix(e, 0.0, SPEED, *inlet_gain(kind, e, 0.0,
                                                                            plenum)))
    assert system.nu_scale == pytest.approx(s, rel=1e-10)
    share = SPEED*np.diff(EDGES)
    assert np.allclose(fv2d.mixed_weights(grid, SPEED), share/share.sum(), rtol=1e-14)
    e, w = replace(d, nsf=s*d.nsf), 2.2
    A = columns_matrix(e, w, SPEED, *inlet_gain(kind, e, w, plenum))
    b = np.random.default_rng(5).normal(size=(4, 3, NZ))
    out = fv2d.solve(system, w, source_n=b[:2], source_c=b[2:])
    want = np.linalg.solve(A, b.ravel()).reshape(4, 3, NZ)
    assert ds.relative_difference(out['phi'], want[:2]) < RTOL
    assert ds.relative_difference(out['c'], want[2:]) < RTOL
    # importance: the transposed solve
    det = modal.InCoreDetector('p', modal.transverse_point(12.0), 'point', z_cm=20.0,
                               groups=(0.5, 1.0))
    r = np.zeros((4, 3, NZ))
    r[:2, 1, 3] = 0.5, 1.0
    y = np.linalg.solve(A.T, r.ravel()).reshape(1, 4, 3, NZ)
    got = fv2d.importance(system, [det], w)
    assert ds.relative_difference(got['neutron'], y[:, :2]) < RTOL
    assert ds.relative_difference(got['precursor'], y[:, 2:]) < RTOL
    if kind == 'mixed':     # the derivative of the matrix in the speed of one column
        step = np.array([0.0, 0.5, 0.0])
        x = np.random.default_rng(6).normal(size=(4, 3, NZ))
        # the flow shares change with the speed too: compare with a small step
        up, down = (columns_matrix(e, w, SPEED+q*1e-3*step, *inlet_gain(kind, e, w))
                    for q in (1, -1))
        want = ((up-down)/1e-3@x.ravel()).reshape(4, 3, NZ)
        got = fv2d.block_velocity_derivative(system, w, [1])@system.pack(x[:2], x[2:])
        phi, c = system.unpack(got)
        assert ds.relative_difference(np.concatenate([phi, c]), want) < 1e-6


def test_field_spectra_over_columns():
    """White and carried void fields in two columns, by the dense inverse."""
    d = ds.two_groups()
    grid = fv2d.grid_xz(EDGES[-1], x_edges=EDGES, z_mesh=fv2d.slab_1d(H, NZ))
    system = fv2d.system_2d(grid, SPEED, 'mixed', d.medium(), d.precursors(), loop_time_s=LOOP,
                            return_fraction=BACK, faces_z=FZ, **BAND)
    e, w = replace(d, nsf=system.nu_scale*d.nsf), 2.2
    A = columns_matrix(e, w, SPEED, *inlet_gain('mixed', e, w))
    dets = [modal.InCoreDetector('p', modal.transverse_point(12.0), 'point', z_cm=20.0, groups=1),
            modal.PatchDetector('l', 'left', 0.0, H, groups=0)]
    r = np.zeros((2, 4, 3, NZ))
    r[0, 1, 1, 3] = 1.0
    r[1, 0, 0, :] = 2*d.D[0]/8.0*DZ[0]
    y = np.linalg.solve(A.T, r.reshape(2, -1).T).T.reshape(2, 4, 3, NZ)
    phi = system.phi0
    b = np.zeros((4, 3, NZ))        # one unit of void: minus every salt cross section
    for h in range(2):
        b[h] += (e.sa[h]+e.scatter[1-h, h])*phi[h]
        b[1-h] -= e.scatter[1-h, h]*phi[h]
        for g in range(2):
            b[g] -= e.chi_p[g]*(1-e.beta[:, h].sum())*e.nsf[h]*phi[h]
        for f in range(2):
            b[2+f] -= e.beta[f, h]*e.nsf[h]*phi[h]
    K = np.einsum('dfik,fik->dik', y, b)
    terms = fv2d.void_terms(system)
    got = fv2d.element_kernel(system, dets, terms, w)
    for j in range(2):
        assert ds.relative_difference(got[j], K[j]) < RTOL
    part = np.array([1.0, 0.5, 0.0])        # a window over the first column and a half
    window = modal.transverse_window(0.0, 14.5)
    res = fv2d.field_csd(system, dets, terms, window, fv2d.local_white(system, window, 0.2), [w])
    volume = np.diff(EDGES)[:, None]*DZ[0]
    want = np.einsum('aik,bik,i->ab', K, K.conj(), 0.2*part/volume[:, 0])
    assert ds.relative_difference(res['S_y'][0], want) < RTOL
    z = (np.arange(NZ)+0.5)*DZ[0]
    wave = np.exp(-1j*w*z/SPEED[:, None])*np.sinc(w*DZ[0]/SPEED[:, None]/2/np.pi)
    res = fv2d.field_csd(system, dets, terms, window, fv2d.propagating(system, window, 0.2), [w])
    m = np.einsum('dik,ik,i->d', K, wave, part)
    assert ds.relative_difference(res['S_y'][0], 0.2*np.outer(m, m.conj())) < RTOL
    # columns with partly coherent amplitudes
    F = np.array([[1.0, 0.0], [0.6, 0.8j]])
    res = fv2d.column_field_csd(system, dets, terms, [0, 2], F, [w])
    m = np.einsum('dik,ik,iq->dq', K[:, [0, 2]], wave[[0, 2]], F)
    assert ds.relative_difference(res['S_y'][0], m@m.conj().T) < RTOL
    assert np.allclose(res['column_coherence'][0], [[1, 0.36], [0.36, 1]], atol=1e-12)


# ------------------------------------------------------------------------- cylinder

RADIUS = 30.0


def cylinder(nr, d, inlet='channel', nz=NZ, **kw):
    return fv2d.system_2d(fv2d.grid_rz(RADIUS, H, nr, nz), d.u, inlet, d.medium(), d.precursors(),
                          loop_time_s=LOOP, return_fraction=BACK, faces_z=FZ, **BAND, **kw)


def test_cylinder_approaches_bessel_modes_at_second_order():
    """Criticality at order 0, and the response of orders 0 to 2 to a source
    of the shape J_m(j r/R), which is that shape times an axial solution."""
    d, w = ds.one_group(), 1.1
    j01 = jn_zeros(0, 1)[0]
    raised = replace(d, sa=d.sa+d.D*(j01/RADIUS)**2)
    s = fission_scale(raised, lambda e: ds.fv_matrix(e, DZ, 0.0, LOOP, BACK, FZ))
    err_s, err = [], []
    axial_source = np.linspace(1.0, 2.0, NZ)
    for nr in (12, 24):
        err_s.append(cylinder(nr, d).nu_scale/s-1)
        system = cylinder(nr, d, nu_scale=0.6)      # far from the critical pole
        r = (np.arange(nr)+0.5)*RADIUS/nr
        row = []
        for m in (0, 1, 2):
            j = jn_zeros(m, 2)[1]
            shape = jv(m, j*r/RADIUS)
            e = replace(d, sa=d.sa+d.D*(j/RADIUS)**2, nsf=0.6*d.nsf)
            want = np.linalg.solve(ds.fv_matrix(e, DZ, w, LOOP, BACK, FZ),
                                   np.concatenate([axial_source, np.zeros(2*NZ)]))[:NZ]
            out = fv2d.solve(system, w, source_n=(shape[:, None]*axial_source)[None], order=m)
            row.append(ds.relative_difference(out['phi'][0], np.outer(shape, want)))
        err.append(row)
    err = np.array(err)
    assert abs(err_s[1]) < 1e-3 and 3.5 < err_s[0]/err_s[1] < 4.5
    assert np.all(err[1] < 0.03) and np.all((3.0 < err[0]/err[1]) & (err[0]/err[1] < 5.0))


def test_cylinder_kernels_against_the_modal_sum():
    """Sources and detectors off the axis: the sum over azimuthal orders and
    the sum over Bessel modes are two methods for the same readings. The two
    states are critical on the mesh and in the continuum, so the axial mesh is
    fine and the frequencies are away from the pole."""
    d = ds.one_group()
    nz = 80
    system = cylinder(24, d, nz=nz)
    disk = modal.disk_system(RADIUS, fv2d.slab_1d(H, nz), d.medium(), d.precursors(), LOOP, BACK,
                             left=FZ[0], right=FZ[1], **BAND)
    shape = modal.disk_channel(14.0, 40.0, 5.0)
    terms = [noise_sim.Term('absorption')]
    sources = [modal.DiskSource('void', shape, tuple(terms))]
    dets = [modal.DiskPatchDetector('patch', 30.0, 40.0, 10.0, 40.0),
            modal.DiskInCoreDetector('core', 9.375, 200.0, 5.0, 30.0),
            modal.DiskStandoffDetector('far', -60.0, 25.0, 10.0)]
    w = np.array([20.0, 200.0])
    got = fv2d.rz_kernel(system, sources, dets, w, m_max=8, checkpoints=[3, 8])
    # modal states have unit production along the axis only: the rest is the
    # integral of the first mode over the disk, 2 sqrt(pi) R/j
    unit = 2*np.sqrt(np.pi)*RADIUS/jn_zeros(0, 1)[0]
    want = modal.disk_kernel(disk, sources, dets, w, n_modes=80)['K']/unit
    for j in range(3):
        assert ds.relative_difference(got['K'][:, j], want[:, j]) < 0.01
    assert np.array_equal(got['K_checkpoints'][1], got['K'])
    y = fv2d.rz_static_readings(system, dets)
    assert np.allclose(y, modal.disk_static_readings(disk, dets)/unit, rtol=5e-3)
    # carried void: the element kernel times the wave
    E = fv2d.rz_element_kernels(system, dets, terms, [shape], w, m_max=5)['E']
    m = fv2d.rz_propagating_kernel(system, dets, terms, [shape], w, m_max=5, u_p=[25.0])['K']
    z = (np.arange(nz)+0.5)*H/nz
    k = w/25.0
    wave = np.exp(-1j*k[:, None]*z)*np.sinc(k*H/nz/2/np.pi)[:, None]
    assert ds.relative_difference(m[:, :, 0], np.einsum('fdk,fk->fd', E[:, :, 0], wave)) < 1e-11


def test_recirculation_conserves_salt_and_precursors():
    """The added flow is free of divergence, moves no net precursors, and
    leaves an even concentration unchanged."""
    d, nr = ds.one_group(), 7
    r, z = np.linspace(0, RADIUS, nr+1), np.linspace(0, H, NZ+1)
    psi = 15000.0*(r/RADIUS)[:, None]**2*(1-(r/RADIUS)[:, None]**2)*np.sin(np.pi*z/H)
    psi[[0, -1]] = 0.0
    psi[:, [0, -1]] = 0.0
    system = cylinder(nr, d, recirculation=psi)
    flows = fv2d.face_flows(system)
    V = (r[1:]**2-r[:-1]**2)/2
    assert np.allclose(flows['w_z'], d.u+np.diff(psi, axis=0)/V[:, None], rtol=1e-12)
    assert np.allclose(flows['q_r'], -np.diff(psi, axis=1)[1:-1], atol=1e-9)
    assert np.min(flows['w_z']) < 0 < np.max(flows['w_z'])
    assert np.max(np.abs(flows['divergence'])) < 1e-9
    add = fv2d.recirculation_block(system)
    even = add@system.pack(np.zeros((1, nr, NZ)), np.ones((2, nr, NZ)))
    top = np.max(np.abs(add.toarray()))
    assert np.max(np.abs(even)) < 1e-12*top
    volume = system.pack(np.zeros((1, nr, NZ)), np.broadcast_to(V[:, None], (2, nr, NZ)).copy())
    assert np.max(np.abs(volume@add)) < 1e-12*top*V.max()
    # and it changes the critical production
    assert abs(system.nu_scale/cylinder(nr, d).nu_scale-1) > 1e-6


def test_precursor_diffusion_has_bessel_eigenvalues():
    """-div(D_C grad C) of J_m(j' r/R) cos(pi z/H), without flux at any wall:
    D_C (j'^2/R^2 + pi^2/H^2) times the function, to second order."""
    d, D_C, err = ds.one_group(), 3.0, []
    for n in (12, 24):
        grid = fv2d.grid_rz(RADIUS, H, n, n)
        system = fv2d.system_2d(grid, d.u, 'open', d.medium(), d.precursors(),
                                precursor_diffusion=D_C, **BAND)
        r, z = grid.x_mesh.cell_centers, grid.z_mesh.cell_centers
        row = []
        for m in (0, 1):
            root = jnp_zeros(m, 1)[0]
            c = jv(m, root*r/RADIUS)[:, None]*np.cos(np.pi*z/H)
            state = system.pack(np.zeros((1, n, n)), np.array([c, 0*c]))
            _, out = system.unpack(fv2d.recirculation_block(system, order=m)@state)
            row.append(ds.relative_difference(
                out[0]*(r[:, None]**m), c*D_C*((root/RADIUS)**2+(np.pi/H)**2)*(r[:, None]**m)))
        err.append(row)
    err = np.array(err)
    assert np.all(err[1] < 0.03) and np.all(err[0]/err[1] > 3.0)


def test_rings_of_different_media_reduce_to_the_uniform_core():
    """Two rings with the same constants, given cell by cell, and a separate
    axial diffusion coefficient equal to the radial one."""
    d, w = ds.two_groups(), 1.0
    grid = fv2d.grid_rz(RADIUS, H, 6, NZ)
    ring = {k: v for k, v in d.medium().items() if k != 'u'}
    cells = fv2d.ring_cells(grid, [0.0, 15.0, RADIUS], [ring, ring])
    cells['D_z'] = cells['D'].copy()
    profile = fv2d.ring_profile(grid, [0.0, 15.0, RADIUS], [20.0, 20.0])
    kw = dict(loop_time_s=LOOP, return_fraction=BACK, faces_z=FZ, **BAND)
    one = fv2d.system_2d(grid, d.u, 'mixed', d.medium(), d.precursors(), **kw)
    two = fv2d.system_2d(grid, profile, 'mixed', None, d.precursors(), cells=cells, **kw)
    assert two.nu_scale == pytest.approx(one.nu_scale, rel=1e-11)
    A, B = one.block(w).toarray(), two.block(w).toarray()
    assert np.max(np.abs(A-B)) < 1e-10*np.max(np.abs(A))
    # a scattering increment in one cell, by the difference of two systems
    more = {k: v.copy() for k, v in cells.items()}
    more['scatter'][1, 0, 2, 3] += 1e-3
    changed = fv2d.system_2d(grid, profile, 'mixed', None, d.precursors(), cells=more,
                             nu_scale=1.0, **kw)
    step = np.zeros((2, 2, 6, NZ))
    step[1, 0, 2, 3] = 1e-3
    dA, dF = fv2d.increment_blocks(two, dict(scatter=step))
    want = (changed.removal_block()-two.removal_block()).toarray()
    assert np.max(np.abs(dA.toarray()-want)) < 1e-14 and dF.nnz == 0
    assert np.max(np.abs(want)) == pytest.approx(1e-3, rel=1e-9)
    with pytest.raises(ValueError):
        noise_field.importance(two, [], w)
