"""Card TASK-20261201-01 R4a2f: the cells outside the thermal window of
feedback.ThermalModel (``window_cm``), deposited in the end nodes' salt
only, with no graphite outside the window (OQ-14 (a); D2 as amended).

References are the test author's: the jump reference R-J of
``tests/cell_feedback_ref.py`` (``jump_closed_loop``: one thermal node per
window cell and an algebraic outlet T_out, no node map for the attached
cells, solved in extended precision), the per-node energy rows of D3
evaluated on the kernel's own states with the per-cell production computed
here, central differences of surrogate.lambda_mode k with the test's own
mask, and an export of the base commit run in a child process.

* CF-0  defaults bit for bit against the base 667c0b74 (``git archive``,
        computed at test time in two children of this interpreter, as
        test_noise_sim_cells.test_ca10): the heat option with no window
        and with the window (0, L) on tN1 (64 cells), its broadcast
        CellSystem and TS-1-F (kernel routes A and B, thermal_block,
        augmented_block, thermal_omega_res, reactivity_coefficients).
* CF-7  locality: with the window (12.5, 75) on the same systems the
        entries of augmented_block's coupling, B_T and T that involve only
        window cells and nodes 1 to n_T - 2 equal the base's within 1e-15
        relative, entry by entry (bitwise printed).
* CF-1  mesh convergence at power with nonzero alpha_g on tN1, window
        (12.5, 75), n = 64..1024, nodes 'cells' and 1, r_T 0, 0.5, 1, the
        NoiseSystem and its broadcast CellSystem: d_K(512) <= 2e-3, d_F(512)
        <= 5e-3, d_K(n) <= 0.75 d_K(n/2), CellSystem against NoiseSystem
        within 1e-12. (R4a2's attachment fails (ii): its d grows.)
* CF-2  the same on S10 (P6d CASMO-2 set, m = 8..64; opt-in
        MSRNOISE_R4A2F_RECORD=1, a c02 job; skips without the set).
* CF-3  the kernel against R-J within 1/n_w (K and F), n = 64, 128, 256.
* CF-1, CF-3 on one-sided windows (REV-4edb3af-01): (0, 75) (cells attached
        above only) and (12.5, 100) (below only), r_T 0.5.
* CF-4  energy with nonzero alpha (CA2-3 re-run): the storage-inclusive
        balance and each node's salt and graphite rows within 1e-10 of
        their largest term, on TS-1-F and tN1, nodes 'cells' and edges, a
        whole-slab fission mode and the rod, omega 1e-8, 1e-2, 1 rad/s.
        Route A at every omega; route B at 1e-2 and 1 rad/s (owner ruling
        2026-12-01, "Route A near DC": at 1e-8 rad/s route B is reported
        with its backward error, not judged).
* CF-5  reactivity: salt alpha_s (within 1e-8; alpha_s/(1 - alpha_s^2)
        within 1e-9 on tN1, 1e-8 on S10), graphite within 1e-7 of the test's
        own masked central difference and strictly between alpha_g and 0,
        on tN1 (n = 64) and S10 (m = 8; skips without the P6d set).
"""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cell_feedback_ref as X
import feedback_exact as fx
import test_noise_sim_cells as C
from msrnoise import feedback as fb
from msrnoise import noise_sim as ns
from msrnoise import surrogate as sg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPS = X.EPS
CARD = 'TASK-20261201-01 R4a2f'
RECORD_ENV = 'MSRNOISE_R4A2F_RECORD'

# CF-1's model (card): tN1, window (12.5, 75) cm
P0, MF, MG, HA, GAM = 8.0e+6, 2.0e+6, 6.444e+6, 3.6e+4, 0.934
U_H, TAU_H = 25.0, 3.25
WIN = (12.5, 75.0)
ALPHA = (-8.712e-5, -6.66e-5)
OMEGAS = (1.5e-3, 1e-2, 1e-1)
MESHES = (64, 128, 256, 512, 1024)
R_TS = (0.0, 0.5, 1.0)
NODES = ('cells', 1)


def thermal(*, P=P0, r_T=0.5, nodes='cells', window=WIN, u_h=U_H, tau_h=TAU_H):
    kw = dict(heat_speed_cm_s=u_h, heat_loop_time_s=tau_h)
    if window is not None:
        kw['window_cm'] = window
    return fb.ThermalModel(power_W=P, salt_heat_capacity_J_per_K=MF,
                           graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                           salt_power_fraction=GAM, loop_return_fraction_T=r_T, nodes=nodes, **kw)


def model(th, alpha=ALPHA) -> fb.FeedbackModel:
    return fb.FeedbackModel(th, fb.ProductionChannels(*alpha))


def rod(window=WIN):
    return ns.absorption_mode('rod', shape=ns.window(*window))


DET = (ns.Detector('d', groups=0),)


@functools.lru_cache(maxsize=None)
def tn1(n: int, cells: bool):
    s = fx.flowing_fixture('tN1', n)
    return C.broadcast_cells(s) if cells else s


@functools.lru_cache(maxsize=None)
def k_power(n: int, cells: bool, r_T: float, nodes, P: float, window=WIN) -> np.ndarray:
    """The kernel power of the rod on the window (F,) on tN1 (route A)."""
    k = fb.kernel(tn1(n, cells), model(thermal(P=P, r_T=r_T, nodes=nodes, window=window)),
                  [rod(window)], DET, OMEGAS)
    return np.asarray(k['power'][:, 0])


def rel_d(fine, coarse) -> np.ndarray:
    """d_X = |X(2n) - X(n)|/|X(2n)| per omega."""
    return np.abs(fine-coarse)/np.abs(fine)


# ===========================================================================
# CF-1: mesh convergence at power on tN1
# ===========================================================================

def test_cf1_omegas_below_thermal_resolution():
    """Each judged omega is below thermal_omega_res at n = 64 with nodes
    'cells' (node length 1.5625 cm, window 62.5 cm); with nodes = 1 D7 does
    not apply (one lumped node: thermal_omega_res is None)."""
    res = fb.thermal_omega_res(tn1(64, False), model(thermal(nodes='cells')))
    assert max(OMEGAS) < res['omega_T_rad_s']
    assert res['omega_T_rad_s'] == pytest.approx(np.sqrt(2*2e-2*U_H**2/(100/64*62.5)),
                                                 rel=1e-15)
    assert fb.thermal_omega_res(tn1(64, False), model(thermal(nodes=1))) is None


@pytest.mark.parametrize('nodes', NODES, ids=['cells', 'one'])
@pytest.mark.parametrize('r_T', R_TS)
def test_cf1_mesh_convergence_tn1(r_T, nodes):
    """(i) d_K(512) <= 2e-3 and d_F(512) <= 5e-3; (ii) d_K(n) <= 0.75
    d_K(n/2) for n = 128, 256, 512; every omega, on the NoiseSystem and the
    broadcast CellSystem (which agree within 1e-12, CF-1 (iii))."""
    for cells in (False, True):
        K = {n: k_power(n, cells, r_T, nodes, P0) for n in MESHES}
        K0 = {n: k_power(n, cells, r_T, nodes, 0.0) for n in MESHES}
        F = {n: 1.0/K[n]-1.0/K0[n] for n in MESHES}
        dK = {n: rel_d(K[2*n], K[n]) for n in MESHES[:-1]}
        dF = {n: rel_d(F[2*n], F[n]) for n in MESHES[:-1]}
        print(f'cells={cells} r_T={r_T} nodes={nodes}: d_K '
              + ' '.join(f'{n}:{dK[n].max():.3e}' for n in dK)
              + ' d_F ' + ' '.join(f'{n}:{dF[n].max():.3e}' for n in dF))
        assert np.all(dK[512] <= 2e-3), dK[512]
        assert np.all(dF[512] <= 5e-3), dF[512]
        for n in (128, 256, 512):
            assert np.all(dK[n] <= 0.75*dK[n//2]), (n, dK[n], dK[n//2])


@pytest.mark.parametrize('nodes', NODES, ids=['cells', 'one'])
def test_cf1_cell_system_equals_noise_system(nodes):
    """CF-1 (iii): the broadcast CellSystem against the NoiseSystem within
    1e-12 relative at every n, r_T, P (bitwise printed)."""
    worst, bitwise = 0.0, True
    for n in MESHES:
        for r_T in R_TS:
            for P in (P0, 0.0):
                a, b = k_power(n, True, r_T, nodes, P), k_power(n, False, r_T, nodes, P)
                worst = max(worst, C.rel(a, b))
                bitwise = bitwise and np.array_equal(a, b)
    print(f'nodes={nodes}: CellSystem vs NoiseSystem worst {worst:.3e}, bitwise {bitwise}')
    assert worst <= 1e-12


# ===========================================================================
# CF-3: the jump reference R-J
# ===========================================================================

def sd_of(s) -> dict:
    """The reference's system dict of a 1-G uniform NoiseSystem (tN1): its
    medium per cell and its own phi0 (the linearization point)."""
    med = s.medium
    n = s.n
    full = lambda k: np.full((1, n), float(med[k]))          # noqa: E731
    return dict(w=np.asarray(s.mesh.cell_widths, dtype=float), D=full('D'), v=full('v'),
                sa=full('sigma_a'), ns=full('nu_sigma_f'), chi=np.ones((1, n)),
                S=np.zeros((1, 1, n)), prec=[dict(p) for p in s.precursors], u=float(med['u']),
                left=s.faces[0], right=s.faces[1], loop=s.loop_time_s, r=s.return_fraction,
                phi0=np.asarray(s.phi0, dtype=float))


def rj_thermal(P, r_T, window=WIN) -> dict:
    return dict(P0=P, Mf=MF, Mg=MG, hA=HA, gamma=GAM, r_T=r_T, u_h=U_H, tau=TAU_H,
                window=window, alpha_s=ALPHA[0], alpha_g=ALPHA[1])


def rj_specs(sd: dict, window=WIN) -> dict:
    """The rod (relative absorption on the window) and the whole-slab
    relative fission mode as the reference's specs."""
    n = sd['w'].size
    return dict(rod=('abs', 0, X.overlap_fraction(sd['w'], *window), sd['sa'][0]),
                fission=('fis', np.ones(n), np.asarray(sd['ns'])))


@functools.lru_cache(maxsize=None)
def rj_powers(n: int, r_T: float, P: float, window=WIN) -> dict:
    """R-J's whole power fraction (F,) of the rod and the fission mode (one
    factorization per omega, both right-hand sides)."""
    s = tn1(n, False)
    sd = sd_of(s)
    th = rj_thermal(P, r_T, window)
    specs = rj_specs(sd, window)
    out = {name: [] for name in specs}
    for om in OMEGAS:
        jr = X.jump_closed_loop(sd, th, om)
        rs, dms = zip(*(X.jump_rhs(sd, th, jr, specs[name]) for name in specs))
        z = X.solve_hp(jr['Z'], np.stack(rs, axis=1))
        for c, name in enumerate(specs):
            out[name].append(X.jump_outputs(sd, jr, z[:, c], dms[c])['power'])
    return {name: np.array(v) for name, v in out.items()}


def rj_power(n: int, r_T: float, P: float, which: str, window=WIN) -> np.ndarray:
    return rj_powers(n, r_T, P, window)[which]


def fission_mode():
    return ns.fission_mode('fis', groups=(1.0,))


CF3_CASES = [(r_T, 'rod') for r_T in R_TS]+[(0.5, 'fission')]


@pytest.mark.parametrize('n', (64, 128, 256))
@pytest.mark.parametrize('r_T, which', CF3_CASES)
def test_cf3_kernel_against_jump_reference(r_T, which, n):
    """|K - K_RJ|/|K_RJ| <= 1/n_w and |F - F_RJ|/|F_RJ| <= 1/n_w (n_w the
    window's cell count), nodes 'cells', NoiseSystem and CellSystem."""
    ia, ib = X.window_faces(tn1(n, False).mesh.cell_widths, WIN)
    n_w = ib-ia
    assert n_w == {64: 40, 128: 80, 256: 160}[n]
    KR, KR0 = rj_power(n, r_T, P0, which), rj_power(n, r_T, 0.0, which)
    FR = 1.0/KR-1.0/KR0
    mode = rod() if which == 'rod' else fission_mode()
    for cells in (False, True):
        s = tn1(n, cells)
        K = fb.kernel(s, model(thermal(r_T=r_T)), [mode], DET, OMEGAS)['power'][:, 0]
        K0 = fb.kernel(s, model(thermal(P=0.0, r_T=r_T)), [mode], DET, OMEGAS)['power'][:, 0]
        F = 1.0/K-1.0/K0
        eK, eF = np.abs(K-KR)/np.abs(KR), np.abs(F-FR)/np.abs(FR)
        print(f'{which} r_T={r_T} n={n} cells={cells}: n_w eK {n_w*eK.max():.3f} '
              f'n_w eF {n_w*eF.max():.3f}; K0 vs RJ {C.rel(K0, KR0):.2e}')
        assert np.all(eK <= 1.0/n_w), eK*n_w
        assert np.all(eF <= 1.0/n_w), eF*n_w


# REV-4edb3af-01: windows with cells attached on one side only
ONE_SIDED = {(0.0, 75.0): {64: 48, 128: 96}, (12.5, 100.0): {64: 56, 128: 112}}


@pytest.mark.parametrize('window', sorted(ONE_SIDED), ids=['above-only', 'below-only'])
def test_cf1_one_sided_windows(window):
    """CF-1 on the one-sided windows (0, 75) and (12.5, 100) (cells attached
    above only, below only), r_T 0.5, nodes 'cells' and 1, NoiseSystem and
    CellSystem: d_K(512) <= 2e-3, d_F(512) <= 5e-3, d_K(n) <= 0.75 d_K(n/2)
    for n = 128, 256, 512, CellSystem against NoiseSystem within 1e-12."""
    for nodes in NODES:
        for cells in (False, True):
            K = {n: k_power(n, cells, 0.5, nodes, P0, window) for n in MESHES}
            K0 = {n: k_power(n, cells, 0.5, nodes, 0.0, window) for n in MESHES}
            F = {n: 1.0/K[n]-1.0/K0[n] for n in MESHES}
            dK = {n: rel_d(K[2*n], K[n]) for n in MESHES[:-1]}
            dF = {n: rel_d(F[2*n], F[n]) for n in MESHES[:-1]}
            print(f'{window} nodes={nodes} cells={cells}: d_K '
                  + ' '.join(f'{n}:{dK[n].max():.3e}' for n in dK)
                  + ' d_F ' + ' '.join(f'{n}:{dF[n].max():.3e}' for n in dF))
            assert np.all(dK[512] <= 2e-3), dK[512]
            assert np.all(dF[512] <= 5e-3), dF[512]
            for n in (128, 256, 512):
                assert np.all(dK[n] <= 0.75*dK[n//2]), (n, dK[n], dK[n//2])
            if cells:
                for n in MESHES:
                    assert C.rel(K[n], k_power(n, False, 0.5, nodes, P0, window)) <= 1e-12


@pytest.mark.parametrize('n', (64, 128))
@pytest.mark.parametrize('which', ('rod', 'fission'))
@pytest.mark.parametrize('window', sorted(ONE_SIDED), ids=['above-only', 'below-only'])
def test_cf3_one_sided_against_jump_reference(window, which, n):
    """CF-3 on the one-sided windows, r_T 0.5, nodes 'cells': K and F within
    1/n_w of R-J (no below cells: node 0's inflow is the loop alone; no
    above cells: T_out = T_last), NoiseSystem and CellSystem."""
    s0 = tn1(n, False)
    ia, ib = X.window_faces(s0.mesh.cell_widths, window)
    n_w = ib-ia
    assert n_w == ONE_SIDED[window][n] and (ia == 0) != (ib == n)
    KR, KR0 = rj_power(n, 0.5, P0, which, window), rj_power(n, 0.5, 0.0, which, window)
    FR = 1.0/KR-1.0/KR0
    mode = rod(window) if which == 'rod' else fission_mode()
    for cells in (False, True):
        s = tn1(n, cells)
        K = fb.kernel(s, model(thermal(window=window)), [mode], DET, OMEGAS)['power'][:, 0]
        K0 = fb.kernel(s, model(thermal(P=0.0, window=window)), [mode], DET,
                       OMEGAS)['power'][:, 0]
        F = 1.0/K-1.0/K0
        eK, eF = np.abs(K-KR)/np.abs(KR), np.abs(F-FR)/np.abs(FR)
        print(f'{window} {which} n={n} cells={cells}: n_w eK {n_w*eK.max():.3f} '
              f'n_w eF {n_w*eF.max():.3f}')
        assert np.all(eK <= 1.0/n_w), eK*n_w
        assert np.all(eF <= 1.0/n_w), eF*n_w


def test_cf3_reference_resolves_the_defect():
    """Not vacuous: R-J against the reference with R4a2's attachment
    (cell_feedback_ref.augmented(attachment='r4a2'), nodes 'cells') on tN1
    n = 64 differs by more than 10/n_w at power, and the amended node-map
    reference (attachment 'salt') agrees with R-J within 1/n_w."""
    n = 64
    s = tn1(n, False)
    sd = sd_of(s)
    th = rj_thermal(P0, 0.5)
    th['edges'] = tuple(np.arange(WIN[0], WIN[1]+1e-9, 100.0/n))
    spec = rj_specs(sd)['rod']
    KR = rj_power(n, 0.5, P0, 'rod')
    n_w = 40
    for att, ok in (('salt', True), ('r4a2', False)):
        got = []
        for om in OMEGAS:
            aug = X.augmented(sd, th, om, attachment=att)
            r, dmj = X.augmented_rhs(sd, th, aug, spec)
            z = X.solve_hp(aug['Z'], r)
            got.append(X.outputs(sd, th, aug, z, dmj, ())['power'])
        e = np.abs(np.array(got)-KR)/np.abs(KR)
        print(f'{att}: n_w e {n_w*e.max():.3f}')
        if ok:
            assert np.all(e <= 1.0/n_w)
        else:
            assert np.any(e > 10.0/n_w)


def test_cf3_jump_reference_energy():
    """R-J's own rows conserve energy: Wc T_out + i omega (M_f sum w T +
    M_g sum w Gamma) = P0 p at r_T = 0 (fission mode, tN1 n = 64)."""
    s = tn1(64, False)
    sd = sd_of(s)
    th = rj_thermal(P0, 0.0)
    spec = rj_specs(sd)['fission']
    for om in (1e-8, 1e-2, 1.0):
        jr = X.jump_closed_loop(sd, th, om)
        r, dm = X.jump_rhs(sd, th, jr, spec)
        z = X.solve_hp(jr['Z'], r)
        o = X.jump_outputs(sd, jr, z, dm)
        wt = sd['w'][jr['ia']:jr['ib']]/(WIN[1]-WIN[0])
        store = 1j*om*(MF*(wt*o['dT_salt']).sum()+MG*(wt*o['dT_graphite']).sum())
        terms = (jr['Wc']*o['T_out'], store, P0*o['power'])
        res = terms[0]+terms[1]-terms[2]
        assert abs(res) <= 1e-10*max(abs(t) for t in terms), (om, abs(res))


# ===========================================================================
# CF-4: energy with nonzero alpha, node by node
# ===========================================================================

CF4 = {
    # key: (system, window, u_h, tau_h, edges)
    'TS-1-F': (lambda: C.csys('TS-1-F'), (22.0, 50.0), 3.5, 16.73, (22.0, 30.0, 40.0, 50.0)),
    'tN1': (lambda: fx.system_by_key(('tN1', 16)), WIN, U_H, TAU_H, (12.5, 37.5, 75.0)),
}
CF4_OMEGAS = (1e-8, 1e-2, 1.0)


def _nu_phi(s):
    phi0 = np.asarray(s.phi0, dtype=float)
    if isinstance(s, ns.CellSystem):
        return np.asarray(s.cell_values('nu_sigma_f'), dtype=float), phi0
    nu = np.asarray(s.group_values('nu_sigma_f'), dtype=float)
    return np.repeat(nu[:, None], s.n, axis=1), phi0


def cf4_balances(s, win, u_h, edges, k, f: int, om: float, m: int, direct: bool) -> dict:
    """The global and per-node balances of D3 on the kernel's state of mode
    m at omega index f: the per-cell production (nu dphi + dnu(reading)
    phi0) dx/Pi0 (+ the mode's direct part nu phi0 dx/Pi0 when direct),
    with the reading T_j, Gamma_j inside the window and T_end only outside;
    node weights and Wc by hand. Returns the residuals over each row's
    largest term."""
    G, n = s.G, s.n
    dx = np.asarray(s.mesh.cell_widths, dtype=float)
    f_ = X.faces_of(dx)
    ia, ib = X.window_faces(dx, win)
    nm = X.node_map(dx, f_[ia:ib+1] if edges == 'cells' else edges, win)
    node, inside, wt = nm['node'], nm['inside'], nm['weights']
    nT = nm['n_nodes']
    nu, phi0 = _nu_phi(s)
    Pi0 = float((nu*phi0*dx).sum())
    dphi = k['states'][f, m, :G*n].reshape(G, n)
    T, Gm = k['dT_salt'][f, m], k['dT_graphite'][f, m]
    assert T.shape == (nT,)
    read = ALPHA[0]*T[node]+ALPHA[1]*Gm[node]*inside
    p = ((nu*dphi).sum(axis=0)+(nu*phi0).sum(axis=0)*read)*dx/Pi0
    if direct:
        p = p+(nu*phi0).sum(axis=0)*dx/Pi0
    pW = np.array([p[(node == j) & inside].sum() for j in range(nT)])
    pA = np.array([p[(node == j) & ~inside].sum() for j in range(nT)])
    Wc = MF*u_h/(win[1]-win[0])
    s_ = 1j*om
    out = {}
    # (i) the storage-inclusive balance
    terms = (Wc*k['dT_outlet'][f, m], s_*(MF*(wt*T).sum()+MG*(wt*Gm).sum()), P0*p.sum())
    out['global'] = abs(terms[0]+terms[1]-terms[2])/max(abs(t) for t in terms)
    out['power'] = abs(k['power'][f, m]-p.sum())/abs(p.sum())
    # (ii) per node
    Tm1 = np.concatenate([[0.0], T[:-1]])                   # r_T = 0, no inlet mode
    worst_s = worst_g = 0.0
    for j in range(nT):
        gr = (HA*wt[j]*(Gm[j]-T[j]), s_*MG*wt[j]*Gm[j], (1.0-GAM)*P0*pW[j])
        worst_g = max(worst_g, abs(gr[0]+gr[1]-gr[2])/max(abs(t) for t in gr))
        sr = (Wc*(T[j]-Tm1[j]), HA*wt[j]*(T[j]-Gm[j]), s_*MF*wt[j]*T[j], GAM*P0*pW[j],
              P0*pA[j])
        worst_s = max(worst_s, abs(sr[0]+sr[1]+sr[2]-sr[3]-sr[4])/max(abs(t) for t in sr))
    out['graphite_rows'], out['salt_rows'] = worst_g, worst_s
    out['attached_power'] = float(np.abs(pA).max())
    return out


@pytest.mark.parametrize('route', ['augmented', 'loop'])
@pytest.mark.parametrize('nodes', ['cells', 'edges'])
@pytest.mark.parametrize('key', sorted(CF4))
def test_cf4_energy_with_nonzero_alpha(key, nodes, route):
    """CF-4 (i) and (ii) within 1e-10 at r_T = 0 with ProductionChannels
    (-8.712e-5, -6.66e-5): route A at 1e-8, 1e-2, 1 rad/s; route B at 1e-2
    and 1 rad/s, and at 1e-8 rad/s reported with its backward error (the
    owner's ruling of 2026-12-01)."""
    make, win, u_h, tau_h, edges = CF4[key]
    s = make()
    nd = edges if nodes == 'edges' else 'cells'
    fm = model(thermal(r_T=0.0, nodes=nd, window=win, u_h=u_h, tau_h=tau_h))
    modes = [ns.fission_mode('P', groups=tuple([1.0]*s.G)), rod(win)]
    k = fb.kernel(s, fm, modes, DET, CF4_OMEGAS, route=route, return_states=True)
    for f, om in enumerate(CF4_OMEGAS):
        for m, direct in ((0, True), (1, False)):
            b = cf4_balances(s, win, u_h, nd, k, f, om, m, direct)
            line = (f'{key} {nodes} {route} omega={om:g} {modes[m].name}: global '
                    f'{b["global"]:.2e} salt {b["salt_rows"]:.2e} graphite '
                    f'{b["graphite_rows"]:.2e} power {b["power"]:.2e} backward_error '
                    f'{float(k["backward_error"][f, m]):.2e}')
            print(line)
            assert b['attached_power'] > 0.0
            if route == 'loop' and om == 1e-8:
                continue                                     # reported (ruling)
            assert b['global'] <= 1e-10, line
            assert b['salt_rows'] <= 1e-10, line
            assert b['graphite_rows'] <= 1e-10, line
            assert b['power'] <= 1e-10, line


# ===========================================================================
# CF-5: reactivity with a window (tN1; S10 below)
# ===========================================================================

def masked_cd(mesh, D, v, sa, nu, prec, kw, mask, alpha_g) -> float:
    """The test author's central difference of surrogate.lambda_mode k with
    the graphite production derivative alpha_g nu applied in the cells of
    mask only: alpha = k0 (1/k(-1 K) - 1/k(+1 K))/2."""
    def k_of(nf):
        return float(sg.lambda_mode(mesh, D, v, sa, nf, [dict(p) for p in prec], **kw).k)
    k0 = k_of(nu)
    d = alpha_g*nu*mask[None, :]
    return k0*(1.0/k_of(nu-d)-1.0/k_of(nu+d))/2.0


def tn1_arrays(s):
    n = s.n
    med = s.medium
    full = lambda k: np.full((1, n), float(med[k]))          # noqa: E731
    kw = dict(u=float(med['u']), groups=1, left=s.faces[0], right=s.faces[1],
              loop_time_s=s.loop_time_s, return_fraction=s.return_fraction)
    return s.mesh, full('D'), full('v'), full('sigma_a'), full('nu_sigma_f'), s.precursors, kw


def window_mask(widths, window) -> np.ndarray:
    ia, ib = X.window_faces(widths, window)
    m = np.zeros(np.asarray(widths).size)
    m[ia:ib] = 1.0
    return m


@pytest.mark.parametrize('nodes', NODES, ids=['cells', 'one'])
@pytest.mark.parametrize('cells', [False, True], ids=['noise', 'cells'])
def test_cf5_reactivity_tn1(cells, nodes):
    s = tn1(64, cells)
    a_s, a_g = ALPHA
    rc = fb.reactivity_coefficients(s, model(thermal(nodes=nodes)))
    al = rc['alpha_salt_per_K']
    assert abs(al-a_s) <= 1e-8*abs(a_s)
    assert abs(al-a_s/(1.0-a_s*a_s)) <= 1e-9*abs(a_s)
    mesh, D, v, sa, nu, prec, kw = tn1_arrays(tn1(64, False))
    want = masked_cd(mesh, D, v, sa, nu, prec, kw, window_mask(mesh.cell_widths, WIN), a_g)
    ag = rc['alpha_graphite_per_K']
    print(f'cells={cells} nodes={nodes}: alpha_g ratio {ag/a_g:.6f}, vs own CD '
          f'{abs(ag-want)/abs(want):.2e}')
    assert abs(ag-want) <= 1e-7*abs(want)
    assert a_g < ag < 0.0 and abs(ag-a_g) > 1e-2*abs(a_g)
    for window in (None, (0.0, 100.0)):
        r0 = fb.reactivity_coefficients(s, model(thermal(nodes=nodes, window=window)))
        for name, al in zip(('alpha_salt_per_K', 'alpha_graphite_per_K'), ALPHA):
            assert abs(r0[name]-al) <= 1e-8*abs(al)
            assert abs(r0[name]-al/(1.0-al*al)) <= 1e-9*abs(al)


# ===========================================================================
# S10 (P6d CASMO-2 set): CF-5 at m = 8 (default when the set is present),
# CF-2 (opt-in record tier)
# ===========================================================================

def _sr():
    """tests/test_surrogate_refine.py's S10 helpers (s10_case, s10_state,
    p6d_set; P6d set pin 7f6f5005...), imported inside the tests."""
    import test_surrogate_refine as SR
    return SR


@functools.lru_cache(maxsize=None)
def _compare_script():
    name = 'msre_feedback_compare_r4a2f_under_test'
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/'msre_feedback_compare.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=None)
def s10_window() -> tuple[float, float]:
    """The slab-axis faces of slices 45 and 131 (F3): W = 170.65625 cm."""
    z = np.asarray(_sr().p6d_set().z_edges_cm, dtype=float)
    a, b = float(z[45]-z[0]), float(z[131]-z[0])
    assert b-a == 170.65625, b-a
    return a, b


@functools.lru_cache(maxsize=None)
def s10_system(m: int):
    SR = _sr()
    st = SR.s10_state('S10', m, False, 1)
    return ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name=f'S10-m{m}')


@functools.lru_cache(maxsize=None)
def s10_dm() -> dict:
    mod = _compare_script()
    return mod.derived_model(mod.load_config(ROOT/'configs'/'feedback'/'msre_235u.yaml')['cfg'])


def s10_model(P_MW: float, r_T: float) -> fb.FeedbackModel:
    mod = _compare_script()
    dm = s10_dm()
    a, b = s10_window()
    th = dataclasses.replace(mod.thermal_model(dm, P_MW, r_T), heat_speed_cm_s=(b-a)/8.46,
                             heat_loop_time_s=16.73, window_cm=(a, b))
    return fb.FeedbackModel(th, mod.channels(dm, 'primary'))


def s10_rod():
    return ns.absorption_mode('rod', shape=ns.window(*s10_window()), groups=1, unit=ns.RELATIVE)


def test_cf5_reactivity_s10():
    """CF-5 on S10 (m = 8, CF-2's model): salt within 1e-8 of alpha_s and of
    alpha_s/(1 - alpha_s^2); graphite within 1e-7 of the test's own masked
    central difference, strictly between alpha_g and 0."""
    SR = _sr()
    s = s10_system(8)
    fm = s10_model(8.0, 0.5)
    a_s = fm.channels.alpha_salt_per_K
    a_g = fm.channels.alpha_graphite_per_K
    rc = fb.reactivity_coefficients(s, fm)
    al = rc['alpha_salt_per_K']
    assert abs(al-a_s) <= 1e-8*abs(a_s)
    assert abs(al-a_s/(1.0-a_s*a_s)) <= 1e-8*abs(a_s)
    c = SR.s10_case('S10', 8, False)
    w = c['widths']
    mesh = C.mesh_of(w)
    want = masked_cd(mesh, c['D'], c['v'], c['sigma_a'], c['nu_sigma_f'], c['precursors'],
                     c['kwargs'], window_mask(w, s10_window()), a_g)
    ag = rc['alpha_graphite_per_K']
    print(f'S10 m=8: alpha_g ratio {ag/a_g:.6f} (probe 0.96977), vs own CD '
          f'{abs(ag-want)/abs(want):.2e}')
    assert abs(ag-want) <= 1e-7*abs(want)
    assert a_g < ag < 0.0


S10_PR = ((1.0, 0.5), (8.0, 0.0), (8.0, 0.5), (8.0, 1.0))
S10_M = (8, 16, 32, 64)
S10_OMEGAS = (1.5e-3, 1e-2, 1e-1, 1.0)                   # the last reported only


def s10_power(m: int, P_MW: float, r_T: float) -> tuple[np.ndarray, dict]:
    k = fb.kernel(s10_system(m), s10_model(P_MW, r_T), [s10_rod()], DET, S10_OMEGAS)
    return np.asarray(k['power'][:, 0]), k['record']['derived']


@pytest.mark.parametrize('P_MW, r_T', S10_PR)
def test_cf2_mesh_convergence_s10(P_MW, r_T):
    """CF-2 (opt-in, MSRNOISE_R4A2F_RECORD=1; a c02 job): (i) d_K(32) <= 1e-3
    and d_F(32) <= 2e-3, (ii) d_K(32) <= 0.75 d_K(16) and d_K(16) <= 0.75
    d_K(8), at 1.5e-3, 1e-2, 1e-1 rad/s (1 rad/s reported); (iii) the
    attached power fractions reported beside F3's 0.0436 and 0.0466."""
    if os.environ.get(RECORD_ENV) != '1':
        pytest.skip(f'opt-in: {RECORD_ENV}=1 (S10 at m = 8..64, a c02 job)')
    _sr().p6d_set()                                     # skips without the set
    K, K0, rec = {}, {}, None
    for m in S10_M:
        K[m], rec = s10_power(m, P_MW, r_T)
        K0[m], _ = s10_power(m, 0.0, r_T)
    F = {m: 1.0/K[m]-1.0/K0[m] for m in S10_M}
    dK = {m: rel_d(K[2*m], K[m]) for m in S10_M[:-1]}
    dF = {m: rel_d(F[2*m], F[m]) for m in S10_M[:-1]}
    print(f'S10 P={P_MW} MW r_T={r_T}: d_K ' + ' '.join(
        f'{m}:{dK[m][:3].max():.3e}' for m in dK) + ' d_F ' + ' '.join(
        f'{m}:{dF[m][:3].max():.3e}' for m in dF)
        + f'; 1 rad/s d_K(32) {dK[32][3]:.3e} d_F(32) {dF[32][3]:.3e}; attached below '
        f'{rec["power_fraction_attached_below"]:.5f} (F3 0.0436) above '
        f'{rec["power_fraction_attached_above"]:.5f} (F3 0.0466)')
    j = slice(0, 3)
    assert np.all(dK[32][j] <= 1e-3), dK[32]
    assert np.all(dF[32][j] <= 2e-3), dF[32]
    assert np.all(dK[32][j] <= 0.75*dK[16][j]), (dK[32], dK[16])
    assert np.all(dK[16][j] <= 0.75*dK[8][j]), (dK[16], dK[8])


# ===========================================================================
# CF-0 and CF-7: against an export of the base 667c0b74
# ===========================================================================

BASE_COMMIT = '667c0b74'
GENERATOR = HERE/'fixtures'/'make_feedback_window_cf0.py'


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _base_export(dest: Path) -> Path:
    """``git archive <base> src`` of this checkout under dest (no GIT_* in
    git's environment); skips without git or the base commit."""
    import tarfile
    env = _clean_env()
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git is not available: {exc}')
    if p.returncode != 0:
        pytest.skip(f'the base commit {BASE_COMMIT} is not in this checkout')
    tar = dest/'base.tar'
    with open(tar, 'wb') as fh:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', BASE_COMMIT, 'src'],
                           stdout=fh, stderr=subprocess.PIPE, timeout=300, env=env)
    assert p.returncode == 0, p.stderr
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'/'src'


def _child(out: Path, pythonpath: str | None) -> subprocess.Popen:
    env = _clean_env()
    if pythonpath is not None:
        env['PYTHONPATH'] = pythonpath+(os.pathsep+env['PYTHONPATH']
                                        if env.get('PYTHONPATH') else '')
    return subprocess.Popen([sys.executable, str(GENERATOR), '--out', str(out)], cwd=str(ROOT),
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_cf0_cf7_against_base(tmp_path):
    """CF-0 (i), (iii): every digest of the generator (no window and (0, L))
    equals the base's; CF-7: the window-interior entries of coupling, B_T
    and T equal the base's within 1e-15 relative (bitwise printed), and the
    entries that touch an attached cell or an end node do differ (the fix is
    there)."""
    base_src = _base_export(tmp_path)
    rec = {}
    for name, pp in (('base', str(base_src)), ('head', None)):
        p = _child(tmp_path/f'out-{name}', pp)          # one at a time (threads)
        _, err = p.communicate(timeout=600)
        assert p.returncode == 0, (name, err[-2000:])
        rec[name] = json.loads((tmp_path/f'out-{name}'/'digests.json').read_text())
    assert Path(rec['base']['msrnoise']) == (base_src/'msrnoise').resolve()
    assert tmp_path.resolve() not in Path(rec['head']['msrnoise']).parents
    base, head = rec['base']['digests'], rec['head']['digests']
    assert sorted(head) == sorted(base) and len(base) >= 12
    bad = [f'{key}/{f}' for key, d in base.items() for f in d if head[key].get(f) != d[f]]
    assert not bad, f'{len(bad)} digests differ from the base: {bad[:20]}'
    # CF-7
    zb, zh = np.load(tmp_path/'out-base'/'blocks.npz'), np.load(tmp_path/'out-head'/'blocks.npz')
    assert sorted(zb.files) == sorted(zh.files)
    worst, bitwise, n_entries, changed = 0.0, True, 0, 0
    for key in sorted({f.rsplit('|', 1)[0] for f in zh.files}):
        node = zh[f'{key}|node']
        nT = int(node.max())+1
        n = node.size
        G1 = int(zh[f'{key}|G1'])                        # G + C state blocks per cell
        inside = zh[f'{key}|inside'].astype(bool)
        interior_nodes = np.arange(1, nT-1)
        win_cells = np.flatnonzero(inside & np.isin(node, interior_nodes))
        state_rows = (np.arange(G1)[:, None]*n+win_cells[None, :]).ravel()
        th_idx = np.concatenate([interior_nodes, nT+interior_nodes])
        for part, (ri, ci) in (('coupling', (th_idx, state_rows)), ('B_T', (state_rows, th_idx)),
                               ('T', (th_idx, th_idx))):
            a, b = zh[f'{key}|{part}'], zb[f'{key}|{part}']
            assert a.shape == b.shape
            sa, sb = a[np.ix_(ri, ci)], b[np.ix_(ri, ci)]
            n_entries += int(np.count_nonzero(sb))
            d = np.abs(sa-sb)
            scale = np.abs(sb)
            assert np.all(d <= 1e-15*scale), (key, part, float(d.max()))
            nz = scale > 0
            if nz.any():
                worst = max(worst, float((d[nz]/scale[nz]).max()))
            bitwise = bitwise and np.array_equal(sa, sb)
            changed += int(np.count_nonzero(a != b))
    print(f'CF-7: {n_entries} nonzero interior entries, worst {worst:.3e}, bitwise {bitwise}; '
          f'{changed} entries differ in all')
    assert n_entries > 1000
    assert changed > 0
