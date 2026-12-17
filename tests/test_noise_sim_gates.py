"""Preregistered gates N1-N9 of the noise-output front end, P1 (card
TASK-20261003-02; N7 and N8 as decided by the owner on 2026-10-05).

The references are derived here, independently of :mod:`msrnoise.noise_sim`
and the spectral layer of :mod:`msrnoise.spectra`:

* uniform critical stagnant medium (u = 0, reflecting, sigma_a = nu_sigma_f):
  the flat mode carries no leakage, so with s = i omega and
  Lambda(s) = 1/v + nu_sigma_f sum_i beta_i/(lambda_i + s) (prompt-only
  fission on the neutron row, the delayed part through the precursors)

      absorption, per unit delta sigma_a (1/cm):  dphi = -phi0/(s Lambda)
      fission, per unit delta nu_sigma_f/nu_sigma_f:
          dphi = nu_sigma_f phi0 (1 - sum_i beta_i s/(lambda_i + s))/(s Lambda)
          dC_i = beta_i nu_sigma_f (dphi + phi0)/(lambda_i + s)
      external source, per unit n/(cm^3 s):        dphi = 1/(s Lambda)
      absorption + fission by one relative amount (a density change):
          dphi = -phi0 nu_sigma_f sum_i beta_i/(lambda_i + s) / Lambda

  with phi0 = 1/(nu_sigma_f L) (unit production, integral nu_sigma_f phi0 dx
  = 1 per unit transverse area). The absorption form is also checked against
  analytical.g_uniform_1g.
* N2: E(omega) = gain exp(-i omega delay)/(1 + i omega tau); for
  y_2(t) = y_1(t - dt), Y_2 = Y_1 exp(-i omega dt), so with
  S_ij = E[Y_i conj(Y_j)], S_12 = S_11 exp(+i omega dt).
* N3: S_ij = sum_m K_im S_m conj(K_jm) + delta_ij N_i, gamma^2 =
  |S_12|^2/(S_11 S_22).
* N4: run_case.run on the four shipped cases (g_num, g_num_by_group).
* N5: flowing.steady_source_cell_averages (the matrix-exponential per-cell
  source path) driven by the advected source built here,
  -sigma_a exp(-i omega x_c/u) phi0, x_c the cell centers.
* N6 (owner decisions 2026-10-06 and 2026-10-25, card TASK-20261025-01
  P1): phi0 -> c phi0 leaves 'own' kernels of absorption and fission modes
  unchanged and scales 'absolute' ones by c (source modes: 1/c and 1).
  Gate (i), the plain per-frequency relative change, on its 2026-10-06
  scope; gate (ii), the change over the componentwise scale
  T = |E| nu |y|^T (|A| |x| + |b|), everywhere. y = A^{-T} r is the
  detector's importance, by a transposed solve of the full block built
  here (operators.noise_block, flowing.coupled_block) with the detector
  row built here; for a computed state of componentwise backward error
  w_be, |K_hat - K| <= w_be T.
* N7: integral S0 g^2/(1 + (2 pi f tau)^2) df =
  S0 g^2 [arctan(2 pi f tau)]/(2 pi tau); on a uniform grid in t = ln f with
  step d the trapezoid rule of F(t) = f S(f) errs by
  (d^2/12) (F'(t_hi) - F'(t_lo)) + O(d^4) (Euler-Maclaurin), and the
  trapezoid in f on the same geometric grid by
  (d^2/12) integral f^2 S''(f) df + O(d^4) = (d^2/6) x variance on the
  infinite band (integration by parts: integral x^2 h'' dx = 2 integral h dx
  for h = 1/(1 + x^2)).
* N8: the FV solution X(eps) = A(omega; p(eps))^-1 A(omega; p0) x0 with
  x0 = (phi0, 0) has X(0) = x0 and dX/deps(0) = -A^-1 (dA/dp) x0, the
  first-order response to the perturbation p(eps) (here nu_sigma_f or
  sigma_a scaled by 1 + eps shape); A is flowing.coupled_block_arrays on
  per-cell arrays, so the derivative uses the solver operator's own
  dependence on nu_sigma_f (chi_prompt, prompt fraction 1 - beta, precursor
  birth beta) and not perturbations.fission_forcing. A 4-point (4th-order)
  central stencil with one fixed step h = 2e-5 (owner decision 2026-10-05;
  the 1-G extension its own fixed step 2e-6, see the test).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from msrnoise import analytical, config, flowing, noise_sim as ns, operators, spectra
from msrnoise.mesh import slab_1d

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
SEED = 't1_infinite_medium_1g'
FLOW_1G = 't1_flowing_slab_1g'
FLOW_2G = 't1_flowing_slab_2g'
LOOP_1G = 't1_loop_delay_1g'
CASES = (SEED, FLOW_1G, FLOW_2G, LOOP_1G)
TWO_PI = 2*np.pi


def _case(name):
    return config.load_case(CASE_DIR/f'{name}.yaml')


@pytest.fixture(scope='module')
def systems():
    return {c: ns.system_from_case(_case(c)) for c in CASES}


@pytest.fixture(scope='module')
def run_cache():
    return {}


def _run(cache, name):
    from msrnoise.workflows import run_case
    if name not in cache:
        cache[name] = run_case.run(CASE_DIR/f'{name}.yaml')
    return cache[name]


def _rel_point(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    assert np.all(np.abs(ref) > 0)
    return float(np.max(np.abs(got-ref)/np.abs(ref)))


def _rel_absmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    scale = np.abs(ref).max()
    assert scale > 0
    return float(np.abs(got-ref).max()/scale)


def _lam_eff(s, v, nsf, precursors):
    return 1/v+nsf*sum(p['beta']/(p['lambda']+s) for p in precursors)


def _seed_closed_forms(omega):
    """Closed forms of the uniform critical stagnant seed (module docstring)."""
    mat = _case(SEED)['material']['config']
    med, prec = mat['medium'], mat['precursors']
    geo = _case(SEED)['geometry']['config']
    assert med['sigma_a'] == med['nu_sigma_f'] and med['u'] == 0
    nsf, v = med['nu_sigma_f'], med['v']
    phi0 = 1/(nsf*geo['length_cm'])
    s = 1j*np.asarray(omega)
    lam = _lam_eff(s, v, nsf, prec)
    shape = 1-sum(p['beta']*s/(p['lambda']+s) for p in prec)
    absorption = -phi0/(s*lam)
    fission = nsf*phi0*shape/(s*lam)
    return dict(phi0=phi0, med=med, prec=prec, s=s, absorption=absorption,
                fission=fission,
                fission_c=[p['beta']*nsf*(fission+phi0)/(p['lambda']+s) for p in prec],
                source=1/(s*lam),
                density=-phi0*nsf*sum(p['beta']/(p['lambda']+s) for p in prec)/lam)


def _hermitian_psd(s_y, tol=1e-12):
    for a in np.asarray(s_y):
        scale = np.abs(a).max()
        assert np.abs(a-a.conj().T).max() <= tol*scale
        assert np.linalg.eigvalsh(a).min() >= -tol*scale


def _overlap(mesh, lo, hi):
    left = mesh.cell_centers-mesh.cell_widths/2
    right = left+mesh.cell_widths
    return np.clip(np.minimum(right, hi)-np.maximum(left, lo), 0.0, None)


def _window_mean(field, mesh, lo, hi):
    w = _overlap(mesh, lo, hi)
    return np.sum(np.asarray(field)*w, axis=-1)/w.sum()


# ---------------------------------------------------------------- N1

def test_n1_apsd_and_kernel_equal_the_uniform_closed_form(systems):
    """N1: stagnant seed, uniform absorption mode (1/cm and relative),
    uniform detector, white S0 one-sided per Hz: APSD(f) =
    S0 |g(2 pi f)|^2 within 2e-8 relative over the seed grid [1e-4, 1e3]
    rad/s, and (N1 is phase-blind) the complex K equals the closed form
    within the seed gate 1e-8 pointwise."""
    system = systems[SEED]
    omega = np.geomspace(1e-4, 1e3, 61)
    assert system.verified_band_rad_s == (1e-4, 1e3)
    ref = _seed_closed_forms(omega)
    g_lib = analytical.g_uniform_1g(omega, ref['phi0'], ref['med']['v'],
                                    ref['med']['nu_sigma_f'], ref['prec'])
    assert _rel_point(ref['absorption'], g_lib) <= 1e-14
    np.testing.assert_allclose(system.phi0, ref['phi0'], rtol=1e-15, atol=0)
    modes = [ns.absorption_mode('a_abs', unit='1/cm'), ns.absorption_mode('a_rel')]
    res = ns.kernel(system, modes, [ns.Detector('u')], omega)
    k = res['K']
    assert k.shape == (61, 1, 2)
    assert _rel_point(k[:, 0, 0], ref['absorption']) <= 1e-8
    sa = ref['med']['sigma_a']
    assert _rel_point(k[:, 0, 1], sa*ref['absorption']) <= 1e-8
    s0 = 2.5e-3
    f_hz = omega/TWO_PI
    out = ns.spectra_from_kernel(res, spectra.white_csd(f_hz, [s0, s0]))
    # independent modes: APSD = S0 |K_abs|^2 + S0 |K_rel|^2
    want = s0*np.abs(ref['absorption'])**2*(1+sa**2)
    assert _rel_point(out['apsd'][:, 0], want) <= 2e-8
    one = ns.spectra_from_kernel(ns.kernel(system, modes[:1], [ns.Detector('u')], omega),
                                 spectra.white_csd(f_hz, s0))
    assert _rel_point(one['apsd'][:, 0], s0*np.abs(ref['absorption'])**2) <= 2e-8
    assert res['backward_error'].max() <= 1e-12          # the seed case gate


def test_n1_stagnant_fission_source_and_density_modes_closed_forms(systems):
    """Extension of N1 to the other stagnant mode kinds (exact precursor
    elimination of the fission b_C): uniform fission (relative), its
    precursor response dC, the external source (n/(cm^3 s)) and the
    combined absorption + fission density mode (finite at DC: a uniform
    density change keeps nu_sigma_f/sigma_a) against their closed forms,
    within the seed gate 1e-8."""
    system = systems[SEED]
    omega = np.geomspace(1e-4, 1e3, 29)
    ref = _seed_closed_forms(omega)
    fis = ns.fission_mode('fis')
    src = ns.source_mode('src')
    dens = ns.combined_mode('dens', ns.absorption_mode('a'), ns.fission_mode('f'))
    res = ns.kernel(system, [fis, src, dens], [ns.Detector('u')], omega)
    assert _rel_point(res['K'][:, 0, 0], ref['fission']) <= 1e-8
    assert _rel_point(res['K'][:, 0, 1], ref['source']) <= 1e-8
    assert _rel_point(res['K'][:, 0, 2], ref['density']) <= 1e-8
    # the density mode is finite at DC: |K| -> phi0 nsf beta/(lambda Lambda0)
    assert np.abs(res['K'][0, 0, 2]) < 2.0
    for k, w in enumerate(omega):
        r = ns.mode_responses(system, [fis], w)
        dc = r['delta_c'][0]
        for i, want in enumerate(ref['fission_c']):
            assert _rel_point(dc[i], np.full(system.n, want[k])) <= 1e-8


def test_n1_stagnant_shaped_fission_matches_the_full_block_solve(systems):
    """A window-shaped fission mode on the stagnant seed (no closed form):
    the precursor-eliminated solve equals a direct solve of the full
    neutron/precursor block operators.noise_block with the forcing built
    here, b_n = (1 - beta) nsf shape phi0 and b_C,i = beta_i nsf shape phi0
    per unit relative amplitude (the delayed part on the precursor rows);
    neutron and precursor components within 1e-8 (abs-max)."""
    system = systems[SEED]
    med, prec, m = system.medium, system.precursors, system.mesh
    shape = _overlap(m, 20.0, 45.3)/m.cell_widths
    mode = ns.fission_mode('fw', ns.window(20.0, 45.3))
    beta = sum(p['beta'] for p in prec)
    nsf = med['nu_sigma_f']
    phi0 = system.phi0[0]
    for w in (1e-3, 1e-1, 3.0, 1e2):
        b = np.concatenate([(1-beta)*nsf*shape*phi0]
                           + [p['beta']*nsf*shape*phi0 for p in prec]).astype(complex)
        x = splu(operators.noise_block(m, med, prec, w)).solve(b)
        r = ns.mode_responses(system, [mode], w)
        assert _rel_absmax(r['delta_phi'][0, 0], x[:system.n]) <= 1e-8
        assert _rel_absmax(r['delta_c'][0].ravel(), x[system.n:]) <= 1e-8
        assert r['backward_error'][0] <= 1e-12


# ---------------------------------------------------------------- N2

ELEC = dict(gain=3.0, time_constant_s=0.05, delay_s=0.01)


@pytest.mark.parametrize('case', [SEED, FLOW_1G, FLOW_2G])
def test_n2_electronics_ratio_is_exact(systems, case):
    """N2: with gain g, pole tau, delay t the APSD over the bare APSD is
    g^2/(1 + omega^2 tau^2) within 1e-14, for absolute and own detectors;
    the electronics act on the normalized response (own: delta y / y0
    with y0 the bare steady value, so the ratio keeps g^2)."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 13)
    grp = 1 if system.G == 2 else None
    dets = [ns.Detector('bare', 'window', 10.0, 70.0, groups=grp),
            ns.Detector('elec', 'window', 10.0, 70.0, groups=grp, electronics=ELEC),
            ns.Detector('own', 'window', 10.0, 70.0, groups=grp, normalization='own'),
            ns.Detector('own_e', 'window', 10.0, 70.0, groups=grp, normalization='own',
                        electronics=ELEC)]
    modes = [ns.absorption_mode('a'), ns.absorption_mode('g', ns.gaussian(30.0, 7.0))]
    res = ns.kernel(system, modes, dets, omega)
    out = ns.spectra_from_kernel(res, spectra.white_csd(omega/TWO_PI, [1.0, 0.4]))
    p = out['apsd']
    want = ELEC['gain']**2/(1+(omega*ELEC['time_constant_s'])**2)
    assert _rel_point(p[:, 1]/p[:, 0], want) <= 1e-14
    assert _rel_point(p[:, 3]/p[:, 2], want) <= 1e-14
    e = ELEC['gain']*np.exp(-1j*omega*ELEC['delay_s'])/(1+1j*omega*ELEC['time_constant_s'])
    k = res['K']
    for m in range(2):
        assert _rel_point(k[:, 1, m], e*k[:, 0, m]) <= 1e-14
    y0 = _window_mean(system.phi0[grp or 0], system.mesh, 10.0, 70.0)
    assert _rel_point(res['y0'], [y0]*4) <= 1e-14
    assert _rel_absmax(k[:, 2], k[:, 0]/y0) <= 1e-14
    assert _rel_absmax(k[:, 3], e[:, None]*k[:, 0]/y0) <= 1e-14


@pytest.mark.parametrize('case', [FLOW_1G, FLOW_2G, SEED])
def test_n2_cross_phase_of_a_pure_delay(systems, case):
    """N2: two detectors identical except their delays t1, t2 (same
    window, gain and pole): arg S_12 = omega (t2 - t1) (mod 2 pi) within
    1e-12 rad (S_ij = E[Y_i conj(Y_j)]: the later detector leads in
    arg S_12), and S_21 = conj(S_12)."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 25)
    t1, t2 = 1.0e-3, 6.5e-3
    grp = 0 if system.G == 2 else None
    dets = [ns.Detector('d1', 'window', 40.0, 60.0, groups=grp,
                        electronics=dict(gain=2.0, time_constant_s=0.02, delay_s=t1)),
            ns.Detector('d2', 'window', 40.0, 60.0, groups=grp,
                        electronics=dict(gain=2.0, time_constant_s=0.02, delay_s=t2))]
    modes = [ns.absorption_mode('a'), ns.fission_mode('f', ns.gaussian(20.0, 5.0))]
    out = ns.spectra_from_kernel(ns.kernel(system, modes, dets, omega),
                                 spectra.white_csd(omega/TWO_PI, [1.0, 2.0]))
    ph = out['phase'][:, 0, 1]
    diff = np.angle(np.exp(1j*(ph-omega*(t2-t1))))
    assert np.abs(diff).max() <= 1e-12
    small = omega*(t2-t1) < np.pi/2
    assert small.any() and np.all(ph[small] > 0)
    assert _rel_point(out['S_y'][:, 1, 0], np.conj(out['S_y'][:, 0, 1])) <= 1e-14


# ---------------------------------------------------------------- N3

def test_n3_one_mode_is_fully_coherent(systems):
    """N3: one mode, no detector noise: gamma^2 = 1 within 1e-12 for every
    detector pair (uniform, windows, point; absolute and own)."""
    system = systems[FLOW_1G]
    omega = np.geomspace(0.1, 1e3, 17)
    dets = [ns.Detector('u'), ns.Detector('up', 'window', 0.0, 25.0),
            ns.Detector('dn', 'window', 75.0, 100.0, normalization='own'),
            ns.Detector('pt', 'point', x_cm=50.0)]
    out = ns.spectra_from_kernel(
        ns.kernel(system, [ns.absorption_mode('adv', ns.advected())], dets, omega),
        spectra.white_csd(omega/TWO_PI, 0.7))
    assert np.abs(out['coherence']-1).max() <= 1e-12


def test_n3_two_modes_and_detector_noise_closed_form(systems):
    """N3: two independent modes plus white detector noise: gamma^2_ij
    equals |S_ij|^2/(S_ii S_jj) with S built here from the kernel, within
    1e-12 relative; 0 <= gamma^2 <= 1 + 1e-12 everywhere and gamma^2_ii = 1."""
    system = systems[FLOW_1G]
    omega = np.geomspace(0.1, 1e3, 21)
    dets = [ns.Detector('up', 'window', 0.0, 25.0), ns.Detector('dn', 'window', 75.0, 100.0),
            ns.Detector('pt', 'point', x_cm=62.5)]
    modes = [ns.absorption_mode('uni'), ns.absorption_mode('adv', ns.advected())]
    res = ns.kernel(system, modes, dets, omega)
    k = res['K']
    s_m = np.array([1.3, 0.6])
    level = np.median(np.abs(k[:, :, 0])**2)
    noise = np.array([0.2, 0.05, 1.0])*level
    f_hz = omega/TWO_PI
    out = ns.spectra_from_kernel(res, spectra.white_csd(f_hz, s_m),
                                 spectra.white_detector_noise(f_hz, noise))
    s = np.einsum('fim,m,fjm->fij', k, s_m, np.conj(k))
    s[:, np.arange(3), np.arange(3)] += noise
    gam = np.abs(s)**2/(np.real(np.einsum('fii->fi', s))[:, :, None]
                        * np.real(np.einsum('fii->fi', s))[:, None, :])
    assert _rel_point(out['coherence'], gam) <= 1e-12
    assert np.nanmin(out['coherence']) >= 0
    assert np.nanmax(out['coherence']) <= 1+1e-12
    assert np.abs(np.einsum('fii->fi', out['coherence'])-1).max() <= 1e-12
    off = out['coherence'][:, 0, 1]
    assert off.max() < 1-1e-3            # incoherent part is visible
    assert _rel_absmax(out['S_y'], s) <= 1e-13
    _hermitian_psd(out['S_y'])


def test_n3_correlated_rank_one_source_is_coherent(systems):
    """Two fully correlated modes (rank-one explicit S_q, complex
    correlation) without detector noise act as one process: gamma^2 = 1;
    a partially correlated pair gives the closed form."""
    system = systems[FLOW_2G]
    omega = np.geomspace(0.1, 1e3, 9)
    dets = [ns.Detector('f', groups=0), ns.Detector('t', 'window', 50.0, 100.0, groups=1)]
    modes = [ns.absorption_mode('a'), ns.fission_mode('f', groups=1)]
    res = ns.kernel(system, modes, dets, omega)
    a = np.array([1.0, 0.5*np.exp(0.7j)])
    rank1 = np.broadcast_to(np.outer(a, a.conj()), (omega.size, 2, 2))
    out = ns.spectra_from_kernel(res, spectra.explicit_csd(omega/TWO_PI, rank1))
    assert np.abs(out['coherence']-1).max() <= 1e-12
    rho = 0.6*np.exp(-0.4j)
    m = np.array([[1.0, rho*np.sqrt(2.0)], [np.conj(rho)*np.sqrt(2.0), 2.0]])
    out = ns.spectra_from_kernel(res, spectra.explicit_csd(
        omega/TWO_PI, np.broadcast_to(m, (omega.size, 2, 2))))
    s = np.einsum('fim,mn,fjn->fij', res['K'], m, np.conj(res['K']))
    gam = np.abs(s[:, 0, 1])**2/(s[:, 0, 0].real*s[:, 1, 1].real)
    assert _rel_point(out['coherence'][:, 0, 1], gam) <= 1e-12


# ---------------------------------------------------------------- N4

@pytest.mark.parametrize('case', CASES)
def test_n4_kernel_equals_run_case_bitwise(systems, run_cache, case):
    """N4: uniform fast-group absorption mode per unit delta sigma_a (1/cm),
    uniform detector, absolute, no electronics: K equals run_case's g_num
    (and every g_num_by_group column for a group-g-only detector) bit for
    bit on all four shipped cases (the same solve path), as do phi0, the
    critical sigma_a and the per-omega backward error."""
    r = _run(run_cache, case)
    system = systems[case]
    omega = r['omega']
    G = system.G
    dets = ([ns.Detector('u')] if G == 1 else
            [ns.Detector(f'g{g}', groups=g) for g in range(G)])
    res = ns.kernel(system, [ns.absorption_mode('a', groups=0, unit='1/cm')], dets, omega)
    assert np.array_equal(res['omega_rad_s'], omega)
    assert np.array_equal(res['K'][:, 0, 0], r['g_num'])
    assert np.array_equal(system.phi0, np.asarray(r['phi0']).reshape(G, -1))
    assert np.array_equal(res['backward_error'][:, 0], r['backward_error'])
    if case != SEED:
        assert np.array_equal(system.group_values('sigma_a'),
                              np.atleast_1d(r['critical_sigma_a']))
        assert r['g_num_by_group'].shape == (omega.size, G)
        for g in range(G):
            assert np.array_equal(res['K'][:, g, 0], r['g_num_by_group'][:, g])
    lo, hi = system.verified_band_rad_s
    assert (lo, hi) == (float(omega[0]), float(omega[-1]))
    assert not res['below_verified_band'].any() and not res['above_verified_band'].any()


# ---------------------------------------------------------------- N5

def _advected_reference(system, omega, dets_ref):
    """The expm per-cell-source path for the advected absorption mode
    (relative unit): source -sigma_a exp(-i omega x_c/u) phi0 per cell."""
    med, m = system.medium, system.mesh
    x = m.cell_centers
    src = (-med['sigma_a']*np.exp(-1j*omega*x/med['u'])*system.phi0[0])[None, :]
    phi, _ = flowing.steady_source_cell_averages(
        med, system.precursors, m.length, system.loop_time_s, system.return_fraction,
        m, source_n=src, omega=omega)
    phi = np.asarray(phi)
    return np.array([f(phi, m) for f in dets_ref])


N5_DETS = [ns.Detector('u'), ns.Detector('up', 'window', 0.0, 25.0),
           ns.Detector('dn', 'window', 75.0, 100.0), ns.Detector('mid', 'point', x_cm=50.0)]


def _point_ref(phi, m):
    return phi[int(np.floor(50.0/m.cell_widths[0]))]


N5_REF = [lambda p, m: np.mean(p), lambda p, m: _window_mean(p, m, 0.0, 25.0),
          lambda p, m: _window_mean(p, m, 75.0, 100.0), _point_ref]


def test_n5_advected_mode_matches_the_expm_reference(systems):
    """N5: shipped 1-G flowing slab, advected absorption mode
    exp(-i omega x/u): FV kernel vs the expm per-cell-source path within
    2e-2 relative (pointwise, every detector) for omega in
    [0.1, omega_res], omega_res = sqrt(2 lambda u eps/dx), eps = 2e-2."""
    system = systems[FLOW_1G]
    lam = system.precursors[0]['lambda']
    dx = system.mesh.cell_widths[0]
    omega_res = np.sqrt(2*lam*system.u*2e-2/dx)
    assert system.n == 512 and system.u == 20.0
    assert omega_res == pytest.approx(0.5667, abs=1e-4)
    omega = np.geomspace(0.1, omega_res, 6)
    res = ns.kernel(system, [ns.absorption_mode('adv', ns.advected())], N5_DETS, omega)
    for k, w in enumerate(omega):
        ref = _advected_reference(system, w, N5_REF)
        assert _rel_point(res['K'][k, :, 0], ref) <= 2e-2, w
    assert res['backward_error'].max() <= 1e-10


def test_n5_advected_mode_first_order_convergence():
    """N5: observed order >= 0.9 on 512/1024/2048 cells at 0.3 rad/s for
    every detector (first-order upwind precursor transport)."""
    mat = _case(FLOW_1G)['material']['config']
    flow = _case(FLOW_1G)['flowing']['config']
    errs = []
    for n in (512, 1024, 2048):
        system = ns.flowing_system(slab_1d(100.0, n), mat['medium'], mat['precursors'],
                                   flow['loop_time_s'], flow['return_fraction'],
                                   verified_band_rad_s=(0.1, 1e3))
        k = ns.kernel(system, [ns.absorption_mode('adv', ns.advected())], N5_DETS, [0.3])['K']
        ref = _advected_reference(system, 0.3, N5_REF)
        errs.append(np.abs(k[0, :, 0]-ref)/np.abs(ref))
    errs = np.array(errs)
    order = np.log2(errs[:-1]/errs[1:])
    assert np.all(order >= 0.9), order


# ---------------------------------------------------------------- N5 flag

OMEGA_RES_SHIPPED = 0.5666801567021735   # sqrt(2 x 0.0784 x 20 x 2e-2/(100/512))


def test_n5_advected_flag_bound_of_the_shipped_slabs(systems):
    """REV-a7f570d-02: omega_res = sqrt(2 lambda u eps/dx) (eps = 2e-2,
    lambda the smallest decay constant, dx the largest cell), computed here
    for the shipped flowing slabs (lambda = 0.0784 /s, u = 20 cm/s,
    dx = 100/512 cm): 0.5666801567021735 rad/s; the stagnant seed has no
    bound (None)."""
    want = np.sqrt(2*0.0784*20.0*2e-2/(100.0/512))
    assert want == pytest.approx(OMEGA_RES_SHIPPED, rel=1e-15, abs=0)
    for case in (FLOW_1G, FLOW_2G, LOOP_1G):
        rec = ns.advected_omega_res(systems[case])
        assert rec['omega_res_rad_s'] == pytest.approx(want, rel=1e-15, abs=0)
        assert (rec['eps'], rec['lambda_per_s'], rec['u_cm_s']) == (2e-2, 0.0784, 20.0)
        assert rec['dx_cm'] == 100.0/512
        assert 'sqrt(2 lambda u eps/dx)' in rec['formula']
    assert ns.advected_omega_res(systems[SEED]) is None


@pytest.mark.parametrize('case', [FLOW_1G, FLOW_2G, LOOP_1G])
def test_n5_advected_flag_marks_omega_above_the_bound(systems, case):
    """The per-(omega, mode) flag advected_above_omega_res equals
    omega > omega_res for every mode with an advected term (alone or
    combined with other terms, in any position) and is False for every
    other mode; spectra_from_kernel carries the flag and its record."""
    system = systems[case]
    g1 = system.G-1
    omega = np.array([0.1, 0.3, OMEGA_RES_SHIPPED*(1-1e-9), OMEGA_RES_SHIPPED*(1+1e-9),
                      1.0, 10.0, 1e3])
    modes = [ns.absorption_mode('uni'), ns.absorption_mode('adv', ns.advected(), groups=g1),
             ns.combined_mode('mix', ns.absorption_mode('a', ns.window(0.0, 40.0)),
                              ns.fission_mode('f', ns.advected(), groups=g1)),
             ns.source_mode('src_adv', ns.advected()), ns.fission_mode('fg', ns.gaussian(50.0, 9.0))]
    dets = [ns.Detector('u', groups=0 if system.G == 2 else None)]
    res = ns.kernel(system, modes, dets, omega)
    flag = res['advected_above_omega_res']
    assert flag.shape == (omega.size, len(modes)) and flag.dtype == bool
    above = omega > OMEGA_RES_SHIPPED
    assert above.tolist() == [False]*3+[True]*4
    for m, adv in enumerate([False, True, True, True, False]):
        assert flag[:, m].tolist() == (above if adv else np.zeros(omega.size, bool)).tolist()
    assert [d['advected'] for d in res['modes']] == [False, True, True, True, False]
    rec = res['advected_omega_res']
    assert rec['modes'] == ['adv', 'mix', 'src_adv']
    assert not res['below_verified_band'].any() and not res['above_verified_band'].any()
    out = ns.spectra_from_kernel(res, spectra.white_csd(omega/TWO_PI, np.ones(len(modes))))
    assert np.array_equal(out['advected_above_omega_res'], flag)
    assert out['advected_omega_res'] == rec


def test_n5_advected_flag_without_advected_modes_or_on_a_stagnant_system(systems):
    """No advected term, no flag: all False on a flowing system; a
    stagnant system (no advected shape possible) has all False and no
    bound record."""
    omega = np.geomspace(0.1, 1e3, 5)
    res = ns.kernel(systems[FLOW_1G], [ns.absorption_mode('a'), ns.fission_mode('f')],
                    [ns.Detector('u')], omega)
    assert res['advected_above_omega_res'].shape == (5, 2)
    assert not res['advected_above_omega_res'].any()
    assert res['advected_omega_res']['modes'] == []
    seed = ns.kernel(systems[SEED], [ns.absorption_mode('a'), ns.source_mode('s')],
                     [ns.Detector('u')], [1e-3, 1.0, 1e3])
    assert seed['advected_above_omega_res'].shape == (3, 2)
    assert not seed['advected_above_omega_res'].any()
    assert seed['advected_omega_res'] is None


def test_n5_advected_flag_without_precursors_flags_every_omega():
    """A flowing system without precursor families has no N5 bound
    (lambda undefined): every omega of an advected mode is flagged, other
    modes are not."""
    mat = _case(FLOW_1G)['material']['config']
    system = ns.flowing_system(slab_1d(100.0, 64), mat['medium'], [], 8.0, 1.0,
                               verified_band_rad_s=(0.1, 1e3))
    assert system.C == 0
    omega = np.geomspace(0.1, 1e3, 4)
    res = ns.kernel(system, [ns.absorption_mode('adv', ns.advected()), ns.absorption_mode('a')],
                    [ns.Detector('u')], omega)
    assert res['advected_above_omega_res'][:, 0].all()
    assert not res['advected_above_omega_res'][:, 1].any()
    rec = res['advected_omega_res']
    assert rec['omega_res_rad_s'] is None and rec['lambda_per_s'] is None
    assert rec['modes'] == ['adv']


def test_n5_advected_bound_inputs_smallest_lambda_largest_cell_and_eps(systems):
    """The bound's inputs: the SMALLEST decay constant of several families,
    the LARGEST width of a graded mesh, and the eps argument (sqrt scaling;
    eps <= 0 or non-finite refused)."""
    from msrnoise.mesh import Mesh1D
    base = systems[FLOW_1G]
    w = np.array([1.0]*50+[2.5]*20)
    m = Mesh1D(np.cumsum(w)-w/2, w, float(w.sum()))
    prec = [{'beta': 0.002, 'lambda': 0.5}, {'beta': 0.003, 'lambda': 0.0311},
            {'beta': 0.001, 'lambda': 3.0}]
    phi0 = np.ones((1, m.n_cells))
    s = ns.NoiseSystem('flowing', m, base.medium, prec, phi0, (0.1, 1e3))
    rec = ns.advected_omega_res(s)
    assert (rec['lambda_per_s'], rec['dx_cm']) == (0.0311, 2.5)
    want = np.sqrt(2*0.0311*20.0*2e-2/2.5)
    assert rec['omega_res_rad_s'] == pytest.approx(want, rel=1e-15, abs=0)
    rec5 = ns.advected_omega_res(s, eps=5e-3)
    assert rec5['omega_res_rad_s'] == pytest.approx(want/2, rel=1e-15, abs=0)
    assert rec5['eps'] == 5e-3
    for eps in (0.0, -1e-2, np.nan, np.inf):
        with pytest.raises(ValueError):
            ns.advected_omega_res(s, eps=eps)


# ---------------------------------------------------------------- N6

N6_SCALES = (3.7, 0.37, 7.1)
N6_TOL = 2e-13      # owner decision 2026-10-06: per frequency, 2e-13


def _n6_per_frequency(base, scaled, c, n_own):
    """Worst over frequency of the per-frequency relative change of each
    block of S_y: own x own (invariant), absolute x absolute (x c^2), own x
    absolute (x c); each with the abs-max of that block at that frequency
    as the denominator; and the APSD pointwise."""
    worst = 0.0
    o, a = slice(0, n_own), slice(n_own, None)
    for k in range(base['S_y'].shape[0]):
        b, s = base['S_y'][k], scaled['S_y'][k]
        worst = max(worst, _rel_absmax(s[o, o], b[o, o]), _rel_absmax(s[a, a], c**2*b[a, a]),
                    _rel_absmax(s[o, a], c*b[o, a]))
    worst = max(worst, _rel_point(scaled['apsd'][:, o], base['apsd'][:, o]),
                _rel_point(scaled['apsd'][:, a], c**2*base['apsd'][:, a]))
    return worst


def _n6_setup(system):
    G = system.G
    g1 = 1 if G == 2 else 0
    grp = (lambda g: g) if G == 2 else (lambda g: None)
    modes = [ns.absorption_mode('a'), ns.absorption_mode('w', ns.window(30.0, 55.0), groups=g1),
             ns.fission_mode('f', ns.gaussian(60.0, 9.0), groups=g1)]
    adv = ([ns.absorption_mode('adv', ns.advected(), groups=g1),
            ns.fission_mode('advf', ns.advected(), groups=g1)]
           if system.kind == 'flowing' else [])
    dets = [ns.Detector('own_u', groups=grp(0), normalization='own'),
            ns.Detector('own_w', 'window', 5.0, 35.0, groups=grp(g1), normalization='own',
                        electronics=dict(gain=1.5, time_constant_s=0.01)),
            ns.Detector('own_p', 'point', x_cm=30.1, groups=grp(g1), normalization='own'),
            ns.Detector('abs_u', groups=grp(0)),
            ns.Detector('abs_p', 'point', x_cm=77.0, groups=grp(g1))]
    return modes, adv, dets


@pytest.mark.parametrize('case', CASES)
def test_n6_own_spectra_are_invariant_absolute_scale_by_c2(systems, case):
    """N6 gate (i) on configuration A-i (owner, 2026-10-25, card
    TASK-20261025-01 P1, "Both": this committed test, its grids, scales,
    metric and assertions unchanged, is the plain per-frequency gate on its
    2026-10-06 scope; the componentwise gate (ii) of the same decision runs
    on the same configuration in test_n6_componentwise_gate_a, which also
    takes the advected modes over the whole band).

    N6 (owner decision 2026-10-06: judged PER FREQUENCY, tolerance
    2e-13; the preregistered 1e-14 had no stated metric): phi0 -> c phi0
    (c = 3.7, 0.37, 7.1) leaves the 'own' spectra of absorption and fission
    modes unchanged and scales the 'absolute' spectra by c^2 (own x
    absolute by c), per frequency (block abs-max at each omega; APSD
    pointwise), over the case's verified band. Advected modes are judged
    on their verified range [0.1, omega_res] (the N5 flag marks the rest).
    The test's metric is combined: at each omega the block abs-max (own x
    own, absolute x absolute, own x absolute) together with the APSD
    pointwise, worst over c and frequency. Measured on the gated ranges
    with this configuration (native, Haswell the same to 2 digits, 6
    threads): seed 5.9e-15, flowing non-advected 1.7e-14 (1-G slab),
    9.3e-15 (2-G), 1.3e-14 (loop); advected on [0.1, omega_res] (5 log
    points) <= 9.0e-15.

    Not gated, recorded EXAMPLES (not bounds): the advected modes of this
    configuration (_n6_setup, c = 3.7, 0.37, 7.1) over the whole band
    [0.1, 1e3] rad/s, in the test's combined metric (block abs-max alone in
    parentheses):
      11 log points: 1.3e-13 (3.4e-14) 1-G, c = 0.37; 3.7e-13 (2.7e-13)
        2-G, c = 7.1; 1.9e-13 (4.9e-14) loop, c = 3.7;
      21 log points: 2.9e-13 1-G, c = 0.37; 7.8e-13 2-G, c = 3.7; 1.15e-12
        loop, c = 3.7, at the own point detector at 30.1 cm, 2.51 rad/s.
    The 21-point grid contains 2.51 rad/s, where k L = 4 pi and the uniform
    detector's response to exp(-i k x) nearly cancels. These frequencies
    lie above omega_res (flagged), and the owner accepted this scope
    (2026-10-06). The plain relative error has no bound as a response
    cancels, so other grids or detectors can give larger values. Since
    2026-10-25 these runs are judged by gate (ii)
    (test_n6_componentwise_gate_a, test_n6_wider_probe_grid), not here.

    Scope (REV-fc59e6f-01): N6 at 2e-13 holds for responses that do not
    cancel, on the tested configurations above. The advected excess is a
    CANCELLATION effect, not the upwind precursor limit that omega_res
    encodes: a relative error measures roundoff of the response's terms
    divided by |response|, which grows like (term scale)/|response| where
    the detector's response nearly cancels (k L = 4 pi for the uniform
    detector). It happens to lie above omega_res. A non-advected
    cancelling shape does the same inside the band, without any flag: an
    explicit cos(4 pi x/L) absorption mode with an 'own' uniform detector
    exceeds 2e-13, for example 1.1e-11 1-G, 1.0e-12 loop, 2.6e-12 2-G (the
    verifier's configuration) and 3.7e-10 1-G, 2.1e-10 loop, 1.1e-9 2-G,
    O(1) on the uniform stagnant seed, where the response cancels to
    roundoff (the configuration of
    test_n6_cancelling_response_is_recorded_not_gated, now
    test_n6_cancelling_response_is_gated_scale_aware: 11 log points over
    the band, c = 3.7, 0.37, 7.1), while its error relative to the response
    to |shape| stays at roundoff (<= 6.7e-16). Since 2026-10-25 that
    configuration is judged by gate (ii)."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 11)
    modes, adv, dets = _n6_setup(system)
    runs = [(modes, omega)]
    if adv:
        res = ns.advected_omega_res(system)['omega_res_rad_s']
        runs.append((adv, np.geomspace(lo, res, 5)))
    for ms, w in runs:
        s_q = spectra.white_csd(w/TWO_PI, np.linspace(1.0, 0.2, len(ms)))
        k_base = ns.kernel(system, ms, dets, w)
        assert not k_base['advected_above_omega_res'].any()
        base = ns.spectra_from_kernel(k_base, s_q)
        for c in N6_SCALES:
            scaled = ns.spectra_from_kernel(ns.kernel(system.scaled(c), ms, dets, w), s_q)
            assert _n6_per_frequency(base, scaled, c, 3) <= N6_TOL, (c, [m.name for m in ms])


@pytest.mark.parametrize('case', CASES)
def test_n6_cancelling_response_is_gated_scale_aware(systems, case, record_property):
    """N6, configuration B (owner, 2026-10-25, card TASK-20261025-01 P1,
    B72 item 3; until then test_n6_cancelling_response_is_recorded_not_gated,
    REV-fc59e6f-01, 0a766d9): an explicit cos(4 pi x/L) absorption mode
    (last group, relative) seen by an 'own' uniform detector cancels inside
    the verified band (|K| below 1e-4 of the response to |cos(4 pi x/L)|) and
    carries no flag. It is now JUDGED by gate (ii) alone, the componentwise
    value e_K = |K(c phi0) - s_d K|/(s_d T) <= 2e-13 for every (detector,
    mode) entry of the kernel (modes cos and abscos; detectors own_u, abs_u
    and the node points own_node, abs_node at 12.5 cm, a node of the shape),
    over 11 log points of the band, c = 3.7, 0.37, 7.1. Spectra are not
    judged here (one S_q over both modes would hide the cancellation behind
    abscos). Recorded, not judged: the plain per-frequency value of the
    2026-10-06 metric (one detector, so pointwise; the examples of record
    3.7e-10 1-G, 1.1e-9 2-G, 2.1e-10 loop, O(1) on the seed); the pointwise
    kernel value; the forward-term value of B72 item 1 (superseded by
    OQ-1 (c)); the tightness min T/|K|. Kept as asserted: the cancellation
    precondition, the flags, finiteness, the scaling acting (REV-cf736c5-01:
    the 'absolute' uniform detector's K of the |shape| mode becomes c K,
    pointwise 1e-13, so a scaled() that left phi0 unchanged fails here), and
    the mechanism, the change relative to the response to |shape|, <= 1e-14
    for the uniform detectors (recorded as n6_B_shape_relative; measured
    <= 6.7e-16 at 0a766d9). The structural checks S0-S5 of the scale hold
    on every entry."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 11)
    modes, det = _n6_cancelling_setup(system)
    out = _n6_config(system, modes, det, omega, N6_SCALES, label=f'{case} B')
    base = out['base']
    k_b, a_b = base['K'][:, 0], base['K'][:, 1]
    assert np.max(np.abs(k_b[:, 0])/np.abs(k_b[:, 1])) < 1e-4
    assert not base['below_verified_band'].any() and not base['above_verified_band'].any()
    assert not base['advected_above_omega_res'].any()
    plain, shape_relative = 0.0, 0.0
    for c in N6_SCALES:
        scaled = out['scaled_K'][c]
        k_s, a_s = scaled[:, 0], scaled[:, 1]
        assert np.all(np.isfinite(scaled))
        # the scaling acted: absolute K of the non-cancelling |shape| mode -> c K
        assert np.max(np.abs(a_s[:, 1]-c*a_b[:, 1])/np.abs(c*a_b[:, 1])) <= 1e-13
        p_b, p_s = np.abs(k_b[:, 0])**2, np.abs(k_s[:, 0])**2
        plain = max(plain, float(np.max(np.abs(p_s-p_b)/p_b)))
        shape_relative = max(shape_relative,
                             float(np.max(np.abs(k_s[:, 0]-k_b[:, 0])/np.abs(k_b[:, 1]))),
                             float(np.max(np.abs(a_s[:, 0]-c*a_b[:, 0])/np.abs(c*a_b[:, 1]))))
    rec = dict(n6_B_scale_aware_kernel=out['e_K'][0],
               n6_B_scale_aware_by_detector=out['by_detector'],
               n6_B_plain_apsd_pointwise=plain,
               n6_B_shape_relative=shape_relative,
               n6_B_plain_kernel_pointwise=out['plain_kernel'][0],
               n6_B_forward_scale=out['forward'][0],
               n6_B_tightness_min=_n6_tightness(out),
               n6_B_worst=f'kernel {out["e_K"][1]}',
               **_n6_structural_records(out))
    _n6_record(record_property, case, rec)
    assert shape_relative <= 1e-14
    _n6_assert_gate_ii(out, spectra_judged=False)
    _n6_assert_structural(out)


@pytest.mark.parametrize('case', [SEED, FLOW_2G, LOOP_1G])
def test_n6_source_mode_scaling(systems, case):
    """N6, source modes (documented): an external source does not scale
    with phi0, so under phi0 -> c phi0 its 'absolute' spectra are unchanged
    and its 'own' spectra (delta y / y0, y0 -> c y0) scale by 1/c^2; per
    frequency (APSD pointwise) within 2e-13 (measured <= 8.0e-16). Gate (i)
    on configuration C-i (owner, 2026-10-25, card TASK-20261025-01 P1,
    "Both"; unchanged); gate (ii) on the same configuration is
    test_n6_componentwise_source_modes."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 7)
    grp = 0 if system.G == 2 else None
    dets = [ns.Detector('own', groups=grp, normalization='own'), ns.Detector('abs', groups=grp)]
    s_q = spectra.white_csd(omega/TWO_PI, 1.0)
    modes = [ns.source_mode('s', ns.window(10.0, 30.0))]
    base = ns.spectra_from_kernel(ns.kernel(system, modes, dets, omega), s_q)
    for c in N6_SCALES:
        scaled = ns.spectra_from_kernel(ns.kernel(system.scaled(c), modes, dets, omega), s_q)
        assert _rel_point(scaled['apsd'][:, 0], base['apsd'][:, 0]/c**2) <= N6_TOL
        assert _rel_point(scaled['apsd'][:, 1], base['apsd'][:, 1]) <= N6_TOL


# ------------------------------------------ N6 gate (ii): the componentwise scale
#
# Owner, 2026-10-25 (card TASK-20261025-01 P1; backlog B72, REV-fc59e6f-01;
# OQ-1 (c) and "Both"), before any result: N6 is judged by two gates, each at
# N6_TOL = 2e-13. Gate (i) is the 2026-10-06 plain per-frequency metric on its
# decided scope (non-advected modes over the whole band, advected modes on
# [0.1, omega_res], source modes): the two committed tests above, unchanged.
# Gate (ii), below, everywhere: the change of each kernel entry under
# phi0 -> c phi0 over the componentwise scale of the solve that produced it,
#
#     T[k, d, m] = |E_d(omega_k)| nu_d |y_kd|^T (|A_k| |x_km| + |b_km|),
#     y_kd = A_k^{-T} r_d (a transposed solve, never 'H'),
#
# A_k the full neutron-precursor block (operators.noise_block for the stagnant
# seed, flowing.coupled_block for the flowing cases, built here), x_km the
# route's computed state (noise_sim.mode_responses), b_km its right-hand side
# (Mode.forcing), r_d the detector row built here, nu_d = 1/y0_d ('own') or 1
# ('absolute') and E_d the electronics. K = E nu r^T x and
# r^T (x_hat - x) = y^T (A x_hat - b), so the computed kernel misses the exact
# one by at most w_be T (w_be the solve's componentwise backward error),
# wherever the cancellation lies: in the detector functional, in the solve or
# near the critical pole. The block and the row do not depend on phi0, so y is
# the same for S and S.scaled(c), and T scales like s_d |K|.
#
#     e_K = |K(c phi0) - s_d K|/(s_d T),
#     e_S = |S_y(c phi0) - s_d s_e S_y|/(s_d s_e T |S_q| T^T),
#
# s_d the reference factor (absorption and fission modes 1 'own', c
# 'absolute'; source modes 1/c, 1). 0/0 = 0, x/0 = +inf, NaN fails.

N6_SCALES_D = N6_SCALES+(1.0000001, 1024.0)
N6_SOURCE_CASES = (SEED, FLOW_2G, LOOP_1G)     # configuration C, as test_n6_source_mode_scaling
N6_NODE_CM = 12.5          # a node of cos(4 pi x/L), L = 100 cm
N6_S0_TOL = 1e-13          # S0: backward error of the transposed solve against A^T
N6_S1_TOL = 1e-12          # S1: |E nu y^T b - K| <= 1e-12 T
N6_S234_TOL = 1e-12        # S2-S4: T >= (1 - 1e-12) |K|, F, G_adj
N6_S5_TOL = 1e-6           # S5: T(S.scaled(c)) = s_d T(S)
N6_S6_TOL = 1e-6           # S6: sparse T against the dense T_d
N6_S6_KAPPA_TOL = 1e-6     # S6 precondition: 10 kappa_1 eps
N6_S6_FLOW_OMEGA = (0.1, 2.5132741228718345, 1e3)
N6_EPS = 2.0**-52


def _n6_ratio(num, den):
    """num/den entrywise with the zero convention: 0/0 = 0, x/0 = +inf for
    x > 0; a NaN numerator or denominator gives NaN."""
    num, den = np.broadcast_arrays(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    out = np.full(num.shape, np.nan)
    pos = den > 0
    out[pos] = num[pos]/den[pos]
    zero = den == 0
    out[zero & (num == 0)] = 0.0
    out[zero & (num > 0)] = np.inf
    return out


def _n6_track(out, key, values, locate, kind='max'):
    """out[key] = (worst, location), the largest (kind 'max') or smallest
    ('min') of values over this and earlier calls; a NaN is the worst."""
    v = np.asarray(values, dtype=float)
    nan = np.isnan(v)
    if nan.any():
        i = np.unravel_index(int(np.argmax(nan)), v.shape)
        new = (float('nan'), locate(i))
    else:
        i = np.unravel_index(int(np.argmax(v) if kind == 'max' else np.argmin(v)), v.shape)
        new = (float(v[i]), locate(i))
    old = out.get(key)
    if (old is None or np.isnan(new[0])
            or (not np.isnan(old[0]) and (new[0] > old[0] if kind == 'max' else new[0] < old[0]))):
        out[key] = new


def _n6_block(system, omega):
    """A(omega): the full neutron-precursor block that both routes judge
    their state against (noise_sim.py _solve_stagnant/_solve_flowing), csc."""
    if system.kind == 'stagnant':
        a = operators.noise_block(system.mesh, system.medium, system.precursors, omega)
    else:
        a = flowing.coupled_block(system.mesh, system.medium, system.precursors, omega,
                                  system.loop_time_s, system.return_fraction,
                                  left=system.faces[0], right=system.faces[1])
    return a.tocsc()


def _n6_row(system, det):
    """r_d (N,), real: w_d[g] rho_d on the flux rows of group g, 0 on the
    precursor rows; rho_d the volume weights (uniform), this module's cell
    overlaps (window) or the unit vector of the point's cell. No
    normalization, no electronics."""
    m, G, n, C = system.mesh, system.G, system.n, system.C
    if det.kind == 'uniform':
        rho = m.cell_volumes/m.cell_volumes.sum()
    elif det.kind == 'window':
        o = _overlap(m, det.x_lo_cm, det.x_hi_cm)
        rho = o/o.sum()
    else:
        k = det.cell(m)
        dx = m.cell_widths[0]
        assert np.all(m.cell_widths == dx) and k == int(np.floor(det.x_cm/dx))
        rho = np.zeros(n)
        rho[k] = 1.0
    w = det.group_weights(G)
    r = np.zeros(n*(G+C))
    for g in range(G):
        r[g*n:(g+1)*n] = w[g]*rho
    return r


def _n6_rhs(system, mode, omega):
    """b (N,) = [b_n; b_C, or 0 without a precursor part]."""
    b_n, b_c = mode.forcing(system, omega)
    nG = system.n*system.G
    b = np.zeros(system.n*(system.G+system.C), dtype=complex)
    b[:nG] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[nG:] = np.asarray(b_c).ravel()
    return b


def _n6_importance(a, rows):
    """Y (N, D), y_d = A^{-T} r_d by one splu and transposed solves, and S0:
    each one's componentwise backward error against A^T,
    max_i |A^T y - r|_i/(|A|^T |y| + |r|)_i."""
    rt = np.asarray(rows.T, dtype=complex)
    y = splu(a).solve(rt, trans='T').reshape(rt.shape)
    at = a.T.tocsr()
    be = _n6_ratio(np.abs(at@y-rt), abs(at)@np.abs(y)+np.abs(rt)).max(axis=0)
    return y, be


def _n6_nu(system, dets):
    """nu_d: 1/y0_d for 'own' (y0_d = d.steady(system)), 1 for 'absolute'."""
    return np.array([1/d.steady(system) if d.normalization == 'own' else 1.0 for d in dets])


def _n6_reference(dets, c, source):
    """s_d(c), K(c phi0) = s_d K: absorption and fission modes 1 ('own') and
    c ('absolute'); source modes 1/c and 1."""
    own, absolute = (1/c, 1.0) if source else (1.0, c)
    return np.array([own if d.normalization == 'own' else absolute for d in dets])


def _n6_terms(system, modes, dets, omega, imps):
    """On each omega_k with its (A_k, Y_k), from the system's own state,
    forcing and nu: T (F, D, M), the second route E nu y^T b (S1), the
    forward terms F = |E| nu sum_i |r_i| |x_i| (S3, B72 item 1's scale) and
    the adjoint terms G_adj = |E| nu sum_j |y_j| |b_j| (S4); and the route's
    recorded backward error (F, M)."""
    nu = _n6_nu(system, dets)
    rows_abs = np.abs(np.array([_n6_row(system, d) for d in dets]))
    M = len(modes)
    shape = (len(omega), len(dets), M)
    T, F, G = np.empty(shape), np.empty(shape), np.empty(shape)
    K2 = np.empty(shape, dtype=complex)
    be = np.empty((len(omega), M))
    for k, w in enumerate(omega):
        a, y = imps[k]
        r = ns.mode_responses(system, modes, w)
        x = np.concatenate([r['delta_phi'].reshape(M, -1), r['delta_c'].reshape(M, -1)],
                           axis=1).T                                   # (N, M)
        b = np.array([_n6_rhs(system, m, w) for m in modes]).T         # (N, M)
        e = np.array([complex(d.electronics_factor(w)) for d in dets])
        fac = np.abs(e)*nu
        ya = np.abs(y).T
        T[k] = fac[:, None]*(ya@(abs(a)@np.abs(x)+np.abs(b)))
        K2[k] = (e*nu)[:, None]*(y.T@b)
        F[k] = fac[:, None]*(rows_abs@np.abs(x))
        G[k] = fac[:, None]*(ya@np.abs(b))
        be[k] = r['backward_error']
    return dict(T=T, K2=K2, F=F, G=G, backward_error=be)


def _n6_plain_a(base, scaled, c):
    """Gate (i)'s metric on configuration A (three 'own' detectors first)."""
    return _n6_per_frequency(base, scaled, c, 3)


def _n6_plain_c(base, scaled, c):
    """Gate (i)'s rule on configuration C (test_n6_source_mode_scaling)."""
    return max(_rel_point(scaled['apsd'][:, 0], base['apsd'][:, 0]/c**2),
               _rel_point(scaled['apsd'][:, 1], base['apsd'][:, 1]))


def _n6_config(system, modes, dets, omega, scales, *, source=False, s_q=None, plain=None,
               label=''):
    """Gate (ii) on one configuration: the kernel on S and on S.scaled(c) for
    every c, and, from (A_k, Y_k) per omega, T and the values e_K (and e_S
    with s_q), the plain values recorded beside them (gate (i)'s metric
    through plain, the pointwise kernel value, the forward-term value), the
    tightness min T/|K| and the structural checks S0-S5. Each entry is
    (value, location)."""
    omega = np.asarray(omega, dtype=float)
    rows = np.array([_n6_row(system, d) for d in dets])
    imps, s0 = [], []
    for w in omega:
        a = _n6_block(system, w)
        y, be = _n6_importance(a, rows)
        imps.append((a, y))
        s0.append(be)
    base = ns.kernel(system, modes, dets, omega)
    K = base['K']
    t = _n6_terms(system, modes, dets, omega, imps)
    T = t['T']

    def at_k(c):
        at = 'base' if c is None else f'c={c!r}'
        return lambda i: (f'{label} {at} detector={dets[i[1]].name} '
                          f'mode={modes[i[2]].name} omega={float(omega[i[0]])!r}')

    def at_s(c):
        return lambda i: (f'{label} c={c!r} pair={dets[i[1]].name}x{dets[i[2]].name} '
                          f'omega={float(omega[i[0]])!r}')

    out = dict(base=base, scaled_K={}, by_detector={}, c1024_bitwise=None)
    _n6_track(out, 'S0', np.array(s0),
              lambda i: f'{label} detector={dets[i[1]].name} omega={float(omega[i[0]])!r}')
    _n6_track(out, 'S1', _n6_ratio(np.abs(t['K2']-K), T), at_k(None))
    _n6_track(out, 'S2', _n6_ratio(T, np.abs(K)), at_k(None), 'min')
    _n6_track(out, 'S3', _n6_ratio(T, t['F']), at_k(None), 'min')
    _n6_track(out, 'S4', _n6_ratio(T, t['G']), at_k(None), 'min')
    _n6_track(out, 'route_backward_error', t['backward_error'],
              lambda i: f'{label} mode={modes[i[1]].name} omega={float(omega[i[0]])!r}')
    if s_q is not None:
        s_b = ns.spectra_from_kernel(base, s_q)
        ts = np.einsum('kdm,kmn,ken->kde', T, np.abs(np.asarray(s_q)), T)
    by_det, by_entry = {}, {}
    for c in scales:
        sys_c = system.scaled(c)
        res_c = ns.kernel(sys_c, modes, dets, omega)
        k_c = res_c['K']
        out['scaled_K'][c] = k_c
        s = _n6_reference(dets, c, source)[None, :, None]
        diff = np.abs(k_c-s*K)
        e_k = _n6_ratio(diff, s*T)
        _n6_track(out, 'e_K', e_k, at_k(c))
        for j, d in enumerate(dets):
            _n6_track(by_det, d.name, e_k[:, j], lambda i: '')
            for mi, m in enumerate(modes):
                _n6_track(by_entry, f'{d.name}/{m.name}', e_k[:, j, mi], lambda i: '')
        plain_k = _n6_ratio(diff, np.abs(s*K))
        plain_k[K == 0] = np.inf
        _n6_track(out, 'plain_kernel', plain_k, at_k(c))
        _n6_track(out, 'forward', _n6_ratio(diff, s*t['F']), at_k(c))
        t_c = _n6_terms(sys_c, modes, dets, omega, imps)['T']
        _n6_track(out, 'S5', _n6_ratio(np.abs(t_c-s*T), s*T), at_k(c))
        if c == 1024.0:
            out['c1024_bitwise'] = bool(np.array_equal(k_c, s*K))
        if s_q is not None:
            s_c = ns.spectra_from_kernel(res_c, s_q)
            ss = s[:, :, 0][:, :, None]*s[:, :, 0][:, None, :]
            _n6_track(out, 'e_S', _n6_ratio(np.abs(s_c['S_y']-ss*s_b['S_y']), ss*ts), at_s(c))
            if plain is not None:
                _n6_track(out, 'plain_gate_i', [plain(s_b, s_c, c)], lambda i: f'{label} c={c!r}')
    out['by_detector'] = {name: v[0] for name, v in by_det.items()}
    out['by_entry'] = {name: v[0] for name, v in by_entry.items()}
    return out


def _n6_dense(system, modes, dets, omega, label=''):
    """S6: T by the sparse route against T_d = |E| nu |y_d|^T (|A_d| |x_d| +
    |b|) from the dense inverse of A_d = A.todense() (x_d = A^-1 b,
    y_d = A^-T r), with kappa_1 = ||A_d||_1 ||A^-1||_1 per omega."""
    rows = np.array([_n6_row(system, d) for d in dets])
    nu = _n6_nu(system, dets)
    out, kappa_eps = {}, []
    for w in omega:
        a = _n6_block(system, w)
        y, _ = _n6_importance(a, rows)
        T = _n6_terms(system, modes, dets, [w], [(a, y)])['T'][0]
        a_d = np.asarray(a.todense())
        a_inv = np.linalg.inv(a_d)
        kappa_eps.append(float(np.linalg.norm(a_d, 1)*np.linalg.norm(a_inv, 1)*N6_EPS))
        b = np.array([_n6_rhs(system, m, w) for m in modes]).T
        x_d, y_d = a_inv@b, a_inv.T@rows.T
        e = np.array([complex(d.electronics_factor(w)) for d in dets])
        t_d = (np.abs(e)*nu)[:, None]*(np.abs(y_d).T@(np.abs(a_d)@np.abs(x_d)+np.abs(b)))
        _n6_track(out, 'S6', _n6_ratio(np.abs(T-t_d), t_d),
                  lambda i: (f'{label} detector={dets[i[0]].name} mode={modes[i[1]].name} '
                             f'omega={float(w)!r}'))
    out['kappa1_eps'] = kappa_eps
    return out


def _n6_tightness(out):
    """min T/|K| with its location, and gate (ii)'s resolution 2e-13 min T/|K|,
    the smallest relative kernel error it can see there."""
    v, where = out['S2']
    return dict(min_T_over_K=v, at=where, resolution=N6_TOL*v)


def _n6_structural_records(*outs):
    def worst(key, kind):
        vals = [o[key] for o in outs if key in o]
        keyf = (lambda p: (np.isnan(p[0]), p[0])) if kind == 'max' else (
            lambda p: (np.isnan(p[0]), -p[0]))
        return max(vals, key=keyf)[0]
    return dict(n6_S0_transposed_backward_error_max=worst('S0', 'max'),
                n6_S1_two_routes_max=worst('S1', 'max'),
                n6_S2_T_over_K_min=worst('S2', 'min'),
                n6_S3_T_over_forward_min=worst('S3', 'min'),
                n6_S4_T_over_adjoint_min=worst('S4', 'min'),
                n6_S5_homogeneity_max=worst('S5', 'max'),
                n6_route_backward_error_max=worst('route_backward_error', 'max'))


def _n6_worst(outs, key):
    """(value, location) of the largest entry key over the outs (NaN first)."""
    vals = [o[key] for o in outs if key in o]
    return max(vals, key=lambda p: (np.isnan(p[0]), p[0])) if vals else (None, None)


def _n6_record(record_property, case, rec):
    for k, v in rec.items():
        record_property(k, v)
        print(f'{case}: {k} = {v}')


def _n6_assert_gate_ii(*outs, spectra_judged=True):
    for out in outs:
        assert out['e_K'][0] <= N6_TOL, out['e_K']
        if spectra_judged:
            assert out['e_S'][0] <= N6_TOL, out['e_S']


def _n6_assert_structural(*outs):
    for out in outs:
        assert out['S0'][0] <= N6_S0_TOL, out['S0']
        assert out['S1'][0] <= N6_S1_TOL, out['S1']
        assert out['S2'][0] >= 1-N6_S234_TOL, out['S2']
        assert out['S3'][0] >= 1-N6_S234_TOL, out['S3']
        assert out['S4'][0] >= 1-N6_S234_TOL, out['S4']
        assert out['S5'][0] <= N6_S5_TOL, out['S5']


def _n6_cancelling_setup(system):
    """Configuration B: modes cos (explicit cos(4 pi x_c/L), absorption,
    relative, last group) and abscos (|cos|); detectors own_u, abs_u
    (uniform) and own_node, abs_node (the point 12.5 cm, a node of the shape;
    the cell on the face's right), last group for 2-G."""
    g = system.G-1
    x, length = system.mesh.cell_centers, system.mesh.length
    assert length == 100.0                     # 12.5 cm is a node of the shape
    shape = np.cos(4*np.pi*x/length)
    modes = [ns.absorption_mode('cos', ns.explicit(shape), groups=g),
             ns.absorption_mode('abscos', ns.explicit(np.abs(shape)), groups=g)]
    grp = g if system.G == 2 else None
    dets = [ns.Detector('own_u', groups=grp, normalization='own'), ns.Detector('abs_u', groups=grp),
            ns.Detector('own_node', 'point', x_cm=N6_NODE_CM, groups=grp, normalization='own'),
            ns.Detector('abs_node', 'point', x_cm=N6_NODE_CM, groups=grp)]
    return modes, dets


def _n6_source_setup(system):
    """Configuration C, as test_n6_source_mode_scaling: a window source
    [10, 30] cm, uniform 'own' and 'absolute' detectors (group 0 for 2-G)."""
    grp = 0 if system.G == 2 else None
    dets = [ns.Detector('own', groups=grp, normalization='own'), ns.Detector('abs', groups=grp)]
    return [ns.source_mode('s', ns.window(10.0, 30.0))], dets


@pytest.mark.parametrize('case', CASES)
def test_n6_componentwise_gate_a(systems, case, record_property):
    """N6 gate (ii), configuration A-ii (owner, 2026-10-25, card
    TASK-20261025-01 P1): the modes, detectors and scales of
    test_n6_own_spectra_are_invariant_absolute_scale_by_c2 (_n6_setup;
    c = 3.7, 0.37, 7.1), judged by the componentwise value e_K <= 2e-13 on
    every kernel entry and e_S <= 2e-13 on every entry of S_y (APSD and
    cross spectra), in three runs: the non-advected modes on 11 log points
    of the band; the advected modes on [lo, omega_res] (5 log points), as
    gate (i); and the advected modes over the whole band (11 log points,
    B72 item 4: N6 tests invariance, not accuracy). Kept: the advected flag
    is all False on the first two runs and equals omega > omega_res on both
    advected modes of the third. Recorded, not judged: gate (i)'s metric on
    the same runs (on gate (i)'s scope a cross-check of the committed test;
    on the whole-band advected run outside its scope), the pointwise kernel
    value, the forward-term value and the tightness min T/|K| per run (the
    resolution of gate (ii) is 2e-13 times it). Structural checks S0-S5 on
    every entry, and S6, the dense reference of T, on the seed (the 11
    frequencies, N = 128) and on the 1-G flowing slab (0.1, 2.513... and
    1e3 rad/s, every Gate A mode, N = 1024)."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    full = np.geomspace(lo, hi, 11)
    modes, adv, dets = _n6_setup(system)
    runs = [('non_advected', modes, full)]
    res = None
    if adv:
        res = ns.advected_omega_res(system)['omega_res_rad_s']
        runs += [('advected_in_range', adv, np.geomspace(lo, res, 5)),
                 ('advected_whole_band', adv, full)]
    outs = {}
    for name, ms, w in runs:
        s_q = spectra.white_csd(w/TWO_PI, np.linspace(1.0, 0.2, len(ms)))
        outs[name] = _n6_config(system, ms, dets, w, N6_SCALES, s_q=s_q, plain=_n6_plain_a,
                                label=f'{case} A-ii {name}')
    flags_ok = {}
    for (name, ms, w) in runs:
        f = outs[name]['base']['advected_above_omega_res']
        want = (np.broadcast_to((w > res)[:, None], f.shape) if name == 'advected_whole_band'
                else np.zeros(f.shape, dtype=bool))
        flags_ok[name] = bool(np.array_equal(f, want))
    dense = None
    if case == SEED:
        dense = _n6_dense(system, modes, dets, full, label=f'{case} S6')
    elif case == FLOW_1G:
        w6 = np.array(N6_S6_FLOW_OMEGA)
        assert w6[1] == 2*np.pi*2*system.u/system.mesh.length
        dense = _n6_dense(system, modes+adv, dets, w6, label=f'{case} S6')
    o = list(outs.values())
    in_scope = [outs[n] for n in ('non_advected', 'advected_in_range') if n in outs]
    e_k, e_s = _n6_worst(o, 'e_K'), _n6_worst(o, 'e_S')
    rec = dict(n6_A_scale_aware_kernel=e_k[0], n6_A_scale_aware_spectra=e_s[0],
               n6_A_i_plain_committed_scope=_n6_worst(in_scope, 'plain_gate_i')[0],
               n6_A_i_plain_advected_whole_band=(outs['advected_whole_band']['plain_gate_i'][0]
                                                 if adv else None),
               n6_A_plain_kernel_pointwise=_n6_worst(o, 'plain_kernel')[0],
               n6_A_forward_scale=_n6_worst(o, 'forward')[0],
               n6_A_tightness_min={n: _n6_tightness(v) for n, v in outs.items()},
               n6_A_worst=f'kernel {e_k[1]}; spectra {e_s[1]}',
               n6_A_by_run={n: dict(kernel=v['e_K'][0], spectra=v['e_S'][0],
                                    plain_gate_i=v['plain_gate_i'][0],
                                    plain_kernel=v['plain_kernel'][0], forward=v['forward'][0])
                            for n, v in outs.items()},
               n6_A_scale_aware_by_entry={n: v['by_entry'] for n, v in outs.items()},
               n6_A_flags_kept=flags_ok,
               **_n6_structural_records(*o))
    if dense is not None:
        rec.update(n6_S6_dense_max=dense['S6'][0], n6_S6_dense_at=dense['S6'][1],
                   n6_S6_kappa1_eps_max=max(dense['kappa1_eps']),
                   n6_S6_kappa1_eps=dense['kappa1_eps'])
    _n6_record(record_property, case, rec)
    assert all(flags_ok.values()), flags_ok
    _n6_assert_gate_ii(*o)
    _n6_assert_structural(*o)
    if dense is not None:
        assert 10*max(dense['kappa1_eps']) <= N6_S6_KAPPA_TOL, dense['kappa1_eps']
        assert dense['S6'][0] <= N6_S6_TOL, dense['S6']


@pytest.mark.parametrize('case', N6_SOURCE_CASES)
def test_n6_componentwise_source_modes(systems, case, record_property):
    """N6 gate (ii), configuration C-ii (owner, 2026-10-25, card
    TASK-20261025-01 P1): the source mode of test_n6_source_mode_scaling
    (window [10, 30] cm, 7 log points of the band, c = 3.7, 0.37, 7.1, white
    S_q), whose 'own' kernel scales by 1/c and 'absolute' kernel not at all:
    e_K <= 2e-13 and e_S <= 2e-13 on every entry. Recorded, not judged:
    gate (i)'s pointwise APSD rule recomputed (a cross-check of the committed
    test), the pointwise kernel value, the forward-term value and the
    tightness. Structural checks S0-S5 on every entry."""
    system = systems[case]
    lo, hi = system.verified_band_rad_s
    omega = np.geomspace(lo, hi, 7)
    modes, dets = _n6_source_setup(system)
    s_q = spectra.white_csd(omega/TWO_PI, 1.0)
    out = _n6_config(system, modes, dets, omega, N6_SCALES, source=True, s_q=s_q,
                     plain=_n6_plain_c, label=f'{case} C-ii')
    rec = dict(n6_C_scale_aware_kernel=out['e_K'][0], n6_C_scale_aware_spectra=out['e_S'][0],
               n6_C_i_plain_committed_scope=out['plain_gate_i'][0],
               n6_C_plain_kernel_pointwise=out['plain_kernel'][0],
               n6_C_forward_scale=out['forward'][0],
               n6_C_tightness_min=_n6_tightness(out),
               n6_C_worst=f'kernel {out["e_K"][1]}; spectra {out["e_S"][1]}',
               **_n6_structural_records(out))
    _n6_record(record_property, case, rec)
    _n6_assert_gate_ii(out)
    _n6_assert_structural(out)


@pytest.mark.parametrize('case', CASES)
def test_n6_wider_probe_grid(systems, case, record_property):
    """N6 gate (ii), configuration D (owner, 2026-10-25, card
    TASK-20261025-01 P1): the A, B and C configurations (C on its three
    cases) on probe grids, c = 3.7, 0.37, 7.1, 1.0000001 and 1024.0. Flowing
    cases: the sorted union of 21 log points on [0.1, 1e3] rad/s and
    2 pi j u/L, j = 1, 2, 4 (k L = 2 pi, 4 pi, 8 pi; 24 points); the seed:
    36 log points on [1e-4, 1e3]. Judged by gate (ii) as in A-ii, B and
    C-ii (e_K everywhere; e_S on A and C), advected modes over the whole
    band (their flag equals omega > omega_res). Recorded, not judged:
    gate (i)'s metric where a configuration has spectra, the pointwise
    kernel value, the forward-term value, the tightness, and whether
    c = 1024.0 (a power of two) gives K(c phi0) == s_d K bit for bit.
    Structural checks S0-S5 on every entry."""
    system = systems[case]
    if system.kind == 'flowing':
        extra = 2*np.pi*np.array([1, 2, 4])*system.u/system.mesh.length
        omega = np.union1d(np.geomspace(0.1, 1e3, 21), extra)
        assert omega.size == 24
    else:
        omega = np.geomspace(1e-4, 1e3, 36)
    lo, hi = system.verified_band_rad_s
    assert lo <= omega[0] and omega[-1] <= hi
    modes, adv, dets = _n6_setup(system)
    configs = [('A', modes, dets, dict(s_q=spectra.white_csd(
        omega/TWO_PI, np.linspace(1.0, 0.2, len(modes))), plain=_n6_plain_a))]
    if adv:
        configs.append(('A_advected', adv, dets, dict(s_q=spectra.white_csd(
            omega/TWO_PI, np.linspace(1.0, 0.2, len(adv))), plain=_n6_plain_a)))
    configs.append(('B',)+_n6_cancelling_setup(system)+(dict(),))
    if case in N6_SOURCE_CASES:
        configs.append(('C',)+_n6_source_setup(system)+(dict(
            source=True, s_q=spectra.white_csd(omega/TWO_PI, 1.0), plain=_n6_plain_c),))
    outs = {name: _n6_config(system, ms, ds, omega, N6_SCALES_D, label=f'{case} D {name}', **kw)
            for name, ms, ds, kw in configs}
    flags_ok = True
    if adv:
        res = ns.advected_omega_res(system)['omega_res_rad_s']
        f = outs['A_advected']['base']['advected_above_omega_res']
        flags_ok = bool(np.array_equal(f, np.broadcast_to((omega > res)[:, None], f.shape)))
    o = list(outs.values())
    e_k, e_s = _n6_worst(o, 'e_K'), _n6_worst(o, 'e_S')
    rec = dict(n6_D_scale_aware_kernel=e_k[0], n6_D_scale_aware_spectra=e_s[0],
               n6_D_plain_per_frequency={n: v['plain_gate_i'][0] for n, v in outs.items()
                                         if 'plain_gate_i' in v},
               n6_D_plain_kernel_pointwise=_n6_worst(o, 'plain_kernel')[0],
               n6_D_forward_scale=_n6_worst(o, 'forward')[0],
               n6_D_tightness_min={n: _n6_tightness(v) for n, v in outs.items()},
               n6_D_c1024_bitwise={n: v['c1024_bitwise'] for n, v in outs.items()},
               n6_D_worst=f'kernel {e_k[1]}; spectra {e_s[1]}',
               n6_D_by_config={n: dict(kernel=v['e_K'][0],
                                       spectra=v['e_S'][0] if 'e_S' in v else None,
                                       plain_kernel=v['plain_kernel'][0], forward=v['forward'][0])
                               for n, v in outs.items()},
               n6_D_flags_kept=flags_ok,
               **_n6_structural_records(*o))
    _n6_record(record_property, case, rec)
    assert flags_ok
    _n6_assert_gate_ii(*[v for n, v in outs.items() if n != 'B'])
    _n6_assert_gate_ii(outs['B'], spectra_judged=False)
    _n6_assert_structural(*o)


# ---------------------------------------------------------------- N7

def test_n7_per_rad_s_input_and_frequency_axes():
    """N7: a per-rad/s density converts as S_f = 2 pi S_omega (1e-15) for
    every builder; f_hz = omega_rad_s/(2 pi) (1e-15) on every output; a
    per-rad/s low-pass source keeps its variance A omega_c pi/2 (the
    integral over omega equals the one over f)."""
    omega = np.geomspace(1e-2, 1e3, 9)
    f, w = spectra.frequency_axes(omega)
    assert np.array_equal(w, omega)
    np.testing.assert_allclose(f, omega/TWO_PI, rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.omega_from_hz(f), omega, rtol=1e-15, atol=0)
    lv = np.array([0.7, 1.9])
    np.testing.assert_allclose(spectra.white_csd(f, lv, per='rad/s'),
                               TWO_PI*spectra.white_csd(f, lv), rtol=1e-15, atol=0)
    np.testing.assert_allclose(np.einsum('fii->fi', spectra.white_csd(f, lv, per='rad/s')).real,
                               np.broadcast_to(TWO_PI*lv, (f.size, 2)), rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.lowpass_csd(f, lv, 3.0, per='rad/s'),
                               TWO_PI*spectra.lowpass_csd(f, lv, 3.0), rtol=1e-15, atol=0)
    vals = np.linspace(1.0, 2.0, f.size)
    np.testing.assert_allclose(spectra.explicit_csd(f, vals, per='rad/s')[:, 0, 0].real,
                               TWO_PI*vals, rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.white_detector_noise(f, [1.0, 2.0], per='rad/s'),
                               TWO_PI*spectra.white_detector_noise(f, [1.0, 2.0]),
                               rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.to_one_sided_per_hz(np.array([3.0]), per='rad/s'),
                               [TWO_PI*3.0], rtol=1e-15, atol=0)
    out = spectra.detector_spectra(np.ones((omega.size, 1, 1)), omega, spectra.white_csd(f, 1.0))
    np.testing.assert_allclose(out['f_hz'], omega/TWO_PI, rtol=1e-15, atol=0)
    assert np.array_equal(out['omega_rad_s'], omega)
    # per-rad/s low-pass, corner omega_c: one-sided variance A omega_c pi/2
    a, wc = 0.8, 5.0
    fc = wc/TWO_PI
    fg = np.geomspace(1e-5*fc, 1e5*fc, 6001)
    d = spectra.lowpass_csd(fg, a, fc, per='rad/s')[:, 0, 0].real
    want = a*wc*(np.arctan(1e5)-np.arctan(1e-5))
    assert abs(spectra.band_variance(fg, d)['variance']/want-1) <= 1e-6


def _n7_identity():
    g, tau, s0 = 2.0, 0.01, 0.3
    f = np.geomspace(1e-4, 1e4, 4001)/(TWO_PI*tau)
    omega = TWO_PI*f
    e = g/(1+1j*omega*tau)
    out = spectra.detector_spectra(e[:, None, None], omega, spectra.white_csd(f, s0))
    exact = s0*g**2*(np.arctan(TWO_PI*f[-1]*tau)-np.arctan(TWO_PI*f[0]*tau))/(TWO_PI*tau)
    return g, tau, s0, f, out, exact


def test_n7_band_variance_ln_f_trapezoid_and_one_sided_storage():
    """N7 (owner decision 2026-10-05): one-sided band variance of a white
    source S0 (per Hz) through E(f) = g/(1 + i 2 pi f tau) alone (identity
    kernel), 4001 log-spaced points on [1e-4, 1e4]/(2 pi tau), trapezoid in
    ln f of f S(f), vs S0 g^2 [arctan(2 pi f tau)]/(2 pi tau) within 1e-6;
    its error is the Euler-Maclaurin endpoint term (d^2/12)(F'(b) - F'(a))
    (within 2 %). The stored arrays are one-sided: the APSD of white S0
    through |E|^2 is S0 g^2/(1 + (2 pi f tau)^2) (no factor 1/2 or 2) and a
    two-sided input of the same process is half the density."""
    g, tau, s0, f, out, exact = _n7_identity()
    p = out['apsd'][:, 0]
    assert _rel_point(p, s0*g**2/(1+(TWO_PI*f*tau)**2)) <= 1e-14
    assert np.array_equal(out['S_q'][:, 0, 0].real, np.full(f.size, s0))
    bv = spectra.band_variance(f, p)
    assert bv['rule'] == 'trapezoid_log_f' and bv['n_points'] == 4001
    rel = bv['variance']/exact-1
    assert abs(rel) <= 1e-6
    d = np.log(f[1]/f[0])
    x = TWO_PI*f*tau
    fc = 1/(TWO_PI*tau)
    dF = s0*g**2*fc*x*(1-x**2)/(1+x**2)**2        # dF/d(ln f), F = f S(f)
    predicted = d**2/12*(dF[-1]-dF[0])/exact
    assert abs(rel-predicted) <= 0.02*abs(predicted)
    # two-sided input of the same process: half the one-sided density
    two = spectra.white_csd(f, s0/2, sides='two')
    assert np.array_equal(two, spectra.white_csd(f, s0))
    two = spectra.lowpass_csd(f, s0/2, 3.0, sides='two', per='Hz')
    np.testing.assert_allclose(two, spectra.lowpass_csd(f, s0, 3.0), rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.explicit_csd(f, np.full(f.size, s0/2), sides='two'),
                               spectra.explicit_csd(f, np.full(f.size, s0)), rtol=1e-15, atol=0)
    np.testing.assert_allclose(spectra.to_one_sided_per_hz(np.array([1.0]), 'rad/s', 'two'),
                               [2*TWO_PI], rtol=1e-15, atol=0)
    conv = out['conventions']
    assert (conv['sides'], conv['per']) == ('one', 'Hz')
    assert 'one-sided' in conv['density'] and 'per Hz' in conv['density']
    assert conv['cross_spectrum'] == 'S_ij = E[Y_i conj(Y_j)]'


def test_n7_f_trapezoid_option_own_error():
    """N7: the f-trapezoid option (the preregistered rule) on the same grid
    errs by (d^2/12) integral f^2 S'' df = (d^2/6) x variance to leading
    order (within 1 %), which is above the 1e-6 gate (3.5e-6): the reason
    for the owner's ln f decision."""
    g, tau, s0, f, out, exact = _n7_identity()
    bv = spectra.band_variance(f, out['apsd'][:, 0], rule='trapezoid_f')
    assert bv['rule'] == 'trapezoid_f'
    rel = bv['variance']/exact-1
    d = np.log(f[1]/f[0])
    assert abs(rel/(d**2/6)-1) <= 1e-2
    assert rel > 1e-6


# ---------------------------------------------------------------- N8

def _weights_check(system, kinds, omega, normalization):
    w = (0.7, 2.3)
    modes = [ns.absorption_mode('a'), ns.fission_mode('ft', ns.gaussian(40.0, 10.0), groups=1),
             ns.source_mode('s', ns.window(60.0, 80.0), groups=1)]
    for kind, kw in kinds:
        dets = [ns.Detector('w', kind, groups=w, normalization=normalization, **kw),
                ns.Detector('g0', kind, groups=0, **kw), ns.Detector('g1', kind, groups=1, **kw)]
        res = ns.kernel(system, modes, dets, omega)
        k = res['K']
        if normalization == 'absolute':
            want = w[0]*k[:, 1]+w[1]*k[:, 2]
        else:
            y0 = w[0]*res['y0'][1]+w[1]*res['y0'][2]
            assert res['y0'][0] == pytest.approx(y0, rel=1e-14, abs=0)
            want = (w[0]*k[:, 1]+w[1]*k[:, 2])/y0
        assert _rel_absmax(k[:, 0], want) <= 1e-14, kind
        if kind == 'uniform':
            y = [np.mean(system.phi0[g]) for g in (0, 1)]
        elif kind == 'window':
            y = [_window_mean(system.phi0[g], system.mesh, kw['x_lo_cm'], kw['x_hi_cm'])
                 for g in (0, 1)]
        else:
            y = [system.phi0[g][int(np.floor(kw['x_cm']/system.mesh.cell_widths[0]))]
                 for g in (0, 1)]
        np.testing.assert_allclose(res['y0'][1:], y, rtol=1e-14, atol=0)


def test_n8_group_weighted_detector_is_the_weighted_sum(systems):
    """N8: a group-weighted detector equals the weighted sum of the
    single-group detectors (1e-14), for uniform, window and point detectors,
    absolute and own (own: divided by the weighted y0)."""
    system = systems[FLOW_2G]
    omega = np.geomspace(0.1, 1e3, 7)
    kinds = [('uniform', {}), ('window', dict(x_lo_cm=12.3, x_hi_cm=61.0)),
             ('point', dict(x_cm=37.3))]
    _weights_check(system, kinds, omega, 'absolute')
    _weights_check(system, kinds, omega, 'own')


H_FD = {2: 2e-5, 1: 2e-6}


def _fd_response(system, omega, perturb):
    """4-point central derivative of X(eps) = A(eps)^-1 A(0) x0, x0 =
    (phi0, 0), with A(eps) the FV block on the per-cell arrays modified by
    perturb(cells, eps) (module docstring); returns (dphi (G, n), dC (C, n))."""
    p = flowing._group_arrays(system.medium)
    G, n, C = system.G, system.n, system.C
    base = {k: np.repeat(p[k][:, None], n, axis=1)
            for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}

    def block(cells):
        return flowing.coupled_block_arrays(
            system.mesh, cells['D'], cells['v'], cells['sigma_a'], cells['nu_sigma_f'],
            p['u'], system.precursors, omega, system.loop_time_s, system.return_fraction,
            p['scatter'], groups=G, chi_prompt=cells['chi_prompt'])

    a0 = block(base)
    ref_block = flowing.coupled_block(system.mesh, system.medium, system.precursors, omega,
                                      system.loop_time_s, system.return_fraction)
    assert abs(a0-ref_block).max() == 0
    x0 = np.concatenate([system.phi0.ravel(), np.zeros(C*n)]).astype(complex)
    rhs = a0@x0

    def x_of(eps):
        cells = {k: v.copy() for k, v in base.items()}
        perturb(cells, eps)
        return splu(block(cells)).solve(rhs)

    h = H_FD[G]
    d = (x_of(-2*h)-8*x_of(-h)+8*x_of(h)-x_of(2*h))/(12*h)
    return d[:G*n].reshape(G, n), d[G*n:].reshape(C, n)


def _scale(key, group, shape):
    def perturb(cells, eps):
        cells[key][group] = cells[key][group]*(1+eps*shape)
    return perturb


def _both(perturbs):
    def perturb(cells, eps):
        for p in perturbs:
            p(cells, eps)
    return perturb


def _fd_modes(system):
    m = system.mesh
    gauss = np.exp(-((m.cell_centers-30.0)/8.0)**2/2)
    win = _overlap(m, 55.0, 80.0)/m.cell_widths
    one = np.ones(system.n)
    out = [(ns.fission_mode('f0', groups=0), _scale('nu_sigma_f', 0, one)),
           (ns.absorption_mode('aw', ns.window(55.0, 80.0), groups=system.G-1),
            _scale('sigma_a', system.G-1, win))]
    if system.G == 2:
        out += [(ns.fission_mode('f1', groups=1), _scale('nu_sigma_f', 1, one)),
                (ns.fission_mode('f1g', ns.gaussian(30.0, 8.0), groups=1),
                 _scale('nu_sigma_f', 1, gauss)),
                (ns.fission_mode('fboth', groups=(1.0, 1.0)),
                 _both([_scale('nu_sigma_f', 0, one), _scale('nu_sigma_f', 1, one)])),
                (ns.combined_mode('dens', ns.absorption_mode('a', groups=(1.0, 1.0)),
                                  ns.fission_mode('f', groups=(1.0, 1.0))),
                 _both([_scale('sigma_a', 0, one), _scale('sigma_a', 1, one),
                        _scale('nu_sigma_f', 0, one), _scale('nu_sigma_f', 1, one)]))]
    return out


@pytest.mark.parametrize('case', [FLOW_2G, FLOW_1G, LOOP_1G])
def test_n8_fission_modes_match_the_finite_difference_derivative(systems, case):
    """N8: the fission modes (chi_prompt-aware fission_forcing; fast,
    thermal, shaped, both groups, and the absorption + fission density
    mode; plus a windowed absorption mode) equal the 4-point central
    finite-difference derivative of the FV solution w.r.t. nu_sigma_f
    (sigma_a) with one fixed step h = 2e-5, within 1e-6 relative (abs-max
    per group, neutron and precursor rows) over the verified band. The 1-G
    flowing cases (an extension beyond N8) use their own fixed step 2e-6:
    near 0.1 rad/s their response is ~100x more sensitive (the 40 s loop:
    4-point truncation 5e-4 at h = 2e-5), while the 2-G fast-group
    roundoff needs h >~ 1e-5; no single step serves both within 1e-6."""
    system = systems[case]
    for mode, perturb in _fd_modes(system):
        for w in (0.1, 1.0, 10.0, 100.0, 1000.0):
            r = ns.mode_responses(system, [mode], w)
            dphi, dc = _fd_response(system, w, perturb)
            for g in range(system.G):
                assert _rel_absmax(r['delta_phi'][0, g], dphi[g]) <= 1e-6, (mode.name, w, g)
            assert _rel_absmax(r['delta_c'][0], dc) <= 1e-6, (mode.name, w)


def test_n8_thermal_fission_is_born_fast(systems):
    """The shipped 2-G medium has chi_prompt = (1, 0): the forcing of a
    thermal-group fission mode (relative) is (1 - beta) nsf_1 phi0_1 on the
    FAST rows only, and beta nsf_1 phi0_1 on the precursor row."""
    system = systems[FLOW_2G]
    beta = system.precursors[0]['beta'][1]
    nsf1 = system.group_values('nu_sigma_f')[1]
    b_n, b_c = ns.fission_mode('f', groups=1).forcing(system, 1.0)
    np.testing.assert_allclose(b_n[0].real, (1-beta)*nsf1*system.phi0[1], rtol=1e-15, atol=0)
    assert np.all(b_n[1] == 0) and np.all(b_n.imag == 0)
    np.testing.assert_allclose(b_c[0].real, beta*nsf1*system.phi0[1], rtol=1e-15, atol=0)


# ---------------------------------------------------------------- N9

def test_n9_spectral_matrices_hermitian_psd_and_propagation(systems):
    """N9: S_y(omega) is Hermitian and PSD at every omega (three modes,
    correlated low-pass source, detector noise, electronics), and equals
    K S_q K^H + S_e computed here."""
    system = systems[FLOW_2G]
    omega = np.geomspace(0.05, 2e3, 15)
    dets = [ns.Detector('f', groups=0), ns.Detector('t', groups=1, normalization='own'),
            ns.Detector('w', 'window', 20.0, 40.0, groups=(1.0, 0.5),
                        electronics=dict(gain=0.5, time_constant_s=0.003, delay_s=0.02)),
            ns.Detector('p', 'point', x_cm=90.0, groups=1)]
    modes = [ns.absorption_mode('a'), ns.absorption_mode('adv', ns.advected(), groups=1),
             ns.fission_mode('f', ns.window(0.0, 50.0), groups=1)]
    res = ns.kernel(system, modes, dets, omega)
    f = omega/TWO_PI
    m = np.array([[1.0, 0.3j, 0.1], [-0.3j, 0.5, 0.0], [0.1, 0.0, 0.2]])
    s_q = spectra.lowpass_csd(f, m, 2.0)
    s_e = spectra.white_detector_noise(f, [1e-6, 0.0, 1e-5, 2e-6])
    out = ns.spectra_from_kernel(res, s_q, s_e)
    _hermitian_psd(out['S_y'])
    want = np.einsum('fim,fmn,fjn->fij', res['K'], s_q, np.conj(res['K']))+s_e
    for k in range(omega.size):
        assert _rel_absmax(out['S_y'][k], want[k]) <= 1e-13
    lp = 1/(1+(f/2.0)**2)
    np.testing.assert_allclose(s_q, m[None]*lp[:, None, None], rtol=1e-15, atol=0)
    assert out['detector_noise'] is True
    assert np.all(np.isfinite(out['coherence'])) and np.nanmax(out['coherence']) <= 1+1e-12
    # the propagate_csd checks: a non-Hermitian or indefinite S_q, an
    # indefinite S_e and a non-finite kernel are refused
    bad_q = s_q.copy()
    bad_q[3, 0, 1] += 0.1
    with pytest.raises(ValueError, match='Hermitian'):
        ns.spectra_from_kernel(res, bad_q, s_e)
    with pytest.raises(ValueError, match='positive semidefinite'):
        ns.spectra_from_kernel(res, -s_q, s_e)
    with pytest.raises(ValueError, match='positive semidefinite'):
        ns.spectra_from_kernel(res, s_q, -s_e-1e-3*np.eye(4))
    bad_k = dict(res, K=np.where(np.arange(15)[:, None, None] == 2, np.nan, res['K']))
    with pytest.raises(ValueError):
        ns.spectra_from_kernel(bad_k, s_q, s_e)


@pytest.mark.parametrize('bad', [[0.0], [-1.0], [1.0, 0.0], [np.nan], [np.inf], [-np.inf], []])
def test_n9_nonpositive_or_nonfinite_omega_is_rejected(systems, bad):
    """N9: omega <= 0 (and NaN, inf, an empty grid) is rejected by the
    kernel, the spectral layer and the single-omega solve."""
    system = systems[FLOW_1G]
    with pytest.raises(ValueError):
        ns.kernel(system, [ns.absorption_mode('a')], [ns.Detector('u')], bad)
    with pytest.raises(ValueError):
        spectra.frequency_axes(bad)
    with pytest.raises(ValueError):
        spectra.white_csd(bad, 1.0)
    with pytest.raises(ValueError):
        spectra.detector_spectra(np.ones((len(bad), 1, 1)), bad, np.ones((len(bad), 1, 1)))
    if len(bad) == 1:
        with pytest.raises(ValueError):
            ns.mode_responses(system, [ns.absorption_mode('a')], bad[0])


def test_n9_band_flags_below_and_above(systems):
    """N9: values outside the verified band (flowing: [0.1, 1e3] rad/s;
    the stagnant seed [1e-4, 1e3]) are flagged, not removed."""
    system = systems[FLOW_1G]
    omega = np.array([0.02, 0.0999, 0.1, 10.0, 1e3, 1.001e3, 5e3])
    res = ns.kernel(system, [ns.absorption_mode('a')], [ns.Detector('u')], omega)
    assert res['below_verified_band'].tolist() == [True, True, False, False, False, False, False]
    assert res['above_verified_band'].tolist() == [False]*5+[True, True]
    assert res['K'].shape[0] == omega.size and np.all(np.isfinite(res['K']))
    out = ns.spectra_from_kernel(res, spectra.white_csd(omega/TWO_PI, 1.0))
    assert out['below_verified_band'].tolist() == res['below_verified_band'].tolist()
    assert out['above_verified_band'].tolist() == res['above_verified_band'].tolist()
    assert out['verified_band_rad_s'] == (0.1, 1e3)
    np.testing.assert_allclose(out['verified_band_hz'], (0.1/TWO_PI, 1e3/TWO_PI),
                               rtol=1e-15, atol=0)
    seed = ns.kernel(systems[SEED], [ns.absorption_mode('a')], [ns.Detector('u')],
                     [5e-5, 1e-4, 1e3, 2e3])
    assert seed['below_verified_band'].tolist() == [True, False, False, False]
    assert seed['above_verified_band'].tolist() == [False, False, False, True]


def test_n9_band_variance_below_band_refused_or_flagged(systems):
    """N9: a band reaching below the verified band is refused by default
    and integrated with a flag on request; a band inside it is neither."""
    system = systems[FLOW_1G]
    omega = np.geomspace(0.02, 1e3, 81)
    res = ns.kernel(system, [ns.absorption_mode('a')], [ns.Detector('u')], omega)
    f = omega/TWO_PI
    p = ns.spectra_from_kernel(res, spectra.white_csd(f, 1.0))['apsd']
    fmin = 0.1/TWO_PI
    with pytest.raises(ValueError, match='below the verified band'):
        spectra.band_variance(f, p, verified_min_hz=fmin)
    flagged = spectra.band_variance(f, p, verified_min_hz=fmin, below_band='flag')
    assert flagged['below_verified_band'] is True
    assert flagged['verified_band_checked'] is True and flagged['verified_min_hz'] == fmin
    # REV-a7f570d-01: without verified_min_hz nothing is checked, and it says so
    plain = spectra.band_variance(f, p)
    assert np.array_equal(flagged['variance'], plain['variance'])
    assert plain['below_verified_band'] is None
    assert plain['verified_band_checked'] is False and plain['verified_min_hz'] is None
    inside = spectra.band_variance(f, p, band_hz=(fmin, f[-1]), verified_min_hz=fmin)
    assert inside['below_verified_band'] is False and inside['f_lo_hz'] >= fmin
    assert inside['verified_band_checked'] is True
    assert inside['variance'][0] < plain['variance'][0]
    edge = spectra.band_variance(f[f >= fmin], p[f >= fmin], verified_min_hz=fmin)
    assert edge['below_verified_band'] is False
    # REV-fc59e6f-02: a band whose first point IS the verified edge (a grid
    # point passed as verified_min_hz) is inside: accepted, not flagged;
    # one ulp above that point as the edge is below it: refused or flagged
    k0 = 20
    on_edge = spectra.band_variance(f[k0:], p[k0:], verified_min_hz=f[k0])
    assert on_edge['f_lo_hz'] == f[k0] == on_edge['verified_min_hz']
    assert on_edge['below_verified_band'] is False and on_edge['verified_band_checked'] is True
    banded = spectra.band_variance(f, p, band_hz=(f[k0], f[-1]), verified_min_hz=f[k0])
    assert banded['below_verified_band'] is False and banded['n_points'] == f.size-k0
    assert np.array_equal(banded['variance'], on_edge['variance'])
    above = np.nextafter(f[k0], np.inf)
    with pytest.raises(ValueError, match='below the verified band'):
        spectra.band_variance(f[k0:], p[k0:], verified_min_hz=above)
    assert spectra.band_variance(f[k0:], p[k0:], verified_min_hz=above,
                                 below_band='flag')['below_verified_band'] is True
    # the case grid starts on the verified edge: a spectra result's own
    # verified_band_hz[0] accepts its whole grid
    w_case = np.geomspace(0.1, 1e3, 41)
    out = ns.spectra_from_kernel(
        ns.kernel(system, [ns.absorption_mode('a')], [ns.Detector('u')], w_case),
        spectra.white_csd(w_case/TWO_PI, 1.0))
    whole = spectra.band_variance(out['f_hz'], out['apsd'], verified_min_hz=out['verified_band_hz'][0])
    assert whole['f_lo_hz'] == out['verified_band_hz'][0]
    assert whole['below_verified_band'] is False and whole['n_points'] == 41
    # unchecked also inside the band; refusal and flag need verified_min_hz
    unchecked = spectra.band_variance(f[f >= fmin], p[f >= fmin], below_band='refuse')
    assert unchecked['below_verified_band'] is None
    assert unchecked['verified_band_checked'] is False


def _seed_white_variance(w_lo, w_hi):
    """integral_{f_lo}^{f_hi} |g(2 pi f)|^2 df of the stagnant seed's
    absorption transfer (one family): with A = lambda/v + nsf beta and
    B = 1/v, |g|^2/phi0^2 = (lambda^2 + w^2)/(w^2 (A^2 + B^2 w^2))
    = (lambda/A)^2/w^2 + (1 - (lambda B/A)^2)/(A^2 + B^2 w^2) (partial
    fractions in w^2), integrated over w and divided by 2 pi."""
    mat = _case(SEED)['material']['config']
    med, (p,) = mat['medium'], mat['precursors']
    lam, beta, v, nsf = p['lambda'], p['beta'], med['v'], med['nu_sigma_f']
    phi0 = 1/(nsf*_case(SEED)['geometry']['config']['length_cm'])
    a, b = lam/v+nsf*beta, 1/v
    return phi0**2/TWO_PI*((lam/a)**2*(1/w_lo-1/w_hi)
                           + (1-(lam*b/a)**2)/(a*b)*(np.arctan(b*w_hi/a)-np.arctan(b*w_lo/a)))


def test_n9_white_forcing_variance_diverges_like_one_over_f_min(systems):
    """The critical 1/omega pole: the one-sided band variance of white
    forcing S0 = 1 per Hz through the stagnant seed's kernel equals the
    closed form of _seed_white_variance (401 log points, ln f trapezoid:
    within 5e-4) and grows like 1/f_min as the lower edge goes to 0
    (S0 phi0^2/(4 pi^2 Lambda0^2 f_min), Lambda0 = 1/v + nsf beta/lambda)."""
    seed = systems[SEED]
    var = {}
    for w_lo in (1e-4, 1e-6):
        w = np.geomspace(w_lo, 1e3, 401)
        k = ns.kernel(seed, [ns.absorption_mode('a', unit='1/cm')], [ns.Detector('u')], w)
        ps = ns.spectra_from_kernel(k, spectra.white_csd(w/TWO_PI, 1.0))['apsd']
        var[w_lo] = spectra.band_variance(w/TWO_PI, ps)['variance'][0]
        assert abs(var[w_lo]/_seed_white_variance(w_lo, 1e3)-1) <= 5e-4
    assert k['below_verified_band'][0] and not k['below_verified_band'][-1]
    ref = _seed_closed_forms(np.array([1.0]))
    lam0 = 1/ref['med']['v']+ref['med']['nu_sigma_f']*sum(
        q['beta']/q['lambda'] for q in ref['prec'])
    leading = ref['phi0']**2/(TWO_PI**2*lam0**2)
    assert abs(var[1e-6]*1e-6/TWO_PI/leading-1) < 1e-2
    assert var[1e-6] > 50*var[1e-4]
