"""Gates G2.1-G2.9 and G2.4b of card TASK-20261012-03 P2 (source
covariances, the moving void and space-resolved CSDs on 1-D slabs,
msrnoise.noise_field), with the readings and tightenings of the P2 addendum
(2026-10-14, section D) and the owner's post-results decisions of
2026-10-14:

* OQ-19 (a): G2.7 is gated inside omega_res, (a1) the void (c_a = c_f = 1,
  c_r = 0) at {0.1, 0.3, 0.8} rad/s with e(1024) <= 2e-2 and e(1024) <
  e(256) per (configuration, detector, omega) and the order >= 0.8 at {0.1,
  0.3} rad/s, (a2) the absorption-only void (c_f = c_r = 0) on all of
  Omega_P at 2e-2. Original (recorded, not gated): e(1024) <= 2e-2 on
  Omega_P and log4(e(256)/e(1024)) >= 0.8 at omega <= 3 rad/s.
* OQ-20 (a) and G2.8 (b): the plain 128-node theta rule against the
  panels=2 128-node rule within 1e-6; where they differ by more, the two
  256-node rules within 1e-6, allowed only when the reference accepts every
  256-node node (else stop); FV against the resolved route. Original: 64
  against 128 nodes within 1e-6 (recorded, not gated).
* G2.4 (a): an n x n cell covariance is PSD when its smallest eigenvalue is
  >= -1e-12 x its largest (noise_field.check_cell_covariance);
  spectra.check_csd is unchanged and judges every S_y. Original: covariances
  by spectra.check_csd (min eigenvalue >= -1e-12 max|S|).
* G2.6 (b): the finite-difference sub-check within C eps max|A_hh|/(2 h),
  C = 10, A_hh the diagonal entries of the from-group h block. Original:
  1e-12.

References, derived here and not read from the code under test or from the
implementer's gate scripts:

* G2.2, G2.3: the exact cell average of exp(-i k x) over a cell's part
  [a, b] inside the window, (1/dx) int_a^b exp(-i k x) dx = ((b - a)/dx)
  exp(-i k (a + b)/2) sinc(k (b - a)/2), and a tensor Gauss-Legendre
  quadrature of the double cell integral (1/(dx_k dx_l)) int int exp(-i k
  (x1 - x2)) exp(-|x1 - x2|/l) dx2 dx1 (40 nodes per cell and dimension;
  the diagonal cell split at x1 = x2: the inner integral on [a, x1] and on
  [x1, b], each with its own 40 nodes).
* G2.4: spectra.detector_spectra(noise_sim.kernel(...)) of each
  configs/noise/ case with the diagonal of run_noise.source_csd, the
  covariance S_q,mm s_m s_m^H built here from the shapes (uniform: 1,
  advected: exp(-i omega x_c/u), written here).
* G2.4b: noise_field.kernel(method='forward') of unit-cell explicit modes
  (P1, gated against noise_sim and a 50-digit FV solve there); the removal
  element as an absorption mode on h (1/cm, delta) plus a source mode in g
  of shape delta phi0_h e_k.
* G2.6: the full block assembled twice by flowing.coupled_block with the
  scatter entry moved by -+h (A is linear in the scatter matrix).
* G2.7, G2.8: flowing.propagating_reference_cell_averages (multiple
  shooting) with the system's critical sigma_a and the root bracket of the
  default scan, read through detector rows written here (window overlap
  averages, the face current 2 D_g w_g/dx_b), y0 = r phi0 for 'own'; the
  theta quadrature of M3 rebuilt here (Gauss-Legendre on [-pi/2, pi/2], and
  two panels split at atan(k l)), S_y = (S_in/pi) sum_j v_j y_j y_j^H.
* G2.9: the flag rule of addendum C written out here, with omega_res =
  sqrt(2 lambda u eps/dx) (eps = 2e-2) computed here.

Metrics: e(x, ref) = max|x - ref| / max|ref| (abs-max denominators), per
omega over the n x n matrix for Sigma_p and over the D x D matrix for S_y;
per detector and omega for kernels; G2.7's scalar |y_FV - y_ex|/|y_ex| per
(configuration, detector, omega).

Default suite: the card's grids of G2.1, G2.2, G2.3, G2.4b, G2.5, G2.6 and
G2.9 in full; G2.4 on every grid point of the stagnant seed (its worst
point pinned) and every fifth point of the flowing cases; G2.7 (a1) in full
and (a2) at 0.1, 0.3 and 30 rad/s (every configuration's worst point);
G2.8's default-suite case (1-G zero flux loop, omega = 0.3 rad/s, l = 20 cm,
32 against 64 nodes, <= 1e-4). Added after review r1: C1 on a graded mesh
with per-cell sigma^2 (REV-8e68439-01), and each G2.4 route and the
element kernel against P1's 50-digit FV solve within 10 kappa_1 eps (the
AGENTS.md near-pole rule, REV-8e68439-02). About 90 s on a loaded owl.
MSRNOISE_ST_P2_FULL=1 runs every grid point and G2.8's eight cases (about
28 min per kernel on a loaded owl). P1's test helpers (configurations,
systems, critical states, D_1D, the graded mesh, the in-core functionals)
are imported from tests/test_noise_field_p1.py, as the addendum allows.
"""
from __future__ import annotations

import functools
import math
import os
from decimal import Decimal, localcontext

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from msrnoise import config, flowing, noise_field as nf, noise_sim as ns, spectra
from msrnoise.mesh import slab_1d
from msrnoise.workflows import run_noise

import test_noise_field_p1 as p1

FULL = os.environ.get('MSRNOISE_ST_P2_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_ST_P2_FULL=1')

L = p1.L
OMEGA_P = (0.1, 0.3, 0.8, 3.0, 30.0)
C8 = p1.C8
ZF_LOOP = (('msr_1g_flowing', 'zero_flux', 8.0), ('msr_2g_flowing', 'zero_flux', 8.0))
TWO_G = tuple(c for c in C8 if c[0] == 'msr_2g_flowing')
EPS = float(np.finfo(float).eps)
_e = p1._e
_id = p1._id


def _system(c, n):
    return p1._system(*c, n)


def _dets(s, c):
    return p1.d1d(s.G, c[1] == 'zero_flux')


# ===========================================================================
# references written here
# ===========================================================================

def _edges(m):
    """Cell edges from the widths (cumulative sum from x = 0)."""
    return np.concatenate([[0.0], np.cumsum(m.cell_widths)])


def my_row(s, det):
    """The detector row over the neutron unknowns (group g at [g n, (g + 1)
    n)): the in-core functional (P1's _own_functional: volume average,
    window overlap average, point cell) times w_g, or the face current
    2 D_g w_g/dx_b at the face cell b."""
    G, n, m = s.G, s.n, s.mesh
    w = np.zeros(G)
    if det.groups is None:
        w[0] = 1.0
    elif isinstance(det.groups, int):
        w[det.groups] = 1.0
    else:
        w[:] = det.groups
    row = np.zeros(G*n)
    if isinstance(det, nf.FaceCurrent):
        D = np.broadcast_to(np.asarray(s.medium['D'], dtype=float), (G,))
        b = 0 if det.face == 'left' else n-1
        for g in range(G):
            row[g*n+b] = w[g]*2.0*D[g]/m.cell_widths[b]
        return row
    f = p1._own_functional(m, det.kind, det.x_lo_cm, det.x_hi_cm, det.x_cm)
    for g in range(G):
        row[g*n:(g+1)*n] = w[g]*f
    return row


def my_factor(s, det, w):
    """N_d E_d(omega): 1/y0 for 'own' (y0 = r phi0), times gain
    exp(-i omega delay)/(1 + i omega tau) with electronics."""
    f = 1.0+0j
    if det.normalization == 'own':
        f /= my_row(s, det)@s.phi0.ravel()
    if det.electronics is not None:
        el = det.electronics
        f *= el.get('gain', 1.0)*np.exp(-1j*w*el.get('delay_s', 0.0)) \
            / (1.0+1j*w*el.get('time_constant_s', 0.0))
    return f


def my_rows(s, dets, w):
    """(rows (D, G n), factors (D,))."""
    return (np.array([my_row(s, d) for d in dets]),
            np.array([my_factor(s, d, w) for d in dets]))


def part_bounds(m, window=None):
    """(a, b) of each cell's part inside the window (b <= a: no part)."""
    e = _edges(m)
    xa, xb = (0.0, float(m.length)) if window is None else window
    return np.maximum(e[:-1], xa), np.minimum(e[1:], xb)


def my_w(m, k, window=None):
    """The exact cell average of exp(-i k x) over each cell's part in the
    window: ((b - a)/dx) exp(-i k (a + b)/2) sinc(k (b - a)/2); the full
    window uses the cell centre x_c (M3's w_k = exp(-i k x_c) sinc(k dx/2))."""
    dx = m.cell_widths
    if window is None:
        return np.exp(-1j*k*m.cell_centers)*np.sinc(k*dx/(2*np.pi))
    a, b = part_bounds(m, window)
    ln = np.clip(b-a, 0.0, None)
    return np.where(ln > 0, (ln/dx)*np.exp(-1j*k*(a+b)/2)*np.sinc(k*ln/(2*np.pi)), 0.0)


def quad_sigma(m, k, ell, window=None, nodes=40):
    """Sigma_p / S_in by tensor Gauss-Legendre: (1/(dx_i dx_j)) int_i int_j
    exp(-i k (x1 - x2)) exp(-|x1 - x2|/ell) dx2 dx1 over the cells' parts in
    the window, `nodes` per cell and dimension; the diagonal cell split at
    x1 = x2 (inner rules on [a, x1] and [x1, b])."""
    n, dx = m.n_cells, m.cell_widths
    a, b = part_bounds(m, window)
    cells = np.flatnonzero(b > a)
    t, v = leggauss(nodes)
    X = 0.5*(b-a)[:, None]*t[None, :]+0.5*(b+a)[:, None]       # (n, nodes)
    W = 0.5*(b-a)[:, None]*v[None, :]
    inv = 0.0 if math.isinf(ell) else 1.0/ell

    def f(d):
        return np.exp(-1j*k*d-np.abs(d)*inv)

    S = np.zeros((n, n), dtype=complex)
    for i in cells:
        d = X[i][None, :, None]-X[cells][:, None, :]               # (nc, p, q)
        S[i, cells] = np.einsum('p,jq,jpq->j', W[i], W[cells], f(d))
        x1 = X[i]                                                   # outer nodes
        lo = 0.5*(x1-a[i])[:, None]*t[None, :]+0.5*(x1+a[i])[:, None]
        wl = 0.5*(x1-a[i])[:, None]*v[None, :]
        hi = 0.5*(b[i]-x1)[:, None]*t[None, :]+0.5*(b[i]+x1)[:, None]
        wh = 0.5*(b[i]-x1)[:, None]*v[None, :]
        inner = (wl*f(x1[:, None]-lo)).sum(axis=1)+(wh*f(x1[:, None]-hi)).sum(axis=1)
        S[i, i] = W[i]@inner
    return S/np.outer(dx, dx)


def check_psd_cov(sig):
    """G2.5 (owner G2.4 (a)): an n x n Sigma_p passes
    noise_field.check_cell_covariance, and here: Hermitian, smallest
    eigenvalue >= -1e-12 x the largest."""
    nf.check_cell_covariance(np.asarray(sig)[None])
    assert np.abs(sig-sig.conj().T).max() <= 1e-12*np.abs(sig).max()
    ev = np.linalg.eigvalsh(sig)
    assert ev[0] >= -1e-12*ev[-1]


def check_psd_y(S):
    """G2.5: every S_y ((D, D) or (F, D, D)) passes spectra.check_csd."""
    S = np.asarray(S)
    spectra.check_csd(S if S.ndim == 3 else S[None])


def exact_forcing(c, c_a=1.0, c_f=1.0):
    """The forcing amplitudes of the void's absorption and fission terms
    (relative, weight 1 on every group): -c_a sigma_a,crit, -c_f
    nu_sigma_f (absolute 1/cm), scalars for one group."""
    med, _ = p1._material(c[0])
    sa = np.atleast_1d(np.asarray(p1._critical(*c)[0], dtype=float))
    nsf = np.atleast_1d(np.asarray(med['nu_sigma_f'], dtype=float))
    out = {}
    if c_a:
        out['sigma_a'] = -c_a*sa
    if c_f:
        out['nu_sigma_f'] = -c_f*nsf
    if sa.size == 1:
        out = {k: float(v[0]) for k, v in out.items()}
    return out


def my_exact_y(c, s, dets, w, k, forcing):
    """(y (D,), error estimate): the detector responses (rows written here)
    to the exact cell averages of propagating_reference_cell_averages at k,
    with the configuration's critical sigma_a and root bracket."""
    sa, br = p1._critical(*c)
    r = flowing.propagating_reference_cell_averages(
        s.medium, s.precursors, s.mesh, float(w), s.loop_time_s, s.return_fraction,
        forcing, k=float(k), sigma_a=sa, root_bracket=br, left=s.faces[0],
        right=s.faces[1])
    R, fac = my_rows(s, dets, w)
    return fac*(R@np.atleast_2d(np.asarray(r['phi'])).ravel()), r['error_estimate']


def my_theta_rule(nodes, panels, k, ell):
    """Gauss-Legendre in theta on [-pi/2, pi/2] (panels=2: nodes/2 on each
    side of theta_p = atan(k ell))."""
    t, v = leggauss(nodes if panels == 1 else nodes//2)
    if panels == 1:
        return t*np.pi/2, v*np.pi/2
    tp = math.atan(k*ell)
    th, wt = [], []
    for lo, hi in ((-np.pi/2, tp), (tp, np.pi/2)):
        th.append(0.5*(hi-lo)*t+0.5*(hi+lo))
        wt.append(0.5*(hi-lo)*v)
    return np.concatenate(th), np.concatenate(wt)


def _modes_kernel(s, modes, dets, w):
    return nf.kernel(s, modes, dets, [w], method='forward')['K'][0]


def _unit(n, k, value=1.0):
    v = np.zeros(n, dtype=complex if np.iscomplexobj(value) else float)
    v[k] = value
    return v


# ===========================================================================
# G2.1 white limit
# ===========================================================================

@pytest.mark.parametrize('c', C8, ids=_id)
def test_g21_white_limit(c, record_property):
    """Gate G2.1: C2 with l = 1e-3 max(dx), S_in = sigma^2/(2 l), full window,
    against C1 with sigma^2 (here 1): e <= 2e-3 per omega for Sigma_p (n x n)
    and for S_y (D x D; D_1D, the default void), n = 512, Omega_P, every
    entry finite. The Sigma_p error is analytic (derived here): the diagonal
    ratio is 1/(1 + k^2 l^2) - (l/dx)(1 - k^2 l^2)/(1 + k^2 l^2)^2
    (exp(-dx/l) = e^-1000 = 0) and the nearest off-diagonal is S_in
    l^2/dx^2 = l/(2 dx) of the white diagonal, so e = 1 - 1/(1 + k^2 l^2) +
    (l/dx)(1 - k^2 l^2)/(1 + k^2 l^2)^2 = 1e-3 + (k l)^2 to first order
    (k l <= 2.9e-4): asserted to 1e-12. Measured (owl, both kernels):
    e(Sigma_p) 1.0000859e-3 at 30 rad/s; e(S_y) at most 5.73e-6."""
    s = _system(c, 512)
    dets, terms = _dets(s, c), nf.void_terms(s)
    dx = float(s.mesh.cell_widths.max())
    ell = 1e-3*dx
    prop = nf.propagating(s, 1.0/(2*ell), ell=ell)
    white = nf.local_white(s, 1.0)
    rp = nf.field_csd(s, dets, terms, prop, OMEGA_P)
    rw = nf.field_csd(s, dets, terms, white, OMEGA_P)
    worst_sig = worst_y = 0.0
    for i, w in enumerate(OMEGA_P):
        sp, sw = prop.matrix(w), white.matrix(w)
        assert np.all(np.isfinite(sp)) and np.all(np.isfinite(rp['S_y'][i]))
        np.testing.assert_array_equal(sw, np.diag(1.0/s.mesh.cell_widths))
        es = _e(sp, sw)
        kl = w/s.u*ell
        expect = 1-1/(1+kl**2)+(ell/dx)*(1-kl**2)/(1+kl**2)**2
        assert abs(es-expect) <= 1e-12, (w, es, expect)
        ey = _e(rp['S_y'][i], rw['S_y'][i])
        assert es <= 2e-3 and ey <= 2e-3, (c, w, es, ey)
        worst_sig, worst_y = max(worst_sig, es), max(worst_y, ey)
        check_psd_cov(sp)
        check_psd_cov(sw)
        check_psd_y(rp['S_y'][i])
        check_psd_y(rw['S_y'][i])
    record_property('e_sigma_max', worst_sig)
    record_property('e_Sy_max', worst_y)


def _sigma2_profile(m):
    """sigma^2(x_c) (one-sided per Hz) at the cell centres: a smooth profile
    that is not symmetric about the slab centre and not proportional to the
    cell widths."""
    x = m.cell_centers/L
    return 1e-6*(0.3+x**2)*(1.0+0.25*np.sin(23.0*x))


@pytest.mark.parametrize('reverse', (False, True), ids=('coarse-right', 'coarse-left'))
def test_local_white_graded_mesh_per_cell_sigma2(reverse, record_property):
    """Not a card gate (review r1, REV-8e68439-01): C1 on P1's graded
    256-cell mesh (widths 3:1 from one face cell to the other; 2-G, zero
    flux, 8 s loop) with a per-cell sigma^2 that is neither symmetric nor
    proportional to dx: Sigma_p = diag(sigma_k^2/dx_k) with each cell's own
    width (written here), at 0.3 and 30 rad/s, x 2 pi per rad/s; field_csd's
    S_y equals K_T diag(sigma_k^2/dx_k) K_T^H built here (element_kernel,
    itself checked against the forward unit-cell kernels at six cells of
    this mesh, G2.4b's 1e-10), e <= 1e-13; and S_y converges with the mesh:
    at 30 rad/s (away from the 1/omega pole, where the FV error saturates)
    against the uniform 1024-cell slab with the same sigma^2(x), e <= 5e-3.
    Measured (owl, native): 5.10e-4 (coarse right), 4.66e-4 (coarse left);
    a Sigma_p divided by the mean width is 6.2e-2 and 0.14 off there, sigma^2
    in reverse cell order 0.34 and 0.49 (at 0.3 rad/s the graded mesh's own
    FV error, 7e-3 and growing with the reference's cell count, is not
    resolved by this check). D_1D, the default void."""
    s = p1._system_on(('graded', 256, 3.0, reverse), 1.0)
    m, dx = s.mesh, s.mesh.cell_widths
    assert dx.max()/dx.min() == pytest.approx(3.0, rel=1e-12)
    sig2 = _sigma2_profile(m)
    cov = nf.local_white(s, sig2)
    for w in (0.3, 30.0):
        np.testing.assert_allclose(cov.matrix(w), np.diag(sig2/dx), rtol=1e-15, atol=0)
    np.testing.assert_allclose(nf.local_white(s, sig2, per='rad/s').matrix(1.0),
                               np.diag(2*np.pi*sig2/dx), rtol=1e-15, atol=0)
    check_psd_cov(cov.matrix(1.0))
    dets, terms = p1.d1d(2, True), nf.void_terms(s)
    om = (0.3, 30.0)
    r = nf.field_csd(s, dets, terms, cov, om)
    cells = [0, 1, 77, 128, 254, 255]
    for i, w in enumerate(om):
        K = nf.element_kernel(s, dets, terms, w)
        ref_k = sum(_g24b_reference(s, dets, t, w, cells) for t in terms)
        ek = np.abs(K[:, cells]-ref_k).max(axis=1)/np.abs(ref_k).max(axis=1)
        assert np.all(ek <= 1e-10), ek.max()
        P = (K*(sig2/dx)[None, :])@K.conj().T
        e = _e(r['S_y'][i], P)
        assert e <= 1e-13, (w, e)
        check_psd_y(r['S_y'][i])
    fine = p1._system_on(('uniform', 1024), 1.0)
    rf = nf.field_csd(fine, dets, terms, nf.local_white(fine, _sigma2_profile(fine.mesh)), [30.0])
    worst = _e(r['S_y'][1], rf['S_y'][0])
    record_property('e_vs_uniform_1024_at_30', worst)
    assert worst <= 5e-3, worst


# ===========================================================================
# G2.2 rank-1 limit
# ===========================================================================

@pytest.mark.parametrize('c', C8, ids=_id)
def test_g22_rank_one_limit(c, record_property):
    """Gate G2.2: l = inf, D_1D, n = 512, Omega_P, the default void, S_in = 1:
    Sigma_p against S_in w_t w_t^H, w_t = exp(-i k x_c) sinc(k dx/2) written
    here: e <= 1e-14; S_y against S_in m m^H, m = K_T w (element_kernel and
    the covariance's own rank-1 factor w, checked by the Sigma_p part):
    e <= 1e-12; field_csd's rank1_factor is m. Added (S_in = 2.5 at every
    omega): Sigma_p and S_y scale with S_in. Measured (owl, both kernels):
    0 and 0."""
    s = _system(c, 512)
    dets, terms = _dets(s, c), nf.void_terms(s)
    worst = [0.0, 0.0]
    for S_in in (1.0, 2.5):
        cov = nf.propagating(s, S_in)
        assert cov.rank_one
        r = nf.field_csd(s, dets, terms, cov, OMEGA_P)
        assert r['rank1_level'] == S_in and r['rank1_factor'].shape == (5, len(dets))
        for i, w in enumerate(OMEGA_P):
            wt = my_w(s.mesh, w/s.u)
            sig = cov.matrix(w)
            e1 = _e(sig, S_in*np.outer(wt, wt.conj()))
            assert e1 <= 1e-14, (c, w, e1)
            assert _e(cov.factor(w), wt) <= 1e-14
            K = nf.element_kernel(s, dets, terms, w)
            m = K@cov.factor(w)
            assert _e(r['rank1_factor'][i], m) <= 1e-14
            e2 = _e(r['S_y'][i], S_in*np.outer(m, m.conj()))
            assert e2 <= 1e-12, (c, w, e2)
            worst = [max(worst[0], e1), max(worst[1], e2)]
            check_psd_y(r['S_y'][i])
            if S_in == 1.0 and w in (0.1, 30.0):
                check_psd_cov(sig)
    record_property('e_sigma_max', worst[0])
    record_property('e_Sy_max', worst[1])


def test_g22_rank_one_factor_partial_window():
    """Not a card gate: the rank-1 factor on a partial window (cut cells at
    both ends) is the exact average of exp(-i k x) over each cell's part
    inside W, with the cut cell's 1/dx kept (zero outside W)."""
    m = slab_1d(L, 64)
    s = _bare_system(m)
    W = (20.5, 61.7)
    for u_p, w in ((20.0, 3.0), (5.0, 7.0), (math.inf, 1.0)):
        cov = nf.propagating(s, 1.0, u_p=u_p, window=W)
        k = 0.0 if math.isinf(u_p) else w/u_p
        wt = my_w(m, k, W)
        assert _e(cov.factor(w), wt) <= 1e-14
        assert _e(cov.matrix(w), np.outer(wt, wt.conj())) <= 1e-14
        assert np.all(cov.factor(w)[:13] == 0) and np.all(cov.factor(w)[40:] == 0)
    with pytest.raises(ValueError, match='rank-1'):
        nf.propagating(s, 1.0, ell=5.0).factor(1.0)


# ===========================================================================
# G2.3 cell averages
# ===========================================================================

def _bare_system(m, u=20.0, precursors=None):
    """A flowing NoiseSystem on mesh m (msr_1g_flowing, phi0 = 1): the
    covariance builders read only its mesh, kind and u."""
    med, pre = p1._material('msr_1g_flowing')
    return ns.NoiseSystem('flowing', m, dict(med, u=u), pre if precursors is None
                          else precursors, np.ones((1, m.n_cells)), (0.1, 1e3), 8.0, 1.0)


def _g23_error(m, ell_over, kdx, window=None, dx_ref=None):
    """e of Sigma_p / S_in against quad_sigma; ell = ell_over dx_ref, k =
    kdx/dx_ref (k = 0 with u_p = inf); omega = 1 rad/s."""
    dx_ref = float(m.cell_widths.max()) if dx_ref is None else dx_ref
    ell, k = ell_over*dx_ref, kdx/dx_ref
    s = _bare_system(m)
    u_p = math.inf if kdx == 0 else 1.0/k
    S_in = 0.37
    cov = nf.propagating(s, S_in, u_p=u_p, ell=ell, window=window)
    assert cov.k(1.0) == pytest.approx(k, rel=1e-15, abs=0)
    sig = cov.matrix(1.0)/S_in
    q = quad_sigma(m, k, ell, window)
    check_psd_cov(cov.matrix(1.0))
    return _e(sig, q)


G23_GRID = [(lo, kdx) for lo in (0.1, 1.0, 10.0, 100.0, 1e4) for kdx in (0.0, 0.1, 1.0, 3.0)]


@pytest.mark.parametrize('ell_over,kdx', G23_GRID)
def test_g23_cell_averages_uniform(ell_over, kdx, record_property):
    """Gate G2.3: the closed-form cell averages of C2 on a uniform 64-cell
    mesh against the Gauss-Legendre quadrature written here (40 nodes per
    cell and dimension, the diagonal split at x1 = x2): e <= 1e-12 over the
    n x n matrix for l/dx in {0.1, 1, 10, 100, 1e4} and k dx in {0, 0.1, 1,
    3} (k = 0 with u_p = inf). Measured (owl, native): at most 1.09e-14 (l/dx
    = 1e4, k dx = 3)."""
    e = _g23_error(slab_1d(L, 64), ell_over, kdx)
    record_property('e', e)
    assert e <= 1e-12, (ell_over, kdx, e)


@pytest.mark.parametrize('ell_over,kdx', [(lo, kdx) for lo in (1.0, 100.0)
                                         for kdx in (0.1, 3.0)])
def test_g23_cell_averages_graded(ell_over, kdx, record_property):
    """Gate G2.3 (added grid): the graded 64-cell mesh with face cells 3:1
    (P1's test_graded_mesh ratio) at l/max dx in {1, 100} and k max dx in
    {0.1, 3}: e <= 1e-12. Measured (owl, native): at most 2.29e-14 (l/max dx
    = 100, k max dx = 3)."""
    e = _g23_error(p1._graded(64, 3.0), ell_over, kdx)
    record_property('e', e)
    assert e <= 1e-12, (ell_over, kdx, e)


@pytest.mark.parametrize('ell_over,kdx', [(1.0, 1.0), (100.0, 0.1)])
def test_g23_cell_averages_partial_window(ell_over, kdx, record_property):
    """Gate G2.3 (added grid): the partial window W = [20.5, 61.7] cm on the
    uniform 64-cell mesh (cut cells 13 and 39) at (l/dx, k dx) in {(1, 1),
    (100, 0.1)}: e <= 1e-12 (rows and columns outside W are zero; a cut
    cell integrates its part inside W and keeps its 1/dx). Measured (owl,
    native): at most 2.3e-15."""
    m = slab_1d(L, 64)
    W = (20.5, 61.7)
    e = _g23_error(m, ell_over, kdx, window=W)
    record_property('e', e)
    assert e <= 1e-12, (ell_over, kdx, e)
    s = _bare_system(m)
    sig = nf.propagating(s, 1.0, u_p=1.5625/kdx, ell=ell_over*1.5625, window=W).matrix(1.0)
    assert np.all(sig[:13] == 0) and np.all(sig[:, 40:] == 0)
    assert sig[13, 13] != 0 and sig[39, 39] != 0


@pytest.mark.parametrize('ell_over,kdx', [(1e5, 0.0), (1e5, 0.1), (1e6, 0.0), (1e6, 0.1)])
def test_g23_long_coherence(ell_over, kdx, record_property):
    """Not a card gate (an extension of G2.3 to longer coherence, same
    quadrature and bound): l/dx in {1e5, 1e6}, where the direct form of the
    diagonal (z + expm1(-z))/z^2 at z = dx/l loses about 2 eps/z (4e-11 at
    1e-5) and only a small-|z| form holds 1e-12 (card G2.3's 1e4 alone
    does not separate them: the direct form errs by about 6.7e-13 there).
    Measured (owl, native): at most 4.6e-15."""
    e = _g23_error(slab_1d(L, 64), ell_over, kdx)
    record_property('e', e)
    assert e <= 1e-12, (ell_over, kdx, e)


def _f2_decimal(z: complex) -> complex:
    """F2(z) = (z - 1 + exp(-z))/z^2 at 50 digits (P1's decimal exp)."""
    with localcontext() as ctx:
        ctx.prec = 50
        zr, zi = Decimal(z.real), Decimal(z.imag)
        e = p1._cexp((-zr, -zi))
        num = (zr-1+e[0], zi+e[1])
        z2 = (zr*zr-zi*zi, 2*zr*zi)
        return p1._cfloat(p1._cdiv(num, z2))


@pytest.mark.parametrize('z_dx_over_ell', [3.0, 1.01, 0.99, 0.5, 1e-1, 1e-3, 9.7e-5, 1e-4,
                                           1.03e-4, 1e-5, 1e-7])
def test_diagonal_cell_average_small_z(z_dx_over_ell):
    """Not a card gate: the diagonal of a one-cell covariance (k = 0) is
    2 F2(dx/l), F2(z) = (z - 1 + exp(-z))/z^2 here at 50 digits (Python
    decimal), within 4 eps relative for z from 1e-7 to 3 (both sides of
    |z| = 1; below it the direct form of F2 cancels, about 2 eps/z).
    Measured (owl, scalar arithmetic, no BLAS): 0 at every z."""
    m = slab_1d(1.0, 1)
    s = _bare_system(m)
    ell = 1.0/z_dx_over_ell
    got = nf.propagating(s, 1.0, u_p=math.inf, ell=ell).matrix(1.0)[0, 0]
    ref = 2*_f2_decimal(complex(z_dx_over_ell))
    assert got.imag == 0
    assert abs(got-ref) <= 4*EPS*abs(ref), (z_dx_over_ell, got, ref)


def test_g23_large_dx_over_ell_is_finite():
    """dx/l up to 1e6 neither overflows nor turns into NaN (edge-referenced
    forms): Sigma_p equals its white limit diag((1 - l/dx)/dx) (2 l S_in = 1)
    within 2e-6 relative, and the far off-diagonal underflows to 0."""
    m = slab_1d(L, 32)
    s = _bare_system(m)
    dx = float(m.cell_widths[0])
    for r in (1e3, 1e6):
        ell = dx/r
        sig = nf.propagating(s, 1.0/(2*ell), ell=ell).matrix(5.0)
        assert np.all(np.isfinite(sig))
        assert np.allclose(np.diag(sig).real, (1-1.0/r)/dx, rtol=2e-6, atol=0)
        assert np.all(sig[0, 2:] == 0)


# ===========================================================================
# G2.4 consistency with noise_sim (and G2.5 rank-1 covariances)
# ===========================================================================

NOISE_CASES = p1.NOISE_CASES


@functools.lru_cache(maxsize=None)
def _noise_case(name):
    case = config.load_noise_sim(p1.NOISE_DIR/f'{name}.yaml')
    s, modes, dets, omega = p1._noise_case(name)
    f_hz = omega/(2*np.pi)
    sq = run_noise.source_csd(case, f_hz)
    return s, modes, dets, omega, np.array([np.diag(np.diag(q)) for q in sq])


def _shape_values(s, shape, w):
    """The mode's shape cell values written here: uniform 1, advected
    exp(-i omega x_c/u)."""
    if shape.kind == 'uniform':
        return np.ones(s.n)
    assert shape.kind == 'advected'
    return np.exp(-1j*w*s.mesh.cell_centers/s.u)


# Roundoff-level margin pin (trigger (b)): the stagnant seed's G2.4 value,
# the difference between the full block's adjoint route and noise_sim's
# reduced operator near the 1/omega pole, is 3.6549638350225494e-12 at
# 0.4136820402388507 rad/s with 1 to 4 OpenBLAS threads and
# 3.655180759696703e-12 with 6 and 12 threads (the suite's and CI's six
# threads give the latter; verifier r1 and owl, 2026-10-15), each bit for bit
# the same with the native kernel (SkylakeX) and OPENBLAS_CORETYPE=Haswell:
# 5.9e-5 apart, inside the pin's 1e-3, and a factor of 2.74 below the 1e-11
# bound. Pinned at 1e-3 relative so that a change that eats the margin shows
# here before the gate fails. Both routes' accuracy is checked separately
# against the 50-digit FV solution (test_g24_each_route_vs_exact_fv).
G24_PIN = {'n1_stagnant_seed_1g': 3.6549638350225494e-12}
G24_IDX = {'n1_stagnant_seed_1g': None,
           'flowing_slab_1g_windows': (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50),
           'flowing_slab_2g_groups': (0, 5, 10, 15, 20, 25, 30, 35, 40)}


def _g24_idx(name):
    omega = _noise_case(name)[3]
    assert (name == 'n1_stagnant_seed_1g') == (G24_IDX[name] is None)
    return tuple(range(omega.size)) if FULL or G24_IDX[name] is None else G24_IDX[name]


@functools.lru_cache(maxsize=None)
def _g24_routes(name, idx):
    """(omega (F,), S_y of field_csd summed over the modes, S_y of
    spectra.detector_spectra(noise_sim.kernel)) on the grid points idx."""
    s, modes, dets, omega, sq = _noise_case(name)
    om, sq = omega[list(idx)], sq[list(idx)]
    ref = spectra.detector_spectra(ns.kernel(s, modes, dets, om)['K'], om, sq)['S_y']
    total = np.zeros_like(ref)
    for j, mode in enumerate(modes):
        assert len(mode.terms) == 1
        t = mode.terms[0]
        term = ns.Term(t.kind, ns.uniform(), t.groups, t.unit, t.coefficient)
        level = dict(zip(om.tolist(), sq[:, j, j].real.tolist()))

        def cov_at(w, t=t, level=level):
            v = _shape_values(s, t.shape, w)
            return level[float(w)]*np.outer(v, v.conj())
        cov = nf.explicit_covariance(cov_at)
        r = nf.field_csd(s, dets, [term], cov, om)
        total += r['S_y']
        check_psd_cov(cov.matrix(om[0]))
    return om, total, ref


@pytest.mark.parametrize('name', NOISE_CASES)
def test_g24_consistency_with_noise_sim(name, record_property):
    """Gate G2.4: for each mode m of a configs/noise/ case (one term each),
    field_csd with the mode's term on the uniform shape and the explicit
    cell covariance S_q,mm s_m s_m^H (s_m its shape at omega; a callable,
    checked at each call), summed over the modes, equals the S_y of
    spectra.detector_spectra(noise_sim.kernel(...)) with the diagonal of
    run_noise.source_csd (the 2-G case's correlation dropped) and no
    detector noise: e <= 1e-11 per omega over the D x D matrix. Default:
    the stagnant seed's whole grid, every fifth omega of the flowing grids;
    every omega under MSRNOISE_ST_P2_FULL=1. The rank-1 n x n covariances
    pass check_cell_covariance (owner G2.4 (a)). Measured on the whole
    grids (owl, native / Haswell): stagnant seed 3.6549638350225494e-12
    at 0.4136820402388507 rad/s with 1 to 4 OpenBLAS threads and
    3.655180759696703e-12 with 6 and 12 threads, on both kernels bit for
    bit (the full block's adjoint route against noise_sim's reduced
    operator near the 1/omega pole; margin 2.74; pinned in G24_PIN at 1e-3,
    which holds both thread counts), 1-G windows 1.07e-14 / 1.10e-14 (25.1
    rad/s), 2-G groups 1.14e-14 / 1.22e-14 (0.498 rad/s). This compares two
    routes at a fixed bound; each route's accuracy is
    test_g24_each_route_vs_exact_fv."""
    om, total, ref = _g24_routes(name, _g24_idx(name))
    e = np.array([_e(total[i], ref[i]) for i in range(om.size)])
    k = int(np.argmax(e))
    record_property('e_max', float(e.max()))
    record_property('at_omega', float(om[k]))
    for S in total:
        check_psd_y(S[None])
    assert np.all(e <= 1e-11), (name, e.max(), om[k])
    if name in G24_PIN:
        assert e.max() == pytest.approx(G24_PIN[name], rel=1e-3), e.max()


G24_C = 10.0         # the near-pole rule's C (owner 2026-10-13; P1's G17_C)


@pytest.mark.parametrize('name', NOISE_CASES)
@pytest.mark.parametrize('route', ('field_csd', 'noise_sim'))
def test_g24_each_route_vs_exact_fv(name, route, record_property):
    """Companion of G2.4 under the AGENTS.md near-pole rule (review r1,
    REV-8e68439-02; not a card gate): each route's S_y against the S_y of
    the 50-digit exact solution of the same FV system, S_ex = sum_m S_q,mm
    k_m k_m^H with k_m the mode's kernel from P1's decimal solve (the
    stagnant seed's uniform mode by its decimal closed form), e per omega
    over the D x D matrix <= C kappa_1 eps, C = 10 (fixed by the owner rule
    before evaluation, P1's G1.7), eps = 2^-52, kappa_1 of the matrix the
    route solves from its dense inverse (P1's kappa_1): field_csd the
    transposed solve with noise_field.system_block (kappa_1(A^T)),
    noise_sim the reduced operator (stagnant) or coupled_block (flowing).
    The grid points of G2.4 (every omega under MSRNOISE_ST_P2_FULL=1).
    Measured on the whole grids (owl, 4 threads; native and Haswell agree to
    the digits shown), the largest e/(kappa_1 eps), field_csd / noise_sim:
    stagnant seed 0.430 (0.708 rad/s) / 0.289 (0.414 rad/s); 1-G windows
    0.0884 (1.26 rad/s) / 0.0999 (0.398 rad/s); 2-G groups 0.0295 / 0.0404
    (0.989 rad/s): a factor of 23 or more below C."""
    s, modes, dets, omega, sq = _noise_case(name)
    idx = _g24_idx(name)
    om, S_fc, S_ns = _g24_routes(name, idx)
    S = S_fc if route == 'field_csd' else S_ns
    kap = np.array([p1._kappa(name, 'adjoint' if route == 'field_csd' else 'noise_sim', k)
                    for k in idx])
    assert np.all(np.isfinite(kap)) and np.all(kap >= 1)
    e = np.empty(len(idx))
    for i, k in enumerate(idx):
        K = p1._exact_at(name, k)                                # (D, M) exact kernel
        ref = np.einsum('m,dm,em->de', sq[k].diagonal().real, K, K.conj())
        e[i] = _e(S[i], ref)
    ratio = e/(kap*EPS)
    q = int(np.argmax(ratio))
    record_property('max_e_over_kappa_eps', float(ratio.max()))
    record_property('at_omega', float(om[q]))
    record_property('max_e', float(e.max()))
    assert np.all(e <= G24_C*kap*EPS), (name, route, ratio.max(), om[q])


@pytest.mark.parametrize('c', (('msr_1g_flowing', 'zero_flux', 8.0),
                               ('msr_2g_flowing', 'reflecting', None),
                               ('msr_2g_flowing', 'zero_flux', None)), ids=_id)
def test_element_kernel_vs_exact_fv(c, record_property):
    """Companion of G2.4b under the near-pole rule (review r1,
    REV-8e68439-02; not a card gate): element_kernel at cells {0, 255, 511}
    of n = 512, each term of the default void (removal as absorption on h
    in 1/cm plus a source in g of shape delta phi0_h e_k), D_1D, at 0.1 and
    30 rad/s, against P1's 50-digit exact FV solve of the unit-cell modes:
    e per detector (max over cells and terms) <= C kappa_1 eps, C = 10,
    kappa_1(A^T) of noise_field.system_block (the matrix of the transposed
    solve). Measured (owl, native and Haswell): the largest e/(kappa_1 eps)
    0.0141 (1-G zero flux, loop), 0.0086 (2-G reflecting, open inlet),
    0.0444 (2-G zero flux, open inlet)."""
    s = _system(c, 512)
    dets, terms, cells = _dets(s, c), nf.void_terms(s), (0, 255, 511)
    worst = 0.0
    for w in (0.1, 30.0):
        K = np.concatenate([nf.element_kernel(s, dets, [t], w)[:, cells] for t in terms],
                           axis=1)
        modes = []
        for t in terms:
            for k in cells:
                if isinstance(t, nf.RemovalTerm):
                    g, h = t.to_group, t.from_group
                    d = t.coefficient*float(np.asarray(s.medium['scatter'])[g][h])
                    modes.append(ns.Mode(f'r{k}', (ns.Term(
                        'absorption', ns.explicit(_unit(s.n, k)), h, '1/cm', d),)))
                    modes.append(ns.source_mode(
                        f'q{k}', ns.explicit(_unit(s.n, k, d*s.phi0[h, k])), groups=g))
                else:
                    modes.append(ns.Mode(f'{t.kind}{k}', (ns.Term(
                        t.kind, ns.explicit(_unit(s.n, k)), t.groups, t.unit, t.coefficient),)))
        Kx, be = p1.exact_kernel(s, modes, dets, w)
        assert be <= 1e-40
        if s.G == 2:                       # removal: the two modes of each cell add
            j0 = 2*len(cells)
            rem = Kx[:, j0::2]+Kx[:, j0+1::2]
            Kx = np.concatenate([Kx[:, :j0], rem], axis=1)
        kap = p1.kappa_1(nf.system_block(s, w), transpose=True)
        e = np.abs(K-Kx).max(axis=1)/np.abs(Kx).max(axis=1)
        assert np.all(e <= G24_C*kap*EPS), (c, w, (e/(kap*EPS)).max())
        worst = max(worst, float((e/(kap*EPS)).max()))
    record_property('max_e_over_kappa_eps', worst)


# ===========================================================================
# G2.4b element kernel = forward kernel of unit-cell modes
# ===========================================================================

G24B_CELLS = sorted({0, 1, 255, 256, 510, 511, *range(0, 512, 32)})


def _g24b_reference(s, dets, term, w, cells):
    """(D, len(cells)) forward kernels of the unit-cell modes of one term."""
    n = s.n
    if isinstance(term, nf.RemovalTerm):
        g, h = term.to_group, term.from_group
        delta = term.coefficient*float(np.asarray(s.medium['scatter'])[g][h])
        a = [ns.Mode(f'a{k}', (ns.Term('absorption', ns.explicit(_unit(n, k)), h, '1/cm',
                                       delta),)) for k in cells]
        q = [ns.source_mode(f'q{k}', ns.explicit(_unit(n, k, delta*s.phi0[h, k])), groups=g)
             for k in cells]
        return _modes_kernel(s, a, dets, w)+_modes_kernel(s, q, dets, w)
    modes = [ns.Mode(f'{term.kind}{k}', (ns.Term(term.kind, ns.explicit(_unit(n, k)),
                                                 term.groups, term.unit,
                                                 term.coefficient),)) for k in cells]
    return _modes_kernel(s, modes, dets, w)


@pytest.mark.parametrize('c', C8, ids=_id)
def test_g24b_element_kernel_is_the_forward_kernel(c, record_property):
    """Gate G2.4b: element_kernel against noise_field.kernel(method=
    'forward') of unit-cell explicit modes, e <= 1e-10 per detector and
    omega (G1.5's bound): n = 512, Omega_P, D_1D, cells {0, 1, 255, 256,
    510, 511} and every 32nd cell, each term of void_terms (the 2-G
    removal element as an absorption mode on h in 1/cm with delta =
    -scatter[g, h] plus a source mode in g of shape delta phi0_h e_k).
    Measured (owl, native): at most 5.84e-13 (1-G zero flux, open inlet)."""
    s = _system(c, 512)
    dets = _dets(s, c)
    terms = nf.void_terms(s)
    assert len(terms) == (3 if s.G == 2 else 2)
    worst = 0.0
    for w in OMEGA_P:
        for t in terms:
            K = nf.element_kernel(s, dets, [t], w)
            assert K.shape == (len(dets), 512)
            ref = _g24b_reference(s, dets, t, w, G24B_CELLS)
            e = np.abs(K[:, G24B_CELLS]-ref).max(axis=1)/np.abs(ref).max(axis=1)
            assert np.all(e <= 1e-10), (c, w, t.kind, e.max())
            worst = max(worst, float(e.max()))
    record_property('e_max', worst)


def test_g24b_whole_element_kernel_and_term_sum():
    """Not a card gate: on 64 cells every cell of element_kernel equals the
    forward unit-cell kernel, a term set's kernel is the sum of its terms'
    kernels, the cells are in mesh order (the flow makes the kernel
    asymmetric), and a stagnant system works too."""
    c = ('msr_2g_flowing', 'zero_flux', 8.0)
    s = _system(c, 64)
    dets = [ns.Detector('w', 'window', x_lo_cm=20.0, x_hi_cm=31.0, groups=(1.0, 0.3)),
            nf.FaceCurrent('Jr', 'right', groups=(1.0, 0.0), normalization='own')]
    terms = nf.void_terms(s)
    w = 2.0
    Ks = [nf.element_kernel(s, dets, [t], w) for t in terms]
    for t, K in zip(terms, Ks):
        assert _e(K, _g24b_reference(s, dets, t, w, range(64))) <= 1e-11
    assert _e(nf.element_kernel(s, dets, terms, w), sum(Ks)) <= 1e-14
    K = Ks[0][0]
    assert _e(K, K[::-1]) > 1e-3
    case = config.load_case(p1.ROOT/'configs'/'cases'/'t1_infinite_medium_1g.yaml')
    st = ns.system_from_case(case)
    sd = [ns.Detector('u', 'uniform'), ns.Detector('w', 'window', x_lo_cm=10.0, x_hi_cm=40.0,
                                                   normalization='own')]
    for kind in ('absorption', 'fission'):
        t = ns.Term(kind, ns.uniform(), 0, 'relative', -1.0)
        K = nf.element_kernel(st, sd, [t], 0.7)
        assert _e(K, _g24b_reference(st, sd, t, 0.7, range(64))) <= 1e-10


def test_element_kernel_electronics_and_own():
    """Not a card gate: element_kernel and field_csd apply each detector's
    'own' 1/y0 (its own y0) and electronics gain exp(-i omega delay)/(1 +
    i omega tau) (written here) to the absolute kernel; the exact route's
    responses carry the same factors."""
    c = ('msr_1g_flowing', 'zero_flux', 8.0)
    s = _system(c, 64)
    el = dict(gain=1.7, time_constant_s=2e-2, delay_s=0.05)
    base = [ns.Detector('a', 'window', x_lo_cm=10.0, x_hi_cm=20.0),
            ns.Detector('b', 'window', x_lo_cm=70.0, x_hi_cm=90.0),
            nf.FaceCurrent('J', 'right')]
    dec = [ns.Detector('a_own', 'window', x_lo_cm=10.0, x_hi_cm=20.0, normalization='own',
                       electronics=el),
           ns.Detector('b_own', 'window', x_lo_cm=70.0, x_hi_cm=90.0, normalization='own'),
           nf.FaceCurrent('J_el', 'right', electronics=el)]
    terms = nf.void_terms(s)
    for w in (0.3, 9.0):
        K0 = nf.element_kernel(s, base, terms, w)
        K1 = nf.element_kernel(s, dec, terms, w)
        f = np.array([my_factor(s, d, w) for d in dec])
        assert _e(K1, f[:, None]*K0) <= 1e-14
    cov = nf.propagating(s, 1.0)
    ex0 = nf.exact_propagating_csd(s, base, terms, [0.3], S_in=1.0,
                                   root_bracket=p1._critical(*c)[1])
    ex1 = nf.exact_propagating_csd(s, dec, terms, [0.3], S_in=1.0,
                                   root_bracket=p1._critical(*c)[1])
    f = np.array([my_factor(s, d, 0.3) for d in dec])
    assert _e(ex1['responses'][0, 0], f*ex0['responses'][0, 0]) <= 1e-14
    r0 = nf.field_csd(s, base, terms, cov, [0.3])
    r1 = nf.field_csd(s, dec, terms, cov, [0.3])
    assert _e(r1['S_y'][0], np.outer(f, f.conj())*r0['S_y'][0]) <= 1e-13


# ===========================================================================
# G2.5 PSD and refusals
# ===========================================================================

@pytest.mark.parametrize('w', (30.0, 100.0))
def test_g25_long_coherence_csd_is_hermitian(w):
    """Gate G2.5 (added case): l = 1e5 cm on the 1-G zero-flux loop slab,
    n = 512, at 30 and 100 rad/s (default void, D_1D): field_csd returns,
    and its S_y passes spectra.check_csd (the plain product K Sigma K^H
    misses Hermitian symmetry there, addendum B3); S_y is Hermitian bit for
    bit and equals the Hermitian part of K Sigma K^H (built here)."""
    c = ('msr_1g_flowing', 'zero_flux', 8.0)
    s = _system(c, 512)
    dets, terms = _dets(s, c), nf.void_terms(s)
    cov = nf.propagating(s, 1.0, ell=1e5)
    r = nf.field_csd(s, dets, terms, cov, [w])
    S = r['S_y'][0]
    check_psd_y(S[None])
    np.testing.assert_array_equal(S, S.conj().T)
    K = nf.element_kernel(s, dets, terms, w)
    P = K@cov.matrix(w)@K.conj().T
    assert _e(S, 0.5*(P+P.conj().T)) <= 1e-13
    check_psd_cov(cov.matrix(w))
    assert r['rank1_factor'] is None and r['rank1_level'] is None


def test_g25_rank_one_covariance_at_1024_cells(record_property):
    """Gate G2.5 (owner G2.4 (a)): the rank-1 Sigma_p of G2.7 at n = 1024
    (l = inf, 0.1 and 30 rad/s) passes check_cell_covariance (smallest
    eigenvalue >= -1e-12 x the largest). Recorded: the smallest eigenvalue
    over the largest and over max|S| (spectra.check_csd's scale, which
    grows to n max|S| for a rank-1 matrix: its rule is not the criterion
    for n x n covariances)."""
    s = _system(('msr_1g_flowing', 'zero_flux', 8.0), 1024)
    for w in (0.1, 30.0):
        sig = nf.propagating(s, 1.0).matrix(w)
        check_psd_cov(sig)
        out = nf.check_cell_covariance(sig[None])
        assert out.shape == (1, 1024, 1024)
        ev = np.linalg.eigvalsh(sig)
        record_property(f'min_over_largest_{w:g}', float(ev[0]/ev[-1]))
        record_property(f'min_over_maxabs_{w:g}', float(ev[0]/np.abs(sig).max()))


def _signed_rho(m, k, ell):
    x = m.cell_centers
    d = x[:, None]-x[None, :]
    return np.exp(-1j*k*d)*np.exp(-d/ell)


def test_g25_refusals():
    """Gate G2.5: refusals (ValueError) of a non-PSD explicit covariance
    (constant, grid and callable forms, the callable at each call), a
    signed-distance rho (non-Hermitian; its lower triangle is that of a PSD
    matrix), a non-uniform term shape, mixed amplitude units, a RemovalTerm
    with g == h, a group out of range or relative with scatter[g, h] = 0;
    removal or source terms in exact_propagating_csd; propagating on a
    stagnant system without u_p, u_p <= 0 or NaN, ell <= 0 or NaN, S_in
    negative or non-finite, a window outside [0, L] or empty; local_white
    with sigma2 negative, non-finite or of the wrong shape."""
    c = ('msr_2g_flowing', 'zero_flux', 8.0)
    s = _system(c, 64)
    m, n = s.mesh, 64
    dets = [ns.Detector('w', 'window', x_lo_cm=20.0, x_hi_cm=30.0, groups=(1.0, 1.0))]
    terms = nf.void_terms(s)
    # non-PSD explicit covariances
    bad = np.diag(np.r_[1.0, -1e-3, np.ones(n-2)])
    with pytest.raises(ValueError, match='positive semidefinite'):
        nf.explicit_covariance(bad)
    with pytest.raises(ValueError, match='positive semidefinite'):
        nf.explicit_covariance(np.array([bad, np.eye(n)]), [1.0, 2.0])
    cb = nf.explicit_covariance(lambda w: bad if w > 1.5 else np.eye(n))
    cb.matrix(1.0)
    with pytest.raises(ValueError, match='positive semidefinite'):
        cb.matrix(2.0)
    with pytest.raises(ValueError, match='positive semidefinite'):
        nf.field_csd(s, dets, terms, cb, [1.0, 2.0])
    # signed-distance rho: non-Hermitian, though eigvalsh of its lower triangle is >= 0
    sr = _signed_rho(m, 0.15, 5.0)
    herm = np.tril(sr)+np.tril(sr, -1).conj().T
    assert np.linalg.eigvalsh(sr).min() >= -1e-12*np.linalg.eigvalsh(herm).max()
    for form in (lambda: nf.explicit_covariance(sr), lambda: nf.check_cell_covariance(sr[None]),
                 lambda: nf.explicit_covariance(lambda w: sr).matrix(1.0)):
        with pytest.raises(ValueError, match='Hermitian'):
            form()
    nf.explicit_covariance(herm)
    # term sets
    with pytest.raises(ValueError, match='uniform'):
        nf.element_kernel(s, dets, [ns.Term('absorption', ns.window(0.0, 10.0), 0)], 1.0)
    with pytest.raises(ValueError, match='one amplitude unit'):
        nf.element_kernel(s, dets, [ns.Term('absorption', ns.uniform(), 0, 'relative'),
                                    ns.Term('fission', ns.uniform(), 1, '1/cm')], 1.0)
    with pytest.raises(ValueError, match='one amplitude unit'):
        nf.field_csd(s, dets, [nf.RemovalTerm(1, 0, '1/cm'),
                               ns.Term('absorption', ns.uniform(), 0)],
                     nf.local_white(s, 1.0), [1.0])
    with pytest.raises(ValueError):
        nf.element_kernel(s, dets, [], 1.0)
    with pytest.raises(ValueError, match='differ'):
        nf.RemovalTerm(1, 1)
    for g, h in ((2, 0), (0, 2)):
        with pytest.raises(ValueError, match='out of range'):
            nf.element_kernel(s, dets, [nf.RemovalTerm(g, h, '1/cm')], 1.0)
    with pytest.raises(ValueError, match='scatter'):
        nf.element_kernel(s, dets, [nf.RemovalTerm(0, 1)], 1.0)
    nf.element_kernel(s, dets, [nf.RemovalTerm(0, 1, '1/cm')], 1.0)   # upscatter, absolute
    for bad_c in (0.0, math.nan, 1j):
        with pytest.raises(ValueError):
            nf.RemovalTerm(1, 0, coefficient=bad_c)
    with pytest.raises(ValueError):
        nf.RemovalTerm(-1, 0)
    with pytest.raises(ValueError):
        nf.RemovalTerm(1, 0, unit='n/(cm^3 s)')
    # removal or source terms in the exact route
    br = p1._critical(*c)[1]
    for t in (nf.RemovalTerm(1, 0), ns.Term('source', ns.uniform(), 0)):
        with pytest.raises(ValueError):
            nf.exact_propagating_csd(s, dets, [t], [1.0], S_in=1.0, root_bracket=br)
    with pytest.raises(ValueError):
        nf.exact_propagating_csd(s, dets, list(terms), [1.0], S_in=1.0, root_bracket=br)
    # propagating
    case = config.load_case(p1.ROOT/'configs'/'cases'/'t1_infinite_medium_1g.yaml')
    st = ns.system_from_case(case)
    with pytest.raises(ValueError, match='u_p'):
        nf.propagating(st, 1.0)
    nf.propagating(st, 1.0, u_p=10.0)
    for u_p in (0.0, -1.0, math.nan, True, 'x'):
        with pytest.raises(ValueError, match='u_p'):
            nf.propagating(s, 1.0, u_p=u_p)
    for ell in (0.0, -2.0, math.nan):
        with pytest.raises(ValueError, match='ell'):
            nf.propagating(s, 1.0, ell=ell)
    for S_in in (-1e-9, math.inf, math.nan, 1j, [1.0, 2.0]):
        with pytest.raises(ValueError, match='S_in'):
            nf.propagating(s, S_in)
    for W in ((-1.0, 50.0), (10.0, 100.5), (40.0, 40.0), (60.0, 50.0), (math.nan, 10.0)):
        with pytest.raises(ValueError, match='window'):
            nf.propagating(s, 1.0, window=W)
    # local_white
    for sig2 in (-1.0, math.nan, math.inf, np.ones(63), np.ones((64, 1)), 1j,
                 np.r_[np.ones(63), -1.0]):
        with pytest.raises(ValueError, match='sigma2'):
            nf.local_white(s, sig2)
    nf.local_white(s, np.linspace(0.0, 2.0, 64))


def test_covariance_conversions_and_mesh_checks():
    """Not a card gate: per rad/s and two-sided inputs are converted to
    one-sided per Hz (x 2 pi, x 2) in every builder; an explicit grid
    covariance is looked up by omega and refused off its grid; a covariance
    built on another mesh (another cell count, or the same count with other
    widths) is refused by field_csd; field_csd adds the
    detector noise S_e and returns the detector_spectra keys with the
    covariance description."""
    c = ('msr_1g_flowing', 'zero_flux', 8.0)
    s = _system(c, 64)
    dets = [ns.Detector('w', 'window', x_lo_cm=20.0, x_hi_cm=30.0), nf.FaceCurrent('J', 'left')]
    terms = nf.void_terms(s)
    dx = s.mesh.cell_widths
    assert np.allclose(np.diag(nf.local_white(s, 3.0, per='rad/s').matrix(1.0)).real,
                       2*np.pi*3.0/dx, rtol=1e-15)
    assert np.allclose(np.diag(nf.local_white(s, 3.0, sides='two').matrix(1.0)).real,
                       6.0/dx, rtol=1e-15)
    p = nf.propagating(s, 1.0)
    for kw, f in ((dict(per='rad/s'), 2*np.pi), (dict(sides='two'), 2.0),
                  (dict(per='rad/s', sides='two'), 4*np.pi)):
        assert _e(nf.propagating(s, 1.0, **kw).matrix(2.0), f*p.matrix(2.0)) <= 1e-15
        assert _e(nf.explicit_covariance(np.eye(64), **kw).matrix(2.0), f*np.eye(64)) <= 1e-15
    grid = nf.explicit_covariance(np.array([np.eye(64), 2*np.eye(64)]), [1.0, 2.0])
    np.testing.assert_array_equal(grid.matrix(2.0), 2*np.eye(64))
    with pytest.raises(ValueError, match='grid'):
        grid.matrix(1.5)
    with pytest.raises(ValueError):
        nf.explicit_covariance(np.eye(64), [1.0])
    with pytest.raises(ValueError):
        nf.explicit_covariance(np.array([np.eye(64)]))
    other = _system(c, 32)
    for cov in (nf.local_white(other, 1.0), nf.propagating(other, 1.0),
                nf.explicit_covariance(np.eye(32))):
        with pytest.raises(ValueError, match='mesh|cells'):
            nf.field_csd(s, dets, terms, cov, [1.0])
    g64 = _bare_system(p1._graded(64, 3.0))         # same n, other widths
    for cov in (nf.local_white(g64, 1.0), nf.propagating(g64, 1.0)):
        with pytest.raises(ValueError, match='another mesh'):
            nf.field_csd(s, dets, terms, cov, [1.0])
    om = np.array([0.5, 4.0])
    se = spectra.white_detector_noise(om/(2*np.pi), [2e-6, 3e-6])
    r0 = nf.field_csd(s, dets, terms, p, om)
    r1 = nf.field_csd(s, dets, terms, p, om, noise_csd=se)
    np.testing.assert_array_equal(r1['S_y'], r0['S_y']+se)
    np.testing.assert_array_equal(r1['S_e'], se)
    assert r1['detector_noise'] and not r0['detector_noise']
    np.testing.assert_array_equal(r0['S_e'], 0)
    for key in ('f_hz', 'omega_rad_s', 'S_y', 'S_e', 'apsd', 'coherence', 'phase',
                'conventions', 'below_verified_band', 'above_verified_band',
                'verified_band_rad_s', 'verified_band_hz', 'covariance', 'rank1_factor',
                'rank1_level', 'propagating_unverified', 'propagating_verification',
                'backward_error'):
        assert key in r0, key
    assert 'S_q' not in r0
    np.testing.assert_array_equal(r0['f_hz'], om/(2*np.pi))
    np.testing.assert_allclose(r0['apsd'], np.real(np.einsum('fii->fi', r0['S_y'])), rtol=1e-15)
    assert r0['covariance']['kind'] == 'propagating' and r0['covariance']['rank_one']
    assert r0['backward_error'].shape == (2, 2) and np.all(r0['backward_error'] <= 1e-12)
    assert r0['conventions']['cross_spectrum'] == 'S_ij = E[Y_i conj(Y_j)]'
    with pytest.raises(ValueError):
        nf.field_csd(s, dets, terms, p, om, noise_csd=se[:1])


# ===========================================================================
# G2.6 removal term
# ===========================================================================

@pytest.mark.parametrize('c', TWO_G, ids=_id)
def test_g26_removal_term(c, record_property):
    """Gate G2.6: on the 2-G configurations of C8 (n = 512), the removal
    forcing of (g, h) = (1, 0) per unit absolute delta (1/cm, coefficient 1)
    equals an absorption term on h (1/cm) plus a source in g of shape delta
    phi0_h: e <= 1e-15; and (A(S + h E_gh) - A(S - h E_gh)) x0/(2 h) = -b,
    h = 1e-3 scatter[g, h], on Omega_P, within C eps max|A_hh|/(2 h) of
    max|b| (owner G2.6 (b), C = 10; A assembled here by coupled_block with
    the scatter entry moved; x0 = (phi0, 0)). The relative unit's delta is
    coefficient x scatter[g, h]. Measured (owl, native): identity 0 (bit for
    bit); the finite-difference e at most 0.548 of eps max|A_hh|/(2 h)
    (reflecting faces; 0.365 and 0.196 on the zero-flux loop and open
    slabs), a factor of 18 below C."""
    s = _system(c, 512)
    G, n = s.G, s.n
    g, h = 1, 0
    S0 = np.array(s.medium['scatter'], dtype=float)
    assert S0[g, h] == 8.3e-3 and S0[h, g] == 0
    t = nf.RemovalTerm(g, h, '1/cm', 1.0)
    for w in OMEGA_P:
        b, bc = t.forcing(s, w)
        assert bc is None and b.shape == (G, n)
        a = ns.Term('absorption', ns.uniform(), h, '1/cm', 1.0).forcing(s, w)[0]
        q = ns.Term('source', ns.explicit(s.phi0[h]), g).forcing(s, w)[0]
        assert _e(b, a+q) <= 1e-15
        np.testing.assert_array_equal(b[h], -s.phi0[h])
        np.testing.assert_array_equal(b[g], s.phi0[h])
    rel = nf.RemovalTerm(g, h, 'relative', -0.7).forcing(s, 1.0)[0]
    np.testing.assert_allclose(rel, -0.7*8.3e-3*t.forcing(s, 1.0)[0], rtol=1e-15)
    step = 1e-3*S0[g, h]
    x0 = np.zeros(n*(G+s.C))
    x0[:G*n] = s.phi0.ravel()
    worst = 0.0
    for w in OMEGA_P:
        blocks = []
        for sign in (1.0, -1.0):
            Sm = S0.copy()
            Sm[g, h] += sign*step
            blocks.append(flowing.coupled_block(s.mesh, dict(s.medium, scatter=Sm.tolist()),
                                                s.precursors, w, s.loop_time_s,
                                                s.return_fraction, left=s.faces[0],
                                                right=s.faces[1]))
        fd = ((blocks[0]-blocks[1])@x0)/(2*step)
        b = t.forcing(s, w)[0].ravel()
        e = np.abs(fd[:G*n]+b).max()/np.abs(b).max()
        assert np.all(fd[G*n:] == 0)
        A = nf.system_block(s, w).tocsr()
        a_hh = np.abs(A.diagonal()[h*n:(h+1)*n]).max()
        bound = 10*EPS*a_hh/(2*step)
        assert e <= bound, (c, w, e, bound)
        worst = max(worst, e/(EPS*a_hh/(2*step)))
    record_property('e_over_eps_Ahh_2h_max', worst)


def test_void_terms_definition():
    """Not a card gate: void_terms is relative absorption (-c_a, weight 1 on
    each group with sigma_a > 0), relative fission (-c_f, nu_sigma_f > 0)
    and RemovalTerm(g, h, 'relative', -c_r) for each scatter[g, h] > 0;
    zero coefficients omit their terms; a group without the cross section
    gets weight 0 (here a 2-G medium with nu_sigma_f,0 = 0, phi0 given)."""
    s2 = _system(('msr_2g_flowing', 'reflecting', 8.0), 64)
    t = nf.void_terms(s2, c_a=0.4, c_f=0.6, c_r=0.8)
    assert [x.kind for x in t] == ['absorption', 'fission', 'removal']
    assert t[0].coefficient == -0.4 and t[1].coefficient == -0.6 and t[2].coefficient == -0.8
    assert t[0].groups == (1.0, 1.0) and t[1].groups == (1.0, 1.0)
    assert all(x.unit == 'relative' for x in t)
    assert all(x.shape.kind == 'uniform' for x in t[:2])
    assert (t[2].to_group, t[2].from_group) == (1, 0)
    assert [x.kind for x in nf.void_terms(s2, c_r=0)] == ['absorption', 'fission']
    assert [x.kind for x in nf.void_terms(s2, c_f=0, c_r=0)] == ['absorption']
    assert [x.kind for x in nf.void_terms(s2, c_a=0, c_f=0)] == ['removal']
    with pytest.raises(ValueError):
        nf.void_terms(s2, c_a=0, c_f=0, c_r=0)
    s1 = _system(('msr_1g_flowing', 'reflecting', 8.0), 64)
    assert [x.kind for x in nf.void_terms(s1)] == ['absorption', 'fission']
    med, pre = p1._material('msr_2g_flowing')
    m = slab_1d(L, 64)
    sx = ns.NoiseSystem('flowing', m, dict(med, nu_sigma_f=[0.0, 2.02e-2]), pre,
                        np.ones((2, 64)), (0.1, 1e3), 8.0, 1.0)
    t = nf.void_terms(sx)
    assert t[1].groups == (0.0, 1.0) and t[0].groups == (1.0, 1.0)
    K = nf.element_kernel(sx, [ns.Detector('u', 'uniform', groups=(1.0, 1.0))], t, 1.0)
    assert np.all(np.isfinite(K))
    # the void's sign: S_y of the void equals that of the negated cross sections
    c = ('msr_1g_flowing', 'zero_flux', 8.0)
    s = _system(c, 64)
    dets = [ns.Detector('w', 'window', x_lo_cm=40.0, x_hi_cm=50.0)]
    K = nf.element_kernel(s, dets, nf.void_terms(s), 1.0)
    ref = (nf.element_kernel(s, dets, [ns.Term('absorption', ns.uniform(), 0)], 1.0)
           + nf.element_kernel(s, dets, [ns.Term('fission', ns.uniform(), 0)], 1.0))
    assert _e(K, -ref) <= 1e-14


# ===========================================================================
# G2.7 exact rank-1
# ===========================================================================

G27_A1 = (0.1, 0.3, 0.8)
G27_ORDER = (0.1, 0.3)


@functools.lru_cache(maxsize=None)
def _g27(c, n, kind, omegas):
    """(e (F, D), y_FV (F, D), y_ex (F, D), estimates (F,)) for the void
    ('void': c_a = c_f = 1, c_r = 0) or the absorption-only void ('abs'):
    y_FV = m, the rank-1 factor of field_csd's S_y, y_ex the exact route's
    responses written here."""
    s = _system(c, n)
    dets = _dets(s, c)
    terms = nf.void_terms(s, c_r=0.0) if kind == 'void' else nf.void_terms(s, c_f=0.0, c_r=0.0)
    forcing = exact_forcing(c, 1.0, 1.0 if kind == 'void' else 0.0)
    r = nf.field_csd(s, dets, terms, nf.propagating(s, 1.0), omegas)
    m = r['rank1_factor']
    yex = np.empty_like(m)
    est = np.empty(len(omegas))
    for i, w in enumerate(omegas):
        yex[i], est[i] = my_exact_y(c, s, dets, w, w/s.u, forcing)
        check_psd_y(r['S_y'][i:i+1])
    return np.abs(m-yex)/np.abs(yex), m, yex, est


def _g27_idx():
    return OMEGA_P if FULL else (0.1, 0.3, 30.0)


@pytest.mark.parametrize('c', C8, ids=_id)
def test_g27_exact_rank_one(c, record_property):
    """Gate G2.7 under the owner's OQ-19 (a): l = inf, full window, D_1D
    (face currents through the FV row applied to the exact cell averages),
    the exact route with the configuration's critical sigma_a and root
    bracket; e = |y_FV - y_ex|/|y_ex| per (configuration, detector, omega):
    (a1) the void (c_a = c_f = 1, c_r = 0) at {0.1, 0.3, 0.8} rad/s
    (<= omega_res(1024) = 0.8014 rad/s): e(1024) <= 2e-2 and e(1024) <
    e(256); log4(e(256)/e(1024)) >= 0.8 at {0.1, 0.3} rad/s (<=
    omega_res(256) = 0.4007 rad/s); (a2) the absorption-only void (c_f =
    c_r = 0) on Omega_P: e(1024) <= 2e-2. Recorded, not gated: the verdict
    as written (the void on Omega_P, orders at omega <= 3 rad/s), e(512), (a1)
    at 3 and 30 rad/s and (a2)'s orders, all of them under G2.9's flags
    (flagged on 256 and 512 cells, and above omega_res with fission).
    Default: (a1) in full, (a2) at 0.1, 0.3 and 30 rad/s (each
    configuration's worst point of (a2) is one of them); (a2) on all of
    Omega_P and the recorded values under MSRNOISE_ST_P2_FULL=1. Measured
    (owl, native; full grid): (a1) e(1024) at most 8.216e-3 (2-G zero flux,
    open inlet, 0.1 rad/s), orders at least 0.9953 (2-G reflecting, open
    inlet); (a2) at most 1.2794e-2 (2-G zero flux, loop, 30 rad/s). As
    written it fails (recorded): the void reaches e(1024) = 3.46e-2 and 0.235
    at 3 rad/s (1-G reflecting, loop and open) and 2.5e-2 to 1.56 at 30 rad/s
    (every configuration), and its order falls to 0.608 at 0.8 rad/s (2-G
    zero flux, open) and 0.777 at 3 rad/s (1-G zero flux, open)."""
    a1 = G27_A1
    e1024, _, _, est = _g27(c, 1024, 'void', a1)
    e256 = _g27(c, 256, 'void', a1)[0]
    assert np.all(est <= 1e-3)
    assert np.all(e1024 <= 2e-2), (c, e1024.max())
    assert np.all(e1024 < e256), (c, np.argwhere(e1024 >= e256))
    order = np.log(e256/e1024)/np.log(4)
    q = [i for i, w in enumerate(a1) if w in G27_ORDER]
    assert np.all(order[q] >= 0.8), (c, order[q].min())
    om2 = _g27_idx()
    a2 = _g27(c, 1024, 'abs', om2)[0]
    assert np.all(a2 <= 2e-2), (c, a2.max())
    record_property('a1_e1024_max', float(e1024.max()))
    record_property('a1_order_min', float(order[q].min()))
    record_property('a2_e1024_max', float(a2.max()))
    if FULL:
        a2_256 = _g27(c, 256, 'abs', om2)[0]
        ev = _g27(c, 1024, 'void', OMEGA_P)[0]
        ev256 = _g27(c, 256, 'void', OMEGA_P)[0]
        ev512 = _g27(c, 512, 'void', OMEGA_P)[0]
        o = np.log(ev256/ev)/np.log(4)
        written = bool(np.all(ev <= 2e-2) and np.all(o[:4] >= 0.8))
        record_property('as_written_verdict', written)
        record_property('as_written_e1024_max', float(ev.max()))
        record_property('as_written_order_min_le_3', float(o[:4].min()))
        record_property('void_e1024_per_omega', ev.max(axis=1).tolist())
        record_property('void_e512_per_omega', ev512.max(axis=1).tolist())
        record_property('void_order_min_per_omega', o.min(axis=1).tolist())
        record_property('a2_order_min_per_omega',
                        (np.log(a2_256/a2)/np.log(4)).min(axis=1).tolist())


def test_g27_exact_route_responses_are_the_reference():
    """Not a card gate: exact_propagating_csd at l = inf returns as
    responses the detector rows applied to propagating_reference's cell
    averages at k = omega/u (relative amplitudes times the critical cross
    sections; 'own' over y0), and S_y = S_in y y^H (here S_in = 3); u_p
    sets k (u_p = inf: k = 0)."""
    c = ('msr_2g_flowing', 'zero_flux', 8.0)
    s = _system(c, 256)
    dets = _dets(s, c)[::5]
    terms = nf.void_terms(s, c_r=0.0)
    br = p1._critical(*c)[1]
    fc = exact_forcing(c)
    for w, u_p in ((0.3, None), (3.0, 7.0), (0.8, math.inf)):
        ex = nf.exact_propagating_csd(s, dets, terms, [w], S_in=3.0, u_p=u_p, root_bracket=br)
        k = w/s.u if u_p is None else (0.0 if math.isinf(u_p) else w/u_p)
        assert ex['k'][0] == pytest.approx(k, rel=1e-15, abs=0)
        y, est = my_exact_y(c, s, dets, w, k, fc)
        assert _e(ex['responses'][0, 0], y) <= 1e-12
        assert _e(ex['S_y'][0], 3.0*np.outer(y, y.conj())) <= 1e-12
        assert ex['error_estimate'][0, 0] == est


# ===========================================================================
# G2.8 exact decorrelated
# ===========================================================================

def _exact(s, dets, terms, w, ell, nodes, panels, br, S_in=1.0):
    return nf.exact_propagating_csd(s, dets, terms, [w], S_in=S_in, ell=ell, n_theta=nodes,
                                    panels=panels, root_bracket=br)


def _check_exact_quadrature(c, s, dets, ex, w, ell, nodes, panels, S_in, spot):
    """The exact route's nodes, weights and S_y rebuilt here: theta and its
    weights/pi from my_theta_rule, k' = k - tan(theta)/ell, S_y = S_in sum_j
    v_j y_j y_j^H from its responses, and the responses at the nodes
    `spot` recomputed here (propagating_reference, rows written here)."""
    k = w/s.u
    th, v = my_theta_rule(nodes, panels, k, ell)
    np.testing.assert_allclose(ex['theta'][0], th, rtol=0, atol=1e-15)
    np.testing.assert_allclose(ex['weights'][0], v/np.pi, rtol=1e-14, atol=0)
    np.testing.assert_allclose(ex['k_prime'][0], k-np.tan(th)/ell, rtol=1e-13, atol=1e-15)
    Y = ex['responses'][0]
    S = S_in*np.einsum('j,jd,je->de', v/np.pi, Y, Y.conj())
    assert _e(ex['S_y'][0], S) <= 1e-13
    fc = exact_forcing(c, 1.0, 1.0)
    for j in spot:
        y, _ = my_exact_y(c, s, dets, w, k-np.tan(th[j])/ell, fc)
        assert _e(Y[j], y) <= 1e-12, j
    check_psd_y(ex['S_y'])


def test_g28_default_case(record_property):
    """Gate G2.8, the default-suite case: 1-G zero-flux loop slab, omega =
    0.3 rad/s, l = 20 cm, D_1D, the term set of G2.7 (c_a = c_f = 1, c_r =
    0): the exact route with 32 and with 64 theta nodes agrees to <= 1e-4
    (e over the D x D matrix), on n = 256 cells (the theta rule does not
    depend on the mesh; the full grid runs n = 1024); the nodes, weights and
    S_y are rebuilt here, and three responses recomputed here. Added: the
    FV route (field_csd, l = 20 cm) at n = 256 against the 64-node exact
    route, e <= 2e-2 (the card's FV check is at n = 1024, full grid).
    Measured (owl, native): 32 against 64 nodes 6.39e-6; FV 6.32e-3."""
    c = ('msr_1g_flowing', 'zero_flux', 8.0)
    s = _system(c, 256)
    dets, terms = _dets(s, c), nf.void_terms(s, c_r=0.0)
    br = p1._critical(*c)[1]
    w, ell = 0.3, 20.0
    e32 = _exact(s, dets, terms, w, ell, 32, 1, br)
    e64 = _exact(s, dets, terms, w, ell, 64, 1, br)
    _check_exact_quadrature(c, s, dets, e64, w, ell, 64, 1, 1.0, (0, 31, 63))
    eq = _e(e32['S_y'][0], e64['S_y'][0])
    fv = nf.field_csd(s, dets, terms, nf.propagating(s, 1.0, ell=ell), [w])
    efv = _e(fv['S_y'][0], e64['S_y'][0])
    record_property('e_32_64', eq)
    record_property('e_fv_256', efv)
    assert eq <= 1e-4, eq
    assert efv <= 2e-2, efv
    assert np.all(e64['error_estimate'] <= 1e-3)


def test_g28_two_panel_rule_and_scaling():
    """Not a card gate: the panels=2 rule puts n_theta/2 Gauss-Legendre
    nodes on each of [-pi/2, atan(k l)] and [atan(k l), pi/2] (rebuilt
    here), S_y scales with S_in, and the theta weights sum to pi (so the
    weights over pi sum to 1: p_l carries its 1/pi). 16 cells, 8 nodes."""
    c = ('msr_2g_flowing', 'zero_flux', 8.0)
    s = _system(c, 16)
    dets = [ns.Detector('w', 'window', x_lo_cm=30.0, x_hi_cm=50.0, groups=(1.0, 1.0)),
            nf.FaceCurrent('J', 'right', groups=(1.0, 0.0), normalization='own')]
    terms = nf.void_terms(s, c_r=0.0)
    br = p1._critical(*c)[1]
    w, ell = 3.0, 5.0
    ex2 = _exact(s, dets, terms, w, ell, 8, 2, br, S_in=2.0)
    _check_exact_quadrature(c, s, dets, ex2, w, ell, 8, 2, 2.0, (0, 3, 4, 7))
    tp = math.atan(w/s.u*ell)
    assert np.all(ex2['theta'][0, :4] < tp) and np.all(ex2['theta'][0, 4:] > tp)
    assert ex2['weights'][0].sum() == pytest.approx(1.0, rel=1e-14)
    ex1 = _exact(s, dets, terms, w, ell, 8, 1, br, S_in=0.5)
    _check_exact_quadrature(c, s, dets, ex1, w, ell, 8, 1, 0.5, (2,))
    assert ex1['weights'][0].sum() == pytest.approx(1.0, rel=1e-14)
    with pytest.raises(ValueError, match='even'):
        _exact(s, dets, terms, w, ell, 7, 2, br)
    for bad in (0, 3, True):
        with pytest.raises(ValueError, match='panels'):
            _exact(s, dets, terms, w, ell, 8, bad, br)
    for bad in (0, -4, 2.0):
        with pytest.raises(ValueError, match='n_theta'):
            _exact(s, dets, terms, w, ell, bad, 1, br)


G28_CASES = [(c, ell, w) for c in ZF_LOOP for ell in (5.0, 20.0) for w in (0.3, 3.0)]


@full_only
@pytest.mark.parametrize('c,ell,w', G28_CASES,
                         ids=[f'{_id(c)}-l{ell:g}-w{w:g}' for c, ell, w in G28_CASES])
def test_g28_exact_decorrelated(c, ell, w, record_property):
    """Gate G2.8 under the owner's OQ-20 (a) and G2.8 (b) (opt-in,
    MSRNOISE_ST_P2_FULL=1): l in {5, 20} cm, omega in {0.3, 3} rad/s, the 1-G
    and 2-G zero-flux loop configurations, n = 1024, D_1D, G2.7's term set:
    the plain 128-node theta rule against the panels=2 128-node rule within
    1e-6 per omega over the D x D matrix; where they differ by more, the two
    256-node rules within 1e-6, every 256-node node accepted by the
    reference (a refusal stops: exact_propagating_csd raises naming the
    node); the FV route (field_csd at n = 1024) against the resolved route
    (the plain 128-node one, or the plain 256-node one where escalated)
    e <= 2e-2. Recorded, not gated: the plain 64 against 128 nodes and the
    verdict as written (<= 1e-6). The nodes, weights and S_y of the plain
    128-node route are rebuilt here, with two responses recomputed here.
    Measured (owl, native): plain 128 against panels=2 128 at most 2.8e-7,
    except 1.448e-6 on the 2-G slab at l = 20 cm, 3 rad/s, which escalates:
    the two 256-node rules agree to 1.80e-7, every node accepted; FV against
    the resolved route at most 1.342e-3 (2-G, l = 5 cm, 0.3 rad/s); as
    written (64 against 128) 1.5e-8 to 7.6e-7 at 0.3 rad/s and 1.13e-6,
    4.56e-5, 4.52e-6, 4.54e-5 at 3 rad/s (1-G l = 5, 20 cm; 2-G l = 5,
    20 cm): it fails at 3 rad/s."""
    s = _system(c, 1024)
    dets, terms = _dets(s, c), nf.void_terms(s, c_r=0.0)
    br = p1._critical(*c)[1]
    e128 = _exact(s, dets, terms, w, ell, 128, 1, br)
    _check_exact_quadrature(c, s, dets, e128, w, ell, 128, 1, 1.0, (0, 77))
    e128s = _exact(s, dets, terms, w, ell, 128, 2, br)
    e64 = _exact(s, dets, terms, w, ell, 64, 1, br)
    q128 = _e(e128['S_y'][0], e128s['S_y'][0])
    q64 = _e(e64['S_y'][0], e128['S_y'][0])
    record_property('e_128_plain_vs_panels2', q128)
    record_property('e_64_vs_128_plain', q64)
    record_property('as_written_verdict', bool(q64 <= 1e-6))
    resolved = e128
    if q128 > 1e-6:
        e256 = _exact(s, dets, terms, w, ell, 256, 1, br)
        e256s = _exact(s, dets, terms, w, ell, 256, 2, br)
        q256 = _e(e256['S_y'][0], e256s['S_y'][0])
        record_property('e_256_plain_vs_panels2', q256)
        assert q256 <= 1e-6, (c, ell, w, q128, q256)
        resolved = e256
    fv = nf.field_csd(s, dets, terms, nf.propagating(s, 1.0, ell=ell), [w])
    efv = _e(fv['S_y'][0], resolved['S_y'][0])
    record_property('e_fv_1024', efv)
    check_psd_cov(nf.propagating(s, 1.0, ell=ell).matrix(w))
    assert efv <= 2e-2, (c, ell, w, efv)


# ===========================================================================
# G2.9 flags
# ===========================================================================

G29_OMEGA = (0.5, 0.9, 30.0, 31.0)


def _my_flags(s, fission, omega):
    """The addendum C rule written here."""
    dx = float(s.mesh.cell_widths.max())
    coarse = s.n < 1024 or dx > (100.0/1024.0)*(1+1e-12)
    res = None
    if s.precursors:
        lam = min(p['lambda'] for p in s.precursors)
        res = math.sqrt(2*lam*s.u*2e-2/dx)
    out = []
    for w in omega:
        f = coarse or w > 30.0
        if fission:
            f = f or res is None or w > res
        out.append(f)
    return np.array(out), res


@pytest.mark.parametrize('c', (('msr_1g_flowing', 'zero_flux', 8.0),
                               ('msr_2g_flowing', 'reflecting', None)), ids=_id)
@pytest.mark.parametrize('n', (512, 1024))
@pytest.mark.parametrize('kind', ('void', 'absorption'))
def test_g29_flags(n, kind, c):
    """Gate G2.9: field_csd's propagating_unverified on a grid holding 0.5,
    0.9, 30 and 31 rad/s at n = 512 and 1024 (the 1-G zero-flux loop and
    the 2-G reflecting open-inlet slabs), for the default void (with its
    removal term on 2-G) and an absorption-only void: the flag pattern exactly
    (n = 512: every omega; n = 1024: the void above omega_res(1024) =
    0.8014 rad/s, i.e. 0.9, 30 and 31 rad/s, absorption only above 30 rad/s,
    i.e. 31 rad/s); the band flags of the system beside them; nothing
    removed (S_y at every omega)."""
    s = _system(c, n)
    terms = nf.void_terms(s) if kind == 'void' else nf.void_terms(s, c_f=0.0, c_r=0.0)
    dets = [ns.Detector('w', 'window', x_lo_cm=40.0, x_hi_cm=60.0, groups=(1.0,)*s.G)]
    r = nf.field_csd(s, dets, terms, nf.propagating(s, 1.0), G29_OMEGA)
    expect, res = _my_flags(s, kind == 'void', G29_OMEGA)
    literal = {(512, 'void'): [True]*4, (512, 'absorption'): [True]*4,
               (1024, 'void'): [False, True, True, True],
               (1024, 'absorption'): [False, False, False, True]}[(n, kind)]
    assert expect.tolist() == literal
    np.testing.assert_array_equal(r['propagating_unverified'], literal)
    rec = r['propagating_verification']
    assert rec['advected_omega_res']['omega_res_rad_s'] == pytest.approx(res, rel=1e-14)
    assert rec['mesh_coarse'] == (n < 1024) and rec['fission_term'] == (kind == 'void')
    assert rec['omega_max_rad_s'] == 30.0
    assert r['S_y'].shape == (4, 1, 1) and np.all(r['S_y'][:, 0, 0].real > 0)
    np.testing.assert_array_equal(r['below_verified_band'], [False]*4)
    np.testing.assert_array_equal(r['above_verified_band'], [False]*4)


def test_g29_flags_other_cases():
    """G2.9 beyond the card's grid: a 1024-cell graded mesh (max dx > 100/1024
    cm) is flagged at every omega; 2048 cells are not coarse; a flowing system
    without precursor families has no omega_res, so a term set with fission
    is flagged at every omega and absorption only above 30 rad/s; finite l
    is flagged like l = inf; other covariances carry no flag (all False,
    record None); the band flags are the system's (below 0.1 and above 1e3
    rad/s)."""
    om = (0.05, 0.5, 30.0, 31.0, 2e3)
    m = p1._graded(1024, 1.5)
    s = _bare_system(m)
    det = [ns.Detector('u', 'uniform')]
    ab = [ns.Term('absorption', ns.uniform(), 0)]
    r = nf.field_csd(s, det, ab, nf.propagating(s, 1.0), om)
    assert r['propagating_unverified'].all()
    s2 = _bare_system(slab_1d(L, 2048))
    r = nf.field_csd(s2, det, ab, nf.propagating(s2, 1.0, ell=10.0), om)
    np.testing.assert_array_equal(r['propagating_unverified'], [False, False, False, True, True])
    np.testing.assert_array_equal(r['below_verified_band'], [True, False, False, False, False])
    np.testing.assert_array_equal(r['above_verified_band'], [False, False, False, False, True])
    s0 = _bare_system(slab_1d(L, 1024), precursors=[])
    fi = [ns.Term('fission', ns.uniform(), 0)]
    r = nf.field_csd(s0, det, fi, nf.propagating(s0, 1.0), om)
    assert r['propagating_unverified'].all()
    assert r['propagating_verification']['advected_omega_res']['omega_res_rad_s'] is None
    r = nf.field_csd(s0, det, ab, nf.propagating(s0, 1.0), om)
    np.testing.assert_array_equal(r['propagating_unverified'], [False, False, False, True, True])
    s64 = _bare_system(slab_1d(L, 64))
    for sys_, cov in ((s2, nf.local_white(s2, 1.0)), (s64, nf.explicit_covariance(np.eye(64)))):
        r = nf.field_csd(sys_, det, ab, cov, om[:2])
        assert not r['propagating_unverified'].any()
        assert r['propagating_verification'] is None
