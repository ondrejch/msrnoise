"""The refined decay-heat solves (card TASK-20261111-01 P4-fix1; owner
rulings of 2026-11-17: two refinement steps on the same splu factors, the
residual b - Z z in double-double; REV-81a7d54-03 and -04 folded in).

References are the test's own:

* the residual b - Z z in exact rational arithmetic (fractions.Fraction:
  every double is a rational, so products and sums are exact), against
  which decay_heat.DDResidual must lie within its final rounding plus
  1e-30 of the row scale sum_j (|a|+|b|)(|c|+|d|) + |Re b| + |Im b| (Z = a
  + ib, z = c + id; at most twice (|Z||z| + |b|)_i);
* 50-digit solutions of the module's own double-precision matrices
  (feedback_exact.mp_solve), for forward errors: with a residual in
  double-double the refined solution reaches the working precision (the
  measured error is 0 or one rounding), while a plain-double residual stays
  at about kappa eps (5.8e-11 to 3.3e-10 at 1e-7 rad/s here);
* the componentwise (Oettli-Prager) backward error of the returned states
  on augmented_block's matrix and right sides (feedback_exact.backward_error);
* the test's own one plain refinement step, z0 + Z^-1 (r - Z z0) on one
  splu of Z, written here: the pre-fix solve. The paths without decay heat
  must reproduce it bit for bit (and the plain solve of the thermal rows in
  the zero short-circuit), and on the cases below it is shown to fail;
* the steady salt rise over the core c P0/Wc with decay heat: the slow-
  family limit of DH-3 (core share 8.46/25.19 of a family with lambda =
  1e-8 /s, r = 1) and, about an at-power state, the state's own
  T_out - T_in.

The graded AP-M case (256 cells, widths 1.035^i, first cell 9.0e-4 cm, the
37-family 235U chain on the salt) reproduces in seconds the defect P5's
probe found at M = 4096 (emitter rows of the fastest family at the inlet
cells): one plain step leaves a backward error of 5e-7 to 3e-6 there.
"""
from __future__ import annotations

import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import at_power_exact as ex
import feedback_exact as fx
from msrnoise import at_power, decay_heat as dh, feedback as fb, noise_sim as ns

ROOT = Path(__file__).resolve().parents[1]
U235 = ROOT/'configs'/'feedback'/'decay_heat_u235.yaml'
U = 2.0**-53                       # unit roundoff
DD_REL = 1e-30                     # the dispatch's double-double bound (row scale)
BE_MAX = 1e-10                     # V4 of P5 / AK-5
FE_MAX = 1e-14                     # forward-error bound of the refined solves (45 u)

OLD_SOLVE = ('one splu of the augmented block per omega; every mode solved and refined '
             'once (fixed-precision iterative refinement, same factors)')
OLD_USED_ZERO = 'zero short-circuit (noise_sim.kernel; thermal rows alone)'
OLD_TBE_AUG = 'the thermal rows of the augmented block'
OLD_TBE_ZERO = 'the thermal solve T(omega) theta = b_T,m + P X_m'


# --- exact rational residual ---------------------------------------------------------

def exact_residual(Z, z, b):
    """b - Z z, row by row, in exact rationals: [(Re, Im)] as Fractions,
    and the row scale sum_j (|a|+|b|)(|c|+|d|) + |Re b| + |Im b| (float)."""
    Zr = sp.csr_matrix(Z, dtype=complex)
    out, scale = [], []
    for i in range(Zr.shape[0]):
        lo, hi = Zr.indptr[i], Zr.indptr[i+1]
        re, im = Fraction(complex(b[i]).real), Fraction(complex(b[i]).imag)
        sc = abs(complex(b[i]).real)+abs(complex(b[i]).imag)
        for v, j in zip(Zr.data[lo:hi], Zr.indices[lo:hi]):
            a, bb = Fraction(v.real), Fraction(v.imag)
            c, d = Fraction(complex(z[j]).real), Fraction(complex(z[j]).imag)
            re -= a*c-bb*d
            im -= a*d+bb*c
            sc += (abs(v.real)+abs(v.imag))*(abs(complex(z[j]).real)+abs(complex(z[j]).imag))
        out.append((re, im))
        scale.append(sc)
    return out, np.array(scale)


def dd_excess(got, exact, scale) -> float:
    """The largest error of got beyond one final rounding of the exact
    residual, over the row scale: max_i (|got - exact| - u|exact|)/S_i per
    part (0 when within the rounding)."""
    worst = 0.0
    for g, (re, im), s in zip(np.asarray(got, dtype=complex), exact, scale):
        for gp, ep in ((g.real, re), (g.imag, im)):
            err = abs(Fraction(gp)-ep)-U*abs(ep)
            if err > 0:
                worst = max(worst, float(err/Fraction(s)) if s > 0 else float('inf'))
    return worst


def round_exact(exact) -> np.ndarray:
    return np.array([complex(float(re), float(im)) for re, im in exact])


def _rand_complex(rng, size, lo=-30, hi=30):
    mant = rng.uniform(-1.0, 1.0, size)+1j*rng.uniform(-1.0, 1.0, size)
    expo = rng.integers(lo, hi, size)
    return mant*np.ldexp(1.0, expo)


def random_sparse(rng, m, *, density=0.15, spread=(-30, 30)):
    """A square complex CSR of m rows with row lengths from 0 to m (one
    empty row, one full row), entries over 2^spread."""
    rows, cols, vals = [], [], []
    for i in range(m):
        if i == 1:
            continue                                   # an empty row
        k = m if i == 2 else max(1, int(rng.binomial(m, density)))
        js = rng.choice(m, size=k, replace=False)
        rows += [i]*k
        cols += js.tolist()
        vals += _rand_complex(rng, k, *spread).tolist()
    return sp.csr_matrix((vals, (rows, cols)), shape=(m, m), dtype=complex)


def cancelling_rows(rng, m, n_pairs=6):
    """Rows whose terms cancel in pairs at large magnitude: entries (v, -v,
    v(1 + 2^-40), ...) against z entries that repeat, so the exact row sum
    is many orders below the terms."""
    rows, cols, vals = [], [], []
    for i in range(m):
        js = rng.choice(m, size=2*n_pairs+1, replace=False)
        for p in range(n_pairs):
            v = complex(*rng.uniform(-1, 1, 2))*2.0**int(rng.integers(20, 40))
            rows += [i, i]
            cols += [int(js[2*p]), int(js[2*p+1])]
            vals += [v, -v*(1.0+2.0**-40)]
        rows.append(i)
        cols.append(int(js[-1]))
        vals.append(complex(*rng.uniform(-1, 1, 2)))
    Z = sp.csr_matrix((vals, (rows, cols)), shape=(m, m), dtype=complex)
    Z.sum_duplicates()
    return Z


# =====================================================================================
# DDResidual against exact rationals
# =====================================================================================

@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_dd_residual_random_sparse_exact(seed, record_property):
    """DDResidual(Z)(z, b) = b - Z z within its final rounding plus 1e-30 of
    the row scale, against exact rationals: random sparse complex Z (row
    lengths 0 to m, entries over 2^-30..2^30), random z and b; b = fl(Z z)
    (the residual is the rounding error of Z z, the whole sum cancels); and
    z with equal real and imaginary parts (the cross terms a d and b c of
    equal size, so the sign of the imaginary cross term shows)."""
    rng = np.random.default_rng(1000+seed)
    m = 40
    Z = random_sparse(rng, m)
    res = dh.DDResidual(Z)
    worst = {}
    z = _rand_complex(rng, m)
    b = _rand_complex(rng, m)
    zero_b = np.zeros(m, dtype=complex)
    exact_zz, _ = exact_residual(Z, z, zero_b)
    b_cancel = -round_exact(exact_zz)                  # fl(Z z): b - Z z is its rounding error
    w = rng.uniform(-1, 1, m)*np.ldexp(1.0, rng.integers(-20, 20, m))
    z_eq = w+1j*w
    for name, zz, bb in (('random', z, b), ('cancel', z, b_cancel), ('equal_parts', z_eq, b),
                         ('zero_b', z, zero_b)):
        ex_r, sc = exact_residual(Z, zz, bb)
        got = res(zz, bb)
        assert got.shape == (m,) and got.dtype == complex
        worst[name] = dd_excess(got, ex_r, sc)
        assert worst[name] <= DD_REL, (name, worst[name])
        assert got[1] == bb[1]                         # the empty row: b_i exactly
    # residual_dd builds the same object for one call: bit for bit
    assert np.array_equal(dh.residual_dd(Z, z, b), res(z, b))
    # the cancelling case is a real test: plain double misses it by ~u of the scale
    ex_r, sc = exact_residual(Z, z, b_cancel)
    plain = b_cancel-Z@z
    worst['plain_cancel'] = dd_excess(plain, ex_r, sc)
    assert worst['plain_cancel'] >= 1e-20, worst
    record_property('dd_residual', worst)


@pytest.mark.parametrize('seed', [0, 1])
def test_dd_residual_pairwise_cancellation_exact(seed, record_property):
    """Rows whose large terms cancel in pairs (v z_a - v (1 + 2^-40) z_b
    with z_a = z_b, magnitudes 2^20..2^40 against an O(1) remainder): within
    the final rounding plus 1e-30 of the row scale; a plain double residual
    is off by far more than its own rounding."""
    rng = np.random.default_rng(2000+seed)
    m = 32
    Z = cancelling_rows(rng, m)
    z = np.full(m, complex(*rng.uniform(0.5, 1.0, 2)))
    z[rng.choice(m, size=m//4, replace=False)] *= 1.0+2.0**-30
    b = _rand_complex(rng, m, -2, 2)
    ex_r, sc = exact_residual(Z, z, b)
    got = dh.DDResidual(Z)(z, b)
    e_dd = dd_excess(got, ex_r, sc)
    exact_c = round_exact(ex_r)
    # the rounded exact residual against the plain one: relative to its own size
    plain = b-Z@z
    rel_plain = float(np.abs(plain-exact_c).max()/np.abs(exact_c).max())
    rel_dd = float(np.abs(got-exact_c).max()/np.abs(exact_c).max())
    record_property('pairs', dict(dd_excess=e_dd, rel_dd=rel_dd, rel_plain=rel_plain))
    assert e_dd <= DD_REL
    assert rel_dd <= 2*U
    assert rel_plain >= 1e-12


def test_dd_residual_layout_and_reuse():
    """The cached layout serves every z and b: a real-valued sparse matrix
    (converted to complex), several calls on one object, a 1 x 1 and a
    diagonal matrix; each equals the exact residual rounded once (the
    rounding of the exact value is the only error allowed)."""
    rng = np.random.default_rng(7)
    Zreal = sp.random(25, 25, density=0.3, random_state=11, format='csr')*1e3
    Zreal = Zreal+sp.eye(25)
    res = dh.DDResidual(Zreal)
    for _ in range(3):
        z, b = _rand_complex(rng, 25), _rand_complex(rng, 25)
        ex_r, sc = exact_residual(Zreal, z, b)
        assert dd_excess(res(z, b), ex_r, sc) <= DD_REL
    one = sp.csr_matrix(np.array([[3.0+1e-17j]]))
    z1, b1 = np.array([1.0/3.0+1j]), np.array([1.0+0.5j])
    ex_r, _ = exact_residual(one, z1, b1)
    assert dh.DDResidual(one)(z1, b1)[0] == round_exact(ex_r)[0]
    dg = sp.diags(_rand_complex(rng, 9), 0, format='csr')
    z, b = _rand_complex(rng, 9), _rand_complex(rng, 9)
    ex_r, _ = exact_residual(dg, z, b)
    got = dh.DDResidual(dg)(z, b)
    # one product and one sum per part, exact before the final rounding
    assert np.array_equal(got, round_exact(ex_r))


# =====================================================================================
# refined_solve: the step count, the accumulation, the residual it corrects
# =====================================================================================

class _SpyLU:
    def __init__(self, lu):
        self.lu, self.calls = lu, []

    def solve(self, r):
        out = self.lu.solve(r)
        self.calls.append((np.array(r, copy=True), out.copy()))
        return out


def _ill_system(n=30, delta=1e-8):
    """A complex tridiagonal system with kappa_1 = 4.4e10: the 1-D
    Laplacian shifted to within delta of its smallest eigenvalue, with an
    imaginary diagonal part of half that distance (so the second
    correction still moves every entry)."""
    lam1 = 2.0-2.0*np.cos(np.pi/(n+1))
    main = (2.0-lam1*(1.0-delta))*np.ones(n)+0.5j*delta*lam1
    off = -np.ones(n-1)
    return sp.csc_matrix(sp.diags([main, off, off], [0, 1, -1], format='csc'), dtype=complex)


def test_refine_steps_pinned():
    """The owner's ruling (2026-11-17): two refinement steps."""
    assert dh.REFINE_STEPS == 2


def test_refined_solve_steps_accumulate_and_correct_the_dd_residual(record_property):
    """refined_solve(lu, Z, r): exactly 1 + REFINE_STEPS solves on the
    factors given; the first of r itself; each later one of the residual
    r - Z z_k of the accumulated iterate (z_0 = first solve, z_{k+1} = z_k
    + correction), equal to the exact rational residual within one rounding
    plus 1e-30 of the row scale; the result is z_0 + d_1 + d_2 in that
    order, bit for bit (on a system with kappa_1 = 4.4e10, where the second
    correction moves every entry); with residual=None it builds its own
    DDResidual (the same bits)."""
    rng = np.random.default_rng(5)
    Z = _ill_system()
    r = _rand_complex(rng, Z.shape[0], -3, 3)
    spy = _SpyLU(splu(Z))
    z = dh.refined_solve(spy, Z, r, dh.DDResidual(Z))
    assert len(spy.calls) == 1+dh.REFINE_STEPS
    assert np.array_equal(spy.calls[0][0], r)
    acc = spy.calls[0][1].copy()
    worst = 0.0
    for rin, dout in spy.calls[1:]:
        ex_r, sc = exact_residual(Z, acc, r)
        worst = max(worst, dd_excess(rin, ex_r, sc))
        acc = acc+dout
    assert worst <= DD_REL, worst
    assert np.array_equal(z, acc)
    # the last correction moves every entry here (kappa_1 4.4e10)
    assert np.all(z != spy.calls[0][1]+spy.calls[1][1])
    spy2 = _SpyLU(splu(Z))
    assert np.array_equal(dh.refined_solve(spy2, Z, r), z)
    assert len(spy2.calls) == 1+dh.REFINE_STEPS
    # the residual of the refined iterate is tiny: a plain double one would
    # carry an error of order u (|Z||z|) there and fail the bound above
    ex_r, sc = exact_residual(Z, acc, r)
    record_property('refined_solve', dict(dd_excess=worst,
                                          plain_excess=dd_excess(r-Z@acc, ex_r, sc)))


# =====================================================================================
# the decay-heat solves: forward error against 50 digits (small AP-M)
# =====================================================================================

def _thermal(system, nodes, r_T=0.5):
    Mf = fx.WC*float(system.mesh.length)/float(system.u)
    return fb.ThermalModel(power_W=ex.P0_W, salt_heat_capacity_J_per_K=Mf,
                           graphite_heat_capacity_J_per_K=ex.MG, conductance_W_per_K=ex.HA,
                           salt_power_fraction=ex.GAMMA, loop_return_fraction_T=r_T,
                           nodes=nodes)


def _model(system, nodes, decay, *, zero=False, r_T=0.5):
    ch = (fb.ProductionChannels(0.0, 0.0) if zero else
          fb.ProductionChannels(ex.ALPHA_S, ex.ALPHA_G))
    return fb.FeedbackModel(_thermal(system, nodes, r_T), ch, decay_heat=decay)


def _u235():
    return dh.from_yaml(U235, carrier='salt')


def _one_plain_step(Z, r):
    """The pre-fix solve: one splu, one plain-double refinement step."""
    lu = splu(sp.csc_matrix(Z))
    z = lu.solve(r)
    return z+lu.solve(r-Z@z)


def _block_errors(z, ref, N, nT2):
    """max |z - ref| over each block (dx, theta, e) over that block's
    largest |ref|."""
    out = {}
    for name, sl in (('dx', slice(0, N)), ('theta', slice(N, N+nT2)), ('e', slice(N+nT2, None))):
        r = ref[sl]
        if r.size and np.any(r):
            out[name] = float(np.abs(z[sl]-r).max()/np.abs(r).max())
    return out


FE_MODES = (ns.absorption_mode('abs_rel'), ns.fission_mode('fis_adv', ns.advected()))
FE_CASES = [('feedback', 'cells', (1e-8, 1e-7)), ('at_power', 1, (1e-7,))]


@pytest.mark.parametrize('kind, nodes, omegas', FE_CASES, ids=['feedback-cells', 'at_power-1'])
def test_augmented_decay_heat_forward_error(kind, nodes, omegas, record_property):
    """Route 'augmented' with the 37-family 235U chain on the salt (AP-M,
    16 cells, r_T = 0.5) at 1e-8 and 1e-7 rad/s (kappa_1 of Z 3e8 to 7e9):
    every block of the returned states (dx, theta, the emitter unknowns)
    within 1e-14 of its largest 50-digit entry (measured 0); the pre-fix
    solve (one plain step, written here) on the same matrix is at least
    1e-12 off (measured 5.8e-11 to 9.6e-10), so the bound sees the
    double-double residual."""
    s = ex.ap_m(16)
    m = _model(s, nodes, _u235())
    if kind == 'feedback':
        k = fb.kernel(s, m, FE_MODES, [ns.Detector('u')], omegas, return_states=True)
        blocks = [fb.augmented_block(s, m, w, FE_MODES) for w in omegas]
    else:
        st = at_power.solve(s, m)
        k = at_power.kernel(st, FE_MODES, [ns.Detector('u')], omegas, return_states=True)
        blocks = [at_power.augmented_block(st, w, FE_MODES) for w in omegas]
    assert k['record']['used'] == 'augmented'
    worst, worst_old = 0.0, np.inf
    for i, ab in enumerate(blocks):
        Z, N = ab['matrix'], ab['n_state']
        nT2 = 2*ab['n_nodes']
        ref, _, be = fx.mp_solve(Z, ab['rhs'])
        assert be <= 1e-40
        for jm in range(len(FE_MODES)):
            errs = _block_errors(k['states'][i, jm], ref[jm], N, nT2)
            assert set(errs) == {'dx', 'theta', 'e'}
            worst = max(worst, max(errs.values()))
            old = _one_plain_step(Z, ab['rhs'][jm])
            worst_old = min(worst_old, float(np.abs(old-ref[jm]).max()/np.abs(ref[jm]).max()))
    record_property('forward_error', dict(refined=worst, one_plain_step_min=worst_old))
    assert worst <= FE_MAX, worst
    assert worst_old >= 1e-12, worst_old


@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_zero_short_circuit_decay_heat_forward_error(nodes, record_property):
    """The zero short-circuit with the 235U chain (every channel 0.0, AP-M
    16 cells, r_T = 0.5) at 1e-7 rad/s: the thermal and emitter unknowns
    the kernel returns within 1e-14 of the largest 50-digit solution of the
    thermal-and-family rows (augmented_block's rows N.. on columns N..,
    right side r_T - Z_TN x with the kernel's own neutron state x; measured
    1.7e-16); the plain solve refined once on the same rows is at least
    1e-12 off (measured 2.0e-10 to 3.3e-10); the backward error <= 1e-14."""
    s = ex.ap_m(16)
    m = _model(s, nodes, _u235(), zero=True)
    w = 1e-7
    k = fb.kernel(s, m, FE_MODES, [ns.Detector('u')], [w], return_states=True)
    assert k['record']['zero_short_circuit'] is True
    ab = fb.augmented_block(s, m, w, FE_MODES)
    Z, N = sp.csr_matrix(ab['matrix']), ab['n_state']
    T = sp.csc_matrix(Z[N:, N:])
    R = np.array([ab['rhs'][jm, N:]-Z[N:, :N]@k['states'][0, jm, :N]
                  for jm in range(len(FE_MODES))])
    ref, _, be = fx.mp_solve(T, R)
    assert be <= 1e-40
    worst, worst_old, worst_be = 0.0, np.inf, 0.0
    for jm in range(len(FE_MODES)):
        y = k['states'][0, jm, N:]
        worst = max(worst, float(np.abs(y-ref[jm]).max()/np.abs(ref[jm]).max()))
        worst_be = max(worst_be, fx.backward_error(T, y, R[jm]))
        old = _one_plain_step(T, R[jm])
        worst_old = min(worst_old, float(np.abs(old-ref[jm]).max()/np.abs(ref[jm]).max()))
    record_property('zero_forward_error', dict(refined=worst, one_plain_step_min=worst_old,
                                               backward_error=worst_be))
    assert worst <= FE_MAX, worst
    assert worst_old >= 1e-12, worst_old
    assert worst_be <= 1e-14 and float(k['thermal_backward_error'].max()) <= 1e-14


# =====================================================================================
# backward error where the pre-fix solve fails (graded AP-M, 256 cells)
# =====================================================================================

GRADED = (256, 1.035)
BE_OMEGA = (0.1, 0.3)


@pytest.mark.parametrize('kind', ['feedback', 'at_power'])
def test_graded_decay_heat_backward_error(kind, record_property):
    """V4 (componentwise backward error <= 1e-10, all rows) on a case where
    the pre-fix solve fails: AP-M on 256 cells graded 1.035^i (first cell
    9.0e-4 cm at the inlet), nodes per cell, r_T = 0.5, the 37-family 235U
    chain on the salt, 0.1 and 0.3 rad/s. The kernel's backward_error and
    thermal_backward_error, and the backward error recomputed here from
    augmented_block, are <= 1e-10 (measured <= 1.2e-12); the test's own one
    plain refinement step on the same matrix leaves >= 1e-8 (measured 5e-7
    to 3e-6, in the emitter rows of the fastest family at the inlet); two
    plain steps are reported (measured 7e-9 to 9e-9)."""
    s = ex.ap_m(GRADED[0], grading=GRADED[1])
    assert float(s.mesh.cell_widths[0]) < 1e-3
    m = _model(s, 'cells', _u235())
    modes = (ns.absorption_mode('abs_rel'),)
    if kind == 'feedback':
        k = fb.kernel(s, m, modes, [ns.Detector('u')], BE_OMEGA, return_states=True)
        blocks = [fb.augmented_block(s, m, w, modes) for w in BE_OMEGA]
    else:
        st = at_power.solve(s, m)
        k = at_power.kernel(st, modes, [ns.Detector('u')], BE_OMEGA, return_states=True)
        blocks = [at_power.augmented_block(st, w, modes) for w in BE_OMEGA]
    out = dict(kernel=float(k['backward_error'].max()),
               kernel_thermal=float(k['thermal_backward_error'].max()))
    own, one, two = [], [], []
    for i, ab in enumerate(blocks):
        Z, r = ab['matrix'], ab['rhs'][0]
        own.append(fx.backward_error(Z, k['states'][i, 0], r))
        lu = splu(sp.csc_matrix(Z))
        z0 = lu.solve(r)
        z1 = z0+lu.solve(r-Z@z0)
        z2 = z1+lu.solve(r-Z@z1)
        one.append(fx.backward_error(Z, z1, r))
        two.append(fx.backward_error(Z, z2, r))
    out.update(recomputed=max(own), one_plain_step=one, two_plain_steps=two)
    record_property('graded_backward_error', out)
    assert out['kernel'] <= BE_MAX and out['kernel_thermal'] <= BE_MAX, out
    assert out['recomputed'] <= BE_MAX, out
    assert min(one) >= 1e-8, out


# =====================================================================================
# the paths without decay heat: the single plain step, bit for bit
# =====================================================================================

NO_DH_OMEGA = (1e-2, 1.0)


def _zero_set():
    return dh.DecayHeat((dh.HeatFamily('z1', 1.0, 0.0, 'salt'),
                         dh.HeatFamily('z2', 0.0053, 0.0, 'fixed')))


@pytest.mark.parametrize('decay', [None, 'zero'], ids=['none', 'all-zero'])
@pytest.mark.parametrize('kind', ['feedback', 'at_power'])
def test_no_decay_heat_augmented_is_one_plain_step(kind, decay, record_property):
    """Without decay heat (decay_heat=None, and a DecayHeat whose every
    power_fraction is 0.0), route 'augmented' returns z0 + Z^-1 (r - Z z0)
    on one splu of augmented_block's matrix, bit for bit (AP-M 32 cells,
    nodes per cell, r_T = 0.5); its record keeps the pre-fix solve text."""
    s = ex.ap_m(32)
    m = _model(s, 'cells', None if decay is None else _zero_set())
    modes = (ns.absorption_mode('abs_rel'), ns.fission_mode('fis_adv', ns.advected()),
             fb.inlet_temperature_mode('T_in'))
    if kind == 'feedback':
        k = fb.kernel(s, m, modes, [ns.Detector('u')], NO_DH_OMEGA, return_states=True)
        blocks = [fb.augmented_block(s, m, w, modes) for w in NO_DH_OMEGA]
    else:
        st = at_power.solve(s, m)
        k = at_power.kernel(st, modes, [ns.Detector('u')], NO_DH_OMEGA, return_states=True)
        blocks = [at_power.augmented_block(st, w, modes) for w in NO_DH_OMEGA]
    assert k['record']['solve'] == OLD_SOLVE
    assert 'deposited_power' not in k
    for i, ab in enumerate(blocks):
        for jm in range(len(modes)):
            assert np.array_equal(k['states'][i, jm], _one_plain_step(ab['matrix'],
                                                                      ab['rhs'][jm])), (i, jm)


def test_no_decay_heat_zero_short_circuit_is_plain_solve():
    """The zero short-circuit without decay heat: the temperatures are one
    plain splu solve of the thermal rows T (augmented_block's T) with the
    right side b_T - coupling x, bit for bit; its record keeps the pre-fix
    texts."""
    s = ex.ap_m(32)
    modes = (ns.absorption_mode('abs_rel'), fb.inlet_temperature_mode('T_in'))
    for decay in (None, _zero_set()):
        m = _model(s, 'cells', decay, zero=True)
        k = fb.kernel(s, m, modes, [ns.Detector('u')], NO_DH_OMEGA, return_states=True)
        rec = k['record']
        assert rec['zero_short_circuit'] is True
        assert rec['used'] == OLD_USED_ZERO and rec['thermal_backward_error'] == OLD_TBE_ZERO
        for i, w in enumerate(NO_DH_OMEGA):
            ab = fb.augmented_block(s, m, w, modes)
            N = ab['n_state']
            lu = splu(ab['T'])
            for jm in range(len(modes)):
                x = k['states'][i, jm, :N]
                y = lu.solve(ab['rhs'][jm, N:]-ab['coupling']@x)
                assert np.array_equal(k['states'][i, jm, N:], y), (i, jm)


# =====================================================================================
# record texts per path (REV-81a7d54-04)
# =====================================================================================

def test_record_texts_per_path():
    """record['solve'] (route 'augmented'), record['used'] and
    record['thermal_backward_error']: the pre-fix texts without decay heat;
    with decay heat they name the REFINE_STEPS steps and the double-double
    residual, the zero short-circuit names the decay-heat family rows; the
    route 'loop' text is the same on both paths."""
    s = ex.ap_m(16)
    modes = (ns.absorption_mode('a'),)
    det = [ns.Detector('u')]
    dec = dh.DecayHeat((dh.HeatFamily('s1', 1.0, 0.03, 'salt'),
                        dh.HeatFamily('f1', 0.0053, 0.066, 'fixed')))
    recs = {}
    for name, decay in (('none', None), ('dh', dec)):
        for zero in (False, True):
            m = _model(s, 1, decay, zero=zero)
            for route in ('augmented', 'loop'):
                recs[name, zero, route] = fb.kernel(s, m, modes, det, [1.0], route=route)['record']
            if not zero:
                st = at_power.solve(s, m)
                recs[name, 'ap'] = at_power.kernel(st, modes, det, [1.0])['record']
                recs[name, 'ap-loop'] = at_power.kernel(st, modes, det, [1.0],
                                                        route='loop')['record']
    n = recs['none', False, 'augmented']
    assert n['solve'] == OLD_SOLVE and n['used'] == 'augmented'
    assert n['thermal_backward_error'] == OLD_TBE_AUG
    assert recs['none', 'ap']['solve'] == OLD_SOLVE
    z = recs['none', True, 'augmented']
    assert z['used'] == OLD_USED_ZERO and z['thermal_backward_error'] == OLD_TBE_ZERO
    assert z['solve'] is None
    d = recs['dh', False, 'augmented']
    for text in (d['solve'], recs['dh', 'ap']['solve']):
        assert text != OLD_SOLVE
        assert f'refined {dh.REFINE_STEPS} times' in text and 'double-double' in text
        assert dh.RESIDUAL in text
    assert d['thermal_backward_error'] == ('the thermal and decay-heat family rows of the '
                                           'augmented block')
    NEW_TBE_AP = 'the thermal and decay-heat family rows of the augmented block'
    assert recs['dh', 'ap']['thermal_backward_error'] == NEW_TBE_AP
    assert recs['dh', 'ap-loop']['thermal_backward_error'] != OLD_TBE_AUG
    assert recs['none', 'ap']['thermal_backward_error'] == OLD_TBE_AUG
    dz = recs['dh', True, 'augmented']
    assert dz['used'] != OLD_USED_ZERO and dz['thermal_backward_error'] != OLD_TBE_ZERO
    assert 'decay-heat family rows' in dz['used'] and 'double-double' in dz['used']
    assert 'decay-heat family' in dz['thermal_backward_error']
    assert recs['dh', False, 'loop']['solve'] == recs['none', False, 'loop']['solve']
    assert recs['dh', 'ap-loop']['solve'] == recs['none', 'ap-loop']['solve']


# =====================================================================================
# steady_core_rise_K: c P0/Wc with decay heat (REV-81a7d54-03)
# =====================================================================================

def _rise(record) -> float:
    return record['derived']['steady_core_rise_K']


def test_steady_core_rise_feedback_kernel(record_property):
    """feedback.kernel on AP-M (64 cells, return fraction 1): without decay
    heat, and with an all-zero DecayHeat, steady_core_rise_K is P0/Wc bit
    for bit; with one salt family (lambda = 1e-8 /s, f = 0.05) it is c
    P0/Wc, c = 0.95 + 0.05 x 8.46/25.19 (the slow limit of DH-3, within
    5e-8), within 1e-7 relative, and within 1e-15 of record['decay_heat']
    ['steady']['core'] P0/Wc; augmented_block's record agrees."""
    s = ex.ap_m(64)
    modes, det = (ns.absorption_mode('a'),), [ns.Detector('u')]
    base = fb.kernel(s, _model(s, 1, None), modes, det, [1.0])['record']
    Wc = base['derived']['Wc_W_per_K']
    assert Wc == fx.WC
    assert _rise(base) == ex.P0_W/Wc
    zero = fb.kernel(s, _model(s, 1, _zero_set()), modes, det, [1.0])['record']
    assert _rise(zero) == ex.P0_W/Wc
    slow = _model(s, 1, dh.DecayHeat((dh.HeatFamily('slow', 1e-8, 0.05, 'salt'),)))
    rec = fb.kernel(s, slow, modes, det, [1.0])['record']
    c_ref = 0.95+0.05*8.46/25.19
    got = _rise(rec)
    record_property('rise', dict(got=got, ref=c_ref*ex.P0_W/Wc))
    assert abs(got/(c_ref*ex.P0_W/Wc)-1.0) <= 1e-7
    assert abs(got/(rec['decay_heat']['steady']['core']*ex.P0_W/Wc)-1.0) <= 1e-15
    ab = fb.augmented_block(s, slow, 1.0)
    assert abs(_rise(ab['record'])/got-1.0) <= 1e-15
    zrec = fb.kernel(s, _model(s, 1, slow.decay_heat, zero=True), modes, det, [1.0])['record']
    assert abs(_rise(zrec)/got-1.0) <= 1e-15


@pytest.mark.parametrize('nodes', [1, 'cells'])
def test_steady_core_rise_at_power(nodes, record_property):
    """at_power.kernel and augmented_block about the AP-M state (64 cells,
    r_T = 0.5) with tS3 + tF: steady_core_rise_K equals the state's own
    T_out - T_in within 1e-12 relative (the state's deposition, not the
    reference system's: they differ by 1.5e-6); without decay heat it is
    P0/Wc at the state's power, bit for bit."""
    s = ex.ap_m(64)
    fams = (dh.HeatFamily('s1', 1.0, 0.03, 'salt'), dh.HeatFamily('s2', 0.1, 0.02, 'salt'),
            dh.HeatFamily('s3', 0.01, 0.015, 'salt'), dh.HeatFamily('tF', 0.0053, 0.066, 'fixed'))
    modes, det = (ns.absorption_mode('a'),), [ns.Detector('u')]
    st = at_power.solve(s, _model(s, nodes, dh.DecayHeat(fams)))
    rise = float(st.outlet_K)-float(st.inlet_K)
    k = at_power.kernel(st, modes, det, [1.0])['record']
    kl = at_power.kernel(st, modes, det, [1.0], route='loop')['record']
    ab = at_power.augmented_block(st, 1.0)['record']
    out = {name: _rise(r)/rise-1.0 for name, r in (('aug', k), ('loop', kl), ('block', ab))}
    record_property('rise_at_power', out)
    assert all(abs(v) <= 1e-12 for v in out.values()), out
    assert abs(rise/(ex.P0_W/fx.WC)-1.0) >= 1e-3          # c != 1: the check sees c
    st0 = at_power.solve(s, _model(s, nodes, None))
    r0 = at_power.kernel(st0, modes, det, [1.0])['record']
    assert _rise(r0) == st0.power_W/r0['derived']['Wc_W_per_K']
