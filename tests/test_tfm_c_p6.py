"""TFM-C P6a (TASK-20261002-02): the one-speed reflecting-slab series
references (msrnoise.analytical), the multigroup OpenMC tooling
(tools/tfm_c.py) up to the binary, and the MG export registry entries
(msrnoise.tfm). Nothing here runs OpenMC.

Series CI checks (card P6), each against an independent reference:

* B = 0 term = infinite medium (<= 1e-12): the mode response at B = 0 and
  its s-derivatives against 1/(Sigma_a + s/v); a one-bin slab against
  k/(1 + sT) and the moments k [1, T, 2 T^2]; a uniform perturbation against
  the point-kinetics closed form built from ``g_uniform_1g`` (the V7
  reference); the column sums of a multi-bin slab (no leakage: production
  per birth is the infinite-medium k/(1 + sT) in every bin).
* Reciprocity (<= 1e-12): h_b P[d, b] = h_d P[b, d] on non-uniform bins
  (transfer at complex s and the three moments, both models) and the
  symmetry of the continuous source-mode response.
* Diffusion limit (<= 1e-6): Sigma_t/eps, (Sigma_a, nu Sigma_f, 1/v) x eps
  at eps = 1e-3 (bin transfer, moments); the difference falls like eps^2.
* TFM mesh-term order in [1.7, 2.3]: a mesh TFM built from the exact
  element transfers (flat in-bin births, the only approximation) against the
  continuous series response, births on 10 fixed detector bins, meshes 10 to
  80 bins.
* FV-vs-diffusion order in [1.8, 2.2]: the msrnoise stagnant FV noise
  solver (noise_block + fission_forcing, reflecting) against the diffusion
  series, flux on 10 detector bins, 20 to 160 cells.
* Truncation tail below its bound: |P(N) - P(2^17)| <= bound(N); the
  transport tail falls like 1/N^2 (card) and the bound is not vacuous.

Also the plane-wave kernel arctan(B/Sigma)/B against quadrature of
(1/2) int dmu / (Sigma + i B mu), the cancellation-free branch against the
direct formula, s-derivatives against finite differences, and refusals.

tools/tfm_c.py (imported by path, as tests/test_tfm_b_p3.py does): the
campaign config loader and its refusals (no openmc needed), the shipped V7/V8
configs against the card's budgets, mg-generate (openmc python API,
importorskip) producing the MG library from a material YAML (Sigma_t =
1/(3D), isotropic P0, prompt/delayed split by beta, decay rate, inverse
velocity; material sha256 recorded) deterministically, the append-only and
refusal behaviour of every subcommand short of the OpenMC binary (mg-run is
driven by a stand-in shell script that only prints a version and writes a
dummy statepoint), and the exporter string copies. mg-generate refuses a
material with Sigma_t <= sigma_a, and a missing openmc, before the campaign
root exists; a deck build that raises (injected) leaves no deck.partial, an
interrupt included, and the rerun succeeds.

msrnoise.tfm: synthetic MG eigenvalue exports (C = 1, 2 and 3 delayed
families; config mesh keys X3 (3x1x1) and Q4 (2x2x1, one bin without
births)) and MG fixed-source kernels, written into tmp_path as literal
copies of what tools/tfm_c.py writes; canonical arrays on the reader's
coordinates; refusals (C outside 1..8, mesh keys A/R1/R2 and malformed keys,
born-type meshes, prefixes, fixed strings, family order for C > 1, the
kernel's mesh_key); the multigroup kernel-sum limit max(1e-12, 4 n 2^-53),
n = particles per batch x Sigma_t/Sigma_a, just inside/outside, its 1e-12
floor, and TFM-B kernels still at 1e-12; fixed-source binding on the
kernel's own mesh (API, CLI, operator).

NaN k_combined_std (readers.NAN_ALLOWED): OpenMC's NaN combined k std is
accepted, as a 'values' warning with the registry reason, only for the MG
eigenvalue export's k_combined_std, only when the manifest records null at
statepoint_metadata.k_combined[1] and never with inf; a finite, list, missing
or non-numeric record, +-inf, a NaN in any other key, the MG fixed-source
kernel and the TFM-B P2/P3 producers are refused. The mechanism on an array
key (registry entry added in the test). npz_equals_h5 with NaN equal to NaN
and NaN against a number a difference of inf; tools/tfm_provenance
max_abs_diff NaN-aware wherever the NaN sits and bit-identical to the
23601dd version on finite data. One strict xfail records a finding: a
string record 'nan' is accepted as null (np.asarray(dtype=float) coercion).

Production (00runs/tfm_c_mg/2026-10-03/p6a-r1, read only; skipped when
absent): every export opens; exactly the 7 NaN-std replicas (V7 seeds 3, 5,
6, 7; V8 seeds 3, 6, 10) carry the NaN warning and nothing else.

Pilot (00runs/tfm_c_mg/2026-10-03/pilot2, real OpenMC MG output; skipped
when absent; nothing committed): exports read with zero refusals, the
kernels bind on their own meshes, the V8 X20 global sum A = M0 needs the MG
limit, re-exports are bitwise equal, the deck regenerates bitwise from the
committed configs, and a fixed-source deck generates from the bank.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import stat
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from msrnoise import analytical as A
from msrnoise import tfm
from msrnoise.analytical import g_uniform_1g
from msrnoise.mesh import Mesh1D
from msrnoise.operators import noise_block
from msrnoise.perturbations import fission_forcing
from msrnoise.tfm import readers
from msrnoise.tfm import validate as tfm_validate

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(f'{name}_for_tfm_c_p6',
                                                  ROOT / 'tools' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load_tool('tfm_c')

# ---------------------------------------------------------------- material
# msr_1g_baseline (configs/materials): D = 1 cm -> Sigma_t = 1/3 /cm
D0, V0, SA0, NSF0 = 1.0, 2.2e5, 1.0e-2, 1.0e-2
ST0 = 1.0 / (3.0 * D0)
PREC0 = [{'beta': 0.0064, 'lambda': 0.0784}]
MAT0 = dict(sigma_t=ST0, sigma_a=SA0, nu_sigma_f=NSF0, v=V0)
GRN0 = dict(sigma_t=ST0, sigma_a=SA0, v=V0)
K0 = NSF0 / SA0
T0 = 1.0 / (V0 * SA0)
L0 = 100.0
EDGES_NU = np.array([0.0, 3.0, 7.5, 9.0, 20.0, 41.0, 42.5, 70.0, 100.0])   # non-uniform
MODELS = ('transport', 'diffusion')


def rel(a, b) -> float:
    """max|a - b| / max|b| (abs-max denominator)."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def emission(s, prec=PREC0):
    """N(s) = 1 - sum_f beta_f s / (lambda_f + s), written out here."""
    return 1.0 - sum(p['beta'] * s / (p['lambda'] + s) for p in prec)


# ======================================================== series: B = 0 term

S_VALUES = np.concatenate([[0.0], 1j * np.logspace(-3, 6, 19), np.logspace(-2, 5, 8),
                           np.logspace(-2, 5, 8) * np.exp(0.7j)])


@pytest.mark.parametrize('model', MODELS)
def test_series_b0_mode_equals_infinite_medium(model):
    """G(B = 0, s) = 1/(Sigma_a + s/v) and its s-derivatives -1/(v (.)^2),
    2/(v^2 (.)^3), for both models (card: <= 1e-12)."""
    g0 = A.slab_mode_green(np.zeros(S_VALUES.size), S_VALUES, model=model, **GRN0)
    inf = 1.0 / (SA0 + S_VALUES / V0)
    assert rel(g0, inf) <= 1e-12
    d1 = A.slab_mode_green(np.zeros(S_VALUES.size), S_VALUES, model=model, derivative=1, **GRN0)
    d2 = A.slab_mode_green(np.zeros(S_VALUES.size), S_VALUES, model=model, derivative=2, **GRN0)
    assert np.max(np.abs(d1 / (-inf ** 2 / V0) - 1)) <= 1e-12
    assert np.max(np.abs(d2 / (2 * inf ** 3 / V0 ** 2) - 1)) <= 1e-12


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('L', [20.0, 100.0])
def test_series_one_bin_slab_is_the_infinite_medium(model, L):
    """A one-bin reflecting slab is the infinite medium: P(s) = k/(1 + sT),
    moments k [1, T, 2 T^2] (the V7 B1 references: T_hat = 1/(v Sigma_a),
    R_hat = M0 M2 / (2 M1^2) = 1)."""
    P = np.array([A.slab_element_transfer(s, [0.0, L], model=model, n_terms=64, **MAT0)[0, 0]
                  for s in S_VALUES])
    assert rel(P, K0 / (1.0 + S_VALUES * T0)) <= 1e-12
    M = A.slab_element_moments([0.0, L], model=model, n_terms=64, **MAT0)[:, 0, 0]
    assert M.dtype == float
    assert rel(M, K0 * np.array([1.0, T0, 2.0 * T0 ** 2])) <= 1e-12
    assert abs(M[1] / M[0] / T0 - 1) <= 1e-12
    assert abs(M[0] * M[2] / (2 * M[1] ** 2) - 1) <= 1e-12


@pytest.mark.parametrize('model', MODELS)
def test_series_column_sums_are_the_infinite_medium(model):
    """No leakage from a reflecting slab: the production per neutron born in
    any bin, summed over destinations, is the infinite-medium k/(1 + sT)
    (only the n = 0 mode survives the sum); the moment column sums are
    k [1, T, 2 T^2]."""
    for s in (0.0, 10j, 1e3j, 1e5j, 3e4, 50.0 * np.exp(0.7j)):
        P = A.slab_element_transfer(s, EDGES_NU, model=model, n_terms=2 ** 12, **MAT0)
        assert rel(P.sum(axis=0), np.full(EDGES_NU.size - 1, K0 / (1.0 + s * T0))) <= 1e-12
    M = A.slab_element_moments(EDGES_NU, model=model, n_terms=2 ** 12, **MAT0)
    for n, ref in enumerate((K0, K0 * T0, 2.0 * K0 * T0 ** 2)):
        assert rel(M[n].sum(axis=0), np.full(EDGES_NU.size - 1, ref)) <= 1e-12


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('mode', ['production_scaling', 'source'])
def test_series_uniform_response_is_point_kinetics(model, mode):
    """A uniform perturbation of a critical reflecting slab excites only the
    flat mode, i.e. the infinite medium. Per unit steady birth rate, births
    in bin d = (h_d/L) (1 + sT) x flux/phi0, with the critical uniform
    closed form flux/phi0 = -nu Sigma_f g_uniform_1g(omega, 1, ...) times
    N(s) w for the nu mode and w for an external source; production =
    births/(1 + sT) (+ the direct term w h_d/L for the nu mode). Omega in
    [0.1, 1e4] rad/s (below, the series form 1 - N/(1 + sT) cancels to
    sT + beta s/lambda and loses digits: ~2e-12 at 1e-3 rad/s)."""
    om = np.logspace(-1, 4, 11)
    s = 1j * om
    h = np.diff(EDGES_NU)
    w = 0.7 - 0.2j
    r = A.slab_series_response(om, EDGES_NU, np.full(h.size, w), precursors=PREC0, model=model,
                               mode=mode, n_terms=2 ** 12, **MAT0)
    flux = -NSF0 * w * g_uniform_1g(om, 1.0, V0, NSF0, PREC0)
    if mode == 'production_scaling':
        flux = flux * emission(s)
    births = (1.0 + s * T0)[:, None] * flux[:, None] * (h / L0)[None, :]
    prod = flux[:, None] * (h / L0)[None, :]
    if mode == 'production_scaling':
        prod = prod + w * (h / L0)[None, :]
    assert rel(r['births'], births) <= 1e-12
    assert rel(r['production'], prod) <= 1e-12
    assert r['k'] == K0 and r['mode'] == mode and r['model'] == model
    assert r['n_terms'] == 2 ** 12 and np.array_equal(r['omega'], om)


# ====================================================== series: reciprocity

@pytest.mark.parametrize('model', MODELS)
def test_series_element_reciprocity(model):
    """h_b P[d, b] = h_d P[b, d] (one-speed reciprocity, per neutron born
    uniformly in b) on non-uniform bins, at real, imaginary and complex s,
    and for the three element moments (card: <= 1e-12)."""
    h = np.diff(EDGES_NU)
    for s in (0.0, 10j, 1e3j, 1e5j, 2e3 * np.exp(0.4j)):
        P = A.slab_element_transfer(s, EDGES_NU, model=model, n_terms=2 ** 14, **MAT0)
        X = P * h[None, :]
        assert rel(X, X.T) <= 1e-12
        assert rel(P, P.T) > 1e-3          # P itself is not symmetric on unequal bins
    M = A.slab_element_moments(EDGES_NU, model=model, n_terms=2 ** 14, **MAT0)
    for n in range(3):
        X = M[n] * h[None, :]
        assert rel(X, X.T) <= 1e-12


@pytest.mark.parametrize('model', MODELS)
def test_series_response_reciprocity(model):
    """Continuous source-mode response: births in bin d per unit source
    density in bin b equal births in b per unit density in d (the kernel of
    the reflecting slab is symmetric); likewise production."""
    om = [1.0, 300.0, 1e4]
    n = EDGES_NU.size - 1
    resp = [A.slab_series_response(om, EDGES_NU, np.eye(n)[b], precursors=PREC0, model=model,
                                   mode='source', n_terms=2 ** 13, **MAT0) for b in range(n)]
    for det in ('births', 'production'):
        R = np.stack([r[det] for r in resp], axis=-1)        # (omega, d, b)
        for i in range(len(om)):
            assert rel(R[i], R[i].T) <= 1e-12


# ==================================================== series: diffusion limit

def _scaled(eps):
    return dict(sigma_t=ST0 / eps, sigma_a=SA0 * eps, nu_sigma_f=NSF0 * eps, v=V0 / eps)


def _transport_minus_diffusion(eps):
    mat = _scaled(eps)
    worst = 0.0
    for s in (0.0, 10j, 1e3j, 1e4j):
        Pt = A.slab_element_transfer(s, EDGES_NU, model='transport', n_terms=2 ** 15, **mat)
        Pd = A.slab_element_transfer(s, EDGES_NU, model='diffusion', n_terms=2 ** 15, **mat)
        worst = max(worst, rel(Pt, Pd))
    Mt = A.slab_element_moments(EDGES_NU, model='transport', n_terms=2 ** 15, **mat)
    Md = A.slab_element_moments(EDGES_NU, model='diffusion', n_terms=2 ** 15, **mat)
    return max(worst, *(rel(Mt[n], Md[n]) for n in range(3)))


def test_series_diffusion_limit():
    """Transport -> diffusion (D = 1/(3 Sigma_t) fixed) as Sigma_t -> inf with
    Sigma_a, nu Sigma_f and s/v -> 0 like eps: bin transfers and moments
    agree to <= 1e-6 at eps = 1e-3 (card; the implementer's note: eps <= ~2e-3
    reaches it), and the difference falls like eps^2 (it is 1e-5 at 1e-2)."""
    d2, d3 = _transport_minus_diffusion(1e-2), _transport_minus_diffusion(1e-3)
    assert d3 <= 1e-6, d3
    assert 1.8 <= math.log10(d2 / d3) <= 2.2, (d2, d3)


# =================================================== series: TFM mesh term

NC = 10                                     # detector bins (10 cm) of the L = 100 cm slab
OMEGAS = (1.0, 10.0, 100.0, 1000.0)


def _detector_weight():
    return (np.arange(NC) < NC // 2).astype(float)      # perturb x < 50 cm


def test_series_tfm_mesh_term_order():
    """Mesh TFM (exact element transfers on m bins, flat in-bin births, the
    critical normalization 1/k and the emission factor N(s)): births
    z = (N/k) P z + N w h/L for the nu mode on x < 50 cm, summed onto 10
    detector bins, against the continuous series response; the error order
    between successive meshes 10, 20, 40, 80 is in [1.7, 2.3] at 1..1e3
    rad/s (card)."""
    ec = np.linspace(0.0, L0, NC + 1)
    wc = _detector_weight()
    ref = A.slab_series_response(OMEGAS, ec, wc, precursors=PREC0, model='transport',
                                 n_terms=2 ** 16, **MAT0)['births']
    errs = {o: [] for o in OMEGAS}
    for m in (10, 20, 40, 80):
        e = np.linspace(0.0, L0, m + 1)
        h = np.diff(e)
        w = np.repeat(wc, m // NC)
        cos = A.slab_bin_cosines(e, 2 ** 14)
        for i, o in enumerate(OMEGAS):
            s = 1j * o
            nf = emission(s)
            P = A.slab_element_transfer(s, e, n_terms=2 ** 14, _cos=cos, **MAT0)
            z = np.linalg.solve(np.eye(m) - nf * P / K0, nf * w * h / L0)
            errs[o].append(rel(z.reshape(NC, -1).sum(axis=1), ref[i]))
    for o, v in errs.items():
        v = np.array(v)
        assert v[0] > 1e-3, (o, v)             # the mesh term is resolved, not roundoff
        orders = np.log2(v[:-1] / v[1:])
        assert np.all((orders >= 1.7) & (orders <= 2.3)), (o, v, orders)


# ============================================== series: FV vs diffusion order

def test_series_fv_vs_diffusion_order():
    """The msrnoise stagnant FV noise solver (reflecting slab, cell-centred,
    noise_block + fission_forcing: nu Sigma_f -> nu Sigma_f (1 + w)) against
    the diffusion series: relative flux noise averaged on 10 detector bins;
    flux from the series production detector minus the direct term, times
    k/(nu Sigma_f), over phi0 = 1/(L Sigma_a). Error orders between 20, 40,
    80 and 160 cells in [1.8, 2.2] (card)."""
    medium = {'D': D0, 'v': V0, 'sigma_a': SA0, 'nu_sigma_f': NSF0, 'u': 0.0}
    ec = np.linspace(0.0, L0, NC + 1)
    wc = _detector_weight()
    hc = L0 / NC
    r = A.slab_series_response(OMEGAS, ec, wc, precursors=PREC0, model='diffusion',
                               n_terms=2 ** 14, **MAT0)
    flux = (r['production'] - wc * hc / L0) * K0 / NSF0
    ref = flux / hc / (1.0 / (L0 * SA0))
    errs = {o: [] for o in OMEGAS}
    for n in (20, 40, 80, 160):
        x = (np.arange(n) + 0.5) * L0 / n
        mesh = Mesh1D(cell_centers=x, cell_widths=np.full(n, L0 / n), length=L0)
        bn, bc = fission_forcing(np.ones(n), np.repeat(wc, n // NC), NSF0, PREC0)
        rhs = np.concatenate([bn.ravel(), bc.ravel()])
        for i, o in enumerate(OMEGAS):
            sol = spla.spsolve(noise_block(mesh, medium, PREC0, o), rhs)[:n]
            errs[o].append(rel(sol.reshape(NC, -1).mean(axis=1), ref[i]))
    for o, v in errs.items():
        v = np.array(v)
        assert v[0] > 1e-5, (o, v)
        orders = np.log2(v[:-1] / v[1:])
        assert np.all((orders >= 1.8) & (orders <= 2.2)), (o, v, orders)


# ================================================== series: truncation tail

@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('nbins', [20, 50])
def test_series_truncation_tail_below_its_bound(model, nbins):
    """|P(N) - P(2^17)| <= slab_series_tail_bound(N) elementwise (card), for
    N = 2^9..2^11 on the V8 meshes (20, 50 bins), s = 0 and 1e3 i. The
    transport tail falls like 1/N^2 (card: bin terms ~ 1/B^3), the diffusion
    tail faster; the transport bound falls like 1/N^2 too (a faster one
    would fail at larger N), the diffusion bound at least as fast. The bound
    is not vacuous: the measured tail reaches >= 5 % of it (largest
    tail/bound per case at 7560c60: transport 0.240-0.257, diffusion
    0.160-0.175; transport 0.127-0.136 before TASK-20261011-01 H1b, whose
    constant was set by slab_mode_green's roundoff, REV-ab2cb97-01)."""
    e = np.linspace(0.0, L0, nbins + 1)
    for s in (0.0, 1e3j):
        ref = A.slab_element_transfer(s, e, model=model, n_terms=2 ** 17, **MAT0)
        tails, bounds = [], []
        for N in (2 ** 9, 2 ** 10, 2 ** 11):
            P = A.slab_element_transfer(s, e, model=model, n_terms=N, **MAT0)
            bd = A.slab_series_tail_bound(s, e, model=model, n_terms=N, **MAT0)
            assert bd.shape == (nbins, nbins)
            tail = np.abs(P - ref)
            assert np.all(tail <= bd), float((tail / bd).max())
            assert float((tail / bd).max()) >= 0.05
            tails.append(tail.max())
            bounds.append(bd.max())
        orders = np.log2(np.array(tails[:-1]) / np.array(tails[1:]))
        bratio = np.array(bounds[:-1]) / np.array(bounds[1:])
        if model == 'transport':
            assert np.all((orders >= 1.8) & (orders <= 2.2)), orders
            # a bound falling faster than the 1/N^2 tail would fail at larger N
            assert np.all((bratio >= 3.9) & (bratio <= 4.1)), bratio
        else:
            assert np.all(orders >= 1.8), orders
            assert np.all(bratio >= 3.9), bratio


def test_series_default_terms_are_recorded_and_small():
    """The default N (2^17) is recorded by the response. Its tail bound on
    the V8 meshes is <= 1e-8 of the largest and <= 1e-4 of the smallest
    element transfer (measured at 7560c60 6.3e-10 / 4.5e-6 on X20, 3.2e-9 /
    3.0e-5 on X50; 1.2e-9 / 8.6e-6 and 6.1e-9 / 5.7e-5 before
    TASK-20261011-01 H1b, REV-ab2cb97-01). The card's tail <= 1e-3 x se
    then holds for every element whose se exceeds 1e3 x bound (>= 3.0 %
    relative for the smallest X50 element); the per-element comparison
    with the Monte Carlo se is P6b's."""
    assert A.SLAB_SERIES_TERMS == 2 ** 17
    for nb in (20, 50):
        e = np.linspace(0.0, L0, nb + 1)
        P = np.abs(A.slab_element_transfer(0.0, e, n_terms=2 ** 12, **MAT0))
        bd = A.slab_series_tail_bound(0.0, e, **MAT0)
        assert float(bd.max()) / float(P.max()) <= 1e-8
        assert float(bd.max()) / float(P.min()) <= 1e-4
    r = A.slab_series_response([10.0], [0.0, 50.0, 100.0], [1.0, 0.0], precursors=PREC0, **MAT0)
    assert r['n_terms'] == A.SLAB_SERIES_TERMS


# =============================================== series: kernel and branches

_GL = np.polynomial.legendre.leggauss(600)


def _lambda_quadrature(B, sig):
    """(1/2) int_{-1}^{1} dmu / (Sigma + i B mu) by 600-point Gauss-Legendre
    (the pole mu = i Sigma/B stays >= 0.1 off the real axis here)."""
    x, wq = _GL
    return 0.5 * np.sum(wq / (sig + 1j * B * x))


def test_series_transport_kernel_against_quadrature():
    """The transport mode response G = Lambda/(1 - Sigma_s Lambda) with the
    plane-wave kernel Lambda = (1/2) int dmu/(Sigma + i B mu), Sigma =
    Sigma_t + s/v, evaluated by quadrature (independent of arctan and of the
    cancellation-free rewrite), for B on both sides of the |z| = 0.5 branch
    switch and complex s (Re Sigma > 0)."""
    ss = ST0 - SA0
    for s in (0.0, 1e3j, 3e4j, 5e4 * np.exp(0.6j)):
        sig = ST0 + s / V0
        for B in (1e-4, 0.01, 0.1, 0.16, 0.17, 0.5, 1.0, 3.0):
            lam = _lambda_quadrature(B, sig)
            ref = lam / (1.0 - ss * lam)
            got = complex(A.slab_mode_green(B, s, **GRN0))
            assert abs(got - ref) <= 1e-12 * abs(ref), (s, B, got, ref)


def test_series_small_z_branch_matches_direct_formula():
    """1 - arctan(z)/z: the Taylor branch (|z| < 0.5) agrees with the direct
    formula where the direct one is still accurate (0.25 <= |z| < 0.5,
    complex z), to 1e-14 relative."""
    z = np.concatenate([np.linspace(0.25, 0.4999, 9), 0.45 * np.exp(1j * np.linspace(-1, 1, 7))])
    got = A._one_minus_atan_ratio(z)
    ref = 1.0 - np.arctan(z) / z
    assert np.max(np.abs(got - ref) / np.abs(ref)) <= 1e-14
    tiny = np.array([1e-3, 1e-6])
    series = tiny ** 2 / 3 - tiny ** 4 / 5 + tiny ** 6 / 7
    assert np.allclose(A._one_minus_atan_ratio(tiny), series, rtol=1e-14, atol=0)


@pytest.mark.parametrize('model', MODELS)
def test_series_derivatives_match_finite_differences(model):
    """d^k G/ds^k (k = 1, 2) against a fourth-order central difference in s
    (step 1e-2 v Sigma_a): rel. <= 1e-7."""
    B = np.array([0.0, 0.0314, 0.3, 2.0])
    hstep = 1e-2 * V0 * SA0
    for s0 in (0.0, 500.0, 2e3j):
        g = lambda ds: A.slab_mode_green(B, s0 + ds, model=model, **GRN0)  # noqa: E731
        fd1 = (-g(2 * hstep) + 8 * g(hstep) - 8 * g(-hstep) + g(-2 * hstep)) / (12 * hstep)
        fd2 = (-g(2 * hstep) + 16 * g(hstep) - 30 * g(0) + 16 * g(-hstep)
               - g(-2 * hstep)) / (12 * hstep ** 2)
        d1 = A.slab_mode_green(B, s0, model=model, derivative=1, **GRN0)
        d2 = A.slab_mode_green(B, s0, model=model, derivative=2, **GRN0)
        assert np.max(np.abs(d1 - fd1) / np.abs(d1)) <= 1e-7
        assert np.max(np.abs(d2 - fd2) / np.abs(d2)) <= 1e-6


def test_series_moments_are_signed_s_derivatives_of_the_transfer():
    """M_n = (-1)^n d^n P/ds^n at s = 0 (LifetimeMoment convention), against
    finite differences of slab_element_transfer."""
    e = np.linspace(0.0, 60.0, 7)
    hstep = 1e-2 * V0 * SA0
    p = lambda ds: A.slab_element_transfer(ds, e, n_terms=2 ** 12, **MAT0).real  # noqa: E731
    M = A.slab_element_moments(e, n_terms=2 ** 12, **MAT0)
    fd1 = (-p(2 * hstep) + 8 * p(hstep) - 8 * p(-hstep) + p(-2 * hstep)) / (12 * hstep)
    fd2 = (-p(2 * hstep) + 16 * p(hstep) - 30 * p(0) + 16 * p(-hstep)
           - p(-2 * hstep)) / (12 * hstep ** 2)
    assert rel(M[0], p(0.0)) == 0.0
    assert rel(M[1], -fd1) <= 1e-7
    assert rel(M[2], fd2) <= 1e-6
    assert np.all(M > 0)


SERIES_REFUSALS = [
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, sigma_t=0.01, sigma_a=0.02, v=V0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, sigma_t=ST0, sigma_a=0.0, v=V0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, sigma_t=ST0, sigma_a=SA0, v=-1.0)),
    ('mode', lambda: A.slab_mode_green(-0.1, 0.0, **GRN0)),
    ('mode', lambda: A.slab_mode_green(np.nan, 0.0, **GRN0)),
    ('mode', lambda: A.slab_mode_green(0.1, np.inf, **GRN0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, derivative=3, **GRN0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, model='p3', **GRN0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, model='transport', D=1.0, **GRN0)),
    ('mode', lambda: A.slab_mode_green(0.1, 0.0, model='diffusion', D=0.0, **GRN0)),
    ('edges', lambda: A.slab_bin_cosines([1.0, 2.0])),
    ('edges', lambda: A.slab_bin_cosines([0.0, 2.0, 2.0])),
    ('edges', lambda: A.slab_bin_cosines([0.0])),
    ('edges', lambda: A.slab_bin_cosines([[0.0, 1.0]])),
    ('terms', lambda: A.slab_bin_cosines([0.0, 1.0], 0)),
    ('terms', lambda: A.slab_bin_cosines([0.0, 1.0], True)),
    ('terms', lambda: A.slab_bin_cosines([0.0, 1.0], 8.0)),
    ('transfer', lambda: A.slab_element_transfer([0.0, 1.0], [0.0, 1.0], **MAT0)),
    ('transfer', lambda: A.slab_element_transfer(0.0, [0.0, 1.0], sigma_t=ST0, sigma_a=SA0,
                                                 nu_sigma_f=-1.0, v=V0)),
    ('response', lambda: A.slab_series_response([0.0], [0.0, 1.0], [1.0], precursors=PREC0,
                                                **MAT0)),
    ('response', lambda: A.slab_series_response([-1.0], [0.0, 1.0], [1.0], precursors=PREC0,
                                                **MAT0)),
    ('response', lambda: A.slab_series_response([1.0], [0.0, 1.0], [1.0, 2.0],
                                                precursors=PREC0, **MAT0)),
    ('response', lambda: A.slab_series_response([1.0], [0.0, 1.0], [np.nan],
                                                precursors=PREC0, **MAT0)),
    ('response', lambda: A.slab_series_response([1.0], [0.0, 1.0], [1.0], precursors=PREC0,
                                                mode='absorption', **MAT0)),
    ('response', lambda: A.slab_series_response([1.0], [0.0, 1.0], [1.0], precursors=PREC0,
                                                sigma_t=ST0, sigma_a=SA0, nu_sigma_f=0.0,
                                                v=V0)),
    ('response', lambda: A.slab_series_response([1.0], [0.0, 1.0], [1.0],
                                                precursors=[{'beta': 1.2, 'lambda': 0.1}],
                                                **MAT0)),
]


@pytest.mark.parametrize('what,call', SERIES_REFUSALS,
                         ids=[f'{w}-{i}' for i, (w, _) in enumerate(SERIES_REFUSALS)])
def test_series_refusals(what, call):
    """Invalid materials, wavenumbers, s, derivative orders, models, edges,
    term counts, frequencies, weights and modes raise ValueError."""
    with pytest.raises(ValueError):
        call()


# =================================================== tools/tfm_c.py: strings

FLAT = 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)'
NORM_B = ('per total source neutron (OpenMC active-batch tally means), joint over birth bins: '
          'M[d, b] = s_b G[d, b]; fission matrix G = M diag(1/s) on bins with s_b > 0, '
          's = rowsum(M0_total)/sum(M0_total)')
ORIENT_MG = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..C -> axis 0..C-1)',
    'matrices': '(dest, born)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'born_type': '0 = prompt-born, 1..C = born from delayed family i',
    'born_type_arrays': {'bt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_prompt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_delayed_nu_fission': ['born_type', 'dest', 'born', 'family'],
                         'bt_absorption_mom': ['born_type', 'moment', 'dest', 'born'],
                         'bt_birth_fraction': ['born_type', 'dest'],
                         'bt_transfer_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_column_status': ['born_type', 'born'],
                         'bt_column_rel_error': ['born_type', 'born']},
    'global_vectors': '(family,): delayed_nu_fission_global, decay_rate, decay_constant_per_s',
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*C + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
}
UNITS_MG = {'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
            'decay-rate': '1/s per source neutron', 'inverse-velocity': 's per source neutron',
            'mesh coordinates': 'cm',
            'bt_*': 'per total source neutron (base score units)',
            'bt_absorption_mom': 'absorptions x s^m per source neutron',
            'bt_birth_fraction': 'fraction of all births (sum over type and dest = 1)',
            'bt_transfer_nu_fission': 'neutrons produced in dest per type-t birth in born'}
IFP_MG = ('not tallied: OpenMC MG transport records no IFP lineage (physics_mg.cpp '
          'create_fission_sites never calls ifp(); score_general_mg has no IFP score), so IFP '
          'scores would be zero; see the preflight IFP probe')
FS_NORM_MG = ('per source particle of the fixed-source run (t = 0 sites of a converged '
              'eigenvalue bank, total weight = the bank weight): M[d, b] = s_b G[d, b] as in '
              'eigenvalue mode')
FS_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
FS_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
MG_EIGEN_KEY = ('TFM-C P6', 'mg eigenvalue export', 1)
MG_FS_KEY = ('TFM-C P6', 'mg fixed-source kernel', 1)


def test_mg_registry_entries_and_files():
    """The two MG triples are registered with their file names, std suffix,
    run tool, run spec name and capabilities; tools/tfm_c.py writes those
    names and keys."""
    pe, pf = tfm.lookup_producer(dict(zip(('phase', 'kind', 'artifact_schema_version'),
                                          MG_EIGEN_KEY))), \
        tfm.lookup_producer(dict(zip(('phase', 'kind', 'artifact_schema_version'), MG_FS_KEY)))
    assert pe.key == MG_EIGEN_KEY and pf.key == MG_FS_KEY
    assert (pe.manifest_name, pe.npz_name, pe.h5_name, pe.std_suffix) == (
        'manifest.json', 'tfm_c_mg_matrices.npz', 'tfm_c_mg_matrices.h5', '_std')
    assert (pf.manifest_name, pf.npz_name, pf.h5_name, pf.std_suffix) == (
        'manifest.json', 'tfm_c_mg_fixed_source_kernel.npz', None, '_std')
    assert (pe.role, pe.time_moments, pe.born_type) == ('eigenvalue', True, True)
    assert (pf.role, pf.time_moments, pf.born_type) == ('fixed_source', True, False)
    assert pe.run_tool == pf.run_tool == 'tfm_c mg-run'
    assert pe.spec_name == pf.spec_name == 'tfm_c_mg_spec.json'
    # TFM-B producers keep their run spec name
    assert all(p.spec_name == 'tfm_b_spec.json' for k, p in tfm.PRODUCERS.items()
               if k[0].startswith('TFM-B'))
    assert (TC.PHASE, TC.KIND_EIGEN, TC.ARTIFACT_SCHEMA_VERSION) == MG_EIGEN_KEY
    assert (TC.PHASE, TC.KIND_FS, TC.ARTIFACT_SCHEMA_VERSION) == MG_FS_KEY
    assert (TC.MANIFEST, TC.NPZ, TC.H5, TC.FS_NPZ, TC.SPEC) == (
        pe.manifest_name, pe.npz_name, pe.h5_name, pf.npz_name, pe.spec_name)
    for bad in ({'phase': 'TFM-C P6', 'kind': 'mg eigenvalue export', 'artifact_schema_version': 2},
                {'phase': 'TFM-C P6', 'kind': 'eigenvalue export', 'artifact_schema_version': 1},
                {'phase': 'TFM-C P7', 'kind': 'mg fixed-source kernel',
                 'artifact_schema_version': 1}):
        with pytest.raises(tfm.TFMDataError, match='unknown producer'):
            tfm.lookup_producer(bad)


def test_mg_fixed_string_copies_match_the_tool_and_these_tests():
    """The package's copies of the tools/tfm_c.py strings (and of the TFM-B
    ones the MG exports reuse) equal the tool's module constants and the
    literal copies used here."""
    assert readers.TFM_C_MG_ORIENTATION == TC.ORIENTATION == ORIENT_MG
    assert readers.TFM_C_MG_UNITS == TC.UNITS == UNITS_MG
    assert readers.TFM_C_MG_IFP == TC.IFP_NOTE == IFP_MG
    assert readers.TFM_C_MG_FS_NORMALIZATION == TC.FS_NORMALIZATION == FS_NORM_MG
    assert readers.FS_LAYOUT == TC.FS_LAYOUT == FS_LAYOUT
    assert readers.FS_CONVENTION == TC.FS_CONVENTION == FS_CONVENTION
    assert readers.TFM_B_NORMALIZATION == TC.NORMALIZATION == NORM_B
    assert readers.FLAT_INDEX == TC.FLAT_INDEX == FLAT
    assert readers.TFM_C_MG_MESH_KEY.pattern == TC.MESH_KEY_RE.pattern == r'^[A-Z][A-Z0-9]{0,7}$'
    assert set(readers.TFM_B_PREFIX) == set(TC.TFM_B_MESH_NAMES) == {'A', 'R1', 'R2'}
    assert readers.MAX_FAMILIES == 8


# ===================================================== tools/tfm_c.py: config

CFG_V7 = ROOT / 'configs' / 'tfm' / 'mg_v7_infinite_1g.yaml'
CFG_V8 = ROOT / 'configs' / 'tfm' / 'mg_v8_slab_1g.yaml'
MAT_BASE = ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml'


def test_shipped_configs_match_the_card_budgets():
    """configs/tfm/mg_v7/v8 (card P6, owner 2026-10-03: V8 at 3e7 active):
    V7 reflective 20 x 100 x 100 cm box, meshes B1 (1 bin) and B4 (4 x-bins),
    R = 10 replicas of 1e7 active histories (1e5 per batch), fixed source
    1e7 from replica 1 on both meshes; V8 reflecting slab L = 100 cm, X20 and
    X50 x-meshes in one run, R = 10 x 3e7 active (1e5 per batch, 100
    inactive batches), fixed source 1e7 on X20; both msr_1g_baseline (one
    family), Sigma_t = 1/(3 D)."""
    v7, v8 = TC.load_config(CFG_V7), TC.load_config(CFG_V8)
    for cfg in (v7, v8):
        c = cfg['content']
        assert cfg['material']['path'] == str(MAT_BASE.resolve())
        assert cfg['material']['sha256'] == sha256(MAT_BASE)
        assert cfg['sha256'] == sha256(cfg['path'])
        assert c['geometry']['boundary'] == 'reflective'
        assert c['eigenvalue']['particles'] == 100000
        assert c['eigenvalue']['seeds'] == list(range(1, 11))
        fs = c['fixed_source']
        assert fs['particles'] * fs['batches'] == 10 ** 7
        assert fs['source_replica_seed'] == 1 and fs['seed'] not in c['eigenvalue']['seeds']
        k = TC.material_constants(cfg['material']['content'])
        assert k['n_families'] == 1 and k['sigma_t'] == 1.0 / 3.0 and k['sigma_a'] == 0.01
        assert k['beta'] == [0.0064] and k['lambda'] == [0.0784]
        assert k['T_s'] == 1.0 / (2.2e5 * 0.01) and k['k_inf'] == 1.0
    a, b = v7['content'], v8['content']
    assert a['geometry']['lower_left'] == [0.0, 0.0, 0.0]
    assert a['geometry']['upper_right'] == [20.0, 100.0, 100.0]
    assert {k: m['dims'] for k, m in a['meshes'].items()} == {'B1': [1, 1, 1], 'B4': [4, 1, 1]}
    assert a['eigenvalue']['particles'] * a['eigenvalue']['active'] == 10 ** 7
    assert a['fixed_source']['meshes'] == ['B1', 'B4']
    assert b['geometry']['upper_right'][0] - b['geometry']['lower_left'][0] == 100.0
    assert {k: m['dims'] for k, m in b['meshes'].items()} == {'X20': [20, 1, 1],
                                                            'X50': [50, 1, 1]}
    assert b['eigenvalue']['inactive'] == 100
    assert b['eigenvalue']['particles'] * b['eigenvalue']['active'] == 3 * 10 ** 7
    assert b['fixed_source']['meshes'] == ['X20']
    for cfg in (a, b):
        te = cfg['fixed_source']['time_edges']
        assert len(TC.B.time_edges(**te['A'])) - 1 == 71
        assert len(TC.B.time_edges(**te['B'])) - 1 == 321


def _yaml_dump(path, obj):
    import yaml
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False))
    return Path(path)


def _base_cfg(material=MAT_BASE, **over):
    """A small two-mesh campaign config (dict) on the baseline material."""
    cfg = {'name': 'mg_test', 'campaign': 'T', 'material': str(material),
           'geometry': {'lower_left': [0.0, 0.0, 0.0], 'upper_right': [30.0, 20.0, 20.0],
                        'boundary': 'reflective'},
           'meshes': {'X3': {'dims': [3, 1, 1]}, 'Q4': {'dims': [2, 2, 1]}},
           'mg_library': {'group_edges_eV': [1.0e-5, 2.0e+7], 'temperature_K': 294.0},
           'source_energy_eV': 1.0e+6,
           'eigenvalue': {'particles': 200, 'inactive': 2, 'active': 3, 'seeds': [3, 5]},
           'fixed_source': {'source_replica_seed': 3, 'seed': 11, 'particles': 100, 'batches': 2,
                            'meshes': ['X3'],
                            'time_edges': {'A': {'lo_decade': -8, 'hi_decade': -1,
                                                 'per_decade': 2},
                                           'B': {'lo_decade': -9, 'hi_decade': -1,
                                                 'per_decade': 3}}}}
    cfg.update(over)
    return cfg


def _material(name='two_family', groups=1, D=0.8, u=0.0, prec=None):
    prec = [{'beta': 0.002, 'lambda': 0.05}, {'beta': 0.0045, 'lambda': 1.2}] \
        if prec is None else prec
    m = {'name': name, 'groups': groups,
         'units': {'D': 'cm', 'v': 'cm/s', 'sigma_a': '1/cm', 'nu_sigma_f': '1/cm', 'u': 'cm/s',
                   'beta': 'dimensionless', 'lambda': '1/s'},
         'medium': {'D': [D] if groups == 1 else [D] * groups, 'v': 2.0e+5, 'sigma_a': 1.2e-2,
                    'nu_sigma_f': 1.25e-2, 'u': u},
         'precursors': prec}
    if groups > 1:
        # chi_prompt (the prompt fission spectrum) is required for groups >= 2
        # (TASK-20261004-01): a valid material, so the refusal tested is the
        # campaign's own one-group rule.
        m['medium'].update(v=[2.0e+5] * groups, sigma_a=[1.2e-2] * groups,
                           nu_sigma_f=[1.25e-2] * groups,
                           chi_prompt=[1.0] + [0.0] * (groups - 1))
        for p in m['precursors']:
            p['chi'] = [1.0] + [0.0] * (groups - 1)
    return m


def _set(d, path, value):
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    if value is _DEL:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value


_DEL = object()


def _rename_mesh(new):
    def fn(cfg):
        cfg['meshes'] = {new: {'dims': [3, 1, 1]}, 'Q4': {'dims': [2, 2, 1]}}
        cfg['fixed_source']['meshes'] = [new]
    return fn


CONFIG_REFUSALS = [
    ('mesh_A', _rename_mesh('A'), 'TFM-B mesh name'),
    ('mesh_R1', _rename_mesh('R1'), 'TFM-B mesh name'),
    ('mesh_R2', _rename_mesh('R2'), 'TFM-B mesh name'),
    ('mesh_lower', _rename_mesh('x3'), 'must match'),
    ('mesh_digit', _rename_mesh('3X'), 'must match'),
    ('mesh_long', _rename_mesh('ABCDEFGHI'), 'must match'),
    ('mesh_dims2', lambda c: _set(c, ('meshes', 'X3', 'dims'), [3, 1]), 'three positive'),
    ('mesh_dims0', lambda c: _set(c, ('meshes', 'X3', 'dims'), [3, 0, 1]), 'positive integer'),
    ('no_meshes', lambda c: _set(c, ('meshes',), {}), 'at least one mesh'),
    ('vacuum', lambda c: _set(c, ('geometry', 'boundary'), 'vacuum'), 'only reflective'),
    ('box', lambda c: _set(c, ('geometry', 'upper_right'), [30.0, 0.0, 20.0]), 'lower_left'),
    ('two_groups', lambda c: _set(c, ('mg_library', 'group_edges_eV'), [1e-5, 1.0, 2e7]),
     'one group'),
    ('temperature_int', lambda c: _set(c, ('mg_library', 'temperature_K'), 294), 'positive float'),
    ('energy_outside', lambda c: _set(c, ('source_energy_eV',), 3.0e+7), 'inside the group'),
    ('energy_string', lambda c: _set(c, ('source_energy_eV',), '1.0e6'), 'inside the group'),
    ('dup_seeds', lambda c: _set(c, ('eigenvalue', 'seeds'), [3, 3]), 'distinct'),
    ('particles_bool', lambda c: _set(c, ('eigenvalue', 'particles'), True), 'positive integer'),
    ('active_zero', lambda c: _set(c, ('eigenvalue', 'active'), 0), 'positive integer'),
    ('fs_seed_reused', lambda c: _set(c, ('fixed_source', 'seed'), 5), 'must differ'),
    ('fs_replica', lambda c: _set(c, ('fixed_source', 'source_replica_seed'), 4),
     'one of the eigenvalue seeds'),
    ('fs_mesh', lambda c: _set(c, ('fixed_source', 'meshes'), ['Y9']), 'keys of meshes'),
    ('fs_edges', lambda c: _set(c, ('fixed_source', 'time_edges', 'A', 'hi_decade'), -9),
     'lo < hi'),
    ('unknown_key', lambda c: _set(c, ('extra',), 1), 'unknown keys'),
    ('missing_key', lambda c: _set(c, ('eigenvalue',), _DEL), 'missing keys'),
    ('two_group_material', 'mat:groups2', 'one energy group'),
    ('flowing_material', 'mat:u', 'stagnant'),
    ('no_precursors', 'mat:noprec', 'at least one precursor'),
]


@pytest.mark.parametrize('cid,mutate,match', CONFIG_REFUSALS, ids=[c[0] for c in CONFIG_REFUSALS])
def test_mg_generate_refuses_invalid_configs_and_writes_nothing(tmp_path, capsys, cid, mutate,
                                                                match):
    """Every invalid campaign config or material is refused by mg-generate
    with exit 2 and a message naming the problem, before anything is written
    (the config loader needs no openmc)."""
    cfg = _base_cfg()
    if isinstance(mutate, str):
        kind = mutate.split(':')[1]
        mat = {'groups2': _material(groups=2), 'u': _material(u=10.0),
               'noprec': _material(prec=[])}[kind]
        if kind == 'noprec':
            mat['units'].pop('beta')
            mat['units'].pop('lambda')
        cfg['material'] = str(_yaml_dump(tmp_path / 'mat.yaml', mat))
    else:
        mutate(cfg)
    path = _yaml_dump(tmp_path / 'cfg.yaml', cfg)
    root = tmp_path / 'root'
    assert TC.main(['mg-generate', '--config', str(path), '--root', str(root)]) == 2
    err = capsys.readouterr().err
    assert 'tfm_c failed' in err and match in err, err
    assert not root.exists()


def _block_openmc(monkeypatch):
    """`import openmc` raises ModuleNotFoundError for the rest of the test."""
    monkeypatch.setitem(sys.modules, 'openmc', None)
    with pytest.raises(ImportError):
        importlib.import_module('openmc')


def test_mg_generate_refuses_sigma_t_not_above_sigma_a(tmp_path, capsys, monkeypatch):
    """Sigma_t = 1/(3D) <= sigma_a (no room for scattering) is refused by the
    config loader, exit 2, before the campaign root is created and without
    openmc (blocked here: the refusal names the material, not the import).
    Boundary: sigma_a == Sigma_t (the same double) is refused, one ulp below
    is loaded."""
    _block_openmc(monkeypatch)
    mat = _yaml_dump(tmp_path / 'mat.yaml', _material(D=40.0))
    path = _yaml_dump(tmp_path / 'cfg.yaml', _base_cfg(material=mat))
    root = tmp_path / 'r'
    assert TC.main(['mg-generate', '--config', str(path), '--root', str(root)]) == 2
    err = capsys.readouterr().err
    assert 'tfm_c failed: ValueError: ' in err and 'must exceed sigma_a' in err, err
    assert str(mat) in err and 'ModuleNotFoundError' not in err, err
    assert not root.exists()
    st = 1.0 / (3.0 * 0.8)
    for sa, ok in ((st, False), (float(np.nextafter(st, 0.0)), True)):
        m = _material(D=0.8)
        m['medium']['sigma_a'] = sa
        _yaml_dump(mat, m)
        if ok:
            assert TC.load_config(path)['material']['content']['medium']['sigma_a'] == sa
        else:
            with pytest.raises(ValueError, match='must exceed sigma_a'):
                TC.load_config(path)


def test_mg_generate_refused_material_leaves_no_partial_deck(tmp_path, capsys):
    """A material refused for Sigma_t <= sigma_a leaves nothing (no campaign
    root, no deck.partial), and the corrected rerun into that root succeeds
    (was a strict xfail on 23601dd: the build refused the material after
    writing <root>/deck.partial)."""
    pytest.importorskip('openmc')
    mat = tmp_path / 'mat.yaml'
    cfg = _yaml_dump(tmp_path / 'cfg.yaml', _base_cfg(material=_yaml_dump(mat, _material(D=40.0))))
    root = tmp_path / 'r'
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root)]) == 2
    assert 'must exceed sigma_a' in capsys.readouterr().err
    assert not root.exists() and not (root / 'deck.partial').exists()
    _yaml_dump(mat, _material(D=0.8))
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root)]) == 0
    assert (root / 'deck').is_dir() and not list(root.glob('*.partial'))
    assert (root / 'campaign.json').is_file()


def test_mg_generate_without_openmc_writes_nothing(tmp_path, capsys, monkeypatch):
    """openmc missing: a valid config is refused (exit 2, the import error
    named) before the campaign root is created, so no deck.partial is left
    behind (23601dd created root/deck.partial and then failed inside the
    deck build)."""
    _block_openmc(monkeypatch)
    cfg = _yaml_dump(tmp_path / 'cfg.yaml', _base_cfg(
        material=_yaml_dump(tmp_path / 'mat.yaml', _material())))
    root = tmp_path / 'r'
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root)]) == 2
    err = capsys.readouterr().err
    assert 'tfm_c failed: ModuleNotFoundError' in err and 'openmc' in err, err
    assert not root.exists()


def test_mg_generate_failed_deck_build_leaves_no_partial_deck(tmp_path, capsys, monkeypatch):
    """The deck build raising after it wrote files (an injected failure in
    build_model_files): exit 2 with the error named, no deck.partial and no
    deck left (the root holds nothing), and the rerun succeeds with the deck
    a fresh generation writes. An interrupt (KeyboardInterrupt, a
    BaseException that main does not catch) propagates and also removes
    deck.partial. A build failing while verifying an existing deck (new
    seeds) leaves no deck.verify.partial and changes nothing."""
    pytest.importorskip('openmc')
    real = TC.build_model_files
    calls = []

    def boom(exc):
        def fn(cfg, out_dir):
            real(cfg, out_dir)
            calls.append(sorted(p.name for p in Path(out_dir).iterdir()))
            raise exc
        return fn

    root, cfg, mat = tmp_path / 'r', tmp_path / 'cfg.yaml', tmp_path / 'two_family.yaml'
    _yaml_dump(cfg, _base_cfg(material=_yaml_dump(mat, _material())))
    argv = ['mg-generate', '--config', str(cfg), '--root', str(root)]
    monkeypatch.setattr(TC, 'build_model_files', boom(RuntimeError('injected deck failure')))
    assert TC.main(argv) == 2
    assert 'tfm_c failed: RuntimeError: injected deck failure' in capsys.readouterr().err
    assert calls[-1] == sorted(DECK_NAMES)        # the build had written the deck files
    assert root.is_dir() and list(root.iterdir()) == []
    monkeypatch.setattr(TC, 'build_model_files', boom(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        TC.main(argv)
    assert list(root.iterdir()) == []
    monkeypatch.setattr(TC, 'build_model_files', real)
    assert TC.main(argv) == 0
    ref, _, _ = _gen(tmp_path, 'ref', mat=mat)
    for n in DECK_NAMES:
        assert sha256(root / 'deck' / n) == sha256(ref / 'deck' / n), n
    before = _tree(root)
    monkeypatch.setattr(TC, 'build_model_files', boom(RuntimeError('injected verify failure')))
    assert TC.main(argv + ['--seeds', '9']) == 2
    assert 'injected verify failure' in capsys.readouterr().err
    assert _tree(root) == before and not list(root.glob('*.partial'))
    assert not (root / 'eig_seed9').exists()


# ================================================ tools/tfm_c.py: mg-generate

def _gen(tmp_path, name='root', mat=None, seeds=None, cfg_over=None):
    """mg-generate a small two-mesh, two-family campaign; returns (root, cfg, mat)."""
    mat = mat or _yaml_dump(tmp_path / 'two_family.yaml', _material())
    cfg_path = tmp_path / 'cfg.yaml'
    if not cfg_path.exists():
        _yaml_dump(cfg_path, _base_cfg(material=mat, **(cfg_over or {})))
    root = tmp_path / name
    argv = ['mg-generate', '--config', str(cfg_path), '--root', str(root)]
    if seeds:
        argv += ['--seeds', ','.join(str(s) for s in seeds)]
    assert TC.main(argv) == 0
    return root, cfg_path, mat


DECK_NAMES = ('geometry.xml', 'materials.xml', 'mgxs.h5', 'mg_model.json')
RUN_NAMES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'mgxs.h5')


def test_mg_generate_library_from_the_material_yaml(tmp_path):
    """The MG library (mgxs.h5, read with h5py) is derived from the material
    YAML: one group, Sigma_t = 1/(3D), absorption sigma_a, isotropic P0
    scattering Sigma_t - sigma_a, prompt nu-fission (1 - sum beta) nu Sigma_f,
    delayed nu-fission beta_i nu Sigma_f per family, chi 1, decay rate
    lambda_i, inverse velocity 1/v; no fission/kappa-fission/beta data. The
    material and config sha256 and the constants are recorded in the model
    and every run spec."""
    pytest.importorskip('openmc')
    h5py = pytest.importorskip('h5py')
    root, cfg_path, mat = _gen(tmp_path)
    D, v, sa, nsf = 0.8, 2.0e5, 1.2e-2, 1.25e-2
    beta, lam = np.array([0.002, 0.0045]), np.array([0.05, 1.2])
    st = 1.0 / (3.0 * D)
    with h5py.File(root / 'deck' / 'mgxs.h5', 'r') as f:
        assert int(f.attrs['energy_groups']) == 1 and int(f.attrs['delayed_groups']) == 2
        assert list(f.attrs['group structure']) == [1.0e-5, 2.0e7]
        assert list(f) == ['two_family']
        x = f['two_family']
        assert x.attrs['representation'] == b'isotropic' and int(x.attrs['order']) == 0
        assert x.attrs['scatter_format'] == b'legendre' and bool(x.attrs['fissionable'])
        t = x['294K']
        assert sorted(t) == ['absorption', 'chi-delayed', 'chi-prompt', 'decay-rate',
                             'delayed-nu-fission', 'inverse-velocity', 'prompt-nu-fission',
                             'scatter_data', 'total']
        got = {k: np.asarray(t[k][()]) for k in t if k != 'scatter_data'}
        scat = np.asarray(t['scatter_data']['scatter_matrix'][()])
    assert got['total'] == pytest.approx([st], rel=1e-15)
    assert got['absorption'] == pytest.approx([sa], rel=1e-15)
    assert scat == pytest.approx([st - sa], rel=1e-15)
    assert got['prompt-nu-fission'] == pytest.approx([(1 - beta.sum()) * nsf], rel=1e-15)
    assert got['delayed-nu-fission'].shape == (2, 1)
    assert got['delayed-nu-fission'][:, 0] == pytest.approx(beta * nsf, rel=1e-15)
    assert np.array_equal(got['chi-prompt'], [1.0])
    assert np.array_equal(got['chi-delayed'], np.ones((2, 1)))
    assert got['decay-rate'] == pytest.approx(lam, rel=1e-15)
    assert got['inverse-velocity'] == pytest.approx([1.0 / v], rel=1e-15)
    # balance: prompt + delayed = nu Sigma_f
    assert got['prompt-nu-fission'][0] + got['delayed-nu-fission'].sum() == pytest.approx(
        nsf, rel=1e-15)
    model = json.loads((root / 'deck' / 'mg_model.json').read_text())
    assert model['material']['sha256'] == sha256(mat)
    assert model['mg_library']['delayed_families'] == 2
    assert model['constants']['sigma_t'] == st
    xml = ET.parse(root / 'deck' / 'materials.xml').getroot()
    assert xml.find('cross_sections').text == 'mgxs.h5'
    planes = ET.parse(root / 'deck' / 'geometry.xml').getroot().findall('surface')
    assert len(planes) == 6 and all(p.get('boundary') == 'reflective' for p in planes)
    for seed in (3, 5):
        run = root / f'eig_seed{seed}'
        spec = json.loads((run / 'tfm_c_mg_spec.json').read_text())
        assert spec['material']['sha256'] == sha256(mat)
        assert spec['config']['sha256'] == sha256(cfg_path)
        assert spec['delayed_families'] == 2 and spec['constants']['beta'] == [0.002, 0.0045]
        assert spec['phase'] == 'TFM-C P6' and spec['kind'] == 'eigenvalue'
        assert spec['inputs_sha256'] == {n: sha256(run / n) for n in RUN_NAMES}
        assert sha256(run / 'mgxs.h5') == sha256(root / 'deck' / 'mgxs.h5')
        st_xml = ET.parse(run / 'settings.xml').getroot()
        assert st_xml.find('energy_mode').text == 'multi-group'
        assert st_xml.find('run_mode').text == 'eigenvalue'
        assert int(st_xml.find('seed').text) == seed
        assert int(st_xml.find('batches').text) == 5 and int(st_xml.find('inactive').text) == 2
        assert spec['budget']['histories_active'] == 600


def test_mg_generate_tallies_carry_c_families_and_config_meshes(tmp_path):
    """tallies.xml: per config mesh key (X3, Q4) the TFM-B P2/P3 tally set
    with DelayedGroup bins 1..C and DelayedGroupBorn bins 0..C (C = 2), the
    mesh dims of the config, and the global decay tally; the spec names the
    meshes by their config keys with prefixes 'X3_', 'Q4_'."""
    pytest.importorskip('openmc')
    root, _, _ = _gen(tmp_path)
    run = root / 'eig_seed3'
    spec = json.loads((run / 'tfm_c_mg_spec.json').read_text())
    assert set(spec['meshes']) == {'X3', 'Q4'}
    assert {k: (m['dims'], m['prefix'], m['n_bins']) for k, m in spec['meshes'].items()} == {
        'X3': ([3, 1, 1], 'X3_', 3), 'Q4': ([2, 2, 1], 'Q4_', 4)}
    names = set(spec['tallies'])
    assert names == {f'{k}_{s}' for k in ('X3', 'Q4') for s in TC.EIGEN_MESH_TALLIES} | {'decay'}
    xml = ET.parse(run / 'tallies.xml').getroot()
    filters = {int(f.get('id')): f for f in xml.findall('filter')}
    meshes = {int(m.get('id')): m for m in xml.findall('mesh')}
    assert sorted(meshes[i].find('dimension').text.split() for i in meshes) == [
        ['2', '2', '1'], ['3', '1', '1']]
    dg = [f for f in filters.values() if f.get('type') == 'delayedgroup']
    dgb = [f for f in filters.values() if f.get('type') == 'delayedgroupborn']
    assert len(dg) == 1 and dg[0].find('bins').text.split() == ['1', '2']
    assert len(dgb) == 1 and dgb[0].find('bins').text.split() == ['0', '1', '2']
    tallies = {t.get('name'): t for t in xml.findall('tally')}
    assert set(tallies) == names
    for name, t in spec['tallies'].items():
        x = tallies[name]
        assert [int(i) for i in x.find('filters').text.split()] == [f['id'] for f in t['filters']]
        assert x.find('scores').text.split() == t['scores']
        assert x.find('estimator').text == t['estimator_xml']
    assert spec['tally_memory']['n_results'] == sum(
        v['n_results'] for v in spec['tally_memory']['per_tally'].values())
    # X3_bt_del: [DelayedGroupBorn(3), MeshBorn(3), Mesh(3), DelayedGroup(2)] x 1 score
    assert spec['tally_memory']['per_tally']['X3_bt_del']['n_results'] == 3 * 3 * 3 * 2


def test_mg_generate_is_deterministic(tmp_path):
    """Two generations from one config give byte-identical decks (MG
    library, geometry, materials, model record) and run inputs."""
    pytest.importorskip('openmc')
    r1, _, mat = _gen(tmp_path, 'root1')
    r2, _, _ = _gen(tmp_path, 'root2', mat=mat)
    for n in DECK_NAMES:
        assert sha256(r1 / 'deck' / n) == sha256(r2 / 'deck' / n), n
    for seed in (3, 5):
        for n in RUN_NAMES:
            assert sha256(r1 / f'eig_seed{seed}' / n) == sha256(r2 / f'eig_seed{seed}' / n), n
    s1 = json.loads((r1 / 'eig_seed3' / 'tfm_c_mg_spec.json').read_text())
    s2 = json.loads((r2 / 'eig_seed3' / 'tfm_c_mg_spec.json').read_text())
    for k in ('inputs_sha256', 'tallies', 'meshes', 'settings', 'constants', 'material',
              'config', 'deck_files'):
        assert s1[k] == s2[k], k


def _tree(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file()}


def test_mg_generate_is_append_only(tmp_path, capsys):
    """A second generate of the same seeds is refused (exit 2) and changes
    nothing; new seeds reuse the verified deck and get a new campaign record
    (campaign.json kept); a different material is refused against the
    existing deck (no verify partial left); an interrupted deck build
    (deck.partial) is refused."""
    pytest.importorskip('openmc')
    root, cfg, mat = _gen(tmp_path)
    before = _tree(root)
    argv = ['mg-generate', '--config', str(cfg), '--root', str(root)]
    assert TC.main(argv) == 2
    assert 'append-only' in capsys.readouterr().err
    assert _tree(root) == before
    assert TC.main(argv + ['--seeds', '7']) == 0
    after = _tree(root)
    assert {k: v for k, v in after.items() if k in before} == before
    new = sorted(set(after) - set(before))
    assert [n for n in new if not n.startswith('eig_seed7/')][0].startswith('campaign_')
    assert {n.split('/')[1] for n in new if n.startswith('eig_seed7/')} == {
        *RUN_NAMES, 'tfm_c_mg_spec.json'}
    other = _yaml_dump(tmp_path / 'other_cfg.yaml', _base_cfg(
        material=_yaml_dump(tmp_path / 'other.yaml', _material(D=0.9))))
    assert TC.main(['mg-generate', '--config', str(other), '--root', str(root),
                    '--seeds', '9']) == 2
    assert 'differs from this config' in capsys.readouterr().err
    assert not (root / 'eig_seed9').exists()
    assert not list(root.glob('*.partial'))
    assert {k: v for k, v in _tree(root).items()} == after
    fresh = tmp_path / 'fresh'
    (fresh / 'deck.partial').mkdir(parents=True)
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(fresh)]) == 2
    assert 'interrupted' in capsys.readouterr().err
    assert not (fresh / 'deck').exists()


# ===================================================== tools/tfm_c.py: mg-run

FAKE_COMMIT = '0123456789abcdef0123456789abcdef01234567'


def _fake_openmc(tmp_path, rc=0, write_statepoint=True):
    """A stand-in executable (not OpenMC): prints an OpenMC version line for
    --version; otherwise records its environment and, unless told not to,
    writes a dummy statepoint into the cwd."""
    path = tmp_path / f'fake_openmc_rc{rc}'
    sp = 'printf "not a real statepoint" > statepoint.5.h5' if write_statepoint else ':'
    path.write_text(textwrap.dedent(f'''\
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          printf 'OpenMC version 0.16.1-dev53\\nCommit hash: {FAKE_COMMIT}\\n'
          exit 0
        fi
        printf '%s|%s|%s' "$OPENMC_CROSS_SECTIONS" "$OPENMC_MG_CROSS_SECTIONS" \\
          "$OMP_NUM_THREADS" > fake_env.txt
        echo "fake transport output"
        {sp}
        exit {rc}
        '''))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_mg_run_refusals_before_the_binary(tmp_path, capsys, monkeypatch):
    """mg-run refuses a relative executable path and an unset
    OMP_NUM_THREADS (exit 2) without starting anything."""
    pytest.importorskip('openmc')
    root, _, _ = _gen(tmp_path)
    run = root / 'eig_seed3'
    before = _tree(run)
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    assert TC.main(['mg-run', '--run-dir', str(run), '--openmc-binary', 'openmc']) == 2
    assert 'full path' in capsys.readouterr().err
    monkeypatch.delenv('OMP_NUM_THREADS')
    fake = _fake_openmc(tmp_path)
    assert TC.main(['mg-run', '--run-dir', str(run), '--openmc-binary', str(fake)]) == 2
    assert 'OMP_NUM_THREADS' in capsys.readouterr().err
    assert _tree(run) == before


def test_mg_run_record_and_append_only(tmp_path, capsys, monkeypatch):
    """With a stand-in executable: run_info.json records the tool, return
    code, the binary (sha256, printed commit, version), threads, histories
    (total and active), the inputs and statepoint sha256, the MG library as
    the cross sections, wall time and the code snapshot; the child runs with
    OPENMC_CROSS_SECTIONS / OPENMC_MG_CROSS_SECTIONS removed. A second run in
    that directory, and a run whose inputs changed after generation, are
    refused (exit 2); a failing binary leaves a run record with its return
    code, which mg-export refuses."""
    pytest.importorskip('openmc')
    root, _, _ = _gen(tmp_path)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', '/nonexistent/cross_sections.xml')
    monkeypatch.setenv('OPENMC_MG_CROSS_SECTIONS', '/nonexistent/mg.h5')
    fake = _fake_openmc(tmp_path)
    run = root / 'eig_seed3'
    assert TC.main(['mg-run', '--run-dir', str(run), '--openmc-binary', str(fake)]) == 0
    info = json.loads((run / 'run_info.json').read_text())
    spec = json.loads((run / 'tfm_c_mg_spec.json').read_text())
    assert info['tool'] == 'tfm_c mg-run' and info['returncode'] == 0
    assert info['openmc_binary']['sha256'] == sha256(fake)
    assert info['openmc_binary']['commit_hash_printed'] == FAKE_COMMIT
    assert info['openmc_binary']['version'] == [0, 16, 1]
    assert info['OMP_NUM_THREADS'] == '3'
    assert (info['histories_total'], info['histories_active']) == (200 * 5, 200 * 3)
    assert info['inputs_sha256'] == spec['inputs_sha256']
    assert info['statepoints_sha256'] == {'statepoint.5.h5': sha256(run / 'statepoint.5.h5')}
    assert info['cross_sections']['sha256'] == sha256(root / 'deck' / 'mgxs.h5')
    assert info['wall_time_s'] > 0 and info['host']
    assert info['code_snapshot']['files']['tools/tfm_c.py'] == sha256(ROOT / 'tools' / 'tfm_c.py')
    assert (run / 'fake_env.txt').read_text() == '||3'
    assert 'fake transport output' in (run / 'run_stdout.log').read_text()
    rec = sha256(run / 'run_info.json')
    assert TC.main(['mg-run', '--run-dir', str(run), '--openmc-binary', str(fake)]) == 2
    assert 'append-only' in capsys.readouterr().err
    assert sha256(run / 'run_info.json') == rec
    other = root / 'eig_seed5'
    (other / 'settings.xml').write_text((other / 'settings.xml').read_text() + '\n')
    assert TC.main(['mg-run', '--run-dir', str(other), '--openmc-binary', str(fake)]) == 2
    assert 'differ from the spec' in capsys.readouterr().err
    assert not (other / 'run_info.json').exists()
    root2, _, _ = _gen(tmp_path, 'root2', seeds=[3])
    bad = _fake_openmc(tmp_path, rc=3, write_statepoint=False)
    run2 = root2 / 'eig_seed3'
    assert TC.main(['mg-run', '--run-dir', str(run2), '--openmc-binary', str(bad)]) == 2
    assert 'exited with 3' in capsys.readouterr().err
    assert json.loads((run2 / 'run_info.json').read_text())['returncode'] == 3
    out = tmp_path / 'export'
    assert TC.main(['mg-export', '--run-dir', str(run2), '--out-dir', str(out)]) == 2
    assert 'not the record of a successful' in capsys.readouterr().err
    assert not (out / 'manifest.json').exists()


# =========================================== tools/tfm_c.py: export refusals

def _synthetic_run(tmp_path, kind, meshes=('X3',)):
    """A run directory with dummy inputs, a dummy statepoint and consistent
    run_info/spec records (no OpenMC files are parsed before the checks
    exercised here). A fixed-source run also has its bank: source.h5, named
    by the spec (source_file.sha256) and recorded by the run
    (extra_inputs_sha256), as the run loader binds it (TASK-20261124-03 P4
    T5)."""
    run = tmp_path / f'run_{kind.replace(" ", "_")}'
    run.mkdir()
    for n in RUN_NAMES:
        (run / n).write_text(f'dummy {n}')
    (run / 'statepoint.5.h5').write_text('dummy statepoint')
    inputs = {n: sha256(run / n) for n in RUN_NAMES}
    spec, extra = {'phase': 'TFM-C P6', 'kind': kind, 'inputs_sha256': inputs,
                   'meshes': {k: {'key': k} for k in meshes}, 'settings': {}}, {}
    if kind == 'fixed source':
        (run / 'source.h5').write_text('dummy source bank')
        extra = {'source.h5': sha256(run / 'source.h5')}
        spec['source_file'] = {'sha256': extra['source.h5']}
    (run / 'tfm_c_mg_spec.json').write_text(json.dumps(spec))
    (run / 'run_info.json').write_text(json.dumps(
        {'tool': 'tfm_c mg-run', 'returncode': 0, 'inputs_sha256': inputs,
         'extra_inputs_sha256': extra,
         'statepoints_sha256': {'statepoint.5.h5': sha256(run / 'statepoint.5.h5')}}))
    return run


def test_mg_export_and_fixed_source_cli_refusals(tmp_path, capsys):
    """mg-export and mg-fixed-source refuse (exit 2, nothing written): an
    output directory that already holds their outputs (checked before the run
    directory is read; the existing files untouched), a run directory
    without a run record, a run
    of the other kind, and a fixed-source export of a mesh the run did not
    tally; missing subcommands are usage errors (exit 2)."""
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'manifest.json').write_text('keep')
    eig = _synthetic_run(tmp_path, 'eigenvalue')
    fs = _synthetic_run(tmp_path, 'fixed source')
    cases = [   # the existing outputs are refused before the run directory is read
        (['mg-export', '--run-dir', str(tmp_path / 'nowhere'), '--out-dir', str(out)],
         'append-only'),
        (['mg-fixed-source', 'export', '--run-dir', str(eig), '--mesh', 'X3', '--out-dir',
          str(out)], 'append-only'),
        (['mg-export', '--run-dir', str(tmp_path / 'nowhere'), '--out-dir',
          str(tmp_path / 'o1')], 'run_info.json'),
        (['mg-export', '--run-dir', str(fs), '--out-dir', str(tmp_path / 'o2')],
         'is not a TFM-C P6 eigenvalue run'),
        (['mg-fixed-source', 'export', '--run-dir', str(eig), '--mesh', 'X3', '--out-dir',
          str(tmp_path / 'o3')], 'is not a TFM-C P6 fixed source run'),
        (['mg-fixed-source', 'export', '--run-dir', str(fs), '--mesh', 'Q4', '--out-dir',
          str(tmp_path / 'o4')], 'mesh Q4 not tallied'),
    ]
    for argv, match in cases:
        assert TC.main(argv) == 2, argv
        err = capsys.readouterr().err
        assert match in err, (argv, err)
    assert (out / 'manifest.json').read_text() == 'keep' and len(list(out.iterdir())) == 1
    assert not any((tmp_path / f'o{i}').exists() for i in range(1, 5))
    (eig / 'tallies.xml').write_text('changed after the run')
    assert TC.main(['mg-export', '--run-dir', str(eig), '--out-dir', str(tmp_path / 'o5')]) == 2
    assert 'changed after generation' in capsys.readouterr().err
    for argv in (['mg-fixed-source'], [], ['mg-export', '--run-dir', str(eig)]):
        with pytest.raises(SystemExit) as exc:
            TC.main(argv)
        assert exc.value.code == 2


def test_mg_fixed_source_generate_refusals(tmp_path, capsys):
    """mg-fixed-source generate refuses an output directory holding its
    outputs (untouched), a config without a fixed_source section, and an
    export that is not a TFM-C P6 MG eigenvalue export (exit 2)."""
    pytest.importorskip('openmc')
    pytest.importorskip('h5py')
    out = tmp_path / 'fs'
    out.mkdir()
    (out / 'source.h5').write_text('keep')
    cfg = _yaml_dump(tmp_path / 'cfg.yaml', _base_cfg())
    exp = tmp_path / 'exp'
    exp.mkdir()
    (exp / 'manifest.json').write_text(json.dumps({'phase': 'TFM-B P3',
                                                   'kind': 'eigenvalue export'}))
    nofs = _base_cfg()
    del nofs['fixed_source']
    nofs = _yaml_dump(tmp_path / 'nofs.yaml', nofs)
    cases = [((exp, out, cfg), 'append-only'),
             ((exp, tmp_path / 'f1', nofs), 'no fixed_source section'),
             ((exp, tmp_path / 'f2', cfg), 'is not a TFM-C P6 mg eigenvalue export')]
    for (e, o, c), match in cases:
        assert TC.main(['mg-fixed-source', 'generate', '--export', str(e), '--config', str(c),
                        '--out-dir', str(o)]) == 2
        assert match in capsys.readouterr().err
    assert (out / 'source.h5').read_text() == 'keep' and len(list(out.iterdir())) == 1
    assert not (tmp_path / 'f1').exists() and not (tmp_path / 'f2').exists()


def test_group_energy_maps_back_to_its_openmc_group():
    """The fixed-source bank energy of MG group g (OpenMC counts groups from
    the highest energy) lies inside g and OpenMC's source sampling maps it
    back to g; out-of-range groups/energies are refused."""
    edges = [1e-5, 0.625, 1e3, 2e7]
    for g in range(3):
        e = TC._group_energy(edges, g)
        lo, hi = edges[2 - g], edges[3 - g]
        assert lo < e < hi and TC._openmc_group_of(edges, e) == g
    assert TC._group_energy([1e-5, 2e7], 0) == pytest.approx(math.sqrt(1e-5 * 2e7), rel=1e-15)
    for bad in (lambda: TC._group_energy(edges, 3), lambda: TC._openmc_group_of(edges, 3e7)):
        with pytest.raises(ValueError):
            bad()


# ================================================ synthetic MG exports (tfm)

BUILD = ('1' * 64, 'a' * 40)       # (libopenmc sha256, printed commit)
DECK = 'd' * 64
XS = 'e' * 64
INPUTS = {n: hashlib.sha256(n.encode()).hexdigest() for n in RUN_NAMES}
BUDGET = {'n_batches': 12, 'n_inactive': 2, 'n_particles': 1000, 'n_realizations': 10}
DELTA = 0.05                       # index-code amplitude
EPSP = 3.0e-7                      # prompt score = (1 - EPSP) nu - delayed
ABS_TOTAL = 0.98                   # absorption per birth
TM, TA = 5.0e-5, 4.0e-5            # moment time scales [s]
KEFF = (1.0003, 0.0002)
STD_FRAC = 0.02
RADIX = 16
# config-style mesh keys: X3 = 3 x-bins; Q4 = 2 x 2 x 1, bin 2 without births
MG_MESHES = {'X3': {'dims': (3, 1, 1), 'll': (0.0, 0.0, 0.0), 'ur': (30.0, 20.0, 20.0),
                    'u': (2.0, 3.0, 1.0)},
             'Q4': {'dims': (2, 2, 1), 'll': (0.0, 0.0, 0.0), 'ur': (30.0, 20.0, 20.0),
                    'u': (1.0, 2.0, 0.0, 1.5)}}
# delayed families (beta_f, lambda_f [1/s]); C = 3 distinct beta and increasing lambda
FAMILIES = {1: ([0.0064], [0.0784]),
            2: ([0.0021, 0.0043], [0.0127, 0.115]),
            3: ([0.0021, 0.0035, 0.0009], [0.0127, 0.0317, 0.115])}
EDGES_A = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
EDGES_B = np.array([0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])


def code(d=0, b=0, t=0, m=0):
    """Unique per-element index code in (0, 1] from axis coordinates (flat
    mesh indices d, b; born type t = 0..9; moment m)."""
    return (1 + b + RADIX * (d + RADIX * (t + 10 * m))) / float(RADIX * RADIX * 10 * 3)


def std_of(a):
    return STD_FRAC * np.abs(a)


class MGModel:
    """Rank-one production C u_d u_b on the active bins of a mesh, split into
    born types with shares (1 - beta, beta_1..beta_C) and index codes; the
    delayed production of family f is the born-type production times
    BF_f = beta_f (1 + 0.01 f), so every mesh carries the same family profile
    (the family-order ratio check sees a constant ratio)."""

    def __init__(self, key, C, spec=None):
        spec = spec or MG_MESHES[key]
        self.key, self.C = key, C
        self.dims = tuple(spec['dims'])
        self.ll, self.ur = tuple(spec['ll']), tuple(spec['ur'])
        self.n = int(np.prod(self.dims))
        self.U = np.asarray(spec['u'], dtype=float)
        beta, lam = FAMILIES[C]
        self.beta, self.lam = np.asarray(beta), np.asarray(lam)
        self.BF = self.beta * (1 + 0.01 * np.arange(1, C + 1))
        self.W = np.concatenate([[1.0 - self.beta.sum()], self.beta])
        self.c = 1.0 / self.U.sum() ** 2
        self.s = self.U / self.U.sum()

    def bt_nu(self, t, d, b):
        return self.W[t] * self.c * self.U[d] * self.U[b] * (1 + DELTA * code(d=d, b=b, t=t))

    def bt_de(self, t, d, b, f):
        return self.bt_nu(t, d, b) * self.BF[f - 1]

    def absorption(self, d, b):
        a = 1.0 + np.arange(self.n) % 3
        return ABS_TOTAL * a[d] / a.sum() * self.s[b] * (1 + DELTA * code(d=d, b=b, t=8))

    def bt_abs(self, t, m, d, b):
        return self.W[t] * self.absorption(d, b) * TA ** m * (1 + DELTA * code(d=d, b=b, t=t, m=m))

    def axes(self):
        return np.arange(self.C + 1), np.arange(self.n), np.arange(1, self.C + 1)


def grid(*vecs):
    return np.meshgrid(*[np.asarray(v) for v in vecs], indexing='ij')


def evaluate(fn, *vecs):
    return np.asarray(fn(*grid(*vecs)), dtype=float)


def born_type_derived(nu, pr, de, nu_std):
    """bt_birth_fraction, transfer, column status and relative error as
    tools/tfm_c.py born_derived defines them (M_0 = nu - sum_f delayed,
    clipped at 0; M_i = delayed family i)."""
    de_f = de.sum(axis=3)
    rows = np.vstack([np.clip(nu - de_f, 0.0, None).sum(axis=(0, 2))[None, :],
                      de.sum(axis=(0, 2)).T])
    s = rows / rows.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.where((s > 0)[:, None, :], nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)
    colsum = nu.sum(axis=1)
    colsd = np.sqrt((nu_std ** 2).sum(axis=1))
    births, tallied = s > 0, colsum > 0
    status = np.zeros(s.shape, dtype=np.int8)
    status[births & tallied] = 1
    status[births & ~tallied] = 2
    status[~births & tallied] = 3
    rel_err = np.where(tallied, colsd / np.where(tallied, colsum, 1.0), -1.0)
    return s, g, status, rel_err


def _rebuild_derived(a, keys):
    for k in keys:
        p = f'{k}_'
        s, g, st, re = born_type_derived(a[f'{p}bt_nu_fission_mean'],
                                         a[f'{p}bt_prompt_nu_fission_mean'],
                                         a[f'{p}bt_delayed_nu_fission_mean'],
                                         a[f'{p}bt_nu_fission_std'])
        a.update({f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
                  f'{p}bt_column_status': st, f'{p}bt_column_rel_error': re})
        m0 = a[f'{p}nu_fission_mom_mean'][0]
        a[f'{p}birth_fraction'] = m0.sum(axis=1) / m0.sum(axis=1).sum()


def mg_eigen_arrays(models: dict) -> dict:
    """Producer-key arrays of a TFM-C P6 MG eigenvalue export (prefix
    '<key>_' per mesh, global family vectors and k)."""
    arr = {}
    C = next(iter(models.values())).C
    for key, M in models.items():
        p = f'{key}_'
        T, d_, F = M.axes()
        nu = evaluate(M.bt_nu, T, d_, d_)                          # (t, d, b)
        de = evaluate(M.bt_de, T, d_, d_, F)                       # (t, d, b, f)
        pr = (1 - EPSP) * nu - de.sum(axis=3)
        ab = evaluate(M.bt_abs, T, np.arange(3), d_, d_)           # (t, m, d, b)
        m0, pr0, de0 = nu.sum(axis=0), pr.sum(axis=0), de.sum(axis=0)
        scal = [1.0 + DELTA * evaluate(lambda d, b: code(d=d, b=b, m=m), d_, d_)
                for m in (1, 2)]
        mom = np.stack([m0, m0 * TM * scal[0], m0 * 2 * TM ** 2 * scal[1]])
        pmom = np.stack([pr0, pr0 * TM * scal[0], pr0 * 2 * TM ** 2 * scal[1]])
        dmom = np.stack([de0, de0 * 1.3 * TM * scal[0][..., None],
                         de0 * 3 * TM ** 2 * scal[1][..., None]])
        absorption = ab[:, 0].sum(axis=0) * (1 + DELTA * evaluate(
            lambda d, b: code(d=d, b=b, t=9), d_, d_))
        tl = m0 * (1 + DELTA * evaluate(lambda d, b: code(d=d, b=b, t=7), d_, d_))
        inv = 1.0e-5 * (1 + evaluate(lambda d: code(d=d, t=6), d_))
        for stem, v in (('nu_fission_mom', mom), ('prompt_nu_fission_mom', pmom),
                        ('delayed_nu_fission_mom', dmom), ('nu_fission_tl', tl),
                        ('absorption', absorption), ('inverse_velocity', inv),
                        ('bt_nu_fission', nu), ('bt_prompt_nu_fission', pr),
                        ('bt_delayed_nu_fission', de), ('bt_absorption_mom', ab)):
            arr[f'{p}{stem}_mean'], arr[f'{p}{stem}_std'] = v, std_of(v)
        arr[f'{p}mesh_dims'] = np.array(M.dims, dtype=np.int64)
        arr[f'{p}mesh_lower_left'] = np.array(M.ll, dtype=float)
        arr[f'{p}mesh_upper_right'] = np.array(M.ur, dtype=float)
    _rebuild_derived(arr, models)
    M = next(iter(models.values()))
    dg = M.BF * 0.97
    rate = dg * M.lam
    arr.update(delayed_nu_fission_global_mean=dg, delayed_nu_fission_global_std=std_of(dg),
               decay_rate_mean=rate, decay_rate_std=std_of(rate), decay_constant_per_s=rate / dg,
               k_combined_mean=np.float64(KEFF[0]), k_combined_std=np.float64(KEFF[1]))
    assert dg.shape == (C,)
    return arr


def mesh_record(M, key=None):
    key = key or M.key
    return {'key': key, 'type': 'regular', 'dims': list(M.dims), 'lower_left': list(M.ll),
            'upper_right': list(M.ur), 'n_bins': M.n, 'flat_index': FLAT, 'prefix': f'{key}_'}


def binary_record(build):
    return {'commit_hash_printed': build[1], 'libopenmc': {'sha256': build[0]},
            'path': '/opt/fake/openmc/bin/openmc', 'sha256': 'c' * 64}


def write_json(path, obj) -> str:
    Path(path).write_text(json.dumps(obj, indent=1))
    return sha256(path)


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class MGExport:
    """A written synthetic MG artifact (eigenvalue export or fixed-source
    kernel): directory, manifest, npz name and the arrays written."""

    def __init__(self, root, kind, arrays, npz_name, run_dir, h5_name=None):
        self.root, self.kind, self.arrays = Path(root), kind, arrays
        self.manifest = self.root / ('fixed_source_check.json' if kind == 'tfmb_fs'
                                     else 'manifest.json')
        self.npz = self.root / npz_name
        self.h5 = self.root / h5_name if h5_name else None
        self.run_dir = Path(run_dir)

    def m(self):
        return json.loads(self.manifest.read_text())

    def edit(self, fn):
        m = self.m()
        fn(m)
        write_json(self.manifest, m)

    def rewrite(self, fn):
        """Mutate the npz arrays and record the new sha (only content checks
        then fire)."""
        a = load_npz(self.npz)
        fn(a)
        np.savez(self.npz, **a)
        self.arrays = a
        sha = sha256(self.npz)
        self.edit(lambda m: (m['kernel_export'].update(sha256=sha) if 'kernel_export' in m
                             else m['artifacts_sha256'].update({self.npz.name: sha})))

    def edit_spec(self, fn):
        spec_path = self.run_dir / ('tfm_b_spec.json' if self.kind == 'tfmb_fs'
                                    else 'tfm_c_mg_spec.json')
        s = json.loads(spec_path.read_text())
        fn(s)
        sha = write_json(spec_path, s)

        def relink(m):
            if 'spec_sha256' in m:
                m['spec_sha256'] = sha
            if 'spec' in m:
                m['spec']['sha256'] = sha
        self.edit(relink)


def _run_info(run_dir, sp_sha, build, xs, tool='tfm_c mg-run'):
    path = Path(run_dir) / 'run_info.json'
    return path, write_json(path, {
        'tool': tool, 'returncode': 0, 'statepoints_sha256': {'statepoint.12.h5': sp_sha},
        'openmc_binary': binary_record(build), 'cross_sections': {'sha256': xs},
        'inputs_sha256': dict(INPUTS), 'run_dir': str(run_dir)})


def _mapping(arrays):
    return {k: 0.0 for k in arrays if k.endswith(('_mean', '_std'))
            and not k.startswith('k_combined')}


def make_mg_eigen(tmp, *, C=1, seed=1, keys=('X3', 'Q4'), name=None, build=BUILD, deck=DECK,
                  xs=XS, h5=False, mesh_specs=None) -> MGExport:
    """Synthetic TFM-C P6 MG eigenvalue export (manifest, npz, optional h5,
    run_info.json and tfm_c_mg_spec.json, sha256-linked)."""
    models = {k: MGModel(k, C, (mesh_specs or {}).get(k)) for k in keys}
    run = Path(tmp) / (name or f'mg_c{C}_seed{seed}')
    exp = run / 'export'
    exp.mkdir(parents=True)
    arrays = mg_eigen_arrays(models)
    np.savez(exp / 'tfm_c_mg_matrices.npz', **arrays)
    shas = {'tfm_c_mg_matrices.npz': sha256(exp / 'tfm_c_mg_matrices.npz')}
    if h5:
        h5py = pytest.importorskip('h5py')
        with h5py.File(exp / 'tfm_c_mg_matrices.h5', 'w') as f:
            for k, v in arrays.items():
                f.create_dataset(k, data=v)
        shas['tfm_c_mg_matrices.h5'] = sha256(exp / 'tfm_c_mg_matrices.h5')
    sp = hashlib.sha256(f'mg-c{C}-statepoint-seed{seed}'.encode()).hexdigest()
    ri_path, ri_sha = _run_info(run, sp, build, xs)
    meshes = {k: mesh_record(m) for k, m in models.items()}
    spec_sha = write_json(run / 'tfm_c_mg_spec.json', {'kind': 'eigenvalue',
                                                        'deck_sha256': deck, 'meshes': meshes})
    beta, lam = FAMILIES[C]
    bud = dict(BUDGET, seed=seed)
    man = {
        'artifact_schema_version': 1, 'phase': 'TFM-C P6', 'kind': 'mg eigenvalue export',
        'artifacts_sha256': shas, 'budget': bud, 'cross_sections': {'sha256': xs},
        'deck_sha256': deck, 'delayed_families': C, 'mesh_bin_order': FLAT, 'meshes': meshes,
        'normalization_basis': NORM_B, 'orientation': ORIENT_MG, 'units': UNITS_MG,
        'ifp': IFP_MG, 'openmc_run_binary': binary_record(build),
        'openmc_clone_at_run': {'head': 'f' * 40},
        'run_info': {'path': str(ri_path), 'sha256': ri_sha},
        'run_inputs_sha256': dict(INPUTS),
        'spec': {'path': str(run / 'tfm_c_mg_spec.json'), 'sha256': spec_sha},
        'statepoint_sha256': sp,
        'statepoint_metadata': dict(bud, k_combined=list(KEFF)),
        'statepoint_mapping_check': {'max_abs_diff': _mapping(arrays), 'method': 'synthetic'},
        'statepoint_reader_cross_check': {'max_abs_diff': {f'{k}_nu_mom': 0.0 for k in keys}},
        'round_trip': {'h5_max_abs_diff': 0.0, 'npz_max_abs_diff': 0.0, 'scope': 'synthetic'},
        'born_type': {k: {'checks': {'sum_over_born_type_vs_P2_nu_max_rel': 0.0,
                                     'sum_over_born_type_vs_P2_prompt_max_rel': 0.0,
                                     'sum_over_born_type_vs_P2_delayed_max_rel': 0.0}}
                      for k in keys},
        'constants': {'sigma_t': ST0, 'sigma_a': SA0, 'beta': beta, 'lambda': lam,
                      'n_families': C},
    }
    write_json(exp / 'manifest.json', man)
    return MGExport(exp, 'mg_eigen', arrays, 'tfm_c_mg_matrices.npz', run,
                    'tfm_c_mg_matrices.h5' if h5 else None)


def fs_weights(d, b, j):
    return (1.0 + j) * (1 + DELTA * code(d=d, b=b, t=j))


def fs_arrays(M, *, with_corners=True):
    """Kernel arrays of a fixed-source run on mesh model M: births and
    production as in the eigenvalue model (summed over born types); sum_j
    A_j = M0 and sum hist_B = global M0 hold exactly (M0 is the sum)."""
    T, d_, _ = M.axes()
    m0 = evaluate(M.bt_nu, T, d_, d_).sum(axis=0)
    j_ = np.arange(EDGES_A.size - 1)
    w = evaluate(fs_weights, d_, d_, j_)
    a = m0[:, :, None] * (w / w.sum(axis=2, keepdims=True))
    mid = 0.5 * (EDGES_A[:-1] + EDGES_A[1:])
    mom = np.stack([a.sum(axis=2), (a * mid).sum(axis=2), (a * mid ** 2).sum(axis=2)])
    jb = np.arange(EDGES_B.size - 1)
    hist = m0.sum() * (1.0 + jb) / (1.0 + jb).sum()
    midb = 0.5 * (EDGES_B[:-1] + EDGES_B[1:])
    tbm = np.stack([hist * midb ** m for m in range(3)])
    gm = np.array([hist.sum(), tbm[1].sum(), tbm[2].sum()])
    out = {'A_mean': a, 'A_std': std_of(a), 'edges_A_s': EDGES_A.copy(),
           'M_mean': mom, 'M_std': std_of(mom),
           'hist_B_mean': hist, 'hist_B_std': std_of(hist), 'edges_B_s': EDGES_B.copy(),
           'global_moments_mean': gm, 'global_moments_std': std_of(gm),
           'time_bin_moments_B_mean': tbm, 'time_bin_moments_B_std': std_of(tbm),
           'mesh_dims': np.array(M.dims, dtype=np.int64)}
    if with_corners:
        out['mesh_lower_left'] = np.array(M.ll, dtype=float)
        out['mesh_upper_right'] = np.array(M.ur, dtype=float)
    return out


def make_fs(tmp, *, kind='mg', key='X3', C=1, seed=101, n_particles=10000, sigma_t=ST0,
            sigma_a=SA0, build=BUILD, deck=DECK, xs=XS, mesh_spec=None, name=None) -> MGExport:
    """Synthetic fixed-source kernel: kind 'mg' (TFM-C P6 MG kernel on mesh
    ``key``, run spec tfm_c_mg_spec.json) or 'tfmb_fs' (TFM-B P2
    fixed-source check on mesh A, run spec tfm_b_spec.json). Both manifests
    carry the batch size and Sigma_t/Sigma_a; only the MG limit reads them."""
    M = MGModel(key, C, mesh_spec)
    base = Path(tmp) / (name or f'fs_{kind}_{key}_c{C}')
    run, out = base / 'fixed_source', base / f'export_{key}'
    run.mkdir(parents=True)
    out.mkdir(parents=True)
    arrays = fs_arrays(M, with_corners=(kind == 'mg'))
    npz_name = 'tfm_c_mg_fixed_source_kernel.npz' if kind == 'mg' else 'fixed_source_kernel.npz'
    np.savez(out / npz_name, **arrays)
    sp = hashlib.sha256(f'fs-{kind}-{key}-{seed}'.encode()).hexdigest()
    src_sp = hashlib.sha256(f'mg-c{C}-statepoint-seed1'.encode()).hexdigest()
    mkey = 'A' if kind == 'tfmb_fs' else key
    rec = mesh_record(M, mkey)
    ri_path, ri_sha = _run_info(run, sp, build, xs,
                                tool='tfm_c mg-run' if kind == 'mg' else 'tfm_b run')
    spec_name = 'tfm_c_mg_spec.json' if kind == 'mg' else 'tfm_b_spec.json'
    spec_sha = write_json(run / spec_name, {'kind': 'fixed source', 'deck_sha256': deck,
                                            'meshes': {mkey: rec},
                                            'source_file': {'statepoint_sha256': src_sp}})
    kexp = {'file': npz_name, 'flat_mesh_index': FLAT, 'layout': FS_LAYOUT,
            'round_trip': {'npz_max_abs_diff': 0.0}, 'sha256': sha256(out / npz_name)}
    man = {'artifact_schema_version': 1, 'kernel_export': kexp,
           'openmc_run_binary': binary_record(build),
           'reader_cross_check_max_abs_diff': {'fs_mom_elem': 0.0, 'fs_time_elem': 0.0},
           'run_info': {'path': str(ri_path), 'sha256': ri_sha},
           'source_file': {'statepoint_sha256': src_sp}, 'spec_sha256': spec_sha,
           'statepoint_sha256': sp,
           'statepoint_metadata': {'n_particles': n_particles, 'n_batches': 10,
                                   'n_realizations': 10, 'seed': seed},
           'constants': {'sigma_t': sigma_t, 'sigma_a': sigma_a}}
    if kind == 'mg':
        man.update(phase='TFM-C P6', kind='mg fixed-source kernel', mesh_key=key,
                   meshes={key: rec}, mesh_bin_order=FLAT, delayed_families=C,
                   normalization_basis=FS_NORM_MG, convention=FS_CONVENTION,
                   spec={'path': str(run / spec_name), 'sha256': spec_sha})
    else:
        man.update(phase='TFM-B P2', kind='fixed-source check',
                   kernel_adequacy={'convention': FS_CONVENTION})
    e = MGExport(out, 'mg_fs' if kind == 'mg' else 'tfmb_fs', arrays, npz_name, run)
    write_json(e.manifest, man)
    return e


# ------------------------------------------------- canonical arrays (MG eigen)

CANON_MESH = {   # canonical field -> (producer key stem, axes)
    'nu_fission_mom': ('nu_fission_mom', ('moment', 'dest', 'born')),
    'prompt_nu_fission_mom': ('prompt_nu_fission_mom', ('moment', 'dest', 'born')),
    'delayed_nu_fission_mom': ('delayed_nu_fission_mom', ('moment', 'dest', 'born', 'family')),
    'nu_fission_tl': ('nu_fission_tl', ('dest', 'born')),
    'absorption': ('absorption', ('dest', 'born')),
    'inverse_velocity': ('inverse_velocity', ('dest',)),
    'birth_fraction': ('birth_fraction', ('dest',)),
    'mesh_dims': ('mesh_dims', ('xyz',)),
    'mesh_lower_left': ('mesh_lower_left', ('xyz',)),
    'mesh_upper_right': ('mesh_upper_right', ('xyz',)),
    'bt_nu_fission': ('bt_nu_fission', ('born_type', 'dest', 'born')),
    'bt_prompt_nu_fission': ('bt_prompt_nu_fission', ('born_type', 'dest', 'born')),
    'bt_delayed_nu_fission': ('bt_delayed_nu_fission', ('born_type', 'dest', 'born', 'family')),
    'bt_birth_fraction': ('bt_birth_fraction', ('born_type', 'dest')),
    'bt_transfer_nu_fission': ('bt_transfer_nu_fission', ('born_type', 'dest', 'born')),
    'bt_column_status': ('bt_column_status', ('born_type', 'born')),
    'bt_column_rel_error': ('bt_column_rel_error', ('born_type', 'born')),
    'bt_absorption_mom': ('bt_absorption_mom', ('born_type', 'moment', 'dest', 'born')),
}
CANON_GLOBAL = {'delayed_nu_fission_global': ('delayed_nu_fission_global', ('family',)),
                'decay_rate': ('decay_rate', ('family',)),
                'decay_constant': ('decay_constant_per_s', ('family',)),
                'k_combined': ('k_combined', ())}


def _key_of(f):
    return f.key(f.stats[0])


@pytest.mark.parametrize('C', [1, 3])
def test_mg_eigen_reads_into_canonical_arrays_with_c_families(tmp_path, C):
    """A synthetic MG eigenvalue export with C delayed families and the
    config mesh keys X3 and Q4 opens with no refusal or warning and a
    verified chain; its canonical fields cover the npz exactly with the
    '<key>_' prefixes; the family axis has C positions (coordinates 1..C),
    born_type C + 1 (0..C); values on the reader's coordinates equal the
    model; family order is checked for C = 3 and recorded as not applicable
    for C = 1; the export is a kinetics source and builds an operator with C
    families on each config mesh."""
    e = make_mg_eigen(tmp_path, C=C)
    ds = tfm.open_artifact(e.root)
    rec = ds.checks
    assert not rec.refused and not rec.warnings, rec.to_dict()
    assert ds.provenance['chain_verified'] is True
    assert ds.n_families == C and ds.describe()['n_families'] == C
    assert list(ds.axis('family').coords) == list(range(1, C + 1))
    assert list(ds.axis('born_type').coords) == list(range(C + 1))
    assert list(ds.axis('moment').coords) == [0, 1, 2]
    assert set(ds.meshes) == {'X3', 'Q4'} and ds.meshes['Q4'].dims == (2, 2, 1)
    want = {}
    for mk in ('X3', 'Q4'):
        for name, (stem, axes) in CANON_MESH.items():
            f = ds.field(name, mk)
            assert f.dims == axes and _key_of(f) in (f'{mk}_{stem}_mean', f'{mk}_{stem}')
            want[(name, mk)] = _key_of(f)
    for name, (stem, axes) in CANON_GLOBAL.items():
        f = ds.field(name, None)
        assert f.dims == axes
        want[(name, None)] = _key_of(f)
    keys = {k for f in ds.field_list() for _, k in f.keys}
    assert keys == set(e.arrays)
    for (name, mk), key in want.items():
        got = ds.load(name, mk)
        assert got.shape == e.arrays[key].shape and np.array_equal(got, e.arrays[key]), key
    assert ds.load('bt_delayed_nu_fission', 'X3').shape == (C + 1, 3, 3, C)
    assert ds.load('delayed_nu_fission_mom', 'Q4').shape == (3, 4, 4, C)
    for mk in ('X3', 'Q4'):
        M = MGModel(mk, C)
        t = ds.axis('born_type').coords
        d = ds.meshes[mk].axis('dest').coords
        b = ds.meshes[mk].axis('born').coords
        f = ds.axis('family').coords
        assert np.array_equal(ds.load('bt_delayed_nu_fission', mk), evaluate(M.bt_de, t, d, b, f))
        assert np.array_equal(ds.load('bt_nu_fission', mk), evaluate(M.bt_nu, t, d, b))
    dc = rec.checks['derived_consistency']['values']
    if C == 1:
        assert 'not applicable' in dc['family_order']['note']
    else:
        fo = dc['family_order']
        assert fo['decay_constant']['strictly_increasing'] is True
        assert {k for k in fo if k != 'decay_constant'} == {
            'X3.delayed_nu_fission_mom', 'Q4.delayed_nu_fission_mom',
            'X3.bt_delayed_nu_fission', 'Q4.bt_delayed_nu_fission'}
        assert all(v['spread'] <= 1e-12 for k, v in fo.items() if k != 'decay_constant')
    tfm.require_kinetics(ds)
    for mk in ('X3', 'Q4'):
        op = tfm.build_operator(ds, mk)
        assert op.n_families == C and op.mesh_key == mk and op.n_bins == ds.meshes[mk].n_bins


def test_mg_eigen_h5_copy_and_replica_set(tmp_path):
    """The h5 copy of an MG export equals the npz key by key (compare_h5);
    two seeds form a valid replica set; one seed twice does not."""
    pytest.importorskip('h5py')
    a = make_mg_eigen(tmp_path, C=3, seed=1, h5=True)
    b = make_mg_eigen(tmp_path, C=3, seed=2)
    da = tfm.open_artifact(a.root, compare_h5=True)
    assert da.checks.status('npz_equals_h5') == 'pass'
    db = tfm.open_artifact(b.root)
    tfm.check_replicas([da, db])
    c = make_mg_eigen(tmp_path, C=3, seed=2, name='copy_seed2')
    with pytest.raises(tfm.TFMDataError, match='seeds not distinct'):
        tfm.check_replicas([db, tfm.open_artifact(c.root)])


@pytest.mark.parametrize('C', [1, 2])
def test_mg_fixed_source_kernel_reads_on_its_mesh_key(tmp_path, C):
    """A synthetic MG fixed-source kernel on config mesh X3 opens with no
    refusal or warning (chain through tfm_c_mg_spec.json); its fields live
    on mesh X3 (from mesh_key), its family count is the manifest's, and the
    kernel-sum limit recorded is max(1e-12, 4 n 2^-53), n = particles per
    batch x Sigma_t/Sigma_a."""
    e = make_fs(tmp_path, key='X3', C=C)
    ds = tfm.open_artifact(e.root)
    assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
    assert ds.provenance['chain_verified'] is True
    assert set(ds.meshes) == {'X3'} and ds.n_families == C
    assert ds.load('nu_fission_time', 'X3').shape == (3, 3, EDGES_A.size - 1)
    assert ds.load('nu_fission_mom', 'X3').shape == (3, 3, 3)
    assert ds.has('mesh_lower_left', 'X3') and not ds.has('nu_fission_time', 'A')
    kc = ds.checks.checks['kernel_containment']
    n = 10000 * ST0 / SA0
    limit = 4.0 * n * 2.0 ** -53
    assert kc['status'] == 'pass'
    assert kc['limits']['sum_A_vs_M0_rel'] == pytest.approx(limit, rel=1e-12)
    assert kc['values']['mg_sum_roundoff']['scores_per_batch_global'] == pytest.approx(n, rel=1e-12)
    assert kc['values']['per_element_edges_A']['sum_A_vs_M0_max_rel'] == 0.0
    assert kc['values']['global_edges_B']['sum_A_vs_M0_max_rel'] == 0.0
    tb = make_fs(tmp_path, kind='tfmb_fs', key='X3', C=C)
    kb = tfm.open_artifact(tb.root)
    assert not kb.checks.refused
    assert kb.checks.checks['kernel_containment']['limits']['sum_A_vs_M0_rel'] == 1e-12
    assert 'mg_sum_roundoff' not in kb.checks.checks['kernel_containment']['values']


# ------------------------------------------------------------- refusals

def _rename_mesh_everywhere(old, new):
    """Rename a mesh key consistently (manifest meshes and born_type, spec,
    npz prefixes), so only the mesh-key rule can object."""
    def fn(e):
        a = load_npz(e.npz)
        a = {(new + k[len(old):] if k.startswith(old + '_') else k): v for k, v in a.items()}
        np.savez(e.npz, **a)
        sha = sha256(e.npz)

        def man(m):
            m['meshes'] = {(new if k == old else k): dict(v, key=new if k == old else k,
                                                          prefix=f'{new}_' if k == old
                                                          else v['prefix'])
                           for k, v in m['meshes'].items()}
            m['born_type'] = {(new if k == old else k): v for k, v in m['born_type'].items()}
            m['artifacts_sha256'][e.npz.name] = sha
            m['statepoint_mapping_check']['max_abs_diff'] = _mapping(a)
        e.edit(man)
        e.edit_spec(lambda s: s.update(meshes={(new if k == old else k): v
                                               for k, v in s['meshes'].items()}))
    return fn


def _family_reversed(where):
    """C = 3: the family axis reversed in the mesh arrays only ('mesh'), or
    everywhere ('everywhere': mesh, born-type axis, global vectors), with
    the born-type derived arrays rebuilt, so only a family-order rule sees
    it."""
    perm = [2, 1, 0]

    def fn(a):
        for k in list(a):
            if k.endswith(('delayed_nu_fission_mom_mean', 'delayed_nu_fission_mom_std',
                           'bt_delayed_nu_fission_mean', 'bt_delayed_nu_fission_std')):
                a[k] = np.take(a[k], perm, axis=-1)
        if where == 'everywhere':
            for k in ('delayed_nu_fission_global_mean', 'delayed_nu_fission_global_std',
                      'decay_rate_mean', 'decay_rate_std', 'decay_constant_per_s'):
                a[k] = np.take(a[k], perm, axis=0)
            tperm = [0] + [1 + i for i in perm]
            for k in list(a):
                if '_bt_' in k and not k.endswith(('birth_fraction', 'transfer_nu_fission',
                                                   'column_status', 'column_rel_error')):
                    a[k] = np.take(a[k], tperm, axis=0)
        _rebuild_derived(a, ('X3', 'Q4'))
    return fn


LA, FX, PC, DC, KC, BT = ('layout', 'fixed_strings', 'provenance_chain', 'derived_consistency',
                          'kernel_containment', 'born_type_consistency')

MG_REFUSALS = [
    # (id, producer, C, mutate(e), expected refusals (exact set, or None: contains LA), match)
    ('families_0', 'eig', 1, lambda e: e.edit(lambda m: m.update(delayed_families=0)), {LA},
     'delayed_families 0'),
    ('families_9', 'eig', 1, lambda e: e.edit(lambda m: m.update(delayed_families=9)), {LA},
     'not an integer 1..8'),
    ('families_bool', 'eig', 1, lambda e: e.edit(lambda m: m.update(delayed_families=True)),
     {LA}, 'delayed_families True'),
    ('families_str', 'eig', 1, lambda e: e.edit(lambda m: m.update(delayed_families='1')), {LA},
     "delayed_families '1'"),
    ('families_missing', 'eig', 1, lambda e: e.edit(lambda m: m.pop('delayed_families')), {LA},
     'delayed_families None'),
    ('families_mismatch', 'eig', 3, lambda e: e.edit(lambda m: m.update(delayed_families=2)),
     {LA}, 'expected'),
    ('mesh_A', 'eig', 1, _rename_mesh_everywhere('X3', 'A'), None, 'TFM-B mesh name'),
    ('mesh_R1', 'eig', 1, _rename_mesh_everywhere('X3', 'R1'), None, 'TFM-B mesh name'),
    ('mesh_R2', 'eig', 1, _rename_mesh_everywhere('X3', 'R2'), None, 'TFM-B mesh name'),
    ('mesh_lower', 'eig', 1, _rename_mesh_everywhere('X3', 'x3'), None, 'does not match'),
    ('mesh_long', 'eig', 1, _rename_mesh_everywhere('X3', 'X12345678'), None, 'does not match'),
    ('mesh_digit', 'eig', 1, _rename_mesh_everywhere('X3', '3X'), None, 'does not match'),
    ('born_type_meshes', 'eig', 1, lambda e: e.edit(lambda m: m['born_type'].pop('Q4')), {LA},
     'born_type meshes'),
    ('prefix', 'eig', 1, lambda e: e.edit(lambda m: m['meshes']['X3'].update(prefix='X3')),
     {FX}, 'meshes.X3.prefix'),
    ('ifp', 'eig', 1, lambda e: e.edit(lambda m: m.update(ifp='IFP tallied')), {FX}, 'ifp'),
    ('orientation', 'eig', 1, lambda e: e.edit(
        lambda m: m['orientation'].update(born_type='0 = prompt-born, 1..6 = delayed')),
     {FX}, 'orientation'),
    ('units', 'eig', 1, lambda e: e.edit(lambda m: m['units'].pop('bt_*')), {FX}, 'units'),
    ('normalization', 'eig', 1, lambda e: e.edit(
        lambda m: m.update(normalization_basis='per birth')), {FX}, 'normalization_basis'),
    ('run_tool', 'eig', 1, lambda e: _relink_run_info(e, tool='tfm_b run'), {PC},
     "is not 'tfm_c mg-run'"),
    ('spec_mesh', 'eig', 1, lambda e: e.edit_spec(
        lambda s: s['meshes']['Q4'].update(dims=[4, 1, 1])), {PC}, 'mesh Q4 differs'),
    ('family_mesh_only', 'eig', 3, lambda e: e.rewrite(_family_reversed('mesh')), {DC},
     'family axis permuted'),
    ('family_everywhere', 'eig', 3, lambda e: e.rewrite(_family_reversed('everywhere')), {DC},
     'not strictly increasing'),
    ('bt_sum', 'eig', 3, lambda e: e.rewrite(lambda a: a['Q4_bt_nu_fission_mean'].__setitem__(
        (1, 1, 1), a['Q4_bt_nu_fission_mean'][1, 1, 1] * 1.01) or _rebuild_derived(a, ('Q4',))),
     {BT}, 'sum over born type of nu'),
    ('fs_mesh_key_missing', 'fs', 1, lambda e: e.edit(lambda m: m.pop('mesh_key')), {LA},
     'mesh_key None'),
    ('fs_mesh_key_other', 'fs', 1, lambda e: e.edit(lambda m: m.update(mesh_key='Q4')), {LA},
     "mesh_key 'Q4'"),
    ('fs_two_meshes', 'fs', 1, lambda e: e.edit(
        lambda m: m['meshes'].update(Q4=dict(m['meshes']['X3'], key='Q4'))), {LA},
     'is not the one declared mesh'),
    ('fs_mesh_A', 'fs', 1, lambda e: e.edit(lambda m: m.update(
        mesh_key='A', meshes={'A': m['meshes']['X3']})), {LA}, 'TFM-B mesh name'),
    ('fs_no_batch_size', 'fs', 1, lambda e: e.edit(
        lambda m: m['statepoint_metadata'].pop('n_particles')), {KC}, 'n_particles'),
    ('fs_sigma_a_zero', 'fs', 1, lambda e: e.edit(
        lambda m: m['constants'].update(sigma_a=0.0)), {KC}, 'roundoff limit'),
    ('fs_sigma_t_bool', 'fs', 1, lambda e: e.edit(
        lambda m: m['constants'].update(sigma_t=True)), {KC}, 'roundoff limit'),
    ('fs_spec_kind', 'fs', 1, lambda e: e.edit_spec(lambda s: s.update(kind='eigenvalue')),
     {PC}, 'not a fixed-source run'),
    ('fs_normalization', 'fs', 1, lambda e: e.edit(
        lambda m: m.update(normalization_basis=NORM_B)), {FX}, 'normalization_basis'),
    ('fs_convention', 'fs', 1, lambda e: e.edit(lambda m: m.pop('convention')), {FX},
     'convention missing'),
    ('fs_run_tool', 'fs', 1, lambda e: _relink_run_info(e, tool='tfm_b run'), {PC},
     "is not 'tfm_c mg-run'"),
]


def _relink_run_info(e, **upd):
    path = e.run_dir / 'run_info.json'
    ri = json.loads(path.read_text())
    ri.update(upd)
    sha = write_json(path, ri)
    e.edit(lambda m: m['run_info'].update(sha256=sha))


@pytest.mark.parametrize('cid,producer,C,mutate,expect,match', MG_REFUSALS,
                         ids=[c[0] for c in MG_REFUSALS])
def test_mg_refusals(tmp_path, cid, producer, C, mutate, expect, match):
    """Each MG-specific defect is refused (TFMDataError) by the check that
    owns it, with every check still reported."""
    e = make_mg_eigen(tmp_path, C=C) if producer == 'eig' else make_fs(tmp_path, C=C)
    mutate(e)
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    rec = exc.value.record
    assert list(rec.checks) == list(tfm.CHECK_ORDER)
    if expect is None:
        assert LA in rec.refusals, rec.refusals
        assert match in rec.checks[LA]['detail'], rec.checks[LA]['detail']
    else:
        assert set(rec.refusals) == expect, rec.to_dict()['checks']
    assert match in str(exc.value), str(exc.value)


def test_mg_missing_run_spec_is_a_warning_not_a_refusal(tmp_path):
    """The MG kernel's run spec (tfm_c_mg_spec.json next to run_info) missing:
    the chain is unverified (warning), not refused."""
    e = make_fs(tmp_path)
    (e.run_dir / 'tfm_c_mg_spec.json').unlink()
    ds = tfm.open_artifact(e.root)
    assert ds.checks.warnings == ['provenance_chain'] and not ds.checks.refused
    assert ds.provenance['chain_verified'] is False


# ------------------------------- NaN k_combined_std (OpenMC MG, readers.NAN_ALLOWED)
# OpenMC's combined k std is NaN on one-group MG reflective-box replicas (a
# singular three-estimator covariance); tools/tfm_c.py writes it to the npz as
# NaN and to the manifest as JSON null. The validator accepts exactly that, as
# a 'values' warning, for the MG eigenvalue producer's k_combined_std only.

K_STD_RECORD = 'statepoint_metadata.k_combined.1'
K_STD_NOTE = f'k_combined_std: NaN accepted (manifest {K_STD_RECORD} = null): '
_SAME = object()


def _k_std_accepted(n_nan=1):
    return {'k_combined_std': {'n_nan': n_nan, 'manifest_record': K_STD_RECORD,
                               'reason': readers.TFM_C_MG_K_STD_NAN}}


def _put_h5(e, arrays):
    """Overwrite datasets of the export's h5 copy and re-link its sha256."""
    h5py = pytest.importorskip('h5py')
    with h5py.File(e.h5, 'r+') as f:
        for k, v in arrays.items():
            del f[k]
            f.create_dataset(k, data=v)
    sha = sha256(e.h5)
    e.edit(lambda m: m['artifacts_sha256'].update({e.h5.name: sha}))


def _k_record(value):
    """Manifest edit: statepoint_metadata.k_combined = [mean, value]."""
    return lambda m: m['statepoint_metadata'].update(k_combined=[KEFF[0], value])


def _set_k_std(e, value, record, h5=_SAME):
    """k_combined_std := value in the npz (and in the h5 copy, if any: the
    same value unless h5 is given); the manifest record is set by
    ``record`` (a manifest edit, or the value of k_combined[1])."""
    e.rewrite(lambda a: a.update(k_combined_std=np.float64(value)))
    e.edit(record if callable(record) else _k_record(record))
    if e.h5 is not None:
        _put_h5(e, {'k_combined_std': np.float64(value if h5 is _SAME else h5)})


def test_nan_allowance_registry_is_the_mg_eigen_k_std_and_the_dc_merge_global_std():
    """readers.NAN_ALLOWED holds two entries. (1) The MG eigenvalue export's
    k_combined_std, judged against statepoint_metadata.k_combined[1], with
    the registry reason (one-group MG reflective box, zero batch variance of
    the absorption estimator, openmc_get_keff). (2) The MSRE delayed-column
    kernel's nu_fission_global_std, judged against the manifest's
    merge.nu_fission_global_std (null in a merged kernel), with the reason
    that the merge does not recompute it (correlated columns). No other
    producer (TFM-A, TFM-B P2/P3 eigenvalue, the fixed-source kernels) and no
    other key (renamed from ..._is_the_mg_eigen_k_std_only)."""
    dc_key = readers.TFM_MSRE_DELAYED_COLUMNS.key
    assert dc_key != MG_EIGEN_KEY
    assert readers.NAN_ALLOWED == {
        MG_EIGEN_KEY: {'k_combined_std': (
            ('statepoint_metadata', 'k_combined', 1), readers.TFM_C_MG_K_STD_NAN)},
        dc_key: {'nu_fission_global_std': (
            ('merge', 'nu_fission_global_std'), readers.TFM_MSRE_DC_GLOBAL_STD_NAN)}}
    reason = readers.TFM_C_MG_K_STD_NAN
    for phrase in ('one-group MG', 'reflective box', 'zero batch variance', 'openmc_get_keff',
                   'NaN std here is roundoff of a zero'):
        assert phrase in reason, phrase
    dc_reason = readers.TFM_MSRE_DC_GLOBAL_STD_NAN
    for phrase in ('merged delayed-column kernel', 'not available', 'correlated',
                   'Rerun the kernel'):
        assert phrase in dc_reason, phrase
    assert [k for k in tfm.PRODUCERS if k in readers.NAN_ALLOWED] == [MG_EIGEN_KEY, dc_key]


@pytest.mark.parametrize('C', [1, 3])
def test_mg_nan_k_std_with_a_null_record_is_a_values_warning(tmp_path, C):
    """A NaN k_combined_std whose manifest record is null (what tools/tfm_c.py
    writes) opens: no refusal, exactly one warning ('values', non-refusing)
    whose detail is the fixed note plus the registry reason, and
    values.nan_accepted names the key, the NaN count, the manifest record and
    the reason; the h5 copy holding the same NaN compares equal (npz_equals_h5
    passes, max_abs_diff 0); the chain stays verified; the NaN loads; the
    export is a kinetics source, builds an operator and forms a replica set
    with a finite-std replica."""
    pytest.importorskip('h5py')
    e = make_mg_eigen(tmp_path, C=C, h5=True)
    _set_k_std(e, math.nan, None)
    ds = tfm.open_artifact(e.root, compare_h5=True)
    rec = ds.checks
    assert rec.refusals == [] and rec.warnings == ['values'], rec.to_dict()
    v = rec.checks['values']
    assert v['status'] == 'warn' and v['refusal'] is False
    assert v['detail'] == K_STD_NOTE + readers.TFM_C_MG_K_STD_NAN
    assert v['values']['nan_accepted'] == _k_std_accepted()
    assert 'nonfinite_keys' not in v['values'] and 'nan_allowance_not_met' not in v['values']
    assert v['values']['n_arrays'] == len(e.arrays)
    h = rec.checks['npz_equals_h5']
    assert h['status'] == 'pass' and h['values']['differing_keys'] == []
    assert h['values']['max_abs_diff'] == 0.0
    assert ds.provenance['chain_verified'] is True
    assert math.isnan(float(ds.load('k_combined', None, 'std')))
    assert math.isnan(float(ds.load('k_combined', None, 'std', source='h5')))
    assert float(ds.load('k_combined', None)) == KEFF[0]
    tfm.require_kinetics(ds)
    assert tfm.build_operator(ds, 'X3').n_families == C
    other = tfm.open_artifact(make_mg_eigen(tmp_path, C=C, seed=2).root)
    assert not other.checks.warnings
    assert not tfm.check_replicas([ds, other]).refused


def _not_met(why):
    return {'k_combined_std': f'manifest {K_STD_RECORD}: {why}'}


NAN_RECORD_REFUSALS = [
    # (id, manifest record or edit, refusals, why the allowance is not met)
    ('finite_record', KEFF[1], {'values'}, f'{KEFF[1]!r} differs from the npz value'),
    ('zero_record', 0.0, {'values'}, '0.0 differs from the npz value'),
    ('list_record', [None], {'values'}, '[None] differs from the npz value'),
    ('short_list', lambda m: m['statepoint_metadata'].update(k_combined=[KEFF[0]]), {'values'},
     'missing'),
    ('k_record_null', lambda m: m['statepoint_metadata'].update(k_combined=None),
     {'values', DC}, 'missing'),
    ('k_record_absent', lambda m: m['statepoint_metadata'].pop('k_combined'), {'values', DC},
     'missing'),
    ('dict_record', {'std': None}, {'values'}, "{'std': None} is not numeric"),
    ('text_record', 'undefined', {'values'}, "'undefined' is not numeric"),
]


@pytest.mark.parametrize('cid,record,expect,why', NAN_RECORD_REFUSALS,
                         ids=[c[0] for c in NAN_RECORD_REFUSALS])
def test_mg_nan_k_std_without_a_null_record_is_refused(tmp_path, cid, record, expect, why):
    """A NaN k_combined_std is refused ('values': non-finite) unless the
    manifest records null at statepoint_metadata.k_combined[1]: a finite
    record (the exporter's own std, or 0), a list, a short list, a null or
    absent k_combined (derived_consistency then refuses the mean too), a
    non-numeric record. values.nan_allowance_not_met says why; nothing is
    recorded as accepted."""
    e = make_mg_eigen(tmp_path, C=1)
    _set_k_std(e, math.nan, record)
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    rec = exc.value.record
    assert set(rec.refusals) == expect, rec.to_dict()['checks']
    v = rec.checks['values']
    assert v['detail'] == 'k_combined_std: non-finite values'
    assert v['values']['nonfinite_keys'] == ['k_combined_std']
    assert v['values']['nan_allowance_not_met'] == _not_met(why)
    assert 'nan_accepted' not in v['values']


@pytest.mark.parametrize('value', [math.inf, -math.inf])
def test_mg_infinite_k_std_is_refused_even_with_a_null_record(tmp_path, value):
    """+-inf in k_combined_std is refused although the exporter would also
    write it as null (tools/tfm_b._finite maps every non-finite float to
    None): only NaN is allowed."""
    e = make_mg_eigen(tmp_path, C=1)
    _set_k_std(e, value, None)
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    rec = exc.value.record
    assert rec.refusals == ['values'], rec.to_dict()['checks']
    v = rec.checks['values']
    assert v['detail'] == 'k_combined_std: non-finite values'
    assert v['values']['nonfinite_keys'] == ['k_combined_std']
    assert 'nan_accepted' not in v['values'] and 'nan_allowance_not_met' not in v['values']


def _nan_at(key, index):
    def fn(a):
        x = np.array(a[key], dtype=float)
        x[index] = np.nan
        a[key] = x
    return fn


OTHER_NAN_KEYS = [('k_combined_mean', ()), ('decay_rate_std', (1,)),
                  ('delayed_nu_fission_global_mean', (0,)), ('decay_constant_per_s', (2,)),
                  ('X3_nu_fission_mom_std', (1, 2, 0)), ('Q4_absorption_mean', (3, 1)),
                  ('X3_bt_column_rel_error', (0, 1)), ('Q4_inverse_velocity_std', (2,)),
                  ('X3_bt_delayed_nu_fission_std', (1, 0, 2, 2))]


@pytest.mark.parametrize('with_k_std_nan', [False, True], ids=['k_std_finite', 'k_std_nan'])
@pytest.mark.parametrize('key,index', OTHER_NAN_KEYS, ids=[k for k, _ in OTHER_NAN_KEYS])
def test_mg_nan_in_any_other_key_is_refused(tmp_path, key, index, with_k_std_nan):
    """A NaN in any MG eigenvalue key other than k_combined_std (the mean
    k_combined_mean, a global std or mean, a derived array, a mesh tally
    mean or std, a born-type array) is refused by 'values' even with the
    k std record null; an accepted NaN k_combined_std next to it is still
    recorded as accepted and does not hide the refusal."""
    e = make_mg_eigen(tmp_path, C=3)
    _set_k_std(e, math.nan if with_k_std_nan else KEFF[1], None)
    e.rewrite(_nan_at(key, index))
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    rec = exc.value.record
    assert 'values' in rec.refusals, rec.to_dict()['checks']
    v = rec.checks['values']
    assert v['values']['nonfinite_keys'] == [key]
    assert 'nan_allowance_not_met' not in v['values']
    if with_k_std_nan:
        assert v['values']['nan_accepted'] == _k_std_accepted()
        note = K_STD_NOTE + readers.TFM_C_MG_K_STD_NAN
        assert v['detail'] in (f'{note}; {key}: non-finite values',
                               f'{key}: non-finite values; {note}'), v['detail']
    else:
        assert 'nan_accepted' not in v['values']
        assert v['detail'] == f'{key}: non-finite values'


@pytest.mark.parametrize('key,index', [('A_std', (0, 0, 1)), ('hist_B_mean', (2,)),
                                       ('global_moments_std', (0,))])
def test_mg_fixed_source_kernel_nan_is_refused(tmp_path, key, index):
    """The MG fixed-source kernel has no NaN allowance: a NaN in any key is
    refused ('values')."""
    e = make_fs(tmp_path, key='X3', C=1)
    e.rewrite(_nan_at(key, index))
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    v = exc.value.record.checks['values']
    assert v['status'] == 'fail' and v['values']['nonfinite_keys'] == [key]
    assert 'nan_accepted' not in v['values'] and 'nan_allowance_not_met' not in v['values']


def _p1():
    """tests/test_tfm_c_p1.py (its synthetic TFM-B exporters), imported by path."""
    spec = importlib.util.spec_from_file_location('test_tfm_c_p1_for_tfm_c_p6',
                                                  ROOT / 'tests' / 'test_tfm_c_p1.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('kind', ['p2', 'p3'])
def test_tfmb_nan_k_std_is_refused_with_a_null_record(tmp_path, kind):
    """TFM-B P2/P3 eigenvalue exports keep the old rule: a NaN k_combined_std
    with a null manifest record is refused ('values' only), no allowance
    looked up."""
    p1 = _p1()
    e = p1.make_eigen(tmp_path, kind)
    assert tfm.open_artifact(e.root).checks.warnings == []
    e.rewrite(lambda a: a.update(k_combined_std=np.float64(math.nan)))
    e.edit(lambda m: m['statepoint_metadata'].update(k_combined=[p1.KEFF[0], None]))
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root)
    rec = exc.value.record
    assert rec.refusals == ['values'], rec.to_dict()['checks']
    v = rec.checks['values']
    assert v['detail'] == 'k_combined_std: non-finite values'
    assert v['values']['nonfinite_keys'] == ['k_combined_std']
    assert 'nan_accepted' not in v['values'] and 'nan_allowance_not_met' not in v['values']


ARRAY_NAN_CASES = [
    # (id, npz decay_rate_std from r = the written std, manifest record, outcome)
    ('one_nan', lambda r: [np.nan, r[1], r[2]], lambda r: [None, r[1], r[2]], ('ok', 1)),
    ('two_nan', lambda r: [np.nan, r[1], np.nan], lambda r: [None, r[1], None], ('ok', 2)),
    ('all_nan', lambda r: [np.nan] * 3, lambda r: [None] * 3, ('ok', 3)),
    ('nan_moved', lambda r: [np.nan, r[1], r[2]], lambda r: [r[0], None, r[2]],
     ('not_met', 'differs from the npz value')),
    ('other_value', lambda r: [np.nan, r[1], r[2]], lambda r: [None, 2 * r[1], r[2]],
     ('not_met', 'differs from the npz value')),
    ('short_record', lambda r: [np.nan, r[1], r[2]], lambda r: [None, r[1]],
     ('not_met', 'differs from the npz value')),
    ('scalar_record', lambda r: [np.nan, r[1], r[2]], lambda r: None,
     ('not_met', 'differs from the npz value')),
    ('plus_inf', lambda r: [np.nan, np.inf, r[2]], lambda r: [None, None, r[2]],
     ('not_met', 'the npz value holds +-inf (only NaN is allowed)')),
    ('minus_inf', lambda r: [np.nan, -np.inf, r[2]], lambda r: [None, None, r[2]],
     ('not_met', 'the npz value holds +-inf (only NaN is allowed)')),
    ('negative_rest', lambda r: [np.nan, -r[1], r[2]], lambda r: [None, -r[1], r[2]],
     ('rest_refused', 'decay_rate_std: negative std')),
]


@pytest.mark.parametrize('cid,npz,record,outcome', ARRAY_NAN_CASES,
                         ids=[c[0] for c in ARRAY_NAN_CASES])
def test_nan_allowance_mechanism_on_an_array_key(tmp_path, monkeypatch, cid, npz, record,
                                                 outcome):
    """The allowance mechanism on an array key (a registry entry added here
    for decay_rate_std, C = 3, record at manifest 'nan_test_record'): NaN
    accepted only where the record is null position by position and every
    other element equals the record (shape included), never with +-inf
    beside it; the non-NaN elements still get the ordinary rules (a negative
    std beside an accepted NaN is refused, the NaN still recorded)."""
    reason = 'test reason (array key)'
    monkeypatch.setitem(readers.NAN_ALLOWED[MG_EIGEN_KEY], 'decay_rate_std',
                        (('nan_test_record',), reason))
    e = make_mg_eigen(tmp_path, C=3)
    r = [float(x) for x in e.arrays['decay_rate_std']]
    e.rewrite(lambda a: a.update(decay_rate_std=np.array(npz(r), dtype=float)))
    e.edit(lambda m: m.update(nan_test_record=record(r)))
    rec = tfm.open_artifact(e.root, strict=False).checks
    v = rec.checks['values']
    kind, what = outcome
    if kind == 'ok':
        assert rec.refusals == [] and rec.warnings == ['values'], rec.to_dict()['checks']
        assert v['detail'] == ('decay_rate_std: NaN accepted (manifest nan_test_record = '
                               f'null): {reason}')
        assert v['values']['nan_accepted'] == {'decay_rate_std': {
            'n_nan': what, 'manifest_record': 'nan_test_record', 'reason': reason}}
    elif kind == 'not_met':
        assert rec.refusals == ['values'], rec.to_dict()['checks']
        assert v['detail'] == 'decay_rate_std: non-finite values'
        why = what if what.startswith('the npz') else f'{record(r)!r} {what}'
        assert v['values']['nan_allowance_not_met'] == {
            'decay_rate_std': f'manifest nan_test_record: {why}'}
        assert 'nan_accepted' not in v['values']
    else:
        assert rec.refusals == ['values'], rec.to_dict()['checks']
        assert v['values']['nan_accepted']['decay_rate_std']['n_nan'] == 1
        assert v['values']['negative_std_keys'] == ['decay_rate_std']
        assert what in v['detail'] and 'decay_rate_std: NaN accepted' in v['detail']


@pytest.mark.parametrize('record', ['nan', 'NaN'])
def test_mg_nan_k_std_string_record_is_not_null(tmp_path, record):
    """A manifest record that is the string 'nan' is not the JSON null the
    exporter writes for a non-finite value: refused like any other
    non-null record (REV-33c6a26-01, fixed in TASK-20261011-01 H2, B51: a
    strict xfail until then)."""
    e = make_mg_eigen(tmp_path, C=1)
    _set_k_std(e, math.nan, record)
    rec = tfm.open_artifact(e.root, strict=False).checks
    assert rec.refusals == ['values'], rec.to_dict()['checks']


# --------------------------------------------------- npz == h5 with NaN values

def _with(key, index, value):
    def fn(a):
        x = np.array(a[key])
        x[index] = value
        a[key] = x
    return fn


H5_NAN_CASES = [
    # (id, npz edit, h5 edit (_SAME: the npz edit), k std record, refusals, warnings,
    #  differing keys, max_abs_diff (None: computed here))
    ('k_std_nan_both', _with('k_combined_std', (), np.nan), _SAME, None, [], ['values'], [],
     0.0),
    ('k_std_nan_npz_only', _with('k_combined_std', (), np.nan),
     _with('k_combined_std', (), KEFF[1]), None, ['npz_equals_h5'], ['values'],
     ['k_combined_std'], 'inf'),
    ('k_std_nan_h5_only', None, _with('k_combined_std', (), np.nan), KEFF[1],
     ['npz_equals_h5'], [], ['k_combined_std'], 'inf'),
    ('other_nan_both', _with('X3_absorption_std', (1, 2), np.nan), _SAME, KEFF[1], ['values'],
     [], [], 0.0),
    ('other_nan_moved', _with('X3_absorption_std', (1, 2), np.nan),
     _with('X3_absorption_std', (0, 1), np.nan), KEFF[1], ['values', 'npz_equals_h5'], [],
     ['X3_absorption_std'], 'inf'),
    ('finite_difference', None, _with('X3_absorption_mean', (1, 2), 0.3), KEFF[1],
     ['npz_equals_h5'], [], ['X3_absorption_mean'], None),
    ('int_difference', None, _with('Q4_mesh_dims', (0,), 5), KEFF[1], ['npz_equals_h5'], [],
     ['Q4_mesh_dims'], 3.0),
]


@pytest.mark.parametrize('cid,npz_fn,h5_fn,record,refusals,warnings,differing,mad', H5_NAN_CASES,
                         ids=[c[0] for c in H5_NAN_CASES])
def test_npz_equals_h5_nan_equality(tmp_path, cid, npz_fn, h5_fn, record, refusals, warnings,
                                    differing, mad):
    """npz_equals_h5 counts NaN equal to NaN at the same position (any key;
    whether a NaN is allowed is the 'values' check's business), and NaN
    against a number (either file), or NaN at another position, as a
    difference of inf (recorded 'inf'); finite differences keep the plain
    max |h5 - npz| (float and int keys)."""
    pytest.importorskip('h5py')
    e = make_mg_eigen(tmp_path, C=1, h5=True)
    if npz_fn is not None:
        e.rewrite(npz_fn)
    e.edit(_k_record(record))
    h5_arrays = dict(e.arrays)              # the npz as written (edit included)
    if h5_fn is not _SAME and h5_fn is not None:
        h5_fn(h5_arrays)
    _put_h5(e, h5_arrays)
    rec = tfm.open_artifact(e.root, compare_h5=True, strict=False).checks
    assert rec.refusals == refusals and rec.warnings == warnings, rec.to_dict()['checks']
    h = rec.checks['npz_equals_h5']['values']
    assert h['differing_keys'] == differing and h['missing_in_h5'] == []
    if mad is None:
        k = differing[0]
        mad = float(np.max(np.abs(h5_arrays[k].astype(float) - e.arrays[k].astype(float))))
        assert 0.0 < mad < math.inf
    assert h['max_abs_diff'] == mad


def test_validate_max_abs_diff_nan_rules():
    """validate._max_abs_diff (the npz_equals_h5 difference): NaN against NaN
    0, NaN against a number inf (either side), equal infinities 0, opposite
    or one-sided infinities inf, empty arrays 0, finite data the plain
    max |a - b|."""
    f = tfm_validate._max_abs_diff
    nan, inf = math.nan, math.inf
    assert f(np.array([]), np.array([])) == 0.0
    assert f([nan, 1.0], [nan, 1.0]) == 0.0
    assert f([nan, 1.0], [nan, 1.5]) == 0.5
    assert f([nan, 1.0], [1.0, 1.0]) == inf and f([1.0, 2.0], [1.0, nan]) == inf
    assert f([nan, 1.0], [1.0, nan]) == inf
    assert f([inf, 1.0], [inf, 1.0]) == 0.0 and f([-inf], [-inf]) == 0.0
    assert f([inf], [-inf]) == inf and f([inf], [1.0]) == inf and f([nan], [inf]) == inf
    assert f(np.array(3, dtype=np.int64), np.array(1, dtype=np.int64)) == 2.0
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(4, 5)), rng.normal(size=(4, 5))
    assert f(a, b) == float(np.max(np.abs(a - b)))


# ------------------------------- tools/tfm_provenance.max_abs_diff (round trips)

def _old_max_abs_diff(got, want):
    """The 23601dd tools/tfm_provenance.max_abs_diff, written out (reference
    on finite data; it is not NaN-safe: the builtin max keeps a NaN only when
    it comes first)."""
    if set(got) != set(want):
        raise ValueError(f're-read keys differ: {sorted(set(got) ^ set(want))}')
    return max(float(np.max(np.abs(np.asarray(got[k], dtype=float)
                                   - np.asarray(want[k], dtype=float)))) for k in want)


def _bits(x) -> bytes:
    return np.float64(x).tobytes()


def _finite_values(rng, kind, shape, n):
    if kind == 0:       # float64 across 600 decades
        return rng.normal(size=shape) * 10.0 ** rng.uniform(-300, 300, size=shape)
    if kind == 1:
        return rng.normal(size=shape).astype(np.float32)
    if kind == 2:
        return rng.integers(-10 ** 6, 10 ** 6, size=shape)
    if kind == 3:
        return float(rng.normal())
    if kind == 4:
        return [float(x) for x in rng.normal(size=n)]
    if kind == 5:       # signed zeros, subnormals, near-overflow (|a - b| -> inf)
        return rng.choice(np.array([0.0, -0.0, 5e-324, -5e-324, 2.2e-308, 1.7e308, -1.7e308]),
                          size=shape)
    return np.array(rng.normal())                     # 0-d array


def _finite_pair(rng):
    """One (got, want) key pair of random finite data of one kind and shape:
    identical, perturbed by ~1e-9 relative, or independent."""
    kind = int(rng.integers(0, 7))
    shape = tuple(int(n) for n in rng.integers(1, 5, size=int(rng.integers(0, 4))))
    n = int(rng.integers(1, 6))
    a = _finite_values(rng, kind, shape, n)
    mode = int(rng.integers(0, 3))
    if mode == 0:
        b = a.copy() if isinstance(a, (np.ndarray, list)) else a
    elif mode == 1 and kind in (0, 3, 4, 6):
        b = (np.asarray(a) * (1 + 1e-9 * rng.normal(size=np.shape(a))))
        b = b.tolist() if kind == 4 else float(b) if kind == 3 else b
    else:
        b = _finite_values(rng, kind, shape, n)
    return a, b


def test_provenance_max_abs_diff_bit_identical_on_finite_data():
    """On finite data the NaN-aware max_abs_diff returns bit for bit what
    the 23601dd implementation returned (400 random dicts of 1-6 keys mixing
    dtypes, shapes, signed zeros, subnormals and overflowing differences),
    and both raise the same errors (a key-set mismatch, an empty array)."""
    P = TC.P
    rng = np.random.default_rng(20261003)
    for trial in range(400):
        got, want = {}, {}
        for i in range(int(rng.integers(1, 7))):
            got[f'k{i}'], want[f'k{i}'] = _finite_pair(rng)
        with np.errstate(over='ignore'):
            new, old = P.max_abs_diff(got, want), _old_max_abs_diff(got, want)
        assert _bits(new) == _bits(old), (trial, new, old)
    for got, want in (({'a': 0.0}, {'a': -0.0}), ({'a': 5e-324}, {'a': 0.0}),
                      ({'a': [1.7e308]}, {'a': [-1.7e308]}), ({'a': 3}, {'a': 3})):
        with np.errstate(over='ignore'):
            assert _bits(P.max_abs_diff(got, want)) == _bits(_old_max_abs_diff(got, want))
    with np.errstate(over='ignore'):
        assert P.max_abs_diff({'a': [1.7e308]}, {'a': [-1.7e308]}) == math.inf
    for got, want, match in (({'a': 1.0}, {'b': 1.0}, r"re-read keys differ: \['a', 'b'\]"),
                             ({'a': np.zeros(0)}, {'a': np.zeros(0)}, 'zero-size')):
        for fn in (P.max_abs_diff, _old_max_abs_diff):
            with pytest.raises(ValueError, match=match):
                fn(got, want)


def _nan_put(d, key, index):
    x = np.array(d[key], dtype=float)
    x[index] = np.nan
    d[key] = x if np.ndim(d[key]) or isinstance(d[key], np.ndarray) else float(x)


def test_provenance_max_abs_diff_nan_anywhere():
    """NaN against NaN at the same place counts 0, NaN against a number inf
    (got or want side), wherever the NaN sits: in every key position of the
    dict (first, middle, last; 23601dd returned the finite max unless the NaN
    came first) and every element position; the result does not depend on
    the key order; equal infinities count 0, opposite or one-sided inf."""
    P = TC.P
    base = {'a': np.array([1.0, 2.0]), 'b': np.array([[3.0, 4.0], [5.0, 6.0]]), 'c': 7.0,
            'd': [8.0, 9.0, 10.0], 'e': np.array(11.0)}
    positions = {'a': [(0,), (1,)], 'b': [(0, 0), (0, 1), (1, 0), (1, 1)], 'c': [()],
                 'd': [(0,), (1,), (2,)], 'e': [()]}
    off = {k: (np.asarray(v, dtype=float) + 0.5).tolist() if k == 'd' else v
           for k, v in base.items()}                 # finite difference 0.5 in 'd'

    def orders(d):
        keys = list(d)
        for perm in (keys, keys[::-1], keys[2:] + keys[:2]):
            yield {k: d[k] for k in perm}

    for key, idx in ((k, i) for k, ps in positions.items() for i in ps):
        g, w = dict(base), dict(base)
        _nan_put(g, key, idx)
        _nan_put(w, key, idx)
        for go in orders(g):
            assert P.max_abs_diff(go, w) == 0.0, (key, idx)
        g2 = dict(off)
        _nan_put(g2, key, idx)
        w2 = dict(base)
        _nan_put(w2, key, idx)
        if key != 'd':
            assert P.max_abs_diff(g2, w2) == 0.5, (key, idx)
        for go in orders(g):
            assert P.max_abs_diff(go, base) == math.inf, (key, idx)        # NaN in got
            assert P.max_abs_diff(base, go) == math.inf, (key, idx)        # NaN in want
            assert P.max_abs_diff(go, off) == math.inf, (key, idx)
    inf = math.inf
    assert P.max_abs_diff({'a': [inf, 1.0]}, {'a': [inf, 1.0]}) == 0.0
    assert P.max_abs_diff({'a': -inf}, {'a': -inf}) == 0.0
    assert P.max_abs_diff({'a': inf}, {'a': -inf}) == inf
    assert P.max_abs_diff({'a': inf, 'b': 1.0}, {'a': 2.0, 'b': 1.0}) == inf
    assert P.max_abs_diff({'a': 0.0, 'b': math.nan}, {'a': 0.0, 'b': inf}) == inf


# --------------------------------------------- kernel-sum limit boundaries

def _sum_error(where, r):
    """Raise sum_j A_j over M0 by the relative error r: in the global
    histogram (global M0 lowered) or in one active element."""
    def fn(a):
        if where == 'global':
            a['global_moments_mean'][0] = a['hist_B_mean'].sum() / (1.0 + r)
        else:
            a['M_mean'][0, 1, 1] = a['A_mean'][1, 1].sum() / (1.0 + r)
    return fn


LIMIT_CASES = [
    # (id, kind, n_particles, sigma_t, sigma_a, expected limit)
    ('mg_pilot', 'mg', 10000, ST0, SA0, 4.0 * 10000 * (ST0 / SA0) * 2.0 ** -53),
    ('mg_production', 'mg', 100000, ST0, SA0, 4.0 * 100000 * (ST0 / SA0) * 2.0 ** -53),
    ('mg_floor', 'mg', 10, 0.02, 0.01, 1e-12),
    ('tfmb', 'tfmb_fs', 10000, ST0, SA0, 1e-12),
]


@pytest.mark.parametrize('where', ['global', 'element'])
@pytest.mark.parametrize('factor', [0.99, 1.01])
@pytest.mark.parametrize('cid,kind,npart,st,sa,limit', LIMIT_CASES,
                         ids=[c[0] for c in LIMIT_CASES])
def test_kernel_sum_limit_boundaries(tmp_path, cid, kind, npart, st, sa, limit, factor, where):
    """sum_j A_j = M0: an MG kernel is held to max(1e-12, 4 n 2^-53), n =
    particles per batch x Sigma_t/Sigma_a (1.48e-10 at 1e4 per batch in the
    baseline medium, 1.48e-9 at 1e5; the 1e-12 floor when 4 n u is smaller),
    a TFM-B kernel to 1e-12 whatever its manifest says about the batch
    size; 0.99 x the limit passes, 1.01 x is refused (kernel_containment
    only), on the global histogram and on one element."""
    e = make_fs(tmp_path, kind=kind, n_particles=npart, sigma_t=st, sigma_a=sa)
    e.rewrite(_sum_error(where, factor * limit))
    key = 'X3' if kind == 'mg' else 'A'
    if factor < 1:
        ds = tfm.open_artifact(e.root)
        kc = ds.checks.checks['kernel_containment']
        assert kc['status'] == 'pass'
        assert kc['limits']['sum_A_vs_M0_rel'] == pytest.approx(limit, rel=1e-12)
        name = 'global_edges_B' if where == 'global' else 'per_element_edges_A'
        assert kc['values'][name]['sum_A_vs_M0_max_rel'] == pytest.approx(factor * limit,
                                                                          rel=1e-3)
        assert ds.has('nu_fission_time', key)
    else:
        with pytest.raises(tfm.TFMDataError) as exc:
            tfm.open_artifact(e.root)
        assert exc.value.record.refusals == [KC]
        assert 'differs from M0' in exc.value.record.checks[KC]['detail']


# ------------------------------------------ binding on the kernel's own mesh

def test_fixed_source_binding_on_the_kernel_mesh(tmp_path):
    """An MG kernel binds to MG replicas on its own mesh key (X3): the
    binding record names X3, every replica's no-kernel share is 0, and the
    operator of a bound replica on X3 takes its binned kernel inputs from it.
    The TFM-B default mesh 'A' and another mesh (Q4, not tallied by the
    kernel) are refused; so is an operator on Q4 with the X3 binding."""
    reps = [tfm.open_artifact(make_mg_eigen(tmp_path, C=2, seed=s).root) for s in (1, 2)]
    kern = tfm.open_artifact(make_fs(tmp_path, key='X3', C=2).root)
    b = tfm.bind_fixed_source(kern, reps, mesh='X3')
    assert not b.record.refused and b.record.subject['mesh'] == 'X3'
    assert set(b.no_kernel_share.values()) == {0.0}
    op = tfm.build_operator(reps[0], 'X3', binding=b)
    assert op.n_families == 2 and op.mesh_key == 'X3'
    from msrnoise.tfm.operator import fixed_source_data
    fsd = fixed_source_data(b, reps[0], 'X3')
    assert np.array_equal(fsd['a'], kern.load('nu_fission_time', 'X3'))
    assert np.array_equal(fsd['edges'], EDGES_A)
    with pytest.raises(tfm.TFMDataError, match='binding is on mesh X3, not Q4'):
        tfm.build_operator(reps[0], 'Q4', binding=b)
    for mesh in ('A', 'Q4'):
        with pytest.raises(tfm.TFMDataError) as exc:
            tfm.bind_fixed_source(kern, reps, mesh=mesh)
        assert 'binding_inputs' in exc.value.record.refusals
    kq = tfm.open_artifact(make_fs(tmp_path, key='Q4', C=2).root)
    bq = tfm.bind_fixed_source(kq, reps, mesh='Q4')
    assert not bq.record.refused and bq.record.subject['mesh'] == 'Q4'


def test_fixed_source_binding_refuses_a_different_mesh_under_the_same_key(tmp_path):
    """A kernel whose X3 has other corners than the replicas' X3 (same key,
    same dims) is refused by the mesh compatibility check."""
    reps = [tfm.open_artifact(make_mg_eigen(tmp_path, C=1, seed=s).root) for s in (1, 2)]
    spec = dict(MG_MESHES['X3'], ur=(31.0, 20.0, 20.0))
    kern = tfm.open_artifact(make_fs(tmp_path, key='X3', mesh_spec=spec).root)
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.bind_fixed_source(kern, reps, mesh='X3')
    assert 'compatibility_mesh' in exc.value.record.refusals


@pytest.mark.parametrize('key', ['X3', 'Q4'])
def test_validate_cli_binds_the_kernel_on_its_own_mesh(tmp_path, key):
    """python -m msrnoise.tfm EXPORT... --replica-set --fixed-source KERNEL
    binds an MG kernel on its manifest's mesh_key (exit 0); the record names
    that mesh."""
    reps = [make_mg_eigen(tmp_path, C=3, seed=s) for s in (1, 2)]
    kern = make_fs(tmp_path, key=key, C=3)
    out = tmp_path / f'cli_{key}'
    rc = tfm_validate.main([str(reps[0].root), str(reps[1].root), '--output-dir', str(out),
                            '--replica-set', '--fixed-source', str(kern.root)])
    rec = json.loads((out / 'check_record.json').read_text())
    assert rc == 0, rec
    assert rec['refused'] is False
    assert rec['fixed_source_binding']['subject']['mesh'] == key
    assert rec['fixed_source_binding']['refused'] is False
    assert rec['fixed_source_kernel']['dataset']['n_families'] == 3


# ========================================== pilot exports (real MG output)

PILOT_REL = Path('00runs') / 'tfm_c_mg' / '2026-10-03' / 'pilot2'


def _git_env():
    """os.environ without any GIT_* key (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _data_roots(root=ROOT, git_env=None):
    """Where the real MG exports may live, in order: ``root`` (this checkout),
    then the main checkout of ``root``'s repository, the parent of ``git -C
    root rev-parse --git-common-dir`` (a relative common dir is resolved
    against ``root``), so a linked worktree under 00runs/tmp sees the main
    checkout's copy while a standalone clone placed inside the main checkout
    does not (TASK-20261007-03 item 4: until then the ancestors of ``root``
    were searched; P5's and P6b's _real_root rule). The git environment is
    ``git_env`` (default: os.environ without any GIT_* key, item 1); without
    a runnable git (OSError, SubprocessError) or a repository only ``root``."""
    root = Path(root)
    roots = [root]
    try:
        p = subprocess.run(['git', '-C', str(root), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30,
                           env=_git_env() if git_env is None else git_env)
    except (OSError, subprocess.SubprocessError):
        return roots
    if p.returncode == 0 and p.stdout.strip():
        common = Path(p.stdout.strip())
        common = common if common.is_absolute() else (root / common)
        roots.append(common.resolve().parent)
    return roots


def _pilot_dir(root=ROOT, git_env=None):
    """The 2026-10-03 pilot (tnas, copied back; not committed): the
    MSRNOISE_TFM_C_PILOT directory, else <root or its main checkout>/00runs/...
    (:func:`_data_roots`: a linked worktree under 00runs/tmp sees the main
    checkout's copy, a standalone clone inside the main checkout does not)."""
    env = os.environ.get('MSRNOISE_TFM_C_PILOT')
    cands = [Path(env)] if env else []
    cands += [r / PILOT_REL for r in _data_roots(root, git_env)]
    for c in cands:
        if readable_file(c / 'v8' / 'eig_seed1' / 'export' / 'manifest.json'):
            return c
    return None


PILOT = _pilot_dir()
pilot = pytest.mark.skipif(PILOT is None, reason='pilot exports absent or unreadable (00runs/'
                           'tfm_c_mg/2026-10-03/pilot2; real OpenMC output, never committed)')
PILOT_EXPORTS = [('v7/eig_seed1/export', 'eig', {'B1', 'B4'}),
                 ('v8/eig_seed1/export', 'eig', {'X20', 'X50'}),
                 ('v8_rate/eig_seed1/export', 'eig', {'X20', 'X50'}),
                 ('v7/fixed_source/export_B1', 'fs', {'B1'}),
                 ('v7/fixed_source/export_B4', 'fs', {'B4'}),
                 ('v8/fixed_source/export_X20', 'fs', {'X20'})]
PILOT_LIMIT = 4.0 * 10000 * (ST0 / SA0) * 2.0 ** -53       # 1e4 per batch in the pilot


def _importable(name) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _at_recorded_path(ds):
    return Path(ds.manifest['run_info']['path']).is_relative_to(PILOT)


@pilot
@pytest.mark.parametrize('rel_dir,kind,meshes', PILOT_EXPORTS, ids=[p[0] for p in PILOT_EXPORTS])
def test_pilot_exports_open_with_zero_refusals(rel_dir, kind, meshes):
    """The pilot's real MG exports open with no refusal (chain verified where
    they sit at their recorded path; the eigenvalue h5 copies compared when
    h5py is available): one family (axis 1, born types 0..1), the config mesh
    keys. Eigenvalue exports: lambda_hat = lambda and the track-length
    beta_hat = delayed-nu-fission / nu-fission = beta to 1e-12 on every mesh
    (the V7 gates are reachable; the P6b note). Kernels: sum A = M0 held to
    the MG limit of the pilot batch size."""
    h5 = kind == 'eig' and _importable('h5py')
    ds = tfm.open_artifact(PILOT / rel_dir, compare_h5=h5)
    assert not ds.checks.refused
    if _at_recorded_path(ds):
        assert not ds.checks.warnings and ds.provenance['chain_verified'] is True
    assert ds.n_families == 1 and list(ds.axis('family').coords) == [1]
    assert list(ds.axis('born_type').coords) == [0, 1]
    assert set(ds.meshes) == meshes
    if kind == 'eig':
        lam = ds.load('decay_constant', None)
        assert abs(lam[0] / 0.0784 - 1) <= 1e-12
        glob = ds.load('delayed_nu_fission_global', None)
        for mk in meshes:
            beta_tl = glob[0] / ds.load('nu_fission_tl', mk).sum()
            assert abs(beta_tl / 0.0064 - 1) <= 1e-12, (mk, beta_tl)
            assert ds.load('bt_delayed_nu_fission', mk).shape[::3] == (2, 1)
        tfm.require_kinetics(ds)
    else:
        kc = ds.checks.checks['kernel_containment']
        assert kc['status'] == 'pass'
        assert kc['limits']['sum_A_vs_M0_rel'] == pytest.approx(PILOT_LIMIT, rel=1e-12)


@pilot
def test_pilot_v8_kernel_needs_the_multigroup_sum_limit():
    """On real MG output the global sum A = M0 of the V8 X20 kernel misses
    the TFM-B 1e-12 (coherent tally roundoff, 1.5e-12) and is inside the MG
    limit 4 n 2^-53 (1.48e-10 at the pilot's 1e4 per batch)."""
    ds = tfm.open_artifact(PILOT / 'v8' / 'fixed_source' / 'export_X20')
    gl = ds.checks.checks['kernel_containment']['values']['global_edges_B']
    assert tfm_validate.KERNEL_SUM_RTOL == 1e-12
    assert 1e-12 < gl['sum_A_vs_M0_max_rel'] <= PILOT_LIMIT


@pilot
def test_pilot_kernels_bind_on_their_own_meshes(tmp_path):
    """Each pilot kernel binds to its campaign's eigenvalue export on its own
    mesh key (B1, B4, X20; no-kernel share <= 1e-3), the bound operator
    builds on that mesh, and the CLI binds the V8 kernel on X20 (exit 0)."""
    for camp, keys in (('v7', ('B1', 'B4')), ('v8', ('X20',))):
        eig = tfm.open_artifact(PILOT / camp / 'eig_seed1' / 'export')
        for k in keys:
            kern = tfm.open_artifact(PILOT / camp / 'fixed_source' / f'export_{k}')
            b = tfm.bind_fixed_source(kern, [eig], mesh=k)
            assert b.record.subject['mesh'] == k and max(b.no_kernel_share.values()) <= 1e-3
            op = tfm.build_operator(eig, k, binding=b)
            assert op.n_families == 1 and op.mesh_key == k
    out = tmp_path / 'cli'
    rc = tfm_validate.main([str(PILOT / 'v8' / 'eig_seed1' / 'export'), '--output-dir', str(out),
                            '--fixed-source', str(PILOT / 'v8' / 'fixed_source' / 'export_X20')])
    rec = json.loads((out / 'check_record.json').read_text())
    assert rc == 0 and rec['fixed_source_binding']['subject']['mesh'] == 'X20'


@pilot
def test_pilot_reexport_is_bitwise_identical(tmp_path):
    """mg-export of the pilot eigenvalue runs and mg-fixed-source export of
    the V8 kernel, re-run here from the pilot run directories (read only),
    reproduce the pilot npz arrays bitwise, and the re-exports validate."""
    pytest.importorskip('openmc')
    pytest.importorskip('h5py')
    for camp in ('v7', 'v8'):
        out = tmp_path / f'{camp}_eig'
        TC.mg_export(PILOT / camp / 'eig_seed1', out, write_h5=False)
        a = load_npz(out / 'tfm_c_mg_matrices.npz')
        b = load_npz(PILOT / camp / 'eig_seed1' / 'export' / 'tfm_c_mg_matrices.npz')
        assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a), camp
        assert not tfm.open_artifact(out).checks.refused
    out = tmp_path / 'v8_fs'
    TC.fs_export(PILOT / 'v8' / 'fixed_source', 'X20', out)
    a = load_npz(out / 'tfm_c_mg_fixed_source_kernel.npz')
    b = load_npz(PILOT / 'v8' / 'fixed_source' / 'export_X20' / 'tfm_c_mg_fixed_source_kernel.npz')
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert not tfm.open_artifact(out).checks.refused


def _same_tallies_xml(a, b):
    """Two tallies.xml files equal up to the last bits of the time-filter
    edges (np.logspace differs by an ulp between hosts' SIMD pow)."""
    ra, rb = ET.parse(a).getroot(), ET.parse(b).getroot()
    ea, eb = list(ra.iter()), list(rb.iter())
    assert [(x.tag, x.attrib) for x in ea] == [(x.tag, x.attrib) for x in eb]
    parent = {c: p for p in ra.iter() for c in p}
    for x, y in zip(ea, eb):
        if x.tag == 'bins' and parent[x].get('type') == 'time':
            assert np.allclose(np.array(x.text.split(), dtype=float),
                               np.array(y.text.split(), dtype=float), rtol=1e-15, atol=0)
        else:
            assert (x.text or '').strip() == (y.text or '').strip(), x.tag


@pilot
def test_pilot_inputs_regenerate_from_the_committed_tool_and_configs(tmp_path):
    """The committed configs are the ones the pilot ran (sha256); with the
    pilot's budget overrides mg-generate reproduces the pilot run inputs
    (MG library, geometry, materials, settings, tallies) bitwise, and
    mg-fixed-source generate from the pilot V8 bank reproduces source.h5
    and settings.xml bitwise and tallies.xml up to time-edge ulps. The
    regenerated source keeps every bank field, starts at t = 0, and puts E
    inside the one group."""
    pytest.importorskip('openmc')
    h5py = pytest.importorskip('h5py')
    for camp, cfg in (('v7', CFG_V7), ('v8', CFG_V8)):
        man = json.loads((PILOT / camp / 'eig_seed1' / 'export' / 'manifest.json').read_text())
        assert man['config']['sha256'] == sha256(cfg)
        assert man['material']['sha256'] == sha256(MAT_BASE)
        root = tmp_path / camp
        TC.mg_generate(cfg, root, seeds=[1], particles=10000, inactive=2, active=8, label='pilot')
        for n in RUN_NAMES:
            assert sha256(root / 'eig_seed1' / n) == sha256(PILOT / camp / 'eig_seed1' / n), n
    out = tmp_path / 'fs8'
    TC.fs_generate(PILOT / 'v8' / 'eig_seed1' / 'export', out, CFG_V8, particles=10000,
                   batches=10)
    ref = PILOT / 'v8' / 'fixed_source'
    for n in ('source.h5', 'settings.xml', 'geometry.xml', 'materials.xml', 'mgxs.h5'):
        assert sha256(out / n) == sha256(ref / n), n
    _same_tallies_xml(out / 'tallies.xml', ref / 'tallies.xml')
    st = ET.parse(out / 'settings.xml').getroot()
    assert st.find('run_mode').text == 'fixed source'
    assert st.find('create_fission_neutrons').text == 'false'
    assert st.find('source').get('file') == 'source.h5'
    sp = json.loads((PILOT / 'v8' / 'eig_seed1' / 'export' / 'manifest.json').read_text())
    with h5py.File(sp['statepoint'], 'r') as f:
        bank = f['source_bank'][()]
    with h5py.File(out / 'source.h5', 'r') as f:
        src = f['source_bank'][()]
    assert len(src) == len(bank) == 10000
    for fld in ('r', 'u', 'wgt', 'delayed_group', 'surf_id', 'particle'):
        assert np.array_equal(src[fld], bank[fld]), fld
    assert np.all(src['time'] == 0.0) and np.all(bank['E'] == 0)
    assert np.all(src['E'] == math.sqrt(1.0e-5 * 2.0e7))
    spec = json.loads((out / 'tfm_c_mg_spec.json').read_text())
    assert spec['source_file']['sha256'] == sha256(out / 'source.h5')
    assert spec['source_file']['n_sites'] == 10000 and set(spec['meshes']) == {'X20'}


# ================================ production exports (p6a-r1, real MG output)

PROD_REL = Path('00runs') / 'tfm_c_mg' / '2026-10-03' / 'p6a-r1'


def _prod_dir(root=ROOT, git_env=None):
    """The 2026-10-03 production campaign (tnas, copied back; not committed;
    read only here): the MSRNOISE_TFM_C_P6A_R1 directory, else <root or its
    main checkout>/00runs/tfm_c_mg/2026-10-03/p6a-r1 (:func:`_data_roots`)."""
    env = os.environ.get('MSRNOISE_TFM_C_P6A_R1')
    cands = [Path(env)] if env else []
    cands += [r / PROD_REL for r in _data_roots(root, git_env)]
    for c in cands:
        if all(readable_file(c / camp / f'eig_seed{s}' / 'export' / 'manifest.json')
               for camp in ('v7', 'v8') for s in range(1, 11)):
            return c
    return None


PROD = _prod_dir()
production = pytest.mark.skipif(PROD is None, reason='production exports absent or unreadable '
                                '(00runs/tfm_c_mg/2026-10-03/p6a-r1; real OpenMC output, never '
                                'committed)')
PROD_NAN_SEEDS = {'v7': (3, 5, 6, 7), 'v8': (3, 6, 10)}
PROD_EIG = [(c, s) for c in ('v7', 'v8') for s in range(1, 11)]
PROD_FS = [('v7', 'B1'), ('v7', 'B4'), ('v8', 'X20')]


def _prod_at_recorded_path(ds):
    return Path(ds.manifest['run_info']['path']).is_relative_to(PROD)


@production
@pytest.mark.parametrize('camp,seed', PROD_EIG, ids=[f'{c}_seed{s}' for c, s in PROD_EIG])
def test_production_eigen_exports_open_and_only_nan_std_replicas_warn(camp, seed):
    """Every production MG eigenvalue export opens with no refusal (h5 copy
    compared when h5py is available: NaN equals NaN). The 7 replicas whose
    OpenMC k_combined std is NaN (V7 seeds 3, 5, 6, 7; V8 seeds 3, 6, 10;
    manifest record null) give exactly one warning, 'values', carrying only
    the NaN note and reason; their k_combined is 1 +- <= 1e-13 but not 1
    (the +-1 ulp covariance residue of the reason). The other 13 give no
    warning, with k_combined exactly k_inf = 1 and std exactly 0."""
    h5 = _importable('h5py')
    exp = PROD / camp / f'eig_seed{seed}' / 'export'
    ds = tfm.open_artifact(exp, compare_h5=h5)
    rec = ds.checks
    assert not rec.refused, rec.to_dict()
    at_path = _prod_at_recorded_path(ds)
    if at_path:
        assert ds.provenance['chain_verified'] is True
    man = json.loads((exp / 'manifest.json').read_text())
    k_rec = man['statepoint_metadata']['k_combined']
    k, k_std = float(ds.load('k_combined', None)), float(ds.load('k_combined', None, 'std'))
    assert k_rec[0] == k
    v = rec.checks['values']
    assert 'nonfinite_keys' not in v['values'] and 'nan_allowance_not_met' not in v['values']
    warnings = set(rec.warnings) - (set() if at_path else {'provenance_chain'})
    if seed in PROD_NAN_SEEDS[camp]:
        assert warnings == {'values'}, rec.to_dict()['checks']
        assert v['detail'] == K_STD_NOTE + readers.TFM_C_MG_K_STD_NAN
        assert v['values']['nan_accepted'] == _k_std_accepted()
        assert math.isnan(k_std) and k_rec[1] is None
        assert 0.0 < abs(k - 1.0) <= 1e-13
    else:
        assert warnings == set(), rec.to_dict()['checks']
        assert v['detail'] == '' and 'nan_accepted' not in v['values']
        assert k_std == 0.0 and k_rec[1] == 0.0 and k == 1.0
    if h5:
        assert rec.status('npz_equals_h5') == 'pass'
        assert rec.checks['npz_equals_h5']['values']['max_abs_diff'] == 0.0


@production
@pytest.mark.parametrize('camp,key', PROD_FS, ids=[f'{c}_{k}' for c, k in PROD_FS])
def test_production_fixed_source_kernels_open_clean(camp, key):
    """The production MG fixed-source kernels open with no refusal and no
    warning; the kernel-sum containment passes."""
    ds = tfm.open_artifact(PROD / camp / 'fixed_source' / f'export_{key}')
    assert not ds.checks.refused, ds.checks.to_dict()
    if _prod_at_recorded_path(ds):
        assert ds.checks.warnings == []
    assert set(ds.meshes) == {key}
    assert ds.checks.status('kernel_containment') == 'pass'


@production
@pytest.mark.parametrize('camp', ['v7', 'v8'])
def test_production_replica_sets_include_the_nan_std_replicas(camp):
    """The 10 replicas of each campaign, NaN-std ones included, form a valid
    replica set."""
    dss = [tfm.open_artifact(PROD / camp / f'eig_seed{s}' / 'export') for s in range(1, 11)]
    assert sum(math.isnan(float(d.load('k_combined', None, 'std'))) for d in dss) == \
        len(PROD_NAN_SEEDS[camp])
    assert not tfm.check_replicas(dss).refused


@production
def test_production_nan_std_round_trip_with_the_repaired_max_abs_diff():
    """On a real NaN-std export the npz and its h5 copy compare 0 with the
    repaired tools/tfm_provenance.max_abs_diff (NaN equals NaN); the h5 NaN
    replaced by the exporter's std of a finite replica (0) compares inf. The
    23601dd version returned 0 there (the builtin max dropped the NaN, which
    is not the first key) and NaN when k_combined_std is the first key of
    the reference dict; the repaired one is 0 in both orders."""
    h5py = pytest.importorskip('h5py')
    exp = PROD / 'v7' / 'eig_seed3' / 'export'
    a = load_npz(exp / 'tfm_c_mg_matrices.npz')
    with h5py.File(exp / 'tfm_c_mg_matrices.h5', 'r') as f:
        b = {k: f[k][()] for k in f}
    assert math.isnan(float(a['k_combined_std'])) and list(a)[0] != 'k_combined_std'
    assert TC.P.max_abs_diff(b, a) == 0.0
    assert TC.P.max_abs_diff(dict(b, k_combined_std=np.float64(0.0)), a) == math.inf
    first = {'k_combined_std': a['k_combined_std'], **{k: v for k, v in a.items()
                                                       if k != 'k_combined_std'}}
    assert TC.P.max_abs_diff(b, first) == 0.0
    assert math.isnan(_old_max_abs_diff(b, first))          # the want order decides
    assert _old_max_abs_diff(dict(b, k_combined_std=np.float64(0.0)), a) == 0.0
