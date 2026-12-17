"""TASK-20261004-01 P2: decisions of the redone 2-G verification record.

The record (scripts/measure_2g_record.py; the record of record is
00runs/record_2g/v2/, its f2bdca6 runs re-made by the driver committed in
8aa7dd6 with self-contained truths and equal to the first record's
00runs/record_2g/f2bdca6/, run at 3eef212) documents the determinacy
decisions of the shipped 0.3.0 2-G medium
(configs/materials/msr_2g_flowing.yaml) state by state. Only decisions
that are robust are pinned here: each at least 3x from the tolerance
_NULL_TOL = 1e-3 (an accepted estimate <= 3.3e-4, a refused one >= 3e-3;
card TASK-20261004-01, P1 test migration and P2; the 190 cm refusal has
the least headroom, 8 %: its smallest deciding estimate is 3.252e-3), and
each the same at the shipped doubles and with D or sigma_a moved by -3..3
exact ulps (nextafter, every group; -6..6 for the refusal), on the
SkylakeX, Haswell and SandyBridge OpenBLAS kernels (measured 2026-10-05, 1
thread; 52 samples per configuration and mesh; the test-author's sweep,
not the record driver). These are three distinct kernels: in this OpenBLAS
build OPENBLAS_CORETYPE=Zen selects the Haswell kernel (corename Haswell;
bitwise the Haswell results on all 806 Zen samples of the sweep), so the
Zen runs add no evidence. Near the tolerance a decision is a roundoff
sample (it flips with one ulp of sigma_a or with the kernel), so there only
what holds either way is gated (test_one_ulp_example_*).

Measured (default path, 40 / 120 / 400 cells, worst sample):
* accepted in every sample and 3x from the tolerance: 108 cm (estimates
  <= 1.9e-7), 126 cm (<= 3.3e-6), 144 cm (<= 5.3e-5), 151 cm (<= 1.4e-4)
  at every mesh and inlet; 155 cm at 40 and 120 cells (<= 1.7e-4; at 400
  cells, 8 s loop, r = 0.9, up to 3.4e-4: not pinned);
* 159-162 cm: accepted in every sample but up to 5.3e-4 (159 cm) and
  8.8e-4 (162 cm) at 400 cells: not pinned; 166 cm: refused in some
  samples (400 cells, every kernel: estimates up to 1.8e-3; SandyBridge:
  the scan, in 2 samples);
* refused, 3x from the tolerance in every sample: 190 cm (the scan; every
  judged root near the fundamental has a probe estimate >= 3.252e-3 over
  D, sigma_a -6..6 ulps, 75 samples per inlet; the smallest, 3.2517e-3, is
  the open inlet with D +6 ulps on SkylakeX and Haswell, SandyBridge's
  3.764e-3; re-measured 2026-10-12, 1 thread, TASK-20261011-01 H3 B70);
* refused in every sample but not 3x (not pinned as decisions): 177 cm
  (one ulp of sigma_a lets the scan return a root that only the 1e-5
  criticality check refuses, and the default path accepts at D +4 / +5
  ulps on SandyBridge, P2 r1 review REV-a4e83e3-01), 180 cm, and 185 cm
  (the scan refuses to -6..6 ulps on every kernel and inlet, but its
  deciding probe estimates go down to 1.1e-3; 2.98e-3 at the doubles, 8 s
  loop, r = 0.9, SkylakeX and Haswell);
* supplied offsets from the scan root (100 and 144 cm, 40 cells): +-1e-4
  not critical (10x the 1e-5 criticality window), +-1e-6 accepted 3x from
  the tolerance, in every sample;
* harmonic responses at the scan root with its bracket (open, 8 s r = 1,
  20 s r = 0.9; 40 and 400 cells; 0.1, 1, 10, 100, 1e3 rad/s): accepted 3x
  from the tolerance in every sample at 126 cm; at 144 cm not (accepted
  open-inlet 0.1 rad/s responses up to 9.8e-4 and 4 of 52 refused there;
  elsewhere up to 6.2e-4).

The documented boundary of the record (every inlet accepted to 168 cm and
refused from 173 cm at the doubles of the record runs) lies between these
pins and is not itself pinned.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, mesh

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
pytestmark = pytest.mark.kernel_sensitive

# P3a.2 margin record (TASK-20261024-02 P3a; additive only): at every
# assertion comparing a computed float with a tolerance, threshold or pinned
# value, the test records record_property('margin:<test>:<k>', value) and
# record_property('limit:<test>:<k>', limit). k numbers the in-scope
# assertion sites of the test function in source order from 1; value is the
# compared quantity as a Python float (worst over the test's own loop);
# limit is the constant compared with (a literal, module constant or pinned
# table entry); where the assertion compares against a computed bound
# err <= tol*scale, value = err/scale and limit = tol. No assertion,
# constant, parametrize, skip/skipif or fixture-scope line changes.

REPO_ROOT = Path(__file__).parents[1]
_SHIPPED = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
FUEL, PRE = _SHIPPED['medium'], _SHIPPED['precursors']
TOL = 1e-3                          # flowing._NULL_TOL
_INLETS = [pytest.param(None, 1., id='open'), pytest.param(8., .9, id='loop8r.9'),
           pytest.param(20., 1., id='loop20r1'), pytest.param(20., .9, id='loop20r.9')]


def test_shipped_medium_and_constants_are_the_recorded_ones():
    assert flowing._NULL_TOL == TOL and flowing._CRIT_RTOL == 1e-5
    assert FUEL['D'] == [1.45, .85] and FUEL['sigma_a'] == [2e-3, 1.73e-2]
    assert FUEL['nu_sigma_f'] == [1e-3, 2.02e-2] and FUEL['chi_prompt'] == [1., 0.]
    assert PRE == [{'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': .0784}]


def _spy_estimates(monkeypatch) -> list:
    """Every steady determinacy estimate (flowing._cell_average_error)."""
    calls: list = []
    orig = flowing._cell_average_error

    def spy(*args, **kwargs):
        e = orig(*args, **kwargs)
        calls.append(float(e))
        return e
    monkeypatch.setattr(flowing, '_cell_average_error', spy)
    return calls


# (L, meshes) accepted 3x from the tolerance in every measured sample.
_ACCEPTED = [pytest.param(108., (40, 120, 400), id='L108'),
             pytest.param(126., (40, 120, 400), id='L126'),
             pytest.param(144., (40, 120, 400), id='L144'),
             pytest.param(151., (40, 120, 400), id='L151'),
             pytest.param(155., (40, 120), id='L155')]


@pytest.mark.parametrize('tau, r', _INLETS)
@pytest.mark.parametrize('length, meshes', _ACCEPTED)
def test_default_path_accepts_inside_the_reach(monkeypatch, length, meshes, tau, r,
                                                 record_property):
    # The public default path (sigma_a from critical_sigma_a, the root-aware
    # check) at the first mesh; at the other meshes the same check is run
    # with the root and bracket it returned (the default path's check at
    # that mesh: tests/test_root_aware.py, default path == supplied scan
    # root with root_bracket; the scan does not see the mesh).
    est = _spy_estimates(monkeypatch)
    m = mesh.slab_1d(length, meshes[0])
    st = flowing.static_reference_cell_averages(FUEL, PRE, length, tau, r, m)
    sa, rb = st['sigma_a'], st['root_bracket']
    assert rb is not None and 1.-1e-5 <= rb[0] <= rb[1] <= 1.+1e-5
    assert 1.02 < sa[0]/FUEL['sigma_a'][0] < 1.04
    record_property('margin:test_default_path_accepts_inside_the_reach:1',
                    float(max(abs(rb[0]-1.0), abs(rb[1]-1.0))))
    record_property('limit:test_default_path_accepts_inside_the_reach:1',
                    float(1e-5))
    record_property('margin:test_default_path_accepts_inside_the_reach:2',
                    float(sa[0]/FUEL['sigma_a'][0]))
    record_property('limit:test_default_path_accepts_inside_the_reach:2',
                    float(1.04))
    states = [st]
    for n in meshes[1:]:
        states.append(flowing.static_reference_cell_averages(
            FUEL, PRE, length, tau, r, mesh.slab_1d(length, n), sigma_a=sa,
            root_bracket=rb))
    assert len(est) == len(meshes)                  # one check per mesh
    _p3a_worst_3 = 0.0
    for n, s, e in zip(meshes, states, est):
        phi = np.asarray(s['phi0'])
        assert phi.shape == (2, n) and np.all(phi > 0)
        assert e <= TOL/3., (n, e)                  # 3x from the tolerance
        _p3a_worst_3 = max(_p3a_worst_3, float(3.0*e))
    record_property('margin:test_default_path_accepts_inside_the_reach:3',
                    float(_p3a_worst_3))
    record_property('limit:test_default_path_accepts_inside_the_reach:3',
                    float(TOL))


_FUND_WINDOW = (1.024, 1.036)     # the shipped fundamental's scale at 100-190 cm


@pytest.mark.parametrize('tau, r', _INLETS)
def test_default_path_refuses_beyond_the_reach(monkeypatch, tau, r,
                                                  record_property):
    # 190 cm: the scan finds no determined root, before any mesh enters
    # (one mesh stands for all), and every root it judged near the
    # fundamental is undetermined 3x beyond the tolerance (its deciding
    # probe estimate, the larger of the 5-point and <= 10 cm stages).
    calls: list = []
    orig = flowing._null_state_error

    def spy(*args, **kwargs):
        e = orig(*args, **kwargs)
        calls.append((float(np.atleast_1d(args[7])[0]), float(e)))
        return e
    monkeypatch.setattr(flowing, '_null_state_error', spy)
    length = 190.
    m = mesh.slab_1d(length, 40)
    with pytest.raises(ValueError) as ei:
        flowing.static_reference_cell_averages(FUEL, PRE, length, tau, r, m)
    msg = str(ei.value)
    assert 'no positive-fundamental criticality root' in msg, msg
    assert 'numerically undetermined' in msg, msg
    deciding: dict = {}
    for f, e in calls:
        if _FUND_WINDOW[0] < f < _FUND_WINDOW[1]:
            deciding[f] = max(deciding.get(f, 0.), e)
    assert deciding                                 # the fundamental was judged
    assert min(deciding.values()) >= 3.*TOL, deciding
    record_property('margin:test_default_path_refuses_beyond_the_reach:1',
                    float(min(deciding.values())))
    record_property('limit:test_default_path_refuses_beyond_the_reach:1',
                    float(3.0*TOL))


@pytest.mark.parametrize('tau, r', [pytest.param(None, 1., id='open'),
                                    pytest.param(8., 1., id='loop8r1'),
                                    pytest.param(20., .9, id='loop20r.9')])
def test_harmonic_accepted_inside_the_reach_at_every_case_frequency(monkeypatch, tau, r,
                                                                       record_property):
    # The record's frequency-length table (harm_table; its inlets) puts the
    # 40-cell harmonic limit at 150-165 cm at every frequency (the rate is
    # flat to 1e3 rad/s), a roundoff-sample boundary: at 144 cm, open
    # inlet, 0.1 rad/s, 4 of the 52 samples are refused (estimate
    # 1.3e-3). At 126 cm every response is accepted in every sample, 40
    # and 400 cells, 0.1-1e3 rad/s, with dynamic estimates <= 6.9e-5 and
    # the steady check's <= 3.3e-6 (the scan root with the default path's
    # bracket, as run_case passes it).
    length = 126.
    st = flowing.static_reference_cell_averages(FUEL, PRE, length, tau, r,
                                                mesh.slab_1d(length, 40))
    sa, rb = st['sigma_a'], st['root_bracket']
    dyn: list = []
    orig = flowing._harmonic_error

    def spy(*args, **kwargs):
        e = orig(*args, **kwargs)
        dyn.append(float(e))
        return e
    monkeypatch.setattr(flowing, '_harmonic_error', spy)
    steady = _spy_estimates(monkeypatch)
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for n in (40, 400):
        m = mesh.slab_1d(length, n)
        for omega in (.1, 1., 10., 100., 1e3):
            dyn.clear()
            steady.clear()
            h = np.asarray(flowing.harmonic_reference_cell_averages(
                FUEL, PRE, m, omega, tau, r, 1e-6, sigma_a=sa, root_bracket=rb))
            assert h.shape == (2, n) and np.all(np.isfinite(h))
            assert len(dyn) == 1 and dyn[0] <= TOL/3., (n, omega, dyn)
            assert len(steady) == 1 and steady[0] <= TOL/3., (n, omega, steady)
            _p3a_worst_1 = max(_p3a_worst_1, float(3.0*dyn[0]))
            _p3a_worst_2 = max(_p3a_worst_2, float(3.0*steady[0]))
    record_property('margin:test_harmonic_accepted_inside_the_reach_at_every_case_frequency:1',
                    float(_p3a_worst_1))
    record_property('limit:test_harmonic_accepted_inside_the_reach_at_every_case_frequency:1',
                    float(TOL))
    record_property('margin:test_harmonic_accepted_inside_the_reach_at_every_case_frequency:2',
                    float(_p3a_worst_2))
    record_property('limit:test_harmonic_accepted_inside_the_reach_at_every_case_frequency:2',
                    float(TOL))


@pytest.mark.parametrize('tau, r', _INLETS)
@pytest.mark.parametrize('length', [100., 144.])
def test_supplied_offset_envelope(monkeypatch, length, tau, r,
                                    record_property):
    # The record's validity envelope (envelope section; 144 cm is the
    # in-group record's 400 cm mapped to this medium): a sigma_a 1e-4 off
    # the scan root, either side, fails the 1e-5 criticality check; 1e-6
    # off is critical to that accuracy and its state is accepted. Measured
    # over the 52 samples per configuration (D, sigma_a -3..3 ulps; SkylakeX,
    # Haswell = Zen, SandyBridge): every +-1e-4 refused as not critical,
    # every +-1e-6 accepted with estimates <= 8.7e-6 (100 cm) and <= 4.1e-5
    # (144 cm), 40 cells.
    est = _spy_estimates(monkeypatch)
    _, sa = flowing.critical_sigma_a(FUEL, PRE, length, tau, r)
    sa = np.asarray(sa, dtype=float)
    m = mesh.slab_1d(length, 40)
    for rel in (-1e-4, 1e-4):
        with pytest.raises(ValueError, match='sigma_a is not critical'):
            flowing.static_reference_cell_averages(FUEL, PRE, length, tau, r, m,
                                                   sigma_a=sa*(1.+rel))
    _p3a_worst_1 = 0.0
    for rel in (-1e-6, 1e-6):
        est.clear()
        st = flowing.static_reference_cell_averages(FUEL, PRE, length, tau, r, m,
                                                    sigma_a=sa*(1.+rel))
        assert np.all(np.asarray(st['phi0']) > 0)
        assert len(est) == 1 and est[0] <= TOL/3., (rel, est)
        _p3a_worst_1 = max(_p3a_worst_1, float(3.0*est[0]))
    record_property('margin:test_supplied_offset_envelope:1',
                    float(_p3a_worst_1))
    record_property('limit:test_supplied_offset_envelope:1',
                    float(TOL))


# --------------------------------------------------------------------------
# The record's one-ulp example (ulp section): shipped, 169 cm, open inlet,
# 40 cells, sigma_a supplied near the scan root f = 1.030015781484217 (its
# double at 3eef212, SkylakeX). (sa0*f)*(1 - 1e-6) and sa0*(f*(1 - 1e-6))
# are one ulp apart in the thermal group; on SkylakeX and Haswell (= Zen;
# 1 and 4 threads) the first is refused (estimate 1.616e-3) and the second
# accepted (2.340e-4). On SandyBridge both are accepted (4.20e-4, 4.04e-4):
# the flip is a roundoff sample, not pinned. What is gated is its
# implication, on every kernel: within -3..3 ulps of the thermal sigma_a of
# the three documented points (the root and both 1e-6 offsets; 21 samples)
# both decisions occur, each decided by its estimate, and the estimates
# span more than 3x (measured: 2 or 4 refusals of 21, spread 17.7x on
# SkylakeX and Haswell, 9.5x on SandyBridge).
# --------------------------------------------------------------------------

_F169 = 1.030015781484217
_SA169 = {'root': ('0.002060031562968434', '0.017819273019676955'),
          '(sa0*f)*(1-1e-6)': ('0.002060029502936871', '0.017819255200403936'),
          'sa0*(f*(1-1e-6))': ('0.002060029502936871', '0.017819255200403932'),
          '(sa0*f)*(1+1e-6)': ('0.002060033622999997', '0.017819290838949974'),
          'sa0*(f*(1+1e-6))': ('0.002060033622999997', '0.01781929083894997')}


def _thermal_ulps(sa: np.ndarray, k: int) -> np.ndarray:
    out = np.array(sa, dtype=float)
    for _ in range(abs(k)):
        out[1] = np.nextafter(out[1], np.inf if k > 0 else -np.inf)
    return out


def test_one_ulp_example_169cm_open_documented_doubles():
    # IEEE arithmetic only (no kernel): the record's sigma_a doubles and
    # their one-ulp thermal difference.
    sa0 = np.asarray(FUEL['sigma_a'], dtype=float)
    got = {'root': sa0*_F169,
           '(sa0*f)*(1-1e-6)': (sa0*_F169)*(1-1e-6),
           'sa0*(f*(1-1e-6))': sa0*(_F169*(1-1e-6)),
           '(sa0*f)*(1+1e-6)': (sa0*_F169)*(1+1e-6),
           'sa0*(f*(1+1e-6))': sa0*(_F169*(1+1e-6))}
    for lab, val in got.items():
        assert tuple(repr(float(x)) for x in val) == _SA169[lab], lab
    for s in ('-', '+'):
        a, b = got[f'(sa0*f)*(1{s}1e-6)'], got[f'sa0*(f*(1{s}1e-6))']
        assert a[0] == b[0]                                 # fast: equal
        assert np.array_equal(_thermal_ulps(b, 1), a)       # thermal: 1 ulp


def test_one_ulp_example_169cm_open_decision_follows_the_last_bits(monkeypatch,
                                                                     record_property):
    est = _spy_estimates(monkeypatch)
    m = mesh.slab_1d(169., 40)
    decisions, estimates = [], []
    _p3a_worst_1 = 0.0
    for lab in ('root', 'sa0*(f*(1-1e-6))', 'sa0*(f*(1+1e-6))'):
        base = np.array([float(x) for x in _SA169[lab]])
        for k in range(-3, 4):
            est.clear()
            try:
                flowing.static_reference_cell_averages(FUEL, PRE, 169., None, 1., m,
                                                       sigma_a=_thermal_ulps(base, k))
                accepted = True
            except ValueError as exc:
                # judged by the determinacy check (the criticality gate
                # passes: 1e-6 is inside its 1e-5 window)
                assert 'numerically undetermined' in str(exc), str(exc)
                accepted = False
            assert len(est) == 1 and np.isfinite(est[0])
            assert accepted == (est[0] <= TOL), (lab, k, est[0])
            _p3a_worst_1 = max(_p3a_worst_1, float(est[0]))
            decisions.append(accepted)
            estimates.append(est[0])
    record_property('margin:test_one_ulp_example_169cm_open_decision_follows_the_last_bits:1',
                    float(_p3a_worst_1))
    record_property('limit:test_one_ulp_example_169cm_open_decision_follows_the_last_bits:1',
                    float(TOL))
    assert any(decisions) and not all(decisions)
    assert max(estimates)/min(estimates) > 3., estimates
    record_property('margin:test_one_ulp_example_169cm_open_decision_follows_the_last_bits:2',
                    float(max(estimates)/min(estimates)))
    record_property('limit:test_one_ulp_example_169cm_open_decision_follows_the_last_bits:2',
                    float(3.0))
