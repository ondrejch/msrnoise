"""TASK-20261013-01 P4: pinned margin table for test_chi_prompt's short-slab gate.

First P4 conversion (card OQ-2: one module first so the pattern is reviewed
once). The gate pinned here is the short-slab shooting-vs-expm comparison of
``tests/test_chi_prompt.py::test_shooting_matches_expm`` at
``tests/test_chi_prompt.py:589`` (``gate = 1e-12`` on the short slab): two
exact solvers of the same BVP in different sign conventions, compared through
``_rel`` (worst group of ``max|a-ref|/max|ref|``). The gate follows the
physics (card F21) and is NOT changed by this file (card P4.4, F21).

Quantity compared (card P4.1): for each of the four problems
(``test_chi_prompt.PROBLEMS``), the worst ``_rel`` over the short-slab
triangle cases (every ``ALL_OMEGAS`` at ``L = _short(w)``: 30 cm, 20 cm at
1e3 rad/s) -- exactly the quantity the gated test asserts per case.

Measurement (card P4.1, P4.7): owl, tree ``2fe18b0``, 2026-10-14, serial
(one cell at a time, never concurrent). Kernels: native (SkylakeX on owl;
corename verified SkylakeX on both bundled BLAS libs), ``OPENBLAS_CORETYPE``
Haswell and SandyBridge (corenames Haswell / Sandybridge on both libs; Zen
is not a fourth kernel in this OpenBLAS build -- card F4). Thread counts 1,
4 and 6 (card P4.1: 1 and 4 per the ``test_chi_prompt.py:559`` /
``test_record_2g.py:16`` sweep, plus 6 for the harness's own setting), set
via ``OPENBLAS_NUM_THREADS``/``OMP_NUM_THREADS`` (with the MKL/NUMEXPR/
VECLIB/BLIS companions at the same value). Each cell re-measured twice,
bitwise identical. Raw rows under
``00runs/tmp/TASK-20261013-01/P4/test-author/1/sweep/cell_*.json``.

Margin table, gate 1e-12 (values: worst _rel per problem per cell):

- native x t=1: shipped 1.4242e-13, 3g 2.1710e-13, fuel-refl 9.8971e-14,
  two-chi 1.9483e-13 (worst 2.1710e-13, margin 4.61x)
- native x t=4: shipped 1.4243e-13, 3g 2.1465e-13, fuel-refl 9.8494e-14,
  two-chi 1.9483e-13 (worst 2.1465e-13, margin 4.66x)
- native x t=6: shipped 1.4243e-13, 3g 2.1465e-13, fuel-refl 9.8494e-14,
  two-chi 1.9483e-13 (worst 2.1465e-13, margin 4.66x)
- Haswell x t=1: shipped 1.0240e-13, 3g 1.9256e-13, fuel-refl 1.2924e-13,
  two-chi 2.6298e-13 (worst 2.6298e-13, margin 3.80x)
- Haswell x t=4: shipped 1.0240e-13, 3g 1.9365e-13, fuel-refl 1.2924e-13,
  two-chi 2.6298e-13 (worst 2.6298e-13, margin 3.80x)
- Haswell x t=6: shipped 1.0240e-13, 3g 1.9365e-13, fuel-refl 1.2924e-13,
  two-chi 2.6298e-13 (worst 2.6298e-13, margin 3.80x)
- SandyBridge x t=1: shipped 1.6145e-13, 3g 2.4243e-13, fuel-refl 1.1096e-13,
  two-chi 2.2156e-13 (worst 2.4243e-13, margin 4.12x)
- SandyBridge x t=4: shipped 1.6145e-13, 3g 2.4166e-13, fuel-refl 1.1033e-13,
  two-chi 2.1885e-13 (worst 2.4166e-13, margin 4.14x)
- SandyBridge x t=6: shipped 1.5860e-13, 3g 2.4166e-13, fuel-refl 1.1033e-13,
  two-chi 2.1885e-13 (worst 2.4166e-13, margin 4.14x)

Worst over all 9 cells: 2.6298e-13 (Haswell, two-chi, 20 cm, 1e3 rad/s),
margin 3.80x over the 1e-12 gate. Every cell clears the card's 3x rule
(P4.2): the pinned decision (error <= 1e-12 on the short slab) holds at
every measured kernel and thread count with margin >= 3.80x. Cross-check:
the 20 cm rows agree with the F5 owner-decision table quoted at
``test_chi_prompt.py:563-568`` (worst 2.63e-13, 3.8x margin); the per-cell
worsts above additionally cover the 30 cm short-slab cases, so they bound
every assertion the gate makes.

What this file asserts (card P4.7 kill matrix: a mutant breaking the table
must fail a test -- verified in scratch, see below):

- the required kernel x thread grid is pinned in full (no silent shrinkage);
- the live re-measurement holds the 3x margin (the pinned decision itself);
- the live re-measurement matches its pinned cell within DRIFT (drift
  detector: trips at 1.5x the pinned value, i.e. long before the 3x line);
- the sweep population cannot go stale silently (short-slab lengths and
  problem names are re-checked against the module under test).

Kill matrix (scratch, deleted after the run): M1 halves a pinned
two-chi cell -> the cell-match test fails; M2 inflates the live measure
10x -> the 3x-margin test fails. The unmutated file passes on both kernels.

This file does not remove ``tests/test_chi_prompt.py`` from the scoped leg:
that edit is ``scripts/kernel_set.py`` (implementer-owned) and is reported
with the evidence, not made here.
"""
from __future__ import annotations

import os

import pytest

import test_chi_prompt as cp
from msrnoise import mesh

#: The short-slab gate of tests/test_chi_prompt.py:589. Restated, never
#: widened (card P4.4, F21): a conversion needing a looser gate is refused.
GATE_SHORT = 1e-12

#: The card's pinning factor (tests/test_record_2g.py:5-9, card P4.2, F5).
PIN_MARGIN = 3.0

#: Drift envelope over a pinned cell. The cells are bitwise deterministic
#: per (kernel, threads) on this host, so any multiplier above 1 only trips
#: on real drift; 1.5 trips long before the 3x line (worst pinned cell
#: 2.63e-13 x 1.5 = 3.9e-13, still far below the 1e-12 gate).
DRIFT = 1.5

#: Required grid (card P4.1): native / Haswell / SandyBridge x 1 / 4 / 6.
REQUIRED_KERNELS = ('native', 'Haswell', 'SandyBridge')
REQUIRED_THREADS = (1, 4, 6)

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

#: Pinned worst _rel per (kernel, threads) per problem, measured 2026-10-14
#: on owl at 2fe18b0 (see the module docstring for provenance).
PINNED: dict[tuple[str, int], dict[str, float]] = {
    ('native', 1): {
        'shipped': 1.4242460569509976e-13,
        '3g': 2.1709691074492665e-13,
        'fuel-refl': 9.8971208305029001e-14,
        'two-chi': 1.9483187315098694e-13,
    },
    ('native', 4): {
        'shipped': 1.4242550517286517e-13,
        '3g': 2.1464632584800884e-13,
        'fuel-refl': 9.8493900351377072e-14,
        'two-chi': 1.9483187315098694e-13,
    },
    ('native', 6): {
        'shipped': 1.4242550517286517e-13,
        '3g': 2.1464632584800884e-13,
        'fuel-refl': 9.8493900351377072e-14,
        'two-chi': 1.9483187315098694e-13,
    },
    ('Haswell', 1): {
        'shipped': 1.0239870806915859e-13,
        '3g': 1.9256306625702177e-13,
        'fuel-refl': 1.2924012884135291e-13,
        'two-chi': 2.6298440852043915e-13,
    },
    ('Haswell', 4): {
        'shipped': 1.0239870806915859e-13,
        '3g': 1.9364894865779140e-13,
        'fuel-refl': 1.2924012884135291e-13,
        'two-chi': 2.6298440852043915e-13,
    },
    ('Haswell', 6): {
        'shipped': 1.0239870806915859e-13,
        '3g': 1.9364894865779140e-13,
        'fuel-refl': 1.2924012884135291e-13,
        'two-chi': 2.6298440852043915e-13,
    },
    ('SandyBridge', 1): {
        'shipped': 1.6144833374545735e-13,
        '3g': 2.4243117260091211e-13,
        'fuel-refl': 1.1095897216213054e-13,
        'two-chi': 2.2156076982560557e-13,
    },
    ('SandyBridge', 4): {
        'shipped': 1.6144833374545735e-13,
        '3g': 2.4165878059465178e-13,
        'fuel-refl': 1.1033273653676121e-13,
        'two-chi': 2.1884981018301605e-13,
    },
    ('SandyBridge', 6): {
        'shipped': 1.5860008684398055e-13,
        '3g': 2.4165878059465178e-13,
        'fuel-refl': 1.1033273653676121e-13,
        'two-chi': 2.1884981018301605e-13,
    },
}


def _current_cell() -> tuple[str, int | None]:
    """The pinned-table key for this run: kernel from OPENBLAS_CORETYPE
    ('native' when unset; 'Zen' normalizes to 'Haswell' per card F4) and
    thread count from the thread variables (None when not set)."""
    kernel = os.environ.get('OPENBLAS_CORETYPE', 'native')
    if kernel == 'Zen':
        kernel = 'Haswell'  # card F4: Zen selects Haswell bitwise
    threads: int | None = None
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        try:
            threads = int(os.environ[var])
            break
        except (KeyError, ValueError):
            continue
    return kernel, threads


def measure_short_slab() -> dict[str, float]:
    """Worst _rel per problem over the short-slab triangle cases -- the
    same quantity, computed with the module's own helpers, that the sweep
    pinned and that the gated test asserts per case."""
    out = {}
    for name in cp.PROBLEMS:
        worst = 0.0
        for w in cp.ALL_OMEGAS:
            L = cp._short(w)
            assert L <= 30.0, (name, w, L)
            m = mesh.slab_1d(L, 20)
            worst = max(worst, cp._rel(cp._shoot(name, L, m, w),
                                       cp._expm(name, L, m, w)))
        out[name] = worst
    return out


def test_pinned_cells_cover_the_required_grid(record_property):
    """P4.1: the table pins native / Haswell / SandyBridge x 1 / 4 / 6 --
    a cell dropped silently is a lost pin, not a smaller table."""
    assert set(PINNED) == {(k, t) for k in REQUIRED_KERNELS
                           for t in REQUIRED_THREADS}, sorted(PINNED)
    _p3a_worst_1 = 0.0
    for cell, row in PINNED.items():
        assert sorted(row) == sorted(cp.PROBLEMS), cell
        assert all(0.0 < v < GATE_SHORT / PIN_MARGIN for v in row.values()), \
            (cell, row)
        _p3a_worst_1 = max(_p3a_worst_1,
                           max(float(PIN_MARGIN * v) for v in row.values()))
    record_property('margin:test_pinned_cells_cover_the_required_grid:1',
                    float(_p3a_worst_1))
    record_property('limit:test_pinned_cells_cover_the_required_grid:1',
                    float(GATE_SHORT))


def test_short_slab_holds_3x_margin(record_property):
    """P4.2: the pinned decision -- the live short-slab worst sits at
    least 3x inside the unchanged 1e-12 gate, on this kernel and thread
    count. Within 3x is not pinned: this test is what says so."""
    live = measure_short_slab()
    worst = max(live.values())
    assert worst <= GATE_SHORT / PIN_MARGIN, (live, GATE_SHORT)
    record_property('margin:test_short_slab_holds_3x_margin:1',
                    float(PIN_MARGIN * worst))
    record_property('limit:test_short_slab_holds_3x_margin:1',
                    float(GATE_SHORT))


def test_short_slab_matches_pinned_cell(record_property):
    """P4.7 drift detector: on a pinned (kernel, threads) cell the live
    re-measurement matches the table within DRIFT. Trips on real drift
    long before the 3x line is reached."""
    kernel, threads = _current_cell()
    if threads is None or (kernel, threads) not in PINNED:
        pytest.skip(f'run is not a pinned cell: kernel={kernel} '
                    f'threads={threads}')
    live = measure_short_slab()
    pinned = PINNED[(kernel, threads)]
    bad = {p: (live[p], pinned[p]) for p in pinned
           if live[p] > pinned[p] * DRIFT}
    assert not bad, (kernel, threads, bad)
    _p3a_worst_1 = max(float(live[p] / pinned[p]) for p in pinned)
    record_property('margin:test_short_slab_matches_pinned_cell:1',
                    float(_p3a_worst_1))
    record_property('limit:test_short_slab_matches_pinned_cell:1',
                    float(DRIFT))


def test_sweep_population_matches_module():
    """The pin's population cannot go stale silently: the short-slab
    lengths and problem names it covers are re-checked against the module
    under test. A new short length or problem fails here, and the table is
    re-measured -- never silently inherited."""
    assert GATE_SHORT == 1e-12
    assert sorted(PINNED[next(iter(PINNED))]) == sorted(cp.PROBLEMS)
    short_lengths = {cp._short(w) for w in cp.ALL_OMEGAS}
    assert short_lengths <= {20.0, 30.0}, short_lengths
    gated_short = [(n, L, w) for (n, L, w) in
                   [tuple(p.values) if hasattr(p, 'values') else p
                    for p in cp._TRIANGLE_CASES] if L <= 30.0]
    assert len(gated_short) == len(cp.PROBLEMS) * len(cp.ALL_OMEGAS), \
        len(gated_short)
