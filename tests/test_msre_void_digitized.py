"""TASK-20261025-07 phase RB (level b): ``scripts/msre_void_digitize.py`` and the seven
committed digitized YAMLs ``configs/void/msre_digitized/*.yaml``.

Independence: the references are the test author's own constructions. Synthetic page images are
drawn here with ``numpy`` from known pixel geometry (frame lines, ticks, staircases, symbols), so
the expected calibration, histogram levels, windows and flags follow from the construction and
the card (addendum of 2026-11-12, section G, and the owner rulings of 2026-11-13), never from
the digitizer's own output. Judged items DG-1..DG-4 are exercised by perturbing copies of the
committed YAMLs; the data-bound tests (private PDFs, poppler 24.02.0) re-render, re-read,
re-calibrate, re-survey and re-check and skip when the PDFs are absent.

- RB-D1  axis arithmetic, floors, the reading-uncertainty rule, constants (d = 15/128, bins 1..34).
- RB-D2  the piecewise x map (per-row gridline columns, linear extrapolation) against the affine one.
- RB-D3  tick calibration on a synthetic panel (shear, frame-line centers, excluded label, floors,
         unusable limit) for a log x/linear y and a linear x/log y panel.
- RB-D4  histogram reading on a synthetic staircase (centered window, riser immunity, ambiguity
         flags, the three-width rule, a bin with no step).
- RB-D5  symbol reading (dot, cross templates, callouts, exclude_from_refits, scores).
- RB-D6  error-bar ends.
- RB-D7  committed YAML content (node sets, counts, assignments, flags).
- RB-D8  ``check``: DG-1, DG-2 (1e-12), DG-3 pins, DG-4 (2u, flags, callouts, the two ruled dots).
- RB-D9  refusals of the CLI.
- RB-D10 data-bound: re-render, re-calibrate, re-read, survey, check against the PDFs.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_digitize.py'
DIGITIZED = ROOT / 'configs' / 'void' / 'msre_digitized'
IDS = ('tm2315_fig04', 'tm2315_fig07', 'tm2315_fig08', 'tm2315_fig10',
       'tm2318_fig03a', 'tm2318_fig09', 'tm2318_fig11')
PIN = {'ORNL-TM-2315.pdf': '44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9',
       'ORNL-TM-2318.pdf': '8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779'}


# The digitizer writes only under a 00runs/ directory, so the scratch of these tests lives
# under the repository's 00runs/ (unique per session, removed at teardown), whatever the
# pytest basetemp is (CI's is under /tmp).
class _VdFactory:
    def __init__(self, root):
        self.root = root
        self.n = 0

    def mktemp(self, name, numbered=True):
        self.n += 1
        d = self.root / f'{name}{self.n}'
        d.mkdir(parents=True)
        return d


@pytest.fixture(scope='session')
def _vd_root(request):
    import shutil
    import uuid
    parent = ROOT / '00runs' / 'tmp' / 'pytest-void-digitized'
    root = parent / uuid.uuid4().hex
    root.mkdir(parents=True)
    yield root
    if request.session.testsfailed == 0:        # a red session keeps its files
        shutil.rmtree(root, ignore_errors=True)
        try:
            parent.rmdir()                      # only when empty
        except OSError:
            pass


@pytest.fixture(scope='module')
def vd_factory(_vd_root):
    return _VdFactory(_vd_root / f'm{os.getpid()}')


@pytest.fixture
def tmp_path(_vd_root, request):
    import uuid
    d = _vd_root / f'{request.node.name[:40]}-{uuid.uuid4().hex[:8]}'
    d.mkdir(parents=True)
    return d


def _find(rel):
    for p in [ROOT, *ROOT.parents]:
        base = p if p.name == '00runs' else (p / '00runs')
        cand = base / rel
        if readable_dir(cand) or readable_file(cand):
            return cand
    return ROOT / '00runs' / rel


def _pdf_dir() -> Path:
    """The private PDF folder, probed at run time."""
    if os.environ.get('MSRNOISE_RB_PDF_DIR'):
        return Path(os.environ['MSRNOISE_RB_PDF_DIR'])
    return _find('data/lit/ornl-tm-2315-2318')


_spec = importlib.util.spec_from_file_location('msre_void_digitize_under_test', SCRIPT)
D = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = D
_spec.loader.exec_module(D)
P5B = D.P5B


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def rel(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)


# ===========================================================================
# RB-D1  axes, floors, uncertainty, constants
# ===========================================================================
LOG_F = dict(scale='log10', quantity='frequency')
LOG_O = dict(scale='log10', quantity='npsd')
LIN = dict(scale='linear', quantity='temperature')


def test_axis_value_log_and_linear():
    assert D.axis_value(LOG_F, 1000.0) == 3.0 and D.axis_value(LOG_O, 0.01) == -2.0
    assert D.axis_value(LIN, 1000.0) == 1000.0 and D.axis_value(LIN, -2.5) == -2.5
    assert D.from_axis(LOG_F, 3.0) == 1000.0 and D.from_axis(LIN, 12.5) == 12.5
    for v in (0.0123, 5.5):
        assert rel(D.from_axis(LOG_O, D.axis_value(LOG_O, v)), v, 1e-15)
    assert D.labeled_span(LIN, [0.0, 0.5, 2.0]) == 2.0
    assert rel(D.labeled_span(LOG_F, [1.0, 10.0, 1000.0]), 3.0, 1e-15)


def test_floors_limits_and_uncertainty_rule():
    assert D.floor_for(LOG_F, 3.0) == 0.01
    assert D.floor_for(LOG_O, 3.0) == 0.015
    assert D.floor_for(LIN, 8.0) == 0.005 * 8.0
    assert D.unusable_limit(LOG_F, 3.0) == 0.05 and D.unusable_limit(LOG_O, 1.0) == 0.05
    assert D.unusable_limit(LIN, 8.0) == 0.005 * 8.0
    # u = max(floor, 2 r + w/2): the floor wins, the residual (factor 2) and width (half) win
    assert D.uncertainty(0.01, 0.001, 0.004) == 0.01
    assert rel(D.uncertainty(0.01, 0.006, 0.002), 2 * 0.006 + 0.001, 1e-15)
    assert rel(D.uncertainty(0.01, 0.0, 0.05), 0.025, 1e-15)
    assert D.uncertainty(0.015, 0.0045, 0.0) == 0.015              # 2 r = 0.009 < floor
    assert D.uncertainty(0.015, 0.0076, 0.0) == pytest.approx(0.0152)   # 2 r wins


def test_constants_of_the_card():
    assert D.BIN_WIDTH == Fraction(15, 128) and float(D.BIN_WIDTH) != 0.117
    assert (D.BIN_FIRST, D.BIN_LAST) == (1, 34)
    assert D.DPI == 300 and D.RECOMPUTE_TOL == 1e-12
    assert (D.LOG_FLOOR_FREQUENCY, D.LOG_FLOOR_OTHER, D.LINEAR_FLOOR_SHARE) == (0.01, 0.015, 0.005)
    assert (D.UNUSABLE_LOG, D.UNUSABLE_LINEAR_SHARE) == (0.05, 0.005)
    assert D.RENDER_PAGES == {'TM2315': (17, 22, 23, 27), 'TM2318': (20, 32, 41)}
    assert D.FIGURE_IDS == IDS
    assert D.SCHEMA == 'msrnoise-msre-void-digitized/1'
    assert D.SOURCES['TM2315']['sha256'] == PIN['ORNL-TM-2315.pdf']
    assert D.SOURCES['TM2318']['sha256'] == PIN['ORNL-TM-2318.pdf']


def test_bin_edges_are_centered_on_k_d():
    d = Fraction(15, 128)
    for k in (1, 2, 17, 34):
        lo, hi = D.bin_edges(k)
        assert isinstance(lo, Fraction) and hi - lo == d
        assert (lo + hi) / 2 == k * d                  # the drawn step is centered on k d
        assert lo == (k - Fraction(1, 2)) * d
    assert D.bin_edges(1) == (Fraction(15, 256), Fraction(45, 256))
    assert D.bin_edges(34)[1] == Fraction(69, 2) * Fraction(15, 128)


# ===========================================================================
# RB-D2  the piecewise x map
# ===========================================================================
def _panel_for_map(tilt=0.0, x_map='piecewise'):
    """Gridlines at X = 0, 1, 2, 4 (labeled), columns 100, 310, 480, 900 at row 100, tilted by
    ``tilt`` px per row; the affine map is the least-squares one through the same points."""
    cols0 = [100.0, 310.0, 480.0, 900.0]
    xs = [0.0, 1.0, 2.0, 4.0]
    rows = [100.0, 500.0]
    pts_ = []
    for X, c in zip(xs, cols0):
        for r in rows:
            pts_.append(dict(x_value=X, y_value=1.0, px=c + tilt * (r - 100.0), py=r,
                             x=X, y=0.0))
    cx, _, _, _ = P5B.fit_map([(p['px'], p['py'], p['x'], 0.0) for p in pts_])
    return dict(x=LIN, y=LOG_O, x_map=x_map,
                calibration=dict(points=pts_, map=dict(x=cx, y=[0.0, 0.0, 0.0])))


def _col_at(X, py, tilt, cols0=(100.0, 310.0, 480.0, 900.0), xs=(0.0, 1.0, 2.0, 4.0)):
    """The test author's exact column of axis x ``X`` at row ``py``: piecewise linear between
    gridlines (the end segments extend), each gridline tilted."""
    cols = [c + tilt * (py - 100.0) for c in cols0]
    if X <= xs[1]:
        i = 0
    elif X <= xs[2]:
        i = 1
    else:
        i = 2
    return cols[i] + (cols[i + 1] - cols[i]) * (X - xs[i]) / (xs[i + 1] - xs[i])


@pytest.mark.parametrize('tilt', [0.0, 0.02])
def test_piecewise_map_matches_the_hand_interpolation(tilt):
    pan = _panel_for_map(tilt)
    for py in (100.0, 250.0, 420.0):
        for X in (-0.3, 0.0, 0.4, 1.0, 1.7, 2.0, 3.0, 4.0, 4.6):
            px = _col_at(X, py, tilt)
            assert abs(D.map_x(pan, px, py) - X) < 1e-12, (X, py)
            assert abs(D.pixel_for_x(pan, X, py) - px) < 1e-9, (X, py)


def test_piecewise_map_differs_from_affine_and_extrapolates_linearly():
    pan = _panel_for_map(0.0)
    aff = _panel_for_map(0.0, x_map='affine')
    # between gridlines the two maps differ by many pixels' worth of axis units
    px = 395.0                                         # halfway between columns 310 and 480
    assert abs(D.map_x(pan, px, 250.0) - 1.5) < 1e-12
    assert abs(D.map_x(aff, px, 250.0) - 1.5) > 0.01
    # an omitted x_map is the affine map of the calibration
    p2 = _panel_for_map(0.0)
    del p2['x_map']
    assert D.map_x(p2, px, 250.0) == D.map_x(aff, px, 250.0)
    # outside the outermost gridlines: the end segments' slopes (not a constant)
    assert abs(D.map_x(pan, 50.0, 250.0) - (-50.0 / 210.0)) < 1e-12
    assert abs(D.map_x(pan, 1000.0, 250.0) - (4.0 + 100.0 * 2.0 / 420.0)) < 1e-12


def test_piecewise_map_follows_the_row():
    """Tilted gridlines: the same column maps to different x at different rows."""
    pan = _panel_for_map(0.05)
    a = D.map_x(pan, 400.0, 100.0)
    b = D.map_x(pan, 400.0, 500.0)
    assert abs(a - b) > 0.05
    assert abs(a - (1.0 + (400.0 - 310.0) / 170.0)) < 1e-12


# ===========================================================================
# RB-D3  tick calibration on a synthetic panel
# ===========================================================================
H, W = 540, 720
XL, XR, YT, YB = 60, 640, 40, 480


def _blank():
    return np.full((H, W), 255, np.uint8)


def _frame(img):
    for r in (YT, YB):
        img[r - 1:r + 2, XL - 1:XR + 2] = 0
    for c in (XL, XR):
        img[YT - 1:YB + 2, c - 1:c + 2] = 0


def _xtick(img, c_bottom, shear=4, length=20):
    img[YB - length:YB, c_bottom - 1:c_bottom + 2] = 0
    img[YT:YT + length, c_bottom + shear - 1:c_bottom + shear + 2] = 0


def _ytick(img, r_left, shear=2, length=20):
    img[r_left - 1:r_left + 2, XL:XL + length] = 0
    img[r_left + shear - 1:r_left + shear + 2, XR - length:XR] = 0


def _tick_panel_a(hint_error=3):
    """x log10 (frequency) 1, 10, 100 at columns 160, 360, 560 (bottom), +4 px at the top;
    y linear 0, 5, 10 at rows 420, 300, 180 (left), +2 px at the right."""
    img = _blank()
    _frame(img)
    for c in (160, 360, 560):
        _xtick(img, c)
    for r in (420, 300, 180):
        _ytick(img, r)
    panel = dict(id='a', x=dict(scale='log10', quantity='frequency', unit='cps'),
                 y=dict(scale='linear', quantity='temperature', unit='K'),
                 ticks=dict(frame_px=[XL + hint_error, YT + hint_error, XR - hint_error,
                                      YB - hint_error],
                            x=[[1, 158], [10, 363], [100, 557]],
                            y=[[0.0, 423], [5.0, 297], [10.0, 182]]))
    return img, panel


def _truth_a(px, py):
    xa = (px - 160.0 - 4.0 * (YB - py) / (YB - YT)) / 200.0
    yv = (420.0 + 2.0 * (px - XL) / (XR - XL) - py) / 24.0
    return xa, yv


def test_tick_calibration_log_x_linear_y_with_shear_and_misplaced_frame_hints():
    img, panel = _tick_panel_a()
    cal = D.calibrate_ticks(img, panel)
    assert cal['kind'] == 'ticks' and cal['usable'] is True
    assert len(cal['points']) == 12
    assert cal['axis_units'] == dict(x='log10', y='linear')
    # the fitted maps reproduce the construction anywhere in the frame (shear included)
    for px, py in [(100.0, 100.0), (300.0, 250.0), (600.0, 460.0), (200.0, 60.0), (630.0, 430.0)]:
        xa, yv = _truth_a(px, py)
        assert abs(P5B.apply_map(cal['map']['x'], px, py) - xa) < 2e-3
        assert abs(P5B.apply_map(cal['map']['y'], px, py) - yv) < 2e-3 * 10
    assert cal['residual_rms']['x'] < 2e-3 and cal['residual_rms']['y'] < 0.02
    # the frame-line center (not the spec's frame hint) is the other coordinate of every tick point
    for p in cal['points']:
        if p['axis'] == 'x':
            assert abs(p['py'] - (YB if p['side'] == 'bottom' else YT)) < 0.2
            assert abs(p['px'] - (160 + 200 * math.log10(p['value']) +
                                  (4 if p['side'] == 'top' else 0))) < 0.2
            assert p['a'] == math.log10(p['value'])               # decades, log axis
        else:
            assert abs(p['px'] - (XL if p['side'] == 'left' else XR)) < 0.2
            assert abs(p['py'] - (420 - 24 * p['value'] + (2 if p['side'] == 'right' else 0))) < 0.2
            assert p['a'] == p['value']                            # axis units, linear axis
    # floors and limits: frequency log 0.01; linear 0.5 % of the labeled span (10)
    assert cal['floor']['x'] == 0.01 and cal['floor']['y'] == 0.005 * 10.0
    assert cal['unusable_limit']['x'] == 0.05 and cal['unusable_limit']['y'] == 0.005 * 10.0
    assert cal['labeled_span']['x'] == 2.0 and cal['labeled_span']['y'] == 10.0
    # each side of each tick is located: both sides present for every labeled tick
    assert sorted((p['axis'], p['value'], p['side']) for p in cal['points']) == sorted(
        [('x', v, s) for v in (1, 10, 100) for s in ('bottom', 'top')]
        + [('y', v, s) for v in (0.0, 5.0, 10.0) for s in ('left', 'right')])


def test_tick_calibration_linear_x_log_y_and_the_excluded_label():
    img = _blank()
    _frame(img)
    for c in (160, 360, 560):
        _xtick(img, c)
    _xtick(img, 460)                                     # the misprinted label's tick
    for r in (420, 300, 180):
        _ytick(img, r)
    panel = dict(id='b', x=dict(scale='linear', quantity='frequency', unit='cps'),
                 y=dict(scale='log10', quantity='npsd', unit='-'),
                 ticks=dict(frame_px=[XL, YT, XR, YB], x=[[0.0, 160], [1.0, 360], [2.0, 560]],
                            y=[[1.0, 420], [10.0, 300], [100.0, 180]],
                            labels_excluded=[dict(printed='99', hint_px=460, reason='misprint')]))
    cal = D.calibrate_ticks(img, panel)
    assert len(cal['points']) == 12                       # the excluded label is not a point
    assert all(p['value'] != 99 for p in cal['points'])
    # the floor is 0.5 % of the span of the LISTED labels (2), not of the excluded one
    assert cal['labeled_span']['x'] == 2.0 and cal['floor']['x'] == 0.005 * 2.0
    assert cal['floor']['y'] == 0.015                                # a log axis other than frequency
    assert cal['unusable_limit']['x'] == 0.005 * 2.0
    ex = cal['labels_excluded'][0]
    assert ex['printed'] == '99' and abs(ex['fitted_value'] - 1.5) < 5e-3
    assert abs(ex['px'] - 460.0) < 0.2
    # the linear x axis is mapped linearly, the log y axis in decades
    xa = P5B.apply_map(cal['map']['x'], 260.0, 300.0)
    assert abs(xa - 0.5) < 5e-3 * 2
    assert abs(P5B.apply_map(cal['map']['y'], 100.0, 360.0) - 0.5) < 0.01


def test_unusable_panel_is_judged_against_the_limit():
    img = _blank()
    _frame(img)
    for c in (160, 360, 500, 560):                      # 1, 10, 100, 1000 would be 200 px/decade
        _xtick(img, c)
    for r in (420, 300, 180):
        _ytick(img, r)
    panel = dict(id='c', x=dict(scale='log10', quantity='frequency', unit='cps'),
                 y=dict(scale='linear', quantity='temperature', unit='K'),
                 ticks=dict(frame_px=[XL, YT, XR, YB], x=[[1, 160], [10, 360], [100, 500],
                                                         [1000, 560]],
                            y=[[0.0, 420], [5.0, 300], [10.0, 180]]))
    cal = D.calibrate_ticks(img, panel)
    assert cal['residual_rms']['x'] > 0.05 and cal['usable'] is False


def test_calibrate_panel_refuses_inconsistent_specs():
    img, panel = _tick_panel_a()
    bad = copy.deepcopy(panel)
    bad['gridlines'] = dict(x=[], y=[])
    with pytest.raises(D.UsageError):
        D.calibrate_panel(img, bad)
    bad = copy.deepcopy(panel)
    del bad['ticks']
    with pytest.raises(D.UsageError):
        D.calibrate_panel(img, bad)
    bad = copy.deepcopy(panel)
    bad['x']['scale'] = 'ln'
    with pytest.raises(D.UsageError):
        D.calibrate_panel(img, bad)
    bad = copy.deepcopy(panel)
    bad['ticks']['x'] = bad['ticks']['x'][:1]
    with pytest.raises(D.UsageError):
        D.calibrate_panel(img, bad)
    bad = copy.deepcopy(panel)
    bad['ticks']['x'][0] = [1, 100]                      # a hint off every tick: not found
    with pytest.raises(D.UsageError):
        D.calibrate_panel(img, bad)


# ===========================================================================
# RB-D4  histogram reading on a synthetic staircase
# ===========================================================================
PX_BREAKS = [50.0, 255.0, 448.0, 657.0, 850.0]          # columns of the gridlines X = 0, 1, 2, 3, 4
HW, HH = 900, 700


def _hist_cal(piecewise):
    cx, _, _, _ = P5B.fit_map([(c, r, float(i), 0.0) for i, c in enumerate(PX_BREAKS)
                               for r in (100.0, 600.0)])
    pts_ = [dict(x_value=float(i), y_value=1.0, px=c, py=r, x=float(i), y=0.0)
            for i, c in enumerate(PX_BREAKS) for r in (100.0, 600.0)]
    return dict(points=pts_, map=dict(x=cx, y=[5.0, 0.0, -0.01]),
                floor=dict(x=0.0005, y=0.015), residual_rms=dict(x=1e-4, y=0.002),
                labeled_span=dict(x=4.0, y=3.0))


def _col_of(X):
    """The author's exact piecewise column of the axis value X (cps)."""
    i = min(max(int(math.floor(X)), 0), 3)
    return PX_BREAKS[i] + (PX_BREAKS[i + 1] - PX_BREAKS[i]) * (X - i)


def _staircase(levels, rows_shift=None, slanted=(), draw_from=1):
    """A 3 px thick staircase: bin k's step spans [(k - 1/2) d, (k + 1/2) d] at row levels[k]."""
    img = np.zeros((HH, HW), bool)
    d = 15.0 / 128.0
    prev = None
    for k in range(draw_from, 35):
        c0 = int(round(_col_of((k - 0.5) * d)))
        c1 = int(round(_col_of((k + 0.5) * d)))
        r = levels[k]
        if k in slanted:
            for c in range(c0, c1 + 1):
                rr = int(round(r + (c - c0) * 28.0 / (c1 - c0)))
                img[rr - 1:rr + 2, c] = True
        else:
            img[r - 1:r + 2, c0:c1 + 1] = True
        if prev is not None:                              # the riser at the bin boundary
            a, b = sorted((prev, r))
            img[a - 1:b + 2, c0 - 1:c0 + 2] = True
        prev = r
    return img


def _levels_a():
    return {k: 150 + (60 if k % 2 else 0) + 2 * k for k in range(1, 35)}


def _hist_panel(piecewise=True, two=True, level_b=None, ambiguous_hints=None):
    la = _levels_a()
    lb = level_b or {k: la[k] + 120 for k in la}
    hist = lambda hid, lev, first: dict(
        id=hid, hints=[[k, (None if (k == 1 and first) else lev[k] + (4 if k % 3 == 0 else -3))]
                       for k in range(1, 35)])
    hs = [hist('hi', la, True)]
    if two:
        hs.append(hist('lo', lb, False))
    pan = dict(id='h', x=dict(scale='linear', quantity='frequency', unit='cps'),
               y=dict(scale='log10', quantity='npsd', unit='-'),
               calibration=_hist_cal(piecewise), histograms=hs)
    if piecewise:
        pan['x_map'] = 'piecewise'
    return pan, la, lb


def _read_hists(pan, la, lb, slanted_b=(), lb_draw=None):
    img = _staircase(la, draw_from=2)
    if len(pan['histograms']) > 1:
        img |= _staircase(lb_draw or lb, slanted=slanted_b)
    D.read_histograms(pan, img, (0, 0, HW - 1, HH - 1))
    return pan


@pytest.mark.parametrize('piecewise', [True, False])
def test_histogram_levels_windows_and_values(piecewise):
    if piecewise:
        pan, la, lb = _hist_panel(True)
    else:
        # an affine map fitted to the same gridlines: the staircase is then drawn with the
        # affine columns (the map is part of the panel), so only the read-out is judged
        pan, la, lb = _hist_panel(False)
    if not piecewise:
        cx = pan['calibration']['map']['x']

        def col(X):
            return -(cx[0] - X) / cx[1]
        globals()['_col_of_saved'] = _col_of
        globals()['_col_of'] = col
    try:
        _read_hists(pan, la, lb)
    finally:
        if not piecewise:
            globals()['_col_of'] = globals()['_col_of_saved']
    d = Fraction(15, 128)
    for hist, lev in zip(pan['histograms'], (la, lb)):
        assert [b['k'] for b in hist['bins']] == list(range(1, 35))
        for b in hist['bins']:
            k = b['k']
            lo, hi = (k - Fraction(1, 2)) * d, (k + Fraction(1, 2)) * d
            assert b['x_lo'] == float(lo) and b['x_hi'] == float(hi)
            if k == 1 and hist['id'] == 'hi':
                continue
            assert b['py'] == float(lev[k]), (hist['id'], k)         # the run center, not a riser
            assert rel(b['y'], (500.0 - lev[k]) / 100.0, 1e-12)
            assert rel(b['y_value'], 10 ** b['y'], 1e-12)
            assert abs(D.map_x(pan, b['px'], b['py']) - float((lo + hi) / 2)) < 1e-9
            # central half of the bin: [(k - 1/4) d, (k + 1/4) d] (a window straddling a riser
            # would sweep the neighboring level)
            if piecewise:
                q = float(d) / 4
                assert b['columns'] == [math.ceil(_col_of(float(k * d) - q)),
                                        math.floor(_col_of(float(k * d) + q))]
            assert b['n_found'] == b['n_columns'] and b['ambiguous'] is False, (hist['id'], k)
            assert b['spread_px'] == 0.0
    assert pan['histograms'][0]['reading']['line_width_px'] == 3.0
    assert pan['histograms'][0]['reading']['bin_width'] == '15/128'
    assert pan['histograms'][0]['reading']['bins_read'] == [1, 34]


def test_histogram_uncertainty_follows_the_rule():
    pan, la, lb = _hist_panel(True)
    _read_hists(pan, la, lb)
    rd = pan['histograms'][0]['reading']
    cal = pan['calibration']
    sx = math.hypot(cal['map']['x'][1], cal['map']['x'][2])
    sy = math.hypot(cal['map']['y'][1], cal['map']['y'][2])
    assert rel(rd['line_width_axis']['x'], 3.0 * sx, 1e-12) and rel(rd['line_width_axis']['y'], 3 * sy)
    assert rel(rd['uncertainty']['x'], max(0.0005, 2 * 1e-4 + 1.5 * sx), 1e-12)
    assert rel(rd['uncertainty']['y'], max(0.015, 2 * 0.002 + 1.5 * sy), 1e-12)


def test_histogram_level_is_the_median_of_the_run_centers():
    pan, la, lb = _hist_panel(True, two=False)
    img = _staircase(la, draw_from=2)
    k = 20
    d = 15.0 / 128.0
    c0 = int(round(_col_of((k - 0.5) * d)))
    c1 = int(round(_col_of((k + 0.5) * d)))
    img[la[k] - 1:la[k] + 2, c0:c1 + 1] = False
    rows = {c: int(round(la[k] + (c - c0) * 8.0 / (c1 - c0))) for c in range(c0, c1 + 1)}
    for c, r in rows.items():
        img[r - 1:r + 2, c] = True
    D.read_histograms(pan, img, (0, 0, HW - 1, HH - 1))
    b = pan['histograms'][0]['bins'][k - 1]
    cols = range(b['columns'][0], b['columns'][1] + 1)
    centers = [rows[c] for c in cols]
    assert b['ambiguous'] is False and 0 < max(centers) - min(centers) <= 6
    assert b['py'] == float(np.median(centers)) and b['py'] != float(centers[0])
    assert b['spread_px'] == float(max(centers) - min(centers))


def test_histogram_bin_with_no_step_is_flagged_never_replaced():
    pan, la, lb = _hist_panel(True)
    _read_hists(pan, la, lb)
    b1 = pan['histograms'][0]['bins'][0]
    assert b1['k'] == 1 and b1['ambiguous'] is True and 'px' not in b1 and b1['n_found'] == 0
    assert 'digitizer:' in b1['reason']
    b2 = pan['histograms'][0]['bins'][1]
    assert b2['ambiguous'] is False and b2['py'] == float(la[2])       # not the neighbor's level


def test_histogram_slanted_run_is_flagged_as_not_one_horizontal_run():
    pan, la, lb = _hist_panel(True)
    _read_hists(pan, la, lb, slanted_b=(7,))
    b7 = pan['histograms'][1]['bins'][6]
    assert b7['ambiguous'] is True and 'not one horizontal run' in b7['reason']
    assert b7['spread_px'] > 2 * 3.0
    assert pan['histograms'][1]['bins'][5]['ambiguous'] is False
    assert pan['histograms'][1]['bins'][7]['ambiguous'] is False


def test_histogram_spectra_within_three_widths_are_both_flagged():
    la = _levels_a()
    lb = {k: la[k] + 120 for k in la}
    lb[12] = la[12] + 5          # 5 px < 3 x 3 px: both ambiguous
    lb[13] = la[13] + 12         # 12 px > 9 px: not
    lb[14] = la[14] + 8.0 and la[14] + 8   # 8 px < 9 px: both
    pan, _, _ = _hist_panel(True, level_b=lb)
    _read_hists(pan, la, lb)
    ha, hb = pan['histograms']
    for k in (12, 14):
        for h in (ha, hb):
            b = h['bins'][k - 1]
            assert b['ambiguous'] is True and 'line widths' in b['reason'], (h['id'], k)
    for h in (ha, hb):
        b = h['bins'][12]
        assert b['ambiguous'] is False, (h['id'], 13)
    assert ha['bins'][11]['reason'].startswith('spectra hi and lo within')
    assert ha['bins'][0]['k'] == 1


def test_histogram_requires_one_hint_per_bin_and_a_linear_axis():
    pan, la, lb = _hist_panel(True, two=False)
    img = _staircase(la, draw_from=2)
    bad = copy.deepcopy(pan)
    bad['histograms'][0]['hints'] = bad['histograms'][0]['hints'][1:]              # k = 2..34
    with pytest.raises(D.UsageError):
        D.read_histograms(bad, img, (0, 0, HW - 1, HH - 1))
    bad = copy.deepcopy(pan)
    bad['histograms'][0]['hints'] = [[k - 1, r] for k, r in bad['histograms'][0]['hints']]
    with pytest.raises(D.UsageError):                                               # k = 0..33
        D.read_histograms(bad, img, (0, 0, HW - 1, HH - 1))
    bad = copy.deepcopy(pan)
    bad['x']['scale'] = 'log10'
    with pytest.raises(D.UsageError):
        D.read_histograms(bad, img, (0, 0, HW - 1, HH - 1))


# ===========================================================================
# RB-D5  symbols
# ===========================================================================
def test_symbol_templates_dot_and_cross():
    dot = D.symbol_template(dict(shape='dot', diameter_px=9))
    ref = P5B.symbol_template(dict(shape='circle', diameter_px=9, filled=True))
    assert dot.shape == ref.shape and (dot == ref).all()
    n = dot.shape[0]
    c = (n - 1) // 2
    yy, xx = np.mgrid[0:n, 0:n]
    assert ((np.hypot(xx - c, yy - c) <= 4.5) == (dot > 0)).all()
    cross = D.symbol_template(dict(shape='cross', diameter_px=17, stroke_px=5))
    assert cross.shape[0] == cross.shape[1] and cross.shape[0] % 2 == 1
    n = cross.shape[0]
    c = (n - 1) // 2
    assert cross[c, c] == 1.0
    assert (cross == cross.T).all() and (cross == cross[::-1, :]).all() and (cross == cross[:, ::-1]).all()
    assert cross[c + 8, c + 8] == 1.0 and cross[c - 8, c + 8] == 1.0     # the diagonal bars reach the box corners
    assert cross[c, c + 8] == 0.0 and cross[c + 8, c] == 0.0             # not the axes
    assert cross[c, c + 5] == 0.0 and cross[c + 5, c + 5] == 1.0
    # the other shapes are the P5b templates, unchanged
    for sym in (dict(shape='triangle', diameter_px=24, stroke_px=3), dict(shape='square', diameter_px=27,
                                                                          stroke_px=5, filled=False)):
        assert (D.symbol_template(sym) == P5B.symbol_template(sym)).all()
    with pytest.raises(Exception):
        D.symbol_template(dict(shape='blob', diameter_px=9))


def _sym_panel(assign=None, sym=None, hints=None):
    cal = dict(points=[], map=dict(x=[0.0, 0.01, 0.0], y=[3.0, 0.0, -0.01]),
               floor=dict(x=0.0005, y=0.015), residual_rms=dict(x=1e-4, y=0.002),
               labeled_span=dict(x=4.0, y=3.0))
    pset = dict(id='dots', symbol=sym or dict(shape='dot', diameter_px=9),
                hints=hints or [[100, 200], [220, 150], [300, 260, 'hand note']])
    if assign is not None:
        pset['assign'] = assign
    return dict(id='s', x=dict(scale='linear', quantity='frequency', unit='cps'),
                y=dict(scale='log10', quantity='npsd', unit='-'), calibration=cal,
                point_sets=[pset]), pset


def _disk(img, cx, cy, d=9):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    img[np.hypot(xx - cx, yy - cy) <= d / 2.0] = True


def test_read_points_dots_with_assignments_callouts_and_exclusions():
    img = np.zeros((400, 500), bool)
    for cx, cy in ((100, 200), (220, 150), (300, 260)):
        _disk(img, cx, cy)
    assign = [dict(scheme='cabs', frequency_cps='0.025', role='value', exclude_from_refits='ruling'),
              dict(scheme='analog', frequency_cps='0.050', role='value'),
              dict(scheme='analog', frequency_cps='0.025', role='callout', arrow_to='dots[1]')]
    pan, ps = _sym_panel(assign)
    res = D.read_points(pan, ps, img, 3.0)
    p = res['points']
    for q, (cx, cy) in zip(p, ((100, 200), (220, 150), (300, 260))):
        assert abs(q['px'] - cx) < 0.5 and abs(q['py'] - cy) < 0.5
        assert q['match_score'] > 0.9
        assert rel(q['x_value'], 0.01 * q['px'], 1e-12) and rel(q['x'], 0.01 * q['px'], 1e-12)
        assert rel(q['y'], 3.0 - 0.01 * q['py'], 1e-12) and rel(q['y_value'], 10 ** q['y'], 1e-12)
    assert p[0]['ambiguous'] is False and p[0]['exclude_from_refits'] == 'ruling'
    assert p[0]['scheme'] == 'cabs' and p[0]['frequency_cps'] == '0.025' and p[0]['role'] == 'value'
    assert 'exclude_from_refits' not in p[1] and p[1]['ambiguous'] is False
    # a callout is stored flagged, with the reason naming its arrow target; a hand note is a reason
    assert p[2]['ambiguous'] is True and p[2]['role'] == 'callout' and p[2]['arrow_to'] == 'dots[1]'
    assert 'callout' in p[2]['reason'] and 'dots[1]' in p[2]['reason'] and 'hand note' in p[2]['reason']
    u = res['reading']['uncertainty']
    assert rel(u['x'], max(0.0005, 2e-4 + 1.5 * 0.01), 1e-12) and rel(u['y'], max(0.015, 0.004 + 0.015), 1e-12)
    # one assign entry per hint
    pan, ps = _sym_panel(assign[:2])
    with pytest.raises(D.UsageError):
        D.read_points(pan, ps, img, 3.0)


def test_read_points_low_score_is_flagged_and_crosses_are_found():
    img = np.zeros((400, 500), bool)
    _disk(img, 100, 200)                                   # the second hint has no symbol
    pan, ps = _sym_panel(hints=[[100, 200], [220, 150]])
    res = D.read_points(pan, ps, img, 3.0)
    assert res['points'][0]['ambiguous'] is False
    assert res['points'][1]['ambiguous'] is True and 'template score' in res['points'][1]['reason']
    # a cross at a known center
    sym = dict(shape='cross', diameter_px=17, stroke_px=5)
    t = D.symbol_template(sym)
    img = np.zeros((400, 500), bool)
    n = t.shape[0]
    img[180 - n // 2:180 - n // 2 + n, 240 - n // 2:240 - n // 2 + n] = t > 0
    pan, ps = _sym_panel(sym=sym, hints=[[242, 178]])
    q = D.read_points(pan, ps, img, 3.0)['points'][0]
    assert abs(q['px'] - 240) < 0.3 and abs(q['py'] - 180) < 0.3 and q['ambiguous'] is False


# ===========================================================================
# RB-D6  error-bar ends
# ===========================================================================
def test_bar_ends_read_cap_row_and_bar_column_and_flag_a_gridline():
    img = np.full((400, 500), 255, np.uint8)
    img[100 - 1:100 + 2, 200 - 12:200 + 13] = 0           # upper cap at row 100
    img[100:160, 200 - 1:200 + 2] = 0                     # the bar
    img[160 - 1:160 + 2, 200 - 12:200 + 13] = 0           # lower cap at row 160
    pts_ = [dict(px=0.0, py=162.0, x_value=1.0, y_value=1.0, x=0.0, y=0.0)]    # a gridline near the lower cap
    cal = dict(points=pts_, map=dict(x=[0.0, 0.01, 0.0], y=[3.0, 0.0, -0.01]),
               floor=dict(x=0.0005, y=0.015), residual_rms=dict(x=1e-4, y=0.002),
               labeled_span=dict(x=4.0, y=3.0))
    pan = dict(id='b', x=dict(scale='linear', quantity='a', unit='-'),
               y=dict(scale='linear', quantity='b', unit='-'), calibration=cal,
               bar_ends=[dict(id='bars', of_set='s', hints=[[0, 'upper', 203, 102],
                                                           [0, 'lower', 197, 157, 'overlapping']])])
    D.read_bar_ends(pan, img)
    up, lo = pan['bar_ends'][0]['ends']
    assert abs(up['py'] - 100.0) < 0.2 and abs(up['px'] - 200.0) < 0.2 and up['ambiguous'] is False
    assert abs(lo['py'] - 160.0) < 0.2 and lo['ambiguous'] is True
    assert 'gridline' in lo['reason'] and 'overlapping' in lo['reason']
    assert rel(up['y'], 3.0 - 0.01 * up['py'], 1e-12)
    bad = copy.deepcopy(pan)
    bad['bar_ends'][0]['hints'] = [[0, 'middle', 203, 102]]
    with pytest.raises(D.UsageError):
        D.read_bar_ends(bad, img)


# ===========================================================================
# RB-D7  committed YAML content
# ===========================================================================
def _load(fid):
    return yaml.safe_load((DIGITIZED / f'{fid}.yaml').read_text())


def test_committed_files_set_and_headers():
    assert sorted(p.stem for p in DIGITIZED.glob('*.yaml')) == sorted(IDS)
    for fid in IDS:
        doc = _load(fid)
        assert doc['format'] == 'msrnoise-msre-void-digitized/1' and doc['id'] == fid
        assert doc['msrnoise_values_seen'] is False
        src = doc['source']
        assert src['sha256'] in PIN.values() and src['file'] in PIN
        assert PIN[src['file']] == src['sha256']
        assert doc['render']['dpi'] == 300 and doc['render']['tool'] == 'pdftoppm'
        assert doc['render']['poppler_version'] == '24.02.0'
        assert doc['uncertainty_rule']['floors'] == dict(
            log_frequency_decade=0.01, log_other_decade=0.015, linear_share_of_labeled_span=0.005)
        assert all(not p['calibration'].get('pending') for p in doc['panels'])
        assert all('pending' not in p for p in doc['panels'])      # no panel stopped (DG-1, P3 V3)
        for p in doc['panels']:
            assert p['calibration']['usable'] is True
    pages = {fid: sorted(p['pdf_page'] for p in _load(fid)['panels']) for fid in IDS}
    assert pages == {'tm2315_fig04': [17], 'tm2315_fig07': [22], 'tm2315_fig08': [23],
                     'tm2315_fig10': [27], 'tm2318_fig03a': [20], 'tm2318_fig09': [32],
                     'tm2318_fig11': [41]}


def test_committed_fig10_symbols_curves_and_bars():
    p = _load('tm2315_fig10')['panels'][0]
    sets = {s['id']: s for s in p['point_sets']}
    assert len(sets['v0_0']['points']) == 6 and len(sets['v0_0p1']['points']) == 6      # the 12 symbols
    nodes = {c['id']: c for c in p['curves']}
    assert nodes['v0_0']['nodes']['values'] == [0.005 * i for i in range(1, 11)] or \
        np.allclose(nodes['v0_0']['nodes']['values'], [0.005 * i for i in range(1, 11)], atol=1e-15)
    assert np.allclose(nodes['v0_0p1']['nodes']['values'], [0.005, 0.010, 0.015, 0.020], atol=1e-15)
    assert len(nodes['v0_0']['reading']['nodes']) == 10 and len(nodes['v0_0p1']['reading']['nodes']) == 4
    # linear axes; V in vol % (values of order 0.01-0.2), x the scaled NPSD-bar (3.7e-6 not applied)
    assert p['x']['scale'] == 'linear' and p['y']['scale'] == 'linear' and p['y']['unit'] == 'vol %'
    for s in sets.values():
        for q in s['points']:
            assert 0.0 < q['x_value'] < 0.06 and -0.05 < q['y_value'] < 0.3
    # bar ends only for the V0 = 0 symbols
    assert len(p['bar_ends']) == 1 and p['bar_ends'][0]['of_set'] == 'v0_0'
    assert {e['point'] for e in p['bar_ends'][0]['ends']} <= set(range(1, 7)) | set(range(0, 6))
    for s in sets.values():
        u = s['reading']['uncertainty']
        assert u['x'] >= 0.005 * p['calibration']['labeled_span']['x'] - 1e-15
        assert u['y'] >= 0.005 * p['calibration']['labeled_span']['y'] - 1e-15


def test_committed_fig03a_nodes_and_symbols():
    p = _load('tm2318_fig03a')['panels'][0]
    assert p['curves'][0]['nodes']['mantissas'] == [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 7.0]
    nodes = [n['node'] for n in p['curves'][0]['reading']['nodes']]
    assert 0.025 in nodes and 0.015 in nodes and 0.2 in nodes
    assert 0.025 in [round(n, 12) for n in nodes]
    assert sorted(nodes) == nodes
    for n in nodes:                                   # 2.5 x 10^k and no other mantissa
        m = n / 10 ** math.floor(math.log10(n) + 1e-12)
        assert any(abs(m - v) < 1e-9 for v in (1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 7.0)), n
    assert p['calibration']['kind'] == 'ticks' and p['point_sets'][0]['symbol']['shape'] == 'cross'
    assert len(p['point_sets'][0]['points']) == 23


def test_committed_fig08_geometry_and_levels():
    p = _load('tm2315_fig08')['panels'][0]
    assert p['x_map'] == 'piecewise'
    assert len(p['histograms']) == 2
    d = Fraction(15, 128)
    for h in p['histograms']:
        assert [b['k'] for b in h['bins']] == list(range(1, 35))
        for b in h['bins']:
            k = b['k']
            assert rel(b['x_lo'], float((k - Fraction(1, 2)) * d), 1e-15)
            assert rel(b['x_hi'], float((k + Fraction(1, 2)) * d), 1e-15)
            if 'px' in b:
                # read at the bin center: the stored pixel maps to k d on the piecewise map
                gx = D.map_x(p, b['px'], b['py'])
                assert abs(gx - float(k * d)) < 1e-9
        assert h['reading']['bin_width'] == '15/128'
        assert h['bins'][0]['ambiguous'] is True        # bin 1: no step drawn, never replaced
        assert 'px' not in h['bins'][0]
    # the maximum-void spectrum lies above the minimum-void one in every read bin of 4..17
    a = {b['k']: b for b in p['histograms'][0]['bins']}
    b_ = {b['k']: b for b in p['histograms'][1]['bins']}
    assert p['histograms'][0]['id'] == 'max_void' and p['histograms'][1]['id'] == 'min_void'
    for k in range(4, 18):
        assert a[k]['y_value'] > b_[k]['y_value']


def test_committed_fig11_assignments_and_flags():
    p = _load('tm2318_fig11')['panels'][0]
    allp = [(s['id'], q) for s in p['point_sets'] for q in s['points']]
    assert len(allp) == 18
    callouts = [(sid, q) for sid, q in allp if q.get('role') == 'callout']
    assert callouts and all(q['ambiguous'] is True and 'callout' in q['reason'] and q['arrow_to']
                            for _, q in callouts)
    excl = [(sid, q) for sid, q in allp if q.get('exclude_from_refits')]
    assert sorted((q['scheme'], q['frequency_cps']) for _, q in excl) == \
        [('analog', '0.025'), ('cabs', '0.025')]
    assert all(sid == 'dots' and q['role'] == 'value' and q['ambiguous'] is False for sid, q in excl)
    assert all('ruling' in q['exclude_from_refits'] for _, q in excl)
    assert p['calibration']['labels_excluded'] and len(p['calibration']['labels_excluded']) == 1
    # the excluded label's value is not among the calibration points
    values = {pt_['value'] for pt_ in p['calibration']['points'] if pt_['axis'] == 'x'}
    assert float(p['calibration']['labels_excluded'][0]['printed']) not in {float(v) for v in values}
    assert len(p['calibration']['points']) == 2 * len(p['ticks']['x']) + 2 * len(p['ticks']['y'])


def _exact_ls(rows):
    """Exact (Fraction) least-squares plane a = c0 + c1 px + c2 py through rows (px, py, a):
    normal equations solved by Gauss-Jordan elimination."""
    A = [[Fraction(1), Fraction(r[0]), Fraction(r[1])] for r in rows]
    y = [Fraction(r[2]) for r in rows]
    n = 3
    m = [[sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(n)]
         + [sum(A[k][i] * y[k] for k in range(len(A)))] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[piv] = m[piv], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def test_stored_calibration_maps_are_the_exact_least_squares_planes():
    """An independent, exact (rational) refit of every panel's calibration points: the stored
    maps agree to 1e-10 of the labeled span at every point (DG-2's own absolute 1e-12 on the
    recomputed prediction is below double roundoff for axis values of order 1e3: see the
    report on the Haswell kernel)."""
    for fid in IDS:
        for pan in _load(fid)['panels']:
            cal = pan['calibration']
            span = cal['labeled_span']
            if cal['kind'] == 'gridlines':
                rows_x = [(p['px'], p['py'], p['x']) for p in cal['points']]
                rows_y = [(p['px'], p['py'], p['y']) for p in cal['points']]
            else:
                rows_x = [(p['px'], p['py'], p['a']) for p in cal['points'] if p['axis'] == 'x']
                rows_y = [(p['px'], p['py'], p['a']) for p in cal['points'] if p['axis'] == 'y']
            for rows, key in ((rows_x, 'x'), (rows_y, 'y')):
                c = _exact_ls(rows)
                for px, py, _ in rows:
                    exact = float(c[0] + c[1] * Fraction(px) + c[2] * Fraction(py))
                    got = P5B.apply_map(cal['map'][key], px, py)
                    assert abs(got - exact) <= 1e-10 * span[key], (fid, key, got, exact)


def _all_rows():
    for fid in IDS:
        for pan in _load(fid)['panels']:
            cal = pan['calibration']
            if cal['kind'] == 'gridlines':
                yield fid, [(p['px'], p['py'], p['x'], p['y']) for p in cal['points']], cal
            else:
                xs = [(p['px'], p['py'], p['a']) for p in cal['points'] if p['axis'] == 'x']
                ys = [(p['px'], p['py'], p['a']) for p in cal['points'] if p['axis'] == 'y']
                yield fid, None, (xs, ys)


def _exact_fit_ref(rows):
    """Independent: exact normal equations, coefficients rounded once to double, residuals of
    those rounded coefficients taken exactly, rms/max rounded once."""
    c = [float(v) for v in _exact_ls(rows)]
    cf = [Fraction(v) for v in c]
    res = [cf[0] + cf[1] * Fraction(r[0]) + cf[2] * Fraction(r[1]) - Fraction(r[2]) for r in rows]
    rms = math.sqrt(float(sum(r * r for r in res) / len(res)))
    return c, rms, float(max(abs(r) for r in res))


def test_fit_map_is_bitwise_the_exact_rational_fit():
    """Kills M48 (float residuals) and M47 (floating lstsq): coefficients, rms and max equal the
    independent exact reference bit for bit, on the committed calibrations and a stress set."""
    rng = np.random.default_rng(7)
    sets = []
    for _, both, cal in _all_rows():
        if both is not None:
            sets.append(both)
        else:
            xs, ys = cal
            sets.append([(a[0], a[1], a[2], b[2]) for a, b in zip(xs, ys)] if len(xs) == len(ys) else None)
    # large offsets, small residuals: float residuals differ from the exact ones in the last bits
    for k in range(6):
        px = rng.uniform(50, 900, 12)
        py = rng.uniform(50, 700, 12)
        X = 3.1e3 + 0.37 * px - 0.002 * py + rng.normal(0, 1e-9, 12)
        Y = -2.9e3 + 0.003 * px + 0.41 * py + rng.normal(0, 1e-9, 12)
        sets.append(list(zip(px.tolist(), py.tolist(), X.tolist(), Y.tolist())))
    n = 0
    for pts in sets:
        if pts is None:
            continue
        n += 1
        cx, cy, rms, mx = D.fit_map(pts)
        for rows, c, key in (([(p[0], p[1], p[2]) for p in pts], cx, 'x'),
                             ([(p[0], p[1], p[3]) for p in pts], cy, 'y')):
            rc, rr, rm = _exact_fit_ref(rows)
            assert list(c) == rc
            assert rms[key] == rr and mx[key] == rm
    assert n >= 6 + 4


def test_calibration_fit_never_calls_numpy_linalg_and_dg2_passes(tmp_path, monkeypatch):
    """The calibration map fit is kernel independent in spirit: no numpy.linalg routine is
    called (they raise), and the committed YAMLs still pass DG-1 and DG-2 in-process."""
    def boom(*a, **k):
        raise AssertionError('numpy.linalg called in the calibration fit')
    for name in ('lstsq', 'solve', 'inv', 'pinv', 'svd', 'qr', 'eig', 'eigh', 'cholesky', 'det'):
        monkeypatch.setattr(np.linalg, name, boom)
    pts = [(0.0, 0.0, 1.0, 2.0), (1.0, 0.0, 2.0, 2.0), (0.0, 1.0, 1.0, 3.0), (1.0, 1.0, 2.0, 3.0)]
    cx, cy, rms, mx = D.fit_map(pts)
    assert cx == [1.0, 1.0, 0.0] and cy == [2.0, 0.0, 1.0] and rms['x'] == 0.0 and mx['y'] == 0.0
    d = _stage(tmp_path)
    out = tmp_path / '00runs' / 'inproc'
    D.main(['check', *sorted(str(p) for p in d.glob('*.yaml')), '--output-dir', str(out)])
    rec = json.loads((out / 'check.json').read_text())
    assert rec['counts']['DG-1']['failed'] == 0 and rec['counts']['DG-2']['failed'] == 0
    assert rec['counts']['DG-2']['passed'] > 0


# ===========================================================================
# RB-D8  check: DG-1 .. DG-4 on copies of the committed YAMLs
# ===========================================================================
def _stage(tmp_path, edit=None, name='in'):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    for fid in IDS:
        doc = yaml.safe_load((DIGITIZED / f'{fid}.yaml').read_text())
        if edit:
            edit(fid, doc)
        (d / f'{fid}.yaml').write_text(yaml.safe_dump(doc, sort_keys=False))
    return d


def _check(tmp_path, indir, tag='o', extra=()):
    out = tmp_path / '00runs' / f'chk_{tag}'
    proc = subprocess.run([sys.executable, str(SCRIPT), 'check',
                           *sorted(str(p) for p in Path(indir).glob('*.yaml')),
                           '--output-dir', str(out), *extra],
                          env=_clean_env(), capture_output=True, text=True, check=False, cwd=str(ROOT))
    rec = json.loads((out / 'check.json').read_text()) if (out / 'check.json').exists() else None
    return proc, rec


def _failed(rec, crit=None):
    return [f for f in rec['failures'] if crit is None or f['criterion'] == crit]


DG4_EXPECTED = {('cabs', '0.025'), ('analog', '0.025')}


@pytest.fixture(scope='module')
def base_check(vd_factory):
    tmp = vd_factory.mktemp('chk')
    d = _stage(tmp)
    proc, rec = _check(tmp, d, 'base')
    return tmp, d, proc, rec


def test_check_on_the_committed_yamls_fails_only_dg4_on_the_two_ruled_dots(base_check):
    tmp, d, proc, rec = base_check
    assert proc.returncode == 1 and rec['exit_code'] == 1
    assert rec['counts']['DG-1']['failed'] == 0 and rec['counts']['DG-2']['failed'] == 0
    assert rec['counts']['DG-3']['failed'] == 0 and rec['dg3_judged'] is False
    assert rec['counts']['DG-4'] == dict(passed=16, failed=2)
    fails = _failed(rec)
    assert all(f['criterion'] == 'DG-4' for f in fails) and len(fails) == 2
    assert {tuple(f['item'].split('(')[1].rstrip(')').split(', ')) for f in fails} == \
        {('cabs', '0.025 cps'), ('analog', '0.025 cps')}
    dots = [p for p in rec['dg4']['points'] if p['set'] == 'dots' and p.get('exclude_from_refits')]
    assert len(dots) == 2 and all(p['word'] == 'far' and p['ambiguous'] is False for p in dots)
    assert rec['dg4']['far_unflagged'] == 2 and len(rec['dg4']['points']) == 18
    # a table value inside the panel with no value symbol is listed, not failed
    assert rec['dg4']['unmatched_table_values']
    assert 'DG-3: re-render not judged' in proc.stdout
    # the other 16: within 2u, or flagged (the callouts)
    for p in rec['dg4']['points']:
        if not p.get('exclude_from_refits'):
            assert p['word'] in ('within 2u', 'flagged')
            if p['role'] == 'callout':
                assert p['ambiguous'] is True


def _edit_point(fid_target, setid, index, fn):
    def edit(fid, doc):
        if fid != fid_target:
            return
        for s in doc['panels'][0]['point_sets']:
            if s['id'] == setid:
                fn(s, s['points'][index], doc['panels'][0])
    return edit


@pytest.mark.parametrize('field, delta', [('y_value', 1.0e-9), ('x_value', 1.0e-9), ('y', 1e-11),
                                          ('x', 1e-11), ('px', 1e-9)])
def test_check_dg2_tolerance_is_1e_12(tmp_path, field, delta):
    """A stored value off its recomputation by a relative 1e-9 (or 1e-11 in an axis
    coordinate) fails DG-2 (a 1e-6 tolerance would pass it)."""
    def fn(s, p, panel):
        p[field] = p[field] * (1.0 + delta) if field in ('x_value', 'y_value') else p[field] + \
            (delta * max(1.0, abs(p[field])))
    d = _stage(tmp_path, _edit_point('tm2318_fig09', 'a_with', 3, fn))
    proc, rec = _check(tmp_path, d)
    assert proc.returncode == 1
    assert any(f['criterion'] == 'DG-2' and 'a_with point 3' in f['item'] for f in rec['failures'])


def test_check_dg2_uncertainty_rule_and_calibration(tmp_path):
    def fn(s, p, panel):
        s['reading']['uncertainty']['y'] *= (1 + 1e-9)
    d = _stage(tmp_path, _edit_point('tm2318_fig09', 'a_with', 0, fn), 'u')
    _, rec = _check(tmp_path, d, 'u')
    assert any(f['criterion'] == 'DG-2' and 'uncertainty' in f['item'] for f in rec['failures'])

    def fn2(s, p, panel):
        panel['calibration']['residual_rms']['x'] *= (1 + 1e-6)
    d = _stage(tmp_path, _edit_point('tm2318_fig09', 'a_with', 0, fn2), 'r')
    _, rec = _check(tmp_path, d, 'r')
    assert any(f['criterion'] == 'DG-2' for f in rec['failures'])

    def fn3(s, p, panel):
        panel['calibration']['map']['y'][0] += 1e-9
    d = _stage(tmp_path, _edit_point('tm2318_fig09', 'a_with', 0, fn3), 'm')
    _, rec = _check(tmp_path, d, 'm')
    assert any(f['criterion'] == 'DG-2' and 'map refit' in f['item'] for f in rec['failures'])


def test_check_dg2_histogram_edges_and_bin_set(tmp_path):
    def edit(fid, doc):
        if fid == 'tm2315_fig08':
            doc['panels'][0]['histograms'][0]['bins'][5]['x_lo'] += 1e-9
    d = _stage(tmp_path, edit, 'e')
    _, rec = _check(tmp_path, d, 'e')
    assert any(f['criterion'] == 'DG-2' and 'bin 6 edges' in f['item'] for f in rec['failures'])

    def edit2(fid, doc):
        if fid == 'tm2315_fig08':
            doc['panels'][0]['histograms'][0]['bins'].pop(0)
    d = _stage(tmp_path, edit2, 'b')
    _, rec = _check(tmp_path, d, 'b')
    assert any(f['criterion'] == 'DG-1' and 'bins k = 1..34' in f['item'] for f in rec['failures'])

    def edit3(fid, doc):
        if fid == 'tm2315_fig08':
            doc['panels'][0]['x_map'] = 'affine'
    d = _stage(tmp_path, edit3, 'a')
    _, rec = _check(tmp_path, d, 'a')
    assert any(f['criterion'] == 'DG-2' for f in rec['failures'])
    assert len(_failed(rec, 'DG-2')) > 20          # the affine map moves every Fig. 8 bin

    def edit4(fid, doc):
        if fid == 'tm2318_fig09':
            doc['panels'][0]['x_map'] = 'piecewise'      # a tick panel has no gridline columns
    d = _stage(tmp_path, edit4, 'p')
    proc, rec = _check(tmp_path, d, 'p')
    assert proc.returncode != 0                          # refused (exit 1 with the item, or 2)
    if rec is not None:
        assert any(f['item'].endswith('x map') for f in _failed(rec, 'DG-1'))


def test_check_dg1_fields_and_msrnoise_values_seen(tmp_path):
    def drop(fid, doc):
        if fid == 'tm2315_fig07':
            del doc['msrnoise_values_seen']
    d = _stage(tmp_path, drop, 'a')
    proc, rec = _check(tmp_path, d, 'a')
    assert proc.returncode == 1
    assert any(f['criterion'] == 'DG-1' and f['item'] == 'top-level fields'
               and 'msrnoise_values_seen' in f['detail'] for f in rec['failures'])

    def true(fid, doc):
        if fid == 'tm2315_fig07':
            doc['msrnoise_values_seen'] = True
    d = _stage(tmp_path, true, 'b')
    proc, rec = _check(tmp_path, d, 'b')
    assert proc.returncode == 1
    assert any(f['item'] == 'no msrnoise value seen' for f in rec['failures'])

    def none(fid, doc):
        if fid == 'tm2315_fig07':
            doc['msrnoise_values_seen'] = None      # not the boolean false
    d = _stage(tmp_path, none, 'c')
    _, rec = _check(tmp_path, d, 'c')
    assert any(f['item'] == 'no msrnoise value seen' for f in rec['failures'])

    def amb(fid, doc):
        if fid == 'tm2318_fig09':
            p = doc['panels'][0]['point_sets'][0]['points'][0]
            p['ambiguous'] = True
            p.pop('reason', None)
    d = _stage(tmp_path, amb, 'd')
    _, rec = _check(tmp_path, d, 'd')
    assert any(f['criterion'] == 'DG-1' and f['detail'] == 'ambiguous without a reason'
               for f in rec['failures'])

    def fmt(fid, doc):
        if fid == 'tm2318_fig09':
            doc['format'] = 'msrnoise-msre-void-digitized/2'
    d = _stage(tmp_path, fmt, 'e')
    _, rec = _check(tmp_path, d, 'e')
    assert any(f['item'] == 'format' for f in rec['failures'])

    def missing_file(tmp):
        d = _stage(tmp, None, 'f')
        (d / 'tm2318_fig11.yaml').unlink()
        return d
    d = missing_file(tmp_path)
    proc, rec = _check(tmp_path, d, 'f')
    assert proc.returncode == 1 and any('figure set' in f['item'] for f in rec['failures'])


def test_check_refuses_an_unknown_x_map(tmp_path):
    def edit(fid, doc):
        if fid == 'tm2315_fig04':
            doc['panels'][0]['x_map'] = 'bogus'
    d = _stage(tmp_path, edit)
    proc, rec = _check(tmp_path, d)
    assert proc.returncode == 1
    assert any(f['criterion'] == 'DG-1' and f['item'].endswith('x map') for f in rec['failures'])


def test_check_pin_of_the_source_is_compared(tmp_path):
    def wrong(fid, doc):
        if fid == 'tm2318_fig09':
            doc['source']['sha256'] = '0' * 64
    d = _stage(tmp_path, wrong)
    proc, rec = _check(tmp_path, d)
    assert proc.returncode == 1
    assert any(f['criterion'] == 'DG-3' and 'pinned' in f['item'] for f in rec['failures'])

    def wrongfile(fid, doc):
        if fid == 'tm2315_fig04':
            doc['source']['file'] = 'ORNL-TM-2318.pdf'
    d = _stage(tmp_path, wrongfile, 'b')
    _, rec = _check(tmp_path, d, 'b')
    assert any(f['criterion'] == 'DG-3' for f in rec['failures'])


def _fig11_edit(fn):
    def edit(fid, doc):
        if fid == 'tm2318_fig11':
            fn(doc['panels'][0])
    return edit


def _val_point(panel, setid='d_analog_cpsd'):
    s = next(s for s in panel['point_sets'] if s['id'] == setid)
    return s, next(p for p in s['points'] if p.get('role') == 'value')


def test_check_dg4_two_u_boundary_flag_and_callouts(tmp_path):
    table = yaml.safe_load((ROOT / 'configs' / 'void' / 'msre_printed.yaml').read_text())
    row = {r[0]: r[1] for r in table['tables']['tm2318_table1']['rows']}

    probe = {}

    def shifted(mult, flag=False):
        def fn(panel):
            s, p = _val_point(panel)
            assert p['role'] == 'value'
            u = s['reading']['uncertainty']['y']
            probe['item'] = f"set {s['id']} point {p['index']} ({p.get('scheme', s.get('scheme'))}, {p['frequency_cps']} cps)"
            t = row[p['frequency_cps']]
            p['y'] = math.log10(float(t)) + mult * u
            if flag:
                p['ambiguous'] = True
                p['reason'] = 'synthetic'
        return fn
    for mult, flag, ok in [(1.5, False, True), (-1.5, False, True), (2.5, False, False),
                           (-2.5, False, False), (2.5, True, True)]:
        d = _stage(tmp_path, _fig11_edit(shifted(mult, flag)), f'm{mult}{flag}')
        _, rec = _check(tmp_path, d, f'm{mult}{flag}')
        dg4 = [f for f in rec['failures'] if f['criterion'] == 'DG-4' and f['item'] == probe['item']]
        assert bool(dg4) is (not ok), (mult, flag)
        # the two ruled dots keep failing, nothing else does
        assert len(_failed(rec, 'DG-4')) == 2 + (0 if ok else 1)

    # an unflagged callout far from its table value fails (flagging is what excuses it)
    def uncall(panel):
        for s in panel['point_sets']:
            for p in s['points']:
                if p.get('role') == 'callout':
                    p['ambiguous'] = False
                    p.pop('reason', None)
    d = _stage(tmp_path, _fig11_edit(uncall), 'call')
    _, rec = _check(tmp_path, d, 'call')
    assert len(_failed(rec, 'DG-4')) > 2

    # the dots are judged: an excluded dot flagged ambiguous would pass (not the shipped state)
    def flag_dots(panel):
        s = next(s for s in panel['point_sets'] if s['id'] == 'dots')
        for p in s['points']:
            if p.get('exclude_from_refits'):
                p['ambiguous'] = True
                p['reason'] = 'x'
    d = _stage(tmp_path, _fig11_edit(flag_dots), 'fd')
    _, rec = _check(tmp_path, d, 'fd')
    assert len(_failed(rec, 'DG-4')) == 0 and rec['exit_code'] == 0, rec['failures'][:3]

    # assignments are required on every Fig. 11 point
    def noassign(panel):
        s, p = _val_point(panel)
        del p['role']
    d = _stage(tmp_path, _fig11_edit(noassign), 'na')
    _, rec = _check(tmp_path, d, 'na')
    assert any(f['criterion'] == 'DG-1' and 'assignment' in f['item'] for f in rec['failures'])

    # a symbol with no table value (an unknown frequency) must be flagged
    def unknown(panel):
        s, p = _val_point(panel)
        p['frequency_cps'] = '0.999'
    d = _stage(tmp_path, _fig11_edit(unknown), 'unk')
    _, rec = _check(tmp_path, d, 'unk')
    assert any(f['criterion'] == 'DG-4' and f['detail'] == 'no table value' for f in rec['failures'])


def test_check_manifest_is_the_completion_marker(base_check):
    tmp, d, proc, rec = base_check
    out = tmp / '00runs' / 'chk_base'
    man = json.loads((out / 'manifest.json').read_text())
    assert man['subcommand'] == 'check' and man['exit_code'] == 1
    assert man['msrnoise_model_values_seen'] is False
    assert 'check.json' in man['outputs'] and man['script_sha256'] == hashlib.sha256(
        SCRIPT.read_bytes()).hexdigest()
    assert man['outputs']['check.json'] == hashlib.sha256((out / 'check.json').read_bytes()).hexdigest()
    assert (out / 'manifest.json').stat().st_mtime_ns >= (out / 'check.json').stat().st_mtime_ns


# ===========================================================================
# RB-D9  refusals of the CLI
# ===========================================================================
def _run(args, cwd=ROOT):
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=_clean_env(), capture_output=True,
                          text=True, check=False, cwd=str(cwd))


def test_cli_refuses_existing_output_missing_file_and_output_outside_00runs(tmp_path, base_check):
    _, d, _, _ = base_check
    files = sorted(str(p) for p in d.glob('*.yaml'))
    full = tmp_path / '00runs' / 'x'
    assert _run(['check', *files, '--output-dir', str(full)]).returncode == 1
    r = _run(['check', *files, '--output-dir', str(full)])
    assert r.returncode == 2 and 'exists' in r.stderr
    r = _run(['check', str(tmp_path / 'nope.yaml'), '--output-dir', str(tmp_path / '00runs' / 'y')])
    assert r.returncode == 2 and 'not a file' in r.stderr
    r = _run(['check', *files, '--output-dir', str(tmp_path / '00runs' / 'z'), '--printed',
              str(tmp_path / 'nope.yaml')])
    assert r.returncode == 2
    outside = Path(os.sep) / 'msrnoise_rb_never_written'     # exists on every host's root
    r = _run(['check', *files, '--output-dir', str(outside)])
    assert r.returncode == 2 and '00runs' in r.stderr
    assert not outside.exists()
    assert _run([]).returncode == 2 or _run([]).returncode != 0


def _fake_render(tmp_path):
    r = tmp_path / 'render'
    r.mkdir()
    (r / 'manifest.json').write_text(json.dumps(dict(schema=D.RENDER_SCHEMA, pages=[],
                                                     poppler_version='x', dpi=300)))
    return r


@pytest.mark.parametrize('cmd', ['calibrate', 'read'])
def test_calibrate_and_read_refuse_a_spec_with_values_seen_or_wrong_head(tmp_path, cmd):
    rend = _fake_render(tmp_path)
    expect = dict(true='msrnoise_values_seen must be false', absent='msrnoise_values_seen must be false',
                  format='format must be', id='id must be one of', source='source must be a pinned report')
    for variant in ('true', 'absent', 'format', 'id', 'source'):
        doc = yaml.safe_load((DIGITIZED / 'tm2318_fig09.yaml').read_text())
        if variant == 'true':
            doc['msrnoise_values_seen'] = True
        elif variant == 'absent':
            del doc['msrnoise_values_seen']
        elif variant == 'format':
            doc['format'] = 'other'
        elif variant == 'id':
            doc['id'] = 'tm2318_fig03a'
        else:
            doc['source']['sha256'] = '1' * 64
        spec = tmp_path / variant / 'tm2318_fig09.yaml'
        spec.parent.mkdir()
        spec.write_text(yaml.safe_dump(doc))
        out = tmp_path / '00runs' / f'{cmd}_{variant}'
        r = _run([cmd, str(spec), '--render-dir', str(rend), '--output-dir', str(out)])
        assert r.returncode == 2, (cmd, variant, r.stderr)
        assert expect[variant] in r.stderr, (cmd, variant, r.stderr)     # refused at the head, not later
        assert not (out / 'manifest.json').exists()


def test_render_refuses_a_pdf_with_the_wrong_pin(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    for name in PIN:
        (src / name).write_bytes(b'not the report')
    out = tmp_path / '00runs' / 'rend'
    r = _run(['render', '--sources-dir', str(src), '--output-dir', str(out)])
    assert r.returncode == 2 and 'sha256 mismatch' in r.stderr
    assert not list(out.glob('*.png')) if out.exists() else True
    # a missing PDF is refused too
    (src / 'ORNL-TM-2315.pdf').unlink()
    r = _run(['render', '--sources-dir', str(src), '--output-dir', str(tmp_path / '00runs' / 'rend2')])
    assert r.returncode == 2 and 'missing' in r.stderr


@pytest.mark.skipif(shutil.which('pdftoppm') is None, reason='poppler absent')
def test_check_with_a_wrong_pdf_fails_dg3(tmp_path, base_check):
    _, d, _, _ = base_check
    src = tmp_path / 'src'
    src.mkdir()
    for name in PIN:
        (src / name).write_bytes(b'not the report')
    r = _run(['check', *sorted(str(p) for p in d.glob('*.yaml')), '--sources-dir', str(src),
              '--output-dir', str(tmp_path / '00runs' / 'c')])
    rec = json.loads((tmp_path / '00runs' / 'c' / 'check.json').read_text())
    assert r.returncode == 1 and rec['dg3_judged'] is True
    pdf_items = [i for i in rec['items'] if i['item'] == 'PDF sha256']
    assert len(pdf_items) == 2 and not any(i['ok'] for i in pdf_items)


# ===========================================================================
# RB-D10  data-bound (private PDFs, poppler 24.02.0); skip when absent
# ===========================================================================
def _have_data():
    return (readable_file(_pdf_dir() / 'ORNL-TM-2315.pdf') and readable_file(_pdf_dir() / 'ORNL-TM-2318.pdf')
            and shutil.which('pdftoppm') is not None)


@pytest.fixture(scope='module')
def pipeline(vd_factory):
    if not _have_data():
        pytest.skip('private PDFs (00runs/data/lit/ornl-tm-2315-2318) or pdftoppm absent')
    for name, pin in PIN.items():
        if hashlib.sha256((_pdf_dir() / name).read_bytes()).hexdigest() != pin:
            pytest.skip(f'{name} does not match its pin')
    ver = subprocess.run(['pdftoppm', '-v'], capture_output=True, text=True).stderr
    if '24.02.0' not in ver:
        pytest.skip('poppler 24.02.0 of record not installed')
    tmp = vd_factory.mktemp('pipe')
    runs = tmp / '00runs'
    files = sorted(str(p) for p in DIGITIZED.glob('*.yaml'))
    res = {}
    res['render'] = _run(['render', '--sources-dir', str(_pdf_dir()), '--output-dir', str(runs / 'render')])
    assert res['render'].returncode == 0, res['render'].stderr
    res['calibrate'] = _run(['calibrate', *files, '--render-dir', str(runs / 'render'),
                             '--output-dir', str(runs / 'cal')])
    res['read'] = _run(['read', *files, '--render-dir', str(runs / 'render'),
                        '--output-dir', str(runs / 'read')])
    res['survey'] = _run(['survey', *[str(runs / 'read' / Path(f).name) for f in files],
                          '--render-dir', str(runs / 'render'), '--output-dir', str(runs / 'survey')])
    res['check'] = _run(['check', *files, '--sources-dir', str(_pdf_dir()), '--output-dir',
                         str(runs / 'check')])
    return runs, files, res


def test_render_pins_png_sizes_and_manifest(pipeline):
    runs, files, res = pipeline
    man = json.loads((runs / 'render' / 'manifest.json').read_text())
    assert man['dpi'] == 300 and man['poppler_version'] == '24.02.0'
    got = {(p['source'], p['pdf_page']) for p in man['pages']}
    assert got == {('TM2315', 17), ('TM2315', 22), ('TM2315', 23), ('TM2315', 27),
                   ('TM2318', 20), ('TM2318', 32), ('TM2318', 41)}
    for p in man['pages']:
        png = runs / 'render' / p['png']
        assert hashlib.sha256(png.read_bytes()).hexdigest() == p['png_sha256']
    # the committed YAMLs name these PNGs
    for fid in IDS:
        doc = _load(fid)
        for page in doc['render']['pages']:
            rec = next(q for q in man['pages'] if q['png'] == page['png'])
            assert rec['png_sha256'] == page['png_sha256'] and rec['png_size'] == page['png_size']


def test_check_with_the_pdfs_judges_dg3(pipeline):
    runs, files, res = pipeline
    rec = json.loads((runs / 'check' / 'check.json').read_text())
    assert rec['dg3_judged'] is True
    assert rec['counts']['DG-3']['failed'] == 0 and rec['counts']['DG-3']['passed'] >= 7 + 2 + 7 + 7
    assert rec['counts']['DG-1']['failed'] == 0 and rec['counts']['DG-2']['failed'] == 0
    assert rec['counts']['DG-4'] == dict(passed=16, failed=2) and res['check'].returncode == 1


def _same(a, b, path=''):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), (path, set(a) ^ set(b))
        for k in a:
            _same(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f'{path}[{i}]')
    elif isinstance(a, float) or isinstance(b, float):
        assert rel(float(a), float(b), 1e-9), (path, a, b)
    else:
        assert a == b, path


@pytest.mark.parametrize('fid', IDS)
def test_recalibration_reproduces_the_stored_calibration(pipeline, fid):
    """Calibrating the committed specs again gives the stored maps, points, residuals, floors."""
    runs, files, res = pipeline
    assert res['calibrate'].returncode == 0, res['calibrate'].stderr
    new = yaml.safe_load((runs / 'cal' / f'{fid}.yaml').read_text())
    old = _load(fid)
    for pn, po in zip(new['panels'], old['panels']):
        _same(po['calibration'], pn['calibration'], f'{fid}/calibration')


@pytest.mark.parametrize('fid', IDS)
def test_reread_reproduces_the_stored_values(pipeline, fid):
    """Reading the committed YAMLs again from a fresh render reproduces every stored value,
    flag and reason (nodes, symbols, bins with the piecewise map, bar ends, uncertainties)."""
    runs, files, res = pipeline
    assert res['read'].returncode == 0, res['read'].stderr
    new = yaml.safe_load((runs / 'read' / f'{fid}.yaml').read_text())
    old = _load(fid)
    for pn, po in zip(new['panels'], old['panels']):
        for key in ('curves', 'point_sets', 'histograms', 'bar_ends'):
            _same(po.get(key), pn.get(key), f'{fid}/{key}')


def test_survey_has_no_unexplained_mark(pipeline):
    runs, files, res = pipeline
    rec = json.loads((runs / 'survey' / 'survey.json').read_text())
    assert res['survey'].returncode == 0 and rec['unexplained'] == 0 and rec['exit_code'] == 0
    assert set(rec['files']) == {f'{fid}.yaml' for fid in D.SYMBOL_PANELS}


def test_survey_does_not_treat_dots_as_a_template_type(pipeline):
    """Stored dots explain the marks at their positions; a 9 px disk is not a search template
    (it matches any stroke): every Fig. 11 template candidate is a stored symbol or explained."""
    runs, files, res = pipeline
    rec = json.loads((runs / 'survey' / 'survey.json').read_text())
    panel = rec['files']['tm2318_fig11.yaml']['panels']['main']
    assert panel['unexplained'] == 0
    shapes = {c.get('shape') for c in panel['template_candidates']}
    assert 'dot' not in shapes
