#!/usr/bin/env python3
"""Digitize the printed figures of the MSRE void-fraction reports
(card TASK-20261025-07, addendum of 2026-11-12, phase RB: level (b); data
only, no msrnoise MSRE model value is computed or read).

Sources (public copies, pinned by sha256; never committed): ORNL-TM-2315
(Fry, Kryter, Robinson, 1968) and ORNL-TM-2318 (Robinson, Fry, 1969).
Panels: [2315] Figs. 4, 7, 8, 10 (PDF pp. 17, 22, 23, 27) and [2318]
Figs. 3a, 9, 11 (pp. 20, 32, 41); printed page = PDF page in both.

The procedure is the one of ``scripts/msre_digitize.py`` (P5b), whose
primitives this file loads by path and does not edit: the gridline location
and affine map, the cleaned mask, the curve trace, the line width, and the
template match of symbols. It adds linear axes, labeled-tick calibration
for panels without gridlines, histogram bins, error-bar ends, and the
symbol shapes ``cross`` and ``dot``.

Subcommands (each writes into a fresh ``--output-dir`` under ``00runs/``,
append-only; exit 0 done, 1 a ``check`` item fails or ``survey`` finds an
unexplained mark, with the record written, 2 invalid input or any other
error, an unusable panel included):

``render --sources-dir DIR``
    Verify both PDFs against their pins and render the seven pages with
    ``pdftoppm -r 300 -png`` (poppler version, PDF and PNG sha256 and PNG
    size recorded in ``manifest.json``).
``calibrate SPEC...``
    Gridline panels: the P5b step 2 (labeled gridlines, two passes, one
    least-squares affine map). Tick panels: every labeled tick located on
    both opposing frame sides as the darkness-weighted center of its
    profile 4-16 px inside the frame line, the frame line's own center
    beside it; one least-squares affine map per axis. Axis units: log10 of
    the value on a log axis (decades), the value on a linear axis. Every map
    is fit in exact rational arithmetic (normal equations over fractions,
    coefficients rounded once; owner ruling 2026-11-13), so the map and the
    DG-2 refit do not depend on the BLAS kernel. A panel
    whose RMS residual exceeds 0.05 decade (log) or 0.5 % of the labeled
    span (linear) is unusable: record written, exit 2 (stop for the owner).
``read CALIBRATED...``
    Curve nodes, symbols, histogram bins and bar ends, every value with its
    pixel coordinates, flags and the reading uncertainty
    ``u = max(floor, 2 r_cal + w/2)`` per axis (floors: 0.01 decade on a
    frequency log axis, 0.015 decade on other log axes, 0.5 % of the
    labeled span on a linear axis). Histogram bins ([2315] Fig. 8; owner
    ruling 2026-11-13): bin k = 1..34 spans [(k - 1/2) d, (k + 1/2) d],
    d = 15/128 cps (the drawn step is centered on k d); its level is the
    median run center over the window [(k - 1/4) d, (k + 1/4) d]. A panel
    with ``x_map: piecewise`` maps x linearly between its labeled gridlines,
    each gridline's column interpolated to the row; y stays affine.
``survey READ...``
    The P5b completeness search on the six symbol panels; stored bar ends
    and dots explain the marks at their positions. The render directory is
    bound as for ``read`` (its manifest, each PNG's sha256 against it, and
    the YAML's render record); ``survey.json`` records each PNG's sha256.
``check YAML...``
    DG-1 (fields, format, and their binding: the figure's PDF page among the
    panel pages and the rendered pages, its printed page from the pin's
    offset, the source URL equal to the pin's, at least one panel with data,
    no panel ``pending``, one bar end per hint and each of a stored point of
    its set), DG-2 (every stored value recomputed from its
    pixels and the stored map within 1e-12 axis units; maps refit from the
    stored calibration points; every uncertainty from the rule), DG-3 (PDF
    sha256 and a fresh re-render's PNG sha256 and size, with
    ``--sources-dir``), and DG-4 (every [2318] Fig. 11 value point within
    2u of the Table 1-3 or analog |G| of its scheme and frequency, from the
    RA transcription ``configs/void/msre_printed.yaml``, or flagged).

Every output directory gets ``manifest.json`` last (render: pages and pins;
the others: input and output sha256, script and P5b sha256, commit, exit
code). Spec conventions: a curve of kind ``connector`` is a drawn line that
joins symbols; it is traced only so that the symbol image omits it, and
carries no node. A point set may carry ``assign`` (one entry per hint:
scheme, frequency, role ``value`` or ``callout``, ``arrow_to``); a callout
is stored flagged. A panel whose reading is stopped for the owner carries
``pending`` with the reason and no data (``check`` then fails its DG-1 item).

Pillow reads the PNGs. Nothing in this file is a private host name, an
account, a home path or a repository URL; the one URL, ``ARCHIVE``, is the
public archive that holds the two report PDFs.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
_P5B_PATH = _REPO / 'scripts' / 'msre_digitize.py'

SCHEMA = 'msrnoise-msre-void-digitized/1'
RENDER_SCHEMA = 'msrnoise-msre-void-digitize-render/1'
CHECK_SCHEMA = 'msrnoise-msre-void-digitize-check/1'
SURVEY_SCHEMA = 'msrnoise-msre-void-digitize-survey/1'
TASK = 'TASK-20261025-07 RB'
PRINTED_DEFAULT = 'configs/void/msre_printed.yaml'

ARCHIVE = 'https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/'
SOURCES = {
    'TM2315': dict(
        file='ORNL-TM-2315.pdf',
        sha256='44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9',
        url=ARCHIVE + 'ORNL-TM-2315.pdf',
        citation=('D. N. Fry, R. C. Kryter, J. C. Robinson, Measurement of Helium Void '
                  'Fraction in the MSRE Fuel Salt Using Neutron-Noise Analysis, ORNL-TM-2315 '
                  '(1968)'),
        printed_page_offset=0),
    'TM2318': dict(
        file='ORNL-TM-2318.pdf',
        sha256='8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779',
        url=ARCHIVE + 'ORNL-TM-2318.pdf',
        citation=('J. C. Robinson, D. N. Fry, Determination of the Void Fraction in the MSRE '
                  'Using Small Induced Pressure Perturbations, ORNL-TM-2318 (1969)'),
        printed_page_offset=0),
}
RENDER_PAGES = {'TM2315': (17, 22, 23, 27), 'TM2318': (20, 32, 41)}
FIGURE_IDS = ('tm2315_fig04', 'tm2315_fig07', 'tm2315_fig08', 'tm2315_fig10',
              'tm2318_fig03a', 'tm2318_fig09', 'tm2318_fig11')
SYMBOL_PANELS = ('tm2315_fig04', 'tm2315_fig07', 'tm2315_fig10', 'tm2318_fig03a',
                 'tm2318_fig09', 'tm2318_fig11')
DPI = 300

# Reading uncertainty (card G (vi)): u = max(floor, 2 r_cal + w/2) per axis.
LOG_FLOOR_FREQUENCY = 0.01      # decade, a frequency log axis
LOG_FLOOR_OTHER = 0.015         # decade, every other log axis
LINEAR_FLOOR_SHARE = 0.005      # of the labeled span, a linear axis
UNUSABLE_LOG = 0.05             # decade (card G (ii))
UNUSABLE_LINEAR_SHARE = 0.005   # of the labeled span (card G (ii))
RECOMPUTE_TOL = 1e-12
SCALES = ('log10', 'linear')

# Histogram bins ([2315] Fig. 8; card G (iii)).
BIN_WIDTH = Fraction(15, 128)   # cps
BIN_FIRST, BIN_LAST = 1, 34

# Settings added for RB (fixed before the first read; PROGRESS.md S4, S10, S11).
RB_SETTINGS = dict(
    tick_band_px=(4, 16),        # tick profile rows/columns this far inside the frame line
    tick_window_px=8,            # half-window of the tick profile around its hint
    frame_band_px=(10, 40),      # frame-line profile this far beside the tick
    frame_window_px=8,           # half-window of the frame-line profile
    histogram_window_px=20,      # run nearest the bin's hint row within +-20 px
    histogram_found_share=0.5,   # at least this share of central-half columns with a run
    histogram_spread_widths=2.0,  # max - min of the run centers above 2 w: not one run
    histogram_other_widths=3.0,  # the other spectrum within 3 widths: both ambiguous
    bar_cap_half_px=12,          # cap profile over hint_px +-12 columns
    bar_cap_window_px=8,         # cap row searched within +-8 px of the hint row
    bar_column_rows_px=(4, 20),  # bar column profile over rows 4..20 px from the cap
    bar_grid_px=6.0,             # a labeled gridline within 6 px of the cap: ambiguous
)


class UsageError(Exception):
    pass


# ===========================================================================
# the P5b primitives, loaded by path (the file is not edited)
# ===========================================================================

def _load_p5b():
    spec = importlib.util.spec_from_file_location('_msre_digitize_p5b', _P5B_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {_P5B_PATH}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P5B = _load_p5b()
_P5B_SYMBOL_TEMPLATE = P5B.symbol_template


def symbol_template(sym: dict) -> np.ndarray:
    """P5b templates plus 'cross' (an x of two diagonal bars) and 'dot' (a
    filled circle). Every P5b shape goes to the original function unchanged."""
    shape = sym['shape']
    if shape == 'dot':
        return _P5B_SYMBOL_TEMPLATE(dict(sym, shape='circle', filled=True))
    if shape != 'cross':
        return _P5B_SYMBOL_TEMPLATE(sym)
    d = float(sym['diameter_px'])
    t = float(sym.get('stroke_px', 2.0))
    n = int(math.ceil(d)) + 4
    if n % 2 == 0:
        n += 1
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    xx -= c
    yy -= c
    r = d / 2.0
    box = (np.abs(xx) <= r) & (np.abs(yy) <= r)
    bars = (np.abs(xx - yy) / math.sqrt(2.0) <= t / 2.0) | (np.abs(xx + yy) / math.sqrt(2.0) <= t / 2.0)
    return (box & bars).astype(float)


# refine_symbol and survey_panel of P5b look the template up in their module:
# the wrapper above serves the added shapes there (PROGRESS.md S8).
P5B.symbol_template = symbol_template


# ===========================================================================
# helpers
# ===========================================================================

sha256_file = P5B.sha256_file


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')


def _scrub(text: str) -> str:
    out = str(text).replace(str(_REPO), '<repo>')
    home = os.environ.get('HOME')
    if home:
        out = out.replace(home, '<home>')
    return out


def _git(args, strip: bool = True) -> str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run(['git', '-C', str(_REPO)] + list(args), env=env,
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() if strip else proc.stdout


def tree_identity() -> dict:
    commit = _git(['rev-parse', 'HEAD'])
    status = _git(['status', '--porcelain'], strip=False)   # keep the leading space of ' M path'
    return dict(commit=commit, tree=_git(['rev-parse', 'HEAD^{tree}']), dirty=bool(status),
                dirty_paths=sorted(line[3:] for line in status.splitlines()) if status else [])


def _environment() -> dict:
    try:
        import PIL
        pillow = PIL.__version__
    except ImportError:
        pillow = 'absent'
    return dict(python=platform.python_version(), numpy=np.__version__, pillow=pillow,
                pyyaml=yaml.__version__)


def _fresh_dir(path) -> Path:
    try:
        return P5B._fresh_dir(path)
    except P5B.UsageError as exc:
        raise UsageError(str(exc)) from None


def _load_yaml(path: Path) -> dict:
    try:
        return P5B._load_yaml(path)
    except P5B.UsageError as exc:
        raise UsageError(str(exc)) from None


def _dump_yaml(data, path: Path) -> None:
    P5B._dump_yaml(data, path)


def _write_json(data, path: Path) -> None:
    path.write_text(json.dumps(data, indent=1, sort_keys=False, ensure_ascii=False) + '\n',
                    encoding='utf-8')


MANIFEST_SCHEMA = 'msrnoise-msre-void-digitize-manifest/1'


def _write_manifest(out: Path, subcommand: str, inputs, exit_code: int) -> None:
    """The completion marker of calibrate, read, survey and check, written last:
    input and output sha256, both script sha256, commit and exit code."""
    files = {p.name: sha256_file(p) for p in sorted(Path(out).rglob('*'))
             if p.is_file() and p.name != 'manifest.json'}
    ident = tree_identity()
    man = dict(tree=ident['tree'], schema=MANIFEST_SCHEMA, task=TASK, subcommand=subcommand, created=_now(),
               inputs={_scrub(str(Path(i))): sha256_file(Path(i)) for i in inputs},
               outputs=files, script_sha256=sha256_file(Path(__file__)),
               p5b_sha256=sha256_file(_P5B_PATH), commit=ident['commit'], dirty=ident['dirty'],
               dirty_paths=ident['dirty_paths'], environment=_environment(),
               msrnoise_model_values_seen=False, exit_code=exit_code)
    _write_json(man, Path(out) / 'manifest.json')


def png_name(source: str, pdf_page: int) -> str:
    return f'{source.lower()}_p{pdf_page:03d}.png'


def render_command(pdf_page: int) -> str:
    return f'pdftoppm -r {DPI} -png -f {pdf_page} -l {pdf_page} -singlefile'


def _render_page(pdf: Path, pdf_page: int, out_png: Path) -> None:
    try:
        P5B._render_page(pdf, pdf_page, out_png)
    except P5B.UsageError as exc:
        raise UsageError(str(exc)) from None


def _poppler_version() -> str:
    try:
        return P5B._poppler_version()
    except P5B.UsageError as exc:
        raise UsageError(str(exc)) from None


def _sources_found(sources_dir: Path) -> dict:
    found = {}
    for key, meta in SOURCES.items():
        pdf = Path(sources_dir) / meta['file']
        if not pdf.is_file():
            raise UsageError(f'source {key} missing: {_scrub(pdf)}')
        got = sha256_file(pdf)
        if got != meta['sha256']:
            raise UsageError(f'source {key} sha256 mismatch: {got} != pinned {meta["sha256"]}')
        found[key] = pdf
    return found


# ===========================================================================
# axes
# ===========================================================================

def axis_value(axis: dict, value: float) -> float:
    """Axis units: log10 of the value on a log axis, the value on a linear axis."""
    return math.log10(value) if axis['scale'] == 'log10' else float(value)


def from_axis(axis: dict, a: float) -> float:
    return 10.0 ** a if axis['scale'] == 'log10' else float(a)


def labeled_span(axis: dict, values) -> float:
    vals = [axis_value(axis, float(v)) for v in values]
    return max(vals) - min(vals)


def floor_for(axis: dict, span: float) -> float:
    if axis['scale'] == 'log10':
        return LOG_FLOOR_FREQUENCY if axis['quantity'] == 'frequency' else LOG_FLOOR_OTHER
    return LINEAR_FLOOR_SHARE * span


def unusable_limit(axis: dict, span: float) -> float:
    return UNUSABLE_LOG if axis['scale'] == 'log10' else UNUSABLE_LINEAR_SHARE * span


def uncertainty(floor: float, r_cal: float, w_axis: float) -> float:
    return max(floor, 2.0 * r_cal + 0.5 * w_axis)


X_MAPS = ('affine', 'piecewise')


def _interp_extrap(t: float, ts, vs) -> float:
    """Linear interpolation of vs(ts) at t; the end segments extrapolate."""
    if len(ts) == 1:
        return float(vs[0])
    i = 0
    while i < len(ts) - 2 and t > ts[i + 1]:
        i += 1
    a, b = float(ts[i]), float(ts[i + 1])
    return float(vs[i]) + (float(vs[i + 1]) - float(vs[i])) * (t - a) / (b - a)


def _grid_columns(panel: dict, py: float):
    """(axis x, column) of every labeled vertical gridline at row py: each
    gridline's column interpolated in py between its located intersections."""
    by_x = {}
    for p in panel['calibration']['points']:
        by_x.setdefault(float(p['x_value']), []).append((float(p['py']), float(p['px'])))
    xs, cols = [], []
    for xv in sorted(by_x):
        pts = sorted(by_x[xv])
        xs.append(axis_value(panel['x'], xv))
        cols.append(_interp_extrap(py, [a for a, _ in pts], [c for _, c in pts]))
    return xs, cols


def map_x(panel: dict, px: float, py: float) -> float:
    """Axis x of a pixel: the affine map, or (x_map: piecewise; round 2, owner
    ruling 2026-11-13) linear between the labeled gridlines at that row."""
    if panel.get('x_map', 'affine') == 'piecewise':
        xs, cols = _grid_columns(panel, py)
        return _interp_extrap(px, cols, xs)
    return P5B.apply_map(panel['calibration']['map']['x'], px, py)


def pixel_for_x(panel: dict, X: float, py: float) -> float:
    if panel.get('x_map', 'affine') == 'piecewise':
        xs, cols = _grid_columns(panel, py)
        return _interp_extrap(X, xs, cols)
    return P5B.pixel_for_x(panel['calibration']['map']['x'], X, py)


def _value_record(panel: dict, px: float, py: float) -> dict:
    cal = panel['calibration']
    X = map_x(panel, px, py)
    Y = P5B.apply_map(cal['map']['y'], px, py)
    return {'px': float(px), 'py': float(py), 'x': X, 'y': Y,
            'x_value': from_axis(panel['x'], X), 'y_value': from_axis(panel['y'], Y)}


def _panel_u(panel: dict, w_px: float) -> tuple:
    cal = panel['calibration']
    sx = P5B.axis_scale(cal['map']['x'])
    sy = P5B.axis_scale(cal['map']['y'])
    w_ax = dict(x=w_px * sx, y=w_px * sy)
    u = dict(x=uncertainty(cal['floor']['x'], cal['residual_rms']['x'], w_ax['x']),
             y=uncertainty(cal['floor']['y'], cal['residual_rms']['y'], w_ax['y']))
    return w_ax, u


# ===========================================================================
# calibration
# ===========================================================================

def _axes_check(panel: dict) -> None:
    for k in ('x', 'y'):
        ax = panel.get(k)
        if not isinstance(ax, dict) or ax.get('scale') not in SCALES or not ax.get('quantity'):
            raise UsageError(f'panel {panel.get("id")}: axis {k} needs quantity and scale '
                             f'in {SCALES}')


def calibrate_gridlines(gray: np.ndarray, panel: dict) -> dict:
    """P5b step 2 with linear or log axes."""
    ax, ay = panel['x'], panel['y']
    gx = [(float(v), float(h)) for v, h in panel['gridlines']['x']]
    gy = [(float(v), float(h)) for v, h in panel['gridlines']['y']]
    if len(gx) < 3 or len(gy) < 3:
        raise UsageError(f'panel {panel["id"]}: at least three gridlines per axis')
    rows, _ = P5B._locate_grid(gray, gx, gy)
    if len(rows) < 9:
        raise UsageError(f'panel {panel["id"]}: fewer than 9 intersections found')
    cx1, cy1, _, _ = fit_map([(px, py, axis_value(ax, gx[i][0]), axis_value(ay, gy[j][0]))
                                  for i, j, px, py in rows])
    pred = {(i, j): inverse_map(cx1, cy1, axis_value(ax, gx[i][0]), axis_value(ay, gy[j][0]))
            for i in range(len(gx)) for j in range(len(gy))}
    rows, missing = P5B._locate_grid(gray, gx, gy, hints=pred)
    for i in range(len(gx)):
        if not any(r[0] == i for r in rows):
            raise UsageError(f'panel {panel["id"]}: gridline x = {gx[i][0]} not found')
    for j in range(len(gy)):
        if not any(r[1] == j for r in rows):
            raise UsageError(f'panel {panel["id"]}: gridline y = {gy[j][0]} not found')
    points = [dict(x_value=gx[i][0], y_value=gy[j][0], px=px, py=py,
                   x=axis_value(ax, gx[i][0]), y=axis_value(ay, gy[j][0]))
              for i, j, px, py in rows]
    cx, cy, rms, mx = fit_map([(p['px'], p['py'], p['x'], p['y']) for p in points])
    for p in points:
        p['x_fit'] = P5B.apply_map(cx, p['px'], p['py'])
        p['y_fit'] = P5B.apply_map(cy, p['px'], p['py'])
    span = dict(x=labeled_span(ax, [v for v, _ in gx]), y=labeled_span(ay, [v for v, _ in gy]))
    return _finish_calibration(panel, 'gridlines', points, dict(x=cx, y=cy), rms, mx, span,
                               not_located=[dict(x_value=gx[i][0], y_value=gy[j][0])
                                            for i, j in missing])


def _tick_center(dark: np.ndarray, axis: str, side: str, frame: float, hint: float):
    """Center of a labeled tick (column for x ticks, row for y ticks), from its
    darkness profile 4-16 px inside the frame line at ``frame``."""
    b0, b1 = RB_SETTINGS['tick_band_px']
    win = RB_SETTINGS['tick_window_px']
    inward = {'bottom': -1, 'top': +1, 'left': +1, 'right': -1}[side]
    lines = [int(round(frame)) + inward * k for k in range(b0, b1 + 1)]
    h0 = int(round(hint)) - win
    if axis == 'x':
        prof = np.median(dark[lines, h0:h0 + 2 * win + 1], axis=0)
    else:
        prof = np.median(dark[h0:h0 + 2 * win + 1, lines], axis=1)
    return P5B._profile_center(prof, h0, hint)


def _frame_center(dark: np.ndarray, axis: str, frame_hint: float, at: float, lo: float,
                  hi: float):
    """Center of the frame line (row for an x-tick side, column for a y-tick
    side) from its profile 10-40 px beside the tick, inside the frame."""
    f0, f1 = RB_SETTINGS['frame_band_px']
    win = RB_SETTINGS['frame_window_px']
    beside = [int(round(at)) + s * k for s in (-1, 1) for k in range(f0, f1 + 1)]
    beside = [b for b in beside if lo + 2 <= b <= hi - 2]
    if len(beside) < 5:
        return None
    h0 = int(round(frame_hint)) - win
    if axis == 'x':
        prof = np.median(dark[h0:h0 + 2 * win + 1, beside], axis=1)
    else:
        prof = np.median(dark[beside, h0:h0 + 2 * win + 1], axis=0)
    return P5B._profile_center(prof, h0, frame_hint)


def _exact_lstsq(rows):
    """Least squares a = c0 + c1 px + c2 py in exact rational arithmetic (owner
    ruling 2026-11-13, "Exact refit, keep 1e-12"): every float input is taken as
    its exact Fraction, the 3 x 3 normal equations are solved by Gaussian
    elimination over the rationals, and the coefficients are rounded once to the
    nearest double. No BLAS or LAPACK call, so the map is kernel independent.
    Returns (coefficients, rms residual, max |residual|); the residuals are the
    exact ones of the rounded coefficients, rounded once."""
    import math
    data = [(Fraction(float(px)), Fraction(float(py)), Fraction(float(a))) for px, py, a in rows]
    if len(data) < 3:
        raise UsageError('a map needs at least three points')
    basis = [lambda r: Fraction(1), lambda r: r[0], lambda r: r[1]]
    m = [[sum(fi(r) * fj(r) for r in data) for fj in basis] + [sum(fi(r) * r[2] for r in data)]
         for fi in basis]
    for col in range(3):
        piv = next((k for k in range(col, 3) if m[k][col] != 0), None)
        if piv is None:
            raise UsageError('the calibration points do not determine an affine map')
        m[col], m[piv] = m[piv], m[col]
        for k in range(3):
            if k != col and m[k][col] != 0:
                f = m[k][col] / m[col][col]
                m[k] = [a - f * b for a, b in zip(m[k], m[col])]
    coef = [float(m[k][3] / m[k][k]) for k in range(3)]
    c = [Fraction(v) for v in coef]
    res = [c[0] + c[1] * r[0] + c[2] * r[1] - r[2] for r in data]
    rms = math.sqrt(float(sum(r * r for r in res) / len(res)))
    return coef, rms, float(max(abs(r) for r in res))


def _fit_axis(pts):
    """Exact least-squares affine map for one axis; rows (px, py, a)."""
    return _exact_lstsq(pts)


def fit_map(points):
    """Exact least-squares affine maps for x and y; rows (px, py, X, Y)
    (replaces P5b's floating lstsq, same return layout)."""
    cx, rx, mx = _exact_lstsq([(p[0], p[1], p[2]) for p in points])
    cy, ry, my = _exact_lstsq([(p[0], p[1], p[3]) for p in points])
    return cx, cy, dict(x=rx, y=ry), dict(x=mx, y=my)


def inverse_map(coef_x, coef_y, X: float, Y: float):
    """Pixel of an axis point by Cramer's rule in Python floats (no LAPACK)."""
    a, b, c, d = float(coef_x[1]), float(coef_x[2]), float(coef_y[1]), float(coef_y[2])
    u, v = float(X) - float(coef_x[0]), float(Y) - float(coef_y[0])
    det = a * d - b * c
    return (u * d - b * v) / det, (a * v - u * c) / det

def calibrate_ticks(gray: np.ndarray, panel: dict) -> dict:
    """Labeled ticks on both opposing frame sides (PROGRESS.md S4)."""
    ax, ay = panel['x'], panel['y']
    tk = panel['ticks']
    xl, yt, xr, yb = (float(v) for v in tk['frame_px'])
    dark = 255.0 - gray.astype(float)
    tx = [(float(v), float(h)) for v, h in tk['x']]
    ty = [(float(v), float(h)) for v, h in tk['y']]
    if len(tx) < 2 or len(ty) < 2:
        raise UsageError(f'panel {panel["id"]}: at least two labeled ticks per axis')
    points = []
    for axis, ticks, sides in (('x', tx, (('bottom', yb), ('top', yt))),
                               ('y', ty, (('left', xl), ('right', xr)))):
        for value, hint in ticks:
            for side, frame in sides:
                c = _tick_center(dark, axis, side, frame, hint)
                if c is None:
                    raise UsageError(f'panel {panel["id"]}: {axis} tick {value} not found on '
                                     f'the {side} frame')
                if axis == 'x':
                    f = _frame_center(dark, 'x', frame, c, xl, xr)
                    px, py = c, f
                else:
                    f = _frame_center(dark, 'y', frame, c, yt, yb)
                    px, py = f, c
                if f is None:
                    raise UsageError(f'panel {panel["id"]}: {side} frame line not found at '
                                     f'the {axis} tick {value}')
                a = axis_value(ax if axis == 'x' else ay, value)
                points.append(dict(axis=axis, side=side, value=value, px=float(px),
                                   py=float(py), a=a))
    cx, rx, mx_x = _fit_axis([(p['px'], p['py'], p['a']) for p in points if p['axis'] == 'x'])
    cy, ry, mx_y = _fit_axis([(p['px'], p['py'], p['a']) for p in points if p['axis'] == 'y'])
    for p in points:
        p['fit'] = P5B.apply_map(cx if p['axis'] == 'x' else cy, p['px'], p['py'])
    span = dict(x=labeled_span(ax, [v for v, _ in tx]), y=labeled_span(ay, [v for v, _ in ty]))
    cal = _finish_calibration(panel, 'ticks', points, dict(x=cx, y=cy), dict(x=rx, y=ry),
                              dict(x=mx_x, y=mx_y), span, not_located=[])
    excluded = []
    for ex in tk.get('labels_excluded') or []:
        # a printed label left out of the map (reason stored); its fitted value
        # at the tick located on the bottom frame is reported
        c = _tick_center(dark, 'x', 'bottom', yb, float(ex['hint_px']))
        rec = dict(ex)
        if c is not None:
            rec['px'] = float(c)
            rec['fitted_value'] = from_axis(ax, P5B.apply_map(cx, c, yb))
        excluded.append(rec)
    if excluded:
        cal['labels_excluded'] = excluded
    unlabeled = []
    for side, hints in sorted((tk.get('unlabeled_y') or {}).items()):
        # unlabeled y ticks (not in the map): their fitted values are reported
        # as a check of a sparsely labeled axis (PROGRESS.md S5)
        frame = xl if side == 'left' else xr
        for hint in hints:
            c = _tick_center(dark, 'y', side, frame, float(hint))
            rec = dict(side=side, hint_py=float(hint))
            if c is not None:
                rec['py'] = float(c)
                rec['fitted_value'] = from_axis(ay, P5B.apply_map(cy, frame, c))
            unlabeled.append(rec)
    if unlabeled:
        cal['unlabeled_ticks_y'] = unlabeled
    return cal


def _finish_calibration(panel, kind, points, maps, rms, mx, span, not_located) -> dict:
    ax, ay = panel['x'], panel['y']
    limit = dict(x=unusable_limit(ax, span['x']), y=unusable_limit(ay, span['y']))
    usable = bool(rms['x'] <= limit['x'] and rms['y'] <= limit['y'])
    return dict(kind=kind,
                method=('dark-pixel profile centers near each labeled gridline intersection, two '
                        'passes; one least-squares affine map (exact rational)' if kind == 'gridlines' else
                        'labeled ticks on both opposing frame sides: tick profile 4-16 px inside '
                        'the frame line, frame-line profile beside it; one least-squares affine '
                        'map per axis (exact rational)'),
                points=points, not_located=not_located, map=maps, residual_rms=rms,
                residual_max=mx, labeled_span=span, unusable_limit=limit,
                floor=dict(x=floor_for(ax, span['x']), y=floor_for(ay, span['y'])),
                usable=usable, axis_units=dict(x=ax['scale'], y=ay['scale']))


def calibrate_panel(gray: np.ndarray, panel: dict) -> dict:
    _axes_check(panel)
    if 'gridlines' in panel and 'ticks' in panel:
        raise UsageError(f'panel {panel["id"]}: gridlines or ticks, not both')
    if 'gridlines' in panel:
        return calibrate_gridlines(gray, panel)
    if 'ticks' in panel:
        return calibrate_ticks(gray, panel)
    raise UsageError(f'panel {panel["id"]}: neither gridlines nor ticks')


def panel_box(panel) -> tuple:
    return P5B.panel_box(panel)


# ===========================================================================
# render
# ===========================================================================

def cmd_render(sources_dir, output_dir) -> int:
    pdfs = _sources_found(Path(sources_dir))
    version = _poppler_version()
    out = _fresh_dir(output_dir)
    pages = []
    for key, pdf in pdfs.items():
        for page in RENDER_PAGES[key]:
            png = out / png_name(key, page)
            _render_page(pdf, page, png)
            pages.append(dict(source=key, pdf_page=page,
                              printed_page=page + SOURCES[key]['printed_page_offset'],
                              png=png.name, png_sha256=sha256_file(png),
                              png_size=P5B._png_size(png), command=render_command(page)))
    manifest = dict(schema=RENDER_SCHEMA, task=TASK, created=_now(), poppler_version=version,
                    dpi=DPI, script_sha256=sha256_file(Path(__file__)),
                    p5b_sha256=sha256_file(_P5B_PATH),
                    sources={k: dict(file=SOURCES[k]['file'], sha256=SOURCES[k]['sha256'])
                             for k in pdfs},
                    pages=pages)
    _write_json(manifest, out / 'manifest.json')
    print(f'rendered {len(pages)} pages into {_scrub(out)}', flush=True)
    return 0


def _load_render(render_dir: Path) -> dict:
    man = Path(render_dir) / 'manifest.json'
    if not man.is_file():
        raise UsageError(f'no render manifest: {_scrub(man)}')
    data = json.loads(man.read_text(encoding='utf-8'))
    if data.get('schema') != RENDER_SCHEMA:
        raise UsageError(f'{_scrub(man)}: not a render manifest of this tool')
    return data


def _render_record(render: dict, render_dir: Path, source: str, pdf_pages) -> dict:
    by_key = {(p['source'], p['pdf_page']): p for p in render['pages']}
    records = []
    for page in pdf_pages:
        rec = by_key.get((source, int(page)))
        if rec is None:
            raise UsageError(f'page {source} {page} not rendered')
        png = Path(render_dir) / rec['png']
        if sha256_file(png) != rec['png_sha256']:
            raise UsageError(f'{_scrub(png)}: sha256 differs from the render manifest')
        records.append(dict(pdf_page=rec['pdf_page'], printed_page=rec['printed_page'],
                            png=rec['png'], png_sha256=rec['png_sha256'],
                            png_size=list(rec['png_size']), command=rec['command']))
    return dict(tool='pdftoppm', poppler_version=render['poppler_version'], dpi=render['dpi'],
                pages=records)


def _doc_pages(doc) -> list:
    return sorted({int(p['pdf_page']) for p in doc['panels']})


def _check_spec_head(path: Path, doc: dict) -> None:
    if doc.get('format') != SCHEMA:
        raise UsageError(f'{_scrub(path)}: format must be {SCHEMA}')
    if doc.get('msrnoise_values_seen') is not False:
        raise UsageError(f'{_scrub(path)}: msrnoise_values_seen must be false')
    if doc.get('id') not in FIGURE_IDS or path.stem != doc.get('id'):
        raise UsageError(f'{_scrub(path)}: id must be one of {FIGURE_IDS} and the file stem')
    src = doc.get('source') or {}
    pin = SOURCES.get(src.get('id'))
    if pin is None or src.get('sha256') != pin['sha256'] or src.get('file') != pin['file']:
        raise UsageError(f'{_scrub(path)}: source must be a pinned report')


def cmd_calibrate(specs, render_dir, output_dir) -> int:
    render = _load_render(Path(render_dir))
    loaded = [(Path(s), _load_yaml(Path(s))) for s in specs]
    for path, spec in loaded:
        _check_spec_head(path, spec)
    out = _fresh_dir(output_dir)
    unusable = []
    for path, spec in loaded:
        src = spec['source']['id']
        spec['render'] = _render_record(render, Path(render_dir), src, _doc_pages(spec))
        for panel in spec['panels']:
            png = Path(render_dir) / png_name(src, int(panel['pdf_page']))
            cal = calibrate_panel(P5B.load_gray(png), panel)
            panel['calibration'] = cal
            if not cal['usable']:
                unusable.append(f'{spec["id"]}:{panel["id"]}')
            print(f'{spec["id"]}:{panel["id"]} ({cal["kind"]}) rms x {cal["residual_rms"]["x"]:.4g}'
                  f' y {cal["residual_rms"]["y"]:.4g} max x {cal["residual_max"]["x"]:.4g} y '
                  f'{cal["residual_max"]["y"]:.4g} limit x {cal["unusable_limit"]["x"]:.4g} y '
                  f'{cal["unusable_limit"]["y"]:.4g} usable {cal["usable"]}', flush=True)
        _dump_yaml(spec, out / path.name)
        _overlay_calibration(spec, Path(render_dir), out)
    code = 2 if unusable else 0
    _write_manifest(out, 'calibrate', [p for p, _ in loaded], code)
    if unusable:
        print('UNUSABLE panels (stop for the owner): ' + ', '.join(unusable), file=sys.stderr)
    return code


# ===========================================================================
# read
# ===========================================================================

def curve_nodes(panel: dict, curve: dict, lo_ax: float, hi_ax: float) -> list:
    """The node abscissas of a curve: explicit values, or mantissas x 10^k
    inside the traced span on a log axis (card G (iv), (v)).

    The two forms differ outside the trace: mantissa nodes are only those
    inside the traced span ``[lo_ax, hi_ax]`` (a mantissa beyond the end of
    the trace yields no node and no flag), while explicit nodes are all
    returned and ``read_curve`` records each one outside the span as
    missing (ambiguous, with a reason)."""
    spec = curve['nodes']
    if 'values' in spec:
        return [float(v) for v in spec['values']]
    if panel['x']['scale'] != 'log10':
        raise UsageError(f'curve {curve["id"]}: mantissa nodes need a log x axis')
    out = []
    mant = [float(m) for m in spec['mantissas']]
    for k in range(int(math.floor(lo_ax)) - 1, int(math.ceil(hi_ax)) + 1):
        for m in mant:
            v = float(f'{m}e{k:+d}')
            if lo_ax - 1e-12 <= math.log10(v) <= hi_ax + 1e-12:
                out.append(v)
    return sorted(out)


def read_curve(panel, curve, traces) -> dict:
    """Nodes of one curve (P5b step 3 without the extremum reads)."""
    cal = panel['calibration']
    trace = traces[curve['id']]['trace']
    w_px = traces[curve['id']]['w_px']
    cols = sorted(trace)
    xs_all = [P5B.apply_map(cal['map']['x'], c, trace[c][0]) for c in cols]
    lo_ax, hi_ax = min(xs_all[0], xs_all[-1]), max(xs_all[0], xs_all[-1])
    manual = {float(k): v for k, v in (curve.get('ambiguous_nodes') or {}).items()}
    nodes = []
    for node in curve_nodes(panel, curve, lo_ax, hi_ax):
        X = axis_value(panel['x'], node)
        if not (lo_ax - 1e-12 <= X <= hi_ax + 1e-12):
            nodes.append(dict(node=node, ambiguous=True, missing=True,
                              reason='outside the traced span of the curve'))
            continue
        py0 = float(np.interp(X, xs_all, [trace[c][0] for c in cols]))
        px = P5B.pixel_for_x(cal['map']['x'], X, py0)
        py, gap = None, None
        for _ in range(8):
            py, gap = P5B._trace_at(trace, px)
            if py is None:
                break
            px = P5B.pixel_for_x(cal['map']['x'], X, py)
        if py is None:
            nodes.append(dict(node=node, ambiguous=True, missing=True,
                              reason='no trace at the node column'))
            continue
        rec = dict(node=node)
        rec.update(_value_record(panel, px, py))
        reasons = []
        if gap and gap > P5B.DIGITIZER['bridge_max_px']:
            reasons.append(f'gap of {gap} columns without a dark run (bridged linearly)')
        elif gap:
            rec['bridged_gap_columns'] = int(gap)
        reasons += P5B._near_curves(curve['id'], w_px, traces, px, py)
        c_near = int(round(px))
        if c_near in trace and not gap:
            why = P5B._merged(trace, c_near, w_px)
            if why:
                reasons.append(why)
        if node in manual:
            reasons.append(f'digitizer: {manual[node]}')
        rec['ambiguous'] = bool(reasons)
        if reasons:
            rec['reason'] = '; '.join(reasons)
        nodes.append(rec)
    w_ax, u = _panel_u(panel, w_px)
    return dict(nodes=nodes, line_width_px=w_px, line_width_axis=w_ax, uncertainty=u,
                span=dict(px=[int(cols[0]), int(cols[-1])], x=[lo_ax, hi_ax]),
                trace_columns=len(trace))


def read_points(panel, pset, image, w_px) -> dict:
    if pset.get('assign') is not None and len(pset['assign']) != len(pset['hints']):
        raise UsageError(f'set {pset["id"]}: one assign entry per hint')
    pts = []
    for k, h in enumerate(pset['hints']):
        try:
            px, py, score = P5B.refine_symbol(image, pset['symbol'], h)
        except P5B.UsageError as exc:
            raise UsageError(f'set {pset["id"]}: {exc}') from None
        rec = dict(index=k)
        rec.update(_value_record(panel, px, py))
        rec['match_score'] = score
        reasons = []
        if score < P5B.DIGITIZER['symbol_min_score']:
            reasons.append(f'template score {score:.2f} < {P5B.DIGITIZER["symbol_min_score"]}')
        if len(h) > 2 and h[2]:
            reasons.append(f'digitizer: {h[2]}')
        if pset.get('assign') is not None:
            # [2318] Fig. 11: scheme, frequency and role of each symbol (PROGRESS.md S9)
            a = pset['assign'][k]
            for key in ('scheme', 'frequency_cps', 'role', 'arrow_to', 'exclude_from_refits'):
                if key in a:
                    rec[key] = a[key]
            if a.get('role') == 'callout':
                reasons.append(f'callout displaced for legibility; its arrow points to '
                               f'{a["arrow_to"]}, which carries the value')
        rec['ambiguous'] = bool(reasons)
        if reasons:
            rec['reason'] = '; '.join(reasons)
        pts.append(rec)
    w_ax, u = _panel_u(panel, w_px)
    return dict(points=pts, reading=dict(line_width_px=w_px, line_width_axis=w_ax, uncertainty=u))


def bin_edges(k: int) -> tuple:
    """Bin k spans [(k - 1/2) d, (k + 1/2) d]: the drawn step is centered on k d
    (owner ruling 2026-11-13; card G (iii) had [k d, (k + 1) d])."""
    return BIN_WIDTH * k - BIN_WIDTH / 2, BIN_WIDTH * k + BIN_WIDTH / 2


def read_histograms(panel, clean, box) -> None:
    """Bins k = 1..34 of every spectrum (card G (iii); PROGRESS.md S10)."""
    cal = panel['calibration']
    if panel['x']['scale'] != 'linear':
        raise UsageError('histogram panel needs a linear frequency axis')
    win = RB_SETTINGS['histogram_window_px']
    for hist in panel['histograms']:
        hints = {int(h[0]): (None if h[1] is None else float(h[1])) for h in hist['hints']}
        manual = {int(h[0]): str(h[2]) for h in hist['hints'] if len(h) > 2 and h[2]}
        if sorted(hints) != list(range(BIN_FIRST, BIN_LAST + 1)):
            raise UsageError(f'histogram {hist["id"]}: one hint row per bin k = '
                             f'{BIN_FIRST}..{BIN_LAST}')
        bins = []
        for k in range(BIN_FIRST, BIN_LAST + 1):
            lo, hi = bin_edges(k)
            hy = hints[k]
            if hy is None:
                # no step drawn in this bin (digitizer, with its reason)
                bins.append(dict(k=k, x_lo=float(lo), x_hi=float(hi), n_found=0,
                                 _reasons=[f'digitizer: {manual.get(k, "no step drawn")}']))
                continue
            q = BIN_WIDTH / 4
            c_lo = int(math.ceil(pixel_for_x(panel, float(lo + q), hy)))
            c_hi = int(math.floor(pixel_for_x(panel, float(hi - q), hy)))
            tr = P5B.trace_curve(clean, box, [(c_lo, hy), (c_hi, hy)], window=win)
            ncol = c_hi - c_lo + 1
            rec = dict(k=k, x_lo=float(lo), x_hi=float(hi), columns=[c_lo, c_hi],
                       n_columns=ncol, n_found=len(tr))
            reasons = []
            if len(tr) < RB_SETTINGS['histogram_found_share'] * ncol or not tr:
                reasons.append(f'run found in {len(tr)} of {ncol} central-half columns')
            if tr:
                centers = [v[0] for v in tr.values()]
                lengths = [v[1] for v in tr.values()]
                py = float(np.median(centers))
                px = pixel_for_x(panel, float((lo + hi) / 2), py)
                rec.update(_value_record(panel, px, py))
                rec['run_lengths_px'] = [int(v) for v in lengths]
                rec['spread_px'] = float(max(centers) - min(centers))
            if k in manual:
                reasons.append(f'digitizer: {manual[k]}')
            rec['_reasons'] = reasons
            bins.append(rec)
        found = [L for b in bins for L in b.get('run_lengths_px', [])]
        w_px = float(np.median(found)) if found else 3.0
        for b in bins:
            if 'spread_px' in b and b['spread_px'] > RB_SETTINGS['histogram_spread_widths'] * w_px:
                b['_reasons'].append(f'run centers spread {b["spread_px"]:.1f} px > '
                                     f'{RB_SETTINGS["histogram_spread_widths"]:g} line widths '
                                     f'({w_px:.1f} px): not one horizontal run')
        hist['bins'] = bins
        w_ax, u = _panel_u(panel, w_px)
        hist['reading'] = dict(line_width_px=w_px, line_width_axis=w_ax, uncertainty=u,
                               bin_width=f'{BIN_WIDTH.numerator}/{BIN_WIDTH.denominator}',
                               bins_read=[BIN_FIRST, BIN_LAST])
    hs = panel['histograms']
    lim_w = RB_SETTINGS['histogram_other_widths']
    for a in range(len(hs)):
        for b in range(a + 1, len(hs)):
            wa = hs[a]['reading']['line_width_px']
            wb = hs[b]['reading']['line_width_px']
            for ba, bb in zip(hs[a]['bins'], hs[b]['bins']):
                if 'py' in ba and 'py' in bb and abs(ba['py'] - bb['py']) < lim_w * max(wa, wb):
                    why = (f'spectra {hs[a]["id"]} and {hs[b]["id"]} within '
                           f'{abs(ba["py"] - bb["py"]):.1f} px (< {lim_w:g} line widths)')
                    ba['_reasons'].append(why)
                    bb['_reasons'].append(why)
    for h in hs:
        for b in h['bins']:
            reasons = b.pop('_reasons')
            b['ambiguous'] = bool(reasons)
            if reasons:
                b['reason'] = '; '.join(reasons)


def read_bar_ends(panel, gray) -> None:
    """Error-bar ends (PROGRESS.md S11): the cap row and the bar column."""
    dark = 255.0 - gray.astype(float)
    cal = panel['calibration']
    half = RB_SETTINGS['bar_cap_half_px']
    win = RB_SETTINGS['bar_cap_window_px']
    r0, r1 = RB_SETTINGS['bar_column_rows_px']
    grid_rows = []
    for p in cal['points']:
        grid_rows.append(p['py'])
    for bars in panel.get('bar_ends') or []:
        ends = []
        for h in bars['hints']:
            idx, end, hx, hy = int(h[0]), str(h[1]), float(h[2]), float(h[3])
            if end not in ('upper', 'lower'):
                raise UsageError(f'bar end {h}: end must be upper or lower')
            c0 = int(round(hx)) - half
            y0 = int(round(hy)) - win
            prof = dark[y0:y0 + 2 * win + 1, c0:c0 + 2 * half + 1].mean(axis=1)
            py = P5B._profile_center(prof, y0, hy)
            if py is None:
                raise UsageError(f'bar end {h}: cap not found')
            sgn = 1 if end == 'upper' else -1
            rows = [int(round(py)) + sgn * k for k in range(r0, r1 + 1)]
            x0 = int(round(hx)) - win
            prof = np.median(dark[rows, x0:x0 + 2 * win + 1], axis=0)
            px = P5B._profile_center(prof, x0, hx)
            if px is None:
                raise UsageError(f'bar end {h}: bar column not found')
            rec = dict(point=idx, end=end)
            rec.update(_value_record(panel, px, py))
            reasons = []
            near = [abs(g - py) for g in grid_rows if abs(g - py) <= RB_SETTINGS['bar_grid_px']]
            if near:
                reasons.append(f'a labeled gridline within {min(near):.1f} px of the cap row')
            if len(h) > 4 and h[4]:
                reasons.append(f'digitizer: {h[4]}')
            rec['ambiguous'] = bool(reasons)
            if reasons:
                rec['reason'] = '; '.join(reasons)
            ends.append(rec)
        bars['ends'] = ends
        w_px = float(bars.get('line_width_px', 3.0))
        w_ax, u = _panel_u(panel, w_px)
        bars['reading'] = dict(line_width_px=w_px, line_width_axis=w_ax, uncertainty=u)


def read_panel(gray: np.ndarray, panel: dict) -> dict:
    box, clean, full, traces = P5B._panel_traces(gray, panel)
    for curve in panel.get('curves', []):
        curve['reading'] = read_curve(panel, curve, traces)
    widths = [t['w_px'] for t in traces.values()]
    w_panel = float(np.median(widths)) if widths else float(panel.get('line_width_px', 3.0))
    sym = P5B._symbol_image(full, traces)
    for ps in panel.get('point_sets', []):
        res = read_points(panel, ps, sym, w_panel)
        ps['points'] = res['points']
        ps['reading'] = res['reading']
    if panel.get('point_sets'):
        P5B._mark_duplicates(panel)
    if panel.get('histograms'):
        read_histograms(panel, clean, box)
    if panel.get('bar_ends'):
        read_bar_ends(panel, gray)
    panel['_traces'] = traces
    return panel


def cmd_read(files, render_dir, output_dir) -> int:
    render = _load_render(Path(render_dir))
    loaded = [(Path(f), _load_yaml(Path(f))) for f in files]
    for path, doc in loaded:
        _check_spec_head(path, doc)
    out = _fresh_dir(output_dir)
    for path, doc in loaded:
        src = doc['source']['id']
        rec = _render_record(render, Path(render_dir), src, _doc_pages(doc))
        if rec != doc.get('render'):
            raise UsageError(f'{_scrub(path)}: render record differs from the render directory')
        traces = {}
        for panel in doc['panels']:
            if not panel['calibration']['usable']:
                raise UsageError(f'{_scrub(path)}: panel {panel["id"]} is unusable')
            png = Path(render_dir) / png_name(src, int(panel['pdf_page']))
            read_panel(P5B.load_gray(png), panel)
            traces[panel['id']] = panel.pop('_traces')
        doc['digitizer'] = dict(P5B.DIGITIZER)
        doc['rb_settings'] = {k: list(v) if isinstance(v, tuple) else v
                              for k, v in RB_SETTINGS.items()}
        doc['uncertainty_rule'] = dict(
            formula='u = max(floor, 2 r_cal + w/2) per axis; r_cal the RMS calibration residual '
                    'of that axis, w the line width in that axis units',
            floors=dict(log_frequency_decade=LOG_FLOOR_FREQUENCY, log_other_decade=LOG_FLOOR_OTHER,
                        linear_share_of_labeled_span=LINEAR_FLOOR_SHARE))
        _dump_yaml(doc, out / path.name)
        _overlay_readings(doc, traces, Path(render_dir), out)
        print(f'{doc["id"]}: {_counts_line(doc)}', flush=True)
    _write_manifest(out, 'read', [p for p, _ in loaded], 0)
    return 0


def _counts(doc) -> dict:
    c = dict(nodes=0, nodes_ambiguous=0, points=0, points_ambiguous=0, bins=0,
             bins_ambiguous=0, bar_ends=0, bar_ends_ambiguous=0)
    for p in doc['panels']:
        for cv in p.get('curves', []):
            for n in cv['reading']['nodes']:
                c['nodes'] += 1
                c['nodes_ambiguous'] += bool(n['ambiguous'])
        for s in p.get('point_sets', []):
            for q in s['points']:
                c['points'] += 1
                c['points_ambiguous'] += bool(q['ambiguous'])
        for h in p.get('histograms', []):
            for b in h['bins']:
                c['bins'] += 1
                c['bins_ambiguous'] += bool(b['ambiguous'])
        for be in p.get('bar_ends', []):
            for e in be['ends']:
                c['bar_ends'] += 1
                c['bar_ends_ambiguous'] += bool(e['ambiguous'])
    return c


def _counts_line(doc) -> str:
    c = _counts(doc)
    return ', '.join(f'{k} {v}' for k, v in c.items() if v or not k.endswith('ambiguous'))


# ===========================================================================
# survey (P5b, with stored bar ends as explanations)
# ===========================================================================

def cmd_survey(files, render_dir, output_dir) -> int:
    render = _load_render(Path(render_dir))
    loaded = [(Path(f), _load_yaml(Path(f))) for f in files]
    bound = {}
    for path, doc in loaded:
        _check_spec_head(path, doc)
        # the render must be the one the YAML was read on, as for ``read``
        rec = _render_record(render, Path(render_dir), doc['source']['id'], _doc_pages(doc))
        if rec != doc.get('render'):
            raise UsageError(f'{_scrub(path)}: render record differs from the render directory')
        bound[path.name] = {pg['png']: pg['png_sha256'] for pg in rec['pages']}
    out = _fresh_dir(output_dir)
    record = dict(format=SURVEY_SCHEMA, task=TASK, created=_now(), environment=_environment(),
                  settings=dict(P5B.SURVEY),
                  render_manifest_sha256=sha256_file(Path(render_dir) / 'manifest.json'),
                  files={})
    total = 0
    for path, doc in loaded:
        if doc['id'] not in SYMBOL_PANELS:
            continue
        src = doc['source']['id']
        panels = {}
        for panel in doc['panels']:
            if not panel.get('point_sets'):
                continue
            if 'reading' not in panel['point_sets'][0]:
                raise UsageError(f'{_scrub(path)}: panel {panel["id"]} is not read')
            pan = copy.deepcopy(panel)
            sv = pan.setdefault('survey', {})
            nots = list(sv.get('not_symbols') or [])
            for be in pan.get('bar_ends') or []:
                for e in be['ends']:
                    nots.append([e['px'], e['py'], f'stored bar end {be["id"]}[{e["point"]}] '
                                                   f'{e["end"]}'])
            # stored dots explain the marks at their positions; they are not a
            # template type of the search (a 9 px disk matches any stroke)
            dot_sets = [ps for ps in pan['point_sets'] if ps['symbol']['shape'] == 'dot']
            for ps in dot_sets:
                for q in ps['points']:
                    nots.append([q['px'], q['py'], f'stored dot {ps["id"]}[{q["index"]}]'])
            pan['point_sets'] = [ps for ps in pan['point_sets'] if ps not in dot_sets]
            sv['not_symbols'] = nots
            png = Path(render_dir) / png_name(src, int(panel['pdf_page']))
            res = P5B.survey_panel(P5B.load_gray(png), pan)
            panels[panel['id']] = res
            total += res['unexplained']
            nst = sum(1 for c in res['template_candidates'] if c['status'] == 'stored')
            print(f'{doc["id"]}:{panel["id"]} stored points {res["stored_points"]}, template '
                  f'candidates {len(res["template_candidates"])} (stored {nst}), residual '
                  f'components {len(res["residual_components"])}, holes {len(res["holes"])}, '
                  f'unexplained {res["unexplained"]}', flush=True)
        record['files'][path.name] = dict(sha256=sha256_file(path), png_sha256=bound[path.name],
                                          panels=panels)
    record['unexplained'] = total
    record['exit_code'] = 0 if total == 0 else 1
    _write_json(record, out / 'survey.json')
    _write_manifest(out, 'survey', [p for p, _ in loaded], record['exit_code'])
    return record['exit_code']


# ===========================================================================
# overlays (scratch inspection; not records)
# ===========================================================================

def _overlay_calibration(spec, render_dir: Path, out: Path) -> None:
    from PIL import Image, ImageDraw
    src = spec['source']['id']
    for panel in spec['panels']:
        png = render_dir / png_name(src, int(panel['pdf_page']))
        with Image.open(png) as im:
            im = im.convert('RGB')
        d = ImageDraw.Draw(im)
        for p in panel['calibration']['points']:
            d.ellipse([p['px'] - 4, p['py'] - 4, p['px'] + 4, p['py'] + 4], outline=(255, 0, 0),
                      width=2)
        x0, y0, x1, y1 = panel_box(panel)
        im.crop((max(x0 - 60, 0), max(y0 - 60, 0), x1 + 60, y1 + 60)).save(
            out / f'{spec["id"]}_{panel["id"]}_cal.png')


_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (128, 128, 0)]


def _overlay_readings(doc, traces, render_dir: Path, out: Path) -> None:
    from PIL import Image, ImageDraw
    src = doc['source']['id']
    for panel in doc['panels']:
        png = render_dir / png_name(src, int(panel['pdf_page']))
        with Image.open(png) as im:
            im = im.convert('RGB')
        d = ImageDraw.Draw(im)
        for k, curve in enumerate(panel.get('curves', [])):
            col = _COLORS[k % len(_COLORS)]
            for c, (py, _) in traces[panel['id']][curve['id']]['trace'].items():
                d.point((c, py), fill=col)
            for n in curve['reading']['nodes']:
                if 'px' not in n:
                    continue
                d.rectangle([n['px'] - 6, n['py'] - 6, n['px'] + 6, n['py'] + 6],
                            outline=(0, 0, 0) if n['ambiguous'] else col, width=2)
        for k, ps in enumerate(panel.get('point_sets', [])):
            col = _COLORS[(k + 3) % len(_COLORS)]
            for p in ps['points']:
                d.ellipse([p['px'] - 3, p['py'] - 3, p['px'] + 3, p['py'] + 3],
                          fill=(0, 0, 0) if p['ambiguous'] else col)
        for k, h in enumerate(panel.get('histograms', [])):
            col = _COLORS[(k + 1) % len(_COLORS)]
            for b in h['bins']:
                if 'px' in b:
                    c0, c1 = b['columns']
                    d.line([c0, b['py'], c1, b['py']], fill=(0, 0, 0) if b['ambiguous'] else col,
                           width=3)
        for be in panel.get('bar_ends', []):
            for e in be['ends']:
                d.line([e['px'] - 8, e['py'], e['px'] + 8, e['py']], fill=(0, 130, 200), width=2)
        x0, y0, x1, y1 = panel_box(panel)
        im.crop((max(x0 - 60, 0), max(y0 - 60, 0), x1 + 60, y1 + 60)).save(
            out / f'{doc["id"]}_{panel["id"]}_read.png')


# ===========================================================================
# check (DG-1, DG-2, DG-3, DG-4)
# ===========================================================================

REQUIRED_TOP = ('format', 'id', 'kind', 'source', 'figure', 'render', 'identity',
                'msrnoise_values_seen', 'panels', 'digitizer', 'rb_settings',
                'uncertainty_rule')
REQUIRED_SOURCE = ('id', 'file', 'sha256', 'url', 'citation')
REQUIRED_FIGURE = ('label', 'caption', 'pdf_page', 'printed_page', 'wording')
REQUIRED_RENDER = ('tool', 'poppler_version', 'dpi', 'pages')
REQUIRED_PAGE = ('pdf_page', 'printed_page', 'png', 'png_sha256', 'png_size', 'command')
REQUIRED_VALUE = ('px', 'py', 'x', 'y', 'x_value', 'y_value', 'ambiguous')
REQUIRED_CURVE = ('id', 'kind', 'label', 'nodes', 'hints', 'reading')
REQUIRED_SET = ('id', 'kind', 'label', 'symbol', 'hints', 'points', 'reading')
REQUIRED_HIST = ('id', 'kind', 'label', 'hints', 'bins', 'reading')
REQUIRED_BARS = ('id', 'of_set', 'hints', 'ends', 'reading')
DATA_KINDS = ('calculated', 'measured', 'inferred', 'connector')

# [2318] Fig. 11: legend scheme -> RA transcription table (the analog value is p. 33)
FIG11_TABLES = {'d_analog_cpsd': 'tm2318_table1', 'fourco': 'tm2318_table2',
                'cabs': 'tm2318_table3'}
FIG11_ANALOG_ITEM = 'tm2318_p33_g_analog'
HARMONIC = 0.025   # cps


class _Checker:
    def __init__(self):
        self.items = []

    def add(self, criterion, file, item, ok, detail=''):
        self.items.append(dict(criterion=criterion, file=file, item=item, ok=bool(ok),
                               detail=str(detail)))
        return ok


def _missing(d, keys):
    return [k for k in keys if not isinstance(d, dict) or k not in d]


def _close(a, b, tol=RECOMPUTE_TOL) -> bool:
    return (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and not isinstance(a, bool) and abs(a - b) <= tol)


def _close_rel(a, b, tol=RECOMPUTE_TOL) -> bool:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-300)


def _check_value(ck, name, where, panel, rec) -> None:
    miss = _missing(rec, REQUIRED_VALUE)
    if miss:
        ck.add('DG-1', name, where, False, f'missing {miss}')
        return
    if rec['ambiguous'] and not rec.get('reason'):
        ck.add('DG-1', name, where, False, 'ambiguous without a reason')
    cal = panel['calibration']
    X = map_x(panel, rec['px'], rec['py'])
    Y = P5B.apply_map(cal['map']['y'], rec['px'], rec['py'])
    ok = (_close(X, rec['x']) and _close(Y, rec['y'])
          and _close_rel(from_axis(panel['x'], X), rec['x_value'])
          and _close_rel(from_axis(panel['y'], Y), rec['y_value']))
    ck.add('DG-2', name, where, ok,
           '' if ok else f'recomputed ({X!r}, {Y!r}) vs stored ({rec["x"]!r}, {rec["y"]!r})')


def _check_uncertainty(ck, name, where, panel, reading) -> None:
    miss = _missing(reading, ('line_width_px', 'line_width_axis', 'uncertainty'))
    if miss:
        ck.add('DG-1', name, where + ' reading', False, f'missing {miss}')
        return
    cal = panel['calibration']
    w = reading['line_width_px']
    wx = w * P5B.axis_scale(cal['map']['x'])
    wy = w * P5B.axis_scale(cal['map']['y'])
    span = cal['labeled_span']
    fx = floor_for(panel['x'], span['x'])
    fy = floor_for(panel['y'], span['y'])
    ux = uncertainty(fx, cal['residual_rms']['x'], wx)
    uy = uncertainty(fy, cal['residual_rms']['y'], wy)
    ok = (_close_rel(wx, reading['line_width_axis']['x'])
          and _close_rel(wy, reading['line_width_axis']['y'])
          and _close_rel(ux, reading['uncertainty']['x'])
          and _close_rel(uy, reading['uncertainty']['y'])
          and _close_rel(fx, cal['floor']['x']) and _close_rel(fy, cal['floor']['y']))
    ck.add('DG-2', name, where + ' uncertainty', ok,
           '' if ok else f'rule gives ({ux!r}, {uy!r}), stored {reading["uncertainty"]!r}')


def _check_calibration(ck, name, panel) -> None:
    where = f'panel {panel.get("id")} calibration'
    cal = panel.get('calibration')
    miss = _missing(cal, ('kind', 'points', 'map', 'residual_rms', 'residual_max', 'usable',
                          'labeled_span', 'unusable_limit', 'floor'))
    if miss:
        ck.add('DG-1', name, where, False, f'missing {miss}')
        return
    ax, ay = panel['x'], panel['y']
    pts = cal['points']
    if cal['kind'] == 'gridlines':
        gx = [float(v) for v, _ in panel['gridlines']['x']]
        gy = [float(v) for v, _ in panel['gridlines']['y']]
        pairs = {(float(p['x_value']), float(p['y_value'])) for p in pts}
        gone = {(float(p['x_value']), float(p['y_value'])) for p in cal.get('not_located') or []}
        ok_grid = (len(gx) >= 3 and len(gy) >= 3 and len(pts) >= 9
                   and {float(p['x_value']) for p in pts} == set(gx)
                   and {float(p['y_value']) for p in pts} == set(gy)
                   and not (pairs & gone) and (pairs | gone) == {(a, b) for a in gx for b in gy})
        ck.add('DG-1', name, where + ' gridlines', ok_grid,
               f'{len(gx)} x, {len(gy)} y lines, {len(pts)} intersections')
        ok_ax = all(_close(axis_value(ax, p['x_value']), p['x'])
                    and _close(axis_value(ay, p['y_value']), p['y']) for p in pts)
        cx, cy, rms, mx = fit_map([(p['px'], p['py'], p['x'], p['y']) for p in pts])
        fx = (gx, gy)
    elif cal['kind'] == 'ticks':
        tx = [float(v) for v, _ in panel['ticks']['x']]
        ty = [float(v) for v, _ in panel['ticks']['y']]
        want = ({('x', v, s) for v in tx for s in ('bottom', 'top')}
                | {('y', v, s) for v in ty for s in ('left', 'right')})
        got = [(p['axis'], float(p['value']), p['side']) for p in pts]
        ok_grid = sorted(got) == sorted(want) and len(tx) >= 2 and len(ty) >= 2
        ck.add('DG-1', name, where + ' ticks', ok_grid,
               f'{len(tx)} x, {len(ty)} y labeled ticks, {len(pts)} tick points')
        ok_ax = all(_close(axis_value(ax if p['axis'] == 'x' else ay, p['value']), p['a'])
                    for p in pts)
        cx, rx, mxx = _fit_axis([(p['px'], p['py'], p['a']) for p in pts if p['axis'] == 'x'])
        cy, ry, mxy = _fit_axis([(p['px'], p['py'], p['a']) for p in pts if p['axis'] == 'y'])
        rms, mx = dict(x=rx, y=ry), dict(x=mxx, y=mxy)
        fx = (tx, ty)
    else:
        ck.add('DG-1', name, where + ' kind', False, cal['kind'])
        return
    probe = [(p['px'], p['py']) for p in pts]
    pred_ok = all(_close(P5B.apply_map(cx, a, b), P5B.apply_map(cal['map']['x'], a, b))
                  and _close(P5B.apply_map(cy, a, b), P5B.apply_map(cal['map']['y'], a, b))
                  for a, b in probe)
    res_ok = (_close(rms['x'], cal['residual_rms']['x']) and _close(rms['y'], cal['residual_rms']['y'])
              and _close(mx['x'], cal['residual_max']['x'])
              and _close(mx['y'], cal['residual_max']['y']))
    span = dict(x=labeled_span(ax, fx[0]), y=labeled_span(ay, fx[1]))
    span_ok = _close_rel(span['x'], cal['labeled_span']['x']) and \
        _close_rel(span['y'], cal['labeled_span']['y'])
    ck.add('DG-2', name, where + ' map refit', ok_ax and pred_ok and res_ok and span_ok,
           f'rms x {rms["x"]:.4g} y {rms["y"]:.4g}; max x {mx["x"]:.4g} y {mx["y"]:.4g}')
    lim = dict(x=unusable_limit(ax, span['x']), y=unusable_limit(ay, span['y']))
    usable = rms['x'] <= lim['x'] and rms['y'] <= lim['y']
    ck.add('DG-1', name, where + ' usable', usable and cal['usable'] is True,
           f'limits x {lim["x"]:.4g} y {lim["y"]:.4g}')


def _check_identity(ck, name, where, obj, required) -> bool:
    miss = _missing(obj, required)
    if miss:
        ck.add('DG-1', name, where, False, f'missing {miss}')
        return False
    ok = obj['kind'] in DATA_KINDS and isinstance(obj['label'], str) and obj['label'].strip()
    ck.add('DG-1', name, where + ' identity', ok, obj.get('kind'))
    return True


def _check_panel(ck, name, panel, pages) -> None:
    pid = panel.get('id')
    ck.add('DG-1', name, f'panel {pid} not pending', 'pending' not in panel,
           panel.get('pending', ''))
    miss = _missing(panel, ('id', 'pdf_page', 'x', 'y', 'calibration'))
    if miss:
        ck.add('DG-1', name, f'panel {pid}', False, f'missing {miss}')
        return
    ck.add('DG-1', name, f'panel {pid} page rendered', panel['pdf_page'] in pages)
    okq = all(isinstance(panel[k], dict) and panel[k].get('scale') in SCALES
              and panel[k].get('quantity') and panel[k].get('unit') is not None for k in 'xy')
    ck.add('DG-1', name, f'panel {pid} axes', okq)
    if not okq:
        return
    xm = panel.get('x_map', 'affine')
    ck.add('DG-1', name, f'panel {pid} x map', xm in X_MAPS and
           (xm == 'affine' or 'gridlines' in panel), xm)
    _check_calibration(ck, name, panel)
    if not any(panel.get(k) for k in ('curves', 'point_sets', 'histograms')):
        ck.add('DG-1', name, f'panel {pid} has data', False, 'no curve, symbol or histogram')
    for curve in panel.get('curves') or []:
        where = f'panel {pid} curve {curve.get("id")}'
        if not _check_identity(ck, name, where, curve, REQUIRED_CURVE):
            continue
        rd = curve['reading']
        if _missing(rd, ('nodes', 'span')):
            ck.add('DG-1', name, where, False, 'reading without nodes or span')
            continue
        expected = curve_nodes(panel, curve, *rd['span']['x'])
        ck.add('DG-1', name, where + ' node set',
               sorted(float(n['node']) for n in rd['nodes']) == sorted(expected),
               f'{len(expected)} expected, {len(rd["nodes"])} stored')
        for n in rd['nodes']:
            tag = f'{where} node {n.get("node")}'
            if n.get('missing'):
                ck.add('DG-1', name, tag, n.get('ambiguous') is True and bool(n.get('reason')),
                       'missing node flagged with a reason')
                continue
            ck.add('DG-1', name, tag + ' abscissa',
                   _close(axis_value(panel['x'], float(n['node'])), n.get('x', float('nan')), 1e-9))
            _check_value(ck, name, tag, panel, n)
        _check_uncertainty(ck, name, where, panel, rd)
    for ps in panel.get('point_sets') or []:
        where = f'panel {pid} set {ps.get("id")}'
        if not _check_identity(ck, name, where, ps, REQUIRED_SET):
            continue
        ck.add('DG-1', name, where + ' one point per hint', len(ps['points']) == len(ps['hints']))
        for p in ps['points']:
            _check_value(ck, name, f'{where} point {p.get("index")}', panel, p)
        _check_uncertainty(ck, name, where, panel, ps['reading'])
    for h in panel.get('histograms') or []:
        where = f'panel {pid} histogram {h.get("id")}'
        if not _check_identity(ck, name, where, h, REQUIRED_HIST):
            continue
        ks = [b.get('k') for b in h['bins']]
        ck.add('DG-1', name, where + ' bins k = 1..34', ks == list(range(BIN_FIRST, BIN_LAST + 1)))
        for b in h['bins']:
            tag = f'{where} bin {b.get("k")}'
            lo, hi = bin_edges(int(b['k']))
            ck.add('DG-2', name, tag + ' edges', _close(float(lo), b.get('x_lo'))
                   and _close(float(hi), b.get('x_hi')))
            if 'px' not in b:
                ck.add('DG-1', name, tag, b.get('ambiguous') is True and bool(b.get('reason')),
                       'no run: flagged with a reason')
                continue
            _check_value(ck, name, tag, panel, b)
            cal = panel['calibration']
            xmid = map_x(panel, b['px'], b['py'])
            ck.add('DG-2', name, tag + ' read at the bin center',
                   _close(xmid, float((lo + hi) / 2), 1e-9))
        _check_uncertainty(ck, name, where, panel, h['reading'])
    sets = {ps.get('id'): ps for ps in panel.get('point_sets') or []}
    for be in panel.get('bar_ends') or []:
        where = f'panel {pid} bar ends {be.get("id")}'
        miss = _missing(be, REQUIRED_BARS)
        if miss:
            ck.add('DG-1', name, where, False, f'missing {miss}')
            continue
        ck.add('DG-1', name, where + ' of a stored set', be['of_set'] in sets)
        n_pts = len((sets.get(be['of_set']) or {}).get('points') or [])
        bad = [e.get('point') for e in be['ends']
               if not (isinstance(e.get('point'), int) and not isinstance(e.get('point'), bool)
                       and 0 <= e['point'] < n_pts)]
        ck.add('DG-1', name, where + ' one end per hint, each of a stored point',
               len(be['ends']) == len(be['hints']) and not bad,
               f'{len(be["ends"])} ends, {len(be["hints"])} hints, {n_pts} points, '
               f'points outside the set {bad}')
        for e in be['ends']:
            _check_value(ck, name, f'{where} {e.get("point")} {e.get("end")}', panel, e)
        _check_uncertainty(ck, name, where, panel, be['reading'])


def check_document(ck, path: Path, rerender: dict | None) -> dict | None:
    name = path.name
    try:
        doc = _load_yaml(path)
    except UsageError as exc:
        ck.add('DG-1', name, 'load', False, exc)
        return None
    miss = _missing(doc, REQUIRED_TOP)
    if miss:
        ck.add('DG-1', name, 'top-level fields', False, f'missing {miss}')
        return None
    ck.add('DG-1', name, 'format', doc['format'] == SCHEMA, doc['format'])
    ck.add('DG-1', name, 'file name and id', path.stem == doc['id'] and doc['id'] in FIGURE_IDS)
    ck.add('DG-1', name, 'kind', doc['kind'] == 'figure')
    ck.add('DG-1', name, 'no msrnoise value seen', doc['msrnoise_values_seen'] is False)
    src = doc['source']
    miss = _missing(src, REQUIRED_SOURCE)
    if miss or src['id'] not in SOURCES:
        ck.add('DG-1', name, 'source', False, f'missing {miss}' if miss else src['id'])
        return None
    pin = SOURCES[src['id']]
    ck.add('DG-3', name, 'source sha256 pinned',
           src['sha256'] == pin['sha256'] and src['file'] == pin['file'])
    ck.add('DG-1', name, 'source id matches file id', doc['id'].startswith(src['id'].lower()))
    ck.add('DG-1', name, 'source url pinned', src['url'] == pin['url'], src['url'])
    panels = doc['panels'] if isinstance(doc['panels'], list) else []
    fig = doc['figure']
    miss = _missing(fig, REQUIRED_FIGURE)
    ck.add('DG-1', name, 'figure fields', not miss, f'missing {miss}' if miss else '')
    if not miss:
        ok = isinstance(fig['wording'], list) and len(fig['wording']) >= 1 and all(
            isinstance(w, dict) and w.get('quote') and w.get('locator') for w in fig['wording'])
        ck.add('DG-1', name, 'figure wording with locators', ok)
        ppages = {p['pdf_page'] for p in panels if isinstance(p, dict) and 'pdf_page' in p}
        ck.add('DG-1', name, 'figure page among the panel pages and rendered',
               fig['pdf_page'] in ppages and fig['pdf_page'] in RENDER_PAGES[src['id']],
               f'figure {fig["pdf_page"]!r}, panels {sorted(ppages)}')
        ck.add('DG-1', name, 'figure printed page from the pin offset',
               isinstance(fig['pdf_page'], int)
               and fig['printed_page'] == fig['pdf_page'] + pin['printed_page_offset'],
               f'printed {fig["printed_page"]!r}, pdf {fig["pdf_page"]!r}, offset '
               f'{pin["printed_page_offset"]}')
    ident = doc['identity']
    ck.add('DG-1', name, 'identity (power and basis)', isinstance(ident, dict)
           and 'power_MW' in ident and bool(ident.get('basis')))
    rnd = doc['render']
    miss = _missing(rnd, REQUIRED_RENDER)
    if miss:
        ck.add('DG-1', name, 'render', False, f'missing {miss}')
        return None
    ck.add('DG-1', name, 'render dpi and tool', rnd['dpi'] == DPI and rnd['tool'] == 'pdftoppm')
    for page in rnd['pages']:
        where = f'render page {page.get("pdf_page")}'
        miss = _missing(page, REQUIRED_PAGE)
        if miss:
            ck.add('DG-1', name, where, False, f'missing {miss}')
            continue
        ok = (page['png'] == png_name(src['id'], page['pdf_page'])
              and page['printed_page'] == page['pdf_page'] + pin['printed_page_offset']
              and page['command'] == render_command(page['pdf_page'])
              and page['pdf_page'] in RENDER_PAGES[src['id']])
        ck.add('DG-1', name, where + ' fields', ok)
        if rerender is not None:
            got = rerender.get((src['id'], page['pdf_page']))
            if got is None:
                ck.add('DG-3', name, where + ' re-render', False, 'page not re-rendered')
            else:
                ok = (got['png_sha256'] == page['png_sha256']
                      and list(got['png_size']) == list(page['png_size']))
                ck.add('DG-3', name, where + ' PNG sha256 and size', ok,
                       '' if ok else f'{got["png_sha256"]} {got["png_size"]}')
            ck.add('DG-3', name, where + ' poppler version',
                   rerender['_version'] == rnd['poppler_version'],
                   f'{rerender["_version"]} vs {rnd["poppler_version"]}')
    floors = doc['uncertainty_rule'].get('floors') or {}
    ck.add('DG-1', name, 'uncertainty floors',
           floors == dict(log_frequency_decade=LOG_FLOOR_FREQUENCY,
                          log_other_decade=LOG_FLOOR_OTHER,
                          linear_share_of_labeled_span=LINEAR_FLOOR_SHARE))
    pages = {p['pdf_page'] for p in rnd['pages']}
    for panel in panels:
        _check_panel(ck, name, panel, pages)
    ck.add('DG-1', name, 'at least one panel with data',
           any(isinstance(p, dict) and any(p.get(k) for k in ('curves', 'point_sets', 'histograms'))
               for p in panels), f'{len(panels)} panels')
    return doc


def _printed_tables(printed_path: Path) -> dict:
    """{(scheme, frequency string): printed |G| string} from the RA transcription."""
    cfg = _load_yaml(printed_path)
    if cfg.get('format') != 'msrnoise-msre-void-printed/1':
        raise UsageError(f'{_scrub(printed_path)}: not the RA transcription')
    out = {}
    for scheme, tid in FIG11_TABLES.items():
        for row in cfg['tables'][tid]['rows']:
            out[(scheme, row[0])] = row[1]
    item = next(i for i in cfg['items'] if i['id'] == FIG11_ANALOG_ITEM)
    out[('analog', '0.025')] = item['value'][0]
    return out


def check_dg4(ck, doc: dict, printed_path: Path) -> dict:
    """[2318] Fig. 11 value points against the printed |G| (card G, DG-4)."""
    name = f'{doc["id"]}.yaml'
    table = _printed_tables(printed_path)
    panel = doc['panels'][0]
    out = dict(points=[], unmatched_table_values=[], far_unflagged=0)
    seen = set()
    box = panel_box(panel)
    cal = panel['calibration']
    y_lo = P5B.apply_map(cal['map']['y'], box[0], box[3])
    y_hi = P5B.apply_map(cal['map']['y'], box[0], box[1])
    x_hi = P5B.apply_map(cal['map']['x'], box[2], box[3])
    for ps in panel['point_sets']:
        u_y = ps['reading']['uncertainty']['y']
        for p in ps['points']:
            role = p.get('role', ps.get('role'))
            scheme = p.get('scheme', ps.get('scheme'))
            f = p.get('frequency_cps')
            if scheme is None or f is None or role is None:
                ck.add('DG-1', name, f'set {ps["id"]} point {p["index"]} assignment', False,
                       'scheme, frequency_cps and role are required on Fig. 11')
                continue
            key = (scheme, f)
            t = table.get(key)
            rec = dict(set=ps['id'], index=p['index'], scheme=scheme, frequency_cps=f,
                       role=role, y_value=p['y_value'], ambiguous=p['ambiguous'],
                       reason=p.get('reason'), table=t, u_y=u_y)
            if p.get('exclude_from_refits'):
                rec['exclude_from_refits'] = p['exclude_from_refits']
            if t is None:
                rec['word'] = 'no table value'
                ok = p['ambiguous']
            else:
                dist = abs(p['y'] - math.log10(float(t)))
                rec['distance_decades'] = dist
                rec['distance_u'] = dist / u_y
                within = dist <= 2.0 * u_y
                rec['word'] = 'within 2u' if within else ('flagged' if p['ambiguous'] else 'far')
                ok = within or p['ambiguous']
                if role == 'value':
                    seen.add(key)
            if not ok:
                out['far_unflagged'] += 1
            ck.add('DG-4', name, f'set {ps["id"]} point {p["index"]} ({scheme}, {f} cps)', ok,
                   rec['word'])
            out['points'].append(rec)
    for (scheme, f), t in sorted(table.items()):
        if (scheme, f) in seen:
            continue
        inside = (float(f) <= x_hi) and (y_lo <= math.log10(float(t)) <= y_hi)
        if inside:
            out['unmatched_table_values'].append(dict(scheme=scheme, frequency_cps=f, table=t))
    return out


def cmd_check(files, sources_dir, printed, output_dir) -> int:
    paths = [Path(f) for f in files]
    for p in paths:
        if not p.is_file():
            raise UsageError(f'not a file: {_scrub(p)}')
    printed_path = Path(printed)
    if not printed_path.is_absolute() and not printed_path.exists():
        printed_path = _REPO / printed_path
    if not printed_path.is_file():
        raise UsageError(f'RA transcription not found: {_scrub(printed_path)}')
    out = _fresh_dir(output_dir)
    ck = _Checker()
    rerender = None
    if sources_dir is not None:
        pdfs = {}
        for key, meta in SOURCES.items():
            pdf = Path(sources_dir) / meta['file']
            ok = pdf.is_file() and sha256_file(pdf) == meta['sha256']
            ck.add('DG-3', meta['file'], 'PDF sha256', ok)
            if ok:
                pdfs[key] = pdf
        version = _poppler_version()
        rdir = out / 'render'
        rdir.mkdir()
        rerender = {'_version': version}
        for key, pdf in pdfs.items():
            for page in RENDER_PAGES[key]:
                png = rdir / png_name(key, page)
                _render_page(pdf, page, png)
                rerender[(key, page)] = dict(png_sha256=sha256_file(png),
                                             png_size=P5B._png_size(png))
    dg4 = None
    for p in paths:
        doc = check_document(ck, p, rerender)
        if doc is not None and doc['id'] == 'tm2318_fig11':
            dg4 = check_dg4(ck, doc, printed_path)
    names = {p.stem for p in paths}
    ck.add('DG-1', '-', 'figure set (card G, OQ-C7)', names == set(FIGURE_IDS),
           f'missing {sorted(set(FIGURE_IDS) - names)}, extra {sorted(names - set(FIGURE_IDS))}')
    failures = [i for i in ck.items if not i['ok']]
    by = {}
    for i in ck.items:
        b = by.setdefault(i['criterion'], dict(passed=0, failed=0))
        b['passed' if i['ok'] else 'failed'] += 1
    record = dict(schema=CHECK_SCHEMA, task=TASK, created=_now(), environment=_environment(),
                  script_sha256=sha256_file(Path(__file__)), p5b_sha256=sha256_file(_P5B_PATH),
                  printed=dict(path=_scrub(printed_path), sha256=sha256_file(printed_path)),
                  files={p.name: sha256_file(p) for p in paths},
                  sources_dir_given=sources_dir is not None, dg3_judged=sources_dir is not None,
                  counts=by, dg4=dg4, failures=failures, items=ck.items,
                  exit_code=1 if failures else 0)
    _write_json(record, out / 'check.json')
    for crit in sorted(by):
        print(f'{crit}: {by[crit]["passed"]} passed, {by[crit]["failed"]} failed', flush=True)
    if sources_dir is None:
        print('DG-3: re-render not judged (no --sources-dir); only the pinned source sha256 '
              'fields were compared', flush=True)
    if dg4 is not None:
        print(f'DG-4: {len(dg4["points"])} Fig. 11 points, far and unflagged '
              f'{dg4["far_unflagged"]}, table values without a value point '
              f'{len(dg4["unmatched_table_values"])}', flush=True)
    for f in failures[:20]:
        print(f'FAIL {f["criterion"]} {f["file"]} {f["item"]}: {f["detail"]}', flush=True)
    _write_manifest(out, 'check', list(paths) + [printed_path], record['exit_code'])
    return record['exit_code']


# ===========================================================================
# main
# ===========================================================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_void_digitize.py',
        description='Digitize the MSRE void-fraction report figures (TASK-20261025-07 RB). '
                    'Exit 0 done, 1 a check item fails or the survey finds an unexplained '
                    'mark (record written), 2 invalid input or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('render', help='verify both PDFs and render the seven pages')
    r.add_argument('--sources-dir', required=True, help='directory holding both PDFs')
    r.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    c = sub.add_parser('calibrate', help='locate labeled gridlines or ticks; fit the maps')
    c.add_argument('specs', nargs='+', help='spec YAML files')
    c.add_argument('--render-dir', required=True, help='a render output directory')
    c.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    d = sub.add_parser('read', help='read nodes, symbols, histogram bins and bar ends')
    d.add_argument('files', nargs='+', help='calibrated YAML files')
    d.add_argument('--render-dir', required=True, help='a render output directory')
    d.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    v = sub.add_parser('survey', help='search the symbol panels for marks not stored')
    v.add_argument('files', nargs='+', help='read YAML files')
    v.add_argument('--render-dir', required=True, help='a render output directory')
    v.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    k = sub.add_parser('check', help='judge DG-1, DG-2, DG-3 and DG-4')
    k.add_argument('files', nargs='+', help='digitized YAML files (all seven)')
    k.add_argument('--sources-dir', default=None, help='directory holding both PDFs (DG-3)')
    k.add_argument('--printed', default=PRINTED_DEFAULT,
                   help=f'the RA transcription for DG-4 (default {PRINTED_DEFAULT})')
    k.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    args = parser.parse_args(argv)
    try:
        if args.command == 'render':
            return cmd_render(args.sources_dir, args.output_dir)
        if args.command == 'calibrate':
            return cmd_calibrate(args.specs, args.render_dir, args.output_dir)
        if args.command == 'read':
            return cmd_read(args.files, args.render_dir, args.output_dir)
        if args.command == 'survey':
            return cmd_survey(args.files, args.render_dir, args.output_dir)
        return cmd_check(args.files, args.sources_dir, args.printed, args.output_dir)
    except (UsageError, P5B.UsageError) as exc:
        print(f'error: {_scrub(exc)}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
