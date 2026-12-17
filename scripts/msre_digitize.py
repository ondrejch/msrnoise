"""Digitize the published MSRE frequency-response figures and tables
(TASK-20261027-03 P5b; data only, no MSRE model run).

Subcommands (each writes into a fresh ``--output-dir`` under ``00runs/``,
append-only; exit 0 done, 1 a ``check`` item fails or ``survey`` finds an
unexplained mark, with the record written,
2 invalid input or any other error):

``render [--set p5b|p6a]``
    Verify the source PDFs of the set against their pinned sha256 and render
    the pages read with ``pdftoppm -r 300 -png`` (one PNG per page);
    ``manifest.json`` records the poppler version, every PDF and PNG sha256
    and every PNG size.  ``p5b`` (default): the three figure sources E1-E3.
    ``p6a`` (TASK-20261027-03 P6a): the plant sources E1, ORNL-TM-1070,
    ORNL-TM-2571 and ORNL-TM-1647, the pages behind
    ``configs/feedback/msre_plant.yaml``; its manifest adds ``task`` P6a and
    ``source_set``.
``calibrate SPEC...``
    Per panel, locate the labeled major gridlines as the centers of their
    dark-pixel profiles near every intersection and fit one affine map
    ``(px, py) -> (axis x, axis y)`` by least squares (axis units: log10 of
    the value on a log axis, degrees on the phase axis).  A panel whose RMS
    residual exceeds 0.05 decade (log) or 5 deg (phase) is unusable: the
    command writes the record and exits 2 (stop for the owner).
``read CALIBRATED...``
    Theory curves at the fixed nodes {1, 1.5, 2, 3, 5, 7} x 10^k as the
    center of the curve's dark run in the node's pixel column, the explicit
    extremum reads, and measured symbols (centers by template match), every
    value with its pixel coordinates and its reading uncertainty
    ``u = max(floor, 2 r_cal + w/2)`` per axis.  Extremum reads (step 3):
    every local maximum and minimum of the curve's extremum trace (running
    median of the run centers over +-ceil(2 w) columns, merged runs left
    out; w the curve's line width in pixels) whose ``scipy.signal.find_peaks``
    prominence is at least 3 w pixels, plus the R2 and R3 window reads.  A
    local extremum of lower prominence is not recorded; each curve stores its
    floor as ``extremum_prominence_floor`` (px, and y axis units).  An
    extremum whose plateau has a gap of more than ``bridge_max_px`` columns
    in the extremum trace inside it or beside it is ambiguous (the extremum
    may lie in the gap), as are those near another curve or on a merged run.
``survey READ...``
    Completeness of step 4 ("every plotted symbol"), judged on the read
    YAMLs: three searches over each measured panel's whole box (legend boxes
    and printed labels excluded through the panel's ``survey.exclude_px``,
    each with its reason) look for plotted marks that no stored point
    explains: (a) local maxima of every legend template's correlation on the
    read's symbol image (score >= 0.30 and at least half the template's dark
    pixels dark); (b) dark components of at least 20 px, at least half a
    symbol wide and tall, left after erasing every stored symbol's footprint
    and every straight run longer than two symbol diameters; (c) enclosed
    white regions of an open symbol's interior size (0.3 to 3 times it) in
    the cleaned mask.  A candidate within half a diameter of a stored point
    is that point; one within a diameter of a ``survey.not_symbols`` entry
    [px, py, reason] is a recorded non-symbol; anything else is unexplained.
    ``survey.json`` lists every candidate; exit 0 when none is unexplained,
    1 otherwise.  The template typing it records is informational: one
    size of filled and open circles and triangles is not reliably told
    apart by correlation alone.  As ``read``, it refuses (exit 2) a render
    directory without a manifest or whose record differs from a figure's
    ``render`` block, and ``survey.json`` gives each surveyed page's PNG
    sha256 (``files.<yaml>.pages``).
``check YAML...``
    DG-1 (fields of procedure steps 1-8, schema), DG-2 (every stored value
    recomputed from its pixels and the stored map within 1e-12 axis units,
    every uncertainty from the rule) and DG-3 (the PDF sha256, and the PNG
    sha256 and size of a fresh re-render) for the committed files under
    ``configs/feedback/msre_digitized/``.

Pillow reads the PNGs; no other image library is used.  The digitizer reads
no msrnoise MSRE value (none exists before P5c).
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import yaml

SCHEMA = 'msrnoise-msre-digitized/1'
RENDER_SCHEMA = 'msrnoise-msre-digitize-render/1'
CHECK_SCHEMA = 'msrnoise-msre-digitize-check/1'
TASK = 'TASK-20261027-03 P5b'

_REPO = Path(__file__).resolve().parents[1]
RUNS_DIRNAME = '00runs'

ARCHIVE = 'https://media.githubusercontent.com/media/openmsr/msr-archive/master/docs/'
SOURCES = {
    'E1': dict(
        file='NAT_MSREdynamicsAnalysis.pdf',
        sha256='9fddba9dd713481bcd1541b1d2410ea86e7c1570a6acec90b9155bf302d7a471',
        url=ARCHIVE + 'NAT_MSREdynamicsAnalysis.pdf',
        citation=('T. W. Kerlin, S. J. Ball, R. C. Steffy, "Theoretical Dynamics Analysis of '
                  'the Molten-Salt Reactor Experiment", Nucl. Technol. 10 (1971) 118-132'),
        printed_page_offset=117),
    'E2': dict(
        file='NAT_MSREdynamicsTesting.pdf',
        sha256='bce9fb798f4283f7239685a0d49529e9f8e7c8f0a23e331cd54a31c9ad75fff2',
        url=ARCHIVE + 'NAT_MSREdynamicsTesting.pdf',
        citation=('T. W. Kerlin, S. J. Ball, R. C. Steffy, M. R. Buckner, "Experiences with '
                  'Dynamic Testing Methods at the Molten-Salt Reactor Experiment", Nucl. '
                  'Technol. 10 (1971) 103-117'),
        printed_page_offset=102),
    'E3': dict(
        file='ORNL-TM-2823.pdf',
        sha256='058b16ababca2b1773be851ac00e7b291e1e3df354f4c0430d04dbdea48f392a',
        url=ARCHIVE + 'ORNL-TM-2823.pdf',
        citation='R. C. Steffy, "Frequency-Response Testing of the MSRE", ORNL-TM-2823 (1970)',
        printed_page_offset=-11),
    # TASK-20261027-03 P6a: the plant (heat exchanger, radiator, secondary
    # loop, piping) parameters of configs/feedback/msre_plant.yaml.  The
    # offsets hold for the arabic-numbered body pages.
    'TM1070': dict(
        file='ORNL-TM-1070.pdf',
        sha256='b3a291e35036edb65afb117ba5bbc07378764a1da353ba61030f01bf620f3cc5',
        url=ARCHIVE + 'ORNL-TM-1070.pdf',
        citation=('S. J. Ball, T. W. Kerlin, "Stability Analysis of the Molten-Salt Reactor '
                  'Experiment", ORNL-TM-1070, Oak Ridge National Laboratory (December 1965)'),
        printed_page_offset=-6),
    'TM2571': dict(
        file='ORNL-TM-2571.pdf',
        sha256='abf9e1f6460b5068f5276be273b188bd3cec4d9a07217c5dba2e81f9c8127d87',
        url=ARCHIVE + 'ORNL-TM-2571.pdf',
        citation=('R. C. Steffy, Jr., P. J. Wood, "Theoretical Dynamic Analysis of the MSRE '
                  'with 233U Fuel", ORNL-TM-2571, Oak Ridge National Laboratory (July 1969)'),
        printed_page_offset=-4),
    'TM1647': dict(
        file='ORNL-TM-1647.pdf',
        sha256='c86a0fc07584bc8c1aae203489c04299e4ed5e2b48ff2feabc8ed27a9198fa36',
        url=ARCHIVE + 'ORNL-TM-1647.pdf',
        citation=('T. W. Kerlin, S. J. Ball, "Experimental Dynamic Analysis of the Molten-Salt '
                  'Reactor Experiment", ORNL-TM-1647, Oak Ridge National Laboratory '
                  '(October 1966)'),
        printed_page_offset=-4),
}
# PDF pages (1-based) rendered for this phase: figures, tables, and the text
# pages whose wording fixes fuel, power and normalization.  The P6a plant
# sources list the pages that carry a transcribed value or the rule that
# converts it (render --set p6a).
RENDER_PAGES = {
    'E1': (2, 5, 9, 11),
    'E2': (7, 8, 11, 12),
    'E3': (49, 50, 51, 52, 53, 105, 108, 109, 110, 112, 113, 125, 126),
    'TM1070': (15, 23, 47, 64, 66, 75, 76),
    'TM2571': (8, 9),
    'TM1647': (7,),
}
# Source sets of ``render --set`` (and the set ``check`` judges, always
# 'p5b'): the P5b figure sources, and the P6a plant sources with E1's plant
# pages (Fig. 4 and Eqs. (9)-(15), Eqs. (16)-(17) and Table I, Fig. 6).
FIGURE_SOURCES = ('E1', 'E2', 'E3')
PLANT_SOURCES = ('E1', 'TM1070', 'TM2571', 'TM1647')
PLANT_E1_PAGES = (4, 5, 6)
SOURCE_SETS = ('p5b', 'p6a')


def render_pages(source_set: str) -> dict:
    """{source id: PDF pages} that ``render --set`` verifies and renders."""
    if source_set == 'p5b':
        return {k: RENDER_PAGES[k] for k in FIGURE_SOURCES}
    if source_set == 'p6a':
        return {k: (PLANT_E1_PAGES if k == 'E1' else RENDER_PAGES[k]) for k in PLANT_SOURCES}
    raise UsageError(f'unknown source set {source_set!r} (one of {", ".join(SOURCE_SETS)})')
DPI = 300

# Reading uncertainty (card OQ-32): u = max(floor, 2 r_cal + w/2) per axis.
FLOORS = {'omega': 0.01, 'gain': 0.015, 'phase': 2.0, 'period': 0.015, 'power': 0.01}
QUANTITIES = {
    'omega': ('rad/s', 'log10'),
    'gain': ('1', 'log10'),
    'phase': ('deg', 'linear'),
    'period': ('min', 'log10'),
    'power': ('MW', 'log10'),
}
UNUSABLE_RMS = {'log10': 0.05, 'linear': 5.0}
NODE_MANTISSAS = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
RECOMPUTE_TOL = 1e-12

# Digitizer settings (fixed before any panel was read; PROGRESS.md).
DIGITIZER = dict(
    dark_threshold=128,          # gray < threshold is dark (0 black, 255 white)
    grid_band_offset_px=10,      # profile rows/columns start this far from the crossing line
    grid_band_length_px=40,      # and run this far
    grid_window_px=8,            # search half-window around a gridline hint
    line_strip_px=80,            # strip size for gridline detection (cleaning)
    line_fraction=0.6,           # dark fraction of a strip that makes a gridline
    line_max_thickness_px=6,     # thicker bands are not gridlines
    line_strip_share=0.6,        # a gridline is found in at least this share of strips
    trace_window_px=20,          # half-window around the hint path for a curve run
    bridge_max_px=15,            # longer gaps in a trace make a node ambiguous
    horizontal_run_cap_px=60,    # cap of the horizontal run in the line-width estimate
    ambiguous_widths=3.0,        # step 5: two curves within three line widths
    merged_run_factor=1.5,       # run longer than factor x expected + 2 px: merged
    extremum_prominence_widths=3.0,
    extremum_median_widths=2.0,  # running-median half width of the extremum trace
    dip_prominence_widths=0.5,   # R3 dip: local minimum of at least this prominence
    symbol_min_score=0.5,        # template correlation below this: unresolved symbol
    symbol_search_px=4,          # template center searched within +-4 px of the hint
)
EXTREMUM_WINDOWS = {             # card R2, R3 windows (rad/s)
    'peak': (1e-3, 0.15),
    'dip': (0.15, 0.40),
    'side_left_lo': 0.08,
    'side_right_hi': 0.6,
}


class UsageError(Exception):
    pass


# ===========================================================================
# helpers
# ===========================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _under_runs(path: Path) -> Path:
    """A path inside a ``00runs/`` directory: the tree's own, or one that
    holds the tree (a worktree under the main checkout's ``00runs/tmp/``)."""
    got = Path(path).resolve()
    roots = [(_REPO/RUNS_DIRNAME).resolve()]
    roots += [p for p in _REPO.resolve().parents if p.name == RUNS_DIRNAME]
    for root in roots:
        try:
            rel = got.relative_to(root)
        except ValueError:
            continue
        if rel.parts:
            return got
    raise UsageError('output directory must be under 00runs/')


def _fresh_dir(path) -> Path:
    out = _under_runs(Path(path))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise UsageError(f'output directory exists and is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    return out


def _poppler_version() -> str:
    exe = shutil.which('pdftoppm')
    if exe is None:
        raise UsageError('pdftoppm (poppler-utils) is not on PATH')
    proc = subprocess.run([exe, '-v'], capture_output=True, text=True, check=False)
    text = (proc.stderr or '') + (proc.stdout or '')
    m = re.search(r'pdftoppm version\s+(\S+)', text)
    if not m:
        raise UsageError(f'cannot read the pdftoppm version: {text.strip()!r}')
    return m.group(1)


def png_name(source: str, pdf_page: int) -> str:
    return f'{source.lower()}_p{pdf_page:03d}.png'


def _render_page(pdf: Path, pdf_page: int, out_png: Path) -> None:
    stem = out_png.with_suffix('')
    cmd = ['pdftoppm', '-r', str(DPI), '-png', '-f', str(pdf_page), '-l', str(pdf_page),
           '-singlefile', str(pdf), str(stem)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_png.is_file():
        raise UsageError(f'pdftoppm failed on {pdf.name} page {pdf_page}: {proc.stderr.strip()}')


def render_command(pdf_page: int) -> str:
    return f'pdftoppm -r {DPI} -png -f {pdf_page} -l {pdf_page} -singlefile'


def _png_size(path: Path) -> list:
    from PIL import Image
    with Image.open(path) as im:
        return [int(im.size[0]), int(im.size[1])]


def load_gray(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('L'), dtype=np.uint8)


def _dump_yaml(data, path: Path) -> None:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100,
                          default_flow_style=None)
    path.write_text(text, encoding='utf-8')


def _load_yaml(path: Path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as exc:
        raise UsageError(f'cannot read {path}: {exc}') from None
    if not isinstance(data, dict):
        raise UsageError(f'{path}: not a mapping')
    return data


def _write_json(data, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + '\n', encoding='utf-8')


def _environment() -> dict:
    try:
        import PIL
        pillow = PIL.__version__
    except ImportError:          # check without --sources-dir needs no Pillow
        pillow = 'absent'
    return dict(python=platform.python_version(), numpy=np.__version__, pillow=pillow,
                pyyaml=yaml.__version__)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')


# ===========================================================================
# render
# ===========================================================================

def _find_sources(sources_dir: Path, keys=FIGURE_SOURCES) -> dict:
    found = {}
    for key in keys:
        meta = SOURCES[key]
        pdf = Path(sources_dir)/meta['file']
        if not pdf.is_file():
            raise UsageError(f'source {key} missing: {pdf}')
        got = sha256_file(pdf)
        if got != meta['sha256']:
            raise UsageError(f'source {key} sha256 mismatch: {got} != pinned {meta["sha256"]}')
        found[key] = pdf
    return found


def cmd_render(sources_dir, output_dir, source_set='p5b') -> int:
    wanted = render_pages(source_set)
    pdfs = _find_sources(Path(sources_dir), tuple(wanted))
    version = _poppler_version()
    out = _fresh_dir(output_dir)
    pages = []
    for key, pdf in pdfs.items():
        for page in wanted[key]:
            png = out/png_name(key, page)
            _render_page(pdf, page, png)
            pages.append(dict(source=key, pdf_page=page,
                              printed_page=page + SOURCES[key]['printed_page_offset'],
                              png=png.name, png_sha256=sha256_file(png), png_size=_png_size(png),
                              command=render_command(page)))
    manifest = dict(schema=RENDER_SCHEMA, task=TASK, created=_now(), poppler_version=version,
                    dpi=DPI, sources={k: dict(file=SOURCES[k]['file'],
                                              sha256=SOURCES[k]['sha256'])
                                      for k in pdfs},
                    pages=pages)
    if source_set != 'p5b':      # the P5b manifest keeps its fields as recorded
        manifest.update(task='TASK-20261027-03 P6a', source_set=source_set)
    _write_json(manifest, out/'manifest.json')
    print(f'rendered {len(pages)} pages into {out}', flush=True)
    return 0


def _load_render(render_dir: Path) -> dict:
    man = Path(render_dir)/'manifest.json'
    if not man.is_file():
        raise UsageError(f'no render manifest: {man}')
    data = json.loads(man.read_text(encoding='utf-8'))
    if data.get('schema') != RENDER_SCHEMA:
        raise UsageError(f'{man}: not a render manifest')
    return data


def _render_record(render: dict, render_dir: Path, source: str, pdf_pages) -> dict:
    by_key = {(p['source'], p['pdf_page']): p for p in render['pages']}
    records = []
    for page in pdf_pages:
        rec = by_key.get((source, int(page)))
        if rec is None:
            raise UsageError(f'page {source} {page} not rendered')
        png = Path(render_dir)/rec['png']
        if sha256_file(png) != rec['png_sha256']:
            raise UsageError(f'{png}: sha256 differs from the render manifest')
        records.append(dict(pdf_page=rec['pdf_page'], printed_page=rec['printed_page'],
                            png=rec['png'], png_sha256=rec['png_sha256'],
                            png_size=list(rec['png_size']), command=rec['command']))
    return dict(tool='pdftoppm', poppler_version=render['poppler_version'], dpi=render['dpi'],
                pages=records)


# ===========================================================================
# affine map
# ===========================================================================

def axis_value(q: str, value: float) -> float:
    """Axis units: log10 on a log axis, the value itself on a linear axis."""
    scale = QUANTITIES[q][1]
    return math.log10(value) if scale == 'log10' else float(value)


def from_axis(q: str, a: float) -> float:
    scale = QUANTITIES[q][1]
    return 10.0**a if scale == 'log10' else float(a)


def apply_map(coef, px: float, py: float) -> float:
    c0, c1, c2 = (float(c) for c in coef)
    return c0 + c1*px + c2*py


def fit_map(points):
    """Least-squares affine maps for x and y; ``points`` rows (px, py, X, Y)."""
    arr = np.asarray(points, dtype=float)
    a = np.column_stack([np.ones(len(arr)), arr[:, 0], arr[:, 1]])
    cx = np.linalg.lstsq(a, arr[:, 2], rcond=None)[0]
    cy = np.linalg.lstsq(a, arr[:, 3], rcond=None)[0]
    rx = a @ cx - arr[:, 2]
    ry = a @ cy - arr[:, 3]
    return ([float(v) for v in cx], [float(v) for v in cy],
            dict(x=float(np.sqrt(np.mean(rx**2))), y=float(np.sqrt(np.mean(ry**2)))),
            dict(x=float(np.max(np.abs(rx))), y=float(np.max(np.abs(ry)))))


def pixel_for_x(coef_x, X: float, py: float) -> float:
    c0, c1, c2 = coef_x
    return (X - c0 - c2*py)/c1


def axis_scale(coef) -> float:
    """Axis units per pixel of distance (norm of the map's gradient)."""
    return math.hypot(float(coef[1]), float(coef[2]))


# ===========================================================================
# calibrate
# ===========================================================================

def _profile_center(profile: np.ndarray, offset: int, hint: float) -> float | None:
    """Darkness-weighted centroid of the contiguous peak nearest the hint."""
    if profile.size < 3:
        return None
    base = float(profile.min())
    top = float(profile.max())
    if top - base < 30.0:
        return None
    half = base + 0.5*(top - base)
    above = profile >= half
    idx = np.nonzero(above)[0]
    if idx.size == 0:
        return None
    # contiguous groups
    groups = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    hint_local = hint - offset
    best = min(groups, key=lambda g: abs(0.5*(g[0] + g[-1]) - hint_local))
    w = profile[best] - half
    w = np.where(w > 0, w, 0.0) + 1e-9
    return float(offset + np.sum(best*w)/np.sum(w))


def _locate_grid(gray: np.ndarray, gx: list, gy: list, hints=None):
    """Gridline centers near every intersection.

    gx: [(value, hint_px)], gy: [(value, hint_py)]; ``hints`` optionally
    maps (i, j) to a predicted intersection (px, py) that replaces the
    per-line hints (second pass).  Returns rows (i, j, px, py) or raises
    when a line is not found."""
    dark = 255.0 - gray.astype(float)
    off = DIGITIZER['grid_band_offset_px']
    length = DIGITIZER['grid_band_length_px']
    win = DIGITIZER['grid_window_px']
    rows = []
    missing = []
    for i, (_, hx0) in enumerate(gx):
        for j, (_, hy0) in enumerate(gy):
            hx, hy = (hx0, hy0) if hints is None else hints[(i, j)]
            if hints is None:
                ylo, yhi = min(h for _, h in gy) - 2, max(h for _, h in gy) + 2
                xlo, xhi = min(h for _, h in gx) - 2, max(h for _, h in gx) + 2
            else:
                ylo = min(hints[(i, jj)][1] for jj in range(len(gy))) - 2
                yhi = max(hints[(i, jj)][1] for jj in range(len(gy))) + 2
                xlo = min(hints[(ii, j)][0] for ii in range(len(gx))) - 2
                xhi = max(hints[(ii, j)][0] for ii in range(len(gx))) + 2
            # vertical line i: columns near hx, rows away from horizontal line j
            band = [r for r in list(range(int(hy) - off - length, int(hy) - off))
                    + list(range(int(hy) + off, int(hy) + off + length))
                    if ylo <= r <= yhi]
            c0 = int(round(hx)) - win
            prof = np.median(dark[band, c0:c0 + 2*win + 1], axis=0)
            px = _profile_center(prof, c0, hx)
            band = [c for c in list(range(int(hx) - off - length, int(hx) - off))
                    + list(range(int(hx) + off, int(hx) + off + length))
                    if xlo <= c <= xhi]
            r0 = int(round(hy)) - win
            prof = np.median(dark[r0:r0 + 2*win + 1, band], axis=1)
            py = _profile_center(prof, r0, hy)
            if px is None or py is None:
                missing.append((i, j))
                continue
            rows.append((i, j, px, py))
    return rows, missing


def inverse_map(coef_x, coef_y, X: float, Y: float):
    a = np.array([[coef_x[1], coef_x[2]], [coef_y[1], coef_y[2]]], dtype=float)
    b = np.array([X - coef_x[0], Y - coef_y[0]], dtype=float)
    px, py = np.linalg.solve(a, b)
    return float(px), float(py)


def calibrate_panel(gray: np.ndarray, panel: dict) -> dict:
    qx = panel['x']['quantity']
    qy = panel['y']['quantity']
    gx = [(float(v), float(h)) for v, h in panel['gridlines']['x']]
    gy = [(float(v), float(h)) for v, h in panel['gridlines']['y']]
    if len(gx) < 3 or len(gy) < 3:
        raise UsageError(f'panel {panel["id"]}: at least three gridlines per axis')
    rows, _ = _locate_grid(gray, gx, gy)
    if len(rows) < 9:
        raise UsageError(f'panel {panel["id"]}: fewer than 9 intersections found')
    # second pass: every local search centered on the first fit's prediction
    cx1, cy1, _, _ = fit_map([(px, py, axis_value(qx, gx[i][0]), axis_value(qy, gy[j][0]))
                              for i, j, px, py in rows])
    pred = {(i, j): inverse_map(cx1, cy1, axis_value(qx, gx[i][0]), axis_value(qy, gy[j][0]))
            for i in range(len(gx)) for j in range(len(gy))}
    rows, missing = _locate_grid(gray, gx, gy, hints=pred)
    for i in range(len(gx)):
        if not any(r[0] == i for r in rows):
            raise UsageError(f'panel {panel["id"]}: gridline x = {gx[i][0]} not found')
    for j in range(len(gy)):
        if not any(r[1] == j for r in rows):
            raise UsageError(f'panel {panel["id"]}: gridline y = {gy[j][0]} not found')
    points = []
    for i, j, px, py in rows:
        points.append(dict(x_value=gx[i][0], y_value=gy[j][0], px=px, py=py,
                           x=axis_value(qx, gx[i][0]), y=axis_value(qy, gy[j][0])))
    if len(points) < 9:
        raise UsageError(f'panel {panel["id"]}: fewer than 9 intersections')
    cx, cy, rms, mx = fit_map([(p['px'], p['py'], p['x'], p['y']) for p in points])
    for p in points:
        p['x_fit'] = apply_map(cx, p['px'], p['py'])
        p['y_fit'] = apply_map(cy, p['px'], p['py'])
    limit_x = UNUSABLE_RMS[QUANTITIES[qx][1]]
    limit_y = UNUSABLE_RMS[QUANTITIES[qy][1]]
    usable = bool(rms['x'] <= limit_x and rms['y'] <= limit_y)
    return dict(method='dark-pixel profile centers near each intersection, two passes (the '
                       'second centered on the first fit); least-squares affine map',
                points=points,
                not_located=[dict(x_value=gx[i][0], y_value=gy[j][0]) for i, j in missing],
                map=dict(x=cx, y=cy), residual_rms=rms, residual_max=mx,
                unusable_limit=dict(x=limit_x, y=limit_y), usable=usable,
                axis_units=dict(x=QUANTITIES[qx][1], y=QUANTITIES[qy][1]))


def _spec_source_pages(spec: dict) -> list:
    if spec.get('kind') == 'tables':
        return sorted({int(p) for p in spec['pages']})
    return sorted({int(p['pdf_page']) for p in spec['panels']})


def cmd_calibrate(specs, render_dir, output_dir) -> int:
    render = _load_render(Path(render_dir))
    loaded = [(Path(s), _load_yaml(Path(s))) for s in specs]
    out = _fresh_dir(output_dir)
    unusable = []
    for path, spec in loaded:
        if spec.get('format') != SCHEMA:
            raise UsageError(f'{path}: format must be {SCHEMA}')
        src = spec['source']['id']
        spec['render'] = _render_record(render, Path(render_dir), src, _spec_source_pages(spec))
        if spec.get('kind') != 'tables':
            for panel in spec['panels']:
                png = Path(render_dir)/png_name(src, int(panel['pdf_page']))
                cal = calibrate_panel(load_gray(png), panel)
                panel['calibration'] = cal
                if not cal['usable']:
                    unusable.append(f'{spec["id"]}:{panel["id"]}')
                print(f'{spec["id"]}:{panel["id"]} rms x {cal["residual_rms"]["x"]:.4g} '
                      f'y {cal["residual_rms"]["y"]:.4g} max x {cal["residual_max"]["x"]:.4g} '
                      f'y {cal["residual_max"]["y"]:.4g} usable {cal["usable"]}', flush=True)
        _dump_yaml(spec, out/path.name)
        if spec.get('kind') != 'tables':
            _overlay_calibration(spec, Path(render_dir), out)
    if unusable:
        print('UNUSABLE panels (stop for the owner): ' + ', '.join(unusable), file=sys.stderr)
        return 2
    return 0


# ===========================================================================
# cleaning (gridline removal) and curve tracing
# ===========================================================================

def _bands(flags: np.ndarray):
    idx = np.nonzero(flags)[0]
    if idx.size == 0:
        return []
    groups = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    return [(int(g[0]), int(g[-1])) for g in groups]


def _detect_lines(dark: np.ndarray, axis: int):
    """Gridline bands per strip.  axis=0: horizontal lines (rows) found in
    column strips; axis=1: vertical lines (columns) found in row strips.
    Returns {strip index: [(lo, hi)]} for lines present in enough strips,
    plus the strip edges."""
    n_along = dark.shape[1] if axis == 0 else dark.shape[0]
    size = DIGITIZER['line_strip_px']
    edges = list(range(0, n_along, size))
    if len(edges) > 1 and n_along - edges[-1] < size//2:
        edges.pop()
    edges = edges + [n_along]
    cand = []
    for s in range(len(edges) - 1):
        lo, hi = edges[s], edges[s + 1]
        sub = dark[:, lo:hi] if axis == 0 else dark[lo:hi, :]
        frac = sub.mean(axis=1) if axis == 0 else sub.mean(axis=0)
        bands = [b for b in _bands(frac >= DIGITIZER['line_fraction'])
                 if b[1] - b[0] + 1 <= DIGITIZER['line_max_thickness_px']]
        cand.append(bands)
    # cluster by center across strips
    clusters = []
    for s, bands in enumerate(cand):
        for b in bands:
            c = 0.5*(b[0] + b[1])
            for cl in clusters:
                if abs(cl['center'] - c) <= 4.0 and s not in cl['strips']:
                    cl['strips'][s] = b
                    cl['center'] = float(np.mean([0.5*(v[0] + v[1]) for v in cl['strips'].values()]))
                    break
            else:
                clusters.append(dict(center=c, strips={s: b}))
    nstrip = len(edges) - 1
    keep = [cl for cl in clusters if len(cl['strips']) >= DIGITIZER['line_strip_share']*nstrip]
    per_strip = {s: [] for s in range(nstrip)}
    for cl in keep:
        thick = int(round(np.median([v[1] - v[0] for v in cl['strips'].values()])))
        for s in range(nstrip):
            if s in cl['strips']:
                per_strip[s].append(cl['strips'][s])
            else:
                known = sorted(cl['strips'])
                near = min(known, key=lambda k: abs(k - s))
                c = 0.5*sum(cl['strips'][near])
                per_strip[s].append((int(round(c - thick/2)), int(round(c - thick/2)) + thick))
    return per_strip, edges


def clean_mask(gray: np.ndarray, box) -> tuple:
    """Dark mask of the panel box with gridlines removed.  A band pixel stays
    dark only where both flanks of the band are dark (a curve crossing).
    Returns (mask, vertical-line column flags per row strip, edges)."""
    x0, y0, x1, y1 = box
    dark = gray[y0:y1 + 1, x0:x1 + 1] < DIGITIZER['dark_threshold']
    clean = dark.copy()
    h, w = dark.shape
    hor, hedges = _detect_lines(dark, 0)
    for s, bands in hor.items():
        lo, hi = hedges[s], hedges[s + 1]
        for b0, b1 in bands:
            r0, r1 = max(b0 - 1, 0), min(b1 + 1, h - 1)
            up = dark[max(r0 - 2, 0):max(r0, 0), lo:hi].any(axis=0) if r0 >= 1 else np.zeros(hi - lo, bool)
            dn = dark[r1 + 1:min(r1 + 3, h), lo:hi].any(axis=0) if r1 + 1 < h else np.zeros(hi - lo, bool)
            fill = up & dn
            clean[r0:r1 + 1, lo:hi] = fill[None, :]
    ver, vedges = _detect_lines(dark, 1)
    for s, bands in ver.items():
        lo, hi = vedges[s], vedges[s + 1]
        for b0, b1 in bands:
            c0, c1 = max(b0 - 1, 0), min(b1 + 1, w - 1)
            le = clean[lo:hi, max(c0 - 2, 0):max(c0, 0)].any(axis=1) if c0 >= 1 else np.zeros(hi - lo, bool)
            ri = clean[lo:hi, c1 + 1:min(c1 + 3, w)].any(axis=1) if c1 + 1 < w else np.zeros(hi - lo, bool)
            fill = le & ri
            clean[lo:hi, c0:c1 + 1] = fill[:, None]
    return clean


def _runs_in_column(col: np.ndarray):
    return _bands(col)


def trace_curve(clean: np.ndarray, box, hints, window=None):
    """Center of the dark run nearest the hint path in every column of the
    hint span (image pixel coordinates).  Returns dict col -> (center, length)."""
    x0, y0, x1, y1 = box
    win = DIGITIZER['trace_window_px'] if window is None else int(window)
    hx = np.array([float(h[0]) for h in hints])
    hy = np.array([float(h[1]) for h in hints])
    order = np.argsort(hx)
    hx, hy = hx[order], hy[order]
    out = {}
    for c in range(int(math.ceil(hx[0])), int(math.floor(hx[-1])) + 1):
        if not (x0 <= c <= x1):
            continue
        ye = float(np.interp(c, hx, hy))
        lo = max(int(ye) - win, y0)
        hi = min(int(ye) + win, y1)
        col = clean[lo - y0:hi - y0 + 1, c - x0]
        runs = _runs_in_column(col)
        if not runs:
            continue
        best = min(runs, key=lambda r: abs(lo + 0.5*(r[0] + r[1]) - ye))
        # extend the run beyond the window so a merged run shows its length
        top, bot = lo + best[0], lo + best[1]
        while top - 1 >= y0 and clean[top - 1 - y0, c - x0]:
            top -= 1
        while bot + 1 <= y1 and clean[bot + 1 - y0, c - x0]:
            bot += 1
        out[c] = (0.5*(top + bot), bot - top + 1)
    return out


def _horizontal_run(clean, box, c, r):
    x0, y0, x1, y1 = box
    cap = DIGITIZER['horizontal_run_cap_px']
    if not (y0 <= r <= y1) or not clean[r - y0, c - x0]:
        return 1
    left = c
    while left - 1 >= x0 and clean[r - y0, left - 1 - x0] and c - left < cap:
        left -= 1
    right = c
    while right + 1 <= x1 and clean[r - y0, right + 1 - x0] and right - c < cap:
        right += 1
    n = right - left + 1
    return None if n >= cap else n


def line_width(clean, box, trace) -> float:
    widths = []
    for c, (center, lv) in trace.items():
        lh = _horizontal_run(clean, box, c, int(round(center)))
        if lh is None:
            widths.append(float(lv))
        else:
            widths.append(lv*lh/math.hypot(lv, lh))
    if not widths:
        raise UsageError('empty trace')
    return float(np.median(widths))


def _trace_at(trace, px: float):
    """Linear interpolation of the trace at a fractional column; returns
    (py, gap) with gap the bridged span in columns (0 when both neighbors
    are traced) or (None, None) outside the traced span."""
    cols = sorted(trace)
    if not cols or px < cols[0] or px > cols[-1]:
        return None, None
    lo = max(c for c in cols if c <= px)
    hi = min(c for c in cols if c >= px)
    if lo == hi:
        return trace[lo][0], 0
    t = (px - lo)/(hi - lo)
    gap = hi - lo - 1
    return (1 - t)*trace[lo][0] + t*trace[hi][0], gap


def _local_slope(trace, c: float, half: int) -> float:
    cols = [k for k in trace if abs(k - c) <= half]
    if len(cols) < 3:
        return 0.0
    xs = np.array(cols, float)
    ys = np.array([trace[k][0] for k in cols])
    return float(np.polyfit(xs, ys, 1)[0])


def node_values(lo_axis: float, hi_axis: float) -> list:
    """Fixed nodes {1, 1.5, 2, 3, 5, 7} x 10^k with log10 inside [lo, hi]."""
    nodes = []
    for k in range(int(math.floor(lo_axis)) - 1, int(math.ceil(hi_axis)) + 1):
        for m in NODE_MANTISSAS:
            v = float(f'{m}e{k:+d}')
            if lo_axis - 1e-12 <= math.log10(v) <= hi_axis + 1e-12:
                nodes.append(v)
    return sorted(nodes)


def is_node(v: float) -> bool:
    k = math.floor(math.log10(v) + 1e-12)
    return any(float(f'{m}e{k:+d}') == v for m in NODE_MANTISSAS)


def uncertainty(q: str, r_cal: float, w_axis: float) -> float:
    return max(FLOORS[q], 2.0*r_cal + 0.5*w_axis)


def _value_record(panel, px: float, py: float) -> dict:
    cal = panel['calibration']
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    X = apply_map(cal['map']['x'], px, py)
    Y = apply_map(cal['map']['y'], px, py)
    return {'px': float(px), 'py': float(py), 'x': X, 'y': Y,
            qx: from_axis(qx, X), qy: from_axis(qy, Y)}


def _plateau(cols, vals, i_ext, tol):
    """Contiguous columns around index i_ext whose value lies within tol of the extreme."""
    lo = i_ext
    while lo - 1 >= 0 and abs(vals[lo - 1] - vals[i_ext]) <= tol:
        lo -= 1
    hi = i_ext
    while hi + 1 < len(vals) and abs(vals[hi + 1] - vals[i_ext]) <= tol:
        hi += 1
    return lo, hi


def _extremum_entry(panel, kind, cols, pys, lo, hi, note=None):
    px = float(np.mean(cols[lo:hi + 1]))
    py = float(np.mean(pys[lo:hi + 1]))
    rec = dict(kind=kind)
    rec.update(_value_record(panel, px, py))
    rec['plateau_columns'] = [int(cols[lo]), int(cols[hi])]
    if note:
        rec['note'] = note
    return rec


def smoothed_trace(trace, w_px) -> dict:
    """Running median of the run centers over +-ceil(2 w) columns, merged
    runs left out; the extremum reads use it so a symbol or a label touching
    the line does not make an extremum."""
    k = int(math.ceil(DIGITIZER['extremum_median_widths']*w_px))
    good = {c: v[0] for c, v in trace.items() if _merged(trace, c, w_px) is None}
    cols = np.array(sorted(good), dtype=float)
    vals = np.array([good[int(c)] for c in cols])
    out = {}
    for i, c in enumerate(cols):
        lo = np.searchsorted(cols, c - k, side='left')
        hi = np.searchsorted(cols, c + k, side='right')
        out[int(c)] = float(np.median(vals[lo:hi]))
    return out


def extrema_reads(panel, trace, w_px) -> list:
    """Explicit extremum reads of one theory curve (procedure step 3)."""
    from scipy.signal import find_peaks
    cal = panel['calibration']
    sm = smoothed_trace(trace, w_px)
    cols = np.array(sorted(sm), dtype=float)
    if cols.size < 5:
        return []
    pys = np.array([sm[int(c)] for c in cols])
    Y = np.array([apply_map(cal['map']['y'], c, p) for c, p in zip(cols, pys)])
    X = np.array([apply_map(cal['map']['x'], c, p) for c, p in zip(cols, pys)])
    half_px_y = 0.5*axis_scale(cal['map']['y'])
    up = 1.0 if cal['map']['y'][2] < 0 else -1.0   # +1: y value grows upward
    out = []
    prom = DIGITIZER['extremum_prominence_widths']*w_px
    for kind, sig in (('local_max', -up), ('local_min', up)):
        # maxima of the y value are minima of py when the value grows upward
        idx, _ = find_peaks(sig*pys, prominence=prom)
        for i in idx:
            lo, hi = _plateau(cols, Y, int(i), half_px_y)
            out.append(_extremum_entry(panel, kind, cols, pys, lo, hi))
    if panel['y']['quantity'] != 'gain' or panel['x']['quantity'] != 'omega':
        return out
    lx = np.log10
    # R2 window peak
    a, b = lx(EXTREMUM_WINDOWS['peak'][0]), lx(EXTREMUM_WINDOWS['peak'][1])
    sel = np.nonzero((X >= a) & (X <= b))[0]
    if sel.size:
        i = int(sel[np.argmax(Y[sel])])
        lo, hi = _plateau(cols, Y, i, half_px_y)
        lo, hi = max(lo, int(sel[0])), min(hi, int(sel[-1]))
        edge = (i - int(sel[0]) < w_px) or (int(sel[-1]) - i < w_px)
        out.append(_extremum_entry(panel, 'peak_r2_window', cols, pys, lo, hi,
                                   note='maximum at a window end (no interior peak)' if edge else None))
    # R3 dip and the maxima beside it
    a, b = lx(EXTREMUM_WINDOWS['dip'][0]), lx(EXTREMUM_WINDOWS['dip'][1])
    sel = np.nonzero((X >= a) & (X <= b))[0]
    if sel.size:
        # R3: the local minimum in the window (the lowest interior one, of
        # prominence at least half a line width); none: no dip
        win_py = up*pys[sel]          # larger = lower y value
        idx, props = find_peaks(win_py, prominence=DIGITIZER['dip_prominence_widths']*w_px)
        interior = [int(sel[k]) for k in idx
                    if (int(sel[k]) - int(sel[0]) >= w_px) and (int(sel[-1]) - int(sel[k]) >= w_px)]
        if not interior:
            i = int(sel[np.argmin(Y[sel])])
            lo, hi = _plateau(cols, Y, i, half_px_y)
            lo, hi = max(lo, int(sel[0])), min(hi, int(sel[-1]))
            out.append(_extremum_entry(panel, 'dip_r3_window', cols, pys, lo, hi,
                                       note='no interior local minimum in the window (no dip); '
                                            'the window minimum is recorded'))
        else:
            i = min(interior, key=lambda k: Y[k])
            lo, hi = _plateau(cols, Y, i, half_px_y)
            lo, hi = max(lo, int(sel[0])), min(hi, int(sel[-1]))
            dip = _extremum_entry(panel, 'dip_r3_window', cols, pys, lo, hi)
            out.append(dip)
            xd = dip['x']
            for kind, lo_x, hi_x in (('dip_left_max', lx(EXTREMUM_WINDOWS['side_left_lo']), xd),
                                     ('dip_right_max', xd, lx(EXTREMUM_WINDOWS['side_right_hi']))):
                s2 = np.nonzero((X >= lo_x) & (X <= hi_x) & (np.abs(X - xd) > 1e-15))[0]
                if kind == 'dip_left_max':
                    s2 = s2[X[s2] < xd]
                else:
                    s2 = s2[X[s2] > xd]
                if not s2.size:
                    continue
                j = int(s2[np.argmax(Y[s2])])
                lo2, hi2 = _plateau(cols, Y, j, half_px_y)
                lo2, hi2 = max(lo2, int(s2[0])), min(hi2, int(s2[-1]))
                edge2 = (j - int(s2[0]) < w_px) or (int(s2[-1]) - j < w_px)
                note = None
                if edge2:
                    note = 'at the window or trace end'
                out.append(_extremum_entry(panel, kind, cols, pys, lo2, hi2, note=note))
    return out


EXTREMUM_RULE = (
    'local extrema: find_peaks on the extremum trace (running median of the run centers over '
    '+-ceil(extremum_median_widths w) columns, merged runs left out) with prominence >= '
    'extremum_prominence_widths w px (w the curve line width in px; stored per curve as '
    'extremum_prominence_floor in px and in y axis units); a local extremum of lower prominence '
    'is not recorded. Window reads peak_r2_window, dip_r3_window (prominence >= '
    'dip_prominence_widths w), dip_left_max, dip_right_max. Ambiguous: another curve within '
    'ambiguous_widths line widths; a merged run in a local extremum plateau; a gap of more than '
    'bridge_max_px columns in the extremum trace inside or beside the plateau.')


def _extremum_gap(sm_cols, plateau):
    """Largest gap (columns, with its span) of the extremum trace inside the
    plateau or between it and its neighbouring traced columns."""
    c_lo, c_hi = int(plateau[0]), int(plateau[1])
    cols = sorted(sm_cols)
    i0 = cols.index(c_lo)
    i1 = cols.index(c_hi)
    seg = cols[max(i0 - 1, 0):min(i1 + 1, len(cols) - 1) + 1]
    best = (0, None)
    for a, b in zip(seg[:-1], seg[1:]):
        if b - a - 1 > best[0]:
            best = (b - a - 1, (a + 1, b - 1))
    return best


def _merged(trace, c: int, w_px: float):
    """A dark run longer than expected for a line of width w at the local slope."""
    if c not in trace:
        return None
    slope = _local_slope(trace, c, int(math.ceil(2*w_px)))
    expect = w_px*math.sqrt(1.0 + slope*slope)
    got = trace[c][1]
    if got > DIGITIZER['merged_run_factor']*expect + 2.0:
        return f'dark run {got} px long, expected {expect:.1f} px (merged)'
    return None


def _near_curves(cid, w_px, others, px: float, py: float) -> list:
    """Step 5: another curve of the panel within three line widths (vertical
    pixel distance in the reading column)."""
    reasons = []
    for oid, other in others.items():
        if oid == cid:
            continue
        opy, _ = _trace_at(other['trace'], px)
        if opy is None:
            continue
        lim = DIGITIZER['ambiguous_widths']*max(w_px, other['w_px'])
        if abs(opy - py) < lim:
            reasons.append(f'curve {oid} within {abs(opy - py):.1f} px '
                           f'(< {DIGITIZER["ambiguous_widths"]:g} line widths, {lim:.1f} px)')
    return reasons


def read_curve(panel, curve, clean, box, others) -> dict:
    cal = panel['calibration']
    trace = others[curve['id']]['trace']
    w_px = others[curve['id']]['w_px']
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    sx, sy = axis_scale(cal['map']['x']), axis_scale(cal['map']['y'])
    cols = sorted(trace)
    # span in axis x of the traced curve
    xs = [apply_map(cal['map']['x'], c, trace[c][0]) for c in (cols[0], cols[-1])]
    lo_ax, hi_ax = min(xs), max(xs)
    manual = {float(k): v for k, v in (curve.get('ambiguous_nodes') or {}).items()}
    nodes = []
    for node in node_values(lo_ax, hi_ax):
        X = axis_value(qx, node)
        py0 = float(np.interp(X, [apply_map(cal['map']['x'], c, trace[c][0]) for c in cols],
                              [trace[c][0] for c in cols]))
        px = pixel_for_x(cal['map']['x'], X, py0)
        py, gap = None, None
        for _ in range(8):
            py, gap = _trace_at(trace, px)
            if py is None:
                break
            px = pixel_for_x(cal['map']['x'], X, py)
        if py is None:
            continue
        rec = dict(node=node)
        rec.update(_value_record(panel, px, py))
        reasons = []
        if gap and gap > DIGITIZER['bridge_max_px']:
            reasons.append(f'gap of {gap} columns without a dark run (bridged linearly)')
        elif gap:
            rec['bridged_gap_columns'] = int(gap)
        reasons += _near_curves(curve['id'], w_px, others, px, py)
        c_near = int(round(px))
        if c_near in trace and not gap:
            why = _merged(trace, c_near, w_px)
            if why:
                reasons.append(why)
        if node in manual:
            reasons.append(f'digitizer: {manual[node]}')
        rec['ambiguous'] = bool(reasons)
        if reasons:
            rec['reason'] = '; '.join(reasons)
        nodes.append(rec)
    r_cal = cal['residual_rms']
    w_ax = dict(x=w_px*sx, y=w_px*sy)
    u = dict(x=uncertainty(qx, r_cal['x'], w_ax['x']), y=uncertainty(qy, r_cal['y'], w_ax['y']))
    extrema = []
    sm_cols = list(smoothed_trace(trace, w_px))
    for e in extrema_reads(panel, trace, w_px):
        # every extremum is recorded (steps 3 and 5); one where another curve
        # runs within three line widths, or on a merged run (a symbol or a
        # label on the line, where the trace can hop), is ambiguous with its
        # reason
        reasons = _near_curves(curve['id'], w_px, others, e['px'], e['py'])
        if e['kind'] in ('local_max', 'local_min'):
            cols_e = range(e['plateau_columns'][0], e['plateau_columns'][1] + 1)
            merged = [m for m in (_merged(trace, c, w_px) for c in cols_e) if m]
            if merged:
                reasons.append(merged[0])
        gap, span = _extremum_gap(sm_cols, e['plateau_columns'])
        if gap > DIGITIZER['bridge_max_px']:
            reasons.append(f'gap of {gap} columns in the extremum trace at px {span[0]}-{span[1]} '
                           f'beside or inside its plateau (no unmerged dark run, > '
                           f'{DIGITIZER["bridge_max_px"]}): the extremum may lie in it')
        e['ambiguous'] = bool(reasons)
        if reasons:
            e['reason'] = '; '.join(reasons)
        extrema.append(e)
    floor_px = DIGITIZER['extremum_prominence_widths']*w_px
    return dict(nodes=nodes, extrema=extrema,
                extremum_prominence_floor=dict(px=floor_px, y=floor_px*sy),
                line_width_px=w_px, line_width_axis=w_ax,
                span=dict(px=[int(cols[0]), int(cols[-1])], x=[lo_ax, hi_ax]),
                trace_columns=len(trace), uncertainty=u)


# ---------------------------------------------------------------------------
# symbols
# ---------------------------------------------------------------------------

def symbol_template(sym: dict) -> np.ndarray:
    d = float(sym['diameter_px'])
    t = float(sym.get('stroke_px', 2.0))
    filled = bool(sym.get('filled', False))
    shape = sym['shape']
    n = int(math.ceil(d)) + 4
    if n % 2 == 0:
        n += 1
    c = (n - 1)/2.0
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    xx -= c
    yy -= c
    r = d/2.0
    if shape == 'circle':
        rho = np.hypot(xx, yy)
        inside = rho <= r
        ring = inside & (rho >= r - t)
    elif shape in ('triangle', 'inv_triangle'):
        # isosceles in a d x d box (apex up for 'triangle', down for
        # 'inv_triangle'); the outline is the band within t of the edges
        sgn = 1.0 if shape == 'triangle' else -1.0
        verts = [(0.0, -sgn*r), (-r, sgn*r), (r, sgn*r)]
        cx = sum(v[0] for v in verts)/3.0
        cy = sum(v[1] for v in verts)/3.0
        dist = []
        for (ax, ay), (bx, by) in zip(verts, verts[1:] + verts[:1]):
            nx, ny = by - ay, -(bx - ax)
            norm = math.hypot(nx, ny)
            nx, ny = nx/norm, ny/norm
            if (cx - ax)*nx + (cy - ay)*ny < 0:
                nx, ny = -nx, -ny
            dist.append((xx - ax)*nx + (yy - ay)*ny)
        dmin = np.minimum(np.minimum(dist[0], dist[1]), dist[2])
        inside = dmin >= 0
        ring = inside & (dmin < t)
    elif shape == 'square':
        inside = (np.abs(xx) <= r) & (np.abs(yy) <= r)
        ring = inside & ~((np.abs(xx) <= r - t) & (np.abs(yy) <= r - t))
    else:
        raise UsageError(f'unknown symbol shape {shape!r}')
    return (inside if filled else ring).astype(float)


def _ncc_map(patch: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(patch, tmpl.shape)
    t = tmpl - tmpl.mean()
    tn = np.sqrt(np.sum(t*t))
    w = win - win.mean(axis=(-1, -2), keepdims=True)
    wn = np.sqrt(np.sum(w*w, axis=(-1, -2)))
    num = np.einsum('ijkl,kl->ij', w, t)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num/(wn*tn)
    return np.nan_to_num(out, nan=-1.0)


def _parabola(fm, f0, fp) -> float:
    den = fm - 2*f0 + fp
    if den >= 0 or not np.isfinite(den):
        return 0.0
    return float(np.clip(0.5*(fm - fp)/den, -0.5, 0.5))


def refine_symbol(clean_full: np.ndarray, sym: dict, hint) -> tuple:
    """Template-match center near the hint (image pixels): (px, py, score)."""
    tmpl = symbol_template(sym)
    n = tmpl.shape[0]
    half = n//2
    s = int(DIGITIZER['symbol_search_px'])
    hx, hy = int(round(hint[0])), int(round(hint[1]))
    y0, x0 = hy - s - half, hx - s - half
    patch = clean_full[y0:y0 + 2*s + n, x0:x0 + 2*s + n].astype(float)
    if patch.shape != (2*s + n, 2*s + n):
        raise UsageError(f'symbol hint {hint} too close to the image edge')
    ncc = _ncc_map(patch, tmpl)
    iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    dy = _parabola(ncc[iy - 1, ix], ncc[iy, ix], ncc[iy + 1, ix]) if 0 < iy < ncc.shape[0] - 1 else 0.0
    dx = _parabola(ncc[iy, ix - 1], ncc[iy, ix], ncc[iy, ix + 1]) if 0 < ix < ncc.shape[1] - 1 else 0.0
    px = x0 + ix + half + dx
    py = y0 + iy + half + dy
    return float(px), float(py), float(ncc[iy, ix])


def read_points(panel, pset, clean_full, w_px_panel) -> dict:
    cal = panel['calibration']
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    sx, sy = axis_scale(cal['map']['x']), axis_scale(cal['map']['y'])
    pts = []
    for k, h in enumerate(pset['hints']):
        px, py, score = refine_symbol(clean_full, pset['symbol'], h)
        rec = dict(index=k)
        rec.update(_value_record(panel, px, py))
        rec['match_score'] = score
        reasons = []
        if score < DIGITIZER['symbol_min_score']:
            reasons.append(f'template score {score:.2f} < {DIGITIZER["symbol_min_score"]}')
        if len(h) > 2 and h[2]:
            reasons.append(f'digitizer: {h[2]}')
        rec['ambiguous'] = bool(reasons)
        if reasons:
            rec['reason'] = '; '.join(reasons)
        pts.append(rec)
    r_cal = cal['residual_rms']
    w_ax = dict(x=w_px_panel*sx, y=w_px_panel*sy)
    u = dict(x=uncertainty(qx, r_cal['x'], w_ax['x']), y=uncertainty(qy, r_cal['y'], w_ax['y']))
    return dict(points=pts, line_width_px=w_px_panel, line_width_axis=w_ax, uncertainty=u)


def _mark_duplicates(panel) -> None:
    """Two symbols refined onto one center (closer than half a diameter)."""
    allp = []
    for ps in panel.get('point_sets', []):
        d = float(ps['symbol']['diameter_px'])
        for p in ps['points']:
            allp.append((ps['id'], p, d))
    for a in range(len(allp)):
        for b in range(a + 1, len(allp)):
            ida, pa, da = allp[a]
            idb, pb, db = allp[b]
            if math.hypot(pa['px'] - pb['px'], pa['py'] - pb['py']) < 0.5*min(da, db):
                for (i1, p1), (i2, p2) in (((ida, pa), (idb, pb)), ((idb, pb), (ida, pa))):
                    why = f'refined onto the same center as {i2}[{p2["index"]}]'
                    p1['ambiguous'] = True
                    p1['reason'] = (p1['reason'] + '; ' + why) if p1.get('reason') else why


def panel_box(panel) -> tuple:
    """Pixel box of the panel: the labeled-gridline intersections, widened
    to the spec's ``frame_px`` [x0, y0, x1, y1] when the plotting frame
    extends beyond the outermost labeled gridline."""
    pts = panel['calibration']['points']
    x0 = int(math.floor(min(p['px'] for p in pts))) - 3
    x1 = int(math.ceil(max(p['px'] for p in pts))) + 3
    y0 = int(math.floor(min(p['py'] for p in pts))) - 3
    y1 = int(math.ceil(max(p['py'] for p in pts))) + 3
    frame = panel.get('frame_px')
    if frame:
        x0, y0 = min(x0, int(frame[0]) - 3), min(y0, int(frame[1]) - 3)
        x1, y1 = max(x1, int(frame[2]) + 3), max(y1, int(frame[3]) + 3)
    return x0, y0, x1, y1


def _panel_traces(gray: np.ndarray, panel: dict):
    """(box, clean, full, traces): the cleaned panel mask, the same mask in
    page coordinates, and every theory curve's trace and line width."""
    box = panel_box(panel)
    clean = clean_mask(gray, box)
    full = np.zeros(gray.shape, dtype=bool)
    full[box[1]:box[3] + 1, box[0]:box[2] + 1] = clean
    traces = {}
    for curve in panel.get('curves', []):
        tr = trace_curve(full[box[1]:box[3] + 1, box[0]:box[2] + 1], box, curve['hints'],
                         curve.get('window_px'))
        if len(tr) < 5:
            raise UsageError(f'panel {panel["id"]} curve {curve["id"]}: trace empty')
        traces[curve['id']] = dict(trace=tr, w_px=line_width(clean, box, tr))
    return box, clean, full, traces


def _symbol_image(full: np.ndarray, traces: dict) -> np.ndarray:
    """Symbols are matched with the theory lines removed (runs of normal
    length only: a run merged with a symbol stays)."""
    sym = full.copy()
    for t in traces.values():
        for c, (center, length) in t['trace'].items():
            if _merged(t['trace'], c, t['w_px']) is None:
                r0 = int(math.floor(center - 0.5*length)) - 1
                r1 = int(math.ceil(center + 0.5*length)) + 1
                sym[max(r0, 0):r1 + 1, c] = False
    return sym


def read_panel(gray: np.ndarray, panel: dict) -> dict:
    box, clean, full, traces = _panel_traces(gray, panel)
    for curve in panel.get('curves', []):
        curve['reading'] = read_curve(panel, curve, clean, box, traces)
    widths = [t['w_px'] for t in traces.values()]
    w_panel = float(np.median(widths)) if widths else float(panel.get('line_width_px', 3.0))
    sym = _symbol_image(full, traces)
    for ps in panel.get('point_sets', []):
        res = read_points(panel, ps, sym, w_panel)
        ps['points'] = res.pop('points')
        ps['reading'] = res
    _mark_duplicates(panel)
    panel['_traces'] = traces
    return panel


def cmd_read(files, render_dir, output_dir) -> int:
    render = _load_render(Path(render_dir))
    loaded = [(Path(f), _load_yaml(Path(f))) for f in files]
    out = _fresh_dir(output_dir)
    for path, doc in loaded:
        src = doc['source']['id']
        rec = _render_record(render, Path(render_dir), src, _spec_source_pages(doc))
        if rec != doc.get('render'):
            raise UsageError(f'{path}: render record differs from the render directory')
        if doc.get('kind') == 'tables':
            _dump_yaml(doc, out/path.name)
            continue
        traces = {}
        for panel in doc['panels']:
            if not panel['calibration']['usable']:
                raise UsageError(f'{path}: panel {panel["id"]} is unusable')
            png = Path(render_dir)/png_name(src, int(panel['pdf_page']))
            read_panel(load_gray(png), panel)
            traces[panel['id']] = panel.pop('_traces')
        doc['digitizer'] = dict(DIGITIZER)
        doc['uncertainty_rule'] = dict(
            formula='u = max(floor, 2 r_cal + w/2) per axis; r_cal the RMS calibration residual '
                    'of that axis, w the line width in that axis units',
            floors=dict(FLOORS))
        doc['extremum_rule'] = EXTREMUM_RULE
        _dump_yaml(doc, out/path.name)
        _overlay_readings(doc, traces, Path(render_dir), out)
        n_nodes = sum(len(c['reading']['nodes']) for p in doc['panels'] for c in p.get('curves', []))
        n_amb = sum(1 for p in doc['panels'] for c in p.get('curves', [])
                    for n in c['reading']['nodes'] if n['ambiguous'])
        n_pts = sum(len(s['points']) for p in doc['panels'] for s in p.get('point_sets', []))
        n_pamb = sum(1 for p in doc['panels'] for s in p.get('point_sets', [])
                     for q in s['points'] if q['ambiguous'])
        print(f'{doc["id"]}: nodes {n_nodes} (ambiguous {n_amb}), points {n_pts} '
              f'(ambiguous {n_pamb})', flush=True)
    return 0


# ===========================================================================
# survey (completeness of procedure step 4)
# ===========================================================================

# Survey settings (fixed before the first survey run; they decide which
# marks are inspected, never a stored value).
SURVEY = dict(
    candidate_score=0.30,        # NCC of a legend template on the symbol image
    match_radius_diameters=0.5,  # a candidate within 0.5 d of a stored point is that point
    residual_dilate_px=2,        # stored symbol footprint (shape inside) dilated by this
    residual_min_px=20,          # residual dark components of at least this size are candidates
    not_symbol_radius_diameters=1.0,  # a not_symbols entry explains a candidate within 1 d
    type_margin=0.05,            # a second legend type within this NCC of the best: type ambiguous
    shape_coverage=0.5,          # and at least this share of the template's dark pixels dark
    residual_min_extent_diameters=0.5,  # a residual component this wide AND this tall (not a line piece)
    hole_area=(0.3, 3.0),        # (c) an enclosed white region of this many times the interior
                                 # area of an open legend symbol, no wider or taller than 1.5 d
    line_run_diameters=2.0,      # straight row/column runs longer than 2 d (minor gridlines the
                                 # cleaning keeps, hatching) are removed before both searches
)


def _straight_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Pixels on a horizontal or vertical dark run of at least min_len."""
    out = np.zeros_like(mask)
    for arr, res in ((mask, out), (mask.T, out.T)):
        for i in range(arr.shape[0]):
            for a, b in _bands(arr[i]):
                if b - a + 1 >= min_len:
                    res[i, a:b + 1] = True
    return out


def _ncc_full(img: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalized cross-correlation of a template over a whole image ('valid'
    windows, index = window top-left), by FFT and window sums; flat windows
    score -1."""
    from scipy.signal import fftconvolve
    t = tmpl - tmpl.mean()
    tn = float(np.sqrt(np.sum(t*t)))
    ones = np.ones(tmpl.shape)
    num = fftconvolve(img, t[::-1, ::-1], mode='valid')
    s1 = fftconvolve(img, ones, mode='valid')
    s2 = fftconvolve(img*img, ones, mode='valid')
    var = s2 - s1*s1/tmpl.size
    wn = np.sqrt(np.clip(var, 0.0, None))
    out = np.full(num.shape, -1.0)
    ok = wn > 1e-6
    out[ok] = num[ok]/(wn[ok]*tn)
    return out


def _in_boxes(px: float, py: float, boxes) -> bool:
    return any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in boxes)


def _legend_types(panel) -> list:
    """One entry per distinct legend symbol: (key, symbol, set ids)."""
    types = {}
    for ps in panel.get('point_sets', []):
        sy = ps['symbol']
        key = (sy['shape'], bool(sy.get('filled', False)), float(sy['diameter_px']),
               float(sy.get('stroke_px', 2.0)))
        types.setdefault(key, (sy, []))[1].append(ps['id'])
    return [(f'{k[0]}{"_filled" if k[1] else "_open"}', v[0], v[1]) for k, v in types.items()]


def survey_panel(gray: np.ndarray, panel: dict) -> dict:
    """Every mark on the symbol image that could be a plotted symbol, judged
    against the stored points (step 4: every plotted symbol is read).

    Two independent searches over the whole panel box, outside the panel's
    ``survey.exclude_px`` boxes (legend boxes, printed labels; each with its
    reason): (a) every legend template, local NCC maxima >= candidate_score;
    (b) the residual dark components of at least residual_min_px pixels
    left after erasing every stored symbol's footprint.  A candidate is
    explained when a stored point lies within 0.5 d of it (a), or when a
    ``survey.not_symbols`` entry [px, py, reason] lies within 1 d; anything
    else is unexplained."""
    from scipy import ndimage
    box, _clean, full, traces = _panel_traces(gray, panel)
    sym = _symbol_image(full, traces)
    x0, y0, x1, y1 = box
    sv = panel.get('survey') or {}
    excl = [[float(v) for v in b[:4]] for b in sv.get('exclude_px') or []]
    nots = [(float(e[0]), float(e[1]), str(e[2])) for e in sv.get('not_symbols') or []]
    types = _legend_types(panel)
    dmin = min(float(t[1]['diameter_px']) for t in types)
    r_match = SURVEY['match_radius_diameters']*dmin
    r_not = SURVEY['not_symbol_radius_diameters']*dmin
    stored = [(ps['id'], p) for ps in panel.get('point_sets', []) for p in ps['points']]
    dmax = max(float(t[1]['diameter_px']) for t in types)
    sub = sym[y0:y1 + 1, x0:x1 + 1]
    sub = sub & ~_straight_runs(sub, int(math.ceil(SURVEY['line_run_diameters']*dmax)))

    def explain(px, py, use_stored=True):
        if use_stored:
            near = [(math.hypot(p['px'] - px, p['py'] - py), sid, p['index']) for sid, p in stored]
            near = [n for n in near if n[0] <= r_match]
            if near:
                d, sid, idx = min(near)
                return dict(status='stored', point=f'{sid}[{idx}]', distance_px=round(d, 2))
        cand = [(math.hypot(nx - px, ny - py), why) for nx, ny, why in nots]
        cand = [c for c in cand if c[0] <= r_not]
        if cand:
            return dict(status='not_symbol', reason=min(cand)[1])
        return dict(status='unexplained')

    # (a) template search
    img = sub.astype(float)
    maps = {}
    k = max(int(r_match), 1)
    peaks = []
    for name, sy, sids in types:
        tmpl = symbol_template(sy)
        half = tmpl.shape[0]//2
        m = _ncc_full(img, tmpl)
        maps[name] = (m, half)
        from scipy.signal import fftconvolve
        cover = fftconvolve(img, tmpl[::-1, ::-1], mode='valid')/float(tmpl.sum())
        mx = ndimage.maximum_filter(m, size=2*k + 1, mode='constant', cval=-1.0)
        iy, ix = np.nonzero((m == mx) & (m >= SURVEY['candidate_score'])
                            & (cover >= SURVEY['shape_coverage'] - 1e-9))
        for a, b in zip(iy, ix):
            peaks.append((float(m[a, b]), float(x0 + b + half), float(y0 + a + half), name))
    peaks.sort(key=lambda t: (-t[0], t[1], t[2]))
    cands = []
    for score, px, py, name in peaks:
        if any(math.hypot(c['px'] - px, c['py'] - py) <= r_match for c in cands):
            continue
        cands.append(dict(px=px, py=py, type=name, score=round(score, 4)))
    templ = []
    excluded = 0
    for c in cands:
        if _in_boxes(c['px'], c['py'], excl):
            excluded += 1
            continue
        scores = {}
        for name, (m, half) in maps.items():
            cy, cx = int(round(c['py'])) - y0 - half, int(round(c['px'])) - x0 - half
            a0, a1 = max(cy - k, 0), min(cy + k + 1, m.shape[0])
            b0, b1 = max(cx - k, 0), min(cx + k + 1, m.shape[1])
            scores[name] = round(float(m[a0:a1, b0:b1].max()), 4) if a1 > a0 and b1 > b0 else -1.0
        rival = [n for n, v in scores.items() if n != c['type']
                 and v >= scores[c['type']] - SURVEY['type_margin']]
        c['scores'] = scores
        if rival:
            c['type_rivals'] = rival
        c.update(explain(c['px'], c['py']))
        if c['status'] == 'stored':
            sid = c['point'].split('[')[0]
            want = next(n for n, _sy, sids in types if sid in sids)
            if want != c['type']:
                c['stored_type'] = want
        templ.append(c)

    # (b) residual components after erasing every stored symbol
    res = sub.copy()
    for sid, p in stored:
        sy = next(ps['symbol'] for ps in panel['point_sets'] if ps['id'] == sid)
        shape = dict(sy, filled=True)
        foot = symbol_template(shape) > 0
        foot = ndimage.binary_dilation(foot, iterations=int(SURVEY['residual_dilate_px']))
        foot = np.pad(foot, int(SURVEY['residual_dilate_px']))
        h = foot.shape[0]//2
        cy, cx = int(round(p['py'])) - y0, int(round(p['px'])) - x0
        a0, b0 = cy - h, cx - h
        sa0, sb0 = max(a0, 0), max(b0, 0)
        sa1, sb1 = min(a0 + foot.shape[0], res.shape[0]), min(b0 + foot.shape[1], res.shape[1])
        if sa1 > sa0 and sb1 > sb0:
            res[sa0:sa1, sb0:sb1] &= ~foot[sa0 - a0:sa1 - a0, sb0 - b0:sb1 - b0]
    for b in excl:
        a0, a1 = max(int(math.floor(b[1])) - y0, 0), min(int(math.ceil(b[3])) - y0 + 1, res.shape[0])
        b0, b1 = max(int(math.floor(b[0])) - x0, 0), min(int(math.ceil(b[2])) - x0 + 1, res.shape[1])
        if a1 > a0 and b1 > b0:
            res[a0:a1, b0:b1] = False
    lab, n = ndimage.label(res, structure=np.ones((3, 3), bool))
    resid = []
    if n:
        sizes = ndimage.sum_labels(res, lab, index=np.arange(1, n + 1))
        objs = ndimage.find_objects(lab)
        ext = SURVEY['residual_min_extent_diameters']*dmin
        for i in np.nonzero(sizes >= SURVEY['residual_min_px'])[0]:
            if (objs[i][0].stop - objs[i][0].start < ext
                    or objs[i][1].stop - objs[i][1].start < ext):
                continue
            ys, xs = np.nonzero(lab[objs[i]] == i + 1)
            cy = float(ys.mean() + objs[i][0].start + y0)
            cx = float(xs.mean() + objs[i][1].start + x0)
            rec = dict(px=round(cx, 1), py=round(cy, 1), size_px=int(sizes[i]),
                       bbox=[int(objs[i][1].start + x0), int(objs[i][0].start + y0),
                             int(objs[i][1].stop - 1 + x0), int(objs[i][0].stop - 1 + y0)])
            rec.update(explain(cx, cy, use_stored=False))
            resid.append(rec)
    # (c) holes: the white interior of an open symbol, enclosed by its outline
    # even where symbols touch or sit on a theory line (cleaned mask: gridlines
    # removed, theory lines kept)
    holes = []
    opens = [symbol_template(sy) for _n, sy, _s in types if not sy.get('filled', False)]
    if opens:
        inner = []
        for sy in (t[1] for t in types if not t[1].get('filled', False)):
            filled = symbol_template(dict(sy, filled=True)) > 0
            inner.append(float(filled.sum() - (symbol_template(sy) > 0).sum()))
        a_lo = SURVEY['hole_area'][0]*min(inner)
        a_hi = SURVEY['hole_area'][1]*max(inner)
        ext_hi = 1.5*dmax
        white = ~full[y0:y1 + 1, x0:x1 + 1]
        lab, n = ndimage.label(white)
        if n:
            sizes = ndimage.sum_labels(white, lab, index=np.arange(1, n + 1))
            objs = ndimage.find_objects(lab)
            for i in np.nonzero((sizes >= a_lo) & (sizes <= a_hi))[0]:
                sl = objs[i]
                if (sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == white.shape[0]
                        or sl[1].stop == white.shape[1]):
                    continue
                if sl[0].stop - sl[0].start > ext_hi or sl[1].stop - sl[1].start > ext_hi:
                    continue
                ys, xs = np.nonzero(lab[sl] == i + 1)
                cy = float(ys.mean() + sl[0].start + y0)
                cx = float(xs.mean() + sl[1].start + x0)
                if _in_boxes(cx, cy, excl):
                    continue
                rec = dict(px=round(cx, 1), py=round(cy, 1), area_px=int(sizes[i]))
                rec.update(explain(cx, cy))
                holes.append(rec)
    unexpl = [c for c in templ if c['status'] == 'unexplained'] + \
        [c for c in resid if c['status'] == 'unexplained'] + \
        [c for c in holes if c['status'] == 'unexplained']
    seen = {c['point'] for c in templ if c['status'] == 'stored'}
    return dict(box=list(box), legend_types={n: sids for n, _sy, sids in types},
                template_candidates=templ, excluded_candidates=excluded,
                residual_components=resid, holes=holes,
                stored_points=len(stored),
                stored_points_without_candidate=sorted(
                    f'{sid}[{p["index"]}]' for sid, p in stored
                    if f'{sid}[{p["index"]}]' not in seen),
                unexplained=len(unexpl))


def cmd_survey(files, render_dir, output_dir) -> int:
    # The surveyed PNGs are bound to the render record, as in ``read``: the
    # render directory's manifest must give each document's ``render`` block
    # (REV-524c9f0-01), checked before the output directory is made.
    render = _load_render(Path(render_dir))
    loaded = [(Path(f), _load_yaml(Path(f))) for f in files]
    for path, doc in loaded:
        if doc.get('kind') != 'figure':
            continue
        rec = _render_record(render, Path(render_dir), doc['source']['id'],
                             _spec_source_pages(doc))
        if rec != doc.get('render'):
            raise UsageError(f'{path}: render record differs from the render directory')
    out = _fresh_dir(output_dir)
    record = dict(format='msrnoise-msre-digitize-survey/1', task=TASK, created=_now(),
                  environment=_environment(), settings=dict(SURVEY), files={})
    total = 0
    for path, doc in loaded:
        if doc.get('kind') != 'figure':
            continue
        src = doc['source']['id']
        want = {int(p['pdf_page']): p['png_sha256'] for p in doc['render']['pages']}
        panels, pages = {}, {}
        for panel in doc['panels']:
            if not panel.get('point_sets'):
                continue
            if 'reading' not in panel['point_sets'][0]:
                raise UsageError(f'{path}: panel {panel["id"]} is not read')
            page = int(panel['pdf_page'])
            png = Path(render_dir)/png_name(src, page)
            if page not in pages:
                sha = sha256_file(png)
                if sha != want.get(page):
                    raise UsageError(f'{png}: sha256 differs from the render record')
                pages[page] = dict(pdf_page=page, png=png.name, png_sha256=sha)
            res = survey_panel(load_gray(png), copy.deepcopy(panel))
            panels[panel['id']] = res
            total += res['unexplained']
            nst = sum(1 for c in res['template_candidates'] if c['status'] == 'stored')
            print(f'{doc["id"]}:{panel["id"]} stored points {res["stored_points"]}, template '
                  f'candidates {len(res["template_candidates"])} (stored {nst}), residual '
                  f'components {len(res["residual_components"])}, holes {len(res["holes"])} '
                  f'(stored {sum(1 for c in res["holes"] if c["status"] == "stored")}), unexplained '
                  f'{res["unexplained"]}', flush=True)
        record['files'][path.name] = dict(sha256=sha256_file(path), panels=panels,
                                          pages=[pages[k] for k in sorted(pages)])
    record['unexplained'] = total
    record['exit_code'] = 0 if total == 0 else 1
    _write_json(record, out/'survey.json')
    return record['exit_code']


# ===========================================================================
# overlays (scratch inspection; not records)
# ===========================================================================

def _overlay_calibration(spec, render_dir: Path, out: Path) -> None:
    from PIL import Image, ImageDraw
    src = spec['source']['id']
    for panel in spec['panels']:
        png = render_dir/png_name(src, int(panel['pdf_page']))
        with Image.open(png) as im:
            im = im.convert('RGB')
        d = ImageDraw.Draw(im)
        for p in panel['calibration']['points']:
            d.ellipse([p['px'] - 4, p['py'] - 4, p['px'] + 4, p['py'] + 4], outline=(255, 0, 0),
                      width=2)
        x0, y0, x1, y1 = panel_box(panel)
        im.crop((max(x0 - 60, 0), max(y0 - 60, 0), x1 + 60, y1 + 60)).save(
            out/f'{spec["id"]}_{panel["id"]}_cal.png')


_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (128, 128, 0)]


def _overlay_readings(doc, traces, render_dir: Path, out: Path) -> None:
    from PIL import Image, ImageDraw
    src = doc['source']['id']
    for panel in doc['panels']:
        png = render_dir/png_name(src, int(panel['pdf_page']))
        with Image.open(png) as im:
            im = im.convert('RGB')
        d = ImageDraw.Draw(im)
        for k, curve in enumerate(panel.get('curves', [])):
            col = _COLORS[k % len(_COLORS)]
            tr = traces[panel['id']][curve['id']]['trace']
            for c, (py, _) in tr.items():
                d.point((c, py), fill=col)
            for n in curve['reading']['nodes']:
                r = 6
                d.rectangle([n['px'] - r, n['py'] - r, n['px'] + r, n['py'] + r],
                            outline=(0, 0, 0) if n['ambiguous'] else col, width=2)
            for e in curve['reading']['extrema']:
                d.line([e['px'] - 10, e['py'], e['px'] + 10, e['py']], fill=col, width=2)
                d.line([e['px'], e['py'] - 10, e['px'], e['py'] + 10], fill=col, width=2)
        for k, ps in enumerate(panel.get('point_sets', [])):
            col = _COLORS[(k + 3) % len(_COLORS)]
            for p in ps['points']:
                r = 3
                d.ellipse([p['px'] - r, p['py'] - r, p['px'] + r, p['py'] + r],
                          fill=(0, 0, 0) if p['ambiguous'] else col)
        x0, y0, x1, y1 = panel_box(panel)
        im.crop((max(x0 - 60, 0), max(y0 - 60, 0), x1 + 60, y1 + 60)).save(
            out/f'{doc["id"]}_{panel["id"]}_read.png')


# ===========================================================================
# check
# ===========================================================================

REQUIRED_TOP = ('format', 'id', 'kind', 'source', 'figure', 'render', 'identity',
                'msrnoise_values_seen')
REQUIRED_SOURCE = ('id', 'file', 'sha256', 'url', 'citation')
REQUIRED_FIGURE = ('label', 'caption', 'pdf_page', 'printed_page', 'wording')
REQUIRED_RENDER = ('tool', 'poppler_version', 'dpi', 'pages')
REQUIRED_PAGE = ('pdf_page', 'printed_page', 'png', 'png_sha256', 'png_size', 'command')
REQUIRED_CURVE = ('id', 'kind', 'fuel', 'power_MW', 'method', 'label', 'hints', 'reading')
REQUIRED_SET = ('id', 'kind', 'fuel', 'power_MW', 'method', 'legend', 'symbol', 'hints',
                'points', 'reading')
REQUIRED_VALUE = ('px', 'py', 'x', 'y', 'ambiguous')
FIGURE_IDS = ('e1_fig08', 'e1_fig09', 'e1_fig14', 'e2_fig07', 'e2_fig12', 'e2_fig13',
              'e2_fig14')
TABLE_IDS = ('e3_tables_3_5',)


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
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol


def _close_rel(a, b, tol=RECOMPUTE_TOL) -> bool:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return abs(a - b) <= tol*max(abs(a), abs(b), 1e-300)


def _check_value(ck, name, where, panel, rec) -> None:
    miss = _missing(rec, REQUIRED_VALUE)
    if miss:
        ck.add('DG-1', name, where, False, f'missing {miss}')
        return
    if rec['ambiguous'] and not rec.get('reason'):
        ck.add('DG-1', name, where, False, 'ambiguous without a reason')
    cal = panel['calibration']
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    X = apply_map(cal['map']['x'], rec['px'], rec['py'])
    Y = apply_map(cal['map']['y'], rec['px'], rec['py'])
    ok = (_close(X, rec['x']) and _close(Y, rec['y'])
          and _close_rel(from_axis(qx, X), rec.get(qx)) and _close_rel(from_axis(qy, Y), rec.get(qy)))
    if not ok:
        ck.add('DG-2', name, where, False,
               f'recomputed ({X!r}, {Y!r}) vs stored ({rec.get("x")!r}, {rec.get("y")!r})')
    else:
        ck.items.append(dict(criterion='DG-2', file=name, item=where, ok=True, detail=''))


def _check_uncertainty(ck, name, where, panel, reading) -> None:
    cal = panel['calibration']
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    w = reading['line_width_px']
    wx = w*axis_scale(cal['map']['x'])
    wy = w*axis_scale(cal['map']['y'])
    ux = uncertainty(qx, cal['residual_rms']['x'], wx)
    uy = uncertainty(qy, cal['residual_rms']['y'], wy)
    ok = (_close_rel(wx, reading['line_width_axis']['x']) and _close_rel(wy, reading['line_width_axis']['y'])
          and _close_rel(ux, reading['uncertainty']['x']) and _close_rel(uy, reading['uncertainty']['y']))
    if 'extrema' in reading:
        # curve readings also store the extremum prominence floor (3 w px)
        fl = reading.get('extremum_prominence_floor') or {}
        fpx = DIGITIZER['extremum_prominence_widths']*w
        ok = ok and _close_rel(fpx, fl.get('px')) and _close_rel(fpx*axis_scale(cal['map']['y']), fl.get('y'))
    ck.add('DG-2', name, where + ' uncertainty', ok,
           '' if ok else f'rule gives ({ux!r}, {uy!r}), stored {reading["uncertainty"]!r}')


def _check_calibration(ck, name, panel) -> None:
    where = f'panel {panel.get("id")} calibration'
    cal = panel.get('calibration')
    miss = _missing(cal, ('points', 'map', 'residual_rms', 'residual_max', 'usable'))
    if miss:
        ck.add('DG-1', name, where, False, f'missing {miss}')
        return
    qx, qy = panel['x']['quantity'], panel['y']['quantity']
    pts = cal['points']
    gx = {float(v) for v, _ in panel['gridlines']['x']}
    gy = {float(v) for v, _ in panel['gridlines']['y']}
    pairs = {(float(p['x_value']), float(p['y_value'])) for p in pts}
    gone = {(float(p['x_value']), float(p['y_value'])) for p in cal.get('not_located') or []}
    ok_grid = (len(gx) >= 3 and len(gy) >= 3 and len(pts) >= 9
               and {float(p['x_value']) for p in pts} == gx
               and {float(p['y_value']) for p in pts} == gy
               and not (pairs & gone) and (pairs | gone) == {(a, b) for a in gx for b in gy})
    ck.add('DG-1', name, where + ' gridlines', ok_grid,
           f'{len(gx)} x, {len(gy)} y lines, {len(pts)} intersections')
    ok_ax = all(_close(axis_value(qx, p['x_value']), p['x']) and _close(axis_value(qy, p['y_value']), p['y'])
                for p in pts)
    cx, cy, rms, mx = fit_map([(p['px'], p['py'], p['x'], p['y']) for p in pts])
    pred_ok = all(_close(apply_map(cx, p['px'], p['py']), apply_map(cal['map']['x'], p['px'], p['py']))
                  and _close(apply_map(cy, p['px'], p['py']), apply_map(cal['map']['y'], p['px'], p['py']))
                  for p in pts)
    res_ok = (_close(rms['x'], cal['residual_rms']['x']) and _close(rms['y'], cal['residual_rms']['y'])
              and _close(mx['x'], cal['residual_max']['x']) and _close(mx['y'], cal['residual_max']['y']))
    ck.add('DG-2', name, where + ' map refit', ok_ax and pred_ok and res_ok,
           f'rms x {rms["x"]:.4g} y {rms["y"]:.4g}; max x {mx["x"]:.4g} y {mx["y"]:.4g}')
    lim = (UNUSABLE_RMS[QUANTITIES[qx][1]], UNUSABLE_RMS[QUANTITIES[qy][1]])
    usable = rms['x'] <= lim[0] and rms['y'] <= lim[1]
    ck.add('DG-1', name, where + ' usable', usable and cal['usable'] is True,
           f'limits {lim}')


def _power_ok(panel, power) -> bool:
    """A power in MW, or 'abscissa' on a panel whose abscissa is the power."""
    if isinstance(power, bool):
        return False
    if isinstance(power, (int, float)):
        return power >= 0
    return power == 'abscissa' and panel['x']['quantity'] == 'power'


def _check_figure(ck, name, doc) -> None:
    pages = {p['pdf_page'] for p in doc['render'].get('pages', [])}
    for panel in doc.get('panels') or []:
        pid = panel.get('id')
        miss = _missing(panel, ('id', 'pdf_page', 'x', 'y', 'gridlines', 'calibration'))
        if miss:
            ck.add('DG-1', name, f'panel {pid}', False, f'missing {miss}')
            continue
        ck.add('DG-1', name, f'panel {pid} page rendered', panel['pdf_page'] in pages)
        okq = panel['x'].get('quantity') in QUANTITIES and panel['y'].get('quantity') in QUANTITIES
        ck.add('DG-1', name, f'panel {pid} quantities', okq)
        if not okq:
            continue
        _check_calibration(ck, name, panel)
        if not panel.get('curves') and not panel.get('point_sets'):
            ck.add('DG-1', name, f'panel {pid} has data', False, 'no curve and no point set')
        for curve in panel.get('curves') or []:
            where = f'panel {pid} curve {curve.get("id")}'
            miss = _missing(curve, REQUIRED_CURVE)
            if miss:
                ck.add('DG-1', name, where, False, f'missing {miss}')
                continue
            rd = curve['reading']
            miss = _missing(rd, ('nodes', 'extrema', 'line_width_px', 'line_width_axis',
                                 'uncertainty', 'span'))
            if miss:
                ck.add('DG-1', name, where, False, f'missing {miss}')
                continue
            ck.add('DG-1', name, where + ' identity', curve['kind'] == 'theory'
                   and curve['fuel'] in ('235U', '233U') and _power_ok(panel, curve['power_MW']))
            nodes = rd['nodes']
            ck.add('DG-1', name, where + ' nodes', len(nodes) >= 3, f'{len(nodes)} nodes')
            qx = panel['x']['quantity']
            for n in nodes:
                tag = f'{where} node {n.get("node")}'
                okn = isinstance(n.get('node'), float) and is_node(n['node']) \
                    and _close(axis_value(qx, n['node']), n.get('x', float('nan')), 1e-9)
                if not okn:
                    ck.add('DG-1', name, tag, False, 'not a fixed node or not at its abscissa')
                _check_value(ck, name, tag, panel, n)
            expected = node_values(*rd['span']['x'])
            ck.add('DG-1', name, where + ' node set', sorted(n['node'] for n in nodes) == expected,
                   f'{len(expected)} expected')
            for e in rd['extrema']:
                _check_value(ck, name, f'{where} extremum {e.get("kind")}', panel, e)
            _check_uncertainty(ck, name, where, panel, rd)
        for ps in panel.get('point_sets') or []:
            where = f'panel {pid} set {ps.get("id")}'
            miss = _missing(ps, REQUIRED_SET)
            if miss:
                ck.add('DG-1', name, where, False, f'missing {miss}')
                continue
            ck.add('DG-1', name, where + ' identity', ps['kind'] == 'measured'
                   and ps['fuel'] in ('235U', '233U') and _power_ok(panel, ps['power_MW'])
                   and len(ps['points']) == len(ps['hints']))
            for p in ps['points']:
                _check_value(ck, name, f'{where} point {p.get("index")}', panel, p)
            _check_uncertainty(ck, name, where, panel, ps['reading'])


def _check_tables(ck, name, doc) -> None:
    tables = doc.get('tables')
    if not isinstance(tables, list) or len(tables) != 3:
        ck.add('DG-1', name, 'tables', False, 'expected Tables III, IV and V')
        return
    pages = {p['pdf_page'] for p in doc['render'].get('pages', [])}
    for t in tables:
        where = f'table {t.get("id")}'
        miss = _missing(t, ('id', 'title', 'omega_rad_s', 'pdf_page', 'printed_page', 'columns',
                            'rows', 'footnotes'))
        if miss:
            ck.add('DG-1', name, where, False, f'missing {miss}')
            continue
        ck.add('DG-1', name, where + ' page rendered', t['pdf_page'] in pages)
        ncol = len(t['columns'])
        ok = all(isinstance(r, dict) and 'label' in r and 'values' in r and len(r['values']) == ncol
                 and all(isinstance(v, str) for v in r['values']) for r in t['rows'])
        ck.add('DG-1', name, where + ' rows', ok and len(t['rows']) > 0, f'{len(t["rows"])} rows')
    st = doc.get('normalization_statements')
    ok = isinstance(st, list) and len(st) >= 1 and all(
        isinstance(s, dict) and s.get('quote') and s.get('locator') for s in st)
    ck.add('DG-1', name, 'normalization statements', ok)


def check_document(ck, path: Path, sources_dir: Path | None, rerender: dict | None) -> None:
    name = path.name
    try:
        doc = _load_yaml(path)
    except UsageError as exc:
        ck.add('DG-1', name, 'load', False, exc)
        return
    miss = _missing(doc, REQUIRED_TOP)
    if miss:
        ck.add('DG-1', name, 'top-level fields', False, f'missing {miss}')
        return
    ck.add('DG-1', name, 'format', doc['format'] == SCHEMA, doc['format'])
    ck.add('DG-1', name, 'file name', path.stem == doc['id'])
    ck.add('DG-1', name, 'no msrnoise value seen', doc['msrnoise_values_seen'] is False)
    src = doc['source']
    miss = _missing(src, REQUIRED_SOURCE)
    if miss or src['id'] not in SOURCES:
        ck.add('DG-1', name, 'source', False, f'missing {miss}' if miss else src['id'])
        return
    pin = SOURCES[src['id']]
    ck.add('DG-3', name, 'source sha256 pinned', src['sha256'] == pin['sha256'] and
           src['file'] == pin['file'])
    fig = doc['figure']
    miss = _missing(fig, REQUIRED_FIGURE)
    ck.add('DG-1', name, 'figure fields', not miss, f'missing {miss}' if miss else '')
    if not miss:
        ok = isinstance(fig['wording'], list) and len(fig['wording']) >= 1 and all(
            isinstance(w, dict) and w.get('quote') and w.get('locator') for w in fig['wording'])
        ck.add('DG-1', name, 'figure wording with locators', ok)
    ident = doc['identity']
    ok = isinstance(ident, dict) and ident.get('fuel') in ('235U', '233U') and ident.get('basis')
    ck.add('DG-1', name, 'identity (fuel and its basis)', ok)
    rnd = doc['render']
    miss = _missing(rnd, REQUIRED_RENDER)
    if miss:
        ck.add('DG-1', name, 'render', False, f'missing {miss}')
        return
    ck.add('DG-1', name, 'render dpi', rnd['dpi'] == DPI and rnd['tool'] == 'pdftoppm')
    for page in rnd['pages']:
        where = f'render page {page.get("pdf_page")}'
        miss = _missing(page, REQUIRED_PAGE)
        if miss:
            ck.add('DG-1', name, where, False, f'missing {miss}')
            continue
        ok = (page['png'] == png_name(src['id'], page['pdf_page'])
              and page['printed_page'] == page['pdf_page'] + pin['printed_page_offset']
              and page['command'] == render_command(page['pdf_page']))
        ck.add('DG-1', name, where + ' fields', ok)
        if rerender is not None:
            got = rerender.get((src['id'], page['pdf_page']))
            if got is None:
                ck.add('DG-3', name, where + ' re-render', False, 'page not re-rendered')
            else:
                ok = got['png_sha256'] == page['png_sha256'] and list(got['png_size']) == list(page['png_size'])
                ck.add('DG-3', name, where + ' PNG sha256 and size', ok,
                       '' if ok else f'{got["png_sha256"]} {got["png_size"]}')
        if rerender is not None:
            ck.add('DG-3', name, where + ' poppler version',
                   rerender['_version'] == rnd['poppler_version'],
                   f'{rerender["_version"]} vs {rnd["poppler_version"]}')
    if doc['kind'] == 'tables':
        ck.add('DG-1', name, 'kind matches id', doc['id'] in TABLE_IDS)
        _check_tables(ck, name, doc)
    elif doc['kind'] == 'figure':
        ck.add('DG-1', name, 'kind matches id', doc['id'] in FIGURE_IDS)
        miss = _missing(doc, ('panels', 'digitizer', 'uncertainty_rule', 'extremum_rule'))
        if miss:
            ck.add('DG-1', name, 'figure data', False, f'missing {miss}')
            return
        ck.add('DG-1', name, 'uncertainty floors', doc['uncertainty_rule'].get('floors') == FLOORS)
        _check_figure(ck, name, doc)
    else:
        ck.add('DG-1', name, 'kind', False, doc['kind'])


def cmd_check(files, sources_dir, output_dir) -> int:
    paths = [Path(f) for f in files]
    for p in paths:
        if not p.is_file():
            raise UsageError(f'not a file: {p}')
    out = _fresh_dir(output_dir)
    ck = _Checker()
    rerender = None
    if sources_dir is not None:
        pdfs = {}
        for key in FIGURE_SOURCES:
            meta = SOURCES[key]
            pdf = Path(sources_dir)/meta['file']
            ok = pdf.is_file() and sha256_file(pdf) == meta['sha256']
            ck.add('DG-3', meta['file'], 'PDF sha256', ok)
            if ok:
                pdfs[key] = pdf
        version = _poppler_version()
        rdir = out/'render'
        rdir.mkdir()
        rerender = {'_version': version}
        for key, pdf in pdfs.items():
            for page in RENDER_PAGES[key]:
                png = rdir/png_name(key, page)
                _render_page(pdf, page, png)
                rerender[(key, page)] = dict(png_sha256=sha256_file(png), png_size=_png_size(png))
    # without --sources-dir DG-3 is not judged (recorded as such, not a failure)
    for p in paths:
        check_document(ck, p, sources_dir, rerender)
    names = {p.stem for p in paths}
    expected = set(FIGURE_IDS) | set(TABLE_IDS)
    ck.add('DG-1', '-', 'source set (OQ-31)', names == expected,
           f'missing {sorted(expected - names)}, extra {sorted(names - expected)}')
    failures = [i for i in ck.items if not i['ok']]
    by = {}
    for i in ck.items:
        b = by.setdefault(i['criterion'], dict(passed=0, failed=0))
        b['passed' if i['ok'] else 'failed'] += 1
    record = dict(schema=CHECK_SCHEMA, task=TASK, created=_now(), environment=_environment(),
                  files={p.name: sha256_file(p) for p in paths},
                  sources_dir_given=sources_dir is not None, dg3_judged=sources_dir is not None,
                  counts=by, failures=failures,
                  items=ck.items, exit_code=1 if failures else 0)
    _write_json(record, out/'check.json')
    for crit in sorted(by):
        print(f'{crit}: {by[crit]["passed"]} passed, {by[crit]["failed"]} failed', flush=True)
    if sources_dir is None:
        print('DG-3: not judged (no --sources-dir); only the pinned source sha256 fields were '
              'compared', flush=True)
    for f in failures[:20]:
        print(f'FAIL {f["criterion"]} {f["file"]} {f["item"]}: {f["detail"]}', flush=True)
    return record['exit_code']


# ===========================================================================
# main
# ===========================================================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_digitize.py',
        description='Digitize the MSRE frequency-response sources (TASK-20261027-03 P5b).')
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('render', help='verify the source PDFs and render their pages')
    r.add_argument('--sources-dir', required=True,
                   help='directory holding the source PDFs of the set')
    r.add_argument('--set', dest='source_set', choices=SOURCE_SETS, default='p5b',
                   help='p5b: the three figure sources E1-E3 (default); p6a: the plant '
                        'sources E1, TM1070, TM2571, TM1647 (configs/feedback/msre_plant.yaml)')
    r.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    c = sub.add_parser('calibrate', help='locate gridlines and fit the panel maps')
    c.add_argument('specs', nargs='+', help='spec YAML files')
    c.add_argument('--render-dir', required=True, help='a render output directory')
    c.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    d = sub.add_parser('read', help='read nodes, extrema and symbols')
    d.add_argument('files', nargs='+', help='calibrated YAML files')
    d.add_argument('--render-dir', required=True, help='a render output directory')
    d.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    v = sub.add_parser('survey', help='search every read panel for plotted symbols not stored')
    v.add_argument('files', nargs='+', help='read YAML files')
    v.add_argument('--render-dir', required=True,
                   help="a render output directory (its manifest must give each figure's render "
                        'block)')
    v.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    k = sub.add_parser('check', help='judge DG-1, DG-2 and DG-3')
    k.add_argument('files', nargs='+', help='digitized YAML files')
    k.add_argument('--sources-dir', default=None, help='directory holding the three source PDFs')
    k.add_argument('--output-dir', required=True, help='a fresh directory under 00runs/')
    args = parser.parse_args(argv)
    try:
        if args.command == 'render':
            return cmd_render(args.sources_dir, args.output_dir, args.source_set)
        if args.command == 'calibrate':
            return cmd_calibrate(args.specs, args.render_dir, args.output_dir)
        if args.command == 'read':
            return cmd_read(args.files, args.render_dir, args.output_dir)
        if args.command == 'survey':
            return cmd_survey(args.files, args.render_dir, args.output_dir)
        return cmd_check(args.files, args.sources_dir, args.output_dir)
    except UsageError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
