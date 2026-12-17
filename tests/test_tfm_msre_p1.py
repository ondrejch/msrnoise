"""TASK-20261012-04 P1: ``tools/tfm_msre.py`` on the MSRE deck of record c2.

The tool's three parts and what this module checks of each (card P1, the
addenda of 2026-10-13 and 2026-10-14, and the owner's decisions Q20 = count
the basket salt from P6 on, Q22 = exact solids of revolution for the heads,
the I5/I6 cap raised to 5 h):

- ``intake`` (I1-I3): the deck pins and git blob ids against the card's X1
  and D1 values and against ``git hash-object``; every deck file's byte
  pinned; the decks' after-check covers c0, c1 and c2; the bracketing
  temperatures of a synthetic library (an S(a,b) table, a missing file, a
  temperature above the table); the salt compared as XML strings with c0's
  material 11 (synthetic materials: '2.3275' vs '2.32750', the temperature,
  the child order); the salt-cell classes of synthetic decks (an unknown
  root salt cell, the basket mixture, a lattice outer universe that is also
  an element); on the committed c2 (needs ``openmc``): the counts, the
  classes, the fuel extent against the test author's closed forms (the two
  head spheres, the downcomer cylinder), the attainment probes (a modified
  copy whose rim is not salt), and the DK5 record's pin, variant and deck
  checks.
- ``volumes`` (I4, method E and H-X): synthetic lattice elements against
  the test author's closed forms (a disc inside the element, a disc cut by
  the element box, a lens of two circles, an inclined line, the deck's
  half-slot cut by a ring circle against an own adaptive quadrature, a
  near-end tangency, an element straddling r = 70.168 cm, a ring circle
  crossing the box's horizontal edges, overlapping cells taken first in
  file order, a void cell); a synthetic non-centred lattice for the element
  centres and the XML row order; the deck's own elements (the standard
  element, the three rod positions, the basket, R_CUT elements) against
  closed forms and against a stratified 2-D point integration with this
  module's own CSG locator; one full C2 cross-section of the deck; the
  stated order n = 16 (the tool's constant and the ``volumes`` default)
  and (b-E2), (h2), (b-E3), (B) at it and at 2n on the deck's elements and
  heads (REV-333ca49-01); the
  heads against the test author's closed-form solids of revolution (sphere
  and torus antiderivatives, the three pipes by lens areas; an own adaptive
  quadrature where the dome cuts the pipe columns); the precondition (P) on
  synthetic decks (a sphere, an inclined plane, a second z-plane, a
  rotation, a translation, an ellipse, a second root cell in the slab, a
  tilted head plane) and on the deck; the command on a synthetic method-E
  result for the fueled-bin threshold (V = tau V_bin is not fueled,
  1.000001 tau V_bin is), the near-threshold list, Q20's salt equivalent,
  checks (a), (a'), (c), (d), (e) and the separate C1 computation; the
  ray-traced history path (``--method rays``) on synthetic ray tables.
- ``baseline`` (I5-I7): the budgets, the generated settings (seeds, the
  entropy mesh D3, the opt-in line once, ``create_delayed_neutrons`` only
  in I6), the generate refusals, the run's pre-run pins, the pre-I6 gate
  (I5 stops, the projection from I5's rates, the prior tnas wall), the
  lost-particle count with restart files, the entropy and |k - 1| readings,
  z against X6, the prompt-method sd, the family fractions and the cap of
  ``baseline record`` on synthetic run values.

Real-data tests (the records of record under ``00runs/``) skip without them
before any path is built: ``00runs/tfm_msre/2026-10-14/p1-r1`` (intake, I5,
I6, baseline) and ``p1-r2/volumes`` (the I4 of record), the P0 records
``00runs/tfm_msre/2026-10-13/p0-r2`` and the build record
``00runs/tfm_c/2026-10-08/p7b2-build``, found in this checkout or in the
main worktree of a linked one (``git rev-parse --git-common-dir``), or in
``MSRNOISE_MSRE_P1_RUNS`` (a ``00runs`` directory). They re-derive the
records' numbers with this module's code: the intake from the deck and the
library, the volume record from the closed forms and the npz, the baseline
record from the statepoints (h5py). The reproduction of the intake of
record (I4 addendum V7) and the I2 test on the libraries also need
``/opt/OpenMC_DATA``; they skip where it is absent or unreadable (a
directory the running user cannot traverse, as for the CI runner on tnas).
``MSRNOISE_MSRE_P1_OPENMC_DATA`` replaces that root in this module's probes
and in the I2 test (``tests/test_path_probe.py`` points it at an
untraversable directory); the tool's intake always reads its own library of
record, which V7 then needs as well. The real-data probes never raise
(``tests/path_probe.py``). With
``MSRNOISE_MSRE_P1_FULL=1``: the volume record and the baseline record are
regenerated with the committed tool and compared with the records of
record, and a stratified point integration covers the whole core
cross-section at both heights.

What needs what: the deck tests need the tree (the committed decks) and
numpy/scipy; the I3 tests on the deck, ``radial_bound`` and the generated
tallies need the ``openmc`` Python package (the repository ``.venv``; CI has
none, so they skip there); the library and statepoint tests need ``h5py``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'tfm_msre.py'
REACTORS = ROOT / 'reactors'
DECKS = {k: REACTORS / f'MSRE-OpenMC_{k}' for k in ('c0', 'c1', 'c2')}
C2 = DECKS['c2']
DECK_FILES = ('geometry.xml', 'materials.xml', 'plots.xml', 'settings.xml', 'tallies.xml')
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
HAVE_H5PY = importlib.util.find_spec('h5py') is not None
FULL = os.environ.get('MSRNOISE_MSRE_P1_FULL') == '1'
RUNS_ENV = 'MSRNOISE_MSRE_P1_RUNS'
#: The OpenMC data root (AGENTS.md, Environment Assumptions); the environment
#: hook points the probes below at another directory of that layout
#: (tests/test_path_probe.py: a root the running user cannot traverse).
OPENMC_DATA = Path(os.environ.get('MSRNOISE_MSRE_P1_OPENMC_DATA', '/opt/OpenMC_DATA'))
XS_VII1 = OPENMC_DATA / 'endfb-vii.1-hdf5' / 'cross_sections.xml'
XS_VII1_2 = OPENMC_DATA / 'endfb-vii.1-hdf5' / 'cross_sections2.xml'
XS_VIII0 = OPENMC_DATA / 'endfb-viii.0-hdf5' / 'cross_sections.xml'
#: Import-time probes (skipif conditions): False, never an error, when a
#: library is absent or unreadable (path_probe; CI run 39065150857).
HAVE_XS_VII1 = readable_file(XS_VII1)
HAVE_XS_LIBRARIES = HAVE_XS_VII1 and readable_file(XS_VII1_2) and readable_file(XS_VIII0)

needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='the openmc Python package is '
                                  'not importable (CI venv)')
needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P1_FULL=1: regenerate the volume '
                          'and baseline records, full-core stratified integration')


def _load_tool():
    spec = importlib.util.spec_from_file_location('_tfm_msre_p1_under_test', TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_tool()
#: V7 runs the tool's intake, which reads the tool's own library of record
#: (the same file as XS_VII1 unless MSRNOISE_MSRE_P1_OPENMC_DATA is set).
HAVE_XS_OF_RECORD = HAVE_XS_VII1 and readable_file(M.XS_OF_RECORD)
_XS_V7 = (str(XS_VII1) if XS_VII1 == M.XS_OF_RECORD
          else f'{XS_VII1}; the tool reads {M.XS_OF_RECORD}')


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (deck_record, exporter_identity): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\x00' + data).hexdigest()


# ------------------------------------------------------------------ records of record

_MARKER = Path('tfm_msre') / '2026-10-14' / 'p1-r1' / 'intake' / 'intake.json'


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs directory holding the P1 records: MSRNOISE_MSRE_P1_RUNS if
    set, else 00runs of this checkout or of the main worktree of a linked one
    (git rev-parse --git-common-dir, without any GIT_* variable)."""
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT / common).resolve().parent
                cands.append(main / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c / _MARKER):
            return c
    return None


@pytest.fixture(scope='module')
def runs() -> dict:
    base = _runs_root()
    if base is None:
        pytest.skip('the P1 records of record (00runs/tfm_msre/2026-10-14) are absent '
                    'or unreadable')
    d = {'base': base, 'p1r1': base / 'tfm_msre' / '2026-10-14' / 'p1-r1',
         'p1r2': base / 'tfm_msre' / '2026-10-14' / 'p1-r2' / 'volumes',
         'p0r2': base / 'tfm_msre' / '2026-10-13' / 'p0-r2',
         'build': base / 'tfm_c' / '2026-10-08' / 'p7b2-build' / 'build_record.json'}
    for k in ('p1r2', 'p0r2'):
        if not readable_dir(d[k]):
            pytest.skip(f'{d[k]} is absent or unreadable')
    return d


# ------------------------------------------------------------------ card values

# Card def. D2 (C2's doubles; C1 takes C2's at every shared position).
C2_R = [0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.485, 71.12, 73.66]
C2_Z = ([-25.0, -18.75, -12.5, -6.25, 0.0] + [170.027 * j / 20 for j in range(1, 20)]
        + [170.027, 176.27025, 182.5135, 188.75675, 195.0])
C1_R = [C2_R[i] for i in (0, 2, 4, 6, 8, 10, 11, 12)]
C1_Z = C2_Z[::2]
CORE_TOP, Z_B, R_CUT = 170.027, 6.349999999999994, 70.168
# addendum X1 (full sha256 of c2/c1 geometry and materials) and fact D1 (prefixes);
# git blob prefixes of X1/D1
CARD_SHA256 = {
    ('c2', 'geometry.xml'): 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
    ('c2', 'materials.xml'): 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
    ('c1', 'geometry.xml'): 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
    ('c1', 'materials.xml'): 'ef45aba3d6526d9cd4df7ab541079c3d8e1c539624e68ed05bbb91e9a090ef8f',
}
CARD_SHA256_PREFIX = {'plots.xml': '01bf0ff8', 'settings.xml': '46244e33',
                      'tallies.xml': 'c5253ec8', ('c0', 'geometry.xml'): 'dc817ac0',
                      ('c0', 'materials.xml'): '347ba619'}
CARD_BLOB_PREFIX = {('c2', 'geometry.xml'): 'd4b9b258590b', ('c2', 'materials.xml'): '38ebf450a337',
                    ('c1', 'geometry.xml'): 'd4b9b258590b', ('c1', 'materials.xml'): '5a7effcd0734',
                    ('c0', 'geometry.xml'): 'e036da811827', ('c0', 'materials.xml'): '0eaa60506dd4',
                    'plots.xml': '7ab555b9f1b2', 'settings.xml': 'cd0f790772a3',
                    'tallies.xml': '9ad47d569272'}
P0_PINS = {'corrections': '968e3ecee22a07a9', 'check': '24309dc4', 'dt_record': '5cc8d482'}
INTAKE_OF_RECORD = 'd5e3854b'                               # addendum Y1
P1R1_RECORD = {'volume_record.json': '15d49c361170bfc3', 'volumes.npz': 'cddb07b79c582e99'}
XS_PIN = '2789cb61'                                         # fact L1
BUILD_RECORD_PIN = '8356a9ce'                               # fact O1
X6 = (0.9907012, 0.0002877)                                 # addendum X6
X6_RATES = {'inactive': 11411.6, 'active': 5690.4}
FL5 = {'eps': 1e-10, 'lambda': 3.01, 'omega': 1.0, 'tau': 25.2, 'flag': 0.008}  # X10, (e)
TAU, NEAR = 1e-9, 1e-6                                       # addendum section 4
PHI_32 = 0.1292957219416082                                  # addendum Y9
T_BAND = (578546.0, 583143.4)                                # addendum (T)
PITCH, HALF = 5.08, 2.54
STATED_ORDER = 16          # I4 method E, H-X: Gauss nodes per interval, values of record at 2n = 32
SLOT_W, SLOT_D = 2.032, 0.508                                # Y4.5: half-slot 2.032 x 0.508 + quarter discs
ROD_R, GAS_R = 2.54, 2.3749                                  # Y4.6
PIPE_RHO = 3.01625                                           # CR4 / Y4.8
CENTRAL = {'rod 1': (5.08, 5.08), 'rod 2': (-5.08, -5.08), 'rod 3': (-5.08, 5.08),
           'basket': (5.08, -5.08)}                          # CR3, CR5 (Q18 default)
D_CENTRAL = math.hypot(5.08, 5.08)


# ------------------------------------------------------------------ closed forms

def lens_area(R: float, rho: float, d: float) -> float:
    """Area of disc(0, R) intersected with a disc of radius rho centred at
    distance d."""
    if R <= 0.0 or d >= R + rho:
        return 0.0
    if d <= abs(R - rho):
        return math.pi * min(R, rho) ** 2
    a1 = R * R * math.acos((d * d + R * R - rho * rho) / (2 * d * R))
    a2 = rho * rho * math.acos((d * d + rho * rho - R * R) / (2 * d * rho))
    k = 0.5 * math.sqrt((-d + R + rho) * (d + R - rho) * (d - R + rho) * (d + R + rho))
    return a1 + a2 - k


def _asqrt(x: float, R: float) -> float:
    """Antiderivative of sqrt(R^2 - x^2)."""
    x = max(-R, min(R, x))
    return 0.5 * (x * math.sqrt(max(R * R - x * x, 0.0)) + R * R * math.asin(x / R))


def box_disc_area(x0, x1, y0, y1, R) -> float:
    """Area of the box [x0, x1] x [y0, y1] inside the disc r < R about the
    origin, from piecewise antiderivatives (breakpoints where the circle
    meets y = y0, y = y1 and its tangencies)."""
    pts = {x0, x1, -R, R}
    for y in (y0, y1):
        if abs(y) < R:
            w = math.sqrt(R * R - y * y)
            pts |= {-w, w}
    pts = sorted(p for p in pts if x0 <= p <= x1)
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        m = 0.5 * (a + b)
        if b <= a or abs(m) >= R:
            continue
        s = math.sqrt(R * R - m * m)
        if min(y1, s) <= max(y0, -s):
            continue
        S = _asqrt(b, R) - _asqrt(a, R)
        top = S if s < y1 else y1 * (b - a)
        bot = -S if -s > y0 else y0 * (b - a)
        total += top - bot
    return total


def disc_box_area(cx, cy, r, x0, x1, y0, y1) -> float:
    """Area of the disc of radius r about (cx, cy) inside the box."""
    return box_disc_area(x0 - cx, x1 - cx, y0 - cy, y1 - cy, r)


def strip_disc_area(x0: float, half: float, R: float) -> float:
    """Area of the strip x > x0, |y| < half inside r < R when the circle
    crosses both horizontal edges to the right of x0: the integral of
    sqrt(R^2 - y^2) - x0 written as (R - x0) 2 half minus the small
    cancellation-free term y^2 / (sqrt(R^2 - y^2) + R) (adaptive quadrature),
    so no R^2-sized antiderivatives cancel."""
    assert math.sqrt(R * R - half * half) > x0
    small, _ = integrate.quad(lambda y: y * y / (math.sqrt(R * R - y * y) + R), 0.0, half,
                              epsabs=1e-15, epsrel=1e-13)
    return (R - x0) * 2 * half - 2 * small


def segment_area(dist: float, r: float) -> float:
    """Area of a disc of radius r beyond a chord at distance dist from its
    centre."""
    return r * r * math.acos(dist / r) - dist * math.sqrt(r * r - dist * dist)


def half_slot_area() -> float:
    """Y4.5: a 2.032 x 0.508 rectangle plus two quarter discs of radius 0.508."""
    return SLOT_W * SLOT_D + math.pi * SLOT_D ** 2 / 2


def top_slot_in_disc(X: float, Y: float, R: float) -> float:
    """Area of the deck's top half-slot of an element centred at (X, Y) (local
    y in [2.032, 2.54], half width 1.016 + sqrt(0.508^2 - (y - 2.54)^2))
    inside the global disc r < R, by adaptive quadrature over y of the
    clipped x-interval (scipy quad; the test author's reference)."""
    def length(y):
        w = 1.016 + math.sqrt(max(SLOT_D ** 2 - (y - HALF) ** 2, 0.0))
        yy = y + Y
        if abs(yy) >= R:
            return 0.0
        s = math.sqrt(R * R - yy * yy)
        lo, hi = max(-w, -s - X), min(w, s - X)
        return max(hi - lo, 0.0)
    val, err = integrate.quad(length, HALF - SLOT_D, HALF, epsabs=1e-14, epsrel=1e-13,
                              limit=400)
    assert err <= 1e-13
    return val


# ------------------------------------------------------------------ the test author's CSG

_RTOK = re.compile(r'\(|\)|\||~|[+-]?\d+')


def rpn(text: str) -> list:
    """OpenMC region text to reverse Polish notation (shunting-yard; '~'
    unary and tightest, juxtaposition intersection, '|' union loosest)."""
    toks, prev_end, seq = _RTOK.findall(text), False, []
    for t in toks:
        starts = t not in (')', '|')
        if prev_end and starts:
            seq.append('&')
        seq.append(t)
        prev_end = t == ')' or t[-1].isdigit()
    prec = {'~': 3, '&': 2, '|': 1}
    out, st = [], []
    for t in seq:
        if t[-1].isdigit():
            out.append(int(t))
        elif t == '~' or t == '(':
            st.append(t)
        elif t in ('&', '|'):
            while st and st[-1] != '(' and prec[st[-1]] >= prec[t]:
                out.append(st.pop())
            st.append(t)
        else:
            while st[-1] != '(':
                out.append(st.pop())
            st.pop()
    while st:
        out.append(st.pop())
    return out


def surf_f(s: tuple, x, y, z):
    typ, c = s
    if typ == 'x-plane':
        return x - c[0]
    if typ == 'y-plane':
        return y - c[0]
    if typ == 'z-plane':
        return np.full(np.shape(x), z - c[0])
    if typ == 'plane':
        return c[0] * x + c[1] * y + c[2] * z - c[3]
    if typ == 'z-cylinder':
        return (x - c[0]) ** 2 + (y - c[1]) ** 2 - c[2] ** 2
    if typ == 'sphere':
        return (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 - c[3] ** 2
    if typ == 'quadric':
        a, b, cc, d, e, f, g, h, j, k = c
        return (a * x * x + b * y * y + cc * z * z + d * x * y + e * y * z + f * x * z
                + g * x + h * y + j * z + k)
    raise ValueError(typ)


class Csg:
    """The test author's reading of a geometry.xml: surfaces, cells in file
    order per universe, lattices (rows top first). Cells contain a point by
    their region in RPN; the first cell of a universe in file order wins."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.surf = {int(s.get('id')): (s.get('type'), [float(v) for v in s.get('coeffs').split()])
                     for s in root.iter('surface')}
        self.cells, self.by_u = {}, {}
        for c in root.iter('cell'):
            cid = int(c.get('id'))
            mat = c.get('material')
            self.cells[cid] = {'u': int(c.get('universe', '0')),
                               'mat': None if mat is None else (-1 if mat == 'void' else int(mat)),
                               'fill': None if c.get('fill') is None else int(c.get('fill')),
                               'rpn': None if not c.get('region') else rpn(c.get('region'))}
            self.by_u.setdefault(self.cells[cid]['u'], []).append(cid)
        self.lat = {}
        for lat in root.iter('lattice'):
            self.lat[int(lat.get('id'))] = {
                'rows': [[int(u) for u in r.split()] for r in
                         (lat.findtext('universes') or '').strip().splitlines()],
                'pitch': [float(v) for v in lat.findtext('pitch').split()],
                'll': [float(v) for v in lat.findtext('lower_left').split()]}

    def region(self, prog, x, y, z):
        st = []
        for t in prog:
            if isinstance(t, int):
                f = surf_f(self.surf[abs(t)], x, y, z)
                st.append(f < 0 if t < 0 else f > 0)
            elif t == '~':
                st.append(~st.pop())
            else:
                b, a = st.pop(), st.pop()
                st.append(a & b if t == '&' else a | b)
        assert len(st) == 1
        return st[0]

    def material(self, u, x, y, z):
        out = np.full(len(x), -99, dtype=np.int64)
        todo = np.ones(len(x), dtype=bool)
        for cid in self.by_u[u]:
            if not todo.any():
                break
            c = self.cells[cid]
            m = todo.copy() if c['rpn'] is None else (self.region(c['rpn'], x, y, z) & todo)
            if not m.any():
                continue
            if c['mat'] is not None:
                out[m] = c['mat']
            else:
                assert c['fill'] not in self.lat
                out[m] = self.material(c['fill'], x[m], y[m], z)
            todo &= ~m
        return out

    def centre(self, lat_id, row, col):
        lat = self.lat[lat_id]
        ny = len(lat['rows'])
        return (lat['ll'][0] + (col + 0.5) * lat['pitch'][0],
                lat['ll'][1] + (ny - 1 - row + 0.5) * lat['pitch'][1])


@lru_cache(maxsize=None)
def deck_csg() -> Csg:
    return Csg(C2 / 'geometry.xml')


@lru_cache(maxsize=None)
def tool_csg():
    return M.parse_deck_csg(C2 / 'geometry.xml')


def stratified_areas(csg: Csg, u, X, Y, z, ring_edges, h, seed, r_cut=R_CUT):
    """Per (ring, material) areas of the element universe u centred at (X, Y)
    at height z: one uniformly placed point per h x h square of the element
    box (local coordinates), global r < r_cut only."""
    n = int(round(PITCH / h))
    rng = np.random.default_rng(seed)
    g = (np.arange(n) * h) - HALF
    xs, ys = np.meshgrid(g, g, indexing='ij')
    x = (xs.ravel() + rng.random(n * n) * h)
    y = (ys.ravel() + rng.random(n * n) * h)
    r = np.hypot(x + X, y + Y)
    keep = r < r_cut
    x, y, r = x[keep], y[keep], r[keep]
    mat = csg.material(u, x, y, z)
    assert not (mat == -99).any(), 'a point in no cell'
    ring = np.searchsorted(np.asarray(ring_edges), r, side='right') - 1
    out = {}
    for m in np.unique(mat):
        out[int(m)] = np.bincount(ring[mat == m], minlength=len(ring_edges) - 1) * h * h
    return out


# ------------------------------------------------------------------ synthetic XML

def write_geometry(path: Path, surfaces: dict, cells: list, lattices=()) -> Path:
    """surfaces {id: (type, coeffs)}, cells [{attr: value}] in file order,
    lattices [{'id', 'pitch', 'dimension', 'lower_left', 'rows', 'outer'}]."""
    root = ET.Element('geometry')
    for c in cells:
        ET.SubElement(root, 'cell', {k: str(v) for k, v in c.items()})
    for lat in lattices:
        e = ET.SubElement(root, 'lattice', {'id': str(lat['id'])})
        ET.SubElement(e, 'pitch').text = ' '.join(repr(float(v)) for v in lat['pitch'])
        if lat.get('outer') is not None:
            ET.SubElement(e, 'outer').text = str(lat['outer'])
        ET.SubElement(e, 'dimension').text = ' '.join(str(v) for v in lat['dimension'])
        ET.SubElement(e, 'lower_left').text = ' '.join(repr(float(v)) for v in lat['lower_left'])
        ET.SubElement(e, 'universes').text = '\n' + '\n'.join(
            ' '.join(str(u) for u in row) for row in lat['rows']) + '\n'
    for sid, (typ, coeffs) in surfaces.items():
        ET.SubElement(root, 'surface', {'id': str(sid), 'type': typ,
                                        'coeffs': ' '.join(repr(float(v)) for v in coeffs)})
    ET.ElementTree(root).write(path)
    return path


def circle_quadric(cx, cy, r):
    """The deck's form of a z-circle: x^2 + y^2 - 2 cx x - 2 cy y + (cx^2 + cy^2 - r^2)."""
    return ('quadric', [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -2 * cx, -2 * cy, 0.0,
                        cx * cx + cy * cy - r * r])


# ======================================================================== I1 provenance

def _tracked(deck: Path) -> bool:
    try:
        p = subprocess.run(['git', '-C', str(deck), 'ls-files', '--error-unmatch', 'geometry.xml'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def _card_sha(label, name):
    return (CARD_SHA256.get((label, name)) or CARD_SHA256_PREFIX.get((label, name))
            or CARD_SHA256_PREFIX[name])


def _card_blob(label, name):
    return CARD_BLOB_PREFIX.get((label, name)) or CARD_BLOB_PREFIX[name]


@pytest.mark.parametrize('label', ['c0', 'c1', 'c2'])
def test_i1_deck_pins_are_the_card_values_and_the_committed_bytes(label):
    """MI1: every pin of the tool is the committed file's sha256, which starts
    with (or equals) the card's X1/D1 value; deck_record passes on the deck."""
    deck = DECKS[label]
    for name in DECK_FILES:
        got = _sha256(deck / name)
        assert got.startswith(_card_sha(label, name)), (label, name)
        assert M.DECK_PINS[label][name] == got, (label, name)
    rec = M.deck_record(label, deck)
    assert rec['sha256_equal_pins'] and rec['blob_equal_pins'] and rec['extra_files'] == []
    assert rec['origin'] == ('unconfirmed; not offered under MPL-2.0 until confirmed '
                             '(owner, 2026-10-12)')
    if _tracked(deck):
        assert rec['git_ls_tree']['equal'] and rec['pass']


@pytest.mark.parametrize('label', ['c0', 'c1', 'c2'])
def test_i1_blob_ids_are_git_blob_ids(label):
    """MI2: blob_id is git's object id (header 'blob <len>' NUL), equal to
    git hash-object, to the card's prefixes and to the tool's pins."""
    deck = DECKS[label]
    for name in DECK_FILES:
        data = (deck / name).read_bytes()
        own = _git_blob(data)
        assert M.blob_id(deck / name) == own
        assert own.startswith(_card_blob(label, name))
        assert M.DECK_BLOBS[label][name] == own
        try:
            p = subprocess.run(['git', 'hash-object', '--no-filters', str(deck / name)],
                               capture_output=True, text=True, timeout=60, env=_clean_env())
        except OSError:
            continue
        if p.returncode == 0:
            assert p.stdout.strip() == own
    assert M.blob_id(DECKS['c2'] / 'geometry.xml') != hashlib.sha1(
        (DECKS['c2'] / 'geometry.xml').read_bytes()).hexdigest()


def _copy_deck(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for name in DECK_FILES:
        shutil.copyfile(src / name, dst / name)
    return dst


@pytest.mark.parametrize('name', DECK_FILES)
def test_i1_deck_record_refuses_one_changed_byte(tmp_path, monkeypatch, name):
    monkeypatch.setattr(M, '_git', lambda repo, *a: None)
    d = _copy_deck(C2, tmp_path / 'c2')
    assert M.deck_record('c2', d)['pass']
    data = bytearray((d / name).read_bytes())
    data[len(data) // 2] ^= 0x01
    (d / name).write_bytes(bytes(data))
    rec = M.deck_record('c2', d)
    assert not rec['pass'] and not rec['sha256_equal_pins'] and not rec['blob_equal_pins']


def test_i1_deck_record_refuses_extra_and_missing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(M, '_git', lambda repo, *a: None)
    d = _copy_deck(C2, tmp_path / 'c2')
    (d / 'extra.xml').write_text('<x/>')
    rec = M.deck_record('c2', d)
    assert rec['extra_files'] == ['extra.xml'] and not rec['pass']
    (d / 'extra.xml').unlink()
    (d / 'plots.xml').unlink()
    rec = M.deck_record('c2', d)
    assert rec['files']['plots.xml']['sha256'] is None and not rec['pass']
    with pytest.raises(ValueError):
        M.deck_record('c2', tmp_path / 'absent')


def test_i1_deck_record_compares_the_git_blobs(tmp_path, monkeypatch):
    """deck_record also requires HEAD's blob ids (git ls-tree) to equal the
    files' (a stand-in ls-tree listing; the files match the pins)."""
    d = _copy_deck(C2, tmp_path / 'c2')

    def fake_git(repo, *args, wrong=None):
        if args[0] == 'ls-tree':
            return '\n'.join(f'100644 blob {"0" * 40 if n == wrong else _git_blob((d / n).read_bytes())}'
                             f'\t{n}' for n in DECK_FILES)
        return 'f' * 40
    monkeypatch.setattr(M, '_git', fake_git)
    rec = M.deck_record('c2', d)
    assert rec['git_ls_tree']['equal'] and rec['pass']
    monkeypatch.setattr(M, '_git', lambda repo, *a: fake_git(repo, *a, wrong='tallies.xml'))
    rec = M.deck_record('c2', d)
    assert rec['sha256_equal_pins'] and not rec['git_ls_tree']['equal'] and not rec['pass']


def _pins_of(deck: Path) -> dict:
    return {n: _sha256(deck / n) for n in DECK_FILES}


def _p0_dir(tmp: Path, monkeypatch, corrections=None, check=None) -> Path:
    """A synthetic P0 c2 record directory, its pins patched into the tool."""
    p0 = tmp / 'p0'
    (p0 / 'check-c2-r2').mkdir(parents=True)
    corr = corrections if corrections is not None else {
        'variant': 'c2', 'c2': {'sha256': _pins_of(C2)}, 'c0': {'sha256': _pins_of(DECKS['c0'])}}
    (p0 / 'corrections.json').write_text(json.dumps(corr))
    chk = check if check is not None else {
        'variant': 'c2', 'c1_sha256': _pins_of(C2), 'verdicts': {'DK5': True},
        'DK5': {'pass': True, 'n_points': 200000, 'seed': 20261012,
                'a_c1_no_overlap_no_hole': {'pass': True, 'overlaps': [], 'holes': {}}}}
    (p0 / 'check-c2-r2' / 'check.json').write_text(json.dumps(chk))
    pins = dict(M.P0_RECORDS)
    pins['corrections'] = ('corrections.json', _sha256(p0 / 'corrections.json'))
    pins['check'] = ('check-c2-r2/check.json', _sha256(p0 / 'check-c2-r2' / 'check.json'))
    monkeypatch.setattr(M, 'P0_RECORDS', pins)
    return p0


def test_i1_provenance_reads_the_corrections_record(tmp_path, monkeypatch):
    p0 = _p0_dir(tmp_path, monkeypatch)
    rec = M.i1_provenance({'c2': C2, 'c0': DECKS['c0'], 'c1': DECKS['c1']}, p0)
    assert rec['p0_corrections_record']['equal'] and rec['p0_corrections_record']['variant'] == 'c2'
    assert rec['p0_corrections_record']['record_matches_decks']
    assert rec['of_record'] == 'c2' and rec['parent'] == 'c0' and rec['design_value_variant'] == 'c1'
    assert rec['generator']['commit'].startswith('87def00')
    assert set(rec['origin']) == {'c0', 'c1', 'c2'}
    assert rec['decks_sha256_before'] == {k: _pins_of(DECKS[k]) for k in ('c2', 'c0', 'c1')}
    if all(_tracked(DECKS[k]) for k in DECKS):
        assert rec['pass']
    for i, bad in enumerate(({'variant': 'c1', 'c2': {'sha256': _pins_of(C2)},
                              'c0': {'sha256': _pins_of(DECKS['c0'])}},
                             {'variant': 'c2', 'c2': {'sha256': _pins_of(DECKS['c1'])},
                              'c0': {'sha256': _pins_of(DECKS['c0'])}})):
        p0b = _p0_dir(tmp_path / f'bad{i}', monkeypatch, corrections=bad)
        assert not M.i1_provenance({'c2': C2, 'c0': DECKS['c0'], 'c1': DECKS['c1']}, p0b)['pass']
    # the pinned file changed after pinning
    (p0 / 'corrections.json').write_text(json.dumps({'variant': 'c2'}) + ' ')
    assert not M.i1_provenance({'c2': C2, 'c0': DECKS['c0'], 'c1': DECKS['c1']}, p0)['pass']


def _intake_harness(tmp_path, monkeypatch, modify=None, i2=None, i3=None):
    """cmd_intake on copies of the three decks with I2 and I3 stubbed; `modify`
    names a deck whose settings.xml the I3 stub changes mid-intake."""
    monkeypatch.setattr(M, '_git', lambda repo, *a: None)
    decks = {k: _copy_deck(DECKS[k], tmp_path / k) for k in ('c0', 'c1', 'c2')}
    p0 = _p0_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(M, 'i2_data', lambda *a, **k: dict(i2 or {'pass': True, 'stop': False}))

    def fake_i3(deck, c0, p0_dir):
        if modify:
            with open(decks[modify] / 'settings.xml', 'ab') as f:
                f.write(b'\n')
        return dict(i3 or {'pass': True, 'stop': False})
    monkeypatch.setattr(M, 'i3_geometry', fake_i3)
    out = tmp_path / 'out'
    rc = M.main(['intake', '--deck', str(decks['c2']), '--c0', str(decks['c0']), '--c1',
                 str(decks['c1']), '--p0-dir', str(p0), '--out-dir', str(out)])
    return rc, out


@pytest.mark.parametrize('modify', [None, 'c0', 'c1', 'c2'])
def test_i1_decks_unchanged_check_covers_all_three(tmp_path, monkeypatch, modify):
    """MI3: a change of c0, c1 or c2 during the intake fails I1 (exit 1)."""
    rc, out = _intake_harness(tmp_path, monkeypatch, modify=modify)
    rec = json.loads((out / 'intake.json').read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert rec['I1']['unchanged_during_intake'] is (modify is None)
    assert rec['I1']['pass'] is (modify is None) and man['pass'] is (modify is None)
    assert rc == (0 if modify is None else 1)


def test_i2_stop_makes_intake_exit_1(tmp_path, monkeypatch):
    """MI7 (command): an I2 miss fails the intake and is recorded as a stop."""
    rc, out = _intake_harness(tmp_path, monkeypatch, i2={'pass': False, 'stop': True})
    man = json.loads((out / 'manifest.json').read_text())
    assert rc == 1 and man['stops']['I2'] is True and man['verdicts']['I2'] is False
    rc3, out3 = _intake_harness(tmp_path / 'b', monkeypatch, i3={'pass': False, 'stop': True})
    man3 = json.loads((out3 / 'manifest.json').read_text())
    assert rc3 == 1 and man3['stops']['I3_salt'] is True


def test_intake_refuses_a_non_empty_out_dir_and_a_missing_deck(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'x').write_text('x')
    assert M.main(['intake', '--deck', str(C2), '--out-dir', str(out)]) == 2
    assert M.main(['intake', '--deck', str(tmp_path / 'nodeck'), '--c0', str(DECKS['c0']),
                   '--c1', str(DECKS['c1']), '--out-dir', str(tmp_path / 'o2')]) == 2


# ======================================================================== I2 data coverage

def test_i2_bracket():
    """MI4, MI5: the largest tabulated T <= t and the smallest >= t."""
    temps = [250, 294, 600, 900, 1200, 2500]
    b = M.bracket(temps, 922.039)
    assert (b['lower'], b['upper'], b['bracketed']) == (900, 1200, True)
    b = M.bracket(temps, 900.0)
    assert (b['lower'], b['upper'], b['bracketed']) == (900, 900, True)
    b = M.bracket(temps, 300.0)
    assert (b['lower'], b['upper']) == (294, 600)
    b = M.bracket(temps, 2600.0)
    assert (b['lower'], b['upper'], b['bracketed']) == (2500, None, False)
    b = M.bracket(temps, 200.0)
    assert (b['lower'], b['upper'], b['bracketed']) == (None, 250, False)


class _H5DS:
    def __init__(self, v):
        self.v = v

    def __getitem__(self, idx):
        return self.v


class _H5Group:
    def __init__(self, d):
        self.d = d

    def __contains__(self, k):
        return k in self.d

    def __getitem__(self, k):
        v = self.d[k]
        return _H5Group(v) if isinstance(v, dict) else _H5DS(v)

    def keys(self):
        return self.d.keys()


class _H5File(_H5Group):
    """A stand-in for h5py.File over the JSON files of the synthetic library
    (groups, scalar datasets and file attributes only), so that the coverage
    tests run without h5py (CI)."""

    def __init__(self, path, mode='r'):
        data = json.loads(Path(path).read_text())
        super().__init__(data['groups'])
        self.attrs = data['attrs']

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def fake_h5py(monkeypatch):
    mod = types.ModuleType('h5py')
    mod.File = _H5File
    monkeypatch.setitem(sys.modules, 'h5py', mod)
    return mod


def _write_library(base: Path, entries: dict, omit_files=()) -> Path:
    """A synthetic library (read through the h5py stand-in): entries
    {name: (type, [temperatures K])}, each with its kTs and, for nuclides,
    a 0 K elastic group."""
    base.mkdir(parents=True, exist_ok=True)
    root = ET.Element('cross_sections')
    for name, (typ, temps) in entries.items():
        ET.SubElement(root, 'library', {'materials': name, 'path': f'{name}.h5', 'type': typ})
        if name in omit_files:
            continue
        g = {'kTs': {f'{t}K': 8.617333262e-5 * t for t in temps}}
        if typ == 'neutron':
            g['energy'] = {'0K': [0.0, 1.0]}
        (base / f'{name}.h5').write_text(json.dumps({
            'groups': {name: g},
            'attrs': {'filetype': 'data_neutron' if typ == 'neutron' else 'data_thermal'}}))
    ET.ElementTree(root).write(base / 'cross_sections.xml')
    return base / 'cross_sections.xml'


def _write_materials(path: Path, mats: list) -> Path:
    """mats [(id, temperature, [nuclides], [sab])]."""
    root = ET.Element('materials')
    for mid, t, nucs, sabs in mats:
        m = ET.SubElement(root, 'material', {'id': str(mid), 'name': f'm{mid}', 'temperature': t})
        ET.SubElement(m, 'density', {'units': 'g/cm3', 'value': '1.0'})
        for n in nucs:
            ET.SubElement(m, 'nuclide', {'ao': '0.5', 'name': n})
        for s in sabs:
            ET.SubElement(m, 'sab', {'name': s})
    ET.ElementTree(root).write(path)
    return path


LIB_T = [250, 294, 600, 900, 1200, 2500]
SYN_LIB = {'Li7': ('neutron', LIB_T), 'U235': ('neutron', LIB_T), 'C0': ('neutron', LIB_T),
           'H1': ('neutron', LIB_T), 'c_Graphite': ('thermal', [296, 600, 800, 1000, 1200]),
           'c_H_in_H2O': ('thermal', [294, 350, 400])}
SYN_MATS = [(11, '922.039', ['Li7', 'U235'], []), (15, '922.039', ['C0'], ['c_Graphite']),
            (31, '300', ['H1'], ['c_H_in_H2O'])]


def test_i2_library_coverage_synthetic(tmp_path, fake_h5py):
    """MI5, MI6, MI8: complete library, a missing S(a,b) table, an index entry
    without its file, a material temperature above the tables."""
    mats_xml = _write_materials(tmp_path / 'materials.xml', SYN_MATS)
    mats = M._material_temperatures(ET.parse(mats_xml).getroot())
    cov = M.library_coverage(_write_library(tmp_path / 'ok', SYN_LIB), mats, hash_files=True)
    assert cov['complete'] and cov['nuclides']['present'] == 4 and cov['sab']['present'] == 2
    row = cov['brackets']['11']['names']['U235']
    assert (row['lower'], row['upper']) == (900, 1200)
    assert (cov['brackets']['15']['names']['c_Graphite']['lower'],
            cov['brackets']['15']['names']['c_Graphite']['upper']) == (800, 1000)
    assert (cov['brackets']['31']['names']['c_H_in_H2O']['lower'],
            cov['brackets']['31']['names']['c_H_in_H2O']['upper']) == (294, 350)
    assert cov['entries']['U235']['sha256'] == _sha256(tmp_path / 'ok' / 'U235.h5')
    # S(a,b) table absent from the index
    lib = {k: v for k, v in SYN_LIB.items() if k != 'c_Graphite'}
    cov = M.library_coverage(_write_library(tmp_path / 'nosab', lib), mats, hash_files=False)
    assert not cov['complete'] and cov['sab']['missing'] == ['c_Graphite']
    assert [15, 'c_Graphite'] in cov['unbracketed']
    # index entry whose file does not exist
    cov = M.library_coverage(_write_library(tmp_path / 'nofile', SYN_LIB, omit_files=('U235',)),
                             mats, hash_files=False)
    assert not cov['complete'] and cov['nuclides']['index_entry_without_file'] == ['U235']
    assert cov['entries']['U235']['in_index'] and not cov['entries']['U235']['present']
    # a temperature above every table
    hot = _write_materials(tmp_path / 'hot.xml', [(11, '3000', ['Li7'], [])])
    cov = M.library_coverage(tmp_path / 'ok' / 'cross_sections.xml',
                             M._material_temperatures(ET.parse(hot).getroot()), hash_files=False)
    assert not cov['complete'] and [11, 'Li7'] in cov['unbracketed']
    assert M.library_coverage(tmp_path / 'absent.xml', mats, hash_files=False) == {
        'path': str(tmp_path / 'absent.xml'), 'exists': False, 'complete': False}


def test_i2_data_pass_and_stop(tmp_path, monkeypatch, fake_h5py):
    """MI7: a miss in the library of record fails I2 and is a stop."""
    mats_xml = _write_materials(tmp_path / 'materials.xml', SYN_MATS)
    ok = _write_library(tmp_path / 'ok', SYN_LIB)
    monkeypatch.setattr(M.C, 'XS_SHA256', _sha256(ok))
    monkeypatch.setattr(M, 'EXPECTED_COUNTS', {'nuclides': 4, 'sab': 2})
    rec = M.i2_data(mats_xml, {M.XS_OF_RECORD_KEY: ok})
    assert rec['pass'] and not rec['stop'] and set(rec['data_files_sha256']) == {
        'Li7', 'U235', 'C0', 'H1', 'c_Graphite', 'c_H_in_H2O'}
    miss = _write_library(tmp_path / 'miss', {k: v for k, v in SYN_LIB.items() if k != 'U235'})
    monkeypatch.setattr(M.C, 'XS_SHA256', _sha256(miss))
    rec = M.i2_data(mats_xml, {M.XS_OF_RECORD_KEY: miss})
    assert not rec['pass'] and rec['stop']
    # complete but not the pinned index
    monkeypatch.setattr(M.C, 'XS_SHA256', '0' * 64)
    assert not M.i2_data(mats_xml, {M.XS_OF_RECORD_KEY: ok})['pass']
    # complete and pinned but not the expected counts
    monkeypatch.setattr(M.C, 'XS_SHA256', _sha256(ok))
    monkeypatch.setattr(M, 'EXPECTED_COUNTS', {'nuclides': 78, 'sab': 2})
    assert not M.i2_data(mats_xml, {M.XS_OF_RECORD_KEY: ok})['pass']


@needs_h5py
@pytest.mark.skipif(not HAVE_XS_LIBRARIES,
                    reason=f'{OPENMC_DATA}: the VII.1 and VIII.0 libraries are absent '
                           'or unreadable')
def test_i2_on_the_deck_and_the_libraries():
    """I2 on c2: VII.1 complete (78 of 78, 2 of 2, the card's brackets);
    VIII.0 and cross_sections2.xml lack C0 (fact L1)."""
    mats = M._material_temperatures(ET.parse(C2 / 'materials.xml').getroot())
    nuclides = sorted({n for m in mats.values() for n in m['nuclides']})
    assert len(nuclides) == 78
    cov = M.library_coverage(XS_VII1, mats, hash_files=False)
    assert cov['sha256'].startswith(XS_PIN) and cov['complete']
    assert (cov['nuclides']['present'], cov['nuclides']['of']) == (78, 78)
    assert (cov['sab']['present'], cov['sab']['of']) == (2, 2)
    for mid, m in cov['brackets'].items():
        for name, b in m['names'].items():
            kind = cov['entries'][name]['type']
            if m['temperature_K'] == 922.039:
                assert (b['lower'], b['upper']) == ((800, 1000) if kind == 'thermal'
                                                    else (900, 1200)), (mid, name)
            else:
                assert m['temperature_K'] == 300.0
                assert (b['lower'], b['upper']) == ((294, 350) if kind == 'thermal'
                                                    else (294, 600)), (mid, name)
    for path in (XS_VIII0, XS_VII1_2):
        cov = M.library_coverage(path, mats, hash_files=False)
        assert not cov['complete'] and 'C0' in cov['nuclides']['missing']


# ======================================================================== I3 geometry

C0_SALT = ('<materials>\n<material depletable="true" id="11" name="fuel" temperature="900">\n'
           '<density units="g/cm3" value="2.3275" />\n<nuclide ao="0.26" name="Li7" />\n'
           '<nuclide ao="0.11" name="Be9" />\n<nuclide ao="0.59" name="F19" />\n</material>\n'
           '<material id="15" name="graphite" temperature="900">\n<density units="g/cm3" '
           'value="1.86" />\n<nuclide ao="1.0" name="C0" />\n</material>\n</materials>\n')


def _salt_pair(tmp_path, c2_text):
    a, b = tmp_path / 'c2.xml', tmp_path / 'c0.xml'
    a.write_text(c2_text)
    b.write_text(C0_SALT)
    return M.salt_equal_c0(a, b)


def test_i3_salt_equal_c0_synthetic(tmp_path):
    """MI9-MI11: strings, the temperature, the child order."""
    ok = C0_SALT.replace('temperature="900">\n<density units="g/cm3" value="2.3275"',
                         'temperature="922.039">\n<density units="g/cm3" value="2.3275"')
    rec = _salt_pair(tmp_path, ok)
    assert rec['pass'] and rec['temperature_ok'] and rec['string_differences'] == []
    # equal doubles, different strings
    rec = _salt_pair(tmp_path, ok.replace('value="2.3275"', 'value="2.32750"'))
    assert not rec['pass'] and rec['max_rel_difference_parsed'] == 0.0
    rec = _salt_pair(tmp_path, ok.replace('ao="0.26"', 'ao="2.6e-1"'))
    assert not rec['pass']
    # the temperature must be 922.039 (c0's 900 kept, or another value)
    assert not _salt_pair(tmp_path, C0_SALT)['pass']
    assert not _salt_pair(tmp_path, ok.replace('922.039', '922.04'))['pass']
    # child order
    swapped = ok.replace('<nuclide ao="0.26" name="Li7" />\n<nuclide ao="0.11" name="Be9" />',
                         '<nuclide ao="0.11" name="Be9" />\n<nuclide ao="0.26" name="Li7" />')
    assert swapped != ok and not _salt_pair(tmp_path, swapped)['pass']
    # an extra child, an extra attribute, a changed fraction
    assert not _salt_pair(tmp_path, ok.replace('<nuclide ao="0.59" name="F19" />',
                                               '<nuclide ao="0.59" name="F19" />\n'
                                               '<nuclide ao="0.0" name="U234" />'))['pass']
    assert not _salt_pair(tmp_path, ok.replace('name="fuel"', 'name="fuel" volume="1"'))['pass']
    assert not _salt_pair(tmp_path, ok.replace('ao="0.59"', 'ao="0.58"'))['pass']


def test_i3_salt_on_the_decks():
    """c2's material 11 is c0's except temperature 922.039; c1's is not
    (CR1); c0 itself fails the temperature."""
    assert M.salt_equal_c0(C2 / 'materials.xml', DECKS['c0'] / 'materials.xml')['pass']
    assert not M.salt_equal_c0(DECKS['c1'] / 'materials.xml', DECKS['c0'] / 'materials.xml')['pass']
    assert not M.salt_equal_c0(DECKS['c0'] / 'materials.xml', DECKS['c0'] / 'materials.xml')['pass']


class _BB:
    def __init__(self, lo, hi):
        self.lower_left, self.upper_right = np.asarray(lo, float), np.asarray(hi, float)


class _Cell:
    def __init__(self, bb):
        self.region = None if bb is None else types.SimpleNamespace(bounding_box=_BB(*bb))


class _Geom:
    def __init__(self, bbs):
        self.cells = {cid: _Cell(bb) for cid, bb in bbs.items()}

    def get_all_cells(self):
        return self.cells


def _classify_deck(tmp_path, outer=10, basket_lattice=True):
    """A 3 x 3 lattice at pitch 5.08 about the origin: rod positions
    (5.08, 5.08), (-5.08, -5.08), (-5.08, 5.08), the basket position
    (5.08, -5.08), a standard element elsewhere, material 32 also at the
    centre (not the basket position); root salt cells 4276, 4278, 4320, 4321
    and an unknown 4400; universes 98 and 99 fill each other (no root reaches
    them)."""
    rows = [[20, 10, 20], [10, 50, 10], [20, 10, 30]] if basket_lattice else \
        [[20, 10, 20], [10, 10, 10], [20, 10, 30]]
    cells = [{'id': 4275, 'universe': 1340, 'fill': 1335}, {'id': 4276, 'universe': 1340, 'material': 11},
             {'id': 4277, 'universe': 1340, 'material': 26}, {'id': 4278, 'universe': 1340, 'material': 11},
             {'id': 4320, 'universe': 1340, 'material': 11}, {'id': 4321, 'universe': 1340, 'material': 11},
             {'id': 4400, 'universe': 1340, 'material': 11},
             {'id': 4274, 'universe': 1335, 'fill': 1334},
             {'id': 100, 'universe': 10, 'material': 11}, {'id': 101, 'universe': 10, 'material': 15},
             {'id': 200, 'universe': 20, 'fill': 21}, {'id': 201, 'universe': 20, 'fill': 22},
             {'id': 210, 'universe': 21, 'material': 11},
             {'id': 220, 'universe': 22, 'material': 18}, {'id': 221, 'universe': 22, 'material': 11},
             {'id': 300, 'universe': 30, 'fill': 31}, {'id': 301, 'universe': 30, 'fill': 32},
             {'id': 310, 'universe': 31, 'material': 32}, {'id': 311, 'universe': 31, 'material': 11},
             {'id': 320, 'universe': 32, 'material': 32}, {'id': 321, 'universe': 32, 'material': 11},
             {'id': 500, 'universe': 50, 'material': 32},
             {'id': 980, 'universe': 98, 'fill': 99},      # a cycle no root reaches
             {'id': 990, 'universe': 99, 'material': 11}, {'id': 991, 'universe': 99, 'fill': 98}]
    path = write_geometry(tmp_path / 'geometry.xml', {}, cells, [
        {'id': 1334, 'pitch': [5.08, 5.08], 'dimension': [3, 3], 'lower_left': [-7.62, -7.62],
         'rows': rows, 'outer': outer}])
    g = M._parse_geometry(path)
    full = ([-7.62, -7.62, 0.0], [7.62, 7.62, 170.027])
    low = ([-2.54, -2.54, -1e30], [2.54, 2.54, 6.35])
    high = ([-2.54, -2.54, 6.35], [2.54, 2.54, 170.027])
    bbs = {4275: full, 100: None, 101: None, 200: low, 201: high, 300: low, 301: high,
           500: None}
    return g, _Geom(bbs)


def test_i3_classify_synthetic():
    """MI12, MI13, MI17: an unknown root salt cell is unclassified; material 32
    is salt-bearing (the basket mixture at the basket position, unclassified
    elsewhere); a cell reached as an element and as the lattice's outer
    universe is lattice fuel; root classes; below the thimbles; unreferenced."""
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as d:
        g, geom = _classify_deck(Path(d))
        cls = M.classify_salt_cells(g, geom)['cells']
    want = {4276: 'gap', 4278: 'downcomer', 4320: 'upper head', 4321: 'lower head',
            4400: 'unclassified', 100: 'lattice fuel', 210: 'below thimbles', 221: 'lattice fuel',
            310: 'basket mixture', 311: 'lattice fuel', 320: 'basket mixture',
            321: 'lattice fuel', 500: 'unclassified', 990: 'unreferenced'}
    assert {cid: c['class'] for cid, c in cls.items()} == want
    assert cls[310]['material'] == 32 and cls[100]['n_paths'] == 4 + 1   # 4 elements + outer


def test_i3_classify_outer_universe_only_is_not_reachable_salt(tmp_path):
    """The outer universe alone (no element), parent inside the lattice:
    'unreachable (lattice outer)', never lattice fuel."""
    cells = [{'id': 4275, 'universe': 1340, 'fill': 1334},
             {'id': 100, 'universe': 10, 'material': 15}, {'id': 700, 'universe': 70, 'material': 11}]
    path = write_geometry(tmp_path / 'g.xml', {}, cells, [
        {'id': 1334, 'pitch': [5.08, 5.08], 'dimension': [1, 1], 'lower_left': [-2.54, -2.54],
         'rows': [[10]], 'outer': 70}])
    g = M._parse_geometry(path)
    inside = M.classify_salt_cells(g, _Geom({4275: ([-2.54, -2.54, 0], [2.54, 2.54, 1])}))
    assert inside['cells'][700]['class'] == 'unreachable (lattice outer)'
    outside = M.classify_salt_cells(g, _Geom({4275: ([-9, -9, 0], [9, 9, 1])}))
    assert outside['cells'][700]['class'] == 'unclassified'


def test_i3_two_root_universes_are_refused(tmp_path):
    cells = [{'id': 1, 'universe': 0, 'material': 11}, {'id': 2, 'universe': 5, 'material': 11}]
    g = M._parse_geometry(write_geometry(tmp_path / 'g.xml', {}, cells))
    with pytest.raises(ValueError, match='one root universe'):
        M.salt_paths(g)


@needs_openmc
def test_i3_radial_bound():
    """MI15: cylinders (and the deck's near-cylindrical quadrics) and z-tori
    bound r; intersections take the min, unions the max; anything else inf."""
    import openmc
    c5 = openmc.ZCylinder(r=5.0)
    c7 = openmc.ZCylinder(r=7.0)
    off = openmc.ZCylinder(x0=1.0, r=3.0)
    q = openmc.Quadric(a=1.0, b=1.0, k=-73.66 ** 2, e=-2.4492935982947064e-16)
    tor = openmc.ZTorus(a=64.8208, b=8.8392, c=8.8392)
    zp = openmc.ZPlane(z0=1.0)
    assert M.radial_bound(-c5) == 5.0 and M.radial_bound(+c5) == math.inf
    assert M.radial_bound(-c5 & -c7) == 5.0 and M.radial_bound(-c5 | -c7) == 7.0
    assert M.radial_bound(-off) == math.inf and M.radial_bound(-zp) == math.inf
    assert abs(M.radial_bound(-q) - 73.66) <= 1e-12 * 73.66
    assert M.radial_bound(-tor) == 64.8208 + 8.8392
    assert M.radial_bound(-zp & -c7 & +c5) == 7.0
    assert M.radial_bound(openmc.ZCylinder(r=2.0).__neg__() | -off) == math.inf
    quad_ell = openmc.Quadric(a=1.0, b=2.0, k=-4.0)
    assert M.radial_bound(-quad_ell) == math.inf


def _head_sphere(geometry: Path, sid: int) -> tuple:
    for s in ET.parse(geometry).getroot().iter('surface'):
        if s.get('id') == str(sid):
            c = [float(v) for v in s.get('coeffs').split()]
            assert s.get('type') == 'sphere'
            return c
    raise KeyError(sid)


def _run_i3(deck, p0_dir):
    return M.i3_geometry(deck, DECKS['c0'], p0_dir)


@pytest.fixture(scope='module')
def i3_c2(tmp_path_factory):
    if not HAVE_OPENMC:
        pytest.skip('openmc is not importable')
    tmp = tmp_path_factory.mktemp('i3')
    with pytest.MonkeyPatch.context() as mp:
        p0 = _p0_dir(tmp, mp)
        return _run_i3(C2, p0)


@needs_openmc
def test_i3_on_the_deck(i3_c2):
    """I3 on c2: counts (X5, X3), the lattice, every salt-bearing cell
    classified, the root classes, the basket cells (X4), the fuel extent from
    the test author's reading of the head spheres and the downcomer
    cylinder (MI14, MI15), the attainment probes, the salt."""
    rec = i3_c2
    root = ET.parse(C2 / 'geometry.xml').getroot()
    assert rec['counts'] == {'cells': 4317, 'surfaces': 16212, 'lattices': 1, 'materials': 14}
    assert rec['counts']['cells'] == len(root.findall('cell'))
    assert rec['lattice_ok'] and rec['lattice_positions_ok']
    assert rec['lattice'] == {'id': 1334, 'dimension': [29, 29], 'pitch': [5.08, 5.08],
                              'lower_left': [-73.66, -73.66], 'outer': 1}
    sc = rec['salt_cells']
    n_salt = sum(1 for c in root.findall('cell') if c.get('material') in ('11', '32'))
    assert sc['n'] == n_salt == 2943 and sc['unclassified'] == []
    assert set(sc['by_class']) == {'lattice fuel', 'gap', 'downcomer', 'upper head', 'lower head',
                                   'below thimbles', 'basket mixture'}
    assert sc['basket_cells'] == [2336, 2337, 2340, 2341]
    per = sc['per_cell']
    assert all(per[str(c)]['class'] == 'basket mixture' for c in (2336, 2337, 2340, 2341))
    assert {c: per[str(c)]['class'] for c in (4276, 4278, 4320, 4321)} == {
        4276: 'gap', 4278: 'downcomer', 4320: 'upper head', 4321: 'lower head'}
    assert per['1']['class'] == 'lattice fuel'          # universe 1: element and lattice outer
    lo = _head_sphere(C2 / 'geometry.xml', 56708)
    hi = _head_sphere(C2 / 'geometry.xml', 56722)
    ext = rec['fuel_extent']
    assert abs(ext['z_min'] - (lo[2] - lo[3])) <= 1e-9 and abs(ext['z_max'] - (hi[2] + hi[3])) <= 1e-9
    assert abs(ext['z_min'] + 24.9468) <= 1e-4 and abs(ext['z_max'] - 194.9738) <= 1e-4
    assert abs(ext['r_max'] - 73.66) <= 1e-12 * 73.66
    assert ext['attained'] and ext['inside_meshes'] == {'C2': True, 'C1': True} and ext['pass']
    assert {k: p['cell'] for k, p in ext['probes'].items()} == {'z_min': 4321, 'z_max': 4320,
                                                                 'r_max': 4278}
    assert rec['dk5_c2']['pass'] and rec['salt']['pass'] and rec['pass'] and not rec['stop']


DK5_BAD = {
    'variant c1': lambda c: dict(c, variant='c1'),
    'deck sha': lambda c: dict(c, c1_sha256=_pins_of(DECKS['c1'])),
    'overlaps': lambda c: dict(c, DK5=dict(c['DK5'], a_c1_no_overlap_no_hole={
        'pass': True, 'overlaps': [[1, 2]], 'holes': {}})),
    'dk5 failed': lambda c: dict(c, DK5=dict(c['DK5'], **{'pass': False})),
}


@needs_openmc
@pytest.mark.parametrize('case', ['variant c1', 'deck sha', 'overlaps', 'dk5 failed', 'pin'])
def test_i3_dk5_record_checks(tmp_path, monkeypatch, case):
    """MI16: the DK5 record counts only with its pin, variant c2, c2's deck
    sha256 and no overlap or hole."""
    base = {'variant': 'c2', 'c1_sha256': _pins_of(C2), 'verdicts': {'DK5': True},
            'DK5': {'pass': True, 'n_points': 200000, 'seed': 20261012,
                    'a_c1_no_overlap_no_hole': {'pass': True, 'overlaps': [], 'holes': {}}}}
    p0 = _p0_dir(tmp_path, monkeypatch, check=base if case == 'pin' else DK5_BAD[case](base))
    if case == 'pin':
        (p0 / 'check-c2-r2' / 'check.json').write_text(json.dumps(base, indent=1))
    rec = _run_i3(C2, p0)
    assert not rec['dk5_c2']['pass'] and not rec['pass']
    assert rec['fuel_extent']['pass'] and rec['salt']['pass']


@needs_openmc
def test_i3_fuel_extent_must_be_attained(tmp_path, monkeypatch):
    """MI18: a copy of c2 whose downcomer rim (73.0 < r < 73.66, first in file
    order) holds the can material: the outer bound 73.66 cm is not salt."""
    d = _copy_deck(C2, tmp_path / 'c2mod')
    text = (C2 / 'geometry.xml').read_text()
    line = next(ln for ln in text.splitlines() if 'id="4278"' in ln and ln.lstrip().startswith('<cell'))
    text = text.replace(line, '  <cell id="99000" material="26" region="-2 1 99001 -6" '
                        'universe="1340"/>\n' + line, 1)
    text = text.replace('</geometry>', '  <surface coeffs="0.0 0.0 73.0" id="99001" '
                        'type="z-cylinder"/>\n</geometry>', 1)
    (d / 'geometry.xml').write_text(text)
    p0 = _p0_dir(tmp_path, monkeypatch)
    rec = _run_i3(d, p0)
    ext = rec['fuel_extent']
    assert ext['probes']['r_max']['material'] == 26 and ext['probes']['r_max']['cell'] == 99000
    assert ext['attained'] is False and ext['pass'] is False and not rec['pass']
    assert abs(ext['r_max'] - 73.66) <= 1e-12 * 73.66


# ======================================================================== I4 method E: elements

BOX = PITCH * PITCH
EPS_NEAR = 1e-6                     # the near-end tangency offset of U17


def _element_universes(tmp: Path) -> dict:
    """Synthetic lattice-element universes (local coordinates, box
    [-2.54, 2.54]^2) of every curve type method E accepts."""
    s = {101: ('z-cylinder', [0.4, -0.3, 1.3]), 102: ('z-cylinder', [1.8, 0.7, 1.2]),
         103: ('z-cylinder', [-0.5, 0.2, 1.2]), 104: ('z-cylinder', [0.6, 0.2, 1.0]),
         105: circle_quadric(-1.016, HALF, SLOT_D), 106: circle_quadric(1.016, HALF, SLOT_D),
         107: ('x-plane', [-1.016]), 108: ('x-plane', [1.016]), 109: ('y-plane', [HALF - SLOT_D]),
         110: ('y-plane', [HALF + SLOT_D]), 111: circle_quadric(0.0, 0.0, 1.0),
         112: ('z-cylinder', [0.0, 0.0, 1.0]), 113: ('x-plane', [1.0 - EPS_NEAR]),
         114: ('plane', [1.0, 1.0, 0.0, 0.5])}
    c = [
        {'id': 1001, 'universe': 10, 'material': 11, 'region': '-101'},
        {'id': 1002, 'universe': 10, 'material': 15, 'region': '101'},
        {'id': 1101, 'universe': 11, 'material': 11, 'region': '-102'},
        {'id': 1102, 'universe': 11, 'material': 15, 'region': '102'},
        {'id': 1201, 'universe': 12, 'material': 11, 'region': '-103 -104'},
        {'id': 1202, 'universe': 12, 'material': 15, 'region': '103 | 104'},
        {'id': 1301, 'universe': 13, 'material': 11, 'region': '-105 | -106 | (107 -108 109 -110)'},
        {'id': 1302, 'universe': 13, 'material': 15, 'region': '105 106 (-107 | 108 | -109 | 110)'},
        {'id': 1401, 'universe': 14, 'material': 11, 'region': '-111'},     # overlaps 1402
        {'id': 1402, 'universe': 14, 'material': 15},
        {'id': 1411, 'universe': 41, 'material': 15},                     # 14 in reverse order
        {'id': 1412, 'universe': 41, 'material': 11, 'region': '-111'},
        {'id': 1501, 'universe': 15, 'material': 'void', 'region': '-112'},
        {'id': 1502, 'universe': 15, 'material': 15, 'region': '112'},
        {'id': 1601, 'universe': 16, 'material': 11},
        {'id': 1701, 'universe': 17, 'material': 11, 'region': '-112'},
        {'id': 1702, 'universe': 17, 'material': 15, 'region': '112 -113'},
        {'id': 1703, 'universe': 17, 'material': 16, 'region': '112 113'},
        {'id': 1801, 'universe': 18, 'material': 11, 'region': '-114'},
        {'id': 1802, 'universe': 18, 'material': 15, 'region': '114'},
    ]
    return M.parse_deck_csg(write_geometry(tmp / 'elements.xml', s, c))


def _box(X, Y):
    return X - HALF, X + HALF, Y - HALF, Y + HALF


def _annulus_box(X, Y, edges):
    """Box area per ring [edges[i], edges[i+1]) for an element at (X, Y)."""
    b = _box(X, Y)
    return np.diff([box_disc_area(*b, r) if r > 0 else 0.0 for r in edges])


def _element_cases():
    """(universe, X, Y, ring edges, {material: per-ring areas or a total})."""
    seg = segment_area
    near_seg = seg(1.0 - EPS_NEAR, 1.0)
    clipped = math.pi * 1.2 ** 2 - seg(HALF - 1.8, 1.2)
    std_x = -73.66 + 10.5 * PITCH                        # the deck's standard element row 14, col 10
    ring = [0.0, 14.0, 21.0, 28.0, 73.66]
    top21 = top_slot_in_disc(std_x, 0.0, 21.0)
    box_ring = _annulus_box(std_x, 0.0, ring)
    tri = (2 * HALF - 0.5) ** 2 / 2
    e = [0.0, 6.6, 73.66]
    in66 = box_disc_area(-HALF, HALF, 9.0 - HALF, 9.0 + HALF, 6.6)
    return {
        'disc inside': (10, 0.0, 0.0, [0.0, 73.66], {11: math.pi * 1.69, 15: BOX - math.pi * 1.69}),
        'disc cut by the box': (11, 0.0, 0.0, [0.0, 73.66], {11: clipped, 15: BOX - clipped}),
        'lens of two circles': (12, 0.0, 0.0, [0.0, 73.66],
                                {11: lens_area(1.2, 1.0, 1.1), 15: BOX - lens_area(1.2, 1.0, 1.1)}),
        'half-slot cut by a ring circle': (13, std_x, 0.0, ring, {
            11: [0.0, top21, half_slot_area() - top21, 0.0],
            15: [0.0, box_ring[1] - top21, box_ring[2] - half_slot_area() + top21, 0.0]}),
        'overlap: first cell in file order': (14, 0.0, 0.0, [0.0, 73.66],
                                              {11: math.pi, 15: BOX - math.pi}),
        'overlap: reversed order': (41, 0.0, 0.0, [0.0, 73.66], {15: BOX}),
        'void cell': (15, 0.0, 0.0, [0.0, 73.66], {-1: math.pi, 15: BOX - math.pi}),
        'inclined line': (18, 0.0, 0.0, [0.0, 73.66], {11: BOX - tri, 15: tri}),
        'ring circle across the horizontal box edges': (16, 0.0, 9.0, e, {11: [in66, BOX - in66]}),
        'near-end tangency': (17, 0.0, 0.0, [0.0, 73.66], {
            11: math.pi, 15: (1.0 - EPS_NEAR + HALF) * PITCH - (math.pi - near_seg),
            16: (HALF - 1.0 + EPS_NEAR) * PITCH - near_seg}),
        'element straddling R_CUT (x)': (16, 71.12, 0.0, C2_R, {
            11: [0.0] * 9 + [strip_disc_area(71.12 - HALF, HALF, R_CUT), 0.0, 0.0]}),
        'element straddling R_CUT (corner)': (16, 66.04, 20.32, C2_R, {
            11: [0.0] * 8 + [box_disc_area(*_box(66.04, 20.32), 63.0),
                             box_disc_area(*_box(66.04, 20.32), R_CUT)
                             - box_disc_area(*_box(66.04, 20.32), 63.0), 0.0, 0.0]}),
    }


@pytest.fixture(scope='module')
def element_csg(tmp_path_factory):
    return _element_universes(tmp_path_factory.mktemp('elements'))


@pytest.mark.parametrize('case', list(_element_cases()))
@pytest.mark.parametrize('order', [16, 32])
def test_method_e_element_closed_forms(element_csg, case, order):
    """ME1, ME2, ME7, ME8, ME9: method E on one element against the test
    author's closed forms (per ring where given), 1e-12 relative to the box
    area; materials absent from the reference have no area; the partition
    covers the box inside r < 70.168 cm."""
    u, X, Y, edges, want = _element_cases()[case]
    stats = {}
    got = M.element_areas(element_csg, u, X, Y, HALF, edges, 85.0, order, {}, {}, stats)
    tol = 1e-12 * BOX
    for m, ref in want.items():
        g = got.get(m, np.zeros(len(edges) - 1))
        if np.ndim(ref):
            assert np.max(np.abs(g - np.asarray(ref))) <= tol, (m, g, ref)
        else:
            assert abs(g.sum() - ref) <= tol, (m, g.sum(), ref)
    extra = {m: v.sum() for m, v in got.items() if m not in want and m != M.HOLE}
    assert all(v <= tol for v in extra.values()), extra
    assert got.get(M.HOLE, np.zeros(1)).sum() <= tol and stats.get('overlap_points', 0) >= 0
    total = sum(v.sum() for v in got.values())
    assert abs(total - box_disc_area(*_box(X, Y), R_CUT)) <= tol + 1e-12 * R_CUT ** 2


def test_closed_forms_are_the_cards():
    """The test author's closed forms reproduce the card's Y5 numbers."""
    assert abs(4 * half_slot_area() - 5.750487933111993) <= 1e-15
    lens = lens_area(7.0, ROD_R, D_CENTRAL)
    assert abs(D_CENTRAL - 7.184204896855323) <= 1e-15
    assert abs(lens - 8.437533865308996) <= 1e-13
    assert abs(math.pi * ROD_R ** 2 - lens - 11.830765298590915) <= 1e-13
    assert abs(3 * lens - 25.31260159592699) <= 1e-13
    assert abs(3 * (math.pi * ROD_R ** 2 - lens) - 35.49229589577274) <= 1e-13
    assert abs(3 * math.pi * ROD_R ** 2 - 60.80489749169973) <= 1e-13
    assert abs(math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP - 196431.0118106026) <= 1e-9
    assert abs(math.pi * (70.485 ** 2 - 70.168 ** 2) - 140.0741947871975) <= 1e-12
    assert abs(lens * CORE_TOP - 1434.6085705168925) <= 1e-10
    # box-disc closed form against an adaptive quadrature
    ref, _ = integrate.quad(lambda x: max(0.0, min(2.0, math.sqrt(max(9 - x * x, 0)))
                                          - max(-1.0, -math.sqrt(max(9 - x * x, 0)))),
                            -0.5, 3.5, points=[math.sqrt(5), math.sqrt(8), 3.0], epsabs=1e-14)
    assert abs(box_disc_area(-0.5, 3.5, -1.0, 2.0, 3.0) - ref) <= 1e-12


def test_method_e_tool_constants_are_the_test_authors():
    """The tool's closed-form table and constants against the test author's
    own values (b-E3, (B), (a'), the threshold, Q20, (T)) and the stated
    quadrature order n = 16 (REV-333ca49-01)."""
    assert M.GAUSS_N == STATED_ORDER
    cf = M.CLOSED_FORMS
    lens = lens_area(7.0, ROD_R, D_CENTRAL)
    assert abs(cf['standard_element']['A_11'] - 4 * half_slot_area()) <= 1e-15
    assert (cf['standard_element']['row'], cf['standard_element']['col'],
            cf['standard_element']['universe']) == (14, 10, 659)
    assert abs(cf['A_32_total'] - math.pi * ROD_R ** 2) <= 1e-13
    assert abs(cf['dA11_lo_minus_hi']['C2'][0] - 3 * lens) <= 1e-12
    assert abs(cf['dA11_lo_minus_hi']['C2'][1] - 3 * (math.pi * ROD_R ** 2 - lens)) <= 1e-12
    assert abs(cf['dA11_lo_minus_hi']['C1'][0] - 3 * math.pi * ROD_R ** 2) <= 1e-12
    assert set(cf['dA11_lo_minus_hi']['C2']) == {0, 1} and set(cf['dA11_lo_minus_hi']['C1']) == {0}
    assert abs(cf['basket_per_layer_area']['C2'][0] - lens) <= 1e-13
    assert abs(cf['basket_per_layer_area']['C1'][0] - math.pi * ROD_R ** 2) <= 1e-13
    assert abs(cf['basket_totals']['C2'][0] - lens * CORE_TOP) <= 1e-10
    assert abs(cf['basket_total'] - math.pi * ROD_R ** 2 * CORE_TOP) <= 1e-10
    assert M.Z_B == Z_B and M.R_CUT == R_CUT and M.CORE_TOP == CORE_TOP
    assert M.TAU == TAU and M.NEAR_TAU == NEAR and M.PHI_32 == PHI_32
    assert M.T_BAND == T_BAND
    assert abs(M.DOWNCOMER_EXACT - math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP) <= 1e-9
    assert M.ANNULI == ((4276, 11, 70.168, 70.485), (4277, 26, 70.485, 71.12),
                        (4278, 11, 71.12, 73.66))
    assert M.TOL == {'a': 1e-3, 'a_prime': 1e-9, 'b_E1': 1e-9, 'b_E2': 1e-10, 'b_E3': 1e-10,
                     'B': 1e-9, 'h2': 1e-10, 'h3': 5e-3, 'c': 1e-9}
    assert M.FL5 == {'eps': FL5['eps'], 'lambda_per_s': FL5['lambda'],
                     'omega_rad_s': FL5['omega'], 'tau_circ_s': FL5['tau'],
                     'flag_below': FL5['flag']}


def test_volumes_default_order_is_the_stated_order(tmp_path, monkeypatch):
    """REV-333ca49-01: ``volumes`` without ``--order`` runs method E and H-X
    at the stated order n = 16 (the record's values at 2n = 32); the command
    itself is replaced, so nothing is computed or written."""
    seen = []

    def fake(args):
        seen.append((args.method, args.order))
        return 0
    monkeypatch.setattr(M, 'cmd_volumes_exact', fake)
    assert M.main(['volumes', '--out-dir', str(tmp_path / 'unused')]) == 0
    assert seen == [('exact', STATED_ORDER)]
    assert not (tmp_path / 'unused').exists()


def _synthetic_core(tmp: Path) -> Path:
    """A 3 x 2 lattice (nx = 3, ny = 2) at pitch 5.08 with lower left (1, 3),
    not centred and not square, under cell 4275 -> universe 1335 -> cell 4274;
    each element one material 101-106 (row 0, the top row, holds 101-103)."""
    cells = [{'id': 4275, 'universe': 1340, 'fill': 1335, 'region': '-2 1 -3'},
             {'id': 4274, 'universe': 1335, 'fill': 1334}]
    for k in range(6):
        cells.append({'id': 7000 + k, 'universe': 700 + k, 'material': 101 + k})
    surf = {1: ('z-plane', [0.0]), 2: ('z-plane', [CORE_TOP]), 3: ('z-cylinder', [0.0, 0.0, R_CUT])}
    return write_geometry(tmp / 'core.xml', surf, cells, [
        {'id': 1334, 'pitch': [PITCH, PITCH], 'dimension': [3, 2], 'lower_left': [1.0, 3.0],
         'rows': [[700, 701, 702], [703, 704, 705]]}])


def test_method_e_core_areas_synthetic_lattice(tmp_path):
    """ME5, ME6: element centres ll + (i + 1/2) p with XML row 0 at the top
    (a non-centred 3 x 2 lattice, one material per element, per C2 ring
    against box-disc closed forms) and the root annuli: the gap and the
    downcomer are salt, the can is material 26 and holds no salt."""
    csg = M.parse_deck_csg(_synthetic_core(tmp_path))
    mesh = M.mesh_defs()['C2']
    res = M.core_areas(csg, mesh, 85.0, 16)
    for k in range(6):
        row, col = divmod(k, 3)
        X = 1.0 + (col + 0.5) * PITCH
        Y = 3.0 + (1 - row + 0.5) * PITCH
        want = _annulus_box(X, Y, C2_R)
        got = res['areas'][101 + k]
        assert np.max(np.abs(got - want)) <= 1e-12 * BOX, (k, got, want)
        assert res['per_element'][(row, col)]['universe'] == 700 + k
    ann = lambda a, b: math.pi * (b * b - a * a)      # noqa: E731
    a11, a26 = res['areas'][11], res['areas'][26]
    assert a11[9] == ann(70.168, 70.485) and a11[10] == 0.0 and a11[11] == ann(71.12, 73.66)
    assert a26[10] == ann(70.485, 71.12) and np.all(a26[:10] == 0) and a26[11] == 0
    assert np.all(a11[:9] == 0.0)


@pytest.fixture(scope='module')
def deck_elements():
    """The deck's lattice: universe and centre of the elements used below,
    from the test author's reading (row 0 the top row)."""
    csg = deck_csg()
    lat = csg.lat[1334]
    out = {}
    for name, (x, y) in CENTRAL.items():
        col = int(round((x + 73.66) / PITCH - 0.5))
        row = 28 - int(round((y + 73.66) / PITCH - 0.5))
        out[name] = (lat['rows'][row][col], *csg.centre(1334, row, col), row, col)
    out['standard'] = (lat['rows'][14][10], *csg.centre(1334, 14, 10), 14, 10)
    return out


def _elem(u, X, Y, z, edges=C2_R, n=16):
    return M.element_areas(tool_csg(), u, X, Y, HALF, edges, z, n, {}, {}, {})


def test_method_e_deck_standard_element(deck_elements):
    """b-E3: the standard element (row 14, col 10; universe 659 at (-20.32, 0))
    holds 4 half-slots of salt; ring 21 cm cuts its top and bottom slots
    (the right slot lies in ring 2, the left in ring 3): per ring against the
    test author's closed forms and quadrature."""
    u, X, Y, row, col = deck_elements['standard']
    assert u == 659 and abs(X + 20.32) <= 1e-12 and abs(Y) <= 1e-12
    for z in (3.0, 85.0):
        got = _elem(u, X, Y, z)
        top = top_slot_in_disc(X, Y, 21.0)
        salt = np.zeros(12)
        salt[2] = half_slot_area() + 2 * top
        salt[3] = 4 * half_slot_area() - salt[2]
        boxr = _annulus_box(X, Y, C2_R)
        assert np.max(np.abs(got[11] - salt)) <= 1e-12 * BOX
        assert np.max(np.abs(got[15] - (boxr - salt))) <= 1e-12 * BOX
        assert set(got) - {M.HOLE} == {11, 15}


@pytest.mark.parametrize('name', list(CENTRAL))
def test_method_e_deck_central_elements(deck_elements, name):
    """b-E3, (B): the rod positions are salt below z_b and hold the thimble
    gas (r < 2.3749) and INOR-8 (to 2.54 cm) above it; the basket position
    holds material 32 within 2.54 cm on both sides; ring 7 cm splits the
    discs by the lens area (card Y5)."""
    u, X, Y, row, col = deck_elements[name]
    assert abs(math.hypot(X, Y) - D_CENTRAL) <= 1e-12
    box7 = box_disc_area(*_box(X, Y), 7.0)
    lens_r = lens_area(7.0, ROD_R, D_CENTRAL)
    lens_g = lens_area(7.0, GAS_R, D_CENTRAL)
    tol = 1e-12 * BOX
    lo, hi = _elem(u, X, Y, 3.0), _elem(u, X, Y, 85.0)
    if name == 'basket':
        assert u == 729
        for got in (lo, hi):
            assert abs(got[32][0] - lens_r) <= tol
            assert abs(got[32][1] - (math.pi * ROD_R ** 2 - lens_r)) <= tol
            assert abs(got[11][0] - (box7 - lens_r)) <= tol
            assert abs(got[11].sum() - (BOX - math.pi * ROD_R ** 2)) <= tol
            assert set(got) - {M.HOLE} == {11, 32}
        return
    assert u in (606, 611, 724)
    assert abs(lo[11][0] - box7) <= tol and abs(lo[11].sum() - BOX) <= tol
    assert set(lo) - {M.HOLE} == {11}
    assert abs(hi[18][0] - lens_g) <= tol and abs(hi[18].sum() - math.pi * GAS_R ** 2) <= tol
    assert abs(hi[16][0] - (lens_r - lens_g)) <= tol
    assert abs(hi[16].sum() - math.pi * (ROD_R ** 2 - GAS_R ** 2)) <= tol
    assert abs(hi[11][0] - (box7 - lens_r)) <= tol
    d = lo[11] - hi[11]
    assert abs(d[0] - lens_r) <= tol and abs(d[1] - (math.pi * ROD_R ** 2 - lens_r)) <= tol


def _rcut_elements():
    """The deck's lattice elements whose box straddles r = 70.168 cm (by the
    test author's centres), three of them."""
    out = []
    for row in range(29):
        for col in range(29):
            X, Y = -73.66 + (col + 0.5) * PITCH, -73.66 + (28 - row + 0.5) * PITCH
            rmin = math.hypot(max(abs(X) - HALF, 0), max(abs(Y) - HALF, 0))
            rmax = math.hypot(abs(X) + HALF, abs(Y) + HALF)
            if rmin < R_CUT < rmax:
                out.append((row, col, X, Y))
    return [out[0], out[len(out) // 3], out[len(out) // 2]]


@pytest.mark.parametrize('row,col,X,Y', _rcut_elements())
def test_method_e_deck_elements_at_r_cut(row, col, X, Y):
    """ME7: the lattice is cut at r = 70.168 cm (cell 4275): every material
    of an element straddling it sums to the box inside that circle."""
    u = deck_csg().lat[1334]['rows'][row][col]
    got = _elem(u, X, Y, 85.0)
    total = sum(v.sum() for m, v in got.items())
    assert abs(total - box_disc_area(*_box(X, Y), R_CUT)) <= 1e-12 * R_CUT ** 2
    assert got.get(M.HOLE, np.zeros(1)).sum() <= 1e-12 * BOX


STRAT_ELEMENTS = ('rod 1', 'rod 2', 'rod 3', 'basket', 'standard')
STRAT_H, STRAT_SEEDS = 0.02, 16


def _strat_cases():
    rc = _rcut_elements()
    # an element cut by the 3.1992 cm circle about a central position (Y4.5)
    return [(name, None) for name in STRAT_ELEMENTS] + [('rcut', rc[0]), ('rcut', rc[2]),
                                                       ('ring', (14, 15)), ('ring', (13, 14))]


@pytest.mark.parametrize('z', [3.0, 85.0])
def test_method_e_against_stratified_point_integration(deck_elements, z):
    """Method E on the deck's elements against a stratified 2-D point
    integration with the test author's CSG locator (V2's setup on these
    elements: h = 0.02 cm, one uniform point per square, 16 seeds from
    20261014): per (C2 ring, material)
    |A_E - mean| <= max(5 s / sqrt(R), 1e-6 A_E); where A_E = 0 no point of
    that material lies in the ring."""
    csg = deck_csg()
    for kind, arg in _strat_cases():
        if kind in deck_elements:
            u, X, Y, row, col = deck_elements[kind]
        elif kind == 'rcut':
            row, col, X, Y = arg
            u = csg.lat[1334]['rows'][row][col]
        else:
            row, col = arg
            u = csg.lat[1334]['rows'][row][col]
            X, Y = csg.centre(1334, row, col)
        tool = _elem(u, X, Y, z)
        runs_ = [stratified_areas(csg, u, X, Y, z, C2_R, STRAT_H, 20261014 + s)
                 for s in range(STRAT_SEEDS)]
        mats = set(tool) | {m for r in runs_ for m in r}
        mats.discard(M.HOLE)
        for m in mats:
            A = tool.get(m, np.zeros(12))
            S = np.array([r.get(m, np.zeros(12)) for r in runs_])
            mean, sd = S.mean(axis=0), S.std(axis=0, ddof=1)
            for i in range(12):
                if A[i] == 0.0:
                    assert np.all(S[:, i] == 0.0), (kind, m, i)
                else:
                    tol = max(5 * sd[i] / math.sqrt(STRAT_SEEDS), 1e-6 * A[i])
                    assert abs(A[i] - mean[i]) <= tol, (kind, row, col, m, i, A[i], mean[i], sd[i])


@pytest.fixture(scope='module')
def c2_cross_section():
    """One full C2 cross-section of the deck by method E (S_hi, z = 85 cm,
    stated order 16): the product run on the whole lattice."""
    return M.core_areas(tool_csg(), M.mesh_defs()['C2'], 85.0, 16)


def test_method_e_full_cross_section(c2_cross_section, deck_elements):
    """(b-E1) and the deck's closed forms on one full cross-section: every
    ring's materials sum to its area within 1e-12; the basket's 32 area; the
    can ring is material 26 only, the downcomer ring salt only; no hole, no
    overlap; the standard element; one element per box inside r < 70.168."""
    res = c2_cross_section
    A = res['areas']
    ring = math.pi * np.diff(np.asarray(C2_R) ** 2)
    tot = sum(v for m, v in A.items())
    assert np.max(np.abs(tot - ring) / ring) <= 1e-12
    lens_r = lens_area(7.0, ROD_R, D_CENTRAL)
    assert abs(A[32][0] - lens_r) <= 1e-12 * BOX
    assert abs(A[32][1] - (math.pi * ROD_R ** 2 - lens_r)) <= 1e-12 * BOX
    assert np.all(A[32][2:] == 0)
    assert A[11][10] == 0.0 and A[26][10] == ring[10]
    assert abs(A[11][11] - ring[11]) <= 1e-12 * ring[11]
    assert all(v[11] == 0.0 for m, v in A.items() if m != 11)
    assert A.get(M.HOLE, np.zeros(12)).sum() <= 1e-10 and res['stats'].get('overlap_points', 0) == 0
    std = res['per_element'][(14, 10)]
    assert std['universe'] == 659 and abs(std['by_material'][11] - 4 * half_slot_area()) <= 1e-12
    n_inside = sum(1 for row in range(29) for col in range(29)
                   if math.hypot(max(abs(-73.66 + (col + 0.5) * PITCH) - HALF, 0),
                                 max(abs(-73.66 + (28 - row + 0.5) * PITCH) - HALF, 0)) < R_CUT)
    assert len(res['per_element']) == n_inside
    for name in CENTRAL:
        u, X, Y, row, col = deck_elements[name]
        assert res['per_element'][(row, col)]['universe'] == u


def test_method_e_full_cross_section_against_the_record(c2_cross_section, runs):
    """The record of record's S_hi areas (order 32) equal this order-16 run
    within 1e-12 relative per nonzero entry (b-E2 on the record's sum)."""
    rec = np.load(runs['p1r2'] / 'volumes.npz')
    mats = [int(m) for m in rec['C2_material_ids']]
    A = np.stack([c2_cross_section['areas'].get(m, np.zeros(12)) for m in mats], axis=1)
    ref = rec['C2_areas_S_hi']
    pos = ref > 0
    pos[:, mats.index(M.HOLE)] = False
    assert np.max(np.abs(A[pos] - ref[pos]) / ref[pos]) <= 1e-12
    assert np.all(A[~pos & (np.arange(len(mats)) != mats.index(M.HOLE))[None, :]] <= 1e-12)


# ---------------------------------------------------------------- exact_mesh (layers, meshes)

def _fake_core(calls):
    def fake(csg, mesh, z, n):
        calls.append((list(mesh['r_edges']), z, n))
        nr = len(mesh['r_edges']) - 1
        base = np.arange(1, nr + 1, dtype=float)
        a11 = base * (2.0 if z < Z_B else 1.0)
        return {'areas': {11: a11, 15: base * 10}, 'per_element': {}, 'stats': {}}
    return fake


@pytest.mark.parametrize('key', ['C2', 'C1'])
def test_exact_mesh_cross_sections_and_layers(monkeypatch, key):
    """ME3, ME4: exact_mesh evaluates the areas once below and once above
    z_b on the mesh's own ring edges (C1 is never C2 aggregated) and weights
    them with each core layer's lengths inside [0, z_b] and [z_b, 170.027];
    head layers get no core volume."""
    calls = []
    monkeypatch.setattr(M, 'core_areas', _fake_core(calls))
    monkeypatch.setattr(M, 'head_volumes', lambda csg, mesh, n: {
        'V': np.zeros(mesh['nr'] * mesh['nz']), 'by_head': {
            'lower': np.zeros(mesh['nr'] * mesh['nz']), 'upper': np.zeros(mesh['nr'] * mesh['nz'])}})
    mats = [11, 15, M.VOID, M.HOLE]
    res = M.exact_mesh(None, key, 8, mats)
    redges = C2_R if key == 'C2' else C1_R
    zedges = C2_Z if key == 'C2' else C1_Z
    assert [c[0] for c in calls] == [redges, redges] and all(c[2] == 8 for c in calls)
    zs = sorted(c[1] for c in calls)
    assert 0.0 < zs[0] < Z_B < zs[1] < CORE_TOP
    nr, nz = len(redges) - 1, len(zedges) - 1
    V = res['V_core'].reshape(nz, nr, len(mats))
    base = np.arange(1, nr + 1, dtype=float)
    for iz in range(nz):
        z0, z1 = zedges[iz], zedges[iz + 1]
        lo = max(0.0, min(z1, Z_B) - max(z0, 0.0))
        hi = max(0.0, min(z1, CORE_TOP) - max(z0, Z_B))
        want11 = base * 2.0 * lo + base * hi
        assert np.max(np.abs(V[iz, :, 0] - want11)) <= 1e-13 * max(1.0, want11.max()), iz
        assert np.max(np.abs(V[iz, :, 1] - base * 10 * (lo + hi))) <= 1e-12
        if z1 <= 0.0 or z0 >= CORE_TOP:
            assert np.all(V[iz] == 0.0)
    first = next(iz for iz in range(nz) if zedges[iz] == 0.0)
    assert abs(V[first, 0, 0] - (2.0 * Z_B + (zedges[first + 1] - Z_B))) <= 1e-13


def test_layer_overlaps():
    ov = M._layer_overlaps(C2_Z)
    assert ov.shape == (28, 2)
    assert ov[4, 0] == Z_B - 0.0 and abs(ov[4, 1] - (C2_Z[5] - Z_B)) <= 1e-15
    assert np.all(ov[5:24, 0] == 0) and np.all(ov[:4] == 0) and np.all(ov[24:] == 0)
    assert abs(ov[:, 0].sum() + ov[:, 1].sum() - CORE_TOP) <= 1e-12


# ======================================================================== I4 H-X: the heads

def _surface(sid: int):
    for s in ET.parse(C2 / 'geometry.xml').getroot().iter('surface'):
        if s.get('id') == str(sid):
            return s.get('type'), [float(v) for v in s.get('coeffs').split()]
    raise KeyError(sid)


def _cyl_radius(sid: int) -> float:
    typ, c = _surface(sid)
    if typ == 'z-cylinder':
        assert c[0] == 0.0 and c[1] == 0.0
        return c[2]
    assert typ == 'quadric' and c[0] == c[1] and all(abs(v) <= 1e-12 * c[0] for v in c[2:9])
    return math.sqrt(-c[9] / c[0])


@lru_cache(maxsize=None)
def head_shapes() -> dict:
    """The test author's reading of cells 4320/4321 (Y4.8): sphere inside the
    switch cylinder, z-torus outside it, the outer cylinder, the cap plane."""
    out = {}
    for which, sph, sw, tor, cyl in (('lower', 56708, 56709, 56712, 56707),
                                     ('upper', 56722, 56723, 56724, 56721)):
        ts, cs = _surface(sph)
        tt, ct = _surface(tor)
        assert ts == 'sphere' and tt == 'z-torus' and ct[4] == ct[5]
        out[which] = {'z0': cs[2], 'R': cs[3], 'tz0': ct[2], 'A': ct[3], 'B': ct[4], 'C': ct[5],
                      'r_sw': _cyl_radius(sw), 'r_out': _cyl_radius(cyl),
                      'cap': 0.0 if which == 'lower' else CORE_TOP}
    return out


def _boundary(g, which, r):
    """The salt boundary z(r): bottom of the lower head, top of the upper."""
    sgn = -1.0 if which == 'lower' else 1.0
    if r < g['r_sw']:
        return g['z0'] + sgn * math.sqrt(max(g['R'] ** 2 - r * r, 0.0))
    u = (r - g['A']) / g['C']
    return g['tz0'] + sgn * g['B'] * math.sqrt(max(1.0 - u * u, 0.0))


def _sphere_partial(R: float, s: float, a: float, b: float) -> float:
    """Integral of r (sqrt(R^2 - r^2) - s) dr over [a, b] (s > 0, the
    integrand >= 0 there) in closed form without cancellation: with
    v = sqrt(R^2 - r^2), r dr = -v dv and the integral is
    Phi(v_a) - Phi(v_b), Phi = v^3/3 - s v^2/2, written as
    (v_a - v_b) [3 s (alpha + beta) + 2 (alpha^2 + alpha beta + beta^2)] / 6,
    alpha = v_a - s, beta = v_b - s, each from (c^2 - r^2)/(v + s),
    c^2 = R^2 - s^2."""
    va, vb = math.sqrt((R - a) * (R + a)), math.sqrt((R - b) * (R + b))
    c2 = (R - s) * (R + s)
    al, be = (c2 - a * a) / (va + s), (c2 - b * b) / (vb + s)
    dv = (b - a) * (b + a) / (va + vb)
    return dv * (3 * s * (al + be) + 2 * (al * al + al * be + be * be)) / 6


def _height(g, which, s, r):
    """The salt height z(r) - lo (upper) or hi - z(r) (lower) written as
    v - s (sphere) or k w - s (torus) without cancellation."""
    if r < g['r_sw']:
        v = math.sqrt(max((g['R'] - r) * (g['R'] + r), 0.0))
        c2 = (g['R'] - s) * (g['R'] + s)
        return (c2 - r * r) / (v + s)
    u = r - g['A']
    k = g['B'] / g['C']
    w = math.sqrt(max((g['C'] - u) * (g['C'] + u), 0.0))
    return (k * k * w * w - s * s) / (k * w + s)


def _crossings(g, which, z):
    out = []
    dz = z - g['z0']
    if abs(dz) < g['R']:
        r = math.sqrt(g['R'] ** 2 - dz * dz)
        if r < g['r_sw']:
            out.append(r)
    t = (z - g['tz0']) / g['B']
    if abs(t) < 1.0:
        for r in (g['A'] + g['C'] * math.sqrt(1 - t * t), g['A'] - g['C'] * math.sqrt(1 - t * t)):
            if g['r_sw'] < r < g['r_out']:
                out.append(r)
    return out


def _theta(r):
    if r <= 0 or abs(r - D_CENTRAL) >= PIPE_RHO:
        return 0.0
    c = (r * r + D_CENTRAL ** 2 - PIPE_RHO ** 2) / (2 * r * D_CENTRAL)
    return 2.0 * math.acos(max(-1.0, min(1.0, c)))


def head_bin_closed_form(which, r1, r2, z1, z2) -> float:
    """Salt of a head in the bin [r1, r2) x [z1, z2), piecewise between the
    switch radius and the radii where the boundary crosses z1 and z2: full
    columns exactly ((b^2 - a^2)/2 times the height), partial columns on the
    sphere by the cancellation-free closed form, on the torus by an adaptive
    quadrature of the cancellation-free height; the upper head minus the
    three pipes, by lens areas where the column is full, by quadrature where
    the dome cuts it."""
    g = head_shapes()[which]
    lo_z, hi_z = (z1, min(z2, g['cap'])) if which == 'lower' else (max(z1, g['cap']), z2)
    if hi_z <= lo_z:
        return 0.0
    b_hi = min(r2, g['r_out'])
    if b_hi <= r1:
        return 0.0
    pts = {r1, b_hi}
    for x in [g['r_sw']] + _crossings(g, which, lo_z) + _crossings(g, which, hi_z):
        if r1 < x < b_hi:
            pts.add(x)
    if which == 'upper':
        for x in (D_CENTRAL - PIPE_RHO, D_CENTRAL + PIPE_RHO):
            if r1 < x < b_hi:
                pts.add(x)
    pts = sorted(pts)
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        mid = 0.5 * (a + b)
        zb = _boundary(g, which, mid)
        pipes = which == 'upper' and a < D_CENTRAL + PIPE_RHO and b > D_CENTRAL - PIPE_RHO
        full = (which == 'lower' and zb <= lo_z) or (which == 'upper' and zb >= hi_z)
        empty = (which == 'lower' and zb >= hi_z) or (which == 'upper' and zb <= lo_z)
        if empty:
            continue
        if full:
            h = hi_z - lo_z
            total += math.pi * h * (b - a) * (b + a)
            if pipes:
                total -= 3 * h * (lens_area(b, PIPE_RHO, D_CENTRAL) - lens_area(a, PIPE_RHO, D_CENTRAL))
            continue
        # partial: the boundary lies inside (lo_z, hi_z) on the whole piece
        if which == 'lower':
            s = (g['z0'] - hi_z) if mid < g['r_sw'] else (g['tz0'] - hi_z)
        else:
            s = (lo_z - g['z0']) if mid < g['r_sw'] else (lo_z - g['tz0'])
        if mid < g['r_sw']:
            total += 2 * math.pi * _sphere_partial(g['R'], s, a, b)
        else:
            pv, _ = integrate.quad(lambda r: r * _height(g, which, s, r), a, b,
                                   epsabs=1e-12, epsrel=1e-13, limit=200)
            total += 2 * math.pi * pv
        if pipes:
            pv, _ = integrate.quad(lambda r: _theta(r) * r * _height(g, which, s, r), a, b,
                                   epsabs=1e-12, epsrel=1e-13, limit=200)
            total -= 3 * pv
    return total


@lru_cache(maxsize=None)
def head_reference(key: str) -> np.ndarray:
    r, z = (C2_R, C2_Z) if key == 'C2' else (C1_R, C1_Z)
    nr, nz = len(r) - 1, len(z) - 1
    V = np.zeros(nr * nz)
    for iz in range(nz):
        for ir in range(nr):
            for which in ('lower', 'upper'):
                V[ir + nr * iz] += head_bin_closed_form(which, r[ir], r[ir + 1], z[iz], z[iz + 1])
    return V


def test_head_shapes_from_the_deck():
    """The tool's head geometry equals the test author's reading of the
    deck's surfaces (Y4.8); the pipe width is twice the half-angle."""
    csg = tool_csg()
    for which in ('lower', 'upper'):
        g, mine = M.head_geometry(csg, which), head_shapes()[which]
        assert g['sphere_z0'] == mine['z0'] and g['sphere_R'] == mine['R'] == 147.32
        assert (g['torus_z0'], g['torus_A'], g['torus_B'], g['torus_C']) == (
            mine['tz0'], mine['A'], mine['B'], mine['C'])
        assert abs(g['r_switch'] - mine['r_sw']) <= 1e-12 * mine['r_sw']
        assert abs(g['r_switch'] - 68.95829787234041) <= 1e-12
        assert abs(g['r_outer'] - 73.66) <= 1e-12 and g['z_cap'] == mine['cap']
        for r in (0.0, 20.0, 50.0, 68.0, 69.5, 72.0, 73.6):
            assert abs(M.head_z_boundary(g, r) - _boundary(mine, which, r)) <= 1e-12
    assert M.PIPES['rho'] == PIPE_RHO and M.PIPES['centers'] == ((5.08, 5.08), (-5.08, -5.08),
                                                                  (-5.08, 5.08))
    for r in np.linspace(D_CENTRAL - PIPE_RHO - 0.1, D_CENTRAL + PIPE_RHO + 0.1, 37):
        assert abs(M.pipe_theta(float(r)) - _theta(float(r))) <= 1e-14
    full, _ = integrate.quad(lambda r: _theta(r) * r, D_CENTRAL - PIPE_RHO, D_CENTRAL + PIPE_RHO,
                             epsabs=1e-13)
    assert abs(full - math.pi * PIPE_RHO ** 2) <= 1e-10


@pytest.mark.parametrize('key', ['C2', 'C1'])
@pytest.mark.parametrize('order', [16, 32])
def test_head_volumes_against_closed_forms(key, order):
    """MH1-MH3: H-X per head bin against the test author's solids of
    revolution within 1e-11 relative (exactly 0 where the closed form is 0;
    no head volume in the core layers)."""
    mesh = M.mesh_defs()[key]
    got = M.head_volumes(tool_csg(), mesh, order)['V']
    ref = head_reference(key)
    pos = ref > 0
    assert np.all(got[~pos] == 0.0)
    assert np.max(np.abs(got[pos] - ref[pos]) / ref[pos]) <= 1e-11
    nr = mesh['nr']
    z = np.asarray(mesh['z_edges'])
    core = [iz for iz in range(mesh['nz']) if z[iz] >= 0.0 and z[iz + 1] <= CORE_TOP]
    assert all(np.all(got[iz * nr:(iz + 1) * nr] == 0.0) for iz in core)


def test_method_e_stated_order_converges_on_the_deck(deck_elements):
    """REV-333ca49-01: the tool's own stated order n = GAUSS_N, against 2n,
    on the deck (about 1 s). (b-E2) on the elements of the stratified check
    (the three rod positions, the basket, the standard element, two R_CUT
    elements, two cut by a ring circle), both cross-sections: every area > 0
    at 2n agrees within the card's 1e-10 relative and none is nonzero at n
    only. (b-E3), (B) at n: the standard element's salt 5.750487933111993
    cm^2 within 1e-10 and the basket's lens per C2 ring within 1e-9. (h2) on
    the C2 and C1 head bins within 1e-10 (positive at n exactly where at
    2n), and the heads at n against the closed-form solids within 1e-11.
    Measured at n = 16: 5.4e-15, 6.2e-16, 1.9e-15, 1.2e-13 (C2), 8.7e-14;
    n = 8 fails (b-E2) at 1.2e-8 and (h2) at 2.1e-9, n = 3 by 9.4e-3."""
    n = M.GAUSS_N
    csg, lat = deck_csg(), deck_csg().lat[1334]
    elems = []
    for kind, arg in _strat_cases():
        if kind in deck_elements:
            u, X, Y, _, _ = deck_elements[kind]
        elif kind == 'rcut':
            _, _, X, Y = arg
            u = lat['rows'][arg[0]][arg[1]]
        else:
            u = lat['rows'][arg[0]][arg[1]]
            X, Y = csg.centre(1334, *arg)
        elems.append((kind, u, X, Y))
    assert len(elems) == 9
    judged = 0
    for kind, u, X, Y in elems:
        for z in (3.0, 85.0):
            lo, hi = _elem(u, X, Y, z, n=n), _elem(u, X, Y, z, n=2 * n)
            for m in (set(lo) | set(hi)) - {M.HOLE}:
                a, b = lo.get(m, np.zeros(12)), hi.get(m, np.zeros(12))
                pos = b > 0
                assert not np.any((a > 0) & ~pos), (kind, z, m, a, b)
                judged += int(pos.sum())
                if pos.any():
                    assert np.max(np.abs(a[pos] - b[pos]) / b[pos]) <= 1e-10, (kind, z, m, a, b)
    assert judged >= 2 * 9
    lens = lens_area(7.0, ROD_R, D_CENTRAL)
    for z in (3.0, 85.0):
        u, X, Y, _, _ = deck_elements['standard']
        salt = _elem(u, X, Y, z, n=n)[11].sum()
        assert abs(salt - 5.750487933111993) <= 1e-10 * 5.750487933111993
        u, X, Y, _, _ = deck_elements['basket']
        b32 = _elem(u, X, Y, z, n=n)[32]
        assert abs(b32[0] - lens) <= 1e-9 * lens and np.all(b32[2:] == 0.0)
        assert abs(b32[1] - (math.pi * ROD_R ** 2 - lens)) <= 1e-9 * (math.pi * ROD_R ** 2 - lens)
    for key in ('C2', 'C1'):
        mesh = M.mesh_defs()[key]
        v1 = M.head_volumes(tool_csg(), mesh, n)['V']
        v2 = M.head_volumes(tool_csg(), mesh, 2 * n)['V']
        pos = v2 > 0
        assert pos.sum() > 0 and np.array_equal(v1 > 0, pos)
        assert np.max(np.abs(v1[pos] - v2[pos]) / v2[pos]) <= 1e-10, key
        ref = head_reference(key)
        assert np.array_equal(ref > 0, pos)
        assert np.max(np.abs(v1[pos] - ref[pos]) / ref[pos]) <= 1e-11, key


def test_head_closed_forms_full_columns_and_totals():
    """The pipes in the full-height upper layers: V(ring) = h (ring area -
    3 x the pipe disc's share), by lens areas; head totals as Y6."""
    ref = head_reference('C2')
    h = C2_Z[25] - C2_Z[24]
    lens7 = lens_area(7.0, PIPE_RHO, D_CENTRAL)
    assert abs(ref[0 + 12 * 24] - h * (math.pi * 49 - 3 * lens7)) <= 1e-9
    assert abs(ref[1 + 12 * 24] - h * (math.pi * (196 - 49) - 3 * (math.pi * PIPE_RHO ** 2 - lens7))) <= 1e-9
    assert abs(ref[0 + 12 * 3] - math.pi * 49 * 6.25) <= 1e-9          # lower head, full column
    lower = sum(head_bin_closed_form('lower', C2_R[i], C2_R[i + 1], C2_Z[k], C2_Z[k + 1])
                for i in range(12) for k in range(4))
    upper = sum(head_bin_closed_form('upper', C2_R[i], C2_R[i + 1], C2_Z[k], C2_Z[k + 1])
                for i in range(12) for k in range(24, 28))
    assert abs(lower - 258979.1557) <= 5e-10 * lower and abs(upper - 256856.4617) <= 5e-10 * upper
    assert abs(ref.sum() - lower - upper) <= 1e-9 * ref.sum()
    assert abs(head_reference('C1').sum() - ref.sum()) <= 1e-9 * ref.sum()


@needs_openmc
def test_h1_on_the_deck():
    """(h1): the boundary by bisection with openmc.Geometry.find equals the
    formulas within 1e-9 cm, the pipes exclude salt at 0.9 rho, not at 1.1."""
    rec = M.h1_checks(C2 / 'geometry.xml', C2 / 'materials.xml', tool_csg())
    assert rec['pass'] and rec['pipes_pass'] and rec['max_abs_diff_cm'] <= 1e-9
    assert len(rec['points']) == 2 * 2 * 22 and len(rec['pipes']) == 9
    assert all(p['bracket_ok'] for p in rec['points'])
    for p in rec['points']:
        assert abs(p['z_formula'] - _boundary(head_shapes()[p['head']], p['head'], p['r'])) <= 1e-12


# ======================================================================== I4 precondition (P)

TILT_DECK = 1.2246467991473532e-16


def _p_deck(tmp: Path, variant: str = 'base') -> Path:
    """A minimal core of the deck's shape: root cells 4275-4279 between the
    z-planes 1, 2 and the z-cylinders 3-7, the heads 4320/4321 outside the
    slab (4321 under an inclined plane z < -t y), a 2 x 2 lattice of the
    universes 606, 611, 724, 729, each split at z_b by its own z-plane and
    holding x-/y-planes, a C = 0 plane, quadric and z-cylinder circles."""
    tilt = {'tilted head': 1e-13, 'inclined head': 1e-6}.get(variant, TILT_DECK)
    s = {1: ('z-plane', [0.0]), 2: ('z-plane', [CORE_TOP]), 3: ('z-cylinder', [0, 0, 70.168]),
         4: ('z-cylinder', [0, 0, 70.485]), 5: ('z-cylinder', [0, 0, 71.12]),
         6: ('z-cylinder', [0, 0, 73.66]), 7: ('z-cylinder', [0, 0, 76.2]),
         8: ('z-cylinder', [0, 0, 71.0]),
         20: ('plane', [0.0, -tilt, -1.0, 0.0]), 21: ('z-plane', [-24.9468]),
         22: ('z-plane', [194.9738]),
         301: ('z-plane', [Z_B]), 302: ('z-plane', [Z_B]), 303: ('z-plane', [Z_B]),
         304: ('z-plane', [Z_B]), 310: circle_quadric(0.0, 0.0, 1.0),
         311: ('z-cylinder', [0.0, 0.0, 2.0]), 312: ('x-plane', [0.5]), 313: ('y-plane', [-0.5]),
         314: ('plane', [1.0, 1.0, 0.0, 0.3]),
         401: ('sphere', [0.0, 0.0, 3.0, 1.0]), 402: ('plane', [0.0, 0.1, 1.0, 2.0]),
         403: ('z-plane', [10.0]), 404: ('quadric', [1.0, 2.0, 0, 0, 0, 0, 0, 0, 0, -1.0]),
         405: ('z-cylinder', [3.0, 0.0, 5.0])}
    root = [{'id': 4275, 'universe': 1340, 'fill': 1335, 'region': '-2 1 -3'},
            {'id': 4276, 'universe': 1340, 'material': 11, 'region': '-2 1 3 -4'},
            {'id': 4277, 'universe': 1340, 'material': 26,
             'region': '-2 1 8 -5' if variant == 'core surface' else '-2 1 4 -5'},
            {'id': 4278, 'universe': 1340, 'material': 11, 'region': '-2 1 5 -6'},
            {'id': 4279, 'universe': 1340, 'material': 27, 'region': '-2 1 6 -7'},
            {'id': 4320, 'universe': 1340, 'material': 11, 'region': '2 -22 -6'},
            {'id': 4321, 'universe': 1340, 'material': 11, 'region': '20 21 -6'},
            {'id': 4322, 'universe': 1340, 'material': 27, 'region': '7 | -21 | 22'}]
    if variant == 'second root cell':
        root.append({'id': 4400, 'universe': 1340, 'material': 11, 'region': '-2 1 -3'})
    if variant == 'off-axis root cell':
        root.append({'id': 4401, 'universe': 1340, 'material': 11, 'region': '-2 1 -405'})
    cells = root + [{'id': 4274, 'universe': 1335, 'fill': 1334}]
    for u, zs in ((606, 301), (611, 302), (724, 303), (729, 304)):
        if variant == 'z_b missing in 611' and u == 611:
            cells += [{'id': u * 10 + 1, 'universe': u, 'material': 18, 'region': '-310'},
                      {'id': u * 10 + 2, 'universe': u, 'material': 16, 'region': '-311 310'}]
        else:
            cells += [{'id': u * 10 + 1, 'universe': u, 'material': 18, 'region': f'-{zs} -310'},
                      {'id': u * 10 + 2, 'universe': u, 'material': 16,
                       'region': f'{zs} -311 310'}]
        cells += [{'id': u * 10 + 3, 'universe': u, 'material': 11,
                   'region': '(311 | -310) (312 | 313 | 314)'},
                  {'id': u * 10 + 4, 'universe': u, 'material': 15,
                   'region': '(311 | -310) -312 -313 -314'}]
    extra = {'sphere': (611, '-401'), 'inclined plane': (724, '-402'),
             'second z-plane': (606, '-403'), 'ellipse': (606, '-404')}
    if variant in extra:
        u, reg = extra[variant]
        cells.insert(len(cells) - 4 * (1 + (729, 724, 611, 606).index(u)) + 0,
                     {'id': 99000 + u, 'universe': u, 'material': 21, 'region': reg})
    if variant == 'rotation':
        cells[-1]['rotation'] = '0 0 30'
    if variant == 'translation':
        cells[-2]['translation'] = '0.1 0 0'
    return write_geometry(tmp / f'p_{variant.replace(" ", "_")}.xml', s, cells, [
        {'id': 1334, 'pitch': [PITCH, PITCH], 'dimension': [2, 2], 'lower_left': [-PITCH, -PITCH],
         'rows': [[606, 611], [724, 729]]}])


_NO_INTAKE = {'I3': {'salt_cells': {'per_cell': {}}}}


def test_precondition_synthetic_base(tmp_path):
    """The deck-shaped synthetic core passes (P1)-(P3): only z_b in the four
    universes, the root cells 4275-4278 over surfaces 1-6 meet the slab, the
    tilt sliver (2/3) t 73.66^3."""
    pre = M.precondition(M.parse_deck_csg(_p_deck(tmp_path)), _NO_INTAKE)
    assert pre['P1']['pass'] and pre['P2']['pass'] and pre['P3']['pass'] and pre['pass']
    assert pre['P1']['z_planes'] == {repr(Z_B): [606, 611, 724, 729]}
    assert pre['P2']['root_cells_meeting_slab'] == [4275, 4276, 4277, 4278]
    assert abs(pre['P2']['tilt_sliver_bound_cm3'] - 2 / 3 * TILT_DECK * 73.66 ** 3) <= 1e-25


@pytest.mark.parametrize('variant,part', [
    ('sphere', 'P1'), ('inclined plane', 'P1'), ('second z-plane', 'P1'), ('ellipse', 'P1'),
    ('z_b missing in 611', 'P1'),
    ('rotation', 'P1'), ('translation', 'P1'), ('second root cell', 'P2'),
    ('off-axis root cell', 'P2'), ('tilted head', 'P2'), ('inclined head', 'P2'),
    ('core surface', 'P2')])
def test_precondition_synthetic_refusals(tmp_path, variant, part):
    """MP1-MP3: a sphere, an inclined plane, a second z-plane, a non-circular
    quadric, a rotation or a translation under the lattice fails (P1) (the
    z-planes listed); a second root cell meeting the slab (or one whose extent
    there is not exact), a head plane read as z = 0 whose sliver exceeds
    1e-9 cm^3 (tilt 1e-13), a head plane too inclined to be read as z = 0
    (tilt 1e-6: the head meets the slab), or a core root cell on another
    surface fails (P2)."""
    pre = M.precondition(M.parse_deck_csg(_p_deck(tmp_path, variant)), _NO_INTAKE)
    assert not pre[part]['pass'] and not pre['pass']
    other = {'P1': 'P2', 'P2': 'P1'}[part]
    assert pre[other]['pass']
    if variant == 'second z-plane':
        assert set(pre['P1']['z_planes']) == {repr(Z_B), repr(10.0)}
    if variant == 'tilted head':
        assert pre['P2']['tilt_sliver_bound_cm3'] == pytest.approx(2 / 3 * 1e-13 * 73.66 ** 3,
                                                                   rel=1e-14)
        assert pre['P2']['root_cells_meeting_slab'] == [4275, 4276, 4277, 4278]
    if variant == 'inclined head':
        assert 4321 in pre['P2']['root_cells_meeting_slab']
    if variant in ('sphere', 'inclined plane', 'ellipse'):
        assert pre['P1']['n_unsupported'] == 1
    if variant in ('rotation', 'translation'):
        assert len(pre['P1']['cells_with_rotation_or_translation']) == 1
    if variant == 'second root cell':
        assert 4400 in pre['P2']['root_cells_meeting_slab']


def test_precondition_p3_classes(tmp_path):
    """(P3): salt classes only in their regions; an unclassified cell or a
    class under another root cell fails."""
    csg = M.parse_deck_csg(_p_deck(tmp_path))
    ok = {'1': {'class': 'lattice fuel', 'root_cells': [4275]},
          '2': {'class': 'gap', 'root_cells': [4276]}, '3': {'class': 'downcomer', 'root_cells': [4278]},
          '4': {'class': 'upper head', 'root_cells': [4320]},
          '5': {'class': 'lower head', 'root_cells': [4321]},
          '6': {'class': 'basket mixture', 'root_cells': [4275]},
          '7': {'class': 'below thimbles', 'root_cells': [4275]}}
    assert M.precondition(csg, {'I3': {'salt_cells': {'per_cell': ok}}})['P3']['pass']
    for bad in ({'9': {'class': 'gap', 'root_cells': [4278]}},
                {'9': {'class': 'unclassified', 'root_cells': [4275]}},
                {'9': {'class': 'lattice fuel', 'root_cells': [4320]}}):
        pre = M.precondition(csg, {'I3': {'salt_cells': {'per_cell': dict(ok, **bad)}}})
        assert not pre['P3']['pass'] and not pre['pass'] and list(pre['P3']['violations']) == ['9']


def test_precondition_on_the_deck():
    """(P1), (P2) on c2 (Y4): only z_b = 6.349999999999994 cm, in 606, 611,
    724 and 729; 1334 universes; every surface z-invariant; root cells
    4275-4278 over surfaces 1-6; the lower head's tilt sliver from the test
    author's reading of plane 56706."""
    pre = M.precondition(tool_csg(), _NO_INTAKE)
    assert pre['P1']['pass'] and pre['P2']['pass']
    assert pre['P1']['z_planes'] == {repr(Z_B): [606, 611, 724, 729]}
    assert pre['P1']['universes_reached'] == 1334
    assert pre['P1']['surface_types'] == {'plane': 8976, 'quadric': 4520, 'x-plane': 1320,
                                          'y-plane': 1320, 'z-plane': 8}
    typ, c = _surface(56706)
    assert typ == 'plane' and c[0] == 0.0 and c[2] == -1.0 and c[3] == 0.0
    tilt = abs(c[1]) / abs(c[2])
    assert pre['P2']['tilt_sliver_bound_cm3'] == pytest.approx(2 / 3 * tilt * 73.66 ** 3, rel=1e-14)
    assert pre['P2']['tilt_sliver_bound_cm3'] < 1e-9 / 30


# ======================================================================== I4 the command (synthetic method-E result)

def _deck_mats() -> list:
    return sorted(int(m.get('id')) for m in ET.parse(C2 / 'materials.xml').getroot().findall(
        'material')) + [M.VOID, M.HOLE]


def _grid(key):
    r, z = (C2_R, C2_Z) if key == 'C2' else (C1_R, C1_Z)
    nr, nz = len(r) - 1, len(z) - 1
    bv = np.array([math.pi * (r[i + 1] ** 2 - r[i] ** 2) * (z[k + 1] - z[k])
                   for k in range(nz) for i in range(nr)])
    return r, z, nr, nz, bv


def _core_layers(key):
    _, z, _, nz, _ = _grid(key)
    return [k for k in range(nz) if z[k] >= 0.0 and z[k + 1] <= CORE_TOP]


SALT_FRAC = 0.2187


def exact_design(key: str) -> dict:
    """A method-E/H-X result built by the test author that passes every
    check of section 3.5: per ring salt SALT_FRAC of the ring, the basket
    disc split by the lens area, the rod discs (gas, 18) salt below z_b,
    graphite the rest, the can ring material 26, the downcomer ring salt;
    the heads the test author's closed forms; C1 consistent with C2."""
    r, z, nr, nz, bv = _grid(key)
    mats = _deck_mats()
    j = {m: mats.index(m) for m in mats}
    ring = np.array([math.pi * (r[i + 1] ** 2 - r[i] ** 2) for i in range(nr)])
    lens, disc = lens_area(7.0, ROD_R, D_CENTRAL), math.pi * ROD_R ** 2
    a32, da = np.zeros(nr), np.zeros(nr)
    if key == 'C2':
        a32[:2], da[:2] = (lens, disc - lens), (3 * lens, 3 * (disc - lens))
    else:
        a32[0], da[0] = disc, 3 * disc
    hi = np.zeros((nr, len(mats)))
    for i in range(nr - 2):
        hi[i, j[11]], hi[i, j[32]], hi[i, j[18]] = SALT_FRAC * ring[i], a32[i], da[i]
        hi[i, j[15]] = ring[i] - hi[i].sum()
    hi[nr - 2, j[26]], hi[nr - 1, j[11]] = ring[nr - 2], ring[nr - 1]
    lo = hi.copy()
    lo[:, j[11]] += da
    lo[:, j[18]] -= da
    lo_len = np.array([max(0.0, min(z[k + 1], Z_B) - max(z[k], 0.0)) for k in range(nz)])
    hi_len = np.array([max(0.0, min(z[k + 1], CORE_TOP) - max(z[k], Z_B)) for k in range(nz)])
    V = (lo_len[:, None, None] * lo[None] + hi_len[:, None, None] * hi[None]).reshape(nz * nr, -1)
    H = head_reference(key).copy()
    lower = np.array([H[d] if z[d // nr + 1] <= 0.0 else 0.0 for d in range(nz * nr)])
    pe = {(14, 10): {'universe': 659, 'by_material': {11: 4 * half_slot_area(),
                                                      15: BOX - 4 * half_slot_area()}}}
    return {'mesh': M.mesh_defs()[key], 'materials': mats, 'A': {'lo': lo, 'hi': hi}, 'V_core': V,
            'heads': {'V': H, 'by_head': {'lower': lower, 'upper': H - lower}},
            'per_element': {'lo': pe, 'hi': pe}, 'stats': {'lo': {'overlap_points': 0},
                                                         'hi': {'overlap_points': 0}},
            'wall_s': 0.0}


def design_v11(d: dict, key: str) -> np.ndarray:
    _, _, nr, nz, _ = _grid(key)
    core = np.zeros(nr * nz, dtype=bool)
    for k in _core_layers(key):
        core[k * nr:(k + 1) * nr] = True
    return np.where(core, d['V_core'][:, d['materials'].index(11)], d['heads']['V'])


def _exact_harness(tmp, monkeypatch, designs=None, *, pre=None, h1=None, order=4):
    """cmd_volumes_exact on the committed c2 with exact_mesh, h1_checks (and,
    if given, the precondition) replaced; the intake of record and p1-r1's
    record replaced by synthetic files whose sha256 are patched in."""
    designs = designs or {k: exact_design(k) for k in ('C2', 'C1')}
    calls = []

    def fake_exact(csg, key, n, mats):
        calls.append((key, n))
        assert mats == _deck_mats()
        return designs[key]
    monkeypatch.setattr(M, 'exact_mesh', fake_exact)
    csg = tool_csg()
    monkeypatch.setattr(M, 'parse_deck_csg', lambda path: csg)
    monkeypatch.setattr(M, 'h1_checks', lambda *a: h1 or {
        'max_abs_diff_cm': 0.0, 'tol_cm': 1e-9, 'pipes_pass': True, 'pass': True})
    if pre is not None:
        monkeypatch.setattr(M, 'precondition', lambda csg, intake: pre)
    intake = tmp / 'intake'
    intake.mkdir()
    (intake / 'intake.json').write_text(json.dumps(_NO_INTAKE))
    p1 = tmp / 'p1r1'
    p1.mkdir()
    (p1 / 'volume_record.json').write_text('{}')
    np.savez(p1 / 'volumes.npz', **{f'{k}_V11_{lab}': design_v11(designs[k], k)
                                    for k in ('C2', 'C1') for lab in ('N', '4N', '16N')})
    monkeypatch.setattr(M, 'INTAKE_PIN', _sha256(intake / 'intake.json'))
    monkeypatch.setattr(M, 'P1R1_PINS', {n: _sha256(p1 / n) for n in ('volume_record.json',
                                                                       'volumes.npz')})
    out = tmp / 'out'
    rc = M.main(['volumes', '--deck', str(C2), '--out-dir', str(out), '--intake', str(intake),
                 '--p1r1-volumes', str(p1), '--order', str(order)])
    rec = json.loads((out / 'volume_record.json').read_text()) if (out / 'volume_record.json'
                                                                   ).is_file() else None
    npz = np.load(out / 'volumes.npz') if (out / 'volumes.npz').is_file() else None
    return rc, rec, npz, calls


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
def test_volumes_exact_consistent_design_passes(tmp_path, monkeypatch):
    """ME4 (command), MV10: on a result that meets every check, the command
    exits 0; it calls exact_mesh for C2 and for C1 at the stated order and at
    twice it; V11 per bin is the core salt (material 11 only) in the core
    layers and the heads elsewhere; (a'), (B), (T), (e), (F) from the test
    author's arithmetic."""
    d = {k: exact_design(k) for k in ('C2', 'C1')}
    rc, rec, npz, calls = _exact_harness(tmp_path, monkeypatch, d, order=4)
    assert sorted(calls) == [('C1', 4), ('C1', 8), ('C2', 4), ('C2', 8)]
    assert rc == 0 and rec['pass'] and all(v for k, v in rec['verdicts'].items() if k != 'd')
    assert rec['verdicts']['d'] == {'C2': True, 'C1': True}
    for key in ('C2', 'C1'):
        v11 = design_v11(d[key], key)
        assert np.array_equal(npz[f'{key}_V11'], v11)
        _, _, nr, nz, bv = _grid(key)
        assert np.array_equal(npz[f'{key}_bin_volume'], bv)
        assert rec['checks'][key]['F']['fueled_bins'] == [int(b) for b in np.flatnonzero(v11 > TAU * bv)]
        dc = [nr - 1 + nr * k for k in _core_layers(key)]
        assert rec['checks'][key]['a_prime']['sum_cm3'] == pytest.approx(
            math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP, rel=1e-13)
        assert abs(rec['checks'][key]['a_prime']['sum_cm3'] - v11[dc].sum()) <= 1e-9
    core = _core_layers('C2')
    v = design_v11(d['C2'], 'C2').reshape(28, 12)[core, :10]
    assert rec['checks']['C2']['T']['core_ring_salt_cm3'] == pytest.approx(v.sum(), rel=1e-14)
    f0 = v[:, 0].sum() / v.sum()
    e = rec['checks']['C2']['e']['V_11']
    assert e['f0'] == pytest.approx(f0, rel=1e-14)
    assert e['fl5_iii_estimate'] == pytest.approx(
        FL5['eps'] * math.hypot(FL5['lambda'], FL5['omega']) * FL5['tau'] * (1 - f0) / f0, rel=1e-14)
    assert e['flag_f0_below_0.008'] is bool(f0 < 0.008)
    assert rec['checks']['C2']['B']['total']['cm3'] == pytest.approx(
        math.pi * ROD_R ** 2 * CORE_TOP, rel=1e-13)


def _threshold_design():
    """C2 bins at and around the fueled-bin threshold tau V_bin (section 4)."""
    d = {k: exact_design(k) for k in ('C2', 'C1')}
    c2 = d['C2']
    V = c2['V_core'].copy()
    H = c2['heads']['V'].copy()
    j11, j32 = c2['materials'].index(11), c2['materials'].index(32)
    _, _, nr, nz, bv = _grid('C2')
    k = 10                                     # a core layer
    cases = {'eq': (3, TAU), 'above': (4, 1.000001 * TAU), 'seq': (5, 0.5 * TAU),
             'near': (6, 1e-7), 'edge': (7, NEAR), 'far': (8, 2e-6), 'below': (9, 5e-10)}
    bins = {}
    for name, (ir, frac) in cases.items():
        b = ir + nr * k
        V[b, j11] = frac * bv[b] if name != 'eq' else TAU * bv[b]
        V[b, j32] = 0.0
        bins[name] = b
    bseq = bins['seq']
    V[bseq, j32] = 10 * TAU * bv[bseq] / PHI_32
    bd = 2 + nr * 12                           # (d): material 32 and no material 11
    V[bd, j11], V[bd, j32] = 0.0, 0.1 * bv[bd]
    bins['d'] = bd
    bd2 = 1 + nr * 12                          # (d): material 32, salt at 0.5 tau
    V[bd2, j11], V[bd2, j32] = 0.5 * TAU * bv[bd2], 0.1 * bv[bd2]
    bins['d2'] = bd2
    hh, hh2 = 2 + nr * 1, 3 + nr * 1           # head bins at tau and 2 tau
    H[hh], H[hh2] = TAU * bv[hh], 2 * TAU * bv[hh2]
    bins['head_eq'], bins['head_2'] = hh, hh2
    c2.update(V_core=V, heads={'V': H, 'by_head': {'lower': np.where(
        np.arange(len(H)) < 4 * nr, H, 0.0), 'upper': np.where(np.arange(len(H)) >= 24 * nr, H, 0.0)}})
    return d, bins


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
@pytest.mark.filterwarnings('ignore:divide by zero encountered')
def test_volumes_exact_fueled_threshold(tmp_path, monkeypatch):
    """MF1-MF3: a fueled bin has V_11 > 1e-9 V_bin (V = tau V_bin is not
    fueled, 1.000001 tau V_bin is), on V_11 alone (Q20's salt equivalent is
    reported); tau V_bin < V_11 <= 1e-6 V_bin is listed as near-threshold;
    (d) with the threshold: material 32 above it needs material 11 above it."""
    d, bins = _threshold_design()
    rc, rec, npz, calls = _exact_harness(tmp_path, monkeypatch, d)
    F = rec['checks']['C2']['F']
    v11 = design_v11(d['C2'], 'C2')
    _, _, nr, nz, bv = _grid('C2')
    fueled = set(F['fueled_bins'])
    assert bins['eq'] not in fueled and bins['head_eq'] not in fueled
    assert bins['above'] in fueled and bins['head_2'] in fueled
    assert bins['seq'] not in fueled and bins['seq'] in F['fueled_with_salt_eq']
    assert bins['below'] not in fueled and bins['below'] in F['positive_but_not_fueled']
    assert F['fueled_bins'] == [int(b) for b in np.flatnonzero(v11 > 1e-9 * bv)]
    assert np.array_equal(npz['C2_fueled'], v11 > 1e-9 * bv)
    near = {int(b) for b in F['near_threshold']}
    assert near == {bins['above'], bins['near'], bins['edge'], bins['head_2']}
    assert bins['far'] not in near and not F['same_set_with_salt_eq']
    dd = rec['checks']['C2']['d']
    assert dd['bins_with_32_and_no_11'] == sorted([bins['d'], bins['d2'], bins['seq']])
    assert not dd['pass']
    assert rec['verdicts']['d'] == {'C2': False, 'C1': True}
    assert rec['stops']['d_to_owner_with_Q20'] is True
    seq = npz['C2_V_salt_eq']
    assert np.array_equal(seq, v11 + PHI_32 * npz['C2_V32'])


def _perturbed(key, fn):
    d = {k: exact_design(k) for k in ('C2', 'C1')}
    fn(d[key])
    return d


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
def test_volumes_exact_downcomer_check_excludes_can_and_heads(tmp_path, monkeypatch):
    """MV3: (a) and (a') sum the core-layer downcomer bins only: salt put in
    the can ring and in the heads' downcomer column changes neither."""
    def add(c):
        nr = c['mesh']['nr']
        j11 = c['materials'].index(11)
        for k in _core_layers('C2'):
            c['V_core'][nr - 2 + nr * k, j11] = 5.0
        c['heads']['V'][nr - 1 + nr * 0] += 50.0
        c['heads']['V'][nr - 1 + nr * 27] += 50.0
    rc, rec, npz, calls = _exact_harness(tmp_path, monkeypatch, _perturbed('C2', add))
    for k in ('a', 'a_prime'):
        assert rec['checks']['C2'][k]['pass']
        assert rec['checks']['C2'][k]['sum_cm3'] == pytest.approx(
            math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP, rel=1e-13)


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
@pytest.mark.parametrize('what', ['V11 1e-8', 'V11 1e-10', 'V11 zero bin', 'V32 1e-8',
                                  'V32 zero bin'])
def test_volumes_exact_check_c(tmp_path, monkeypatch, what):
    """MV5, MV15, own: (c) C2 aggregated to C1 within 1e-9 per C1 bin, for
    V11 and V32, and exactly 0 where C1 is 0."""
    def fn(c):
        j = c['materials'].index(11 if what.startswith('V11') else 32)
        nr = c['mesh']['nr']
        b = 0 + nr * 6                      # C1 ring 0, a core layer
        if 'zero' in what:
            b = 5 + nr * 6 if what.startswith('V11') else 3 + nr * 6     # can / ring 3: 0 in C1
            c['V_core'][b, j] = 0.0
            c2_bump.append(b)
        else:
            c['V_core'][b, j] *= 1 + float(what.split()[1])
    c2_bump = []
    d = _perturbed('C1', fn)
    if c2_bump:                                # make the C2 bins under it nonzero
        jj = d['C2']['materials'].index(11 if what.startswith('V11') else 32)
        k1 = c2_bump[0] // 7
        ir1 = c2_bump[0] % 7
        ir2 = {5: 10, 3: 6}[ir1]
        d['C2']['V_core'][ir2 + 12 * (2 * k1), jj] += 1.0
    rc, rec, npz, calls = _exact_harness(tmp_path, monkeypatch, d)
    want = what in ('V11 1e-10',)
    assert rec['checks']['c']['pass'] is want and rec['verdicts']['c'] is want
    assert (rc == 0) is want


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
@pytest.mark.parametrize('what', ['P', 'h1', 'T', 'B', 'h3'])
def test_volumes_exact_stops(tmp_path, monkeypatch, what):
    """A failing precondition writes the record and stops before any area
    (exit 1, no exact_mesh call); a failing (h1), (T), (B) or (h3) is a stop
    for the orchestrator (exit 1)."""
    d = {k: exact_design(k) for k in ('C2', 'C1')}
    pre = h1 = None
    if what == 'P':
        pre = {'P1': {'pass': False}, 'P2': {'pass': True, 'tilt_sliver_bound_cm3': 0.0},
               'P3': {'pass': True}, 'pass': False}
    if what == 'h1':
        h1 = {'max_abs_diff_cm': 1e-6, 'tol_cm': 1e-9, 'pipes_pass': True, 'pass': False}
    if what == 'T':
        j = d['C2']['materials'].index(11)
        d['C2']['V_core'][0 + 12 * 10, j] -= 3000.0
        d['C1']['V_core'][0 + 7 * 5, j] -= 3000.0
    if what == 'B':
        j = d['C2']['materials'].index(32)
        d['C2']['V_core'][2 + 12 * 10, j] = 1.0
        d['C1']['V_core'][1 + 7 * 5, j] = 1.0
    if what == 'h3':
        d['C2']['heads']['by_head']['upper'] = d['C2']['heads']['by_head']['upper'] * 1.01
    rc, rec, npz, calls = _exact_harness(tmp_path, monkeypatch, d, pre=pre, h1=h1)
    assert rc == 1 and rec['pass'] is False
    if what == 'P':
        assert calls == [] and rec['stops'] == {'P': True} and npz is None
    else:
        assert rec['stops']['orchestrator'] is True
        key = {'h1': 'h1', 'T': 'T', 'B': 'B_C2', 'h3': 'h3_C2'}[what]
        assert rec['verdicts'][key] is False


# ======================================================================== I4 meshes and the ray-traced history path

def test_meshes_are_def_d2():
    """MV1, MV2: C2's edges as def. D2 (core edges 170.027 j/20); C1's edges
    are C2's doubles at the shared positions (bitwise); flat index
    d = ir + nr iz in the bin volumes and the bin classes."""
    m = M.mesh_defs()
    assert m['C2']['r_edges'] == C2_R and m['C2']['z_edges'] == C2_Z
    assert m['C1']['r_edges'] == C1_R and m['C1']['z_edges'] == C1_Z
    for k in (0, 2, 4, 6, 8, 10, 11, 12):
        assert m['C1']['r_edges'][(0, 2, 4, 6, 8, 10, 11, 12).index(k)].hex() == C2_R[k].hex()
    for i, zz in enumerate(m['C1']['z_edges']):
        assert zz.hex() == m['C2']['z_edges'][2 * i].hex()
    assert (m['C2']['nr'], m['C2']['nz'], m['C2']['n_bins']) == (12, 28, 336)
    assert (m['C1']['nr'], m['C1']['nz'], m['C1']['n_bins']) == (7, 14, 98)
    assert m['C2']['phi_edges'] == [0.0, 2 * math.pi] and m['C2']['origin'] == [0.0, 0.0, 0.0]
    for key in ('C2', 'C1'):
        _, _, nr, nz, bv = _grid(key)
        assert np.array_equal(M.analytic_bin_volumes(m[key]), bv)
        cl = M.bin_classes(key)
        nh = 4 if key == 'C2' else 2
        ncr = nr - 2
        core = range(nh, nz - nh)
        assert cl['lower_head'] == list(range(nh * nr))
        assert cl['upper_head'] == list(range((nz - nh) * nr, nz * nr))
        assert cl['can'] == [ncr + nr * k for k in core]
        assert cl['downcomer'] == [ncr + 1 + nr * k for k in core]
        assert cl['core_rings'] == [i + nr * k for k in core for i in range(ncr)]
        assert cl['core_layers_iz'] == [nh, nz - nh - 1] and cl['n_core_rings'] == ncr
        assert _core_layers(key) == list(core)


def _my_aggregate(v2: np.ndarray) -> np.ndarray:
    ri = [C2_R.index(x) for x in C1_R]
    zi = [C2_Z.index(x) for x in C1_Z]
    a = v2.reshape(28, 12)
    return np.array([[a[zi[k]:zi[k + 1], ri[i]:ri[i + 1]].sum() for i in range(7)]
                     for k in range(14)]).ravel()


def test_aggregate_c2_to_c1():
    """MV5: C2 bins summed inside each C1 bin."""
    v = np.random.default_rng(7).random(336)
    assert np.allclose(M.aggregate_c2_to_c1(v), _my_aggregate(v), rtol=1e-15, atol=0)
    e = np.zeros(336)
    e[1 + 12 * 5] = 1.0                       # C2 ring 1, layer 5 -> C1 ring 0, layer 2
    agg = M.aggregate_c2_to_c1(e)
    assert agg[0 + 7 * 2] == 1.0 and agg.sum() == 1.0


def test_rays_check_a_b_c():
    """MV3, MV4, MV15 (ray-traced history): (a) sums the core-layer downcomer
    only; (b) judges bins >= 1e-4 of the 4N total against the 4N value; (c)
    needs exactly 0 where C1 is 0."""
    _, _, nr, nz, bv = _grid('C2')
    V = 0.2 * bv.copy()
    dc = M.bin_classes('C2')['downcomer']
    V[dc] = bv[dc]
    for b in M.bin_classes('C2')['can']:
        V[b] = 7.0
    V[11] = V[11 + 12 * 27] = 99.0
    a = M._check_a(V, 'C2')
    assert a['sum_cm3'] == pytest.approx(math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP, rel=1e-13)
    assert a['pass']
    hi = np.full(10, 1000.0)
    hi[9] = 0.05                               # below 1e-4 of the total
    lo = hi.copy()
    lo[9] = 0.5                                # 900 % off, not judged
    b = M._check_b(lo, hi)
    assert b['pass'] and b['n_bins_judged'] == 9
    lo[3] = 1.00501 * hi[3]                    # 5.01e-3 of the 4N value, 4.985e-3 of the N value
    b = M._check_b(lo, hi)
    assert not b['pass'] and b['failing_bins'] == [3] and b['max_rel'] == pytest.approx(5.01e-3)
    lo[3] = 1.00499 * hi[3]
    assert M._check_b(lo, hi)['pass']
    v2 = np.random.default_rng(3).random(336) + 1.0
    v1 = _my_aggregate(v2)
    assert M._check_c(v2, v1)['pass']
    v1b = v1.copy()
    v1b[5] *= 1.006
    assert not M._check_c(v2, v1b)['pass']
    v1c = v1.copy()
    v1c[5] = 0.0
    assert not M._check_c(v2, v1c)['pass']


def test_rays_check_d_e():
    """MV6, MV7, MV8 (history path): (d) every bin with material 32 has salt;
    (e) f0 over the core layers and core rings only, the FL5 (iii) estimate
    with |lambda + i omega|."""
    V11 = {}
    for key in ('C2', 'C1'):
        _, _, nr, nz, bv = _grid(key)
        V11[key] = (0.3 + 0.01 * np.arange(nr * nz) % 0.2) * bv
    V32 = {k: np.zeros_like(V11[k]) for k in V11}
    V32['C2'][0 + 12 * 10] = 1.0
    V32['C2'][1 + 12 * 10] = 2.0
    d = M._check_d(V11, V32)
    assert d['pass'] and d['C2']['bins_with_material_32'] == [120, 121]
    V11b = {k: v.copy() for k, v in V11.items()}
    V11b['C2'][121] = 0.0
    d = M._check_d(V11b, V32)
    assert not d['pass'] and d['C2']['bins_with_32_and_no_11'] == [121]
    e = M._check_e(V11)
    for key in ('C2', 'C1'):
        _, _, nr, nz, _ = _grid(key)
        v = V11[key].reshape(nz, nr)[_core_layers(key), :nr - 2]
        f0 = v[:, 0].sum() / v.sum()
        assert e[key]['f0'] == pytest.approx(f0, rel=1e-14)
        assert e[key]['fl5_iii_estimate'] == pytest.approx(
            1e-10 * math.hypot(3.01, 1.0) * 25.2 * (1 - f0) / f0, rel=1e-14)
    assert e['abs_a'] == math.hypot(3.01, 1.0)


def test_rays_dense_tables():
    """MV10: the ray tables split per material (salt, basket, void last),
    never summed; an unknown material id is refused."""
    mats = np.array([[11, 32, -1], [11, -1, -2], [32, -1, -2]])
    vols = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 0.0], [6.0, 7.0, 0.0]])
    out = M._dense({'materials': mats, 'volumes': vols}, [11, 15, 32], 3)
    assert np.array_equal(out, np.array([[1.0, 0, 2.0, 3.0], [4.0, 0, 0, 5.0], [0, 0, 6.0, 7.0]]))
    with pytest.raises(ValueError):
        M._dense({'materials': np.array([[99]]), 'volumes': np.array([[1.0]])}, [11, 15, 32], 1)


def test_rays_split_of_record():
    """p1-r1's ray grids (addendum Y1): 1002/2003/4007 over 147.32 cm and
    1496/2992/5983 over 220 cm at N, 4N, 16N."""
    for n, want in ((4_000_000, [1002, 1002, 1496]), (16_000_000, [2003, 2003, 2992]),
                    (64_000_000, [4007, 4007, 5983])):
        assert M.ray_split(n, (147.32, 147.32, 220.0)) == want


def _tables(v11, v32, bv):
    mats = np.tile(np.array([11, 32, -1]), (len(bv), 1))
    return mats, np.stack([v11, v32, bv - v11 - v32], axis=1)


def _base_tables(bumps=None):
    """Ray tables {(key, label): (materials, volumes)}: C2 salt 0.25 V_bin, the
    core-layer downcomer full, the can empty, basket in two core bins; bumps
    {label: {bin: (V11, V32)}} on C2; C1 the aggregate of C2 (consistent for
    (c)); the envelope E holds C2's N salt in its footprint bin 2."""
    bumps = bumps or {}
    bv2 = M.analytic_bin_volumes(M.mesh_defs()['C2'])
    bv1 = M.analytic_bin_volumes(M.mesh_defs()['C1'])
    cl = M.bin_classes('C2')
    t = {}
    for lab in ('N', '4N', '16N'):
        v11, v32 = 0.25 * bv2, np.zeros_like(bv2)
        v11[cl['downcomer']] = bv2[cl['downcomer']]
        v11[cl['can']] = 0.0
        v32[0 + 12 * 10] = v32[1 + 12 * 10] = 3.0
        for b, (a, c) in bumps.get(lab, {}).items():
            v11[b], v32[b] = a, c
        t[('C2', lab)] = _tables(v11, v32, bv2)
        t[('C1', lab)] = _tables(_my_aggregate(v11), _my_aggregate(v32), bv1)
    bvE = M.analytic_bin_volumes(M.mesh_defs()['E'])
    vE11, vE32 = np.zeros(6), np.zeros(6)
    vE11[2] = t[('C2', 'N')][1][:, 0].sum()
    vE32[2] = t[('C2', 'N')][1][:, 1].sum()
    t[('E', 'N')] = _tables(vE11, vE32, bvE)
    return t


def _rays_harness(tmp, monkeypatch, tables, *, rerun_ok=True, extra=()):
    """cmd_volumes --method rays on the committed c2 with run_volumes replaced
    by a writer of the given ray tables {(key, label): (materials, volumes)}."""
    tmp.mkdir(parents=True, exist_ok=True)
    xs = tmp / 'cross_sections.xml'
    xs.write_text('<cross_sections/>')
    monkeypatch.setattr(M.C, 'XS_SHA256', _sha256(xs))
    monkeypatch.setattr(M, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    calls = []
    n1 = 1000
    labels = {n1: 'N', 4 * n1: '4N', 16 * n1: '16N'}

    def fake_run(model_dir, meshes, ray_counts, raw_dir, log):
        out = {'library': {'path': 'fake'}, 'calls': [], 'init_s': 0.0, 'finalize_s': 0.0}
        for n, keys in ray_counts:
            calls.append((n, list(keys)))
            for key in keys:
                mats, vols = tables[(key, labels[n])]
                np.savez(Path(raw_dir) / f'{key}_{n}.npz', materials=mats, volumes=vols)
                out['calls'].append({'mesh': key, 'n_samples': n, 'wall_s': 0.0})
        return out
    monkeypatch.setattr(M, 'run_volumes', fake_run)
    out = tmp / 'out'
    rc = M.main(['volumes', '--method', 'rays', '--deck', str(C2), '--out-dir', str(out),
                 '--rays', str(n1), '--cross-sections', str(xs), '--skip-preflight', *extra])
    rec = json.loads((out / 'volume_record.json').read_text())
    return rc, rec, calls


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
def test_rays_command_rerun_fueled_roundoff_envelope_d(tmp_path, monkeypatch):
    """MV6, MV9, MV11, MV12, MV13 (history path): (b) failing at 4N triggers
    one 16N rerun of C2 and C1, and its pass makes 16N of record; fueled
    bins and (d) are read at 4N; 0 < V11 < 1e-6 V_bin is listed as roundoff;
    the envelope's footprint is bin (ir 0, iz 1) = 2."""
    bvC2 = M.analytic_bin_volumes(M.mesh_defs()['C2'])
    j = 3 + 12 * 10                            # a judged core bin
    k0, k1, k2, kd = 5 + 12 * 12, 6 + 12 * 12, 7 + 12 * 12, 8 + 12 * 12
    tables = _base_tables({
        'N': {j: (0.25 * 1.01 * bvC2[j], 0.0), k0: (2.0, 0.0), k1: (0.0, 0.0), k2: (0.0, 0.0),
              kd: (1.0, 0.5)},
        '4N': {k0: (0.0, 0.0), k1: (2.0, 0.0), k2: (1e-12, 0.0), kd: (0.0, 0.5)},
        '16N': {k0: (0.0, 0.0), k1: (2.0, 0.0), k2: (1e-12, 0.0), kd: (0.0, 0.5)}})
    # 16N equals 4N in every judged bin
    rc, rec, calls = _rays_harness(tmp_path, monkeypatch, tables)
    assert calls == [(1000, ['C2', 'C1', 'E']), (4000, ['C2', 'C1']), (16000, ['C2', 'C1'])]
    assert rec['checks']['b']['C2']['failing_bins'] == [j]
    assert rec['checks']['rerun_16N']['pass'] and rec['volumes_of_record'] == '16N'
    fueled = set(rec['fueled_bins_4N']['C2'])
    assert k0 not in fueled and k1 in fueled and k2 in fueled
    assert rec['roundoff_level_salt_bins_4N']['C2'] == {str(k2): 1e-12}
    assert kd in rec['checks']['d']['C2']['bins_with_32_and_no_11'] and not rec['checks']['d']['pass']
    env = rec['envelope_I3']
    assert env['footprint_bin'] == 2 and env['salt_outside_footprint_cm3'] == 0.0
    assert env['salt_footprint_cm3'] == pytest.approx(tables[('C2', 'N')][1][:, 0].sum(), rel=1e-15)
    assert rc == 0 and rec['pass'] and rec['stops'] == {'a': False, 'b_or_c': False}


@pytest.mark.skipif(not _tracked(C2), reason='c2 is not a tracked deck here (deck_record)')
def test_rays_command_stops_after_a_failed_rerun(tmp_path, monkeypatch):
    bvC2 = M.analytic_bin_volumes(M.mesh_defs()['C2'])
    j = 3 + 12 * 10
    tables = _base_tables({'N': {j: (0.25 * 1.01 * bvC2[j], 0.0)},
                           '16N': {j: (0.25 * 0.98 * bvC2[j], 0.0)}})
    rc, rec, calls = _rays_harness(tmp_path, monkeypatch, tables)
    assert rc == 1 and rec['stops']['b_or_c'] and not rec['checks']['rerun_16N']['pass']
    assert rec['volumes_of_record'] == '4N'
    rc2, rec2, calls2 = _rays_harness(tmp_path / 'nr', monkeypatch, tables, extra=['--no-rerun'])
    assert rc2 == 1 and rec2['checks']['rerun_16N'] is None and len(calls2) == 2


class _FakeLibMesh:
    def __init__(self, lib):
        self.lib, self.grid = lib, None

    def set_grid(self, r, phi, z):
        self.grid = (list(r), list(phi), list(z))

    @property
    def origin(self):
        return [0.0, 0.0, 0.0]

    @property
    def volumes(self):
        r, _, z = self.grid
        v = M.analytic_bin_volumes({'r_edges': r, 'z_edges': z})
        nr, nz = len(r) - 1, len(z) - 1
        return v.reshape(nz, nr).T.ravel() if self.lib.transposed else v

    @property
    def bounding_box(self):
        r, _, z = self.grid
        return types.SimpleNamespace(lower_left=[-r[-1], -r[-1], z[0]],
                                     upper_right=[r[-1], r[-1], z[-1]])

    def material_volumes(self, n_samples, max_materials, output):
        nb = (len(self.grid[0]) - 1) * (len(self.grid[2]) - 1)

        class _MV:
            def save(_, path):
                np.savez(path, materials=np.full((nb, 1), 11), volumes=np.ones((nb, 1)))
        return _MV()


def _fake_openmc_lib(tmp: Path, transposed: bool):
    so = tmp / 'libopenmc.so'
    so.write_bytes(b'fake')
    lib = types.ModuleType('openmc.lib')
    lib.transposed = transposed
    lib._dll = types.SimpleNamespace(_name=str(so))
    lib.init = lambda args=None, output=True: os.write(1, b' Commit Hash | fake\n Version | 0.0\n')
    lib.finalize = lambda: None
    lib.CylindricalMesh = lambda: _FakeLibMesh(lib)
    pkg = types.ModuleType('openmc')
    pkg.lib = lib
    return pkg, lib


@pytest.mark.parametrize('transposed', [False, True])
def test_run_volumes_layout_check(tmp_path, monkeypatch, transposed):
    """MV14: run_volumes refuses an openmc.lib mesh whose bin volumes are not
    in the d = ir + nr iz layout (a stand-in openmc.lib, no transport)."""
    pkg, lib = _fake_openmc_lib(tmp_path, transposed)
    monkeypatch.setitem(sys.modules, 'openmc', pkg)
    monkeypatch.setitem(sys.modules, 'openmc.lib', lib)
    model = tmp_path / 'model'
    model.mkdir()
    raw = tmp_path / 'raw'
    raw.mkdir()
    meshes = {k: M.mesh_defs()[k] for k in ('C2', 'C1')}
    if transposed:
        with pytest.raises(ValueError, match='layout'):
            M.run_volumes(model, meshes, [(1000, ['C2'])], raw, tmp_path / 'lib.log')
    else:
        out = M.run_volumes(model, meshes, [(1000, ['C2', 'C1'])], raw, tmp_path / 'lib.log')
        assert [c['mesh'] for c in out['calls']] == ['C2', 'C1']
        assert all(c['bin_volume_layout_max_rel'] <= 1e-15 for c in out['calls'])
        assert (raw / 'C2_1000.npz').is_file() and out['library']['commit_hash_printed'] == 'fake'


# ======================================================================== I5-I7 baselines

def test_baseline_budgets_are_the_cards():
    """MB12: I5 seed 1, 200000 x 250 (50 inactive); I6 seed 2, 200000 x 150
    (50 inactive); IFP 10 generations; the cap 4 h; X6."""
    assert M.BUDGETS == {'i5': {'particles': 200000, 'batches': 250, 'inactive': 50, 'seed': 1},
                         'i6': {'particles': 200000, 'batches': 150, 'inactive': 50, 'seed': 2}}
    assert M.B.IFP_N_GENERATION == 10 and M.CAP_S == 4 * 3600.0
    assert (M.X6_K, M.X6_K_SD) == X6 and M.X6_RATES == X6_RATES
    assert M.ENTROPY_MESH == {'id': 100, 'dimension': [16, 16, 22],
                              'lower_left': [-73.66, -73.66, -25.0],
                              'upper_right': [73.66, 73.66, 195.0]}
    assert M.BASELINE_TALLIES == ('ifp', 'ifp_dg', 'decay')
    spec = M.baseline_tallies_spec()
    assert {k: v['id'] for k, v in spec.items()} == {'ifp': 6, 'ifp_dg': 7, 'decay': 8}
    assert spec['ifp']['filters'] == [] and spec['ifp']['scores'] == [
        'ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator']
    assert spec['ifp_dg']['filters'][0]['bins'] == [1, 2, 3, 4, 5, 6]


def _canon(e) -> tuple:
    return (e.tag, tuple(sorted(e.attrib.items())), (e.text or '').strip(),
            tuple(_canon(c) for c in e))


@pytest.mark.parametrize('kind', ['i5', 'i6'])
def test_baseline_settings(tmp_path, kind):
    """MB9, MB12, MB15: the deck's settings plus the budget, the seed, IFP 10,
    the entropy mesh D3, create_delayed_neutrons false in I6 only, and the
    opt-in element once, as one added line; every other deck element kept."""
    dst = tmp_path / 'settings.xml'
    rec = M.baseline_settings(C2 / 'settings.xml', dst, kind, M.BUDGETS[kind])
    text = dst.read_text()
    root = ET.fromstring(text.encode())
    b = {'i5': (200000, 250, 50, 1), 'i6': (200000, 150, 50, 2)}[kind]
    assert (int(root.findtext('particles')), int(root.findtext('batches')),
            int(root.findtext('inactive')), int(root.findtext('seed'))) == b
    assert root.findtext('ifp_n_generation').strip() == '10'
    cdn = root.find('create_delayed_neutrons')
    assert (cdn is None) if kind == 'i5' else (cdn.text.strip() == 'false')
    mesh = [m for m in root.findall('mesh') if m.get('id') == root.findtext('entropy_mesh').strip()]
    assert len(mesh) == 1 and len(root.findall('entropy_mesh')) == 1
    assert [float(v) for v in mesh[0].findtext('dimension').split()] == [16, 16, 22]
    assert [float(v) for v in mesh[0].findtext('lower_left').split()] == [-73.66, -73.66, -25.0]
    assert [float(v) for v in mesh[0].findtext('upper_right').split()] == [73.66, 73.66, 195.0]
    opt = root.findall('secondary_birth_inheritance')
    assert len(opt) == 1 and opt[0].text == 'true' and len(list(root.iter(
        'secondary_birth_inheritance'))) == 1
    line = '<secondary_birth_inheritance>true</secondary_birth_inheritance>'
    assert text.count(line) == 1 and sum(1 for ln in text.splitlines() if ln.strip() == line) == 1
    assert ET.fromstring(''.join(ln + '\n' for ln in text.splitlines()
                                 if ln.strip() != line).encode()).find(
        'secondary_birth_inheritance') is None
    deck = ET.parse(C2 / 'settings.xml').getroot()
    changed = {'particles', 'batches', 'inactive', 'output'}
    kept = [_canon(c) for c in deck if c.tag not in changed]
    got = [_canon(c) for c in root if c.tag in {c.tag for c in deck} - changed]
    assert kept == got
    assert rec['opt_in']['one_element_rule']['pass'] and rec['settings_additions']['seed'] == b[3]
    assert not (tmp_path / 'settings.xml.stage').exists()


def test_baseline_settings_refuses_preset_tags(tmp_path):
    src = tmp_path / 'deck_settings.xml'
    text = (C2 / 'settings.xml').read_text().replace('</settings>', '<seed>7</seed>\n</settings>')
    src.write_text(text)
    with pytest.raises(ValueError, match='seed'):
        M.baseline_settings(src, tmp_path / 'settings.xml', 'i5', M.BUDGETS['i5'])


@pytest.mark.parametrize('args,why', [(['--inactive', '5'], 'ifp_n_generation 10'),
                                      (['--inactive', '9'], 'ifp_n_generation 10'),
                                      (['--batches', '50'], 'batches must exceed inactive')])
def test_baseline_generate_refuses_bad_budgets(tmp_path, monkeypatch, capsys, args, why):
    """MB13: inactive below ifp_n_generation (OpenMC refuses it) and batches
    not above inactive are refused, for that reason, before anything is
    written (the build pins are stubbed, so nothing else can refuse)."""
    monkeypatch.setattr(M.C, 'build_record_pins', lambda p: dict(
        FAKE_PINS, build_record={'path': str(p), 'sha256': 'b' * 64}))
    out = tmp_path / 'run'
    assert M.main(['baseline', 'generate', '--kind', 'i5', '--deck', str(C2), '--out-dir',
                   str(out), *args]) == 2
    assert why in capsys.readouterr().err
    assert not out.exists()


def test_baseline_generate_refuses_another_deck(tmp_path, monkeypatch):
    monkeypatch.setattr(M, '_git', lambda repo, *a: None)
    d = _copy_deck(C2, tmp_path / 'c2x')
    (d / 'settings.xml').write_text((d / 'settings.xml').read_text() + '\n')
    assert M.main(['baseline', 'generate', '--kind', 'i5', '--deck', str(d), '--out-dir',
                   str(tmp_path / 'run')]) == 2


FAKE_PINS = {'executable_sha256': 'e' * 64, 'libopenmc_sha256': 'l' * 64,
             'commit_hash_printed': 'c' * 40}


@needs_openmc
@pytest.mark.parametrize('kind', ['i5', 'i6'])
def test_baseline_generate(tmp_path, monkeypatch, kind):
    """The run directory: byte copies of c2's geometry and materials, the
    settings above, the three IFP tallies, a spec of record pinning them."""
    monkeypatch.setattr(M.C, 'build_record_pins', lambda p: dict(
        FAKE_PINS, build_record={'path': str(p), 'sha256': 'b' * 64}))
    out = tmp_path / kind
    assert M.main(['baseline', 'generate', '--kind', kind, '--deck', str(C2), '--out-dir',
                   str(out)]) == 0
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C2 / n).read_bytes()
    spec = json.loads((out / 'msre_baseline_spec.json').read_text())
    assert spec['of_record'] and spec['budget'] == M.BUDGETS[kind] and spec['run_kind'] == kind
    assert spec['inputs_sha256'] == {n: _sha256(out / n) for n in M.P.RUN_INPUTS}
    assert spec['expected_build'] == FAKE_PINS
    tl = ET.parse(out / 'tallies.xml').getroot()
    tallies = {t.get('name'): t for t in tl.findall('tally')}
    assert set(tallies) == {'ifp', 'ifp_dg', 'decay'}
    assert {n: int(t.get('id')) for n, t in tallies.items()} == {'ifp': 6, 'ifp_dg': 7, 'decay': 8}
    assert tallies['ifp'].findtext('scores').split() == ['ifp-time-numerator',
                                                         'ifp-beta-numerator', 'ifp-denominator']
    out2 = tmp_path / (kind + 'b')
    assert M.main(['baseline', 'generate', '--kind', kind, '--deck', str(C2), '--out-dir',
                   str(out2), '--seed', '9']) == 0
    assert not json.loads((out2 / 'msre_baseline_spec.json').read_text())['of_record']


def test_entropy_reading():
    """MB1-MB3, own: mean of batches 26-50 (1-based) within 3 sd (active,
    ddof 1) of the active mean -> P3 uses 50 inactive batches, else 100."""
    rng = np.random.default_rng(11)
    act = 11.0 + 0.01 * rng.standard_normal(200)
    sd = act.std(ddof=1)
    H = np.concatenate([np.full(50, act.mean()), act])
    H[24] = 1000.0                         # batch 25: outside the window
    r = M.entropy_reading(list(H), 50)
    assert r['evaluable'] and r['within_3sd'] and r['p3_inactive_batches'] == 50
    assert r['mean_window'] == pytest.approx(act.mean(), rel=1e-15)
    assert r['sd_active'] == pytest.approx(sd, rel=1e-14)
    H2 = H.copy()
    H2[24] = act.mean()
    H2[25:50] = act.mean() + 3.5 * sd      # the window 3.5 sd off
    H2[0] = 1e6                            # an inactive outlier (not in the active sd)
    r = M.entropy_reading(list(H2), 50)
    assert not r['within_3sd'] and r['p3_inactive_batches'] == 100
    assert r['deviation_in_sd'] == pytest.approx(3.5, rel=1e-9)
    H3 = H2.copy()
    H3[25:50] = act.mean() + 2.9 * sd
    r = M.entropy_reading(list(H3), 50)
    assert r['within_3sd'] and r['p3_inactive_batches'] == 50
    assert not M.entropy_reading(list(H[:120]), 40)['evaluable']
    assert not M.entropy_reading(list(H[:51]), 50)['evaluable']


def test_k_reading_bands():
    """MB4: |k - 1| <= 0.02 within, (0.02, 0.05] recorded, above 0.05 stop.
    The band edges themselves are no binary64 value of |k - 1| (0.02 and 0.05
    are not multiples of 2^-53), so '<' and '<=' read alike there."""
    within, recorded, stop = 'within', 'recorded', 'STOP'
    for k, want in ((1.0, within), (0.991361, within), (1.0199999, within), (0.9800001, within),
                    (1.0200001, recorded), (0.9799999, recorded), (1.0499999, recorded),
                    (0.95000001, recorded), (1.0500001, stop), (0.9499999, stop), (1.3, stop)):
        assert M.k_reading(k).startswith(want), k
    for edge in (0.02, 0.05):
        assert edge * 2 ** 53 != int(edge * 2 ** 53)


def _spec_file(d: Path, kind: str, of_record=True, budget=None, inputs=True):
    d.mkdir(parents=True, exist_ok=True)
    if inputs:
        for n in M.P.RUN_INPUTS:
            (d / n).write_text(f'<{n.split(".")[0]}/>\n')
    spec = {'kind': M.KIND_SPEC, 'phase': M.PHASE, 'run_kind': kind, 'of_record': of_record,
            'budget': budget or M.BUDGETS[kind], 'expected_build': FAKE_PINS,
            'inputs_sha256': {n: _sha256(d / n) for n in M.P.RUN_INPUTS} if inputs else {}}
    (d / 'msre_baseline_spec.json').write_text(json.dumps(spec))
    return d


def _done_i5(d: Path, monkeypatch, *, k=0.9913614715359389, rates=(11167.6, 5692.05),
             lost_files=0, lost_lines=0, wall=7931.514166617999):
    d.mkdir(parents=True)
    (d / 'run_info.json').write_text(json.dumps({'returncode': 0, 'wall_time_s': wall}))
    (d / 'statepoint.250.h5').write_bytes(b'')
    log = (f' Calculation Rate (inactive)   =  {rates[0]} particles/second\n'
           f' Calculation Rate (active)     =  {rates[1]} particles/second\n')
    log += ' WARNING: Particle 77 could not be located\n' * lost_lines
    (d / 'run_stdout.log').write_text(log)
    for i in range(lost_files):
        (d / f'particle_{i}_9.h5').write_bytes(b'')
    monkeypatch.setattr(M.C, 'statepoint_values', lambda p: {'k_combined': [k, 1.5e-4]})
    return d


def _run_harness(tmp, monkeypatch, kind='i6', *, chk_pass=True, pf_pass=True, cap='18000',
                 i5=None, extra=(), blas='12', binary='/opt/fake/openmc', mutate=None):
    run = _spec_file(tmp / f'run_{kind}', kind)
    if mutate:
        mutate(run)
    calls = []
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', blas)
    monkeypatch.setattr(M.C, 'prerun_check', lambda rd, b, e: (
        {'path': '/opt/fake/openmc'}, {'pass': chk_pass, 'cross_sections': {'path': '/x.xml'}}))
    monkeypatch.setattr(M, 'preflight', lambda *a, **k: {'pass': pf_pass, 'ci_job': False})
    monkeypatch.setattr(M, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setattr(M.B, 'run', lambda *a, **k: calls.append(a))
    prior = []
    for name, w in (('volume_record.json', 1702.9256821709569),
                    ('run_info.json', 7931.514166617999)):
        p = tmp / f'prior_{name}'
        p.write_text(json.dumps({'wall_time_s': w}))
        prior.append(str(p))
    argv = ['baseline', 'run', '--run-dir', str(run), '--openmc-binary', binary,
            '--cap-s', cap, '--preflight-wait-s', '0']
    if kind == 'i6':
        argv += ['--gate-i5', str(i5 or _done_i5(tmp / 'i5', monkeypatch)),
                 '--prior-run-records', *prior, '--prior-wall-extra-s', '97']
    rc = M.main(argv + list(extra))
    refused = sorted(run.glob('refused-*.json'))
    extra_rec = json.loads((run / 'run_extra.json').read_text()) if (
        run / 'run_extra.json').is_file() else None
    return rc, calls, refused, extra_rec, run


def test_baseline_run_i6_gate_projection(tmp_path, monkeypatch):
    """MB11, MB17: the pre-I6 projection is I6's inactive histories (200000 x
    50) at I5's inactive rate plus its active histories (200000 x 100) at
    I5's active rate; the tnas wall so far sums the prior records and the
    extra seconds; within the cap the run starts."""
    rc, calls, refused, rec, run = _run_harness(tmp_path, monkeypatch)
    assert rc == 0 and len(calls) == 1 and refused == []
    g = rec['pre_i6_gate']
    want = 200000 * 50 / 11167.6 + 200000 * 100 / 5692.05
    assert g['i6_histories'] == [10_000_000, 20_000_000]
    assert g['i6_projection_s'] == pytest.approx(want, rel=1e-13)
    assert g['i6_projection_s'] == pytest.approx(4409.120123103612, rel=1e-12)   # the record's
    assert g['tnas_wall_so_far_s'] == pytest.approx(1702.9256821709569 + 7931.514166617999 + 97,
                                                    rel=1e-15)
    assert g['pass'] and rec['prerun_check']['pass']


@pytest.mark.parametrize('case', ['over cap', 'lost file', 'lost line', 'k stop'])
def test_baseline_run_i6_gate_refusals(tmp_path, monkeypatch, case):
    """MB8, MB14: I6 is not started (exit 3, a refusal record, no run) when
    the projection exceeds the cap or I5 shows a stop: a lost particle (log
    line or restart file) or |k - 1| > 0.05."""
    kw = {'over cap': {}, 'lost file': {'lost_files': 1}, 'lost line': {'lost_lines': 1},
          'k stop': {'k': 0.94}}[case]
    i5 = _done_i5(tmp_path / 'i5', monkeypatch, **kw)
    cap = '14000' if case == 'over cap' else '18000'
    rc, calls, refused, rec, run = _run_harness(tmp_path, monkeypatch, cap=cap, i5=i5)
    assert rc == 3 and calls == [] and len(refused) == 1 and rec is None
    g = json.loads(refused[0].read_text())['pre_i6_gate']
    assert g['pass'] is False
    if case in ('lost file', 'lost line'):
        assert g['i5']['lost_particles'] == 1 and g['i5']['stop_i']
    if case == 'k stop':
        assert g['i5']['stop_ii']


@pytest.mark.parametrize('case', ['pins', 'preflight', 'inputs', 'blas', 'relative binary'])
def test_baseline_run_refusals(tmp_path, monkeypatch, case):
    """MB10: the pins, the preflight, the inputs pinned by the spec, the BLAS
    threads and an executable by its full path are checked before the run."""
    kw = {'pins': {'chk_pass': False}, 'preflight': {'pf_pass': False}, 'blas': {'blas': '6'},
          'relative binary': {'binary': 'openmc'},
          'inputs': {'mutate': lambda run: (run / 'settings.xml').write_text('<settings>x</settings>\n')}
          }[case]
    rc, calls, refused, rec, run = _run_harness(tmp_path, monkeypatch, 'i5', **kw)
    assert calls == [] and rec is None
    assert rc == (3 if case == 'preflight' else 2)
    assert len(refused) == (1 if case == 'preflight' else 0)
    ok_rc, ok_calls, _, _, _ = _run_harness(tmp_path / 'ok', monkeypatch, 'i5')
    assert ok_rc == 0 and len(ok_calls) == 1


def test_i5_stops_counts_restart_files(tmp_path, monkeypatch):
    """MB8: lost particles = lost-particle log lines + particle restart files."""
    d = _done_i5(tmp_path / 'i5', monkeypatch, lost_files=2, lost_lines=1)
    st = M._i5_stops(d)
    assert st['lost_particles'] == 3 and st['stop_i'] and not st['stop_ii']
    assert st['rates_particles_per_s'] == {'inactive': 11167.6, 'active': 5692.05}


class _FakeTally:
    def __init__(self, means, sds):
        self.m, self.s = means, sds

    def get_values(self, scores, value):
        src = self.m if value == 'mean' else self.s
        return np.asarray(src[scores[0]], dtype=float)


class _FakeSP:
    FAM = [2.0e-4, 1.2e-3, 1.1e-3, 2.6e-3, 1.0e-3, 4.0e-4]       # sums to 6.5e-3, not 6.9e-3

    def __init__(self, path):
        pass

    def __enter__(self):
        self.global_tallies = [{'name': b'leakage', 'mean': 0.0396, 'std_dev': 3.6e-5}]
        self.n_realizations, self.n_batches, self.n_inactive = 200, 250, 50
        self.n_particles, self.seed = 200000, 1
        return self

    def __exit__(self, *a):
        return False

    def get_tally(self, name):
        if name == 'ifp':
            return _FakeTally({'ifp-time-numerator': [3.2e-4], 'ifp-beta-numerator': [6.9e-3],
                               'ifp-denominator': [1.0]},
                              {'ifp-time-numerator': [1e-6], 'ifp-beta-numerator': [6e-5],
                               'ifp-denominator': [1e-4]})
        return _FakeTally({'ifp-beta-numerator': self.FAM},
                          {'ifp-beta-numerator': [1e-6] * 6})


class _FakeH5:
    def __init__(self, path, mode):
        pass

    def __enter__(self):
        return {'entropy': np.linspace(11.0, 11.7, 250)}

    def __exit__(self, *a):
        return False


def test_run_values_family_fractions_and_lost(tmp_path, monkeypatch):
    """MB7, MB8: beta by family is the family numerator over the IFP
    denominator; the family fractions divide by beta_eff (the unfiltered
    numerator), not by the sum over families; lost particles count restart
    files (stand-in statepoint reader)."""
    fake_openmc = types.ModuleType('openmc')
    fake_openmc.StatePoint = _FakeSP
    fake_h5 = types.ModuleType('h5py')
    fake_h5.File = _FakeH5
    monkeypatch.setitem(sys.modules, 'openmc', fake_openmc)
    monkeypatch.setitem(sys.modules, 'h5py', fake_h5)
    monkeypatch.setattr(M.C, 'statepoint_values', lambda p: {
        'k_combined': [0.99, 1e-4], 'beta_eff': 6.9e-3, 'lambda_eff_s': 3.2e-4,
        'ifp': {'ifp-denominator': 1.0}, 'opt_in_attribute': {'on': True}, 'definitions': {}})
    run = _spec_file(tmp_path / 'i5', 'i5')
    (run / 'run_info.json').write_text(json.dumps({
        'returncode': 0, 'wall_time_s': 10.0, 'host': 'h', 'OMP_NUM_THREADS': '12',
        'cross_sections': {'sha256': M.C.XS_SHA256},
        'openmc_binary': {'sha256': FAKE_PINS['executable_sha256'],
                          'libopenmc': {'sha256': FAKE_PINS['libopenmc_sha256']},
                          'commit_hash_printed': FAKE_PINS['commit_hash_printed']}}))
    (run / 'run_extra.json').write_text(json.dumps({'host': {'OPENBLAS_NUM_THREADS': '12'}}))
    (run / 'statepoint.250.h5').write_bytes(b'')
    (run / 'run_stdout.log').write_text('')
    (run / 'particle_3_1.h5').write_bytes(b'')
    v = M._run_values(run, FAKE_PINS)
    fam = _FakeSP.FAM
    assert v['beta_by_family'] == pytest.approx([x / 1.0 for x in fam], rel=1e-15)
    assert v['family_fractions'] == pytest.approx([x / 6.9e-3 for x in fam], rel=1e-14)
    assert sum(v['family_fractions']) == pytest.approx(6.5 / 6.9, rel=1e-14)
    assert v['lost_particles'] == 1 and v['particle_restart_files'] == ['particle_3_1.h5']
    assert v['pins']['pass'] and v['entropy'][0] == 11.0 and v['leakage'] == [0.0396, 3.6e-5]


def _record_harness(tmp, monkeypatch, *, i5=None, i6=None, before=None, cap='18000',
                    extra_wall='3000'):
    """cmd_baseline_record with _run_values and the build-record reader
    replaced by synthetic values."""
    rng = np.random.default_rng(5)
    act = 11.717 + 0.00325 * rng.standard_normal(200)
    H = list(np.concatenate([np.full(50, act.mean()), act]))
    base5 = {'k_combined': [0.9913614715359389, 0.00015363387544864015], 'entropy': H,
             'inactive': 50, 'lost_particles': 0, 'returncode': 0, 'pins': {'pass': True},
             'spec': {'of_record': True, 'run_kind': 'i5', 'budget': M.BUDGETS['i5']},
             'data_files': {'files_sha256': {'U235': 'u'}}, 'opt_in_attribute': {'on': True},
             'beta_eff': 0.006882820396559711,
             'ifp_sd_first_order': {'beta_eff': 6.04176394388175e-05},
             'log': {'rates_particles_per_s': {'inactive': 11167.6, 'active': 5692.05}},
             'wall_time_s': 7931.514166617999, 'peak_rss_bytes': 1e9, 'pre_i6_gate': None}
    base6 = dict(base5, k_combined=[0.9846387969635617, 0.00022001931175304098],
                 spec={'of_record': True, 'run_kind': 'i6', 'budget': M.BUDGETS['i6']},
                 log={'rates_particles_per_s': {'inactive': 10904.0, 'active': 6192.56}},
                 wall_time_s=4155.464527021977, pre_i6_gate={'pass': True})
    vals = {'i5': dict(base5, **(i5 or {})), 'i6': dict(base6, **(i6 or {}))}
    monkeypatch.setattr(M, '_run_values', lambda run_dir, pins: vals[Path(run_dir).name])
    monkeypatch.setattr(M.C, 'build_record_pins', lambda p: dict(
        FAKE_PINS, build_record={'path': str(p), 'sha256': 'b' * 64}))
    for k in ('i5', 'i6'):
        _spec_file(tmp / k, k, inputs=False)
    intake = tmp / 'intake'
    intake.mkdir()
    sha_before = before or {k: _pins_of(DECKS[k]) for k in ('c2', 'c0', 'c1')}
    (intake / 'intake.json').write_text(json.dumps({
        'kind': M.KIND_INTAKE, 'I1': {'decks': {k: {'path': str(DECKS[k])} for k in DECKS},
                                      'decks_sha256_before': sha_before},
        'I2': {'data_files_sha256': {'U235': 'u'}}}))
    out = tmp / 'out'
    rc = M.main(['baseline', 'record', '--intake', str(intake), '--i5', str(tmp / 'i5'),
                 '--i6', str(tmp / 'i6'), '--out-dir', str(out), '--cap-s', cap,
                 '--extra-wall-s', extra_wall])
    return rc, json.loads((out / 'baseline_record.json').read_text()), vals


def test_baseline_record_values(tmp_path, monkeypatch):
    """MB5, MB6, MB16: z against X6 with both sds; 1 - k_p/k and its
    first-order sd from both runs; the tnas total against --cap-s (here
    15086.98 s: within 18000, above the card's 14400)."""
    rc, rec, vals = _record_harness(tmp_path, monkeypatch)
    k, sk = vals['i5']['k_combined']
    kp, skp = vals['i6']['k_combined']
    z = abs(k - X6[0]) / math.sqrt(sk ** 2 + X6[1] ** 2)
    assert rec['I5']['readings']['iv_z_vs_X6']['z'] == pytest.approx(z, rel=1e-14)
    assert rec['I5']['readings']['iv_z_vs_X6']['z'] == pytest.approx(2.024433370903661, rel=1e-12)
    ratio = kp / k
    sd = ratio * math.sqrt((skp / kp) ** 2 + (sk / k) ** 2)
    assert rec['I6']['beta_prompt_method'] == pytest.approx(1 - ratio, rel=1e-13)
    assert rec['I6']['beta_prompt_method_sd'] == pytest.approx(sd, rel=1e-13)
    assert rec['I6']['beta_prompt_method_sd'] == pytest.approx(0.00027008833330054264, rel=1e-12)
    total = 7931.514166617999 + 4155.464527021977 + 3000.0
    assert rec['I7']['tnas_wall_total_s'] == pytest.approx(total, rel=1e-15)
    assert rec['stops'] == {'I5_i': False, 'I5_ii': False, 'tnas_over_cap': False}
    assert rec['I5']['readings']['iii_entropy']['p3_inactive_batches'] == 50
    assert rec['I7']['projections_s']['P3_inactive_batches_I'] == 50
    assert rec['I7']['projections_s']['P3_T3'] == pytest.approx(
        5 * (1e5 * 50 / 11167.6 + 1e5 * 100 / 5692.05), rel=1e-14)
    assert rec['I7']['projections_s']['P2_pilot_E7'] == pytest.approx(
        2 * (1e5 * 10 / 11167.6 + 1e5 * 20 / 5692.05), rel=1e-14)
    assert rc == 0 and rec['pass'] and rec['I1_after']['pass']
    rc2, rec2, _ = _record_harness(tmp_path / 'cap', monkeypatch, cap='15000')
    assert rc2 == 1 and rec2['stops']['tnas_over_cap'] is True
    rc3, rec3, _ = _record_harness(tmp_path / 'cap2', monkeypatch, cap='14400', extra_wall='97')
    assert rc3 == 0 and rec3['stops']['tnas_over_cap'] is False


@pytest.mark.parametrize('case', ['c0', 'c1', 'c2', 'lost', 'k', 'opt-in', 'data files',
                                  'not of record', 'entropy'])
def test_baseline_record_failures(tmp_path, monkeypatch, case):
    """MI3 (record), own: the decks after the phase (every deck), I5's lost
    particles and |k - 1| stops, the opt-in attribute, the data files of the
    intake, a run not of record and an unevaluable entropy series each fail
    the record (exit 1)."""
    kw = {}
    if case in ('c0', 'c1', 'c2'):
        before = {k: _pins_of(DECKS[k]) for k in ('c2', 'c0', 'c1')}
        before[case] = dict(before[case], **{'settings.xml': '0' * 64})
        kw['before'] = before
    i5 = {'lost': {'lost_particles': 1}, 'k': {'k_combined': [1.06, 1e-4]},
          'opt-in': {'opt_in_attribute': {'on': False}},
          'data files': {'data_files': {'files_sha256': {'U235': 'v'}}},
          'not of record': {'spec': {'of_record': False}},
          'entropy': {'entropy': [11.0] * 40}}.get(case)
    rc, rec, _ = _record_harness(tmp_path, monkeypatch, i5=i5, **kw)
    assert rc == 1 and rec['pass'] is False
    if case in ('c0', 'c1', 'c2'):
        assert rec['I1_after']['equal'] is False and rec['I1_after']['pass'] is False
    elif case == 'lost':
        assert rec['stops']['I5_i'] is True
    elif case == 'k':
        assert rec['stops']['I5_ii'] is True and rec['verdicts']['I5_ii_reading'].startswith('STOP')
    else:
        assert rec['I5']['pass'] is False


# ======================================================================== records of record (00runs)

def test_records_intake_of_record(runs):
    """The intake of record (p1-r1/intake, pinned d5e3854b, Y1): I1 on c2 with
    c0 as parent and c1 as the design-value variant, P0's c2 records by pin,
    the owner's deck decision, the origin for the three decks, the decks
    unchanged; I2 VII.1 complete (78/78, 2/2, the card's brackets) and C0
    missing from VIII.0 and cross_sections2.xml; I3 counts, classes, DK5,
    the extent, the salt."""
    d = runs['p1r1'] / 'intake'
    rec = json.loads((d / 'intake.json').read_text())
    man = json.loads((d / 'manifest.json').read_text())
    assert _sha256(d / 'intake.json').startswith(INTAKE_OF_RECORD)
    assert _sha256(d / 'intake.json') == M.INTAKE_PIN
    assert man['files_sha256'] == {'intake.json': _sha256(d / 'intake.json')}
    assert rec['kind'] == 'msre intake record' and rec['phase'] == 'TFM-MSRE P1'
    assert rec['verdicts'] == {'I1': True, 'I2': True, 'I3': True} and rec['pass']
    assert rec['stops'] == {'I2': False, 'I3_salt': False}
    I1 = rec['I1']
    for label in ('c0', 'c1', 'c2'):
        files = I1['decks'][label]['files']
        assert {n: files[n]['sha256'] for n in DECK_FILES} == _pins_of(DECKS[label])
        assert {n: files[n]['blob'] for n in DECK_FILES} == {
            n: _git_blob((DECKS[label] / n).read_bytes()) for n in DECK_FILES}
        assert I1['origin'][label] == ('unconfirmed; not offered under MPL-2.0 until confirmed '
                                       '(owner, 2026-10-12)')
    assert (I1['of_record'], I1['parent'], I1['design_value_variant']) == ('c2', 'c0', 'c1')
    assert I1['p0_corrections_record']['sha256'].startswith(P0_PINS['corrections'])
    assert I1['p0_corrections_record']['variant'] == 'c2'
    assert I1['generator']['commit'].startswith('87def00')
    assert '"c0 salt exactly, 922 K (Recommended)"' in I1['owner_deck_decision']
    assert I1['decks_sha256_before'] == I1['decks_sha256_end_of_intake']
    assert I1['unchanged_during_intake'] and I1['pass']
    libs = rec['I2']['libraries']
    vii = libs['endfb-vii.1']
    assert vii['sha256'].startswith(XS_PIN) and vii['complete']
    assert (vii['nuclides']['present'], vii['nuclides']['of']) == (78, 78)
    assert (vii['sab']['present'], vii['sab']['of']) == (2, 2)
    for key in ('endfb-viii.0', 'endfb-vii.1 cross_sections2.xml'):
        assert not libs[key]['complete'] and 'C0' in libs[key]['nuclides']['missing']
    for mid, m in vii['brackets'].items():
        for name, b in m['names'].items():
            thermal = vii['entries'][name]['type'] == 'thermal'
            want = ((800, 1000) if thermal else (900, 1200)) if m['temperature_K'] == 922.039 \
                else ((294, 350) if thermal else (294, 600))
            assert (b['lower'], b['upper']) == want, (mid, name)
    assert len(rec['I2']['data_files_sha256']) == 80
    I3 = rec['I3']
    assert I3['counts'] == {'cells': 4317, 'surfaces': 16212, 'lattices': 1, 'materials': 14}
    assert I3['salt_cells']['n'] == 2943 and I3['salt_cells']['unclassified'] == []
    assert I3['salt_cells']['basket_cells'] == [2336, 2337, 2340, 2341]
    assert I3['dk5_c2']['sha256'].startswith(P0_PINS['check']) and I3['dk5_c2']['pass']
    lo, hi = _head_sphere(C2 / 'geometry.xml', 56708), _head_sphere(C2 / 'geometry.xml', 56722)
    ext = I3['fuel_extent']
    assert abs(ext['z_min'] - (lo[2] - lo[3])) <= 1e-9 and abs(ext['z_max'] - (hi[2] + hi[3])) <= 1e-9
    assert abs(ext['r_max'] - 73.66) <= 1e-12 * 73.66 and ext['attained'] and ext['pass']
    assert I3['salt']['pass'] and I3['salt']['temperature']['c2'] == '922.039'
    assert I3['salt']['string_differences'] == []


@needs_openmc
@needs_h5py
@pytest.mark.skipif(not HAVE_XS_OF_RECORD,
                    reason=f'the VII.1 library ({_XS_V7}) is absent or unreadable')
def test_records_intake_reproduces(runs, tmp_path):
    """V7: the committed tool's intake equals the intake of record except the
    timing, load, host and tool fields (and the git HEAD each deck's ls-tree
    was read at)."""
    out = tmp_path / 'intake'
    assert M.main(['intake', '--deck', str(C2), '--c0', str(DECKS['c0']), '--c1',
                   str(DECKS['c1']), '--p0-dir', str(runs['p0r2']), '--out-dir', str(out)]) == 0
    a = json.loads((out / 'intake.json').read_text())
    b = json.loads((runs['p1r1'] / 'intake' / 'intake.json').read_text())

    def norm(x, key=None):
        if isinstance(x, dict):
            return {k: norm(v, k) for k, v in x.items()
                    if k not in ('started', 'finished', 'wall_s', 'host', 'tool', 'head',
                                 'openmc_python_load_s')}
        if isinstance(x, list):
            return [norm(v) for v in x]
        if key == 'path' and isinstance(x, str):
            return Path(x).name
        return x
    assert norm(a) == norm(b)


def _vol_record(runs):
    d = runs['p1r2']
    return json.loads((d / 'volume_record.json').read_text()), np.load(d / 'volumes.npz'), d


def test_records_volume_record_pins_and_precondition(runs):
    """The I4 record of record (p1-r2/volumes): the manifest's sha256 list,
    the tool of record 7bcf55fe, the inputs pinned (intake d5e3854b, p1-r1
    15d49c36 and cddb07b7, Y1), stated order 16 (the tool's GAUSS_N) with
    values of record at 32, the precondition as on the deck."""
    rec, npz, d = _vol_record(runs)
    man = json.loads((d / 'manifest.json').read_text())
    assert man['files_sha256'] == {n: _sha256(d / n) for n in ('volume_record.json', 'volumes.npz')}
    assert rec['volumes_npz']['sha256'] == _sha256(d / 'volumes.npz')
    assert rec['kind'] == 'msre volume record' and rec['artifact_schema_version'] == 2
    assert rec['tool']['sha256_at_import'].startswith('7bcf55fe')
    assert rec['inputs']['intake']['sha256'].startswith(INTAKE_OF_RECORD)
    for n, pin in P1R1_RECORD.items():
        assert rec['inputs']['p1_r1_volumes'][n]['sha256'].startswith(pin)
        assert _sha256(runs['p1r1'] / 'volumes' / n).startswith(pin)
    assert rec['method']['order'] == {'stated': 16, 'of_record': 32}
    assert rec['method']['order']['stated'] == M.GAUSS_N
    assert rec['pass'] and rec['stops'] == {'orchestrator': False, 'd_to_owner_with_Q20': False}
    pre = rec['precondition']
    assert pre['pass'] and pre['P1']['z_planes'] == {repr(Z_B): [606, 611, 724, 729]}
    assert pre['P2']['root_cells_meeting_slab'] == [4275, 4276, 4277, 4278]
    assert pre['P2']['tilt_sliver_bound_cm3'] == pytest.approx(2 / 3 * TILT_DECK * 73.66 ** 3,
                                                               rel=1e-14)
    assert rec['h1']['pass'] and rec['h1']['max_abs_diff_cm'] <= 1e-9


@pytest.mark.parametrize('key', ['C2', 'C1'])
def test_records_volume_record_values(runs, key):
    """The record's numbers re-derived from its npz with the test author's
    closed forms: (b-E1) partition, (a') the downcomer, (b-E3)/(B) the rod
    and basket discs, V per core bin from the two cross-sections and the
    layer lengths, the heads (H-X) against the closed-form solids, (F) the
    fueled bins with tau = 1e-9, the can bins exactly 0, no bin near the
    threshold, (d), (e)."""
    rec, npz, d = _vol_record(runs)
    r, z, nr, nz, bv = _grid(key)
    mats = [int(m) for m in npz[f'{key}_material_ids']]
    j = {m: mats.index(m) for m in mats}
    ring = math.pi * np.diff(np.asarray(r) ** 2)
    assert np.array_equal(npz[f'{key}_bin_volume'], bv)
    for s in ('lo', 'hi'):
        A = npz[f'{key}_areas_S_{s}']
        assert np.max(np.abs(A.sum(axis=1) - ring) / ring) <= 1e-12
        A16 = npz[f'{key}_areas_S_{s}_order16']
        pos = A > 0
        pos[:, j[M.HOLE]] = False
        assert np.max(np.abs(A16[pos] - A[pos]) / A[pos]) <= 1e-10
    lens, disc = lens_area(7.0, ROD_R, D_CENTRAL), math.pi * ROD_R ** 2
    dA = npz[f'{key}_areas_S_lo'][:, j[11]] - npz[f'{key}_areas_S_hi'][:, j[11]]
    want = np.zeros(nr)
    if key == 'C2':
        want[:2] = 3 * lens, 3 * (disc - lens)
    else:
        want[0] = 3 * disc
    assert np.max(np.abs(dA - want)) <= 1e-11 and np.all(dA[want == 0] == 0.0)
    V11, V32 = npz[f'{key}_V11'], npz[f'{key}_V32']
    core = _core_layers(key)
    V32m = V32.reshape(nz, nr)
    a32 = np.zeros(nr)
    if key == 'C2':
        a32[:2] = lens, disc - lens
    else:
        a32[0] = disc
    for k in range(nz):
        h = z[k + 1] - z[k]
        if k in core:
            assert np.max(np.abs(V32m[k] - a32 * h)) <= 1e-9
        else:
            assert np.all(V32m[k] == 0.0)
    lo_len = np.array([max(0.0, min(z[k + 1], Z_B) - max(z[k], 0.0)) for k in range(nz)])
    hi_len = np.array([max(0.0, min(z[k + 1], CORE_TOP) - max(z[k], Z_B)) for k in range(nz)])
    Vc = (lo_len[:, None] * npz[f'{key}_areas_S_lo'][None, :, j[11]]
          + hi_len[:, None] * npz[f'{key}_areas_S_hi'][None, :, j[11]])
    V11m = V11.reshape(nz, nr)
    assert np.max(np.abs(V11m[core] - Vc[core]) / np.maximum(np.abs(Vc[core]), 1.0)) <= 1e-14
    dc = [nr - 1 + nr * k for k in core]
    assert abs(V11[dc].sum() - math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP) <= 1e-9 * 196431.0
    can = [nr - 2 + nr * k for k in core]
    assert np.all(V11[can] == 0.0)
    heads = [b for b in range(nr * nz) if b // nr not in core]
    ref = head_reference(key)
    hp = [b for b in heads if ref[b] > 0]
    assert np.max(np.abs(V11[hp] - ref[hp]) / ref[hp]) <= 1e-11
    assert all(V11[b] == 0.0 for b in heads if ref[b] == 0.0)
    fueled = [int(b) for b in np.flatnonzero(V11 > TAU * bv)]
    assert rec['fueled_bins'][key] == fueled
    assert len(fueled) == {'C2': 298, 'C1': 84}[key]
    assert not any(b in fueled for b in can)
    assert rec['checks'][key]['F']['near_threshold'] == {}
    assert not np.any((V11 > TAU * bv) & (V11 <= NEAR * bv))
    has32 = np.flatnonzero(V32 > TAU * bv)
    assert np.all(V11[has32] > TAU * bv[has32])
    share = PHI_32 * V32[has32] / V11[has32]
    if key == 'C2':
        assert len(has32) == 40 and 0.0107 <= share.min() and share.max() <= 0.0343
    v = V11m[core, :nr - 2]
    f0 = v[:, 0].sum() / v.sum()
    assert rec['checks'][key]['e']['V_11']['f0'] == pytest.approx(f0, rel=1e-13)
    assert round(f0, 7) == {'C2': 0.0096002, 'C1': 0.0439402}[key]
    seq = (V11 + PHI_32 * V32).reshape(nz, nr)[core, :nr - 2]
    assert rec['checks'][key]['e']['V_salt_eq']['f0'] == pytest.approx(
        seq[:, 0].sum() / seq.sum(), rel=1e-13)
    R = rec['checks'][key]['R']
    assert R['core_can_bins_exactly_zero'] is True and R['core_can_bins'] == can
    old16 = np.load(runs['p1r1'] / 'volumes' / 'volumes.npz')[f'{key}_V11_16N']
    jud = [b for b in heads if V11[b] >= 1e-4 * V11.sum()]
    rel = np.abs(V11[jud] - old16[jud]) / V11[jud]
    assert R['head_vs_p1_r1_16N_max_rel'] == pytest.approx(rel.max(), rel=1e-12)
    assert 1e-2 < rel.max() <= 1.4e-2                       # Y7: 1.39e-2 (C2 bin 320, C1 bin 95)
    assert jud[int(np.argmax(rel))] == {'C2': 320, 'C1': 95}[key]
    if key == 'C2':
        T = v.sum()
        assert T_BAND[0] <= T <= T_BAND[1]
        assert rec['checks']['C2']['T']['core_ring_salt_cm3'] == pytest.approx(T, rel=1e-14)
        assert round(T, 2) == 581269.07


def test_records_volume_record_aggregation(runs):
    """(c): C2 aggregated to C1 equals C1 within 1e-12 for V11 and V32 (the
    criterion 1e-9), exactly 0 where C1 is 0."""
    rec, npz, d = _vol_record(runs)
    for name in ('V11', 'V32'):
        agg, c1 = _my_aggregate(npz[f'C2_{name}']), npz[f'C1_{name}']
        pos = c1 > 0
        assert np.max(np.abs(agg[pos] - c1[pos]) / c1[pos]) <= 1e-12
        assert np.all(agg[~pos] == 0.0)


@needs_h5py
def test_records_baseline_of_record(runs):
    """I5-I7 of record re-derived from the statepoints (h5py) and the run
    directories: k, z against X6, the entropy reading (P3: 50 inactive), the
    IFP beta_eff, Lambda_eff and family fractions, leakage, no lost particle,
    the I6 prompt-method beta and its sd, the settings of both runs, the
    build pins against the build record, the tnas total under the 5 h cap."""
    import h5py
    base = runs['p1r1']
    rec = json.loads((base / 'baseline' / 'baseline_record.json').read_text())
    man = json.loads((base / 'baseline' / 'manifest.json').read_text())
    assert man['files_sha256'] == {'baseline_record.json': _sha256(base / 'baseline' /
                                                                   'baseline_record.json')}
    assert rec['intake']['sha256'].startswith(INTAKE_OF_RECORD)
    assert rec['build_record']['sha256'].startswith(BUILD_RECORD_PIN)
    vals = {}
    for kind, nb in (('i5', 250), ('i6', 150)):
        d = base / kind
        with h5py.File(d / f'statepoint.{nb}.h5', 'r') as f:
            n = int(f['n_realizations'][()])
            t6 = f['tallies/tally 6/results'][()][0, :, 0] / n
            t7 = f['tallies/tally 7/results'][()][:, 0, 0] / n
            vals[kind] = {'k': [float(x) for x in f['k_combined'][()]], 'H': f['entropy'][()],
                          'n': n, 'ifp': t6, 'dg': t7,
                          'leak': float(f['global_tallies'][()][3, 1] / n),
                          'opt': int(np.asarray(f.attrs['secondary_birth_inheritance']).item()),
                          'batches': int(f['n_batches'][()]), 'inactive': int(f['n_inactive'][()]),
                          'particles': int(f['n_particles'][()]), 'seed': int(f['seed'][()])}
        st = ET.parse(d / 'settings.xml').getroot()
        assert (int(st.findtext('particles')), int(st.findtext('batches')), int(st.findtext(
            'inactive')), int(st.findtext('seed'))) == tuple(M.BUDGETS[kind][x] for x in (
                'particles', 'batches', 'inactive', 'seed'))
        assert len(st.findall('secondary_birth_inheritance')) == 1
        assert (st.find('create_delayed_neutrons') is None) == (kind == 'i5')
        assert vals[kind]['opt'] == 1 and not list(d.glob('particle_*.h5'))
        assert (vals[kind]['batches'], vals[kind]['inactive'], vals[kind]['particles'],
                vals[kind]['seed']) == tuple(M.BUDGETS[kind][x] for x in (
                    'batches', 'inactive', 'particles', 'seed'))
        info = json.loads((d / 'run_info.json').read_text())
        build = json.loads(runs['build'].read_text()) if runs['build'].is_file() else None
        assert info['returncode'] == 0 and info['host'] == 'tnas' and info['OMP_NUM_THREADS'] == '12'
        assert info['cross_sections']['sha256'].startswith(XS_PIN)
        if build is not None:
            assert info['openmc_binary']['libopenmc']['sha256'] == build['sha256']['prefix_lib']
            assert info['openmc_binary']['sha256'] == build['sha256']['prefix_bin']
            assert info['openmc_binary']['commit_hash_printed'] == build['branch_head']
    k, sk = vals['i5']['k']
    kp, skp = vals['i6']['k']
    I5 = rec['I5']
    assert I5['values']['k_combined'] == [k, sk]
    assert (round(k, 6), round(sk, 6)) == (0.991361, 0.000154)
    assert abs(k - 1) <= 0.02 and I5['readings']['ii_k']['reading'].startswith('within')
    z = abs(k - X6[0]) / math.sqrt(sk ** 2 + X6[1] ** 2)
    assert I5['readings']['iv_z_vs_X6']['z'] == pytest.approx(z, rel=1e-14) and round(z, 2) == 2.02
    H = vals['i5']['H']
    act = H[50:]
    within = abs(H[25:50].mean() - act.mean()) <= 3 * act.std(ddof=1)
    assert within and I5['readings']['iii_entropy']['p3_inactive_batches'] == 50
    beta = vals['i5']['ifp'][1] / vals['i5']['ifp'][2]
    lam = vals['i5']['ifp'][0] / (vals['i5']['ifp'][2] * k)
    assert I5['values']['beta_eff'] == pytest.approx(beta, rel=1e-13) and round(beta, 6) == 0.006883
    assert I5['values']['lambda_eff_s'] == pytest.approx(lam, rel=1e-13)
    assert round(lam * 1e4, 3) == 3.218
    assert I5['values']['family_fractions'] == pytest.approx(
        list(vals['i5']['dg'] / vals['i5']['ifp'][1]), rel=1e-12)
    assert I5['values']['leakage'][0] == pytest.approx(vals['i5']['leak'], rel=1e-14)
    assert round(vals['i5']['leak'], 5) == 0.03964 and I5['values']['lost_particles'] == 0
    I6 = rec['I6']
    assert I6['k_p'] == [kp, skp] and (round(kp, 6), round(skp, 6)) == (0.984639, 0.00022)
    bp = 1 - kp / k
    bps = (kp / k) * math.sqrt((skp / kp) ** 2 + (sk / k) ** 2)
    assert I6['beta_prompt_method'] == pytest.approx(bp, rel=1e-13) and round(bp, 6) == 0.006781
    assert I6['beta_prompt_method_sd'] == pytest.approx(bps, rel=1e-12) and round(bps, 6) == 0.00027
    I7 = rec['I7']
    walls = I7['tnas_wall_s']
    assert I7['tnas_wall_total_s'] == pytest.approx(sum(v for v in walls.values() if v), rel=1e-15)
    assert I7['cap_s'] == 18000.0 and I7['tnas_wall_total_s'] <= 18000.0
    assert round(I7['tnas_wall_total_s'] / 3600, 2) == 3.86
    assert rec['verdicts']['I5'] and rec['verdicts']['I6'] and rec['pass']
    assert rec['stops'] == {'I5_i': False, 'I5_ii': False, 'tnas_over_cap': False}


# ======================================================================== opt-in: regenerate the records

@full
@needs_openmc
def test_full_volume_record_regenerates(runs, tmp_path):
    """MSRNOISE_MSRE_P1_FULL=1: the committed tool's volumes (method E, H-X;
    order 16 and 32) reproduce the record of record's npz bitwise and its
    record but the timing, host and tool fields."""
    out = tmp_path / 'vol'
    assert M.main(['volumes', '--deck', str(C2), '--out-dir', str(out), '--intake',
                   str(runs['p1r1'] / 'intake'), '--p1r1-volumes',
                   str(runs['p1r1'] / 'volumes')]) == 0
    a, b = np.load(out / 'volumes.npz'), np.load(runs['p1r2'] / 'volumes.npz')
    assert sorted(a.files) == sorted(b.files)
    for kk in a.files:
        assert np.array_equal(a[kk], b[kk]), kk
    ra = json.loads((out / 'volume_record.json').read_text())
    rb = json.loads((runs['p1r2'] / 'volume_record.json').read_text())
    for k in ('checks', 'verdicts', 'fueled_bins', 'precondition', 'stops', 'pass', 'meshes'):
        da, db = json.dumps(ra[k], sort_keys=True), json.dumps(rb[k], sort_keys=True)
        if k == 'meshes':
            for r_ in (ra, rb):
                for m in r_['meshes'].values():
                    m.pop('wall_s', None)
            da, db = json.dumps(ra[k], sort_keys=True), json.dumps(rb[k], sort_keys=True)
        assert da == db, k


@full
@needs_openmc
@needs_h5py
def test_full_baseline_record_regenerates(runs, tmp_path):
    out = tmp_path / 'bl'
    base = runs['p1r1']
    assert M.main(['baseline', 'record', '--intake', str(base / 'intake'), '--i5', str(base / 'i5'),
                   '--i6', str(base / 'i6'), '--volumes', str(base / 'volumes'), '--build-record',
                   str(runs['build']), '--extra-wall-s', '97', '--cap-s', '18000', '--out-dir',
                   str(out)]) == 0
    a = json.loads((out / 'baseline_record.json').read_text())
    b = json.loads((base / 'baseline' / 'baseline_record.json').read_text())
    for k in ('I1_after', 'I5', 'I6', 'I7', 'verdicts', 'stops', 'pass'):
        assert json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True), k


@full
@pytest.mark.parametrize('z', [3.0, 85.0])
def test_full_core_stratified_against_the_record(runs, z):
    """V2 on the whole core cross-section, reduced: h = 0.02 cm, 4 seeds from
    20261014, every lattice element inside r < 70.168 cm with the test
    author's locator, per C2 ring and material 11 and 32 against the
    record's areas (the root annuli added in closed form)."""
    rec, npz, d = _vol_record(runs)
    mats = [int(m) for m in npz['C2_material_ids']]
    A = npz['C2_areas_S_lo' if z < Z_B else 'C2_areas_S_hi']
    csg = deck_csg()
    lat = csg.lat[1334]
    seeds = 4
    tot = {m: np.zeros((seeds, 12)) for m in (11, 32)}
    for row in range(29):
        for col in range(29):
            X, Y = csg.centre(1334, row, col)
            if math.hypot(max(abs(X) - HALF, 0), max(abs(Y) - HALF, 0)) >= R_CUT:
                continue
            u = lat['rows'][row][col]
            for s in range(seeds):
                res = stratified_areas(csg, u, X, Y, z, C2_R, 0.02, 20261014 + 1000 * s + 29 * row + col)
                for m in (11, 32):
                    tot[m][s] += res.get(m, 0.0)
    ann = np.zeros(12)
    ann[9] = math.pi * (70.485 ** 2 - 70.168 ** 2)
    ann[11] = math.pi * (73.66 ** 2 - 71.12 ** 2)
    for m in (11, 32):
        S = tot[m] + (ann if m == 11 else 0.0)
        mean, sd = S.mean(axis=0), S.std(axis=0, ddof=1)
        AE = A[:, mats.index(m)]
        for i in range(12):
            if AE[i] == 0:
                assert np.all(S[:, i] == 0.0)
            else:
                assert abs(AE[i] - mean[i]) <= max(5 * sd[i] / math.sqrt(seeds), 1e-6 * AE[i]), (m, i)
